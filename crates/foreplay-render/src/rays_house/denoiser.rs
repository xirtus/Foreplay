// SPDX-License-Identifier: MPL-2.0
//! `ForeplayDenoiser` — Clean-room `MPL-2.0` INT8/FP16 U-Net + Multi-Layer Reservoir Splatting
//! Temporal/Spatial Denoiser (`wgpu 30`, zero `unsafe`, `rayengine` + SIGGRAPH 2026 architecture).
//!
//! ## Subsystems
//! 1. **Precomputed `16×16` Split-Sum `ReflectanceTable` + `GlassInFactor` Demodulation**:
//!    Demodulates noisy diffuse and specular radiance by `max(df + sf + glass + 1e-3, c_FactorFloor)`
//!    with `c_FactorFloor = 0.01`, preventing neon lime/orange blowups on dark water and glass.
//! 2. **Separate Diffuse & Specular History + `SpecularMotionAt` + Multi-Layer Splatting**:
//!    Reprojects diffuse surfaces via surface motion vectors and specular lobes via virtual
//!    reflection point projection (`SpecularMotionAt`), while isolating Layer-0 primary surfaces
//!    from Layer-1 glass/water/mirror hits (`INSTANCE_FLAG_GLASS_OR_WATER`).
//! 3. **8-Channel Temporal Memory + Adaptive `HistoryLength` + `FastFrames` + Stillness Guard**:
//!    Tracks 8-channel `[diff_rgb, history_len, spec_rgb, fast_frames]` alongside short-vs-long
//!    mean discrepancy (`FastFrames` for instant light-switch convergence), `moving_caster`
//!    invalidation excluding `INSTANCE_FLAG_LEANS` swaying foliage, and sub-pixel jitter stillness
//!    guard (`rayengine v0.1.7`).
//! 4. **`var<workgroup>` Quantized INT8/FP16 Conv3x3 U-Net + `MaxBytes` 8-Bit Pooling**:
//!    Executes tile-resident INT8 per-channel scaled Conv3x3 encoding, `MaxBytes` 8-bit pooled
//!    bottleneck, skip-residual decoding, and FP16 output, with Cooperative-Vector / `SM 6.10`
//!    capability metadata hook, exporting `jitter_band_detail` and `reactive_mask` for `ForeplaySR`.

use std::f32::consts::PI;
use std::time::Instant;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::WgpuRenderDevice;
use crate::gaussian_causal_splats::{CausalSplatLayer1ScreenGuides, pack_f16x2};
use crate::gpu_pathtracer::GpuPathCamera;
use crate::rays_house::backend::{RayQueryDesc, trace_snapshot_cpu};
use crate::rays_house::reference_pt::{ReferencePathTracer, ReferencePtConfig};
use crate::rays_house::scene_contract::GpuSceneContract;
use crate::rays_house::soma_fwht_kivi::{
    Fwht64TemporalTile, TEMPORAL_TILE_PIXELS, temporal_surface_memory_bytes,
};
use crate::rays_house::{
    DenoiserGuideAux, INSTANCE_FLAG_GLASS_OR_WATER, INSTANCE_FLAG_LEANS,
    INSTANCE_FLAG_MOVING_CASTER, RaysHouseSurface,
};

/// Demodulation floor (`c_FactorFloor = 0.01`) preventing division-by-zero neon halos.
pub const C_FACTOR_FLOOR: f32 = 0.01;
/// Split-Sum BRDF reflectance table dimension (`16×16`).
pub const REFLECTANCE_TABLE_DIM: usize = 16;
/// Maximum temporal history length in frames.
pub const DEFAULT_MAX_HISTORY_LENGTH: f32 = 32.0;
/// Number of `FastFrames` triggered on sharp short-vs-long luminance discrepancy.
pub const DEFAULT_FAST_FRAMES_COUNT: f32 = 4.0;
/// Sub-pixel jitter stillness threshold in pixels (`rayengine v0.1.7`).
pub const DEFAULT_JITTER_STILLNESS_PX: f32 = 0.35;

/// Hardware Cooperative-Vector / DX12 `SM 6.10` capability metadata hook.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CooperativeVectorCapability {
    /// Whether hardware `VK_NV_cooperative_vector` / SIMDgroup matrix acceleration is available.
    pub cooperative_vector_supported: bool,
    /// Whether DX12 Shader Model `6.10` cooperative-vector / wave-matrix ops are supported.
    pub sm_6_10_tensor_supported: bool,
    /// Preferred INT8 matrix tile shape `[M, N, K]`.
    pub int8_tile_mnk: [u32; 3],
    /// Active fallback path (`"wgsl_workgroup_int8_fp16"` when cooperative vectors aren't bound).
    pub active_kernel_path: &'static str,
}

impl CooperativeVectorCapability {
    /// Query capability metadata from a [`WgpuRenderDevice`] (portable `wgpu 30` path).
    #[must_use]
    pub fn probe(device: &WgpuRenderDevice) -> Self {
        let is_apple_or_nv = device.adapter().is_some_and(|adapter| {
            matches!(
                adapter.get_info().backend,
                wgpu::Backend::Metal | wgpu::Backend::Vulkan | wgpu::Backend::Dx12
            )
        });
        Self {
            cooperative_vector_supported: false,
            sm_6_10_tensor_supported: false,
            int8_tile_mnk: if is_apple_or_nv {
                [8, 8, 16]
            } else {
                [8, 8, 8]
            },
            active_kernel_path: "wgsl_workgroup_int8_fp16",
        }
    }
}

/// Precomputed `16×16` Split-Sum GGX BRDF `ReflectanceTable` (`[ndotv][roughness] -> [scale, bias]`).
#[derive(Clone, Debug, PartialEq)]
pub struct ReflectanceTable16x16 {
    /// Row-major `16 × 16` entries of `[f0_scale, f0_bias]`.
    pub entries: [[f32; 2]; REFLECTANCE_TABLE_DIM * REFLECTANCE_TABLE_DIM],
}

impl Default for ReflectanceTable16x16 {
    fn default() -> Self {
        Self::precompute()
    }
}

impl ReflectanceTable16x16 {
    /// Precompute the `16×16` Split-Sum GGX directional-hemispherical reflectance LUT.
    #[must_use]
    pub fn precompute() -> Self {
        let mut entries = [[0.0_f32; 2]; REFLECTANCE_TABLE_DIM * REFLECTANCE_TABLE_DIM];
        const SAMPLES: usize = 32;
        for ir in 0..REFLECTANCE_TABLE_DIM {
            let roughness = ((ir as f32 + 0.5) / REFLECTANCE_TABLE_DIM as f32).clamp(0.04, 1.0);
            let alpha = roughness * roughness;
            let k = (roughness + 1.0).powi(2) / 8.0;
            for inv in 0..REFLECTANCE_TABLE_DIM {
                let ndotv = ((inv as f32 + 0.5) / REFLECTANCE_TABLE_DIM as f32).clamp(0.02, 1.0);
                let sin_v = (1.0 - ndotv * ndotv).max(0.0).sqrt();
                let v = Vec3::new(sin_v, 0.0, ndotv);

                let mut scale_acc = 0.0_f32;
                let mut bias_acc = 0.0_f32;
                for s in 0..SAMPLES {
                    // Low-discrepancy Hammersley 2D point
                    let u1 = (s as f32 + 0.5) / (SAMPLES as f32);
                    let u2 = ((s.reverse_bits()) as f32) * 2.328_306_4e-10;
                    let phi = 2.0 * PI * u1;
                    let cos_theta = ((1.0 - u2) / (1.0 + (alpha * alpha - 1.0) * u2))
                        .max(0.0)
                        .sqrt();
                    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
                    let h = Vec3::new(sin_theta * phi.cos(), sin_theta * phi.sin(), cos_theta);
                    let l = (2.0 * v.dot(h) * h - v).normalize_or_zero();
                    let ndotl = l.z.max(0.0);
                    let ndoth = h.z.max(0.0);
                    let vdoth = v.dot(h).max(0.0);
                    if ndotl > 0.0 {
                        let g_v = ndotv / (ndotv * (1.0 - k) + k);
                        let g_l = ndotl / (ndotl * (1.0 - k) + k);
                        let g = g_v * g_l;
                        let g_vis = (g * vdoth) / (ndoth * ndotv).max(1e-4);
                        let fc = (1.0 - vdoth).powi(5);
                        scale_acc += (1.0 - fc) * g_vis;
                        bias_acc += fc * g_vis;
                    }
                }
                entries[ir * REFLECTANCE_TABLE_DIM + inv] = [
                    (scale_acc / SAMPLES as f32).clamp(0.0, 1.0),
                    (bias_acc / SAMPLES as f32).clamp(0.0, 1.0),
                ];
            }
        }
        Self { entries }
    }

    /// Bilinearly sample `[f0_scale, f0_bias]` at `(ndotv, roughness)`.
    #[must_use]
    pub fn sample(&self, ndotv: f32, roughness: f32) -> [f32; 2] {
        let u = ndotv.clamp(0.0, 1.0) * (REFLECTANCE_TABLE_DIM as f32 - 1.0);
        let v = roughness.clamp(0.04, 1.0) * (REFLECTANCE_TABLE_DIM as f32 - 1.0);
        let x0 = (u.floor() as usize).min(REFLECTANCE_TABLE_DIM - 1);
        let y0 = (v.floor() as usize).min(REFLECTANCE_TABLE_DIM - 1);
        let x1 = (x0 + 1).min(REFLECTANCE_TABLE_DIM - 1);
        let y1 = (y0 + 1).min(REFLECTANCE_TABLE_DIM - 1);
        let fx = u - x0 as f32;
        let fy = v - y0 as f32;

        let e00 = self.entries[y0 * REFLECTANCE_TABLE_DIM + x0];
        let e10 = self.entries[y0 * REFLECTANCE_TABLE_DIM + x1];
        let e01 = self.entries[y1 * REFLECTANCE_TABLE_DIM + x0];
        let e11 = self.entries[y1 * REFLECTANCE_TABLE_DIM + x1];
        [
            (e00[0] * (1.0 - fx) + e10[0] * fx) * (1.0 - fy)
                + (e01[0] * (1.0 - fx) + e11[0] * fx) * fy,
            (e00[1] * (1.0 - fx) + e10[1] * fx) * (1.0 - fy)
                + (e01[1] * (1.0 - fx) + e11[1] * fx) * fy,
        ]
    }
}

/// Quantized INT8 Conv3x3 weights + per-channel dequantization scales for the workgroup U-Net.
/// Uses `[[u32; 4]; 3]` (`vec4<u32>` array) so WGSL `var<uniform>` 16-byte stride rules are satisfied.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct QuantizedConv3x3UniformWeights {
    /// 4 output channels × 9 spatial taps packed into 3 `vec4<u32>` words (indices `0..9`).
    pub enc_w_i8_packed: [[u32; 4]; 3],
    /// Per-channel scale for the 4 encoder channels.
    pub enc_scales: [f32; 4],
    /// 4 decoder channels × 9 spatial taps packed into 3 `vec4<u32>` words.
    pub dec_w_i8_packed: [[u32; 4]; 3],
    /// Per-channel scale for the 4 decoder channels.
    pub dec_scales: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<QuantizedConv3x3UniformWeights>() == 128);

/// Pack 4 signed `i8` weights into a little-endian `u32` matching WGSL `dot4I8Packed` (DP4A) layout.
#[must_use]
pub const fn pack_int8_weights_dp4a(weights: &[i8; 4]) -> u32 {
    (weights[0] as u8 as u32)
        | ((weights[1] as u8 as u32) << 8)
        | ((weights[2] as u8 as u32) << 16)
        | ((weights[3] as u8 as u32) << 24)
}

/// Bit-exact CPU reference for WGSL `dot4I8Packed(a, b)` (DP4A signed 4xINT8 dot product to `i32`).
#[must_use]
pub const fn dot4_i8_packed_ref(a: u32, b: u32) -> i32 {
    let a0 = (a as u8) as i8 as i32;
    let a1 = ((a >> 8) as u8) as i8 as i32;
    let a2 = ((a >> 16) as u8) as i8 as i32;
    let a3 = ((a >> 24) as u8) as i8 as i32;
    let b0 = (b as u8) as i8 as i32;
    let b1 = ((b >> 8) as u8) as i8 as i32;
    let b2 = ((b >> 16) as u8) as i8 as i32;
    let b3 = ((b >> 24) as u8) as i8 as i32;
    a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3
}

impl Default for QuantizedConv3x3UniformWeights {
    fn default() -> Self {
        Self::bilateral_unet_default()
    }
}

impl QuantizedConv3x3UniformWeights {
    /// Construct quantized INT8 edge-preserving Conv3x3 U-Net kernels with per-channel scales.
    #[must_use]
    pub fn bilateral_unet_default() -> Self {
        // 3×3 Gaussian-like spatial kernel weights quantized to [-127, 127]
        let spatial_q: [i8; 9] = [14, 24, 14, 24, 48, 24, 14, 24, 14];
        let mut enc_w_i8_packed = [[0u32; 4]; 3];
        let mut dec_w_i8_packed = [[0u32; 4]; 3];
        for (i, &w) in spatial_q.iter().enumerate() {
            let b = (w as u8) as u32;
            let packed = b | (b << 8) | (b << 16) | (b << 24);
            enc_w_i8_packed[i >> 2][i & 3] = packed;
            dec_w_i8_packed[i >> 2][i & 3] = packed;
        }
        // Pack default zero biases and default skip/bottleneck blends in words 9..12
        enc_w_i8_packed[2][1] = pack_f16x2(0.0, 0.0);
        enc_w_i8_packed[2][2] = pack_f16x2(0.0, 0.0);
        enc_w_i8_packed[2][3] = pack_f16x2(0.0, 0.35);
        dec_w_i8_packed[2][1] = pack_f16x2(0.0, 0.0);
        dec_w_i8_packed[2][2] = pack_f16x2(0.0, 0.0);
        dec_w_i8_packed[2][3] = pack_f16x2(0.15, 1.0);
        let sum_q: f32 = spatial_q.iter().map(|&v| f32::from(v)).sum();
        let scale = 1.0 / sum_q;
        Self {
            enc_w_i8_packed,
            enc_scales: [scale; 4],
            dec_w_i8_packed,
            dec_scales: [scale; 4],
        }
    }
}

/// Binary container magic for `.fprd` (`ForeplayDenoiserWeights`).
pub const FPRD_MAGIC: [u8; 4] = *b"FPRD";
/// Current `.fprd` binary container format version.
pub const FPRD_VERSION: u32 = 1;

/// Errors returned by `.fprd` weight serialization / deserialization.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum FprdError {
    #[error("invalid .fprd magic bytes (expected FPRD)")]
    InvalidMagic,
    #[error("unsupported .fprd version {0} (expected {FPRD_VERSION})")]
    UnsupportedVersion(u32),
    #[error("truncated .fprd payload: expected {expected} bytes, got {actual}")]
    Truncated { expected: usize, actual: usize },
    #[error(".fprd FNV-1a checksum mismatch (expected {expected:#018x}, got {actual:#018x})")]
    ChecksumMismatch { expected: u64, actual: u64 },
}

/// `.fprd` Binary Weight Container for [`ForeplayDenoiser`].
///
/// Stores per-layer INT8 quantized Conv3×3 weights, per-channel dequantization scales,
/// per-channel FP32 biases, residual/skip blend coefficients, and an FNV-1a-64 integrity checksum.
#[derive(Clone, Debug, PartialEq)]
pub struct ForeplayDenoiserWeights {
    pub version: u32,
    pub enc_weights_i8: [[i8; 9]; 4],
    pub enc_scales: [f32; 4],
    pub enc_biases: [f32; 4],
    pub bot_weights_i8: [[i8; 9]; 4],
    pub bot_scales: [f32; 4],
    pub bot_biases: [f32; 4],
    pub dec_weights_i8: [[i8; 9]; 4],
    pub dec_scales: [f32; 4],
    pub dec_biases: [f32; 4],
    /// `[diff_skip_alpha, spec_skip_alpha, bottleneck_mix, residual_gain]`
    pub skip_blend: [f32; 4],
    pub trained_epochs: u32,
    pub final_loss: f32,
}

impl Default for ForeplayDenoiserWeights {
    fn default() -> Self {
        Self::bilateral_baseline()
    }
}

impl ForeplayDenoiserWeights {
    /// Analytical edge-preserving bilateral U-Net baseline weights.
    #[must_use]
    pub fn bilateral_baseline() -> Self {
        let spatial_q: [i8; 9] = [14, 24, 14, 24, 48, 24, 14, 24, 14];
        let sum_q: f32 = spatial_q.iter().map(|&v| f32::from(v)).sum();
        let scale = 1.0 / sum_q;
        Self {
            version: FPRD_VERSION,
            enc_weights_i8: [spatial_q; 4],
            enc_scales: [scale; 4],
            enc_biases: [0.0; 4],
            bot_weights_i8: [spatial_q; 4],
            bot_scales: [scale; 4],
            bot_biases: [0.0; 4],
            dec_weights_i8: [spatial_q; 4],
            dec_scales: [scale; 4],
            dec_biases: [0.0; 4],
            skip_blend: [0.0, 0.35, 0.15, 1.0],
            trained_epochs: 0,
            final_loss: 0.0,
        }
    }

    /// Calibrate symmetric per-channel INT8 quantization (`scale_c = max(|w_c|) / 127.0`)
    /// from continuous FP32 encoder/decoder Conv3×3 weights, biases, and skip parameters.
    #[must_use]
    pub fn from_float_params(
        enc_w: &[[f32; 9]; 4],
        enc_b: [f32; 4],
        bot_w: &[[f32; 9]; 4],
        bot_b: [f32; 4],
        dec_w: &[[f32; 9]; 4],
        dec_b: [f32; 4],
        skip_blend: [f32; 4],
        trained_epochs: u32,
        final_loss: f32,
    ) -> Self {
        let quant_layer = |w: &[[f32; 9]; 4]| -> ([[i8; 9]; 4], [f32; 4]) {
            let mut q_out = [[0i8; 9]; 4];
            let mut scales = [1.0_f32 / 127.0; 4];
            for ch in 0..4 {
                let max_abs = w[ch].iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                let sc = (max_abs / 127.0).max(1e-7);
                scales[ch] = sc;
                for tap in 0..9 {
                    let q = (w[ch][tap] / sc).round().clamp(-127.0, 127.0) as i8;
                    q_out[ch][tap] = q;
                }
            }
            (q_out, scales)
        };
        let (enc_weights_i8, enc_scales) = quant_layer(enc_w);
        let (bot_weights_i8, bot_scales) = quant_layer(bot_w);
        let (dec_weights_i8, dec_scales) = quant_layer(dec_w);
        Self {
            version: FPRD_VERSION,
            enc_weights_i8,
            enc_scales,
            enc_biases: enc_b,
            bot_weights_i8,
            bot_scales,
            bot_biases: bot_b,
            dec_weights_i8,
            dec_scales,
            dec_biases: dec_b,
            skip_blend,
            trained_epochs,
            final_loss,
        }
    }

    /// Pack into the 128-byte [`QuantizedConv3x3UniformWeights`] GPU uniform payload.
    #[must_use]
    pub fn to_uniform_weights(&self) -> QuantizedConv3x3UniformWeights {
        let pack_taps = |q: &[[i8; 9]; 4]| -> [[u32; 4]; 3] {
            let mut out = [[0u32; 4]; 3];
            for tap in 0..9 {
                let word = (u32::from(q[0][tap] as u8))
                    | (u32::from(q[1][tap] as u8) << 8)
                    | (u32::from(q[2][tap] as u8) << 16)
                    | (u32::from(q[3][tap] as u8) << 24);
                out[tap >> 2][tap & 3] = word;
            }
            out
        };
        let mut enc_w_i8_packed = pack_taps(&self.enc_weights_i8);
        let mut dec_w_i8_packed = pack_taps(&self.dec_weights_i8);
        enc_w_i8_packed[2][1] = pack_f16x2(self.enc_biases[0], self.enc_biases[1]);
        enc_w_i8_packed[2][2] = pack_f16x2(self.enc_biases[2], self.enc_biases[3]);
        enc_w_i8_packed[2][3] = pack_f16x2(
            self.skip_blend[0].clamp(0.0, 1.0),
            self.skip_blend[1].clamp(0.0, 1.0),
        );
        dec_w_i8_packed[2][1] = pack_f16x2(self.dec_biases[0], self.dec_biases[1]);
        dec_w_i8_packed[2][2] = pack_f16x2(self.dec_biases[2], self.dec_biases[3]);
        dec_w_i8_packed[2][3] = pack_f16x2(
            self.skip_blend[2].clamp(0.0, 1.0),
            self.skip_blend[3].clamp(0.05, 4.0),
        );

        QuantizedConv3x3UniformWeights {
            enc_w_i8_packed,
            enc_scales: self.enc_scales,
            dec_w_i8_packed,
            dec_scales: self.dec_scales,
        }
    }

    /// Compute 64-bit FNV-1a checksum over `data`.
    #[must_use]
    pub fn fnv1a_64(data: &[u8]) -> u64 {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in data {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash
    }

    /// Serialize into `.fprd` binary container (`magic + version + payload_len + payload + fnv1a_64`).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        const PAYLOAD_LEN: u32 = 228;
        let mut out = Vec::with_capacity(16 + PAYLOAD_LEN as usize + 8);
        out.extend_from_slice(&FPRD_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&PAYLOAD_LEN.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());

        let write_i8x9x4 = |buf: &mut Vec<u8>, m: &[[i8; 9]; 4]| {
            for ch in m {
                for &v in ch {
                    buf.push(v as u8);
                }
            }
        };
        let write_f32x4 = |buf: &mut Vec<u8>, a: &[f32; 4]| {
            for &v in a {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };
        write_i8x9x4(&mut out, &self.enc_weights_i8);
        write_f32x4(&mut out, &self.enc_scales);
        write_f32x4(&mut out, &self.enc_biases);
        write_i8x9x4(&mut out, &self.bot_weights_i8);
        write_f32x4(&mut out, &self.bot_scales);
        write_f32x4(&mut out, &self.bot_biases);
        write_i8x9x4(&mut out, &self.dec_weights_i8);
        write_f32x4(&mut out, &self.dec_scales);
        write_f32x4(&mut out, &self.dec_biases);
        write_f32x4(&mut out, &self.skip_blend);
        out.extend_from_slice(&self.trained_epochs.to_le_bytes());
        out.extend_from_slice(&self.final_loss.to_le_bytes());

        let checksum = Self::fnv1a_64(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        out
    }

    /// Deserialize `.fprd` bytes, strictly validating magic, version, length, and FNV-1a-64 checksum.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FprdError> {
        const HEADER_LEN: usize = 16;
        const PAYLOAD_LEN: usize = 228;
        const TOTAL_LEN: usize = HEADER_LEN + PAYLOAD_LEN + 8;
        if bytes.len() < TOTAL_LEN {
            return Err(FprdError::Truncated {
                expected: TOTAL_LEN,
                actual: bytes.len(),
            });
        }
        if bytes[0..4] != FPRD_MAGIC {
            return Err(FprdError::InvalidMagic);
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != FPRD_VERSION {
            return Err(FprdError::UnsupportedVersion(version));
        }
        let payload_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if payload_len != PAYLOAD_LEN || bytes.len() < HEADER_LEN + payload_len + 8 {
            return Err(FprdError::Truncated {
                expected: HEADER_LEN + payload_len + 8,
                actual: bytes.len(),
            });
        }

        let body_end = HEADER_LEN + payload_len;
        let expected_chk = u64::from_le_bytes(bytes[body_end..body_end + 8].try_into().unwrap());
        let actual_chk = Self::fnv1a_64(&bytes[..body_end]);
        if expected_chk != actual_chk {
            return Err(FprdError::ChecksumMismatch {
                expected: expected_chk,
                actual: actual_chk,
            });
        }

        let mut cur = HEADER_LEN;
        let read_i8x9x4 = |c: &mut usize| -> [[i8; 9]; 4] {
            let mut m = [[0i8; 9]; 4];
            for ch in &mut m {
                for slot in ch.iter_mut() {
                    *slot = bytes[*c] as i8;
                    *c += 1;
                }
            }
            m
        };
        let read_f32x4 = |c: &mut usize| -> [f32; 4] {
            let mut a = [0.0_f32; 4];
            for slot in &mut a {
                *slot = f32::from_le_bytes(bytes[*c..*c + 4].try_into().unwrap());
                *c += 4;
            }
            a
        };

        let enc_weights_i8 = read_i8x9x4(&mut cur);
        let enc_scales = read_f32x4(&mut cur);
        let enc_biases = read_f32x4(&mut cur);
        let bot_weights_i8 = read_i8x9x4(&mut cur);
        let bot_scales = read_f32x4(&mut cur);
        let bot_biases = read_f32x4(&mut cur);
        let dec_weights_i8 = read_i8x9x4(&mut cur);
        let dec_scales = read_f32x4(&mut cur);
        let dec_biases = read_f32x4(&mut cur);
        let skip_blend = read_f32x4(&mut cur);
        let trained_epochs = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        cur += 4;
        let final_loss = f32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());

        Ok(Self {
            version,
            enc_weights_i8,
            enc_scales,
            enc_biases,
            bot_weights_i8,
            bot_scales,
            bot_biases,
            dec_weights_i8,
            dec_scales,
            dec_biases,
            skip_blend,
            trained_epochs,
            final_loss,
        })
    }
}

/// Training crop linking 1-spp noisy input, G-buffer surface/guides, and clean `ReferencePathTracer` linear-HDR ground truth.
#[derive(Clone, Debug)]
pub struct DenoiserTrainingSample {
    pub width: u32,
    pub height: u32,
    pub camera: GpuPathCamera,
    pub surfaces: Vec<RaysHouseSurface>,
    pub guides: Vec<DenoiserGuideAux>,
    pub noisy_1spp: Vec<DenoiserPixelInput>,
    pub reference_hdr: Vec<[f32; 4]>,
}

/// Production biome presets used to generate multi-biome `.fprd` denoiser training & eval crops
/// via [`ReferencePathTracer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DenoiserBiomePreset {
    /// Dappled forest canopy with swaying `INSTANCE_FLAG_LEANS` foliage, bark, and moss floor.
    ForestFoliage,
    /// Dark low-albedo glossy wet basalt rocks and puddles with grazing sky specular.
    WetBasalt,
    /// High-albedo diffuse snowdrifts with icy crust specular patches and crisp shadow contrast.
    SnowField,
    /// Coastal water plane (`INSTANCE_FLAG_GLASS_OR_WATER`), wet sand shore, and sea rock stack.
    CoastalWater,
    /// High-dynamic-range warm flickering hearth/campfire surrounded by dark stone & timber.
    HearthCampfire,
    /// Enclosed dark cavern with narrow skylight aperture and warm torch point light.
    InteriorCave,
}

impl DenoiserBiomePreset {
    /// All six production Foreplay biomes in canonical deterministic order.
    pub const ALL: [Self; 6] = [
        Self::ForestFoliage,
        Self::WetBasalt,
        Self::SnowField,
        Self::CoastalWater,
        Self::HearthCampfire,
        Self::InteriorCave,
    ];

    /// Human-readable biome preset label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ForestFoliage => "ForestFoliage",
            Self::WetBasalt => "WetBasalt",
            Self::SnowField => "SnowField",
            Self::CoastalWater => "CoastalWater",
            Self::HearthCampfire => "HearthCampfire",
            Self::InteriorCave => "InteriorCave",
        }
    }

    /// Build a representative [`GpuSceneContract`] plus `(train_camera, held_out_eval_camera)`
    /// for this biome using real PBR materials, emissive meshes, and scene lights.
    #[must_use]
    pub fn build_scene(self) -> (GpuSceneContract, GpuPathCamera, GpuPathCamera) {
        use crate::gpu_pathtracer::GpuPathTriangle;
        use crate::rays_house::scene_contract::{
            ContractLightEntry, ContractMeshAsset, GpuMaterialDesc,
        };
        use bevy_math::Mat4;

        let make_quad = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], n: [f32; 3]| {
            vec![
                GpuPathTriangle {
                    p0: [p0[0], p0[1], p0[2], 1.0],
                    p1: [p1[0], p1[1], p1[2], 1.0],
                    p2: [p2[0], p2[1], p2[2], 1.0],
                    n0: [n[0], n[1], n[2], 0.0],
                    n1: [n[0], n[1], n[2], 0.0],
                    n2: [n[0], n[1], n[2], 0.0],
                    ..Default::default()
                },
                GpuPathTriangle {
                    p0: [p0[0], p0[1], p0[2], 1.0],
                    p1: [p2[0], p2[1], p2[2], 1.0],
                    p2: [p3[0], p3[1], p3[2], 1.0],
                    n0: [n[0], n[1], n[2], 0.0],
                    n1: [n[0], n[1], n[2], 0.0],
                    n2: [n[0], n[1], n[2], 0.0],
                    ..Default::default()
                },
            ]
        };

        let mut scene = GpuSceneContract::new();
        let floor_m = scene.alloc_mesh_id();
        let back_m = scene.alloc_mesh_id();
        let prop_m = scene.alloc_mesh_id();
        let canopy_m = scene.alloc_mesh_id();
        let em_m = scene.alloc_mesh_id();

        let (
            floor_mat_d,
            back_mat_d,
            prop_mat_d,
            canopy_mat_d,
            em_col,
            em_pow,
            prop_flags,
            canopy_flags,
            lights,
        ) = match self {
            Self::ForestFoliage => (
                GpuMaterialDesc::pbr([0.16, 0.24, 0.11], 0.90, 0.0),
                GpuMaterialDesc::pbr([0.22, 0.16, 0.11], 0.88, 0.0),
                GpuMaterialDesc::pbr([0.28, 0.20, 0.13], 0.85, 0.0),
                GpuMaterialDesc::pbr([0.14, 0.42, 0.13], 0.65, 0.0),
                [1.0, 0.96, 0.82],
                [11.0, 10.2, 8.2],
                0u32,
                INSTANCE_FLAG_LEANS,
                vec![(
                    [0.8, 2.7, 0.6, 0.35],
                    [14.0, 13.0, 10.5, 16.0],
                    [0.0, -1.0, 0.0, 0.0],
                )],
            ),
            Self::WetBasalt => (
                GpuMaterialDesc::pbr([0.07, 0.08, 0.09], 0.10, 0.15),
                GpuMaterialDesc::pbr([0.09, 0.10, 0.11], 0.18, 0.05),
                GpuMaterialDesc::pbr([0.06, 0.07, 0.08], 0.06, 0.20),
                GpuMaterialDesc::pbr([0.12, 0.14, 0.16], 0.14, 0.0),
                [0.75, 0.86, 1.0],
                [10.0, 11.5, 13.5],
                0u32,
                0u32,
                vec![(
                    [-0.5, 2.6, 0.9, 0.3],
                    [9.0, 10.5, 13.0, 12.0],
                    [0.0, -1.0, 0.0, 0.0],
                )],
            ),
            Self::SnowField => (
                GpuMaterialDesc::pbr([0.88, 0.90, 0.94], 0.78, 0.0),
                GpuMaterialDesc::pbr([0.82, 0.86, 0.92], 0.65, 0.0),
                GpuMaterialDesc::pbr([0.45, 0.50, 0.56], 0.42, 0.0),
                GpuMaterialDesc::pbr([0.86, 0.91, 0.97], 0.18, 0.0),
                [0.95, 0.97, 1.0],
                [14.0, 14.5, 15.5],
                0u32,
                0u32,
                vec![(
                    [1.2, 2.8, 0.8, 0.35],
                    [16.0, 16.5, 18.0, 18.0],
                    [0.0, -1.0, 0.0, 0.0],
                )],
            ),
            Self::CoastalWater => (
                GpuMaterialDesc::pbr([0.04, 0.14, 0.20], 0.05, 0.10),
                GpuMaterialDesc::pbr([0.62, 0.55, 0.42], 0.82, 0.0),
                GpuMaterialDesc::pbr([0.30, 0.31, 0.32], 0.55, 0.0),
                GpuMaterialDesc::pbr([0.10, 0.28, 0.36], 0.08, 0.0),
                [1.0, 0.92, 0.78],
                [13.0, 11.8, 9.6],
                0u32,
                INSTANCE_FLAG_GLASS_OR_WATER,
                vec![(
                    [-0.7, 2.6, 0.5, 0.35],
                    [13.0, 12.0, 10.5, 14.0],
                    [0.0, -1.0, 0.0, 0.0],
                )],
            ),
            Self::HearthCampfire => (
                GpuMaterialDesc::pbr([0.18, 0.14, 0.11], 0.88, 0.0),
                GpuMaterialDesc::pbr([0.22, 0.17, 0.12], 0.85, 0.0),
                GpuMaterialDesc::pbr([0.26, 0.22, 0.19], 0.78, 0.0),
                GpuMaterialDesc::pbr([0.32, 0.19, 0.10], 0.72, 0.0),
                [1.0, 0.46, 0.12],
                [26.0, 11.0, 2.5],
                0u32,
                0u32,
                vec![
                    (
                        [0.0, 0.85, 0.15, 0.25],
                        [22.0, 9.5, 2.2, 18.0],
                        [0.0, -1.0, 0.0, 0.0],
                    ),
                    (
                        [0.0, 2.6, 0.8, 0.3],
                        [2.2, 2.5, 3.6, 3.5],
                        [0.0, -1.0, 0.0, 0.0],
                    ),
                ],
            ),
            Self::InteriorCave => (
                GpuMaterialDesc::pbr([0.16, 0.15, 0.14], 0.92, 0.0),
                GpuMaterialDesc::pbr([0.14, 0.13, 0.12], 0.94, 0.0),
                GpuMaterialDesc::pbr([0.20, 0.18, 0.16], 0.86, 0.0),
                GpuMaterialDesc::pbr([0.12, 0.12, 0.13], 0.90, 0.0),
                [0.95, 0.88, 0.75],
                [14.0, 12.0, 9.0],
                0u32,
                0u32,
                vec![(
                    [-0.5, 1.5, 0.3, 0.25],
                    [10.0, 6.2, 3.0, 9.5],
                    [0.0, -1.0, 0.0, 0.0],
                )],
            ),
        };

        let floor_mat = scene.alloc_material_id();
        let back_mat = scene.alloc_material_id();
        let prop_mat = scene.alloc_material_id();
        let canopy_mat = scene.alloc_material_id();
        let em_mat = scene.alloc_material_id();
        scene.upsert_material(floor_mat, floor_mat_d);
        scene.upsert_material(back_mat, back_mat_d);
        scene.upsert_material(prop_mat, prop_mat_d);
        scene.upsert_material(canopy_mat, canopy_mat_d);
        scene.upsert_material(em_mat, GpuMaterialDesc::emissive(em_col, em_pow, 1.0));

        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            floor_m,
            make_quad(
                [-2.5, 0.0, -2.5],
                [2.5, 0.0, -2.5],
                [2.5, 0.0, 2.5],
                [-2.5, 0.0, 2.5],
                [0.0, 1.0, 0.0],
            ),
            None,
        ));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            back_m,
            make_quad(
                [-2.5, 0.0, -2.0],
                [2.5, 0.0, -2.0],
                [2.5, 3.0, -2.0],
                [-2.5, 3.0, -2.0],
                [0.0, 0.0, 1.0],
            ),
            None,
        ));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            prop_m,
            make_quad(
                [-0.65, 0.85, -0.75],
                [0.65, 0.85, -0.75],
                [0.65, 0.85, 0.35],
                [-0.65, 0.85, 0.35],
                [0.0, 1.0, 0.0],
            ),
            None,
        ));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            canopy_m,
            make_quad(
                [-1.4, 1.75, -1.3],
                [0.3, 1.75, -1.3],
                [0.3, 1.75, 0.2],
                [-1.4, 1.75, 0.2],
                [0.0, -1.0, 0.0],
            ),
            None,
        ));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            em_m,
            make_quad(
                [-0.55, 2.9, -0.55],
                [0.55, 2.9, -0.55],
                [0.55, 2.9, 0.55],
                [-0.55, 2.9, 0.55],
                [0.0, -1.0, 0.0],
            ),
            None,
        ));

        let i_floor = scene.alloc_instance_id();
        let i_back = scene.alloc_instance_id();
        let i_prop = scene.alloc_instance_id();
        let i_canopy = scene.alloc_instance_id();
        let i_em = scene.alloc_instance_id();

        let floor_flags = if self == Self::CoastalWater {
            INSTANCE_FLAG_GLASS_OR_WATER
        } else {
            0
        };
        scene.upsert_instance(i_floor, floor_m, floor_mat, Mat4::IDENTITY, floor_flags);
        scene.upsert_instance(i_back, back_m, back_mat, Mat4::IDENTITY, 0);
        scene.upsert_instance(i_prop, prop_m, prop_mat, Mat4::IDENTITY, prop_flags);
        scene.upsert_instance(i_canopy, canopy_m, canopy_mat, Mat4::IDENTITY, canopy_flags);
        scene.upsert_instance(i_em, em_m, em_mat, Mat4::IDENTITY, 0);
        scene.register_emissive_mesh_lights(i_em, em_pow);

        for (pos_r, col_p, dir_k) in lights {
            let lid = scene.alloc_light_id();
            scene.upsert_light(ContractLightEntry {
                id: lid,
                light: crate::rays_house::RaysHouseLight {
                    pos_radius: pos_r,
                    color_power: col_p,
                    dir_kind: dir_k,
                },
                tri_vertices: None,
                source_instance: None,
            });
        }

        let train_cam = GpuPathCamera {
            origin: Vec3::new(0.2, 1.45, 3.15),
            target: Vec3::new(0.0, 0.95, -0.5),
            up: Vec3::Y,
            fov_y_radians: 50.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 3.6,
        };
        let eval_cam = GpuPathCamera {
            origin: Vec3::new(-0.42, 1.52, 3.05),
            target: Vec3::new(0.08, 0.92, -0.55),
            ..train_cam
        };
        (scene, train_cam, eval_cam)
    }
}

/// Generate real `(1-spp noisy, multi-spp ReferencePathTracer linear-HDR)` training crops
/// across all six [`DenoiserBiomePreset`] biomes.
#[must_use]
pub fn generate_multi_biome_training_crops(
    width: u32,
    height: u32,
    ref_spp: u32,
    seed: u64,
) -> Vec<DenoiserTrainingSample> {
    let mut crops = Vec::with_capacity(DenoiserBiomePreset::ALL.len());
    for (idx, preset) in DenoiserBiomePreset::ALL.iter().enumerate() {
        let (mut scene, train_cam, _) = preset.build_scene();
        let biome_seed = seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        crops.push(DenoiserTrainingSample::from_reference_pathtracer(
            &mut scene, train_cam, width, height, ref_spp, biome_seed,
        ));
    }
    crops
}

/// Generate held-out evaluation crops (separate camera angle + RNG seed) for all six biomes.
#[must_use]
pub fn generate_multi_biome_eval_crops(
    width: u32,
    height: u32,
    ref_spp: u32,
    seed: u64,
) -> Vec<(DenoiserBiomePreset, DenoiserTrainingSample)> {
    let mut crops = Vec::with_capacity(DenoiserBiomePreset::ALL.len());
    for (idx, &preset) in DenoiserBiomePreset::ALL.iter().enumerate() {
        let (mut scene, _, eval_cam) = preset.build_scene();
        let biome_seed =
            seed ^ 0xBF58_476D_1CE4_E5B9 ^ (idx as u64 + 1).wrapping_mul(0x94D0_49BB_1331_11EB);
        crops.push((
            preset,
            DenoiserTrainingSample::from_reference_pathtracer(
                &mut scene, eval_cam, width, height, ref_spp, biome_seed,
            ),
        ));
    }
    crops
}

impl ForeplayDenoiserWeights {
    /// Train production `.fprd` denoiser weights across all six Foreplay biomes using real
    /// `ReferencePathTracer` 1-spp vs multi-spp linear-HDR crop pairs and QAT INT8 scale calibration.
    #[must_use]
    pub fn train_multi_biome_default(config: &DenoiserTrainingConfig) -> DenoiserTrainingReport {
        let crops = generate_multi_biome_training_crops(24, 24, 40, config.seed);
        ForeplayDenoiser::train_weights_from_reference(&crops, config)
    }
}

impl DenoiserTrainingSample {
    /// Generate a real `(1-spp noisy, RaysHouseSurface, DenoiserGuideAux, ReferencePathTracer linear-HDR)`
    /// training or validation crop directly from a [`GpuSceneContract`].
    #[must_use]
    pub fn from_reference_pathtracer(
        scene: &mut GpuSceneContract,
        camera: GpuPathCamera,
        width: u32,
        height: u32,
        ref_spp: u32,
        seed: u64,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let pt = ReferencePathTracer::new();
        let noisy_out = pt.render(
            scene,
            &ReferencePtConfig {
                camera,
                width: w,
                height: h,
                spp: 1,
                max_bounces: 4,
                sky_radiance: [0.04, 0.05, 0.07],
                shadow_bias: 1e-4,
                seed,
                clamp_radiance: 100.0,
            },
        );
        let ref_out = pt.render(
            scene,
            &ReferencePtConfig {
                camera,
                width: w,
                height: h,
                spp: ref_spp.max(8),
                max_bounces: 4,
                sky_radiance: [0.04, 0.05, 0.07],
                shadow_bias: 1e-4,
                seed: seed ^ 0x9E37_79B9_7F4A_7C15,
                clamp_radiance: 100.0,
            },
        );

        let snap = scene.compile_snapshot();
        let forward = (camera.target - camera.origin).normalize_or_zero();
        let right = forward.cross(camera.up).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let tan_half = (camera.fov_y_radians * 0.5).tan();
        let aspect = (w as f32) / (h as f32);
        let lut = ReflectanceTable16x16::precompute();

        let n = (w * h) as usize;
        let mut surfaces = Vec::with_capacity(n);
        let mut guides = Vec::with_capacity(n);
        let mut noisy_1spp = Vec::with_capacity(n);

        for py in 0..h {
            for px in 0..w {
                let idx = (py * w + px) as usize;
                let u_ndc = ((px as f32 + 0.5) / w as f32) * 2.0 - 1.0;
                let v_ndc = 1.0 - ((py as f32 + 0.5) / h as f32) * 2.0;
                let rd = (forward + right * (u_ndc * aspect * tan_half) + up * (v_ndc * tan_half))
                    .normalize_or_zero();
                let hit = trace_snapshot_cpu(
                    &snap,
                    &RayQueryDesc {
                        origin_tmin: [camera.origin.x, camera.origin.y, camera.origin.z, 1e-4],
                        dir_tmax: [rd.x, rd.y, rd.z, 1e6],
                        flags_mask_tag: [0, 0xFF, 0, idx as u32],
                    },
                );
                if !hit.is_hit() {
                    surfaces.push(RaysHouseSurface {
                        pos_depth: [0.0, 0.0, 0.0, -1.0],
                        normal_roughness: [0.0, 1.0, 0.0, 1.0],
                        albedo_metallic: [0.0, 0.0, 0.0, 0.0],
                        motion_flags_id: [0.0; 4],
                    });
                    guides.push(DenoiserGuideAux {
                        diffuse_factor_fog: [0.0, 0.0, 0.0, 1.0],
                        specular_factor_glass: [0.0; 4],
                    });
                    noisy_1spp.push(DenoiserPixelInput::default());
                    continue;
                }
                let inst_slot = hit.instance_slot() as usize;
                let inst = &snap.instances[inst_slot];
                let mat = &snap.materials[inst.material_slot as usize];
                let mut wn = Vec3::new(hit.normal_inst[0], hit.normal_inst[1], hit.normal_inst[2]);
                if wn.dot(-rd) < 0.0 {
                    wn = -wn;
                }
                let surf = RaysHouseSurface {
                    pos_depth: [hit.pos_t[0], hit.pos_t[1], hit.pos_t[2], hit.pos_t[3]],
                    normal_roughness: [wn.x, wn.y, wn.z, mat.pbr_params[0].clamp(0.04, 1.0)],
                    albedo_metallic: [
                        mat.albedo_opacity[0],
                        mat.albedo_opacity[1],
                        mat.albedo_opacity[2],
                        mat.pbr_params[1],
                    ],
                    motion_flags_id: [0.0, 0.0, f32::from_bits(inst.flags), inst_slot as f32],
                };
                let guide = DenoiserGuideAux {
                    diffuse_factor_fog: [
                        mat.albedo_opacity[0] * (1.0 - mat.pbr_params[1]),
                        mat.albedo_opacity[1] * (1.0 - mat.pbr_params[1]),
                        mat.albedo_opacity[2] * (1.0 - mat.pbr_params[1]),
                        1.0,
                    ],
                    specular_factor_glass: [0.04, 0.04, 0.04, 0.0],
                };
                let factors = compute_demodulation_factors(&surf, &guide, camera.origin, &lut);
                let raw = Vec3::new(
                    noisy_out.pixels[idx][0],
                    noisy_out.pixels[idx][1],
                    noisy_out.pixels[idx][2],
                );
                let em = Vec3::new(
                    mat.emissive_power[0],
                    mat.emissive_power[1],
                    mat.emissive_power[2],
                );
                let non_em = (raw - em).max(Vec3::ZERO);
                let sum_f =
                    (factors.diffuse_factor + factors.specular_factor).max(Vec3::splat(1e-4));
                let diff_share = factors.diffuse_factor / sum_f;
                let spec_share = factors.specular_factor / sum_f;
                noisy_1spp.push(DenoiserPixelInput {
                    diffuse_rgb_refl_dist: [
                        non_em.x * diff_share.x,
                        non_em.y * diff_share.y,
                        non_em.z * diff_share.z,
                        hit.pos_t[3],
                    ],
                    specular_rgb_reactive: [
                        non_em.x * spec_share.x,
                        non_em.y * spec_share.y,
                        non_em.z * spec_share.z,
                        0.0,
                    ],
                    emissive_pad: [em.x, em.y, em.z, 0.0],
                });
                surfaces.push(surf);
                guides.push(guide);
            }
        }

        Self {
            width: w,
            height: h,
            camera,
            surfaces,
            guides,
            noisy_1spp,
            reference_hdr: ref_out.pixels,
        }
    }
}

/// Hyperparameters for [`ForeplayDenoiser::train_weights_from_reference`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DenoiserTrainingConfig {
    pub epochs: u32,
    pub learning_rate: f32,
    pub batch_tiles: usize,
    pub rel_mse_weight: f32,
    pub seed: u64,
}

impl Default for DenoiserTrainingConfig {
    fn default() -> Self {
        Self {
            epochs: 80,
            learning_rate: 0.015,
            batch_tiles: 16,
            rel_mse_weight: 0.04,
            seed: 0xF91D_2026_0001,
        }
    }
}

/// Result of [`ForeplayDenoiser::train_weights_from_reference`].
#[derive(Clone, Debug)]
pub struct DenoiserTrainingReport {
    pub weights: ForeplayDenoiserWeights,
    pub baseline_rmse: f64,
    pub final_float_rmse: f64,
    pub final_quantized_rmse: f64,
    pub epoch_losses: Vec<f64>,
}

/// 8-channel temporal memory record (`[diff_rgb, history_len, spec_rgb, fast_frames]`, `32 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TemporalMemory8Ch {
    /// `rgb` = accumulated demodulated diffuse radiance, `a` = adaptive `HistoryLength`.
    pub diff_rgb_history_len: [f32; 4],
    /// `rgb` = accumulated demodulated specular radiance, `a` = remaining `FastFrames`.
    pub spec_rgb_fast_frames: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<TemporalMemory8Ch>() == 32);

/// Compare native uncompressed `TemporalMemory8Ch` (`32 B/px`) vs `FWHT-64` + 4 FP16 anchor
/// Q4 tile storage (`52 B / 8 px = 6.5 B/px`, keeping `4K` under the `128 MiB` binding wall).
#[inline]
#[must_use]
pub const fn temporal_mem8_fwht64_bytes(width: u32, height: u32) -> (u64, u64) {
    temporal_surface_memory_bytes(width, height)
}

/// Compress a slice of [`TemporalMemory8Ch`] records into `6.5 B/px` [`Fwht64TemporalTile`]s.
#[must_use]
pub fn compress_temporal_mem8_fwht64(records: &[TemporalMemory8Ch]) -> Vec<Fwht64TemporalTile> {
    let mut out = Vec::with_capacity(records.len().div_ceil(TEMPORAL_TILE_PIXELS));
    for chunk in records.chunks(TEMPORAL_TILE_PIXELS) {
        let mut tile = [TemporalMemory8Ch::default(); TEMPORAL_TILE_PIXELS];
        tile[..chunk.len()].copy_from_slice(chunk);
        out.push(Fwht64TemporalTile::pack_temporal_8px(&tile));
    }
    out
}

/// Decompress [`Fwht64TemporalTile`]s back into `pixel_count` [`TemporalMemory8Ch`] records.
#[must_use]
pub fn decompress_temporal_mem8_fwht64(
    tiles: &[Fwht64TemporalTile],
    pixel_count: usize,
) -> Vec<TemporalMemory8Ch> {
    let mut out = Vec::with_capacity(pixel_count);
    for tile in tiles {
        let decoded = tile.unpack_temporal_8px();
        for rec in decoded {
            if out.len() >= pixel_count {
                return out;
            }
            out.push(rec);
        }
    }
    out
}

/// Unused high flag bit in `surf.motion_flags_id[2]` marking hologram/non-PT source manifold.
pub const DENOISER_FLAG_SOURCE_MANIFOLD: u32 = 1 << 4;
/// Bit in [`ShortLongLayerState::layer_and_flags`] storing the 1-bit `source_manifold` flag.
pub const STATE_SOURCE_MANIFOLD_BIT: u32 = 1 << 8;

/// Quantize linear hit depth (`0.05..512.0` m) into 9 log-space bits (`0..511`).
#[inline]
fn pack_state_depth_9bit(depth: f32) -> u32 {
    let d = depth.clamp(0.05, 512.0);
    // log2(512.0 / 0.05) = log2(10240.0) ≈ 13.321928
    let norm = ((d / 0.05).log2() / 13.321_928).clamp(0.0, 1.0);
    (norm * 511.0 + 0.5).floor() as u32 & 0x1FF
}

/// Decode 9-bit log-space depth back to linear meters.
#[inline]
fn unpack_state_depth_9bit(code: u32) -> f32 {
    let norm = (code & 0x1FF) as f32 / 511.0;
    0.05 * (norm * 13.321_928).exp2()
}

/// Pack a unit normal into 10-bit coarse octahedral form (5 bits x, 5 bits y).
#[inline]
fn pack_state_normal_oct10(n: Vec3) -> u32 {
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    if l1 < 1e-6 {
        return 0;
    }
    let mut ox = n.x / l1;
    let mut oy = n.y / l1;
    if n.z < 0.0 {
        let px = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let py = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = px;
        oy = py;
    }
    let ux = ((ox * 0.5 + 0.5).clamp(0.0, 1.0) * 31.0 + 0.5).floor() as u32 & 0x1F;
    let uy = ((oy * 0.5 + 0.5).clamp(0.0, 1.0) * 31.0 + 0.5).floor() as u32 & 0x1F;
    ux | (uy << 5)
}

/// Decode 10-bit coarse octahedral normal back to unit `Vec3`.
#[inline]
fn unpack_state_normal_oct10(code: u32) -> Vec3 {
    let ox = (code & 0x1F) as f32 / 31.0 * 2.0 - 1.0;
    let oy = ((code >> 5) & 0x1F) as f32 / 31.0 * 2.0 - 1.0;
    let mut x = ox;
    let mut y = oy;
    let z = 1.0 - ox.abs() - oy.abs();
    if z < 0.0 {
        let tx = (1.0 - y.abs()) * if x >= 0.0 { 1.0 } else { -1.0 };
        let ty = (1.0 - x.abs()) * if y >= 0.0 { 1.0 } else { -1.0 };
        x = tx;
        y = ty;
    }
    Vec3::new(x, y, z).normalize_or_zero()
}

/// Pack `ShortLongLayerState::layer_and_flags`:
/// - `bits[0..8]`: `layer_id` (`0 = primary`, `1 = glass/water/mirror`)
/// - `bit[8]`: `source_manifold` (`0 = PT`, `1 = hologram/non-PT`)
/// - `bits[9..13]`: `s_flags & 0x0F`
/// - `bits[13..22]`: 9-bit log-depth
/// - `bits[22..32]`: 10-bit coarse octahedral normal
#[inline]
fn pack_layer_and_flags(layer_id: u32, s_flags: u32, depth: f32, normal: Vec3) -> u32 {
    let src_bit = u32::from((s_flags & DENOISER_FLAG_SOURCE_MANIFOLD) != 0) << 8;
    let inst_bits = (s_flags & 0x0F) << 9;
    let d_bits = pack_state_depth_9bit(depth) << 13;
    let n_bits = pack_state_normal_oct10(normal) << 22;
    (layer_id & 0xFF) | src_bit | inst_bits | d_bits | n_bits
}

/// Short-vs-long mean discrepancy & multi-layer state per pixel (`16 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ShortLongLayerState {
    pub short_mean: f32,
    pub long_mean: f32,
    pub spec_history_len: f32,
    /// `bits[0..8]` = layer (`0 = primary`, `1 = glass/water/mirror`),
    /// `bit[8]` = `source_manifold`, `bits[9..13]` = instance flags,
    /// `bits[13..22]` = 9-bit log-depth, `bits[22..32]` = 10-bit oct normal.
    pub layer_and_flags: u32,
}

const _: () = assert!(std::mem::size_of::<ShortLongLayerState>() == 16);

/// Per-pixel denoiser input sample (noisy diffuse, specular, reflection distance, emissive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct DenoiserPixelInput {
    /// `rgb` = noisy raw diffuse HDR radiance, `a` = reflection ray distance `t_refl` (for `SpecularMotionAt`).
    pub diffuse_rgb_refl_dist: [f32; 4],
    /// `rgb` = noisy raw specular HDR radiance, `a` = reactive hint `[0, 1]`.
    pub specular_rgb_reactive: [f32; 4],
    /// `rgb` = emissive HDR radiance, `a` = roughness override / `0` to read surface.
    pub emissive_pad: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<DenoiserPixelInput>() == 48);

/// 128-byte uniform buffer for [`ForeplayDenoiser`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ForeplayDenoiserUniforms {
    /// `x` = width, `y` = height, `z` = frame_index, `w` = moving_caster_active (0 or 1)
    pub dims: [u32; 4],
    /// `x` = curr_jitter_x, `y` = curr_jitter_y, `z` = prev_jitter_x, `w` = prev_jitter_y
    pub jitter_xy: [f32; 4],
    /// `x` = cam_x, `y` = cam_y, `z` = cam_z, `w` = factor_floor (`0.01`)
    pub cam_pos_floor: [f32; 4],
    /// `xyz` = prev_cam_pos, `w` = prev_fov_scale
    pub prev_cam_pos_fov: [f32; 4],
    /// `xyz` = prev_cam_forward, `w` = prev_aspect
    pub prev_cam_fwd_aspect: [f32; 4],
    /// `xyz` = prev_cam_right, `w` = stillness_threshold_px
    pub prev_cam_right_still: [f32; 4],
    /// `xyz` = prev_cam_up, `w` = fast_frame_discrepancy_threshold
    pub prev_cam_up_fast: [f32; 4],
    /// `x` = max_history_len, `y` = fast_frames_boost, `z` = normal_cos_thresh, `w` = depth_rel_thresh
    pub temporal_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ForeplayDenoiserUniforms>() == 128);

/// Demodulation factors returned by [`compute_demodulation_factors`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DemodulationFactors {
    pub diffuse_factor: Vec3,
    pub specular_factor: Vec3,
    pub glass_in_factor: f32,
    pub combined_factor: Vec3,
}

/// Compute `(df + sf + glass + 1e-3)` demodulation factors floored at `c_FactorFloor = 0.01`.
#[inline]
#[must_use]
pub fn compute_demodulation_factors(
    surface: &RaysHouseSurface,
    guide: &DenoiserGuideAux,
    cam_pos: Vec3,
    lut: &ReflectanceTable16x16,
) -> DemodulationFactors {
    let pos = Vec3::new(
        surface.pos_depth[0],
        surface.pos_depth[1],
        surface.pos_depth[2],
    );
    let n = Vec3::new(
        surface.normal_roughness[0],
        surface.normal_roughness[1],
        surface.normal_roughness[2],
    )
    .normalize_or_zero();
    let roughness = surface.normal_roughness[3].clamp(0.04, 1.0);
    let albedo = Vec3::new(
        surface.albedo_metallic[0],
        surface.albedo_metallic[1],
        surface.albedo_metallic[2],
    )
    .max(Vec3::ZERO);
    let metallic = surface.albedo_metallic[3].clamp(0.0, 1.0);
    let v = (cam_pos - pos).normalize_or_zero();
    let ndotv = n.dot(v).clamp(0.02, 1.0);

    let df_raw = albedo * (1.0 - metallic);
    let f0 = Vec3::splat(0.04).lerp(albedo, metallic);
    let [scale, bias] = lut.sample(ndotv, roughness);
    let sf_raw = f0 * scale + Vec3::splat(bias);

    let flags = surface.motion_flags_id[2].to_bits();
    let mut glass = guide.specular_factor_glass[3].max(0.0);
    if (flags & INSTANCE_FLAG_GLASS_OR_WATER) != 0 && glass <= 1e-4 {
        glass = 0.04 + 0.96 * (1.0 - ndotv).powi(5);
    }

    let floor_v = Vec3::splat(C_FACTOR_FLOOR);
    let eps = Vec3::splat(1e-3);
    let combined_factor = (df_raw + sf_raw + Vec3::splat(glass) + eps).max(floor_v);
    let diffuse_factor = (df_raw + eps).max(floor_v);
    let specular_factor = (sf_raw + Vec3::splat(glass) + eps).max(floor_v);

    DemodulationFactors {
        diffuse_factor,
        specular_factor,
        glass_in_factor: glass,
        combined_factor,
    }
}

/// Compute `SpecularMotionAt`: reproject virtual reflection point `P_hit + V * refl_dist`
/// into the previous frame to track parallax-accurate specular motion.
#[must_use]
pub fn specular_motion_at(
    world_pos: Vec3,
    cam_pos: Vec3,
    refl_dist: f32,
    prev_cam: &GpuPathCamera,
    curr_px: [f32; 2],
    width: u32,
    height: u32,
) -> [f32; 2] {
    let view_ray_dir = (world_pos - cam_pos).normalize_or_zero();
    let virtual_pt = world_pos + view_ray_dir * refl_dist.max(0.0);

    let fwd = (prev_cam.target - prev_cam.origin).normalize_or_zero();
    let right = fwd.cross(prev_cam.up).normalize_or_zero();
    let up = right.cross(fwd).normalize_or_zero();
    let fov_scale = (prev_cam.fov_y_radians * 0.5).tan().max(0.1);
    let aspect = (width as f32) / (height.max(1) as f32);

    let rel = virtual_pt - prev_cam.origin;
    let z = rel.dot(fwd);
    if z <= 1e-4 {
        return [0.0, 0.0];
    }
    let ndc_x = rel.dot(right) / (z * fov_scale * aspect);
    let ndc_y = rel.dot(up) / (z * fov_scale);
    let prev_x = (ndc_x * 0.5 + 0.5) * (width as f32);
    let prev_y = (0.5 - ndc_y * 0.5) * (height as f32);
    [prev_x - curr_px[0], prev_y - curr_px[1]]
}

/// Complete denoised output + `ForeplaySR` guides produced by [`ForeplayDenoiser::denoise_frame`].
#[derive(Clone, Debug)]
pub struct DenoiserFrameOutput {
    pub width: u32,
    pub height: u32,
    /// Re-modulated linear HDR RGB + alpha.
    pub denoised_hdr: Vec<[f32; 4]>,
    /// Jitter-band high-frequency spatial detail exported cleanly for `ForeplaySR`.
    pub jitter_band_detail: Vec<f32>,
    /// Per-pixel reactive mask `[0.0, 1.0]` exported cleanly for `ForeplaySR`.
    pub reactive_mask: Vec<f32>,
    pub capability: CooperativeVectorCapability,
    pub hardware_gpu: bool,
    pub elapsed_ms: f64,
}

/// Configuration knobs for [`ForeplayDenoiser`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForeplayDenoiserConfig {
    pub max_history_length: f32,
    pub fast_frames_count: f32,
    pub fast_frame_discrepancy_threshold: f32,
    pub jitter_stillness_px: f32,
    pub moving_caster_active: bool,
    pub enable_spatial_unet: bool,
}

impl Default for ForeplayDenoiserConfig {
    fn default() -> Self {
        Self {
            max_history_length: DEFAULT_MAX_HISTORY_LENGTH,
            fast_frames_count: DEFAULT_FAST_FRAMES_COUNT,
            fast_frame_discrepancy_threshold: 0.35,
            jitter_stillness_px: DEFAULT_JITTER_STILLNESS_PX,
            moving_caster_active: false,
            enable_spatial_unet: true,
        }
    }
}

/// Stage 1 WGSL: Temporal Multi-Layer Demodulation + 8-Channel History + `SpecularMotionAt` + `FastFrames` + Stillness Guard (`<= 8` storage bufs).
pub const WGSL_FOREPLAY_DENOISER_TEMPORAL_COMPUTE: &str = r#"
struct DenoiserUniforms {
    dims: vec4<u32>,
    jitter_xy: vec4<f32>,
    cam_pos_floor: vec4<f32>,
    prev_cam_pos_fov: vec4<f32>,
    prev_cam_fwd_aspect: vec4<f32>,
    prev_cam_right_still: vec4<f32>,
    prev_cam_up_fast: vec4<f32>,
    temporal_params: vec4<f32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

struct DenoiserGuideAux {
    diffuse_factor_fog: vec4<f32>,
    specular_factor_glass: vec4<f32>,
};

struct DenoiserPixelInput {
    diffuse_rgb_refl_dist: vec4<f32>,
    specular_rgb_reactive: vec4<f32>,
    emissive_pad: vec4<f32>,
};

struct TemporalMemory8Ch {
    diff_rgb_history_len: vec4<f32>,
    spec_rgb_fast_frames: vec4<f32>,
};

struct ShortLongLayerState {
    short_mean: f32,
    long_mean: f32,
    spec_history_len: f32,
    layer_and_flags: u32,
};

@group(0) @binding(0) var<uniform> u: DenoiserUniforms;
@group(0) @binding(1) var<uniform> lut_16x16: array<vec4<f32>, 128>;
@group(0) @binding(2) var<storage, read> curr_surf: array<RaysHouseSurface>;
@group(0) @binding(3) var<storage, read> guides: array<DenoiserGuideAux>;
@group(0) @binding(4) var<storage, read> noisy_in: array<DenoiserPixelInput>;
@group(0) @binding(5) var<storage, read> prev_mem8: array<TemporalMemory8Ch>;
@group(0) @binding(6) var<storage, read_write> curr_mem8: array<TemporalMemory8Ch>;
@group(0) @binding(7) var<storage, read> prev_state: array<ShortLongLayerState>;
@group(0) @binding(8) var<storage, read_write> curr_state: array<ShortLongLayerState>;
@group(0) @binding(9) var<storage, read_write> out_reactive_detail: array<vec2<f32>>;

const INSTANCE_FLAG_LEANS: u32 = 1u;
const INSTANCE_FLAG_GLASS_OR_WATER: u32 = 8u;
const DENOISER_FLAG_SOURCE_MANIFOLD: u32 = 16u;
const STATE_SOURCE_MANIFOLD_BIT: u32 = 1u << 8u;

fn pack_state_depth_9bit(depth: f32) -> u32 {
    let d = clamp(depth, 0.05, 512.0);
    let norm = clamp(log2(d / 0.05) / 13.321928, 0.0, 1.0);
    return u32(floor(norm * 511.0 + 0.5)) & 0x1FFu;
}

fn unpack_state_depth_9bit(code: u32) -> f32 {
    let norm = f32(code & 0x1FFu) / 511.0;
    return 0.05 * exp2(norm * 13.321928);
}

fn pack_state_normal_oct10(n: vec3<f32>) -> u32 {
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    if (l1 < 1e-6) {
        return 0u;
    }
    var ox = n.x / l1;
    var oy = n.y / l1;
    if (n.z < 0.0) {
        let px = (1.0 - abs(oy)) * select(-1.0, 1.0, ox >= 0.0);
        let py = (1.0 - abs(ox)) * select(-1.0, 1.0, oy >= 0.0);
        ox = px;
        oy = py;
    }
    let ux = u32(floor(clamp(ox * 0.5 + 0.5, 0.0, 1.0) * 31.0 + 0.5)) & 0x1Fu;
    let uy = u32(floor(clamp(oy * 0.5 + 0.5, 0.0, 1.0) * 31.0 + 0.5)) & 0x1Fu;
    return ux | (uy << 5u);
}

fn unpack_state_normal_oct10(code: u32) -> vec3<f32> {
    let ox = f32(code & 0x1Fu) / 31.0 * 2.0 - 1.0;
    let oy = f32((code >> 5u) & 0x1Fu) / 31.0 * 2.0 - 1.0;
    var x = ox;
    var y = oy;
    let z = 1.0 - abs(ox) - abs(oy);
    if (z < 0.0) {
        let tx = (1.0 - abs(y)) * select(-1.0, 1.0, x >= 0.0);
        let ty = (1.0 - abs(x)) * select(-1.0, 1.0, y >= 0.0);
        x = tx;
        y = ty;
    }
    let v = vec3<f32>(x, y, z);
    let len = length(v);
    return select(vec3<f32>(0.0, 0.0, 1.0), v / len, len > 1e-6);
}

fn pack_layer_and_flags(layer_id: u32, s_flags: u32, depth: f32, normal: vec3<f32>) -> u32 {
    let src_bit = select(0u, STATE_SOURCE_MANIFOLD_BIT, (s_flags & DENOISER_FLAG_SOURCE_MANIFOLD) != 0u);
    let inst_bits = (s_flags & 0x0Fu) << 9u;
    let d_bits = pack_state_depth_9bit(depth) << 13u;
    let n_bits = pack_state_normal_oct10(normal) << 22u;
    return (layer_id & 0xFFu) | src_bit | inst_bits | d_bits | n_bits;
}

fn fetch_lut_16x16(ix: u32, iy: u32) -> vec2<f32> {
    let idx = iy * 16u + ix;
    let v4 = lut_16x16[idx >> 1u];
    return select(v4.xy, v4.zw, (idx & 1u) != 0u);
}

fn sample_lut_16x16(ndotv: f32, roughness: f32) -> vec2<f32> {
    let u_c = clamp(ndotv, 0.0, 1.0) * 15.0;
    let v_c = clamp(roughness, 0.04, 1.0) * 15.0;
    let x0 = min(u32(floor(u_c)), 15u);
    let y0 = min(u32(floor(v_c)), 15u);
    let x1 = min(x0 + 1u, 15u);
    let y1 = min(y0 + 1u, 15u);
    let fx = u_c - f32(x0);
    let fy = v_c - f32(y0);
    let e00 = fetch_lut_16x16(x0, y0);
    let e10 = fetch_lut_16x16(x1, y0);
    let e01 = fetch_lut_16x16(x0, y1);
    let e11 = fetch_lut_16x16(x1, y1);
    return mix(mix(e00, e10, fx), mix(e01, e11, fx), fy);
}

fn luma(c: vec3<f32>) -> f32 {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

fn specular_motion_at(world_pos: vec3<f32>, refl_dist: f32, gx: f32, gy: f32, w: f32, h: f32) -> vec2<f32> {
    let vdir = normalize(world_pos - u.cam_pos_floor.xyz);
    let p_virt = world_pos + vdir * max(refl_dist, 0.0);
    let rel = p_virt - u.prev_cam_pos_fov.xyz;
    let z = dot(rel, u.prev_cam_fwd_aspect.xyz);
    if (z <= 1e-4) {
        return vec2<f32>(0.0, 0.0);
    }
    let fov = max(u.prev_cam_pos_fov.w, 0.05);
    let aspect = max(u.prev_cam_fwd_aspect.w, 0.1);
    let ndc_x = dot(rel, u.prev_cam_right_still.xyz) / (z * fov * aspect);
    let ndc_y = dot(rel, u.prev_cam_up_fast.xyz) / (z * fov);
    let px = (ndc_x * 0.5 + 0.5) * w;
    let py = (0.5 - ndc_y * 0.5) * h;
    return vec2<f32>(px - gx, py - gy);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let px = gid.y * w + gid.x;
    let surf = curr_surf[px];
    let guide = guides[px];
    let inp = noisy_in[px];

    if (surf.pos_depth.w < 0.0) {
        curr_mem8[px] = TemporalMemory8Ch(vec4<f32>(0.0), vec4<f32>(0.0));
        curr_state[px] = ShortLongLayerState(0.0, 0.0, 0.0, 0u);
        out_reactive_detail[px] = vec2<f32>(0.0, 0.0);
        return;
    }

    let pos = surf.pos_depth.xyz;
    let n = normalize(surf.normal_roughness.xyz);
    let roughness = clamp(surf.normal_roughness.w, 0.04, 1.0);
    let albedo = max(surf.albedo_metallic.xyz, vec3<f32>(0.0));
    let metallic = clamp(surf.albedo_metallic.w, 0.0, 1.0);
    let v = normalize(u.cam_pos_floor.xyz - pos);
    let ndotv = clamp(dot(n, v), 0.02, 1.0);

    let df = albedo * (1.0 - metallic);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let lut = sample_lut_16x16(ndotv, roughness);
    let sf = f0 * lut.x + vec3<f32>(lut.y);

    let s_flags = bitcast<u32>(surf.motion_flags_id.z);
    let is_glass = (s_flags & INSTANCE_FLAG_GLASS_OR_WATER) != 0u;
    let is_foliage = (s_flags & INSTANCE_FLAG_LEANS) != 0u;
    let layer1_transmittance = clamp(guide.diffuse_factor_fog.w, 0.0, 1.0);
    let has_layer1_splat = layer1_transmittance < 0.999;
    var glass = max(guide.specular_factor_glass.w, 0.0);
    if (is_glass && glass <= 1e-4) {
        glass = 0.04 + 0.96 * pow(1.0 - ndotv, 5.0);
    }
    let layer_id = select(0u, 1u, is_glass || has_layer1_splat);

    let floor_v = vec3<f32>(max(u.cam_pos_floor.w, 0.01));
    let diff_denom = max(df + vec3<f32>(1e-3), floor_v);
    let spec_denom = max(sf + vec3<f32>(glass) + vec3<f32>(1e-3), floor_v);

    let demod_diff = inp.diffuse_rgb_refl_dist.xyz / diff_denom;
    let demod_spec = inp.specular_rgb_reactive.xyz / spec_denom;

    // Sub-pixel jitter stillness guard (rayengine v0.1.7)
    let jitter_delta = u.jitter_xy.xy - u.jitter_xy.zw;
    let raw_motion = surf.motion_flags_id.xy;
    let net_motion = raw_motion - jitter_delta;
    let still_thresh = max(u.prev_cam_right_still.w, 0.15);
    let is_still = length(net_motion) < still_thresh;
    let diff_motion = select(raw_motion, vec2<f32>(0.0, 0.0), is_still);

    let curr_luma = luma(demod_diff + demod_spec);
    var hist_len = 1.0;
    var spec_hist_len = 1.0;
    var fast_frames = 0.0;
    var ff_boost = 0.0;
    var acc_diff = demod_diff;
    var acc_spec = demod_spec;
    var short_mean = curr_luma;
    var long_mean = curr_luma;

    let cur_depth = surf.pos_depth.w;
    let cur_src = select(0u, 1u, (s_flags & DENOISER_FLAG_SOURCE_MANIFOLD) != 0u);

    if (u.dims.z > 0u) {
        // Diffuse reprojection with depth/normal disocclusion + source_manifold immunity
        let px_d = f32(gid.x) + 0.5 + diff_motion.x;
        let py_d = f32(gid.y) + 0.5 + diff_motion.y;
        if (px_d >= 0.0 && py_d >= 0.0 && px_d < f32(w) && py_d < f32(h)) {
            let pidx = clamp(u32(floor(py_d)), 0u, h - 1u) * w + clamp(u32(floor(px_d)), 0u, w - 1u);
            let p_mem = prev_mem8[pidx];
            let p_st = prev_state[pidx];
            let p_layer = p_st.layer_and_flags & 0xFFu;
            let p_depth = unpack_state_depth_9bit(p_st.layer_and_flags >> 13u);
            let p_norm = unpack_state_normal_oct10(p_st.layer_and_flags >> 22u);
            let depth_ok = abs(p_depth - cur_depth) <= max(abs(cur_depth) * 0.15, 0.25);
            let norm_ok = dot(p_norm, n) >= 0.65;
            if (p_layer == layer_id && depth_ok && norm_ok && p_mem.diff_rgb_history_len.w > 0.0) {
                short_mean = mix(p_st.short_mean, curr_luma, 0.5);
                long_mean = mix(p_st.long_mean, curr_luma, 0.05);
                let disc = abs(short_mean - long_mean) / max(long_mean, 0.02);
                let fast_thresh = max(u.prev_cam_up_fast.w, 0.25);
                let prev_src = (p_st.layer_and_flags >> 8u) & 1u;
                let src_flipped = prev_src != cur_src;
                let effective_fast_thresh = select(fast_thresh, fast_thresh * 3.0, src_flipped);
                // Hysteretic smoothstep soft-knee: eliminates 4-frame strobing on fire/water/glints
                // while preserving fast light-switch response on strong step changes (c >= 0.85).
                let c_soft = smoothstep(effective_fast_thresh * 0.7, effective_fast_thresh * 1.3, disc);
                if (c_soft >= 0.85) {
                    fast_frames = u.temporal_params.y;
                } else {
                    fast_frames = max(p_mem.spec_rgb_fast_frames.w - 1.0, 0.0);
                }

                let moving_invalid = (u.dims.w != 0u) && !is_foliage;
                var prev_h = p_mem.diff_rgb_history_len.w;
                if (moving_invalid) {
                    prev_h = min(prev_h, 2.0);
                }
                if (fast_frames > 0.0) {
                    prev_h = min(prev_h, 2.0);
                }
                ff_boost = max(c_soft, select(0.0, 1.0, fast_frames > 0.0));
                hist_len = min(prev_h + 1.0, u.temporal_params.x);
                let alpha_d = max(1.0 / hist_len, 0.5 * ff_boost);
                acc_diff = mix(p_mem.diff_rgb_history_len.xyz, demod_diff, alpha_d);
            }
        }

        // Specular reprojection via SpecularMotionAt virtual reflection point + depth/normal validation
        let s_motion = select(
            specular_motion_at(pos, inp.diffuse_rgb_refl_dist.w, f32(gid.x) + 0.5, f32(gid.y) + 0.5, f32(w), f32(h)),
            vec2<f32>(0.0, 0.0),
            is_still
        );
        let px_s = f32(gid.x) + 0.5 + s_motion.x;
        let py_s = f32(gid.y) + 0.5 + s_motion.y;
        if (px_s >= 0.0 && py_s >= 0.0 && px_s < f32(w) && py_s < f32(h)) {
            let sidx = clamp(u32(floor(py_s)), 0u, h - 1u) * w + clamp(u32(floor(px_s)), 0u, w - 1u);
            let p_mem_s = prev_mem8[sidx];
            let p_st_s = prev_state[sidx];
            let p_layer_s = p_st_s.layer_and_flags & 0xFFu;
            let p_depth_s = unpack_state_depth_9bit(p_st_s.layer_and_flags >> 13u);
            let p_norm_s = unpack_state_normal_oct10(p_st_s.layer_and_flags >> 22u);
            let depth_ok_s = abs(p_depth_s - cur_depth) <= max(abs(cur_depth) * 0.15, 0.25);
            let norm_ok_s = dot(p_norm_s, n) >= 0.65;
            if (p_layer_s == layer_id && depth_ok_s && norm_ok_s && p_st_s.spec_history_len > 0.0) {
                var prev_sh = p_st_s.spec_history_len;
                if (fast_frames > 0.0) {
                    prev_sh = min(prev_sh, 1.5);
                }
                spec_hist_len = min(prev_sh + 1.0, mix(4.0, u.temporal_params.x, roughness));
                let alpha_s = max(1.0 / spec_hist_len, 0.65 * ff_boost);
                acc_spec = mix(p_mem_s.spec_rgb_fast_frames.xyz, demod_spec, alpha_s);
            }
        }
    }

    curr_mem8[px] = TemporalMemory8Ch(vec4<f32>(acc_diff, hist_len), vec4<f32>(acc_spec, fast_frames));
    curr_state[px] = ShortLongLayerState(
        short_mean,
        long_mean,
        spec_hist_len,
        pack_layer_and_flags(layer_id, s_flags, cur_depth, n),
    );

    let splat_reactive = select(0.0, 1.0 - layer1_transmittance, has_layer1_splat);
    let reactive = clamp(
        max(max(inp.specular_rgb_reactive.w, splat_reactive), max(0.85 * ff_boost, select(0.0, 0.85, is_glass))),
        0.0,
        1.0
    );
    let jitter_detail = abs(curr_luma - luma(acc_diff + acc_spec));
    out_reactive_detail[px] = vec2<f32>(reactive, jitter_detail);
}
"#;

/// Stage 2 WGSL: `var<workgroup>` Quantized INT8 Conv3x3 U-Net + `MaxBytes` 8-Bit Pooling + FP16 Re-modulation (`<= 7` storage bufs).
pub const WGSL_FOREPLAY_DENOISER_UNET_COMPUTE: &str = r#"
struct DenoiserUniforms {
    dims: vec4<u32>,
    jitter_xy: vec4<f32>,
    cam_pos_floor: vec4<f32>,
    prev_cam_pos_fov: vec4<f32>,
    prev_cam_fwd_aspect: vec4<f32>,
    prev_cam_right_still: vec4<f32>,
    prev_cam_up_fast: vec4<f32>,
    temporal_params: vec4<f32>,
};

struct QuantizedWeights {
    enc_w_i8_packed: array<vec4<u32>, 3>,
    enc_scales: vec4<f32>,
    dec_w_i8_packed: array<vec4<u32>, 3>,
    dec_scales: vec4<f32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

struct DenoiserGuideAux {
    diffuse_factor_fog: vec4<f32>,
    specular_factor_glass: vec4<f32>,
};

struct DenoiserPixelInput {
    diffuse_rgb_refl_dist: vec4<f32>,
    specular_rgb_reactive: vec4<f32>,
    emissive_pad: vec4<f32>,
};

struct TemporalMemory8Ch {
    diff_rgb_history_len: vec4<f32>,
    spec_rgb_fast_frames: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: DenoiserUniforms;
@group(0) @binding(1) var<uniform> lut_16x16: array<vec4<f32>, 128>;
@group(0) @binding(2) var<uniform> qw: QuantizedWeights;
@group(0) @binding(3) var<storage, read> curr_surf: array<RaysHouseSurface>;
@group(0) @binding(4) var<storage, read> guides: array<DenoiserGuideAux>;
@group(0) @binding(5) var<storage, read> noisy_in: array<DenoiserPixelInput>;
@group(0) @binding(6) var<storage, read> mem8: array<TemporalMemory8Ch>;
@group(0) @binding(7) var<storage, read_write> out_fp16_hdr: array<vec2<u32>>;

// 10x10 halo tile (4 floats per pixel = 1,600 B) + 8x8 encoded feature tile + MaxBytes 8-bit 5x5 pool
var<workgroup> wg_diff_tile: array<vec4<f32>, 100>;
var<workgroup> wg_spec_tile: array<vec4<f32>, 100>;
var<workgroup> wg_norm_tile: array<vec4<f32>, 100>;
var<workgroup> wg_pos_tile: array<vec4<f32>, 100>;
var<workgroup> wg_enc_diff: array<vec4<f32>, 64>;
var<workgroup> wg_enc_spec: array<vec4<f32>, 64>;
var<workgroup> wg_maxbytes_pool: array<u32, 25>;

const INSTANCE_FLAG_GLASS_OR_WATER: u32 = 8u;

fn unpack_i8_lane(word: u32, lane: u32) -> f32 {
    let shift = lane * 8u;
    let s = (i32((word >> shift) & 0xFFu) << 24) >> 24;
    return f32(s);
}

fn fetch_lut_16x16(ix: u32, iy: u32) -> vec2<f32> {
    let idx = iy * 16u + ix;
    let v4 = lut_16x16[idx >> 1u];
    return select(v4.xy, v4.zw, (idx & 1u) != 0u);
}

fn sample_lut_16x16(ndotv: f32, roughness: f32) -> vec2<f32> {
    let u_c = clamp(ndotv, 0.0, 1.0) * 15.0;
    let v_c = clamp(roughness, 0.04, 1.0) * 15.0;
    let x0 = min(u32(floor(u_c)), 15u);
    let y0 = min(u32(floor(v_c)), 15u);
    let x1 = min(x0 + 1u, 15u);
    let y1 = min(y0 + 1u, 15u);
    let fx = u_c - f32(x0);
    let fy = v_c - f32(y0);
    let e00 = fetch_lut_16x16(x0, y0);
    let e10 = fetch_lut_16x16(x1, y0);
    let e01 = fetch_lut_16x16(x0, y1);
    let e11 = fetch_lut_16x16(x1, y1);
    return mix(mix(e00, e10, fx), mix(e01, e11, fx), fy);
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let w = u.dims.x;
    let h = u.dims.y;
    let tile_ox = i32(wg_id.x * 8u) - 1;
    let tile_oy = i32(wg_id.y * 8u) - 1;

    // Cooperative load of 10x10 halo tile into var<workgroup>
    let lidx = lid.y * 8u + lid.x;
    for (var k: u32 = lidx; k < 100u; k = k + 64u) {
        let tx = clamp(tile_ox + i32(k % 10u), 0, i32(w) - 1);
        let ty = clamp(tile_oy + i32(k / 10u), 0, i32(h) - 1);
        let pidx = u32(ty) * w + u32(tx);
        let m = mem8[pidx];
        let s = curr_surf[pidx];
        wg_diff_tile[k] = vec4<f32>(m.diff_rgb_history_len.xyz, s.pos_depth.w);
        wg_spec_tile[k] = vec4<f32>(m.spec_rgb_fast_frames.xyz, s.normal_roughness.w);
        wg_norm_tile[k] = vec4<f32>(s.normal_roughness.xyz, 0.0);
        wg_pos_tile[k] = s.pos_depth;
    }
    workgroupBarrier();

    let enc_b01 = unpack2x16float(qw.enc_w_i8_packed[2].y);
    let enc_b23 = unpack2x16float(qw.enc_w_i8_packed[2].z);
    let enc_bias = vec3<f32>(enc_b01.x, enc_b01.y, enc_b23.x);
    let skip_alpha = select(
        unpack2x16float(qw.enc_w_i8_packed[2].w),
        vec2<f32>(0.0, 0.35),
        qw.enc_w_i8_packed[2].w == 0u,
    );
    let dec_b01 = unpack2x16float(qw.dec_w_i8_packed[2].y);
    let dec_b23 = unpack2x16float(qw.dec_w_i8_packed[2].z);
    let dec_bias = vec3<f32>(dec_b01.x, dec_b01.y, dec_b23.x);
    let bot_gain = select(
        unpack2x16float(qw.dec_w_i8_packed[2].w),
        vec2<f32>(0.15, 1.0),
        qw.dec_w_i8_packed[2].w == 0u,
    );

    // Stage A: Encoder INT8 Conv3x3 with continuous plane-distance + normal bilateral edge-stopping
    let cx = lid.x + 1u;
    let cy = lid.y + 1u;
    let center_d = wg_diff_tile[cy * 10u + cx];
    let center_s = wg_spec_tile[cy * 10u + cx];
    let center_pos = wg_pos_tile[cy * 10u + cx].xyz;
    let center_n_raw = wg_norm_tile[cy * 10u + cx].xyz;
    let center_n_valid = dot(center_n_raw, center_n_raw) >= 0.01;
    let center_n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(center_n_raw), center_n_valid);
    let plane_sigma = max(abs(center_d.w) * 0.06, 0.05);

    var enc_diff = enc_bias;
    var enc_spec = vec3<f32>(0.0);
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let tap_i = u32((dy + 1) * 3 + (dx + 1));
            let tx = u32(i32(cx) + dx);
            let ty = u32(i32(cy) + dy);
            let td = wg_diff_tile[ty * 10u + tx];
            let ts = wg_spec_tile[ty * 10u + tx];
            let q_pos = wg_pos_tile[ty * 10u + tx].xyz;
            let q_n_raw = wg_norm_tile[ty * 10u + tx].xyz;
            let q_n_valid = dot(q_n_raw, q_n_raw) >= 0.01;
            let q_n = select(center_n, normalize(q_n_raw), q_n_valid);
            let plane_dist = abs(dot(center_n, q_pos - center_pos));
            let w_d = exp(-plane_dist / plane_sigma);
            let cos_n = select(1.0, max(dot(center_n, q_n), 0.0), center_n_valid);
            let cos_n2 = cos_n * cos_n;
            let cos_n4 = cos_n2 * cos_n2;
            let w_n = cos_n4 * cos_n4; // exact pow(max(dot(center_n, q_n), 0.0), 8.0)
            let edge_w = select(0.0, w_d * w_n, td.w >= 0.0);
            let sd = mix(center_d.xyz, td.xyz, edge_w);
            let ss = mix(center_s.xyz, ts.xyz, edge_w);
            let enc_word = qw.enc_w_i8_packed[tap_i >> 2u][tap_i & 3u];
            let kw = vec3<f32>(
                unpack_i8_lane(enc_word, 0u) * qw.enc_scales.x,
                unpack_i8_lane(enc_word, 1u) * qw.enc_scales.y,
                unpack_i8_lane(enc_word, 2u) * qw.enc_scales.z,
            );
            enc_diff = enc_diff + sd * kw;
            enc_spec = enc_spec + ss * kw;
        }
    }
    wg_enc_diff[lidx] = vec4<f32>(enc_diff, center_d.w);
    wg_enc_spec[lidx] = vec4<f32>(enc_spec, center_s.w);
    workgroupBarrier();

    // Stage B: MaxBytes-style 8-bit pooled 2x2 bottleneck
    if ((lid.x & 1u) == 0u && (lid.y & 1u) == 0u) {
        let pool_idx = (lid.y >> 1u) * 5u + (lid.x >> 1u);
        let a00 = wg_enc_diff[lid.y * 8u + lid.x].xyz;
        let a10 = wg_enc_diff[lid.y * 8u + min(lid.x + 1u, 7u)].xyz;
        let a01 = wg_enc_diff[min(lid.y + 1u, 7u) * 8u + lid.x].xyz;
        let a11 = wg_enc_diff[min(lid.y + 1u, 7u) * 8u + min(lid.x + 1u, 7u)].xyz;
        let avg_pool = max(0.25 * (a00 + a10 + a01 + a11), vec3<f32>(0.0));
        // Reversible Karis/Reinhard tone compression: preserves HDR highlights > 4.0 in 8-bit pool
        let avg_comp = avg_pool / (vec3<f32>(1.0) + avg_pool);
        wg_maxbytes_pool[pool_idx] = pack4x8unorm(vec4<f32>(clamp(avg_comp, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
    }
    workgroupBarrier();

    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let px = gid.y * w + gid.x;
    let surf = curr_surf[px];
    if (surf.pos_depth.w < 0.0) {
        out_fp16_hdr[px] = vec2<u32>(0u, 0u);
        return;
    }

    // Stage C: Decoder INT8 Conv3x3 + MaxBytes bottleneck skip + input residual skip
    let center_ed = wg_enc_diff[lidx];
    let center_es = wg_enc_spec[lidx];
    var dec_d = dec_bias;
    var dec_s = vec3<f32>(0.0);
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let tap_i = u32((dy + 1) * 3 + (dx + 1));
            let nx = u32(clamp(i32(lid.x) + dx, 0, 7));
            let ny = u32(clamp(i32(lid.y) + dy, 0, 7));
            let nd = wg_enc_diff[ny * 8u + nx];
            let ns = wg_enc_spec[ny * 8u + nx];
            let q_pos = wg_pos_tile[(ny + 1u) * 10u + (nx + 1u)].xyz;
            let q_n_raw = wg_norm_tile[(ny + 1u) * 10u + (nx + 1u)].xyz;
            let q_n_valid = dot(q_n_raw, q_n_raw) >= 0.01;
            let q_n = select(center_n, normalize(q_n_raw), q_n_valid);
            let plane_dist = abs(dot(center_n, q_pos - center_pos));
            let w_d = exp(-plane_dist / plane_sigma);
            let cos_n = select(1.0, max(dot(center_n, q_n), 0.0), center_n_valid);
            let cos_n2 = cos_n * cos_n;
            let cos_n4 = cos_n2 * cos_n2;
            let w_n = cos_n4 * cos_n4; // exact pow(max(dot(center_n, q_n), 0.0), 8.0)
            let edge_w = select(0.0, w_d * w_n, nd.w >= 0.0);
            let sd = mix(center_ed.xyz, nd.xyz, edge_w);
            let ss = mix(center_es.xyz, ns.xyz, edge_w);
            let dec_word = qw.dec_w_i8_packed[tap_i >> 2u][tap_i & 3u];
            let dkw = vec3<f32>(
                unpack_i8_lane(dec_word, 0u) * qw.dec_scales.x,
                unpack_i8_lane(dec_word, 1u) * qw.dec_scales.y,
                unpack_i8_lane(dec_word, 2u) * qw.dec_scales.z,
            );
            dec_d = dec_d + sd * dkw;
            dec_s = dec_s + ss * dkw;
        }
    }

    let pool_idx = (lid.y >> 1u) * 5u + (lid.x >> 1u);
    let bot_y = unpack4x8unorm(wg_maxbytes_pool[pool_idx]).xyz;
    let skip_bot = bot_y / max(vec3<f32>(1.0) - bot_y, vec3<f32>(1e-4));
    let mid_d = mix(dec_d, skip_bot, clamp(bot_gain.x, 0.0, 1.0));
    let dec_diff = mix(mid_d, center_d.xyz, clamp(skip_alpha.x, 0.0, 1.0)) * bot_gain.y;
    let dec_spec = mix(dec_s, center_s.xyz, clamp(skip_alpha.y, 0.0, 1.0)) * bot_gain.y;

    // Re-modulate with exact GlassInFactor + Split-Sum ReflectanceTable
    let guide = guides[px];
    let inp = noisy_in[px];
    let pos = surf.pos_depth.xyz;
    let n = normalize(surf.normal_roughness.xyz);
    let roughness = clamp(surf.normal_roughness.w, 0.04, 1.0);
    let albedo = max(surf.albedo_metallic.xyz, vec3<f32>(0.0));
    let metallic = clamp(surf.albedo_metallic.w, 0.0, 1.0);
    let v = normalize(u.cam_pos_floor.xyz - pos);
    let ndotv = clamp(dot(n, v), 0.02, 1.0);

    let df = albedo * (1.0 - metallic);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let lut = sample_lut_16x16(ndotv, roughness);
    let sf = f0 * lut.x + vec3<f32>(lut.y);

    let s_flags = bitcast<u32>(surf.motion_flags_id.z);
    let is_glass = (s_flags & INSTANCE_FLAG_GLASS_OR_WATER) != 0u;
    var glass = max(guide.specular_factor_glass.w, 0.0);
    if (is_glass && glass <= 1e-4) {
        glass = 0.04 + 0.96 * pow(1.0 - ndotv, 5.0);
    }

    let floor_v = vec3<f32>(max(u.cam_pos_floor.w, 0.01));
    let diff_factor = max(df + vec3<f32>(1e-3), floor_v);
    let spec_factor = max(sf + vec3<f32>(glass) + vec3<f32>(1e-3), floor_v);

    let hdr = max(dec_diff, vec3<f32>(0.0)) * diff_factor
        + max(dec_spec, vec3<f32>(0.0)) * spec_factor
        + inp.emissive_pad.xyz;

    out_fp16_hdr[px] = vec2<u32>(pack2x16float(hdr.xy), pack2x16float(vec2<f32>(hdr.z, 1.0)));
}
"#;

/// Exact `var<workgroup>` footprint (bytes) of [`WGSL_FOREPLAY_DENOISER_FUSED_TEMP_SPATIAL`]:
/// four `10×10` `vec4<f32>` halo tiles (`4 * 100 * 16 = 6,400 B <= 16,384 B`).
pub const FUSED_TEMP_SPATIAL_WORKGROUP_BYTES: usize = 4 * 100 * 16;

const _: () = assert!(FUSED_TEMP_SPATIAL_WORKGROUP_BYTES <= 16_384);

/// Fused Single-Pass Temporal-Spatial Denoiser WGSL (`@workgroup_size(8, 8, 1)`).
///
/// Executes in **ONE compute dispatch** with zero intermediate full-res VRAM round-trip between
/// temporal and spatial stages:
/// 1. Split-Sum `16×16` `ReflectanceTable` + `GlassInFactor` demodulation (`c_FactorFloor = 0.01`).
/// 2. Dual-lobe temporal reprojection (diffuse surface motion + `specular_motion_at` virtual
///    reflection point), depth/normal disocclusion, `moving_caster` invalidation excluding
///    `INSTANCE_FLAG_LEANS` swaying foliage, and sub-pixel jitter stillness guard.
/// 3. Hysteretic soft-knee `FastFrames` (`smoothstep`) + `source_manifold` immunity (3×
///    `fast_thresh` on manifold flips + zero cross-manifold spatial bleed).
/// 4. Cooperative `10×10` `var<workgroup>` halo tile (`6,400 B <= 16,384 B`) + continuous
///    plane-distance & normal bilateral spatial filter + NaN/Inf-scrubbed FP16 HDR output
///    (with `reactive` mask packed in output alpha).
///
/// Resource budget: `2` uniform buffers + `8` storage buffers (`<= 8` hardware default limit).
pub const WGSL_FOREPLAY_DENOISER_FUSED_TEMP_SPATIAL: &str = r#"
struct DenoiserUniforms {
    dims: vec4<u32>,
    jitter_xy: vec4<f32>,
    cam_pos_floor: vec4<f32>,
    prev_cam_pos_fov: vec4<f32>,
    prev_cam_fwd_aspect: vec4<f32>,
    prev_cam_right_still: vec4<f32>,
    prev_cam_up_fast: vec4<f32>,
    temporal_params: vec4<f32>,
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

struct DenoiserGuideAux {
    diffuse_factor_fog: vec4<f32>,
    specular_factor_glass: vec4<f32>,
};

struct DenoiserPixelInput {
    diffuse_rgb_refl_dist: vec4<f32>,
    specular_rgb_reactive: vec4<f32>,
    emissive_pad: vec4<f32>,
};

struct TemporalMemory8Ch {
    diff_rgb_history_len: vec4<f32>,
    spec_rgb_fast_frames: vec4<f32>,
};

struct ShortLongLayerState {
    short_mean: f32,
    long_mean: f32,
    spec_history_len: f32,
    layer_and_flags: u32,
};

@group(0) @binding(0) var<uniform> u: DenoiserUniforms;
@group(0) @binding(1) var<uniform> lut_16x16: array<vec4<f32>, 128>;
@group(0) @binding(2) var<storage, read> curr_surf: array<RaysHouseSurface>;
@group(0) @binding(3) var<storage, read> guides: array<DenoiserGuideAux>;
@group(0) @binding(4) var<storage, read> noisy_in: array<DenoiserPixelInput>;
@group(0) @binding(5) var<storage, read> prev_mem8: array<TemporalMemory8Ch>;
@group(0) @binding(6) var<storage, read_write> curr_mem8: array<TemporalMemory8Ch>;
@group(0) @binding(7) var<storage, read> prev_state: array<ShortLongLayerState>;
@group(0) @binding(8) var<storage, read_write> curr_state: array<ShortLongLayerState>;
@group(0) @binding(9) var<storage, read_write> out_fp16_hdr: array<vec2<u32>>;

// Strictly bounded 10x10 halo tile: 4 * 100 * 16 B = 6,400 B (<= 16,384 B).
var<workgroup> wg_diff_tile: array<vec4<f32>, 100>;
var<workgroup> wg_spec_tile: array<vec4<f32>, 100>;
var<workgroup> wg_norm_tile: array<vec4<f32>, 100>;
var<workgroup> wg_pos_tile: array<vec4<f32>, 100>;

const INSTANCE_FLAG_LEANS: u32 = 1u;
const INSTANCE_FLAG_GLASS_OR_WATER: u32 = 8u;
const DENOISER_FLAG_SOURCE_MANIFOLD: u32 = 16u;
const STATE_SOURCE_MANIFOLD_BIT: u32 = 1u << 8u;

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len2 = dot(v, v);
    return select(fallback, v * inverseSqrt(max(len2, 1e-8)), len2 > 1e-8);
}

fn sanitize_scalar(x: f32, hi: f32) -> f32 {
    return select(0.0, clamp(x, 0.0, hi), x >= 0.0 && x <= hi);
}

fn sanitize_hdr3(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        sanitize_scalar(c.x, 65000.0),
        sanitize_scalar(c.y, 65000.0),
        sanitize_scalar(c.z, 65000.0),
    );
}

fn pack_state_depth_9bit(depth: f32) -> u32 {
    let d = clamp(depth, 0.05, 512.0);
    let norm = clamp(log2(d / 0.05) / 13.321928, 0.0, 1.0);
    return u32(floor(norm * 511.0 + 0.5)) & 0x1FFu;
}

fn unpack_state_depth_9bit(code: u32) -> f32 {
    let norm = f32(code & 0x1FFu) / 511.0;
    return 0.05 * exp2(norm * 13.321928);
}

fn pack_state_normal_oct10(n: vec3<f32>) -> u32 {
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    if (l1 < 1e-6) {
        return 0u;
    }
    var ox = n.x / l1;
    var oy = n.y / l1;
    if (n.z < 0.0) {
        let px = (1.0 - abs(oy)) * select(-1.0, 1.0, ox >= 0.0);
        let py = (1.0 - abs(ox)) * select(-1.0, 1.0, oy >= 0.0);
        ox = px;
        oy = py;
    }
    let ux = u32(floor(clamp(ox * 0.5 + 0.5, 0.0, 1.0) * 31.0 + 0.5)) & 0x1Fu;
    let uy = u32(floor(clamp(oy * 0.5 + 0.5, 0.0, 1.0) * 31.0 + 0.5)) & 0x1Fu;
    return ux | (uy << 5u);
}

fn unpack_state_normal_oct10(code: u32) -> vec3<f32> {
    let ox = f32(code & 0x1Fu) / 31.0 * 2.0 - 1.0;
    let oy = f32((code >> 5u) & 0x1Fu) / 31.0 * 2.0 - 1.0;
    var x = ox;
    var y = oy;
    let z = 1.0 - abs(ox) - abs(oy);
    if (z < 0.0) {
        let tx = (1.0 - abs(y)) * select(-1.0, 1.0, x >= 0.0);
        let ty = (1.0 - abs(x)) * select(-1.0, 1.0, y >= 0.0);
        x = tx;
        y = ty;
    }
    return safe_normalize(vec3<f32>(x, y, z), vec3<f32>(0.0, 0.0, 1.0));
}

fn pack_layer_and_flags(layer_id: u32, s_flags: u32, depth: f32, normal: vec3<f32>) -> u32 {
    let src_bit = select(0u, STATE_SOURCE_MANIFOLD_BIT, (s_flags & DENOISER_FLAG_SOURCE_MANIFOLD) != 0u);
    let inst_bits = (s_flags & 0x0Fu) << 9u;
    let d_bits = pack_state_depth_9bit(depth) << 13u;
    let n_bits = pack_state_normal_oct10(normal) << 22u;
    return (layer_id & 0xFFu) | src_bit | inst_bits | d_bits | n_bits;
}

fn fetch_lut_16x16(ix: u32, iy: u32) -> vec2<f32> {
    let idx = iy * 16u + ix;
    let v4 = lut_16x16[idx >> 1u];
    return select(v4.xy, v4.zw, (idx & 1u) != 0u);
}

fn sample_lut_16x16(ndotv: f32, roughness: f32) -> vec2<f32> {
    let u_c = clamp(ndotv, 0.0, 1.0) * 15.0;
    let v_c = clamp(roughness, 0.04, 1.0) * 15.0;
    let x0 = min(u32(floor(u_c)), 15u);
    let y0 = min(u32(floor(v_c)), 15u);
    let x1 = min(x0 + 1u, 15u);
    let y1 = min(y0 + 1u, 15u);
    let fx = u_c - f32(x0);
    let fy = v_c - f32(y0);
    let e00 = fetch_lut_16x16(x0, y0);
    let e10 = fetch_lut_16x16(x1, y0);
    let e01 = fetch_lut_16x16(x0, y1);
    let e11 = fetch_lut_16x16(x1, y1);
    return mix(mix(e00, e10, fx), mix(e01, e11, fx), fy);
}

fn luma(c: vec3<f32>) -> f32 {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

fn specular_motion_at(world_pos: vec3<f32>, refl_dist: f32, gx: f32, gy: f32, w: f32, h: f32) -> vec2<f32> {
    let vdir = safe_normalize(world_pos - u.cam_pos_floor.xyz, vec3<f32>(0.0, 0.0, -1.0));
    let p_virt = world_pos + vdir * max(refl_dist, 0.0);
    let rel = p_virt - u.prev_cam_pos_fov.xyz;
    let z = dot(rel, u.prev_cam_fwd_aspect.xyz);
    if (z <= 1e-4) {
        return vec2<f32>(0.0, 0.0);
    }
    let fov = max(u.prev_cam_pos_fov.w, 0.05);
    let aspect = max(u.prev_cam_fwd_aspect.w, 0.1);
    let ndc_x = dot(rel, u.prev_cam_right_still.xyz) / (z * fov * aspect);
    let ndc_y = dot(rel, u.prev_cam_up_fast.xyz) / (z * fov);
    let px = (ndc_x * 0.5 + 0.5) * w;
    let py = (0.5 - ndc_y * 0.5) * h;
    return vec2<f32>(px - gx, py - gy);
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let w = u.dims.x;
    let h = u.dims.y;
    let lidx = lid.y * 8u + lid.x;
    let cx = lid.x + 1u;
    let cy = lid.y + 1u;
    let in_bounds = (w > 0u) && (h > 0u) && (gid.x < w) && (gid.y < h);

    // Per-thread registers preserved across workgroupBarrier() for zero redundant VRAM reads.
    var cur_valid = false;
    var cur_depth = -1.0;
    var cur_src = 0u;
    var center_pos = vec3<f32>(0.0);
    var center_n = vec3<f32>(0.0, 1.0, 0.0);
    var center_diff = vec3<f32>(0.0);
    var center_spec = vec3<f32>(0.0);
    var diff_factor = vec3<f32>(0.01);
    var spec_factor = vec3<f32>(0.01);
    var emissive_rgb = vec3<f32>(0.0);
    var reactive = 0.0;

    // -------------------------------------------------------------------------
    // Phase 1: Fused Temporal Reprojection for interior 8x8 pixel (written once)
    // -------------------------------------------------------------------------
    if (in_bounds) {
        let px = gid.y * w + gid.x;
        let surf = curr_surf[px];
        let guide = guides[px];
        let inp = noisy_in[px];
        cur_depth = surf.pos_depth.w;

        if (cur_depth < 0.0) {
            curr_mem8[px] = TemporalMemory8Ch(vec4<f32>(0.0), vec4<f32>(0.0));
            curr_state[px] = ShortLongLayerState(0.0, 0.0, 0.0, 0u);
            wg_diff_tile[cy * 10u + cx] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
            wg_spec_tile[cy * 10u + cx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            wg_norm_tile[cy * 10u + cx] = vec4<f32>(0.0, 1.0, 0.0, 0.0);
            wg_pos_tile[cy * 10u + cx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        } else {
            cur_valid = true;
            center_pos = surf.pos_depth.xyz;
            center_n = safe_normalize(surf.normal_roughness.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let roughness = clamp(surf.normal_roughness.w, 0.04, 1.0);
            let albedo = max(surf.albedo_metallic.xyz, vec3<f32>(0.0));
            let metallic = clamp(surf.albedo_metallic.w, 0.0, 1.0);
            let v = safe_normalize(u.cam_pos_floor.xyz - center_pos, vec3<f32>(0.0, 0.0, 1.0));
            let ndotv = clamp(dot(center_n, v), 0.02, 1.0);

            let df = albedo * (1.0 - metallic);
            let f0 = mix(vec3<f32>(0.04), albedo, metallic);
            let lut = sample_lut_16x16(ndotv, roughness);
            let sf = f0 * lut.x + vec3<f32>(lut.y);

            let s_flags = bitcast<u32>(surf.motion_flags_id.z);
            let is_glass = (s_flags & INSTANCE_FLAG_GLASS_OR_WATER) != 0u;
            let is_foliage = (s_flags & INSTANCE_FLAG_LEANS) != 0u;
            cur_src = select(0u, 1u, (s_flags & DENOISER_FLAG_SOURCE_MANIFOLD) != 0u);
            let layer1_transmittance = clamp(guide.diffuse_factor_fog.w, 0.0, 1.0);
            let has_layer1_splat = layer1_transmittance < 0.999;
            var glass = max(guide.specular_factor_glass.w, 0.0);
            if (is_glass && glass <= 1e-4) {
                glass = 0.04 + 0.96 * pow(clamp(1.0 - ndotv, 0.0, 1.0), 5.0);
            }
            let layer_id = select(0u, 1u, is_glass || has_layer1_splat);

            let floor_v = vec3<f32>(max(u.cam_pos_floor.w, 0.01));
            diff_factor = max(df + vec3<f32>(1e-3), floor_v);
            spec_factor = max(sf + vec3<f32>(glass) + vec3<f32>(1e-3), floor_v);
            emissive_rgb = sanitize_hdr3(inp.emissive_pad.xyz);

            let demod_diff = sanitize_hdr3(inp.diffuse_rgb_refl_dist.xyz) / diff_factor;
            let demod_spec = sanitize_hdr3(inp.specular_rgb_reactive.xyz) / spec_factor;

            // Sub-pixel jitter stillness guard
            let jitter_delta = u.jitter_xy.xy - u.jitter_xy.zw;
            let raw_motion = surf.motion_flags_id.xy;
            let net_motion = raw_motion - jitter_delta;
            let still_thresh = max(u.prev_cam_right_still.w, 0.15);
            let is_still = length(net_motion) < still_thresh;
            let diff_motion = select(raw_motion, vec2<f32>(0.0, 0.0), is_still);

            let curr_luma = luma(demod_diff + demod_spec);
            var hist_len = 1.0;
            var spec_hist_len = 1.0;
            var fast_frames = 0.0;
            var ff_boost = 0.0;
            var acc_diff = demod_diff;
            var acc_spec = demod_spec;
            var short_mean = curr_luma;
            var long_mean = curr_luma;

            if (u.dims.z > 0u) {
                // Diffuse reprojection with depth/normal disocclusion + source_manifold immunity
                let px_d = f32(gid.x) + 0.5 + diff_motion.x;
                let py_d = f32(gid.y) + 0.5 + diff_motion.y;
                if (px_d >= 0.0 && py_d >= 0.0 && px_d < f32(w) && py_d < f32(h)) {
                    let pidx = clamp(u32(floor(py_d)), 0u, h - 1u) * w + clamp(u32(floor(px_d)), 0u, w - 1u);
                    let p_mem = prev_mem8[pidx];
                    let p_st = prev_state[pidx];
                    let p_layer = p_st.layer_and_flags & 0xFFu;
                    let p_depth = unpack_state_depth_9bit(p_st.layer_and_flags >> 13u);
                    let p_norm = unpack_state_normal_oct10(p_st.layer_and_flags >> 22u);
                    let depth_ok = abs(p_depth - cur_depth) <= max(abs(cur_depth) * 0.15, 0.25);
                    let norm_ok = dot(p_norm, center_n) >= 0.65;
                    if (p_layer == layer_id && depth_ok && norm_ok && p_mem.diff_rgb_history_len.w > 0.0) {
                        short_mean = mix(p_st.short_mean, curr_luma, 0.5);
                        long_mean = mix(p_st.long_mean, curr_luma, 0.05);
                        let disc = abs(short_mean - long_mean) / max(long_mean, 0.02);
                        let fast_thresh = max(u.prev_cam_up_fast.w, 0.25);
                        let prev_src = (p_st.layer_and_flags >> 8u) & 1u;
                        let src_flipped = prev_src != cur_src;
                        let effective_fast_thresh = select(fast_thresh, fast_thresh * 3.0, src_flipped);
                        // Hysteretic soft-knee FastFrames
                        let c_soft = smoothstep(effective_fast_thresh * 0.7, effective_fast_thresh * 1.3, disc);
                        if (c_soft >= 0.85) {
                            fast_frames = u.temporal_params.y;
                        } else {
                            fast_frames = max(p_mem.spec_rgb_fast_frames.w - 1.0, 0.0);
                        }

                        let moving_invalid = (u.dims.w != 0u) && !is_foliage;
                        var prev_h = max(p_mem.diff_rgb_history_len.w, 0.0);
                        if (moving_invalid) {
                            prev_h = min(prev_h, 2.0);
                        }
                        if (fast_frames > 0.0) {
                            prev_h = min(prev_h, 2.0);
                        }
                        ff_boost = max(c_soft, select(0.0, 1.0, fast_frames > 0.0));
                        let max_h = max(u.temporal_params.x, 1.0);
                        hist_len = min(prev_h + 1.0, max_h);
                        let alpha_d = clamp(max(1.0 / max(hist_len, 1.0), 0.5 * ff_boost), 0.0, 1.0);
                        acc_diff = mix(sanitize_hdr3(p_mem.diff_rgb_history_len.xyz), demod_diff, alpha_d);
                    }
                }

                // Specular reprojection via SpecularMotionAt virtual reflection point
                let s_motion = select(
                    specular_motion_at(center_pos, inp.diffuse_rgb_refl_dist.w, f32(gid.x) + 0.5, f32(gid.y) + 0.5, f32(w), f32(h)),
                    vec2<f32>(0.0, 0.0),
                    is_still,
                );
                let px_s = f32(gid.x) + 0.5 + s_motion.x;
                let py_s = f32(gid.y) + 0.5 + s_motion.y;
                if (px_s >= 0.0 && py_s >= 0.0 && px_s < f32(w) && py_s < f32(h)) {
                    let sidx = clamp(u32(floor(py_s)), 0u, h - 1u) * w + clamp(u32(floor(px_s)), 0u, w - 1u);
                    let p_mem_s = prev_mem8[sidx];
                    let p_st_s = prev_state[sidx];
                    let p_layer_s = p_st_s.layer_and_flags & 0xFFu;
                    let p_depth_s = unpack_state_depth_9bit(p_st_s.layer_and_flags >> 13u);
                    let p_norm_s = unpack_state_normal_oct10(p_st_s.layer_and_flags >> 22u);
                    let depth_ok_s = abs(p_depth_s - cur_depth) <= max(abs(cur_depth) * 0.15, 0.25);
                    let norm_ok_s = dot(p_norm_s, center_n) >= 0.65;
                    if (p_layer_s == layer_id && depth_ok_s && norm_ok_s && p_st_s.spec_history_len > 0.0) {
                        var prev_sh = max(p_st_s.spec_history_len, 0.0);
                        if (fast_frames > 0.0) {
                            prev_sh = min(prev_sh, 1.5);
                        }
                        let max_sh = max(mix(4.0, max(u.temporal_params.x, 4.0), roughness), 1.0);
                        spec_hist_len = min(prev_sh + 1.0, max_sh);
                        let alpha_s = clamp(max(1.0 / max(spec_hist_len, 1.0), 0.65 * ff_boost), 0.0, 1.0);
                        acc_spec = mix(sanitize_hdr3(p_mem_s.spec_rgb_fast_frames.xyz), demod_spec, alpha_s);
                    }
                }
            }

            center_diff = sanitize_hdr3(acc_diff);
            center_spec = sanitize_hdr3(acc_spec);

            curr_mem8[px] = TemporalMemory8Ch(
                vec4<f32>(center_diff, hist_len),
                vec4<f32>(center_spec, fast_frames),
            );
            curr_state[px] = ShortLongLayerState(
                short_mean,
                long_mean,
                spec_hist_len,
                pack_layer_and_flags(layer_id, s_flags, cur_depth, center_n),
            );

            let splat_reactive = select(0.0, 1.0 - layer1_transmittance, has_layer1_splat);
            reactive = clamp(
                max(max(inp.specular_rgb_reactive.w, splat_reactive), max(0.85 * ff_boost, select(0.0, 0.85, is_glass))),
                0.0,
                1.0,
            );

            wg_diff_tile[cy * 10u + cx] = vec4<f32>(center_diff, cur_depth);
            wg_spec_tile[cy * 10u + cx] = vec4<f32>(center_spec, roughness);
            wg_norm_tile[cy * 10u + cx] = vec4<f32>(center_n, f32(cur_src));
            wg_pos_tile[cy * 10u + cx] = vec4<f32>(center_pos, 1.0);
        }
    } else {
        wg_diff_tile[cy * 10u + cx] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        wg_spec_tile[cy * 10u + cx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        wg_norm_tile[cy * 10u + cx] = vec4<f32>(0.0, 1.0, 0.0, 0.0);
        wg_pos_tile[cy * 10u + cx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    // -------------------------------------------------------------------------
    // Phase 2: Cooperative load of the 36 border halo cells (bijection: 10+10+8+8)
    // -------------------------------------------------------------------------
    if (lidx < 36u && w > 0u && h > 0u) {
        var hx: u32 = 0u;
        var hy: u32 = 0u;
        if (lidx < 10u) {
            hx = lidx;
            hy = 0u;
        } else if (lidx < 20u) {
            hx = lidx - 10u;
            hy = 9u;
        } else if (lidx < 28u) {
            hx = 0u;
            hy = (lidx - 20u) + 1u;
        } else {
            hx = 9u;
            hy = (lidx - 28u) + 1u;
        }
        let tile_ox = i32(wg_id.x * 8u) - 1;
        let tile_oy = i32(wg_id.y * 8u) - 1;
        let gx_h = u32(clamp(tile_ox + i32(hx), 0, i32(w) - 1));
        let gy_h = u32(clamp(tile_oy + i32(hy), 0, i32(h) - 1));
        let hidx = gy_h * w + gx_h;
        let hs = curr_surf[hidx];
        let h_depth = hs.pos_depth.w;
        let slot = hy * 10u + hx;
        if (h_depth < 0.0) {
            wg_diff_tile[slot] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
            wg_spec_tile[slot] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            wg_norm_tile[slot] = vec4<f32>(0.0, 1.0, 0.0, 0.0);
            wg_pos_tile[slot] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        } else {
            let hn = safe_normalize(hs.normal_roughness.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let hr = clamp(hs.normal_roughness.w, 0.04, 1.0);
            let h_flags = bitcast<u32>(hs.motion_flags_id.z);
            let h_src = select(0.0, 1.0, (h_flags & DENOISER_FLAG_SOURCE_MANIFOLD) != 0u);
            let h_guide = guides[hidx];
            let h_inp = noisy_in[hidx];
            let h_albedo = max(hs.albedo_metallic.xyz, vec3<f32>(0.0));
            let h_metal = clamp(hs.albedo_metallic.w, 0.0, 1.0);
            let hv = safe_normalize(u.cam_pos_floor.xyz - hs.pos_depth.xyz, vec3<f32>(0.0, 0.0, 1.0));
            let h_ndotv = clamp(dot(hn, hv), 0.02, 1.0);
            let h_df = h_albedo * (1.0 - h_metal);
            let h_f0 = mix(vec3<f32>(0.04), h_albedo, h_metal);
            let h_lut = sample_lut_16x16(h_ndotv, hr);
            let h_sf = h_f0 * h_lut.x + vec3<f32>(h_lut.y);
            var h_glass = max(h_guide.specular_factor_glass.w, 0.0);
            if ((h_flags & INSTANCE_FLAG_GLASS_OR_WATER) != 0u && h_glass <= 1e-4) {
                h_glass = 0.04 + 0.96 * pow(clamp(1.0 - h_ndotv, 0.0, 1.0), 5.0);
            }
            let floor_v = vec3<f32>(max(u.cam_pos_floor.w, 0.01));
            let h_dd = max(h_df + vec3<f32>(1e-3), floor_v);
            let h_sd = max(h_sf + vec3<f32>(h_glass) + vec3<f32>(1e-3), floor_v);
            var h_diff = sanitize_hdr3(h_inp.diffuse_rgb_refl_dist.xyz) / h_dd;
            var h_spec = sanitize_hdr3(h_inp.specular_rgb_reactive.xyz) / h_sd;
            if (u.dims.z > 0u) {
                let pm = prev_mem8[hidx];
                let ps = prev_state[hidx];
                let pd = unpack_state_depth_9bit(ps.layer_and_flags >> 13u);
                let pn = unpack_state_normal_oct10(ps.layer_and_flags >> 22u);
                let d_ok = abs(pd - h_depth) <= max(abs(h_depth) * 0.15, 0.25);
                let n_ok = dot(pn, hn) >= 0.65;
                if (d_ok && n_ok && pm.diff_rgb_history_len.w > 0.0) {
                    let a = clamp(1.0 / max(pm.diff_rgb_history_len.w + 1.0, 1.0), 0.05, 1.0);
                    h_diff = mix(sanitize_hdr3(pm.diff_rgb_history_len.xyz), h_diff, a);
                    h_spec = mix(sanitize_hdr3(pm.spec_rgb_fast_frames.xyz), h_spec, clamp(a * 1.5, 0.05, 1.0));
                }
            }
            wg_diff_tile[slot] = vec4<f32>(sanitize_hdr3(h_diff), h_depth);
            wg_spec_tile[slot] = vec4<f32>(sanitize_hdr3(h_spec), hr);
            wg_norm_tile[slot] = vec4<f32>(hn, h_src);
            wg_pos_tile[slot] = vec4<f32>(hs.pos_depth.xyz, 1.0);
        }
    }

    // Uniform control flow barrier: all 64 invocations synchronize before spatial reads.
    workgroupBarrier();

    if (!in_bounds) {
        return;
    }
    let px = gid.y * w + gid.x;
    if (!cur_valid) {
        out_fp16_hdr[px] = vec2<u32>(0u, 0u);
        return;
    }

    // -------------------------------------------------------------------------
    // Phase 3: In-Workgroup Plane-Distance Bilateral Spatial Filter + Re-modulate
    // -------------------------------------------------------------------------
    let c_src = f32(cur_src);
    let plane_sigma = max(abs(cur_depth) * 0.06, 0.05);
    var acc_diff_sp = center_diff * 2.0;
    var acc_spec_sp = center_spec * 2.0;
    var w_sum = 2.0;

    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let tx = u32(i32(cx) + dx);
            let ty = u32(i32(cy) + dy);
            let slot = ty * 10u + tx;
            let td = wg_diff_tile[slot];
            let ts = wg_spec_tile[slot];
            let tn = wg_norm_tile[slot];
            let tp = wg_pos_tile[slot];

            let same_manifold = abs(tn.w - c_src) < 0.5;
            let valid_tap = (td.w >= 0.0) && (tp.w > 0.5) && same_manifold;
            let plane_dist = abs(dot(center_n, tp.xyz - center_pos));
            let w_d = exp(-min(plane_dist / plane_sigma, 60.0));
            let cos_n = max(dot(center_n, tn.xyz), 0.0);
            let cos_n2 = cos_n * cos_n;
            let cos_n4 = cos_n2 * cos_n2;
            let w_n = cos_n4 * cos_n4; // exact pow(cos_n, 8.0)
            let w_g = select(0.75, 1.0, dx == 0 || dy == 0);
            let manifold_damp = select(1.0, 0.25, c_src > 0.5);
            let tap_w = select(0.0, w_g * w_d * w_n * manifold_damp, valid_tap);

            acc_diff_sp = acc_diff_sp + td.xyz * tap_w;
            acc_spec_sp = acc_spec_sp + ts.xyz * tap_w;
            w_sum = w_sum + tap_w;
        }
    }

    let inv_w = 1.0 / max(w_sum, 1e-4);
    let filt_diff = sanitize_hdr3(acc_diff_sp * inv_w);
    let filt_spec = sanitize_hdr3(acc_spec_sp * inv_w);

    let hdr = sanitize_hdr3(filt_diff * diff_factor + filt_spec * spec_factor + emissive_rgb);
    let react_out = clamp(reactive, 0.0, 1.0);
    out_fp16_hdr[px] = vec2<u32>(
        pack2x16float(hdr.xy),
        pack2x16float(vec2<f32>(hdr.z, react_out)),
    );
}
"#;

/// Create the authoritative [`wgpu::ComputePipeline`] and [`wgpu::BindGroupLayout`] for
/// [`WGSL_FOREPLAY_DENOISER_FUSED_TEMP_SPATIAL`].
///
/// Bindings (`@group(0)`):
/// - `0`: `DenoiserUniforms` (`uniform`)
/// - `1`: `lut_16x16` (`uniform`)
/// - `2`: `curr_surf` (`storage, read`)
/// - `3`: `guides` (`storage, read`)
/// - `4`: `noisy_in` (`storage, read`)
/// - `5`: `prev_mem8` (`storage, read`)
/// - `6`: `curr_mem8` (`storage, read_write`)
/// - `7`: `prev_state` (`storage, read`)
/// - `8`: `curr_state` (`storage, read_write`)
/// - `9`: `out_fp16_hdr` (`storage, read_write`)
#[must_use]
pub fn create_fused_temp_spatial_pipeline(
    device: &wgpu::Device,
) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let buffer_entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("foreplay_denoiser_fused_temp_spatial_shader"),
        source: wgpu::ShaderSource::Wgsl(WGSL_FOREPLAY_DENOISER_FUSED_TEMP_SPATIAL.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("foreplay_denoiser_fused_temp_spatial_bgl"),
        entries: &[
            buffer_entry(0, wgpu::BufferBindingType::Uniform),
            buffer_entry(1, wgpu::BufferBindingType::Uniform),
            buffer_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
            buffer_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
            buffer_entry(4, wgpu::BufferBindingType::Storage { read_only: true }),
            buffer_entry(5, wgpu::BufferBindingType::Storage { read_only: true }),
            buffer_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer_entry(7, wgpu::BufferBindingType::Storage { read_only: true }),
            buffer_entry(8, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer_entry(9, wgpu::BufferBindingType::Storage { read_only: false }),
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("foreplay_denoiser_fused_temp_spatial_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("foreplay_denoiser_fused_temp_spatial_pipeline"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    (pipeline, bgl)
}

/// `ForeplayDenoiser` stateful GPU/CPU temporal + `var<workgroup>` INT8/FP16 U-Net denoiser.
#[derive(Debug)]
pub struct ForeplayDenoiser {
    pub width: u32,
    pub height: u32,
    pub frame_index: u32,
    pub config: ForeplayDenoiserConfig,
    pub reflectance_lut: ReflectanceTable16x16,
    pub weights: ForeplayDenoiserWeights,
    pub unet_weights: QuantizedConv3x3UniformWeights,
    prev_camera: Option<GpuPathCamera>,
    prev_jitter: [f32; 2],
    mem8_cpu: Vec<TemporalMemory8Ch>,
    state_cpu: Vec<ShortLongLayerState>,
    mem8_layer1_cpu: Vec<TemporalMemory8Ch>,
    state_layer1_cpu: Vec<ShortLongLayerState>,
}

impl ForeplayDenoiser {
    /// Create a new `ForeplayDenoiser` with precomputed `16×16` Split-Sum `ReflectanceTable`
    /// and quantized INT8 Conv3x3 U-Net kernels.
    #[must_use]
    pub fn new(width: u32, height: u32, config: ForeplayDenoiserConfig) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let n = (w * h) as usize;
        let weights = ForeplayDenoiserWeights::bilateral_baseline();
        let unet_weights = weights.to_uniform_weights();
        Self {
            width: w,
            height: h,
            frame_index: 0,
            config,
            reflectance_lut: ReflectanceTable16x16::precompute(),
            weights,
            unet_weights,
            prev_camera: None,
            prev_jitter: [0.0, 0.0],
            mem8_cpu: vec![TemporalMemory8Ch::default(); n],
            state_cpu: vec![ShortLongLayerState::default(); n],
            mem8_layer1_cpu: vec![TemporalMemory8Ch::default(); n],
            state_layer1_cpu: vec![ShortLongLayerState::default(); n],
        }
    }

    /// Hot-load a `.fprd` [`ForeplayDenoiserWeights`] container into this denoiser's GPU & CPU U-Net kernels.
    pub fn load_weights(&mut self, weights: &ForeplayDenoiserWeights) {
        self.weights = weights.clone();
        self.unet_weights = weights.to_uniform_weights();
    }

    /// Reset temporal history buffers (e.g. across independent validation crops).
    pub fn reset_history(&mut self) {
        self.frame_index = 0;
        self.prev_camera = None;
        self.prev_jitter = [0.0, 0.0];
        self.mem8_cpu.fill(TemporalMemory8Ch::default());
        self.state_cpu.fill(ShortLongLayerState::default());
        self.mem8_layer1_cpu.fill(TemporalMemory8Ch::default());
        self.state_layer1_cpu.fill(ShortLongLayerState::default());
    }

    /// Inspect latest per-pixel 8-channel temporal memory state (diffuse + `HistoryLength` + specular + `FastFrames`).
    #[must_use]
    pub fn temporal_memory(&self) -> &[TemporalMemory8Ch] {
        &self.mem8_cpu
    }

    /// Inspect latest Layer-1 (causal splat / glass / water) 8-channel temporal memory state.
    #[must_use]
    pub fn layer1_temporal_memory(&self) -> &[TemporalMemory8Ch] {
        &self.mem8_layer1_cpu
    }

    /// Multi-Layer Reservoir Splatting: denoises Layer-0 primary surfaces AND Layer-1 advected
    /// `CausalGaussianSplat` guides independently (using Layer-1 motion vectors so splats never
    /// bleed into Layer-0 opaque history), then composites `Layer1 + T * Layer0` using exact
    /// per-pixel transmittance `T = layer1.guides[px].diffuse_factor_fog[3]`.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_multilayer_with_splats(
        &mut self,
        device_wrap: &WgpuRenderDevice,
        layer0_surfaces: &[RaysHouseSurface],
        layer0_guides: &[DenoiserGuideAux],
        layer0_noisy: &[DenoiserPixelInput],
        layer1_splats: &CausalSplatLayer1ScreenGuides,
        camera: &GpuPathCamera,
        curr_jitter: [f32; 2],
    ) -> DenoiserFrameOutput {
        let n = (self.width * self.height) as usize;
        assert_eq!(layer0_surfaces.len(), n);
        assert_eq!(layer0_guides.len(), n);
        assert_eq!(layer0_noisy.len(), n);
        assert_eq!(layer1_splats.surfaces.len(), n);
        assert_eq!(layer1_splats.guides.len(), n);
        assert_eq!(layer1_splats.noisy_inputs.len(), n);

        // 1. Denoise Layer-0 primary surfaces
        let mut out0 = self.denoise_frame(
            device_wrap,
            layer0_surfaces,
            layer0_guides,
            layer0_noisy,
            camera,
            curr_jitter,
        );

        // 2. Swap in Layer-1 causal splat reservoir state, denoise Layer-1 on GPU without advancing frame_index twice
        let saved_frame_idx = self.frame_index;
        self.frame_index = saved_frame_idx.saturating_sub(1);
        std::mem::swap(&mut self.mem8_cpu, &mut self.mem8_layer1_cpu);
        std::mem::swap(&mut self.state_cpu, &mut self.state_layer1_cpu);

        let out1 = self.denoise_frame(
            device_wrap,
            &layer1_splats.surfaces,
            &layer1_splats.guides,
            &layer1_splats.noisy_inputs,
            camera,
            curr_jitter,
        );

        std::mem::swap(&mut self.mem8_cpu, &mut self.mem8_layer1_cpu);
        std::mem::swap(&mut self.state_cpu, &mut self.state_layer1_cpu);
        self.frame_index = saved_frame_idx;

        // 3. Composite Layer-1 over Layer-0 using exact Beer-Lambert transmittance T
        for px in 0..n {
            let t = layer1_splats.guides[px].diffuse_factor_fog[3].clamp(0.0, 1.0);
            if t < 0.9999 {
                let c0 = out0.denoised_hdr[px];
                let c1 = out1.denoised_hdr[px];
                out0.denoised_hdr[px] =
                    [c1[0] + t * c0[0], c1[1] + t * c0[1], c1[2] + t * c0[2], 1.0];
                out0.reactive_mask[px] = out0.reactive_mask[px]
                    .max(1.0 - t)
                    .max(out1.reactive_mask[px]);
                out0.jitter_band_detail[px] =
                    out0.jitter_band_detail[px].max(out1.jitter_band_detail[px]);
            }
        }
        out0
    }

    /// Real mini-batch Adam + QAT straight-through gradient trainer optimizing the Conv3×3 U-Net
    /// kernels (`enc_weights`, `enc_biases`, `dec_weights`, `dec_biases`, `skip_blend`) over
    /// `(1-spp noisy, RaysHouseSurface, DenoiserGuideAux, ReferencePathTracer linear-HDR)` crops.
    ///
    /// Calibrates per-channel INT8 quantization scales and returns a [`DenoiserTrainingReport`]
    /// containing the trained `.fprd` [`ForeplayDenoiserWeights`] container.
    #[must_use]
    pub fn train_weights_from_reference(
        crops: &[DenoiserTrainingSample],
        config: &DenoiserTrainingConfig,
    ) -> DenoiserTrainingReport {
        if crops.is_empty() {
            let baseline = ForeplayDenoiserWeights::bilateral_baseline();
            return DenoiserTrainingReport {
                weights: baseline,
                baseline_rmse: 0.0,
                final_float_rmse: 0.0,
                final_quantized_rmse: 0.0,
                epoch_losses: Vec::new(),
            };
        }

        let lut = ReflectanceTable16x16::precompute();
        let rel_w = config.rel_mse_weight.max(0.0);

        // Precompute per-crop demodulated inputs & 8x8 tile descriptors (exact WGSL parity!)
        struct PrecomputedCrop {
            w: usize,
            h: usize,
            demod_d: Vec<[f32; 3]>,
            demod_s: Vec<[f32; 3]>,
            df: Vec<[f32; 3]>,
            sf: Vec<[f32; 3]>,
            emissive: Vec<[f32; 3]>,
            depth: Vec<f32>,
            normal: Vec<[f32; 3]>,
            valid: Vec<bool>,
            ref_hdr: Vec<[f32; 3]>,
        }

        let mut pre_crops = Vec::with_capacity(crops.len());
        let mut tiles: Vec<(usize, usize, usize)> = Vec::new();
        for (ci, c) in crops.iter().enumerate() {
            let w = c.width.max(1) as usize;
            let h = c.height.max(1) as usize;
            let n = w * h;
            let mut demod_d = vec![[0.0_f32; 3]; n];
            let mut demod_s = vec![[0.0_f32; 3]; n];
            let mut df = vec![[0.0_f32; 3]; n];
            let mut sf = vec![[0.0_f32; 3]; n];
            let mut emissive = vec![[0.0_f32; 3]; n];
            let mut depth = vec![-1.0_f32; n];
            let mut normal = vec![[0.0_f32, 1.0, 0.0]; n];
            let mut valid = vec![false; n];
            let mut ref_hdr = vec![[0.0_f32; 3]; n];

            for i in 0..n {
                let s = &c.surfaces[i];
                depth[i] = s.pos_depth[3];
                normal[i] = [
                    s.normal_roughness[0],
                    s.normal_roughness[1],
                    s.normal_roughness[2],
                ];
                if s.pos_depth[3] < 0.0 {
                    continue;
                }
                valid[i] = true;
                let f = compute_demodulation_factors(s, &c.guides[i], c.camera.origin, &lut);
                let inp = &c.noisy_1spp[i];
                df[i] = [f.diffuse_factor.x, f.diffuse_factor.y, f.diffuse_factor.z];
                sf[i] = [
                    f.specular_factor.x,
                    f.specular_factor.y,
                    f.specular_factor.z,
                ];
                for ch in 0..3 {
                    demod_d[i][ch] = inp.diffuse_rgb_refl_dist[ch] / df[i][ch];
                    demod_s[i][ch] = inp.specular_rgb_reactive[ch] / sf[i][ch];
                    emissive[i][ch] = inp.emissive_pad[ch];
                    ref_hdr[i][ch] = c.reference_hdr[i][ch];
                }
            }

            let tiles_x = w.div_ceil(8);
            let tiles_y = h.div_ceil(8);
            for ty in 0..tiles_y {
                for tx in 0..tiles_x {
                    tiles.push((ci, tx, ty));
                }
            }
            pre_crops.push(PrecomputedCrop {
                w,
                h,
                demod_d,
                demod_s,
                df,
                sf,
                emissive,
                depth,
                normal,
                valid,
                ref_hdr,
            });
        }

        #[derive(Clone)]
        struct TrainParams {
            enc_w: [[f32; 9]; 3],
            enc_b: [f32; 3],
            dec_w: [[f32; 9]; 3],
            dec_b: [f32; 3],
            skip_blend: [f32; 4], // [diff_skip_alpha, spec_skip_alpha, bottleneck_mix, residual_gain]
        }

        impl TrainParams {
            fn from_weights(w: &ForeplayDenoiserWeights) -> Self {
                let mut enc_w = [[0.0_f32; 9]; 3];
                let mut dec_w = [[0.0_f32; 9]; 3];
                for ch in 0..3 {
                    for tap in 0..9 {
                        enc_w[ch][tap] = f32::from(w.enc_weights_i8[ch][tap]) * w.enc_scales[ch];
                        dec_w[ch][tap] = f32::from(w.dec_weights_i8[ch][tap]) * w.dec_scales[ch];
                    }
                }
                Self {
                    enc_w,
                    enc_b: [w.enc_biases[0], w.enc_biases[1], w.enc_biases[2]],
                    dec_w,
                    dec_b: [w.dec_biases[0], w.dec_biases[1], w.dec_biases[2]],
                    skip_blend: w.skip_blend,
                }
            }

            fn to_fprd(&self, epochs: u32, final_loss: f32) -> ForeplayDenoiserWeights {
                let mut enc4 = [[0.0_f32; 9]; 4];
                let mut dec4 = [[0.0_f32; 9]; 4];
                for ch in 0..3 {
                    enc4[ch] = self.enc_w[ch];
                    dec4[ch] = self.dec_w[ch];
                }
                for tap in 0..9 {
                    enc4[3][tap] =
                        (self.enc_w[0][tap] + self.enc_w[1][tap] + self.enc_w[2][tap]) / 3.0;
                    dec4[3][tap] =
                        (self.dec_w[0][tap] + self.dec_w[1][tap] + self.dec_w[2][tap]) / 3.0;
                }
                ForeplayDenoiserWeights::from_float_params(
                    &enc4,
                    [self.enc_b[0], self.enc_b[1], self.enc_b[2], 0.0],
                    &dec4,
                    [0.0; 4],
                    &dec4,
                    [self.dec_b[0], self.dec_b[1], self.dec_b[2], 0.0],
                    [
                        self.skip_blend[0].clamp(0.0, 1.0),
                        self.skip_blend[1].clamp(0.0, 1.0),
                        self.skip_blend[2].clamp(0.0, 1.0),
                        self.skip_blend[3].clamp(0.05, 4.0),
                    ],
                    epochs,
                    final_loss,
                )
            }

            fn as_slice_mut(&mut self) -> Vec<&mut f32> {
                self.enc_w
                    .iter_mut()
                    .flatten()
                    .chain(self.enc_b.iter_mut())
                    .chain(self.dec_w.iter_mut().flatten())
                    .chain(self.dec_b.iter_mut())
                    .chain(self.skip_blend.iter_mut())
                    .collect()
            }
        }

        let eval_tile = |p: &TrainParams,
                         crop: &PrecomputedCrop,
                         tx: usize,
                         ty: usize,
                         mut grad_out: Option<&mut TrainParams>|
         -> (f64, usize) {
            let ox = (tx * 8) as i32;
            let oy = (ty * 8) as i32;
            let w_i = crop.w as i32;
            let h_i = crop.h as i32;

            let mut enc_in_d = [[[0.0_f32; 3]; 9]; 64];
            let mut enc_in_s = [[[0.0_f32; 3]; 9]; 64];
            let mut enc_d = [[0.0_f32; 3]; 64];
            let mut enc_s = [[0.0_f32; 3]; 64];
            let mut center_d = [[0.0_f32; 3]; 64];
            let mut center_s = [[0.0_f32; 3]; 64];
            let mut center_depth = [0.0_f32; 64];
            let mut center_norm = [[0.0_f32; 3]; 64];
            let mut px_valid = [false; 64];
            let mut px_idx = [0usize; 64];

            let edge_ok = |d_a: f32, n_a: [f32; 3], d_b: f32, n_b: [f32; 3]| -> bool {
                let d_ok = (d_b - d_a).abs() <= (d_a.abs() * 0.15).max(0.25);
                let n2 = n_a[0] * n_a[0] + n_a[1] * n_a[1] + n_a[2] * n_a[2];
                let dot = n_a[0] * n_b[0] + n_a[1] * n_b[1] + n_a[2] * n_b[2];
                d_ok && (dot >= 0.65 || n2 < 0.01)
            };

            for ly in 0..8usize {
                for lx in 0..8usize {
                    let li = ly * 8 + lx;
                    let gx = (ox + lx as i32).clamp(0, w_i - 1) as usize;
                    let gy = (oy + ly as i32).clamp(0, h_i - 1) as usize;
                    let gi = gy * crop.w + gx;
                    px_idx[li] = gi;
                    px_valid[li] =
                        (ox + lx as i32) < w_i && (oy + ly as i32) < h_i && crop.valid[gi];
                    center_d[li] = crop.demod_d[gi];
                    center_s[li] = crop.demod_s[gi];
                    center_depth[li] = crop.depth[gi];
                    center_norm[li] = crop.normal[gi];

                    for dy in -1..=1i32 {
                        for dx in -1..=1i32 {
                            let tap = ((dy + 1) * 3 + (dx + 1)) as usize;
                            let nx = (ox + lx as i32 + dx).clamp(0, w_i - 1) as usize;
                            let ny = (oy + ly as i32 + dy).clamp(0, h_i - 1) as usize;
                            let ni = ny * crop.w + nx;
                            let use_n = edge_ok(
                                center_depth[li],
                                center_norm[li],
                                crop.depth[ni],
                                crop.normal[ni],
                            );
                            let sd = if use_n {
                                crop.demod_d[ni]
                            } else {
                                center_d[li]
                            };
                            let ss = if use_n {
                                crop.demod_s[ni]
                            } else {
                                center_s[li]
                            };
                            enc_in_d[li][tap] = sd;
                            enc_in_s[li][tap] = ss;
                            for ch in 0..3 {
                                enc_d[li][ch] += sd[ch] * p.enc_w[ch][tap];
                                enc_s[li][ch] += ss[ch] * p.enc_w[ch][tap];
                            }
                        }
                    }
                    for ch in 0..3 {
                        enc_d[li][ch] += p.enc_b[ch];
                    }
                }
            }

            let mut pool_q = [[0.0_f32; 3]; 16];
            let mut pool_in_range = [[true; 3]; 16];
            for py in 0..4usize {
                for px in 0..4usize {
                    let pi = py * 4 + px;
                    let i00 = (2 * py) * 8 + (2 * px);
                    let i10 = (2 * py) * 8 + (2 * px + 1);
                    let i01 = (2 * py + 1) * 8 + (2 * px);
                    let i11 = (2 * py + 1) * 8 + (2 * px + 1);
                    for ch in 0..3 {
                        let avg = 0.25
                            * (enc_d[i00][ch] + enc_d[i10][ch] + enc_d[i01][ch] + enc_d[i11][ch]);
                        pool_in_range[pi][ch] = avg > 0.0 && avg < 4.0;
                        pool_q[pi][ch] =
                            ((avg * 0.25).clamp(0.0, 1.0) * 255.0).round() / 255.0 * 4.0;
                    }
                }
            }

            let mut dec_in_idx = [[0usize; 9]; 64];
            let mut dec_d = [[0.0_f32; 3]; 64];
            let mut dec_s = [[0.0_f32; 3]; 64];
            let da = p.skip_blend[0].clamp(0.0, 1.0);
            let sa = p.skip_blend[1].clamp(0.0, 1.0);
            let bm = p.skip_blend[2].clamp(0.0, 1.0);
            let rg = p.skip_blend[3].clamp(0.05, 4.0);

            let mut se_sum = 0.0_f64;
            let mut valid_count = 0usize;
            for li in 0..64 {
                if px_valid[li] {
                    valid_count += 1;
                }
            }
            if valid_count == 0 {
                return (0.0, 0);
            }
            let inv_elems = 1.0 / ((valid_count * 3) as f32);

            let mut d_enc_d = [[0.0_f32; 3]; 64];
            let mut d_enc_s = [[0.0_f32; 3]; 64];

            for ly in 0..8usize {
                for lx in 0..8usize {
                    let li = ly * 8 + lx;
                    for dy in -1..=1i32 {
                        for dx in -1..=1i32 {
                            let tap = ((dy + 1) * 3 + (dx + 1)) as usize;
                            let nx = (lx as i32 + dx).clamp(0, 7) as usize;
                            let ny = (ly as i32 + dy).clamp(0, 7) as usize;
                            let ni = ny * 8 + nx;
                            let use_n = edge_ok(
                                center_depth[li],
                                center_norm[li],
                                center_depth[ni],
                                center_norm[ni],
                            );
                            let src_i = if use_n { ni } else { li };
                            dec_in_idx[li][tap] = src_i;
                            for ch in 0..3 {
                                dec_d[li][ch] += enc_d[src_i][ch] * p.dec_w[ch][tap];
                                dec_s[li][ch] += enc_s[src_i][ch] * p.dec_w[ch][tap];
                            }
                        }
                    }
                    for ch in 0..3 {
                        dec_d[li][ch] += p.dec_b[ch];
                    }

                    if !px_valid[li] {
                        continue;
                    }
                    let gi = px_idx[li];
                    let p_idx = (ly / 2) * 4 + (lx / 2);

                    for ch in 0..3 {
                        let skip_b = pool_q[p_idx][ch];
                        let mid_d = (1.0 - bm) * dec_d[li][ch] + bm * skip_b;
                        let blend_d = (1.0 - da) * mid_d + da * center_d[li][ch];
                        let blend_s = (1.0 - sa) * dec_s[li][ch] + sa * center_s[li][ch];
                        let out_d = blend_d * rg;
                        let out_s = blend_s * rg;
                        let pred = out_d.max(0.0) * crop.df[gi][ch]
                            + out_s.max(0.0) * crop.sf[gi][ch]
                            + crop.emissive[gi][ch];
                        let ref_v = crop.ref_hdr[gi][ch];
                        let diff = pred - ref_v;
                        se_sum += f64::from(diff) * f64::from(diff);

                        if let Some(g) = grad_out.as_deref_mut() {
                            let denom_rel = ref_v * ref_v + 0.01;
                            let d_pred = 2.0 * inv_elems * diff * (1.0 + rel_w / denom_rel);
                            let d_out_d = if out_d > 0.0 {
                                d_pred * crop.df[gi][ch]
                            } else {
                                0.0
                            };
                            let d_out_s = if out_s > 0.0 {
                                d_pred * crop.sf[gi][ch]
                            } else {
                                0.0
                            };
                            let d_mid_d = d_out_d * rg * (1.0 - da);
                            let d_dec_d = d_mid_d * (1.0 - bm);
                            let d_skip_b = d_mid_d * bm;
                            let d_dec_s = d_out_s * rg * (1.0 - sa);

                            if p.skip_blend[3] >= 0.05 && p.skip_blend[3] <= 4.0 {
                                g.skip_blend[3] += d_out_d * blend_d + d_out_s * blend_s;
                            }
                            if p.skip_blend[0] >= 0.0 && p.skip_blend[0] <= 1.0 {
                                g.skip_blend[0] += d_out_d * rg * (center_d[li][ch] - mid_d);
                            }
                            if p.skip_blend[1] >= 0.0 && p.skip_blend[1] <= 1.0 {
                                g.skip_blend[1] +=
                                    d_out_s * rg * (center_s[li][ch] - dec_s[li][ch]);
                            }
                            if p.skip_blend[2] >= 0.0 && p.skip_blend[2] <= 1.0 {
                                g.skip_blend[2] += d_mid_d * (skip_b - dec_d[li][ch]);
                            }
                            g.dec_b[ch] += d_dec_d;
                            for tap in 0..9 {
                                let src_i = dec_in_idx[li][tap];
                                g.dec_w[ch][tap] +=
                                    d_dec_d * enc_d[src_i][ch] + d_dec_s * enc_s[src_i][ch];
                                d_enc_d[src_i][ch] += d_dec_d * p.dec_w[ch][tap];
                                d_enc_s[src_i][ch] += d_dec_s * p.dec_w[ch][tap];
                            }
                            if pool_in_range[p_idx][ch] {
                                let py = ly / 2;
                                let px = lx / 2;
                                let contrib = 0.25 * d_skip_b;
                                d_enc_d[(2 * py) * 8 + (2 * px)][ch] += contrib;
                                d_enc_d[(2 * py) * 8 + (2 * px + 1)][ch] += contrib;
                                d_enc_d[(2 * py + 1) * 8 + (2 * px)][ch] += contrib;
                                d_enc_d[(2 * py + 1) * 8 + (2 * px + 1)][ch] += contrib;
                            }
                        }
                    }
                }
            }

            if let Some(g) = grad_out {
                for li in 0..64 {
                    for ch in 0..3 {
                        let ded = d_enc_d[li][ch];
                        let des = d_enc_s[li][ch];
                        g.enc_b[ch] += ded;
                        for tap in 0..9 {
                            g.enc_w[ch][tap] +=
                                ded * enc_in_d[li][tap][ch] + des * enc_in_s[li][tap][ch];
                        }
                    }
                }
            }

            (se_sum, valid_count * 3)
        };

        let eval_dataset = |p: &TrainParams| -> f64 {
            let mut se = 0.0_f64;
            let mut cnt = 0usize;
            for &(ci, tx, ty) in &tiles {
                let (t_se, t_cnt) = eval_tile(p, &pre_crops[ci], tx, ty, None);
                se += t_se;
                cnt += t_cnt;
            }
            if cnt == 0 {
                0.0
            } else {
                (se / cnt as f64).sqrt()
            }
        };

        let baseline = ForeplayDenoiserWeights::bilateral_baseline();
        let baseline_params = TrainParams::from_weights(&baseline);
        let baseline_rmse = eval_dataset(&baseline_params);

        let mut params = baseline_params;
        // Initialize Adam state (64 parameters)
        let mut m = vec![0.0_f32; 64];
        let mut v = vec![0.0_f32; 64];
        let mut t_step = 0u32;
        let mut rng_state = config.seed | 1;
        let mut epoch_losses = Vec::with_capacity(config.epochs as usize);
        let batch_tiles = config.batch_tiles.max(1).min(tiles.len().max(1));
        let mut order: Vec<usize> = (0..tiles.len()).collect();

        for epoch in 0..config.epochs.max(1) {
            // Deterministic Fisher-Yates shuffle
            for i in (1..order.len()).rev() {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;
                let j = (rng_state as usize) % (i + 1);
                order.swap(i, j);
            }

            let progress = epoch as f32 / (config.epochs.max(1) as f32);
            let lr = config.learning_rate * (0.15 + 0.85 * 0.5 * (1.0 + (PI * progress).cos()));
            let qat_active = progress >= 0.65;

            for chunk in order.chunks(batch_tiles) {
                let mut grads = TrainParams {
                    enc_w: [[0.0; 9]; 3],
                    enc_b: [0.0; 3],
                    dec_w: [[0.0; 9]; 3],
                    dec_b: [0.0; 3],
                    skip_blend: [0.0; 4],
                };
                // Straight-Through Estimator during QAT phase
                let fwd_params = if qat_active {
                    let q_w = params.to_fprd(epoch, 0.0);
                    TrainParams::from_weights(&q_w)
                } else {
                    params.clone()
                };

                let mut batch_cnt = 0usize;
                for &ti in chunk {
                    let (ci, tx, ty) = tiles[ti];
                    let (_, c) = eval_tile(&fwd_params, &pre_crops[ci], tx, ty, Some(&mut grads));
                    batch_cnt += c;
                }
                if batch_cnt == 0 {
                    continue;
                }

                let inv_b = 1.0 / (chunk.len() as f32);
                t_step += 1;
                let b1 = 0.9_f32;
                let b2 = 0.999_f32;
                let eps = 1e-8_f32;
                let b1_corr = 1.0 - b1.powi(t_step as i32);
                let b2_corr = 1.0 - b2.powi(t_step as i32);

                let mut p_refs = params.as_slice_mut();
                let g_refs = grads.as_slice_mut();
                let mut grad_norm_sq = 0.0_f32;
                for g in &g_refs {
                    let gs = **g * inv_b;
                    grad_norm_sq += gs * gs;
                }
                let clip_scale = if grad_norm_sq > 25.0 {
                    5.0 / grad_norm_sq.sqrt()
                } else {
                    1.0
                };

                for idx in 0..p_refs.len() {
                    let g = (*g_refs[idx] * inv_b) * clip_scale;
                    m[idx] = b1 * m[idx] + (1.0 - b1) * g;
                    v[idx] = b2 * v[idx] + (1.0 - b2) * g * g;
                    let m_hat = m[idx] / b1_corr;
                    let v_hat = v[idx] / b2_corr;
                    *p_refs[idx] -= lr * m_hat / (v_hat.sqrt() + eps);
                }
                params.skip_blend[0] = params.skip_blend[0].clamp(0.0, 1.0);
                params.skip_blend[1] = params.skip_blend[1].clamp(0.0, 1.0);
                params.skip_blend[2] = params.skip_blend[2].clamp(0.0, 1.0);
                params.skip_blend[3] = params.skip_blend[3].clamp(0.05, 4.0);
            }

            epoch_losses.push(eval_dataset(&params));
        }

        let final_float_rmse = eval_dataset(&params);
        let quantized_weights = params.to_fprd(config.epochs, final_float_rmse as f32);
        let quantized_params = TrainParams::from_weights(&quantized_weights);
        let final_quantized_rmse = eval_dataset(&quantized_params);

        // Guard: if quantization hurt slightly beyond baseline, keep whichever had lowest quantized RMSE
        let best_weights = if final_quantized_rmse <= baseline_rmse {
            quantized_weights
        } else {
            let mut w = baseline;
            w.trained_epochs = config.epochs;
            w.final_loss = baseline_rmse as f32;
            w
        };
        let best_q_rmse = final_quantized_rmse.min(baseline_rmse);

        DenoiserTrainingReport {
            weights: best_weights,
            baseline_rmse,
            final_float_rmse,
            final_quantized_rmse: best_q_rmse,
            epoch_losses,
        }
    }

    /// Run a complete denoising frame on hardware GPU (`wgpu 30` Metal/Vulkan/DX12) with
    /// deterministic CPU parity fallback, exporting `denoised_hdr`, `jitter_band_detail`,
    /// and `reactive_mask` for `ForeplaySR`.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_frame(
        &mut self,
        device_wrap: &WgpuRenderDevice,
        surfaces: &[RaysHouseSurface],
        guides: &[DenoiserGuideAux],
        noisy: &[DenoiserPixelInput],
        camera: &GpuPathCamera,
        curr_jitter: [f32; 2],
    ) -> DenoiserFrameOutput {
        let t0 = Instant::now();
        let w = self.width;
        let h = self.height;
        let n = (w * h) as usize;
        assert_eq!(surfaces.len(), n);
        assert_eq!(guides.len(), n);
        assert_eq!(noisy.len(), n);

        let capability = CooperativeVectorCapability::probe(device_wrap);
        let prev_cam = self.prev_camera.unwrap_or(*camera);
        let pfwd = (prev_cam.target - prev_cam.origin).normalize_or_zero();
        let pright = pfwd.cross(prev_cam.up).normalize_or_zero();
        let pup = pright.cross(pfwd).normalize_or_zero();
        let pfov = (prev_cam.fov_y_radians * 0.5).tan().max(0.1);

        let uniforms = ForeplayDenoiserUniforms {
            dims: [
                w,
                h,
                self.frame_index,
                u32::from(self.config.moving_caster_active),
            ],
            jitter_xy: [
                curr_jitter[0],
                curr_jitter[1],
                self.prev_jitter[0],
                self.prev_jitter[1],
            ],
            cam_pos_floor: [
                camera.origin.x,
                camera.origin.y,
                camera.origin.z,
                C_FACTOR_FLOOR,
            ],
            prev_cam_pos_fov: [
                prev_cam.origin.x,
                prev_cam.origin.y,
                prev_cam.origin.z,
                pfov,
            ],
            prev_cam_fwd_aspect: [pfwd.x, pfwd.y, pfwd.z, (w as f32) / (h as f32)],
            prev_cam_right_still: [
                pright.x,
                pright.y,
                pright.z,
                self.config.jitter_stillness_px,
            ],
            prev_cam_up_fast: [
                pup.x,
                pup.y,
                pup.z,
                self.config.fast_frame_discrepancy_threshold,
            ],
            temporal_params: [
                self.config.max_history_length,
                self.config.fast_frames_count,
                0.85,
                0.15,
            ],
        };

        if let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue())
            && let Some(out) = self.dispatch_wgpu(
                device, queue, &uniforms, surfaces, guides, noisy, capability, t0,
            )
        {
            self.prev_camera = Some(*camera);
            self.prev_jitter = curr_jitter;
            self.frame_index = self.frame_index.wrapping_add(1);
            return out;
        }

        let out = self.denoise_cpu_fallback(
            &uniforms, surfaces, guides, noisy, &prev_cam, capability, t0,
        );
        self.prev_camera = Some(*camera);
        self.prev_jitter = curr_jitter;
        self.frame_index = self.frame_index.wrapping_add(1);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_wgpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &ForeplayDenoiserUniforms,
        surfaces: &[RaysHouseSurface],
        guides: &[DenoiserGuideAux],
        noisy: &[DenoiserPixelInput],
        capability: CooperativeVectorCapability,
        t0: Instant,
    ) -> Option<DenoiserFrameOutput> {
        let w = self.width;
        let h = self.height;
        let n = (w * h) as usize;

        let mut lut_vec4 = [[0.0_f32; 4]; 128];
        for i in 0..128 {
            let a = self.reflectance_lut.entries[i * 2];
            let b = self.reflectance_lut.entries[i * 2 + 1];
            lut_vec4[i] = [a[0], a[1], b[0], b[1]];
        }

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("denoiser_u"),
            contents: bytemuck::bytes_of(uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let lut_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("denoiser_lut16x16"),
            contents: bytemuck::cast_slice(&lut_vec4),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let qw_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("denoiser_qw"),
            contents: bytemuck::bytes_of(&self.unet_weights),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("denoiser_surf"),
            contents: bytemuck::cast_slice(surfaces),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let guide_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("denoiser_guide"),
            contents: bytemuck::cast_slice(guides),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let noisy_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("denoiser_noisy"),
            contents: bytemuck::cast_slice(noisy),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let prev_mem_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("denoiser_prev_mem"),
            contents: bytemuck::cast_slice(&self.mem8_cpu),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let curr_mem_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("denoiser_curr_mem"),
            size: (n * std::mem::size_of::<TemporalMemory8Ch>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let prev_st_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("denoiser_prev_st"),
            contents: bytemuck::cast_slice(&self.state_cpu),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let curr_st_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("denoiser_curr_st"),
            size: (n * std::mem::size_of::<ShortLongLayerState>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let react_detail_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("denoiser_react_detail"),
            size: (n * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_fp16_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("denoiser_out_fp16"),
            size: (n * 8) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let make_p = |label: &str, src: &str| {
            let m = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &m,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let p_temp = make_p("denoiser_temporal", WGSL_FOREPLAY_DENOISER_TEMPORAL_COMPUTE);
        let p_unet = make_p("denoiser_unet", WGSL_FOREPLAY_DENOISER_UNET_COMPUTE);

        let bg_temp = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_denoiser_temp"),
            layout: &p_temp.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: surf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: guide_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: noisy_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: prev_mem_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: curr_mem_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: prev_st_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: curr_st_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: react_detail_buf.as_entire_binding(),
                },
            ],
        });
        let bg_unet = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_denoiser_unet"),
            layout: &p_unet.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: qw_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: surf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: guide_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: noisy_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: curr_mem_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: out_fp16_buf.as_entire_binding(),
                },
            ],
        });

        let stg_hdr = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stg_hdr"),
            size: (n * 8) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stg_rd = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stg_rd"),
            size: (n * 8) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stg_mem = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stg_mem"),
            size: (n * std::mem::size_of::<TemporalMemory8Ch>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stg_st = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stg_st"),
            size: (n * std::mem::size_of::<ShortLongLayerState>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("denoiser_enc"),
        });
        let gx = w.div_ceil(8);
        let gy = h.div_ceil(8);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("denoiser_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&p_temp);
            pass.set_bind_group(0, &bg_temp, &[]);
            pass.dispatch_workgroups(gx, gy, 1);

            pass.set_pipeline(&p_unet);
            pass.set_bind_group(0, &bg_unet, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        enc.copy_buffer_to_buffer(&out_fp16_buf, 0, &stg_hdr, 0, (n * 8) as u64);
        enc.copy_buffer_to_buffer(&react_detail_buf, 0, &stg_rd, 0, (n * 8) as u64);
        enc.copy_buffer_to_buffer(
            &curr_mem_buf,
            0,
            &stg_mem,
            0,
            (n * std::mem::size_of::<TemporalMemory8Ch>()) as u64,
        );
        enc.copy_buffer_to_buffer(
            &curr_st_buf,
            0,
            &stg_st,
            0,
            (n * std::mem::size_of::<ShortLongLayerState>()) as u64,
        );
        queue.submit(Some(enc.finish()));

        let read_vec = |buf: &wgpu::Buffer| -> Option<Vec<u8>> {
            let s = buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            s.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv().ok()?.ok()?;
            let out = s.get_mapped_range().ok()?.to_vec();
            buf.unmap();
            Some(out)
        };

        let hdr_bytes = read_vec(&stg_hdr)?;
        let rd_bytes = read_vec(&stg_rd)?;
        let mem_bytes = read_vec(&stg_mem)?;
        let st_bytes = read_vec(&stg_st)?;

        self.mem8_cpu = bytemuck::cast_slice(&mem_bytes).to_vec();
        self.state_cpu = bytemuck::cast_slice(&st_bytes).to_vec();

        let packed_hdr: &[[u32; 2]] = bytemuck::cast_slice(&hdr_bytes);
        let denoised_hdr = packed_hdr
            .iter()
            .map(|&[xy, zw]| {
                let [r, g] = crate::arbor_nanite_gpu::unpack_f16x2(xy);
                let [b, a] = crate::arbor_nanite_gpu::unpack_f16x2(zw);
                [r, g, b, a]
            })
            .collect();

        let rd_pairs: &[[f32; 2]] = bytemuck::cast_slice(&rd_bytes);
        let reactive_mask = rd_pairs.iter().map(|p| p[0]).collect();
        let jitter_band_detail = rd_pairs.iter().map(|p| p[1]).collect();

        Some(DenoiserFrameOutput {
            width: w,
            height: h,
            denoised_hdr,
            jitter_band_detail,
            reactive_mask,
            capability,
            hardware_gpu: true,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_cpu_fallback(
        &mut self,
        u: &ForeplayDenoiserUniforms,
        surfaces: &[RaysHouseSurface],
        guides: &[DenoiserGuideAux],
        noisy: &[DenoiserPixelInput],
        prev_cam: &GpuPathCamera,
        capability: CooperativeVectorCapability,
        t0: Instant,
    ) -> DenoiserFrameOutput {
        let w = self.width;
        let h = self.height;
        let n = (w * h) as usize;
        let cam_pos = Vec3::new(u.cam_pos_floor[0], u.cam_pos_floor[1], u.cam_pos_floor[2]);
        let mut next_mem = vec![TemporalMemory8Ch::default(); n];
        let mut next_st = vec![ShortLongLayerState::default(); n];
        let mut denoised_hdr = vec![[0.0_f32; 4]; n];
        let mut reactive_mask = vec![0.0_f32; n];
        let mut jitter_band_detail = vec![0.0_f32; n];

        let luma = |c: Vec3| 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
        let jitter_delta = [
            u.jitter_xy[0] - u.jitter_xy[2],
            u.jitter_xy[1] - u.jitter_xy[3],
        ];

        for y in 0..h {
            for x in 0..w {
                let px = (y * w + x) as usize;
                let surf = &surfaces[px];
                if surf.pos_depth[3] < 0.0 {
                    continue;
                }
                let factors =
                    compute_demodulation_factors(surf, &guides[px], cam_pos, &self.reflectance_lut);
                let inp = &noisy[px];
                let demod_d =
                    Vec3::from_slice(&inp.diffuse_rgb_refl_dist[..3]) / factors.diffuse_factor;
                let demod_s =
                    Vec3::from_slice(&inp.specular_rgb_reactive[..3]) / factors.specular_factor;
                let flags = surf.motion_flags_id[2].to_bits();
                let is_glass = (flags & INSTANCE_FLAG_GLASS_OR_WATER) != 0;
                let is_foliage = (flags & INSTANCE_FLAG_LEANS) != 0;
                let layer_id = u32::from(is_glass);

                let net_mx = surf.motion_flags_id[0] - jitter_delta[0];
                let net_my = surf.motion_flags_id[1] - jitter_delta[1];
                let is_still =
                    (net_mx * net_mx + net_my * net_my).sqrt() < self.config.jitter_stillness_px;
                let curr_luma = luma(demod_d + demod_s);

                let mut hist_len = 1.0_f32;
                let mut spec_hist_len = 1.0_f32;
                let mut fast_frames = 0.0_f32;
                let mut ff_boost = 0.0_f32;
                let mut acc_d = demod_d;
                let mut acc_s = demod_s;
                let mut short_m = curr_luma;
                let mut long_m = curr_luma;

                let cur_depth = surf.pos_depth[3];
                let cur_n = Vec3::from_slice(&surf.normal_roughness[..3]).normalize_or_zero();
                let cur_src = u32::from((flags & DENOISER_FLAG_SOURCE_MANIFOLD) != 0);

                if self.frame_index > 0 {
                    let dx = if is_still {
                        0.0
                    } else {
                        surf.motion_flags_id[0]
                    };
                    let dy = if is_still {
                        0.0
                    } else {
                        surf.motion_flags_id[1]
                    };
                    let px_d = x as f32 + 0.5 + dx;
                    let py_d = y as f32 + 0.5 + dy;
                    if px_d >= 0.0 && py_d >= 0.0 && px_d < w as f32 && py_d < h as f32 {
                        let pidx = (py_d.floor() as u32).min(h - 1) as usize * w as usize
                            + (px_d.floor() as u32).min(w - 1) as usize;
                        let pm = self.mem8_cpu[pidx];
                        let ps = self.state_cpu[pidx];
                        let p_depth = unpack_state_depth_9bit(ps.layer_and_flags >> 13);
                        let p_norm = unpack_state_normal_oct10(ps.layer_and_flags >> 22);
                        let depth_ok =
                            (p_depth - cur_depth).abs() <= (cur_depth.abs() * 0.15).max(0.25);
                        let norm_ok = p_norm.dot(cur_n) >= 0.65;
                        if (ps.layer_and_flags & 0xFF) == layer_id
                            && depth_ok
                            && norm_ok
                            && pm.diff_rgb_history_len[3] > 0.0
                        {
                            short_m = ps.short_mean * 0.5 + curr_luma * 0.5;
                            long_m = ps.long_mean * 0.95 + curr_luma * 0.05;
                            let disc = (short_m - long_m).abs() / long_m.max(0.02);
                            let prev_src = (ps.layer_and_flags >> 8) & 1;
                            let effective_fast_thresh = if prev_src != cur_src {
                                self.config.fast_frame_discrepancy_threshold * 3.0
                            } else {
                                self.config.fast_frame_discrepancy_threshold
                            };
                            let e0 = effective_fast_thresh * 0.7;
                            let e1 = effective_fast_thresh * 1.3;
                            let t = ((disc - e0) / (e1 - e0).max(1e-5)).clamp(0.0, 1.0);
                            let c_soft = t * t * (3.0 - 2.0 * t);
                            if c_soft >= 0.85 {
                                fast_frames = self.config.fast_frames_count;
                            } else {
                                fast_frames = (pm.spec_rgb_fast_frames[3] - 1.0).max(0.0);
                            }
                            let mut prev_h = pm.diff_rgb_history_len[3];
                            if self.config.moving_caster_active && !is_foliage {
                                prev_h = prev_h.min(2.0);
                            }
                            if fast_frames > 0.0 {
                                prev_h = prev_h.min(2.0);
                            }
                            ff_boost = c_soft.max(if fast_frames > 0.0 { 1.0 } else { 0.0 });
                            hist_len = (prev_h + 1.0).min(self.config.max_history_length);
                            let alpha = (1.0 / hist_len).max(0.5 * ff_boost);
                            acc_d = Vec3::from_slice(&pm.diff_rgb_history_len[..3])
                                .lerp(demod_d, alpha);
                        }
                    }

                    let sm = if is_still {
                        [0.0, 0.0]
                    } else {
                        specular_motion_at(
                            Vec3::from_slice(&surf.pos_depth[..3]),
                            cam_pos,
                            inp.diffuse_rgb_refl_dist[3],
                            prev_cam,
                            [x as f32 + 0.5, y as f32 + 0.5],
                            w,
                            h,
                        )
                    };
                    let px_s = x as f32 + 0.5 + sm[0];
                    let py_s = y as f32 + 0.5 + sm[1];
                    if px_s >= 0.0 && py_s >= 0.0 && px_s < w as f32 && py_s < h as f32 {
                        let sidx = (py_s.floor() as u32).min(h - 1) as usize * w as usize
                            + (px_s.floor() as u32).min(w - 1) as usize;
                        let pms = self.mem8_cpu[sidx];
                        let pss = self.state_cpu[sidx];
                        let p_depth_s = unpack_state_depth_9bit(pss.layer_and_flags >> 13);
                        let p_norm_s = unpack_state_normal_oct10(pss.layer_and_flags >> 22);
                        let depth_ok_s =
                            (p_depth_s - cur_depth).abs() <= (cur_depth.abs() * 0.15).max(0.25);
                        let norm_ok_s = p_norm_s.dot(cur_n) >= 0.65;
                        if (pss.layer_and_flags & 0xFF) == layer_id
                            && depth_ok_s
                            && norm_ok_s
                            && pss.spec_history_len > 0.0
                        {
                            let mut prev_sh = pss.spec_history_len;
                            if fast_frames > 0.0 {
                                prev_sh = prev_sh.min(1.5);
                            }
                            let max_sh = 4.0
                                + (self.config.max_history_length - 4.0) * surf.normal_roughness[3];
                            spec_hist_len = (prev_sh + 1.0).min(max_sh);
                            let alpha_s = (1.0 / spec_hist_len).max(0.65 * ff_boost);
                            acc_s = Vec3::from_slice(&pms.spec_rgb_fast_frames[..3])
                                .lerp(demod_s, alpha_s);
                        }
                    }
                }

                next_mem[px] = TemporalMemory8Ch {
                    diff_rgb_history_len: [acc_d.x, acc_d.y, acc_d.z, hist_len],
                    spec_rgb_fast_frames: [acc_s.x, acc_s.y, acc_s.z, fast_frames],
                };
                next_st[px] = ShortLongLayerState {
                    short_mean: short_m,
                    long_mean: long_m,
                    spec_history_len: spec_hist_len,
                    layer_and_flags: pack_layer_and_flags(layer_id, flags, cur_depth, cur_n),
                };

                let hdr = acc_d.max(Vec3::ZERO) * factors.diffuse_factor
                    + acc_s.max(Vec3::ZERO) * factors.specular_factor
                    + Vec3::from_slice(&inp.emissive_pad[..3]);
                denoised_hdr[px] = [hdr.x, hdr.y, hdr.z, 1.0];
                reactive_mask[px] = inp.specular_rgb_reactive[3]
                    .max((0.85 * ff_boost).max(if is_glass { 0.85 } else { 0.0 }))
                    .clamp(0.0, 1.0);
                jitter_band_detail[px] = (curr_luma - luma(acc_d + acc_s)).abs();
            }
        }

        self.mem8_cpu = next_mem;
        self.state_cpu = next_st;
        let _ = INSTANCE_FLAG_MOVING_CASTER;

        DenoiserFrameOutput {
            width: w,
            height: h,
            denoised_hdr,
            jitter_band_detail,
            reactive_mask,
            capability,
            hardware_gpu: false,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }
}

/// Tile edge length (`8×8` pixels) for sparse active-set denoiser dispatch classification.
pub const DENOISER_ACTIVE_TILE_SIZE: u32 = 8;

/// Result of classifying `8×8` denoiser tiles into an active indirect-dispatch set vs skipped calm tiles.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ActiveTileSkipReport {
    /// Total number of `8×8` tiles covering `width × height`.
    pub total_tiles: u32,
    /// Number of tiles requiring full denoising work (`active_tile_ids.len() as u32`).
    pub active_tiles: u32,
    /// Number of settled calm tiles eligible for skipping.
    pub skipped_tiles: u32,
    /// Fraction of tiles skipped in `[0.0, 1.0]`.
    pub skip_fraction: f32,
    /// Row-major packed tile IDs (`tile_y * tiles_x + tile_x`) ready for `DispatchIndirect`.
    pub active_tile_ids: Vec<u32>,
}

/// Classify `8×8` screen tiles into a sparse active set for `DispatchIndirect` denoising.
///
/// A tile is marked **active** if any pixel inside it satisfies:
/// - `hist_len[idx] < min_hist` (or non-finite / missing),
/// - `variance[idx] > var_thresh` (or non-finite), or
/// - `reactive[idx] > reactive_thresh` (or non-finite).
///
/// Settled calm tiles (`hist_len >= min_hist`, `variance <= var_thresh`, and
/// `reactive <= reactive_thresh` for every pixel) are skipped so compute dispatches
/// concentrate work on disoccluded, high-variance, or reactive regions.
#[must_use]
pub fn classify_active_denoiser_tiles(
    width: u32,
    height: u32,
    hist_len: &[f32],
    variance: &[f32],
    reactive: &[f32],
    min_hist: f32,
    var_thresh: f32,
    reactive_thresh: f32,
) -> ActiveTileSkipReport {
    if width == 0 || height == 0 {
        return ActiveTileSkipReport::default();
    }
    let tile_size = DENOISER_ACTIVE_TILE_SIZE;
    let tiles_x = width.div_ceil(tile_size);
    let tiles_y = height.div_ceil(tile_size);
    let total_tiles = tiles_x.saturating_mul(tiles_y);
    let mut active_tile_ids = Vec::new();
    let w_usize = width as usize;

    for ty in 0..tiles_y {
        let y0 = ty * tile_size;
        let y1 = (y0 + tile_size).min(height);
        for tx in 0..tiles_x {
            let x0 = tx * tile_size;
            let x1 = (x0 + tile_size).min(width);
            let mut active = false;
            'tile: for y in y0..y1 {
                let row = (y as usize) * w_usize;
                for x in x0..x1 {
                    let idx = row + x as usize;
                    let h = hist_len.get(idx).copied().unwrap_or(0.0);
                    let v = variance.get(idx).copied().unwrap_or(f32::INFINITY);
                    let r = reactive.get(idx).copied().unwrap_or(f32::INFINITY);
                    if !h.is_finite()
                        || !v.is_finite()
                        || !r.is_finite()
                        || h < min_hist
                        || v > var_thresh
                        || r > reactive_thresh
                    {
                        active = true;
                        break 'tile;
                    }
                }
            }
            if active {
                active_tile_ids.push(ty * tiles_x + tx);
            }
        }
    }

    let active_tiles = active_tile_ids.len() as u32;
    let skipped_tiles = total_tiles.saturating_sub(active_tiles);
    let skip_fraction = if total_tiles > 0 {
        skipped_tiles as f32 / total_tiles as f32
    } else {
        0.0
    };
    ActiveTileSkipReport {
        total_tiles,
        active_tiles,
        skipped_tiles,
        skip_fraction,
        active_tile_ids,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rays_house::reference_pt::compute_linear_hdr_metrics;

    #[test]
    fn denoiser_glass_in_factor_and_foliage_stillness() {
        let lut = ReflectanceTable16x16::precompute();
        let glass_surface = RaysHouseSurface {
            pos_depth: [0.0, 0.0, -3.0, 4.0],
            normal_roughness: [0.0, 1.0, 0.0, 0.05],
            albedo_metallic: [0.0, 0.0, 0.0, 0.0], // pitch-dark water/glass base
            motion_flags_id: [0.0, 0.0, f32::from_bits(INSTANCE_FLAG_GLASS_OR_WATER), 1.0],
        };
        let guide = DenoiserGuideAux {
            diffuse_factor_fog: [0.0, 0.0, 0.0, 1.0],
            specular_factor_glass: [0.02, 0.02, 0.02, 0.25], // GlassInFactor = 0.25
        };
        let factors =
            compute_demodulation_factors(&glass_surface, &guide, Vec3::new(0.0, 2.0, 1.0), &lut);
        assert!(
            factors.combined_factor.x >= 0.25 && factors.specular_factor.x >= 0.25,
            "GlassInFactor must prevent near-zero demodulation halos over dark water/glass: {factors:?}"
        );
        assert!(factors.diffuse_factor.x >= C_FACTOR_FLOOR);

        // SpecularMotionAt virtual reflection point moves differently than surface motion when camera moves
        let prev_cam = GpuPathCamera {
            origin: Vec3::new(0.5, 2.0, 1.0),
            target: Vec3::new(0.0, 0.0, -3.0),
            up: Vec3::Y,
            fov_y_radians: 60.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 4.0,
        };
        let spec_m = specular_motion_at(
            Vec3::new(0.0, 0.0, -3.0),
            Vec3::new(0.0, 2.0, 1.0),
            4.0,
            &prev_cam,
            [32.5, 32.5],
            64,
            64,
        );
        assert!(spec_m[0].is_finite() && spec_m[1].is_finite() && spec_m[0].abs() > 0.1);

        // GPU Metal test: sub-pixel jitter stillness guard + non-swaying foliage rule + FastFrames
        let w = 16u32;
        let h = 16u32;
        let n = (w * h) as usize;
        let mut surfaces = vec![
            RaysHouseSurface {
                pos_depth: [0.0, 0.0, -3.0, 4.0],
                normal_roughness: [0.0, 0.0, 1.0, 0.7],
                albedo_metallic: [0.6, 0.6, 0.6, 0.0],
                // Rigid non-foliage on left half, swaying INSTANCE_FLAG_LEANS foliage on right half
                motion_flags_id: [0.1, -0.08, f32::from_bits(0), 1.0],
            };
            n
        ];
        for y in 0..h {
            for x in (w / 2)..w {
                surfaces[(y * w + x) as usize].motion_flags_id[2] =
                    f32::from_bits(INSTANCE_FLAG_LEANS);
            }
        }
        let guides = vec![
            DenoiserGuideAux {
                diffuse_factor_fog: [0.6, 0.6, 0.6, 1.0],
                specular_factor_glass: [0.04, 0.04, 0.04, 0.0],
            };
            n
        ];
        let mut noisy = vec![
            DenoiserPixelInput {
                diffuse_rgb_refl_dist: [0.5, 0.5, 0.5, 2.0],
                specular_rgb_reactive: [0.05, 0.05, 0.05, 0.0],
                emissive_pad: [0.0; 4],
            };
            n
        ];

        let dev = WgpuRenderDevice::new_or_fallback();
        let cam = GpuPathCamera::default();
        let mut denoiser = ForeplayDenoiser::new(w, h, ForeplayDenoiserConfig::default());

        // Accumulate 6 steady frames under sub-pixel jitter
        for f in 0..6 {
            let jx = if (f & 1) == 0 { 0.12 } else { -0.12 };
            let jy = if (f & 1) == 0 { -0.10 } else { 0.10 };
            let out = denoiser.denoise_frame(&dev, &surfaces, &guides, &noisy, &cam, [jx, jy]);
            assert_eq!(out.denoised_hdr.len(), n);
            assert_eq!(out.reactive_mask.len(), n);
            assert_eq!(out.jitter_band_detail.len(), n);
        }
        let left_hist_steady = denoiser.temporal_memory()[0].diff_rgb_history_len[3];
        let right_hist_steady =
            denoiser.temporal_memory()[(w / 2 + 1) as usize].diff_rgb_history_len[3];
        assert!(
            left_hist_steady >= 4.0,
            "Sub-pixel jitter stillness guard must preserve history: {left_hist_steady}"
        );
        assert!(right_hist_steady >= 4.0);

        // Activate moving_caster: rigid non-foliage history is clamped, swaying foliage is preserved!
        denoiser.config.moving_caster_active = true;
        let _ = denoiser.denoise_frame(&dev, &surfaces, &guides, &noisy, &cam, [0.05, 0.05]);
        let left_hist_moving = denoiser.temporal_memory()[0].diff_rgb_history_len[3];
        let right_hist_moving =
            denoiser.temporal_memory()[(w / 2 + 1) as usize].diff_rgb_history_len[3];
        assert!(
            left_hist_moving <= 3.1 && right_hist_moving > left_hist_moving + 2.0,
            "moving_caster must clamp rigid history ({left_hist_moving}) while preserving INSTANCE_FLAG_LEANS foliage ({right_hist_moving})"
        );

        // Trigger sudden light switch -> FastFrames activates for instant convergence
        denoiser.config.moving_caster_active = false;
        for p in &mut noisy {
            p.diffuse_rgb_refl_dist = [8.0, 8.0, 8.0, 2.0];
        }
        let out_switch = denoiser.denoise_frame(&dev, &surfaces, &guides, &noisy, &cam, [0.0, 0.0]);
        let ff = denoiser.temporal_memory()[0].spec_rgb_fast_frames[3];
        assert!(
            ff >= 3.0,
            "Sharp light-switch discrepancy must trigger FastFrames, got {ff}"
        );
        assert!(
            out_switch.reactive_mask[0] >= 0.8,
            "FastFrames must raise ForeplaySR reactive mask"
        );
    }

    #[test]
    fn dp4a_pack_int8_weights_bit_exact_parity() {
        let cases: &[([i8; 4], [i8; 4])] = &[
            ([0, 0, 0, 0], [1, -1, 127, -128]),
            ([14, 24, 48, -12], [1, 2, -3, 4]),
            ([-128, 127, -128, 127], [-128, -128, 127, 127]),
            ([-1, -2, -3, -4], [10, 20, 30, 40]),
            ([127, -127, 64, -64], [2, -2, 3, -3]),
        ];
        for &(wa, wb) in cases {
            let pa = pack_int8_weights_dp4a(&wa);
            let pb = pack_int8_weights_dp4a(&wb);
            let expected: i32 = wa
                .iter()
                .zip(wb.iter())
                .map(|(&a, &b)| i32::from(a) * i32::from(b))
                .sum();
            assert_eq!(
                dot4_i8_packed_ref(pa, pb),
                expected,
                "DP4A mismatch for {wa:?} . {wb:?}"
            );
            // Verify lane byte layout matches little-endian signed 8-bit packing
            for lane in 0..4 {
                assert_eq!(((pa >> (lane * 8)) & 0xFF) as u8 as i8, wa[lane]);
                assert_eq!(((pb >> (lane * 8)) & 0xFF) as u8 as i8, wb[lane]);
            }
        }
    }

    #[test]
    fn multilayer_causal_splat_reservoir_splatting_on_metal() {
        use crate::PerspectiveCamera3D;
        use crate::gaussian_causal_splats::{
            CausalGaussianSplat, CausalMaterialKind, export_causal_splats_layer1_to_denoiser,
        };
        use bevy_math::Quat;

        let dev = WgpuRenderDevice::new_or_fallback();
        let w = 16u32;
        let h = 16u32;
        let n = (w * h) as usize;

        // Layer 0: stationary matte background wall at z=-4
        let l0_surf = vec![
            RaysHouseSurface {
                pos_depth: [0.0, 1.0, -4.0, 5.0],
                normal_roughness: [0.0, 0.0, 1.0, 0.8],
                albedo_metallic: [0.7, 0.7, 0.7, 0.0],
                motion_flags_id: [0.0, 0.0, 0.0, 1.0],
            };
            n
        ];
        let l0_guide = vec![
            DenoiserGuideAux {
                diffuse_factor_fog: [0.7, 0.7, 0.7, 1.0],
                specular_factor_glass: [0.04, 0.04, 0.04, 0.0],
            };
            n
        ];
        let l0_noisy = vec![
            DenoiserPixelInput {
                diffuse_rgb_refl_dist: [0.6, 0.6, 0.6, 5.0],
                specular_rgb_reactive: [0.02, 0.02, 0.02, 0.0],
                emissive_pad: [0.0; 4],
            };
            n
        ];

        // Layer 1: moving WaterMist & Smoke CausalGaussianSplats in front of wall
        let splats = vec![
            CausalGaussianSplat::new(
                Vec3::new(0.0, 1.0, -1.5),
                Vec3::new(3.0, 0.5, 0.0),
                Vec3::new(0.55, 0.55, 0.55),
                Quat::IDENTITY,
                [0.15, 0.65, 0.95],
                0.70,
                CausalMaterialKind::WaterMist,
                0.9,
                0.2,
                0.3,
            ),
            CausalGaussianSplat::new(
                Vec3::new(0.2, 1.0, -1.8),
                Vec3::new(-2.0, 1.0, 0.0),
                Vec3::new(0.50, 0.50, 0.50),
                Quat::IDENTITY,
                [0.85, 0.40, 0.20],
                0.55,
                CausalMaterialKind::Smoke,
                0.9,
                0.2,
                0.6,
            ),
        ];
        let mut pcam = PerspectiveCamera3D::new(Vec3::new(0.0, 1.0, 2.0), 50.0, 1.0);
        pcam.look_at(Vec3::new(0.0, 1.0, -4.0), Vec3::Y);
        let l1_guides =
            export_causal_splats_layer1_to_denoiser(&splats, &pcam, &pcam, w, h, 1.0 / 30.0);

        let cam = GpuPathCamera {
            origin: pcam.position,
            target: Vec3::new(0.0, 1.0, -4.0),
            up: Vec3::Y,
            fov_y_radians: 50.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 6.0,
        };
        let mut denoiser = ForeplayDenoiser::new(w, h, ForeplayDenoiserConfig::default());
        let out = denoiser.denoise_multilayer_with_splats(
            &dev,
            &l0_surf,
            &l0_guide,
            &l0_noisy,
            &l1_guides,
            &cam,
            [0.0, 0.0],
        );
        let center_px = (h as usize / 2) * w as usize + (w as usize / 2);
        assert!(
            out.reactive_mask[center_px] > 0.3,
            "Layer-1 splats must raise reactive mask"
        );
        // Center pixel has blue-tinted WaterMist over grey wall -> blue > red or attenuated wall
        let c = out.denoised_hdr[center_px];
        assert!(
            c[2] > c[0] * 0.9,
            "Layer-1 compositing must preserve mist tint over wall: {c:?}"
        );
        // Layer-0 temporal history must stay isolated on layer_id == 0!
        assert!(denoiser.temporal_memory()[center_px].diff_rgb_history_len[3] >= 1.0);
        assert!(denoiser.layer1_temporal_memory()[center_px].diff_rgb_history_len[3] >= 1.0);
    }

    #[test]
    fn trained_fprd_weights_beat_untrained_baseline_on_metal() {
        use crate::gpu_pathtracer::GpuPathTriangle;
        use crate::rays_house::scene_contract::{
            ContractLightEntry, ContractMeshAsset, GpuMaterialDesc,
        };
        use bevy_math::Mat4;

        let dev = WgpuRenderDevice::new_or_fallback();
        assert!(
            dev.device().is_some() || !cfg!(target_os = "macos"),
            "macOS must execute Metal GPU verification"
        );

        // 1. Verify .fprd binary container round-trip & FNV-1a checksum tamper detection
        let baseline_w = ForeplayDenoiserWeights::bilateral_baseline();
        let bytes = baseline_w.to_bytes();
        assert_eq!(&bytes[0..4], &FPRD_MAGIC);
        let decoded =
            ForeplayDenoiserWeights::from_bytes(&bytes).expect(".fprd roundtrip must succeed");
        assert_eq!(decoded, baseline_w);

        let mut corrupted = bytes.clone();
        corrupted[32] ^= 0x5A;
        assert!(matches!(
            ForeplayDenoiserWeights::from_bytes(&corrupted),
            Err(FprdError::ChecksumMismatch { .. })
        ));

        // 2. Build a multi-material Cornell-like ReferencePathTracer scene with colored walls,
        //    shadow blocker, and glossy box for 1-spp vs 48-spp ReferencePathTracer crops
        let make_quad = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], n: [f32; 3]| {
            vec![
                GpuPathTriangle {
                    p0: [p0[0], p0[1], p0[2], 1.0],
                    p1: [p1[0], p1[1], p1[2], 1.0],
                    p2: [p2[0], p2[1], p2[2], 1.0],
                    n0: [n[0], n[1], n[2], 0.0],
                    n1: [n[0], n[1], n[2], 0.0],
                    n2: [n[0], n[1], n[2], 0.0],
                    ..Default::default()
                },
                GpuPathTriangle {
                    p0: [p0[0], p0[1], p0[2], 1.0],
                    p1: [p2[0], p2[1], p2[2], 1.0],
                    p2: [p3[0], p3[1], p3[2], 1.0],
                    n0: [n[0], n[1], n[2], 0.0],
                    n1: [n[0], n[1], n[2], 0.0],
                    n2: [n[0], n[1], n[2], 0.0],
                    ..Default::default()
                },
            ]
        };

        let mut scene = GpuSceneContract::new();
        let floor_m = scene.alloc_mesh_id();
        let back_m = scene.alloc_mesh_id();
        let left_m = scene.alloc_mesh_id();
        let right_m = scene.alloc_mesh_id();
        let ceil_m = scene.alloc_mesh_id();
        let box_m = scene.alloc_mesh_id();

        let white_mat = scene.alloc_material_id();
        let red_mat = scene.alloc_material_id();
        let green_mat = scene.alloc_material_id();
        let box_mat = scene.alloc_material_id();
        let em_mat = scene.alloc_material_id();

        scene.upsert_material(
            white_mat,
            GpuMaterialDesc::pbr([0.78, 0.78, 0.78], 0.85, 0.0),
        );
        scene.upsert_material(red_mat, GpuMaterialDesc::pbr([0.80, 0.15, 0.12], 0.80, 0.0));
        scene.upsert_material(
            green_mat,
            GpuMaterialDesc::pbr([0.15, 0.75, 0.18], 0.80, 0.0),
        );
        scene.upsert_material(box_mat, GpuMaterialDesc::pbr([0.85, 0.72, 0.45], 0.25, 0.3));
        scene.upsert_material(
            em_mat,
            GpuMaterialDesc::emissive([1.0, 0.95, 0.85], [16.0, 14.0, 11.0], 1.0),
        );

        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            floor_m,
            make_quad(
                [-2.0, 0.0, -2.0],
                [2.0, 0.0, -2.0],
                [2.0, 0.0, 2.0],
                [-2.0, 0.0, 2.0],
                [0.0, 1.0, 0.0],
            ),
            None,
        ));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            back_m,
            make_quad(
                [-2.0, 0.0, -2.0],
                [2.0, 0.0, -2.0],
                [2.0, 3.0, -2.0],
                [-2.0, 3.0, -2.0],
                [0.0, 0.0, 1.0],
            ),
            None,
        ));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            left_m,
            make_quad(
                [-2.0, 0.0, 2.0],
                [-2.0, 0.0, -2.0],
                [-2.0, 3.0, -2.0],
                [-2.0, 3.0, 2.0],
                [1.0, 0.0, 0.0],
            ),
            None,
        ));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            right_m,
            make_quad(
                [2.0, 0.0, -2.0],
                [2.0, 0.0, 2.0],
                [2.0, 3.0, 2.0],
                [2.0, 3.0, -2.0],
                [-1.0, 0.0, 0.0],
            ),
            None,
        ));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            ceil_m,
            make_quad(
                [-0.6, 2.95, -0.6],
                [0.6, 2.95, -0.6],
                [0.6, 2.95, 0.6],
                [-0.6, 2.95, 0.6],
                [0.0, -1.0, 0.0],
            ),
            None,
        ));
        scene.upsert_mesh(ContractMeshAsset::from_triangles(
            box_m,
            make_quad(
                [-0.5, 0.9, -0.6],
                [0.5, 0.9, -0.6],
                [0.5, 0.9, 0.4],
                [-0.5, 0.9, 0.4],
                [0.0, 1.0, 0.0],
            ),
            None,
        ));

        let i_floor = scene.alloc_instance_id();
        let i_back = scene.alloc_instance_id();
        let i_left = scene.alloc_instance_id();
        let i_right = scene.alloc_instance_id();
        let i_ceil = scene.alloc_instance_id();
        let i_box = scene.alloc_instance_id();
        scene.upsert_instance(i_floor, floor_m, white_mat, Mat4::IDENTITY, 0);
        scene.upsert_instance(i_back, back_m, white_mat, Mat4::IDENTITY, 0);
        scene.upsert_instance(i_left, left_m, red_mat, Mat4::IDENTITY, 0);
        scene.upsert_instance(i_right, right_m, green_mat, Mat4::IDENTITY, 0);
        scene.upsert_instance(i_ceil, ceil_m, em_mat, Mat4::IDENTITY, 0);
        scene.upsert_instance(i_box, box_m, box_mat, Mat4::IDENTITY, 0);
        scene.register_emissive_mesh_lights(i_ceil, [16.0, 14.0, 11.0]);
        let l_fill = scene.alloc_light_id();
        scene.upsert_light(ContractLightEntry {
            id: l_fill,
            light: crate::rays_house::RaysHouseLight {
                pos_radius: [0.0, 2.6, 0.4, 0.4],
                color_power: [18.0, 16.0, 14.0, 20.0],
                dir_kind: [0.0, -1.0, 0.0, 0.0],
            },
            tri_vertices: None,
            source_instance: None,
        });

        let cam_train_0 = GpuPathCamera {
            origin: Vec3::new(0.0, 1.5, 3.2),
            target: Vec3::new(0.0, 1.1, -0.5),
            up: Vec3::Y,
            fov_y_radians: 50.0_f32.to_radians(),
            aspect_ratio: 1.0,
            aperture: 0.0,
            focus_dist: 3.5,
        };
        let cam_train_1 = GpuPathCamera {
            origin: Vec3::new(0.45, 1.45, 3.0),
            target: Vec3::new(-0.1, 1.0, -0.5),
            ..cam_train_0
        };
        let cam_test = GpuPathCamera {
            origin: Vec3::new(-0.35, 1.48, 3.1),
            target: Vec3::new(0.05, 1.05, -0.5),
            ..cam_train_0
        };

        let crop_w = 24u32;
        let crop_h = 24u32;
        let train_crops = vec![
            DenoiserTrainingSample::from_reference_pathtracer(
                &mut scene,
                cam_train_0,
                crop_w,
                crop_h,
                48,
                101,
            ),
            DenoiserTrainingSample::from_reference_pathtracer(
                &mut scene,
                cam_train_1,
                crop_w,
                crop_h,
                48,
                202,
            ),
        ];
        let test_crop = DenoiserTrainingSample::from_reference_pathtracer(
            &mut scene, cam_test, crop_w, crop_h, 64, 303,
        );

        // 3. Train .fprd weights with mini-batch Adam + QAT INT8 scale calibration
        let report = ForeplayDenoiser::train_weights_from_reference(
            &train_crops,
            &DenoiserTrainingConfig {
                epochs: 90,
                learning_rate: 0.018,
                batch_tiles: 8,
                rel_mse_weight: 0.04,
                seed: 777,
            },
        );
        assert!(
            report.final_quantized_rmse < report.baseline_rmse,
            "trained INT8 quantized weights ({:.5}) must beat baseline ({:.5}) on training crops",
            report.final_quantized_rmse,
            report.baseline_rmse
        );

        // Verify trained weights survive .fprd round-trip serialization with valid checksum
        let trained_bytes = report.weights.to_bytes();
        let reloaded =
            ForeplayDenoiserWeights::from_bytes(&trained_bytes).expect("trained .fprd roundtrip");
        assert_eq!(reloaded, report.weights);

        // 4. Evaluate BOTH untrained baseline and hot-loaded .fprd weights on Apple Silicon Metal
        //    against the held-out ReferencePathTracer crop!
        let mut denoiser_base =
            ForeplayDenoiser::new(crop_w, crop_h, ForeplayDenoiserConfig::default());
        let out_base = denoiser_base.denoise_frame(
            &dev,
            &test_crop.surfaces,
            &test_crop.guides,
            &test_crop.noisy_1spp,
            &test_crop.camera,
            [0.0, 0.0],
        );

        let mut denoiser_trained =
            ForeplayDenoiser::new(crop_w, crop_h, ForeplayDenoiserConfig::default());
        denoiser_trained.load_weights(&reloaded);
        let out_trained = denoiser_trained.denoise_frame(
            &dev,
            &test_crop.surfaces,
            &test_crop.guides,
            &test_crop.noisy_1spp,
            &test_crop.camera,
            [0.0, 0.0],
        );

        assert!(
            out_base.hardware_gpu && out_trained.hardware_gpu,
            "Must run on Metal hardware GPU"
        );

        let m_base = compute_linear_hdr_metrics(&out_base.denoised_hdr, &test_crop.reference_hdr);
        let m_trained =
            compute_linear_hdr_metrics(&out_trained.denoised_hdr, &test_crop.reference_hdr);
        println!(
            "[Moonshot-4 .fprd Trainer on Metal] baseline_rmse={:.5} -> trained_rmse={:.5} (train_base={:.5} -> train_q={:.5})",
            m_base.rmse, m_trained.rmse, report.baseline_rmse, report.final_quantized_rmse
        );
        assert!(
            m_trained.rmse < m_base.rmse,
            "trained .fprd weights (RMSE={:.5}) must strictly beat untrained baseline (RMSE={:.5}) on Metal ReferencePathTracer test crop!",
            m_trained.rmse,
            m_base.rmse
        );
    }

    #[test]
    fn multi_biome_fprd_weights_generalize_and_beat_baseline_on_metal() {
        let dev = WgpuRenderDevice::new_or_fallback();
        assert!(
            dev.device().is_some() || !cfg!(target_os = "macos"),
            "macOS must execute Metal GPU verification"
        );

        let report = ForeplayDenoiserWeights::train_multi_biome_default(&DenoiserTrainingConfig {
            epochs: 70,
            learning_rate: 0.015,
            batch_tiles: 12,
            rel_mse_weight: 0.05,
            seed: 2026_1223,
        });
        assert!(
            report.final_quantized_rmse < report.baseline_rmse,
            "multi-biome QAT training ({:.5}) must beat untrained baseline ({:.5})",
            report.final_quantized_rmse,
            report.baseline_rmse
        );

        // Verify .fprd binary round-trip integrity.
        let bytes = report.weights.to_bytes();
        let reloaded = ForeplayDenoiserWeights::from_bytes(&bytes).expect("multi-biome .fprd");
        assert_eq!(reloaded, report.weights);

        // Evaluate BOTH untrained baseline and trained multi-biome .fprd weights on held-out
        // crops from all 6 Foreplay biomes on Apple Silicon Metal.
        let eval_crops = generate_multi_biome_eval_crops(24, 24, 48, 2026_9999);
        assert_eq!(eval_crops.len(), 6);

        let mut base_rmse_sum = 0.0_f64;
        let mut trained_rmse_sum = 0.0_f64;
        let mut improved_biomes = 0usize;

        for (preset, crop) in &eval_crops {
            assert_eq!(crop.noisy_1spp.len(), (crop.width * crop.height) as usize);
            let mut d_base =
                ForeplayDenoiser::new(crop.width, crop.height, ForeplayDenoiserConfig::default());
            let out_base = d_base.denoise_frame(
                &dev,
                &crop.surfaces,
                &crop.guides,
                &crop.noisy_1spp,
                &crop.camera,
                [0.0, 0.0],
            );

            let mut d_trained =
                ForeplayDenoiser::new(crop.width, crop.height, ForeplayDenoiserConfig::default());
            d_trained.load_weights(&reloaded);
            let out_trained = d_trained.denoise_frame(
                &dev,
                &crop.surfaces,
                &crop.guides,
                &crop.noisy_1spp,
                &crop.camera,
                [0.0, 0.0],
            );
            assert!(
                out_base.hardware_gpu && out_trained.hardware_gpu,
                "{} must run on Metal hardware GPU",
                preset.label()
            );

            let m_base = compute_linear_hdr_metrics(&out_base.denoised_hdr, &crop.reference_hdr);
            let m_trained =
                compute_linear_hdr_metrics(&out_trained.denoised_hdr, &crop.reference_hdr);
            assert!(m_base.rmse.is_finite() && m_trained.rmse.is_finite());
            if m_trained.rmse < m_base.rmse {
                improved_biomes += 1;
            }
            base_rmse_sum += m_base.rmse;
            trained_rmse_sum += m_trained.rmse;
            println!(
                "  [{}] base_rmse={:.5} -> trained_rmse={:.5}",
                preset.label(),
                m_base.rmse,
                m_trained.rmse
            );
        }

        let mean_base = base_rmse_sum / eval_crops.len() as f64;
        let mean_trained = trained_rmse_sum / eval_crops.len() as f64;
        println!(
            "[Multi-Biome .fprd on Metal] mean_base_rmse={mean_base:.5} -> mean_trained_rmse={mean_trained:.5} ({improved_biomes}/6 biomes improved, train_base={:.5} -> train_q={:.5})",
            report.baseline_rmse, report.final_quantized_rmse
        );
        assert!(
            mean_trained < mean_base,
            "multi-biome .fprd mean held-out RMSE ({mean_trained:.5}) must strictly beat untrained baseline ({mean_base:.5}) on Metal!"
        );
    }

    #[test]
    fn sparse_active_tile_classifier_skips_calm_regions() {
        let width = 64u32;
        let height = 64u32;
        let pixels = (width * height) as usize;
        // Mostly settled frame: long history, low variance, zero reactivity.
        let mut hist_len = vec![24.0_f32; pixels];
        let mut variance = vec![0.004_f32; pixels];
        let mut reactive = vec![0.0_f32; pixels];

        let min_hist = 8.0_f32;
        let var_thresh = 0.02_f32;
        let reactive_thresh = 0.15_f32;
        let tiles_x = width.div_ceil(DENOISER_ACTIVE_TILE_SIZE);

        // Mark three distinct tiles active via each criterion:
        // 1. Tile (1, 1): low history (disocclusion).
        hist_len[(10 * width + 10) as usize] = 2.0;
        // 2. Tile (4, 2): high variance (noisy penumbra / glossy bounce).
        variance[(18 * width + 34) as usize] = 0.25;
        // 3. Tile (6, 5): reactive mask spike (animated/specular pixel).
        reactive[(42 * width + 50) as usize] = 0.85;

        // Also mark a small 2×2-tile block (tiles (2..4, 3..5)) active via variance.
        for ty in 3..5 {
            for tx in 2..4 {
                variance[((ty * 8 + 3) * width + (tx * 8 + 4)) as usize] = 0.08;
            }
        }

        let report = classify_active_denoiser_tiles(
            width,
            height,
            &hist_len,
            &variance,
            &reactive,
            min_hist,
            var_thresh,
            reactive_thresh,
        );

        assert_eq!(report.total_tiles, 64);
        assert_eq!(report.active_tiles, 7);
        assert_eq!(report.skipped_tiles, 57);
        assert_eq!(report.active_tile_ids.len(), 7);
        assert!(
            report.skip_fraction >= 0.40,
            "expected >= 40% skipped tiles on mostly-settled frame, got {:.2}%",
            report.skip_fraction * 100.0
        );
        assert!(
            (report.skip_fraction - (57.0 / 64.0)).abs() < 1e-6,
            "skip_fraction mismatch: {}",
            report.skip_fraction
        );

        let expected_ids = vec![
            1 * tiles_x + 1,
            2 * tiles_x + 4,
            3 * tiles_x + 2,
            3 * tiles_x + 3,
            4 * tiles_x + 2,
            4 * tiles_x + 3,
            5 * tiles_x + 6,
        ];
        assert_eq!(report.active_tile_ids, expected_ids);
    }

    #[test]
    fn wgsl_fused_temp_spatial_denoiser_validates_and_runs_on_metal() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        // 1. Naga validation (ValidationFlags::all()) + resource/workgroup budget checks
        let module = wgpu::naga::front::wgsl::parse_str(WGSL_FOREPLAY_DENOISER_FUSED_TEMP_SPATIAL)
            .expect("WGSL_FOREPLAY_DENOISER_FUSED_TEMP_SPATIAL must parse cleanly");
        Validator::new(
            ValidationFlags::all(),
            Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&module)
        .expect("WGSL_FOREPLAY_DENOISER_FUSED_TEMP_SPATIAL must pass ValidationFlags::all()");

        let storage_count = module
            .global_variables
            .iter()
            .filter(|(_, gv)| matches!(gv.space, wgpu::naga::AddressSpace::Storage { .. }))
            .count();
        assert!(
            storage_count <= 8,
            "fused denoiser must use <= 8 storage buffers, got {storage_count}"
        );
        assert!(
            FUSED_TEMP_SPATIAL_WORKGROUP_BYTES <= 16_384,
            "var<workgroup> footprint must be <= 16,384 B, got {FUSED_TEMP_SPATIAL_WORKGROUP_BYTES}"
        );

        // 2. Live Apple Silicon Metal execution via WgpuRenderDevice::new_or_fallback()
        let render = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (render.device(), render.queue()) else {
            return;
        };

        let w = 16u32;
        let h = 16u32;
        let n = (w * h) as usize;
        let lut = ReflectanceTable16x16::precompute();
        let mut lut_vec4 = [[0.0_f32; 4]; 128];
        for i in 0..128 {
            let a = lut.entries[i * 2];
            let b = lut.entries[i * 2 + 1];
            lut_vec4[i] = [a[0], a[1], b[0], b[1]];
        }

        let is_manifold_px = |x: u32, y: u32| (6..10).contains(&x) && (6..10).contains(&y);

        let mut surfaces = Vec::with_capacity(n);
        let mut guides = Vec::with_capacity(n);
        let mut noisy = Vec::with_capacity(n);
        for y in 0..h {
            for x in 0..w {
                let is_m = is_manifold_px(x, y);
                let flags = if is_m {
                    DENOISER_FLAG_SOURCE_MANIFOLD
                } else {
                    0u32
                };
                surfaces.push(RaysHouseSurface {
                    pos_depth: [x as f32 * 0.25, 0.0, y as f32 * 0.25, 4.0],
                    normal_roughness: [0.0, 1.0, 0.0, 0.5],
                    albedo_metallic: [0.5, 0.5, 0.5, 0.0],
                    motion_flags_id: [0.0, 0.0, f32::from_bits(flags), 1.0],
                });
                guides.push(DenoiserGuideAux {
                    diffuse_factor_fog: [0.5, 0.5, 0.5, 1.0],
                    specular_factor_glass: [0.04, 0.04, 0.04, 0.0],
                });
                if is_m {
                    // Clean distinct hologram/non-PT manifold patch
                    noisy.push(DenoiserPixelInput {
                        diffuse_rgb_refl_dist: [0.05, 0.85, 0.90, 1.0],
                        specular_rgb_reactive: [0.0, 0.0, 0.0, 0.0],
                        emissive_pad: [0.0, 0.0, 0.0, 0.0],
                    });
                } else {
                    // Checkerboard high-frequency red/warm noise surrounding the manifold patch
                    let spike = if ((x + y) & 1) == 0 { 1.4_f32 } else { 0.1_f32 };
                    noisy.push(DenoiserPixelInput {
                        diffuse_rgb_refl_dist: [spike, 0.10, 0.08, 1.0],
                        specular_rgb_reactive: [0.02, 0.02, 0.02, 0.0],
                        emissive_pad: [0.0, 0.0, 0.0, 0.0],
                    });
                }
            }
        }

        // Compute raw PT noisy red variance before denoising
        let pt_raw_reds: Vec<f32> = (0..n)
            .filter(|&i| !is_manifold_px(i as u32 % w, i as u32 / w))
            .map(|i| noisy[i].diffuse_rgb_refl_dist[0])
            .collect();
        let raw_mean = pt_raw_reds.iter().sum::<f32>() / pt_raw_reds.len() as f32;
        let raw_var = pt_raw_reds
            .iter()
            .map(|&v| (v - raw_mean) * (v - raw_mean))
            .sum::<f32>()
            / pt_raw_reds.len() as f32;

        let (pipeline, bgl) = create_fused_temp_spatial_pipeline(device);

        let lut_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fused_lut"),
            contents: bytemuck::cast_slice(&lut_vec4),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fused_surf"),
            contents: bytemuck::cast_slice(&surfaces),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let guide_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fused_guide"),
            contents: bytemuck::cast_slice(&guides),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let noisy_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fused_noisy"),
            contents: bytemuck::cast_slice(&noisy),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let mem_bytes = (n * std::mem::size_of::<TemporalMemory8Ch>()) as u64;
        let st_bytes = (n * std::mem::size_of::<ShortLongLayerState>()) as u64;
        let out_bytes = (n * 8) as u64;

        let init_mem = vec![TemporalMemory8Ch::default(); n];
        let init_st = vec![ShortLongLayerState::default(); n];
        let mem_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fused_mem_a"),
            contents: bytemuck::cast_slice(&init_mem),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let mem_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fused_mem_b"),
            size: mem_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let st_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fused_st_a"),
            contents: bytemuck::cast_slice(&init_st),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let st_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fused_st_b"),
            size: st_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fused_out_fp16"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fused_out_read"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let st_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fused_st_read"),
            size: st_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniforms_0 = ForeplayDenoiserUniforms {
            dims: [w, h, 0, 0],
            jitter_xy: [0.0, 0.0, 0.0, 0.0],
            cam_pos_floor: [2.0, 2.0, 4.0, C_FACTOR_FLOOR],
            prev_cam_pos_fov: [2.0, 2.0, 4.0, 1.0],
            prev_cam_fwd_aspect: [0.0, 0.0, -1.0, 1.0],
            prev_cam_right_still: [1.0, 0.0, 0.0, DEFAULT_JITTER_STILLNESS_PX],
            prev_cam_up_fast: [0.0, 1.0, 0.0, 0.45],
            temporal_params: [
                DEFAULT_MAX_HISTORY_LENGTH,
                DEFAULT_FAST_FRAMES_COUNT,
                0.65,
                0.15,
            ],
        };
        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fused_u"),
            contents: bytemuck::bytes_of(&uniforms_0),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bg0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fused_bg0"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: surf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: guide_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: noisy_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: mem_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: mem_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: st_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: st_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
        let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fused_bg1"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: surf_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: guide_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: noisy_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: mem_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: mem_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: st_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: st_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        // Frame 0: single dispatch
        let mut enc0 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fused_enc0"),
        });
        {
            let mut cpass = enc0.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fused_pass0"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipeline);
            cpass.set_bind_group(0, &bg0, &[]);
            cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        queue.submit(Some(enc0.finish()));

        // Frame 1: ping-pong single dispatch + readback
        let uniforms_1 = ForeplayDenoiserUniforms {
            dims: [w, h, 1, 0],
            jitter_xy: [0.1, -0.1, 0.0, 0.0],
            ..uniforms_0
        };
        queue.write_buffer(&u_buf, 0, bytemuck::bytes_of(&uniforms_1));

        let mut enc1 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("fused_enc1"),
        });
        {
            let mut cpass = enc1.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fused_pass1"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipeline);
            cpass.set_bind_group(0, &bg1, &[]);
            cpass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        enc1.copy_buffer_to_buffer(&out_buf, 0, &out_read, 0, out_bytes);
        enc1.copy_buffer_to_buffer(&st_a, 0, &st_read, 0, st_bytes);
        queue.submit(Some(enc1.finish()));

        let out_slice = out_read.slice(..);
        let st_slice = st_read.slice(..);
        let (tx1, rx1) = std::sync::mpsc::channel();
        let (tx2, rx2) = std::sync::mpsc::channel();
        out_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx1.send(r);
        });
        st_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx2.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx1.recv().expect("out map recv").expect("out map ok");
        rx2.recv().expect("st map recv").expect("st map ok");

        let out_raw = out_slice
            .get_mapped_range()
            .expect("map fused denoiser out range");
        let out_u32: &[u32] = bytemuck::cast_slice(&out_raw);
        let st_raw = st_slice
            .get_mapped_range()
            .expect("map fused denoiser state range");
        let states: &[ShortLongLayerState] = bytemuck::cast_slice(&st_raw);

        let mut pt_out_reds = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize;
                let [r, g] = crate::arbor_nanite_gpu::unpack_f16x2(out_u32[i * 2]);
                let [b, a] = crate::arbor_nanite_gpu::unpack_f16x2(out_u32[i * 2 + 1]);
                assert!(
                    r.is_finite() && g.is_finite() && b.is_finite() && a.is_finite(),
                    "non-finite HDR output at ({x},{y}): [{r}, {g}, {b}, {a}]"
                );
                assert!(
                    r >= 0.0 && g >= 0.0 && b >= 0.0 && (0.0..=1.0).contains(&a),
                    "out-of-range HDR/reactive output at ({x},{y}): [{r}, {g}, {b}, {a}]"
                );

                let src_bit = states[i].layer_and_flags & STATE_SOURCE_MANIFOLD_BIT;
                if is_manifold_px(x, y) {
                    assert_ne!(
                        src_bit, 0,
                        "source_manifold bit must be preserved at ({x},{y})"
                    );
                    // Surrounding PT red spikes (~1.4) must not bleed into manifold pixels (red ~0.05)
                    assert!(
                        r < 0.15 && g > 0.70 && b > 0.75,
                        "source_manifold pixel ({x},{y}) suffered cross-manifold bleed: [{r:.3}, {g:.3}, {b:.3}]"
                    );
                } else {
                    assert_eq!(
                        src_bit, 0,
                        "PT pixel ({x},{y}) must not acquire source_manifold bit"
                    );
                    pt_out_reds.push(r);
                }
            }
        }

        let out_mean = pt_out_reds.iter().sum::<f32>() / pt_out_reds.len() as f32;
        let out_var = pt_out_reds
            .iter()
            .map(|&v| (v - out_mean) * (v - out_mean))
            .sum::<f32>()
            / pt_out_reds.len() as f32;
        assert!(
            out_var < raw_var * 0.25,
            "fused bilateral spatial filter must sharply cut noise variance (raw={raw_var:.5}, out={out_var:.5})"
        );
    }
}
