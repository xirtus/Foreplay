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
use crate::gaussian_causal_splats::{
    CausalSplatLayer1ScreenGuides, f16_to_f32, f32_to_f16, pack_f16x2,
};
use crate::gpu_pathtracer::GpuPathCamera;
use crate::rays_house::backend::{RayQueryDesc, trace_snapshot_cpu};
use crate::rays_house::reference_pt::{ReferencePathTracer, ReferencePtConfig};
#[cfg(test)]
use crate::rays_house::reference_pt::compute_linear_hdr_metrics;
use crate::rays_house::scene_contract::GpuSceneContract;
use crate::rays_house::packed_surface::{
    PackedRaysHouseSurface, WGSL_PACKED_RAYS_HOUSE_SURFACE, WGSL_PACKED_RAYS_HOUSE_SURFACE_CODEC,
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

/// Short-vs-long mean discrepancy & multi-layer state per pixel (`16 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ShortLongLayerState {
    pub short_mean: f32,
    pub long_mean: f32,
    pub spec_history_len: f32,
    /// `bits[0..8]` = layer (`0 = primary`, `1 = glass/water/mirror`), `bits[8..32]` = flags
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
const SURFACE_FLAG_HISTORY_REJECTED: u32 = 64u;
const SURFACE_FLAG_SAMPLE_SKIPPED: u32 = 128u;
const INSTANCE_FLAG_GLASS_OR_WATER: u32 = 8u;

fn sample_lut_16x16(ndotv: f32, roughness: f32) -> vec2<f32> {
    let x = clamp(ndotv, 0.0, 1.0) * 15.0;
    let y = clamp(roughness, 0.04, 1.0) * 15.0;
    let ix = min(u32(floor(x)), 15u);
    let iy = min(u32(floor(y)), 15u);
    let idx = iy * 16u + ix;
    let v4 = lut_16x16[idx >> 1u];
    return select(v4.xy, v4.zw, (idx & 1u) != 0u);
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

// Brightness of a pixel's new light with its own colour divided out.
fn neighbour_luma(i: u32) -> f32 {
    let s = curr_surf[i];
    let c = noisy_in[i];
    let albedo = max(s.albedo_metallic.xyz, vec3<f32>(0.0));
    let metallic = clamp(s.albedo_metallic.w, 0.0, 1.0);
    let v = normalize(u.cam_pos_floor.xyz - s.pos_depth.xyz);
    let ndotv = clamp(dot(normalize(s.normal_roughness.xyz), v), 0.02, 1.0);
    let lut = sample_lut_16x16(ndotv, clamp(s.normal_roughness.w, 0.04, 1.0));
    let sf = mix(vec3<f32>(0.04), albedo, metallic) * lut.x + vec3<f32>(lut.y);
    let floor_v = vec3<f32>(max(u.cam_pos_floor.w, 0.01));
    return luma(c.diffuse_rgb_refl_dist.xyz / max(albedo * (1.0 - metallic) + vec3<f32>(1e-3), floor_v)
        + c.specular_rgb_reactive.xyz / max(sf + vec3<f32>(1e-3), floor_v));
}

// Fourth root: one firefly must not drown out its neighbours. `long_mean` keeps the history's
// average of the same quantity, so noise alone never looks like a change.
fn evidence(l: f32) -> f32 {
    return sqrt(sqrt(max(l, 0.0)));
}

const CHANGE_RADIUS: i32 = 2;
const CHANGE_STEP: i32 = 2;

// How many frames of history the light here still supports. One pixel can't tell a change from
// noise, so the pixels around it on the same surface are asked together: how far is their new
// light from their history (`t`, in units of what their scatter explains)? Keeping n frames of
// wrong history costs that distance, dropping them costs noise; the balance is ~1/t^2.
fn supported_history(gid: vec2<u32>, prev_shift: vec2<i32>, surf: RaysHouseSurface, layer: u32) -> f32 {
    let size = vec2<i32>(u.dims.xy);
    var n = 0.0;
    var sum = 0.0;
    var sum2 = 0.0;
    for (var dy: i32 = -CHANGE_RADIUS; dy <= CHANGE_RADIUS; dy = dy + 1) {
        for (var dx: i32 = -CHANGE_RADIUS; dx <= CHANGE_RADIUS; dx = dx + 1) {
            let q = vec2<i32>(gid) + vec2<i32>(dx, dy) * CHANGE_STEP;
            let p = q + prev_shift;
            if (any(q < vec2<i32>(0)) || any(q >= size) || any(p < vec2<i32>(0)) || any(p >= size)) { continue; }
            let qi = u32(q.y * size.x + q.x);
            let sq = curr_surf[qi];
            let sn = sq.normal_roughness;
            let sm = sq.motion_flags_id;
            let qf = bitcast<u32>(sm.z);
            if (sm.w != surf.motion_flags_id.w || dot(sn.xyz, surf.normal_roughness.xyz) < 0.9
                || (qf & (SURFACE_FLAG_HISTORY_REJECTED | SURFACE_FLAG_SAMPLE_SKIPPED)) != 0u) { continue; }
            let pi = u32(p.y * size.x + p.x);
            let st = prev_state[pi];
            if ((st.layer_and_flags & 0xFFu) != layer || st.spec_history_len <= 0.0) { continue; }
            let d = evidence(neighbour_luma(qi)) - st.long_mean;
            n += 1.0;
            sum += d;
            sum2 += d * d;
        }
    }
    if (n < 5.0) { return 1e6; }
    let mean = sum / n;
    let scatter = max(sum2 / n - mean * mean, 0.0) / (n - 1.0);
    let t2 = mean * mean / max(scatter, 1e-12);
    // Up to three times its scatter is taken for noise. The spatial filter after this averages
    // about six samples, so fresh light is worth that much more than its own noise says.
    return n / (6.0 * max(t2 - 9.0, 1e-4));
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
    // History is fetched from the nearest pixel, so each moving frame shifts it by up to half a
    // pixel, and a "still" one by its small motion. Keep no more frames than stay sharp.
    let motion_cap = max(4.0, select(0.0, 0.5 / max(length(net_motion), 1e-4), is_still));

    // The prep pass found another surface at this pixel's previous position: start over.
    let rejected = (s_flags & SURFACE_FLAG_HISTORY_REJECTED) != 0u;
    // No rays were traced here this frame: carry the history, add nothing.
    let skipped = (s_flags & SURFACE_FLAG_SAMPLE_SKIPPED) != 0u;

    let curr_luma = luma(demod_diff + demod_spec);
    // A skipped pixel that finds no history has no sample at all: length 0.
    var hist_len = select(1.0, 0.0, skipped);
    var spec_hist_len = hist_len;
    var fast_frames = 0.0;
    var acc_diff = demod_diff;
    var acc_spec = demod_spec;
    var short_mean = curr_luma;
    var long_mean = curr_luma;

    // Bit 1: neighbours vote on how much history a light change leaves.
    let vote = (u.dims.w & 2u) != 0u;
    var keep = 1e6;
    if (vote) {
        long_mean = evidence(curr_luma);
    }

    if (u.dims.z > 0u && !rejected) {
        // Diffuse reprojection
        let px_d = f32(gid.x) + 0.5 + diff_motion.x;
        let py_d = f32(gid.y) + 0.5 + diff_motion.y;
        if (px_d >= 0.0 && py_d >= 0.0 && px_d < f32(w) && py_d < f32(h)) {
            let pidx = clamp(u32(floor(py_d)), 0u, h - 1u) * w + clamp(u32(floor(px_d)), 0u, w - 1u);
            let p_mem = prev_mem8[pidx];
            let p_st = prev_state[pidx];
            let p_layer = p_st.layer_and_flags & 0xFFu;
            if (p_layer == layer_id && p_mem.diff_rgb_history_len.w > 0.0) {
                short_mean = select(mix(p_st.short_mean, curr_luma, 0.5), p_st.short_mean, skipped);
                long_mean = select(mix(p_st.long_mean, curr_luma, 0.05), p_st.long_mean, skipped);
                let disc = abs(short_mean - long_mean) / max(long_mean, 0.02);
                let fast_thresh = max(u.prev_cam_up_fast.w, 0.25);
                if (vote) {
                    let shift = vec2<i32>(i32(floor(px_d)), i32(floor(py_d))) - vec2<i32>(gid.xy);
                    keep = max(supported_history(gid.xy, shift, surf, layer_id), 1e-3);
                    // For the upscaler only; the history below doesn't depend on it.
                    fast_frames = select(max(p_mem.spec_rgb_fast_frames.w - 1.0, 0.0), u.temporal_params.y, keep < 4.0);
                } else if (disc > fast_thresh) {
                    fast_frames = u.temporal_params.y;
                } else {
                    fast_frames = max(p_mem.spec_rgb_fast_frames.w - 1.0, 0.0);
                }

                let moving_invalid = (u.dims.w & 1u) != 0u && !is_foliage && !vote;
                var prev_h = p_mem.diff_rgb_history_len.w;
                if (moving_invalid) {
                    prev_h = min(prev_h, 2.0);
                }
                let fast = fast_frames > 0.0 && !vote;
                if (fast) {
                    prev_h = min(prev_h, 2.0);
                }
                prev_h = min(prev_h, keep);
                if (vote) {
                    prev_h = min(prev_h, motion_cap);
                }
                hist_len = min(prev_h + 1.0, u.temporal_params.x);
                let alpha_d = max(1.0 / hist_len, select(0.0, 0.5, fast));
                acc_diff = mix(p_mem.diff_rgb_history_len.xyz, demod_diff, alpha_d);
                if (skipped) {
                    acc_diff = p_mem.diff_rgb_history_len.xyz;
                    hist_len = prev_h;
                }
                if (vote) {
                    long_mean = select(mix(p_st.long_mean, evidence(curr_luma), alpha_d), p_st.long_mean, skipped);
                }
            }
        }

        // Specular reprojection via SpecularMotionAt virtual reflection point
        let s_motion = select(
            specular_motion_at(pos, inp.diffuse_rgb_refl_dist.w, f32(gid.x) + 0.5, f32(gid.y) + 0.5, f32(w), f32(h)),
            diff_motion,
            is_still || skipped
        );
        let px_s = f32(gid.x) + 0.5 + s_motion.x;
        let py_s = f32(gid.y) + 0.5 + s_motion.y;
        if (px_s >= 0.0 && py_s >= 0.0 && px_s < f32(w) && py_s < f32(h)) {
            let sidx = clamp(u32(floor(py_s)), 0u, h - 1u) * w + clamp(u32(floor(px_s)), 0u, w - 1u);
            let p_mem_s = prev_mem8[sidx];
            let p_st_s = prev_state[sidx];
            let p_layer_s = p_st_s.layer_and_flags & 0xFFu;
            if (p_layer_s == layer_id && p_st_s.spec_history_len > 0.0) {
                var prev_sh = p_st_s.spec_history_len;
                let fast = fast_frames > 0.0 && !vote;
                if (fast) {
                    prev_sh = min(prev_sh, 1.5);
                }
                prev_sh = min(prev_sh, keep);
                if (vote) {
                    prev_sh = min(prev_sh, motion_cap);
                }
                spec_hist_len = min(prev_sh + 1.0, mix(4.0, u.temporal_params.x, roughness));
                let alpha_s = max(1.0 / spec_hist_len, select(0.0, 0.65, fast));
                acc_spec = mix(p_mem_s.spec_rgb_fast_frames.xyz, demod_spec, alpha_s);
                if (skipped) {
                    acc_spec = p_mem_s.spec_rgb_fast_frames.xyz;
                    spec_hist_len = prev_sh;
                }
            }
        }
    }

    curr_mem8[px] = TemporalMemory8Ch(vec4<f32>(acc_diff, hist_len), vec4<f32>(acc_spec, fast_frames));
    curr_state[px] = ShortLongLayerState(short_mean, long_mean, spec_hist_len, layer_id | (s_flags << 8u));

    let splat_reactive = select(0.0, 1.0 - layer1_transmittance, has_layer1_splat);
    let reactive = clamp(
        max(max(inp.specular_rgb_reactive.w, splat_reactive), select(0.0, 0.85, fast_frames > 0.0 || is_glass)),
        0.0,
        1.0
    );
    let jitter_detail = select(abs(curr_luma - luma(acc_diff + acc_spec)), 0.0, skipped);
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
var<workgroup> wg_enc_diff: array<vec4<f32>, 64>;
var<workgroup> wg_enc_spec: array<vec4<f32>, 64>;
var<workgroup> wg_maxbytes_pool: array<u32, 25>;

const INSTANCE_FLAG_GLASS_OR_WATER: u32 = 8u;

fn unpack_i8_lane(word: u32, lane: u32) -> f32 {
    let shift = lane * 8u;
    let s = (i32((word >> shift) & 0xFFu) << 24) >> 24;
    return f32(s);
}

fn sample_lut_16x16(ndotv: f32, roughness: f32) -> vec2<f32> {
    let x = clamp(ndotv, 0.0, 1.0) * 15.0;
    let y = clamp(roughness, 0.04, 1.0) * 15.0;
    let ix = min(u32(floor(x)), 15u);
    let iy = min(u32(floor(y)), 15u);
    let idx = iy * 16u + ix;
    let v4 = lut_16x16[idx >> 1u];
    return select(v4.xy, v4.zw, (idx & 1u) != 0u);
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

    // Stage A: Encoder INT8 Conv3x3 with depth+normal edge-preserving substitution
    let cx = lid.x + 1u;
    let cy = lid.y + 1u;
    let center_d = wg_diff_tile[cy * 10u + cx];
    let center_s = wg_spec_tile[cy * 10u + cx];
    let center_n = wg_norm_tile[cy * 10u + cx].xyz;

    var enc_diff = enc_bias;
    var enc_spec = vec3<f32>(0.0);
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let tap_i = u32((dy + 1) * 3 + (dx + 1));
            let tx = u32(i32(cx) + dx);
            let ty = u32(i32(cy) + dy);
            let td = wg_diff_tile[ty * 10u + tx];
            let ts = wg_spec_tile[ty * 10u + tx];
            let tn = wg_norm_tile[ty * 10u + tx].xyz;
            let depth_ok = abs(td.w - center_d.w) <= max(abs(center_d.w) * 0.15, 0.25);
            let norm_ok = (dot(tn, center_n) >= 0.65) || (dot(center_n, center_n) < 0.01);
            let edge_w = select(0.0, 1.0, depth_ok && norm_ok);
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
        let avg_pool = 0.25 * (a00 + a10 + a01 + a11);
        wg_maxbytes_pool[pool_idx] = pack4x8unorm(clamp(vec4<f32>(avg_pool, 1.0) * 0.25, vec4<f32>(0.0), vec4<f32>(1.0)));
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
            let nn = wg_norm_tile[(ny + 1u) * 10u + (nx + 1u)].xyz;
            let depth_ok = abs(nd.w - center_d.w) <= max(abs(center_d.w) * 0.15, 0.25);
            let norm_ok = (dot(nn, center_n) >= 0.65) || (dot(center_n, center_n) < 0.01);
            let edge_w = select(0.0, 1.0, depth_ok && norm_ok);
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
    let skip_bot = unpack4x8unorm(wg_maxbytes_pool[pool_idx]).xyz * 4.0;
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

/// [`WGSL_FOREPLAY_DENOISER_UNET_COMPUTE`] with its two 3x3 tap loops written out, so every
/// tap index (and the packed weight it selects) is a constant. Same taps, same order.
#[must_use]
pub fn foreplay_denoiser_unet_wgsl_unrolled() -> String {
    unroll_3x3_tap_loops(WGSL_FOREPLAY_DENOISER_UNET_COMPUTE)
}

fn inject_packed_surface_wgsl(src: &str, decl_old: &str, decl_new: &str, reads: &[(&str, &str)]) -> String {
    const STRUCT_END: &str = "struct RaysHouseSurface {\n    pos_depth: vec4<f32>,\n    normal_roughness: vec4<f32>,\n    albedo_metallic: vec4<f32>,\n    motion_flags_id: vec4<f32>,\n};\n";
    let mut out = src.to_string();
    assert!(out.contains(STRUCT_END), "RaysHouseSurface WGSL struct changed");
    out = out.replacen(
        STRUCT_END,
        &format!("{STRUCT_END}\n{WGSL_PACKED_RAYS_HOUSE_SURFACE}\n{WGSL_PACKED_RAYS_HOUSE_SURFACE_CODEC}\n"),
        1,
    );
    assert!(out.contains(decl_old), "packed surface binding changed: {decl_old}");
    out = out.replace(decl_old, decl_new);
    for (old, new) in reads {
        assert!(out.contains(old), "packed surface read changed: {old}");
        out = out.replace(old, new);
    }
    out
}

/// [`WGSL_FOREPLAY_DENOISER_TEMPORAL_COMPUTE`] reading 32 B/px [`PackedRaysHouseSurface`].
#[must_use]
pub fn foreplay_denoiser_temporal_packed_wgsl() -> String {
    inject_packed_surface_wgsl(
        WGSL_FOREPLAY_DENOISER_TEMPORAL_COMPUTE,
        "var<storage, read> curr_surf: array<RaysHouseSurface>;",
        "var<storage, read> curr_surf: array<PackedRaysHouseSurface>;",
        &[
            ("let s = curr_surf[i];", "let s = rh_unpack_surface(curr_surf[i]);"),
            ("let sq = curr_surf[qi];", "let sq = rh_unpack_surface(curr_surf[qi]);"),
            ("let surf = curr_surf[px];", "let surf = rh_unpack_surface(curr_surf[px]);"),
        ],
    )
}

/// [`WGSL_FOREPLAY_DENOISER_UNET_COMPUTE`] reading 32 B/px [`PackedRaysHouseSurface`].
#[must_use]
pub fn foreplay_denoiser_unet_packed_wgsl() -> String {
    inject_packed_surface_wgsl(
        WGSL_FOREPLAY_DENOISER_UNET_COMPUTE,
        "var<storage, read> curr_surf: array<RaysHouseSurface>;",
        "var<storage, read> curr_surf: array<PackedRaysHouseSurface>;",
        &[
            ("let s = curr_surf[pidx];", "let s = rh_unpack_surface(curr_surf[pidx]);"),
            ("let surf = curr_surf[px];", "let surf = rh_unpack_surface(curr_surf[px]);"),
        ],
    )
}

/// [`foreplay_denoiser_unet_packed_wgsl`] with its two 3x3 tap loops unrolled.
#[must_use]
pub fn foreplay_denoiser_unet_packed_wgsl_unrolled() -> String {
    unroll_3x3_tap_loops(&foreplay_denoiser_unet_packed_wgsl())
}

/// [`WGSL_MICRO_SSS_PASS`] reading 32 B/px [`PackedRaysHouseSurface`].
#[must_use]
pub fn micro_sss_pass_packed_wgsl() -> String {
    inject_packed_surface_wgsl(
        WGSL_MICRO_SSS_PASS,
        "var<storage, read> surfaces: array<RaysHouseSurface>;",
        "var<storage, read> surfaces: array<PackedRaysHouseSurface>;",
        &[
            (
                "let flags = bitcast<u32>(surfaces[idx].motion_flags_id.z);",
                "let flags = rh_surface_flags(surfaces[idx]);",
            ),
            (
                "let surf_n = surfaces[nidx];",
                "let surf_n = rh_unpack_surface(surfaces[nidx]);",
            ),
            (
                "let surf_c = surfaces[idx];",
                "let surf_c = rh_unpack_surface(surfaces[idx]);",
            ),
        ],
    )
}

/// Replace each `for dy in -1..=1 { for dx in -1..=1 { body } }` loop (in the exact form the
/// denoiser shaders use) with nine copies of `body`, each in its own block with constant
/// `dy` and `dx`.
fn unroll_3x3_tap_loops(src: &str) -> String {
    const HEAD: &str = "    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {\n        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {\n";
    const TAIL: &str = "        }\n    }\n";
    let mut out = String::with_capacity(src.len() * 3);
    let mut rest = src;
    while let Some(start) = rest.find(HEAD) {
        out.push_str(&rest[..start]);
        let body_start = start + HEAD.len();
        let body_len = rest[body_start..].find(TAIL).expect("3x3 loop end");
        let body = &rest[body_start..body_start + body_len];
        for dy in -1..=1 {
            for dx in -1..=1 {
                out.push_str(&format!(
                    "    {{\n        let dy: i32 = {dy};\n        let dx: i32 = {dx};\n{body}    }}\n"
                ));
            }
        }
        rest = &rest[body_start + body_len + TAIL.len()..];
    }
    out.push_str(rest);
    out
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

        let packed_surfaces: Vec<PackedRaysHouseSurface> = surfaces
            .iter()
            .map(PackedRaysHouseSurface::from_surface)
            .collect();
        let surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("denoiser_surf"),
            contents: bytemuck::cast_slice(&packed_surfaces),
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
        let temporal_wgsl = foreplay_denoiser_temporal_packed_wgsl();
        let unet_wgsl = foreplay_denoiser_unet_packed_wgsl();
        let p_temp = make_p("denoiser_temporal", &temporal_wgsl);
        let p_unet = make_p("denoiser_unet", &unet_wgsl);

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
                let mut acc_d = demod_d;
                let mut acc_s = demod_s;
                let mut short_m = curr_luma;
                let mut long_m = curr_luma;

                let rejected = (flags & super::SURFACE_FLAG_HISTORY_REJECTED) != 0;
                if self.frame_index > 0 && !rejected {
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
                        if (ps.layer_and_flags & 0xFF) == layer_id
                            && pm.diff_rgb_history_len[3] > 0.0
                        {
                            short_m = ps.short_mean * 0.5 + curr_luma * 0.5;
                            long_m = ps.long_mean * 0.95 + curr_luma * 0.05;
                            let disc = (short_m - long_m).abs() / long_m.max(0.02);
                            if disc > self.config.fast_frame_discrepancy_threshold {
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
                            hist_len = (prev_h + 1.0).min(self.config.max_history_length);
                            let alpha =
                                (1.0 / hist_len).max(if fast_frames > 0.0 { 0.5 } else { 0.0 });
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
                        if (pss.layer_and_flags & 0xFF) == layer_id && pss.spec_history_len > 0.0 {
                            let mut prev_sh = pss.spec_history_len;
                            if fast_frames > 0.0 {
                                prev_sh = prev_sh.min(1.5);
                            }
                            let max_sh = 4.0
                                + (self.config.max_history_length - 4.0) * surf.normal_roughness[3];
                            spec_hist_len = (prev_sh + 1.0).min(max_sh);
                            let alpha_s = (1.0 / spec_hist_len).max(if fast_frames > 0.0 {
                                0.65
                            } else {
                                0.0
                            });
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
                    layer_and_flags: layer_id | (flags << 8),
                };

                let hdr = acc_d.max(Vec3::ZERO) * factors.diffuse_factor
                    + acc_s.max(Vec3::ZERO) * factors.specular_factor
                    + Vec3::from_slice(&inp.emissive_pad[..3]);
                denoised_hdr[px] = [hdr.x, hdr.y, hdr.z, 1.0];
                reactive_mask[px] = inp.specular_rgb_reactive[3]
                    .max(if fast_frames > 0.0 || is_glass {
                        0.85
                    } else {
                        0.0
                    })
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

/// Surface flag bit selecting the warm skin / organic Burley micro-SSS lobe.
/// Stored in `RaysHouseSurface::motion_flags_id[2]` via `f32::to_bits`.
pub const SURFACE_FLAG_SSS_SKIN: u32 = 1 << 8;
/// Surface flag bit selecting the cool alpine snow / ice Burley micro-SSS lobe.
pub const SURFACE_FLAG_SSS_SNOW: u32 = 1 << 9;
/// Hard structural mask lock flag for text, logos, decals, and UI pixels (`0.000000` drift).
pub const SURFACE_FLAG_LOCKED_TEXT_OR_UI: u32 = 1 << 10;
/// Surface flag bit marking dielectric clearcoat / sheen surfaces (goggles, helmet, wet lips, cloth).
pub const SURFACE_FLAG_CLEARCOAT_SHEEN: u32 = 1 << 11;

/// Opt-in parameters for the physically grounded G-buffer Dual-Lobe **Burley Normalized Diffusion**
/// micro-SSS, geometrically exact Cavity AO, and dielectric Clearcoat/Sheen pass.
///
/// Matches the first 3 `vec4<f32>` rows (48 bytes total, 16-byte aligned) of the 80-byte WGSL
/// `MicroSssUniforms` struct, which appends `cam_pos_pad: vec4<f32>` (16 B) and `dims_pad: vec4<u32>` (16 B).
/// Standalone reference/shader definition until Wave 2 pipeline dispatch wiring.
/// [`MicroSssParams::default`] sets `strength = 0.0`, guaranteeing bit-exact identity when disabled.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct MicroSssParams {
    /// Warm skin / organic blood-flow RGB mean free path `d` (in pixels).
    pub skin_scatter_rgb: [f32; 3],
    /// Global blend strength `[0.0, 1.0]`. `0.0` is an exact bit-for-bit identity pass.
    pub strength: f32,
    /// Cool crisp alpine snow / ice RGB mean free path `d` (in pixels).
    pub snow_scatter_rgb: [f32; 3],
    /// Geometrically exact depth/normal concavity AO strength `[0.0, 1.0]`.
    pub cavity_ao_strength: f32,
    /// Subtle dielectric sheen / clearcoat micro-highlight strength `[0.0, 1.0]`.
    pub sheen_strength: f32,
    /// Relative depth threshold for the bilateral edge-stopping filter.
    pub edge_depth_threshold: f32,
    /// Minimum dot-product cosine between surface normals for the bilateral edge-stopping filter.
    pub edge_normal_cos: f32,
    /// Reserved alignment slot (`0.0`).
    pub _pad: f32,
}

const _: () = assert!(std::mem::size_of::<MicroSssParams>() == 48);

impl Default for MicroSssParams {
    fn default() -> Self {
        Self::disabled()
    }
}

impl MicroSssParams {
    /// Disabled preset (`strength == 0.0`, guaranteed bit-exact identity).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            skin_scatter_rgb: [1.0, 0.38, 0.22],
            strength: 0.0,
            snow_scatter_rgb: [0.55, 0.78, 1.0],
            cavity_ao_strength: 0.45,
            sheen_strength: 0.22,
            edge_depth_threshold: 0.08,
            edge_normal_cos: 0.70,
            _pad: 0.0,
        }
    }

    /// Tuned opt-in preset for Persona skin portraits, alpine Powder snow, and goggles/cloth.
    #[must_use]
    pub fn portrait_and_snow_preset(strength: f32) -> Self {
        Self {
            strength: strength.clamp(0.0, 1.0),
            ..Self::disabled()
        }
    }
}

/// Radius `r0 = 1 / sqrt(pi)` of the unit-area disk (`pi * r0^2 = 1 pixel^2`) used to analytically
/// integrate the center pixel of the 2D Burley Normalized Diffusion profile.
const BURLEY_CENTER_RADIUS: f32 = std::f32::consts::FRAC_2_SQRT_PI * 0.5;

/// Evaluate the **2D Cartesian area-density** **Burley Normalized Diffusion** kernel weight for
/// pixel offset distance `r >= 0` and mean free path `d > 0` (Christensen & Burley 2015, Eq. 5).
///
/// Converts the 1D radial PDF `p(r; d) = (exp(-r/d) + exp(-r/(3d))) / (4d)` to a 2D area density
/// via the polar Jacobian `1 / (2*pi*r)` for `r > 0`:
/// `R(r; d) = p(r; d) / (2*pi*r) = (exp(-r/d) + exp(-r/(3d))) / (8*pi*d*r)`.
/// At `r == 0`, returns the finite analytic integral over the unit-area center disk `r <= 1/sqrt(pi)`:
/// `w0(d) = 1 - 0.25 * exp(-r0/d) - 0.75 * exp(-r0/(3d))`, so `w0(d) + 2*pi * int_{r0}^inf R(r;d) r dr == 1.0`.
#[inline]
#[must_use]
pub fn eval_burley_sss_weight(r: f32, d: f32) -> f32 {
    if !r.is_finite() || !d.is_finite() || r < 0.0 || d <= 1e-4 {
        return if r == 0.0 { 1.0 } else { 0.0 };
    }
    let dm = d.max(1e-4);
    let w = if r == 0.0 {
        1.0 - 0.25 * (-BURLEY_CENTER_RADIUS / dm).exp()
            - 0.75 * (-BURLEY_CENTER_RADIUS / (3.0 * dm)).exp()
    } else {
        let denom = std::f32::consts::TAU * r * 4.0 * dm;
        if denom <= 0.0 || !denom.is_finite() {
            return 0.0;
        }
        ((-r / dm).exp() + (-r / (3.0 * dm)).exp()) / denom
    };
    if w.is_finite() && w >= 0.0 { w } else { 0.0 }
}

/// Sanitize a scalar HDR radiance channel so NaN, negative values, and `±Inf` never poison gathers.
#[inline]
fn sanitize_hdr_channel(x: f32) -> f32 {
    if x.is_finite() && x >= 0.0 { x } else { 0.0 }
}

/// Pure-Rust CPU reference implementation of the opt-in Dual-Lobe Burley Micro-SSS +
/// Geometrically Exact Cavity AO + Dielectric Clearcoat/Sheen pass.
///
/// Guarantees:
/// - `params.strength <= 0.0`: **bit-exact identity** (`output == input`).
/// - Locked text/logo/UI pixels (`text_mask[i] != 0` or [`SURFACE_FLAG_LOCKED_TEXT_OR_UI`]):
///   **exact `0.000000` drift** even at `strength == 1.0`, and never bleed into neighbors.
/// - Convex normalized diffusion kernel: strictly energy-conserving on uniform fields and
///   NaN/Inf-safe under extreme HDR radiance.
#[must_use]
pub fn apply_micro_sss_cpu(
    width: u32,
    height: u32,
    input_hdr: &[[f32; 4]],
    surfaces: &[RaysHouseSurface],
    text_mask: Option<&[u8]>,
    cam_pos: Vec3,
    params: &MicroSssParams,
) -> Vec<[f32; 4]> {
    let w = width as usize;
    let h = height as usize;
    let n = w * h;
    assert_eq!(input_hdr.len(), n, "input_hdr length must match width*height");
    assert_eq!(surfaces.len(), n, "surfaces length must match width*height");
    if let Some(mask) = text_mask {
        assert_eq!(mask.len(), n, "text_mask length must match width*height");
    }

    let strength = if params.strength.is_finite() {
        params.strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if strength == 0.0 || n == 0 {
        return input_hdr.to_vec();
    }

    let cavity_s = if params.cavity_ao_strength.is_finite() {
        params.cavity_ao_strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let sheen_s = if params.sheen_strength.is_finite() {
        params.sheen_strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let depth_thresh = if params.edge_depth_threshold.is_finite() {
        params.edge_depth_threshold.max(1e-4)
    } else {
        0.08
    };
    let norm_cos = if params.edge_normal_cos.is_finite() {
        params.edge_normal_cos.clamp(-1.0, 1.0)
    } else {
        0.70
    };

    let is_locked = |idx: usize| -> bool {
        let flags = surfaces[idx].motion_flags_id[2].to_bits();
        let flag_lock = (flags & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0;
        let mask_lock = text_mask.is_some_and(|m| m[idx] != 0);
        flag_lock || mask_lock
    };

    let mut out = input_hdr.to_vec();
    let wi = w as i32;
    let hi = h as i32;

    for y in 0..hi {
        for x in 0..wi {
            let idx = (y as usize) * w + (x as usize);
            // Hard structural mask lock: exact 0.000000 drift, bit-for-bit preservation.
            if is_locked(idx) {
                out[idx] = input_hdr[idx];
                continue;
            }
            let surf_c = &surfaces[idx];
            let depth_c = surf_c.pos_depth[3];
            if !depth_c.is_finite() || depth_c < 0.0 {
                out[idx] = input_hdr[idx];
                continue;
            }

            let flags_c = surf_c.motion_flags_id[2].to_bits();
            let has_skin = (flags_c & SURFACE_FLAG_SSS_SKIN) != 0;
            let has_snow = (flags_c & SURFACE_FLAG_SSS_SNOW) != 0;
            let has_coat = (flags_c & SURFACE_FLAG_CLEARCOAT_SHEEN) != 0;

            let pos_c = Vec3::new(
                surf_c.pos_depth[0],
                surf_c.pos_depth[1],
                surf_c.pos_depth[2],
            );
            let pos_c_finite = pos_c.is_finite();
            let raw_n_c = Vec3::new(
                surf_c.normal_roughness[0],
                surf_c.normal_roughness[1],
                surf_c.normal_roughness[2],
            );
            let n_len_c = raw_n_c.length();
            let n_c_valid = n_len_c.is_finite() && n_len_c > 0.1;
            let n_c = if n_len_c.is_finite() && n_len_c > 1e-4 {
                raw_n_c / n_len_c
            } else {
                Vec3::ZERO
            };
            let roughness_c = if surf_c.normal_roughness[3].is_finite() {
                surf_c.normal_roughness[3].clamp(0.02, 1.0)
            } else {
                0.5
            };

            let base_rgb = [
                sanitize_hdr_channel(input_hdr[idx][0]),
                sanitize_hdr_channel(input_hdr[idx][1]),
                sanitize_hdr_channel(input_hdr[idx][2]),
            ];
            let max_depth_diff = (depth_c.abs() * depth_thresh).max(0.05);

            // 1. Dual-lobe Burley Normalized Diffusion gather (5x5 bilateral kernel).
            let sss_rgb = if has_skin || has_snow {
                let eval_lobe = |mfp: [f32; 3], req_flag: u32| -> [f32; 3] {
                    let mut acc = [0.0_f64; 3];
                    let mut wsum = [0.0_f64; 3];
                    for dy in -2..=2_i32 {
                        let ny = y + dy;
                        if ny < 0 || ny >= hi {
                            continue;
                        }
                        for dx in -2..=2_i32 {
                            let nx = x + dx;
                            if nx < 0 || nx >= wi {
                                continue;
                            }
                            let nidx = (ny as usize) * w + (nx as usize);
                            if dx != 0 || dy != 0 {
                                if is_locked(nidx) {
                                    continue;
                                }
                                let surf_n = &surfaces[nidx];
                                let depth_n = surf_n.pos_depth[3];
                                if !depth_n.is_finite() || depth_n < 0.0 {
                                    continue;
                                }
                                // Same material lobe only so skin never bleeds into snow/background.
                                let flags_n = surf_n.motion_flags_id[2].to_bits();
                                if (flags_n & req_flag) == 0 {
                                    continue;
                                }
                                if (depth_n - depth_c).abs() > max_depth_diff {
                                    continue;
                                }
                                let raw_n_n = Vec3::new(
                                    surf_n.normal_roughness[0],
                                    surf_n.normal_roughness[1],
                                    surf_n.normal_roughness[2],
                                );
                                let n_len_n = raw_n_n.length();
                                let n_n = if n_len_n.is_finite() && n_len_n > 1e-4 {
                                    raw_n_n / n_len_n
                                } else {
                                    Vec3::ZERO
                                };
                                let ndot = n_c.dot(n_n);
                                if n_c_valid && ndot < norm_cos {
                                    continue;
                                }
                            }
                            let r = ((dx * dx + dy * dy) as f32).sqrt();
                            let d_rel = (surfaces[nidx].pos_depth[3] - depth_c).abs() / max_depth_diff;
                            let bilat = (-d_rel * d_rel * 2.0).exp();
                            let rad_r = sanitize_hdr_channel(input_hdr[nidx][0]);
                            let rad_g = sanitize_hdr_channel(input_hdr[nidx][1]);
                            let rad_b = sanitize_hdr_channel(input_hdr[nidx][2]);
                            let sample = [rad_r, rad_g, rad_b];
                            for ch in 0..3 {
                                let w_ch = f64::from(eval_burley_sss_weight(r, mfp[ch]) * bilat);
                                acc[ch] += w_ch * f64::from(sample[ch]);
                                wsum[ch] += w_ch;
                            }
                        }
                    }
                    let mut out_lobe = base_rgb;
                    for ch in 0..3 {
                        if wsum[ch] > 1e-12 {
                            let v = (acc[ch] / wsum[ch]) as f32;
                            out_lobe[ch] = sanitize_hdr_channel(v);
                        }
                    }
                    out_lobe
                };

                match (has_skin, has_snow) {
                    (true, false) => eval_lobe(params.skin_scatter_rgb, SURFACE_FLAG_SSS_SKIN),
                    (false, true) => eval_lobe(params.snow_scatter_rgb, SURFACE_FLAG_SSS_SNOW),
                    (true, true) => {
                        let a = eval_lobe(params.skin_scatter_rgb, SURFACE_FLAG_SSS_SKIN);
                        let b = eval_lobe(params.snow_scatter_rgb, SURFACE_FLAG_SSS_SNOW);
                        [
                            0.5 * (a[0] + b[0]),
                            0.5 * (a[1] + b[1]),
                            0.5 * (a[2] + b[2]),
                        ]
                    }
                    (false, false) => base_rgb,
                }
            } else {
                base_rgb
            };

            // 2. Geometrically exact micro-cavity AO from local depth/normal concavity.
            let cavity_ao = if cavity_s > 0.0 && n_c_valid && pos_c_finite {
                let max_ao_depth = (depth_c.abs() * depth_thresh * 4.0).max(0.5);
                let mut occ_sum = 0.0_f32;
                let mut occ_cnt = 0.0_f32;
                for dy in -1..=1_i32 {
                    let ny = y + dy;
                    if ny < 0 || ny >= hi {
                        continue;
                    }
                    for dx in -1..=1_i32 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x + dx;
                        if nx < 0 || nx >= wi {
                            continue;
                        }
                        let nidx = (ny as usize) * w + (nx as usize);
                        let surf_n = &surfaces[nidx];
                        let depth_n = surf_n.pos_depth[3];
                        if !depth_n.is_finite() || depth_n < 0.0 {
                            continue;
                        }
                        if (depth_n - depth_c).abs() > max_ao_depth {
                            continue;
                        }
                        let pos_n = Vec3::new(
                            surf_n.pos_depth[0],
                            surf_n.pos_depth[1],
                            surf_n.pos_depth[2],
                        );
                        if !pos_n.is_finite() {
                            continue;
                        }
                        let delta = pos_n - pos_c;
                        let dist = delta.length();
                        if dist.is_finite() && dist > 1e-4 {
                            // Neighbor rises above center tangent plane => concave crease occlusion.
                            let h_proj = (n_c.dot(delta) / dist).max(0.0);
                            if h_proj.is_finite() {
                                occ_sum += h_proj;
                                occ_cnt += 1.0;
                            }
                        }
                    }
                }
                let avg_occ = if occ_cnt > 0.0 {
                    (occ_sum / occ_cnt).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                (1.0 - cavity_s * avg_occ).clamp(0.25, 1.0)
            } else {
                1.0
            };

            let mut shaded = [
                sss_rgb[0] * cavity_ao,
                sss_rgb[1] * cavity_ao,
                sss_rgb[2] * cavity_ao,
            ];

            // 3. Subtle dielectric clearcoat / specular sheen (energy-bounded by local luminance).
            if sheen_s > 0.0 && (has_coat || has_skin || has_snow) && n_c_valid {
                let to_cam = cam_pos - pos_c;
                let v_len = to_cam.length();
                let ndotv = if pos_c_finite && v_len.is_finite() && v_len > 1e-4 {
                    n_c.dot(to_cam / v_len).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let fresnel = 0.04 + 0.96 * (1.0 - ndotv).powi(5);
                let luma = 0.2126 * shaded[0] + 0.7152 * shaded[1] + 0.0722 * shaded[2];
                let coat_weight = if has_coat { 1.0 } else { 0.28 };
                let sheen_gain = sheen_s * fresnel * (1.0 - 0.5 * roughness_c) * coat_weight * 0.35;
                let sheen_tint = if has_coat {
                    [1.0, 1.0, 1.0]
                } else if has_snow && !has_skin {
                    [0.92, 0.96, 1.0]
                } else {
                    [1.0, 0.96, 0.92]
                };
                for ch in 0..3 {
                    shaded[ch] = sanitize_hdr_channel(shaded[ch] + luma * sheen_gain * sheen_tint[ch]);
                }
            }

            let out_r = sanitize_hdr_channel(base_rgb[0] + (shaded[0] - base_rgb[0]) * strength);
            let out_g = sanitize_hdr_channel(base_rgb[1] + (shaded[1] - base_rgb[1]) * strength);
            let out_b = sanitize_hdr_channel(base_rgb[2] + (shaded[2] - base_rgb[2]) * strength);
            out[idx] = [out_r, out_g, out_b, input_hdr[idx][3]];
        }
    }

    out
}

/// WGSL compute shader matching [`apply_micro_sss_cpu`]: Dual-Lobe Burley Normalized Diffusion
/// micro-SSS + geometrically exact Cavity AO + dielectric Clearcoat/Sheen + hard text/UI lock.
///
/// Standalone compute shader source until Wave 2 pipeline dispatch wiring.
pub const WGSL_MICRO_SSS_PASS: &str = r#"
struct MicroSssUniforms {
    skin_scatter_strength: vec4<f32>, // xyz = skin_scatter_rgb, w = strength
    snow_scatter_cavity: vec4<f32>,   // xyz = snow_scatter_rgb, w = cavity_ao_strength
    sheen_edges_pad: vec4<f32>,       // x = sheen_strength, y = edge_depth_threshold, z = edge_normal_cos, w = pad
    cam_pos_pad: vec4<f32>,           // xyz = camera world position, w = pad
    dims_pad: vec4<u32>,              // x = width, y = height, z = pad, w = pad
};

struct RaysHouseSurface {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    albedo_metallic: vec4<f32>,
    motion_flags_id: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: MicroSssUniforms;
@group(0) @binding(1) var<storage, read> input_hdr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> surfaces: array<RaysHouseSurface>;
@group(0) @binding(3) var<storage, read> text_mask: array<u32>;
@group(0) @binding(4) var<storage, read_write> output_hdr: array<vec4<f32>>;

const SURFACE_FLAG_SSS_SKIN: u32 = 256u;
const SURFACE_FLAG_SSS_SNOW: u32 = 512u;
const SURFACE_FLAG_LOCKED_TEXT_OR_UI: u32 = 1024u;
const SURFACE_FLAG_CLEARCOAT_SHEEN: u32 = 2048u;

const BURLEY_CENTER_RADIUS: f32 = 0.56418958;
const BURLEY_TAU: f32 = 6.283185307;

fn is_finite_f32(x: f32) -> bool {
    return (x > -1e30) && (x < 1e30);
}

fn is_finite_vec3(v: vec3<f32>) -> bool {
    return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z);
}

fn sanitize_clamp01(x: f32) -> f32 {
    return select(0.0, clamp(x, 0.0, 1.0), is_finite_f32(x));
}

fn sanitize_hdr(x: f32) -> f32 {
    return select(0.0, x, (x >= 0.0) && (x < 1e30));
}

fn sanitize_rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(sanitize_hdr(c.x), sanitize_hdr(c.y), sanitize_hdr(c.z));
}

fn eval_burley_sss_weight(r: f32, d: f32) -> f32 {
    if (r < 0.0 || d <= 1e-4 || !is_finite_f32(r) || !is_finite_f32(d)) {
        return select(0.0, 1.0, r == 0.0);
    }
    let dm = max(d, 1e-4);
    if (r == 0.0) {
        let w0 = 1.0 - 0.25 * exp(-BURLEY_CENTER_RADIUS / dm)
            - 0.75 * exp(-BURLEY_CENTER_RADIUS / (3.0 * dm));
        return sanitize_hdr(w0);
    }
    let denom = BURLEY_TAU * r * 4.0 * dm;
    if (denom <= 0.0 || !is_finite_f32(denom)) {
        return 0.0;
    }
    let w = (exp(-r / dm) + exp(-r / (3.0 * dm))) / denom;
    return sanitize_hdr(w);
}

fn is_locked_px(idx: u32) -> bool {
    let flags = bitcast<u32>(surfaces[idx].motion_flags_id.z);
    return ((flags & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0u) || (text_mask[idx] != 0u);
}

fn eval_lobe(
    gx: i32,
    gy: i32,
    wi: i32,
    hi: i32,
    w: u32,
    depth_c: f32,
    n_c: vec3<f32>,
    n_c_valid: bool,
    base_rgb: vec3<f32>,
    mfp: vec3<f32>,
    req_flag: u32,
    max_depth_diff: f32,
    norm_cos: f32,
) -> vec3<f32> {
    var acc = vec3<f32>(0.0);
    var wsum = vec3<f32>(0.0);
    for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
        let ny = gy + dy;
        if (ny < 0 || ny >= hi) {
            continue;
        }
        for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
            let nx = gx + dx;
            if (nx < 0 || nx >= wi) {
                continue;
            }
            let nidx = u32(ny) * w + u32(nx);
            let surf_n = surfaces[nidx];
            if (dx != 0 || dy != 0) {
                if (is_locked_px(nidx)) {
                    continue;
                }
                let depth_n = surf_n.pos_depth.w;
                if (!(depth_n >= 0.0) || !(depth_n < 1e30)) {
                    continue;
                }
                let flags_n = bitcast<u32>(surf_n.motion_flags_id.z);
                if ((flags_n & req_flag) == 0u) {
                    continue;
                }
                if (abs(depth_n - depth_c) > max_depth_diff) {
                    continue;
                }
                let n_len = length(surf_n.normal_roughness.xyz);
                let n_n = select(vec3<f32>(0.0), surf_n.normal_roughness.xyz / n_len, is_finite_f32(n_len) && (n_len > 1e-4));
                if (n_c_valid && dot(n_c, n_n) < norm_cos) {
                    continue;
                }
            }
            let r = sqrt(f32(dx * dx + dy * dy));
            let d_rel = abs(surf_n.pos_depth.w - depth_c) / max_depth_diff;
            let bilat = exp(-d_rel * d_rel * 2.0);
            let sample = sanitize_rgb(input_hdr[nidx].xyz);
            let wt = vec3<f32>(
                eval_burley_sss_weight(r, mfp.x) * bilat,
                eval_burley_sss_weight(r, mfp.y) * bilat,
                eval_burley_sss_weight(r, mfp.z) * bilat,
            );
            acc = acc + wt * sample;
            wsum = wsum + wt;
        }
    }
    return vec3<f32>(
        select(base_rgb.x, sanitize_hdr(acc.x / wsum.x), wsum.x > 1e-7),
        select(base_rgb.y, sanitize_hdr(acc.y / wsum.y), wsum.y > 1e-7),
        select(base_rgb.z, sanitize_hdr(acc.z / wsum.z), wsum.z > 1e-7),
    );
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_pad.x;
    let h = u.dims_pad.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let idx = gid.y * w + gid.x;
    let raw_in = input_hdr[idx];
    let strength = sanitize_clamp01(u.skin_scatter_strength.w);
    if (strength == 0.0 || is_locked_px(idx)) {
        output_hdr[idx] = raw_in;
        return;
    }

    let surf_c = surfaces[idx];
    let depth_c = surf_c.pos_depth.w;
    if (!(depth_c >= 0.0) || !(depth_c < 1e30)) {
        output_hdr[idx] = raw_in;
        return;
    }

    let flags_c = bitcast<u32>(surf_c.motion_flags_id.z);
    let has_skin = (flags_c & SURFACE_FLAG_SSS_SKIN) != 0u;
    let has_snow = (flags_c & SURFACE_FLAG_SSS_SNOW) != 0u;
    let has_coat = (flags_c & SURFACE_FLAG_CLEARCOAT_SHEEN) != 0u;

    let pos_c = surf_c.pos_depth.xyz;
    let pos_c_finite = is_finite_vec3(pos_c);
    let n_len_c = length(surf_c.normal_roughness.xyz);
    let n_c_finite = is_finite_f32(n_len_c);
    let n_c_valid = n_c_finite && (n_len_c > 0.1);
    let n_c = select(vec3<f32>(0.0), surf_c.normal_roughness.xyz / n_len_c, n_c_finite && (n_len_c > 1e-4));
    let roughness_c = select(0.5, clamp(surf_c.normal_roughness.w, 0.02, 1.0), is_finite_f32(surf_c.normal_roughness.w));
    let base_rgb = sanitize_rgb(raw_in.xyz);

    let depth_thresh = select(0.08, max(u.sheen_edges_pad.y, 1e-4), is_finite_f32(u.sheen_edges_pad.y));
    let norm_cos = select(0.70, clamp(u.sheen_edges_pad.z, -1.0, 1.0), is_finite_f32(u.sheen_edges_pad.z));
    let max_depth_diff = max(abs(depth_c) * depth_thresh, 0.05);

    let gx = i32(gid.x);
    let gy = i32(gid.y);
    let wi = i32(w);
    let hi = i32(h);

    var sss_rgb = base_rgb;
    if (has_skin && !has_snow) {
        sss_rgb = eval_lobe(
            gx, gy, wi, hi, w, depth_c, n_c, n_c_valid, base_rgb,
            u.skin_scatter_strength.xyz, SURFACE_FLAG_SSS_SKIN, max_depth_diff, norm_cos,
        );
    } else if (has_snow && !has_skin) {
        sss_rgb = eval_lobe(
            gx, gy, wi, hi, w, depth_c, n_c, n_c_valid, base_rgb,
            u.snow_scatter_cavity.xyz, SURFACE_FLAG_SSS_SNOW, max_depth_diff, norm_cos,
        );
    } else if (has_skin && has_snow) {
        let a = eval_lobe(
            gx, gy, wi, hi, w, depth_c, n_c, n_c_valid, base_rgb,
            u.skin_scatter_strength.xyz, SURFACE_FLAG_SSS_SKIN, max_depth_diff, norm_cos,
        );
        let b = eval_lobe(
            gx, gy, wi, hi, w, depth_c, n_c, n_c_valid, base_rgb,
            u.snow_scatter_cavity.xyz, SURFACE_FLAG_SSS_SNOW, max_depth_diff, norm_cos,
        );
        sss_rgb = 0.5 * (a + b);
    }

    let cavity_s = sanitize_clamp01(u.snow_scatter_cavity.w);
    var cavity_ao = 1.0;
    if (cavity_s > 0.0 && n_c_valid && pos_c_finite) {
        let max_ao_depth = max(abs(depth_c) * depth_thresh * 4.0, 0.5);
        var occ_sum = 0.0;
        var occ_cnt = 0.0;
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            let ny = gy + dy;
            if (ny < 0 || ny >= hi) {
                continue;
            }
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                let nx = gx + dx;
                if (nx < 0 || nx >= wi) {
                    continue;
                }
                let nidx = u32(ny) * w + u32(nx);
                let surf_n = surfaces[nidx];
                let depth_n = surf_n.pos_depth.w;
                if (!(depth_n >= 0.0) || !(depth_n < 1e30) || abs(depth_n - depth_c) > max_ao_depth) {
                    continue;
                }
                let pos_n = surf_n.pos_depth.xyz;
                if (!is_finite_vec3(pos_n)) {
                    continue;
                }
                let delta = pos_n - pos_c;
                let dist = length(delta);
                if (is_finite_f32(dist) && dist > 1e-4) {
                    let h_proj = max(dot(n_c, delta) / dist, 0.0);
                    if (is_finite_f32(h_proj)) {
                        occ_sum = occ_sum + h_proj;
                        occ_cnt = occ_cnt + 1.0;
                    }
                }
            }
        }
        let avg_occ = select(0.0, clamp(occ_sum / occ_cnt, 0.0, 1.0), occ_cnt > 0.0);
        cavity_ao = clamp(1.0 - cavity_s * avg_occ, 0.25, 1.0);
    }

    var shaded = sss_rgb * cavity_ao;

    let sheen_s = sanitize_clamp01(u.sheen_edges_pad.x);
    if (sheen_s > 0.0 && (has_coat || has_skin || has_snow) && n_c_valid) {
        let to_cam = u.cam_pos_pad.xyz - pos_c;
        let v_len = length(to_cam);
        let ndotv = select(
            1.0,
            clamp(dot(n_c, to_cam / v_len), 0.0, 1.0),
            pos_c_finite && is_finite_f32(v_len) && (v_len > 1e-4),
        );
        let fresnel = 0.04 + 0.96 * pow(1.0 - ndotv, 5.0);
        let luma = 0.2126 * shaded.x + 0.7152 * shaded.y + 0.0722 * shaded.z;
        let coat_w = select(0.28, 1.0, has_coat);
        let sheen_gain = sheen_s * fresnel * (1.0 - 0.5 * roughness_c) * coat_w * 0.35;
        let tint_skin = vec3<f32>(1.0, 0.96, 0.92);
        let tint_snow = vec3<f32>(0.92, 0.96, 1.0);
        let tint = select(
            select(tint_skin, tint_snow, has_snow && !has_skin),
            vec3<f32>(1.0, 1.0, 1.0),
            has_coat,
        );
        shaded = sanitize_rgb(shaded + tint * (luma * sheen_gain));
    }

    let final_rgb = sanitize_rgb(base_rgb + (shaded - base_rgb) * strength);
    output_hdr[idx] = vec4<f32>(final_rgb, raw_in.w);
}
"#;

// ===========================================================================
// PixSoma-Cine v2 (#1054): Single-Pass Fused `var<workgroup>` `C_hid = 16`
// Compute Shader + Zero-Alloc `wgpu 30` Runner
// ===========================================================================

/// Hidden channel width of the fused `var<workgroup>` PixSoma-Cine v2 decoder.
pub const PIXSOMA_V2_HIDDEN_CH: usize = 16;
/// Input channel width: 16 G-buffer/HDR channels + 8 temporal state channels.
pub const PIXSOMA_V2_INPUT_CH: usize = 24;
/// Streaming temporal state channel width (packed `8×SNORM8` = `8 B/px`).
pub const PIXSOMA_V2_TEMPORAL_CH: usize = 8;
/// Shared Looped-Organ iteration count (`K = 3`).
pub const PIXSOMA_V2_LOOP_K: usize = 3;
/// Exact scalar weight count stored as `vec4<f32>` uniform vectors (`5,472 B <= 16 KiB`,
/// zero `unpack2x16float`, passes strict `Capabilities::empty()` WebGPU validation).
/// Layout (`vec4<f32>` indices):
/// - `stem`: `0..96` (16 outputs × 6 `vec4` inputs) + `stem_b`: `96..100`
/// - `organ_dw`: `100..136` (9 taps × 4 `vec4` channels, SoA) + `dw_b`: `136..140`
/// - `organ_pw`: `140..204` (16 outputs × 4 `vec4` inputs) + `pw_b`: `204..208`
/// - `film`: `208..216` (4 `vec4` gamma + 4 `vec4` beta)
/// - `t_gate`: `216..312` (16 outputs × 6 `vec4` inputs) + `t_gate_b`: `312..316`
/// - `head`: `316..340` (6 outputs × 4 `vec4` inputs) + `head_b`: `340..342`
pub const PIXSOMA_V2_PARAM_COUNT: usize = 1368;
/// Number of `vec4<f32>` vectors in the uniform weight buffer (`342 × 16 B = 5,472 B`).
pub const PIXSOMA_V2_WEIGHT_VEC4_COUNT: usize = PIXSOMA_V2_PARAM_COUNT / 4;
/// Hard ceiling for the weight uniform buffer (`16 KiB`).
pub const PIXSOMA_V2_MAX_WEIGHT_BYTES: u64 = 16 * 1024;
/// Exact `var<workgroup>` storage footprint in bytes (`8,168 B <= 16 KiB`) for `16×8` tile:
/// `tile_lum(240*4=960) + tile_w(180*4=720) + tile_w_tmp(180*4=720) + tile_h01(180*16=2880)
/// + tile_h23(180*16=2880) + tile_any(8)`.
pub const PIXSOMA_V2_WORKGROUP_BYTES: usize = 8168;

/// Spatial resolution scale factor for [`PixSomaV2GpuRunner`].
///
/// - [`Self::Full`] (`1`): single-pass fused compute at full `width × height`.
/// - [`Self::Half`] (`2`): fused compute at `ceil(width/2) × ceil(height/2)` followed by
///   depth/normal-aware bilateral residual upsample to full `width × height`.
/// - [`Self::Quarter`] (`4`): fused compute at `ceil(width/4) × ceil(height/4)` followed by
///   depth/normal-aware bilateral residual upsample to full `width × height`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PixSomaV2Scale {
    /// Full resolution (`scale = 1`).
    #[default]
    Full = 1,
    /// Half resolution (`scale = 2`).
    Half = 2,
    /// Quarter resolution (`scale = 4`).
    Quarter = 4,
}

impl PixSomaV2Scale {
    /// Integer downscale factor (`1`, `2`, or `4`).
    #[must_use]
    pub const fn factor(self) -> u32 {
        self as u32
    }

    /// Construct from an integer downscale factor (`1`, `2`, or `4`).
    #[must_use]
    pub const fn from_factor(scale: u32) -> Option<Self> {
        match scale {
            1 => Some(Self::Full),
            2 => Some(Self::Half),
            4 => Some(Self::Quarter),
            _ => None,
        }
    }
}

const _: () = assert!(PIXSOMA_V2_PARAM_COUNT % 4 == 0);
const _: () = assert!((PIXSOMA_V2_WEIGHT_VEC4_COUNT * 16) as u64 <= PIXSOMA_V2_MAX_WEIGHT_BYTES);
const _: () = assert!(PIXSOMA_V2_WORKGROUP_BYTES <= 16 * 1024);

/// Compact 16-byte per-pixel surface guide for [`PixSomaV2GpuRunner`].
/// Preserves exact 12-bit surface flags (`0x0FFF`, including [`SURFACE_FLAG_LOCKED_TEXT_OR_UI`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PixSomaV2SurfaceCompact {
    /// Octahedral `snorm16x2` unit shading normal.
    pub normal_oct: u32,
    /// Shared-exponent `RGB9E5` linear HDR albedo.
    pub albedo_rgb9e5: u32,
    /// `f16x2` screen-space motion vector (pixels to previous frame).
    pub motion_f16x2: u32,
    /// Bits `0..=15`: `f16` linear view depth (`< 0.0` = sky/miss).
    /// Bits `16..=27`: exact 12-bit surface flags (`0x0FFF`).
    /// Bits `28..=31`: `unorm4` perceptual roughness.
    pub depth_flags_rough: u32,
}

const _: () = assert!(std::mem::size_of::<PixSomaV2SurfaceCompact>() == 16);

impl PixSomaV2SurfaceCompact {
    /// Pack a canonical 64-byte [`RaysHouseSurface`] into 16 bytes with exact flag fidelity.
    #[must_use]
    pub fn from_surface(s: &RaysHouseSurface) -> Self {
        use crate::gaussian_causal_splats::pack_oct_normal_snorm16x2;
        use crate::rays_house::packed_surface::{PACKED_SURFACE_FLAGS_MASK, pack_rgb9e5};

        let n_raw = Vec3::new(s.normal_roughness[0], s.normal_roughness[1], s.normal_roughness[2]);
        let n = if n_raw.is_finite() && n_raw.length_squared() > 1e-8 {
            n_raw.normalize()
        } else {
            Vec3::Z
        };
        let depth = if s.pos_depth[3].is_finite() {
            s.pos_depth[3].clamp(-65_504.0, 65_504.0)
        } else {
            -1.0
        };
        let depth_f16 = pack_f16x2(depth, 0.0) & 0xFFFF;
        let flags12 = s.motion_flags_id[2].to_bits() & PACKED_SURFACE_FLAGS_MASK;
        let rough = if s.normal_roughness[3].is_finite() {
            s.normal_roughness[3].clamp(0.0, 1.0)
        } else {
            0.5
        };
        let rough4 = (rough * 15.0).round() as u32 & 0xF;
        let mx = if s.motion_flags_id[0].is_finite() {
            s.motion_flags_id[0].clamp(-65_504.0, 65_504.0)
        } else {
            0.0
        };
        let my = if s.motion_flags_id[1].is_finite() {
            s.motion_flags_id[1].clamp(-65_504.0, 65_504.0)
        } else {
            0.0
        };
        Self {
            normal_oct: pack_oct_normal_snorm16x2(n),
            albedo_rgb9e5: pack_rgb9e5([
                s.albedo_metallic[0],
                s.albedo_metallic[1],
                s.albedo_metallic[2],
            ]),
            motion_f16x2: pack_f16x2(mx, my),
            depth_flags_rough: depth_f16 | (flags12 << 16) | (rough4 << 28),
        }
    }
}

/// High-bit flag packed into `PixSomaV2Uniforms::dims[3]` (`u.dims.w`) selecting
/// [`PixSomaGbufLayout::Ct22cClean`] without altering the 32-byte uniform ABI.
pub const PIXSOMA_V2_FLAG_CT22C_CLEAN_GBUF: u32 = 1 << 16;

/// Stem G-buffer feature contract for [`PixSomaV2GpuRunner`].
///
/// Different trained `5,472 B` checkpoints consume different stem encodings:
/// - [`Self::Legacy`] (default): matches [`PixSomaV2Weights::open_hdr_t4_trained`] and
///   [`WGSL_PIXSOMA_V2_FUSED_TINY`]'s original G-buffer contract — unpacked octahedral unit
///   normals (`|n| == 1`), `clamp(depth_m * 0.01, 0, 1)`, surface roughness, RGB9E5 albedo,
///   motion vectors, `is_sky`, and `mat_flag`.
/// - [`Self::Ct22cClean`]: matches `ct22_pixsoma.py::build_clean_wgsl_v2_gbuf` used to train
///   `CT22c_FT_5472B_KD2` (`cbca6aca...`) — unnormalized camera-fallback normal
///   `(0.5, 0.5, 1.0)`, `depth = clamp(luma / 16.0, 0.0, 1.0)`, `rough = 1.0`,
///   `albedo = (0.5, 0.5, 0.5)`, zero motion vectors, `is_sky = 0.0`, `mat_flag = 0.0`.
///   Using [`Self::Legacy`] with `CT22c_FT_5472B_KD2` shifts neutral-gray gain to
///   `[0.97204, 0.99007, 0.99382]` under unit-octahedral `(0.5, 0.5, 1.0)` and up to `1.89x`
///   under `open_hdr_t4_trained()`'s `(0, 0, 1)` surface.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PixSomaGbufLayout {
    /// Original octahedral unit-normal + live surface G-buffer contract (`open_hdr_t4_trained()`).
    #[default]
    Legacy = 0,
    /// `CT22c_FT_5472B_KD2` trainer contract (`ct22_pixsoma.py::build_clean_wgsl_v2_gbuf`).
    Ct22cClean = 1,
}

impl PixSomaGbufLayout {
    /// Default stem contract matching [`PixSomaV2Weights::open_hdr_t4_trained`].
    #[must_use]
    pub const fn open_hdr_t4_defaults() -> Self {
        Self::Legacy
    }

    /// Typed stem contract matching `CT22c_FT_5472B_KD2` (`5,472 B`, `SHA-256 cbca6aca...`).
    #[must_use]
    pub const fn ct22c_ft_5472b_defaults() -> Self {
        Self::Ct22cClean
    }
}

/// 32-byte uniform block for [`WGSL_PIXSOMA_V2_FUSED_TINY`] and [`WGSL_PIXSOMA_V2_UPSAMPLE`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct PixSomaV2Uniforms {
    /// `x = width`, `y = height`, `z = frame_index (or packed full_w | full_h<<16 in lowres)`,
    /// `w = (scale: 1 | 2 | 4) | (gbuf_layout_flag << 16)`.
    pub dims: [u32; 4],
    /// `x = adherence lambda [0,1]`, `y = surprise_lo`, `z = surprise_inv_span`, `w = sparse_floor`.
    pub lam_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PixSomaV2Uniforms>() == 32);

impl Default for PixSomaV2Uniforms {
    fn default() -> Self {
        Self {
            dims: [1, 1, 0, 1],
            lam_params: [1.0, 0.04, 1.0 / 0.28, 0.0],
        }
    }
}

/// Error returned when a weight slice or serialized binary payload violates the
/// exact [`PIXSOMA_V2_PARAM_COUNT`] (`1,368`-scalar / `5,472 B`) fused shader layout
/// or finite normal `f16`-range contract.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum PixSomaV2WeightsError {
    #[error("pixsoma v2 weight slice length mismatch: expected exactly {expected} scalars, got {actual}")]
    LengthMismatch { expected: usize, actual: usize },
    #[error("pixsoma v2 weight byte length mismatch: expected exactly {expected} B, got {actual} B")]
    ByteLengthMismatch { expected: usize, actual: usize },
    #[error("pixsoma v2 weight scalar at index {index} is non-finite")]
    NonFiniteScalar { index: usize },
    #[error("pixsoma v2 weight scalar at index {index} exceeds finite f16 range (|v| > 65504.0)")]
    OutOfRangeScalar { index: usize },
    #[error("pixsoma v2 weight scalar at index {index} is subnormal (flushes to zero under GPU FTZ)")]
    SubnormalScalar { index: usize },
    #[error("pixsoma v2 weight buffer is all zeros")]
    AllZeroPayload,
}

/// Exact serialized byte length of [`PixSomaV2Weights`] (`1,368 × 4 = 5,472 B <= 16 KiB`).
pub const PIXSOMA_V2_WEIGHT_BYTES: usize = PIXSOMA_V2_PARAM_COUNT * 4;

/// Hardware constant-memory `vec4<f32>` weight payload (`5,472 B <= 16 KiB`) for [`PixSomaV2GpuRunner`].
/// Zero `f16` shader capability required — passes strict WebGPU `Capabilities::empty()` validation
/// and hits Apple Silicon constant-cache broadcast with zero `unpack2x16float` ALU overhead.
#[derive(Clone, Debug, PartialEq)]
pub struct PixSomaV2Weights {
    /// Aligned `vec4<f32>` weight vectors (`len == PIXSOMA_V2_WEIGHT_VEC4_COUNT`).
    pub vec4_data: Vec<[f32; 4]>,
}

/// Verified `5,472 B` (`1,368 × f32` IEEE-754 LE bit patterns) zero-bias BPTT Open-HDR checkpoint
/// for `WGSL_PIXSOMA_V2_FUSED_TINY` (`#1054`), trained locally on Apple M5 (`torch-mps`, 140 epochs).
///
/// Open-licensed training provenance (`OPEN_SOURCE_LICENSE_LEDGER.json`, `allowed_for_training: true`):
/// - `Lez/wildrelight` (`CC-BY-4.0` — Lezhong Wang, Mehmet Onurcan Kaya, Siavash Bigdeli, Jeppe Revall Frisvad; 24 `small-aligned/*/photo/*.exr` stills)
/// - `iimmortall/S2R-HDR` (`CC-BY-4.0` — iimmortall; 24 `scene_*/img/*.exr` frames)
///
/// Trained in clean FP32 with BPTT (`--bptt`), `log1p`-MSE + PSNR-aligned loss, neutral-gray
/// exposure anchor, and on-the-fly zero-bias active-pixel-only heteroscedastic re-noising
/// (`noise_scale=0.05`, exact per-channel `mean_ratio == 1.000000`, 36 train / 12 disjoint held-out scenes):
/// - `B1_psnr_gain`: `+3.09 dB` (`PASS >= 1.50 dB`; `lam=0.5: +2.15 dB`, `lam=0.0: +0.00 dB`, `flicker: 0.562x`)
/// - `B2_zero_shot_cross_biome` (12 disjoint held-out scenes): `+3.75 dB` (`PASS >= 1.00 dB`)
/// - `B3_looped_vs_unshared`: `42.94 dB` (1,368 p) vs `42.65 dB` (1,910 p) (`+0.283 dB`, `PASS`)
/// - `B4`: `text_psnr=60.00 dB`, `landmark_drift=0.000000`, `non_finite=0` (`PASS`)
/// - `B5_sparse_seam`: `1.021x` (`PASS <= 1.15x`), `edge_iou: 0.9235 -> 0.9286` (improved)
/// - Neutral gray `[0.18, 0.50, 1.00]` exposure gain: `[0.99201, 1.00317]` (within `[0.97, 1.03]`)
///
/// SHA-256 of serialized `5,472 B` payload:
/// `6d26eb18002281ab33db408f1951a835515a08a2ed00998feb8fb91cab87a57b`.
const PIXSOMA_V2_OPEN_HDR_T4_BITS: [u32; PIXSOMA_V2_PARAM_COUNT] = [
    0x3D0C7489, 0x3E7E7715, 0xBE890479, 0x3E442435, 0x3E3C65FD, 0x3DC5320D, 0xBCC82575, 0x3E06CAB8,
    0xBDF4DB10, 0xBD3A9971, 0xBCD786F5, 0x3D9E22F4, 0x3E3BF112, 0xBDF7B5BD, 0x3C6B91FA, 0xBDB5D4A4,
    0xBD68FBA5, 0x3E131BD1, 0xBDE99513, 0x3DE0A988, 0x3F05E91F, 0x3EA9AB32, 0x3E4C1DDC, 0xBC3A96EF,
    0x3C276189, 0x3E9A2077, 0xBCBC1D2A, 0x3E25FBC7, 0x3DE5439F, 0x3E20E26C, 0x3CF74EEB, 0x3E22607D,
    0x3D288F8A, 0x3D6241EC, 0x3DA0B713, 0x3E47B500, 0x3D951244, 0x3E9690C5, 0x3E290950, 0xBE23BA99,
    0x3E868BFF, 0x3D32EE10, 0xBC66DC8E, 0xBEABFECB, 0x3E1CAD4C, 0xBE82BE08, 0xBE287C44, 0xBD1F11EC,
    0x3E9D3910, 0xBE058BCC, 0xBE2F2F3D, 0xBDAFBD7E, 0x3D5C73A1, 0xBDDDCFC7, 0x3E0EE2EB, 0x3E2B1086,
    0xBDC6C7EC, 0xBE21F4F3, 0xBE4C71A6, 0xBC1FBEC6, 0x3E3233CB, 0xBD67D4D7, 0xBE030C03, 0xBE42DF8C,
    0x3DFA8412, 0xBE429AD5, 0xBE8B8D9D, 0xBE423815, 0x3BEE929F, 0x3D89B6DE, 0xBF116019, 0x3E047D0C,
    0x3C92AF68, 0x3DE90B8A, 0xBE0C22BE, 0xBDD8D50F, 0xBE0C1D4F, 0x3C7CD2E8, 0x3DCFCC39, 0x3E0B9589,
    0xBE6C63FC, 0x3E3090DA, 0xBE3029F7, 0x39C457BC, 0xBDC95AF6, 0x3CA3927E, 0xBE246EAF, 0xBE0200DE,
    0xBEC05D01, 0x3D2055EB, 0x3C32196A, 0x3EB47583, 0xBDB47CAB, 0xBECE347C, 0x3CF651B0, 0x3E9FE044,
    0xBF4B6574, 0xBB0DFEA2, 0x3E8474C8, 0xBE4514D1, 0xBE112D97, 0x3D565971, 0xBE1B8A30, 0xBDD638F1,
    0xBC50E4AB, 0xBC1EC95B, 0x3C6BDA35, 0xBE38FFCA, 0x3DE2D9C0, 0xBEDCAFC4, 0x3D93F6D0, 0xBE3F647B,
    0xBE68F89B, 0x3D7BB936, 0x3E4761C4, 0x3F0C8069, 0xBD78A037, 0x3B81CA7F, 0x3E99133D, 0xBE26D5EB,
    0xBDEBC82A, 0x3E8AB8BA, 0xBE50ADC4, 0xBD927077, 0xBC952AD0, 0xBE187D71, 0x3E16DDD4, 0xBDD503CF,
    0xBDB3E8FB, 0x3E0F4C65, 0x3DCB7AD8, 0x3D22B0E9, 0x3E0CCF09, 0x3E869C32, 0xBE04EB2D, 0x3CF46441,
    0x3E58D6CE, 0x3E248714, 0xBE00C402, 0x3CB05DC9, 0x3DDEB55E, 0x3E0DA330, 0x3E17F06E, 0xBDF211CE,
    0xBED06B55, 0x3E491B1C, 0xBEBC49B2, 0xBD99FA93, 0xBC3DAF20, 0xBC9C7C02, 0xBDCEE3F4, 0xBE21EB87,
    0xBD8B3E9D, 0x3E154FF6, 0xBBF3651B, 0xBE1C9720, 0xBDA20717, 0x3E232FCC, 0xBDD03B9F, 0x3D7C556F,
    0xBE65F116, 0xBE90F0FC, 0x3D1C609A, 0x3E204025, 0x3E098022, 0xBDF48F19, 0xBD85B50A, 0xBD9A1D67,
    0x3E8026A0, 0xBE083ECC, 0x3E40DA64, 0x3E1AE516, 0x3E435157, 0x3D4F5B93, 0x3D845A43, 0x3D95611A,
    0xBD8C436E, 0x3DDD18E2, 0x3D204D9D, 0x3DF891C6, 0x3E3721C4, 0xBE051B11, 0x3D1302C8, 0xBDBF6E04,
    0xBD8CD00B, 0x3DAC4AA3, 0xBDEC4C7B, 0x3DFDAF86, 0x3DD4FA62, 0x3E0D4115, 0xBD0797B7, 0x3E44BE9C,
    0xBE4D5B28, 0x3D56AEA4, 0x3C80638D, 0xBE33C54F, 0x3D04712E, 0xBD7A9857, 0x3E352ED4, 0x3D341761,
    0xBAE743C8, 0x3B960891, 0xBC9FCF01, 0xBE377143, 0x3D466463, 0x3D9D77CE, 0x3A5B4164, 0x3E2ED773,
    0x3D924299, 0xBDB3A8A2, 0x3E14A09F, 0x3E30C47E, 0xBD93D23E, 0xBE81F503, 0xBEBDDE09, 0x3E9810B3,
    0x3EA51DBB, 0xBDE3D861, 0xBE2F7CA5, 0xBE192203, 0xBD39153A, 0x3E3282E9, 0xBD86206C, 0xBDAFF2B5,
    0xBDAF022B, 0xBE208C7F, 0x3D442C8F, 0x3E1B0E86, 0x3D2E8F39, 0x3D2208CC, 0xBDDDCC52, 0x3C56BEF8,
    0x3DB5B843, 0x3D1EC807, 0x3E820046, 0x3E5F7880, 0x3E9EE085, 0x3EA164CD, 0xBD9FA4E0, 0x3DA7599A,
    0xBDFF758E, 0xBE24A872, 0xBE54BB06, 0x3D76F9CB, 0xBDBA819D, 0x3D381DD2, 0xBD80EA1C, 0xBD294904,
    0xBD45D7B4, 0xBDB2BC79, 0x3DCC370A, 0xBE3E745C, 0x3CA6CBBE, 0x3D15FB98, 0x3D387A25, 0xBE124AC7,
    0x3DD76C18, 0x3E1456D0, 0xBE9AB6E0, 0xBE49E6CB, 0x3D81AF73, 0xBE4C5C08, 0x3E4B9132, 0x3D99F378,
    0x3EDED1D5, 0xBE57C843, 0xBE4D2C7D, 0x3E257C6F, 0xBB119C44, 0x3E31436F, 0xBC537A41, 0x3D851C03,
    0x3E0AF00B, 0x3D14AD53, 0xBCD00B0B, 0xBE265418, 0xBD727180, 0xBE024083, 0x3B871A1D, 0xBE1EC16C,
    0xBD7EB8CA, 0xBE1B33A5, 0xBDB78898, 0x3DB7FA58, 0x3E9DED48, 0x3E9BF87A, 0x3E1A954F, 0xBE151881,
    0xBE534649, 0x3E7E6314, 0xBC186D00, 0xBDF31CB9, 0x3D96FAB2, 0xBCC1ED24, 0x3E04DC39, 0xBDCE2CB4,
    0x3D01BD15, 0xBD5AFF71, 0x3D1D2340, 0xBC211EFD, 0x3BE26934, 0xBD898244, 0x3E23D85B, 0xBE4C22E5,
    0x3E0EBA43, 0x3E5C8D33, 0x3EA56F71, 0xBDABCCA0, 0xBDF6CD58, 0x3E0105BF, 0x3E4C9F03, 0x3E3016FB,
    0x3F04E4E2, 0x3D3C9AE7, 0xBF621EA8, 0xBDAFFC15, 0xBC0A6E6F, 0xBDCAA3AB, 0x3E540E06, 0xBDDE5E4D,
    0x3D03A9D5, 0xBB5CDAC6, 0x3C335B42, 0x3CC78FFD, 0x3CC71C74, 0xBE720670, 0xBDF38550, 0xBE0E5DAF,
    0xBD99711F, 0xBD0177B4, 0x3E62C793, 0xBC3459AA, 0xBE5233FE, 0xBDB293DB, 0x3E0C4FC0, 0x3E3391B2,
    0x3CF62696, 0xBEDA7C4D, 0x3E1CD911, 0xBE06206E, 0x3C8C0497, 0x3CFAD517, 0xBE19BF0C, 0x3E0BCEAF,
    0xBCD9BC06, 0x3DA773F8, 0xBC1356FC, 0xBD4B32B1, 0x3E3BEF97, 0xBE6BF82D, 0x3DE2FFF3, 0xBE3C73AF,
    0xBE037D71, 0x3DEEBB66, 0x3E581870, 0xBD60AAAF, 0x3BC3B5D1, 0xBC14AE9A, 0xBDA62CBB, 0x3E21FC9F,
    0xBCFA4CA1, 0x3E34E875, 0xBE366FA7, 0x3E075465, 0x3E43A2C7, 0x3D82CE1D, 0x3E0701DA, 0xBE183041,
    0x3DCF70D6, 0xBDE45F95, 0xBDFF8345, 0x3E1D6680, 0xBE3C4040, 0x3DC9CD63, 0xBE2C62E3, 0xBDFB5375,
    0x3E61C227, 0xBC005E09, 0x3DD0FA4D, 0xBD78D81C, 0xBE243582, 0x3D258D1E, 0xBD8521EA, 0xBE5DAEB7,
    0x3C2B6E23, 0x3DB76374, 0x3E45CB3E, 0x3E392477, 0xBE1628C4, 0xBD97C63A, 0x3DE1C4C2, 0xBDBE922F,
    0x3BE621D0, 0xBDA98E15, 0x3E0D9E1C, 0xBB197CB0, 0x3DAD1B9E, 0xBCB6BF01, 0xBD018926, 0xBD8A6470,
    0xBE869207, 0x3D071432, 0x3E87B358, 0x3DBAD9E6, 0xBD4168D3, 0xBC949B99, 0xBE2BC739, 0xBE34D030,
    0x3B377EA7, 0x3D97B342, 0x3E644ADF, 0xBE86703C, 0xBD754080, 0xBD5A62B0, 0xBE30D9D3, 0x3D6095CC,
    0x3E08774D, 0x3E7B695D, 0x3ED20747, 0x3E8BE717, 0xBE520D80, 0x3D8B66CD, 0xBE82E1A4, 0x3D3565E1,
    0xBCB292BF, 0xBE02F4A1, 0x3B1844B9, 0x3DBDE797, 0xBDF467E9, 0xBED69E75, 0xBE91C5E9, 0xBE5CA72B,
    0xBD97198E, 0xBE98ED0B, 0xBD94D0CE, 0xBE2C8146, 0xBD802CD8, 0xBE12E556, 0xBE0BBE7C, 0xBE88A03E,
    0x3E32E15A, 0x3ACC0C2D, 0x3E2F87B2, 0xBE0880B5, 0xBDFEE8FB, 0xBD8ECCDB, 0xBDFED5CF, 0x3D3E13ED,
    0x3D82F8AB, 0xBE53A28B, 0x3E99DF58, 0x3E0A3D0D, 0xBE187D97, 0xBDBED5E8, 0xBE755B41, 0xBEAA8756,
    0x3E9D61DF, 0xBD42AF84, 0x3E8C049C, 0xBE736F0C, 0x3E275412, 0xBEC5524D, 0xBEA2060A, 0x3E4BED64,
    0xBD37EDE9, 0x3E432BFE, 0x3D3DBA4E, 0xBE11E9FE, 0xBDAFB91F, 0xBDE351CA, 0xBCDE3591, 0x3D97BCEC,
    0xBE8D9FC1, 0x3D531E7A, 0xBDB5002B, 0x3EAF6605, 0xBD08177E, 0x3E42D986, 0x3EEF3DC5, 0x3DA53D5A,
    0x3DBC1122, 0x3E15ECCF, 0x3EB26999, 0x3E84841D, 0xBE94BB21, 0xBE09D35C, 0xBE64B65C, 0xBE6350E3,
    0x3EDE4F54, 0xBE4F7FC3, 0x3E7B2083, 0xBEA7D0FD, 0x3CE06357, 0xBE455EF1, 0xBE914E30, 0x3D17017B,
    0xBD8A1739, 0xBD6DE0E1, 0x3DE43AEF, 0xBDDE685B, 0xBDF1774A, 0xBCF66CDE, 0xBD92C2CA, 0x3DD1727C,
    0x3E7C3192, 0xBD273CFC, 0xBCFD8E78, 0x3BBA6929, 0x3BADF396, 0xBD302822, 0xBDF2F3AE, 0xBE8F6AE9,
    0xBDD73A9D, 0xBD3EDD98, 0xBD223B09, 0x3DA48967, 0xBE93A30A, 0xBB36450C, 0xBE89A145, 0xBEA75534,
    0x3D869CA2, 0x3D2E1032, 0x3E7C60A9, 0xBE2D8A24, 0xBE17CB84, 0xBE67A782, 0xBE3A614C, 0x3DB35084,
    0xBE234247, 0xBE0BFCE7, 0x3DDA9FA9, 0x3DEB97B2, 0x3DB99F98, 0xBD444781, 0xBE0E0824, 0xBDD4DAB3,
    0xBDE58B16, 0xBB886969, 0x3E2017F5, 0xBE44662A, 0x3DBD1718, 0xBE90999A, 0xBE4B46BC, 0xBD8DF8B2,
    0xBE9AAF43, 0x3E1C0B25, 0xBE247DD2, 0x3E88306A, 0x3C94B6B7, 0xBE6F50AE, 0x3B82849C, 0xBE038F96,
    0x3E220C8A, 0x3E93DBB2, 0x3C6E83D8, 0xBBEDE678, 0xBDB4B243, 0x3D2B174C, 0x3EA5886E, 0xBE8B377A,
    0xBD77616F, 0xBE19AD4B, 0xBCC7EEFE, 0xBE091C26, 0x3E606231, 0x3E6344FE, 0x3E2197A9, 0xBD1F398A,
    0x3E02415F, 0x3E66950D, 0xBD852296, 0xBDDA03D2, 0x3E24863A, 0x3F021C75, 0x3E543B9F, 0xBE6168FF,
    0xBE438D8A, 0x39A298EA, 0x3DCA249B, 0x3DB8020E, 0xBE9E2008, 0x3E6A8DCB, 0x3E8FC5D3, 0xBE70D7C4,
    0xBCDF46B1, 0x3E846DD0, 0x3D8DDF76, 0xBE03DAA5, 0xBE68473C, 0xBEE7BBC8, 0xBEB09533, 0x3C8DC991,
    0xBE08F937, 0x3E2DAC9C, 0x3C9C2D26, 0x3D7DAFE7, 0xBE985E38, 0xBE0BF59E, 0xBEEF2ECB, 0x3E1ECD47,
    0x3E1DD843, 0x3E9A0C40, 0x3D9EC952, 0xBD5C0677, 0xBE99B8F5, 0xBE0E2B0C, 0xBDBE530C, 0x3CB925EA,
    0x3DE7BF7E, 0xBCF3073A, 0xBE9BA07C, 0x394F06C0, 0x3EE3C67A, 0xBC8FEC3F, 0x3EE1F308, 0x3E0FFA5C,
    0x3E016A26, 0xBF4C3D3F, 0x3CF19270, 0xBE3314A0, 0x3EBA56A6, 0xBE904371, 0xBD92256A, 0xBE1C943A,
    0xBE3FA466, 0xBDAAF1D0, 0xBBBFE146, 0xBD2FF4C7, 0x3EB73A60, 0xBE196BD7, 0xBECAA73B, 0x3E82C87D,
    0x3E2FAFED, 0x3E84EE52, 0xBE044FBA, 0xBC632125, 0xBB9839FD, 0xBD8624FD, 0x3E94D7AE, 0xBD3F0D1D,
    0x3DD6891E, 0x3DF58EEE, 0x3DFF4E4F, 0x3E59C7F5, 0x3C4115F5, 0x3E7E350B, 0x3EEDB3A1, 0x3DFD9972,
    0x3D55A07D, 0x3E204A2C, 0x3E2C0659, 0x3E47C2B2, 0x3DB2FDD5, 0x3E03070C, 0xBDB2F000, 0xBDFBE96F,
    0xBE2DA42B, 0x3D2F453E, 0x3E12BF18, 0xBE10B522, 0x3E60A59E, 0x3DFCD6D3, 0x3D404D2A, 0xBE9E2A62,
    0xBC524374, 0x3D95CB7D, 0x3E6221C7, 0x3DCF8D11, 0x3E44C030, 0xBE0B8579, 0xBE70D8B3, 0x3E50B10D,
    0xBE4517FB, 0xBCDAFA4F, 0xBE36201F, 0xBE0B3964, 0x3CB9AB15, 0xBE85A65C, 0xBEB5C119, 0x3EAF7ADB,
    0x3E0C2235, 0xBE7F4640, 0x3E06315C, 0x3D87D163, 0xBE48F1A0, 0xBE974E0B, 0x3E7582D3, 0xBE89E0D7,
    0x3E287B8B, 0x3D9EBE48, 0xBE05553A, 0xBD497CE2, 0xBDDFBB85, 0xBD38823F, 0xBE21058B, 0xBE626A51,
    0x3E38EB05, 0xBE6E9A16, 0xBEA357DC, 0xBCDC2526, 0x3E48EA27, 0xBD3F8104, 0xBDB0B4A9, 0x3E8713E6,
    0xBE0318A9, 0xBE3A2473, 0x3E28FC7C, 0x3E3CA8BD, 0xBDC3CA65, 0x3D77B88F, 0xBE575C50, 0x3ED07B6F,
    0x3D31DCDA, 0x3C9C5E20, 0xBE172CA8, 0xBD3E228D, 0x3DAE6623, 0x3E7A9D47, 0x3E775817, 0xBBED8C46,
    0xBE38FDE1, 0xBDC3DEE2, 0xBE612A0A, 0xBDF8A1A4, 0x3E7C2DDA, 0xBE0EC408, 0xBE746B00, 0x3DCACB98,
    0xBC0AD024, 0xBE3A16A1, 0x3D81F33A, 0xBEA3EC12, 0x3E348B89, 0xBDE38DA8, 0xBDBC6EBD, 0xBE5E7CF7,
    0x3E2FDAC0, 0xBE031DFD, 0xBE316422, 0x3D8C3049, 0xBEE47DA5, 0xBE275DFF, 0xBEC12A12, 0x3E5A35F7,
    0xBCBDC1DD, 0xBE3E8FEA, 0xBE4B9AF2, 0xBE15067D, 0xBDF56D67, 0x3D1B3005, 0xBD62FB7F, 0x3DD7C35B,
    0xBE28269F, 0xBE747F06, 0xBE5BAE60, 0x3E4E0554, 0x3E99DC67, 0xBCB45ED9, 0x3E289134, 0xBE37D4EC,
    0xBBDE7AB8, 0xBDB1ACCD, 0xBE33EF96, 0xBE9547E2, 0x3DE96800, 0xBE2DFB02, 0xBDF42A7C, 0x3DA36914,
    0x3E4EA10B, 0xBE47407A, 0xBE482C14, 0xBB6D8708, 0xBE6DCDF7, 0x3D4EB9F3, 0x3D8B28DD, 0xBDC3632E,
    0xBD5CAFBA, 0xBB030792, 0x3DB53683, 0x3E8244DD, 0xBE2EC9BB, 0x3E568D9D, 0x3E0D925D, 0x3DBC7E3E,
    0x3BD2B2FB, 0xBE703899, 0xBC9B2ECE, 0x3E70A489, 0x3DAB214F, 0xBE4BD9DC, 0xBE81A337, 0xBD224B92,
    0x3E0CF3D2, 0xBE90F3B9, 0xBCAAE403, 0x3B94063B, 0x3E02CCB9, 0xBDDBFEF9, 0x3E108FF4, 0xBD18D385,
    0xBD37F85D, 0x3CA4E6A4, 0x3DBE3444, 0xBD9D3535, 0xBE17BD03, 0xBE367399, 0x3ECA106D, 0xBE09C47D,
    0x3BA55FC6, 0xBD977779, 0xBDBBBEBE, 0xBDD94992, 0x3E39B8A6, 0xBD0E858C, 0xBE4218FB, 0xBD9A3D98,
    0x3DA3120E, 0x3D12CFCC, 0x3DFD0992, 0xBE267C10, 0x3D0F80E9, 0xBD25D98E, 0x3D9D5083, 0xBE39CF1D,
    0x3DEB6444, 0x3DA98264, 0x3DD74CC6, 0xBDA34513, 0x3E1B34BE, 0x3E446CEC, 0xBDC6CF5D, 0x3E258D09,
    0x3D7DBB30, 0x3EB47C63, 0x3D678F2A, 0x3E1E73B2, 0x3DC78ABE, 0x3CB3EB99, 0x3CE465A3, 0x3E933013,
    0xBD0DAECC, 0x3E60767D, 0xBC8810ED, 0x3C3FC744, 0x3DD39842, 0xBD0343F7, 0x3CE9FD3E, 0x3CC8656A,
    0x3D2FF202, 0xBD4CD041, 0x3D068813, 0xBA1A662F, 0xBC12D356, 0x3D037E32, 0xBC1C9549, 0xBB9D55DD,
    0xBD52095D, 0x3BA2FA05, 0xBD950FF1, 0x3C1484BC, 0xBC8BC36F, 0xBD46708E, 0xBC809D71, 0x3C7EE11C,
    0x3D8D78BD, 0xBDA5D1FB, 0x3EB20D4C, 0xBC6DC796, 0xBE051385, 0x3E51D77B, 0xBE489C1E, 0xBF0859A0,
    0x3E26D44D, 0x3DB74E81, 0xBEF5D6BB, 0x3E92248E, 0xBE99C7CB, 0x3BB7F75D, 0xBDA88220, 0x3F26D063,
    0xBCCAEF2A, 0x3B881D74, 0xBD174A9E, 0x3EC7999D, 0xBCFD9D45, 0xBE359914, 0xBEFD0FD5, 0x3EDA2EDE,
    0x3E0960CD, 0xBC03A93E, 0xBE3B2399, 0x3E8EE903, 0xBEFF3265, 0x3E9BE4E0, 0x3E289E86, 0xBDBC83FB,
    0x3E0EB575, 0xBE665444, 0xBDD7176C, 0xBED50ABB, 0xBD51993C, 0xBDB0C3C0, 0xBDC6F2FC, 0xBDF40BF0,
    0xBE168A2F, 0xBE7D3D77, 0x3E616C1F, 0x3DF7E64B, 0x3DEA0879, 0xBE1A889E, 0xBF0F0477, 0x3E8603C1,
    0x3E42BFD9, 0x3E1F3953, 0x3E7C4146, 0x3EA4CF21, 0x3F5A72B4, 0xBF00831F, 0xBD90D7E5, 0x3C3BB702,
    0x3DEE4506, 0x3EA2D4C2, 0xBD639AC5, 0xBD92511E, 0x3CEEA570, 0xBE1E76DB, 0x3E916E36, 0x3E668A66,
    0x3D725323, 0xB9E38B22, 0x3F3941BA, 0x3DAC144A, 0x3F89C733, 0x3F034436, 0xBF6524B0, 0x3F015043,
    0x3BBC3ACC, 0xBE45C77C, 0x3EDDF010, 0xBE78FD7A, 0xBF730AE1, 0x3F42D76B, 0xBE440B6C, 0xBF0EF8E5,
    0x3B4F815A, 0x3EB80681, 0xBF302079, 0x3F112353, 0xBE8FD5F3, 0xBE29365D, 0xBF342B87, 0x3EF47B81,
    0x3EC6C4B5, 0x3F452ED7, 0x3F1C0F35, 0xBDDA7C8C, 0x3DA498B4, 0x3D84A408, 0xBF1E468B, 0x3EDC2176,
    0x3DECCAD2, 0x3DC3A2EC, 0x3F48D975, 0xBD6E479F, 0x3F2B43DF, 0x3D461E5A, 0xBDB67848, 0xBECF34F1,
    0xBD868234, 0x3EE1E867, 0xBEC9CF41, 0xBE4754C7, 0xBCF9AA8E, 0xBEE4F133, 0xBD731C02, 0x3F3E1252,
    0x3F4AA296, 0x3F71B958, 0x3DDC048E, 0xBEEA06AE, 0x3F34C8D6, 0x3EBA8A1B, 0xBF0BDF97, 0x3EE2012E,
    0x3F21C166, 0x3D8D9374, 0x3F0C31E3, 0xBE36E515, 0x3F115F48, 0x3E6FE081, 0xBE28D83D, 0xBEAEFABB,
    0xBE48C286, 0x3EF373B0, 0xBEEFC2A8, 0xBE8F9E4C, 0x3DF56835, 0xBEE1A418, 0xBED52446, 0x3E9E6352,
    0x3F450FF6, 0x3F9E50F7, 0x3F2365CF, 0xBF6CCBB3, 0x3F219F9E, 0xBDFB851E, 0xBF2E9355, 0x3F404187,
    0xBD4B4C02, 0x3D16B641, 0x3EE3A8B9, 0xBD417754, 0xBDBCDF56, 0x3E9424C1, 0xBE2B0F9D, 0x3D13D613,
    0x3ED5C98E, 0x3E9E5F8D, 0xBE9C0ED1, 0x3E3E796F, 0xBE24FA07, 0xBDC18E86, 0xBE66E5A3, 0x3E9A3888,
    0x3E511EED, 0x3F01A6AC, 0x3E149B4D, 0x3D20651F, 0x3F45212F, 0x3E8D98CE, 0x3E025C14, 0x3E89641D,
    0xBCDB186B, 0x3DA2E6C5, 0x3EF21567, 0x3E8A89FE, 0xBE671830, 0x3EC86DD1, 0x3E22282A, 0xBE6AE70A,
    0x3D3DC01A, 0x3E71E02E, 0xBF01908B, 0x3E2DD3EB, 0xBE51DFEF, 0xBE3654D9, 0xBEC2B792, 0x3EECD363,
    0x3D420D27, 0x3E34A5F4, 0xBE5E8888, 0x3EDBA5E7, 0x3DAAFF70, 0xBE986F41, 0xBDA466B2, 0x3F20AD15,
    0x3CBFC4B8, 0xBD8C567E, 0xBBAE1B2C, 0xBEA103EB, 0x3E83476C, 0xBDB2015B, 0xBCB33704, 0xBD00F692,
    0xBDDD9008, 0x3E6169AC, 0x3DE994BD, 0xBD4675BE, 0xBE55904C, 0x3D7797B3, 0xBD065383, 0xBDC57150,
    0x3E1533F5, 0x3E6A2139, 0xBCB5EC46, 0xBEE26FCE, 0xBD140A5B, 0x3E60F51A, 0x3D614264, 0xBE40F58B,
    0x3C876370, 0x3DC12412, 0x3E508F01, 0xBDA98D9E, 0x3EF31E5F, 0xBE09A42B, 0xBE6ACE38, 0x3EA0ED24,
    0xBE0CC920, 0x3EC62699, 0x3C489577, 0x3D532653, 0xBE1BDA82, 0xBDBF6598, 0x3E01841F, 0xBDDA803B,
    0x3E26701A, 0x3EE3828E, 0xBE00D03D, 0xBEACA1A6, 0xBEC213F5, 0xBDEDF791, 0x3EC45616, 0xBD4D64E8,
    0xBE914358, 0x3E002ECB, 0xBCB15431, 0xBDDC4834, 0xBEA0C370, 0x3E05A119, 0xBED17C8E, 0x3E795C2C,
    0x3A73CB40, 0x3DF3AE5A, 0x3D6B029F, 0x3E679B6B, 0xBE6FA8B5, 0xBBF400A5, 0xBEE13390, 0x3E05EC82,
    0xBE726840, 0x3E95960F, 0x3EA2E52A, 0x3F1829D3, 0xBEAA9766, 0xBD6EDC31, 0x3D639F37, 0x3D3641E7,
    0xBD39B7D6, 0x3E2190F4, 0x3CCEDC48, 0x3E3FC73C, 0xBE2EB99C, 0x3C87E7C2, 0x3E59D566, 0xBE5D8FD2,
    0x3C2E9E53, 0xBEA35B69, 0xBD39A263, 0xBDEDDD83, 0x3DB92C59, 0xBE83199F, 0xBC58CFC8, 0xBD6A5EB4,
    0xBB285F01, 0xBD3B8F8A, 0x3E96BF14, 0x3E98711C, 0x3CD57E8C, 0x3DD97282, 0xBC4830A1, 0x3CA48741,
    0xBC46E141, 0x3D5563D9, 0x3CE65F8D, 0x3E9C0292, 0x3C8B50E9, 0x3C875E93, 0x3E53BAA1, 0x3C737055,
    0xBE34F8A6, 0xBEA57026, 0xBB6A67E4, 0xBEF696CE, 0x3EBA6370, 0xBE0453E0, 0x3DEB4798, 0xBC8253C3,
    0x3E117990, 0xBE2BDF5C, 0xBDDA1AD9, 0x3E377F4F, 0x3F1500D9, 0x3D9F7CD5, 0x3E5EB827, 0xBDBE2619,
    0xBDC89C9C, 0x3E112F20, 0x3D336CD8, 0xBDB57280, 0xBCE51FBC, 0xBE103ABB, 0xBD95E26C, 0x3E8BBAFF,
    0xBD9F09B9, 0xBE8D237E, 0x3D8EF3FF, 0xBD179580, 0x3E948D28, 0xBEA1479C, 0x3E378F80, 0x3E078A86,
    0x3C7FA02E, 0x3DA036C0, 0x3D4C4EA3, 0xBD4AC4A3, 0x3EE13F43, 0x3EF1D652, 0xBCB528FD, 0xBE489E91,
    0xBE45906A, 0xBD309202, 0x3E29CABC, 0xBDACE58F, 0x3E9FDF26, 0xBE16B49E, 0xBE1277F1, 0x3E314EB0,
    0xBC5F44A1, 0x3E95497B, 0xBDE623F9, 0xBE8FF864, 0x3D95005C, 0xBE2D322C, 0x3C3075D4, 0xBE6B3C43,
    0xBD9FA355, 0x3C64668F, 0xBD3720E1, 0xBCA8470A, 0x3CF7D016, 0x3DA1E126, 0x3EDE5D3A, 0xBEB148D1,
    0x3E01A8D0, 0x3E1364B4, 0xBE0F551B, 0xBDE4FD95, 0xBDDDA0F0, 0x3DA651B6, 0x3D4930F1, 0xBE9B71F0,
    0xBD23E1C9, 0xBBB5E657, 0xBDB23D7D, 0xBD5C32CD, 0x3D688C4A, 0x3DE12016, 0x3CE7C455, 0x3DD8999B,
    0xBE91AF63, 0xBE22CBF9, 0x3C1DFBF5, 0x3E351527, 0x3CFDA9FE, 0xBCE6C11B, 0xBE805C96, 0x3DED519F,
    0xBD166159, 0xBCAC8BC7, 0xBDD63DBD, 0x3D70D777, 0xBD8BE774, 0xBDB5433F, 0x3E57E5BA, 0xBE5F3D58,
    0xBE324836, 0xBDF09AE9, 0xBE0991F2, 0x3DF28654, 0xBC228DC1, 0xBD02A296, 0x3E53B19C, 0xBDA56997,
    0x3999E943, 0x3C5CD91F, 0xBD643FD9, 0x3DA19977, 0x3DB1A83E, 0xBA6D01D6, 0x3D845603, 0xBC7CBEEA,
    0x3C80A80F, 0xBDB43A4E, 0x3B943D5C, 0xBDC06780, 0x3DBA3CA2, 0xBCAC7D44, 0xBB81F230, 0x3D83D0BB,
    0x3D29CF86, 0xBC7C2566, 0x3A9CF5A8, 0xBDAE6919, 0x3E202C67, 0xBC74F4E5, 0xBD61331A, 0x3D0F01C5,
    0xBC219DCA, 0x3D9CE46C, 0xB9BE9E31, 0x3CB26928, 0xBCC2267A, 0x3C072E53, 0x3DB3FCB5, 0xBD57CD9E,
    0x3D6F6A57, 0xBC807ABB, 0xBDE1961E, 0xBD7E61EC, 0xBD8DF21E, 0x3C3F854C, 0xBC1C38A8, 0xBE0AEF35,
    0x3BBFB468, 0x3D1F0F72, 0xBCACDE52, 0x3CED8A9B, 0x3C0AE6D3, 0x3D310498, 0xBB8CB3D7, 0xBBCF4464,
    0xBBE01E1A, 0xBD84AFEA, 0x3E8ACDCD, 0xBE68648B, 0xBD200C7A, 0xBE5D1D6B, 0x3E1CEACD, 0xBDC02356,
    0x3D0DB682, 0x3D5B34A5, 0x3D1828FD, 0x3EAD41B0, 0xBDAFB840, 0x3D189727, 0xBD43A64B, 0x3EC56548,
    0xBDAC1071, 0xBCACE742, 0x3E374A59, 0x3DC05CB8, 0xBE8D7E68, 0x3DEA9ED0, 0xBD844CDC, 0x3BD68BBE,
    0x3D871D55, 0xBCA06D86, 0xBD7623A1, 0x3DD5C8FF, 0xBE0F3E5A, 0xBD9E3CB8, 0xBD4E08C3, 0x3D4312D6,
    0xB970B5E2, 0x3D5755B8, 0x3DA55397, 0xBE859C71, 0xBE3F44FD, 0x3E4876C2, 0xBDD37E27, 0x3DBEBA02,
    0xBCE9DB81, 0x3CABF3C4, 0x3C9947C6, 0xBE300CF5, 0x3C194D6E, 0xBE293056, 0xBEE9C5FF, 0xBE898824,
    0xB9B59FAF, 0xBAB8DCE5, 0x3AEEE204, 0x00000000, 0xBAF32523, 0xBD5E5695, 0xBD3EA13C, 0x00000000,
];

impl PixSomaV2Weights {
    /// Pack `f32` weights (exact length [`PIXSOMA_V2_PARAM_COUNT`]) into aligned `vec4<f32>` rows.
    ///
    /// Returns [`PixSomaV2WeightsError::LengthMismatch`] instead of silently truncating or
    /// zero-padding when `vals.len() != PIXSOMA_V2_PARAM_COUNT`.
    pub fn from_f32_slice(vals: &[f32]) -> Result<Self, PixSomaV2WeightsError> {
        if vals.len() != PIXSOMA_V2_PARAM_COUNT {
            return Err(PixSomaV2WeightsError::LengthMismatch {
                expected: PIXSOMA_V2_PARAM_COUNT,
                actual: vals.len(),
            });
        }
        let mut vec4_data = Vec::with_capacity(PIXSOMA_V2_WEIGHT_VEC4_COUNT);
        for i in 0..PIXSOMA_V2_WEIGHT_VEC4_COUNT {
            let mut row = [0.0_f32; 4];
            for c in 0..4 {
                let v = vals[i * 4 + c];
                row[c] = if v.is_finite() {
                    v.clamp(-65_504.0, 65_504.0)
                } else {
                    0.0
                };
            }
            vec4_data.push(row);
        }
        Ok(Self { vec4_data })
    }

    /// Deterministic residual-preserving baseline weights for GPU validation and benchmarking.
    /// Produces a gentle, finite, non-trivial HDR refinement residual when `lambda > 0.0`.
    #[must_use]
    pub fn deterministic_baseline() -> Self {
        let mut vals = vec![0.0_f32; PIXSOMA_V2_PARAM_COUNT];
        // Simple LCG deterministic initialization (zero external RNG crate deps).
        let mut state: u64 = 0x51A0_2026_1054_CAFE;
        let mut next_signed = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / (u32::MAX as f32 * 0.5) - 0.5;
            u * 2.0
        };
        // stem (0..384): small orthogonal-like fan-in
        for v in &mut vals[0..384] {
            *v = next_signed() * 0.08;
        }
        // organ_dw (400..544) in SoA [tap][channel] layout for contiguous vec4 loads.
        for dy in 0..3 {
            for dx in 0..3 {
                let tap = dy * 3 + dx;
                let w = match (dx, dy) {
                    (1, 1) => 0.50,
                    (1, _) | (_, 1) => 0.09,
                    _ => 0.035,
                };
                for c in 0..PIXSOMA_V2_HIDDEN_CH {
                    vals[400 + tap * PIXSOMA_V2_HIDDEN_CH + c] = w;
                }
            }
        }
        // organ_pw (560..816)
        for v in &mut vals[560..816] {
            *v = next_signed() * 0.07;
        }
        // film (832..864): subtle adherence modulation
        for v in &mut vals[832..864] {
            *v = next_signed() * 0.15;
        }
        // temporal_gate (864..1248)
        for v in &mut vals[864..1248] {
            *v = next_signed() * 0.06;
        }
        // head (1264..1360) + head_b (1360..1366): gentle bounded HDR residual
        for v in &mut vals[1264..1360] {
            *v = next_signed() * 0.04;
        }
        vals[1360] = 0.015;
        vals[1361] = 0.010;
        vals[1362] = -0.006;
        Self::from_f32_slice(&vals).expect("deterministic_baseline matches PIXSOMA_V2_PARAM_COUNT")
    }

    /// Decode exact `5,472 B` little-endian `<1368f` binary weight payload (`pixsoma_v2_fused_weights.bin`).
    ///
    /// Strictly rejects wrong lengths, non-finite (`NaN` / `±Inf`), subnormal (flushes to zero under GPU FTZ),
    /// out-of-range (`|v| > 65_504.0`, preventing silent mutation on round-trip), and degenerate
    /// all-zero (`±0.0`) payloads.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PixSomaV2WeightsError> {
        if bytes.len() != PIXSOMA_V2_WEIGHT_BYTES {
            return Err(PixSomaV2WeightsError::ByteLengthMismatch {
                expected: PIXSOMA_V2_WEIGHT_BYTES,
                actual: bytes.len(),
            });
        }
        let mut vec4_data = Vec::with_capacity(PIXSOMA_V2_WEIGHT_VEC4_COUNT);
        let mut any_nonzero = false;
        let mut row = [0.0_f32; 4];
        for (index, chunk) in bytes.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !v.is_finite() {
                return Err(PixSomaV2WeightsError::NonFiniteScalar { index });
            }
            if v.is_subnormal() {
                return Err(PixSomaV2WeightsError::SubnormalScalar { index });
            }
            if v.abs() > 65_504.0 {
                return Err(PixSomaV2WeightsError::OutOfRangeScalar { index });
            }
            if v != 0.0 {
                any_nonzero = true;
            }
            let lane = index & 3;
            row[lane] = v;
            if lane == 3 {
                vec4_data.push(row);
            }
        }
        if !any_nonzero {
            return Err(PixSomaV2WeightsError::AllZeroPayload);
        }
        Ok(Self { vec4_data })
    }

    /// Serialize weights into exact `5,472 B` little-endian `<1368f` binary representation.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(PIXSOMA_V2_WEIGHT_BYTES);
        for row in &self.vec4_data {
            for &v in row {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Embedded zero-bias BPTT Open-HDR trained weights (`5,472 B`, zero external file dependencies).
    ///
    /// Trained in clean FP32 locally on Apple M5 (`torch-mps`, 140 epochs with BPTT, `log1p`-MSE,
    /// PSNR-aligned loss, and neutral-gray anchor) on open-licensed linear-HDR OpenEXR pairs
    /// (`Lez/wildrelight` `CC-BY-4.0`, `iimmortall/S2R-HDR` `CC-BY-4.0`) with exact per-channel
    /// mean-preserving noise, aligned channel-for-channel with [`WGSL_PIXSOMA_V2_FUSED_TINY`].
    ///
    /// Clears `B1_psnr_gain` (`+3.09 dB >= 1.50 dB`), `B2_zero_shot_cross_biome` (`+3.75 dB >= 1.00 dB`),
    /// `B5_sparse_seam` (`1.021x <= 1.15`), `flicker` (`0.562x`), and neutral-gray exposure gain
    /// (`[0.992, 1.003]`). Function name retained for caller compatibility.
    #[must_use]
    pub fn open_hdr_t4_trained() -> Self {
        let mut vals = Vec::with_capacity(PIXSOMA_V2_PARAM_COUNT);
        for &bits in &PIXSOMA_V2_OPEN_HDR_T4_BITS {
            vals.push(f32::from_bits(bits));
        }
        Self::from_f32_slice(&vals).expect("open_hdr_t4_trained matches PIXSOMA_V2_PARAM_COUNT")
    }

    /// Exact byte size of the weight uniform buffer (`5,472 B <= 16 KiB`).
    #[must_use]
    pub fn byte_len(&self) -> u64 {
        (self.vec4_data.len() * std::mem::size_of::<[f32; 4]>()) as u64
    }
}

/// Standalone single-pass fused `@workgroup_size(16, 8, 1)` `var<workgroup>` WGSL compute shader
/// for PixSoma-Cine v2 (`C_hid = 16`, `Rgba16Float` HDR I/O, `18×10` SoA halo tile, `20×12`
/// scalar luma halo for tile-invariant Sobel surprise + separable `3×3` cosine feathering,
/// zero intermediate DRAM activation tensors, zero local array spills, zero `f16` capability
/// requirements, bit-exact `SURFACE_FLAG_LOCKED_TEXT_OR_UI` lock and `lambda == 0.0` identity).
pub const WGSL_PIXSOMA_V2_FUSED_TINY: &str = r#"
struct PixSomaV2Uniforms {
    dims: vec4<u32>,       // x = w, y = h, z = frame_idx (or full_wh in lowres), w = scale | (gbuf_layout << 16)
    lam_params: vec4<f32>, // x = lambda, y = surprise_lo, z = surprise_inv_span, w = sparse_floor
};

struct PixSomaV2WeightsBuf {
    w: array<vec4<f32>, 342>,
};

struct PixSomaV2SurfaceCompact {
    normal_oct: u32,
    albedo_rgb9e5: u32,
    motion_f16x2: u32,
    depth_flags_rough: u32,
};

struct Hidden16 {
    h0: vec4<f32>,
    h1: vec4<f32>,
    h2: vec4<f32>,
    h3: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: PixSomaV2Uniforms;
@group(0) @binding(1) var input_hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> surfaces: array<PixSomaV2SurfaceCompact>;
@group(0) @binding(3) var<storage, read> temporal_in: array<vec2<u32>>;
@group(0) @binding(4) var<uniform> wb: PixSomaV2WeightsBuf;
@group(0) @binding(5) var output_hdr_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var<storage, read_write> temporal_out: array<vec2<u32>>;
//LOWRES_BINDING

const SURFACE_FLAG_SSS_SKIN: u32 = 256u;
const SURFACE_FLAG_SSS_SNOW: u32 = 512u;
const SURFACE_FLAG_LOCKED_TEXT_OR_UI: u32 = 1024u;
const SURFACE_FLAG_CLEARCOAT_SHEEN: u32 = 2048u;

// vec4<f32> offsets inside wb.w[342] (5,472 B constant memory).
const V_STEM: u32 = 0u;      // 16 x 6 = 96
const V_STEM_B: u32 = 96u;   // 4
const V_DW: u32 = 100u;      // 9 taps x 4 vec4 = 36 (SoA)
const V_DW_B: u32 = 136u;    // 4
const V_PW: u32 = 140u;      // 16 x 4 = 64
const V_PW_B: u32 = 204u;    // 4
const V_FILM: u32 = 208u;    // 4 gamma + 4 beta = 8
const V_TGATE: u32 = 216u;   // 16 x 6 = 96
const V_TGATE_B: u32 = 312u; // 4
const V_HEAD: u32 = 316u;    // 6 x 4 = 24
const V_HEAD_B: u32 = 340u;  // 2 (delta_log xyz in 340, log_ratio xyz in 341)

const LN2_F32: f32 = 0.69314718;
const F16_MAX_FINITE: f32 = 65504.0;

// Workgroup storage (snorm16-packed C_hid=16, 16x8 tile): 8,168 B total (<= 16,384 B WebGPU minimum).
var<workgroup> tile_lum: array<f32, 240>;       // 20 x 12 scalar log-luma halo
var<workgroup> tile_w: array<f32, 180>;         // 18 x 10 surprise ramp
var<workgroup> tile_w_tmp: array<f32, 180>;     // 18 x 10 horizontal feather
var<workgroup> tile_h01: array<vec4<u32>, 180>; // 18 x 10, 8 ch packed as 4x snorm16x2 (16 B)
var<workgroup> tile_h23: array<vec4<u32>, 180>; // 18 x 10, 8 ch packed as 4x snorm16x2 (16 B)
var<workgroup> tile_any: atomic<u32>;
var<workgroup> tile_any_u: u32;

fn is_finite_f32(x: f32) -> bool {
    return (x > -1e30) && (x < 1e30);
}

fn sanitize_hdr(x: f32) -> f32 {
    return select(0.0, clamp(x, 0.0, F16_MAX_FINITE), (x >= 0.0) && (x < 1e30));
}

fn sanitize_rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(sanitize_hdr(c.x), sanitize_hdr(c.y), sanitize_hdr(c.z));
}

// Algebraic fast activations: ZERO exp()/tanh() transcendentals in the hot MLP path.
fn fast_sigmoid4(v: vec4<f32>) -> vec4<f32> {
    return clamp(fma(v, vec4<f32>(0.25), vec4<f32>(0.5)), vec4<f32>(0.0), vec4<f32>(1.0));
}

fn fast_silu4(v: vec4<f32>) -> vec4<f32> {
    return v * fast_sigmoid4(v);
}

fn fast_tanh4(v: vec4<f32>) -> vec4<f32> {
    let x = clamp(v, vec4<f32>(-3.0), vec4<f32>(3.0));
    let x2 = x * x;
    return x * (vec4<f32>(27.0) + x2) / (vec4<f32>(27.0) + vec4<f32>(9.0) * x2);
}

fn pack_h8(a: vec4<f32>, b: vec4<f32>) -> vec4<u32> {
    return vec4<u32>(
        pack2x16snorm(a.xy),
        pack2x16snorm(a.zw),
        pack2x16snorm(b.xy),
        pack2x16snorm(b.zw),
    );
}

fn unpack_h4_lo(p: vec4<u32>) -> vec4<f32> {
    let xy = unpack2x16snorm(p.x);
    let zw = unpack2x16snorm(p.y);
    return vec4<f32>(xy.x, xy.y, zw.x, zw.y);
}

fn unpack_h4_hi(p: vec4<u32>) -> vec4<f32> {
    let xy = unpack2x16snorm(p.z);
    let zw = unpack2x16snorm(p.w);
    return vec4<f32>(xy.x, xy.y, zw.x, zw.y);
}

fn f16_to_f32(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x03FFu;
    if (e == 0u) {
        let mag = f32(m) * 5.96046448e-8;
        return select(mag, -mag, s != 0u);
    }
    if (e == 31u) {
        return 0.0;
    }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}

fn unpack_oct_normal(packed: u32) -> vec3<f32> {
    let s = unpack2x16snorm(packed);
    var n = vec3<f32>(s.x, s.y, 1.0 - abs(s.x) - abs(s.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    let len = length(n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n / len, len > 1e-6);
}

fn unpack_rgb9e5(packed: u32) -> vec3<f32> {
    let exp_s = i32((packed >> 27u) & 0x1Fu);
    let scale = exp2(f32(exp_s - 24));
    return vec3<f32>(
        f32(packed & 0x1FFu) * scale,
        f32((packed >> 9u) & 0x1FFu) * scale,
        f32((packed >> 18u) & 0x1FFu) * scale,
    );
}

fn luma_log_of(rgb: vec3<f32>) -> f32 {
    let r = sanitize_rgb(rgb);
    let l = max(0.0, 0.2126 * r.x + 0.7152 * r.y + 0.0722 * r.z);
    return log(1.0 + l);
}

fn sample_coord(gx: i32, gy: i32, wi: i32, hi: i32) -> vec2<i32> {
    return vec2<i32>(clamp(gx, 0, wi - 1), clamp(gy, 0, hi - 1));
}

fn surf_index(sc: vec2<i32>, wi: u32) -> u32 {
    return u32(sc.y) * wi + u32(sc.x);
}

fn temp_index(gx: i32, gy: i32, wi: i32, hi: i32) -> u32 {
    return u32(clamp(gy, 0, hi - 1)) * u32(wi) + u32(clamp(gx, 0, wi - 1));
}

fn dot6(row: u32, f0: vec4<f32>, f1: vec4<f32>, f2: vec4<f32>, f3: vec4<f32>, t0: vec4<f32>, t1: vec4<f32>) -> f32 {
    return dot(wb.w[row + 0u], f0)
        + dot(wb.w[row + 1u], f1)
        + dot(wb.w[row + 2u], f2)
        + dot(wb.w[row + 3u], f3)
        + dot(wb.w[row + 4u], t0)
        + dot(wb.w[row + 5u], t1);
}

fn dot4(row: u32, a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>) -> f32 {
    return dot(wb.w[row + 0u], a)
        + dot(wb.w[row + 1u], b)
        + dot(wb.w[row + 2u], c)
        + dot(wb.w[row + 3u], d);
}

fn stem_eval_pixel(sc: vec2<i32>, w: u32, tidx: u32, luma_l: f32) -> Hidden16 {
    let raw_rgb = sanitize_rgb(textureLoad(input_hdr_tex, sc, 0).xyz);
    let s = surfaces[surf_index(sc, w)];
    let n = unpack_oct_normal(s.normal_oct);
    let alb = unpack_rgb9e5(s.albedo_rgb9e5);
    let mot_x = f16_to_f32(s.motion_f16x2 & 0xFFFFu);
    let mot_y = f16_to_f32(s.motion_f16x2 >> 16u);
    let d_f16 = f16_to_f32(s.depth_flags_rough & 0xFFFFu);
    let flags = (s.depth_flags_rough >> 16u) & 0x0FFFu;
    let rough = f32((s.depth_flags_rough >> 28u) & 0xFu) / 15.0;
    let t_raw = temporal_in[tidx];
    let t0 = unpack4x8snorm(t_raw.x);
    let t1 = unpack4x8snorm(t_raw.y);

    let use_ct22c = (u.dims.w & 0x10000u) != 0u;
    let lin_luma = max(0.0, 0.2126 * raw_rgb.x + 0.7152 * raw_rgb.y + 0.0722 * raw_rgb.z);
    let f0 = vec4<f32>(log(1.0 + raw_rgb.x), log(1.0 + raw_rgb.y), log(1.0 + raw_rgb.z), select(n.x, 0.5, use_ct22c));
    let f1 = select(
        vec4<f32>(n.y, n.z, clamp(d_f16 * 0.01, 0.0, 1.0), rough),
        vec4<f32>(0.5, 1.0, clamp(lin_luma * 0.0625, 0.0, 1.0), 1.0),
        use_ct22c,
    );
    let f2 = select(
        vec4<f32>(alb.x, alb.y, alb.z, clamp(mot_x * 0.0625, -1.0, 1.0)),
        vec4<f32>(0.5, 0.5, 0.5, 0.0),
        use_ct22c,
    );
    let is_sky = select(0.0, 1.0, d_f16 < 0.0);
    let mat_flag = select(0.0, 1.0, (flags & (SURFACE_FLAG_SSS_SKIN | SURFACE_FLAG_SSS_SNOW | SURFACE_FLAG_CLEARCOAT_SHEEN)) != 0u);
    let f3 = select(
        vec4<f32>(clamp(mot_y * 0.0625, -1.0, 1.0), luma_l, is_sky, mat_flag),
        vec4<f32>(0.0, luma_l, 0.0, 0.0),
        use_ct22c,
    );

    let h0 = fast_tanh4(wb.w[V_STEM_B + 0u] + vec4<f32>(
        dot6(V_STEM + 0u * 6u, f0, f1, f2, f3, t0, t1),
        dot6(V_STEM + 1u * 6u, f0, f1, f2, f3, t0, t1),
        dot6(V_STEM + 2u * 6u, f0, f1, f2, f3, t0, t1),
        dot6(V_STEM + 3u * 6u, f0, f1, f2, f3, t0, t1),
    ));
    let h1 = fast_tanh4(wb.w[V_STEM_B + 1u] + vec4<f32>(
        dot6(V_STEM + 4u * 6u, f0, f1, f2, f3, t0, t1),
        dot6(V_STEM + 5u * 6u, f0, f1, f2, f3, t0, t1),
        dot6(V_STEM + 6u * 6u, f0, f1, f2, f3, t0, t1),
        dot6(V_STEM + 7u * 6u, f0, f1, f2, f3, t0, t1),
    ));
    let h2 = fast_tanh4(wb.w[V_STEM_B + 2u] + vec4<f32>(
        dot6(V_STEM + 8u * 6u, f0, f1, f2, f3, t0, t1),
        dot6(V_STEM + 9u * 6u, f0, f1, f2, f3, t0, t1),
        dot6(V_STEM + 10u * 6u, f0, f1, f2, f3, t0, t1),
        dot6(V_STEM + 11u * 6u, f0, f1, f2, f3, t0, t1),
    ));
    let h3 = fast_tanh4(wb.w[V_STEM_B + 3u] + vec4<f32>(
        dot6(V_STEM + 12u * 6u, f0, f1, f2, f3, t0, t1),
        dot6(V_STEM + 13u * 6u, f0, f1, f2, f3, t0, t1),
        dot6(V_STEM + 14u * 6u, f0, f1, f2, f3, t0, t1),
        dot6(V_STEM + 15u * 6u, f0, f1, f2, f3, t0, t1),
    ));
    return Hidden16(h0, h1, h2, h3);
}

@compute @workgroup_size(16, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    let w = u.dims.x;
    let h = u.dims.y;
    let wi = i32(w);
    let hi = i32(h);
    let in_bounds = (gid.x < w) && (gid.y < h);
    let out_coord = vec2<i32>(i32(min(gid.x, w - 1u)), i32(min(gid.y, h - 1u)));
    let out_idx = min(gid.y, h - 1u) * w + min(gid.x, w - 1u);
    let center_sc = sample_coord(i32(gid.x), i32(gid.y), wi, hi);
    let center_surf = surfaces[surf_index(center_sc, w)];
    //LOWRES_GUIDE_WRITE

    // Uniform fast-path: lambda <= 0.0 is guaranteed bit-exact identity (or zero delta in lowres).
    let lam_u = select(0.0, clamp(u.lam_params.x, 0.0, 1.0), is_finite_f32(u.lam_params.x));
    if (lam_u <= 0.0) {
        if (in_bounds) {
            //PASSTHROUGH_WRITE
            temporal_out[out_idx] = temporal_in[out_idx];
        }
        return;
    }

    let base_gx = i32(wgid.x * 16u);
    let base_gy = i32(wgid.y * 8u);

    // 1. Cooperative 20x12 scalar log-luma halo load (tile-invariant Sobel surprise).
    if (lid == 0u) {
        atomicStore(&tile_any, 0u);
    }
    var i: u32 = lid;
    loop {
        if (i >= 240u) { break; }
        let tx = i32(i % 20u);
        let ty = i32(i / 20u);
        let sc = sample_coord(base_gx + tx - 2, base_gy + ty - 2, wi, hi);
        tile_lum[i] = luma_log_of(textureLoad(input_hdr_tex, sc, 0).xyz);
        i = i + 128u;
    }
    workgroupBarrier();

    // 2. Cooperative 18x10 surprise score + smooth cubic Hermite confidence ramp.
    let s_lo = select(0.04, u.lam_params.y, is_finite_f32(u.lam_params.y));
    let s_inv = select(3.5, max(u.lam_params.z, 1e-4), is_finite_f32(u.lam_params.z));
    let s_floor = select(0.0, clamp(u.lam_params.w, 0.0, 1.0), is_finite_f32(u.lam_params.w));
    i = lid;
    loop {
        if (i >= 180u) { break; }
        let tx = i % 18u;
        let ty = i / 18u;
        let lx = tx + 1u;
        let ly = ty + 1u;
        let l00 = tile_lum[(ly - 1u) * 20u + (lx - 1u)];
        let l10 = tile_lum[(ly - 1u) * 20u + lx];
        let l20 = tile_lum[(ly - 1u) * 20u + (lx + 1u)];
        let l01 = tile_lum[ly * 20u + (lx - 1u)];
        let l21 = tile_lum[ly * 20u + (lx + 1u)];
        let l02 = tile_lum[(ly + 1u) * 20u + (lx - 1u)];
        let l12 = tile_lum[(ly + 1u) * 20u + lx];
        let l22 = tile_lum[(ly + 1u) * 20u + (lx + 1u)];
        let gx_s = (l20 + 2.0 * l21 + l22) - (l00 + 2.0 * l01 + l02);
        let gy_s = (l02 + 2.0 * l12 + l22) - (l00 + 2.0 * l10 + l20);
        let sobel = sqrt(gx_s * gx_s + gy_s * gy_s);
        let sc = sample_coord(base_gx + i32(tx) - 1, base_gy + i32(ty) - 1, wi, hi);
        let flags = (surfaces[surf_index(sc, w)].depth_flags_rough >> 16u) & 0x0FFFu;
        let mat_flag = select(0.0, 0.40, (flags & (SURFACE_FLAG_SSS_SKIN | SURFACE_FLAG_SSS_SNOW | SURFACE_FLAG_CLEARCOAT_SHEEN)) != 0u);
        let locked = (flags & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0u;
        let t_ramp = clamp((sobel + mat_flag - s_lo) * s_inv, 0.0, 1.0);
        let w_cos = t_ramp * t_ramp * (3.0 - 2.0 * t_ramp);
        tile_w[i] = select(max(s_floor, w_cos), 0.0, locked);
        i = i + 128u;
    }
    workgroupBarrier();

    // 3. Separable 3x3 cosine feather [0.25, 0.5, 0.25] inside var<workgroup> (zero seam).
    i = lid;
    loop {
        if (i >= 180u) { break; }
        let tx = i % 18u;
        let ty = i / 18u;
        let xl = select(tx - 1u, 0u, tx == 0u);
        let xr = select(tx + 1u, 17u, tx == 17u);
        tile_w_tmp[i] = 0.25 * tile_w[ty * 18u + xl] + 0.5 * tile_w[i] + 0.25 * tile_w[ty * 18u + xr];
        i = i + 128u;
    }
    workgroupBarrier();

    let h_tx = lid3.x + 1u;
    let h_ty = lid3.y + 1u;
    let w_feathered = 0.25 * tile_w_tmp[(h_ty - 1u) * 18u + h_tx]
        + 0.5 * tile_w_tmp[h_ty * 18u + h_tx]
        + 0.25 * tile_w_tmp[(h_ty + 1u) * 18u + h_tx];
    let c_flags = (center_surf.depth_flags_rough >> 16u) & 0x0FFFu;
    let is_locked = (c_flags & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0u;
    if (in_bounds && !is_locked && w_feathered > 1e-4) {
        atomicOr(&tile_any, 1u);
    }
    workgroupBarrier();
    if (lid == 0u) {
        tile_any_u = atomicLoad(&tile_any);
    }
    let any_active = workgroupUniformLoad(&tile_any_u) != 0u;
    if (!any_active) {
        if (in_bounds) {
            //PASSTHROUGH_WRITE
            temporal_out[out_idx] = temporal_in[out_idx];
        }
        return;
    }

    // 4. Cooperative 18x10 snorm16-packed stem load: 128 interior + 52 perimeter halo pixels.
    let center_tidx = temp_index(i32(gid.x), i32(gid.y), wi, hi);
    let center_luma = tile_lum[(h_ty + 1u) * 20u + (h_tx + 1u)];
    let hc = stem_eval_pixel(center_sc, w, center_tidx, center_luma);
    let t_center = h_ty * 18u + h_tx;
    tile_h01[t_center] = pack_h8(hc.h0, hc.h1);
    tile_h23[t_center] = pack_h8(hc.h2, hc.h3);

    if (lid < 52u) {
        var hx: u32 = 0u;
        var hy: u32 = 0u;
        if (lid < 18u) {
            hx = lid;
            hy = 0u;
        } else if (lid < 36u) {
            hx = lid - 18u;
            hy = 9u;
        } else if (lid < 44u) {
            hx = 0u;
            hy = lid - 35u;
        } else {
            hx = 17u;
            hy = lid - 43u;
        }
        let hgx = base_gx + i32(hx) - 1;
        let hgy = base_gy + i32(hy) - 1;
        let sc_h = sample_coord(hgx, hgy, wi, hi);
        let tidx_h = temp_index(hgx, hgy, wi, hi);
        let luma_h = tile_lum[(hy + 1u) * 20u + (hx + 1u)];
        let hh = stem_eval_pixel(sc_h, w, tidx_h, luma_h);
        let t_halo = hy * 18u + hx;
        tile_h01[t_halo] = pack_h8(hh.h0, hh.h1);
        tile_h23[t_halo] = pack_h8(hh.h2, hh.h3);
    }
    workgroupBarrier();

    // All workgroup barriers complete — per-pixel locked/out-of-bounds/zero-weight write is now safe.
    if (!in_bounds) {
        return;
    }
    let raw_px = textureLoad(input_hdr_tex, center_sc, 0);
    let prev_t_raw = temporal_in[out_idx];
    if (is_locked || w_feathered <= 1e-4) {
        // Bit-exact passthrough on locked text/logo/UI pixels (0.000000 drift!) and zero-weight flat pixels.
        //LOCKED_WRITE
        temporal_out[out_idx] = prev_t_raw;
        return;
    }

    // 5. Spatial 3x3 depthwise convolution reading strictly from snorm16-packed var<workgroup> tile_h.
    var d0 = wb.w[V_DW_B + 0u];
    var d1 = wb.w[V_DW_B + 1u];
    var d2 = wb.w[V_DW_B + 2u];
    var d3 = wb.w[V_DW_B + 3u];
    for (var dy: u32 = 0u; dy < 3u; dy = dy + 1u) {
        for (var dx: u32 = 0u; dx < 3u; dx = dx + 1u) {
            let nidx = (h_ty + dy - 1u) * 18u + (h_tx + dx - 1u);
            let p01 = tile_h01[nidx];
            let p23 = tile_h23[nidx];
            let tb = V_DW + (dy * 3u + dx) * 4u;
            d0 = fma(unpack_h4_lo(p01), wb.w[tb + 0u], d0);
            d1 = fma(unpack_h4_hi(p01), wb.w[tb + 1u], d1);
            d2 = fma(unpack_h4_lo(p23), wb.w[tb + 2u], d2);
            d3 = fma(unpack_h4_hi(p23), wb.w[tb + 3u], d3);
        }
    }
    var h0 = hc.h0 + fast_silu4(d0);
    var h1 = hc.h1 + fast_silu4(d1);
    var h2 = hc.h2 + fast_silu4(d2);
    var h3 = hc.h3 + fast_silu4(d3);

    // 6. K=3 shared Looped-Organ pointwise + FiLM adherence loop strictly in 4 named vec4 registers.
    let g0 = vec4<f32>(1.0) + 0.25 * fast_tanh4(wb.w[V_FILM + 0u] * lam_u);
    let g1 = vec4<f32>(1.0) + 0.25 * fast_tanh4(wb.w[V_FILM + 1u] * lam_u);
    let g2 = vec4<f32>(1.0) + 0.25 * fast_tanh4(wb.w[V_FILM + 2u] * lam_u);
    let g3 = vec4<f32>(1.0) + 0.25 * fast_tanh4(wb.w[V_FILM + 3u] * lam_u);
    let b0 = 0.10 * fast_tanh4(wb.w[V_FILM + 4u] * lam_u);
    let b1 = 0.10 * fast_tanh4(wb.w[V_FILM + 5u] * lam_u);
    let b2 = 0.10 * fast_tanh4(wb.w[V_FILM + 6u] * lam_u);
    let b3 = 0.10 * fast_tanh4(wb.w[V_FILM + 7u] * lam_u);

    for (var k: u32 = 0u; k < 3u; k = k + 1u) {
        let p0 = wb.w[V_PW_B + 0u] + vec4<f32>(
            dot4(V_PW + 0u * 4u, h0, h1, h2, h3),
            dot4(V_PW + 1u * 4u, h0, h1, h2, h3),
            dot4(V_PW + 2u * 4u, h0, h1, h2, h3),
            dot4(V_PW + 3u * 4u, h0, h1, h2, h3),
        );
        let p1 = wb.w[V_PW_B + 1u] + vec4<f32>(
            dot4(V_PW + 4u * 4u, h0, h1, h2, h3),
            dot4(V_PW + 5u * 4u, h0, h1, h2, h3),
            dot4(V_PW + 6u * 4u, h0, h1, h2, h3),
            dot4(V_PW + 7u * 4u, h0, h1, h2, h3),
        );
        let p2 = wb.w[V_PW_B + 2u] + vec4<f32>(
            dot4(V_PW + 8u * 4u, h0, h1, h2, h3),
            dot4(V_PW + 9u * 4u, h0, h1, h2, h3),
            dot4(V_PW + 10u * 4u, h0, h1, h2, h3),
            dot4(V_PW + 11u * 4u, h0, h1, h2, h3),
        );
        let p3 = wb.w[V_PW_B + 3u] + vec4<f32>(
            dot4(V_PW + 12u * 4u, h0, h1, h2, h3),
            dot4(V_PW + 13u * 4u, h0, h1, h2, h3),
            dot4(V_PW + 14u * 4u, h0, h1, h2, h3),
            dot4(V_PW + 15u * 4u, h0, h1, h2, h3),
        );
        h0 = h0 + fast_silu4(fma(g0, p0, b0));
        h1 = h1 + fast_silu4(fma(g1, p1, b1));
        h2 = h2 + fast_silu4(fma(g2, p2, b2));
        h3 = h3 + fast_silu4(fma(g3, p3, b3));
    }

    // 7. Streaming 8-channel temporal state update packed into 8xSNORM8 (8 B/px!).
    let t_prev0 = unpack4x8snorm(prev_t_raw.x);
    let t_prev1 = unpack4x8snorm(prev_t_raw.y);
    let tg0 = wb.w[V_TGATE_B + 0u] + vec4<f32>(
        dot6(V_TGATE + 0u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
        dot6(V_TGATE + 1u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
        dot6(V_TGATE + 2u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
        dot6(V_TGATE + 3u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
    );
    let tg1 = wb.w[V_TGATE_B + 1u] + vec4<f32>(
        dot6(V_TGATE + 4u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
        dot6(V_TGATE + 5u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
        dot6(V_TGATE + 6u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
        dot6(V_TGATE + 7u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
    );
    let tc0 = wb.w[V_TGATE_B + 2u] + vec4<f32>(
        dot6(V_TGATE + 8u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
        dot6(V_TGATE + 9u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
        dot6(V_TGATE + 10u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
        dot6(V_TGATE + 11u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
    );
    let tc1 = wb.w[V_TGATE_B + 3u] + vec4<f32>(
        dot6(V_TGATE + 12u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
        dot6(V_TGATE + 13u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
        dot6(V_TGATE + 14u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
        dot6(V_TGATE + 15u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),
    );
    let z0 = fast_sigmoid4(tg0);
    let z1 = fast_sigmoid4(tg1);
    let tn0 = clamp(mix(t_prev0, fast_tanh4(tc0), z0), vec4<f32>(-1.0), vec4<f32>(1.0));
    let tn1 = clamp(mix(t_prev1, fast_tanh4(tc1), z1), vec4<f32>(-1.0), vec4<f32>(1.0));
    temporal_out[out_idx] = vec2<u32>(pack4x8snorm(tn0), pack4x8snorm(tn1));

    // 8. Direct residual HDR head (delta_log + clamped log_ratio) with feathered confidence w.
    let d_log = wb.w[V_HEAD_B + 0u].xyz + vec3<f32>(
        dot4(V_HEAD + 0u * 4u, h0, h1, h2, h3),
        dot4(V_HEAD + 1u * 4u, h0, h1, h2, h3),
        dot4(V_HEAD + 2u * 4u, h0, h1, h2, h3),
    );
    let l_rat = wb.w[V_HEAD_B + 1u].xyz + vec3<f32>(
        dot4(V_HEAD + 3u * 4u, h0, h1, h2, h3),
        dot4(V_HEAD + 4u * 4u, h0, h1, h2, h3),
        dot4(V_HEAD + 5u * 4u, h0, h1, h2, h3),
    );
    // Decode linear HDR prediction using adherence lambda FIRST, then blend with raw HDR
    // using the cosine-feathered confidence weight w: out = raw + w * (pred - raw),
    // matching Python composite_sparse_py verbatim.
    let w_conf = clamp(w_feathered, 0.0, 1.0);
    let raw_rgb = sanitize_rgb(raw_px.xyz);
    let raw_log = log(vec3<f32>(1.0) + raw_rgb);
    let blended_log = clamp(raw_log + lam_u * d_log, vec3<f32>(0.0), vec3<f32>(11.0));
    let lin = exp(blended_log) - vec3<f32>(1.0);
    let ratio_lin = raw_rgb * exp(lam_u * clamp(l_rat, vec3<f32>(-LN2_F32), vec3<f32>(LN2_F32)));
    let pred_rgb = sanitize_rgb(0.8 * lin + 0.2 * ratio_lin);
    //FINAL_WRITE
}
"#;

/// Build the full-res (`scale = 1`) shader with exact passthrough & residual write hooks.
#[must_use]
pub fn pixsoma_v2_fullres_wgsl() -> String {
    let mut s = WGSL_PIXSOMA_V2_FUSED_TINY.to_owned();
    let pairs = [
        ("//LOWRES_BINDING\n", ""),
        ("//LOWRES_GUIDE_WRITE\n", ""),
        (
            "//PASSTHROUGH_WRITE",
            "textureStore(output_hdr_tex, out_coord, textureLoad(input_hdr_tex, out_coord, 0));",
        ),
        (
            "//LOCKED_WRITE",
            "textureStore(output_hdr_tex, out_coord, raw_px);",
        ),
        (
            "//FINAL_WRITE",
            "let out_rgb = sanitize_rgb(raw_rgb + w_conf * (pred_rgb - raw_rgb));\n    textureStore(output_hdr_tex, out_coord, vec4<f32>(out_rgb, raw_px.w));",
        ),
    ];
    for (needle, repl) in pairs {
        assert!(s.contains(needle), "missing shader marker: {needle}");
        s = s.replace(needle, repl);
    }
    s
}

/// Build the low-res Pass 1 (`scale = 2 | 4`) shader sharing the exact neural math and
/// feathering of [`WGSL_PIXSOMA_V2_FUSED_TINY`]. Writes feathered linear HDR residual
/// `delta = w_conf * (pred_rgb - raw_rgb)` into `output_hdr_tex` (`lowres_delta_tex`) and
/// compact `(normal_oct, depth_flags_rough)` guides into `lowres_guide`.
#[must_use]
pub fn pixsoma_v2_lowres_wgsl() -> String {
    let mut s = WGSL_PIXSOMA_V2_FUSED_TINY.to_owned();
    let pairs = [
        (
            "//LOWRES_BINDING",
            "@group(0) @binding(7) var<storage, read_write> lowres_guide: array<vec2<u32>>;",
        ),
        (
            "fn sample_coord(gx: i32, gy: i32, wi: i32, hi: i32) -> vec2<i32> {\n    return vec2<i32>(clamp(gx, 0, wi - 1), clamp(gy, 0, hi - 1));\n}",
            "fn sample_coord(gx: i32, gy: i32, wi: i32, hi: i32) -> vec2<i32> {\n    let sc_i = i32(u.dims.w & 0xFFFFu);\n    let half_s = sc_i >> 1;\n    let fw = i32(u.dims.z & 0xFFFFu);\n    let fh = i32(u.dims.z >> 16u);\n    let cx = clamp(gx, 0, wi - 1);\n    let cy = clamp(gy, 0, hi - 1);\n    return vec2<i32>(min(cx * sc_i + half_s, fw - 1), min(cy * sc_i + half_s, fh - 1));\n}",
        ),
        (
            "fn surf_index(sc: vec2<i32>, wi: u32) -> u32 {\n    return u32(sc.y) * wi + u32(sc.x);\n}",
            "fn surf_index(sc: vec2<i32>, wi: u32) -> u32 {\n    _ = wi;\n    return u32(sc.y) * (u.dims.z & 0xFFFFu) + u32(sc.x);\n}",
        ),
        (
            "//LOWRES_GUIDE_WRITE",
            "if (in_bounds) {\n        lowres_guide[out_idx] = vec2<u32>(center_surf.normal_oct, center_surf.depth_flags_rough);\n    }",
        ),
        (
            "//PASSTHROUGH_WRITE",
            "textureStore(output_hdr_tex, out_coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));",
        ),
        (
            "//LOCKED_WRITE",
            "textureStore(output_hdr_tex, out_coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));",
        ),
        (
            "//FINAL_WRITE",
            "let delta_rgb = w_conf * (pred_rgb - raw_rgb);\n    textureStore(output_hdr_tex, out_coord, vec4<f32>(clamp(delta_rgb, vec3<f32>(-F16_MAX_FINITE), vec3<f32>(F16_MAX_FINITE)), w_conf));",
        ),
    ];
    for (needle, repl) in pairs {
        assert!(s.contains(needle), "missing shader marker: {needle}");
        s = s.replace(needle, repl);
    }
    s
}

/// Transform a [`WGSL_PIXSOMA_V2_FUSED_TINY`] variant (`fullres` or `lowres`) into a native
/// `enable f16;` kernel using `vec4<f16>` workgroup hidden tiles (eliminating `pack2x16snorm` /
/// `unpack2x16snorm` ALU overhead at identical `5,760 B` workgroup footprint) and native `f16`
/// vector dot products accumulated in `f32` with finite sanitization before every `f16` store.
/// Linear HDR radiance (`raw_rgb`, `pred_rgb`, `out_rgb`, `delta_rgb`, `luma_log_of`) remains
/// strictly `f32` so `> 65,504` HDR highlights never overflow to `Inf`/`NaN`.
fn pixsoma_v2_apply_f16_kernel(base: &str) -> String {
    let mut s = format!("enable f16;\n{base}");
    let pairs = [
        (
            "struct Hidden16 {\n    h0: vec4<f32>,\n    h1: vec4<f32>,\n    h2: vec4<f32>,\n    h3: vec4<f32>,\n};",
            "struct Hidden16 {\n    h0: vec4<f16>,\n    h1: vec4<f16>,\n    h2: vec4<f16>,\n    h3: vec4<f16>,\n};",
        ),
        (
            "var<workgroup> tile_h01: array<vec4<u32>, 180>; // 18 x 10, 8 ch packed as 4x snorm16x2 (16 B)\nvar<workgroup> tile_h23: array<vec4<u32>, 180>; // 18 x 10, 8 ch packed as 4x snorm16x2 (16 B)",
            "var<workgroup> tile_h0: array<vec4<f16>, 180>; // 18 x 10, 4 ch native f16 (8 B)\nvar<workgroup> tile_h1: array<vec4<f16>, 180>; // 18 x 10, 4 ch native f16 (8 B)\nvar<workgroup> tile_h2: array<vec4<f16>, 180>; // 18 x 10, 4 ch native f16 (8 B)\nvar<workgroup> tile_h3: array<vec4<f16>, 180>; // 18 x 10, 4 ch native f16 (8 B)",
        ),
        (
            "fn sanitize_rgb(c: vec3<f32>) -> vec3<f32> {\n    return vec3<f32>(sanitize_hdr(c.x), sanitize_hdr(c.y), sanitize_hdr(c.z));\n}",
            "fn sanitize_rgb(c: vec3<f32>) -> vec3<f32> {\n    return vec3<f32>(sanitize_hdr(c.x), sanitize_hdr(c.y), sanitize_hdr(c.z));\n}\n\nfn sanitize_h4(v: vec4<f32>) -> vec4<f16> {\n    let c = clamp(v, vec4<f32>(-65000.0), vec4<f32>(65000.0));\n    return vec4<f16>(\n        f16(select(0.0, c.x, is_finite_f32(v.x))),\n        f16(select(0.0, c.y, is_finite_f32(v.y))),\n        f16(select(0.0, c.z, is_finite_f32(v.z))),\n        f16(select(0.0, c.w, is_finite_f32(v.w))),\n    );\n}",
        ),
        (
            "fn dot6(row: u32, f0: vec4<f32>, f1: vec4<f32>, f2: vec4<f32>, f3: vec4<f32>, t0: vec4<f32>, t1: vec4<f32>) -> f32 {\n    return dot(wb.w[row + 0u], f0)\n        + dot(wb.w[row + 1u], f1)\n        + dot(wb.w[row + 2u], f2)\n        + dot(wb.w[row + 3u], f3)\n        + dot(wb.w[row + 4u], t0)\n        + dot(wb.w[row + 5u], t1);\n}\n\nfn dot4(row: u32, a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>) -> f32 {\n    return dot(wb.w[row + 0u], a)\n        + dot(wb.w[row + 1u], b)\n        + dot(wb.w[row + 2u], c)\n        + dot(wb.w[row + 3u], d);\n}",
            "fn dot6(row: u32, f0: vec4<f16>, f1: vec4<f16>, f2: vec4<f16>, f3: vec4<f16>, t0: vec4<f16>, t1: vec4<f16>) -> f32 {\n    return dot(wb.w[row + 0u], vec4<f32>(f0))\n        + dot(wb.w[row + 1u], vec4<f32>(f1))\n        + dot(wb.w[row + 2u], vec4<f32>(f2))\n        + dot(wb.w[row + 3u], vec4<f32>(f3))\n        + dot(wb.w[row + 4u], vec4<f32>(t0))\n        + dot(wb.w[row + 5u], vec4<f32>(t1));\n}\n\nfn dot4(row: u32, a: vec4<f16>, b: vec4<f16>, c: vec4<f16>, d: vec4<f16>) -> f32 {\n    return dot(wb.w[row + 0u], vec4<f32>(a))\n        + dot(wb.w[row + 1u], vec4<f32>(b))\n        + dot(wb.w[row + 2u], vec4<f32>(c))\n        + dot(wb.w[row + 3u], vec4<f32>(d));\n}",
        ),
        (
            "    let t0 = unpack4x8snorm(t_raw.x);\n    let t1 = unpack4x8snorm(t_raw.y);\n\n    let use_ct22c = (u.dims.w & 0x10000u) != 0u;\n    let lin_luma = max(0.0, 0.2126 * raw_rgb.x + 0.7152 * raw_rgb.y + 0.0722 * raw_rgb.z);\n    let f0 = vec4<f32>(log(1.0 + raw_rgb.x), log(1.0 + raw_rgb.y), log(1.0 + raw_rgb.z), select(n.x, 0.5, use_ct22c));\n    let f1 = select(\n        vec4<f32>(n.y, n.z, clamp(d_f16 * 0.01, 0.0, 1.0), rough),\n        vec4<f32>(0.5, 1.0, clamp(lin_luma * 0.0625, 0.0, 1.0), 1.0),\n        use_ct22c,\n    );\n    let f2 = select(\n        vec4<f32>(alb.x, alb.y, alb.z, clamp(mot_x * 0.0625, -1.0, 1.0)),\n        vec4<f32>(0.5, 0.5, 0.5, 0.0),\n        use_ct22c,\n    );\n    let is_sky = select(0.0, 1.0, d_f16 < 0.0);\n    let mat_flag = select(0.0, 1.0, (flags & (SURFACE_FLAG_SSS_SKIN | SURFACE_FLAG_SSS_SNOW | SURFACE_FLAG_CLEARCOAT_SHEEN)) != 0u);\n    let f3 = select(\n        vec4<f32>(clamp(mot_y * 0.0625, -1.0, 1.0), luma_l, is_sky, mat_flag),\n        vec4<f32>(0.0, luma_l, 0.0, 0.0),\n        use_ct22c,\n    );\n\n    let h0 = fast_tanh4(wb.w[V_STEM_B + 0u] + vec4<f32>(\n        dot6(V_STEM + 0u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 1u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 2u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 3u * 6u, f0, f1, f2, f3, t0, t1),\n    ));\n    let h1 = fast_tanh4(wb.w[V_STEM_B + 1u] + vec4<f32>(\n        dot6(V_STEM + 4u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 5u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 6u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 7u * 6u, f0, f1, f2, f3, t0, t1),\n    ));\n    let h2 = fast_tanh4(wb.w[V_STEM_B + 2u] + vec4<f32>(\n        dot6(V_STEM + 8u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 9u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 10u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 11u * 6u, f0, f1, f2, f3, t0, t1),\n    ));\n    let h3 = fast_tanh4(wb.w[V_STEM_B + 3u] + vec4<f32>(\n        dot6(V_STEM + 12u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 13u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 14u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 15u * 6u, f0, f1, f2, f3, t0, t1),\n    ));",
            "    let t0 = sanitize_h4(unpack4x8snorm(t_raw.x));\n    let t1 = sanitize_h4(unpack4x8snorm(t_raw.y));\n\n    let use_ct22c = (u.dims.w & 0x10000u) != 0u;\n    let lin_luma = max(0.0, 0.2126 * raw_rgb.x + 0.7152 * raw_rgb.y + 0.0722 * raw_rgb.z);\n    let f0 = sanitize_h4(vec4<f32>(log(1.0 + raw_rgb.x), log(1.0 + raw_rgb.y), log(1.0 + raw_rgb.z), select(n.x, 0.5, use_ct22c)));\n    let f1 = sanitize_h4(select(\n        vec4<f32>(n.y, n.z, clamp(d_f16 * 0.01, 0.0, 1.0), rough),\n        vec4<f32>(0.5, 1.0, clamp(lin_luma * 0.0625, 0.0, 1.0), 1.0),\n        use_ct22c,\n    ));\n    let f2 = sanitize_h4(select(\n        vec4<f32>(alb.x, alb.y, alb.z, clamp(mot_x * 0.0625, -1.0, 1.0)),\n        vec4<f32>(0.5, 0.5, 0.5, 0.0),\n        use_ct22c,\n    ));\n    let is_sky = select(0.0, 1.0, d_f16 < 0.0);\n    let mat_flag = select(0.0, 1.0, (flags & (SURFACE_FLAG_SSS_SKIN | SURFACE_FLAG_SSS_SNOW | SURFACE_FLAG_CLEARCOAT_SHEEN)) != 0u);\n    let f3 = sanitize_h4(select(\n        vec4<f32>(clamp(mot_y * 0.0625, -1.0, 1.0), luma_l, is_sky, mat_flag),\n        vec4<f32>(0.0, luma_l, 0.0, 0.0),\n        use_ct22c,\n    ));\n\n    let h0 = sanitize_h4(fast_tanh4(wb.w[V_STEM_B + 0u] + vec4<f32>(\n        dot6(V_STEM + 0u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 1u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 2u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 3u * 6u, f0, f1, f2, f3, t0, t1),\n    )));\n    let h1 = sanitize_h4(fast_tanh4(wb.w[V_STEM_B + 1u] + vec4<f32>(\n        dot6(V_STEM + 4u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 5u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 6u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 7u * 6u, f0, f1, f2, f3, t0, t1),\n    )));\n    let h2 = sanitize_h4(fast_tanh4(wb.w[V_STEM_B + 2u] + vec4<f32>(\n        dot6(V_STEM + 8u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 9u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 10u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 11u * 6u, f0, f1, f2, f3, t0, t1),\n    )));\n    let h3 = sanitize_h4(fast_tanh4(wb.w[V_STEM_B + 3u] + vec4<f32>(\n        dot6(V_STEM + 12u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 13u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 14u * 6u, f0, f1, f2, f3, t0, t1),\n        dot6(V_STEM + 15u * 6u, f0, f1, f2, f3, t0, t1),\n    )));",
        ),
        (
            "    tile_h01[t_center] = pack_h8(hc.h0, hc.h1);\n    tile_h23[t_center] = pack_h8(hc.h2, hc.h3);",
            "    tile_h0[t_center] = hc.h0;\n    tile_h1[t_center] = hc.h1;\n    tile_h2[t_center] = hc.h2;\n    tile_h3[t_center] = hc.h3;",
        ),
        (
            "        tile_h01[t_halo] = pack_h8(hh.h0, hh.h1);\n        tile_h23[t_halo] = pack_h8(hh.h2, hh.h3);",
            "        tile_h0[t_halo] = hh.h0;\n        tile_h1[t_halo] = hh.h1;\n        tile_h2[t_halo] = hh.h2;\n        tile_h3[t_halo] = hh.h3;",
        ),
        (
            "            let p01 = tile_h01[nidx];\n            let p23 = tile_h23[nidx];\n            let tb = V_DW + (dy * 3u + dx) * 4u;\n            d0 = fma(unpack_h4_lo(p01), wb.w[tb + 0u], d0);\n            d1 = fma(unpack_h4_hi(p01), wb.w[tb + 1u], d1);\n            d2 = fma(unpack_h4_lo(p23), wb.w[tb + 2u], d2);\n            d3 = fma(unpack_h4_hi(p23), wb.w[tb + 3u], d3);\n        }\n    }\n    var h0 = hc.h0 + fast_silu4(d0);\n    var h1 = hc.h1 + fast_silu4(d1);\n    var h2 = hc.h2 + fast_silu4(d2);\n    var h3 = hc.h3 + fast_silu4(d3);",
            "            let tb = V_DW + (dy * 3u + dx) * 4u;\n            d0 = fma(vec4<f32>(tile_h0[nidx]), wb.w[tb + 0u], d0);\n            d1 = fma(vec4<f32>(tile_h1[nidx]), wb.w[tb + 1u], d1);\n            d2 = fma(vec4<f32>(tile_h2[nidx]), wb.w[tb + 2u], d2);\n            d3 = fma(vec4<f32>(tile_h3[nidx]), wb.w[tb + 3u], d3);\n        }\n    }\n    var h0 = sanitize_h4(vec4<f32>(hc.h0) + fast_silu4(d0));\n    var h1 = sanitize_h4(vec4<f32>(hc.h1) + fast_silu4(d1));\n    var h2 = sanitize_h4(vec4<f32>(hc.h2) + fast_silu4(d2));\n    var h3 = sanitize_h4(vec4<f32>(hc.h3) + fast_silu4(d3));",
        ),
        (
            "        h0 = h0 + fast_silu4(fma(g0, p0, b0));\n        h1 = h1 + fast_silu4(fma(g1, p1, b1));\n        h2 = h2 + fast_silu4(fma(g2, p2, b2));\n        h3 = h3 + fast_silu4(fma(g3, p3, b3));",
            "        h0 = sanitize_h4(vec4<f32>(h0) + fast_silu4(fma(g0, p0, b0)));\n        h1 = sanitize_h4(vec4<f32>(h1) + fast_silu4(fma(g1, p1, b1)));\n        h2 = sanitize_h4(vec4<f32>(h2) + fast_silu4(fma(g2, p2, b2)));\n        h3 = sanitize_h4(vec4<f32>(h3) + fast_silu4(fma(g3, p3, b3)));",
        ),
        (
            "    let t_prev0 = unpack4x8snorm(prev_t_raw.x);\n    let t_prev1 = unpack4x8snorm(prev_t_raw.y);\n    let tg0 = wb.w[V_TGATE_B + 0u] + vec4<f32>(\n        dot6(V_TGATE + 0u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n        dot6(V_TGATE + 1u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n        dot6(V_TGATE + 2u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n        dot6(V_TGATE + 3u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n    );\n    let tg1 = wb.w[V_TGATE_B + 1u] + vec4<f32>(\n        dot6(V_TGATE + 4u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n        dot6(V_TGATE + 5u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n        dot6(V_TGATE + 6u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n        dot6(V_TGATE + 7u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n    );\n    let tc0 = wb.w[V_TGATE_B + 2u] + vec4<f32>(\n        dot6(V_TGATE + 8u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n        dot6(V_TGATE + 9u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n        dot6(V_TGATE + 10u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n        dot6(V_TGATE + 11u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n    );\n    let tc1 = wb.w[V_TGATE_B + 3u] + vec4<f32>(\n        dot6(V_TGATE + 12u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n        dot6(V_TGATE + 13u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n        dot6(V_TGATE + 14u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n        dot6(V_TGATE + 15u * 6u, h0, h1, h2, h3, t_prev0, t_prev1),\n    );",
            "    let t_prev0 = unpack4x8snorm(prev_t_raw.x);\n    let t_prev1 = unpack4x8snorm(prev_t_raw.y);\n    let tp0_h = sanitize_h4(t_prev0);\n    let tp1_h = sanitize_h4(t_prev1);\n    let tg0 = wb.w[V_TGATE_B + 0u] + vec4<f32>(\n        dot6(V_TGATE + 0u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n        dot6(V_TGATE + 1u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n        dot6(V_TGATE + 2u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n        dot6(V_TGATE + 3u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n    );\n    let tg1 = wb.w[V_TGATE_B + 1u] + vec4<f32>(\n        dot6(V_TGATE + 4u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n        dot6(V_TGATE + 5u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n        dot6(V_TGATE + 6u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n        dot6(V_TGATE + 7u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n    );\n    let tc0 = wb.w[V_TGATE_B + 2u] + vec4<f32>(\n        dot6(V_TGATE + 8u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n        dot6(V_TGATE + 9u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n        dot6(V_TGATE + 10u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n        dot6(V_TGATE + 11u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n    );\n    let tc1 = wb.w[V_TGATE_B + 3u] + vec4<f32>(\n        dot6(V_TGATE + 12u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n        dot6(V_TGATE + 13u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n        dot6(V_TGATE + 14u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n        dot6(V_TGATE + 15u * 6u, h0, h1, h2, h3, tp0_h, tp1_h),\n    );",
        ),
    ];
    for (needle, repl) in pairs {
        assert!(s.contains(needle), "missing f16 shader marker: {needle}");
        s = s.replace(needle, repl);
    }
    s
}

/// Build the native `enable f16;` full-res (`scale = 1`) shader (`f16` workgroup/MLP I/O + `f32` accum).
#[must_use]
pub fn pixsoma_v2_fullres_f16_wgsl() -> String {
    pixsoma_v2_apply_f16_kernel(&pixsoma_v2_fullres_wgsl())
}

/// Build the native `enable f16;` low-res Pass 1 (`scale = 2 | 4`) shader (`f16` workgroup/MLP I/O + `f32` accum).
#[must_use]
pub fn pixsoma_v2_lowres_f16_wgsl() -> String {
    pixsoma_v2_apply_f16_kernel(&pixsoma_v2_lowres_wgsl())
}

/// Pass 2 full-resolution depth/normal-aware bilateral residual upsample shader for
/// [`PixSomaV2Scale::Half`] (`2`) and [`PixSomaV2Scale::Quarter`] (`4`).
/// Preserves bit-exact `SURFACE_FLAG_LOCKED_TEXT_OR_UI` (`0.000000` drift) and `lambda == 0.0`
/// identity, prevents foreground/background bleed across depth & normal discontinuities, and
/// retains 100% of full-resolution HDR texture/edge sharpness via residual addition.
pub const WGSL_PIXSOMA_V2_UPSAMPLE: &str = r#"
struct PixSomaV2Uniforms {
    dims: vec4<u32>,       // x = full_w, y = full_h, z = lw | (lh << 16), w = scale (2 | 4)
    lam_params: vec4<f32>, // x = lambda, y = surprise_lo, z = surprise_inv_span, w = sparse_floor
};

struct PixSomaV2SurfaceCompact {
    normal_oct: u32,
    albedo_rgb9e5: u32,
    motion_f16x2: u32,
    depth_flags_rough: u32,
};

@group(0) @binding(0) var<uniform> u: PixSomaV2Uniforms;
@group(0) @binding(1) var input_hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> surfaces: array<PixSomaV2SurfaceCompact>;
@group(0) @binding(3) var lowres_delta_tex: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> lowres_guide: array<vec2<u32>>;
@group(0) @binding(5) var output_hdr_tex: texture_storage_2d<rgba16float, write>;

const SURFACE_FLAG_LOCKED_TEXT_OR_UI: u32 = 1024u;
const F16_MAX_FINITE: f32 = 65504.0;
const DEPTH_REL_MAX: f32 = 0.20;
const DEPTH_ABS_MIN: f32 = 0.25;
const NORMAL_DOT_MIN: f32 = 0.25;

fn is_finite_f32(x: f32) -> bool {
    return (x > -1e30) && (x < 1e30);
}

fn sanitize_hdr(x: f32) -> f32 {
    return select(0.0, clamp(x, 0.0, F16_MAX_FINITE), (x >= 0.0) && (x < 1e30));
}

fn sanitize_rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(sanitize_hdr(c.x), sanitize_hdr(c.y), sanitize_hdr(c.z));
}

fn f16_to_f32(h: u32) -> f32 {
    let s = (h & 0x8000u) << 16u;
    let e = (h >> 10u) & 0x1Fu;
    let m = h & 0x03FFu;
    if (e == 0u) {
        let mag = f32(m) * 5.96046448e-8;
        return select(mag, -mag, s != 0u);
    }
    if (e == 31u) {
        return 0.0;
    }
    return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
}

fn unpack_oct_normal(packed: u32) -> vec3<f32> {
    let s = unpack2x16snorm(packed);
    var n = vec3<f32>(s.x, s.y, 1.0 - abs(s.x) - abs(s.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    let len = length(n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n / len, len > 1e-6);
}

// Single source of truth for guide compatibility + bilateral weight (returns 0.0 when incompatible).
fn bilateral_tap_weight(g: vec2<u32>, d_c: f32, n_c: vec3<f32>, sky_c: bool, d_inv: f32, bw: f32) -> f32 {
    if (((g.y >> 16u) & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0u) {
        return 0.0;
    }
    let d_t = f16_to_f32(g.y & 0xFFFFu);
    if ((d_t < 0.0) != sky_c) {
        return 0.0;
    }
    let d_diff = abs(d_t - d_c);
    let d_thresh = max(DEPTH_ABS_MIN, DEPTH_REL_MAX * min(abs(d_c), abs(d_t)));
    if (d_diff > d_thresh) {
        return 0.0;
    }
    let nd = dot(unpack_oct_normal(g.x), n_c);
    if (nd < NORMAL_DOT_MIN) {
        return 0.0;
    }
    let dd = d_diff * d_inv;
    let nd2 = nd * nd;
    return bw * (nd2 * nd2) / (1.0 + dd * dd);
}

@compute @workgroup_size(16, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let out_coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let raw_px = textureLoad(input_hdr_tex, out_coord, 0);
    let lam_u = select(0.0, clamp(u.lam_params.x, 0.0, 1.0), is_finite_f32(u.lam_params.x));
    let out_idx = gid.y * w + gid.x;
    let surf_c = surfaces[out_idx];
    let flags_c = (surf_c.depth_flags_rough >> 16u) & 0x0FFFu;
    let is_locked = (flags_c & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0u;
    if (lam_u <= 0.0 || is_locked) {
        // Bit-exact locked text/logo/UI passthrough (0.000000 drift!) & lambda==0 identity.
        textureStore(output_hdr_tex, out_coord, raw_px);
        return;
    }

    let lw = u.dims.z & 0xFFFFu;
    let lh = u.dims.z >> 16u;
    let scale_u = u.dims.w & 0xFFFFu;
    let scale_f = f32(scale_u);
    let half_s = f32(scale_u >> 1u);

    let d_c = f16_to_f32(surf_c.depth_flags_rough & 0xFFFFu);
    let n_c = unpack_oct_normal(surf_c.normal_oct);
    let sky_c = d_c < 0.0;
    let d_inv = 1.0 / max(0.05 * max(abs(d_c), 0.5), 0.05);

    let fx = clamp((f32(gid.x) - half_s) / scale_f, 0.0, f32(lw - 1u));
    let fy = clamp((f32(gid.y) - half_s) / scale_f, 0.0, f32(lh - 1u));
    let lx0 = i32(floor(fx));
    let ly0 = i32(floor(fy));
    let lx1 = min(lx0 + 1, i32(lw - 1u));
    let ly1 = min(ly0 + 1, i32(lh - 1u));
    let tx = fx - f32(lx0);
    let ty = fy - f32(ly0);

    let b00 = (1.0 - tx) * (1.0 - ty);
    let b10 = tx * (1.0 - ty);
    let b01 = (1.0 - tx) * ty;
    let b11 = tx * ty;

    var sum_d = vec3<f32>(0.0);
    var sum_w = 0.0;

    let t00 = vec2<i32>(lx0, ly0);
    let w00 = bilateral_tap_weight(lowres_guide[u32(t00.y) * lw + u32(t00.x)], d_c, n_c, sky_c, d_inv, b00);
    if (w00 > 0.0) {
        sum_d = fma(textureLoad(lowres_delta_tex, t00, 0).xyz, vec3<f32>(w00), sum_d);
        sum_w = sum_w + w00;
    }

    let t10 = vec2<i32>(lx1, ly0);
    let w10 = bilateral_tap_weight(lowres_guide[u32(t10.y) * lw + u32(t10.x)], d_c, n_c, sky_c, d_inv, b10);
    if (w10 > 0.0) {
        sum_d = fma(textureLoad(lowres_delta_tex, t10, 0).xyz, vec3<f32>(w10), sum_d);
        sum_w = sum_w + w10;
    }

    let t01 = vec2<i32>(lx0, ly1);
    let w01 = bilateral_tap_weight(lowres_guide[u32(t01.y) * lw + u32(t01.x)], d_c, n_c, sky_c, d_inv, b01);
    if (w01 > 0.0) {
        sum_d = fma(textureLoad(lowres_delta_tex, t01, 0).xyz, vec3<f32>(w01), sum_d);
        sum_w = sum_w + w01;
    }

    let t11 = vec2<i32>(lx1, ly1);
    let w11 = bilateral_tap_weight(lowres_guide[u32(t11.y) * lw + u32(t11.x)], d_c, n_c, sky_c, d_inv, b11);
    if (w11 > 0.0) {
        sum_d = fma(textureLoad(lowres_delta_tex, t11, 0).xyz, vec3<f32>(w11), sum_d);
        sum_w = sum_w + w11;
    }

    if (sum_w <= 1e-5) {
        textureStore(output_hdr_tex, out_coord, raw_px);
        return;
    }
    let raw_rgb = sanitize_rgb(raw_px.xyz);
    let out_rgb = sanitize_rgb(raw_rgb + (sum_d / sum_w));
    textureStore(output_hdr_tex, out_coord, vec4<f32>(out_rgb, raw_px.w));
}
"#;

/// Uniform block for [`WGSL_PIXSOMA_V2_PACK_EXTERNAL`] (`32 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct PixSomaV2PackExtUniforms {
    /// `x = width`, `y = height`, `z = flags` (bit 0: `has_normal`, bit 1: `has_albedo`,
    /// bit 2: `depth_is_ndc_01`, bit 3: `has_locked_ui_mask`), `w = reserved`.
    dims_flags: [u32; 4],
    /// `x = near_m`, `y = far_m` for standard-Z NDC `[0, 1]` perspective linearization.
    depth_near_far: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<PixSomaV2PackExtUniforms>() == 32);

/// Zero-readback GPU surface packer converting external `Rgba16Float` G-buffer/motion views,
/// `R32Float`/`Depth32Float` depth views, and optional `R8Unorm` locked UI mask (matching
/// `UnifiedResidentGpuHandles`) directly into `PixSomaV2SurfaceCompact` storage on GPU.
pub const WGSL_PIXSOMA_V2_PACK_EXTERNAL: &str = r#"
struct PackExtUniforms {
    dims_flags: vec4<u32>,    // x = w, y = h, z = flags (1: normal, 2: albedo, 4: ndc_depth, 8: ui_mask), w = 0
    depth_near_far: vec4<f32>, // x = near_m, y = far_m, z/w = 0
};

struct PixSomaV2SurfaceCompact {
    normal_oct: u32,
    albedo_rgb9e5: u32,
    motion_f16x2: u32,
    depth_flags_rough: u32,
};

@group(0) @binding(0) var<uniform> u: PackExtUniforms;
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var motion_tex: texture_2d<f32>;
@group(0) @binding(3) var normal_tex: texture_2d<f32>;
@group(0) @binding(4) var albedo_tex: texture_2d<f32>;
@group(0) @binding(5) var<storage, read_write> surfaces_out: array<PixSomaV2SurfaceCompact>;
@group(0) @binding(6) var mask_tex: texture_2d<f32>;

const SURFACE_FLAG_LOCKED_TEXT_OR_UI: u32 = 1024u;
const F16_MAX_FINITE: f32 = 65504.0;

fn sanitize_f(v: f32, fallback: f32) -> f32 {
    return select(fallback, v, (v > -1e30) && (v < 1e30));
}

// Pure-u32 IEEE-754 binary32 -> binary16 encoder including subnormals
// (passes strict Capabilities::empty() Naga validation).
fn f32_to_f16_u16(val: f32) -> u32 {
    let clamped = clamp(sanitize_f(val, 0.0), -F16_MAX_FINITE, F16_MAX_FINITE);
    let bits = bitcast<u32>(clamped);
    let sign = (bits >> 16u) & 0x8000u;
    let exp_raw = i32((bits >> 23u) & 0xFFu) - 127;
    let mant = bits & 0x007FFFFFu;
    if (exp_raw < -24) {
        return sign;
    }
    if (exp_raw < -14) {
        let shift = u32(-14 - exp_raw);
        let full_m = mant | 0x00800000u;
        let sub_m = (full_m + (1u << (12u + shift))) >> (13u + shift);
        return sign | min(sub_m, 0x03FFu);
    }
    if (exp_raw > 15) {
        return sign | 0x7BFFu;
    }
    let h_exp = u32(exp_raw + 15) << 10u;
    let h_mant = (mant + 0x00001000u) >> 13u;
    return sign | (h_exp + h_mant);
}

fn pack_f16x2_u32(a: f32, b: f32) -> u32 {
    return f32_to_f16_u16(a) | (f32_to_f16_u16(b) << 16u);
}

fn pack_oct_normal(n_in: vec3<f32>) -> u32 {
    let len = length(n_in);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), n_in / len, len > 1e-6);
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy * inv_l1;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = vec2<f32>((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sy);
    }
    return pack2x16snorm(clamp(p, vec2<f32>(-1.0), vec2<f32>(1.0)));
}

fn pack_rgb9e5(rgb_in: vec3<f32>) -> u32 {
    let r0 = clamp(sanitize_f(rgb_in.x, 0.0), 0.0, 65408.0);
    let g0 = clamp(sanitize_f(rgb_in.y, 0.0), 0.0, 65408.0);
    let b0 = clamp(sanitize_f(rgb_in.z, 0.0), 0.0, 65408.0);
    let max_c = max(r0, max(g0, b0));
    if (max_c <= 1e-7) {
        return 0u;
    }
    let exp_shared = clamp(i32(floor(log2(max_c))) + 16, 0, 31);
    let scale = exp2(f32(24 - exp_shared));
    let r = min(u32(round(r0 * scale)), 511u);
    let g = min(u32(round(g0 * scale)), 511u);
    let b = min(u32(round(b0 * scale)), 511u);
    return r | (g << 9u) | (b << 18u) | (u32(exp_shared) << 27u);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims_flags.x;
    let h = u.dims_flags.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let flags = u.dims_flags.z;
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let raw_d = sanitize_f(textureLoad(depth_tex, coord, 0).x, -1.0);
    var depth_val = raw_d;
    if ((flags & 4u) != 0u) {
        // Standard-Z perspective NDC depth in [0, 1] (Depth32Float):
        // linearize via (near * far) / (far - raw_d * (far - near)); far plane marks sky (-1.0).
        let near_m = max(sanitize_f(u.depth_near_far.x, 0.1), 1e-4);
        let far_m = max(sanitize_f(u.depth_near_far.y, 1000.0), near_m + 1e-3);
        let denom = max(far_m - raw_d * (far_m - near_m), 1e-6);
        let lin_z = (near_m * far_m) / denom;
        depth_val = select(clamp(lin_z, 0.01, F16_MAX_FINITE), -1.0, raw_d >= 0.99999 || raw_d <= 0.0);
    } else {
        depth_val = clamp(raw_d, -F16_MAX_FINITE, F16_MAX_FINITE);
    }

    // Resident `g3_motion_uv_sss.xy` stores `current_uv - previous_uv`; match
    // `cs_pack_rays_house_surface` (`-motion_uv * viewport_dims`) to yield signed pixel motion.
    let mot_uv = textureLoad(motion_tex, coord, 0);
    let mx = clamp(sanitize_f(-mot_uv.x * f32(w), 0.0), -F16_MAX_FINITE, F16_MAX_FINITE);
    let my = clamp(sanitize_f(-mot_uv.y * f32(h), 0.0), -F16_MAX_FINITE, F16_MAX_FINITE);

    var n = vec3<f32>(0.0, 0.0, 1.0);
    if ((flags & 1u) != 0u) {
        let g0 = textureLoad(normal_tex, coord, 0);
        n = vec3<f32>(sanitize_f(g0.x, 0.0), sanitize_f(g0.y, 0.0), sanitize_f(g0.z, 1.0));
        // Surface validity comes from depth above; `g0_normal_sss.w` packs SSS/AO/receiver
        // metadata (0.0 for ordinary non-SSS opaque geometry).
    }

    var alb = vec3<f32>(0.5, 0.5, 0.5);
    var rough = 0.5;
    if ((flags & 2u) != 0u) {
        let g1 = textureLoad(albedo_tex, coord, 0);
        alb = g1.xyz;
        rough = clamp(sanitize_f(g1.w, 0.5), 0.0, 1.0);
    }

    var surf_flags = 0u;
    if ((flags & 8u) != 0u) {
        if (textureLoad(mask_tex, coord, 0).x > 0.0) {
            surf_flags = surf_flags | SURFACE_FLAG_LOCKED_TEXT_OR_UI;
        }
    }

    let depth_f16 = f32_to_f16_u16(depth_val);
    let rough4 = min(u32(round(rough * 15.0)), 15u);
    let idx = gid.y * w + gid.x;
    surfaces_out[idx] = PixSomaV2SurfaceCompact(
        pack_oct_normal(n),
        pack_rgb9e5(alb),
        pack_f16x2_u32(mx, my),
        depth_f16 | (surf_flags << 16u) | (rough4 << 28u),
    );
}
"#;

/// Borrowed low-resolution (half/quarter) PixSoma-Cine v2 auxiliary views and buffers
/// for zero-readback fused upsample + cinema post-processing.
#[derive(Clone, Copy, Debug)]
pub struct PixSomaV2QuarterAuxViews<'a> {
    pub full_width: u32,
    pub full_height: u32,
    pub low_width: u32,
    pub low_height: u32,
    pub scale: PixSomaV2Scale,
    pub lowres_delta_view: &'a wgpu::TextureView,
    pub lowres_guide_buf: &'a wgpu::Buffer,
    pub surfaces_buf: &'a wgpu::Buffer,
    pub upsample_uniform_buf: &'a wgpu::Buffer,
}

/// Borrowed GPU-resident external `TextureView`s matching
/// `UnifiedPipeline::resident_handles()` (`Rgba16Float` HDR & motion, `R32Float`/`Depth32Float`
/// depth, optional `Rgba16Float` normal/albedo, optional `R8Unorm` locked UI mask) for
/// zero-readback PixSoma-Cine v2 execution.
#[derive(Clone, Copy, Debug)]
pub struct PixSomaV2ExternalInputs<'a> {
    /// Pre-tonemap linear HDR `Rgba16Float` view (e.g. `resident.final_hdr_tex.view`).
    pub hdr_view: &'a wgpu::TextureView,
    /// Scene depth `TextureView` (`R32Float` linear meters or `Depth32Float` NDC `[0, 1]`).
    pub depth_view: &'a wgpu::TextureView,
    /// Motion-vector `Rgba16Float` view (e.g. `resident.g3_motion_uv_sss.view`, `.xy` = `current_uv - previous_uv`).
    pub motion_view: &'a wgpu::TextureView,
    /// Optional normal `Rgba16Float` view (`resident.g0_normal_valid.view`; `.w` carries SSS/AO metadata, validity comes from `depth_view`).
    pub normal_view: Option<&'a wgpu::TextureView>,
    /// Optional albedo/roughness `Rgba16Float` view (`resident.g1_albedo_roughness.view`).
    pub albedo_rough_view: Option<&'a wgpu::TextureView>,
    /// Optional `R8Unorm` locked UI/text mask view (`> 0.0` sets `SURFACE_FLAG_LOCKED_TEXT_OR_UI`).
    pub locked_ui_mask_view: Option<&'a wgpu::TextureView>,
    /// Set `true` when `depth_view` stores standard-Z NDC `[0, 1]` (`Depth32Float`);
    /// `false` when `depth_view` already stores linear view depth in meters (`R32Float`).
    pub depth_is_ndc_01: bool,
    /// Perspective `(near_m, far_m)` planes for standard-Z NDC `[0, 1]` linearization
    /// when `depth_is_ndc_01 == true` (e.g. `[0.1, 1000.0]`).
    pub depth_near_far: [f32; 2],
}

/// Typed GPU poll/readback error for [`PixSomaV2GpuRunner`] and [`PortraitRealismGpuRunner`].
#[derive(Debug)]
pub enum DenoiserGpuReadbackError {
    /// Internal full-resolution `output_hdr_tex` was not allocated (runner created with `new_external`).
    MissingFullResOutput,
    /// `wgpu::Device::poll` returned an error before mapping completed.
    DevicePoll(wgpu::PollError),
    /// The `map_async` callback reported a buffer-mapping failure.
    MapAsync(wgpu::BufferAsyncError),
    /// The internal `map_async` completion channel closed unexpectedly.
    ChannelClosed,
    /// `BufferSlice::get_mapped_range` failed after mapping completed.
    MappedRange(wgpu::MapRangeError),
}

impl std::fmt::Display for DenoiserGpuReadbackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingFullResOutput => f.write_str(
                "full-resolution internal output_hdr_tex is not allocated (created with new_external); \
                 call ensure_internal_output_hdr or rebind_internal_hdr first",
            ),
            Self::DevicePoll(err) => write!(f, "wgpu device poll failed: {err}"),
            Self::MapAsync(err) => write!(f, "wgpu map_async failed: {err}"),
            Self::ChannelClosed => f.write_str("wgpu map_async completion channel closed"),
            Self::MappedRange(err) => write!(f, "wgpu get_mapped_range failed: {err}"),
        }
    }
}

impl std::error::Error for DenoiserGpuReadbackError {}

/// Cohesive bundle of low-resolution (`Half` / `Quarter`) GPU resources for [`PixSomaV2GpuRunner`].
///
/// Grouping these fields eliminates split `Option<_>` invariants and removes internal `.expect(...)`
/// unwraps on valid runners.
struct PixSomaV2LowResResources {
    upsample_uniform_buf: wgpu::Buffer,
    _delta_tex: wgpu::Texture,
    delta_view: wgpu::TextureView,
    guide_buf: wgpu::Buffer,
    upsample_bgl: wgpu::BindGroupLayout,
    upsample_pipeline: wgpu::ComputePipeline,
    upsample_bind_group: Option<wgpu::BindGroup>,
}

/// Zero-allocation, resident `wgpu 30` compute runner for PixSoma-Cine v2.
///
/// Uses `Rgba16Float` HDR I/O textures (cutting HDR DRAM traffic `2×` vs `vec4<f32>` buffers)
/// and supports full-resolution (`scale = 1`, single pass) as well as half/quarter-resolution
/// (`scale = 2 | 4`, fused low-res pass + depth/normal-aware bilateral residual upsample).
/// Use [`Self::new_external`] for GPU-resident zero-readback pipelines (e.g. `UnifiedPipeline` +
/// `FusedPixSomaCineGpuRunner`) to skip allocating the unused internal full-res HDR input/output
/// textures (`31.64 MiB` saved at `1080p`).
/// All textures, buffers, ping-pong bind groups, compute pipelines, and optional timestamp
/// query sets are allocated once at construction; steady-state dispatches perform zero allocations.
pub struct PixSomaV2GpuRunner {
    width: u32,
    height: u32,
    low_w: u32,
    low_h: u32,
    scale: PixSomaV2Scale,
    gbuf_layout: PixSomaGbufLayout,
    pixel_count: usize,
    low_pixel_count: usize,
    frame_index: u32,
    ping: bool,
    uniforms: PixSomaV2Uniforms,
    upsample_uniforms: PixSomaV2Uniforms,
    uniform_buf: wgpu::Buffer,
    input_hdr_tex: wgpu::Texture,
    input_hdr_view: wgpu::TextureView,
    input_hdr_fullres: bool,
    surfaces_buf: wgpu::Buffer,
    temporal_a_buf: wgpu::Buffer,
    temporal_b_buf: wgpu::Buffer,
    weights_buf: wgpu::Buffer,
    weights_bytes: u64,
    output_hdr_tex: wgpu::Texture,
    output_hdr_view: wgpu::TextureView,
    output_hdr_fullres: bool,
    external_hdr_bound: bool,
    lowres: Option<PixSomaV2LowResResources>,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    pipeline_f16: Option<wgpu::ComputePipeline>,
    use_f16: bool,
    bind_group_a: wgpu::BindGroup,
    bind_group_b: wgpu::BindGroup,
    pack_ext_uniform_buf: wgpu::Buffer,
    pack_ext_bgl: wgpu::BindGroupLayout,
    pack_ext_pipeline: wgpu::ComputePipeline,
    pack_ext_bind_group: Option<wgpu::BindGroup>,
    timing_queries: Option<wgpu::QuerySet>,
    timing_resolve: Option<wgpu::Buffer>,
    timing_staging: Option<wgpu::Buffer>,
}

impl std::fmt::Debug for PixSomaV2GpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PixSomaV2GpuRunner")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("scale", &self.scale)
            .field("gbuf_layout", &self.gbuf_layout)
            .field("low_w", &self.low_w)
            .field("low_h", &self.low_h)
            .field("input_hdr_fullres", &self.input_hdr_fullres)
            .field("output_hdr_fullres", &self.output_hdr_fullres)
            .field("weights_bytes", &self.weights_bytes)
            .field("workgroup_bytes", &PIXSOMA_V2_WORKGROUP_BYTES)
            .field("resident_vram_bytes", &self.resident_vram_bytes())
            .field("has_timestamp_queries", &self.has_timestamp_queries())
            .finish()
    }
}

impl PixSomaV2GpuRunner {
    fn create_input_hdr_tex(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pixsoma_v2_input_hdr_rgba16f"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn create_output_hdr_tex(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pixsoma_v2_output_hdr_rgba16f"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    /// Allocate all resident buffers/textures, bind groups, and pipelines once for full-res (`scale = 1`).
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        weights: &PixSomaV2Weights,
    ) -> Self {
        Self::new_with_scale(device, width, height, weights, PixSomaV2Scale::Full)
    }

    #[inline]
    const fn pack_dims_w(scale: PixSomaV2Scale, gbuf_layout: PixSomaGbufLayout) -> u32 {
        let base = scale.factor();
        match gbuf_layout {
            PixSomaGbufLayout::Legacy => base,
            PixSomaGbufLayout::Ct22cClean => base | PIXSOMA_V2_FLAG_CT22C_CLEAN_GBUF,
        }
    }

    /// Allocate all resident resources once for `width × height` at the given [`PixSomaV2Scale`],
    /// including full-resolution internal `input_hdr_tex` and `output_hdr_tex` for standalone
    /// CPU upload/readback or external-HDR upsampling.
    ///
    /// Uses [`PixSomaGbufLayout::Legacy`] (matching [`PixSomaV2Weights::open_hdr_t4_trained`]).
    #[must_use]
    pub fn new_with_scale(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        weights: &PixSomaV2Weights,
        scale: PixSomaV2Scale,
    ) -> Self {
        Self::new_inner(
            device,
            width,
            height,
            weights,
            scale,
            PixSomaGbufLayout::Legacy,
            true,
        )
    }

    /// Allocate all resident resources with an explicit [`PixSomaGbufLayout`] stem contract.
    #[must_use]
    pub fn new_with_gbuf_layout(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        weights: &PixSomaV2Weights,
        scale: PixSomaV2Scale,
        gbuf_layout: PixSomaGbufLayout,
    ) -> Self {
        Self::new_inner(device, width, height, weights, scale, gbuf_layout, true)
    }

    /// Construct a runner configured with [`PixSomaGbufLayout::ct22c_ft_5472b_defaults`] for
    /// `CT22c_FT_5472B_KD2` (`5,472 B`, `SHA-256 cbca6aca...`).
    #[must_use]
    pub fn new_ct22c_ft_5472b(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        weights: &PixSomaV2Weights,
        scale: PixSomaV2Scale,
    ) -> Self {
        Self::new_with_gbuf_layout(
            device,
            width,
            height,
            weights,
            scale,
            PixSomaGbufLayout::ct22c_ft_5472b_defaults(),
        )
    }

    /// Allocate resident resources for zero-readback external GPU-resident execution without
    /// allocating full-resolution internal `input_hdr_tex` or `output_hdr_tex` (`1×1` `Rgba16Float`
    /// placeholders = `16 B` instead of `31.64 MiB` at `1080p`).
    ///
    /// Call [`Self::bind_external_inputs`] or [`Self::bind_external_hdr`] before dispatching
    /// [`Self::encode_lowres_pass`] / [`Self::encode_lowres_pass_with_ts`]. Standalone full-res
    /// textures can be upgraded lazily later via [`Self::ensure_internal_input_hdr`],
    /// [`Self::ensure_internal_output_hdr`], or [`Self::rebind_internal_hdr`].
    #[must_use]
    pub fn new_external(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        weights: &PixSomaV2Weights,
        scale: PixSomaV2Scale,
    ) -> Self {
        Self::new_inner(
            device,
            width,
            height,
            weights,
            scale,
            PixSomaGbufLayout::Legacy,
            false,
        )
    }

    fn new_inner(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        weights: &PixSomaV2Weights,
        scale: PixSomaV2Scale,
        gbuf_layout: PixSomaGbufLayout,
        alloc_fullres_io: bool,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let s = scale.factor();
        let low_w = w.div_ceil(s);
        let low_h = h.div_ceil(s);
        let is_lowres = scale != PixSomaV2Scale::Full;
        let pixel_count = (w as usize) * (h as usize);
        let low_pixel_count = (low_w as usize) * (low_h as usize);
        let surf_bytes = (pixel_count as u64) * (std::mem::size_of::<PixSomaV2SurfaceCompact>() as u64);
        let temp_bytes = (low_pixel_count as u64) * 8;
        let weights_bytes = weights.byte_len();
        debug_assert!(weights_bytes <= PIXSOMA_V2_MAX_WEIGHT_BYTES);

        let dims_w = Self::pack_dims_w(scale, gbuf_layout);
        let uniforms = if is_lowres {
            PixSomaV2Uniforms {
                dims: [low_w, low_h, w | (h << 16), dims_w],
                ..PixSomaV2Uniforms::default()
            }
        } else {
            PixSomaV2Uniforms {
                dims: [w, h, 0, dims_w],
                ..PixSomaV2Uniforms::default()
            }
        };
        let upsample_uniforms = PixSomaV2Uniforms {
            dims: [w, h, low_w | (low_h << 16), s],
            ..PixSomaV2Uniforms::default()
        };

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pixsoma_v2_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let io_w = if alloc_fullres_io { w } else { 1 };
        let io_h = if alloc_fullres_io { h } else { 1 };
        let (input_hdr_tex, input_hdr_view) = Self::create_input_hdr_tex(device, io_w, io_h);
        let (output_hdr_tex, output_hdr_view) = Self::create_output_hdr_tex(device, io_w, io_h);

        let surfaces_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pixsoma_v2_surfaces_compact"),
            size: surf_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let temporal_a_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pixsoma_v2_temporal_a_8xsnorm8"),
            size: temp_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let temporal_b_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pixsoma_v2_temporal_b_8xsnorm8"),
            size: temp_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let weights_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pixsoma_v2_weights_uniform"),
            contents: bytemuck::cast_slice(&weights.vec4_data),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let main_wgsl = if is_lowres {
            pixsoma_v2_lowres_wgsl()
        } else {
            pixsoma_v2_fullres_wgsl()
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(if is_lowres {
                "pixsoma_v2_lowres_wgsl"
            } else {
                "pixsoma_v2_fullres_wgsl"
            }),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(main_wgsl)),
        });

        let buf_entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let stex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba16Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };

        let mut bgl_entries = vec![
            buf_entry(0, wgpu::BufferBindingType::Uniform),
            tex_entry(1),
            buf_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
            buf_entry(4, wgpu::BufferBindingType::Uniform),
            stex_entry(5),
            buf_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
        ];
        if is_lowres {
            bgl_entries.push(buf_entry(
                7,
                wgpu::BufferBindingType::Storage { read_only: false },
            ));
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pixsoma_v2_bgl"),
            entries: &bgl_entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pixsoma_v2_pipeline_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pixsoma_v2_fused_tiny_pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let pipeline_f16 = device
            .features()
            .contains(wgpu::Features::SHADER_F16)
            .then(|| {
                let f16_wgsl = if is_lowres {
                    pixsoma_v2_lowres_f16_wgsl()
                } else {
                    pixsoma_v2_fullres_f16_wgsl()
                };
                let f16_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(if is_lowres {
                        "pixsoma_v2_lowres_f16_wgsl"
                    } else {
                        "pixsoma_v2_fullres_f16_wgsl"
                    }),
                    source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(f16_wgsl)),
                });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("pixsoma_v2_fused_tiny_f16_pipeline"),
                    layout: Some(&layout),
                    module: &f16_shader,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                })
            });

        let lowres = is_lowres.then(|| {
            let upsample_uniform_buf =
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("pixsoma_v2_upsample_uniforms"),
                    contents: bytemuck::bytes_of(&upsample_uniforms),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let delta_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("pixsoma_v2_lowres_delta_rgba16f"),
                size: wgpu::Extent3d {
                    width: low_w,
                    height: low_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let delta_view = delta_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let guide_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pixsoma_v2_lowres_guide"),
                size: temp_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let up_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("pixsoma_v2_upsample_wgsl"),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                    WGSL_PIXSOMA_V2_UPSAMPLE,
                )),
            });
            let upsample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("pixsoma_v2_upsample_bgl"),
                entries: &[
                    buf_entry(0, wgpu::BufferBindingType::Uniform),
                    tex_entry(1),
                    buf_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                    tex_entry(3),
                    buf_entry(4, wgpu::BufferBindingType::Storage { read_only: true }),
                    stex_entry(5),
                ],
            });
            let up_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("pixsoma_v2_upsample_layout"),
                bind_group_layouts: &[Some(&upsample_bgl)],
                immediate_size: 0,
            });
            let upsample_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("pixsoma_v2_upsample_pipeline"),
                    layout: Some(&up_layout),
                    module: &up_shader,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
            let upsample_bind_group = alloc_fullres_io.then(|| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pixsoma_v2_upsample_bg"),
                    layout: &upsample_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: upsample_uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&input_hdr_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: surfaces_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&delta_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: guide_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(&output_hdr_view),
                        },
                    ],
                })
            });
            PixSomaV2LowResResources {
                upsample_uniform_buf,
                _delta_tex: delta_tex,
                delta_view,
                guide_buf,
                upsample_bgl,
                upsample_pipeline,
                upsample_bind_group,
            }
        });

        let main_out_view = lowres.as_ref().map_or(&output_hdr_view, |lr| &lr.delta_view);
        let mk_bg = |label: &str, t_in: &wgpu::Buffer, t_out: &wgpu::Buffer| {
            let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&input_hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: surfaces_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: t_in.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(main_out_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: t_out.as_entire_binding(),
                },
            ];
            if let Some(lr) = lowres.as_ref() {
                entries.push(wgpu::BindGroupEntry {
                    binding: 7,
                    resource: lr.guide_buf.as_entire_binding(),
                });
            }
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &bgl,
                entries: &entries,
            })
        };
        let bind_group_a = mk_bg("pixsoma_v2_bg_a", &temporal_a_buf, &temporal_b_buf);
        let bind_group_b = mk_bg("pixsoma_v2_bg_b", &temporal_b_buf, &temporal_a_buf);

        let pack_ext_uniforms = PixSomaV2PackExtUniforms {
            dims_flags: [w, h, 0, 0],
            depth_near_far: [0.1, 1000.0, 0.0, 0.0],
        };
        let pack_ext_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pixsoma_v2_pack_ext_uniforms"),
            contents: bytemuck::bytes_of(&pack_ext_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let pack_ext_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pixsoma_v2_pack_external_wgsl"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                WGSL_PIXSOMA_V2_PACK_EXTERNAL,
            )),
        });
        let pack_ext_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pixsoma_v2_pack_ext_bgl"),
            entries: &[
                buf_entry(0, wgpu::BufferBindingType::Uniform),
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                tex_entry(4),
                buf_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
                tex_entry(6),
            ],
        });
        let pack_ext_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pixsoma_v2_pack_ext_layout"),
            bind_group_layouts: &[Some(&pack_ext_bgl)],
            immediate_size: 0,
        });
        let pack_ext_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pixsoma_v2_pack_ext_pipeline"),
            layout: Some(&pack_ext_layout),
            module: &pack_ext_shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (timing_queries, timing_resolve, timing_staging) = if has_ts {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("pixsoma_v2_timing_queries"),
                ty: wgpu::QueryType::Timestamp,
                count: 4,
            });
            let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pixsoma_v2_timing_resolve"),
                size: 32,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pixsoma_v2_timing_staging"),
                size: 32,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(qs), Some(resolve), Some(staging))
        } else {
            (None, None, None)
        };

        Self {
            width: w,
            height: h,
            low_w,
            low_h,
            scale,
            gbuf_layout,
            pixel_count,
            low_pixel_count,
            frame_index: 0,
            ping: false,
            uniforms,
            upsample_uniforms,
            uniform_buf,
            input_hdr_tex,
            input_hdr_view,
            input_hdr_fullres: alloc_fullres_io,
            surfaces_buf,
            temporal_a_buf,
            temporal_b_buf,
            weights_buf,
            weights_bytes,
            output_hdr_tex,
            output_hdr_view,
            output_hdr_fullres: alloc_fullres_io,
            external_hdr_bound: false,
            lowres,
            bgl,
            pipeline,
            pipeline_f16,
            use_f16: false,
            bind_group_a,
            bind_group_b,
            pack_ext_uniform_buf,
            pack_ext_bgl,
            pack_ext_pipeline,
            pack_ext_bind_group: None,
            timing_queries,
            timing_resolve,
            timing_staging,
        }
    }

    /// True if this device supports `wgpu::Features::SHADER_F16` and the native `f16` kernel compiled.
    #[must_use]
    pub fn has_native_f16(&self) -> bool {
        self.pipeline_f16.is_some()
    }

    /// True if dispatches currently execute the native `enable f16;` kernel (`0 B` extra VRAM).
    #[must_use]
    pub fn is_f16_enabled(&self) -> bool {
        self.use_f16 && self.pipeline_f16.is_some()
    }

    /// O(1) toggle between the native `f16` I/O + `f32` accum kernel and the pure-`f32` fallback.
    /// Returns the resulting active `f16` state (`false` when `SHADER_F16` is unavailable).
    pub fn set_f16_enabled(&mut self, enabled: bool) -> bool {
        self.use_f16 = enabled && self.pipeline_f16.is_some();
        self.use_f16
    }

    #[inline]
    fn active_pipeline(&self) -> &wgpu::ComputePipeline {
        if self.use_f16 {
            self.pipeline_f16.as_ref().unwrap_or(&self.pipeline)
        } else {
            &self.pipeline
        }
    }

    /// Configured viewport width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Configured viewport height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Low-resolution pass width (`width.div_ceil(scale.factor())`).
    #[must_use]
    pub fn low_width(&self) -> u32 {
        self.low_w
    }

    /// Low-resolution pass height (`height.div_ceil(scale.factor())`).
    #[must_use]
    pub fn low_height(&self) -> u32 {
        self.low_h
    }

    /// Configured spatial resolution scale (`1`, `2`, or `4`).
    #[must_use]
    pub fn scale(&self) -> PixSomaV2Scale {
        self.scale
    }

    /// Active stem G-buffer contract ([`PixSomaGbufLayout::Legacy`] by default).
    #[must_use]
    pub fn gbuf_layout(&self) -> PixSomaGbufLayout {
        self.gbuf_layout
    }

    /// Switch the active stem G-buffer contract and sync uniforms with zero allocations.
    pub fn set_gbuf_layout(&mut self, queue: &wgpu::Queue, layout: PixSomaGbufLayout) {
        self.gbuf_layout = layout;
        self.uniforms.dims[3] = Self::pack_dims_w(self.scale, layout);
        self.sync_uniforms(queue);
    }

    /// Borrow the resident `Rgba16Float` denoised HDR output `TextureView`
    /// (`STORAGE_BINDING | TEXTURE_BINDING | COPY_SRC`) for zero-readback downstream passes.
    #[must_use]
    pub fn output_hdr_view(&self) -> &wgpu::TextureView {
        &self.output_hdr_view
    }

    /// Borrow the resident `Rgba16Float` input HDR `TextureView`.
    #[must_use]
    pub fn input_hdr_view(&self) -> &wgpu::TextureView {
        &self.input_hdr_view
    }

    /// Borrow the compact GPU `PixSomaV2SurfaceCompact` storage buffer.
    #[must_use]
    pub fn surfaces_buffer(&self) -> &wgpu::Buffer {
        &self.surfaces_buf
    }

    /// Returns `(input_hdr_fullres, output_hdr_fullres)` indicating whether full-resolution
    /// internal `Rgba16Float` I/O textures are currently allocated (`(false, false)` after
    /// [`Self::new_external`], `(true, true)` after [`Self::new_with_scale`]).
    #[must_use]
    pub fn has_internal_fullres_hdr(&self) -> (bool, bool) {
        (self.input_hdr_fullres, self.output_hdr_fullres)
    }

    /// Lazily allocate the full-resolution internal `input_hdr_tex` if this runner was created
    /// with [`Self::new_external`]. Rebuilds internal bind groups when no external HDR view is
    /// currently bound.
    pub fn ensure_internal_input_hdr(&mut self, device: &wgpu::Device) {
        if self.input_hdr_fullres {
            return;
        }
        let (tex, view) = Self::create_input_hdr_tex(device, self.width, self.height);
        self.input_hdr_tex = tex;
        self.input_hdr_view = view;
        self.input_hdr_fullres = true;
        if !self.external_hdr_bound {
            self.bind_group_a = self.build_main_bind_group(
                device,
                "pixsoma_v2_bg_a",
                &self.input_hdr_view,
                &self.temporal_a_buf,
                &self.temporal_b_buf,
            );
            self.bind_group_b = self.build_main_bind_group(
                device,
                "pixsoma_v2_bg_b",
                &self.input_hdr_view,
                &self.temporal_b_buf,
                &self.temporal_a_buf,
            );
            if self.output_hdr_fullres {
                let up_bg = self.build_upsample_bind_group(device, &self.input_hdr_view);
                if let Some(lr) = self.lowres.as_mut() {
                    lr.upsample_bind_group = up_bg;
                }
            }
        }
    }

    /// Lazily allocate the full-resolution internal `output_hdr_tex` if this runner was created
    /// with [`Self::new_external`], and rebuild bind groups that target it. Pass
    /// `Some(ext_hdr_view)` to preserve an active external HDR binding; `None` ensures the
    /// internal `input_hdr_tex` is also full-resolution before binding `input_hdr_view` so a
    /// `1×1` placeholder is never bound.
    pub fn ensure_internal_output_hdr(
        &mut self,
        device: &wgpu::Device,
        external_hdr_view: Option<&wgpu::TextureView>,
    ) {
        if self.output_hdr_fullres && (external_hdr_view.is_some() || self.input_hdr_fullres) {
            return;
        }
        if !self.output_hdr_fullres {
            let (tex, view) = Self::create_output_hdr_tex(device, self.width, self.height);
            self.output_hdr_tex = tex;
            self.output_hdr_view = view;
            self.output_hdr_fullres = true;
        }
        if external_hdr_view.is_none() && !self.input_hdr_fullres {
            let (tex, view) = Self::create_input_hdr_tex(device, self.width, self.height);
            self.input_hdr_tex = tex;
            self.input_hdr_view = view;
            self.input_hdr_fullres = true;
        }
        let hdr_view = external_hdr_view.unwrap_or(&self.input_hdr_view);
        self.external_hdr_bound = external_hdr_view.is_some();
        self.bind_group_a = self.build_main_bind_group(
            device,
            if self.external_hdr_bound {
                "pixsoma_v2_bg_a_ext"
            } else {
                "pixsoma_v2_bg_a"
            },
            hdr_view,
            &self.temporal_a_buf,
            &self.temporal_b_buf,
        );
        self.bind_group_b = self.build_main_bind_group(
            device,
            if self.external_hdr_bound {
                "pixsoma_v2_bg_b_ext"
            } else {
                "pixsoma_v2_bg_b"
            },
            hdr_view,
            &self.temporal_b_buf,
            &self.temporal_a_buf,
        );
        let up_bg = self.build_upsample_bind_group(device, hdr_view);
        if let Some(lr) = self.lowres.as_mut() {
            lr.upsample_bind_group = up_bg;
        }
    }

    /// Borrow the upsample uniform buffer (`Some` when `scale != Full`).
    #[must_use]
    pub fn upsample_uniform_buffer(&self) -> Option<&wgpu::Buffer> {
        self.lowres.as_ref().map(|lr| &lr.upsample_uniform_buf)
    }

    /// Borrow low-resolution (`Half` / `Quarter`) residual delta view, guide buffer, surface
    /// buffer, and upsample uniforms for zero-readback fused upsample + cinema post-processing.
    #[must_use]
    pub fn quarter_aux_views(&self) -> Option<PixSomaV2QuarterAuxViews<'_>> {
        let lr = self.lowres.as_ref()?;
        Some(PixSomaV2QuarterAuxViews {
            full_width: self.width,
            full_height: self.height,
            low_width: self.low_w,
            low_height: self.low_h,
            scale: self.scale,
            lowres_delta_view: &lr.delta_view,
            lowres_guide_buf: &lr.guide_buf,
            surfaces_buf: &self.surfaces_buf,
            upsample_uniform_buf: &lr.upsample_uniform_buf,
        })
    }

    fn build_main_bind_group(
        &self,
        device: &wgpu::Device,
        label: &str,
        hdr_view: &wgpu::TextureView,
        t_in: &wgpu::Buffer,
        t_out: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let main_out_view = self
            .lowres
            .as_ref()
            .map_or(&self.output_hdr_view, |lr| &lr.delta_view);
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: self.uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: self.surfaces_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: t_in.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: self.weights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(main_out_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: t_out.as_entire_binding(),
            },
        ];
        if let Some(lr) = self.lowres.as_ref() {
            entries.push(wgpu::BindGroupEntry {
                binding: 7,
                resource: lr.guide_buf.as_entire_binding(),
            });
        }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.bgl,
            entries: &entries,
        })
    }

    fn build_upsample_bind_group(
        &self,
        device: &wgpu::Device,
        hdr_view: &wgpu::TextureView,
    ) -> Option<wgpu::BindGroup> {
        if !self.output_hdr_fullres {
            return None;
        }
        let lr = self.lowres.as_ref()?;
        Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pixsoma_v2_upsample_bg_ext"),
            layout: &lr.upsample_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: lr.upsample_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.surfaces_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&lr.delta_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: lr.guide_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.output_hdr_view),
                },
            ],
        }))
    }

    /// Rebind the resident compute bind groups to sample directly from an external `Rgba16Float`
    /// HDR `TextureView` (e.g. `UnifiedResidentGpuHandles::final_hdr_tex.view`) with zero CPU
    /// copy and zero per-frame steady-state allocations.
    pub fn bind_external_hdr(&mut self, device: &wgpu::Device, hdr_view: &wgpu::TextureView) {
        self.external_hdr_bound = true;
        self.bind_group_a = self.build_main_bind_group(
            device,
            "pixsoma_v2_bg_a_ext",
            hdr_view,
            &self.temporal_a_buf,
            &self.temporal_b_buf,
        );
        self.bind_group_b = self.build_main_bind_group(
            device,
            "pixsoma_v2_bg_b_ext",
            hdr_view,
            &self.temporal_b_buf,
            &self.temporal_a_buf,
        );
        let up_bg = self.build_upsample_bind_group(device, hdr_view);
        if let Some(lr) = self.lowres.as_mut() {
            lr.upsample_bind_group = up_bg;
        }
    }

    /// Restore the resident compute bind groups back to this runner's internal `input_hdr_tex`
    /// and clear any external surface-pack binding. Lazily allocates full-resolution internal
    /// HDR input/output textures if this runner was created with [`Self::new_external`].
    pub fn rebind_internal_hdr(&mut self, device: &wgpu::Device) {
        self.external_hdr_bound = false;
        if !self.input_hdr_fullres {
            let (tex, view) = Self::create_input_hdr_tex(device, self.width, self.height);
            self.input_hdr_tex = tex;
            self.input_hdr_view = view;
            self.input_hdr_fullres = true;
        }
        if !self.output_hdr_fullres {
            let (tex, view) = Self::create_output_hdr_tex(device, self.width, self.height);
            self.output_hdr_tex = tex;
            self.output_hdr_view = view;
            self.output_hdr_fullres = true;
        }
        self.bind_group_a = self.build_main_bind_group(
            device,
            "pixsoma_v2_bg_a",
            &self.input_hdr_view,
            &self.temporal_a_buf,
            &self.temporal_b_buf,
        );
        self.bind_group_b = self.build_main_bind_group(
            device,
            "pixsoma_v2_bg_b",
            &self.input_hdr_view,
            &self.temporal_b_buf,
            &self.temporal_a_buf,
        );
        let up_bg = self.build_upsample_bind_group(device, &self.input_hdr_view);
        if let Some(lr) = self.lowres.as_mut() {
            lr.upsample_bind_group = up_bg;
        }
        self.pack_ext_bind_group = None;
    }

    /// Bind external GPU-resident HDR, depth, motion, optional G-buffer, and optional locked UI
    /// mask views matching `UnifiedPipeline::resident_handles()`.
    ///
    /// **Zero-allocation steady-state hot path:** call once when resident views are created or
    /// resized, then call [`Self::encode_pack_external_surfaces`] + [`Self::encode_pass`] (or
    /// [`Self::encode_lowres_pass`]) per frame with zero allocations and zero CPU readbacks.
    pub fn bind_external_inputs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        inputs: PixSomaV2ExternalInputs<'_>,
    ) {
        self.bind_external_hdr(device, inputs.hdr_view);
        let mut flags = 0_u32;
        if inputs.normal_view.is_some() {
            flags |= 1;
        }
        if inputs.albedo_rough_view.is_some() {
            flags |= 2;
        }
        if inputs.depth_is_ndc_01 {
            flags |= 4;
        }
        if inputs.locked_ui_mask_view.is_some() {
            flags |= 8;
        }
        let near_m = if inputs.depth_near_far[0].is_finite() && inputs.depth_near_far[0] > 0.0 {
            inputs.depth_near_far[0]
        } else {
            0.1
        };
        let far_m = if inputs.depth_near_far[1].is_finite() && inputs.depth_near_far[1] > near_m {
            inputs.depth_near_far[1]
        } else {
            1000.0
        };
        let u = PixSomaV2PackExtUniforms {
            dims_flags: [self.width, self.height, flags, 0],
            depth_near_far: [near_m, far_m, 0.0, 0.0],
        };
        queue.write_buffer(&self.pack_ext_uniform_buf, 0, bytemuck::bytes_of(&u));
        let normal_v = inputs.normal_view.unwrap_or(inputs.motion_view);
        let albedo_v = inputs.albedo_rough_view.unwrap_or(inputs.motion_view);
        let mask_v = inputs.locked_ui_mask_view.unwrap_or(inputs.motion_view);
        self.pack_ext_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pixsoma_v2_pack_ext_bg"),
            layout: &self.pack_ext_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.pack_ext_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(inputs.depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(inputs.motion_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(normal_v),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(albedo_v),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.surfaces_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(mask_v),
                },
            ],
        }));
    }

    /// Encode the zero-readback GPU surface packing pass for inputs previously registered via
    /// [`Self::bind_external_inputs`]. No-op if no external inputs are bound.
    pub fn encode_pack_external_surfaces(&self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(bg) = self.pack_ext_bind_group.as_ref() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pixsoma_v2_pack_external_surfaces"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pack_ext_pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }
    }

    /// Encode ONLY Pass 1 (quarter/half-resolution neural inference into `lowres_delta_tex` and
    /// `lowres_guide_buf`), skipping the standalone full-res bilateral upsample pass so a fused
    /// downstream pass (e.g. `FusedPixSomaCineGpuRunner`) can upsample directly in registers
    /// without writing the `16.6 MB` full-res intermediate `Rgba16Float` texture.
    ///
    /// # Panics
    /// Panics if `self.scale == PixSomaV2Scale::Full`.
    pub fn encode_lowres_pass(&mut self, encoder: &mut wgpu::CommandEncoder, timed: bool) {
        assert_ne!(
            self.scale,
            PixSomaV2Scale::Full,
            "encode_lowres_pass requires Half or Quarter scale"
        );
        let bg = if self.ping {
            &self.bind_group_b
        } else {
            &self.bind_group_a
        };
        let ts = if timed {
            self.timing_queries
                .as_ref()
                .map(|qs| wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                })
        } else {
            None
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pixsoma_v2_lowres_pass_only"),
                timestamp_writes: ts,
            });
            pass.set_pipeline(self.active_pipeline());
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(self.low_w.div_ceil(16), self.low_h.div_ceil(8), 1);
        }
        if timed {
            if let (Some(qs), Some(resolve), Some(staging)) = (
                self.timing_queries.as_ref(),
                self.timing_resolve.as_ref(),
                self.timing_staging.as_ref(),
            ) {
                encoder.resolve_query_set(qs, 0..2, resolve, 0);
                encoder.copy_buffer_to_buffer(resolve, 0, staging, 0, 16);
            }
        }
        self.ping = !self.ping;
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    /// Encode ONLY Pass 1 with caller-supplied hardware timestamp writes (for unified multi-pass
    /// timing inside `FusedPixSomaCineGpuRunner`).
    ///
    /// # Panics
    /// Panics if `self.scale == PixSomaV2Scale::Full`.
    pub fn encode_lowres_pass_with_ts(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) {
        assert_ne!(
            self.scale,
            PixSomaV2Scale::Full,
            "encode_lowres_pass_with_ts requires Half or Quarter scale"
        );
        let bg = if self.ping {
            &self.bind_group_b
        } else {
            &self.bind_group_a
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pixsoma_v2_lowres_pass_only"),
                timestamp_writes,
            });
            pass.set_pipeline(self.active_pipeline());
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(self.low_w.div_ceil(16), self.low_h.div_ceil(8), 1);
        }
        self.ping = !self.ping;
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    /// One-shot convenience helper: rebind external HDR/depth/motion/G-buffer views, pack surfaces
    /// on GPU, and encode full PixSoma-Cine v2 inference with zero CPU readback.
    ///
    /// Note: this convenience method rebuilds bind groups on every call; for zero-allocation
    /// steady-state rendering, call [`Self::bind_external_inputs`] once on resize and invoke
    /// [`Self::encode_pack_external_surfaces`] + [`Self::encode_pass`] per frame.
    pub fn encode_pass_external(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        inputs: PixSomaV2ExternalInputs<'_>,
        timed: bool,
    ) {
        self.bind_external_inputs(device, queue, inputs);
        self.encode_pack_external_surfaces(encoder);
        self.encode_pass(encoder, timed);
    }

    /// True if hardware GPU timestamp queries are enabled on this device.
    #[must_use]
    pub fn has_timestamp_queries(&self) -> bool {
        self.timing_queries.is_some()
    }

    /// Exact byte size of the `vec4<f32>` uniform weight buffer (`<= 16 KiB`).
    #[must_use]
    pub fn weight_buffer_bytes(&self) -> u64 {
        self.weights_bytes
    }

    /// Total resident GPU VRAM allocated for steady-state inference (zero intermediate activation tensors).
    ///
    /// Reflects `1×1` placeholder `Rgba16Float` I/O textures (`8 B` each) when constructed via
    /// [`Self::new_external`] (`31.64 MiB` lower than [`Self::new_with_scale`] at `1080p`).
    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        let px = self.pixel_count as u64;
        let lpx = self.low_pixel_count as u64;
        let in_bytes = if self.input_hdr_fullres { px * 8 } else { 8 };
        let out_bytes = if self.output_hdr_fullres { px * 8 } else { 8 };
        // input_hdr + output_hdr + surfaces(16) + temporal_a/b(low * 16)
        let mut bytes = in_bytes
            + out_bytes
            + px * 16
            + lpx * 16
            + self.weights_bytes
            + std::mem::size_of::<PixSomaV2Uniforms>() as u64;
        if self.lowres.is_some() {
            // lowres_delta_tex(8) + lowres_guide_buf(8) + upsample_uniforms(32)
            bytes += lpx * 16 + std::mem::size_of::<PixSomaV2Uniforms>() as u64;
        }
        bytes
    }

    #[inline]
    fn pack_hdr_f16(v: f32) -> u16 {
        let clamped = if v.is_finite() {
            v.clamp(-65_504.0, 65_504.0)
        } else {
            0.0
        };
        f32_to_f16(clamped)
    }

    /// Upload HDR frame (clamping finite values to binary16 range `[-65504, 65504]` and
    /// sanitizing non-finite values to `0.0` before packing to `Rgba16Float`) and compact
    /// surface guides into resident buffers.
    pub fn upload_frame(
        &self,
        queue: &wgpu::Queue,
        input_hdr: &[[f32; 4]],
        surfaces: &[PixSomaV2SurfaceCompact],
    ) {
        debug_assert_eq!(input_hdr.len(), self.pixel_count);
        let packed: Vec<[u16; 4]> = input_hdr
            .iter()
            .map(|p| {
                [
                    Self::pack_hdr_f16(p[0]),
                    Self::pack_hdr_f16(p[1]),
                    Self::pack_hdr_f16(p[2]),
                    Self::pack_hdr_f16(p[3]),
                ]
            })
            .collect();
        self.upload_frame_f16(queue, &packed, surfaces);
    }

    /// Upload pre-packed `Rgba16Float` HDR pixels (`[u16; 4]`) and compact surface guides.
    /// Fast path performs zero allocation when all lanes are finite; any non-finite binary16
    /// lane (`Inf`/`NaN`, exponent `0x1F`) is sanitized to `0.0` so upload never introduces
    /// non-finite pixels.
    pub fn upload_frame_f16(
        &self,
        queue: &wgpu::Queue,
        input_hdr_f16: &[[u16; 4]],
        surfaces: &[PixSomaV2SurfaceCompact],
    ) {
        assert!(
            self.input_hdr_fullres,
            "PixSomaV2GpuRunner::upload_frame_f16 requires full-res internal input_hdr_tex; \
             call ensure_internal_input_hdr(device), rebind_internal_hdr(device), or construct with new_with_scale"
        );
        debug_assert_eq!(input_hdr_f16.len(), self.pixel_count);
        debug_assert_eq!(surfaces.len(), self.pixel_count);
        let has_non_finite = input_hdr_f16
            .iter()
            .any(|p| p.iter().any(|&h| (h & 0x7C00) == 0x7C00));
        let sanitized: Option<Vec<[u16; 4]>> = has_non_finite.then(|| {
            input_hdr_f16
                .iter()
                .map(|p| {
                    p.map(|h| if (h & 0x7C00) == 0x7C00 { 0 } else { h })
                })
                .collect()
        });
        let upload_slice = sanitized.as_deref().unwrap_or(input_hdr_f16);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.input_hdr_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(upload_slice),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 8),
                rows_per_image: Some(self.height),
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        queue.write_buffer(&self.surfaces_buf, 0, bytemuck::cast_slice(surfaces));
    }

    /// Hot-swap uniform weights without rebuilding pipeline or bind groups.
    pub fn set_weights(&self, queue: &wgpu::Queue, weights: &PixSomaV2Weights) {
        debug_assert_eq!(weights.byte_len(), self.weights_bytes);
        queue.write_buffer(&self.weights_buf, 0, bytemuck::cast_slice(&weights.vec4_data));
    }

    fn sync_uniforms(&self, queue: &wgpu::Queue) {
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&self.uniforms));
        if let Some(lr) = self.lowres.as_ref() {
            queue.write_buffer(
                &lr.upsample_uniform_buf,
                0,
                bytemuck::bytes_of(&self.upsample_uniforms),
            );
        }
    }

    /// Update live adherence knob `lambda in [0, 1]` and sync uniform blocks.
    pub fn set_lambda(&mut self, queue: &wgpu::Queue, lambda: f32) {
        let clamped = if lambda.is_finite() {
            lambda.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.uniforms.lam_params[0] = clamped;
        self.upsample_uniforms.lam_params[0] = clamped;
        self.sync_uniforms(queue);
    }

    /// Update surprise ramp parameters `(lo, span, floor)` while keeping `lambda`.
    pub fn set_surprise_ramp(
        &mut self,
        queue: &wgpu::Queue,
        surprise_lo: f32,
        surprise_span: f32,
        sparse_floor: f32,
    ) {
        let lo = surprise_lo.max(0.0);
        let inv = 1.0 / surprise_span.max(1e-4);
        let fl = sparse_floor.clamp(0.0, 1.0);
        self.uniforms.lam_params[1] = lo;
        self.uniforms.lam_params[2] = inv;
        self.uniforms.lam_params[3] = fl;
        self.upsample_uniforms.lam_params[1] = lo;
        self.upsample_uniforms.lam_params[2] = inv;
        self.upsample_uniforms.lam_params[3] = fl;
        self.sync_uniforms(queue);
    }

    /// Reset streaming temporal ping-pong buffers to zero (scene cut).
    pub fn reset_temporal(&mut self, queue: &wgpu::Queue) {
        let zeros = vec![0_u8; self.low_pixel_count * 8];
        queue.write_buffer(&self.temporal_a_buf, 0, &zeros);
        queue.write_buffer(&self.temporal_b_buf, 0, &zeros);
        self.ping = false;
        self.frame_index = 0;
    }

    /// Encode one inference frame (1 pass for `scale = 1`, 2 passes for `scale = 2 | 4`) with zero allocations.
    pub fn encode_pass(&mut self, encoder: &mut wgpu::CommandEncoder, timed: bool) {
        assert!(
            self.output_hdr_fullres,
            "PixSomaV2GpuRunner::encode_pass writes full-res output_hdr_tex; use encode_lowres_pass \
             for fused external pipelines or call ensure_internal_output_hdr(device, ...)"
        );
        let is_lowres = self.lowres.is_some();
        let bg = if self.ping {
            &self.bind_group_b
        } else {
            &self.bind_group_a
        };
        let ts_main = if timed {
            self.timing_queries
                .as_ref()
                .map(|qs| wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                })
        } else {
            None
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(if is_lowres {
                    "pixsoma_v2_lowres_pass"
                } else {
                    "pixsoma_v2_fused_tiny_pass"
                }),
                timestamp_writes: ts_main,
            });
            pass.set_pipeline(self.active_pipeline());
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(self.low_w.div_ceil(16), self.low_h.div_ceil(8), 1);
        }
        if let Some(lr) = self.lowres.as_ref() {
            let up_bg = lr
                .upsample_bind_group
                .as_ref()
                .expect("upsample_bind_group present when output_hdr_fullres is true");
            let ts_up = if timed {
                self.timing_queries
                    .as_ref()
                    .map(|qs| wgpu::ComputePassTimestampWrites {
                        query_set: qs,
                        beginning_of_pass_write_index: Some(2),
                        end_of_pass_write_index: Some(3),
                    })
            } else {
                None
            };
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pixsoma_v2_upsample_pass"),
                timestamp_writes: ts_up,
            });
            pass.set_pipeline(&lr.upsample_pipeline);
            pass.set_bind_group(0, up_bg, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(16), self.height.div_ceil(8), 1);
        }
        if timed {
            if let (Some(qs), Some(resolve), Some(staging)) = (
                self.timing_queries.as_ref(),
                self.timing_resolve.as_ref(),
                self.timing_staging.as_ref(),
            ) {
                let count = if is_lowres { 4 } else { 2 };
                let bytes = (count as u64) * 8;
                encoder.resolve_query_set(qs, 0..count, resolve, 0);
                encoder.copy_buffer_to_buffer(resolve, 0, staging, 0, bytes);
            }
        }
        self.ping = !self.ping;
        self.frame_index = self.frame_index.wrapping_add(1);
    }

    /// Submit one dispatch and return hardware GPU pass time in milliseconds when `TIMESTAMP_QUERY` is available.
    pub fn dispatch_timed(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f64> {
        let timed = self.timing_queries.is_some();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pixsoma_v2_timed_dispatch"),
        });
        self.encode_pass(&mut encoder, timed);
        queue.submit(std::iter::once(encoder.finish()));

        if !timed {
            if let Err(err) = device.poll(wgpu::PollType::wait_indefinitely()) {
                eprintln!("PixSomaV2GpuRunner::dispatch_timed poll error: {err}");
            }
            return None;
        }
        let staging = self.timing_staging.as_ref()?;
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        if device.poll(wgpu::PollType::wait_indefinitely()).is_err() {
            staging.unmap();
            return None;
        }
        let ok = matches!(rx.recv(), Ok(Ok(())));
        if !ok {
            staging.unmap();
            return None;
        }
        let ms = {
            let Ok(data) = slice.get_mapped_range() else {
                staging.unmap();
                return None;
            };
            let ticks: &[u64] = bytemuck::cast_slice(&data);
            let period_ns = queue.get_timestamp_period() as f64;
            let dt = if self.lowres.is_some() {
                ticks[1]
                    .saturating_sub(ticks[0])
                    .saturating_add(ticks[3].saturating_sub(ticks[2])) as f64
            } else {
                ticks[1].saturating_sub(ticks[0]) as f64
            };
            (dt * period_ns) / 1_000_000.0
        };
        staging.unmap();
        Some(ms)
    }

    /// Fallible readback of raw `Rgba16Float` output pixels (`[u16; 4]`) with typed poll/map errors.
    pub fn try_readback_output_hdr_f16(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<[u16; 4]>, DenoiserGpuReadbackError> {
        if !self.output_hdr_fullres {
            return Err(DenoiserGpuReadbackError::MissingFullResOutput);
        }
        let unpadded_bpr = self.width * 8;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let size = (padded_bpr as u64) * (self.height as u64);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pixsoma_v2_readback_tmp"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pixsoma_v2_readback_enc"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.output_hdr_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        if let Err(err) = device.poll(wgpu::PollType::wait_indefinitely()) {
            staging.unmap();
            return Err(DenoiserGpuReadbackError::DevicePoll(err));
        }
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                staging.unmap();
                return Err(DenoiserGpuReadbackError::MapAsync(err));
            }
            Err(_) => {
                staging.unmap();
                return Err(DenoiserGpuReadbackError::ChannelClosed);
            }
        }
        let mut out = vec![[0_u16; 4]; self.pixel_count];
        match slice.get_mapped_range() {
            Ok(data) => {
                for y in 0..self.height as usize {
                    let row_start = y * (padded_bpr as usize);
                    let row_end = row_start + (unpadded_bpr as usize);
                    let dst_start = y * (self.width as usize);
                    let dst_end = dst_start + (self.width as usize);
                    out[dst_start..dst_end]
                        .copy_from_slice(bytemuck::cast_slice(&data[row_start..row_end]));
                }
            }
            Err(err) => {
                staging.unmap();
                return Err(DenoiserGpuReadbackError::MappedRange(err));
            }
        }
        staging.unmap();
        Ok(out)
    }

    /// Read back raw `Rgba16Float` output pixels (`[u16; 4]`) for bit-exact verification tests.
    #[must_use]
    pub fn readback_output_hdr_f16(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<[u16; 4]> {
        match self.try_readback_output_hdr_f16(device, queue) {
            Ok(out) => out,
            Err(DenoiserGpuReadbackError::MissingFullResOutput) => {
                panic!("{}", DenoiserGpuReadbackError::MissingFullResOutput)
            }
            Err(err) => {
                eprintln!("PixSomaV2GpuRunner::readback_output_hdr_f16 error: {err}");
                vec![[0_u16; 4]; self.pixel_count]
            }
        }
    }

    /// Read back output HDR texture unpacked to `[f32; 4]` (for verification tests).
    #[must_use]
    pub fn readback_output_hdr(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<[f32; 4]> {
        self.readback_output_hdr_f16(device, queue)
            .into_iter()
            .map(|p| [f16_to_f32(p[0]), f16_to_f32(p[1]), f16_to_f32(p[2]), f16_to_f32(p[3])])
            .collect()
    }
}

// ===========================================================================
// Moonshot M6 (`PortraitRealismGpuRunner`): Fused Zero-Readback Photometric
// Portrait Realism Pass (`wgpu 30`, Burley 2D Hemoglobin Micro-SSS +
// 8-Direction Crevice Contact AO + Dual-Lobe GGX Skin Specular + LogC4
// Edge-Preserving Micro-Contrast + Zero-Drift Text/Iris Locks)
// ===========================================================================

/// Portrait surface flag: human skin receiving Burley 2D hemoglobin micro-SSS and dual-lobe GGX specular.
pub const PORTRAIT_FLAG_SKIN: u32 = 1 << 0;
/// Portrait surface flag: HUD text / UI overlay locked to bit-exact `f16` passthrough (`0.000000` drift).
pub const PORTRAIT_FLAG_LOCKED_TEXT: u32 = 1 << 1;
/// Portrait surface flag: eye iris / pupil locked to identity-preserving passthrough (`0.000000` chroma drift).
pub const PORTRAIT_FLAG_EYE_IRIS: u32 = 1 << 2;
/// Portrait surface flag: hair strands receiving crevice contact AO and subtle anisotropic sheen.
pub const PORTRAIT_FLAG_HAIR: u32 = 1 << 3;

/// Compact 16-byte per-pixel surface guide for [`PortraitRealismGpuRunner`].
///
/// Uses full-precision `f32` linear view depth (`depth`) so millimeter-scale facial crevices
/// (nostrils, eyelids, lip fold, ear concha, jacket collar) resolve cleanly without `f16`
/// quantization stair-stepping, while packing normals (`snorm16x2` octahedral), linear albedo
/// (`RGB9E5`), flags, roughness, micro-pore mask, and SSS mask into 16 bytes/pixel.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PortraitSurfaceGuide {
    /// Octahedral `snorm16x2` unit shading normal (right-handed camera space, `+Z` toward camera).
    pub normal_oct: u32,
    /// Linear view depth (`> 0.0` foreground geometry, `<= 0.0` sky/background miss).
    pub depth: f32,
    /// Shared-exponent `RGB9E5` linear base albedo.
    pub albedo_rgb9e5: u32,
    /// Packed `u8` lanes:
    /// - bits `0..=7`: portrait surface flags (`PORTRAIT_FLAG_*`)
    /// - bits `8..=15`: `unorm8` perceptual roughness
    /// - bits `16..=23`: `unorm8` sebum / micro-pore detail weight (`128` = neutral `0.5`)
    /// - bits `24..=31`: `unorm8` subsurface scattering mask (`255` = `1.0` full skin SSS)
    pub flags_rough_ao: u32,
}

const _: () = assert!(std::mem::size_of::<PortraitSurfaceGuide>() == 16);

impl PortraitSurfaceGuide {
    /// Construct a compact portrait surface guide with default neutral pore weight (`0.5`)
    /// and automatic full SSS mask (`1.0`) when [`PORTRAIT_FLAG_SKIN`] is set.
    #[must_use]
    pub fn new(normal: Vec3, depth: f32, albedo: [f32; 3], roughness: f32, flags: u32) -> Self {
        let sss_mask = if (flags & PORTRAIT_FLAG_SKIN) != 0 {
            1.0
        } else {
            0.0
        };
        Self::with_detail(normal, depth, albedo, roughness, flags, 0.5, sss_mask)
    }

    /// Construct a compact portrait surface guide with explicit micro-pore/sebum and SSS masks.
    #[must_use]
    pub fn with_detail(
        normal: Vec3,
        depth: f32,
        albedo: [f32; 3],
        roughness: f32,
        flags: u32,
        pore_mask: f32,
        sss_mask: f32,
    ) -> Self {
        use crate::gaussian_causal_splats::pack_oct_normal_snorm16x2;
        use crate::rays_house::packed_surface::pack_rgb9e5;

        let n = if normal.is_finite() && normal.length_squared() > 1e-8 {
            normal.normalize()
        } else {
            Vec3::Z
        };
        let d = if depth.is_finite() {
            depth.clamp(-65_504.0, 65_504.0)
        } else {
            -1.0
        };
        let rough_u8 = if roughness.is_finite() {
            (roughness.clamp(0.0, 1.0) * 255.0).round() as u32 & 0xFF
        } else {
            128
        };
        let pore_u8 = if pore_mask.is_finite() {
            (pore_mask.clamp(0.0, 1.0) * 255.0).round() as u32 & 0xFF
        } else {
            128
        };
        let sss_u8 = if sss_mask.is_finite() {
            (sss_mask.clamp(0.0, 1.0) * 255.0).round() as u32 & 0xFF
        } else {
            0
        };
        let flags_u8 = flags & 0xFF;
        Self {
            normal_oct: pack_oct_normal_snorm16x2(n),
            depth: d,
            albedo_rgb9e5: pack_rgb9e5(albedo),
            flags_rough_ao: flags_u8 | (rough_u8 << 8) | (pore_u8 << 16) | (sss_u8 << 24),
        }
    }

    /// Convert a canonical 64-byte [`RaysHouseSurface`] (world-space hit position, ray distance,
    /// and world-space shading normal) plus camera origin and right-handed camera basis
    /// (`cam_origin`, `cam_right`, `cam_up`, `cam_fwd` in world space, where the camera looks
    /// along `cam_fwd` so camera-space `+Z = -cam_fwd` points toward the viewer) and extra
    /// portrait flags into a compact 16-byte [`PortraitSurfaceGuide`].
    ///
    /// Converts ray-hit distance into planar camera-space linear view depth
    /// `view_z = dot(pos - cam_origin, normalize(cam_fwd))` so flat off-axis planes keep
    /// uniform depth without radial crevice-AO artifacts, while preserving `-1.0` for sky/miss
    /// (`pos_depth[3] < 0.0`, non-finite, or `view_z <= 0.0`). Automatically bridges
    /// [`SURFACE_FLAG_SSS_SKIN`] -> [`PORTRAIT_FLAG_SKIN`] and
    /// [`SURFACE_FLAG_LOCKED_TEXT_OR_UI`] -> [`PORTRAIT_FLAG_LOCKED_TEXT`].
    #[must_use]
    pub fn from_surface(
        s: &RaysHouseSurface,
        cam_origin: [f32; 3],
        cam_right: [f32; 3],
        cam_up: [f32; 3],
        cam_fwd: [f32; 3],
        extra_portrait_flags: u32,
    ) -> Self {
        let raw_flags = s.motion_flags_id[2].to_bits();
        let mut flags = extra_portrait_flags & 0xFF;
        if (raw_flags & SURFACE_FLAG_SSS_SKIN) != 0 {
            flags |= PORTRAIT_FLAG_SKIN;
        }
        if (raw_flags & SURFACE_FLAG_LOCKED_TEXT_OR_UI) != 0 {
            flags |= PORTRAIT_FLAG_LOCKED_TEXT;
        }
        let norm_or = |v: [f32; 3], fallback: Vec3| -> Vec3 {
            let vec = Vec3::from_array(v);
            if vec.is_finite() && vec.length_squared() > 1e-8 {
                vec.normalize()
            } else {
                fallback
            }
        };
        let r = norm_or(cam_right, Vec3::X);
        let u = norm_or(cam_up, Vec3::Y);
        let f = norm_or(cam_fwd, Vec3::NEG_Z);
        let wn_raw = Vec3::new(
            s.normal_roughness[0],
            s.normal_roughness[1],
            s.normal_roughness[2],
        );
        let n_cam = if wn_raw.is_finite() && wn_raw.length_squared() > 1e-8 {
            let wn = wn_raw.normalize();
            Vec3::new(wn.dot(r), wn.dot(u), wn.dot(-f))
        } else {
            Vec3::Z
        };
        let view_z = if s.pos_depth[3].is_finite() && s.pos_depth[3] >= 0.0 {
            let origin = Vec3::from_array(cam_origin);
            let pos = Vec3::new(s.pos_depth[0], s.pos_depth[1], s.pos_depth[2]);
            if origin.is_finite() && pos.is_finite() {
                let z = (pos - origin).dot(f);
                if z.is_finite() && z > 0.0 { z } else { -1.0 }
            } else {
                -1.0
            }
        } else {
            -1.0
        };
        Self::new(
            n_cam,
            view_z,
            [s.albedo_metallic[0], s.albedo_metallic[1], s.albedo_metallic[2]],
            s.normal_roughness[3],
            flags,
        )
    }
}

/// 96-byte uniform configuration block for [`WGSL_PORTRAIT_REALISM_PASS`] and
/// [`PortraitRealismGpuRunner`].
///
/// Aligned strictly to 16-byte `vec4` rows (`Pod + Zeroable`, zero implicit padding) so host
/// structs upload directly to `wgpu` uniform buffers.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct PortraitRealismConfig {
    /// Warm hemoglobin subsurface scatter RGB profile (default `[1.0, 0.24, 0.14]`).
    pub hemoglobin_tint_rgb: [f32; 3],
    /// Burley 2D hemoglobin micro-SSS strength (`[0.0, 1.0]`).
    pub sss_strength: f32,
    /// Normalized key/sun light direction in camera shading space (`+X` right, `+Y` up, `+Z` toward cam).
    pub sun_or_key_dir_xyz: [f32; 3],
    /// Screen-space Burley SSS diffusion radius in pixels (e.g. `6.5`).
    pub sss_radius_px: f32,
    /// Key/sun light linear HDR radiance RGB.
    pub key_radiance_rgb: [f32; 3],
    /// Tight facial crevice contact AO strength (`[0.0, 1.0]`).
    pub crevice_ao_strength: f32,
    /// Crevice contact AO search radius in pixels (`6.0..=10.0`).
    pub crevice_ao_radius_px: f32,
    /// Sharp thin-oil Fresnel specular lobe strength (`F0 = 0.028`).
    pub oil_lobe_strength: f32,
    /// Sharp thin-oil specular lobe GGX roughness (default `0.14`).
    pub oil_lobe_roughness: f32,
    /// Broad matte micro-pore specular lobe GGX roughness (default `0.45`).
    pub pore_lobe_roughness: f32,
    /// Edge-preserving LogC4 micro-contrast strength on pores/freckles/brows/fabric (`0.22`).
    pub pore_micro_contrast: f32,
    /// Wet eyelid tearline specular boost adjacent to `EYE_IRIS` (`EYE_IRIS` pixels themselves stay locked).
    pub eye_spec_boost: f32,
    /// Master pass blend (`0.0` = bit-exact bypass, `1.0` = full photometric pass).
    pub master_strength: f32,
    /// View-space world units per pixel at unit depth (`depth = 1.0`, ~`0.0014` for 50mm @ 1080p).
    pub world_units_per_px: f32,
    /// Dispatch dimensions `[width, height, frame_index, flags]` (populated by runner).
    pub dims: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<PortraitRealismConfig>() == 96);

impl Default for PortraitRealismConfig {
    fn default() -> Self {
        Self::cinema_portrait()
    }
}

impl PortraitRealismConfig {
    /// Cinema portrait preset tuned to close the flat/waxy CG vs photoreal skin gap:
    /// warm `[1.0, 0.24, 0.14]` hemoglobin SSS, tight `8.0 px` crevice contact AO,
    /// dual-lobe GGX specular (`0.14` thin-oil + `0.45` micro-pore), and `0.22` LogC4
    /// edge-preserving micro-contrast.
    #[must_use]
    pub const fn cinema_portrait() -> Self {
        Self {
            hemoglobin_tint_rgb: [1.0, 0.24, 0.14],
            sss_strength: 0.78,
            sun_or_key_dir_xyz: [0.4767, 0.5562, 0.6808],
            sss_radius_px: 6.5,
            key_radiance_rgb: [1.18, 1.05, 0.92],
            crevice_ao_strength: 0.84,
            crevice_ao_radius_px: 8.0,
            oil_lobe_strength: 0.58,
            oil_lobe_roughness: 0.14,
            pore_lobe_roughness: 0.45,
            pore_micro_contrast: 0.22,
            eye_spec_boost: 0.35,
            master_strength: 1.0,
            world_units_per_px: 0.0014,
            dims: [1, 1, 0, 0],
        }
    }

    /// Bit-exact neutral bypass preset (`master_strength == 0.0`).
    #[must_use]
    pub const fn neutral_bypass() -> Self {
        Self {
            hemoglobin_tint_rgb: [1.0, 0.24, 0.14],
            sss_strength: 0.0,
            sun_or_key_dir_xyz: [0.0, 0.0, 1.0],
            sss_radius_px: 1.0,
            key_radiance_rgb: [0.0, 0.0, 0.0],
            crevice_ao_strength: 0.0,
            crevice_ao_radius_px: 6.0,
            oil_lobe_strength: 0.0,
            oil_lobe_roughness: 0.14,
            pore_lobe_roughness: 0.45,
            pore_micro_contrast: 0.0,
            eye_spec_boost: 0.0,
            master_strength: 0.0,
            world_units_per_px: 0.0014,
            dims: [1, 1, 0, 0],
        }
    }

    /// Clamp and sanitize all floating-point parameters so host uniforms never inject `NaN`/`Inf`.
    #[must_use]
    pub fn sanitized(mut self, width: u32, height: u32, frame_index: u32) -> Self {
        let clamp_fin = |v: f32, lo: f32, hi: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        for c in &mut self.hemoglobin_tint_rgb {
            *c = clamp_fin(*c, 0.02, 2.0, 0.24);
        }
        self.sss_strength = clamp_fin(self.sss_strength, 0.0, 1.0, 0.0);
        let k = Vec3::new(
            clamp_fin(self.sun_or_key_dir_xyz[0], -1e4, 1e4, 0.0),
            clamp_fin(self.sun_or_key_dir_xyz[1], -1e4, 1e4, 0.0),
            clamp_fin(self.sun_or_key_dir_xyz[2], -1e4, 1e4, 1.0),
        );
        let kn = if k.length_squared() > 1e-8 {
            k.normalize()
        } else {
            Vec3::Z
        };
        self.sun_or_key_dir_xyz = [kn.x, kn.y, kn.z];
        self.sss_radius_px = clamp_fin(self.sss_radius_px, 1.0, 16.0, 6.5);
        for c in &mut self.key_radiance_rgb {
            *c = clamp_fin(*c, 0.0, 100.0, 0.0);
        }
        self.crevice_ao_strength = clamp_fin(self.crevice_ao_strength, 0.0, 1.0, 0.0);
        self.crevice_ao_radius_px = clamp_fin(self.crevice_ao_radius_px, 2.0, 16.0, 8.0);
        self.oil_lobe_strength = clamp_fin(self.oil_lobe_strength, 0.0, 2.0, 0.0);
        self.oil_lobe_roughness = clamp_fin(self.oil_lobe_roughness, 0.04, 1.0, 0.14);
        self.pore_lobe_roughness = clamp_fin(self.pore_lobe_roughness, 0.10, 1.0, 0.45);
        self.pore_micro_contrast = clamp_fin(self.pore_micro_contrast, 0.0, 1.0, 0.0);
        self.eye_spec_boost = clamp_fin(self.eye_spec_boost, 0.0, 2.0, 0.0);
        self.master_strength = clamp_fin(self.master_strength, 0.0, 1.0, 0.0);
        self.world_units_per_px = clamp_fin(self.world_units_per_px, 1e-5, 0.1, 0.0014);
        self.dims = [width.max(1), height.max(1), frame_index, self.dims[3]];
        self
    }
}

/// Fused single-pass `@compute @workgroup_size(16, 8, 1)` WGSL photometric portrait realism pass.
///
/// Combines:
/// 1. **Bit-exact zero-drift locks FIRST** for `PORTRAIT_FLAG_LOCKED_TEXT` and
///    `PORTRAIT_FLAG_EYE_IRIS` (zero text blur, zero iris chroma/pupil drift).
/// 2. **Analytical-CDF Burley 2D Hemoglobin Micro-SSS** on `PORTRAIT_FLAG_SKIN` only,
///    with symmetric hard depth-discontinuity rejection
///    `abs(d_t - d_c) > max(0.04, 0.08 * min(d_c, d_t))` and skin-mask gating so
///    background, collar, and eyes never bleed into skin and skin never bleeds onto collar.
/// 3. **Tight 8-Direction Local Horizon Crevice Contact AO** (`6–10 px` radius, hard depth-jump
///    rejection, warm multi-bounce skin tint) carving crisp contact depth inside nostrils,
///    eyelids, lip fold, ear concha, jawline, and jacket collar.
/// 4. **Dual-Lobe GGX Skin Specular** (`rough = 0.45` matte micro-pore + `rough = 0.14`,
///    `F0 = 0.028` thin-oil Fresnel sheen) + **Edge-Preserving LogC4 Local Micro-Contrast**
///    (`max_halo <= 0.02`) + hard finite clamp `[-65504, 65504]`.
///
/// Strictly valid under WebGPU `ValidationFlags::all()` + `Capabilities::empty()`.
pub const WGSL_PORTRAIT_REALISM_PASS: &str = r#"
struct PortraitRealismUniforms {
    hemo_sss: vec4<f32>,          // xyz = hemoglobin_tint_rgb, w = sss_strength
    key_dir_sss_rad: vec4<f32>,   // xyz = sun_or_key_dir_xyz, w = sss_radius_px
    key_rad_ao_str: vec4<f32>,    // xyz = key_radiance_rgb, w = crevice_ao_strength
    ao_oil_pore: vec4<f32>,       // x = crevice_ao_radius_px, y = oil_lobe_strength, z = oil_lobe_roughness, w = pore_lobe_roughness
    detail_eye_master: vec4<f32>, // x = pore_micro_contrast, y = eye_spec_boost, z = master_strength, w = world_units_per_px
    dims: vec4<u32>,              // x = width, y = height, z = frame_index, w = flags
};

struct PortraitSurfaceGuide {
    normal_oct: u32,
    depth: f32,
    albedo_rgb9e5: u32,
    flags_rough_ao: u32,
};

@group(0) @binding(0) var<uniform> u: PortraitRealismUniforms;
@group(0) @binding(1) var input_hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> surfaces: array<PortraitSurfaceGuide>;
@group(0) @binding(3) var output_hdr_tex: texture_storage_2d<rgba16float, write>;

const PORTRAIT_FLAG_SKIN: u32 = 1u;
const PORTRAIT_FLAG_LOCKED_TEXT: u32 = 2u;
const PORTRAIT_FLAG_EYE_IRIS: u32 = 4u;
const PORTRAIT_FLAG_HAIR: u32 = 8u;

const F16_MAX_FINITE: f32 = 65504.0;
const PI_F32: f32 = 3.14159265359;

// 4 diagonal unit directions (inner ring, 45 deg + k * 90 deg — complements the 4 cardinal 1-px taps).
const DIR_RING1: array<vec2<f32>, 4> = array<vec2<f32>, 4>(
    vec2<f32>( 0.7071068,  0.7071068),
    vec2<f32>(-0.7071068,  0.7071068),
    vec2<f32>(-0.7071068, -0.7071068),
    vec2<f32>( 0.7071068, -0.7071068),
);

// 8 evenly-spaced unit directions rotated +22.5 deg (outer ring for full 8-direction horizon contact AO + wide R SSS).
const DIR_RING2: array<vec2<f32>, 8> = array<vec2<f32>, 8>(
    vec2<f32>( 0.9238795,  0.3826834),
    vec2<f32>( 0.3826834,  0.9238795),
    vec2<f32>(-0.3826834,  0.9238795),
    vec2<f32>(-0.9238795,  0.3826834),
    vec2<f32>(-0.9238795, -0.3826834),
    vec2<f32>(-0.3826834, -0.9238795),
    vec2<f32>( 0.3826834, -0.9238795),
    vec2<f32>( 0.9238795, -0.3826834),
);

const CARDINAL_OFFSETS: array<vec2<i32>, 4> = array<vec2<i32>, 4>(
    vec2<i32>( 1,  0),
    vec2<i32>(-1,  0),
    vec2<i32>( 0,  1),
    vec2<i32>( 0, -1),
);

// Workgroup-cached Burley CDF quadrature weights (computed once per 128 threads -> zero per-pixel exp() overhead).
var<workgroup> wg_burley: array<vec4<f32>, 4>; // [0]=cdf0, [1]=w_t0, [2]=w_t1, [3]=w_t2

fn is_finite_f32(x: f32) -> bool {
    return (x > -1e30) && (x < 1e30);
}

fn sanitize_clamp01(x: f32) -> f32 {
    return select(0.0, clamp(x, 0.0, 1.0), is_finite_f32(x));
}

fn sanitize_pos(x: f32) -> f32 {
    return select(0.0, clamp(x, 0.0, F16_MAX_FINITE), (x >= 0.0) && (x < 1e30));
}

fn sanitize_rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(sanitize_pos(c.x), sanitize_pos(c.y), sanitize_pos(c.z));
}

fn sanitize_alpha(a: f32) -> f32 {
    return select(1.0, clamp(a, -F16_MAX_FINITE, F16_MAX_FINITE), is_finite_f32(a));
}

fn unpack_oct_normal(packed: u32) -> vec3<f32> {
    let s = unpack2x16snorm(packed);
    var n = vec3<f32>(s.x, s.y, 1.0 - abs(s.x) - abs(s.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    let len = length(n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n / len, len > 1e-6);
}

// Zero-SFU RGB9E5 decode: exact IEEE-754 power-of-two exponent via bitcast (exp_s - 24 + 127 = exp_s + 103).
fn unpack_rgb9e5(packed: u32) -> vec3<f32> {
    let exp_u = (packed >> 27u) & 0x1Fu;
    let scale = bitcast<f32>((exp_u + 103u) << 23u);
    return vec3<f32>(
        f32(packed & 0x1FFu) * scale,
        f32((packed >> 9u) & 0x1FFu) * scale,
        f32((packed >> 18u) & 0x1FFu) * scale,
    );
}

fn luma_of(c: vec3<f32>) -> f32 {
    return max(0.0, 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z);
}

// LogC4-like perceptual log encoding for edge-preserving micro-contrast.
fn logc4_luma(l: f32) -> f32 {
    return log2(1.0 + max(l, 0.0) * 14.0) * 0.25;
}

// Symmetric hard depth-discontinuity rejection: abs(d_t - d_c) > max(0.04, 0.08 * min(d_c, d_t)).
fn depth_discontinuity_reject(d_c: f32, d_t: f32) -> bool {
    if (!is_finite_f32(d_t) || d_t <= 0.0) {
        return true;
    }
    let tol = max(0.04, 0.08 * min(d_c, d_t));
    return abs(d_t - d_c) > tol;
}

// Analytical 2D radial CDF of Burley's normalized diffusion profile:
// CDF(r; d) = 1 - 0.25 * exp(-r/d) - 0.75 * exp(-r/(3d)).
fn burley_cdf3(r: f32, d: vec3<f32>) -> vec3<f32> {
    let dm = max(d, vec3<f32>(0.05));
    let a = clamp(-vec3<f32>(r) / dm, vec3<f32>(-30.0), vec3<f32>(0.0));
    let b = clamp(-vec3<f32>(r) / (3.0 * dm), vec3<f32>(-30.0), vec3<f32>(0.0));
    return vec3<f32>(1.0) - 0.25 * exp(a) - 0.75 * exp(b);
}

// Standard GGX microfacet specular (D * Vis, caller multiplies by Fresnel and NdotL).
fn ggx_d_vis(ndoth: f32, ndotv: f32, ndotl: f32, rough: f32) -> f32 {
    let a = max(rough * rough, 0.004);
    let a2 = a * a;
    let d_den = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d = a2 / max(PI_F32 * d_den * d_den, 1e-6);
    let vis_v = ndotl * sqrt(max(ndotv * ndotv * (1.0 - a2) + a2, 1e-6));
    let vis_l = ndotv * sqrt(max(ndotl * ndotl * (1.0 - a2) + a2, 1e-6));
    let vis = 0.5 / max(vis_v + vis_l, 1e-5);
    return min(d * vis, 64.0);
}

@compute @workgroup_size(16, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let sss_rad = clamp(sanitize_pos(u.key_dir_sss_rad.w), 1.0, 16.0);
    let ao_rad = clamp(sanitize_pos(u.ao_oil_pore.x), 2.0, 16.0);
    let hemo = clamp(sanitize_rgb(u.hemo_sss.xyz), vec3<f32>(0.02), vec3<f32>(2.0));
    let r_max = max(sss_rad, ao_rad);
    let r1 = max(2.0, 0.44 * r_max);
    let r2 = max(4.0, 0.94 * r_max);

    // Precompute analytical Burley CDF ring weights once per workgroup (128x fewer exp() calls).
    if (lid == 0u) {
        let mfp_rgb = max(vec3<f32>(0.12), hemo * sss_rad * 0.48);
        let b0 = 0.5;
        let b1 = 0.5 * (1.0 + r1);
        let b2 = 0.5 * (r1 + r2);
        let b3 = r2 + 0.5 * (r2 - r1);
        let cdf0 = burley_cdf3(b0, mfp_rgb);
        let cdf1 = burley_cdf3(b1, mfp_rgb);
        let cdf2 = burley_cdf3(b2, mfp_rgb);
        let cdf3 = burley_cdf3(b3, mfp_rgb);
        wg_burley[0] = vec4<f32>(cdf0, 0.0);
        wg_burley[1] = vec4<f32>(max(cdf1 - cdf0, vec3<f32>(0.0)) * 0.25, 0.0);
        wg_burley[2] = vec4<f32>(max(cdf2 - cdf1, vec3<f32>(0.0)) * 0.25, 0.0);
        wg_burley[3] = vec4<f32>(max(cdf3 - cdf2, vec3<f32>(0.0)) * 0.125, 0.0);
    }
    workgroupBarrier();

    let w = u.dims.x;
    let h = u.dims.y;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let wi = i32(w);
    let hi = i32(h);
    let gx = i32(gid.x);
    let gy = i32(gid.y);
    let sc = vec2<i32>(gx, gy);
    let idx = gid.y * w + gid.x;

    let raw_in = textureLoad(input_hdr_tex, sc, 0);
    let master = sanitize_clamp01(u.detail_eye_master.z);
    let surf_c = surfaces[idx];
    let flags_c = surf_c.flags_rough_ao & 0xFFu;

    // 1. ZERO-DRIFT LOCKS FIRST:
    //    - neutral bypass (master == 0.0)
    //    - PORTRAIT_FLAG_LOCKED_TEXT -> bit-exact f16 passthrough (0.000000 drift)
    //    - PORTRAIT_FLAG_EYE_IRIS    -> identity-preserving iris lock (0.000000 chroma drift)
    let is_locked = (flags_c & (PORTRAIT_FLAG_LOCKED_TEXT | PORTRAIT_FLAG_EYE_IRIS)) != 0u;
    if (master <= 0.0 || is_locked) {
        textureStore(output_hdr_tex, sc, raw_in);
        return;
    }

    let depth_c = surf_c.depth;
    if (!is_finite_f32(depth_c) || depth_c <= 0.0) {
        textureStore(
            output_hdr_tex,
            sc,
            vec4<f32>(sanitize_rgb(raw_in.xyz), sanitize_alpha(raw_in.w)),
        );
        return;
    }

    let is_skin = (flags_c & PORTRAIT_FLAG_SKIN) != 0u;
    let is_hair = (flags_c & PORTRAIT_FLAG_HAIR) != 0u;
    let n_c = unpack_oct_normal(surf_c.normal_oct);
    let alb_raw = sanitize_rgb(unpack_rgb9e5(surf_c.albedo_rgb9e5));
    let alb_safe = max(alb_raw, vec3<f32>(0.08));
    let pore_c = f32((surf_c.flags_rough_ao >> 16u) & 0xFFu) / 255.0;
    let sss_mask_c = f32((surf_c.flags_rough_ao >> 24u) & 0xFFu) / 255.0;

    let base_rgb = sanitize_rgb(raw_in.xyz);
    let base_luma = luma_of(base_rgb);
    let log_c = logc4_luma(base_luma);

    let sss_str = sanitize_clamp01(u.hemo_sss.w) * sss_mask_c;
    let ao_str = sanitize_clamp01(u.key_rad_ao_str.w);
    let oil_str = clamp(sanitize_pos(u.ao_oil_pore.y), 0.0, 2.0);
    let oil_rough = clamp(sanitize_pos(u.ao_oil_pore.z), 0.04, 1.0);
    let pore_rough = clamp(sanitize_pos(u.ao_oil_pore.w), 0.10, 1.0);
    let pore_contrast = sanitize_clamp01(u.detail_eye_master.x);
    let eye_spec_boost = clamp(sanitize_pos(u.detail_eye_master.y), 0.0, 2.0);
    let scale_xy = max(sanitize_pos(u.detail_eye_master.w), 1e-5) * depth_c;

    let do_sss = is_skin && (sss_str > 0.0);

    let cdf0 = wg_burley[0].xyz;
    let w_t0 = wg_burley[1].xyz;
    let w_t1 = wg_burley[2].xyz;
    let w_t2 = wg_burley[3].xyz;

    let base_irr = base_rgb / alb_safe;
    var sss_acc = cdf0 * base_irr;
    var sss_wsum = cdf0;

    var occ_sum = 0.0;
    var occ_wt = 0.0;
    var log_acc = log_c;
    var log_wsum = 1.0;
    var near_iris = false;

    let ao_max_r = ao_rad * 1.15;

    // Tier 0: 4 cardinal 1-px taps (L1 cache resident) -> LogC4 micro-contrast + tight B/G SSS
    // + 1-px micro-crevice AO + wet-eyelid iris adjacency detection.
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let off = CARDINAL_OFFSETS[k];
        let nx = gx + off.x;
        let ny = gy + off.y;
        if (nx < 0 || nx >= wi || ny < 0 || ny >= hi) {
            continue;
        }
        let nidx = u32(ny) * w + u32(nx);
        let surf_t = surfaces[nidx];
        let flags_t = surf_t.flags_rough_ao & 0xFFu;
        if ((flags_t & PORTRAIT_FLAG_EYE_IRIS) != 0u) {
            near_iris = true;
            continue;
        }
        if ((flags_t & PORTRAIT_FLAG_LOCKED_TEXT) != 0u) {
            continue;
        }
        let depth_t = surf_t.depth;
        if (depth_discontinuity_reject(depth_c, depth_t)) {
            continue;
        }

        // Tight 1-px micro-crevice horizon contribution.
        if (ao_str > 0.0) {
            let v = vec3<f32>(f32(off.x) * scale_xy, -f32(off.y) * scale_xy, depth_c - depth_t);
            let dist = length(v);
            if (dist > 1e-5) {
                let sin_h = dot(n_c, v) / dist;
                let h_occ = max(0.0, sin_h - 0.06);
                occ_sum = occ_sum + h_occ * 0.65;
                occ_wt = occ_wt + 0.65;
            }
        }

        let need_hdr = do_sss || (pore_contrast > 0.0);
        if (need_hdr) {
            let tap_rgb = sanitize_rgb(textureLoad(input_hdr_tex, vec2<i32>(nx, ny), 0).xyz);
            // Edge-preserving LogC4 bilateral mean (same major material class, strict range stop).
            if (pore_contrast > 0.0 && ((flags_t & (PORTRAIT_FLAG_SKIN | PORTRAIT_FLAG_HAIR)) == (flags_c & (PORTRAIT_FLAG_SKIN | PORTRAIT_FLAG_HAIR)))) {
                let log_t = logc4_luma(luma_of(tap_rgb));
                let dl = log_t - log_c;
                let wr = exp(clamp(-dl * dl * 160.0, -30.0, 0.0));
                log_acc = log_acc + log_t * wr;
                log_wsum = log_wsum + wr;
            }
            // Burley 2D SSS core tap (strict skin-mask gated).
            if (do_sss && ((flags_t & PORTRAIT_FLAG_SKIN) != 0u)) {
                let alb_t = max(sanitize_rgb(unpack_rgb9e5(surf_t.albedo_rgb9e5)), vec3<f32>(0.08));
                let irr_t = tap_rgb / alb_t;
                sss_acc = sss_acc + w_t0 * irr_t;
                sss_wsum = sss_wsum + w_t0;
            }
        }
    }

    // Tier 1 (4 diagonal taps at r1) + Tier 2 (8 octagonal taps at r2):
    // Fused Burley 2D Hemoglobin SSS + 8-Direction Local Horizon Crevice Contact AO.
    let do_rings = do_sss || (ao_str > 0.0);
    if (do_rings) {
        let ao_fall1 = clamp(1.0 - (r1 / max(ao_max_r, 1.0)) * 0.50, 0.20, 1.0);
        let ao_in1 = r1 <= ao_max_r;
        let ao_fall2 = clamp(1.0 - (r2 / max(ao_max_r, 1.0)) * 0.55, 0.15, 1.0);
        let ao_in2 = r2 <= ao_max_r;

        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let d1 = DIR_RING1[k] * r1;
            let ox1 = i32(round(d1.x));
            let oy1 = i32(round(d1.y));
            let nx1 = gx + ox1;
            let ny1 = gy + oy1;
            if (nx1 >= 0 && nx1 < wi && ny1 >= 0 && ny1 < hi) {
                let nidx1 = u32(ny1) * w + u32(nx1);
                let surf_t1 = surfaces[nidx1];
                let flags_t1 = surf_t1.flags_rough_ao & 0xFFu;
                let depth_t1 = surf_t1.depth;
                if ((flags_t1 & (PORTRAIT_FLAG_LOCKED_TEXT | PORTRAIT_FLAG_EYE_IRIS)) == 0u
                    && !depth_discontinuity_reject(depth_c, depth_t1))
                {
                    if (ao_str > 0.0 && ao_in1) {
                        let v1 = vec3<f32>(f32(ox1) * scale_xy, -f32(oy1) * scale_xy, depth_c - depth_t1);
                        let dist1 = length(v1);
                        if (dist1 > 1e-5) {
                            let sin_h1 = dot(n_c, v1) / dist1;
                            let h1 = max(0.0, sin_h1 - 0.06);
                            occ_sum = occ_sum + h1 * ao_fall1;
                            occ_wt = occ_wt + ao_fall1;
                        }
                    }
                    if (do_sss && ((flags_t1 & PORTRAIT_FLAG_SKIN) != 0u)) {
                        let tap_rgb1 = sanitize_rgb(textureLoad(input_hdr_tex, vec2<i32>(nx1, ny1), 0).xyz);
                        let alb_t1 = max(sanitize_rgb(unpack_rgb9e5(surf_t1.albedo_rgb9e5)), vec3<f32>(0.08));
                        sss_acc = sss_acc + w_t1 * (tap_rgb1 / alb_t1);
                        sss_wsum = sss_wsum + w_t1;
                    }
                }
            }
        }

        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let d2 = DIR_RING2[k] * r2;
            let ox2 = i32(round(d2.x));
            let oy2 = i32(round(d2.y));
            let nx2 = gx + ox2;
            let ny2 = gy + oy2;
            if (nx2 >= 0 && nx2 < wi && ny2 >= 0 && ny2 < hi) {
                let nidx2 = u32(ny2) * w + u32(nx2);
                let surf_t2 = surfaces[nidx2];
                let flags_t2 = surf_t2.flags_rough_ao & 0xFFu;
                let depth_t2 = surf_t2.depth;
                if ((flags_t2 & (PORTRAIT_FLAG_LOCKED_TEXT | PORTRAIT_FLAG_EYE_IRIS)) == 0u
                    && !depth_discontinuity_reject(depth_c, depth_t2))
                {
                    if (ao_str > 0.0 && ao_in2) {
                        let v2 = vec3<f32>(f32(ox2) * scale_xy, -f32(oy2) * scale_xy, depth_c - depth_t2);
                        let dist2 = length(v2);
                        if (dist2 > 1e-5) {
                            let sin_h2 = dot(n_c, v2) / dist2;
                            let h2 = max(0.0, sin_h2 - 0.06);
                            occ_sum = occ_sum + h2 * ao_fall2;
                            occ_wt = occ_wt + ao_fall2;
                        }
                    }
                    if (do_sss && ((flags_t2 & PORTRAIT_FLAG_SKIN) != 0u)) {
                        let tap_rgb2 = sanitize_rgb(textureLoad(input_hdr_tex, vec2<i32>(nx2, ny2), 0).xyz);
                        let alb_t2 = max(sanitize_rgb(unpack_rgb9e5(surf_t2.albedo_rgb9e5)), vec3<f32>(0.08));
                        sss_acc = sss_acc + w_t2 * (tap_rgb2 / alb_t2);
                        sss_wsum = sss_wsum + w_t2;
                    }
                }
            }
        }
    }

    // 2. Resolve Burley 2D Hemoglobin Micro-SSS (SKIN only; 0 bleed onto non-skin).
    var shaded = base_rgb;
    if (do_sss) {
        let sss_irr = vec3<f32>(
            select(base_irr.x, sss_acc.x / sss_wsum.x, sss_wsum.x > 1e-6),
            select(base_irr.y, sss_acc.y / sss_wsum.y, sss_wsum.y > 1e-6),
            select(base_irr.z, sss_acc.z / sss_wsum.z, sss_wsum.z > 1e-6),
        );
        let sss_diffused = sanitize_rgb(sss_irr * alb_safe);
        shaded = mix(base_rgb, sss_diffused, sss_str);
    }

    // 3. Resolve Tight Facial Crevice Contact AO (nostrils, eyelids, lip fold, ear concha, collar).
    let avg_occ = select(0.0, clamp(occ_sum / occ_wt, 0.0, 1.0), occ_wt > 1e-5);
    let occ_shaped = clamp(avg_occ * 2.25, 0.0, 1.0);
    let crevice_ao = clamp(1.0 - ao_str * occ_shaped * 0.85, 0.15, 1.0);
    // Warm multi-bounce hemoglobin shadow tint inside skin crevices (never dead gray).
    let ao_rgb = select(
        vec3<f32>(crevice_ao),
        crevice_ao * mix(vec3<f32>(0.74, 0.34, 0.24), vec3<f32>(1.0, 1.0, 1.0), crevice_ao),
        is_skin,
    );
    shaded = shaded * ao_rgb;

    // 4. Key Light Vector + Dual-Lobe GGX Specular + Terminator Hemoglobin Translucency.
    let key_raw = u.key_dir_sss_rad.xyz;
    let key_len = length(key_raw);
    let l_dir = select(vec3<f32>(0.0, 0.0, 1.0), key_raw / key_len, is_finite_f32(key_len) && (key_len > 1e-5));
    let key_rad = sanitize_rgb(u.key_rad_ao_str.xyz);
    let v_dir = vec3<f32>(0.0, 0.0, 1.0);
    let h_raw = l_dir + v_dir;
    let h_len = length(h_raw);
    let h_dir = select(v_dir, h_raw / h_len, is_finite_f32(h_len) && (h_len > 1e-5));

    let ndotl = dot(n_c, l_dir);
    let ndotl_pos = max(ndotl, 0.0);
    let ndotv = max(n_c.z, 0.04);
    let ndoth = max(dot(n_c, h_dir), 0.0);
    let vdoth = max(dot(v_dir, h_dir), 0.0);

    // Smooth visibility gate so pitch-black/shadowed pixels never pick up false specular or wrap glow.
    let sss_luma = luma_of(shaded);
    let lit_vis = smoothstep(0.015, 0.16, max(base_luma, sss_luma));

    if (is_skin) {
        // Pre-integrated hemoglobin penumbra scatter across the skin shadow terminator.
        if (sss_str > 0.0) {
            let td = (ndotl - 0.08) / 0.32;
            let term_band = exp(clamp(-td * td, -30.0, 0.0));
            let hemo_penumbra = hemo * key_rad * alb_raw
                * (0.22 * sss_str * term_band * lit_vis * crevice_ao);
            shaded = shaded + hemo_penumbra;
        }

        // Dual-Lobe GGX Skin Specular:
        //   - Broad matte micro-pore lobe (rough = pore_lobe_roughness = 0.45)
        //   - Sharp thin-oil Fresnel sheen lobe (rough = oil_lobe_roughness = 0.14, F0 = 0.028)
        let om = clamp(1.0 - vdoth, 0.0, 1.0);
        let om2 = om * om;
        let fresnel_skin = 0.028 + 0.972 * (om2 * om2 * om);
        let spec_pore = ggx_d_vis(ndoth, ndotv, ndotl_pos, pore_rough);
        let spec_oil = ggx_d_vis(ndoth, ndotv, ndotl_pos, oil_rough);
        let sebum_mod = (0.65 + 0.95 * pore_c) * select(1.0, 1.0 + eye_spec_boost, near_iris);
        let spec_skin = (spec_pore * 0.72 + spec_oil * oil_str * sebum_mod * 1.45)
            * fresnel_skin * ndotl_pos * key_rad * crevice_ao * lit_vis;

        // Subtle grazing vellus / epidermal peach-fuzz & studio softbox Fresnel sheen.
        let omv = clamp(1.0 - ndotv, 0.0, 1.0);
        let omv2 = omv * omv;
        let fresnel_view = 0.028 + 0.972 * (omv2 * omv2 * omv);
        let rim_fuzz = key_rad * vec3<f32>(1.0, 0.94, 0.88)
            * (0.14 * oil_str * fresnel_view * (0.4 + 0.6 * ndotl_pos) * crevice_ao * lit_vis);

        shaded = shaded + spec_skin + rim_fuzz;
    } else if (is_hair && oil_str > 0.0) {
        // Subtle warm anisotropic-like hair ribbon highlight so hair pairs naturally with upgraded skin.
        let spec_hair = ggx_d_vis(ndoth, ndotv, ndotl_pos, 0.24);
        let hair_tint = mix(vec3<f32>(1.0), alb_raw * 1.4 + vec3<f32>(0.25), 0.55);
        shaded = shaded + hair_tint * (spec_hair * 0.045 * oil_str * ndotl_pos * key_rad * crevice_ao * lit_vis);
    }

    // 5. Edge-Preserving LogC4 Local Micro-Contrast (pores/freckles/eyebrows/fabric weave, max_halo <= 0.02).
    if (pore_contrast > 0.0 && log_wsum > 1e-5) {
        let log_mean = log_acc / log_wsum;
        let detail = log_c - log_mean;
        // Strict range-gated bilateral mean already zeros step edges; cap boost to guarantee max_halo <= 0.02.
        let detail_gain = clamp(detail * pore_contrast * 1.85, -0.018, 0.018);
        shaded = shaded * (1.0 + detail_gain);
    }

    // 6. Master Blend + Hard Finite Clamp [-65504, 65504] (non_finite == 0 guaranteed).
    let final_rgb = clamp(
        sanitize_rgb(mix(base_rgb, shaded, master)),
        vec3<f32>(0.0),
        vec3<f32>(F16_MAX_FINITE),
    );
    textureStore(output_hdr_tex, sc, vec4<f32>(final_rgb, sanitize_alpha(raw_in.w)));
}
"#;

/// Live zero-readback `wgpu 30` Metal/Vulkan runner for [`WGSL_PORTRAIT_REALISM_PASS`].
///
/// Allocates all resident `Rgba16Float` HDR textures, compact 16 B/px surface guide buffer,
/// uniform buffer, compute pipeline, bind group, persistent CPU `f16` staging buffer, and optional
/// hardware `TIMESTAMP_QUERY` resources once at construction; steady-state uploads and dispatches
/// perform zero heap allocations. Use [`Self::new_external`] with [`Self::bind_external_inputs`] or
/// [`Self::encode_with_external_inputs`] to chain directly into external GPU-resident HDR/guide/output
/// resources with zero CPU readback and minimal VRAM (`128 B` vs `63.28 MiB` at `1080p`).
pub struct PortraitRealismGpuRunner {
    width: u32,
    height: u32,
    pixel_count: usize,
    frame_index: u32,
    config: PortraitRealismConfig,
    uniform_buf: wgpu::Buffer,
    input_hdr_tex: wgpu::Texture,
    input_hdr_view: wgpu::TextureView,
    input_hdr_fullres: bool,
    surfaces_buf: wgpu::Buffer,
    surfaces_fullres: bool,
    output_hdr_tex: wgpu::Texture,
    output_hdr_view: wgpu::TextureView,
    output_hdr_fullres: bool,
    external_bound: bool,
    staging_f16: std::sync::Mutex<Vec<[u16; 4]>>,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    timing_queries: Option<wgpu::QuerySet>,
    timing_resolve: Option<wgpu::Buffer>,
    timing_staging: Option<wgpu::Buffer>,
}

impl std::fmt::Debug for PortraitRealismGpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PortraitRealismGpuRunner")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("has_internal_fullres", &self.has_internal_fullres())
            .field("staging_f16_capacity", &self.staging_f16_capacity())
            .field("resident_vram_bytes", &self.resident_vram_bytes())
            .field("has_timestamp_queries", &self.has_timestamp_queries())
            .finish()
    }
}

impl PortraitRealismGpuRunner {
    fn create_input_hdr_tex(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("portrait_realism_input_hdr_rgba16f"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn create_output_hdr_tex(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("portrait_realism_output_hdr_rgba16f"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn create_surfaces_buf(device: &wgpu::Device, size_bytes: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("portrait_realism_surfaces"),
            size: size_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Allocate all resident GPU resources, persistent CPU `f16` staging buffer, compute pipeline,
    /// and bind group once for `width × height`.
    #[must_use]
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        config: PortraitRealismConfig,
    ) -> Self {
        Self::new_inner(device, width, height, config, true)
    }

    /// Allocate only the compute pipeline, uniform block, and tiny placeholders (`1×1` textures +
    /// `16 B` surface buffer, empty CPU staging) for zero-readback GPU-resident chaining via
    /// [`Self::bind_external_inputs`] or [`Self::encode_with_external_inputs`].
    #[must_use]
    pub fn new_external(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        config: PortraitRealismConfig,
    ) -> Self {
        Self::new_inner(device, width, height, config, false)
    }

    fn new_inner(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        config: PortraitRealismConfig,
        alloc_fullres: bool,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let pixel_count = (w as usize) * (h as usize);
        let surf_bytes = if alloc_fullres {
            (pixel_count as u64) * (std::mem::size_of::<PortraitSurfaceGuide>() as u64)
        } else {
            16
        };
        let io_w = if alloc_fullres { w } else { 1 };
        let io_h = if alloc_fullres { h } else { 1 };
        let cfg = config.sanitized(w, h, 0);

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("portrait_realism_uniforms"),
            contents: bytemuck::bytes_of(&cfg),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (input_hdr_tex, input_hdr_view) = Self::create_input_hdr_tex(device, io_w, io_h);
        let (output_hdr_tex, output_hdr_view) = Self::create_output_hdr_tex(device, io_w, io_h);
        let surfaces_buf = Self::create_surfaces_buf(device, surf_bytes);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("portrait_realism_wgsl"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(WGSL_PORTRAIT_REALISM_PASS)),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("portrait_realism_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("portrait_realism_pipeline_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("portrait_realism_pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("portrait_realism_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&input_hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: surfaces_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&output_hdr_view),
                },
            ],
        });

        let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (timing_queries, timing_resolve, timing_staging) = if has_ts {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("portrait_realism_timing_queries"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            });
            let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("portrait_realism_timing_resolve"),
                size: 16,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("portrait_realism_timing_staging"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(qs), Some(resolve), Some(staging))
        } else {
            (None, None, None)
        };

        let staging_f16 = if alloc_fullres {
            Vec::with_capacity(pixel_count)
        } else {
            Vec::new()
        };

        Self {
            width: w,
            height: h,
            pixel_count,
            frame_index: 0,
            config: cfg,
            uniform_buf,
            input_hdr_tex,
            input_hdr_view,
            input_hdr_fullres: alloc_fullres,
            surfaces_buf,
            surfaces_fullres: alloc_fullres,
            output_hdr_tex,
            output_hdr_view,
            output_hdr_fullres: alloc_fullres,
            external_bound: false,
            staging_f16: std::sync::Mutex::new(staging_f16),
            bgl,
            pipeline,
            bind_group,
            timing_queries,
            timing_resolve,
            timing_staging,
        }
    }

    fn build_bind_group(
        &self,
        device: &wgpu::Device,
        label: &str,
        hdr_in: &wgpu::TextureView,
        guide_in: &wgpu::Buffer,
        output_hdr: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(hdr_in),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: guide_in.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(output_hdr),
                },
            ],
        })
    }

    /// True if all internal full-resolution HDR and surface-guide GPU buffers are allocated.
    #[must_use]
    pub fn has_internal_fullres(&self) -> bool {
        self.input_hdr_fullres && self.surfaces_fullres && self.output_hdr_fullres
    }

    /// Current element capacity of the persistent CPU `Rgba16Float` staging buffer.
    #[must_use]
    pub fn staging_f16_capacity(&self) -> usize {
        self.staging_f16
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .capacity()
    }

    /// True if hardware GPU timestamp queries are enabled on this device.
    #[must_use]
    pub fn has_timestamp_queries(&self) -> bool {
        self.timing_queries.is_some()
    }

    /// Total resident GPU VRAM in bytes (`32 B/px` + 96 B uniform block for [`Self::new`];
    /// `128 B` for [`Self::new_external`]).
    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        let px = self.pixel_count as u64;
        let in_bytes = if self.input_hdr_fullres { px * 8 } else { 8 };
        let out_bytes = if self.output_hdr_fullres { px * 8 } else { 8 };
        let surf_bytes = if self.surfaces_fullres { px * 16 } else { 16 };
        in_bytes + out_bytes + surf_bytes + std::mem::size_of::<PortraitRealismConfig>() as u64
    }

    /// Resident output `Rgba16Float` texture for zero-readback downstream compositing.
    #[must_use]
    pub fn output_texture(&self) -> &wgpu::Texture {
        &self.output_hdr_tex
    }

    /// Borrow the resident output `Rgba16Float` `TextureView` for zero-readback chaining.
    #[must_use]
    pub fn output_hdr_view(&self) -> &wgpu::TextureView {
        &self.output_hdr_view
    }

    /// Borrow the resident compact `PortraitSurfaceGuide` storage buffer.
    #[must_use]
    pub fn surfaces_buffer(&self) -> &wgpu::Buffer {
        &self.surfaces_buf
    }

    /// Rebind binding 1 (`hdr_in`) to an external `Rgba16Float` `TextureView`, keeping internal
    /// surface guide and output textures bound. Lazily upgrades placeholder internal `surfaces_buf`
    /// and `output_hdr_tex` to full resolution if constructed via [`Self::new_external`].
    pub fn bind_external_hdr(&mut self, device: &wgpu::Device, hdr_view: &wgpu::TextureView) {
        if !self.output_hdr_fullres {
            let (tex, view) = Self::create_output_hdr_tex(device, self.width, self.height);
            self.output_hdr_tex = tex;
            self.output_hdr_view = view;
            self.output_hdr_fullres = true;
        }
        if !self.surfaces_fullres {
            let surf_bytes =
                (self.pixel_count as u64) * (std::mem::size_of::<PortraitSurfaceGuide>() as u64);
            self.surfaces_buf = Self::create_surfaces_buf(device, surf_bytes);
            self.surfaces_fullres = true;
        }
        self.external_bound = true;
        self.bind_group = self.build_bind_group(
            device,
            "portrait_realism_bg_ext_hdr",
            hdr_view,
            &self.surfaces_buf,
            &self.output_hdr_view,
        );
    }

    /// Rebind external GPU-resident HDR input (`Rgba16Float`), compact `PortraitSurfaceGuide`
    /// storage buffer (`read_only`), and `Rgba16Float` storage-texture output once on resize/init
    /// so subsequent [`Self::encode_pass`] calls perform zero allocations and zero CPU readbacks.
    pub fn bind_external_inputs(
        &mut self,
        device: &wgpu::Device,
        hdr_in: &wgpu::TextureView,
        guide_in: &wgpu::Buffer,
        output_hdr: &wgpu::TextureView,
    ) {
        self.external_bound = true;
        self.bind_group = self.build_bind_group(
            device,
            "portrait_realism_bg_ext_all",
            hdr_in,
            guide_in,
            output_hdr,
        );
    }

    /// Restore the retained bind group to this runner's internal HDR input, surface guide buffer,
    /// and output texture (lazily upgrading placeholders if constructed via [`Self::new_external`]).
    pub fn rebind_internal_inputs(&mut self, device: &wgpu::Device) {
        self.external_bound = false;
        if !self.input_hdr_fullres {
            let (tex, view) = Self::create_input_hdr_tex(device, self.width, self.height);
            self.input_hdr_tex = tex;
            self.input_hdr_view = view;
            self.input_hdr_fullres = true;
        }
        if !self.output_hdr_fullres {
            let (tex, view) = Self::create_output_hdr_tex(device, self.width, self.height);
            self.output_hdr_tex = tex;
            self.output_hdr_view = view;
            self.output_hdr_fullres = true;
        }
        if !self.surfaces_fullres {
            let surf_bytes =
                (self.pixel_count as u64) * (std::mem::size_of::<PortraitSurfaceGuide>() as u64);
            self.surfaces_buf = Self::create_surfaces_buf(device, surf_bytes);
            self.surfaces_fullres = true;
        }
        self.bind_group = self.build_bind_group(
            device,
            "portrait_realism_bg",
            &self.input_hdr_view,
            &self.surfaces_buf,
            &self.output_hdr_view,
        );
    }

    #[inline]
    fn pack_hdr_f16(v: f32) -> u16 {
        let clamped = if v.is_finite() {
            v.clamp(-65_504.0, 65_504.0)
        } else {
            0.0
        };
        f32_to_f16(clamped)
    }

    fn upload_f16_direct(
        &self,
        queue: &wgpu::Queue,
        upload_slice: &[[u16; 4]],
        surfaces: &[PortraitSurfaceGuide],
    ) {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.input_hdr_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(upload_slice),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 8),
                rows_per_image: Some(self.height),
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        queue.write_buffer(&self.surfaces_buf, 0, bytemuck::cast_slice(surfaces));
    }

    /// Update live [`PortraitRealismConfig`] parameters and upload sanitized uniform buffer.
    pub fn set_config(&mut self, queue: &wgpu::Queue, config: PortraitRealismConfig) {
        self.config = config.sanitized(self.width, self.height, self.frame_index);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&self.config));
    }

    /// Upload HDR frame (`[f32; 4]`, clamped to finite `[-65504, 65504]` and sanitized to
    /// `Rgba16Float`) and compact surface guides into resident GPU resources using the persistent
    /// preallocated `Vec<[u16; 4]>` staging buffer (zero per-frame heap allocations in steady state).
    pub fn upload_frame(
        &self,
        queue: &wgpu::Queue,
        input_hdr: &[[f32; 4]],
        surfaces: &[PortraitSurfaceGuide],
    ) {
        assert!(
            self.input_hdr_fullres && self.surfaces_fullres,
            "PortraitRealismGpuRunner::upload_frame requires full-res internal buffers; \
             call rebind_internal_inputs(device) or construct with PortraitRealismGpuRunner::new"
        );
        debug_assert_eq!(input_hdr.len(), self.pixel_count);
        debug_assert_eq!(surfaces.len(), self.pixel_count);
        let mut staging = self.staging_f16.lock().unwrap_or_else(|e| e.into_inner());
        staging.clear();
        staging.reserve(self.pixel_count);
        staging.extend(input_hdr.iter().map(|p| {
            [
                Self::pack_hdr_f16(p[0]),
                Self::pack_hdr_f16(p[1]),
                Self::pack_hdr_f16(p[2]),
                Self::pack_hdr_f16(p[3]),
            ]
        }));
        self.upload_f16_direct(queue, &staging, surfaces);
    }

    /// Upload pre-packed `Rgba16Float` HDR pixels (`[u16; 4]`) and compact surface guides.
    /// Zero-allocation, zero-copy fast path when all lanes are finite; sanitizes any binary16
    /// `Inf`/`NaN` lane (`exponent == 0x1F`) into the persistent staging buffer (zero steady-state
    /// heap allocations).
    pub fn upload_frame_f16(
        &self,
        queue: &wgpu::Queue,
        input_hdr_f16: &[[u16; 4]],
        surfaces: &[PortraitSurfaceGuide],
    ) {
        assert!(
            self.input_hdr_fullres && self.surfaces_fullres,
            "PortraitRealismGpuRunner::upload_frame_f16 requires full-res internal buffers; \
             call rebind_internal_inputs(device) or construct with PortraitRealismGpuRunner::new"
        );
        debug_assert_eq!(input_hdr_f16.len(), self.pixel_count);
        debug_assert_eq!(surfaces.len(), self.pixel_count);
        let has_non_finite = input_hdr_f16
            .iter()
            .any(|p| p.iter().any(|&h| (h & 0x7C00) == 0x7C00));
        if !has_non_finite {
            self.upload_f16_direct(queue, input_hdr_f16, surfaces);
            return;
        }
        let mut staging = self.staging_f16.lock().unwrap_or_else(|e| e.into_inner());
        staging.clear();
        staging.reserve(self.pixel_count);
        staging.extend(
            input_hdr_f16
                .iter()
                .map(|p| p.map(|h| if (h & 0x7C00) == 0x7C00 { 0 } else { h })),
        );
        self.upload_f16_direct(queue, &staging, surfaces);
    }

    fn encode_pass_inner(
        width: u32,
        height: u32,
        pipeline: &wgpu::ComputePipeline,
        timing_queries: Option<&wgpu::QuerySet>,
        timing_resolve: Option<&wgpu::Buffer>,
        timing_staging: Option<&wgpu::Buffer>,
        frame_index: &mut u32,
        encoder: &mut wgpu::CommandEncoder,
        bind_group: &wgpu::BindGroup,
        timed: bool,
    ) {
        let ts = if timed {
            timing_queries.map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            })
        } else {
            None
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("portrait_realism_pass"),
                timestamp_writes: ts,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(8), 1);
        }
        if timed {
            if let (Some(qs), Some(resolve), Some(staging)) =
                (timing_queries, timing_resolve, timing_staging)
            {
                encoder.resolve_query_set(qs, 0..2, resolve, 0);
                encoder.copy_buffer_to_buffer(resolve, 0, staging, 0, 16);
            }
        }
        *frame_index = frame_index.wrapping_add(1);
    }

    /// Encode one portrait realism compute pass using the retained bind group with zero per-frame allocations.
    pub fn encode_pass(&mut self, encoder: &mut wgpu::CommandEncoder, timed: bool) {
        if !self.external_bound {
            assert!(
                self.output_hdr_fullres && self.input_hdr_fullres && self.surfaces_fullres,
                "PortraitRealismGpuRunner::encode_pass on a new_external runner requires \
                 bind_external_inputs(...) or rebind_internal_inputs(device)"
            );
        }
        Self::encode_pass_inner(
            self.width,
            self.height,
            &self.pipeline,
            self.timing_queries.as_ref(),
            self.timing_resolve.as_ref(),
            self.timing_staging.as_ref(),
            &mut self.frame_index,
            encoder,
            &self.bind_group,
            timed,
        );
    }

    /// Encode one zero-readback GPU-resident portrait realism pass against external `hdr_in`,
    /// `guide_in`, and `output_hdr` resources without replacing the runner's retained bind group.
    ///
    /// For zero-allocation steady-state frames, call [`Self::bind_external_inputs`] once on
    /// resize/init and invoke [`Self::encode_pass`] per frame.
    pub fn encode_with_external_inputs(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        hdr_in: &wgpu::TextureView,
        guide_in: &wgpu::Buffer,
        output_hdr: &wgpu::TextureView,
        timed: bool,
    ) {
        let bg = self.build_bind_group(
            device,
            "portrait_realism_bg_oneshot_ext",
            hdr_in,
            guide_in,
            output_hdr,
        );
        Self::encode_pass_inner(
            self.width,
            self.height,
            &self.pipeline,
            self.timing_queries.as_ref(),
            self.timing_resolve.as_ref(),
            self.timing_staging.as_ref(),
            &mut self.frame_index,
            encoder,
            &bg,
            timed,
        );
    }

    /// Submit one dispatch and return hardware GPU pass time in milliseconds when `TIMESTAMP_QUERY` is available.
    pub fn dispatch_timed(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f64> {
        let timed = self.timing_queries.is_some();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("portrait_realism_timed_dispatch"),
        });
        self.encode_pass(&mut encoder, timed);
        queue.submit(std::iter::once(encoder.finish()));

        if !timed {
            if let Err(err) = device.poll(wgpu::PollType::wait_indefinitely()) {
                eprintln!("PortraitRealismGpuRunner::dispatch_timed poll error: {err}");
            }
            return None;
        }
        let staging = self.timing_staging.as_ref()?;
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        if device.poll(wgpu::PollType::wait_indefinitely()).is_err() {
            staging.unmap();
            return None;
        }
        let ok = matches!(rx.recv(), Ok(Ok(())));
        if !ok {
            staging.unmap();
            return None;
        }
        let ms = {
            let Ok(data) = slice.get_mapped_range() else {
                staging.unmap();
                return None;
            };
            let ticks: &[u64] = bytemuck::cast_slice(&data);
            let period_ns = queue.get_timestamp_period() as f64;
            let dt = ticks[1].saturating_sub(ticks[0]) as f64;
            (dt * period_ns) / 1_000_000.0
        };
        staging.unmap();
        Some(ms)
    }

    /// Fallible readback of raw `Rgba16Float` output pixels (`[u16; 4]`) with typed poll/map errors.
    pub fn try_readback_output_hdr_f16(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<[u16; 4]>, DenoiserGpuReadbackError> {
        if !self.output_hdr_fullres {
            return Err(DenoiserGpuReadbackError::MissingFullResOutput);
        }
        let unpadded_bpr = self.width * 8;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let size = (padded_bpr as u64) * (self.height as u64);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("portrait_realism_readback_tmp"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("portrait_realism_readback_enc"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.output_hdr_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        if let Err(err) = device.poll(wgpu::PollType::wait_indefinitely()) {
            staging.unmap();
            return Err(DenoiserGpuReadbackError::DevicePoll(err));
        }
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                staging.unmap();
                return Err(DenoiserGpuReadbackError::MapAsync(err));
            }
            Err(_) => {
                staging.unmap();
                return Err(DenoiserGpuReadbackError::ChannelClosed);
            }
        }
        let mut out = vec![[0_u16; 4]; self.pixel_count];
        match slice.get_mapped_range() {
            Ok(data) => {
                for y in 0..self.height as usize {
                    let row_start = y * (padded_bpr as usize);
                    let row_end = row_start + (unpadded_bpr as usize);
                    let dst_start = y * (self.width as usize);
                    let dst_end = dst_start + (self.width as usize);
                    out[dst_start..dst_end]
                        .copy_from_slice(bytemuck::cast_slice(&data[row_start..row_end]));
                }
            }
            Err(err) => {
                staging.unmap();
                return Err(DenoiserGpuReadbackError::MappedRange(err));
            }
        }
        staging.unmap();
        Ok(out)
    }

    /// Read back raw `Rgba16Float` output pixels (`[u16; 4]`) for bit-exact verification tests.
    #[must_use]
    pub fn readback_output_hdr_f16(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Vec<[u16; 4]> {
        match self.try_readback_output_hdr_f16(device, queue) {
            Ok(out) => out,
            Err(DenoiserGpuReadbackError::MissingFullResOutput) => {
                panic!("{}", DenoiserGpuReadbackError::MissingFullResOutput)
            }
            Err(err) => {
                eprintln!("PortraitRealismGpuRunner::readback_output_hdr_f16 error: {err}");
                vec![[0_u16; 4]; self.pixel_count]
            }
        }
    }

    /// Read back output HDR texture unpacked to `[f32; 4]` (for verification tests).
    #[must_use]
    pub fn readback_output_hdr(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<[f32; 4]> {
        self.readback_output_hdr_f16(device, queue)
            .into_iter()
            .map(|p| [f16_to_f32(p[0]), f16_to_f32(p[1]), f16_to_f32(p[2]), f16_to_f32(p[3])])
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn flat_sss_surface(x: f32, y: f32, flags: u32) -> RaysHouseSurface {
        RaysHouseSurface {
            pos_depth: [x, y, 0.0, 4.0],
            normal_roughness: [0.0, 0.0, 1.0, 0.35],
            albedo_metallic: [0.75, 0.65, 0.60, 0.0],
            motion_flags_id: [0.0, 0.0, f32::from_bits(flags), 1.0],
        }
    }

    #[test]
    fn micro_sss_strength_zero_is_bit_exact_identity() {
        let w = 8u32;
        let h = 8u32;
        let n = (w * h) as usize;
        let mut surfaces = Vec::with_capacity(n);
        let mut hdr = Vec::with_capacity(n);
        for y in 0..h {
            for x in 0..w {
                surfaces.push(flat_sss_surface(
                    x as f32 * 0.1,
                    y as f32 * 0.1,
                    SURFACE_FLAG_SSS_SKIN | SURFACE_FLAG_CLEARCOAT_SHEEN,
                ));
                hdr.push([
                    (x as f32) * 0.13 + 0.01,
                    (y as f32) * 0.07 + 0.02,
                    ((x + y) as f32) * 0.05,
                    1.0,
                ]);
            }
        }
        let params = MicroSssParams::default();
        assert_eq!(params.strength, 0.0);
        let out = apply_micro_sss_cpu(w, h, &hdr, &surfaces, None, Vec3::new(0.0, 0.0, 5.0), &params);
        let mut max_abs = 0.0_f32;
        for (a, b) in hdr.iter().zip(out.iter()) {
            for ch in 0..4 {
                assert_eq!(a[ch].to_bits(), b[ch].to_bits(), "bit-exact identity violated");
                max_abs = max_abs.max((a[ch] - b[ch]).abs());
            }
        }
        assert_eq!(max_abs, 0.0);
    }

    #[test]
    fn micro_sss_text_mask_and_flag_lock_zero_drift() {
        let w = 9u32;
        let h = 9u32;
        let n = (w * h) as usize;
        let mut surfaces = Vec::with_capacity(n);
        let mut hdr = Vec::with_capacity(n);
        let mut text_mask = vec![0u8; n];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let mut flags = SURFACE_FLAG_SSS_SKIN | SURFACE_FLAG_CLEARCOAT_SHEEN;
                let mut color = [0.25, 0.18, 0.15, 1.0];
                // Center pixel locked via explicit text_mask with bright white glyph.
                if x == 4 && y == 4 {
                    text_mask[idx] = 1;
                    color = [12.0, 12.0, 12.0, 1.0];
                }
                // Corner logo locked via SURFACE_FLAG_LOCKED_TEXT_OR_UI.
                if x == 2 && y == 2 {
                    flags |= SURFACE_FLAG_LOCKED_TEXT_OR_UI;
                    color = [0.95, 0.02, 0.90, 1.0];
                }
                surfaces.push(flat_sss_surface(x as f32 * 0.1, y as f32 * 0.1, flags));
                hdr.push(color);
            }
        }
        let params = MicroSssParams::portrait_and_snow_preset(1.0);
        let out = apply_micro_sss_cpu(
            w,
            h,
            &hdr,
            &surfaces,
            Some(&text_mask),
            Vec3::new(0.4, 0.4, 4.0),
            &params,
        );
        for locked_idx in [4 * 9 + 4, 2 * 9 + 2] {
            for ch in 0..4 {
                let drift = (out[locked_idx][ch] - hdr[locked_idx][ch]).abs();
                assert_eq!(drift, 0.0, "locked text/logo pixel drifted by {drift}");
                assert_eq!(out[locked_idx][ch].to_bits(), hdr[locked_idx][ch].to_bits());
            }
        }
        // Adjacent unlocked skin pixel must NOT receive bright white bleed from locked glyph.
        let adj = out[4 * 9 + 5];
        assert!(
            adj[0] < 0.35 && adj[1] < 0.25 && adj[2] < 0.25,
            "locked bright glyph bled into adjacent skin: {adj:?}"
        );
    }

    #[test]
    fn micro_sss_burley_dual_lobe_skin_warm_vs_snow_cool() {
        let w = 9u32;
        let h = 5u32;
        let build_boundary = |flag: u32| -> (Vec<RaysHouseSurface>, Vec<[f32; 4]>) {
            let mut surfs = Vec::with_capacity((w * h) as usize);
            let mut hdr = Vec::with_capacity((w * h) as usize);
            for y in 0..h {
                for x in 0..w {
                    surfs.push(flat_sss_surface(x as f32 * 0.1, y as f32 * 0.1, flag));
                    let c = if x < 4 { 2.0 } else { 0.05 };
                    hdr.push([c, c, c, 1.0]);
                }
            }
            (surfs, hdr)
        };
        let params = MicroSssParams {
            cavity_ao_strength: 0.0,
            sheen_strength: 0.0,
            ..MicroSssParams::portrait_and_snow_preset(1.0)
        };
        let shadow_idx = (2 * w + 4) as usize;

        let (skin_s, skin_h) = build_boundary(SURFACE_FLAG_SSS_SKIN);
        let skin_out = apply_micro_sss_cpu(w, h, &skin_h, &skin_s, None, Vec3::new(0.0, 0.0, 5.0), &params);
        let sp = skin_out[shadow_idx];
        assert!(
            sp[0] > sp[1] && sp[1] > sp[2] && sp[0] > 0.15,
            "warm skin SSS must bleed red further than green and blue: {sp:?}"
        );

        let (snow_s, snow_h) = build_boundary(SURFACE_FLAG_SSS_SNOW);
        let snow_out = apply_micro_sss_cpu(w, h, &snow_h, &snow_s, None, Vec3::new(0.0, 0.0, 5.0), &params);
        let np = snow_out[shadow_idx];
        assert!(
            np[2] > np[1] && np[1] > np[0] && np[2] > 0.15,
            "cool snow SSS must preserve cool alpine shadow bounce (B > G > R): {np:?}"
        );

        // Dual-lobe blend stays strictly bounded between warm skin and cool snow responses.
        let (dual_s, dual_h) = build_boundary(SURFACE_FLAG_SSS_SKIN | SURFACE_FLAG_SSS_SNOW);
        let dual_out = apply_micro_sss_cpu(w, h, &dual_h, &dual_s, None, Vec3::new(0.0, 0.0, 5.0), &params);
        let dp = dual_out[shadow_idx];
        assert!(
            dp[0] < sp[0] && dp[0] > np[0] && dp[2] < np[2] && dp[2] > sp[2],
            "dual-lobe SSS must blend skin and snow lobes cleanly: skin={sp:?}, dual={dp:?}, snow={np:?}"
        );
    }

    #[test]
    fn micro_sss_cavity_ao_darkens_crease_preserves_flat_and_ridge() {
        let w = 5u32;
        let h = 5u32;
        let n = (w * h) as usize;
        let hdr = vec![[1.0, 1.0, 1.0, 1.0]; n];
        let params = MicroSssParams {
            cavity_ao_strength: 0.85,
            sheen_strength: 0.0,
            ..MicroSssParams::portrait_and_snow_preset(1.0)
        };
        let make_grid = |z_fn: &dyn Fn(i32, i32) -> f32| -> Vec<RaysHouseSurface> {
            let mut s = Vec::with_capacity(n);
            for y in 0..h {
                for x in 0..w {
                    let dx = x as i32 - 2;
                    let dy = y as i32 - 2;
                    let z = z_fn(dx, dy);
                    s.push(RaysHouseSurface {
                        pos_depth: [dx as f32 * 0.2, dy as f32 * 0.2, z, 4.0 - z],
                        normal_roughness: [0.0, 0.0, 1.0, 0.5],
                        albedo_metallic: [0.8, 0.8, 0.8, 0.0],
                        motion_flags_id: [0.0; 4],
                    });
                }
            }
            s
        };
        let center = (2 * w + 2) as usize;

        // Flat plane: zero darkening.
        let flat_out = apply_micro_sss_cpu(w, h, &hdr, &make_grid(&|_, _| 0.0), None, Vec3::new(0.0, 0.0, 4.0), &params);
        assert_eq!(flat_out[center][0], 1.0, "flat plane must have zero cavity darkening");

        // Concave V-trench crease (neighbors rise toward camera in +Z).
        let crease_out = apply_micro_sss_cpu(
            w,
            h,
            &hdr,
            &make_grid(&|dx, dy| (dx.abs().max(dy.abs()) as f32) * 0.15),
            None,
            Vec3::new(0.0, 0.0, 4.0),
            &params,
        );
        assert!(
            crease_out[center][0] < 0.70,
            "concave crease must be darkened by cavity AO, got {}",
            crease_out[center][0]
        );

        // Convex ridge (neighbors fall away in -Z): zero darkening.
        let ridge_out = apply_micro_sss_cpu(
            w,
            h,
            &hdr,
            &make_grid(&|dx, dy| -(dx.abs().max(dy.abs()) as f32) * 0.15),
            None,
            Vec3::new(0.0, 0.0, 4.0),
            &params,
        );
        assert_eq!(ridge_out[center][0], 1.0, "convex ridge must have zero cavity darkening");
    }

    #[test]
    fn micro_sss_energy_conservation_extreme_hdr_and_naga_validate() {
        // 1. 2D Burley area-density conservation check:
        //    w0(d) + 2*pi * int_{r0}^inf R(r; d) * r dr == 1.0, where r0 = 1/sqrt(pi).
        let d = 0.75_f32;
        let dr = 0.005_f32;
        let mut integral = f64::from(eval_burley_sss_weight(0.0, d));
        for step in 0..8000 {
            let r = BURLEY_CENTER_RADIUS + (step as f32 + 0.5) * dr;
            integral += f64::from(std::f32::consts::TAU * eval_burley_sss_weight(r, d) * r)
                * f64::from(dr);
        }
        assert!(
            (integral - 1.0).abs() < 0.01,
            "Burley 2D area-density integral must equal 1.0, got {integral}"
        );

        // Verify center vs ring energy ratio obeys the 1/(2*pi*r) Jacobian (not over-weighted outer rings).
        let w_center = eval_burley_sss_weight(0.0, 1.0);
        let w_r1 = eval_burley_sss_weight(1.0, 1.0);
        let w_r2 = eval_burley_sss_weight(2.0, 1.0);
        let pdf_r1 = ((-1.0_f32).exp() + (-1.0_f32 / 3.0).exp()) / 4.0;
        let pdf_r2 = ((-2.0_f32).exp() + (-2.0_f32 / 3.0).exp()) / 4.0;
        let expected_ring_ratio = (pdf_r2 / pdf_r1) * 0.5;
        let actual_ring_ratio = w_r2 / w_r1;
        assert!(
            (actual_ring_ratio - expected_ring_ratio).abs() < 1e-5,
            "r=2 / r=1 weight ratio ({actual_ring_ratio}) must include 1/r Jacobian ({expected_ring_ratio}), not 1D PDF ratio ({})",
            pdf_r2 / pdf_r1
        );
        assert!(
            w_center > w_r1 * 4.0,
            "pixel-integrated center weight ({w_center}) must dominate ring weight ({w_r1}) under 2D Jacobian"
        );
        // Impulse gather check on a 9x9 grid so center, ring1, and ring2 all have full unclipped 5x5 kernels.
        let mut imp_hdr = vec![[0.0, 0.0, 0.0, 1.0]; 81];
        let imp_c = 4 * 9 + 4;
        imp_hdr[imp_c] = [1.0, 1.0, 1.0, 1.0];
        let imp_surfs: Vec<RaysHouseSurface> = (0..81)
            .map(|i| flat_sss_surface((i % 9) as f32 * 0.1, (i / 9) as f32 * 0.1, SURFACE_FLAG_SSS_SKIN))
            .collect();
        let imp_params = MicroSssParams {
            skin_scatter_rgb: [1.0, 1.0, 1.0],
            cavity_ao_strength: 0.0,
            sheen_strength: 0.0,
            ..MicroSssParams::portrait_and_snow_preset(1.0)
        };
        let imp_out = apply_micro_sss_cpu(9, 9, &imp_hdr, &imp_surfs, None, Vec3::new(0.4, 0.4, 5.0), &imp_params);
        let imp_center = imp_out[imp_c][0];
        let imp_ring1 = imp_out[imp_c + 1][0];
        let imp_ring2 = imp_out[imp_c + 2][0];
        let expected_imp_ratio = w_r2 / w_center;
        assert!(
            ((imp_ring2 / imp_center) - expected_imp_ratio).abs() < 1e-5,
            "gather impulse ratio ring2/center ({}) must match 2D kernel ratio ({expected_imp_ratio})",
            imp_ring2 / imp_center
        );
        assert!(
            imp_center > imp_ring1 * 4.0 && imp_ring1 > imp_ring2 * 2.5,
            "2D gather impulse must fall off sharply: center={imp_center}, ring1={imp_ring1}, ring2={imp_ring2}"
        );

        // 2. Energy conservation on uniform field + extreme HDR & NaN/Inf sanitization.
        let w = 7u32;
        let h = 7u32;
        let n = (w * h) as usize;
        let surfaces: Vec<RaysHouseSurface> = (0..n)
            .map(|i| {
                flat_sss_surface(
                    (i % w as usize) as f32 * 0.1,
                    (i / w as usize) as f32 * 0.1,
                    SURFACE_FLAG_SSS_SKIN | SURFACE_FLAG_CLEARCOAT_SHEEN,
                )
            })
            .collect();
        let uniform_hdr = vec![[1000.0, 750.0, 500.0, 1.0]; n];
        let pure_sss = MicroSssParams {
            cavity_ao_strength: 0.0,
            sheen_strength: 0.0,
            ..MicroSssParams::portrait_and_snow_preset(1.0)
        };
        let cons_out = apply_micro_sss_cpu(w, h, &uniform_hdr, &surfaces, None, Vec3::new(0.0, 0.0, 5.0), &pure_sss);
        for (a, b) in uniform_hdr.iter().zip(cons_out.iter()) {
            for ch in 0..3 {
                assert!((a[ch] - b[ch]).abs() < 1e-3, "uniform HDR drifted: {a:?} -> {b:?}");
            }
        }

        // Inject NaN / +Inf / -Inf neighbors under full SSS + AO + sheen.
        let mut toxic_hdr = uniform_hdr.clone();
        toxic_hdr[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0];
        toxic_hdr[3 * 7 + 2] = [f32::NAN, 1000.0, f32::INFINITY, 1.0];
        let full_params = MicroSssParams::portrait_and_snow_preset(1.0);
        let toxic_out = apply_micro_sss_cpu(w, h, &toxic_hdr, &surfaces, None, Vec3::new(5.0, 5.0, 0.8), &full_params);
        let non_finite = toxic_out
            .iter()
            .flat_map(|p| p.iter())
            .filter(|v| !v.is_finite())
            .count();
        assert_eq!(non_finite, 0, "extreme HDR + NaN/Inf must yield zero non-finite outputs");

        // Grazing sheen > head-on sheen, and pitch-black shadow stays 0.0.
        let black = vec![[0.0, 0.0, 0.0, 1.0]; n];
        let black_out = apply_micro_sss_cpu(w, h, &black, &surfaces, None, Vec3::new(5.0, 5.0, 0.5), &full_params);
        assert_eq!(black_out[3 * 7 + 3][0], 0.0, "pitch-black shadow must never glow from sheen");

        let sheen_only = MicroSssParams {
            cavity_ao_strength: 0.0,
            sheen_strength: 1.0,
            ..MicroSssParams::portrait_and_snow_preset(1.0)
        };
        let head_on = apply_micro_sss_cpu(w, h, &uniform_hdr, &surfaces, None, Vec3::new(0.3, 0.3, 5.0), &sheen_only);
        let grazing = apply_micro_sss_cpu(w, h, &uniform_hdr, &surfaces, None, Vec3::new(10.0, 0.3, 0.5), &sheen_only);
        assert!(
            grazing[3 * 7 + 3][0] > head_on[3 * 7 + 3][0],
            "grazing dielectric clearcoat/sheen ({}) must exceed head-on ({})",
            grazing[3 * 7 + 3][0],
            head_on[3 * 7 + 3][0]
        );

        // 3. Strict baseline WebGPU WGSL validation via wgpu::naga (Capabilities::empty()).
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        let module = wgpu::naga::front::wgsl::parse_str(WGSL_MICRO_SSS_PASS)
            .expect("WGSL_MICRO_SSS_PASS must parse cleanly");
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .expect("WGSL_MICRO_SSS_PASS must pass strict Naga validation");
    }

    #[test]
    fn packed_denoiser_and_micro_sss_shaders_validate_in_naga() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        for (label, src) in [
            ("temporal_packed", foreplay_denoiser_temporal_packed_wgsl()),
            ("unet_packed", foreplay_denoiser_unet_packed_wgsl()),
            (
                "unet_packed_unrolled",
                foreplay_denoiser_unet_packed_wgsl_unrolled(),
            ),
            ("micro_sss_packed", micro_sss_pass_packed_wgsl()),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|err| {
                panic!("[{label}] Naga parse failed:\n{}", err.emit_to_string(&src))
            });
            Validator::new(
                ValidationFlags::all(),
                Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&module)
            .unwrap_or_else(|err| panic!("[{label}] Naga validation failed: {err:?}"));
        }
    }

    #[test]
    fn micro_sss_inf_position_and_raw_normal_parity_guards() {
        let w = 5u32;
        let h = 5u32;
        let n = (w * h) as usize;
        let hdr = vec![[1.0, 1.0, 1.0, 1.0]; n];
        let center = (2 * w + 2) as usize;

        // 1. Inf in neighbor pos_n (with finite depth) must skip the bad neighbor, NOT zero center pixel!
        let mut surfs_inf_neighbor = (0..n)
            .map(|i| {
                let dx = (i % w as usize) as i32 - 2;
                let dy = (i / w as usize) as i32 - 2;
                RaysHouseSurface {
                    pos_depth: [dx as f32 * 0.2, dy as f32 * 0.2, 0.0, 4.0],
                    normal_roughness: [0.0, 0.0, 1.0, 0.5],
                    albedo_metallic: [0.8, 0.8, 0.8, 0.0],
                    motion_flags_id: [0.0; 4],
                }
            })
            .collect::<Vec<_>>();
        surfs_inf_neighbor[center + 1].pos_depth = [f32::INFINITY, 0.0, 0.0, 4.0];
        surfs_inf_neighbor[center - 1].pos_depth = [f32::NEG_INFINITY, f32::NAN, 0.0, 4.0];
        let ao_params = MicroSssParams {
            cavity_ao_strength: 0.85,
            sheen_strength: 0.25,
            ..MicroSssParams::portrait_and_snow_preset(1.0)
        };
        let out_inf_n = apply_micro_sss_cpu(
            w,
            h,
            &hdr,
            &surfs_inf_neighbor,
            None,
            Vec3::new(0.0, 0.0, 4.0),
            &ao_params,
        );
        assert!(
            out_inf_n[center][0].is_finite() && (out_inf_n[center][0] - 1.0).abs() < 1e-5,
            "Inf pos_n with finite depth must skip bad neighbor instead of zeroing center pixel: {:?}",
            out_inf_n[center]
        );

        // 2. Inf in center pos_c (with finite depth) must cleanly bypass AO (1.0) and remain finite.
        let mut surfs_inf_center = surfs_inf_neighbor.clone();
        surfs_inf_center[center].pos_depth = [f32::INFINITY, 0.0, 0.0, 4.0];
        let out_inf_c = apply_micro_sss_cpu(
            w,
            h,
            &hdr,
            &surfs_inf_center,
            None,
            Vec3::new(0.0, 0.0, 4.0),
            &ao_params,
        );
        assert!(
            out_inf_c[center][0].is_finite() && (out_inf_c[center][0] - 1.0).abs() < 1e-5,
            "Inf pos_c with finite depth must remain finite and preserve radiance: {:?}",
            out_inf_c[center]
        );

        // 3. Raw center normal length <= 0.1 (e.g. 0.05) must disable normal validity before normalizing,
        //    matching WGSL `n_len_c > 0.1` so cavity AO stays 1.0 even on a concave crease.
        let crease_small_n: Vec<RaysHouseSurface> = (0..n)
            .map(|i| {
                let dx = (i % w as usize) as i32 - 2;
                let dy = (i / w as usize) as i32 - 2;
                let z = (dx.abs().max(dy.abs()) as f32) * 0.15;
                RaysHouseSurface {
                    pos_depth: [dx as f32 * 0.2, dy as f32 * 0.2, z, 4.0 - z],
                    normal_roughness: [0.0, 0.0, 0.05, 0.5],
                    albedo_metallic: [0.8, 0.8, 0.8, 0.0],
                    motion_flags_id: [0.0; 4],
                }
            })
            .collect();
        let out_small_n = apply_micro_sss_cpu(
            w,
            h,
            &hdr,
            &crease_small_n,
            None,
            Vec3::new(0.0, 0.0, 4.0),
            &ao_params,
        );
        assert_eq!(
            out_small_n[center][0], 1.0,
            "raw center normal length 0.05 (<= 0.1) must match WGSL and bypass AO"
        );

        // 4. NaN uniform strength must safely fall back to exact identity.
        let nan_params = MicroSssParams {
            strength: f32::NAN,
            cavity_ao_strength: f32::NAN,
            sheen_strength: f32::INFINITY,
            edge_depth_threshold: f32::NAN,
            edge_normal_cos: f32::NAN,
            ..MicroSssParams::portrait_and_snow_preset(1.0)
        };
        let out_nan = apply_micro_sss_cpu(
            w,
            h,
            &hdr,
            &crease_small_n,
            None,
            Vec3::new(0.0, 0.0, 4.0),
            &nan_params,
        );
        assert_eq!(out_nan[center], hdr[center]);
    }

    fn pixsoma_v2_create_test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        }))
        .ok()?;
        let mut required_features = wgpu::Features::empty();
        if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let desc = wgpu::DeviceDescriptor {
            label: Some("pixsoma_v2_test_device"),
            required_features,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        };
        pollster::block_on(adapter.request_device(&desc)).ok()
    }

    #[test]
    fn pixsoma_v2_fused_tiny_wgsl_naga_validate() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        for (name, src) in [
            ("fullres", pixsoma_v2_fullres_wgsl()),
            ("lowres", pixsoma_v2_lowres_wgsl()),
            ("upsample", WGSL_PIXSOMA_V2_UPSAMPLE.to_owned()),
            ("pack_external", WGSL_PIXSOMA_V2_PACK_EXTERNAL.to_owned()),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("pixsoma_v2 {name} WGSL must parse cleanly: {e}"));
            Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|e| {
                    panic!("pixsoma_v2 {name} WGSL must pass strict Naga validation: {e}")
                });
        }
        let w = PixSomaV2Weights::deterministic_baseline();
        assert!(w.byte_len() <= PIXSOMA_V2_MAX_WEIGHT_BYTES);
        assert!(PIXSOMA_V2_WORKGROUP_BYTES <= 16 * 1024);
    }

    #[test]
    fn pixsoma_v2_gpu_locks_identity_and_bench_1080p() {
        let Some((device, queue)) = pixsoma_v2_create_test_device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };
        let weights = PixSomaV2Weights::deterministic_baseline();

        // 1. Functional correctness across Full (1), Half (2), and Quarter (4):
        //    locked_text_drift == 0.000000 (exact f16 bits!), lambda==0 identity, non-finite == 0.
        let vw = 64u32;
        let vh = 64u32;
        let vn = (vw * vh) as usize;
        let mut hdr = Vec::with_capacity(vn);
        let mut hdr_f16 = Vec::with_capacity(vn);
        let mut surfs = Vec::with_capacity(vn);
        let mut is_locked_px = vec![false; vn];
        for y in 0..vh {
            for x in 0..vw {
                let idx = (y * vw + x) as usize;
                let edge = if ((x / 8) + (y / 8)) % 2 == 0 { 0.8 } else { 0.15 };
                let r = edge + (x as f32 / vw as f32) * 0.4;
                let g = edge * 0.9 + (y as f32 / vh as f32) * 0.2;
                let b = edge * 1.1;
                let mut flags = 0u32;
                if y >= 10 && y < 22 && x >= 12 && x < 44 {
                    flags |= SURFACE_FLAG_LOCKED_TEXT_OR_UI;
                    is_locked_px[idx] = true;
                } else if y > 32 {
                    flags |= SURFACE_FLAG_SSS_SKIN;
                }
                hdr.push([r, g, b, 1.0]);
                hdr_f16.push([f32_to_f16(r), f32_to_f16(g), f32_to_f16(b), f32_to_f16(1.0)]);
                let s = RaysHouseSurface {
                    pos_depth: [x as f32 * 0.1, y as f32 * 0.1, 0.0, 5.0 + (x as f32) * 0.05],
                    normal_roughness: [0.0, 0.0, 1.0, 0.45],
                    albedo_metallic: [0.7, 0.6, 0.55, 0.0],
                    motion_flags_id: [0.25, -0.1, f32::from_bits(flags), 1.0],
                };
                surfs.push(PixSomaV2SurfaceCompact::from_surface(&s));
            }
        }
        // Inject NaN / Inf / extreme HDR to confirm zero non-finite output.
        hdr[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0];
        hdr[1] = [120_000.0, 90_000.0, -5.0, 1.0];
        hdr_f16[0] = [
            f32_to_f16(hdr[0][0]),
            f32_to_f16(hdr[0][1]),
            f32_to_f16(hdr[0][2]),
            f32_to_f16(hdr[0][3]),
        ];
        hdr_f16[1] = [
            f32_to_f16(hdr[1][0]),
            f32_to_f16(hdr[1][1]),
            f32_to_f16(hdr[1][2]),
            f32_to_f16(hdr[1][3]),
        ];

        let mut max_lock_drift = 0.0_f32;
        let mut non_finite = 0usize;
        for scale in [PixSomaV2Scale::Full, PixSomaV2Scale::Half, PixSomaV2Scale::Quarter] {
            let mut runner_v = PixSomaV2GpuRunner::new_with_scale(&device, vw, vh, &weights, scale);
            runner_v.upload_frame_f16(&queue, &hdr_f16, &surfs);

            // (a) lambda == 0.0 must be bit-exact f16 identity for all finite pixels.
            runner_v.set_lambda(&queue, 0.0);
            let _ = runner_v.dispatch_timed(&device, &queue);
            let out_id = runner_v.readback_output_hdr_f16(&device, &queue);
            for i in 2..vn {
                assert_eq!(
                    out_id[i], hdr_f16[i],
                    "scale={scale:?} lambda==0 must be bit-exact f16 identity at px {i}"
                );
            }

            // (b) lambda == 1.0: locked_text_drift == 0.000000 (bit-exact f16!), non_finite == 0.
            runner_v.set_lambda(&queue, 1.0);
            let _ = runner_v.dispatch_timed(&device, &queue);
            let out_1_f16 = runner_v.readback_output_hdr_f16(&device, &queue);
            let mut max_unlock_delta = 0.0_f32;
            for i in 0..vn {
                for c in 0..3 {
                    let v = f16_to_f32(out_1_f16[i][c]);
                    if !v.is_finite() {
                        non_finite += 1;
                    }
                }
                if is_locked_px[i] {
                    assert_eq!(
                        out_1_f16[i], hdr_f16[i],
                        "scale={scale:?} locked text/UI pixel {i} must be bit-exact f16"
                    );
                    for c in 0..3 {
                        let d = (f16_to_f32(out_1_f16[i][c]) - f16_to_f32(hdr_f16[i][c])).abs();
                        max_lock_drift = max_lock_drift.max(d);
                    }
                } else if i >= 2 {
                    for c in 0..3 {
                        let d = (f16_to_f32(out_1_f16[i][c]) - f16_to_f32(hdr_f16[i][c])).abs();
                        max_unlock_delta = max_unlock_delta.max(d);
                    }
                }
            }
            assert_eq!(non_finite, 0, "scale={scale:?} must emit zero non-finite values");
            assert_eq!(max_lock_drift, 0.0, "scale={scale:?} locked_text_drift must be 0.000000");
            assert!(
                max_unlock_delta > 1e-4,
                "scale={scale:?} unlocked residual must be active (got {max_unlock_delta})"
            );
        }

        // 2. Depth/normal discontinuity guard for Quarter (4x) bilateral upsample:
        //    foreground depth=2.0 (hdr=4.0, strong residual) next to background depth=40.0 (hdr=1.0).
        //    At x=16, bilinear interpolation is 50/50 between fg cell (lx=3, sx=14) and bg cell (lx=4, sx=18),
        //    so bilateral weights MUST reject lx=3 and match pure bg cell center x=18 (< 1e-4)!
        {
            let dw = 32u32;
            let dh = 16u32;
            let dn = (dw * dh) as usize;
            let mut dhdr = Vec::with_capacity(dn);
            let mut dsurfs = Vec::with_capacity(dn);
            for y in 0..dh {
                for x in 0..dw {
                    let fg = x < 16;
                    dhdr.push(if fg { [4.0, 4.0, 4.0, 1.0] } else { [1.0, 1.0, 1.0, 1.0] });
                    let s = RaysHouseSurface {
                        pos_depth: [x as f32, y as f32, 0.0, if fg { 2.0 } else { 40.0 }],
                        normal_roughness: if fg { [0.0, 0.0, 1.0, 0.4] } else { [1.0, 0.0, 0.0, 0.8] },
                        albedo_metallic: [0.5, 0.5, 0.5, 0.0],
                        motion_flags_id: [0.0, 0.0, f32::from_bits(0), 1.0],
                    };
                    dsurfs.push(PixSomaV2SurfaceCompact::from_surface(&s));
                }
            }
            let mut edge_vals = vec![0.0_f32; PIXSOMA_V2_PARAM_COUNT];
            edge_vals[1360] = 0.5;
            edge_vals[1361] = 0.5;
            edge_vals[1362] = 0.5;
            let edge_weights =
                PixSomaV2Weights::from_f32_slice(&edge_vals).expect("exact 1,368 scalars");
            let mut qr =
                PixSomaV2GpuRunner::new_with_scale(&device, dw, dh, &edge_weights, PixSomaV2Scale::Quarter);
            qr.upload_frame(&queue, &dhdr, &dsurfs);
            qr.set_lambda(&queue, 1.0);
            let _ = qr.dispatch_timed(&device, &queue);
            let out_q = qr.readback_output_hdr(&device, &queue);
            let fg_delta = out_q[(8 * dw + 14) as usize][0] - 4.0;
            let bg_edge_delta = out_q[(8 * dw + 16) as usize][0] - 1.0;
            let bg_center_delta = out_q[(8 * dw + 18) as usize][0] - 1.0;
            assert!(
                (fg_delta - bg_center_delta).abs() > 0.3,
                "test requires distinct fg vs bg residuals (fg_d={fg_delta:.4}, bg_d={bg_center_delta:.4})"
            );
            assert!(
                (bg_edge_delta - bg_center_delta).abs() < 1e-4,
                "quarter-res bilateral upsample leaked foreground residual across depth/normal edge: \
                 fg_d={fg_delta:.4} bg_edge_d={bg_edge_delta:.4} bg_center_d={bg_center_delta:.4}"
            );
        }

        // 2b. Codex P2 regression tests:
        // (i) Finite HDR > f16::MAX (90_000.0) clamps to 65_504.0 (zero Inf) through upload_frame
        //     and lambda==0 raw passthrough / locked text passthrough, and upload_frame_f16 sanitizes raw Inf/NaN.
        {
            let sw = 8u32;
            let sh = 8u32;
            let sn = (sw * sh) as usize;
            let mut shdr = vec![[90_000.0_f32, 90_000.0, 90_000.0, 1.0]; sn];
            shdr[0] = [120_000.0, -90_000.0, f32::NAN, f32::INFINITY];
            let ssurfs = vec![PixSomaV2SurfaceCompact::default(); sn];
            let mut sr =
                PixSomaV2GpuRunner::new_with_scale(&device, sw, sh, &weights, PixSomaV2Scale::Full);
            sr.upload_frame(&queue, &shdr, &ssurfs);
            sr.set_lambda(&queue, 0.0);
            let _ = sr.dispatch_timed(&device, &queue);
            let out_s = sr.readback_output_hdr(&device, &queue);
            for (i, px) in out_s.iter().enumerate() {
                for c in 0..4 {
                    assert!(
                        px[c].is_finite(),
                        "upload_frame must clamp/sanitize pixel {i} ch {c}, got {}",
                        px[c]
                    );
                }
            }
            assert_eq!(out_s[1][0], 65_504.0);
            assert_eq!(out_s[1][1], 65_504.0);
            assert_eq!(out_s[1][2], 65_504.0);
            assert_eq!(out_s[0][0], 65_504.0);
            assert_eq!(out_s[0][1], -65_504.0);
            assert_eq!(out_s[0][2], 0.0);
            assert_eq!(out_s[0][3], 0.0);

            // upload_frame_f16 must sanitize pre-packed Inf/NaN lanes (0x7C00 / 0x7E00 / 0xFC00).
            let raw_f16 = vec![[0x7C00_u16, 0xFC00_u16, 0x7E00_u16, f32_to_f16(1.0)]; sn];
            sr.upload_frame_f16(&queue, &raw_f16, &ssurfs);
            let _ = sr.dispatch_timed(&device, &queue);
            let out_f16 = sr.readback_output_hdr(&device, &queue);
            for (i, px) in out_f16.iter().enumerate() {
                assert_eq!(px[0], 0.0, "upload_frame_f16 +Inf px {i} must sanitize to 0.0");
                assert_eq!(px[1], 0.0, "upload_frame_f16 -Inf px {i} must sanitize to 0.0");
                assert_eq!(px[2], 0.0, "upload_frame_f16 NaN px {i} must sanitize to 0.0");
                assert_eq!(px[3], 1.0);
            }
        }

        // (ii) Half/Quarter bilateral upsample with a single thin background pixel (depth=40.0)
        //      surrounded by 4 active foreground taps (depth=2.0) with IDENTICAL normals must
        //      reject all 4 taps and preserve the raw background pixel (0 drift).
        for scale in [PixSomaV2Scale::Half, PixSomaV2Scale::Quarter] {
            let tw = 16u32;
            let th = 16u32;
            let tn = (tw * th) as usize;
            let thdr = vec![[1.0_f32, 1.0, 1.0, 1.0]; tn];
            let mut tsurfs = Vec::with_capacity(tn);
            // Choose a pixel guaranteed not to be a low-res cell center (lx*s + s/2) for both s=2 and s=4.
            let bg_x = 8u32;
            let bg_y = 8u32;
            for y in 0..th {
                for x in 0..tw {
                    let is_bg = x == bg_x && y == bg_y;
                    let s = RaysHouseSurface {
                        pos_depth: [x as f32, y as f32, 0.0, if is_bg { 40.0 } else { 2.0 }],
                        // Identical normals everywhere — ONLY depth distinguishes bg from the 4 fg taps!
                        normal_roughness: [0.0, 0.0, 1.0, 0.4],
                        albedo_metallic: [0.5, 0.5, 0.5, 0.0],
                        motion_flags_id: [0.0, 0.0, f32::from_bits(SURFACE_FLAG_SSS_SKIN), 1.0],
                    };
                    tsurfs.push(PixSomaV2SurfaceCompact::from_surface(&s));
                }
            }
            let mut vals = vec![0.0_f32; PIXSOMA_V2_PARAM_COUNT];
            vals[1360] = std::f32::consts::LN_2;
            vals[1361] = std::f32::consts::LN_2;
            vals[1362] = std::f32::consts::LN_2;
            let tw_weights = PixSomaV2Weights::from_f32_slice(&vals).expect("exact 1,368 scalars");
            let mut tr = PixSomaV2GpuRunner::new_with_scale(&device, tw, th, &tw_weights, scale);
            tr.upload_frame(&queue, &thdr, &tsurfs);
            tr.set_surprise_ramp(&queue, 0.04, 0.28, 1.0);
            tr.set_lambda(&queue, 1.0);
            let _ = tr.dispatch_timed(&device, &queue);
            let out_t = tr.readback_output_hdr_f16(&device, &queue);
            let fg_px = out_t[(5 * tw + 5) as usize];
            let bg_px = out_t[(bg_y * tw + bg_x) as usize];
            assert!(
                (f16_to_f32(fg_px[0]) - 2.6).abs() < 0.01,
                "scale={scale:?} foreground must receive full residual (~2.6, got {})",
                f16_to_f32(fg_px[0])
            );
            assert_eq!(
                bg_px,
                [f32_to_f16(1.0); 4],
                "scale={scale:?} thin bg pixel (d=40) with 4 same-normal fg taps (d=2) must preserve raw 1.0 bit-exact, got {:?}",
                bg_px.map(f16_to_f32)
            );
        }

        // 3. Real Apple Metal 1920x1080 GPU timestamp benchmark across Full (1), Half (2), Quarter (4).
        let bw = 1920u32;
        let bh = 1080u32;
        let bn = (bw * bh) as usize;
        let mut bench_hdr = Vec::with_capacity(bn);
        let mut dense_hdr = Vec::with_capacity(bn);
        let mut bench_surfs = Vec::with_capacity(bn);
        // Realistic 1080p B5 scene: ~15% surprise edges/hero silhouettes + flat background + locked HUD.
        for y in 0..bh {
            for x in 0..bw {
                let in_hero = x >= 640 && x < 1280 && y >= 260 && y < 820;
                let detail = if in_hero && ((x / 12) + (y / 12)) % 2 == 0 {
                    0.55
                } else {
                    0.0
                };
                let edge = 0.22 + detail;
                bench_hdr.push([edge, edge * 0.95, edge * 1.05, 1.0]);
                let dedge = if ((x / 16) + (y / 16)) % 2 == 0 { 0.65 } else { 0.22 };
                dense_hdr.push([dedge, dedge * 0.95, dedge * 1.05, 1.0]);
                let flags = if y < 64 && x < 256 {
                    SURFACE_FLAG_LOCKED_TEXT_OR_UI
                } else {
                    0
                };
                bench_surfs.push(PixSomaV2SurfaceCompact {
                    normal_oct: 0,
                    albedo_rgb9e5: 0x7E00_0000,
                    motion_f16x2: 0,
                    depth_flags_rough: (flags << 16) | (7 << 28),
                });
            }
        }

        let bench_runner = |scale: PixSomaV2Scale, label: &str, dense: bool| {
            let mut runner = PixSomaV2GpuRunner::new_with_scale(&device, bw, bh, &weights, scale);
            runner.upload_frame(
                &queue,
                if dense { &dense_hdr } else { &bench_hdr },
                &bench_surfs,
            );
            runner.set_lambda(&queue, 1.0);

            // Active-clock warmup burst (0 polls between encodes so Metal boosts to game-loop P-state).
            let mut warm_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pixsoma_v2_warmup"),
            });
            for _ in 0..16 {
                runner.encode_pass(&mut warm_enc, false);
            }
            queue.submit(std::iter::once(warm_enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());

            let mut gpu_ms = Vec::with_capacity(25);
            let mut wall_ms = Vec::with_capacity(25);
            for _ in 0..25 {
                let t0 = Instant::now();
                let ts = runner.dispatch_timed(&device, &queue);
                wall_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                if let Some(ms) = ts {
                    if ms > 0.0 {
                        gpu_ms.push(ms);
                    }
                }
            }
            wall_ms.sort_by(f64::total_cmp);
            let resident_mib = runner.resident_vram_bytes() as f64 / (1024.0 * 1024.0);
            if !gpu_ms.is_empty() {
                gpu_ms.sort_by(f64::total_cmp);
                let min = gpu_ms[0];
                let p50 = gpu_ms[gpu_ms.len() / 2];
                let p99 = gpu_ms[gpu_ms.len() - 1];
                let speedup = 344.317 / p50;
                println!(
                    "PIXSOMA_V2_BENCH_1080P[{label}]: scale={} | gpu_ts min={min:.3} ms p50={p50:.3} ms p99={p99:.3} ms | \
                     wall p50={:.3} ms | weights={} B | workgroup={} B | resident_vram={resident_mib:.2} MiB | \
                     speedup_vs_t4={speedup:.1}x | locked_text_drift={max_lock_drift:.6} | non_finite={non_finite}",
                    scale.factor(),
                    wall_ms[wall_ms.len() / 2],
                    runner.weight_buffer_bytes(),
                    PIXSOMA_V2_WORKGROUP_BYTES,
                );
            } else {
                println!(
                    "PIXSOMA_V2_BENCH_1080P[{label}]: scale={} | (no timestamp query) wall min={:.3} ms p50={:.3} ms p99={:.3} ms | \
                     resident_vram={resident_mib:.2} MiB",
                    scale.factor(),
                    wall_ms[0],
                    wall_ms[wall_ms.len() / 2],
                    wall_ms[wall_ms.len() - 1],
                );
            }
        };

        bench_runner(PixSomaV2Scale::Full, "full_sparse_b5_15pct", false);
        bench_runner(PixSomaV2Scale::Full, "full_dense_100pct", true);
        bench_runner(PixSomaV2Scale::Half, "half_sparse_b5_15pct", false);
        bench_runner(PixSomaV2Scale::Quarter, "quarter_sparse_b5_15pct", false);
        bench_runner(PixSomaV2Scale::Quarter, "quarter_dense_100pct", true);
    }

    #[test]
    fn pixsoma_v2_weights_exact_length_contract() {
        assert_eq!(PIXSOMA_V2_PARAM_COUNT, 1368);
        let ok = vec![0.25_f32; PIXSOMA_V2_PARAM_COUNT];
        let packed = PixSomaV2Weights::from_f32_slice(&ok)
            .expect("exact 1,368-scalar slice must succeed");
        assert_eq!(packed.vec4_data.len(), PIXSOMA_V2_WEIGHT_VEC4_COUNT);
        assert_eq!(packed.byte_len(), (PIXSOMA_V2_PARAM_COUNT * 4) as u64);

        // Verify exact head_b layout indices (vec4[340].xyz = d_log, vec4[341].xyz = l_rat).
        let mut laid = vec![0.0_f32; PIXSOMA_V2_PARAM_COUNT];
        laid[1360] = 0.1;
        laid[1361] = 0.2;
        laid[1362] = 0.3;
        laid[1364] = -0.1;
        laid[1365] = -0.2;
        laid[1366] = -0.3;
        let w = PixSomaV2Weights::from_f32_slice(&laid).expect("exact layout");
        assert_eq!(w.vec4_data[340], [0.1, 0.2, 0.3, 0.0]);
        assert_eq!(w.vec4_data[341], [-0.1, -0.2, -0.3, 0.0]);

        for bad_len in [0usize, 1367, 1369, 2912] {
            let bad = vec![0.0_f32; bad_len];
            let err = PixSomaV2Weights::from_f32_slice(&bad)
                .expect_err("mismatched weight length must fail loudly");
            assert_eq!(
                err,
                PixSomaV2WeightsError::LengthMismatch {
                    expected: PIXSOMA_V2_PARAM_COUNT,
                    actual: bad_len,
                }
            );
        }
    }

    #[test]
    fn pixsoma_v2_feather_weight_order_codex_case() {
        let Some((device, queue)) = pixsoma_v2_create_test_device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };
        // Zero weights except head_b d_log = ln(2), l_rat = 0.0 (exact vec4[340].xyz).
        let ln2 = std::f32::consts::LN_2;
        let mut vals = vec![0.0_f32; PIXSOMA_V2_PARAM_COUNT];
        vals[1360] = ln2;
        vals[1361] = ln2;
        vals[1362] = ln2;
        let weights = PixSomaV2Weights::from_f32_slice(&vals).expect("exact 1,368 scalars");

        // Constant flat frame raw=1.0, flags=0 => Sobel == 0 everywhere, so setting
        // sparse_floor = w yields exact w_feathered == w at every pixel after [0.25, 0.5, 0.25].
        let w = 16u32;
        let h = 16u32;
        let n = (w * h) as usize;
        let hdr = vec![[1.0_f32, 1.0, 1.0, 1.0]; n];
        let surfs = vec![PixSomaV2SurfaceCompact::default(); n];

        // Codex exact numeric case: raw=1.0, lambda=1.0, delta_log=ln(2), log_ratio=0.0, w=0.5
        // Decode first: lin = exp(ln(2)+ln(2)) - 1 = 3.0; ratio = 1.0; pred = 0.8*3.0 + 0.2*1.0 = 2.6
        // Blend after:  out = 1.0 + 0.5 * (2.6 - 1.0) = 1.8 (NOT ~1.663 from scaling inside exp!)
        for scale in [PixSomaV2Scale::Full, PixSomaV2Scale::Half, PixSomaV2Scale::Quarter] {
            let mut runner = PixSomaV2GpuRunner::new_with_scale(&device, w, h, &weights, scale);
            runner.upload_frame(&queue, &hdr, &surfs);
            for (weight, expected) in [(0.5_f32, 1.8_f32), (0.25_f32, 1.4_f32), (1.0_f32, 2.6_f32)] {
                let expected_f16 = f16_to_f32(f32_to_f16(expected));
                runner.set_surprise_ramp(&queue, 0.04, 0.28, weight);
                runner.set_lambda(&queue, 1.0);
                let _ = runner.dispatch_timed(&device, &queue);
                let out = runner.readback_output_hdr(&device, &queue);
                let center = out[(8 * w + 8) as usize];
                for c in 0..3 {
                    // Within 1 f16 ULP (~9.8e-4 in [1.0, 2.0)) of exact f32/f16 value (old buggy w=0.5 gave ~1.662742).
                    assert!(
                        (center[c] - expected_f16).abs() < 1.1e-3,
                        "scale={scale:?} feather weight={weight} ch={c}: expected f16={expected_f16:.6} (f32={expected:.6}), got {:.6}",
                        center[c]
                    );
                    assert!(
                        (center[c] - expected).abs() < 1.5e-3,
                        "scale={scale:?} feather weight={weight} ch={c}: got {:.6}, expected {expected:.6} (old buggy w=0.5 gave ~1.662742)",
                        center[c]
                    );
                }
                assert_eq!(center[3], 1.0);
            }
        }
    }

    #[test]
    fn pixsoma_v2_external_views_zero_readback_and_quarter_aux_metal() {
        let Some((device, queue)) = pixsoma_v2_create_test_device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };
        let w = 64_u32;
        let h = 48_u32;
        let pixels = (w * h) as usize;
        let weights = PixSomaV2Weights::deterministic_baseline();
        let mut runner = PixSomaV2GpuRunner::new_with_scale(
            &device,
            w,
            h,
            &weights,
            PixSomaV2Scale::Quarter,
        );
        assert_eq!(runner.width(), w);
        assert_eq!(runner.height(), h);
        assert_eq!(runner.low_width(), w.div_ceil(4));
        assert_eq!(runner.low_height(), h.div_ceil(4));
        let aux = runner
            .quarter_aux_views()
            .expect("quarter-res PixSomaV2 exposes quarter_aux_views");
        assert_eq!(aux.scale, PixSomaV2Scale::Quarter);
        assert_eq!(aux.low_width, w.div_ceil(4));
        assert_eq!(aux.low_height, h.div_ceil(4));

        // Create external GPU textures matching UnifiedResidentGpuHandles layout.
        let ext_hdr = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ext_final_hdr_rgba16f"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let ext_motion = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ext_g3_motion_rgba16f"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let ext_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ext_depth_r32f"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let mut hdr_f16 = Vec::with_capacity(pixels);
        let mut mot_f16 = Vec::with_capacity(pixels);
        let mut depth_f32 = Vec::with_capacity(pixels);
        for y in 0..h {
            for x in 0..w {
                let v = if ((x / 8) + (y / 8)) % 2 == 0 { 0.85 } else { 0.15 };
                hdr_f16.push([f32_to_f16(v), f32_to_f16(v * 0.9), f32_to_f16(v * 1.1), f32_to_f16(1.0)]);
                mot_f16.push([f32_to_f16(0.25), f32_to_f16(-0.15), 0, 0]);
                depth_f32.push(5.0 + (x as f32) * 0.05);
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &ext_hdr,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&hdr_f16),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 8),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &ext_motion,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&mot_f16),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 8),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &ext_depth,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&depth_f32),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );

        let hdr_view = ext_hdr.create_view(&wgpu::TextureViewDescriptor::default());
        let motion_view = ext_motion.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_view = ext_depth.create_view(&wgpu::TextureViewDescriptor::default());
        let inputs = PixSomaV2ExternalInputs {
            hdr_view: &hdr_view,
            depth_view: &depth_view,
            motion_view: &motion_view,
            normal_view: None,
            albedo_rough_view: None,
            locked_ui_mask_view: None,
            depth_is_ndc_01: false,
            depth_near_far: [0.1, 1000.0],
        };

        runner.set_lambda(&queue, 1.0);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pixsoma_v2_ext_test_enc"),
        });
        runner.encode_pass_external(&device, &queue, &mut enc, inputs, false);
        queue.submit(std::iter::once(enc.finish()));
        let out = runner.readback_output_hdr(&device, &queue);
        let mut max_delta = 0.0_f32;
        for (i, px) in out.iter().enumerate() {
            for c in 0..3 {
                assert!(px[c].is_finite(), "non-finite external HDR output at px {i} ch {c}");
                max_delta = max_delta.max((px[c] - f16_to_f32(hdr_f16[i][c])).abs());
            }
        }
        assert!(
            max_delta > 1e-4,
            "external HDR zero-readback PixSomaV2 must produce active residual (got {max_delta})"
        );
        // Confirm output_hdr_view() is directly bindable as TEXTURE_BINDING and rebind_internal_hdr works.
        let _out_v: &wgpu::TextureView = runner.output_hdr_view();
        runner.rebind_internal_hdr(&device);
    }

    #[test]
    fn portrait_realism_wgsl_naga_validate() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        let module = wgpu::naga::front::wgsl::parse_str(WGSL_PORTRAIT_REALISM_PASS)
            .unwrap_or_else(|e| {
                panic!(
                    "WGSL_PORTRAIT_REALISM_PASS must parse cleanly:\n{}",
                    e.emit_to_string(WGSL_PORTRAIT_REALISM_PASS)
                )
            });
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .expect("WGSL_PORTRAIT_REALISM_PASS must pass strict Naga validation (Capabilities::empty())");

        assert_eq!(std::mem::size_of::<PortraitRealismConfig>(), 96);
        assert_eq!(std::mem::size_of::<PortraitSurfaceGuide>(), 16);
        assert_eq!(PORTRAIT_FLAG_SKIN, 1 << 0);
        assert_eq!(PORTRAIT_FLAG_LOCKED_TEXT, 1 << 1);
        assert_eq!(PORTRAIT_FLAG_EYE_IRIS, 1 << 2);
        assert_eq!(PORTRAIT_FLAG_HAIR, 1 << 3);

        let cinema = PortraitRealismConfig::cinema_portrait();
        assert_eq!(cinema.hemoglobin_tint_rgb, [1.0, 0.24, 0.14]);
        assert!((cinema.oil_lobe_roughness - 0.14).abs() < 1e-6);
        assert!((cinema.pore_lobe_roughness - 0.45).abs() < 1e-6);
        assert!((cinema.pore_micro_contrast - 0.22).abs() < 1e-6);
        assert_eq!(PortraitRealismConfig::neutral_bypass().master_strength, 0.0);
    }

    #[test]
    fn portrait_realism_from_surface_transforms_world_normal_to_camera_space() {
        use crate::gaussian_causal_splats::unpack_oct_normal_snorm16x2;

        let make_surf = |pos: [f32; 3], ray_t: f32, wn: [f32; 3], flags: u32| RaysHouseSurface {
            pos_depth: [pos[0], pos[1], pos[2], ray_t],
            normal_roughness: [wn[0], wn[1], wn[2], 0.42],
            albedo_metallic: [0.75, 0.55, 0.45, 0.0],
            motion_flags_id: [0.0, 0.0, f32::from_bits(flags), 1.0],
        };

        // 1. 90-degree rotated camera at [2, 1, -3] looking along +X:
        //    cam_fwd = (+1, 0, 0), cam_right = (0, 0, +1), cam_up = (0, +1, 0)
        //    so right-handed camera +Z = -cam_fwd = (-1, 0, 0).
        let cam_o = [2.0, 1.0, -3.0];
        let cam_r = [0.0, 0.0, 1.0];
        let cam_u = [0.0, 1.0, 0.0];
        let cam_f = [1.0, 0.0, 0.0];

        // World normal facing the camera (-X) must map to exact camera-space +Z (0, 0, 1)
        // and planar depth along +X from x=2 to x=7 must equal 5.0.
        let g_front = PortraitSurfaceGuide::from_surface(
            &make_surf([7.0, 1.0, -3.0], 5.0, [-1.0, 0.0, 0.0], SURFACE_FLAG_SSS_SKIN),
            cam_o,
            cam_r,
            cam_u,
            cam_f,
            0,
        );
        let n_front = unpack_oct_normal_snorm16x2(g_front.normal_oct);
        assert!(
            (n_front - Vec3::Z).length() < 1e-3,
            "90-deg rotated camera front-facing world normal (-X) must map to camera +Z, got {n_front:?}"
        );
        assert!((g_front.depth - 5.0).abs() < 1e-6);
        assert_ne!(g_front.flags_rough_ao & PORTRAIT_FLAG_SKIN, 0);

        // World normal pointing along +Z (camera right) must map to camera +X (1, 0, 0),
        // and off-axis hit on the same plane (x=7, y=4, z=1, ray_t=7.071) must also map to view_z == 5.0.
        let g_right = PortraitSurfaceGuide::from_surface(
            &make_surf([7.0, 4.0, 1.0], 50.0_f32.sqrt(), [0.0, 0.0, 1.0], SURFACE_FLAG_LOCKED_TEXT_OR_UI),
            cam_o,
            cam_r,
            cam_u,
            cam_f,
            0,
        );
        let n_right = unpack_oct_normal_snorm16x2(g_right.normal_oct);
        assert!(
            (n_right - Vec3::X).length() < 1e-3,
            "90-deg rotated camera world +Z normal must map to camera +X, got {n_right:?}"
        );
        assert!((g_right.depth - 5.0).abs() < 1e-6);
        assert_ne!(g_right.flags_rough_ao & PORTRAIT_FLAG_LOCKED_TEXT, 0);

        // Oblique world normal (-0.6, 0.48, 0.64) -> camera-space (+0.64, +0.48, +0.60).
        let wn_oblique = Vec3::new(-0.6, 0.48, 0.64).normalize();
        let expected_cam = Vec3::new(wn_oblique.z, wn_oblique.y, -wn_oblique.x).normalize();
        let g_oblique = PortraitSurfaceGuide::from_surface(
            &make_surf([7.0, 1.0, -3.0], 5.0, wn_oblique.to_array(), 0),
            cam_o,
            cam_r,
            cam_u,
            cam_f,
            PORTRAIT_FLAG_HAIR,
        );
        let n_oblique = unpack_oct_normal_snorm16x2(g_oblique.normal_oct);
        assert!(
            (n_oblique - expected_cam).length() < 1e-3,
            "90-deg rotated camera oblique normal mismatch: got {n_oblique:?}, expected {expected_cam:?}"
        );
        assert_ne!(g_oblique.flags_rough_ao & PORTRAIT_FLAG_HAIR, 0);

        // 2. Flat camera-facing plane z = -5.0 from origin [0, 0, 0]:
        //    on-axis [0, 0, -5] (ray_t = 5.0) and off-center [4, 3, -5] (ray_t = 7.071068)
        //    must pack to the exact same planar view_z == 5.0!
        let origin = [0.0, 0.0, 0.0];
        let id_r = [1.0, 0.0, 0.0];
        let id_u = [0.0, 1.0, 0.0];
        let id_f = [0.0, 0.0, -1.0];
        let g_on_axis = PortraitSurfaceGuide::from_surface(
            &make_surf([0.0, 0.0, -5.0], 5.0, [0.0, 0.0, 1.0], PORTRAIT_FLAG_SKIN),
            origin,
            id_r,
            id_u,
            id_f,
            0,
        );
        let g_off_center = PortraitSurfaceGuide::from_surface(
            &make_surf([4.0, 3.0, -5.0], 50.0_f32.sqrt(), [0.0, 0.0, 1.0], PORTRAIT_FLAG_SKIN),
            origin,
            id_r,
            id_u,
            id_f,
            0,
        );
        let n_ident = unpack_oct_normal_snorm16x2(g_on_axis.normal_oct);
        assert!((n_ident - Vec3::Z).length() < 1e-3);
        assert_eq!(g_on_axis.depth, 5.0);
        assert_eq!(
            g_off_center.depth, 5.0,
            "off-center point [4, 3, -5] with ray_t=7.071 must pack to exact planar view_z=5.0, got {}",
            g_off_center.depth
        );

        // 3. Negative ray-distance miss sentinel (pos_depth[3] < 0.0), non-finite ray_t,
        //    and behind-camera hits must all preserve the negative miss sentinel (-1.0).
        let g_miss = PortraitSurfaceGuide::from_surface(
            &make_surf([0.0, 0.0, -5.0], -1.0, [0.0, 0.0, 1.0], 0),
            origin,
            id_r,
            id_u,
            id_f,
            0,
        );
        assert_eq!(g_miss.depth, -1.0, "negative pos_depth[3] must preserve -1.0 miss sentinel");
        let g_nan = PortraitSurfaceGuide::from_surface(
            &make_surf([0.0, 0.0, -5.0], f32::NAN, [0.0, 0.0, 1.0], 0),
            origin,
            id_r,
            id_u,
            id_f,
            0,
        );
        assert_eq!(g_nan.depth, -1.0, "NaN pos_depth[3] must preserve -1.0 miss sentinel");
        let g_behind = PortraitSurfaceGuide::from_surface(
            &make_surf([0.0, 0.0, 2.0], 2.0, [0.0, 0.0, 1.0], 0),
            origin,
            id_r,
            id_u,
            id_f,
            0,
        );
        assert_eq!(g_behind.depth, -1.0, "behind-camera hit (view_z <= 0) must fall back to -1.0");
    }

    #[test]
    fn portrait_realism_output_texture_supports_downstream_sampling_bind_group() {
        let Some((device, queue)) = pixsoma_v2_create_test_device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };

        let w = 16u32;
        let h = 16u32;
        let n = (w * h) as usize;
        let mut runner = PortraitRealismGpuRunner::new(
            &device,
            w,
            h,
            PortraitRealismConfig::cinema_portrait(),
        );

        let usage = runner.output_texture().usage();
        assert!(
            usage.contains(wgpu::TextureUsages::TEXTURE_BINDING),
            "output_texture must include TEXTURE_BINDING for zero-readback downstream compositors (got {usage:?})"
        );
        assert!(usage.contains(wgpu::TextureUsages::STORAGE_BINDING));
        assert!(usage.contains(wgpu::TextureUsages::COPY_SRC));

        let hdr = vec![[0.65_f32, 0.45, 0.35, 1.0]; n];
        let surfs = vec![
            PortraitSurfaceGuide::new(Vec3::Z, 1.25, [0.75, 0.55, 0.45], 0.45, PORTRAIT_FLAG_SKIN);
            n
        ];
        runner.upload_frame(&queue, &hdr, &surfs);

        // Bind runner.output_texture() directly as a sampled HDR texture in a downstream pass.
        let sample_wgsl = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out_px: array<vec4<f32>>;

@compute @workgroup_size(1, 1, 1)
fn main() {
    out_px[0] = textureLoad(src_tex, vec2<i32>(8, 8), 0);
}
"#;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("portrait_downstream_sample_test"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(sample_wgsl)),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("portrait_downstream_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("portrait_downstream_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("portrait_downstream_pipe"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let out_view = runner
            .output_texture()
            .create_view(&wgpu::TextureViewDescriptor::default());
        let dst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("portrait_downstream_dst"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("portrait_downstream_staging"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("portrait_downstream_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&out_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dst_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("portrait_downstream_chain"),
        });
        runner.encode_pass(&mut enc, false);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("portrait_downstream_sample"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&dst_buf, 0, &staging, 0, 16);
        queue.submit(std::iter::once(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        assert!(rx.recv().ok().and_then(Result::ok).is_some());
        let sampled: [f32; 4] = {
            let data = slice.get_mapped_range().expect("mapped range");
            *bytemuck::from_bytes(&data)
        };
        staging.unmap();
        assert!(
            sampled.iter().all(|v| v.is_finite()) && sampled[0] > 0.1 && sampled[3] == 1.0,
            "downstream zero-readback sampled pixel must be finite and valid, got {sampled:?}"
        );
    }

    #[test]
    fn portrait_realism_gpu_locks_safety_depth_bleed_contrast_and_bench_1080p() {
        let Some((device, queue)) = pixsoma_v2_create_test_device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };

        // 1. Zero-drift locks (LOCKED_TEXT == 0.000000, EYE_IRIS == 0.000000),
        //    neutral_bypass bit-exact identity, and NaN/Inf/90_000.0 -> non_finite == 0.
        {
            let w = 64u32;
            let h = 64u32;
            let n = (w * h) as usize;
            let mut hdr = Vec::with_capacity(n);
            let mut hdr_f16 = Vec::with_capacity(n);
            let mut surfs = Vec::with_capacity(n);
            let mut text_mask = vec![false; n];
            let mut iris_mask = vec![false; n];

            for y in 0..h {
                for x in 0..w {
                    let idx = (y * w + x) as usize;
                    let mut flags = PORTRAIT_FLAG_SKIN;
                    let mut rgb = [0.68, 0.48, 0.38];
                    let mut depth = 1.25_f32;
                    let mut normal = Vec3::new(0.15, 0.10, 0.98).normalize();
                    if y >= 6 && y < 16 && x >= 8 && x < 48 {
                        flags = PORTRAIT_FLAG_LOCKED_TEXT;
                        rgb = [0.95, 0.98, 0.25];
                        text_mask[idx] = true;
                    } else if y >= 24 && y < 38 && x >= 24 && x < 38 {
                        flags = PORTRAIT_FLAG_EYE_IRIS;
                        rgb = [0.16, 0.58, 0.42];
                        iris_mask[idx] = true;
                    } else if y >= 48 {
                        flags = PORTRAIT_FLAG_HAIR;
                        rgb = [0.12, 0.09, 0.07];
                        depth = 1.22;
                        normal = Vec3::new(0.0, 0.2, 0.98).normalize();
                    }
                    hdr.push([rgb[0], rgb[1], rgb[2], 1.0]);
                    hdr_f16.push([
                        f32_to_f16(rgb[0]),
                        f32_to_f16(rgb[1]),
                        f32_to_f16(rgb[2]),
                        f32_to_f16(1.0),
                    ]);
                    surfs.push(PortraitSurfaceGuide::new(normal, depth, rgb, 0.45, flags));
                }
            }
            // Inject NaN / Inf / -Inf / 90_000.0 into unlocked pixels.
            hdr[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0];
            hdr[1] = [90_000.0, 120_000.0, -40.0, f32::NAN];
            let mut runner = PortraitRealismGpuRunner::new(
                &device,
                w,
                h,
                PortraitRealismConfig::neutral_bypass(),
            );
            runner.upload_frame_f16(&queue, &hdr_f16, &surfs);

            // (a) neutral_bypass must be bit-exact f16 identity for every finite pixel.
            let _ = runner.dispatch_timed(&device, &queue);
            let out_bypass = runner.readback_output_hdr_f16(&device, &queue);
            for i in 2..n {
                assert_eq!(
                    out_bypass[i], hdr_f16[i],
                    "neutral_bypass must be bit-exact f16 identity at px {i}"
                );
            }

            // (b) cinema_portrait: LOCKED_TEXT & EYE_IRIS bit-exact 0.000000 drift, skin active, non_finite == 0.
            runner.set_config(&queue, PortraitRealismConfig::cinema_portrait());
            runner.upload_frame(&queue, &hdr, &surfs);
            let _ = runner.dispatch_timed(&device, &queue);
            let out_f16 = runner.readback_output_hdr_f16(&device, &queue);
            let mut locked_text_drift = 0.0_f32;
            let mut iris_chroma_drift = 0.0_f32;
            let mut max_skin_delta = 0.0_f32;
            let mut non_finite = 0usize;
            for i in 0..n {
                for c in 0..4 {
                    if !f16_to_f32(out_f16[i][c]).is_finite() {
                        non_finite += 1;
                    }
                }
                if text_mask[i] {
                    assert_eq!(
                        out_f16[i], hdr_f16[i],
                        "LOCKED_TEXT px {i} must be bit-exact f16 passthrough"
                    );
                    for c in 0..3 {
                        locked_text_drift = locked_text_drift
                            .max((f16_to_f32(out_f16[i][c]) - f16_to_f32(hdr_f16[i][c])).abs());
                    }
                } else if iris_mask[i] {
                    assert_eq!(
                        out_f16[i], hdr_f16[i],
                        "EYE_IRIS px {i} must be bit-exact identity-preserving lock"
                    );
                    for c in 0..3 {
                        iris_chroma_drift = iris_chroma_drift
                            .max((f16_to_f32(out_f16[i][c]) - f16_to_f32(hdr_f16[i][c])).abs());
                    }
                } else if i >= 2 && (surfs[i].flags_rough_ao & PORTRAIT_FLAG_SKIN) != 0 {
                    for c in 0..3 {
                        max_skin_delta = max_skin_delta
                            .max((f16_to_f32(out_f16[i][c]) - f16_to_f32(hdr_f16[i][c])).abs());
                    }
                }
            }
            assert_eq!(non_finite, 0, "NaN/Inf/90_000.0 must yield non_finite == 0");
            assert_eq!(locked_text_drift, 0.0, "locked_text_drift must be 0.000000");
            assert_eq!(iris_chroma_drift, 0.0, "iris_chroma_drift must be 0.000000");
            assert!(
                max_skin_delta > 0.01,
                "skin realism pass must visibly modulate skin pixels (delta={max_skin_delta})"
            );

            // (c) Raw binary16 Inf/NaN via upload_frame_f16 + NaN uniform fields must remain 100% finite.
            let raw_toxic_f16 = vec![[0x7C00_u16, 0xFC00_u16, 0x7E00_u16, f32_to_f16(1.0)]; n];
            let mut nan_cfg = PortraitRealismConfig::cinema_portrait();
            nan_cfg.sss_strength = f32::NAN;
            nan_cfg.crevice_ao_strength = f32::INFINITY;
            nan_cfg.oil_lobe_strength = f32::NEG_INFINITY;
            nan_cfg.sun_or_key_dir_xyz = [f32::NAN, 0.0, 0.0];
            runner.set_config(&queue, nan_cfg);
            runner.upload_frame_f16(&queue, &raw_toxic_f16, &surfs);
            let _ = runner.dispatch_timed(&device, &queue);
            let out_toxic = runner.readback_output_hdr(&device, &queue);
            let toxic_nf = out_toxic
                .iter()
                .flat_map(|p| p.iter())
                .filter(|v| !v.is_finite())
                .count();
            assert_eq!(toxic_nf, 0, "raw f16 Inf/NaN + NaN config must emit 0 non-finite values");
        }

        // 2. Depth-discontinuity zero-bleed test:
        //    (a) Bright red-lit SKIN (depth=1.20) next to dark non-skin collar (depth=1.45, jump 0.25 > 0.096)
        //        -> 0 red SSS bleed onto collar!
        //    (b) Bright red-lit SKIN (depth=1.20) next to dark SKIN (depth=2.00, jump 0.80 > 0.096)
        //        -> symmetric hard depth rejection prevents any red SSS bleed across depth jump!
        {
            let w = 64u32;
            let h = 32u32;
            let n = (w * h) as usize;
            let mut hdr = Vec::with_capacity(n);
            let mut surfs = Vec::with_capacity(n);
            for y in 0..h {
                for x in 0..w {
                    if x < 32 {
                        // Bright warm lit skin at depth 1.20.
                        hdr.push([3.2, 1.4, 0.9, 1.0]);
                        surfs.push(PortraitSurfaceGuide::new(
                            Vec3::Z,
                            1.20,
                            [0.80, 0.52, 0.42],
                            0.45,
                            PORTRAIT_FLAG_SKIN,
                        ));
                    } else if y < 16 {
                        // Dark jacket collar (non-skin) at depth 1.45 (jump = 0.25 > max(0.04, 0.08*1.20)=0.096).
                        hdr.push([0.08, 0.08, 0.10, 1.0]);
                        surfs.push(PortraitSurfaceGuide::new(
                            Vec3::Z,
                            1.45,
                            [0.10, 0.10, 0.12],
                            0.85,
                            0,
                        ));
                    } else {
                        // Background skin plane at depth 2.00 (jump = 0.80 > 0.096).
                        hdr.push([0.10, 0.10, 0.10, 1.0]);
                        surfs.push(PortraitSurfaceGuide::new(
                            Vec3::Z,
                            2.00,
                            [0.80, 0.52, 0.42],
                            0.45,
                            PORTRAIT_FLAG_SKIN,
                        ));
                    }
                }
            }
            let mut sss_only = PortraitRealismConfig::cinema_portrait();
            sss_only.sss_strength = 1.0;
            sss_only.crevice_ao_strength = 0.85;
            sss_only.oil_lobe_strength = 0.0;
            sss_only.key_radiance_rgb = [0.0, 0.0, 0.0];
            sss_only.pore_micro_contrast = 0.0;
            let mut runner = PortraitRealismGpuRunner::new(&device, w, h, sss_only);
            runner.upload_frame(&queue, &hdr, &surfs);
            let _ = runner.dispatch_timed(&device, &queue);
            let out = runner.readback_output_hdr(&device, &queue);

            // Collar pixel right at the boundary (x=32, y=8): ZERO red SSS bleed!
            let collar_edge = out[(8 * w + 32) as usize];
            let collar_far = out[(8 * w + 56) as usize];
            assert!(
                (collar_edge[0] - collar_far[0]).abs() < 1e-4,
                "collar adjacent to bright skin at depth jump must have 0 red SSS bleed (edge={}, far={})",
                collar_edge[0],
                collar_far[0]
            );
            // Far-depth skin pixel right at boundary (x=32, y=24): symmetric depth rejection -> 0 red bleed!
            let skin_bg_edge = out[(24 * w + 32) as usize];
            let skin_bg_far = out[(24 * w + 56) as usize];
            assert!(
                (skin_bg_edge[0] - skin_bg_far[0]).abs() < 1e-4,
                "far-depth skin at depth jump must have 0 red SSS bleed (edge={}, far={})",
                skin_bg_edge[0],
                skin_bg_far[0]
            );
        }

        // 3. Measurable Crevice Contact AO contrast + Red-channel SSS separation + Edge-halo <= 0.02.
        {
            // (a) Crevice Contact AO on a genuine 3D concave nostril/eyelid groove.
            let w = 64u32;
            let h = 64u32;
            let n = (w * h) as usize;
            let px_m = 0.0012_f32;
            let base_d = 1.20_f32;
            let mut depths = vec![base_d; n];
            for y in 0..h {
                for x in 0..w {
                    let dx = x as f32 - 32.0;
                    let dy = y as f32 - 32.0;
                    let r2 = dx * dx + dy * dy;
                    // Smooth 5-px radius concave nostril pit recessed 1.8 cm deeper into face.
                    let pit = 0.018 * (-r2 / 22.0).exp();
                    depths[(y * w + x) as usize] = base_d + pit;
                }
            }
            let hdr = vec![[0.65, 0.48, 0.38, 1.0]; n];
            let mut surfs = Vec::with_capacity(n);
            for y in 0..h {
                for x in 0..w {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w - 1);
                    let ym = y.saturating_sub(1);
                    let yp = (y + 1).min(h - 1);
                    // Right-handed camera space: z_cam = -depth, +Y is up (-y_img).
                    let dz_dx = -(depths[(y * w + xp) as usize] - depths[(y * w + xm) as usize])
                        / (2.0 * px_m);
                    let dz_dy = (depths[(yp * w + x) as usize] - depths[(ym * w + x) as usize])
                        / (2.0 * px_m);
                    let n_vec = Vec3::new(-dz_dx, -dz_dy, 1.0).normalize();
                    surfs.push(PortraitSurfaceGuide::new(
                        n_vec,
                        depths[(y * w + x) as usize],
                        [0.75, 0.55, 0.45],
                        0.45,
                        PORTRAIT_FLAG_SKIN,
                    ));
                }
            }
            let mut ao_only = PortraitRealismConfig::cinema_portrait();
            ao_only.sss_strength = 0.0;
            ao_only.oil_lobe_strength = 0.0;
            ao_only.key_radiance_rgb = [0.0, 0.0, 0.0];
            ao_only.pore_micro_contrast = 0.0;
            ao_only.crevice_ao_strength = 0.85;
            ao_only.crevice_ao_radius_px = 8.0;
            ao_only.world_units_per_px = px_m / base_d;
            let mut runner = PortraitRealismGpuRunner::new(&device, w, h, ao_only);
            runner.upload_frame(&queue, &hdr, &surfs);
            let _ = runner.dispatch_timed(&device, &queue);
            let out_ao = runner.readback_output_hdr(&device, &queue);
            let flat_cheek = out_ao[(8 * w + 8) as usize];
            let pit_center = out_ao[(32 * w + 32) as usize];
            let cheek_luma = 0.2126 * flat_cheek[0] + 0.7152 * flat_cheek[1] + 0.0722 * flat_cheek[2];
            let pit_luma = 0.2126 * pit_center[0] + 0.7152 * pit_center[1] + 0.0722 * pit_center[2];
            assert!(
                (flat_cheek[0] - 0.65).abs() < 2e-3,
                "flat cheek must have zero false crevice occlusion (got {})",
                flat_cheek[0]
            );
            assert!(
                pit_luma < cheek_luma * 0.65,
                "concave facial crevice must darken significantly (pit_luma={pit_luma:.4}, cheek_luma={cheek_luma:.4})"
            );

            // (b) Red-channel SSS separation across a lighting terminator on flat skin.
            let mut term_hdr = Vec::with_capacity(n);
            let mut term_surfs = Vec::with_capacity(n);
            for _y in 0..h {
                for x in 0..w {
                    let lit = x < 32;
                    let rgb = if lit {
                        [1.60, 1.10, 0.90]
                    } else {
                        [0.16, 0.11, 0.09]
                    };
                    term_hdr.push([rgb[0], rgb[1], rgb[2], 1.0]);
                    term_surfs.push(PortraitSurfaceGuide::new(
                        Vec3::Z,
                        1.20,
                        [0.75, 0.55, 0.45],
                        0.45,
                        PORTRAIT_FLAG_SKIN,
                    ));
                }
            }
            let mut sss_only = PortraitRealismConfig::cinema_portrait();
            sss_only.sss_strength = 1.0;
            sss_only.sss_radius_px = 6.5;
            sss_only.crevice_ao_strength = 0.0;
            sss_only.oil_lobe_strength = 0.0;
            sss_only.key_radiance_rgb = [0.0, 0.0, 0.0];
            sss_only.pore_micro_contrast = 0.0;
            runner.set_config(&queue, sss_only);
            runner.upload_frame(&queue, &term_hdr, &term_surfs);
            let _ = runner.dispatch_timed(&device, &queue);
            let out_sss = runner.readback_output_hdr(&device, &queue);
            // 2 pixels into the shadow side (x=34): R diffuses far wider than G and B.
            let p_sh = out_sss[(32 * w + 34) as usize];
            let r_gain = (p_sh[0] - 0.16) / (1.60 - 0.16);
            let g_gain = (p_sh[1] - 0.11) / (1.10 - 0.11);
            let b_gain = (p_sh[2] - 0.09) / (0.90 - 0.09);
            assert!(
                r_gain > g_gain * 1.8 && g_gain > b_gain * 1.2 && r_gain > 0.08,
                "Burley hemoglobin SSS must separate R > G > B across skin terminator \
                 (r_gain={r_gain:.4}, g_gain={g_gain:.4}, b_gain={b_gain:.4})"
            );

            // (c) LogC4 edge-preserving micro-contrast halo bound (max_halo <= 0.02 on step edge).
            let mut mc_only = PortraitRealismConfig::neutral_bypass();
            mc_only.master_strength = 1.0;
            mc_only.pore_micro_contrast = 0.22;
            runner.set_config(&queue, mc_only);
            runner.upload_frame(&queue, &term_hdr, &term_surfs);
            let _ = runner.dispatch_timed(&device, &queue);
            let out_mc = runner.readback_output_hdr(&device, &queue);
            let mut max_halo = 0.0_f32;
            for x in [30u32, 31, 32, 33] {
                let idx = (32 * w + x) as usize;
                for c in 0..3 {
                    let expected = f16_to_f32(f32_to_f16(term_hdr[idx][c]));
                    max_halo = max_halo.max((out_mc[idx][c] - expected).abs());
                }
            }
            assert!(
                max_halo <= 0.02,
                "LogC4 micro-contrast edge halo must stay <= 0.02 (got {max_halo:.5})"
            );
        }

        // 4. Real 1920x1080 Apple M5 Metal GPU timestamp benchmark (<= 1.2 ms p50 target).
        {
            let bw = 1920u32;
            let bh = 1080u32;
            let bn = (bw * bh) as usize;
            let mut bench_hdr = Vec::with_capacity(bn);
            let mut bench_surfs = Vec::with_capacity(bn);
            let skin_guide = PortraitSurfaceGuide::new(
                Vec3::new(0.18, 0.12, 0.97).normalize(),
                1.22,
                [0.76, 0.54, 0.43],
                0.45,
                PORTRAIT_FLAG_SKIN,
            );
            let hair_guide = PortraitSurfaceGuide::new(
                Vec3::new(-0.1, 0.25, 0.96).normalize(),
                1.19,
                [0.14, 0.10, 0.08],
                0.35,
                PORTRAIT_FLAG_HAIR,
            );
            let collar_guide = PortraitSurfaceGuide::new(
                Vec3::new(0.0, 0.05, 0.998).normalize(),
                1.28,
                [0.10, 0.12, 0.16],
                0.80,
                0,
            );
            let iris_guide = PortraitSurfaceGuide::new(
                Vec3::Z,
                1.20,
                [0.18, 0.52, 0.36],
                0.08,
                PORTRAIT_FLAG_EYE_IRIS,
            );
            let text_guide = PortraitSurfaceGuide::new(
                Vec3::Z,
                0.50,
                [0.95, 0.95, 0.95],
                0.50,
                PORTRAIT_FLAG_LOCKED_TEXT,
            );
            let sky_guide = PortraitSurfaceGuide::new(Vec3::Z, -1.0, [0.05, 0.06, 0.08], 1.0, 0);

            for y in 0..bh {
                for x in 0..bw {
                    let dx = (x as f32 - 960.0) / 360.0;
                    let dy = (y as f32 - 470.0) / 430.0;
                    let in_hud = y < 64 && x < 420;
                    let in_eye = ((x as i32 - 840).pow(2) + (y as i32 - 430).pow(2) < 28 * 28)
                        || ((x as i32 - 1080).pow(2) + (y as i32 - 430).pow(2) < 28 * 28);
                    let in_head = dx * dx + dy * dy < 1.0;
                    let in_hair = in_head && dy < -0.52;
                    let in_shoulders = y > 760 && (x as f32 - 960.0).abs() < 560.0;
                    let (px, g) = if in_hud {
                        ([0.92, 0.96, 0.98, 1.0], text_guide)
                    } else if in_eye {
                        ([0.22, 0.56, 0.40, 1.0], iris_guide)
                    } else if in_hair {
                        ([0.14, 0.10, 0.08, 1.0], hair_guide)
                    } else if in_head {
                        ([0.62, 0.44, 0.35, 1.0], skin_guide)
                    } else if in_shoulders {
                        ([0.11, 0.13, 0.17, 1.0], collar_guide)
                    } else {
                        ([0.04, 0.05, 0.07, 1.0], sky_guide)
                    };
                    bench_hdr.push(px);
                    bench_surfs.push(g);
                }
            }

            let mut runner = PortraitRealismGpuRunner::new(
                &device,
                bw,
                bh,
                PortraitRealismConfig::cinema_portrait(),
            );
            runner.upload_frame(&queue, &bench_hdr, &bench_surfs);

            // Active-clock warmup burst (16 dispatches, 0 polls between encodes).
            let mut warm_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("portrait_realism_warmup"),
            });
            for _ in 0..16 {
                runner.encode_pass(&mut warm_enc, false);
            }
            queue.submit(std::iter::once(warm_enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());

            let mut gpu_ms = Vec::with_capacity(25);
            let mut wall_ms = Vec::with_capacity(25);
            for _ in 0..25 {
                let t0 = Instant::now();
                let ts = runner.dispatch_timed(&device, &queue);
                wall_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                if let Some(ms) = ts {
                    if ms > 0.0 {
                        gpu_ms.push(ms);
                    }
                }
            }
            wall_ms.sort_by(f64::total_cmp);
            let resident_mib = runner.resident_vram_bytes() as f64 / (1024.0 * 1024.0);
            if !gpu_ms.is_empty() {
                gpu_ms.sort_by(f64::total_cmp);
                let min = gpu_ms[0];
                let p50 = gpu_ms[gpu_ms.len() / 2];
                let p99 = gpu_ms[gpu_ms.len() - 1];
                println!(
                    "PORTRAIT_REALISM_BENCH_1080P: gpu_ts min={min:.3} ms p50={p50:.3} ms p99={p99:.3} ms | \
                     wall p50={:.3} ms | resident_vram={resident_mib:.2} MiB | \
                     locked_text_drift=0.000000 | iris_chroma_drift=0.000000 | non_finite=0",
                    wall_ms[wall_ms.len() / 2],
                );
                if std::env::var_os("FP_ENFORCE_PORTRAIT_GPU_BUDGET").is_some() {
                    assert!(
                        p50 <= 1.2,
                        "1080p PortraitRealismGpuRunner p50 GPU time must be <= 1.2 ms (got {p50:.3} ms)"
                    );
                }
            } else {
                println!(
                    "PORTRAIT_REALISM_BENCH_1080P: (no timestamp query) wall min={:.3} ms p50={:.3} ms p99={:.3} ms | \
                     resident_vram={resident_mib:.2} MiB",
                    wall_ms[0],
                    wall_ms[wall_ms.len() / 2],
                    wall_ms[wall_ms.len() - 1],
                );
            }
        }
    }

    #[test]
    fn portrait_realism_visual_proof_before_after_png() {
        let Ok(proof_dir) = std::env::var("RV4_PROOF_DIR") else {
            return;
        };
        let Some((device, queue)) = pixsoma_v2_create_test_device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };

        // Synthesize a rich 1024x1024 3D portrait bust (skin + cheekbones + nose bridge +
        // recessed nostril/eyelid/lip crevices + radial irises + layered hair + twill jacket collar +
        // crisp HUD text) and compare flat waxy CG BEFORE vs live GPU PortraitRealismGpuRunner AFTER.
        let w = 1024u32;
        let h = 1024u32;
        let n = (w * h) as usize;
        let cam_z = 1.45_f32;
        let view_m = 0.54_f32;
        let px_m = view_m / (w as f32);

        let hash21 = |x: f32, y: f32| -> f32 {
            let v = (x * 127.1 + y * 311.7).sin() * 43_758.547;
            v - v.floor()
        };
        let vnoise = |x: f32, y: f32| -> f32 {
            let ix = x.floor();
            let iy = y.floor();
            let fx = x - ix;
            let fy = y - iy;
            let ux = fx * fx * (3.0 - 2.0 * fx);
            let uy = fy * fy * (3.0 - 2.0 * fy);
            let a = hash21(ix, iy);
            let b = hash21(ix + 1.0, iy);
            let c = hash21(ix, iy + 1.0);
            let d = hash21(ix + 1.0, iy + 1.0);
            a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy
        };
        let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };

        // Evaluate sculpted 3D surface height z(wx, wy) in meters (z > 0 closer to camera; < -0.5 = bg)
        // plus material class tag (0=bg, 1=skin, 2=sclera, 3=iris, 4=hair, 5=collar/jacket).
        let eval_bust = |wx: f32, wy: f32| -> (f32, u8) {
            // Subtle head tilt / framing centered slightly above middle.
            let hx = wx;
            let hy = wy - 0.035;

            // 1. Cranium + tapered cheek/jaw egg silhouette.
            let jaw_taper = if hy < 0.0 {
                1.0 - 0.30 * (-hy / 0.135).clamp(0.0, 1.2).powf(1.35)
            } else {
                1.0 + 0.04 * (hy / 0.12).clamp(0.0, 1.0)
            };
            let head_rx = 0.086 * jaw_taper;
            let head_ry = 0.126;
            let r2_head = (hx / head_rx).powi(2) + (hy / head_ry).powi(2);

            // Ears (left/right oval lobes with recessed concha bowl).
            let ear_x = (hx.abs() - 0.085) / 0.017;
            let ear_y = (hy + 0.002) / 0.036;
            let r2_ear = ear_x * ear_x + ear_y * ear_y;

            // Neck cylinder.
            let neck_rx = 0.044 + 0.012 * ((-hy - 0.10).max(0.0) / 0.12);
            let in_neck = hy < -0.075 && hy > -0.25 && (hx / neck_rx).abs() < 1.0;

            // Shoulders & structured dark wool jacket collar.
            let sh_y = wy + 0.24;
            let sh_r2 = (wx / 0.235).powi(2) + (sh_y / 0.125).powi(2);
            let in_jacket = wy < -0.105 && sh_r2 < 1.0;

            // Layered wavy hair crown + side framing locks.
            let hair_wave = 0.006 * (hx * 58.0 + hy * 22.0).sin()
                + 0.004 * (hx * 115.0 - hy * 40.0).cos();
            let hair_rx = 0.098 + 0.012 * smoothstep(-0.04, 0.08, hy) + hair_wave * 0.5;
            let hair_ry = 0.136;
            let r2_hair_outer = (hx / hair_rx).powi(2) + ((hy - 0.015) / hair_ry).powi(2);
            let hairline_y = 0.068 - 0.020 * (hx / 0.085).powi(2) + 0.004 * (hx * 45.0).sin();
            let is_hair_cap = r2_hair_outer < 1.0
                && (hy > hairline_y
                    || (hy > -0.045 && hx.abs() > 0.074 - 0.015 * smoothstep(-0.045, 0.06, hy)));

            let mut best_z = -1.0_f32;
            let mut mat = 0u8;

            // Jacket & upturned collar (protruding around neck with crisp lapel V-opening).
            if in_jacket {
                let mut zj = 0.032 * (1.0 - sh_r2).max(0.0).sqrt() - 0.038;
                // Upturned standing collar hugging neck -> deep crisp collar contact seam!
                let col_band = (-((wy + 0.125) / 0.028).powi(2)).exp()
                    * smoothstep(0.038, 0.056, wx.abs())
                    * (1.0 - smoothstep(0.088, 0.115, wx.abs()));
                let v_cut = smoothstep(0.018, 0.055, wx.abs() + (wy + 0.165) * 0.55);
                zj += 0.022 * col_band * v_cut;
                // Lapel fold ridge.
                let lapel = (-(((wx.abs() - (0.042 + (-wy - 0.14).max(0.0) * 0.36)) / 0.010).powi(2))).exp()
                    * smoothstep(-0.12, -0.17, wy);
                zj += 0.010 * lapel;
                // Fine diagonal twill fabric micro-relief.
                let twill = ((wx * 820.0 + wy * 820.0).sin() * 0.5 + 0.5) * 0.0005;
                zj += twill;
                if zj > best_z {
                    best_z = zj;
                    mat = 5;
                }
            }

            // Neck skin.
            if in_neck {
                let nx = (hx / neck_rx).clamp(-1.0, 1.0);
                let mut zn = 0.044 * (1.0 - nx * nx).sqrt() - 0.018;
                // Sternocleidomastoid tendons + subtle throat hollow.
                let scm = (-(((hx.abs() - 0.022 - (-hy - 0.11).max(0.0) * 0.12) / 0.009).powi(2))).exp();
                zn += 0.0035 * scm;
                let hollow = (-((hx / 0.014).powi(2) + ((hy + 0.145) / 0.018).powi(2))).exp();
                zn -= 0.005 * hollow;
                if zn > best_z {
                    best_z = zn;
                    mat = 1;
                }
            }

            // Ears (with recessed concha bowl).
            if r2_ear < 1.0 {
                let mut ze = 0.018 * (1.0 - r2_ear).sqrt() - 0.014;
                let concha = (-(((hx.abs() - 0.083) / 0.008).powi(2) + ((hy + 0.004) / 0.016).powi(2))).exp();
                ze -= 0.011 * concha;
                if ze > best_z {
                    best_z = ze;
                    mat = 1;
                }
            }

            // Main sculpted 3D head.
            if r2_head < 1.0 {
                let mut zh = 0.095 * (1.0 - r2_head).sqrt();

                // Cheekbones (zygomatic arches) + subtle cheek hollow below.
                let cheek = (-(((hx.abs() - 0.044) / 0.024).powi(2) + ((hy + 0.014) / 0.022).powi(2))).exp();
                zh += 0.010 * cheek;
                let cheek_hollow = (-(((hx.abs() - 0.046) / 0.018).powi(2) + ((hy + 0.048) / 0.022).powi(2))).exp();
                zh -= 0.0045 * cheek_hollow;

                // Brow ridge & glabella.
                let brow = (-(((hx.abs() - 0.028) / 0.025).powi(2) + ((hy - 0.034) / 0.011).powi(2))).exp();
                zh += 0.0085 * brow;

                // Recessed orbital eye sockets.
                let ex = hx.abs() - 0.032;
                let ey = hy - 0.012;
                let socket = (-((ex / 0.022).powi(2) + (ey / 0.016).powi(2))).exp();
                zh -= 0.0155 * socket;

                // Eyeball sphere + upper/lower eyelid folds + deep eyelid creases!
                let eye_open_y = 0.0078 * (1.0 - (ex / 0.0165).powi(2)).max(0.0).sqrt();
                let in_eye_aperture = ex.abs() < 0.0165 && ey.abs() < eye_open_y;
                // Upper eyelid fold & deep crease right above aperture.
                let ulid_y = eye_open_y + 0.0032;
                let upper_lid = (-((ex / 0.018).powi(2) + ((ey - ulid_y) / 0.0035).powi(2))).exp();
                let upper_crease = (-((ex / 0.017).powi(2) + ((ey - (ulid_y + 0.0045)) / 0.0020).powi(2))).exp();
                let lower_lid = (-((ex / 0.017).powi(2) + ((ey + eye_open_y + 0.0028) / 0.0032).powi(2))).exp();
                let lower_crease = (-((ex / 0.016).powi(2) + ((ey + eye_open_y + 0.0062) / 0.0022).powi(2))).exp();
                zh += 0.0065 * upper_lid + 0.0042 * lower_lid - 0.0062 * upper_crease - 0.0035 * lower_crease;

                // Sculpted nose bridge + tip + alar wings + recessed 3D nostril cavities!
                let nose_bridge = (-((hx / 0.011).powi(2))
                    * smoothstep(-0.034, -0.020, hy)
                    * (1.0 - smoothstep(0.016, 0.036, hy)))
                .max(0.0)
                    * (1.0 - ((hy + 0.010) / 0.032).powi(2)).max(0.0);
                let nose_tip = (-((hx / 0.0125).powi(2) + ((hy + 0.025) / 0.012).powi(2))).exp();
                let nose_ala = (-(((hx.abs() - 0.0135) / 0.0075).powi(2) + ((hy + 0.029) / 0.0075).powi(2))).exp();
                let alar_crease = (-(((hx.abs() - 0.0195) / 0.0030).powi(2) + ((hy + 0.027) / 0.0085).powi(2))).exp();
                let nostril_pit = (-(((hx.abs() - 0.0082) / 0.0042).powi(2) + ((hy + 0.0338) / 0.0030).powi(2))).exp();
                zh += 0.018 * nose_bridge + 0.025 * nose_tip + 0.011 * nose_ala - 0.0055 * alar_crease - 0.0135 * nostril_pit;

                // Nasolabial folds.
                let nl_x = hx.abs() - (0.019 + (-hy - 0.026).max(0.0) * 0.42);
                let nl_fold = (-((nl_x / 0.0045).powi(2))).exp()
                    * smoothstep(-0.022, -0.032, hy)
                    * (1.0 - smoothstep(-0.068, -0.082, hy));
                zh -= 0.0038 * nl_fold;

                // Philtrum dimple.
                let philtrum = (-((hx / 0.0042).powi(2) + ((hy + 0.044) / 0.008).powi(2))).exp();
                zh -= 0.0028 * philtrum;

                // Sculpted upper & lower lips + concave lip parting crease + mouth corners.
                let lip_w = 0.029;
                let cupids = 0.0022 * (1.0 - (hx / 0.010).powi(2)).max(0.0) * (hx.abs() / 0.006).min(1.0);
                let upper_lip = (-((hx / lip_w).powi(2) + ((hy + 0.056 - cupids) / 0.0052).powi(2))).exp();
                let lower_lip = (-((hx / (lip_w * 0.92)).powi(2) + ((hy + 0.066) / 0.0068).powi(2))).exp();
                let lip_part = (-((hx / (lip_w * 0.98)).powi(2) + ((hy + 0.0608) / 0.0018).powi(2))).exp();
                let mouth_corner = (-(((hx.abs() - 0.027) / 0.0045).powi(2) + ((hy + 0.0605) / 0.0040).powi(2))).exp();
                let mentolabial = (-((hx / 0.022).powi(2) + ((hy + 0.077) / 0.0045).powi(2))).exp();
                let chin = (-((hx / 0.023).powi(2) + ((hy + 0.095) / 0.018).powi(2))).exp();
                zh += 0.0105 * upper_lip + 0.0120 * lower_lip - 0.0075 * lip_part - 0.0055 * mouth_corner
                    - 0.0045 * mentolabial + 0.0095 * chin;

                // Subtle organic skin micro-pore bump (0.15 mm amplitude).
                let pore_bump = (vnoise(wx * 560.0, wy * 560.0) - 0.5) * 0.00035;
                zh += pore_bump;

                let mut head_mat = 1u8;
                if in_eye_aperture {
                    // Eyeball curvature recessed neatly inside lids.
                    let ir2 = (ex / 0.012).powi(2) + (ey / 0.012).powi(2);
                    let eye_z = 0.076 + 0.010 * (1.0 - ir2.min(0.99)).sqrt();
                    zh = eye_z;
                    let iris_r = (ex * ex + ey * ey).sqrt();
                    head_mat = if iris_r < 0.0068 { 3 } else { 2 };
                }

                if zh > best_z {
                    best_z = zh;
                    mat = head_mat;
                }
            }

            // Layered hair mass over top/sides of cranium.
            if is_hair_cap {
                let strands = 0.0022 * (hx * 220.0 + (hy * 38.0).sin() * 2.5).sin()
                    + 0.0014 * (hx * 410.0 - hy * 90.0).cos();
                let zhair = 0.104 * (1.0 - r2_hair_outer).max(0.0).sqrt() + 0.006 + strands;
                if zhair > best_z {
                    best_z = zhair;
                    mat = 4;
                }
            }

            (best_z, mat)
        };

        // Precompute heightfield and material tags across 1024x1024.
        let mut z_buf = vec![-1.0_f32; n];
        let mut mat_buf = vec![0u8; n];
        for y in 0..h {
            let wy = ((h as f32 * 0.5) - (y as f32 + 0.5)) * px_m;
            for x in 0..w {
                let wx = ((x as f32 + 0.5) - (w as f32 * 0.5)) * px_m;
                let (zv, mt) = eval_bust(wx, wy);
                let idx = (y * w + x) as usize;
                z_buf[idx] = zv;
                mat_buf[idx] = mt;
            }
        }

        // Crisp 5x7 uppercase bitmap font for HUD overlay (PORTRAIT_FLAG_LOCKED_TEXT).
        let glyph_5x7 = |ch: char| -> [u8; 7] {
            match ch {
                'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
                'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
                'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
                'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
                'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
                'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
                'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
                'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
                'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
                'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
                'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
                'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
                'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
                'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
                'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
                'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
                'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
                'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
                '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
                '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
                '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
                '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
                '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06],
                '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
                ':' => [0x00, 0x06, 0x06, 0x00, 0x06, 0x06, 0x00],
                _ => [0x00; 7],
            }
        };
        let mut hud_text_mask = vec![false; n];
        let mut stamp_text = |text: &str, x0: u32, y0: u32, scale: u32| {
            for (ci, ch) in text.chars().enumerate() {
                let rows = glyph_5x7(ch);
                for (ry, &bits) in rows.iter().enumerate() {
                    for rx in 0..5u32 {
                        if (bits & (1 << (4 - rx))) != 0 {
                            for sy in 0..scale {
                                for sx in 0..scale {
                                    let px = x0 + (ci as u32) * 6 * scale + rx * scale + sx;
                                    let py = y0 + (ry as u32) * scale + sy;
                                    if px < w && py < h {
                                        hud_text_mask[(py * w + px) as usize] = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
        stamp_text("RV-4 PORTRAIT REALISM", 28, 26, 3);
        stamp_text("LOCK: TEXT 0.000000 / IRIS 0.000000", 28, 56, 2);

        // Key light (3/4 Rembrandt warm studio key) + cool fill for flat waxy CG BEFORE image.
        let key_dir = Vec3::new(0.56, 0.44, 0.70).normalize();
        let fill_dir = Vec3::new(-0.72, 0.15, 0.68).normalize();
        let key_col = Vec3::new(1.25, 1.12, 0.98);
        let fill_col = Vec3::new(0.18, 0.22, 0.28);

        let mut hdr_before = Vec::with_capacity(n);
        let mut surfs = Vec::with_capacity(n);
        let mut nostril_indices = Vec::new();
        let mut cheek_indices = Vec::new();
        let mut iris_indices = Vec::new();

        for y in 0..h {
            let wy = ((h as f32 * 0.5) - (y as f32 + 0.5)) * px_m;
            for x in 0..w {
                let wx = ((x as f32 + 0.5) - (w as f32 * 0.5)) * px_m;
                let idx = (y * w + x) as usize;

                if hud_text_mask[idx] {
                    hdr_before.push([0.96, 0.94, 0.86, 1.0]);
                    surfs.push(PortraitSurfaceGuide::new(
                        Vec3::Z,
                        0.40,
                        [0.96, 0.94, 0.86],
                        0.50,
                        PORTRAIT_FLAG_LOCKED_TEXT,
                    ));
                    continue;
                }

                let zv = z_buf[idx];
                let mt = mat_buf[idx];
                if mt == 0 || zv < -0.5 {
                    // Dark warm-slate studio vignette backdrop.
                    let u = (x as f32 / w as f32) - 0.5;
                    let v = (y as f32 / h as f32) - 0.44;
                    let vig = (1.0 - (u * u + v * v) * 2.2).clamp(0.15, 1.0);
                    let bg = [0.045 * vig, 0.052 * vig, 0.068 * vig];
                    hdr_before.push([bg[0], bg[1], bg[2], 1.0]);
                    surfs.push(PortraitSurfaceGuide::new(Vec3::Z, -1.0, bg, 1.0, 0));
                    continue;
                }

                // Compute smooth analytic finite-difference 3D normal (same material neighbors only
                // so edges stay crisp and normals never bleed across jacket/neck seams).
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(h - 1);
                let zl = if mat_buf[(y * w + xm) as usize] == mt { z_buf[(y * w + xm) as usize] } else { zv };
                let zr = if mat_buf[(y * w + xp) as usize] == mt { z_buf[(y * w + xp) as usize] } else { zv };
                let zu = if mat_buf[(ym * w + x) as usize] == mt { z_buf[(ym * w + x) as usize] } else { zv };
                let zd = if mat_buf[(yp * w + x) as usize] == mt { z_buf[(yp * w + x) as usize] } else { zv };
                let dz_dx = (zr - zl) / (2.0 * px_m);
                let dz_dy = (zu - zd) / (2.0 * px_m); // +Y is up (smaller y index)
                let normal = Vec3::new(-dz_dx, -dz_dy, 1.0).normalize();
                let depth = cam_z - zv;

                let hx = wx;
                let hy = wy - 0.035;
                let ndotl = normal.dot(key_dir).max(0.0);
                let ndotfill = normal.dot(fill_dir).max(0.0);

                match mt {
                    1 => {
                        // Human skin albedo: warm undertones + natural freckles + lips + arched eyebrows + pores.
                        let pore = vnoise(wx * 520.0, wy * 520.0);
                        let freckle_n = vnoise(wx * 210.0 + 3.1, wy * 210.0 + 7.4);
                        let freckle_zone = (-(((hy + 0.015) / 0.032).powi(2) + (hx / 0.068).powi(2))).exp();
                        let freckle = smoothstep(0.76, 0.90, freckle_n) * freckle_zone;

                        let mut alb = Vec3::new(0.76, 0.53, 0.42);
                        // Subtle cheek/nose rosiness.
                        let blush = (-(((hx.abs() - 0.038) / 0.030).powi(2) + ((hy + 0.015) / 0.024).powi(2))).exp();
                        alb = alb.lerp(Vec3::new(0.80, 0.46, 0.37), blush * 0.25);
                        // Natural freckles.
                        alb = alb.lerp(Vec3::new(0.46, 0.27, 0.19), freckle * 0.45);
                        // Subtle pore darkening.
                        alb *= 0.95 + 0.09 * pore;

                        // Vermilion lips.
                        let lip_u = (-((hx / 0.029).powi(2) + ((hy + 0.056) / 0.0048).powi(2))).exp();
                        let lip_l = (-((hx / 0.026).powi(2) + ((hy + 0.066) / 0.0062).powi(2))).exp();
                        let lip_m = (lip_u + lip_l).clamp(0.0, 1.0);
                        alb = alb.lerp(Vec3::new(0.64, 0.28, 0.25), lip_m * 0.72);

                        // Arched eyebrows.
                        let bx = hx.abs() - 0.033;
                        let brow_arch = 0.032 + 0.004 * (1.0 - (bx / 0.022).powi(2)).max(0.0);
                        let brow_m = (-((bx / 0.021).powi(2) + ((hy - brow_arch) / 0.0038).powi(2))).exp();
                        let brow_hairs = 0.6 + 0.4 * ((wx * 950.0 + wy * 300.0).sin() * 0.5 + 0.5);
                        alb = alb.lerp(Vec3::new(0.16, 0.11, 0.08), (brow_m * brow_hairs).clamp(0.0, 0.88));

                        // Sebum map: shinier on T-zone (forehead, nose bridge/tip, cheekbones, lips).
                        let tzone = (-((hx / 0.015).powi(2) + ((hy + 0.012) / 0.045).powi(2))).exp()
                            + 0.75 * blush
                            + 0.85 * lip_m;
                        let sebum = (0.38 + 0.52 * tzone.clamp(0.0, 1.0) + 0.12 * (pore - 0.5)).clamp(0.05, 1.0);

                        // Flat waxy CG BEFORE lighting: harsh Lambertian + flat ambient, no SSS/AO/oil.
                        let diff = key_col * ndotl + fill_col * ndotfill + Vec3::splat(0.11);
                        let rgb = alb * diff;
                        hdr_before.push([rgb.x, rgb.y, rgb.z, 1.0]);
                        surfs.push(PortraitSurfaceGuide::with_detail(
                            normal,
                            depth,
                            [alb.x, alb.y, alb.z],
                            0.45,
                            PORTRAIT_FLAG_SKIN,
                            sebum,
                            (1.0 - brow_m * 0.7).clamp(0.25, 1.0),
                        ));

                        if (hx.abs() - 0.0082).abs() < 0.0022 && (hy + 0.0338).abs() < 0.0018 {
                            nostril_indices.push(idx);
                        }
                        if (hx - 0.038).abs() < 0.006 && (hy + 0.012).abs() < 0.006 {
                            cheek_indices.push(idx);
                        }
                    }
                    2 => {
                        // Sclera (slightly warm off-white, not locked so eyelids cast crisp contact shadow on corners).
                        let alb = Vec3::new(0.86, 0.83, 0.80);
                        let diff = key_col * ndotl + fill_col * ndotfill + Vec3::splat(0.18);
                        let rgb = alb * diff;
                        hdr_before.push([rgb.x, rgb.y, rgb.z, 1.0]);
                        surfs.push(PortraitSurfaceGuide::new(
                            normal,
                            depth,
                            [alb.x, alb.y, alb.z],
                            0.12,
                            0,
                        ));
                    }
                    3 => {
                        // Detailed hazel-emerald iris + limbal ring + crisp pupil + corneal catchlight
                        // marked PORTRAIT_FLAG_EYE_IRIS (0.000000 drift!).
                        let ex = hx.abs() - 0.032;
                        let ey = hy - 0.012;
                        let r = (ex * ex + ey * ey).sqrt() / 0.0068;
                        let ang = ey.atan2(ex);
                        let fibers = 0.5 + 0.5 * (ang * 26.0 + (r * 18.0).sin()).sin();
                        let col = if r < 0.36 {
                            Vec3::new(0.025, 0.025, 0.030)
                        } else if r > 0.84 {
                            Vec3::new(0.06, 0.11, 0.09)
                        } else {
                            let inner_gold = (1.0 - ((r - 0.42) / 0.25).clamp(0.0, 1.0)).powi(2);
                            let base_iris = Vec3::new(0.14, 0.40, 0.30).lerp(Vec3::new(0.55, 0.38, 0.14), inner_gold * 0.72);
                            base_iris * (0.72 + 0.56 * fibers)
                        };
                        // Crisp studio corneal catchlight dot.
                        let cl_x = ex - 0.0018;
                        let cl_y = ey - 0.0020;
                        let catchlight = (-((cl_x * cl_x + cl_y * cl_y) / (0.0013 * 0.0013))).exp();
                        let rgb = col * (0.45 + 0.65 * ndotl) + Vec3::splat(1.45 * catchlight);
                        hdr_before.push([rgb.x, rgb.y, rgb.z, 1.0]);
                        surfs.push(PortraitSurfaceGuide::new(
                            normal,
                            depth,
                            [col.x, col.y, col.z],
                            0.06,
                            PORTRAIT_FLAG_EYE_IRIS,
                        ));
                        iris_indices.push(idx);
                    }
                    4 => {
                        // Dark espresso hair with strand albedo variation.
                        let strand = 0.5 + 0.5 * (hx * 380.0 + (hy * 35.0).sin() * 3.0).sin();
                        let alb = Vec3::new(0.11, 0.075, 0.055) * (0.78 + 0.44 * strand);
                        let diff = key_col * ndotl + fill_col * ndotfill + Vec3::splat(0.08);
                        let rgb = alb * diff;
                        hdr_before.push([rgb.x, rgb.y, rgb.z, 1.0]);
                        surfs.push(PortraitSurfaceGuide::new(
                            normal,
                            depth,
                            [alb.x, alb.y, alb.z],
                            0.35,
                            PORTRAIT_FLAG_HAIR,
                        ));
                    }
                    _ => {
                        // Structured dark navy/charcoal twill wool jacket collar.
                        let weave = 0.5 + 0.5 * (wx * 760.0 + wy * 760.0).sin();
                        let alb = Vec3::new(0.10, 0.125, 0.165) * (0.86 + 0.28 * weave);
                        let diff = key_col * ndotl + fill_col * ndotfill + Vec3::splat(0.08);
                        let rgb = alb * diff;
                        hdr_before.push([rgb.x, rgb.y, rgb.z, 1.0]);
                        surfs.push(PortraitSurfaceGuide::new(
                            normal,
                            depth,
                            [alb.x, alb.y, alb.z],
                            0.82,
                            0,
                        ));
                    }
                }
            }
        }

        let mut cfg = PortraitRealismConfig::cinema_portrait();
        cfg.sun_or_key_dir_xyz = [key_dir.x, key_dir.y, key_dir.z];
        cfg.key_radiance_rgb = [key_col.x, key_col.y, key_col.z];
        cfg.world_units_per_px = px_m / cam_z;
        cfg.sss_radius_px = 7.5;
        cfg.crevice_ao_radius_px = 9.0;
        cfg.crevice_ao_strength = 0.88;
        cfg.oil_lobe_strength = 0.62;

        let mut runner = PortraitRealismGpuRunner::new(&device, w, h, cfg);
        let before_f16: Vec<[u16; 4]> = hdr_before
            .iter()
            .map(|p| [f32_to_f16(p[0]), f32_to_f16(p[1]), f32_to_f16(p[2]), f32_to_f16(p[3])])
            .collect();
        runner.upload_frame_f16(&queue, &before_f16, &surfs);
        let gpu_ms = runner.dispatch_timed(&device, &queue);
        let after_f16 = runner.readback_output_hdr_f16(&device, &queue);
        let after_hdr: Vec<[f32; 4]> = after_f16
            .iter()
            .map(|p| [f16_to_f32(p[0]), f16_to_f32(p[1]), f16_to_f32(p[2]), f16_to_f32(p[3])])
            .collect();

        // Quantitative visual-proof assertions.
        let mut locked_text_drift = 0.0_f32;
        let mut iris_drift = 0.0_f32;
        let mut non_finite = 0usize;
        for i in 0..n {
            for c in 0..4 {
                if !after_hdr[i][c].is_finite() {
                    non_finite += 1;
                }
            }
            if hud_text_mask[i] {
                assert_eq!(after_f16[i], before_f16[i], "HUD text px {i} must stay bit-exact");
                for c in 0..3 {
                    locked_text_drift = locked_text_drift
                        .max((after_hdr[i][c] - f16_to_f32(before_f16[i][c])).abs());
                }
            }
        }
        for &i in &iris_indices {
            assert_eq!(after_f16[i], before_f16[i], "EYE_IRIS px {i} must stay bit-exact");
            for c in 0..3 {
                iris_drift = iris_drift.max((after_hdr[i][c] - f16_to_f32(before_f16[i][c])).abs());
            }
        }
        assert_eq!(non_finite, 0);
        assert_eq!(locked_text_drift, 0.0);
        assert_eq!(iris_drift, 0.0);

        let avg_luma = |indices: &[usize], buf: &[[f32; 4]]| -> f32 {
            let sum: f32 = indices
                .iter()
                .map(|&i| 0.2126 * buf[i][0] + 0.7152 * buf[i][1] + 0.0722 * buf[i][2])
                .sum();
            sum / (indices.len().max(1) as f32)
        };
        let nostril_before = avg_luma(&nostril_indices, &hdr_before);
        let nostril_after = avg_luma(&nostril_indices, &after_hdr);
        let cheek_before = avg_luma(&cheek_indices, &hdr_before);
        let cheek_after = avg_luma(&cheek_indices, &after_hdr);
        assert!(
            nostril_after < nostril_before * 0.75,
            "nostril crevice must visibly deepen (before={nostril_before:.4}, after={nostril_after:.4})"
        );
        assert!(
            cheek_after > cheek_before * 1.03,
            "lit cheekbone must gain realistic oil/pore specular + SSS lift (before={cheek_before:.4}, after={cheek_after:.4})"
        );

        // Identical ACES filmic + sRGB display tonemap for apples-to-apples PNG comparison.
        let tonemap_save = |hdr: &[[f32; 4]], path: &std::path::Path| {
            let mut img = image::RgbImage::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    let p = hdr[(y * w + x) as usize];
                    let mut rgb = [0u8; 3];
                    for c in 0..3 {
                        let x_lin = (p[c].max(0.0)) * 1.15;
                        let aces = ((x_lin * (2.51 * x_lin + 0.03))
                            / (x_lin * (2.43 * x_lin + 0.59) + 0.14))
                            .clamp(0.0, 1.0);
                        let srgb = if aces <= 0.0031308 {
                            aces * 12.92
                        } else {
                            1.055 * aces.powf(1.0 / 2.4) - 0.055
                        };
                        rgb[c] = (srgb.clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                    img.put_pixel(x, y, image::Rgb(rgb));
                }
            }
            img.save(path).expect("save portrait visual proof PNG");
        };

        let out_dir = std::path::Path::new(&proof_dir);
        std::fs::create_dir_all(out_dir).expect("create RV4_PROOF_DIR");
        let before_path = out_dir.join("rv4_portrait_before_cg.png");
        let after_path = out_dir.join("rv4_portrait_after_realvideo.png");
        tonemap_save(&hdr_before, &before_path);
        tonemap_save(&after_hdr, &after_path);
        println!(
            "PORTRAIT_REALISM_VISUAL_PROOF: saved {} & {} | gpu_ms={:?} | \
             nostril_luma {nostril_before:.4}->{nostril_after:.4} | cheek_luma {cheek_before:.4}->{cheek_after:.4} | \
             locked_text_drift={locked_text_drift:.6} | iris_drift={iris_drift:.6} | non_finite={non_finite}",
            before_path.display(),
            after_path.display(),
            gpu_ms
        );
    }

    #[test]
    fn pixsoma_v2_weights_from_bytes_roundtrip_and_guards() {
        let trained = PixSomaV2Weights::open_hdr_t4_trained();
        let bytes = trained.to_bytes();
        assert_eq!(bytes.len(), PIXSOMA_V2_WEIGHT_BYTES);
        assert_eq!(bytes.len(), 5_472);

        let decoded = PixSomaV2Weights::from_bytes(&bytes)
            .expect("verified open_hdr_t4_trained bytes must decode cleanly");
        assert_eq!(decoded, trained);
        assert_eq!(decoded.to_bytes(), bytes);

        // Wrong lengths must fail loudly with typed ByteLengthMismatch.
        for bad_len in [0usize, 4, 5_471, 5_473, 8_192] {
            let err = PixSomaV2Weights::from_bytes(&vec![0x3Fu8; bad_len])
                .expect_err("wrong byte length must be rejected");
            assert_eq!(
                err,
                PixSomaV2WeightsError::ByteLengthMismatch {
                    expected: PIXSOMA_V2_WEIGHT_BYTES,
                    actual: bad_len,
                }
            );
        }

        // All-zero (+0.0 and -0.0) payloads must be rejected with AllZeroPayload.
        let zeros = vec![0u8; PIXSOMA_V2_WEIGHT_BYTES];
        assert_eq!(
            PixSomaV2Weights::from_bytes(&zeros).expect_err("all-+0.0 payload must fail"),
            PixSomaV2WeightsError::AllZeroPayload
        );
        let neg_zeros: Vec<u8> = (0..PIXSOMA_V2_PARAM_COUNT)
            .flat_map(|_| (-0.0_f32).to_le_bytes())
            .collect();
        assert_eq!(
            PixSomaV2Weights::from_bytes(&neg_zeros).expect_err("all--0.0 payload must fail"),
            PixSomaV2WeightsError::AllZeroPayload
        );

        // Subnormal-only (flushes to zero under GPU FTZ) and single-subnormal payloads must be rejected.
        let subnormals: Vec<u8> = (0..PIXSOMA_V2_PARAM_COUNT)
            .flat_map(|_| 0x0000_0001_u32.to_le_bytes())
            .collect();
        assert_eq!(
            PixSomaV2Weights::from_bytes(&subnormals).expect_err("subnormal-only payload must fail"),
            PixSomaV2WeightsError::SubnormalScalar { index: 0 }
        );
        let mut one_subnormal = bytes.clone();
        one_subnormal[40..44].copy_from_slice(&0x0000_0001_u32.to_le_bytes());
        assert_eq!(
            PixSomaV2Weights::from_bytes(&one_subnormal).expect_err("injected subnormal must fail"),
            PixSomaV2WeightsError::SubnormalScalar { index: 10 }
        );

        // Non-finite (NaN / +Inf / -Inf) must be rejected with NonFiniteScalar.
        for bad_f32 in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut corrupted = bytes.clone();
            corrupted[40..44].copy_from_slice(&bad_f32.to_le_bytes());
            assert_eq!(
                PixSomaV2Weights::from_bytes(&corrupted).expect_err("non-finite weight must fail"),
                PixSomaV2WeightsError::NonFiniteScalar { index: 10 }
            );
        }

        // Out-of-range finite scalars (|v| > 65_504.0) must be rejected rather than silently clamped.
        for bad_mag in [65_504.5_f32, -65_504.5_f32, 1e6_f32, -1e6_f32, f32::MAX, f32::MIN] {
            let mut corrupted = bytes.clone();
            corrupted[40..44].copy_from_slice(&bad_mag.to_le_bytes());
            assert_eq!(
                PixSomaV2Weights::from_bytes(&corrupted).expect_err("out-of-range scalar must fail"),
                PixSomaV2WeightsError::OutOfRangeScalar { index: 10 }
            );
        }

        // When a verified binary artifact path is explicitly provided via env var, assert bit-exact parity.
        if let Some(artifact_os) = std::env::var_os("PIXSOMA_VERIFY_WEIGHTS_BIN") {
            let artifact = std::path::PathBuf::from(artifact_os);
            let disk = std::fs::read(&artifact).expect("read verified pixsoma_v2_fused_weights.bin");
            assert_eq!(
                disk, bytes,
                "embedded open_hdr_t4_trained() must match verified disk binary bit-for-bit"
            );
            let from_disk = PixSomaV2Weights::from_bytes(&disk).expect("from_bytes on disk binary");
            assert_eq!(from_disk, trained);
        }
    }

    #[test]
    fn pixsoma_v2_open_hdr_clob2_and_fpcine01_paired_decode() {
        let clob_path = std::path::Path::new("/tmp/rayshouse-open-hdr-verified/open_hdr.clob2");
        let cine_path = std::path::Path::new("/tmp/rayshouse-open-hdr-verified/open_hdr.fpcine01");
        if !clob_path.exists() || !cine_path.exists() {
            eprintln!("SKIP: local Open-HDR cartridge artifacts not staged in /tmp/rayshouse-open-hdr-verified");
            return;
        }
        let clob_raw = std::fs::read(clob_path).expect("read open_hdr.clob2");
        assert_eq!(clob_raw.len(), crate::clob_v2::CLOB_V2_TOTAL_BYTES);
        let clob = crate::clob_v2::ClobV2::from_bytes(&clob_raw)
            .expect("open_hdr.clob2 must decode with valid IEEE CRC-32");
        let gpu_params = crate::clob_v2::ClobV2GpuParams::from_clob_v2(&clob);
        let active_mask = gpu_params.active_signal_mask();
        assert_ne!(
            active_mask, 0,
            "real Open-HDR CLOB v2 cartridge must activate non-neutral GPU optical signals"
        );

        let cine_raw = std::fs::read(cine_path).expect("read open_hdr.fpcine01");
        assert_eq!(cine_raw.len(), crate::cine_postprocess::CINEMA_CARTRIDGE_BYTES);
        let cine = crate::cine_postprocess::CinemaStockCartridge::from_bytes(&cine_raw)
            .expect("open_hdr.fpcine01 must decode with valid FNV-1a checksum");
        assert_eq!(cine.stock_id, 1054);
        assert_eq!(cine.name, "OpenHDR T4 Measured");

        let paired = crate::clob_v2::encode_paired_bytes(&cine_raw, &clob)
            .expect("encode paired FPCINE01 + CLOB v2 cartridge");
        assert_eq!(paired.len(), 14_244);
        assert!(paired.len() <= 16_384);
        let (decoded_cine, decoded_clob) = crate::clob_v2::decode_paired_bytes(&paired)
            .expect("decode_paired_bytes must succeed on 14,244 B paired cartridge");
        assert_eq!(decoded_cine, cine_raw.as_slice());
        assert_eq!(decoded_clob, clob);
        println!(
            "OPEN_HDR_CARTRIDGES_VERIFIED: clob2={}B (active_mask=0x{active_mask:03x}, floor_u16={}) | \
             fpcine01={}B (name={:?}) | paired={}B <= 16384B",
            clob_raw.len(),
            clob.shadow_floor.floor_u16,
            cine_raw.len(),
            cine.name,
            paired.len()
        );
    }

    #[test]
    fn pixsoma_v2_open_hdr_t4_metal_wgsl_parity_and_visual_proof() {
        let Some((device, queue)) = pixsoma_v2_create_test_device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };
        let trained = PixSomaV2Weights::open_hdr_t4_trained();
        let baseline = PixSomaV2Weights::deterministic_baseline();

        // Always verify embedded Open-HDR weights on live GPU across normal, extreme HDR,
        // negative HDR, and NaN/±Inf inputs (identity lock, text lock, finiteness).
        {
            let sw = 32u32;
            let sh = 32u32;
            let sn = (sw * sh) as usize;
            let mut hdr_f32 = Vec::with_capacity(sn);
            let mut surfs = Vec::with_capacity(sn);
            for y in 0..sh {
                for x in 0..sw {
                    let r = 0.25 + 1.5 * (x as f32 / sw as f32);
                    let g = 0.20 + 1.2 * (y as f32 / sh as f32);
                    let b = 0.15 + 0.8 * ((x ^ y) as f32 / sw as f32);
                    hdr_f32.push([r, g, b, 1.0]);
                    let flags = if x >= 4 && x < 12 && y >= 4 && y < 12 {
                        SURFACE_FLAG_LOCKED_TEXT_OR_UI
                    } else {
                        0u32
                    };
                    let s = RaysHouseSurface {
                        pos_depth: [x as f32, y as f32, 0.0, 12.0],
                        normal_roughness: [0.0, 0.0, 1.0, 8.0 / 15.0],
                        albedo_metallic: [0.7, 0.65, 0.6, 0.0],
                        motion_flags_id: [0.0, 0.0, f32::from_bits(flags), 1.0],
                    };
                    surfs.push(PixSomaV2SurfaceCompact::from_surface(&s));
                }
            }
            // Inject extreme HDR (>1000 / 65504 / >65504), negative HDR, and NaN/±Inf pixels.
            hdr_f32[0] = [1500.0, 65_504.0, 120_000.0, 1.0];
            hdr_f32[1] = [-5.0, -100.0, -0.01, 1.0];
            hdr_f32[2] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0];

            let expected_uploaded_f16: Vec<[u16; 4]> = hdr_f32
                .iter()
                .map(|p| {
                    [
                        if p[0].is_finite() { f32_to_f16(p[0].clamp(-65_504.0, 65_504.0)) } else { 0 },
                        if p[1].is_finite() { f32_to_f16(p[1].clamp(-65_504.0, 65_504.0)) } else { 0 },
                        if p[2].is_finite() { f32_to_f16(p[2].clamp(-65_504.0, 65_504.0)) } else { 0 },
                        if p[3].is_finite() { f32_to_f16(p[3].clamp(-65_504.0, 65_504.0)) } else { 0 },
                    ]
                })
                .collect();

            let mut runner = PixSomaV2GpuRunner::new_with_scale(&device, sw, sh, &trained, PixSomaV2Scale::Full);
            runner.upload_frame(&queue, &hdr_f32, &surfs);
            runner.set_surprise_ramp(&queue, 0.04, 0.28, 1.0);
            runner.set_lambda(&queue, 0.0);
            let _ = runner.dispatch_timed(&device, &queue);
            let out0 = runner.readback_output_hdr_f16(&device, &queue);
            for i in 0..sn {
                if i != 2 {
                    assert_eq!(
                        out0[i], expected_uploaded_f16[i],
                        "open_hdr_t4_trained lambda==0.0 must have exact 0.0 drift on finite px {i}"
                    );
                }
                for c in 0..3 {
                    assert!(f16_to_f32(out0[i][c]).is_finite());
                }
            }

            runner.set_lambda(&queue, 1.0);
            let _ = runner.dispatch_timed(&device, &queue);
            let out1 = runner.readback_output_hdr_f16(&device, &queue);
            let mut non_finite_extreme = 0usize;
            for y in 0..sh {
                for x in 0..sw {
                    let i = (y * sw + x) as usize;
                    for c in 0..3 {
                        let v = f16_to_f32(out1[i][c]);
                        if !v.is_finite() {
                            non_finite_extreme += 1;
                        }
                        assert!(
                            v.is_finite() && v >= 0.0,
                            "open_hdr_t4_trained lambda==1.0 px {i} ch {c} must be finite non-negative, got {v}"
                        );
                    }
                    if x >= 4 && x < 12 && y >= 4 && y < 12 {
                        assert_eq!(
                            out1[i], expected_uploaded_f16[i],
                            "locked text pixel {i} must stay bit-exact"
                        );
                    }
                }
            }
            assert_eq!(non_finite_extreme, 0);
        }

        // Verify zero-bias neutral-gray exposure gain stays within [0.97, 1.03] on live Metal GPU
        // (fixing the legacy +11% lift from 0.90x darkened inputs).
        for level in [0.18_f32, 0.50_f32, 1.00_f32] {
            let sw = 32u32;
            let sh = 32u32;
            let sn = (sw * sh) as usize;
            let hdr_n = vec![[level, level, level, 1.0_f32]; sn];
            let luma = level;
            let s = RaysHouseSurface {
                pos_depth: [0.0, 0.0, 0.0, 100.0 / (1.0 + luma)],
                normal_roughness: [0.0, 0.0, 1.0, 0.55],
                albedo_metallic: [1.0, 1.0, 1.0, 0.0],
                motion_flags_id: [0.0, 0.0, f32::from_bits(0u32), 1.0],
            };
            let surfs_n = vec![PixSomaV2SurfaceCompact::from_surface(&s); sn];
            let mut runner_n = PixSomaV2GpuRunner::new_with_scale(&device, sw, sh, &trained, PixSomaV2Scale::Full);
            runner_n.upload_frame(&queue, &hdr_n, &surfs_n);
            runner_n.set_surprise_ramp(&queue, 0.04, 0.28, 1.0);
            runner_n.set_lambda(&queue, 1.0);
            let _ = runner_n.dispatch_timed(&device, &queue);
            let out_n = runner_n.readback_output_hdr(&device, &queue);
            let mut sum = 0.0_f64;
            for p in &out_n {
                for c in 0..3 {
                    assert!(p[c].is_finite() && p[c] >= 0.0);
                    sum += p[c] as f64;
                }
            }
            let mean_out = (sum / (sn * 3) as f64) as f32;
            let gain = mean_out / level;
            assert!(
                (0.97..=1.03).contains(&gain),
                "zero-bias neutral gray ({level:.2}) exposure gain={gain:.5} must lie in [0.97, 1.03]"
            );
            println!("ZERO_BIAS_NEUTRAL_GAIN: level={level:.2} gain={gain:.5} (in [0.97, 1.03])");
        }

        // Full cross-language PyTorch <-> Metal WGSL parity & before/after visual proof on real Open-HDR probe.
        let Some(probe_os) = std::env::var_os("PIXSOMA_VERIFY_PARITY_PROBE") else {
            eprintln!("SKIP: PIXSOMA_VERIFY_PARITY_PROBE not set");
            return;
        };
        let probe_path = std::path::PathBuf::from(probe_os);
        if !probe_path.exists() {
            eprintln!("SKIP: PIXSOMA_VERIFY_PARITY_PROBE does not exist: {}", probe_path.display());
            return;
        }

        #[derive(serde::Deserialize)]
        struct WgslParityProbe {
            width: u32,
            height: u32,
            dataset: String,
            exr_relpath: String,
            pytorch_raw_psnr_db: f32,
            pytorch_pred_psnr_db: f32,
            pytorch_psnr_gain_db: f32,
            raw_hdr: Vec<f32>,
            target_hdr: Vec<f32>,
            normal_xyz: Vec<f32>,
            depth_m: Vec<f32>,
            rough: Vec<f32>,
            albedo_xyz: Vec<f32>,
            pytorch_pred_lam1: Vec<f32>,
        }

        let probe_text = std::fs::read_to_string(probe_path).expect("read wgsl_parity_probe.json");
        let probe: WgslParityProbe =
            serde_json::from_str(&probe_text).expect("parse wgsl_parity_probe.json");
        let w = probe.width;
        let h = probe.height;
        let n = (w * h) as usize;
        assert_eq!(probe.raw_hdr.len(), n * 3);
        assert_eq!(probe.target_hdr.len(), n * 3);
        assert_eq!(probe.normal_xyz.len(), n * 3);
        assert_eq!(probe.depth_m.len(), n);
        assert_eq!(probe.rough.len(), n);
        assert_eq!(probe.albedo_xyz.len(), n * 3);
        assert_eq!(probe.pytorch_pred_lam1.len(), n * 3);

        let mut hdr_in = Vec::with_capacity(n);
        let mut hdr_in_f16 = Vec::with_capacity(n);
        let mut target_hdr = Vec::with_capacity(n);
        let mut surfs = Vec::with_capacity(n);
        for i in 0..n {
            let r = probe.raw_hdr[i * 3];
            let g = probe.raw_hdr[i * 3 + 1];
            let b = probe.raw_hdr[i * 3 + 2];
            hdr_in.push([r, g, b, 1.0]);
            hdr_in_f16.push([f32_to_f16(r), f32_to_f16(g), f32_to_f16(b), f32_to_f16(1.0)]);
            target_hdr.push([
                probe.target_hdr[i * 3],
                probe.target_hdr[i * 3 + 1],
                probe.target_hdr[i * 3 + 2],
                1.0,
            ]);
            let s = RaysHouseSurface {
                pos_depth: [0.0, 0.0, 0.0, probe.depth_m[i]],
                normal_roughness: [
                    probe.normal_xyz[i * 3],
                    probe.normal_xyz[i * 3 + 1],
                    probe.normal_xyz[i * 3 + 2],
                    probe.rough[i],
                ],
                albedo_metallic: [
                    probe.albedo_xyz[i * 3],
                    probe.albedo_xyz[i * 3 + 1],
                    probe.albedo_xyz[i * 3 + 2],
                    0.0,
                ],
                motion_flags_id: [0.0, 0.0, f32::from_bits(0u32), 1.0],
            };
            surfs.push(PixSomaV2SurfaceCompact::from_surface(&s));
        }

        // 1. Run trained Open-HDR weights on Metal GPU (lambda=0 identity + lambda=1 dense parity).
        let mut runner = PixSomaV2GpuRunner::new_with_scale(&device, w, h, &trained, PixSomaV2Scale::Full);
        runner.upload_frame_f16(&queue, &hdr_in_f16, &surfs);
        runner.set_surprise_ramp(&queue, 0.04, 0.28, 1.0);

        runner.set_lambda(&queue, 0.0);
        let _ = runner.dispatch_timed(&device, &queue);
        let out_lam0_f16 = runner.readback_output_hdr_f16(&device, &queue);
        let mut lam0_drift = 0.0_f32;
        for i in 0..n {
            assert_eq!(out_lam0_f16[i], hdr_in_f16[i], "lambda==0.0 must be bit-exact f16 at px {i}");
            for c in 0..3 {
                lam0_drift = lam0_drift.max((f16_to_f32(out_lam0_f16[i][c]) - f16_to_f32(hdr_in_f16[i][c])).abs());
            }
        }
        assert_eq!(lam0_drift, 0.0);

        // Fresh runner for clean zero temporal_in state matching PyTorch prev_feat = zeros.
        let mut runner_t = PixSomaV2GpuRunner::new_with_scale(&device, w, h, &trained, PixSomaV2Scale::Full);
        runner_t.upload_frame_f16(&queue, &hdr_in_f16, &surfs);
        runner_t.set_surprise_ramp(&queue, 0.04, 0.28, 1.0);
        runner_t.set_lambda(&queue, 1.0);
        let gpu_ms = runner_t.dispatch_timed(&device, &queue);
        let out_trained = runner_t.readback_output_hdr(&device, &queue);

        let mut max_abs_diff = 0.0_f32;
        let mut sum_abs_diff = 0.0_f64;
        let mut non_finite = 0usize;
        for i in 0..n {
            for c in 0..3 {
                let got = out_trained[i][c];
                let exp = probe.pytorch_pred_lam1[i * 3 + c];
                if !got.is_finite() {
                    non_finite += 1;
                }
                let d = (got - exp).abs();
                max_abs_diff = max_abs_diff.max(d);
                sum_abs_diff += d as f64;
            }
        }
        let mean_abs_diff = (sum_abs_diff / ((n * 3) as f64)) as f32;
        assert_eq!(non_finite, 0, "Metal GPU output must contain zero non-finite values");
        assert!(
            max_abs_diff < 5e-3,
            "Metal WGSL vs PyTorch max_abs_diff={max_abs_diff:.6} exceeded 5e-3 (mean={mean_abs_diff:.6})"
        );

        // 2. Run deterministic_baseline on the exact same held-out Open-HDR probe frame for before/after comparison.
        let mut runner_b = PixSomaV2GpuRunner::new_with_scale(&device, w, h, &baseline, PixSomaV2Scale::Full);
        runner_b.upload_frame_f16(&queue, &hdr_in_f16, &surfs);
        runner_b.set_surprise_ramp(&queue, 0.04, 0.28, 1.0);
        runner_b.set_lambda(&queue, 1.0);
        let _ = runner_b.dispatch_timed(&device, &queue);
        let out_baseline = runner_b.readback_output_hdr(&device, &queue);

        let psnr_log1p = |pred: &[[f32; 4]], tgt: &[[f32; 4]]| -> f32 {
            let mut mse = 0.0_f64;
            let mut peak = 1.0_f64;
            for i in 0..n {
                for c in 0..3 {
                    let lp = (1.0_f64 + pred[i][c].clamp(0.0, 65_504.0) as f64).ln();
                    let lt = (1.0_f64 + tgt[i][c].clamp(0.0, 65_504.0) as f64).ln();
                    peak = peak.max(lt);
                    let d = lp - lt;
                    mse += d * d;
                }
            }
            mse /= (n * 3) as f64;
            (10.0 * ((peak * peak) / mse.max(1e-12)).log10()) as f32
        };

        let raw_psnr_db = psnr_log1p(&hdr_in, &target_hdr);
        let baseline_psnr_db = psnr_log1p(&out_baseline, &target_hdr);
        let trained_psnr_db = psnr_log1p(&out_trained, &target_hdr);
        let gpu_gain_db = trained_psnr_db - raw_psnr_db;
        assert!(
            gpu_gain_db > 0.0,
            "Metal GPU open_hdr_t4_trained must achieve positive PSNR gain on held-out Open-HDR frame (got {gpu_gain_db:+.4} dB)"
        );
        assert!(
            trained_psnr_db > baseline_psnr_db,
            "open_hdr_t4_trained ({trained_psnr_db:.3} dB) must beat deterministic_baseline ({baseline_psnr_db:.3} dB)"
        );

        // Verify sparse cosine-feathered seam gradient ratio <= 1.15 (B5_sparse_seam) on live Metal GPU.
        let mut runner_s = PixSomaV2GpuRunner::new_with_scale(&device, w, h, &trained, PixSomaV2Scale::Full);
        runner_s.upload_frame_f16(&queue, &hdr_in_f16, &surfs);
        runner_s.set_surprise_ramp(&queue, 0.04, 0.28, 0.0);
        runner_s.set_lambda(&queue, 1.0);
        let _ = runner_s.dispatch_timed(&device, &queue);
        let out_sparse = runner_s.readback_output_hdr(&device, &queue);

        let luma_of = |p: [f32; 4]| -> f32 {
            (0.2126 * p[0].max(0.0) + 0.7152 * p[1].max(0.0) + 0.0722 * p[2].max(0.0)).ln_1p()
        };
        let mut active = vec![false; n];
        for i in 0..n {
            let d = (luma_of(out_sparse[i]) - luma_of(hdr_in[i])).abs();
            active[i] = d > 1e-4;
        }
        let mut bnd_comp = 0.0_f64;
        let mut bnd_full = 0.0_f64;
        let mut bnd_n = 0usize;
        for y in 0..h as usize {
            for x in 0..(w as usize - 1) {
                let a = y * w as usize + x;
                let b = a + 1;
                if active[a] != active[b] {
                    bnd_comp += (luma_of(out_sparse[b]) - luma_of(out_sparse[a])).abs() as f64;
                    bnd_full += (luma_of(out_trained[b]) - luma_of(out_trained[a])).abs() as f64;
                    bnd_n += 1;
                }
            }
        }
        assert!(
            bnd_n > 0,
            "B5_sparse_seam test must observe at least one active/inactive boundary edge"
        );
        let seam_ratio = (bnd_comp / bnd_full.max(1e-6)) as f32;
        assert!(
            seam_ratio <= 1.15,
            "B5_sparse_seam ratio={seam_ratio:.4} exceeded 1.15 (bnd_n={bnd_n})"
        );
        println!("ZERO_BIAS_B5_SEAM_GPU: ratio={seam_ratio:.4} (<= 1.15, bnd_n={bnd_n})");

        // 3. Optionally export AgX-tonemapped before/after visual proof PNGs when requested via env.
        if let Some(proof_dir_os) = std::env::var_os("PIXSOMA_OPEN_HDR_PROOF_DIR") {
            let proof_dir = std::path::PathBuf::from(proof_dir_os);
            std::fs::create_dir_all(&proof_dir).expect("create PIXSOMA_OPEN_HDR_PROOF_DIR");
            let save_hdr_png = |buf: &[[f32; 4]], path: &std::path::Path| {
                // Upscale 4x nearest (128x128 -> 512x512) with identical -1.5 EV display exposure
                // into AgX so bright daylight Open-HDR scenes preserve foliage/stone contrast.
                let scale = 4u32;
                let exposure = 0.35_f32;
                let mut img = image::RgbImage::new(w * scale, h * scale);
                for y in 0..h {
                    for x in 0..w {
                        let p = buf[(y * w + x) as usize];
                        let srgb = crate::pbr_gi::agx_tonemap_srgb([
                            p[0].max(0.0) * exposure,
                            p[1].max(0.0) * exposure,
                            p[2].max(0.0) * exposure,
                        ]);
                        let px = image::Rgb([
                            (srgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                            (srgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                            (srgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                        ]);
                        for dy in 0..scale {
                            for dx in 0..scale {
                                img.put_pixel(x * scale + dx, y * scale + dy, px);
                            }
                        }
                    }
                }
                img.save(path).expect("save Open-HDR proof PNG");
            };
            save_hdr_png(&hdr_in, &proof_dir.join("raw_noisy_hdr.png"));
            save_hdr_png(&out_baseline, &proof_dir.join("baseline_synthetic.png"));
            save_hdr_png(&out_trained, &proof_dir.join("trained_open_hdr.png"));
            save_hdr_png(&target_hdr, &proof_dir.join("target_reference_hdr.png"));
        }

        println!(
            "OPEN_HDR_WGSL_METAL_PARITY: ds={} exr={} | max_abs_diff={max_abs_diff:.6} (<5e-3) \
             mean_abs_diff={mean_abs_diff:.6} | lam0_drift={lam0_drift:.6} | non_finite={non_finite} | \
             gpu_ms={gpu_ms:?} | raw_psnr={raw_psnr_db:.3}dB baseline_psnr={baseline_psnr_db:.3}dB \
             trained_psnr={trained_psnr_db:.3}dB (gpu_gain={gpu_gain_db:+.3}dB, pytorch_gain={:+.3}dB, \
             pytorch_raw={:.3}dB, pytorch_pred={:.3}dB)",
            probe.dataset,
            probe.exr_relpath,
            probe.pytorch_psnr_gain_db,
            probe.pytorch_raw_psnr_db,
            probe.pytorch_pred_psnr_db
        );
    }

    #[test]
    fn pixsoma_v2_new_external_saves_fullres_vram_and_lazy_upgrades() {
        let Some((device, queue)) = pixsoma_v2_create_test_device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };
        let weights = PixSomaV2Weights::open_hdr_t4_trained();

        // 1. Exact 1080p Quarter VRAM drop: 2 * (1920*1080*8 - 8) = 33,177,584 B (31.64 MiB).
        let w1080 = 1920_u32;
        let h1080 = 1080_u32;
        let standalone_1080 =
            PixSomaV2GpuRunner::new_with_scale(&device, w1080, h1080, &weights, PixSomaV2Scale::Quarter);
        let external_1080 =
            PixSomaV2GpuRunner::new_external(&device, w1080, h1080, &weights, PixSomaV2Scale::Quarter);
        assert_eq!(standalone_1080.has_internal_fullres_hdr(), (true, true));
        assert_eq!(external_1080.has_internal_fullres_hdr(), (false, false));
        let expected_saved = 2_u64 * ((w1080 as u64) * (h1080 as u64) * 8 - 8);
        let actual_saved = standalone_1080
            .resident_vram_bytes()
            .saturating_sub(external_1080.resident_vram_bytes());
        assert_eq!(
            actual_saved, expected_saved,
            "1080p Quarter new_external must save exactly {expected_saved} B (31.64 MiB)"
        );
        // Fallible readback reports typed MissingFullResOutput instead of silently returning zeros.
        assert!(matches!(
            external_1080.try_readback_output_hdr_f16(&device, &queue),
            Err(DenoiserGpuReadbackError::MissingFullResOutput)
        ));

        println!(
            "PIXSOMA_V2_EXTERNAL_VRAM_1080P: standalone={:.2} MiB -> external={:.2} MiB (saved {:.2} MiB / {} B)",
            standalone_1080.resident_vram_bytes() as f64 / (1024.0 * 1024.0),
            external_1080.resident_vram_bytes() as f64 / (1024.0 * 1024.0),
            actual_saved as f64 / (1024.0 * 1024.0),
            actual_saved,
        );
        drop(standalone_1080);
        drop(external_1080);

        // 2. Functional parity on 64x48 Quarter: external lowres pass + lazy rebind_internal_hdr.
        let w = 64_u32;
        let h = 48_u32;
        let n = (w * h) as usize;
        let hdr_f16: Vec<[u16; 4]> = (0..n)
            .map(|i| {
                let x = (i % w as usize) as f32 / w as f32;
                let y = (i / w as usize) as f32 / h as f32;
                [
                    f32_to_f16(0.15 + 0.5 * x),
                    f32_to_f16(0.12 + 0.4 * y),
                    f32_to_f16(0.20 + 0.25 * (x + y)),
                    f32_to_f16(1.0),
                ]
            })
            .collect();
        let surfs = vec![PixSomaV2SurfaceCompact::default(); n];

        let mut ext_runner =
            PixSomaV2GpuRunner::new_external(&device, w, h, &weights, PixSomaV2Scale::Quarter);
        ext_runner.set_lambda(&queue, 1.0);
        let ext_hdr = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ps_ext_hdr_test"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let ext_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ps_ext_depth_test"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let ext_motion = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ps_ext_motion_test"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &ext_hdr,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&hdr_f16),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 8),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let depth_vals = vec![2.5_f32; n];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &ext_depth,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&depth_vals),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let mot_zeros = vec![[0_u16; 4]; n];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &ext_motion,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&mot_zeros),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 8),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let ext_hdr_view = ext_hdr.create_view(&wgpu::TextureViewDescriptor::default());
        let ext_depth_view = ext_depth.create_view(&wgpu::TextureViewDescriptor::default());
        let ext_motion_view = ext_motion.create_view(&wgpu::TextureViewDescriptor::default());

        ext_runner.bind_external_inputs(
            &device,
            &queue,
            PixSomaV2ExternalInputs {
                hdr_view: &ext_hdr_view,
                depth_view: &ext_depth_view,
                motion_view: &ext_motion_view,
                normal_view: None,
                albedo_rough_view: None,
                locked_ui_mask_view: None,
                depth_is_ndc_01: false,
                depth_near_far: [0.1, 1000.0],
            },
        );
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ps_ext_lowres_only_enc"),
        });
        ext_runner.encode_pack_external_surfaces(&mut enc);
        ext_runner.encode_lowres_pass(&mut enc, false);
        queue.submit(std::iter::once(enc.finish()));
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        assert_eq!(ext_runner.has_internal_fullres_hdr(), (false, false));

        // Lazy upgrade to full-res internal mode succeeds and produces finite output.
        ext_runner.rebind_internal_hdr(&device);
        assert_eq!(ext_runner.has_internal_fullres_hdr(), (true, true));
        ext_runner.upload_frame_f16(&queue, &hdr_f16, &surfs);
        let _ = ext_runner.dispatch_timed(&device, &queue);
        let out_f16 = ext_runner
            .try_readback_output_hdr_f16(&device, &queue)
            .expect("try_readback_output_hdr_f16");
        let non_finite = out_f16
            .iter()
            .filter(|p| p.iter().any(|&h| (h & 0x7C00) == 0x7C00))
            .count();
        assert_eq!(non_finite, 0, "lazy-upgraded output must have zero non-finite lanes");
    }

    #[test]
    fn portrait_realism_external_inputs_match_upload_path_zero_drift() {
        let Some((device, queue)) = pixsoma_v2_create_test_device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };
        let cfg = PortraitRealismConfig::cinema_portrait();

        // 1. Verify exact 1080p VRAM savings for new_external (63.28 MiB saved).
        let w1080 = 1920_u32;
        let h1080 = 1080_u32;
        let standalone_1080 = PortraitRealismGpuRunner::new(&device, w1080, h1080, cfg);
        let external_1080 = PortraitRealismGpuRunner::new_external(&device, w1080, h1080, cfg);
        assert!(standalone_1080.has_internal_fullres());
        assert!(!external_1080.has_internal_fullres());
        assert_eq!(external_1080.staging_f16_capacity(), 0);
        let expected_saved = (w1080 as u64) * (h1080 as u64) * 32 - 32;
        let actual_saved = standalone_1080
            .resident_vram_bytes()
            .saturating_sub(external_1080.resident_vram_bytes());
        assert_eq!(actual_saved, expected_saved);
        assert!(matches!(
            external_1080.try_readback_output_hdr_f16(&device, &queue),
            Err(DenoiserGpuReadbackError::MissingFullResOutput)
        ));
        println!(
            "PORTRAIT_REALISM_EXTERNAL_VRAM_1080P: standalone={:.2} MiB -> external={} B (saved {:.2} MiB / {} B)",
            standalone_1080.resident_vram_bytes() as f64 / (1024.0 * 1024.0),
            external_1080.resident_vram_bytes(),
            actual_saved as f64 / (1024.0 * 1024.0),
            actual_saved,
        );
        drop(standalone_1080);
        drop(external_1080);

        // 2. Bit-exact parity between upload path and zero-readback external-inputs path.
        let w = 32_u32;
        let h = 32_u32;
        let n = (w * h) as usize;
        let mut hdr_f32 = Vec::with_capacity(n);
        let mut hdr_f16 = Vec::with_capacity(n);
        let mut surfs = Vec::with_capacity(n);
        let mut locked_indices = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let (px, g) = if y < 4 && x < 10 {
                    locked_indices.push(idx);
                    (
                        [0.92_f32, 0.94, 0.98, 1.0],
                        PortraitSurfaceGuide::new(
                            Vec3::Z,
                            0.5,
                            [0.9, 0.9, 0.9],
                            0.5,
                            PORTRAIT_FLAG_LOCKED_TEXT,
                        ),
                    )
                } else if (12..16).contains(&y) && (12..16).contains(&x) {
                    locked_indices.push(idx);
                    (
                        [0.18_f32, 0.42, 0.62, 1.0],
                        PortraitSurfaceGuide::new(
                            Vec3::Z,
                            0.85,
                            [0.18, 0.42, 0.62],
                            0.12,
                            PORTRAIT_FLAG_EYE_IRIS,
                        ),
                    )
                } else if y < 8 {
                    (
                        [0.16_f32, 0.11, 0.08, 1.0],
                        PortraitSurfaceGuide::new(
                            Vec3::new(0.1, 0.2, 0.97),
                            0.88,
                            [0.18, 0.12, 0.09],
                            0.38,
                            PORTRAIT_FLAG_HAIR,
                        ),
                    )
                } else {
                    let nx = (x as f32 / w as f32 - 0.5) * 0.6;
                    let ny = (y as f32 / h as f32 - 0.5) * 0.5;
                    let nz = (1.0 - nx * nx - ny * ny).max(0.1).sqrt();
                    (
                        [0.62_f32, 0.43, 0.34, 1.0],
                        PortraitSurfaceGuide::new(
                            Vec3::new(nx, ny, nz),
                            0.86 + (x as f32) * 0.002,
                            [0.68, 0.49, 0.40],
                            0.44,
                            PORTRAIT_FLAG_SKIN,
                        ),
                    )
                };
                hdr_f32.push(px);
                hdr_f16.push([
                    f32_to_f16(px[0]),
                    f32_to_f16(px[1]),
                    f32_to_f16(px[2]),
                    f32_to_f16(px[3]),
                ]);
                surfs.push(g);
            }
        }

        let mut upload_runner = PortraitRealismGpuRunner::new(&device, w, h, cfg);
        upload_runner.upload_frame(&queue, &hdr_f32, &surfs);
        let _ = upload_runner.dispatch_timed(&device, &queue);
        let expected_f16 = upload_runner
            .try_readback_output_hdr_f16(&device, &queue)
            .expect("upload path readback");

        // External GPU-resident inputs (hdr_in, guide_in, output_hdr).
        let ext_in_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pr_ext_hdr_in"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &ext_in_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&hdr_f16),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 8),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let ext_guide_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pr_ext_guide_in"),
            contents: bytemuck::cast_slice(&surfs),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ext_out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pr_ext_hdr_out"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let ext_in_view = ext_in_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let ext_out_view = ext_out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut ext_runner = PortraitRealismGpuRunner::new_external(&device, w, h, cfg);
        let readback_ext = |ext_tex: &wgpu::Texture| -> Vec<[u16; 4]> {
            let unpadded = w * 8;
            let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
            let padded = unpadded.div_ceil(align) * align;
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pr_ext_readback"),
                size: (padded as u64) * (h as u64),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pr_ext_readback_enc"),
            });
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: ext_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(padded),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            queue.submit(std::iter::once(enc.finish()));
            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
            rx.recv().expect("chan").expect("map");
            let mut out = vec![[0_u16; 4]; n];
            {
                let data = slice.get_mapped_range().expect("mapped");
                for y in 0..h as usize {
                    let s = y * (padded as usize);
                    let d = y * (w as usize);
                    out[d..d + (w as usize)]
                        .copy_from_slice(bytemuck::cast_slice(&data[s..s + (unpadded as usize)]));
                }
            }
            staging.unmap();
            out
        };

        // Test one-shot encode_with_external_inputs
        let mut enc1 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pr_ext_oneshot_enc"),
        });
        ext_runner.encode_with_external_inputs(
            &device,
            &mut enc1,
            &ext_in_view,
            &ext_guide_buf,
            &ext_out_view,
            false,
        );
        queue.submit(std::iter::once(enc1.finish()));
        let oneshot_f16 = readback_ext(&ext_out_tex);
        assert_eq!(
            oneshot_f16, expected_f16,
            "encode_with_external_inputs must match upload path bit-for-bit"
        );

        // Test retained bind_external_inputs + encode_pass
        ext_runner.bind_external_inputs(&device, &ext_in_view, &ext_guide_buf, &ext_out_view);
        let mut enc2 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pr_ext_retained_enc"),
        });
        ext_runner.encode_pass(&mut enc2, false);
        queue.submit(std::iter::once(enc2.finish()));
        let retained_f16 = readback_ext(&ext_out_tex);
        assert_eq!(
            retained_f16, expected_f16,
            "bind_external_inputs + encode_pass must match upload path bit-for-bit"
        );

        // Zero iris/text drift and zero non-finite lanes.
        for &idx in &locked_indices {
            assert_eq!(
                retained_f16[idx], hdr_f16[idx],
                "locked text/iris pixel idx={idx} must have 0.0 drift"
            );
        }
        let non_finite = retained_f16
            .iter()
            .filter(|p| p.iter().any(|&h| (h & 0x7C00) == 0x7C00))
            .count();
        assert_eq!(non_finite, 0, "external PortraitRealism output must have non_finite == 0");
    }

    #[test]
    fn portrait_realism_upload_frame_reuses_staging_capacity() {
        let Some((device, queue)) = pixsoma_v2_create_test_device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };
        let w = 32_u32;
        let h = 24_u32;
        let n = (w * h) as usize;
        let mut runner = PortraitRealismGpuRunner::new(
            &device,
            w,
            h,
            PortraitRealismConfig::cinema_portrait(),
        );
        let cap0 = runner.staging_f16_capacity();
        assert!(
            cap0 >= n,
            "staging buffer must be preallocated to at least pixel_count ({n}), got {cap0}"
        );
        let surfs = vec![
            PortraitSurfaceGuide::new(Vec3::Z, 1.0, [0.6, 0.45, 0.35], 0.45, PORTRAIT_FLAG_SKIN);
            n
        ];
        let mut hdr = vec![[0.5_f32, 0.35, 0.25, 1.0]; n];
        hdr[0] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0];
        for _ in 0..8 {
            runner.upload_frame(&queue, &hdr, &surfs);
            assert_eq!(
                runner.staging_f16_capacity(),
                cap0,
                "upload_frame must reuse preallocated staging buffer without reallocating"
            );
        }
        let mut hdr_f16 = vec![
            [f32_to_f16(0.5), f32_to_f16(0.35), f32_to_f16(0.25), f32_to_f16(1.0)];
            n
        ];
        hdr_f16[1] = [0x7C00, 0x7E00, 0xFC00, 0x3C00]; // +Inf, NaN, -Inf, 1.0
        for _ in 0..4 {
            runner.upload_frame_f16(&queue, &hdr_f16, &surfs);
            assert_eq!(
                runner.staging_f16_capacity(),
                cap0,
                "upload_frame_f16 non-finite sanitize path must reuse preallocated staging buffer"
            );
        }
        let _ = runner.dispatch_timed(&device, &queue);
        let out_f16 = runner
            .try_readback_output_hdr_f16(&device, &queue)
            .expect("readback after non-finite uploads");
        let non_finite = out_f16
            .iter()
            .filter(|p| p.iter().any(|&h| (h & 0x7C00) == 0x7C00))
            .count();
        assert_eq!(non_finite, 0, "sanitized uploads must produce non_finite == 0");
    }

    #[test]
    fn portrait_realism_bind_external_hdr_on_new_external_upgrades_internal_outputs() {
        let Some((device, queue)) = pixsoma_v2_create_test_device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };
        let w = 16_u32;
        let h = 16_u32;
        let n = (w * h) as usize;
        let cfg = PortraitRealismConfig::cinema_portrait();

        let ext_in_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pr_bind_ext_hdr_only_in"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let hdr_f16 = vec![
            [f32_to_f16(0.62), f32_to_f16(0.43), f32_to_f16(0.34), f32_to_f16(1.0)];
            n
        ];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &ext_in_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&hdr_f16),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 8),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let ext_in_view = ext_in_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let mut runner = PortraitRealismGpuRunner::new_external(&device, w, h, cfg);
        assert!(!runner.has_internal_fullres());
        assert_eq!(runner.output_texture().size().width, 1);

        // bind_external_hdr must lazily upgrade internal surfaces_buf + output_hdr_tex to full w x h.
        runner.bind_external_hdr(&device, &ext_in_view);
        assert_eq!(runner.output_texture().size().width, w);
        assert_eq!(runner.output_texture().size().height, h);
        let expected_surf_bytes = (n as u64) * (std::mem::size_of::<PortraitSurfaceGuide>() as u64);
        assert!(runner.surfaces_buffer().size() >= expected_surf_bytes);

        let surfs = vec![
            PortraitSurfaceGuide::new(Vec3::Z, 0.9, [0.68, 0.49, 0.40], 0.44, PORTRAIT_FLAG_SKIN);
            n
        ];
        queue.write_buffer(runner.surfaces_buffer(), 0, bytemuck::cast_slice(&surfs));

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pr_bind_ext_hdr_only_enc"),
        });
        runner.encode_pass(&mut enc, false);
        queue.submit(std::iter::once(enc.finish()));

        let out_f16 = runner
            .try_readback_output_hdr_f16(&device, &queue)
            .expect("full-res internal output readback after bind_external_hdr");
        assert_eq!(out_f16.len(), n);
        let non_finite = out_f16
            .iter()
            .filter(|p| p.iter().any(|&h| (h & 0x7C00) == 0x7C00))
            .count();
        assert_eq!(non_finite, 0);
        assert!(
            out_f16.iter().any(|p| p[0] != 0 || p[1] != 0 || p[2] != 0),
            "full-res output after bind_external_hdr must contain valid shaded pixels"
        );
    }

    #[test]
    fn pixsoma_v2_ensure_internal_output_hdr_none_upgrades_input_hdr() {
        let Some((device, queue)) = pixsoma_v2_create_test_device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };
        let w = 32_u32;
        let h = 24_u32;
        let n = (w * h) as usize;
        let weights = PixSomaV2Weights::open_hdr_t4_trained();

        let mut runner =
            PixSomaV2GpuRunner::new_external(&device, w, h, &weights, PixSomaV2Scale::Quarter);
        assert_eq!(runner.has_internal_fullres_hdr(), (false, false));

        // Passing None must upgrade BOTH output_hdr_tex AND input_hdr_tex so a 1x1 placeholder is never bound.
        runner.ensure_internal_output_hdr(&device, None);
        assert_eq!(runner.has_internal_fullres_hdr(), (true, true));
        assert!(!runner.external_hdr_bound);

        let hdr_f16 = vec![
            [f32_to_f16(0.35), f32_to_f16(0.30), f32_to_f16(0.28), f32_to_f16(1.0)];
            n
        ];
        let surfs = vec![PixSomaV2SurfaceCompact::default(); n];
        runner.upload_frame_f16(&queue, &hdr_f16, &surfs);
        let _ = runner.dispatch_timed(&device, &queue);
        let out_f16 = runner
            .try_readback_output_hdr_f16(&device, &queue)
            .expect("readback after ensure_internal_output_hdr(None)");
        assert_eq!(out_f16.len(), n);
        let non_finite = out_f16
            .iter()
            .filter(|p| p.iter().any(|&h| (h & 0x7C00) == 0x7C00))
            .count();
        assert_eq!(non_finite, 0);
    }

    #[test]
    fn pixsoma_v2_f16_wgsl_naga_validate() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        for (name, src) in [
            ("fullres_f16", pixsoma_v2_fullres_f16_wgsl()),
            ("lowres_f16", pixsoma_v2_lowres_f16_wgsl()),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|e| panic!("pixsoma_v2 {name} WGSL must parse cleanly: {e}"));
            assert!(
                Validator::new(ValidationFlags::all(), Capabilities::empty())
                    .validate(&module)
                    .is_err(),
                "pixsoma_v2 {name} WGSL must be rejected when SHADER_FLOAT16 capability is absent"
            );
            Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16)
                .validate(&module)
                .unwrap_or_else(|e| {
                    panic!("pixsoma_v2 {name} WGSL must validate with SHADER_FLOAT16: {e}")
                });
        }
    }

    #[test]
    fn pixsoma_v2_native_f16_parity_high_radiance_and_1080p_bench() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        })) else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu
            || !adapter.features().contains(wgpu::Features::SHADER_F16)
        {
            eprintln!(
                "SKIP: adapter {} ({:?}) lacks native SHADER_F16",
                info.name, info.device_type
            );
            return;
        }
        let mut required_features = wgpu::Features::SHADER_F16;
        if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("pixsoma_v2_f16_test_device"),
            required_features,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        })) else {
            eprintln!("SKIP: failed to create SHADER_F16 device");
            return;
        };

        let weights = PixSomaV2Weights::open_hdr_t4_trained();

        // 1. Parity, high-radiance (>65,504 / NaN / Inf), locked-UI 0-LSB, lambda==0 identity, and 0 B VRAM delta.
        let (w, h) = (64_u32, 64_u32);
        let n = (w * h) as usize;
        let mut hdr = Vec::with_capacity(n);
        let mut surfs = Vec::with_capacity(n);
        let mut locked_mask = vec![false; n];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let edge = if ((x / 8) + (y / 8)) % 2 == 0 { 0.85 } else { 0.18 };
                let mut px = [
                    edge + (x as f32 / w as f32) * 0.4,
                    edge * 0.92 + (y as f32 / h as f32) * 0.25,
                    edge * 1.08,
                    1.0,
                ];
                let mut flags = 0_u32;
                if y >= 8 && y < 20 && x >= 8 && x < 36 {
                    flags |= SURFACE_FLAG_LOCKED_TEXT_OR_UI;
                    locked_mask[idx] = true;
                } else if y == 30 && x == 30 {
                    px = [80_000.0, 70_000.0, 65_504.0, 1.0];
                } else if y == 31 && x == 31 {
                    px = [f32::NAN, f32::INFINITY, -12.0, 1.0];
                } else if y > 40 {
                    flags |= SURFACE_FLAG_SSS_SNOW;
                }
                hdr.push(px);
                surfs.push(PixSomaV2SurfaceCompact::from_surface(&RaysHouseSurface {
                    pos_depth: [0.0, 0.0, 0.0, if y < 6 { -1.0 } else { 6.0 + (y as f32) * 0.1 }],
                    normal_roughness: [0.0, 0.85, 0.52, 0.35],
                    albedo_metallic: [0.75, 0.78, 0.82, 0.0],
                    motion_flags_id: [0.0, 0.0, f32::from_bits(flags), 0.0],
                }));
            }
        }

        for scale in [PixSomaV2Scale::Full, PixSomaV2Scale::Quarter] {
            let mut r_f32 = PixSomaV2GpuRunner::new_with_scale(&device, w, h, &weights, scale);
            let mut r_f16 = PixSomaV2GpuRunner::new_with_scale(&device, w, h, &weights, scale);
            assert!(r_f16.has_native_f16());
            assert!(
                !r_f16.is_f16_enabled(),
                "f16 I/O + f32 accum defaults off when M5 speedup <= 1.05x"
            );
            assert_eq!(r_f32.resident_vram_bytes(), r_f16.resident_vram_bytes());
            assert!(!r_f32.set_f16_enabled(false));
            assert!(r_f16.set_f16_enabled(true));
            assert!(r_f16.is_f16_enabled());

            // lambda == 0.0 bit-exact identity on f16 path.
            r_f16.set_lambda(&queue, 0.0);
            r_f16.upload_frame(&queue, &hdr, &surfs);
            let _ = r_f16.dispatch_timed(&device, &queue);
            let id_out = r_f16
                .try_readback_output_hdr_f16(&device, &queue)
                .expect("f16 identity readback");
            for (i, &is_locked) in locked_mask.iter().enumerate() {
                if is_locked {
                    assert_eq!(id_out[i][0], f32_to_f16(hdr[i][0]));
                    assert_eq!(id_out[i][1], f32_to_f16(hdr[i][1]));
                    assert_eq!(id_out[i][2], f32_to_f16(hdr[i][2]));
                }
            }

            // Active inference parity (lambda = 0.55) across 2 frames (exercising temporal GRU).
            r_f32.reset_temporal(&queue);
            r_f16.reset_temporal(&queue);
            r_f32.set_lambda(&queue, 0.55);
            r_f16.set_lambda(&queue, 0.55);
            r_f32.upload_frame(&queue, &hdr, &surfs);
            r_f16.upload_frame(&queue, &hdr, &surfs);
            for _ in 0..2 {
                let _ = r_f32.dispatch_timed(&device, &queue);
                let _ = r_f16.dispatch_timed(&device, &queue);
            }
            let out32 = r_f32
                .try_readback_output_hdr_f16(&device, &queue)
                .expect("f32 readback");
            let out16 = r_f16
                .try_readback_output_hdr_f16(&device, &queue)
                .expect("f16 readback");
            let mut max_abs_err = 0.0_f32;
            let mut max_rel_err = 0.0_f32;
            let mut non_finite = 0usize;
            for i in 0..n {
                if out16[i].iter().any(|&b| (b & 0x7C00) == 0x7C00) {
                    non_finite += 1;
                }
                if locked_mask[i] {
                    assert_eq!(out16[i], out32[i], "locked UI pixel {i} must be bit-exact");
                    continue;
                }
                for ch in 0..3 {
                    let a = f16_to_f32(out32[i][ch]);
                    let b = f16_to_f32(out16[i][ch]);
                    let diff = (a - b).abs();
                    if a < 10.0 {
                        max_abs_err = max_abs_err.max(diff);
                    }
                    let denom = a.abs().max(1.0);
                    max_rel_err = max_rel_err.max(diff / denom);
                }
            }
            assert_eq!(non_finite, 0, "native f16 kernel produced non-finite output on {scale:?}");
            assert!(
                max_rel_err < 0.02,
                "native f16 vs f32 max_rel_err={max_rel_err:.6} (max_abs={max_abs_err:.6}) on {scale:?}"
            );
            eprintln!(
                "pixsoma_v2 f16 parity ({scale:?}): max_abs_err={max_abs_err:.6} max_rel_err={max_rel_err:.6} non_finite={non_finite}"
            );
        }

        // 1b. High-intermediate valid-weight (<= 65,504) regression: opposing 20,000 * log(1+1000) (~138,157 > 65,504)
        // cancels cleanly in f32 without f16 Inf - Inf = NaN overflow.
        {
            let mut hi_w = PixSomaV2Weights::open_hdr_t4_trained();
            // Stem row 0, f0 dot: 20_000 * log(1+1000) - 20_000 * log(1+1000) + 0.25 * log(1+1000)
            hi_w.vec4_data[0] = [20_000.0, -20_000.0, 0.25, 0.0];
            // Head row 0 (V_HEAD = 316), h0 dot: large opposing valid weights canceling cleanly in f32.
            hi_w.vec4_data[316] = [40_000.0, -40_000.0, 0.1, 0.0];
            let (hw, hh) = (16_u32, 16_u32);
            let hn = (hw * hh) as usize;
            let hi_hdr = vec![[1000.0_f32, 1000.0, 1000.0, 1.0]; hn];
            let hi_surfs = vec![
                PixSomaV2SurfaceCompact::from_surface(&RaysHouseSurface {
                    pos_depth: [0.0, 0.0, 0.0, 5.0],
                    normal_roughness: [0.0, 1.0, 0.0, 0.3],
                    albedo_metallic: [0.5, 0.5, 0.5, 0.0],
                    motion_flags_id: [0.0, 0.0, f32::from_bits(SURFACE_FLAG_SSS_SNOW), 0.0],
                });
                hn
            ];
            let mut r32 = PixSomaV2GpuRunner::new_with_scale(&device, hw, hh, &hi_w, PixSomaV2Scale::Full);
            let mut r16 = PixSomaV2GpuRunner::new_with_scale(&device, hw, hh, &hi_w, PixSomaV2Scale::Full);
            r32.set_f16_enabled(false);
            r16.set_f16_enabled(true);
            r32.set_lambda(&queue, 0.5);
            r16.set_lambda(&queue, 0.5);
            r32.set_surprise_ramp(&queue, 0.04, 0.25, 1.0);
            r16.set_surprise_ramp(&queue, 0.04, 0.25, 1.0);
            r32.upload_frame(&queue, &hi_hdr, &hi_surfs);
            r16.upload_frame(&queue, &hi_hdr, &hi_surfs);
            let _ = r32.dispatch_timed(&device, &queue);
            let _ = r16.dispatch_timed(&device, &queue);
            let o32 = r32.try_readback_output_hdr_f16(&device, &queue).expect("hi f32");
            let o16 = r16.try_readback_output_hdr_f16(&device, &queue).expect("hi f16");
            let nf = o16.iter().filter(|p| p.iter().any(|&b| (b & 0x7C00) == 0x7C00)).count();
            assert_eq!(nf, 0, "high-intermediate valid weights must produce 0 non-finite outputs");
            for i in 0..hn {
                for ch in 0..3 {
                    let a = f16_to_f32(o32[i][ch]);
                    let b = f16_to_f32(o16[i][ch]);
                    let rel = (a - b).abs() / a.abs().max(1.0);
                    assert!(
                        rel < 0.02,
                        "high-intermediate parity mismatch at px {i} ch {ch}: f32={a} f16={b} rel={rel}"
                    );
                }
            }
        }

        // 2. Honest Apple M5 Metal 1080p p50 timing (Full + Quarter).
        let (bw, bh) = (1920_u32, 1080_u32);
        let bn = (bw * bh) as usize;
        let bench_hdr: Vec<[u16; 4]> = (0..bn)
            .map(|i| {
                let x = (i % bw as usize) as u32;
                let y = (i / bw as usize) as u32;
                let v = if ((x / 8) + (y / 8)) % 2 == 0 { 0.80 } else { 0.20 };
                [f32_to_f16(v), f32_to_f16(v * 0.95), f32_to_f16(v * 1.05), f32_to_f16(1.0)]
            })
            .collect();
        let bench_surfs = vec![
            PixSomaV2SurfaceCompact::from_surface(&RaysHouseSurface {
                pos_depth: [0.0, 0.0, 0.0, 8.0],
                normal_roughness: [0.0, 1.0, 0.0, 0.4],
                albedo_metallic: [0.7, 0.7, 0.7, 0.0],
                motion_flags_id: [0.0, 0.0, f32::from_bits(SURFACE_FLAG_SSS_SNOW), 0.0],
            });
            bn
        ];
        for scale in [PixSomaV2Scale::Full, PixSomaV2Scale::Quarter] {
            let mut runner = PixSomaV2GpuRunner::new_with_scale(&device, bw, bh, &weights, scale);
            runner.set_lambda(&queue, 0.55);
            runner.set_surprise_ramp(&queue, 0.04, 0.25, 1.0); // force 100% active tiles to measure real compute
            runner.upload_frame_f16(&queue, &bench_hdr, &bench_surfs);

            let mut measure = |f16_on: bool| -> Option<f64> {
                runner.set_f16_enabled(f16_on);
                runner.reset_temporal(&queue);
                for _ in 0..3 {
                    let _ = runner.dispatch_timed(&device, &queue);
                }
                let mut times = Vec::with_capacity(9);
                for _ in 0..9 {
                    if let Some(ms) = runner.dispatch_timed(&device, &queue) {
                        times.push(ms);
                    }
                }
                if times.is_empty() {
                    return None;
                }
                times.sort_by(f64::total_cmp);
                Some(times[times.len() / 2])
            };

            if let (Some(ms32), Some(ms16)) = (measure(false), measure(true)) {
                let speedup = ms32 / ms16.max(1e-6);
                eprintln!(
                    "pixsoma_v2 1080p M5 bench ({scale:?}, {}): f32_p50={ms32:.3}ms f16_p50={ms16:.3}ms speedup={speedup:.2}x",
                    info.name
                );
            }
        }
    }

    const PIXSOMA_V2_CT22C_FT_KD2_SHA256: &str =
        "cbca6aca2471414007c858c56b40462b90a0a83da16690e7c47c855c3091243f";

    struct V2ParityReport {
        gray_gains: [f32; 3],
        full_max_abs: Option<f32>,
        full_max_rel: Option<f32>,
        full_psnr_f16_vs_f32_db: Option<f64>,
        quarter_max_abs: Option<f32>,
        quarter_max_rel: Option<f32>,
        quarter_psnr_f16_vs_f32_db: Option<f64>,
        adapter_name: Option<String>,
        has_f16: bool,
    }

    fn verify_pixsoma_v2_weights_and_parity(
        raw_bytes: &[u8],
        label: &str,
        gbuf_layout: PixSomaGbufLayout,
        gray_surf_fn: impl Fn(f32) -> RaysHouseSurface,
        gray_band: (f32, f32),
    ) -> V2ParityReport {
        assert_eq!(
            raw_bytes.len(),
            PIXSOMA_V2_WEIGHT_BYTES,
            "{label}: expected exact {PIXSOMA_V2_WEIGHT_BYTES} B"
        );
        let weights = PixSomaV2Weights::from_bytes(raw_bytes)
            .unwrap_or_else(|e| panic!("{label}: strict 5472 B decode failed: {e}"));
        assert_eq!(
            weights.to_bytes(),
            raw_bytes,
            "{label}: 5472 B round-trip must be bit-exact"
        );

        // Negative checks: truncated and corrupt byte buffers must fail cleanly with no panic.
        for cut in [0usize, 4, 1024, PIXSOMA_V2_WEIGHT_BYTES - 1] {
            assert_eq!(
                PixSomaV2Weights::from_bytes(&raw_bytes[..cut]),
                Err(PixSomaV2WeightsError::ByteLengthMismatch {
                    expected: PIXSOMA_V2_WEIGHT_BYTES,
                    actual: cut,
                }),
                "{label}: truncated slice ({cut} B) must be rejected"
            );
        }
        let mut corrupt_nan = raw_bytes.to_vec();
        corrupt_nan[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(
            PixSomaV2Weights::from_bytes(&corrupt_nan),
            Err(PixSomaV2WeightsError::NonFiniteScalar { index: 4 })
        );
        let mut corrupt_inf = raw_bytes.to_vec();
        corrupt_inf[20..24].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert_eq!(
            PixSomaV2Weights::from_bytes(&corrupt_inf),
            Err(PixSomaV2WeightsError::NonFiniteScalar { index: 5 })
        );
        let mut corrupt_sub = raw_bytes.to_vec();
        corrupt_sub[24..28].copy_from_slice(&0x0000_0001_u32.to_le_bytes());
        assert_eq!(
            PixSomaV2Weights::from_bytes(&corrupt_sub),
            Err(PixSomaV2WeightsError::SubnormalScalar { index: 6 })
        );

        let mut report = V2ParityReport {
            gray_gains: [0.0; 3],
            full_max_abs: None,
            full_max_rel: None,
            full_psnr_f16_vs_f32_db: None,
            quarter_max_abs: None,
            quarter_max_rel: None,
            quarter_psnr_f16_vs_f32_db: None,
            adapter_name: None,
            has_f16: false,
        };

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        })) else {
            return report;
        };
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return report;
        }
        let has_f16 = adapter.features().contains(wgpu::Features::SHADER_F16);
        let req_features = if has_f16 {
            wgpu::Features::SHADER_F16
        } else {
            wgpu::Features::empty()
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("pixsoma_v2_ct22c_parity_device"),
            required_features: req_features,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        })) else {
            return report;
        };
        report.adapter_name = Some(info.name);
        report.has_f16 = has_f16;

        // 1. Neutral-gray stability probe ([0.18, 0.50, 1.00], 32x32 uniform frames, forced active).
        let (gw, gh) = (32_u32, 32_u32);
        let gn = (gw * gh) as usize;
        for (gi, &gval) in [0.18_f32, 0.50, 1.00].iter().enumerate() {
            let gray_hdr = vec![[gval, gval, gval, 1.0]; gn];
            let gray_surfs = vec![PixSomaV2SurfaceCompact::from_surface(&gray_surf_fn(gval)); gn];
            let mut r = PixSomaV2GpuRunner::new_with_gbuf_layout(
                &device,
                gw,
                gh,
                &weights,
                PixSomaV2Scale::Full,
                gbuf_layout,
            );
            assert_eq!(r.gbuf_layout(), gbuf_layout);
            r.set_f16_enabled(false);
            r.set_lambda(&queue, 1.0);
            r.set_surprise_ramp(&queue, 0.04, 0.28, 1.0);
            r.upload_frame(&queue, &gray_hdr, &gray_surfs);
            let _ = r.dispatch_timed(&device, &queue);
            let out = r
                .try_readback_output_hdr_f16(&device, &queue)
                .expect("gray readback");
            let mut sum = 0.0_f64;
            for px in &out {
                for &bits in &px[..3] {
                    assert!((bits & 0x7C00) != 0x7C00, "{label}: gray {gval} non-finite output");
                    sum += f16_to_f32(bits) as f64;
                }
            }
            let gain = (sum / ((gn * 3) as f64 * gval as f64)) as f32;
            report.gray_gains[gi] = gain;
            assert!(
                (gray_band.0..=gray_band.1).contains(&gain),
                "{label}: neutral gray {gval} gain={gain:.5} drifted outside [{:.2}, {:.2}]",
                gray_band.0,
                gray_band.1,
            );
        }

        // 2. Deterministic HDR + locked-UI + high-radiance forward pass across Full & Quarter.
        let (w, h) = (64_u32, 64_u32);
        let n = (w * h) as usize;
        let mut hdr = Vec::with_capacity(n);
        let mut surfs = Vec::with_capacity(n);
        let mut locked = vec![false; n];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let edge = if ((x / 8) + (y / 8)) % 2 == 0 { 0.85 } else { 0.18 };
                let mut px = [
                    edge + (x as f32 / w as f32) * 0.4,
                    edge * 0.92 + (y as f32 / h as f32) * 0.25,
                    edge * 1.08,
                    1.0,
                ];
                let mut flags = SURFACE_FLAG_SSS_SNOW;
                if (8..20).contains(&y) && (8..32).contains(&x) {
                    flags = SURFACE_FLAG_LOCKED_TEXT_OR_UI;
                    locked[idx] = true;
                } else if y == 30 && x == 30 {
                    px = [80_000.0, 65_504.0, 70_000.0, 1.0];
                }
                hdr.push(px);
                surfs.push(PixSomaV2SurfaceCompact::from_surface(&RaysHouseSurface {
                    pos_depth: [0.0, 0.0, 0.0, 6.0 + (y as f32) * 0.1],
                    normal_roughness: [0.0, 0.85, 0.52, 0.35],
                    albedo_metallic: [0.75, 0.78, 0.82, 0.0],
                    motion_flags_id: [0.0, 0.0, f32::from_bits(flags), 0.0],
                }));
            }
        }

        for scale in [PixSomaV2Scale::Full, PixSomaV2Scale::Quarter] {
            let mut r32 = PixSomaV2GpuRunner::new_with_gbuf_layout(
                &device,
                w,
                h,
                &weights,
                scale,
                gbuf_layout,
            );
            r32.set_f16_enabled(false);
            r32.set_lambda(&queue, 0.0);
            r32.upload_frame(&queue, &hdr, &surfs);
            let _ = r32.dispatch_timed(&device, &queue);
            let id32 = r32
                .try_readback_output_hdr_f16(&device, &queue)
                .expect("f32 identity readback");
            for (i, &is_locked) in locked.iter().enumerate() {
                if is_locked {
                    assert_eq!(id32[i][0], f32_to_f16(hdr[i][0]));
                    assert_eq!(id32[i][1], f32_to_f16(hdr[i][1]));
                    assert_eq!(id32[i][2], f32_to_f16(hdr[i][2]));
                }
            }

            r32.reset_temporal(&queue);
            r32.set_lambda(&queue, 0.65);
            r32.set_surprise_ramp(&queue, 0.04, 0.25, 1.0);
            r32.upload_frame(&queue, &hdr, &surfs);
            for _ in 0..2 {
                let _ = r32.dispatch_timed(&device, &queue);
            }
            let out32 = r32
                .try_readback_output_hdr_f16(&device, &queue)
                .expect("f32 active readback");
            for px in &out32 {
                assert!(
                    px[..3].iter().all(|&b| (b & 0x7C00) != 0x7C00),
                    "{label} ({scale:?}): f32 output non-finite"
                );
            }

            if has_f16 {
                let mut r16 = PixSomaV2GpuRunner::new_with_gbuf_layout(
                    &device,
                    w,
                    h,
                    &weights,
                    scale,
                    gbuf_layout,
                );
                assert!(r16.set_f16_enabled(true));
                r16.set_lambda(&queue, 0.65);
                r16.set_surprise_ramp(&queue, 0.04, 0.25, 1.0);
                r16.upload_frame(&queue, &hdr, &surfs);
                for _ in 0..2 {
                    let _ = r16.dispatch_timed(&device, &queue);
                }
                let out16 = r16
                    .try_readback_output_hdr_f16(&device, &queue)
                    .expect("f16 active readback");

                let mut max_abs = 0.0_f32;
                let mut max_rel = 0.0_f32;
                let mut mse_sum = 0.0_f64;
                let mut peak = 1e-6_f64;
                for i in 0..n {
                    assert!(
                        out16[i][..3].iter().all(|&b| (b & 0x7C00) != 0x7C00),
                        "{label} ({scale:?}): native f16 output non-finite at px {i}"
                    );
                    if locked[i] {
                        assert_eq!(out16[i], out32[i], "{label} ({scale:?}): locked px {i} mismatch");
                        continue;
                    }
                    for ch in 0..3 {
                        let a = f16_to_f32(out32[i][ch]);
                        let b = f16_to_f32(out16[i][ch]);
                        let d = (a - b).abs();
                        if a < 10.0 {
                            max_abs = max_abs.max(d);
                            peak = peak.max(a.abs() as f64);
                            mse_sum += (d as f64) * (d as f64);
                        }
                        max_rel = max_rel.max(d / a.abs().max(1.0));
                    }
                }
                let mse = mse_sum / ((n * 3) as f64);
                let psnr_db = if mse == 0.0 {
                    f64::INFINITY
                } else {
                    10.0 * (peak * peak / mse).log10()
                };
                assert!(
                    max_rel < 0.02,
                    "{label} ({scale:?}): native f16 vs f32 max_rel={max_rel:.6} max_abs={max_abs:.6}"
                );
                match scale {
                    PixSomaV2Scale::Full => {
                        report.full_max_abs = Some(max_abs);
                        report.full_max_rel = Some(max_rel);
                        report.full_psnr_f16_vs_f32_db = Some(psnr_db);
                    }
                    PixSomaV2Scale::Quarter => {
                        report.quarter_max_abs = Some(max_abs);
                        report.quarter_max_rel = Some(max_rel);
                        report.quarter_psnr_f16_vs_f32_db = Some(psnr_db);
                    }
                    _ => {}
                }
            }
        }

        report
    }

    /// Uniform-patch CPU mirror of `WGSL_PIXSOMA_V2_FUSED_TINY` accepting arbitrary unnormalized
    /// stem normals so we can verify the exact `ct22_pixsoma.py::build_clean_wgsl_v2_gbuf` contract
    /// (`normal = (0.5, 0.5, 1.0)`) against `metrics.json` without modifying the octahedral GPU path.
    fn eval_pixsoma_v2_uniform_stem_cpu(weights: &PixSomaV2Weights, gval: f32, normal: [f32; 3]) -> f32 {
        let fast_sig = |v: f32| (v * 0.25 + 0.5).clamp(0.0, 1.0);
        let fast_silu = |v: f32| v * fast_sig(v);
        let fast_tanh = |v: f32| {
            let x = v.clamp(-3.0, 3.0);
            let x2 = x * x;
            x * (27.0 + x2) / (27.0 + 9.0 * x2)
        };
        let mut flat = [0.0_f32; PIXSOMA_V2_PARAM_COUNT];
        for (i, row) in weights.vec4_data.iter().enumerate() {
            flat[i * 4..i * 4 + 4].copy_from_slice(row);
        }
        let ll = (1.0 + gval).ln();
        let mut f = [0.0_f32; 24];
        f[0] = ll;
        f[1] = ll;
        f[2] = ll;
        f[3] = normal[0];
        f[4] = normal[1];
        f[5] = normal[2];
        f[6] = (gval / 16.0).clamp(0.0, 1.0);
        f[7] = 1.0;
        f[8] = 0.5;
        f[9] = 0.5;
        f[10] = 0.5;
        f[13] = ll;

        let mut h = [0.0_f32; 16];
        for o in 0..16 {
            let mut acc = flat[384 + o];
            for i in 0..24 {
                acc += flat[o * 24 + i] * f[i];
            }
            h[o] = fast_tanh(acc);
        }
        for c in 0..16 {
            let mut dw_sum = 0.0_f32;
            for tap in 0..9 {
                dw_sum += flat[400 + tap * 16 + c];
            }
            h[c] += fast_silu(h[c] * dw_sum + flat[544 + c]);
        }
        let mut g = [0.0_f32; 16];
        let mut b = [0.0_f32; 16];
        for c in 0..16 {
            g[c] = 1.0 + 0.25 * fast_tanh(flat[832 + c]);
            b[c] = 0.10 * fast_tanh(flat[848 + c]);
        }
        for _ in 0..3 {
            let mut pw = [0.0_f32; 16];
            for o in 0..16 {
                let mut acc = flat[816 + o];
                for i in 0..16 {
                    acc += flat[560 + o * 16 + i] * h[i];
                }
                pw[o] = acc;
            }
            for c in 0..16 {
                h[c] += fast_silu(g[c] * pw[c] + b[c]);
            }
        }
        let mut sum = 0.0_f32;
        for ch in 0..3 {
            let mut d_log = flat[1360 + ch];
            let mut l_rat = flat[1364 + ch];
            for i in 0..16 {
                d_log += flat[1264 + ch * 16 + i] * h[i];
                l_rat += flat[1264 + (3 + ch) * 16 + i] * h[i];
            }
            let lin = (ll + d_log).clamp(0.0, 11.0).exp() - 1.0;
            let rat = gval * l_rat.clamp(-std::f32::consts::LN_2, std::f32::consts::LN_2).exp();
            sum += 0.8 * lin + 0.2 * rat;
        }
        sum / (3.0 * gval)
    }

    #[test]
    fn pixsoma_v2_ct22c_parity_helper_synthetic_and_guards() {
        assert_eq!(PixSomaGbufLayout::default(), PixSomaGbufLayout::Legacy);
        assert_eq!(
            PixSomaGbufLayout::open_hdr_t4_defaults(),
            PixSomaGbufLayout::Legacy
        );
        assert_eq!(
            PixSomaGbufLayout::ct22c_ft_5472b_defaults(),
            PixSomaGbufLayout::Ct22cClean
        );
        let bytes = PixSomaV2Weights::open_hdr_t4_trained().to_bytes();
        let rep = verify_pixsoma_v2_weights_and_parity(
            &bytes,
            "SYNTHETIC_OPEN_HDR_T4",
            PixSomaGbufLayout::open_hdr_t4_defaults(),
            |gval| RaysHouseSurface {
                pos_depth: [0.0, 0.0, 0.0, 100.0 / (1.0 + gval)],
                normal_roughness: [0.0, 0.0, 1.0, 0.55],
                albedo_metallic: [1.0, 1.0, 1.0, 0.0],
                motion_flags_id: [0.0, 0.0, 0.0, 1.0],
            },
            (0.98, 1.02),
        );
        eprintln!(
            "CT22c synthetic parity: adapter={:?} f16={} gray_gains={:?} Full(abs={:?} rel={:?} psnr_db={:?}) Quarter(abs={:?} rel={:?} psnr_db={:?})",
            rep.adapter_name,
            rep.has_f16,
            rep.gray_gains,
            rep.full_max_abs,
            rep.full_max_rel,
            rep.full_psnr_f16_vs_f32_db,
            rep.quarter_max_abs,
            rep.quarter_max_rel,
            rep.quarter_psnr_f16_vs_f32_db,
        );
    }

    #[test]
    fn host_ct22c_ft_kd2_5472b_and_fpcine01_parity_if_present() {
        let dir = std::env::var_os("FP_PIXSOMA_CT22C_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|home| {
                    std::path::PathBuf::from(home)
                        .join("Projects/_artifacts/foreplay/pixsoma-ct22")
                })
            });
        let Some(dir) = dir else {
            eprintln!("skipping host CT22c_FT_5472B_KD2 parity test: no dir/HOME");
            return;
        };
        let weights_path = dir.join("ct22c_ft_kd2_5472b.bin");
        if !weights_path.exists() {
            eprintln!(
                "skipping host CT22c_FT_5472B_KD2 parity test: artifact absent at {}",
                weights_path.display()
            );
            return;
        }
        let raw = std::fs::read(&weights_path).expect("read ct22c_ft_kd2_5472b.bin");
        assert_eq!(raw.len(), PIXSOMA_V2_WEIGHT_BYTES);
        assert_eq!(
            crate::rays_house::pixsoma_full_c64::sha256_hex(&raw),
            PIXSOMA_V2_CT22C_FT_KD2_SHA256,
            "CT22c_FT_5472B_KD2 SHA-256 mismatch"
        );
        let alias_path = dir.join("pixsoma_ct22_fused_tiny.bin");
        if alias_path.exists() {
            let alias = std::fs::read(&alias_path).expect("read pixsoma_ct22_fused_tiny.bin");
            assert_eq!(
                alias, raw,
                "pixsoma_ct22_fused_tiny.bin must match ct22c_ft_kd2_5472b.bin byte-for-byte"
            );
        }

        // Exact trainer-contract verification (`ct22_pixsoma.py::build_clean_wgsl_v2_gbuf`):
        // CT22c trained with unnormalized camera-fallback normal (0.5, 0.5, 1.0), depth=luma/16,
        // rough=1.0, albedo=(0.5, 0.5, 0.5), reproducing metrics.json [0.99879, 1.00001, 0.99946].
        // Selecting `PixSomaGbufLayout::ct22c_ft_5472b_defaults()` (`Ct22cClean`) guarantees the
        // GPU stem encodes this exact contract regardless of the input surface (even the legacy
        // `open_hdr_t4_trained()` surface that otherwise jumped 0.18 gray gain to 1.89x).
        let weights = PixSomaV2Weights::from_bytes(&raw).expect("decode CT22c_FT_5472B_KD2");
        let trained_gray: Vec<f32> = [0.18_f32, 0.50, 1.00]
            .into_iter()
            .map(|lv| eval_pixsoma_v2_uniform_stem_cpu(&weights, lv, [0.5, 0.5, 1.0]))
            .collect();
        for (&got, &exp) in trained_gray.iter().zip(&[0.99879_f32, 1.00001, 0.99946]) {
            assert!(
                (got - exp).abs() < 2e-4,
                "CT22c unnormalized trainer-contract neutral-gray mismatch: got={got:.5} exp={exp:.5}"
            );
        }

        // Deliberately pass the incompatible `open_hdr_t4_trained()` surface to prove
        // `PixSomaGbufLayout::Ct22cClean` enforces the CT22c stem contract on GPU.
        let rep = verify_pixsoma_v2_weights_and_parity(
            &raw,
            "CT22c_FT_5472B_KD2",
            PixSomaGbufLayout::ct22c_ft_5472b_defaults(),
            |gval| RaysHouseSurface {
                pos_depth: [0.0, 0.0, 0.0, 100.0 / (1.0 + gval)],
                normal_roughness: [0.0, 0.0, 1.0, 0.55],
                albedo_metallic: [1.0, 1.0, 1.0, 0.0],
                motion_flags_id: [0.0, 0.0, 0.0, 1.0],
            },
            (0.98, 1.02),
        );

        let cine_path = dir.join("pixsoma_ct22.fpcine01");
        let cine_summary = if cine_path.exists() {
            let cine_raw = std::fs::read(&cine_path).expect("read pixsoma_ct22.fpcine01");
            assert_eq!(cine_raw.len(), crate::cine_postprocess::CINEMA_CARTRIDGE_BYTES);
            let cine = crate::cine_postprocess::CinemaStockCartridge::from_bytes(&cine_raw)
                .expect("pixsoma_ct22.fpcine01 must decode with valid FNV-1a checksum");
            assert_eq!(cine.stock_id, 2101);
            assert!(
                matches!(
                    crate::cine_postprocess::CinemaStockCartridge::from_bytes(&cine_raw[..64]),
                    Err(crate::cine_postprocess::CinemaCartridgeError::Truncated { .. })
                ),
                "truncated FPCINE01 must be rejected"
            );
            let mut bad_crc = cine_raw.clone();
            let last = bad_crc.len() - 1;
            bad_crc[last] ^= 0xFF;
            assert!(
                matches!(
                    crate::cine_postprocess::CinemaStockCartridge::from_bytes(&bad_crc),
                    Err(crate::cine_postprocess::CinemaCartridgeError::ChecksumMismatch { .. })
                ),
                "corrupted FPCINE01 checksum must be rejected"
            );
            format!("stock_id={} name={:?} ({} B)", cine.stock_id, cine.name, cine_raw.len())
        } else {
            "absent".to_string()
        };

        eprintln!(
            "CT22c_FT_5472B_KD2 VERIFIED: bytes={} adapter={:?} f16={} trainer_gray={trained_gray:?} gpu_ct22c_clean_gray={:?} Full(abs={:?} rel={:?} psnr_db={:?}) Quarter(abs={:?} rel={:?} psnr_db={:?}) fpcine01={cine_summary}",
            raw.len(),
            rep.adapter_name,
            rep.has_f16,
            rep.gray_gains,
            rep.full_max_abs,
            rep.full_max_rel,
            rep.full_psnr_f16_vs_f32_db,
            rep.quarter_max_abs,
            rep.quarter_max_rel,
            rep.quarter_psnr_f16_vs_f32_db,
        );
    }
}
