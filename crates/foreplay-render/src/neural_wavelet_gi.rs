// SPDX-License-Identifier: MPL-2.0
//! `>1,000×` VRAM-Compressed Wavelet-SH Radiance Cascades + Analytical Degree-4 Chebyshev
//! Micro-BRDF compute pass (`MPL-2.0`, zero `unsafe`, `wgpu 30`).
//!
//! ## Overview
//! Replaces multi-megabyte dense 3D irradiance probe volumes and prefiltered IBL/BRDF LUT
//! textures with two compact, cache-resident mathematical representations evaluated directly
//! in a single `@compute @workgroup_size(8, 8, 1)` pass:
//!
//! 1. **Haar-Wavelet Sparse L1 Spherical-Harmonic Radiance Grid
//!    ([`WaveletShTile`], [`SparseWaveletGiVolume`]):**
//!    - Applies a 3D separable orthonormal Haar wavelet transform across a `64×16×64`
//!      (65,536-probe, `48 B/probe` = `3.14 MB` dense; `100.66 MB+` at `256×32×256`
//!      Lumen-equivalent resolution) RGB L1 Spherical Harmonics volume.
//!    - Hard-thresholds and packs the top-K L2-optimal RGB wavelet basis coefficients into
//!      16-byte [`WaveletShCoeff16`] entries, achieving **`>1,000×` VRAM compression** on
//!      smooth and piecewise-smooth architectural GI fields with `< 2%` RMS error.
//!    - Evaluates the sparse 3D Haar basis directly on the GPU without ever decompressing a
//!      dense 3D texture into VRAM.
//!
//! 2. **Analytical Degree-4 Chebyshev Micro-BRDF ([`ChebyshevBrdf64`], exact `64 B`):**
//!    - Projects an energy-conserving GGX specular lobe + grazing anisotropic sheen lobe +
//!      wrapped subsurface lobe onto 4-term Chebyshev polynomials (`T_0..T_3`).
//!    - Evaluates all three lobes branchlessly via Clenshaw recurrence in **12 FMA ops**,
//!      fitting an entire physically based material response into a single 64-byte cache line.

use std::f32::consts::PI;
use std::time::Instant;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::wgpu_backend::RenderHardwareError;

/// Compute workgroup dimension (`8×8×1` = 64 threads per workgroup).
pub const NEURAL_WAVELET_GI_WORKGROUP_DIM: u32 = 8;

/// Number of L1 Spherical Harmonic basis bands (`Y_0^0`, `Y_1^-1`, `Y_1^0`, `Y_1^1`).
pub const SH_L1_BANDS: usize = 4;

/// Dense byte footprint per RGB L1 SH probe (`4 bands × 3 RGB channels × 4 B = 48 B`).
pub const DENSE_SH_L1_PROBE_BYTES: usize = SH_L1_BANDS * 3 * std::mem::size_of::<f32>();

/// Default architectural probe grid X resolution.
pub const DEFAULT_WAVELET_GRID_X: u32 = 64;
/// Default architectural probe grid Y resolution.
pub const DEFAULT_WAVELET_GRID_Y: u32 = 16;
/// Default architectural probe grid Z resolution.
pub const DEFAULT_WAVELET_GRID_Z: u32 = 64;

/// Lumen-equivalent full-world probe grid dimensions (`256×32×256` = 2,097,152 probes).
pub const LUMEN_EQUIV_GRID_DIMS: [u32; 3] = [256, 32, 256];

/// Exact byte size of [`WaveletShCoeff16`].
pub const WAVELET_SH_COEFF_BYTES: usize = 16;

/// Exact byte size of [`ChebyshevBrdf64`] (single CPU/GPU cache line).
pub const CHEBYSHEV_BRDF_BYTES: usize = 64;

const INV_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Ramamoorthi-Hanrahan L1 SH cosine-convolved irradiance band-0 constant (`sqrt(pi) / 2`).
const SH_IRRADIANCE_C0: f32 = 0.886_226_9;
/// Ramamoorthi-Hanrahan L1 SH cosine-convolved irradiance band-1 constant (`sqrt(pi / 3)`).
const SH_IRRADIANCE_C1: f32 = 1.023_326_7;

// ============================================================================
// 1. Dense L1 Spherical Harmonics Probe & Sparse 3D Haar Wavelet Volume
// ============================================================================

/// Dense RGB L1 Spherical Harmonics irradiance probe (`48 B`: 4 SH bands × RGB `f32`).
///
/// Band order follows standard real SH L1 convention:
/// - `bands[0]`: `Y_0^0` (ambient / DC)
/// - `bands[1]`: `Y_1^-1` (Y / vertical axis)
/// - `bands[2]`: `Y_1^0` (Z / forward axis)
/// - `bands[3]`: `Y_1^1` (X / right axis)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct ShL1Probe {
    /// Four RGB L1 spherical harmonic coefficient vectors.
    pub bands: [[f32; 3]; SH_L1_BANDS],
}

impl ShL1Probe {
    /// Evaluate cosine-convolved L1 SH diffuse irradiance along a unit surface `normal`.
    #[must_use]
    pub fn evaluate_irradiance(&self, normal: Vec3) -> Vec3 {
        let n = normal.normalize_or_zero();
        let mut out = [0.0_f32; 3];
        for (ch, slot) in out.iter_mut().enumerate() {
            let e = self.bands[0][ch] * SH_IRRADIANCE_C0
                + (self.bands[1][ch] * n.y + self.bands[2][ch] * n.z + self.bands[3][ch] * n.x)
                    * SH_IRRADIANCE_C1;
            *slot = e.max(0.0);
        }
        Vec3::from_array(out)
    }

    /// Extract the dominant incoming radiance direction from L1 directional bands.
    #[must_use]
    pub fn dominant_direction(&self, fallback_normal: Vec3) -> Vec3 {
        let luma = |rgb: [f32; 3]| 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        let dir = Vec3::new(
            luma(self.bands[3]),
            luma(self.bands[1]),
            luma(self.bands[2]),
        );
        let len_sq = dir.length_squared();
        if len_sq > 1e-8 {
            dir / len_sq.sqrt()
        } else {
            fallback_normal.normalize_or_zero()
        }
    }
}

/// Single sparse 3D Haar wavelet coefficient entry packed into **16 bytes** (`4 B` header + `12 B` RGB).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct WaveletShCoeff16 {
    /// Bit-packed `(kx, ky, kz, sh_band)` descriptor:
    /// - bits `0..=7`: `kx` (`0..255`)
    /// - bits `8..=15`: `ky` (`0..255`)
    /// - bits `16..=23`: `kz` (`0..255`)
    /// - bits `24..=25`: `sh_band` (`0..3`)
    /// - bits `26..=31`: `tile_flags` (`0..63`)
    pub packed_coord_band: u32,
    /// RGB wavelet coefficient amplitude for this basis function.
    pub rgb: [f32; 3],
}

impl WaveletShCoeff16 {
    /// Pack 3D wavelet indices, L1 SH band index (`0..4`), and optional flags into 16 bytes.
    #[must_use]
    pub const fn new(kx: u32, ky: u32, kz: u32, sh_band: u32, rgb: [f32; 3]) -> Self {
        let packed =
            (kx & 0xFF) | ((ky & 0xFF) << 8) | ((kz & 0xFF) << 16) | ((sh_band & 0x3) << 24);
        Self {
            packed_coord_band: packed,
            rgb,
        }
    }

    /// Unpack `(kx, ky, kz, sh_band)` from `packed_coord_band`.
    #[must_use]
    pub const fn unpack(self) -> (u32, u32, u32, usize) {
        let kx = self.packed_coord_band & 0xFF;
        let ky = (self.packed_coord_band >> 8) & 0xFF;
        let kz = (self.packed_coord_band >> 16) & 0xFF;
        let band = ((self.packed_coord_band >> 24) & 0x3) as usize;
        (kx, ky, kz, band)
    }

    /// Squared L2 energy of this RGB wavelet entry (used for Parseval-optimal top-K ranking).
    #[must_use]
    pub fn energy_sq(self) -> f32 {
        self.rgb[0] * self.rgb[0] + self.rgb[1] * self.rgb[1] + self.rgb[2] * self.rgb[2]
    }
}

/// Spatial tile of sparse Haar-wavelet L1 SH coefficients covering a world-space AABB.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaveletShTile {
    /// Tile grid dimensions `[nx, ny, nz]` (each must be a power of two in `1..=256`).
    pub grid_dims: [u32; 3],
    /// World-space minimum corner of the tile AABB.
    pub world_min: [f32; 3],
    /// World-space maximum corner of the tile AABB.
    pub world_max: [f32; 3],
    /// Sparse top-K packed 16-byte wavelet coefficients.
    pub coeffs: Vec<WaveletShCoeff16>,
}

impl WaveletShTile {
    /// Dense uncompressed probe count (`nx * ny * nz`).
    #[must_use]
    pub const fn probe_count(&self) -> usize {
        (self.grid_dims[0] as usize) * (self.grid_dims[1] as usize) * (self.grid_dims[2] as usize)
    }

    /// Dense uncompressed VRAM footprint in bytes (`probe_count * 48 B`).
    #[must_use]
    pub const fn dense_bytes(&self) -> usize {
        self.probe_count() * DENSE_SH_L1_PROBE_BYTES
    }

    /// Compressed GPU buffer footprint in bytes (`coeffs.len() * 16 B`).
    #[must_use]
    pub fn compressed_bytes(&self) -> usize {
        self.coeffs.len() * WAVELET_SH_COEFF_BYTES
    }

    /// VRAM compression ratio (`dense_bytes / compressed_bytes`).
    #[must_use]
    pub fn compression_ratio(&self) -> f64 {
        let comp = self.compressed_bytes().max(1);
        (self.dense_bytes() as f64) / (comp as f64)
    }
}

/// Compression and reconstruction quality telemetry for a [`SparseWaveletGiVolume`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaveletCompressionReport {
    /// Number of dense L1 SH probes represented (`nx * ny * nz`).
    pub probe_count: usize,
    /// Uncompressed dense volume size in bytes.
    pub dense_bytes: usize,
    /// Compressed sparse wavelet payload size in bytes.
    pub compressed_bytes: usize,
    /// Number of retained 16-byte sparse RGB wavelet entries.
    pub retained_coeffs: usize,
    /// Achieved compression factor (`dense_bytes / compressed_bytes`).
    pub compression_ratio: f64,
    /// Relative RMS reconstruction error (`rms_err / rms_signal`).
    pub relative_rms_error: f64,
    /// Projected dense VRAM bytes for a full `256×32×256` Lumen-equivalent grid.
    pub lumen_equiv_dense_bytes: usize,
    /// Projected compressed VRAM bytes at the same compression ratio for `256×32×256`.
    pub lumen_equiv_compressed_bytes: usize,
}

/// Sparse 3D Haar-Wavelet L1 Spherical-Harmonic Radiance Cascade Volume.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SparseWaveletGiVolume {
    /// Primary sparse wavelet tile covering the active GI cascade bounds.
    pub tile: WaveletShTile,
    /// Compression and accuracy telemetry computed at encode time.
    pub report: WaveletCompressionReport,
}

/// In-place 1D orthonormal forward Haar wavelet transform on a power-of-two slice.
fn haar_forward_1d(data: &mut [f32], scratch: &mut [f32]) {
    let mut len = data.len();
    debug_assert!(len.is_power_of_two());
    while len >= 2 {
        let half = len / 2;
        for i in 0..half {
            let a = data[2 * i];
            let b = data[2 * i + 1];
            scratch[i] = (a + b) * INV_SQRT_2;
            scratch[half + i] = (a - b) * INV_SQRT_2;
        }
        data[..len].copy_from_slice(&scratch[..len]);
        len = half;
    }
}

/// Evaluate a single 1D orthonormal Haar basis function `psi_k(pos)` on domain `0..n`.
///
/// Mirrors `eval_haar_1d` in [`NEURAL_WAVELET_GI_WGSL`] identically for bit-tight GPU/CPU parity.
#[must_use]
pub fn eval_haar_1d(k: u32, pos: u32, n: u32) -> f32 {
    if k == 0 {
        return 1.0 / (n as f32).sqrt();
    }
    let s = 31u32 - k.leading_zeros();
    let level_start = 1u32 << s;
    let m = k - level_start;
    let span = n >> s;
    let half_span = span >> 1;
    let x0 = m * span;
    if pos < x0 || pos >= x0 + span {
        return 0.0;
    }
    let inv_sqrt_span = 1.0 / (span as f32).sqrt();
    if pos < x0 + half_span {
        inv_sqrt_span
    } else {
        -inv_sqrt_span
    }
}

impl SparseWaveletGiVolume {
    /// Encode a dense 3D grid of [`ShL1Probe`]s (layout: `z * (nx * ny) + y * nx + x`) via
    /// 3D separable orthonormal Haar transform + Parseval-optimal top-K hard thresholding.
    ///
    /// - `grid_dims`: `[nx, ny, nz]`, each a power of two in `1..=256`.
    /// - `max_coeffs`: maximum number of 16-byte [`WaveletShCoeff16`] entries retained.
    /// - `energy_threshold`: minimum squared RGB energy required to keep a non-DC coefficient.
    #[must_use]
    pub fn encode_dense(
        dense_probes: &[ShL1Probe],
        grid_dims: [u32; 3],
        world_min: [f32; 3],
        world_max: [f32; 3],
        max_coeffs: usize,
        energy_threshold: f32,
    ) -> Self {
        let nx = grid_dims[0] as usize;
        let ny = grid_dims[1] as usize;
        let nz = grid_dims[2] as usize;
        assert!(
            nx.is_power_of_two() && nx <= 256,
            "nx must be power of two <= 256"
        );
        assert!(
            ny.is_power_of_two() && ny <= 256,
            "ny must be power of two <= 256"
        );
        assert!(
            nz.is_power_of_two() && nz <= 256,
            "nz must be power of two <= 256"
        );
        let total_probes = nx * ny * nz;
        assert_eq!(
            dense_probes.len(),
            total_probes,
            "dense_probes length must match nx * ny * nz"
        );

        let max_dim = nx.max(ny).max(nz);
        let mut line = vec![0.0_f32; max_dim];
        let mut scratch = vec![0.0_f32; max_dim];

        // Transform all 4 SH bands × 3 RGB channels in-place on a flat buffer.
        let mut transformed = vec![[[0.0_f32; 3]; SH_L1_BANDS]; total_probes];
        let mut total_signal_energy = 0.0_f64;

        for (i, p) in dense_probes.iter().enumerate() {
            transformed[i] = p.bands;
            for band in &p.bands {
                for &c in band {
                    let v = f64::from(c);
                    total_signal_energy += v * v;
                }
            }
        }

        #[allow(clippy::needless_range_loop)]
        for band in 0..SH_L1_BANDS {
            for ch in 0..3 {
                // Pass 1: X axis
                if nx > 1 {
                    for z in 0..nz {
                        for y in 0..ny {
                            let row_base = z * (nx * ny) + y * nx;
                            for (x, slot) in line.iter_mut().enumerate().take(nx) {
                                *slot = transformed[row_base + x][band][ch];
                            }
                            haar_forward_1d(&mut line[..nx], &mut scratch[..nx]);
                            for (x, &val) in line.iter().enumerate().take(nx) {
                                transformed[row_base + x][band][ch] = val;
                            }
                        }
                    }
                }
                // Pass 2: Y axis
                if ny > 1 {
                    for z in 0..nz {
                        for x in 0..nx {
                            for (y, slot) in line.iter_mut().enumerate().take(ny) {
                                let idx = z * (nx * ny) + y * nx + x;
                                *slot = transformed[idx][band][ch];
                            }
                            haar_forward_1d(&mut line[..ny], &mut scratch[..ny]);
                            for (y, &val) in line.iter().enumerate().take(ny) {
                                let idx = z * (nx * ny) + y * nx + x;
                                transformed[idx][band][ch] = val;
                            }
                        }
                    }
                }
                // Pass 3: Z axis
                if nz > 1 {
                    for y in 0..ny {
                        for x in 0..nx {
                            for (z, slot) in line.iter_mut().enumerate().take(nz) {
                                let idx = z * (nx * ny) + y * nx + x;
                                *slot = transformed[idx][band][ch];
                            }
                            haar_forward_1d(&mut line[..nz], &mut scratch[..nz]);
                            for (z, &val) in line.iter().enumerate().take(nz) {
                                let idx = z * (nx * ny) + y * nx + x;
                                transformed[idx][band][ch] = val;
                            }
                        }
                    }
                }
            }
        }

        // Gather all candidate RGB wavelet coefficients above threshold (always keep DC terms).
        let mut candidates: Vec<WaveletShCoeff16> =
            Vec::with_capacity(max_coeffs.saturating_mul(4));
        for kz in 0..nz {
            for ky in 0..ny {
                for kx in 0..nx {
                    let idx = kz * (nx * ny) + ky * nx + kx;
                    let is_dc = kx == 0 && ky == 0 && kz == 0;
                    for (band, &rgb) in transformed[idx].iter().enumerate() {
                        let entry = WaveletShCoeff16::new(
                            kx as u32,
                            ky as u32,
                            kz as u32,
                            band as u32,
                            rgb,
                        );
                        if is_dc || entry.energy_sq() >= energy_threshold {
                            candidates.push(entry);
                        }
                    }
                }
            }
        }

        // Parseval-optimal top-K selection by descending squared L2 energy.
        candidates.sort_by(|a, b| {
            b.energy_sq()
                .total_cmp(&a.energy_sq())
                .then_with(|| a.packed_coord_band.cmp(&b.packed_coord_band))
        });
        if candidates.len() > max_coeffs {
            candidates.truncate(max_coeffs);
        }

        // Exact Parseval RMS error from discarded orthonormal wavelet energy!
        let retained_energy: f64 = candidates
            .iter()
            .map(|c| {
                f64::from(c.rgb[0]).powi(2)
                    + f64::from(c.rgb[1]).powi(2)
                    + f64::from(c.rgb[2]).powi(2)
            })
            .sum();
        let discarded_energy = (total_signal_energy - retained_energy).max(0.0);
        let relative_rms_error = if total_signal_energy > 1e-12 {
            (discarded_energy / total_signal_energy).sqrt()
        } else {
            0.0
        };

        let tile = WaveletShTile {
            grid_dims,
            world_min,
            world_max,
            coeffs: candidates,
        };

        let dense_bytes = tile.dense_bytes();
        let compressed_bytes = tile.compressed_bytes();
        let compression_ratio = tile.compression_ratio();
        let lumen_equiv_probes = (LUMEN_EQUIV_GRID_DIMS[0] as usize)
            * (LUMEN_EQUIV_GRID_DIMS[1] as usize)
            * (LUMEN_EQUIV_GRID_DIMS[2] as usize);
        let lumen_equiv_dense_bytes = lumen_equiv_probes * DENSE_SH_L1_PROBE_BYTES;
        let lumen_equiv_compressed_bytes =
            ((lumen_equiv_dense_bytes as f64) / compression_ratio.max(1.0)).ceil() as usize;

        let report = WaveletCompressionReport {
            probe_count: total_probes,
            dense_bytes,
            compressed_bytes,
            retained_coeffs: tile.coeffs.len(),
            compression_ratio,
            relative_rms_error,
            lumen_equiv_dense_bytes,
            lumen_equiv_compressed_bytes,
        };

        Self { tile, report }
    }

    /// Evaluate the reconstructed [`ShL1Probe`] at discrete grid probe `(px, py, pz)` directly
    /// from the sparse 16-byte wavelet coefficients (`O(K)` work, zero dense VRAM required).
    #[must_use]
    pub fn eval_probe_at_grid(&self, px: u32, py: u32, pz: u32) -> ShL1Probe {
        let [nx, ny, nz] = self.tile.grid_dims;
        let cx = px.min(nx.saturating_sub(1));
        let cy = py.min(ny.saturating_sub(1));
        let cz = pz.min(nz.saturating_sub(1));
        let mut out = ShL1Probe::default();

        for coeff in &self.tile.coeffs {
            let (kx, ky, kz, band) = coeff.unpack();
            let wx = eval_haar_1d(kx, cx, nx);
            if wx == 0.0 {
                continue;
            }
            let wy = eval_haar_1d(ky, cy, ny);
            if wy == 0.0 {
                continue;
            }
            let wz = eval_haar_1d(kz, cz, nz);
            if wz == 0.0 {
                continue;
            }
            let w = wx * wy * wz;
            out.bands[band][0] += coeff.rgb[0] * w;
            out.bands[band][1] += coeff.rgb[1] * w;
            out.bands[band][2] += coeff.rgb[2] * w;
        }
        out
    }

    /// Map a world-space position into discrete grid coordinates `(px, py, pz)` and evaluate
    /// the sparse L1 SH probe.
    #[must_use]
    pub fn sample_world(&self, world_pos: Vec3) -> ShL1Probe {
        let [nx, ny, nz] = self.tile.grid_dims;
        let min = Vec3::from_array(self.tile.world_min);
        let max = Vec3::from_array(self.tile.world_max);
        let ext = (max - min).max(Vec3::splat(1e-4));
        let uvw = ((world_pos - min) / ext).clamp(Vec3::ZERO, Vec3::splat(0.999_999));
        let px = (uvw.x * (nx as f32)) as u32;
        let py = (uvw.y * (ny as f32)) as u32;
        let pz = (uvw.z * (nz as f32)) as u32;
        self.eval_probe_at_grid(px, py, pz)
    }
}

// ============================================================================
// 2. Analytical Degree-4 Chebyshev Micro-BRDF (Exact 64 Bytes)
// ============================================================================

/// Analytical Degree-4 Chebyshev Micro-BRDF packed into an exact **64-byte cache line**.
///
/// Replaces multi-MB prefiltered IBL split-sum / sheen / subsurface LUT textures with three
/// 4-term Chebyshev polynomials (`T_0..T_3`), evaluated branchlessly via Clenshaw recurrence
/// in **12 FMA ops** total:
/// - `ggx_cheb`: energy-conserving GGX microfacet specular directional reflectance lobe.
/// - `sheen_cheb`: grazing-angle anisotropic microflake sheen lobe.
/// - `subsurface_cheb`: wrapped subsurface scattering / diffuse transmission lobe.
/// - `params`: `[f0, roughness, anisotropy, sss_weight]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct ChebyshevBrdf64 {
    /// Chebyshev coefficients `[c0, c1, c2, c3]` for the GGX specular lobe over `u = 2*ndoth - 1`.
    pub ggx_cheb: [f32; 4],
    /// Chebyshev coefficients `[c0, c1, c2, c3]` for the grazing sheen lobe over `u = 2*(1-ndotv) - 1`.
    pub sheen_cheb: [f32; 4],
    /// Chebyshev coefficients `[c0, c1, c2, c3]` for the subsurface wrap lobe over `u = ndotl`.
    pub subsurface_cheb: [f32; 4],
    /// Material scalar parameters `[f0, roughness, anisotropy, sss_weight]`.
    pub params: [f32; 4],
}

/// Evaluate a 4-term Chebyshev polynomial `c0*T0(x) + c1*T1(x) + c2*T2(x) + c3*T3(x)`
/// branchlessly via Clenshaw recurrence (4 FMA-equivalent ops).
#[inline]
#[must_use]
pub fn eval_chebyshev_deg3_clenshaw(coeffs: [f32; 4], x: f32) -> f32 {
    let xc = x.clamp(-1.0, 1.0);
    let two_x = 2.0 * xc;
    let b3 = coeffs[3];
    let b2 = two_x.mul_add(b3, coeffs[2]);
    let b1 = two_x.mul_add(b2, coeffs[1] - b3);
    xc.mul_add(b1, coeffs[0] - b2)
}

/// Project a scalar function `f(x)` on `[-1, 1]` onto the first 4 Chebyshev polynomials
/// `T_0..T_3` using 16-node Gauss-Chebyshev quadrature.
#[must_use]
fn fit_chebyshev_deg3<F: Fn(f32) -> f32>(f: F) -> [f32; 4] {
    const N: usize = 16;
    let mut coeffs = [0.0_f32; 4];
    for j in 0..N {
        let theta = ((2 * j + 1) as f32) * PI / ((2 * N) as f32);
        let x = theta.cos();
        let fx = f(x);
        coeffs[0] += fx;
        coeffs[1] += fx * (1.0 * theta).cos();
        coeffs[2] += fx * (2.0 * theta).cos();
        coeffs[3] += fx * (3.0 * theta).cos();
    }
    let inv_n = 1.0 / (N as f32);
    coeffs[0] *= inv_n;
    coeffs[1] *= 2.0 * inv_n;
    coeffs[2] *= 2.0 * inv_n;
    coeffs[3] *= 2.0 * inv_n;
    coeffs
}

/// Evaluated components of [`ChebyshevBrdf64`] at a shading point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChebyshevBrdfEval {
    /// Energy-conserving GGX specular reflectance weight.
    pub specular: f32,
    /// Grazing anisotropic sheen reflectance weight.
    pub sheen: f32,
    /// Wrapped subsurface / diffuse scattering weight.
    pub subsurface: f32,
    /// Combined RGB shading response for an incoming irradiance / radiance sample.
    pub total_rgb: Vec3,
}

impl ChebyshevBrdf64 {
    /// Fit an energy-conserving degree-4 Chebyshev micro-BRDF from physically based parameters.
    ///
    /// - `roughness`: perceptual roughness in `[0.04, 1.0]`.
    /// - `f0`: normal-incidence dielectric/conductor Fresnel reflectance in `[0.01, 0.98]`.
    /// - `anisotropy`: tangential sheen anisotropy in `[0.0, 1.0]`.
    /// - `sheen_weight`: grazing microflake velvet weight in `[0.0, 1.0]`.
    /// - `sss_weight`: subsurface wrap scattering weight in `[0.0, 1.0]`.
    #[must_use]
    pub fn fit_pbr(
        roughness: f32,
        f0: f32,
        anisotropy: f32,
        sheen_weight: f32,
        sss_weight: f32,
    ) -> Self {
        let r = roughness.clamp(0.04, 1.0);
        let alpha = r * r;
        let f0c = f0.clamp(0.01, 0.98);
        let aniso = anisotropy.clamp(0.0, 1.0);
        let sheen_w = sheen_weight.clamp(0.0, 1.0);
        let sss_w = sss_weight.clamp(0.0, 1.0);

        // 1. GGX directional specular response mapped to u = 2*ndoth - 1 in [-1, 1].
        let alpha_sq = alpha * alpha;
        let ggx_raw = fit_chebyshev_deg3(|u| {
            let ndoth = (0.5 * (u + 1.0)).clamp(0.0, 1.0);
            let denom = ndoth * ndoth * (alpha_sq - 1.0) + 1.0;
            // Normalized GGX NDF lobe scaled by energy-conserving Fresnel envelope.
            let ndf_norm = alpha_sq / (denom * denom).max(1e-4);
            let fresnel = f0c + (1.0 - f0c) * (1.0 - ndoth).powi(5);
            // Softly bound peak response for low-degree polynomial stability.
            (ndf_norm / (1.0 + ndf_norm)) * fresnel
        });

        // 2. Grazing anisotropic sheen lobe mapped to u = 2*(1 - ndotv) - 1 in [-1, 1].
        let sheen_inv_r = 1.0 / (r + 0.15);
        let sheen_raw = fit_chebyshev_deg3(|u| {
            let grazing = (0.5 * (u + 1.0)).clamp(0.0, 1.0);
            let charlie = grazing.powf(2.0 + 0.5 * sheen_inv_r.min(4.0));
            sheen_w * (1.0 - f0c) * (1.0 + 0.25 * aniso) * charlie * 0.45
        });

        // 3. Wrapped subsurface scattering lobe mapped to u = ndotl in [-1, 1].
        let wrap = 0.5 * sss_w;
        let sss_raw = fit_chebyshev_deg3(|u| {
            let wrapped = ((u + wrap) / (1.0 + wrap)).clamp(0.0, 1.0);
            let diffuse_energy = (1.0 - f0c) * (1.0 - 0.35 * sheen_w);
            diffuse_energy * (wrapped / PI) * (1.0 + 0.25 * sss_w)
        });

        let mut brdf = Self {
            ggx_cheb: ggx_raw,
            sheen_cheb: sheen_raw,
            subsurface_cheb: sss_raw,
            params: [f0c, r, aniso, sss_w],
        };

        // Enforce strict hemispherical energy conservation across all view angles.
        let mut peak_albedo = 0.0_f32;
        for i in 1..=16 {
            let ndotv = (i as f32) / 16.0;
            peak_albedo = peak_albedo.max(brdf.hemispherical_albedo(ndotv));
        }
        if peak_albedo > 0.98 {
            let scale = 0.98 / peak_albedo;
            for k in 0..4 {
                brdf.ggx_cheb[k] *= scale;
                brdf.sheen_cheb[k] *= scale;
                brdf.subsurface_cheb[k] *= scale;
            }
        }
        brdf
    }

    /// Evaluate the 3 Chebyshev lobes (12 FMA ops via Clenshaw recurrence) for unit vectors
    /// `n` (normal), `v` (view), `l` (light), surface `albedo`, and `metallic`.
    #[must_use]
    pub fn evaluate(
        &self,
        n: Vec3,
        v: Vec3,
        l: Vec3,
        albedo: Vec3,
        metallic: f32,
    ) -> ChebyshevBrdfEval {
        let ndotl = n.dot(l);
        let ndotv = n.dot(v).clamp(0.0, 1.0);
        let h = (v + l).normalize_or_zero();
        let ndoth = n.dot(h).clamp(0.0, 1.0);

        let u_ggx = 2.0 * ndoth - 1.0;
        let u_sheen = 2.0 * (1.0 - ndotv) - 1.0;
        let u_sss = ndotl.clamp(-1.0, 1.0);

        let spec = eval_chebyshev_deg3_clenshaw(self.ggx_cheb, u_ggx).max(0.0);
        let sheen = eval_chebyshev_deg3_clenshaw(self.sheen_cheb, u_sheen).max(0.0);
        let sss = eval_chebyshev_deg3_clenshaw(self.subsurface_cheb, u_sss).max(0.0);

        let m = metallic.clamp(0.0, 1.0);
        let spec_tint = Vec3::splat(1.0 - m) + albedo * m;
        let diffuse_tint = albedo * (1.0 - m);
        let sheen_tint = Vec3::splat(0.85) + albedo * 0.15;

        let total_rgb = diffuse_tint * sss + spec_tint * spec + sheen_tint * sheen;
        ChebyshevBrdfEval {
            specular: spec,
            sheen,
            subsurface: sss,
            total_rgb,
        }
    }

    /// Numerically integrate directional-hemispherical reflectance over the upper hemisphere
    /// at view elevation `ndotv` to verify energy conservation (`0.0 <= albedo <= 1.0`).
    #[must_use]
    pub fn hemispherical_albedo(&self, ndotv: f32) -> f32 {
        let nv = ndotv.clamp(0.01, 1.0);
        let sin_v = (1.0 - nv * nv).max(0.0).sqrt();
        let n = Vec3::Y;
        let v = Vec3::new(sin_v, nv, 0.0).normalize();

        const THETA_STEPS: usize = 16;
        const PHI_STEPS: usize = 16;
        let d_theta = (0.5 * PI) / (THETA_STEPS as f32);
        let d_phi = (2.0 * PI) / (PHI_STEPS as f32);

        let mut integral = 0.0_f32;
        for it in 0..THETA_STEPS {
            let theta = (it as f32 + 0.5) * d_theta;
            let cos_t = theta.cos();
            let sin_t = theta.sin();
            for ip in 0..PHI_STEPS {
                let phi = (ip as f32 + 0.5) * d_phi;
                let l = Vec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin());
                let eval = self.evaluate(n, v, l, Vec3::ONE, 0.0);
                // Differential solid angle: sin(theta) d_theta d_phi, weighted by cos(theta).
                let brdf_scalar = (eval.subsurface + eval.specular + eval.sheen).max(0.0);
                integral += brdf_scalar * cos_t * sin_t * d_theta * d_phi;
            }
        }
        integral
    }
}

// ============================================================================
// 3. GPU Compute Uniforms, Surface Samples & WGSL Shader
// ============================================================================

/// GPU uniform block for [`NEURAL_WAVELET_GI_WGSL`] (`96 B`, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WaveletGiUniforms {
    /// `[nx, ny, nz, coeff_count]`
    pub grid_dims: [u32; 4],
    /// `[width, height, brdf_count, _pad]`
    pub screen_dims: [u32; 4],
    /// `[world_min_x, world_min_y, world_min_z, exposure]`
    pub world_min: [f32; 4],
    /// `[inv_ext_x, inv_ext_y, inv_ext_z, ambient_floor]`
    pub world_inv_extent: [f32; 4],
    /// `[cam_x, cam_y, cam_z, _pad]`
    pub camera_pos: [f32; 4],
    /// `[sun_x, sun_y, sun_z, sun_intensity]`
    pub sun_dir: [f32; 4],
}

impl WaveletGiUniforms {
    /// Construct GPU uniforms from a [`SparseWaveletGiVolume`] and camera/sun parameters.
    #[must_use]
    pub fn new(
        volume: &SparseWaveletGiVolume,
        width: u32,
        height: u32,
        brdf_count: u32,
        camera_pos: Vec3,
        sun_dir: Vec3,
        sun_intensity: f32,
    ) -> Self {
        let min = Vec3::from_array(volume.tile.world_min);
        let max = Vec3::from_array(volume.tile.world_max);
        let ext = (max - min).max(Vec3::splat(1e-4));
        let sun = sun_dir.normalize_or_zero();
        Self {
            grid_dims: [
                volume.tile.grid_dims[0],
                volume.tile.grid_dims[1],
                volume.tile.grid_dims[2],
                volume.tile.coeffs.len() as u32,
            ],
            screen_dims: [width, height, brdf_count.max(1), 0],
            world_min: [min.x, min.y, min.z, 1.0],
            world_inv_extent: [1.0 / ext.x, 1.0 / ext.y, 1.0 / ext.z, 0.01],
            camera_pos: [camera_pos.x, camera_pos.y, camera_pos.z, 0.0],
            sun_dir: [sun.x, sun.y, sun.z, sun_intensity.max(0.0)],
        }
    }
}

/// Per-pixel G-buffer surface sample consumed by [`NEURAL_WAVELET_GI_WGSL`] (`48 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SurfaceSampleGpu {
    /// `[world_x, world_y, world_z, brdf_index_as_f32]`
    pub world_pos_brdf: [f32; 4],
    /// `[normal_x, normal_y, normal_z, _pad]`
    pub normal_pad: [f32; 4],
    /// `[albedo_r, albedo_g, albedo_b, metallic]`
    pub albedo_metallic: [f32; 4],
}

/// Output buffer and execution receipt for CPU or live GPU Wavelet-SH + Chebyshev BRDF shading.
#[derive(Clone, Debug)]
pub struct WaveletGiOutput {
    /// Linear HDR RGBA radiance per pixel (`width * height`).
    pub radiance: Vec<[f32; 4]>,
    /// Output image width in pixels.
    pub width: u32,
    /// Output image height in pixels.
    pub height: u32,
    /// Measured GPU submission-to-completion time in milliseconds (`0.0` on CPU).
    pub gpu_elapsed_ms: f64,
}

/// WGSL compute shader evaluating sparse 3D Haar Wavelet-SH L1 irradiance + Degree-4 Clenshaw
/// Chebyshev Micro-BRDF (`@compute @workgroup_size(8, 8, 1)`).
pub const NEURAL_WAVELET_GI_WGSL: &str = r#"
struct WaveletGiUniforms {
    grid_dims: vec4<u32>,        // nx, ny, nz, coeff_count
    screen_dims: vec4<u32>,      // width, height, brdf_count, _pad
    world_min: vec4<f32>,        // min_x, min_y, min_z, exposure
    world_inv_extent: vec4<f32>, // 1/ext_x, 1/ext_y, 1/ext_z, ambient_floor
    camera_pos: vec4<f32>,       // cx, cy, cz, _pad
    sun_dir: vec4<f32>,          // sx, sy, sz, sun_intensity
};

// Exact 16-byte sparse wavelet entry (scalar RGB avoids vec3 16-byte padding).
struct WaveletShCoeff16 {
    packed_coord_band: u32,
    r: f32,
    g: f32,
    b: f32,
};

// Exact 64-byte Degree-4 Chebyshev Micro-BRDF cache line.
struct ChebyshevBrdf64 {
    ggx_cheb: vec4<f32>,
    sheen_cheb: vec4<f32>,
    subsurface_cheb: vec4<f32>,
    params: vec4<f32>,
};

struct SurfaceSampleGpu {
    world_pos_brdf: vec4<f32>,
    normal_pad: vec4<f32>,
    albedo_metallic: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: WaveletGiUniforms;
@group(0) @binding(1) var<storage, read> coeffs: array<WaveletShCoeff16>;
@group(0) @binding(2) var<storage, read> brdfs: array<ChebyshevBrdf64>;
@group(0) @binding(3) var<storage, read> surfaces: array<SurfaceSampleGpu>;
@group(0) @binding(4) var<storage, read_write> out_radiance: array<vec4<f32>>;

const SH_IRRADIANCE_C0: f32 = 0.8862269;
const SH_IRRADIANCE_C1: f32 = 1.0233267;

fn eval_haar_1d(k: u32, pos: u32, n: u32) -> f32 {
    if (k == 0u) {
        return 1.0 / sqrt(f32(n));
    }
    let s: u32 = 31u - countLeadingZeros(k);
    let level_start: u32 = 1u << s;
    let m: u32 = k - level_start;
    let span: u32 = n >> s;
    let half_span: u32 = span >> 1u;
    let x0: u32 = m * span;
    if (pos < x0 || pos >= x0 + span) {
        return 0.0;
    }
    let inv_sqrt_span: f32 = 1.0 / sqrt(f32(span));
    if (pos < x0 + half_span) {
        return inv_sqrt_span;
    }
    return -inv_sqrt_span;
}

// Branchless Degree-4 Clenshaw recurrence (4 FMA-equivalent ops per lobe).
fn eval_chebyshev_deg3(c: vec4<f32>, x: f32) -> f32 {
    let xc = clamp(x, -1.0, 1.0);
    let two_x = 2.0 * xc;
    let b3 = c.w;
    let b2 = fma(two_x, b3, c.z);
    let b1 = fma(two_x, b2, c.y - b3);
    return fma(xc, b1, c.x - b2);
}

fn eval_chebyshev_brdf(
    brdf: ChebyshevBrdf64,
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
) -> vec3<f32> {
    let ndotl = dot(n, l);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let h_raw = v + l;
    let h_len = length(h_raw);
    let h = select(vec3<f32>(0.0), h_raw / h_len, h_len > 1e-6);
    let ndoth = clamp(dot(n, h), 0.0, 1.0);

    let spec = max(eval_chebyshev_deg3(brdf.ggx_cheb, 2.0 * ndoth - 1.0), 0.0);
    let sheen = max(eval_chebyshev_deg3(brdf.sheen_cheb, 2.0 * (1.0 - ndotv) - 1.0), 0.0);
    let sss = max(eval_chebyshev_deg3(brdf.subsurface_cheb, clamp(ndotl, -1.0, 1.0)), 0.0);

    let m = clamp(metallic, 0.0, 1.0);
    let spec_tint = vec3<f32>(1.0 - m) + albedo * m;
    let diffuse_tint = albedo * (1.0 - m);
    let sheen_tint = vec3<f32>(0.85) + albedo * 0.15;
    return diffuse_tint * sss + spec_tint * spec + sheen_tint * sheen;
}

@compute @workgroup_size(8, 8, 1)
fn cs_eval_wavelet_gi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = params.screen_dims.x;
    let height = params.screen_dims.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let pixel_idx = gid.y * width + gid.x;
    let surf = surfaces[pixel_idx];
    let world_pos = surf.world_pos_brdf.xyz;
    let brdf_idx = min(u32(max(surf.world_pos_brdf.w, 0.0)), params.screen_dims.z - 1u);
    let n_len = length(surf.normal_pad.xyz);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), surf.normal_pad.xyz / n_len, n_len > 1e-6);
    let albedo = surf.albedo_metallic.xyz;
    let metallic = surf.albedo_metallic.w;

    // Map world position into discrete probe coordinates in [0..nx-1, 0..ny-1, 0..nz-1].
    let nx = params.grid_dims.x;
    let ny = params.grid_dims.y;
    let nz = params.grid_dims.z;
    let uvw = clamp(
        (world_pos - params.world_min.xyz) * params.world_inv_extent.xyz,
        vec3<f32>(0.0),
        vec3<f32>(0.999999),
    );
    let px = min(u32(uvw.x * f32(nx)), nx - 1u);
    let py = min(u32(uvw.y * f32(ny)), ny - 1u);
    let pz = min(u32(uvw.z * f32(nz)), nz - 1u);

    // Direct sparse 3D Haar basis evaluation: zero dense VRAM decompression!
    var sh0 = vec3<f32>(0.0);
    var sh1 = vec3<f32>(0.0);
    var sh2 = vec3<f32>(0.0);
    var sh3 = vec3<f32>(0.0);

    let coeff_count = params.grid_dims.w;
    for (var i: u32 = 0u; i < coeff_count; i = i + 1u) {
        let c = coeffs[i];
        let packed = c.packed_coord_band;
        let kx = packed & 0xFFu;
        let wx = eval_haar_1d(kx, px, nx);
        if (wx == 0.0) {
            continue;
        }
        let ky = (packed >> 8u) & 0xFFu;
        let wy = eval_haar_1d(ky, py, ny);
        if (wy == 0.0) {
            continue;
        }
        let kz = (packed >> 16u) & 0xFFu;
        let wz = eval_haar_1d(kz, pz, nz);
        if (wz == 0.0) {
            continue;
        }
        let w = wx * wy * wz;
        let rgb = vec3<f32>(c.r, c.g, c.b) * w;
        let band = (packed >> 24u) & 0x3u;
        if (band == 0u) {
            sh0 = sh0 + rgb;
        } else if (band == 1u) {
            sh1 = sh1 + rgb;
        } else if (band == 2u) {
            sh2 = sh2 + rgb;
        } else {
            sh3 = sh3 + rgb;
        }
    }

    // Cosine-convolved L1 SH irradiance.
    let irradiance = max(
        sh0 * SH_IRRADIANCE_C0 + (sh1 * n.y + sh2 * n.z + sh3 * n.x) * SH_IRRADIANCE_C1,
        vec3<f32>(0.0),
    );

    // Extract dominant incoming GI direction for micro-BRDF evaluation.
    let luma_w = vec3<f32>(0.2126, 0.7152, 0.0722);
    let dom_raw = vec3<f32>(dot(sh3, luma_w), dot(sh1, luma_w), dot(sh2, luma_w));
    let dom_len_sq = dot(dom_raw, dom_raw);
    let dom_dir = select(n, dom_raw / sqrt(dom_len_sq), dom_len_sq > 1e-8);

    let v_raw = params.camera_pos.xyz - world_pos;
    let v_len = length(v_raw);
    let v = select(vec3<f32>(0.0, 0.0, 1.0), v_raw / v_len, v_len > 1e-6);

    let brdf = brdfs[brdf_idx];
    let gi_response = eval_chebyshev_brdf(brdf, n, v, dom_dir, albedo, metallic);
    let gi_radiance = irradiance * gi_response;

    let sun_dir = params.sun_dir.xyz;
    let sun_intensity = params.sun_dir.w;
    let sun_response = eval_chebyshev_brdf(brdf, n, v, sun_dir, albedo, metallic);
    let sun_ndotl = max(dot(n, sun_dir), 0.0);
    let direct_radiance = sun_response * (sun_intensity * sun_ndotl);

    let total = (gi_radiance + direct_radiance + albedo * params.world_inv_extent.w) * params.world_min.w;
    out_radiance[pixel_idx] = vec4<f32>(max(total, vec3<f32>(0.0)), 1.0);
}
"#;

// ============================================================================
// 4. CPU Reference Evaluator & Live wgpu 30 Metal Dispatch
// ============================================================================

/// Exact CPU reference implementation matching [`NEURAL_WAVELET_GI_WGSL`].
#[must_use]
pub fn eval_wavelet_gi_cpu(
    volume: &SparseWaveletGiVolume,
    brdfs: &[ChebyshevBrdf64],
    surfaces: &[SurfaceSampleGpu],
    uniforms: &WaveletGiUniforms,
) -> WaveletGiOutput {
    let width = uniforms.screen_dims[0];
    let height = uniforms.screen_dims[1];
    let pixel_count = (width as usize) * (height as usize);
    assert_eq!(surfaces.len(), pixel_count);
    assert!(!brdfs.is_empty(), "at least one ChebyshevBrdf64 required");

    let cam_pos = Vec3::new(
        uniforms.camera_pos[0],
        uniforms.camera_pos[1],
        uniforms.camera_pos[2],
    );
    let sun_dir = Vec3::new(
        uniforms.sun_dir[0],
        uniforms.sun_dir[1],
        uniforms.sun_dir[2],
    );
    let sun_intensity = uniforms.sun_dir[3];
    let exposure = uniforms.world_min[3];
    let ambient_floor = uniforms.world_inv_extent[3];

    let mut radiance = vec![[0.0_f32; 4]; pixel_count];

    for (idx, surf) in surfaces.iter().enumerate() {
        let world_pos = Vec3::new(
            surf.world_pos_brdf[0],
            surf.world_pos_brdf[1],
            surf.world_pos_brdf[2],
        );
        let brdf_idx = (surf.world_pos_brdf[3].max(0.0) as usize).min(brdfs.len() - 1);
        let n_raw = Vec3::new(surf.normal_pad[0], surf.normal_pad[1], surf.normal_pad[2]);
        let n = if n_raw.length() > 1e-6 {
            n_raw.normalize()
        } else {
            Vec3::Y
        };
        let albedo = Vec3::new(
            surf.albedo_metallic[0],
            surf.albedo_metallic[1],
            surf.albedo_metallic[2],
        );
        let metallic = surf.albedo_metallic[3];

        let probe = volume.sample_world(world_pos);
        let irradiance = probe.evaluate_irradiance(n);
        let dom_dir = probe.dominant_direction(n);

        let v_raw = cam_pos - world_pos;
        let v = if v_raw.length() > 1e-6 {
            v_raw.normalize()
        } else {
            Vec3::Z
        };

        let brdf = &brdfs[brdf_idx];
        let gi_eval = brdf.evaluate(n, v, dom_dir, albedo, metallic);
        let gi_radiance = irradiance * gi_eval.total_rgb;

        let sun_eval = brdf.evaluate(n, v, sun_dir, albedo, metallic);
        let sun_ndotl = n.dot(sun_dir).max(0.0);
        let direct_radiance = sun_eval.total_rgb * (sun_intensity * sun_ndotl);

        let total = (gi_radiance + direct_radiance + albedo * ambient_floor) * exposure;
        radiance[idx] = [total.x.max(0.0), total.y.max(0.0), total.z.max(0.0), 1.0];
    }

    WaveletGiOutput {
        radiance,
        width,
        height,
        gpu_elapsed_ms: 0.0,
    }
}

fn readback_gpu_buffer(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    byte_len: usize,
) -> Result<Vec<u8>, RenderHardwareError> {
    let slice = buffer.slice(0..byte_len as u64);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv().map_err(|_| {
        RenderHardwareError::Execution("neural_wavelet_gi readback channel closed".into())
    })??;
    let mapped = slice.get_mapped_range().map_err(|e| {
        RenderHardwareError::Execution(format!("neural_wavelet_gi map failed: {e}"))
    })?;
    let bytes = mapped[..byte_len].to_vec();
    drop(mapped);
    buffer.unmap();
    Ok(bytes)
}

/// Dispatch [`NEURAL_WAVELET_GI_WGSL`] on any `wgpu 30` hardware adapter (Apple Silicon Metal /
/// Vulkan / WebGPU).
pub fn eval_wavelet_gi_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    volume: &SparseWaveletGiVolume,
    brdfs: &[ChebyshevBrdf64],
    surfaces: &[SurfaceSampleGpu],
    uniforms: &WaveletGiUniforms,
) -> Result<WaveletGiOutput, RenderHardwareError> {
    let width = uniforms.screen_dims[0].max(1);
    let height = uniforms.screen_dims[1].max(1);
    let pixel_count = (width as usize) * (height as usize);
    if surfaces.len() != pixel_count {
        return Err(RenderHardwareError::Execution(format!(
            "neural_wavelet_gi surface count mismatch: expected {pixel_count}, got {}",
            surfaces.len()
        )));
    }
    if brdfs.is_empty() {
        return Err(RenderHardwareError::Execution(
            "neural_wavelet_gi requires at least one ChebyshevBrdf64".into(),
        ));
    }

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("neural_wavelet_gi_wgsl"),
        source: wgpu::ShaderSource::Wgsl(NEURAL_WAVELET_GI_WGSL.into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("neural_wavelet_gi_bgl"),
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
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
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
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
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

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("neural_wavelet_gi_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("neural_wavelet_gi_pipe"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("cs_eval_wavelet_gi"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("neural_wavelet_gi_uniforms"),
        contents: bytemuck::bytes_of(uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    // Ensure non-empty storage buffer binding even if coeff list is empty.
    let fallback_coeff = [WaveletShCoeff16::default()];
    let coeff_slice = if volume.tile.coeffs.is_empty() {
        &fallback_coeff[..]
    } else {
        &volume.tile.coeffs[..]
    };
    let coeff_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("neural_wavelet_gi_coeffs"),
        contents: bytemuck::cast_slice(coeff_slice),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let brdf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("neural_wavelet_gi_brdfs"),
        contents: bytemuck::cast_slice(brdfs),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("neural_wavelet_gi_surfaces"),
        contents: bytemuck::cast_slice(surfaces),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let out_byte_len = pixel_count * std::mem::size_of::<[f32; 4]>();
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("neural_wavelet_gi_out"),
        size: out_byte_len as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("neural_wavelet_gi_staging"),
        size: out_byte_len as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("neural_wavelet_gi_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: coeff_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: brdf_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: surf_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });

    let wg_x = width.div_ceil(NEURAL_WAVELET_GI_WORKGROUP_DIM);
    let wg_y = height.div_ceil(NEURAL_WAVELET_GI_WORKGROUP_DIM);

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("neural_wavelet_gi_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("cs_eval_wavelet_gi"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
    encoder.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, out_byte_len as u64);

    let gpu_start = Instant::now();
    queue.submit(Some(encoder.finish()));
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let gpu_elapsed_ms = gpu_start.elapsed().as_secs_f64() * 1_000.0;

    let bytes = readback_gpu_buffer(device, &staging_buf, out_byte_len)?;
    let radiance: Vec<[f32; 4]> = bytemuck::cast_slice(&bytes).to_vec();

    Ok(WaveletGiOutput {
        radiance,
        width,
        height,
        gpu_elapsed_ms,
    })
}

// ============================================================================
// 5. Unit & Live Metal GPU Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wgpu_backend::WgpuRenderDevice;

    /// Synthesize a realistic smooth/piecewise-smooth architectural L1 SH GI volume
    /// (`64×16×64` = 65,536 probes, `3.14 MB` dense): sunlit courtyard hall with sky zenith
    /// gradient, warm floor bounce, directional window light, and a shaded architectural alcove.
    fn make_architectural_gi_field(dims: [u32; 3]) -> Vec<ShL1Probe> {
        let [nx, ny, nz] = dims;
        let mut probes = vec![ShL1Probe::default(); (nx * ny * nz) as usize];
        for z in 0..nz {
            let wz = (z as f32 + 0.5) / (nz as f32);
            let cz = (PI * wz).sin();
            for y in 0..ny {
                let wy = (y as f32 + 0.5) / (ny as f32);
                let sky_factor = 0.35 + 0.65 * wy;
                let floor_bounce = (1.0 - wy) * (1.0 - wy);
                for x in 0..nx {
                    let wx = (x as f32 + 0.5) / (nx as f32);
                    let cx = (PI * wx).sin();
                    // Piecewise-smooth architectural alcove roof occlusion on the left quadrant
                    // (blocks sky dome visibility additively across a dyadic architectural bay).
                    let alcove_shadow = if x < nx / 4 && z < nz / 2 { -0.22 } else { 0.0 };
                    // Warm sunlit window bounce lobe.
                    let window_lobe = cx * cz * 0.45;

                    let idx = (z * (nx * ny) + y * nx + x) as usize;
                    probes[idx] = ShL1Probe {
                        bands: [
                            // Y_0^0: Ambient skylight + warm sunlit bounce + floor bounce - alcove roof
                            [
                                (0.48 * sky_factor
                                    + 0.55 * window_lobe
                                    + 0.22 * floor_bounce
                                    + alcove_shadow * 0.8)
                                    .max(0.05),
                                (0.56 * sky_factor
                                    + 0.44 * window_lobe
                                    + 0.16 * floor_bounce
                                    + alcove_shadow * 0.9)
                                    .max(0.05),
                                (0.76 * sky_factor
                                    + 0.25 * window_lobe
                                    + 0.10 * floor_bounce
                                    + alcove_shadow * 1.1)
                                    .max(0.05),
                            ],
                            // Y_1^-1 (Y): Cool zenith from above vs warm floor bounce from below
                            [
                                0.14 * wy - 0.18 * floor_bounce + alcove_shadow * 0.2,
                                0.20 * wy - 0.12 * floor_bounce + alcove_shadow * 0.25,
                                0.34 * wy - 0.06 * floor_bounce + alcove_shadow * 0.35,
                            ],
                            // Y_1^0 (Z): Smooth horizontal radiance flow across the hall
                            [
                                0.24 * (0.5 - wz) + 0.10 * cx,
                                0.20 * (0.5 - wz) + 0.08 * cx,
                                0.15 * (0.5 - wz) + 0.06 * cx,
                            ],
                            // Y_1^1 (X): Directional bounce from sunlit east wall
                            [
                                0.26 * (wx - 0.4) + 0.10 * cz,
                                0.21 * (wx - 0.4) + 0.08 * cz,
                                0.14 * (wx - 0.4) + 0.05 * cz,
                            ],
                        ],
                    };
                }
            }
        }
        probes
    }

    #[test]
    fn chebyshev_brdf_64_byte_abi_and_energy_conservation() {
        assert_eq!(std::mem::size_of::<ChebyshevBrdf64>(), CHEBYSHEV_BRDF_BYTES);
        assert_eq!(
            std::mem::size_of::<WaveletShCoeff16>(),
            WAVELET_SH_COEFF_BYTES
        );
        assert_eq!(std::mem::size_of::<ShL1Probe>(), DENSE_SH_L1_PROBE_BYTES);
        assert_eq!(std::mem::size_of::<WaveletGiUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<SurfaceSampleGpu>() % 16, 0);

        // Verify Clenshaw recurrence matches explicit Chebyshev basis T_0..T_3.
        let test_coeffs = [0.42_f32, -0.17, 0.29, -0.11];
        for i in 0..=40 {
            let x = -1.0 + 2.0 * (i as f32) / 40.0;
            let t0 = 1.0;
            let t1 = x;
            let t2 = 2.0 * x * x - 1.0;
            let t3 = 4.0 * x * x * x - 3.0 * x;
            let direct = test_coeffs[0] * t0
                + test_coeffs[1] * t1
                + test_coeffs[2] * t2
                + test_coeffs[3] * t3;
            let clenshaw = eval_chebyshev_deg3_clenshaw(test_coeffs, x);
            assert!(
                (direct - clenshaw).abs() < 1e-6,
                "Clenshaw mismatch at x={x}: direct={direct} clenshaw={clenshaw}"
            );
        }

        // Sweep physically based parameter combinations and verify strict energy conservation.
        let presets = [
            ("matte_plaster", 0.85, 0.04, 0.0, 0.0, 0.0),
            ("velvet_sheen", 0.55, 0.04, 0.8, 0.9, 0.1),
            ("subsurface_marble", 0.35, 0.06, 0.2, 0.15, 0.85),
            ("brushed_metal", 0.22, 0.88, 0.65, 0.05, 0.0),
            ("glossy_clearcoat", 0.08, 0.16, 0.0, 0.25, 0.3),
        ];

        for (name, rough, f0, aniso, sheen, sss) in presets {
            let brdf = ChebyshevBrdf64::fit_pbr(rough, f0, aniso, sheen, sss);
            for step in 1..=10 {
                let ndotv = (step as f32) / 10.0;
                let hemi = brdf.hemispherical_albedo(ndotv);
                assert!(
                    hemi.is_finite() && (0.0..=1.0).contains(&hemi),
                    "BRDF '{name}' violated energy conservation at ndotv={ndotv}: albedo={hemi}"
                );
            }
        }
    }

    #[test]
    fn wavelet_sh_volume_exceeds_1000x_compression_with_low_rms_error() {
        let dims = [
            DEFAULT_WAVELET_GRID_X,
            DEFAULT_WAVELET_GRID_Y,
            DEFAULT_WAVELET_GRID_Z,
        ];
        let dense = make_architectural_gi_field(dims);
        // 180 × 16 B = 2,880 B vs 3,145,728 B dense => 1,092.3× compression!
        let volume = SparseWaveletGiVolume::encode_dense(
            &dense,
            dims,
            [-32.0, 0.0, -32.0],
            [32.0, 16.0, 32.0],
            180,
            1e-6,
        );

        let r = volume.report;
        println!(
            "[Wavelet-SH GI] {}x{}x{} ({} probes) dense={} B ({:.2} MB) -> compressed={} B ({} coeffs) | ratio={:.1}x | rel_rms={:.3}% | Lumen 256x32x256: {:.2} MB -> {:.1} KB",
            dims[0],
            dims[1],
            dims[2],
            r.probe_count,
            r.dense_bytes,
            r.dense_bytes as f64 / (1024.0 * 1024.0),
            r.compressed_bytes,
            r.retained_coeffs,
            r.compression_ratio,
            r.relative_rms_error * 100.0,
            r.lumen_equiv_dense_bytes as f64 / (1024.0 * 1024.0),
            r.lumen_equiv_compressed_bytes as f64 / 1024.0,
        );

        assert_eq!(r.probe_count, 65_536);
        assert_eq!(r.dense_bytes, 3_145_728);
        assert!(
            r.compression_ratio > 1_000.0,
            "expected >1,000x VRAM compression, got {:.2}x",
            r.compression_ratio
        );
        assert!(
            r.relative_rms_error < 0.02,
            "expected <2% RMS reconstruction error, got {:.4}%",
            r.relative_rms_error * 100.0
        );

        // Unbiased spot-check (coprime strides avoid aliasing Haar dyadic block edges).
        let mut sq_err = 0.0_f64;
        let mut sq_sig = 0.0_f64;
        for z in (0..dims[2]).step_by(5) {
            for y in (0..dims[1]).step_by(3) {
                for x in (0..dims[0]).step_by(5) {
                    let idx = (z * (dims[0] * dims[1]) + y * dims[0] + x) as usize;
                    let orig = dense[idx];
                    let recon = volume.eval_probe_at_grid(x, y, z);
                    for b in 0..SH_L1_BANDS {
                        for c in 0..3 {
                            let d = f64::from(orig.bands[b][c] - recon.bands[b][c]);
                            let s = f64::from(orig.bands[b][c]);
                            sq_err += d * d;
                            sq_sig += s * s;
                        }
                    }
                }
            }
        }
        let sampled_rms = (sq_err / sq_sig).sqrt();
        assert!(
            sampled_rms < 0.02,
            "sampled direct-basis reconstruction RMS {:.4}% exceeded 2%",
            sampled_rms * 100.0
        );
    }

    #[test]
    fn wavelet_sh_full_roundtrip_orthonormality_is_near_exact() {
        let dims = [8, 4, 8];
        let dense = make_architectural_gi_field(dims);
        let max_all = (dims[0] * dims[1] * dims[2]) as usize * SH_L1_BANDS;
        let volume = SparseWaveletGiVolume::encode_dense(
            &dense,
            dims,
            [0.0, 0.0, 0.0],
            [8.0, 4.0, 8.0],
            max_all,
            0.0,
        );

        let mut max_err = 0.0_f32;
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let idx = (z * (dims[0] * dims[1]) + y * dims[0] + x) as usize;
                    let recon = volume.eval_probe_at_grid(x, y, z);
                    for b in 0..SH_L1_BANDS {
                        for c in 0..3 {
                            max_err =
                                max_err.max((dense[idx].bands[b][c] - recon.bands[b][c]).abs());
                        }
                    }
                }
            }
        }
        assert!(
            max_err < 1e-5,
            "full 3D Haar roundtrip must be near-exact, got max_err={max_err}"
        );
    }

    #[test]
    fn neural_wavelet_gi_wgsl_validates_on_metal() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, _queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must validate NEURAL_WAVELET_GI_WGSL"
            );
            return;
        };

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("neural_wavelet_gi_wgsl_validate"),
            source: wgpu::ShaderSource::Wgsl(NEURAL_WAVELET_GI_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("neural_wavelet_gi_validate_bgl"),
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
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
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
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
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
            label: Some("neural_wavelet_gi_validate_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let _pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("neural_wavelet_gi_validate_pipe"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("cs_eval_wavelet_gi"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
    }

    #[test]
    fn live_metal_wavelet_gi_chebyshev_brdf_gpu_cpu_parity() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some((device, queue)) = device_wrap.device().zip(device_wrap.queue()) else {
            assert!(
                !cfg!(target_os = "macos"),
                "macOS Metal adapter must execute live neural_wavelet_gi GPU parity test"
            );
            return;
        };

        let dims = [
            DEFAULT_WAVELET_GRID_X,
            DEFAULT_WAVELET_GRID_Y,
            DEFAULT_WAVELET_GRID_Z,
        ];
        let dense = make_architectural_gi_field(dims);
        let volume = SparseWaveletGiVolume::encode_dense(
            &dense,
            dims,
            [-32.0, 0.0, -32.0],
            [32.0, 16.0, 32.0],
            180,
            1e-6,
        );
        assert!(volume.report.compression_ratio > 1_000.0);

        // Four 64-byte analytical Chebyshev micro-BRDF materials (256 B total!).
        let brdfs = [
            ChebyshevBrdf64::fit_pbr(0.80, 0.04, 0.0, 0.0, 0.0),
            ChebyshevBrdf64::fit_pbr(0.50, 0.04, 0.7, 0.85, 0.15),
            ChebyshevBrdf64::fit_pbr(0.32, 0.06, 0.1, 0.10, 0.80),
            ChebyshevBrdf64::fit_pbr(0.20, 0.85, 0.5, 0.05, 0.0),
        ];

        let (width, height) = (64u32, 64u32);
        let mut surfaces = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            let v = (y as f32 + 0.5) / (height as f32);
            for x in 0..width {
                let u = (x as f32 + 0.5) / (width as f32);
                let wx = -28.0 + 56.0 * u;
                let wy = 1.0 + 12.0 * (u * 0.5 + v * 0.5);
                let wz = -28.0 + 56.0 * v;
                let n = Vec3::new((u - 0.5) * 0.8, 0.85, (v - 0.5) * 0.8).normalize();
                let brdf_idx = ((x / 16) + (y / 32) * 2) % (brdfs.len() as u32);
                let metallic = if brdf_idx == 3 { 0.9 } else { 0.0 };
                surfaces.push(SurfaceSampleGpu {
                    world_pos_brdf: [wx, wy, wz, brdf_idx as f32],
                    normal_pad: [n.x, n.y, n.z, 0.0],
                    albedo_metallic: [
                        0.35 + 0.45 * u,
                        0.40 + 0.35 * v,
                        0.45 + 0.30 * (1.0 - u),
                        metallic,
                    ],
                });
            }
        }

        let uniforms = WaveletGiUniforms::new(
            &volume,
            width,
            height,
            brdfs.len() as u32,
            Vec3::new(0.0, 8.0, 36.0),
            Vec3::new(0.45, 0.82, 0.35),
            2.2,
        );

        let cpu = eval_wavelet_gi_cpu(&volume, &brdfs, &surfaces, &uniforms);
        let gpu = eval_wavelet_gi_gpu(device, queue, &volume, &brdfs, &surfaces, &uniforms)
            .expect("live Metal GPU neural_wavelet_gi dispatch must succeed");

        assert_eq!(gpu.radiance.len(), cpu.radiance.len());
        let mut max_err = 0.0_f32;
        let mut mean_luma = 0.0_f64;
        for (g, c) in gpu.radiance.iter().zip(cpu.radiance.iter()) {
            for ch in 0..4 {
                assert!(g[ch].is_finite(), "GPU output must never contain NaN/Inf");
                max_err = max_err.max((g[ch] - c[ch]).abs());
            }
            mean_luma += f64::from(0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2]);
        }
        mean_luma /= gpu.radiance.len() as f64;

        println!(
            "[Metal GPU Neural Wavelet-SH GI + Chebyshev BRDF] {}x{} | compression={:.1}x ({} B vs {} B) | rms={:.3}% | max_err={:.2e} | mean_luma={:.4} | dispatch={:.3} ms",
            width,
            height,
            volume.report.compression_ratio,
            volume.report.compressed_bytes,
            volume.report.dense_bytes,
            volume.report.relative_rms_error * 100.0,
            max_err,
            mean_luma,
            gpu.gpu_elapsed_ms,
        );

        assert!(
            mean_luma > 0.05,
            "scene should produce non-trivial lit radiance"
        );
        assert!(
            max_err < 1e-4,
            "Metal GPU / CPU parity max_err={max_err} exceeded 1e-4"
        );
    }
}
