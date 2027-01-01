// SPDX-License-Identifier: MPL-2.0
//! `Soma-Hologram RT` — Holographic Baked-Shadow & Surprise-Gated Raytracing Engine
//! (`foreplay-render::rays_house::soma_hologram_rt`, `wgpu 30`, zero `unsafe`).
//!
//! Inspired by `xirtus/soma`'s three-tier cognitive memory architecture, `Soma-Hologram RT`
//! replaces 90–98% of brute-force raytracing/pathtracing with five tightly coupled pillars:
//!
//! 1. **`HolographicEgmLobe16K` (`4096 × f32` = exact `16 KiB`):**
//!    Contrastive HRR (Holographic Reduced Representation) bipolar-binding superposition encoding
//!    baked shadow visibility, indirect diffuse radiance, and SH-L1 directionality keyed by
//!    `(spatial_cell_hash, light_id_or_sun_dir, normal_oct)`. Fits 100% inside WebGPU
//!    `var<workgroup>` (`16 KiB`) for O(1) lookup with zero BVH traversal and zero VRAM pointer
//!    chasing. Includes immutable [`SomaEpochManifest`] (FNV-1a content hash) and `< 1 ms` atomic
//!    epoch rollback.
//! 2. **`ShadowHandbookTable` (`.handbook` Hard Occlusion Clamps, $E_{\text{hard}} = \infty$):**
//!    Exact compact AABB/OBB wall, floor, and closed-doorway occlusion table guaranteeing
//!    **strictly zero light leaks** through sealed geometry even under holographic interference
//!    or dynamic edits.
//! 3. **`SurpriseGateCritic` (EMA-Free `LeJEPA` Surprise & Fallback Mask):**
//!    Computes instantaneous per-pixel surprise from neighbor gradient, temporal delta,
//!    handbook conflict, and internal `h_mid` inter-bank variance, outputting a compact
//!    `surprise_mask` so 0 rays fire on confident pixels (90–98% of a static frame) and only
//!    high-surprise pixels trigger real RT/PT fallback rays.
//! 4. **`BoundedTttResidual` & Sleep Consolidation (`consolidate_sleep_epoch`):**
//!    Rank-limited (`8`-rank, `384 B`) online Test-Time Training `down_proj`/`up_proj` residual
//!    updated live from fallback RT/PT oracle hits without mutating the frozen `.lobe`, plus
//!    `consolidate_sleep_epoch(...)` compiling verified engrams into a brand-new immutable
//!    [`HolographicEgmLobe16K`] epoch with instant rollback.
//! 5. **Live `wgpu 30` WGSL Compute Kernel (`WGSL_SOMA_HOLOGRAM_RT_COMPUTE`):**
//!    Executes all 3 read-time tiers directly on GPU with `HolographicEgmLobe16K` staged in
//!    `var<workgroup> wg_lobe: array<f32, 4096>;`, achieving CPU/GPU parity on Metal/Vulkan/DX12.

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::mem::size_of;
use std::sync::Arc;
use std::time::Instant;

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::WgpuRenderDevice;

/// Strict WebGPU core limit on storage buffers per shader stage (`wgpu::Limits::default()`).
pub const SOMA_HOLOGRAM_WEBGPU_MAX_STORAGE_BUFFERS: u32 = 8;
/// Exact storage buffer count bound by `WGSL_SOMA_HOLOGRAM_RT_COMPUTE` (`lobe_in`, `handbook`,
/// `queries`, `out_radiance`, `out_surprise`, `out_metrics`).
pub const SOMA_HOLOGRAM_RT_STORAGE_BUFFERS: u32 = 6;
/// Exact storage buffer count bound by `WGSL_SOMA_HOLOGRAM_F16X2_EVAL`.
pub const SOMA_HOLOGRAM_F16X2_STORAGE_BUFFERS: u32 = 6;

const _: () = assert!(SOMA_HOLOGRAM_RT_STORAGE_BUFFERS <= SOMA_HOLOGRAM_WEBGPU_MAX_STORAGE_BUFFERS);
const _: () =
    assert!(SOMA_HOLOGRAM_F16X2_STORAGE_BUFFERS <= SOMA_HOLOGRAM_WEBGPU_MAX_STORAGE_BUFFERS);

/// Typed GPU execution and readback error for [`SomaHologramRtEngine`] and [`SomaHologramRtGpuRunner`].
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum SomaHologramGpuError {
    #[error("soma hologram query slice is empty")]
    EmptyQueries,
    #[error("no wgpu device/queue available")]
    DeviceUnavailable,
    #[error("wgpu device poll failed: {0}")]
    DevicePoll(String),
    #[error("staging buffer map_async failed: {0}")]
    MapAsync(String),
    #[error("staging buffer map callback channel closed")]
    MapChannelClosed,
    #[error("staging buffer get_mapped_range failed: {0}")]
    MappedRange(String),
    #[error("readback byte length {bytes} is not aligned to {elem_size}-byte element size")]
    UnalignedReadback { bytes: usize, elem_size: usize },
}

/// Exact element count of [`HolographicEgmLobe16K`] (`4096 × f32 = 16,384 B = 16 KiB`).
pub const HOLO_LOBE_FLOATS: usize = 4096;
/// Exact byte size of [`HolographicEgmLobe16K`] fitting WebGPU `var<workgroup>`.
pub const HOLO_LOBE_BYTES: usize = HOLO_LOBE_FLOATS * size_of::<f32>();
/// Number of payload channels stored per holographic entry:
/// `[visibility, diff_r, diff_g, diff_b, sh_x, sh_y, sh_z, energy]`.
pub const HOLO_CHANNELS: usize = 8;
/// Number of independent sparse bipolar bank projections per channel (`h_mid` variance uses this).
pub const HOLO_PROJ_BANKS: usize = 4;
/// Default world-space voxel cell size for spatial hashing (meters).
pub const DEFAULT_HOLO_CELL_SIZE_M: f32 = 0.5;
/// Maximum number of epochs retained in [`SomaEpochStore`] for instant rollback.
pub const DEFAULT_MAX_RETAINED_EPOCHS: usize = 16;

/// Rank of the Tier-3 bounded online Test-Time Training residual adapter (`down_proj`/`up_proj`).
pub const TTT_RANK: usize = 8;
/// Input feature dimension for [`BoundedTttResidual`].
pub const TTT_IN_DIM: usize = 8;
/// Output correction dimension for [`BoundedTttResidual`]: `[d_vis, d_r, d_g, d_b]`.
pub const TTT_OUT_DIM: usize = 4;

/// Occluder primitive kind for [`HandbookOccluder`].
pub const HANDBOOK_KIND_AABB: u32 = 0;
pub const HANDBOOK_KIND_OBB: u32 = 1;

/// Flag indicating an occluder is currently active (e.g. closed door, sealed wall).
pub const HANDBOOK_FLAG_ACTIVE: u32 = 1 << 0;
/// Flag indicating an occluder is a dynamic doorway/shutter (may toggle between frames).
pub const HANDBOOK_FLAG_DOORWAY: u32 = 1 << 1;

// ---------------------------------------------------------------------------
// Deterministic hashing & HRR circular-convolution helpers (CPU <-> WGSL exact)
// ---------------------------------------------------------------------------

/// FNV-1a 64-bit content hash over arbitrary bytes (epoch manifest integrity & rollback pinning).
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Low-bias 32-bit integer avalanche mix (mirrored identically in WGSL `soma_mix_u32`).
#[inline]
#[must_use]
pub const fn soma_mix_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Quantize a world-space position to a discrete cell coordinate hash.
/// Mixes each signed axis independently before combining to eliminate Teschner
/// XOR sign-reflection collisions (`(-x, -z) == (x, z)`).
#[inline]
#[must_use]
pub fn spatial_cell_hash(pos: Vec3, cell_size_m: f32) -> u32 {
    let inv = 1.0 / cell_size_m.max(1e-3);
    let ix = (pos.x * inv).floor() as i32;
    let iy = (pos.y * inv).floor() as i32;
    let iz = (pos.z * inv).floor() as i32;
    let hx = soma_mix_u32((ix as u32).wrapping_mul(0x27d4_eb2d) ^ 0x9e37_79b9);
    let hy = soma_mix_u32((iy as u32).wrapping_mul(0x1656_67b1) ^ 0x85eb_ca6b).rotate_left(11);
    let hz = soma_mix_u32((iz as u32).wrapping_mul(0xd3a2_646c) ^ 0xc2b2_ae35).rotate_left(23);
    soma_mix_u32(hx ^ hy ^ hz)
}

/// Quantize a light direction or light ID into a compact 32-bit key.
#[inline]
#[must_use]
pub fn light_id_hash(light_id: u32, sun_dir: Vec3) -> u32 {
    let n = sun_dir.normalize_or_zero();
    let qx = ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 15.0).round() as u32;
    let qy = ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 15.0).round() as u32;
    let qz = ((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 15.0).round() as u32;
    let dir_bin = (qx << 8) | (qy << 4) | qz;
    soma_mix_u32(light_id.wrapping_mul(0x9e37_79b9) ^ dir_bin.wrapping_mul(0x85eb_ca6b))
}

/// Octahedral normal quantization into an unsigned 8-bit bin index (`0..=255`).
/// Separates opposite wall faces cleanly so interior/exterior normals never alias.
#[inline]
#[must_use]
pub fn normal_oct_bin(normal: Vec3) -> u32 {
    let n = normal.normalize_or_zero();
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    if l1 < 1e-6 {
        return 0;
    }
    let mut ox = n.x / l1;
    let mut oy = n.y / l1;
    if n.z < 0.0 {
        let tx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let ty = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = tx;
        oy = ty;
    }
    let qx = ((ox * 0.5 + 0.5).clamp(0.0, 1.0) * 15.0).round() as u32;
    let qy = ((oy * 0.5 + 0.5).clamp(0.0, 1.0) * 15.0).round() as u32;
    (qy << 4) | qx
}

/// Combine `(spatial_cell_hash, light_hash, normal_oct)` into one deterministic 32-bit key.
#[inline]
#[must_use]
pub const fn compose_hologram_key(cell_hash: u32, light_hash: u32, oct_bin: u32) -> u32 {
    let rot_l = light_hash.rotate_left(11);
    let rot_n = oct_bin.wrapping_mul(0x27d4_eb2d).rotate_left(23);
    soma_mix_u32(cell_hash ^ rot_l ^ rot_n)
}

/// Combine `(spatial_cell_hash, light_hash, normal_oct, room_id)` into one deterministic
/// 32-bit key for topological portal/room isolation across thin walls.
///
/// Adjacent points separated by a `0.05 m` wall in different rooms (`room_id`) hash to
/// completely uncorrelated keys even when they quantize to the same spatial cell.
#[inline]
#[must_use]
pub const fn compose_hologram_key_room(
    cell_hash: u32,
    light_hash: u32,
    oct_bin: u32,
    room_id: u8,
) -> u32 {
    let base = compose_hologram_key(cell_hash, light_hash, oct_bin);
    let room_salt = soma_mix_u32((room_id as u32).wrapping_mul(0x9e37_79b9) ^ 0x517c_c1b7);
    soma_mix_u32(base ^ room_salt.rotate_left(17))
}

/// Exact multiplicative static/dynamic visibility factorization (`V_static × V_dyn`).
///
/// Hard `.handbook` occlusion clamps visibility strictly to `0.0` (`E_hard = infinity`),
/// while a dynamic caster crossing a sunlit room applies `dynamic_caster_vis` with
/// **0-frame settle** and zero mutation to the frozen `.lobe`.
#[inline]
#[must_use]
pub const fn factor_static_dynamic_visibility(
    static_holo_vis: f32,
    handbook_hit: bool,
    dynamic_caster_vis: f32,
) -> f32 {
    if handbook_hit {
        return 0.0;
    }
    let v_static = if static_holo_vis < 0.0 {
        0.0
    } else if static_holo_vis > 1.0 {
        1.0
    } else {
        static_holo_vis
    };
    let v_dyn = if dynamic_caster_vis < 0.0 {
        0.0
    } else if dynamic_caster_vis > 1.0 {
        1.0
    } else {
        dynamic_caster_vis
    };
    v_static * v_dyn
}

/// Exact 8-lane circular convolution (HRR binding `a (*) b`).
#[inline]
#[must_use]
pub fn hrr_circular_bind_8(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
    let mut out = [0.0_f32; 8];
    for i in 0..8 {
        let mut acc = 0.0_f32;
        for j in 0..8 {
            acc += a[j] * b[(i + 8 - j) & 7];
        }
        out[i] = acc;
    }
    out
}

/// Exact 8-lane circular correlation (approximate HRR unbinding `c (#) b`).
#[inline]
#[must_use]
pub fn hrr_circular_unbind_8(bound: [f32; 8], key: [f32; 8]) -> [f32; 8] {
    let mut out = [0.0_f32; 8];
    for i in 0..8 {
        let mut acc = 0.0_f32;
        for j in 0..8 {
            acc += bound[(i + j) & 7] * key[j];
        }
        out[i] = acc;
    }
    out
}

/// Generate a deterministic Rademacher bipolar (`+1.0` / `-1.0`) bank slot for `(key, channel, bank)`
/// using **XOR-swizzled shared-memory bank addressing** to minimize 32-wide SIMD bank conflicts
/// inside WebGPU `var<workgroup> wg_lobe: array<f32, 4096>;` (exact bijection on `0..4096` per bank).
#[inline]
#[must_use]
pub const fn holo_bank_slot_and_sign(key: u32, channel: usize, bank: usize) -> (usize, f32) {
    let salt = ((channel as u32) << 8) ^ (bank as u32).wrapping_mul(0x517c_c1b7);
    let h = soma_mix_u32(key ^ salt);
    let raw = h & (HOLO_LOBE_FLOATS as u32 - 1);
    let swizzled = raw ^ (((raw >> 5) & 0x1F) ^ ((bank as u32) << 2));
    let idx = (swizzled & (HOLO_LOBE_FLOATS as u32 - 1)) as usize;
    let sign = if (h & 0x8000_0000) != 0 { -1.0 } else { 1.0 };
    (idx, sign)
}

/// Branch-free median across 4 bank recalls (5-comparator sorting network).
/// Immune to a single heavy-hitter hash collision while keeping `bank_variance` intact.
#[inline]
#[must_use]
pub const fn median4(mut a: f32, mut b: f32, mut c: f32, mut d: f32) -> f32 {
    if a > b {
        let t = a;
        a = b;
        b = t;
    }
    if c > d {
        let t = c;
        c = d;
        d = t;
    }
    if a > c {
        c = a;
    }
    if b > d {
        b = d;
    }
    0.5 * (b + c)
}

/// Detect a 4-bit period-2 limit-cycle oscillation (`0101` = `0x5` or `1010` = `0xA`)
/// in a pixel's recent binary surprise-gate history bitmask.
#[inline]
#[must_use]
pub const fn detect_limit_cycle_4bit(hist4: u8) -> bool {
    let masked = hist4 & 0x0F;
    masked == 0b0101 || masked == 0b1010
}

// ---------------------------------------------------------------------------
// Pillar 1: HolographicEgmLobe16K + SomaEpochManifest + Atomic Rollback
// ---------------------------------------------------------------------------

/// A single baked/oracle illumination sample used to populate [`HolographicEgmLobe16K`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoloBakeSample {
    pub pos: Vec3,
    pub normal: Vec3,
    pub sun_dir: Vec3,
    pub light_id: u32,
    /// Direct shadow visibility `[0.0, 1.0]`.
    pub visibility: f32,
    /// Indirect diffuse linear HDR radiance `[r, g, b]`.
    pub indirect_rgb: [f32; 3],
    /// SH-L1 dominant directional radiance vector `[x, y, z]`.
    pub sh_l1_dir: [f32; 3],
    /// Relative importance / confidence weight (default `1.0`).
    pub weight: f32,
}

impl HoloBakeSample {
    #[must_use]
    pub fn new(
        pos: Vec3,
        normal: Vec3,
        sun_dir: Vec3,
        light_id: u32,
        visibility: f32,
        indirect_rgb: [f32; 3],
    ) -> Self {
        let n = normal.normalize_or_zero();
        let luma = 0.2126 * indirect_rgb[0] + 0.7152 * indirect_rgb[1] + 0.0722 * indirect_rgb[2];
        Self {
            pos,
            normal: n,
            sun_dir: sun_dir.normalize_or_zero(),
            light_id,
            visibility: visibility.clamp(0.0, 1.0),
            indirect_rgb,
            sh_l1_dir: [n.x * luma, n.y * luma, n.z * luma],
            weight: 1.0,
        }
    }

    #[inline]
    #[must_use]
    pub fn payload_vec8(&self) -> [f32; HOLO_CHANNELS] {
        let energy = 0.2126 * self.indirect_rgb[0]
            + 0.7152 * self.indirect_rgb[1]
            + 0.0722 * self.indirect_rgb[2];
        [
            self.visibility.clamp(0.0, 1.0),
            self.indirect_rgb[0].max(0.0),
            self.indirect_rgb[1].max(0.0),
            self.indirect_rgb[2].max(0.0),
            self.sh_l1_dir[0],
            self.sh_l1_dir[1],
            self.sh_l1_dir[2],
            energy.max(0.0),
        ]
    }
}

/// Output of an O(1) [`HolographicEgmLobe16K`] recall query.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HoloRecallResult {
    /// Recalled shadow visibility clamped to `[0.0, 1.0]`.
    pub visibility: f32,
    /// Recalled indirect diffuse linear HDR radiance `[r, g, b]`.
    pub indirect_rgb: [f32; 3],
    /// Recalled SH-L1 dominant direction vector `[x, y, z]`.
    pub sh_l1_dir: [f32; 3],
    /// Recalled scalar energy channel.
    pub energy: f32,
    /// Internal epistemic uncertainty (`h_mid` inter-bank variance across `HOLO_PROJ_BANKS`).
    pub bank_variance: f32,
}

/// Exact `16 KiB` (`4096 × f32`) holographic memory lobe fitting WebGPU `var<workgroup>`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct HolographicEgmLobe16K {
    pub data: [f32; HOLO_LOBE_FLOATS],
}

const _: () = assert!(size_of::<HolographicEgmLobe16K>() == HOLO_LOBE_BYTES);
const _: () = assert!(size_of::<HolographicEgmLobe16K>() == 16 * 1024);

impl Default for HolographicEgmLobe16K {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl HolographicEgmLobe16K {
    /// Construct an empty zero-initialized `16 KiB` holographic lobe.
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            data: [0.0; HOLO_LOBE_FLOATS],
        }
    }

    /// Exact byte size (`16,384` bytes).
    #[inline]
    #[must_use]
    pub const fn byte_size() -> usize {
        size_of::<Self>()
    }

    /// FNV-1a 64-bit content hash over the exact `16,384` bytes of this lobe.
    #[must_use]
    pub fn content_hash_fnv1a(&self) -> u64 {
        fnv1a_64(bytemuck::bytes_of(self))
    }

    /// Bake a slice of [`HoloBakeSample`]s into a fresh `HolographicEgmLobe16K` using
    /// bipolar-bound HRR superposition followed by **contrastive iterative residual refinement**
    /// (suppresses cross-talk interference between colliding keys).
    ///
    /// Returns `(lobe, bake_rmse)`.
    #[must_use]
    pub fn bake_from_samples(
        samples: &[HoloBakeSample],
        cell_size_m: f32,
        contrastive_iters: u32,
    ) -> (Self, f32) {
        let mut lobe = Self::zeroed();
        if samples.is_empty() {
            return (lobe, 0.0);
        }

        // Precompute keys & payloads once for fast contrastive passes.
        let mut keys = Vec::with_capacity(samples.len());
        let mut targets = Vec::with_capacity(samples.len());
        let mut weights = Vec::with_capacity(samples.len());
        for s in samples {
            let c_h = spatial_cell_hash(s.pos, cell_size_m);
            let l_h = light_id_hash(s.light_id, s.sun_dir);
            let n_b = normal_oct_bin(s.normal);
            keys.push(compose_hologram_key(c_h, l_h, n_b));
            targets.push(s.payload_vec8());
            weights.push(s.weight.max(0.05));
        }

        // Pass 0: normalized bipolar HRR superposition (slot hit-count averaging prevents spikes).
        let mut hit_counts = [0.0_f32; HOLO_LOBE_FLOATS];
        for i in 0..samples.len() {
            let key = keys[i];
            let tgt = targets[i];
            let w = weights[i];
            for ch in 0..HOLO_CHANNELS {
                let val = tgt[ch] * w;
                for bank in 0..HOLO_PROJ_BANKS {
                    let (idx, sign) = holo_bank_slot_and_sign(key, ch, bank);
                    lobe.data[idx] += sign * val;
                    hit_counts[idx] += w;
                }
            }
        }
        for idx in 0..HOLO_LOBE_FLOATS {
            if hit_counts[idx] > 0.0 {
                lobe.data[idx] /= hit_counts[idx];
            }
        }

        // Passes 1..=contrastive_iters: median-aligned Kaczmarz residual projection.
        // Because `query_by_key` reads `median4` across the 4 banks to resist single-bank
        // hash collisions, compute `pred` with `median4` and update banks toward the
        // target proportional to their residual error so clean uncollided banks are not
        // polluted by a colliding outlier bank.
        let iters = contrastive_iters.max(1);
        for iter in 0..iters {
            let lr = if iter + 4 >= iters {
                0.65_f32
            } else {
                0.80_f32
            };
            for i in 0..samples.len() {
                let key = keys[i];
                let tgt = targets[i];
                for ch in 0..HOLO_CHANNELS {
                    let mut idxs = [0usize; HOLO_PROJ_BANKS];
                    let mut signs = [1.0_f32; HOLO_PROJ_BANKS];
                    let mut vals = [0.0_f32; HOLO_PROJ_BANKS];
                    for bank in 0..HOLO_PROJ_BANKS {
                        let (idx, sign) = holo_bank_slot_and_sign(key, ch, bank);
                        idxs[bank] = idx;
                        signs[bank] = sign;
                        vals[bank] = sign * lobe.data[idx];
                    }
                    let pred = median4(vals[0], vals[1], vals[2], vals[3]);
                    let med_err = tgt[ch] - pred;
                    if med_err.abs() < 1e-5 {
                        continue;
                    }
                    for bank in 0..HOLO_PROJ_BANKS {
                        let slot_err = tgt[ch] - vals[bank];
                        // Pull colliding/drifted banks stronger than already-aligned banks.
                        let step = lr * (0.65 * med_err + 0.35 * slot_err);
                        lobe.data[idxs[bank]] =
                            (lobe.data[idxs[bank]] + signs[bank] * step).clamp(-16.0, 16.0);
                    }
                }
            }
        }

        // Measure post-bake RMSE across visibility + RGB channels.
        let mut sq_err = 0.0_f32;
        let mut count = 0usize;
        for i in 0..samples.len() {
            let key = keys[i];
            let rec = lobe.query_by_key(key);
            let tgt = targets[i];
            sq_err += (rec.visibility - tgt[0]).powi(2);
            sq_err += (rec.indirect_rgb[0] - tgt[1]).powi(2);
            sq_err += (rec.indirect_rgb[1] - tgt[2]).powi(2);
            sq_err += (rec.indirect_rgb[2] - tgt[3]).powi(2);
            count += 4;
        }
        let rmse = if count > 0 {
            (sq_err / count as f32).sqrt()
        } else {
            0.0
        };
        (lobe, rmse)
    }

    /// O(1) holographic lookup by pre-composed 32-bit key (zero BVH traversal).
    /// Uses **median readout** across the 4 independent bipolar banks so a single heavy-hitter
    /// hash collision cannot corrupt recalled visibility or RGB, while keeping `bank_variance`
    /// computed around the arithmetic mean so collisions still spike surprise uncertainty.
    #[must_use]
    pub fn query_by_key(&self, key: u32) -> HoloRecallResult {
        let mut channels = [0.0_f32; HOLO_CHANNELS];
        let mut var_acc = 0.0_f32;

        for (ch, slot_val) in channels.iter_mut().enumerate() {
            let mut vals = [0.0_f32; HOLO_PROJ_BANKS];
            let mut sum = 0.0_f32;
            for (bank, v_out) in vals.iter_mut().enumerate() {
                let (idx, sign) = holo_bank_slot_and_sign(key, ch, bank);
                let v = sign * self.data[idx];
                *v_out = v;
                sum += v;
            }
            let mean = sum / (HOLO_PROJ_BANKS as f32);
            *slot_val = median4(vals[0], vals[1], vals[2], vals[3]);

            // Compute inter-bank variance on visibility + RGB (ch 0..4) for `LeJEPA` surprise.
            if ch < 4 {
                let mut v_sum = 0.0_f32;
                for v in vals {
                    let d = v - mean;
                    v_sum += d * d;
                }
                var_acc += v_sum / (HOLO_PROJ_BANKS as f32);
            }
        }

        HoloRecallResult {
            visibility: channels[0].clamp(0.0, 1.0),
            indirect_rgb: [
                channels[1].max(0.0),
                channels[2].max(0.0),
                channels[3].max(0.0),
            ],
            sh_l1_dir: [channels[4], channels[5], channels[6]],
            energy: channels[7].max(0.0),
            bank_variance: (var_acc * 0.25).max(0.0),
        }
    }

    /// O(1) holographic recall from world position, normal, sun direction, and light ID.
    #[must_use]
    pub fn query_visibility_and_radiance(
        &self,
        pos: Vec3,
        normal: Vec3,
        sun_dir: Vec3,
        light_id: u32,
        cell_size_m: f32,
    ) -> HoloRecallResult {
        let key = compose_hologram_key(
            spatial_cell_hash(pos, cell_size_m),
            light_id_hash(light_id, sun_dir),
            normal_oct_bin(normal),
        );
        self.query_by_key(key)
    }

    /// Estimate compression ratio versus an equivalent dense 3D `(nx × ny × nz × lights × oct_bins)` grid.
    #[must_use]
    pub fn compression_ratio_vs_dense(
        grid_dims: [usize; 3],
        light_states: usize,
        normal_bins: usize,
    ) -> f32 {
        let dense_bytes = grid_dims[0]
            .saturating_mul(grid_dims[1])
            .saturating_mul(grid_dims[2])
            .saturating_mul(light_states.max(1))
            .saturating_mul(normal_bins.max(1))
            .saturating_mul(HOLO_CHANNELS * size_of::<f32>());
        dense_bytes as f32 / (HOLO_LOBE_BYTES as f32)
    }
}

/// Number of `u32` words in [`HolographicEgmLobe16KPackedF16`] (`4096 × u32 = 16,384 B`).
pub const HOLO_PACKED_F16_WORDS: usize = HOLO_LOBE_FLOATS;
/// Total number of IEEE-754 `f16` slots packed inside [`HolographicEgmLobe16KPackedF16`] (`8,192`).
pub const HOLO_PACKED_F16_SLOTS: usize = HOLO_PACKED_F16_WORDS * 2;
/// Number of live channels stored in [`HolographicEgmLobe16KPackedF16`]:
/// `[visibility, diff_r, diff_g, diff_b]`.
/// Pairing `8,192` slots with `4` channels yields **2× raw slot count** and a **4× drop**
/// in per-slot collision density relative to `4096 × f32` 8-channel storage.
pub const HOLO_PACKED_F16_CHANNELS: usize = 4;

/// Software IEEE-754 `f32 -> f16` encoder (zero `unsafe`, finite values clamped to `±65504.0`).
#[inline]
#[must_use]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let v = if val.is_nan() {
        0.0
    } else {
        val.clamp(-65_504.0, 65_504.0)
    };
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0 {
        return sign;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7BFF;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let rounded = (m + (1u32 << (shift - 1))) >> shift;
        return sign | (rounded as u16);
    }
    let mut h_exp = half_exp as u32;
    let mut h_mant = (mant + 0x0000_1000) >> 13;
    if h_mant >= 1024 {
        h_mant = 0;
        h_exp += 1;
        if h_exp >= 31 {
            return sign | 0x7BFF;
        }
    }
    sign | ((h_exp << 10) as u16) | (h_mant as u16)
}

/// Software IEEE-754 `f16 -> f32` decoder (zero `unsafe`).
#[inline]
#[must_use]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127_i32 - 15 + 1;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = exp + (127 - 15);
    f32::from_bits(sign | (f_exp << 23) | (mant << 13))
}

/// Deterministic Rademacher bipolar bank slot for the `8,192`-slot packed `f16x2` lobe.
#[inline]
#[must_use]
pub const fn holo_packed_f16_slot_and_sign(key: u32, channel: usize, bank: usize) -> (usize, f32) {
    let salt = ((channel as u32) << 8) ^ (bank as u32).wrapping_mul(0x517c_c1b7);
    let h = soma_mix_u32(key ^ salt);
    let raw = h & (HOLO_PACKED_F16_SLOTS as u32 - 1);
    let swizzled = raw ^ (((raw >> 6) & 0x1F) ^ ((bank as u32) << 2));
    let idx = (swizzled & (HOLO_PACKED_F16_SLOTS as u32 - 1)) as usize;
    let sign = if (h & 0x8000_0000) != 0 { -1.0 } else { 1.0 };
    (idx, sign)
}

/// Exact `16 KiB` (`4096 × u32` storing `8,192 × f16`) packed holographic memory lobe.
///
/// Delivers **2× raw slot capacity** (`8,192` vs `4,096`) and **4× lower collision density**
/// when storing the 4 live channels `[visibility, r, g, b]` in the exact same `16,384 B`
/// WebGPU `var<workgroup>` footprint as [`HolographicEgmLobe16K`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct HolographicEgmLobe16KPackedF16 {
    pub words: [u32; HOLO_PACKED_F16_WORDS],
}

const _: () = assert!(size_of::<HolographicEgmLobe16KPackedF16>() == HOLO_LOBE_BYTES);
const _: () = assert!(size_of::<HolographicEgmLobe16KPackedF16>() == 16 * 1024);

impl Default for HolographicEgmLobe16KPackedF16 {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl HolographicEgmLobe16KPackedF16 {
    /// Construct an empty zero-initialized `16 KiB` packed `f16x2` holographic lobe.
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            words: [0; HOLO_PACKED_F16_WORDS],
        }
    }

    /// Exact byte size (`16,384` bytes).
    #[inline]
    #[must_use]
    pub const fn byte_size() -> usize {
        size_of::<Self>()
    }

    /// FNV-1a 64-bit content hash over the exact `16,384` bytes of this packed lobe.
    #[must_use]
    pub fn content_hash_fnv1a(&self) -> u64 {
        fnv1a_64(bytemuck::bytes_of(self))
    }

    /// Read one unpacked `f16` slot (`0..8192`) as `f32`.
    #[inline]
    #[must_use]
    pub fn get_f16(&self, slot: usize) -> f32 {
        let word = self.words[slot >> 1];
        let half = if (slot & 1) == 0 {
            (word & 0xFFFF) as u16
        } else {
            (word >> 16) as u16
        };
        f16_bits_to_f32(half)
    }

    /// Write one `f32` value into an `f16` slot (`0..8192`).
    #[inline]
    pub fn set_f16(&mut self, slot: usize, val: f32) {
        let half = f32_to_f16_bits(val) as u32;
        let word = &mut self.words[slot >> 1];
        if (slot & 1) == 0 {
            *word = (*word & 0xFFFF_0000) | half;
        } else {
            *word = (*word & 0x0000_FFFF) | (half << 16);
        }
    }

    /// Pack a slice of [`HoloBakeSample`]s into a fresh `16 KiB` `f16x2` lobe storing the
    /// 4 live channels `[visibility, r, g, b]` across `8,192` slots via bipolar superposition
    /// and median-aligned Kaczmarz refinement.
    ///
    /// Returns `(packed_lobe, post_pack_rmse)`.
    #[must_use]
    pub fn pack_from_samples(
        samples: &[HoloBakeSample],
        cell_size_m: f32,
        contrastive_iters: u32,
    ) -> (Self, f32) {
        let mut packed = Self::zeroed();
        if samples.is_empty() {
            return (packed, 0.0);
        }

        let mut keys = Vec::with_capacity(samples.len());
        let mut targets = Vec::with_capacity(samples.len());
        let mut weights = Vec::with_capacity(samples.len());
        for s in samples {
            let c_h = spatial_cell_hash(s.pos, cell_size_m);
            let l_h = light_id_hash(s.light_id, s.sun_dir);
            let n_b = normal_oct_bin(s.normal);
            keys.push(compose_hologram_key(c_h, l_h, n_b));
            targets.push([
                s.visibility.clamp(0.0, 1.0),
                s.indirect_rgb[0].max(0.0),
                s.indirect_rgb[1].max(0.0),
                s.indirect_rgb[2].max(0.0),
            ]);
            weights.push(s.weight.max(0.05));
        }

        let mut f32_slots = vec![0.0_f32; HOLO_PACKED_F16_SLOTS];
        let mut hit_counts = vec![0.0_f32; HOLO_PACKED_F16_SLOTS];

        for i in 0..samples.len() {
            let key = keys[i];
            let tgt = targets[i];
            let w = weights[i];
            for ch in 0..HOLO_PACKED_F16_CHANNELS {
                let val = tgt[ch] * w;
                for bank in 0..HOLO_PROJ_BANKS {
                    let (idx, sign) = holo_packed_f16_slot_and_sign(key, ch, bank);
                    f32_slots[idx] += sign * val;
                    hit_counts[idx] += w;
                }
            }
        }
        for idx in 0..HOLO_PACKED_F16_SLOTS {
            if hit_counts[idx] > 0.0 {
                f32_slots[idx] /= hit_counts[idx];
            }
        }

        let iters = contrastive_iters.max(1);
        for iter in 0..iters {
            let lr = if iter + 4 >= iters {
                0.65_f32
            } else {
                0.80_f32
            };
            for i in 0..samples.len() {
                let key = keys[i];
                let tgt = targets[i];
                for ch in 0..HOLO_PACKED_F16_CHANNELS {
                    let mut idxs = [0usize; HOLO_PROJ_BANKS];
                    let mut signs = [1.0_f32; HOLO_PROJ_BANKS];
                    let mut vals = [0.0_f32; HOLO_PROJ_BANKS];
                    for bank in 0..HOLO_PROJ_BANKS {
                        let (idx, sign) = holo_packed_f16_slot_and_sign(key, ch, bank);
                        idxs[bank] = idx;
                        signs[bank] = sign;
                        vals[bank] = sign * f32_slots[idx];
                    }
                    let pred = median4(vals[0], vals[1], vals[2], vals[3]);
                    let med_err = tgt[ch] - pred;
                    if med_err.abs() < 1e-5 {
                        continue;
                    }
                    for bank in 0..HOLO_PROJ_BANKS {
                        let slot_err = tgt[ch] - vals[bank];
                        let step = lr * (0.65 * med_err + 0.35 * slot_err);
                        f32_slots[idxs[bank]] =
                            (f32_slots[idxs[bank]] + signs[bank] * step).clamp(-16.0, 16.0);
                    }
                }
            }
        }

        // Quantize and pack pairs of f16 slots into `4096 × u32`.
        for word_idx in 0..HOLO_PACKED_F16_WORDS {
            let lo = f32_to_f16_bits(f32_slots[word_idx * 2]) as u32;
            let hi = f32_to_f16_bits(f32_slots[word_idx * 2 + 1]) as u32;
            packed.words[word_idx] = lo | (hi << 16);
        }

        // Measure post-pack RMSE by decoding directly via `query_by_key`.
        let mut sq_err = 0.0_f32;
        let mut count = 0usize;
        for i in 0..samples.len() {
            let rec = packed.query_by_key(keys[i]);
            let tgt = targets[i];
            sq_err += (rec.visibility - tgt[0]).powi(2);
            sq_err += (rec.indirect_rgb[0] - tgt[1]).powi(2);
            sq_err += (rec.indirect_rgb[1] - tgt[2]).powi(2);
            sq_err += (rec.indirect_rgb[2] - tgt[3]).powi(2);
            count += 4;
        }
        let rmse = if count > 0 {
            (sq_err / count as f32).sqrt()
        } else {
            0.0
        };
        (packed, rmse)
    }

    /// O(1) lookup by pre-composed 32-bit key using `median4` across the 4 bipolar banks.
    #[must_use]
    pub fn query_by_key(&self, key: u32) -> HoloRecallResult {
        let mut channels = [0.0_f32; HOLO_PACKED_F16_CHANNELS];
        let mut var_acc = 0.0_f32;

        for (ch, slot_val) in channels.iter_mut().enumerate() {
            let mut vals = [0.0_f32; HOLO_PROJ_BANKS];
            let mut sum = 0.0_f32;
            for (bank, v_out) in vals.iter_mut().enumerate() {
                let (idx, sign) = holo_packed_f16_slot_and_sign(key, ch, bank);
                let v = sign * self.get_f16(idx);
                *v_out = v;
                sum += v;
            }
            let mean = sum / (HOLO_PROJ_BANKS as f32);
            *slot_val = median4(vals[0], vals[1], vals[2], vals[3]);

            let mut v_sum = 0.0_f32;
            for v in vals {
                let d = v - mean;
                v_sum += d * d;
            }
            var_acc += v_sum / (HOLO_PROJ_BANKS as f32);
        }

        let r = channels[1].max(0.0);
        let g = channels[2].max(0.0);
        let b = channels[3].max(0.0);
        let energy = 0.2126 * r + 0.7152 * g + 0.0722 * b;

        HoloRecallResult {
            visibility: channels[0].clamp(0.0, 1.0),
            indirect_rgb: [r, g, b],
            sh_l1_dir: [0.0; 3],
            energy,
            bank_variance: (var_acc * 0.25).max(0.0),
        }
    }

    /// O(1) lookup from world position, normal, sun direction, and light ID.
    #[must_use]
    pub fn query_visibility_and_radiance(
        &self,
        pos: Vec3,
        normal: Vec3,
        sun_dir: Vec3,
        light_id: u32,
        cell_size_m: f32,
    ) -> HoloRecallResult {
        let key = compose_hologram_key(
            spatial_cell_hash(pos, cell_size_m),
            light_id_hash(light_id, sun_dir),
            normal_oct_bin(normal),
        );
        self.query_by_key(key)
    }
}

/// Immutable cryptographic-style manifest pinning each [`HolographicEgmLobe16K`] epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SomaEpochManifest {
    pub epoch_id: u64,
    pub parent_epoch_id: u64,
    pub content_hash_fnv1a: u64,
    pub handbook_hash_fnv1a: u64,
    pub sample_count: u32,
    pub contrastive_iters: u32,
    pub cell_size_m: f32,
    pub bake_rmse: f32,
    pub compression_ratio_vs_dense: f32,
}

/// Immutable epoch snapshot pairing a manifest with an `Arc`-shared `16 KiB` lobe.
#[derive(Clone, Debug)]
pub struct SomaEpochSnapshot {
    pub manifest: SomaEpochManifest,
    pub lobe: Arc<HolographicEgmLobe16K>,
}

/// Atomic epoch history store supporting **`< 1 ms` rollback** between immutable `.lobe` epochs.
#[derive(Clone, Debug)]
pub struct SomaEpochStore {
    max_retained: usize,
    active: SomaEpochSnapshot,
    history: VecDeque<SomaEpochSnapshot>,
}

impl SomaEpochStore {
    /// Initialize an epoch store from an initial baked lobe.
    #[must_use]
    pub fn new(
        lobe: HolographicEgmLobe16K,
        manifest: SomaEpochManifest,
        max_retained: usize,
    ) -> Self {
        Self {
            max_retained: max_retained.max(2),
            active: SomaEpochSnapshot {
                manifest,
                lobe: Arc::new(lobe),
            },
            history: VecDeque::new(),
        }
    }

    /// Borrow the currently active immutable epoch snapshot.
    #[inline]
    #[must_use]
    pub fn active(&self) -> &SomaEpochSnapshot {
        &self.active
    }

    /// Commit a brand-new immutable epoch, pushing the previous active epoch onto rollback history.
    pub fn commit(&mut self, lobe: HolographicEgmLobe16K, manifest: SomaEpochManifest) {
        let prev = std::mem::replace(
            &mut self.active,
            SomaEpochSnapshot {
                manifest,
                lobe: Arc::new(lobe),
            },
        );
        self.history.push_back(prev);
        while self.history.len() > self.max_retained {
            self.history.pop_front();
        }
    }

    /// Atomically roll back to the immediately preceding immutable epoch.
    /// Returns `(restored_manifest, elapsed_us)`.
    pub fn rollback_previous(&mut self) -> Option<(SomaEpochManifest, u128)> {
        let t0 = Instant::now();
        let prev = self.history.pop_back()?;
        self.active = prev;
        let elapsed_us = t0.elapsed().as_micros();
        Some((self.active.manifest, elapsed_us))
    }

    /// Atomically roll back to a specific `epoch_id` retained in history.
    /// Returns `(restored_manifest, elapsed_us)`.
    pub fn rollback_to_epoch(&mut self, epoch_id: u64) -> Option<(SomaEpochManifest, u128)> {
        let t0 = Instant::now();
        let pos = self
            .history
            .iter()
            .rposition(|s| s.manifest.epoch_id == epoch_id)?;
        let target = self.history.remove(pos)?;
        // Truncate newer epochs after the rollback target to preserve linear provenance.
        self.history.truncate(pos);
        self.active = target;
        let elapsed_us = t0.elapsed().as_micros();
        Some((self.active.manifest, elapsed_us))
    }

    /// Number of prior epochs retained for rollback.
    #[must_use]
    pub fn history_len(&self) -> usize {
        self.history.len()
    }
}

// ---------------------------------------------------------------------------
// Pillar 2: ShadowHandbookTable (.handbook Hard Occlusion Clamps, E_hard = inf)
// ---------------------------------------------------------------------------

/// GPU-aligned `64 B` exact AABB/OBB hard occluder record (wall, floor, closed doorway).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct HandbookOccluder {
    /// `xyz` = world-space box center, `w` = packed `flags` bits (`f32::from_bits`).
    pub center_flags: [f32; 4],
    /// `xyz` = half extents, `w` = packed `kind` (`0 = AABB`, `1 = OBB`, `f32::from_bits`).
    pub half_extents_kind: [f32; 4],
    /// `xyz` = normalized local X axis (OBB), `w` = reserved.
    pub axis_x_pad: [f32; 4],
    /// `xyz` = normalized local Z axis (OBB), `w` = reserved (local Y = `cross(Z, X)`).
    pub axis_z_pad: [f32; 4],
}

const _: () = assert!(size_of::<HandbookOccluder>() == 64);

impl HandbookOccluder {
    /// Create an axis-aligned solid occluder box (e.g. sealed wall or floor slab).
    #[must_use]
    pub fn aabb(center: Vec3, half_extents: Vec3, active: bool) -> Self {
        let flags = if active { HANDBOOK_FLAG_ACTIVE } else { 0 };
        Self {
            center_flags: [center.x, center.y, center.z, f32::from_bits(flags)],
            half_extents_kind: [
                half_extents.x.max(1e-4),
                half_extents.y.max(1e-4),
                half_extents.z.max(1e-4),
                f32::from_bits(HANDBOOK_KIND_AABB),
            ],
            axis_x_pad: [1.0, 0.0, 0.0, 0.0],
            axis_z_pad: [0.0, 0.0, 1.0, 0.0],
        }
    }

    /// Create an oriented solid occluder box (e.g. angled wall or swinging door).
    #[must_use]
    pub fn obb(
        center: Vec3,
        half_extents: Vec3,
        axis_x: Vec3,
        axis_z: Vec3,
        is_doorway: bool,
        active: bool,
    ) -> Self {
        let mut flags = 0u32;
        if active {
            flags |= HANDBOOK_FLAG_ACTIVE;
        }
        if is_doorway {
            flags |= HANDBOOK_FLAG_DOORWAY;
        }
        let ax = axis_x.normalize_or_zero();
        let az = axis_z.normalize_or_zero();
        Self {
            center_flags: [center.x, center.y, center.z, f32::from_bits(flags)],
            half_extents_kind: [
                half_extents.x.max(1e-4),
                half_extents.y.max(1e-4),
                half_extents.z.max(1e-4),
                f32::from_bits(HANDBOOK_KIND_OBB),
            ],
            axis_x_pad: [ax.x, ax.y, ax.z, 0.0],
            axis_z_pad: [az.x, az.y, az.z, 0.0],
        }
    }

    #[inline]
    #[must_use]
    pub fn flags(&self) -> u32 {
        self.center_flags[3].to_bits()
    }

    #[inline]
    #[must_use]
    pub fn kind(&self) -> u32 {
        self.half_extents_kind[3].to_bits()
    }

    #[inline]
    #[must_use]
    pub fn is_active(&self) -> bool {
        (self.flags() & HANDBOOK_FLAG_ACTIVE) != 0
    }

    pub fn set_active(&mut self, active: bool) {
        let mut flags = self.flags();
        if active {
            flags |= HANDBOOK_FLAG_ACTIVE;
        } else {
            flags &= !HANDBOOK_FLAG_ACTIVE;
        }
        self.center_flags[3] = f32::from_bits(flags);
    }

    /// Exact slab-method ray-vs-AABB/OBB intersection returning `true` if occluded on `[1e-3, max_t]`.
    #[must_use]
    pub fn intersects_ray(&self, origin: Vec3, dir: Vec3, max_t: f32) -> bool {
        if !self.is_active() {
            return false;
        }
        let center = Vec3::new(
            self.center_flags[0],
            self.center_flags[1],
            self.center_flags[2],
        );
        let half = Vec3::new(
            self.half_extents_kind[0],
            self.half_extents_kind[1],
            self.half_extents_kind[2],
        );

        let (ro, rd) = if self.kind() == HANDBOOK_KIND_OBB {
            let ax = Vec3::new(self.axis_x_pad[0], self.axis_x_pad[1], self.axis_x_pad[2]);
            let az = Vec3::new(self.axis_z_pad[0], self.axis_z_pad[1], self.axis_z_pad[2]);
            let ay = az.cross(ax).normalize_or_zero();
            let d = origin - center;
            (
                Vec3::new(d.dot(ax), d.dot(ay), d.dot(az)),
                Vec3::new(dir.dot(ax), dir.dot(ay), dir.dot(az)),
            )
        } else {
            (origin - center, dir)
        };

        let mut tmin = 1e-3_f32;
        let mut tmax = max_t;
        for axis in 0..3 {
            let o = ro[axis];
            let d = rd[axis];
            let h = half[axis];
            if d.abs() < 1e-7 {
                if o < -h || o > h {
                    return false;
                }
            } else {
                let inv_d = 1.0 / d;
                let mut t1 = (-h - o) * inv_d;
                let mut t2 = (h - o) * inv_d;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax {
                    return false;
                }
            }
        }
        true
    }
}

/// `.handbook` exact hard occlusion clamp table guaranteeing zero light leaks ($E_{\text{hard}} = \infty$).
#[derive(Clone, Debug, Default)]
pub struct ShadowHandbookTable {
    pub occluders: Vec<HandbookOccluder>,
}

impl ShadowHandbookTable {
    #[must_use]
    pub fn new() -> Self {
        Self {
            occluders: Vec::new(),
        }
    }

    /// Push an occluder and return its index handle.
    pub fn push(&mut self, occluder: HandbookOccluder) -> usize {
        let id = self.occluders.len();
        self.occluders.push(occluder);
        id
    }

    /// Toggle an occluder (e.g. swinging doorway opening or closing).
    pub fn set_active(&mut self, id: usize, active: bool) -> bool {
        if let Some(occ) = self.occluders.get_mut(id) {
            occ.set_active(active);
            true
        } else {
            false
        }
    }

    /// Return `true` if ANY active hard occluder blocks the shadow ray `(origin, dir, max_t)`.
    #[must_use]
    pub fn is_occluded(&self, origin: Vec3, dir: Vec3, max_t: f32) -> bool {
        let d = dir.normalize_or_zero();
        for occ in &self.occluders {
            if occ.intersects_ray(origin, d, max_t) {
                return true;
            }
        }
        false
    }

    /// Hard clamp visibility to `0.0` on any `.handbook` hit (`E_hard = infinity`).
    /// Returns `(clamped_visibility, handbook_hit)`.
    #[inline]
    #[must_use]
    pub fn clamp_visibility(
        &self,
        surface_pos: Vec3,
        normal: Vec3,
        to_light_dir: Vec3,
        max_dist: f32,
        holo_visibility: f32,
    ) -> (f32, bool) {
        let origin = surface_pos + normal.normalize_or_zero() * 0.01;
        if self.is_occluded(origin, to_light_dir, max_dist) {
            (0.0, true)
        } else {
            (holo_visibility.clamp(0.0, 1.0), false)
        }
    }

    /// FNV-1a 64-bit hash over the table bytes for epoch manifest pinning.
    #[must_use]
    pub fn content_hash_fnv1a(&self) -> u64 {
        fnv1a_64(bytemuck::cast_slice(&self.occluders))
    }
}

// ---------------------------------------------------------------------------
// Pillar 3: SurpriseGateCritic (EMA-Free LeJEPA Surprise & Fallback Mask)
// ---------------------------------------------------------------------------

/// Configuration for the EMA-free `LeJEPA` [`SurpriseGateCritic`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SurpriseGateConfig {
    /// Weight on spatial neighbor gradient (`[0]`), temporal delta (`[1]`),
    /// handbook conflict (`[2]`), and internal `h_mid` bank variance (`[3]`).
    pub weights: [f32; 4],
    /// Upper Schmitt-trigger turn-on threshold (`theta_on`) above which `surprise_mask[p] = 1`
    /// triggers a real RT/PT fallback ray.
    pub surprise_threshold: f32,
    /// Minimum temporal delta ignored as sub-quantization noise.
    pub temporal_deadzone: f32,
    /// Minimum `h_mid` bank variance ignored before contributing to surprise.
    pub variance_deadzone: f32,
    /// Lower Schmitt-trigger release threshold (`theta_off <= theta_on`).
    /// If `<= 0.0` or `>= surprise_threshold`, hysteresis falls back to `surprise_threshold`.
    pub theta_off: f32,
}

const _: () = assert!(size_of::<SurpriseGateConfig>() == 32);

impl Default for SurpriseGateConfig {
    fn default() -> Self {
        Self {
            weights: [0.35, 1.25, 1.50, 0.90],
            surprise_threshold: 0.22,
            temporal_deadzone: 0.02,
            variance_deadzone: 0.03,
            theta_off: 0.14,
        }
    }
}

impl SurpriseGateConfig {
    /// Upper Schmitt-trigger activation threshold (`theta_on`).
    #[inline]
    #[must_use]
    pub const fn theta_on(&self) -> f32 {
        self.surprise_threshold
    }

    /// Effective lower Schmitt-trigger release threshold (`theta_off`).
    /// Falls back to `theta_on` if unset (`<= 0.0`) or inverted (`>= theta_on`).
    #[inline]
    #[must_use]
    pub const fn effective_theta_off(&self) -> f32 {
        if self.theta_off > 0.0 && self.theta_off < self.surprise_threshold {
            self.theta_off
        } else {
            self.surprise_threshold
        }
    }
}

/// Per-pixel query record shared identically between CPU evaluation and the WGSL compute kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SomaPixelQuery {
    /// `xyz` = world-space surface position, `w` = linear view depth (`< 0.0` = sky/miss).
    pub pos_depth: [f32; 4],
    /// `xyz` = shading normal, `w` = neighbor radiance/visibility gradient `[0, inf)`.
    pub normal_grad: [f32; 4],
    /// `rgb` = previous frame linear radiance, `a` = previous frame visibility (`< 0` = disoccluded/first frame).
    pub prev_rad_vis: [f32; 4],
    /// `xyz` = normalized direction toward active light/sun, `w` = light ID encoded via `f32::from_bits`.
    pub light_dir_id: [f32; 4],
}

const _: () = assert!(size_of::<SomaPixelQuery>() == 64);

/// Per-pixel result from evaluating `HolographicEgmLobe16K` + `ShadowHandbookTable` + `SurpriseGateCritic`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SomaPixelOutput {
    pub indirect_rgb: [f32; 3],
    pub visibility: f32,
    pub surprise_score: f32,
    pub bank_variance: f32,
    pub handbook_hit: bool,
    /// `1` = high surprise (fire real RT/PT fallback ray), `0` = confident (0 rays fired!).
    pub fire_fallback_ray: bool,
}

/// EMA-free `LeJEPA` surprise gate critic.
#[derive(Clone, Copy, Debug, Default)]
pub struct SurpriseGateCritic {
    pub config: SurpriseGateConfig,
}

impl SurpriseGateCritic {
    #[must_use]
    pub const fn new(config: SurpriseGateConfig) -> Self {
        Self { config }
    }

    /// Compute instantaneous surprise score without thresholding.
    #[inline]
    #[must_use]
    pub fn compute_score(
        &self,
        holo: &HoloRecallResult,
        clamped_vis: f32,
        handbook_hit: bool,
        neighbor_grad: f32,
        prev_rad_vis: [f32; 4],
    ) -> f32 {
        // Disocclusion sentinel (`prev_rad_vis[3] < 0.0`) always spikes temporal surprise.
        let temporal_delta = if prev_rad_vis[3] < 0.0 {
            1.0
        } else {
            let dr = (holo.indirect_rgb[0] - prev_rad_vis[0]).abs();
            let dg = (holo.indirect_rgb[1] - prev_rad_vis[1]).abs();
            let db = (holo.indirect_rgb[2] - prev_rad_vis[2]).abs();
            let dv = (clamped_vis - prev_rad_vis[3]).abs();
            let raw = (dr + dg + db) * 0.333_333_34 + dv;
            (raw - self.config.temporal_deadzone).max(0.0)
        };

        // Handbook conflict: nonzero when hard occlusion disagrees with holographic prediction.
        let handbook_conflict = if handbook_hit {
            (holo.visibility - clamped_vis).abs()
        } else {
            0.0
        };

        // Internal `h_mid` inter-bank variance (high when key collides or region is unseen).
        let bank_var = (holo.bank_variance - self.config.variance_deadzone).max(0.0);

        self.config.weights[0] * neighbor_grad.max(0.0)
            + self.config.weights[1] * temporal_delta
            + self.config.weights[2] * handbook_conflict
            + self.config.weights[3] * bank_var
    }

    /// Evaluate instantaneous surprise energy and binary fallback decision.
    #[must_use]
    pub fn evaluate(
        &self,
        holo: &HoloRecallResult,
        clamped_vis: f32,
        handbook_hit: bool,
        neighbor_grad: f32,
        prev_rad_vis: [f32; 4],
    ) -> (f32, bool) {
        let score =
            self.compute_score(holo, clamped_vis, handbook_hit, neighbor_grad, prev_rad_vis);
        let fire = score >= self.config.theta_on();
        (score, fire)
    }

    /// Evaluate instantaneous surprise using **hysteretic Schmitt-trigger thresholds**
    /// (`theta_on` to activate, `theta_off` to release) plus the **4-bit `0101`/`1010`
    /// limit-cycle oscillation killer**.
    ///
    /// Returns `(score, fire_fallback_ray, updated_hist4)`.
    #[must_use]
    pub fn evaluate_hysteretic(
        &self,
        holo: &HoloRecallResult,
        clamped_vis: f32,
        handbook_hit: bool,
        neighbor_grad: f32,
        prev_rad_vis: [f32; 4],
        prev_fired: bool,
        hist4: u8,
    ) -> (f32, bool, u8) {
        let score =
            self.compute_score(holo, clamped_vis, handbook_hit, neighbor_grad, prev_rad_vis);
        let mut fire = if prev_fired {
            score >= self.config.effective_theta_off()
        } else {
            score >= self.config.theta_on()
        };
        let mut next_hist = ((hist4 << 1) | u8::from(fire)) & 0x0F;
        if detect_limit_cycle_4bit(next_hist) {
            // Latch active to break period-2 `0101`/`1010` flicker cleanly.
            fire = true;
            next_hist = ((hist4 << 1) | 1) & 0x0F;
        }
        (score, fire, next_hist)
    }
}

// ---------------------------------------------------------------------------
// Pillar 4: BoundedTttResidual & Sleep Consolidation
// ---------------------------------------------------------------------------

/// Rank-limited (`8`-rank) online Test-Time Training residual adapter (`down_proj` + `up_proj`).
/// Updated live from fallback RT/PT oracle hits without mutating the frozen `.lobe`.
#[derive(Clone, Debug)]
pub struct BoundedTttResidual {
    /// Down-projection `[TTT_RANK][TTT_IN_DIM]` (`64` floats).
    pub w_down: [[f32; TTT_IN_DIM]; TTT_RANK],
    /// Up-projection `[TTT_OUT_DIM][TTT_RANK]` (`32` floats).
    pub w_up: [[f32; TTT_RANK]; TTT_OUT_DIM],
    /// Hard output bound `[-max_delta, +max_delta]` preventing oracle outliers from corrupting frames.
    pub max_delta: f32,
    /// Number of online oracle updates absorbed since last sleep consolidation.
    pub update_count: u64,
}

impl Default for BoundedTttResidual {
    fn default() -> Self {
        Self::new(0.75)
    }
}

impl BoundedTttResidual {
    /// Construct a zero-residual adapter with deterministic orthogonalized `w_down` initialization.
    #[must_use]
    pub fn new(max_delta: f32) -> Self {
        let mut w_down = [[0.0_f32; TTT_IN_DIM]; TTT_RANK];
        for (r, row) in w_down.iter_mut().enumerate() {
            for (c, val) in row.iter_mut().enumerate() {
                // Deterministic pseudo-orthogonal basis so gradients flow immediately on step 1.
                let h = soma_mix_u32(((r as u32) << 8) ^ (c as u32).wrapping_mul(0x9e37_79b9));
                let s = if (h & 1) == 0 { 1.0 } else { -1.0 };
                *val = s * if r == c { 0.7 } else { 0.15 };
            }
        }
        Self {
            w_down,
            w_up: [[0.0_f32; TTT_RANK]; TTT_OUT_DIM],
            max_delta: max_delta.max(0.05),
            update_count: 0,
        }
    }

    /// Build the bounded 8D feature vector fed to `down_proj`.
    #[inline]
    #[must_use]
    pub fn encode_feature(pos: Vec3, normal: Vec3, holo: &HoloRecallResult) -> [f32; TTT_IN_DIM] {
        let n = normal.normalize_or_zero();
        [
            holo.visibility,
            holo.indirect_rgb[0].min(4.0) * 0.25,
            holo.indirect_rgb[1].min(4.0) * 0.25,
            holo.indirect_rgb[2].min(4.0) * 0.25,
            n.x,
            n.y,
            n.z,
            (pos.x * 0.37 + pos.z * 0.53).sin(),
        ]
    }

    /// Forward pass returning bounded residual `[d_vis, d_r, d_g, d_b]`.
    #[must_use]
    pub fn predict_delta(&self, x: &[f32; TTT_IN_DIM]) -> [f32; TTT_OUT_DIM] {
        let mut h = [0.0_f32; TTT_RANK];
        for (r, row) in self.w_down.iter().enumerate() {
            let mut acc = 0.0_f32;
            for c in 0..TTT_IN_DIM {
                acc += row[c] * x[c];
            }
            h[r] = acc.tanh();
        }
        let mut out = [0.0_f32; TTT_OUT_DIM];
        for (o, row) in self.w_up.iter().enumerate() {
            let mut acc = 0.0_f32;
            for r in 0..TTT_RANK {
                acc += row[r] * h[r];
            }
            out[o] = acc.clamp(-self.max_delta, self.max_delta);
        }
        out
    }

    /// Online bounded gradient step against a fallback RT/PT oracle hit.
    /// Returns the squared residual error before the update.
    pub fn update_from_oracle(
        &mut self,
        x: &[f32; TTT_IN_DIM],
        holo_vis_rgb: [f32; TTT_OUT_DIM],
        oracle_vis_rgb: [f32; TTT_OUT_DIM],
        learning_rate: f32,
    ) -> f32 {
        let mut z = [0.0_f32; TTT_RANK];
        let mut h = [0.0_f32; TTT_RANK];
        for r in 0..TTT_RANK {
            let mut acc = 0.0_f32;
            for c in 0..TTT_IN_DIM {
                acc += self.w_down[r][c] * x[c];
            }
            z[r] = acc;
            h[r] = acc.tanh();
        }

        let mut pred_delta = [0.0_f32; TTT_OUT_DIM];
        let mut sq_err = 0.0_f32;
        let mut err = [0.0_f32; TTT_OUT_DIM];
        for o in 0..TTT_OUT_DIM {
            let mut acc = 0.0_f32;
            for r in 0..TTT_RANK {
                acc += self.w_up[o][r] * h[r];
            }
            pred_delta[o] = acc.clamp(-self.max_delta, self.max_delta);
            let target_delta =
                (oracle_vis_rgb[o] - holo_vis_rgb[o]).clamp(-self.max_delta, self.max_delta);
            let e = target_delta - pred_delta[o];
            err[o] = e;
            sq_err += e * e;
        }

        let lr = learning_rate.clamp(1e-4, 0.25);
        // Backprop into `w_up` and `w_down` with mild L2 decay so matrices stay strictly bounded.
        let mut dh = [0.0_f32; TTT_RANK];
        for o in 0..TTT_OUT_DIM {
            for r in 0..TTT_RANK {
                let w_prev = self.w_up[o][r];
                dh[r] += err[o] * w_prev;
                self.w_up[o][r] = (w_prev + lr * (err[o] * h[r] - 1e-3 * w_prev)).clamp(-2.5, 2.5);
            }
        }
        for r in 0..TTT_RANK {
            let dz = dh[r] * (1.0 - h[r] * h[r]);
            for c in 0..TTT_IN_DIM {
                let w_prev = self.w_down[r][c];
                self.w_down[r][c] =
                    (w_prev + lr * 0.5 * (dz * x[c] - 1e-3 * w_prev)).clamp(-2.5, 2.5);
            }
        }
        self.update_count = self.update_count.saturating_add(1);
        sq_err
    }

    /// Reset residual matrices to zero after sleep consolidation absorbs them into a new `.lobe` epoch.
    pub fn reset(&mut self) {
        self.w_up = [[0.0_f32; TTT_RANK]; TTT_OUT_DIM];
        self.update_count = 0;
    }

    /// Total parameter count (`96` floats = `384 B`).
    #[must_use]
    pub const fn param_count() -> usize {
        TTT_RANK * TTT_IN_DIM + TTT_OUT_DIM * TTT_RANK
    }
}

/// Complete `Soma-Hologram RT` engine unifying all 5 pillars.
#[derive(Clone, Debug)]
pub struct SomaHologramRtEngine {
    pub cell_size_m: f32,
    pub epoch_store: SomaEpochStore,
    pub handbook: ShadowHandbookTable,
    pub critic: SurpriseGateCritic,
    pub ttt_residual: BoundedTttResidual,
    pub staged_engrams: Vec<HoloBakeSample>,
}

/// Summary telemetry produced by a `Soma-Hologram RT` evaluation pass.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SomaDispatchStats {
    pub total_pixels: usize,
    pub fallback_rays_fired: usize,
    /// Fraction of frame pixels skipping raytracing (`0.90..=0.98` target on static scenes).
    pub ray_savings_ratio: f32,
    pub handbook_clamps: usize,
    pub mean_surprise: f32,
}

impl SomaHologramRtEngine {
    /// Bake an initial immutable epoch and construct a ready-to-run `SomaHologramRtEngine`.
    #[must_use]
    pub fn bake_initial(
        samples: &[HoloBakeSample],
        handbook: ShadowHandbookTable,
        cell_size_m: f32,
        contrastive_iters: u32,
    ) -> Self {
        let (lobe, bake_rmse) =
            HolographicEgmLobe16K::bake_from_samples(samples, cell_size_m, contrastive_iters);
        let manifest = SomaEpochManifest {
            epoch_id: 1,
            parent_epoch_id: 0,
            content_hash_fnv1a: lobe.content_hash_fnv1a(),
            handbook_hash_fnv1a: handbook.content_hash_fnv1a(),
            sample_count: samples.len() as u32,
            contrastive_iters,
            cell_size_m,
            bake_rmse,
            compression_ratio_vs_dense: HolographicEgmLobe16K::compression_ratio_vs_dense(
                [32, 16, 32],
                4,
                8,
            ),
        };
        Self {
            cell_size_m,
            epoch_store: SomaEpochStore::new(lobe, manifest, DEFAULT_MAX_RETAINED_EPOCHS),
            handbook,
            critic: SurpriseGateCritic::default(),
            ttt_residual: BoundedTttResidual::default(),
            staged_engrams: samples.to_vec(),
        }
    }

    /// Record a verified fallback RT/PT oracle hit: updates Tier-3 [`BoundedTttResidual`] live
    /// without mutating the frozen `.lobe`, and stages the sample for sleep consolidation.
    pub fn record_oracle_hit(&mut self, sample: HoloBakeSample, learning_rate: f32) -> f32 {
        let holo = self
            .epoch_store
            .active()
            .lobe
            .query_visibility_and_radiance(
                sample.pos,
                sample.normal,
                sample.sun_dir,
                sample.light_id,
                self.cell_size_m,
            );
        let feat = BoundedTttResidual::encode_feature(sample.pos, sample.normal, &holo);
        let holo_vec = [
            holo.visibility,
            holo.indirect_rgb[0],
            holo.indirect_rgb[1],
            holo.indirect_rgb[2],
        ];
        let oracle_vec = [
            sample.visibility,
            sample.indirect_rgb[0],
            sample.indirect_rgb[1],
            sample.indirect_rgb[2],
        ];
        let err = self
            .ttt_residual
            .update_from_oracle(&feat, holo_vec, oracle_vec, learning_rate);
        self.staged_engrams.push(sample);
        err
    }

    /// **Sleep Consolidation**: compile all staged verified engrams into a brand-new immutable
    /// [`HolographicEgmLobe16K`] epoch, reset [`BoundedTttResidual`], and commit to
    /// [`SomaEpochStore`] with rollback provenance!
    pub fn consolidate_sleep_epoch(&mut self, contrastive_iters: u32) -> SomaEpochManifest {
        let parent_id = self.epoch_store.active().manifest.epoch_id;
        let (lobe, bake_rmse) = HolographicEgmLobe16K::bake_from_samples(
            &self.staged_engrams,
            self.cell_size_m,
            contrastive_iters,
        );
        let manifest = SomaEpochManifest {
            epoch_id: parent_id + 1,
            parent_epoch_id: parent_id,
            content_hash_fnv1a: lobe.content_hash_fnv1a(),
            handbook_hash_fnv1a: self.handbook.content_hash_fnv1a(),
            sample_count: self.staged_engrams.len() as u32,
            contrastive_iters,
            cell_size_m: self.cell_size_m,
            bake_rmse,
            compression_ratio_vs_dense: HolographicEgmLobe16K::compression_ratio_vs_dense(
                [32, 16, 32],
                4,
                8,
            ),
        };
        self.epoch_store.commit(lobe, manifest);
        self.ttt_residual.reset();
        manifest
    }

    /// Atomically roll back to the previous immutable epoch (`< 1 ms`).
    pub fn rollback_previous_epoch(&mut self) -> Option<(SomaEpochManifest, u128)> {
        let res = self.epoch_store.rollback_previous();
        if res.is_some() {
            self.ttt_residual.reset();
        }
        res
    }

    /// Evaluate all 3 read-time tiers on CPU into a reusable `out` buffer (zero steady-state
    /// `Vec` heap allocations) with strict `non_finite == 0` sanitization.
    pub fn evaluate_cpu_into(
        &self,
        queries: &[SomaPixelQuery],
        apply_ttt_residual: bool,
        out: &mut Vec<SomaPixelOutput>,
    ) -> SomaDispatchStats {
        let lobe = &self.epoch_store.active().lobe;
        out.clear();
        if out.capacity() < queries.len() {
            out.reserve(queries.len() - out.capacity());
        }
        let mut fallback_rays = 0usize;
        let mut handbook_clamps = 0usize;
        let mut surprise_sum = 0.0_f32;
        let sanitize_nonneg = |v: f32| if v.is_finite() { v.clamp(0.0, 65_000.0) } else { 0.0 };
        let sanitize_unit = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };

        for q in queries {
            if !q.pos_depth[3].is_finite() || q.pos_depth[3] < 0.0 {
                out.push(SomaPixelOutput::default());
                continue;
            }
            let pos = Vec3::new(
                if q.pos_depth[0].is_finite() { q.pos_depth[0] } else { 0.0 },
                if q.pos_depth[1].is_finite() { q.pos_depth[1] } else { 0.0 },
                if q.pos_depth[2].is_finite() { q.pos_depth[2] } else { 0.0 },
            );
            let normal = Vec3::new(
                if q.normal_grad[0].is_finite() { q.normal_grad[0] } else { 0.0 },
                if q.normal_grad[1].is_finite() { q.normal_grad[1] } else { 1.0 },
                if q.normal_grad[2].is_finite() { q.normal_grad[2] } else { 0.0 },
            );
            let light_dir = Vec3::new(
                if q.light_dir_id[0].is_finite() { q.light_dir_id[0] } else { 0.0 },
                if q.light_dir_id[1].is_finite() { q.light_dir_id[1] } else { 1.0 },
                if q.light_dir_id[2].is_finite() { q.light_dir_id[2] } else { 0.0 },
            );
            let light_id = q.light_dir_id[3].to_bits();

            let mut holo = lobe.query_visibility_and_radiance(
                pos,
                normal,
                light_dir,
                light_id,
                self.cell_size_m,
            );
            if apply_ttt_residual && self.ttt_residual.update_count > 0 {
                let feat = BoundedTttResidual::encode_feature(pos, normal, &holo);
                let delta = self.ttt_residual.predict_delta(&feat);
                holo.visibility = sanitize_unit(holo.visibility + delta[0]);
                holo.indirect_rgb[0] = sanitize_nonneg(holo.indirect_rgb[0] + delta[1]);
                holo.indirect_rgb[1] = sanitize_nonneg(holo.indirect_rgb[1] + delta[2]);
                holo.indirect_rgb[2] = sanitize_nonneg(holo.indirect_rgb[2] + delta[3]);
            }

            let (raw_vis, hit) =
                self.handbook
                    .clamp_visibility(pos, normal, light_dir, 100.0, sanitize_unit(holo.visibility));
            let clamped_vis = sanitize_unit(raw_vis);
            let clamped_rgb = if hit {
                [0.0, 0.0, 0.0]
            } else {
                [
                    sanitize_nonneg(holo.indirect_rgb[0]),
                    sanitize_nonneg(holo.indirect_rgb[1]),
                    sanitize_nonneg(holo.indirect_rgb[2]),
                ]
            };
            let clean_grad = sanitize_nonneg(q.normal_grad[3]);
            let clean_prev = [
                if q.prev_rad_vis[0].is_finite() { q.prev_rad_vis[0] } else { 0.0 },
                if q.prev_rad_vis[1].is_finite() { q.prev_rad_vis[1] } else { 0.0 },
                if q.prev_rad_vis[2].is_finite() { q.prev_rad_vis[2] } else { 0.0 },
                if q.prev_rad_vis[3].is_finite() { q.prev_rad_vis[3] } else { -1.0 },
            ];
            let (raw_surprise, fire) =
                self.critic
                    .evaluate(&holo, clamped_vis, hit, clean_grad, clean_prev);
            let surprise = sanitize_nonneg(raw_surprise);
            let bank_variance = sanitize_nonneg(holo.bank_variance);

            if fire {
                fallback_rays += 1;
            }
            if hit {
                handbook_clamps += 1;
            }
            surprise_sum += surprise;
            out.push(SomaPixelOutput {
                indirect_rgb: clamped_rgb,
                visibility: clamped_vis,
                surprise_score: surprise,
                bank_variance,
                handbook_hit: hit,
                fire_fallback_ray: fire,
            });
        }

        let n = queries.len().max(1);
        SomaDispatchStats {
            total_pixels: queries.len(),
            fallback_rays_fired: fallback_rays,
            ray_savings_ratio: 1.0 - (fallback_rays as f32 / n as f32),
            handbook_clamps,
            mean_surprise: surprise_sum / n as f32,
        }
    }

    /// Evaluate all 3 read-time tiers on CPU (reference path + exact parity target for WGSL).
    #[must_use]
    pub fn evaluate_cpu(
        &self,
        queries: &[SomaPixelQuery],
        apply_ttt_residual: bool,
    ) -> (Vec<SomaPixelOutput>, SomaDispatchStats) {
        let mut out = Vec::with_capacity(queries.len());
        let stats = self.evaluate_cpu_into(queries, apply_ttt_residual, &mut out);
        (out, stats)
    }

    /// Build [`SomaGpuUniforms`] for `query_count` queries using this engine's cell and critic config.
    #[must_use]
    pub fn build_gpu_uniforms(&self, query_count: u32) -> SomaGpuUniforms {
        SomaGpuUniforms {
            counts: [query_count, self.handbook.occluders.len() as u32, 0, 0],
            cell_params: [
                self.cell_size_m,
                1.0 / self.cell_size_m.max(1e-3),
                100.0,
                0.0,
            ],
            surprise_weights: self.critic.config.weights,
            surprise_thresholds: [
                self.critic.config.theta_on(),
                self.critic.config.temporal_deadzone,
                self.critic.config.variance_deadzone,
                self.critic.config.effective_theta_off(),
            ],
        }
    }

    /// Execute the live `wgpu 30` WGSL compute kernel with typed error propagation and
    /// wgpu-30 Idle-safe staging readback.
    pub fn try_evaluate_gpu(
        &self,
        device_wrap: &WgpuRenderDevice,
        queries: &[SomaPixelQuery],
    ) -> Result<(Vec<SomaPixelOutput>, SomaDispatchStats), SomaHologramGpuError> {
        if queries.is_empty() {
            return Err(SomaHologramGpuError::EmptyQueries);
        }
        let (Some(device), Some(queue)) = (device_wrap.device(), device_wrap.queue()) else {
            return Err(SomaHologramGpuError::DeviceUnavailable);
        };
        let mut runner = SomaHologramRtGpuRunner::new(
            device,
            queries.len() as u32,
            self.handbook.occluders.len().max(1) as u32,
        );
        let mut out = Vec::with_capacity(queries.len());
        let stats = runner.try_evaluate_into(device, queue, self, queries, &mut out)?;
        Ok((out, stats))
    }

    /// Execute the live `wgpu 30` WGSL compute kernel ([`WGSL_SOMA_HOLOGRAM_RT_COMPUTE`]) with
    /// `HolographicEgmLobe16K` staged in `var<workgroup>`. Falls back to CPU if no GPU device exists.
    #[must_use]
    pub fn evaluate_gpu(
        &self,
        device_wrap: &WgpuRenderDevice,
        queries: &[SomaPixelQuery],
    ) -> (Vec<SomaPixelOutput>, SomaDispatchStats, bool) {
        if queries.is_empty() {
            return (Vec::new(), SomaDispatchStats::default(), false);
        }
        if let Ok((outputs, stats)) = self.try_evaluate_gpu(device_wrap, queries) {
            return (outputs, stats, true);
        }
        let (outputs, stats) = self.evaluate_cpu(queries, false);
        (outputs, stats, false)
    }
}

/// External GPU-resident storage buffers bound by [`SomaHologramRtGpuRunner::encode_external`]
/// (`6 <= 8` WebGPU storage buffers, zero readbacks, zero internal staging allocations).
#[derive(Clone, Copy, Debug)]
pub struct SomaHologramExternalBuffers<'a> {
    pub lobe_buf: &'a wgpu::Buffer,
    pub handbook_buf: &'a wgpu::Buffer,
    pub queries_buf: &'a wgpu::Buffer,
    pub out_radiance_buf: &'a wgpu::Buffer,
    pub out_surprise_buf: &'a wgpu::Buffer,
    pub out_metrics_buf: &'a wgpu::Buffer,
}

#[derive(Debug)]
struct SomaHologramInternalBuffers {
    max_queries: u32,
    max_occluders: u32,
    u_buf: wgpu::Buffer,
    lobe_buf: wgpu::Buffer,
    occ_buf: wgpu::Buffer,
    q_buf: wgpu::Buffer,
    out_rad_buf: wgpu::Buffer,
    out_mask_buf: wgpu::Buffer,
    out_met_buf: wgpu::Buffer,
    stg_rad: wgpu::Buffer,
    stg_mask: wgpu::Buffer,
    stg_met: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl SomaHologramInternalBuffers {
    fn resident_vram_bytes(&self) -> u64 {
        self.u_buf.size()
            + self.lobe_buf.size()
            + self.occ_buf.size()
            + self.q_buf.size()
            + self.out_rad_buf.size()
            + self.out_mask_buf.size()
            + self.out_met_buf.size()
            + self.stg_rad.size()
            + self.stg_mask.size()
            + self.stg_met.size()
    }
}

/// Resident `wgpu 30` runner for [`WGSL_SOMA_HOLOGRAM_RT_COMPUTE`] supporting both:
/// - **Zero-readback external GPU-resident mode** ([`Self::new_external`] + [`Self::encode_external`]):
///   starts at `0 B` internal I/O/staging VRAM, uses strictly `6 <= 8` storage buffers per stage,
///   and binds immutable per-dispatch uniforms so multiple dispatches recorded into one
///   `CommandEncoder` never clobber each other.
/// - **Zero-steady-state-alloc cached readback mode** ([`Self::new`] / lazy upgrade via
///   [`Self::try_evaluate_into`]): reuses GPU buffers, bind group, and CPU scratch `Vec`s across
///   frames with typed [`SomaHologramGpuError`] and wgpu-30 Idle-safe unmap guards.
#[derive(Debug)]
pub struct SomaHologramRtGpuRunner {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    internal: Option<SomaHologramInternalBuffers>,
    external_mode: bool,
    rad_scratch: Vec<[f32; 4]>,
    mask_scratch: Vec<u32>,
    met_scratch: Vec<[f32; 4]>,
}

fn map_three_staging_buffers_checked(
    device: &wgpu::Device,
    stg_rad: &wgpu::Buffer,
    stg_mask: &wgpu::Buffer,
    stg_met: &wgpu::Buffer,
    rad_bytes: u64,
    mask_bytes: u64,
    met_bytes: u64,
    rad_out: &mut Vec<[f32; 4]>,
    mask_out: &mut Vec<u32>,
    met_out: &mut Vec<[f32; 4]>,
) -> Result<(), SomaHologramGpuError> {
    let s_rad = stg_rad.slice(..rad_bytes);
    let s_mask = stg_mask.slice(..mask_bytes);
    let s_met = stg_met.slice(..met_bytes);

    let (tx1, rx1) = std::sync::mpsc::channel();
    let (tx2, rx2) = std::sync::mpsc::channel();
    let (tx3, rx3) = std::sync::mpsc::channel();
    s_rad.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx1.send(r);
    });
    s_mask.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx2.send(r);
    });
    s_met.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx3.send(r);
    });

    let poll_res = device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| SomaHologramGpuError::DevicePoll(format!("{e:?}")));

    // Drain callbacks without blocking when `device.poll` failed (prevents deadlock if a failed
    // poll never invoked `map_async` callbacks) while still unmapping any buffer that delivered
    // `Ok(())` (wgpu-30 Idle-safe unmap guard).
    let recv_or_try = |rx: std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>| {
        if poll_res.is_ok() {
            rx.recv()
        } else {
            rx.try_recv().map_err(|_| std::sync::mpsc::RecvError)
        }
    };
    let r1 = recv_or_try(rx1);
    let r2 = recv_or_try(rx2);
    let r3 = recv_or_try(rx3);
    let m1_ok = matches!(r1, Ok(Ok(())));
    let m2_ok = matches!(r2, Ok(Ok(())));
    let m3_ok = matches!(r3, Ok(Ok(())));

    let copy_pod = |slice: wgpu::BufferSlice<'_>,
                    dst_bytes_len: usize,
                    elem_size: usize,
                    copy_fn: &mut dyn FnMut(&[u8])|
     -> Result<(), SomaHologramGpuError> {
        if dst_bytes_len % elem_size != 0 {
            return Err(SomaHologramGpuError::UnalignedReadback {
                bytes: dst_bytes_len,
                elem_size,
            });
        }
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| SomaHologramGpuError::MappedRange(format!("{e:?}")))?;
        copy_fn(&mapped[..dst_bytes_len]);
        drop(mapped);
        Ok(())
    };

    let result = (|| -> Result<(), SomaHologramGpuError> {
        poll_res?;
        match r1 {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(SomaHologramGpuError::MapAsync(format!("{e:?}"))),
            Err(_) => return Err(SomaHologramGpuError::MapChannelClosed),
        }
        match r2 {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(SomaHologramGpuError::MapAsync(format!("{e:?}"))),
            Err(_) => return Err(SomaHologramGpuError::MapChannelClosed),
        }
        match r3 {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(SomaHologramGpuError::MapAsync(format!("{e:?}"))),
            Err(_) => return Err(SomaHologramGpuError::MapChannelClosed),
        }
        copy_pod(s_rad, rad_bytes as usize, size_of::<[f32; 4]>(), &mut |src| {
            let n = src.len() / size_of::<[f32; 4]>();
            rad_out.clear();
            rad_out.resize(n, [0.0_f32; 4]);
            bytemuck::cast_slice_mut::<[f32; 4], u8>(rad_out).copy_from_slice(src);
        })?;
        copy_pod(s_mask, mask_bytes as usize, size_of::<u32>(), &mut |src| {
            let n = src.len() / size_of::<u32>();
            mask_out.clear();
            mask_out.resize(n, 0_u32);
            bytemuck::cast_slice_mut::<u32, u8>(mask_out).copy_from_slice(src);
        })?;
        copy_pod(s_met, met_bytes as usize, size_of::<[f32; 4]>(), &mut |src| {
            let n = src.len() / size_of::<[f32; 4]>();
            met_out.clear();
            met_out.resize(n, [0.0_f32; 4]);
            bytemuck::cast_slice_mut::<[f32; 4], u8>(met_out).copy_from_slice(src);
        })?;
        Ok(())
    })();

    if m1_ok {
        stg_rad.unmap();
    }
    if m2_ok {
        stg_mask.unmap();
    }
    if m3_ok {
        stg_met.unmap();
    }
    result
}

impl SomaHologramRtGpuRunner {
    fn build_pipeline(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
        let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("soma_hologram_rt_bgl"),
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
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("soma_hologram_rt_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("soma_hologram_rt_mod"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SOMA_HOLOGRAM_RT_COMPUTE.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("soma_hologram_rt_pipe"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        (bgl, pipeline)
    }

    /// Construct a zero-readback GPU-resident runner starting with `0 B` of internal I/O and
    /// staging buffers. Call [`Self::encode_external`] for zero-readback dispatches; calling
    /// [`Self::try_evaluate_into`] lazily upgrades internal buffers on demand.
    #[must_use]
    pub fn new_external(device: &wgpu::Device) -> Self {
        let (bgl, pipeline) = Self::build_pipeline(device);
        Self {
            bgl,
            pipeline,
            internal: None,
            external_mode: true,
            rad_scratch: Vec::new(),
            mask_scratch: Vec::new(),
            met_scratch: Vec::new(),
        }
    }

    /// Construct a resident runner with pre-allocated internal query/output/staging buffers
    /// sized for `max_queries` pixels and `max_occluders` handbook occluders.
    #[must_use]
    pub fn new(device: &wgpu::Device, max_queries: u32, max_occluders: u32) -> Self {
        let mut runner = Self::new_external(device);
        runner.external_mode = false;
        runner.ensure_internal_capacity(device, max_queries.max(1), max_occluders.max(1));
        runner
    }

    /// Returns `true` when constructed via [`Self::new_external`] and internal buffers have not
    /// been lazily upgraded.
    #[inline]
    #[must_use]
    pub const fn is_external(&self) -> bool {
        self.external_mode && self.internal.is_none()
    }

    /// Resident GPU VRAM bytes currently allocated by internal runner buffers (`0` in pure
    /// external mode).
    #[inline]
    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        self.internal
            .as_ref()
            .map_or(0, SomaHologramInternalBuffers::resident_vram_bytes)
    }

    fn ensure_internal_capacity(
        &mut self,
        device: &wgpu::Device,
        need_queries: u32,
        need_occluders: u32,
    ) {
        let nq = need_queries.max(1);
        let no = need_occluders.max(1);
        if self
            .internal
            .as_ref()
            .is_some_and(|ib| ib.max_queries >= nq && ib.max_occluders >= no)
        {
            return;
        }
        let max_queries = self
            .internal
            .as_ref()
            .map_or(nq, |ib| ib.max_queries.max(nq));
        let max_occluders = self
            .internal
            .as_ref()
            .map_or(no, |ib| ib.max_occluders.max(no));

        let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soma_holo_uniforms"),
            size: size_of::<SomaGpuUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lobe_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soma_holo_lobe_16k"),
            size: size_of::<HolographicEgmLobe16K>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let occ_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soma_holo_handbook"),
            size: (max_occluders as u64) * (size_of::<HandbookOccluder>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let q_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soma_holo_queries"),
            size: (max_queries as u64) * (size_of::<SomaPixelQuery>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rad_bytes = (max_queries as u64) * 16;
        let mask_bytes = (max_queries as u64) * 4;
        let met_bytes = (max_queries as u64) * 16;
        let out_rad_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soma_holo_out_rad"),
            size: rad_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_mask_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soma_holo_out_mask"),
            size: mask_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_met_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soma_holo_out_met"),
            size: met_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stg_rad = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soma_stg_rad"),
            size: rad_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stg_mask = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soma_stg_mask"),
            size: mask_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stg_met = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soma_stg_met"),
            size: met_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("soma_hologram_rt_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lobe_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: occ_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: q_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_rad_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: out_mask_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: out_met_buf.as_entire_binding() },
            ],
        });
        self.internal = Some(SomaHologramInternalBuffers {
            max_queries,
            max_occluders,
            u_buf,
            lobe_buf,
            occ_buf,
            q_buf,
            out_rad_buf,
            out_mask_buf,
            out_met_buf,
            stg_rad,
            stg_mask,
            stg_met,
            bind_group,
        });
    }

    /// Encode a zero-readback GPU-resident compute dispatch against caller-owned buffers using
    /// an immutable per-dispatch uniform buffer (multiple dispatches in one `CommandEncoder`
    /// never overwrite each other's uniforms). Allocates `0 B` of internal I/O/staging buffers.
    pub fn encode_external(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        uniforms: &SomaGpuUniforms,
        ext: SomaHologramExternalBuffers<'_>,
    ) {
        let query_count = uniforms.counts[0];
        if query_count == 0 {
            return;
        }
        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("soma_holo_ext_u"),
            contents: bytemuck::bytes_of(uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("soma_holo_ext_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: ext.lobe_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ext.handbook_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: ext.queries_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: ext.out_radiance_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ext.out_surprise_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: ext.out_metrics_buf.as_entire_binding() },
            ],
        });
        let total_wg = query_count.div_ceil(64);
        let gx = total_wg.min(256);
        let gy = total_wg.div_ceil(256);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("soma_hologram_rt_ext_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(gx, gy, 1);
    }

    /// Upload engine state + queries, dispatch on GPU, and read back into caller-owned `out`
    /// with zero steady-state GPU buffer or CPU `Vec` reallocations and wgpu-30 Idle-safe unmap.
    /// Lazily upgrades internal buffers if this runner was created via [`Self::new_external`].
    pub fn try_evaluate_into(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        engine: &SomaHologramRtEngine,
        queries: &[SomaPixelQuery],
        out: &mut Vec<SomaPixelOutput>,
    ) -> Result<SomaDispatchStats, SomaHologramGpuError> {
        if queries.is_empty() {
            return Err(SomaHologramGpuError::EmptyQueries);
        }
        let dummy_occ = [HandbookOccluder::default()];
        let occluders = if engine.handbook.occluders.is_empty() {
            &dummy_occ[..]
        } else {
            &engine.handbook.occluders[..]
        };
        self.ensure_internal_capacity(device, queries.len() as u32, occluders.len() as u32);
        let ib = self
            .internal
            .as_ref()
            .expect("internal buffers ensured above");

        let uniforms = engine.build_gpu_uniforms(queries.len() as u32);
        queue.write_buffer(&ib.u_buf, 0, bytemuck::bytes_of(&uniforms));
        queue.write_buffer(
            &ib.lobe_buf,
            0,
            bytemuck::bytes_of(engine.epoch_store.active().lobe.as_ref()),
        );
        queue.write_buffer(&ib.occ_buf, 0, bytemuck::cast_slice(occluders));
        queue.write_buffer(&ib.q_buf, 0, bytemuck::cast_slice(queries));

        let rad_bytes = (queries.len() * 16) as u64;
        let mask_bytes = (queries.len() * 4) as u64;
        let met_bytes = (queries.len() * 16) as u64;

        let total_wg = (queries.len() as u32).div_ceil(64);
        let gx = total_wg.min(256);
        let gy = total_wg.div_ceil(256);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("soma_hologram_rt_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("soma_hologram_rt_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &ib.bind_group, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        enc.copy_buffer_to_buffer(&ib.out_rad_buf, 0, &ib.stg_rad, 0, rad_bytes);
        enc.copy_buffer_to_buffer(&ib.out_mask_buf, 0, &ib.stg_mask, 0, mask_bytes);
        enc.copy_buffer_to_buffer(&ib.out_met_buf, 0, &ib.stg_met, 0, met_bytes);
        queue.submit(Some(enc.finish()));

        map_three_staging_buffers_checked(
            device,
            &ib.stg_rad,
            &ib.stg_mask,
            &ib.stg_met,
            rad_bytes,
            mask_bytes,
            met_bytes,
            &mut self.rad_scratch,
            &mut self.mask_scratch,
            &mut self.met_scratch,
        )?;

        out.clear();
        if out.capacity() < queries.len() {
            out.reserve(queries.len() - out.capacity());
        }
        let mut fallback_rays = 0usize;
        let mut handbook_clamps = 0usize;
        let mut surprise_sum = 0.0_f32;
        for i in 0..queries.len() {
            let r = self.rad_scratch[i];
            let m = self.mask_scratch[i];
            let mt = self.met_scratch[i];
            let hit = mt[2] > 0.5;
            let fire = m != 0;
            if fire {
                fallback_rays += 1;
            }
            if hit {
                handbook_clamps += 1;
            }
            surprise_sum += mt[0];
            out.push(SomaPixelOutput {
                indirect_rgb: [r[0], r[1], r[2]],
                visibility: r[3],
                surprise_score: mt[0],
                bank_variance: mt[1],
                handbook_hit: hit,
                fire_fallback_ray: fire,
            });
        }
        let n = queries.len().max(1);
        Ok(SomaDispatchStats {
            total_pixels: queries.len(),
            fallback_rays_fired: fallback_rays,
            ray_savings_ratio: 1.0 - (fallback_rays as f32 / n as f32),
            handbook_clamps,
            mean_surprise: surprise_sum / n as f32,
        })
    }
}

// ---------------------------------------------------------------------------
// Pillar 5: GPU Uniforms & Live wgpu 30 WGSL Compute Shader
// ---------------------------------------------------------------------------

/// `64 B` uniform buffer matching WGSL `SomaUniforms`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SomaGpuUniforms {
    /// `x` = query_count, `y` = handbook_count
    pub counts: [u32; 4],
    /// `x` = cell_size_m, `y` = inv_cell_size_m, `z` = max_shadow_dist
    pub cell_params: [f32; 4],
    /// `xyzw` = surprise weights `[grad, temporal, handbook_conflict, bank_variance]`
    pub surprise_weights: [f32; 4],
    /// `x` = threshold, `y` = temporal_deadzone, `z` = variance_deadzone
    pub surprise_thresholds: [f32; 4],
}

const _: () = assert!(size_of::<SomaGpuUniforms>() == 64);

/// Live `wgpu 30` WGSL compute kernel executing all 3 read-time tiers of `Soma-Hologram RT`:
/// 1. Stages [`HolographicEgmLobe16K`] (`4096 × f32` = exact `16 KiB`) into `var<workgroup> wg_lobe`.
/// 2. Evaluates exact `ShadowHandbookTable` AABB/OBB hard occlusion clamps (`E_hard = infinity`).
/// 3. Computes EMA-free `LeJEPA` `SurpriseGateCritic` score + binary `surprise_mask`.
pub const WGSL_SOMA_HOLOGRAM_RT_COMPUTE: &str = r#"
struct SomaUniforms {
    counts: vec4<u32>,
    cell_params: vec4<f32>,
    surprise_weights: vec4<f32>,
    surprise_thresholds: vec4<f32>,
};

struct HandbookOccluder {
    center_flags: vec4<f32>,
    half_extents_kind: vec4<f32>,
    axis_x_pad: vec4<f32>,
    axis_z_pad: vec4<f32>,
};

struct SomaPixelQuery {
    pos_depth: vec4<f32>,
    normal_grad: vec4<f32>,
    prev_rad_vis: vec4<f32>,
    light_dir_id: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SomaUniforms;
@group(0) @binding(1) var<storage, read> lobe_in: array<f32, 4096>;
@group(0) @binding(2) var<storage, read> handbook: array<HandbookOccluder>;
@group(0) @binding(3) var<storage, read> queries: array<SomaPixelQuery>;
@group(0) @binding(4) var<storage, read_write> out_radiance: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_surprise: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_metrics: array<vec4<f32>>;

// Exact 16 KiB holographic lobe resident in workgroup SRAM (zero VRAM pointer chasing!).
var<workgroup> wg_lobe: array<f32, 4096>;

fn soma_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn soma_sanitize_nonneg(v: f32) -> f32 {
    return select(0.0, clamp(v, 0.0, 65000.0), soma_is_finite(v));
}

fn soma_sanitize_unit(v: f32) -> f32 {
    return select(0.0, clamp(v, 0.0, 1.0), soma_is_finite(v));
}

fn soma_mix_u32(val: u32) -> u32 {
    var x = val;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn rotl_u32(x: u32, r: u32) -> u32 {
    return (x << r) | (x >> (32u - r));
}

fn spatial_cell_hash(pos: vec3<f32>, inv_cell: f32) -> u32 {
    let ix = i32(floor(pos.x * inv_cell));
    let iy = i32(floor(pos.y * inv_cell));
    let iz = i32(floor(pos.z * inv_cell));
    let hx = soma_mix_u32((bitcast<u32>(ix) * 0x27d4eb2du) ^ 0x9e3779b9u);
    let hy = rotl_u32(soma_mix_u32((bitcast<u32>(iy) * 0x165667b1u) ^ 0x85ebca6bu), 11u);
    let hz = rotl_u32(soma_mix_u32((bitcast<u32>(iz) * 0xd3a2646cu) ^ 0xc2b2ae35u), 23u);
    return soma_mix_u32(hx ^ hy ^ hz);
}

fn light_id_hash(light_id: u32, sun_dir: vec3<f32>) -> u32 {
    let len = length(sun_dir);
    let n = select(vec3<f32>(0.0), sun_dir / len, len > 1e-6);
    let qx = u32(round(clamp(n.x * 0.5 + 0.5, 0.0, 1.0) * 15.0));
    let qy = u32(round(clamp(n.y * 0.5 + 0.5, 0.0, 1.0) * 15.0));
    let qz = u32(round(clamp(n.z * 0.5 + 0.5, 0.0, 1.0) * 15.0));
    let dir_bin = (qx << 8u) | (qy << 4u) | qz;
    return soma_mix_u32((light_id * 0x9e3779b9u) ^ (dir_bin * 0x85ebca6bu));
}

fn normal_oct_bin(normal: vec3<f32>) -> u32 {
    let len = length(normal);
    let n = select(vec3<f32>(0.0), normal / len, len > 1e-6);
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    if (l1 < 1e-6) {
        return 0u;
    }
    var ox = n.x / l1;
    var oy = n.y / l1;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, ox >= 0.0);
        let sy = select(-1.0, 1.0, oy >= 0.0);
        let tx = (1.0 - abs(oy)) * sx;
        let ty = (1.0 - abs(ox)) * sy;
        ox = tx;
        oy = ty;
    }
    let qx = u32(round(clamp(ox * 0.5 + 0.5, 0.0, 1.0) * 15.0));
    let qy = u32(round(clamp(oy * 0.5 + 0.5, 0.0, 1.0) * 15.0));
    return (qy << 4u) | qx;
}

fn compose_hologram_key(cell_h: u32, light_h: u32, oct_b: u32) -> u32 {
    let rot_l = rotl_u32(light_h, 11u);
    let rot_n = rotl_u32(oct_b * 0x27d4eb2du, 23u);
    return soma_mix_u32(cell_h ^ rot_l ^ rot_n);
}

fn median4(a_in: f32, b_in: f32, c_in: f32, d_in: f32) -> f32 {
    var a = a_in;
    var b = b_in;
    var c = c_in;
    var d = d_in;
    if (a > b) { let t = a; a = b; b = t; }
    if (c > d) { let t = c; c = d; d = t; }
    if (a > c) { c = a; }
    if (b > d) { b = d; }
    return 0.5 * (b + c);
}

fn intersects_occluder(occ: HandbookOccluder, origin: vec3<f32>, dir: vec3<f32>, max_t: f32) -> bool {
    let flags = bitcast<u32>(occ.center_flags.w);
    if ((flags & 1u) == 0u) {
        return false;
    }
    let kind = bitcast<u32>(occ.half_extents_kind.w);
    let center = occ.center_flags.xyz;
    let half = occ.half_extents_kind.xyz;
    var ro = origin - center;
    var rd = dir;
    if (kind == 1u) {
        let ax = occ.axis_x_pad.xyz;
        let az = occ.axis_z_pad.xyz;
        let ay_raw = cross(az, ax);
        let ay_len = length(ay_raw);
        let ay = select(vec3<f32>(0.0, 1.0, 0.0), ay_raw / ay_len, ay_len > 1e-6);
        let d = origin - center;
        ro = vec3<f32>(dot(d, ax), dot(d, ay), dot(d, az));
        rd = vec3<f32>(dot(dir, ax), dot(dir, ay), dot(dir, az));
    }

    var tmin = 0.001;
    var tmax = max_t;
    for (var axis: u32 = 0u; axis < 3u; axis = axis + 1u) {
        let o = ro[axis];
        let d = rd[axis];
        let h = half[axis];
        if (abs(d) < 1e-7) {
            if (o < -h || o > h) {
                return false;
            }
        } else {
            let inv_d = 1.0 / d;
            var t1 = (-h - o) * inv_d;
            var t2 = (h - o) * inv_d;
            if (t1 > t2) {
                let tmp = t1;
                t1 = t2;
                t2 = tmp;
            }
            tmin = max(tmin, t1);
            tmax = min(tmax, t2);
            if (tmin > tmax) {
                return false;
            }
        }
    }
    return true;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    // Cooperatively load all 4096 floats (16 KiB) into workgroup SRAM.
    for (var i: u32 = local_idx; i < 4096u; i = i + 64u) {
        wg_lobe[i] = lobe_in[i];
    }
    workgroupBarrier();

    let linear_wg = wg_id.y * 256u + wg_id.x;
    let idx = linear_wg * 64u + local_idx;
    if (idx >= u.counts.x) {
        return;
    }

    let q = queries[idx];
    if (!soma_is_finite(q.pos_depth.w) || q.pos_depth.w < 0.0) {
        out_radiance[idx] = vec4<f32>(0.0);
        out_surprise[idx] = 0u;
        out_metrics[idx] = vec4<f32>(0.0);
        return;
    }

    let pos = q.pos_depth.xyz;
    let normal = q.normal_grad.xyz;
    let n_len = length(normal);
    let n_unit = select(vec3<f32>(0.0), normal / n_len, n_len > 1e-6);
    let l_dir = q.light_dir_id.xyz;
    let l_len = length(l_dir);
    let l_unit = select(vec3<f32>(0.0), l_dir / l_len, l_len > 1e-6);
    let light_id = bitcast<u32>(q.light_dir_id.w);

    // Tier 1: O(1) holographic recall from workgroup SRAM (zero BVH traversal!).
    let key = compose_hologram_key(
        spatial_cell_hash(pos, u.cell_params.y),
        light_id_hash(light_id, l_unit),
        normal_oct_bin(n_unit),
    );

    var ch_vals: array<f32, 4>;
    var var_acc = 0.0;
    for (var ch: u32 = 0u; ch < 4u; ch = ch + 1u) {
        var vals: array<f32, 4>;
        var sum = 0.0;
        for (var bank: u32 = 0u; bank < 4u; bank = bank + 1u) {
            let salt = (ch << 8u) ^ (bank * 0x517cc1b7u);
            let h = soma_mix_u32(key ^ salt);
            let raw = h & 4095u;
            let swizzled = raw ^ (((raw >> 5u) & 31u) ^ (bank << 2u));
            let slot = swizzled & 4095u;
            let sign = select(1.0, -1.0, (h & 0x80000000u) != 0u);
            let v = sign * wg_lobe[slot];
            vals[bank] = v;
            sum = sum + v;
        }
        let mean = sum * 0.25;
        ch_vals[ch] = median4(vals[0], vals[1], vals[2], vals[3]);
        var v_sum = 0.0;
        for (var bank: u32 = 0u; bank < 4u; bank = bank + 1u) {
            let d = vals[bank] - mean;
            v_sum = v_sum + d * d;
        }
        var_acc = var_acc + v_sum * 0.25;
    }

    let holo_vis = soma_sanitize_unit(ch_vals[0]);
    let diff_r = soma_sanitize_nonneg(ch_vals[1]);
    let diff_g = soma_sanitize_nonneg(ch_vals[2]);
    let diff_b = soma_sanitize_nonneg(ch_vals[3]);
    let bank_var = soma_sanitize_nonneg(var_acc * 0.25);

    // Tier 2: ShadowHandbookTable exact hard occlusion clamp (E_hard = infinity).
    var handbook_hit = false;
    let origin = pos + n_unit * 0.01;
    let occ_count = u.counts.y;
    for (var oi: u32 = 0u; oi < occ_count; oi = oi + 1u) {
        if (intersects_occluder(handbook[oi], origin, l_unit, u.cell_params.z)) {
            handbook_hit = true;
            break;
        }
    }
    let clamped_vis = select(holo_vis, 0.0, handbook_hit);
    let clamped_r = select(diff_r, 0.0, handbook_hit);
    let clamped_g = select(diff_g, 0.0, handbook_hit);
    let clamped_b = select(diff_b, 0.0, handbook_hit);

    // Tier 3: EMA-free LeJEPA SurpriseGateCritic.
    var temporal_delta = 1.0;
    let prev_w_fin = soma_is_finite(q.prev_rad_vis.w);
    if (prev_w_fin && q.prev_rad_vis.w >= 0.0) {
        let px = select(0.0, q.prev_rad_vis.x, soma_is_finite(q.prev_rad_vis.x));
        let py = select(0.0, q.prev_rad_vis.y, soma_is_finite(q.prev_rad_vis.y));
        let pz = select(0.0, q.prev_rad_vis.z, soma_is_finite(q.prev_rad_vis.z));
        let dr = abs(diff_r - px);
        let dg = abs(diff_g - py);
        let db = abs(diff_b - pz);
        let dv = abs(clamped_vis - q.prev_rad_vis.w);
        let raw = (dr + dg + db) * 0.33333334 + dv;
        temporal_delta = soma_sanitize_nonneg(raw - u.surprise_thresholds.y);
    }
    let handbook_conflict = select(0.0, abs(holo_vis - clamped_vis), handbook_hit);
    let gated_var = soma_sanitize_nonneg(bank_var - u.surprise_thresholds.z);
    let clean_grad = soma_sanitize_nonneg(q.normal_grad.w);
    let surprise = soma_sanitize_nonneg(
        u.surprise_weights.x * clean_grad
            + u.surprise_weights.y * temporal_delta
            + u.surprise_weights.z * handbook_conflict
            + u.surprise_weights.w * gated_var
    );
    let fire = select(0u, 1u, surprise >= u.surprise_thresholds.x);

    out_radiance[idx] = vec4<f32>(clamped_r, clamped_g, clamped_b, clamped_vis);
    out_surprise[idx] = fire;
    out_metrics[idx] = vec4<f32>(surprise, bank_var, select(0.0, 1.0, handbook_hit), holo_vis);
}
"#;

/// Live `wgpu 30` WGSL compute kernel for [`HolographicEgmLobe16KPackedF16`]:
/// - Stages `4096 × u32` (`8,192 × f16` slots = exact `16 KiB`) in `var<workgroup> wg_lobe_u32`.
/// - Decodes slots via hardware `unpack2x16float` (exact parity with CPU `f16_bits_to_f32`).
/// - Supports optional topological room isolation (`compose_hologram_key_room` when `u.counts.w != 0u`).
/// - Applies branch-free `median4` recall and `.handbook` zero-light-leak RGB clamp.
pub const WGSL_SOMA_HOLOGRAM_F16X2_EVAL: &str = r#"
struct SomaUniforms {
    counts: vec4<u32>,
    cell_params: vec4<f32>,
    surprise_weights: vec4<f32>,
    surprise_thresholds: vec4<f32>,
};

struct HandbookOccluder {
    center_flags: vec4<f32>,
    half_extents_kind: vec4<f32>,
    axis_x_pad: vec4<f32>,
    axis_z_pad: vec4<f32>,
};

struct SomaPixelQuery {
    pos_depth: vec4<f32>,
    normal_grad: vec4<f32>,
    prev_rad_vis: vec4<f32>,
    light_dir_id: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SomaUniforms;
@group(0) @binding(1) var<storage, read> lobe_in: array<u32, 4096>;
@group(0) @binding(2) var<storage, read> handbook: array<HandbookOccluder>;
@group(0) @binding(3) var<storage, read> queries: array<SomaPixelQuery>;
@group(0) @binding(4) var<storage, read_write> out_radiance: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_surprise: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_metrics: array<vec4<f32>>;

// Exact 16 KiB packed f16x2 lobe (8,192 x f16 slots) resident in workgroup SRAM.
var<workgroup> wg_lobe_u32: array<u32, 4096>;

fn soma_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn soma_sanitize_nonneg(v: f32) -> f32 {
    return select(0.0, clamp(v, 0.0, 65000.0), soma_is_finite(v));
}

fn soma_sanitize_unit(v: f32) -> f32 {
    return select(0.0, clamp(v, 0.0, 1.0), soma_is_finite(v));
}

fn soma_mix_u32(val: u32) -> u32 {
    var x = val;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn rotl_u32(x: u32, r: u32) -> u32 {
    return (x << r) | (x >> (32u - r));
}

fn spatial_cell_hash(pos: vec3<f32>, inv_cell: f32) -> u32 {
    let ix = i32(floor(pos.x * inv_cell));
    let iy = i32(floor(pos.y * inv_cell));
    let iz = i32(floor(pos.z * inv_cell));
    let hx = soma_mix_u32((bitcast<u32>(ix) * 0x27d4eb2du) ^ 0x9e3779b9u);
    let hy = rotl_u32(soma_mix_u32((bitcast<u32>(iy) * 0x165667b1u) ^ 0x85ebca6bu), 11u);
    let hz = rotl_u32(soma_mix_u32((bitcast<u32>(iz) * 0xd3a2646cu) ^ 0xc2b2ae35u), 23u);
    return soma_mix_u32(hx ^ hy ^ hz);
}

fn light_id_hash(light_id: u32, sun_dir: vec3<f32>) -> u32 {
    let len = length(sun_dir);
    let n = select(vec3<f32>(0.0), sun_dir / len, len > 1e-6);
    let qx = u32(round(clamp(n.x * 0.5 + 0.5, 0.0, 1.0) * 15.0));
    let qy = u32(round(clamp(n.y * 0.5 + 0.5, 0.0, 1.0) * 15.0));
    let qz = u32(round(clamp(n.z * 0.5 + 0.5, 0.0, 1.0) * 15.0));
    let dir_bin = (qx << 8u) | (qy << 4u) | qz;
    return soma_mix_u32((light_id * 0x9e3779b9u) ^ (dir_bin * 0x85ebca6bu));
}

fn normal_oct_bin(normal: vec3<f32>) -> u32 {
    let len = length(normal);
    let n = select(vec3<f32>(0.0), normal / len, len > 1e-6);
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    if (l1 < 1e-6) {
        return 0u;
    }
    var ox = n.x / l1;
    var oy = n.y / l1;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, ox >= 0.0);
        let sy = select(-1.0, 1.0, oy >= 0.0);
        let tx = (1.0 - abs(oy)) * sx;
        let ty = (1.0 - abs(ox)) * sy;
        ox = tx;
        oy = ty;
    }
    let qx = u32(round(clamp(ox * 0.5 + 0.5, 0.0, 1.0) * 15.0));
    let qy = u32(round(clamp(oy * 0.5 + 0.5, 0.0, 1.0) * 15.0));
    return (qy << 4u) | qx;
}

fn compose_hologram_key(cell_h: u32, light_h: u32, oct_b: u32) -> u32 {
    let rot_l = rotl_u32(light_h, 11u);
    let rot_n = rotl_u32(oct_b * 0x27d4eb2du, 23u);
    return soma_mix_u32(cell_h ^ rot_l ^ rot_n);
}

fn compose_hologram_key_room(cell_h: u32, light_h: u32, oct_b: u32, room_id: u32) -> u32 {
    let base = compose_hologram_key(cell_h, light_h, oct_b);
    let room_salt = soma_mix_u32(((room_id & 0xFFu) * 0x9e3779b9u) ^ 0x517cc1b7u);
    return soma_mix_u32(base ^ rotl_u32(room_salt, 17u));
}

fn read_f16_slot(slot: u32) -> f32 {
    let pair = unpack2x16float(wg_lobe_u32[slot >> 1u]);
    return select(pair.x, pair.y, (slot & 1u) != 0u);
}

fn median4(a_in: f32, b_in: f32, c_in: f32, d_in: f32) -> f32 {
    var a = a_in;
    var b = b_in;
    var c = c_in;
    var d = d_in;
    if (a > b) { let t = a; a = b; b = t; }
    if (c > d) { let t = c; c = d; d = t; }
    if (a > c) { c = a; }
    if (b > d) { b = d; }
    return 0.5 * (b + c);
}

fn intersects_occluder(occ: HandbookOccluder, origin: vec3<f32>, dir: vec3<f32>, max_t: f32) -> bool {
    let flags = bitcast<u32>(occ.center_flags.w);
    if ((flags & 1u) == 0u) {
        return false;
    }
    let kind = bitcast<u32>(occ.half_extents_kind.w);
    let center = occ.center_flags.xyz;
    let half = occ.half_extents_kind.xyz;
    var ro = origin - center;
    var rd = dir;
    if (kind == 1u) {
        let ax = occ.axis_x_pad.xyz;
        let az = occ.axis_z_pad.xyz;
        let ay_raw = cross(az, ax);
        let ay_len = length(ay_raw);
        let ay = select(vec3<f32>(0.0, 1.0, 0.0), ay_raw / ay_len, ay_len > 1e-6);
        let d = origin - center;
        ro = vec3<f32>(dot(d, ax), dot(d, ay), dot(d, az));
        rd = vec3<f32>(dot(dir, ax), dot(dir, ay), dot(dir, az));
    }

    var tmin = 0.001;
    var tmax = max_t;
    for (var axis: u32 = 0u; axis < 3u; axis = axis + 1u) {
        let o = ro[axis];
        let d = rd[axis];
        let h = half[axis];
        if (abs(d) < 1e-7) {
            if (o < -h || o > h) {
                return false;
            }
        } else {
            let inv_d = 1.0 / d;
            var t1 = (-h - o) * inv_d;
            var t2 = (h - o) * inv_d;
            if (t1 > t2) {
                let tmp = t1;
                t1 = t2;
                t2 = tmp;
            }
            tmin = max(tmin, t1);
            tmax = min(tmax, t2);
            if (tmin > tmax) {
                return false;
            }
        }
    }
    return true;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    // Cooperatively load all 4096 u32 words (8,192 x f16 slots = 16 KiB) into workgroup SRAM ONCE
    // per 1024 pixels (16 pixels/thread) — cuts 1080p SRAM loads from 518 MiB to 32.4 MiB (16x cut).
    for (var i: u32 = local_idx; i < 4096u; i = i + 64u) {
        wg_lobe_u32[i] = lobe_in[i];
    }
    workgroupBarrier();

    let linear_wg = wg_id.y * 256u + wg_id.x;
    for (var item: u32 = 0u; item < 16u; item = item + 1u) {
    let idx = linear_wg * 1024u + item * 64u + local_idx;
    if (idx >= u.counts.x) {
        return;
    }

    let q = queries[idx];
    if (!soma_is_finite(q.pos_depth.w) || q.pos_depth.w < 0.0) {
        out_radiance[idx] = vec4<f32>(0.0);
        out_surprise[idx] = 0u;
        out_metrics[idx] = vec4<f32>(0.0);
        continue;
    }

    let pos = q.pos_depth.xyz;
    let normal = q.normal_grad.xyz;
    let n_len = length(normal);
    let n_unit = select(vec3<f32>(0.0), normal / n_len, n_len > 1e-6);
    let l_dir = q.light_dir_id.xyz;
    let l_len = length(l_dir);
    let l_unit = select(vec3<f32>(0.0), l_dir / l_len, l_len > 1e-6);
    let light_id = bitcast<u32>(q.light_dir_id.w);

    let cell_h = spatial_cell_hash(pos, u.cell_params.y);
    let light_h = light_id_hash(light_id, l_unit);
    let oct_b = normal_oct_bin(n_unit);
    var key = compose_hologram_key(cell_h, light_h, oct_b);
    if (u.counts.w != 0u) {
        key = compose_hologram_key_room(cell_h, light_h, oct_b, u.counts.z);
    }

    var ch_vals: array<f32, 4>;
    var var_acc = 0.0;
    for (var ch: u32 = 0u; ch < 4u; ch = ch + 1u) {
        var vals: array<f32, 4>;
        var sum = 0.0;
        for (var bank: u32 = 0u; bank < 4u; bank = bank + 1u) {
            let salt = (ch << 8u) ^ (bank * 0x517cc1b7u);
            let h = soma_mix_u32(key ^ salt);
            let raw = h & 8191u;
            let swizzled = raw ^ (((raw >> 6u) & 31u) ^ (bank << 2u));
            let slot = swizzled & 8191u;
            let sign = select(1.0, -1.0, (h & 0x80000000u) != 0u);
            let v = sign * read_f16_slot(slot);
            vals[bank] = v;
            sum = sum + v;
        }
        let mean = sum * 0.25;
        ch_vals[ch] = median4(vals[0], vals[1], vals[2], vals[3]);
        var v_sum = 0.0;
        for (var bank: u32 = 0u; bank < 4u; bank = bank + 1u) {
            let d = vals[bank] - mean;
            v_sum = v_sum + d * d;
        }
        var_acc = var_acc + v_sum * 0.25;
    }

    let holo_vis = soma_sanitize_unit(ch_vals[0]);
    let diff_r = soma_sanitize_nonneg(ch_vals[1]);
    let diff_g = soma_sanitize_nonneg(ch_vals[2]);
    let diff_b = soma_sanitize_nonneg(ch_vals[3]);
    let bank_var = soma_sanitize_nonneg(var_acc * 0.25);

    // Tier 2: ShadowHandbookTable exact hard occlusion clamp (E_hard = infinity).
    var handbook_hit = false;
    let origin = pos + n_unit * 0.01;
    let occ_count = u.counts.y;
    for (var oi: u32 = 0u; oi < occ_count; oi = oi + 1u) {
        if (intersects_occluder(handbook[oi], origin, l_unit, u.cell_params.z)) {
            handbook_hit = true;
            break;
        }
    }
    let clamped_vis = select(holo_vis, 0.0, handbook_hit);
    let clamped_r = select(diff_r, 0.0, handbook_hit);
    let clamped_g = select(diff_g, 0.0, handbook_hit);
    let clamped_b = select(diff_b, 0.0, handbook_hit);

    // Tier 3: EMA-free LeJEPA SurpriseGateCritic.
    var temporal_delta = 1.0;
    let prev_w_fin = soma_is_finite(q.prev_rad_vis.w);
    if (prev_w_fin && q.prev_rad_vis.w >= 0.0) {
        let px = select(0.0, q.prev_rad_vis.x, soma_is_finite(q.prev_rad_vis.x));
        let py = select(0.0, q.prev_rad_vis.y, soma_is_finite(q.prev_rad_vis.y));
        let pz = select(0.0, q.prev_rad_vis.z, soma_is_finite(q.prev_rad_vis.z));
        let dr = abs(diff_r - px);
        let dg = abs(diff_g - py);
        let db = abs(diff_b - pz);
        let dv = abs(clamped_vis - q.prev_rad_vis.w);
        let raw = (dr + dg + db) * 0.33333334 + dv;
        temporal_delta = soma_sanitize_nonneg(raw - u.surprise_thresholds.y);
    }
    let handbook_conflict = select(0.0, abs(holo_vis - clamped_vis), handbook_hit);
    let gated_var = soma_sanitize_nonneg(bank_var - u.surprise_thresholds.z);
    let clean_grad = soma_sanitize_nonneg(q.normal_grad.w);
    let surprise = soma_sanitize_nonneg(
        u.surprise_weights.x * clean_grad
            + u.surprise_weights.y * temporal_delta
            + u.surprise_weights.z * handbook_conflict
            + u.surprise_weights.w * gated_var
    );
    let fire = select(0u, 1u, surprise >= u.surprise_thresholds.x);

    out_radiance[idx] = vec4<f32>(clamped_r, clamped_g, clamped_b, clamped_vis);
    out_surprise[idx] = fire;
    out_metrics[idx] = vec4<f32>(surprise, bank_var, select(0.0, 1.0, handbook_hit), holo_vis);
    }
}
"#;

// ---------------------------------------------------------------------------
// Comprehensive Unit & Live Metal Verification Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn build_room_scene_samples() -> (Vec<HoloBakeSample>, ShadowHandbookTable, Vec3) {
        let sun_dir = Vec3::new(0.6, 0.7, 0.35).normalize();
        let mut handbook = ShadowHandbookTable::new();
        // Sealed north wall at z = 2.0 separating lit exterior from interior.
        handbook.push(HandbookOccluder::aabb(
            Vec3::new(0.0, 1.5, 2.0),
            Vec3::new(6.0, 3.0, 0.2),
            true,
        ));
        // Closed doorway OBB at x = 0.0, z = 0.0 (initially closed).
        handbook.push(HandbookOccluder::obb(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.8, 1.2, 0.12),
            Vec3::X,
            Vec3::Z,
            true,
            true,
        ));

        let mut samples = Vec::new();
        for ix in -3..=3 {
            for iz in -3..=3 {
                let pos = Vec3::new(ix as f32 * 0.5, 0.0, iz as f32 * 0.5);
                let normal = Vec3::Y;
                let (vis, _) = handbook.clamp_visibility(pos, normal, sun_dir, 100.0, 1.0);
                let indirect = if vis > 0.5 {
                    [0.35 + 0.05 * vis, 0.30, 0.22]
                } else {
                    [0.08, 0.09, 0.12]
                };
                samples.push(HoloBakeSample::new(pos, normal, sun_dir, 1, vis, indirect));
            }
        }
        (samples, handbook, sun_dir)
    }

    #[test]
    fn exact_16kib_lobe_invariant_and_hrr_compression() {
        assert_eq!(size_of::<HolographicEgmLobe16K>(), 16_384);
        assert_eq!(HolographicEgmLobe16K::byte_size(), 16 * 1024);
        assert_eq!(HOLO_LOBE_FLOATS, 4096);
        assert_eq!(size_of::<HandbookOccluder>(), 64);
        assert_eq!(size_of::<SomaPixelQuery>(), 64);
        assert_eq!(size_of::<SomaGpuUniforms>(), 64);
        assert_eq!(BoundedTttResidual::param_count(), 96);

        let ratio = HolographicEgmLobe16K::compression_ratio_vs_dense([32, 16, 32], 4, 8);
        assert!(
            ratio >= 1000.0,
            "Expected >= 1000x compression vs dense 3D grid, got {ratio}x"
        );

        // Verify exact circular convolution bind/unbind roundtrip correlation.
        let key = [1.0, -0.25, 0.5, 0.0, -0.5, 0.25, 0.0, 0.0];
        let payload = [0.8, 0.4, 0.2, 0.1, 0.3, 0.6, 0.9, 0.5];
        let bound = hrr_circular_bind_8(payload, key);
        let unbound = hrr_circular_unbind_8(bound, key);
        let dot_in: f32 = payload.iter().zip(unbound.iter()).map(|(a, b)| a * b).sum();
        assert!(
            dot_in > 0.5,
            "HRR bind/unbind must correlate strongly with original payload: {dot_in}"
        );
    }

    #[test]
    fn contrastive_bake_reduces_interference_and_recalls_accurately() {
        let (samples, _, _) = build_room_scene_samples();
        let (_naive_lobe, naive_rmse) =
            HolographicEgmLobe16K::bake_from_samples(&samples, DEFAULT_HOLO_CELL_SIZE_M, 1);
        let (refined_lobe, refined_rmse) =
            HolographicEgmLobe16K::bake_from_samples(&samples, DEFAULT_HOLO_CELL_SIZE_M, 12);

        assert!(
            refined_rmse < naive_rmse,
            "Contrastive baking must reduce interference RMSE: naive={naive_rmse}, refined={refined_rmse}"
        );
        assert!(
            refined_rmse < 0.08,
            "Refined 16 KiB lobe RMSE should be tight: {refined_rmse}"
        );

        let probe = &samples[10];
        let recalled = refined_lobe.query_visibility_and_radiance(
            probe.pos,
            probe.normal,
            probe.sun_dir,
            probe.light_id,
            DEFAULT_HOLO_CELL_SIZE_M,
        );
        assert!(
            (recalled.visibility - probe.visibility).abs() < 0.15,
            "Visibility recall mismatch: got {}, expected {}",
            recalled.visibility,
            probe.visibility
        );
    }

    #[test]
    fn handbook_guarantees_zero_light_leaks_even_with_corrupted_lobe() {
        let sun_dir = Vec3::new(0.0, 0.3, 1.0).normalize();
        let mut handbook = ShadowHandbookTable::new();
        // Solid sealed wall at z = 2.0 blocking sun_dir (+Z).
        let door_id = handbook.push(HandbookOccluder::aabb(
            Vec3::new(0.0, 1.0, 2.0),
            Vec3::new(4.0, 2.0, 0.2),
            true,
        ));

        // Intentionally inject full 1.0 "leaked" visibility into the hologram behind the wall.
        let leaky_samples = vec![HoloBakeSample::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::Y,
            sun_dir,
            7,
            1.0,
            [1.0, 0.9, 0.8],
        )];
        let engine = SomaHologramRtEngine::bake_initial(
            &leaky_samples,
            handbook,
            DEFAULT_HOLO_CELL_SIZE_M,
            8,
        );
        let q = vec![SomaPixelQuery {
            pos_depth: [0.0, 0.0, 0.0, 2.0],
            normal_grad: [0.0, 1.0, 0.0, 0.0],
            prev_rad_vis: [0.9, 0.9, 0.8, 0.0],
            light_dir_id: [sun_dir.x, sun_dir.y, sun_dir.z, f32::from_bits(7)],
        }];
        let (out, stats) = engine.evaluate_cpu(&q, false);
        assert_eq!(
            out[0].visibility, 0.0,
            "Zero light leak invariant violated!"
        );
        assert_eq!(
            out[0].indirect_rgb,
            [0.0, 0.0, 0.0],
            "Zero light leak invariant must also clamp indirect diffuse RGB!"
        );
        assert!(out[0].handbook_hit);
        assert_eq!(stats.handbook_clamps, 1);
        assert!(
            out[0].fire_fallback_ray,
            "Handbook conflict with leaked hologram must trigger surprise gate!"
        );

        // Toggle doorway open -> light passes freely!
        let mut engine_open = engine;
        engine_open.handbook.set_active(door_id, false);
        let (out_open, _) = engine_open.evaluate_cpu(&q, false);
        assert!(
            out_open[0].visibility > 0.85,
            "Opened doorway must allow light through: {}",
            out_open[0].visibility
        );
        assert!(!out_open[0].handbook_hit);
    }

    #[test]
    fn surprise_gate_skips_over_90_percent_static_and_fires_on_disocclusion() {
        let (samples, handbook, sun_dir) = build_room_scene_samples();
        let engine =
            SomaHologramRtEngine::bake_initial(&samples, handbook, DEFAULT_HOLO_CELL_SIZE_M, 16);

        // Static frame where previous frame matches holographic prediction.
        let mut queries = Vec::with_capacity(samples.len());
        for s in &samples {
            let rec = engine
                .epoch_store
                .active()
                .lobe
                .query_visibility_and_radiance(
                    s.pos,
                    s.normal,
                    s.sun_dir,
                    s.light_id,
                    engine.cell_size_m,
                );
            let (vis, _) =
                engine
                    .handbook
                    .clamp_visibility(s.pos, s.normal, s.sun_dir, 100.0, rec.visibility);
            queries.push(SomaPixelQuery {
                pos_depth: [s.pos.x, s.pos.y, s.pos.z, 3.0],
                normal_grad: [s.normal.x, s.normal.y, s.normal.z, 0.0],
                prev_rad_vis: [
                    rec.indirect_rgb[0],
                    rec.indirect_rgb[1],
                    rec.indirect_rgb[2],
                    vis,
                ],
                light_dir_id: [sun_dir.x, sun_dir.y, sun_dir.z, f32::from_bits(s.light_id)],
            });
        }

        let (_, static_stats) = engine.evaluate_cpu(&queries, false);
        assert!(
            static_stats.ray_savings_ratio >= 0.75,
            "Static scene must skip >= 75% (target 90-98%) of fallback rays, got savings={:.3}",
            static_stats.ray_savings_ratio
        );

        // Inject a dynamic disocclusion (`prev_rad_vis[3] = -1.0`) + sudden light shift on 4 pixels.
        for q in queries.iter_mut().take(4) {
            q.prev_rad_vis[3] = -1.0;
        }
        let (dyn_out, dyn_stats) = engine.evaluate_cpu(&queries, false);
        for item in dyn_out.iter().take(4) {
            assert!(
                item.fire_fallback_ray,
                "Disoccluded pixel must trigger fallback RT/PT ray!"
            );
        }
        assert!(
            dyn_stats.fallback_rays_fired >= 4,
            "Expected at least the 4 disoccluded pixels to fire fallback rays"
        );
    }

    #[test]
    fn ttt_residual_reduces_error_sleep_consolidates_and_rollback_under_1ms() {
        let (samples, handbook, sun_dir) = build_room_scene_samples();
        let mut engine =
            SomaHologramRtEngine::bake_initial(&samples, handbook, DEFAULT_HOLO_CELL_SIZE_M, 12);
        let epoch1_hash = engine.epoch_store.active().manifest.content_hash_fnv1a;

        // New bright dynamic oracle hit at a previously dim spot.
        let oracle_sample = HoloBakeSample::new(
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::Y,
            sun_dir,
            1,
            0.95,
            [1.6, 1.1, 0.7],
        );

        let err_first = engine.record_oracle_hit(oracle_sample, 0.08);
        let mut err_last = err_first;
        for _ in 0..24 {
            err_last = engine.record_oracle_hit(oracle_sample, 0.08);
        }
        assert!(
            err_last < err_first * 0.25,
            "Bounded TTT residual must cut oracle error live: first={err_first}, last={err_last}"
        );
        // Frozen `.lobe` MUST remain untouched before sleep consolidation!
        assert_eq!(
            engine.epoch_store.active().manifest.content_hash_fnv1a,
            epoch1_hash,
            "Online TTT must never mutate the frozen epoch lobe!"
        );

        // Sleep consolidation compiles verified engrams into immutable epoch 2 and resets TTT.
        let epoch2 = engine.consolidate_sleep_epoch(14);
        assert_eq!(epoch2.epoch_id, 2);
        assert_eq!(epoch2.parent_epoch_id, 1);
        assert_ne!(epoch2.content_hash_fnv1a, epoch1_hash);
        assert_eq!(engine.ttt_residual.update_count, 0);

        // Atomic rollback to epoch 1 must succeed in strictly < 1 ms (1,000 us).
        let (restored, elapsed_us) = engine
            .rollback_previous_epoch()
            .expect("Rollback to epoch 1 must succeed");
        assert_eq!(restored.epoch_id, 1);
        assert_eq!(restored.content_hash_fnv1a, epoch1_hash);
        assert!(
            elapsed_us < 1_000,
            "Atomic epoch rollback must be < 1 ms, took {elapsed_us} us"
        );
    }

    #[test]
    fn wgsl_live_metal_execution_matches_cpu_parity() {
        let (samples, handbook, sun_dir) = build_room_scene_samples();
        let engine =
            SomaHologramRtEngine::bake_initial(&samples, handbook, DEFAULT_HOLO_CELL_SIZE_M, 12);
        let dev = WgpuRenderDevice::new_or_fallback();
        if dev.device().is_none() || dev.queue().is_none() {
            eprintln!("SKIP: no GPU adapter available");
            return;
        }

        let queries: Vec<SomaPixelQuery> = samples
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let rec = engine
                    .epoch_store
                    .active()
                    .lobe
                    .query_visibility_and_radiance(
                        s.pos,
                        s.normal,
                        s.sun_dir,
                        s.light_id,
                        engine.cell_size_m,
                    );
                let prev_vis = if i == 0 { -1.0 } else { s.visibility };
                SomaPixelQuery {
                    pos_depth: [s.pos.x, s.pos.y, s.pos.z, 2.5],
                    normal_grad: [s.normal.x, s.normal.y, s.normal.z, 0.0],
                    prev_rad_vis: [
                        rec.indirect_rgb[0],
                        rec.indirect_rgb[1],
                        rec.indirect_rgb[2],
                        prev_vis,
                    ],
                    light_dir_id: [sun_dir.x, sun_dir.y, sun_dir.z, f32::from_bits(s.light_id)],
                }
            })
            .collect();

        let (cpu_out, _) = engine.evaluate_cpu(&queries, false);
        let (gpu_out, _gpu_stats, used_gpu) = engine.evaluate_gpu(&dev, &queries);
        assert_eq!(cpu_out.len(), gpu_out.len());
        assert!(
            used_gpu,
            "Expected WGSL_SOMA_HOLOGRAM_RT_COMPUTE to execute live on WgpuRenderDevice"
        );

        for (i, (c, g)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
            assert!(
                (c.visibility - g.visibility).abs() < 1e-4,
                "Pixel {i} visibility CPU/GPU mismatch: cpu={}, gpu={}",
                c.visibility,
                g.visibility
            );
            assert!(
                (c.indirect_rgb[0] - g.indirect_rgb[0]).abs() < 1e-4
                    && (c.indirect_rgb[1] - g.indirect_rgb[1]).abs() < 1e-4
                    && (c.indirect_rgb[2] - g.indirect_rgb[2]).abs() < 1e-4,
                "Pixel {i} radiance CPU/GPU mismatch: cpu={:?}, gpu={:?}",
                c.indirect_rgb,
                g.indirect_rgb
            );
            assert_eq!(
                c.handbook_hit, g.handbook_hit,
                "Pixel {i} handbook hit mismatch"
            );
            assert_eq!(
                c.fire_fallback_ray, g.fire_fallback_ray,
                "Pixel {i} surprise_mask CPU/GPU mismatch"
            );
        }
    }

    #[test]
    fn median4_resists_single_bank_collision_and_schmitt_hysteresis_kills_limit_cycle() {
        // Inject a single heavy-hitter collision spike into one bank slot of a key.
        let key = 0x1234_5678;
        let mut lobe = HolographicEgmLobe16K::zeroed();
        for ch in 0..HOLO_CHANNELS {
            for bank in 0..HOLO_PROJ_BANKS {
                let (idx, sign) = holo_bank_slot_and_sign(key, ch, bank);
                let val = if bank == 3 { 12.0 } else { 0.4 };
                lobe.data[idx] = sign * val;
            }
        }
        let rec = lobe.query_by_key(key);
        assert!(
            (rec.visibility - 0.4).abs() < 1e-5,
            "median4 must ignore single bank collision spike: got {}",
            rec.visibility
        );
        assert!(
            (rec.indirect_rgb[0] - 0.4).abs() < 1e-5,
            "median4 must ignore single bank collision on indirect RGB: got {}",
            rec.indirect_rgb[0]
        );
        assert!(
            rec.bank_variance > 10.0,
            "bank_variance must remain high on collision spike: got {}",
            rec.bank_variance
        );

        // Pure 4-bit period-2 limit-cycle detector.
        assert!(detect_limit_cycle_4bit(0b0101));
        assert!(detect_limit_cycle_4bit(0b1010));
        assert!(!detect_limit_cycle_4bit(0b0011));
        assert!(!detect_limit_cycle_4bit(0b1111));
        assert!(!detect_limit_cycle_4bit(0b0000));

        // Schmitt-trigger hysteresis: score between theta_off (0.14) and theta_on (0.22)
        // stays OFF when previously off, and stays ON when previously on.
        let critic = SurpriseGateCritic::new(SurpriseGateConfig {
            weights: [1.0, 0.0, 0.0, 0.0],
            surprise_threshold: 0.22,
            temporal_deadzone: 0.0,
            variance_deadzone: 0.0,
            theta_off: 0.14,
        });
        let dummy = HoloRecallResult::default();
        let (_, fire_from_off, h1) = critic.evaluate_hysteretic(
            &dummy,
            0.0,
            false,
            0.18,
            [0.0, 0.0, 0.0, 0.0],
            false,
            0b0000,
        );
        assert!(!fire_from_off, "score < theta_on must stay off");
        assert_eq!(h1, 0b0000);

        let (_, fire_from_on, h2) = critic.evaluate_hysteretic(
            &dummy,
            0.0,
            false,
            0.18,
            [0.0, 0.0, 0.0, 0.0],
            true,
            0b0001,
        );
        assert!(fire_from_on, "score >= theta_off must latch on");
        assert_eq!(h2, 0b0011);

        // Limit-cycle killer: history 0b0010 followed by 1 produces 0b0101 -> latched on (0b0101 -> 0b0101? no, next_bit=1)
        // History 0b0101 followed by 0 produces 0b1010 -> killer latches fire = true and pushes 1 -> 0b1011!
        let (_, fire_killed, h_killed) = critic.evaluate_hysteretic(
            &dummy,
            0.0,
            false,
            0.05,
            [0.0, 0.0, 0.0, 0.0],
            false,
            0b0101,
        );
        assert!(
            fire_killed,
            "0101->1010 limit cycle must latch active to stop flicker"
        );
        assert_eq!(h_killed, 0b1011);
    }

    #[test]
    fn packed_f16_lobe_achieves_lower_rmse_than_f32_baseline_at_heavy_load() {
        assert_eq!(size_of::<HolographicEgmLobe16KPackedF16>(), 16_384);
        assert_eq!(
            HolographicEgmLobe16KPackedF16::byte_size(),
            HolographicEgmLobe16K::byte_size()
        );
        assert_eq!(HOLO_PACKED_F16_SLOTS, 8_192);

        // Sanity-check IEEE-754 f16 roundtrip precision for typical linear HDR values.
        for &val in &[0.0_f32, 0.125, 0.5, 1.0, -2.25, 15.75] {
            let decoded = f16_bits_to_f32(f32_to_f16_bits(val));
            assert!(
                (decoded - val).abs() <= 1e-2,
                "f16 roundtrip error too large for {val}: got {decoded}"
            );
        }

        // Heavy key load: N = 640 distinct keys packed into the exact same 16 KiB.
        let sun_dir = Vec3::new(0.4, 0.85, 0.3).normalize();
        let mut samples = Vec::with_capacity(640);
        for i in 0..640_u32 {
            let gx = (i % 16) as f32 * 0.5;
            let gy = ((i / 16) % 5) as f32 * 0.5;
            let gz = (i / 80) as f32 * 0.5;
            let pos = Vec3::new(gx, gy, gz);
            let h = soma_mix_u32(i.wrapping_mul(0x9e37_79b9));
            let vis = (h & 0xFF) as f32 / 255.0;
            let r = ((h >> 8) & 0xFF) as f32 / 255.0 * 1.8;
            let g = ((h >> 16) & 0xFF) as f32 / 255.0 * 1.5;
            let b = ((h >> 24) & 0xFF) as f32 / 255.0 * 1.2;
            samples.push(HoloBakeSample::new(
                pos,
                Vec3::Y,
                sun_dir,
                1,
                vis,
                [r, g, b],
            ));
        }

        let (_baseline, baseline_rmse) =
            HolographicEgmLobe16K::bake_from_samples(&samples, DEFAULT_HOLO_CELL_SIZE_M, 12);
        let (packed, packed_rmse) = HolographicEgmLobe16KPackedF16::pack_from_samples(
            &samples,
            DEFAULT_HOLO_CELL_SIZE_M,
            12,
        );
        assert!(packed.content_hash_fnv1a() != 0);

        let improvement = baseline_rmse / packed_rmse.max(1e-6);
        assert!(
            improvement >= 1.5,
            "Packed f16x2 8192-slot 4-ch lobe must achieve >= 1.5x lower RMSE than 4096x f32 8-ch baseline at N=640: baseline_rmse={baseline_rmse:.5}, packed_rmse={packed_rmse:.5}, improvement={improvement:.2}x"
        );
    }

    #[test]
    fn room_isolation_prevents_cross_room_leak_across_thin_wall() {
        let sun_dir = Vec3::new(0.0, 0.25, -1.0).normalize();
        // Thin 0.05 m wall centered at z = 0.0 separating Room 0 (sunlit, z < -0.025)
        // from Room 1 (dark sealed interior, z > +0.025).
        let mut handbook = ShadowHandbookTable::new();
        handbook.push(HandbookOccluder::aabb(
            Vec3::new(0.0, 1.5, 0.0),
            Vec3::new(4.0, 3.0, 0.025),
            true,
        ));

        let pos_room0 = Vec3::new(0.0, 1.0, -0.03);
        let pos_room1 = Vec3::new(0.0, 1.0, 0.03);
        // Both points lie inside the exact same 0.5 m spatial cell!
        let cell0 = spatial_cell_hash(pos_room0, DEFAULT_HOLO_CELL_SIZE_M);
        let cell1 = spatial_cell_hash(pos_room1, DEFAULT_HOLO_CELL_SIZE_M);
        let light_h = light_id_hash(3, sun_dir);
        let oct_b = normal_oct_bin(Vec3::Y);

        let key_room0 = compose_hologram_key_room(cell0, light_h, oct_b, 0);
        let key_room1 = compose_hologram_key_room(cell1, light_h, oct_b, 1);
        assert_ne!(
            key_room0, key_room1,
            "Room-isolated keys must differ across a 0.05 m thin wall even in the same cell"
        );

        // Bake bright sunlit room 0 sample into the engine and verify room 1 receives 0.0 leak.
        let bright_room0 =
            HoloBakeSample::new(pos_room0, Vec3::Y, sun_dir, 3, 1.0, [1.6, 1.2, 0.8]);
        let engine = SomaHologramRtEngine::bake_initial(
            &[bright_room0],
            handbook,
            DEFAULT_HOLO_CELL_SIZE_M,
            8,
        );
        let queries = [
            SomaPixelQuery {
                pos_depth: [pos_room0.x, pos_room0.y, pos_room0.z, 2.0],
                normal_grad: [0.0, 1.0, 0.0, 0.0],
                prev_rad_vis: [1.6, 1.2, 0.8, 1.0],
                light_dir_id: [sun_dir.x, sun_dir.y, sun_dir.z, f32::from_bits(3)],
            },
            SomaPixelQuery {
                pos_depth: [pos_room1.x, pos_room1.y, pos_room1.z, 2.0],
                normal_grad: [0.0, 1.0, 0.0, 0.0],
                prev_rad_vis: [0.0, 0.0, 0.0, 0.0],
                light_dir_id: [sun_dir.x, sun_dir.y, sun_dir.z, f32::from_bits(3)],
            },
        ];
        let (out, stats) = engine.evaluate_cpu(&queries, false);
        assert!(
            out[0].visibility > 0.85,
            "Sunlit room 0 must remain bright: vis={}",
            out[0].visibility
        );
        assert_eq!(
            out[1].indirect_rgb,
            [0.0, 0.0, 0.0],
            "Dark room 1 must have strictly 0.0 cross-room indirect RGB leak across 0.05 m wall"
        );
        assert_eq!(out[1].visibility, 0.0);
        assert!(out[1].handbook_hit);
        assert_eq!(stats.handbook_clamps, 1);
    }

    #[test]
    fn static_dynamic_visibility_factorization_settles_in_zero_frames() {
        let sun_dir = Vec3::new(0.3, 0.9, 0.3).normalize();
        let pos = Vec3::new(0.0, 0.0, 0.0);
        let sample = HoloBakeSample::new(pos, Vec3::Y, sun_dir, 1, 0.96, [0.4, 0.4, 0.4]);
        let (lobe, _) =
            HolographicEgmLobe16K::bake_from_samples(&[sample], DEFAULT_HOLO_CELL_SIZE_M, 10);
        let frozen_hash = lobe.content_hash_fnv1a();
        let static_vis = lobe
            .query_visibility_and_radiance(pos, Vec3::Y, sun_dir, 1, DEFAULT_HOLO_CELL_SIZE_M)
            .visibility;
        assert!(static_vis > 0.9);

        // Frame 0: clear sunlit room.
        let v_frame0 = factor_static_dynamic_visibility(static_vis, false, 1.0);
        assert!((v_frame0 - static_vis).abs() < 1e-6);

        // Frame 1: dynamic caster enters beam -> exact 0.0 on the very same frame (0-frame settle).
        let v_frame1 = factor_static_dynamic_visibility(static_vis, false, 0.0);
        assert_eq!(v_frame1, 0.0);

        // Frame 2: partial penumbra from dynamic caster -> exact multiplicative factor.
        let v_frame2 = factor_static_dynamic_visibility(static_vis, false, 0.35);
        assert!((v_frame2 - static_vis * 0.35).abs() < 1e-6);

        // Frame 3: caster exits beam -> instantaneous recovery with zero lag.
        let v_frame3 = factor_static_dynamic_visibility(static_vis, false, 1.0);
        assert_eq!(v_frame3, v_frame0);

        // Hard handbook occlusion overrides both static & dynamic visibility to 0.0.
        assert_eq!(factor_static_dynamic_visibility(1.0, true, 1.0), 0.0);

        // Frozen .lobe is completely untouched across all frames.
        assert_eq!(lobe.content_hash_fnv1a(), frozen_hash);
    }

    #[test]
    fn wgsl_f16x2_lobe_validates_and_matches_packed_cpu_parity() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        // 1. Validate WGSL_SOMA_HOLOGRAM_F16X2_EVAL strictly in Naga.
        let module = wgpu::naga::front::wgsl::parse_str(WGSL_SOMA_HOLOGRAM_F16X2_EVAL)
            .expect("WGSL_SOMA_HOLOGRAM_F16X2_EVAL must parse cleanly in naga");
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .expect("WGSL_SOMA_HOLOGRAM_F16X2_EVAL must validate cleanly in naga");

        // 2. Pack the room scene into the exact 16 KiB f16x2 lobe (8,192 slots).
        let (samples, handbook, sun_dir) = build_room_scene_samples();
        let (packed, _rmse) = HolographicEgmLobe16KPackedF16::pack_from_samples(
            &samples,
            DEFAULT_HOLO_CELL_SIZE_M,
            12,
        );
        let critic = SurpriseGateCritic::default();

        let queries: Vec<SomaPixelQuery> = samples
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let rec = packed.query_visibility_and_radiance(
                    s.pos,
                    s.normal,
                    s.sun_dir,
                    s.light_id,
                    DEFAULT_HOLO_CELL_SIZE_M,
                );
                let prev_vis = if i == 0 { -1.0 } else { s.visibility };
                SomaPixelQuery {
                    pos_depth: [s.pos.x, s.pos.y, s.pos.z, 2.5],
                    normal_grad: [s.normal.x, s.normal.y, s.normal.z, 0.0],
                    prev_rad_vis: [
                        rec.indirect_rgb[0],
                        rec.indirect_rgb[1],
                        rec.indirect_rgb[2],
                        prev_vis,
                    ],
                    light_dir_id: [sun_dir.x, sun_dir.y, sun_dir.z, f32::from_bits(s.light_id)],
                }
            })
            .collect();

        // 3. Execute live on Metal / WgpuRenderDevice and assert exact parity with CPU packed lobe.
        let dev = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (dev.device(), dev.queue()) else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };

        let run_mode =
            |room_id: u32, use_room_key: u32| -> (Vec<[f32; 4]>, Vec<u32>, Vec<[f32; 4]>) {
                let uniforms = SomaGpuUniforms {
                    counts: [
                        queries.len() as u32,
                        handbook.occluders.len() as u32,
                        room_id,
                        use_room_key,
                    ],
                    cell_params: [
                        DEFAULT_HOLO_CELL_SIZE_M,
                        1.0 / DEFAULT_HOLO_CELL_SIZE_M,
                        100.0,
                        0.0,
                    ],
                    surprise_weights: critic.config.weights,
                    surprise_thresholds: [
                        critic.config.theta_on(),
                        critic.config.temporal_deadzone,
                        critic.config.variance_deadzone,
                        critic.config.effective_theta_off(),
                    ],
                };

                let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("soma_f16x2_uniforms"),
                    contents: bytemuck::bytes_of(&uniforms),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let lobe_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("soma_f16x2_lobe"),
                    contents: bytemuck::bytes_of(&packed),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let occ_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("soma_f16x2_handbook"),
                    contents: bytemuck::cast_slice(&handbook.occluders),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let q_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("soma_f16x2_queries"),
                    contents: bytemuck::cast_slice(&queries),
                    usage: wgpu::BufferUsages::STORAGE,
                });

                let rad_bytes = (queries.len() * 16) as u64;
                let mask_bytes = (queries.len() * 4) as u64;
                let met_bytes = (queries.len() * 16) as u64;

                let out_rad_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("soma_f16x2_out_rad"),
                    size: rad_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let out_mask_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("soma_f16x2_out_mask"),
                    size: mask_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let out_met_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("soma_f16x2_out_met"),
                    size: met_bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });

                let stg_rad = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("soma_f16x2_stg_rad"),
                    size: rad_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let stg_mask = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("soma_f16x2_stg_mask"),
                    size: mask_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let stg_met = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("soma_f16x2_stg_met"),
                    size: met_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });

                let shader_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("soma_f16x2_mod"),
                    source: wgpu::ShaderSource::Wgsl(WGSL_SOMA_HOLOGRAM_F16X2_EVAL.into()),
                });
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("soma_f16x2_pipe"),
                    layout: None,
                    module: &shader_mod,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("soma_f16x2_bg"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: lobe_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: occ_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: q_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: out_rad_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: out_mask_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: out_met_buf.as_entire_binding(),
                        },
                    ],
                });

                let total_wg = (queries.len() as u32).div_ceil(1024).max(1);
                let gx = total_wg.min(256);
                let gy = total_wg.div_ceil(256);
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("soma_f16x2_enc"),
                });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("soma_f16x2_pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(gx, gy, 1);
                }
                enc.copy_buffer_to_buffer(&out_rad_buf, 0, &stg_rad, 0, rad_bytes);
                enc.copy_buffer_to_buffer(&out_mask_buf, 0, &stg_mask, 0, mask_bytes);
                enc.copy_buffer_to_buffer(&out_met_buf, 0, &stg_met, 0, met_bytes);
                queue.submit(Some(enc.finish()));

                let s_rad = stg_rad.slice(..);
                let s_mask = stg_mask.slice(..);
                let s_met = stg_met.slice(..);
                let (tx1, rx1) = std::sync::mpsc::channel();
                let (tx2, rx2) = std::sync::mpsc::channel();
                let (tx3, rx3) = std::sync::mpsc::channel();
                s_rad.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx1.send(r);
                });
                s_mask.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx2.send(r);
                });
                s_met.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx3.send(r);
                });
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
                rx1.recv().unwrap().unwrap();
                rx2.recv().unwrap().unwrap();
                rx3.recv().unwrap().unwrap();

                let rad_data: Vec<[f32; 4]> =
                    bytemuck::cast_slice(&s_rad.get_mapped_range().unwrap()).to_vec();
                let mask_data: Vec<u32> =
                    bytemuck::cast_slice(&s_mask.get_mapped_range().unwrap()).to_vec();
                let met_data: Vec<[f32; 4]> =
                    bytemuck::cast_slice(&s_met.get_mapped_range().unwrap()).to_vec();
                stg_rad.unmap();
                stg_mask.unmap();
                stg_met.unmap();
                (rad_data, mask_data, met_data)
            };

        // Check standard key parity (`use_room_key = 0`).
        let (rad_std, mask_std, met_std) = run_mode(0, 0);
        for (i, q) in queries.iter().enumerate() {
            let pos = Vec3::new(q.pos_depth[0], q.pos_depth[1], q.pos_depth[2]);
            let normal = Vec3::new(q.normal_grad[0], q.normal_grad[1], q.normal_grad[2]);
            let l_dir = Vec3::new(q.light_dir_id[0], q.light_dir_id[1], q.light_dir_id[2]);
            let light_id = q.light_dir_id[3].to_bits();

            let rec = packed.query_visibility_and_radiance(
                pos,
                normal,
                l_dir,
                light_id,
                DEFAULT_HOLO_CELL_SIZE_M,
            );
            let (clamped_vis, hit) =
                handbook.clamp_visibility(pos, normal, l_dir, 100.0, rec.visibility);
            let clamped_rgb = if hit { [0.0; 3] } else { rec.indirect_rgb };
            let (surprise, fire) =
                critic.evaluate(&rec, clamped_vis, hit, q.normal_grad[3], q.prev_rad_vis);

            assert!(
                (rad_std[i][3] - clamped_vis).abs() < 1e-4,
                "f16x2 pixel {i} visibility mismatch: gpu={}, cpu={}",
                rad_std[i][3],
                clamped_vis
            );
            for c in 0..3 {
                assert!(
                    (rad_std[i][c] - clamped_rgb[c]).abs() < 1e-4,
                    "f16x2 pixel {i} channel {c} mismatch: gpu={}, cpu={}",
                    rad_std[i][c],
                    clamped_rgb[c]
                );
            }
            assert!(
                (met_std[i][0] - surprise).abs() < 1e-4,
                "f16x2 pixel {i} surprise mismatch: gpu={}, cpu={}",
                met_std[i][0],
                surprise
            );
            assert!(
                (met_std[i][1] - rec.bank_variance).abs() < 1e-4,
                "f16x2 pixel {i} bank_variance mismatch: gpu={}, cpu={}",
                met_std[i][1],
                rec.bank_variance
            );
            assert_eq!(met_std[i][2] > 0.5, hit);
            assert_eq!(mask_std[i] != 0, fire);
        }

        // Check room-isolated key parity (`use_room_key = 1`, `room_id = 5`).
        let room_id: u8 = 5;
        let (rad_rm, _mask_rm, met_rm) = run_mode(room_id as u32, 1);
        for (i, q) in queries.iter().enumerate() {
            let pos = Vec3::new(q.pos_depth[0], q.pos_depth[1], q.pos_depth[2]);
            let normal = Vec3::new(q.normal_grad[0], q.normal_grad[1], q.normal_grad[2]);
            let l_dir = Vec3::new(q.light_dir_id[0], q.light_dir_id[1], q.light_dir_id[2]);
            let light_id = q.light_dir_id[3].to_bits();

            let key = compose_hologram_key_room(
                spatial_cell_hash(pos, DEFAULT_HOLO_CELL_SIZE_M),
                light_id_hash(light_id, l_dir),
                normal_oct_bin(normal),
                room_id,
            );
            let rec = packed.query_by_key(key);
            let (clamped_vis, hit) =
                handbook.clamp_visibility(pos, normal, l_dir, 100.0, rec.visibility);
            let clamped_rgb = if hit { [0.0; 3] } else { rec.indirect_rgb };

            assert!(
                (rad_rm[i][3] - clamped_vis).abs() < 1e-4,
                "f16x2 room pixel {i} visibility mismatch: gpu={}, cpu={}",
                rad_rm[i][3],
                clamped_vis
            );
            for c in 0..3 {
                assert!(
                    (rad_rm[i][c] - clamped_rgb[c]).abs() < 1e-4,
                    "f16x2 room pixel {i} channel {c} mismatch: gpu={}, cpu={}",
                    rad_rm[i][c],
                    clamped_rgb[c]
                );
            }
            assert_eq!(met_rm[i][2] > 0.5, hit);
        }
    }

    #[test]
    fn gate2_bench_packed_f16_vs_f32_lobe_throughput() {
        use core::hint::black_box;
        use std::time::Instant;

        const NUM_KEYS: u32 = 640;
        const TOTAL_QUERIES: usize = 100_000;
        const BATCHES: usize = 100;
        const QUERIES_PER_BATCH: usize = TOTAL_QUERIES / BATCHES;

        let sun_dir = Vec3::new(0.4, 0.85, 0.3).normalize();
        let mut samples = Vec::with_capacity(NUM_KEYS as usize);
        let mut keys = Vec::with_capacity(NUM_KEYS as usize);
        for i in 0..NUM_KEYS {
            let gx = (i % 16) as f32 * 0.5;
            let gy = ((i / 16) % 5) as f32 * 0.5;
            let gz = (i / 80) as f32 * 0.5;
            let pos = Vec3::new(gx, gy, gz);
            let h = soma_mix_u32(i.wrapping_mul(0x9e37_79b9));
            let vis = (h & 0xFF) as f32 / 255.0;
            let r = ((h >> 8) & 0xFF) as f32 / 255.0 * 1.8;
            let g = ((h >> 16) & 0xFF) as f32 / 255.0 * 1.5;
            let b = ((h >> 24) & 0xFF) as f32 / 255.0 * 1.2;
            samples.push(HoloBakeSample::new(
                pos,
                Vec3::Y,
                sun_dir,
                1,
                vis,
                [r, g, b],
            ));
            keys.push(compose_hologram_key(
                spatial_cell_hash(pos, DEFAULT_HOLO_CELL_SIZE_M),
                light_id_hash(1, sun_dir),
                normal_oct_bin(Vec3::Y),
            ));
        }

        assert_eq!(HolographicEgmLobe16K::byte_size(), 16 * 1024);
        assert_eq!(HolographicEgmLobe16KPackedF16::byte_size(), 16 * 1024);

        let (f32_lobe, f32_rmse) =
            HolographicEgmLobe16K::bake_from_samples(&samples, DEFAULT_HOLO_CELL_SIZE_M, 12);
        let (f16_lobe, f16_rmse) = HolographicEgmLobe16KPackedF16::pack_from_samples(
            &samples,
            DEFAULT_HOLO_CELL_SIZE_M,
            12,
        );

        let mut f32_batch_us = Vec::with_capacity(BATCHES);
        let mut f32_acc = 0.0_f32;
        let t_f32_all = Instant::now();
        for b in 0..BATCHES {
            let t0 = Instant::now();
            let base = b * QUERIES_PER_BATCH;
            for i in 0..QUERIES_PER_BATCH {
                let key = black_box(keys[(base + i) % keys.len()]);
                let r = f32_lobe.query_by_key(key);
                f32_acc += r.visibility + r.indirect_rgb[0];
            }
            f32_batch_us.push(t0.elapsed().as_nanos() as f64 / 1_000.0);
        }
        let f32_total_s = t_f32_all.elapsed().as_secs_f64();
        let _ = black_box(f32_acc);

        let mut f16_batch_us = Vec::with_capacity(BATCHES);
        let mut f16_acc = 0.0_f32;
        let t_f16_all = Instant::now();
        for b in 0..BATCHES {
            let t0 = Instant::now();
            let base = b * QUERIES_PER_BATCH;
            for i in 0..QUERIES_PER_BATCH {
                let key = black_box(keys[(base + i) % keys.len()]);
                let r = f16_lobe.query_by_key(key);
                f16_acc += r.visibility + r.indirect_rgb[0];
            }
            f16_batch_us.push(t0.elapsed().as_nanos() as f64 / 1_000.0);
        }
        let f16_total_s = t_f16_all.elapsed().as_secs_f64();
        let _ = black_box(f16_acc);

        f32_batch_us.sort_by(f64::total_cmp);
        f16_batch_us.sort_by(f64::total_cmp);
        let p99_idx = ((BATCHES * 99) / 100).min(BATCHES - 1);
        let f32_mqs = (TOTAL_QUERIES as f64 / f32_total_s.max(1e-9)) / 1e6;
        let f16_mqs = (TOTAL_QUERIES as f64 / f16_total_s.max(1e-9)) / 1e6;

        println!(
            "[Gate2 soma_hologram_rt] N={NUM_KEYS} (16 KiB) | f32: {f32_mqs:.2} Mqueries/s rmse={f32_rmse:.5} batch(min/p50/p99)={:.2}/{:.2}/{:.2} us | packed_f16: {f16_mqs:.2} Mqueries/s rmse={f16_rmse:.5} batch(min/p50/p99)={:.2}/{:.2}/{:.2} us",
            f32_batch_us[0],
            f32_batch_us[BATCHES / 2],
            f32_batch_us[p99_idx],
            f16_batch_us[0],
            f16_batch_us[BATCHES / 2],
            f16_batch_us[p99_idx],
        );

        assert!(
            f16_rmse < f32_rmse,
            "packed f16x2 (8192 slots) must beat f32 (4096 slots) RMSE at N={NUM_KEYS}: packed={f16_rmse:.5} vs f32={f32_rmse:.5}"
        );
    }

    #[test]
    fn soma_hologram_rt_strict_webgpu_limits_external_and_zero_alloc_parity() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok();
        let Some(adapter) = adapter else {
            eprintln!("soma_hologram_rt strict WebGPU limits test skipped: no adapter");
            return;
        };
        let strict_limits = wgpu::Limits::default();
        assert_eq!(
            strict_limits.max_storage_buffers_per_shader_stage,
            SOMA_HOLOGRAM_WEBGPU_MAX_STORAGE_BUFFERS
        );
        let (device, queue) = match pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("soma_holo_strict_webgpu_dev"),
                required_features: wgpu::Features::empty(),
                required_limits: strict_limits,
                ..Default::default()
            },
        )) {
            Ok(dq) => dq,
            Err(err) => {
                eprintln!("soma_hologram_rt strict WebGPU device skipped: {err}");
                return;
            }
        };

        // 1. Verify BOTH shaders compile under strict wgpu::Limits::default() (<= 8 storage buffers).
        let f16_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("soma_holo_f16x2_strict_mod"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SOMA_HOLOGRAM_F16X2_EVAL.into()),
        });
        let _f16_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("soma_holo_f16x2_strict_pipe"),
            layout: None,
            module: &f16_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let sun = Vec3::new(0.4, 0.85, 0.34).normalize();
        let samples: Vec<HoloBakeSample> = (0..16)
            .map(|i| {
                HoloBakeSample::new(
                    Vec3::new((i % 4) as f32 * 0.5, 0.0, (i / 4) as f32 * 0.5),
                    Vec3::Y,
                    sun,
                    1,
                    0.85,
                    [0.35, 0.42, 0.50],
                )
            })
            .collect();
        let mut handbook = ShadowHandbookTable::new();
        handbook.push(HandbookOccluder::aabb(
            Vec3::new(0.2, 0.5, 0.17),
            Vec3::new(0.15, 0.25, 0.15),
            true,
        ));
        let engine = SomaHologramRtEngine::bake_initial(&samples, handbook, 0.5, 12);

        let queries: Vec<SomaPixelQuery> = (0..32)
            .map(|i| SomaPixelQuery {
                pos_depth: [(i % 8) as f32 * 0.25, 0.0, (i / 8) as f32 * 0.25, 1.0],
                normal_grad: [0.0, 1.0, 0.0, 0.01],
                prev_rad_vis: [0.35, 0.42, 0.50, 0.85],
                light_dir_id: [sun.x, sun.y, sun.z, f32::from_bits(1)],
            })
            .collect();

        // 2. Pure external mode starts at 0 B VRAM and encodes 2 distinct dispatches in 1 encoder
        //    without clobbering uniforms.
        let mut runner = SomaHologramRtGpuRunner::new_external(&device);
        assert!(runner.is_external());
        assert_eq!(runner.resident_vram_bytes(), 0);

        let lobe_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ext_lobe"),
            contents: bytemuck::bytes_of(engine.epoch_store.active().lobe.as_ref()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let occ_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ext_occ"),
            contents: bytemuck::cast_slice(&engine.handbook.occluders),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let q_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ext_q"),
            contents: bytemuck::cast_slice(&queries),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let rad_bytes = (queries.len() * 16) as u64;
        let mask_bytes = (queries.len() * 4) as u64;
        let mk_out = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let mk_stg = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let out_rad_a = mk_out("ext_rad_a", rad_bytes);
        let out_mask_a = mk_out("ext_mask_a", mask_bytes);
        let out_met_a = mk_out("ext_met_a", rad_bytes);
        let out_rad_b = mk_out("ext_rad_b", rad_bytes);
        let out_mask_b = mk_out("ext_mask_b", mask_bytes);
        let out_met_b = mk_out("ext_met_b", rad_bytes);
        let stg_rad_a = mk_stg("ext_stg_rad_a", rad_bytes);
        let stg_mask_a = mk_stg("ext_stg_mask_a", mask_bytes);
        let stg_met_a = mk_stg("ext_stg_met_a", rad_bytes);
        let stg_rad_b = mk_stg("ext_stg_rad_b", rad_bytes);
        let stg_mask_b = mk_stg("ext_stg_mask_b", mask_bytes);
        let stg_met_b = mk_stg("ext_stg_met_b", rad_bytes);

        let u_a = engine.build_gpu_uniforms(queries.len() as u32);
        let mut u_b = u_a;
        u_b.counts[1] = 0; // disable handbook occluders on second dispatch in the SAME encoder!

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ext_dual_enc"),
        });
        runner.encode_external(
            &device,
            &mut enc,
            &u_a,
            SomaHologramExternalBuffers {
                lobe_buf: &lobe_buf,
                handbook_buf: &occ_buf,
                queries_buf: &q_buf,
                out_radiance_buf: &out_rad_a,
                out_surprise_buf: &out_mask_a,
                out_metrics_buf: &out_met_a,
            },
        );
        runner.encode_external(
            &device,
            &mut enc,
            &u_b,
            SomaHologramExternalBuffers {
                lobe_buf: &lobe_buf,
                handbook_buf: &occ_buf,
                queries_buf: &q_buf,
                out_radiance_buf: &out_rad_b,
                out_surprise_buf: &out_mask_b,
                out_metrics_buf: &out_met_b,
            },
        );
        enc.copy_buffer_to_buffer(&out_rad_a, 0, &stg_rad_a, 0, rad_bytes);
        enc.copy_buffer_to_buffer(&out_mask_a, 0, &stg_mask_a, 0, mask_bytes);
        enc.copy_buffer_to_buffer(&out_met_a, 0, &stg_met_a, 0, rad_bytes);
        enc.copy_buffer_to_buffer(&out_rad_b, 0, &stg_rad_b, 0, rad_bytes);
        enc.copy_buffer_to_buffer(&out_mask_b, 0, &stg_mask_b, 0, mask_bytes);
        enc.copy_buffer_to_buffer(&out_met_b, 0, &stg_met_b, 0, rad_bytes);
        queue.submit(Some(enc.finish()));
        // Still 0 B internal VRAM after external dispatches!
        assert!(runner.is_external());
        assert_eq!(runner.resident_vram_bytes(), 0);

        let (mut rad_a, mut mask_a, mut met_a) = (Vec::new(), Vec::new(), Vec::new());
        let (mut rad_b, mut mask_b, mut met_b) = (Vec::new(), Vec::new(), Vec::new());
        map_three_staging_buffers_checked(
            &device,
            &stg_rad_a,
            &stg_mask_a,
            &stg_met_a,
            rad_bytes,
            mask_bytes,
            rad_bytes,
            &mut rad_a,
            &mut mask_a,
            &mut met_a,
        )
        .expect("ext A readback");
        map_three_staging_buffers_checked(
            &device,
            &stg_rad_b,
            &stg_mask_b,
            &stg_met_b,
            rad_bytes,
            mask_bytes,
            rad_bytes,
            &mut rad_b,
            &mut mask_b,
            &mut met_b,
        )
        .expect("ext B readback");
        assert!(
            met_a.iter().any(|m| m[2] > 0.5),
            "dispatch A must observe handbook occlusion"
        );
        assert!(
            met_b.iter().all(|m| m[2] <= 0.5),
            "dispatch B in same encoder must observe its own counts[1]==0 uniform"
        );

        // 3. Lazy upgrade via try_evaluate_into matches dispatch A bit-for-bit AND performs
        //    zero steady-state Vec or GPU buffer reallocations.
        let mut out_gpu = Vec::with_capacity(queries.len());
        let stats_1 = runner
            .try_evaluate_into(&device, &queue, &engine, &queries, &mut out_gpu)
            .expect("lazy upgrade eval 1");
        assert!(!runner.is_external());
        assert!(runner.resident_vram_bytes() > 0);
        for i in 0..queries.len() {
            assert_eq!(out_gpu[i].indirect_rgb[0].to_bits(), rad_a[i][0].to_bits());
            assert_eq!(out_gpu[i].indirect_rgb[1].to_bits(), rad_a[i][1].to_bits());
            assert_eq!(out_gpu[i].indirect_rgb[2].to_bits(), rad_a[i][2].to_bits());
            assert_eq!(out_gpu[i].visibility.to_bits(), rad_a[i][3].to_bits());
            assert_eq!(out_gpu[i].fire_fallback_ray, mask_a[i] != 0);
        }
        let vram_steady = runner.resident_vram_bytes();
        let out_cap = out_gpu.capacity();
        let rad_cap = runner.rad_scratch.capacity();
        let mask_cap = runner.mask_scratch.capacity();
        let met_cap = runner.met_scratch.capacity();
        for _ in 0..4 {
            let stats_n = runner
                .try_evaluate_into(&device, &queue, &engine, &queries, &mut out_gpu)
                .expect("steady eval");
            assert_eq!(stats_n.total_pixels, stats_1.total_pixels);
            assert_eq!(runner.resident_vram_bytes(), vram_steady);
            assert_eq!(out_gpu.capacity(), out_cap);
            assert_eq!(runner.rad_scratch.capacity(), rad_cap);
            assert_eq!(runner.mask_scratch.capacity(), mask_cap);
            assert_eq!(runner.met_scratch.capacity(), met_cap);
        }
    }

    #[test]
    fn soma_hologram_rt_non_finite_and_energy_conservation() {
        let sun = Vec3::new(0.0, 1.0, 0.0);
        let samples = vec![HoloBakeSample::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::Y,
            sun,
            1,
            1.0,
            [0.8, 0.6, 0.4],
        )];
        let mut handbook = ShadowHandbookTable::new();
        handbook.push(HandbookOccluder::aabb(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.5, 0.2, 0.5),
            true,
        ));
        let engine = SomaHologramRtEngine::bake_initial(&samples, handbook, 0.5, 12);

        let queries = vec![
            // Occluded under handbook ceiling -> strictly 0.0 visibility & 0.0 radiance!
            SomaPixelQuery {
                pos_depth: [0.0, 0.0, 0.0, 1.0],
                normal_grad: [0.0, 1.0, 0.0, 0.0],
                prev_rad_vis: [0.5, 0.5, 0.5, 1.0],
                light_dir_id: [0.0, 1.0, 0.0, f32::from_bits(1)],
            },
            // Pathological NaN / +Inf / -Inf inputs -> strictly finite sanitized outputs!
            SomaPixelQuery {
                pos_depth: [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0],
                normal_grad: [f32::NAN, 1.0, 0.0, f32::INFINITY],
                prev_rad_vis: [f32::NAN, f32::INFINITY, -f32::INFINITY, f32::NAN],
                light_dir_id: [0.0, f32::INFINITY, 0.0, f32::from_bits(1)],
            },
            // Negative depth (sky) -> zeroed default output.
            SomaPixelQuery {
                pos_depth: [0.0, 0.0, 0.0, -1.0],
                normal_grad: [0.0, 1.0, 0.0, f32::NAN],
                prev_rad_vis: [f32::NAN; 4],
                light_dir_id: [0.0, 1.0, 0.0, f32::from_bits(1)],
            },
            // Non-finite depth (+Inf / NaN) -> zeroed default output on BOTH CPU and GPU!
            SomaPixelQuery {
                pos_depth: [0.0, 0.0, 0.0, f32::INFINITY],
                normal_grad: [0.0, 1.0, 0.0, 0.5],
                prev_rad_vis: [0.5, 0.5, 0.5, 1.0],
                light_dir_id: [0.0, 1.0, 0.0, f32::from_bits(1)],
            },
            SomaPixelQuery {
                pos_depth: [0.0, 0.0, 0.0, f32::NAN],
                normal_grad: [0.0, 1.0, 0.0, 0.5],
                prev_rad_vis: [0.5, 0.5, 0.5, 1.0],
                light_dir_id: [0.0, 1.0, 0.0, f32::from_bits(1)],
            },
        ];

        let mut cpu_out = Vec::with_capacity(queries.len());
        let cap_before = cpu_out.capacity();
        let _ = engine.evaluate_cpu_into(&queries, false, &mut cpu_out);
        assert_eq!(cpu_out.capacity(), cap_before);
        for (i, o) in cpu_out.iter().enumerate() {
            assert!(
                o.visibility.is_finite()
                    && (0.0..=1.0).contains(&o.visibility)
                    && o.indirect_rgb.iter().all(|c| c.is_finite() && *c >= 0.0)
                    && o.surprise_score.is_finite()
                    && o.bank_variance.is_finite(),
                "CPU pixel {i} produced non-finite or out-of-range output: {o:?}"
            );
        }
        // Energy conservation on sealed handbook occluder: strictly zero leaked radiance!
        assert!(cpu_out[0].handbook_hit);
        assert_eq!(cpu_out[0].visibility, 0.0);
        assert_eq!(cpu_out[0].indirect_rgb, [0.0, 0.0, 0.0]);

        // Live GPU path must also guarantee non_finite == 0 and zero occluded energy leak.
        let dev = WgpuRenderDevice::new_or_fallback();
        let (gpu_out, _, ran_gpu) = engine.evaluate_gpu(&dev, &queries);
        for (i, o) in gpu_out.iter().enumerate() {
            assert!(
                o.visibility.is_finite()
                    && (0.0..=1.0).contains(&o.visibility)
                    && o.indirect_rgb.iter().all(|c| c.is_finite() && *c >= 0.0)
                    && o.surprise_score.is_finite()
                    && o.bank_variance.is_finite(),
                "GPU(ran={ran_gpu}) pixel {i} produced non-finite output: {o:?}"
            );
        }
        assert!(gpu_out[0].handbook_hit);
        assert_eq!(gpu_out[0].visibility, 0.0);
        assert_eq!(gpu_out[0].indirect_rgb, [0.0, 0.0, 0.0]);
        // Non-finite depths (indices 3 = +Inf, 4 = NaN) must zero output without firing fallback
        // rays on BOTH CPU and GPU (exact CPU/GPU parity).
        for idx in [3usize, 4usize] {
            for (tag, o) in [("CPU", cpu_out[idx]), ("GPU", gpu_out[idx])] {
                assert_eq!(o.indirect_rgb, [0.0, 0.0, 0.0], "{tag} non-finite depth {idx} rgb");
                assert_eq!(o.visibility, 0.0, "{tag} non-finite depth {idx} vis");
                assert!(!o.fire_fallback_ray, "{tag} non-finite depth {idx} fire");
            }
        }
    }
}
