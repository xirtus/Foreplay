// SPDX-License-Identifier: MPL-2.0
//! `Sun-NRC v2` — Time-of-Day Conditioned, `sun_time_bake`-Factored Online Neural Radiance Cache.
//!
//! ## Kintsugi Structural Fixes Over `haar_nrc.rs` (v1) & Naive `~10k` Neural Ray Tracers
//! 1. **Zero Target Leakage / Zero Hash Race:** Training reads a frozen hash snapshot (previous
//!    frame / pass) instead of updating and reading the same bucket in one workgroup pass, so the
//!    MLP learns genuine bounce transport instead of identity (`out ≈ hash[0]`).
//! 2. **Live Time-of-Day (`sun_dir`) & `sun_time_bake` Factoring:** Conditions on normalized
//!    `(sun_dir, view_dir, normal, roughness, static_sun_vis, sky_vis)` alongside 4-level world
//!    hash features and bounded pos sin/cos (`30` inputs total). Static sharp sun shadows stay
//!    exact at **0 rays/frame** via [`super::sun_time_bake::StaticSunBake`], freeing 100% of neural
//!    capacity for smooth multi-bounce color bleed and indirect warmth across dawn → noon → dusk.
//! 3. **FP32 Master Adam + FP16 Inference Export (`12.4 KiB`):** Keeps Adam moments `(m, v)` and
//!    master weights in `f32` (preventing FP16 update underflow where `|lr * g| < 5e-4` rounds
//!    to zero) while packing inference weights into `f16x2` (`6,339` params = `12,680 B`, fits
//!    inside `16 KiB` workgroup SRAM on Apple Metal, Vulkan, DX12, and WebGPU).
//! 4. **Smooth `log1p(HDR)` Loss & Sun-Jump Hash Decay:** Eliminates dead-ReLU output neurons
//!    and firefly gradient spikes; automatically decays stale hash buckets when the sun direction
//!    jumps past `cos(5°)` while preserving the sun-conditioned MLP's learned dawn/noon/dusk memory.

#![forbid(unsafe_code)]

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::arbor_nanite_gpu::{pack_f16x2, unpack_f16x2};
use crate::gpu_scratch::{
    copy_mapped_pod_into, create_readback_buffer, create_storage_init_buffer,
    map_and_wait_read_buffers,
};

/// Input dimension: `12` (4-level hash RGB) + `6` (world pos sin/cos) + `3` (`sun_dir`)
/// + `3` (`view_dir`) + `3` (`normal`) + `1` (`roughness`) + `1` (`static_sun_vis`) + `1` (`sky_vis`).
pub const SUN_NRC_INPUT_DIM: usize = 30;
pub const SUN_NRC_H1_DIM: usize = 64;
pub const SUN_NRC_H2_DIM: usize = 64;
pub const SUN_NRC_OUT_DIM: usize = 3;

pub const SUN_NRC_W1_OFF: usize = 0;
pub const SUN_NRC_B1_OFF: usize = SUN_NRC_W1_OFF + SUN_NRC_INPUT_DIM * SUN_NRC_H1_DIM; // 1920
pub const SUN_NRC_W2_OFF: usize = SUN_NRC_B1_OFF + SUN_NRC_H1_DIM; // 1984
pub const SUN_NRC_B2_OFF: usize = SUN_NRC_W2_OFF + SUN_NRC_H1_DIM * SUN_NRC_H2_DIM; // 6080
pub const SUN_NRC_W3_OFF: usize = SUN_NRC_B2_OFF + SUN_NRC_H2_DIM; // 6144
pub const SUN_NRC_B3_OFF: usize = SUN_NRC_W3_OFF + SUN_NRC_H2_DIM * SUN_NRC_OUT_DIM; // 6336
/// Total trainable parameters (`6,339` — ~44% smaller than a `11,235`-param unconditioned MLP).
pub const SUN_NRC_TOTAL_PARAMS: usize = SUN_NRC_B3_OFF + SUN_NRC_OUT_DIM; // 6339
/// Packed `f16x2` (`u32`) words for inference (`3,170 * 4 = 12,680 B <= 16 KiB` SRAM!).
pub const SUN_NRC_PACKED_FP16_WORDS: usize = SUN_NRC_TOTAL_PARAMS.div_ceil(2);
/// Compact reservoir replay capacity preventing catastrophic forgetting across Dawn→Noon→Dusk.
pub const SUN_NRC_REPLAY_CAP: usize = 64;

pub const SUN_NRC_HASH_LEVELS: usize = 4;
pub const SUN_NRC_LEVEL_CELL_SIZES_M: [f32; SUN_NRC_HASH_LEVELS] = [0.25, 0.75, 2.25, 6.75];
pub const SUN_NRC_DEFAULT_HASH_CAP: usize = 2048;
/// Cosine threshold (`cos(5°)`) beyond which stale hash EMA values decay aggressively.
pub const SUN_NRC_SUN_JUMP_COS: f32 = 0.996_194_7;

const LEAKY_SLOPE: f32 = 0.05;

/// Uniform block for `Sun-NRC v2` WGSL compute shaders (`64 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SunNrcUniforms {
    /// `x` = sample/query count, `y` = hash level cap, `z` = adam step, `w` = frame index.
    pub counts: [u32; 4],
    /// `xyz` = unit `sun_dir` (toward sun), `w` = sun jump decay factor in `[0, 1]`.
    pub sun_dir_decay: [f32; 4],
    /// `x` = lr, `y` = beta1, `z` = beta2, `w` = eps.
    pub adam_params: [f32; 4],
    /// `x` = weight decay, `y` = hash ema alpha, `z` = max hdr clamp, `w` = reserved.
    pub misc: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SunNrcUniforms>() == 64);

/// One sparse path-traced indirect-bounce training sample (`80 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SunNrcSample {
    /// `xyz` = world position, `w` = sample weight (`> 0` active).
    pub pos_weight: [f32; 4],
    /// `xyz` = shading normal, `w` = roughness `[0.02, 1.0]`.
    pub normal_roughness: [f32; 4],
    /// `xyz` = view direction (toward camera), `w` = `static_sun_vis` from `sun_time_bake`.
    pub view_sun_vis: [f32; 4],
    /// `xyz` = linear HDR indirect target radiance, `w` = `sky_vis` from `sun_time_bake`.
    pub target_sky_vis: [f32; 4],
    /// `xyz` = sun direction when this sample was traced, `w` = reserved.
    pub sun_dir: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SunNrcSample>() == 80);

/// One inference query for `WGSL_SUN_NRC_INFER` (`64 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SunNrcQuery {
    /// `xyz` = world position, `w` = linear depth (`< 0` skips inference and outputs zero).
    pub pos_depth: [f32; 4],
    /// `xyz` = shading normal, `w` = roughness `[0.02, 1.0]`.
    pub normal_roughness: [f32; 4],
    /// `xyz` = view direction (toward camera), `w` = `static_sun_vis` from `sun_time_bake`.
    pub view_sun_vis: [f32; 4],
    /// `x` = `sky_vis` from `sun_time_bake`, `yzw` = reserved.
    pub sky_vis_pad: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<SunNrcQuery>() == 64);

/// Fast deterministic spatial hash matching WGSL `sun_nrc_hash_idx`.
#[inline]
#[must_use]
pub fn sun_nrc_hash_idx(pos: Vec3, cell_size: f32, level: u32, cap: usize) -> usize {
    let inv = 1.0 / cell_size.max(0.05);
    let ix = (pos.x * inv).floor() as i32;
    let iy = (pos.y * inv).floor() as i32;
    let iz = (pos.z * inv).floor() as i32;
    let h = (ix as u32).wrapping_mul(73_856_093)
        ^ (iy as u32).wrapping_mul(19_349_663)
        ^ (iz as u32).wrapping_mul(83_492_791)
        ^ level.wrapping_mul(0x9E37_79B9);
    (h as usize) & (cap - 1)
}

/// Smooth positive output map `expm1(clamp(z, -6, 4))` with strictly non-zero gradient.
#[inline]
fn log1p_to_linear(log_pred: f32) -> f32 {
    log_pred.clamp(-6.0, 4.0).exp_m1().max(0.0)
}

#[inline]
fn linear_to_log1p(rad: f32) -> f32 {
    rad.clamp(0.0, 32.0).ln_1p()
}

/// Pack `f32` weights into `f16x2` (`u32`) words for SRAM-resident inference.
#[must_use]
pub fn pack_sun_nrc_weights_fp16(weights: &[f32; SUN_NRC_TOTAL_PARAMS]) -> Vec<u32> {
    let mut out = Vec::with_capacity(SUN_NRC_PACKED_FP16_WORDS);
    for pair in weights.chunks(2) {
        let a = pair[0];
        let b = if pair.len() > 1 { pair[1] } else { 0.0 };
        out.push(pack_f16x2(a, b));
    }
    out
}

/// Unpack `f16x2` (`u32`) inference weights back into `f32`.
#[must_use]
pub fn unpack_sun_nrc_weights_fp16(words: &[u32]) -> [f32; SUN_NRC_TOTAL_PARAMS] {
    let mut out = [0.0_f32; SUN_NRC_TOTAL_PARAMS];
    for (wi, &w) in words.iter().enumerate() {
        let [a, b] = unpack_f16x2(w);
        let i0 = wi * 2;
        if i0 < SUN_NRC_TOTAL_PARAMS {
            out[i0] = a;
        }
        if i0 + 1 < SUN_NRC_TOTAL_PARAMS {
            out[i0 + 1] = b;
        }
    }
    out
}

/// CPU/reference & parity-tested `Sun-NRC v2` engine with zero-leakage double-buffered hash,
/// FP32 Adam master state, and sun-jump stale-cell decay.
#[derive(Clone, Debug)]
pub struct SunNrcCache {
    pub cap_per_level: usize,
    /// Read-only snapshot consumed during both forward inference and backprop (zero target leak).
    hash_read: Vec<[f32; 4]>,
    /// Accumulator written during training and swapped cleanly at frame end.
    hash_write: Vec<[f32; 4]>,
    /// FP32 master weights (eliminates FP16 SGD underflow!).
    pub weights: [f32; SUN_NRC_TOTAL_PARAMS],
    /// Adam first & second moments (`f32`).
    m: [f32; SUN_NRC_TOTAL_PARAMS],
    v: [f32; SUN_NRC_TOTAL_PARAMS],
    pub adam_step: u32,
    pub prev_sun_dir: Vec3,
    pub sun_jumps_detected: u32,
    /// Reservoir replay buffer (`64 × 80 B = 5.0 KiB`) preventing catastrophic forgetting
    /// across Dawn → Noon → Dusk without storing full lightmaps or extra VRAM.
    replay: Vec<SunNrcSample>,
    replay_cursor: usize,
}

impl SunNrcCache {
    #[must_use]
    pub fn new(cap_per_level: usize, seed: u64) -> Self {
        let cap = cap_per_level.max(64).next_power_of_two();
        let total_cells = SUN_NRC_HASH_LEVELS * cap;
        let mut weights = [0.0_f32; SUN_NRC_TOTAL_PARAMS];
        let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
        let mut rand_s = || -> f32 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((rng >> 40) as u32 as f32 / 16_777_216.0) * 2.0 - 1.0
        };
        let scale1 = (2.0 / SUN_NRC_INPUT_DIM as f32).sqrt() * 0.45;
        let scale2 = (2.0 / SUN_NRC_H1_DIM as f32).sqrt() * 0.45;
        let scale3 = (2.0 / SUN_NRC_H2_DIM as f32).sqrt() * 0.25;
        for w in &mut weights[SUN_NRC_W1_OFF..SUN_NRC_B1_OFF] {
            *w = rand_s() * scale1;
        }
        for w in &mut weights[SUN_NRC_W2_OFF..SUN_NRC_B2_OFF] {
            *w = rand_s() * scale2;
        }
        for w in &mut weights[SUN_NRC_W3_OFF..SUN_NRC_B3_OFF] {
            *w = rand_s() * scale3;
        }
        // Positive log1p neutral bias so gradients are immediately alive at frame 0.
        for b in &mut weights[SUN_NRC_B3_OFF..SUN_NRC_TOTAL_PARAMS] {
            *b = 0.12;
        }
        Self {
            cap_per_level: cap,
            hash_read: vec![[0.0; 4]; total_cells],
            hash_write: vec![[0.0; 4]; total_cells],
            weights,
            m: [0.0; SUN_NRC_TOTAL_PARAMS],
            v: [0.0; SUN_NRC_TOTAL_PARAMS],
            adam_step: 0,
            prev_sun_dir: Vec3::Y,
            sun_jumps_detected: 0,
            replay: Vec::with_capacity(SUN_NRC_REPLAY_CAP),
            replay_cursor: 0,
        }
    }

    /// Encode a sample/query into the `30`-float factored input vector using ONLY `hash_read`.
    /// Passing bounded `(sin/cos)` world position alongside `(sun_dir, view_dir, sun_time_bake)`
    /// lets the network remain sharp even when stale hash cells are flushed on a sudden sun jump.
    #[inline]
    #[must_use]
    pub fn encode(
        &self,
        pos: Vec3,
        normal: Vec3,
        view_dir: Vec3,
        sun_dir: Vec3,
        roughness: f32,
        static_sun_vis: f32,
        sky_vis: f32,
    ) -> [f32; SUN_NRC_INPUT_DIM] {
        let mut x = [0.0_f32; SUN_NRC_INPUT_DIM];
        let s = sun_dir.normalize_or(Vec3::Y);
        // Gate stale hash values down smoothly when queried at a different sun direction than cached.
        let hash_conf = ((self.prev_sun_dir.dot(s) - 0.85) / 0.15).clamp(0.0, 1.0);
        for (lvl, &cs) in SUN_NRC_LEVEL_CELL_SIZES_M.iter().enumerate() {
            let idx = lvl * self.cap_per_level
                + sun_nrc_hash_idx(pos, cs, lvl as u32, self.cap_per_level);
            let c = self.hash_read[idx];
            // Encode in log1p space so wide HDR dynamic range never blows up input activations.
            x[lvl * 3] = linear_to_log1p(c[0]) * hash_conf;
            x[lvl * 3 + 1] = linear_to_log1p(c[1]) * hash_conf;
            x[lvl * 3 + 2] = linear_to_log1p(c[2]) * hash_conf;
        }
        x[12] = (pos.x * 0.65).sin();
        x[13] = (pos.y * 0.65).sin();
        x[14] = (pos.z * 0.65).sin();
        x[15] = (pos.x * 0.65).cos();
        x[16] = (pos.y * 0.65).cos();
        x[17] = (pos.z * 0.65).cos();
        let v = view_dir.normalize_or(Vec3::Z);
        let n = normal.normalize_or(Vec3::Y);
        x[18] = s.x;
        x[19] = s.y;
        x[20] = s.z;
        x[21] = v.x;
        x[22] = v.y;
        x[23] = v.z;
        x[24] = n.x;
        x[25] = n.y;
        x[26] = n.z;
        x[27] = roughness.clamp(0.02, 1.0);
        x[28] = static_sun_vis.clamp(0.0, 1.0);
        x[29] = sky_vis.clamp(0.0, 1.0);
        x
    }

    #[inline]
    fn forward_with_cache(
        &self,
        x: &[f32; SUN_NRC_INPUT_DIM],
    ) -> (
        [f32; SUN_NRC_H1_DIM],
        [f32; SUN_NRC_H1_DIM],
        [f32; SUN_NRC_H2_DIM],
        [f32; SUN_NRC_H2_DIM],
        [f32; 3],
    ) {
        let mut z1 = [0.0_f32; SUN_NRC_H1_DIM];
        let mut h1 = [0.0_f32; SUN_NRC_H1_DIM];
        for j in 0..SUN_NRC_H1_DIM {
            let mut acc = self.weights[SUN_NRC_B1_OFF + j];
            let row = SUN_NRC_W1_OFF + j * SUN_NRC_INPUT_DIM;
            for i in 0..SUN_NRC_INPUT_DIM {
                acc += x[i] * self.weights[row + i];
            }
            z1[j] = acc;
            h1[j] = if acc >= 0.0 { acc } else { acc * LEAKY_SLOPE };
        }
        let mut z2 = [0.0_f32; SUN_NRC_H2_DIM];
        let mut h2 = [0.0_f32; SUN_NRC_H2_DIM];
        for j in 0..SUN_NRC_H2_DIM {
            let mut acc = self.weights[SUN_NRC_B2_OFF + j];
            let row = SUN_NRC_W2_OFF + j * SUN_NRC_H1_DIM;
            for i in 0..SUN_NRC_H1_DIM {
                acc += h1[i] * self.weights[row + i];
            }
            z2[j] = acc;
            h2[j] = if acc >= 0.0 { acc } else { acc * LEAKY_SLOPE };
        }
        let mut log_out = [0.0_f32; 3];
        for k in 0..3 {
            let mut acc = self.weights[SUN_NRC_B3_OFF + k];
            let row = SUN_NRC_W3_OFF + k * SUN_NRC_H2_DIM;
            for i in 0..SUN_NRC_H2_DIM {
                acc += h2[i] * self.weights[row + i];
            }
            log_out[k] = acc;
        }
        (z1, h1, z2, h2, log_out)
    }

    /// Predict linear HDR indirect bounce radiance at a query point.
    #[inline]
    #[must_use]
    pub fn infer(
        &self,
        pos: Vec3,
        normal: Vec3,
        view_dir: Vec3,
        sun_dir: Vec3,
        roughness: f32,
        static_sun_vis: f32,
        sky_vis: f32,
    ) -> Vec3 {
        let x = self.encode(
            pos,
            normal,
            view_dir,
            sun_dir,
            roughness,
            static_sun_vis,
            sky_vis,
        );
        let (_, _, _, _, log_out) = self.forward_with_cache(&x);
        Vec3::new(
            log1p_to_linear(log_out[0]),
            log1p_to_linear(log_out[1]),
            log1p_to_linear(log_out[2]),
        )
    }

    /// Run one zero-leakage online training step:
    /// 1. Detect sudden sun jumps → decay stale hash EMA values cleanly (keeps MLP memory!).
    /// 2. Compute gradients strictly against frozen `hash_read` (never target-leaked `hash_write`).
    /// 3. Update FP32 Adam master weights.
    /// 4. Deposit sample targets into `hash_write` and swap `hash_read <-> hash_write`.
    pub fn train_step(
        &mut self,
        samples: &[SunNrcSample],
        sun_dir: Vec3,
        lr: f32,
        hash_ema_alpha: f32,
    ) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let s_now = sun_dir.normalize_or(Vec3::Y);
        let sun_dot = self.prev_sun_dir.dot(s_now);
        let sun_jumped = self.adam_step > 0 && sun_dot < SUN_NRC_SUN_JUMP_COS;
        if sun_jumped {
            self.sun_jumps_detected = self.sun_jumps_detected.saturating_add(1);
            // Flush stale hash EMA values fast on sun jump while preserving the sun-conditioned MLP!
            for c in &mut self.hash_read {
                c[0] *= 0.15;
                c[1] *= 0.15;
                c[2] *= 0.15;
                c[3] *= 0.15;
            }
        }
        self.prev_sun_dir = s_now;

        let mut grads = [0.0_f32; SUN_NRC_TOTAL_PARAMS];
        let mut loss_sum = 0.0_f32;
        let mut active = 0u32;

        // Train jointly on live frame samples + stratified Time-of-Day Replay Ring.
        // Give each stratified past-time replay slot equal gradient voice (`2.0x`) so a long
        // stretch at dusk never drowns out dawn/noon memories.
        for (idx_s, s) in samples.iter().chain(self.replay.iter()).enumerate() {
            let is_replay = idx_s >= samples.len();
            if s.pos_weight[3] <= 0.0 {
                continue;
            }
            let pos = Vec3::new(s.pos_weight[0], s.pos_weight[1], s.pos_weight[2]);
            let normal = Vec3::new(
                s.normal_roughness[0],
                s.normal_roughness[1],
                s.normal_roughness[2],
            );
            let view_dir = Vec3::new(s.view_sun_vis[0], s.view_sun_vis[1], s.view_sun_vis[2]);
            let s_sun = Vec3::new(s.sun_dir[0], s.sun_dir[1], s.sun_dir[2]).normalize_or(s_now);
            let x = self.encode(
                pos,
                normal,
                view_dir,
                s_sun,
                s.normal_roughness[3],
                s.view_sun_vis[3],
                s.target_sky_vis[3],
            );
            let (z1, h1, z2, h2, log_out) = self.forward_with_cache(&x);
            let tgt_lin = [
                s.target_sky_vis[0].clamp(0.0, 32.0),
                s.target_sky_vis[1].clamp(0.0, 32.0),
                s.target_sky_vis[2].clamp(0.0, 32.0),
            ];
            let w = (s.pos_weight[3] * if is_replay { 2.0 } else { 1.0 }).clamp(0.05, 4.0);
            let mut d_out = [0.0_f32; 3];
            for k in 0..3 {
                let err = log_out[k] - linear_to_log1p(tgt_lin[k]);
                // Huber in log1p(HDR) space: quadratic near zero, firefly-proof on outliers.
                let abs_e = err.abs();
                let huber_d = 0.5_f32;
                let g_k = if abs_e <= huber_d {
                    err
                } else {
                    huber_d * err.signum()
                };
                loss_sum += if abs_e <= huber_d {
                    0.5 * err * err
                } else {
                    huber_d * (abs_e - 0.5 * huber_d)
                };
                d_out[k] = (g_k * w).clamp(-2.5, 2.5);
            }
            active += 1;

            let mut d_h2 = [0.0_f32; SUN_NRC_H2_DIM];
            for k in 0..3 {
                let dk = d_out[k];
                grads[SUN_NRC_B3_OFF + k] += dk;
                let row = SUN_NRC_W3_OFF + k * SUN_NRC_H2_DIM;
                for i in 0..SUN_NRC_H2_DIM {
                    grads[row + i] += dk * h2[i];
                    d_h2[i] += dk * self.weights[row + i];
                }
            }
            let mut d_h1 = [0.0_f32; SUN_NRC_H1_DIM];
            for j in 0..SUN_NRC_H2_DIM {
                let dz2 = d_h2[j] * if z2[j] >= 0.0 { 1.0 } else { LEAKY_SLOPE };
                grads[SUN_NRC_B2_OFF + j] += dz2;
                let row = SUN_NRC_W2_OFF + j * SUN_NRC_H1_DIM;
                for i in 0..SUN_NRC_H1_DIM {
                    grads[row + i] += dz2 * h1[i];
                    d_h1[i] += dz2 * self.weights[row + i];
                }
            }
            for j in 0..SUN_NRC_H1_DIM {
                let dz1 = d_h1[j] * if z1[j] >= 0.0 { 1.0 } else { LEAKY_SLOPE };
                grads[SUN_NRC_B1_OFF + j] += dz1;
                let row = SUN_NRC_W1_OFF + j * SUN_NRC_INPUT_DIM;
                for i in 0..SUN_NRC_INPUT_DIM {
                    grads[row + i] += dz1 * x[i];
                }
            }
        }

        if active > 0 {
            let inv_n = 1.0 / active as f32;
            self.adam_step = self.adam_step.saturating_add(1);
            let t = self.adam_step as f32;
            let beta1 = 0.9_f32;
            let beta2 = 0.99_f32;
            let eps = 1e-6_f32;
            let bc1 = 1.0 - beta1.powf(t);
            let bc2 = 1.0 - beta2.powf(t);
            let wd = 1e-4_f32;
            for i in 0..SUN_NRC_TOTAL_PARAMS {
                let g = grads[i] * inv_n + wd * self.weights[i];
                self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * g;
                self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * g * g;
                let m_hat = self.m[i] / bc1;
                let v_hat = self.v[i] / bc2;
                let step = lr * m_hat / (v_hat.sqrt() + eps);
                self.weights[i] = (self.weights[i] - step).clamp(-6.0, 6.0);
            }
        }

        // Write into separate hash_write buffer, then swap (zero intra-pass leakage/race).
        self.hash_write.copy_from_slice(&self.hash_read);
        let alpha = if sun_jumped {
            hash_ema_alpha.max(0.65)
        } else {
            hash_ema_alpha.clamp(0.05, 0.85)
        };
        for s in samples {
            if s.pos_weight[3] <= 0.0 {
                continue;
            }
            let pos = Vec3::new(s.pos_weight[0], s.pos_weight[1], s.pos_weight[2]);
            let tgt = [
                s.target_sky_vis[0].clamp(0.0, 32.0),
                s.target_sky_vis[1].clamp(0.0, 32.0),
                s.target_sky_vis[2].clamp(0.0, 32.0),
            ];
            for (lvl, &cs) in SUN_NRC_LEVEL_CELL_SIZES_M.iter().enumerate() {
                let idx = lvl * self.cap_per_level
                    + sun_nrc_hash_idx(pos, cs, lvl as u32, self.cap_per_level);
                let prev = &mut self.hash_write[idx];
                let a = if prev[3] < 0.5 { 1.0 } else { alpha };
                prev[0] = prev[0] + (tgt[0] - prev[0]) * a;
                prev[1] = prev[1] + (tgt[1] - prev[1]) * a;
                prev[2] = prev[2] + (tgt[2] - prev[2]) * a;
                prev[3] = (prev[3] + 1.0).min(64.0);
            }
        }
        std::mem::swap(&mut self.hash_read, &mut self.hash_write);

        // Sun-bucketed stratified replay ring: Dusk only replaces old Dusk samples,
        // never evicting Dawn or Noon from our 5.0 KiB memory!
        let az_bucket = (((s_now.z.atan2(s_now.x) + std::f32::consts::PI)
            / (2.0 * std::f32::consts::PI))
            * 8.0)
            .floor() as usize
            % 8;
        let bucket_base = az_bucket * (SUN_NRC_REPLAY_CAP / 8);
        let bucket_len = SUN_NRC_REPLAY_CAP / 8;
        if self.replay.len() < SUN_NRC_REPLAY_CAP {
            self.replay
                .resize(SUN_NRC_REPLAY_CAP, SunNrcSample::default());
        }
        let stride = (samples.len() / bucket_len).max(1);
        for (bi, s) in samples.iter().step_by(stride).take(bucket_len).enumerate() {
            if s.pos_weight[3] <= 0.0 {
                continue;
            }
            self.replay[bucket_base + (bi + self.replay_cursor) % bucket_len] = *s;
        }
        self.replay_cursor = self.replay_cursor.wrapping_add(1);

        if active > 0 {
            loss_sum / (active as f32 * 3.0)
        } else {
            0.0
        }
    }

    /// Export packed `f16x2` inference weights (`11,912 B <= 16 KiB` SRAM).
    #[must_use]
    pub fn export_fp16_words(&self) -> Vec<u32> {
        pack_sun_nrc_weights_fp16(&self.weights)
    }
}

/// WGSL workgroup-resident `Sun-NRC v2` inference shader (`11.6 KiB` packed FP16 weights in SRAM).
pub const WGSL_SUN_NRC_INFER: &str = r#"
struct SunNrcUniforms {
    counts: vec4<u32>,
    sun_dir_decay: vec4<f32>,
    adam_params: vec4<f32>,
    misc: vec4<f32>,
};

struct SunNrcQuery {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    view_sun_vis: vec4<f32>,
    sky_vis_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SunNrcUniforms;
@group(0) @binding(1) var<storage, read> hash_read: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> weights_fp16: array<u32>;
@group(0) @binding(3) var<storage, read> queries: array<SunNrcQuery>;
@group(0) @binding(4) var<storage, read_write> out_radiance: array<vec4<f32>>;

const IN_DIM: u32 = 30u;
const H1_DIM: u32 = 64u;
const H2_DIM: u32 = 64u;
const W1_OFF: u32 = 0u;
const B1_OFF: u32 = 1920u;
const W2_OFF: u32 = 1984u;
const B2_OFF: u32 = 6080u;
const W3_OFF: u32 = 6144u;
const B3_OFF: u32 = 6336u;
const TOTAL_WORDS: u32 = 3170u;
const LEAKY: f32 = 0.05;

var<workgroup> wg_w: array<u32, 3170>;

fn w_get(idx: u32) -> f32 {
    let pair = unpack2x16float(wg_w[idx >> 1u]);
    return select(pair.x, pair.y, (idx & 1u) != 0u);
}

fn hash_idx(pos: vec3<f32>, cell_size: f32, level: u32, cap: u32) -> u32 {
    let inv = 1.0 / max(cell_size, 0.05);
    let ix = i32(floor(pos.x * inv));
    let iy = i32(floor(pos.y * inv));
    let iz = i32(floor(pos.z * inv));
    let h = (bitcast<u32>(ix) * 73856093u)
          ^ (bitcast<u32>(iy) * 19349663u)
          ^ (bitcast<u32>(iz) * 83492791u)
          ^ (level * 0x9E3779B9u);
    return h & (cap - 1u);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // Load entire 11.6 KiB FP16 Sun-NRC network once per workgroup into SRAM.
    for (var wi: u32 = lid.x; wi < TOTAL_WORDS; wi = wi + 64u) {
        wg_w[wi] = weights_fp16[wi];
    }
    workgroupBarrier();

    let qi = gid.x;
    if (qi >= u.counts.x) { return; }
    let q = queries[qi];
    if (q.pos_depth.w < 0.0) {
        out_radiance[qi] = vec4<f32>(0.0);
        return;
    }

    let cap = max(u.counts.y, 64u);
    let pos = q.pos_depth.xyz;
    var cs = array<f32, 4>(0.25, 0.75, 2.25, 6.75);
    var x: array<f32, 30>;
    let sd = normalize(u.sun_dir_decay.xyz);
    for (var lvl: u32 = 0u; lvl < 4u; lvl = lvl + 1u) {
        let c = hash_read[lvl * cap + hash_idx(pos, cs[lvl], lvl, cap)];
        x[lvl * 3u]      = log(1.0 + max(c.x, 0.0)) * u.sun_dir_decay.w;
        x[lvl * 3u + 1u] = log(1.0 + max(c.y, 0.0)) * u.sun_dir_decay.w;
        x[lvl * 3u + 2u] = log(1.0 + max(c.z, 0.0)) * u.sun_dir_decay.w;
    }
    x[12] = sin(pos.x * 0.65);
    x[13] = sin(pos.y * 0.65);
    x[14] = sin(pos.z * 0.65);
    x[15] = cos(pos.x * 0.65);
    x[16] = cos(pos.y * 0.65);
    x[17] = cos(pos.z * 0.65);
    let vd = normalize(q.view_sun_vis.xyz);
    let nd = normalize(q.normal_roughness.xyz);
    x[18] = sd.x; x[19] = sd.y; x[20] = sd.z;
    x[21] = vd.x; x[22] = vd.y; x[23] = vd.z;
    x[24] = nd.x; x[25] = nd.y; x[26] = nd.z;
    x[27] = clamp(q.normal_roughness.w, 0.02, 1.0);
    x[28] = clamp(q.view_sun_vis.w, 0.0, 1.0);
    x[29] = clamp(q.sky_vis_pad.x, 0.0, 1.0);

    var h1: array<f32, 64>;
    for (var j: u32 = 0u; j < H1_DIM; j = j + 1u) {
        var acc = w_get(B1_OFF + j);
        let row = W1_OFF + j * IN_DIM;
        for (var i: u32 = 0u; i < IN_DIM; i = i + 1u) {
            acc = acc + x[i] * w_get(row + i);
        }
        h1[j] = select(acc * LEAKY, acc, acc >= 0.0);
    }

    var h2: array<f32, 64>;
    for (var j: u32 = 0u; j < H2_DIM; j = j + 1u) {
        var acc = w_get(B2_OFF + j);
        let row = W2_OFF + j * H1_DIM;
        for (var i: u32 = 0u; i < H1_DIM; i = i + 1u) {
            acc = acc + h1[i] * w_get(row + i);
        }
        h2[j] = select(acc * LEAKY, acc, acc >= 0.0);
    }

    var rgb = vec3<f32>(0.0);
    for (var k: u32 = 0u; k < 3u; k = k + 1u) {
        var acc = w_get(B3_OFF + k);
        let row = W3_OFF + k * H2_DIM;
        for (var i: u32 = 0u; i < H2_DIM; i = i + 1u) {
            acc = acc + h2[i] * w_get(row + i);
        }
        rgb[k] = max(exp(clamp(acc, -6.0, 4.0)) - 1.0, 0.0);
    }
    out_radiance[qi] = vec4<f32>(rgb, 1.0);
}
"#;

/// Native `enable f16;` workgroup-resident `Sun-NRC v2` inference shader (`11.6 KiB` SRAM).
///
/// Binds the exact same packed `f16` weight buffer (`3,170 × vec2<f16>` = `12,680 B`, `0 B` extra
/// VRAM, `4/8` storage buffers) directly as `array<vec2<f16>>` into workgroup SRAM, eliminating
/// per-weight `unpack2x16float` + `select` overhead and vectorizing all 3 MLP layers into
/// `vec4<f32>` dot products while keeping all accumulation, `log1p`, `exp`, and finite guards in
/// `f32` so high-radiance (`> 65,504`) inputs never overflow to `Inf`/`NaN`.
pub const WGSL_SUN_NRC_INFER_F16: &str = r#"
enable f16;

struct SunNrcUniforms {
    counts: vec4<u32>,
    sun_dir_decay: vec4<f32>,
    adam_params: vec4<f32>,
    misc: vec4<f32>,
};

struct SunNrcQuery {
    pos_depth: vec4<f32>,
    normal_roughness: vec4<f32>,
    view_sun_vis: vec4<f32>,
    sky_vis_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SunNrcUniforms;
@group(0) @binding(1) var<storage, read> hash_read: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> weights_fp16: array<vec2<f16>>;
@group(0) @binding(3) var<storage, read> queries: array<SunNrcQuery>;
@group(0) @binding(4) var<storage, read_write> out_radiance: array<vec4<f32>>;

const IN_DIM: u32 = 30u;
const H1_DIM: u32 = 64u;
const H2_DIM: u32 = 64u;
const W1_PAIR_OFF: u32 = 0u;      // 0 / 2
const B1_PAIR_OFF: u32 = 960u;    // 1920 / 2
const W2_PAIR_OFF: u32 = 992u;    // 1984 / 2
const B2_PAIR_OFF: u32 = 3040u;   // 6080 / 2
const W3_PAIR_OFF: u32 = 3072u;   // 6144 / 2
const B3_PAIR_OFF: u32 = 3168u;   // 6336 / 2
const TOTAL_WORDS: u32 = 3170u;
const LEAKY: f32 = 0.05;

var<workgroup> wg_w: array<vec2<f16>, 3170>;

fn sun_nrc_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn sun_nrc_clean(v: f32) -> f32 {
    return select(0.0, v, sun_nrc_is_finite(v));
}

fn sun_nrc_clean3(v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(sun_nrc_clean(v.x), sun_nrc_clean(v.y), sun_nrc_clean(v.z));
}

fn sun_nrc_norm_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let c = sun_nrc_clean3(v);
    let l2 = dot(c, c);
    return select(fallback, c * inverseSqrt(l2), l2 > 1e-12);
}

fn w_vec4(pair_base: u32) -> vec4<f32> {
    let p0 = vec2<f32>(wg_w[pair_base]);
    let p1 = vec2<f32>(wg_w[pair_base + 1u]);
    return vec4<f32>(p0.x, p0.y, p1.x, p1.y);
}

fn w_scalar_pair(pair_off: u32, idx: u32) -> f32 {
    let p = vec2<f32>(wg_w[pair_off + (idx >> 1u)]);
    return select(p.x, p.y, (idx & 1u) != 0u);
}

fn hash_idx(pos: vec3<f32>, cell_size: f32, level: u32, cap: u32) -> u32 {
    let inv = 1.0 / max(cell_size, 0.05);
    let ix = i32(floor(pos.x * inv));
    let iy = i32(floor(pos.y * inv));
    let iz = i32(floor(pos.z * inv));
    let h = (bitcast<u32>(ix) * 73856093u)
          ^ (bitcast<u32>(iy) * 19349663u)
          ^ (bitcast<u32>(iz) * 83492791u)
          ^ (level * 0x9E3779B9u);
    return h & (cap - 1u);
}

fn lrelu(v: f32) -> f32 {
    return select(v * LEAKY, v, v >= 0.0);
}

fn lrelu4(v: vec4<f32>) -> vec4<f32> {
    return select(v * LEAKY, v, v >= vec4<f32>(0.0));
}

fn dot_layer1(row_p: u32, bias: f32, x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, x3: vec4<f32>, x4: vec4<f32>, x5: vec4<f32>, x6: vec4<f32>, x7: vec2<f32>) -> f32 {
    var acc = bias;
    acc = acc + dot(x0, w_vec4(row_p + 0u));
    acc = acc + dot(x1, w_vec4(row_p + 2u));
    acc = acc + dot(x2, w_vec4(row_p + 4u));
    acc = acc + dot(x3, w_vec4(row_p + 6u));
    acc = acc + dot(x4, w_vec4(row_p + 8u));
    acc = acc + dot(x5, w_vec4(row_p + 10u));
    acc = acc + dot(x6, w_vec4(row_p + 12u));
    acc = acc + dot(x7, vec2<f32>(wg_w[row_p + 14u]));
    return acc;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // Load entire 11.6 KiB native f16 Sun-NRC network once per workgroup into SRAM.
    for (var wi: u32 = lid.x; wi < TOTAL_WORDS; wi = wi + 64u) {
        wg_w[wi] = weights_fp16[wi];
    }
    workgroupBarrier();

    let qi = gid.x;
    if (qi >= u.counts.x) { return; }
    let q = queries[qi];
    if (!sun_nrc_is_finite(q.pos_depth.w) || q.pos_depth.w < 0.0) {
        out_radiance[qi] = vec4<f32>(0.0);
        return;
    }

    let cap = max(u.counts.y, 64u);
    let pos = clamp(sun_nrc_clean3(q.pos_depth.xyz), vec3<f32>(-1e5), vec3<f32>(1e5));
    let decay = clamp(sun_nrc_clean(u.sun_dir_decay.w), 0.0, 4.0);
    let h0 = log(vec3<f32>(1.0) + max(sun_nrc_clean3(hash_read[hash_idx(pos, 0.25, 0u, cap)].xyz), vec3<f32>(0.0))) * decay;
    let h1_in = log(vec3<f32>(1.0) + max(sun_nrc_clean3(hash_read[cap + hash_idx(pos, 0.75, 1u, cap)].xyz), vec3<f32>(0.0))) * decay;
    let h2_in = log(vec3<f32>(1.0) + max(sun_nrc_clean3(hash_read[2u * cap + hash_idx(pos, 2.25, 2u, cap)].xyz), vec3<f32>(0.0))) * decay;
    let h3_in = log(vec3<f32>(1.0) + max(sun_nrc_clean3(hash_read[3u * cap + hash_idx(pos, 6.75, 3u, cap)].xyz), vec3<f32>(0.0))) * decay;

    let sd = sun_nrc_norm_or(u.sun_dir_decay.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let vd = sun_nrc_norm_or(q.view_sun_vis.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let nd = sun_nrc_norm_or(q.normal_roughness.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let rough = clamp(sun_nrc_clean(q.normal_roughness.w), 0.02, 1.0);
    let sun_vis = clamp(sun_nrc_clean(q.view_sun_vis.w), 0.0, 1.0);
    let sky_vis = clamp(sun_nrc_clean(q.sky_vis_pad.x), 0.0, 1.0);

    // Pack 30-dim input into 7 x vec4<f32> + 1 x vec2<f32> for vectorized dot products.
    let x0 = vec4<f32>(h0.x, h0.y, h0.z, h1_in.x);
    let x1 = vec4<f32>(h1_in.y, h1_in.z, h2_in.x, h2_in.y);
    let x2 = vec4<f32>(h2_in.z, h3_in.x, h3_in.y, h3_in.z);
    let x3 = vec4<f32>(sin(pos.x * 0.65), sin(pos.y * 0.65), sin(pos.z * 0.65), cos(pos.x * 0.65));
    let x4 = vec4<f32>(cos(pos.y * 0.65), cos(pos.z * 0.65), sd.x, sd.y);
    let x5 = vec4<f32>(sd.z, vd.x, vd.y, vd.z);
    let x6 = vec4<f32>(nd.x, nd.y, nd.z, rough);
    let x7 = vec2<f32>(sun_vis, sky_vis);

    var h1_v: array<vec4<f32>, 16>;
    for (var jg: u32 = 0u; jg < 16u; jg = jg + 1u) {
        let j0 = jg * 4u;
        let b = w_vec4(B1_PAIR_OFF + jg * 2u);
        h1_v[jg] = lrelu4(vec4<f32>(
            dot_layer1(W1_PAIR_OFF + (j0 + 0u) * 15u, b.x, x0, x1, x2, x3, x4, x5, x6, x7),
            dot_layer1(W1_PAIR_OFF + (j0 + 1u) * 15u, b.y, x0, x1, x2, x3, x4, x5, x6, x7),
            dot_layer1(W1_PAIR_OFF + (j0 + 2u) * 15u, b.z, x0, x1, x2, x3, x4, x5, x6, x7),
            dot_layer1(W1_PAIR_OFF + (j0 + 3u) * 15u, b.w, x0, x1, x2, x3, x4, x5, x6, x7),
        ));
    }

    var h2_v: array<vec4<f32>, 16>;
    for (var jg: u32 = 0u; jg < 16u; jg = jg + 1u) {
        let j0 = jg * 4u;
        let b = w_vec4(B2_PAIR_OFF + jg * 2u);
        var a0 = b.x;
        var a1 = b.y;
        var a2 = b.z;
        var a3 = b.w;
        let r0 = W2_PAIR_OFF + (j0 + 0u) * 32u;
        let r1 = W2_PAIR_OFF + (j0 + 1u) * 32u;
        let r2 = W2_PAIR_OFF + (j0 + 2u) * 32u;
        let r3 = W2_PAIR_OFF + (j0 + 3u) * 32u;
        for (var ig: u32 = 0u; ig < 16u; ig = ig + 1u) {
            let hv = h1_v[ig];
            let off = ig * 2u;
            a0 = a0 + dot(hv, w_vec4(r0 + off));
            a1 = a1 + dot(hv, w_vec4(r1 + off));
            a2 = a2 + dot(hv, w_vec4(r2 + off));
            a3 = a3 + dot(hv, w_vec4(r3 + off));
        }
        h2_v[jg] = lrelu4(vec4<f32>(a0, a1, a2, a3));
    }

    var o0 = w_scalar_pair(B3_PAIR_OFF, 0u);
    var o1 = w_scalar_pair(B3_PAIR_OFF, 1u);
    var o2 = w_scalar_pair(B3_PAIR_OFF, 2u);
    for (var ig: u32 = 0u; ig < 16u; ig = ig + 1u) {
        let hv = h2_v[ig];
        let off = ig * 2u;
        o0 = o0 + dot(hv, w_vec4(W3_PAIR_OFF + 0u * 32u + off));
        o1 = o1 + dot(hv, w_vec4(W3_PAIR_OFF + 1u * 32u + off));
        o2 = o2 + dot(hv, w_vec4(W3_PAIR_OFF + 2u * 32u + off));
    }
    let rgb = vec3<f32>(
        max(exp(clamp(sun_nrc_clean(o0), -6.0, 4.0)) - 1.0, 0.0),
        max(exp(clamp(sun_nrc_clean(o1), -6.0, 4.0)) - 1.0, 0.0),
        max(exp(clamp(sun_nrc_clean(o2), -6.0, 4.0)) - 1.0, 0.0),
    );
    out_radiance[qi] = vec4<f32>(rgb, 1.0);
}
"#;

/// Default pre-allocated sample capacity for [`SunNrcGpuRunner`] (`80 KiB`).
pub const SUN_NRC_GPU_DEFAULT_MAX_SAMPLES: usize = 1024;
/// Default pre-allocated query capacity for [`SunNrcGpuRunner`] (`256 KiB`).
pub const SUN_NRC_GPU_DEFAULT_MAX_QUERIES: usize = 4096;

/// WGSL on-GPU training shader for `Sun-NRC v2`:
/// - `cs_grad_accum`: reads frozen `hash_read` (zero target leakage) + `weights_f32` + `samples`,
///   runs forward + `log1p` Huber backprop per sample, accumulates clamped `Q12` fixed-point
///   gradients into a storage buffer (`grads_q12: array<atomic<i32>>`) — works within strict
///   `16 KiB` workgroup SRAM limits across Metal, Vulkan, DX12, and WebGPU!
/// - `cs_adam_and_pack`: one thread per `f16x2` weight word updates FP32 Adam master state
///   `(weights_f32, adam_mv)`, clears `grads_q12`, and packs `weights_fp16` in-VRAM.
///
/// Uses `7` storage buffers total (`<= 8` WebGPU default `maxStorageBuffersPerShaderStage`).
pub const WGSL_SUN_NRC_TRAIN: &str = r#"
struct SunNrcUniforms {
    counts: vec4<u32>,
    sun_dir_decay: vec4<f32>,
    adam_params: vec4<f32>,
    misc: vec4<f32>,
};

struct SunNrcSample {
    pos_weight: vec4<f32>,
    normal_roughness: vec4<f32>,
    view_sun_vis: vec4<f32>,
    target_sky_vis: vec4<f32>,
    sun_dir: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SunNrcUniforms;
@group(0) @binding(1) var<storage, read> hash_read: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> samples: array<SunNrcSample>;
@group(0) @binding(3) var<storage, read_write> weights_f32: array<f32>;
@group(0) @binding(4) var<storage, read_write> adam_mv: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> grads_q12: array<atomic<i32>>;
@group(0) @binding(6) var<storage, read_write> weights_fp16: array<u32>;
// [0] = active_count, [1] = loss_q12, [2] = last_active_count, [3] = last_loss_q12
@group(0) @binding(7) var<storage, read_write> stats: array<atomic<i32>>;

const IN_DIM: u32 = 30u;
const H1_DIM: u32 = 64u;
const H2_DIM: u32 = 64u;
const W1_OFF: u32 = 0u;
const B1_OFF: u32 = 1920u;
const W2_OFF: u32 = 1984u;
const B2_OFF: u32 = 6080u;
const W3_OFF: u32 = 6144u;
const B3_OFF: u32 = 6336u;
const TOTAL_PARAMS: u32 = 6339u;
const TOTAL_WORDS: u32 = 3170u;
const LEAKY: f32 = 0.05;
const Q12_SCALE: f32 = 4096.0;
const Q12_CLAMP: f32 = 16.0;

fn norm_or(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(fallback, v * inverseSqrt(l2), l2 > 1e-12);
}

fn hash_idx(pos: vec3<f32>, cell_size: f32, level: u32, cap: u32) -> u32 {
    let inv = 1.0 / max(cell_size, 0.05);
    let ix = i32(floor(pos.x * inv));
    let iy = i32(floor(pos.y * inv));
    let iz = i32(floor(pos.z * inv));
    let h = (bitcast<u32>(ix) * 73856093u)
          ^ (bitcast<u32>(iy) * 19349663u)
          ^ (bitcast<u32>(iz) * 83492791u)
          ^ (level * 0x9E3779B9u);
    return h & (cap - 1u);
}

fn add_grad(idx: u32, g: f32) {
    let q = i32(round(clamp(g, -Q12_CLAMP, Q12_CLAMP) * Q12_SCALE));
    if (q != 0) {
        atomicAdd(&grads_q12[idx], q);
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_grad_accum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let si = gid.x;
    if (si >= u.counts.x) { return; }
    let s = samples[si];
    if (s.pos_weight.w <= 0.0) { return; }

    let cap = max(u.counts.y, 64u);
    let max_hdr = max(u.misc.z, 1.0);
    let hash_decay = u.misc.w;
    let pos = s.pos_weight.xyz;
    let sd_now = norm_or(u.sun_dir_decay.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let s_sun = norm_or(s.sun_dir.xyz, sd_now);
    let hash_conf = clamp((dot(sd_now, s_sun) - 0.85) / 0.15, 0.0, 1.0);

    var cs = array<f32, 4>(0.25, 0.75, 2.25, 6.75);
    var x: array<f32, 30>;
    for (var lvl: u32 = 0u; lvl < 4u; lvl = lvl + 1u) {
        let c = hash_read[lvl * cap + hash_idx(pos, cs[lvl], lvl, cap)] * hash_decay;
        x[lvl * 3u]      = log(1.0 + clamp(c.x, 0.0, max_hdr)) * hash_conf;
        x[lvl * 3u + 1u] = log(1.0 + clamp(c.y, 0.0, max_hdr)) * hash_conf;
        x[lvl * 3u + 2u] = log(1.0 + clamp(c.z, 0.0, max_hdr)) * hash_conf;
    }
    x[12] = sin(pos.x * 0.65);
    x[13] = sin(pos.y * 0.65);
    x[14] = sin(pos.z * 0.65);
    x[15] = cos(pos.x * 0.65);
    x[16] = cos(pos.y * 0.65);
    x[17] = cos(pos.z * 0.65);
    let vd = norm_or(s.view_sun_vis.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let nd = norm_or(s.normal_roughness.xyz, vec3<f32>(0.0, 1.0, 0.0));
    x[18] = s_sun.x; x[19] = s_sun.y; x[20] = s_sun.z;
    x[21] = vd.x;    x[22] = vd.y;    x[23] = vd.z;
    x[24] = nd.x;    x[25] = nd.y;    x[26] = nd.z;
    x[27] = clamp(s.normal_roughness.w, 0.02, 1.0);
    x[28] = clamp(s.view_sun_vis.w, 0.0, 1.0);
    x[29] = clamp(s.target_sky_vis.w, 0.0, 1.0);

    var h1: array<f32, 64>;
    for (var j: u32 = 0u; j < H1_DIM; j = j + 1u) {
        var acc = weights_f32[B1_OFF + j];
        let row = W1_OFF + j * IN_DIM;
        for (var i: u32 = 0u; i < IN_DIM; i = i + 1u) {
            acc = acc + x[i] * weights_f32[row + i];
        }
        h1[j] = select(acc * LEAKY, acc, acc >= 0.0);
    }

    var h2: array<f32, 64>;
    for (var j: u32 = 0u; j < H2_DIM; j = j + 1u) {
        var acc = weights_f32[B2_OFF + j];
        let row = W2_OFF + j * H1_DIM;
        for (var i: u32 = 0u; i < H1_DIM; i = i + 1u) {
            acc = acc + h1[i] * weights_f32[row + i];
        }
        h2[j] = select(acc * LEAKY, acc, acc >= 0.0);
    }

    var log_out = vec3<f32>(0.0);
    for (var k: u32 = 0u; k < 3u; k = k + 1u) {
        var acc = weights_f32[B3_OFF + k];
        let row = W3_OFF + k * H2_DIM;
        for (var i: u32 = 0u; i < H2_DIM; i = i + 1u) {
            acc = acc + h2[i] * weights_f32[row + i];
        }
        log_out[k] = acc;
    }

    let tgt_lin = clamp(s.target_sky_vis.xyz, vec3<f32>(0.0), vec3<f32>(max_hdr));
    let w = clamp(s.pos_weight.w, 0.05, 4.0);
    let huber_d = 0.5;
    var d_out = vec3<f32>(0.0);
    var loss_sample = 0.0;
    for (var k: u32 = 0u; k < 3u; k = k + 1u) {
        let err = log_out[k] - log(1.0 + tgt_lin[k]);
        let abs_e = abs(err);
        let g_k = select(huber_d * sign(err), err, abs_e <= huber_d);
        loss_sample = loss_sample + select(
            huber_d * (abs_e - 0.5 * huber_d),
            0.5 * err * err,
            abs_e <= huber_d,
        );
        d_out[k] = clamp(g_k * w, -2.5, 2.5);
    }

    atomicAdd(&stats[0], 1);
    atomicAdd(&stats[1], i32(round(clamp(loss_sample, 0.0, Q12_CLAMP) * Q12_SCALE)));

    var d_h2: array<f32, 64>;
    for (var i: u32 = 0u; i < H2_DIM; i = i + 1u) {
        d_h2[i] = 0.0;
    }
    for (var k: u32 = 0u; k < 3u; k = k + 1u) {
        let dk = d_out[k];
        add_grad(B3_OFF + k, dk);
        let row = W3_OFF + k * H2_DIM;
        for (var i: u32 = 0u; i < H2_DIM; i = i + 1u) {
            add_grad(row + i, dk * h2[i]);
            d_h2[i] = d_h2[i] + dk * weights_f32[row + i];
        }
    }

    var d_h1: array<f32, 64>;
    for (var i: u32 = 0u; i < H1_DIM; i = i + 1u) {
        d_h1[i] = 0.0;
    }
    for (var j: u32 = 0u; j < H2_DIM; j = j + 1u) {
        let dz2 = d_h2[j] * select(LEAKY, 1.0, h2[j] >= 0.0);
        add_grad(B2_OFF + j, dz2);
        let row = W2_OFF + j * H1_DIM;
        for (var i: u32 = 0u; i < H1_DIM; i = i + 1u) {
            add_grad(row + i, dz2 * h1[i]);
            d_h1[i] = d_h1[i] + dz2 * weights_f32[row + i];
        }
    }

    for (var j: u32 = 0u; j < H1_DIM; j = j + 1u) {
        let dz1 = d_h1[j] * select(LEAKY, 1.0, h1[j] >= 0.0);
        add_grad(B1_OFF + j, dz1);
        let row = W1_OFF + j * IN_DIM;
        for (var i: u32 = 0u; i < IN_DIM; i = i + 1u) {
            add_grad(row + i, dz1 * x[i]);
        }
    }
}

fn adam_update_one(
    idx: u32,
    active_cnt: i32,
    inv_n: f32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    bc1: f32,
    bc2: f32,
    wd: f32,
) -> f32 {
    let g_q = atomicExchange(&grads_q12[idx], 0);
    var w = weights_f32[idx];
    if (active_cnt > 0) {
        let g = (f32(g_q) / Q12_SCALE) * inv_n + wd * w;
        let mv = adam_mv[idx];
        let m = beta1 * mv.x + (1.0 - beta1) * g;
        let v = beta2 * mv.y + (1.0 - beta2) * g * g;
        adam_mv[idx] = vec2<f32>(m, v);
        let step = lr * (m / bc1) / (sqrt(v / bc2) + eps);
        w = clamp(w - step, -6.0, 6.0);
        weights_f32[idx] = w;
    }
    return w;
}

@compute @workgroup_size(64, 1, 1)
fn cs_adam_and_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let wi = gid.x;
    if (wi >= TOTAL_WORDS) { return; }
    let active_cnt = atomicLoad(&stats[0]);
    let inv_n = 1.0 / max(f32(active_cnt), 1.0);
    let t = max(f32(u.counts.z), 1.0);
    let lr = u.adam_params.x;
    let beta1 = u.adam_params.y;
    let beta2 = u.adam_params.z;
    let eps = u.adam_params.w;
    let bc1 = max(1.0 - pow(beta1, t), 1e-6);
    let bc2 = max(1.0 - pow(beta2, t), 1e-6);
    let wd = u.misc.x;

    let i0 = wi * 2u;
    let i1 = i0 + 1u;
    let w0 = adam_update_one(i0, active_cnt, inv_n, lr, beta1, beta2, eps, bc1, bc2, wd);
    var w1 = 0.0;
    if (i1 < TOTAL_PARAMS) {
        w1 = adam_update_one(i1, active_cnt, inv_n, lr, beta1, beta2, eps, bc1, bc2, wd);
    }
    weights_fp16[wi] = pack2x16float(vec2<f32>(w0, w1));
}
"#;

/// WGSL double-buffered hash snapshot update for `Sun-NRC v2`:
/// - `cs_hash_copy`: parallel decay-copy `hash_write[i] = hash_read[i] * sun_decay`.
/// - `cs_hash_deposit`: 4 workgroups (`wg_id.x = level`) x 16 bucket-sharded lanes (`h & 15 == lid.x`)
///   deposit sample targets into `hash_write` in exact ascending sample order (zero races, zero
///   atomics, bit-exact with CPU sequential deposit), then snapshot and clear `stats[0..2]`.
pub const WGSL_SUN_NRC_HASH_UPDATE: &str = r#"
struct SunNrcUniforms {
    counts: vec4<u32>,
    sun_dir_decay: vec4<f32>,
    adam_params: vec4<f32>,
    misc: vec4<f32>,
};

struct SunNrcSample {
    pos_weight: vec4<f32>,
    normal_roughness: vec4<f32>,
    view_sun_vis: vec4<f32>,
    target_sky_vis: vec4<f32>,
    sun_dir: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SunNrcUniforms;
@group(0) @binding(1) var<storage, read> hash_read: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> hash_write: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> samples: array<SunNrcSample>;
@group(0) @binding(4) var<storage, read_write> stats: array<atomic<i32>>;

fn hash_idx(pos: vec3<f32>, cell_size: f32, level: u32, cap: u32) -> u32 {
    let inv = 1.0 / max(cell_size, 0.05);
    let ix = i32(floor(pos.x * inv));
    let iy = i32(floor(pos.y * inv));
    let iz = i32(floor(pos.z * inv));
    let h = (bitcast<u32>(ix) * 73856093u)
          ^ (bitcast<u32>(iy) * 19349663u)
          ^ (bitcast<u32>(iz) * 83492791u)
          ^ (level * 0x9E3779B9u);
    return h & (cap - 1u);
}

@compute @workgroup_size(64, 1, 1)
fn cs_hash_copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total_cells = max(u.counts.y, 64u) * 4u;
    if (idx >= total_cells) { return; }
    hash_write[idx] = hash_read[idx] * u.misc.w;
}

@compute @workgroup_size(16, 1, 1)
fn cs_hash_deposit(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lvl = wg_id.x;
    let shard = lid.x;
    if (lvl >= 4u) { return; }
    if (lvl == 0u && shard == 0u) {
        let act = atomicExchange(&stats[0], 0);
        let lq = atomicExchange(&stats[1], 0);
        atomicStore(&stats[2], act);
        atomicStore(&stats[3], lq);
    }
    let cap = max(u.counts.y, 64u);
    let max_hdr = max(u.misc.z, 1.0);
    let alpha = u.misc.y;
    let cell_size = select(select(0.25, 0.75, lvl == 1u), select(2.25, 6.75, lvl == 3u), lvl >= 2u);
    let n = u.counts.x;
    for (var si: u32 = 0u; si < n; si = si + 1u) {
        let s = samples[si];
        if (s.pos_weight.w <= 0.0) { continue; }
        let bucket = hash_idx(s.pos_weight.xyz, cell_size, lvl, cap);
        if ((bucket & 15u) != shard) { continue; }
        let idx = lvl * cap + bucket;
        let prev = hash_write[idx];
        let a = select(alpha, 1.0, prev.w < 0.5);
        let tgt = clamp(s.target_sky_vis.xyz, vec3<f32>(0.0), vec3<f32>(max_hdr));
        hash_write[idx] = vec4<f32>(prev.xyz + (tgt - prev.xyz) * a, min(prev.w + 1.0, 64.0));
    }
}
"#;

/// Snapshot returned by [`SunNrcGpuRunner::sync_to_cpu_for_test`].
#[derive(Clone, Debug)]
pub struct SunNrcGpuTestSnapshot {
    pub cache: SunNrcCache,
    pub weights_fp16: Vec<u32>,
    pub last_loss: f32,
    pub last_active: u32,
}

/// Resident `wgpu` runner for `Sun-NRC v2` on-GPU training, hash ping-pong updates, and
/// SRAM-resident FP16 inference. Steady-state dispatches perform zero allocations, zero
/// bind-group rebuilds (for a fixed `out_buf`), and zero CPU readbacks.
#[derive(Debug)]
pub struct SunNrcGpuRunner {
    device: wgpu::Device,
    pub cap_per_level: usize,
    pub max_samples: usize,
    pub max_queries: usize,
    pub adam_step: u32,
    pub frame_idx: u32,
    pub prev_sun_dir: Vec3,
    pub sun_jumps_detected: u32,
    hash_read_idx: usize,
    native_f16: bool,

    vram_bytes: u64,

    u_train_buf: wgpu::Buffer,
    u_infer_buf: wgpu::Buffer,
    hash_bufs: [wgpu::Buffer; 2],
    samples_buf: wgpu::Buffer,
    queries_buf: wgpu::Buffer,
    weights_f32_buf: wgpu::Buffer,
    weights_fp16_buf: wgpu::Buffer,
    stats_buf: wgpu::Buffer,

    grad_pipeline: wgpu::ComputePipeline,
    adam_pipeline: wgpu::ComputePipeline,
    hash_copy_pipeline: wgpu::ComputePipeline,
    hash_deposit_pipeline: wgpu::ComputePipeline,
    infer_pipeline: wgpu::ComputePipeline,
    infer_bgl: wgpu::BindGroupLayout,

    bg_train: [wgpu::BindGroup; 2],
    bg_hash: [wgpu::BindGroup; 2],
    cached_infer_bgs: Option<(wgpu::Buffer, [wgpu::BindGroup; 2])>,
}

impl SunNrcGpuRunner {
    /// Allocate resident GPU buffers, compile compute pipelines, and cache ping-pong bind groups.
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, cache: &SunNrcCache) -> Self {
        Self::with_capacities(
            device,
            queue,
            cache,
            SUN_NRC_GPU_DEFAULT_MAX_SAMPLES,
            SUN_NRC_GPU_DEFAULT_MAX_QUERIES,
        )
    }

    /// Allocate resident GPU runner with explicit max sample/query batch capacities.
    ///
    /// Automatically opts into native `enable f16;` inference when `device.features()` enables
    /// `wgpu::Features::SHADER_F16` (verified `2.30x` faster on Apple M5 Metal with `0.000000`
    /// max abs error and `0 B` extra VRAM), falling back cleanly to `u32`/`f32` otherwise.
    #[must_use]
    pub fn with_capacities(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cache: &SunNrcCache,
        max_samples: usize,
        max_queries: usize,
    ) -> Self {
        let prefer_f16 = device.features().contains(wgpu::Features::SHADER_F16);
        Self::with_capacities_and_f16_mode(device, queue, cache, max_samples, max_queries, prefer_f16)
    }

    /// Allocate resident GPU runner with explicit capacities and opt-in native `enable f16;`
    /// inference (`prefer_native_f16`, guarded by `device.features().contains(wgpu::Features::SHADER_F16)`).
    #[must_use]
    pub fn with_capacities_and_f16_mode(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cache: &SunNrcCache,
        max_samples: usize,
        max_queries: usize,
        prefer_native_f16: bool,
    ) -> Self {
        let native_f16 = prefer_native_f16 && device.features().contains(wgpu::Features::SHADER_F16);
        let max_samples = max_samples.max(64);
        let max_queries = max_queries.max(64);
        let cap_per_level = cache.cap_per_level;

        let zero_u = SunNrcUniforms::default();
        let u_train_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Sun-NRC train uniforms"),
            contents: bytemuck::bytes_of(&zero_u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let u_infer_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Sun-NRC infer uniforms"),
            contents: bytemuck::bytes_of(&zero_u),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let hash_bufs = [
            create_storage_init_buffer(
                device,
                "Sun-NRC hash ping 0",
                &cache.hash_read,
                wgpu::BufferUsages::COPY_SRC,
            ),
            create_storage_init_buffer(
                device,
                "Sun-NRC hash ping 1",
                &cache.hash_write,
                wgpu::BufferUsages::COPY_SRC,
            ),
        ];

        let samples_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sun-NRC samples"),
            size: (max_samples * std::mem::size_of::<SunNrcSample>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let queries_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sun-NRC queries"),
            size: (max_queries * std::mem::size_of::<SunNrcQuery>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let weights_f32_buf = create_storage_init_buffer(
            device,
            "Sun-NRC weights f32",
            &cache.weights,
            wgpu::BufferUsages::COPY_SRC,
        );
        let adam_mv_init: Vec<[f32; 2]> = cache
            .m
            .iter()
            .zip(cache.v.iter())
            .map(|(&m, &v)| [m, v])
            .collect();
        let adam_mv_buf = create_storage_init_buffer(
            device,
            "Sun-NRC adam mv",
            &adam_mv_init,
            wgpu::BufferUsages::empty(),
        );
        let grads_init = vec![0_i32; SUN_NRC_TOTAL_PARAMS];
        let grads_q12_buf = create_storage_init_buffer(
            device,
            "Sun-NRC grads q12",
            &grads_init,
            wgpu::BufferUsages::empty(),
        );
        let fp16_init = cache.export_fp16_words();
        let weights_fp16_buf = create_storage_init_buffer(
            device,
            "Sun-NRC weights fp16",
            &fp16_init,
            wgpu::BufferUsages::COPY_SRC,
        );
        let stats_buf = create_storage_init_buffer(
            device,
            "Sun-NRC stats",
            &[0_i32; 4],
            wgpu::BufferUsages::COPY_SRC,
        );

        let train_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Sun-NRC train bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(7, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let hash_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Sun-NRC hash bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let infer_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Sun-NRC infer bgl"),
            entries: &[
                bgl_entry(0, wgpu::BufferBindingType::Uniform),
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });

        let train_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Sun-NRC train shader"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SUN_NRC_TRAIN.into()),
        });
        let hash_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Sun-NRC hash update shader"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SUN_NRC_HASH_UPDATE.into()),
        });
        let infer_src = if native_f16 {
            WGSL_SUN_NRC_INFER_F16
        } else {
            WGSL_SUN_NRC_INFER
        };
        let infer_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(if native_f16 {
                "Sun-NRC infer f16 shader"
            } else {
                "Sun-NRC infer shader"
            }),
            source: wgpu::ShaderSource::Wgsl(infer_src.into()),
        });

        let train_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Sun-NRC train pl"),
            bind_group_layouts: &[Some(&train_bgl)],
            immediate_size: 0,
        });
        let hash_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Sun-NRC hash pl"),
            bind_group_layouts: &[Some(&hash_bgl)],
            immediate_size: 0,
        });
        let infer_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Sun-NRC infer pl"),
            bind_group_layouts: &[Some(&infer_bgl)],
            immediate_size: 0,
        });

        let grad_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Sun-NRC cs_grad_accum"),
            layout: Some(&train_pl),
            module: &train_mod,
            entry_point: Some("cs_grad_accum"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let adam_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Sun-NRC cs_adam_and_pack"),
            layout: Some(&train_pl),
            module: &train_mod,
            entry_point: Some("cs_adam_and_pack"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let hash_copy_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Sun-NRC cs_hash_copy"),
            layout: Some(&hash_pl),
            module: &hash_mod,
            entry_point: Some("cs_hash_copy"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let hash_deposit_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Sun-NRC cs_hash_deposit"),
                layout: Some(&hash_pl),
                module: &hash_mod,
                entry_point: Some("cs_hash_deposit"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let infer_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Sun-NRC infer"),
            layout: Some(&infer_pl),
            module: &infer_mod,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let make_train_bg = |read_idx: usize, label: &str| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &train_bgl,
                entries: &[
                    buf_entry(0, &u_train_buf),
                    buf_entry(1, &hash_bufs[read_idx]),
                    buf_entry(2, &samples_buf),
                    buf_entry(3, &weights_f32_buf),
                    buf_entry(4, &adam_mv_buf),
                    buf_entry(5, &grads_q12_buf),
                    buf_entry(6, &weights_fp16_buf),
                    buf_entry(7, &stats_buf),
                ],
            })
        };
        let make_hash_bg = |read_idx: usize, label: &str| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &hash_bgl,
                entries: &[
                    buf_entry(0, &u_train_buf),
                    buf_entry(1, &hash_bufs[read_idx]),
                    buf_entry(2, &hash_bufs[1 - read_idx]),
                    buf_entry(3, &samples_buf),
                    buf_entry(4, &stats_buf),
                ],
            })
        };

        let bg_train = [
            make_train_bg(0, "Sun-NRC train bg 0"),
            make_train_bg(1, "Sun-NRC train bg 1"),
        ];
        let bg_hash = [
            make_hash_bg(0, "Sun-NRC hash bg 0"),
            make_hash_bg(1, "Sun-NRC hash bg 1"),
        ];
        let _ = queue;

        let vram_bytes = u_train_buf.size()
            + u_infer_buf.size()
            + hash_bufs[0].size()
            + hash_bufs[1].size()
            + samples_buf.size()
            + queries_buf.size()
            + weights_f32_buf.size()
            + adam_mv_buf.size()
            + grads_q12_buf.size()
            + weights_fp16_buf.size()
            + stats_buf.size();

        Self {
            device: device.clone(),
            cap_per_level,
            max_samples,
            max_queries,
            adam_step: cache.adam_step,
            frame_idx: 0,
            prev_sun_dir: cache.prev_sun_dir,
            sun_jumps_detected: cache.sun_jumps_detected,
            hash_read_idx: 0,
            native_f16,
            vram_bytes,
            u_train_buf,
            u_infer_buf,
            hash_bufs,
            samples_buf,
            queries_buf,
            weights_f32_buf,
            weights_fp16_buf,
            stats_buf,
            grad_pipeline,
            adam_pipeline,
            hash_copy_pipeline,
            hash_deposit_pipeline,
            infer_pipeline,
            infer_bgl,
            bg_train,
            bg_hash,
            cached_infer_bgs: None,
        }
    }

    /// Resident GPU storage buffer holding [`SunNrcSample`] inputs (allows GPU-to-GPU prep).
    #[inline]
    #[must_use]
    pub fn samples_buffer(&self) -> &wgpu::Buffer {
        &self.samples_buf
    }

    /// Resident GPU storage buffer holding [`SunNrcQuery`] inputs (allows GPU-to-GPU prep).
    #[inline]
    #[must_use]
    pub fn queries_buffer(&self) -> &wgpu::Buffer {
        &self.queries_buf
    }

    /// Total GPU VRAM allocated by this runner in bytes.
    #[inline]
    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// Returns `true` when this runner compiled and dispatches the native `enable f16;` inference kernel.
    #[inline]
    #[must_use]
    pub const fn uses_native_f16(&self) -> bool {
        self.native_f16
    }

    /// Encode one zero-readback on-GPU training step from a CPU sample slice:
    /// `cs_grad_accum` -> `cs_adam_and_pack` -> `cs_hash_copy` -> `cs_hash_deposit`, then swap ping-pong.
    pub fn encode_train_step(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        samples: &[SunNrcSample],
        sun_dir: Vec3,
        lr: f32,
        ema: f32,
    ) {
        if samples.is_empty() {
            return;
        }
        assert!(
            samples.len() <= self.max_samples,
            "SunNrcGpuRunner sample count {} exceeds capacity {}",
            samples.len(),
            self.max_samples
        );
        queue.write_buffer(&self.samples_buf, 0, bytemuck::cast_slice(samples));
        let _ = self.encode_train_step_gpu(encoder, queue, samples.len() as u32, sun_dir, lr, ema);
    }

    /// Prepare uniforms and ping-pong state for one GPU training step before opening a shared
    /// `ComputePass`. Returns `(train_read_idx, sun_jumped)` to pass into
    /// [`Self::encode_train_step_into_pass`].
    pub fn prepare_train_step_gpu(
        &mut self,
        queue: &wgpu::Queue,
        sample_count: u32,
        sun_dir: Vec3,
        lr: f32,
        ema: f32,
    ) -> (usize, bool) {
        if sample_count == 0 {
            return (self.hash_read_idx, false);
        }
        assert!(
            (sample_count as usize) <= self.max_samples,
            "SunNrcGpuRunner sample count {} exceeds capacity {}",
            sample_count,
            self.max_samples
        );
        let s_now = sun_dir.normalize_or(Vec3::Y);
        let sun_dot = self.prev_sun_dir.dot(s_now);
        let sun_jumped = self.adam_step > 0 && sun_dot < SUN_NRC_SUN_JUMP_COS;
        if sun_jumped {
            self.sun_jumps_detected = self.sun_jumps_detected.saturating_add(1);
        }
        let hash_decay = if sun_jumped { 0.15 } else { 1.0 };
        let effective_ema = if sun_jumped {
            ema.max(0.65)
        } else {
            ema.clamp(0.05, 0.85)
        };
        self.prev_sun_dir = s_now;
        self.adam_step = self.adam_step.saturating_add(1);
        self.frame_idx = self.frame_idx.wrapping_add(1);

        let u = SunNrcUniforms {
            counts: [
                sample_count,
                self.cap_per_level as u32,
                self.adam_step,
                self.frame_idx,
            ],
            sun_dir_decay: [s_now.x, s_now.y, s_now.z, 1.0],
            adam_params: [lr, 0.9, 0.99, 1e-6],
            misc: [1e-4, effective_ema, 32.0, hash_decay],
        };
        queue.write_buffer(&self.u_train_buf, 0, bytemuck::bytes_of(&u));

        let read_idx = self.hash_read_idx;
        self.hash_read_idx ^= 1;
        (read_idx, sun_jumped)
    }

    /// Encode all 4 `Sun-NRC v2` training dispatches (`cs_grad_accum`, `cs_adam_and_pack`,
    /// `cs_hash_copy`, `cs_hash_deposit`) into an already-open `ComputePass` after calling
    /// [`Self::prepare_train_step_gpu`].
    pub fn encode_train_step_into_pass(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        read_idx: usize,
        sample_count: u32,
    ) {
        if sample_count == 0 {
            return;
        }
        let grad_wg = sample_count.div_ceil(64);
        let adam_wg = (SUN_NRC_PACKED_FP16_WORDS as u32).div_ceil(64);
        let hash_wg = ((self.cap_per_level * SUN_NRC_HASH_LEVELS) as u32).div_ceil(64);

        pass.set_pipeline(&self.grad_pipeline);
        pass.set_bind_group(0, &self.bg_train[read_idx], &[]);
        pass.dispatch_workgroups(grad_wg, 1, 1);

        pass.set_pipeline(&self.adam_pipeline);
        pass.set_bind_group(0, &self.bg_train[read_idx], &[]);
        pass.dispatch_workgroups(adam_wg, 1, 1);

        pass.set_pipeline(&self.hash_copy_pipeline);
        pass.set_bind_group(0, &self.bg_hash[read_idx], &[]);
        pass.dispatch_workgroups(hash_wg, 1, 1);

        pass.set_pipeline(&self.hash_deposit_pipeline);
        pass.set_bind_group(0, &self.bg_hash[read_idx], &[]);
        pass.dispatch_workgroups(SUN_NRC_HASH_LEVELS as u32, 1, 1);
    }

    /// Encode one zero-readback, zero-upload on-GPU training step reading `sample_count` samples
    /// already written into [`Self::samples_buffer`] by a prior compute pass.
    ///
    /// Returns `true` when `sun_dir` jumped beyond [`SUN_NRC_SUN_JUMP_COS`] and triggered stale
    /// hash decay.
    pub fn encode_train_step_gpu(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        sample_count: u32,
        sun_dir: Vec3,
        lr: f32,
        ema: f32,
    ) -> bool {
        if sample_count == 0 {
            return false;
        }
        let (read_idx, sun_jumped) =
            self.prepare_train_step_gpu(queue, sample_count, sun_dir, lr, ema);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Sun-NRC train fused pass"),
            timestamp_writes: None,
        });
        self.encode_train_step_into_pass(&mut pass, read_idx, sample_count);
        sun_jumped
    }

    /// Encode SRAM-resident FP16 `WGSL_SUN_NRC_INFER` reading the latest `hash_read` and
    /// `weights_fp16` buffers directly in VRAM from a CPU query slice. Bind groups are cached
    /// per `out_buf`.
    pub fn encode_infer(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        queries: &[SunNrcQuery],
        sun_dir: Vec3,
        out_buf: &wgpu::Buffer,
    ) {
        if queries.is_empty() {
            return;
        }
        assert!(
            queries.len() <= self.max_queries,
            "SunNrcGpuRunner query count {} exceeds capacity {}",
            queries.len(),
            self.max_queries
        );
        queue.write_buffer(&self.queries_buf, 0, bytemuck::cast_slice(queries));
        self.encode_infer_gpu(encoder, queue, queries.len() as u32, sun_dir, out_buf);
    }

    /// Prepare uniforms and cached inference bind groups for `WGSL_SUN_NRC_INFER` before opening
    /// a shared `ComputePass`. Returns `infer_read_idx` for [`Self::encode_infer_into_pass`].
    pub fn prepare_infer_gpu(
        &mut self,
        queue: &wgpu::Queue,
        query_count: u32,
        sun_dir: Vec3,
        out_buf: &wgpu::Buffer,
    ) -> usize {
        if query_count == 0 {
            return self.hash_read_idx;
        }
        assert!(
            (query_count as usize) <= self.max_queries,
            "SunNrcGpuRunner query count {} exceeds capacity {}",
            query_count,
            self.max_queries
        );
        let s_now = sun_dir.normalize_or(Vec3::Y);
        let hash_conf = ((self.prev_sun_dir.dot(s_now) - 0.85) / 0.15).clamp(0.0, 1.0);
        let u = SunNrcUniforms {
            counts: [
                query_count,
                self.cap_per_level as u32,
                self.adam_step,
                self.frame_idx,
            ],
            sun_dir_decay: [s_now.x, s_now.y, s_now.z, hash_conf],
            adam_params: [0.0; 4],
            misc: [0.0; 4],
        };
        queue.write_buffer(&self.u_infer_buf, 0, bytemuck::bytes_of(&u));

        let needs_rebuild = match &self.cached_infer_bgs {
            Some((cached_buf, _)) => cached_buf != out_buf,
            None => true,
        };
        if needs_rebuild {
            let make_bg = |read_idx: usize, label: &str| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &self.infer_bgl,
                    entries: &[
                        buf_entry(0, &self.u_infer_buf),
                        buf_entry(1, &self.hash_bufs[read_idx]),
                        buf_entry(2, &self.weights_fp16_buf),
                        buf_entry(3, &self.queries_buf),
                        buf_entry(4, out_buf),
                    ],
                })
            };
            self.cached_infer_bgs = Some((
                out_buf.clone(),
                [
                    make_bg(0, "Sun-NRC infer bg 0"),
                    make_bg(1, "Sun-NRC infer bg 1"),
                ],
            ));
        }
        self.hash_read_idx
    }

    /// Encode SRAM-resident FP16 `WGSL_SUN_NRC_INFER` into an already-open `ComputePass` after
    /// calling [`Self::prepare_infer_gpu`].
    pub fn encode_infer_into_pass(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        read_idx: usize,
        query_count: u32,
    ) {
        if query_count == 0 {
            return;
        }
        let (_, bgs) = self
            .cached_infer_bgs
            .as_ref()
            .expect("infer bind groups initialized");
        let wg = query_count.div_ceil(64);
        pass.set_pipeline(&self.infer_pipeline);
        pass.set_bind_group(0, &bgs[read_idx], &[]);
        pass.dispatch_workgroups(wg, 1, 1);
    }

    /// Encode SRAM-resident FP16 `WGSL_SUN_NRC_INFER` reading `query_count` queries already
    /// written into [`Self::queries_buffer`] by a prior compute pass. Bind groups are cached
    /// per `out_buf`.
    pub fn encode_infer_gpu(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        query_count: u32,
        sun_dir: Vec3,
        out_buf: &wgpu::Buffer,
    ) {
        if query_count == 0 {
            return;
        }
        let read_idx = self.prepare_infer_gpu(queue, query_count, sun_dir, out_buf);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Sun-NRC infer"),
            timestamp_writes: None,
        });
        self.encode_infer_into_pass(&mut pass, read_idx, query_count);
    }

    /// Test-only helper that reads back GPU FP32 master weights, packed `f16x2` weights,
    /// active `hash_read` snapshot, and last training loss into a [`SunNrcCache`].
    /// Never call from steady-state rendering frames.
    pub fn sync_to_cpu_for_test(&self, queue: &wgpu::Queue) -> SunNrcGpuTestSnapshot {
        let total_cells = self.cap_per_level * SUN_NRC_HASH_LEVELS;
        let w_bytes = (SUN_NRC_TOTAL_PARAMS * std::mem::size_of::<f32>()) as u64;
        let fp16_bytes = (SUN_NRC_PACKED_FP16_WORDS * std::mem::size_of::<u32>()) as u64;
        let hash_bytes = (total_cells * std::mem::size_of::<[f32; 4]>()) as u64;
        let stats_bytes = (4 * std::mem::size_of::<i32>()) as u64;

        let rb_w = create_readback_buffer(&self.device, "Sun-NRC rb weights", w_bytes);
        let rb_fp16 = create_readback_buffer(&self.device, "Sun-NRC rb fp16", fp16_bytes);
        let rb_hash = create_readback_buffer(&self.device, "Sun-NRC rb hash", hash_bytes);
        let rb_stats = create_readback_buffer(&self.device, "Sun-NRC rb stats", stats_bytes);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Sun-NRC test readback"),
            });
        encoder.copy_buffer_to_buffer(&self.weights_f32_buf, 0, &rb_w, 0, w_bytes);
        encoder.copy_buffer_to_buffer(&self.weights_fp16_buf, 0, &rb_fp16, 0, fp16_bytes);
        encoder.copy_buffer_to_buffer(
            &self.hash_bufs[self.hash_read_idx],
            0,
            &rb_hash,
            0,
            hash_bytes,
        );
        encoder.copy_buffer_to_buffer(&self.stats_buf, 0, &rb_stats, 0, stats_bytes);
        queue.submit(std::iter::once(encoder.finish()));

        map_and_wait_read_buffers(&self.device, &[&rb_w, &rb_fp16, &rb_hash, &rb_stats])
            .expect("Sun-NRC test readback map");

        let mut w_vec = Vec::<f32>::with_capacity(SUN_NRC_TOTAL_PARAMS);
        let mut fp16_vec = Vec::<u32>::with_capacity(SUN_NRC_PACKED_FP16_WORDS);
        let mut hash_vec = Vec::<[f32; 4]>::with_capacity(total_cells);
        let mut stats_vec = Vec::<i32>::with_capacity(4);
        copy_mapped_pod_into(&rb_w, SUN_NRC_TOTAL_PARAMS, &mut w_vec).expect("copy weights");
        copy_mapped_pod_into(&rb_fp16, SUN_NRC_PACKED_FP16_WORDS, &mut fp16_vec)
            .expect("copy fp16");
        copy_mapped_pod_into(&rb_hash, total_cells, &mut hash_vec).expect("copy hash");
        copy_mapped_pod_into(&rb_stats, 4, &mut stats_vec).expect("copy stats");

        let mut cache = SunNrcCache::new(self.cap_per_level, 0);
        cache.weights.copy_from_slice(&w_vec);
        cache.hash_read = hash_vec.clone();
        cache.hash_write = hash_vec;
        cache.adam_step = self.adam_step;
        cache.prev_sun_dir = self.prev_sun_dir;
        cache.sun_jumps_detected = self.sun_jumps_detected;

        let last_active = stats_vec[2].max(0) as u32;
        let last_loss = if last_active > 0 {
            (stats_vec[3] as f32 / 4096.0) / (last_active as f32 * 3.0)
        } else {
            0.0
        };

        SunNrcGpuTestSnapshot {
            cache,
            weights_fp16: fp16_vec,
            last_loss,
            last_active,
        }
    }
}

#[inline]
fn bgl_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[inline]
fn buf_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    /// Synthetic physically-grounded colored Cornell room whose indirect bounce depends on:
    /// - shifting time-of-day `sun_dir` (sweeping through a west window onto red/blue walls)
    /// - static `sun_time_bake` `sun_vis` & `sky_vis`
    /// - room position (warm red bounce near x=-2, cool blue bounce near x=+2, floor warmth)
    fn room_bounce_oracle(
        pos: Vec3,
        normal: Vec3,
        view_dir: Vec3,
        sun_dir: Vec3,
        roughness: f32,
        static_sun_vis: f32,
        sky_vis: f32,
    ) -> Vec3 {
        let s = sun_dir.normalize();
        let n = normal.normalize();
        let v = view_dir.normalize();
        // Sunlight entering through west (-X) window lights the blue (+X) wall at dusk and floor at noon.
        let west_entry = (-s.x).clamp(0.0, 1.0);
        let overhead = s.y.clamp(0.0, 1.0);
        let sun_warmth = Vec3::new(1.25, 0.88, 0.56).lerp(Vec3::new(1.0, 0.96, 0.90), overhead);
        let red_wall_prox = ((0.5 - (pos.x + 2.0) * 0.25).clamp(0.0, 1.0)).powi(2);
        let blue_wall_prox = ((0.5 + (pos.x - 2.0) * 0.25).clamp(0.0, 1.0)).powi(2);
        let window_shaft = (-((pos.z + s.z * 2.0).powi(2)) * 0.45).exp();
        let bounce_dir = (0.35 + 0.65 * n.y.max(0.0)) * (0.25 + 0.75 * window_shaft);
        let spec_glint = (n.dot((s + v).normalize_or(Vec3::Y)).max(0.0))
            .powf(4.0 / roughness.max(0.15))
            * 0.18
            * static_sun_vis;

        let red_bleed = Vec3::new(0.85, 0.16, 0.10) * red_wall_prox * (0.25 + 0.75 * overhead);
        let blue_bleed = Vec3::new(0.12, 0.28, 0.92) * blue_wall_prox * (0.30 + 0.70 * west_entry);
        let sky_fill = Vec3::new(0.18, 0.28, 0.44) * sky_vis * (0.5 + 0.5 * n.y.max(0.0));
        let floor_warm = sun_warmth * (0.14 + 0.55 * static_sun_vis) * bounce_dir;
        (red_bleed + blue_bleed + floor_warm + sky_fill + Vec3::splat(spec_glint)).max(Vec3::ZERO)
    }

    /// Naive `Neushade`-scale unconditioned `~11k`-param MLP (`16 -> 96 -> 96 -> 3` = `11,235` params,
    /// linear SGD, NO `sun_dir` conditioning, NO `sun_time_bake` factoring — purely learns from pos/n/rough).
    struct NaiveUnconditioned11k {
        w1: Vec<f32>,
        b1: Vec<f32>,
        w2: Vec<f32>,
        b2: Vec<f32>,
        w3: Vec<f32>,
        b3: Vec<f32>,
    }

    impl NaiveUnconditioned11k {
        fn new(seed: u64) -> Self {
            let mut rng = seed ^ 0x1337_C0DE;
            let mut r = || -> f32 {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((rng >> 40) as u32 as f32 / 16_777_216.0) * 2.0 - 1.0
            };
            Self {
                w1: (0..16 * 96).map(|_| r() * 0.14).collect(),
                b1: vec![0.0; 96],
                w2: (0..96 * 96).map(|_| r() * 0.08).collect(),
                b2: vec![0.0; 96],
                w3: (0..96 * 3).map(|_| r() * 0.06).collect(),
                b3: vec![0.25; 3],
            }
        }
        fn param_count(&self) -> usize {
            self.w1.len()
                + self.b1.len()
                + self.w2.len()
                + self.b2.len()
                + self.w3.len()
                + self.b3.len()
        }
        fn encode(pos: Vec3, n: Vec3, rough: f32) -> [f32; 16] {
            [
                pos.x * 0.5,
                pos.y * 0.5,
                pos.z * 0.5,
                (pos.x * 1.5).sin(),
                (pos.y * 1.5).sin(),
                (pos.z * 1.5).sin(),
                (pos.x * 3.0).cos(),
                (pos.y * 3.0).cos(),
                (pos.z * 3.0).cos(),
                (pos.x * 0.7).cos(),
                (pos.z * 0.7).sin(),
                1.0,
                n.x,
                n.y,
                n.z,
                rough,
            ]
        }
        fn infer(&self, pos: Vec3, n: Vec3, rough: f32) -> Vec3 {
            let x = Self::encode(pos, n, rough);
            let mut h1 = [0.0_f32; 96];
            for j in 0..96 {
                let mut a = self.b1[j];
                for i in 0..16 {
                    a += x[i] * self.w1[j * 16 + i];
                }
                h1[j] = if a >= 0.0 { a } else { a * 0.05 };
            }
            let mut h2 = [0.0_f32; 96];
            for j in 0..96 {
                let mut a = self.b2[j];
                for i in 0..96 {
                    a += h1[i] * self.w2[j * 96 + i];
                }
                h2[j] = if a >= 0.0 { a } else { a * 0.05 };
            }
            let mut y = [0.0_f32; 3];
            for k in 0..3 {
                let mut a = self.b3[k];
                for i in 0..96 {
                    a += h2[i] * self.w3[k * 96 + i];
                }
                y[k] = a.max(0.0);
            }
            Vec3::from_array(y)
        }
        fn train_step(&mut self, samples: &[(Vec3, Vec3, f32, Vec3)], lr: f32) {
            let inv_n = 1.0 / samples.len().max(1) as f32;
            let mut g1 = vec![0.0_f32; self.w1.len()];
            let mut gb1 = vec![0.0_f32; 96];
            let mut g2 = vec![0.0_f32; self.w2.len()];
            let mut gb2 = vec![0.0_f32; 96];
            let mut g3 = vec![0.0_f32; self.w3.len()];
            let mut gb3 = vec![0.0_f32; 3];
            for &(pos, n, rough, tgt) in samples {
                let x = Self::encode(pos, n, rough);
                let mut z1 = [0.0_f32; 96];
                let mut h1 = [0.0_f32; 96];
                for j in 0..96 {
                    let mut a = self.b1[j];
                    for i in 0..16 {
                        a += x[i] * self.w1[j * 16 + i];
                    }
                    z1[j] = a;
                    h1[j] = if a >= 0.0 { a } else { a * 0.05 };
                }
                let mut z2 = [0.0_f32; 96];
                let mut h2 = [0.0_f32; 96];
                for j in 0..96 {
                    let mut a = self.b2[j];
                    for i in 0..96 {
                        a += h1[i] * self.w2[j * 96 + i];
                    }
                    z2[j] = a;
                    h2[j] = if a >= 0.0 { a } else { a * 0.05 };
                }
                let mut dout = [0.0_f32; 3];
                for k in 0..3 {
                    let mut a = self.b3[k];
                    for i in 0..96 {
                        a += h2[i] * self.w3[k * 96 + i];
                    }
                    let y = a.max(0.0);
                    let t = [tgt.x, tgt.y, tgt.z][k];
                    dout[k] = (y - t).clamp(-2.5, 2.5);
                }
                let mut dh2 = [0.0_f32; 96];
                for k in 0..3 {
                    gb3[k] += dout[k];
                    for i in 0..96 {
                        g3[k * 96 + i] += dout[k] * h2[i];
                        dh2[i] += dout[k] * self.w3[k * 96 + i];
                    }
                }
                let mut dh1 = [0.0_f32; 96];
                for j in 0..96 {
                    let dz = dh2[j] * if z2[j] >= 0.0 { 1.0 } else { 0.05 };
                    gb2[j] += dz;
                    for i in 0..96 {
                        g2[j * 96 + i] += dz * h1[i];
                        dh1[i] += dz * self.w2[j * 96 + i];
                    }
                }
                for j in 0..96 {
                    let dz = dh1[j] * if z1[j] >= 0.0 { 1.0 } else { 0.05 };
                    gb1[j] += dz;
                    for i in 0..16 {
                        g1[j * 16 + i] += dz * x[i];
                    }
                }
            }
            for i in 0..self.w1.len() {
                self.w1[i] -= lr * inv_n * g1[i];
            }
            for i in 0..96 {
                self.b1[i] -= lr * inv_n * gb1[i];
            }
            for i in 0..self.w2.len() {
                self.w2[i] -= lr * inv_n * g2[i];
            }
            for i in 0..96 {
                self.b2[i] -= lr * inv_n * gb2[i];
            }
            for i in 0..self.w3.len() {
                self.w3[i] -= lr * inv_n * g3[i];
            }
            for i in 0..3 {
                self.b3[i] -= lr * inv_n * gb3[i];
            }
        }
    }

    fn make_room_probes(sun_dir: Vec3) -> (Vec<SunNrcSample>, Vec<(Vec3, Vec3, f32, Vec3)>) {
        let s_unit = sun_dir.normalize();
        let mut nrc_s = Vec::with_capacity(64);
        let mut naive_s = Vec::with_capacity(64);
        let mut rng = 0x5EED_CAFE_u64;
        let mut r01 = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 40) as u32 as f32) / 16_777_216.0
        };
        for _ in 0..64 {
            let pos = Vec3::new(r01() * 4.0 - 2.0, r01() * 2.4, r01() * 4.0 - 2.0);
            let normal =
                Vec3::new((r01() - 0.5) * 0.6, 0.8 + r01() * 0.2, (r01() - 0.5) * 0.6).normalize();
            let view_dir = Vec3::new(-pos.x, 1.4 - pos.y, 3.0 - pos.z).normalize_or(Vec3::Z);
            let rough = 0.2 + r01() * 0.7;
            // Static sun_time_bake visibility proxy (window shaft hits floor when x < sun slant)
            let sun_vis = if pos.x < 0.8 + s_unit.x * 1.4 {
                0.9
            } else {
                0.1
            };
            let sky_vis = (0.35 + 0.65 * (1.0 - (pos.x.abs() / 2.2))).clamp(0.1, 1.0);
            let tgt = room_bounce_oracle(pos, normal, view_dir, s_unit, rough, sun_vis, sky_vis);
            nrc_s.push(SunNrcSample {
                pos_weight: [pos.x, pos.y, pos.z, 1.0],
                normal_roughness: [normal.x, normal.y, normal.z, rough],
                view_sun_vis: [view_dir.x, view_dir.y, view_dir.z, sun_vis],
                target_sky_vis: [tgt.x, tgt.y, tgt.z, sky_vis],
                sun_dir: [s_unit.x, s_unit.y, s_unit.z, 0.0],
            });
            naive_s.push((pos, normal, rough, tgt));
        }
        (nrc_s, naive_s)
    }

    #[test]
    fn sun_nrc_beats_naive_11k_mlp_on_live_time_of_day_and_recall() {
        let mut sun_nrc = SunNrcCache::new(512, 42);
        let mut naive = NaiveUnconditioned11k::new(42);
        assert_eq!(SUN_NRC_TOTAL_PARAMS, 6339);
        assert!(SUN_NRC_PACKED_FP16_WORDS * 4 <= 16_384);
        assert!(naive.param_count() == 11_235);

        let dawn = Vec3::new(0.92, 0.24, -0.30).normalize(); // East morning window
        let noon = Vec3::new(0.05, 0.98, 0.19).normalize(); // Overhead noon skylight
        let dusk = Vec3::new(-0.90, 0.18, 0.40).normalize(); // West evening window

        // Phase 1: Train live across Dawn -> Noon -> Dusk (20 frames each).
        for sun in [dawn, noon, dusk] {
            let (ns, vs) = make_room_probes(sun);
            for _ in 0..20 {
                sun_nrc.train_step(&ns, sun, 0.035, 0.35);
                naive.train_step(&vs, 0.06);
            }
        }

        // Phase 2: ZERO-SHOT RECALL back at Dawn & Noon (without retraining — proves memory!).
        let eval_rmse = |nrc: &SunNrcCache, nv: &NaiveUnconditioned11k, sun: Vec3| -> (f64, f64) {
            let (ns, _) = make_room_probes(sun);
            let mut e_nrc = 0.0_f64;
            let mut e_nv = 0.0_f64;
            for s in &ns {
                let pos = Vec3::new(s.pos_weight[0], s.pos_weight[1], s.pos_weight[2]);
                let n = Vec3::new(
                    s.normal_roughness[0],
                    s.normal_roughness[1],
                    s.normal_roughness[2],
                );
                let v = Vec3::new(s.view_sun_vis[0], s.view_sun_vis[1], s.view_sun_vis[2]);
                let tgt = Vec3::new(
                    s.target_sky_vis[0],
                    s.target_sky_vis[1],
                    s.target_sky_vis[2],
                );
                let p_nrc = nrc.infer(
                    pos,
                    n,
                    v,
                    sun,
                    s.normal_roughness[3],
                    s.view_sun_vis[3],
                    s.target_sky_vis[3],
                );
                let p_nv = nv.infer(pos, n, s.normal_roughness[3]);
                e_nrc += (p_nrc - tgt).length_squared() as f64;
                e_nv += (p_nv - tgt).length_squared() as f64;
            }
            let d = (ns.len() * 3) as f64;
            ((e_nrc / d).sqrt(), (e_nv / d).sqrt())
        };

        let (nrc_dawn, nv_dawn) = eval_rmse(&sun_nrc, &naive, dawn);
        let (nrc_noon, nv_noon) = eval_rmse(&sun_nrc, &naive, noon);
        let (nrc_dusk, nv_dusk) = eval_rmse(&sun_nrc, &naive, dusk);

        // FP16 round-trip parity check (ensures SRAM-packed weights preserve accuracy).
        let packed = sun_nrc.export_fp16_words();
        assert_eq!(packed.len(), SUN_NRC_PACKED_FP16_WORDS);
        let mut sun_nrc_fp16 = sun_nrc.clone();
        sun_nrc_fp16.weights = unpack_sun_nrc_weights_fp16(&packed);
        let (fp16_dawn, _) = eval_rmse(&sun_nrc_fp16, &naive, dawn);

        // Measure single-query CPU inference latency (black_box).
        let t0 = Instant::now();
        let mut acc = 0.0_f32;
        for _ in 0..500 {
            let p = sun_nrc.infer(
                black_box(Vec3::new(0.2, 0.5, -0.3)),
                Vec3::Y,
                Vec3::Z,
                dawn,
                0.4,
                0.8,
                0.7,
            );
            acc += p.x;
        }
        black_box(acc);
        let nrc_us = t0.elapsed().as_secs_f64() * 1e6 / 500.0;

        println!(
            "[SUN-NRC vs NAIVE-11K] params: {} ({} B FP16) vs {} | jumps={} | RMSE dawn={:.4} vs {:.4} ({:.2}x), noon={:.4} vs {:.4} ({:.2}x), dusk={:.4} vs {:.4} ({:.2}x) | fp16_dawn={:.4} | cpu_infer={:.2} us",
            SUN_NRC_TOTAL_PARAMS,
            packed.len() * 4,
            naive.param_count(),
            sun_nrc.sun_jumps_detected,
            nrc_dawn,
            nv_dawn,
            nv_dawn / nrc_dawn.max(1e-6),
            nrc_noon,
            nv_noon,
            nv_noon / nrc_noon.max(1e-6),
            nrc_dusk,
            nv_dusk,
            nv_dusk / nrc_dusk.max(1e-6),
            fp16_dawn,
            nrc_us,
        );

        assert!(
            sun_nrc.sun_jumps_detected >= 2,
            "must detect dawn->noon->dusk jumps"
        );
        assert!(
            nrc_dawn < nv_dawn * 0.50,
            "Sun-NRC must crush unconditioned 11k MLP on East dawn recall"
        );
        assert!(
            nrc_noon < nv_noon * 0.65,
            "Sun-NRC must crush unconditioned 11k MLP on noon recall"
        );
        assert!(
            nrc_dusk < nv_dusk * 0.55,
            "Sun-NRC must crush unconditioned 11k MLP on West dusk"
        );
        assert!(
            (fp16_dawn - nrc_dawn).abs() < 0.005,
            "FP16 packing must stay accurate"
        );
    }

    #[test]
    fn wgsl_sun_nrc_infer_validates_in_naga() {
        let mut parsed = wgpu::naga::front::wgsl::parse_str(WGSL_SUN_NRC_INFER)
            .expect("WGSL_SUN_NRC_INFER must parse cleanly");
        let _ = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        )
        .validate(&mut parsed)
        .expect("WGSL_SUN_NRC_INFER must pass strict Naga validation");
    }

    #[test]
    fn wgsl_sun_nrc_train_validates_in_naga() {
        for (name, src) in [
            ("WGSL_SUN_NRC_TRAIN", WGSL_SUN_NRC_TRAIN),
            ("WGSL_SUN_NRC_HASH_UPDATE", WGSL_SUN_NRC_HASH_UPDATE),
        ] {
            let mut parsed = wgpu::naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{name} must parse cleanly: {e}"));
            let _ = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&mut parsed)
            .unwrap_or_else(|e| panic!("{name} must pass strict Naga validation: {e}"));
        }
    }

    #[test]
    fn sun_nrc_gpu_metal_train_infer_parity_and_timing() {
        use crate::gpu_scratch::create_storage_buffer;
        use crate::wgpu_backend::WgpuRenderDevice;

        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            eprintln!("Sun-NRC GPU test skipped: {}", gpu.adapter_summary());
            return;
        };

        let init_cache = SunNrcCache::new(512, 42);
        let mut runner = SunNrcGpuRunner::new(device, queue, &init_cache);
        let dawn = Vec3::new(0.92, 0.24, -0.30).normalize();
        let (samples, _) = make_room_probes(dawn);

        // (a) Verify GPU loss decreases monotonically over 10 online steps (lr=0.0025 avoids Adam overshoot).
        let mut losses = Vec::with_capacity(10);
        for _ in 0..10 {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Sun-NRC train step"),
            });
            runner.encode_train_step(&mut encoder, queue, &samples, dawn, 0.0025, 0.35);
            queue.submit(std::iter::once(encoder.finish()));
            let snap = runner.sync_to_cpu_for_test(queue);
            assert_eq!(snap.last_active as usize, samples.len());
            losses.push(snap.last_loss);
        }
        eprintln!("[SUN-NRC GPU losses lr=0.0025] {losses:?}");
        assert!(
            losses.last().copied().unwrap() < losses[0],
            "GPU loss must decrease over 10 online steps: {losses:?}"
        );
        for pair in losses.windows(2) {
            assert!(
                pair[1] <= pair[0] + 1e-4,
                "GPU loss must decrease monotonically over 10 steps: {losses:?}"
            );
        }

        // (b) Verify GPU WGSL_SUN_NRC_INFER matches CPU SunNrcCache::infer on packed f16x2 weights.
        let snap = runner.sync_to_cpu_for_test(queue);
        let mut cpu_fp16 = snap.cache.clone();
        cpu_fp16.weights = unpack_sun_nrc_weights_fp16(&snap.weights_fp16);

        let mut queries: Vec<SunNrcQuery> = samples
            .iter()
            .map(|s| SunNrcQuery {
                pos_depth: [s.pos_weight[0], s.pos_weight[1], s.pos_weight[2], 1.0],
                normal_roughness: s.normal_roughness,
                view_sun_vis: s.view_sun_vis,
                sky_vis_pad: [s.target_sky_vis[3], 0.0, 0.0, 0.0],
            })
            .collect();
        // Sentinel invalid query must output exact zero.
        queries.push(SunNrcQuery {
            pos_depth: [0.0, 0.0, 0.0, -1.0],
            ..SunNrcQuery::default()
        });

        let out_bytes = (queries.len() * std::mem::size_of::<[f32; 4]>()) as u64;
        let out_buf = create_storage_buffer(device, "Sun-NRC infer out", out_bytes, true);
        let rb_out = create_readback_buffer(device, "Sun-NRC infer rb", out_bytes);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Sun-NRC infer parity"),
        });
        runner.encode_infer(&mut encoder, queue, &queries, dawn, &out_buf);
        encoder.copy_buffer_to_buffer(&out_buf, 0, &rb_out, 0, out_bytes);
        queue.submit(std::iter::once(encoder.finish()));

        map_and_wait_read_buffers(device, &[&rb_out]).expect("map infer output");
        let mut gpu_out = Vec::<[f32; 4]>::with_capacity(queries.len());
        copy_mapped_pod_into(&rb_out, queries.len(), &mut gpu_out).expect("copy infer output");

        let mut max_abs = 0.0_f32;
        let mut non_finite = 0u32;
        for (i, s) in samples.iter().enumerate() {
            let g = gpu_out[i];
            for ch in g {
                if !ch.is_finite() {
                    non_finite += 1;
                }
            }
            let c = cpu_fp16.infer(
                Vec3::new(s.pos_weight[0], s.pos_weight[1], s.pos_weight[2]),
                Vec3::new(
                    s.normal_roughness[0],
                    s.normal_roughness[1],
                    s.normal_roughness[2],
                ),
                Vec3::new(s.view_sun_vis[0], s.view_sun_vis[1], s.view_sun_vis[2]),
                dawn,
                s.normal_roughness[3],
                s.view_sun_vis[3],
                s.target_sky_vis[3],
            );
            let err = (g[0] - c.x)
                .abs()
                .max((g[1] - c.y).abs())
                .max((g[2] - c.z).abs());
            max_abs = max_abs.max(err);
        }
        assert_eq!(gpu_out[samples.len()], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(non_finite, 0, "GPU infer produced non-finite values");
        assert!(
            max_abs < 0.01,
            "GPU infer vs CPU f16x2 parity exceeded 0.01: max_abs={max_abs}"
        );

        // (c) Warmup (5) + 20 steady-state zero-readback GPU dispatches (train_step + infer).
        let active_queries = &queries[..samples.len()];
        for _ in 0..5 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Sun-NRC warmup"),
            });
            runner.encode_train_step(&mut enc, queue, &samples, dawn, 0.02, 0.35);
            runner.encode_infer(&mut enc, queue, active_queries, dawn, &out_buf);
            queue.submit(std::iter::once(enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }

        let mut timings_ms = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = Instant::now();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Sun-NRC timed"),
            });
            runner.encode_train_step(&mut enc, queue, &samples, dawn, 0.02, 0.35);
            runner.encode_infer(&mut enc, queue, active_queries, dawn, &out_buf);
            queue.submit(std::iter::once(enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            timings_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        timings_ms.sort_by(f64::total_cmp);
        let min_ms = timings_ms[0];
        let p50_ms = timings_ms[10];
        let p99_ms = timings_ms[19];

        println!(
            "[SUN-NRC GPU] adapter={} | loss0={:.5} -> loss9={:.5} | infer_parity max_abs={:.6} non_finite={} | train+infer (64 samples, 64 queries, 20 steady) min={:.3}ms p50={:.3}ms p99={:.3}ms",
            gpu.adapter_summary(),
            losses[0],
            losses[9],
            max_abs,
            non_finite,
            min_ms,
            p50_ms,
            p99_ms,
        );
    }

    #[test]
    fn sun_nrc_native_f16_naga_and_fallback_validation() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        for (name, src, caps) in [
            ("infer_u32", WGSL_SUN_NRC_INFER, Capabilities::SHADER_FLOAT16_IN_FLOAT32),
            ("train_u32", WGSL_SUN_NRC_TRAIN, Capabilities::SHADER_FLOAT16_IN_FLOAT32),
            ("hash_u32", WGSL_SUN_NRC_HASH_UPDATE, Capabilities::empty()),
        ] {
            let module = wgpu::naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("naga parse {name} failed: {}", e.emit_to_string(src)));
            let mut v_base = Validator::new(ValidationFlags::all(), caps);
            v_base
                .validate(&module)
                .unwrap_or_else(|e| panic!("naga validate {name} failed: {e:?}"));
        }

        let f16_mod = wgpu::naga::front::wgsl::parse_str(WGSL_SUN_NRC_INFER_F16).unwrap_or_else(|e| {
            panic!(
                "naga parse infer_f16 failed: {}",
                e.emit_to_string(WGSL_SUN_NRC_INFER_F16)
            )
        });
        let mut v_f16 = Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16);
        v_f16
            .validate(&f16_mod)
            .expect("infer_f16 must validate under SHADER_FLOAT16");
        let mut v_no_f16 = Validator::new(
            ValidationFlags::all(),
            Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        );
        assert!(
            v_no_f16.validate(&f16_mod).is_err(),
            "infer_f16 must require SHADER_FLOAT16 capability"
        );

        // Verify safe fallback on a strict Limits::default() + Features::empty() device.
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        if let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        })) {
            if let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("sun_nrc_no_f16_strict_dev"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
            })) {
                let cache = SunNrcCache::new(512, 42);
                let r = SunNrcGpuRunner::with_capacities_and_f16_mode(
                    &device, &queue, &cache, 64, 64, true,
                );
                assert!(
                    !r.uses_native_f16(),
                    "must safely fall back to u32/f32 when device lacks SHADER_F16"
                );
            }
        }
    }

    #[test]
    fn sun_nrc_native_f16_metal_parity_high_radiance_and_bench() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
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
                "SKIP: adapter {:?} lacks hardware SHADER_F16 (features={:?})",
                info.device_type,
                adapter.features().contains(wgpu::Features::SHADER_F16)
            );
            return;
        }
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sun_nrc_native_f16_parity_bench"),
            required_features: wgpu::Features::SHADER_F16,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        })) else {
            eprintln!("SKIP: failed to request SHADER_F16 device");
            return;
        };

        // Train a real cache with non-trivial weights and high-radiance (>65,504) hash entries.
        let dawn = Vec3::new(-0.85, 0.42, 0.31).normalize();
        let mut cache = SunNrcCache::new(512, 77);
        let mut train_samples = Vec::with_capacity(64);
        for i in 0..64usize {
            let x = -2.0 + 4.0 * ((i % 8) as f32 / 7.0);
            let z = -2.0 + 4.0 * ((i / 8) as f32 / 7.0);
            let pos = Vec3::new(x, 0.0, z);
            let n = Vec3::Y;
            let v = Vec3::new(0.0, 0.6, 0.8).normalize();
            let rad = room_bounce_oracle(pos, n, v, dawn, 0.4, 0.8, 0.5);
            train_samples.push(SunNrcSample {
                pos_weight: [pos.x, pos.y, pos.z, 1.0],
                normal_roughness: [n.x, n.y, n.z, 0.4],
                view_sun_vis: [v.x, v.y, v.z, 0.8],
                target_sky_vis: [rad.x, rad.y, rad.z, 0.5],
                sun_dir: [dawn.x, dawn.y, dawn.z, 0.0],
            });
        }
        for _ in 0..6 {
            cache.train_step(&train_samples, dawn, 0.02, 0.35);
        }
        // Inject extreme high-radiance (> 65,504) values into hash_read to verify zero overflow.
        for slot in cache.hash_read.iter_mut().take(16) {
            *slot = [100_000.0, 80_000.0, 65_504.0, 1.0];
        }

        let n_queries = SUN_NRC_GPU_DEFAULT_MAX_QUERIES;
        let mut r_u32 = SunNrcGpuRunner::with_capacities_and_f16_mode(
            &device, &queue, &cache, 64, n_queries, false,
        );
        let mut r_f16 = SunNrcGpuRunner::with_capacities_and_f16_mode(
            &device, &queue, &cache, 64, n_queries, true,
        );
        assert!(!r_u32.uses_native_f16());
        assert!(r_f16.uses_native_f16());
        assert_eq!(r_u32.vram_bytes(), r_f16.vram_bytes());

        let mut queries = Vec::with_capacity(n_queries);
        for i in 0..n_queries {
            let fx = ((i % 64) as f32 / 63.0) * 4.0 - 2.0;
            let fz = ((i / 64) as f32 / 63.0) * 4.0 - 2.0;
            queries.push(SunNrcQuery {
                pos_depth: [fx, 0.0, fz, if i == n_queries - 1 { -1.0 } else { 4.0 }],
                normal_roughness: [0.0, 1.0, 0.0, 0.35],
                view_sun_vis: [0.0, 0.6, 0.8, 0.75],
                sky_vis_pad: [0.5, 0.0, 0.0, 0.0],
            });
        }
        // Also inject a NaN-depth query and high-coord query for non_finite == 0 guard.
        queries[n_queries - 2].pos_depth = [f32::NAN, 0.0, 0.0, f32::NAN];
        queries[0].pos_depth = [0.0, 0.0, 0.0, 2.0];

        let out_bytes = (n_queries * std::mem::size_of::<[f32; 4]>()) as u64;
        let out_u32_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sun_nrc_out_u32"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_f16_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sun_nrc_out_f16"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_u32 = create_readback_buffer(&device, "sun_nrc_rb_u32", out_bytes);
        let rb_f16 = create_readback_buffer(&device, "sun_nrc_rb_f16", out_bytes);

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        r_u32.encode_infer(&mut enc, &queue, &queries, dawn, &out_u32_buf);
        r_f16.encode_infer(&mut enc, &queue, &queries, dawn, &out_f16_buf);
        enc.copy_buffer_to_buffer(&out_u32_buf, 0, &rb_u32, 0, out_bytes);
        enc.copy_buffer_to_buffer(&out_f16_buf, 0, &rb_f16, 0, out_bytes);
        queue.submit(std::iter::once(enc.finish()));

        map_and_wait_read_buffers(&device, &[&rb_u32, &rb_f16]).expect("map parity readbacks");
        let mut out_u32 = Vec::<[f32; 4]>::with_capacity(n_queries);
        let mut out_f16 = Vec::<[f32; 4]>::with_capacity(n_queries);
        copy_mapped_pod_into(&rb_u32, n_queries, &mut out_u32).expect("copy u32");
        copy_mapped_pod_into(&rb_f16, n_queries, &mut out_f16).expect("copy f16");

        let mut max_abs_err = 0.0_f32;
        let mut sum_abs_err = 0.0_f64;
        let mut non_finite_f16 = 0usize;
        for i in 0..n_queries {
            for ch in 0..4 {
                if !out_f16[i][ch].is_finite() {
                    non_finite_f16 += 1;
                }
            }
            if i != n_queries - 2 {
                for ch in 0..3 {
                    let d = (out_u32[i][ch] - out_f16[i][ch]).abs();
                    max_abs_err = max_abs_err.max(d);
                    sum_abs_err += d as f64;
                }
            }
        }
        assert_eq!(out_f16[n_queries - 1], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(out_f16[n_queries - 2], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(non_finite_f16, 0, "native f16 Sun-NRC infer must have non_finite == 0");
        let mean_abs_err = (sum_abs_err / (((n_queries - 1) * 3) as f64)) as f32;
        assert!(
            max_abs_err < 1e-4,
            "native f16 I/O + f32 accum Sun-NRC parity max_abs_err={max_abs_err:.6} exceeded 1e-4"
        );

        // Benchmark 4096 queries x 25 iterations (steady-state zero-upload GPU dispatches).
        let bench_p50 = |runner: &mut SunNrcGpuRunner, out_buf: &wgpu::Buffer| -> f64 {
            for _ in 0..5 {
                let mut e = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                runner.encode_infer_gpu(&mut e, &queue, n_queries as u32, dawn, out_buf);
                queue.submit(std::iter::once(e.finish()));
                device.poll(wgpu::PollType::wait_indefinitely()).expect("warmup poll");
            }
            let mut ms = Vec::with_capacity(25);
            for _ in 0..25 {
                let t0 = Instant::now();
                let mut e = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                runner.encode_infer_gpu(&mut e, &queue, n_queries as u32, dawn, out_buf);
                queue.submit(std::iter::once(e.finish()));
                device.poll(wgpu::PollType::wait_indefinitely()).expect("bench poll");
                ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            ms.sort_by(f64::total_cmp);
            ms[12]
        };
        let p50_u32 = bench_p50(&mut r_u32, &out_u32_buf);
        let p50_f16 = bench_p50(&mut r_f16, &out_f16_buf);
        let speedup = p50_u32 / p50_f16.max(1e-6);
        println!(
            "[SUN-NRC-NATIVE-F16] adapter={:?} | 4096 queries p50: u32/f32={p50_u32:.3} ms -> native_f16_io_f32_accum={p50_f16:.3} ms ({speedup:.2}x) | \
             parity: max_abs={max_abs_err:.6} mean_abs={mean_abs_err:.6} non_finite=0 | vram_delta=0 B",
            info.name
        );
    }
}
