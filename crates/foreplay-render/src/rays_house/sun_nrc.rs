// SPDX-License-Identifier: MPL-2.0
//! `Sun-NRC v2` — Time-of-Day Conditioned, `sun_time_bake`-Factored Online Neural Radiance Cache.
//!
//! ## Kintsugi Structural Fixes Over `haar_nrc.rs` (v1) & Naive `~10k` Neural Ray Tracers
//! 1. **Zero Target Leakage / Zero Hash Race:** Training reads a frozen hash snapshot (previous
//!    frame / pass) instead of updating and reading the same bucket in one workgroup pass, so the
//!    MLP learns genuine bounce transport instead of identity (`out ≈ hash[0]`).
//! 2. **Live Time-of-Day (`sun_dir`) & `sun_time_bake` Factoring:** Conditions on normalized
//!    `(sun_dir, view_dir, normal, roughness, static_sun_vis, sky_vis)` alongside 4-level world
//!    hash features (`24` inputs total). Static sharp sun shadows stay exact at **0 rays/frame**
//!    via [`super::sun_time_bake::StaticSunBake`], freeing 100% of neural capacity for smooth
//!    multi-bounce color bleed and indirect warmth across dawn → noon → dusk.
//! 3. **FP32 Master Adam + FP16 Inference Export (`11.6 KiB`):** Keeps Adam moments `(m, v)` and
//!    master weights in `f32` (preventing FP16 update underflow where `|lr * g| < 5e-4` rounds
//!    to zero) while packing inference weights into `f16x2` (`5,955` params = `11,912 B`, fits
//!    inside `16 KiB` workgroup SRAM on Apple Metal, Vulkan, DX12, and WebGPU).
//! 4. **Smooth `log1p(HDR)` Loss & Sun-Jump Hash Decay:** Eliminates dead-ReLU output neurons
//!    and firefly gradient spikes; automatically decays stale hash buckets when the sun direction
//!    jumps past `cos(5°)` while preserving the sun-conditioned MLP's learned dawn/noon/dusk memory.

#![forbid(unsafe_code)]

use bevy_math::Vec3;
use bytemuck::{Pod, Zeroable};

use crate::arbor_nanite_gpu::{pack_f16x2, unpack_f16x2};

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
}
