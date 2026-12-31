// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Trains [`Instinct`] on the CPU: plain gradient steps (Adam), a few
//! minutes for a few hundred moves.

use bevy_math::Quat;
use foreplay_motion::comfort::Body;
use foreplay_motion::instinct::{IN, Instinct, JOINTS, OUT, TIPS, ask, axes, bring, mirror, twin};
use foreplay_motion::rig_instinct::{RigInstinct, RigSchema};
use foreplay_motion::skeleton::{Clip, Globals, Skeleton};
use rayon::prelude::*;

/// One question with its answer.
pub struct Pair {
    pub x: [f32; IN],
    pub y: [f32; OUT],
}

/// What matters more: a wrong chest moves everything it carries.
const fn weight(k: usize) -> f32 {
    match k {
        0..=2 => 2.0,
        3..=5 => 0.8,
        6 | 10 => 1.5,
        7 | 11 | 14 | 18 => 1.6,
        8 | 12 | 15 | 19 => 1.0,
        _ => 0.4,
    }
}

/// Precomputed per-output pose weights `weight(i / 6) / OUT`.
const POSE_WEIGHTS: [f32; OUT] = {
    let mut out = [0.0f32; OUT];
    let mut i = 0;
    while i < OUT {
        out[i] = weight(i / 6) / OUT as f32;
        i += 1;
    }
    out
};

/// Poses of one move and of its mirror image, at most `most` of them.
pub fn pairs(sk: &Skeleton, clip: &Clip, most: usize) -> Vec<Pair> {
    if clip.is_empty() || most == 0 {
        return Vec::new();
    }
    let ids = JOINTS.map(|n| sk.find(&[n]).unwrap());
    let tips = TIPS.map(|n| sk.find(&[n]).unwrap());
    let step = clip.len().div_ceil(most).max(1);
    let mut g = Globals::default();
    let mut out = vec![];
    for i in (0..clip.len()).step_by(step) {
        sk.fk(clip.root[i], &clip.rot[i], &mut g);
        let x = ask((g.pos[0], g.rot[0]), tips.map(|t| g.pos[t]));
        let mut y = [0.0; OUT];
        for (k, j) in ids.iter().enumerate() {
            y[k * 6..k * 6 + 6].copy_from_slice(&axes(clip.rot[i][*j]));
        }
        // A mirror flips x: of the two axes, x keeps its x and y its y, z.
        let mut m = [0.0; OUT];
        for k in 0..JOINTS.len() {
            let o = twin(k) * 6;
            for (q, s) in [1.0, -1.0, -1.0, -1.0, 1.0, 1.0].iter().enumerate() {
                m[k * 6 + q] = y[o + q] * s;
            }
        }
        out.push(Pair { x: mirror(&x), y: m });
        out.push(Pair { x, y });
    }
    out
}

/// Keep clip boundaries when concatenating training rows. Mirrors and
/// originals alternate, so a linked predecessor is two slots earlier.
/// Long gaps from subsampling are unsuitable for short-time supervision.
pub fn sequence(sk: &Skeleton, clip: &Clip, most: usize) -> impl Iterator<Item = (Pair, bool)> {
    let dt = if clip.is_empty() || most == 0 || !clip.fps.is_finite() || clip.fps <= 0.0 {
        0.0
    } else {
        clip.len().div_ceil(most).max(1) as f32 / clip.fps
    };
    pairs(sk, clip, most).into_iter().enumerate().map(move |(i, pair)| {
        (pair, i >= 2 && dt > 0.0 && dt <= 0.1)
    })
}

/// A move as `n` questions spread over it, and the same in a mirror.
pub fn looks(sk: &Skeleton, clip: &Clip, n: usize) -> [Vec<[f32; IN]>; 2] {
    if clip.is_empty() || n == 0 {
        return [Vec::new(), Vec::new()];
    }
    let tips = TIPS.map(|n| sk.find(&[n]).unwrap());
    let mut g = Globals::default();
    let last = clip.len() - 1;
    let denom = n.saturating_sub(1).max(1);
    let v: Vec<_> = (0..n).map(|i| {
        let i = i * last / denom;
        sk.fk(clip.root[i], &clip.rot[i], &mut g);
        ask((g.pos[0], g.rot[0]), tips.map(|t| g.pos[t]))
    }).collect();
    let m = v.iter().map(mirror).collect();
    [v, m]
}

/// How far apart hands, feet and head are in two questions, in leg lengths.
pub fn apart(a: &[f32; IN], b: &[f32; IN]) -> f32 {
    (0..5).map(|k| (0..3).map(|i| (a[k * 3 + i] - b[k * 3 + i]).powi(2)).sum::<f32>().sqrt()).sum::<f32>() / 5.0
}

struct Dice(u64);
impl Dice {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Single contiguous gradient buffer across all layers so zeroing is one
/// `fill(0.0)` and worker reduction is one flat SIMD vector add.
#[derive(Clone)]
pub(crate) struct FlatGrads {
    w_off: Vec<usize>,
    b_off: Vec<usize>,
    data: Vec<f32>,
}

impl FlatGrads {
    pub(crate) fn new(layers: &[(Vec<f32>, Vec<f32>)]) -> Self {
        let mut w_off = Vec::with_capacity(layers.len());
        let mut b_off = Vec::with_capacity(layers.len());
        let mut total = 0usize;
        for (w, b) in layers {
            w_off.push(total);
            total += w.len();
            b_off.push(total);
            total += b.len();
        }
        Self {
            w_off,
            b_off,
            data: vec![0.0; total],
        }
    }

    #[inline]
    pub(crate) fn zero(&mut self) {
        self.data.fill(0.0);
    }

    #[inline]
    pub(crate) fn add_assign(&mut self, other: &Self) {
        for (dst, &src) in self.data.iter_mut().zip(&other.data) {
            *dst += src;
        }
    }

    #[inline]
    fn layer_slices_mut(&mut self, l: usize, w_len: usize, b_len: usize) -> (&mut [f32], &mut [f32]) {
        let wo = self.w_off[l];
        let bo = self.b_off[l];
        let (head, tail) = self.data.split_at_mut(bo);
        (&mut head[wo..wo + w_len], &mut tail[..b_len])
    }

    #[inline]
    pub(crate) fn layer_slices(&self, l: usize, w_len: usize, b_len: usize) -> (&[f32], &[f32]) {
        let wo = self.w_off[l];
        let bo = self.b_off[l];
        (&self.data[wo..wo + w_len], &self.data[bo..bo + b_len])
    }
}

/// Reusable per-worker scratch buffers for feature-major (`[feat, stride]`)
/// chunk-batched forward and backward passes with zero steady-state allocations.
#[derive(Clone)]
pub(crate) struct BatchScratch {
    stride: usize,
    act_off: Vec<usize>,
    slope_off: Vec<usize>,
    act: Vec<f32>,
    slope: Vec<f32>,
    delta_a: Vec<f32>,
    delta_b: Vec<f32>,
    x_t: Vec<f32>,
    d_t: Vec<f32>,
    prev_pairs: Vec<(usize, usize, usize)>,
    active_rows: Vec<(usize, f32)>,
}

impl BatchScratch {
    pub(crate) fn new(sizes: &[usize], max_m: usize) -> Self {
        let stride = max_m.max(1).div_ceil(8) * 8;
        let mut act_off = Vec::with_capacity(sizes.len());
        let mut act_total = 0usize;
        let mut max_w = 0usize;
        for &sz in sizes {
            act_off.push(act_total);
            act_total += sz * stride;
            max_w = max_w.max(sz);
        }
        let max_w_pad = max_w.div_ceil(8) * 8;
        let num_hidden = sizes.len().saturating_sub(2);
        let mut slope_off = Vec::with_capacity(num_hidden);
        let mut slope_total = 0usize;
        for &sz in sizes.iter().skip(1).take(num_hidden) {
            slope_off.push(slope_total);
            slope_total += sz * stride;
        }
        Self {
            stride,
            act_off,
            slope_off,
            act: vec![0.0; act_total],
            slope: vec![0.0; slope_total],
            delta_a: vec![0.0; max_w * stride],
            delta_b: vec![0.0; max_w * stride],
            x_t: vec![0.0; stride * max_w_pad],
            d_t: vec![0.0; stride * max_w_pad],
            prev_pairs: Vec::with_capacity(max_m),
            active_rows: Vec::with_capacity(max_m),
        }
    }
}

#[derive(Clone)]
struct WorkerState {
    grad: FlatGrads,
    scratch: BatchScratch,
    loss: f32,
}

impl WorkerState {
    fn new(sizes: &[usize], layers: &[(Vec<f32>, Vec<f32>)], max_m: usize) -> Self {
        Self {
            grad: FlatGrads::new(layers),
            scratch: BatchScratch::new(sizes, max_m),
            loss: 0.0,
        }
    }
}

/// 4-wide branchless IEEE-754 magic-bias SiLU + derivative (`< 2e-7` max error vs `bend`),
/// structured for pure NEON/AVX2 vectorization with zero `libm` calls.
#[inline(always)]
fn fast_bend4(x: [f32; 4]) -> ([f32; 4], [f32; 4]) {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23: round-to-nearest-even in [-2^22, 2^22]
    const MAGIC_BITS: i32 = 0x4b40_0000;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let mut y = [0.0f32; 4];
    let mut d = [0.0f32; 4];
    for j in 0..4 {
        let xj = x[j];
        let z = (-xj).clamp(-87.0, 87.0);
        let t = z.mul_add(LOG2E, MAGIC);
        let kf = t - MAGIC;
        let ki = (t.to_bits() as i32) - MAGIC_BITS;
        let r = kf.mul_add(-LN2_LO, kf.mul_add(-LN2_HI, z));
        let poly = r.mul_add(
            r.mul_add(
                r.mul_add(
                    r.mul_add(r.mul_add(0.008_333_334, 0.041_666_668), 0.166_666_67),
                    0.5,
                ),
                1.0,
            ),
            1.0,
        );
        let scale = f32::from_bits(((ki + 127) as u32) << 23);
        let s = 1.0 / (1.0 + poly * scale);
        let yj = xj * s;
        y[j] = yj;
        d[j] = s + yj * (1.0 - s);
    }
    (y, d)
}

/// Contiguous vectorized in-place SiLU activation + slope write for a hidden layer.
#[inline]
fn apply_bend_layer(act: &mut [f32], slope: &mut [f32], out_dim: usize, stride: usize, m_pad8: usize) {
    if m_pad8 == stride {
        let len = out_dim * stride;
        for (ac, sc) in act[..len].chunks_exact_mut(4).zip(slope[..len].chunks_exact_mut(4)) {
            let x: [f32; 4] = [ac[0], ac[1], ac[2], ac[3]];
            let (y, d) = fast_bend4(x);
            ac.copy_from_slice(&y);
            sc.copy_from_slice(&d);
        }
    } else {
        for (a_row, s_row) in act[..out_dim * stride]
            .chunks_exact_mut(stride)
            .zip(slope[..out_dim * stride].chunks_exact_mut(stride))
        {
            for (ac, sc) in a_row[..m_pad8]
                .chunks_exact_mut(4)
                .zip(s_row[..m_pad8].chunks_exact_mut(4))
            {
                let x: [f32; 4] = [ac[0], ac[1], ac[2], ac[3]];
                let (y, d) = fast_bend4(x);
                ac.copy_from_slice(&y);
                sc.copy_from_slice(&d);
            }
        }
    }
}

/// Reusable per-step transposed weights `W^T` in `[in_dim, out_pad4]` layout
/// so `forward_layer_batched` loads 4 output-row weights with one contiguous
/// 128-bit vector load per `k`, matching the `dX` and `dW` micro-kernels.
#[derive(Clone)]
pub(crate) struct PackedWeights {
    off: Vec<usize>,
    out_pad: Vec<usize>,
    data: Vec<f32>,
}

impl PackedWeights {
    pub(crate) fn new(sizes: &[usize]) -> Self {
        let mut off = Vec::with_capacity(sizes.len().saturating_sub(1));
        let mut out_pad = Vec::with_capacity(sizes.len().saturating_sub(1));
        let mut total = 0usize;
        for w in sizes.windows(2) {
            let op = w[1].div_ceil(4) * 4;
            off.push(total);
            out_pad.push(op);
            total += w[0] * op;
        }
        Self {
            off,
            out_pad,
            data: vec![0.0; total],
        }
    }

    #[inline]
    pub(crate) fn pack(&mut self, sizes: &[usize], layers: &[(Vec<f32>, Vec<f32>)]) {
        for (l, (w, _)) in layers.iter().enumerate() {
            let in_dim = sizes[l];
            let out_dim = sizes[l + 1];
            let op = self.out_pad[l];
            let dst = &mut self.data[self.off[l]..self.off[l] + in_dim * op];
            dst.fill(0.0);
            for (o, row) in w[..out_dim * in_dim].chunks_exact(in_dim).enumerate() {
                for (k, &val) in row.iter().enumerate() {
                    dst[k * op + o] = val;
                }
            }
        }
    }

    #[inline]
    fn layer(&self, l: usize, in_dim: usize) -> (&[f32], usize) {
        let op = self.out_pad[l];
        (&self.data[self.off[l]..self.off[l] + in_dim * op], op)
    }
}

#[derive(Clone, Copy)]
struct LayerDims {
    in_dim: usize,
    out_dim: usize,
    stride: usize,
    m_len: usize,
    m_pad8: usize,
}

/// Linear forward pass for one layer in feature-major `[feat, stride]` layout using
/// pre-packed `wt` (`[in_dim, out_pad4]`): `Y[n, m] = b[n] + sum_k W^T[k, n] * X[k, m]`.
/// Keeps all 4×16 accumulators strictly in SIMD registers (zero stack-array spills).
#[inline]
fn forward_linear_batched(
    wt: &[f32],
    out_pad: usize,
    b: &[f32],
    x: &[f32],
    out_act: &mut [f32],
    dims: LayerDims,
) {
    let LayerDims {
        in_dim,
        out_dim,
        stride,
        m_pad8,
        ..
    } = dims;
    let wt_mat = &wt[..in_dim * out_pad];
    let x_mat = &x[..in_dim * stride];
    let full_rows = out_dim / 4;

    for blk in 0..full_rows {
        let o = blk * 4;
        let (b0, b1, b2, b3) = (b[o], b[o + 1], b[o + 2], b[o + 3]);

        let mut m = 0usize;
        while m + 16 <= m_pad8 {
            let mut a0 = [b0; 16];
            let mut a1 = [b1; 16];
            let mut a2 = [b2; 16];
            let mut a3 = [b3; 16];
            for (w_row, x_row) in wt_mat.chunks_exact(out_pad).zip(x_mat.chunks_exact(stride)) {
                let wn: [f32; 4] = w_row[o..o + 4].try_into().unwrap();
                let xk: &[f32; 16] = x_row[m..m + 16].try_into().unwrap();
                let (w0, w1, w2, w3) = (wn[0], wn[1], wn[2], wn[3]);
                for j in 0..16 {
                    let xv = xk[j];
                    a0[j] = w0.mul_add(xv, a0[j]);
                    a1[j] = w1.mul_add(xv, a1[j]);
                    a2[j] = w2.mul_add(xv, a2[j]);
                    a3[j] = w3.mul_add(xv, a3[j]);
                }
            }
            out_act[o * stride + m..o * stride + m + 16].copy_from_slice(&a0);
            out_act[(o + 1) * stride + m..(o + 1) * stride + m + 16].copy_from_slice(&a1);
            out_act[(o + 2) * stride + m..(o + 2) * stride + m + 16].copy_from_slice(&a2);
            out_act[(o + 3) * stride + m..(o + 3) * stride + m + 16].copy_from_slice(&a3);
            m += 16;
        }
        if m + 8 <= m_pad8 {
            let mut a0 = [b0; 8];
            let mut a1 = [b1; 8];
            let mut a2 = [b2; 8];
            let mut a3 = [b3; 8];
            for (w_row, x_row) in wt_mat.chunks_exact(out_pad).zip(x_mat.chunks_exact(stride)) {
                let wn: [f32; 4] = w_row[o..o + 4].try_into().unwrap();
                let xk: &[f32; 8] = x_row[m..m + 8].try_into().unwrap();
                let (w0, w1, w2, w3) = (wn[0], wn[1], wn[2], wn[3]);
                for j in 0..8 {
                    let xv = xk[j];
                    a0[j] = w0.mul_add(xv, a0[j]);
                    a1[j] = w1.mul_add(xv, a1[j]);
                    a2[j] = w2.mul_add(xv, a2[j]);
                    a3[j] = w3.mul_add(xv, a3[j]);
                }
            }
            out_act[o * stride + m..o * stride + m + 8].copy_from_slice(&a0);
            out_act[(o + 1) * stride + m..(o + 1) * stride + m + 8].copy_from_slice(&a1);
            out_act[(o + 2) * stride + m..(o + 2) * stride + m + 8].copy_from_slice(&a2);
            out_act[(o + 3) * stride + m..(o + 3) * stride + m + 8].copy_from_slice(&a3);
        }
    }

    for o in (full_rows * 4)..out_dim {
        let bias = b[o];
        let mut m = 0usize;
        while m + 16 <= m_pad8 {
            let mut a0 = [bias; 16];
            for (w_row, x_row) in wt_mat.chunks_exact(out_pad).zip(x_mat.chunks_exact(stride)) {
                let w0 = w_row[o];
                let xk: &[f32; 16] = x_row[m..m + 16].try_into().unwrap();
                for j in 0..16 {
                    a0[j] = w0.mul_add(xk[j], a0[j]);
                }
            }
            out_act[o * stride + m..o * stride + m + 16].copy_from_slice(&a0);
            m += 16;
        }
        if m + 8 <= m_pad8 {
            let mut a0 = [bias; 8];
            for (w_row, x_row) in wt_mat.chunks_exact(out_pad).zip(x_mat.chunks_exact(stride)) {
                let w0 = w_row[o];
                let xk: &[f32; 8] = x_row[m..m + 8].try_into().unwrap();
                for j in 0..8 {
                    a0[j] = w0.mul_add(xk[j], a0[j]);
                }
            }
            out_act[o * stride + m..o * stride + m + 8].copy_from_slice(&a0);
        }
    }
}

#[inline]
fn forward_layer_batched(
    wt: &[f32],
    out_pad: usize,
    b: &[f32],
    x: &[f32],
    out_act: &mut [f32],
    out_slope: Option<&mut [f32]>,
    dims: LayerDims,
) {
    forward_linear_batched(wt, out_pad, b, x, out_act, dims);
    if let Some(s_mat) = out_slope {
        apply_bend_layer(out_act, s_mat, dims.out_dim, dims.stride, dims.m_pad8);
    }
}

/// Fused `d_cur *= slope` (for hidden layers), padding-lane zeroing, and `db += sum_m d_cur`.
#[inline]
fn apply_slope_and_bias_grad(
    d_cur: &mut [f32],
    slope: Option<&[f32]>,
    grad_b: &mut [f32],
    out_dim: usize,
    stride: usize,
    m_len: usize,
    m_pad8: usize,
) {
    for (n, gb) in grad_b.iter_mut().enumerate().take(out_dim) {
        let base = n * stride;
        let d_row = &mut d_cur[base..base + m_pad8];
        if let Some(s_mat) = slope {
            let s_row = &s_mat[base..base + m_len];
            for (dv, &sv) in d_row[..m_len].iter_mut().zip(s_row) {
                *dv *= sv;
            }
        }
        d_row[m_len..m_pad8].fill(0.0);
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for c in d_row.chunks_exact(4) {
            s0 += c[0];
            s1 += c[1];
            s2 += c[2];
            s3 += c[3];
        }
        *gb += (s0 + s1) + (s2 + s3);
    }
}

/// Transposes `[rows, stride]` (first `m_len` cols) into `[m_len, rows_pad]` with zero-padded tail.
#[inline]
fn transpose_to_sample_major(
    src: &[f32],
    dst: &mut [f32],
    rows: usize,
    rows_pad: usize,
    stride: usize,
    m_len: usize,
) {
    dst[..m_len * rows_pad].fill(0.0);
    for (r, s_row) in src[..rows * stride].chunks_exact(stride).enumerate() {
        for (m, &val) in s_row[..m_len].iter().enumerate() {
            dst[m * rows_pad + r] = val;
        }
    }
}

/// Weight gradient accumulation `dW[n, k] += sum_{m=0..m_len} D[n, m] * X[k, m]`.
/// Packs `D` and `X` into tiny L1-resident sample-major tiles `[m_len, dim_pad]`
/// and executes a 4×16 + 4×8 register-blocked outer-product GEMM with zero
/// horizontal reductions and single-touch `dW` writes.
#[inline]
fn accumulate_dw_batched(
    d_mat: &[f32],
    x_mat: &[f32],
    d_t: &mut [f32],
    x_t: &mut [f32],
    dw: &mut [f32],
    dims: LayerDims,
) {
    let LayerDims {
        in_dim,
        out_dim,
        stride,
        m_len,
        ..
    } = dims;
    let out_pad = out_dim.div_ceil(4) * 4;
    let in_pad = in_dim.div_ceil(8) * 8;
    transpose_to_sample_major(d_mat, d_t, out_dim, out_pad, stride, m_len);
    transpose_to_sample_major(x_mat, x_t, in_dim, in_pad, stride, m_len);

    let d_rows = &d_t[..m_len * out_pad];
    let x_rows = &x_t[..m_len * in_pad];
    let n_blocks = out_pad / 4;

    for nb in 0..n_blocks {
        let o = nb * 4;
        let rows_valid = (out_dim - o).min(4);
        let mut k = 0usize;
        while k + 16 <= in_pad {
            let mut a0 = [0.0f32; 16];
            let mut a1 = [0.0f32; 16];
            let mut a2 = [0.0f32; 16];
            let mut a3 = [0.0f32; 16];
            for (d_row, x_row) in d_rows.chunks_exact(out_pad).zip(x_rows.chunks_exact(in_pad)) {
                let dn: [f32; 4] = d_row[o..o + 4].try_into().unwrap();
                let xk: &[f32; 16] = x_row[k..k + 16].try_into().unwrap();
                let (d0, d1, d2, d3) = (dn[0], dn[1], dn[2], dn[3]);
                for j in 0..16 {
                    let xv = xk[j];
                    a0[j] = d0.mul_add(xv, a0[j]);
                    a1[j] = d1.mul_add(xv, a1[j]);
                    a2[j] = d2.mul_add(xv, a2[j]);
                    a3[j] = d3.mul_add(xv, a3[j]);
                }
            }
            let cols_valid = (in_dim - k).min(16);
            for (r, acc) in [a0, a1, a2, a3].iter().enumerate().take(rows_valid) {
                let dst = &mut dw[(o + r) * in_dim + k..(o + r) * in_dim + k + cols_valid];
                for j in 0..cols_valid {
                    dst[j] += acc[j];
                }
            }
            k += 16;
        }
        if k + 8 <= in_pad {
            let mut a0 = [0.0f32; 8];
            let mut a1 = [0.0f32; 8];
            let mut a2 = [0.0f32; 8];
            let mut a3 = [0.0f32; 8];
            for (d_row, x_row) in d_rows.chunks_exact(out_pad).zip(x_rows.chunks_exact(in_pad)) {
                let dn: [f32; 4] = d_row[o..o + 4].try_into().unwrap();
                let xk: &[f32; 8] = x_row[k..k + 8].try_into().unwrap();
                let (d0, d1, d2, d3) = (dn[0], dn[1], dn[2], dn[3]);
                for j in 0..8 {
                    let xv = xk[j];
                    a0[j] = d0.mul_add(xv, a0[j]);
                    a1[j] = d1.mul_add(xv, a1[j]);
                    a2[j] = d2.mul_add(xv, a2[j]);
                    a3[j] = d3.mul_add(xv, a3[j]);
                }
            }
            let cols_valid = (in_dim - k).min(8);
            for (r, acc) in [a0, a1, a2, a3].iter().enumerate().take(rows_valid) {
                let dst = &mut dw[(o + r) * in_dim + k..(o + r) * in_dim + k + cols_valid];
                for j in 0..cols_valid {
                    dst[j] += acc[j];
                }
            }
        }
    }
}

/// Backward activation propagation `dX[k, m] = sum_n W[n, k] * D[n, m]`.
#[inline]
fn backward_dx_batched(
    w: &[f32],
    d_mat: &[f32],
    dx_mat: &mut [f32],
    in_dim: usize,
    out_dim: usize,
    stride: usize,
    m_pad8: usize,
) {
    let w_mat = &w[..out_dim * in_dim];
    let d_rows = &d_mat[..out_dim * stride];
    let full_k = in_dim / 4;

    for kb in 0..full_k {
        let k = kb * 4;
        let mut m = 0usize;
        while m + 16 <= m_pad8 {
            let mut a0 = [0.0f32; 16];
            let mut a1 = [0.0f32; 16];
            let mut a2 = [0.0f32; 16];
            let mut a3 = [0.0f32; 16];
            for (w_row, d_row) in w_mat.chunks_exact(in_dim).zip(d_rows.chunks_exact(stride)) {
                let wn: [f32; 4] = w_row[k..k + 4].try_into().unwrap();
                let dn: &[f32; 16] = d_row[m..m + 16].try_into().unwrap();
                let (w0, w1, w2, w3) = (wn[0], wn[1], wn[2], wn[3]);
                for j in 0..16 {
                    let dv = dn[j];
                    a0[j] = w0.mul_add(dv, a0[j]);
                    a1[j] = w1.mul_add(dv, a1[j]);
                    a2[j] = w2.mul_add(dv, a2[j]);
                    a3[j] = w3.mul_add(dv, a3[j]);
                }
            }
            dx_mat[k * stride + m..k * stride + m + 16].copy_from_slice(&a0);
            dx_mat[(k + 1) * stride + m..(k + 1) * stride + m + 16].copy_from_slice(&a1);
            dx_mat[(k + 2) * stride + m..(k + 2) * stride + m + 16].copy_from_slice(&a2);
            dx_mat[(k + 3) * stride + m..(k + 3) * stride + m + 16].copy_from_slice(&a3);
            m += 16;
        }
        if m + 8 <= m_pad8 {
            let mut a0 = [0.0f32; 8];
            let mut a1 = [0.0f32; 8];
            let mut a2 = [0.0f32; 8];
            let mut a3 = [0.0f32; 8];
            for (w_row, d_row) in w_mat.chunks_exact(in_dim).zip(d_rows.chunks_exact(stride)) {
                let wn: [f32; 4] = w_row[k..k + 4].try_into().unwrap();
                let dn: &[f32; 8] = d_row[m..m + 8].try_into().unwrap();
                let (w0, w1, w2, w3) = (wn[0], wn[1], wn[2], wn[3]);
                for j in 0..8 {
                    let dv = dn[j];
                    a0[j] = w0.mul_add(dv, a0[j]);
                    a1[j] = w1.mul_add(dv, a1[j]);
                    a2[j] = w2.mul_add(dv, a2[j]);
                    a3[j] = w3.mul_add(dv, a3[j]);
                }
            }
            dx_mat[k * stride + m..k * stride + m + 8].copy_from_slice(&a0);
            dx_mat[(k + 1) * stride + m..(k + 1) * stride + m + 8].copy_from_slice(&a1);
            dx_mat[(k + 2) * stride + m..(k + 2) * stride + m + 8].copy_from_slice(&a2);
            dx_mat[(k + 3) * stride + m..(k + 3) * stride + m + 8].copy_from_slice(&a3);
        }
    }

    for k in (full_k * 4)..in_dim {
        let mut m = 0usize;
        while m + 16 <= m_pad8 {
            let mut a0 = [0.0f32; 16];
            for (w_row, d_row) in w_mat.chunks_exact(in_dim).zip(d_rows.chunks_exact(stride)) {
                let w0 = w_row[k];
                let dn: &[f32; 16] = d_row[m..m + 16].try_into().unwrap();
                for j in 0..16 {
                    a0[j] = w0.mul_add(dn[j], a0[j]);
                }
            }
            dx_mat[k * stride + m..k * stride + m + 16].copy_from_slice(&a0);
            m += 16;
        }
        if m + 8 <= m_pad8 {
            let mut a0 = [0.0f32; 8];
            for (w_row, d_row) in w_mat.chunks_exact(in_dim).zip(d_rows.chunks_exact(stride)) {
                let w0 = w_row[k];
                let dn: &[f32; 8] = d_row[m..m + 8].try_into().unwrap();
                for j in 0..8 {
                    a0[j] = w0.mul_add(dn[j], a0[j]);
                }
            }
            dx_mat[k * stride + m..k * stride + m + 8].copy_from_slice(&a0);
        }
    }
}

/// Runs batched forward across all layers using `scratch.act[0]` as normalized input.
fn forward_all_layers(
    sizes: &[usize],
    layers: &[(Vec<f32>, Vec<f32>)],
    packed: &PackedWeights,
    scratch: &mut BatchScratch,
    m_pad8: usize,
) {
    let last = layers.len() - 1;
    let stride = scratch.stride;
    for (l, (_, b)) in layers.iter().enumerate() {
        let in_dim = sizes[l];
        let out_dim = sizes[l + 1];
        let (wt, out_pad) = packed.layer(l, in_dim);
        let in_off = scratch.act_off[l];
        let out_off = scratch.act_off[l + 1];
        let (left, right) = scratch.act.split_at_mut(out_off);
        let x = &left[in_off..in_off + in_dim * stride];
        let out_act = &mut right[..out_dim * stride];
        let out_slope = if l < last {
            let s_off = scratch.slope_off[l];
            Some(&mut scratch.slope[s_off..s_off + out_dim * stride])
        } else {
            None
        };
        let dims = LayerDims {
            in_dim,
            out_dim,
            stride,
            m_len: m_pad8,
            m_pad8,
        };
        forward_layer_batched(wt, out_pad, b, x, out_act, out_slope, dims);
    }
}

/// Runs batched backward across all layers starting from output gradient in `scratch.delta_a`.
fn backward_all_layers(
    sizes: &[usize],
    layers: &[(Vec<f32>, Vec<f32>)],
    scratch: &mut BatchScratch,
    grad: &mut FlatGrads,
    m_len: usize,
    m_pad8: usize,
) {
    let last = layers.len() - 1;
    let stride = scratch.stride;
    for l in (0..=last).rev() {
        let in_dim = sizes[l];
        let out_dim = sizes[l + 1];
        let (w, _) = &layers[l];
        let (gw, gb) = grad.layer_slices_mut(l, w.len(), out_dim);
        let slope = if l < last {
            let s_off = scratch.slope_off[l];
            Some(&scratch.slope[s_off..s_off + out_dim * stride])
        } else {
            None
        };
        apply_slope_and_bias_grad(
            &mut scratch.delta_a,
            slope,
            gb,
            out_dim,
            stride,
            m_len,
            m_pad8,
        );
        let x_off = scratch.act_off[l];
        let x_mat = &scratch.act[x_off..x_off + in_dim * stride];
        let dims = LayerDims {
            in_dim,
            out_dim,
            stride,
            m_len,
            m_pad8,
        };
        accumulate_dw_batched(
            &scratch.delta_a,
            x_mat,
            &mut scratch.d_t,
            &mut scratch.x_t,
            gw,
            dims,
        );
        if l > 0 {
            backward_dx_batched(
                w,
                &scratch.delta_a,
                &mut scratch.delta_b,
                in_dim,
                out_dim,
                stride,
                m_pad8,
            );
            std::mem::swap(&mut scratch.delta_a, &mut scratch.delta_b);
        }
    }
}

/// Chunk descriptor for core pose training (`process_core_chunk`).
pub(crate) struct CoreChunk<'a> {
    pub(crate) data: &'a [Pair],
    pub(crate) linked: &'a [bool],
    pub(crate) indices: &'a [usize],
    pub(crate) slot_base: usize,
}

/// Processes one chunk of core pose samples (plus any temporal predecessors)
/// into `grad` using `scratch`, returning the summed loss over the chunk.
pub(crate) fn process_core_chunk(
    net: &Instinct,
    packed: &PackedWeights,
    chunk: CoreChunk<'_>,
    scratch: &mut BatchScratch,
    grad: &mut FlatGrads,
) -> f32 {
    let CoreChunk {
        data,
        linked,
        indices,
        slot_base,
    } = chunk;
    if indices.is_empty() {
        return 0.0;
    }
    let stride = scratch.stride;
    scratch.prev_pairs.clear();
    let mut m_len = indices.len();
    for (local_slot, &idx) in indices.iter().enumerate() {
        let slot = slot_base + local_slot;
        if slot.is_multiple_of(4) && idx >= 2 && linked.get(idx) == Some(&true) {
            let prev_row = m_len;
            m_len += 1;
            scratch.prev_pairs.push((local_slot, idx - 2, prev_row));
        }
    }
    let m_pad8 = m_len.div_ceil(8) * 8;

    // Pack normalized inputs into feature-major layout `[IN, stride]`.
    let in_buf = &mut scratch.act[..IN * stride];
    for k in 0..IN {
        let mean_k = net.mean[k];
        let scale_k = net.scale[k];
        let row = &mut in_buf[k * stride..k * stride + m_pad8];
        for (local_slot, &idx) in indices.iter().enumerate() {
            row[local_slot] = (data[idx].x[k] - mean_k) * scale_k;
        }
        for &(_, prev_idx, prev_row) in &scratch.prev_pairs {
            row[prev_row] = (data[prev_idx].x[k] - mean_k) * scale_k;
        }
        row[m_len..m_pad8].fill(0.0);
    }

    forward_all_layers(&net.sizes, &net.layers, packed, scratch, m_pad8);

    // Compute pose + temporal-delta loss and output gradients in `delta_a`.
    let out_off = scratch.act_off[net.layers.len()];
    let out_act = &scratch.act[out_off..out_off + OUT * stride];
    let d_out = &mut scratch.delta_a[..OUT * stride];
    d_out.fill(0.0);

    let mut loss = 0.0f32;
    for (local_slot, &idx) in indices.iter().enumerate() {
        let y = &data[idx].y;
        for i in 0..OUT {
            let w = POSE_WEIGHTS[i];
            let r = out_act[i * stride + local_slot] - y[i];
            loss += w * r * r;
            d_out[i * stride + local_slot] = 2.0 * w * r;
        }
    }
    for &(local_slot, prev_idx, prev_row) in &scratch.prev_pairs {
        let cur_y = &data[indices[local_slot]].y;
        let prev_y = &data[prev_idx].y;
        for i in 0..OUT {
            let w = 0.5 * POSE_WEIGHTS[i];
            let r_cur = out_act[i * stride + local_slot] - cur_y[i];
            let r_prev = out_act[i * stride + prev_row] - prev_y[i];
            let delta = r_cur - r_prev;
            loss += w * delta * delta;
            let other = -2.0 * w * delta;
            d_out[i * stride + prev_row] = other;
            d_out[i * stride + local_slot] -= other;
        }
    }

    backward_all_layers(
        &net.sizes,
        &net.layers,
        scratch,
        grad,
        m_len,
        m_pad8,
    );
    loss
}

/// Processes one chunk of generalized rig samples into `grad` using `scratch`.
pub(crate) fn process_rig_chunk(
    net: &RigInstinct,
    packed: &PackedWeights,
    channel_spans: &[(usize, usize)],
    data: &[RigPair],
    chunk: &[usize],
    scratch: &mut BatchScratch,
    grad: &mut FlatGrads,
) -> f32 {
    if chunk.is_empty() {
        return 0.0;
    }
    let in_dim = net.mean.len();
    let out_dim = net.schema.output_dim();
    let stride = scratch.stride;

    scratch.active_rows.clear();
    for &idx in chunk {
        let p = &data[idx];
        let mut active_dims = 0usize;
        for (ci, &(_, width)) in channel_spans.iter().enumerate() {
            if p.mask.get(ci).copied().unwrap_or(false) {
                active_dims += width;
            }
        }
        if active_dims > 0 {
            scratch.active_rows.push((idx, 1.0 / active_dims as f32));
        }
    }
    let m_len = scratch.active_rows.len();
    if m_len == 0 {
        return 0.0;
    }
    let m_pad8 = m_len.div_ceil(8) * 8;

    let in_buf = &mut scratch.act[..in_dim * stride];
    for k in 0..in_dim {
        let mean_k = net.mean[k];
        let scale_k = net.scale[k];
        let row = &mut in_buf[k * stride..k * stride + m_pad8];
        for (m, &(idx, _)) in scratch.active_rows.iter().enumerate() {
            row[m] = (data[idx].x[k] - mean_k) * scale_k;
        }
        row[m_len..m_pad8].fill(0.0);
    }

    forward_all_layers(&net.sizes, &net.layers, packed, scratch, m_pad8);

    let out_off = scratch.act_off[net.layers.len()];
    let out_act = &scratch.act[out_off..out_off + out_dim * stride];
    let d_out = &mut scratch.delta_a[..out_dim * stride];
    d_out.fill(0.0);

    let mut loss = 0.0f32;
    for (m, &(idx, inv_n)) in scratch.active_rows.iter().enumerate() {
        let p = &data[idx];
        for (ci, &(off, width)) in channel_spans.iter().enumerate() {
            if !p.mask.get(ci).copied().unwrap_or(false) {
                continue;
            }
            for k in 0..width {
                let i = off + k;
                let diff = out_act[i * stride + m] - p.y[i];
                let w = if k < 6 { 1.0 } else { 1.5 };
                let wi = w * inv_n;
                loss += wi * diff * diff;
                d_out[i * stride + m] = 2.0 * wi * diff;
            }
        }
    }

    backward_all_layers(
        &net.sizes,
        &net.layers,
        scratch,
        grad,
        m_len,
        m_pad8,
    );
    loss
}

#[derive(Clone, Copy)]
struct AdamStep {
    batch_size: usize,
    rate: f32,
    c1: f32,
    c2: f32,
}

#[inline]
fn adam_step_flat(
    layers: &mut [(Vec<f32>, Vec<f32>)],
    grad: &FlatGrads,
    m1: &mut [(Vec<f32>, Vec<f32>)],
    m2: &mut [(Vec<f32>, Vec<f32>)],
    step: AdamStep,
) {
    let inv_batch = 1.0 / step.batch_size.max(1) as f32;
    let inv_c1 = 1.0 / step.c1;
    let inv_c2 = 1.0 / step.c2;
    let rate = step.rate;
    let upd = |w: &mut [f32], g: &[f32], a: &mut [f32], b: &mut [f32], keep: f32| {
        for i in 0..w.len() {
            let gi = g[i] * inv_batch;
            let ai = 0.9 * a[i] + 0.1 * gi;
            let bi = 0.999 * b[i] + 0.001 * gi * gi;
            a[i] = ai;
            b[i] = bi;
            w[i] -= rate * (ai * inv_c1 / ((bi * inv_c2).sqrt() + 1e-8) + keep * w[i]);
        }
    };
    for l in 0..layers.len() {
        let (gw, gb) = grad.layer_slices(l, layers[l].0.len(), layers[l].1.len());
        upd(&mut layers[l].0, gw, &mut m1[l].0, &mut m2[l].0, 1e-3);
        upd(&mut layers[l].1, gb, &mut m1[l].1, &mut m2[l].1, 0.0);
    }
}

const TILE_SAMPLES: usize = 32;

/// Reusable parallel trainer for [`Instinct`] (`learn_sequence`).
struct CoreTrainer {
    m1: Vec<(Vec<f32>, Vec<f32>)>,
    m2: Vec<(Vec<f32>, Vec<f32>)>,
    packed: PackedWeights,
    workers: Vec<WorkerState>,
    pick: Vec<usize>,
    batch_size: usize,
    worker_span: usize,
}

impl CoreTrainer {
    fn new(net: &Instinct, batch_size: usize) -> Self {
        let zero = || {
            net.layers
                .iter()
                .map(|l| (vec![0.0f32; l.0.len()], vec![0.0f32; l.1.len()]))
                .collect::<Vec<_>>()
        };
        let total_params: usize = net.layers.iter().map(|l| l.0.len() + l.1.len()).sum();
        let target_workers = if total_params <= 10_000 { 1 } else { 4 };
        let worker_span = batch_size.div_ceil(target_workers).max(1);
        let num_workers = batch_size.div_ceil(worker_span);
        let tile = worker_span.min(TILE_SAMPLES);
        let max_m = tile + tile.div_ceil(4);
        let workers = (0..num_workers)
            .map(|_| WorkerState::new(&net.sizes, &net.layers, max_m))
            .collect();
        Self {
            m1: zero(),
            m2: zero(),
            packed: PackedWeights::new(&net.sizes),
            workers,
            pick: vec![0; batch_size],
            batch_size,
            worker_span,
        }
    }

    fn step(
        &mut self,
        net: &mut Instinct,
        data: &[Pair],
        linked: &[bool],
        dice: &mut Dice,
        step_num: i32,
        part: f32,
    ) -> f32 {
        let n = data.len() as f32;
        for slot in &mut self.pick {
            *slot = (dice.next() * n) as usize % data.len();
        }
        self.packed.pack(&net.sizes, &net.layers);
        let packed = &self.packed;
        let pick = &self.pick;
        let worker_span = self.worker_span;
        let batch_size = self.batch_size;
        if self.workers.len() == 1 {
            let worker = &mut self.workers[0];
            worker.grad.zero();
            let mut loss = 0.0f32;
            for sub in pick[..batch_size].chunks(TILE_SAMPLES) {
                loss += process_core_chunk(
                    net,
                    packed,
                    CoreChunk {
                        data,
                        linked,
                        indices: sub,
                        slot_base: 0,
                    },
                    &mut worker.scratch,
                    &mut worker.grad,
                );
            }
            worker.loss = loss;
        } else {
            self.workers
                .par_iter_mut()
                .enumerate()
                .for_each(|(wi, worker)| {
                    let start = wi * worker_span;
                    let end = (start + worker_span).min(batch_size);
                    worker.grad.zero();
                    let mut loss = 0.0f32;
                    for sub in pick[start..end].chunks(TILE_SAMPLES) {
                        loss += process_core_chunk(
                            net,
                            packed,
                            CoreChunk {
                                data,
                                linked,
                                indices: sub,
                                slot_base: 0,
                            },
                            &mut worker.scratch,
                            &mut worker.grad,
                        );
                    }
                    worker.loss = loss;
                });
        }
        let (first, rest) = self.workers.split_first_mut().unwrap();
        let mut loss = first.loss;
        for w in rest {
            first.grad.add_assign(&w.grad);
            loss += w.loss;
        }
        let rate = 2e-3 * (0.5 + 0.5 * (part.clamp(0.0, 1.0) * std::f32::consts::PI).cos()) + 1e-5;
        let (c1, c2) = (1.0 - 0.9f32.powi(step_num), 1.0 - 0.999f32.powi(step_num));
        adam_step_flat(
            &mut net.layers,
            &first.grad,
            &mut self.m1,
            &mut self.m2,
            AdamStep {
                batch_size,
                rate,
                c1,
                c2,
            },
        );
        loss / batch_size as f32
    }
}

/// Reusable parallel trainer for [`RigInstinct`] (`learn_rig_with_progress`).
struct RigTrainer {
    channel_spans: Vec<(usize, usize)>,
    m1: Vec<(Vec<f32>, Vec<f32>)>,
    m2: Vec<(Vec<f32>, Vec<f32>)>,
    packed: PackedWeights,
    workers: Vec<WorkerState>,
    pick: Vec<usize>,
    batch_size: usize,
    worker_span: usize,
}

impl RigTrainer {
    fn new(net: &RigInstinct, batch_size: usize) -> Self {
        let offsets = net.schema.channel_offsets();
        let channel_spans: Vec<(usize, usize)> = net
            .schema
            .channels
            .iter()
            .zip(offsets)
            .map(|(ch, off)| (off, ch.output_width()))
            .collect();
        let zero = || {
            net.layers
                .iter()
                .map(|l| (vec![0.0f32; l.0.len()], vec![0.0f32; l.1.len()]))
                .collect::<Vec<_>>()
        };
        let total_params: usize = net.layers.iter().map(|l| l.0.len() + l.1.len()).sum();
        let target_workers = if total_params <= 10_000 { 1 } else { 4 };
        let worker_span = batch_size.div_ceil(target_workers).max(1);
        let num_workers = batch_size.div_ceil(worker_span);
        let tile = worker_span.min(TILE_SAMPLES);
        let workers = (0..num_workers)
            .map(|_| WorkerState::new(&net.sizes, &net.layers, tile))
            .collect();
        Self {
            channel_spans,
            m1: zero(),
            m2: zero(),
            packed: PackedWeights::new(&net.sizes),
            workers,
            pick: vec![0; batch_size],
            batch_size,
            worker_span,
        }
    }

    fn step(
        &mut self,
        net: &mut RigInstinct,
        data: &[RigPair],
        dice: &mut Dice,
        step_num: i32,
        part: f32,
    ) -> f32 {
        let n = data.len() as f32;
        for slot in &mut self.pick {
            *slot = (dice.next() * n) as usize % data.len();
        }
        self.packed.pack(&net.sizes, &net.layers);
        let packed = &self.packed;
        let pick = &self.pick;
        let spans = &self.channel_spans;
        let worker_span = self.worker_span;
        let batch_size = self.batch_size;
        if self.workers.len() == 1 {
            let worker = &mut self.workers[0];
            worker.grad.zero();
            let mut loss = 0.0f32;
            for sub in pick[..batch_size].chunks(TILE_SAMPLES) {
                loss += process_rig_chunk(
                    net,
                    packed,
                    spans,
                    data,
                    sub,
                    &mut worker.scratch,
                    &mut worker.grad,
                );
            }
            worker.loss = loss;
        } else {
            self.workers
                .par_iter_mut()
                .enumerate()
                .for_each(|(wi, worker)| {
                    let start = wi * worker_span;
                    let end = (start + worker_span).min(batch_size);
                    worker.grad.zero();
                    let mut loss = 0.0f32;
                    for sub in pick[start..end].chunks(TILE_SAMPLES) {
                        loss += process_rig_chunk(
                            net,
                            packed,
                            spans,
                            data,
                            sub,
                            &mut worker.scratch,
                            &mut worker.grad,
                        );
                    }
                    worker.loss = loss;
                });
        }
        let (first, rest) = self.workers.split_first_mut().unwrap();
        let mut loss = first.loss;
        for w in rest {
            first.grad.add_assign(&w.grad);
            loss += w.loss;
        }
        let rate = 2e-3 * (0.5 + 0.5 * (part.clamp(0.0, 1.0) * std::f32::consts::PI).cos()) + 1e-5;
        let (c1, c2) = (1.0 - 0.9f32.powi(step_num), 1.0 - 0.999f32.powi(step_num));
        adam_step_flat(
            &mut net.layers,
            &first.grad,
            &mut self.m1,
            &mut self.m2,
            AdamStep {
                batch_size,
                rate,
                c1,
                c2,
            },
        );
        loss / batch_size as f32
    }
}

/// Learn from `data` for about `seconds`. Prints the error as it goes.
pub fn learn(data: &[Pair], hidden: &[usize], seconds: f32, sources: String) -> Instinct {
    learn_with_progress(data, hidden, seconds, sources, None, |part, loss| {
        eprintln!("  {:.0} %: error {:.4}", part * 100.0, loss);
    })
}

/// Learn from `data` for about `seconds`, reporting `(fraction_0_to_1, recent_loss)`
/// and stopping early if `cancel` is set.
pub fn learn_with_progress(
    data: &[Pair],
    hidden: &[usize],
    seconds: f32,
    sources: String,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    on_progress: impl Fn(f32, f32),
) -> Instinct {
    learn_sequence(data, &[], hidden, seconds, sources, cancel, on_progress)
}

fn init_core_net(data: &[Pair], hidden: &[usize], sources: String, d: &mut Dice) -> Instinct {
    let (mut mean, mut scale) = ([0.0f32; IN], [0.0f32; IN]);
    if !data.is_empty() {
        let n = data.len() as f32;
        for p in data {
            for (m, &x) in mean.iter_mut().zip(&p.x) {
                *m += x / n;
            }
        }
        for p in data {
            for ((s, &m), &x) in scale.iter_mut().zip(&mean).zip(&p.x) {
                *s += (x - m).powi(2) / n;
            }
        }
        for s in &mut scale {
            *s = 1.0 / s.sqrt().max(0.05);
        }
    } else {
        scale.fill(1.0);
    }
    let sizes: Vec<usize> = [IN].iter().chain(hidden).chain(&[OUT]).copied().collect();
    let mut layers: Vec<(Vec<f32>, Vec<f32>)> = sizes
        .windows(2)
        .map(|s| {
            let k = (3.0 / s[0].max(1) as f32).sqrt();
            (
                (0..s[0] * s[1]).map(|_| (d.next() * 2.0 - 1.0) * k).collect(),
                vec![0.0; s[1]],
            )
        })
        .collect();
    // Start from the average pose.
    if let Some(end) = layers.last_mut() {
        end.0.iter_mut().for_each(|w| *w *= 0.1);
        if !data.is_empty() {
            let n = data.len() as f32;
            for p in data {
                for i in 0..OUT {
                    end.1[i] += p.y[i] / n;
                }
            }
        }
    }
    Instinct {
        mean,
        scale,
        sizes,
        layers,
        sources,
    }
}

/// Train with the predecessor flags from [`sequence`]. Untagged input keeps
/// the original independent pose objective.
pub fn learn_sequence(
    data: &[Pair],
    linked: &[bool],
    hidden: &[usize],
    seconds: f32,
    sources: String,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    on_progress: impl Fn(f32, f32),
) -> Instinct {
    assert!(linked.is_empty() || linked.len() == data.len());
    let mut d = Dice(0x9E37_79B9_7F4A_7C15);
    let mut net = init_core_net(data, hidden, sources, &mut d);
    if data.is_empty() || net.sizes.contains(&0) {
        return net;
    }
    const BATCH: usize = 256;
    let mut trainer = CoreTrainer::new(&net, BATCH);
    let budget = if seconds.is_finite() { seconds.max(0.01) } else { 0.01 };
    let began = std::time::Instant::now();
    let (mut step, mut sum, mut told) = (0i32, 0.0f32, 0.0f32);
    loop {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            break;
        }
        let part = began.elapsed().as_secs_f32() / budget;
        if part >= 1.0 {
            break;
        }
        step += 1;
        sum += trainer.step(&mut net, data, linked, &mut d, step, part);
        if step % 100 == 0 {
            let avg = sum / 100.0;
            if part > told + 0.05 {
                on_progress(part.clamp(0.0, 1.0), avg);
                told = part;
            }
            sum = 0.0;
        }
    }
    on_progress(1.0, sum / (step % 100).max(1) as f32);
    net
}

/// Mean distance (cm) of elbows, knees, and chest and collar bones from where
/// a move really had them, given only its hips, hands, feet and head:
/// `[without instinct, with it]`.
pub fn exam(net: &Instinct, sk: &Skeleton, body: &Body, clips: &[&Clip]) -> [[f32; 3]; 2] {
    let tips = TIPS.map(|n| sk.find(&[n]).unwrap());
    let ask_for = [["LeftForeArm", "RightForeArm"], ["LeftShin", "RightShin"], ["LeftArm", "RightArm"]].map(|g| g.map(|n| sk.find(&[n]).unwrap()));
    let sums: Vec<([[f32; 3]; 2], usize)> = clips.par_iter().map(|c| {
        let mut e = [[0.0; 3]; 2];
        let mut n = 0;
        if c.is_empty() {
            return (e, 0);
        }
        let (mut real, mut got) = (Globals::default(), Globals::default());
        // The plain way: stand easily, then bring hands and feet there.
        let mut easy = vec![Quat::IDENTITY; sk.len()];
        for (s, x) in [("Left", 1.0f32), ("Right", -1.0)] {
            easy[sk.find(&[&format!("{s}Arm")]).unwrap()] = Quat::from_rotation_z(-1.2 * x);
            easy[sk.find(&[&format!("{s}ForeArm")]).unwrap()] = Quat::from_rotation_y(-0.5 * x);
            easy[sk.find(&[&format!("{s}Leg")]).unwrap()] = Quat::from_rotation_x(-0.15);
            easy[sk.find(&[&format!("{s}Shin")]).unwrap()] = Quat::from_rotation_x(0.3);
        }
        for i in (0..c.len()).step_by(c.len().div_ceil(30).max(1)) {
            sk.fk(c.root[i], &c.rot[i], &mut real);
            let (hips, want) = ((real.pos[0], real.rot[0]), tips.map(|t| real.pos[t]));
            for (k, ek) in e.iter_mut().enumerate() {
                if k == 0 {
                    easy[0] = hips.1;
                    sk.fk(hips.0, &easy, &mut got);
                    bring(sk, body, want, &mut got);
                } else {
                    net.fill(sk, body, hips, want, &mut got);
                }
                for (q, js) in ask_for.iter().enumerate() {
                    ek[q] += js.iter().map(|j| got.pos[*j].distance(real.pos[*j])).sum::<f32>() * 50.0;
                }
            }
            n += 1;
        }
        (e, n)
    }).collect();
    let n: usize = sums.iter().map(|s| s.1).sum();
    let mut e = [[0.0; 3]; 2];
    for s in &sums {
        for (ek, sk_row) in e.iter_mut().zip(&s.0) {
            for (dst, &src) in ek.iter_mut().zip(sk_row) {
                *dst += src / n.max(1) as f32;
            }
        }
    }
    e
}

/// Mean local joint angle error (degrees) over the 22 predicted `JOINTS`
/// on `clips`, comparing [`Instinct::pose`] directly against ground truth.
pub fn exam_deg(net: &Instinct, sk: &Skeleton, clips: &[&Clip]) -> f32 {
    if clips.is_empty() {
        return 0.0;
    }
    let tips = TIPS.map(|n| sk.find(&[n]).unwrap());
    let ids = JOINTS.map(|n| sk.find(&[n]).unwrap());
    let sums: Vec<(f32, usize)> = clips.par_iter().map(|c| {
        if c.is_empty() {
            return (0.0, 0);
        }
        let mut real = Globals::default();
        let mut pred = vec![Quat::IDENTITY; sk.len()];
        let mut err = 0.0f32;
        let mut count = 0usize;
        for i in (0..c.len()).step_by(c.len().div_ceil(30).max(1)) {
            sk.fk(c.root[i], &c.rot[i], &mut real);
            let hips = (real.pos[0], real.rot[0]);
            let want = tips.map(|t| real.pos[t]);
            net.pose(sk, hips, want, &mut pred);
            for &j in &ids {
                err += pred[j].angle_between(c.rot[i][j]).to_degrees();
                count += 1;
            }
        }
        (err, count)
    }).collect();
    let total_err: f32 = sums.iter().map(|s| s.0).sum();
    let total_n: usize = sums.iter().map(|s| s.1).sum();
    if total_n == 0 { 0.0 } else { total_err / total_n as f32 }
}

/// One arbitrary-rig question/answer training example with per-channel presence mask.
pub struct RigPair {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub mask: Vec<bool>,
}

/// Train a generalized [`RigInstinct`] (`FPINST02`) for `schema` for about `seconds`.
pub fn learn_rig(
    schema: RigSchema,
    data: &[RigPair],
    hidden: &[usize],
    seconds: f32,
    sources: String,
) -> RigInstinct {
    learn_rig_with_progress(schema, data, hidden, seconds, sources, None, |part, loss| {
        eprintln!("  {:.0} %: error {:.4}", part * 100.0, loss);
    })
}

fn init_rig_net(
    schema: RigSchema,
    data: &[RigPair],
    hidden: &[usize],
    sources: String,
    d: &mut Dice,
) -> RigInstinct {
    let in_dim = schema.input_dim();
    let out_dim = schema.output_dim();
    let offsets = schema.channel_offsets();
    let n = data.len().max(1) as f32;
    let mut mean = vec![0.0f32; in_dim];
    let mut scale = vec![0.0f32; in_dim];
    if !data.is_empty() {
        for p in data {
            for (m, &x) in mean.iter_mut().zip(&p.x) {
                *m += x / n;
            }
        }
        for p in data {
            for ((s, &m), &x) in scale.iter_mut().zip(&mean).zip(&p.x) {
                *s += (x - m).powi(2) / n;
            }
        }
        for s in &mut scale {
            *s = 1.0 / s.sqrt().max(0.05);
        }
    } else {
        scale.fill(1.0);
    }

    let sizes: Vec<usize> = [in_dim]
        .iter()
        .chain(hidden)
        .chain(&[out_dim])
        .copied()
        .collect();
    let mut layers: Vec<(Vec<f32>, Vec<f32>)> = sizes
        .windows(2)
        .map(|s| {
            let k = (3.0 / s[0].max(1) as f32).sqrt();
            (
                (0..s[0] * s[1]).map(|_| (d.next() * 2.0 - 1.0) * k).collect(),
                vec![0.0; s[1]],
            )
        })
        .collect();

    // Initialize output bias from masked channel means so absent channels never skew rest poses.
    if let Some(end) = layers.last_mut() {
        end.0.iter_mut().for_each(|w| *w *= 0.1);
        let mut sum_y = vec![0.0f32; out_dim];
        let mut cnt_y = vec![0usize; out_dim];
        for p in data {
            for (ci, ch) in schema.channels.iter().enumerate() {
                if !p.mask.get(ci).copied().unwrap_or(false) {
                    continue;
                }
                let off = offsets[ci];
                let w = ch.output_width();
                for k in 0..w {
                    sum_y[off + k] += p.y[off + k];
                    cnt_y[off + k] += 1;
                }
            }
        }
        for i in 0..out_dim {
            if cnt_y[i] > 0 {
                end.1[i] = sum_y[i] / cnt_y[i] as f32;
            }
        }
    }

    RigInstinct {
        schema,
        mean,
        scale,
        sizes,
        layers,
        sources,
    }
}

/// Train a generalized [`RigInstinct`] with progress reporting and cancellation.
pub fn learn_rig_with_progress(
    schema: RigSchema,
    data: &[RigPair],
    hidden: &[usize],
    seconds: f32,
    sources: String,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    on_progress: impl Fn(f32, f32),
) -> RigInstinct {
    let mut d = Dice(0xA5A5_5A5A_1234_5678);
    let mut net = init_rig_net(schema, data, hidden, sources, &mut d);
    if data.is_empty() || net.sizes.contains(&0) {
        return net;
    }

    let batch_size: usize = data.len().clamp(1, 256);
    let mut trainer = RigTrainer::new(&net, batch_size);
    let budget = if seconds.is_finite() { seconds.max(0.01) } else { 0.01 };
    let began = std::time::Instant::now();
    let (mut step, mut sum, mut told) = (0i32, 0.0f32, 0.0f32);
    loop {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            break;
        }
        let part = began.elapsed().as_secs_f32() / budget;
        if step > 0 && part >= 1.0 {
            break;
        }
        step += 1;
        sum += trainer.step(&mut net, data, &mut d, step, part.min(1.0));
        if step % 100 == 0 {
            let avg = sum / 100.0;
            if part > told + 0.05 {
                on_progress(part.clamp(0.0, 1.0), avg);
                told = part;
            }
            sum = 0.0;
        }
    }
    on_progress(1.0, sum / (step % 100).max(1) as f32);
    net
}

/// Mean local rotation error (degrees) of `net` across all present channels in `data`.
pub fn exam_rig_deg(net: &RigInstinct, data: &[RigPair]) -> f32 {
    if data.is_empty() {
        return 0.0;
    }
    let offsets = net.schema.channel_offsets();
    let (err_sum, count): (f32, usize) = data
        .par_iter()
        .map(|p| {
            let pred = net.answer(&p.x);
            let mut e = 0.0f32;
            let mut c = 0usize;
            for (ci, _) in net.schema.channels.iter().enumerate() {
                if !p.mask.get(ci).copied().unwrap_or(false) {
                    continue;
                }
                let off = offsets[ci];
                let q_pred = foreplay_motion::instinct::turn(&pred[off..off + 6]);
                let q_real = foreplay_motion::instinct::turn(&p.y[off..off + 6]);
                e += q_pred.angle_between(q_real).to_degrees();
                c += 1;
            }
            (e, c)
        })
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    if count == 0 { 0.0 } else { err_sum / count as f32 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_motion::instinct::bend;
    use foreplay_motion::own;

    // Scalar reference implementations used exclusively to verify exact gradient
    // and loss parity against the batched kernels.
    struct ScalarPass {
        v: Vec<Vec<f32>>,
        slope: Vec<Vec<f32>>,
    }

    fn scalar_forward(net: &Instinct, p: &Pair) -> ScalarPass {
        let mut v: Vec<Vec<f32>> =
            vec![(0..IN).map(|i| (p.x[i] - net.mean[i]) * net.scale[i]).collect()];
        let mut slope: Vec<Vec<f32>> = vec![];
        let last = net.layers.len() - 1;
        for (l, (w, b)) in net.layers.iter().enumerate() {
            let x = &v[l];
            let (mut o, mut s) = (Vec::with_capacity(b.len()), Vec::with_capacity(b.len()));
            for (row, b) in w.chunks_exact(x.len()).zip(b) {
                let z = row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + b;
                let (y, d) = if l == last { (z, 1.0) } else { bend(z) };
                o.push(y);
                s.push(d);
            }
            v.push(o);
            slope.push(s);
        }
        ScalarPass { v, slope }
    }

    fn scalar_accumulate(
        net: &Instinct,
        pass: ScalarPass,
        mut e: Vec<f32>,
        g: &mut [(Vec<f32>, Vec<f32>)],
    ) {
        let ScalarPass { v, slope } = pass;
        let last = net.layers.len() - 1;
        for l in (0..=last).rev() {
            let x = &v[l];
            let (w, _) = &net.layers[l];
            let mut next = vec![0.0; x.len()];
            for (r, s) in slope[l].iter().enumerate() {
                let d = e[r] * s;
                g[l].1[r] += d;
                let row = &w[r * x.len()..(r + 1) * x.len()];
                let grow = &mut g[l].0[r * x.len()..(r + 1) * x.len()];
                for i in 0..x.len() {
                    grow[i] += d * x[i];
                    next[i] += d * row[i];
                }
            }
            e = next;
        }
    }

    fn scalar_back(
        net: &Instinct,
        p: &Pair,
        previous: Option<&Pair>,
        g: &mut [(Vec<f32>, Vec<f32>)],
    ) -> f32 {
        let current = scalar_forward(net, p);
        let residual = |pass: &ScalarPass, row: &Pair, i: usize| pass.v[net.layers.len()][i] - row.y[i];
        let mut loss = 0.0;
        let mut grad = vec![0.0; OUT];
        for (i, d) in grad.iter_mut().enumerate() {
            let w = weight(i / 6) / OUT as f32;
            let r = residual(&current, p, i);
            loss += w * r * r;
            *d = 2.0 * w * r;
        }
        if let Some(prev) = previous {
            let before = scalar_forward(net, prev);
            let mut other = vec![0.0; OUT];
            for i in 0..OUT {
                let w = 0.5 * weight(i / 6) / OUT as f32;
                let delta = residual(&current, p, i) - residual(&before, prev, i);
                loss += w * delta * delta;
                other[i] = -2.0 * w * delta;
                grad[i] -= other[i];
            }
            scalar_accumulate(net, before, other, g);
        }
        scalar_accumulate(net, current, grad, g);
        loss
    }

    fn scalar_back_rig(
        net: &RigInstinct,
        offsets: &[usize],
        p: &RigPair,
        g: &mut [(Vec<f32>, Vec<f32>)],
    ) -> f32 {
        let in_dim = net.mean.len();
        let out_dim = net.schema.output_dim();
        let mut v: Vec<Vec<f32>> = vec![
            (0..in_dim)
                .map(|i| (p.x[i] - net.mean[i]) * net.scale[i])
                .collect(),
        ];
        let mut slope: Vec<Vec<f32>> = Vec::with_capacity(net.layers.len());
        let last = net.layers.len() - 1;
        for (l, (w, b)) in net.layers.iter().enumerate() {
            let x = &v[l];
            let (mut o, mut s) = (Vec::with_capacity(b.len()), Vec::with_capacity(b.len()));
            for (row, bias) in w.chunks_exact(x.len()).zip(b) {
                let z = row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + bias;
                let (y, d) = if l == last { (z, 1.0) } else { bend(z) };
                o.push(y);
                s.push(d);
            }
            v.push(o);
            slope.push(s);
        }
        let mut active_dims = 0usize;
        for (ci, ch) in net.schema.channels.iter().enumerate() {
            if p.mask.get(ci).copied().unwrap_or(false) {
                active_dims += ch.output_width();
            }
        }
        if active_dims == 0 {
            return 0.0;
        }
        let inv_n = 1.0 / active_dims as f32;
        let mut e = vec![0.0f32; out_dim];
        let mut loss = 0.0f32;
        for (ci, ch) in net.schema.channels.iter().enumerate() {
            if !p.mask.get(ci).copied().unwrap_or(false) {
                continue;
            }
            let off = offsets[ci];
            let width = ch.output_width();
            for k in 0..width {
                let i = off + k;
                let diff = v[last + 1][i] - p.y[i];
                let w = if k < 6 { 1.0 } else { 1.5 };
                loss += w * diff * diff * inv_n;
                e[i] = 2.0 * w * diff * inv_n;
            }
        }
        for l in (0..=last).rev() {
            let x = &v[l];
            let (w, _) = &net.layers[l];
            let mut next = vec![0.0f32; x.len()];
            for (r, s) in slope[l].iter().enumerate() {
                let d = e[r] * s;
                if d == 0.0 {
                    continue;
                }
                g[l].1[r] += d;
                let row = &w[r * x.len()..(r + 1) * x.len()];
                let grow = &mut g[l].0[r * x.len()..(r + 1) * x.len()];
                for i in 0..x.len() {
                    grow[i] += d * x[i];
                    next[i] += d * row[i];
                }
            }
            e = next;
        }
        loss
    }

    /// Learned from our own walks, it bends elbows better than a plain reach
    /// does on a run it never saw.
    #[test]
    fn it_learns_and_carries_over() {
        let sk = own::skeleton();
        let body = Body::human(&sk);
        let style = own::Style::default();
        let data: Vec<Pair> = [own::walk(&style), own::walk(&own::Style::confident()), own::run(&style, 2.8), own::run(&style, 4.5)].iter().flat_map(|c| pairs(&sk, c, 200)).collect();
        let net = learn(&data, &[48], 4.0, "own".into());
        let e = exam(&net, &sk, &body, &[&own::run(&style, 3.6)]);
        assert!(e[1][0] < 4.0 && e[1][0] < 0.7 * e[0][0], "{e:?}");
        assert_eq!(Instinct::from_bytes(&net.to_bytes()), Some(net));
    }

    #[test]
    fn temporal_links_stay_in_take_and_on_the_same_side() {
        let sk = own::skeleton();
        let clip = own::walk(&own::Style::default());
        let (data, links): (Vec<_>, Vec<_>) = (0..2).into_par_iter()
            .flat_map_iter(|_| sequence(&sk, &clip, clip.len())).unzip();
        for i in 0..data.len() {
            assert_eq!(links[i], i % (2 * clip.len()) >= 2);
            if i % 2 == 1 { assert_eq!(data[i - 1].x, mirror(&data[i].x)); }
        }
        assert!(sequence(&sk, &clip, 2).all(|(_, link)| !link));
    }

    /// The slopes it learns by are the real ones (verified on the batched kernel).
    #[test]
    fn slopes_match_small_steps() {
        let sk = own::skeleton();
        let data = pairs(&sk, &own::walk(&own::Style::default()), 10);
        let mut net = learn(&data, &[6], 0.05, String::new());
        let linked = vec![true; data.len()];
        let mut packed = PackedWeights::new(&net.sizes);
        packed.pack(&net.sizes, &net.layers);
        let mut scratch = BatchScratch::new(&net.sizes, 8);
        let mut grad = FlatGrads::new(&net.layers);
        process_core_chunk(
            &net,
            &packed,
            CoreChunk {
                data: &data,
                linked: &linked,
                indices: &[3],
                slot_base: 0,
            },
            &mut scratch,
            &mut grad,
        );
        let mut dump = FlatGrads::new(&net.layers);
        for (l, i) in [(0, 5), (0, 40), (1, 17)] {
            let old = net.layers[l].0[i];
            let mut at = |x: f32| {
                net.layers[l].0[i] = x;
                packed.pack(&net.sizes, &net.layers);
                dump.zero();
                process_core_chunk(
                    &net,
                    &packed,
                    CoreChunk {
                        data: &data,
                        linked: &linked,
                        indices: &[3],
                        slot_base: 0,
                    },
                    &mut scratch,
                    &mut dump,
                )
            };
            let slope = (at(old + 0.02) - at(old - 0.02)) / 0.04;
            at(old);
            let got = grad.layer_slices(l, net.layers[l].0.len(), net.layers[l].1.len()).0[i];
            assert!((slope - got).abs() < 2e-3 + 0.05 * slope.abs(), "{slope} {got}");
        }
    }

    /// Batched core and rig kernels match scalar reference gradients and losses
    /// across odd/tail widths, temporal links, and masked channels.
    #[test]
    fn batched_kernels_match_scalar_reference_gradients() {
        use foreplay_motion::rig_instinct::{RigChannel, RigClass};

        let sk = own::skeleton();
        let (data, linked): (Vec<_>, Vec<_>) =
            sequence(&sk, &own::walk(&own::Style::default()), 40).unzip();
        for hidden in [&[7usize][..], &[19, 13][..], &[48][..], &[][..]] {
            let mut d = Dice(0x1122_3344_5566_7788);
            let net = init_core_net(&data, hidden, String::new(), &mut d);
            let chunk: Vec<usize> = (0..31).map(|k| (k * 3) % data.len()).collect();
            let mut packed = PackedWeights::new(&net.sizes);
            packed.pack(&net.sizes, &net.layers);
            let mut scratch = BatchScratch::new(&net.sizes, chunk.len() + chunk.len().div_ceil(4));
            let mut batched_g = FlatGrads::new(&net.layers);
            let batched_loss = process_core_chunk(
                &net,
                &packed,
                CoreChunk {
                    data: &data,
                    linked: &linked,
                    indices: &chunk,
                    slot_base: 0,
                },
                &mut scratch,
                &mut batched_g,
            );

            let mut ref_g: Vec<_> = net
                .layers
                .iter()
                .map(|l| (vec![0.0f32; l.0.len()], vec![0.0f32; l.1.len()]))
                .collect();
            let mut ref_loss = 0.0f32;
            for (slot, &i) in chunk.iter().enumerate() {
                let prev = (slot % 4 == 0 && i >= 2 && linked.get(i) == Some(&true))
                    .then(|| &data[i - 2]);
                ref_loss += scalar_back(&net, &data[i], prev, &mut ref_g);
            }
            assert!(
                (batched_loss - ref_loss).abs() <= 1e-4 + 1e-5 * ref_loss.abs(),
                "core loss mismatch for hidden={hidden:?}: batched={batched_loss} ref={ref_loss}"
            );
            for (l, ref_layer) in ref_g.iter().enumerate() {
                let (gw, gb) =
                    batched_g.layer_slices(l, net.layers[l].0.len(), net.layers[l].1.len());
                for (a, b) in gw.iter().zip(&ref_layer.0) {
                    assert!(
                        (a - b).abs() <= 2e-4 + 1e-4 * b.abs(),
                        "core dW mismatch layer {l} hidden={hidden:?}: {a} vs {b}"
                    );
                }
                for (a, b) in gb.iter().zip(&ref_layer.1) {
                    assert!(
                        (a - b).abs() <= 2e-4 + 1e-4 * b.abs(),
                        "core db mismatch layer {l} hidden={hidden:?}: {a} vs {b}"
                    );
                }
            }
        }

        // Rig parity including odd in/out/hidden dims and all-false masks.
        let channels: Vec<RigChannel> = (0..5)
            .map(|i| {
                RigChannel::new(
                    &RigClass::Quadruped,
                    format!("b{i}"),
                    "root".into(),
                    i % 2 == 0,
                    [0.0; 3],
                    [0.0, 0.0, 0.0, 1.0],
                )
            })
            .collect();
        let schema = RigSchema::new(
            RigClass::Quadruped,
            "root".into(),
            1.0,
            vec!["t0".into(), "t1".into(), "t2".into()],
            channels,
        );
        let in_dim = schema.input_dim();
        let out_dim = schema.output_dim();
        let offsets = schema.channel_offsets();
        let spans: Vec<(usize, usize)> = schema
            .channels
            .iter()
            .zip(&offsets)
            .map(|(c, &o)| (o, c.output_width()))
            .collect();
        let mut rd = Dice(0xCAFE_BABE_0001_0002);
        let rig_data: Vec<RigPair> = (0..37)
            .map(|i| RigPair {
                x: (0..in_dim).map(|_| rd.next() * 2.0 - 1.0).collect(),
                y: (0..out_dim).map(|_| rd.next() * 2.0 - 1.0).collect(),
                mask: if i == 5 {
                    vec![false; schema.channels.len()]
                } else {
                    (0..schema.channels.len()).map(|c| (i + c) % 3 != 0).collect()
                },
            })
            .collect();
        for hidden in [&[11usize, 17][..], &[32][..], &[][..]] {
            let mut d = Dice(0x9988_7766_5544_3322);
            let net = init_rig_net(schema.clone(), &rig_data, hidden, String::new(), &mut d);
            let chunk: Vec<usize> = (0..29).collect();
            let mut packed = PackedWeights::new(&net.sizes);
            packed.pack(&net.sizes, &net.layers);
            let mut scratch = BatchScratch::new(&net.sizes, chunk.len());
            let mut batched_g = FlatGrads::new(&net.layers);
            let batched_loss =
                process_rig_chunk(&net, &packed, &spans, &rig_data, &chunk, &mut scratch, &mut batched_g);

            let mut ref_g: Vec<_> = net
                .layers
                .iter()
                .map(|l| (vec![0.0f32; l.0.len()], vec![0.0f32; l.1.len()]))
                .collect();
            let ref_loss: f32 = chunk
                .iter()
                .map(|&i| scalar_back_rig(&net, &offsets, &rig_data[i], &mut ref_g))
                .sum();
            assert!(
                (batched_loss - ref_loss).abs() <= 1e-4 + 1e-5 * ref_loss.abs(),
                "rig loss mismatch hidden={hidden:?}: {batched_loss} vs {ref_loss}"
            );
            for (l, ref_layer) in ref_g.iter().enumerate() {
                let (gw, gb) =
                    batched_g.layer_slices(l, net.layers[l].0.len(), net.layers[l].1.len());
                for (a, b) in gw.iter().zip(&ref_layer.0) {
                    assert!(
                        (a - b).abs() <= 2e-4 + 1e-4 * b.abs(),
                        "rig dW mismatch layer {l} hidden={hidden:?}: {a} vs {b}"
                    );
                }
                for (a, b) in gb.iter().zip(&ref_layer.1) {
                    assert!(
                        (a - b).abs() <= 2e-4 + 1e-4 * b.abs(),
                        "rig db mismatch layer {l} hidden={hidden:?}: {a} vs {b}"
                    );
                }
            }
        }
    }

    /// Empty clips, zero budgets/limits, and empty datasets never panic or produce NaNs.
    #[test]
    fn empty_clips_and_zero_limits_never_panic_or_nan() {
        let sk = own::skeleton();
        let body = Body::human(&sk);
        let empty = Clip {
            fps: 30.0,
            root: vec![],
            rot: vec![],
        };
        let walk = own::walk(&own::Style::default());

        // learn.rs:69 (empty clip `0 - 1` underflow) and n == 0
        assert!(looks(&sk, &empty, 5).iter().all(Vec::is_empty));
        assert!(looks(&sk, &empty, 0).iter().all(Vec::is_empty));
        assert!(looks(&sk, &walk, 0).iter().all(Vec::is_empty));
        assert_eq!(looks(&sk, &walk, 1)[0].len(), 1);

        // pairs / sequence on empty clip or most == 0
        assert!(pairs(&sk, &empty, 10).is_empty());
        assert!(pairs(&sk, &walk, 0).is_empty());
        assert_eq!(sequence(&sk, &empty, 10).count(), 0);
        assert_eq!(sequence(&sk, &walk, 0).count(), 0);

        // learn_sequence on empty data yields finite weights and unit scales
        let net = learn_sequence(&[], &[], &[8], 0.05, String::new(), None, |_, _| {});
        assert!(net.scale.iter().all(|s| s.is_finite() && *s > 0.0));
        assert!(net.layers.iter().all(|(w, b)| w.iter().all(|v| v.is_finite()) && b.iter().all(|v| v.is_finite())));

        // learn.rs:296 (`step_by(0)` panic on empty clip in exam / exam_deg)
        let e = exam(&net, &sk, &body, &[&empty]);
        assert_eq!(e, [[0.0; 3]; 2]);
        assert_eq!(exam_deg(&net, &sk, &[&empty]), 0.0);

        // fast_bend4 accuracy across extreme and normal domains vs exact bend
        for base in -100..=100 {
            let xs = [
                base as f32 * 0.5,
                base as f32 * 0.5 + 0.13,
                base as f32 * 0.5 + 0.27,
                base as f32 * 0.5 + 0.41,
            ];
            let (ys, ds) = fast_bend4(xs);
            for j in 0..4 {
                let (ry, rd) = bend(xs[j]);
                assert!(
                    (ys[j] - ry).abs() <= 1e-5 + 1e-5 * ry.abs(),
                    "fast_bend4 y mismatch at {}: {} vs {}",
                    xs[j],
                    ys[j],
                    ry
                );
                assert!(
                    (ds[j] - rd).abs() <= 1e-5 + 1e-5 * rd.abs(),
                    "fast_bend4 d mismatch at {}: {} vs {}",
                    xs[j],
                    ds[j],
                    rd
                );
            }
        }
    }

    #[test]
    #[ignore = "throughput benchmark comparing batched trainer vs scalar baseline"]
    fn bench_after_release() {
        use foreplay_motion::rig_instinct::{RigChannel, RigClass};
        use std::hint::black_box;

        let stats = |times: &mut Vec<f64>| -> (f64, f64, f64) {
            times.sort_by(f64::total_cmp);
            let min = times[0];
            let p50 = times[times.len() / 2];
            let p99 = times[(times.len() * 99) / 100];
            (min, p50, p99)
        };

        let sk = own::skeleton();
        let style = own::Style::default();
        let (data, linked): (Vec<_>, Vec<_>) = [
            own::walk(&style),
            own::walk(&own::Style::confident()),
            own::run(&style, 2.8),
            own::run(&style, 4.5),
        ]
        .iter()
        .flat_map(|c| sequence(&sk, c, 200))
        .unzip();

        let run_seq_ab = |hidden: &[usize], steps: usize, rounds: usize| {
            const BATCH: usize = 256;
            let n = data.len() as f32;
            let mut d_ref = Dice(0x9E37_79B9_7F4A_7C15);
            let mut net_ref = init_core_net(&data, hidden, String::new(), &mut d_ref);
            let mut d_opt = Dice(0x9E37_79B9_7F4A_7C15);
            let mut net_opt = init_core_net(&data, hidden, String::new(), &mut d_opt);

            let zero = |net: &Instinct| {
                net.layers
                    .iter()
                    .map(|l| (vec![0.0f32; l.0.len()], vec![0.0f32; l.1.len()]))
                    .collect::<Vec<_>>()
            };
            let (mut m1, mut m2) = (zero(&net_ref), zero(&net_ref));
            let mut trainer = CoreTrainer::new(&net_opt, BATCH);
            let (mut step_ref, mut step_opt) = (0i32, 0i32);
            let (mut loss_ref, mut loss_opt) = (0.0f32, 0.0f32);
            let mut t_before = Vec::with_capacity(rounds);
            let mut t_after = Vec::with_capacity(rounds);

            for r in 0..=rounds {
                let t0 = std::time::Instant::now();
                for _ in 0..steps {
                    let pick: Vec<usize> = (0..BATCH)
                        .map(|_| (d_ref.next() * n) as usize % data.len())
                        .collect();
                    let (g, loss) = pick
                        .par_chunks(BATCH / 8)
                        .map(|c| {
                            let mut g = zero(&net_ref);
                            let l: f32 = c
                                .iter()
                                .enumerate()
                                .map(|(slot, &i)| {
                                    let prev = (slot % 4 == 0
                                        && i >= 2
                                        && linked.get(i) == Some(&true))
                                    .then(|| &data[i - 2]);
                                    scalar_back(&net_ref, &data[i], prev, &mut g)
                                })
                                .sum();
                            (g, l)
                        })
                        .reduce(
                            || (zero(&net_ref), 0.0),
                            |mut a, b| {
                                for (x, y) in a.0.iter_mut().zip(&b.0) {
                                    x.0.iter_mut().zip(&y.0).for_each(|(p, q)| *p += q);
                                    x.1.iter_mut().zip(&y.1).for_each(|(p, q)| *p += q);
                                }
                                (a.0, a.1 + b.1)
                            },
                        );
                    step_ref += 1;
                    loss_ref = loss / BATCH as f32;
                    let part = (step_ref as f32 / (steps * (rounds + 1)) as f32).min(1.0);
                    let rate = 2e-3 * (0.5 + 0.5 * (part * std::f32::consts::PI).cos()) + 1e-5;
                    let (c1, c2) = (
                        1.0 - 0.9f32.powi(step_ref),
                        1.0 - 0.999f32.powi(step_ref),
                    );
                    let upd = |w: &mut [f32], g: &[f32], a: &mut [f32], b: &mut [f32], keep: f32| {
                        for i in 0..w.len() {
                            let g = g[i] / BATCH as f32;
                            a[i] = 0.9 * a[i] + 0.1 * g;
                            b[i] = 0.999 * b[i] + 0.001 * g * g;
                            w[i] -= rate * (a[i] / c1 / ((b[i] / c2).sqrt() + 1e-8) + keep * w[i]);
                        }
                    };
                    for l in 0..net_ref.layers.len() {
                        upd(&mut net_ref.layers[l].0, &g[l].0, &mut m1[l].0, &mut m2[l].0, 1e-3);
                        upd(&mut net_ref.layers[l].1, &g[l].1, &mut m1[l].1, &mut m2[l].1, 0.0);
                    }
                }
                let ms_b = t0.elapsed().as_secs_f64() * 1000.0;
                black_box(loss_ref);

                let t1 = std::time::Instant::now();
                for _ in 0..steps {
                    step_opt += 1;
                    let part = (step_opt as f32 / (steps * (rounds + 1)) as f32).min(1.0);
                    loss_opt = trainer.step(&mut net_opt, &data, &linked, &mut d_opt, step_opt, part);
                }
                let ms_a = t1.elapsed().as_secs_f64() * 1000.0;
                black_box(loss_opt);

                if r > 0 {
                    t_before.push(ms_b);
                    t_after.push(ms_a);
                }
            }
            black_box((&net_ref, &net_opt));
            let (b_min, b_p50, b_p99) = stats(&mut t_before);
            let (a_min, a_p50, a_p99) = stats(&mut t_after);
            eprintln!(
                "AB learn_sequence hidden={hidden:?} steps={steps}:\n  BEFORE min={b_min:.3}ms p50={b_p50:.3}ms p99={b_p99:.3}ms ({:.1} steps/s) loss={loss_ref:.6}\n  AFTER  min={a_min:.3}ms p50={a_p50:.3}ms p99={a_p99:.3}ms ({:.1} steps/s) loss={loss_opt:.6}\n  SPEEDUP min={:.2}x p50={:.2}x",
                steps as f64 / (b_p50 / 1000.0),
                steps as f64 / (a_p50 / 1000.0),
                b_min / a_min,
                b_p50 / a_p50,
            );
        };

        run_seq_ab(&[128, 128], 30, 9);
        run_seq_ab(&[48], 50, 9);

        let channels: Vec<RigChannel> = (0..16)
            .map(|i| {
                RigChannel::new(
                    &RigClass::Quadruped,
                    format!("bone_{i}"),
                    "root".into(),
                    i % 2 == 0,
                    [0.0; 3],
                    [0.0, 0.0, 0.0, 1.0],
                )
            })
            .collect();
        let schema = RigSchema::new(
            RigClass::Quadruped,
            "root".into(),
            1.0,
            (0..8).map(|i| format!("tip_{i}")).collect(),
            channels,
        );
        let in_dim = schema.input_dim();
        let out_dim = schema.output_dim();
        let offsets = schema.channel_offsets();
        let mut rd = Dice(0xBEEF_CAFE_1234_5678);
        let rig_data: Vec<RigPair> = (0..512)
            .map(|i| RigPair {
                x: (0..in_dim).map(|_| rd.next() * 2.0 - 1.0).collect(),
                y: (0..out_dim).map(|_| rd.next() * 2.0 - 1.0).collect(),
                mask: (0..schema.channels.len()).map(|c| (i + c) % 5 != 0).collect(),
            })
            .collect();

        let run_rig_ab = |hidden: &[usize], steps: usize, rounds: usize| {
            let n = rig_data.len() as f32;
            let batch_size = rig_data.len().clamp(1, 256);
            let chunk_size = (batch_size / 8).max(1);
            let mut d_ref = Dice(0xA5A5_5A5A_1234_5678);
            let mut net_ref = init_rig_net(schema.clone(), &rig_data, hidden, String::new(), &mut d_ref);
            let mut d_opt = Dice(0xA5A5_5A5A_1234_5678);
            let mut net_opt = init_rig_net(schema.clone(), &rig_data, hidden, String::new(), &mut d_opt);

            let zero = |net: &RigInstinct| {
                net.layers
                    .iter()
                    .map(|l| (vec![0.0f32; l.0.len()], vec![0.0f32; l.1.len()]))
                    .collect::<Vec<_>>()
            };
            let (mut m1, mut m2) = (zero(&net_ref), zero(&net_ref));
            let mut trainer = RigTrainer::new(&net_opt, batch_size);
            let (mut step_ref, mut step_opt) = (0i32, 0i32);
            let (mut loss_ref, mut loss_opt) = (0.0f32, 0.0f32);
            let mut t_before = Vec::with_capacity(rounds);
            let mut t_after = Vec::with_capacity(rounds);

            for r in 0..=rounds {
                let t0 = std::time::Instant::now();
                for _ in 0..steps {
                    let pick: Vec<usize> = (0..batch_size)
                        .map(|_| (d_ref.next() * n) as usize % rig_data.len())
                        .collect();
                    let (g, loss) = pick
                        .par_chunks(chunk_size)
                        .map(|c| {
                            let mut g = zero(&net_ref);
                            let l: f32 = c
                                .iter()
                                .map(|i| scalar_back_rig(&net_ref, &offsets, &rig_data[*i], &mut g))
                                .sum();
                            (g, l)
                        })
                        .reduce(
                            || (zero(&net_ref), 0.0),
                            |mut a, b| {
                                for (x, y) in a.0.iter_mut().zip(&b.0) {
                                    x.0.iter_mut().zip(&y.0).for_each(|(p, q)| *p += q);
                                    x.1.iter_mut().zip(&y.1).for_each(|(p, q)| *p += q);
                                }
                                (a.0, a.1 + b.1)
                            },
                        );
                    step_ref += 1;
                    loss_ref = loss / batch_size as f32;
                    let part = (step_ref as f32 / (steps * (rounds + 1)) as f32).min(1.0);
                    let rate = 2e-3 * (0.5 + 0.5 * (part * std::f32::consts::PI).cos()) + 1e-5;
                    let (c1, c2) = (
                        1.0 - 0.9f32.powi(step_ref),
                        1.0 - 0.999f32.powi(step_ref),
                    );
                    let denom = batch_size as f32;
                    let upd = |w: &mut [f32], g: &[f32], a: &mut [f32], b: &mut [f32], keep: f32| {
                        for i in 0..w.len() {
                            let gi = g[i] / denom;
                            a[i] = 0.9 * a[i] + 0.1 * gi;
                            b[i] = 0.999 * b[i] + 0.001 * gi * gi;
                            w[i] -= rate * (a[i] / c1 / ((b[i] / c2).sqrt() + 1e-8) + keep * w[i]);
                        }
                    };
                    for l in 0..net_ref.layers.len() {
                        upd(&mut net_ref.layers[l].0, &g[l].0, &mut m1[l].0, &mut m2[l].0, 1e-3);
                        upd(&mut net_ref.layers[l].1, &g[l].1, &mut m1[l].1, &mut m2[l].1, 0.0);
                    }
                }
                let ms_b = t0.elapsed().as_secs_f64() * 1000.0;
                black_box(loss_ref);

                let t1 = std::time::Instant::now();
                for _ in 0..steps {
                    step_opt += 1;
                    let part = (step_opt as f32 / (steps * (rounds + 1)) as f32).min(1.0);
                    loss_opt = trainer.step(&mut net_opt, &rig_data, &mut d_opt, step_opt, part);
                }
                let ms_a = t1.elapsed().as_secs_f64() * 1000.0;
                black_box(loss_opt);

                if r > 0 {
                    t_before.push(ms_b);
                    t_after.push(ms_a);
                }
            }
            black_box((&net_ref, &net_opt));
            let (b_min, b_p50, b_p99) = stats(&mut t_before);
            let (a_min, a_p50, a_p99) = stats(&mut t_after);
            eprintln!(
                "AB learn_rig_with_progress hidden={hidden:?} steps={steps}:\n  BEFORE min={b_min:.3}ms p50={b_p50:.3}ms p99={b_p99:.3}ms ({:.1} steps/s) loss={loss_ref:.6}\n  AFTER  min={a_min:.3}ms p50={a_p50:.3}ms p99={a_p99:.3}ms ({:.1} steps/s) loss={loss_opt:.6}\n  SPEEDUP min={:.2}x p50={:.2}x",
                steps as f64 / (b_p50 / 1000.0),
                steps as f64 / (a_p50 / 1000.0),
                b_min / a_min,
                b_p50 / a_p50,
            );
        };

        run_rig_ab(&[128, 128], 30, 9);
        run_rig_ab(&[64, 64], 50, 9);

        // Micro-profile with warmup + min-of-9 rounds + worker-count sweep
        {
            let mut d = Dice(0x9E37_79B9_7F4A_7C15);
            let mut net = init_core_net(&data, &[128, 128], String::new(), &mut d);
            let chunk: Vec<usize> = (0..32).map(|i| i % data.len()).collect();
            let mut scratch = BatchScratch::new(&net.sizes, 40);
            let mut grad = FlatGrads::new(&net.layers);
            let stride = scratch.stride;
            let m_len = 40usize;
            let m_pad8 = 40usize;
            let mut packed = PackedWeights::new(&net.sizes);
            packed.pack(&net.sizes, &net.layers);
            let (w1, b1) = &net.layers[1];
            let x = vec![0.1f32; 128 * stride];
            let mut y = vec![0.0f32; 128 * stride];
            let mut s = vec![0.0f32; 128 * stride];
            let mut dx = vec![0.0f32; 128 * stride];
            let mut dw = vec![0.0f32; 128 * 128];
            let mut d_t = vec![0.0f32; stride * 128];
            let mut x_t = vec![0.0f32; stride * 128];

            fn measure_us(mut f: impl FnMut()) -> f64 {
                for _ in 0..20 { f(); }
                let mut v = Vec::with_capacity(9);
                for _ in 0..9 {
                    let t0 = std::time::Instant::now();
                    for _ in 0..20 { f(); }
                    v.push(t0.elapsed().as_secs_f64() * 1e6 / 20.0);
                }
                v.sort_by(f64::total_cmp);
                v[0]
            }

            let pack_us = measure_us(|| {
                packed.pack(&net.sizes, &net.layers);
                black_box(&packed.data);
            });
            let (wt1, op1) = packed.layer(1, 128);
            let dims = LayerDims {
                in_dim: 128,
                out_dim: 128,
                stride,
                m_len,
                m_pad8,
            };
            let fwd_us = measure_us(|| {
                forward_layer_batched(wt1, op1, b1, &x, &mut y, Some(&mut s), dims);
                black_box(&y);
            });
            let fwd_lin_us = measure_us(|| {
                forward_layer_batched(wt1, op1, b1, &x, &mut y, None, dims);
                black_box(&y);
            });
            let dw_us = measure_us(|| {
                accumulate_dw_batched(&y, &x, &mut d_t, &mut x_t, &mut dw, dims);
                black_box(&dw);
            });
            let dx_us = measure_us(|| {
                backward_dx_batched(w1, &y, &mut dx, 128, 128, stride, m_pad8);
                black_box(&dx);
            });
            let chunk_us = measure_us(|| {
                grad.zero();
                black_box(process_core_chunk(
                    &net,
                    &packed,
                    CoreChunk {
                        data: &data,
                        linked: &linked,
                        indices: &chunk,
                        slot_base: 0,
                    },
                    &mut scratch,
                    &mut grad,
                ));
            });
            let mut m1: Vec<_> = net.layers.iter().map(|l| (vec![0.0f32; l.0.len()], vec![0.0f32; l.1.len()])).collect();
            let mut m2 = m1.clone();
            let adam_us = measure_us(|| {
                adam_step_flat(
                    &mut net.layers,
                    &grad,
                    &mut m1,
                    &mut m2,
                    AdamStep {
                        batch_size: 256,
                        rate: 1e-3,
                        c1: 0.1,
                        c2: 0.001,
                    },
                );
                black_box(&net.layers[1].0[0]);
            });
            let mut ref_g: Vec<_> = net.layers.iter().map(|l| (vec![0.0f32; l.0.len()], vec![0.0f32; l.1.len()])).collect();
            let scalar_us = measure_us(|| {
                for l in &mut ref_g { l.0.fill(0.0); l.1.fill(0.0); }
                let mut acc = 0.0f32;
                for (slot, &i) in chunk.iter().enumerate() {
                    let prev = (slot % 4 == 0 && i >= 2 && linked.get(i) == Some(&true)).then(|| &data[i - 2]);
                    acc += scalar_back(&net, &data[i], prev, &mut ref_g);
                }
                black_box(acc);
            });
            eprintln!(
                "PROFILE(min) [128,128] 1-chunk: scalar={scalar_us:.1}us batched={chunk_us:.1}us ({:.2}x) | pack={pack_us:.1}us adam={adam_us:.1}us | L1: fwd+bend={fwd_us:.1}us fwd_lin={fwd_lin_us:.1}us dW={dw_us:.1}us dX={dx_us:.1}us",
                scalar_us / chunk_us
            );
        }
    }
}
