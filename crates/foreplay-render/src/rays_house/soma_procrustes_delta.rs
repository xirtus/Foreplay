// SPDX-License-Identifier: MPL-2.0
//! Gauge-Invariant Centered Scaled Orthogonal Procrustes + Cayley Retraction (`proof_d`)
//! (`foreplay-render::rays_house::soma_procrustes_delta`, `MPL-2.0`, zero `unsafe`).
//!
//! Compresses frame-to-frame [`TemporalMemory8Ch`] deltas (`32 B/px` = `253.125 MiB` @ 4K) by
//! factoring out a shared per-frame/region centered scaled orthogonal gauge
//! `y_hat = mu_dst + alpha * R * (x - mu_src)` with `R in SO(8)` ([`ProcrustesGauge8`], `208 B`),
//! then packing each `8 px x 8 ch = 64`-float residual tile into a `44 B`
//! [`ProcrustesDeltaTile44`]:
//! - **`even_q4`**: 32 even-indexed residual coefficients quantized to 4-bit (`16 B`).
//! - **`odd_q2`**: 32 odd-indexed residual coefficients quantized to 2-bit (`8 B`).
//! - **`group_min_scale_f16`**: `(f16 min, f16 scale)` for even (Q4) and odd (Q2) groups (`8 B`).
//! - **`anchor_vals_f16` / `anchor_idx`**: 4 unquantized `f16` outlier anchor sinks (`8 + 4 B`).
//!
//! Memory footprint: **`44 B / 8 px = 5.5 B/px` = `43.51 MiB` @ 4K (`5.82x` smaller than
//! `32 B/px` raw, `-15.4%` vs `FWHT-64` `52 B`!)**.

#![forbid(unsafe_code)]

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};

use crate::rays_house::denoiser::TemporalMemory8Ch;
use crate::rays_house::soma_fwht_kivi::{
    ANCHOR_INDEX_UNUSED, ANCHOR_SINK_COUNT, F16_MAX_FINITE, FWHT_TILE_DIM, TEMPORAL_CHANNELS,
    TEMPORAL_TILE_PIXELS, fwht64_inplace, pack_f16x2, unpack_f16x2,
};

/// Exact byte size of [`ProcrustesGauge8`] (`128 + 32 + 32 + 16 = 208 B`).
pub const PROCRUSTES_GAUGE8_BYTES: usize = 208;
/// Exact byte size of [`ProcrustesDeltaTile44`] (`16 + 8 + 8 + 8 + 4 = 44 B`).
pub const PROCRUSTES_DELTA_TILE44_BYTES: usize = 44;
/// Number of even- or odd-indexed residual coefficients per `64`-element tile.
pub const PROCRUSTES_HALF_DIM: usize = FWHT_TILE_DIM / 2;

const MAX_JACOBI_SWEEPS: usize = 64;
const IRLS_ITERS: usize = 2;
const MAX_DISPATCH_TILES: usize = 65_535;
const MIN_POOLED_TILES: u64 = 4;

/// Replace non-finite scalars with `0.0` and clamp finite values to `[-F16_MAX_FINITE, F16_MAX_FINITE]`.
#[inline]
#[must_use]
fn clamp_f16_finite(val: f32) -> f32 {
    if val.is_finite() {
        val.clamp(-F16_MAX_FINITE, F16_MAX_FINITE)
    } else {
        0.0
    }
}

/// Replace non-finite `f32` values with `0.0`.
#[inline]
#[must_use]
fn sanitize_f32(val: f32) -> f32 {
    if val.is_finite() { val } else { 0.0 }
}

/// Centered scaled orthogonal gauge `y_hat = mu_dst + alpha * R * (x - mu_src)` (`208 B`).
///
/// Layout (zero padding, `align(4)`, 16-byte-friendly for WGSL `var<uniform>`):
/// - `r_f16: [u32; 32]` (`128 B`): row-major `8x8` orthogonal matrix `R in SO(8)` packed `f16x2`.
/// - `mu_src: [f32; 8]` (`32 B`): source centroid.
/// - `mu_dst: [f32; 8]` (`32 B`): destination centroid.
/// - `alpha_meta: [f32; 4]` (`16 B`): `[alpha, std_ratio, 0.0, 0.0]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ProcrustesGauge8 {
    pub r_f16: [u32; 32],
    pub mu_src: [f32; TEMPORAL_CHANNELS],
    pub mu_dst: [f32; TEMPORAL_CHANNELS],
    pub alpha_meta: [f32; 4],
}

const _: () = assert!(size_of::<ProcrustesGauge8>() == PROCRUSTES_GAUGE8_BYTES);

impl Default for ProcrustesGauge8 {
    fn default() -> Self {
        Self::identity()
    }
}

impl ProcrustesGauge8 {
    /// Identity gauge (`R = I_8`, `mu_src = mu_dst = 0`, `alpha = 1.0`, `std_ratio = 1.0`).
    #[must_use]
    pub fn identity() -> Self {
        let mut r = [[0.0_f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS];
        for (i, row) in r.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        Self {
            r_f16: pack_mat8_f16(&r),
            mu_src: [0.0; TEMPORAL_CHANNELS],
            mu_dst: [0.0; TEMPORAL_CHANNELS],
            alpha_meta: [1.0, 1.0, 0.0, 0.0],
        }
    }

    /// Unpack the stored `f16x2` rotation matrix `R` into `f64` precision.
    #[must_use]
    pub fn unpack_rotation_f64(&self) -> [[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS] {
        unpack_mat8_f16(&self.r_f16)
    }

    /// Unpack the stored `f16x2` rotation matrix `R` into `f32` precision.
    #[must_use]
    pub fn unpack_rotation_f32(&self) -> [[f32; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS] {
        let r64 = self.unpack_rotation_f64();
        let mut out = [[0.0_f32; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS];
        for i in 0..TEMPORAL_CHANNELS {
            for j in 0..TEMPORAL_CHANNELS {
                out[i][j] = r64[i][j] as f32;
            }
        }
        out
    }

    /// Scale parameter `alpha`.
    #[inline]
    #[must_use]
    pub fn alpha(&self) -> f32 {
        self.alpha_meta[0]
    }

    /// Residual-to-raw-delta standard deviation ratio `std_ratio`.
    #[inline]
    #[must_use]
    pub fn std_ratio(&self) -> f32 {
        self.alpha_meta[1]
    }

    /// Apply the gauge prediction `mu_dst + alpha * R * (x - mu_src)` to a single 8-ch sample.
    #[inline]
    #[must_use]
    pub fn predict_sample(&self, src: &[f32; TEMPORAL_CHANNELS]) -> [f32; TEMPORAL_CHANNELS] {
        let r = self.unpack_rotation_f32();
        let alpha = sanitize_f32(self.alpha_meta[0]);
        let mut xc = [0.0_f32; TEMPORAL_CHANNELS];
        for k in 0..TEMPORAL_CHANNELS {
            xc[k] = sanitize_f32(src[k]) - sanitize_f32(self.mu_src[k]);
        }
        let mut out = [0.0_f32; TEMPORAL_CHANNELS];
        for row in 0..TEMPORAL_CHANNELS {
            let mut acc = 0.0_f32;
            for col in 0..TEMPORAL_CHANNELS {
                acc += r[row][col] * xc[col];
            }
            out[row] = sanitize_f32(self.mu_dst[row]) + alpha * acc;
        }
        out
    }
}

/// GPU-ready `44 B` Procrustes residual delta tile covering `8 px x 8 ch = 64 floats` (`5.5 B/px`).
///
/// Layout (zero padding, `align(4)`):
/// - `even_q4: [u32; 4]` (`16 B`): 32 even-indexed residual codes (`4-bit`, 8 codes per `u32`).
/// - `odd_q2: [u32; 2]` (`8 B`): 32 odd-indexed residual codes (`2-bit`, 16 codes per `u32`).
/// - `group_min_scale_f16: [u32; 2]` (`8 B`): `[even (min, scale), odd (min, scale)]` in `f16x2`.
/// - `anchor_vals_f16: [u32; 2]` (`8 B`): 4 unquantized `f16` residual outlier anchor values.
/// - `anchor_idx: u32` (`4 B`): 4 packed byte indices (`0..63`, or `0xFF` when unused).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ProcrustesDeltaTile44 {
    pub even_q4: [u32; 4],
    pub odd_q2: [u32; 2],
    pub group_min_scale_f16: [u32; 2],
    pub anchor_vals_f16: [u32; 2],
    pub anchor_idx: u32,
}

const _: () = assert!(size_of::<ProcrustesDeltaTile44>() == PROCRUSTES_DELTA_TILE44_BYTES);

impl ProcrustesDeltaTile44 {
    /// Bytes stored per [`TemporalMemory8Ch`] pixel (`44 / 8 = 5.5`).
    pub const BYTES_PER_PIXEL: f32 =
        (PROCRUSTES_DELTA_TILE44_BYTES as f32) / (TEMPORAL_TILE_PIXELS as f32);
}

/// Compute `(uncompressed_bytes, compressed_bytes)` for a `width x height` [`TemporalMemory8Ch`]
/// surface compressed with [`ProcrustesDeltaTile44`].
#[must_use]
pub const fn procrustes_4k_bytes(w: u32, h: u32) -> (u64, u64) {
    let px = (w as u64) * (h as u64);
    let tiles = px.div_ceil(TEMPORAL_TILE_PIXELS as u64);
    (
        px * (size_of::<TemporalMemory8Ch>() as u64),
        tiles * (PROCRUSTES_DELTA_TILE44_BYTES as u64),
    )
}

#[inline]
fn pack_mat8_f16(m: &[[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS]) -> [u32; 32] {
    let mut packed = [0u32; 32];
    for (row, r_vals) in m.iter().enumerate() {
        for pair in 0..4 {
            let c0 = pair * 2;
            packed[row * 4 + pair] = pack_f16x2(r_vals[c0] as f32, r_vals[c0 + 1] as f32);
        }
    }
    packed
}

#[inline]
fn unpack_mat8_f16(packed: &[u32; 32]) -> [[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS] {
    let mut m = [[0.0_f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS];
    for (row, r_vals) in m.iter_mut().enumerate() {
        for pair in 0..4 {
            let (a, b) = unpack_f16x2(packed[row * 4 + pair]);
            let c0 = pair * 2;
            r_vals[c0] = f64::from(sanitize_f32(a));
            r_vals[c0 + 1] = f64::from(sanitize_f32(b));
        }
    }
    m
}

#[inline]
fn mat8_identity() -> [[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS] {
    let mut m = [[0.0_f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

#[inline]
fn mat8_mul(
    a: &[[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS],
    b: &[[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS],
) -> [[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS] {
    let mut out = [[0.0_f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS];
    for i in 0..TEMPORAL_CHANNELS {
        for k in 0..TEMPORAL_CHANNELS {
            let aik = a[i][k];
            for j in 0..TEMPORAL_CHANNELS {
                out[i][j] += aik * b[k][j];
            }
        }
    }
    out
}

#[inline]
fn mat8_mul_transpose_rhs(
    a: &[[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS],
    b: &[[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS],
) -> [[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS] {
    let mut out = [[0.0_f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS];
    for i in 0..TEMPORAL_CHANNELS {
        for j in 0..TEMPORAL_CHANNELS {
            let mut acc = 0.0_f64;
            for k in 0..TEMPORAL_CHANNELS {
                acc += a[i][k] * b[j][k];
            }
            out[i][j] = acc;
        }
    }
    out
}

#[inline]
fn mat8_transpose_mul_self(
    a: &[[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS],
) -> [[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS] {
    let mut out = [[0.0_f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS];
    for i in 0..TEMPORAL_CHANNELS {
        for j in 0..TEMPORAL_CHANNELS {
            let mut acc = 0.0_f64;
            for k in 0..TEMPORAL_CHANNELS {
                acc += a[k][i] * a[k][j];
            }
            out[i][j] = acc;
        }
    }
    out
}

/// Exact `8x8` determinant via Gaussian elimination with partial pivoting (`f64`).
fn mat8_det(src: &[[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS]) -> f64 {
    let mut a = *src;
    let mut sign = 1.0_f64;
    for col in 0..TEMPORAL_CHANNELS {
        let mut pivot_row = col;
        let mut best_abs = a[col][col].abs();
        for (row, r_vals) in a.iter().enumerate().skip(col + 1) {
            let v = r_vals[col].abs();
            if v > best_abs {
                best_abs = v;
                pivot_row = row;
            }
        }
        if best_abs <= 1e-18 || !best_abs.is_finite() {
            return 0.0;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            sign = -sign;
        }
        let diag = a[col][col];
        for row in (col + 1)..TEMPORAL_CHANNELS {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..TEMPORAL_CHANNELS {
                a[row][k] -= factor * a[col][k];
            }
        }
    }
    let mut det = sign;
    for (i, row) in a.iter().enumerate() {
        det *= row[i];
    }
    det
}

/// Compute `||R^T R - I||_inf` (maximum absolute entrywise orthogonality error).
#[must_use]
pub fn ortho_err_inf(r: &[[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS]) -> f64 {
    let rt_r = mat8_transpose_mul_self(r);
    let mut max_err = 0.0_f64;
    for (i, row) in rt_r.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            let target = if i == j { 1.0 } else { 0.0 };
            let err = (val - target).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    max_err
}

/// Compute `||R^T R - I||_F` (Frobenius orthogonality error).
#[must_use]
pub fn ortho_err_fro(r: &[[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS]) -> f64 {
    let rt_r = mat8_transpose_mul_self(r);
    let mut sum_sq = 0.0_f64;
    for (i, row) in rt_r.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            let target = if i == j { 1.0 } else { 0.0 };
            let d = val - target;
            sum_sq += d * d;
        }
    }
    sum_sq.sqrt()
}

/// One-sided Hestenes Jacobi SVD polar factor `R in SO(8)` maximizing `tr(R^T M)`.
fn polar_so8_from_cross_cov(
    m: &[[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS],
) -> [[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS] {
    let mut w = *m;
    let mut v = mat8_identity();

    for _sweep in 0..MAX_JACOBI_SWEEPS {
        let mut converged = true;
        for p in 0..TEMPORAL_CHANNELS {
            for q in (p + 1)..TEMPORAL_CHANNELS {
                let mut app = 0.0_f64;
                let mut aqq = 0.0_f64;
                let mut apq = 0.0_f64;
                for row in &w {
                    let wp = row[p];
                    let wq = row[q];
                    app += wp * wp;
                    aqq += wq * wq;
                    apq += wp * wq;
                }
                let denom = (app * aqq).sqrt();
                if denom <= 1e-30 || apq.abs() <= 1e-13 * denom {
                    continue;
                }
                converged = false;
                let zeta = (aqq - app) / (2.0 * apq);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                } else {
                    -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for row in &mut w {
                    let wp = row[p];
                    let wq = row[q];
                    row[p] = c * wp - s * wq;
                    row[q] = s * wp + c * wq;
                }
                for row in &mut v {
                    let vp = row[p];
                    let vq = row[q];
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    // Collect singular values and sort columns descending so the last column is the smallest.
    let mut order = [0usize; TEMPORAL_CHANNELS];
    let mut sigmas = [0.0_f64; TEMPORAL_CHANNELS];
    for j in 0..TEMPORAL_CHANNELS {
        order[j] = j;
        let mut sq = 0.0_f64;
        for row in &w {
            sq += row[j] * row[j];
        }
        sigmas[j] = sq.sqrt();
    }
    for i in 0..TEMPORAL_CHANNELS {
        let mut best = i;
        for j in (i + 1)..TEMPORAL_CHANNELS {
            if sigmas[order[j]] > sigmas[order[best]] {
                best = j;
            }
        }
        order.swap(i, best);
    }

    // Build orthonormal U from normalized columns of W, completing any rank-deficient columns
    // via modified Gram-Schmidt against the canonical basis.
    let mut u = [[0.0_f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS];
    let mut v_sorted = [[0.0_f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS];
    let max_sigma = order.iter().map(|&idx| sigmas[idx]).fold(0.0_f64, f64::max);
    let sigma_floor = (max_sigma * 1e-11).max(1e-15);

    let mut valid_count = 0usize;
    for k in 0..TEMPORAL_CHANNELS {
        let src_col = order[k];
        for row in 0..TEMPORAL_CHANNELS {
            v_sorted[row][k] = v[row][src_col];
        }
        let s = sigmas[src_col];
        if s > sigma_floor {
            for row in 0..TEMPORAL_CHANNELS {
                u[row][k] = w[row][src_col] / s;
            }
            valid_count = k + 1;
        }
    }

    // Complete missing columns of U (when cross-covariance is rank-deficient).
    for k in valid_count..TEMPORAL_CHANNELS {
        let mut best_norm = -1.0_f64;
        let mut best_vec = [0.0_f64; TEMPORAL_CHANNELS];
        for basis in 0..TEMPORAL_CHANNELS {
            let mut cand = [0.0_f64; TEMPORAL_CHANNELS];
            cand[basis] = 1.0;
            for prev in 0..k {
                let mut dot = 0.0_f64;
                for row in 0..TEMPORAL_CHANNELS {
                    dot += cand[row] * u[row][prev];
                }
                for row in 0..TEMPORAL_CHANNELS {
                    cand[row] -= dot * u[row][prev];
                }
            }
            let norm = cand.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > best_norm {
                best_norm = norm;
                best_vec = cand;
            }
        }
        let inv = if best_norm > 1e-15 {
            1.0 / best_norm
        } else {
            1.0
        };
        for row in 0..TEMPORAL_CHANNELS {
            u[row][k] = best_vec[row] * inv;
        }
    }

    let mut r = mat8_mul_transpose_rhs(&u, &v_sorted);
    if mat8_det(&r) < 0.0 {
        for row in &mut u {
            row[TEMPORAL_CHANNELS - 1] = -row[TEMPORAL_CHANNELS - 1];
        }
        r = mat8_mul_transpose_rhs(&u, &v_sorted);
    }

    // Two Newton-Schulz polar polish steps keep ||R^T R - I||_inf ~ 1e-15 before f16 packing.
    reproject_polar_f64(&mut r);
    r
}

/// Fast Newton-Schulz polar re-projection `R <- 0.5 * R * (3I - R^T R)` in `f64`.
fn reproject_polar_f64(r: &mut [[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS]) {
    for _ in 0..4 {
        if ortho_err_fro(r) < 1e-12 {
            break;
        }
        let rt_r = mat8_transpose_mul_self(r);
        let mut factor = [[0.0_f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS];
        for (i, row) in factor.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = if i == j {
                    0.5 * (3.0 - rt_r[i][j])
                } else {
                    -0.5 * rt_r[i][j]
                };
            }
        }
        *r = mat8_mul(r, &factor);
    }
}

/// Weighted fit helper returning `(mu_src, mu_dst, R_so8, alpha)`.
fn fit_weighted_procrustes(
    src: &[[f32; TEMPORAL_CHANNELS]],
    dst: &[[f32; TEMPORAL_CHANNELS]],
    weights: &[f64],
) -> (
    [f64; TEMPORAL_CHANNELS],
    [f64; TEMPORAL_CHANNELS],
    [[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS],
    f64,
) {
    let n = src.len().min(dst.len()).min(weights.len());
    let mut w_sum = 0.0_f64;
    let mut mu_src = [0.0_f64; TEMPORAL_CHANNELS];
    let mut mu_dst = [0.0_f64; TEMPORAL_CHANNELS];
    for i in 0..n {
        let w = weights[i].max(0.0);
        if w == 0.0 {
            continue;
        }
        w_sum += w;
        for c in 0..TEMPORAL_CHANNELS {
            mu_src[c] += w * f64::from(sanitize_f32(src[i][c]));
            mu_dst[c] += w * f64::from(sanitize_f32(dst[i][c]));
        }
    }
    if w_sum <= 1e-18 {
        return (mu_src, mu_dst, mat8_identity(), 1.0);
    }
    let inv_w = 1.0 / w_sum;
    for c in 0..TEMPORAL_CHANNELS {
        mu_src[c] *= inv_w;
        mu_dst[c] *= inv_w;
    }

    let mut m = [[0.0_f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS];
    let mut var_src = 0.0_f64;
    for i in 0..n {
        let w = weights[i].max(0.0);
        if w == 0.0 {
            continue;
        }
        let mut xc = [0.0_f64; TEMPORAL_CHANNELS];
        let mut yc = [0.0_f64; TEMPORAL_CHANNELS];
        for c in 0..TEMPORAL_CHANNELS {
            xc[c] = f64::from(sanitize_f32(src[i][c])) - mu_src[c];
            yc[c] = f64::from(sanitize_f32(dst[i][c])) - mu_dst[c];
            var_src += w * xc[c] * xc[c];
        }
        for row in 0..TEMPORAL_CHANNELS {
            let wyr = w * yc[row];
            for col in 0..TEMPORAL_CHANNELS {
                m[row][col] += wyr * xc[col];
            }
        }
    }

    let r = polar_so8_from_cross_cov(&m);
    let alpha = if var_src > 1e-18 {
        let mut numer = 0.0_f64;
        for row in 0..TEMPORAL_CHANNELS {
            for col in 0..TEMPORAL_CHANNELS {
                numer += r[row][col] * m[row][col];
            }
        }
        (numer / var_src).clamp(0.0, f64::from(F16_MAX_FINITE))
    } else {
        1.0
    };
    (mu_src, mu_dst, r, alpha)
}

/// Fit a centered scaled orthogonal Procrustes gauge `R in SO(8), alpha >= 0` mapping `src -> dst`
/// with Huber IRLS outlier resistance, and report `(gauge, std_ratio)`.
///
/// `std_ratio` compares the RMS residual error of the fitted gauge (over all samples, including
/// outliers) against the centered RMS standard deviation of the raw delta `dst - src`.
#[must_use]
pub fn fit_procrustes_gauge8(
    src: &[[f32; TEMPORAL_CHANNELS]],
    dst: &[[f32; TEMPORAL_CHANNELS]],
) -> (ProcrustesGauge8, f32) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return (ProcrustesGauge8::identity(), 1.0);
    }

    let mut weights = vec![1.0_f64; n];
    let mut best = fit_weighted_procrustes(&src[..n], &dst[..n], &weights);

    // Light Huber IRLS refinement prevents sparse firefly outliers from skewing the global gauge.
    if n >= 16 {
        let mut norms = vec![0.0_f64; n];
        for _iter in 0..IRLS_ITERS {
            let (ref mu_src, ref mu_dst, ref r, alpha) = best;
            for i in 0..n {
                let mut err_sq = 0.0_f64;
                for row in 0..TEMPORAL_CHANNELS {
                    let mut pred = mu_dst[row];
                    let mut rx = 0.0_f64;
                    for col in 0..TEMPORAL_CHANNELS {
                        rx += r[row][col] * (f64::from(sanitize_f32(src[i][col])) - mu_src[col]);
                    }
                    pred += alpha * rx;
                    let d = f64::from(sanitize_f32(dst[i][row])) - pred;
                    err_sq += d * d;
                }
                norms[i] = err_sq.sqrt();
            }
            let mut sorted = norms.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let median = sorted[sorted.len() / 2];
            let cutoff = (2.5 * median).max(1e-6);
            for i in 0..n {
                let e = norms[i];
                weights[i] = if e <= cutoff { 1.0 } else { cutoff / e };
            }
            best = fit_weighted_procrustes(&src[..n], &dst[..n], &weights);
        }
    }

    let (mu_src64, mu_dst64, r64, alpha64) = best;
    let mut gauge = ProcrustesGauge8 {
        r_f16: pack_mat8_f16(&r64),
        mu_src: [0.0; TEMPORAL_CHANNELS],
        mu_dst: [0.0; TEMPORAL_CHANNELS],
        alpha_meta: [sanitize_f32(alpha64 as f32), 1.0, 0.0, 0.0],
    };
    for c in 0..TEMPORAL_CHANNELS {
        gauge.mu_src[c] = sanitize_f32(mu_src64[c] as f32);
        gauge.mu_dst[c] = sanitize_f32(mu_dst64[c] as f32);
    }

    // Measure honest residual std_ratio over ALL samples (including outliers) using the packed gauge.
    let mut raw_mean = [0.0_f64; TEMPORAL_CHANNELS];
    let mut res_sq = 0.0_f64;
    for i in 0..n {
        let pred = gauge.predict_sample(&src[i]);
        for c in 0..TEMPORAL_CHANNELS {
            let s = f64::from(sanitize_f32(src[i][c]));
            let d = f64::from(sanitize_f32(dst[i][c]));
            raw_mean[c] += d - s;
            let e = d - f64::from(sanitize_f32(pred[c]));
            res_sq += e * e;
        }
    }
    let inv_n = 1.0 / (n as f64);
    for slot in &mut raw_mean {
        *slot *= inv_n;
    }
    let mut raw_sq = 0.0_f64;
    for i in 0..n {
        for c in 0..TEMPORAL_CHANNELS {
            let raw = f64::from(sanitize_f32(dst[i][c])) - f64::from(sanitize_f32(src[i][c]));
            let centered = raw - raw_mean[c];
            raw_sq += centered * centered;
        }
    }
    let count_f = (n * TEMPORAL_CHANNELS) as f64;
    let res_std = (res_sq / count_f).sqrt();
    let raw_std = (raw_sq / count_f).sqrt();
    let std_ratio = if raw_std > 1e-12 {
        (res_std / raw_std) as f32
    } else if res_std <= 1e-12 {
        0.0
    } else {
        1.0
    };
    let std_ratio = sanitize_f32(std_ratio);
    gauge.alpha_meta[1] = std_ratio;
    (gauge, std_ratio)
}

/// Solve `A X = B` for `8x8` matrices using Gauss-Jordan elimination with partial pivoting (`f64`).
fn solve_gauss_jordan_8x8(
    a_in: &[[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS],
    b_in: &[[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS],
) -> Option<[[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS]> {
    let mut aug = [[0.0_f64; TEMPORAL_CHANNELS * 2]; TEMPORAL_CHANNELS];
    for i in 0..TEMPORAL_CHANNELS {
        aug[i][..TEMPORAL_CHANNELS].copy_from_slice(&a_in[i]);
        aug[i][TEMPORAL_CHANNELS..].copy_from_slice(&b_in[i]);
    }

    for col in 0..TEMPORAL_CHANNELS {
        let mut pivot_row = col;
        let mut best_abs = aug[col][col].abs();
        for (row, r_vals) in aug.iter().enumerate().skip(col + 1) {
            let v = r_vals[col].abs();
            if v > best_abs {
                best_abs = v;
                pivot_row = row;
            }
        }
        if best_abs <= 1e-15 || !best_abs.is_finite() {
            return None;
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }
        let inv_diag = 1.0 / aug[col][col];
        for slot in &mut aug[col] {
            *slot *= inv_diag;
        }
        for row in 0..TEMPORAL_CHANNELS {
            if row == col {
                continue;
            }
            let factor = aug[row][col];
            if factor == 0.0 {
                continue;
            }
            for k in col..(TEMPORAL_CHANNELS * 2) {
                aug[row][k] -= factor * aug[col][k];
            }
        }
    }

    let mut x = [[0.0_f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS];
    for i in 0..TEMPORAL_CHANNELS {
        x[i].copy_from_slice(&aug[i][TEMPORAL_CHANNELS..]);
    }
    Some(x)
}

/// Apply one Cayley retraction step `R <- (I - eta * S)^-1 * (I + eta * S) * R` on `SO(8)`.
///
/// Symmetrizes `skew_s` to exact skew-symmetry, solves `(I - eta * S)` with exact `8x8`
/// Gauss-Jordan elimination, applies Newton-Schulz polar polish before `f16x2` packing to
/// eliminate cumulative `f16` rounding drift over arbitrary step counts.
pub fn cayley_step_gauge8(
    gauge: &mut ProcrustesGauge8,
    skew_s: &[[f32; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS],
    eta: f32,
) {
    let eta64 = f64::from(sanitize_f32(eta));
    if eta64 == 0.0 {
        return;
    }

    let r_old = gauge.unpack_rotation_f64();
    let mut lhs = mat8_identity();
    let mut rhs = mat8_identity();
    for i in 0..TEMPORAL_CHANNELS {
        for j in 0..TEMPORAL_CHANNELS {
            let s_ij = if i == j {
                0.0
            } else {
                0.5 * (f64::from(sanitize_f32(skew_s[i][j]))
                    - f64::from(sanitize_f32(skew_s[j][i])))
            };
            lhs[i][j] -= eta64 * s_ij;
            rhs[i][j] += eta64 * s_ij;
        }
    }

    let rhs_r = mat8_mul(&rhs, &r_old);
    let Some(mut r_new) = solve_gauss_jordan_8x8(&lhs, &rhs_r) else {
        return;
    };
    reproject_polar_f64(&mut r_new);
    if mat8_det(&r_new) < 0.0 {
        return;
    }
    gauge.r_f16 = pack_mat8_f16(&r_new);
}

/// Pack an `8 px x 8 ch` Procrustes residual tile into `44 B` ([`ProcrustesDeltaTile44`]).
#[must_use]
pub fn pack_delta_tile44(
    src8: &[[f32; TEMPORAL_CHANNELS]; TEMPORAL_TILE_PIXELS],
    dst8: &[[f32; TEMPORAL_CHANNELS]; TEMPORAL_TILE_PIXELS],
    gauge: &ProcrustesGauge8,
    use_fwht64: bool,
) -> ProcrustesDeltaTile44 {
    let mut res = [0.0_f32; FWHT_TILE_DIM];
    for p in 0..TEMPORAL_TILE_PIXELS {
        let pred = gauge.predict_sample(&src8[p]);
        let base = p * TEMPORAL_CHANNELS;
        for c in 0..TEMPORAL_CHANNELS {
            res[base + c] = clamp_f16_finite(sanitize_f32(dst8[p][c]) - sanitize_f32(pred[c]));
        }
    }

    // Extract top-4 deviation outliers into unquantized f16 anchor bins before quantization.
    let mut sum = 0.0_f32;
    for &v in &res {
        sum += v;
    }
    let mean = sum * (1.0 / (FWHT_TILE_DIM as f32));

    let mut anchor_idx_bytes = [ANCHOR_INDEX_UNUSED; ANCHOR_SINK_COUNT];
    let mut anchor_vals = [0.0_f32; ANCHOR_SINK_COUNT];
    let mut used = [false; FWHT_TILE_DIM];
    for k in 0..ANCHOR_SINK_COUNT {
        let mut best_i = 0usize;
        let mut best_dev = -1.0_f32;
        for i in 0..FWHT_TILE_DIM {
            if used[i] {
                continue;
            }
            let dev = (res[i] - mean).abs();
            if dev > best_dev {
                best_dev = dev;
                best_i = i;
            }
        }
        used[best_i] = true;
        anchor_idx_bytes[k] = best_i as u8;
        let q_val = unpack_f16x2(pack_f16x2(res[best_i], 0.0)).0;
        anchor_vals[k] = clamp_f16_finite(q_val);
        res[best_i] = mean;
    }

    if use_fwht64 {
        fwht64_inplace(&mut res);
    }

    // Even indices (32 coeffs) -> 4-bit unsigned codes (0..15).
    let mut mn_e = f32::INFINITY;
    let mut mx_e = f32::NEG_INFINITY;
    for e in 0..PROCRUSTES_HALF_DIM {
        let x = res[e * 2];
        if x < mn_e {
            mn_e = x;
        }
        if x > mx_e {
            mx_e = x;
        }
    }
    let span_e = mx_e - mn_e;
    let sc_e = if span_e > 1e-8 { span_e / 15.0 } else { 1e-8 };
    let packed_ms_even = pack_f16x2(clamp_f16_finite(mn_e), clamp_f16_finite(sc_e));
    let (mn_eq_raw, sc_eq_raw) = unpack_f16x2(packed_ms_even);
    let mn_eq = clamp_f16_finite(mn_eq_raw);
    let sc_eq_c = clamp_f16_finite(sc_eq_raw);
    let sc_eq = if sc_eq_c > 1e-8 { sc_eq_c } else { 1e-8 };

    let mut even_q4 = [0u32; 4];
    for e in 0..PROCRUSTES_HALF_DIM {
        let code = (((res[e * 2] - mn_eq) / sc_eq + 0.5) as i32).clamp(0, 15) as u32;
        even_q4[e >> 3] |= code << ((e & 7) * 4);
    }

    // Odd indices (32 coeffs) -> 2-bit unsigned codes (0..3).
    let mut mn_o = f32::INFINITY;
    let mut mx_o = f32::NEG_INFINITY;
    for o in 0..PROCRUSTES_HALF_DIM {
        let x = res[o * 2 + 1];
        if x < mn_o {
            mn_o = x;
        }
        if x > mx_o {
            mx_o = x;
        }
    }
    let span_o = mx_o - mn_o;
    let sc_o = if span_o > 1e-8 { span_o / 3.0 } else { 1e-8 };
    let packed_ms_odd = pack_f16x2(clamp_f16_finite(mn_o), clamp_f16_finite(sc_o));
    let (mn_oq_raw, sc_oq_raw) = unpack_f16x2(packed_ms_odd);
    let mn_oq = clamp_f16_finite(mn_oq_raw);
    let sc_oq_c = clamp_f16_finite(sc_oq_raw);
    let sc_oq = if sc_oq_c > 1e-8 { sc_oq_c } else { 1e-8 };

    let mut odd_q2 = [0u32; 2];
    for o in 0..PROCRUSTES_HALF_DIM {
        let code = (((res[o * 2 + 1] - mn_oq) / sc_oq + 0.5) as i32).clamp(0, 3) as u32;
        odd_q2[o >> 4] |= code << ((o & 15) * 2);
    }

    let anchor_vals_f16 = [
        pack_f16x2(anchor_vals[0], anchor_vals[1]),
        pack_f16x2(anchor_vals[2], anchor_vals[3]),
    ];
    let anchor_idx = u32::from(anchor_idx_bytes[0])
        | (u32::from(anchor_idx_bytes[1]) << 8)
        | (u32::from(anchor_idx_bytes[2]) << 16)
        | (u32::from(anchor_idx_bytes[3]) << 24);

    ProcrustesDeltaTile44 {
        even_q4,
        odd_q2,
        group_min_scale_f16: [packed_ms_even, packed_ms_odd],
        anchor_vals_f16,
        anchor_idx,
    }
}

/// Unpack a `44 B` [`ProcrustesDeltaTile44`] against `src8` and [`ProcrustesGauge8`].
#[must_use]
pub fn unpack_delta_tile44(
    src8: &[[f32; TEMPORAL_CHANNELS]; TEMPORAL_TILE_PIXELS],
    tile: &ProcrustesDeltaTile44,
    gauge: &ProcrustesGauge8,
    use_fwht64: bool,
) -> [[f32; TEMPORAL_CHANNELS]; TEMPORAL_TILE_PIXELS] {
    let (mn_e_raw, sc_e_raw) = unpack_f16x2(tile.group_min_scale_f16[0]);
    let (mn_o_raw, sc_o_raw) = unpack_f16x2(tile.group_min_scale_f16[1]);
    let mn_e = clamp_f16_finite(mn_e_raw);
    let sc_e = clamp_f16_finite(sc_e_raw).max(1e-8);
    let mn_o = clamp_f16_finite(mn_o_raw);
    let sc_o = clamp_f16_finite(sc_o_raw).max(1e-8);

    let mut res = [0.0_f32; FWHT_TILE_DIM];
    for e in 0..PROCRUSTES_HALF_DIM {
        let code = (tile.even_q4[e >> 3] >> ((e & 7) * 4)) & 0x0F;
        res[e * 2] = mn_e + sc_e * (code as f32);
    }
    for o in 0..PROCRUSTES_HALF_DIM {
        let code = (tile.odd_q2[o >> 4] >> ((o & 15) * 2)) & 0x03;
        res[o * 2 + 1] = mn_o + sc_o * (code as f32);
    }

    if use_fwht64 {
        fwht64_inplace(&mut res);
    }

    let (a0, a1) = unpack_f16x2(tile.anchor_vals_f16[0]);
    let (a2, a3) = unpack_f16x2(tile.anchor_vals_f16[1]);
    let anchors = [a0, a1, a2, a3];
    for (k, &val) in anchors.iter().enumerate() {
        let idx = ((tile.anchor_idx >> (k * 8)) & 0xFF) as usize;
        if idx < FWHT_TILE_DIM {
            res[idx] = clamp_f16_finite(val);
        }
    }

    let mut dst8 = [[0.0_f32; TEMPORAL_CHANNELS]; TEMPORAL_TILE_PIXELS];
    for p in 0..TEMPORAL_TILE_PIXELS {
        let pred = gauge.predict_sample(&src8[p]);
        let base = p * TEMPORAL_CHANNELS;
        for c in 0..TEMPORAL_CHANNELS {
            dst8[p][c] = sanitize_f32(pred[c] + res[base + c]);
        }
    }
    dst8
}

/// Convert 8 [`TemporalMemory8Ch`] records into an `8x8` channel matrix.
#[inline]
#[must_use]
pub fn temporal_8px_to_mat8(
    pixels: &[TemporalMemory8Ch; TEMPORAL_TILE_PIXELS],
) -> [[f32; TEMPORAL_CHANNELS]; TEMPORAL_TILE_PIXELS] {
    let mut out = [[0.0_f32; TEMPORAL_CHANNELS]; TEMPORAL_TILE_PIXELS];
    for (p, mem) in pixels.iter().enumerate() {
        out[p][0..4].copy_from_slice(&mem.diff_rgb_history_len);
        out[p][4..8].copy_from_slice(&mem.spec_rgb_fast_frames);
    }
    out
}

/// Convert an `8x8` channel matrix back into 8 [`TemporalMemory8Ch`] records.
#[inline]
#[must_use]
pub fn mat8_to_temporal_8px(
    mat: &[[f32; TEMPORAL_CHANNELS]; TEMPORAL_TILE_PIXELS],
) -> [TemporalMemory8Ch; TEMPORAL_TILE_PIXELS] {
    let mut pixels = [TemporalMemory8Ch::default(); TEMPORAL_TILE_PIXELS];
    for (p, mem) in pixels.iter_mut().enumerate() {
        mem.diff_rgb_history_len.copy_from_slice(&mat[p][0..4]);
        mem.spec_rgb_fast_frames.copy_from_slice(&mat[p][4..8]);
    }
    pixels
}

/// Uniform block (`16 B`) for [`WGSL_PROCRUSTES_DELTA_UNPACK`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ProcrustesDeltaUniforms {
    pub tile_count: u32,
    /// Non-zero applies inverse `FWHT-64` to the dequantized residual before anchor restore.
    pub use_fwht64: u32,
    pub pad0: u32,
    pub pad1: u32,
}

const _: () = assert!(size_of::<ProcrustesDeltaUniforms>() == 16);

/// `wgpu 30` WGSL compute shader (`@workgroup_size(64, 1, 1)`) decoding
/// [`ProcrustesDeltaTile44`] + [`ProcrustesGauge8`] directly into [`TemporalMemory8Ch`]
/// (`dst_mem`).
pub const WGSL_PROCRUSTES_DELTA_UNPACK: &str = r#"
struct ProcrustesUniforms {
    tile_count: u32,
    use_fwht64: u32,
    pad0: u32,
    pad1: u32,
};

struct ProcrustesGauge8Gpu {
    r_f16: array<vec4<u32>, 8>,
    mu_src: array<vec4<f32>, 2>,
    mu_dst: array<vec4<f32>, 2>,
    alpha_meta: vec4<f32>,
};

struct TemporalMemory8ChGpu {
    diff_rgb_history_len: vec4<f32>,
    spec_rgb_fast_frames: vec4<f32>,
};

struct ProcrustesDeltaTile44Gpu {
    even_q4: array<u32, 4>,
    odd_q2: array<u32, 2>,
    group_min_scale_f16: array<u32, 2>,
    anchor_vals_f16: array<u32, 2>,
    anchor_idx: u32,
};

@group(0) @binding(0) var<uniform> u: ProcrustesUniforms;
@group(0) @binding(1) var<uniform> gauge: ProcrustesGauge8Gpu;
@group(0) @binding(2) var<storage, read> src_mem: array<TemporalMemory8ChGpu>;
@group(0) @binding(3) var<storage, read> tiles: array<ProcrustesDeltaTile44Gpu>;
@group(0) @binding(4) var<storage, read_write> dst_mem: array<TemporalMemory8ChGpu>;

var<workgroup> wg_src: array<f32, 64>;
var<workgroup> wg_res: array<f32, 64>;
var<workgroup> wg_out: array<f32, 64>;

const F16_MAX_FINITE: f32 = 65504.0;

fn clamp_f16_finite(x: f32) -> f32 {
    let is_fin = (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
    let clean = select(0.0, x, is_fin);
    return clamp(clean, -F16_MAX_FINITE, F16_MAX_FINITE);
}

fn sanitize_f32(x: f32) -> f32 {
    let is_fin = (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
    return select(0.0, x, is_fin);
}

fn lane_f32_from_vec4(v: vec4<f32>, idx: u32) -> f32 {
    switch (idx & 3u) {
        case 0u: { return v.x; }
        case 1u: { return v.y; }
        case 2u: { return v.z; }
        default: { return v.w; }
    }
}

fn lane_u32_from_vec4(v: vec4<u32>, idx: u32) -> u32 {
    switch (idx & 3u) {
        case 0u: { return v.x; }
        case 1u: { return v.y; }
        case 2u: { return v.z; }
        default: { return v.w; }
    }
}

fn read_gauge_r(row: u32, col: u32) -> f32 {
    let word = lane_u32_from_vec4(gauge.r_f16[row], col >> 1u);
    let pair = unpack2x16float(word);
    return sanitize_f32(select(pair.x, pair.y, (col & 1u) != 0u));
}

fn read_mu_src(ch: u32) -> f32 {
    return sanitize_f32(lane_f32_from_vec4(gauge.mu_src[ch >> 2u], ch & 3u));
}

fn read_mu_dst(ch: u32) -> f32 {
    return sanitize_f32(lane_f32_from_vec4(gauge.mu_dst[ch >> 2u], ch & 3u));
}

fn fwht64_res_workgroup(lane: u32) {
    var len = 1u;
    loop {
        if (len >= 64u) {
            break;
        }
        let partner = lane ^ len;
        let u_val = wg_res[lane];
        let v_val = wg_res[partner];
        workgroupBarrier();
        if ((lane & len) == 0u) {
            wg_res[lane] = u_val + v_val;
        } else {
            wg_res[lane] = v_val - u_val;
        }
        workgroupBarrier();
        len = len << 1u;
    }
    wg_res[lane] = wg_res[lane] * 0.125;
    workgroupBarrier();
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tile_idx = wid.x;
    let lane = lid.x;
    let valid = tile_idx < u.tile_count;
    let px = lane >> 3u;
    let ch = lane & 7u;

    if (valid) {
        let mem = src_mem[tile_idx * 8u + px];
        let val = select(
            lane_f32_from_vec4(mem.diff_rgb_history_len, ch),
            lane_f32_from_vec4(mem.spec_rgb_fast_frames, ch - 4u),
            ch >= 4u,
        );
        wg_src[lane] = sanitize_f32(val);

        if ((lane & 1u) == 0u) {
            let e = lane >> 1u;
            let word = tiles[tile_idx].even_q4[e >> 3u];
            let code = (word >> ((e & 7u) * 4u)) & 0xFu;
            let ms = unpack2x16float(tiles[tile_idx].group_min_scale_f16[0]);
            let mn = clamp_f16_finite(ms.x);
            let sc = max(clamp_f16_finite(ms.y), 1e-8);
            wg_res[lane] = mn + sc * f32(code);
        } else {
            let o = lane >> 1u;
            let word = tiles[tile_idx].odd_q2[o >> 4u];
            let code = (word >> ((o & 15u) * 2u)) & 0x3u;
            let ms = unpack2x16float(tiles[tile_idx].group_min_scale_f16[1]);
            let mn = clamp_f16_finite(ms.x);
            let sc = max(clamp_f16_finite(ms.y), 1e-8);
            wg_res[lane] = mn + sc * f32(code);
        }
    } else {
        wg_src[lane] = 0.0;
        wg_res[lane] = 0.0;
    }
    workgroupBarrier();

    if (u.use_fwht64 != 0u) {
        fwht64_res_workgroup(lane);
    }

    if (valid && lane == 0u) {
        let a01 = unpack2x16float(tiles[tile_idx].anchor_vals_f16[0]);
        let a23 = unpack2x16float(tiles[tile_idx].anchor_vals_f16[1]);
        let idxs = tiles[tile_idx].anchor_idx;
        let i0 = idxs & 0xFFu;
        let i1 = (idxs >> 8u) & 0xFFu;
        let i2 = (idxs >> 16u) & 0xFFu;
        let i3 = (idxs >> 24u) & 0xFFu;
        if (i0 < 64u) {
            wg_res[i0] = clamp_f16_finite(a01.x);
        }
        if (i1 < 64u) {
            wg_res[i1] = clamp_f16_finite(a01.y);
        }
        if (i2 < 64u) {
            wg_res[i2] = clamp_f16_finite(a23.x);
        }
        if (i3 < 64u) {
            wg_res[i3] = clamp_f16_finite(a23.y);
        }
    }
    workgroupBarrier();

    let alpha = sanitize_f32(gauge.alpha_meta.x);
    let src_base = px * 8u;
    var acc = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        acc = acc + read_gauge_r(ch, k) * (wg_src[src_base + k] - read_mu_src(k));
    }
    let pred = read_mu_dst(ch) + alpha * acc;
    wg_out[lane] = sanitize_f32(pred + wg_res[lane]);
    workgroupBarrier();

    if (valid && lane < 8u) {
        let b = lane * 8u;
        dst_mem[tile_idx * 8u + lane] = TemporalMemory8ChGpu(
            vec4<f32>(wg_out[b + 0u], wg_out[b + 1u], wg_out[b + 2u], wg_out[b + 3u]),
            vec4<f32>(wg_out[b + 4u], wg_out[b + 5u], wg_out[b + 6u], wg_out[b + 7u]),
        );
    }
}
"#;

#[derive(Debug)]
struct ProcrustesPooledBuffer {
    buffer: wgpu::Buffer,
    capacity: u64,
    gen_id: u64,
}

impl ProcrustesPooledBuffer {
    fn new(
        device: &wgpu::Device,
        label: &str,
        size: u64,
        usage: wgpu::BufferUsages,
        next_gen: &mut u64,
    ) -> Self {
        let capacity = size.max(16).next_multiple_of(16);
        let gen_id = *next_gen;
        *next_gen = next_gen.wrapping_add(1);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: capacity,
            usage,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            capacity,
            gen_id,
        }
    }

    fn ensure_capacity(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        min_bytes: u64,
        usage: wgpu::BufferUsages,
        next_gen: &mut u64,
    ) {
        let needed = min_bytes.max(16).next_multiple_of(16);
        if needed <= self.capacity {
            return;
        }
        let capacity = needed
            .max(self.capacity.saturating_mul(2))
            .next_multiple_of(16);
        let gen_id = *next_gen;
        *next_gen = next_gen.wrapping_add(1);
        self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: capacity,
            usage,
            mapped_at_creation: false,
        });
        self.capacity = capacity;
        self.gen_id = gen_id;
    }
}

#[derive(Debug)]
struct ProcrustesGpuBuffers {
    uniforms: ProcrustesPooledBuffer,
    gauge: ProcrustesPooledBuffer,
    src_mem: ProcrustesPooledBuffer,
    tiles: ProcrustesPooledBuffer,
    dst_mem: ProcrustesPooledBuffer,
    readback: ProcrustesPooledBuffer,
    cached_bind_group: Option<([u64; 5], wgpu::BindGroup)>,
    next_gen: u64,
}

impl ProcrustesGpuBuffers {
    fn new(device: &wgpu::Device) -> Self {
        let mut next_gen = 1u64;
        let mem_bytes = MIN_POOLED_TILES
            * (TEMPORAL_TILE_PIXELS as u64)
            * (size_of::<TemporalMemory8Ch>() as u64);
        let tile_bytes = MIN_POOLED_TILES * (PROCRUSTES_DELTA_TILE44_BYTES as u64);
        let uniforms = ProcrustesPooledBuffer::new(
            device,
            "procrustes_delta_uniforms",
            size_of::<ProcrustesDeltaUniforms>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            &mut next_gen,
        );
        let gauge = ProcrustesPooledBuffer::new(
            device,
            "procrustes_delta_gauge",
            PROCRUSTES_GAUGE8_BYTES as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            &mut next_gen,
        );
        let src_mem = ProcrustesPooledBuffer::new(
            device,
            "procrustes_delta_src_mem",
            mem_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            &mut next_gen,
        );
        let tiles = ProcrustesPooledBuffer::new(
            device,
            "procrustes_delta_tiles",
            tile_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            &mut next_gen,
        );
        let dst_mem = ProcrustesPooledBuffer::new(
            device,
            "procrustes_delta_dst_mem",
            mem_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            &mut next_gen,
        );
        let readback = ProcrustesPooledBuffer::new(
            device,
            "procrustes_delta_readback",
            mem_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            &mut next_gen,
        );
        Self {
            uniforms,
            gauge,
            src_mem,
            tiles,
            dst_mem,
            readback,
            cached_bind_group: None,
            next_gen,
        }
    }
}

#[derive(Debug)]
struct ProcrustesGpuPipeline {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

/// Lazy `wgpu 30` compute runner for [`WGSL_PROCRUSTES_DELTA_UNPACK`] with persistent
/// capacity-keyed pooled buffers and cached bind group (zero per-frame allocations).
#[derive(Debug, Default)]
pub struct ProcrustesDeltaGpuRunner {
    pipeline: Option<ProcrustesGpuPipeline>,
    buffers: Option<ProcrustesGpuBuffers>,
}

impl ProcrustesDeltaGpuRunner {
    /// Construct an uninitialized runner; GPU pipeline and buffers are created lazily on first use.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Lazily compile [`WGSL_PROCRUSTES_DELTA_UNPACK`] and initialize pooled buffers.
    pub fn ensure_pipeline(&mut self, device: &wgpu::Device) {
        if self.pipeline.is_none() {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("procrustes_delta_shader"),
                source: wgpu::ShaderSource::Wgsl(WGSL_PROCRUSTES_DELTA_UNPACK.into()),
            });
            let bind_group_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("procrustes_delta_bgl"),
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
                                ty: wgpu::BufferBindingType::Uniform,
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
                label: Some("procrustes_delta_pl"),
                bind_group_layouts: &[Some(&bind_group_layout)],
                immediate_size: 0,
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("procrustes_delta_pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            self.pipeline = Some(ProcrustesGpuPipeline {
                pipeline,
                bind_group_layout,
            });
        }
        if self.buffers.is_none() {
            self.buffers = Some(ProcrustesGpuBuffers::new(device));
        }
    }

    /// Decode `tiles` against `src` and `gauge` into [`TemporalMemory8Ch`] on the GPU and read
    /// the decoded buffer back synchronously.
    pub fn run_unpack_cpu_sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        src: &[TemporalMemory8Ch],
        tiles: &[ProcrustesDeltaTile44],
        gauge: &ProcrustesGauge8,
        use_fwht64: bool,
    ) -> Result<Vec<TemporalMemory8Ch>, String> {
        if tiles.is_empty() {
            return Ok(Vec::new());
        }
        let tile_count = tiles.len();
        if tile_count > MAX_DISPATCH_TILES {
            return Err(format!(
                "procrustes tile_count {tile_count} exceeds single-dim dispatch limit {MAX_DISPATCH_TILES}"
            ));
        }
        let expected_px = tile_count * TEMPORAL_TILE_PIXELS;
        if src.len() < expected_px {
            return Err(format!(
                "procrustes src len {} < expected {expected_px} for {tile_count} tiles",
                src.len()
            ));
        }

        self.ensure_pipeline(device);
        let pipe = self
            .pipeline
            .as_ref()
            .ok_or_else(|| "procrustes pipeline failed to initialize".to_string())?;
        let buffers = self
            .buffers
            .as_mut()
            .ok_or_else(|| "procrustes buffers failed to initialize".to_string())?;

        let mem_bytes = (expected_px * size_of::<TemporalMemory8Ch>()) as u64;
        let tile_bytes = (tile_count * PROCRUSTES_DELTA_TILE44_BYTES) as u64;
        let copy_bytes = mem_bytes.next_multiple_of(8);

        buffers.src_mem.ensure_capacity(
            device,
            "procrustes_delta_src_mem",
            mem_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            &mut buffers.next_gen,
        );
        buffers.tiles.ensure_capacity(
            device,
            "procrustes_delta_tiles",
            tile_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            &mut buffers.next_gen,
        );
        buffers.dst_mem.ensure_capacity(
            device,
            "procrustes_delta_dst_mem",
            copy_bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            &mut buffers.next_gen,
        );
        buffers.readback.ensure_capacity(
            device,
            "procrustes_delta_readback",
            copy_bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            &mut buffers.next_gen,
        );

        let uniforms = ProcrustesDeltaUniforms {
            tile_count: tile_count as u32,
            use_fwht64: u32::from(use_fwht64),
            pad0: 0,
            pad1: 0,
        };
        queue.write_buffer(&buffers.uniforms.buffer, 0, bytemuck::bytes_of(&uniforms));
        queue.write_buffer(&buffers.gauge.buffer, 0, bytemuck::bytes_of(gauge));
        queue.write_buffer(
            &buffers.src_mem.buffer,
            0,
            bytemuck::cast_slice(&src[..expected_px]),
        );
        queue.write_buffer(&buffers.tiles.buffer, 0, bytemuck::cast_slice(tiles));

        let bg_key = [
            buffers.uniforms.gen_id,
            buffers.gauge.gen_id,
            buffers.src_mem.gen_id,
            buffers.tiles.gen_id,
            buffers.dst_mem.gen_id,
        ];
        let needs_rebuild =
            !matches!(buffers.cached_bind_group.as_ref(), Some((k, _)) if *k == bg_key);
        if needs_rebuild {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("procrustes_delta_bg"),
                layout: &pipe.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffers.uniforms.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buffers.gauge.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: buffers.src_mem.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: buffers.tiles.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: buffers.dst_mem.buffer.as_entire_binding(),
                    },
                ],
            });
            buffers.cached_bind_group = Some((bg_key, bg));
        }
        let bind_group = &buffers
            .cached_bind_group
            .as_ref()
            .ok_or_else(|| "procrustes bind group missing after creation".to_string())?
            .1;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("procrustes_delta_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("procrustes_delta_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(tile_count as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(
            &buffers.dst_mem.buffer,
            0,
            &buffers.readback.buffer,
            0,
            copy_bytes,
        );
        queue.submit(Some(encoder.finish()));

        let slice = buffers.readback.buffer.slice(..copy_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        if let Err(e) = device.poll(wgpu::PollType::wait_indefinitely()) {
            buffers.readback.buffer.unmap();
            return Err(format!("procrustes device.poll failed: {e:?}"));
        }
        rx.recv()
            .map_err(|e| format!("procrustes map_async channel dropped: {e}"))?
            .map_err(|e| format!("procrustes map_async failed: {e:?}"))?;

        let out = slice
            .get_mapped_range()
            .map(|view| {
                bytemuck::cast_slice::<u8, TemporalMemory8Ch>(&view[..mem_bytes as usize]).to_vec()
            })
            .map_err(|e| format!("procrustes get_mapped_range failed: {e:?}"));
        buffers.readback.buffer.unmap();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_signed(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((*state >> 32) as u32) as f32 / (u32::MAX as f32);
        (u - 0.5) * 2.0
    }

    fn random_so8(state: &mut u64) -> [[f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS] {
        let mut a = [[0.0_f64; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS];
        for row in &mut a {
            for slot in row.iter_mut() {
                *slot = f64::from(lcg_signed(state));
            }
        }
        // Modified Gram-Schmidt + det(+1) flip yields a genuine SO(8) rotation.
        for col in 0..TEMPORAL_CHANNELS {
            for prev in 0..col {
                let mut dot = 0.0_f64;
                for row in 0..TEMPORAL_CHANNELS {
                    dot += a[row][col] * a[row][prev];
                }
                for row in 0..TEMPORAL_CHANNELS {
                    a[row][col] -= dot * a[row][prev];
                }
            }
            let norm = (0..TEMPORAL_CHANNELS)
                .map(|row| a[row][col] * a[row][col])
                .sum::<f64>()
                .sqrt();
            let inv = if norm > 1e-12 { 1.0 / norm } else { 1.0 };
            for row in 0..TEMPORAL_CHANNELS {
                a[row][col] *= inv;
            }
        }
        if mat8_det(&a) < 0.0 {
            for row in &mut a {
                row[TEMPORAL_CHANNELS - 1] = -row[TEMPORAL_CHANNELS - 1];
            }
        }
        a
    }

    #[test]
    fn wgsl_procrustes_delta_validates_in_naga() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        let module = wgpu::naga::front::wgsl::parse_str(WGSL_PROCRUSTES_DELTA_UNPACK)
            .expect("WGSL_PROCRUSTES_DELTA_UNPACK must parse cleanly in naga");
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .expect("WGSL_PROCRUSTES_DELTA_UNPACK must validate cleanly in naga");
    }

    #[test]
    fn procrustes_gauge8_recovers_so8_rotation_and_beats_kill_ratio() {
        let mut state = 0xD00D_2026_1226_0003u64;
        let r_true = random_so8(&mut state);
        let alpha_true = 1.15_f64;
        let mu_src_true = [0.4, -0.2, 0.7, 8.0, 0.25, -0.1, 0.5, 2.0];
        let mu_dst_true = [0.9, 0.3, 0.1, 9.5, 0.65, 0.35, 0.2, 3.0];

        let n = 128usize;
        let mut src = Vec::with_capacity(n);
        let mut dst = Vec::with_capacity(n);
        for _ in 0..n {
            let mut x = [0.0_f32; TEMPORAL_CHANNELS];
            for c in 0..TEMPORAL_CHANNELS {
                x[c] = (mu_src_true[c] + f64::from(lcg_signed(&mut state)) * 1.4) as f32;
            }
            let mut y = [0.0_f32; TEMPORAL_CHANNELS];
            for row in 0..TEMPORAL_CHANNELS {
                let mut acc = 0.0_f64;
                for col in 0..TEMPORAL_CHANNELS {
                    acc += r_true[row][col] * (f64::from(x[col]) - mu_src_true[col]);
                }
                let noise = f64::from(lcg_signed(&mut state)) * 0.06;
                y[row] = (mu_dst_true[row] + alpha_true * acc + noise) as f32;
            }
            src.push(x);
            dst.push(y);
        }

        // Inject 4 outlier samples.
        let outlier_indices = [7usize, 33, 74, 111];
        for (k, &idx) in outlier_indices.iter().enumerate() {
            dst[idx][k % TEMPORAL_CHANNELS] += if k % 2 == 0 { 12.0 } else { -12.0 };
        }

        let (mut gauge, std_ratio) = fit_procrustes_gauge8(&src, &dst);
        assert!(
            (gauge.std_ratio() - std_ratio).abs() <= 1e-7,
            "gauge.alpha_meta[1] must match returned std_ratio"
        );
        assert!(
            std_ratio < 0.76,
            "Procrustes std_ratio must beat 0.76 kill threshold, got {std_ratio:.4}"
        );
        assert!(
            (f64::from(gauge.alpha()) - alpha_true).abs() < 0.05,
            "alpha must recover ~1.15, got {}",
            gauge.alpha()
        );

        let r_fit = gauge.unpack_rotation_f64();
        let err_inf = ortho_err_inf(&r_fit);
        assert!(
            err_inf <= 2e-3,
            "||R^T R - I||_inf must be <= 2e-3 after f16 packing, got {err_inf:.6}"
        );
        assert!(mat8_det(&r_fit) > 0.99, "R must stay in SO(8) (det > 0.99)");

        let mut max_r_diff = 0.0_f64;
        for i in 0..TEMPORAL_CHANNELS {
            for j in 0..TEMPORAL_CHANNELS {
                max_r_diff = max_r_diff.max((r_fit[i][j] - r_true[i][j]).abs());
            }
        }
        assert!(
            max_r_diff < 0.05,
            "fitted R must recover true SO(8) rotation, max_diff={max_r_diff:.5}"
        );

        // Apply 64 Cayley retraction steps with a non-trivial skew-symmetric generator.
        let mut skew = [[0.0_f32; TEMPORAL_CHANNELS]; TEMPORAL_CHANNELS];
        for i in 0..TEMPORAL_CHANNELS {
            for j in (i + 1)..TEMPORAL_CHANNELS {
                let v = lcg_signed(&mut state) * 0.4;
                skew[i][j] = v;
                skew[j][i] = -v;
            }
        }
        for _ in 0..64 {
            cayley_step_gauge8(&mut gauge, &skew, 0.08);
        }
        let r_after = gauge.unpack_rotation_f64();
        let err_fro = ortho_err_fro(&r_after);
        assert!(
            err_fro <= 1e-2,
            "64 Cayley steps must keep ||R^T R - I||_F <= 1e-2, got {err_fro:.6}"
        );
        assert!(
            mat8_det(&r_after) > 0.99,
            "R must remain in SO(8) after 64 steps"
        );
        let moved = (0..TEMPORAL_CHANNELS)
            .flat_map(|i| (0..TEMPORAL_CHANNELS).map(move |j| (i, j)))
            .map(|(i, j)| (r_after[i][j] - r_fit[i][j]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            moved > 0.05,
            "64 Cayley steps must actually move R, moved={moved:.5}"
        );
    }

    #[test]
    fn procrustes_delta_gpu_matches_cpu_on_metal() {
        let (uncomp_4k, comp_4k) = procrustes_4k_bytes(3840, 2160);
        assert!(
            comp_4k <= 46 * 1024 * 1024,
            "4K ProcrustesDeltaTile44 must be <= 46 MiB, got {comp_4k} B"
        );
        assert!(
            (uncomp_4k as f64) / (comp_4k as f64) > 5.8,
            "4K compression ratio must exceed 5.8x"
        );

        let gpu = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            return;
        };

        let tile_count = 4usize;
        let px_count = tile_count * TEMPORAL_TILE_PIXELS;
        let mut state = 0xCAFE_2026_1226_0007u64;
        let r_true = random_so8(&mut state);
        let mut src_vecs = Vec::with_capacity(px_count);
        let mut dst_vecs = Vec::with_capacity(px_count);
        for i in 0..px_count {
            let mut x = [0.0_f32; TEMPORAL_CHANNELS];
            for (c, slot) in x.iter_mut().enumerate() {
                *slot = 0.2 + (i as f32) * 0.02 + (c as f32) * 0.05 + lcg_signed(&mut state) * 0.3;
            }
            let mut y = [0.0_f32; TEMPORAL_CHANNELS];
            for (row, slot) in y.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for (col, &xv) in x.iter().enumerate() {
                    acc += r_true[row][col] * f64::from(xv);
                }
                *slot = (0.35 + 1.1 * acc + f64::from(lcg_signed(&mut state)) * 0.08) as f32;
            }
            src_vecs.push(x);
            dst_vecs.push(y);
        }
        let (gauge, _) = fit_procrustes_gauge8(&src_vecs, &dst_vecs);
        // Inject spikes, extreme f16 clamp edge cases, and NaN after fitting the frame gauge.
        dst_vecs[10][2] = 250.0;
        dst_vecs[19][5] = 100_000.0;
        src_vecs[22][1] = f32::NAN;
        dst_vecs[28][0] = -100_000.0;
        let src_mem: Vec<TemporalMemory8Ch> = src_vecs
            .chunks_exact(TEMPORAL_TILE_PIXELS)
            .flat_map(|chunk| {
                let mat: [[f32; TEMPORAL_CHANNELS]; TEMPORAL_TILE_PIXELS] =
                    chunk.try_into().expect("8 px per tile");
                mat8_to_temporal_8px(&mat)
            })
            .collect();

        let mut runner = ProcrustesDeltaGpuRunner::new();
        runner.ensure_pipeline(device);

        for use_fwht64 in [false, true] {
            let mut tiles = Vec::with_capacity(tile_count);
            let mut cpu_expected = Vec::with_capacity(px_count);
            for t in 0..tile_count {
                let base = t * TEMPORAL_TILE_PIXELS;
                let s8: [[f32; TEMPORAL_CHANNELS]; TEMPORAL_TILE_PIXELS] = src_vecs
                    [base..base + TEMPORAL_TILE_PIXELS]
                    .try_into()
                    .expect("8 src px");
                let d8: [[f32; TEMPORAL_CHANNELS]; TEMPORAL_TILE_PIXELS] = dst_vecs
                    [base..base + TEMPORAL_TILE_PIXELS]
                    .try_into()
                    .expect("8 dst px");
                let tile = pack_delta_tile44(&s8, &d8, &gauge, use_fwht64);
                let dec8 = unpack_delta_tile44(&s8, &tile, &gauge, use_fwht64);
                cpu_expected.extend_from_slice(&mat8_to_temporal_8px(&dec8));
                tiles.push(tile);
            }

            let gpu_out = runner
                .run_unpack_cpu_sync(device, queue, &src_mem, &tiles, &gauge, use_fwht64)
                .expect("Procrustes delta GPU unpack must succeed");
            assert_eq!(gpu_out.len(), px_count);

            let mut max_abs = 0.0_f32;
            for (g_px, c_px) in gpu_out.iter().zip(cpu_expected.iter()) {
                for ch in 0..4 {
                    let gd = g_px.diff_rgb_history_len[ch];
                    let cd = c_px.diff_rgb_history_len[ch];
                    let gs = g_px.spec_rgb_fast_frames[ch];
                    let cs = c_px.spec_rgb_fast_frames[ch];
                    assert!(
                        gd.is_finite() && gs.is_finite(),
                        "GPU output must remain finite (use_fwht64={use_fwht64})"
                    );
                    max_abs = max_abs.max((gd - cd).abs()).max((gs - cs).abs());
                }
            }
            assert!(
                max_abs <= 5e-3,
                "GPU vs CPU unpack max_abs must be <= 5e-3 (use_fwht64={use_fwht64}), got {max_abs}"
            );
        }
    }
}
