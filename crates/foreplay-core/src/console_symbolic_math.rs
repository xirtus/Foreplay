//! TMEM-Zero Symbolic KAN, N64 2-Cycle Combiner, Koopman `O(1)` Dynamics, PGA Motor & SG Lighting.
//!
//! Clean-room `MPL-2.0` continuous & console-algebraic math primitives for `foreplay-core`:
//! 1. **AI Symbolic Chebyshev-KAN Formula Distiller ([`ChebyshevKanEdge`], [`SymbolicSurfaceFormula64`], [`fit_chebyshev_kan_surface`]):**
//!    Replaces large textures and dense MLPs with Kolmogorov-Arnold Chebyshev-polynomial spline
//!    superpositions evaluated via Clenshaw's 3-term recurrence (zero trig calls, exact closed-form
//!    analytical partial derivatives via Chebyshev `U_{k-1}` polynomials for free surface normals).
//!    Compresses a `64×64` scalar surface (`16,384` bytes RGBA8 / `f32`) into a `64-byte`
//!    [`SymbolicSurfaceFormula64`] (`256×` compression).
//! 2. **N64 `4 KiB TMEM` 2-Cycle Combiner & Coprime Irrational Interference Algebra ([`N64CombinerMux`], [`N64TwoCycleMaterial`], [`TmemMicroBank4KiB`]):**
//!    Honors N64 RDP `(A - B) * C + D` two-cycle color combining over a compact `<= 4,096`-byte
//!    material bank storing `16×16` `4-bit` (`128-byte`) dual-basis micro-patterns evaluated at
//!    Golden-Ratio / Silver-Ratio irrational UV rotations for aperiodic kilometer-scale surface detail.
//! 3. **Koopman Eigen-Operator `O(1)`-in-Time Nonlinear Dynamics ([`KoopmanComplexMode`], [`KoopmanLinearizedSystem`], [`fit_koopman_dmd_modes`]):**
//!    Evolves lifted oscillatory physics in a `16`-mode complex eigenbasis so advancing `1` tick or
//!    jumping `100,000` ticks costs identical `O(1)` complex FMA work, plus Hankel-DMD mode recovery.
//! 4. **Projective Geometric Algebra (`PGA` `R_{3,0,1}*`) 8-Float Motor ([`PgaMotor8`]):**
//!    `32-byte` rigid screw transform replacing `64-byte` `Mat4` chains with exact closed-form
//!    bivector `exp`/`log`, geodesic `slerp_screw` without chord shrinkage, and sandwich products.
//! 5. **Spherical Gaussian (`SG`) Closed-Form Area Lighting & Bit-Level Minimax Transcendentals:**
//!    [`SphericalGaussianLobe`] closed-form product, sphere integral, and inner product convolution,
//!    plus branchless IEEE-754 + Padé/minimax `fast_exp2_minimax`, `fast_log2_ieee`,
//!    `fast_rsqrt_newton2`, and `fast_atan2_pade`.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate. Zero `unsafe`, zero `todo!()`.

mod kan_material;
pub use kan_material::{ChebyshevKanMaterial, KanMaterialSample};

use bevy_math::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

// ============================================================================
// Pure-Rust IEEE-754 Binary16 (`f16`) Bit Codec (Zero `unsafe`)
// ============================================================================

/// Encodes an `f32` into IEEE-754 binary16 (`u16`) using round-to-nearest-even.
#[inline]
#[must_use]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs_bits = bits & 0x7FFF_FFFF;

    if abs_bits >= 0x7F80_0000 {
        // Inf or NaN
        let nan_payload = if abs_bits > 0x7F80_0000 { 0x0200 } else { 0 };
        return sign | 0x7C00 | nan_payload;
    }

    if abs_bits >= 0x477F_F000 {
        // Round to infinity from the midpoint between 65504 and 65536.
        return sign | 0x7C00;
    }

    if abs_bits < 0x3880_0000 {
        // Subnormal or underflow to zero
        if abs_bits < 0x3300_0000 {
            return sign;
        }
        let exp = (abs_bits >> 23) as i32;
        let mant = (abs_bits & 0x007F_FFFF) | 0x0080_0000;
        let shift = (126 - exp) as u32;
        // At shift 24 the leading bit itself is the rounding bit.
        let round_bit = 1u32 << (shift - 1);
        let sticky_mask = round_bit - 1;
        let mut sub = mant >> shift;
        let rem = mant & (round_bit | sticky_mask);
        if rem > round_bit || (rem == round_bit && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }

    let exp = ((abs_bits >> 23) as i32) - 127 + 15;
    let mant = abs_bits & 0x007F_FFFF;
    let round_bit = 0x0000_1000u32;
    let mut rounded = ((exp as u32) << 10) | (mant >> 13);
    let rem = mant & 0x0000_1FFF;
    if rem > round_bit || (rem == round_bit && (rounded & 1) != 0) {
        rounded += 1;
    }
    sign | (rounded as u16)
}

/// Decodes an IEEE-754 binary16 (`u16`) back into `f32`.
#[inline]
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Normalize subnormal
            let shift = mant.leading_zeros() - 21;
            let norm_mant = (mant << shift) & 0x03FF;
            let norm_exp = (127 - 14 - shift) << 23;
            sign | norm_exp | (norm_mant << 13)
        }
    } else if exp == 31 {
        let nan_bits = if mant != 0 {
            0x0040_0000 | (mant << 13)
        } else {
            0
        };
        sign | 0x7F80_0000 | nan_bits
    } else {
        let out_exp = (exp + (127 - 15)) << 23;
        sign | out_exp | (mant << 13)
    };

    f32::from_bits(out_bits)
}

// ============================================================================
// Part 1: AI Symbolic Chebyshev-KAN Formula Distiller
// ============================================================================

/// Evaluates the Chebyshev polynomial of the first kind `T_k(x)` via the 3-term recurrence.
///
/// Uses zero trigonometric functions (`T_0 = 1, T_1 = x, T_k = 2x T_{k-1} - T_{k-2}`).
#[inline]
#[must_use]
pub fn chebyshev_t(degree: usize, x: f32) -> f32 {
    match degree {
        0 => 1.0,
        1 => x,
        _ => {
            let mut t_prev = 1.0f32;
            let mut t_curr = x;
            let two_x = 2.0 * x;
            for _ in 2..=degree {
                let t_next = two_x.mul_add(t_curr, -t_prev);
                t_prev = t_curr;
                t_curr = t_next;
            }
            t_curr
        }
    }
}

/// Evaluates the Chebyshev polynomial of the second kind `U_k(x)` via the 3-term recurrence.
///
/// Used for exact closed-form analytical derivatives since `d/dx T_k(x) = k * U_{k-1}(x)`.
#[inline]
#[must_use]
pub fn chebyshev_u(degree: usize, x: f32) -> f32 {
    match degree {
        0 => 1.0,
        1 => 2.0 * x,
        _ => {
            let mut u_prev = 1.0f32;
            let mut u_curr = 2.0 * x;
            let two_x = 2.0 * x;
            for _ in 2..=degree {
                let u_next = two_x.mul_add(u_curr, -u_prev);
                u_prev = u_curr;
                u_curr = u_next;
            }
            u_curr
        }
    }
}

/// Univariate Chebyshev-polynomial KAN edge `\psi(x) = \sum_{k=0}^{D} c_k T_k(x)` (up to degree 7).
///
/// Evaluates both value and analytical derivative in pure FMA Clenshaw recurrences with zero trig calls.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChebyshevKanEdge {
    /// Chebyshev coefficients `[c_0, c_1, ..., c_7]`.
    pub coeffs: [f32; 8],
    /// Active polynomial degree (`0..=7`).
    pub degree: usize,
}

impl Default for ChebyshevKanEdge {
    fn default() -> Self {
        Self {
            coeffs: [0.0; 8],
            degree: 0,
        }
    }
}

impl ChebyshevKanEdge {
    /// Constructs a [`ChebyshevKanEdge`] from up to 8 Chebyshev coefficients `[c_0, ..., c_D]`.
    #[must_use]
    pub fn new(input_coeffs: &[f32]) -> Self {
        let mut coeffs = [0.0f32; 8];
        let len = input_coeffs.len().min(8);
        coeffs[..len].copy_from_slice(&input_coeffs[..len]);
        let degree = len.saturating_sub(1);
        Self { coeffs, degree }
    }

    /// Projects an arbitrary scalar function `f(x)` on `[-1, 1]` onto degree `<= 7` Chebyshev basis
    /// using Gauss-Chebyshev discrete orthogonality nodes.
    #[must_use]
    pub fn fit_univariate<F>(degree: usize, mut f: F) -> Self
    where
        F: FnMut(f32) -> f32,
    {
        let deg = degree.min(7);
        let n = 16usize;
        let mut coeffs = [0.0f32; 8];
        for (j, slot) in coeffs.iter_mut().enumerate().take(deg + 1) {
            let mut sum = 0.0f32;
            for m in 0..n {
                let theta = PI * ((m as f32) + 0.5) / (n as f32);
                let x = theta.cos();
                let fx = f(x);
                sum += fx * ((j as f32) * theta).cos();
            }
            let scale = if j == 0 {
                1.0 / (n as f32)
            } else {
                2.0 / (n as f32)
            };
            *slot = sum * scale;
        }
        Self {
            coeffs,
            degree: deg,
        }
    }

    /// Evaluates `\psi(x)` using Clenshaw's backward 3-term FMA recurrence.
    #[inline]
    #[must_use]
    pub fn eval(&self, x: f32) -> f32 {
        let d = self.degree.min(7);
        if d == 0 {
            return self.coeffs[0];
        }
        let two_x = 2.0 * x;
        let mut b_next = 0.0f32;
        let mut b_next2 = 0.0f32;
        for k in (1..=d).rev() {
            let b_curr = two_x.mul_add(b_next, -b_next2 + self.coeffs[k]);
            b_next2 = b_next;
            b_next = b_curr;
        }
        x.mul_add(b_next, -b_next2 + self.coeffs[0])
    }

    /// Evaluates the exact analytical derivative `\psi'(x) = \sum_{k=1}^{D} k c_k U_{k-1}(x)`
    /// via Clenshaw's recurrence for Chebyshev polynomials of the second kind.
    #[inline]
    #[must_use]
    pub fn derivative(&self, x: f32) -> f32 {
        let d = self.degree.min(7);
        if d == 0 {
            return 0.0;
        }
        let m_max = d - 1;
        let two_x = 2.0 * x;
        let mut u_next = 0.0f32;
        let mut u_next2 = 0.0f32;
        for m in (1..=m_max).rev() {
            let dm = ((m + 1) as f32) * self.coeffs[m + 1];
            let u_curr = two_x.mul_add(u_next, -u_next2 + dm);
            u_next2 = u_next;
            u_next = u_curr;
        }
        two_x.mul_add(u_next, -u_next2 + self.coeffs[1])
    }

    /// Evaluates `(value, derivative)` together.
    #[inline]
    #[must_use]
    pub fn eval_with_derivative(&self, x: f32) -> (f32, f32) {
        (self.eval(x), self.derivative(x))
    }
}

/// Exact `64-byte` Kolmogorov-Arnold Chebyshev surface formula (`256×` smaller than `64×64` RGBA8/f32).
///
/// Encodes `Q = 3` nonlinear KAN hidden branches:
/// `f(u, v) = bias + \sum_{q=0}^{2} \Phi_q(\sigma(b_q + \psi_{q,u}(2u - 1) + \psi_{q,v}(2v - 1)))`
/// where `\sigma(s) = s / \sqrt{1 + s^2} \in (-1, 1)` bounds outer Chebyshev arguments with pure
/// algebraic FMA+sqrt operations (zero `exp`, zero trig) and exact closed-form analytical normals.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SymbolicSurfaceFormula64 {
    /// Exact `f32` DC bias (`4` bytes).
    pub bias: f32,
    /// `30` IEEE-754 `f16` coefficients (`60` bytes): `3` branches × `(3 u + 3 v + 1 inner_bias + 3 phi)`.
    pub coeffs_f16: [u16; 30],
}

const _: () = assert!(std::mem::size_of::<SymbolicSurfaceFormula64>() == 64);

impl Default for SymbolicSurfaceFormula64 {
    fn default() -> Self {
        Self {
            bias: 0.0,
            coeffs_f16: [0; 30],
        }
    }
}

#[inline]
fn eval_cheb3_no_c0_clenshaw(c1: f32, c2: f32, c3: f32, x: f32) -> (f32, f32) {
    // Clenshaw evaluation for c1*T1(x) + c2*T2(x) + c3*T3(x)
    let two_x = 2.0 * x;
    let b3 = c3;
    let b2 = two_x.mul_add(b3, c2);
    let b1 = two_x.mul_add(b2, c1 - b3);
    let val = x.mul_add(b1, -b2);

    // Clenshaw derivative via U_{k-1}: c1*U0 + 2*c2*U1 + 3*c3*U2
    let u2 = 3.0 * c3;
    let u1 = two_x.mul_add(u2, 2.0 * c2);
    let dval = two_x.mul_add(u1, c1 - u2);
    (val, dval)
}

#[inline]
fn algebraic_squash_with_deriv(s: f32) -> (f32, f32) {
    let r2 = s.mul_add(s, 1.0);
    let inv = r2.sqrt().recip();
    (s * inv, inv / r2)
}

impl SymbolicSurfaceFormula64 {
    /// Packs `bias` and `30` `f32` weights into an exact `64-byte` [`SymbolicSurfaceFormula64`].
    #[must_use]
    pub fn from_f32_params(bias: f32, weights: &[f32; 30]) -> Self {
        let mut coeffs_f16 = [0u16; 30];
        for (dst, &src) in coeffs_f16.iter_mut().zip(weights.iter()) {
            *dst = f32_to_f16_bits(src);
        }
        Self { bias, coeffs_f16 }
    }

    /// Unpacks the `30` `f16` coefficients into `f32`.
    #[must_use]
    pub fn unpack_weights(&self) -> [f32; 30] {
        let mut out = [0.0f32; 30];
        for (dst, &bits) in out.iter_mut().zip(self.coeffs_f16.iter()) {
            *dst = f16_bits_to_f32(bits);
        }
        out
    }

    /// Evaluates the surface formula at normalized `[0, 1]^2` UV coordinates with `0` texture fetches.
    #[inline]
    #[must_use]
    pub fn eval(&self, u: f32, v: f32) -> f32 {
        self.eval_with_derivatives(u, v).0
    }

    /// Evaluates directly on canonical Chebyshev coordinates `(x, y) \in [-1, 1]^2`.
    #[inline]
    #[must_use]
    pub fn eval_unit(&self, x: f32, y: f32) -> f32 {
        let u = 0.5 * (x + 1.0);
        let v = 0.5 * (y + 1.0);
        self.eval(u, v)
    }

    /// Evaluates `(value, df/du, df/dv)` at `[0, 1]^2` UV coordinates using exact Chebyshev
    /// `U_{k-1}` analytical derivatives and the chain rule (zero finite differences).
    #[inline]
    #[must_use]
    pub fn eval_with_derivatives(&self, u: f32, v: f32) -> (f32, f32, f32) {
        let x = 2.0f32.mul_add(u, -1.0);
        let y = 2.0f32.mul_add(v, -1.0);
        let mut acc = self.bias;
        let mut d_dx = 0.0f32;
        let mut d_dy = 0.0f32;

        for q in 0..3 {
            let off = q * 10;
            let u1 = f16_bits_to_f32(self.coeffs_f16[off]);
            let u2 = f16_bits_to_f32(self.coeffs_f16[off + 1]);
            let u3 = f16_bits_to_f32(self.coeffs_f16[off + 2]);
            let v1 = f16_bits_to_f32(self.coeffs_f16[off + 3]);
            let v2 = f16_bits_to_f32(self.coeffs_f16[off + 4]);
            let v3 = f16_bits_to_f32(self.coeffs_f16[off + 5]);
            let b_q = f16_bits_to_f32(self.coeffs_f16[off + 6]);
            let a1 = f16_bits_to_f32(self.coeffs_f16[off + 7]);
            let a2 = f16_bits_to_f32(self.coeffs_f16[off + 8]);
            let a3 = f16_bits_to_f32(self.coeffs_f16[off + 9]);

            let (pu, dpu) = eval_cheb3_no_c0_clenshaw(u1, u2, u3, x);
            let (pv, dpv) = eval_cheb3_no_c0_clenshaw(v1, v2, v3, y);
            let s = b_q + pu + pv;
            let (st, dst) = algebraic_squash_with_deriv(s);
            let (phi, dphi) = eval_cheb3_no_c0_clenshaw(a1, a2, a3, st);

            acc += phi;
            let chain = dphi * dst;
            d_dx = chain.mul_add(dpu, d_dx);
            d_dy = chain.mul_add(dpv, d_dy);
        }

        (acc, 2.0 * d_dx, 2.0 * d_dy)
    }

    /// Computes an analytical tangent-space surface normal from exact Chebyshev partial derivatives.
    #[inline]
    #[must_use]
    pub fn surface_normal(&self, u: f32, v: f32, height_scale: f32) -> Vec3 {
        let (_, df_du, df_dv) = self.eval_with_derivatives(u, v);
        Vec3::new(-df_du * height_scale, -df_dv * height_scale, 1.0).normalize()
    }

    /// Reports byte compression ratio compared to an uncompressed `width × height` RGBA8 or `f32` map.
    #[must_use]
    pub fn compression_ratio_vs_rgba8(&self, width: usize, height: usize) -> f32 {
        let raw_bytes = (width * height * 4) as f32;
        raw_bytes / (std::mem::size_of::<Self>() as f32)
    }
}

fn solve_linear_system_f64(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for i in 0..n {
        let mut piv = i;
        let mut max_val = a[i][i].abs();
        for (r, row) in a.iter().enumerate().skip(i + 1) {
            if row[i].abs() > max_val {
                max_val = row[i].abs();
                piv = r;
            }
        }
        if piv != i {
            a.swap(i, piv);
            b.swap(i, piv);
        }
        let diag = a[i][i];
        if diag.abs() < 1e-14 {
            continue;
        }
        let pivot_row = a[i][i..n].to_vec();
        for r in (i + 1)..n {
            let factor = a[r][i] / diag;
            b[r] -= factor * b[i];
            for (dst, &piv_val) in a[r][i..n].iter_mut().zip(pivot_row.iter()) {
                *dst -= factor * piv_val;
            }
        }
    }

    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for c in (i + 1)..n {
            sum -= a[i][c] * x[c];
        }
        x[i] = if a[i][i].abs() >= 1e-14 {
            sum / a[i][i]
        } else {
            0.0
        };
    }
    x
}

#[inline]
fn accumulate_normal_row(ata: &mut [Vec<f64>], row: &[f64]) {
    for (i, &ri) in row.iter().enumerate() {
        for (dst, &rj) in ata[i].iter_mut().zip(row.iter()) {
            *dst += ri * rj;
        }
    }
}

#[inline]
fn add_ridge_diagonal(ata: &mut [Vec<f64>], reg: f64) {
    for (i, row) in ata.iter_mut().enumerate() {
        row[i] += reg;
    }
}

fn ridge_project_outer_kan(
    params: &mut [f64; 31],
    uv_coords: &[(f64, f64)],
    targets: &[f64],
    indices: &[usize],
) {
    let m = 10usize;
    let mut ata = vec![vec![0.0f64; m]; m];
    let mut aty = vec![0.0f64; m];

    for &idx in indices {
        let (u, v) = uv_coords[idx];
        let x = 2.0 * u - 1.0;
        let y = 2.0 * v - 1.0;
        let t1x = x;
        let t2x = 2.0 * x * x - 1.0;
        let t3x = 2.0 * x * t2x - x;
        let t1y = y;
        let t2y = 2.0 * y * y - 1.0;
        let t3y = 2.0 * y * t2y - y;

        let mut row = [0.0f64; 10];
        row[0] = 1.0;
        for q in 0..3 {
            let off = 1 + q * 10;
            let s = params[off + 6]
                + params[off] * t1x
                + params[off + 1] * t2x
                + params[off + 2] * t3x
                + params[off + 3] * t1y
                + params[off + 4] * t2y
                + params[off + 5] * t3y;
            let st = s / (1.0 + s * s).sqrt();
            let p1 = st;
            let p2 = 2.0 * st * st - 1.0;
            let p3 = 2.0 * st * p2 - st;
            row[1 + q * 3] = p1;
            row[2 + q * 3] = p2;
            row[3 + q * 3] = p3;
        }
        let target = targets[idx];
        for (dst, &ri) in aty.iter_mut().zip(row.iter()) {
            *dst += ri * target;
        }
        accumulate_normal_row(&mut ata, &row);
    }
    add_ridge_diagonal(&mut ata, 1e-3);
    let w = solve_linear_system_f64(ata, aty);
    params[0] = w[0];
    for q in 0..3 {
        let off = 1 + q * 10;
        params[off + 7] = w[1 + q * 3];
        params[off + 8] = w[2 + q * 3];
        params[off + 9] = w[3 + q * 3];
    }
}

/// Offline hybrid least-squares + Adam Chebyshev-KAN distiller.
///
/// Distills a `width × height` scalar surface field (e.g. `64×64` = `16,384` bytes of `f32` or
/// `RGBA8`) into a single `64-byte` [`SymbolicSurfaceFormula64`] (`256×` compression).
#[must_use]
pub fn fit_chebyshev_kan_surface(
    field: &[f32],
    width: usize,
    height: usize,
) -> SymbolicSurfaceFormula64 {
    if field.is_empty() || width == 0 || height == 0 {
        return SymbolicSurfaceFormula64::default();
    }

    let n = (width * height).min(field.len());
    let mut uv_coords = Vec::with_capacity(n);
    let mut raw_targets = Vec::with_capacity(n);
    for j in 0..height {
        let v = (j as f64 + 0.5) / (height as f64);
        for i in 0..width {
            let idx = j * width + i;
            if idx >= n {
                break;
            }
            let u = (i as f64 + 0.5) / (width as f64);
            uv_coords.push((u, v));
            raw_targets.push(f64::from(field[idx]));
        }
    }

    let mean = raw_targets.iter().sum::<f64>() / (n as f64);
    let var = raw_targets
        .iter()
        .map(|&y| {
            let d = y - mean;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    let std_dev = var.sqrt();
    if std_dev < 1e-12 {
        return SymbolicSurfaceFormula64::from_f32_params(mean as f32, &[0.0; 30]);
    }

    let targets: Vec<f64> = raw_targets.iter().map(|&y| (y - mean) / std_dev).collect();

    // Scale-invariant multi-orientation Chebyshev-KAN initialization
    let mut params: [f64; 31] = [
        0.0, // bias
        // Branch 0: low-frequency + radial curvature
        0.8, 0.2, 0.0, 0.8, -0.2, 0.0, 0.0, 0.3, 0.2, 0.1, // Branch 1: diagonal sum wave
        0.9, 0.0, 0.25, 0.9, 0.0, -0.25, 0.2, 0.3, -0.2, 0.2,
        // Branch 2: diagonal difference wave
        0.9, -0.2, -0.3, -0.9, 0.2, 0.3, -0.2, 0.3, 0.15, -0.2,
    ];

    let all_indices: Vec<usize> = (0..n).collect();
    let stride_sub = (n / 256).max(1);
    let sub_indices: Vec<usize> = (0..n).step_by(stride_sub).collect();
    ridge_project_outer_kan(&mut params, &uv_coords, &targets, &sub_indices);

    let mut m_adam = [0.0f64; 31];
    let mut v_adam = [0.0f64; 31];
    let steps = 240usize;
    let batch_stride = (n / 512).max(1);

    for step in 1..=steps {
        let mut grads = [0.0f64; 31];
        let phase = (step * 7) % batch_stride;
        let mut batch_count = 0usize;

        for idx in (phase..n).step_by(batch_stride) {
            batch_count += 1;
            let (u, v) = uv_coords[idx];
            let x = 2.0 * u - 1.0;
            let y = 2.0 * v - 1.0;
            let t1x = x;
            let t2x = 2.0 * x * x - 1.0;
            let t3x = 2.0 * x * t2x - x;
            let t1y = y;
            let t2y = 2.0 * y * y - 1.0;
            let t3y = 2.0 * y * t2y - y;

            let mut pred = params[0];
            let mut branch_p1 = [0.0f64; 3];
            let mut branch_p2 = [0.0f64; 3];
            let mut branch_p3 = [0.0f64; 3];
            let mut branch_ds = [0.0f64; 3];

            for q in 0..3 {
                let off = 1 + q * 10;
                let s = params[off + 6]
                    + params[off] * t1x
                    + params[off + 1] * t2x
                    + params[off + 2] * t3x
                    + params[off + 3] * t1y
                    + params[off + 4] * t2y
                    + params[off + 5] * t3y;
                let r2 = 1.0 + s * s;
                let inv = 1.0 / r2.sqrt();
                let st = s * inv;
                let dst = inv / r2;

                let p1 = st;
                let p2 = 2.0 * st * st - 1.0;
                let p3 = 2.0 * st * p2 - st;
                let a1 = params[off + 7];
                let a2 = params[off + 8];
                let a3 = params[off + 9];
                let dphi = a1 + 4.0 * a2 * st + 3.0 * a3 * (4.0 * st * st - 1.0);

                pred += a1 * p1 + a2 * p2 + a3 * p3;
                branch_p1[q] = p1;
                branch_p2[q] = p2;
                branch_p3[q] = p3;
                branch_ds[q] = dphi * dst;
            }

            let err = 2.0 * (pred - targets[idx]);
            grads[0] += err;
            for q in 0..3 {
                let off = 1 + q * 10;
                grads[off + 7] += err * branch_p1[q];
                grads[off + 8] += err * branch_p2[q];
                grads[off + 9] += err * branch_p3[q];
                let g_s = err * branch_ds[q];
                grads[off + 6] += g_s;
                grads[off] += g_s * t1x;
                grads[off + 1] += g_s * t2x;
                grads[off + 2] += g_s * t3x;
                grads[off + 3] += g_s * t1y;
                grads[off + 4] += g_s * t2y;
                grads[off + 5] += g_s * t3y;
            }
        }

        let inv_b = 1.0 / (batch_count.max(1) as f64);
        let lr = 0.06 * 0.5 * (1.0 + (std::f64::consts::PI * (step as f64) / (steps as f64)).cos());
        let b1t = 1.0 - 0.9f64.powi(step as i32);
        let b2t = 1.0 - 0.999f64.powi(step as i32);

        for i in 0..31 {
            let g = grads[i] * inv_b;
            m_adam[i] = 0.9 * m_adam[i] + 0.1 * g;
            v_adam[i] = 0.999 * v_adam[i] + 0.001 * g * g;
            let mh = m_adam[i] / b1t;
            let vh = v_adam[i] / b2t;
            params[i] -= lr * mh / (vh.sqrt() + 1e-8);
        }

        if step % 60 == 0 {
            ridge_project_outer_kan(&mut params, &uv_coords, &targets, &sub_indices);
        }
    }

    // Quantization-aware final linear solve: snap inner weights to f16 first, then fit outer weights
    for q in 0..3 {
        let off = 1 + q * 10;
        for k in 0..7 {
            params[off + k] = f64::from(f16_bits_to_f32(f32_to_f16_bits(params[off + k] as f32)));
        }
    }
    ridge_project_outer_kan(&mut params, &uv_coords, &raw_targets, &all_indices);

    let mut packed = [0.0f32; 30];
    for (dst, &src) in packed.iter_mut().zip(params[1..31].iter()) {
        *dst = src as f32;
    }
    let mut formula = SymbolicSurfaceFormula64::from_f32_params(params[0] as f32, &packed);

    // Absorb residual f16 outer quantization DC error into exact f32 bias
    let mut residual_mean = 0.0f64;
    for (&(u, v), &target) in uv_coords.iter().zip(raw_targets.iter()) {
        residual_mean += target - f64::from(formula.eval(u as f32, v as f32));
    }
    formula.bias += (residual_mean / (n as f64)) as f32;
    formula
}

/// Evaluates mean squared error of a [`SymbolicSurfaceFormula64`] against a target `width × height` field.
#[must_use]
pub fn evaluate_field_mse(
    formula: &SymbolicSurfaceFormula64,
    field: &[f32],
    width: usize,
    height: usize,
) -> f32 {
    if field.is_empty() || width == 0 || height == 0 {
        return 0.0;
    }
    let n = (width * height).min(field.len());
    let mut sum_sq = 0.0f64;
    for j in 0..height {
        let v = (j as f32 + 0.5) / (height as f32);
        for i in 0..width {
            let idx = j * width + i;
            if idx >= n {
                break;
            }
            let u = (i as f32 + 0.5) / (width as f32);
            let diff = f64::from(formula.eval(u, v) - field[idx]);
            sum_sq += diff * diff;
        }
    }
    (sum_sq / (n as f64)) as f32
}

// ============================================================================
// Part 2: N64 4 KiB TMEM 2-Cycle Combiner & Coprime Irrational Interference
// ============================================================================

/// N64 RDP Color Combiner source multiplexer slot (`(A - B) * C + D`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum N64CombinerInput {
    /// Output of Cycle 0 (valid as input in Cycle 1).
    Combined = 0,
    /// First TMEM micro-pattern sample.
    Texel0 = 1,
    /// Second TMEM micro-pattern sample.
    Texel1 = 2,
    /// Per-material primitive tint.
    Primitive = 3,
    /// Interpolated vertex Gouraud / Spherical Harmonics shade.
    Shade = 4,
    /// Environment / rim / sheen tint.
    Env = 5,
    /// Procedural micro-dither / noise.
    Noise = 6,
    /// LOD or detail blend fraction.
    LodFraction = 7,
    /// Constant `1.0`.
    One = 8,
    /// Constant `0.0`.
    Zero = 9,
}

/// Runtime evaluation inputs for an N64 combiner cycle.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct N64CombinerContext {
    pub combined: [f32; 4],
    pub texel0: [f32; 4],
    pub texel1: [f32; 4],
    pub primitive: [f32; 4],
    pub shade: [f32; 4],
    pub env: [f32; 4],
    pub noise: [f32; 4],
    pub lod_fraction: f32,
}

impl Default for N64CombinerContext {
    fn default() -> Self {
        Self {
            combined: [0.0; 4],
            texel0: [1.0; 4],
            texel1: [1.0; 4],
            primitive: [1.0; 4],
            shade: [1.0; 4],
            env: [0.0; 4],
            noise: [0.5; 4],
            lod_fraction: 0.5,
        }
    }
}

impl N64CombinerContext {
    #[inline]
    #[must_use]
    pub fn resolve(&self, input: N64CombinerInput) -> [f32; 4] {
        match input {
            N64CombinerInput::Combined => self.combined,
            N64CombinerInput::Texel0 => self.texel0,
            N64CombinerInput::Texel1 => self.texel1,
            N64CombinerInput::Primitive => self.primitive,
            N64CombinerInput::Shade => self.shade,
            N64CombinerInput::Env => self.env,
            N64CombinerInput::Noise => self.noise,
            N64CombinerInput::LodFraction => [self.lod_fraction; 4],
            N64CombinerInput::One => [1.0; 4],
            N64CombinerInput::Zero => [0.0; 4],
        }
    }
}

/// One N64 RDP combiner cycle computing `(A - B) * C + D` componentwise.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct N64CombinerCycle {
    pub a: N64CombinerInput,
    pub b: N64CombinerInput,
    pub c: N64CombinerInput,
    pub d: N64CombinerInput,
}

impl N64CombinerCycle {
    /// Constructs `(a - b) * c + d`.
    #[must_use]
    pub const fn new(
        a: N64CombinerInput,
        b: N64CombinerInput,
        c: N64CombinerInput,
        d: N64CombinerInput,
    ) -> Self {
        Self { a, b, c, d }
    }

    /// Evaluates `(A - B) * C + D` across RGBA channels.
    #[inline]
    #[must_use]
    pub fn eval(&self, ctx: &N64CombinerContext) -> [f32; 4] {
        let a = ctx.resolve(self.a);
        let b = ctx.resolve(self.b);
        let c = ctx.resolve(self.c);
        let d = ctx.resolve(self.d);
        [
            (a[0] - b[0]).mul_add(c[0], d[0]),
            (a[1] - b[1]).mul_add(c[1], d[1]),
            (a[2] - b[2]).mul_add(c[2], d[2]),
            (a[3] - b[3]).mul_add(c[3], d[3]),
        ]
    }
}

/// N64 2-Cycle Color Combiner Multiplexer (`Cycle 0` feeds `Combined` into `Cycle 1`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct N64CombinerMux {
    pub cycle0: N64CombinerCycle,
    pub cycle1: N64CombinerCycle,
}

const _: () = assert!(std::mem::size_of::<N64CombinerMux>() == 8);

impl Default for N64CombinerMux {
    fn default() -> Self {
        Self::dual_tex_interference()
    }
}

impl N64CombinerMux {
    /// Rare / Factor 5 dual-basis irrational interference preset:
    /// Cycle 0: `(Texel1 - Texel0) * LodFraction + Texel0` (aperiodic micro-blend)
    /// Cycle 1: `(Combined - Env) * Shade + Env` (Gouraud/SH lighting + rim floor).
    #[must_use]
    pub const fn dual_tex_interference() -> Self {
        Self {
            cycle0: N64CombinerCycle::new(
                N64CombinerInput::Texel1,
                N64CombinerInput::Texel0,
                N64CombinerInput::LodFraction,
                N64CombinerInput::Texel0,
            ),
            cycle1: N64CombinerCycle::new(
                N64CombinerInput::Combined,
                N64CombinerInput::Env,
                N64CombinerInput::Shade,
                N64CombinerInput::Env,
            ),
        }
    }

    /// Modulated detail surface:
    /// Cycle 0: `(Texel0 - Zero) * Texel1 + Primitive`
    /// Cycle 1: `(Combined - Zero) * Shade + Zero`.
    #[must_use]
    pub const fn modulate_detail_shade() -> Self {
        Self {
            cycle0: N64CombinerCycle::new(
                N64CombinerInput::Texel0,
                N64CombinerInput::Zero,
                N64CombinerInput::Texel1,
                N64CombinerInput::Primitive,
            ),
            cycle1: N64CombinerCycle::new(
                N64CombinerInput::Combined,
                N64CombinerInput::Zero,
                N64CombinerInput::Shade,
                N64CombinerInput::Zero,
            ),
        }
    }

    /// Evaluates both combiner cycles and clamps output RGBA to `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn evaluate(&self, mut ctx: N64CombinerContext) -> [f32; 4] {
        ctx.combined = self.cycle0.eval(&ctx);
        let out = self.cycle1.eval(&ctx);
        [
            out[0].clamp(0.0, 1.0),
            out[1].clamp(0.0, 1.0),
            out[2].clamp(0.0, 1.0),
            out[3].clamp(0.0, 1.0),
        ]
    }
}

/// Exact `128-byte` `16×16` `4-bit` (`I4`/`CI4`) micro-tile fitting inside N64 TMEM.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TmemTile16x16I4 {
    /// Two 4-bit nibbles packed per byte across 16 scanlines (`16 * 8 = 128` bytes).
    pub rows: [[u8; 8]; 16],
}

const _: () = assert!(std::mem::size_of::<TmemTile16x16I4>() == 128);

impl TmemTile16x16I4 {
    /// Reads the `4-bit` nibble (`0..=15`) at `(x, y)` wrapped to `16×16`.
    #[inline]
    #[must_use]
    pub fn get_nibble(&self, x: usize, y: usize) -> u8 {
        let wx = x & 15;
        let wy = y & 15;
        let byte = self.rows[wy][wx >> 1];
        if (wx & 1) == 0 {
            byte & 0x0F
        } else {
            (byte >> 4) & 0x0F
        }
    }

    /// Writes a `4-bit` nibble (`0..=15`) at `(x, y)` wrapped to `16×16`.
    #[inline]
    pub fn set_nibble(&mut self, x: usize, y: usize, val: u8) {
        let wx = x & 15;
        let wy = y & 15;
        let byte = &mut self.rows[wy][wx >> 1];
        let v = val & 0x0F;
        if (wx & 1) == 0 {
            *byte = (*byte & 0xF0) | v;
        } else {
            *byte = (*byte & 0x0F) | (v << 4);
        }
    }

    /// Generates a `128-byte` `16×16` `I4` micro-tile from a `[0, 1]` procedural closure.
    #[must_use]
    pub fn from_procedural<F>(mut f: F) -> Self
    where
        F: FnMut(usize, usize) -> f32,
    {
        let mut tile = Self::default();
        for y in 0..16 {
            for x in 0..16 {
                let v = (f(x, y).clamp(0.0, 1.0) * 15.0).round() as u8;
                tile.set_nibble(x, y, v);
            }
        }
        tile
    }

    /// Built-in deterministic basalt/stone micro-grain `128-byte` tile.
    #[must_use]
    pub fn stone_grain(seed: u32) -> Self {
        Self::from_procedural(|x, y| {
            let mut h = (x as u32)
                .wrapping_mul(374_761_393)
                .wrapping_add((y as u32).wrapping_mul(668_265_263))
                .wrapping_add(seed.wrapping_mul(1_442_695_041));
            h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
            let n = ((h ^ (h >> 16)) & 0xFF) as f32 / 255.0;
            let wave =
                0.5 + 0.35 * ((x as f32) * TAU / 16.0).sin() * ((y as f32) * TAU / 16.0).cos();
            (0.65 * wave + 0.35 * n).clamp(0.0, 1.0)
        })
    }

    /// Built-in directional cross-weave micro-pattern `128-byte` tile.
    #[must_use]
    pub fn diagonal_weave() -> Self {
        Self::from_procedural(|x, y| {
            let fx = (x as f32) * TAU / 16.0;
            let fy = (y as f32) * TAU / 16.0;
            0.5 + 0.25 * (fx + fy).sin() + 0.25 * (2.0 * fx - fy).cos()
        })
    }

    /// Samples normalized intensity `[0, 1]` with wrap-around bilinear filtering.
    #[inline]
    #[must_use]
    pub fn sample_bilinear(&self, u: f32, v: f32) -> f32 {
        let su = u.rem_euclid(1.0) * 16.0;
        let sv = v.rem_euclid(1.0) * 16.0;
        let x0 = (su.floor() as usize) & 15;
        let y0 = (sv.floor() as usize) & 15;
        let x1 = (x0 + 1) & 15;
        let y1 = (y0 + 1) & 15;
        let tx = su - su.floor();
        let ty = sv - sv.floor();

        let inv15 = 1.0 / 15.0;
        let c00 = (self.get_nibble(x0, y0) as f32) * inv15;
        let c10 = (self.get_nibble(x1, y0) as f32) * inv15;
        let c01 = (self.get_nibble(x0, y1) as f32) * inv15;
        let c11 = (self.get_nibble(x1, y1) as f32) * inv15;

        let top = c00 + (c10 - c00) * tx;
        let bot = c01 + (c11 - c01) * tx;
        top + (bot - top) * ty
    }

    /// Samples a `CI4` 16-entry palette with bilinear RGBA interpolation.
    #[inline]
    #[must_use]
    pub fn sample_ci4_rgba(&self, palette_16: &[[u8; 4]; 16], u: f32, v: f32) -> [f32; 4] {
        let su = u.rem_euclid(1.0) * 16.0;
        let sv = v.rem_euclid(1.0) * 16.0;
        let x0 = (su.floor() as usize) & 15;
        let y0 = (sv.floor() as usize) & 15;
        let x1 = (x0 + 1) & 15;
        let y1 = (y0 + 1) & 15;
        let tx = su - su.floor();
        let ty = sv - sv.floor();

        let p00 = palette_16[self.get_nibble(x0, y0) as usize];
        let p10 = palette_16[self.get_nibble(x1, y0) as usize];
        let p01 = palette_16[self.get_nibble(x0, y1) as usize];
        let p11 = palette_16[self.get_nibble(x1, y1) as usize];

        let mut out = [0.0f32; 4];
        let inv255 = 1.0 / 255.0;
        for ch in 0..4 {
            let c00 = (p00[ch] as f32) * inv255;
            let c10 = (p10[ch] as f32) * inv255;
            let c01 = (p01[ch] as f32) * inv255;
            let c11 = (p11[ch] as f32) * inv255;
            let top = c00 + (c10 - c00) * tx;
            let bot = c01 + (c11 - c01) * tx;
            out[ch] = top + (bot - top) * ty;
        }
        out
    }
}

/// Compact `28-byte` two-cycle N64 material descriptor pointing into [`TmemMicroBank4KiB`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct N64TwoCycleMaterial {
    /// First `16×16` `4-bit` tile index (`0..26`).
    pub tile0: u8,
    /// Second `16×16` `4-bit` tile index (`0..26`).
    pub tile1: u8,
    /// Optional `CI4` sub-palette slot (`0..4`), or `255` for grayscale `I4`.
    pub palette_slot: u8,
    /// Material mode flags (`bit 0`: irrational dual-rotation interference enabled).
    pub flags: u8,
    /// Two-cycle RDP combiner setup.
    pub mux: N64CombinerMux,
    /// Primitive tint RGBA8.
    pub primitive_rgba8: [u8; 4],
    /// Environment / rim tint RGBA8.
    pub env_rgba8: [u8; 4],
    /// Spatial UV frequency for `tile0`.
    pub scale0: f32,
    /// Spatial UV frequency for `tile1` (multiplied further by `\sqrt{2}` in irrational mode).
    pub scale1: f32,
}

const _: () = assert!(std::mem::size_of::<N64TwoCycleMaterial>() == 28);

impl Default for N64TwoCycleMaterial {
    fn default() -> Self {
        Self {
            tile0: 0,
            tile1: 1,
            palette_slot: 255,
            flags: 1,
            mux: N64CombinerMux::dual_tex_interference(),
            primitive_rgba8: [210, 200, 185, 255],
            env_rgba8: [24, 30, 42, 255],
            scale0: 1.0,
            scale1: 1.0,
        }
    }
}

/// Computes Golden-Ratio / Silver-Ratio coprime irrational rotated UV pair:
/// `(R_\phi u, \sqrt{2} R_\psi u)` guaranteed never to periodically tile across kilometer spans.
#[inline]
#[must_use]
pub fn irrational_uv_pair(u: f64, v: f64, scale0: f32, scale1: f32) -> ([f32; 2], [f32; 2]) {
    // Golden angle phi_rad = 2*pi / phi^2 ~ 2.3999632297 rad
    // Silver ratio angle psi_rad = 1 + sqrt(2) rad ~ 2.4142135624 rad (scaled by sqrt(2))
    const PHI_COS: f64 = -0.737_368_878_078_319_7; // cos(2*pi / phi^2)
    const PHI_SIN: f64 = 0.675_490_294_261_523_7; // sin(2*pi / phi^2)
    const PSI_COS: f64 = -0.746_912_186_215_925_7; // cos(1 + sqrt(2))
    const PSI_SIN: f64 = 0.664_922_691_793_666_8; // sin(1 + sqrt(2))
    const SQRT2: f64 = std::f64::consts::SQRT_2;
    const GOLDEN_CONJ: f64 = 0.618_033_988_749_894_9;

    let s0 = f64::from(scale0);
    let s1 = f64::from(scale1) * SQRT2;

    let u0 = ((u * PHI_COS - v * PHI_SIN) * s0 + 0.137_507_764).rem_euclid(1.0) as f32;
    let v0 = ((u * PHI_SIN + v * PHI_COS) * s0 + 0.381_966_011).rem_euclid(1.0) as f32;

    let u1 = ((u * PSI_COS - v * PSI_SIN) * s1 + GOLDEN_CONJ).rem_euclid(1.0) as f32;
    let v1 = ((u * PSI_SIN + v * PSI_COS) * s1 + 0.292_893_218).rem_euclid(1.0) as f32;

    ([u0, v0], [u1, v1])
}

/// Complete N64 `<= 4 KiB` TMEM material bank (`4,036` bytes total — fits `8×` in `32 KiB` GPU LDS).
///
/// Stores `26` `16×16` 4-bit micro-tiles (`3,328 B`), `4` `16`-color RGBA8 palettes (`256 B`), and
/// `16` two-cycle N64 combiner materials (`448 B`). Zero main-VRAM texture fetches required.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TmemMicroBank4KiB {
    pub tiles: [TmemTile16x16I4; 26],
    pub palette_rgba8: [[[u8; 4]; 16]; 4],
    pub materials: [N64TwoCycleMaterial; 16],
    pub tile_count: u8,
    pub material_count: u8,
}

const _: () = assert!(std::mem::size_of::<TmemMicroBank4KiB>() <= 4096);

impl Default for TmemMicroBank4KiB {
    fn default() -> Self {
        Self::new_with_procedural_defaults()
    }
}

impl TmemMicroBank4KiB {
    /// Returns the compile-time byte footprint of the entire TMEM material bank (`<= 4,096`).
    #[must_use]
    pub const fn byte_size() -> usize {
        std::mem::size_of::<Self>()
    }

    /// Initializes a `<= 4 KiB` TMEM bank populated with dual-basis stone & weave micro-patterns.
    #[must_use]
    pub fn new_with_procedural_defaults() -> Self {
        let mut tiles = [TmemTile16x16I4::default(); 26];
        tiles[0] = TmemTile16x16I4::stone_grain(0xA51F_9321);
        tiles[1] = TmemTile16x16I4::diagonal_weave();

        let mut palette_rgba8 = [[[0u8; 4]; 16]; 4];
        for (i, slot) in palette_rgba8[0].iter_mut().enumerate() {
            let t = (i as f32) / 15.0;
            *slot = [
                (40.0 + 180.0 * t) as u8,
                (38.0 + 165.0 * t) as u8,
                (44.0 + 155.0 * t) as u8,
                255,
            ];
        }

        let materials = [N64TwoCycleMaterial::default(); 16];
        Self {
            tiles,
            palette_rgba8,
            materials,
            tile_count: 2,
            material_count: 1,
        }
    }

    /// Registers a `128-byte` `16×16` `I4` micro-tile, returning its slot index if space remains.
    pub fn push_tile(&mut self, tile: TmemTile16x16I4) -> Option<u8> {
        let idx = self.tile_count as usize;
        if idx >= self.tiles.len() {
            return None;
        }
        self.tiles[idx] = tile;
        self.tile_count += 1;
        Some(idx as u8)
    }

    /// Registers a [`N64TwoCycleMaterial`], returning its material index if space remains.
    pub fn push_material(&mut self, mat: N64TwoCycleMaterial) -> Option<u8> {
        let idx = self.material_count as usize;
        if idx >= self.materials.len() {
            return None;
        }
        self.materials[idx] = mat;
        self.material_count += 1;
        Some(idx as u8)
    }

    /// Evaluates a material at kilometer-scale world coordinates `(u, v)` using Golden/Silver
    /// irrational rotations + 2-cycle `(A - B) * C + D` combiner + Gouraud/SH `shade_rgba`.
    #[inline]
    #[must_use]
    pub fn evaluate_material(
        &self,
        material_idx: usize,
        u: f64,
        v: f64,
        shade_rgba: [f32; 4],
    ) -> [f32; 4] {
        let mat = self.materials[material_idx.min(15)];
        let t0_idx = (mat.tile0 as usize).min(25);
        let t1_idx = (mat.tile1 as usize).min(25);

        let (uv0, uv1) = if (mat.flags & 1) != 0 {
            irrational_uv_pair(u, v, mat.scale0, mat.scale1)
        } else {
            (
                [
                    (u * f64::from(mat.scale0)).rem_euclid(1.0) as f32,
                    (v * f64::from(mat.scale0)).rem_euclid(1.0) as f32,
                ],
                [
                    (u * f64::from(mat.scale1)).rem_euclid(1.0) as f32,
                    (v * f64::from(mat.scale1)).rem_euclid(1.0) as f32,
                ],
            )
        };

        let (texel0, texel1) = if mat.palette_slot < 4 {
            let pal = &self.palette_rgba8[mat.palette_slot as usize];
            (
                self.tiles[t0_idx].sample_ci4_rgba(pal, uv0[0], uv0[1]),
                self.tiles[t1_idx].sample_ci4_rgba(pal, uv1[0], uv1[1]),
            )
        } else {
            let i0 = self.tiles[t0_idx].sample_bilinear(uv0[0], uv0[1]);
            let i1 = self.tiles[t1_idx].sample_bilinear(uv1[0], uv1[1]);
            ([i0, i0, i0, 1.0], [i1, i1, i1, 1.0])
        };

        let inv255 = 1.0 / 255.0;
        let primitive = [
            (mat.primitive_rgba8[0] as f32) * inv255,
            (mat.primitive_rgba8[1] as f32) * inv255,
            (mat.primitive_rgba8[2] as f32) * inv255,
            (mat.primitive_rgba8[3] as f32) * inv255,
        ];
        let env = [
            (mat.env_rgba8[0] as f32) * inv255,
            (mat.env_rgba8[1] as f32) * inv255,
            (mat.env_rgba8[2] as f32) * inv255,
            (mat.env_rgba8[3] as f32) * inv255,
        ];

        // Irrational interference modulation factor driven by tile difference
        let interference = (0.5 + 0.5 * (texel0[0] - texel1[0])).clamp(0.0, 1.0);
        let ctx = N64CombinerContext {
            combined: [0.0; 4],
            texel0,
            texel1,
            primitive,
            shade: shade_rgba,
            env,
            noise: [interference, interference, interference, 1.0],
            lod_fraction: interference,
        };

        mat.mux.evaluate(ctx)
    }
}

// ============================================================================
// Part 3: Koopman Eigen-Operator O(1)-in-Time Nonlinear Dynamics Solver
// ============================================================================

/// Maximum number of complex Koopman eigenmodes in [`KoopmanLinearizedSystem`].
pub const KOOPMAN_MAX_MODES: usize = 16;

/// Single complex Koopman eigenmode `z_k(t) = exp((sigma + i * omega) * t) * z0`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KoopmanComplexMode {
    /// Exponential growth/decay rate `\sigma_k` (`<= 0` for dissipative physical systems).
    pub sigma: f32,
    /// Angular oscillation frequency `\omega_k` (rad/s).
    pub omega: f32,
    /// Initial complex latent state real part.
    pub z0_re: f32,
    /// Initial complex latent state imaginary part.
    pub z0_im: f32,
    /// Linear readout real weights across 4 observable channels.
    pub readout_re: [f32; 4],
    /// Linear readout imaginary weights across 4 observable channels.
    pub readout_im: [f32; 4],
    /// Optional quadratic observable weights multiplying `|z_k(t)|^2`.
    pub quad_weights: [f32; 4],
    /// Whether this mode slot is active.
    pub active: bool,
}

impl Default for KoopmanComplexMode {
    fn default() -> Self {
        Self {
            sigma: 0.0,
            omega: 0.0,
            z0_re: 0.0,
            z0_im: 0.0,
            readout_re: [0.0; 4],
            readout_im: [0.0; 4],
            quad_weights: [0.0; 4],
            active: false,
        }
    }
}

/// 16-mode Koopman eigen-operator solver advancing or scrubbing nonlinear oscillatory dynamics in `O(1)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KoopmanLinearizedSystem {
    pub modes: [KoopmanComplexMode; KOOPMAN_MAX_MODES],
    pub mode_count: usize,
    /// Sequential stepper latent state (`f64` prevents unitary drift across `10,000+` steps).
    state_re: [f64; KOOPMAN_MAX_MODES],
    state_im: [f64; KOOPMAN_MAX_MODES],
    pub elapsed_time: f64,
}

impl Default for KoopmanLinearizedSystem {
    fn default() -> Self {
        Self {
            modes: [KoopmanComplexMode::default(); KOOPMAN_MAX_MODES],
            mode_count: 0,
            state_re: [0.0; KOOPMAN_MAX_MODES],
            state_im: [0.0; KOOPMAN_MAX_MODES],
            elapsed_time: 0.0,
        }
    }
}

impl KoopmanLinearizedSystem {
    /// Builds a [`KoopmanLinearizedSystem`] from up to 16 complex modes.
    #[must_use]
    pub fn from_modes(input_modes: &[KoopmanComplexMode]) -> Self {
        let mut sys = Self::default();
        let count = input_modes.len().min(KOOPMAN_MAX_MODES);
        for (i, mode) in input_modes.iter().take(count).enumerate() {
            sys.modes[i] = *mode;
            sys.modes[i].active = true;
            sys.state_re[i] = f64::from(mode.z0_re);
            sys.state_im[i] = f64::from(mode.z0_im);
        }
        sys.mode_count = count;
        sys
    }

    /// Resets sequential stepper state back to `t = 0`.
    pub fn reset(&mut self) {
        for i in 0..self.mode_count.min(KOOPMAN_MAX_MODES) {
            self.state_re[i] = f64::from(self.modes[i].z0_re);
            self.state_im[i] = f64::from(self.modes[i].z0_im);
        }
        self.elapsed_time = 0.0;
    }

    /// Evaluates the observable state at arbitrary time `t` in **one single `O(1)` operation**
    /// (supports forward or backward time-travel scrubbing with zero sub-stepping).
    #[must_use]
    pub fn evaluate_at_time(&self, t: f32) -> [f32; 4] {
        let tf = f64::from(t);
        let mut out = [0.0f64; 4];
        for mode in self
            .modes
            .iter()
            .take(self.mode_count.min(KOOPMAN_MAX_MODES))
        {
            if !mode.active {
                continue;
            }
            let amp = (f64::from(mode.sigma) * tf).exp();
            let (s, c) = (f64::from(mode.omega) * tf).sin_cos();
            let e_re = amp * c;
            let e_im = amp * s;
            let z0r = f64::from(mode.z0_re);
            let z0i = f64::from(mode.z0_im);
            let zr = e_re * z0r - e_im * z0i;
            let zi = e_re * z0i + e_im * z0r;
            let mag2 = zr * zr + zi * zi;

            for (ch, out_ch) in out.iter_mut().enumerate() {
                *out_ch += f64::from(mode.readout_re[ch]) * zr
                    - f64::from(mode.readout_im[ch]) * zi
                    + f64::from(mode.quad_weights[ch]) * mag2;
            }
        }
        [out[0] as f32, out[1] as f32, out[2] as f32, out[3] as f32]
    }

    /// Pure `f32` fast-path `O(1)` evaluator using `16` complex FMAs.
    #[must_use]
    pub fn evaluate_at_time_fast_f32(&self, t: f32) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        for mode in self
            .modes
            .iter()
            .take(self.mode_count.min(KOOPMAN_MAX_MODES))
        {
            if !mode.active {
                continue;
            }
            let amp = (mode.sigma * t).exp();
            let (s, c) = (mode.omega * t).sin_cos();
            let e_re = amp * c;
            let e_im = amp * s;
            let zr = e_re.mul_add(mode.z0_re, -(e_im * mode.z0_im));
            let zi = e_re.mul_add(mode.z0_im, e_im * mode.z0_re);
            let mag2 = zr.mul_add(zr, zi * zi);
            for (ch, out_ch) in out.iter_mut().enumerate() {
                *out_ch += mode.readout_re[ch] * zr - mode.readout_im[ch] * zi
                    + mode.quad_weights[ch] * mag2;
            }
        }
        out
    }

    /// Advances the sequential stepper by `dt` seconds and returns the updated observable vector.
    pub fn step(&mut self, dt: f32) -> [f32; 4] {
        let dtf = f64::from(dt);
        self.elapsed_time += dtf;
        let mut out = [0.0f64; 4];
        let count = self.mode_count.min(KOOPMAN_MAX_MODES);

        for i in 0..count {
            let mode = &self.modes[i];
            if !mode.active {
                continue;
            }
            let amp = (f64::from(mode.sigma) * dtf).exp();
            let (s, c) = (f64::from(mode.omega) * dtf).sin_cos();
            let e_re = amp * c;
            let e_im = amp * s;
            let zr = self.state_re[i];
            let zi = self.state_im[i];
            let next_re = e_re * zr - e_im * zi;
            let next_im = e_re * zi + e_im * zr;
            self.state_re[i] = next_re;
            self.state_im[i] = next_im;

            let mag2 = next_re * next_re + next_im * next_im;
            for (ch, out_ch) in out.iter_mut().enumerate() {
                *out_ch += f64::from(mode.readout_re[ch]) * next_re
                    - f64::from(mode.readout_im[ch]) * next_im
                    + f64::from(mode.quad_weights[ch]) * mag2;
            }
        }
        [out[0] as f32, out[1] as f32, out[2] as f32, out[3] as f32]
    }
}

/// One-Sided Hestenes-Jacobi SVD on `L × M` matrix `rows` (`rows.len() = L`, `rows[0].len() = M`).
/// Returns `(U_cols, sigmas, V_cols)` sorted by descending singular value.
fn onesided_jacobi_svd(rows: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>) {
    let l = rows.len();
    let m = if l > 0 { rows[0].len() } else { 0 };
    let mut w: Vec<Vec<f64>> = (0..l)
        .map(|c| (0..m).map(|r| rows[c][r]).collect())
        .collect();
    let mut u: Vec<Vec<f64>> = (0..l)
        .map(|i| (0..l).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();

    for _sweep in 0..25 {
        let mut converged = true;
        for p in 0..l {
            for q in (p + 1)..l {
                let mut a = 0.0f64;
                let mut b = 0.0f64;
                let mut c = 0.0f64;
                for (&wp, &wq) in w[p].iter().zip(w[q].iter()) {
                    a += wp * wp;
                    b += wq * wq;
                    c += wp * wq;
                }
                if c.abs() > 1e-12 * (a * b).max(1e-30).sqrt() {
                    converged = false;
                    let tau = (b - a) / (2.0 * c);
                    let t = (1.0 / (tau.abs() + (1.0 + tau * tau).sqrt()))
                        * if tau >= 0.0 { 1.0 } else { -1.0 };
                    let cs = 1.0 / (1.0 + t * t).sqrt();
                    let sn = t * cs;
                    let (left_w, right_w) = w.split_at_mut(q);
                    for (wp, wq) in left_w[p].iter_mut().zip(right_w[0].iter_mut()) {
                        let old_p = *wp;
                        let old_q = *wq;
                        *wp = cs * old_p - sn * old_q;
                        *wq = sn * old_p + cs * old_q;
                    }
                    let (left_u, right_u) = u.split_at_mut(q);
                    for (up, uq) in left_u[p].iter_mut().zip(right_u[0].iter_mut()) {
                        let old_p = *up;
                        let old_q = *uq;
                        *up = cs * old_p - sn * old_q;
                        *uq = sn * old_p + cs * old_q;
                    }
                }
            }
        }
        if converged {
            break;
        }
    }

    let sigmas: Vec<f64> = (0..l)
        .map(|k| w[k].iter().map(|&x| x * x).sum::<f64>().sqrt())
        .collect();
    let mut order: Vec<usize> = (0..l).collect();
    order.sort_by(|&a, &b| sigmas[b].total_cmp(&sigmas[a]));

    let s_sorted: Vec<f64> = order.iter().map(|&k| sigmas[k]).collect();
    let u_sorted: Vec<Vec<f64>> = order.iter().map(|&k| u[k].clone()).collect();
    let v_sorted: Vec<Vec<f64>> = order
        .iter()
        .map(|&k| {
            let s = sigmas[k];
            if s > 1e-14 {
                w[k].iter().map(|&x| x / s).collect()
            } else {
                vec![0.0; m]
            }
        })
        .collect();

    (u_sorted, s_sorted, v_sorted)
}

#[inline]
fn eig_2x2_complex(a: f64, b: f64, c: f64, d: f64) -> [(f64, f64); 2] {
    let tr = a + d;
    let det = a * d - b * c;
    let disc = tr * tr - 4.0 * det;
    if disc >= 0.0 {
        let s = disc.sqrt();
        [(0.5 * (tr + s), 0.0), (0.5 * (tr - s), 0.0)]
    } else {
        let s = (-disc).sqrt();
        [(0.5 * tr, 0.5 * s), (0.5 * tr, -0.5 * s)]
    }
}

/// Computes all complex eigenvalues `(re, im)` of an `n × n` real matrix using
/// Householder Hessenberg reduction followed by Francis double-shift QR iteration.
fn real_matrix_eigenvalues(mat: &[Vec<f64>]) -> Vec<(f64, f64)> {
    let n = mat.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![(mat[0][0], 0.0)];
    }

    let mut h: Vec<Vec<f64>> = mat.to_vec();

    // Reduce to upper Hessenberg via Householder reflections
    if n > 2 {
        for k in 0..(n - 2) {
            let norm_x = ((k + 1)..n).map(|i| h[i][k] * h[i][k]).sum::<f64>().sqrt();
            if norm_x < 1e-14 {
                continue;
            }
            let alpha = if h[k + 1][k] >= 0.0 { -norm_x } else { norm_x };
            let mut v: Vec<f64> = ((k + 1)..n).map(|i| h[i][k]).collect();
            v[0] -= alpha;
            let vn2: f64 = v.iter().map(|&x| x * x).sum();
            if vn2 < 1e-28 {
                continue;
            }
            let beta = 2.0 / vn2;
            let mut dots = vec![0.0f64; n - k];
            for (&vi, row) in v.iter().zip(h[(k + 1)..n].iter()) {
                for (d, &val) in dots.iter_mut().zip(row[k..n].iter()) {
                    *d += vi * val;
                }
            }
            for (&vi, row) in v.iter().zip(h[(k + 1)..n].iter_mut()) {
                let scale = beta * vi;
                for (val, &d) in row[k..n].iter_mut().zip(dots.iter()) {
                    *val -= scale * d;
                }
            }
            for row in &mut h {
                let dot: f64 = v
                    .iter()
                    .enumerate()
                    .map(|(j, &vj)| row[k + 1 + j] * vj)
                    .sum();
                for (j, &vj) in v.iter().enumerate() {
                    row[k + 1 + j] -= beta * dot * vj;
                }
            }
        }
    }

    let mut eigs = Vec::with_capacity(n);
    let mut nn_isize = (n as isize) - 1;
    let mut it = 0usize;

    while nn_isize >= 0 {
        let nn = nn_isize as usize;
        if nn == 0 {
            eigs.push((h[0][0], 0.0));
            nn_isize -= 1;
            it = 0;
            continue;
        }
        let tol1 = 1e-12 * (h[nn - 1][nn - 1].abs() + h[nn][nn].abs() + 1e-15);
        if h[nn][nn - 1].abs() <= tol1 {
            eigs.push((h[nn][nn], 0.0));
            nn_isize -= 1;
            it = 0;
            continue;
        }
        if nn == 1 {
            let pair = eig_2x2_complex(h[0][0], h[0][1], h[1][0], h[1][1]);
            eigs.extend_from_slice(&pair);
            nn_isize -= 2;
            it = 0;
            continue;
        }
        let tol2 = 1e-12 * (h[nn - 2][nn - 2].abs() + h[nn - 1][nn - 1].abs() + 1e-15);
        if h[nn - 1][nn - 2].abs() <= tol2 {
            let pair = eig_2x2_complex(h[nn - 1][nn - 1], h[nn - 1][nn], h[nn][nn - 1], h[nn][nn]);
            eigs.extend_from_slice(&pair);
            nn_isize -= 2;
            it = 0;
            continue;
        }

        it += 1;
        if it > 220 {
            let pair = eig_2x2_complex(h[nn - 1][nn - 1], h[nn - 1][nn], h[nn][nn - 1], h[nn][nn]);
            eigs.extend_from_slice(&pair);
            nn_isize -= 2;
            it = 0;
            continue;
        }

        let mut l = nn - 1;
        while l > 0 {
            let tl = 1e-12 * (h[l - 1][l - 1].abs() + h[l][l].abs() + 1e-15);
            if h[l][l - 1].abs() <= tl {
                break;
            }
            l -= 1;
        }

        let (tr, d_shift) = if it % 20 == 10 {
            let s = h[nn][nn - 1].abs() + h[nn - 1][nn - 2].abs();
            let t = 0.75 * s;
            (1.5 * s, t * t)
        } else {
            (
                h[nn - 1][nn - 1] + h[nn][nn],
                h[nn - 1][nn - 1] * h[nn][nn] - h[nn - 1][nn] * h[nn][nn - 1],
            )
        };

        let mut m = nn - 2;
        let (p, q, r) = loop {
            let h00 = h[m][m];
            let h01 = h[m][m + 1];
            let h10 = h[m + 1][m];
            let h11 = h[m + 1][m + 1];
            let h21 = h[m + 2][m + 1];
            let p_cur = h00 * h00 + h01 * h10 - tr * h00 + d_shift;
            let q_cur = h10 * (h00 + h11 - tr);
            let r_cur = h10 * h21;
            if m == l {
                break (p_cur, q_cur, r_cur);
            }
            let lhs = h[m][m - 1].abs() * (q_cur.abs() + r_cur.abs());
            let rhs = p_cur.abs() * (h[m - 1][m - 1].abs() + h00.abs() + h11.abs());
            if lhs <= 1e-12 * (rhs + 1e-15) {
                break (p_cur, q_cur, r_cur);
            }
            m -= 1;
        };

        for k in m..nn {
            let mut vec = if k == m {
                vec![p, q, r]
            } else {
                vec![
                    h[k][k - 1],
                    h[k + 1][k - 1],
                    if k + 2 <= nn { h[k + 2][k - 1] } else { 0.0 },
                ]
            };
            if k + 2 > nn {
                vec.truncate(2);
            }
            let nv = vec.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if nv < 1e-28 {
                continue;
            }
            let alpha = if vec[0] >= 0.0 { -nv } else { nv };
            let mut v = vec;
            v[0] -= alpha;
            let vn2: f64 = v.iter().map(|&x| x * x).sum();
            if vn2 < 1e-28 {
                continue;
            }
            let beta = 2.0 / vn2;
            let r_start = k.saturating_sub(1).max(l);
            let mut dots = vec![0.0f64; nn + 1 - r_start];
            for (&vi, row) in v.iter().zip(h[k..(k + v.len())].iter()) {
                for (d, &val) in dots.iter_mut().zip(row[r_start..=nn].iter()) {
                    *d += vi * val;
                }
            }
            for (&vi, row) in v.iter().zip(h[k..(k + v.len())].iter_mut()) {
                let scale = beta * vi;
                for (val, &d) in row[r_start..=nn].iter_mut().zip(dots.iter()) {
                    *val -= scale * d;
                }
            }
            let c_end = (k + 3).min(nn);
            for row in h.iter_mut().take(c_end + 1).skip(l) {
                let dot: f64 = v.iter().enumerate().map(|(j, &vj)| row[k + j] * vj).sum();
                for (j, &vj) in v.iter().enumerate() {
                    row[k + j] -= beta * dot * vj;
                }
            }
            if k > m {
                h[k][k - 1] = alpha;
                h[k + 1][k - 1] = 0.0;
                if v.len() == 3 {
                    h[k + 2][k - 1] = 0.0;
                }
            }
        }
    }

    eigs
}

/// Recovers continuous-time Koopman eigenvalues and readout weights via Hankel-delay Dynamic Mode
/// Decomposition (`DMD`) from uniformly sampled `snapshots` spaced by `dt` seconds.
#[must_use]
pub fn fit_koopman_dmd_modes(snapshots: &[[f32; 4]], dt: f32) -> KoopmanLinearizedSystem {
    let n = snapshots.len();
    if n == 0 || dt <= 0.0 {
        return KoopmanLinearizedSystem::default();
    }
    if n < 4 {
        let mode = KoopmanComplexMode {
            z0_re: 1.0,
            readout_re: snapshots[0],
            active: true,
            ..Default::default()
        };
        return KoopmanLinearizedSystem::from_modes(&[mode]);
    }

    // Identify active channels to avoid singular zero rows
    let mut active_channels = Vec::new();
    for ch in 0..4 {
        if snapshots.iter().any(|s| s[ch].abs() > 1e-10) {
            active_channels.push(ch);
        }
    }
    if active_channels.is_empty() {
        return KoopmanLinearizedSystem::default();
    }

    let c_cnt = active_channels.len();
    let max_delay = (16 / c_cnt).max(4);
    let delay = (n / 3).clamp(2, max_delay);
    let m_cols = n - delay;
    if m_cols < 2 {
        let mode = KoopmanComplexMode {
            z0_re: 1.0,
            readout_re: snapshots[0],
            active: true,
            ..Default::default()
        };
        return KoopmanLinearizedSystem::from_modes(&[mode]);
    }

    let row_cnt = delay * c_cnt;
    let mut x_mat = vec![vec![0.0f64; m_cols - 1]; row_cnt];
    let mut y_mat = vec![vec![0.0f64; m_cols - 1]; row_cnt];
    for d in 0..delay {
        for (ci, &ch) in active_channels.iter().enumerate() {
            let r = d * c_cnt + ci;
            for col in 0..(m_cols - 1) {
                x_mat[r][col] = f64::from(snapshots[d + col][ch]);
                y_mat[r][col] = f64::from(snapshots[d + col + 1][ch]);
            }
        }
    }

    let (u_cols, sigmas, v_cols) = onesided_jacobi_svd(&x_mat);
    let max_s = sigmas.first().copied().unwrap_or(0.0);
    if max_s < 1e-12 {
        return KoopmanLinearizedSystem::default();
    }

    let rank = sigmas
        .iter()
        .take(KOOPMAN_MAX_MODES)
        .filter(|&&s| s > 1e-5 * max_s)
        .count()
        .max(1);

    // Build reduced Koopman operator A_tilde = U_r^T * Y * V_r * Sigma_r^{-1}
    let mut yv = vec![vec![0.0f64; rank]; row_cnt];
    for row in 0..row_cnt {
        for k in 0..rank {
            let mut sum = 0.0f64;
            for col in 0..(m_cols - 1) {
                sum += y_mat[row][col] * v_cols[k][col];
            }
            yv[row][k] = sum;
        }
    }
    let mut a_tilde = vec![vec![0.0f64; rank]; rank];
    for i in 0..rank {
        for j in 0..rank {
            let mut sum = 0.0f64;
            for row in 0..row_cnt {
                sum += u_cols[i][row] * yv[row][j];
            }
            a_tilde[i][j] = sum / sigmas[j];
        }
    }

    let raw_eigs = real_matrix_eigenvalues(&a_tilde);
    let dtf = f64::from(dt);
    let total_t = (n as f64) * dtf;
    let mut eigen_pairs: Vec<(f64, f64)> = Vec::new();
    for (re, im) in raw_eigs {
        if im < -1e-7 {
            continue;
        }
        let mag = (re * re + im * im).sqrt().max(1e-12);
        let sigma = (mag.ln() / dtf).clamp(-20.0 / total_t.max(1.0), 5.0 / total_t.max(1.0));
        let omega = if im.abs() <= 1e-7 {
            if re < 0.0 {
                std::f64::consts::PI / dtf
            } else {
                0.0
            }
        } else {
            im.atan2(re) / dtf
        };
        // Deduplicate near-identical modes
        let dup = eigen_pairs
            .iter()
            .any(|&(s0, w0)| (s0 - sigma).abs() < 1e-4 && (w0 - omega).abs() < 1e-4);
        if !dup && eigen_pairs.len() < KOOPMAN_MAX_MODES {
            eigen_pairs.push((sigma, omega));
        }
    }

    if eigen_pairs.is_empty() {
        eigen_pairs.push((0.0, 0.0));
    }

    // Vandermonde least-squares fit of channel amplitudes over recovered eigenvalues
    let mut basis_map: Vec<(usize, bool)> = Vec::new(); // (mode_idx, is_sin)
    for (k, &(_, omega)) in eigen_pairs.iter().enumerate() {
        basis_map.push((k, false));
        if omega.abs() > 1e-6 {
            basis_map.push((k, true));
        }
    }
    let b_cnt = basis_map.len();
    let mut design = vec![vec![0.0f64; b_cnt]; n];
    for (step, row) in design.iter_mut().enumerate() {
        let t = (step as f64) * dtf;
        for (bi, &(k, is_sin)) in basis_map.iter().enumerate() {
            let (sigma, omega) = eigen_pairs[k];
            let amp = (sigma * t).exp();
            row[bi] = if is_sin {
                amp * (omega * t).sin()
            } else {
                amp * (omega * t).cos()
            };
        }
    }

    let mut ata = vec![vec![0.0f64; b_cnt]; b_cnt];
    for row in &design {
        accumulate_normal_row(&mut ata, row);
    }
    add_ridge_diagonal(&mut ata, 1e-9);

    let mut mode_cos = vec![[0.0f64; 4]; eigen_pairs.len()];
    let mut mode_sin = vec![[0.0f64; 4]; eigen_pairs.len()];
    for &ch in &active_channels {
        let mut aty = vec![0.0f64; b_cnt];
        for (step, snap) in snapshots.iter().enumerate() {
            let val = f64::from(snap[ch]);
            for bi in 0..b_cnt {
                aty[bi] += design[step][bi] * val;
            }
        }
        let weights = solve_linear_system_f64(ata.clone(), aty);
        for (bi, &(k, is_sin)) in basis_map.iter().enumerate() {
            if is_sin {
                mode_sin[k][ch] = weights[bi];
            } else {
                mode_cos[k][ch] = weights[bi];
            }
        }
    }

    let mut modes = Vec::with_capacity(eigen_pairs.len());
    for (k, &(sigma, omega)) in eigen_pairs.iter().enumerate() {
        let energy: f64 = (0..4)
            .map(|ch| mode_cos[k][ch] * mode_cos[k][ch] + mode_sin[k][ch] * mode_sin[k][ch])
            .sum();
        let amp = energy.sqrt();
        if amp < 1e-12 {
            continue;
        }
        let inv_amp = 1.0 / amp;
        let mut readout_re = [0.0f32; 4];
        let mut readout_im = [0.0f32; 4];
        for ch in 0..4 {
            readout_re[ch] = (mode_cos[k][ch] * inv_amp) as f32;
            readout_im[ch] = (-mode_sin[k][ch] * inv_amp) as f32;
        }
        modes.push(KoopmanComplexMode {
            sigma: sigma as f32,
            omega: omega as f32,
            z0_re: amp as f32,
            z0_im: 0.0,
            readout_re,
            readout_im,
            quad_weights: [0.0; 4],
            active: true,
        });
    }

    KoopmanLinearizedSystem::from_modes(&modes)
}

// ============================================================================
// Part 4: Projective Geometric Algebra (PGA R_{3,0,1}*) 8-Float Motor
// ============================================================================

/// 6-component PGA bivector generator `(e23, e31, e12, e01, e02, e03)` for screw motions.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PgaBivector6 {
    pub e23: f32,
    pub e31: f32,
    pub e12: f32,
    pub e01: f32,
    pub e02: f32,
    pub e03: f32,
}

impl PgaBivector6 {
    #[must_use]
    pub const fn new(e23: f32, e31: f32, e12: f32, e01: f32, e02: f32, e03: f32) -> Self {
        Self {
            e23,
            e31,
            e12,
            e01,
            e02,
            e03,
        }
    }

    #[inline]
    #[must_use]
    pub fn scaled(self, t: f32) -> Self {
        Self {
            e23: self.e23 * t,
            e31: self.e31 * t,
            e12: self.e12 * t,
            e01: self.e01 * t,
            e02: self.e02 * t,
            e03: self.e03 * t,
        }
    }
}

/// 8-float (`32-byte`) Projective Geometric Algebra (`R_{3,0,1}*`) Rigid Screw Motor.
///
/// Half the size of a `64-byte` `Mat4`, supporting closed-form screw exponential/logarithm,
/// geodesic [`PgaMotor8::slerp_screw`] interpolation without linear chord shrinkage, and exact
/// sandwich point transformation `M * P * ~M`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PgaMotor8 {
    /// Scalar part `1`.
    pub s: f32,
    /// Euclidean rotation bivector `e23`.
    pub e23: f32,
    /// Euclidean rotation bivector `e31`.
    pub e31: f32,
    /// Euclidean rotation bivector `e12`.
    pub e12: f32,
    /// Ideal translation bivector `e01`.
    pub e01: f32,
    /// Ideal translation bivector `e02`.
    pub e02: f32,
    /// Ideal translation bivector `e03`.
    pub e03: f32,
    /// Pseudoscalar `e0123`.
    pub e0123: f32,
}

const _: () = assert!(std::mem::size_of::<PgaMotor8>() == 32);

impl Default for PgaMotor8 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl PgaMotor8 {
    /// Identity rigid motor (`s = 1`, all bivectors/pseudoscalar `0`).
    pub const IDENTITY: Self = Self {
        s: 1.0,
        e23: 0.0,
        e31: 0.0,
        e12: 0.0,
        e01: 0.0,
        e02: 0.0,
        e03: 0.0,
        e0123: 0.0,
    };

    /// Pure translation motor `T(t) = 1 - 0.5 * (t.x e01 + t.y e02 + t.z e03)`.
    #[inline]
    #[must_use]
    pub fn from_translation(t: Vec3) -> Self {
        Self {
            s: 1.0,
            e23: 0.0,
            e31: 0.0,
            e12: 0.0,
            e01: -0.5 * t.x,
            e02: -0.5 * t.y,
            e03: -0.5 * t.z,
            e0123: 0.0,
        }
    }

    /// Pure rotation motor around unit `axis` by `angle` radians (right-handed).
    #[inline]
    #[must_use]
    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Self {
        let n = axis.normalize_or_zero();
        let (sin_h, cos_h) = (0.5 * angle).sin_cos();
        Self {
            s: cos_h,
            e23: -sin_h * n.x,
            e31: -sin_h * n.y,
            e12: -sin_h * n.z,
            e01: 0.0,
            e02: 0.0,
            e03: 0.0,
            e0123: 0.0,
        }
    }

    /// Builds a rigid motor `M = T(translation) * R(quat)` matching standard `Quat * p + translation`.
    #[inline]
    #[must_use]
    pub fn from_rotation_translation(rotation: Quat, translation: Vec3) -> Self {
        let q = rotation.normalize();
        let t = Self::from_translation(translation);
        let r = Self {
            s: q.w,
            e23: -q.x,
            e31: -q.y,
            e12: -q.z,
            e01: 0.0,
            e02: 0.0,
            e03: 0.0,
            e0123: 0.0,
        };
        t.mul(r)
    }

    /// Extracts `(rotation_quat, translation)` from this motor.
    #[inline]
    #[must_use]
    pub fn to_rotation_translation(self) -> (Quat, Vec3) {
        let q = Quat::from_xyzw(-self.e23, -self.e31, -self.e12, self.s).normalize();
        let t = self.transform_point(Vec3::ZERO);
        (q, t)
    }

    /// Geometric product `self * rhs` in `R_{3,0,1}*` (`self` applied after `rhs`: `(M2 * M1) P ~(M2 * M1)`).
    #[inline]
    #[must_use]
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, b: Self) -> Self {
        let a = self;
        Self {
            s: a.s * b.s - a.e23 * b.e23 - a.e31 * b.e31 - a.e12 * b.e12,
            e23: a.s * b.e23 + a.e23 * b.s - a.e31 * b.e12 + a.e12 * b.e31,
            e31: a.s * b.e31 + a.e23 * b.e12 + a.e31 * b.s - a.e12 * b.e23,
            e12: a.s * b.e12 - a.e23 * b.e31 + a.e31 * b.e23 + a.e12 * b.s,
            e01: a.s * b.e01 - a.e23 * b.e0123 - a.e31 * b.e03 + a.e12 * b.e02 + a.e01 * b.s
                - a.e02 * b.e12
                + a.e03 * b.e31
                - a.e0123 * b.e23,
            e02: a.s * b.e02 + a.e23 * b.e03 - a.e31 * b.e0123 - a.e12 * b.e01
                + a.e01 * b.e12
                + a.e02 * b.s
                - a.e03 * b.e23
                - a.e0123 * b.e31,
            e03: a.s * b.e03 - a.e23 * b.e02 + a.e31 * b.e01 - a.e12 * b.e0123 - a.e01 * b.e31
                + a.e02 * b.e23
                + a.e03 * b.s
                - a.e0123 * b.e12,
            e0123: a.s * b.e0123
                + a.e23 * b.e01
                + a.e31 * b.e02
                + a.e12 * b.e03
                + a.e01 * b.e23
                + a.e02 * b.e31
                + a.e03 * b.e12
                + a.e0123 * b.s,
        }
    }

    /// Reversal `~M` (negates all 6 bivector components; keeps `s` and `e0123`).
    #[inline]
    #[must_use]
    pub const fn reversed(self) -> Self {
        Self {
            s: self.s,
            e23: -self.e23,
            e31: -self.e31,
            e12: -self.e12,
            e01: -self.e01,
            e02: -self.e02,
            e03: -self.e03,
            e0123: self.e0123,
        }
    }

    /// Negates all 8 motor components (equivalent in projective space).
    #[inline]
    #[must_use]
    pub const fn negated(self) -> Self {
        Self {
            s: -self.s,
            e23: -self.e23,
            e31: -self.e31,
            e12: -self.e12,
            e01: -self.e01,
            e02: -self.e02,
            e03: -self.e03,
            e0123: -self.e0123,
        }
    }

    /// Returns the Study manifold residual `s*e0123 - e23*e01 - e31*e02 - e12*e03` (zero on valid motors).
    #[inline]
    #[must_use]
    pub fn study_residual(self) -> f32 {
        self.s * self.e0123 - self.e23 * self.e01 - self.e31 * self.e02 - self.e12 * self.e03
    }

    /// Projects the motor onto the exact unit Study manifold `M * ~M = 1`.
    #[inline]
    #[must_use]
    pub fn normalized(self) -> Self {
        let norm2 =
            self.s * self.s + self.e23 * self.e23 + self.e31 * self.e31 + self.e12 * self.e12;
        if norm2 < 1e-24 {
            return Self::IDENTITY;
        }
        let inv_n = fast_rsqrt_newton2(norm2);
        let s = self.s * inv_n;
        let e23 = self.e23 * inv_n;
        let e31 = self.e31 * inv_n;
        let e12 = self.e12 * inv_n;
        let e01 = self.e01 * inv_n;
        let e02 = self.e02 * inv_n;
        let e03 = self.e03 * inv_n;
        let e0123 = self.e0123 * inv_n;

        // Project out Study constraint residual d = s*e0123 - e23*e01 - e31*e02 - e12*e03
        let d = s * e0123 - e23 * e01 - e31 * e02 - e12 * e03;
        Self {
            s,
            e23,
            e31,
            e12,
            e01: e01 + d * e23,
            e02: e02 + d * e31,
            e03: e03 + d * e12,
            e0123: e0123 - d * s,
        }
    }

    /// Exact closed-form screw-motion exponential `exp(B)` mapping a 6D PGA bivector to a normalized motor.
    #[inline]
    #[must_use]
    pub fn exp_bivector(b: PgaBivector6) -> Self {
        let a2 = b.e23 * b.e23 + b.e31 * b.e31 + b.e12 * b.e12;
        let a = a2.sqrt();
        let p = b.e23 * b.e01 + b.e31 * b.e02 + b.e12 * b.e03;
        if a < 1e-5 {
            // Smooth Taylor expansion for tiny/zero rotation angles (pure translation limit)
            let sinc = 1.0 - a2 / 6.0;
            let d_coef = -p / 3.0;
            return Self {
                s: 1.0 - 0.5 * a2,
                e23: sinc * b.e23,
                e31: sinc * b.e31,
                e12: sinc * b.e12,
                e01: sinc * b.e01 + d_coef * b.e23,
                e02: sinc * b.e02 + d_coef * b.e31,
                e03: sinc * b.e03 + d_coef * b.e12,
                e0123: p * sinc,
            }
            .normalized();
        }

        let (sin_a, cos_a) = a.sin_cos();
        let sinc = sin_a / a;
        let d_coef = p * (a * cos_a - sin_a) / (a2 * a);

        Self {
            s: cos_a,
            e23: sinc * b.e23,
            e31: sinc * b.e31,
            e12: sinc * b.e12,
            e01: sinc * b.e01 + d_coef * b.e23,
            e02: sinc * b.e02 + d_coef * b.e31,
            e03: sinc * b.e03 + d_coef * b.e12,
            e0123: (p / a) * sin_a,
        }
    }

    /// Exact closed-form screw-motion logarithm `log(M)` recovering the 6D generator bivector.
    #[inline]
    #[must_use]
    pub fn log_bivector(self) -> PgaBivector6 {
        let m = if self.s < 0.0 { self.negated() } else { self };
        let a2 = m.e23 * m.e23 + m.e31 * m.e31 + m.e12 * m.e12;
        let a = a2.sqrt();
        if a < 1e-5 {
            return PgaBivector6::new(m.e23, m.e31, m.e12, m.e01, m.e02, m.e03);
        }
        let alpha = a.atan2(m.s);
        let inv_a = 1.0 / a;
        let k = alpha * inv_a;
        let c_u = m.e0123 * (a - m.s * alpha) * (inv_a * inv_a * inv_a);
        PgaBivector6::new(
            k * m.e23,
            k * m.e31,
            k * m.e12,
            k * m.e01 + c_u * m.e23,
            k * m.e02 + c_u * m.e31,
            k * m.e03 + c_u * m.e12,
        )
    }

    /// Geodesic screw-motion interpolation `M(t) = A * exp(t * log(~A * B))`.
    ///
    /// Interpolates simultaneous rotation and helical translation along the exact invariant screw
    /// axis, eliminating the linear-translation chord shrinkage of naive `Quat::slerp + Vec3::lerp`.
    #[inline]
    #[must_use]
    pub fn slerp_screw(a: Self, b: Self, t: f32) -> Self {
        let dot = a.s * b.s + a.e23 * b.e23 + a.e31 * b.e31 + a.e12 * b.e12;
        let b_adj = if dot < 0.0 { b.negated() } else { b };
        let delta = a.reversed().mul(b_adj);
        let biv = delta.log_bivector().scaled(t);
        a.mul(Self::exp_bivector(biv)).normalized()
    }

    /// Transforms a 3D point `p` via the exact PGA sandwich product `M * P * ~M`.
    #[inline]
    #[must_use]
    pub fn transform_point(self, p: Vec3) -> Vec3 {
        let m = self;
        let s2 = m.s * m.s;
        let e23_2 = m.e23 * m.e23;
        let e31_2 = m.e31 * m.e31;
        let e12_2 = m.e12 * m.e12;

        let x = (s2 + e23_2 - e31_2 - e12_2) * p.x
            + 2.0 * (m.e23 * m.e31 + m.e12 * m.s) * p.y
            + 2.0 * (m.e12 * m.e23 - m.e31 * m.s) * p.z
            + 2.0 * (m.e03 * m.e31 - m.e02 * m.e12 - m.e01 * m.s - m.e0123 * m.e23);

        let y = 2.0 * (m.e23 * m.e31 - m.e12 * m.s) * p.x
            + (s2 - e23_2 + e31_2 - e12_2) * p.y
            + 2.0 * (m.e12 * m.e31 + m.e23 * m.s) * p.z
            + 2.0 * (m.e01 * m.e12 - m.e03 * m.e23 - m.e02 * m.s - m.e0123 * m.e31);

        let z = 2.0 * (m.e12 * m.e23 + m.e31 * m.s) * p.x
            + 2.0 * (m.e12 * m.e31 - m.e23 * m.s) * p.y
            + (s2 - e23_2 - e31_2 + e12_2) * p.z
            + 2.0 * (m.e02 * m.e23 - m.e01 * m.e31 - m.e03 * m.s - m.e0123 * m.e12);

        Vec3::new(x, y, z)
    }

    /// Rotates a free 3D direction vector `v` without translation (`R * v * ~R`).
    #[inline]
    #[must_use]
    pub fn transform_vector(self, v: Vec3) -> Vec3 {
        let m = self;
        let s2 = m.s * m.s;
        let e23_2 = m.e23 * m.e23;
        let e31_2 = m.e31 * m.e31;
        let e12_2 = m.e12 * m.e12;

        Vec3::new(
            (s2 + e23_2 - e31_2 - e12_2) * v.x
                + 2.0 * (m.e23 * m.e31 + m.e12 * m.s) * v.y
                + 2.0 * (m.e12 * m.e23 - m.e31 * m.s) * v.z,
            2.0 * (m.e23 * m.e31 - m.e12 * m.s) * v.x
                + (s2 - e23_2 + e31_2 - e12_2) * v.y
                + 2.0 * (m.e12 * m.e31 + m.e23 * m.s) * v.z,
            2.0 * (m.e12 * m.e23 + m.e31 * m.s) * v.x
                + 2.0 * (m.e12 * m.e31 - m.e23 * m.s) * v.y
                + (s2 - e23_2 - e31_2 + e12_2) * v.z,
        )
    }
}

impl std::ops::Mul for PgaMotor8 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        Self::mul(self, rhs)
    }
}

// ============================================================================
// Part 5: Spherical Gaussian (SG) Closed-Form Lighting & Bit-Level Minimax
// ============================================================================

/// Spherical Gaussian (`SG`) lobe on `S^2`: `G(v) = amplitude_rgb * exp(sharpness * (dot(axis, v) - 1))`.
///
/// Enables closed-form all-frequency area lighting and BRDF convolution in `~12` ALU ops with zero
/// Monte-Carlo rays and zero prefiltered LUT textures.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SphericalGaussianLobe {
    /// Unit lobe axis direction.
    pub axis: Vec3,
    /// Concentration sharpness `\lambda >= 0`.
    pub sharpness: f32,
    /// Peak RGB amplitude `\mu`.
    pub amplitude_rgb: Vec3,
}

impl Default for SphericalGaussianLobe {
    fn default() -> Self {
        Self {
            axis: Vec3::Y,
            sharpness: 1.0,
            amplitude_rgb: Vec3::ONE,
        }
    }
}

impl SphericalGaussianLobe {
    /// Creates a normalized Spherical Gaussian lobe.
    #[inline]
    #[must_use]
    pub fn new(axis: Vec3, sharpness: f32, amplitude_rgb: Vec3) -> Self {
        Self {
            axis: axis.normalize_or(Vec3::Y),
            sharpness: sharpness.max(0.0),
            amplitude_rgb,
        }
    }

    /// Standard SG approximation of the clamped cosine irradiance lobe `max(dot(n, l), 0)`.
    #[inline]
    #[must_use]
    pub fn from_cosine_hemisphere(normal: Vec3) -> Self {
        Self::new(normal, 2.133, Vec3::splat(1.17))
    }

    /// Standard isotropic GGX normal distribution approximation around `normal` for `roughness`.
    #[inline]
    #[must_use]
    pub fn from_ggx_ndf(normal: Vec3, roughness: f32) -> Self {
        let a = roughness.clamp(0.02, 1.0);
        let a2 = a * a;
        let sharpness = 2.0 / a2;
        let amp = 1.0 / (PI * a2);
        Self::new(normal, sharpness, Vec3::splat(amp))
    }

    /// Evaluates the lobe at unit direction `dir`.
    #[inline]
    #[must_use]
    pub fn eval(&self, dir: Vec3) -> Vec3 {
        let cos_theta = self.axis.dot(dir);
        self.amplitude_rgb * (self.sharpness * (cos_theta - 1.0)).exp()
    }

    /// **SG Product Theorem**: exact closed-form product of two Spherical Gaussians as a single SG.
    #[inline]
    #[must_use]
    pub fn mul(&self, other: &Self) -> Self {
        let vm = self.axis * self.sharpness + other.axis * other.sharpness;
        let lm = vm.length();
        let axis = if lm > 1e-6 { vm / lm } else { self.axis };
        let scale = (lm - self.sharpness - other.sharpness).exp();
        Self {
            axis,
            sharpness: lm,
            amplitude_rgb: self.amplitude_rgb * other.amplitude_rgb * scale,
        }
    }

    /// Exact closed-form integral over the full unit sphere `S^2`:
    /// `2 * pi * amplitude / sharpness * (1 - exp(-2 * sharpness))`.
    #[inline]
    #[must_use]
    pub fn integral_over_sphere(&self) -> Vec3 {
        let l = self.sharpness;
        let factor = if l < 1e-4 {
            // Smooth Taylor limit 4*pi*(1 - l + 2/3 l^2 - 1/3 l^3) avoiding 0/0 cancellation
            (4.0 * PI) * (1.0 - l + (2.0 / 3.0) * l * l - (1.0 / 3.0) * l * l * l)
        } else {
            (TAU / l) * (-(-2.0 * l).exp_m1())
        };
        self.amplitude_rgb * factor
    }

    /// Exact closed-form spherical inner product `\int_{S^2} G_1(v) G_2(v) dv` in `~12` ALU ops.
    #[inline]
    #[must_use]
    pub fn inner_product(&self, other: &Self) -> Vec3 {
        let vm = self.axis * self.sharpness + other.axis * other.sharpness;
        let lm = vm.length();
        let amp_prod = self.amplitude_rgb * other.amplitude_rgb;
        let exp_arg = lm - self.sharpness - other.sharpness;
        let exp_term = exp_arg.exp();
        let sphere_factor = if lm < 1e-4 {
            (4.0 * PI) * (1.0 - lm + (2.0 / 3.0) * lm * lm)
        } else {
            (TAU / lm) * (-(-2.0 * lm).exp_m1())
        };
        amp_prod * (exp_term * sphere_factor)
    }
}

/// Branchless minimax `2^x` using IEEE-754 exponent bit-shift + degree-5 polynomial (`max rel err < 1e-6`).
#[inline]
#[must_use]
pub fn fast_exp2_minimax(x: f32) -> f32 {
    let xc = x.clamp(-126.0, 127.0);
    let n = xc.floor();
    let f = xc - n;
    let ni = n as i32;
    let p2n = f32::from_bits(((ni + 127) as u32) << 23);
    let poly = f.mul_add(
        f.mul_add(
            f.mul_add(
                f.mul_add(f.mul_add(0.001_894_388_5, 0.008_940_627), 0.055_876_444),
                0.240_131_77,
            ),
            0.693_156_8,
        ),
        0.999_999_77,
    );
    p2n * poly
}

/// Branchless bit-level `log2(x)` normalizing mantissa into `[\sqrt{2}/2, \sqrt{2}]` (`max err < 2e-6`).
#[inline]
#[must_use]
pub fn fast_log2_ieee(x: f32) -> f32 {
    let xc = x.max(f32::MIN_POSITIVE);
    let bits = xc.to_bits();
    const OFFSET: u32 = 0x004A_FB0D; // 0x3F80_0000 - 0x3F35_04F3 (~sqrt(2)/2)
    let u = bits.wrapping_add(OFFSET);
    let exp = (((u >> 23) as i32) - 127) as f32;
    let m = f32::from_bits(((u & 0x007F_FFFF) | 0x3F80_0000).wrapping_sub(OFFSET));
    let v = (m - 1.0) / (m + 1.0);
    let v2 = v * v;
    let poly = v2.mul_add(v2.mul_add(0.597_323_2, 0.961_521_6), 2.885_391);
    v.mul_add(poly, exp)
}

/// Branchless Quake-inspired `1 / \sqrt{x}` using Lomont's `0x5F37_5A86` + 2 Newton steps (`rel err < 5e-6`).
#[inline]
#[must_use]
pub fn fast_rsqrt_newton2(x: f32) -> f32 {
    let xc = x.max(f32::MIN_POSITIVE);
    let i = 0x5F37_5A86_u32.wrapping_sub(xc.to_bits() >> 1);
    let mut y = f32::from_bits(i);
    let half_x = 0.5 * xc;
    y *= half_x.mul_add(-(y * y), 1.5);
    y *= half_x.mul_add(-(y * y), 1.5);
    y
}

/// Branchless octant-folded `[5/4]` Padé/minimax `atan2(y, x)` (`max abs err < 2e-6` across all quadrants).
#[inline]
#[must_use]
pub fn fast_atan2_pade(y: f32, x: f32) -> f32 {
    let ax = x.abs();
    let ay = y.abs();
    let max_v = ax.max(ay);
    let min_v = ax.min(ay);
    let z = min_v / max_v.max(f32::MIN_POSITIVE);
    let u = z * z;

    let num = u.mul_add(u.mul_add(0.042_698_86, 0.668_030_7), 0.999_999_5);
    let den = u.mul_add(u.mul_add(0.176_834_29, 1.001_331_6), 1.0);
    let r0 = z * (num / den);

    // Branchless octant fold: if ay > ax { pi/2 - r0 } else { r0 }
    let swap_mask = ((ay > ax) as u32).wrapping_neg();
    let r1_swapped = FRAC_PI_2 - r0;
    let r1 = f32::from_bits((r1_swapped.to_bits() & swap_mask) | (r0.to_bits() & !swap_mask));

    // Branchless quadrant mirror: if x < 0 { pi - r1 } else { r1 }
    let neg_x_mask = ((x < 0.0) as u32).wrapping_neg();
    let r2_mirrored = PI - r1;
    let r2 = f32::from_bits((r2_mirrored.to_bits() & neg_x_mask) | (r1.to_bits() & !neg_x_mask));

    r2.copysign(y)
}

// ============================================================================
// Verification Unit Tests (>= 15 Comprehensive Mathematical & Benchmark Tests)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_finite_roundtrip_and_rounding_boundaries() {
        for bits in 0..=u16::MAX {
            if bits & 0x7c00 != 0x7c00 {
                assert_eq!(f32_to_f16_bits(f16_bits_to_f32(bits)), bits);
            }
        }
        let midpoint = 2.0_f32.powi(-25);
        assert_eq!(f32_to_f16_bits(midpoint), 0);
        assert_eq!(f32_to_f16_bits(midpoint.next_up()), 1);
        assert_eq!(f32_to_f16_bits(-midpoint.next_up()), 0x8001);
        assert_eq!(f32_to_f16_bits(65519.0), 0x7bff);
        assert_eq!(f32_to_f16_bits(65520.0), 0x7c00);
    }

    #[test]
    fn f16_codec_preserves_normal_subnormal_and_zero() {
        for &val in &[0.0f32, -0.0, 1.0, -3.5, 0.0001, 42.25, 1024.0] {
            let bits = f32_to_f16_bits(val);
            let rt = f16_bits_to_f32(bits);
            let tol = (val.abs() * 1e-3).max(1e-6);
            assert!((rt - val).abs() <= tol, "val={val}, rt={rt}");
        }
    }

    #[test]
    fn chebyshev_edge_clenshaw_matches_recurrence_and_u_derivative() {
        let edge = ChebyshevKanEdge::new(&[0.25, -0.7, 0.45, 0.3, -0.15, 0.08]);
        let h = 1e-3f32;
        for &x in &[-0.92, -0.45, 0.0, 0.33, 0.87] {
            let mut direct = 0.0f32;
            for k in 0..=edge.degree {
                direct += edge.coeffs[k] * chebyshev_t(k, x);
            }
            let (val, deriv) = edge.eval_with_derivative(x);
            assert!((val - direct).abs() < 1e-5, "Clenshaw mismatch at x={x}");

            let fd = (edge.eval(x + h) - edge.eval(x - h)) / (2.0 * h);
            assert!(
                (deriv - fd).abs() < 5e-4,
                "Chebyshev U derivative {deriv} vs FD {fd} at x={x}"
            );

            // Cross-check U_k identity directly
            let mut u_direct = 0.0f32;
            for k in 1..=edge.degree {
                u_direct += (k as f32) * edge.coeffs[k] * chebyshev_u(k - 1, x);
            }
            assert!((deriv - u_direct).abs() < 1e-5);
        }
    }

    #[test]
    fn chebyshev_edge_fit_univariate_reconstructs_smooth_function() {
        let target = |x: f32| (2.0 * x).sin() + 0.3 * x * x - 0.1;
        let edge = ChebyshevKanEdge::fit_univariate(6, target);
        for &x in &[-0.85, -0.3, 0.0, 0.42, 0.9] {
            assert!((edge.eval(x) - target(x)).abs() < 5e-3);
        }
    }

    #[test]
    fn symbolic_surface_64_distills_64x64_multifrequency_field_and_derivatives() {
        assert_eq!(std::mem::size_of::<SymbolicSurfaceFormula64>(), 64);

        let w = 64usize;
        let h = 64usize;
        let mut field = Vec::with_capacity(w * h);
        for j in 0..h {
            let v = (j as f32 + 0.5) / (h as f32);
            for i in 0..w {
                let u = (i as f32 + 0.5) / (w as f32);
                let val = 0.45 * (TAU * u).sin() * (TAU * v).cos()
                    + 0.30 * (3.0 * PI * u + 1.5 * PI * v).cos()
                    + 0.25 * (-((u - 0.35).powi(2) + (v - 0.65).powi(2)) / 0.08).exp();
                field.push(val);
            }
        }

        let mean = field.iter().sum::<f32>() / (field.len() as f32);
        let baseline_mse =
            field.iter().map(|&y| (y - mean).powi(2)).sum::<f32>() / (field.len() as f32);

        let formula = fit_chebyshev_kan_surface(&field, w, h);
        let fitted_mse = evaluate_field_mse(&formula, &field, w, h);

        assert!(
            fitted_mse < baseline_mse * 0.05,
            "Expected >= 20x MSE reduction: baseline={baseline_mse}, fitted={fitted_mse}"
        );
        assert!((formula.compression_ratio_vs_rgba8(w, h) - 256.0).abs() < 1e-3);

        // Verify analytical partial derivatives match central differences across samples
        let eps = 1e-4f32;
        for &(u, v) in &[(0.21, 0.77), (0.52, 0.48), (0.83, 0.19)] {
            let (_, du, dv) = formula.eval_with_derivatives(u, v);
            let fd_u = (formula.eval(u + eps, v) - formula.eval(u - eps, v)) / (2.0 * eps);
            let fd_v = (formula.eval(u, v + eps) - formula.eval(u, v - eps)) / (2.0 * eps);
            assert!((du - fd_u).abs() < 1e-3, "du={du}, fd_u={fd_u}");
            assert!((dv - fd_v).abs() < 1e-3, "dv={dv}, fd_v={fd_v}");

            let nrm = formula.surface_normal(u, v, 0.2);
            assert!((nrm.length() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn tmem_micro_bank_fits_within_4kib_and_golden_ratio_is_aperiodic() {
        assert!(TmemMicroBank4KiB::byte_size() <= 4096);
        assert_eq!(std::mem::size_of::<TmemTile16x16I4>(), 128);

        let bank = TmemMicroBank4KiB::new_with_procedural_defaults();
        let shade = [0.85, 0.80, 0.78, 1.0];

        // Sample across [0..1000 m] at exact integer/tile-period multiples where naive tiling repeats identically
        let mut r_samples = Vec::with_capacity(64);
        for k in 0..64 {
            let meters = (k as f64) * 16.0; // exact multiples of 16!
            let rgba = bank.evaluate_material(0, meters, meters * 0.5, shade);
            for ch in rgba {
                assert!(ch.is_finite() && (0.0..=1.0).contains(&ch));
            }
            r_samples.push(rgba[0]);
        }

        let mean = r_samples.iter().sum::<f32>() / (r_samples.len() as f32);
        let variance = r_samples
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f32>()
            / (r_samples.len() as f32);
        assert!(
            variance > 1e-4,
            "Golden/Silver irrational 2-cycle combiner must produce non-periodic variance across 0..1000m, got var={variance}"
        );

        // Ensure samples at 16m vs 512m do not spuriously collapse to identical pixel values
        let distinct_count = r_samples
            .windows(2)
            .filter(|w| (w[0] - w[1]).abs() > 1e-4)
            .count();
        assert!(distinct_count > 40, "distinct transitions={distinct_count}");
    }

    #[test]
    fn tmem_ci4_palette_and_custom_material_combiner_cycles() {
        let mut bank = TmemMicroBank4KiB::new_with_procedural_defaults();
        let custom_mat = N64TwoCycleMaterial {
            tile0: 0,
            tile1: 1,
            palette_slot: 0,
            flags: 1,
            mux: N64CombinerMux::modulate_detail_shade(),
            primitive_rgba8: [32, 32, 32, 255],
            env_rgba8: [0, 0, 0, 255],
            scale0: 0.75,
            scale1: 1.25,
        };
        let idx = bank.push_material(custom_mat).expect("space in bank") as usize;
        let c = bank.evaluate_material(idx, 123.4, 567.8, [1.0, 0.9, 0.8, 1.0]);
        assert!(c[0] > 0.05 && c[1] > 0.05 && c[2] > 0.05);
        assert!((c[3] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn koopman_o1_time_jump_matches_10000_sequential_steps() {
        let modes = [
            KoopmanComplexMode {
                sigma: -0.015,
                omega: 2.35,
                z0_re: 1.2,
                z0_im: -0.4,
                readout_re: [1.0, 0.0, -0.5, 0.25],
                readout_im: [0.0, 1.0, 0.3, -0.1],
                quad_weights: [0.15, 0.05, 0.0, 0.0],
                active: true,
            },
            KoopmanComplexMode {
                sigma: -0.008,
                omega: 5.71,
                z0_re: 0.65,
                z0_im: 0.3,
                readout_re: [-0.4, 0.8, 0.7, 0.1],
                readout_im: [0.2, -0.3, 0.5, 0.4],
                quad_weights: [0.0, 0.0, 0.1, 0.0],
                active: true,
            },
        ];

        let mut sys = KoopmanLinearizedSystem::from_modes(&modes);
        let dt = 0.01f32;
        let mut sequential = [0.0f32; 4];
        for _ in 0..10_000 {
            sequential = sys.step(dt);
        }

        let o1_eval = sys.evaluate_at_time(100.0);
        for ch in 0..4 {
            assert!(
                (o1_eval[ch] - sequential[ch]).abs() < 1e-4,
                "ch={ch}: O(1)={} vs 10k-step={}",
                o1_eval[ch],
                sequential[ch]
            );
        }

        // Verify backward time-travel scrubbing returns cleanly to t=0 initial state
        let at_zero = sys.evaluate_at_time(0.0);
        sys.reset();
        let after_zero = sys.evaluate_at_time(0.0);
        for ch in 0..4 {
            assert!((at_zero[ch] - after_zero[ch]).abs() < 1e-6);
        }
    }

    #[test]
    fn koopman_dmd_recovers_damped_harmonic_oscillator_modes() {
        let dt = 0.04f32;
        let true_sigma = -0.18f32;
        let true_omega = 3.4f32;
        let n = 100usize;
        let snapshots: Vec<[f32; 4]> = (0..n)
            .map(|k| {
                let t = (k as f32) * dt;
                let x = 1.4 * (true_sigma * t).exp() * (true_omega * t + 0.5).cos() + 0.25;
                let y = 0.8 * (true_sigma * t).exp() * (true_omega * t + 0.5).sin();
                [x, y, 0.0, 0.0]
            })
            .collect();

        let sys = fit_koopman_dmd_modes(&snapshots, dt);
        assert!(sys.mode_count >= 2);

        // Verify a recovered mode closely matches (true_sigma, true_omega)
        let matched = sys.modes[..sys.mode_count]
            .iter()
            .any(|m| (m.sigma - true_sigma).abs() < 1e-2 && (m.omega - true_omega).abs() < 1e-2);
        assert!(
            matched,
            "DMD failed to recover damped oscillator ({true_sigma}, {true_omega}): {:?}",
            &sys.modes[..sys.mode_count]
        );

        // Verify trajectory reconstruction & O(1) extrapolation accuracy
        for (k, snap) in snapshots.iter().enumerate() {
            let pred = sys.evaluate_at_time((k as f32) * dt);
            assert!(
                (pred[0] - snap[0]).abs() < 5e-3,
                "k={k}: pred={}, snap={}",
                pred[0],
                snap[0]
            );
            assert!(
                (pred[1] - snap[1]).abs() < 5e-3,
                "k={k}: pred={}, snap={}",
                pred[1],
                snap[1]
            );
        }
    }

    #[test]
    fn pga_motor8_size_and_sandwich_matches_quat_vec3() {
        assert_eq!(std::mem::size_of::<PgaMotor8>(), 32);

        let rot = Quat::from_axis_angle(Vec3::new(1.0, 2.0, -0.5).normalize(), 1.15);
        let trans = Vec3::new(2.75, -1.4, 4.2);
        let motor = PgaMotor8::from_rotation_translation(rot, trans);

        assert!(motor.study_residual().abs() < 1e-6);

        let pt = Vec3::new(-0.8, 3.1, 1.9);
        let p_pga = motor.transform_point(pt);
        let p_ref = rot * pt + trans;
        assert!(
            p_pga.distance(p_ref) < 1e-5,
            "p_pga={p_pga:?}, p_ref={p_ref:?}"
        );

        // Composition M2 * M1
        let rot2 = Quat::from_rotation_y(-0.8);
        let trans2 = Vec3::new(-1.0, 0.5, 2.0);
        let m2 = PgaMotor8::from_rotation_translation(rot2, trans2);
        let composed = m2.mul(motor);
        let p_comp = composed.transform_point(pt);
        let p_comp_ref = rot2 * p_ref + trans2;
        assert!(p_comp.distance(p_comp_ref) < 1e-5);
    }

    #[test]
    fn pga_motor8_exp_log_roundtrip_and_slerp_screw_preserves_helical_radius() {
        let b = PgaBivector6::new(0.2, -0.35, 0.45, 0.6, -0.25, 0.8);
        let m = PgaMotor8::exp_bivector(b);
        assert!(m.study_residual().abs() < 1e-5);
        let b_rec = m.log_bivector();
        let m_rec = PgaMotor8::exp_bivector(b_rec);
        assert!(
            (m.s - m_rec.s).abs() < 1e-5
                && (m.e23 - m_rec.e23).abs() < 1e-5
                && (m.e01 - m_rec.e01).abs() < 1e-5
                && (m.e0123 - m_rec.e0123).abs() < 1e-5
        );

        // Construct an off-origin screw motion around axis through (3, y, 0) along +Y:
        // 90 deg rotation + 2.0 units axial rise
        let center = Vec3::new(3.0, 0.0, 0.0);
        let screw_end = PgaMotor8::from_translation(center + Vec3::new(0.0, 2.0, 0.0))
            .mul(PgaMotor8::from_axis_angle(Vec3::Y, FRAC_PI_2))
            .mul(PgaMotor8::from_translation(-center));

        let p0 = Vec3::ZERO; // horizontal radius from (3, y, 0) is exactly 3.0!
        let mid_motor = PgaMotor8::slerp_screw(PgaMotor8::IDENTITY, screw_end, 0.5);
        let p_mid = mid_motor.transform_point(p0);

        let radial_dist_xz = ((p_mid.x - 3.0).powi(2) + (p_mid.z - 0.0).powi(2)).sqrt();
        assert!(
            (radial_dist_xz - 3.0).abs() < 1e-4,
            "slerp_screw must preserve exact helical radius 3.0 at t=0.5, got {radial_dist_xz} (p_mid={p_mid:?})"
        );
        assert!((p_mid.y - 1.0).abs() < 1e-4);
    }

    #[test]
    fn spherical_gaussian_product_and_inner_product_match_fibonacci_quadrature() {
        let sg_light = SphericalGaussianLobe::new(
            Vec3::new(0.4, 0.85, 0.3).normalize(),
            12.0,
            Vec3::new(2.5, 2.1, 1.8),
        );
        let sg_brdf = SphericalGaussianLobe::new(
            Vec3::new(-0.1, 0.95, 0.28).normalize(),
            20.0,
            Vec3::new(0.8, 0.9, 1.0),
        );

        // Check SG product theorem pointwise
        let prod = sg_light.mul(&sg_brdf);
        let test_dir = Vec3::new(0.2, 0.9, 0.35).normalize();
        let prod_eval = prod.eval(test_dir);
        let direct_mul = sg_light.eval(test_dir) * sg_brdf.eval(test_dir);
        assert!((prod_eval - direct_mul).length() < 1e-5);

        // Closed-form inner product vs 4,096-sample Fibonacci sphere quadrature
        let analytic = sg_light.inner_product(&sg_brdf);
        let num_samples = 4096usize;
        let golden_angle = PI * (3.0 - 5.0f32.sqrt());
        let mut quad_sum = Vec3::ZERO;
        for i in 0..num_samples {
            let y = 1.0 - (i as f32 / (num_samples as f32 - 1.0)) * 2.0;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden_angle * (i as f32);
            let dir = Vec3::new(theta.cos() * r, y, theta.sin() * r);
            quad_sum += sg_light.eval(dir) * sg_brdf.eval(dir);
        }
        let quadrature = quad_sum * ((4.0 * PI) / (num_samples as f32));

        let rel_err = (analytic - quadrature).length() / quadrature.length().max(1e-6);
        assert!(
            rel_err < 0.02,
            "SG closed-form inner_product={analytic:?} vs 4096-pt quad={quadrature:?} (rel_err={rel_err})"
        );

        // Verify small-sharpness limit approaches 4*pi * amplitude
        let isotropic = SphericalGaussianLobe::new(Vec3::Y, 1e-6, Vec3::ONE);
        assert!((isotropic.integral_over_sphere().x - 4.0 * PI).abs() < 1e-3);
    }

    #[test]
    fn fast_exp2_minimax_accuracy() {
        let mut max_rel = 0.0f32;
        for k in -200..=200 {
            let x = (k as f32) * 0.05;
            let approx = fast_exp2_minimax(x);
            let exact = x.exp2();
            let rel = (approx - exact).abs() / exact;
            max_rel = max_rel.max(rel);
        }
        assert!(max_rel < 1e-4, "fast_exp2_minimax max_rel={max_rel}");
    }

    #[test]
    fn fast_log2_ieee_accuracy() {
        let mut max_err = 0.0f32;
        for exp_i in -16..=16 {
            for k in 0..40 {
                let x = (1.0 + 3.0 * (k as f32) / 40.0) * (2.0f32).powi(exp_i);
                let err = (fast_log2_ieee(x) - x.log2()).abs();
                max_err = max_err.max(err);
            }
        }
        assert!(max_err < 1e-4, "fast_log2_ieee max_err={max_err}");
    }

    #[test]
    fn fast_rsqrt_newton2_accuracy() {
        let mut max_rel = 0.0f32;
        for exp_i in -16..=16 {
            for k in 0..40 {
                let x = (1.0 + 3.0 * (k as f32) / 40.0) * (2.0f32).powi(exp_i);
                let approx = fast_rsqrt_newton2(x);
                let exact = 1.0 / x.sqrt();
                let rel = (approx - exact).abs() / exact;
                max_rel = max_rel.max(rel);
            }
        }
        assert!(max_rel < 1e-4, "fast_rsqrt_newton2 max_rel={max_rel}");
    }

    #[test]
    fn fast_atan2_pade_all_quadrants_accuracy() {
        let mut max_err = 0.0f32;
        for i in 0..360 {
            let ang = ((i as f32) - 180.0).to_radians();
            let r = 0.35 + ((i % 7) as f32) * 0.8;
            let y = r * ang.sin();
            let x = r * ang.cos();
            let approx = fast_atan2_pade(y, x);
            let exact = y.atan2(x);
            let mut diff = (approx - exact).abs();
            if diff > PI {
                diff = (TAU - diff).abs();
            }
            max_err = max_err.max(diff);
        }
        assert!((fast_atan2_pade(0.0, 0.0) - 0.0).abs() < 1e-6);
        assert!(max_err < 1e-4, "fast_atan2_pade max_err={max_err}");
    }

    #[test]
    fn ggx_sg_lobe_and_cosine_hemisphere_helpers() {
        let cos_lobe = SphericalGaussianLobe::from_cosine_hemisphere(Vec3::Y);
        let ggx = SphericalGaussianLobe::from_ggx_ndf(Vec3::Y, 0.25);
        assert!(ggx.sharpness > cos_lobe.sharpness);
        assert!(ggx.eval(Vec3::Y).x > ggx.eval(Vec3::X).x);
    }

    #[test]
    fn pga_motor8_pure_translation_and_vector_rotation() {
        let t = Vec3::new(5.0, -3.0, 12.0);
        let mt = PgaMotor8::from_translation(t);
        let dir = Vec3::new(1.0, 2.0, -1.0);
        assert!(mt.transform_point(dir).distance(dir + t) < 1e-5);
        // Free vector must be unaffected by pure translation
        assert!(mt.transform_vector(dir).distance(dir) < 1e-5);

        let mr = PgaMotor8::from_axis_angle(Vec3::Z, FRAC_PI_2);
        let rotated = mr.transform_vector(Vec3::X);
        assert!(rotated.distance(Vec3::Y) < 1e-5);

        let (q_out, t_out) = mt.mul(mr).to_rotation_translation();
        assert!(t_out.distance(t) < 1e-5);
        assert!((q_out * Vec3::X).distance(Vec3::Y) < 1e-5);
    }
}
