// SPDX-License-Identifier: MPL-2.0
//! Procedural Noise (`FastNoiseLite`), Parametric Splines (`Curve`, `Curve2D`, `Curve3D`),
//! Path Evaluators (`PathFollow2D`, `PathFollow3D`), and Color Ramps (`Gradient1D`, `Gradient2D`).
//!
//! Clean-room `MPL-2.0` pure-Rust implementations with zero external math crates:
//! - **Noise (`FastNoiseLite`, `NoiseTextureGenerator`):**
//!   `OpenSimplex2`, `OpenSimplex2S`, `Cellular` (Worley distance metrics & return types),
//!   `Perlin`, `ValueCubic`, `Value`, fractal combiners (`Fbm`, `Ridged`, `PingPong`),
//!   `DomainWarp` (`Simplex2`, `OpenSimplex2Reduced`, `BasicGrid` with `Progressive` / `Independent`
//!   fractals), 4D torus-mapped seamless 2D tiling, 3D periodic tiling, and central finite-difference
//!   tangent-space normal + bump map synthesis.
//!   Mirrors `FastNoiseLite` (`thirdparty/misc/FastNoiseLite.h`, `modules/noise/fastnoise_lite.h`).
//! - **Curves & Paths (`Curve`, `Curve2D`, `Curve3D`, `PathFollow2D`, `PathFollow3D`):**
//!   1D Hermite `Curve` LUT, 2D/3D cubic Bezier splines with adaptive tessellation, arc-length
//!   lookup tables, twist-free Bishop parallel-transport 3D frames with tilt, and closest-point queries.
//!   Mirrors `Curve`, `Curve2D`, `Curve3D` (`scene/resources/curve.cpp`) and
//!   `PathFollow2D` / `PathFollow3D` (`scene/2d/path_2d.cpp`, `scene/3d/path_3d.cpp`).
//! - **Gradients (`Gradient1D`, `Gradient2D`):**
//!   Sorted stops with `Linear`, `Constant`, and `Cubic` Catmull-Rom interpolation across
//!   `Srgb`, `LinearSrgb`, and perceptual `Oklab` color spaces plus `Linear`/`Radial`/`Square`
//!   2D fill modes and `None`/`Repeat`/`Mirror` wrapping.
//!   Mirrors `Gradient` / `GradientTexture1D` / `GradientTexture2D` (`scene/resources/gradient.cpp`).

use serde::{Deserialize, Serialize};
use std::f32::consts::{FRAC_1_SQRT_2, SQRT_2, TAU};
use std::f64::consts::{FRAC_PI_2, PI};

#[inline]
fn sanitize_f32(x: f32, fallback: f32) -> f32 {
    if x.is_finite() { x } else { fallback }
}

#[inline]
fn smoothstep_quintic(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn rgba_f32_to_u8(c: [f32; 4]) -> [u8; 4] {
    c.map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
}

#[inline]
fn wrap_or_clamp(val: f32, len: f32, loop_enabled: bool) -> f32 {
    if len <= 1e-6 {
        0.0
    } else if loop_enabled {
        val.rem_euclid(len)
    } else {
        val.clamp(0.0, len)
    }
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust Generic N-D Vector & Orthonormal Basis Helpers
// ---------------------------------------------------------------------------

#[inline]
fn v_add<const N: usize>(a: [f32; N], b: [f32; N]) -> [f32; N] {
    std::array::from_fn(|i| a[i] + b[i])
}

#[inline]
fn v_sub<const N: usize>(a: [f32; N], b: [f32; N]) -> [f32; N] {
    std::array::from_fn(|i| a[i] - b[i])
}

#[inline]
fn v_scale<const N: usize>(a: [f32; N], s: f32) -> [f32; N] {
    a.map(|x| x * s)
}

#[inline]
fn v_lerp<const N: usize>(a: [f32; N], b: [f32; N], t: f32) -> [f32; N] {
    std::array::from_fn(|i| lerp_f32(a[i], b[i], t))
}

#[inline]
fn v_dot<const N: usize>(a: [f32; N], b: [f32; N]) -> f32 {
    let mut sum = 0.0;
    for i in 0..N {
        sum += a[i] * b[i];
    }
    sum
}

#[inline]
fn v_len_sq<const N: usize>(a: [f32; N]) -> f32 {
    v_dot(a, a)
}

#[inline]
fn v_norm_or<const N: usize>(a: [f32; N], fallback: [f32; N]) -> [f32; N] {
    let l2 = v_len_sq(a);
    if l2 > 1e-12 {
        v_scale(a, 1.0 / l2.sqrt())
    } else {
        fallback
    }
}

#[inline]
fn v3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn rotate_around_axis(v: [f32; 3], unit_axis: [f32; 3], angle_rad: f32) -> [f32; 3] {
    let (s, c) = angle_rad.sin_cos();
    let k_cross_v = v3_cross(unit_axis, v);
    let k_dot_v = v_dot(unit_axis, v);
    [
        v[0] * c + k_cross_v[0] * s + unit_axis[0] * k_dot_v * (1.0 - c),
        v[1] * c + k_cross_v[1] * s + unit_axis[1] * k_dot_v * (1.0 - c),
        v[2] * c + k_cross_v[2] * s + unit_axis[2] * k_dot_v * (1.0 - c),
    ]
}

/// Convert orthonormal right-handed basis columns `(x_col, y_col, z_col)` to unit quaternion `[x, y, z, w]`.
fn basis_to_quat(x_col: [f32; 3], y_col: [f32; 3], z_col: [f32; 3]) -> [f32; 4] {
    let m00 = x_col[0];
    let m01 = y_col[0];
    let m02 = z_col[0];
    let m10 = x_col[1];
    let m11 = y_col[1];
    let m12 = z_col[1];
    let m20 = x_col[2];
    let m21 = y_col[2];
    let m22 = z_col[2];

    let trace = m00 + m11 + m22;
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [(m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        [0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        [(m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s]
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        [(m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s]
    };
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len > 1e-6 {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

// ---------------------------------------------------------------------------
// 1. FastNoiseLite + Seamless Tiling + Normal/Bump Texture Generation
// ---------------------------------------------------------------------------

/// Coherent noise algorithm selector (`FastNoiseLite::NoiseType`).
///
/// Mirrors `FastNoiseLite::NoiseType` (`thirdparty/misc/FastNoiseLite.h`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum NoiseType {
    #[default]
    OpenSimplex2,
    OpenSimplex2S,
    Cellular,
    Perlin,
    ValueCubic,
    Value,
}

/// Multi-octave fractal accumulation mode (`FastNoiseLite::FractalType`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum FractalType {
    None,
    #[default]
    Fbm,
    Ridged,
    PingPong,
}

/// Distance metric used by Cellular (Worley) noise.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum CellularDistanceFunction {
    Euclidean,
    #[default]
    EuclideanSq,
    Manhattan,
    Hybrid,
}

/// Output feature combination mode for Cellular (Worley) noise.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum CellularReturnType {
    CellValue,
    #[default]
    Distance,
    Distance2,
    Distance2Add,
    Distance2Sub,
    Distance2Mul,
    Distance2Div,
}

/// Coordinate perturbation algorithm for domain warping.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum DomainWarpType {
    #[default]
    Simplex2,
    OpenSimplex2Reduced,
    BasicGrid,
}

/// Fractal layering mode for domain warping.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum DomainWarpFractalType {
    #[default]
    None,
    Progressive,
    Independent,
}

const PRIME_X: i32 = 501_125_321;
const PRIME_Y: i32 = 1_136_930_381;
const PRIME_Z: i32 = 1_720_413_743;
const PRIME_W: i32 = 1_066_037_191;

#[inline]
fn hash_2d(seed: i32, x: i32, y: i32) -> i32 {
    let mut hash = seed ^ x.wrapping_mul(PRIME_X) ^ y.wrapping_mul(PRIME_Y);
    hash = hash.wrapping_mul(0x27d4_eb2d);
    hash ^ (hash >> 15)
}

#[inline]
fn hash_3d(seed: i32, x: i32, y: i32, z: i32) -> i32 {
    let mut hash =
        seed ^ x.wrapping_mul(PRIME_X) ^ y.wrapping_mul(PRIME_Y) ^ z.wrapping_mul(PRIME_Z);
    hash = hash.wrapping_mul(0x27d4_eb2d);
    hash ^ (hash >> 15)
}

#[inline]
fn val_coord_2d(seed: i32, x: i32, y: i32) -> f32 {
    let h = hash_2d(seed, x, y);
    let u = (h.wrapping_mul(h) as u32) >> 8;
    (u as f32) * (1.0 / 8_388_608.0) - 1.0
}

#[inline]
fn val_coord_3d(seed: i32, x: i32, y: i32, z: i32) -> f32 {
    let h = hash_3d(seed, x, y, z);
    let u = (h.wrapping_mul(h) as u32) >> 8;
    (u as f32) * (1.0 / 8_388_608.0) - 1.0
}

#[inline]
fn grad_dot_2d_hashed(hash: i32, dx: f32, dy: f32) -> f32 {
    const GRADS_2D: [[f32; 2]; 16] = [
        [1.0, 0.0],
        [0.923_879_5, 0.382_683_4],
        [FRAC_1_SQRT_2, FRAC_1_SQRT_2],
        [0.382_683_4, 0.923_879_5],
        [0.0, 1.0],
        [-0.382_683_4, 0.923_879_5],
        [-FRAC_1_SQRT_2, FRAC_1_SQRT_2],
        [-0.923_879_5, 0.382_683_4],
        [-1.0, 0.0],
        [-0.923_879_5, -0.382_683_4],
        [-FRAC_1_SQRT_2, -FRAC_1_SQRT_2],
        [-0.382_683_4, -0.923_879_5],
        [0.0, -1.0],
        [0.382_683_4, -0.923_879_5],
        [FRAC_1_SQRT_2, -FRAC_1_SQRT_2],
        [0.923_879_5, -0.382_683_4],
    ];
    let g = GRADS_2D[(hash as usize) & 15];
    g[0] * dx + g[1] * dy
}

#[inline]
fn grad_dot_2d(seed: i32, xi: i32, yi: i32, dx: f32, dy: f32) -> f32 {
    grad_dot_2d_hashed(hash_2d(seed, xi, yi), dx, dy)
}

#[inline]
fn hash_base_2d(seed: i32, xb: i32, yb: i32) -> i32 {
    let mut hash = seed ^ xb ^ yb;
    hash = hash.wrapping_mul(0x27d4_eb2d);
    hash ^ (hash >> 15)
}

#[inline]
fn hash_base_4d(seed: i32, xb: i32, yb: i32, zb: i32, wb: i32) -> i32 {
    let mut hash = seed ^ xb ^ yb ^ zb ^ wb;
    hash = hash.wrapping_mul(0x27d4_eb2d);
    hash ^ (hash >> 15)
}

#[inline]
fn grad_dot_3d_hashed(hash: i32, dx: f32, dy: f32, dz: f32) -> f32 {
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    const GRADS_3D: [[f32; 3]; 16] = [
        [INV_SQRT2, INV_SQRT2, 0.0],
        [-INV_SQRT2, INV_SQRT2, 0.0],
        [INV_SQRT2, -INV_SQRT2, 0.0],
        [-INV_SQRT2, -INV_SQRT2, 0.0],
        [INV_SQRT2, 0.0, INV_SQRT2],
        [-INV_SQRT2, 0.0, INV_SQRT2],
        [INV_SQRT2, 0.0, -INV_SQRT2],
        [-INV_SQRT2, 0.0, -INV_SQRT2],
        [0.0, INV_SQRT2, INV_SQRT2],
        [0.0, -INV_SQRT2, INV_SQRT2],
        [0.0, INV_SQRT2, -INV_SQRT2],
        [0.0, -INV_SQRT2, -INV_SQRT2],
        [INV_SQRT2, INV_SQRT2, 0.0],
        [-INV_SQRT2, INV_SQRT2, 0.0],
        [0.0, -INV_SQRT2, INV_SQRT2],
        [0.0, -INV_SQRT2, -INV_SQRT2],
    ];
    let g = GRADS_3D[(hash as usize) & 15];
    g[0] * dx + g[1] * dy + g[2] * dz
}

#[inline]
fn grad_dot_3d(seed: i32, xi: i32, yi: i32, zi: i32, dx: f32, dy: f32, dz: f32) -> f32 {
    grad_dot_3d_hashed(hash_3d(seed, xi, yi, zi), dx, dy, dz)
}

#[inline]
fn grad_dot_4d_unscaled_branchless(hash: i32, dx: f32, dy: f32, dz: f32, dw: f32) -> f32 {
    let g = hash & 31;
    let axis = g >> 3;
    let a = if axis == 0 { dy } else { dx };
    let b = if axis <= 1 { dz } else { dy };
    let c = if axis == 3 { dz } else { dw };
    let sa = if (g & 4) == 0 { a } else { -a };
    let sb = if (g & 2) == 0 { b } else { -b };
    let sc = if (g & 1) == 0 { c } else { -c };
    sa + sb + sc
}

#[inline]
fn cubic_lerp_4(a: f32, b: f32, c: f32, d: f32, t: f32) -> f32 {
    let p = (d - c) - (a - b);
    let q = (a - b) - p;
    let r = c - a;
    ((p * t + q) * t + r) * t + b
}

/// Deterministic clean-room `FastNoiseLite` procedural generator.
///
/// Mirrors `FastNoiseLite` (`thirdparty/misc/FastNoiseLite.h`, `modules/noise/fastnoise_lite.h`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct FastNoiseLite {
    pub seed: i32,
    pub frequency: f32,
    pub noise_type: NoiseType,
    pub offset: [f32; 3],
    pub fractal_type: FractalType,
    pub fractal_octaves: u32,
    pub fractal_lacunarity: f32,
    pub fractal_gain: f32,
    pub fractal_weighted_strength: f32,
    pub fractal_ping_pong_strength: f32,
    pub cellular_distance_function: CellularDistanceFunction,
    pub cellular_return_type: CellularReturnType,
    pub cellular_jitter: f32,
    pub domain_warp_enabled: bool,
    pub domain_warp_type: DomainWarpType,
    pub domain_warp_amplitude: f32,
    pub domain_warp_frequency: f32,
    pub domain_warp_fractal_type: DomainWarpFractalType,
    pub domain_warp_fractal_octaves: u32,
    pub domain_warp_fractal_lacunarity: f32,
    pub domain_warp_fractal_gain: f32,
}

impl Default for FastNoiseLite {
    fn default() -> Self {
        Self::new(1337)
    }
}

impl FastNoiseLite {
    /// Create a default `FastNoiseLite` instance (`OpenSimplex2`, `Fbm`, `frequency = 0.01`).
    #[must_use]
    pub const fn new(seed: i32) -> Self {
        Self {
            seed,
            frequency: 0.01,
            noise_type: NoiseType::OpenSimplex2,
            offset: [0.0, 0.0, 0.0],
            fractal_type: FractalType::Fbm,
            fractal_octaves: 3,
            fractal_lacunarity: 2.0,
            fractal_gain: 0.5,
            fractal_weighted_strength: 0.0,
            fractal_ping_pong_strength: 2.0,
            cellular_distance_function: CellularDistanceFunction::EuclideanSq,
            cellular_return_type: CellularReturnType::Distance,
            cellular_jitter: 1.0,
            domain_warp_enabled: false,
            domain_warp_type: DomainWarpType::Simplex2,
            domain_warp_amplitude: 30.0,
            domain_warp_frequency: 0.05,
            domain_warp_fractal_type: DomainWarpFractalType::None,
            domain_warp_fractal_octaves: 3,
            domain_warp_fractal_lacunarity: 2.0,
            domain_warp_fractal_gain: 0.5,
        }
    }

    /// Evaluate 2D noise in `[-1.0, 1.0]` at `(x, y)` (applying offset, optional domain warp, and fractals).
    #[must_use]
    pub fn get_noise_2d(&self, x: f32, y: f32) -> f32 {
        let mut wx = sanitize_f32(x, 0.0) + sanitize_f32(self.offset[0], 0.0);
        let mut wy = sanitize_f32(y, 0.0) + sanitize_f32(self.offset[1], 0.0);
        if self.domain_warp_enabled {
            (wx, wy) = self.domain_warp_2d(wx, wy);
        }
        let freq = sanitize_f32(self.frequency, 0.01).abs().max(1e-6);
        let sx = wx * freq;
        let sy = wy * freq;
        self.sample_fractal_2d(sx, sy, None)
    }

    /// Evaluate 3D noise in `[-1.0, 1.0]` at `(x, y, z)`.
    #[must_use]
    pub fn get_noise_3d(&self, x: f32, y: f32, z: f32) -> f32 {
        let mut wx = sanitize_f32(x, 0.0) + sanitize_f32(self.offset[0], 0.0);
        let mut wy = sanitize_f32(y, 0.0) + sanitize_f32(self.offset[1], 0.0);
        let mut wz = sanitize_f32(z, 0.0) + sanitize_f32(self.offset[2], 0.0);
        if self.domain_warp_enabled {
            (wx, wy, wz) = self.domain_warp_3d(wx, wy, wz);
        }
        let freq = sanitize_f32(self.frequency, 0.01).abs().max(1e-6);
        self.sample_fractal_3d(wx * freq, wy * freq, wz * freq, None)
    }

    /// Seamless tileable 2D noise mapped onto a 4D torus for `(u, v)` in `[0.0, 1.0]`.
    ///
    /// Guarantees bit-exact edge continuity (`sample_seamless_2d(0.0, v, r) == sample_seamless_2d(1.0, v, r)`).
    #[must_use]
    pub fn sample_seamless_2d(&self, u: f32, v: f32, torus_radius: f32) -> f32 {
        let r = sanitize_f32(torus_radius, 2.0).abs().max(0.1);
        let au = sanitize_f32(u, 0.0).rem_euclid(1.0) * TAU;
        let av = sanitize_f32(v, 0.0).rem_euclid(1.0) * TAU;
        let x = r * au.cos() + sanitize_f32(self.offset[0], 0.0);
        let y = r * au.sin() + sanitize_f32(self.offset[1], 0.0);
        let z = r * av.cos() + sanitize_f32(self.offset[2], 0.0);
        let w = r * av.sin();

        let octaves = match self.fractal_type {
            FractalType::None => 1,
            _ => self.fractal_octaves.clamp(1, 16),
        };
        let lac = sanitize_f32(self.fractal_lacunarity, 2.0).max(0.1);
        let gain = sanitize_f32(self.fractal_gain, 0.5).clamp(0.0, 2.0);

        let mut freq = 1.0_f32;
        let mut amp = 1.0_f32;
        let mut norm = 0.0_f32;
        let mut sum = 0.0_f32;
        let mut seed = self.seed;

        for _ in 0..octaves {
            let n = Self::simplex_4d(seed, x * freq, y * freq, z * freq, w * freq);
            sum += self.shape_fractal(n) * amp;
            norm += amp;
            amp *= gain;
            freq *= lac;
            seed = seed.wrapping_add(1);
        }

        if norm > 1e-6 {
            (sum / norm).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    }

    /// Periodic 3D noise wrapping lattice coordinates cleanly modulo `period_cells >= 2`.
    #[must_use]
    pub fn get_noise_3d_periodic(&self, x: f32, y: f32, z: f32, period_cells: i32) -> f32 {
        let p = period_cells.max(2);
        let freq = sanitize_f32(self.frequency, 0.01).abs().max(1e-6);
        let sx = (sanitize_f32(x, 0.0) + sanitize_f32(self.offset[0], 0.0)) * freq;
        let sy = (sanitize_f32(y, 0.0) + sanitize_f32(self.offset[1], 0.0)) * freq;
        let sz = (sanitize_f32(z, 0.0) + sanitize_f32(self.offset[2], 0.0)) * freq;
        self.sample_fractal_3d(sx, sy, sz, Some(p))
    }

    /// Apply configured domain warp perturbation to `(x, y)` coordinates.
    #[must_use]
    pub fn domain_warp_2d(&self, x: f32, y: f32) -> (f32, f32) {
        let mut wx = sanitize_f32(x, 0.0);
        let mut wy = sanitize_f32(y, 0.0);
        let amp = sanitize_f32(self.domain_warp_amplitude, 30.0);
        let freq = sanitize_f32(self.domain_warp_frequency, 0.05)
            .abs()
            .max(1e-6);
        let octaves = match self.domain_warp_fractal_type {
            DomainWarpFractalType::None => 1,
            _ => self.domain_warp_fractal_octaves.clamp(1, 12),
        };
        let lac = sanitize_f32(self.domain_warp_fractal_lacunarity, 2.0).max(0.1);
        let gain = sanitize_f32(self.domain_warp_fractal_gain, 0.5).clamp(0.0, 2.0);

        let mut f = freq;
        let mut a = amp;
        let mut seed = self.seed;
        for _ in 0..octaves {
            let (px, py) = match self.domain_warp_fractal_type {
                DomainWarpFractalType::Independent => (x, y),
                _ => (wx, wy),
            };
            let (dx, dy) = self.single_warp_2d(seed, px * f, py * f);
            wx += dx * a;
            wy += dy * a;
            f *= lac;
            a *= gain;
            seed = seed.wrapping_add(13);
        }
        (wx, wy)
    }

    /// Apply configured domain warp perturbation to `(x, y, z)` coordinates.
    #[must_use]
    pub fn domain_warp_3d(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        let mut wx = sanitize_f32(x, 0.0);
        let mut wy = sanitize_f32(y, 0.0);
        let mut wz = sanitize_f32(z, 0.0);
        let amp = sanitize_f32(self.domain_warp_amplitude, 30.0);
        let freq = sanitize_f32(self.domain_warp_frequency, 0.05)
            .abs()
            .max(1e-6);
        let octaves = match self.domain_warp_fractal_type {
            DomainWarpFractalType::None => 1,
            _ => self.domain_warp_fractal_octaves.clamp(1, 12),
        };
        let lac = sanitize_f32(self.domain_warp_fractal_lacunarity, 2.0).max(0.1);
        let gain = sanitize_f32(self.domain_warp_fractal_gain, 0.5).clamp(0.0, 2.0);

        let mut f = freq;
        let mut a = amp;
        let mut seed = self.seed;
        for _ in 0..octaves {
            let (px, py, pz) = match self.domain_warp_fractal_type {
                DomainWarpFractalType::Independent => (x, y, z),
                _ => (wx, wy, wz),
            };
            let (dx, dy, dz) = self.single_warp_3d(seed, px * f, py * f, pz * f);
            wx += dx * a;
            wy += dy * a;
            wz += dz * a;
            f *= lac;
            a *= gain;
            seed = seed.wrapping_add(17);
        }
        (wx, wy, wz)
    }

    fn single_warp_2d(&self, seed: i32, x: f32, y: f32) -> (f32, f32) {
        match self.domain_warp_type {
            DomainWarpType::Simplex2 | DomainWarpType::OpenSimplex2Reduced => (
                Self::simplex_2d(seed, x, y),
                Self::simplex_2d(seed.wrapping_add(101), x + 13.7, y - 9.2),
            ),
            DomainWarpType::BasicGrid => (
                Self::value_2d(seed, x, y, None),
                Self::value_2d(seed.wrapping_add(101), x + 7.3, y - 4.1, None),
            ),
        }
    }

    fn single_warp_3d(&self, seed: i32, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        match self.domain_warp_type {
            DomainWarpType::Simplex2 | DomainWarpType::OpenSimplex2Reduced => (
                Self::simplex_3d(seed, x, y, z),
                Self::simplex_3d(seed.wrapping_add(101), x + 11.1, y - 5.3, z + 3.7),
                Self::simplex_3d(seed.wrapping_add(202), x - 7.9, y + 8.4, z - 12.2),
            ),
            DomainWarpType::BasicGrid => (
                Self::value_3d(seed, x, y, z, None),
                Self::value_3d(seed.wrapping_add(101), x + 5.1, y - 2.3, z + 4.7, None),
                Self::value_3d(seed.wrapping_add(202), x - 3.9, y + 6.4, z - 8.2, None),
            ),
        }
    }

    #[inline]
    fn ping_pong(t: f32) -> f32 {
        let t2 = t - (t * 0.5).floor() * 2.0;
        if t2 < 1.0 { t2 } else { 2.0 - t2 }
    }

    #[inline]
    fn shape_fractal(&self, n: f32) -> f32 {
        match self.fractal_type {
            FractalType::None | FractalType::Fbm => n,
            FractalType::Ridged => 1.0 - n.abs() * 2.0,
            FractalType::PingPong => {
                let s = sanitize_f32(self.fractal_ping_pong_strength, 2.0).max(0.1);
                Self::ping_pong((n + 1.0) * s) * 2.0 - 1.0
            }
        }
    }

    fn accumulate_fractal(&self, lac: f32, mut sample_octave: impl FnMut(i32, f32) -> f32) -> f32 {
        let octaves = match self.fractal_type {
            FractalType::None => 1,
            _ => self.fractal_octaves.clamp(1, 16),
        };
        let gain = sanitize_f32(self.fractal_gain, 0.5).clamp(0.0, 2.0);
        let ws = sanitize_f32(self.fractal_weighted_strength, 0.0).clamp(0.0, 1.0);

        let mut freq = 1.0_f32;
        let mut amp = 1.0_f32;
        let mut norm = 0.0_f32;
        let mut sum = 0.0_f32;
        let mut weight = 1.0_f32;
        let mut seed = self.seed;

        for _ in 0..octaves {
            let raw = self.shape_fractal(sample_octave(seed, freq));
            let w_amp = amp * weight;
            sum += raw * w_amp;
            norm += w_amp.abs();
            weight = lerp_f32(1.0, (raw * 0.5 + 0.5).clamp(0.0, 1.0), ws);
            amp *= gain;
            freq *= lac;
            seed = seed.wrapping_add(1);
        }

        if norm > 1e-6 {
            (sum / norm).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    }

    fn sample_fractal_2d(&self, x: f32, y: f32, period: Option<i32>) -> f32 {
        let lac = sanitize_f32(self.fractal_lacunarity, 2.0).max(0.1);
        self.accumulate_fractal(lac, |seed, freq| {
            self.single_2d(seed, x * freq, y * freq, period)
        })
    }

    fn sample_fractal_3d(&self, x: f32, y: f32, z: f32, period: Option<i32>) -> f32 {
        let lac_raw = sanitize_f32(self.fractal_lacunarity, 2.0).max(0.1);
        let lac = if period.is_some() {
            lac_raw.round().max(1.0)
        } else {
            lac_raw
        };
        self.accumulate_fractal(lac, |seed, freq| {
            let oct_period = period.map(|p| (p as f32 * freq).round().max(2.0) as i32);
            self.single_3d(seed, x * freq, y * freq, z * freq, oct_period)
        })
    }

    #[inline]
    fn wrap_coord(i: i32, period: Option<i32>) -> i32 {
        match period {
            Some(p) => i.rem_euclid(p),
            None => i,
        }
    }

    fn single_2d(&self, seed: i32, x: f32, y: f32, period: Option<i32>) -> f32 {
        match self.noise_type {
            NoiseType::OpenSimplex2 => Self::simplex_2d(seed, x, y),
            NoiseType::OpenSimplex2S => Self::simplex_2d_smooth(seed, x, y),
            NoiseType::Perlin => Self::perlin_2d(seed, x, y, period),
            NoiseType::Value => Self::value_2d(seed, x, y, period),
            NoiseType::ValueCubic => Self::value_cubic_2d(seed, x, y, period),
            NoiseType::Cellular => self.cellular_2d(seed, x, y, period),
        }
    }

    fn single_3d(&self, seed: i32, x: f32, y: f32, z: f32, period: Option<i32>) -> f32 {
        match self.noise_type {
            NoiseType::OpenSimplex2 if period.is_none() => Self::simplex_3d(seed, x, y, z),
            NoiseType::OpenSimplex2S if period.is_none() => Self::simplex_3d_smooth(seed, x, y, z),
            NoiseType::OpenSimplex2 | NoiseType::OpenSimplex2S | NoiseType::Perlin => {
                Self::perlin_3d(seed, x, y, z, period)
            }
            NoiseType::Value => Self::value_3d(seed, x, y, z, period),
            NoiseType::ValueCubic => Self::value_cubic_3d(seed, x, y, z, period),
            NoiseType::Cellular => self.cellular_3d(seed, x, y, z, period),
        }
    }

    fn value_2d(seed: i32, x: f32, y: f32, period: Option<i32>) -> f32 {
        let x0f = x.floor();
        let y0f = y.floor();
        let x0 = x0f as i32;
        let y0 = y0f as i32;
        let xs = smoothstep_quintic(x - x0f);
        let ys = smoothstep_quintic(y - y0f);

        let ix0 = Self::wrap_coord(x0, period);
        let iy0 = Self::wrap_coord(y0, period);
        let ix1 = Self::wrap_coord(x0.wrapping_add(1), period);
        let iy1 = Self::wrap_coord(y0.wrapping_add(1), period);

        let xf0 = lerp_f32(
            val_coord_2d(seed, ix0, iy0),
            val_coord_2d(seed, ix1, iy0),
            xs,
        );
        let xf1 = lerp_f32(
            val_coord_2d(seed, ix0, iy1),
            val_coord_2d(seed, ix1, iy1),
            xs,
        );
        lerp_f32(xf0, xf1, ys).clamp(-1.0, 1.0)
    }

    fn value_3d(seed: i32, x: f32, y: f32, z: f32, period: Option<i32>) -> f32 {
        let x0f = x.floor();
        let y0f = y.floor();
        let z0f = z.floor();
        let x0 = x0f as i32;
        let y0 = y0f as i32;
        let z0 = z0f as i32;
        let xs = smoothstep_quintic(x - x0f);
        let ys = smoothstep_quintic(y - y0f);
        let zs = smoothstep_quintic(z - z0f);

        let ix0 = Self::wrap_coord(x0, period);
        let iy0 = Self::wrap_coord(y0, period);
        let iz0 = Self::wrap_coord(z0, period);
        let ix1 = Self::wrap_coord(x0.wrapping_add(1), period);
        let iy1 = Self::wrap_coord(y0.wrapping_add(1), period);
        let iz1 = Self::wrap_coord(z0.wrapping_add(1), period);

        let xf00 = lerp_f32(
            val_coord_3d(seed, ix0, iy0, iz0),
            val_coord_3d(seed, ix1, iy0, iz0),
            xs,
        );
        let xf10 = lerp_f32(
            val_coord_3d(seed, ix0, iy1, iz0),
            val_coord_3d(seed, ix1, iy1, iz0),
            xs,
        );
        let xf01 = lerp_f32(
            val_coord_3d(seed, ix0, iy0, iz1),
            val_coord_3d(seed, ix1, iy0, iz1),
            xs,
        );
        let xf11 = lerp_f32(
            val_coord_3d(seed, ix0, iy1, iz1),
            val_coord_3d(seed, ix1, iy1, iz1),
            xs,
        );
        let yf0 = lerp_f32(xf00, xf10, ys);
        let yf1 = lerp_f32(xf01, xf11, ys);
        lerp_f32(yf0, yf1, zs).clamp(-1.0, 1.0)
    }

    fn value_cubic_2d(seed: i32, x: f32, y: f32, period: Option<i32>) -> f32 {
        let x1f = x.floor();
        let y1f = y.floor();
        let x1 = x1f as i32;
        let y1 = y1f as i32;
        let xs = x - x1f;
        let ys = y - y1f;

        let mut rows = [0.0_f32; 4];
        for (ry, dy) in (-1..=2).enumerate() {
            let cy = Self::wrap_coord(y1.wrapping_add(dy), period);
            let a = val_coord_2d(seed, Self::wrap_coord(x1.wrapping_sub(1), period), cy);
            let b = val_coord_2d(seed, Self::wrap_coord(x1, period), cy);
            let c = val_coord_2d(seed, Self::wrap_coord(x1.wrapping_add(1), period), cy);
            let d = val_coord_2d(seed, Self::wrap_coord(x1.wrapping_add(2), period), cy);
            rows[ry] = cubic_lerp_4(a, b, c, d, xs);
        }
        (cubic_lerp_4(rows[0], rows[1], rows[2], rows[3], ys) * 0.65).clamp(-1.0, 1.0)
    }

    fn value_cubic_3d(seed: i32, x: f32, y: f32, z: f32, period: Option<i32>) -> f32 {
        let x1f = x.floor();
        let y1f = y.floor();
        let z1f = z.floor();
        let x1 = x1f as i32;
        let y1 = y1f as i32;
        let z1 = z1f as i32;
        let xs = x - x1f;
        let ys = y - y1f;
        let zs = z - z1f;

        let mut planes = [0.0_f32; 4];
        for (rz, dz) in (-1..=2).enumerate() {
            let cz = Self::wrap_coord(z1.wrapping_add(dz), period);
            let mut rows = [0.0_f32; 4];
            for (ry, dy) in (-1..=2).enumerate() {
                let cy = Self::wrap_coord(y1.wrapping_add(dy), period);
                let a = val_coord_3d(seed, Self::wrap_coord(x1.wrapping_sub(1), period), cy, cz);
                let b = val_coord_3d(seed, Self::wrap_coord(x1, period), cy, cz);
                let c = val_coord_3d(seed, Self::wrap_coord(x1.wrapping_add(1), period), cy, cz);
                let d = val_coord_3d(seed, Self::wrap_coord(x1.wrapping_add(2), period), cy, cz);
                rows[ry] = cubic_lerp_4(a, b, c, d, xs);
            }
            planes[rz] = cubic_lerp_4(rows[0], rows[1], rows[2], rows[3], ys);
        }
        (cubic_lerp_4(planes[0], planes[1], planes[2], planes[3], zs) * 0.45).clamp(-1.0, 1.0)
    }

    fn perlin_2d(seed: i32, x: f32, y: f32, period: Option<i32>) -> f32 {
        let x0f = x.floor();
        let y0f = y.floor();
        let x0 = x0f as i32;
        let y0 = y0f as i32;
        let dx0 = x - x0f;
        let dy0 = y - y0f;
        let dx1 = dx0 - 1.0;
        let dy1 = dy0 - 1.0;
        let xs = smoothstep_quintic(dx0);
        let ys = smoothstep_quintic(dy0);

        let (xb0, xb1, yb0, yb1) = match period {
            None => {
                let xb0 = x0.wrapping_mul(PRIME_X);
                let yb0 = y0.wrapping_mul(PRIME_Y);
                (
                    xb0,
                    xb0.wrapping_add(PRIME_X),
                    yb0,
                    yb0.wrapping_add(PRIME_Y),
                )
            }
            Some(p) => (
                x0.rem_euclid(p).wrapping_mul(PRIME_X),
                x0.wrapping_add(1).rem_euclid(p).wrapping_mul(PRIME_X),
                y0.rem_euclid(p).wrapping_mul(PRIME_Y),
                y0.wrapping_add(1).rem_euclid(p).wrapping_mul(PRIME_Y),
            ),
        };

        let n00 = grad_dot_2d_hashed(hash_base_2d(seed, xb0, yb0), dx0, dy0);
        let n10 = grad_dot_2d_hashed(hash_base_2d(seed, xb1, yb0), dx1, dy0);
        let n01 = grad_dot_2d_hashed(hash_base_2d(seed, xb0, yb1), dx0, dy1);
        let n11 = grad_dot_2d_hashed(hash_base_2d(seed, xb1, yb1), dx1, dy1);

        let xf0 = lerp_f32(n00, n10, xs);
        let xf1 = lerp_f32(n01, n11, xs);
        (lerp_f32(xf0, xf1, ys) * SQRT_2).clamp(-1.0, 1.0)
    }

    fn perlin_3d(seed: i32, x: f32, y: f32, z: f32, period: Option<i32>) -> f32 {
        let x0f = x.floor();
        let y0f = y.floor();
        let z0f = z.floor();
        let x0 = x0f as i32;
        let y0 = y0f as i32;
        let z0 = z0f as i32;
        let dx0 = x - x0f;
        let dy0 = y - y0f;
        let dz0 = z - z0f;
        let dx1 = dx0 - 1.0;
        let dy1 = dy0 - 1.0;
        let dz1 = dz0 - 1.0;
        let xs = smoothstep_quintic(dx0);
        let ys = smoothstep_quintic(dy0);
        let zs = smoothstep_quintic(dz0);

        let ix0 = Self::wrap_coord(x0, period);
        let iy0 = Self::wrap_coord(y0, period);
        let iz0 = Self::wrap_coord(z0, period);
        let ix1 = Self::wrap_coord(x0.wrapping_add(1), period);
        let iy1 = Self::wrap_coord(y0.wrapping_add(1), period);
        let iz1 = Self::wrap_coord(z0.wrapping_add(1), period);

        let xf00 = lerp_f32(
            grad_dot_3d(seed, ix0, iy0, iz0, dx0, dy0, dz0),
            grad_dot_3d(seed, ix1, iy0, iz0, dx1, dy0, dz0),
            xs,
        );
        let xf10 = lerp_f32(
            grad_dot_3d(seed, ix0, iy1, iz0, dx0, dy1, dz0),
            grad_dot_3d(seed, ix1, iy1, iz0, dx1, dy1, dz0),
            xs,
        );
        let xf01 = lerp_f32(
            grad_dot_3d(seed, ix0, iy0, iz1, dx0, dy0, dz1),
            grad_dot_3d(seed, ix1, iy0, iz1, dx1, dy0, dz1),
            xs,
        );
        let xf11 = lerp_f32(
            grad_dot_3d(seed, ix0, iy1, iz1, dx0, dy1, dz1),
            grad_dot_3d(seed, ix1, iy1, iz1, dx1, dy1, dz1),
            xs,
        );
        let yf0 = lerp_f32(xf00, xf10, ys);
        let yf1 = lerp_f32(xf01, xf11, ys);
        (lerp_f32(yf0, yf1, zs) * 1.15).clamp(-1.0, 1.0)
    }

    fn simplex_2d_with_radius(seed: i32, x: f32, y: f32, r2_max: f32, gain: f32) -> f32 {
        const F2: f32 = 0.366_025_42; // (sqrt(3) - 1) / 2
        const G2: f32 = 0.211_324_87; // (3 - sqrt(3)) / 6

        let s = (x + y) * F2;
        let i_f = (x + s).floor();
        let j_f = (y + s).floor();
        let i = i_f as i32;
        let j = j_f as i32;
        let t = (i_f + j_f) * G2;
        let x0 = x - (i_f - t);
        let y0 = y - (j_f - t);

        let (i1, j1) = if x0 > y0 { (1, 0) } else { (0, 1) };
        let x1 = x0 - (i1 as f32) + G2;
        let y1 = y0 - (j1 as f32) + G2;
        let x2 = x0 - 1.0 + 2.0 * G2;
        let y2 = y0 - 1.0 + 2.0 * G2;

        let mut value = 0.0_f32;
        for (ox, oy, dx, dy) in [(0, 0, x0, y0), (i1, j1, x1, y1), (1, 1, x2, y2)] {
            let attn = r2_max - dx * dx - dy * dy;
            if attn > 0.0 {
                let a2 = attn * attn;
                value +=
                    a2 * a2 * grad_dot_2d(seed, i.wrapping_add(ox), j.wrapping_add(oy), dx, dy);
            }
        }
        (value * gain).clamp(-1.0, 1.0)
    }

    fn simplex_2d(seed: i32, x: f32, y: f32) -> f32 {
        Self::simplex_2d_with_radius(seed, x, y, 0.5, 70.0)
    }

    fn simplex_2d_smooth(seed: i32, x: f32, y: f32) -> f32 {
        Self::simplex_2d_with_radius(seed, x, y, 0.6, 36.0)
    }

    fn simplex_3d_with_radius(seed: i32, x: f32, y: f32, z: f32, r2_max: f32, gain: f32) -> f32 {
        const F3: f32 = 1.0 / 3.0;
        const G3: f32 = 1.0 / 6.0;

        let s = (x + y + z) * F3;
        let i_f = (x + s).floor();
        let j_f = (y + s).floor();
        let k_f = (z + s).floor();
        let i = i_f as i32;
        let j = j_f as i32;
        let k = k_f as i32;
        let t = (i_f + j_f + k_f) * G3;
        let x0 = x - (i_f - t);
        let y0 = y - (j_f - t);
        let z0 = z - (k_f - t);

        let (i1, j1, k1, i2, j2, k2) = if x0 >= y0 {
            if y0 >= z0 {
                (1, 0, 0, 1, 1, 0)
            } else if x0 >= z0 {
                (1, 0, 0, 1, 0, 1)
            } else {
                (0, 0, 1, 1, 0, 1)
            }
        } else if y0 < z0 {
            (0, 0, 1, 0, 1, 1)
        } else if x0 < z0 {
            (0, 1, 0, 0, 1, 1)
        } else {
            (0, 1, 0, 1, 1, 0)
        };

        let x1 = x0 - (i1 as f32) + G3;
        let y1 = y0 - (j1 as f32) + G3;
        let z1 = z0 - (k1 as f32) + G3;
        let x2 = x0 - (i2 as f32) + 2.0 * G3;
        let y2 = y0 - (j2 as f32) + 2.0 * G3;
        let z2 = z0 - (k2 as f32) + 2.0 * G3;
        let x3 = x0 - 1.0 + 3.0 * G3;
        let y3 = y0 - 1.0 + 3.0 * G3;
        let z3 = z0 - 1.0 + 3.0 * G3;

        let mut value = 0.0_f32;
        for (ox, oy, oz, dx, dy, dz) in [
            (0, 0, 0, x0, y0, z0),
            (i1, j1, k1, x1, y1, z1),
            (i2, j2, k2, x2, y2, z2),
            (1, 1, 1, x3, y3, z3),
        ] {
            let attn = r2_max - dx * dx - dy * dy - dz * dz;
            if attn > 0.0 {
                let a2 = attn * attn;
                value += a2
                    * a2
                    * grad_dot_3d(
                        seed,
                        i.wrapping_add(ox),
                        j.wrapping_add(oy),
                        k.wrapping_add(oz),
                        dx,
                        dy,
                        dz,
                    );
            }
        }
        (value * gain).clamp(-1.0, 1.0)
    }

    fn simplex_3d(seed: i32, x: f32, y: f32, z: f32) -> f32 {
        Self::simplex_3d_with_radius(seed, x, y, z, 0.5, 42.0)
    }

    fn simplex_3d_smooth(seed: i32, x: f32, y: f32, z: f32) -> f32 {
        Self::simplex_3d_with_radius(seed, x, y, z, 0.6, 28.0)
    }

    #[inline]
    fn simplex_4d(seed: i32, x: f32, y: f32, z: f32, w: f32) -> f32 {
        const F4: f32 = 0.309_017; // (sqrt(5) - 1) / 4
        const G4: f32 = 0.138_196_6; // (5 - sqrt(5)) / 20
        const GAIN_4D: f32 = 27.0 * 0.577_350_26; // 27.0 * INV_SQRT3

        let s = (x + y + z + w) * F4;
        let i_f = (x + s).floor();
        let j_f = (y + s).floor();
        let k_f = (z + s).floor();
        let l_f = (w + s).floor();
        let i = i_f as i32;
        let j = j_f as i32;
        let k = k_f as i32;
        let l = l_f as i32;
        let t = (i_f + j_f + k_f + l_f) * G4;
        let x0 = x - (i_f - t);
        let y0 = y - (j_f - t);
        let z0 = z - (k_f - t);
        let w0 = w - (l_f - t);

        // Compute rank in scalar registers (branchless ternary counts, zero array traffic).
        let c01 = i32::from(x0 > y0);
        let c02 = i32::from(x0 > z0);
        let c03 = i32::from(x0 > w0);
        let c12 = i32::from(y0 > z0);
        let c13 = i32::from(y0 > w0);
        let c23 = i32::from(z0 > w0);
        let r0 = c01 + c02 + c03;
        let r1 = (1 - c01) + c12 + c13;
        let r2 = (1 - c02) + (1 - c12) + c23;
        let r3 = (1 - c03) + (1 - c13) + (1 - c23);

        // Precompute prime bases once; corner offsets add PRIME_* with zero multiplies.
        let ib0 = i.wrapping_mul(PRIME_X);
        let jb0 = j.wrapping_mul(PRIME_Y);
        let kb0 = k.wrapping_mul(PRIME_Z);
        let lb0 = l.wrapping_mul(PRIME_W);
        let ib1 = ib0.wrapping_add(PRIME_X);
        let jb1 = jb0.wrapping_add(PRIME_Y);
        let kb1 = kb0.wrapping_add(PRIME_Z);
        let lb1 = lb0.wrapping_add(PRIME_W);

        // Corner 0
        let a0 = (0.6 - x0 * x0 - y0 * y0 - z0 * z0 - w0 * w0).max(0.0);
        let a02 = a0 * a0;
        let mut value =
            a02 * a02 * grad_dot_4d_unscaled_branchless(hash_base_4d(seed, ib0, jb0, kb0, lb0), x0, y0, z0, w0);

        // Corner 1 (threshold 3)
        let (x1, hx1) = if r0 >= 3 { (x0 - 1.0 + G4, ib1) } else { (x0 + G4, ib0) };
        let (y1, hy1) = if r1 >= 3 { (y0 - 1.0 + G4, jb1) } else { (y0 + G4, jb0) };
        let (z1, hz1) = if r2 >= 3 { (z0 - 1.0 + G4, kb1) } else { (z0 + G4, kb0) };
        let (w1, hw1) = if r3 >= 3 { (w0 - 1.0 + G4, lb1) } else { (w0 + G4, lb0) };
        let a1 = (0.6 - x1 * x1 - y1 * y1 - z1 * z1 - w1 * w1).max(0.0);
        let a12 = a1 * a1;
        value += a12 * a12 * grad_dot_4d_unscaled_branchless(hash_base_4d(seed, hx1, hy1, hz1, hw1), x1, y1, z1, w1);

        // Corner 2 (threshold 2)
        const G2: f32 = 2.0 * G4;
        let (x2, hx2) = if r0 >= 2 { (x0 - 1.0 + G2, ib1) } else { (x0 + G2, ib0) };
        let (y2, hy2) = if r1 >= 2 { (y0 - 1.0 + G2, jb1) } else { (y0 + G2, jb0) };
        let (z2, hz2) = if r2 >= 2 { (z0 - 1.0 + G2, kb1) } else { (z0 + G2, kb0) };
        let (w2, hw2) = if r3 >= 2 { (w0 - 1.0 + G2, lb1) } else { (w0 + G2, lb0) };
        let a2c = (0.6 - x2 * x2 - y2 * y2 - z2 * z2 - w2 * w2).max(0.0);
        let a22 = a2c * a2c;
        value += a22 * a22 * grad_dot_4d_unscaled_branchless(hash_base_4d(seed, hx2, hy2, hz2, hw2), x2, y2, z2, w2);

        // Corner 3 (threshold 1)
        const G3: f32 = 3.0 * G4;
        let (x3, hx3) = if r0 >= 1 { (x0 - 1.0 + G3, ib1) } else { (x0 + G3, ib0) };
        let (y3, hy3) = if r1 >= 1 { (y0 - 1.0 + G3, jb1) } else { (y0 + G3, jb0) };
        let (z3, hz3) = if r2 >= 1 { (z0 - 1.0 + G3, kb1) } else { (z0 + G3, kb0) };
        let (w3, hw3) = if r3 >= 1 { (w0 - 1.0 + G3, lb1) } else { (w0 + G3, lb0) };
        let a3 = (0.6 - x3 * x3 - y3 * y3 - z3 * z3 - w3 * w3).max(0.0);
        let a32 = a3 * a3;
        value += a32 * a32 * grad_dot_4d_unscaled_branchless(hash_base_4d(seed, hx3, hy3, hz3, hw3), x3, y3, z3, w3);

        // Corner 4 (1, 1, 1, 1)
        const OFF4: f32 = -1.0 + 4.0 * G4;
        let x4 = x0 + OFF4;
        let y4 = y0 + OFF4;
        let z4 = z0 + OFF4;
        let w4 = w0 + OFF4;
        let a4 = (0.6 - x4 * x4 - y4 * y4 - z4 * z4 - w4 * w4).max(0.0);
        let a42 = a4 * a4;
        value += a42 * a42 * grad_dot_4d_unscaled_branchless(hash_base_4d(seed, ib1, jb1, kb1, lb1), x4, y4, z4, w4);

        (value * GAIN_4D).clamp(-1.0, 1.0)
    }

    /// Safe 4-lane SoA `simplex_4d` for auto-vectorized NEON/SSE/AVX2 tile generation.
    #[inline]
    fn simplex_4d_x4(seed: i32, x: [f32; 4], y: [f32; 4], z: f32, w: f32) -> [f32; 4] {
        const F4: f32 = 0.309_017;
        const G4: f32 = 0.138_196_6;
        const G2: f32 = 2.0 * G4;
        const G3: f32 = 3.0 * G4;
        const OFF4: f32 = -1.0 + 4.0 * G4;
        const GAIN_4D: f32 = 27.0 * 0.577_350_26;
        let zw = z + w;
        let mut val = [0.0f32; 4];
        for lane in 0..4 {
            let xl = x[lane];
            let yl = y[lane];
            let s = (xl + yl + zw) * F4;
            let i_f = (xl + s).floor();
            let j_f = (yl + s).floor();
            let k_f = (z + s).floor();
            let l_f = (w + s).floor();
            let t = (i_f + j_f + k_f + l_f) * G4;
            let xx = xl - (i_f - t);
            let yy = yl - (j_f - t);
            let zz = z - (k_f - t);
            let ww = w - (l_f - t);
            let ib = (i_f as i32).wrapping_mul(PRIME_X);
            let jb = (j_f as i32).wrapping_mul(PRIME_Y);
            let kb = (k_f as i32).wrapping_mul(PRIME_Z);
            let lb = (l_f as i32).wrapping_mul(PRIME_W);
            let ib1 = ib.wrapping_add(PRIME_X);
            let jb1 = jb.wrapping_add(PRIME_Y);
            let kb1 = kb.wrapping_add(PRIME_Z);
            let lb1 = lb.wrapping_add(PRIME_W);

            let c01 = i32::from(xx > yy);
            let c02 = i32::from(xx > zz);
            let c03 = i32::from(xx > ww);
            let c12 = i32::from(yy > zz);
            let c13 = i32::from(yy > ww);
            let c23 = i32::from(zz > ww);
            let r0 = c01 + c02 + c03;
            let r1 = (1 - c01) + c12 + c13;
            let r2 = (1 - c02) + (1 - c12) + c23;
            let r3 = (1 - c03) + (1 - c13) + (1 - c23);

            let a0 = (0.6 - xx * xx - yy * yy - zz * zz - ww * ww).max(0.0);
            let a02 = a0 * a0;
            let mut acc =
                a02 * a02 * grad_dot_4d_unscaled_branchless(hash_base_4d(seed, ib, jb, kb, lb), xx, yy, zz, ww);

            let (x1, hx1) = if r0 >= 3 { (xx - 1.0 + G4, ib1) } else { (xx + G4, ib) };
            let (y1, hy1) = if r1 >= 3 { (yy - 1.0 + G4, jb1) } else { (yy + G4, jb) };
            let (z1, hz1) = if r2 >= 3 { (zz - 1.0 + G4, kb1) } else { (zz + G4, kb) };
            let (w1, hw1) = if r3 >= 3 { (ww - 1.0 + G4, lb1) } else { (ww + G4, lb) };
            let a1 = (0.6 - x1 * x1 - y1 * y1 - z1 * z1 - w1 * w1).max(0.0);
            let a12 = a1 * a1;
            acc += a12 * a12 * grad_dot_4d_unscaled_branchless(hash_base_4d(seed, hx1, hy1, hz1, hw1), x1, y1, z1, w1);

            let (x2, hx2) = if r0 >= 2 { (xx - 1.0 + G2, ib1) } else { (xx + G2, ib) };
            let (y2, hy2) = if r1 >= 2 { (yy - 1.0 + G2, jb1) } else { (yy + G2, jb) };
            let (z2, hz2) = if r2 >= 2 { (zz - 1.0 + G2, kb1) } else { (zz + G2, kb) };
            let (w2, hw2) = if r3 >= 2 { (ww - 1.0 + G2, lb1) } else { (ww + G2, lb) };
            let a2c = (0.6 - x2 * x2 - y2 * y2 - z2 * z2 - w2 * w2).max(0.0);
            let a22 = a2c * a2c;
            acc += a22 * a22 * grad_dot_4d_unscaled_branchless(hash_base_4d(seed, hx2, hy2, hz2, hw2), x2, y2, z2, w2);

            let (x3, hx3) = if r0 >= 1 { (xx - 1.0 + G3, ib1) } else { (xx + G3, ib) };
            let (y3, hy3) = if r1 >= 1 { (yy - 1.0 + G3, jb1) } else { (yy + G3, jb) };
            let (z3, hz3) = if r2 >= 1 { (zz - 1.0 + G3, kb1) } else { (zz + G3, kb) };
            let (w3, hw3) = if r3 >= 1 { (ww - 1.0 + G3, lb1) } else { (ww + G3, lb) };
            let a3 = (0.6 - x3 * x3 - y3 * y3 - z3 * z3 - w3 * w3).max(0.0);
            let a32 = a3 * a3;
            acc += a32 * a32 * grad_dot_4d_unscaled_branchless(hash_base_4d(seed, hx3, hy3, hz3, hw3), x3, y3, z3, w3);

            let x4 = xx + OFF4;
            let y4 = yy + OFF4;
            let z4 = zz + OFF4;
            let w4 = ww + OFF4;
            let a4 = (0.6 - x4 * x4 - y4 * y4 - z4 * z4 - w4 * w4).max(0.0);
            let a42 = a4 * a4;
            acc += a42 * a42 * grad_dot_4d_unscaled_branchless(hash_base_4d(seed, ib1, jb1, kb1, lb1), x4, y4, z4, w4);

            val[lane] = (acc * GAIN_4D).clamp(-1.0, 1.0);
        }
        val
    }

    fn cellular_2d(&self, seed: i32, x: f32, y: f32, period: Option<i32>) -> f32 {
        const INV_127_5: f32 = 1.0 / 127.5;
        let xr = x.round() as i32;
        let yr = y.round() as i32;
        let jitter = sanitize_f32(self.cellular_jitter, 1.0).clamp(0.0, 1.5) * 0.437_016;
        let j_scale = jitter * INV_127_5;
        let mut dist0 = f32::MAX;
        let mut dist1 = f32::MAX;
        let mut closest_hash = 0i32;

        match (period, self.cellular_distance_function) {
            (None, CellularDistanceFunction::Euclidean | CellularDistanceFunction::EuclideanSq) => {
                let mut yb = (yr - 1).wrapping_mul(PRIME_Y);
                let xb_start = (xr - 1).wrapping_mul(PRIME_X);
                for yi in (yr - 1)..=(yr + 1) {
                    let dy_base = yi as f32 - y;
                    let yb_seed = seed ^ yb;
                    let mut xb = xb_start;
                    for xi in (xr - 1)..=(xr + 1) {
                        let mut h = yb_seed ^ xb;
                        h = h.wrapping_mul(0x27d4_eb2d);
                        h ^= h >> 15;
                        let jx = (h & 0xFF) as f32 * j_scale - jitter;
                        let jy = ((h >> 8) & 0xFF) as f32 * j_scale - jitter;
                        let dx = (xi as f32 - x) + jx;
                        let dy = dy_base + jy;
                        let d = dx * dx + dy * dy;
                        if d < dist0 {
                            dist1 = dist0;
                            dist0 = d;
                            closest_hash = h;
                        } else if d < dist1 {
                            dist1 = d;
                        }
                        xb = xb.wrapping_add(PRIME_X);
                    }
                    yb = yb.wrapping_add(PRIME_Y);
                }
            }
            _ => {
                for yi in (yr - 1)..=(yr + 1) {
                    let cy = Self::wrap_coord(yi, period);
                    for xi in (xr - 1)..=(xr + 1) {
                        let cx = Self::wrap_coord(xi, period);
                        let h = hash_2d(seed, cx, cy);
                        let jx = (h & 0xFF) as f32 * j_scale - jitter;
                        let jy = ((h >> 8) & 0xFF) as f32 * j_scale - jitter;
                        let dx = (xi as f32) + jx - x;
                        let dy = (yi as f32) + jy - y;
                        let d = match self.cellular_distance_function {
                            CellularDistanceFunction::Euclidean
                            | CellularDistanceFunction::EuclideanSq => dx * dx + dy * dy,
                            CellularDistanceFunction::Manhattan => dx.abs() + dy.abs(),
                            CellularDistanceFunction::Hybrid => {
                                (dx.abs() + dy.abs()) + (dx * dx + dy * dy)
                            }
                        };
                        if d < dist0 {
                            dist1 = dist0;
                            dist0 = d;
                            closest_hash = h;
                        } else if d < dist1 {
                            dist1 = d;
                        }
                    }
                }
            }
        }

        self.finalize_cellular(dist0, dist1, closest_hash)
    }

    fn cellular_3d(&self, seed: i32, x: f32, y: f32, z: f32, period: Option<i32>) -> f32 {
        let xr = x.round() as i32;
        let yr = y.round() as i32;
        let zr = z.round() as i32;
        let jitter = sanitize_f32(self.cellular_jitter, 1.0).clamp(0.0, 1.5) * 0.396_143;

        let mut dist0 = f32::MAX;
        let mut dist1 = f32::MAX;
        let mut closest_hash = 0i32;

        for zi in (zr - 1)..=(zr + 1) {
            let cz = Self::wrap_coord(zi, period);
            for yi in (yr - 1)..=(yr + 1) {
                let cy = Self::wrap_coord(yi, period);
                for xi in (xr - 1)..=(xr + 1) {
                    let cx = Self::wrap_coord(xi, period);
                    let h = hash_3d(seed, cx, cy, cz);
                    let jx = (((h & 0xFF) as f32) / 127.5 - 1.0) * jitter;
                    let jy = ((((h >> 8) & 0xFF) as f32) / 127.5 - 1.0) * jitter;
                    let jz = ((((h >> 16) & 0xFF) as f32) / 127.5 - 1.0) * jitter;
                    let dx = (xi as f32) + jx - x;
                    let dy = (yi as f32) + jy - y;
                    let dz = (zi as f32) + jz - z;
                    let d = match self.cellular_distance_function {
                        CellularDistanceFunction::Euclidean
                        | CellularDistanceFunction::EuclideanSq => dx * dx + dy * dy + dz * dz,
                        CellularDistanceFunction::Manhattan => dx.abs() + dy.abs() + dz.abs(),
                        CellularDistanceFunction::Hybrid => {
                            (dx.abs() + dy.abs() + dz.abs()) + (dx * dx + dy * dy + dz * dz)
                        }
                    };
                    if d < dist0 {
                        dist1 = dist0;
                        dist0 = d;
                        closest_hash = h;
                    } else if d < dist1 {
                        dist1 = d;
                    }
                }
            }
        }

        self.finalize_cellular(dist0, dist1, closest_hash)
    }

    fn finalize_cellular(&self, mut d0: f32, mut d1: f32, closest_hash: i32) -> f32 {
        if self.cellular_distance_function == CellularDistanceFunction::Euclidean {
            d0 = d0.sqrt();
            d1 = d1.sqrt();
        }
        let raw = match self.cellular_return_type {
            CellularReturnType::CellValue => {
                let u = (closest_hash.wrapping_mul(closest_hash) as u32) >> 8;
                return ((u as f32) * (1.0 / 8_388_608.0) - 1.0).clamp(-1.0, 1.0);
            }
            CellularReturnType::Distance => d0,
            CellularReturnType::Distance2 => d1,
            CellularReturnType::Distance2Add => (d0 + d1) * 0.5,
            CellularReturnType::Distance2Sub => d1 - d0,
            CellularReturnType::Distance2Mul => d0 * d1 * 0.5,
            CellularReturnType::Distance2Div => {
                if d1 > 1e-6 {
                    d0 / d1
                } else {
                    0.0
                }
            }
        };
        (raw - 1.0).clamp(-1.0, 1.0)
    }
}

/// Texture generator producing normalized heightmaps, bump maps, and tangent-space normal maps
/// from a [`FastNoiseLite`] configuration.
///
/// Mirrors `NoiseTexture2D` (`modules/noise/noise_texture_2d.cpp`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct NoiseTextureGenerator {
    pub noise: FastNoiseLite,
    pub seamless: bool,
    pub seamless_torus_radius: f32,
    pub bump_strength: f32,
    pub invert: bool,
}

impl Default for NoiseTextureGenerator {
    fn default() -> Self {
        Self {
            noise: FastNoiseLite::default(),
            seamless: true,
            seamless_torus_radius: 2.0,
            bump_strength: 8.0,
            invert: false,
        }
    }
}

impl NoiseTextureGenerator {
    /// Generate a normalized `[0.0, 1.0]` height/bump map of `width x height`.
    #[must_use]
    pub fn generate_heightmap_f32(&self, width: usize, height: usize) -> Vec<f32> {
        let w = width.max(1);
        let h = height.max(1);
        let mut out = vec![0.0f32; w * h];
        let invert = self.invert;

        if self.seamless {
            // Precompute torus circle coordinates once (w + h trig calls vs w * h!).
            let r = sanitize_f32(self.seamless_torus_radius, 2.0).abs().max(0.1);
            let ox = sanitize_f32(self.noise.offset[0], 0.0);
            let oy = sanitize_f32(self.noise.offset[1], 0.0);
            let oz = sanitize_f32(self.noise.offset[2], 0.0);
            let octaves = match self.noise.fractal_type {
                FractalType::None => 1usize,
                _ => self.noise.fractal_octaves.clamp(1, 16) as usize,
            };
            let lac = sanitize_f32(self.noise.fractal_lacunarity, 2.0).max(0.1);
            let gain = sanitize_f32(self.noise.fractal_gain, 0.5).clamp(0.0, 2.0);
            let mut freqs = [0.0f32; 16];
            let mut amps = [0.0f32; 16];
            let mut seeds = [0i32; 16];
            let mut f_acc = 1.0f32;
            let mut a_acc = 1.0f32;
            let mut norm = 0.0f32;
            let mut s_acc = self.noise.seed;
            for o in 0..octaves {
                freqs[o] = f_acc;
                amps[o] = a_acc;
                seeds[o] = s_acc;
                norm += a_acc;
                f_acc *= lac;
                a_acc *= gain;
                s_acc = s_acc.wrapping_add(1);
            }
            let inv_norm = if norm > 1e-6 { 1.0 / norm } else { 0.0 };
            let ftype = self.noise.fractal_type;
            let pp_s = sanitize_f32(self.noise.fractal_ping_pong_strength, 2.0).max(0.1);

            let inv_w = TAU / (w as f32);
            let inv_h = TAU / (h as f32);
            let mut ux = Vec::with_capacity(w);
            let mut uy = Vec::with_capacity(w);
            for x in 0..w {
                let (su, cu) = (x as f32 * inv_w).sin_cos();
                ux.push(r * cu + ox);
                uy.push(r * su + oy);
            }

            let mut z_oct = [0.0f32; 16];
            let mut w_oct = [0.0f32; 16];
            for y in 0..h {
                let (sv, cv) = (y as f32 * inv_h).sin_cos();
                let z = r * cv + oz;
                let wv = r * sv;
                for o in 0..octaves {
                    z_oct[o] = z * freqs[o];
                    w_oct[o] = wv * freqs[o];
                }
                let row = &mut out[y * w..(y + 1) * w];
                match ftype {
                    FractalType::None | FractalType::Fbm => {
                        let chunks = w / 4;
                        for cx in 0..chunks {
                            let xb = cx * 4;
                            let xx = [ux[xb], ux[xb + 1], ux[xb + 2], ux[xb + 3]];
                            let yy = [uy[xb], uy[xb + 1], uy[xb + 2], uy[xb + 3]];
                            let mut sum = [0.0f32; 4];
                            for o in 0..octaves {
                                let fq = freqs[o];
                                let amp = amps[o];
                                let n4 = FastNoiseLite::simplex_4d_x4(
                                    seeds[o],
                                    [xx[0] * fq, xx[1] * fq, xx[2] * fq, xx[3] * fq],
                                    [yy[0] * fq, yy[1] * fq, yy[2] * fq, yy[3] * fq],
                                    z_oct[o],
                                    w_oct[o],
                                );
                                for lane in 0..4 {
                                    sum[lane] += n4[lane] * amp;
                                }
                            }
                            for lane in 0..4 {
                                let n = (sum[lane] * inv_norm).clamp(-1.0, 1.0);
                                let val = (n * 0.5 + 0.5).clamp(0.0, 1.0);
                                row[xb + lane] = if invert { 1.0 - val } else { val };
                            }
                        }
                        for x in (chunks * 4)..w {
                            let xx = ux[x];
                            let yy = uy[x];
                            let mut sum = 0.0f32;
                            for o in 0..octaves {
                                let fq = freqs[o];
                                sum += FastNoiseLite::simplex_4d(
                                    seeds[o],
                                    xx * fq,
                                    yy * fq,
                                    z_oct[o],
                                    w_oct[o],
                                ) * amps[o];
                            }
                            let n = (sum * inv_norm).clamp(-1.0, 1.0);
                            let val = (n * 0.5 + 0.5).clamp(0.0, 1.0);
                            row[x] = if invert { 1.0 - val } else { val };
                        }
                    }
                    FractalType::Ridged => {
                        let chunks = w / 4;
                        for cx in 0..chunks {
                            let xb = cx * 4;
                            let xx = [ux[xb], ux[xb + 1], ux[xb + 2], ux[xb + 3]];
                            let yy = [uy[xb], uy[xb + 1], uy[xb + 2], uy[xb + 3]];
                            let mut sum = [0.0f32; 4];
                            for o in 0..octaves {
                                let fq = freqs[o];
                                let amp = amps[o];
                                let n4 = FastNoiseLite::simplex_4d_x4(
                                    seeds[o],
                                    [xx[0] * fq, xx[1] * fq, xx[2] * fq, xx[3] * fq],
                                    [yy[0] * fq, yy[1] * fq, yy[2] * fq, yy[3] * fq],
                                    z_oct[o],
                                    w_oct[o],
                                );
                                for lane in 0..4 {
                                    sum[lane] += (1.0 - n4[lane].abs() * 2.0) * amp;
                                }
                            }
                            for lane in 0..4 {
                                let n = (sum[lane] * inv_norm).clamp(-1.0, 1.0);
                                let val = (n * 0.5 + 0.5).clamp(0.0, 1.0);
                                row[xb + lane] = if invert { 1.0 - val } else { val };
                            }
                        }
                        for x in (chunks * 4)..w {
                            let xx = ux[x];
                            let yy = uy[x];
                            let mut sum = 0.0f32;
                            for o in 0..octaves {
                                let fq = freqs[o];
                                let raw = FastNoiseLite::simplex_4d(
                                    seeds[o],
                                    xx * fq,
                                    yy * fq,
                                    z_oct[o],
                                    w_oct[o],
                                );
                                sum += (1.0 - raw.abs() * 2.0) * amps[o];
                            }
                            let n = (sum * inv_norm).clamp(-1.0, 1.0);
                            let val = (n * 0.5 + 0.5).clamp(0.0, 1.0);
                            row[x] = if invert { 1.0 - val } else { val };
                        }
                    }
                    FractalType::PingPong => {
                        let chunks = w / 4;
                        for cx in 0..chunks {
                            let xb = cx * 4;
                            let xx = [ux[xb], ux[xb + 1], ux[xb + 2], ux[xb + 3]];
                            let yy = [uy[xb], uy[xb + 1], uy[xb + 2], uy[xb + 3]];
                            let mut sum = [0.0f32; 4];
                            for o in 0..octaves {
                                let fq = freqs[o];
                                let amp = amps[o];
                                let n4 = FastNoiseLite::simplex_4d_x4(
                                    seeds[o],
                                    [xx[0] * fq, xx[1] * fq, xx[2] * fq, xx[3] * fq],
                                    [yy[0] * fq, yy[1] * fq, yy[2] * fq, yy[3] * fq],
                                    z_oct[o],
                                    w_oct[o],
                                );
                                for lane in 0..4 {
                                    let shaped = FastNoiseLite::ping_pong((n4[lane] + 1.0) * pp_s) * 2.0 - 1.0;
                                    sum[lane] += shaped * amp;
                                }
                            }
                            for lane in 0..4 {
                                let n = (sum[lane] * inv_norm).clamp(-1.0, 1.0);
                                let val = (n * 0.5 + 0.5).clamp(0.0, 1.0);
                                row[xb + lane] = if invert { 1.0 - val } else { val };
                            }
                        }
                        for x in (chunks * 4)..w {
                            let xx = ux[x];
                            let yy = uy[x];
                            let mut sum = 0.0f32;
                            for o in 0..octaves {
                                let fq = freqs[o];
                                let raw = FastNoiseLite::simplex_4d(
                                    seeds[o],
                                    xx * fq,
                                    yy * fq,
                                    z_oct[o],
                                    w_oct[o],
                                );
                                let shaped = FastNoiseLite::ping_pong((raw + 1.0) * pp_s) * 2.0 - 1.0;
                                sum += shaped * amps[o];
                            }
                            let n = (sum * inv_norm).clamp(-1.0, 1.0);
                            let val = (n * 0.5 + 0.5).clamp(0.0, 1.0);
                            row[x] = if invert { 1.0 - val } else { val };
                        }
                    }
                }
            }
            return out;
        }

        // Non-seamless fast path: hoist offset/freq/fractal tables outside loops.
        let ox = sanitize_f32(self.noise.offset[0], 0.0);
        let oy = sanitize_f32(self.noise.offset[1], 0.0);
        let freq = sanitize_f32(self.noise.frequency, 0.01).abs().max(1e-6);
        let warped = self.noise.domain_warp_enabled;
        if !warped && self.noise.fractal_weighted_strength == 0.0 {
            let octaves = match self.noise.fractal_type {
                FractalType::None => 1usize,
                _ => self.noise.fractal_octaves.clamp(1, 16) as usize,
            };
            let lac = sanitize_f32(self.noise.fractal_lacunarity, 2.0).max(0.1);
            let gain = sanitize_f32(self.noise.fractal_gain, 0.5).clamp(0.0, 2.0);
            let mut freqs = [0.0f32; 16];
            let mut amps = [0.0f32; 16];
            let mut seeds = [0i32; 16];
            let mut f_acc = 1.0f32;
            let mut a_acc = 1.0f32;
            let mut norm = 0.0f32;
            let mut s_acc = self.noise.seed;
            for o in 0..octaves {
                freqs[o] = f_acc;
                amps[o] = a_acc;
                seeds[o] = s_acc;
                norm += a_acc;
                f_acc *= lac;
                a_acc *= gain;
                s_acc = s_acc.wrapping_add(1);
            }
            let inv_norm = if norm > 1e-6 { 1.0 / norm } else { 0.0 };
            if matches!(self.noise.fractal_type, FractalType::None | FractalType::Fbm) {
                match self.noise.noise_type {
                    NoiseType::Perlin => {
                        for y in 0..h {
                            let sy = (y as f32 + oy) * freq;
                            let row = &mut out[y * w..(y + 1) * w];
                            for (x, slot) in row.iter_mut().enumerate() {
                                let sx = (x as f32 + ox) * freq;
                                let mut sum = 0.0f32;
                                for o in 0..octaves {
                                    let fq = freqs[o];
                                    sum += FastNoiseLite::perlin_2d(seeds[o], sx * fq, sy * fq, None)
                                        * amps[o];
                                }
                                let n = (sum * inv_norm).clamp(-1.0, 1.0);
                                let val = (n * 0.5 + 0.5).clamp(0.0, 1.0);
                                *slot = if invert { 1.0 - val } else { val };
                            }
                        }
                        return out;
                    }
                    NoiseType::Cellular => {
                        for y in 0..h {
                            let sy = (y as f32 + oy) * freq;
                            let row = &mut out[y * w..(y + 1) * w];
                            for (x, slot) in row.iter_mut().enumerate() {
                                let sx = (x as f32 + ox) * freq;
                                let mut sum = 0.0f32;
                                for o in 0..octaves {
                                    let fq = freqs[o];
                                    sum += self.noise.cellular_2d(seeds[o], sx * fq, sy * fq, None)
                                        * amps[o];
                                }
                                let n = (sum * inv_norm).clamp(-1.0, 1.0);
                                let val = (n * 0.5 + 0.5).clamp(0.0, 1.0);
                                *slot = if invert { 1.0 - val } else { val };
                            }
                        }
                        return out;
                    }
                    _ => {}
                }
            }
        }

        for y in 0..h {
            let row = &mut out[y * w..(y + 1) * w];
            for (x, slot) in row.iter_mut().enumerate() {
                let n = self.noise.get_noise_2d(x as f32, y as f32);
                let norm = (n * 0.5 + 0.5).clamp(0.0, 1.0);
                *slot = if invert { 1.0 - norm } else { norm };
            }
        }
        out
    }

    /// Generate an RGBA8 grayscale height/bump texture (`width * height * 4` bytes).
    #[must_use]
    pub fn generate_bump_rgba8(&self, width: usize, height: usize) -> Vec<u8> {
        let hmap = self.generate_heightmap_f32(width, height);
        let mut rgba = Vec::with_capacity(hmap.len() * 4);
        for v in hmap {
            let byte = (v * 255.0).round().clamp(0.0, 255.0) as u8;
            rgba.extend_from_slice(&[byte, byte, byte, 255]);
        }
        rgba
    }

    /// Generate a tangent-space RGBA8 normal map from central finite differences on the heightfield.
    #[must_use]
    pub fn generate_normal_map_rgba8(&self, width: usize, height: usize) -> Vec<u8> {
        let w = width.max(1);
        let h = height.max(1);
        let hmap = self.generate_heightmap_f32(w, h);
        let half_strength = sanitize_f32(self.bump_strength, 8.0).max(0.0) * 0.5;
        let seamless = self.seamless;
        let mut rgba = Vec::with_capacity(w * h * 4);

        for y in 0..h {
            let y_prev = if y == 0 {
                if seamless { h - 1 } else { 0 }
            } else {
                y - 1
            };
            let y_next = if y + 1 == h {
                if seamless { 0 } else { h - 1 }
            } else {
                y + 1
            };
            let row_curr = &hmap[y * w..(y + 1) * w];
            let row_prev = &hmap[y_prev * w..(y_prev + 1) * w];
            let row_next = &hmap[y_next * w..(y_next + 1) * w];
            for x in 0..w {
                let x_prev = if x == 0 {
                    if seamless { w - 1 } else { 0 }
                } else {
                    x - 1
                };
                let x_next = if x + 1 == w {
                    if seamless { 0 } else { w - 1 }
                } else {
                    x + 1
                };
                let dx = (row_curr[x_next] - row_curr[x_prev]) * half_strength;
                let dy = (row_next[x] - row_prev[x]) * half_strength;
                let inv_len = 1.0 / (dx * dx + dy * dy + 1.0).sqrt();
                let rx = ((-dx * inv_len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                let ry = ((-dy * inv_len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                let rz = ((inv_len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                rgba.extend_from_slice(&[rx, ry, rz, 255]);
            }
        }
        rgba
    }
}

// ---------------------------------------------------------------------------
// 2. 1D Curve, 2D/3D Bezier Curves & PathFollow2D / PathFollow3D
// ---------------------------------------------------------------------------

/// Tangent interpolation mode on a 1D [`Curve`] control point.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum TangentMode {
    #[default]
    Free,
    Linear,
}

/// Control point inside a 1D [`Curve`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CurvePoint {
    pub position: [f32; 2],
    pub left_tangent: f32,
    pub right_tangent: f32,
    pub left_mode: TangentMode,
    pub right_mode: TangentMode,
}

impl CurvePoint {
    /// Create a smooth control point at `(offset, value)`.
    #[must_use]
    pub const fn new(offset: f32, value: f32) -> Self {
        Self {
            position: [offset, value],
            left_tangent: 0.0,
            right_tangent: 0.0,
            left_mode: TangentMode::Free,
            right_mode: TangentMode::Free,
        }
    }
}

/// 1D piecewise-cubic Hermite curve with precomputed LUT baking (`Curve`).
///
/// Mirrors `Curve` (`scene/resources/curve.cpp`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct Curve {
    pub min_value: f32,
    pub max_value: f32,
    pub min_domain: f32,
    pub max_domain: f32,
    pub bake_resolution: usize,
    points: Vec<CurvePoint>,
    baked_cache: Vec<f32>,
    dirty: bool,
}

impl Default for Curve {
    fn default() -> Self {
        Self::new()
    }
}

impl Curve {
    /// Create an empty 1D curve with `[0.0, 1.0]` domain and value range.
    #[must_use]
    pub fn new() -> Self {
        Self {
            min_value: 0.0,
            max_value: 1.0,
            min_domain: 0.0,
            max_domain: 1.0,
            bake_resolution: 100,
            points: Vec::new(),
            baked_cache: Vec::new(),
            dirty: true,
        }
    }

    /// Add a point sorted by X domain coordinate and return its index.
    pub fn add_point(&mut self, point: CurvePoint) -> usize {
        let x = sanitize_f32(point.position[0], 0.0);
        let y = sanitize_f32(point.position[1], 0.0);
        let mut p = point;
        p.position = [x, y];
        let idx = self
            .points
            .partition_point(|existing| existing.position[0] < x);
        self.points.insert(idx, p);
        self.dirty = true;
        idx
    }

    /// Remove point at `index`.
    pub fn remove_point(&mut self, index: usize) -> Option<CurvePoint> {
        if index < self.points.len() {
            self.dirty = true;
            Some(self.points.remove(index))
        } else {
            None
        }
    }

    /// Number of control points.
    #[must_use]
    pub fn point_count(&self) -> usize {
        self.points.len()
    }

    /// Immutable slice of sorted points.
    #[must_use]
    pub fn points(&self) -> &[CurvePoint] {
        &self.points
    }

    /// Exact Hermite evaluation at `offset`.
    #[must_use]
    pub fn sample(&self, offset: f32) -> f32 {
        if self.points.is_empty() {
            return self.min_value;
        }
        let x = sanitize_f32(offset, self.min_domain);
        if x <= self.points[0].position[0] {
            return self.points[0].position[1];
        }
        let last = self.points.len() - 1;
        if x >= self.points[last].position[0] {
            return self.points[last].position[1];
        }

        let right_idx = self
            .points
            .partition_point(|p| p.position[0] <= x)
            .clamp(1, last);
        let p0 = &self.points[right_idx - 1];
        let p1 = &self.points[right_idx];

        let dx = p1.position[0] - p0.position[0];
        if dx <= 1e-6 {
            return p1.position[1];
        }

        let t = ((x - p0.position[0]) / dx).clamp(0.0, 1.0);
        let m0 = match p0.right_mode {
            TangentMode::Linear => (p1.position[1] - p0.position[1]) / dx,
            TangentMode::Free => p0.right_tangent,
        };
        let m1 = match p1.left_mode {
            TangentMode::Linear => (p1.position[1] - p0.position[1]) / dx,
            TangentMode::Free => p1.left_tangent,
        };

        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;

        let val = h00 * p0.position[1] + h10 * dx * m0 + h01 * p1.position[1] + h11 * dx * m1;
        val.clamp(self.min_value, self.max_value.max(self.min_value))
    }

    /// Populate the baked LUT cache (`bake`).
    pub fn bake(&mut self) {
        let res = self.bake_resolution.max(2);
        self.baked_cache.clear();
        self.baked_cache.reserve(res);
        let dom_span = (self.max_domain - self.min_domain).max(1e-6);
        for i in 0..res {
            let t = (i as f32) / ((res - 1) as f32);
            let x = self.min_domain + t * dom_span;
            self.baked_cache.push(self.sample(x));
        }
        self.dirty = false;
    }

    /// Fast linearly interpolated lookup from the baked LUT (`sample_baked`).
    pub fn sample_baked(&mut self, offset: f32) -> f32 {
        if self.dirty || self.baked_cache.is_empty() {
            self.bake();
        }
        let dom_span = (self.max_domain - self.min_domain).max(1e-6);
        let t =
            ((sanitize_f32(offset, self.min_domain) - self.min_domain) / dom_span).clamp(0.0, 1.0);
        let max_i = self.baked_cache.len() - 1;
        let f_idx = t * (max_i as f32);
        let i0 = (f_idx.floor() as usize).min(max_i);
        let i1 = (i0 + 1).min(max_i);
        let frac = f_idx - (i0 as f32);
        lerp_f32(self.baked_cache[i0], self.baked_cache[i1], frac)
    }
}

// ---------------------------------------------------------------------------
// Curve2D & PathFollow2D
// ---------------------------------------------------------------------------

/// Cubic Bezier control point in 2D space.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CurvePoint2D {
    pub position: [f32; 2],
    /// Relative incoming control handle.
    pub in_ctrl: [f32; 2],
    /// Relative outgoing control handle.
    pub out_ctrl: [f32; 2],
}

impl CurvePoint2D {
    /// Construct a 2D curve point with explicit handles.
    #[must_use]
    pub const fn new(position: [f32; 2], in_ctrl: [f32; 2], out_ctrl: [f32; 2]) -> Self {
        Self {
            position,
            in_ctrl,
            out_ctrl,
        }
    }
}

/// Evaluated 2D spline sample containing position, unit tangent, and orientation angle.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct Curve2DSample {
    pub position: [f32; 2],
    pub tangent: [f32; 2],
    pub rotation_rad: f32,
}

#[inline]
fn eval_cubic_bezier<const N: usize>(
    p0: [f32; N],
    c0: [f32; N],
    c1: [f32; N],
    p1: [f32; N],
    t: f32,
) -> [f32; N] {
    let u = 1.0 - t;
    let u2 = u * u;
    let t2 = t * t;
    let (w0, w1, w2, w3) = (u2 * u, 3.0 * u2 * t, 3.0 * u * t2, t2 * t);
    std::array::from_fn(|i| p0[i] * w0 + c0[i] * w1 + c1[i] * w2 + p1[i] * w3)
}

#[inline]
fn eval_catmull_rom<const N: usize>(
    pm1: [f32; N],
    p0: [f32; N],
    p1: [f32; N],
    p2: [f32; N],
    t: f32,
) -> [f32; N] {
    let t2 = t * t;
    let t3 = t2 * t;
    std::array::from_fn(|a| {
        0.5 * ((2.0 * p0[a])
            + (-pm1[a] + p1[a]) * t
            + (2.0 * pm1[a] - 5.0 * p0[a] + 4.0 * p1[a] - p2[a]) * t2
            + (-pm1[a] + 3.0 * p0[a] - 3.0 * p1[a] + p2[a]) * t3)
    })
}

#[allow(clippy::too_many_arguments)]
fn subdivide_bezier<const N: usize>(
    p0: [f32; N],
    c0: [f32; N],
    c1: [f32; N],
    p1: [f32; N],
    t0: f32,
    t1: f32,
    stages_left: u32,
    tol_rad: f32,
    fallback_dir: [f32; N],
    out: &mut Vec<[f32; N]>,
) {
    let mid_t = 0.5 * (t0 + t1);
    let a = eval_cubic_bezier(p0, c0, c1, p1, t0);
    let m = eval_cubic_bezier(p0, c0, c1, p1, mid_t);
    let b = eval_cubic_bezier(p0, c0, c1, p1, t1);

    let d0 = v_sub(m, a);
    let d1 = v_sub(b, m);
    let angle = if v_len_sq(d0) > 1e-10 && v_len_sq(d1) > 1e-10 {
        let n0 = v_norm_or(d0, fallback_dir);
        let n1 = v_norm_or(d1, fallback_dir);
        v_dot(n0, n1).clamp(-1.0, 1.0).acos()
    } else {
        0.0
    };

    if stages_left == 0 || angle <= tol_rad {
        out.push(b);
    } else {
        subdivide_bezier(
            p0,
            c0,
            c1,
            p1,
            t0,
            mid_t,
            stages_left - 1,
            tol_rad,
            fallback_dir,
            out,
        );
        subdivide_bezier(
            p0,
            c0,
            c1,
            p1,
            mid_t,
            t1,
            stages_left - 1,
            tol_rad,
            fallback_dir,
            out,
        );
    }
}

fn closest_offset_polyline<const N: usize>(
    baked_points: &[[f32; N]],
    baked_lengths: &[f32],
    point: [f32; N],
) -> f32 {
    if baked_points.len() < 2 {
        return 0.0;
    }
    let mut best_dist_sq = f32::MAX;
    let mut best_offset = 0.0_f32;
    for i in 0..(baked_points.len() - 1) {
        let a = baked_points[i];
        let b = baked_points[i + 1];
        let ab = v_sub(b, a);
        let ab_l2 = v_len_sq(ab);
        let t = if ab_l2 > 1e-12 {
            (v_dot(v_sub(point, a), ab) / ab_l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let proj = v_add(a, v_scale(ab, t));
        let d2 = v_len_sq(v_sub(point, proj));
        if d2 < best_dist_sq {
            best_dist_sq = d2;
            best_offset = lerp_f32(baked_lengths[i], baked_lengths[i + 1], t);
        }
    }
    best_offset
}

fn locate_baked_segment(baked_lengths: &[f32], offset: f32) -> (usize, usize, f32) {
    let total = baked_lengths.last().copied().unwrap_or(0.0);
    let d = sanitize_f32(offset, 0.0).clamp(0.0, total);
    let last = baked_lengths.len() - 1;
    let idx = baked_lengths.partition_point(|&l| l < d).clamp(1, last);
    let i0 = idx - 1;
    let i1 = idx;
    let seg_len = (baked_lengths[i1] - baked_lengths[i0]).max(1e-6);
    let t = ((d - baked_lengths[i0]) / seg_len).clamp(0.0, 1.0);
    (i0, i1, t)
}

fn sample_baked_pos<const N: usize>(
    baked_points: &[[f32; N]],
    i0: usize,
    i1: usize,
    t: f32,
    cubic: bool,
) -> [f32; N] {
    if cubic {
        let last = baked_points.len() - 1;
        eval_catmull_rom(
            baked_points[i0.saturating_sub(1)],
            baked_points[i0],
            baked_points[i1],
            baked_points[(i1 + 1).min(last)],
            t,
        )
    } else {
        v_lerp(baked_points[i0], baked_points[i1], t)
    }
}

/// 2D cubic Bezier spline with adaptive tessellation and arc-length LUT baking (`Curve2D`).
///
/// Mirrors `Curve2D` (`scene/resources/curve.cpp`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct Curve2D {
    pub bake_interval: f32,
    points: Vec<CurvePoint2D>,
    baked_points: Vec<[f32; 2]>,
    baked_lengths: Vec<f32>,
    dirty: bool,
}

impl Default for Curve2D {
    fn default() -> Self {
        Self::new()
    }
}

impl Curve2D {
    /// Construct an empty `Curve2D` (`bake_interval = 5.0`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            bake_interval: 5.0,
            points: Vec::new(),
            baked_points: Vec::new(),
            baked_lengths: Vec::new(),
            dirty: true,
        }
    }

    /// Append a 2D Bezier control point.
    pub fn add_point(&mut self, position: [f32; 2], in_ctrl: [f32; 2], out_ctrl: [f32; 2]) {
        self.points
            .push(CurvePoint2D::new(position, in_ctrl, out_ctrl));
        self.dirty = true;
    }

    /// Remove point at `index`.
    pub fn remove_point(&mut self, index: usize) -> Option<CurvePoint2D> {
        if index < self.points.len() {
            self.dirty = true;
            Some(self.points.remove(index))
        } else {
            None
        }
    }

    /// Clear all control points.
    pub fn clear_points(&mut self) {
        self.points.clear();
        self.baked_points.clear();
        self.baked_lengths.clear();
        self.dirty = true;
    }

    /// Number of control points.
    #[must_use]
    pub fn point_count(&self) -> usize {
        self.points.len()
    }

    /// Immutable slice of control points.
    #[must_use]
    pub fn points(&self) -> &[CurvePoint2D] {
        &self.points
    }

    /// Evaluate exact point on Bezier segment `index` at `t` in `[0.0, 1.0]`.
    #[must_use]
    pub fn sample(&self, index: usize, t: f32) -> [f32; 2] {
        if self.points.is_empty() {
            return [0.0, 0.0];
        }
        if index + 1 >= self.points.len() {
            return self.points[self.points.len() - 1].position;
        }
        let a = &self.points[index];
        let b = &self.points[index + 1];
        eval_cubic_bezier(
            a.position,
            v_add(a.position, a.out_ctrl),
            v_add(b.position, b.in_ctrl),
            b.position,
            t.clamp(0.0, 1.0),
        )
    }

    /// Adaptive recursive subdivision tessellating the spline into polyline vertices (`tessellate`).
    #[must_use]
    pub fn tessellate(&self, max_stages: u32, tolerance_degrees: f32) -> Vec<[f32; 2]> {
        if self.points.is_empty() {
            return Vec::new();
        }
        if self.points.len() == 1 {
            return vec![self.points[0].position];
        }
        let stages = max_stages.clamp(1, 10);
        let tol_rad = sanitize_f32(tolerance_degrees, 4.0)
            .clamp(0.05, 90.0)
            .to_radians();
        let mut out = vec![self.points[0].position];

        for i in 0..(self.points.len() - 1) {
            let p0 = self.points[i].position;
            let c0 = v_add(p0, self.points[i].out_ctrl);
            let p1 = self.points[i + 1].position;
            let c1 = v_add(p1, self.points[i + 1].in_ctrl);
            subdivide_bezier(
                p0,
                c0,
                c1,
                p1,
                0.0,
                1.0,
                stages,
                tol_rad,
                [1.0, 0.0],
                &mut out,
            );
        }
        out
    }

    fn ensure_baked(&mut self) {
        if !self.dirty && !self.baked_points.is_empty() {
            return;
        }
        self.baked_points.clear();
        self.baked_lengths.clear();
        if self.points.is_empty() {
            self.dirty = false;
            return;
        }
        if self.points.len() == 1 {
            self.baked_points.push(self.points[0].position);
            self.baked_lengths.push(0.0);
            self.dirty = false;
            return;
        }

        let poly = self.tessellate(6, 2.0);
        let interval = sanitize_f32(self.bake_interval, 5.0).max(0.05);
        let mut dense = Vec::new();
        dense.push(poly[0]);

        for seg in poly.windows(2) {
            let d = v_len_sq(v_sub(seg[1], seg[0])).sqrt();
            let steps = ((d / interval).ceil() as usize).max(1);
            for s in 1..=steps {
                let t = (s as f32) / (steps as f32);
                dense.push(v_lerp(seg[0], seg[1], t));
            }
        }

        let mut acc = 0.0_f32;
        self.baked_lengths.push(0.0);
        for seg in dense.windows(2) {
            acc += v_len_sq(v_sub(seg[1], seg[0])).sqrt();
            self.baked_lengths.push(acc);
        }
        self.baked_points = dense;
        self.dirty = false;
    }

    /// Total arc length of the baked spline (`get_baked_length`).
    pub fn get_baked_length(&mut self) -> f32 {
        self.ensure_baked();
        self.baked_lengths.last().copied().unwrap_or(0.0)
    }

    /// Sample position at arc-length `offset` (`sample_baked`).
    pub fn sample_baked(&mut self, offset: f32, cubic: bool) -> [f32; 2] {
        self.sample_baked_with_rotation(offset, cubic).position
    }

    /// Sample position, unit tangent, and 2D heading angle at arc-length `offset`.
    pub fn sample_baked_with_rotation(&mut self, offset: f32, cubic: bool) -> Curve2DSample {
        self.ensure_baked();
        if self.baked_points.is_empty() {
            return Curve2DSample {
                position: [0.0, 0.0],
                tangent: [1.0, 0.0],
                rotation_rad: 0.0,
            };
        }
        if self.baked_points.len() == 1 {
            return Curve2DSample {
                position: self.baked_points[0],
                tangent: [1.0, 0.0],
                rotation_rad: 0.0,
            };
        }

        let (i0, i1, t) = locate_baked_segment(&self.baked_lengths, offset);
        let pos = sample_baked_pos(&self.baked_points, i0, i1, t, cubic);
        let tangent = v_norm_or(
            v_sub(self.baked_points[i1], self.baked_points[i0]),
            [1.0, 0.0],
        );
        Curve2DSample {
            position: pos,
            tangent,
            rotation_rad: tangent[1].atan2(tangent[0]),
        }
    }

    /// Find closest arc-length offset along the curve to `point` (`get_closest_offset`).
    pub fn get_closest_offset(&mut self, point: [f32; 2]) -> f32 {
        self.ensure_baked();
        closest_offset_polyline(&self.baked_points, &self.baked_lengths, point)
    }
}

/// Deterministic 2D path traversal state (`PathFollow2D`).
///
/// Mirrors `PathFollow2D` (`scene/2d/path_2d.cpp`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PathFollow2D {
    pub progress: f32,
    pub rotates: bool,
    pub cubic_interp: bool,
    pub loop_enabled: bool,
    pub h_offset: f32,
    pub v_offset: f32,
}

impl Default for PathFollow2D {
    fn default() -> Self {
        Self {
            progress: 0.0,
            rotates: true,
            cubic_interp: true,
            loop_enabled: true,
            h_offset: 0.0,
            v_offset: 0.0,
        }
    }
}

impl PathFollow2D {
    /// Set progress using normalized `0.0..=1.0` ratio along `curve`.
    pub fn set_progress_ratio(&mut self, ratio: f32, curve: &mut Curve2D) {
        let len = curve.get_baked_length();
        self.progress = wrap_or_clamp(ratio, 1.0, self.loop_enabled) * len;
    }

    /// Read normalized `0.0..=1.0` progress ratio along `curve`.
    #[must_use]
    pub fn progress_ratio(&mut self, curve: &mut Curve2D) -> f32 {
        let len = curve.get_baked_length();
        if len > 1e-6 {
            (self.progress / len).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Advance along `curve` by `delta_distance` and return the evaluated [`Curve2DSample`].
    pub fn advance(&mut self, delta_distance: f32, curve: &mut Curve2D) -> Curve2DSample {
        let len = curve.get_baked_length();
        let raw = self.progress + sanitize_f32(delta_distance, 0.0);
        self.progress = wrap_or_clamp(raw, len, self.loop_enabled);
        self.evaluate(curve)
    }

    /// Evaluate current position and rotation along `curve`.
    pub fn evaluate(&mut self, curve: &mut Curve2D) -> Curve2DSample {
        let mut s = curve.sample_baked_with_rotation(self.progress, self.cubic_interp);
        let normal = [-s.tangent[1], s.tangent[0]];
        s.position = v_add(
            s.position,
            v_add(
                v_scale(s.tangent, self.h_offset),
                v_scale(normal, self.v_offset),
            ),
        );
        if !self.rotates {
            s.rotation_rad = 0.0;
        }
        s
    }
}

// ---------------------------------------------------------------------------
// Curve3D & PathFollow3D (Bishop Parallel-Transport Frames + Tilt)
// ---------------------------------------------------------------------------

/// Cubic Bezier control point in 3D space with roll tilt angle in radians.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CurvePoint3D {
    pub position: [f32; 3],
    pub in_ctrl: [f32; 3],
    pub out_ctrl: [f32; 3],
    pub tilt: f32,
}

impl CurvePoint3D {
    /// Construct a 3D Bezier control point.
    #[must_use]
    pub const fn new(position: [f32; 3], in_ctrl: [f32; 3], out_ctrl: [f32; 3], tilt: f32) -> Self {
        Self {
            position,
            in_ctrl,
            out_ctrl,
            tilt,
        }
    }
}

/// Evaluated 3D spline frame with orthonormal basis and quaternion orientation.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct Curve3DSample {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
    pub rotation_quat: [f32; 4],
    pub tilt: f32,
}

/// 3D cubic Bezier spline with adaptive tessellation, arc-length LUT baking, and
/// twist-free Bishop parallel-transport up-vector framing (`Curve3D`).
///
/// Mirrors `Curve3D` (`scene/resources/curve.cpp`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct Curve3D {
    pub bake_interval: f32,
    pub up_vector_enabled: bool,
    pub default_up: [f32; 3],
    pub closed: bool,
    points: Vec<CurvePoint3D>,
    baked_points: Vec<[f32; 3]>,
    baked_lengths: Vec<f32>,
    baked_tilts: Vec<f32>,
    baked_up_vectors: Vec<[f32; 3]>,
    dirty: bool,
}

impl Default for Curve3D {
    fn default() -> Self {
        Self::new()
    }
}

impl Curve3D {
    /// Construct an empty `Curve3D` (`bake_interval = 0.2`, `up_vector_enabled = true`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            bake_interval: 0.2,
            up_vector_enabled: true,
            default_up: [0.0, 1.0, 0.0],
            closed: false,
            points: Vec::new(),
            baked_points: Vec::new(),
            baked_lengths: Vec::new(),
            baked_tilts: Vec::new(),
            baked_up_vectors: Vec::new(),
            dirty: true,
        }
    }

    /// Append a 3D Bezier control point with optional tilt in radians.
    pub fn add_point(
        &mut self,
        position: [f32; 3],
        in_ctrl: [f32; 3],
        out_ctrl: [f32; 3],
        tilt: f32,
    ) {
        self.points
            .push(CurvePoint3D::new(position, in_ctrl, out_ctrl, tilt));
        self.dirty = true;
    }

    /// Insert a 3D Bezier control point at `index` (clamped to `point_count()`).
    pub fn insert_point(
        &mut self,
        index: usize,
        position: [f32; 3],
        in_ctrl: [f32; 3],
        out_ctrl: [f32; 3],
        tilt: f32,
    ) {
        let clamped = index.min(self.points.len());
        self.points.insert(
            clamped,
            CurvePoint3D::new(position, in_ctrl, out_ctrl, tilt),
        );
        self.dirty = true;
    }

    /// Update control point position at `index`, returning `true` if `index` was valid.
    pub fn set_point_position(&mut self, index: usize, position: [f32; 3]) -> bool {
        if let Some(pt) = self.points.get_mut(index) {
            pt.position = position;
            self.dirty = true;
            true
        } else {
            false
        }
    }

    /// Remove point at `index`.
    pub fn remove_point(&mut self, index: usize) -> Option<CurvePoint3D> {
        if index < self.points.len() {
            self.dirty = true;
            Some(self.points.remove(index))
        } else {
            None
        }
    }

    /// Clear all control points and cached baked buffers.
    pub fn clear_points(&mut self) {
        self.points.clear();
        self.baked_points.clear();
        self.baked_lengths.clear();
        self.baked_tilts.clear();
        self.baked_up_vectors.clear();
        self.dirty = true;
    }

    /// Update `bake_interval` (clamped to `>= 0.01`) and invalidate baked cache.
    pub fn set_bake_interval(&mut self, interval: f32) {
        self.bake_interval = sanitize_f32(interval, 0.2).max(0.01);
        self.dirty = true;
    }

    /// Number of control points.
    #[must_use]
    pub fn point_count(&self) -> usize {
        self.points.len()
    }

    /// Immutable slice of control points.
    #[must_use]
    pub fn points(&self) -> &[CurvePoint3D] {
        &self.points
    }

    /// Exact Bezier segment position at `index`, `t` in `[0.0, 1.0]`.
    #[must_use]
    pub fn sample(&self, index: usize, t: f32) -> [f32; 3] {
        if self.points.is_empty() {
            return [0.0, 0.0, 0.0];
        }
        let n = self.points.len();
        if index >= n - 1 && !self.closed {
            return self.points[n - 1].position;
        }
        let a = &self.points[index % n];
        let b = &self.points[(index + 1) % n];
        eval_cubic_bezier(
            a.position,
            v_add(a.position, a.out_ctrl),
            v_add(b.position, b.in_ctrl),
            b.position,
            t.clamp(0.0, 1.0),
        )
    }

    /// Adaptive curvature-driven spline tessellation (`tessellate`).
    #[must_use]
    pub fn tessellate(&self, max_stages: u32, tolerance_degrees: f32) -> Vec<[f32; 3]> {
        if self.points.is_empty() {
            return Vec::new();
        }
        if self.points.len() == 1 {
            return vec![self.points[0].position];
        }
        let stages = max_stages.clamp(1, 10);
        let tol_rad = sanitize_f32(tolerance_degrees, 4.0)
            .clamp(0.05, 90.0)
            .to_radians();
        let n = self.points.len();
        let seg_count = if self.closed { n } else { n - 1 };
        let mut out = vec![self.points[0].position];

        for i in 0..seg_count {
            let p0 = self.points[i].position;
            let c0 = v_add(p0, self.points[i].out_ctrl);
            let p1 = self.points[(i + 1) % n].position;
            let c1 = v_add(p1, self.points[(i + 1) % n].in_ctrl);
            subdivide_bezier(
                p0,
                c0,
                c1,
                p1,
                0.0,
                1.0,
                stages,
                tol_rad,
                [0.0, 0.0, -1.0],
                &mut out,
            );
        }
        out
    }

    fn ensure_baked(&mut self) {
        if !self.dirty && !self.baked_points.is_empty() {
            return;
        }
        self.baked_points.clear();
        self.baked_lengths.clear();
        self.baked_tilts.clear();
        self.baked_up_vectors.clear();

        if self.points.is_empty() {
            self.dirty = false;
            return;
        }
        if self.points.len() == 1 {
            self.baked_points.push(self.points[0].position);
            self.baked_lengths.push(0.0);
            self.baked_tilts.push(self.points[0].tilt);
            self.baked_up_vectors
                .push(v_norm_or(self.default_up, [0.0, 1.0, 0.0]));
            self.dirty = false;
            return;
        }

        let n = self.points.len();
        let seg_count = if self.closed { n } else { n - 1 };
        let interval = sanitize_f32(self.bake_interval, 0.2).max(0.02);

        let mut dense_pts = Vec::new();
        let mut dense_tilts = Vec::new();

        for seg_idx in 0..seg_count {
            let p0 = &self.points[seg_idx];
            let p1 = &self.points[(seg_idx + 1) % n];
            let c0 = v_add(p0.position, p0.out_ctrl);
            let c1 = v_add(p1.position, p1.in_ctrl);
            let poly_len = v_len_sq(v_sub(c0, p0.position)).sqrt()
                + v_len_sq(v_sub(c1, c0)).sqrt()
                + v_len_sq(v_sub(p1.position, c1)).sqrt();
            let steps = ((poly_len / interval).ceil() as usize).clamp(4, 256);

            let start_s = usize::from(seg_idx > 0);
            for s in start_s..=steps {
                let t = (s as f32) / (steps as f32);
                dense_pts.push(eval_cubic_bezier(p0.position, c0, c1, p1.position, t));
                dense_tilts.push(lerp_f32(p0.tilt, p1.tilt, t));
            }
        }

        // Compute arc lengths and Bishop parallel-transport up frames
        let count = dense_pts.len();
        self.baked_lengths.push(0.0);
        for seg in dense_pts.windows(2) {
            let prev = self.baked_lengths.last().copied().unwrap_or(0.0);
            self.baked_lengths
                .push(prev + v_len_sq(v_sub(seg[1], seg[0])).sqrt());
        }

        let init_fwd = v_norm_or(v_sub(dense_pts[1], dense_pts[0]), [0.0, 0.0, -1.0]);
        let def_up = v_norm_or(self.default_up, [0.0, 1.0, 0.0]);
        let init_up_raw = v_sub(def_up, v_scale(init_fwd, v_dot(def_up, init_fwd)));
        let mut prev_up = if v_len_sq(init_up_raw) > 1e-6 {
            v_norm_or(init_up_raw, [0.0, 1.0, 0.0])
        } else {
            let alt = if init_fwd[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 0.0, 1.0]
            };
            v_norm_or(v3_cross(init_fwd, alt), [0.0, 1.0, 0.0])
        };
        let mut prev_fwd = init_fwd;
        self.baked_up_vectors.push(prev_up);

        for i in 1..count {
            let cur_fwd = if i + 1 < count {
                v_norm_or(v_sub(dense_pts[i + 1], dense_pts[i - 1]), prev_fwd)
            } else {
                v_norm_or(v_sub(dense_pts[i], dense_pts[i - 1]), prev_fwd)
            };
            let axis = v3_cross(prev_fwd, cur_fwd);
            let axis_len = v_len_sq(axis).sqrt();
            let mut next_up = if axis_len > 1e-5 {
                let unit_axis = v_scale(axis, 1.0 / axis_len);
                let angle = v_dot(prev_fwd, cur_fwd).clamp(-1.0, 1.0).acos();
                rotate_around_axis(prev_up, unit_axis, angle)
            } else {
                prev_up
            };
            next_up = v_norm_or(
                v_sub(next_up, v_scale(cur_fwd, v_dot(next_up, cur_fwd))),
                prev_up,
            );
            self.baked_up_vectors.push(next_up);
            prev_fwd = cur_fwd;
            prev_up = next_up;
        }

        self.baked_points = dense_pts;
        self.baked_tilts = dense_tilts;
        self.dirty = false;
    }

    /// Total arc length of the baked 3D spline (`get_baked_length`).
    pub fn get_baked_length(&mut self) -> f32 {
        self.ensure_baked();
        self.baked_lengths.last().copied().unwrap_or(0.0)
    }

    /// Immutable slice of baked polyline vertices (`get_baked_points`).
    pub fn get_baked_points(&mut self) -> &[[f32; 3]] {
        self.ensure_baked();
        &self.baked_points
    }

    /// Sample 3D position at arc-length `offset` (`sample_baked`).
    pub fn sample_baked(&mut self, offset: f32, cubic: bool) -> [f32; 3] {
        self.sample_baked_with_rotation(offset, cubic, true)
            .position
    }

    /// Sample tilted or untitled Bishop up vector at arc-length `offset` (`sample_baked_up_vector`).
    pub fn sample_baked_up_vector(&mut self, offset: f32, apply_tilt: bool) -> [f32; 3] {
        self.sample_baked_with_rotation(offset, false, apply_tilt)
            .up
    }

    /// Sample full 3D position, forward tangent, Bishop up/right basis, tilt, and unit quaternion.
    pub fn sample_baked_with_rotation(
        &mut self,
        offset: f32,
        cubic: bool,
        apply_tilt: bool,
    ) -> Curve3DSample {
        self.ensure_baked();
        let def_up = v_norm_or(self.default_up, [0.0, 1.0, 0.0]);
        if self.baked_points.is_empty() {
            return Curve3DSample {
                position: [0.0, 0.0, 0.0],
                forward: [0.0, 0.0, -1.0],
                up: def_up,
                right: [1.0, 0.0, 0.0],
                rotation_quat: [0.0, 0.0, 0.0, 1.0],
                tilt: 0.0,
            };
        }
        if self.baked_points.len() == 1 {
            return Curve3DSample {
                position: self.baked_points[0],
                forward: [0.0, 0.0, -1.0],
                up: def_up,
                right: [1.0, 0.0, 0.0],
                rotation_quat: [0.0, 0.0, 0.0, 1.0],
                tilt: self.baked_tilts[0],
            };
        }

        let (i0, i1, t) = locate_baked_segment(&self.baked_lengths, offset);
        let pos = sample_baked_pos(&self.baked_points, i0, i1, t, cubic);
        let forward = v_norm_or(
            v_sub(self.baked_points[i1], self.baked_points[i0]),
            [0.0, 0.0, -1.0],
        );
        let tilt = lerp_f32(self.baked_tilts[i0], self.baked_tilts[i1], t);

        let mut up = if self.up_vector_enabled {
            let interp = v_lerp(self.baked_up_vectors[i0], self.baked_up_vectors[i1], t);
            v_norm_or(
                v_sub(interp, v_scale(forward, v_dot(interp, forward))),
                def_up,
            )
        } else {
            v_norm_or(
                v_sub(def_up, v_scale(forward, v_dot(def_up, forward))),
                [0.0, 1.0, 0.0],
            )
        };

        if apply_tilt && tilt.abs() > 1e-6 {
            up = rotate_around_axis(up, forward, tilt);
        }

        let right = v_norm_or(v3_cross(forward, up), [1.0, 0.0, 0.0]);
        up = v_norm_or(v3_cross(right, forward), up);

        // Godot forward is -Z, so Z basis column = -forward
        let z_col = v_scale(forward, -1.0);
        let rotation_quat = basis_to_quat(right, up, z_col);

        Curve3DSample {
            position: pos,
            forward,
            up,
            right,
            rotation_quat,
            tilt,
        }
    }

    /// Find closest arc-length offset along the 3D curve to `point` (`get_closest_offset`).
    pub fn get_closest_offset(&mut self, point: [f32; 3]) -> f32 {
        self.ensure_baked();
        closest_offset_polyline(&self.baked_points, &self.baked_lengths, point)
    }

    /// Find closest point on the baked 3D curve to `point` (`get_closest_point`).
    pub fn get_closest_point(&mut self, point: [f32; 3]) -> [f32; 3] {
        let off = self.get_closest_offset(point);
        self.sample_baked(off, false)
    }
}

/// Rotation alignment mode on [`PathFollow3D`] (`PathFollow3D::RotationMode`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum PathFollow3DRotationMode {
    None,
    Y,
    XY,
    XYZ,
    #[default]
    Oriented,
}

/// Deterministic 3D path traversal evaluator (`PathFollow3D`).
///
/// Mirrors `PathFollow3D` (`scene/3d/path_3d.cpp`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct PathFollow3D {
    pub progress: f32,
    pub rotation_mode: PathFollow3DRotationMode,
    pub use_model_front: bool,
    pub cubic_interp: bool,
    pub loop_enabled: bool,
    pub tilt_enabled: bool,
    pub h_offset: f32,
    pub v_offset: f32,
}

impl Default for PathFollow3D {
    fn default() -> Self {
        Self {
            progress: 0.0,
            rotation_mode: PathFollow3DRotationMode::Oriented,
            use_model_front: false,
            cubic_interp: true,
            loop_enabled: true,
            tilt_enabled: true,
            h_offset: 0.0,
            v_offset: 0.0,
        }
    }
}

impl PathFollow3D {
    /// Set progress using normalized `0.0..=1.0` ratio along `curve`.
    pub fn set_progress_ratio(&mut self, ratio: f32, curve: &mut Curve3D) {
        let len = curve.get_baked_length();
        self.progress = wrap_or_clamp(ratio, 1.0, self.loop_enabled) * len;
    }

    /// Read normalized `0.0..=1.0` progress ratio along `curve`.
    #[must_use]
    pub fn progress_ratio(&mut self, curve: &mut Curve3D) -> f32 {
        let len = curve.get_baked_length();
        if len > 1e-6 {
            (self.progress / len).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Advance along `curve` by `delta_distance` and return the evaluated [`Curve3DSample`].
    pub fn advance(&mut self, delta_distance: f32, curve: &mut Curve3D) -> Curve3DSample {
        let len = curve.get_baked_length();
        let raw = self.progress + sanitize_f32(delta_distance, 0.0);
        self.progress = wrap_or_clamp(raw, len, self.loop_enabled);
        self.evaluate(curve)
    }

    /// Evaluate current 3D position and orientation according to `rotation_mode`.
    pub fn evaluate(&mut self, curve: &mut Curve3D) -> Curve3DSample {
        let mut s =
            curve.sample_baked_with_rotation(self.progress, self.cubic_interp, self.tilt_enabled);
        s.position = v_add(
            s.position,
            v_add(
                v_scale(s.right, self.h_offset),
                v_scale(s.up, self.v_offset),
            ),
        );

        let sign = if self.use_model_front { 1.0 } else { -1.0 };
        match self.rotation_mode {
            PathFollow3DRotationMode::None => {
                s.rotation_quat = [0.0, 0.0, 0.0, 1.0];
            }
            PathFollow3DRotationMode::Y => {
                let horiz = v_norm_or([s.forward[0], 0.0, s.forward[2]], [0.0, 0.0, -1.0]);
                let z_col = v_scale(horiz, sign);
                let y_col = [0.0, 1.0, 0.0];
                let x_col = v_norm_or(v3_cross(y_col, z_col), [1.0, 0.0, 0.0]);
                s.rotation_quat = basis_to_quat(x_col, y_col, z_col);
            }
            PathFollow3DRotationMode::XY => {
                let z_col = v_scale(s.forward, sign);
                let x_col = v_norm_or(v3_cross([0.0, 1.0, 0.0], z_col), [1.0, 0.0, 0.0]);
                let y_col = v_norm_or(v3_cross(z_col, x_col), [0.0, 1.0, 0.0]);
                s.rotation_quat = basis_to_quat(x_col, y_col, z_col);
            }
            PathFollow3DRotationMode::XYZ | PathFollow3DRotationMode::Oriented => {
                if self.use_model_front {
                    let z_col = s.forward;
                    let x_col = v_norm_or(v3_cross(s.up, z_col), s.right);
                    let y_col = v_norm_or(v3_cross(z_col, x_col), s.up);
                    s.rotation_quat = basis_to_quat(x_col, y_col, z_col);
                }
            }
        }
        s
    }
}

// ---------------------------------------------------------------------------
// 3. Gradient1D & Gradient2D Color Ramps
// ---------------------------------------------------------------------------

/// Color stop interpolation curve (`Gradient::InterpolationMode`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum GradientInterpolationMode {
    #[default]
    Linear,
    Constant,
    Cubic,
}

/// Color interpolation space (`Gradient::ColorSpace`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum GradientColorSpace {
    #[default]
    Srgb,
    LinearSrgb,
    Oklab,
}

/// Single RGBA stop on a [`Gradient1D`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct GradientStop {
    pub offset: f32,
    pub color: [f32; 4],
}

impl GradientStop {
    /// Construct a gradient color stop at `offset` in `[0.0, 1.0]`.
    #[must_use]
    pub const fn new(offset: f32, color: [f32; 4]) -> Self {
        Self { offset, color }
    }
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

fn srgb_to_oklab(c: [f32; 4]) -> [f32; 4] {
    let r = srgb_to_linear(c[0]);
    let g = srgb_to_linear(c[1]);
    let b = srgb_to_linear(c[2]);
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
        c[3].clamp(0.0, 1.0),
    ]
}

fn oklab_to_srgb(lab: [f32; 4]) -> [f32; 4] {
    let l_ = lab[0] + 0.396_337_78 * lab[1] + 0.215_803_76 * lab[2];
    let m_ = lab[0] - 0.105_561_346 * lab[1] - 0.063_854_17 * lab[2];
    let s_ = lab[0] - 0.089_484_18 * lab[1] - 1.291_485_5 * lab[2];
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    let r = 4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s;
    let g = -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s;
    let b = -0.004_196_086 * l - 0.703_418_6 * m + 1.707_614_7 * s;
    [
        linear_to_srgb(r),
        linear_to_srgb(g),
        linear_to_srgb(b),
        lab[3].clamp(0.0, 1.0),
    ]
}

/// 1D multi-stop RGBA color gradient (`Gradient` / `GradientTexture1D`).
///
/// Mirrors `Gradient` (`scene/resources/gradient.cpp`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct Gradient1D {
    pub interpolation_mode: GradientInterpolationMode,
    pub interpolation_color_space: GradientColorSpace,
    stops: Vec<GradientStop>,
}

impl Default for Gradient1D {
    fn default() -> Self {
        Self {
            interpolation_mode: GradientInterpolationMode::Linear,
            interpolation_color_space: GradientColorSpace::Srgb,
            stops: vec![
                GradientStop::new(0.0, [0.0, 0.0, 0.0, 1.0]),
                GradientStop::new(1.0, [1.0, 1.0, 1.0, 1.0]),
            ],
        }
    }
}

impl Gradient1D {
    /// Construct a gradient with explicit stops (automatically sorted by `offset`).
    #[must_use]
    pub fn from_stops(mut stops: Vec<GradientStop>) -> Self {
        stops.sort_by(|a, b| a.offset.total_cmp(&b.offset));
        Self {
            interpolation_mode: GradientInterpolationMode::Linear,
            interpolation_color_space: GradientColorSpace::Srgb,
            stops,
        }
    }

    /// Insert or update a stop sorted by `offset`.
    pub fn add_point(&mut self, offset: f32, color: [f32; 4]) -> usize {
        let off = sanitize_f32(offset, 0.0).clamp(0.0, 1.0);
        let idx = self.stops.partition_point(|s| s.offset < off);
        self.stops.insert(idx, GradientStop::new(off, color));
        idx
    }

    /// Immutable slice of sorted stops.
    #[must_use]
    pub fn stops(&self) -> &[GradientStop] {
        &self.stops
    }

    fn to_interp_space(&self, c: [f32; 4]) -> [f32; 4] {
        match self.interpolation_color_space {
            GradientColorSpace::Srgb => c,
            GradientColorSpace::LinearSrgb => [
                srgb_to_linear(c[0]),
                srgb_to_linear(c[1]),
                srgb_to_linear(c[2]),
                c[3],
            ],
            GradientColorSpace::Oklab => srgb_to_oklab(c),
        }
    }

    fn decode_interp_space(&self, c: [f32; 4]) -> [f32; 4] {
        match self.interpolation_color_space {
            GradientColorSpace::Srgb => [
                c[0].clamp(0.0, 1.0),
                c[1].clamp(0.0, 1.0),
                c[2].clamp(0.0, 1.0),
                c[3].clamp(0.0, 1.0),
            ],
            GradientColorSpace::LinearSrgb => [
                linear_to_srgb(c[0]),
                linear_to_srgb(c[1]),
                linear_to_srgb(c[2]),
                c[3].clamp(0.0, 1.0),
            ],
            GradientColorSpace::Oklab => oklab_to_srgb(c),
        }
    }

    /// Sample RGBA color at `offset` in `[0.0, 1.0]`.
    #[must_use]
    pub fn sample(&self, offset: f32) -> [f32; 4] {
        if self.stops.is_empty() {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let x = sanitize_f32(offset, 0.0).clamp(0.0, 1.0);
        if x <= self.stops[0].offset {
            return self.stops[0].color;
        }
        let last = self.stops.len() - 1;
        if x >= self.stops[last].offset {
            return self.stops[last].color;
        }

        let right = self.stops.partition_point(|s| s.offset <= x).clamp(1, last);
        let left = right - 1;
        if self.interpolation_mode == GradientInterpolationMode::Constant {
            return self.stops[left].color;
        }

        let span = (self.stops[right].offset - self.stops[left].offset).max(1e-6);
        let t = ((x - self.stops[left].offset) / span).clamp(0.0, 1.0);

        match self.interpolation_mode {
            GradientInterpolationMode::Constant => self.stops[left].color,
            GradientInterpolationMode::Linear => {
                let a = self.to_interp_space(self.stops[left].color);
                let b = self.to_interp_space(self.stops[right].color);
                self.decode_interp_space([
                    lerp_f32(a[0], b[0], t),
                    lerp_f32(a[1], b[1], t),
                    lerp_f32(a[2], b[2], t),
                    lerp_f32(a[3], b[3], t),
                ])
            }
            GradientInterpolationMode::Cubic => {
                let lm1 = left.saturating_sub(1);
                let rp1 = (right + 1).min(last);
                let pm1 = self.to_interp_space(self.stops[lm1].color);
                let p0 = self.to_interp_space(self.stops[left].color);
                let p1 = self.to_interp_space(self.stops[right].color);
                let p2 = self.to_interp_space(self.stops[rp1].color);
                self.decode_interp_space([
                    cubic_lerp_4(pm1[0], p0[0], p1[0], p2[0], t),
                    cubic_lerp_4(pm1[1], p0[1], p1[1], p2[1], t),
                    cubic_lerp_4(pm1[2], p0[2], p1[2], p2[2], t),
                    cubic_lerp_4(pm1[3], p0[3], p1[3], p2[3], t),
                ])
            }
        }
    }

    /// Bake a 1D `width x 1` RGBA8 lookup texture.
    #[must_use]
    pub fn to_rgba8_lut(&self, width: usize) -> Vec<u8> {
        let w = width.max(1);
        let mut out = Vec::with_capacity(w * 4);
        for i in 0..w {
            let t = if w == 1 {
                0.0
            } else {
                (i as f32) / ((w - 1) as f32)
            };
            let c = self.sample(t);
            out.extend_from_slice(&rgba_f32_to_u8(c));
        }
        out
    }
}

/// 2D gradient fill geometry (`GradientTexture2D::Fill`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum Gradient2DFill {
    #[default]
    Linear,
    Radial,
    Square,
}

/// 2D gradient coordinate repeat behavior (`GradientTexture2D::Repeat`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub enum Gradient2DRepeat {
    #[default]
    None,
    Repeat,
    Mirror,
}

/// 2D directional/radial/square gradient texture evaluator (`GradientTexture2D`).
///
/// Mirrors `GradientTexture2D` (`scene/resources/gradient_texture.cpp`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct Gradient2D {
    pub gradient: Gradient1D,
    pub fill: Gradient2DFill,
    pub repeat: Gradient2DRepeat,
    pub fill_from: [f32; 2],
    pub fill_to: [f32; 2],
}

impl Default for Gradient2D {
    fn default() -> Self {
        Self {
            gradient: Gradient1D::default(),
            fill: Gradient2DFill::Linear,
            repeat: Gradient2DRepeat::None,
            fill_from: [0.0, 0.0],
            fill_to: [1.0, 0.0],
        }
    }
}

impl Gradient2D {
    /// Sample RGBA color at normalized texture coordinates `(u, v)` in `[0.0, 1.0]`.
    #[must_use]
    pub fn sample_uv(&self, u: f32, v: f32) -> [f32; 4] {
        let p = [sanitize_f32(u, 0.0), sanitize_f32(v, 0.0)];
        let d = v_sub(self.fill_to, self.fill_from);
        let raw_t = match self.fill {
            Gradient2DFill::Linear => {
                let d2 = v_len_sq(d);
                if d2 > 1e-10 {
                    v_dot(v_sub(p, self.fill_from), d) / d2
                } else {
                    0.0
                }
            }
            Gradient2DFill::Radial => {
                let r = v_len_sq(d).sqrt().max(1e-6);
                v_len_sq(v_sub(p, self.fill_from)).sqrt() / r
            }
            Gradient2DFill::Square => {
                let r = v_len_sq(d).sqrt().max(1e-6);
                let dp = v_sub(p, self.fill_from);
                dp[0].abs().max(dp[1].abs()) / r
            }
        };

        let offset = match self.repeat {
            Gradient2DRepeat::None => raw_t.clamp(0.0, 1.0),
            Gradient2DRepeat::Repeat => raw_t.rem_euclid(1.0),
            Gradient2DRepeat::Mirror => {
                let m = raw_t.rem_euclid(2.0);
                if m <= 1.0 { m } else { 2.0 - m }
            }
        };
        self.gradient.sample(offset)
    }

    /// Render a `width x height` RGBA8 2D gradient texture.
    #[must_use]
    pub fn render_rgba8(&self, width: usize, height: usize) -> Vec<u8> {
        let w = width.max(1);
        let h = height.max(1);
        let mut out = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            let v = if h == 1 {
                0.0
            } else {
                (y as f32) / ((h - 1) as f32)
            };
            for x in 0..w {
                let u = if w == 1 {
                    0.0
                } else {
                    (x as f32) / ((w - 1) as f32)
                };
                out.extend_from_slice(&rgba_f32_to_u8(self.sample_uv(u, v)));
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// 4. Canonical Godot 4 / Penner Easing Curves (`Tween::TransitionType` / `EaseType`)
// ---------------------------------------------------------------------------

/// Interpolation curve family mirroring Godot 4's `Tween::TransitionType`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum EasingTransition {
    #[default]
    Linear,
    Sine,
    Quint,
    Quart,
    Quad,
    Expo,
    Elastic,
    Cubic,
    Circ,
    Bounce,
    Back,
    Spring,
}

/// Easing direction mirroring Godot 4's `Tween::EaseType`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum EasingDirection {
    In,
    Out,
    #[default]
    InOut,
    OutIn,
}

#[inline]
fn bounce_out_unit(mut t: f64) -> f64 {
    const N1: f64 = 7.5625;
    const D1: f64 = 2.75;
    if t < 1.0 / D1 {
        N1 * t * t
    } else if t < 2.0 / D1 {
        t -= 1.5 / D1;
        N1 * t * t + 0.75
    } else if t < 2.5 / D1 {
        t -= 2.25 / D1;
        N1 * t * t + 0.9375
    } else {
        t -= 2.625 / D1;
        N1 * t * t + 0.984375
    }
}

#[inline]
fn ease_in_unit(trans: EasingTransition, t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    match trans {
        EasingTransition::Linear => t,
        EasingTransition::Sine => 1.0 - (t * FRAC_PI_2).cos(),
        EasingTransition::Quad => t * t,
        EasingTransition::Cubic => t * t * t,
        EasingTransition::Quart => t * t * t * t,
        EasingTransition::Quint => t * t * t * t * t,
        EasingTransition::Expo => {
            if t <= 0.0 {
                0.0
            } else {
                2.0_f64.powf(10.0 * (t - 1.0))
            }
        }
        EasingTransition::Circ => 1.0 - (1.0 - t * t).max(0.0).sqrt(),
        EasingTransition::Back => {
            const C1: f64 = 1.70158;
            (C1 + 1.0) * t * t * t - C1 * t * t
        }
        EasingTransition::Elastic => {
            if t <= 0.0 {
                0.0
            } else if t >= 1.0 {
                1.0
            } else {
                let c4 = (2.0 * PI) / 3.0;
                -(2.0_f64.powf(10.0 * t - 10.0)) * ((t * 10.0 - 10.75) * c4).sin()
            }
        }
        EasingTransition::Bounce => 1.0 - bounce_out_unit(1.0 - t),
        EasingTransition::Spring => {
            if t <= 0.0 {
                0.0
            } else if t >= 1.0 {
                1.0
            } else {
                1.0 - (-6.0 * (1.0 - t)).exp() * ((1.0 - t) * 4.5 * PI).cos()
            }
        }
    }
}

/// Evaluates canonical Godot 4 transition + ease curve for normalized `t` in `[0.0, 1.0]`.
#[must_use]
pub fn evaluate_easing(trans: EasingTransition, ease: EasingDirection, t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    if trans == EasingTransition::Linear {
        return t;
    }
    match ease {
        EasingDirection::In => ease_in_unit(trans, t),
        EasingDirection::Out => 1.0 - ease_in_unit(trans, 1.0 - t),
        EasingDirection::InOut => {
            if t < 0.5 {
                0.5 * ease_in_unit(trans, 2.0 * t)
            } else {
                1.0 - 0.5 * ease_in_unit(trans, 2.0 * (1.0 - t))
            }
        }
        EasingDirection::OutIn => {
            if t < 0.5 {
                0.5 * (1.0 - ease_in_unit(trans, 1.0 - 2.0 * t))
            } else {
                0.5 + 0.5 * ease_in_unit(trans, 2.0 * t - 1.0)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_noise_lite_all_modes_bounded_deterministic_and_seamless() {
        let types = [
            NoiseType::OpenSimplex2,
            NoiseType::OpenSimplex2S,
            NoiseType::Cellular,
            NoiseType::Perlin,
            NoiseType::ValueCubic,
            NoiseType::Value,
        ];
        let fractals = [
            FractalType::None,
            FractalType::Fbm,
            FractalType::Ridged,
            FractalType::PingPong,
        ];

        for nt in types {
            for ft in fractals {
                let mut noise = FastNoiseLite::new(42);
                noise.noise_type = nt;
                noise.fractal_type = ft;
                noise.domain_warp_enabled = nt == NoiseType::OpenSimplex2;
                noise.domain_warp_fractal_type = DomainWarpFractalType::Progressive;

                let mut min_v = f32::MAX;
                let mut max_v = f32::MIN;
                for i in 0..16 {
                    let x = (i as f32) * 13.7 - 40.0;
                    let y = (i as f32) * 9.3 + 12.0;
                    let z = (i as f32) * 5.1;
                    let n2 = noise.get_noise_2d(x, y);
                    let n3 = noise.get_noise_3d(x, y, z);
                    assert!(
                        n2.is_finite() && (-1.0..=1.0).contains(&n2),
                        "{nt:?} {ft:?}: {n2}"
                    );
                    assert!(
                        n3.is_finite() && (-1.0..=1.0).contains(&n3),
                        "{nt:?} {ft:?}: {n3}"
                    );
                    // Determinism
                    assert_eq!(n2, noise.get_noise_2d(x, y));
                    min_v = min_v.min(n2);
                    max_v = max_v.max(n2);
                }
                assert!(max_v > min_v, "Noise {nt:?}/{ft:?} must vary spatially");
            }
        }

        // Seamless 2D torus continuity at UV boundaries
        let noise = FastNoiseLite::new(99);
        for step in 0..16 {
            let v = (step as f32) / 16.0;
            let a = noise.sample_seamless_2d(0.0, v, 2.5);
            let b = noise.sample_seamless_2d(1.0, v, 2.5);
            assert!((a - b).abs() < 1e-5, "Seamless U wrap mismatch: {a} vs {b}");
        }

        // Periodic 3D tiling equality
        let p3_a = noise.get_noise_3d_periodic(10.0, 20.0, 30.0, 8);
        let p3_b = noise.get_noise_3d_periodic(810.0, 20.0, 30.0, 8); // +8.0 lattice period at freq=0.01
        assert!(
            (p3_a - p3_b).abs() < 1e-5,
            "Periodic 3D mismatch: {p3_a} vs {p3_b}"
        );

        // Normal map generation produces unit-length tangent normals (Z > 0)
        let tex = NoiseTextureGenerator::default();
        let nmap = tex.generate_normal_map_rgba8(32, 32);
        assert_eq!(nmap.len(), 32 * 32 * 4);
        for px in nmap.chunks_exact(4) {
            assert_eq!(px[3], 255);
            let nx = (f32::from(px[0]) / 255.0) * 2.0 - 1.0;
            let ny = (f32::from(px[1]) / 255.0) * 2.0 - 1.0;
            let nz = (f32::from(px[2]) / 255.0) * 2.0 - 1.0;
            assert!(nz > 0.0, "Tangent normal Z must face +Z: {nz}");
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!(
                (len - 1.0).abs() < 0.05,
                "Normal map pixel not unit length: {len}"
            );
        }
    }

    #[test]
    fn curve1d_and_curve2d_path_follow_accuracy() {
        let mut c1 = Curve::new();
        let mut p0 = CurvePoint::new(0.0, 0.0);
        p0.right_mode = TangentMode::Linear;
        let mut p1 = CurvePoint::new(1.0, 1.0);
        p1.left_mode = TangentMode::Linear;
        c1.add_point(p0);
        c1.add_point(p1);
        assert!((c1.sample(0.25) - 0.25).abs() < 1e-5);
        assert!((c1.sample_baked(0.75) - 0.75).abs() < 1e-3);

        // 2D right-angle L-turn / straight segment length & PathFollow2D wrap
        let mut c2 = Curve2D::new();
        c2.bake_interval = 1.0;
        c2.add_point([0.0, 0.0], [0.0, 0.0], [0.0, 0.0]);
        c2.add_point([10.0, 0.0], [0.0, 0.0], [0.0, 0.0]);
        c2.add_point([10.0, 10.0], [0.0, 0.0], [0.0, 0.0]);

        let len = c2.get_baked_length();
        assert!((len - 20.0).abs() < 0.05, "Expected length 20, got {len}");

        let closest = c2.get_closest_offset([10.0, 6.0]);
        assert!(
            (closest - 16.0).abs() < 0.2,
            "Expected closest offset ~16, got {closest}"
        );

        let mut pf2 = PathFollow2D::default();
        let s1 = pf2.advance(5.0, &mut c2);
        assert!((s1.position[0] - 5.0).abs() < 0.1);
        assert!(s1.rotation_rad.abs() < 0.05);

        let s2 = pf2.advance(20.0, &mut c2); // Wraps 25.0 mod 20.0 = 5.0
        assert!((s2.position[0] - 5.0).abs() < 0.1);
    }

    #[test]
    fn curve3d_bishop_frames_loop_without_gimbal_flip_and_path_follow3d() {
        // Vertical 3D helix / quarter circle climbing straight through +Y to test Bishop frame stability
        let mut c3 = Curve3D::new();
        c3.bake_interval = 0.1;
        c3.add_point([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0], 0.0);
        c3.add_point([0.0, 4.0, -4.0], [0.0, 0.0, 2.0], [0.0, 0.0, -2.0], 0.5);
        c3.add_point([0.0, 4.0, -10.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.5);

        let total_len = c3.get_baked_length();
        assert!(total_len > 9.0, "Curve3D baked length: {total_len}");

        // Sample frames along the vertical climb: up vectors must vary continuously (dot > 0.7 between steps)
        let mut prev_up = c3.sample_baked_with_rotation(0.0, false, false).up;
        let steps = 40;
        for i in 1..=steps {
            let off = total_len * (i as f32) / (steps as f32);
            let sample = c3.sample_baked_with_rotation(off, false, false);
            let dot = v_dot(prev_up, sample.up);
            assert!(
                dot > 0.7,
                "Bishop parallel-transport up vector flipped at offset {off}: dot={dot}"
            );
            // Orthonormality check
            assert!(v_dot(sample.forward, sample.up).abs() < 1e-4);
            assert!(v_dot(sample.right, sample.up).abs() < 1e-4);
            prev_up = sample.up;
        }

        // PathFollow3D progress ratio & clamping
        let mut pf3 = PathFollow3D {
            loop_enabled: false,
            ..Default::default()
        };
        pf3.set_progress_ratio(0.5, &mut c3);
        let ratio = pf3.progress_ratio(&mut c3);
        assert!((ratio - 0.5).abs() < 1e-4);

        let end = pf3.advance(total_len * 2.0, &mut c3);
        assert!((end.position[2] + 10.0).abs() < 0.05);
    }

    #[test]
    fn gradient_1d_and_2d_interpolation_spaces_and_repeats() {
        let mut g1 = Gradient1D::from_stops(vec![
            GradientStop::new(0.0, [1.0, 0.0, 0.0, 1.0]),
            GradientStop::new(1.0, [0.0, 0.0, 1.0, 1.0]),
        ]);

        // Linear mid-point
        let mid_lin = g1.sample(0.5);
        assert!((mid_lin[0] - 0.5).abs() < 1e-5 && (mid_lin[2] - 0.5).abs() < 1e-5);

        // Constant holds left stop
        g1.interpolation_mode = GradientInterpolationMode::Constant;
        assert_eq!(g1.sample(0.99), [1.0, 0.0, 0.0, 1.0]);

        // Oklab linear preserves smooth saturation without muddy gray midpoint
        g1.interpolation_mode = GradientInterpolationMode::Linear;
        g1.interpolation_color_space = GradientColorSpace::Oklab;
        let mid_ok = g1.sample(0.5);
        assert!(
            mid_ok
                .iter()
                .all(|c| c.is_finite() && (0.0..=1.0).contains(c))
        );

        let lut = g1.to_rgba8_lut(16);
        assert_eq!(lut.len(), 64);

        // Gradient2D Radial + Mirror repeat
        let g2 = Gradient2D {
            fill: Gradient2DFill::Radial,
            repeat: Gradient2DRepeat::Mirror,
            fill_from: [0.5, 0.5],
            fill_to: [0.75, 0.5], // radius 0.25 -> at u=1.0 (dist=0.5 -> t=2.0 -> Mirror -> 0.0!)
            ..Default::default()
        };
        let center = g2.sample_uv(0.5, 0.5);
        let edge_mirrored = g2.sample_uv(1.0, 0.5);
        assert!((center[0] - edge_mirrored[0]).abs() < 1e-4);

        let img = g2.render_rgba8(8, 8);
        assert_eq!(img.len(), 8 * 8 * 4);
    }

    #[test]
    fn canonical_easing_boundaries_and_curve3d_mutators() {
        let transitions = [
            EasingTransition::Linear,
            EasingTransition::Sine,
            EasingTransition::Quad,
            EasingTransition::Cubic,
            EasingTransition::Quart,
            EasingTransition::Quint,
            EasingTransition::Expo,
            EasingTransition::Circ,
            EasingTransition::Back,
            EasingTransition::Elastic,
            EasingTransition::Bounce,
            EasingTransition::Spring,
        ];
        let dirs = [
            EasingDirection::In,
            EasingDirection::Out,
            EasingDirection::InOut,
            EasingDirection::OutIn,
        ];
        for tr in transitions {
            for d in dirs {
                assert!(
                    evaluate_easing(tr, d, 0.0).abs() < 1e-6,
                    "{tr:?}/{d:?} at 0"
                );
                assert!(
                    (evaluate_easing(tr, d, 1.0) - 1.0).abs() < 1e-6,
                    "{tr:?}/{d:?} at 1"
                );
                assert!(evaluate_easing(tr, d, 0.5).is_finite());
            }
        }
        assert!(
            (evaluate_easing(EasingTransition::Cubic, EasingDirection::Out, 0.5) - 0.875).abs()
                < 1e-9
        );

        let mut c3 = Curve3D::new();
        c3.set_bake_interval(0.5);
        c3.add_point([0.0, 0.0, 0.0], [0.0; 3], [0.0; 3], 0.0);
        c3.add_point([10.0, 0.0, 0.0], [0.0; 3], [0.0; 3], 0.0);
        c3.insert_point(1, [5.0, 0.0, 0.0], [0.0; 3], [0.0; 3], 0.0);
        assert_eq!(c3.point_count(), 3);
        assert!(c3.set_point_position(2, [12.0, 0.0, 0.0]));
        assert!((c3.get_baked_length() - 12.0).abs() < 0.05);
        assert!(!c3.get_baked_points().is_empty());
        let cp = c3.get_closest_point([6.0, 3.0, 0.0]);
        assert!((cp[0] - 6.0).abs() < 0.1 && cp[1].abs() < 0.1);
        c3.clear_points();
        assert_eq!(c3.point_count(), 0);
    }

    #[test]
    fn seamless_x4_and_fast_paths_match_scalar_reference() {
        let (w, h) = (37usize, 19usize); // odd dimensions exercise scalar tail loop
        for ftype in [FractalType::None, FractalType::Fbm, FractalType::Ridged, FractalType::PingPong] {
            let tex_gen = NoiseTextureGenerator {
                noise: FastNoiseLite {
                    fractal_type: ftype,
                    fractal_octaves: 5,
                    offset: [1.5, -2.25, 0.75],
                    ..Default::default()
                },
                seamless: true,
                seamless_torus_radius: 1.8,
                invert: ftype == FractalType::Ridged,
                ..Default::default()
            };
            let hm = tex_gen.generate_heightmap_f32(w, h);
            let mut max_err = 0.0f32;
            for y in 0..h {
                for x in 0..w {
                    let u = x as f32 / w as f32;
                    let v = y as f32 / h as f32;
                    let raw = tex_gen
                        .noise
                        .sample_seamless_2d(u, v, tex_gen.seamless_torus_radius);
                    let norm = (raw * 0.5 + 0.5).clamp(0.0, 1.0);
                    let expected = if tex_gen.invert { 1.0 - norm } else { norm };
                    max_err = max_err.max((hm[y * w + x] - expected).abs());
                }
            }
            assert!(
                max_err < 1e-5,
                "seamless {ftype:?} max error {max_err:.3e} >= 1e-5"
            );
        }

        // Verify Perlin and Cellular non-seamless fast paths match get_noise_2d.
        for ntype in [NoiseType::Perlin, NoiseType::Cellular] {
            let tex_gen = NoiseTextureGenerator {
                noise: FastNoiseLite {
                    noise_type: ntype,
                    fractal_type: FractalType::Fbm,
                    fractal_octaves: 4,
                    ..Default::default()
                },
                seamless: false,
                ..Default::default()
            };
            let hm = tex_gen.generate_heightmap_f32(w, h);
            let mut max_err = 0.0f32;
            for y in 0..h {
                for x in 0..w {
                    let raw = tex_gen.noise.get_noise_2d(x as f32, y as f32);
                    let expected = (raw * 0.5 + 0.5).clamp(0.0, 1.0);
                    max_err = max_err.max((hm[y * w + x] - expected).abs());
                }
            }
            assert!(
                max_err < 1e-5,
                "non-seamless {ntype:?} max error {max_err:.3e} >= 1e-5"
            );
        }

        // Verify cellular_2d non-periodic fast path matches hash_2d path (period=Some(100_000)).
        let cell_noise = FastNoiseLite {
            noise_type: NoiseType::Cellular,
            cellular_distance_function: CellularDistanceFunction::Euclidean,
            ..Default::default()
        };
        let mut cell_max_err = 0.0f32;
        for j in 0..16 {
            for i in 0..16 {
                let x = 10.25 + i as f32 * 0.37;
                let y = 10.50 + j as f32 * 0.41;
                let fast = cell_noise.cellular_2d(1337, x, y, None);
                let ref_val = cell_noise.cellular_2d(1337, x, y, Some(100_000));
                cell_max_err = cell_max_err.max((fast - ref_val).abs());
            }
        }
        assert!(
            cell_max_err < 1e-6,
            "cellular_2d fast path max error {cell_max_err:.3e} >= 1e-6"
        );

        // Verify simplex_4d_x4 agrees with scalar simplex_4d across 4 lanes.
        let xs = [0.1, 1.7, -3.2, 5.4];
        let ys = [-0.4, 2.3, 0.8, -1.9];
        let out4 = FastNoiseLite::simplex_4d_x4(1337, xs, ys, 0.65, -1.2);
        for lane in 0..4 {
            let s = FastNoiseLite::simplex_4d(1337, xs[lane], ys[lane], 0.65, -1.2);
            assert!((out4[lane] - s).abs() < 1e-6);
        }
    }
}
