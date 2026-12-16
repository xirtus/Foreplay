//! Spectral FFT ocean: the CPU reference model.
//!
//! Mirrors Tessendorf, "Simulating Ocean Water" (SIGGRAPH course notes, 2001) for the
//! time evolution, choppy displacement and Jacobian foam, with the JONSWAP spectrum
//! (Hasselmann et al. 1973), the TMA finite-depth correction (Bouws et al. 1985,
//! Kitaigorodskii approximation) and Hasselmann `cos^2s(θ/2)` directional spreading.
//!
//! The ocean is a set of [`OceanCascade`]s. Each cascade is one periodic patch that keeps a
//! band of wavenumbers, so several patch sizes tile metres-long swell and centimetre ripples
//! without counting any wave twice. Every cascade evaluates eight real fields (height,
//! two horizontal displacements, two slopes, three displacement derivatives) with four
//! packed complex inverse FFTs. The GPU path in [`crate::ocean_gpu`] runs the same stages
//! in WGSL and is checked against this module.

use std::f32::consts::{PI, TAU};

/// Standard gravity in m/s².
pub const STANDARD_GRAVITY: f32 = 9.81;

/// Jacobian below which a crest counts as folding into foam. With the presets this gives no foam
/// on a calm sea, a trace at Beaufort 4 and a few percent whitecap cover in a gale.
pub const DEFAULT_FOAM_THRESHOLD: f32 = 0.6;

/// Errors raised while building an ocean cascade.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum OceanError {
    #[error("ocean resolution {0} must be a power of two between 4 and 1024")]
    InvalidResolution(usize),
    #[error("ocean patch size {0} m must be finite and positive")]
    InvalidPatchSize(f32),
    #[error("ocean spectrum parameter `{0}` must be finite and positive")]
    InvalidParameter(&'static str),
}

/// Minimal single-precision complex number used by the spectrum and FFT.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex32 {
    pub re: f32,
    pub im: f32,
}

impl Complex32 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    #[must_use]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    /// `e^{iθ}`.
    #[must_use]
    pub fn from_angle(theta: f32) -> Self {
        let (s, c) = theta.sin_cos();
        Self { re: c, im: s }
    }

    #[must_use]
    pub fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }

    #[must_use]
    pub fn scale(self, s: f32) -> Self {
        Self { re: self.re * s, im: self.im * s }
    }

    /// Multiply by `i`.
    #[must_use]
    pub fn mul_i(self) -> Self {
        Self { re: -self.im, im: self.re }
    }

    #[must_use]
    pub fn norm_sqr(self) -> f32 {
        self.re * self.re + self.im * self.im
    }
}

impl std::ops::Add for Complex32 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self { re: self.re + o.re, im: self.im + o.im }
    }
}

impl std::ops::Sub for Complex32 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self { re: self.re - o.re, im: self.im - o.im }
    }
}

impl std::ops::Mul for Complex32 {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
}

/// Sea-state description shared by every cascade of one ocean.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OceanSpectrumParams {
    /// Wind speed 10 m above the surface, in m/s.
    pub wind_speed: f32,
    /// Direction the wind blows towards, in radians from +X towards +Z.
    pub wind_direction: f32,
    /// Distance the wind has blown over open water, in metres.
    pub fetch: f32,
    /// Water depth, in metres. Shallow water slows and shortens the waves.
    pub depth: f32,
    /// Hasselmann spreading exponent `s` in `cos^2s(θ/2)`. Larger values align waves with the wind.
    pub spread: f32,
    /// Choppiness `λ` applied to the horizontal displacement (0 = round Gerstner-free crests).
    pub choppiness: f32,
    /// JONSWAP peak enhancement factor `γ` (3.3 is the measured North Sea mean).
    pub peak_enhancement: f32,
    /// Gravity in m/s².
    pub gravity: f32,
    /// Seed for the Gaussian amplitudes. The same seed always gives the same sea.
    pub seed: u64,
}

impl Default for OceanSpectrumParams {
    fn default() -> Self {
        Self::moderate_breeze()
    }
}

impl OceanSpectrumParams {
    /// Beaufort 2: light air ripples on a calm sea.
    #[must_use]
    pub fn calm() -> Self {
        Self {
            wind_speed: 3.0,
            fetch: 20_000.0,
            spread: 12.0,
            choppiness: 0.6,
            ..Self::moderate_breeze()
        }
    }

    /// Beaufort 4: whitecaps begin, the everyday open-sea look.
    #[must_use]
    pub fn moderate_breeze() -> Self {
        Self {
            wind_speed: 7.5,
            wind_direction: 0.0,
            fetch: 120_000.0,
            depth: 400.0,
            spread: 10.0,
            choppiness: 1.0,
            peak_enhancement: 3.3,
            gravity: STANDARD_GRAVITY,
            seed: 0x0CEA_0F0E_A11A,
        }
    }

    /// Beaufort 8: a gale with long swell and heavy foam.
    #[must_use]
    pub fn gale() -> Self {
        Self {
            wind_speed: 19.0,
            fetch: 500_000.0,
            spread: 6.0,
            choppiness: 1.6,
            ..Self::moderate_breeze()
        }
    }

    fn validate(&self) -> Result<(), OceanError> {
        let positive = |v: f32, name| {
            if v.is_finite() && v > 0.0 { Ok(()) } else { Err(OceanError::InvalidParameter(name)) }
        };
        positive(self.wind_speed, "wind_speed")?;
        positive(self.fetch, "fetch")?;
        positive(self.depth, "depth")?;
        positive(self.spread, "spread")?;
        positive(self.peak_enhancement, "peak_enhancement")?;
        positive(self.gravity, "gravity")?;
        if !self.choppiness.is_finite() || self.choppiness < 0.0 {
            return Err(OceanError::InvalidParameter("choppiness"));
        }
        if !self.wind_direction.is_finite() {
            return Err(OceanError::InvalidParameter("wind_direction"));
        }
        Ok(())
    }

    /// JONSWAP peak angular frequency `ω_p = 22 (g² / (U F))^(1/3)`.
    #[must_use]
    pub fn peak_angular_frequency(&self) -> f32 {
        22.0 * (self.gravity * self.gravity / (self.wind_speed * self.fetch)).cbrt()
    }

    /// One-sided frequency spectrum `S(ω)` in m²·s: JONSWAP times the TMA depth factor.
    #[must_use]
    pub fn frequency_spectrum(&self, omega: f32) -> f32 {
        if omega <= 0.0 {
            return 0.0;
        }
        let g = self.gravity;
        let wp = self.peak_angular_frequency();
        let alpha = 0.076 * (self.wind_speed * self.wind_speed / (self.fetch * g)).powf(0.22);
        let sigma = if omega <= wp { 0.07 } else { 0.09 };
        let r = (-(omega - wp).powi(2) / (2.0 * sigma * sigma * wp * wp)).exp();
        let ratio = wp / omega;
        let jonswap = alpha * g * g / omega.powi(5)
            * (-1.25 * ratio.powi(4)).exp()
            * self.peak_enhancement.powf(r);
        jonswap * tma_depth_factor(omega, self.depth, g)
    }
}

/// Kitaigorodskii approximation of the TMA finite-depth attenuation `Φ(ω, h)`.
#[must_use]
pub fn tma_depth_factor(omega: f32, depth: f32, gravity: f32) -> f32 {
    let wh = omega * (depth / gravity).sqrt();
    if wh <= 1.0 {
        0.5 * wh * wh
    } else if wh < 2.0 {
        1.0 - 0.5 * (2.0 - wh).powi(2)
    } else {
        1.0
    }
}

/// Finite-depth dispersion: returns `(ω, dω/dk)` for wavenumber `k` (rad/m).
#[must_use]
pub fn dispersion(k: f32, depth: f32, gravity: f32) -> (f32, f32) {
    if k <= 0.0 {
        return (0.0, 0.0);
    }
    let kh = (k * depth).min(20.0);
    let th = kh.tanh();
    let omega = (gravity * k * th).sqrt();
    let sech2 = 1.0 - th * th;
    let domega_dk = gravity * (th + kh * sech2) / (2.0 * omega.max(1e-6));
    (omega, domega_dk)
}

/// Unnormalized Hasselmann spreading `cos^2s(θ/2)` for an angle relative to the wind.
fn spreading_unnormalized(theta_rel: f32, s: f32) -> f32 {
    (0.5 * theta_rel).cos().abs().powf(2.0 * s)
}

/// Normalization so the spreading integrates to one over the full circle.
fn spreading_normalization(s: f32) -> f32 {
    const STEPS: usize = 2048;
    let d = TAU / STEPS as f32;
    let sum: f32 = (0..STEPS)
        .map(|i| spreading_unnormalized(-PI + (i as f32 + 0.5) * d, s))
        .sum();
    1.0 / (sum * d)
}

/// SplitMix64: tiny, well-mixed, platform-independent.
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Two independent standard normals for one wavevector, by Box-Muller.
fn gaussian_pair(seed: u64, mx: i32, mz: i32) -> (f32, f32) {
    let key = seed ^ (((mx as u32 as u64) << 32) | (mz as u32 as u64)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    let a = splitmix64(key);
    let b = splitmix64(a);
    // Map to (0, 1]: never zero, so the log is finite.
    let u1 = ((a >> 40) as f32 + 1.0) / (1u64 << 24) as f32;
    let u2 = (b >> 40) as f32 / (1u64 << 24) as f32;
    let r = (-2.0 * u1.ln()).sqrt();
    let (s, c) = (TAU * u2).sin_cos();
    (r * c, r * s)
}

/// Signed frequency index for FFT slot `n` of an `N`-point transform.
#[must_use]
pub fn signed_index(n: usize, size: usize) -> i32 {
    if n < size / 2 { n as i32 } else { n as i32 - size as i32 }
}

/// One periodic ocean patch keeping the wavenumbers in `[k_min, k_max)`.
#[derive(Clone, Debug)]
pub struct OceanCascade {
    resolution: usize,
    patch_size: f32,
    choppiness: f32,
    /// `h0(k)` per FFT slot.
    h0: Vec<Complex32>,
    /// `conj(h0(-k))` per FFT slot.
    h0_conj_neg: Vec<Complex32>,
    /// `(kx, kz, ω, 1/|k|)` per FFT slot; zero where the slot is outside the band.
    k_info: Vec<[f32; 4]>,
}

impl OceanCascade {
    /// Build the initial spectrum of one cascade.
    ///
    /// # Errors
    /// Returns an error for a non power-of-two resolution, a bad patch size or bad parameters.
    pub fn new(
        params: &OceanSpectrumParams,
        resolution: usize,
        patch_size: f32,
        k_min: f32,
        k_max: f32,
    ) -> Result<Self, OceanError> {
        if !(4..=1024).contains(&resolution) || !resolution.is_power_of_two() {
            return Err(OceanError::InvalidResolution(resolution));
        }
        if !patch_size.is_finite() || patch_size <= 0.0 {
            return Err(OceanError::InvalidPatchSize(patch_size));
        }
        params.validate()?;

        let n = resolution;
        let dk = TAU / patch_size;
        let spread_norm = spreading_normalization(params.spread);
        let mut h0 = vec![Complex32::ZERO; n * n];
        let mut k_info = vec![[0.0f32; 4]; n * n];

        for iz in 0..n {
            for ix in 0..n {
                let mx = signed_index(ix, n);
                let mz = signed_index(iz, n);
                // Drop the Nyquist row and column: they have no conjugate partner,
                // so the displacement fields would not come out real.
                if mx == -(n as i32) / 2 || mz == -(n as i32) / 2 {
                    continue;
                }
                let kx = mx as f32 * dk;
                let kz = mz as f32 * dk;
                let k = (kx * kx + kz * kz).sqrt();
                if k <= 0.0 || k < k_min || k >= k_max {
                    continue;
                }
                let (omega, domega_dk) = dispersion(k, params.depth, params.gravity);
                let theta = kz.atan2(kx) - params.wind_direction;
                let directional = spread_norm * spreading_unnormalized(theta, params.spread);
                // E(k) d²k = S(ω) D(θ) dω dθ, with dω dθ = (dω/dk) / k · d²k.
                let energy = params.frequency_spectrum(omega) * directional * domega_dk / k;
                // E|h0|² = E(k) Δk² / 2, so that h(k) + h(-k) together carry E(k) Δk².
                let amplitude = (0.5 * energy * dk * dk).max(0.0).sqrt();
                let (g1, g2) = gaussian_pair(params.seed, mx, mz);
                h0[iz * n + ix] = Complex32::new(g1, g2).scale(amplitude * std::f32::consts::FRAC_1_SQRT_2);
                k_info[iz * n + ix] = [kx, kz, omega, 1.0 / k];
            }
        }

        let h0_conj_neg = (0..n * n)
            .map(|idx| {
                let (ix, iz) = (idx % n, idx / n);
                let (nx, nz) = ((n - ix) % n, (n - iz) % n);
                h0[nz * n + nx].conj()
            })
            .collect();

        Ok(Self {
            resolution,
            patch_size,
            choppiness: params.choppiness,
            h0,
            h0_conj_neg,
            k_info,
        })
    }

    #[must_use]
    pub fn resolution(&self) -> usize {
        self.resolution
    }

    #[must_use]
    pub fn patch_size(&self) -> f32 {
        self.patch_size
    }

    #[must_use]
    pub fn choppiness(&self) -> f32 {
        self.choppiness
    }

    /// Initial amplitudes, packed `(h0.re, h0.im, conj(h0(-k)).re, conj(h0(-k)).im)` per slot.
    #[must_use]
    pub fn packed_h0(&self) -> Vec<[f32; 4]> {
        self.h0
            .iter()
            .zip(&self.h0_conj_neg)
            .map(|(a, b)| [a.re, a.im, b.re, b.im])
            .collect()
    }

    /// `(kx, kz, ω, 1/|k|)` per FFT slot.
    #[must_use]
    pub fn k_info(&self) -> &[[f32; 4]] {
        &self.k_info
    }

    /// Time-averaged surface-height variance `m0` this cascade carries, in m².
    ///
    /// By Parseval the spatial variance at time `t` is `Σ|h(k,t)|²`; the cross terms oscillate,
    /// so its time average is `Σ |h0(k)|² + |h0(-k)|²`.
    #[must_use]
    pub fn expected_height_variance(&self) -> f32 {
        self.h0.iter().map(|c| c.norm_sqr()).sum::<f32>()
            + self.h0_conj_neg.iter().map(|c| c.norm_sqr()).sum::<f32>()
    }

    /// Time-evolved spectrum `h(k, t)` per slot.
    #[must_use]
    pub fn spectrum_at(&self, time: f32) -> Vec<Complex32> {
        self.h0
            .iter()
            .zip(&self.h0_conj_neg)
            .zip(&self.k_info)
            .map(|((a, b), info)| {
                let phase = Complex32::from_angle(info[2] * time);
                *a * phase + *b * phase.conj()
            })
            .collect()
    }

    /// The four packed spectra the inverse FFT turns into eight real fields:
    /// `[Dx + i·Dz, h + i·∂h/∂x, ∂h/∂z + i·∂Dx/∂x, ∂Dz/∂z + i·∂Dx/∂z]`.
    #[must_use]
    pub fn packed_spectra_at(&self, time: f32) -> [Vec<Complex32>; 4] {
        let h = self.spectrum_at(time);
        let n2 = h.len();
        let mut out = [
            vec![Complex32::ZERO; n2],
            vec![Complex32::ZERO; n2],
            vec![Complex32::ZERO; n2],
            vec![Complex32::ZERO; n2],
        ];
        for (idx, (hk, info)) in h.iter().zip(&self.k_info).enumerate() {
            let [kx, kz, _, inv_k] = *info;
            let hk = *hk;
            // D(k) = -i k/|k| h(k); slopes i k h(k); ∂D/∂x_j = k_i k_j / |k| h(k).
            let dx = hk.mul_i().scale(-kx * inv_k);
            let dz = hk.mul_i().scale(-kz * inv_k);
            let sx = hk.mul_i().scale(kx);
            let sz = hk.mul_i().scale(kz);
            let jxx = hk.scale(kx * kx * inv_k);
            let jzz = hk.scale(kz * kz * inv_k);
            let jxz = hk.scale(kx * kz * inv_k);
            out[0][idx] = dx + dz.mul_i();
            out[1][idx] = hk + sx.mul_i();
            out[2][idx] = sz + jxx.mul_i();
            out[3][idx] = jzz + jxz.mul_i();
        }
        out
    }

    /// Evaluate every surface field at `time` on the CPU.
    #[must_use]
    pub fn evaluate(&self, time: f32) -> OceanFields {
        let n = self.resolution;
        let mut spectra = self.packed_spectra_at(time);
        for field in &mut spectra {
            inverse_fft_2d(field, n);
        }
        OceanFields::from_spatial(n, self.patch_size, self.choppiness, &spectra)
    }
}

/// Surface fields of one cascade on its `N × N` grid, row-major with `z` as the row.
#[derive(Clone, Debug, PartialEq)]
pub struct OceanFields {
    pub resolution: usize,
    pub patch_size: f32,
    /// Horizontal and vertical displacement `(-λ·Dx, height, -λ·Dz)` in metres. The minus sign
    /// pulls points towards crests (as a Gerstner wave does), so crests sharpen and troughs widen.
    pub displacement: Vec<[f32; 3]>,
    /// `(∂h/∂x, ∂h/∂z)` before choppy displacement.
    pub slope: Vec<[f32; 2]>,
    /// Jacobian determinant of the horizontal displacement. Below about 0.3 the crest folds: foam.
    pub jacobian: Vec<f32>,
}

impl OceanFields {
    /// Assemble fields from the four packed spatial arrays (the inverse FFT output).
    #[must_use]
    pub fn from_spatial(resolution: usize, patch_size: f32, choppiness: f32, spatial: &[Vec<Complex32>; 4]) -> Self {
        let n2 = resolution * resolution;
        // Negative so crests sharpen; see `displacement`.
        let lambda = -choppiness;
        let mut displacement = Vec::with_capacity(n2);
        let mut slope = Vec::with_capacity(n2);
        let mut jacobian = Vec::with_capacity(n2);
        let [d_xz, h_sx, sz_jxx, jzz_jxz] = spatial;
        for (((a, b), c), d) in d_xz.iter().zip(h_sx).zip(sz_jxx).zip(jzz_jxz).take(n2) {
            let (dx, dz) = (a.re, a.im);
            let (h, sx) = (b.re, b.im);
            let (sz, jxx) = (c.re, c.im);
            let (jzz, jxz) = (d.re, d.im);
            displacement.push([lambda * dx, h, lambda * dz]);
            slope.push([sx, sz]);
            jacobian.push((1.0 + lambda * jxx) * (1.0 + lambda * jzz) - (lambda * jxz).powi(2));
        }
        Self { resolution, patch_size, displacement, slope, jacobian }
    }

    /// Unit surface normal at grid index `idx` (slope-based approximation).
    #[must_use]
    pub fn normal(&self, idx: usize) -> [f32; 3] {
        let [sx, sz] = self.slope[idx];
        let inv = 1.0 / (sx * sx + 1.0 + sz * sz).sqrt();
        [-sx * inv, inv, -sz * inv]
    }

    /// Foam coverage in `[0, 1]` from the Jacobian: 0 above `threshold`, 1 at full fold.
    #[must_use]
    pub fn foam(&self, idx: usize, threshold: f32) -> f32 {
        ((threshold - self.jacobian[idx]) / threshold.max(1e-3)).clamp(0.0, 1.0)
    }

    /// Mean surface height (should be ~0).
    #[must_use]
    pub fn mean_height(&self) -> f32 {
        self.displacement.iter().map(|d| d[1]).sum::<f32>() / self.displacement.len() as f32
    }

    /// Spatial height variance, in m².
    #[must_use]
    pub fn height_variance(&self) -> f32 {
        let mean = self.mean_height();
        self.displacement.iter().map(|d| (d[1] - mean).powi(2)).sum::<f32>() / self.displacement.len() as f32
    }

    /// Bilinear sample of the displacement at a world position on the periodic patch.
    #[must_use]
    pub fn sample_displacement(&self, x: f32, z: f32) -> [f32; 3] {
        let n = self.resolution;
        let fx = (x / self.patch_size).rem_euclid(1.0) * n as f32;
        let fz = (z / self.patch_size).rem_euclid(1.0) * n as f32;
        let (x0, z0) = (fx.floor() as usize % n, fz.floor() as usize % n);
        let (x1, z1) = ((x0 + 1) % n, (z0 + 1) % n);
        let (tx, tz) = (fx.fract(), fz.fract());
        let at = |ix: usize, iz: usize| self.displacement[iz * n + ix];
        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
        lerp3(lerp3(at(x0, z0), at(x1, z0), tx), lerp3(at(x0, z1), at(x1, z1), tx), tz)
    }

    /// A displaced triangle grid of this patch for the raster path (`albedo` alpha carries foam).
    #[must_use]
    pub fn to_mesh(&self, foam_threshold: f32) -> crate::MeshDescriptor {
        let n = self.resolution;
        let cell = self.patch_size / n as f32;
        let mut vertices = Vec::with_capacity(n * n);
        for iz in 0..n {
            for ix in 0..n {
                let idx = iz * n + ix;
                let [dx, h, dz] = self.displacement[idx];
                let foam = self.foam(idx, foam_threshold);
                vertices.push(crate::Vertex3D {
                    position: [ix as f32 * cell + dx, h, iz as f32 * cell + dz],
                    normal: self.normal(idx),
                    uv: [ix as f32 / n as f32, iz as f32 / n as f32],
                    color: [0.02 + 0.9 * foam, 0.12 + 0.8 * foam, 0.18 + 0.75 * foam, foam],
                });
            }
        }
        let mut indices = Vec::with_capacity((n - 1) * (n - 1) * 6);
        for iz in 0..n - 1 {
            for ix in 0..n - 1 {
                let a = (iz * n + ix) as u32;
                let b = a + 1;
                let c = a + n as u32;
                let d = c + 1;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        crate::MeshDescriptor { vertices, indices }
    }
}

/// A full ocean: several cascades with disjoint wavenumber bands.
#[derive(Clone, Debug)]
pub struct OceanSurface {
    pub params: OceanSpectrumParams,
    pub cascades: Vec<OceanCascade>,
}

impl OceanSurface {
    /// Three cascades (250 m, 37 m and 7 m patches) splitting the band at six times the
    /// fundamental of the next smaller patch, a split common in shipped FFT oceans.
    ///
    /// # Errors
    /// Propagates [`OceanError`] from the cascades.
    pub fn three_cascades(params: OceanSpectrumParams, resolution: usize) -> Result<Self, OceanError> {
        Self::with_patch_sizes(params, resolution, &[250.0, 37.0, 7.0])
    }

    /// Cascades for the given patch sizes, largest first.
    ///
    /// # Errors
    /// Propagates [`OceanError`] from the cascades.
    pub fn with_patch_sizes(params: OceanSpectrumParams, resolution: usize, patch_sizes: &[f32]) -> Result<Self, OceanError> {
        let mut cascades = Vec::with_capacity(patch_sizes.len());
        for (i, &size) in patch_sizes.iter().enumerate() {
            let k_min = if i == 0 { 0.0 } else { 6.0 * TAU / size };
            let k_max = patch_sizes.get(i + 1).map_or(f32::INFINITY, |next| 6.0 * TAU / next);
            let mut cascade_params = params;
            // Different seeds per cascade so the bands are statistically independent.
            cascade_params.seed = params.seed.wrapping_add(i as u64 * 0x9E37);
            cascades.push(OceanCascade::new(&cascade_params, resolution, size, k_min, k_max)?);
        }
        Ok(Self { params, cascades })
    }

    /// Significant wave height `Hs = 4 √m0` the cascades carry together, in metres.
    #[must_use]
    pub fn significant_wave_height(&self) -> f32 {
        4.0 * self.cascades.iter().map(OceanCascade::expected_height_variance).sum::<f32>().sqrt()
    }
}

/// In-place inverse 1D FFT (`x_j = Σ_m X_m e^{+2πi m j / N}`, no `1/N`) by Stockham autosort.
///
/// The same radix-2 stage formula runs in the WGSL shader, so the CPU and GPU agree bit-for-bit
/// in structure. `scratch` must have the same length as `data`.
pub fn inverse_fft_stockham(data: &mut [Complex32], scratch: &mut [Complex32]) {
    let n = data.len();
    debug_assert!(n.is_power_of_two() && scratch.len() == n);
    let half = n / 2;
    let stages = n.trailing_zeros();
    {
        let (mut src, mut dst) = (&mut *data, &mut *scratch);
        for s in 0..stages {
            let p = 1usize << s;
            for i in 0..half {
                let k = i & (p - 1);
                let u0 = src[i];
                let u1 = src[i + half] * Complex32::from_angle(PI * k as f32 / p as f32);
                let o = (i << 1) - k;
                dst[o] = u0 + u1;
                dst[o + p] = u0 - u1;
            }
            std::mem::swap(&mut src, &mut dst);
        }
    }
    // After an odd number of stages the result sits in `scratch`.
    if stages % 2 == 1 {
        data.copy_from_slice(scratch);
    }
}

/// In-place inverse 2D FFT of a row-major `N × N` array (rows, then columns).
pub fn inverse_fft_2d(data: &mut [Complex32], n: usize) {
    let mut line = vec![Complex32::ZERO; n];
    let mut scratch = vec![Complex32::ZERO; n];
    for row in data.chunks_exact_mut(n) {
        inverse_fft_stockham(row, &mut scratch);
    }
    for col in 0..n {
        for (r, v) in line.iter_mut().enumerate() {
            *v = data[r * n + col];
        }
        inverse_fft_stockham(&mut line, &mut scratch);
        for (r, v) in line.iter().enumerate() {
            data[r * n + col] = *v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_inverse_dft(x: &[Complex32]) -> Vec<Complex32> {
        let n = x.len();
        (0..n)
            .map(|j| {
                (0..n).fold(Complex32::ZERO, |acc, m| {
                    let ang = TAU * ((m * j) % n) as f32 / n as f32;
                    acc + x[m] * Complex32::from_angle(ang)
                })
            })
            .collect()
    }

    #[test]
    fn stockham_matches_naive_dft() {
        for &n in &[4usize, 8, 16, 64] {
            let x: Vec<Complex32> = (0..n)
                .map(|i| {
                    let (a, b) = gaussian_pair(7, i as i32, n as i32);
                    Complex32::new(a, b)
                })
                .collect();
            let expected = naive_inverse_dft(&x);
            let mut got = x.clone();
            let mut scratch = vec![Complex32::ZERO; n];
            inverse_fft_stockham(&mut got, &mut scratch);
            for (g, e) in got.iter().zip(&expected) {
                assert!((g.re - e.re).abs() < 1e-3 && (g.im - e.im).abs() < 1e-3, "n={n}: {g:?} vs {e:?}");
            }
        }
    }

    #[test]
    fn dispersion_reaches_deep_and_shallow_limits() {
        let g = STANDARD_GRAVITY;
        // Deep water: ω² = g k.
        let (w, _) = dispersion(0.5, 1000.0, g);
        assert!((w * w - g * 0.5).abs() < 1e-3);
        // Shallow water: ω ≈ k √(g h), wave speed independent of k.
        let (w, dw) = dispersion(0.01, 1.0, g);
        let c = (g * 1.0f32).sqrt();
        assert!((w / 0.01 - c).abs() / c < 1e-3);
        assert!((dw - c).abs() / c < 1e-3);
    }

    #[test]
    fn spreading_integrates_to_one() {
        for &s in &[1.0f32, 6.0, 12.0] {
            let norm = spreading_normalization(s);
            let steps = 4096;
            let d = TAU / steps as f32;
            let total: f32 = (0..steps).map(|i| norm * spreading_unnormalized(-PI + (i as f32 + 0.5) * d, s) * d).sum();
            assert!((total - 1.0).abs() < 1e-3, "s={s}: {total}");
        }
    }

    #[test]
    fn spatial_fields_are_real_with_zero_mean() {
        let cascade = OceanCascade::new(&OceanSpectrumParams::default(), 64, 120.0, 0.0, f32::INFINITY).unwrap();
        // Packing two fields per transform only works if each field is real on its own.
        let mut h = cascade.spectrum_at(3.7);
        inverse_fft_2d(&mut h, 64);
        let max_im = h.iter().map(|c| c.im.abs()).fold(0.0f32, f32::max);
        let max_re = h.iter().map(|c| c.re.abs()).fold(0.0f32, f32::max);
        assert!(max_re > 0.01, "the sea should not be flat");
        assert!(max_im < 1e-4 * max_re.max(1.0), "height must be real, got imag {max_im}");
        let fields = cascade.evaluate(3.7);
        assert!(fields.mean_height().abs() < 1e-4);
    }

    #[test]
    fn parseval_height_variance_matches_spectrum_energy() {
        let cascade = OceanCascade::new(&OceanSpectrumParams::default(), 128, 200.0, 0.0, f32::INFINITY).unwrap();
        for &t in &[0.0f32, 1.0, 17.5] {
            let spatial = cascade.evaluate(t).height_variance();
            let spectral: f32 = cascade.spectrum_at(t).iter().map(|c| c.norm_sqr()).sum();
            assert!((spatial - spectral).abs() / spectral < 1e-3, "t={t}: {spatial} vs {spectral}");
        }
    }

    #[test]
    fn significant_wave_height_tracks_jonswap_fetch_law() {
        // Fetch-limited JONSWAP growth: g Hs / U² = 1.6e-3 (g F / U²)^0.5.
        // Short fetch keeps the peak well inside the largest cascade.
        let params = OceanSpectrumParams { wind_speed: 10.0, fetch: 20_000.0, ..OceanSpectrumParams::default() };
        let ocean = OceanSurface::three_cascades(params, 256).unwrap();
        let g = params.gravity;
        let u2 = params.wind_speed * params.wind_speed;
        let expected = 1.6e-3 * (g * params.fetch / u2).sqrt() * u2 / g;
        let hs = ocean.significant_wave_height();
        assert!((hs - expected).abs() / expected < 0.25, "Hs {hs} m vs fetch law {expected} m");
    }

    #[test]
    fn cascades_split_the_band_without_overlap() {
        let ocean = OceanSurface::three_cascades(OceanSpectrumParams::default(), 64).unwrap();
        let bands: Vec<(f32, f32)> = ocean
            .cascades
            .iter()
            .map(|c| {
                let ks = c.k_info().iter().filter(|i| i[3] > 0.0).map(|i| 1.0 / i[3]);
                ks.fold((f32::INFINITY, 0.0f32), |(lo, hi), k| (lo.min(k), hi.max(k)))
            })
            .collect();
        for w in bands.windows(2) {
            assert!(w[0].1 < w[1].0, "bands overlap: {bands:?}");
        }
    }

    #[test]
    fn same_seed_same_sea_and_waves_move() {
        let p = OceanSpectrumParams::default();
        let a = OceanCascade::new(&p, 32, 80.0, 0.0, f32::INFINITY).unwrap().evaluate(2.0);
        let b = OceanCascade::new(&p, 32, 80.0, 0.0, f32::INFINITY).unwrap().evaluate(2.0);
        assert_eq!(a, b);
        let c = OceanCascade::new(&p, 32, 80.0, 0.0, f32::INFINITY).unwrap().evaluate(2.5);
        assert_ne!(a.displacement, c.displacement);
    }

    #[test]
    fn gale_folds_crests_into_foam_and_calm_does_not() {
        let foam_fraction = |p: OceanSpectrumParams| {
            let f = OceanCascade::new(&p, 256, 250.0, 0.0, f32::INFINITY).unwrap().evaluate(5.0);
            let foamy = (0..f.jacobian.len()).filter(|&i| f.foam(i, DEFAULT_FOAM_THRESHOLD) > 0.0).count();
            foamy as f32 / f.jacobian.len() as f32
        };
        let gale = foam_fraction(OceanSpectrumParams::gale());
        let moderate = foam_fraction(OceanSpectrumParams::moderate_breeze());
        let calm = foam_fraction(OceanSpectrumParams::calm());
        assert!((0.01..0.15).contains(&gale), "gale whitecap cover {gale}");
        assert!(moderate < gale * 0.1, "moderate {moderate} vs gale {gale}");
        assert_eq!(calm, 0.0);
    }

    #[test]
    fn choppy_displacement_sharpens_crests_not_troughs() {
        let f = OceanCascade::new(&OceanSpectrumParams::gale(), 128, 120.0, 0.0, f32::INFINITY).unwrap().evaluate(3.0);
        let folded: Vec<f32> = (0..f.jacobian.len())
            .filter(|&i| f.foam(i, DEFAULT_FOAM_THRESHOLD) > 0.0)
            .map(|i| f.displacement[i][1])
            .collect();
        assert!(!folded.is_empty());
        let mean_folded = folded.iter().sum::<f32>() / folded.len() as f32;
        let rms = f.height_variance().sqrt();
        assert!(mean_folded > 0.5 * rms, "foam should sit on crests: mean height {mean_folded} m, rms {rms} m");
    }

    #[test]
    fn mesh_and_sampling_are_consistent() {
        let f = OceanCascade::new(&OceanSpectrumParams::default(), 16, 32.0, 0.0, f32::INFINITY).unwrap().evaluate(1.0);
        let mesh = f.to_mesh(0.3);
        assert_eq!(mesh.vertices.len(), 256);
        assert_eq!(mesh.indices.len(), 15 * 15 * 6);
        // Sampling exactly on a grid node returns that node; the patch tiles periodically.
        let s = f.sample_displacement(2.0 * 2.0, 3.0 * 2.0);
        assert_eq!(s, f.displacement[3 * 16 + 2]);
        let wrapped = f.sample_displacement(2.0 * 2.0 + 32.0, 3.0 * 2.0 - 64.0);
        for i in 0..3 {
            assert!((wrapped[i] - s[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn rejects_bad_inputs() {
        let p = OceanSpectrumParams::default();
        assert_eq!(OceanCascade::new(&p, 100, 10.0, 0.0, 1.0).unwrap_err(), OceanError::InvalidResolution(100));
        assert!(matches!(OceanCascade::new(&p, 64, -1.0, 0.0, 1.0), Err(OceanError::InvalidPatchSize(_))));
        let bad = OceanSpectrumParams { wind_speed: f32::NAN, ..p };
        assert_eq!(OceanCascade::new(&bad, 64, 10.0, 0.0, 1.0).unwrap_err(), OceanError::InvalidParameter("wind_speed"));
    }
}
