// SPDX-License-Identifier: MPL-2.0

use std::cmp::Ordering;

use bevy_math::{DVec3, Quat, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::causal_field::GaussianKernel3;

use super::AtmosphereState;
use crate::rays_house::backend::{MAX_DISPATCH_WORKGROUPS_PER_AXIS, compute_2d_dispatch_dims};

/// Maximum rays fitting in a 2D `@workgroup_size(64, 1, 1)` dispatch without
/// exceeding `65,535` workgroups per axis or wrapping `u32` flattened indices.
const MAX_AIR_DISPATCH_RAYS: u32 =
    ((u32::MAX / 64) / MAX_DISPATCH_WORKGROUPS_PER_AXIS) * MAX_DISPATCH_WORKGROUPS_PER_AXIS * 64;

/// Support radius in standard deviations used for sparse ray-ellipsoid culling and exact
/// `t_max` opaque clipping, matching [`GaussianKernel3::weight_within_three_sigma`].
pub const GAUSSIAN_AIR_SUPPORT_SIGMA: f32 = 3.0;

/// Maximum Henyey–Greenstein anisotropy magnitude `|g|` allowed to prevent the scattering
/// singularity `(1 + g² - 2g cos θ) → 0` at `g = ±1`.
pub const MAX_HG_ANISOTROPY: f32 = 0.99;

/// Maximum number of intersecting packets sorted front-to-back per ray on the stack without
/// heap allocation.
pub const MAX_SORTED_HITS_PER_RAY: usize = 256;

/// Fixed per-thread sorted hit window inside [`GAUSSIAN_AIR_WGSL`] (multi-round cursor folds
/// arbitrary overlap counts front-to-back with low register pressure).
pub const GAUSSIAN_AIR_WGSL_MAX_SORTED_HITS: usize = 32;

const SUPPORT_RADIUS_SQ: f32 = GAUSSIAN_AIR_SUPPORT_SIGMA * GAUSSIAN_AIR_SUPPORT_SIGMA;
const INV_FOUR_PI: f32 = 0.25 * std::f32::consts::FRAC_1_PI;
const SQRT_PI_OVER_2: f32 = 1.253_314_1;
const TRANSMITTANCE_CUTOFF: f32 = 1e-5;
/// Finite ceiling for optical depth so overflowed ultra-dense media clamp cleanly to exact zero
/// transmittance (`exp(-88) ≈ 6e-39`) instead of turning transparent via `inf` rejection.
const MAX_OPTICAL_DEPTH: f32 = 88.0;

/// Camera-independent wind and diagonal nonnegative diffusivity for one Gaussian packet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianAirForcing {
    /// Resolved velocity in world m/s.
    pub wind_mps: Vec3,
    /// Diffusion coefficients in m²/s along the packet's fixed principal axes.
    pub diffusion_axes_m2_s: Vec3,
}

impl GaussianAirForcing {
    /// Broad near-surface weather wind. A caller with a local wind field can supply its resolved
    /// world velocity directly. Diffusivity is a separately calibrated physical input.
    #[must_use]
    pub fn from_surface_weather(state: &AtmosphereState, diffusion_axes_m2_s: Vec3) -> Self {
        Self {
            wind_mps: Vec3::from_array(state.precipitation.wind_drift_mps),
            diffusion_axes_m2_s,
        }
    }
}

/// Finite straight-segment optics of one transported packet. Scene geometry should clip the
/// queried segment at its first opaque hit before evaluating these optical quantities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianAirOptics {
    pub column_mass_kg_m2: f64,
    pub optical_depth: f64,
    pub transmittance: f64,
}

/// Opt-in unbounded-domain transport reference for one spray or mist packet. Wind translates
/// the mean and per-axis diffusivity increases covariance by `2 D Δt`. The packet tracks a
/// fixed mass over its full support. Solid boundaries, deposition, turbulence feedback, and
/// changing diffusion axes belong to a coupled transport solver.
#[derive(Clone, Debug)]
pub struct GaussianAirTransport {
    center_m: DVec3,
    variance_m2: DVec3,
    orientation: Quat,
    mass_kg: f64,
    fixed_step_s: f64,
    tick: u64,
    kernel: GaussianKernel3,
    peak_density_kg_m3: f64,
}

fn metric_kernel(
    center_m: DVec3,
    variance_m2: DVec3,
    orientation: Quat,
    mass_kg: f64,
) -> Option<(GaussianKernel3, f64)> {
    let sigma_m = DVec3::from_array(variance_m2.to_array().map(f64::sqrt)).as_vec3();
    let kernel = GaussianKernel3::new(center_m.as_vec3(), sigma_m, orientation)?;
    let sigma = sigma_m.as_dvec3();
    // Match normalization to the exact metric scales accepted by the shared kernel.
    let volume_m3 = std::f64::consts::TAU.powf(1.5) * sigma.x * sigma.y * sigma.z;
    let peak = mass_kg / volume_m3;
    peak.is_finite().then_some((kernel, peak))
}

impl GaussianAirTransport {
    /// Start a fixed-step packet, with positive metric standard deviations and a unit orientation.
    #[must_use]
    pub fn new(
        center_m: Vec3,
        sigma_m: Vec3,
        orientation: Quat,
        mass_kg: f64,
        fixed_step_s: f64,
    ) -> Option<Self> {
        if !sigma_m.is_finite()
            || sigma_m.min_element() <= 0.0
            || !mass_kg.is_finite()
            || mass_kg < 0.0
            || !(0.0 < fixed_step_s && fixed_step_s <= 1.0)
        {
            return None;
        }
        let center_m = center_m.as_dvec3();
        let sigma = sigma_m.as_dvec3();
        let variance_m2 = sigma * sigma;
        let (kernel, peak_density_kg_m3) =
            metric_kernel(center_m, variance_m2, orientation, mass_kg)?;
        Some(Self {
            center_m,
            variance_m2,
            orientation,
            mass_kg,
            fixed_step_s,
            tick: 0,
            kernel,
            peak_density_kg_m3,
        })
    }

    /// Advance one fixed step with a resolved wind and a diagonal positive-semidefinite diffusion
    /// tensor in packet axes. Invalid forcing or an unrepresentable packet leaves state intact.
    #[must_use]
    pub fn advance(&mut self, forcing: GaussianAirForcing) -> Option<u64> {
        if !forcing.wind_mps.is_finite()
            || !forcing.diffusion_axes_m2_s.is_finite()
            || forcing.diffusion_axes_m2_s.min_element() < 0.0
        {
            return None;
        }
        let next_tick = self.tick.checked_add(1)?;
        let center_m = self.center_m + forcing.wind_mps.as_dvec3() * self.fixed_step_s;
        let variance_m2 =
            self.variance_m2 + forcing.diffusion_axes_m2_s.as_dvec3() * (2.0 * self.fixed_step_s);
        let (kernel, peak_density_kg_m3) =
            metric_kernel(center_m, variance_m2, self.orientation, self.mass_kg)?;
        self.center_m = center_m;
        self.variance_m2 = variance_m2;
        self.tick = next_tick;
        self.kernel = kernel;
        self.peak_density_kg_m3 = peak_density_kg_m3;
        Some(next_tick)
    }

    #[must_use]
    pub fn center_m(&self) -> DVec3 {
        self.center_m
    }

    /// Diagonal moment entries in the packet's fixed principal frame, in m².
    #[must_use]
    pub fn variance_axes_m2(&self) -> DVec3 {
        self.variance_m2
    }

    #[must_use]
    pub fn mass_kg(&self) -> f64 {
        self.mass_kg
    }

    #[must_use]
    pub fn orientation(&self) -> Quat {
        self.orientation
    }

    #[must_use]
    pub fn sigma_m(&self) -> Vec3 {
        DVec3::from_array(self.variance_m2.to_array().map(f64::sqrt)).as_vec3()
    }

    #[must_use]
    pub fn peak_density_kg_m3(&self) -> f64 {
        self.peak_density_kg_m3
    }

    #[must_use]
    pub fn density_kg_m3(&self, position_m: Vec3) -> Option<f64> {
        let (relative_density, _) = self.kernel.value_and_gradient(position_m)?;
        Some(relative_density * self.peak_density_kg_m3)
    }

    /// Apply Beer–Lambert with independently calibrated mass extinction in m²/kg. The finite
    /// segment integrates the full Gaussian density and never renormalizes mass to the camera.
    #[must_use]
    pub fn sample_segment(
        &self,
        start_m: Vec3,
        end_m: Vec3,
        mass_extinction_m2_kg: f64,
    ) -> Option<GaussianAirOptics> {
        if !mass_extinction_m2_kg.is_finite() || mass_extinction_m2_kg < 0.0 {
            return None;
        }
        let column_mass_kg_m2 =
            self.kernel.segment_integral(start_m, end_m)? * self.peak_density_kg_m3;
        let optical_depth = column_mass_kg_m2 * mass_extinction_m2_kg;
        optical_depth.is_finite().then(|| GaussianAirOptics {
            column_mass_kg_m2,
            optical_depth,
            transmittance: (-optical_depth).exp().clamp(0.0, 1.0),
        })
    }
}

/// GPU-ready 64-byte (`4 × vec4<f32>`) analytic Gaussian air packet for sparse haze, alpine
/// powder mist, and candlelit indoor dust beams.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GaussianAirPacketGpu {
    /// `xyz = world-space center (m)`, `w = peak extinction coefficient σ_t (1/m, >= 0)`.
    pub center_extinction: [f32; 4],
    /// `xyz = reciprocal metric standard deviations 1 / σ_m (1/m, > 0)`,
    /// `w = Henyey–Greenstein anisotropy g ∈ [-0.99, 0.99]`.
    pub inv_sigma_anisotropy: [f32; 4],
    /// Unit quaternion `[x, y, z, w]` rotating packet principal axes into world space.
    pub orientation_xyzw: [f32; 4],
    /// `xyz = linear RGB single-scattering albedo (>= 0)`,
    /// `w = packet mass in kg (preserved for transport/diagnostics round-trip)`.
    pub scatter_albedo_mass: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GaussianAirPacketGpu>() == 64);
const _: () = assert!(std::mem::align_of::<GaussianAirPacketGpu>() == 4);

#[inline]
fn sanitize_nonneg_f32(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { 0.0 }
}

#[inline]
fn sanitize_hg_anisotropy(g: f32) -> f32 {
    if g.is_finite() {
        g.clamp(-MAX_HG_ANISOTROPY, MAX_HG_ANISOTROPY)
    } else {
        0.0
    }
}

#[inline]
fn normalize_vec3_checked(v: [f32; 3]) -> Option<Vec3> {
    let vec = Vec3::from_array(v);
    if !vec.is_finite() {
        return None;
    }
    let len_sq = vec.length_squared();
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return None;
    }
    Some(vec * (1.0 / len_sq.sqrt()))
}

#[inline]
fn normalize_quat_checked(q: [f32; 4]) -> Option<Quat> {
    let quat = Quat::from_xyzw(q[0], q[1], q[2], q[3]);
    if !quat.is_finite() {
        return None;
    }
    let len_sq = quat.length_squared();
    if !len_sq.is_finite() || len_sq <= 1e-8 {
        return None;
    }
    Some(quat.normalize())
}

/// Henyey–Greenstein single-scattering phase function `p_HG(cos θ, g)`.
///
/// `cos_theta = dot(ray_dir, to_light)`: `+1.0` is backlit forward scattering (looking toward
/// the sun or candle through mist/dust), `-1.0` is front-lit backward scattering. `g` is clamped
/// to `[-MAX_HG_ANISOTROPY, MAX_HG_ANISOTROPY]` and non-finite inputs fall back cleanly.
#[must_use]
pub fn henyey_greenstein_phase(cos_theta: f32, anisotropy_g: f32) -> f32 {
    let g = sanitize_hg_anisotropy(anisotropy_g);
    let mu = if cos_theta.is_finite() {
        cos_theta.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let g2 = g * g;
    let denom = (1.0 + g2 - 2.0 * g * mu).max(1e-6);
    let phase = (1.0 - g2) * INV_FOUR_PI / (denom * denom.sqrt());
    sanitize_nonneg_f32(phase)
}

/// Abramowitz & Stegun 7.1.26 rational approximation for `erfc(x)` (`x >= 0`, max error `< 1.5e-7`).
#[inline]
fn erfc_pos_f32(x: f32) -> f32 {
    let x = x.max(0.0);
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    (poly * (-x * x).exp()).clamp(0.0, 1.0)
}

/// Cancellation-free `erf(hi) - erf(lo)` for `lo <= hi`.
#[inline]
fn erf_diff_f32(lo: f32, hi: f32) -> f32 {
    if lo >= 0.0 {
        (erfc_pos_f32(lo) - erfc_pos_f32(hi)).max(0.0)
    } else if hi <= 0.0 {
        (erfc_pos_f32(-hi) - erfc_pos_f32(-lo)).max(0.0)
    } else {
        ((1.0 - erfc_pos_f32(hi)) + (1.0 - erfc_pos_f32(-lo))).max(0.0)
    }
}

impl GaussianAirPacketGpu {
    /// Pack a validated [`GaussianAirTransport`] snapshot into a 64-byte GPU record.
    #[must_use]
    pub fn from_transport(
        packet: &GaussianAirTransport,
        mass_extinction_m2_kg: f64,
        hg_anisotropy: f32,
        scatter_albedo_rgb: [f32; 3],
    ) -> Option<Self> {
        if !mass_extinction_m2_kg.is_finite() || mass_extinction_m2_kg < 0.0 {
            return None;
        }
        let center = packet.center_m().as_vec3();
        let sigma = packet.sigma_m();
        let orientation = packet.orientation();
        let q = normalize_quat_checked([
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w,
        ])?;
        let peak_extinction = (packet.peak_density_kg_m3() * mass_extinction_m2_kg) as f32;
        let mass_kg = packet.mass_kg() as f32;
        if !center.is_finite()
            || !sigma.is_finite()
            || sigma.min_element() <= 0.0
            || !peak_extinction.is_finite()
            || !mass_kg.is_finite()
        {
            return None;
        }
        let inv_sigma = Vec3::ONE / sigma;
        if !inv_sigma.is_finite() || inv_sigma.min_element() <= 0.0 {
            return None;
        }
        Some(Self {
            center_extinction: [center.x, center.y, center.z, peak_extinction.max(0.0)],
            inv_sigma_anisotropy: [
                inv_sigma.x,
                inv_sigma.y,
                inv_sigma.z,
                sanitize_hg_anisotropy(hg_anisotropy),
            ],
            orientation_xyzw: [q.x, q.y, q.z, q.w],
            scatter_albedo_mass: [
                sanitize_nonneg_f32(scatter_albedo_rgb[0]),
                sanitize_nonneg_f32(scatter_albedo_rgb[1]),
                sanitize_nonneg_f32(scatter_albedo_rgb[2]),
                mass_kg.max(0.0),
            ],
        })
    }

    #[must_use]
    pub fn center_m(&self) -> Vec3 {
        Vec3::new(
            self.center_extinction[0],
            self.center_extinction[1],
            self.center_extinction[2],
        )
    }

    #[must_use]
    pub fn peak_extinction_per_m(&self) -> f32 {
        self.center_extinction[3]
    }

    #[must_use]
    pub fn sigma_m(&self) -> Vec3 {
        Vec3::new(
            1.0 / self.inv_sigma_anisotropy[0],
            1.0 / self.inv_sigma_anisotropy[1],
            1.0 / self.inv_sigma_anisotropy[2],
        )
    }

    #[must_use]
    pub fn hg_anisotropy(&self) -> f32 {
        self.inv_sigma_anisotropy[3]
    }

    #[must_use]
    pub fn orientation(&self) -> Quat {
        Quat::from_xyzw(
            self.orientation_xyzw[0],
            self.orientation_xyzw[1],
            self.orientation_xyzw[2],
            self.orientation_xyzw[3],
        )
    }

    #[must_use]
    pub fn scatter_albedo_rgb(&self) -> [f32; 3] {
        [
            self.scatter_albedo_mass[0],
            self.scatter_albedo_mass[1],
            self.scatter_albedo_mass[2],
        ]
    }

    #[must_use]
    pub fn mass_kg(&self) -> f32 {
        self.scatter_albedo_mass[3]
    }
}

/// Ray segment specification for [`eval_gaussian_air_ray_batch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianAirRay {
    /// Ray origin in world meters.
    pub origin_m: [f32; 3],
    /// Ray direction in world space (normalized internally; zero/non-finite skips the ray).
    pub direction: [f32; 3],
    /// First opaque hit distance in meters (`<= 0.0` or non-finite yields exact `T = 1, L = 0`).
    pub t_max_m: f32,
}

/// GPU-aligned 32-byte (`2 × vec4<f32>`) ray segment matching [`GAUSSIAN_AIR_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GaussianAirRayGpu {
    /// `xyz` = ray origin in world meters, `w` = first opaque hit distance `t_max_m`.
    pub origin_t_max: [f32; 4],
    /// `xyz` = ray direction (normalized in shader), `w` = reserved (`0.0`).
    pub direction_pad: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GaussianAirRayGpu>() == 32);
const _: () = assert!(std::mem::align_of::<GaussianAirRayGpu>() == 4);

impl GaussianAirRayGpu {
    /// Pack a [`GaussianAirRay`] for upload to [`GAUSSIAN_AIR_WGSL`].
    #[must_use]
    pub const fn from_ray(ray: GaussianAirRay) -> Self {
        Self {
            origin_t_max: [
                ray.origin_m[0],
                ray.origin_m[1],
                ray.origin_m[2],
                ray.t_max_m,
            ],
            direction_pad: [ray.direction[0], ray.direction[1], ray.direction[2], 0.0],
        }
    }
}

/// Directional single-scattering illumination driving [`eval_gaussian_air_ray_batch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianAirLight {
    /// Vector pointing toward the light source (normalized internally; zero/non-finite disables
    /// directional in-scattering while still attenuating transmittance and ambient fill).
    pub to_light: [f32; 3],
    /// Linear RGB radiance of the directional light (`>= 0.0`).
    pub radiance_rgb: [f32; 3],
    /// Linear RGB ambient/multiple-scattering fill radiance (`>= 0.0`, isotropic phase `1 / 4π`).
    pub ambient_rgb: [f32; 3],
}

/// GPU-aligned 64-byte uniform block (`3 × vec4<f32> + vec4<u32>`) for [`GAUSSIAN_AIR_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GaussianAirUniforms {
    /// `xyz` = normalized direction toward light, `w` = directional enabled (`1.0` or `0.0`).
    pub to_light_enabled: [f32; 4],
    /// `xyz` = sanitized linear RGB directional radiance, `w` = transmittance cutoff.
    pub light_radiance_cutoff: [f32; 4],
    /// `xyz` = ambient fill radiance pre-divided by `4π`, `w` = max optical depth clamp.
    pub ambient_fill_max_tau: [f32; 4],
    /// `x` = ray count, `y` = packet count, `z`/`w` = reserved.
    pub counts: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GaussianAirUniforms>() == 64);
const _: () = assert!(std::mem::align_of::<GaussianAirUniforms>() == 4);

impl GaussianAirUniforms {
    /// Pack [`GaussianAirLight`] and dispatch counts for [`GAUSSIAN_AIR_WGSL`].
    #[must_use]
    pub fn from_light(light: GaussianAirLight, ray_count: u32, packet_count: u32) -> Self {
        let (to_light, enabled) = match normalize_vec3_checked(light.to_light) {
            Some(v) => ([v.x, v.y, v.z], 1.0),
            None => ([0.0; 3], 0.0),
        };
        let light_rgb = light.radiance_rgb.map(sanitize_nonneg_f32);
        let ambient_fill = light
            .ambient_rgb
            .map(|v| sanitize_nonneg_f32(v) * INV_FOUR_PI);
        Self {
            to_light_enabled: [to_light[0], to_light[1], to_light[2], enabled],
            light_radiance_cutoff: [
                light_rgb[0],
                light_rgb[1],
                light_rgb[2],
                TRANSMITTANCE_CUTOFF,
            ],
            ambient_fill_max_tau: [
                ambient_fill[0],
                ambient_fill[1],
                ambient_fill[2],
                MAX_OPTICAL_DEPTH,
            ],
            counts: [ray_count, packet_count, 0, 0],
        }
    }
}

/// Telemetry counters returned by [`eval_gaussian_air_ray_batch`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GaussianAirBatchStats {
    pub rays_evaluated: usize,
    pub culled_pairs: usize,
    pub active_pairs: usize,
    /// Active hits beyond [`MAX_SORTED_HITS_PER_RAY`] folded without sorting to keep zero alloc.
    pub overflow_hits: usize,
}

#[derive(Clone, Copy)]
struct PacketHit {
    t_mid: f32,
    optical_depth: f32,
    packet_idx: u32,
}

impl PacketHit {
    const EMPTY: Self = Self {
        t_mid: 0.0,
        optical_depth: 0.0,
        packet_idx: 0,
    };
}

/// Intersect a unit-direction ray segment `[0, t_max]` against a packet's `3σ` support ellipsoid
/// and integrate its Gaussian optical depth analytically along the clipped interval `[t0, t1]`.
/// Returns `(t_mid, optical_depth)` if positive and finite, or `None` when culled/invalid.
#[inline]
fn clip_and_integrate_packet(
    packet: &GaussianAirPacketGpu,
    origin: Vec3,
    dir: Vec3,
    t_max: f32,
) -> Option<(f32, f32)> {
    let peak_extinction = packet.center_extinction[3];
    if !peak_extinction.is_finite() || peak_extinction <= 0.0 {
        return None;
    }
    let center = Vec3::new(
        packet.center_extinction[0],
        packet.center_extinction[1],
        packet.center_extinction[2],
    );
    let inv_sigma = Vec3::new(
        packet.inv_sigma_anisotropy[0],
        packet.inv_sigma_anisotropy[1],
        packet.inv_sigma_anisotropy[2],
    );
    if !center.is_finite() || !inv_sigma.is_finite() || inv_sigma.min_element() <= 0.0 {
        return None;
    }
    let q = normalize_quat_checked(packet.orientation_xyzw)?;
    let q_conj = q.conjugate();
    let delta = origin - center;
    if !delta.is_finite() {
        return None;
    }
    let o_s = (q_conj * delta) * inv_sigma;
    let d_s = (q_conj * dir) * inv_sigma;
    if !o_s.is_finite() || !d_s.is_finite() {
        return None;
    }

    let a = d_s.length_squared();
    if !a.is_finite() {
        return None;
    }
    if a <= 1e-16 {
        let m_sq = o_s.length_squared();
        if !m_sq.is_finite() || m_sq >= SUPPORT_RADIUS_SQ {
            return None;
        }
        let atten = (-0.5 * m_sq).exp();
        if !atten.is_finite() || atten <= 0.0 {
            return None;
        }
        let optical_depth = (peak_extinction * t_max * atten).min(MAX_OPTICAL_DEPTH);
        return (optical_depth > 0.0).then_some((0.5 * t_max, optical_depth));
    }

    let t_closest = -o_s.dot(d_s) / a;
    if !t_closest.is_finite() {
        return None;
    }
    let closest = o_s + d_s * t_closest;
    let d_perp_sq = closest.length_squared();
    if !d_perp_sq.is_finite() || d_perp_sq >= SUPPORT_RADIUS_SQ {
        return None;
    }

    let half_chord = ((SUPPORT_RADIUS_SQ - d_perp_sq) / a).max(0.0).sqrt();
    let t0 = (t_closest - half_chord).max(0.0);
    let t1 = (t_closest + half_chord).min(t_max);
    if !(t1 > t0) {
        return None;
    }

    let length_m = t1 - t0;
    let d_s_len = a.sqrt();
    let span = length_m * d_s_len;
    let integral_m = if span < 1e-4 {
        let midpoint = o_s + d_s * (0.5 * (t0 + t1));
        length_m * (-0.5 * midpoint.length_squared()).exp()
    } else {
        let inv_d_s_len = 1.0 / d_s_len;
        let axial = (t0 - t_closest) * d_s_len;
        let lo = axial * std::f32::consts::FRAC_1_SQRT_2;
        let hi = (axial + span) * std::f32::consts::FRAC_1_SQRT_2;
        inv_d_s_len * SQRT_PI_OVER_2 * (-0.5 * d_perp_sq).exp() * erf_diff_f32(lo, hi)
    };
    let clamped_integral = integral_m.clamp(0.0, length_m);
    if !clamped_integral.is_finite() || clamped_integral <= 0.0 {
        return None;
    }
    let optical_depth = (peak_extinction * clamped_integral).min(MAX_OPTICAL_DEPTH);
    (optical_depth > 0.0).then_some((t0 + 0.5 * length_m, optical_depth))
}

#[inline]
fn accumulate_packet_radiance(
    packet: &GaussianAirPacketGpu,
    optical_depth: f32,
    ray_dir: Vec3,
    to_light: Option<Vec3>,
    light_rgb: [f32; 3],
    ambient_fill_rgb: [f32; 3],
    trans: &mut [f32; 3],
    inscatter: &mut [f32; 3],
) {
    let t_seg = if optical_depth >= MAX_OPTICAL_DEPTH {
        0.0
    } else {
        (-optical_depth).exp().clamp(0.0, 1.0)
    };
    let one_minus_t = (1.0 - t_seg).clamp(0.0, 1.0);
    let phase = match to_light {
        Some(l) => henyey_greenstein_phase(ray_dir.dot(l), packet.inv_sigma_anisotropy[3]),
        None => 0.0,
    };
    for c in 0..3 {
        let albedo = sanitize_nonneg_f32(packet.scatter_albedo_mass[c]);
        let incident = light_rgb[c] * phase + ambient_fill_rgb[c];
        let contrib = trans[c] * one_minus_t * albedo * incident;
        if contrib.is_finite() && contrib > 0.0 {
            inscatter[c] += contrib;
        }
        trans[c] = (trans[c] * t_seg).clamp(0.0, 1.0);
    }
}

#[inline]
fn trans_below_cutoff(trans: [f32; 3]) -> bool {
    trans[0] <= TRANSMITTANCE_CUTOFF
        && trans[1] <= TRANSMITTANCE_CUTOFF
        && trans[2] <= TRANSMITTANCE_CUTOFF
}

/// Deterministic, input-permutation-invariant tie-breaker on physical packet fields used only
/// when two hits share bit-identical `t_mid` and `optical_depth`.
#[inline]
fn compare_packet_fields(a: &GaussianAirPacketGpu, b: &GaussianAirPacketGpu) -> Ordering {
    macro_rules! cmp_slice {
        ($sa:expr, $sb:expr) => {
            for i in 0..$sa.len() {
                let ord = $sa[i].total_cmp(&$sb[i]);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
        };
    }
    cmp_slice!(a.center_extinction, b.center_extinction);
    cmp_slice!(a.inv_sigma_anisotropy, b.inv_sigma_anisotropy);
    cmp_slice!(a.orientation_xyzw, b.orientation_xyzw);
    cmp_slice!(a.scatter_albedo_mass, b.scatter_albedo_mass);
    Ordering::Equal
}

#[inline]
fn cmp_hit_order(a: PacketHit, b: PacketHit, packets: &[GaussianAirPacketGpu]) -> Ordering {
    a.t_mid
        .total_cmp(&b.t_mid)
        .then_with(|| a.optical_depth.total_cmp(&b.optical_depth))
        .then_with(|| {
            compare_packet_fields(
                &packets[a.packet_idx as usize],
                &packets[b.packet_idx as usize],
            )
        })
}

#[inline]
fn sift_down_max(hits: &mut [PacketHit], mut idx: usize, packets: &[GaussianAirPacketGpu]) {
    let len = hits.len();
    loop {
        let left = 2 * idx + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let mut largest = left;
        if right < len && cmp_hit_order(hits[right], hits[left], packets) == Ordering::Greater {
            largest = right;
        }
        if cmp_hit_order(hits[largest], hits[idx], packets) == Ordering::Greater {
            hits.swap(idx, largest);
            idx = largest;
        } else {
            break;
        }
    }
}

#[inline]
fn heapify_max(hits: &mut [PacketHit], packets: &[GaussianAirPacketGpu]) {
    let mut i = hits.len() / 2;
    while i > 0 {
        i -= 1;
        sift_down_max(hits, i, packets);
    }
}

/// Depth-peel evicted hits beyond the nearest [`MAX_SORTED_HITS_PER_RAY`] without heap allocation.
/// Round 2 skips every Round-1 kept index via binary search so non-evicted hits are never
/// re-evaluated by `clip_and_integrate_packet`. Subsequent rounds advance a permutation-invariant
/// cursor if residual transmittance still exceeds [`TRANSMITTANCE_CUTOFF`].
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fold_overflow_packets(
    packets: &[GaussianAirPacketGpu],
    origin: Vec3,
    dir: Vec3,
    t_max: f32,
    to_light: Option<Vec3>,
    light_rgb: [f32; 3],
    ambient_fill_rgb: [f32; 3],
    hits: &mut [PacketHit; MAX_SORTED_HITS_PER_RAY],
    first_round_count: usize,
    mut remaining_overflow: usize,
    trans: &mut [f32; 3],
    inscatter: &mut [f32; 3],
) {
    let mut prev_cursor = hits[first_round_count - 1];
    let mut prev_cursor_consumed_eq = hits[..first_round_count]
        .iter()
        .rev()
        .take_while(|h| cmp_hit_order(**h, prev_cursor, packets) == Ordering::Equal)
        .count();

    let mut round1_kept = [0u32; MAX_SORTED_HITS_PER_RAY];
    for (slot, hit) in round1_kept[..first_round_count]
        .iter_mut()
        .zip(&hits[..first_round_count])
    {
        *slot = hit.packet_idx;
    }
    round1_kept[..first_round_count].sort_unstable();

    let mut round = 1usize;
    while remaining_overflow > 0 && !trans_below_cutoff(*trans) {
        let mut next_count = 0usize;
        let mut next_heapified = false;
        let mut next_overflow = 0usize;
        let mut skipped_eq = 0usize;

        for (packet_idx, packet) in packets.iter().enumerate() {
            let Ok(packet_idx_u32) = u32::try_from(packet_idx) else {
                unreachable!("checked packets.len() <= u32::MAX as usize");
            };
            if round == 1
                && round1_kept[..first_round_count]
                    .binary_search(&packet_idx_u32)
                    .is_ok()
            {
                continue;
            }
            let Some((t_mid, optical_depth)) =
                clip_and_integrate_packet(packet, origin, dir, t_max)
            else {
                continue;
            };
            let candidate = PacketHit {
                t_mid,
                optical_depth,
                packet_idx: packet_idx_u32,
            };
            if round > 1 {
                match cmp_hit_order(candidate, prev_cursor, packets) {
                    Ordering::Less => continue,
                    Ordering::Equal => {
                        if skipped_eq < prev_cursor_consumed_eq {
                            skipped_eq += 1;
                            continue;
                        }
                    }
                    Ordering::Greater => {}
                }
            }
            if next_count < MAX_SORTED_HITS_PER_RAY {
                hits[next_count] = candidate;
                next_count += 1;
            } else {
                if !next_heapified {
                    heapify_max(hits, packets);
                    next_heapified = true;
                }
                next_overflow += 1;
                if cmp_hit_order(candidate, hits[0], packets) == Ordering::Less {
                    hits[0] = candidate;
                    sift_down_max(hits, 0, packets);
                }
            }
        }

        if next_count == 0 {
            break;
        }
        if next_count > 1 {
            hits[..next_count].sort_unstable_by(|a, b| cmp_hit_order(*a, *b, packets));
        }
        for hit in &hits[..next_count] {
            accumulate_packet_radiance(
                &packets[hit.packet_idx as usize],
                hit.optical_depth,
                dir,
                to_light,
                light_rgb,
                ambient_fill_rgb,
                trans,
                inscatter,
            );
            if trans_below_cutoff(*trans) {
                break;
            }
        }

        if next_overflow > 0 && !trans_below_cutoff(*trans) {
            let new_cursor = hits[next_count - 1];
            let new_eq = hits[..next_count]
                .iter()
                .rev()
                .take_while(|h| cmp_hit_order(**h, new_cursor, packets) == Ordering::Equal)
                .count();
            if cmp_hit_order(new_cursor, prev_cursor, packets) == Ordering::Equal {
                prev_cursor_consumed_eq += new_eq;
            } else {
                prev_cursor = new_cursor;
                prev_cursor_consumed_eq = new_eq;
            }
        }
        remaining_overflow = next_overflow;
        round += 1;
    }
}

/// Evaluate sparse wind-advected Gaussian air packets along a batch of ray segments with zero
/// heap allocation.
///
/// Writes linear RGB transmittance (strictly bounded in `[0.0, 1.0]`) and single-scattering
/// in-scatter radiance (finite, `>= 0.0`) into caller-provided slices. Packets completely behind
/// the camera (`t <= 0`) or past `ray.t_max_m` (opaque hit) are culled at their `3σ` ellipsoid
/// boundary and contribute exact `0.0` in-scatter and `1.0` transmittance.
///
/// Rays with zero/non-finite direction, non-finite origin, or non-positive/non-finite `t_max_m`
/// yield exact `transmittance = [1.0; 3]` and `inscatter = [0.0; 3]`.
pub fn eval_gaussian_air_ray_batch(
    packets: &[GaussianAirPacketGpu],
    rays: &[GaussianAirRay],
    light: GaussianAirLight,
    out_transmittance: &mut [[f32; 3]],
    out_inscatter: &mut [[f32; 3]],
) -> GaussianAirBatchStats {
    assert!(
        packets.len() <= u32::MAX as usize,
        "packet slice length {} exceeds u32::MAX",
        packets.len()
    );
    let ray_count = rays
        .len()
        .min(out_transmittance.len())
        .min(out_inscatter.len());
    let to_light = normalize_vec3_checked(light.to_light);
    let light_rgb = light.radiance_rgb.map(sanitize_nonneg_f32);
    let ambient_fill_rgb = light
        .ambient_rgb
        .map(|v| sanitize_nonneg_f32(v) * INV_FOUR_PI);

    let mut stats = GaussianAirBatchStats {
        rays_evaluated: ray_count,
        ..GaussianAirBatchStats::default()
    };
    let mut hits = [PacketHit::EMPTY; MAX_SORTED_HITS_PER_RAY];

    for ray_idx in 0..ray_count {
        let ray = rays[ray_idx];
        let origin = Vec3::from_array(ray.origin_m);
        let t_max = ray.t_max_m;
        let Some(dir) = normalize_vec3_checked(ray.direction) else {
            out_transmittance[ray_idx] = [1.0; 3];
            out_inscatter[ray_idx] = [0.0; 3];
            stats.culled_pairs += packets.len();
            continue;
        };
        if !origin.is_finite() || !t_max.is_finite() || t_max <= 0.0 || packets.is_empty() {
            out_transmittance[ray_idx] = [1.0; 3];
            out_inscatter[ray_idx] = [0.0; 3];
            stats.culled_pairs += packets.len();
            continue;
        }

        let mut hit_count = 0usize;
        let mut heapified = false;
        let mut round_overflow = 0usize;
        for (packet_idx, packet) in packets.iter().enumerate() {
            let Ok(packet_idx_u32) = u32::try_from(packet_idx) else {
                unreachable!("checked packets.len() <= u32::MAX as usize");
            };
            let Some((t_mid, optical_depth)) =
                clip_and_integrate_packet(packet, origin, dir, t_max)
            else {
                stats.culled_pairs += 1;
                continue;
            };
            stats.active_pairs += 1;
            let candidate = PacketHit {
                t_mid,
                optical_depth,
                packet_idx: packet_idx_u32,
            };
            if hit_count < MAX_SORTED_HITS_PER_RAY {
                hits[hit_count] = candidate;
                hit_count += 1;
            } else {
                if !heapified {
                    heapify_max(&mut hits, packets);
                    heapified = true;
                }
                round_overflow += 1;
                if cmp_hit_order(candidate, hits[0], packets) == Ordering::Less {
                    hits[0] = candidate;
                    sift_down_max(&mut hits, 0, packets);
                }
            }
        }
        stats.overflow_hits += round_overflow;

        if hit_count == 0 {
            out_transmittance[ray_idx] = [1.0; 3];
            out_inscatter[ray_idx] = [0.0; 3];
            continue;
        }

        // Front-to-back sort with zero heap allocation.
        if hit_count > 1 {
            hits[..hit_count].sort_unstable_by(|a, b| cmp_hit_order(*a, *b, packets));
        }

        let mut trans = [1.0_f32; 3];
        let mut inscatter = [0.0_f32; 3];
        for hit in &hits[..hit_count] {
            accumulate_packet_radiance(
                &packets[hit.packet_idx as usize],
                hit.optical_depth,
                dir,
                to_light,
                light_rgb,
                ambient_fill_rgb,
                &mut trans,
                &mut inscatter,
            );
            if trans_below_cutoff(trans) {
                break;
            }
        }

        if round_overflow > 0 && !trans_below_cutoff(trans) {
            fold_overflow_packets(
                packets,
                origin,
                dir,
                t_max,
                to_light,
                light_rgb,
                ambient_fill_rgb,
                &mut hits,
                hit_count,
                round_overflow,
                &mut trans,
                &mut inscatter,
            );
        }

        for c in 0..3 {
            trans[c] = if trans[c].is_finite() {
                trans[c].clamp(0.0, 1.0)
            } else {
                1.0
            };
            inscatter[c] = sanitize_nonneg_f32(inscatter[c]);
        }
        out_transmittance[ray_idx] = trans;
        out_inscatter[ray_idx] = inscatter;
    }

    stats
}

/// Zero-readback WGSL compute shader evaluating sparse wind-advected [`GaussianAirPacketGpu`]
/// volumes along [`GaussianAirRayGpu`] segments with exact A&S 7.1.26 `erfc` integration,
/// Henyey–Greenstein single scattering, and permutation-invariant front-to-back ordering.
/// Maximum storage buffers bound by any shader stage in `gaussian_air` (WebGPU core limit is 8).
pub const GAUSSIAN_AIR_MAX_STORAGE_BUFFERS_PER_STAGE: u32 = 4;

const _: () = assert!(GAUSSIAN_AIR_MAX_STORAGE_BUFFERS_PER_STAGE <= 8);

pub const GAUSSIAN_AIR_WGSL: &str = r#"
// Foreplay GaussianAir — Zero-Readback Compute Shader (MPL-2.0)

const SUPPORT_SIGMA: f32 = 3.0;
const SUPPORT_RADIUS_SQ: f32 = 9.0;
const MAX_HG_ANISOTROPY: f32 = 0.99;
const INV_FOUR_PI: f32 = 0.0795774715;
const SQRT_PI_OVER_2: f32 = 1.2533141;
const FRAC_1_SQRT_2: f32 = 0.70710678;
const MAX_SORTED_HITS: u32 = 32u;

struct GaussianAirPacketGpu {
    center_extinction: vec4<f32>,
    inv_sigma_anisotropy: vec4<f32>,
    orientation_xyzw: vec4<f32>,
    scatter_albedo_mass: vec4<f32>,
};

struct GaussianAirRayGpu {
    origin_t_max: vec4<f32>,
    direction_pad: vec4<f32>,
};

struct GaussianAirUniforms {
    to_light_enabled: vec4<f32>,
    light_radiance_cutoff: vec4<f32>,
    ambient_fill_max_tau: vec4<f32>,
    counts: vec4<u32>,
};

struct PacketHit {
    t_mid: f32,
    optical_depth: f32,
    packet_idx: u32,
};

struct ClipResult {
    valid: u32,
    t_mid: f32,
    optical_depth: f32,
    pad: f32,
};

@group(0) @binding(0) var<uniform> u: GaussianAirUniforms;
@group(0) @binding(1) var<storage, read> packets: array<GaussianAirPacketGpu>;
@group(0) @binding(2) var<storage, read> rays: array<GaussianAirRayGpu>;
@group(0) @binding(3) var<storage, read_write> out_transmittance: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_inscatter: array<vec4<f32>>;

fn is_finite_f32(x: f32) -> bool {
    return (x == x) && (abs(x) <= 3.402823e38);
}

fn is_finite_vec3(v: vec3<f32>) -> bool {
    return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z);
}

fn sanitize_nonneg_f32(v: f32) -> f32 {
    return select(0.0, v, is_finite_f32(v) && v > 0.0);
}

fn sanitize_hg_anisotropy(g: f32) -> f32 {
    if (!is_finite_f32(g)) {
        return 0.0;
    }
    return clamp(g, -MAX_HG_ANISOTROPY, MAX_HG_ANISOTROPY);
}

fn quat_conj_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qv = -q.xyz;
    let t = 2.0 * cross(qv, v);
    return v + q.w * t + cross(qv, t);
}

fn henyey_greenstein_phase(cos_theta: f32, anisotropy_g: f32) -> f32 {
    let g = sanitize_hg_anisotropy(anisotropy_g);
    let mu = select(0.0, clamp(cos_theta, -1.0, 1.0), is_finite_f32(cos_theta));
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * mu, 1e-6);
    let phase = (1.0 - g2) * INV_FOUR_PI / (denom * sqrt(denom));
    return sanitize_nonneg_f32(phase);
}

fn erfc_pos_f32(x_in: f32) -> f32 {
    let x = max(x_in, 0.0);
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t * (0.254829592
        + t * (-0.284496736
        + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return clamp(poly * exp(-x * x), 0.0, 1.0);
}

fn erf_diff_f32(lo: f32, hi: f32) -> f32 {
    if (lo >= 0.0) {
        return max(erfc_pos_f32(lo) - erfc_pos_f32(hi), 0.0);
    }
    if (hi <= 0.0) {
        return max(erfc_pos_f32(-hi) - erfc_pos_f32(-lo), 0.0);
    }
    return max((1.0 - erfc_pos_f32(hi)) + (1.0 - erfc_pos_f32(-lo)), 0.0);
}

fn clip_and_integrate_packet(pkt: GaussianAirPacketGpu, origin: vec3<f32>, dir: vec3<f32>, t_max: f32) -> ClipResult {
    var miss = ClipResult(0u, 0.0, 0.0, 0.0);
    let peak_ext = pkt.center_extinction.w;
    if (!is_finite_f32(peak_ext) || peak_ext <= 0.0) {
        return miss;
    }
    let center = pkt.center_extinction.xyz;
    let inv_sigma = pkt.inv_sigma_anisotropy.xyz;
    if (!is_finite_vec3(center) || !is_finite_vec3(inv_sigma) || min(inv_sigma.x, min(inv_sigma.y, inv_sigma.z)) <= 0.0) {
        return miss;
    }
    let q_raw = pkt.orientation_xyzw;
    if (!is_finite_vec3(q_raw.xyz) || !is_finite_f32(q_raw.w)) {
        return miss;
    }
    let q_len_sq = dot(q_raw, q_raw);
    if (!is_finite_f32(q_len_sq) || q_len_sq <= 1e-8) {
        return miss;
    }
    let q = q_raw * inverseSqrt(q_len_sq);
    let delta = origin - center;
    if (!is_finite_vec3(delta)) {
        return miss;
    }
    let o_s = quat_conj_rotate(q, delta) * inv_sigma;
    let d_s = quat_conj_rotate(q, dir) * inv_sigma;
    if (!is_finite_vec3(o_s) || !is_finite_vec3(d_s)) {
        return miss;
    }
    let max_tau = u.ambient_fill_max_tau.w;
    let a = dot(d_s, d_s);
    if (!is_finite_f32(a)) {
        return miss;
    }
    if (a <= 1e-16) {
        let m_sq = dot(o_s, o_s);
        if (!is_finite_f32(m_sq) || m_sq >= SUPPORT_RADIUS_SQ) {
            return miss;
        }
        let atten = exp(-0.5 * m_sq);
        if (!is_finite_f32(atten) || atten <= 0.0) {
            return miss;
        }
        let tau = min(peak_ext * t_max * atten, max_tau);
        if (tau <= 0.0) {
            return miss;
        }
        return ClipResult(1u, 0.5 * t_max, tau, 0.0);
    }

    let t_closest = -dot(o_s, d_s) / a;
    if (!is_finite_f32(t_closest)) {
        return miss;
    }
    let closest = o_s + d_s * t_closest;
    let d_perp_sq = dot(closest, closest);
    if (!is_finite_f32(d_perp_sq) || d_perp_sq >= SUPPORT_RADIUS_SQ) {
        return miss;
    }
    let half_chord = sqrt(max((SUPPORT_RADIUS_SQ - d_perp_sq) / a, 0.0));
    let t0 = max(t_closest - half_chord, 0.0);
    let t1 = min(t_closest + half_chord, t_max);
    if (!(t1 > t0)) {
        return miss;
    }
    let length_m = t1 - t0;
    let d_s_len = sqrt(a);
    let span = length_m * d_s_len;
    var integral_m: f32 = 0.0;
    if (span < 1e-4) {
        let midpoint = o_s + d_s * (0.5 * (t0 + t1));
        integral_m = length_m * exp(-0.5 * dot(midpoint, midpoint));
    } else {
        let inv_d_s_len = 1.0 / d_s_len;
        let axial = (t0 - t_closest) * d_s_len;
        let lo = axial * FRAC_1_SQRT_2;
        let hi = (axial + span) * FRAC_1_SQRT_2;
        integral_m = inv_d_s_len * SQRT_PI_OVER_2 * exp(-0.5 * d_perp_sq) * erf_diff_f32(lo, hi);
    }
    let clamped_integral = clamp(integral_m, 0.0, length_m);
    if (!is_finite_f32(clamped_integral) || clamped_integral <= 0.0) {
        return miss;
    }
    let tau = min(peak_ext * clamped_integral, max_tau);
    if (tau <= 0.0) {
        return miss;
    }
    return ClipResult(1u, t0 + 0.5 * length_m, tau, 0.0);
}

fn total_ord_key_f32(x: f32) -> i32 {
    let bits = bitcast<i32>(x);
    let mask = i32(bitcast<u32>(bits >> 31u) >> 1u);
    return bits ^ mask;
}

fn cmp_f32_total(a: f32, b: f32) -> i32 {
    let ka = total_ord_key_f32(a);
    let kb = total_ord_key_f32(b);
    if (ka != kb) { return select(1, -1, ka < kb); }
    return 0;
}

fn cmp_vec4(a: vec4<f32>, b: vec4<f32>) -> i32 {
    var o = cmp_f32_total(a.x, b.x);
    if (o != 0) { return o; }
    o = cmp_f32_total(a.y, b.y);
    if (o != 0) { return o; }
    o = cmp_f32_total(a.z, b.z);
    if (o != 0) { return o; }
    return cmp_f32_total(a.w, b.w);
}

fn cmp_packet_hit(a: PacketHit, b: PacketHit) -> i32 {
    var o = cmp_f32_total(a.t_mid, b.t_mid);
    if (o != 0) { return o; }
    o = cmp_f32_total(a.optical_depth, b.optical_depth);
    if (o != 0) { return o; }
    let pa = packets[a.packet_idx];
    let pb = packets[b.packet_idx];
    o = cmp_vec4(pa.center_extinction, pb.center_extinction);
    if (o != 0) { return o; }
    o = cmp_vec4(pa.inv_sigma_anisotropy, pb.inv_sigma_anisotropy);
    if (o != 0) { return o; }
    o = cmp_vec4(pa.orientation_xyzw, pb.orientation_xyzw);
    if (o != 0) { return o; }
    return cmp_vec4(pa.scatter_albedo_mass, pb.scatter_albedo_mass);
}

@compute @workgroup_size(64, 1, 1)
fn cs_gaussian_air_eval(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let ray_idx = gid.y * (num_wg.x * 64u) + gid.x;
    let ray_count = u.counts.x;
    if (ray_idx >= ray_count
        || ray_idx >= arrayLength(&rays)
        || ray_idx >= arrayLength(&out_transmittance)
        || ray_idx >= arrayLength(&out_inscatter)) {
        return;
    }
    let packet_count = min(u.counts.y, arrayLength(&packets));
    let ray = rays[ray_idx];
    let origin = ray.origin_t_max.xyz;
    let t_max = ray.origin_t_max.w;
    let raw_dir = ray.direction_pad.xyz;
    if (!is_finite_vec3(origin) || !is_finite_vec3(raw_dir) || !is_finite_f32(t_max) || t_max <= 0.0 || packet_count == 0u) {
        out_transmittance[ray_idx] = vec4<f32>(1.0, 1.0, 1.0, 1.0);
        out_inscatter[ray_idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }
    let dir_len_sq = dot(raw_dir, raw_dir);
    if (!is_finite_f32(dir_len_sq) || dir_len_sq <= 1e-12) {
        out_transmittance[ray_idx] = vec4<f32>(1.0, 1.0, 1.0, 1.0);
        out_inscatter[ray_idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }
    let dir = raw_dir * inverseSqrt(dir_len_sq);
    let cutoff = u.light_radiance_cutoff.w;
    let max_tau = u.ambient_fill_max_tau.w;
    let light_on = u.to_light_enabled.w > 0.5;
    let to_light = u.to_light_enabled.xyz;
    let light_rgb = u.light_radiance_cutoff.xyz;
    let ambient_fill = u.ambient_fill_max_tau.xyz;

    var trans = vec3<f32>(1.0, 1.0, 1.0);
    var inscatter = vec3<f32>(0.0, 0.0, 0.0);
    var hits: array<PacketHit, 32>;
    var has_cursor: bool = false;
    var prev_cursor = PacketHit(0.0, 0.0, 0u);
    var prev_eq_consumed: u32 = 0u;
    var done: bool = false;
    let max_rounds = (packet_count + MAX_SORTED_HITS - 1u) / MAX_SORTED_HITS;

    for (var round: u32 = 0u; round < max_rounds && !done; round = round + 1u) {
        var hit_count: u32 = 0u;
        var overflow: bool = false;
        var skipped_eq: u32 = 0u;

        for (var p: u32 = 0u; p < packet_count; p = p + 1u) {
            let clip = clip_and_integrate_packet(packets[p], origin, dir, t_max);
            if (clip.valid == 0u) {
                continue;
            }
            let cand = PacketHit(clip.t_mid, clip.optical_depth, p);
            if (has_cursor) {
                let c_ord = cmp_packet_hit(cand, prev_cursor);
                if (c_ord < 0) {
                    continue;
                }
                if (c_ord == 0) {
                    if (skipped_eq < prev_eq_consumed) {
                        skipped_eq = skipped_eq + 1u;
                        continue;
                    }
                }
            }
            if (hit_count < MAX_SORTED_HITS) {
                var pos = hit_count;
                hit_count = hit_count + 1u;
                while (pos > 0u && cmp_packet_hit(cand, hits[pos - 1u]) < 0) {
                    hits[pos] = hits[pos - 1u];
                    pos = pos - 1u;
                }
                hits[pos] = cand;
            } else {
                overflow = true;
                if (cmp_packet_hit(cand, hits[MAX_SORTED_HITS - 1u]) < 0) {
                    var pos = MAX_SORTED_HITS - 1u;
                    while (pos > 0u && cmp_packet_hit(cand, hits[pos - 1u]) < 0) {
                        hits[pos] = hits[pos - 1u];
                        pos = pos - 1u;
                    }
                    hits[pos] = cand;
                }
            }
        }

        if (hit_count == 0u) {
            break;
        }
        for (var h: u32 = 0u; h < hit_count; h = h + 1u) {
            let hit = hits[h];
            let pkt = packets[hit.packet_idx];
            let t_seg = select(clamp(exp(-hit.optical_depth), 0.0, 1.0), 0.0, hit.optical_depth >= max_tau);
            let one_minus_t = clamp(1.0 - t_seg, 0.0, 1.0);
            let phase = select(
                0.0,
                henyey_greenstein_phase(dot(dir, to_light), pkt.inv_sigma_anisotropy.w),
                light_on,
            );
            let albedo = vec3<f32>(
                sanitize_nonneg_f32(pkt.scatter_albedo_mass.x),
                sanitize_nonneg_f32(pkt.scatter_albedo_mass.y),
                sanitize_nonneg_f32(pkt.scatter_albedo_mass.z),
            );
            let incident = light_rgb * phase + ambient_fill;
            let contrib = trans * one_minus_t * albedo * incident;
            if (is_finite_vec3(contrib)) {
                inscatter = inscatter + max(contrib, vec3<f32>(0.0));
            }
            trans = clamp(trans * t_seg, vec3<f32>(0.0), vec3<f32>(1.0));
            if (trans.x <= cutoff && trans.y <= cutoff && trans.z <= cutoff) {
                done = true;
                break;
            }
        }
        if (!overflow || done) {
            break;
        }
        let new_cursor = hits[hit_count - 1u];
        var new_eq: u32 = 0u;
        for (var k: u32 = hit_count; k > 0u; k = k - 1u) {
            if (cmp_packet_hit(hits[k - 1u], new_cursor) == 0) {
                new_eq = new_eq + 1u;
            } else {
                break;
            }
        }
        if (has_cursor && cmp_packet_hit(new_cursor, prev_cursor) == 0) {
            prev_eq_consumed = prev_eq_consumed + new_eq;
        } else {
            prev_cursor = new_cursor;
            prev_eq_consumed = new_eq;
            has_cursor = true;
        }
    }

    trans = vec3<f32>(
        select(1.0, clamp(trans.x, 0.0, 1.0), is_finite_f32(trans.x)),
        select(1.0, clamp(trans.y, 0.0, 1.0), is_finite_f32(trans.y)),
        select(1.0, clamp(trans.z, 0.0, 1.0), is_finite_f32(trans.z)),
    );
    inscatter = vec3<f32>(
        sanitize_nonneg_f32(inscatter.x),
        sanitize_nonneg_f32(inscatter.y),
        sanitize_nonneg_f32(inscatter.z),
    );
    out_transmittance[ray_idx] = vec4<f32>(trans, 1.0);
    out_inscatter[ray_idx] = vec4<f32>(inscatter, 0.0);
}
"#;

/// Typed GPU readback and synchronization errors for [`GaussianAirGpuRunner`].
#[allow(dead_code)]
#[derive(Debug)]
pub enum GaussianAirGpuError {
    /// `wgpu::Features::TIMESTAMP_QUERY` is unavailable on the device.
    TimestampQueriesUnavailable,
    /// `device.poll(wgpu::PollType::wait_indefinitely())` returned an error.
    DevicePoll(wgpu::PollError),
    /// `BufferSlice::map_async` failed.
    MapAsync(wgpu::BufferAsyncError),
    /// The internal `map_async` completion channel closed before delivering a result.
    ChannelClosed,
    /// `BufferSlice::get_mapped_range` failed after mapping completed.
    MappedRange(wgpu::MapRangeError),
    /// Mapped buffer byte length did not match the expected readback layout.
    InvalidReadbackLayout,
}

impl std::fmt::Display for GaussianAirGpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TimestampQueriesUnavailable => {
                f.write_str("wgpu TIMESTAMP_QUERY is unavailable for gaussian_air timing")
            }
            Self::DevicePoll(err) => write!(f, "gaussian_air device poll failed: {err}"),
            Self::MapAsync(err) => write!(f, "gaussian_air map_async failed: {err}"),
            Self::ChannelClosed => {
                f.write_str("gaussian_air map_async completion channel closed")
            }
            Self::MappedRange(err) => {
                write!(f, "gaussian_air get_mapped_range failed: {err}")
            }
            Self::InvalidReadbackLayout => {
                f.write_str("gaussian_air readback buffer layout mismatch")
            }
        }
    }
}

impl std::error::Error for GaussianAirGpuError {}

const MAP_STATE_PENDING: u8 = 0;
const MAP_STATE_ABANDONED: u8 = 1;
const MAP_STATE_COMPLETED: u8 = 2;

fn copy_pod_vec_from_bytes<T: bytemuck::Pod>(bytes: &[u8]) -> Result<Vec<T>, GaussianAirGpuError> {
    let elem_size = std::mem::size_of::<T>();
    if elem_size == 0 || bytes.len() % elem_size != 0 {
        return Err(GaussianAirGpuError::InvalidReadbackLayout);
    }
    let count = bytes.len() / elem_size;
    let mut out = vec![T::zeroed(); count];
    bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(bytes);
    Ok(out)
}

/// Race-free `map_async` callback delivery: if the caller already abandoned the request after a
/// failed `device.poll` and `res` is `Ok(())`, immediately calls `unmap()` so reused staging
/// buffers never remain stranded in the mapped state.
fn deliver_map_async_result(
    state: &std::sync::atomic::AtomicU8,
    tx: &std::sync::mpsc::Sender<Result<(), wgpu::BufferAsyncError>>,
    res: Result<(), wgpu::BufferAsyncError>,
    unmap: impl FnOnce(),
) {
    let prev = state.swap(MAP_STATE_COMPLETED, std::sync::atomic::Ordering::AcqRel);
    if prev == MAP_STATE_ABANDONED {
        if res.is_ok() {
            unmap();
        }
    } else {
        let _ = tx.send(res);
    }
}

/// Race-free abandonment after a failed `device.poll`: if the callback already won the atomic
/// swap (`MAP_STATE_COMPLETED`), drains its result from `rx` so `complete_mapped_read` can unmap;
/// otherwise transitions to `MAP_STATE_ABANDONED` so a late `Ok(())` callback self-unmaps.
fn abandon_or_drain_map(
    state: &std::sync::atomic::AtomicU8,
    rx: &std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
) -> Result<Result<(), wgpu::BufferAsyncError>, std::sync::mpsc::RecvError> {
    let prev = state.swap(MAP_STATE_ABANDONED, std::sync::atomic::Ordering::AcqRel);
    if prev == MAP_STATE_COMPLETED {
        rx.recv()
    } else {
        Err(std::sync::mpsc::RecvError)
    }
}

/// Complete a `map_async` read with a wgpu-30 Idle-safe unmap guard:
/// - Skips `unmap()` when `recv_res` is `Ok(Err(_))` or `Err(_)` (buffer is already `Idle`).
/// - On `DevicePoll` error, calls `unmap()` only if `recv_res` drained `Ok(Ok(()))`; otherwise
///   `deliver_map_async_result` self-unmaps if a late `Ok(())` callback arrives.
/// - Always calls `unmap()` after `Ok(Ok(()))` regardless of whether `get_range` or `read_fn` succeeded.
fn complete_mapped_read<T, M>(
    poll_res: Result<wgpu::PollStatus, wgpu::PollError>,
    recv_res: Result<Result<(), wgpu::BufferAsyncError>, std::sync::mpsc::RecvError>,
    get_range: impl FnOnce() -> Result<M, wgpu::MapRangeError>,
    read_fn: impl FnOnce(&M) -> Result<T, GaussianAirGpuError>,
    unmap: impl FnOnce(),
) -> Result<T, GaussianAirGpuError> {
    if let Err(err) = poll_res {
        if matches!(recv_res, Ok(Ok(()))) {
            unmap();
        }
        return Err(GaussianAirGpuError::DevicePoll(err));
    }
    match recv_res {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            return Err(GaussianAirGpuError::MapAsync(err));
        }
        Err(_) => {
            return Err(GaussianAirGpuError::ChannelClosed);
        }
    }
    let result = match get_range() {
        Ok(data) => read_fn(&data),
        Err(err) => Err(GaussianAirGpuError::MappedRange(err)),
    };
    unmap();
    result
}

fn map_buffer_read_checked<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    slice: wgpu::BufferSlice<'_>,
    read_fn: impl FnOnce(&[u8]) -> Result<T, GaussianAirGpuError>,
) -> Result<T, GaussianAirGpuError> {
    let (tx, rx) = std::sync::mpsc::channel();
    let state = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(MAP_STATE_PENDING));
    let state_cb = std::sync::Arc::clone(&state);
    let buf_cb = buffer.clone();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        deliver_map_async_result(&state_cb, &tx, res, || buf_cb.unmap());
    });
    let poll_res = device.poll(wgpu::PollType::wait_indefinitely());
    let recv_res = if poll_res.is_ok() {
        rx.recv()
    } else {
        abandon_or_drain_map(&state, &rx)
    };
    complete_mapped_read(
        poll_res,
        recv_res,
        || slice.get_mapped_range(),
        |view| read_fn(view),
        || buffer.unmap(),
    )
}

/// Hardware GPU timestamp summary for [`GaussianAirGpuRunner::benchmark_gpu_ms`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianAirGpuTiming {
    pub min_ms: f64,
    pub p50_ms: f64,
    pub p99_ms: f64,
    pub vram_mib: f64,
}

/// Live `wgpu 30` zero-readback GPU compute runner compiling [`GAUSSIAN_AIR_WGSL`] directly.
///
/// Pre-allocates all uniform, storage, output, and optional hardware timestamp query buffers in
/// [`Self::new`] so steady-state frame uploads and dispatches perform zero GPU buffer allocations
/// and zero CPU readbacks. Use [`Self::new_external`] in GPU-resident zero-readback pipelines to
/// skip allocating unused internal packet/ray/output buffers (`126.57 MiB` saved at `1080p` with
/// `64` packets), lazily upgrading on demand if CPU upload or internal binding is used.
/// Downstream passes composite directly from [`Self::output_buffer`] (in-scattering) and
/// [`Self::transmittance_output_buffer`].
#[allow(dead_code)]
pub struct GaussianAirGpuRunner {
    device: wgpu::Device,
    max_packets: u32,
    max_rays: u32,
    active_packets: u32,
    active_rays: u32,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    uniform_buf: wgpu::Buffer,
    packet_buf: wgpu::Buffer,
    packet_buf_full: bool,
    ray_buf: wgpu::Buffer,
    ray_buf_full: bool,
    out_transmittance_buf: wgpu::Buffer,
    out_inscatter_buf: wgpu::Buffer,
    outputs_full: bool,
    external_packet_buf: Option<wgpu::Buffer>,
    external_ray_buf: Option<wgpu::Buffer>,
    external_transmittance_buf: Option<wgpu::Buffer>,
    external_inscatter_buf: Option<wgpu::Buffer>,
    timing_queries: Option<wgpu::QuerySet>,
    timing_resolve: Option<wgpu::Buffer>,
    timing_staging: Option<wgpu::Buffer>,
}

impl std::fmt::Debug for GaussianAirGpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GaussianAirGpuRunner")
            .field("max_packets", &self.max_packets)
            .field("max_rays", &self.max_rays)
            .field("active_packets", &self.active_packets)
            .field("active_rays", &self.active_rays)
            .field("packet_buf_full", &self.packet_buf_full)
            .field("ray_buf_full", &self.ray_buf_full)
            .field("outputs_full", &self.outputs_full)
            .field("has_timestamp_queries", &self.has_timestamp_queries())
            .field("resident_vram_bytes", &self.resident_vram_bytes())
            .finish()
    }
}

#[allow(dead_code)]
impl GaussianAirGpuRunner {
    fn create_packet_buf(device: &wgpu::Device, count: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_air_packets"),
            size: u64::from(count.max(1)) * std::mem::size_of::<GaussianAirPacketGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn create_ray_buf(device: &wgpu::Device, count: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_air_rays"),
            size: u64::from(count.max(1)) * std::mem::size_of::<GaussianAirRayGpu>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn create_output_bufs(device: &wgpu::Device, count: u32) -> (wgpu::Buffer, wgpu::Buffer) {
        let out_bytes = u64::from(count.max(1)) * std::mem::size_of::<[f32; 4]>() as u64;
        let trans = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_air_out_transmittance"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let insc = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_air_out_inscatter"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        (trans, insc)
    }

    fn build_bind_group(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        uniform_buf: &wgpu::Buffer,
        packet_buf: &wgpu::Buffer,
        ray_buf: &wgpu::Buffer,
        out_transmittance_buf: &wgpu::Buffer,
        out_inscatter_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gaussian_air_bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: packet_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ray_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_transmittance_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_inscatter_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Compile [`GAUSSIAN_AIR_WGSL`] and pre-allocate all resident GPU buffers for up to
    /// `max_packets` Gaussian air packets and `max_rays` evaluation rays.
    #[must_use]
    pub fn new(device: &wgpu::Device, max_packets: u32, max_rays: u32) -> Self {
        Self::new_with_mode(device, max_packets, max_rays, true)
    }

    /// Compile [`GAUSSIAN_AIR_WGSL`] for a GPU-resident external-buffer pipeline, skipping
    /// full-capacity internal `packet_buf`, `ray_buf`, `out_transmittance_buf`, and
    /// `out_inscatter_buf` allocations (`126.57 MiB` saved at `1080p` with `64` packets).
    ///
    /// Bind external GPU storage buffers via [`Self::bind_external_buffers`]. Calling
    /// [`Self::upload_packets`], [`Self::upload_rays`], [`Self::prepare_frame`], or binding
    /// `None` for any slot lazily upgrades the corresponding internal buffer to full capacity.
    #[must_use]
    pub fn new_external(device: &wgpu::Device, max_packets: u32, max_rays: u32) -> Self {
        Self::new_with_mode(device, max_packets, max_rays, false)
    }

    fn new_with_mode(
        device: &wgpu::Device,
        max_packets: u32,
        max_rays: u32,
        allocate_internal_io: bool,
    ) -> Self {
        let max_packets = max_packets.max(1);
        let max_rays = max_rays.max(1);
        assert!(
            max_rays <= MAX_AIR_DISPATCH_RAYS,
            "max_rays {max_rays} exceeds 2D dispatch capacity {MAX_AIR_DISPATCH_RAYS}"
        );

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaussian_air_gpu_runner_wgsl"),
            source: wgpu::ShaderSource::Wgsl(GAUSSIAN_AIR_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gaussian_air_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<GaussianAirUniforms>() as u64,
                        ),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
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
            label: Some("gaussian_air_pipeline_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gaussian_air_eval_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_gaussian_air_eval"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_bytes = std::mem::size_of::<GaussianAirUniforms>() as u64;
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_air_uniforms"),
            size: uniform_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let alloc_packets = if allocate_internal_io { max_packets } else { 1 };
        let alloc_rays = if allocate_internal_io { max_rays } else { 1 };
        let packet_buf = Self::create_packet_buf(device, alloc_packets);
        let ray_buf = Self::create_ray_buf(device, alloc_rays);
        let (out_transmittance_buf, out_inscatter_buf) =
            Self::create_output_bufs(device, alloc_rays);

        let bind_group = Self::build_bind_group(
            device,
            &bgl,
            &uniform_buf,
            &packet_buf,
            &ray_buf,
            &out_transmittance_buf,
            &out_inscatter_buf,
        );

        let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (timing_queries, timing_resolve, timing_staging) = if has_ts {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("gaussian_air_timing_queries"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            });
            let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gaussian_air_timing_resolve"),
                size: 256,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gaussian_air_timing_staging"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(qs), Some(resolve), Some(staging))
        } else {
            (None, None, None)
        };

        Self {
            device: device.clone(),
            max_packets,
            max_rays,
            active_packets: 0,
            active_rays: 0,
            bgl,
            pipeline,
            bind_group,
            uniform_buf,
            packet_buf,
            packet_buf_full: allocate_internal_io,
            ray_buf,
            ray_buf_full: allocate_internal_io,
            out_transmittance_buf,
            out_inscatter_buf,
            outputs_full: allocate_internal_io,
            external_packet_buf: None,
            external_ray_buf: None,
            external_transmittance_buf: None,
            external_inscatter_buf: None,
            timing_queries,
            timing_resolve,
            timing_staging,
        }
    }

    fn rebuild_bind_group(&mut self, device: &wgpu::Device) {
        let pkt_buf = self.external_packet_buf.as_ref().unwrap_or(&self.packet_buf);
        let ray_buf = self.external_ray_buf.as_ref().unwrap_or(&self.ray_buf);
        let trans_buf = self
            .external_transmittance_buf
            .as_ref()
            .unwrap_or(&self.out_transmittance_buf);
        let insc_buf = self
            .external_inscatter_buf
            .as_ref()
            .unwrap_or(&self.out_inscatter_buf);
        self.bind_group = Self::build_bind_group(
            device,
            &self.bgl,
            &self.uniform_buf,
            pkt_buf,
            ray_buf,
            trans_buf,
            insc_buf,
        );
    }

    /// Bind external GPU storage buffers for zero-readback resident execution.
    ///
    /// Passing `Some(buf)` binds that external buffer directly without allocating an internal
    /// full-capacity copy. Passing `None` for any slot falls back to this runner's internal
    /// buffer, lazily upgrading it from a 1-element placeholder to full capacity if constructed
    /// via [`Self::new_external`].
    pub fn bind_external_buffers(
        &mut self,
        device: &wgpu::Device,
        packets_buf: Option<&wgpu::Buffer>,
        rays_buf: Option<&wgpu::Buffer>,
        out_transmittance_buf: Option<&wgpu::Buffer>,
        out_inscatter_buf: Option<&wgpu::Buffer>,
    ) {
        if packets_buf.is_none() && !self.packet_buf_full {
            self.packet_buf = Self::create_packet_buf(device, self.max_packets);
            self.packet_buf_full = true;
        }
        if rays_buf.is_none() && !self.ray_buf_full {
            self.ray_buf = Self::create_ray_buf(device, self.max_rays);
            self.ray_buf_full = true;
        }
        if (out_transmittance_buf.is_none() || out_inscatter_buf.is_none()) && !self.outputs_full {
            let (trans, insc) = Self::create_output_bufs(device, self.max_rays);
            self.out_transmittance_buf = trans;
            self.out_inscatter_buf = insc;
            self.outputs_full = true;
        }
        self.external_packet_buf = packets_buf.cloned();
        self.external_ray_buf = rays_buf.cloned();
        self.external_transmittance_buf = out_transmittance_buf.cloned();
        self.external_inscatter_buf = out_inscatter_buf.cloned();
        self.rebuild_bind_group(device);
    }

    /// Restore all storage bindings back to this runner's internal buffers (lazily upgrading
    /// any 1-element placeholders if constructed via [`Self::new_external`]).
    pub fn rebind_internal_buffers(&mut self, device: &wgpu::Device) {
        self.bind_external_buffers(device, None, None, None, None);
    }

    #[must_use]
    pub fn max_packets(&self) -> u32 {
        self.max_packets
    }

    #[must_use]
    pub fn max_rays(&self) -> u32 {
        self.max_rays
    }

    #[must_use]
    pub fn active_packets(&self) -> u32 {
        self.active_packets
    }

    #[must_use]
    pub fn active_rays(&self) -> u32 {
        self.active_rays
    }

    #[must_use]
    pub fn has_timestamp_queries(&self) -> bool {
        self.timing_queries.is_some()
    }

    /// Exact internal GPU VRAM bytes currently allocated by this runner.
    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        let uniform_bytes = std::mem::size_of::<GaussianAirUniforms>() as u64;
        let packet_count = if self.packet_buf_full {
            self.max_packets
        } else {
            1
        };
        let ray_count = if self.ray_buf_full { self.max_rays } else { 1 };
        let out_count = if self.outputs_full { self.max_rays } else { 1 };
        let packet_bytes =
            u64::from(packet_count) * std::mem::size_of::<GaussianAirPacketGpu>() as u64;
        let ray_bytes = u64::from(ray_count) * std::mem::size_of::<GaussianAirRayGpu>() as u64;
        let out_bytes = u64::from(out_count) * std::mem::size_of::<[f32; 4]>() as u64 * 2;
        let timing_bytes = if self.timing_queries.is_some() {
            256 + 16
        } else {
            0
        };
        uniform_bytes + packet_bytes + ray_bytes + out_bytes + timing_bytes
    }

    /// Active GPU storage buffer (`array<vec4<f32>>`) holding per-ray linear RGB in-scattering
    /// radiance for zero-readback downstream compositing.
    #[must_use]
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        self.external_inscatter_buf
            .as_ref()
            .unwrap_or(&self.out_inscatter_buf)
    }

    /// Active GPU storage buffer (`array<vec4<f32>>`) holding per-ray linear RGB in-scattering.
    #[must_use]
    pub fn inscatter_output_buffer(&self) -> &wgpu::Buffer {
        self.external_inscatter_buf
            .as_ref()
            .unwrap_or(&self.out_inscatter_buf)
    }

    /// Active GPU storage buffer (`array<vec4<f32>>`) holding per-ray RGB transmittance in
    /// `[0.0, 1.0]` for zero-readback Beer–Lambert scene compositing.
    #[must_use]
    pub fn transmittance_output_buffer(&self) -> &wgpu::Buffer {
        self.external_transmittance_buf
            .as_ref()
            .unwrap_or(&self.out_transmittance_buf)
    }

    /// Upload packets into the internal storage buffer (clamped to `max_packets`), lazily
    /// upgrading from a 1-element placeholder if constructed via [`Self::new_external`].
    pub fn upload_packets(&mut self, queue: &wgpu::Queue, packets: &[GaussianAirPacketGpu]) -> u32 {
        let mut need_rebind = false;
        if !self.packet_buf_full {
            self.packet_buf = Self::create_packet_buf(&self.device, self.max_packets);
            self.packet_buf_full = true;
            need_rebind = true;
        }
        if self.external_packet_buf.take().is_some() {
            need_rebind = true;
        }
        if need_rebind {
            let device = self.device.clone();
            self.rebuild_bind_group(&device);
        }
        let count = packets.len().min(self.max_packets as usize);
        if count > 0 {
            queue.write_buffer(&self.packet_buf, 0, bytemuck::cast_slice(&packets[..count]));
        }
        self.active_packets = count as u32;
        self.active_packets
    }

    /// Upload rays into the internal storage buffer (clamped to `max_rays`), lazily upgrading
    /// internal ray (and unbound output) buffers if constructed via [`Self::new_external`].
    pub fn upload_rays(&mut self, queue: &wgpu::Queue, rays: &[GaussianAirRayGpu]) -> u32 {
        let mut need_rebind = false;
        if !self.ray_buf_full {
            self.ray_buf = Self::create_ray_buf(&self.device, self.max_rays);
            self.ray_buf_full = true;
            need_rebind = true;
        }
        if self.external_ray_buf.take().is_some() {
            need_rebind = true;
        }
        if (self.external_transmittance_buf.is_none() || self.external_inscatter_buf.is_none())
            && !self.outputs_full
        {
            let (trans, insc) = Self::create_output_bufs(&self.device, self.max_rays);
            self.out_transmittance_buf = trans;
            self.out_inscatter_buf = insc;
            self.outputs_full = true;
            need_rebind = true;
        }
        if need_rebind {
            let device = self.device.clone();
            self.rebuild_bind_group(&device);
        }
        let count = rays.len().min(self.max_rays as usize);
        if count > 0 {
            queue.write_buffer(&self.ray_buf, 0, bytemuck::cast_slice(&rays[..count]));
        }
        self.active_rays = count as u32;
        self.active_rays
    }

    /// Upload packed [`GaussianAirUniforms`] into the pre-allocated uniform buffer.
    pub fn upload_uniforms(&self, queue: &wgpu::Queue, uniforms: &GaussianAirUniforms) {
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));
    }

    /// Upload packets, rays, and light uniforms in one zero-allocation frame preparation step.
    pub fn prepare_frame(
        &mut self,
        queue: &wgpu::Queue,
        packets: &[GaussianAirPacketGpu],
        rays: &[GaussianAirRayGpu],
        light: GaussianAirLight,
    ) -> u32 {
        let active_packets = self.upload_packets(queue, packets);
        let active_rays = self.upload_rays(queue, rays);
        let uniforms = GaussianAirUniforms::from_light(light, active_rays, active_packets);
        self.upload_uniforms(queue, &uniforms);
        active_rays
    }

    fn encode_pass_internal(&self, encoder: &mut wgpu::CommandEncoder, ray_count: u32, timed: bool) {
        let active = ray_count.min(self.max_rays);
        if active == 0 {
            return;
        }
        let (wg_x, wg_y) = compute_2d_dispatch_dims(active, 64);
        assert!(
            wg_x <= MAX_DISPATCH_WORKGROUPS_PER_AXIS && wg_y <= MAX_DISPATCH_WORKGROUPS_PER_AXIS,
            "dispatch ({wg_x}, {wg_y}) exceeds per-axis limit {MAX_DISPATCH_WORKGROUPS_PER_AXIS}"
        );
        let qs = if timed {
            self.timing_queries.as_ref()
        } else {
            None
        };
        let timestamp_writes = qs.map(|query_set| wgpu::ComputePassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gaussian_air_eval_pass"),
                timestamp_writes,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        if let (Some(query_set), Some(resolve), Some(staging)) = (
            qs,
            self.timing_resolve.as_ref(),
            self.timing_staging.as_ref(),
        ) {
            encoder.resolve_query_set(query_set, 0..2, resolve, 0);
            encoder.copy_buffer_to_buffer(resolve, 0, staging, 0, 16);
        }
    }

    /// Record the zero-readback Gaussian air evaluation compute pass into `encoder`.
    pub fn encode_pass(&self, encoder: &mut wgpu::CommandEncoder, ray_count: u32) {
        self.encode_pass_internal(encoder, ray_count, false);
    }

    /// Submit one zero-readback dispatch using the currently prepared buffers.
    pub fn dispatch(&self, device: &wgpu::Device, queue: &wgpu::Queue, ray_count: u32) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gaussian_air_dispatch"),
        });
        self.encode_pass(&mut encoder, ray_count);
        queue.submit(std::iter::once(encoder.finish()));
    }

    /// Submit one dispatch and return hardware GPU pass time in milliseconds with typed error
    /// propagation and a wgpu-30 Idle-safe unmap guard.
    pub fn dispatch_timed_checked(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ray_count: u32,
    ) -> Result<f64, GaussianAirGpuError> {
        let active = ray_count.min(self.max_rays);
        if active == 0 {
            return Ok(0.0);
        }
        let timed = self.timing_queries.is_some();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gaussian_air_timed_dispatch"),
        });
        self.encode_pass_internal(&mut encoder, active, timed);
        queue.submit(std::iter::once(encoder.finish()));
        if !timed {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(GaussianAirGpuError::DevicePoll)?;
            return Err(GaussianAirGpuError::TimestampQueriesUnavailable);
        }
        let staging = self
            .timing_staging
            .as_ref()
            .ok_or(GaussianAirGpuError::TimestampQueriesUnavailable)?;
        let elapsed_ticks = map_buffer_read_checked(device, staging, staging.slice(..), |bytes| {
            let ticks: Vec<u64> = copy_pod_vec_from_bytes(bytes)?;
            if ticks.len() < 2 {
                return Err(GaussianAirGpuError::InvalidReadbackLayout);
            }
            Ok(ticks[1].saturating_sub(ticks[0]))
        })?;
        let period_ns = f64::from(queue.get_timestamp_period());
        Ok((elapsed_ticks as f64) * period_ns * 1e-6)
    }

    /// Submit one dispatch and return hardware GPU pass time in milliseconds when
    /// `TIMESTAMP_QUERY` is available on `device`.
    pub fn dispatch_timed(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ray_count: u32,
    ) -> Option<f64> {
        self.dispatch_timed_checked(device, queue, ray_count).ok()
    }

    /// Run `warmup_runs` active-clock warmups followed by `measured_runs` hardware-timed passes,
    /// propagating device poll / readback errors cleanly.
    pub fn benchmark_gpu_ms_checked(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ray_count: u32,
        warmup_runs: u32,
        measured_runs: u32,
    ) -> Result<Option<GaussianAirGpuTiming>, GaussianAirGpuError> {
        let active = ray_count.min(self.max_rays);
        if !self.has_timestamp_queries() {
            return Err(GaussianAirGpuError::TimestampQueriesUnavailable);
        }
        if active == 0 || measured_runs == 0 {
            return Ok(None);
        }
        if warmup_runs > 0 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gaussian_air_warmup"),
            });
            for _ in 0..warmup_runs {
                self.encode_pass(&mut enc, active);
            }
            queue.submit(std::iter::once(enc.finish()));
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(GaussianAirGpuError::DevicePoll)?;
        }
        let mut samples = Vec::with_capacity(measured_runs as usize);
        for _ in 0..measured_runs {
            let ms = self.dispatch_timed_checked(device, queue, active)?;
            if ms > 0.0 {
                samples.push(ms);
            }
        }
        if samples.is_empty() {
            return Ok(None);
        }
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        Ok(Some(GaussianAirGpuTiming {
            min_ms: samples[0],
            p50_ms: samples[n / 2],
            p99_ms: samples[n - 1],
            vram_mib: (self.resident_vram_bytes() as f64) / (1024.0 * 1024.0),
        }))
    }

    /// Run `warmup_runs` active-clock warmups followed by `measured_runs` hardware-timed passes.
    pub fn benchmark_gpu_ms(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ray_count: u32,
        warmup_runs: u32,
        measured_runs: u32,
    ) -> Option<GaussianAirGpuTiming> {
        self.benchmark_gpu_ms_checked(device, queue, ray_count, warmup_runs, measured_runs)
            .ok()
            .flatten()
    }

    /// Diagnostic / test readback of per-ray transmittance and in-scattering buffers with typed
    /// [`GaussianAirGpuError`] propagation and a wgpu-30 Idle-safe unmap guard.
    /// Live rendering paths should bind [`Self::output_buffer`] and
    /// [`Self::transmittance_output_buffer`] directly without readback.
    pub fn readback_outputs(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ray_count: u32,
        out_transmittance: &mut Vec<[f32; 4]>,
        out_inscatter: &mut Vec<[f32; 4]>,
    ) -> Result<(), GaussianAirGpuError> {
        let active = ray_count.min(self.max_rays) as usize;
        out_transmittance.clear();
        out_inscatter.clear();
        if active == 0 {
            return Ok(());
        }
        let bytes = (active * std::mem::size_of::<[f32; 4]>()) as u64;
        let trans_src = self.transmittance_output_buffer();
        let insc_src = self.inscatter_output_buffer();
        if trans_src.size() < bytes || insc_src.size() < bytes {
            return Err(GaussianAirGpuError::InvalidReadbackLayout);
        }
        let trans_rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_air_trans_readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let insc_rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_air_inscatter_readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gaussian_air_readback"),
        });
        encoder.copy_buffer_to_buffer(trans_src, 0, &trans_rb, 0, bytes);
        encoder.copy_buffer_to_buffer(insc_src, 0, &insc_rb, 0, bytes);
        queue.submit(std::iter::once(encoder.finish()));

        map_buffer_read_checked(device, &trans_rb, trans_rb.slice(..), |raw| {
            let vals: Vec<[f32; 4]> = copy_pod_vec_from_bytes(raw)?;
            out_transmittance.extend_from_slice(&vals);
            Ok(())
        })?;
        map_buffer_read_checked(device, &insc_rb, insc_rb.slice(..), |raw| {
            let vals: Vec<[f32; 4]> = copy_pod_vec_from_bytes(raw)?;
            out_inscatter.extend_from_slice(&vals);
            Ok(())
        })?;
        Ok(())
    }
}

/// Paired warm alpine sun key + cool cobalt sky ambient lighting for
/// [`backlit_powder_plume_packets`].
#[allow(dead_code)]
#[must_use]
pub fn backlit_powder_plume_light(to_sun: Vec3) -> GaussianAirLight {
    let sun_dir = if to_sun.is_finite() && to_sun.length_squared() > 1e-8 {
        to_sun.normalize()
    } else {
        Vec3::new(0.32, 0.20, -0.926).normalize()
    };
    GaussianAirLight {
        to_light: sun_dir.to_array(),
        radiance_rgb: [3.8, 2.85, 1.75],
        ambient_rgb: [0.28, 0.68, 1.85],
    }
}

#[inline]
fn deterministic_unit_hash(seed: u32) -> f32 {
    let mut x = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    x = ((x >> ((x >> 28).wrapping_add(4))) ^ x).wrapping_mul(277_803_737);
    x ^= x >> 22;
    ((x >> 8) as f32) * (1.0 / 16_777_216.0)
}

/// Generate a realistic multi-scale anisotropic alpine snow-spray plume (`anisotropy_g = 0.82`
/// Mie forward scatter) designed to pair with [`backlit_powder_plume_light`] (warm sun key +
/// cool cobalt alpine sky ambient).
///
/// Layers three physical scales along a curling rooster-tail trajectory:
/// 1. Dense, self-shadowed cobalt-tinted snow-kick core billows near the carve edge.
/// 2. Wind-sheared anisotropic mid-body eddies rising and expanding downwind.
/// 3. Feathery backlit halo wisps that catch luminous golden-white Mie forward scattering.
#[allow(dead_code)]
#[must_use]
pub fn backlit_powder_plume_packets(
    origin_m: Vec3,
    wind_drift_dir: Vec3,
    plume_length_m: f32,
    packet_count: usize,
) -> Vec<GaussianAirPacketGpu> {
    const MIE_POWDER_ANISOTROPY_G: f32 = 0.82;
    if packet_count == 0 || !origin_m.is_finite() {
        return Vec::new();
    }
    let length_m = if plume_length_m.is_finite() && plume_length_m > 0.25 {
        plume_length_m
    } else {
        7.5
    };
    let drift = if wind_drift_dir.is_finite() && wind_drift_dir.length_squared() > 1e-8 {
        wind_drift_dir.normalize()
    } else {
        Vec3::X
    };
    let up_ref = if drift.y.abs() < 0.92 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let side = drift.cross(up_ref).normalize();
    let up = side.cross(drift).normalize();

    let mut packets = Vec::with_capacity(packet_count);
    let denom = (packet_count.saturating_sub(1)).max(1) as f32;

    for i in 0..packet_count {
        let u = i as f32 / denom;
        let h0 = deterministic_unit_hash(i as u32 * 3 + 11) * 2.0 - 1.0;
        let h1 = deterministic_unit_hash(i as u32 * 3 + 29) * 2.0 - 1.0;
        let h2 = deterministic_unit_hash(i as u32 * 3 + 47) * 2.0 - 1.0;

        // Tier assignment: 0 = dense cobalt shadow core, 1 = billowing mid-body, 2 = backlit rim wisp.
        let tier = match i % 10 {
            0 | 3 | 6 => 0_u32,
            1 | 4 | 7 | 9 => 1_u32,
            _ => 2_u32,
        };

        // Graceful upward-curling rooster-tail carve arc with organic turbulent billow crests.
        let arc_along = u.powf(0.90) * length_m;
        let billow_wave = (u * 13.5).sin() * 0.032 * length_m * (0.3 + u);
        let arc_rise = (u.powf(0.68) * (1.0 - 0.16 * u)) * (0.38 * length_m) + billow_wave;
        let spread = 0.075 * length_m * (0.28 + 1.15 * u);

        let (offset_up, offset_side, offset_along, sigma_along, sigma_up, sigma_side, peak_ext, albedo) =
            match tier {
                0 => {
                    // Dense shadowed lower-inner snow core: compact, high extinction, deep cobalt shadow.
                    let s = (0.026 + 0.022 * u) * length_m;
                    (
                        -0.34 * spread + h0 * 0.22 * spread,
                        0.28 * spread + h1 * 0.24 * spread,
                        h2 * 0.12 * spread,
                        s * (1.42 + 0.22 * h2.abs()),
                        s * 0.78,
                        s * 0.82,
                        (2.10 - 0.95 * u).max(0.65),
                        [0.10, 0.24, 0.64],
                    )
                }
                1 => {
                    // Mid-scale billowing anisotropic eddies along the carving crest.
                    let s = (0.034 + 0.034 * u) * length_m;
                    (
                        0.18 * spread + h0 * 0.44 * spread,
                        h1 * 0.42 * spread,
                        h2 * 0.18 * spread,
                        s * (1.92 + 0.28 * h0.abs()),
                        s * 0.84,
                        s * 0.86,
                        (0.92 - 0.44 * u).max(0.26),
                        [0.66, 0.75, 0.88],
                    )
                }
                _ => {
                    // Feathery outer backlit rim & fine spray tendrils catching golden Mie forward scatter.
                    let s = (0.042 + 0.044 * u) * length_m;
                    (
                        0.58 * spread + h0 * 0.56 * spread,
                        -0.18 * spread + h1 * 0.54 * spread,
                        h2 * 0.24 * spread,
                        s * (2.20 + 0.35 * h1.abs()),
                        s * 0.86,
                        s * 0.90,
                        (0.28 - 0.14 * u).max(0.075),
                        [1.0, 0.92, 0.74],
                    )
                }
            };

        let center = origin_m
            + drift * (arc_along + offset_along)
            + up * (arc_rise + offset_up)
            + side * offset_side;

        // Tangent pitch along the rising arc plus gentle turbulent shear roll/yaw.
        let arc_pitch = (0.46 * (1.0 - 0.62 * u)) + h0 * 0.18;
        let yaw = h1 * 0.32;
        let roll = h2 * 0.40;
        let basis_q = Quat::from_rotation_arc(Vec3::X, drift);
        let q = (basis_q
            * Quat::from_rotation_y(yaw)
            * Quat::from_rotation_z(arc_pitch)
            * Quat::from_rotation_x(roll))
        .normalize();

        let sx = sigma_along.max(0.08);
        let sy = sigma_up.max(0.06);
        let sz = sigma_side.max(0.06);
        let volume_m3 = std::f32::consts::TAU.powf(1.5) * sx * sy * sz;
        let mass_kg = (peak_ext * volume_m3 * 0.35).max(1e-3);

        packets.push(GaussianAirPacketGpu {
            center_extinction: [center.x, center.y, center.z, peak_ext],
            inv_sigma_anisotropy: [1.0 / sx, 1.0 / sy, 1.0 / sz, MIE_POWDER_ANISOTROPY_G],
            orientation_xyzw: [q.x, q.y, q.z, q.w],
            scatter_albedo_mass: [albedo[0], albedo[1], albedo[2], mass_kg],
        });
    }

    packets
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atmosphere::WeatherPreset;

    fn numeric_column(packet: &GaussianAirTransport, start: Vec3, end: Vec3) -> f64 {
        let count = 2048;
        let integral = (0..count)
            .map(|i| {
                let point = start.lerp(end, (i as f32 + 0.5) / count as f32);
                packet.density_kg_m3(point).unwrap()
            })
            .sum::<f64>();
        integral * f64::from(start.distance(end)) / f64::from(count)
    }

    fn capture_optical_footprint(packet: &GaussianAirTransport, tick: u64) {
        use std::fmt::Write as _;
        const W: u32 = 96;
        const H: u32 = 48;
        let mut samples = String::with_capacity((2 * W * H) as usize);
        for y in 0..H {
            for x in 0..W {
                let world_x = -5.0 + 28.0 * (x as f32 + 0.5) / W as f32;
                let world_z = -4.0 + 15.0 * (y as f32 + 0.5) / H as f32;
                let sample = packet
                    .sample_segment(
                        Vec3::new(world_x, -15.0, world_z),
                        Vec3::new(world_x, 15.0, world_z),
                        1.6,
                    )
                    .unwrap();
                let byte = ((1.0 - sample.transmittance) * 255.0).round() as u8;
                write!(samples, "{byte:02x}").unwrap();
            }
        }
        let center = packet.center_m();
        let sigma = packet.variance_axes_m2().to_array().map(f64::sqrt);
        println!(
            "air_capture,{tick},{},{},{},{},{},{W},{H},{samples}",
            center.x, center.z, sigma[0], sigma[1], sigma[2]
        );
    }

    #[test]
    fn gaussian_air_transport_conserves_mass_and_matches_weather_and_optical_references() {
        let center = Vec3::new(0.0, 1.35, 0.0);
        let sigma = Vec3::new(1.1, 0.6, 0.8);
        let orientation = Quat::from_rotation_y(0.25);
        let mass_kg = 14.0;
        let mut weather = AtmosphereState::from_preset(WeatherPreset::RainStorm);
        let diffusion = Vec3::new(0.55, 0.10, 0.29);
        let forcing = GaussianAirForcing::from_surface_weather(&weather, diffusion);
        let mut fast =
            GaussianAirTransport::new(center, sigma, orientation, mass_kg, 0.025).unwrap();
        let mut slow =
            GaussianAirTransport::new(center, sigma, orientation, mass_kg, 0.10).unwrap();
        let initial_peak = fast.density_kg_m3(center).unwrap();
        let capture = std::env::var_os("FOREPLAY_GAUSSIAN_AIR_CAPTURE").is_some();
        for tick in 0..=120 {
            if capture && tick % 40 == 0 {
                capture_optical_footprint(&fast, tick);
            }
            if tick < 120 {
                weather.panorama_cache.advance_frame();
                let input = GaussianAirForcing::from_surface_weather(&weather, diffusion);
                assert_eq!(fast.advance(input), Some(tick + 1));
            }
        }
        for _ in 0..30 {
            slow.advance(forcing).unwrap();
        }
        let expected_center = center.as_dvec3() + forcing.wind_mps.as_dvec3() * 3.0;
        let expected_variance = sigma.as_dvec3() * sigma.as_dvec3() + diffusion.as_dvec3() * 6.0;
        assert!(fast.center_m().abs_diff_eq(expected_center, 1e-12));
        assert!(fast.center_m().abs_diff_eq(slow.center_m(), 1e-12));
        assert!(
            fast.variance_axes_m2()
                .abs_diff_eq(expected_variance, 1e-12)
        );
        assert!(
            fast.variance_axes_m2()
                .abs_diff_eq(slow.variance_axes_m2(), 1e-12)
        );
        assert_eq!(fast.mass_kg(), mass_kg);

        let settled_center = fast.center_m().as_vec3();
        let peak = fast.density_kg_m3(settled_center).unwrap();
        assert!(peak < initial_peak);
        let mut numeric_mass = 1.0;
        let standard_deviations = fast.variance_axes_m2().to_array().map(f64::sqrt);
        for (axis, spread) in [Vec3::X, Vec3::Y, Vec3::Z]
            .into_iter()
            .zip(standard_deviations)
        {
            let extent = orientation * axis * (8.0 * spread as f32);
            numeric_mass *= numeric_column(&fast, settled_center - extent, settled_center + extent);
        }
        // The three separable axial integrals each include peak density. Divide two factors out
        // to recover the full-volume quadrature without constructing a voxel grid.
        numeric_mass /= peak * peak;
        assert!((numeric_mass - mass_kg).abs() < 2e-5);

        let start = settled_center + Vec3::new(-7.0, 3.0, -2.0);
        let end = settled_center + Vec3::new(6.0, -2.0, 3.0);
        let optics = fast.sample_segment(start, end, 1.6).unwrap();
        let numeric_column = numeric_column(&fast, start, end);
        assert!((numeric_column - optics.column_mass_kg_m2).abs() < 2e-6);
        let clipped = fast
            .sample_segment(start, start.lerp(end, 0.50), 1.6)
            .unwrap();
        assert!(clipped.transmittance > optics.transmittance && optics.transmittance > 0.0);
        assert!(
            fast.advance(GaussianAirForcing {
                diffusion_axes_m2_s: Vec3::splat(-1.0),
                ..forcing
            })
            .is_none()
        );
        assert!(fast.center_m().abs_diff_eq(expected_center, 1e-12));
        assert!(
            fast.variance_axes_m2()
                .abs_diff_eq(expected_variance, 1e-12)
        );
        println!(
            "Storm wind {:} moved center by {:} m; sigma axes {:.3}, {:.3}, {:.3} m; sampled mass {numeric_mass:.6} kg; optical column {:.6} kg/m² (quadrature error {:.3e}); full/clipped transmittance {:.6}/{:.6}",
            forcing.wind_mps,
            fast.center_m() - center.as_dvec3(),
            standard_deviations[0],
            standard_deviations[1],
            standard_deviations[2],
            optics.column_mass_kg_m2,
            (optics.column_mass_kg_m2 - numeric_column).abs(),
            optics.transmittance,
            clipped.transmittance,
        );
    }

    fn make_packet(
        center: [f32; 3],
        sigma: [f32; 3],
        orientation: Quat,
        peak_extinction: f32,
        g: f32,
        albedo: [f32; 3],
    ) -> GaussianAirPacketGpu {
        GaussianAirPacketGpu {
            center_extinction: [center[0], center[1], center[2], peak_extinction],
            inv_sigma_anisotropy: [1.0 / sigma[0], 1.0 / sigma[1], 1.0 / sigma[2], g],
            orientation_xyzw: [orientation.x, orientation.y, orientation.z, orientation.w],
            scatter_albedo_mass: [albedo[0], albedo[1], albedo[2], 1.0],
        }
    }

    #[test]
    fn exact_t_max_opaque_clipping_and_behind_camera_culling() {
        let light = GaussianAirLight {
            to_light: [0.0, 0.0, 1.0],
            radiance_rgb: [4.0, 3.6, 3.0],
            ambient_rgb: [0.2, 0.25, 0.3],
        };
        let packets = [
            // Ahead of camera, 3σ support spans z ∈ [9.0, 15.0].
            make_packet(
                [0.0, 0.0, 12.0],
                [1.0, 1.0, 1.0],
                Quat::IDENTITY,
                0.8,
                0.65,
                [0.9, 0.85, 0.8],
            ),
            // Behind camera, 3σ support spans z ∈ [-8.0, -2.0].
            make_packet(
                [0.0, 0.0, -5.0],
                [1.0, 1.0, 1.0],
                Quat::IDENTITY,
                1.5,
                0.5,
                [1.0, 1.0, 1.0],
            ),
        ];

        // Wall at z = 9.0 (exact 3σ boundary) and z = 5.0 (well in front) must yield exact 0/1.
        let rays = [
            GaussianAirRay {
                origin_m: [0.0, 0.0, 0.0],
                direction: [0.0, 0.0, 1.0],
                t_max_m: 9.0,
            },
            GaussianAirRay {
                origin_m: [0.0, 0.0, 0.0],
                direction: [0.0, 0.0, 1.0],
                t_max_m: 5.0,
            },
            GaussianAirRay {
                origin_m: [0.0, 0.0, 0.0],
                direction: [0.0, 0.0, 1.0],
                t_max_m: 12.0,
            },
            GaussianAirRay {
                origin_m: [0.0, 0.0, 0.0],
                direction: [0.0, 0.0, 1.0],
                t_max_m: 20.0,
            },
        ];
        let mut trans = [[0.0; 3]; 4];
        let mut insc = [[0.0; 3]; 4];
        let stats = eval_gaussian_air_ray_batch(&packets, &rays, light, &mut trans, &mut insc);

        assert_eq!(stats.rays_evaluated, 4);
        assert_eq!(stats.active_pairs, 2); // Only rays 2 and 3 hit packet 0.
        assert_eq!(stats.culled_pairs, 6);
        assert_eq!(trans[0], [1.0, 1.0, 1.0]);
        assert_eq!(insc[0], [0.0, 0.0, 0.0]);
        assert_eq!(trans[1], [1.0, 1.0, 1.0]);
        assert_eq!(insc[1], [0.0, 0.0, 0.0]);

        // Partial clip at packet center attenuates strictly less than unclipped ray.
        for c in 0..3 {
            assert!(trans[2][c] < 1.0 && trans[2][c] > trans[3][c]);
            assert!(insc[2][c] > 0.0 && insc[3][c] > insc[2][c]);
        }
    }

    #[test]
    fn forward_scattering_beats_backward_scattering_and_ordering_is_permutation_invariant() {
        let g = 0.72;
        let p_fwd = henyey_greenstein_phase(1.0, g);
        let p_bwd = henyey_greenstein_phase(-1.0, g);
        assert!(p_fwd > 100.0 * p_bwd, "p_fwd={p_fwd}, p_bwd={p_bwd}");

        let mist = [make_packet(
            [0.0, 0.0, 8.0],
            [2.0, 2.0, 2.0],
            Quat::IDENTITY,
            0.35,
            g,
            [0.95, 0.96, 1.0],
        )];
        let ray = [GaussianAirRay {
            origin_m: [0.0, 0.0, 0.0],
            direction: [0.0, 0.0, 1.0],
            t_max_m: 20.0,
        }];
        let backlit = GaussianAirLight {
            to_light: [0.0, 0.0, 1.0],
            radiance_rgb: [5.0, 4.5, 4.0],
            ambient_rgb: [0.0; 3],
        };
        let frontlit = GaussianAirLight {
            to_light: [0.0, 0.0, -1.0],
            radiance_rgb: [5.0, 4.5, 4.0],
            ambient_rgb: [0.0; 3],
        };

        let (mut t_back, mut i_back) = ([[0.0; 3]; 1], [[0.0; 3]; 1]);
        let (mut t_front, mut i_front) = ([[0.0; 3]; 1], [[0.0; 3]; 1]);
        eval_gaussian_air_ray_batch(&mist, &ray, backlit, &mut t_back, &mut i_back);
        eval_gaussian_air_ray_batch(&mist, &ray, frontlit, &mut t_front, &mut i_front);

        assert!((t_back[0][0] - t_front[0][0]).abs() < 1e-6);
        assert!(i_back[0][0] > 100.0 * i_front[0][0]);

        // Front-to-back ordering must produce identical output regardless of input slice order.
        let near_smoke = make_packet(
            [0.0, 0.0, 5.0],
            [0.8, 0.8, 0.8],
            Quat::IDENTITY,
            1.4,
            0.0,
            [0.15, 0.08, 0.06],
        );
        let far_beam = make_packet(
            [0.0, 0.0, 12.0],
            [1.0, 1.0, 1.0],
            Quat::IDENTITY,
            0.9,
            0.6,
            [1.0, 0.82, 0.52],
        );
        let (mut t_a, mut i_a) = ([[0.0; 3]; 1], [[0.0; 3]; 1]);
        let (mut t_b, mut i_b) = ([[0.0; 3]; 1], [[0.0; 3]; 1]);
        eval_gaussian_air_ray_batch(&[near_smoke, far_beam], &ray, backlit, &mut t_a, &mut i_a);
        eval_gaussian_air_ray_batch(&[far_beam, near_smoke], &ray, backlit, &mut t_b, &mut i_b);
        for c in 0..3 {
            assert!((t_a[0][c] - t_b[0][c]).abs() < 1e-6);
            assert!((i_a[0][c] - i_b[0][c]).abs() < 1e-6);
        }
    }

    #[test]
    fn transmittance_bounded_monotonic_and_extreme_inputs_stay_finite() {
        // Transport edge-case guards: dt = 0, huge dt, NaN/Inf, negative diffusivity.
        assert!(
            GaussianAirTransport::new(Vec3::ZERO, Vec3::ONE, Quat::IDENTITY, 1.0, 0.0).is_none()
        );
        assert!(
            GaussianAirTransport::new(Vec3::ZERO, Vec3::ONE, Quat::IDENTITY, 1.0, 100.0).is_none()
        );
        assert!(
            GaussianAirTransport::new(Vec3::ZERO, Vec3::ONE, Quat::IDENTITY, 1.0, f64::NAN)
                .is_none()
        );
        assert!(
            GaussianAirTransport::new(Vec3::ZERO, Vec3::ONE, Quat::IDENTITY, 1.0, f64::INFINITY)
                .is_none()
        );
        let mut transport =
            GaussianAirTransport::new(Vec3::ZERO, Vec3::ONE, Quat::IDENTITY, 2.0, 0.05).unwrap();
        assert!(
            transport
                .advance(GaussianAirForcing {
                    wind_mps: Vec3::new(f32::NAN, 0.0, 0.0),
                    diffusion_axes_m2_s: Vec3::splat(0.1),
                })
                .is_none()
        );
        assert!(
            transport
                .advance(GaussianAirForcing {
                    wind_mps: Vec3::ZERO,
                    diffusion_axes_m2_s: Vec3::new(-0.01, 0.0, 0.0),
                })
                .is_none()
        );
        let zero_seg = transport.sample_segment(Vec3::X, Vec3::X, 2.0).unwrap();
        assert_eq!(zero_seg.optical_depth, 0.0);
        assert_eq!(zero_seg.transmittance, 1.0);

        // Monotonicity with packet density & strict [0, 1] transmittance bound.
        let light = GaussianAirLight {
            to_light: [0.0, 0.0, 1.0],
            radiance_rgb: [2.0, 2.0, 2.0],
            ambient_rgb: [0.1, 0.1, 0.1],
        };
        let ray = [GaussianAirRay {
            origin_m: [0.0, 0.0, 0.0],
            direction: [0.0, 0.0, 1.0],
            t_max_m: 20.0,
        }];
        let mut prev_t = 1.0_f32;
        for ext in [0.0, 0.01, 0.1, 0.5, 2.0, 10.0, 100.0, 1e4] {
            let pkt = [make_packet(
                [0.0, 0.0, 8.0],
                [1.0, 1.0, 1.0],
                Quat::IDENTITY,
                ext,
                0.7,
                [0.9, 0.9, 0.9],
            )];
            let (mut t, mut i) = ([[0.0; 3]; 1], [[0.0; 3]; 1]);
            eval_gaussian_air_ray_batch(&pkt, &ray, light, &mut t, &mut i);
            for c in 0..3 {
                assert!(t[0][c].is_finite() && (0.0..=1.0).contains(&t[0][c]));
                assert!(i[0][c].is_finite() && i[0][c] >= 0.0);
            }
            assert!(
                t[0][0] <= prev_t,
                "transmittance increased with density: ext={ext}, prev={prev_t}, cur={}",
                t[0][0]
            );
            prev_t = t[0][0];
        }

        // Extreme/poisoned packet & ray inputs: zero NaN/Inf.
        let poisoned_packets = [
            GaussianAirPacketGpu {
                center_extinction: [f32::NAN, 0.0, 5.0, 1.0],
                inv_sigma_anisotropy: [1.0, 1.0, 1.0, 1.0],
                orientation_xyzw: [0.0, 0.0, 0.0, 1.0],
                scatter_albedo_mass: [1.0, 1.0, 1.0, 1.0],
            },
            GaussianAirPacketGpu {
                center_extinction: [0.0, 0.0, 5.0, f32::INFINITY],
                inv_sigma_anisotropy: [1.0, 1.0, 1.0, -1.0],
                orientation_xyzw: [0.0, 0.0, 0.0, 1.0],
                scatter_albedo_mass: [f32::NAN, -2.0, f32::INFINITY, 1.0],
            },
            GaussianAirPacketGpu {
                center_extinction: [0.0, 0.0, 5.0, 1.0],
                inv_sigma_anisotropy: [0.0, -1.0, f32::INFINITY, f32::NAN],
                orientation_xyzw: [0.0, 0.0, 0.0, 0.0],
                scatter_albedo_mass: [0.5, 0.5, 0.5, 1.0],
            },
            make_packet(
                [0.0, 0.0, 5.0],
                [1.0, 1.0, 1.0],
                Quat::IDENTITY,
                0.8,
                1.0, // Singularity g = +1.0 must clamp safely.
                [0.8, -0.5, f32::NAN],
            ),
            make_packet(
                [0.0, 0.0, 5.0],
                [1.0, 1.0, 1.0],
                Quat::IDENTITY,
                0.8,
                -1.0, // Singularity g = -1.0 must clamp safely.
                [0.8, 0.8, 0.8],
            ),
        ];
        let poisoned_rays = [
            GaussianAirRay {
                origin_m: [0.0; 3],
                direction: [0.0; 3], // Zero ray dir
                t_max_m: 10.0,
            },
            GaussianAirRay {
                origin_m: [f32::NAN, 0.0, 0.0],
                direction: [0.0, 0.0, 1.0],
                t_max_m: 10.0,
            },
            GaussianAirRay {
                origin_m: [0.0; 3],
                direction: [f32::INFINITY, 0.0, 1.0],
                t_max_m: 10.0,
            },
            GaussianAirRay {
                origin_m: [0.0; 3],
                direction: [0.0, 0.0, 1.0],
                t_max_m: 0.0,
            },
            GaussianAirRay {
                origin_m: [0.0; 3],
                direction: [0.0, 0.0, 1.0],
                t_max_m: -5.0,
            },
            GaussianAirRay {
                origin_m: [0.0; 3],
                direction: [0.0, 0.0, 1.0],
                t_max_m: f32::NAN,
            },
            GaussianAirRay {
                origin_m: [0.0; 3],
                direction: [0.0, 0.0, 1.0],
                t_max_m: f32::INFINITY,
            },
            GaussianAirRay {
                origin_m: [0.0; 3],
                direction: [0.0, 0.0, 3.0], // Unnormalized valid ray
                t_max_m: 20.0,
            },
        ];
        let poisoned_light = GaussianAirLight {
            to_light: [0.0, 0.0, 0.0],
            radiance_rgb: [f32::NAN, f32::INFINITY, -1.0],
            ambient_rgb: [f32::NAN, 0.5, -0.2],
        };
        let mut t_out = [[0.0; 3]; 8];
        let mut i_out = [[0.0; 3]; 8];
        eval_gaussian_air_ray_batch(
            &poisoned_packets,
            &poisoned_rays,
            poisoned_light,
            &mut t_out,
            &mut i_out,
        );
        let non_finite = t_out
            .iter()
            .chain(i_out.iter())
            .flat_map(|rgb| rgb.iter())
            .filter(|v| !v.is_finite())
            .count();
        assert_eq!(non_finite, 0);
        for rgb in &t_out {
            for &v in rgb {
                assert!((0.0..=1.0).contains(&v));
            }
        }
        // Invalid rays must yield exact [1,1,1] / [0,0,0].
        for idx in 0..7 {
            assert_eq!(t_out[idx], [1.0; 3], "ray {idx} transmittance");
            assert_eq!(i_out[idx], [0.0; 3], "ray {idx} inscatter");
        }
        // Valid unnormalized ray hits the valid g=±1 packets safely.
        assert!(t_out[7][0] < 1.0);
        // Mismatched output slice length never panics.
        let mut short_t = [[0.0; 3]; 2];
        let short_stats = eval_gaussian_air_ray_batch(
            &poisoned_packets,
            &poisoned_rays,
            light,
            &mut short_t,
            &mut i_out,
        );
        assert_eq!(short_stats.rays_evaluated, 2);
        assert!(henyey_greenstein_phase(f32::NAN, f32::NAN).is_finite());
        assert!(henyey_greenstein_phase(1.0, 1.0).is_finite());
        assert!(henyey_greenstein_phase(-1.0, -1.0).is_finite());
    }

    #[test]
    fn gaussian_air_packet_gpu_packs_64_bytes_with_roundtrip_parity() {
        assert_eq!(std::mem::size_of::<GaussianAirPacketGpu>(), 64);

        let center = Vec3::new(1.5, 2.25, 10.0);
        let sigma = Vec3::new(1.2, 0.7, 0.9);
        let orientation = Quat::from_rotation_y(0.45).normalize();
        let mass_kg = 9.5;
        let mass_ext = 1.3;
        let transport =
            GaussianAirTransport::new(center, sigma, orientation, mass_kg, 0.05).unwrap();
        let albedo = [0.85, 0.9, 0.96];
        let g = 0.68;

        let gpu =
            GaussianAirPacketGpu::from_transport(&transport, mass_ext, g, albedo).unwrap();
        let bytes = bytemuck::bytes_of(&gpu);
        assert_eq!(bytes.len(), 64);
        let decoded: &GaussianAirPacketGpu = bytemuck::from_bytes(bytes);
        assert_eq!(decoded, &gpu);

        assert!(decoded.center_m().abs_diff_eq(center, 1e-6));
        assert!(decoded.sigma_m().abs_diff_eq(sigma, 1e-5));
        assert!((decoded.orientation().dot(orientation)).abs() > 1.0 - 1e-6);
        let expected_ext = (transport.peak_density_kg_m3() * mass_ext) as f32;
        assert!((decoded.peak_extinction_per_m() - expected_ext).abs() < 1e-6);
        assert!((decoded.mass_kg() - mass_kg as f32).abs() < 1e-6);
        assert!((decoded.hg_anisotropy() - g).abs() < 1e-6);
        assert_eq!(decoded.scatter_albedo_rgb(), albedo);

        // Optical transmittance parity vs. untruncated GaussianAirTransport::sample_segment.
        let origin = Vec3::new(1.5, 2.25, 0.0);
        let dir = Vec3::Z;
        let t_max = 25.0_f32;
        let ref_optics = transport
            .sample_segment(origin, origin + dir * t_max, mass_ext)
            .unwrap();
        let mut trans = [[0.0; 3]; 1];
        let mut insc = [[0.0; 3]; 1];
        eval_gaussian_air_ray_batch(
            &[*decoded],
            &[GaussianAirRay {
                origin_m: origin.to_array(),
                direction: dir.to_array(),
                t_max_m: t_max,
            }],
            GaussianAirLight {
                to_light: [0.0, 0.0, 1.0],
                radiance_rgb: [1.0; 3],
                ambient_rgb: [0.0; 3],
            },
            &mut trans,
            &mut insc,
        );
        let diff = (f64::from(trans[0][0]) - ref_optics.transmittance).abs();
        assert!(
            diff < 5e-3,
            "gpu_t={} ref_t={} diff={diff}",
            trans[0][0],
            ref_optics.transmittance
        );
    }

    #[test]
    fn bench_gaussian_air_batch_256_packets_x_256_rays_cpu_reference() {
        const N_PACKETS: usize = 256;
        const N_RAYS: usize = 256;
        const ITERS: usize = 32;

        let mut packets = [GaussianAirPacketGpu::default(); N_PACKETS];
        for (i, pkt) in packets.iter_mut().enumerate() {
            let fi = i as f32;
            let row = (i / 16) as f32 - 7.5;
            let col = (i % 16) as f32 - 7.5;
            let center = [col * 4.5, (fi * 0.37).sin() * 3.0 + 1.5, 14.0 + row * 4.5];
            let sigma = [
                1.2 + (fi * 0.13).cos().abs() * 1.4,
                0.7 + (fi * 0.19).sin().abs() * 0.8,
                1.2 + (fi * 0.17).sin().abs() * 1.4,
            ];
            let q = Quat::from_rotation_y(fi * 0.21).normalize();
            *pkt = make_packet(center, sigma, q, 0.18, 0.65, [0.92, 0.9, 0.88]);
        }

        let mut rays = [GaussianAirRay {
            origin_m: [0.0; 3],
            direction: [0.0, 0.0, 1.0],
            t_max_m: 60.0,
        }; N_RAYS];
        for (r, ray) in rays.iter_mut().enumerate() {
            let u = ((r % 16) as f32 / 15.0) * 2.0 - 1.0;
            let v = ((r / 16) as f32 / 15.0) * 2.0 - 1.0;
            ray.direction = [u * 0.75, v * 0.45, 1.0];
            ray.t_max_m = 30.0 + ((r * 17) % 40) as f32;
        }

        let light = GaussianAirLight {
            to_light: [0.35, 0.25, 0.9],
            radiance_rgb: [3.2, 2.9, 2.4],
            ambient_rgb: [0.15, 0.18, 0.24],
        };
        let mut trans = [[0.0_f32; 3]; N_RAYS];
        let mut insc = [[0.0_f32; 3]; N_RAYS];

        // Warmup.
        let stats = eval_gaussian_air_ray_batch(&packets, &rays, light, &mut trans, &mut insc);
        let mut samples_ns = [0.0_f64; ITERS];
        for sample in &mut samples_ns {
            let start = std::time::Instant::now();
            let s = eval_gaussian_air_ray_batch(
                core::hint::black_box(&packets),
                core::hint::black_box(&rays),
                core::hint::black_box(light),
                core::hint::black_box(&mut trans),
                core::hint::black_box(&mut insc),
            );
            core::hint::black_box(s);
            let elapsed = start.elapsed();
            *sample = elapsed.as_nanos() as f64 / N_RAYS as f64;
        }
        samples_ns.sort_unstable_by(f64::total_cmp);
        let min_ns = samples_ns[0];
        let p50_ns = samples_ns[ITERS / 2];
        let mean_ns = samples_ns.iter().sum::<f64>() / ITERS as f64;
        let total_pairs = stats.active_pairs + stats.culled_pairs;
        let cull_pct = 100.0 * stats.culled_pairs as f64 / total_pairs.max(1) as f64;
        let mode = if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        };
        println!(
            "gaussian_air CPU reference only ({mode}): {N_PACKETS} packets x {N_RAYS} rays = {mean_ns:.1} ns/ray mean (min={min_ns:.1}, p50={p50_ns:.1}, active={}, culled={} [{cull_pct:.1}%], overflow={})",
            stats.active_pairs, stats.culled_pairs, stats.overflow_hits
        );
        assert!(trans.iter().flat_map(|c| c.iter()).all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(insc.iter().flat_map(|c| c.iter()).all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn overflow_depth_order_preserves_nearest_white_packet_and_is_permutation_invariant() {
        let light = GaussianAirLight {
            to_light: [0.0, 0.0, 1.0],
            radiance_rgb: [0.0; 3],
            ambient_rgb: [1.0; 3],
        };
        let ray = [GaussianAirRay {
            origin_m: [0.0, 0.0, 0.0],
            direction: [0.0, 0.0, 1.0],
            t_max_m: 5000.0,
        }];
        let near_white = make_packet(
            [0.0, 0.0, 5.0],
            [1.0, 1.0, 1.0],
            Quat::IDENTITY,
            1.0,
            0.0,
            [1.0, 1.0, 1.0],
        );

        // Codex P2 exact regression: 256 separated distant black packets + 1 near white packet.
        let mut white_front = Vec::with_capacity(MAX_SORTED_HITS_PER_RAY + 1);
        white_front.push(near_white);
        for i in 0..MAX_SORTED_HITS_PER_RAY {
            white_front.push(make_packet(
                [0.0, 0.0, 20.0 + i as f32 * 10.0],
                [1.0, 1.0, 1.0],
                Quat::IDENTITY,
                1.0,
                0.0,
                [0.0, 0.0, 0.0],
            ));
        }
        let mut white_back = Vec::with_capacity(MAX_SORTED_HITS_PER_RAY + 1);
        white_back.extend_from_slice(&white_front[1..]);
        white_back.push(near_white);

        let (mut t_front, mut i_front) = ([[0.0; 3]; 1], [[0.0; 3]; 1]);
        let (mut t_back, mut i_back) = ([[0.0; 3]; 1], [[0.0; 3]; 1]);
        let s_front =
            eval_gaussian_air_ray_batch(&white_front, &ray, light, &mut t_front, &mut i_front);
        let s_back =
            eval_gaussian_air_ray_batch(&white_back, &ray, light, &mut t_back, &mut i_back);

        assert_eq!(s_front.overflow_hits, 1);
        assert_eq!(s_back.overflow_hits, 1);
        for c in 0..3 {
            assert!(
                (0.068..=0.078).contains(&i_front[0][c]),
                "front inscatter[{c}]={} expected ~0.073",
                i_front[0][c]
            );
            assert_eq!(
                i_back[0][c], i_front[0][c],
                "back inscatter[{c}]={} != front {}",
                i_back[0][c], i_front[0][c]
            );
            assert_eq!(t_back[0][c], t_front[0][c]);
        }

        // Secondary-pass & multi-round (>512) permutation invariance with semi-transparent haze.
        let count = 600usize;
        let mut fwd = Vec::with_capacity(count);
        for i in 0..count {
            let shade = ((i * 37) % 100) as f32 / 100.0;
            fwd.push(make_packet(
                [0.0, 0.0, 10.0 + i as f32 * 7.0],
                [1.0, 1.0, 1.0],
                Quat::IDENTITY,
                0.002,
                0.0,
                [shade, 1.0 - shade, 0.5],
            ));
        }
        let mut rev = fwd.clone();
        rev.reverse();
        let ray_long = [GaussianAirRay {
            origin_m: [0.0, 0.0, 0.0],
            direction: [0.0, 0.0, 1.0],
            t_max_m: 10000.0,
        }];
        let (mut tf, mut ifwd) = ([[0.0; 3]; 1], [[0.0; 3]; 1]);
        let (mut tr, mut irev) = ([[0.0; 3]; 1], [[0.0; 3]; 1]);
        let sf = eval_gaussian_air_ray_batch(&fwd, &ray_long, light, &mut tf, &mut ifwd);
        let sr = eval_gaussian_air_ray_batch(&rev, &ray_long, light, &mut tr, &mut irev);
        assert_eq!(sf.overflow_hits, count - MAX_SORTED_HITS_PER_RAY);
        assert_eq!(sr.overflow_hits, count - MAX_SORTED_HITS_PER_RAY);
        for c in 0..3 {
            assert_eq!(tf[0][c], tr[0][c], "semi-transparent trans[{c}] mismatch");
            assert_eq!(
                ifwd[0][c], irev[0][c],
                "semi-transparent inscatter[{c}] mismatch"
            );
        }
    }

    #[test]
    fn ultra_dense_fog_clamps_optical_depth_to_zero_transmittance() {
        let light = GaussianAirLight {
            to_light: [0.0, 0.0, 1.0],
            radiance_rgb: [2.0, 2.0, 2.0],
            ambient_rgb: [0.5, 0.5, 0.5],
        };
        // Main analytic segment branch: peak_extinction * integral_m overflows f32 to +inf.
        let dense_wall = [make_packet(
            [0.0, 0.0, 8.0],
            [1.0, 1.0, 1.0],
            Quat::IDENTITY,
            1e38,
            0.3,
            [0.8, 0.85, 0.9],
        )];
        let ray = [GaussianAirRay {
            origin_m: [0.0, 0.0, 0.0],
            direction: [0.0, 0.0, 1.0],
            t_max_m: 20.0,
        }];
        let (mut trans, mut insc) = ([[1.0; 3]; 1], [[0.0; 3]; 1]);
        let stats = eval_gaussian_air_ray_batch(&dense_wall, &ray, light, &mut trans, &mut insc);
        assert_eq!(stats.active_pairs, 1);
        assert_eq!(trans[0], [0.0, 0.0, 0.0], "ultra-dense fog turned transparent");
        assert!(insc[0].iter().all(|v| v.is_finite() && *v > 0.0));

        // Near-zero scaled ray direction branch (a <= 1e-16): also overflows f32 to +inf.
        let huge_dense = [make_packet(
            [0.0, 0.0, 0.0],
            [1e10, 1e10, 1e10],
            Quat::IDENTITY,
            1e38,
            0.0,
            [1.0, 1.0, 1.0],
        )];
        let ray_huge = [GaussianAirRay {
            origin_m: [0.0, 0.0, 0.0],
            direction: [0.0, 0.0, 1.0],
            t_max_m: 1e20,
        }];
        let (mut th, mut ih) = ([[1.0; 3]; 1], [[0.0; 3]; 1]);
        let sh = eval_gaussian_air_ray_batch(&huge_dense, &ray_huge, light, &mut th, &mut ih);
        assert_eq!(sh.active_pairs, 1);
        assert_eq!(th[0], [0.0, 0.0, 0.0], "huge dense fog (a<=1e-16) turned transparent");
        assert!(ih[0].iter().all(|v| v.is_finite() && *v > 0.0));
    }

    #[test]
    fn normalize_quat_checked_rejects_near_zero_and_non_finite() {
        assert!(normalize_quat_checked([0.0, 0.0, 0.0, 0.0]).is_none());
        assert!(normalize_quat_checked([1e-5, 0.0, 0.0, 0.0]).is_none());
        assert!(normalize_quat_checked([f32::NAN, 0.0, 0.0, 1.0]).is_none());
        assert!(normalize_quat_checked([0.0, 0.0, 0.0, f32::INFINITY]).is_none());
        assert!(normalize_quat_checked([0.0, 0.0, 0.0, 1.0]).is_some());
    }

    #[test]
    fn gaussian_air_wgsl_passes_naga_and_matches_rust_layouts() {
        use wgpu::naga::{
            TypeInner,
            front::wgsl as naga_wgsl,
            proc::{GlobalCtx, Layouter},
            valid::{Capabilities, ValidationFlags, Validator},
        };

        let module = naga_wgsl::parse_str(GAUSSIAN_AIR_WGSL)
            .unwrap_or_else(|e| panic!("GAUSSIAN_AIR_WGSL parse failed: {e}"));
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("GAUSSIAN_AIR_WGSL validation failed: {e:?}"));

        let mut layouter = Layouter::default();
        layouter
            .update(GlobalCtx {
                types: &module.types,
                constants: &module.constants,
                overrides: &module.overrides,
                global_expressions: &module.global_expressions,
            })
            .expect("naga layouter");

        let struct_layout = |name: &str| -> (u32, Vec<(String, u32)>) {
            for (handle, ty) in module.types.iter() {
                if ty.name.as_deref() == Some(name) {
                    if let TypeInner::Struct { members, .. } = &ty.inner {
                        let offsets = members
                            .iter()
                            .map(|m| (m.name.clone().unwrap_or_default(), m.offset))
                            .collect();
                        return (layouter[handle].size, offsets);
                    }
                }
            }
            panic!("missing WGSL struct {name}");
        };

        let (pkt_sz, pkt_off) = struct_layout("GaussianAirPacketGpu");
        assert_eq!(pkt_sz as usize, std::mem::size_of::<GaussianAirPacketGpu>());
        assert_eq!(
            pkt_off,
            vec![
                (
                    "center_extinction".to_string(),
                    std::mem::offset_of!(GaussianAirPacketGpu, center_extinction) as u32
                ),
                (
                    "inv_sigma_anisotropy".to_string(),
                    std::mem::offset_of!(GaussianAirPacketGpu, inv_sigma_anisotropy) as u32
                ),
                (
                    "orientation_xyzw".to_string(),
                    std::mem::offset_of!(GaussianAirPacketGpu, orientation_xyzw) as u32
                ),
                (
                    "scatter_albedo_mass".to_string(),
                    std::mem::offset_of!(GaussianAirPacketGpu, scatter_albedo_mass) as u32
                ),
            ]
        );

        let (ray_sz, ray_off) = struct_layout("GaussianAirRayGpu");
        assert_eq!(ray_sz as usize, std::mem::size_of::<GaussianAirRayGpu>());
        assert_eq!(
            ray_off,
            vec![
                (
                    "origin_t_max".to_string(),
                    std::mem::offset_of!(GaussianAirRayGpu, origin_t_max) as u32
                ),
                (
                    "direction_pad".to_string(),
                    std::mem::offset_of!(GaussianAirRayGpu, direction_pad) as u32
                ),
            ]
        );

        let (u_sz, u_off) = struct_layout("GaussianAirUniforms");
        assert_eq!(u_sz as usize, std::mem::size_of::<GaussianAirUniforms>());
        assert_eq!(
            u_off,
            vec![
                (
                    "to_light_enabled".to_string(),
                    std::mem::offset_of!(GaussianAirUniforms, to_light_enabled) as u32
                ),
                (
                    "light_radiance_cutoff".to_string(),
                    std::mem::offset_of!(GaussianAirUniforms, light_radiance_cutoff) as u32
                ),
                (
                    "ambient_fill_max_tau".to_string(),
                    std::mem::offset_of!(GaussianAirUniforms, ambient_fill_max_tau) as u32
                ),
                (
                    "counts".to_string(),
                    std::mem::offset_of!(GaussianAirUniforms, counts) as u32
                ),
            ]
        );
    }

    #[test]
    fn gaussian_air_wgsl_dispatch_matches_cpu_reference_when_adapter_present() {
        use wgpu::util::DeviceExt;

        let packets = vec![
            make_packet(
                [0.0, 0.0, 4.0],
                [1.2, 0.8, 0.9],
                Quat::from_rotation_y(0.35),
                0.35,
                0.65,
                [0.9, 0.92, 0.95],
            ),
            make_packet(
                [0.4, -0.2, 6.5],
                [0.9, 1.1, 1.4],
                Quat::from_rotation_x(0.25) * Quat::from_rotation_z(-0.18),
                0.25,
                -0.35,
                [0.85, 0.78, 0.7],
            ),
        ];
        let rays = vec![
            GaussianAirRay {
                origin_m: [0.0, 0.0, 0.0],
                direction: [0.0, 0.0, 1.0],
                t_max_m: 12.0,
            },
            GaussianAirRay {
                origin_m: [0.0, 0.0, 0.0],
                direction: [0.0, 0.0, 1.0],
                t_max_m: 5.0,
            },
            GaussianAirRay {
                origin_m: [0.0, 0.0, 0.0],
                direction: [0.0, 0.0, -1.0],
                t_max_m: 20.0,
            },
        ];
        let light = GaussianAirLight {
            to_light: [0.2, 0.4, 0.89],
            radiance_rgb: [4.0, 3.6, 3.1],
            ambient_rgb: [0.3, 0.35, 0.45],
        };
        let mut cpu_trans = [[1.0; 3]; 3];
        let mut cpu_inscatter = [[0.0; 3]; 3];
        eval_gaussian_air_ray_batch(&packets, &rays, light, &mut cpu_trans, &mut cpu_inscatter);

        let gpu_rays: Vec<GaussianAirRayGpu> = rays
            .iter()
            .copied()
            .map(GaussianAirRayGpu::from_ray)
            .collect();
        let uniforms = GaussianAirUniforms::from_light(light, rays.len() as u32, packets.len() as u32);
        assert_eq!(uniforms.counts, [3, 2, 0, 0]);
        assert!((uniforms.to_light_enabled[3] - 1.0).abs() < 1e-6);

        let rd = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (rd.device(), rd.queue()) else {
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaussian_air_wgsl_parity"),
            source: wgpu::ShaderSource::Wgsl(GAUSSIAN_AIR_WGSL.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gaussian_air_eval_parity"),
            layout: None,
            module: &shader,
            entry_point: Some("cs_gaussian_air_eval"),
            compilation_options: Default::default(),
            cache: None,
        });
        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ga_u"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let p_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ga_packets"),
            contents: bytemuck::cast_slice(&packets),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let r_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ga_rays"),
            contents: bytemuck::cast_slice(&gpu_rays),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = (rays.len() * std::mem::size_of::<[f32; 4]>()) as u64;
        let t_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ga_out_t"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let i_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ga_out_i"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let t_rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ga_t_rb"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let i_rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ga_i_rb"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = pipeline.get_bind_group_layout(0);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ga_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: p_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: r_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: t_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: i_buf.as_entire_binding() },
            ],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ga_enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ga_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&t_buf, 0, &t_rb, 0, out_bytes);
        enc.copy_buffer_to_buffer(&i_buf, 0, &i_rb, 0, out_bytes);
        queue.submit(Some(enc.finish()));
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "GAUSSIAN_AIR_WGSL validation error: {err:?}");

        let read_vec4 = |rb: &wgpu::Buffer| -> Vec<[f32; 4]> {
            map_buffer_read_checked(device, rb, rb.slice(..), copy_pod_vec_from_bytes)
                .expect("gaussian air test readback")
        };
        let gpu_t = read_vec4(&t_rb);
        let gpu_i = read_vec4(&i_rb);
        for r in 0..rays.len() {
            for c in 0..3 {
                assert!(
                    (gpu_t[r][c] - cpu_trans[r][c]).abs() < 2e-5,
                    "trans mismatch ray={r} c={c}: gpu={} cpu={}",
                    gpu_t[r][c],
                    cpu_trans[r][c]
                );
                assert!(
                    (gpu_i[r][c] - cpu_inscatter[r][c]).abs() < 2e-4,
                    "inscatter mismatch ray={r} c={c}: gpu={} cpu={}",
                    gpu_i[r][c],
                    cpu_inscatter[r][c]
                );
            }
        }
    }

    #[test]
    fn gaussian_air_gpu_runner_overflow_64_out_of_order_and_nan_albedo_matches_cpu() {
        let rd = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (rd.device(), rd.queue()) else {
            return;
        };

        // 64 overlapping packets out of order: near bright white packet buried at index 63 behind
        // 63 distant semi-transparent dark packets in reversed/shuffled order (> 32 WGSL window).
        let mut packets = Vec::with_capacity(64);
        for i in 0..63 {
            let z = 68.0 - (i as f32) * 0.85;
            let perm_albedo = ((i * 19 + 7) % 100) as f32 / 100.0;
            packets.push(make_packet(
                [0.0, 0.0, z],
                [1.1, 1.0, 0.9],
                Quat::from_rotation_y((i as f32) * 0.13).normalize(),
                0.045,
                0.62,
                [0.12 + 0.35 * perm_albedo, 0.18, 0.25 + 0.25 * (1.0 - perm_albedo)],
            ));
        }
        // Nearest packet placed LAST in input slice to stress nearest-hit eviction in Round 0.
        packets.push(make_packet(
            [0.0, 0.0, 4.5],
            [0.95, 0.95, 0.95],
            Quat::IDENTITY,
            0.75,
            0.82,
            [1.0, 0.96, 0.90],
        ));
        // Also verify overflow with a NaN-albedo packet (exercises total_ord_key_f32 cursor safety).
        let mut packets_with_nan = packets.clone();
        packets_with_nan[17].scatter_albedo_mass = [f32::NAN, 0.4, 0.6, 1.0];
        packets_with_nan[31].inv_sigma_anisotropy[3] = f32::NAN;

        let rays = vec![
            GaussianAirRay {
                origin_m: [0.0, 0.0, 0.0],
                direction: [0.0, 0.0, 1.0],
                t_max_m: 120.0,
            },
            GaussianAirRay {
                origin_m: [0.0, 0.2, 0.0],
                direction: [0.01, -0.005, 1.0],
                t_max_m: 42.0,
            },
            GaussianAirRay {
                origin_m: [0.0, 0.0, 0.0],
                direction: [0.0, 0.0, 1.0],
                t_max_m: 24.0,
            },
        ];
        let gpu_rays: Vec<GaussianAirRayGpu> = rays
            .iter()
            .copied()
            .map(GaussianAirRayGpu::from_ray)
            .collect();
        let light = GaussianAirLight {
            to_light: [0.15, 0.20, 0.968],
            radiance_rgb: [5.5, 4.6, 3.4],
            ambient_rgb: [0.35, 0.55, 0.95],
        };

        let mut runner = GaussianAirGpuRunner::new(device, 64, 8);
        assert_eq!(runner.max_packets(), 64);
        assert_eq!(runner.max_rays(), 8);
        let _ = runner.output_buffer();
        let _ = runner.inscatter_output_buffer();
        let _ = runner.transmittance_output_buffer();

        for (case_name, pkts) in [("64_out_of_order", &packets), ("64_with_nan_albedo", &packets_with_nan)] {
            let mut cpu_t = vec![[1.0; 3]; rays.len()];
            let mut cpu_i = vec![[0.0; 3]; rays.len()];
            eval_gaussian_air_ray_batch(pkts, &rays, light, &mut cpu_t, &mut cpu_i);

            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let active = runner.prepare_frame(queue, pkts, &gpu_rays, light);
            assert_eq!(active, rays.len() as u32);
            runner.dispatch(device, queue, active);
            let mut gpu_t = Vec::new();
            let mut gpu_i = Vec::new();
            runner
                .readback_outputs(device, queue, active, &mut gpu_t, &mut gpu_i)
                .expect("gaussian_air overflow readback");
            let err = pollster::block_on(scope.pop());
            assert!(err.is_none(), "{case_name}: wgpu validation error {err:?}");

            let non_finite = gpu_t
                .iter()
                .chain(gpu_i.iter())
                .flat_map(|v| v.iter())
                .filter(|x| !x.is_finite())
                .count();
            assert_eq!(non_finite, 0, "{case_name}: non-finite GPU output");

            for r in 0..rays.len() {
                for c in 0..3 {
                    let dt = (gpu_t[r][c] - cpu_t[r][c]).abs();
                    let di = (gpu_i[r][c] - cpu_i[r][c]).abs();
                    assert!(
                        dt < 1e-3,
                        "{case_name} ray={r} c={c} trans mismatch: gpu={} cpu={} diff={dt}",
                        gpu_t[r][c],
                        cpu_t[r][c]
                    );
                    assert!(
                        di < 1e-3,
                        "{case_name} ray={r} c={c} inscatter mismatch: gpu={} cpu={} diff={di}",
                        gpu_i[r][c],
                        cpu_i[r][c]
                    );
                }
            }
        }

        // Verify zero per-frame GPU buffer & bind-group allocations across steady-state dispatches.
        let active = runner.prepare_frame(queue, &packets, &gpu_rays, light);
        for _ in 0..2 {
            runner.dispatch(device, queue, active);
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let hal_before = device.get_internal_counters().hal;
        let bufs_before = hal_before.buffers.read();
        let bgs_before = hal_before.bind_groups.read();
        for _ in 0..8 {
            let n = runner.prepare_frame(queue, &packets, &gpu_rays, light);
            runner.dispatch(device, queue, n);
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let hal_after = device.get_internal_counters().hal;
        assert_eq!(
            hal_after.buffers.read(),
            bufs_before,
            "steady-state GaussianAirGpuRunner allocated GPU buffers"
        );
        assert_eq!(
            hal_after.bind_groups.read(),
            bgs_before,
            "steady-state GaussianAirGpuRunner allocated GPU bind groups"
        );
    }

    #[test]
    fn gaussian_air_gpu_runner_backlit_powder_plume_forward_vs_side_scatter_and_gpu_ts() {
        let rd = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (rd.device(), rd.queue()) else {
            return;
        };

        let plume = backlit_powder_plume_packets(
            Vec3::new(-3.2, 0.2, 13.5),
            Vec3::new(0.95, 0.16, 0.26).normalize(),
            7.4,
            48,
        );
        assert_eq!(plume.len(), 48);
        assert!(plume.iter().all(|p| (p.hg_anisotropy() - 0.82).abs() < 1e-6));

        // 64x36 camera ray fan centered squarely on the backlit powder plume.
        const W: usize = 64;
        const H: usize = 36;
        let mut rays = Vec::with_capacity(W * H);
        let cam_origin = Vec3::new(0.0, 1.8, 0.0);
        let cam_target = Vec3::new(0.4, 1.85, 14.0);
        let fwd = (cam_target - cam_origin).normalize();
        let right = fwd.cross(Vec3::Y).normalize();
        let up = right.cross(fwd).normalize();
        let aspect = W as f32 / H as f32;
        let tan_half_fov = (22.0_f32).to_radians().tan();
        for y in 0..H {
            for x in 0..W {
                let ndc_x = ((x as f32 + 0.5) / W as f32) * 2.0 - 1.0;
                let ndc_y = 1.0 - ((y as f32 + 0.5) / H as f32) * 2.0;
                let dir = (fwd + right * (ndc_x * aspect * tan_half_fov) + up * (ndc_y * tan_half_fov))
                    .normalize();
                rays.push(GaussianAirRayGpu::from_ray(GaussianAirRay {
                    origin_m: cam_origin.to_array(),
                    direction: dir.to_array(),
                    t_max_m: 60.0,
                }));
            }
        }

        // Exact same plume & exact same rays: compare backlit sun (dot(V, -L) > 0.75) vs
        // perpendicular side-scatter sun (dot(V, -L) ~ 0.0).
        let backlit_sun = (fwd + right * 0.14 + up * 0.16).normalize();
        let side_sun = (right * 0.96 + up * 0.28).normalize();
        assert!(fwd.dot(backlit_sun) > 0.75);
        assert!(fwd.dot(side_sun).abs() < 0.05);

        let backlit_light = backlit_powder_plume_light(backlit_sun);
        let side_light = backlit_powder_plume_light(side_sun);

        let mut runner = GaussianAirGpuRunner::new(device, plume.len() as u32, rays.len() as u32);
        let eval_mean_luma = |runner: &mut GaussianAirGpuRunner, light: GaussianAirLight| -> f64 {
            let n = runner.prepare_frame(queue, &plume, &rays, light);
            runner.dispatch(device, queue, n);
            let mut t_out = Vec::new();
            let mut i_out = Vec::new();
            runner
                .readback_outputs(device, queue, n, &mut t_out, &mut i_out)
                .expect("plume readback");
            let mut sum_luma = 0.0_f64;
            let mut covered = 0_usize;
            for (t, i) in t_out.iter().zip(&i_out) {
                assert!(t.iter().all(|v| v.is_finite()) && i.iter().all(|v| v.is_finite()));
                if t[0] < 0.98 {
                    let luma = 0.2126 * f64::from(i[0])
                        + 0.7152 * f64::from(i[1])
                        + 0.0722 * f64::from(i[2]);
                    sum_luma += luma;
                    covered += 1;
                }
            }
            assert!(covered > 150, "expected plume coverage > 150 rays, got {covered}");
            sum_luma / covered as f64
        };

        let backlit_luma = eval_mean_luma(&mut runner, backlit_light);
        let side_luma = eval_mean_luma(&mut runner, side_light);
        let ratio = backlit_luma / side_luma.max(1e-9);
        assert!(
            ratio >= 2.0,
            "expected backlit Mie forward scatter >= 2.0x side scatter, got {ratio:.3}x (backlit={backlit_luma:.4}, side={side_luma:.4})"
        );

        let n = runner.prepare_frame(queue, &plume, &rays, backlit_light);
        if let Some(ts) = runner.benchmark_gpu_ms(device, queue, n, 4, 12) {
            println!(
                "gaussian_air_gpu_runner backlit plume (48 pkts x {} rays): forward/side={ratio:.2}x (backlit={backlit_luma:.4}, side={side_luma:.4}) | gpu_ts min={:.3} ms p50={:.3} ms p99={:.3} ms | vram={:.2} MiB",
                rays.len(),
                ts.min_ms,
                ts.p50_ms,
                ts.p99_ms,
                ts.vram_mib
            );
            if std::env::var_os("FP_ENFORCE_GAUSS_GPU_BUDGET").is_some() {
                assert!(
                    ts.p50_ms <= 2.5,
                    "gaussian_air_gpu_runner exceeded GPU budget: p50={:.3} ms",
                    ts.p50_ms
                );
            }
        } else {
            let _ = runner.dispatch_timed(device, queue, n);
            println!(
                "gaussian_air_gpu_runner backlit plume (NO_TIMESTAMP_QUERY): forward/side={ratio:.2}x | vram={:.2} MiB",
                (runner.resident_vram_bytes() as f64) / (1024.0 * 1024.0)
            );
        }
    }

    #[test]
    fn gaussian_air_gpu_runner_visual_proof_backlit_powder_plume() {
        let Some(proof_dir) = std::env::var_os("W2D_PROOF_DIR") else {
            return;
        };
        let rd = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (rd.device(), rd.queue()) else {
            return;
        };

        const W: u32 = 960;
        const H: u32 = 540;
        let pixel_count = (W * H) as usize;
        // Right-handed alpine camera looking along -Z so +X is screen-right and +Y is up.
        let cam_origin = Vec3::new(0.0, 2.0, 15.5);
        let cam_target = Vec3::new(0.2, 2.15, 0.0);
        let fwd = (cam_target - cam_origin).normalize();
        let right = fwd.cross(Vec3::Y).normalize();
        let up = right.cross(fwd).normalize();
        let aspect = W as f32 / H as f32;
        let tan_half_fov = (19.0_f32).to_radians().tan();
        // Low golden alpine sun positioned upper-right behind the rising powder plume crest.
        let sun_dir = (fwd + right * 0.34 + up * 0.195).normalize();

        let mut rays = Vec::with_capacity(pixel_count);
        let mut backdrop = Vec::with_capacity(pixel_count);

        // Build crisp alpine backlit mountain backdrop + primary rays with exact terrain t_max.
        let ridged = |x: f32| -> f32 { 1.0 - x.sin().abs() };
        for py in 0..H {
            let ndc_y = 1.0 - ((py as f32 + 0.5) / H as f32) * 2.0;
            for px in 0..W {
                let ndc_x = ((px as f32 + 0.5) / W as f32) * 2.0 - 1.0;
                let dir = (fwd + right * (ndc_x * aspect * tan_half_fov) + up * (ndc_y * tan_half_fov))
                    .normalize();

                // Gently canted foreground snowfield (`y = -0.30 + 0.045 * x + 0.015 * z`).
                let denom = dir.y - 0.045 * dir.x - 0.015 * dir.z;
                let mut t_hit = 180.0_f32;
                let mut hit_ground = false;
                if denom < -1e-4 {
                    let t_g =
                        (-0.30 + 0.045 * cam_origin.x + 0.015 * cam_origin.z - cam_origin.y) / denom;
                    if t_g > 0.5 && t_g < 45.0 {
                        t_hit = t_g;
                        hit_ground = true;
                    }
                }

                // Deep alpine sapphire-cobalt zenith sky transitioning to crisp sunlit horizon.
                let elev = dir.y.clamp(0.0, 1.0);
                let sky_zenith = Vec3::new(0.032, 0.115, 0.34);
                let sky_horizon = Vec3::new(0.32, 0.45, 0.66);
                let mut bg = sky_horizon.lerp(sky_zenith, elev.powf(0.58));
                let mu_sun = dir.dot(sun_dir).clamp(-1.0, 1.0);
                let sun_halo = (mu_sun.max(0.0)).powf(20.0) * 0.48
                    + (mu_sun.max(0.0)).powf(180.0) * 2.6;
                let sun_disc = if mu_sun > 0.99945 { 18.0 } else { 0.0 };
                bg += Vec3::new(1.0, 0.74, 0.40) * (sun_halo + sun_disc);

                // Sharp jagged alpine granite peak silhouettes behind the backlit powder plume.
                let az = dir.x.atan2(-dir.z);
                let ridge_far = 0.075
                    + 0.115 * ridged(az * 2.9 + 0.55).powf(1.6)
                    + 0.042 * ridged(az * 7.8 - 0.9)
                    + 0.014 * ridged(az * 19.5 + 0.3);
                let ridge_near = 0.018
                    + 0.098 * ridged(az * 2.35 - 0.25).powf(1.75)
                    + 0.032 * ridged(az * 6.4 + 1.1)
                    + 0.011 * ridged(az * 16.0 - 0.7);

                if hit_ground {
                    let p = cam_origin + dir * t_hit;
                    // Backlit powder snowfield: deep cobalt shadow troughs + golden grazing rim.
                    let ripple = (p.x * 1.9 - p.z * 0.9).sin() * 0.038
                        + (p.x * 4.7 + p.z * 2.3).cos() * 0.022;
                    let n = Vec3::new(-0.045 + ripple, 1.0, -0.015 + ripple * 0.5).normalize();
                    let ndotl = n.dot(sun_dir).max(0.0);
                    let spec = n.dot((sun_dir - dir).normalize()).max(0.0).powf(36.0);
                    let mut snow = Vec3::new(0.09, 0.19, 0.40)
                        + Vec3::new(0.95, 0.76, 0.50) * (ndotl * 0.52 + spec * 0.55);
                    // Carved ski arc sweeping cleanly into the powder plume root at (-3.7, 0.1, 0.4).
                    let dx = p.x + 3.7;
                    let track_z = 0.4 - dx * 0.42 + 0.055 * dx * dx;
                    let d_track = (p.z - track_z).abs();
                    if p.x < -2.6 && d_track < 0.55 {
                        let groove = (1.0 - d_track / 0.55).powi(2);
                        snow *= 1.0 - 0.55 * groove;
                        snow += Vec3::new(0.03, 0.09, 0.24) * groove;
                    }
                    let fog = ((t_hit - 14.0) / 38.0).clamp(0.0, 0.32);
                    bg = snow.lerp(sky_horizon * 0.60, fog);
                } else if dir.y < ridge_near {
                    // Shadowed near alpine granite face: dark indigo/slate silhouette with sunlit snow gullies.
                    let crest_rim = (1.0 - ((ridge_near - dir.y) / 0.014).clamp(0.0, 1.0)).powi(2);
                    let gully = ((az * 24.0 + dir.y * 38.0).sin() * 0.5 + 0.5).powf(3.0);
                    bg = Vec3::new(0.024, 0.052, 0.125)
                        + Vec3::new(0.045, 0.088, 0.19) * gully
                        + Vec3::new(0.95, 0.68, 0.38) * (crest_rim * 0.42 * mu_sun.max(0.0).powi(3));
                    t_hit = 95.0;
                } else if dir.y < ridge_far {
                    // Distant glacier ridge catching atmospheric blue perspective.
                    let h_frac = ((ridge_far - dir.y) / 0.13).clamp(0.0, 1.0);
                    let snow_patch = ((az * 18.0 - dir.y * 28.0).cos() * 0.5 + 0.5).powf(2.5);
                    bg = Vec3::new(0.08, 0.15, 0.30).lerp(Vec3::new(0.20, 0.31, 0.50), h_frac * 0.55)
                        + Vec3::new(0.08, 0.11, 0.18) * snow_patch;
                    t_hit = 140.0;
                }

                backdrop.push(bg);
                rays.push(GaussianAirRayGpu::from_ray(GaussianAirRay {
                    origin_m: cam_origin.to_array(),
                    direction: dir.to_array(),
                    t_max_m: t_hit,
                }));
            }
        }

        // Rooster-tail alpine powder carve sweeping from lower-left up toward the golden backlit sun.
        let origin = Vec3::new(-3.7, 0.12, 0.4);
        let drift = Vec3::new(0.95, 0.25, -0.18).normalize();
        let after_plume = backlit_powder_plume_packets(origin, drift, 7.6, 64);
        let after_light = backlit_powder_plume_light(sun_dir);

        // Tight subtle multi-scatter golden rim halo evaluated through the exact same GPU runner.
        let mut after_halo = Vec::with_capacity(16);
        for p in after_plume.iter().step_by(4).take(16) {
            let mut h = *p;
            h.center_extinction[3] *= 0.11;
            h.inv_sigma_anisotropy[0] *= 0.72;
            h.inv_sigma_anisotropy[1] *= 0.74;
            h.inv_sigma_anisotropy[2] *= 0.74;
            h.inv_sigma_anisotropy[3] = 0.58; // Soft secondary multi-scatter halo lobe.
            h.scatter_albedo_mass = [1.0, 0.86, 0.62, p.mass_kg() * 0.35];
            after_halo.push(h);
        }

        // BEFORE: flat isotropic alpha dots (g = 0.0, uniform small spheres, flat unshaded albedo,
        // no Mie forward scatter rim, no multi-scatter halo, no cobalt shadow core).
        let before_dots: Vec<GaussianAirPacketGpu> = after_plume
            .iter()
            .map(|p| {
                let r = 0.34_f32;
                GaussianAirPacketGpu {
                    center_extinction: [
                        p.center_extinction[0],
                        p.center_extinction[1],
                        p.center_extinction[2],
                        1.05,
                    ],
                    inv_sigma_anisotropy: [1.0 / r, 1.0 / r, 1.0 / r, 0.0],
                    orientation_xyzw: [0.0, 0.0, 0.0, 1.0],
                    scatter_albedo_mass: [0.76, 0.78, 0.80, 1.0],
                }
            })
            .collect();
        let before_light = GaussianAirLight {
            to_light: sun_dir.to_array(),
            radiance_rgb: [3.8, 2.85, 1.75],
            ambient_rgb: [0.28, 0.68, 1.85],
        };

        let mut runner = GaussianAirGpuRunner::new(device, 64, pixel_count as u32);
        // Active-clock warmup so both BEFORE and AFTER GPU timestamps reflect steady-state Metal speed.
        let warm_n = runner.prepare_frame(queue, &before_dots, &rays, before_light);
        for _ in 0..2 {
            runner.dispatch(device, queue, warm_n);
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        let run_pass = |runner: &mut GaussianAirGpuRunner,
                        pkts: &[GaussianAirPacketGpu],
                        light: GaussianAirLight|
         -> (Vec<[f32; 4]>, Vec<[f32; 4]>, Option<f64>) {
            let n = runner.prepare_frame(queue, pkts, &rays, light);
            let ms = runner.dispatch_timed(device, queue, n);
            let mut t_out = Vec::with_capacity(pixel_count);
            let mut i_out = Vec::with_capacity(pixel_count);
            runner
                .readback_outputs(device, queue, n, &mut t_out, &mut i_out)
                .expect("proof readback");
            (t_out, i_out, ms)
        };

        let (t_before, i_before, ms_before) = run_pass(&mut runner, &before_dots, before_light);
        let (t_after, i_after, ms_after) = run_pass(&mut runner, &after_plume, after_light);
        let (t_halo, i_halo, _) = run_pass(&mut runner, &after_halo, after_light);

        let aces_srgb = |hdr: Vec3| -> [u8; 3] {
            let x = hdr.max(Vec3::ZERO) * 0.90;
            let num = x * (2.51 * x + Vec3::splat(0.03));
            let den = x * (2.43 * x + Vec3::splat(0.59)) + Vec3::splat(0.14);
            let mapped = (num / den).clamp(Vec3::ZERO, Vec3::ONE);
            let to_u8 = |c: f32| -> u8 {
                let s = if c <= 0.003_130_8 {
                    12.92 * c
                } else {
                    1.055 * c.powf(1.0 / 2.4) - 0.055
                };
                (s.clamp(0.0, 1.0) * 255.0).round() as u8
            };
            [to_u8(mapped.x), to_u8(mapped.y), to_u8(mapped.z)]
        };

        let dir_path = std::path::PathBuf::from(proof_dir);
        std::fs::create_dir_all(&dir_path).expect("create W2D_PROOF_DIR");

        let mut img_before = image::RgbImage::new(W, H);
        let mut img_after = image::RgbImage::new(W, H);
        let mut sum_before_plume = 0.0_f64;
        let mut sum_after_plume = 0.0_f64;

        for idx in 0..pixel_count {
            let px = (idx as u32) % W;
            let py = (idx as u32) / W;
            let bg = backdrop[idx];

            let tb = Vec3::new(t_before[idx][0], t_before[idx][1], t_before[idx][2]);
            let ib = Vec3::new(i_before[idx][0], i_before[idx][1], i_before[idx][2]);
            assert!(tb.is_finite() && ib.is_finite());
            let hdr_before = bg * tb + ib;
            img_before.put_pixel(px, py, image::Rgb(aces_srgb(hdr_before)));

            let ta = Vec3::new(t_after[idx][0], t_after[idx][1], t_after[idx][2]);
            let ia = Vec3::new(i_after[idx][0], i_after[idx][1], i_after[idx][2]);
            let th = Vec3::new(t_halo[idx][0], t_halo[idx][1], t_halo[idx][2]);
            let ih = Vec3::new(i_halo[idx][0], i_halo[idx][1], i_halo[idx][2]);
            assert!(ta.is_finite() && ia.is_finite() && th.is_finite() && ih.is_finite());
            let hdr_after = bg * (ta * th) + ia + ih * 0.28;
            img_after.put_pixel(px, py, image::Rgb(aces_srgb(hdr_after)));

            if ta.x < 0.96 {
                sum_before_plume += f64::from(ib.x + ib.y + ib.z);
                sum_after_plume += f64::from(ia.x + ia.y + ia.z + ih.x + ih.y + ih.z);
            }
        }

        let before_path = dir_path.join("w2d_plume_before_alpha.png");
        let after_path = dir_path.join("w2d_plume_after_mie.png");
        img_before
            .save(&before_path)
            .expect("save w2d_plume_before_alpha.png");
        img_after
            .save(&after_path)
            .expect("save w2d_plume_after_mie.png");
        assert!(
            sum_after_plume > sum_before_plume * 2.0,
            "expected AFTER Mie plume radiance > 2x BEFORE isotropic dots (after={sum_after_plume:.1}, before={sum_before_plume:.1})"
        );
        println!(
            "W2D_PROOF_960x540: before_gpu_ts={:?} ms, after_gpu_ts={:?} ms, plume_radiance_boost={:.2}x | saved {} & {}",
            ms_before,
            ms_after,
            sum_after_plume / sum_before_plume.max(1e-6),
            before_path.display(),
            after_path.display()
        );
    }

    #[test]
    fn gaussian_air_2d_dispatch_covers_2048x2048_and_max_capacity() {
        const COUNT_2048: u32 = 2048 * 2048; // 4,194,304 > 65,535 * 64 (4,194,240)
        let (wx, wy) = compute_2d_dispatch_dims(COUNT_2048, 64);
        assert_eq!((wx, wy), (MAX_DISPATCH_WORKGROUPS_PER_AXIS, 2));
        assert!(wx <= MAX_DISPATCH_WORKGROUPS_PER_AXIS && wy <= MAX_DISPATCH_WORKGROUPS_PER_AXIS);
        let covered = u64::from(wx) * u64::from(wy) * 64;
        assert!(covered >= u64::from(COUNT_2048));
        // Final 64 rays (indices 4,194,240..4,194,304) live in row wg_y=1, wg_x=0.
        let tail_start = 1u32.checked_mul(wx * 64).unwrap();
        assert_eq!(tail_start, 4_194_240);
        assert_eq!(tail_start + 63, COUNT_2048 - 1);

        let (mw_x, mw_y) = compute_2d_dispatch_dims(MAX_AIR_DISPATCH_RAYS, 64);
        assert!(mw_x <= MAX_DISPATCH_WORKGROUPS_PER_AXIS && mw_y <= MAX_DISPATCH_WORKGROUPS_PER_AXIS);
        assert_eq!(
            u64::from(mw_x) * u64::from(mw_y) * 64,
            u64::from(MAX_AIR_DISPATCH_RAYS)
        );
        assert!(GAUSSIAN_AIR_WGSL.contains("@builtin(num_workgroups) num_wg: vec3<u32>"));
        assert!(GAUSSIAN_AIR_WGSL.contains("gid.y * (num_wg.x * 64u) + gid.x"));
    }

    #[test]
    fn gaussian_air_complete_mapped_read_idle_safe_unmap_guard() {
        // 1. Happy path: maps, reads, and unmaps exactly once.
        let mut unmaps = 0usize;
        let ok = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Ok(Ok(())),
            || Ok::<&[u8], wgpu::MapRangeError>(&[1u8, 2, 3, 4]),
            |b| Ok(b.len()),
            || unmaps += 1,
        );
        assert_eq!(ok.unwrap(), 4);
        assert_eq!(unmaps, 1);

        // 2. MapAsync failure: buffer is already Idle in wgpu 30 -> MUST skip unmap().
        let mut unmaps = 0usize;
        let map_err = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Ok(Err(wgpu::BufferAsyncError)),
            || Ok::<&[u8], wgpu::MapRangeError>(&[]),
            |_| Ok(()),
            || unmaps += 1,
        );
        assert!(matches!(map_err, Err(GaussianAirGpuError::MapAsync(_))));
        assert_eq!(unmaps, 0, "MapAsync failure must skip unmap() on Idle buffer");

        // 3. ChannelClosed: buffer is already Idle -> MUST skip unmap().
        let mut unmaps = 0usize;
        let ch_err = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Err(std::sync::mpsc::RecvError),
            || Ok::<&[u8], wgpu::MapRangeError>(&[]),
            |_| Ok(()),
            || unmaps += 1,
        );
        assert!(matches!(ch_err, Err(GaussianAirGpuError::ChannelClosed)));
        assert_eq!(unmaps, 0, "ChannelClosed must skip unmap() on Idle buffer");

        // 4a. DevicePoll failure with abandoned pending map: skips synchronous unmap (callback self-unmaps if late Ok arrives).
        let mut unmaps = 0usize;
        let poll_err = complete_mapped_read(
            Err(wgpu::PollError::Timeout),
            Err(std::sync::mpsc::RecvError),
            || Ok::<&[u8], wgpu::MapRangeError>(&[]),
            |_| Ok(()),
            || unmaps += 1,
        );
        assert!(matches!(poll_err, Err(GaussianAirGpuError::DevicePoll(_))));
        assert_eq!(unmaps, 0);

        // 4b. DevicePoll failure with already-drained Ok(()): unmaps synchronously once.
        let mut unmaps = 0usize;
        let poll_err = complete_mapped_read(
            Err(wgpu::PollError::Timeout),
            Ok(Ok(())),
            || Ok::<&[u8], wgpu::MapRangeError>(&[]),
            |_| Ok(()),
            || unmaps += 1,
        );
        assert!(matches!(poll_err, Err(GaussianAirGpuError::DevicePoll(_))));
        assert_eq!(unmaps, 1);

        // 5. Read callback error after map succeeded: MUST still unmap() once.
        let mut unmaps = 0usize;
        let layout_err = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Ok(Ok(())),
            || Ok::<&[u8], wgpu::MapRangeError>(&[0u8; 3]),
            |_| Err::<(), _>(GaussianAirGpuError::InvalidReadbackLayout),
            || unmaps += 1,
        );
        assert!(matches!(
            layout_err,
            Err(GaussianAirGpuError::InvalidReadbackLayout)
        ));
        assert_eq!(unmaps, 1);
    }

    #[test]
    fn gaussian_air_erfc_pos_f32_accuracy_and_non_finite_bounds() {
        // High-precision reference erfc(x) values (Abramowitz & Stegun 7.1.26 guarantees < 1.5e-7).
        let refs: &[(f32, f64)] = &[
            (0.0, 1.0),
            (0.25, 0.723_673_609_831_763_1),
            (0.5, 0.479_500_122_186_953_5),
            (1.0, 0.157_299_207_050_285_13),
            (1.5, 0.033_894_853_524_689_27),
            (2.0, 0.004_677_734_981_047_266),
            (3.0, 0.000_022_090_496_998_585_44),
            (5.0, 1.537_459_794_428_035e-12),
            (10.0, 2.088_487_583_762_545e-45),
        ];
        for &(x, expected) in refs {
            let got = erfc_pos_f32(x);
            assert!(got.is_finite() && (0.0..=1.0).contains(&got));
            let err = (f64::from(got) - expected).abs();
            assert!(
                err < 5.0e-7,
                "erfc_pos_f32({x}) drift={err:.3e} exceeds f32 A&S 7.1.26 bound (got={got}, ref={expected})"
            );
        }
        // Negative inputs clamp to x = 0.0 -> 1.0; +Inf clamps to 0.0; NaN stays finite in [0, 1].
        assert!((erfc_pos_f32(-4.0) - 1.0).abs() < 5.0e-7);
        assert_eq!(erfc_pos_f32(f32::INFINITY), 0.0);
        let nan_v = erfc_pos_f32(f32::NAN);
        assert!(nan_v.is_finite() && (0.0..=1.0).contains(&nan_v));
    }

    #[test]
    fn gaussian_air_gpu_runner_new_external_vram_savings_and_lazy_upgrade_parity() {
        let rd = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (rd.device(), rd.queue()) else {
            return;
        };

        // 1. Exact 1080p VRAM savings proof (64 packets x 1920*1080 rays).
        const RAYS_1080P: u32 = 1920 * 1080;
        const PKTS: u32 = 64;
        {
            let full = GaussianAirGpuRunner::new(device, PKTS, RAYS_1080P);
            let ext = GaussianAirGpuRunner::new_external(device, PKTS, RAYS_1080P);
            let saved = full
                .resident_vram_bytes()
                .checked_sub(ext.resident_vram_bytes())
                .expect("new_external must allocate strictly less VRAM than new");
            let expected_saved = u64::from(PKTS - 1)
                * std::mem::size_of::<GaussianAirPacketGpu>() as u64
                + u64::from(RAYS_1080P - 1)
                    * (std::mem::size_of::<GaussianAirRayGpu>() as u64
                        + std::mem::size_of::<[f32; 4]>() as u64 * 2);
            assert_eq!(saved, expected_saved);
            let saved_mib = saved as f64 / (1024.0 * 1024.0);
            assert!(
                (saved_mib - 126.57).abs() < 0.05,
                "expected ~126.57 MiB saved at 1080p, got {saved_mib:.4} MiB"
            );
            eprintln!(
                "gaussian_air_new_external 1080p VRAM: full={:.2} MiB ext={:.6} MiB saved={:.2} MiB ({} B)",
                full.resident_vram_bytes() as f64 / (1024.0 * 1024.0),
                ext.resident_vram_bytes() as f64 / (1024.0 * 1024.0),
                saved_mib,
                saved
            );
        }

        // 2. Live GPU parity in external-buffer mode (zero internal upgrades) + lazy upgrade mode.
        let packets = backlit_powder_plume_packets(
            Vec3::new(-2.0, 0.2, 10.0),
            Vec3::new(0.9, 0.2, 0.3).normalize(),
            5.0,
            24,
        );
        let rays: Vec<GaussianAirRayGpu> = (0..32)
            .map(|i| {
                let u = (i as f32 / 31.0) * 2.0 - 1.0;
                let dir = Vec3::new(u * 0.35, 0.12 + u * 0.08, 1.0).normalize();
                GaussianAirRayGpu::from_ray(GaussianAirRay {
                    origin_m: [0.0, 1.5, 0.0],
                    direction: dir.to_array(),
                    t_max_m: 40.0,
                })
            })
            .collect();
        let light = backlit_powder_plume_light(Vec3::new(0.2, 0.25, 0.95).normalize());

        let mut full = GaussianAirGpuRunner::new(device, 32, 32);
        let n_full = full.prepare_frame(queue, &packets, &rays, light);
        full.dispatch(device, queue, n_full);
        let mut full_t = Vec::new();
        let mut full_i = Vec::new();
        full.readback_outputs(device, queue, n_full, &mut full_t, &mut full_i)
            .expect("full readback");

        // External buffers owned by caller (simulating zero-readback RayPipeline buffers).
        let ext_pkts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w6d_ext_pkts"),
            size: (packets.len() * std::mem::size_of::<GaussianAirPacketGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ext_rays = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w6d_ext_rays"),
            size: (rays.len() * std::mem::size_of::<GaussianAirRayGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ext_trans = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w6d_ext_trans"),
            size: (rays.len() * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let ext_insc = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w6d_ext_insc"),
            size: (rays.len() * std::mem::size_of::<[f32; 4]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&ext_pkts, 0, bytemuck::cast_slice(&packets));
        queue.write_buffer(&ext_rays, 0, bytemuck::cast_slice(&rays));

        let mut ext = GaussianAirGpuRunner::new_external(device, 32, 32);
        let lean_vram = ext.resident_vram_bytes();
        ext.bind_external_buffers(
            device,
            Some(&ext_pkts),
            Some(&ext_rays),
            Some(&ext_trans),
            Some(&ext_insc),
        );
        assert_eq!(
            ext.resident_vram_bytes(),
            lean_vram,
            "binding external buffers must not allocate internal full-capacity buffers"
        );
        let uniforms = GaussianAirUniforms::from_light(light, rays.len() as u32, packets.len() as u32);
        ext.upload_uniforms(queue, &uniforms);
        ext.dispatch(device, queue, rays.len() as u32);
        let mut ext_t = Vec::new();
        let mut ext_i = Vec::new();
        ext.readback_outputs(device, queue, rays.len() as u32, &mut ext_t, &mut ext_i)
            .expect("external readback");
        assert_eq!(ext_t, full_t, "external-bound transmittance must match eager new() bit-exact");
        assert_eq!(ext_i, full_i, "external-bound inscatter must match eager new() bit-exact");
        assert_eq!(
            ext_t
                .iter()
                .chain(ext_i.iter())
                .flat_map(|v| v.iter())
                .filter(|x| !x.is_finite())
                .count(),
            0,
            "external-bound outputs must have non_finite == 0"
        );

        // Now exercise lazy internal upgrade directly via prepare_frame() without calling
        // rebind_internal_buffers() first (testing upload_packets + upload_rays lazy upgrade).
        let mut lazy_direct = GaussianAirGpuRunner::new_external(device, 32, 32);
        assert_eq!(lazy_direct.resident_vram_bytes(), lean_vram);
        let n_direct = lazy_direct.prepare_frame(queue, &packets, &rays, light);
        assert_eq!(
            lazy_direct.resident_vram_bytes(),
            full.resident_vram_bytes(),
            "prepare_frame() on new_external must lazily upgrade internal packet/ray/output buffers"
        );
        lazy_direct.dispatch(device, queue, n_direct);
        let mut direct_t = Vec::new();
        let mut direct_i = Vec::new();
        lazy_direct
            .readback_outputs(device, queue, n_direct, &mut direct_t, &mut direct_i)
            .expect("lazy-direct readback");
        assert_eq!(direct_t, full_t, "direct lazy-upgraded transmittance must match eager new() bit-exact");
        assert_eq!(direct_i, full_i, "direct lazy-upgraded inscatter must match eager new() bit-exact");

        // Also verify rebind_internal_buffers() after external binding.
        ext.rebind_internal_buffers(device);
        assert_eq!(
            ext.resident_vram_bytes(),
            full.resident_vram_bytes(),
            "after rebind_internal_buffers, resident VRAM must match eager new()"
        );
        let n_lazy = ext.prepare_frame(queue, &packets, &rays, light);
        ext.dispatch(device, queue, n_lazy);
        let mut lazy_t = Vec::new();
        let mut lazy_i = Vec::new();
        ext.readback_outputs(device, queue, n_lazy, &mut lazy_t, &mut lazy_i)
            .expect("lazy-upgraded readback");
        assert_eq!(lazy_t, full_t, "rebound internal transmittance must match eager new() bit-exact");
        assert_eq!(lazy_i, full_i, "rebound internal inscatter must match eager new() bit-exact");
    }

    #[test]
    fn gaussian_air_atomic_self_unmap_race_interleavings_and_unaligned_pod() {
        // 1. Abandoned on poll error -> late Ok(()) callback self-unmaps once.
        let state = std::sync::atomic::AtomicU8::new(MAP_STATE_PENDING);
        let (tx, rx) = std::sync::mpsc::channel();
        let recv_res = abandon_or_drain_map(&state, &rx);
        assert!(recv_res.is_err());
        let mut late_unmaps = 0usize;
        deliver_map_async_result(&state, &tx, Ok(()), || late_unmaps += 1);
        assert_eq!(late_unmaps, 1);

        // 2. Abandoned on poll error -> late Err(_) callback skips unmap.
        let state = std::sync::atomic::AtomicU8::new(MAP_STATE_PENDING);
        let (tx, rx) = std::sync::mpsc::channel();
        let _ = abandon_or_drain_map(&state, &rx);
        let mut late_unmaps = 0usize;
        deliver_map_async_result(&state, &tx, Err(wgpu::BufferAsyncError), || late_unmaps += 1);
        assert_eq!(late_unmaps, 0);

        // 3. Callback wins before abandon -> abandon drains Ok(()) so complete_mapped_read unmaps once.
        let state = std::sync::atomic::AtomicU8::new(MAP_STATE_PENDING);
        let (tx, rx) = std::sync::mpsc::channel();
        let mut cb_unmaps = 0usize;
        deliver_map_async_result(&state, &tx, Ok(()), || cb_unmaps += 1);
        assert_eq!(cb_unmaps, 0);
        let drained = abandon_or_drain_map(&state, &rx);
        assert!(matches!(drained, Ok(Ok(()))));

        // 4. Alignment-safe Pod copy on unaligned &[u8] slice + length-mismatch rejection.
        let mut backing = vec![0u8; 3 + 16];
        let expected = [0.5f32, 0.25, 0.75, 1.0];
        backing[3..19].copy_from_slice(bytemuck::bytes_of(&expected));
        let decoded: Vec<[f32; 4]> = copy_pod_vec_from_bytes(&backing[3..19]).expect("unaligned pod");
        assert_eq!(decoded, vec![expected]);
        assert!(matches!(
            copy_pod_vec_from_bytes::<[f32; 4]>(&backing[3..18]),
            Err(GaussianAirGpuError::InvalidReadbackLayout)
        ));
    }

    #[test]
    fn gaussian_air_validates_and_runs_under_strict_webgpu_default_limits() {
        let storage_count = GAUSSIAN_AIR_WGSL.matches("var<storage").count();
        assert_eq!(storage_count, 4);
        assert!(storage_count <= GAUSSIAN_AIR_MAX_STORAGE_BUFFERS_PER_STAGE as usize);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })) else {
            return;
        };
        let strict_limits = wgpu::Limits::default();
        assert_eq!(strict_limits.max_storage_buffers_per_shader_stage, 8);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gaussian_air_strict_webgpu_limits"),
            required_features: wgpu::Features::empty(),
            required_limits: strict_limits,
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .expect("strict wgpu::Limits::default() device creation should succeed");

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let packets = backlit_powder_plume_packets(
            Vec3::new(-1.5, 0.2, 8.0),
            Vec3::new(0.8, 0.2, 0.3).normalize(),
            4.0,
            8,
        );
        let rays: Vec<GaussianAirRayGpu> = (0..8)
            .map(|i| {
                let u = (i as f32 / 7.0) * 2.0 - 1.0;
                let dir = Vec3::new(u * 0.3, 0.1, 1.0).normalize();
                GaussianAirRayGpu::from_ray(GaussianAirRay {
                    origin_m: [0.0, 1.0, 0.0],
                    direction: dir.to_array(),
                    t_max_m: 30.0,
                })
            })
            .collect();
        let light = backlit_powder_plume_light(Vec3::new(0.2, 0.25, 0.95).normalize());
        let mut runner = GaussianAirGpuRunner::new_external(&device, 16, 16);
        let active = runner.prepare_frame(&queue, &packets, &rays, light);
        runner.dispatch(&device, &queue, active);
        let mut out_t = Vec::new();
        let mut out_i = Vec::new();
        runner
            .readback_outputs(&device, &queue, active, &mut out_t, &mut out_i)
            .expect("strict limits gaussian_air readback");
        assert_eq!(out_t.len(), rays.len());
        assert_eq!(out_i.len(), rays.len());
        assert!(out_t.iter().flat_map(|v| v.iter()).all(|v| v.is_finite()));
        assert!(out_i.iter().flat_map(|v| v.iter()).all(|v| v.is_finite()));
        assert!(out_t.iter().any(|v| v[0] > 0.0 && v[0] < 1.0));

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "Strict wgpu::Limits::default() gaussian_air validation error: {err:?}"
        );
    }
}
