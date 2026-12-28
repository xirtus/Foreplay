// SPDX-License-Identifier: MPL-2.0

use std::cmp::Ordering;

use bevy_math::{DVec3, Quat, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::causal_field::GaussianKernel3;
use wgpu::util::DeviceExt;

use super::AtmosphereState;

/// Support radius in standard deviations used for sparse ray-ellipsoid culling and exact
/// `t_max` opaque clipping, matching [`GaussianKernel3::weight_within_three_sigma`].
#[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
pub const GAUSSIAN_AIR_SUPPORT_SIGMA: f32 = 3.0;

/// Maximum Henyey–Greenstein anisotropy magnitude `|g|` allowed to prevent the scattering
/// singularity `(1 + g² - 2g cos θ) → 0` at `g = ±1`.
#[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
pub const MAX_HG_ANISOTROPY: f32 = 0.99;

/// Maximum number of intersecting packets sorted front-to-back per ray on the stack without
/// heap allocation.
#[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
pub const MAX_SORTED_HITS_PER_RAY: usize = 256;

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
    #[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
    pub fn orientation(&self) -> Quat {
        self.orientation
    }

    #[must_use]
    #[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
    pub fn sigma_m(&self) -> Vec3 {
        DVec3::from_array(self.variance_m2.to_array().map(f64::sqrt)).as_vec3()
    }

    #[must_use]
    #[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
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
#[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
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
#[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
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

#[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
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
#[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
pub struct GaussianAirRay {
    /// Ray origin in world meters.
    pub origin_m: [f32; 3],
    /// Ray direction in world space (normalized internally; zero/non-finite skips the ray).
    pub direction: [f32; 3],
    /// First opaque hit distance in meters (`<= 0.0` or non-finite yields exact `T = 1, L = 0`).
    pub t_max_m: f32,
}

/// Directional single-scattering illumination driving [`eval_gaussian_air_ray_batch`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
pub struct GaussianAirLight {
    /// Vector pointing toward the light source (normalized internally; zero/non-finite disables
    /// directional in-scattering while still attenuating transmittance and ambient fill).
    pub to_light: [f32; 3],
    /// Linear RGB radiance of the directional light (`>= 0.0`).
    pub radiance_rgb: [f32; 3],
    /// Linear RGB ambient/multiple-scattering fill radiance (`>= 0.0`, isotropic phase `1 / 4π`).
    pub ambient_rgb: [f32; 3],
}

/// Telemetry counters returned by [`eval_gaussian_air_ray_batch`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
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
#[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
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

// ============================================================================
// Live wgpu 30 WGSL Compute Shader & Runner
// ============================================================================

/// Uniform header (`128 B = 8 × vec4`) driving [`WGSL_GAUSSIAN_AIR_PASS`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
pub struct GaussianAirUniforms {
    /// `xyz = camera world origin (m)`, `w = 0.0`.
    pub cam_origin: [f32; 4],
    /// `xyz = unit camera forward vector`, `w = 0.0`.
    pub cam_forward: [f32; 4],
    /// `xyz = unit camera right vector`, `w = tan(fov_y / 2) * aspect`.
    pub cam_right: [f32; 4],
    /// `xyz = unit camera up vector`, `w = tan(fov_y / 2)`.
    pub cam_up: [f32; 4],
    /// `xyz = direction pointing toward directional light`, `w = ambient_rgb.r`.
    pub light_dir_amb_r: [f32; 4],
    /// `xyz = directional light linear RGB radiance`, `w = ambient_rgb.g`.
    pub light_rad_amb_g: [f32; 4],
    /// `[width, height, packet_count, 0]`.
    pub dims: [u32; 4],
    /// `x = ambient_rgb.b`, `yzw = 0.0`.
    pub misc: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GaussianAirUniforms>() == 128);
const _: () = assert!(std::mem::align_of::<GaussianAirUniforms>() == 4);

#[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
impl GaussianAirUniforms {
    /// Construct uniforms from a pinhole camera basis and [`GaussianAirLight`].
    #[must_use]
    pub fn from_camera(
        width: u32,
        height: u32,
        packet_count: u32,
        origin_m: Vec3,
        forward: Vec3,
        up_hint: Vec3,
        fov_y_radians: f32,
        light: GaussianAirLight,
    ) -> Self {
        let fwd = forward.normalize_or(Vec3::Z);
        let right = fwd.cross(up_hint).normalize_or(Vec3::X);
        let up = right.cross(fwd).normalize_or(Vec3::Y);
        let aspect = (width.max(1) as f32) / (height.max(1) as f32);
        let half_tan_y = (0.5 * fov_y_radians.clamp(0.01, std::f32::consts::PI - 0.01)).tan();
        let half_tan_x = half_tan_y * aspect;
        Self {
            cam_origin: [origin_m.x, origin_m.y, origin_m.z, 0.0],
            cam_forward: [fwd.x, fwd.y, fwd.z, 0.0],
            cam_right: [right.x, right.y, right.z, half_tan_x],
            cam_up: [up.x, up.y, up.z, half_tan_y],
            light_dir_amb_r: [
                light.to_light[0],
                light.to_light[1],
                light.to_light[2],
                light.ambient_rgb[0],
            ],
            light_rad_amb_g: [
                light.radiance_rgb[0],
                light.radiance_rgb[1],
                light.radiance_rgb[2],
                light.ambient_rgb[1],
            ],
            dims: [width, height, packet_count, 0],
            misc: [light.ambient_rgb[2], 0.0, 0.0, 0.0],
        }
    }

    /// Exact unnormalized camera ray direction matching `WGSL_GAUSSIAN_AIR_PASS` pixel `(px, py)`.
    #[must_use]
    pub fn pixel_ray_direction(&self, px: u32, py: u32) -> [f32; 3] {
        let w = self.dims[0].max(1) as f32;
        let h = self.dims[1].max(1) as f32;
        let u = ((px as f32 + 0.5) / w) * 2.0 - 1.0;
        let v = 1.0 - ((py as f32 + 0.5) / h) * 2.0;
        let fwd = Vec3::new(self.cam_forward[0], self.cam_forward[1], self.cam_forward[2]);
        let right = Vec3::new(self.cam_right[0], self.cam_right[1], self.cam_right[2]);
        let up = Vec3::new(self.cam_up[0], self.cam_up[1], self.cam_up[2]);
        (fwd + right * (u * self.cam_right[3]) + up * (v * self.cam_up[3])).to_array()
    }
}

/// Baseline WebGPU-compliant WGSL compute shader (`Capabilities::empty()`) evaluating
/// 64-byte [`GaussianAirPacketGpu`] packets with:
/// - Cooperative `16×16` tile frustum-cone & `t_max` culling into workgroup memory (~3.1 KiB)
/// - Workgroup bitonic front-to-back sort by projected depth
/// - Per-pixel out-of-order detection with 1-pass sorted insertion (up to 48 active hits) and
///   bounded-256 exact depth-peel fallback on extreme overlap or tile overflow
/// - Analytical Gaussian chord integral (`erfc`/`erf_diff`), Henyey–Greenstein phase scattering
/// - Exact `t_max` opaque clipping and `MAX_OPTICAL_DEPTH = 88.0` clamp
/// - Output packed losslessly as `vec4(inscatter.r, inscatter.g, inscatter.b, transmittance)`
#[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
pub const WGSL_GAUSSIAN_AIR_PASS: &str = r#"
struct AirUniforms {
    cam_origin: vec4<f32>,
    cam_forward: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    light_dir_amb_r: vec4<f32>,
    light_rad_amb_g: vec4<f32>,
    dims: vec4<u32>,
    misc: vec4<f32>,
};

struct GaussianAirPacketGpu {
    center_extinction: vec4<f32>,
    inv_sigma_anisotropy: vec4<f32>,
    orientation_xyzw: vec4<f32>,
    scatter_albedo_mass: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_air: AirUniforms;
@group(0) @binding(1) var<storage, read> packets: array<GaussianAirPacketGpu>;
@group(0) @binding(2) var<storage, read> depth_t_max: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_radiance_trans: array<vec4<f32>>;

const SUPPORT_RADIUS_SQ: f32 = 9.0;
const INV_FOUR_PI: f32 = 0.07957747154594767;
const SQRT_PI_OVER_2: f32 = 1.2533141373155;
const FRAC_1_SQRT_2: f32 = 0.7071067811865476;
const TRANSMITTANCE_CUTOFF: f32 = 1e-5;
const MAX_OPTICAL_DEPTH: f32 = 88.0;
const MAX_HG_ANISOTROPY: f32 = 0.99;
const MAX_TILE_HITS: u32 = 256u;
const LOCAL_SORT_CAP: u32 = 48u;

var<workgroup> wg_hit_idx: array<u32, 256>;
var<workgroup> wg_hit_t_proj: array<f32, 256>;
var<workgroup> wg_hit_t_near: array<f32, 256>;
var<workgroup> wg_hit_count: atomic<u32>;
var<workgroup> wg_tile_t_max_bits: atomic<u32>;
var<workgroup> wg_tile_center_dir: vec3<f32>;
var<workgroup> wg_tile_cos_half: f32;
var<workgroup> wg_tile_sin_half: f32;
var<workgroup> wg_tile_t_max: f32;
var<workgroup> wg_tile_count: u32;
var<workgroup> wg_tile_overflow: u32;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn is_finite_vec3(v: vec3<f32>) -> bool {
    return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z);
}

fn is_finite_vec4(v: vec4<f32>) -> bool {
    return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z) && is_finite_f32(v.w);
}

fn sanitize_nonneg(x: f32) -> f32 {
    if (is_finite_f32(x) && x > 0.0) {
        return x;
    }
    return 0.0;
}

fn sanitize_hg(g: f32) -> f32 {
    if (is_finite_f32(g)) {
        return clamp(g, -MAX_HG_ANISOTROPY, MAX_HG_ANISOTROPY);
    }
    return 0.0;
}

fn henyey_greenstein_phase(cos_theta: f32, anisotropy_g: f32) -> f32 {
    let g = sanitize_hg(anisotropy_g);
    var mu = 0.0;
    if (is_finite_f32(cos_theta)) {
        mu = clamp(cos_theta, -1.0, 1.0);
    }
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * mu, 1e-6);
    let phase = (1.0 - g2) * INV_FOUR_PI / (denom * sqrt(denom));
    return sanitize_nonneg(phase);
}

fn erfc_pos(x_in: f32) -> f32 {
    let x = max(x_in, 0.0);
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t * (0.254829592
        + t * (-0.284496736
            + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return clamp(poly * exp(-x * x), 0.0, 1.0);
}

fn erf_diff(lo: f32, hi: f32) -> f32 {
    if (lo >= 0.0) {
        return max(erfc_pos(lo) - erfc_pos(hi), 0.0);
    } else if (hi <= 0.0) {
        return max(erfc_pos(-hi) - erfc_pos(-lo), 0.0);
    } else {
        return max((1.0 - erfc_pos(hi)) + (1.0 - erfc_pos(-lo)), 0.0);
    }
}

fn quat_conj_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qc = vec3<f32>(-q.x, -q.y, -q.z);
    let t = 2.0 * cross(qc, v);
    return v + q.w * t + cross(qc, t);
}

fn camera_ray_dir_raw(px: u32, py: u32) -> vec3<f32> {
    let w = max(f32(u_air.dims.x), 1.0);
    let h = max(f32(u_air.dims.y), 1.0);
    let u = ((f32(px) + 0.5) / w) * 2.0 - 1.0;
    let v = 1.0 - ((f32(py) + 0.5) / h) * 2.0;
    return u_air.cam_forward.xyz
        + u_air.cam_right.xyz * (u * u_air.cam_right.w)
        + u_air.cam_up.xyz * (v * u_air.cam_up.w);
}

fn normalize_checked(v: vec3<f32>) -> vec4<f32> {
    if (!is_finite_vec3(v)) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let len_sq = dot(v, v);
    if (!is_finite_f32(len_sq) || len_sq <= 1e-12) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    return vec4<f32>(v * inverseSqrt(len_sq), 1.0);
}

fn normalize_quat_checked(q: vec4<f32>) -> vec4<f32> {
    if (!is_finite_vec4(q)) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let len_sq = dot(q, q);
    if (!is_finite_f32(len_sq) || len_sq <= 1e-8) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    return q * inverseSqrt(len_sq);
}

// Returns vec3(t_mid, optical_depth, 1.0) on hit, or vec3(0.0, 0.0, 0.0) when culled/invalid.
fn clip_and_integrate_packet(
    pkt: GaussianAirPacketGpu,
    origin: vec3<f32>,
    dir: vec3<f32>,
    t_max: f32,
) -> vec3<f32> {
    let peak_extinction = pkt.center_extinction.w;
    if (!is_finite_f32(peak_extinction) || peak_extinction <= 0.0) {
        return vec3<f32>(0.0);
    }
    let center = pkt.center_extinction.xyz;
    let inv_sigma = pkt.inv_sigma_anisotropy.xyz;
    if (!is_finite_vec3(center) || !is_finite_vec3(inv_sigma)) {
        return vec3<f32>(0.0);
    }
    if (min(min(inv_sigma.x, inv_sigma.y), inv_sigma.z) <= 0.0) {
        return vec3<f32>(0.0);
    }
    let q = normalize_quat_checked(pkt.orientation_xyzw);
    if (dot(q, q) <= 0.5) {
        return vec3<f32>(0.0);
    }
    let delta = origin - center;
    if (!is_finite_vec3(delta)) {
        return vec3<f32>(0.0);
    }
    let o_s = quat_conj_rotate(q, delta) * inv_sigma;
    let d_s = quat_conj_rotate(q, dir) * inv_sigma;
    if (!is_finite_vec3(o_s) || !is_finite_vec3(d_s)) {
        return vec3<f32>(0.0);
    }

    let a = dot(d_s, d_s);
    if (!is_finite_f32(a)) {
        return vec3<f32>(0.0);
    }
    if (a <= 1e-16) {
        let m_sq = dot(o_s, o_s);
        if (!is_finite_f32(m_sq) || m_sq >= SUPPORT_RADIUS_SQ) {
            return vec3<f32>(0.0);
        }
        let atten = exp(-0.5 * m_sq);
        if (!is_finite_f32(atten) || atten <= 0.0) {
            return vec3<f32>(0.0);
        }
        let od = min(peak_extinction * t_max * atten, MAX_OPTICAL_DEPTH);
        if (od > 0.0) {
            return vec3<f32>(0.5 * t_max, od, 1.0);
        }
        return vec3<f32>(0.0);
    }

    let inv_a = 1.0 / a;
    let t_closest = -dot(o_s, d_s) * inv_a;
    if (!is_finite_f32(t_closest)) {
        return vec3<f32>(0.0);
    }
    let closest = o_s + d_s * t_closest;
    let d_perp_sq = dot(closest, closest);
    if (!is_finite_f32(d_perp_sq) || d_perp_sq >= SUPPORT_RADIUS_SQ) {
        return vec3<f32>(0.0);
    }

    let half_chord = sqrt(max((SUPPORT_RADIUS_SQ - d_perp_sq) * inv_a, 0.0));
    let t0 = max(t_closest - half_chord, 0.0);
    let t1 = min(t_closest + half_chord, t_max);
    if (!(t1 > t0)) {
        return vec3<f32>(0.0);
    }

    let length_m = t1 - t0;
    let d_s_len = sqrt(a);
    let span = length_m * d_s_len;
    var integral_m = 0.0;
    if (span < 1e-4) {
        let midpoint = o_s + d_s * (0.5 * (t0 + t1));
        integral_m = length_m * exp(-0.5 * dot(midpoint, midpoint));
    } else {
        let inv_d_s_len = 1.0 / d_s_len;
        let axial = (t0 - t_closest) * d_s_len;
        let lo = axial * FRAC_1_SQRT_2;
        let hi = (axial + span) * FRAC_1_SQRT_2;
        integral_m = inv_d_s_len * SQRT_PI_OVER_2 * exp(-0.5 * d_perp_sq) * erf_diff(lo, hi);
    }
    let clamped_integral = clamp(integral_m, 0.0, length_m);
    if (!is_finite_f32(clamped_integral) || clamped_integral <= 0.0) {
        return vec3<f32>(0.0);
    }
    let od = min(peak_extinction * clamped_integral, MAX_OPTICAL_DEPTH);
    if (od > 0.0) {
        return vec3<f32>(t0 + 0.5 * length_m, od, 1.0);
    }
    return vec3<f32>(0.0);
}

fn packet_cmp_fields(idx_a: u32, idx_b: u32) -> i32 {
    let a = packets[idx_a];
    let b = packets[idx_b];
    if (a.center_extinction.x != b.center_extinction.x) { return select(-1, 1, a.center_extinction.x > b.center_extinction.x); }
    if (a.center_extinction.y != b.center_extinction.y) { return select(-1, 1, a.center_extinction.y > b.center_extinction.y); }
    if (a.center_extinction.z != b.center_extinction.z) { return select(-1, 1, a.center_extinction.z > b.center_extinction.z); }
    if (a.center_extinction.w != b.center_extinction.w) { return select(-1, 1, a.center_extinction.w > b.center_extinction.w); }
    if (a.inv_sigma_anisotropy.x != b.inv_sigma_anisotropy.x) { return select(-1, 1, a.inv_sigma_anisotropy.x > b.inv_sigma_anisotropy.x); }
    if (a.inv_sigma_anisotropy.y != b.inv_sigma_anisotropy.y) { return select(-1, 1, a.inv_sigma_anisotropy.y > b.inv_sigma_anisotropy.y); }
    if (a.inv_sigma_anisotropy.z != b.inv_sigma_anisotropy.z) { return select(-1, 1, a.inv_sigma_anisotropy.z > b.inv_sigma_anisotropy.z); }
    if (a.inv_sigma_anisotropy.w != b.inv_sigma_anisotropy.w) { return select(-1, 1, a.inv_sigma_anisotropy.w > b.inv_sigma_anisotropy.w); }
    if (a.orientation_xyzw.x != b.orientation_xyzw.x) { return select(-1, 1, a.orientation_xyzw.x > b.orientation_xyzw.x); }
    if (a.orientation_xyzw.y != b.orientation_xyzw.y) { return select(-1, 1, a.orientation_xyzw.y > b.orientation_xyzw.y); }
    if (a.orientation_xyzw.z != b.orientation_xyzw.z) { return select(-1, 1, a.orientation_xyzw.z > b.orientation_xyzw.z); }
    if (a.orientation_xyzw.w != b.orientation_xyzw.w) { return select(-1, 1, a.orientation_xyzw.w > b.orientation_xyzw.w); }
    if (a.scatter_albedo_mass.x != b.scatter_albedo_mass.x) { return select(-1, 1, a.scatter_albedo_mass.x > b.scatter_albedo_mass.x); }
    if (a.scatter_albedo_mass.y != b.scatter_albedo_mass.y) { return select(-1, 1, a.scatter_albedo_mass.y > b.scatter_albedo_mass.y); }
    if (a.scatter_albedo_mass.z != b.scatter_albedo_mass.z) { return select(-1, 1, a.scatter_albedo_mass.z > b.scatter_albedo_mass.z); }
    if (a.scatter_albedo_mass.w != b.scatter_albedo_mass.w) { return select(-1, 1, a.scatter_albedo_mass.w > b.scatter_albedo_mass.w); }
    return 0;
}

fn hit_order_cmp(ta: f32, oda: f32, ia: u32, tb: f32, odb: f32, ib: u32) -> i32 {
    if (ta != tb) { return select(-1, 1, ta > tb); }
    if (oda != odb) { return select(-1, 1, oda > odb); }
    if (ia == ib) { return 0; }
    let fc = packet_cmp_fields(ia, ib);
    if (fc != 0) { return fc; }
    return select(-1, 1, ia > ib);
}

// Returns vec3(d_along, t_near_bound, hit_flag) where t_mid >= t_near_bound for all rays in the tile.
fn sphere_hits_tile_cone(
    pkt: GaussianAirPacketGpu,
    origin: vec3<f32>,
    c_dir: vec3<f32>,
    cos_a: f32,
    sin_a: f32,
    tile_t_max: f32,
) -> vec3<f32> {
    let peak_ext = pkt.center_extinction.w;
    if (!is_finite_f32(peak_ext) || peak_ext <= 0.0) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let center = pkt.center_extinction.xyz;
    let inv_s = pkt.inv_sigma_anisotropy.xyz;
    if (!is_finite_vec3(center) || !is_finite_vec3(inv_s)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let min_inv_s = min(min(inv_s.x, inv_s.y), inv_s.z);
    if (min_inv_s <= 0.0) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let q = normalize_quat_checked(pkt.orientation_xyzw);
    if (dot(q, q) <= 0.5) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let v = center - origin;
    if (!is_finite_vec3(v)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let r_sphere = (3.0 / min_inv_s) * 1.001 + 1e-4;
    if (!is_finite_f32(r_sphere)) {
        return vec3<f32>(dot(v, c_dir), 0.0, 1.0);
    }
    let d_along = dot(v, c_dir);
    // Cheap bounding-sphere rejection first before oriented ellipsoid extent.
    if (d_along + r_sphere <= 0.0) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    if (d_along - r_sphere >= tile_t_max) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let d_sq = dot(v, v);
    var t_near_cone = 0.0;
    if (cos_a > 0.0 && d_sq > r_sphere * r_sphere) {
        let d_perp = sqrt(max(d_sq - d_along * d_along, 0.0));
        if (d_along * cos_a + d_perp * sin_a < 0.0) {
            return vec3<f32>(0.0, 0.0, 0.0);
        }
        if (d_perp * cos_a - d_along * sin_a > r_sphere) {
            return vec3<f32>(0.0, 0.0, 0.0);
        }
        t_near_cone = max(sqrt(d_sq) - r_sphere, 0.0);
    }
    // Tighter oriented ellipsoid half-extent along c_dir for depth rejection & t_near bound.
    let c_local = quat_conj_rotate(q, c_dir);
    let semi_3s = vec3<f32>(3.0 / inv_s.x, 3.0 / inv_s.y, 3.0 / inv_s.z);
    let r_along = length(c_local * semi_3s) * 1.001 + 1e-4;
    let r_depth = min(r_sphere, r_along * max(cos_a, 0.0) + r_sphere * max(sin_a, 0.0) + 1e-4);
    if (d_along + r_depth <= 0.0 || d_along - r_depth >= tile_t_max) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let t_near = max(d_along - r_depth, 0.0);
    if (cos_a > 0.0 && d_sq > r_sphere * r_sphere) {
        t_near_cone = min(t_near, t_near_cone);
    }
    return vec3<f32>(d_along, t_near_cone, 1.0);
}

fn accumulate_radiance(
    pkt: GaussianAirPacketGpu,
    od: f32,
    ray_dir: vec3<f32>,
    has_light: bool,
    to_light: vec3<f32>,
    light_rgb: vec3<f32>,
    ambient_fill_rgb: vec3<f32>,
    trans_io: ptr<function, f32>,
    inscatter_io: ptr<function, vec3<f32>>,
) {
    var t_seg = 0.0;
    if (od < MAX_OPTICAL_DEPTH) {
        t_seg = clamp(exp(-od), 0.0, 1.0);
    }
    let one_minus_t = clamp(1.0 - t_seg, 0.0, 1.0);
    var phase = 0.0;
    if (has_light) {
        phase = henyey_greenstein_phase(dot(ray_dir, to_light), pkt.inv_sigma_anisotropy.w);
    }
    let albedo = vec3<f32>(
        sanitize_nonneg(pkt.scatter_albedo_mass.x),
        sanitize_nonneg(pkt.scatter_albedo_mass.y),
        sanitize_nonneg(pkt.scatter_albedo_mass.z),
    );
    let incident = light_rgb * phase + ambient_fill_rgb;
    let contrib = (*trans_io) * one_minus_t * albedo * incident;
    let safe_contrib = vec3<f32>(
        sanitize_nonneg(contrib.x),
        sanitize_nonneg(contrib.y),
        sanitize_nonneg(contrib.z),
    );
    *inscatter_io = (*inscatter_io) + safe_contrib;
    *trans_io = clamp((*trans_io) * t_seg, 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let width = u_air.dims.x;
    let height = u_air.dims.y;
    let packet_count = u_air.dims.z;
    let px = gid.x;
    let py = gid.y;
    let in_bounds = (px < width) && (py < height);
    let pixel_idx = py * width + px;

    var t_max = 0.0;
    if (in_bounds) {
        let raw_t = depth_t_max[pixel_idx];
        if (is_finite_f32(raw_t) && raw_t > 0.0) {
            t_max = raw_t;
        }
    }

    if (tid == 0u) {
        atomicStore(&wg_hit_count, 0u);
        atomicStore(&wg_tile_t_max_bits, 0u);
        let x0 = wg_id.x * 16u;
        let x1 = min(x0 + 15u, max(width, 1u) - 1u);
        let y0 = wg_id.y * 16u;
        let y1 = min(y0 + 15u, max(height, 1u) - 1u);
        let d00 = normalize_checked(camera_ray_dir_raw(x0, y0)).xyz;
        let d10 = normalize_checked(camera_ray_dir_raw(x1, y0)).xyz;
        let d01 = normalize_checked(camera_ray_dir_raw(x0, y1)).xyz;
        let d11 = normalize_checked(camera_ray_dir_raw(x1, y1)).xyz;
        let c_res = normalize_checked(d00 + d10 + d01 + d11);
        let c_dir = select(vec3<f32>(0.0, 0.0, 1.0), c_res.xyz, c_res.w > 0.5);
        let cos_min = min(min(dot(c_dir, d00), dot(c_dir, d10)), min(dot(c_dir, d01), dot(c_dir, d11)));
        let cos_half = clamp(cos_min - 1e-4, -1.0, 1.0);
        wg_tile_center_dir = c_dir;
        wg_tile_cos_half = cos_half;
        wg_tile_sin_half = sqrt(max(1.0 - cos_half * cos_half, 0.0));
        wg_tile_count = 0u;
        wg_tile_overflow = 0u;
    }
    workgroupBarrier();

    if (in_bounds && t_max > 0.0) {
        atomicMax(&wg_tile_t_max_bits, bitcast<u32>(t_max));
    }
    workgroupBarrier();

    if (tid == 0u) {
        wg_tile_t_max = bitcast<f32>(atomicLoad(&wg_tile_t_max_bits));
    }
    workgroupBarrier();

    let origin = u_air.cam_origin.xyz;
    let c_dir = wg_tile_center_dir;
    let cos_a = wg_tile_cos_half;
    let sin_a = wg_tile_sin_half;
    let tile_t_max = wg_tile_t_max;
    let origin_valid = is_finite_vec3(origin);

    if (tile_t_max > 0.0 && packet_count > 0u && origin_valid) {
        var idx = tid;
        loop {
            if (idx >= packet_count) {
                break;
            }
            let res = sphere_hits_tile_cone(packets[idx], origin, c_dir, cos_a, sin_a, tile_t_max);
            if (res.z > 0.5) {
                let slot = atomicAdd(&wg_hit_count, 1u);
                if (slot < MAX_TILE_HITS) {
                    wg_hit_idx[slot] = idx;
                    wg_hit_t_proj[slot] = res.x;
                    wg_hit_t_near[slot] = res.y;
                }
            }
            idx = idx + 256u;
        }
    }
    workgroupBarrier();

    if (tid == 0u) {
        let total = atomicLoad(&wg_hit_count);
        if (total > MAX_TILE_HITS) {
            wg_tile_overflow = 1u;
            wg_tile_count = MAX_TILE_HITS;
        } else {
            wg_tile_overflow = 0u;
            wg_tile_count = total;
        }
    }
    workgroupBarrier();

    let n = wg_tile_count;
    let overflow = wg_tile_overflow != 0u;

    if (n == 0u && !overflow) {
        if (in_bounds) {
            out_radiance_trans[pixel_idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
        return;
    }

    // Parallel bitonic sort of tile hit list by projected depth when no overflow occurred.
    if (!overflow && n > 1u) {
        var m = 1u;
        loop {
            if (m >= n) {
                break;
            }
            m = m << 1u;
        }
        if (tid >= n && tid < m) {
            wg_hit_t_proj[tid] = 3.4028234e38;
            wg_hit_t_near[tid] = 3.4028234e38;
            wg_hit_idx[tid] = 0xffffffffu;
        }
        workgroupBarrier();
        var k = 2u;
        loop {
            if (k > m) {
                break;
            }
            var j = k >> 1u;
            loop {
                if (j == 0u) {
                    break;
                }
                if (tid < m) {
                    let partner = tid ^ j;
                    if (partner > tid) {
                        let ascending = (tid & k) == 0u;
                        let ta = wg_hit_t_proj[tid];
                        let tb = wg_hit_t_proj[partner];
                        let ia = wg_hit_idx[tid];
                        let ib = wg_hit_idx[partner];
                        let na = wg_hit_t_near[tid];
                        let nb = wg_hit_t_near[partner];
                        let swap_needed = select(
                            (ta < tb) || (ta == tb && ia < ib),
                            (ta > tb) || (ta == tb && ia > ib),
                            ascending,
                        );
                        if (swap_needed) {
                            wg_hit_t_proj[tid] = tb;
                            wg_hit_t_proj[partner] = ta;
                            wg_hit_t_near[tid] = nb;
                            wg_hit_t_near[partner] = na;
                            wg_hit_idx[tid] = ib;
                            wg_hit_idx[partner] = ia;
                        }
                    }
                }
                workgroupBarrier();
                j = j >> 1u;
            }
            k = k << 1u;
        }
    }

    if (!in_bounds) {
        return;
    }
    if (t_max <= 0.0 || !origin_valid || packet_count == 0u) {
        out_radiance_trans[pixel_idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }

    let dir_res = normalize_checked(camera_ray_dir_raw(px, py));
    if (dir_res.w <= 0.5) {
        out_radiance_trans[pixel_idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }
    let dir = dir_res.xyz;

    let l_res = normalize_checked(u_air.light_dir_amb_r.xyz);
    let has_light = l_res.w > 0.5;
    let to_light = l_res.xyz;
    let light_rgb = vec3<f32>(
        sanitize_nonneg(u_air.light_rad_amb_g.x),
        sanitize_nonneg(u_air.light_rad_amb_g.y),
        sanitize_nonneg(u_air.light_rad_amb_g.z),
    );
    let ambient_fill_rgb = vec3<f32>(
        sanitize_nonneg(u_air.light_dir_amb_r.w) * INV_FOUR_PI,
        sanitize_nonneg(u_air.light_rad_amb_g.w) * INV_FOUR_PI,
        sanitize_nonneg(u_air.misc.x) * INV_FOUR_PI,
    );

    var trans = 1.0;
    var inscatter = vec3<f32>(0.0);
    var need_exact_peel = overflow;

    if (!overflow) {
        var prev_t = -1.0;
        var prev_od = -1.0;
        var prev_idx = 0u;
        var has_prev = false;
        for (var i = 0u; i < n; i = i + 1u) {
            let p_idx = wg_hit_idx[i];
            if (p_idx == 0xffffffffu) {
                continue;
            }
            let pkt = packets[p_idx];
            let hit = clip_and_integrate_packet(pkt, origin, dir, t_max);
            if (hit.z <= 0.5) {
                continue;
            }
            if (has_prev && hit_order_cmp(hit.x, hit.y, p_idx, prev_t, prev_od, prev_idx) < 0) {
                need_exact_peel = true;
                break;
            }
            accumulate_radiance(pkt, hit.y, dir, has_light, to_light, light_rgb, ambient_fill_rgb, &trans, &inscatter);
            prev_t = hit.x;
            prev_od = hit.y;
            prev_idx = p_idx;
            has_prev = true;
            if (trans <= TRANSMITTANCE_CUTOFF) {
                // Only early-exit when no unvisited tile packet can start in front of prev_t.
                var tail_can_precede = false;
                for (var j = i + 1u; j < n; j = j + 1u) {
                    if (wg_hit_t_near[j] <= prev_t) {
                        tail_can_precede = true;
                        break;
                    }
                }
                if (tail_can_precede) {
                    need_exact_peel = true;
                }
                break;
            }
        }
    }

    // Fast single-pass sorted insertion (up to LOCAL_SORT_CAP = 48 active hits) avoids O(n^2)
    // re-evaluation when overlapping ellipsoids invert per-pixel t_mid vs tile t_proj.
    var need_deep_peel = overflow;
    if (need_exact_peel && !overflow) {
        var local_t: array<f32, 48>;
        var local_od: array<f32, 48>;
        var local_idx: array<u32, 48>;
        var local_count = 0u;
        var local_overflow = false;

        for (var i = 0u; i < n; i = i + 1u) {
            let p_idx = wg_hit_idx[i];
            if (p_idx == 0xffffffffu) {
                continue;
            }
            let hit = clip_and_integrate_packet(packets[p_idx], origin, dir, t_max);
            if (hit.z <= 0.5) {
                continue;
            }
            if (local_count < LOCAL_SORT_CAP) {
                var pos = local_count;
                loop {
                    if (pos == 0u) {
                        break;
                    }
                    if (hit_order_cmp(hit.x, hit.y, p_idx, local_t[pos - 1u], local_od[pos - 1u], local_idx[pos - 1u]) >= 0) {
                        break;
                    }
                    local_t[pos] = local_t[pos - 1u];
                    local_od[pos] = local_od[pos - 1u];
                    local_idx[pos] = local_idx[pos - 1u];
                    pos = pos - 1u;
                }
                local_t[pos] = hit.x;
                local_od[pos] = hit.y;
                local_idx[pos] = p_idx;
                local_count = local_count + 1u;
            } else {
                local_overflow = true;
                let last = LOCAL_SORT_CAP - 1u;
                if (hit_order_cmp(hit.x, hit.y, p_idx, local_t[last], local_od[last], local_idx[last]) < 0) {
                    var pos = last;
                    loop {
                        if (pos == 0u) {
                            break;
                        }
                        if (hit_order_cmp(hit.x, hit.y, p_idx, local_t[pos - 1u], local_od[pos - 1u], local_idx[pos - 1u]) >= 0) {
                            break;
                        }
                        local_t[pos] = local_t[pos - 1u];
                        local_od[pos] = local_od[pos - 1u];
                        local_idx[pos] = local_idx[pos - 1u];
                        pos = pos - 1u;
                    }
                    local_t[pos] = hit.x;
                    local_od[pos] = hit.y;
                    local_idx[pos] = p_idx;
                }
            }
        }

        trans = 1.0;
        inscatter = vec3<f32>(0.0);
        for (var i = 0u; i < local_count; i = i + 1u) {
            accumulate_radiance(packets[local_idx[i]], local_od[i], dir, has_light, to_light, light_rgb, ambient_fill_rgb, &trans, &inscatter);
            if (trans <= TRANSMITTANCE_CUTOFF) {
                break;
            }
        }
        if (local_overflow && trans > TRANSMITTANCE_CUTOFF) {
            need_deep_peel = true;
        }
    }

    // Exact front-to-back depth peel fallback (bounded at MAX_TILE_HITS = 256 nearest hits)
    // triggered only on tile overflow (>256) or >32 transparent active hits on one pixel.
    if (need_deep_peel) {
        trans = 1.0;
        inscatter = vec3<f32>(0.0);
        let scan_count = select(n, packet_count, overflow);
        var has_cursor = false;
        var cur_t = 0.0;
        var cur_od = 0.0;
        var cur_idx = 0u;
        for (var step = 0u; step < MAX_TILE_HITS; step = step + 1u) {
            if (trans <= TRANSMITTANCE_CUTOFF) {
                break;
            }
            var found = false;
            var best_t = 0.0;
            var best_od = 0.0;
            var best_idx = 0u;
            for (var j = 0u; j < scan_count; j = j + 1u) {
                let p_idx = select(wg_hit_idx[j], j, overflow);
                if (p_idx == 0xffffffffu) {
                    continue;
                }
                let hit = clip_and_integrate_packet(packets[p_idx], origin, dir, t_max);
                if (hit.z <= 0.5) {
                    continue;
                }
                if (has_cursor && hit_order_cmp(hit.x, hit.y, p_idx, cur_t, cur_od, cur_idx) <= 0) {
                    continue;
                }
                if (!found || hit_order_cmp(hit.x, hit.y, p_idx, best_t, best_od, best_idx) < 0) {
                    found = true;
                    best_t = hit.x;
                    best_od = hit.y;
                    best_idx = p_idx;
                }
            }
            if (!found) {
                break;
            }
            accumulate_radiance(packets[best_idx], best_od, dir, has_light, to_light, light_rgb, ambient_fill_rgb, &trans, &inscatter);
            has_cursor = true;
            cur_t = best_t;
            cur_od = best_od;
            cur_idx = best_idx;
        }
    }

    let safe_t = select(1.0, clamp(trans, 0.0, 1.0), is_finite_f32(trans));
    out_radiance_trans[pixel_idx] = vec4<f32>(
        sanitize_nonneg(inscatter.x),
        sanitize_nonneg(inscatter.y),
        sanitize_nonneg(inscatter.z),
        safe_t,
    );
}
"#;

/// Resident wgpu 30 compute runner for [`WGSL_GAUSSIAN_AIR_PASS`].
///
/// Allocates all buffers, bind group, compute pipeline, and optional timestamp query resources
/// once at construction; steady-state dispatches perform zero allocations and zero rebuilds.
#[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
pub struct GaussianAirGpuRunner {
    width: u32,
    height: u32,
    pixel_count: usize,
    max_packets: u32,
    uniform_buf: wgpu::Buffer,
    packets_buf: wgpu::Buffer,
    depth_buf: wgpu::Buffer,
    output_buf: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    timing_queries: Option<wgpu::QuerySet>,
    timing_resolve: Option<wgpu::Buffer>,
    timing_staging: Option<wgpu::Buffer>,
}

impl std::fmt::Debug for GaussianAirGpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GaussianAirGpuRunner")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("max_packets", &self.max_packets)
            .field("has_timestamp_queries", &self.timing_queries.is_some())
            .finish()
    }
}

#[allow(dead_code)] // Re-exported in atmosphere.rs during Wave 4 integration.
impl GaussianAirGpuRunner {
    /// Allocate all resident buffers, bind group, pipeline, and optional timestamp queries.
    #[must_use]
    pub fn new(device: &wgpu::Device, width: u32, height: u32, max_packets: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let cap = max_packets.max(1);
        let pixel_count = (w as usize) * (h as usize);

        let zero_uniforms = GaussianAirUniforms::zeroed();
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gaussian_air_uniforms"),
            contents: bytemuck::bytes_of(&zero_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let packets_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_air_packets_64b"),
            size: (cap as u64) * (std::mem::size_of::<GaussianAirPacketGpu>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let depth_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_air_depth_t_max"),
            size: (pixel_count as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let output_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_air_output_radiance_trans"),
            size: (pixel_count as u64) * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaussian_air_pass_wgsl"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(WGSL_GAUSSIAN_AIR_PASS)),
        });

        let entry = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gaussian_air_bgl"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gaussian_air_pipeline_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gaussian_air_pass_pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gaussian_air_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: packets_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: depth_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output_buf.as_entire_binding(),
                },
            ],
        });

        let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (timing_queries, timing_resolve, timing_staging) = if has_ts {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("gaussian_air_timing_queries"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            });
            let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gaussian_air_timing_resolve"),
                size: 16,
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
            width: w,
            height: h,
            pixel_count,
            max_packets: cap,
            uniform_buf,
            packets_buf,
            depth_buf,
            output_buf,
            pipeline,
            bind_group,
            timing_queries,
            timing_resolve,
            timing_staging,
        }
    }

    #[must_use]
    pub fn has_timestamp_queries(&self) -> bool {
        self.timing_queries.is_some()
    }

    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        (std::mem::size_of::<GaussianAirUniforms>() as u64)
            + (self.max_packets as u64) * (std::mem::size_of::<GaussianAirPacketGpu>() as u64)
            + (self.pixel_count as u64) * 20
    }

    /// Update camera and lighting uniforms without rebuilding pipeline or bind groups.
    pub fn set_uniforms(&self, queue: &wgpu::Queue, uniforms: &GaussianAirUniforms) {
        debug_assert!(uniforms.dims[2] <= self.max_packets);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));
    }

    /// Upload packed 64-byte [`GaussianAirPacketGpu`] packets into the resident storage buffer.
    pub fn upload_packets(&self, queue: &wgpu::Queue, packets: &[GaussianAirPacketGpu]) {
        assert!(
            packets.len() <= self.max_packets as usize,
            "packet count {} exceeds runner capacity {}",
            packets.len(),
            self.max_packets
        );
        if !packets.is_empty() {
            queue.write_buffer(&self.packets_buf, 0, bytemuck::cast_slice(packets));
        }
    }

    /// Upload per-pixel opaque hit distance `t_max_m`.
    pub fn upload_depth_t_max(&self, queue: &wgpu::Queue, t_max_m: &[f32]) {
        assert_eq!(t_max_m.len(), self.pixel_count);
        queue.write_buffer(&self.depth_buf, 0, bytemuck::cast_slice(t_max_m));
    }

    /// Encode one `16×16` workgroup compute dispatch with zero allocations.
    pub fn encode_pass(&self, encoder: &mut wgpu::CommandEncoder, timed: bool) {
        let ts = if timed {
            self.timing_queries
                .as_ref()
                .map(|qs| wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                })
        } else {
            None
        };
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gaussian_air_pass"),
                timestamp_writes: ts,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(16), self.height.div_ceil(16), 1);
        }
        if timed {
            if let (Some(qs), Some(resolve), Some(staging)) = (
                self.timing_queries.as_ref(),
                self.timing_resolve.as_ref(),
                self.timing_staging.as_ref(),
            ) {
                encoder.resolve_query_set(qs, 0..2, resolve, 0);
                encoder.copy_buffer_to_buffer(resolve, 0, staging, 0, 16);
            }
        }
    }

    /// Submit one dispatch and return hardware GPU pass time in milliseconds when `TIMESTAMP_QUERY` is available.
    pub fn dispatch_timed(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f64> {
        let timed = self.timing_queries.is_some();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gaussian_air_timed_dispatch"),
        });
        self.encode_pass(&mut encoder, timed);
        queue.submit(std::iter::once(encoder.finish()));

        if !timed {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            return None;
        }
        let staging = self.timing_staging.as_ref()?;
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let ok = rx.recv().ok()?.is_ok();
        if !ok {
            staging.unmap();
            return None;
        }
        let ms = {
            let Ok(data) = slice.get_mapped_range() else {
                staging.unmap();
                return None;
            };
            let ticks: &[u64] = bytemuck::cast_slice(&data);
            let period_ns = queue.get_timestamp_period() as f64;
            let dt = ticks[1].saturating_sub(ticks[0]) as f64;
            (dt * period_ns) / 1_000_000.0
        };
        staging.unmap();
        Some(ms)
    }

    /// Read back packed `vec4(inscatter.r, inscatter.g, inscatter.b, transmittance)` (verification/tests).
    #[must_use]
    pub fn readback_output(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<[f32; 4]> {
        let size = (self.pixel_count as u64) * 16;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_air_readback_tmp"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gaussian_air_readback_enc"),
        });
        encoder.copy_buffer_to_buffer(&self.output_buf, 0, &staging, 0, size);
        queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let ok = rx.recv().expect("map_async channel dropped").is_ok();
        assert!(ok, "gaussian_air readback map failed");
        let out = {
            let data = slice.get_mapped_range().expect("mapped range");
            let vals: &[[f32; 4]] = bytemuck::cast_slice(&data);
            vals.to_vec()
        };
        staging.unmap();
        out
    }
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

    fn gaussian_air_create_test_device() -> Option<(wgpu::Device, wgpu::Queue, wgpu::AdapterInfo)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        }))
        .ok()?;
        let info = adapter.get_info();
        let mut required_features = wgpu::Features::empty();
        if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let desc = wgpu::DeviceDescriptor {
            label: Some("gaussian_air_test_device"),
            required_features,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&desc)).ok()?;
        Some((device, queue, info))
    }

    #[test]
    fn gaussian_air_wgsl_naga_strict_validation() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        let module = wgpu::naga::front::wgsl::parse_str(WGSL_GAUSSIAN_AIR_PASS).unwrap_or_else(|e| {
            panic!(
                "WGSL_GAUSSIAN_AIR_PASS parse failed:\n{}",
                e.emit_to_string(WGSL_GAUSSIAN_AIR_PASS)
            )
        });
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .expect("WGSL_GAUSSIAN_AIR_PASS must pass strict Naga validation");
    }

    #[test]
    fn gaussian_air_gpu_parity_and_bench_1080p() {
        let Some((device, queue, info)) = gaussian_air_create_test_device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };

        // 1. CPU <-> GPU parity across normal, anisotropic, overlapping, poisoned, and ultra-dense packets.
        let vw = 64u32;
        let vh = 36u32;
        let vn = (vw * vh) as usize;
        let light = GaussianAirLight {
            to_light: [0.35, 0.25, 0.9],
            radiance_rgb: [3.2, 2.9, 2.4],
            ambient_rgb: [0.18, 0.21, 0.27],
        };
        let packets = vec![
            // Ahead anisotropic rotated haze
            make_packet(
                [-1.5, 0.4, 12.0],
                [2.2, 1.0, 1.4],
                Quat::from_rotation_y(0.55).normalize(),
                0.45,
                0.72,
                [0.92, 0.88, 0.84],
            ),
            // Overlapping near smoke + far sunlit beam (out-of-order center vs chord test)
            make_packet(
                [0.2, -0.1, 7.0],
                [0.9, 0.8, 1.1],
                Quat::from_rotation_x(0.3).normalize(),
                1.1,
                0.15,
                [0.2, 0.14, 0.12],
            ),
            make_packet(
                [0.2, -0.1, 10.5],
                [1.8, 1.8, 5.0],
                Quat::IDENTITY,
                0.35,
                0.8,
                [1.0, 0.82, 0.55],
            ),
            // Behind camera (must cull cleanly)
            make_packet(
                [0.0, 0.0, -6.0],
                [1.2, 1.2, 1.2],
                Quat::IDENTITY,
                2.0,
                0.5,
                [1.0, 1.0, 1.0],
            ),
            // Poisoned packets (NaN, Inf, zero quat, g = +-1)
            GaussianAirPacketGpu {
                center_extinction: [f32::NAN, 0.0, 8.0, 1.0],
                inv_sigma_anisotropy: [1.0, 1.0, 1.0, 1.0],
                orientation_xyzw: [0.0, 0.0, 0.0, 1.0],
                scatter_albedo_mass: [1.0, 1.0, 1.0, 1.0],
            },
            GaussianAirPacketGpu {
                center_extinction: [0.0, 0.0, 8.0, f32::INFINITY],
                inv_sigma_anisotropy: [1.0, 1.0, 1.0, -1.0],
                orientation_xyzw: [0.0, 0.0, 0.0, 1.0],
                scatter_albedo_mass: [f32::NAN, -2.0, f32::INFINITY, 1.0],
            },
            GaussianAirPacketGpu {
                center_extinction: [0.0, 0.0, 8.0, 1.0],
                inv_sigma_anisotropy: [1.0, 1.0, 1.0, 0.0],
                orientation_xyzw: [0.0, 0.0, 0.0, 0.0],
                scatter_albedo_mass: [1.0, 1.0, 1.0, 1.0],
            },
            make_packet(
                [3.0, 0.0, 11.0],
                [1.2, 1.2, 1.2],
                Quat::IDENTITY,
                0.5,
                1.0,
                [0.9, 0.85, 0.8],
            ),
            // Ultra-dense fog packet testing MAX_OPTICAL_DEPTH = 88.0 clamp -> trans == 0.0
            make_packet(
                [-4.5, -1.0, 10.0],
                [1.0, 1.0, 1.0],
                Quat::IDENTITY,
                1e38,
                0.25,
                [0.75, 0.8, 0.85],
            ),
        ];
        let uniforms = GaussianAirUniforms::from_camera(
            vw,
            vh,
            packets.len() as u32,
            Vec3::ZERO,
            Vec3::Z,
            Vec3::Y,
            55.0_f32.to_radians(),
            light,
        );
        let mut t_max = Vec::with_capacity(vn);
        let mut cpu_rays = Vec::with_capacity(vn);
        for py in 0..vh {
            for px in 0..vw {
                let d = if py == 0 && px == 0 {
                    f32::NAN
                } else if py == 0 && px == 1 {
                    0.0
                } else if py == 0 && px == 2 {
                    -5.0
                } else if py == 0 && px == 3 {
                    f32::INFINITY
                } else if px < vw / 4 {
                    8.5
                } else if px < vw / 2 {
                    11.5
                } else {
                    40.0
                };
                t_max.push(d);
                cpu_rays.push(GaussianAirRay {
                    origin_m: [0.0, 0.0, 0.0],
                    direction: uniforms.pixel_ray_direction(px, py),
                    t_max_m: d,
                });
            }
        }
        let mut cpu_t = vec![[0.0_f32; 3]; vn];
        let mut cpu_i = vec![[0.0_f32; 3]; vn];
        eval_gaussian_air_ray_batch(&packets, &cpu_rays, light, &mut cpu_t, &mut cpu_i);

        let runner = GaussianAirGpuRunner::new(&device, vw, vh, packets.len() as u32);
        runner.set_uniforms(&queue, &uniforms);
        runner.upload_packets(&queue, &packets);
        runner.upload_depth_t_max(&queue, &t_max);
        let _ = runner.dispatch_timed(&device, &queue);
        let gpu_out = runner.readback_output(&device, &queue);

        let mut max_trans_err = 0.0_f32;
        let mut max_insc_err = 0.0_f32;
        let mut max_insc_rel_err = 0.0_f32;
        let mut worst_insc_px = (0usize, 0.0_f32, [0.0_f32; 3], [0.0_f32; 4]);
        let mut non_finite = 0usize;
        for idx in 0..vn {
            let g = gpu_out[idx];
            if g.iter().any(|v| !v.is_finite()) {
                non_finite += 1;
                continue;
            }
            assert!((0.0..=1.0).contains(&g[3]), "trans out of [0,1] at px {idx}: {}", g[3]);
            max_trans_err = max_trans_err.max((g[3] - cpu_t[idx][0]).abs());
            for c in 0..3 {
                assert!(g[c] >= 0.0);
                let ae = (g[c] - cpu_i[idx][c]).abs();
                let re = ae / cpu_i[idx][c].max(1e-3);
                if ae > max_insc_err {
                    max_insc_err = ae;
                    worst_insc_px = (idx, re, cpu_i[idx], g);
                }
                max_insc_rel_err = max_insc_rel_err.max(re);
            }
        }
        assert_eq!(non_finite, 0, "GPU emitted non-finite values");
        if max_trans_err >= 2e-4 || max_insc_rel_err >= 1e-3 {
            let (wi, wre, wc, wg) = worst_insc_px;
            let wpx = wi % vw as usize;
            let wpy = wi / vw as usize;
            let wdir = normalize_vec3_checked(uniforms.pixel_ray_direction(wpx as u32, wpy as u32)).unwrap();
            eprintln!(
                "DIAG worst px=({wpx},{wpy}) t_max={} cpu_t={:.7} gpu_t={:.7} cpu_i={wc:?} gpu_i={wg:?} abs={max_insc_err:.3e} rel={wre:.3e}",
                t_max[wi], cpu_t[wi][0], wg[3]
            );
            for (pi, pkt) in packets.iter().enumerate() {
                if let Some((tm, od)) = clip_and_integrate_packet(pkt, Vec3::ZERO, wdir, t_max[wi]) {
                    eprintln!("  CPU hit pkt[{pi}]: t_mid={tm:.7} od={od:.7} ext={} albedo={:?}", pkt.center_extinction[3], &pkt.scatter_albedo_mass[..3]);
                }
            }
        }
        assert!(
            max_trans_err < 2e-4 && max_insc_rel_err < 1e-3,
            "CPU<->GPU parity drift: max_trans_err={max_trans_err:.3e}, max_insc_err={max_insc_err:.3e}, max_insc_rel_err={max_insc_rel_err:.3e}"
        );
        // Invalid t_max pixels yield exact (0, 0, 0, 1).
        for idx in 0..4 {
            assert_eq!(gpu_out[idx], [0.0, 0.0, 0.0, 1.0]);
        }

        // 2. Overflow > 256 nearest-256 exact peel test (1 near white + 259 distant black).
        let mut ov_packets = Vec::with_capacity(MAX_SORTED_HITS_PER_RAY + 4);
        for i in 0..(MAX_SORTED_HITS_PER_RAY + 3) {
            ov_packets.push(make_packet(
                [0.0, 0.0, 20.0 + i as f32 * 10.0],
                [1.0, 1.0, 1.0],
                Quat::IDENTITY,
                1.0,
                0.0,
                [0.0, 0.0, 0.0],
            ));
        }
        ov_packets.push(make_packet(
            [0.0, 0.0, 5.0],
            [1.0, 1.0, 1.0],
            Quat::IDENTITY,
            1.0,
            0.0,
            [1.0, 1.0, 1.0],
        ));
        let ov_light = GaussianAirLight {
            to_light: [0.0, 0.0, 1.0],
            radiance_rgb: [0.0; 3],
            ambient_rgb: [1.0; 3],
        };
        let ov_u = GaussianAirUniforms::from_camera(
            1,
            1,
            ov_packets.len() as u32,
            Vec3::ZERO,
            Vec3::Z,
            Vec3::Y,
            45.0_f32.to_radians(),
            ov_light,
        );
        let ov_runner = GaussianAirGpuRunner::new(&device, 1, 1, ov_packets.len() as u32);
        ov_runner.set_uniforms(&queue, &ov_u);
        ov_runner.upload_packets(&queue, &ov_packets);
        ov_runner.upload_depth_t_max(&queue, &[5000.0]);
        let _ = ov_runner.dispatch_timed(&device, &queue);
        let ov_gpu = ov_runner.readback_output(&device, &queue);
        let mut ov_cpu_t = [[0.0_f32; 3]; 1];
        let mut ov_cpu_i = [[0.0_f32; 3]; 1];
        eval_gaussian_air_ray_batch(
            &ov_packets,
            &[GaussianAirRay {
                origin_m: [0.0; 3],
                direction: ov_u.pixel_ray_direction(0, 0),
                t_max_m: 5000.0,
            }],
            ov_light,
            &mut ov_cpu_t,
            &mut ov_cpu_i,
        );
        assert!(
            (ov_gpu[0][0] - ov_cpu_i[0][0]).abs() < 1e-4 && ov_gpu[0][0] > 0.068,
            "overflow nearest-256 peel mismatch: gpu={:?} cpu={:?}",
            ov_gpu[0],
            ov_cpu_i[0]
        );

        // 3. Real Apple M5 Metal 1920x1080 gpu_ts benchmarks (256 packets: dense overlap & sparse haze).
        const BW: u32 = 1920;
        const BH: u32 = 1080;
        const N_PKTS: usize = 256;
        let run_bench_1080p = |label: &str, packets_in: &[GaussianAirPacketGpu]| {
            let bench_depth = vec![55.0_f32; (BW * BH) as usize];
            let bench_u = GaussianAirUniforms::from_camera(
                BW,
                BH,
                packets_in.len() as u32,
                Vec3::new(0.0, 2.0, -5.0),
                Vec3::Z,
                Vec3::Y,
                55.0_f32.to_radians(),
                light,
            );
            let bench_runner = GaussianAirGpuRunner::new(&device, BW, BH, packets_in.len() as u32);
            bench_runner.set_uniforms(&queue, &bench_u);
            bench_runner.upload_packets(&queue, packets_in);
            bench_runner.upload_depth_t_max(&queue, &bench_depth);

            // Active-clock warmup burst.
            let mut warm_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gaussian_air_warmup"),
            });
            for _ in 0..8 {
                bench_runner.encode_pass(&mut warm_enc, false);
            }
            queue.submit(std::iter::once(warm_enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());

            let mut gpu_ms = Vec::with_capacity(25);
            for _ in 0..25 {
                if let Some(ms) = bench_runner.dispatch_timed(&device, &queue) {
                    if ms > 0.0 {
                        gpu_ms.push(ms);
                    }
                }
            }
            gpu_ms.sort_by(f64::total_cmp);
            let resident_mib = bench_runner.resident_vram_bytes() as f64 / (1024.0 * 1024.0);
            if !gpu_ms.is_empty() {
                let min = gpu_ms[0];
                let p50 = gpu_ms[gpu_ms.len() / 2];
                let p99 = gpu_ms[gpu_ms.len() - 1];
                println!(
                    "GAUSSIAN_AIR_BENCH_1080P[{label} | {} / {:?}]: 256 packets @ 1920x1080 | gpu_ts min={min:.3} ms p50={p50:.3} ms p99={p99:.3} ms | vram={resident_mib:.2} MiB | max_trans_err={max_trans_err:.3e} max_insc_err={max_insc_err:.3e} | non_finite={non_finite}",
                    info.name, info.backend
                );
            } else {
                println!(
                    "GAUSSIAN_AIR_BENCH_1080P[{label} | {} / {:?}]: TIMESTAMP_QUERY unavailable | max_trans_err={max_trans_err:.3e} max_insc_err={max_insc_err:.3e} | non_finite={non_finite}",
                    info.name, info.backend
                );
            }
        };

        // (a) Dense overlapping 16x16 grid (matches CPU bench geometry; avg 13.3, max 37 active hits/ray)
        let mut dense_packets = Vec::with_capacity(N_PKTS);
        for i in 0..N_PKTS {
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
            dense_packets.push(make_packet(center, sigma, q, 0.18, 0.65, [0.92, 0.9, 0.88]));
        }
        run_bench_1080p("dense_overlap", &dense_packets);

        // (b) Sparse alpine/indoor haze field (256 separated 1.0m packets across frustum, ~1-3 active hits/ray)
        let mut sparse_packets = Vec::with_capacity(N_PKTS);
        for i in 0..N_PKTS {
            let fi = i as f32;
            let row = (i / 16) as f32;
            let col = (i % 16) as f32 - 7.5;
            let depth = 8.0 + row * 3.0;
            let spread_x = depth * 0.11;
            let center = [
                col * spread_x,
                ((fi * 1.73).sin() * 0.55) * depth * 0.45 + 2.0,
                depth,
            ];
            let sigma = [
                0.45 + (fi * 0.13).cos().abs() * 0.35,
                0.35 + (fi * 0.19).sin().abs() * 0.25,
                0.45 + (fi * 0.17).sin().abs() * 0.35,
            ];
            let q = Quat::from_rotation_y(fi * 0.21).normalize();
            sparse_packets.push(make_packet(center, sigma, q, 0.22, 0.65, [0.92, 0.9, 0.88]));
        }
        run_bench_1080p("sparse_haze", &sparse_packets);
    }
}
