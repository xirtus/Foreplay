// SPDX-License-Identifier: MPL-2.0

use bevy_math::{DVec3, Quat, Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::causal_field::GaussianKernel3;
use wgpu::util::DeviceExt;

use super::{JerlovWaterOptics, WATER_IOR};

const MAX_RECEIVER_CELLS: usize = 256 * 256;

/// An air–water interface sample and its incident beam power before reflection. The caller
/// accounts for entrance area and cosine when deriving power from irradiance. `direction_to_sun`
/// points toward the source. The axis-aligned receiver footprint standard deviations are in m.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianCausticSample {
    pub surface_position_m: Vec3,
    pub outward_normal: Vec3,
    pub direction_to_sun: Vec3,
    pub incident_power_w: Vec3,
    pub receiver_sigma_xz_m: Vec2,
}

/// Refracted central ray intersecting the horizontal receiver plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianCausticHit {
    pub position_m: Vec3,
    pub direction_in_water: Vec3,
    pub path_length_m: f64,
}

/// RGB power in watts across the stages of one accepted interface sample. Extinguished power
/// includes both absorption and scattering out of the direct refracted beam.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianCausticReceipt {
    pub hit: GaussianCausticHit,
    pub reflected_w: DVec3,
    pub extinguished_w: DVec3,
    pub occluded_w: DVec3,
    pub outside_receiver_w: DVec3,
    pub received_w: DVec3,
}

/// Aggregate energy-conservation receipt produced by [`calibrate_gaussian_caustic_batch`].
///
/// For accepted samples:
/// - `incident_w`: total incident RGB power before reflection (W).
/// - `reflected_w`: total Fresnel-reflected RGB power at the air–water interface (W).
/// - `extinguished_w`: total Beer–Lambert attenuated RGB power in water (W).
/// - `transmitted_w`: total arriving RGB power below the surface
///   (`occluded_w + outside_receiver_w + received_w`) (W).
/// - `residual_rel_err`: max-channel relative residual
///   `|transmitted_w + reflected_w + extinguished_w - incident_w| / incident_w`
///   (`0.0` when `incident_w` is zero; `inf` if spurious power appears on a zero channel).
/// - `samples_accepted`: count of samples that passed validation and were accumulated.
/// - `samples_rejected`: count of finite samples rejected for invalid geometry, bounds,
///   negative power, collapsed sigma, grazing/back-facing incidence, TIR, or kernel failure.
/// - `samples_rejected_nonfinite`: count of samples rejected strictly for non-finite inputs,
///   non-finite optics extinction, or non-finite intermediate/receipt overflow.
///
/// Always satisfies
/// `samples_accepted + samples_rejected + samples_rejected_nonfinite == samples.len()`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausticEnergyReceipt {
    pub incident_w: DVec3,
    pub reflected_w: DVec3,
    pub extinguished_w: DVec3,
    pub transmitted_w: DVec3,
    pub residual_rel_err: f64,
    pub samples_accepted: usize,
    pub samples_rejected: usize,
    pub samples_rejected_nonfinite: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RejectKind {
    /// Non-finite sample input, optics extinction, or intermediate/receipt overflow.
    NonFinite,
    /// Finite input rejected for geometry, bounds, negative power, collapsed sigma,
    /// grazing/back-facing incidence, TIR, or invalid kernel/weight.
    Geometric,
}

/// Bounded CPU reference for a horizontal caustic receiver. It accumulates pixel-integrated
/// Gaussian energy without introducing live ray tracing or changing default water optics.
#[derive(Clone, Debug)]
pub struct GaussianCausticReceiver {
    y_m: f32,
    min_xz_m: Vec2,
    cell_size_m: f32,
    extent: [usize; 2],
    cell_power_w: Vec<DVec3>,
    // Amortized zero-alloc high-water-mark scratch buffers: `accumulate` grows these only
    // when a sample spans more cells along an axis than any prior sample (steady-state is
    // zero-allocation for bounded footprints).
    x_weights: Vec<(usize, f64)>,
    z_weights: Vec<(usize, f64)>,
}

impl GaussianCausticReceiver {
    #[must_use]
    pub fn new(y_m: f32, min_xz_m: Vec2, cell_size_m: f32, extent: [usize; 2]) -> Option<Self> {
        let count = extent[0].checked_mul(extent[1])?;
        if !y_m.is_finite()
            || !min_xz_m.is_finite()
            || !cell_size_m.is_finite()
            || cell_size_m <= 0.0
            || count == 0
            || count > MAX_RECEIVER_CELLS
        {
            return None;
        }
        Some(Self {
            y_m,
            min_xz_m,
            cell_size_m,
            extent,
            cell_power_w: vec![DVec3::ZERO; count],
            x_weights: Vec::new(),
            z_weights: Vec::new(),
        })
    }

    /// Row-major RGB power deposited in each square receiver cell.
    #[must_use]
    pub fn cell_power_w(&self) -> &[DVec3] {
        &self.cell_power_w
    }

    /// Area-averaged irradiance for one cell, in W/m².
    #[must_use]
    pub fn cell_irradiance_w_m2(&self, x: usize, z: usize) -> Option<DVec3> {
        if x >= self.extent[0] || z >= self.extent[1] {
            return None;
        }
        Some(self.cell_power_w[z * self.extent[0] + x] / f64::from(self.cell_size_m).powi(2))
    }

    /// Trace a sample to this receiver and splat its direct refracted power. The caller resolves
    /// geometry occlusion on the refracted center segment. Each footprint is normalized over
    /// the same physical ±3σ support, so portions beyond the receiver are lost instead of
    /// brightening in-bounds cells. Invalid or non-entering samples leave the receiver intact.
    #[must_use]
    pub fn accumulate(
        &mut self,
        sample: GaussianCausticSample,
        optics: &JerlovWaterOptics,
        is_occluded: impl FnOnce(Vec3, Vec3) -> bool,
    ) -> Option<GaussianCausticReceipt> {
        self.accumulate_checked(sample, optics, is_occluded).ok()
    }

    fn accumulate_checked(
        &mut self,
        sample: GaussianCausticSample,
        optics: &JerlovWaterOptics,
        is_occluded: impl FnOnce(Vec3, Vec3) -> bool,
    ) -> Result<GaussianCausticReceipt, RejectKind> {
        if !sample.surface_position_m.is_finite()
            || !sample.outward_normal.is_finite()
            || !sample.direction_to_sun.is_finite()
            || !sample.incident_power_w.is_finite()
            || !sample.receiver_sigma_xz_m.is_finite()
        {
            return Err(RejectKind::NonFinite);
        }
        let extinction = optics.extinction();
        if !extinction.is_finite() {
            return Err(RejectKind::NonFinite);
        }
        if sample.surface_position_m.y <= self.y_m
            || sample.incident_power_w.min_element() < 0.0
            || sample.receiver_sigma_xz_m.min_element() <= 0.0
            || extinction.min_element() < 0.0
        {
            return Err(RejectKind::Geometric);
        }
        let normal = sample
            .outward_normal
            .as_dvec3()
            .try_normalize()
            .ok_or(RejectKind::Geometric)?;
        let sun = sample
            .direction_to_sun
            .as_dvec3()
            .try_normalize()
            .ok_or(RejectKind::Geometric)?;
        let radii_m = sample.receiver_sigma_xz_m * 3.0;
        if !radii_m.is_finite() {
            return Err(RejectKind::NonFinite);
        }
        if radii_m.min_element() <= 0.0 || normal.y <= 0.0 || sun.y <= 0.0 {
            return Err(RejectKind::Geometric);
        }
        let cos_i = sun.dot(normal).clamp(-1.0, 1.0);
        if !cos_i.is_finite() {
            return Err(RejectKind::NonFinite);
        }
        if cos_i <= 0.0 {
            return Err(RejectKind::Geometric);
        }
        let n_water = f64::from(WATER_IOR);
        if !n_water.is_finite() {
            return Err(RejectKind::NonFinite);
        }
        if n_water <= 0.0 {
            return Err(RejectKind::Geometric);
        }
        let eta = 1.0 / n_water;
        let sin_t_sq = eta * eta * (1.0 - cos_i * cos_i);
        if !sin_t_sq.is_finite() {
            return Err(RejectKind::NonFinite);
        }
        if sin_t_sq >= 1.0 {
            return Err(RejectKind::Geometric);
        }
        let cos_t = (1.0 - sin_t_sq).sqrt();
        let ray = (-eta * sun + (eta * cos_i - cos_t) * normal)
            .try_normalize()
            .ok_or(RejectKind::Geometric)?;
        if !ray.is_finite() {
            return Err(RejectKind::NonFinite);
        }
        if ray.y >= -1e-8 {
            return Err(RejectKind::Geometric);
        }
        let path_length_m = (f64::from(self.y_m) - f64::from(sample.surface_position_m.y)) / ray.y;
        if !path_length_m.is_finite() {
            return Err(RejectKind::NonFinite);
        }
        if path_length_m <= 0.0 {
            return Err(RejectKind::Geometric);
        }
        let position_d = sample.surface_position_m.as_dvec3() + ray * path_length_m;
        let position = position_d.as_vec3();
        if !position_d.is_finite() || !position.is_finite() {
            return Err(RejectKind::NonFinite);
        }

        let denom_s = cos_i + n_water * cos_t;
        let denom_p = n_water * cos_i + cos_t;
        if denom_s <= 0.0 || denom_p <= 0.0 {
            return Err(RejectKind::Geometric);
        }
        let rs = (cos_i - n_water * cos_t) / denom_s;
        let rp = (n_water * cos_i - cos_t) / denom_p;
        let reflectance = (0.5 * (rs * rs + rp * rp)).clamp(0.0, 1.0);
        if !reflectance.is_finite() {
            return Err(RejectKind::NonFinite);
        }
        let input_w = sample.incident_power_w.as_dvec3();
        let reflected_w = input_w * reflectance;
        let transmitted_w = input_w - reflected_w;
        let transmittance = extinction
            .as_dvec3()
            .to_array()
            .map(|ext| (-ext * path_length_m).exp());
        let arriving_w = transmitted_w * DVec3::from_array(transmittance);
        if !reflected_w.is_finite() || !arriving_w.is_finite() {
            return Err(RejectKind::NonFinite);
        }
        let mut receipt = GaussianCausticReceipt {
            hit: GaussianCausticHit {
                position_m: position,
                direction_in_water: ray.as_vec3(),
                path_length_m,
            },
            reflected_w,
            extinguished_w: (transmitted_w - arriving_w).max(DVec3::ZERO),
            occluded_w: DVec3::ZERO,
            outside_receiver_w: DVec3::ZERO,
            received_w: DVec3::ZERO,
        };
        if is_occluded(sample.surface_position_m, position) {
            receipt.occluded_w = arriving_w;
            return Ok(receipt);
        }

        let sigma = sample.receiver_sigma_xz_m;
        let kernel = GaussianKernel3::new(Vec3::ZERO, Vec3::new(sigma.x, 1.0, sigma.y), Quat::IDENTITY)
            .ok_or(RejectKind::Geometric)?;
        // Pass f64 projected coordinates so `edge_m` and cell offsets stay in f64 until
        // the final local kernel offset cast to f32 (avoids precision loss at large world coords).
        self.fill_axis_weights(0, kernel, radii_m.x, position_d.x)?;
        self.fill_axis_weights(1, kernel, radii_m.y, position_d.z)?;
        let width = self.extent[0];
        for &(z, wz) in &self.z_weights {
            let row = z * width;
            for &(x, wx) in &self.x_weights {
                let deposited = arriving_w * (wx * wz);
                self.cell_power_w[row + x] += deposited;
                receipt.received_w += deposited;
            }
        }
        receipt.outside_receiver_w = (arriving_w - receipt.received_w).max(DVec3::ZERO);
        Ok(receipt)
    }

    fn fill_axis_weights(
        &mut self,
        axis: usize,
        kernel: GaussianKernel3,
        radius_m: f32,
        projected_center_m: f64,
    ) -> Result<(), RejectKind> {
        let (min_edge_m, extent, weights) = if axis == 0 {
            (self.min_xz_m.x, self.extent[0], &mut self.x_weights)
        } else {
            (self.min_xz_m.y, self.extent[1], &mut self.z_weights)
        };
        weights.clear();
        let edge_m = f64::from(min_edge_m) - projected_center_m;
        let cell_m = f64::from(self.cell_size_m);
        let radius = f64::from(radius_m);
        let lo_idx = (-radius - edge_m) / cell_m;
        let hi_idx = (radius - edge_m) / cell_m;
        if !lo_idx.is_finite() || !hi_idx.is_finite() {
            return Err(RejectKind::NonFinite);
        }
        let max_index = extent as f64;
        let first = lo_idx.floor().clamp(0.0, max_index) as usize;
        let end = (hi_idx.ceil().clamp(0.0, max_index) as usize).min(extent);
        if first >= end {
            return Ok(());
        }
        let basis = [Vec3::X, Vec3::Z][axis];
        let norm = kernel
            .segment_integral(-radius_m * basis, radius_m * basis)
            .ok_or(RejectKind::Geometric)?;
        if !norm.is_finite() {
            return Err(RejectKind::NonFinite);
        }
        if norm <= 0.0 {
            return Err(RejectKind::Geometric);
        }
        weights.reserve(end - first);
        for index in first..end {
            let low_f64 = (edge_m + index as f64 * cell_m).max(-radius);
            let high_f64 = (edge_m + (index + 1) as f64 * cell_m).min(radius);
            if high_f64 > low_f64 {
                let low = low_f64 as f32;
                let high = high_f64 as f32;
                if high > low {
                    let weight = kernel
                        .segment_integral(low * basis, high * basis)
                        .ok_or(RejectKind::Geometric)?
                        / norm;
                    if !weight.is_finite() {
                        return Err(RejectKind::NonFinite);
                    }
                    if weight < 0.0 {
                        return Err(RejectKind::Geometric);
                    }
                    weights.push((index, weight));
                }
            }
        }
        Ok(())
    }
}

/// Accumulate a batch of interface samples into `receiver` and return an aggregate
/// energy-conservation receipt. Invalid samples are skipped without mutating the receiver:
/// non-finite inputs/overflows increment `samples_rejected_nonfinite`, while finite
/// geometric/bounds/TIR rejections increment `samples_rejected`.
#[must_use]
pub fn calibrate_gaussian_caustic_batch(
    receiver: &mut GaussianCausticReceiver,
    samples: &[GaussianCausticSample],
    optics: &JerlovWaterOptics,
    mut is_occluded: impl FnMut(Vec3, Vec3) -> bool,
) -> CausticEnergyReceipt {
    let mut incident_w = DVec3::ZERO;
    let mut reflected_w = DVec3::ZERO;
    let mut extinguished_w = DVec3::ZERO;
    let mut transmitted_w = DVec3::ZERO;
    let mut samples_accepted = 0_usize;
    let mut samples_rejected = 0_usize;
    let mut samples_rejected_nonfinite = 0_usize;

    for &sample in samples {
        match receiver.accumulate_checked(sample, optics, |from, to| is_occluded(from, to)) {
            Ok(receipt) => {
                let sample_transmitted =
                    receipt.occluded_w + receipt.outside_receiver_w + receipt.received_w;
                if receipt.reflected_w.is_finite()
                    && receipt.extinguished_w.is_finite()
                    && sample_transmitted.is_finite()
                {
                    incident_w += sample.incident_power_w.as_dvec3();
                    reflected_w += receipt.reflected_w;
                    extinguished_w += receipt.extinguished_w;
                    transmitted_w += sample_transmitted;
                    samples_accepted += 1;
                } else {
                    samples_rejected_nonfinite += 1;
                }
            }
            Err(RejectKind::NonFinite) => samples_rejected_nonfinite += 1,
            Err(RejectKind::Geometric) => samples_rejected += 1,
        }
    }

    let accounted = transmitted_w + reflected_w + extinguished_w;
    let abs_err = (accounted - incident_w).abs();
    let mut residual_rel_err = 0.0_f64;
    for c in 0..3 {
        if incident_w[c] > 0.0 {
            residual_rel_err = residual_rel_err.max(abs_err[c] / incident_w[c]);
        } else if abs_err[c] > 0.0 {
            residual_rel_err = f64::INFINITY;
        }
    }

    CausticEnergyReceipt {
        incident_w,
        reflected_w,
        extinguished_w,
        transmitted_w,
        residual_rel_err,
        samples_accepted,
        samples_rejected,
        samples_rejected_nonfinite,
    }
}

// ============================================================================
// Live wgpu 30 WGSL Compute Shader & Runner
// ============================================================================

/// Default fixed-point quantization scale (`2^16` units per watt) for `atomic<u32>` receiver
/// splats. Precision is `1.53e-5 W`, max representable cell power is `65,535.99 W`.
#[allow(dead_code)] // Re-exported in water.rs during Wave 4 integration.
pub const DEFAULT_CAUSTIC_FIXED_POINT_SCALE: f32 = 65_536.0;

/// GPU-ready 64-byte (`4 × vec4<f32>`) caustic sample for [`WGSL_GAUSSIAN_CAUSTICS_SPLAT`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[allow(dead_code)] // Re-exported in water.rs during Wave 4 integration.
pub struct GaussianCausticSampleGpu {
    /// `xyz = surface_position_m`, `w = receiver_sigma_xz_m.x`.
    pub surface_pos_sigma_x: [f32; 4],
    /// `xyz = outward_normal`, `w = receiver_sigma_xz_m.y`.
    pub outward_normal_sigma_z: [f32; 4],
    /// `xyz = direction_to_sun`, `w = occluded flag (0.0 unoccluded, 1.0 occluded)`.
    pub sun_dir_flags: [f32; 4],
    /// `xyz = incident_power_w`, `w = 0.0`.
    pub incident_power_w: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GaussianCausticSampleGpu>() == 64);
const _: () = assert!(std::mem::align_of::<GaussianCausticSampleGpu>() == 4);

#[allow(dead_code)] // Re-exported in water.rs during Wave 4 integration.
impl GaussianCausticSampleGpu {
    #[must_use]
    pub fn from_sample(sample: GaussianCausticSample, occluded: bool) -> Self {
        Self {
            surface_pos_sigma_x: [
                sample.surface_position_m.x,
                sample.surface_position_m.y,
                sample.surface_position_m.z,
                sample.receiver_sigma_xz_m.x,
            ],
            outward_normal_sigma_z: [
                sample.outward_normal.x,
                sample.outward_normal.y,
                sample.outward_normal.z,
                sample.receiver_sigma_xz_m.y,
            ],
            sun_dir_flags: [
                sample.direction_to_sun.x,
                sample.direction_to_sun.y,
                sample.direction_to_sun.z,
                if occluded { 1.0 } else { 0.0 },
            ],
            incident_power_w: [
                sample.incident_power_w.x,
                sample.incident_power_w.y,
                sample.incident_power_w.z,
                0.0,
            ],
        }
    }
}

/// Uniform header (`64 B = 4 × vec4`) driving [`WGSL_GAUSSIAN_CAUSTICS_SPLAT`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[allow(dead_code)] // Re-exported in water.rs during Wave 4 integration.
pub struct GaussianCausticsUniforms {
    /// `[y_m, min_x_m, min_z_m, cell_size_m]`.
    pub receiver_params: [f32; 4],
    /// `[ext_r, ext_g, ext_b, water_ior]`.
    pub extinction_ior: [f32; 4],
    /// `[extent_x, extent_z, sample_count, 0]`.
    pub grid_dims: [u32; 4],
    /// `[fixed_point_scale, inv_fixed_point_scale, 0.0, 0.0]`.
    pub scale_params: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GaussianCausticsUniforms>() == 64);
const _: () = assert!(std::mem::align_of::<GaussianCausticsUniforms>() == 4);

/// Baseline WebGPU-compliant WGSL compute shader (`Capabilities::empty()`) splatting
/// 64-byte [`GaussianCausticSampleGpu`] beams onto an `atomic<u32>` fixed-point RGB receiver grid
/// with exact Snell refraction, unpolarized Fresnel reflection, Jerlov Beer–Lambert attenuation,
/// and separable `±3σ` normalized Gaussian cell integration.
#[allow(dead_code)] // Re-exported in water.rs during Wave 4 integration.
pub const WGSL_GAUSSIAN_CAUSTICS_SPLAT: &str = r#"
struct CausticUniforms {
    receiver_params: vec4<f32>, // y_m, min_x_m, min_z_m, cell_size_m
    extinction_ior: vec4<f32>,  // ext_r, ext_g, ext_b, water_ior
    grid_dims: vec4<u32>,       // extent_x, extent_z, sample_count, 0
    scale_params: vec4<f32>,    // fixed_point_scale, inv_scale, 0, 0
};

struct GaussianCausticSampleGpu {
    surface_pos_sigma_x: vec4<f32>,
    outward_normal_sigma_z: vec4<f32>,
    sun_dir_flags: vec4<f32>,
    incident_power_w: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_caustic: CausticUniforms;
@group(0) @binding(1) var<storage, read> samples: array<GaussianCausticSampleGpu>;
@group(0) @binding(2) var<storage, read_write> receiver_rgb: array<atomic<u32>>;

const FRAC_1_SQRT_2: f32 = 0.7071067811865476;
const MAX_U32_F32: f32 = 4294967040.0;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn is_finite_vec3(v: vec3<f32>) -> bool {
    return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z);
}

fn try_normalize(v: vec3<f32>) -> vec4<f32> {
    if (!is_finite_vec3(v)) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let len_sq = dot(v, v);
    if (!is_finite_f32(len_sq) || len_sq <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let n = v * (1.0 / sqrt(len_sq));
    if (!is_finite_vec3(n)) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    return vec4<f32>(n, 1.0);
}

// Abramowitz & Stegun 7.1.26 rational approximation for erfc(x), x >= 0.
fn erfc_pos(x_in: f32) -> f32 {
    let x = max(x_in, 0.0);
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t * (0.254829592
        + t * (-0.284496736
            + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return clamp(poly * exp(-x * x), 0.0, 1.0);
}

// Exact erf(x) in [-1, 1] using symmetry so consecutive cell boundaries reuse erf(edge).
fn erf_signed(x: f32) -> f32 {
    if (x >= 0.0) {
        return 1.0 - erfc_pos(x);
    }
    return erfc_pos(-x) - 1.0;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s_idx = gid.x;
    if (s_idx >= u_caustic.grid_dims.z) {
        return;
    }
    let extent_x = u_caustic.grid_dims.x;
    let extent_z = u_caustic.grid_dims.y;
    if (extent_x == 0u || extent_z == 0u) {
        return;
    }

    let y_m = u_caustic.receiver_params.x;
    let min_x_m = u_caustic.receiver_params.y;
    let min_z_m = u_caustic.receiver_params.z;
    let cell_m = u_caustic.receiver_params.w;
    let ext = u_caustic.extinction_ior.xyz;
    let n_water = u_caustic.extinction_ior.w;
    let fp_scale = u_caustic.scale_params.x;

    if (!is_finite_f32(y_m) || !is_finite_f32(min_x_m) || !is_finite_f32(min_z_m)
        || !is_finite_f32(cell_m) || cell_m <= 0.0
        || !is_finite_vec3(ext) || min(min(ext.x, ext.y), ext.z) < 0.0
        || !is_finite_f32(n_water) || n_water <= 0.0
        || !is_finite_f32(fp_scale) || fp_scale <= 0.0) {
        return;
    }

    let s = samples[s_idx];
    if (s.sun_dir_flags.w > 0.5) {
        return;
    }
    let surf_pos = s.surface_pos_sigma_x.xyz;
    let sigma = vec2<f32>(s.surface_pos_sigma_x.w, s.outward_normal_sigma_z.w);
    let raw_normal = s.outward_normal_sigma_z.xyz;
    let raw_sun = s.sun_dir_flags.xyz;
    let incident_w = s.incident_power_w.xyz;

    if (!is_finite_vec3(surf_pos) || !is_finite_vec3(raw_normal) || !is_finite_vec3(raw_sun)
        || !is_finite_vec3(incident_w) || !is_finite_f32(sigma.x) || !is_finite_f32(sigma.y)) {
        return;
    }
    if (surf_pos.y <= y_m
        || min(min(incident_w.x, incident_w.y), incident_w.z) < 0.0
        || min(sigma.x, sigma.y) <= 0.0) {
        return;
    }

    let radii_m = sigma * 3.0;
    if (!is_finite_f32(radii_m.x) || !is_finite_f32(radii_m.y) || min(radii_m.x, radii_m.y) <= 0.0) {
        return;
    }

    let n_res = try_normalize(raw_normal);
    let sun_res = try_normalize(raw_sun);
    if (n_res.w <= 0.5 || sun_res.w <= 0.5) {
        return;
    }
    let normal = n_res.xyz;
    let sun = sun_res.xyz;
    if (normal.y <= 0.0 || sun.y <= 0.0) {
        return;
    }

    let cos_i = clamp(dot(sun, normal), -1.0, 1.0);
    if (!is_finite_f32(cos_i) || cos_i <= 0.0) {
        return;
    }
    let eta = 1.0 / n_water;
    let sin_t_sq = eta * eta * (1.0 - cos_i * cos_i);
    if (!is_finite_f32(sin_t_sq) || sin_t_sq >= 1.0) {
        return;
    }
    let cos_t = sqrt(max(1.0 - sin_t_sq, 0.0));
    let ray_res = try_normalize(-eta * sun + (eta * cos_i - cos_t) * normal);
    if (ray_res.w <= 0.5) {
        return;
    }
    let ray = ray_res.xyz;
    if (ray.y >= -1e-8) {
        return;
    }

    let path_length_m = (y_m - surf_pos.y) / ray.y;
    if (!is_finite_f32(path_length_m) || path_length_m <= 0.0) {
        return;
    }
    let hit_x = surf_pos.x + ray.x * path_length_m;
    let hit_z = surf_pos.z + ray.z * path_length_m;
    if (!is_finite_f32(hit_x) || !is_finite_f32(hit_z)) {
        return;
    }

    // Unpolarized Fresnel reflectance at air->water interface.
    let denom_s = cos_i + n_water * cos_t;
    let denom_p = n_water * cos_i + cos_t;
    if (denom_s <= 0.0 || denom_p <= 0.0) {
        return;
    }
    let rs = (cos_i - n_water * cos_t) / denom_s;
    let rp = (n_water * cos_i - cos_t) / denom_p;
    let reflectance = clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
    if (!is_finite_f32(reflectance)) {
        return;
    }

    // Jerlov Beer-Lambert spectral attenuation.
    let transmitted_w = incident_w * (1.0 - reflectance);
    let tr = vec3<f32>(
        exp(-ext.x * path_length_m),
        exp(-ext.y * path_length_m),
        exp(-ext.z * path_length_m),
    );
    let arriving_w = transmitted_w * tr;
    if (!is_finite_vec3(arriving_w)) {
        return;
    }
    if (arriving_w.x <= 0.0 && arriving_w.y <= 0.0 && arriving_w.z <= 0.0) {
        return;
    }

    let edge_x = min_x_m - hit_x;
    let edge_z = min_z_m - hit_z;
    let lo_fx = (-radii_m.x - edge_x) / cell_m;
    let hi_fx = (radii_m.x - edge_x) / cell_m;
    let lo_fz = (-radii_m.y - edge_z) / cell_m;
    let hi_fz = (radii_m.y - edge_z) / cell_m;
    if (!is_finite_f32(lo_fx) || !is_finite_f32(hi_fx) || !is_finite_f32(lo_fz) || !is_finite_f32(hi_fz)) {
        return;
    }

    let max_x = f32(extent_x);
    let max_z = f32(extent_z);
    let first_x = u32(clamp(floor(lo_fx), 0.0, max_x));
    let end_x = min(u32(clamp(ceil(hi_fx), 0.0, max_x)), extent_x);
    let first_z = u32(clamp(floor(lo_fz), 0.0, max_z));
    let end_z = min(u32(clamp(ceil(hi_fz), 0.0, max_z)), extent_z);
    if (first_x >= end_x || first_z >= end_z) {
        return;
    }

    // Normalization over [-3*sigma, +3*sigma] is identical on both axes.
    let inv_norm = 1.0 / (2.0 * (1.0 - erfc_pos(3.0 * FRAC_1_SQRT_2)));
    let inv_s_sqrt2_x = FRAC_1_SQRT_2 / sigma.x;
    let inv_s_sqrt2_z = FRAC_1_SQRT_2 / sigma.y;
    let scaled_arriving = arriving_w * fp_scale;

    let z_lo0 = max(edge_z + f32(first_z) * cell_m, -radii_m.y);
    var erf_z_prev = erf_signed(z_lo0 * inv_s_sqrt2_z);

    let x_lo0 = max(edge_x + f32(first_x) * cell_m, -radii_m.x);
    let erf_x0 = erf_signed(x_lo0 * inv_s_sqrt2_x);

    for (var iz = first_z; iz < end_z; iz = iz + 1u) {
        let z_hi = min(edge_z + f32(iz + 1u) * cell_m, radii_m.y);
        let erf_z_next = erf_signed(z_hi * inv_s_sqrt2_z);
        let wz = max(erf_z_next - erf_z_prev, 0.0) * inv_norm;
        erf_z_prev = erf_z_next;
        if (wz <= 0.0) {
            continue;
        }
        let row_base = iz * extent_x;
        let row_power = scaled_arriving * wz;
        var erf_x_prev = erf_x0;
        for (var ix = first_x; ix < end_x; ix = ix + 1u) {
            let x_hi = min(edge_x + f32(ix + 1u) * cell_m, radii_m.x);
            let erf_x_next = erf_signed(x_hi * inv_s_sqrt2_x);
            let wx = max(erf_x_next - erf_x_prev, 0.0) * inv_norm;
            erf_x_prev = erf_x_next;
            if (wx <= 0.0) {
                continue;
            }
            let dep = row_power * wx;
            let qr = u32(clamp(dep.x + 0.5, 0.0, MAX_U32_F32));
            let qg = u32(clamp(dep.y + 0.5, 0.0, MAX_U32_F32));
            let qb = u32(clamp(dep.z + 0.5, 0.0, MAX_U32_F32));
            let base = (row_base + ix) * 3u;
            if (qr > 0u) {
                atomicAdd(&receiver_rgb[base], qr);
            }
            if (qg > 0u) {
                atomicAdd(&receiver_rgb[base + 1u], qg);
            }
            if (qb > 0u) {
                atomicAdd(&receiver_rgb[base + 2u], qb);
            }
        }
    }
}
"#;

/// Resident wgpu 30 compute runner for [`WGSL_GAUSSIAN_CAUSTICS_SPLAT`].
///
/// Allocates all buffers, bind group, pipeline, and optional timestamp queries once at
/// construction; steady-state dispatches perform zero allocations and zero rebuilds.
#[allow(dead_code)] // Re-exported in water.rs during Wave 4 integration.
pub struct GaussianCausticsGpuRunner {
    extent: [u32; 2],
    cell_count: usize,
    max_samples: u32,
    fixed_point_scale: f32,
    uniform_buf: wgpu::Buffer,
    samples_buf: wgpu::Buffer,
    receiver_buf: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    timing_queries: Option<wgpu::QuerySet>,
    timing_resolve: Option<wgpu::Buffer>,
    timing_staging: Option<wgpu::Buffer>,
}

impl std::fmt::Debug for GaussianCausticsGpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GaussianCausticsGpuRunner")
            .field("extent", &self.extent)
            .field("max_samples", &self.max_samples)
            .field("fixed_point_scale", &self.fixed_point_scale)
            .field("has_timestamp_queries", &self.timing_queries.is_some())
            .finish()
    }
}

#[allow(dead_code)] // Re-exported in water.rs during Wave 4 integration.
impl GaussianCausticsGpuRunner {
    /// Allocate all resident buffers, bind group, pipeline, and optional timestamp queries.
    #[must_use]
    pub fn new(device: &wgpu::Device, extent: [u32; 2], max_samples: u32) -> Self {
        let ex = extent[0].max(1);
        let ez = extent[1].max(1);
        let cell_count = (ex as usize) * (ez as usize);
        assert!(cell_count <= MAX_RECEIVER_CELLS);
        let cap = max_samples.max(1);

        let zero_uniforms = GaussianCausticsUniforms::zeroed();
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gaussian_caustics_uniforms"),
            contents: bytemuck::bytes_of(&zero_uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let samples_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_caustics_samples_64b"),
            size: (cap as u64) * (std::mem::size_of::<GaussianCausticSampleGpu>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let receiver_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_caustics_receiver_atomic_rgb"),
            size: (cell_count as u64) * 3 * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaussian_caustics_splat_wgsl"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                WGSL_GAUSSIAN_CAUSTICS_SPLAT,
            )),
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
            label: Some("gaussian_caustics_bgl"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Uniform),
                entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gaussian_caustics_pipeline_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gaussian_caustics_splat_pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gaussian_caustics_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: samples_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: receiver_buf.as_entire_binding(),
                },
            ],
        });

        let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (timing_queries, timing_resolve, timing_staging) = if has_ts {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("gaussian_caustics_timing_queries"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            });
            let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gaussian_caustics_timing_resolve"),
                size: 16,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gaussian_caustics_timing_staging"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(qs), Some(resolve), Some(staging))
        } else {
            (None, None, None)
        };

        Self {
            extent: [ex, ez],
            cell_count,
            max_samples: cap,
            fixed_point_scale: DEFAULT_CAUSTIC_FIXED_POINT_SCALE,
            uniform_buf,
            samples_buf,
            receiver_buf,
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
        (std::mem::size_of::<GaussianCausticsUniforms>() as u64)
            + (self.max_samples as u64) * (std::mem::size_of::<GaussianCausticSampleGpu>() as u64)
            + (self.cell_count as u64) * 12
    }

    /// Configure receiver geometry, Jerlov optics, sample count, and fixed-point scale.
    pub fn set_receiver_and_optics(
        &mut self,
        queue: &wgpu::Queue,
        y_m: f32,
        min_xz_m: Vec2,
        cell_size_m: f32,
        optics: &JerlovWaterOptics,
        sample_count: u32,
        fixed_point_scale: f32,
    ) {
        assert!(sample_count <= self.max_samples);
        let scale = if fixed_point_scale.is_finite() && fixed_point_scale > 0.0 {
            fixed_point_scale
        } else {
            DEFAULT_CAUSTIC_FIXED_POINT_SCALE
        };
        self.fixed_point_scale = scale;
        let ext = optics.extinction();
        let uniforms = GaussianCausticsUniforms {
            receiver_params: [y_m, min_xz_m.x, min_xz_m.y, cell_size_m],
            extinction_ior: [ext.x, ext.y, ext.z, WATER_IOR],
            grid_dims: [self.extent[0], self.extent[1], sample_count, 0],
            scale_params: [scale, 1.0 / scale, 0.0, 0.0],
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Upload packed 64-byte [`GaussianCausticSampleGpu`] samples into the resident buffer.
    pub fn upload_samples(&self, queue: &wgpu::Queue, samples: &[GaussianCausticSampleGpu]) {
        assert!(samples.len() <= self.max_samples as usize);
        if !samples.is_empty() {
            queue.write_buffer(&self.samples_buf, 0, bytemuck::cast_slice(samples));
        }
    }

    /// Clear receiver grid and encode one splat dispatch with zero allocations.
    pub fn encode_pass(&self, encoder: &mut wgpu::CommandEncoder, sample_count: u32, timed: bool) {
        assert!(sample_count <= self.max_samples);
        encoder.clear_buffer(&self.receiver_buf, 0, None);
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
                label: Some("gaussian_caustics_splat_pass"),
                timestamp_writes: ts,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            if sample_count > 0 {
                pass.dispatch_workgroups(sample_count.div_ceil(64), 1, 1);
            }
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

    /// Submit one clear+splat dispatch and return GPU pass time in milliseconds when available.
    pub fn dispatch_timed(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sample_count: u32,
    ) -> Option<f64> {
        let timed = self.timing_queries.is_some();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gaussian_caustics_timed_dispatch"),
        });
        self.encode_pass(&mut encoder, sample_count, timed);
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

    /// Read back deposited RGB power in watts per cell (for verification tests).
    #[must_use]
    pub fn readback_cell_power_w(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<[f32; 3]> {
        let size = (self.cell_count as u64) * 12;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_caustics_readback_tmp"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gaussian_caustics_readback_enc"),
        });
        encoder.copy_buffer_to_buffer(&self.receiver_buf, 0, &staging, 0, size);
        queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let ok = rx.recv().expect("map_async channel dropped").is_ok();
        assert!(ok, "gaussian_caustics readback map failed");
        let inv_scale = 1.0 / self.fixed_point_scale;
        let out = {
            let data = slice.get_mapped_range().expect("mapped range");
            let vals: &[u32] = bytemuck::cast_slice(&data);
            vals.chunks_exact(3)
                .map(|c| [c[0] as f32 * inv_scale, c[1] as f32 * inv_scale, c[2] as f32 * inv_scale])
                .collect()
        };
        staging.unmap();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::water::{JerlovWaterType, OceanWaveField, WaterCascadeConfig};

    fn calibrated_clear_water() -> JerlovWaterOptics {
        JerlovWaterOptics::from_jerlov_type(JerlovWaterType::OceanicI)
    }

    fn sample_at_corner() -> GaussianCausticSample {
        GaussianCausticSample {
            surface_position_m: Vec3::ZERO,
            outward_normal: Vec3::Y,
            direction_to_sun: Vec3::Y,
            incident_power_w: Vec3::new(1.0, 0.75, 0.5),
            receiver_sigma_xz_m: Vec2::new(0.13, 0.24),
        }
    }

    fn accounted(receipt: GaussianCausticReceipt) -> DVec3 {
        receipt.reflected_w
            + receipt.extinguished_w
            + receipt.occluded_w
            + receipt.outside_receiver_w
            + receipt.received_w
    }

    #[test]
    fn gaussian_caustic_receiver_matches_snell_reference_and_conserves_power() {
        let optics = calibrated_clear_water();
        let mut tiled = GaussianCausticReceiver::new(-2.0, Vec2::ZERO, 0.05, [64, 64]).unwrap();
        let sample = sample_at_corner();
        let corner = tiled.accumulate(sample, &optics, |_, _| false).unwrap();
        assert_eq!(corner.hit.position_m, Vec3::new(0.0, -2.0, 0.0));
        assert_eq!(corner.hit.path_length_m, 2.0);

        let n = f64::from(WATER_IOR);
        let normal_reflectance = ((n - 1.0) / (n + 1.0)).powi(2);
        let rgb = sample.incident_power_w.as_dvec3();
        let t = DVec3::from_array(
            optics
                .extinction()
                .to_array()
                .map(|ext| (-2.0 * f64::from(ext)).exp()),
        );
        let expected = rgb * (1.0 - normal_reflectance) * t * 0.25;
        assert!(corner.received_w.abs_diff_eq(expected, 1e-12));
        assert!(accounted(corner).abs_diff_eq(rgb, 1e-12));
        let grid_power: DVec3 = tiled.cell_power_w().iter().copied().sum();
        assert!(grid_power.abs_diff_eq(expected, 1e-12));

        let beta = 35.0_f32.to_radians();
        let tilted_normal = Vec3::new(-beta.sin(), beta.cos(), 0.0);
        let tilted = GaussianCausticSample {
            outward_normal: tilted_normal,
            ..sample
        };
        let mut wide =
            GaussianCausticReceiver::new(-2.0, Vec2::splat(-2.0), 0.05, [80, 80]).unwrap();
        let direct = wide.accumulate(tilted, &optics, |_, _| false).unwrap();
        let bent_degrees = f64::from(beta) - (f64::from(beta).sin() / n).asin();
        assert!((f64::from(direct.hit.position_m.x) - 2.0 * bent_degrees.tan()).abs() < 5e-7);
        assert!((direct.hit.path_length_m - 2.0 / bent_degrees.cos()).abs() < 5e-7);
        assert!(direct.outside_receiver_w.length() < 1e-12);
        assert!(accounted(direct).abs_diff_eq(rgb, 1e-12));

        let blocked = wide
            .accumulate(tilted, &optics, |from, to| {
                let t = (-1.0 - from.y) / (to.y - from.y);
                from.lerp(to, t).x > 0.1
            })
            .unwrap();
        assert_eq!(blocked.received_w, DVec3::ZERO);
        assert!(blocked.occluded_w.abs_diff_eq(direct.received_w, 1e-12));
        assert!(accounted(blocked).abs_diff_eq(rgb, 1e-12));
        assert_eq!(
            wide.cell_power_w().iter().copied().sum::<DVec3>(),
            direct.received_w
        );

        println!(
            "35° tilted normal: x={:.6} m at 2 m depth, {:.6} m path; true corner received red {:.6} of {:.6} W; blocked red {:.6} W",
            direct.hit.position_m.x,
            direct.hit.path_length_m,
            corner.received_w.x,
            corner.received_w.x + corner.outside_receiver_w.x,
            blocked.occluded_w.x
        );
    }

    #[test]
    fn gaussian_caustic_receiver_focuses_gerstner_waves_and_discounts_a_caster() {
        let optics = calibrated_clear_water();
        let mut waves = OceanWaveField::calm_lagoon();
        waves.wind_speed = 12.0;
        waves.choppiness = 0.0;
        waves.cascades = [
            WaterCascadeConfig {
                direction: Vec2::new(1.0, 0.25),
                wavelength: 1.55,
                amplitude: 0.09,
                steepness: 0.0,
                phase_offset: 0.3,
                jonswap_gamma: 3.3,
            },
            WaterCascadeConfig {
                direction: Vec2::new(-0.3, 1.0),
                wavelength: 1.15,
                amplitude: 0.055,
                steepness: 0.0,
                phase_offset: 1.2,
                jonswap_gamma: 3.3,
            },
            WaterCascadeConfig {
                direction: Vec2::Y,
                wavelength: 0.65,
                amplitude: 0.012,
                steepness: 0.0,
                phase_offset: 0.6,
                jonswap_gamma: 3.3,
            },
        ];
        let measure = |wavy: bool, caster: bool| {
            let [w, h] = [64, 48];
            let mut receiver =
                GaussianCausticReceiver::new(-2.5, Vec2::new(-2.4, -1.8), 0.075, [w, h]).unwrap();
            let sun_dir = Vec3::new(0.30, 1.0, -0.12).normalize();
            let step = 0.075;
            let mut delivered = DVec3::ZERO;
            let mut obscured = DVec3::ZERO;
            for z in -34..=34 {
                for x in -42..=42 {
                    let (x, z) = (x as f32 * step, z as f32 * step);
                    let s = waves.sample_surface(x, z, 0.38);
                    let (height, normal, area_scale) = if wavy {
                        (s.height, s.normal, s.tangent.cross(s.bitangent).length())
                    } else {
                        (0.0, Vec3::Y, 1.0)
                    };
                    let watts = 200.0 * step * step * area_scale * sun_dir.dot(normal).max(0.0);
                    let sample = GaussianCausticSample {
                        surface_position_m: Vec3::new(x, height, z),
                        outward_normal: normal,
                        direction_to_sun: sun_dir,
                        incident_power_w: Vec3::new(1.0, 0.96, 0.91) * watts,
                        receiver_sigma_xz_m: Vec2::splat(0.055),
                    };
                    let r = receiver
                        .accumulate(sample, &optics, |start, end| {
                            if !caster {
                                return false;
                            }
                            let obstacle = Vec3::new(0.35, -1.3, 0.05);
                            let segment = end - start;
                            let t = ((obstacle - start).dot(segment) / segment.length_squared())
                                .clamp(0.0, 1.0);
                            (start + segment * t).distance_squared(obstacle) < 0.46_f32.powi(2)
                        })
                        .unwrap();
                    assert!(accounted(r).abs_diff_eq(sample.incident_power_w.as_dvec3(), 1e-9));
                    delivered += r.received_w;
                    obscured += r.occluded_w;
                }
            }
            let sum: DVec3 = receiver.cell_power_w().iter().copied().sum();
            assert!(sum.abs_diff_eq(delivered, 1e-8));
            let irradiance: Vec<_> = (0..w * h)
                .map(|i| receiver.cell_irradiance_w_m2(i % w, i / w).unwrap())
                .collect();
            let peak = irradiance
                .iter()
                .copied()
                .map(|p| p.element_sum() / 3.0)
                .fold(0.0, f64::max);
            (irradiance, delivered, obscured, peak)
        };
        let flat = measure(false, false);
        let wavy = measure(true, false);
        let blocked = measure(true, true);
        assert!(wavy.3 > flat.3 * 1.25);
        assert!(blocked.1.x < wavy.1.x && blocked.2.x > 5.0);
        println!(
            "Gerstner fixture: flat/wavy peak mean RGB {:.3}/{:.3} W/m², clear/occluded red delivered {:.3}/{:.3} W, ray-occluded red {:.3} W",
            flat.3, wavy.3, wavy.1.x, blocked.1.x, blocked.2.x
        );
        if std::env::var_os("FOREPLAY_CAUSTIC_CAPTURE").is_some() {
            use std::fmt::Write as _;
            for (name, capture) in [("flat", flat), ("wavy", wavy), ("blocked", blocked)] {
                let mut hex = String::new();
                for rgb in capture.0 {
                    for value in rgb.to_array() {
                        let display = (value / (value + 120.0)).powf(1.0 / 2.2);
                        write!(hex, "{:02x}", (display * 255.0).round() as u8).unwrap();
                    }
                }
                println!("caustic_capture,{name},64,48,{hex}");
            }
        }
    }

    #[test]
    fn energy_conservation_across_sun_elevations_and_wave_slopes() {
        let optics = calibrated_clear_water();
        let n = f64::from(WATER_IOR);
        let elevations_deg = [10.0_f32, 35.0, 70.0, 90.0];
        let slopes_deg = [-30.0_f32, -15.0, 0.0, 15.0, 30.0];

        for &elev_deg in &elevations_deg {
            let elev = elev_deg.to_radians();
            let sun_dir = Vec3::new(elev.cos(), elev.sin(), 0.0).normalize();
            let mut batch = Vec::new();
            for &slope_deg in &slopes_deg {
                let slope = slope_deg.to_radians();
                let normal = Vec3::new(-slope.sin(), slope.cos(), 0.0).normalize();
                if sun_dir.dot(normal) <= 0.0 {
                    continue;
                }
                batch.push(GaussianCausticSample {
                    surface_position_m: Vec3::new(0.0, 0.2, 0.0),
                    outward_normal: normal,
                    direction_to_sun: sun_dir,
                    incident_power_w: Vec3::new(12.0, 9.5, 7.0),
                    receiver_sigma_xz_m: Vec2::new(0.08, 0.09),
                });
            }
            assert!(!batch.is_empty());

            let mut receiver =
                GaussianCausticReceiver::new(-2.0, Vec2::splat(-8.0), 0.1, [160, 160]).unwrap();
            let receipt = calibrate_gaussian_caustic_batch(&mut receiver, &batch, &optics, |_, _| {
                false
            });
            assert_eq!(receipt.samples_accepted, batch.len());
            assert_eq!(receipt.samples_rejected, 0);
            assert_eq!(receipt.samples_rejected_nonfinite, 0);
            assert!(
                receipt.residual_rel_err < 1e-6,
                "elev={elev_deg}° residual_rel_err={} exceeded 1e-6",
                receipt.residual_rel_err
            );

            // Independently cross-check Snell + unpolarized Fresnel + Beer-Lambert sum.
            let mut expected_r = DVec3::ZERO;
            let mut expected_t = DVec3::ZERO;
            let mut expected_e = DVec3::ZERO;
            let ext = optics.extinction().as_dvec3();
            for sample in &batch {
                let sun = sample.direction_to_sun.as_dvec3().normalize();
                let normal = sample.outward_normal.as_dvec3().normalize();
                let cos_i = sun.dot(normal);
                let eta = 1.0 / n;
                let cos_t = (1.0 - eta * eta * (1.0 - cos_i * cos_i)).sqrt();
                let ray = (-eta * sun + (eta * cos_i - cos_t) * normal).normalize();
                let path = (-2.0 - f64::from(sample.surface_position_m.y)) / ray.y;
                let rs = (cos_i - n * cos_t) / (cos_i + n * cos_t);
                let rp = (n * cos_i - cos_t) / (n * cos_i + cos_t);
                let fresnel = 0.5 * (rs * rs + rp * rp);
                let inp = sample.incident_power_w.as_dvec3();
                let tr = DVec3::new(
                    (-ext.x * path).exp(),
                    (-ext.y * path).exp(),
                    (-ext.z * path).exp(),
                );
                expected_r += inp * fresnel;
                expected_t += inp * (1.0 - fresnel) * tr;
                expected_e += inp * (1.0 - fresnel) * (DVec3::ONE - tr);
            }
            assert!(receipt.reflected_w.abs_diff_eq(expected_r, 1e-9));
            assert!(receipt.transmitted_w.abs_diff_eq(expected_t, 1e-9));
            assert!(receipt.extinguished_w.abs_diff_eq(expected_e, 1e-9));
            assert!(
                receiver
                    .cell_power_w()
                    .iter()
                    .all(|p| p.is_finite() && p.min_element() >= 0.0)
            );
        }
    }

    #[test]
    fn jerlov_absorption_matches_beer_lambert_verbatim() {
        let types = [
            JerlovWaterType::OceanicI,
            JerlovWaterType::Coastal1C,
            JerlovWaterType::Coastal3C,
            JerlovWaterType::Coastal5C,
        ];
        let n = f64::from(WATER_IOR);
        let f0 = ((n - 1.0) / (n + 1.0)).powi(2);

        for kind in types {
            let optics = JerlovWaterOptics::from_jerlov_type(kind);
            let k = optics.extinction().as_dvec3();
            for depth_m in [0.5_f32, 2.0, 10.0, 25.0] {
                let mut receiver =
                    GaussianCausticReceiver::new(-depth_m, Vec2::splat(-2.0), 0.1, [40, 40])
                        .unwrap();
                let sample = GaussianCausticSample {
                    surface_position_m: Vec3::ZERO,
                    outward_normal: Vec3::Y,
                    direction_to_sun: Vec3::Y,
                    incident_power_w: Vec3::ONE,
                    receiver_sigma_xz_m: Vec2::splat(0.1),
                };
                let r = receiver.accumulate(sample, &optics, |_, _| false).unwrap();
                let path = r.hit.path_length_m;
                assert!((path - f64::from(depth_m)).abs() < 1e-6);

                let entering = 1.0 - f0;
                let expected_arriving = DVec3::new(
                    entering * (-k.x * path).exp(),
                    entering * (-k.y * path).exp(),
                    entering * (-k.z * path).exp(),
                );
                let actual_arriving = r.received_w + r.outside_receiver_w + r.occluded_w;
                assert!(
                    actual_arriving.abs_diff_eq(expected_arriving, 1e-12),
                    "{kind:?} depth={depth_m}m: got {actual_arriving:?}, expected {expected_arriving:?}"
                );
                let ratio = actual_arriving / entering;
                let exp_k = DVec3::new(
                    (-k.x * path).exp(),
                    (-k.y * path).exp(),
                    (-k.z * path).exp(),
                );
                assert!(ratio.abs_diff_eq(exp_k, 1e-12));

                // Deep clear & coastal water: red attenuates strictly faster than blue.
                if depth_m >= 2.0 {
                    assert!(
                        ratio.x < ratio.z,
                        "{kind:?} depth={depth_m}m: expected red ({}) < blue ({})",
                        ratio.x,
                        ratio.z
                    );
                }
            }
        }
    }

    #[test]
    fn extreme_inputs_and_bounds_handled_cleanly_without_alloc_or_nan() {
        // Receiver construction bounds checks.
        assert!(GaussianCausticReceiver::new(f32::NAN, Vec2::ZERO, 0.1, [8, 8]).is_none());
        assert!(GaussianCausticReceiver::new(-1.0, Vec2::splat(f32::INFINITY), 0.1, [8, 8]).is_none());
        assert!(GaussianCausticReceiver::new(-1.0, Vec2::ZERO, 0.0, [8, 8]).is_none());
        assert!(GaussianCausticReceiver::new(-1.0, Vec2::ZERO, -0.5, [8, 8]).is_none());
        assert!(GaussianCausticReceiver::new(-1.0, Vec2::ZERO, 0.1, [0, 8]).is_none());
        assert!(GaussianCausticReceiver::new(-1.0, Vec2::ZERO, 0.1, [usize::MAX, 2]).is_none());
        assert!(
            GaussianCausticReceiver::new(-1.0, Vec2::ZERO, 0.1, [MAX_RECEIVER_CELLS + 1, 1])
                .is_none()
        );

        let optics = calibrated_clear_water();
        let valid = GaussianCausticSample {
            surface_position_m: Vec3::ZERO,
            outward_normal: Vec3::Y,
            direction_to_sun: Vec3::Y,
            incident_power_w: Vec3::new(3.0, 2.0, 1.0),
            receiver_sigma_xz_m: Vec2::splat(0.12),
        };
        let invalid_samples = [
            GaussianCausticSample {
                surface_position_m: Vec3::new(f32::NAN, 0.0, 0.0),
                ..valid
            },
            GaussianCausticSample {
                surface_position_m: Vec3::new(0.0, f32::INFINITY, 0.0),
                ..valid
            },
            GaussianCausticSample {
                outward_normal: Vec3::new(f32::NAN, 1.0, 0.0),
                ..valid
            },
            GaussianCausticSample {
                direction_to_sun: Vec3::new(f32::INFINITY, 1.0, 0.0),
                ..valid
            },
            GaussianCausticSample {
                incident_power_w: Vec3::new(1.0, f32::NAN, 1.0),
                ..valid
            },
            GaussianCausticSample {
                incident_power_w: Vec3::new(1.0, -0.1, 1.0),
                ..valid
            },
            GaussianCausticSample {
                receiver_sigma_xz_m: Vec2::new(0.0, 0.1),
                ..valid
            },
            GaussianCausticSample {
                receiver_sigma_xz_m: Vec2::new(-0.1, 0.1),
                ..valid
            },
            GaussianCausticSample {
                receiver_sigma_xz_m: Vec2::new(f32::MAX, 0.1),
                ..valid
            },
            // Below receiver plane
            GaussianCausticSample {
                surface_position_m: Vec3::new(0.0, -2.5, 0.0),
                ..valid
            },
            // Grazing / back-facing sun (non-entering)
            GaussianCausticSample {
                direction_to_sun: Vec3::new(1.0, 0.0, 0.0),
                ..valid
            },
            GaussianCausticSample {
                direction_to_sun: Vec3::new(0.5, -0.8, 0.0),
                ..valid
            },
            // Near-vertical face where refracted ray is nearly horizontal (ray.y >= -1e-8)
            GaussianCausticSample {
                outward_normal: Vec3::new(1.0, 1e-9, 0.0),
                direction_to_sun: Vec3::new(1.0, 1e-9, 0.0),
                ..valid
            },
            // Huge position overflowing path/receiver bounds
            GaussianCausticSample {
                surface_position_m: Vec3::new(-f32::MAX, f32::MAX, 0.0),
                direction_to_sun: Vec3::new(0.9, 0.4, 0.0),
                ..valid
            },
            // Inverted normal
            GaussianCausticSample {
                outward_normal: Vec3::NEG_Y,
                ..valid
            },
            // Zero normal
            GaussianCausticSample {
                outward_normal: Vec3::ZERO,
                ..valid
            },
        ];

        // Invalid-only batch must leave receiver completely untouched, partition rejections
        // strictly between non-finite/overflow (7) and geometric/domain (9), and report
        // zero residual.
        let mut untouched =
            GaussianCausticReceiver::new(-2.0, Vec2::splat(-2.0), 0.1, [40, 40]).unwrap();
        let invalid_receipt =
            calibrate_gaussian_caustic_batch(&mut untouched, &invalid_samples, &optics, |_, _| {
                false
            });
        let expected_nonfinite = 7; // 5 non-finite inputs + sigma*3 overflow + position overflow
        let expected_geometric = invalid_samples.len() - expected_nonfinite;
        assert_eq!(invalid_receipt.samples_accepted, 0);
        assert_eq!(
            invalid_receipt.samples_rejected_nonfinite,
            expected_nonfinite
        );
        assert_eq!(invalid_receipt.samples_rejected, expected_geometric);
        assert_eq!(
            invalid_receipt.samples_accepted
                + invalid_receipt.samples_rejected
                + invalid_receipt.samples_rejected_nonfinite,
            invalid_samples.len()
        );
        assert_eq!(invalid_receipt.residual_rel_err, 0.0);
        assert!(untouched.cell_power_w().iter().all(|p| *p == DVec3::ZERO));

        // Bad optics (NaN / negative extinction) must also reject cleanly.
        let mut bad_optics = optics;
        bad_optics.absorption = Vec3::new(f32::NAN, 0.1, 0.1);
        assert!(untouched.accumulate(valid, &bad_optics, |_, _| false).is_none());
        let bad_optics_nan =
            calibrate_gaussian_caustic_batch(&mut untouched, &[valid], &bad_optics, |_, _| false);
        assert_eq!(bad_optics_nan.samples_rejected_nonfinite, 1);
        assert_eq!(bad_optics_nan.samples_rejected, 0);
        bad_optics.absorption = Vec3::new(-0.1, 0.1, 0.1);
        assert!(untouched.accumulate(valid, &bad_optics, |_, _| false).is_none());
        let bad_optics_neg =
            calibrate_gaussian_caustic_batch(&mut untouched, &[valid], &bad_optics, |_, _| false);
        assert_eq!(bad_optics_neg.samples_rejected_nonfinite, 0);
        assert_eq!(bad_optics_neg.samples_rejected, 1);

        // Mixed batch: 1 valid + all invalid.
        let mut mixed = vec![valid];
        mixed.extend_from_slice(&invalid_samples);
        let mut receiver =
            GaussianCausticReceiver::new(-2.0, Vec2::splat(-2.0), 0.1, [40, 40]).unwrap();
        let receipt =
            calibrate_gaussian_caustic_batch(&mut receiver, &mixed, &optics, |_, _| false);
        assert_eq!(receipt.samples_accepted, 1);
        assert_eq!(receipt.samples_rejected_nonfinite, expected_nonfinite);
        assert_eq!(receipt.samples_rejected, expected_geometric);
        assert_eq!(
            receipt.samples_accepted + receipt.samples_rejected + receipt.samples_rejected_nonfinite,
            mixed.len()
        );
        assert!(receipt.residual_rel_err < 1e-12);
        let non_finite = receiver
            .cell_power_w()
            .iter()
            .filter(|p| !p.is_finite())
            .count();
        assert_eq!(non_finite, 0);

        // Grazing air->water ray refracts cleanly near the critical angle with reflectance -> 1.
        let grazing = GaussianCausticSample {
            direction_to_sun: Vec3::new(1.0, 1e-6, 0.0).normalize(),
            ..valid
        };
        let mut grazing_receiver =
            GaussianCausticReceiver::new(-2.0, Vec2::splat(-4.0), 0.1, [80, 80]).unwrap();
        let grazing_receipt =
            calibrate_gaussian_caustic_batch(&mut grazing_receiver, &[grazing], &optics, |_, _| {
                false
            });
        assert_eq!(grazing_receipt.samples_accepted, 1);
        assert_eq!(grazing_receipt.samples_rejected, 0);
        assert_eq!(grazing_receipt.samples_rejected_nonfinite, 0);
        assert!(grazing_receipt.residual_rel_err < 1e-12);
        assert!(grazing_receipt.reflected_w.x > 0.99 * f64::from(valid.incident_power_w.x));

        // Zero-alloc steady-state check: warm up with a cell-centered sample (max 9-cell span),
        // then verify scratch capacities stay invariant across 64 shifted splats.
        let warmup = GaussianCausticSample {
            surface_position_m: Vec3::new(0.05, 0.0, -0.05),
            ..valid
        };
        assert!(receiver.accumulate(warmup, &optics, |_, _| false).is_some());
        let cap_x = receiver.x_weights.capacity();
        let cap_z = receiver.z_weights.capacity();
        assert!(cap_x > 0 && cap_z > 0);
        for i in 0..64 {
            let offset = (i as f32 - 32.0) * 0.025;
            let s = GaussianCausticSample {
                surface_position_m: Vec3::new(offset, 0.0, -offset),
                ..valid
            };
            assert!(receiver.accumulate(s, &optics, |_, _| false).is_some());
        }
        assert_eq!(receiver.x_weights.capacity(), cap_x);
        assert_eq!(receiver.z_weights.capacity(), cap_z);
    }

    #[test]
    fn focused_rippled_lens_surface_exceeds_flat_baseline_by_more_than_1_5x() {
        let optics = calibrated_clear_water();
        let [w, h] = [64, 64];
        let step = 0.06_f32;
        let extent_m = w as f32 * step;
        let min_xz = Vec2::splat(-0.5 * extent_m);
        let depth_y = -2.6_f32;

        // Smooth converging convex Gaussian water lens: h(r) = A * exp(-r² / (2 σ²)).
        // Focal length near axis ≈ 4 σ² / A ≈ 2.6 m matches receiver depth.
        let amp = 0.42_f32;
        let lens_sigma = 0.52_f32;
        let inv_s2 = 1.0 / (lens_sigma * lens_sigma);

        let eval_peak = |rippled: bool| {
            let mut receiver =
                GaussianCausticReceiver::new(depth_y, min_xz, step, [w, h]).unwrap();
            let mut samples = Vec::new();
            for iz in -32..=32 {
                for ix in -32..=32 {
                    let x = ix as f32 * step;
                    let z = iz as f32 * step;
                    let (height, normal) = if rippled {
                        let r2 = x * x + z * z;
                        let g = amp * (-0.5 * r2 * inv_s2).exp();
                        let dh_dx = -g * x * inv_s2;
                        let dh_dz = -g * z * inv_s2;
                        (g, Vec3::new(-dh_dx, 1.0, -dh_dz).normalize())
                    } else {
                        (0.0, Vec3::Y)
                    };
                    // Collimated vertical sun beam: projected power on horizontal patch is E0 * dx * dz.
                    let watts = 150.0 * step * step;
                    samples.push(GaussianCausticSample {
                        surface_position_m: Vec3::new(x, height, z),
                        outward_normal: normal,
                        direction_to_sun: Vec3::Y,
                        incident_power_w: Vec3::new(1.0, 0.98, 0.95) * watts,
                        receiver_sigma_xz_m: Vec2::splat(0.05),
                    });
                }
            }
            let receipt = calibrate_gaussian_caustic_batch(&mut receiver, &samples, &optics, |_, _| {
                false
            });
            assert_eq!(receipt.samples_rejected, 0);
            assert_eq!(receipt.samples_rejected_nonfinite, 0);
            assert!(receipt.residual_rel_err < 1e-12);
            let peak = (0..w * h)
                .map(|i| {
                    receiver
                        .cell_irradiance_w_m2(i % w, i / w)
                        .unwrap()
                        .element_sum()
                        / 3.0
                })
                .fold(0.0_f64, f64::max);
            (peak, receipt)
        };

        let (flat_peak, _) = eval_peak(false);
        let (lens_peak, _) = eval_peak(true);
        let focus_ratio = lens_peak / flat_peak;
        assert!(
            focus_ratio > 1.5,
            "expected focused lens caustic ratio > 1.5, got {focus_ratio:.3} (flat={flat_peak:.2}, lens={lens_peak:.2})"
        );
        println!(
            "Focused lens oracle: flat_peak={flat_peak:.3} W/m², lens_peak={lens_peak:.3} W/m², focus_ratio={focus_ratio:.3}x"
        );
    }

    #[test]
    fn large_world_coordinates_preserve_f64_subcell_offset_precision() {
        let optics = calibrated_clear_water();
        let origin_xz = 1_000_000.0_f32;
        let cell_m = 0.05_f32;
        let mut receiver =
            GaussianCausticReceiver::new(-2.0, Vec2::splat(origin_xz), cell_m, [64, 64]).unwrap();
        // At 1e6 m, f32 ULP is 0.0625 m (> cell_m = 0.05 m). Keep projected hit offset in f64
        // so the sub-ULP refraction displacement still deposits cleanly inside the receiver
        // and matches the local origin-shifted reference.
        let sample = GaussianCausticSample {
            surface_position_m: Vec3::new(origin_xz + 1.5, 0.0, origin_xz + 1.5),
            outward_normal: Vec3::Y,
            direction_to_sun: Vec3::new(0.02, 1.0, -0.015).normalize(),
            incident_power_w: Vec3::new(2.0, 1.5, 1.0),
            receiver_sigma_xz_m: Vec2::splat(0.12),
        };
        let mut local_receiver =
            GaussianCausticReceiver::new(-2.0, Vec2::ZERO, cell_m, [64, 64]).unwrap();
        let local_sample = GaussianCausticSample {
            surface_position_m: Vec3::new(1.5, 0.0, 1.5),
            ..sample
        };
        let far_r = receiver.accumulate(sample, &optics, |_, _| false).unwrap();
        let local_r = local_receiver
            .accumulate(local_sample, &optics, |_, _| false)
            .unwrap();
        assert!(far_r.received_w.abs_diff_eq(local_r.received_w, 1e-12));
        assert!(accounted(far_r).abs_diff_eq(sample.incident_power_w.as_dvec3(), 1e-12));
        let max_cell_diff = receiver
            .cell_power_w()
            .iter()
            .zip(local_receiver.cell_power_w())
            .map(|(a, b)| (*a - *b).abs().max_element())
            .fold(0.0_f64, f64::max);
        assert!(
            max_cell_diff < 1e-9,
            "large-world f64 offset drift exceeded 1e-9 W: max_cell_diff={max_cell_diff:.3e}"
        );
    }

    #[test]
    fn cross_check_against_reference_pt_sms_oracle() {
        use crate::gpu_pathtracer::{GpuPathCamera, GpuPathTriangle};
        use crate::rays_house::reference_pt::{
            ReferenceCausticsConfig, ReferencePathTracer, ReferencePtConfig,
        };
        use crate::rays_house::RaysHouseLight;
        use crate::rays_house::scene_contract::{
            ContractLightEntry, ContractMeshAsset, GPU_INSTANCE_GLASS_OR_WATER, GpuMaterialDesc,
            GpuSceneContract,
        };
        use bevy_math::Mat4;
        use std::f64::consts::PI;

        let make_quad = |half: f32, y: f32, n: [f32; 3]| -> Vec<GpuPathTriangle> {
            let p0 = [-half, y, -half, 1.0];
            let p1 = [half, y, -half, 1.0];
            let p2 = [half, y, half, 1.0];
            let p3 = [-half, y, half, 1.0];
            let nv = [n[0], n[1], n[2], 0.0];
            vec![
                GpuPathTriangle {
                    p0,
                    p1,
                    p2,
                    n0: nv,
                    n1: nv,
                    n2: nv,
                    ..Default::default()
                },
                GpuPathTriangle {
                    p0,
                    p1: p2,
                    p2: p3,
                    n0: nv,
                    n1: nv,
                    n2: nv,
                    ..Default::default()
                },
            ]
        };

        // Coastal3C gives crisp R/G/B Beer-Lambert separation: extinction ≈ [0.575, 0.272, 0.228] /m.
        let optics = JerlovWaterOptics::from_jerlov_type(JerlovWaterType::Coastal3C);
        let sigma_rgb = optics.extinction().to_array();
        let sun_to_light = Vec3::new(0.35, 0.90, 0.0).normalize();
        let sun_dir_to_world = -sun_to_light;
        let sun_irradiance = 100.0_f32;
        let seabed_albedo = 0.85_f32;
        let seabed_roughness = 1.0_f32;
        let seabed_metallic = 0.0_f32;

        // Unit normalization between the two solvers:
        // - `GaussianCausticSample.incident_power_w` is beam power in watts: E0 * area * cos_i.
        // - `GaussianCausticReceiver::cell_irradiance_w_m2` is horizontal seabed irradiance (W/m²):
        //   E0 * cos_i * (1 - F) * exp(-sigma * d_int).
        // - `ReferencePathTracer::render_with_caustics` returns camera-observed linear HDR
        //   exitant radiance (W/(sr·m²)): BRDF(n, v, l) * E_seabed, where for a gray Lambertian
        //   seabed (roughness=1.0, metallic=0.0, f0=0.04) the BRDF factor is nearly albedo/pi
        //   modulo the small GGX dielectric sheen term.
        let run_reference_pt = |depth_m: f32, extinction_rgb: [f32; 3]| -> (DVec3, u64, f64) {
            let mut scene = GpuSceneContract::new();
            let seabed_m = scene.alloc_mesh_id();
            let water_m = scene.alloc_mesh_id();
            let seabed_mat = scene.alloc_material_id();
            let water_mat = scene.alloc_material_id();

            scene.upsert_material(
                seabed_mat,
                GpuMaterialDesc::pbr([seabed_albedo; 3], seabed_roughness, seabed_metallic),
            );
            scene.upsert_material(
                water_mat,
                GpuMaterialDesc::glass(WATER_IOR, 0.02, extinction_rgb),
            );
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                seabed_m,
                make_quad(20.0, -depth_m, [0.0, 1.0, 0.0]),
                None,
            ));
            // Single-sheet air->water interface matching GaussianCaustics's single refraction
            // into a submerged seabed (no spurious bottom water->air exit interface).
            scene.upsert_mesh(ContractMeshAsset::from_triangles(
                water_m,
                make_quad(20.0, 0.0, [0.0, 1.0, 0.0]),
                None,
            ));
            let si = scene.alloc_instance_id();
            let wi = scene.alloc_instance_id();
            scene.upsert_instance(si, seabed_m, seabed_mat, Mat4::IDENTITY, 0);
            scene.upsert_instance(
                wi,
                water_m,
                water_mat,
                Mat4::IDENTITY,
                GPU_INSTANCE_GLASS_OR_WATER,
            );
            let lid = scene.alloc_light_id();
            scene.upsert_light(ContractLightEntry {
                id: lid,
                light: RaysHouseLight {
                    pos_radius: [0.0, 20.0, 0.0, 0.0],
                    color_power: [sun_irradiance, sun_irradiance, sun_irradiance, sun_irradiance],
                    dir_kind: [sun_dir_to_world.x, sun_dir_to_world.y, sun_dir_to_world.z, 1.0],
                },
                tri_vertices: None,
                source_instance: None,
            });

            let pt = ReferencePathTracer::new();
            // Underwater camera looking straight down at (0, -depth_m, 0) so primary ray sees
            // the seabed directly without crossing the air->water plane a second time.
            let cfg = ReferencePtConfig {
                camera: GpuPathCamera {
                    origin: Vec3::new(0.0, -depth_m + 0.3, 0.0),
                    target: Vec3::new(0.0, -depth_m, 0.0),
                    up: Vec3::NEG_Z,
                    fov_y_radians: 30.0_f32.to_radians(),
                    aspect_ratio: 1.0,
                    aperture: 0.0,
                    focus_dist: 0.3,
                },
                width: 3,
                height: 3,
                spp: 1,
                max_bounces: 1,
                sky_radiance: [0.0, 0.0, 0.0],
                shadow_bias: 1e-4,
                seed: 1009,
                clamp_radiance: 1000.0,
            };
            let (off_out, off_hits) =
                pt.render_with_caustics(&mut scene, &cfg, ReferenceCausticsConfig::default());
            assert_eq!(off_hits, 0);
            let (on_out, on_hits) = pt.render_with_caustics(
                &mut scene,
                &cfg,
                ReferenceCausticsConfig {
                    enabled: true,
                    max_iters: 16,
                    samples: 1,
                },
            );
            let center = on_out.pixels[4];
            let off_center = off_out.pixels[4];
            (
                DVec3::new(center[0] as f64, center[1] as f64, center[2] as f64),
                on_hits,
                (off_center[0] + off_center[1] + off_center[2]) as f64 / 3.0,
            )
        };

        // Measure GaussianCaustics steady-state horizontal seabed irradiance (W/m²) for a
        // uniform flat air->water sheet illuminated by the same collimated sun.
        let run_gaussian_caustics = |depth_m: f32, water_optics: &JerlovWaterOptics| -> DVec3 {
            let cell_m = 0.05_f32;
            let extent = 80_usize;
            let half = 0.5 * extent as f32 * cell_m;
            let mut receiver =
                GaussianCausticReceiver::new(-depth_m, Vec2::splat(-half), cell_m, [extent, extent])
                    .unwrap();
            let cos_i = sun_to_light.y;
            let power_per_cell = sun_irradiance * cell_m * cell_m * cos_i;
            // Shift surface grid horizontally along the refracted ray so the sample grid
            // fully covers the center cell on the seabed at every depth.
            let n = f64::from(WATER_IOR);
            let sin_t = (f64::from(sun_to_light.x) / n).clamp(-1.0, 1.0);
            let shift_x = f64::from(depth_m) * sin_t / (1.0 - sin_t * sin_t).sqrt();
            let mut samples = Vec::new();
            for iz in -12..=12 {
                for ix in -12..=12 {
                    samples.push(GaussianCausticSample {
                        surface_position_m: Vec3::new(
                            shift_x as f32 + ix as f32 * cell_m,
                            0.0,
                            iz as f32 * cell_m,
                        ),
                        outward_normal: Vec3::Y,
                        direction_to_sun: sun_to_light,
                        incident_power_w: Vec3::splat(power_per_cell),
                        receiver_sigma_xz_m: Vec2::splat(0.05),
                    });
                }
            }
            let receipt =
                calibrate_gaussian_caustic_batch(&mut receiver, &samples, water_optics, |_, _| {
                    false
                });
            assert_eq!(receipt.samples_rejected, 0);
            assert_eq!(receipt.samples_rejected_nonfinite, 0);
            assert!(receipt.residual_rel_err < 1e-12);
            receiver.cell_irradiance_w_m2(extent / 2, extent / 2).unwrap()
        };

        // Exact dielectric GGX+Lambertian BRDF factor evaluated by ReferencePathTracer for
        // n = +Y, v = +Y, l = refracted direction into water toward sun, roughness = 1.0, f0 = 0.04.
        let n_w = f64::from(WATER_IOR);
        let sin_i = (1.0 - f64::from(sun_to_light.y).powi(2)).max(0.0).sqrt();
        let sin_t = sin_i / n_w;
        let cos_t = (1.0 - sin_t * sin_t).sqrt();
        let l_in = bevy_math::DVec3::new(sin_t, cos_t, 0.0).normalize();
        let v = bevy_math::DVec3::Y;
        let h = (v + l_in).normalize();
        let ndotl = l_in.y;
        let ndotv = 1.0_f64;
        let ndoth = h.y;
        let vdoth = h.y;
        let a2 = 1.0_f64;
        let d_ggx = a2 / (PI * (ndoth * ndoth * (a2 - 1.0) + 1.0).powi(2));
        let g1_v = 2.0 * ndotv / (ndotv + (a2 + (1.0 - a2) * ndotv * ndotv).sqrt());
        let g1_l = 2.0 * ndotl / (ndotl + (a2 + (1.0 - a2) * ndotl * ndotl).sqrt());
        let f_schlick = 0.04 + 0.96 * (1.0 - vdoth).powi(5);
        let brdf_spec = (d_ggx * g1_v * g1_l * f_schlick) / (4.0 * ndotv * ndotl);
        let brdf_diff = (1.0 - f_schlick) * f64::from(seabed_albedo) / PI;
        let pt_brdf_factor = brdf_diff + brdf_spec;

        let zero_optics = JerlovWaterOptics {
            absorption: Vec3::ZERO,
            scattering: Vec3::ZERO,
            ..optics
        };
        let (pt_clear, clear_hits, off_clear) = run_reference_pt(1.0, [0.0; 3]);
        assert!(
            clear_hits > 0 && off_clear < 1e-4,
            "clear SMS check failed: clear_hits={clear_hits}, off_clear={off_clear:.6}, pt_clear={pt_clear:?}"
        );
        let gc_clear = run_gaussian_caustics(1.0, &zero_optics);
        let clear_ratio = (pt_clear / pt_brdf_factor) / gc_clear;
        assert!(
            clear_ratio.abs_diff_eq(DVec3::ONE, 2e-3),
            "zero-absorption transmission mismatch vs ReferencePathTracer: ratio={clear_ratio:?}, pt={pt_clear:?}, gc={gc_clear:?}, brdf={pt_brdf_factor:.6}"
        );

        let (pt_d1, hits_d1, off_d1) = run_reference_pt(1.0, sigma_rgb);
        let (pt_d4, hits_d4, off_d4) = run_reference_pt(4.0, sigma_rgb);
        assert!(
            hits_d1 > 0 && hits_d4 > 0 && off_d1 < 1e-4 && off_d4 < 1e-4,
            "Coastal3C SMS check failed: hits_d1={hits_d1}, hits_d4={hits_d4}, off_d1={off_d1:.6}, off_d4={off_d4:.6}"
        );

        let gc_d1 = run_gaussian_caustics(1.0, &optics);
        let gc_d4 = run_gaussian_caustics(4.0, &optics);

        let norm_err_d1 = ((pt_d1 / pt_brdf_factor) / gc_d1 - DVec3::ONE)
            .abs()
            .max_element();
        let norm_err_d4 = ((pt_d4 / pt_brdf_factor) / gc_d4 - DVec3::ONE)
            .abs()
            .max_element();
        assert!(
            norm_err_d1 < 2e-3 && norm_err_d4 < 2e-3,
            "Coastal3C seabed irradiance mismatch vs ReferencePathTracer: err_d1={norm_err_d1:.3e}, err_d4={norm_err_d4:.3e}"
        );

        // Beer-Lambert depth attenuation ratio (4 m / 1 m): BRDF cancels identically!
        let pt_depth_ratio = pt_d4 / pt_d1;
        let gc_depth_ratio = gc_d4 / gc_d1;
        let depth_ratio_rel_err = ((pt_depth_ratio - gc_depth_ratio) / gc_depth_ratio)
            .abs()
            .max_element();
        assert!(
            depth_ratio_rel_err < 2e-3,
            "Beer-Lambert depth ratio mismatch: pt={pt_depth_ratio:?}, gc={gc_depth_ratio:?}, rel_err={depth_ratio_rel_err:.3e}"
        );
        assert!(
            pt_depth_ratio.x < pt_depth_ratio.y && pt_depth_ratio.y < pt_depth_ratio.z,
            "expected ReferencePathTracer R < G < B attenuation, got {pt_depth_ratio:?}"
        );
        assert!(
            gc_depth_ratio.x < gc_depth_ratio.y && gc_depth_ratio.y < gc_depth_ratio.z,
            "expected GaussianCaustics R < G < B attenuation, got {gc_depth_ratio:?}"
        );

        println!(
            "SMS oracle cross-check (#1009 ReferencePathTracer, Coastal3C, tilted sun): \
             pt_brdf={pt_brdf_factor:.6} (albedo/pi={:.6}), norm_err_d1={norm_err_d1:.3e}, norm_err_d4={norm_err_d4:.3e}, \
             pt_ratio_4m_1m=[{:.5}, {:.5}, {:.5}], gc_ratio_4m_1m=[{:.5}, {:.5}, {:.5}], rel_err={depth_ratio_rel_err:.3e}",
            f64::from(seabed_albedo) / PI,
            pt_depth_ratio.x,
            pt_depth_ratio.y,
            pt_depth_ratio.z,
            gc_depth_ratio.x,
            gc_depth_ratio.y,
            gc_depth_ratio.z,
        );
    }

    #[test]
    #[ignore = "release throughput bench; run with --release -- --ignored --nocapture"]
    fn bench_gaussian_caustic_accumulate_throughput_release() {
        use std::hint::black_box;
        use std::time::Instant;

        let optics = calibrated_clear_water();
        let mut receiver =
            GaussianCausticReceiver::new(-2.5, Vec2::splat(-4.0), 0.05, [160, 160]).unwrap();
        let sample_count = 100_000_usize;
        let samples: Vec<GaussianCausticSample> = (0..sample_count)
            .map(|i| {
                let t = i as f32 * 0.001;
                GaussianCausticSample {
                    surface_position_m: Vec3::new((t.sin()) * 2.5, 0.0, (t * 1.3).cos() * 2.5),
                    outward_normal: Vec3::new(0.12 * (t * 2.1).sin(), 1.0, 0.10 * (t * 1.7).cos())
                        .normalize(),
                    direction_to_sun: Vec3::new(0.25, 0.96, -0.1).normalize(),
                    incident_power_w: Vec3::new(1.0, 0.95, 0.90),
                    receiver_sigma_xz_m: Vec2::splat(0.055),
                }
            })
            .collect();

        // Warm high-water-mark scratch buffers before timing.
        let warmup = calibrate_gaussian_caustic_batch(&mut receiver, &samples[..256], &optics, |_, _| false);
        assert_eq!(warmup.samples_accepted, 256);
        let cap_x = receiver.x_weights.capacity();
        let cap_z = receiver.z_weights.capacity();

        let mut rounds_samples_per_ms = Vec::with_capacity(5);
        for _ in 0..5 {
            let start = Instant::now();
            let receipt = calibrate_gaussian_caustic_batch(
                &mut receiver,
                black_box(&samples),
                black_box(&optics),
                |_, _| false,
            );
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            black_box(receipt);
            rounds_samples_per_ms.push(sample_count as f64 / elapsed_ms);
        }
        assert_eq!(receiver.x_weights.capacity(), cap_x);
        assert_eq!(receiver.z_weights.capacity(), cap_z);

        rounds_samples_per_ms.sort_by(|a, b| a.total_cmp(b));
        let min_s = rounds_samples_per_ms[0];
        let p50_s = rounds_samples_per_ms[2];
        let max_s = rounds_samples_per_ms[4];
        println!(
            "PERF gaussian_caustics (--release, n={sample_count}, 5 rounds, cap={cap_x}x{cap_z}): \
             min={min_s:.1} samples/ms, p50={p50_s:.1} samples/ms ({:.1} ns/sample), max={max_s:.1} samples/ms",
            1e6 / p50_s
        );
    }

    fn gaussian_caustics_create_test_device() -> Option<(wgpu::Device, wgpu::Queue, wgpu::AdapterInfo)>
    {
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
            label: Some("gaussian_caustics_test_device"),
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
    fn gaussian_caustics_wgsl_naga_strict_validation() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        let module = wgpu::naga::front::wgsl::parse_str(WGSL_GAUSSIAN_CAUSTICS_SPLAT)
            .unwrap_or_else(|e| {
                panic!(
                    "WGSL_GAUSSIAN_CAUSTICS_SPLAT parse failed:\n{}",
                    e.emit_to_string(WGSL_GAUSSIAN_CAUSTICS_SPLAT)
                )
            });
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .expect("WGSL_GAUSSIAN_CAUSTICS_SPLAT must pass strict Naga validation");
    }

    #[test]
    fn gaussian_caustics_gpu_parity_and_bench() {
        let Some((device, queue, info)) = gaussian_caustics_create_test_device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };

        // 1. CPU <-> GPU parity with Coastal3C (clear R < G < B Beer-Lambert trend), tilted normals,
        //    occluded flag, and poisoned samples (NaN/Inf/negative/grazing/below receiver).
        let optics = JerlovWaterOptics::from_jerlov_type(JerlovWaterType::Coastal3C);
        let extent = [64u32, 64u32];
        let y_m = -4.0_f32;
        let min_xz = Vec2::splat(-3.2);
        let cell_m = 0.1_f32;
        let mut cpu_recv =
            GaussianCausticReceiver::new(y_m, min_xz, cell_m, [extent[0] as usize, extent[1] as usize])
                .unwrap();

        let mut samples = Vec::new();
        let mut occluded_flags = Vec::new();
        let sun = Vec3::new(0.28, 0.96, -0.08).normalize();
        for iz in -10..=10 {
            for ix in -10..=10 {
                let x = ix as f32 * 0.18;
                let z = iz as f32 * 0.18;
                let normal = Vec3::new(0.2 * (x * 1.3).sin(), 1.0, 0.18 * (z * 1.1).cos()).normalize();
                samples.push(GaussianCausticSample {
                    surface_position_m: Vec3::new(x, 0.08 * (x + z).cos(), z),
                    outward_normal: normal,
                    direction_to_sun: sun,
                    incident_power_w: Vec3::new(2.0, 2.0, 2.0),
                    receiver_sigma_xz_m: Vec2::new(0.11, 0.13),
                });
                occluded_flags.push(ix == 0 && iz == 0);
            }
        }
        // Append poisoned samples: must be rejected cleanly with zero NaN/Inf.
        let valid = samples[0];
        let poisoned = [
            GaussianCausticSample {
                surface_position_m: Vec3::new(f32::NAN, 0.0, 0.0),
                ..valid
            },
            GaussianCausticSample {
                outward_normal: Vec3::ZERO,
                ..valid
            },
            GaussianCausticSample {
                direction_to_sun: Vec3::new(0.0, -1.0, 0.0),
                ..valid
            },
            GaussianCausticSample {
                incident_power_w: Vec3::new(1.0, -0.5, f32::INFINITY),
                ..valid
            },
            GaussianCausticSample {
                receiver_sigma_xz_m: Vec2::new(0.0, 0.1),
                ..valid
            },
            GaussianCausticSample {
                surface_position_m: Vec3::new(0.0, y_m - 0.5, 0.0),
                ..valid
            },
        ];
        for p in poisoned {
            samples.push(p);
            occluded_flags.push(false);
        }

        let mut gpu_samples = Vec::with_capacity(samples.len());
        let mut cpu_incident_total = DVec3::ZERO;
        for (&s, &occ) in samples.iter().zip(&occluded_flags) {
            gpu_samples.push(GaussianCausticSampleGpu::from_sample(s, occ));
            if let Some(r) = cpu_recv.accumulate(s, &optics, |_, _| occ) {
                if !occ {
                    cpu_incident_total += s.incident_power_w.as_dvec3();
                }
                let _ = r;
            }
        }

        let mut runner = GaussianCausticsGpuRunner::new(&device, extent, gpu_samples.len() as u32);
        runner.set_receiver_and_optics(
            &queue,
            y_m,
            min_xz,
            cell_m,
            &optics,
            gpu_samples.len() as u32,
            DEFAULT_CAUSTIC_FIXED_POINT_SCALE,
        );
        runner.upload_samples(&queue, &gpu_samples);
        let _ = runner.dispatch_timed(&device, &queue, gpu_samples.len() as u32);
        let gpu_cells = runner.readback_cell_power_w(&device, &queue);

        let mut max_cell_err = 0.0_f64;
        let mut non_finite = 0usize;
        let mut cpu_sum = DVec3::ZERO;
        let mut gpu_sum = DVec3::ZERO;
        for (c, g) in cpu_recv.cell_power_w().iter().zip(&gpu_cells) {
            if g.iter().any(|v| !v.is_finite()) {
                non_finite += 1;
                continue;
            }
            cpu_sum += *c;
            gpu_sum += DVec3::new(g[0] as f64, g[1] as f64, g[2] as f64);
            for ch in 0..3 {
                max_cell_err = max_cell_err.max((c[ch] - g[ch] as f64).abs());
            }
        }
        assert_eq!(non_finite, 0, "GPU emitted non-finite caustic values");
        let sum_rel_err = ((gpu_sum - cpu_sum) / cpu_sum.max(DVec3::splat(1e-9)))
            .abs()
            .max_element();
        assert!(
            max_cell_err < 5e-4 && sum_rel_err < 5e-4,
            "CPU<->GPU caustic parity drift: max_cell_err={max_cell_err:.3e}, sum_rel_err={sum_rel_err:.3e}"
        );
        // Energy conservation trend: Coastal3C at 4 m depth strictly satisfies R < G < B.
        assert!(
            gpu_sum.x < gpu_sum.y && gpu_sum.y < gpu_sum.z,
            "expected Jerlov Coastal3C R < G < B, got {gpu_sum:?}"
        );
        assert!(
            gpu_sum.x <= cpu_incident_total.x * 1.001
                && gpu_sum.y <= cpu_incident_total.y * 1.001
                && gpu_sum.z <= cpu_incident_total.z * 1.001
        );

        // 2. Real Apple M5 Metal gpu_ts benchmark (100,000 samples on 160x160 receiver).
        let bench_extent = [160u32, 160u32];
        let bench_n = 100_000usize;
        let bench_samples: Vec<GaussianCausticSampleGpu> = (0..bench_n)
            .map(|i| {
                let t = i as f32 * 0.001;
                GaussianCausticSampleGpu::from_sample(
                    GaussianCausticSample {
                        surface_position_m: Vec3::new(t.sin() * 2.5, 0.0, (t * 1.3).cos() * 2.5),
                        outward_normal: Vec3::new(
                            0.12 * (t * 2.1).sin(),
                            1.0,
                            0.10 * (t * 1.7).cos(),
                        )
                        .normalize(),
                        direction_to_sun: Vec3::new(0.25, 0.96, -0.1).normalize(),
                        incident_power_w: Vec3::new(1.0, 0.95, 0.90),
                        receiver_sigma_xz_m: Vec2::splat(0.055),
                    },
                    false,
                )
            })
            .collect();
        let mut bench_runner =
            GaussianCausticsGpuRunner::new(&device, bench_extent, bench_n as u32);
        bench_runner.set_receiver_and_optics(
            &queue,
            -2.5,
            Vec2::splat(-4.0),
            0.05,
            &JerlovWaterOptics::from_jerlov_type(JerlovWaterType::OceanicI),
            bench_n as u32,
            1024.0,
        );
        bench_runner.upload_samples(&queue, &bench_samples);

        // Active-clock warmup.
        let mut warm_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gaussian_caustics_warmup"),
        });
        for _ in 0..8 {
            bench_runner.encode_pass(&mut warm_enc, bench_n as u32, false);
        }
        queue.submit(std::iter::once(warm_enc.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        let mut gpu_ms = Vec::with_capacity(25);
        for _ in 0..25 {
            if let Some(ms) = bench_runner.dispatch_timed(&device, &queue, bench_n as u32) {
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
            let samples_per_ms = bench_n as f64 / p50;
            println!(
                "GAUSSIAN_CAUSTICS_BENCH[{} / {:?}]: 100k samples -> 160x160 | gpu_ts min={min:.3} ms p50={p50:.3} ms p99={p99:.3} ms | {samples_per_ms:.0} samples/ms | vram={resident_mib:.2} MiB | max_cell_err={max_cell_err:.3e} sum_rel_err={sum_rel_err:.3e} | R<G<B=({:.2}<{:.2}<{:.2}) | non_finite={non_finite}",
                info.name, info.backend, gpu_sum.x, gpu_sum.y, gpu_sum.z
            );
        } else {
            println!(
                "GAUSSIAN_CAUSTICS_BENCH[{} / {:?}]: TIMESTAMP_QUERY unavailable | max_cell_err={max_cell_err:.3e} sum_rel_err={sum_rel_err:.3e} | non_finite={non_finite}",
                info.name, info.backend
            );
        }
    }
}
