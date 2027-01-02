// SPDX-License-Identifier: MPL-2.0

use bevy_math::{DVec3, Quat, Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::causal_field::GaussianKernel3;

use super::{JerlovWaterOptics, WATER_IOR};
use crate::rays_house::backend::{MAX_DISPATCH_WORKGROUPS_PER_AXIS, compute_2d_dispatch_dims};

/// Maximum cells or samples fitting in a 2D `@workgroup_size(64, 1, 1)` dispatch without
/// exceeding `65,535` workgroups per axis or wrapping `u32` flattened indices.
const MAX_CAUSTICS_DISPATCH_ITEMS: u32 =
    ((u32::MAX / 64) / MAX_DISPATCH_WORKGROUPS_PER_AXIS) * MAX_DISPATCH_WORKGROUPS_PER_AXIS * 64;

/// Fixed-point power quantization factor (`u32` ticks per watt) used by
/// [`GAUSSIAN_CAUSTICS_WGSL`] for race-free `atomicAdd` accumulation (~0.98 mW resolution,
/// safe up to ~4.19 MW per cell before `u32` wrap).
pub const GAUSSIAN_CAUSTIC_POWER_SCALE: f32 = 1024.0;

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

/// Exact breakdown of caustic splats rejected by [`GaussianCausticReceiver`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CausticDropStats {
    /// Total rejected splats (`nonfinite + geometric`).
    pub total: u64,
    /// Splats rejected for non-finite inputs, optics extinction, or overflow.
    pub nonfinite: u64,
    /// Splats rejected for finite geometric/domain/bounds/TIR/kernel failures.
    pub geometric: u64,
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
    dropped_splat_nonfinite_count: u64,
    dropped_splat_geometric_count: u64,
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
            dropped_splat_nonfinite_count: 0,
            dropped_splat_geometric_count: 0,
        })
    }

    /// Total number of failed caustic splats rejected on this receiver.
    #[must_use]
    pub fn dropped_splat_count(&self) -> u64 {
        self.dropped_splat_nonfinite_count
            .saturating_add(self.dropped_splat_geometric_count)
    }

    /// Exact breakdown of failed caustic splats rejected on this receiver.
    #[must_use]
    pub fn dropped_splat_stats(&self) -> CausticDropStats {
        CausticDropStats {
            total: self.dropped_splat_count(),
            nonfinite: self.dropped_splat_nonfinite_count,
            geometric: self.dropped_splat_geometric_count,
        }
    }

    fn record_drop(&mut self, kind: RejectKind) {
        match kind {
            RejectKind::NonFinite => {
                self.dropped_splat_nonfinite_count =
                    self.dropped_splat_nonfinite_count.saturating_add(1);
            }
            RejectKind::Geometric => {
                self.dropped_splat_geometric_count =
                    self.dropped_splat_geometric_count.saturating_add(1);
            }
        }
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
    /// brightening in-bounds cells. Invalid or non-entering samples leave the receiver intact
    /// and increment [`Self::dropped_splat_count`] / [`Self::dropped_splat_stats`].
    #[must_use]
    pub fn accumulate(
        &mut self,
        sample: GaussianCausticSample,
        optics: &JerlovWaterOptics,
        is_occluded: impl FnOnce(Vec3, Vec3) -> bool,
    ) -> Option<GaussianCausticReceipt> {
        match self.accumulate_checked(sample, optics, is_occluded) {
            Ok(receipt) => Some(receipt),
            Err(_) => None,
        }
    }

    /// Like [`Self::accumulate`], returning both the optional receipt and the updated
    /// [`CausticDropStats`] snapshot so failed splat counts are never silently dropped.
    #[must_use]
    pub fn accumulate_with_stats(
        &mut self,
        sample: GaussianCausticSample,
        optics: &JerlovWaterOptics,
        is_occluded: impl FnOnce(Vec3, Vec3) -> bool,
    ) -> (Option<GaussianCausticReceipt>, CausticDropStats) {
        let receipt = self.accumulate(sample, optics, is_occluded);
        (receipt, self.dropped_splat_stats())
    }

    fn accumulate_checked(
        &mut self,
        sample: GaussianCausticSample,
        optics: &JerlovWaterOptics,
        is_occluded: impl FnOnce(Vec3, Vec3) -> bool,
    ) -> Result<GaussianCausticReceipt, RejectKind> {
        let result = self.accumulate_inner(sample, optics, is_occluded);
        if let Err(kind) = result {
            self.record_drop(kind);
        }
        result
    }

    fn accumulate_inner(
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
                    receiver.record_drop(RejectKind::NonFinite);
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

/// GPU-aligned 64-byte (`4 × vec4<f32>`) caustic sample matching [`GAUSSIAN_CAUSTICS_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GaussianCausticSampleGpu {
    /// `xyz` = air–water surface position (m), `w` = receiver X footprint σ (m).
    pub pos_sigma_x: [f32; 4],
    /// `xyz` = outward surface normal, `w` = receiver Z footprint σ (m).
    pub normal_sigma_z: [f32; 4],
    /// `xyz` = direction toward sun, `w` = incident red power (W).
    pub sun_power_r: [f32; 4],
    /// `x` = incident green power (W), `y` = incident blue power (W), `z` = occluded flag (`1.0` = occluded), `w` = reserved.
    pub power_gb_occluded: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<GaussianCausticSampleGpu>() == 64);
const _: () = assert!(std::mem::align_of::<GaussianCausticSampleGpu>() == 4);

impl GaussianCausticSampleGpu {
    /// Pack a [`GaussianCausticSample`] for upload to [`GAUSSIAN_CAUSTICS_WGSL`].
    #[must_use]
    pub const fn from_sample(sample: GaussianCausticSample, occluded: bool) -> Self {
        Self {
            pos_sigma_x: [
                sample.surface_position_m.x,
                sample.surface_position_m.y,
                sample.surface_position_m.z,
                sample.receiver_sigma_xz_m.x,
            ],
            normal_sigma_z: [
                sample.outward_normal.x,
                sample.outward_normal.y,
                sample.outward_normal.z,
                sample.receiver_sigma_xz_m.y,
            ],
            sun_power_r: [
                sample.direction_to_sun.x,
                sample.direction_to_sun.y,
                sample.direction_to_sun.z,
                sample.incident_power_w.x,
            ],
            power_gb_occluded: [
                sample.incident_power_w.y,
                sample.incident_power_w.z,
                if occluded { 1.0 } else { 0.0 },
                0.0,
            ],
        }
    }
}

/// GPU-aligned 64-byte uniform block (`3 × vec4<f32> + vec4<u32>`) for [`GAUSSIAN_CAUSTICS_WGSL`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GaussianCausticUniforms {
    /// `x` = receiver plane Y (m), `y` = `min_x_m`, `z` = `min_z_m`, `w` = `cell_size_m`.
    pub grid_params: [f32; 4],
    /// `xyz` = Jerlov RGB extinction (`1/m`), `w` = `WATER_IOR`.
    pub extinction_ior: [f32; 4],
    /// `x` = fixed-point power scale, `y` = `1 / (scale * cell_size_m²)`, `z`/`w` = reserved.
    pub scale_params: [f32; 4],
    /// `x` = `extent_x`, `y` = `extent_z`, `z` = `sample_count`, `w` = reserved.
    pub dims_count: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<GaussianCausticUniforms>() == 64);
const _: () = assert!(std::mem::align_of::<GaussianCausticUniforms>() == 4);

impl GaussianCausticUniforms {
    /// Build receiver uniforms matching [`GaussianCausticReceiver`] and [`JerlovWaterOptics`].
    #[must_use]
    pub fn new(
        y_m: f32,
        min_xz_m: Vec2,
        cell_size_m: f32,
        extent: [u32; 2],
        optics: &JerlovWaterOptics,
        sample_count: u32,
    ) -> Self {
        let ext = optics.extinction();
        let area = cell_size_m * cell_size_m;
        let inv_scale_area = if area > 0.0 && area.is_finite() {
            1.0 / (GAUSSIAN_CAUSTIC_POWER_SCALE * area)
        } else {
            0.0
        };
        Self {
            grid_params: [y_m, min_xz_m.x, min_xz_m.y, cell_size_m],
            extinction_ior: [ext.x, ext.y, ext.z, WATER_IOR],
            scale_params: [GAUSSIAN_CAUSTIC_POWER_SCALE, inv_scale_area, 0.0, 0.0],
            dims_count: [extent[0], extent[1], sample_count, 0],
        }
    }
}

/// Zero-readback WGSL compute shader accumulating Snell-refracted, Fresnel-weighted,
/// Jerlov-attenuated Gaussian caustic footprints into a fixed-point `atomic<u32>` grid and
/// resolving linear RGB irradiance (`W/m²`) directly on GPU.
/// Maximum storage buffers bound by any shader stage in `gaussian_caustics` (WebGPU core limit is 8).
pub const GAUSSIAN_CAUSTICS_MAX_STORAGE_BUFFERS_PER_STAGE: u32 = 3;

const _: () = assert!(GAUSSIAN_CAUSTICS_MAX_STORAGE_BUFFERS_PER_STAGE <= 8);

pub const GAUSSIAN_CAUSTICS_WGSL: &str = r#"
// Foreplay GaussianCaustics — Zero-Readback Compute Shader (MPL-2.0)

const THREE_SIGMA_OVER_SQRT2: f32 = 2.12132034;
const FRAC_1_SQRT_2: f32 = 0.70710678;
const MAX_FIXED_POINT_POWER: f32 = 4000000000.0;

struct GaussianCausticSampleGpu {
    pos_sigma_x: vec4<f32>,
    normal_sigma_z: vec4<f32>,
    sun_power_r: vec4<f32>,
    power_gb_occluded: vec4<f32>,
};

struct GaussianCausticUniforms {
    grid_params: vec4<f32>,
    extinction_ior: vec4<f32>,
    scale_params: vec4<f32>,
    dims_count: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: GaussianCausticUniforms;
@group(0) @binding(1) var<storage, read> samples: array<GaussianCausticSampleGpu>;
@group(0) @binding(2) var<storage, read_write> accum_power_u32: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> out_irradiance: array<vec4<f32>>;

fn is_finite_f32(x: f32) -> bool {
    return (x == x) && (abs(x) <= 3.402823e38);
}

fn is_finite_vec3(v: vec3<f32>) -> bool {
    return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z);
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

fn try_normalize_checked(v: vec3<f32>) -> vec4<f32> {
    if (!is_finite_vec3(v)) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let len_sq = dot(v, v);
    if (!is_finite_f32(len_sq) || len_sq <= 1e-12) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    return vec4<f32>(v * inverseSqrt(len_sq), 1.0);
}

fn quantize_power(watts: f32, scale: f32) -> u32 {
    let scaled = watts * scale;
    if (!is_finite_f32(scaled) || scaled <= 0.0) {
        return 0u;
    }
    return u32(min(scaled, MAX_FIXED_POINT_POWER) + 0.5);
}

@compute @workgroup_size(64, 1, 1)
fn cs_gaussian_caustics_clear(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let total = u.dims_count.x * u.dims_count.y;
    let idx = gid.y * (num_wg.x * 64u) + gid.x;
    if (idx >= total || idx >= arrayLength(&out_irradiance)) {
        return;
    }
    let base = idx * 3u;
    if (base + 2u >= arrayLength(&accum_power_u32)) {
        return;
    }
    atomicStore(&accum_power_u32[base + 0u], 0u);
    atomicStore(&accum_power_u32[base + 1u], 0u);
    atomicStore(&accum_power_u32[base + 2u], 0u);
    out_irradiance[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
}

@compute @workgroup_size(64, 1, 1)
fn cs_gaussian_caustics_splat(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let sample_idx = gid.y * (num_wg.x * 64u) + gid.x;
    if (sample_idx >= u.dims_count.z || sample_idx >= arrayLength(&samples)) {
        return;
    }
    let rec = samples[sample_idx];
    if (rec.power_gb_occluded.z > 0.5) {
        return;
    }
    let surf_pos = rec.pos_sigma_x.xyz;
    let sigma = vec2<f32>(rec.pos_sigma_x.w, rec.normal_sigma_z.w);
    let power_w = vec3<f32>(rec.sun_power_r.w, rec.power_gb_occluded.x, rec.power_gb_occluded.y);
    let y_m = u.grid_params.x;
    let cell_m = u.grid_params.w;
    let ext = u.extinction_ior.xyz;
    let n_water = u.extinction_ior.w;
    if (!is_finite_vec3(surf_pos) || !is_finite_vec3(power_w) || !is_finite_f32(sigma.x) || !is_finite_f32(sigma.y)
        || !is_finite_f32(y_m) || !is_finite_f32(u.grid_params.y) || !is_finite_f32(u.grid_params.z)
        || !is_finite_f32(cell_m) || cell_m <= 0.0
        || !is_finite_vec3(ext) || !is_finite_f32(n_water) || n_water <= 0.0) {
        return;
    }
    if (surf_pos.y <= y_m || min(sigma.x, sigma.y) <= 0.0
        || min(power_w.x, min(power_w.y, power_w.z)) < 0.0
        || min(ext.x, min(ext.y, ext.z)) < 0.0) {
        return;
    }
    let n_chk = try_normalize_checked(rec.normal_sigma_z.xyz);
    let s_chk = try_normalize_checked(rec.sun_power_r.xyz);
    if (n_chk.w < 0.5 || s_chk.w < 0.5) {
        return;
    }
    let normal = n_chk.xyz;
    let sun = s_chk.xyz;
    if (normal.y <= 0.0 || sun.y <= 0.0) {
        return;
    }
    let cos_i = clamp(dot(sun, normal), -1.0, 1.0);
    if (cos_i <= 0.0) {
        return;
    }
    let eta = 1.0 / n_water;
    let sin_t_sq = eta * eta * (1.0 - cos_i * cos_i);
    if (!is_finite_f32(sin_t_sq) || sin_t_sq >= 1.0) {
        return;
    }
    let cos_t = sqrt(max(1.0 - sin_t_sq, 0.0));
    let ray_chk = try_normalize_checked(-eta * sun + (eta * cos_i - cos_t) * normal);
    if (ray_chk.w < 0.5 || ray_chk.xyz.y >= -1e-8) {
        return;
    }
    let ray = ray_chk.xyz;
    let path_len = (y_m - surf_pos.y) / ray.y;
    if (!is_finite_f32(path_len) || path_len <= 0.0) {
        return;
    }
    let hit_pos = surf_pos + ray * path_len;
    if (!is_finite_vec3(hit_pos)) {
        return;
    }

    let rs = (cos_i - n_water * cos_t) / (cos_i + n_water * cos_t);
    let rp = (n_water * cos_i - cos_t) / (n_water * cos_i + cos_t);
    let refl = clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
    let arriving_w = power_w * (1.0 - refl) * exp(-ext * path_len);
    if (!is_finite_vec3(arriving_w)) {
        return;
    }

    let norm_1d = erf_diff_f32(-THREE_SIGMA_OVER_SQRT2, THREE_SIGMA_OVER_SQRT2);
    if (norm_1d <= 0.0) {
        return;
    }
    let radius = sigma * 3.0;
    let edge_x = u.grid_params.y - hit_pos.x;
    let edge_z = u.grid_params.z - hit_pos.z;
    if (!is_finite_f32(radius.x) || !is_finite_f32(radius.y)
        || !is_finite_f32(edge_x) || !is_finite_f32(edge_z)) {
        return;
    }
    let max_x = f32(u.dims_count.x);
    let max_z = f32(u.dims_count.y);
    let first_x = u32(clamp(floor((-radius.x - edge_x) / cell_m), 0.0, max_x));
    let end_x = min(u32(clamp(ceil((radius.x - edge_x) / cell_m), 0.0, max_x)), u.dims_count.x);
    let first_z = u32(clamp(floor((-radius.y - edge_z) / cell_m), 0.0, max_z));
    let end_z = min(u32(clamp(ceil((radius.y - edge_z) / cell_m), 0.0, max_z)), u.dims_count.y);
    if (first_x >= end_x || first_z >= end_z) {
        return;
    }

    let inv_sig_sqrt2 = vec2<f32>(FRAC_1_SQRT_2 / sigma.x, FRAC_1_SQRT_2 / sigma.y);
    let scale = u.scale_params.x;
    let width = u.dims_count.x;
    for (var z: u32 = first_z; z < end_z; z = z + 1u) {
        let zlo = max(edge_z + f32(z) * cell_m, -radius.y);
        let zhi = min(edge_z + f32(z + 1u) * cell_m, radius.y);
        if (!(zhi > zlo)) {
            continue;
        }
        let wz = erf_diff_f32(zlo * inv_sig_sqrt2.y, zhi * inv_sig_sqrt2.y) / norm_1d;
        let row = z * width;
        for (var x: u32 = first_x; x < end_x; x = x + 1u) {
            let xlo = max(edge_x + f32(x) * cell_m, -radius.x);
            let xhi = min(edge_x + f32(x + 1u) * cell_m, radius.x);
            if (!(xhi > xlo)) {
                continue;
            }
            let wx = erf_diff_f32(xlo * inv_sig_sqrt2.x, xhi * inv_sig_sqrt2.x) / norm_1d;
            let dep = arriving_w * (wx * wz);
            let base = (row + x) * 3u;
            if (base + 2u >= arrayLength(&accum_power_u32)) {
                continue;
            }
            let qr = quantize_power(dep.x, scale);
            let qg = quantize_power(dep.y, scale);
            let qb = quantize_power(dep.z, scale);
            if (qr > 0u) { atomicAdd(&accum_power_u32[base + 0u], qr); }
            if (qg > 0u) { atomicAdd(&accum_power_u32[base + 1u], qg); }
            if (qb > 0u) { atomicAdd(&accum_power_u32[base + 2u], qb); }
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_gaussian_caustics_resolve(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {
    let total = u.dims_count.x * u.dims_count.y;
    let idx = gid.y * (num_wg.x * 64u) + gid.x;
    if (idx >= total || idx >= arrayLength(&out_irradiance)) {
        return;
    }
    let base = idx * 3u;
    if (base + 2u >= arrayLength(&accum_power_u32)) {
        out_irradiance[idx] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }
    let raw_scale = u.scale_params.y;
    let scale = select(0.0, raw_scale, is_finite_f32(raw_scale) && raw_scale > 0.0);
    let rgb = vec3<f32>(
        f32(atomicLoad(&accum_power_u32[base + 0u])) * scale,
        f32(atomicLoad(&accum_power_u32[base + 1u])) * scale,
        f32(atomicLoad(&accum_power_u32[base + 2u])) * scale,
    );
    out_irradiance[idx] = vec4<f32>(rgb, 1.0);
}
"#;

/// Hardware GPU timestamp summary for [`GaussianCausticsGpuRunner::benchmark_gpu_ms`].
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianCausticsGpuTiming {
    pub min_ms: f64,
    pub p50_ms: f64,
    pub p99_ms: f64,
    pub clear_p50_ms: f64,
    pub splat_p50_ms: f64,
    pub resolve_p50_ms: f64,
    pub vram_mib: f64,
}

/// Typed GPU poll/readback error for [`GaussianCausticsGpuRunner`].
#[derive(Debug)]
pub enum GaussianCausticsGpuError {
    /// Hardware timestamp queries were not enabled on the `wgpu::Device`.
    TimestampQueriesUnavailable,
    /// `wgpu::Device::poll` returned an error before GPU work or buffer mapping completed.
    DevicePoll(wgpu::PollError),
    /// The `map_async` callback reported a buffer-mapping failure.
    MapAsync(wgpu::BufferAsyncError),
    /// The internal `map_async` completion channel closed unexpectedly.
    ChannelClosed,
    /// `BufferSlice::get_mapped_range` failed after mapping completed.
    MappedRange(wgpu::MapRangeError),
    /// Mapped buffer size or alignment did not match the expected caustic layout.
    InvalidReadbackLayout,
}

impl std::fmt::Display for GaussianCausticsGpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TimestampQueriesUnavailable => {
                f.write_str("wgpu TIMESTAMP_QUERY is unavailable for gaussian_caustics timing")
            }
            Self::DevicePoll(err) => write!(f, "gaussian_caustics device poll failed: {err}"),
            Self::MapAsync(err) => write!(f, "gaussian_caustics map_async failed: {err}"),
            Self::ChannelClosed => {
                f.write_str("gaussian_caustics map_async completion channel closed")
            }
            Self::MappedRange(err) => {
                write!(f, "gaussian_caustics get_mapped_range failed: {err}")
            }
            Self::InvalidReadbackLayout => {
                f.write_str("gaussian_caustics readback buffer layout mismatch")
            }
        }
    }
}

impl std::error::Error for GaussianCausticsGpuError {}

const MAP_STATE_PENDING: u8 = 0;
const MAP_STATE_ABANDONED: u8 = 1;
const MAP_STATE_COMPLETED: u8 = 2;

fn copy_pod_vec_from_bytes<T: bytemuck::Pod>(
    bytes: &[u8],
) -> Result<Vec<T>, GaussianCausticsGpuError> {
    let elem_size = std::mem::size_of::<T>();
    if elem_size == 0 || bytes.len() % elem_size != 0 {
        return Err(GaussianCausticsGpuError::InvalidReadbackLayout);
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

fn complete_mapped_read<T, M>(
    poll_res: Result<wgpu::PollStatus, wgpu::PollError>,
    recv_res: Result<Result<(), wgpu::BufferAsyncError>, std::sync::mpsc::RecvError>,
    get_range: impl FnOnce() -> Result<M, wgpu::MapRangeError>,
    read_fn: impl FnOnce(&M) -> Result<T, GaussianCausticsGpuError>,
    unmap: impl FnOnce(),
) -> Result<T, GaussianCausticsGpuError> {
    if let Err(err) = poll_res {
        if matches!(recv_res, Ok(Ok(()))) {
            unmap();
        }
        return Err(GaussianCausticsGpuError::DevicePoll(err));
    }
    match recv_res {
        Ok(Ok(())) => {}
        // MapAsync failure or dropped callback leaves the buffer already Idle in wgpu 30;
        // skip `unmap()` to avoid emitting a spurious validation error on an unmapped buffer.
        Ok(Err(err)) => return Err(GaussianCausticsGpuError::MapAsync(err)),
        Err(_) => return Err(GaussianCausticsGpuError::ChannelClosed),
    }
    let result = match get_range() {
        Ok(data) => read_fn(&data),
        Err(err) => Err(GaussianCausticsGpuError::MappedRange(err)),
    };
    unmap();
    result
}

fn map_buffer_read_checked<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    slice: wgpu::BufferSlice<'_>,
    read_fn: impl FnOnce(&[u8]) -> Result<T, GaussianCausticsGpuError>,
) -> Result<T, GaussianCausticsGpuError> {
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

/// Live `wgpu 30` zero-readback 3-pass (`clear -> splat -> resolve`) GPU compute runner
/// compiling [`GAUSSIAN_CAUSTICS_WGSL`] directly.
///
/// Pre-allocates all uniform, sample, atomic accumulation, output irradiance, and optional
/// hardware timestamp query buffers in [`Self::new`] so steady-state frame uploads and dispatches
/// perform zero GPU buffer allocations and zero CPU readbacks. Downstream water/seabed shaders
/// read directly from [`Self::output_buffer`].
#[allow(dead_code)]
pub struct GaussianCausticsGpuRunner {
    max_samples: u32,
    grid_w: u32,
    grid_h: u32,
    cell_count: u32,
    active_samples: u32,
    clear_pipeline: wgpu::ComputePipeline,
    splat_pipeline: wgpu::ComputePipeline,
    resolve_pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    uniform_buf: wgpu::Buffer,
    sample_buf: wgpu::Buffer,
    accum_power_buf: wgpu::Buffer,
    out_irradiance_buf: wgpu::Buffer,
    timing_queries: Option<wgpu::QuerySet>,
    timing_resolve: Option<wgpu::Buffer>,
    timing_staging: Option<wgpu::Buffer>,
    resident_vram_bytes: u64,
}

impl std::fmt::Debug for GaussianCausticsGpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GaussianCausticsGpuRunner")
            .field("max_samples", &self.max_samples)
            .field("grid_w", &self.grid_w)
            .field("grid_h", &self.grid_h)
            .field("active_samples", &self.active_samples)
            .field("has_timestamp_queries", &self.has_timestamp_queries())
            .field("resident_vram_bytes", &self.resident_vram_bytes)
            .finish()
    }
}

#[allow(dead_code)]
impl GaussianCausticsGpuRunner {
    /// Compile [`GAUSSIAN_CAUSTICS_WGSL`] (`clear -> splat -> resolve`) and pre-allocate all
    /// resident GPU buffers for up to `max_samples` caustic samples onto a `grid_w × grid_h`
    /// receiver grid.
    #[must_use]
    pub fn new(device: &wgpu::Device, max_samples: u32, grid_w: u32, grid_h: u32) -> Self {
        let max_samples = max_samples.max(1);
        let grid_w = grid_w.max(1);
        let grid_h = grid_h.max(1);
        let cell_count = u64::from(grid_w) * u64::from(grid_h);
        assert!(
            max_samples <= MAX_CAUSTICS_DISPATCH_ITEMS,
            "max_samples {max_samples} exceeds 2D dispatch capacity {MAX_CAUSTICS_DISPATCH_ITEMS}"
        );
        assert!(
            cell_count <= u64::from(MAX_CAUSTICS_DISPATCH_ITEMS),
            "receiver grid {grid_w}x{grid_h} ({cell_count} cells) exceeds 2D dispatch capacity {MAX_CAUSTICS_DISPATCH_ITEMS}"
        );
        let cell_count_u32 = cell_count as u32;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaussian_caustics_gpu_runner_wgsl"),
            source: wgpu::ShaderSource::Wgsl(GAUSSIAN_CAUSTICS_WGSL.into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gaussian_caustics_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<GaussianCausticUniforms>() as u64,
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
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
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
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gaussian_caustics_pipeline_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let make_pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let clear_pipeline = make_pipe("cs_gaussian_caustics_clear");
        let splat_pipeline = make_pipe("cs_gaussian_caustics_splat");
        let resolve_pipeline = make_pipe("cs_gaussian_caustics_resolve");

        let uniform_bytes = std::mem::size_of::<GaussianCausticUniforms>() as u64;
        let sample_bytes =
            u64::from(max_samples) * std::mem::size_of::<GaussianCausticSampleGpu>() as u64;
        let accum_bytes = cell_count * 3 * std::mem::size_of::<u32>() as u64;
        let out_bytes = cell_count * std::mem::size_of::<[f32; 4]>() as u64;

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_caustics_uniforms"),
            size: uniform_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sample_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_caustics_samples"),
            size: sample_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let accum_power_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_caustics_accum_u32"),
            size: accum_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let out_irradiance_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_caustics_out_irradiance"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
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
                    resource: sample_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: accum_power_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_irradiance_buf.as_entire_binding(),
                },
            ],
        });

        let has_ts = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let (timing_queries, timing_resolve, timing_staging, timing_bytes) = if has_ts {
            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("gaussian_caustics_timing_queries"),
                ty: wgpu::QueryType::Timestamp,
                count: 6,
            });
            let resolve = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gaussian_caustics_timing_resolve"),
                size: 256,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gaussian_caustics_timing_staging"),
                size: 64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(qs), Some(resolve), Some(staging), 256 + 64)
        } else {
            (None, None, None, 0)
        };

        let resident_vram_bytes =
            uniform_bytes + sample_bytes + accum_bytes + out_bytes + timing_bytes;

        Self {
            max_samples,
            grid_w,
            grid_h,
            cell_count: cell_count_u32,
            active_samples: 0,
            clear_pipeline,
            splat_pipeline,
            resolve_pipeline,
            bind_group,
            uniform_buf,
            sample_buf,
            accum_power_buf,
            out_irradiance_buf,
            timing_queries,
            timing_resolve,
            timing_staging,
            resident_vram_bytes,
        }
    }

    #[must_use]
    pub fn max_samples(&self) -> u32 {
        self.max_samples
    }

    #[must_use]
    pub fn grid_dims(&self) -> [u32; 2] {
        [self.grid_w, self.grid_h]
    }

    #[must_use]
    pub fn active_samples(&self) -> u32 {
        self.active_samples
    }

    #[must_use]
    pub fn has_timestamp_queries(&self) -> bool {
        self.timing_queries.is_some()
    }

    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        self.resident_vram_bytes
    }

    /// Resident GPU storage buffer (`array<vec4<f32>>`) containing linear RGB seabed irradiance
    /// (`W/m²`) for zero-readback compositing into water/underwater shading passes.
    #[must_use]
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.out_irradiance_buf
    }

    /// Upload caustic samples into the pre-allocated storage buffer (clamped to `max_samples`).
    pub fn upload_samples(
        &mut self,
        queue: &wgpu::Queue,
        samples: &[GaussianCausticSampleGpu],
    ) -> u32 {
        let count = samples.len().min(self.max_samples as usize);
        if count > 0 {
            queue.write_buffer(&self.sample_buf, 0, bytemuck::cast_slice(&samples[..count]));
        }
        self.active_samples = count as u32;
        self.active_samples
    }

    /// Upload packed [`GaussianCausticUniforms`] into the pre-allocated uniform buffer.
    pub fn upload_uniforms(&self, queue: &wgpu::Queue, uniforms: &GaussianCausticUniforms) {
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));
    }

    /// Upload samples and receiver uniforms in one zero-allocation frame preparation step.
    pub fn prepare_frame(
        &mut self,
        queue: &wgpu::Queue,
        samples: &[GaussianCausticSampleGpu],
        y_m: f32,
        min_xz_m: Vec2,
        cell_size_m: f32,
        optics: &JerlovWaterOptics,
    ) -> u32 {
        let active_samples = self.upload_samples(queue, samples);
        let uniforms = GaussianCausticUniforms::new(
            y_m,
            min_xz_m,
            cell_size_m,
            [self.grid_w, self.grid_h],
            optics,
            active_samples,
        );
        self.upload_uniforms(queue, &uniforms);
        active_samples
    }

    fn encode_passes_internal(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        sample_count: u32,
        timed: bool,
    ) {
        let (cell_wx, cell_wy) = compute_2d_dispatch_dims(self.cell_count, 64);
        assert!(
            cell_wx <= MAX_DISPATCH_WORKGROUPS_PER_AXIS
                && cell_wy <= MAX_DISPATCH_WORKGROUPS_PER_AXIS,
            "cell dispatch ({cell_wx}, {cell_wy}) exceeds per-axis limit {MAX_DISPATCH_WORKGROUPS_PER_AXIS}"
        );
        let active_samples = sample_count.min(self.max_samples);
        let (splat_wx, splat_wy) = compute_2d_dispatch_dims(active_samples, 64);
        assert!(
            splat_wx <= MAX_DISPATCH_WORKGROUPS_PER_AXIS
                && splat_wy <= MAX_DISPATCH_WORKGROUPS_PER_AXIS,
            "splat dispatch ({splat_wx}, {splat_wy}) exceeds per-axis limit {MAX_DISPATCH_WORKGROUPS_PER_AXIS}"
        );

        let qs = if timed {
            self.timing_queries.as_ref()
        } else {
            None
        };
        let ts = |b: u32, e: u32| {
            qs.map(|query_set| wgpu::ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(b),
                end_of_pass_write_index: Some(e),
            })
        };

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gaussian_caustics_clear_pass"),
                timestamp_writes: ts(0, 1),
            });
            pass.set_pipeline(&self.clear_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(cell_wx, cell_wy, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gaussian_caustics_splat_pass"),
                timestamp_writes: ts(2, 3),
            });
            pass.set_pipeline(&self.splat_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(splat_wx, splat_wy, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gaussian_caustics_resolve_pass"),
                timestamp_writes: ts(4, 5),
            });
            pass.set_pipeline(&self.resolve_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(cell_wx, cell_wy, 1);
        }

        if let (Some(query_set), Some(resolve), Some(staging)) = (
            qs,
            self.timing_resolve.as_ref(),
            self.timing_staging.as_ref(),
        ) {
            encoder.resolve_query_set(query_set, 0..6, resolve, 0);
            encoder.copy_buffer_to_buffer(resolve, 0, staging, 0, 48);
        }
    }

    /// Record the zero-readback 3-pass `clear -> splat -> resolve` sequence into `encoder`.
    pub fn encode_passes(&self, encoder: &mut wgpu::CommandEncoder, sample_count: u32) {
        self.encode_passes_internal(encoder, sample_count, false);
    }

    /// Submit one zero-readback 3-pass dispatch using the currently prepared buffers.
    pub fn dispatch(&self, device: &wgpu::Device, queue: &wgpu::Queue, sample_count: u32) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gaussian_caustics_dispatch"),
        });
        self.encode_passes(&mut encoder, sample_count);
        queue.submit(std::iter::once(encoder.finish()));
    }

    /// Submit one 3-pass dispatch and return `(total_ms, clear_ms, splat_ms, resolve_ms)` with
    /// typed error propagation for missing timestamp support or GPU poll/readback failures.
    pub fn try_dispatch_timed_breakdown(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sample_count: u32,
    ) -> Result<(f64, f64, f64, f64), GaussianCausticsGpuError> {
        let timed = self.timing_queries.is_some();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gaussian_caustics_timed_dispatch"),
        });
        self.encode_passes_internal(&mut encoder, sample_count, timed);
        queue.submit(std::iter::once(encoder.finish()));
        if !timed {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(GaussianCausticsGpuError::DevicePoll)?;
            return Err(GaussianCausticsGpuError::TimestampQueriesUnavailable);
        }
        let staging = self
            .timing_staging
            .as_ref()
            .ok_or(GaussianCausticsGpuError::TimestampQueriesUnavailable)?;
        let period_ns = f64::from(queue.get_timestamp_period());
        map_buffer_read_checked(device, staging, staging.slice(..48), |data| {
            let ticks: Vec<u64> = copy_pod_vec_from_bytes(data)?;
            if ticks.len() < 6 {
                return Err(GaussianCausticsGpuError::InvalidReadbackLayout);
            }
            let clear_ms = (ticks[1].saturating_sub(ticks[0]) as f64) * period_ns * 1e-6;
            let splat_ms = (ticks[3].saturating_sub(ticks[2]) as f64) * period_ns * 1e-6;
            let resolve_ms = (ticks[5].saturating_sub(ticks[4]) as f64) * period_ns * 1e-6;
            Ok((clear_ms + splat_ms + resolve_ms, clear_ms, splat_ms, resolve_ms))
        })
    }

    /// Submit one 3-pass dispatch and return `(total_ms, clear_ms, splat_ms, resolve_ms)` when
    /// `TIMESTAMP_QUERY` is available on `device`.
    pub fn dispatch_timed_breakdown(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sample_count: u32,
    ) -> Option<(f64, f64, f64, f64)> {
        match self.try_dispatch_timed_breakdown(device, queue, sample_count) {
            Ok(breakdown) => Some(breakdown),
            Err(GaussianCausticsGpuError::TimestampQueriesUnavailable) => None,
            Err(err) => {
                eprintln!("GaussianCausticsGpuRunner::dispatch_timed_breakdown error: {err}");
                None
            }
        }
    }

    /// Submit one 3-pass dispatch and return total hardware GPU time in milliseconds.
    pub fn dispatch_timed(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sample_count: u32,
    ) -> Option<f64> {
        self.dispatch_timed_breakdown(device, queue, sample_count)
            .map(|(t, _, _, _)| t)
    }

    /// Run `warmup_runs` active-clock warmups followed by `measured_runs` hardware-timed 3-pass
    /// dispatches.
    pub fn benchmark_gpu_ms(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sample_count: u32,
        warmup_runs: u32,
        measured_runs: u32,
    ) -> Option<GaussianCausticsGpuTiming> {
        if !self.has_timestamp_queries() || measured_runs == 0 {
            return None;
        }
        if warmup_runs > 0 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gaussian_caustics_warmup"),
            });
            for _ in 0..warmup_runs {
                self.encode_passes(&mut enc, sample_count);
            }
            queue.submit(std::iter::once(enc.finish()));
            if let Err(err) = device.poll(wgpu::PollType::wait_indefinitely()) {
                eprintln!("GaussianCausticsGpuRunner::benchmark_gpu_ms warmup poll error: {err}");
                return None;
            }
        }
        let mut totals = Vec::with_capacity(measured_runs as usize);
        let mut clears = Vec::with_capacity(measured_runs as usize);
        let mut splats = Vec::with_capacity(measured_runs as usize);
        let mut resolves = Vec::with_capacity(measured_runs as usize);
        for _ in 0..measured_runs {
            if let Some((tot, c, s, r)) =
                self.dispatch_timed_breakdown(device, queue, sample_count)
            {
                if tot > 0.0 {
                    totals.push(tot);
                    clears.push(c);
                    splats.push(s);
                    resolves.push(r);
                }
            }
        }
        if totals.is_empty() {
            return None;
        }
        totals.sort_by(f64::total_cmp);
        clears.sort_by(f64::total_cmp);
        splats.sort_by(f64::total_cmp);
        resolves.sort_by(f64::total_cmp);
        let n = totals.len();
        Some(GaussianCausticsGpuTiming {
            min_ms: totals[0],
            p50_ms: totals[n / 2],
            p99_ms: totals[n - 1],
            clear_p50_ms: clears[n / 2],
            splat_p50_ms: splats[n / 2],
            resolve_p50_ms: resolves[n / 2],
            vram_mib: (self.resident_vram_bytes as f64) / (1024.0 * 1024.0),
        })
    }

    /// Diagnostic / test readback of the resolved `grid_w × grid_h` irradiance buffer (`W/m²`)
    /// with typed error propagation. Live rendering paths should bind [`Self::output_buffer`]
    /// directly without readback.
    pub fn try_readback_irradiance(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out: &mut Vec<[f32; 4]>,
    ) -> Result<(), GaussianCausticsGpuError> {
        let cell_count = usize::try_from(self.cell_count)
            .map_err(|_| GaussianCausticsGpuError::InvalidReadbackLayout)?;
        let bytes = cell_count
            .checked_mul(std::mem::size_of::<[f32; 4]>())
            .ok_or(GaussianCausticsGpuError::InvalidReadbackLayout)? as u64;
        out.clear();
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gaussian_caustics_readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gaussian_caustics_readback_enc"),
        });
        encoder.copy_buffer_to_buffer(&self.out_irradiance_buf, 0, &rb, 0, bytes);
        queue.submit(std::iter::once(encoder.finish()));

        map_buffer_read_checked(device, &rb, rb.slice(..), |data| {
            let pixels: Vec<[f32; 4]> = copy_pod_vec_from_bytes(data)?;
            if pixels.len() != cell_count {
                return Err(GaussianCausticsGpuError::InvalidReadbackLayout);
            }
            out.extend_from_slice(&pixels);
            Ok(())
        })
    }

    /// Diagnostic / test readback of the resolved `grid_w × grid_h` irradiance buffer (`W/m²`).
    /// Live rendering paths should bind [`Self::output_buffer`] directly without readback.
    pub fn readback_irradiance(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out: &mut Vec<[f32; 4]>,
    ) -> Result<(), wgpu::BufferAsyncError> {
        self.try_readback_irradiance(device, queue, out)
            .map_err(|err| match err {
                GaussianCausticsGpuError::MapAsync(async_err) => async_err,
                other => {
                    eprintln!("GaussianCausticsGpuRunner::readback_irradiance error: {other}");
                    wgpu::BufferAsyncError
                }
            })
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

    #[test]
    fn gaussian_caustics_wgsl_passes_naga_and_matches_rust_layouts() {
        use wgpu::naga::{
            TypeInner,
            front::wgsl as naga_wgsl,
            proc::{GlobalCtx, Layouter},
            valid::{Capabilities, ValidationFlags, Validator},
        };

        let module = naga_wgsl::parse_str(GAUSSIAN_CAUSTICS_WGSL)
            .unwrap_or_else(|e| panic!("GAUSSIAN_CAUSTICS_WGSL parse failed: {e}"));
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("GAUSSIAN_CAUSTICS_WGSL validation failed: {e:?}"));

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

        let (s_sz, s_off) = struct_layout("GaussianCausticSampleGpu");
        assert_eq!(s_sz as usize, std::mem::size_of::<GaussianCausticSampleGpu>());
        assert_eq!(
            s_off,
            vec![
                (
                    "pos_sigma_x".to_string(),
                    std::mem::offset_of!(GaussianCausticSampleGpu, pos_sigma_x) as u32
                ),
                (
                    "normal_sigma_z".to_string(),
                    std::mem::offset_of!(GaussianCausticSampleGpu, normal_sigma_z) as u32
                ),
                (
                    "sun_power_r".to_string(),
                    std::mem::offset_of!(GaussianCausticSampleGpu, sun_power_r) as u32
                ),
                (
                    "power_gb_occluded".to_string(),
                    std::mem::offset_of!(GaussianCausticSampleGpu, power_gb_occluded) as u32
                ),
            ]
        );

        let (u_sz, u_off) = struct_layout("GaussianCausticUniforms");
        assert_eq!(u_sz as usize, std::mem::size_of::<GaussianCausticUniforms>());
        assert_eq!(
            u_off,
            vec![
                (
                    "grid_params".to_string(),
                    std::mem::offset_of!(GaussianCausticUniforms, grid_params) as u32
                ),
                (
                    "extinction_ior".to_string(),
                    std::mem::offset_of!(GaussianCausticUniforms, extinction_ior) as u32
                ),
                (
                    "scale_params".to_string(),
                    std::mem::offset_of!(GaussianCausticUniforms, scale_params) as u32
                ),
                (
                    "dims_count".to_string(),
                    std::mem::offset_of!(GaussianCausticUniforms, dims_count) as u32
                ),
            ]
        );
    }

    #[test]
    fn gaussian_caustics_wgsl_dispatch_matches_cpu_reference_when_adapter_present() {
        use wgpu::util::DeviceExt;

        let optics = calibrated_clear_water();
        let [w, h] = [16usize, 16usize];
        let min_xz = Vec2::splat(-0.8);
        let cell_m = 0.1;
        let y_m = -2.0;
        let samples = vec![
            GaussianCausticSample {
                surface_position_m: Vec3::ZERO,
                outward_normal: Vec3::Y,
                direction_to_sun: Vec3::Y,
                incident_power_w: Vec3::new(12.0, 9.0, 6.0),
                receiver_sigma_xz_m: Vec2::new(0.14, 0.18),
            },
            GaussianCausticSample {
                surface_position_m: Vec3::new(0.1, 0.0, -0.1),
                outward_normal: Vec3::new(-0.25, 0.96, 0.12).normalize(),
                direction_to_sun: Vec3::new(0.2, 0.95, -0.1).normalize(),
                incident_power_w: Vec3::new(8.0, 7.5, 7.0),
                receiver_sigma_xz_m: Vec2::splat(0.12),
            },
        ];
        let mut cpu = GaussianCausticReceiver::new(y_m, min_xz, cell_m, [w, h]).unwrap();
        let receipt = calibrate_gaussian_caustic_batch(&mut cpu, &samples, &optics, |_, _| false);
        assert_eq!(receipt.samples_accepted, 2);

        let gpu_samples: Vec<GaussianCausticSampleGpu> = samples
            .iter()
            .copied()
            .map(|s| GaussianCausticSampleGpu::from_sample(s, false))
            .collect();
        let uniforms = GaussianCausticUniforms::new(
            y_m,
            min_xz,
            cell_m,
            [w as u32, h as u32],
            &optics,
            gpu_samples.len() as u32,
        );

        let rd = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (rd.device(), rd.queue()) else {
            return;
        };
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gaussian_caustics_wgsl_parity"),
            source: wgpu::ShaderSource::Wgsl(GAUSSIAN_CAUSTICS_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gc_bgl"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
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
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gc_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let make_pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let p_clear = make_pipe("cs_gaussian_caustics_clear");
        let p_splat = make_pipe("cs_gaussian_caustics_splat");
        let p_resolve = make_pipe("cs_gaussian_caustics_resolve");

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gc_u"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let s_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gc_samples"),
            contents: bytemuck::cast_slice(&gpu_samples),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let accum_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gc_accum"),
            size: (w * h * 3 * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let out_bytes = (w * h * std::mem::size_of::<[f32; 4]>()) as u64;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gc_out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gc_rb"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gc_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: s_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: accum_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });
        let cell_wg = ((w * h) as u32).div_ceil(64);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gc_enc"),
        });
        for (pipe, wg) in [(&p_clear, cell_wg), (&p_splat, 1), (&p_resolve, cell_wg)] {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gc_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &rb, 0, out_bytes);
        queue.submit(Some(enc.finish()));
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "GAUSSIAN_CAUSTICS_WGSL validation error: {err:?}");

        let gpu_irr: Vec<[f32; 4]> =
            map_buffer_read_checked(device, &rb, rb.slice(..), copy_pod_vec_from_bytes)
                .expect("gaussian caustics test readback");

        let cell_area = f64::from(cell_m) * f64::from(cell_m);
        let mut gpu_total = DVec3::ZERO;
        let mut cpu_total = DVec3::ZERO;
        for z in 0..h {
            for x in 0..w {
                let idx = z * w + x;
                let expected = cpu.cell_irradiance_w_m2(x, z).unwrap();
                cpu_total += expected * cell_area;
                let actual = DVec3::new(
                    f64::from(gpu_irr[idx][0]),
                    f64::from(gpu_irr[idx][1]),
                    f64::from(gpu_irr[idx][2]),
                );
                gpu_total += actual * cell_area;
                for c in 0..3 {
                    assert!(
                        (actual[c] - expected[c]).abs() < 0.25,
                        "irradiance mismatch ({x},{z}) c={c}: gpu={} cpu={}",
                        actual[c],
                        expected[c]
                    );
                }
            }
        }
        let rel = (gpu_total - cpu_total).abs() / cpu_total.max(DVec3::splat(1e-6));
        assert!(
            rel.max_element() < 0.01,
            "total caustic power mismatch: gpu={gpu_total} cpu={cpu_total} rel={rel}"
        );
    }

    #[test]
    fn gaussian_caustics_gpu_runner_coastal3c_4m_occluded_and_poisoned_parity() {
        let rd = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (rd.device(), rd.queue()) else {
            return;
        };

        let optics = JerlovWaterOptics::from_jerlov_type(JerlovWaterType::Coastal3C);
        let [w, h] = [64_usize, 64_usize];
        let y_m = -4.0_f32;
        let cell_m = 0.08_f32;
        let min_xz = Vec2::splat(-0.5 * w as f32 * cell_m);
        let sun_dir = Vec3::new(0.24, 0.95, -0.18).normalize();

        let mut samples = Vec::new();
        let mut occluded_flags = Vec::new();
        // 32x32 wavy surface samples with realistic bright sunlight power + central obstacle mask.
        for iz in -14..=14 {
            for ix in -14..=14 {
                let x = ix as f32 * 0.14;
                let z = iz as f32 * 0.14;
                let n = Vec3::new(
                    0.16 * (x * 2.1 + 0.3).sin(),
                    1.0,
                    0.14 * (z * 1.9 - 0.5).cos(),
                )
                .normalize();
                let s = GaussianCausticSample {
                    surface_position_m: Vec3::new(x, 0.05 * (x + z).cos(), z),
                    outward_normal: n,
                    direction_to_sun: sun_dir,
                    incident_power_w: Vec3::new(42.0, 42.0, 42.0),
                    receiver_sigma_xz_m: Vec2::new(0.09, 0.11),
                };
                // Deterministic shadow-caster disc occluding ~18% of rays.
                let is_occ = (x - 0.35).powi(2) + (z + 0.25).powi(2) < 0.72_f32.powi(2);
                samples.push(s);
                occluded_flags.push(is_occ);
            }
        }
        let valid_count = samples.len();

        // Append poisoned NaN / Inf / geometric-edge samples to verify zero-NaN GPU rejection.
        let poisoned = [
            GaussianCausticSample {
                surface_position_m: Vec3::new(f32::NAN, 0.0, 0.0),
                outward_normal: Vec3::Y,
                direction_to_sun: sun_dir,
                incident_power_w: Vec3::splat(50.0),
                receiver_sigma_xz_m: Vec2::splat(0.1),
            },
            GaussianCausticSample {
                surface_position_m: Vec3::new(0.0, f32::INFINITY, 0.0),
                outward_normal: Vec3::Y,
                direction_to_sun: sun_dir,
                incident_power_w: Vec3::splat(50.0),
                receiver_sigma_xz_m: Vec2::splat(0.1),
            },
            GaussianCausticSample {
                surface_position_m: Vec3::ZERO,
                outward_normal: Vec3::new(f32::NAN, 1.0, 0.0),
                direction_to_sun: sun_dir,
                incident_power_w: Vec3::splat(50.0),
                receiver_sigma_xz_m: Vec2::splat(0.1),
            },
            GaussianCausticSample {
                surface_position_m: Vec3::ZERO,
                outward_normal: Vec3::Y,
                direction_to_sun: Vec3::new(0.0, f32::NEG_INFINITY, 0.0),
                incident_power_w: Vec3::splat(50.0),
                receiver_sigma_xz_m: Vec2::splat(0.1),
            },
            GaussianCausticSample {
                surface_position_m: Vec3::ZERO,
                outward_normal: Vec3::Y,
                direction_to_sun: sun_dir,
                incident_power_w: Vec3::new(10.0, f32::NAN, f32::INFINITY),
                receiver_sigma_xz_m: Vec2::splat(0.1),
            },
            GaussianCausticSample {
                surface_position_m: Vec3::ZERO,
                outward_normal: Vec3::Y,
                direction_to_sun: sun_dir,
                incident_power_w: Vec3::splat(50.0),
                receiver_sigma_xz_m: Vec2::new(f32::MAX, 0.1),
            },
            GaussianCausticSample {
                surface_position_m: Vec3::new(0.0, -5.0, 0.0), // Below receiver plane.
                outward_normal: Vec3::Y,
                direction_to_sun: sun_dir,
                incident_power_w: Vec3::splat(50.0),
                receiver_sigma_xz_m: Vec2::splat(0.1),
            },
            GaussianCausticSample {
                surface_position_m: Vec3::ZERO,
                outward_normal: Vec3::ZERO,
                direction_to_sun: sun_dir,
                incident_power_w: Vec3::splat(50.0),
                receiver_sigma_xz_m: Vec2::splat(0.1),
            },
        ];
        for p in poisoned {
            samples.push(p);
            occluded_flags.push(false);
        }

        // CPU reference (exact same samples + occlusion predicate).
        let mut cpu_occ = GaussianCausticReceiver::new(y_m, min_xz, cell_m, [w, h]).unwrap();
        let mut idx_occ = 0_usize;
        let receipt_occ = calibrate_gaussian_caustic_batch(&mut cpu_occ, &samples, &optics, |_, _| {
            let occ = occluded_flags[idx_occ];
            idx_occ += 1;
            occ
        });
        assert_eq!(receipt_occ.samples_accepted, valid_count);
        assert_eq!(
            receipt_occ.samples_rejected + receipt_occ.samples_rejected_nonfinite,
            poisoned.len()
        );

        let mut cpu_clear = GaussianCausticReceiver::new(y_m, min_xz, cell_m, [w, h]).unwrap();
        let _ = calibrate_gaussian_caustic_batch(&mut cpu_clear, &samples, &optics, |_, _| false);

        let gpu_samples_occ: Vec<GaussianCausticSampleGpu> = samples
            .iter()
            .zip(&occluded_flags)
            .map(|(&s, &occ)| GaussianCausticSampleGpu::from_sample(s, occ))
            .collect();
        let gpu_samples_clear: Vec<GaussianCausticSampleGpu> = samples
            .iter()
            .map(|&s| GaussianCausticSampleGpu::from_sample(s, false))
            .collect();

        let mut runner = GaussianCausticsGpuRunner::new(device, samples.len() as u32, w as u32, h as u32);
        assert_eq!(runner.grid_dims(), [w as u32, h as u32]);
        assert_eq!(runner.max_samples(), samples.len() as u32);
        let _ = runner.output_buffer();

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let n_occ = runner.prepare_frame(queue, &gpu_samples_occ, y_m, min_xz, cell_m, &optics);
        runner.dispatch(device, queue, n_occ);
        let mut gpu_irr_occ = Vec::new();
        runner
            .readback_irradiance(device, queue, &mut gpu_irr_occ)
            .expect("caustics occluded readback");

        let n_clear = runner.prepare_frame(queue, &gpu_samples_clear, y_m, min_xz, cell_m, &optics);
        runner.dispatch(device, queue, n_clear);
        let mut gpu_irr_clear = Vec::new();
        runner
            .readback_irradiance(device, queue, &mut gpu_irr_clear)
            .expect("caustics clear readback");
        let err = pollster::block_on(scope.pop());
        assert!(err.is_none(), "GaussianCausticsGpuRunner validation error: {err:?}");

        let non_finite = gpu_irr_occ
            .iter()
            .chain(gpu_irr_clear.iter())
            .flat_map(|v| v.iter())
            .filter(|x| !x.is_finite())
            .count();
        assert_eq!(non_finite, 0, "non-finite GPU caustic irradiance");

        let cell_area = f64::from(cell_m) * f64::from(cell_m);
        let sum_gpu = |grid: &[[f32; 4]]| -> DVec3 {
            grid.iter().fold(DVec3::ZERO, |acc, px| {
                acc + DVec3::new(f64::from(px[0]), f64::from(px[1]), f64::from(px[2])) * cell_area
            })
        };
        let gpu_occ_total = sum_gpu(&gpu_irr_occ);
        let gpu_clear_total = sum_gpu(&gpu_irr_clear);
        let cpu_occ_total: DVec3 = cpu_occ.cell_power_w().iter().copied().sum();
        let cpu_clear_total: DVec3 = cpu_clear.cell_power_w().iter().copied().sum();

        let sum_rel_err = ((gpu_occ_total - cpu_occ_total).abs()
            / cpu_occ_total.max(DVec3::splat(1e-6)))
        .max_element();
        assert!(
            sum_rel_err < 1e-3,
            "Coastal3C @ 4m GPU vs CPU sum_rel_err={sum_rel_err:.3e} >= 1e-3 (gpu={gpu_occ_total}, cpu={cpu_occ_total})"
        );
        assert!(
            gpu_occ_total.x < gpu_occ_total.y && gpu_occ_total.y < gpu_occ_total.z,
            "expected Coastal3C @ 4m R < G < B on GPU, got {gpu_occ_total}"
        );
        assert!(
            gpu_occ_total.z < gpu_clear_total.z * 0.90 && cpu_occ_total.z < cpu_clear_total.z * 0.90,
            "expected shadow caster occlusion to reduce total power: occ={gpu_occ_total} clear={gpu_clear_total}"
        );

        // Verify zero per-frame GPU buffer & bind-group allocations in steady state.
        for _ in 0..2 {
            let n = runner.prepare_frame(queue, &gpu_samples_occ, y_m, min_xz, cell_m, &optics);
            runner.dispatch(device, queue, n);
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let hal_before = device.get_internal_counters().hal;
        let bufs_before = hal_before.buffers.read();
        let bgs_before = hal_before.bind_groups.read();
        for _ in 0..8 {
            let n = runner.prepare_frame(queue, &gpu_samples_occ, y_m, min_xz, cell_m, &optics);
            runner.dispatch(device, queue, n);
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let hal_after = device.get_internal_counters().hal;
        assert_eq!(
            hal_after.buffers.read(),
            bufs_before,
            "steady-state GaussianCausticsGpuRunner allocated GPU buffers"
        );
        assert_eq!(
            hal_after.bind_groups.read(),
            bgs_before,
            "steady-state GaussianCausticsGpuRunner allocated GPU bind groups"
        );

        println!(
            "gaussian_caustics Coastal3C @ 4m parity: sum_rel_err={sum_rel_err:.3e}, gpu_rgb=[{:.2}, {:.2}, {:.2}] W (R<G<B), occluded_drop={:.1}%",
            gpu_occ_total.x,
            gpu_occ_total.y,
            gpu_occ_total.z,
            (1.0 - gpu_occ_total.z / gpu_clear_total.z) * 100.0
        );
    }

    #[test]
    fn gaussian_caustics_gpu_runner_bench_100k_to_160x160_gpu_ts() {
        let rd = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (rd.device(), rd.queue()) else {
            return;
        };

        const SAMPLE_COUNT: usize = 100_000;
        const GRID_W: u32 = 160;
        const GRID_H: u32 = 160;
        let optics = JerlovWaterOptics::from_jerlov_type(JerlovWaterType::Coastal3C);
        let y_m = -4.0_f32;
        let cell_m = 0.05_f32;
        let min_xz = Vec2::splat(-4.0);
        let sun_dir = Vec3::new(0.25, 0.96, -0.10).normalize();

        let gpu_samples: Vec<GaussianCausticSampleGpu> = (0..SAMPLE_COUNT)
            .map(|i| {
                let t = i as f32 * 0.001;
                let s = GaussianCausticSample {
                    surface_position_m: Vec3::new(t.sin() * 2.5, 0.0, (t * 1.3).cos() * 2.5),
                    outward_normal: Vec3::new(
                        0.12 * (t * 2.1).sin(),
                        1.0,
                        0.10 * (t * 1.7).cos(),
                    )
                    .normalize(),
                    direction_to_sun: sun_dir,
                    incident_power_w: Vec3::new(2.0, 2.0, 2.0),
                    receiver_sigma_xz_m: Vec2::splat(0.055),
                };
                GaussianCausticSampleGpu::from_sample(s, false)
            })
            .collect();

        let mut runner = GaussianCausticsGpuRunner::new(device, SAMPLE_COUNT as u32, GRID_W, GRID_H);
        let active = runner.prepare_frame(queue, &gpu_samples, y_m, min_xz, cell_m, &optics);
        assert_eq!(active, SAMPLE_COUNT as u32);

        if let Some(ts) = runner.benchmark_gpu_ms(device, queue, active, 5, 15) {
            println!(
                "gaussian_caustics_gpu_runner 100k -> 160x160 (Coastal3C @ 4m): gpu_ts min={:.3} ms p50={:.3} ms p99={:.3} ms [clear={:.3} splat={:.3} resolve={:.3}] | vram={:.2} MiB",
                ts.min_ms,
                ts.p50_ms,
                ts.p99_ms,
                ts.clear_p50_ms,
                ts.splat_p50_ms,
                ts.resolve_p50_ms,
                ts.vram_mib
            );
            if std::env::var_os("FP_ENFORCE_GAUSS_GPU_BUDGET").is_some() {
                assert!(
                    ts.p50_ms <= 3.0,
                    "gaussian_caustics 100k -> 160x160 exceeded GPU budget: p50={:.3} ms",
                    ts.p50_ms
                );
            }
        } else {
            let _ = runner.dispatch_timed(device, queue, active);
            println!(
                "gaussian_caustics_gpu_runner 100k -> 160x160 (NO_TIMESTAMP_QUERY): vram={:.2} MiB",
                (runner.resident_vram_bytes() as f64) / (1024.0 * 1024.0)
            );
        }

        let mut irr = Vec::new();
        runner
            .readback_irradiance(device, queue, &mut irr)
            .expect("100k readback");
        assert_eq!(irr.len(), (GRID_W * GRID_H) as usize);
        let non_finite = irr
            .iter()
            .flat_map(|v| v.iter())
            .filter(|x| !x.is_finite())
            .count();
        assert_eq!(non_finite, 0);
        let sum = irr.iter().fold(DVec3::ZERO, |acc, px| {
            acc + DVec3::new(f64::from(px[0]), f64::from(px[1]), f64::from(px[2]))
        });
        assert!(
            sum.x > 0.0 && sum.x < sum.y && sum.y < sum.z,
            "expected positive Coastal3C R < G < B sum for 100k dispatch, got {sum}"
        );
    }

    #[test]
    fn gaussian_caustics_2d_dispatch_covers_2048x2048_and_max_capacity() {
        const COUNT_2048: u32 = 2048 * 2048; // 4,194,304 > 65,535 * 64 (4,194,240)
        let (wx, wy) = compute_2d_dispatch_dims(COUNT_2048, 64);
        assert_eq!((wx, wy), (MAX_DISPATCH_WORKGROUPS_PER_AXIS, 2));
        assert!(wx <= MAX_DISPATCH_WORKGROUPS_PER_AXIS && wy <= MAX_DISPATCH_WORKGROUPS_PER_AXIS);
        let covered = u64::from(wx) * u64::from(wy) * 64;
        assert!(covered >= u64::from(COUNT_2048));
        // Final 64 cells/samples (indices 4,194,240..4,194,304) live in row wg_y=1, wg_x=0.
        let tail_start = 1u32.checked_mul(wx * 64).unwrap();
        assert_eq!(tail_start, 4_194_240);
        assert_eq!(tail_start + 63, COUNT_2048 - 1);

        let (mw_x, mw_y) = compute_2d_dispatch_dims(MAX_CAUSTICS_DISPATCH_ITEMS, 64);
        assert!(mw_x <= MAX_DISPATCH_WORKGROUPS_PER_AXIS && mw_y <= MAX_DISPATCH_WORKGROUPS_PER_AXIS);
        assert_eq!(
            u64::from(mw_x) * u64::from(mw_y) * 64,
            u64::from(MAX_CAUSTICS_DISPATCH_ITEMS)
        );
        assert_eq!(
            GAUSSIAN_CAUSTICS_WGSL
                .matches("@builtin(num_workgroups) num_wg: vec3<u32>")
                .count(),
            3
        );
        assert_eq!(
            GAUSSIAN_CAUSTICS_WGSL
                .matches("gid.y * (num_wg.x * 64u) + gid.x")
                .count(),
            3
        );
    }

    #[test]
    fn dropped_splat_count_tracks_malformed_and_nonfinite_while_clean_inputs_stay_zero() {
        let optics = calibrated_clear_water();
        let valid = GaussianCausticSample {
            surface_position_m: Vec3::ZERO,
            outward_normal: Vec3::Y,
            direction_to_sun: Vec3::Y,
            incident_power_w: Vec3::new(4.0, 3.0, 2.0),
            receiver_sigma_xz_m: Vec2::splat(0.12),
        };

        // Clean inputs keep dropped_splat_count == 0 across accumulate and accumulate_with_stats.
        let mut clean =
            GaussianCausticReceiver::new(-2.0, Vec2::splat(-2.0), 0.1, [40, 40]).unwrap();
        assert_eq!(clean.dropped_splat_count(), 0);
        assert_eq!(clean.dropped_splat_stats(), CausticDropStats::default());
        let r0 = clean.accumulate(valid, &optics, |_, _| false);
        assert!(r0.is_some());
        let (r1, stats_after_clean) = clean.accumulate_with_stats(valid, &optics, |_, _| false);
        assert!(r1.is_some());
        assert_eq!(clean.dropped_splat_count(), 0);
        assert_eq!(stats_after_clean, CausticDropStats::default());

        // Malformed and non-finite inputs increment exact counters without corrupting valid energy.
        let mut mixed =
            GaussianCausticReceiver::new(-2.0, Vec2::splat(-2.0), 0.1, [40, 40]).unwrap();
        let first_ok = mixed.accumulate(valid, &optics, |_, _| false).unwrap();
        assert_eq!(mixed.dropped_splat_count(), 0);

        let nonfinite_samples = [
            GaussianCausticSample {
                surface_position_m: Vec3::new(f32::NAN, 0.0, 0.0),
                ..valid
            },
            GaussianCausticSample {
                outward_normal: Vec3::new(0.0, f32::INFINITY, 0.0),
                ..valid
            },
            GaussianCausticSample {
                incident_power_w: Vec3::new(1.0, f32::NAN, 1.0),
                ..valid
            },
            GaussianCausticSample {
                receiver_sigma_xz_m: Vec2::new(f32::MAX, 0.1),
                ..valid
            },
        ];
        for s in nonfinite_samples {
            let (res, stats) = mixed.accumulate_with_stats(s, &optics, |_, _| false);
            assert!(res.is_none());
            assert_eq!(stats, mixed.dropped_splat_stats());
        }
        assert_eq!(mixed.dropped_splat_stats().nonfinite, nonfinite_samples.len() as u64);
        assert_eq!(mixed.dropped_splat_stats().geometric, 0);

        let geometric_samples = [
            GaussianCausticSample {
                surface_position_m: Vec3::new(0.0, -3.0, 0.0),
                ..valid
            },
            GaussianCausticSample {
                outward_normal: Vec3::ZERO,
                ..valid
            },
            GaussianCausticSample {
                incident_power_w: Vec3::new(-1.0, 1.0, 1.0),
                ..valid
            },
            GaussianCausticSample {
                receiver_sigma_xz_m: Vec2::new(0.0, 0.1),
                ..valid
            },
            GaussianCausticSample {
                direction_to_sun: Vec3::NEG_Y,
                ..valid
            },
        ];
        for s in geometric_samples {
            let (res, stats) = mixed.accumulate_with_stats(s, &optics, |_, _| false);
            assert!(res.is_none());
            assert_eq!(stats, mixed.dropped_splat_stats());
        }

        // Bad optics (NaN extinction vs negative extinction).
        let mut nan_optics = optics;
        nan_optics.absorption = Vec3::new(f32::NAN, 0.1, 0.1);
        assert!(mixed.accumulate(valid, &nan_optics, |_, _| false).is_none());
        let mut neg_optics = optics;
        neg_optics.absorption = Vec3::new(-0.1, 0.1, 0.1);
        assert!(mixed.accumulate(valid, &neg_optics, |_, _| false).is_none());

        let expected_nonfinite = nonfinite_samples.len() as u64 + 1;
        let expected_geometric = geometric_samples.len() as u64 + 1;
        let expected_total = expected_nonfinite + expected_geometric;
        assert_eq!(
            mixed.dropped_splat_stats(),
            CausticDropStats {
                total: expected_total,
                nonfinite: expected_nonfinite,
                geometric: expected_geometric,
            }
        );
        assert_eq!(mixed.dropped_splat_count(), expected_total);

        // Energy from the lone valid sample is untouched and strictly finite.
        let non_finite_cells = mixed
            .cell_power_w()
            .iter()
            .filter(|p| !p.is_finite())
            .count();
        assert_eq!(non_finite_cells, 0);
        let grid_sum: DVec3 = mixed.cell_power_w().iter().copied().sum();
        assert!(grid_sum.abs_diff_eq(first_ok.received_w, 1e-12));
        assert!(accounted(first_ok).abs_diff_eq(valid.incident_power_w.as_dvec3(), 1e-12));

        // Batch helper stays 1-to-1 with receiver drop stats.
        let mut batch_vec = vec![valid];
        batch_vec.extend_from_slice(&nonfinite_samples);
        batch_vec.extend_from_slice(&geometric_samples);
        let mut batch_rx =
            GaussianCausticReceiver::new(-2.0, Vec2::splat(-2.0), 0.1, [40, 40]).unwrap();
        let receipt = calibrate_gaussian_caustic_batch(&mut batch_rx, &batch_vec, &optics, |_, _| false);
        assert_eq!(receipt.samples_accepted, 1);
        assert_eq!(batch_rx.dropped_splat_stats().nonfinite, receipt.samples_rejected_nonfinite as u64);
        assert_eq!(batch_rx.dropped_splat_stats().geometric, receipt.samples_rejected as u64);
        assert_eq!(
            batch_rx.dropped_splat_count(),
            (receipt.samples_rejected + receipt.samples_rejected_nonfinite) as u64
        );
        assert!(receipt.residual_rel_err < 1e-12);
    }

    #[test]
    fn mapped_read_error_propagation_never_panics_and_always_unmaps() {
        let mut unmapped = false;
        let ok = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Ok(Ok(())),
            || Ok(vec![42_u8; 4]),
            |bytes| Ok(bytes[0]),
            || unmapped = true,
        );
        assert_eq!(ok.unwrap(), 42);
        assert!(unmapped);

        let mut unmapped = false;
        let poll_err = complete_mapped_read(
            Err(wgpu::PollError::Timeout),
            Ok(Ok(())),
            || Ok(vec![0_u8; 4]),
            |_| Ok(()),
            || unmapped = true,
        );
        assert!(matches!(
            poll_err,
            Err(GaussianCausticsGpuError::DevicePoll(wgpu::PollError::Timeout))
        ));
        assert!(unmapped);

        let mut unmapped = false;
        let closed_err = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Err(std::sync::mpsc::RecvError),
            || Ok(vec![0_u8; 4]),
            |_| Ok(()),
            || unmapped = true,
        );
        assert!(matches!(closed_err, Err(GaussianCausticsGpuError::ChannelClosed)));
        assert!(!unmapped);

        let mut unmapped = false;
        let map_err = complete_mapped_read(
            Ok(wgpu::PollStatus::QueueEmpty),
            Ok(Err(wgpu::BufferAsyncError)),
            || Ok(vec![0_u8; 4]),
            |_| Ok(()),
            || unmapped = true,
        );
        assert!(matches!(
            map_err,
            Err(GaussianCausticsGpuError::MapAsync(wgpu::BufferAsyncError))
        ));
        assert!(!unmapped);

        let rd = crate::WgpuRenderDevice::new_or_fallback();
        if let Some(device) = rd.device() {
            let unmapped_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gc_unmapped_err_test"),
                size: 16,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut unmapped = false;
            let range_err = complete_mapped_read(
                Ok(wgpu::PollStatus::QueueEmpty),
                Ok(Ok(())),
                || unmapped_buf.slice(..).get_mapped_range(),
                |_| Ok(()),
                || unmapped = true,
            );
            assert!(matches!(range_err, Err(GaussianCausticsGpuError::MappedRange(_))));
            assert!(unmapped);
        }

        // Display strings remain informative across variants.
        assert!(!GaussianCausticsGpuError::TimestampQueriesUnavailable.to_string().is_empty());
        assert!(!GaussianCausticsGpuError::ChannelClosed.to_string().is_empty());
        assert!(!GaussianCausticsGpuError::InvalidReadbackLayout.to_string().is_empty());
        assert!(
            !GaussianCausticsGpuError::DevicePoll(wgpu::PollError::Timeout)
                .to_string()
                .is_empty()
        );
        assert!(
            !GaussianCausticsGpuError::MapAsync(wgpu::BufferAsyncError)
                .to_string()
                .is_empty()
        );
    }

    #[test]
    fn gaussian_caustics_gpu_runner_try_readback_and_timing_hygiene() {
        let rd = crate::WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (rd.device(), rd.queue()) else {
            return;
        };

        let optics = JerlovWaterOptics::from_jerlov_type(JerlovWaterType::Coastal3C);
        let [w, h] = [16_u32, 16_u32];
        let y_m = -2.0_f32;
        let cell_m = 0.1_f32;
        let min_xz = Vec2::splat(-0.8);
        let valid = GaussianCausticSample {
            surface_position_m: Vec3::ZERO,
            outward_normal: Vec3::Y,
            direction_to_sun: Vec3::Y,
            incident_power_w: Vec3::splat(25.0),
            receiver_sigma_xz_m: Vec2::splat(0.14),
        };
        let poisoned = GaussianCausticSample {
            surface_position_m: Vec3::new(f32::NAN, 0.0, 0.0),
            ..valid
        };
        let gpu_samples = [
            GaussianCausticSampleGpu::from_sample(valid, false),
            GaussianCausticSampleGpu::from_sample(poisoned, false),
        ];

        let mut runner = GaussianCausticsGpuRunner::new(device, gpu_samples.len() as u32, w, h);
        let active = runner.prepare_frame(queue, &gpu_samples, y_m, min_xz, cell_m, &optics);
        assert_eq!(active, 2);

        let timing_res = runner.try_dispatch_timed_breakdown(device, queue, active);
        if runner.has_timestamp_queries() {
            let (total_ms, clear_ms, splat_ms, resolve_ms) =
                timing_res.expect("timed breakdown succeeds when TIMESTAMP_QUERY enabled");
            assert!(total_ms.is_finite() && total_ms >= 0.0);
            assert!(clear_ms.is_finite() && clear_ms >= 0.0);
            assert!(splat_ms.is_finite() && splat_ms >= 0.0);
            assert!(resolve_ms.is_finite() && resolve_ms >= 0.0);
        } else {
            assert!(matches!(
                timing_res,
                Err(GaussianCausticsGpuError::TimestampQueriesUnavailable)
            ));
        }

        let mut out = Vec::new();
        runner
            .try_readback_irradiance(device, queue, &mut out)
            .expect("try_readback_irradiance succeeds");
        assert_eq!(out.len(), (w * h) as usize);
        let non_finite = out.iter().flat_map(|v| v.iter()).filter(|x| !x.is_finite()).count();
        assert_eq!(non_finite, 0);
        let sum = out.iter().fold(DVec3::ZERO, |acc, px| {
            acc + DVec3::new(f64::from(px[0]), f64::from(px[1]), f64::from(px[2]))
        });
        assert!(sum.x > 0.0 && sum.x < sum.y && sum.y < sum.z);
    }

    #[test]
    fn gaussian_caustics_atomic_self_unmap_race_interleavings_and_unaligned_pod() {
        // 1. Abandoned on poll error -> late Ok(()) callback self-unmaps exactly once.
        let state = std::sync::atomic::AtomicU8::new(MAP_STATE_PENDING);
        let (tx, rx) = std::sync::mpsc::channel();
        let recv_res = abandon_or_drain_map(&state, &rx);
        assert!(recv_res.is_err());
        let mut sync_unmaps = 0usize;
        let poll_err = complete_mapped_read(
            Err(wgpu::PollError::Timeout),
            recv_res,
            || Ok::<&[u8], wgpu::MapRangeError>(&[]),
            |_| Ok(()),
            || sync_unmaps += 1,
        );
        assert!(matches!(poll_err, Err(GaussianCausticsGpuError::DevicePoll(_))));
        assert_eq!(sync_unmaps, 0, "pending abandoned map must not unmap synchronously");
        let mut late_unmaps = 0usize;
        deliver_map_async_result(&state, &tx, Ok(()), || late_unmaps += 1);
        assert_eq!(late_unmaps, 1, "late Ok(()) callback must self-unmap abandoned buffer");

        // 2. Abandoned on poll error -> late Err(_) callback must NOT unmap Idle buffer.
        let state = std::sync::atomic::AtomicU8::new(MAP_STATE_PENDING);
        let (tx, rx) = std::sync::mpsc::channel();
        let _ = abandon_or_drain_map(&state, &rx);
        let mut late_unmaps = 0usize;
        deliver_map_async_result(&state, &tx, Err(wgpu::BufferAsyncError), || late_unmaps += 1);
        assert_eq!(late_unmaps, 0, "late Err(_) callback must skip unmap on Idle buffer");

        // 3. Callback wins before abandon -> abandon drains Ok(()) and complete_mapped_read unmaps once.
        let state = std::sync::atomic::AtomicU8::new(MAP_STATE_PENDING);
        let (tx, rx) = std::sync::mpsc::channel();
        let mut cb_unmaps = 0usize;
        deliver_map_async_result(&state, &tx, Ok(()), || cb_unmaps += 1);
        assert_eq!(cb_unmaps, 0);
        let drained = abandon_or_drain_map(&state, &rx);
        assert!(matches!(drained, Ok(Ok(()))));
        let mut sync_unmaps = 0usize;
        let poll_err = complete_mapped_read(
            Err(wgpu::PollError::Timeout),
            drained,
            || Ok::<&[u8], wgpu::MapRangeError>(&[]),
            |_| Ok(()),
            || sync_unmaps += 1,
        );
        assert!(matches!(poll_err, Err(GaussianCausticsGpuError::DevicePoll(_))));
        assert_eq!(sync_unmaps, 1, "drained Ok(()) after poll failure must unmap once");

        // 4. Alignment-safe Pod copy on unaligned &[u8] slice + length-mismatch rejection.
        let mut backing = vec![0u8; 1 + 16];
        let expected = [1.25f32, -2.5, 3.75, 4.0];
        backing[1..17].copy_from_slice(bytemuck::bytes_of(&expected));
        let decoded: Vec<[f32; 4]> = copy_pod_vec_from_bytes(&backing[1..17]).expect("unaligned pod");
        assert_eq!(decoded, vec![expected]);
        assert!(matches!(
            copy_pod_vec_from_bytes::<[f32; 4]>(&backing[1..16]),
            Err(GaussianCausticsGpuError::InvalidReadbackLayout)
        ));
    }

    #[test]
    fn gaussian_caustics_validates_and_runs_under_strict_webgpu_default_limits() {
        let storage_count = GAUSSIAN_CAUSTICS_WGSL.matches("var<storage").count();
        assert_eq!(storage_count, 3);
        assert!(storage_count <= GAUSSIAN_CAUSTICS_MAX_STORAGE_BUFFERS_PER_STAGE as usize);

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
            label: Some("gaussian_caustics_strict_webgpu_limits"),
            required_features: wgpu::Features::empty(),
            required_limits: strict_limits,
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .expect("strict wgpu::Limits::default() device creation should succeed");

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let optics = JerlovWaterOptics::from_jerlov_type(JerlovWaterType::Coastal3C);
        let sample = GaussianCausticSample {
            surface_position_m: Vec3::ZERO,
            outward_normal: Vec3::Y,
            direction_to_sun: Vec3::Y,
            incident_power_w: Vec3::splat(25.0),
            receiver_sigma_xz_m: Vec2::splat(0.14),
        };
        let gpu_samples = [GaussianCausticSampleGpu::from_sample(sample, false)];
        let mut runner = GaussianCausticsGpuRunner::new(&device, 4, 16, 16);
        let active = runner.prepare_frame(&queue, &gpu_samples, -2.0, Vec2::splat(-0.8), 0.1, &optics);
        runner.dispatch(&device, &queue, active);
        let mut out = Vec::new();
        runner
            .try_readback_irradiance(&device, &queue, &mut out)
            .expect("strict limits caustics readback");
        assert_eq!(out.len(), 256);
        assert!(out.iter().flat_map(|v| v.iter()).all(|x| x.is_finite()));
        assert!(out.iter().any(|v| v[2] > 0.0));

        let err = pollster::block_on(scope.pop());
        assert!(
            err.is_none(),
            "Strict wgpu::Limits::default() gaussian_caustics validation error: {err:?}"
        );
    }
}
