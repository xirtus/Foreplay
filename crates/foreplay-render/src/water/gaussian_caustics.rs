// SPDX-License-Identifier: MPL-2.0

use bevy_math::{DVec3, Quat, Vec2, Vec3};
use foreplay_core::causal_field::GaussianKernel3;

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
/// - `samples_rejected_nonfinite`: count of samples rejected by validation (non-finite inputs,
///   negative power, collapsed sigma, grazing/TIR, or invalid geometry), so
///   `samples_accepted + samples_rejected_nonfinite == samples.len()`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausticEnergyReceipt {
    pub incident_w: DVec3,
    pub reflected_w: DVec3,
    pub extinguished_w: DVec3,
    pub transmitted_w: DVec3,
    pub residual_rel_err: f64,
    pub samples_accepted: usize,
    pub samples_rejected_nonfinite: usize,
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
    // Reusable scratch buffers to keep steady-state `accumulate` zero-allocation.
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
        if !sample.surface_position_m.is_finite()
            || !sample.outward_normal.is_finite()
            || !sample.direction_to_sun.is_finite()
            || !sample.incident_power_w.is_finite()
            || !sample.receiver_sigma_xz_m.is_finite()
            || sample.surface_position_m.y <= self.y_m
            || sample.incident_power_w.min_element() < 0.0
            || sample.receiver_sigma_xz_m.min_element() <= 0.0
        {
            return None;
        }
        let normal = sample.outward_normal.as_dvec3().try_normalize()?;
        let sun = sample.direction_to_sun.as_dvec3().try_normalize()?;
        let extinction = optics.extinction();
        let radii_m = sample.receiver_sigma_xz_m * 3.0;
        if !extinction.is_finite()
            || extinction.min_element() < 0.0
            || !radii_m.is_finite()
            || radii_m.min_element() <= 0.0
            || normal.y <= 0.0
            || sun.y <= 0.0
        {
            return None;
        }
        let cos_i = sun.dot(normal).clamp(-1.0, 1.0);
        if !cos_i.is_finite() || cos_i <= 0.0 {
            return None;
        }
        let n_water = f64::from(WATER_IOR);
        if !n_water.is_finite() || n_water <= 0.0 {
            return None;
        }
        let eta = 1.0 / n_water;
        let sin_t_sq = eta * eta * (1.0 - cos_i * cos_i);
        if !sin_t_sq.is_finite() || sin_t_sq >= 1.0 {
            return None;
        }
        let cos_t = (1.0 - sin_t_sq).sqrt();
        let ray = (-eta * sun + (eta * cos_i - cos_t) * normal).try_normalize()?;
        if !ray.is_finite() || ray.y >= -1e-8 {
            return None;
        }
        let path_length_m = (f64::from(self.y_m) - f64::from(sample.surface_position_m.y)) / ray.y;
        if !path_length_m.is_finite() || path_length_m <= 0.0 {
            return None;
        }
        let position = (sample.surface_position_m.as_dvec3() + ray * path_length_m).as_vec3();
        if !position.is_finite() {
            return None;
        }

        let denom_s = cos_i + n_water * cos_t;
        let denom_p = n_water * cos_i + cos_t;
        if denom_s <= 0.0 || denom_p <= 0.0 {
            return None;
        }
        let rs = (cos_i - n_water * cos_t) / denom_s;
        let rp = (n_water * cos_i - cos_t) / denom_p;
        let reflectance = (0.5 * (rs * rs + rp * rp)).clamp(0.0, 1.0);
        if !reflectance.is_finite() {
            return None;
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
            return None;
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
            return Some(receipt);
        }

        let sigma = sample.receiver_sigma_xz_m;
        let kernel =
            GaussianKernel3::new(Vec3::ZERO, Vec3::new(sigma.x, 1.0, sigma.y), Quat::IDENTITY)?;
        self.fill_axis_weights(0, kernel, radii_m.x, position.x)?;
        self.fill_axis_weights(1, kernel, radii_m.y, position.z)?;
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
        Some(receipt)
    }

    fn fill_axis_weights(
        &mut self,
        axis: usize,
        kernel: GaussianKernel3,
        radius_m: f32,
        projected_center_m: f32,
    ) -> Option<()> {
        let (min_edge_m, extent, weights) = if axis == 0 {
            (self.min_xz_m.x, self.extent[0], &mut self.x_weights)
        } else {
            (self.min_xz_m.y, self.extent[1], &mut self.z_weights)
        };
        weights.clear();
        let edge_m = f64::from(min_edge_m) - f64::from(projected_center_m);
        let cell_m = f64::from(self.cell_size_m);
        let radius = f64::from(radius_m);
        let lo_idx = (-radius - edge_m) / cell_m;
        let hi_idx = (radius - edge_m) / cell_m;
        if !lo_idx.is_finite() || !hi_idx.is_finite() {
            return None;
        }
        let max_index = extent as f64;
        let first = lo_idx.floor().clamp(0.0, max_index) as usize;
        let end = (hi_idx.ceil().clamp(0.0, max_index) as usize).min(extent);
        if first >= end {
            return Some(());
        }
        let basis = [Vec3::X, Vec3::Z][axis];
        let norm = kernel.segment_integral(-radius_m * basis, radius_m * basis)?;
        if !norm.is_finite() || norm <= 0.0 {
            return None;
        }
        weights.reserve(end - first);
        for index in first..end {
            let low = (edge_m + index as f64 * cell_m).max(-radius) as f32;
            let high = (edge_m + (index + 1) as f64 * cell_m).min(radius) as f32;
            if high > low {
                let weight = kernel.segment_integral(low * basis, high * basis)? / norm;
                if !weight.is_finite() || weight < 0.0 {
                    return None;
                }
                weights.push((index, weight));
            }
        }
        Some(())
    }
}

/// Accumulate a batch of interface samples into `receiver` and return an aggregate
/// energy-conservation receipt. Invalid samples (non-finite inputs, negative power,
/// collapsed sigma, grazing/TIR, or invalid geometry) are skipped without mutating the
/// receiver and counted in `samples_rejected_nonfinite`.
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
    let mut samples_rejected_nonfinite = 0_usize;

    for &sample in samples {
        if let Some(receipt) =
            receiver.accumulate(sample, optics, |from, to| is_occluded(from, to))
        {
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
        } else {
            samples_rejected_nonfinite += 1;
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
        samples_rejected_nonfinite,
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

        // Invalid-only batch must leave receiver completely untouched and report zero residual.
        let mut untouched =
            GaussianCausticReceiver::new(-2.0, Vec2::splat(-2.0), 0.1, [40, 40]).unwrap();
        let invalid_receipt =
            calibrate_gaussian_caustic_batch(&mut untouched, &invalid_samples, &optics, |_, _| {
                false
            });
        assert_eq!(invalid_receipt.samples_accepted, 0);
        assert_eq!(invalid_receipt.samples_rejected_nonfinite, invalid_samples.len());
        assert_eq!(invalid_receipt.residual_rel_err, 0.0);
        assert!(untouched.cell_power_w().iter().all(|p| *p == DVec3::ZERO));

        // Bad optics (NaN / negative extinction) must also reject cleanly.
        let mut bad_optics = optics;
        bad_optics.absorption = Vec3::new(f32::NAN, 0.1, 0.1);
        assert!(untouched.accumulate(valid, &bad_optics, |_, _| false).is_none());
        bad_optics.absorption = Vec3::new(-0.1, 0.1, 0.1);
        assert!(untouched.accumulate(valid, &bad_optics, |_, _| false).is_none());

        // Mixed batch: 1 valid + all invalid.
        let mut mixed = vec![valid];
        mixed.extend_from_slice(&invalid_samples);
        let mut receiver =
            GaussianCausticReceiver::new(-2.0, Vec2::splat(-2.0), 0.1, [40, 40]).unwrap();
        let receipt =
            calibrate_gaussian_caustic_batch(&mut receiver, &mixed, &optics, |_, _| false);
        assert_eq!(receipt.samples_accepted, 1);
        assert_eq!(receipt.samples_rejected_nonfinite, invalid_samples.len());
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
}
