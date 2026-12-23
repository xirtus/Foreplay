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

/// Bounded CPU reference for a horizontal caustic receiver. It accumulates pixel-integrated
/// Gaussian energy without introducing live ray tracing or changing default water optics.
#[derive(Clone, Debug)]
pub struct GaussianCausticReceiver {
    y_m: f32,
    min_xz_m: Vec2,
    cell_size_m: f32,
    extent: [usize; 2],
    cell_power_w: Vec<DVec3>,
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
        let normal = sample.outward_normal.as_dvec3().try_normalize()?;
        let sun = sample.direction_to_sun.as_dvec3().try_normalize()?;
        let extinction = optics.extinction();
        let radii_m = sample.receiver_sigma_xz_m * 3.0;
        if !sample.surface_position_m.is_finite()
            || sample.surface_position_m.y <= self.y_m
            || !sample.incident_power_w.is_finite()
            || sample.incident_power_w.min_element() < 0.0
            || !extinction.is_finite()
            || extinction.min_element() < 0.0
            || !radii_m.is_finite()
            || radii_m.min_element() <= 0.0
            || normal.y <= 0.0
            || sun.y <= 0.0
        {
            return None;
        }
        let cos_i = sun.dot(normal).min(1.0);
        if cos_i <= 0.0 {
            return None;
        }
        let eta = 1.0 / f64::from(WATER_IOR);
        let cos_t = (1.0 - eta * eta * (1.0 - cos_i * cos_i)).sqrt();
        let ray = (-eta * sun + (eta * cos_i - cos_t) * normal).normalize();
        if ray.y >= -1e-8 {
            return None;
        }
        let path_length_m = (f64::from(self.y_m) - f64::from(sample.surface_position_m.y)) / ray.y;
        let position = (sample.surface_position_m.as_dvec3() + ray * path_length_m).as_vec3();
        if !position.is_finite() {
            return None;
        }

        let n_water = f64::from(WATER_IOR);
        let rs = (cos_i - n_water * cos_t) / (cos_i + n_water * cos_t);
        let rp = (n_water * cos_i - cos_t) / (n_water * cos_i + cos_t);
        let reflectance = 0.5 * (rs * rs + rp * rp);
        let input_w = sample.incident_power_w.as_dvec3();
        let transmitted_w = input_w * (1.0 - reflectance);
        let transmittance = extinction
            .as_dvec3()
            .to_array()
            .map(|ext| (-ext * path_length_m).exp());
        let arriving_w = transmitted_w * DVec3::from_array(transmittance);
        let mut receipt = GaussianCausticReceipt {
            hit: GaussianCausticHit {
                position_m: position,
                direction_in_water: ray.as_vec3(),
                path_length_m,
            },
            reflected_w: input_w * reflectance,
            extinguished_w: transmitted_w - arriving_w,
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
        let x_weights = self.axis_weights(kernel, 0, radii_m.x, position.x)?;
        let z_weights = self.axis_weights(kernel, 1, radii_m.y, position.z)?;
        for (z, wz) in z_weights {
            for &(x, wx) in &x_weights {
                let deposited = arriving_w * (wx * wz);
                self.cell_power_w[z * self.extent[0] + x] += deposited;
                receipt.received_w += deposited;
            }
        }
        receipt.outside_receiver_w = (arriving_w - receipt.received_w).max(DVec3::ZERO);
        Some(receipt)
    }

    fn axis_weights(
        &self,
        kernel: GaussianKernel3,
        axis: usize,
        radius_m: f32,
        projected_center_m: f32,
    ) -> Option<Vec<(usize, f64)>> {
        let edge_m = f64::from(self.min_xz_m[axis]) - f64::from(projected_center_m);
        let cell_m = f64::from(self.cell_size_m);
        let radius = f64::from(radius_m);
        let max_index = self.extent[axis] as f64;
        let first = ((-radius - edge_m) / cell_m).floor().clamp(0.0, max_index) as usize;
        let end = ((radius - edge_m) / cell_m).ceil().clamp(0.0, max_index) as usize;
        let basis = [Vec3::X, Vec3::Z][axis];
        let norm = kernel.segment_integral(-radius_m * basis, radius_m * basis)?;
        let mut weights = Vec::with_capacity(end.saturating_sub(first));
        for index in first..end {
            let low = (edge_m + index as f64 * cell_m).max(-radius) as f32;
            let high = (edge_m + (index + 1) as f64 * cell_m).min(radius) as f32;
            if high > low {
                let weight = kernel.segment_integral(low * basis, high * basis)? / norm;
                weights.push((index, weight));
            }
        }
        Some(weights)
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
}
