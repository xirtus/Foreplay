// SPDX-License-Identifier: MPL-2.0

use bevy_math::{DVec3, Quat, Vec3};
use foreplay_core::causal_field::GaussianKernel3;

use super::AtmosphereState;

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
            transmittance: (-optical_depth).exp(),
        })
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
}
