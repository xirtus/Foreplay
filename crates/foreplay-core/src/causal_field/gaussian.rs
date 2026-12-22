// SPDX-License-Identifier: MPL-2.0

use bevy_math::{DMat3, DQuat, DVec3, Quat, Vec3};

/// An anisotropic Gaussian with unit peak and metric standard deviations.
#[derive(Clone, Copy, Debug)]
pub struct GaussianKernel3 {
    center_m: DVec3,
    sigma_m: DVec3,
    orientation: DQuat,
}

impl GaussianKernel3 {
    /// Create a kernel from a finite center, positive scales, and a unit quaternion.
    #[must_use]
    pub fn new(center_m: Vec3, sigma_m: Vec3, orientation: Quat) -> Option<Self> {
        if !center_m.is_finite()
            || !sigma_m.is_finite()
            || sigma_m.min_element() <= 0.0
            || !orientation.is_finite()
            || !orientation.is_normalized()
        {
            return None;
        }
        Some(Self {
            center_m: center_m.as_dvec3(),
            sigma_m: sigma_m.as_dvec3(),
            orientation: DQuat::from_xyzw(
                f64::from(orientation.x),
                f64::from(orientation.y),
                f64::from(orientation.z),
                f64::from(orientation.w),
            )
            .normalize(),
        })
    }

    fn standardized(self, position_m: DVec3) -> DVec3 {
        (self.orientation.conjugate() * (position_m - self.center_m)) / self.sigma_m
    }

    /// Upper bound on the gradient magnitude attained on the shortest kernel axis.
    #[must_use]
    pub fn max_gradient_per_m(self) -> f64 {
        libm::exp(-0.5) / self.sigma_m.min_element()
    }

    /// Unit-peak Gaussian weight inside three Mahalanobis standard deviations.
    /// Positions outside the support or with nonfinite coordinates return `None`.
    #[must_use]
    pub fn weight_within_three_sigma(self, position_m: Vec3) -> Option<f64> {
        let radius_sq = self.standardized(position_m.as_dvec3()).length_squared();
        (radius_sq <= 9.0).then(|| libm::exp(-0.5 * radius_sq))
    }

    /// Evaluate the value and world-space gradient, in inverse meters.
    /// A potential with amplitude in `m²/s²` gives acceleration via `-amplitude * gradient`.
    #[must_use]
    pub fn value_and_gradient(self, position_m: Vec3) -> Option<(f64, DVec3)> {
        if !position_m.is_finite() {
            return None;
        }
        let point = self.standardized(position_m.as_dvec3());
        let value = libm::exp(-0.5 * point.length_squared());
        let gradient = self.orientation * (-value * point / self.sigma_m);
        Some((value, gradient))
    }

    /// Average this unit-peak kernel over a normalized Gaussian probe.
    /// Orientations can differ. The full, untruncated supports are integrated.
    #[must_use]
    pub fn average_under_probe(self, probe: Self) -> Option<f64> {
        let axes = DMat3::from_quat(self.orientation.conjugate() * probe.orientation);
        let scale =
            DMat3::from_diagonal(self.sigma_m.recip()) * axes * DMat3::from_diagonal(probe.sigma_m);
        let covariance = DMat3::IDENTITY + scale * scale.transpose();
        // Cholesky solve for the whitened separation and square root of determinant.
        let l00 = covariance.x_axis.x.sqrt();
        let l10 = covariance.x_axis.y / l00;
        let l20 = covariance.x_axis.z / l00;
        let l11 = (covariance.y_axis.y - l10 * l10).sqrt();
        let l21 = (covariance.y_axis.z - l20 * l10) / l11;
        let l22 = (covariance.z_axis.z - l20 * l20 - l21 * l21).sqrt();
        let sqrt_det = l00 * l11 * l22;
        if !sqrt_det.is_finite() || sqrt_det <= 0.0 {
            return None;
        }
        let separation = self.standardized(probe.center_m);
        let x = separation.x / l00;
        let y = (separation.y - l10 * x) / l11;
        let z = (separation.z - l20 * x - l21 * y) / l22;
        let weight = libm::exp(-0.5 * (x * x + y * y + z * z)) / sqrt_det;
        weight.is_finite().then(|| weight.clamp(0.0, 1.0))
    }

    /// Integrate the untruncated kernel along the finite segment, in meters.
    /// Multiplying by a peak extinction coefficient in `1/m` gives optical depth.
    #[must_use]
    pub fn segment_integral(self, start_m: Vec3, end_m: Vec3) -> Option<f64> {
        if !start_m.is_finite() || !end_m.is_finite() {
            return None;
        }
        let delta = end_m.as_dvec3() - start_m.as_dvec3();
        let length_m = delta.length();
        if length_m == 0.0 {
            return Some(0.0);
        }

        let standardized_delta = (self.orientation.conjugate() * delta) / self.sigma_m;
        let span = standardized_delta.length();
        let start = self.standardized(start_m.as_dvec3());
        if span < 1e-8 {
            let midpoint = start + 0.5 * standardized_delta;
            return Some(length_m * libm::exp(-0.5 * midpoint.length_squared()));
        }

        let direction = standardized_delta / span;
        let axial = start.dot(direction);
        let transverse = start - axial * direction;
        let unit = std::f64::consts::FRAC_1_SQRT_2;
        let lo = axial * unit;
        let hi = (axial + span) * unit;
        let difference = if lo >= 0.0 {
            libm::erfc(lo) - libm::erfc(hi)
        } else if hi <= 0.0 {
            libm::erfc(-hi) - libm::erfc(-lo)
        } else {
            libm::erf(hi) - libm::erf(lo)
        };
        let integral = length_m / span
            * libm::sqrt(std::f64::consts::FRAC_PI_2)
            * libm::exp(-0.5 * transverse.length_squared())
            * difference;
        Some(integral.clamp(0.0, length_m))
    }
}

/// A reversible spatial displacement. The authored global derivative bound is
/// below one, so the continuous displacement has one inverse everywhere.
#[derive(Clone, Debug)]
pub struct GaussianWarp3 {
    terms: Vec<(GaussianKernel3, Vec3)>,
    derivative_bound: f64,
}

/// Mass and first two spatial moments of a single density or reduced mixture.
/// Keep a separate accumulator for each compatible medium and state channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianMassMoments {
    mass: f64,
    mean_m: DVec3,
    covariance_m2: DMat3,
}

impl GaussianMassMoments {
    #[must_use]
    pub fn from_kernel(kernel: GaussianKernel3, mass: f64) -> Option<Self> {
        if !mass.is_finite() || mass <= 0.0 {
            return None;
        }
        let axes = DMat3::from_quat(kernel.orientation) * DMat3::from_diagonal(kernel.sigma_m);
        Some(Self {
            mass,
            mean_m: kernel.center_m,
            covariance_m2: axes * axes.transpose(),
        })
    }

    /// Compress two supports while preserving integrated mass, centroid and covariance.
    /// Query error and hard thresholds need an independent comparison before replacing the pair.
    #[must_use]
    pub fn merge(self, other: Self) -> Option<Self> {
        let mass = self.mass + other.mass;
        if !mass.is_finite() {
            return None;
        }
        let a = self.mass / mass;
        let b = other.mass / mass;
        let offset = other.mean_m - self.mean_m;
        let outer = DMat3::from_cols(offset * offset.x, offset * offset.y, offset * offset.z);
        Some(Self {
            mass,
            mean_m: self.mean_m + b * offset,
            covariance_m2: a * self.covariance_m2 + b * other.covariance_m2 + (a * b) * outer,
        })
    }

    #[must_use]
    pub fn mass(self) -> f64 {
        self.mass
    }

    #[must_use]
    pub fn mean_m(self) -> DVec3 {
        self.mean_m
    }

    #[must_use]
    pub fn covariance_m2(self) -> DMat3 {
        self.covariance_m2
    }
}

impl GaussianWarp3 {
    #[must_use]
    pub fn new(terms: Vec<(GaussianKernel3, Vec3)>) -> Option<Self> {
        let derivative_bound = terms
            .iter()
            .map(|(kernel, offset)| kernel.max_gradient_per_m() * offset.as_dvec3().length())
            .sum::<f64>();
        (derivative_bound < 1.0).then_some(Self {
            terms,
            derivative_bound,
        })
    }

    fn displacement(&self, position_m: DVec3) -> DVec3 {
        self.terms
            .iter()
            .map(|(kernel, offset)| {
                let radius_sq = kernel.standardized(position_m).length_squared();
                offset.as_dvec3() * libm::exp(-0.5 * radius_sq)
            })
            .sum()
    }

    #[must_use]
    pub fn map_position(&self, position_m: DVec3) -> Option<DVec3> {
        if !position_m.is_finite() {
            return None;
        }
        let mapped = position_m + self.displacement(position_m);
        mapped.is_finite().then_some(mapped)
    }

    /// Remove the displacement by contraction iteration with a positional error bound.
    /// Returns `None` if the caller's iteration budget cannot certify the requested error.
    #[must_use]
    pub fn unmap_position(
        &self,
        mapped_m: DVec3,
        tolerance_m: f64,
        iteration_limit: usize,
    ) -> Option<DVec3> {
        if !mapped_m.is_finite() || !tolerance_m.is_finite() || tolerance_m <= 0.0 {
            return None;
        }
        let mut current = mapped_m;
        for _ in 0..iteration_limit {
            let next = mapped_m - self.displacement(current);
            if !next.is_finite() {
                return None;
            }
            let residual = (current - next).length();
            if residual <= tolerance_m * (1.0 - self.derivative_bound) {
                return Some(current);
            }
            current = next;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotated_gaussian_gradient_matches_finite_difference() {
        let kernel = GaussianKernel3::new(
            Vec3::ZERO,
            Vec3::new(1.0, 0.5, 2.0),
            Quat::from_rotation_y(0.7),
        )
        .unwrap();
        let position = Vec3::new(0.8, -0.2, 0.7);
        let (_, gradient) = kernel.value_and_gradient(position).unwrap();
        let step = 0.0002;
        for (component, axis) in [Vec3::X, Vec3::Y, Vec3::Z].into_iter().enumerate() {
            let (positive, _) = kernel.value_and_gradient(position + axis * step).unwrap();
            let (negative, _) = kernel.value_and_gradient(position - axis * step).unwrap();
            let measured = (positive - negative) / (2.0 * f64::from(step));
            assert!((gradient[component] - measured).abs() < 0.0002);
        }
    }

    #[test]
    fn finite_gaussian_segment_agrees_with_dense_quadrature() {
        let kernel = GaussianKernel3::new(
            Vec3::splat(0.4),
            Vec3::new(0.8, 3.0, 0.6),
            Quat::from_rotation_y(0.8),
        )
        .unwrap();
        let start = Vec3::new(-2.0, 0.6, 0.0);
        let end = Vec3::new(1.5, 2.0, 0.9);
        let exact = kernel.segment_integral(start, end).unwrap();
        let expected: f64 = (0..4096)
            .map(|index| (index as f32 + 0.5) / 4096.0)
            .map(|fraction| {
                kernel
                    .value_and_gradient(start.lerp(end, fraction))
                    .unwrap()
                    .0
            })
            .sum::<f64>()
            * f64::from(start.distance(end))
            / 4096.0;
        assert!((exact - expected).abs() < 1e-6);
        assert!((exact - kernel.segment_integral(end, start).unwrap()).abs() < 1e-12);
        assert_eq!(kernel.segment_integral(start, start), Some(0.0));
        assert_eq!(kernel.segment_integral(start, Vec3::NAN), None);
    }

    #[test]
    fn gaussian_probe_product_matches_a_rotated_numeric_reference() {
        let kernel = GaussianKernel3::new(
            Vec3::new(0.5, -0.8, 0.3),
            Vec3::new(0.7, 0.6, 1.2),
            Quat::from_rotation_y(0.9),
        )
        .unwrap();
        let probe = GaussianKernel3::new(
            Vec3::new(0.1, -0.4, 0.5),
            Vec3::new(0.7, 0.5, 0.6),
            Quat::from_rotation_z(0.4),
        )
        .unwrap();
        let identical = kernel.average_under_probe(kernel).unwrap();
        assert!((identical - 0.5_f64.powf(1.5)).abs() < 1e-12);
        let mut weighted = 0.0;
        let mut total = 0.0;
        for x in -25..=25 {
            for y in -25..=25 {
                for z in -25..=25 {
                    let q = DVec3::new(f64::from(x), f64::from(y), f64::from(z)) * 0.2;
                    let point = probe.center_m + probe.orientation * (q * probe.sigma_m);
                    let probe_weight = libm::exp(-0.5 * q.length_squared());
                    total += probe_weight;
                    weighted += probe_weight
                        * libm::exp(-0.5 * kernel.standardized(point).length_squared());
                }
            }
        }
        assert!((kernel.average_under_probe(probe).unwrap() - weighted / total).abs() < 1e-6);
    }

    #[test]
    fn gaussian_warp_round_trips_and_rejects_noncontractive_displacement() {
        let kernel = GaussianKernel3::new(Vec3::ZERO, Vec3::ONE, Quat::IDENTITY).unwrap();
        assert!(GaussianWarp3::new(vec![(kernel, Vec3::X * 2.0)]).is_none());
        let warp = GaussianWarp3::new(vec![(kernel, Vec3::new(0.6, 0.3, -0.2))]).unwrap();
        for x in -12..=12 {
            let position = DVec3::new(f64::from(x) * 0.1, 0.3, 0.4);
            let moved = warp.map_position(position).unwrap();
            let restored = warp.unmap_position(moved, 1e-10, 72).unwrap();
            assert!(restored.distance(position) < 1e-10);
        }
        assert!(warp.unmap_position(DVec3::X, 1e-10, 1).is_none());
    }

    #[test]
    fn gaussian_history_reduction_preserves_first_and_second_mass_moments() {
        let moment = |x, mass| {
            let kernel =
                GaussianKernel3::new(Vec3::X * x, Vec3::splat(0.5), Quat::IDENTITY).unwrap();
            GaussianMassMoments::from_kernel(kernel, mass).unwrap()
        };
        let earlier = moment(-2.0, 1.0);
        let later = moment(2.0, 3.0);
        let merged = earlier.merge(later).unwrap();
        assert_eq!(merged.mass(), 4.0);
        assert_eq!(merged.mean_m(), DVec3::X);
        assert_eq!(
            merged.covariance_m2(),
            DMat3::from_diagonal(DVec3::new(3.25, 0.25, 0.25))
        );
        assert_eq!(merged, later.merge(earlier).unwrap());
    }
}
