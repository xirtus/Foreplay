// SPDX-License-Identifier: MPL-2.0

use bevy_math::{DVec3, Vec3};
use foreplay_flora::grow::TreeModel;
use foreplay_flora::species::Species;
use foreplay_flora::splat::oct_decode_cpu;

use super::{blade_area_m2, blade_outline_fraction};

const ORIENTATION_BLOCKS: usize = 12;

#[derive(Clone, Copy, Debug, Default)]
struct NormalMoments {
    area: f64,
    first: DVec3,
    diagonal: DVec3,
    cross_xy_xz_yz: DVec3,
}

impl NormalMoments {
    fn add(&mut self, normal: DVec3, area: f64) {
        let [x, y, z] = normal.to_array();
        self.area += area;
        self.first += normal * area;
        self.diagonal += normal * normal * area;
        self.cross_xy_xz_yz += DVec3::new(x * y, x * z, y * z) * area;
    }

    fn interval(self, direction: DVec3) -> [f64; 2] {
        let [x, y, z] = direction.to_array();
        let lower = self.first.dot(direction).abs();
        let quadratic = self.diagonal.dot(direction * direction)
            + 2.0 * self.cross_xy_xz_yz.dot(DVec3::new(x * y, x * z, y * z));
        let upper = (self.area * quadratic.max(0.0)).sqrt();
        [lower, upper.max(lower)]
    }
}

/// Conservative interval over total projected blade area. When the midpoint meets the requested
/// relative-error bound, `proxy_m2` is present. Otherwise query the fine leaves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanopyProjectedCoverage {
    pub lower_m2: f64,
    pub upper_m2: f64,
    pub proxy_m2: Option<f64>,
}

/// An SGGX-inspired geometric proxy for the projected area of a generated crown. A bounded set
/// of axial normal moment blocks replaces the leaf loop only where the queried direction passes
/// an error budget. This area sum describes geometric coverage before overlap, transmission, or
/// multiple scattering. Use the relevant visibility or transport consumer for those terms.
#[derive(Clone, Debug)]
pub struct CanopyCoverageProxy {
    moments: [NormalMoments; ORIENTATION_BLOCKS],
    roundoff_slack_m2: f64,
}

impl CanopyCoverageProxy {
    /// Bake the prototype from Flora's full-resolution procedural blade geometry.
    #[must_use]
    pub fn fit(model: &TreeModel, species: &Species) -> Option<Self> {
        let fraction = blade_outline_fraction(species);
        let mut moments = [NormalMoments::default(); ORIENTATION_BLOCKS];
        let mut total_area = 0.0;
        for leaf in &model.leaves {
            let area = blade_area_m2(leaf, fraction)?;
            let mut normal = oct_decode_cpu(leaf.normal).as_dvec3().try_normalize()?;
            // A two-sided blade has an axial normal. Fold it into a shared hemisphere before
            // clustering, so opposite faces can be combined without cancellation.
            if normal.y < 0.0 {
                normal = -normal;
            }
            let a = normal.abs();
            let dominant = if a.x >= a.y && a.x >= a.z {
                0
            } else if a.y >= a.z {
                1
            } else {
                2
            };
            let block =
                4 * dominant + usize::from(normal.x < 0.0) + 2 * usize::from(normal.z < 0.0);
            moments[block].add(normal, area);
            total_area += area;
        }
        (total_area > 0.0 && total_area.is_finite()).then_some(Self {
            moments,
            roundoff_slack_m2: f64::EPSILON * 64.0 * total_area * model.leaves.len() as f64,
        })
    }

    /// Estimate a direction in the model's local coordinates. For a block with blade areas `a`
    /// and unit normals `n`, the triangle inequality gives `|Σ a n·d| ≤ Σ a |n·d|` and
    /// Cauchy–Schwarz gives `Σ a |n·d| ≤ sqrt(Σa × Σa(n·d)²)`. The aggregate uses the midpoint
    /// only where half the conservative interval width is within `max_relative_error × lower`.
    #[must_use]
    pub fn estimate(
        &self,
        direction_local: Vec3,
        max_relative_error: f64,
    ) -> Option<CanopyProjectedCoverage> {
        let direction = direction_local.as_dvec3().try_normalize()?;
        if !(0.0..=1.0).contains(&max_relative_error) {
            return None;
        }
        let [lower, upper] = self
            .moments
            .iter()
            .map(|moment| moment.interval(direction))
            .fold([0.0, 0.0], |[lo, hi], [next_lo, next_hi]| {
                [lo + next_lo, hi + next_hi]
            });
        let lower = (lower - self.roundoff_slack_m2).max(0.0);
        let upper = upper + self.roundoff_slack_m2;
        let half_width = (upper - lower) * 0.5;
        Some(CanopyProjectedCoverage {
            lower_m2: lower,
            upper_m2: upper,
            proxy_m2: (half_width <= max_relative_error * lower).then_some(lower + half_width),
        })
    }
}

/// Fine comparison/fallback: sum each generated blade's physical area times its absolute
/// projected normal in the model's local coordinates. View occlusion is a separate query.
#[must_use]
pub fn fine_projected_leaf_area_m2(
    model: &TreeModel,
    species: &Species,
    direction_local: Vec3,
) -> Option<f64> {
    let direction = direction_local.as_dvec3().try_normalize()?;
    let fraction = blade_outline_fraction(species);
    model.leaves.iter().try_fold(0.0, |sum, leaf| {
        let area = blade_area_m2(leaf, fraction)?;
        let normal = oct_decode_cpu(leaf.normal).as_dvec3().try_normalize()?;
        Some(sum + area * normal.dot(direction).abs())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_flora::grow::grow;
    use foreplay_flora::species::{OAK, SPRUCE};

    #[test]
    fn anisotropic_canopy_proxy_bounds_held_out_projected_areas_and_requires_fallback() {
        const DIRECTIONS: usize = 144;
        const TOLERANCE: f64 = 0.08;
        let capture = std::env::var_os("FOREPLAY_CANOPY_PROXY_CAPTURE").is_some();
        for (species, seed) in [(&OAK, 71), (&SPRUCE, 72)] {
            let model = grow(species, seed);
            let proxy = CanopyCoverageProxy::fit(&model, species).unwrap();
            let mut max_error = 0.0_f64;
            let mut max_interval = 0.0_f64;
            let mut accepted = 0;
            let mut strict_fallbacks = 0;
            let mut max_fine = 0.0_f64;
            let mut min_fine = f64::INFINITY;
            for i in 0..DIRECTIONS {
                // This held-out Fibonacci sphere is independent of the geometry orientation bins.
                let y = 1.0 - 2.0 * (i as f32 + 0.5) / DIRECTIONS as f32;
                let radius = (1.0 - y * y).sqrt();
                let (s, c) = (2.399_963_1 * i as f32).sin_cos();
                let direction = Vec3::new(radius * c, y, radius * s);
                let estimate = proxy.estimate(direction, TOLERANCE).unwrap();
                let fine = fine_projected_leaf_area_m2(&model, species, direction).unwrap();
                assert!((estimate.lower_m2..=estimate.upper_m2).contains(&fine));
                max_fine = max_fine.max(fine);
                min_fine = min_fine.min(fine);
                max_interval = max_interval.max((estimate.upper_m2 - estimate.lower_m2) / fine);

                let value = if let Some(area) = estimate.proxy_m2 {
                    let error = (area - fine).abs() / fine;
                    assert!(error <= TOLERANCE);
                    max_error = max_error.max(error);
                    accepted += 1;
                    area
                } else {
                    // Callers retain the fine result where the bounded estimate is declined.
                    fine
                };
                assert!((value - fine).abs() / fine <= TOLERANCE);
                if proxy.estimate(direction, 0.001).unwrap().proxy_m2.is_none() {
                    strict_fallbacks += 1;
                }
                if capture {
                    println!(
                        "canopy_proxy,{},{i},{y},{fine},{},{},{}",
                        species.name,
                        estimate.lower_m2,
                        estimate.upper_m2,
                        u32::from(estimate.proxy_m2.is_some())
                    );
                }
            }
            assert!(accepted > 0 && strict_fallbacks > DIRECTIONS / 2);
            assert!(max_fine > min_fine * 1.05);
            println!(
                "{}: {} leaves -> at most {ORIENTATION_BLOCKS} moment blocks; {accepted}/{DIRECTIONS} accepted at 8%, {strict_fallbacks}/{DIRECTIONS} strict 0.1% fallbacks; maximum actual accepted error {:.3}%, widest relative interval {:.3}%; reference range {:.3}–{:.3} m²",
                species.name,
                model.leaves.len(),
                max_error * 100.0,
                max_interval * 100.0,
                min_fine,
                max_fine
            );
        }
    }
}
