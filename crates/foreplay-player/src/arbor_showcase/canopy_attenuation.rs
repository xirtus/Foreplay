// SPDX-License-Identifier: MPL-2.0

use std::collections::BTreeMap;

use bevy_math::{DVec3, Quat, Vec2, Vec3};
use foreplay_core::causal_field::GaussianKernel3;
use foreplay_flora::env::Env;
use foreplay_flora::grow::{Leaf, TreeModel};
use foreplay_flora::omm::leaf_sdf_cpu;
use foreplay_flora::species::{self, Species};
use foreplay_flora::splat::oct_decode_cpu;
use foreplay_flora::world::Forest;

mod projected_coverage;
mod solar_drying;

pub use projected_coverage::{
    CanopyCoverageProxy, CanopyProjectedCoverage, fine_projected_leaf_area_m2,
};
pub use solar_drying::{
    CanopySolarDrying, CanopySolarExposureReceipt, CanopySolarFrame, CanopySolarReceiver,
};

/// Bounded reference queries over a local stand. Larger forests can partition their crowns.
const MAX_LOCAL_CROWNS: usize = 512;

#[derive(Clone, Copy, Debug)]
struct CrownShape {
    center: Vec3,
    sigma: Vec3,
    leaf_area_m2: f64,
}

// Geometric coverage of the procedural blade outline, with a fixed-area quadrature grid.
fn blade_outline_fraction(species: &Species) -> f64 {
    const OUTLINE_GRID: u32 = 32;
    let mut covered = 0;
    for y in 0..OUTLINE_GRID {
        for x in 0..OUTLINE_GRID {
            let uv = [
                2.0 * (x as f32 + 0.5) / OUTLINE_GRID as f32 - 1.0,
                (y as f32 + 0.5) / OUTLINE_GRID as f32,
            ];
            covered += u32::from(leaf_sdf_cpu(species.leaf, uv, species.leaf_aspect) <= 0.0);
        }
    }
    f64::from(covered) / f64::from(OUTLINE_GRID.pow(2))
}

fn blade_area_m2(leaf: &Leaf, blade_fraction: f64) -> Option<f64> {
    let length = f64::from(leaf.size);
    if !length.is_finite() || length < 0.0 {
        return None;
    }
    let width = length * f64::from((leaf.wind >> 16) & 0xFF) / 127.0;
    Some(length * width * blade_fraction)
}

impl CrownShape {
    fn fit(model: &TreeModel, species: &Species) -> Option<Self> {
        let blade_fraction = blade_outline_fraction(species);

        let mut area = 0.0;
        let mut first = DVec3::ZERO;
        let mut second = DVec3::ZERO;
        for leaf in &model.leaves {
            let length = f64::from(leaf.size);
            let blade_area = blade_area_m2(leaf, blade_fraction)?;
            let axis = oct_decode_cpu(leaf.axis).as_dvec3();
            let center = Vec3::from_array(leaf.pos).as_dvec3() + axis * (0.5 * length);
            if !center.is_finite() {
                return None;
            }
            area += blade_area;
            first += center * blade_area;
            second += center * center * blade_area;
        }
        if !area.is_finite() || area <= 0.0 {
            return None;
        }
        let center = first / area;
        let variance = (second / area - center * center).max(DVec3::splat(0.10_f64.powi(2)));
        Some(Self {
            center: center.as_vec3(),
            sigma: DVec3::from_array(variance.to_array().map(f64::sqrt)).as_vec3(),
            leaf_area_m2: area,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_core::causal_field::{
        ResponseCardId, ResponseEnv, ResponsePalette, WorldField, WorldFieldCell32,
    };
    use foreplay_flora::grow_all;
    use foreplay_flora::world::{ArchInfo, Life, WorldConfig};

    #[test]
    fn generated_flora_stand_matches_numeric_column_and_varies_with_direction_and_season() {
        let cfg = WorldConfig {
            seed: 71,
            size: 192.0,
            grid: 33,
            trees: 72,
            understory: 0,
        };
        let models = grow_all(cfg.seed);
        let archetype_species = species::VARIANTS
            .iter()
            .enumerate()
            .flat_map(|(i, count)| std::iter::repeat_n(i as u8, *count));
        let archs = archetype_species
            .zip(&models)
            .map(|(species, model)| ArchInfo::of(species, model))
            .collect();
        let forest = Forest::new(cfg, archs);
        let field = GaussianCanopyField::from_forest(
            &forest,
            &models,
            Vec2::splat(-96.0),
            Vec2::splat(96.0),
            0.5,
        )
        .unwrap();
        assert!(field.crown_count() > 8);

        let plant = forest
            .plants
            .iter()
            .filter(|plant| {
                matches!(plant.life, Life::Growing)
                    && !species::ALL[plant.species as usize].evergreen
            })
            .max_by(|a, b| forest.height_of(a).total_cmp(&forest.height_of(b)))
            .expect("generated stand has a mature deciduous tree");
        let sp = &species::ALL[plant.species as usize];
        let profile = CrownShape::fit(&models[plant.arch as usize], sp).unwrap();
        let crown_center = plant.pos
            + Quat::from_rotation_y(-plant.yaw) * (profile.center * forest.scale_of(plant));
        let ground = Vec3::new(crown_center.x, plant.pos.y, crown_center.z);
        let sky = ground + 55.0 * Vec3::Y;
        let summer = field.sample_segment(ground, sky, 0.30).unwrap();
        let winter = field.sample_segment(ground, sky, 0.80).unwrap();
        let open_ray_start = Vec3::new(-130.0, 0.0, -130.0);
        let open = field
            .sample_segment(open_ray_start, open_ray_start + 55.0 * Vec3::Y, 0.30)
            .unwrap();
        let short = field.sample_segment(ground, crown_center, 0.30).unwrap();
        let shallow_start = crown_center - Vec3::new(15.0, 1.0, 0.0);
        let shallow_end = crown_center + Vec3::new(15.0, 1.0, 0.0);
        let shallow = field
            .sample_segment(shallow_start, shallow_end, 0.30)
            .unwrap();

        assert!(summer.optical_depth > 0.01 && summer.transmittance < open.transmittance);
        assert!(winter.transmittance > summer.transmittance && open.transmittance > 0.999);
        assert!(short.optical_depth > 0.0 && short.optical_depth < summer.optical_depth);
        assert!((shallow.optical_depth - summer.optical_depth).abs() > 0.01);
        assert!(field.sample_segment(Vec3::NAN, sky, 0.30).is_none());
        assert_eq!(
            field
                .sample_segment(ground, ground, 0.30)
                .unwrap()
                .transmittance,
            1.0
        );

        let share = Env::leaf_share(0.30);
        let samples = 2048;
        let mut sum = 0.0;
        for i in 0..samples {
            let point = shallow_start.lerp(shallow_end, (i as f32 + 0.5) / samples as f32);
            for crown in &field.crowns {
                let (value, _) = crown.kernel.value_and_gradient(point).unwrap();
                sum += value * crown.peak_leaf_area_per_m * crown.leaf_share(share);
            }
        }
        let reference = sum * f64::from(shallow_start.distance(shallow_end)) / f64::from(samples);
        assert!((shallow.leaf_area_column - reference).abs() < 1e-5);
        println!(
            "{} generated crowns: summer {:.6}, winter {:.6}, open {:.6}, short {:.6}, shallow {:.6} transmittance; shallow area-column error {:.3e}",
            field.crown_count(),
            summer.transmittance,
            winter.transmittance,
            open.transmittance,
            short.transmittance,
            shallow.transmittance,
            (shallow.leaf_area_column - reference).abs(),
        );
        prove_shaded_film_drying(&field, ground, open_ray_start);
    }

    fn prove_shaded_film_drying(canopy: &GaussianCanopyField, shaded_m: Vec3, open_m: Vec3) {
        let mut field = WorldField::new(1.0);
        let shaded_coord = field.world_to_cell(shaded_m);
        let open_coord = field.world_to_cell(open_m);
        let mut material = WorldFieldCell32::with_card(ResponseCardId::WetBasalt, 24.0);
        material.set_water_depth_m(180e-6);
        field.set_cell(shaded_coord, material);
        field.set_cell(open_coord, material);
        let palette = ResponsePalette::curated_default();
        let env = ResponseEnv::default();
        let sun = CanopySolarFrame {
            direction_to_sun: Vec3::Y,
            direct_normal_irradiance_w_m2: 850.0,
            sun_segment_length_m: 55.0,
            year_phase: 0.30,
        };
        let receiver = |cell| CanopySolarReceiver {
            cell,
            dry_albedo: 0.36,
            surface_normal: Vec3::Y,
        };
        let receivers = [receiver(open_coord), receiver(shaded_coord)];
        let mut reverse_field = field.clone();
        let mut replica = field.clone();
        let mut drying = CanopySolarDrying::new(10.0, 0.60).unwrap();
        let mut reverse_drying = drying.clone();
        let initial = f64::from(material.water_depth_m());
        let mut evaporated = [0.0; 2];
        let mut irradiance = [0.0; 2];
        let capture = std::env::var_os("FOREPLAY_CANOPY_EXPOSURE_CAPTURE").is_some();
        for tick in 0..25 {
            let before_epoch = field.epoch;
            let receipts = drying
                .apply_tick(tick, canopy, &mut field, &palette, &env, sun, &receivers)
                .unwrap();
            let reverse = reverse_drying
                .apply_tick(
                    tick,
                    canopy,
                    &mut reverse_field,
                    &palette,
                    &env,
                    sun,
                    &[receivers[1], receivers[0]],
                )
                .unwrap();
            assert_eq!(receipts, reverse);
            let changes = receipts
                .iter()
                .filter(|receipt| receipt.evaporated_m3 > 0.0)
                .count();
            let delta = field.extract_delta_since(before_epoch);
            assert_eq!(delta.entries.len(), changes);
            assert_eq!(
                field.epoch,
                before_epoch.wrapping_add(u16::from(changes > 0))
            );
            replica.apply_delta(&delta).unwrap();
            assert_eq!(
                *field.get_cell(shaded_coord).unwrap(),
                *replica.get_cell(shaded_coord).unwrap()
            );
            assert_eq!(
                *field.get_cell(open_coord).unwrap(),
                *replica.get_cell(open_coord).unwrap()
            );
            for receipt in receipts {
                assert!(receipt.evaporated_m3 <= receipt.evaporation_budget_m3);
                let index = usize::from(receipt.cell == open_coord);
                evaporated[index] += receipt.evaporated_m3;
                irradiance[index] = receipt.absorbed_irradiance_w_m2;
            }
            if capture {
                println!(
                    "canopy_exposure,{},{},{},{},{}",
                    (tick + 1) * 10,
                    field.get_cell(shaded_coord).unwrap().water_depth_m(),
                    field.get_cell(open_coord).unwrap().water_depth_m(),
                    irradiance[0],
                    irradiance[1],
                );
            }
        }
        let shaded = *field.get_cell(shaded_coord).unwrap();
        let open = *field.get_cell(open_coord).unwrap();
        assert_eq!(field, reverse_field);
        let night = CanopySolarFrame {
            direct_normal_irradiance_w_m2: 0.0,
            ..sun
        };
        assert!(
            drying
                .apply_tick(25, canopy, &mut field, &palette, &env, night, &receivers)
                .unwrap()
                .into_iter()
                .all(|r| r.evaporated_m3 == 0.0)
        );
        assert_eq!(field, reverse_field);
        assert!(
            drying
                .apply_tick(24, canopy, &mut field, &palette, &env, sun, &receivers)
                .is_none()
        );
        assert_eq!(field, reverse_field);
        assert!(open.water_depth_m() < shaded.water_depth_m());
        assert!(evaporated[0] > 0.0 && evaporated[1] > evaporated[0]);
        assert!(irradiance[0] < irradiance[1] * 0.4);
        assert_eq!(shaded.moisture(), material.moisture());
        assert_eq!(open.moisture(), material.moisture());
        assert!((evaporated[0] - (initial - f64::from(shaded.water_depth_m()))).abs() < 1e-12);
        assert!((evaporated[1] - (initial - f64::from(open.water_depth_m()))).abs() < 1e-12);
        let mut diffuse_field = field.clone();
        let diffuse = drying
            .apply_tick_with_skylight(
                26,
                canopy,
                &mut diffuse_field,
                &palette,
                &env,
                night,
                150.0,
                &receivers,
            )
            .unwrap();
        let sky_shaded = diffuse.iter().find(|r| r.cell == shaded_coord).unwrap();
        let sky_open = diffuse.iter().find(|r| r.cell == open_coord).unwrap();
        assert!(sky_open.evaporated_m3 > sky_shaded.evaporated_m3);
        assert!(sky_shaded.absorbed_irradiance_w_m2 < sky_open.absorbed_irradiance_w_m2 * 0.4);
        assert!(sky_open.evaporated_m3 <= sky_open.evaporation_budget_m3);
        println!(
            "250 s exposure: shaded/open {:.3}/{:.3} W/m², film {:.3}/{:.3} µm, conserved removed water {:.6e}/{:.6e} m³",
            irradiance[0],
            irradiance[1],
            shaded.water_depth_m() * 1e6,
            open.water_depth_m() * 1e6,
            evaporated[0],
            evaporated[1],
        );
    }
}

#[derive(Clone, Copy, Debug)]
struct CrownAttenuator {
    kernel: GaussianKernel3,
    /// Peak one-sided leaf area density (m² of blade per m³).
    peak_leaf_area_per_m: f64,
    evergreen: bool,
    hue: f32,
}

impl CrownAttenuator {
    fn leaf_share(self, seasonal_share: f32) -> f64 {
        if self.evergreen {
            return 1.0;
        }
        // The same staggered deciduous timing as Flora's season_leaf shader.
        let stagger = (self.hue - 0.5) * (1.0 - seasonal_share) * seasonal_share;
        f64::from((seasonal_share + stagger).clamp(0.0, 1.0))
    }
}

/// Optical and physical column measurements for a finite segment through the selected crowns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanopyAttenuation {
    /// One-sided blade area per unit projected column area (`m²/m²`). Independent of the optical
    /// coefficient, allowing a separately calibrated acoustic query to reuse the same column.
    pub leaf_area_column: f64,
    pub optical_depth: f64,
    pub transmittance: f64,
}

/// Opt-in analytic attenuation over generated Flora stands. One anisotropic Gaussian represents
/// each selected standing crown and integrates to that crown's total one-sided leaf area. A
/// single fitted crown describes bulk foliage and cannot resolve individual gaps or trunks.
#[derive(Clone, Debug)]
pub struct GaussianCanopyField {
    crowns: Vec<CrownAttenuator>,
    optical_extinction_per_leaf_area: f64,
}

/// Placement of an authored tree using a generated species profile as its optical proxy.
#[derive(Clone, Copy, Debug)]
pub struct AuthoredCanopyTree {
    pub base_m: Vec3,
    pub height_m: f32,
    pub yaw_rad: f32,
}

impl GaussianCanopyField {
    /// Fit one Flora tree and place copies at stable authored transforms. The mounted
    /// tree height rescales both the crown spread and total one-sided leaf area.
    #[must_use]
    pub fn from_authored_trees(
        trees: &[AuthoredCanopyTree],
        model: &TreeModel,
        species: &Species,
        optical_extinction_per_leaf_area: f64,
    ) -> Option<Self> {
        if trees.len() > MAX_LOCAL_CROWNS
            || !(0.0..=1.0).contains(&optical_extinction_per_leaf_area)
            || !model.height.is_finite()
            || model.height <= 0.0
        {
            return None;
        }
        let profile = CrownShape::fit(model, species)?;
        let mut crowns = Vec::with_capacity(trees.len());
        for tree in trees {
            let scale = tree.height_m / model.height;
            let rotation = Quat::from_rotation_y(tree.yaw_rad);
            let sigma_m = profile.sigma * scale;
            let kernel = GaussianKernel3::new(
                tree.base_m + rotation * (profile.center * scale),
                sigma_m,
                rotation,
            )?;
            let spread = sigma_m.as_dvec3();
            let volume_m3 = std::f64::consts::TAU.powf(1.5) * spread.x * spread.y * spread.z;
            crowns.push(CrownAttenuator {
                kernel,
                peak_leaf_area_per_m: profile.leaf_area_m2 * f64::from(scale).powi(2) / volume_m3,
                evergreen: species.evergreen,
                hue: 0.0,
            });
        }
        Some(Self {
            crowns,
            optical_extinction_per_leaf_area,
        })
    }

    /// Snapshot standing trees with bases inside the supplied world-space XZ rectangle. Include an
    /// apron around the region of interest to retain adjacent crowns. The optical coefficient
    /// combines projected leaf orientation and interception efficiency in `[0, 1]`, independently
    /// of rendering alpha. For isotropic opaque blades the single-scattering reference is 0.5.
    /// Rebuild after stand state changes. Invalid inputs and regions over the local budget fail.
    #[must_use]
    pub fn from_forest(
        forest: &Forest,
        models: &[TreeModel],
        min_xz: Vec2,
        max_xz: Vec2,
        optical_extinction_per_leaf_area: f64,
    ) -> Option<Self> {
        if !min_xz.is_finite()
            || !max_xz.is_finite()
            || !min_xz.cmple(max_xz).all()
            || !(0.0..=1.0).contains(&optical_extinction_per_leaf_area)
        {
            return None;
        }
        let mut trees = forest.trees_in(min_xz, max_xz);
        trees.retain(|tree| {
            !tree.fallen
                && (forest.plants[tree.id as usize].species as usize) < species::FIRST_UNDERSTORY
        });
        if trees.len() > MAX_LOCAL_CROWNS {
            return None;
        }
        trees.sort_unstable_by_key(|tree| tree.id);

        let mut profiles = BTreeMap::new();
        let mut crowns = Vec::with_capacity(trees.len());
        for tree in trees {
            let plant = &forest.plants[tree.id as usize];
            let species = &species::ALL[plant.species as usize];
            let model = models.get(plant.arch as usize)?;
            if model.leaves.is_empty() {
                continue;
            }
            let profile = *profiles
                .entry((plant.arch, plant.species))
                .or_insert_with(|| CrownShape::fit(model, species));
            let profile = profile?;
            let scale = forest.scale_of(plant);
            // Flora's tree_rot shader rotates +X toward +Z for positive plant yaw.
            let yaw = Quat::from_rotation_y(-plant.yaw);
            let center_m = tree.base + yaw * (profile.center * scale);
            let sigma_m = profile.sigma * scale;
            let kernel = GaussianKernel3::new(center_m, sigma_m, yaw)?;
            let spread = sigma_m.as_dvec3();
            let volume_m3 = std::f64::consts::TAU.powf(1.5) * spread.x * spread.y * spread.z;
            crowns.push(CrownAttenuator {
                kernel,
                peak_leaf_area_per_m: profile.leaf_area_m2 * f64::from(scale).powi(2) / volume_m3,
                evergreen: species.evergreen,
                hue: plant.hue,
            });
        }
        Some(Self {
            crowns,
            optical_extinction_per_leaf_area,
        })
    }

    #[must_use]
    pub fn crown_count(&self) -> usize {
        self.crowns.len()
    }

    /// Query geometric leaf area column, optical depth and Beer–Lambert transmittance. Seasonal
    /// leaf share is based on Flora's year phase. The segment integrals include Gaussian tails
    /// from the selected crowns; static solid occlusion belongs to the caller's geometry query.
    #[must_use]
    pub fn sample_segment(
        &self,
        start_m: Vec3,
        end_m: Vec3,
        year_phase: f32,
    ) -> Option<CanopyAttenuation> {
        if !start_m.is_finite() || !end_m.is_finite() || !year_phase.is_finite() {
            return None;
        }
        let share = Env::leaf_share(year_phase);
        let mut leaf_area_column = 0.0;
        for crown in &self.crowns {
            leaf_area_column += crown.kernel.segment_integral(start_m, end_m)?
                * crown.peak_leaf_area_per_m
                * crown.leaf_share(share);
        }
        let optical_depth = leaf_area_column * self.optical_extinction_per_leaf_area;
        Some(CanopyAttenuation {
            leaf_area_column,
            optical_depth,
            transmittance: (-optical_depth).exp(),
        })
    }
}
