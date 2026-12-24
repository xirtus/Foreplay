// SPDX-License-Identifier: MPL-2.0
//! Deterministic, terrain-aware plant communities. Design evidence in
//! docs/ports/rewrite-source-audit/README.md: verified Electric Dreams PCG
//! noise → density filter → point transform → static mesh spawner paths.
//! Parents claim footprints first. Children use the same surface filters
//! and must clear every established root, including their own parent.

use crate::pcg_biome_assemblies::AssemblyScatterPlacement;
use crate::pcg_graph::{
    FbmConfig, PcgPoint, PrunePriority, PruneSpace, SelfPruneConfig, SurfaceGridConfig, fbm_2d,
    prune_points_against_blockers, sample_surface_grid, self_prune_bounds,
};
use bevy_math::{Vec2, Vec3};
use std::{collections::BTreeMap, f32::consts::TAU};

#[derive(Clone, Copy, Debug)]
pub struct PatchSite {
    pub height: f32,
    pub normal: Vec3,
    /// Horizontal distance in metres to the closest excluded region.
    pub clearance: f32,
    /// Carrying capacity from climate, water or artist masks. Zero excludes.
    pub suitability: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct PatchSpecies<'a> {
    pub assembly: &'a str,
    /// Exclusion radius at scale one, metres.
    pub radius: f32,
    pub weight: f32,
    /// Select dense or sparse sites preferentially, in 0..1.
    pub preferred_density: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct PatchConfig {
    pub min: Vec2,
    pub max: Vec2,
    pub spacing: f32,
    pub wavelength: f32,
    pub min_normal_y: f32,
    pub seed: u64,
    pub root_limit: usize,
    pub children_per_root: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PatchPlant {
    pub placement: AssemblyScatterPlacement,
    /// Earlier root index in this patch. None for the upper layer.
    pub parent: Option<usize>,
}

fn mix(mut k: u64) -> u64 {
    k ^= k >> 30;
    k = k.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    k ^= k >> 27;
    k = k.wrapping_mul(0x94d0_49bb_1331_11eb);
    k ^ (k >> 31)
}

fn draw(seed: u64, salt: u64) -> f32 {
    (mix(seed.wrapping_add(salt)) >> 40) as f32 * (1. / 16777216.)
}

impl PatchConfig {
    /// Bake one bounded patch using a pure terrain sampler. The caller can
    /// stream the resulting placements into a procedural mesh or assembly batch.
    pub fn scatter(
        &self,
        canopy: &[PatchSpecies],
        understory: &[PatchSpecies],
        sample: impl Fn(f32, f32) -> Option<PatchSite>,
    ) -> Result<Vec<PatchPlant>, &'static str> {
        let size = self.max - self.min;
        let count = (size / self.spacing).ceil() + Vec2::splat(3.);
        if !self.min.is_finite()
            || !self.max.is_finite()
            || size.min_element() <= 0.
            || self.min.abs().max(self.max.abs()).max_element() > 1_000_000.
            || !(0.05..=10_000.).contains(&self.spacing)
            || !(0.05..=1e6).contains(&self.wavelength)
            || !(0.0..=1.).contains(&self.min_normal_y)
            || count.x * count.y > 250_000.
            || self.children_per_root > 16
            || self.root_limit > 100_000
            || self.root_limit * self.children_per_root > 250_000
        {
            return Err("invalid patch bounds or budget");
        }
        if canopy.is_empty()
            || self.children_per_root > 0 && understory.is_empty()
            || canopy.iter().chain(understory).any(|s| {
                s.assembly.is_empty()
                    || !s.weight.is_finite()
                    || s.weight <= 0.
                    || s.weight > 1e6
                    || !(0.03..=64.).contains(&s.radius)
                    || !(0.0..=1.).contains(&s.preferred_density)
            })
        {
            return Err("invalid plant palette");
        }
        let noise = FbmConfig {
            seed: mix(self.seed),
            octaves: 3,
            frequency: 1. / self.wavelength,
            ..Default::default()
        };
        let grid = SurfaceGridConfig {
            bounds_min_xz: self.min.to_array(),
            bounds_max_xz: self.max.to_array(),
            cell_size: self.spacing,
            looseness: 0.96,
            scale_range: [0.76, 1.18],
            seed: self.seed,
            biome_tag: String::new(),
            ..Default::default()
        };
        let prepare = |mut point: PcgPoint, palette: &[PatchSpecies], parent_density: f32| {
            let pos = Vec2::new(point.position.x, point.position.z);
            let edge = (pos - self.min).min(self.max - pos).min_element();
            if edge <= 0. {
                return None;
            }
            let site = sample(pos.x, pos.y)?;
            let up = site.normal.try_normalize()?;
            if !site.height.is_finite()
                || !site.suitability.is_finite()
                || !site.clearance.is_finite()
                || up.y < self.min_normal_y
            {
                return None;
            }
            let field = fbm_2d(pos.x, pos.y, &noise);
            let density = ((field - 0.5) * 2.35 + 0.54 + parent_density * 0.35).clamp(0., 1.)
                * site.suitability.clamp(0., 1.);
            if draw(point.seed, 1) >= density {
                return None;
            }
            let fitness = |s: &PatchSpecies| {
                s.weight * (1. - (s.preferred_density - density).abs() * 0.95).powi(2)
            };
            let mut pick = draw(point.seed, 2) * palette.iter().map(fitness).sum::<f32>();
            let species = palette
                .iter()
                .find(|s| {
                    pick -= fitness(s);
                    pick <= 0.
                })
                .or_else(|| palette.last())?;
            point.scale *= 0.84 + density * 0.32;
            point.bounds_radius = species.radius * point.scale.x;
            if point.bounds_radius > edge.min(site.clearance) {
                return None;
            }
            point.density = density;
            point.position.y = site.height;
            point.steepness = up.y.clamp(-1., 1.).acos();
            point.biome_tag = species.assembly.into();
            Some(point)
        };
        let prune = SelfPruneConfig {
            priority: PrunePriority::DeterministicSeedOrder,
            ..Default::default()
        };
        let candidates = sample_surface_grid(&grid, |_, _| (0., Vec3::Y))
            .into_iter()
            .filter_map(|p| prepare(p, canopy, 0.))
            .collect();
        let mut roots = self_prune_bounds(candidates, &prune);
        roots.truncate(self.root_limit);
        let mut children = Vec::new();
        let mut parent_by_seed = BTreeMap::new();
        for (i, root) in roots.iter().enumerate() {
            for slot in 0..self.children_per_root {
                let seed = mix(root.seed ^ (slot as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
                let angle = root.rotation_yaw + slot as f32 * 2.3999631 + draw(seed, 3) * 0.44;
                let (sin, cos) = angle.sin_cos();
                let radius = root.bounds_radius + self.spacing * (0.16 + 0.46 * draw(seed, 4));
                let candidate = PcgPoint {
                    position: root.position + Vec3::new(cos, 0., sin) * radius,
                    rotation_yaw: draw(seed, 5) * TAU,
                    scale: Vec3::splat(0.71 + 0.48 * draw(seed, 6)),
                    seed,
                    ..Default::default()
                };
                if let Some(child) = prepare(candidate, understory, root.density) {
                    if parent_by_seed.insert(seed, i).is_some() {
                        return Err("duplicate child seed");
                    }
                    children.push(child);
                }
            }
        }
        let children = prune_points_against_blockers(children, &roots, PruneSpace::XzPlanar, 1.);
        let mut plants = Vec::with_capacity(roots.len() + children.len());
        let mut place = |point: PcgPoint, parent: Option<usize>| -> Result<(), &'static str> {
            let pos = point.position;
            let site = sample(pos.x, pos.z).ok_or("terrain changed during scatter")?;
            let mut placement = AssemblyScatterPlacement::from_pcg_point(point, String::new());
            placement.assembly_id.clone_from(&placement.point.biome_tag);
            placement.surface_normal = site.normal.normalize();
            placement.align_to_normal = true;
            plants.push(PatchPlant { placement, parent });
            Ok(())
        };
        for root in roots {
            place(root, None)?;
        }
        for child in self_prune_bounds(children, &prune) {
            let parent = parent_by_seed[&child.seed];
            place(child, Some(parent))?;
        }
        Ok(plants)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: PatchConfig = PatchConfig {
        min: Vec2::splat(-14.),
        max: Vec2::splat(14.),
        spacing: 1.,
        wavelength: 6.,
        min_normal_y: 0.75,
        seed: 91,
        root_limit: 400,
        children_per_root: 3,
    };
    const ROOTS: [PatchSpecies; 2] = [
        PatchSpecies {
            assembly: "reed",
            radius: 0.33,
            weight: 1.,
            preferred_density: 0.9,
        },
        PatchSpecies {
            assembly: "grass",
            radius: 0.31,
            weight: 1.,
            preferred_density: 0.1,
        },
    ];
    const SMALL: [PatchSpecies; 1] = [PatchSpecies {
        assembly: "moss",
        radius: 0.14,
        weight: 1.,
        preferred_density: 0.6,
    }];
    fn terrain(x: f32, z: f32) -> Option<PatchSite> {
        Some(PatchSite {
            height: z * 0.1,
            normal: if z < -10. {
                Vec3::X
            } else {
                Vec3::Y - Vec3::Z * 0.1
            },
            clearance: x.abs() - 2.,
            suitability: if z > 10. { 0. } else { 1. },
        })
    }

    #[test]
    fn repeatable_mixed_layers_obey_clearance_and_pairwise_spacing() {
        let plants = CONFIG.scatter(&ROOTS, &SMALL, terrain).unwrap();
        assert_eq!(plants, CONFIG.scatter(&ROOTS, &SMALL, terrain).unwrap());
        assert_ne!(
            plants,
            PatchConfig {
                seed: 128,
                ..CONFIG
            }
            .scatter(&ROOTS, &SMALL, terrain)
            .unwrap()
        );
        let mut count = [0; 3];
        let mut density = [0.; 3];
        for (i, plant) in plants.iter().enumerate() {
            let point = &plant.placement.point;
            assert_eq!(point.position.y, point.position.z * 0.1);
            assert!((-10.0..=10.0).contains(&point.position.z));
            assert!(point.position.x.abs() - point.bounds_radius >= 2.);
            let bucket = match plant.placement.assembly_id.as_str() {
                "reed" => 0,
                "grass" => 1,
                "moss" => 2,
                _ => unreachable!(),
            };
            count[bucket] += 1;
            density[bucket] += point.density;
            assert_eq!(bucket == 2, plant.parent.is_some());
            if let Some(parent) = plant.parent {
                assert!(parent < i && plants[parent].parent.is_none());
                assert!(
                    plants[parent]
                        .placement
                        .point
                        .position
                        .distance(point.position)
                        < 1.21
                );
            }
            for other in &plants[..i] {
                let q = &other.placement.point;
                let d = point.position - q.position;
                assert!(d.x.hypot(d.z) + 1e-5 >= point.bounds_radius + q.bounds_radius);
            }
        }
        assert!(count.iter().all(|&n| n > 5));
        assert!(density[0] / count[0] as f32 > density[1] / count[1] as f32);
    }

    #[test]
    fn exclusions_and_limits_apply_to_both_layers() {
        assert!(
            CONFIG
                .scatter(&ROOTS, &SMALL, |_, _| None)
                .unwrap()
                .is_empty()
        );
        let config = PatchConfig {
            root_limit: 3,
            ..CONFIG
        };
        let plants = config.scatter(&ROOTS, &SMALL, terrain).unwrap();
        assert_eq!(plants.iter().filter(|p| p.parent.is_none()).count(), 3);
        assert!(plants.len() <= 12);
        assert!(config.scatter(&ROOTS, &[], terrain).is_err());
        let excessive = PatchConfig {
            spacing: 0.05,
            ..CONFIG
        };
        assert!(excessive.scatter(&ROOTS, &SMALL, |_, _| panic!()).is_err());
    }
}
