// SPDX-License-Identifier: MPL-2.0
//! Versioned RockForge recipe projection, geology, and weathering.

use foreplay_ir::rock_recipe::{
    RockFormation, RockOutput, RockRecipe, RockSilhouette, RockWeatheringKind,
};

use super::silhouette::{SilhouettePart, silhouette_parts};
use super::*;

/// Compile local object geometry with stable piece IDs and assembly offsets.
///
/// Terrain-scale placement uses this cook for its bounded outcrops. A cave or tunnel needs the
/// terrain volume cook with the route and clearance input.
pub fn cook_rock_recipe(recipe: &RockRecipe) -> Result<Vec<FracturedRockPiece>, RockError> {
    recipe.validate().map_err(RockError::InvalidRecipe)?;
    if matches!(recipe.output, RockOutput::Cave | RockOutput::Tunnel) {
        return Err(RockError::RequiresTerrainVolume);
    }

    if uses_silhouette(recipe) {
        return super::silhouette::cook_silhouette(recipe);
    }
    let field = RecipeField::new(recipe);
    if recipe.output == RockOutput::GravelPatch {
        return cook_gravel_patch(recipe);
    }
    let config = config_for(recipe, None);
    if recipe.output == RockOutput::FractureKit {
        return RockForgeGenerator::fracture(&config, Some(&field));
    }

    let mesh = if uses_facets(recipe) {
        cook_crystal(recipe, &field, config.response_card_id)
    } else {
        let sdf = RockForgeSdf::new(&config, Some(&field), false);
        let (dirs, indices) = RockForgeGenerator::projection_grid(config.subdivisions);
        RockForgeGenerator::project(&sdf, &dirs, &indices, None, Vec3::ZERO)?
    };

    Ok(vec![FracturedRockPiece {
        cell_index: 0,
        world_offset: Vec3::ZERO,
        mesh,
    }])
}

fn uses_facets(recipe: &RockRecipe) -> bool {
    !uses_silhouette(recipe)
        && (matches!(recipe.output, RockOutput::RawCrystal | RockOutput::CutGem)
            || recipe.output != RockOutput::FractureKit
                && matches!(
                    recipe.formation,
                    RockFormation::Ruby
                        | RockFormation::Emerald
                        | RockFormation::Diamond
                        | RockFormation::Ice
                        | RockFormation::Quartz
                ))
}

fn uses_silhouette(recipe: &RockRecipe) -> bool {
    recipe.silhouette != RockSilhouette::Natural
        && matches!(
            recipe.output,
            RockOutput::SingleStone | RockOutput::Cliff | RockOutput::Mountain
        )
}

pub(super) fn project_silhouette_part(
    recipe: &RockRecipe,
    part: SilhouettePart,
    grid: &(Vec<Vec3>, Vec<u32>),
) -> Result<RockForgeMesh, RockError> {
    let mut config = config_for(recipe, Some(part.half_extent));
    config.voronoi.gap_m = 0.0;
    config.roundness = recipe.roundness.unwrap_or(part.roundness());
    // Upright fragments inherit the same bed masks while their joint faces govern relief.
    config.strata.ledge_protrusion *= part.bedding_relief_scale();
    config.strata.erosion_strength *= part.bedding_relief_scale();
    let mut field = RecipeField::new(recipe);
    field.body_frame = part.frame;
    field.part = Some(part);
    let sdf = RockForgeSdf::new(&config, Some(&field), false);
    // Match the projection grid to the part's aspect ratio so thin beds receive
    // comparable surface coverage across their caps and sides.
    let rays: Vec<_> = grid.0.iter().map(|&ray| part.projection_ray(ray)).collect();
    RockForgeGenerator::project(&sdf, &rays, &grid.1, None, Vec3::ZERO)
}

#[derive(Clone, Debug, PartialEq)]
pub struct RockLodLevel {
    pub subdivisions: u8,
    /// Largest radial deviation sampled along the vertices of both levels.
    pub sampled_radial_error_m: f32,
    pub pieces: Vec<FracturedRockPiece>,
}

/// Cook the reference geometry and lower subdivision levels that meet a measured error budget.
/// Fixed optical facets are retained at all distances. The metric measures deviation from the
/// reference level along rays from each piece origin through the vertices of both levels.
pub fn cook_rock_lods(
    recipe: &RockRecipe,
    lower_subdivisions: &[u8],
    max_sampled_radial_error_m: f32,
) -> Result<Vec<RockLodLevel>, RockError> {
    recipe.validate().map_err(RockError::InvalidRecipe)?;
    if !max_sampled_radial_error_m.is_finite() || max_sampled_radial_error_m < 0.0 {
        return Err(RockError::InvalidRecipe(
            "LOD radial error must be finite and nonnegative".into(),
        ));
    }
    let mut previous = recipe.subdivisions;
    for &subdivisions in lower_subdivisions {
        if subdivisions < 2 || subdivisions >= previous || !subdivisions.is_multiple_of(2) {
            return Err(RockError::InvalidSubdivisions);
        }
        previous = subdivisions;
    }

    let mut current_recipe = recipe.clone();
    if recipe.output == RockOutput::GravelPatch {
        current_recipe.subdivisions = recipe.subdivisions.min(6);
    }
    let mut levels = vec![RockLodLevel {
        subdivisions: current_recipe.subdivisions,
        sampled_radial_error_m: 0.0,
        pieces: cook_rock_recipe(&current_recipe)?,
    }];
    if uses_facets(recipe) {
        return Ok(levels);
    }
    let projection_parts = uses_silhouette(recipe).then(|| silhouette_parts(recipe));

    for &subdivisions in lower_subdivisions {
        if subdivisions >= levels[0].subdivisions {
            continue;
        }
        current_recipe.subdivisions = subdivisions;
        let pieces = cook_rock_recipe(&current_recipe)?;
        let reference = &levels[0];
        if reference.pieces.len() != pieces.len() {
            return Err(RockError::NonRadialSurface);
        }
        let mut error = 0.0_f32;
        for (fine, coarse) in reference.pieces.iter().zip(&pieces) {
            if fine.cell_index != coarse.cell_index || fine.world_offset != coarse.world_offset {
                return Err(RockError::NonRadialSurface);
            }
            let part = projection_parts
                .as_ref()
                .map(|parts| parts[fine.cell_index]);
            error = error.max(radial_difference(
                &fine.mesh,
                &coarse.mesh,
                subdivisions,
                part,
            ));
            error = error.max(radial_difference(
                &coarse.mesh,
                &fine.mesh,
                reference.subdivisions,
                part,
            ));
        }
        if error <= max_sampled_radial_error_m {
            levels.push(RockLodLevel {
                subdivisions,
                sampled_radial_error_m: error,
                pieces,
            });
        }
    }
    Ok(levels)
}

fn radial_difference(
    source: &RockForgeMesh,
    target: &RockForgeMesh,
    subdivisions: u8,
    part: Option<SilhouettePart>,
) -> f32 {
    let side = usize::from(subdivisions);
    source
        .vertices
        .iter()
        .map(|vertex| {
            let radius = vertex.position.length();
            let direction = vertex.position / radius;
            let grid_ray = part.map_or(direction, |part| part.projection_lookup(direction));
            let (face, (_, u, v), alignment) = CUBE_PROJECTION_AXES
                .into_iter()
                .enumerate()
                .map(|(index, axes)| (index, axes, grid_ray.dot(axes.0)))
                .max_by(|a, b| a.2.total_cmp(&b.2))
                .expect("cube projection has six faces");

            let grid = ((Vec2::new(grid_ray.dot(u), grid_ray.dot(v)) / alignment) * 0.5
                + Vec2::splat(0.5))
                * side as f32;
            let ix = (grid.x as usize).min(side - 1);
            let iy = (grid.y as usize).min(side - 1);
            // The projection grid emits [a,c,b] below the diagonal and [a,d,c] above it.
            let offset = if grid.y - iy as f32 <= grid.x - ix as f32 {
                0
            } else {
                3
            };
            let tri = ((face * side + iy) * side + ix) * 6 + offset;
            let [a, b, c] = [tri, tri + 1, tri + 2]
                .map(|index| target.vertices[target.indices[index] as usize].position);
            let normal = (b - a).cross(c - a);
            let target_radius = normal.dot(a) / normal.dot(direction);
            if target_radius.is_finite() && target_radius > 0.0 {
                (target_radius - radius).abs()
            } else {
                f32::INFINITY
            }
        })
        .fold(0.0, f32::max)
}

fn config_for(recipe: &RockRecipe, part_extent: Option<Vec3>) -> RockForgeConfig {
    use RockFormation as Formation;

    let morphology = match recipe.formation {
        Formation::ColumnarBasalt => RockArchetype::ColumnarBasalt,
        Formation::SlateSlabs | Formation::Shale => RockArchetype::SlateSlabs,
        Formation::LayeredSandstone | Formation::Limestone | Formation::Gneiss => {
            RockArchetype::LayeredSandstone
        }
        Formation::RiverCobble | Formation::Jade => RockArchetype::RiverCobble,
        _ => RockArchetype::BlockyGranite,
    };
    let radius = recipe.diameter_m * 0.5;
    let half_height = recipe.height_m * 0.5;
    let dimensions = part_extent.unwrap_or(Vec3::new(radius, half_height, radius));
    let min_dim = dimensions.min_element();
    let seed = recipe.shape_seed.unwrap_or(recipe.seed);
    let mut config = RockForgeConfig::preset(morphology, radius, recipe.height_m, seed);
    config.subdivisions = recipe.subdivisions;
    config.voronoi.gap_m = min_dim * 0.025;
    if let Some(count) = recipe.fracture_count {
        config.voronoi.cell_count = usize::from(count);
    } else if let Some(width) = recipe.structure.column_width_m
        && recipe.formation == Formation::ColumnarBasalt
    {
        config.voronoi.cell_count =
            (recipe.diameter_m / width).powi(2).round().clamp(2.0, 64.0) as usize;
    }

    match recipe.formation {
        Formation::LayeredSandstone => {
            config.strata.ledge_protrusion = 0.19;
            config.roundness = 0.12;
        }
        Formation::Gneiss => {
            config.strata.hardness = 0.82;
            config.strata.ledge_protrusion = 0.095;
            config.roundness = 0.16;
        }
        Formation::BlockyGranite => {
            config.strata.ledge_protrusion = 0.009;
            config.strata.erosion_strength = 0.009;
            config.roundness = 0.09;
        }
        Formation::Shale => {
            config.strata.hardness = 0.44;
            config.strata.ledge_protrusion = 0.10;
            config.roundness = 0.035;
        }
        Formation::Limestone => {
            config.strata.hardness = 0.62;
            config.roundness = 0.28;
        }
        Formation::CrushedGravel => {
            config.roundness = 0.04;
            config.strata.ledge_protrusion = 0.006;
        }
        Formation::Jade => {
            config.strata.hardness = 0.92;
            config.strata.erosion_strength = 0.005;
            config.roundness = 0.42;
            config.response_card_id = ResponseCardId::Granite.as_u16();
        }
        _ => {}
    }

    config.roundness = recipe.roundness.unwrap_or(config.roundness);
    let ledge_limit = if matches!(
        recipe.formation,
        Formation::LayeredSandstone | Formation::Gneiss
    ) {
        0.28
    } else {
        0.14
    };
    config.strata.ledge_protrusion = config.strata.ledge_protrusion.min(ledge_limit * min_dim);
    config.strata.erosion_strength = config.strata.erosion_strength.min(0.12 * min_dim);

    // Normalize the clipping planes against the ellipsoid support function. In a thin
    // slab the horizontal planes still clip the full authored radius.
    let old_clip_scale = radius.min(recipe.height_m);
    let joints = Quat::from_rotation_y(recipe.structure.joint_azimuth_deg.to_radians())
        * Quat::from_rotation_z(recipe.structure.joint_dip_deg.to_radians());
    for plane in &mut config.cleavage_planes {
        plane.normal = joints * plane.normal;
        let support = (plane.normal * dimensions).length();
        let relative_cut = plane.distance / old_clip_scale;
        let cut = if morphology == RockArchetype::RiverCobble {
            mix(relative_cut, 0.97, config.roundness * 0.8)
        } else {
            relative_cut
        };
        plane.distance = cut * support;
        plane.roughness *= min_dim.min(1.0);
    }
    config
}

fn cook_gravel_patch(recipe: &RockRecipe) -> Result<Vec<FracturedRockPiece>, RockError> {
    let seed = recipe.shape_seed.unwrap_or(recipe.seed);
    let mut rng = SeedTreeRng::from_seed(splitmix64(seed));
    let count = usize::from(recipe.fracture_count.unwrap_or(16));
    let patch_radius = recipe.diameter_m * 0.5;
    let chip_diameter = (recipe.diameter_m * 0.09).clamp(0.02, 0.18);
    let mut pieces = Vec::with_capacity(count);
    for index in 0..count {
        let angle = rng.range_f32(0.0, TAU);
        let distance = (patch_radius - chip_diameter * 0.5).max(0.0) * rng.next_f32().sqrt();
        let mut chip_recipe = recipe.clone();
        chip_recipe.seed = splitmix64(seed ^ index as u64);
        chip_recipe.shape_seed = None;
        chip_recipe.output = RockOutput::SingleStone;
        chip_recipe.silhouette = RockSilhouette::Natural;
        chip_recipe.diameter_m = (chip_diameter * rng.range_f32(0.50, 1.0)).max(0.02);
        chip_recipe.height_m = (chip_recipe.diameter_m * rng.range_f32(0.42, 0.76)).max(0.01);
        chip_recipe.subdivisions = recipe.subdivisions.min(6);
        let offset = Vec3::new(
            distance * angle.cos(),
            0.2 * chip_recipe.height_m,
            distance * angle.sin(),
        );
        chip_recipe.geology_origin_m =
            (Vec3::from_array(recipe.geology_origin_m) + offset).to_array();

        let mut chip = cook_rock_recipe(&chip_recipe)?
            .pop()
            .ok_or(RockError::NonRadialSurface)?;
        chip.cell_index = index;
        chip.world_offset = offset;
        pieces.push(chip);
    }
    Ok(pieces)
}

/// The shared world-space bedding field used by terrain, outcrops and loose meshes.
#[derive(Clone, Copy, Debug)]
pub struct RockBedding {
    geology_origin: Vec3,
    bedding_normal: Vec3,
    inverse_spacing: f32,
    fold_cycles: f32,
    fault_cycles: f32,
    fault_normal: Vec2,
}

pub(super) struct RecipeField {
    bedding: RockBedding,
    pub(super) envelope: RockEnvelope,
    pub(super) body_frame: Quat,
    pub(super) part: Option<SilhouettePart>,
    soluble: f32,
    noise_offset: Vec3,
    layers: Vec<WeatherLayer>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RockEnvelope {
    Rounded,
    Columnar,
    Bedded,
    Jointed,
}

struct WeatherLayer {
    kind: RockWeatheringKind,
    direction: Vec3,
    intensity: f32,
    scale_m: f32,
    height_range_m: Option<[f32; 2]>,
}

#[derive(Default)]
pub(super) struct WeatherSample {
    pub(super) removal_m: f32,
    pub(super) erosion: f32,
    pub(super) patina: f32,
    pub(super) moisture: f32,
    pub(super) deposition: f32,
    pub(super) coatings: [f32; 3],
}

impl RockBedding {
    pub fn from_recipe(recipe: &RockRecipe) -> Self {
        let dip_dir = (recipe.bedding_strike_deg + 90.0).to_radians();
        let dip = recipe.bedding_dip_deg.to_radians();
        let bedding_normal = Vec3::new(
            dip.sin() * dip_dir.cos(),
            dip.cos(),
            dip.sin() * dip_dir.sin(),
        );

        let spacing = recipe.strata_spacing_m.unwrap_or(match recipe.formation {
            RockFormation::ColumnarBasalt => 0.83,
            RockFormation::SlateSlabs => 0.18,
            RockFormation::BlockyGranite => 0.91,
            RockFormation::LayeredSandstone => 0.24,
            RockFormation::RiverCobble => 0.67,
            RockFormation::Shale => 0.08,
            RockFormation::Gneiss => 0.19,
            RockFormation::Limestone => 0.30,
            _ => 0.42,
        });
        Self {
            geology_origin: Vec3::from_array(recipe.geology_origin_m),
            bedding_normal,
            inverse_spacing: spacing.recip(),
            fold_cycles: recipe.structure.fold_amplitude_m.map_or(
                if recipe.formation == RockFormation::Gneiss {
                    0.8
                } else {
                    0.0
                },
                |m| m / spacing,
            ),
            fault_cycles: recipe.structure.fault_throw_m / spacing,
            fault_normal: Vec2::new(dip_dir.cos(), dip_dir.sin()),
        }
    }

    /// Coherent bed height in metres, shared with the MatSynth close-up field.
    pub fn structural_height_m(&self, local_position: Vec3) -> f32 {
        let p = local_position + self.geology_origin;
        let fold_phase = p.x * 0.92 + p.z * 1.25 + (p.z * 0.68 - p.x * 0.53).sin() * 0.62;
        p.dot(self.bedding_normal) + fold_phase.sin() * (self.fold_cycles / self.inverse_spacing)
    }

    /// Sample local coordinates. Zero denotes a weak band and one denotes a resistant band.
    pub fn sample(&self, local_position: Vec3) -> f32 {
        let p = local_position + self.geology_origin;
        let fold = self.fold_cycles * (p.x * 2.3 + p.z * 1.4).sin();
        let fault = self.fault_cycles * ramp(-0.08, 0.08, p.xz().dot(self.fault_normal));
        let phase =
            p.dot(self.bedding_normal) * self.inverse_spacing + 0.15 * noise3(p * 2.4) + fold
                - fault;
        0.5 + 0.5 * (phase.rem_euclid(1.0) * TAU).sin()
    }
}

impl RecipeField {
    fn new(recipe: &RockRecipe) -> Self {
        let seed = recipe.weathering_seed.unwrap_or(recipe.seed);
        let mut rng = SeedTreeRng::from_seed(splitmix64(seed ^ 0x5745_4154_4845_52));
        let envelope = match recipe.formation {
            RockFormation::ColumnarBasalt => RockEnvelope::Columnar,
            RockFormation::LayeredSandstone | RockFormation::Gneiss => RockEnvelope::Bedded,
            RockFormation::BlockyGranite => RockEnvelope::Jointed,
            _ => RockEnvelope::Rounded,
        };
        let azimuth = Quat::from_rotation_y(recipe.structure.joint_azimuth_deg.to_radians());
        let body_frame = if envelope == RockEnvelope::Columnar {
            azimuth
                * Quat::from_rotation_z(recipe.structure.column_tilt_deg.to_radians())
                * azimuth.inverse()
        } else {
            Quat::IDENTITY
        };
        Self {
            bedding: RockBedding::from_recipe(recipe),
            envelope,
            body_frame,
            part: None,
            soluble: if recipe.formation == RockFormation::Limestone {
                1.0
            } else {
                0.08
            },
            noise_offset: Vec3::new(rng.next_f32(), rng.next_f32(), rng.next_f32()) * 97.0,
            layers: recipe
                .weathering
                .iter()
                .map(|layer| {
                    let azimuth = layer.azimuth_deg.to_radians();
                    let elevation = layer.elevation_deg.to_radians();
                    WeatherLayer {
                        kind: layer.kind,
                        direction: Vec3::new(
                            elevation.cos() * azimuth.cos(),
                            elevation.sin(),
                            elevation.cos() * azimuth.sin(),
                        ),
                        intensity: layer.intensity,
                        scale_m: layer.feature_scale_m,
                        height_range_m: layer.height_range_m,
                    }
                })
                .collect(),
        }
    }

    pub(super) fn bedding(&self, p: Vec3) -> f32 {
        self.bedding.sample(p)
    }

    pub(super) fn weather(
        &self,
        p: Vec3,
        radii: Vec3,
        ridge: f32,
        hardness: f32,
        crevice: f32,
    ) -> WeatherSample {
        use RockWeatheringKind::*;

        let radial = (p / radii).normalize_or_zero();
        let size = radii.min_element();
        let mut state = WeatherSample::default();
        let mut peak_severity = 0.0_f32;
        for (index, layer) in self.layers.iter().enumerate() {
            if layer.intensity == 0.0 {
                continue;
            }
            let region = layer.height_range_m.map_or(1.0, |[lo, hi]| {
                let fade = (layer.scale_m * 0.20).min(size * 0.25);
                ramp(lo - fade, lo, p.y) * (1.0 - ramp(hi, hi + fade, p.y))
            });
            let facing = radial.dot(layer.direction);
            // Keep the lower range suitable for fine edits. At high intensity, coarse
            // weathering also reaches the interior of thin slabs instead of stopping
            // at a small fraction of their thickness.
            let severe = ramp(0.42, 1.0, layer.intensity);
            peak_severity = peak_severity.max(severe * region);
            let windward = mix(ramp(-0.1, 0.9, facing), ramp(-0.26, 0.77, facing), severe);
            let wear_scale = mix(
                layer.scale_m.min(size),
                layer.scale_m.clamp(size * 0.76, size * 2.1),
                severe,
            );
            let wear_depth = wear_scale * 0.28 * (1.0 + 1.25 * severe);
            let patch = 0.5
                + 0.5
                    * noise3(
                        p / layer.scale_m + self.noise_offset + Vec3::splat(index as f32 * 9.3),
                    );
            let amount = region * layer.intensity;
            // Re-evaluate the surface treatments in order. Earlier wetting can promote
            // dissolution and freeze-thaw, while fresh abrasion removes older deposits.
            let wet = (state.moisture + 0.35 * crevice).min(1.0);
            let removal = match layer.kind {
                WindAbrasion => amount * windward * (0.5 + 0.5 * ridge) * (0.25 + 0.75 * patch),
                RiverAbrasion => {
                    state.moisture += (0.50 + 0.22 * severe) * amount;
                    amount * (0.3 + 0.7 * windward) * (0.36 + 0.64 * ridge)
                }
                Hydraulic => {
                    state.moisture += 0.65 * amount * patch;
                    state.deposition += 0.24 * amount * (1.0 - windward) * patch;
                    amount * windward * (1.0 - hardness) * ramp(0.22 - 0.15 * severe, 0.9, patch)
                }
                FreezeThaw => {
                    state.deposition += 0.25 * amount * crevice * (1.0 - radial.y.abs());
                    // Fine feature sizes set the spacing of chips. Severe cycles
                    // still open exposed fissures and wet the newly broken edges.
                    let spall = ramp(0.32, 0.70, patch)
                        * (0.45 + 0.55 * windward)
                        * (0.38 + 0.40 * crevice + 0.22 * ridge);
                    state.moisture += 0.64 * severe * amount * spall;
                    let mild = (0.2 + 0.8 * wet) * (0.20 + 0.80 * crevice) * patch;
                    amount * (mild + 0.95 * spall * severe)
                }
                Dissolution => {
                    amount
                        * self.soluble
                        * (0.18 + 0.82 * wet + 0.33 * severe)
                        * (0.3 + 0.7 * crevice)
                        * patch
                }
                Salt => {
                    let coverage = amount * (1.0 - wet) * patch * (1.0 + 1.35 * severe);
                    state.coatings[2] += coverage;
                    state.deposition += 0.38 * coverage;
                    (0.30 + 0.35 * severe)
                        * amount
                        * (1.0 - wet)
                        * ramp(0.68 - 0.22 * severe, 1.0, patch)
                }
                Oxidation => {
                    let coverage = amount * patch * (0.45 + 0.55 * wet) * (1.0 + 1.45 * severe);
                    state.coatings[0] += coverage;
                    state.patina += 0.30 * coverage;
                    0.0
                }
                Lichen => {
                    let coverage = amount
                        * ramp(0.18, 0.82, patch)
                        * (0.40 + 0.6 * wet)
                        * (1.0 + 1.55 * severe);
                    state.coatings[1] += coverage;
                    state.deposition += 0.33 * coverage;
                    state.patina += 0.15 * amount * patch;
                    0.0
                }
            };
            state.removal_m += wear_depth * removal;
            let stripping = removal.clamp(0.0, 1.0);
            state.patina *= 1.0 - 0.5 * stripping;
            state.coatings = state
                .coatings
                .map(|value| (value * (1.0 - stripping)).min(1.0));
        }
        // Preserve solid cores and a valid radial bracket for the mesh extraction.
        state.removal_m = state.removal_m.min(size * mix(0.28, 0.45, peak_severity));
        state.erosion = (state.removal_m / (size * 0.28)).min(1.0);
        state
    }
}

fn cook_crystal(recipe: &RockRecipe, field: &RecipeField, response_card_id: u16) -> RockForgeMesh {
    let cut = recipe.output == RockOutput::CutGem;
    let crown = recipe.structure.crown_fraction;
    let cut_levels = [
        (-0.5, 0.06),
        (0.44 - crown, 1.0),
        (0.56 - crown, 1.0),
        (0.5, 0.56),
    ];
    let (default_segments, levels): (usize, &[(f32, f32)]) = if cut {
        (16, &cut_levels)
    } else {
        match recipe.formation {
            RockFormation::Ruby => (6, &[(-0.5, 0.48), (-0.28, 0.90), (0.27, 1.0), (0.5, 0.50)]),
            RockFormation::Emerald => (6, &[(-0.5, 0.88), (-0.4, 1.0), (0.42, 0.94), (0.5, 0.74)]),
            RockFormation::Diamond => (4, &[(-0.5, 0.08), (0.0, 1.0), (0.5, 0.08)]),
            RockFormation::Quartz => (6, &[(-0.5, 0.85), (-0.40, 1.0), (0.23, 1.0), (0.50, 0.035)]),
            RockFormation::Ice => (7, &[(-0.5, 0.65), (-0.33, 1.0), (0.22, 0.76), (0.5, 0.17)]),
            _ => (8, &[(-0.5, 0.55), (-0.26, 1.0), (0.23, 0.94), (0.5, 0.36)]),
        }
    };
    let segments = recipe
        .structure
        .facet_count
        .map_or(default_segments, usize::from);
    let radius = recipe.diameter_m * 0.5;
    let radii = Vec3::new(radius, recipe.height_m * 0.5, radius);
    let seed = recipe.shape_seed.unwrap_or(recipe.seed);
    let mut rng = SeedTreeRng::from_seed(splitmix64(seed ^ 0x4641_4345_5453));
    let yaw = rng.range_f32(0.0, TAU);
    let mut points = Vec::with_capacity(segments * levels.len());
    let mut samples = Vec::with_capacity(points.capacity());
    let sectors: Vec<_> = (0..segments).map(|_| rng.range_f32(0.88, 1.0)).collect();
    for &(height, width) in levels {
        for (sector, &spread) in sectors.iter().enumerate() {
            let angle = yaw + (sector as f32 / segments as f32) * TAU;
            let spread = if cut { 1.0 } else { spread };
            let raw = Vec3::new(
                angle.cos() * radius * width * spread,
                height * recipe.height_m,
                angle.sin() * radius * width * spread,
            );
            let weather = field.weather(raw, radii, 0.8, 0.86, 0.12);
            let radial = (raw / radii).normalize_or_zero();
            points.push(raw - radial * weather.removal_m);
            samples.push(weather);
        }
    }

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    // Coincident positions intentionally carry independent normals at hard facet edges.
    let mut triangle = |ids: [usize; 3]| {
        let [a, b, c] = ids.map(|id| points[id]);
        let normal = (b - a).cross(c - a).normalize_or(Vec3::Y);
        for id in ids {
            let p = points[id];
            let weather = &samples[id];
            let strata = field.bedding(p);
            indices.push(vertices.len() as u32);
            vertices.push(RockForgeVertex {
                position: p,
                normal,
                mineral: (0.35 + strata * 0.4 + weather.patina).clamp(0.0, 1.0),
                deposition: weather.deposition.clamp(0.0, 1.0),
                crevice_ao: 1.0,
                fracture_age: weather.erosion,
                moisture: weather.moisture.clamp(0.0, 1.0),
                strata,
                erosion: weather.erosion,
                coatings: weather.coatings,
            });
        }
    };
    for ring in 0..levels.len() - 1 {
        for i in 0..segments {
            let next = (i + 1) % segments;
            let a = ring * segments + i;
            let b = ring * segments + next;
            let c = (ring + 1) * segments + next;
            let d = (ring + 1) * segments + i;
            triangle([a, d, b]);
            triangle([b, d, c]);
        }
    }
    let top = (levels.len() - 1) * segments;
    for i in 1..segments - 1 {
        triangle([0, i, i + 1]);
        triangle([top, top + i + 1, top + i]);
    }

    RockForgeMesh {
        centroid: points.iter().copied().sum::<Vec3>() / points.len() as f32,
        bounds_radius_m: points.iter().map(|p| p.length()).fold(0.0, f32::max),
        vertices,
        indices,
        response_card_id,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use foreplay_ir::rock_recipe::RockWeathering;

    use super::*;

    fn assert_closed(mesh: &RockForgeMesh) {
        // Weld only the positions. Optical facets keep their independent corner normals.
        let mut edges = BTreeMap::new();
        let positions: Vec<_> = mesh
            .vertices
            .iter()
            .map(|vertex| {
                assert!(vertex.position.is_finite());
                assert!((vertex.normal.length() - 1.0).abs() < 1e-3);
                assert!((0.0..=1.0).contains(&vertex.strata));
                assert!((0.0..=1.0).contains(&vertex.erosion));
                vertex.position.to_array().map(f32::to_bits)
            })
            .collect();
        for indices in mesh.indices.chunks_exact(3) {
            let [a, b, c] =
                [indices[0], indices[1], indices[2]].map(|id| mesh.vertices[id as usize].position);
            assert!((b - a).cross(c - a).length_squared() > 0.0);
            for (a, b) in [
                (indices[0], indices[1]),
                (indices[1], indices[2]),
                (indices[2], indices[0]),
            ] {
                let a = positions[a as usize];
                let b = positions[b as usize];
                let (edge, sign) = if a < b { ((a, b), 1) } else { ((b, a), -1) };
                let counts = edges.entry(edge).or_insert((0, 0));
                counts.0 += 1;
                counts.1 += sign;
            }
        }
        assert!(
            edges
                .values()
                .all(|&(uses, orientation)| uses == 2 && orientation == 0)
        );
    }

    #[test]
    fn rock_forge_recipes_emit_closed_meshes_across_all_formations() {
        for &formation in RockFormation::ALL {
            let recipe = RockRecipe {
                subdivisions: 6,
                ..RockRecipe::preset(formation, 2.4, 1.4, 5)
            };
            let pieces = cook_rock_recipe(&recipe).unwrap();
            assert_eq!(pieces.len(), 1, "{formation:?}");
            assert_eq!(pieces[0].world_offset, Vec3::ZERO);
            assert_closed(&pieces[0].mesh);
            let profile = pieces[0]
                .mesh
                .vertices
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, |max, v| max.max(v.position.x));
            assert!(profile > 0.25, "{formation:?}");
        }

        let gem = RockRecipe {
            output: RockOutput::CutGem,
            ..RockRecipe::preset(RockFormation::Diamond, 0.025, 0.014, 81)
        };
        assert_closed(&cook_rock_recipe(&gem).unwrap()[0].mesh);
        let slab = RockRecipe::preset(RockFormation::SlateSlabs, 10.0, 0.02, 17);
        assert_closed(&cook_rock_recipe(&slab).unwrap()[0].mesh);
    }

    #[test]
    fn rock_forge_outcrop_caps_are_broader_than_rounded_cobbles() {
        let sample = |formation| {
            let recipe = RockRecipe::preset(formation, 1.45, 1.05, 42);
            let pieces = cook_rock_recipe(&recipe).unwrap();
            let vertices = &pieces[0].mesh.vertices;
            vertices.iter().filter(|v| v.normal.y > 0.985).count() as f32 / vertices.len() as f32
        };
        let rounded = sample(RockFormation::RiverCobble);
        for formation in [
            RockFormation::LayeredSandstone,
            RockFormation::Gneiss,
            RockFormation::BlockyGranite,
        ] {
            let cap_coverage = sample(formation);
            assert!(
                cap_coverage > rounded * 2.5,
                "{formation:?} has {cap_coverage:.3} cap fraction versus cobble {rounded:.3}",
            );
        }
    }

    #[test]
    fn rock_forge_reference_forms_vary_with_seed_and_keep_coherent_bedding() {
        for &silhouette in RockSilhouette::ALL.iter().skip(1) {
            let mut recipe = RockRecipe {
                subdivisions: 6,
                ..RockRecipe::silhouette_preset(silhouette, 42)
            };
            let first = cook_rock_recipe(&recipe).unwrap();
            assert_eq!(first, cook_rock_recipe(&recipe).unwrap());
            let field = RockBedding::from_recipe(&recipe);
            for (index, part) in first.iter().enumerate() {
                assert_eq!(part.cell_index, index);
                assert_closed(&part.mesh);
                for v in &part.mesh.vertices {
                    assert!((field.sample(v.position + part.world_offset) - v.strata).abs() < 1e-4);
                }
            }
            recipe.seed = 209;
            let next = cook_rock_recipe(&recipe).unwrap();
            assert_ne!(
                first[0].mesh.vertices[0].position,
                next[0].mesh.vertices[0].position
            );

            let bounds = |pieces: &[FracturedRockPiece]| {
                let mut min = Vec3::splat(f32::INFINITY);
                let mut max = Vec3::splat(f32::NEG_INFINITY);
                for piece in pieces {
                    for vertex in &piece.mesh.vertices {
                        let p = vertex.position + piece.world_offset;
                        min = min.min(p);
                        max = max.max(p);
                    }
                }
                max - min
            };
            let extent = bounds(&first);
            match silhouette {
                RockSilhouette::LayeredStack => assert!(first.len() >= 4 && extent.y < extent.x),
                RockSilhouette::UprightShard => {
                    assert!(first.len() > 1 && extent.y > 1.6 * extent.x)
                }
                RockSilhouette::FlatCobble => assert!(extent.y < 0.65 * extent.x),
                RockSilhouette::CliffKit => assert_eq!(first.len(), 6),
                _ => {}
            }
        }
    }

    #[test]
    fn rock_forge_thin_beds_distribute_cap_triangles_across_the_full_width() {
        let recipe = RockRecipe::silhouette_preset(RockSilhouette::LayeredStack, 42);
        let parts = silhouette_parts(&recipe);
        let pieces = cook_rock_recipe(&recipe).unwrap();
        let indices_per_face = 6 * usize::from(recipe.subdivisions).pow(2);
        let cap_face = CUBE_PROJECTION_AXES
            .iter()
            .position(|(normal, _, _)| *normal == Vec3::Y)
            .unwrap();
        let face = cap_face * indices_per_face;
        let cap_x = pieces[0].mesh.indices[face..face + indices_per_face]
            .iter()
            .map(|&index| {
                parts[0]
                    .projection_lookup(pieces[0].mesh.vertices[index as usize].position)
                    .x
            });
        let (min, max) = cap_x.fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), x| {
            (lo.min(x), hi.max(x))
        });
        assert!(
            max - min > 1.0,
            "only {min:.2} to {max:.2} of the bed width was sampled"
        );
    }

    #[test]
    fn rock_forge_broken_talus_spreads_at_the_foot_and_keeps_a_peak() {
        let recipe = RockRecipe::silhouette_preset(RockSilhouette::TalusOutcrop, 42);
        let pieces = cook_rock_recipe(&recipe).unwrap();
        let width_at = |minimum: f32, maximum: f32| {
            let (left, right) = pieces
                .iter()
                .flat_map(|piece| {
                    piece
                        .mesh
                        .vertices
                        .iter()
                        .map(|v| v.position + piece.world_offset)
                })
                .filter(|p| (minimum..=maximum).contains(&p.y))
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(left, right), p| {
                    (left.min(p.x), right.max(p.x))
                });
            right - left
        };
        let toe = width_at(-0.60 * recipe.height_m, -0.25 * recipe.height_m);
        let peak = width_at(0.32 * recipe.height_m, 0.62 * recipe.height_m);
        assert!(peak.is_finite() && peak > 0.05);
        assert!(toe > peak * 1.8, "toe span {toe}, peak span {peak}");
    }

    #[test]
    fn rock_forge_arch_preserves_the_opening_across_lods() {
        for (shape, opening_y, cap_y) in [
            (RockSilhouette::LayeredArch, -0.23, 0.28),
            (RockSilhouette::RockWindow, 0.04, 0.37),
        ] {
            let recipe = RockRecipe::silhouette_preset(shape, 42);
            let levels = cook_rock_lods(&recipe, &[6], 1.0).unwrap();
            assert_eq!(levels.len(), 2);
            for level in levels {
                // Project each triangle into the arch's front plane. A point inside any projected
                // triangle indicates that a ray through that point would hit rock.
                let intersects = |point: Vec2| {
                    level.pieces.iter().any(|piece| {
                        piece.mesh.indices.chunks_exact(3).any(|triangle| {
                            let [a, b, c] = [triangle[0], triangle[1], triangle[2]].map(|index| {
                                (piece.mesh.vertices[index as usize].position + piece.world_offset)
                                    .truncate()
                            });
                            let area = (b - a).perp_dot(c - a);
                            if area.abs() < 1e-10 {
                                return false;
                            }
                            let u = (point - a).perp_dot(c - a) / area;
                            let v = (b - a).perp_dot(point - a) / area;
                            u >= 0.0 && v >= 0.0 && u + v <= 1.0
                        })
                    })
                };
                assert!(!intersects(Vec2::new(0.0, opening_y * recipe.height_m)));
                assert!(intersects(Vec2::new(0.0, cap_y * recipe.height_m)));
            }
        }
    }

    #[test]
    fn rock_forge_full_weathering_reaches_beyond_subtle_edge_wear() {
        let mut recipe = RockRecipe::silhouette_preset(RockSilhouette::TalusOutcrop, 482);
        recipe.subdivisions = 8;
        let fresh = cook_rock_recipe(&recipe).unwrap();
        recipe.weathering.push(RockWeathering {
            intensity: 0.5,
            feature_scale_m: 2.53,
            azimuth_deg: 35.0,
            elevation_deg: 15.0,
            ..RockWeathering::default()
        });
        let mid = cook_rock_recipe(&recipe).unwrap();
        recipe.weathering[0].intensity = 1.0;
        let severe = cook_rock_recipe(&recipe).unwrap();
        let change = |pieces: &[FracturedRockPiece]| {
            fresh
                .iter()
                .zip(pieces)
                .flat_map(|(start, end)| {
                    assert_eq!(start.mesh.indices, end.mesh.indices);
                    start
                        .mesh
                        .vertices
                        .iter()
                        .zip(&end.mesh.vertices)
                        .map(|(a, b)| a.position.distance(b.position))
                })
                .fold(0.0_f32, f32::max)
        };
        let halfway = change(&mid);
        let full = change(&severe);
        assert!(
            full > 0.16 && full > halfway * 2.7,
            "half {halfway:.3}m, full {full:.3}m"
        );
    }

    #[test]
    fn rock_forge_fine_freeze_thaw_can_chip_upper_shelves() {
        let recipe = RockRecipe {
            silhouette: RockSilhouette::LayeredStack,
            weathering: vec![RockWeathering {
                kind: RockWeatheringKind::FreezeThaw,
                intensity: 1.0,
                feature_scale_m: 0.106,
                elevation_deg: 90.0,
                height_range_m: Some([0.0212, 0.265]),
                ..RockWeathering::default()
            }],
            ..RockRecipe::preset(RockFormation::LayeredSandstone, 2.65, 0.53, 53)
        };
        let field = RecipeField::new(&recipe);
        let radii = Vec3::new(1.0, 0.08, 0.8);
        let sample = |x, y| field.weather(Vec3::new(x, y, 0.31), radii, 0.38, 0.64, 0.18);
        let top = (0..24).map(|i| sample(i as f32 * 0.045 - 0.52, 0.16));
        assert!(top.clone().any(|weather| weather.removal_m > 0.014));
        assert!(top.clone().any(|weather| weather.moisture > 0.13));
        for i in 0..24 {
            let underside = sample(i as f32 * 0.045 - 0.52, -0.16);
            assert_eq!(underside.removal_m, 0.0);
            assert_eq!(underside.moisture, 0.0);
        }
    }

    #[test]
    fn rock_forge_weathering_moves_with_source_direction_and_preserves_finish_edits() {
        let mut recipe = RockRecipe {
            subdivisions: 6,
            weathering: vec![RockWeathering {
                intensity: 1.0,
                feature_scale_m: 0.6,
                ..RockWeathering::default()
            }],
            ..RockRecipe::default()
        };
        let east = cook_rock_recipe(&recipe).unwrap();
        assert_eq!(east, cook_rock_recipe(&recipe).unwrap());

        // Finish edits do not change the vertex buffer or any geological masks.
        recipe.finish.polish = 0.8;
        assert_eq!(east, cook_rock_recipe(&recipe).unwrap());

        recipe.weathering[0].azimuth_deg += 180.0;
        let west = cook_rock_recipe(&recipe).unwrap();
        let exposure = |mesh: &RockForgeMesh| {
            mesh.vertices
                .iter()
                .map(|vertex| vertex.position.x.signum() * vertex.erosion)
                .sum::<f32>()
        };
        assert!(exposure(&east[0].mesh) > 1.0);
        assert!(exposure(&west[0].mesh) < -1.0);
    }

    #[test]
    fn rock_forge_bedding_is_continuous_across_adjacent_origins() {
        let mut recipe = RockRecipe::preset(RockFormation::Gneiss, 4.0, 3.0, 18);
        let field = RockBedding::from_recipe(&recipe);
        let offset = Vec3::new(4.0, 1.0, -8.0);
        recipe.geology_origin_m = offset.to_array();
        recipe.seed += 1;
        let adjacent = RockBedding::from_recipe(&recipe);
        assert_eq!(
            field.sample(offset + Vec3::new(2.0, 0.5, 1.0)),
            adjacent.sample(Vec3::new(2.0, 0.5, 1.0))
        );
    }

    #[test]
    fn rock_forge_fracture_and_gravel_have_stable_ids_and_local_origins() {
        let mut recipe = RockRecipe {
            output: RockOutput::FractureKit,
            fracture_count: Some(9),
            subdivisions: 6,
            ..RockRecipe::preset(RockFormation::ColumnarBasalt, 1.8, 3.4, 10)
        };
        let pieces = cook_rock_recipe(&recipe).unwrap();
        assert!(pieces.len() >= 7);
        assert!(
            pieces
                .windows(2)
                .all(|pair| pair[0].cell_index < pair[1].cell_index)
        );
        assert!(
            pieces
                .iter()
                .all(|piece| piece.world_offset.length_squared() > 0.0)
        );
        for piece in &pieces {
            assert_closed(&piece.mesh);
        }

        recipe.formation = RockFormation::CrushedGravel;
        recipe.output = RockOutput::GravelPatch;
        let chips = cook_rock_recipe(&recipe).unwrap();
        assert_eq!(chips.len(), 9);
        assert_eq!(chips, cook_rock_recipe(&recipe).unwrap());
        assert!(chips.iter().all(|piece| piece.mesh.bounds_radius_m < 0.25));
    }

    #[test]
    fn rock_forge_lods_measure_the_same_pieces_and_preserve_fixed_facets() {
        let mut recipe = RockRecipe {
            output: RockOutput::FractureKit,
            fracture_count: Some(4),
            subdivisions: 12,
            ..RockRecipe::preset(RockFormation::ColumnarBasalt, 1.5, 3.0, 23)
        };
        recipe.structure.column_tilt_deg = 18.0;
        let levels = cook_rock_lods(&recipe, &[6, 2], 5.0).unwrap();
        assert_eq!(levels.len(), 3);
        for (fine, coarse) in levels[0].pieces.iter().zip(&levels[1].pieces) {
            assert_eq!(
                (fine.cell_index, fine.world_offset),
                (coarse.cell_index, coarse.world_offset)
            );
            assert!(coarse.mesh.indices.len() < fine.mesh.indices.len());
            assert_closed(&coarse.mesh);
        }
        assert!(levels[1].sampled_radial_error_m > 0.0);
        assert_eq!(cook_rock_lods(&recipe, &[6, 2], 0.0).unwrap().len(), 1);

        recipe.formation = RockFormation::Diamond;
        recipe.output = RockOutput::CutGem;
        assert_eq!(cook_rock_lods(&recipe, &[6, 2], 5.0).unwrap().len(), 1);
    }
}
