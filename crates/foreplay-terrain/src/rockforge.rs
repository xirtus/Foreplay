// SPDX-License-Identifier: MPL-2.0
//! RockForge terrain and volumetric passage cooks.

use std::collections::BTreeSet;

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_core::{
    causal_field::ResponseCardId,
    rock_forge::{
        FracturedRockPiece, HeightDelta, RockBedding, RockForgeMesh, RockForgeVertex,
        cook_rock_recipe,
    },
    sdf_caves::{CaveChunkScheduler, SdfChunkMesh, SdfField, extract_surface_nets_shell},
    seed_tree_pcg::{SeedTreeRng, splitmix64},
};
use foreplay_ir::{
    road::RoadTerrain,
    rock_recipe::{RockFormation, RockOutput, RockPassageSpec, RockRecipe, RockWeatheringKind},
    terrain_recipe::{TerrainFeature, TerrainRecipe},
};

use crate::{
    HeightField, TerrainError,
    cliffs::{CliffSkirtConfig, CliffSkirtMesh, extract_cliff_skirts_with_hardness},
    terrain_recipe::{TerrainRecipeCook, cook_terrain_recipe_with_residual},
};

mod bound_cave;
mod cave_groups;
pub use bound_cave::{
    carve_bound_terrain_surface, carve_bound_terrain_tiles, cave_tile_group, preview_bound_cave,
    preview_bound_cave_on_roads, roads_permit_cave_opening, terrain_permits_cave_opening,
};
pub use cave_groups::{BoundCaveGroup, group_bound_caves};

#[derive(Debug)]
pub struct RockTerrainCook {
    pub recipe: TerrainRecipe,
    pub terrain: TerrainRecipeCook,
    pub cliff_skirts: Vec<CliffSkirtMesh>,
    pub geology: RockBedding,
}

/// Commit a mountain ridge or cliff break through the existing terrain cook,
/// then extract 3D skirt tiles using the same approved heights and geology.
pub fn cook_rock_terrain(
    source: &RoadTerrain,
    terrain: &TerrainRecipe,
    id: String,
    path: Vec<[f32; 3]>,
    recipe: &RockRecipe,
    cliff: &CliffSkirtConfig,
) -> Result<RockTerrainCook, TerrainError> {
    cook_rock_terrain_with_residual(source, terrain, id, path, recipe, cliff, None)
}

pub fn cook_rock_terrain_with_residual(
    source: &RoadTerrain,
    terrain: &TerrainRecipe,
    id: String,
    path: Vec<[f32; 3]>,
    recipe: &RockRecipe,
    cliff: &CliffSkirtConfig,
    residual_m: Option<&[f32]>,
) -> Result<RockTerrainCook, TerrainError> {
    recipe.validate().map_err(TerrainError::InvalidParameter)?;
    let geology = RockBedding::from_recipe(recipe);
    let mut authored = terrain.clone();
    authored.features.push(match recipe.output {
        RockOutput::Mountain => TerrainFeature::Ridge {
            id,
            points_m: path,
            half_width_m: recipe.diameter_m * 0.5,
            height_m: recipe.height_m,
        },
        RockOutput::Cliff => TerrainFeature::RockBreak {
            id,
            points_m: path,
            half_width_m: recipe.diameter_m * 0.5,
            height_m: recipe.height_m,
        },
        _ => {
            return Err(TerrainError::InvalidParameter(
                "rock terrain requires a mountain or cliff recipe".into(),
            ));
        }
    });
    let terrain = cook_terrain_recipe_with_residual(source, &authored, residual_m)?;
    let heights = HeightField::from_data(
        terrain.terrain.width,
        terrain.terrain.height,
        Vec2::from_array(terrain.terrain.origin_xz_m),
        terrain.terrain.cell_size_m,
        terrain.terrain.heights_m.clone(),
    )?;
    let cliff_skirts = extract_cliff_skirts_with_hardness(&heights, None, cliff, &|point| {
        0.15 + 0.80 * geology.sample(point)
    });
    Ok(RockTerrainCook {
        recipe: authored,
        terrain,
        cliff_skirts,
        geology,
    })
}

#[derive(Clone, Copy, Debug)]
pub struct RockGroundSample {
    pub position: Vec3,
    pub normal: Vec3,
}

#[derive(Clone, Copy, Debug)]
pub struct RockClusterSpec {
    pub id: u64,
    pub anchor_xz_m: Vec2,
    pub fragments: u8,
    pub embed_fraction: f32,
}

#[derive(Clone, Debug)]
pub struct ClusterRock {
    pub id: u64,
    pub recipe: RockRecipe,
    pub translation: Vec3,
    pub rotation: Quat,
}

#[derive(Clone, Debug, Default)]
pub struct RockCluster {
    pub stones: Vec<ClusterRock>,
    pub contact_skirts: Vec<HeightDelta>,
}

/// Derive a bounded anchor and sibling fragments. The caller supplies the
/// committed ground sample and an exclusion test for the full stone footprint.
pub fn plan_rock_cluster(
    recipe: &RockRecipe,
    spec: RockClusterSpec,
    ground: impl Fn(Vec2) -> Option<RockGroundSample>,
    permits: impl Fn(Vec3, f32) -> bool,
) -> Result<RockCluster, String> {
    recipe.validate()?;
    if !spec.anchor_xz_m.is_finite()
        || spec.fragments > 12
        || !(0.0..=0.70).contains(&spec.embed_fraction)
    {
        return Err("invalid RockForge cluster limits".into());
    }
    if !matches!(
        recipe.output,
        RockOutput::SingleStone | RockOutput::GravelPatch | RockOutput::FractureKit
    ) {
        return Err("RockForge cluster requires a loose stone or gravel recipe".into());
    }
    let radius = recipe.diameter_m * 0.5;
    let continuity = matches!(
        recipe.formation,
        RockFormation::LayeredSandstone
            | RockFormation::Shale
            | RockFormation::SlateSlabs
            | RockFormation::Gneiss
            | RockFormation::Limestone
            | RockFormation::ColumnarBasalt
    );
    let mut cluster = RockCluster::default();
    for member in 0..=spec.fragments {
        let id = splitmix64(spec.id ^ u64::from(member));
        let mut rng = SeedTreeRng::from_seed(splitmix64(recipe.seed ^ id));
        let (offset, size) = if member == 0 {
            (Vec2::ZERO, 1.0)
        } else {
            let angle = f32::from(member - 1) * std::f32::consts::TAU / f32::from(spec.fragments)
                + rng.range_f32(-0.21, 0.21);
            (
                Vec2::from_angle(angle) * radius * rng.range_f32(0.86, 1.22),
                rng.range_f32(0.20, 0.58),
            )
        };
        let Some(contact) = ground(spec.anchor_xz_m + offset).filter(|contact| {
            contact.position.is_finite()
                && contact.normal.is_finite()
                && contact.normal.y > 0.2
                && permits(contact.position, size * radius)
        }) else {
            if member == 0 {
                break;
            }
            continue;
        };
        let up = contact.normal.normalize_or(Vec3::Y);
        let mut placed = recipe.clone();
        placed.output = RockOutput::SingleStone;
        placed.seed = splitmix64(recipe.seed ^ id);
        placed.diameter_m = (placed.diameter_m * size).max(0.02);
        placed.height_m = (placed.height_m * size).max(0.01);
        let translation = contact.position + up * placed.height_m * (0.5 - spec.embed_fraction);
        // Keep the bedding in the shared world frame for formations with
        // continuous layers. Loose cobble and gravel conform to the support.
        let rotation = if continuity {
            Quat::IDENTITY
        } else {
            Quat::from_rotation_arc(Vec3::Y, up) * Quat::from_rotation_y(rng.range_f32(-3.14, 3.14))
        };
        placed.geology_origin_m =
            (Vec3::from_array(recipe.geology_origin_m) + translation).to_array();
        placed.validate()?;
        cluster.stones.push(ClusterRock {
            id,
            recipe: placed,
            translation,
            rotation,
        });
        if member == 0 && radius >= 0.35 && permits(contact.position, radius * 1.15) {
            cluster.contact_skirts.push(HeightDelta {
                x: contact.position.x,
                z: contact.position.z,
                radius_m: radius * 1.15,
                delta_y_m: radius * 0.12,
                skirt_roughness: 0.60,
                response_card_id: ResponseCardId::MuddyLoam.as_u16(),
            });
        }
    }
    Ok(cluster)
}

/// A swept path keeps both the controller and its camera clear. Waypoints are
/// floor positions. Positive wall expansion is optional for a natural cave.
#[derive(Debug)]
pub struct RockPassage {
    pub waypoints: Vec<Vec3>,
    pub half_width_m: f32,
    pub headroom_m: f32,
    /// Additional roof rise above the protected headroom at the route center.
    pub vault_rise_m: f32,
    pub flat_floor_allowance_m: f32,
}

impl From<&RockPassageSpec> for RockPassage {
    fn from(passage: &RockPassageSpec) -> Self {
        Self {
            waypoints: passage
                .waypoints_m
                .iter()
                .copied()
                .map(Vec3::from_array)
                .collect(),
            half_width_m: passage.half_width_m,
            headroom_m: passage.headroom_m,
            vault_rise_m: passage.vault_rise_m,
            flat_floor_allowance_m: passage.flat_floor_allowance_m,
        }
    }
}

#[derive(Debug)]
pub struct RockCaveField<F> {
    host: F,
    passages: Vec<RockPassage>,
    geology: RockBedding,
    weathering: f32,
    weather_scale_m: f32,
    weather_direction: Vec3,
    weather_altitude_m: Option<[f32; 2]>,
    weather_phase: f32,
    relief_m: f32,
    formation: RockFormation,
    joint_axis: Vec3,
    natural_passage: bool,
    face_detail_m: f32,
    rib_definition: f32,
    bed_pitch_m: f32,
    geology_origin: Vec3,
}

impl<F: SdfField> RockCaveField<F> {
    pub fn from_recipe(host: F, recipe: &RockRecipe) -> Result<Self, String> {
        Self::new(
            host,
            recipe.passages.iter().map(RockPassage::from).collect(),
            recipe,
        )
    }

    pub fn new(host: F, passages: Vec<RockPassage>, recipe: &RockRecipe) -> Result<Self, String> {
        if !matches!(recipe.output, RockOutput::Cave | RockOutput::Tunnel) {
            return Err("rock passage requires a cave or tunnel recipe".into());
        }
        if !(1..=16).contains(&passages.len())
            || passages.iter().any(|passage| {
                !(2..=64).contains(&passage.waypoints.len())
                    || !passage.waypoints.iter().all(|point| point.is_finite())
                    || !(0.10..=100.0).contains(&passage.half_width_m)
                    || !(0.10..=100.0).contains(&passage.headroom_m)
                    || !(0.0..=50.0).contains(&passage.vault_rise_m)
                    || !(0.0..=2.0).contains(&passage.flat_floor_allowance_m)
                    || passage.waypoints.windows(2).any(|pair| {
                        let delta = pair[1] - pair[0];
                        Vec2::new(delta.x, delta.z).length_squared() < 1e-4
                    })
            })
        {
            return Err("invalid bounded RockForge passage route or clearance".into());
        }
        let geology = RockBedding::from_recipe(recipe);
        let dissolution = recipe
            .weathering
            .iter()
            .find(|layer| layer.kind == RockWeatheringKind::Dissolution);
        let weathering = if recipe.output == RockOutput::Cave {
            dissolution.map_or(0.24, |layer| layer.intensity)
        } else {
            0.0
        };
        let (azimuth, elevation) = dissolution.map_or((0.42, 0.0), |layer| {
            (
                layer.azimuth_deg.to_radians(),
                layer.elevation_deg.to_radians(),
            )
        });
        let seed = recipe.weathering_seed.unwrap_or(recipe.seed);
        let (joint_z, joint_x) = recipe.structure.joint_azimuth_deg.to_radians().sin_cos();
        Ok(Self {
            host,
            passages,
            geology,
            weathering,
            weather_scale_m: dissolution.map_or(2.1, |layer| layer.feature_scale_m),
            weather_direction: Vec3::new(
                elevation.cos() * azimuth.cos(),
                elevation.sin(),
                elevation.cos() * azimuth.sin(),
            ),
            weather_altitude_m: dissolution.and_then(|layer| layer.height_range_m),
            weather_phase: (splitmix64(seed) >> 48) as f32 * (std::f32::consts::TAU / 65536.0),
            relief_m: recipe.structure.surface_relief_m.unwrap_or(0.0),
            formation: recipe.formation,
            joint_axis: Vec3::new(joint_x, 0.17, joint_z),
            natural_passage: recipe.structure.natural_passage,
            face_detail_m: recipe.structure.face_detail_m.unwrap_or_default(),
            rib_definition: recipe.structure.rib_definition.unwrap_or_default(),
            bed_pitch_m: recipe.strata_spacing_m.unwrap_or(0.32),
            geology_origin: Vec3::from_array(recipe.geology_origin_m),
        })
    }

    /// A negative result identifies protected route space before carving.
    pub fn clearance_distance(&self, point: Vec3) -> f32 {
        self.passage_distance(point, 0.0, 0.0, false)
    }

    fn passage_distance(
        &self,
        point: Vec3,
        expansion: f32,
        floor_recess: f32,
        vault: bool,
    ) -> f32 {
        let p = Vec2::new(point.x, point.z);
        let natural = vault && self.natural_passage;
        let recess = if natural {
            let frame = point.x * 0.66 + point.z * 1.04;
            let basin = (0.5 + 0.5 * (frame + self.weather_phase).sin()).powi(2);
            let cross_joint = 0.5 + 0.5 * (point.x * 1.37 - point.z * 1.60).cos();
            self.natural_recess_m() * (0.19 + 0.58 * basin + 0.23 * cross_joint)
        } else {
            0.0
        };
        let mut first = f32::INFINITY;
        let mut second = f32::INFINITY;
        let mut merge_height = 0.0;
        for passage in &self.passages {
            for segment in passage.waypoints.windows(2) {
                let [a, b] = [segment[0], segment[1]];
                let a_xz = Vec2::new(a.x, a.z);
                let along = Vec2::new(b.x, b.z) - a_xz;
                let t = ((p - a_xz).dot(along) / along.length_squared()).clamp(0.0, 1.0);
                let floor = a.y + t * (b.y - a.y);
                let offset = p - (a_xz + along * t);
                let lateral = offset.length();
                let original_width = passage.half_width_m + expansion;
                let mut width = original_width;
                let mut roof_recess = 0.0;
                if natural {
                    let height = ((point.y - floor) / passage.headroom_m).clamp(0.0, 1.0);
                    let side = along.perp_dot(offset) / (along.length() * lateral.max(0.01));
                    let tilt = (height * 2.5 + point.x * 0.87 + point.z * 0.72 + self.weather_phase).sin();
                    let undercut = (4.0 * height * (1.0 - height)).clamp(0.0, 1.0);
                    width += recess * (0.17 + undercut * (0.49 + 0.34 * side * tilt));
                    roof_recess = recess * (0.56 + 0.38 * side * tilt);
                }
                let below = floor - passage.flat_floor_allowance_m - floor_recess - point.y;
                let crown = if vault {
                    (1.0 - (lateral / width).powi(2)).max(0.0).sqrt() * passage.vault_rise_m
                } else {
                    0.0
                };
                let above = point.y - (floor + passage.headroom_m + expansion + roof_recess + crown);
                let distance = (lateral - width).max(below).max(above);
                if distance < first {
                    second = first;
                    first = distance;
                    merge_height = if natural { ((point.y - floor) * 3.0).clamp(0.0, 1.0) } else { 0.0 };
                } else {
                    second = second.min(distance);
                }
            }
        }
        if natural {
            // The nearest two sweeps produce a bounded fillet at junctions.
            // The authored tread stays fixed under the softened walls and vault.
            let blend = ((0.44 - (second - first)) / 0.44).max(0.0);
            first - 0.11 * blend * blend * merge_height
        } else {
            first
        }
    }

    /// Use one shared chunk grid for collision and visible surfaces.
    pub fn scheduler(voxel_size_m: f32, chunks_per_frame: usize) -> CaveChunkScheduler {
        CaveChunkScheduler::new([24; 3], voxel_size_m, chunks_per_frame).with_joined_boundaries()
    }
}

impl<F: SdfField> SdfField for RockCaveField<F> {
    fn sample(&self, point: Vec3) -> f32 {
        self.host.sample(point).max(-self.void_distance(point))
    }
}

impl<F: SdfField> RockCaveField<F> {
    fn weathering_amplitude(&self) -> f32 {
        let upper = ((self.weathering - 0.42) / 0.58).clamp(0.0, 1.0);
        let gain = 1.0 + 0.65 * upper * upper * (3.0 - 2.0 * upper);
        self.weathering * gain * self.weather_scale_m.min(4.0)
    }

    fn natural_recess_m(&self) -> f32 {
        match self.formation {
            RockFormation::Limestone => 0.41,
            RockFormation::ColumnarBasalt => 0.30,
            _ => 0.34,
        }
    }

    fn maximum_expansion(&self) -> f32 {
        self.weathering_amplitude() + self.relief_m + self.face_detail_m
            + if self.natural_passage { self.natural_recess_m() + 0.11 } else { 0.0 }
    }

    // Broad recesses affect the silhouette and collider. MatSynth resolves
    // the smaller creases in the same world-space beds and fracture planes.
    fn face_recess(&self, point: Vec3) -> f32 {
        if self.face_detail_m <= 0.0 {
            return 0.0;
        }
        let p = point + self.geology_origin;
        let ramp_cut = |phase: f32| {
            let band = phase.rem_euclid(1.0);
            (band * 5.5).min((1.0 - band) * 1.35).clamp(0.0, 1.0)
        };
        let profile = match self.formation {
            RockFormation::ColumnarBasalt => {
                let a = ramp_cut(p.dot(Vec3::new(2.16, 0.72, -0.54)) + (p.z * 1.18).sin() * 0.20);
                let b = ramp_cut(p.dot(Vec3::new(-0.62, 1.45, 2.15)) + (p.x * 0.91 + p.y * 0.84).sin() * 0.21);
                (a * 0.64 + b * 0.36) * (0.69 + (p.x * 1.61 - p.z * 1.47).sin() * 0.31)
            }
            _ => {
                let phase = self.geology.structural_height_m(point) / (self.bed_pitch_m * 2.55).max(0.26);
                let band = phase.rem_euclid(1.0);
                let sharp_lip = (band * 10.0).min((1.0 - band) * 1.65).clamp(0.0, 1.0);
                let base = ramp_cut(phase);
                (base + (sharp_lip - base) * self.rib_definition)
                    * (0.78 + (p.x * 0.83 + p.y * 0.67 - p.z * 0.71).cos() * 0.22)
            }
        };
        self.face_detail_m * profile
    }

    fn void_distance(&self, point: Vec3) -> f32 {
        let weathered = self.weathering > 0.0
            && self.weather_altitude_m.is_none_or(|[low, high]| (low..=high).contains(&point.y));
        let hardness = if weathered || self.relief_m > 0.0 {
            self.geology.sample(point)
        } else {
            1.0
        };
        let expansion = if weathered {
            let exposure = (point.dot(self.weather_direction) / self.weather_scale_m
                + self.weather_phase)
                .sin()
                .max(0.0)
                .powi(2);
            self.weathering_amplitude() * (1.0 - hardness) * exposure
        } else {
            0.0
        };
        let expansion = expansion + self.face_recess(point);
        if self.relief_m <= 0.0 {
            return self.passage_distance(point, expansion, 0.0, true);
        }

        // The same world-space rock field reaches across all tiles. Recesses
        // only remove rock outside the authored minimum travel envelope.
        let phase = self.weather_phase;
        let mass = 0.5 + 0.5 * (point.x * 1.82 + point.y * 1.65 - point.z * 2.23 + phase).sin();
        let scallop = 0.5 + 0.5 * (point.y * 2.35 + point.z * 2.72 - point.x * 1.83).cos();
        let warp = (point.z * 3.2 + point.y * 1.9 - phase).sin() * 0.61;
        let joint = 1.0 - (point.dot(self.joint_axis) * 7.7 + warp + phase).sin().abs();
        let bed = 1.0 - hardness;
        let profile = match self.formation {
            RockFormation::Limestone => mass * 0.41 + scallop * 0.22 + joint.powi(3) * 0.22 + bed * 0.15,
            RockFormation::ColumnarBasalt => mass * 0.41 + scallop * 0.46 + joint.powi(2) * 0.13,
            _ => mass * 0.32 + scallop * 0.23 + joint.powi(3) * 0.19 + bed * 0.26,
        };
        let tread = 0.5 + 0.5 * (point.x * 5.4 + point.z * 4.6 + phase).sin()
            * (point.z * 5.8 - point.x * 2.1).sin();
        self.passage_distance(
            point,
            expansion + self.relief_m * profile,
            self.relief_m.min(0.34) * 0.15 * tread,
            true,
        )
    }
}

struct Ellipsoid {
    extent: Vec3,
}

impl SdfField for Ellipsoid {
    fn sample(&self, point: Vec3) -> f32 {
        ((point / self.extent).length() - 1.0) * self.extent.min_element()
    }
}

/// Self-contained portal specimen for editors and exporters that have no site
/// terrain bound yet. Authored in-world caves use `RockCaveField::new`.
pub fn cook_rock_cave_preview(recipe: &RockRecipe) -> Result<SdfChunkMesh, String> {
    recipe.validate()?;
    if !recipe.passages.is_empty() {
        return cook_rock_cave_preview_with_passages(
            recipe,
            recipe.passages.iter().map(RockPassage::from).collect(),
        );
    }
    let extent = preview_host_extent(recipe);
    let floor = -extent.y * 0.64;
    let pass = RockPassage {
        waypoints: vec![
            Vec3::new(0.0, floor, -extent.z * 1.25),
            Vec3::new(extent.x * 0.16, floor, extent.z * 0.14),
            Vec3::new(-extent.x * 0.12, floor, extent.z * 1.25),
        ],
        half_width_m: (extent.x * 0.43).max(0.10),
        headroom_m: (extent.y * 1.08).max(0.10),
        vault_rise_m: extent.y * 0.26,
        flat_floor_allowance_m: (extent.y * 0.03).min(0.45),
    };
    cook_rock_cave_preview_with_passages(recipe, vec![pass])
}

fn preview_host_extent(recipe: &RockRecipe) -> Vec3 {
    Vec3::new(
        recipe.diameter_m * 0.50,
        recipe.height_m * 0.50,
        recipe.diameter_m * 0.80,
    )
}

/// Preview the same protected route profiles used by a world terrain binding
/// in a local specimen when a terrain tile is not bound to the node.
pub fn cook_rock_cave_preview_with_passages(
    recipe: &RockRecipe,
    passages: Vec<RockPassage>,
) -> Result<SdfChunkMesh, String> {
    let extent = preview_host_extent(recipe);
    let field = RockCaveField::new(Ellipsoid { extent }, passages, recipe)?;
    let longest = extent.max_element();
    let voxel = longest * 2.0 / f32::from(recipe.subdivisions.max(16));
    let dims = (extent * 2.0 / voxel)
        .ceil()
        .to_array()
        .map(|n| n as usize + 4);
    Ok(extract_surface_nets_shell(
        -extent - Vec3::splat(voxel * 2.0),
        dims,
        voxel,
        &field,
    ))
}

/// Baked review specimen for an asset recipe, including a self-contained
/// portal when the caller has no world terrain binding.
pub fn cook_rock_asset_preview(recipe: &RockRecipe) -> Result<Vec<FracturedRockPiece>, String> {
    let shell = match recipe.output {
        RockOutput::Cave | RockOutput::Tunnel => cook_rock_cave_preview(recipe)?,
        RockOutput::Cliff | RockOutput::Mountain => cook_rock_terrain_preview(recipe)?,
        _ => return cook_rock_recipe(recipe).map_err(|error| format!("{error:?}")),
    };
    if shell.is_empty() {
        return Err("RockForge site specimen returned an empty shell".into());
    }
    let geology = RockBedding::from_recipe(recipe);
    let mut centroid = Vec3::ZERO;
    let mut bounds_radius_m: f32 = 0.0;
    let extent = recipe.diameter_m * 0.80;
    let cave = recipe.output == RockOutput::Cave;
    let covered = matches!(recipe.output, RockOutput::Cave | RockOutput::Tunnel);
    let vertices: Vec<_> = shell
        .positions
        .into_iter()
        .zip(shell.normals)
        .map(|(position, normal)| {
            let strata = geology.sample(position);
            let within = (Vec3::new(position.x, 0.0, position.z).length() / extent).clamp(0.0, 1.0);
            let shelter = if covered {
                1.0 - within
            } else {
                1.0 - normal.y.abs()
            };
            let limestone = (0.28 + 0.60 * strata).clamp(0.0, 1.0);
            centroid += position;
            bounds_radius_m = bounds_radius_m.max(position.length());
            RockForgeVertex {
                position,
                normal,
                mineral: limestone,
                deposition: normal.y.max(0.0) * (0.28 + 0.38 * shelter),
                crevice_ao: 1.0 - 0.55 * shelter,
                fracture_age: if cave {
                    0.65
                } else if covered {
                    0.16
                } else {
                    0.39
                },
                moisture: (0.18 + 0.62 * shelter).clamp(0.0, 1.0),
                strata,
                erosion: if cave { (1.0 - strata) * shelter } else { 0.0 },
                coatings: [0.0; 3],
            }
        })
        .collect();
    centroid /= vertices.len() as f32;
    Ok(vec![FracturedRockPiece {
        cell_index: 0,
        world_offset: Vec3::ZERO,
        mesh: RockForgeMesh {
            vertices,
            indices: shell.indices,
            response_card_id: ResponseCardId::Granite.as_u16(),
            centroid,
            bounds_radius_m,
        },
    }])
}

fn cook_rock_terrain_preview(recipe: &RockRecipe) -> Result<SdfChunkMesh, String> {
    recipe.validate()?;
    // Sample far enough beyond the ridge to show its transition to ground.
    let diameter = recipe.diameter_m;
    let cells = u32::from(recipe.subdivisions).max(32);
    let width = cells + 1;
    let span = diameter * 2.5;
    let pitch = span / cells as f32;
    let source = RoadTerrain {
        width,
        height: width,
        origin_xz_m: [-0.5 * span; 2],
        cell_size_m: pitch,
        heights_m: vec![0.0; (width * width) as usize],
    };
    let terrain = TerrainRecipe {
        max_delta_m: recipe.height_m.min(256.0),
        max_added_grade: 8.0,
        ..Default::default()
    };
    let cfg = CliffSkirtConfig {
        tile_cells: 8,
        steep_slope_deg: if recipe.output == RockOutput::Cliff {
            30.0
        } else {
            55.0
        },
        voxel_size_m: pitch,
        overhang_depth_m: 0.23 * recipe.height_m,
        strata_ledge_m: 0.10 * recipe.height_m,
        arch_carve_radius_m: 0.0,
        seed: recipe.shape_seed.unwrap_or(recipe.seed),
    };
    let cooked = cook_rock_terrain(
        &source,
        &terrain,
        "preview-ridge".into(),
        vec![
            [-diameter * 0.60, 0.0, -diameter * 0.24],
            [0.0, 0.0, diameter * 0.14],
            [diameter * 0.55, 0.0, diameter * 0.24],
        ],
        recipe,
        &cfg,
    )
    .map_err(|error| error.to_string())?;
    let heights = HeightField::from_data(
        width,
        width,
        Vec2::from_array(source.origin_xz_m),
        pitch,
        cooked.terrain.terrain.heights_m,
    )
    .map_err(|error| error.to_string())?;
    let mut mesh = SdfChunkMesh::default();
    let mut replaced_tiles = BTreeSet::new();
    for skirt in cooked.cliff_skirts {
        let first = mesh.positions.len() as u32;
        replaced_tiles.insert(skirt.tile_coord);
        mesh.positions.extend(skirt.positions);
        mesh.normals.extend(skirt.normals);
        mesh.indices
            .extend(skirt.indices.into_iter().map(|index| first + index));
    }
    let grid_start = mesh.positions.len() as u32;
    for z in 0..width {
        for x in 0..width {
            let p = heights.cell_world_pos(x, z);
            mesh.positions
                .push(Vec3::new(p.x, heights.get_clamped(x as i32, z as i32), p.y));
            mesh.normals.push(heights.normal_at(p));
        }
    }
    for z in 0..cells {
        for x in 0..cells {
            if replaced_tiles.contains(&[x / cfg.tile_cells, z / cfg.tile_cells]) {
                continue;
            }
            let a = grid_start + z * width + x;
            mesh.indices
                .extend_from_slice(&[a, a + width, a + 1, a + 1, a + width, a + width + 1]);
        }
    }
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn cliff_and_mountain_cook_an_approved_terrain_recipe_and_shared_strata() {
        let source = RoadTerrain {
            width: 41,
            height: 41,
            origin_xz_m: [-10.0, -10.0],
            cell_size_m: 0.5,
            heights_m: vec![0.0; 41 * 41],
        };
        let config = CliffSkirtConfig {
            tile_cells: 8,
            steep_slope_deg: 18.0,
            voxel_size_m: 0.45,
            ..Default::default()
        };
        let recipe = RockRecipe::preset(RockFormation::LayeredSandstone, 6.0, 3.2, 242);
        for output in [RockOutput::Cliff, RockOutput::Mountain] {
            let mut recipe = recipe.clone();
            recipe.output = output;
            let result = cook_rock_terrain(
                &source,
                &TerrainRecipe::default(),
                "north-ridge".into(),
                vec![[-5.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
                &recipe,
                &config,
            )
            .unwrap();
            assert_eq!(result.recipe.features[0].id(), "north-ridge");
            assert!(result.terrain.changed_sample_count > 10);
            assert!(!result.cliff_skirts.is_empty());
            assert_ne!(result.terrain.terrain.heights_m, source.heights_m);
            for point in [Vec3::new(3.0, 2.1, 0.4), Vec3::new(0.8, 1.8, 0.2)] {
                assert_eq!(
                    result.geology.sample(point),
                    RockBedding::from_recipe(&recipe).sample(point)
                );
            }
        }
    }

    #[test]
    fn rock_clusters_share_bedding_and_honor_exclusions_without_rerolling_siblings() {
        let recipe = RockRecipe::preset(RockFormation::LayeredSandstone, 3.0, 1.7, 1440);
        let site = RockClusterSpec {
            id: 92,
            anchor_xz_m: Vec2::ZERO,
            fragments: 5,
            embed_fraction: 0.31,
        };
        let ground = |point: Vec2| {
            Some(RockGroundSample {
                position: Vec3::new(point.x, 0.2 * point.x, point.y),
                normal: Vec3::new(-0.2, 1.0, 0.0).normalize(),
            })
        };
        let open = plan_rock_cluster(&recipe, site, ground, |_, _| true).unwrap();
        let restricted = plan_rock_cluster(&recipe, site, ground, |p, _| p.x < 0.4).unwrap();
        assert_eq!(open.stones.len(), 6);
        assert_eq!(open.contact_skirts.len(), 1);
        assert!((1..6).contains(&restricted.stones.len()));
        for stone in restricted.stones {
            let original = open
                .stones
                .iter()
                .find(|candidate| candidate.id == stone.id)
                .unwrap();
            assert_eq!(stone.recipe, original.recipe);
            assert_eq!(stone.translation, original.translation);
            assert_eq!(stone.rotation, Quat::IDENTITY);
            assert_eq!(
                RockBedding::from_recipe(&stone.recipe).sample(Vec3::ZERO),
                RockBedding::from_recipe(&recipe).sample(stone.translation),
            );
        }
    }

    #[test]
    fn adjacent_cave_tiles_emit_a_shell_without_open_edges() {
        let mut recipe = RockRecipe::preset(RockFormation::Limestone, 8.0, 4.0, 73);
        recipe.output = RockOutput::Cave;
        let passage = RockPassage {
            waypoints: vec![Vec3::new(-7.0, -1.0, 0.0), Vec3::new(7.0, -1.0, 0.0)],
            half_width_m: 0.70,
            headroom_m: 1.75,
            vault_rise_m: 0.26,
            flat_floor_allowance_m: 0.10,
        };
        let field = RockCaveField::new(
            Ellipsoid {
                extent: Vec3::new(5.0, 2.2, 3.8),
            },
            vec![passage],
            &recipe,
        )
        .unwrap();
        for sample in -25..=25 {
            for edge in [-0.63, 0.63] {
                for height in [-0.97, 0.69] {
                    let p = Vec3::new(sample as f32 * 0.20, height, edge);
                    assert!(field.clearance_distance(p) < 0.0);
                    assert!(field.sample(p) > 0.0);
                }
            }
        }
        let mut scheduler = RockCaveField::<Ellipsoid>::scheduler(0.25, 8);
        for z in -1..=0 {
            for y in -1..=0 {
                for x in -1..=0 {
                    scheduler.request_chunk([x, y, z]);
                }
            }
        }
        let tiles = scheduler.step_frame(&field);
        assert_eq!(tiles.len(), 8);
        let mut edges = BTreeMap::<([u32; 3], [u32; 3]), (u32, i32)>::new();
        for tile in tiles {
            let mesh = scheduler.get_chunk(tile).unwrap();
            for triangle in mesh.indices.chunks_exact(3) {
                let points = [triangle[0], triangle[1], triangle[2]]
                    .map(|i| mesh.positions[i as usize].to_array().map(f32::to_bits));
                for [a, b] in [[0, 1], [1, 2], [2, 0]] {
                    assert_ne!(points[a], points[b]);
                    let key = (points[a].min(points[b]), points[a].max(points[b]));
                    let (count, winding) = edges.entry(key).or_default();
                    *count += 1;
                    *winding += if points[a] < points[b] { 1 } else { -1 };
                }
            }
        }
        assert!(!edges.is_empty());
        let irregular: Vec<_> = edges
            .into_iter()
            .filter(|(_, stats)| *stats != (2, 0))
            .collect();
        assert!(
            irregular.is_empty(),
            "{} non-manifold shell edges, first: {:?}",
            irregular.len(),
            irregular
                .first()
                .map(|((a, b), n)| (a.map(f32::from_bits), b.map(f32::from_bits), n)),
        );
    }
}

#[cfg(test)]
mod natural_passage_tests {
    use super::*;

    #[test]
    fn rockforge_natural_profile_adds_asymmetric_recesses_outside_protected_clearance() {
        let mut recipe = RockRecipe::preset(RockFormation::Limestone, 8.0, 4.0, 93);
        recipe.output = RockOutput::Tunnel;
        let passage = || RockPassage {
            waypoints: vec![Vec3::new(-3.0, 0.0, 0.0), Vec3::ZERO, Vec3::new(3.0, 0.0, 0.0)],
            half_width_m: 0.95,
            headroom_m: 2.1,
            flat_floor_allowance_m: 0.12,
            vault_rise_m: 0.4,
        };
        let host = || Ellipsoid { extent: Vec3::splat(8.0) };
        let primitive = RockCaveField::new(host(), vec![passage()], &recipe).unwrap();
        recipe.structure.natural_passage = true;
        let natural = RockCaveField::new(host(), vec![passage()], &recipe).unwrap();

        let mut added_recess = false;
        let mut asymmetric = false;
        for ix in -12..=12 {
            let x = ix as f32 * 0.19;
            for y in [0.11, 0.58, 1.29, 1.87] {
                for z in [-0.90, 0.0, 0.90] {
                    let point = Vec3::new(x, y, z);
                    assert!(natural.clearance_distance(point) < 0.0);
                    assert!(natural.void_distance(point) <= primitive.void_distance(point));
                }
                let a = Vec3::new(x, y, 1.06);
                let b = Vec3::new(x, y, -1.06);
                added_recess |= primitive.void_distance(a) > 0.0 && natural.void_distance(a) < 0.0;
                asymmetric |= (natural.void_distance(a) - natural.void_distance(b)).abs() > 0.055;
            }
        }
        assert!(added_recess && asymmetric);
    }
}
