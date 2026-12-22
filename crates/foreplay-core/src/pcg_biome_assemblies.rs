//! Clean-room UE 5.9 PCG Biome Core, Nanite Assemblies & PCG Water Interop
//! (`foreplay-core::pcg_biome_assemblies`).
//!
//! Runtime **`MPL-2.0`** implementation inspired by UE 5.9's `PCGBiomeCore`,
//! `PCGNaniteAssembliesInterop`, and `PCGWaterInterop`, eliminating upstream
//! editor-only, single-winner, and channel-clipping bottlenecks:
//! - **Multi-Biome Blend & Taxonomy Grid (`BiomeDefinition`, `BiomeTaxonomyResolver`):**
//!   Evaluates continuous normalized biome blend weights (`sum == 1.0`) from
//!   `(temperature, moisture, altitude, volcanic_ash)`, smooth spatial Voronoi
//!   biome seeds (`blend_falloff_m`), or hybrid combinations, with presets for
//!   Foreplay's flagship worlds (`TropicalCaribbeanCoast`, `VolcanicBasaltCaldera`,
//!   `NileOasisGarden`, `AegeanMarbleHill`, `AlpineForest`).
//! - **Hierarchical Nanite Assembly Kitbashing (`NaniteAssemblyPrefab`, `expand_nanite_assemblies`):**
//!   Deterministically expands scatter points into compact local/world sub-part
//!   transforms (`meshlet_group_id`, local TRS, `lod_max_distance`) with nested
//!   sub-assembly recursion and automatic `meshlet_group_id` bucketing for
//!   single-indirect-draw GPU instancing.
//! - **PCG Water & River Interop (`PcgWaterRiverSampler`):**
//!   Annotates PCG points against interpolated `CatmullRomSpline3D` water courses
//!   with `water_depth`, 3D `flow_velocity`, `shore_signed_distance`, and `wetness`
//!   (`0.0..=1.0`), classifying points into `DeepChannel`, `RapidsFoam`,
//!   `WetShoreBoulders`, `RiparianReeds`, and `DryUpland`.
//! - **`EZRiver` Procedural River Ribbon, Waterfall Cascade Detector & Terrain Bed Carver (`ProceduralRiverGenerator`):**
//!   Samples a 3D river spline into cross-section stations `(pos, tangent, width, depth,
//!   longitudinal_slope)`, automatically segments `CalmFlow` / `WhitewaterRapids` /
//!   `WaterfallDrop` reaches, emits [`PlungePoolAnchor`] mist/foam emitters at waterfall
//!   bases and [`RiverCrossingCandidate`] bridge/stepping-stone sites on shallow narrows,
//!   and carves U/V river channels with raised levees and terraced banks via
//!   [`ProceduralRiverGenerator::evaluate_river_terrain_carve`].

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::pcg::CatmullRomSpline3D;
use crate::pcg_graph::{PcgPoint, PolylineXzSpatialGrid};

/// Maximum assembly transforms per expanded batch matching UE 5.9
/// `NANITE_HIERARCHY_MAX_ASSEMBLY_TRANSFORMS` (`(1 << 16) - 1`).
pub const MAX_NANITE_ASSEMBLY_TRANSFORMS: usize = 65_535;

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn unit_f32(hash: u64) -> f32 {
    ((hash >> 40) as f32) / 16_777_216.0
}

#[inline]
fn smoothstep_cubic(t: f32) -> f32 {
    let c = t.clamp(0.0, 1.0);
    c * c * (3.0 - 2.0 * c)
}

#[inline]
fn mix_part_seed(parent_seed: u64, depth: usize, part_index: usize) -> u64 {
    let d = (depth as u64)
        .wrapping_add(1)
        .wrapping_mul(0xD6E8_FEB8_6659_FD93);
    let p = (part_index as u64)
        .wrapping_add(1)
        .wrapping_mul(0xA5A3_564E_27F8_862D);
    splitmix64(parent_seed ^ d ^ p.rotate_left(23))
}

// ============================================================================
// 1. Multi-Biome Blend & Taxonomy Grid (`PCGBiomeCore` Clean-Room Port)
// ============================================================================

/// Built-in world biome taxonomy presets matching Foreplay's flagship worlds.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum BiomePreset {
    TropicalCaribbeanCoast,
    VolcanicBasaltCaldera,
    NileOasisGarden,
    AegeanMarbleHill,
    AlpineForest,
}

impl BiomePreset {
    /// All 5 built-in world biome presets.
    pub const ALL: [Self; 5] = [
        Self::TropicalCaribbeanCoast,
        Self::VolcanicBasaltCaldera,
        Self::NileOasisGarden,
        Self::AegeanMarbleHill,
        Self::AlpineForest,
    ];

    /// Canonical snake_case identifier for this biome preset.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::TropicalCaribbeanCoast => "tropical_caribbean_coast",
            Self::VolcanicBasaltCaldera => "volcanic_basalt_caldera",
            Self::NileOasisGarden => "nile_oasis_garden",
            Self::AegeanMarbleHill => "aegean_marble_hill",
            Self::AlpineForest => "alpine_forest",
        }
    }

    /// Canonical hierarchical biome tag for `PcgPoint::biome_tag`.
    #[must_use]
    pub const fn tag(self) -> &'static str {
        match self {
            Self::TropicalCaribbeanCoast => "Biome.TropicalCaribbeanCoast",
            Self::VolcanicBasaltCaldera => "Biome.VolcanicBasaltCaldera",
            Self::NileOasisGarden => "Biome.NileOasisGarden",
            Self::AegeanMarbleHill => "Biome.AegeanMarbleHill",
            Self::AlpineForest => "Biome.AlpineForest",
        }
    }

    /// Constructs the default [`BiomeDefinition`] for this world preset.
    #[must_use]
    pub fn into_definition(self) -> BiomeDefinition {
        match self {
            Self::TropicalCaribbeanCoast => BiomeDefinition {
                id: self.id().into(),
                tag: self.tag().into(),
                preset: Some(self),
                priority: 10,
                debug_color: [0.15, 0.78, 0.56, 1.0],
                climate: ClimateNiche {
                    target_temperature: 0.82,
                    temperature_tolerance: 0.15,
                    target_moisture: 0.84,
                    moisture_tolerance: 0.15,
                    target_altitude: 8.0,
                    altitude_tolerance: 40.0,
                    target_volcanic_ash: 0.02,
                    volcanic_ash_tolerance: 0.18,
                },
                density_multiplier: 1.05,
            },
            Self::VolcanicBasaltCaldera => BiomeDefinition {
                id: self.id().into(),
                tag: self.tag().into(),
                preset: Some(self),
                priority: 30,
                debug_color: [0.85, 0.28, 0.14, 1.0],
                climate: ClimateNiche {
                    target_temperature: 0.86,
                    temperature_tolerance: 0.20,
                    target_moisture: 0.36,
                    moisture_tolerance: 0.22,
                    target_altitude: 185.0,
                    altitude_tolerance: 120.0,
                    target_volcanic_ash: 0.92,
                    volcanic_ash_tolerance: 0.20,
                },
                density_multiplier: 0.75,
            },
            Self::NileOasisGarden => BiomeDefinition {
                id: self.id().into(),
                tag: self.tag().into(),
                preset: Some(self),
                priority: 20,
                debug_color: [0.92, 0.78, 0.28, 1.0],
                climate: ClimateNiche {
                    target_temperature: 0.92,
                    temperature_tolerance: 0.14,
                    target_moisture: 0.52,
                    moisture_tolerance: 0.14,
                    target_altitude: 35.0,
                    altitude_tolerance: 45.0,
                    target_volcanic_ash: 0.0,
                    volcanic_ash_tolerance: 0.16,
                },
                density_multiplier: 0.95,
            },
            Self::AegeanMarbleHill => BiomeDefinition {
                id: self.id().into(),
                tag: self.tag().into(),
                preset: Some(self),
                priority: 15,
                debug_color: [0.86, 0.84, 0.74, 1.0],
                climate: ClimateNiche {
                    target_temperature: 0.68,
                    temperature_tolerance: 0.18,
                    target_moisture: 0.34,
                    moisture_tolerance: 0.18,
                    target_altitude: 145.0,
                    altitude_tolerance: 95.0,
                    target_volcanic_ash: 0.04,
                    volcanic_ash_tolerance: 0.20,
                },
                density_multiplier: 0.85,
            },
            Self::AlpineForest => BiomeDefinition {
                id: self.id().into(),
                tag: self.tag().into(),
                preset: Some(self),
                priority: 25,
                debug_color: [0.22, 0.52, 0.34, 1.0],
                climate: ClimateNiche {
                    target_temperature: 0.22,
                    temperature_tolerance: 0.20,
                    target_moisture: 0.68,
                    moisture_tolerance: 0.22,
                    target_altitude: 460.0,
                    altitude_tolerance: 180.0,
                    target_volcanic_ash: 0.0,
                    volcanic_ash_tolerance: 0.20,
                },
                density_multiplier: 1.15,
            },
        }
    }
}

/// 4D environmental climate sample at a world point.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClimateSample {
    /// Normalized ambient warmth (`0.0` = freezing alpine, `1.0` = scorching tropical/caldera).
    pub temperature: f32,
    /// Normalized moisture availability (`0.0` = arid, `1.0` = saturated rainforest/coast).
    pub moisture: f32,
    /// World elevation in meters.
    pub altitude: f32,
    /// Normalized pyroclastic / basalt ash concentration (`0.0..=1.0`).
    pub volcanic_ash: f32,
}

impl Default for ClimateSample {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            moisture: 0.5,
            altitude: 50.0,
            volcanic_ash: 0.0,
        }
    }
}

/// Target 4D climate niche and Gaussian tolerance widths for a [`BiomeDefinition`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClimateNiche {
    pub target_temperature: f32,
    pub temperature_tolerance: f32,
    pub target_moisture: f32,
    pub moisture_tolerance: f32,
    pub target_altitude: f32,
    pub altitude_tolerance: f32,
    pub target_volcanic_ash: f32,
    pub volcanic_ash_tolerance: f32,
}

impl Default for ClimateNiche {
    fn default() -> Self {
        Self {
            target_temperature: 0.6,
            temperature_tolerance: 0.25,
            target_moisture: 0.5,
            moisture_tolerance: 0.25,
            target_altitude: 50.0,
            altitude_tolerance: 100.0,
            target_volcanic_ash: 0.0,
            volcanic_ash_tolerance: 0.25,
        }
    }
}

impl ClimateNiche {
    /// Computes normalized squared Mahalanobis-like distance in 4D climate space.
    #[must_use]
    pub fn normalized_distance_sq(&self, sample: ClimateSample) -> f32 {
        let dt =
            (sample.temperature - self.target_temperature) / self.temperature_tolerance.max(1e-4);
        let dm = (sample.moisture - self.target_moisture) / self.moisture_tolerance.max(1e-4);
        let da = (sample.altitude - self.target_altitude) / self.altitude_tolerance.max(1e-4);
        let dv = (sample.volcanic_ash - self.target_volcanic_ash)
            / self.volcanic_ash_tolerance.max(1e-4);
        dt * dt + dm * dm + da * da + dv * dv
    }
}

/// Biome taxonomy descriptor extending UE 5.9 `PCGBiomeCore`'s `BiomeDefinition`
/// (`BiomeName`, `BiomeColor`, `BiomePriority`) with climate-space affinities.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BiomeDefinition {
    pub id: String,
    pub tag: String,
    pub preset: Option<BiomePreset>,
    pub priority: i32,
    pub debug_color: [f32; 4],
    pub climate: ClimateNiche,
    pub density_multiplier: f32,
}

/// Spatial Voronoi biome anchor in world XZ coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoronoiBiomeSeed {
    pub biome_id: String,
    pub position_xz: [f32; 2],
    /// Optional finite influence radius in meters (`0.0` = unbounded Voronoi cell).
    pub influence_radius_m: f32,
    /// Relative strength multiplier inside blended ecotone bands (`default = 1.0`).
    pub weight_scale: f32,
    pub priority: i32,
}

impl VoronoiBiomeSeed {
    /// Constructs an unbounded Voronoi seed with default scale `1.0` and priority `0`.
    #[must_use]
    pub fn new(biome_id: impl Into<String>, position_xz: [f32; 2]) -> Self {
        Self {
            biome_id: biome_id.into(),
            position_xz,
            influence_radius_m: 0.0,
            weight_scale: 1.0,
            priority: 0,
        }
    }
}

/// Normalized weight contribution of a single biome at a sampled location.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BiomeBlendWeight {
    pub biome_id: String,
    pub weight: f32,
    pub priority: i32,
}

/// Normalized biome blend distribution (`sum(weights) == 1.0` when non-empty).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BiomeBlendResult {
    pub weights: Vec<BiomeBlendWeight>,
    pub dominant_biome_id: String,
}

impl BiomeBlendResult {
    /// Returns the normalized blend weight for `biome_id` (`0.0` if absent).
    #[must_use]
    pub fn weight_for(&self, biome_id: &str) -> f32 {
        self.weights
            .iter()
            .find(|w| w.biome_id == biome_id)
            .map_or(0.0, |w| w.weight)
    }

    /// Returns the sum of all normalized weights (`1.0` whenever non-empty).
    #[must_use]
    pub fn total_weight(&self) -> f32 {
        self.weights.iter().map(|w| w.weight).sum()
    }
}

/// Evaluates normalized multi-biome blend weights from 4D climate coordinates
/// and/or spatial Voronoi biome seeds with smooth ecotones (`blend_falloff_m`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BiomeTaxonomyResolver {
    pub biomes: Vec<BiomeDefinition>,
    pub voronoi_seeds: Vec<VoronoiBiomeSeed>,
    /// Smooth ecotone width in meters across Voronoi biome boundaries (`0.0` = crisp cell edges).
    pub blend_falloff_m: f32,
    /// Smoothness temperature for climate-space softmax (`> 0.0`, higher = broader ecotones).
    pub climate_ecotone_softness: f32,
    /// Subtle logit bias per unit `BiomePriority` (`0.0` = ignore priority in climate blend).
    pub priority_logit_bias: f32,
    /// Optional cap on returned active biomes (`0` = unlimited; always renormalizes to `1.0`).
    pub max_active_biomes: usize,
}

impl Default for BiomeTaxonomyResolver {
    fn default() -> Self {
        Self::with_default_world_presets(25.0)
    }
}

impl BiomeTaxonomyResolver {
    /// Creates an empty resolver with the specified spatial ecotone `blend_falloff_m`.
    #[must_use]
    pub fn new(blend_falloff_m: f32) -> Self {
        Self {
            biomes: Vec::new(),
            voronoi_seeds: Vec::new(),
            blend_falloff_m: blend_falloff_m.max(0.0),
            climate_ecotone_softness: 0.40,
            priority_logit_bias: 0.005,
            max_active_biomes: 0,
        }
    }

    /// Creates a resolver pre-populated with all 5 Foreplay world biome presets.
    #[must_use]
    pub fn with_default_world_presets(blend_falloff_m: f32) -> Self {
        let mut resolver = Self::new(blend_falloff_m);
        for preset in BiomePreset::ALL {
            resolver.add_biome(preset.into_definition());
        }
        resolver
    }

    /// Registers or replaces a [`BiomeDefinition`] by `id`.
    pub fn add_biome(&mut self, definition: BiomeDefinition) {
        if let Some(existing) = self.biomes.iter_mut().find(|b| b.id == definition.id) {
            *existing = definition;
        } else {
            self.biomes.push(definition);
        }
    }

    /// Appends a spatial [`VoronoiBiomeSeed`] for planar biome blending.
    pub fn add_voronoi_seed(&mut self, seed: VoronoiBiomeSeed) {
        self.voronoi_seeds.push(seed);
    }

    /// Evaluates normalized multi-biome blend weights (`sum == 1.0`) from
    /// `(temperature, moisture, altitude, volcanic_ash)`.
    #[must_use]
    pub fn evaluate_climate(&self, climate: ClimateSample) -> BiomeBlendResult {
        if self.biomes.is_empty() {
            return BiomeBlendResult::default();
        }

        let softness = self.climate_ecotone_softness.max(0.02);
        let mut logits = Vec::with_capacity(self.biomes.len());
        let mut max_logit = f32::NEG_INFINITY;

        for biome in &self.biomes {
            let dist_sq = biome.climate.normalized_distance_sq(climate);
            let logit =
                -0.5 * dist_sq / softness + (biome.priority as f32) * self.priority_logit_bias;
            max_logit = max_logit.max(logit);
            logits.push(logit);
        }

        let mut raw_entries = Vec::with_capacity(self.biomes.len());
        for (biome, logit) in self.biomes.iter().zip(logits) {
            let w = (logit - max_logit).exp();
            raw_entries.push(BiomeBlendWeight {
                biome_id: biome.id.clone(),
                weight: w,
                priority: biome.priority,
            });
        }

        self.finalize_blend_weights(raw_entries)
    }

    /// Evaluates normalized biome blend weights (`sum == 1.0`) from spatial
    /// [`VoronoiBiomeSeed`] anchors with smooth cubic ecotones over `blend_falloff_m`.
    #[must_use]
    pub fn evaluate_spatial_voronoi(&self, pos_xz: [f32; 2]) -> BiomeBlendResult {
        if self.voronoi_seeds.is_empty() {
            return BiomeBlendResult::default();
        }

        let mut eligible: Vec<(&VoronoiBiomeSeed, f32)> =
            Vec::with_capacity(self.voronoi_seeds.len());
        let mut d_min = f32::INFINITY;

        for seed in &self.voronoi_seeds {
            let dx = pos_xz[0] - seed.position_xz[0];
            let dz = pos_xz[1] - seed.position_xz[1];
            let dist = (dx * dx + dz * dz).sqrt();
            if seed.influence_radius_m > 0.0 && dist > seed.influence_radius_m {
                continue;
            }
            d_min = d_min.min(dist);
            eligible.push((seed, dist));
        }

        if eligible.is_empty() {
            return BiomeBlendResult::default();
        }

        let falloff = self.blend_falloff_m.max(0.0);
        let mut by_biome: BTreeMap<String, (f32, i32)> = BTreeMap::new();

        for (seed, dist) in eligible {
            let delta = (dist - d_min).max(0.0);
            let contrib = if falloff <= 1e-5 {
                if delta <= 1e-5 {
                    seed.weight_scale.max(0.001)
                } else {
                    0.0
                }
            } else if delta <= falloff {
                let t = 1.0 - (delta / falloff);
                smoothstep_cubic(t) * seed.weight_scale.max(0.001)
            } else {
                0.0
            };

            if contrib > 0.0 {
                let entry = by_biome
                    .entry(seed.biome_id.clone())
                    .or_insert((0.0, seed.priority));
                entry.0 += contrib;
                entry.1 = entry.1.max(seed.priority);
            }
        }

        let raw_entries: Vec<BiomeBlendWeight> = by_biome
            .into_iter()
            .map(|(biome_id, (weight, priority))| BiomeBlendWeight {
                biome_id,
                weight,
                priority,
            })
            .collect();

        self.finalize_blend_weights(raw_entries)
    }

    /// Combines climate-space taxonomy weights and spatial Voronoi weights with
    /// blend factor `spatial_blend` (`0.0` = pure climate, `1.0` = pure Voronoi),
    /// always normalizing output weights so `sum == 1.0`.
    #[must_use]
    pub fn evaluate_hybrid(
        &self,
        pos_xz: [f32; 2],
        climate: ClimateSample,
        spatial_blend: f32,
    ) -> BiomeBlendResult {
        let alpha = spatial_blend.clamp(0.0, 1.0);
        let climate_res = self.evaluate_climate(climate);
        let spatial_res = self.evaluate_spatial_voronoi(pos_xz);

        if spatial_res.weights.is_empty() {
            return climate_res;
        }
        if climate_res.weights.is_empty() {
            return spatial_res;
        }

        let mut combined: BTreeMap<String, (f32, i32)> = BTreeMap::new();
        for w in climate_res.weights {
            let entry = combined.entry(w.biome_id).or_insert((0.0, w.priority));
            entry.0 += w.weight * (1.0 - alpha);
            entry.1 = entry.1.max(w.priority);
        }
        for w in spatial_res.weights {
            let entry = combined.entry(w.biome_id).or_insert((0.0, w.priority));
            entry.0 += w.weight * alpha;
            entry.1 = entry.1.max(w.priority);
        }

        let raw_entries: Vec<BiomeBlendWeight> = combined
            .into_iter()
            .map(|(biome_id, (weight, priority))| BiomeBlendWeight {
                biome_id,
                weight,
                priority,
            })
            .collect();

        self.finalize_blend_weights(raw_entries)
    }

    fn finalize_blend_weights(&self, mut entries: Vec<BiomeBlendWeight>) -> BiomeBlendResult {
        entries.retain(|e| e.weight > 0.0 && e.weight.is_finite());
        if entries.is_empty() {
            return BiomeBlendResult::default();
        }

        entries.sort_by(|a, b| {
            b.weight
                .total_cmp(&a.weight)
                .then_with(|| b.priority.cmp(&a.priority))
                .then_with(|| a.biome_id.cmp(&b.biome_id))
        });

        if self.max_active_biomes > 0 && entries.len() > self.max_active_biomes {
            entries.truncate(self.max_active_biomes);
        }

        let sum: f32 = entries.iter().map(|e| e.weight).sum();
        if sum > 1e-12 {
            let inv = 1.0 / sum;
            for e in &mut entries {
                e.weight *= inv;
            }
        } else {
            let uniform = 1.0 / (entries.len() as f32);
            for e in &mut entries {
                e.weight = uniform;
            }
        }

        let dominant_biome_id = entries[0].biome_id.clone();
        BiomeBlendResult {
            weights: entries,
            dominant_biome_id,
        }
    }
}

// ============================================================================
// 2. Hierarchical Nanite Assembly Kitbashing (`PCGNaniteAssembliesInterop`)
// ============================================================================

/// Compact local or world TRS transform for a Nanite assembly sub-part.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssemblyTransform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for AssemblyTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl AssemblyTransform {
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    /// Creates a transform from explicit translation, rotation, and scale.
    #[must_use]
    pub const fn from_trs(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            translation,
            rotation,
            scale,
        }
    }

    /// Composes `self` (parent) with `child` (`parent * child` in TRS order).
    #[must_use]
    pub fn compose(&self, child: &Self) -> Self {
        Self {
            translation: self.translation + self.rotation * (self.scale * child.translation),
            rotation: (self.rotation * child.rotation).normalize(),
            scale: self.scale * child.scale,
        }
    }

    /// Converts this TRS transform into a 4x4 column-major matrix for GPU upload.
    #[must_use]
    pub fn to_mat4(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

/// Single sub-part or nested sub-assembly reference inside a [`NaniteAssemblyPrefab`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NaniteAssemblyPart {
    pub part_name: String,
    /// Target GPU meshlet draw group bucket (`GpuDrawIndexedIndirect` batch key).
    pub meshlet_group_id: u32,
    /// Remapped material slot index matching `FNaniteAssemblyPart::MaterialRemap`.
    pub material_slot: u32,
    /// Local TRS relative to parent assembly node.
    pub local_transform: AssemblyTransform,
    /// Maximum render/cull distance in meters (`<= 0.0` falls back to prefab default).
    pub lod_max_distance: f32,
    /// Deterministic kitbash inclusion probability (`0.0..=1.0`).
    pub spawn_probability: f32,
    /// Optional deterministic local Y-axis rotation jitter amplitude in radians.
    pub jitter_yaw_rad: f32,
    /// Optional deterministic uniform scale jitter multiplier `[min, max]`.
    pub jitter_scale_range: [f32; 2],
    /// Optional nested sub-assembly prefab ID to expand recursively.
    pub sub_assembly_id: Option<String>,
    /// Whether this entry emits a draw instance for `meshlet_group_id` itself
    /// (`false` for pure nested container anchors).
    pub emit_mesh: bool,
}

impl NaniteAssemblyPart {
    /// Creates a standard leaf mesh part with probability `1.0` and no jitter.
    #[must_use]
    pub fn leaf(
        part_name: impl Into<String>,
        meshlet_group_id: u32,
        material_slot: u32,
        local_transform: AssemblyTransform,
        lod_max_distance: f32,
    ) -> Self {
        Self {
            part_name: part_name.into(),
            meshlet_group_id,
            material_slot,
            local_transform,
            lod_max_distance,
            spawn_probability: 1.0,
            jitter_yaw_rad: 0.0,
            jitter_scale_range: [1.0, 1.0],
            sub_assembly_id: None,
            emit_mesh: true,
        }
    }

    /// Creates a nested sub-assembly mount point (surpassing UE 5.9's flat-only assembly limit).
    #[must_use]
    pub fn sub_assembly(
        part_name: impl Into<String>,
        sub_assembly_id: impl Into<String>,
        local_transform: AssemblyTransform,
    ) -> Self {
        Self {
            part_name: part_name.into(),
            meshlet_group_id: 0,
            material_slot: 0,
            local_transform,
            lod_max_distance: 0.0,
            spawn_probability: 1.0,
            jitter_yaw_rad: 0.0,
            jitter_scale_range: [1.0, 1.0],
            sub_assembly_id: Some(sub_assembly_id.into()),
            emit_mesh: false,
        }
    }
}

/// Reusable hierarchical mega-assembly prefab (mirrors UE 5.9 `FNaniteAssemblyData`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NaniteAssemblyPrefab {
    pub assembly_id: String,
    pub default_lod_max_distance: f32,
    pub parts: Vec<NaniteAssemblyPart>,
}

impl NaniteAssemblyPrefab {
    /// Built-in `"CliffOutcropAssembly"` preset (basalt/granite core, side buttresses,
    /// crevice boulders, and crown moss ledge).
    #[must_use]
    pub fn cliff_outcrop_assembly() -> Self {
        Self {
            assembly_id: "CliffOutcropAssembly".into(),
            default_lod_max_distance: 220.0,
            parts: vec![
                NaniteAssemblyPart::leaf(
                    "BasaltCoreSlab",
                    1001,
                    0,
                    AssemblyTransform::IDENTITY,
                    280.0,
                ),
                NaniteAssemblyPart {
                    jitter_yaw_rad: 0.35,
                    jitter_scale_range: [0.85, 1.18],
                    ..NaniteAssemblyPart::leaf(
                        "ButtressColumnLeft",
                        1002,
                        0,
                        AssemblyTransform::from_trs(
                            Vec3::new(-1.45, 0.25, 0.4),
                            Quat::from_rotation_z(0.14),
                            Vec3::new(0.85, 1.15, 0.85),
                        ),
                        200.0,
                    )
                },
                NaniteAssemblyPart {
                    jitter_yaw_rad: 0.35,
                    jitter_scale_range: [0.85, 1.18],
                    ..NaniteAssemblyPart::leaf(
                        "ButtressColumnRight",
                        1002,
                        0,
                        AssemblyTransform::from_trs(
                            Vec3::new(1.35, 0.15, -0.5),
                            Quat::from_rotation_z(-0.18),
                            Vec3::new(0.9, 1.0, 0.9),
                        ),
                        200.0,
                    )
                },
                NaniteAssemblyPart {
                    spawn_probability: 0.8,
                    jitter_yaw_rad: std::f32::consts::PI,
                    jitter_scale_range: [0.75, 1.25],
                    ..NaniteAssemblyPart::leaf(
                        "CreviceScreeCluster",
                        1003,
                        1,
                        AssemblyTransform::from_trs(
                            Vec3::new(0.25, -0.15, 1.25),
                            Quat::IDENTITY,
                            Vec3::splat(0.65),
                        ),
                        95.0,
                    )
                },
                NaniteAssemblyPart::leaf(
                    "CrownCapLedge",
                    1004,
                    2,
                    AssemblyTransform::from_trs(
                        Vec3::new(0.0, 1.85, 0.0),
                        Quat::IDENTITY,
                        Vec3::new(1.1, 0.75, 1.1),
                    ),
                    160.0,
                ),
            ],
        }
    }

    /// Built-in `"ColonialArcadePillar"` preset (plinth, fluted shaft, capital, arch rib,
    /// and wrought-iron lantern bracket).
    #[must_use]
    pub fn colonial_arcade_pillar() -> Self {
        Self {
            assembly_id: "ColonialArcadePillar".into(),
            default_lod_max_distance: 180.0,
            parts: vec![
                NaniteAssemblyPart::leaf(
                    "CoralStonePlinth",
                    2001,
                    0,
                    AssemblyTransform::from_trs(
                        Vec3::new(0.0, 0.25, 0.0),
                        Quat::IDENTITY,
                        Vec3::ONE,
                    ),
                    210.0,
                ),
                NaniteAssemblyPart::leaf(
                    "FlutedShaft",
                    2002,
                    0,
                    AssemblyTransform::from_trs(
                        Vec3::new(0.0, 2.1, 0.0),
                        Quat::IDENTITY,
                        Vec3::ONE,
                    ),
                    210.0,
                ),
                NaniteAssemblyPart::leaf(
                    "DoricCapital",
                    2003,
                    1,
                    AssemblyTransform::from_trs(
                        Vec3::new(0.0, 3.85, 0.0),
                        Quat::IDENTITY,
                        Vec3::ONE,
                    ),
                    175.0,
                ),
                NaniteAssemblyPart::leaf(
                    "ArchVoussoirRib",
                    2004,
                    1,
                    AssemblyTransform::from_trs(
                        Vec3::new(1.4, 4.35, 0.0),
                        Quat::from_rotation_z(0.25),
                        Vec3::ONE,
                    ),
                    175.0,
                ),
                NaniteAssemblyPart {
                    spawn_probability: 0.5,
                    ..NaniteAssemblyPart::leaf(
                        "WroughtLanternBracket",
                        2005,
                        2,
                        AssemblyTransform::from_trs(
                            Vec3::new(0.0, 2.9, 0.42),
                            Quat::IDENTITY,
                            Vec3::splat(0.85),
                        ),
                        70.0,
                    )
                },
            ],
        }
    }

    /// Built-in `"BotanicalOakCanopy"` preset (trunk, spreading bough crown, root-flare moss,
    /// and understory fern skirt).
    #[must_use]
    pub fn botanical_oak_canopy() -> Self {
        Self {
            assembly_id: "BotanicalOakCanopy".into(),
            default_lod_max_distance: 260.0,
            parts: vec![
                NaniteAssemblyPart::leaf(
                    "OakBarkSkeleton",
                    4001,
                    0,
                    AssemblyTransform::IDENTITY,
                    280.0,
                ),
                NaniteAssemblyPart::leaf(
                    "OakLeafCanopy",
                    4002,
                    1,
                    AssemblyTransform::from_trs(
                        Vec3::new(0.0, 4.2, 0.0),
                        Quat::IDENTITY,
                        Vec3::ONE,
                    ),
                    240.0,
                ),
                NaniteAssemblyPart {
                    spawn_probability: 0.85,
                    jitter_yaw_rad: std::f32::consts::TAU,
                    jitter_scale_range: [0.75, 1.3],
                    ..NaniteAssemblyPart::sub_assembly(
                        "RootCollarUnderstory",
                        "UnderstoryFernCluster",
                        AssemblyTransform::from_trs(
                            Vec3::new(0.65, 0.0, 0.45),
                            Quat::IDENTITY,
                            Vec3::splat(0.8),
                        ),
                    )
                },
            ],
        }
    }

    /// Built-in `"BotanicalAlpinePine"` preset (conifer trunk, snow-shedding whorls, 3-rib needle sprays).
    #[must_use]
    pub fn botanical_alpine_pine() -> Self {
        Self {
            assembly_id: "BotanicalAlpinePine".into(),
            default_lod_max_distance: 300.0,
            parts: vec![
                NaniteAssemblyPart::leaf(
                    "PineBarkTrunk",
                    4011,
                    0,
                    AssemblyTransform::IDENTITY,
                    320.0,
                ),
                NaniteAssemblyPart::leaf(
                    "PineNeedleSprayCrown",
                    4012,
                    1,
                    AssemblyTransform::from_trs(
                        Vec3::new(0.0, 2.0, 0.0),
                        Quat::IDENTITY,
                        Vec3::ONE,
                    ),
                    260.0,
                ),
                NaniteAssemblyPart {
                    spawn_probability: 0.7,
                    jitter_yaw_rad: std::f32::consts::TAU,
                    jitter_scale_range: [0.7, 1.2],
                    ..NaniteAssemblyPart::leaf(
                        "PineConesAndNeedleLitter",
                        4013,
                        2,
                        AssemblyTransform::from_trs(
                            Vec3::new(0.0, 0.05, 0.0),
                            Quat::IDENTITY,
                            Vec3::splat(1.1),
                        ),
                        65.0,
                    )
                },
            ],
        }
    }

    /// Built-in `"BotanicalCoastalPalm"` preset (curved fibrous trunk + pinnate frond rosette).
    #[must_use]
    pub fn botanical_coastal_palm() -> Self {
        Self {
            assembly_id: "BotanicalCoastalPalm".into(),
            default_lod_max_distance: 250.0,
            parts: vec![
                NaniteAssemblyPart::leaf(
                    "PalmRingedTrunk",
                    4021,
                    0,
                    AssemblyTransform::IDENTITY,
                    260.0,
                ),
                NaniteAssemblyPart::leaf(
                    "PalmPinnateFrondRosette",
                    4022,
                    1,
                    AssemblyTransform::from_trs(
                        Vec3::new(0.0, 8.8, 0.0),
                        Quat::IDENTITY,
                        Vec3::ONE,
                    ),
                    230.0,
                ),
            ],
        }
    }

    /// Built-in `"UnderstoryFernCluster"` preset (multi-frond forest-floor fern rosette + moss patch).
    #[must_use]
    pub fn understory_fern_cluster() -> Self {
        Self {
            assembly_id: "UnderstoryFernCluster".into(),
            default_lod_max_distance: 90.0,
            parts: vec![
                NaniteAssemblyPart {
                    jitter_yaw_rad: std::f32::consts::TAU,
                    jitter_scale_range: [0.8, 1.25],
                    ..NaniteAssemblyPart::leaf(
                        "FernFrondRosette",
                        4031,
                        0,
                        AssemblyTransform::IDENTITY,
                        90.0,
                    )
                },
                NaniteAssemblyPart {
                    spawn_probability: 0.65,
                    jitter_yaw_rad: std::f32::consts::TAU,
                    jitter_scale_range: [0.6, 1.15],
                    ..NaniteAssemblyPart::leaf(
                        "ForestFloorMossMat",
                        4032,
                        1,
                        AssemblyTransform::from_trs(
                            Vec3::new(0.15, 0.02, -0.1),
                            Quat::IDENTITY,
                            Vec3::splat(0.9),
                        ),
                        55.0,
                    )
                },
            ],
        }
    }

    /// Built-in `"RiparianReedCluster"` preset (wetland reeds, cattails, and shoreline moss).
    #[must_use]
    pub fn riparian_reed_cluster() -> Self {
        Self {
            assembly_id: "RiparianReedCluster".into(),
            default_lod_max_distance: 85.0,
            parts: vec![
                NaniteAssemblyPart {
                    jitter_yaw_rad: std::f32::consts::TAU,
                    jitter_scale_range: [0.75, 1.3],
                    ..NaniteAssemblyPart::leaf(
                        "RiparianReedStalks",
                        4041,
                        0,
                        AssemblyTransform::IDENTITY,
                        85.0,
                    )
                },
                NaniteAssemblyPart {
                    spawn_probability: 0.55,
                    jitter_yaw_rad: std::f32::consts::TAU,
                    jitter_scale_range: [0.7, 1.2],
                    ..NaniteAssemblyPart::leaf(
                        "CattailInflorescence",
                        4042,
                        1,
                        AssemblyTransform::from_trs(
                            Vec3::new(-0.18, 0.0, 0.14),
                            Quat::IDENTITY,
                            Vec3::splat(0.95),
                        ),
                        70.0,
                    )
                },
            ],
        }
    }
}

/// Catalog of named [`NaniteAssemblyPrefab`] definitions.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NaniteAssemblyCatalog {
    pub prefabs: BTreeMap<String, NaniteAssemblyPrefab>,
}

impl NaniteAssemblyCatalog {
    /// Creates an empty catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a catalog pre-loaded with architectural, cliff, and botanical tree/understory presets.
    #[must_use]
    pub fn with_default_presets() -> Self {
        let mut catalog = Self::new();
        catalog.register(NaniteAssemblyPrefab::cliff_outcrop_assembly());
        catalog.register(NaniteAssemblyPrefab::colonial_arcade_pillar());
        catalog.register_botanical_presets();
        catalog
    }

    /// Creates a catalog pre-loaded with botanical tree and understory presets.
    #[must_use]
    pub fn with_botanical_presets() -> Self {
        let mut catalog = Self::new();
        catalog.register_botanical_presets();
        catalog
    }

    /// Registers all built-in botanical tree and understory assembly presets.
    pub fn register_botanical_presets(&mut self) {
        self.register(NaniteAssemblyPrefab::botanical_oak_canopy());
        self.register(NaniteAssemblyPrefab::botanical_alpine_pine());
        self.register(NaniteAssemblyPrefab::botanical_coastal_palm());
        self.register(NaniteAssemblyPrefab::understory_fern_cluster());
        self.register(NaniteAssemblyPrefab::riparian_reed_cluster());
    }

    /// Registers or replaces a prefab by its `assembly_id`.
    pub fn register(&mut self, prefab: NaniteAssemblyPrefab) {
        self.prefabs.insert(prefab.assembly_id.clone(), prefab);
    }

    /// Looks up a prefab by `assembly_id`.
    #[must_use]
    pub fn get(&self, assembly_id: &str) -> Option<&NaniteAssemblyPrefab> {
        self.prefabs.get(assembly_id)
    }
}

/// Input PCG scatter point bound to a target [`NaniteAssemblyPrefab`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssemblyScatterPlacement {
    pub point: PcgPoint,
    pub surface_normal: Vec3,
    pub align_to_normal: bool,
    pub assembly_id: String,
}

impl AssemblyScatterPlacement {
    /// Creates a placement directly from a [`PcgPoint`] with vertical up normal.
    #[must_use]
    pub fn from_pcg_point(point: PcgPoint, assembly_id: impl Into<String>) -> Self {
        Self {
            point,
            surface_normal: Vec3::Y,
            align_to_normal: false,
            assembly_id: assembly_id.into(),
        }
    }
}

/// Single expanded sub-part instance ready for indirect GPU draw submission.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExpandedAssemblyInstance {
    pub meshlet_group_id: u32,
    pub material_slot: u32,
    /// Composed world-space TRS transform.
    pub world_transform: AssemblyTransform,
    /// Assembly-local TRS transform (relative to scatter root).
    pub local_transform: AssemblyTransform,
    /// Effective LOD cull distance in meters.
    pub lod_max_distance: f32,
    pub source_point_index: usize,
    pub part_seed: u64,
}

/// Homogeneous GPU indirect draw bucket grouped by `meshlet_group_id`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshletDrawBucket {
    pub meshlet_group_id: u32,
    pub instances: Vec<ExpandedAssemblyInstance>,
    pub instance_count: u32,
    pub max_lod_distance: f32,
}

/// Configuration for [`expand_nanite_assemblies`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssemblyExpansionConfig {
    pub max_hierarchy_depth: usize,
    pub max_total_instances: usize,
    pub scale_lod_with_instance: bool,
}

impl Default for AssemblyExpansionConfig {
    fn default() -> Self {
        Self {
            max_hierarchy_depth: 8,
            max_total_instances: MAX_NANITE_ASSEMBLY_TRANSFORMS,
            scale_lod_with_instance: true,
        }
    }
}

/// Output of [`expand_nanite_assemblies`], bucketed by `meshlet_group_id` for
/// single-indirect-draw GPU instancing (`GpuDrawIndexedIndirect`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ExpandedAssemblyBatch {
    pub buckets: BTreeMap<u32, MeshletDrawBucket>,
    pub total_instances: usize,
    pub skipped_points: usize,
    pub truncated_by_limit: bool,
}

impl ExpandedAssemblyBatch {
    /// Number of unique `meshlet_group_id` indirect draw batches produced.
    #[must_use]
    pub fn indirect_draw_group_count(&self) -> usize {
        self.buckets.len()
    }

    /// Returns all expanded instances assigned to `meshlet_group_id`.
    #[must_use]
    pub fn instances_for_group(&self, meshlet_group_id: u32) -> &[ExpandedAssemblyInstance] {
        self.buckets
            .get(&meshlet_group_id)
            .map_or(&[], |b| b.instances.as_slice())
    }
}

struct ExpansionContext<'a> {
    catalog: &'a NaniteAssemblyCatalog,
    config: &'a AssemblyExpansionConfig,
    root_world: AssemblyTransform,
    source_point_index: usize,
    batch: &'a mut ExpandedAssemblyBatch,
}

fn expand_prefab_recursive(
    ctx: &mut ExpansionContext<'_>,
    prefab: &NaniteAssemblyPrefab,
    parent_local: AssemblyTransform,
    parent_seed: u64,
    depth: usize,
    active_ids: &mut BTreeSet<String>,
) {
    if depth >= ctx.config.max_hierarchy_depth || ctx.batch.truncated_by_limit {
        return;
    }

    active_ids.insert(prefab.assembly_id.clone());

    for (part_idx, part) in prefab.parts.iter().enumerate() {
        if ctx.batch.total_instances >= ctx.config.max_total_instances {
            ctx.batch.truncated_by_limit = true;
            break;
        }

        let part_seed = mix_part_seed(parent_seed, depth, part_idx);
        let prob = part.spawn_probability.clamp(0.0, 1.0);
        if prob < 1.0 && unit_f32(part_seed) > prob {
            continue;
        }

        let r_yaw = unit_f32(splitmix64(part_seed ^ 0xA1B2_C3D4_E5F6_0718));
        let r_scale = unit_f32(splitmix64(part_seed ^ 0x5E6F_7081_92A3_B4C5));

        let yaw_jitter = if part.jitter_yaw_rad.abs() > 1e-6 {
            Quat::from_rotation_y((r_yaw - 0.5) * 2.0 * part.jitter_yaw_rad)
        } else {
            Quat::IDENTITY
        };
        let s_lo = part.jitter_scale_range[0]
            .min(part.jitter_scale_range[1])
            .max(0.01);
        let s_hi = part.jitter_scale_range[0]
            .max(part.jitter_scale_range[1])
            .max(s_lo);
        let scale_mult = s_lo + r_scale * (s_hi - s_lo);

        let jittered_local = AssemblyTransform {
            translation: part.local_transform.translation,
            rotation: (part.local_transform.rotation * yaw_jitter).normalize(),
            scale: part.local_transform.scale * scale_mult,
        };
        let local_from_root = parent_local.compose(&jittered_local);

        if part.emit_mesh {
            let world_transform = ctx.root_world.compose(&local_from_root);
            let base_lod = if part.lod_max_distance > 0.0 {
                part.lod_max_distance
            } else {
                prefab.default_lod_max_distance
            };
            let lod_max_distance = if ctx.config.scale_lod_with_instance {
                base_lod * world_transform.scale.max_element().max(0.01)
            } else {
                base_lod
            };

            let inst = ExpandedAssemblyInstance {
                meshlet_group_id: part.meshlet_group_id,
                material_slot: part.material_slot,
                world_transform,
                local_transform: local_from_root,
                lod_max_distance,
                source_point_index: ctx.source_point_index,
                part_seed,
            };

            let bucket = ctx
                .batch
                .buckets
                .entry(part.meshlet_group_id)
                .or_insert_with(|| MeshletDrawBucket {
                    meshlet_group_id: part.meshlet_group_id,
                    instances: Vec::new(),
                    instance_count: 0,
                    max_lod_distance: 0.0,
                });
            bucket.instances.push(inst);
            bucket.instance_count = bucket.instances.len() as u32;
            bucket.max_lod_distance = bucket.max_lod_distance.max(lod_max_distance);
            ctx.batch.total_instances += 1;
        }

        if let Some(sub_id) = &part.sub_assembly_id
            && !active_ids.contains(sub_id.as_str())
            && let Some(sub_prefab) = ctx.catalog.get(sub_id)
        {
            expand_prefab_recursive(
                ctx,
                sub_prefab,
                local_from_root,
                part_seed,
                depth + 1,
                active_ids,
            );
        }
    }

    active_ids.remove(prefab.assembly_id.as_str());
}

/// Deterministically expands placed scatter points against [`NaniteAssemblyCatalog`]
/// into compact part transforms bucketed by `meshlet_group_id`.
#[must_use]
pub fn expand_nanite_assemblies(
    placements: &[AssemblyScatterPlacement],
    catalog: &NaniteAssemblyCatalog,
    config: &AssemblyExpansionConfig,
) -> ExpandedAssemblyBatch {
    let mut batch = ExpandedAssemblyBatch::default();

    for (point_idx, placement) in placements.iter().enumerate() {
        if batch.total_instances >= config.max_total_instances {
            batch.truncated_by_limit = true;
            break;
        }

        let Some(prefab) = catalog.get(&placement.assembly_id) else {
            batch.skipped_points += 1;
            continue;
        };

        let yaw_rot = Quat::from_rotation_y(placement.point.rotation_yaw);
        let root_rot = if placement.align_to_normal {
            let n = placement.surface_normal.normalize_or(Vec3::Y);
            (Quat::from_rotation_arc(Vec3::Y, n) * yaw_rot).normalize()
        } else {
            yaw_rot
        };
        let root_world = AssemblyTransform {
            translation: placement.point.position,
            rotation: root_rot,
            scale: placement.point.scale,
        };

        let mut ctx = ExpansionContext {
            catalog,
            config,
            root_world,
            source_point_index: point_idx,
            batch: &mut batch,
        };
        let mut active_ids = BTreeSet::new();
        expand_prefab_recursive(
            &mut ctx,
            prefab,
            AssemblyTransform::IDENTITY,
            placement.point.seed,
            0,
            &mut active_ids,
        );
    }

    batch
}

// ============================================================================
// 3. PCG Water & River Spline Sampler (`PCGWaterInterop` Clean-Room Port)
// ============================================================================

/// Per-vertex water spline attributes mirroring UE 5.9 `UWaterSplineMetadata`
/// (`Depth`, `WaterVelocityScalar`, `RiverWidth`, `AudioIntensity`) in metric units.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaterSplineNodeMeta {
    /// Centerline channel depth in meters (`>= 0.0`).
    pub depth: f32,
    /// Water current speed along spline tangent (`m/s`).
    pub flow_speed: f32,
    /// River half-width from centerline to each bank in meters (`>= 0.05`).
    pub river_half_width: f32,
    /// Audio intensity scalar along the river (`0.0..=1.0+`).
    pub audio_intensity: f32,
    /// Normalized turbulence / whitewater intensity (`0.0..=1.0`).
    pub turbulence: f32,
}

impl Default for WaterSplineNodeMeta {
    fn default() -> Self {
        Self {
            depth: 1.5,
            flow_speed: 1.28,
            river_half_width: 8.0,
            audio_intensity: 0.5,
            turbulence: 0.15,
        }
    }
}

impl WaterSplineNodeMeta {
    fn lerp(a: Self, b: Self, t: f32) -> Self {
        let u = smoothstep_cubic(t);
        Self {
            depth: (a.depth + (b.depth - a.depth) * u).max(0.0),
            flow_speed: a.flow_speed + (b.flow_speed - a.flow_speed) * u,
            river_half_width: (a.river_half_width + (b.river_half_width - a.river_half_width) * u)
                .max(0.05),
            audio_intensity: (a.audio_intensity + (b.audio_intensity - a.audio_intensity) * u)
                .max(0.0),
            turbulence: (a.turbulence + (b.turbulence - a.turbulence) * u).clamp(0.0, 1.0),
        }
    }
}

/// Ecological / hydrological PCG scatter zone classification relative to a water spline.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum WaterZoneKind {
    DeepChannel,
    RapidsFoam,
    WetShoreBoulders,
    RiparianReeds,
    DryUpland,
}

/// Thresholds governing [`PcgWaterRiverSampler`] zone classification and wetness falloff.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaterClassificationConfig {
    /// Minimum local water depth (meters) required to classify calm water as `DeepChannel`.
    pub deep_channel_min_depth: f32,
    /// Minimum flow speed (`m/s`) triggering `RapidsFoam` inside the wetted channel.
    pub rapids_min_speed: f32,
    /// Minimum turbulence (`0..=1`) triggering `RapidsFoam` inside the wetted channel.
    pub rapids_min_turbulence: f32,
    /// Distance outside shoreline (`0..=wet_shore_width_m`) classified as `WetShoreBoulders`.
    pub wet_shore_width_m: f32,
    /// Outer edge of the riparian bank (`wet_shore_width_m..=riparian_reeds_max_distance_m`)
    /// classified as `RiparianReeds`.
    pub riparian_reeds_max_distance_m: f32,
    /// Distance from shoreline where soil `wetness` decays smoothly from `1.0` to `0.0`.
    pub wetness_falloff_distance_m: f32,
    /// Arc-length discretization step (meters) along the spline curve.
    pub sample_step_m: f32,
    /// When `true`, distance to river centerline uses planar XZ distance.
    pub use_2d_xz_distance: bool,
}

impl Default for WaterClassificationConfig {
    fn default() -> Self {
        Self {
            deep_channel_min_depth: 1.0,
            rapids_min_speed: 3.0,
            rapids_min_turbulence: 0.55,
            wet_shore_width_m: 2.5,
            riparian_reeds_max_distance_m: 8.5,
            wetness_falloff_distance_m: 10.0,
            sample_step_m: 0.5,
            use_2d_xz_distance: true,
        }
    }
}

/// Hydrological & riparian attributes annotated onto a PCG point by [`PcgWaterRiverSampler`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaterPointAnnotation {
    /// Local submerged depth in meters (`0.0` outside the shoreline).
    pub water_depth: f32,
    /// 3D world-space water current velocity vector (`Vec3::ZERO` outside the shoreline).
    pub flow_velocity: Vec3,
    /// Signed distance to shoreline in meters (`< 0.0` underwater, `0.0` shoreline, `> 0.0` land).
    pub shore_signed_distance: f32,
    /// Normalized surface/soil wetness (`1.0` underwater -> `0.0` dry upland).
    pub wetness: f32,
    /// Interpolated water audio intensity at closest spline station.
    pub audio_intensity: f32,
    /// Classified hydrological/riparian PCG zone.
    pub zone: WaterZoneKind,
    /// Arc-length coordinate along the spline (meters).
    pub spline_distance_m: f32,
    /// Unit downstream flow tangent of the nearest river section.
    pub nearest_channel_tangent: Vec3,
}

/// A [`PcgPoint`] paired with its evaluated [`WaterPointAnnotation`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WaterAnnotatedPcgPoint {
    pub point: PcgPoint,
    pub water: WaterPointAnnotation,
}

#[derive(Clone, Copy, Debug)]
struct RiverPolylineSample {
    position: Vec3,
    tangent: Vec3,
    arc_distance: f32,
    meta: WaterSplineNodeMeta,
}

/// River/shoreline curve sampler adapting UE 5.9 `PCGWaterInterop` (`UPCGWaterSplineData`)
/// with signed shoreline distance, 3D flow alignment, wetness falloff, and 5-zone taxonomy.
#[derive(Clone, Debug)]
pub struct PcgWaterRiverSampler {
    spline: CatmullRomSpline3D,
    node_meta: Vec<WaterSplineNodeMeta>,
    pub config: WaterClassificationConfig,
    samples: Vec<RiverPolylineSample>,
    spatial_grid: PolylineXzSpatialGrid,
}

impl PcgWaterRiverSampler {
    /// Constructs a river sampler from 3D control points and per-vertex [`WaterSplineNodeMeta`].
    #[must_use]
    pub fn new(
        control_points: Vec<Vec3>,
        mut node_meta: Vec<WaterSplineNodeMeta>,
        is_closed: bool,
        config: WaterClassificationConfig,
    ) -> Self {
        let count = control_points.len();
        if node_meta.is_empty() {
            node_meta.resize(count, WaterSplineNodeMeta::default());
        } else if node_meta.len() < count {
            let last = *node_meta.last().unwrap_or(&WaterSplineNodeMeta::default());
            node_meta.resize(count, last);
        } else {
            node_meta.truncate(count);
        }

        let spline = CatmullRomSpline3D::new(control_points, is_closed);
        let samples = Self::build_samples(&spline, &node_meta, is_closed, config.sample_step_m);
        let segments: Vec<(Vec3, Vec3)> = samples
            .windows(2)
            .map(|w| (w[0].position, w[1].position))
            .collect();
        let grid_cell = config.wetness_falloff_distance_m.max(4.0);
        let spatial_grid = PolylineXzSpatialGrid::from_segments(segments, grid_cell);

        Self {
            spline,
            node_meta,
            config,
            samples,
            spatial_grid,
        }
    }

    /// Convenience constructor applying uniform [`WaterSplineNodeMeta`] across all control points.
    #[must_use]
    pub fn uniform(
        control_points: Vec<Vec3>,
        is_closed: bool,
        meta: WaterSplineNodeMeta,
        config: WaterClassificationConfig,
    ) -> Self {
        let count = control_points.len();
        Self::new(control_points, vec![meta; count], is_closed, config)
    }

    /// Total arc length of the underlying river spline in meters.
    #[must_use]
    pub fn total_length(&self) -> f32 {
        self.spline.total_length()
    }

    /// Number of spline control points.
    #[must_use]
    pub fn control_point_count(&self) -> usize {
        self.spline.point_count()
    }

    /// Evaluates water depth, 3D flow velocity, signed shore distance, wetness, and
    /// [`WaterZoneKind`] at world position `position`.
    #[must_use]
    pub fn sample_point(&self, position: Vec3) -> WaterPointAnnotation {
        if self.samples.len() < 2 {
            return WaterPointAnnotation {
                water_depth: 0.0,
                flow_velocity: Vec3::ZERO,
                shore_signed_distance: 1.0e6,
                wetness: 0.0,
                audio_intensity: 0.0,
                zone: WaterZoneKind::DryUpland,
                spline_distance_m: 0.0,
                nearest_channel_tangent: Vec3::Z,
            };
        }

        let (dist_from_center, arc_dist, tangent, meta) = self.project_onto_river(position);
        let half_width = meta.river_half_width.max(0.05);
        let shore_signed_distance = dist_from_center - half_width;

        let (water_depth, flow_velocity, wetness) = if shore_signed_distance < 0.0 {
            let radial_norm = (dist_from_center / half_width).clamp(0.0, 1.0);
            let depth = (meta.depth * (1.0 - radial_norm * radial_norm)).max(0.0);
            let vel = tangent * meta.flow_speed;
            (depth, vel, 1.0)
        } else {
            let falloff = self.config.wetness_falloff_distance_m.max(0.0);
            let wet = if falloff <= 1e-5 {
                if shore_signed_distance <= 1e-5 {
                    1.0
                } else {
                    0.0
                }
            } else {
                1.0 - smoothstep_cubic((shore_signed_distance / falloff).clamp(0.0, 1.0))
            };
            (0.0, Vec3::ZERO, wet)
        };

        let zone = self.classify_zone(
            shore_signed_distance,
            water_depth,
            meta.flow_speed.abs(),
            meta.turbulence,
        );

        WaterPointAnnotation {
            water_depth,
            flow_velocity,
            shore_signed_distance,
            wetness,
            audio_intensity: meta.audio_intensity,
            zone,
            spline_distance_m: arc_dist,
            nearest_channel_tangent: tangent,
        }
    }

    /// Annotates an entire slice of [`PcgPoint`]s against this river/shoreline curve.
    #[must_use]
    pub fn annotate_points(&self, points: &[PcgPoint]) -> Vec<WaterAnnotatedPcgPoint> {
        points
            .iter()
            .cloned()
            .map(|point| {
                let water = self.sample_point(point.position);
                WaterAnnotatedPcgPoint { point, water }
            })
            .collect()
    }

    /// Annotates points and returns only those classified into `target_zone`.
    #[must_use]
    pub fn filter_by_zone(
        &self,
        points: &[PcgPoint],
        target_zone: WaterZoneKind,
    ) -> Vec<WaterAnnotatedPcgPoint> {
        self.annotate_points(points)
            .into_iter()
            .filter(|annotated| annotated.water.zone == target_zone)
            .collect()
    }

    /// Read-only access to stored per-vertex metadata.
    #[must_use]
    pub fn node_metadata(&self) -> &[WaterSplineNodeMeta] {
        &self.node_meta
    }

    fn classify_zone(
        &self,
        shore_signed_distance: f32,
        water_depth: f32,
        flow_speed_abs: f32,
        turbulence: f32,
    ) -> WaterZoneKind {
        if shore_signed_distance < 0.0 {
            if flow_speed_abs >= self.config.rapids_min_speed
                || turbulence >= self.config.rapids_min_turbulence
            {
                WaterZoneKind::RapidsFoam
            } else if water_depth >= self.config.deep_channel_min_depth {
                WaterZoneKind::DeepChannel
            } else {
                WaterZoneKind::WetShoreBoulders
            }
        } else if shore_signed_distance <= self.config.wet_shore_width_m.max(0.0) {
            WaterZoneKind::WetShoreBoulders
        } else if shore_signed_distance <= self.config.riparian_reeds_max_distance_m.max(0.0) {
            WaterZoneKind::RiparianReeds
        } else {
            WaterZoneKind::DryUpland
        }
    }

    fn project_onto_river(&self, p: Vec3) -> (f32, f32, Vec3, WaterSplineNodeMeta) {
        let (best_seg_idx, best_t, best_dist_sq) = self
            .spatial_grid
            .nearest_segment(p, self.config.use_2d_xz_distance);

        let s0 = self.samples[best_seg_idx];
        let s1 = self.samples[best_seg_idx + 1];
        let arc_dist = s0.arc_distance + (s1.arc_distance - s0.arc_distance) * best_t;
        let tangent = s0.tangent.lerp(s1.tangent, best_t).normalize_or(s0.tangent);
        let meta = WaterSplineNodeMeta::lerp(s0.meta, s1.meta, best_t);

        (best_dist_sq.sqrt(), arc_dist, tangent, meta)
    }

    fn build_samples(
        spline: &CatmullRomSpline3D,
        node_meta: &[WaterSplineNodeMeta],
        is_closed: bool,
        sample_step_m: f32,
    ) -> Vec<RiverPolylineSample> {
        let total_len = spline.total_length();
        let n = node_meta.len();
        if n < 2 || total_len <= 1e-5 {
            return Vec::new();
        }

        let step = sample_step_m.max(0.05);
        let num_steps = ((total_len / step).ceil() as usize).max(16);
        let mut samples = Vec::with_capacity(num_steps + 1);

        for i in 0..=num_steps {
            let dist = (i as f32 / num_steps as f32) * total_len;
            let position = spline.sample_position(dist);
            let tangent = spline.sample_tangent(dist).normalize_or(Vec3::Z);
            let (seg_idx, u) = spline.distance_to_segment_u(dist);
            let i0 = seg_idx % n;
            let i1 = if is_closed {
                (seg_idx + 1) % n
            } else {
                (seg_idx + 1).min(n - 1)
            };
            let meta = WaterSplineNodeMeta::lerp(node_meta[i0], node_meta[i1], u);
            samples.push(RiverPolylineSample {
                position,
                tangent,
                arc_distance: dist,
                meta,
            });
        }

        samples
    }
}

// ============================================================================
// 4. EZRiver Procedural River Ribbon, Waterfall Detector & Terrain Bed Carver
// ============================================================================

#[inline]
fn smoothstep_terraced(t: f32, steps: u32, strength: f32) -> f32 {
    let base = smoothstep_cubic(t);
    let alpha = strength.clamp(0.0, 1.0);
    if steps == 0 || alpha <= 1e-5 {
        return base;
    }
    let n = steps as f32;
    let scaled = base * n;
    let floor_step = scaled.floor();
    let frac = smoothstep_cubic(scaled.fract());
    let terraced = ((floor_step + frac) / n).clamp(0.0, 1.0);
    base + (terraced - base) * alpha
}

/// Hydrological slope regime along a procedural river ribbon (`EZRiver` cascade taxonomy).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum RiverSegmentKind {
    /// Gentle grade (`longitudinal_slope < rapids_slope_threshold` and low flow/turbulence).
    CalmFlow,
    /// Steep riffle/cascade (`rapids_slope_threshold <= longitudinal_slope <= waterfall_slope_threshold`).
    WhitewaterRapids,
    /// Steep cliff/drop cascade where downward `longitudinal_slope > waterfall_slope_threshold`.
    WaterfallDrop,
}

/// Single cross-section station sampled along a 3D river spline by [`ProceduralRiverGenerator`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RiverCrossSectionStation {
    /// Sequential index along the sampled ribbon.
    pub station_index: usize,
    /// Arc-length coordinate along the 3D river spline in meters.
    pub spline_distance_m: f32,
    /// World-space centerline position `[x, y, z]`.
    pub pos: Vec3,
    /// Unit downstream 3D tangent vector.
    pub tangent: Vec3,
    /// Unit horizontal lateral right vector (left-to-right bank direction).
    pub horizontal_right: Vec3,
    /// Total wetted river width from left bank to right bank in meters (`2 * half_width`).
    pub width: f32,
    /// Centerline channel depth in meters.
    pub depth: f32,
    /// Downward longitudinal slope `-tangent.y` (`sin(descent_angle)`, `> 0.0` flowing downhill).
    pub longitudinal_slope: f32,
    /// Effective water current speed (`m/s`).
    pub flow_speed: f32,
    /// Interpolated water audio intensity (`0.0..=1.0+`).
    pub audio_intensity: f32,
    /// Interpolated surface turbulence (`0.0..=1.0`).
    pub turbulence: f32,
    /// Classified river regime at this station.
    pub segment_kind: RiverSegmentKind,
}

/// Plunge-pool mist and foam emitter anchor automatically placed at the base of every
/// [`RiverSegmentKind::WaterfallDrop`] cascade.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlungePoolAnchor {
    /// Station index at the plunge-pool base.
    pub station_index: usize,
    /// Arc-length coordinate along the spline (meters).
    pub spline_distance_m: f32,
    /// World-space plunge-pool center at the waterfall base.
    pub position: Vec3,
    /// Unit downstream flow direction leaving the plunge pool.
    pub downstream_tangent: Vec3,
    /// Total vertical drop height of the preceding waterfall segment (meters).
    pub drop_height_m: f32,
    /// Recommended splash/foam/mist emitter radius in meters.
    pub pool_radius_m: f32,
    /// Normalized surface foam intensity.
    pub foam_intensity: f32,
    /// Normalized mist/spray particle emitter intensity.
    pub mist_intensity: f32,
    /// Recommended waterfall roar audio intensity.
    pub audio_intensity: f32,
}

/// Crossing construction recommendation emitted for shallow narrow river stations.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum RiverCrossingKind {
    /// Very shallow fordable narrow suitable for natural stepping stones.
    SteppingStones,
    /// Moderate-depth narrow suitable for a timber footbridge (`SM_PlatformLong_*` / `SM_WoodenPillar_*`).
    TimberBridge,
}

/// Bridge or stepping-stone crossing candidate automatically detected on shallow narrows.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RiverCrossingCandidate {
    /// Station index of this crossing center.
    pub station_index: usize,
    /// Arc-length coordinate along the spline (meters).
    pub spline_distance_m: f32,
    /// Centerline crossing position.
    pub center: Vec3,
    /// Left riverbank anchor position.
    pub left_bank: Vec3,
    /// Right riverbank anchor position.
    pub right_bank: Vec3,
    /// Unit span direction pointing from left bank to right bank.
    pub span_direction: Vec3,
    /// River span width across the banks in meters.
    pub width_m: f32,
    /// Water depth at the crossing centerline in meters.
    pub depth_m: f32,
    /// Crossing typology (`SteppingStones` vs `TimberBridge`).
    pub kind: RiverCrossingKind,
    /// Suggested number of intermediate support pillars (`0` for stepping stones or short spans).
    pub recommended_pillar_count: u32,
}

/// Configuration for [`ProceduralRiverGenerator`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProceduralRiverConfig {
    /// Arc-length station sampling step along the river spline in meters.
    pub sample_step_m: f32,
    /// Downward slope (`-tangent.y`) threshold above which calm water transitions to `WhitewaterRapids`.
    pub rapids_slope_threshold: f32,
    /// Downward slope (`-tangent.y`) threshold above which a station is classified as `WaterfallDrop`.
    pub waterfall_slope_threshold: f32,
    /// Flow speed (`m/s`) threshold also triggering `WhitewaterRapids`.
    pub rapids_min_flow_speed: f32,
    /// Turbulence threshold (`0..=1`) also triggering `WhitewaterRapids`.
    pub rapids_min_turbulence: f32,
    /// Multiplier from river width to plunge-pool foam/mist radius (`pool_radius = width * scale`).
    pub plunge_pool_radius_scale: f32,
    /// Scalar multiplier applied to emitted plunge-pool mist intensity.
    pub plunge_pool_mist_intensity: f32,
    /// Maximum centerline depth (m) eligible for a crossing candidate.
    pub crossing_max_depth_m: f32,
    /// Maximum river width (m) eligible for a crossing candidate.
    pub crossing_max_width_m: f32,
    /// Maximum downward slope allowed at a crossing candidate.
    pub crossing_max_slope: f32,
    /// Maximum depth (m) preferring `SteppingStones` over `TimberBridge`.
    pub stepping_stones_max_depth_m: f32,
    /// Minimum spacing (m) along the spline between emitted crossing candidates.
    pub min_crossing_spacing_m: f32,
    /// Channel cross-section exponent (`1.0` = V-channel, `2.0` = parabolic U-channel, `> 2.5` = flat-bottom U).
    pub channel_profile_power: f32,
    /// Width (m) of the bank shoulder outside the wetted shoreline where levees & terraces blend to terrain.
    pub bank_shoulder_width_m: f32,
    /// Raised natural levee height (m) along the riverbank crest (`0.0` disables raised levees).
    pub levee_height_m: f32,
    /// Number of natural bank terrace steps across the shoulder (`0` = smooth bank).
    pub bank_terrace_steps: u32,
    /// Strength (`0.0..=1.0`) of bank terracing modulation.
    pub bank_terrace_strength: f32,
}

impl Default for ProceduralRiverConfig {
    fn default() -> Self {
        Self {
            sample_step_m: 1.0,
            rapids_slope_threshold: 0.08,
            waterfall_slope_threshold: 0.35,
            rapids_min_flow_speed: 3.0,
            rapids_min_turbulence: 0.55,
            plunge_pool_radius_scale: 0.75,
            plunge_pool_mist_intensity: 1.0,
            crossing_max_depth_m: 0.90,
            crossing_max_width_m: 12.0,
            crossing_max_slope: 0.10,
            stepping_stones_max_depth_m: 0.45,
            min_crossing_spacing_m: 18.0,
            channel_profile_power: 2.0,
            bank_shoulder_width_m: 5.0,
            levee_height_m: 0.45,
            bank_terrace_steps: 2,
            bank_terrace_strength: 0.35,
        }
    }
}

/// Result returned by [`ProceduralRiverGenerator::evaluate_river_terrain_carve`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RiverTerrainCarveSample {
    /// Final terrain height after riverbed channel carving and bank levee/terracing.
    pub carved_height: f32,
    /// Signed height offset relative to input `base_terrain_height` (`< 0` carved, `> 0` levee raised).
    pub delta_height: f32,
    /// Interpolated water surface elevation (`Y`) at the nearest spline projection.
    pub water_surface_y: f32,
    /// Local carved water depth below `water_surface_y` (`0.0` outside channel).
    pub channel_depth: f32,
    /// Planar XZ distance from the river centerline in meters.
    pub lateral_distance_m: f32,
    /// Arc-length coordinate along the river spline in meters.
    pub spline_distance_m: f32,
    /// Blend influence weight (`1.0` inside channel, decaying `1.0 -> 0.0` across bank shoulder).
    pub bank_blend_weight: f32,
    /// `true` when the point lies inside the wetted river channel (`lateral_distance_m < half_width`).
    pub is_submerged: bool,
    /// `true` when the point lies on the sculpted bank/levee shoulder outside the wetted channel.
    pub is_levee_bank: bool,
    /// River flow regime at the nearest station.
    pub segment_kind: RiverSegmentKind,
}

/// `EZRiver` clean-room procedural river ribbon, automatic waterfall & plunge-pool segmenter,
/// shallow-narrows crossing detector, and terrain heightfield riverbed carver.
#[derive(Clone, Debug)]
pub struct ProceduralRiverGenerator {
    spline: CatmullRomSpline3D,
    node_meta: Vec<WaterSplineNodeMeta>,
    pub config: ProceduralRiverConfig,
    stations: Vec<RiverCrossSectionStation>,
    plunge_pool_anchors: Vec<PlungePoolAnchor>,
    crossing_candidates: Vec<RiverCrossingCandidate>,
    spatial_grid: PolylineXzSpatialGrid,
}

impl ProceduralRiverGenerator {
    /// Builds a [`ProceduralRiverGenerator`] from 3D control points and per-vertex [`WaterSplineNodeMeta`],
    /// immediately sampling cross-section stations, waterfall plunge pools, and crossing candidates.
    #[must_use]
    pub fn new(
        control_points: Vec<Vec3>,
        mut node_meta: Vec<WaterSplineNodeMeta>,
        is_closed: bool,
        config: ProceduralRiverConfig,
    ) -> Self {
        let count = control_points.len();
        if node_meta.is_empty() {
            node_meta.resize(count, WaterSplineNodeMeta::default());
        } else if node_meta.len() < count {
            let last = *node_meta.last().unwrap_or(&WaterSplineNodeMeta::default());
            node_meta.resize(count, last);
        } else {
            node_meta.truncate(count);
        }

        let spline = CatmullRomSpline3D::new(control_points, is_closed);
        let stations = Self::sample_stations(&spline, &node_meta, is_closed, &config);
        let plunge_pool_anchors = Self::detect_plunge_pools(&stations, &config);
        let crossing_candidates = Self::detect_crossings(&stations, &config);
        let segments: Vec<(Vec3, Vec3)> =
            stations.windows(2).map(|w| (w[0].pos, w[1].pos)).collect();
        let spatial_grid =
            PolylineXzSpatialGrid::from_segments(segments, config.bank_shoulder_width_m.max(4.0));

        Self {
            spline,
            node_meta,
            config,
            stations,
            plunge_pool_anchors,
            crossing_candidates,
            spatial_grid,
        }
    }

    /// Convenience constructor applying uniform [`WaterSplineNodeMeta`] along the entire spline.
    #[must_use]
    pub fn uniform(
        control_points: Vec<Vec3>,
        is_closed: bool,
        meta: WaterSplineNodeMeta,
        config: ProceduralRiverConfig,
    ) -> Self {
        let count = control_points.len();
        Self::new(control_points, vec![meta; count], is_closed, config)
    }

    /// Constructs a [`ProceduralRiverGenerator`] directly from an existing [`PcgWaterRiverSampler`].
    #[must_use]
    pub fn from_sampler(sampler: &PcgWaterRiverSampler, config: ProceduralRiverConfig) -> Self {
        Self::new(
            sampler.spline.control_points.clone(),
            sampler.node_meta.clone(),
            sampler.spline.is_closed,
            config,
        )
    }

    /// Creates a [`PcgWaterRiverSampler`] sharing the exact same river spline and node metadata.
    #[must_use]
    pub fn to_water_sampler(
        &self,
        water_config: WaterClassificationConfig,
    ) -> PcgWaterRiverSampler {
        PcgWaterRiverSampler::new(
            self.spline.control_points.clone(),
            self.node_meta.clone(),
            self.spline.is_closed,
            water_config,
        )
    }

    /// Total arc length of the river spline in meters.
    #[must_use]
    pub fn total_length(&self) -> f32 {
        self.spline.total_length()
    }

    /// Sampled cross-section stations `(pos, tangent, width, depth, longitudinal_slope)`.
    #[must_use]
    pub fn stations(&self) -> &[RiverCrossSectionStation] {
        &self.stations
    }

    /// Plunge-pool mist/foam emitter anchors detected at the base of every waterfall drop.
    #[must_use]
    pub fn plunge_pool_anchors(&self) -> &[PlungePoolAnchor] {
        &self.plunge_pool_anchors
    }

    /// Bridge and stepping-stone crossing candidates detected on shallow narrow stretches.
    #[must_use]
    pub fn crossing_candidates(&self) -> &[RiverCrossingCandidate] {
        &self.crossing_candidates
    }

    /// Returns all stations matching `kind` (`CalmFlow`, `WhitewaterRapids`, or `WaterfallDrop`).
    #[must_use]
    pub fn stations_of_kind(&self, kind: RiverSegmentKind) -> Vec<&RiverCrossSectionStation> {
        self.stations
            .iter()
            .filter(|s| s.segment_kind == kind)
            .collect()
    }

    /// Evaluates terrain heightfield carving at world `(x, z)` given `base_terrain_height`.
    ///
    /// Smoothly depresses terrain inside the wetted width into a configurable U/V channel profile
    /// (`channel_profile_power`), raises natural bank levees (`levee_height_m`), applies smooth
    /// bank terracing (`bank_terrace_steps`, `bank_terrace_strength`), and blends seamlessly back
    /// into `base_terrain_height` outside `half_width + bank_shoulder_width_m`.
    #[must_use]
    pub fn evaluate_river_terrain_carve(
        &self,
        x: f32,
        z: f32,
        base_terrain_height: f32,
    ) -> RiverTerrainCarveSample {
        if self.stations.len() < 2 {
            return RiverTerrainCarveSample {
                carved_height: base_terrain_height,
                delta_height: 0.0,
                water_surface_y: base_terrain_height,
                channel_depth: 0.0,
                lateral_distance_m: 1.0e6,
                spline_distance_m: 0.0,
                bank_blend_weight: 0.0,
                is_submerged: false,
                is_levee_bank: false,
                segment_kind: RiverSegmentKind::CalmFlow,
            };
        }

        let (best_seg_idx, best_t, best_dist_sq) = self
            .spatial_grid
            .nearest_segment(Vec3::new(x, 0.0, z), true);

        let s0 = self.stations[best_seg_idx];
        let s1 = self.stations[best_seg_idx + 1];
        let lateral_dist = best_dist_sq.sqrt();
        let water_surface_y = s0.pos.y + (s1.pos.y - s0.pos.y) * best_t;
        let spline_distance_m =
            s0.spline_distance_m + (s1.spline_distance_m - s0.spline_distance_m) * best_t;
        let half_width = (0.5 * (s0.width + (s1.width - s0.width) * best_t)).max(0.05);
        let depth = (s0.depth + (s1.depth - s0.depth) * best_t).max(0.0);
        let segment_kind = if best_t < 0.5 {
            s0.segment_kind
        } else {
            s1.segment_kind
        };

        let shoulder = self.config.bank_shoulder_width_m.max(0.0);
        if lateral_dist <= half_width {
            let r = (lateral_dist / half_width).clamp(0.0, 1.0);
            let power = self.config.channel_profile_power.clamp(0.75, 6.0);
            let channel_depth = depth * (1.0 - r.powf(power)).clamp(0.0, 1.0);
            let carved_height = water_surface_y - channel_depth;
            RiverTerrainCarveSample {
                carved_height,
                delta_height: carved_height - base_terrain_height,
                water_surface_y,
                channel_depth,
                lateral_distance_m: lateral_dist,
                spline_distance_m,
                bank_blend_weight: 1.0,
                is_submerged: true,
                is_levee_bank: false,
                segment_kind,
            }
        } else if shoulder > 1e-5 && lateral_dist < half_width + shoulder {
            let s = ((lateral_dist - half_width) / shoulder).clamp(0.0, 1.0);
            let terrace_t = smoothstep_terraced(
                s,
                self.config.bank_terrace_steps,
                self.config.bank_terrace_strength,
            );
            let base_blend = water_surface_y + (base_terrain_height - water_surface_y) * terrace_t;

            // Natural levee rises smoothly from shoreline (s=0) to crest (s=0.30), then steps
            // gently down across terraced shoulders back to native terrain (s=1.0).
            const LEVEE_CREST: f32 = 0.30;
            let levee_shape = if s <= LEVEE_CREST {
                smoothstep_cubic(s / LEVEE_CREST)
            } else {
                let fall = (s - LEVEE_CREST) / (1.0 - LEVEE_CREST);
                1.0 - smoothstep_terraced(
                    fall,
                    self.config.bank_terrace_steps,
                    self.config.bank_terrace_strength,
                )
            };
            let levee_offset = self.config.levee_height_m.max(0.0) * levee_shape;
            let carved_height = base_blend + levee_offset;
            RiverTerrainCarveSample {
                carved_height,
                delta_height: carved_height - base_terrain_height,
                water_surface_y,
                channel_depth: 0.0,
                lateral_distance_m: lateral_dist,
                spline_distance_m,
                bank_blend_weight: (1.0 - terrace_t).clamp(0.0, 1.0),
                is_submerged: false,
                is_levee_bank: true,
                segment_kind,
            }
        } else {
            RiverTerrainCarveSample {
                carved_height: base_terrain_height,
                delta_height: 0.0,
                water_surface_y,
                channel_depth: 0.0,
                lateral_distance_m: lateral_dist,
                spline_distance_m,
                bank_blend_weight: 0.0,
                is_submerged: false,
                is_levee_bank: false,
                segment_kind,
            }
        }
    }

    /// Carves the river channel, raised levees, and bank terraces directly into a row-major
    /// terrain heightfield grid (`heights[row * width + col]`).
    pub fn carve_heightfield(
        &self,
        origin_xz: [f32; 2],
        cell_size_m: f32,
        width: usize,
        height: usize,
        heights: &mut [f32],
    ) {
        let step = cell_size_m.max(0.05);
        for row in 0..height {
            let z = origin_xz[1] + (row as f32) * step;
            for col in 0..width {
                let idx = row * width + col;
                if let Some(h) = heights.get_mut(idx) {
                    let x = origin_xz[0] + (col as f32) * step;
                    *h = self.evaluate_river_terrain_carve(x, z, *h).carved_height;
                }
            }
        }
    }

    fn sample_stations(
        spline: &CatmullRomSpline3D,
        node_meta: &[WaterSplineNodeMeta],
        is_closed: bool,
        config: &ProceduralRiverConfig,
    ) -> Vec<RiverCrossSectionStation> {
        let total_len = spline.total_length();
        let n = node_meta.len();
        if n < 2 || total_len <= 1e-5 {
            return Vec::new();
        }

        let step = config.sample_step_m.max(0.1);
        let num_steps = ((total_len / step).ceil() as usize).max(16);
        let mut stations = Vec::with_capacity(num_steps + 1);
        let mut prev_right = Vec3::X;

        for i in 0..=num_steps {
            let dist = (i as f32 / num_steps as f32) * total_len;
            let pos = spline.sample_position(dist);
            let tangent = spline.sample_tangent(dist).normalize_or(Vec3::Z);
            let (seg_idx, u) = spline.distance_to_segment_u(dist);
            let i0 = seg_idx % n;
            let i1 = if is_closed {
                (seg_idx + 1) % n
            } else {
                (seg_idx + 1).min(n - 1)
            };
            let meta = WaterSplineNodeMeta::lerp(node_meta[i0], node_meta[i1], u);

            let horiz = Vec3::new(tangent.x, 0.0, tangent.z);
            let horizontal_right = if horiz.length_squared() > 1e-6 {
                let r = horiz.cross(Vec3::Y).normalize_or(prev_right);
                prev_right = r;
                r
            } else {
                prev_right
            };

            let longitudinal_slope = -tangent.y;
            let effective_speed = if longitudinal_slope > 0.0 {
                meta.flow_speed
                    .max(meta.flow_speed + longitudinal_slope * 6.0)
            } else {
                meta.flow_speed
            };

            let segment_kind = if longitudinal_slope > config.waterfall_slope_threshold {
                RiverSegmentKind::WaterfallDrop
            } else if longitudinal_slope >= config.rapids_slope_threshold
                || effective_speed.abs() >= config.rapids_min_flow_speed
                || meta.turbulence >= config.rapids_min_turbulence
            {
                RiverSegmentKind::WhitewaterRapids
            } else {
                RiverSegmentKind::CalmFlow
            };

            stations.push(RiverCrossSectionStation {
                station_index: i,
                spline_distance_m: dist,
                pos,
                tangent,
                horizontal_right,
                width: (meta.river_half_width * 2.0).max(0.1),
                depth: meta.depth.max(0.0),
                longitudinal_slope,
                flow_speed: effective_speed,
                audio_intensity: meta.audio_intensity,
                turbulence: meta.turbulence,
                segment_kind,
            });
        }

        stations
    }

    fn detect_plunge_pools(
        stations: &[RiverCrossSectionStation],
        config: &ProceduralRiverConfig,
    ) -> Vec<PlungePoolAnchor> {
        let mut anchors = Vec::new();
        let mut i = 0;
        while i < stations.len() {
            if stations[i].segment_kind != RiverSegmentKind::WaterfallDrop {
                i += 1;
                continue;
            }
            let start_idx = i;
            while i + 1 < stations.len()
                && stations[i + 1].segment_kind == RiverSegmentKind::WaterfallDrop
            {
                i += 1;
            }
            let end_idx = i;
            let base_idx = (end_idx + 1).min(stations.len() - 1);
            let crest = stations[start_idx];
            let base = stations[base_idx];

            let drop_height_m = (crest.pos.y - base.pos.y).max(0.0);
            let pool_radius_m = (base.width * config.plunge_pool_radius_scale.max(0.15)).max(1.5);
            let foam_intensity = (0.65 + 0.12 * drop_height_m).clamp(0.5, 2.5);
            let mist_intensity = ((0.45 + 0.10 * drop_height_m)
                * config.plunge_pool_mist_intensity.max(0.0))
            .clamp(0.1, 3.0);
            let audio_intensity = base
                .audio_intensity
                .max((0.7 + 0.08 * drop_height_m).clamp(0.5, 2.0));

            anchors.push(PlungePoolAnchor {
                station_index: base.station_index,
                spline_distance_m: base.spline_distance_m,
                position: base.pos,
                downstream_tangent: base.tangent,
                drop_height_m,
                pool_radius_m,
                foam_intensity,
                mist_intensity,
                audio_intensity,
            });

            i = end_idx + 1;
        }
        anchors
    }

    fn detect_crossings(
        stations: &[RiverCrossSectionStation],
        config: &ProceduralRiverConfig,
    ) -> Vec<RiverCrossingCandidate> {
        let mut candidates: Vec<RiverCrossingCandidate> = Vec::new();
        let min_spacing = config.min_crossing_spacing_m.max(1.0);
        let mut last_crossing_dist = f32::NEG_INFINITY;

        let is_fordable = |s: &RiverCrossSectionStation| -> bool {
            s.segment_kind == RiverSegmentKind::CalmFlow
                && s.longitudinal_slope.abs() <= config.crossing_max_slope
                && s.depth <= config.crossing_max_depth_m
                && s.width <= config.crossing_max_width_m
        };

        let mut i = 0;
        while i < stations.len() {
            if !is_fordable(&stations[i]) {
                i += 1;
                continue;
            }
            let start = i;
            while i + 1 < stations.len() && is_fordable(&stations[i + 1]) {
                i += 1;
            }
            let end = i;

            // Choose the shallowest, narrowest station inside this fordable reach while
            // respecting min_crossing_spacing_m between consecutive candidates.
            let mut best: Option<&RiverCrossSectionStation> = None;
            let mut best_cost = f32::INFINITY;
            for s in &stations[start..=end] {
                if s.spline_distance_m - last_crossing_dist < min_spacing {
                    continue;
                }
                let cost = s.width * (1.0 + s.depth);
                if cost < best_cost {
                    best_cost = cost;
                    best = Some(s);
                }
            }

            if let Some(s) = best {
                let half_w = 0.5 * s.width;
                let left_bank = s.pos - s.horizontal_right * half_w;
                let right_bank = s.pos + s.horizontal_right * half_w;
                let kind = if s.depth <= config.stepping_stones_max_depth_m {
                    RiverCrossingKind::SteppingStones
                } else {
                    RiverCrossingKind::TimberBridge
                };
                let recommended_pillar_count = match kind {
                    RiverCrossingKind::SteppingStones => 0,
                    RiverCrossingKind::TimberBridge => {
                        if s.width <= 6.0 {
                            2
                        } else {
                            4
                        }
                    }
                };
                candidates.push(RiverCrossingCandidate {
                    station_index: s.station_index,
                    spline_distance_m: s.spline_distance_m,
                    center: s.pos,
                    left_bank,
                    right_bank,
                    span_direction: s.horizontal_right,
                    width_m: s.width,
                    depth_m: s.depth,
                    kind,
                    recommended_pillar_count,
                });
                last_crossing_dist = s.spline_distance_m;
            }

            i = end + 1;
        }

        candidates
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn biome_taxonomy_climate_weights_sum_to_one_and_blend_smooth_ecotones() {
        let resolver = BiomeTaxonomyResolver::with_default_world_presets(30.0);

        // 1. Every world preset's exact climate center selects that preset cleanly & sums to 1.0.
        for preset in BiomePreset::ALL {
            let def = preset.into_definition();
            let sample = ClimateSample {
                temperature: def.climate.target_temperature,
                moisture: def.climate.target_moisture,
                altitude: def.climate.target_altitude,
                volcanic_ash: def.climate.target_volcanic_ash,
            };
            let res = resolver.evaluate_climate(sample);
            assert_eq!(res.dominant_biome_id, def.id);
            assert!(
                (res.total_weight() - 1.0).abs() < 1e-5,
                "sum must be 1.0 for {preset:?}, got {}",
                res.total_weight()
            );
            assert!(res.weight_for(&def.id) > 0.7);
        }

        // 2. Smooth ecotone sweep between TropicalCaribbeanCoast and VolcanicBasaltCaldera.
        let coast = BiomePreset::TropicalCaribbeanCoast.into_definition();
        let caldera = BiomePreset::VolcanicBasaltCaldera.into_definition();
        let mut prev_caldera_weight = -1.0_f32;
        let mut w_start = 0.0_f32;
        let mut w_mid = 0.0_f32;
        let mut w_end = 0.0_f32;
        for step in 0..=10 {
            let t = step as f32 / 10.0;
            let sample = ClimateSample {
                temperature: coast.climate.target_temperature
                    + (caldera.climate.target_temperature - coast.climate.target_temperature) * t,
                moisture: coast.climate.target_moisture
                    + (caldera.climate.target_moisture - coast.climate.target_moisture) * t,
                altitude: coast.climate.target_altitude
                    + (caldera.climate.target_altitude - coast.climate.target_altitude) * t,
                volcanic_ash: coast.climate.target_volcanic_ash
                    + (caldera.climate.target_volcanic_ash - coast.climate.target_volcanic_ash) * t,
            };
            let res = resolver.evaluate_climate(sample);
            assert!(
                (res.total_weight() - 1.0).abs() < 1e-5,
                "ecotone weights must sum to 1.0 at t={t}"
            );
            let cw = res.weight_for(&caldera.id);
            assert!(
                cw >= prev_caldera_weight,
                "caldera blend weight must be monotonically non-decreasing along ecotone (t={t}: {cw} < {prev_caldera_weight})"
            );
            if step == 0 {
                w_start = cw;
            } else if step == 3 {
                w_mid = cw;
            } else if step == 10 {
                w_end = cw;
            }
            prev_caldera_weight = cw;
        }
        assert!(w_end > w_mid && w_mid > w_start);

        // 3. Midpoint ecotone between TropicalCaribbeanCoast and NileOasisGarden has mixed weights.
        let nile = BiomePreset::NileOasisGarden.into_definition();
        let midpoint = ClimateSample {
            temperature: 0.5 * (coast.climate.target_temperature + nile.climate.target_temperature),
            moisture: 0.5 * (coast.climate.target_moisture + nile.climate.target_moisture),
            altitude: 0.5 * (coast.climate.target_altitude + nile.climate.target_altitude),
            volcanic_ash: 0.5
                * (coast.climate.target_volcanic_ash + nile.climate.target_volcanic_ash),
        };
        let mid_res = resolver.evaluate_climate(midpoint);
        assert!((mid_res.total_weight() - 1.0).abs() < 1e-5);
        assert!(mid_res.weight_for(&coast.id) > 0.25 && mid_res.weight_for(&coast.id) < 0.75);
        assert!(mid_res.weight_for(&nile.id) > 0.25 && mid_res.weight_for(&nile.id) < 0.75);
    }

    #[test]
    fn voronoi_ecotone_and_hybrid_weights_sum_to_one_across_boundaries() {
        let mut resolver = BiomeTaxonomyResolver::with_default_world_presets(20.0);
        resolver.add_voronoi_seed(VoronoiBiomeSeed::new(
            BiomePreset::NileOasisGarden.id(),
            [0.0, 0.0],
        ));
        resolver.add_voronoi_seed(VoronoiBiomeSeed::new(
            BiomePreset::AegeanMarbleHill.id(),
            [100.0, 0.0],
        ));
        resolver.add_voronoi_seed(VoronoiBiomeSeed::new(
            BiomePreset::AlpineForest.id(),
            [50.0, 80.0],
        ));

        // Deep inside NileOasisGarden cell.
        let inner = resolver.evaluate_spatial_voronoi([5.0, 0.0]);
        assert_eq!(inner.dominant_biome_id, BiomePreset::NileOasisGarden.id());
        assert!((inner.total_weight() - 1.0).abs() < 1e-5);
        assert!((inner.weight_for(BiomePreset::NileOasisGarden.id()) - 1.0).abs() < 1e-5);

        // Exact bisector at x=50 between NileOasisGarden (0,0) and AegeanMarbleHill (100,0).
        let bisector = resolver.evaluate_spatial_voronoi([50.0, 0.0]);
        assert!((bisector.total_weight() - 1.0).abs() < 1e-5);
        assert!(
            (bisector.weight_for(BiomePreset::NileOasisGarden.id()) - 0.5).abs() < 1e-4,
            "bisector weight should be 0.5"
        );
        assert!(
            (bisector.weight_for(BiomePreset::AegeanMarbleHill.id()) - 0.5).abs() < 1e-4,
            "bisector weight should be 0.5"
        );

        // Smooth transition from x=40 -> x=60 across the 20m ecotone falloff.
        let left_side = resolver.evaluate_spatial_voronoi([42.0, 0.0]);
        let right_side = resolver.evaluate_spatial_voronoi([58.0, 0.0]);
        assert!((left_side.total_weight() - 1.0).abs() < 1e-5);
        assert!((right_side.total_weight() - 1.0).abs() < 1e-5);
        assert!(
            left_side.weight_for(BiomePreset::NileOasisGarden.id())
                > right_side.weight_for(BiomePreset::NileOasisGarden.id())
        );

        // Hybrid climate + spatial blend with max_active_biomes truncation still sums to 1.0.
        resolver.max_active_biomes = 2;
        let hybrid = resolver.evaluate_hybrid(
            [46.0, 5.0],
            ClimateSample {
                temperature: 0.78,
                moisture: 0.50,
                altitude: 90.0,
                volcanic_ash: 0.02,
            },
            0.5,
        );
        assert_eq!(hybrid.weights.len(), 2);
        assert!((hybrid.total_weight() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn nanite_assembly_expands_deterministically_with_nested_hierarchy_and_meshlet_buckets() {
        let mut catalog = NaniteAssemblyCatalog::with_default_presets();

        // Register a nested composite mega-assembly combining a ColonialArcadePillar
        // and a CliffOutcropAssembly on an elevated plinth (plus a cycle guard check).
        catalog.register(NaniteAssemblyPrefab {
            assembly_id: "CoastalFortressBastion".into(),
            default_lod_max_distance: 250.0,
            parts: vec![
                NaniteAssemblyPart::sub_assembly(
                    "MountedPillar",
                    "ColonialArcadePillar",
                    AssemblyTransform::from_trs(
                        Vec3::new(0.0, 1.0, 0.0),
                        Quat::IDENTITY,
                        Vec3::ONE,
                    ),
                ),
                NaniteAssemblyPart::sub_assembly(
                    "MountedCliff",
                    "CliffOutcropAssembly",
                    AssemblyTransform::from_trs(
                        Vec3::new(4.0, 0.0, 0.0),
                        Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
                        Vec3::splat(0.5),
                    ),
                ),
                NaniteAssemblyPart::leaf(
                    "BastionCornerStone",
                    3001,
                    0,
                    AssemblyTransform::IDENTITY,
                    240.0,
                ),
            ],
        });

        let p1 = PcgPoint {
            position: Vec3::new(10.0, 2.0, -5.0),
            rotation_yaw: 0.0,
            scale: Vec3::splat(2.0),
            seed: 4242,
            ..Default::default()
        };
        let p2 = PcgPoint {
            position: Vec3::new(-15.0, 0.0, 8.0),
            rotation_yaw: std::f32::consts::FRAC_PI_4,
            scale: Vec3::ONE,
            seed: 9001,
            ..Default::default()
        };

        let placements = vec![
            AssemblyScatterPlacement::from_pcg_point(p1, "CoastalFortressBastion"),
            AssemblyScatterPlacement::from_pcg_point(p2, "ColonialArcadePillar"),
            AssemblyScatterPlacement::from_pcg_point(PcgPoint::default(), "MissingPrefab"),
        ];

        let cfg = AssemblyExpansionConfig::default();
        let batch_a = expand_nanite_assemblies(&placements, &catalog, &cfg);
        let batch_b = expand_nanite_assemblies(&placements, &catalog, &cfg);

        // Determinism check
        assert_eq!(batch_a, batch_b);
        assert_eq!(batch_a.skipped_points, 1);
        assert!(!batch_a.truncated_by_limit);
        assert!(batch_a.total_instances >= 9);

        // Every bucket is keyed cleanly by meshlet_group_id for single indirect draw submission.
        assert!(batch_a.indirect_draw_group_count() >= 5);
        for (&group_id, bucket) in &batch_a.buckets {
            assert_eq!(bucket.meshlet_group_id, group_id);
            assert_eq!(bucket.instance_count as usize, bucket.instances.len());
            assert!(
                bucket
                    .instances
                    .iter()
                    .all(|i| i.meshlet_group_id == group_id)
            );
        }

        // Verify TRS composition & scaled LOD distance on the bastion cornerstone from point 0 (scale 2.0).
        let corner_bucket = batch_a.instances_for_group(3001);
        assert_eq!(corner_bucket.len(), 1);
        assert_eq!(
            corner_bucket[0].world_transform.translation,
            Vec3::new(10.0, 2.0, -5.0)
        );
        assert!((corner_bucket[0].lod_max_distance - 480.0).abs() < 1e-4);

        // Verify nested sub-assembly local -> world TRS composition:
        // ColonialArcadePillar plinth at local y=0.25 inside MountedPillar at y=1.0 -> local y=1.25;
        // scaled by root scale 2.0 at translation y=2.0 -> world y = 2.0 + 2.0 * 1.25 = 4.5.
        let plinth_bucket = batch_a.instances_for_group(2001);
        assert_eq!(plinth_bucket.len(), 2);
        let bastion_plinth = plinth_bucket
            .iter()
            .find(|i| i.source_point_index == 0)
            .expect("bastion plinth");
        assert!((bastion_plinth.local_transform.translation.y - 1.25).abs() < 1e-4);
        assert!((bastion_plinth.world_transform.translation.y - 4.5).abs() < 1e-4);
    }

    #[test]
    fn nanite_assembly_cycle_guard_and_instance_cap_prevent_runaway() {
        let mut catalog = NaniteAssemblyCatalog::new();
        catalog.register(NaniteAssemblyPrefab {
            assembly_id: "CyclicA".into(),
            default_lod_max_distance: 100.0,
            parts: vec![
                NaniteAssemblyPart::leaf("LeafA", 77, 0, AssemblyTransform::IDENTITY, 50.0),
                NaniteAssemblyPart::sub_assembly("LoopToB", "CyclicB", AssemblyTransform::IDENTITY),
            ],
        });
        catalog.register(NaniteAssemblyPrefab {
            assembly_id: "CyclicB".into(),
            default_lod_max_distance: 100.0,
            parts: vec![
                NaniteAssemblyPart::leaf("LeafB", 78, 0, AssemblyTransform::IDENTITY, 50.0),
                NaniteAssemblyPart::sub_assembly("LoopToA", "CyclicA", AssemblyTransform::IDENTITY),
            ],
        });

        let placements = vec![AssemblyScatterPlacement::from_pcg_point(
            PcgPoint::default(),
            "CyclicA",
        )];
        let batch =
            expand_nanite_assemblies(&placements, &catalog, &AssemblyExpansionConfig::default());
        assert_eq!(batch.total_instances, 2);
        assert_eq!(batch.instances_for_group(77).len(), 1);
        assert_eq!(batch.instances_for_group(78).len(), 1);

        // Verify max_total_instances truncation & normal alignment.
        let cap_cfg = AssemblyExpansionConfig {
            max_total_instances: 1,
            ..Default::default()
        };
        let capped = expand_nanite_assemblies(&placements, &catalog, &cap_cfg);
        assert!(capped.truncated_by_limit);
        assert_eq!(capped.total_instances, 1);

        let sloped = AssemblyScatterPlacement {
            point: PcgPoint {
                position: Vec3::new(1.0, 2.0, 3.0),
                ..Default::default()
            },
            surface_normal: Vec3::new(0.0, 1.0, 1.0).normalize(),
            align_to_normal: true,
            assembly_id: "CyclicA".into(),
        };
        let aligned =
            expand_nanite_assemblies(&[sloped], &catalog, &AssemblyExpansionConfig::default());
        let inst = &aligned.instances_for_group(77)[0];
        let mat = inst.world_transform.to_mat4();
        assert!((mat.transform_point3(Vec3::ZERO) - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-4);
        assert!(
            (inst.world_transform.rotation * Vec3::Y).dot(Vec3::new(0.0, 1.0, 1.0).normalize())
                > 0.99
        );
    }

    #[test]
    fn water_river_sampler_classifies_all_five_zones_and_aligns_flow() {
        let control_points = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(20.0, 0.0, 0.0),
            Vec3::new(40.0, 0.0, 0.0),
            Vec3::new(60.0, 0.0, 0.0),
        ];
        // Upstream (x=0..20) is a calm deep channel; downstream (x=40..60) accelerates into rapids.
        let node_meta = vec![
            WaterSplineNodeMeta {
                depth: 3.0,
                flow_speed: 1.2,
                river_half_width: 5.0,
                audio_intensity: 0.25,
                turbulence: 0.1,
            },
            WaterSplineNodeMeta {
                depth: 3.0,
                flow_speed: 1.4,
                river_half_width: 5.0,
                audio_intensity: 0.3,
                turbulence: 0.15,
            },
            WaterSplineNodeMeta {
                depth: 2.0,
                flow_speed: 4.5,
                river_half_width: 5.0,
                audio_intensity: 0.9,
                turbulence: 0.85,
            },
            WaterSplineNodeMeta {
                depth: 1.8,
                flow_speed: 5.0,
                river_half_width: 5.0,
                audio_intensity: 1.0,
                turbulence: 0.95,
            },
        ];

        let sampler = PcgWaterRiverSampler::new(
            control_points,
            node_meta,
            false,
            WaterClassificationConfig::default(),
        );

        // 1. Calm centerline -> DeepChannel, positive depth, +X flow alignment, wetness == 1.0.
        let deep = sampler.sample_point(Vec3::new(5.0, 0.0, 0.0));
        assert_eq!(deep.zone, WaterZoneKind::DeepChannel);
        assert!(deep.shore_signed_distance < -4.9);
        assert!((deep.water_depth - 3.0).abs() < 0.05);
        assert!((deep.wetness - 1.0).abs() < 1e-5);
        assert!(deep.flow_velocity.x > 1.0 && deep.flow_velocity.z.abs() < 1e-4);

        // 2. Fast downstream channel -> RapidsFoam, high flow speed along +X.
        let rapids = sampler.sample_point(Vec3::new(52.0, 0.0, 1.0));
        assert_eq!(rapids.zone, WaterZoneKind::RapidsFoam);
        assert!(rapids.shore_signed_distance < 0.0);
        assert!(rapids.flow_velocity.length() >= 4.0);
        assert!((rapids.wetness - 1.0).abs() < 1e-5);

        // 3. Immediate wet bank (+1.0m outside 5.0m half-width) -> WetShoreBoulders.
        let shore = sampler.sample_point(Vec3::new(10.0, 0.0, 6.0));
        assert_eq!(shore.zone, WaterZoneKind::WetShoreBoulders);
        assert!((shore.shore_signed_distance - 1.0).abs() < 0.1);
        assert_eq!(shore.water_depth, 0.0);
        assert_eq!(shore.flow_velocity, Vec3::ZERO);
        assert!(shore.wetness > 0.5 && shore.wetness < 1.0);

        // 4. Riparian bank (+5.0m outside shoreline) -> RiparianReeds.
        let reeds = sampler.sample_point(Vec3::new(10.0, 0.0, 10.0));
        assert_eq!(reeds.zone, WaterZoneKind::RiparianReeds);
        assert!((reeds.shore_signed_distance - 5.0).abs() < 0.1);
        assert!(reeds.wetness > 0.0 && reeds.wetness < shore.wetness);

        // 5. Far upland (+20.0m outside shoreline) -> DryUpland, zero wetness.
        let upland = sampler.sample_point(Vec3::new(10.0, 0.0, 25.0));
        assert_eq!(upland.zone, WaterZoneKind::DryUpland);
        assert!((upland.shore_signed_distance - 20.0).abs() < 0.1);
        assert_eq!(upland.water_depth, 0.0);
        assert_eq!(upland.wetness, 0.0);

        // 6. Batch annotation & curved flow tangent alignment check.
        let curved = PcgWaterRiverSampler::uniform(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(20.0, 0.0, 0.0),
                Vec3::new(30.0, 0.0, 20.0),
            ],
            false,
            WaterSplineNodeMeta {
                depth: 2.5,
                flow_speed: 2.0,
                river_half_width: 4.0,
                audio_intensity: 0.4,
                turbulence: 0.1,
            },
            WaterClassificationConfig::default(),
        );
        let pts = vec![
            PcgPoint {
                position: Vec3::new(25.0, 0.0, 10.0),
                ..Default::default()
            },
            PcgPoint {
                position: Vec3::new(50.0, 0.0, 50.0),
                ..Default::default()
            },
        ];
        let annotated = curved.annotate_points(&pts);
        assert_eq!(annotated.len(), 2);
        let expected_dir = curved
            .spline
            .sample_tangent(annotated[0].water.spline_distance_m)
            .normalize();
        let flow_dir = annotated[0].water.flow_velocity.normalize();
        assert!(
            flow_dir.dot(expected_dir) > 0.98,
            "flow velocity must align with curved spline tangent"
        );
        assert_eq!(
            curved.filter_by_zone(&pts, WaterZoneKind::DryUpland).len(),
            1
        );
    }

    #[test]
    fn procedural_river_detects_waterfall_plunge_pools_and_shallow_narrows_crossings() {
        let control_points = vec![
            Vec3::new(0.0, 20.0, 0.0), // 0: Shallow narrow upper plateau (SteppingStones)
            Vec3::new(22.0, 19.6, 0.0), // 1: Lip approaching waterfall
            Vec3::new(34.0, 4.0, 0.0), // 2: Steep waterfall cliff drop!
            Vec3::new(48.0, 1.0, 0.0), // 3: Whitewater rapids plunge-pool runout
            Vec3::new(72.0, 0.8, 0.0), // 4: Deep wide valley pool (no crossing)
            Vec3::new(98.0, 0.4, 0.0), // 5: Shallow medium narrows (TimberBridge)
        ];
        let node_meta = vec![
            WaterSplineNodeMeta {
                depth: 0.32,
                flow_speed: 1.1,
                river_half_width: 2.8,
                audio_intensity: 0.3,
                turbulence: 0.1,
            },
            WaterSplineNodeMeta {
                depth: 1.8,
                flow_speed: 2.2,
                river_half_width: 5.5,
                audio_intensity: 0.5,
                turbulence: 0.3,
            },
            WaterSplineNodeMeta {
                depth: 2.6,
                flow_speed: 4.5,
                river_half_width: 5.5,
                audio_intensity: 1.0,
                turbulence: 0.95,
            },
            WaterSplineNodeMeta {
                depth: 2.4,
                flow_speed: 3.6,
                river_half_width: 7.5,
                audio_intensity: 0.85,
                turbulence: 0.75,
            },
            WaterSplineNodeMeta {
                depth: 3.0,
                flow_speed: 1.2,
                river_half_width: 9.0,
                audio_intensity: 0.35,
                turbulence: 0.15,
            },
            WaterSplineNodeMeta {
                depth: 0.65,
                flow_speed: 1.2,
                river_half_width: 4.2,
                audio_intensity: 0.35,
                turbulence: 0.15,
            },
        ];

        let cfg = ProceduralRiverConfig::default();
        let river = ProceduralRiverGenerator::new(control_points, node_meta, false, cfg);

        assert!(!river.stations().is_empty());
        assert!(
            !river
                .stations_of_kind(RiverSegmentKind::CalmFlow)
                .is_empty(),
            "expected CalmFlow stations"
        );
        assert!(
            !river
                .stations_of_kind(RiverSegmentKind::WhitewaterRapids)
                .is_empty(),
            "expected WhitewaterRapids stations"
        );
        assert!(
            !river
                .stations_of_kind(RiverSegmentKind::WaterfallDrop)
                .is_empty(),
            "expected WaterfallDrop stations"
        );

        // Verify plunge-pool emitter anchor emitted at base of the waterfall drop.
        let pools = river.plunge_pool_anchors();
        assert_eq!(pools.len(), 1);
        assert!(pools[0].drop_height_m > 10.0);
        assert!(pools[0].pool_radius_m >= 5.0);
        assert!(pools[0].mist_intensity > 0.5);
        assert!(pools[0].foam_intensity > 0.5);
        assert!(pools[0].position.y < 10.0);

        // Verify crossing candidates: SteppingStones at shallow upper plateau, TimberBridge at downstream narrows.
        let crossings = river.crossing_candidates();
        assert!(
            crossings.len() >= 2,
            "expected both upper and lower crossing candidates, got {}",
            crossings.len()
        );
        assert!(
            crossings
                .iter()
                .any(|c| c.kind == RiverCrossingKind::SteppingStones)
        );
        assert!(
            crossings
                .iter()
                .any(|c| c.kind == RiverCrossingKind::TimberBridge)
        );
        for c in crossings {
            assert!(c.depth_m <= cfg.crossing_max_depth_m);
            assert!(c.width_m <= cfg.crossing_max_width_m);
            let span = c.right_bank.distance(c.left_bank);
            assert!((span - c.width_m).abs() < 1e-3);
        }

        // Verify roundtrip interop with PcgWaterRiverSampler.
        let sampler = river.to_water_sampler(WaterClassificationConfig::default());
        let rebuilt = ProceduralRiverGenerator::from_sampler(&sampler, cfg);
        assert_eq!(rebuilt.plunge_pool_anchors().len(), pools.len());
    }

    #[test]
    fn procedural_river_carves_u_and_v_channels_with_raised_levees_and_terraced_banks() {
        let pts = vec![
            Vec3::new(0.0, 10.0, 0.0),
            Vec3::new(40.0, 10.0, 0.0),
            Vec3::new(80.0, 10.0, 0.0),
        ];
        let meta = WaterSplineNodeMeta {
            depth: 3.0,
            flow_speed: 1.5,
            river_half_width: 5.0,
            audio_intensity: 0.4,
            turbulence: 0.1,
        };

        // 1. Parabolic U-channel profile (power = 2.0) on flat base_terrain_height = 10.0.
        let u_cfg = ProceduralRiverConfig {
            channel_profile_power: 2.0,
            bank_shoulder_width_m: 5.0,
            levee_height_m: 0.6,
            bank_terrace_steps: 2,
            bank_terrace_strength: 0.4,
            ..Default::default()
        };
        let u_river = ProceduralRiverGenerator::uniform(pts.clone(), false, meta, u_cfg);

        let center = u_river.evaluate_river_terrain_carve(40.0, 0.0, 10.0);
        assert!(center.is_submerged);
        assert!((center.carved_height - 7.0).abs() < 1e-3);
        assert!((center.delta_height + 3.0).abs() < 1e-3);

        // Mid-channel (r = 0.5 -> z = 2.5m): U-profile depth = 3.0 * (1 - 0.25) = 2.25m -> height = 7.75m.
        let mid_u = u_river.evaluate_river_terrain_carve(40.0, 2.5, 10.0);
        assert!(mid_u.is_submerged);
        assert!((mid_u.carved_height - 7.75).abs() < 1e-2);

        // Levee crest at half_width + 0.30 * shoulder = 5.0 + 1.5 = 6.5m -> strictly raised above 10.0m!
        let levee = u_river.evaluate_river_terrain_carve(40.0, 6.5, 10.0);
        assert!(levee.is_levee_bank);
        assert!(!levee.is_submerged);
        assert!((levee.carved_height - 10.6).abs() < 1e-2);
        assert!(levee.delta_height > 0.5);

        // Far upland (z = 12.0m > 5.0 + 5.0 = 10.0m) -> untouched base_terrain_height.
        let upland = u_river.evaluate_river_terrain_carve(40.0, 12.0, 10.0);
        assert!(!upland.is_submerged);
        assert!(!upland.is_levee_bank);
        assert_eq!(upland.carved_height, 10.0);
        assert_eq!(upland.delta_height, 0.0);

        // 2. V-channel profile (power = 1.0): mid-channel (r = 0.5) depth = 3.0 * 0.5 = 1.5m -> height = 8.5m.
        let v_cfg = ProceduralRiverConfig {
            channel_profile_power: 1.0,
            ..u_cfg
        };
        let v_river = ProceduralRiverGenerator::uniform(pts, false, meta, v_cfg);
        let mid_v = v_river.evaluate_river_terrain_carve(40.0, 2.5, 10.0);
        assert!((mid_v.carved_height - 8.5).abs() < 1e-2);

        // 3. Batch heightfield grid carving check.
        let mut grid = vec![10.0_f32; 5 * 5];
        u_river.carve_heightfield([38.0, -4.0], 2.0, 5, 5, &mut grid);
        // Row 2 (z = 0.0) is centerline -> carved down to 7.0; Row 0 (z = -4.0) is r = 0.8 -> carved < 10.0.
        assert!(grid[2 * 5 + 1] < 7.1);
        assert!(grid[1] < 10.0);
    }

    #[test]
    fn botanical_nanite_assembly_catalog_presets_expand_cleanly() {
        let catalog = NaniteAssemblyCatalog::with_botanical_presets();
        let ids = [
            "BotanicalOakCanopy",
            "BotanicalAlpinePine",
            "BotanicalCoastalPalm",
            "UnderstoryFernCluster",
            "RiparianReedCluster",
        ];
        let placements: Vec<AssemblyScatterPlacement> = ids
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                AssemblyScatterPlacement::from_pcg_point(
                    PcgPoint {
                        position: Vec3::new(i as f32 * 12.0, 0.0, 0.0),
                        seed: 100 + i as u64,
                        ..Default::default()
                    },
                    id,
                )
            })
            .collect();
        let batch =
            expand_nanite_assemblies(&placements, &catalog, &AssemblyExpansionConfig::default());
        assert_eq!(batch.skipped_points, 0);
        assert!(batch.total_instances >= 8);
    }
}
