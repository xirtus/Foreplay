// SPDX-License-Identifier: MPL-2.0
//! Unified Botanical Core & Ecology (`foreplay-core::arbor`, `MPL-2.0`, zero `unsafe`).
//!
//! Clean-room runtime architecture synthesizing:
//! - **`PlanetEnvelope` & `FloraGenome` (`dryad` MIT morphospace):** Continuous environmental
//!   envelope (`gravity`, `par_light`, `prevailing_wind`, `aridity`, `season_phase`, `soil_nutrients`)
//!   and compact `20 B` [`SeedToStandRecord`] persistence records.
//! - **Unified Multi-Strata Botanical Skeletons:**
//!   - Weber–Penn + [`CubicHermiteSegment64`] (`64 B` POD for GPU WorkGraph consumption).
//!   - Dichotomous L-system & Pinnate Frond builders (`SeedThree` MIT: succulents, cacti,
//!     multi-stem shrubs, palms, kelp) with `lengthScaled` twig spacing.
//!   - 3D k-d tree Space Colonization + Palubicki (2009) annual light-sampling, basipetal/acropetal
//!     vigor flux, and interior limb shedding.
//!   - Eloy (2011) wind-buckling pipe exponent $\Delta \in [2.0, 2.3]$ and Euler buckling /
//!     cantilever droop.
//!   - 3-rib curved needle sprays, Vogel/Fibonacci phyllotaxis + Gielis Superformula
//!     flowers/cones/fruits (`uv_nectar_guide` + gravity anti-clip), Gray–Scott moss/lichen
//!     reaction-diffusion evaluator, and Bezier-lathe gill fungi.
//! - **Stand-Level Crown Shyness (`StandCrownEnvelope`, `32 B` POD):** Sub-1.5 ms spatial-hashed
//!   stand competition solver outputting 8 azimuthal max-reach sectors, solar lean, and
//!   light starvation.
//! - **`BiomeFloraTable` & Moonshot #7 (`KoopmanFloraModes64`, `64 B` POD):** Maps blended biomes,
//!   hydrological zones, and roadside zones to flora genomes and 100k-tree Koopman wind/season modes.

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

use bevy_math::{Vec2, Vec3};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::arbor_catalog::{SpeciesCategory, SpeciesDnaTable, SpeciesDnaView};
use crate::arbor_tools::{GrowthSiteConfig, GrowthSiteSim, RockFormationKind, RockMineralGenerator};
use crate::causal_field::{ResponseCardGpu128, ResponseCardId, ResponseEnv, WorldFieldCell32};
use crate::pcg_biome_assemblies::{BiomeBlendResult, BiomePreset, WaterZoneKind};
pub use crate::pcg_botanical_tree::TreeWindVertexAttrib;
use crate::pcg_botanical_tree::{
    BotanicalMeshSurface, BotanicalTreeConfig, BotanicalTreeGenerator, BotanicalTreeStats,
    BranchOrder, BranchSkeleton, CrownEnvelope, GOLDEN_ANGLE_RAD, SkeletonBranch, SkeletonNode,
    TreeSeasonState, TreeSpeciesPreset,
};
use crate::seed_tree_pcg::SeedTreeRng;

// ============================================================================
// 1. PlanetEnvelope, FloraGenome & 20 B SeedToStandRecord (`dryad` MIT model)
// ============================================================================

/// Continuous planetary & microclimate environmental envelope (`dryad` morphospace).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanetEnvelope {
    /// Surface gravity in `m/s^2` (`9.81` Earth standard).
    pub gravity: f32,
    /// Photosynthetically active radiation multiplier (`0.0..=2.0`, `1.0` nominal).
    pub par_light: f32,
    /// Prevailing wind vector in `m/s` (`length()` = wind speed).
    pub prevailing_wind: Vec3,
    /// Aridity index (`0.0` = rainforest, `1.0` = hyper-arid desert).
    pub aridity: f32,
    /// Normalized annual season phase `[0.0, 1.0)` (`0.0` spring, `0.25` summer, `0.5` autumn, `0.75` winter).
    pub season_phase: f32,
    /// Soil nutrient richness `[0.0, 1.0]`.
    pub soil_nutrients: f32,
}

impl Default for PlanetEnvelope {
    fn default() -> Self {
        Self::earth_temperate()
    }
}

impl PlanetEnvelope {
    /// Temperate Earth baseline envelope.
    #[must_use]
    pub const fn earth_temperate() -> Self {
        Self {
            gravity: 9.81,
            par_light: 1.0,
            prevailing_wind: Vec3::new(3.2, 0.0, 1.2),
            aridity: 0.28,
            season_phase: 0.25,
            soil_nutrients: 0.72,
        }
    }

    /// Windswept alpine ridge envelope.
    #[must_use]
    pub const fn alpine_windswept() -> Self {
        Self {
            gravity: 9.81,
            par_light: 1.15,
            prevailing_wind: Vec3::new(11.5, 0.0, 4.0),
            aridity: 0.35,
            season_phase: 0.80,
            soil_nutrients: 0.45,
        }
    }

    /// Humid coastal tropical envelope.
    #[must_use]
    pub const fn tropical_coastal() -> Self {
        Self {
            gravity: 9.81,
            par_light: 1.25,
            prevailing_wind: Vec3::new(7.4, 0.0, -2.5),
            aridity: 0.12,
            season_phase: 0.25,
            soil_nutrients: 0.78,
        }
    }

    /// Arid desert / volcanic ash plain envelope.
    #[must_use]
    pub const fn arid_desert() -> Self {
        Self {
            gravity: 9.81,
            par_light: 1.45,
            prevailing_wind: Vec3::new(5.5, 0.0, 2.0),
            aridity: 0.88,
            season_phase: 0.30,
            soil_nutrients: 0.28,
        }
    }

    /// Maps `season_phase` into discrete [`TreeSeasonState`].
    #[must_use]
    pub fn season_state(&self) -> TreeSeasonState {
        let p = self.season_phase.rem_euclid(1.0);
        if p < 0.20 {
            TreeSeasonState::SpringBlossom
        } else if p < 0.48 {
            TreeSeasonState::Summer
        } else if p < 0.74 {
            TreeSeasonState::Autumn
        } else {
            TreeSeasonState::WinterSnow
        }
    }
}

/// Growth-form archetype spanning all terrestrial, riparian, and marine botanical strata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum FloraArchetype {
    BroadleafTree = 0,
    ConiferTree = 1,
    PalmFrond = 2,
    ShrubMultiStem = 3,
    SucculentCactus = 4,
    KelpStalk = 5,
    Wildflower = 6,
    MossLichen = 7,
    GillFungus = 8,
}

impl FloraArchetype {
    /// Canonical snake_case identifier.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::BroadleafTree => "broadleaf_tree",
            Self::ConiferTree => "conifer_tree",
            Self::PalmFrond => "palm_frond",
            Self::ShrubMultiStem => "shrub_multi_stem",
            Self::SucculentCactus => "succulent_cactus",
            Self::KelpStalk => "kelp_stalk",
            Self::Wildflower => "wildflower",
            Self::MossLichen => "moss_lichen",
            Self::GillFungus => "gill_fungus",
        }
    }
}

/// Continuous botanical morphospace genotype (`dryad` MIT model).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloraGenome {
    pub archetype: FloraArchetype,
    pub species_preset: Option<TreeSpeciesPreset>,
    pub apical_dominance: f32,
    /// Eloy (2011) pipe exponent $\Delta \in [2.0, 2.3]$.
    pub pipe_exponent: f32,
    pub branching_angle_rad: f32,
    pub phyllotaxis_angle_rad: f32,
    pub phototropism: f32,
    pub gravitropism: f32,
    pub wind_compliance: f32,
    pub max_height_m: f32,
    pub slenderness_ratio: f32,
    pub canopy_density: f32,
    pub leaf_area_index: f32,
    pub bark_hue: [f32; 3],
    pub foliage_hue: [f32; 3],
    pub flower_hue: [f32; 3],
    pub drought_tolerance: f32,
    pub cold_hardiness: f32,
}

impl Default for FloraGenome {
    fn default() -> Self {
        Self::from_species(TreeSpeciesPreset::UrbanStreetOak)
    }
}

impl FloraGenome {
    /// Constructs a [`FloraGenome`] anchored to a canonical [`TreeSpeciesPreset`].
    #[must_use]
    pub fn from_species(species: TreeSpeciesPreset) -> Self {
        let cfg = BotanicalTreeConfig::for_species(species);
        let archetype = match species {
            TreeSpeciesPreset::AlpinePine => FloraArchetype::ConiferTree,
            TreeSpeciesPreset::CoastalPalm => FloraArchetype::PalmFrond,
            TreeSpeciesPreset::UrbanStreetOak
            | TreeSpeciesPreset::WeepingWillow
            | TreeSpeciesPreset::JapaneseMaple => FloraArchetype::BroadleafTree,
        };
        let flower_hue = match species {
            TreeSpeciesPreset::JapaneseMaple => [0.94, 0.52, 0.64],
            TreeSpeciesPreset::UrbanStreetOak => [0.96, 0.90, 0.78],
            TreeSpeciesPreset::WeepingWillow => [0.85, 0.88, 0.42],
            TreeSpeciesPreset::CoastalPalm => [0.92, 0.80, 0.34],
            TreeSpeciesPreset::AlpinePine => [0.54, 0.32, 0.16],
        };
        Self {
            archetype,
            species_preset: Some(species),
            apical_dominance: cfg.apical_dominance,
            pipe_exponent: cfg.pipe_exponent.clamp(2.0, 2.3),
            branching_angle_rad: 0.68,
            phyllotaxis_angle_rad: GOLDEN_ANGLE_RAD,
            phototropism: cfg.phototropism,
            gravitropism: cfg.gravitropism[1],
            wind_compliance: match species {
                TreeSpeciesPreset::CoastalPalm | TreeSpeciesPreset::WeepingWillow => 0.82,
                TreeSpeciesPreset::AlpinePine => 0.45,
                TreeSpeciesPreset::UrbanStreetOak | TreeSpeciesPreset::JapaneseMaple => 0.58,
            },
            max_height_m: cfg.trunk_height_m,
            slenderness_ratio: cfg.trunk_height_m / (cfg.min_trunk_base_radius_m * 2.0).max(0.1),
            canopy_density: 0.75,
            leaf_area_index: 1.0,
            bark_hue: cfg.bark_color,
            foliage_hue: cfg.foliage_color,
            flower_hue,
            drought_tolerance: match species {
                TreeSpeciesPreset::CoastalPalm => 0.72,
                TreeSpeciesPreset::WeepingWillow => 0.18,
                _ => 0.48,
            },
            cold_hardiness: match species {
                TreeSpeciesPreset::AlpinePine => 0.95,
                TreeSpeciesPreset::CoastalPalm => 0.12,
                _ => 0.62,
            },
        }
    }

    /// Multi-stem woody shrub genome (`SeedThree` MIT).
    #[must_use]
    pub const fn shrub_multi_stem() -> Self {
        Self {
            archetype: FloraArchetype::ShrubMultiStem,
            species_preset: None,
            apical_dominance: 0.22,
            pipe_exponent: 2.12,
            branching_angle_rad: 0.78,
            phyllotaxis_angle_rad: GOLDEN_ANGLE_RAD,
            phototropism: 0.26,
            gravitropism: 0.04,
            wind_compliance: 0.72,
            max_height_m: 2.2,
            slenderness_ratio: 18.0,
            canopy_density: 0.85,
            leaf_area_index: 0.88,
            bark_hue: [0.30, 0.24, 0.18],
            foliage_hue: [0.18, 0.38, 0.14],
            flower_hue: [0.95, 0.82, 0.32],
            drought_tolerance: 0.55,
            cold_hardiness: 0.60,
        }
    }

    /// Columnar desert cactus / succulent genome (`SeedThree` MIT).
    #[must_use]
    pub const fn succulent_cactus() -> Self {
        Self {
            archetype: FloraArchetype::SucculentCactus,
            species_preset: None,
            apical_dominance: 0.76,
            pipe_exponent: 2.04,
            branching_angle_rad: 1.05,
            phyllotaxis_angle_rad: GOLDEN_ANGLE_RAD,
            phototropism: 0.45,
            gravitropism: 0.52,
            wind_compliance: 0.14,
            max_height_m: 5.4,
            slenderness_ratio: 11.0,
            canopy_density: 0.15,
            leaf_area_index: 0.12,
            bark_hue: [0.22, 0.42, 0.18],
            foliage_hue: [0.24, 0.46, 0.20],
            flower_hue: [0.96, 0.90, 0.38],
            drought_tolerance: 0.98,
            cold_hardiness: 0.20,
        }
    }

    /// Submerged marine kelp stalk genome (`SeedThree` MIT).
    #[must_use]
    pub const fn kelp_stalk() -> Self {
        Self {
            archetype: FloraArchetype::KelpStalk,
            species_preset: None,
            apical_dominance: 0.92,
            pipe_exponent: 2.02,
            branching_angle_rad: 0.45,
            phyllotaxis_angle_rad: GOLDEN_ANGLE_RAD,
            phototropism: 0.65,
            gravitropism: 0.55,
            wind_compliance: 0.95,
            max_height_m: 8.5,
            slenderness_ratio: 95.0,
            canopy_density: 0.65,
            leaf_area_index: 1.15,
            bark_hue: [0.22, 0.28, 0.10],
            foliage_hue: [0.26, 0.36, 0.11],
            flower_hue: [0.42, 0.48, 0.18],
            drought_tolerance: 0.0,
            cold_hardiness: 0.65,
        }
    }

    /// Wildflower / herbaceous inflorescence genome.
    #[must_use]
    pub const fn wildflower() -> Self {
        Self {
            archetype: FloraArchetype::Wildflower,
            species_preset: None,
            apical_dominance: 0.68,
            pipe_exponent: 2.05,
            branching_angle_rad: 0.52,
            phyllotaxis_angle_rad: GOLDEN_ANGLE_RAD,
            phototropism: 0.40,
            gravitropism: 0.25,
            wind_compliance: 0.88,
            max_height_m: 0.75,
            slenderness_ratio: 24.0,
            canopy_density: 0.55,
            leaf_area_index: 0.65,
            bark_hue: [0.18, 0.34, 0.12],
            foliage_hue: [0.20, 0.42, 0.14],
            flower_hue: [0.95, 0.42, 0.62],
            drought_tolerance: 0.42,
            cold_hardiness: 0.48,
        }
    }

    /// Expresses plastic phenotypic traits under a [`PlanetEnvelope`] and `maturity` (`0..=1`).
    #[must_use]
    pub fn express(&self, env: &PlanetEnvelope, maturity: f32) -> ExpressedFloraTraits {
        let m = maturity.clamp(0.05, 1.0);
        let g_ratio = (9.81 / env.gravity.max(0.5)).clamp(0.35, 2.2);
        let wind_speed = env.prevailing_wind.length();
        let wind_stress = (wind_speed / 12.0).clamp(0.0, 1.5);

        // Aridity penalty mitigated by species drought tolerance.
        let water_deficit = (env.aridity - self.drought_tolerance * 0.65).max(0.0);
        let nutrient_boost = 0.72 + 0.42 * env.soil_nutrients.clamp(0.0, 1.0);
        let par_boost = (0.65 + 0.40 * env.par_light.clamp(0.1, 2.0)).min(1.35);

        let height_scale = (0.28 + 0.72 * m)
            * g_ratio.powf(0.35)
            * (1.0 - 0.22 * wind_stress).max(0.45)
            * (1.0 - 0.38 * water_deficit).max(0.35)
            * nutrient_boost
            * par_boost;

        let basal_radius_scale = (0.28 + 0.72 * m)
            * (env.gravity / 9.81).clamp(0.4, 2.5).powf(0.25)
            * (1.0 + 0.32 * wind_stress);

        let leaf_scale = (1.0 - 0.55 * water_deficit).clamp(0.25, 1.2)
            * (0.75 + 0.35 * env.par_light.clamp(0.1, 2.0)).clamp(0.6, 1.25);

        let wind_delta = eloy_pipe_exponent(wind_speed);
        let pipe_exponent = (self.pipe_exponent
            + (2.30 - self.pipe_exponent).max(0.0) * (wind_stress * 0.65).clamp(0.0, 1.0))
        .max(wind_delta)
        .clamp(2.0, 2.3);
        let wind_lean = if wind_speed > 0.1 {
            env.prevailing_wind.normalize_or_zero() * (0.045 * wind_stress * self.wind_compliance)
        } else {
            Vec3::ZERO
        };

        ExpressedFloraTraits {
            height_m: (self.max_height_m * height_scale).max(0.25),
            basal_radius_scale,
            leaf_area_scale: leaf_scale,
            pipe_exponent,
            wind_lean,
            season: env.season_state(),
            vigor: (nutrient_boost * par_boost * (1.0 - 0.45 * water_deficit)).clamp(0.15, 1.5),
        }
    }

    /// Converts this genotype + [`PlanetEnvelope`] into a [`BotanicalTreeConfig`].
    #[must_use]
    pub fn to_botanical_config(&self, env: &PlanetEnvelope, maturity: f32) -> BotanicalTreeConfig {
        let species = self.species_preset.unwrap_or(match self.archetype {
            FloraArchetype::ConiferTree => TreeSpeciesPreset::AlpinePine,
            FloraArchetype::PalmFrond => TreeSpeciesPreset::CoastalPalm,
            _ => TreeSpeciesPreset::UrbanStreetOak,
        });
        let expressed = self.express(env, maturity);
        let mut cfg = BotanicalTreeConfig::for_species(species);
        cfg.pipe_exponent = expressed.pipe_exponent;
        cfg.trunk_height_m = expressed.height_m;
        cfg.min_trunk_base_radius_m *= expressed.basal_radius_scale;
        cfg.apical_dominance = self.apical_dominance.clamp(0.05, 0.99);
        cfg.phototropism = (self.phototropism * env.par_light.clamp(0.2, 2.0)).clamp(0.02, 0.9);
        cfg.bark_color = self.bark_hue;
        cfg.foliage_color = self.foliage_hue;
        cfg.leaf_card_size_m = [
            cfg.leaf_card_size_m[0] * expressed.leaf_area_scale,
            cfg.leaf_card_size_m[1] * expressed.leaf_area_scale,
        ];
        cfg.season = expressed.season;
        cfg.maturity = maturity.clamp(0.05, 1.0);
        cfg
    }
}

/// Environmentally expressed phenotypic parameters for a [`FloraGenome`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpressedFloraTraits {
    pub height_m: f32,
    pub basal_radius_scale: f32,
    pub leaf_area_scale: f32,
    pub pipe_exponent: f32,
    pub wind_lean: Vec3,
    pub season: TreeSeasonState,
    pub vigor: f32,
}

/// Compact 20-byte POD Seed-to-Stand persistence record for open-world flora streaming.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct SeedToStandRecord {
    pub seed: u32,
    /// Chunk-local X/Z quantized in `0.01 m` units (`±327.67 m`).
    pub quantized_xz: [i16; 2],
    /// World Y elevation quantized in `0.001 m` (millimeters).
    pub quantized_y: i32,
    /// Packed `(age_u8 << 8) | health_u8`.
    pub age_health: u16,
    /// 16-bit hash of the owning [`StandCrownEnvelope`].
    pub stand_envelope_hash: u16,
    /// Packed species/archetype + biome/zone flags.
    pub species_biome_flags: u32,
}

const _: () = assert!(std::mem::size_of::<SeedToStandRecord>() == 20);

impl SeedToStandRecord {
    /// Encodes a world-space flora instance into a 20-byte [`SeedToStandRecord`].
    #[must_use]
    pub fn encode(
        seed: u32,
        world_pos: Vec3,
        chunk_origin_xz: Vec2,
        age_01: f32,
        health_01: f32,
        stand_envelope_hash: u16,
        species_biome_flags: u32,
    ) -> Self {
        let lx = ((world_pos.x - chunk_origin_xz.x) * 100.0)
            .round()
            .clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        let lz = ((world_pos.z - chunk_origin_xz.y) * 100.0)
            .round()
            .clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        let qy = (world_pos.y * 1000.0)
            .round()
            .clamp(i32::MIN as f32, i32::MAX as f32) as i32;
        let a = (age_01.clamp(0.0, 1.0) * 255.0).round() as u16;
        let h = (health_01.clamp(0.0, 1.0) * 255.0).round() as u16;
        Self {
            seed,
            quantized_xz: [lx, lz],
            quantized_y: qy,
            age_health: (a << 8) | h,
            stand_envelope_hash,
            species_biome_flags,
        }
    }

    /// Decodes the quantized world-space position relative to `chunk_origin_xz`.
    #[must_use]
    pub fn decode_position(&self, chunk_origin_xz: Vec2) -> Vec3 {
        Vec3::new(
            chunk_origin_xz.x + f32::from(self.quantized_xz[0]) * 0.01,
            self.quantized_y as f32 * 0.001,
            chunk_origin_xz.y + f32::from(self.quantized_xz[1]) * 0.01,
        )
    }

    /// Normalized age `[0.0, 1.0]`.
    #[must_use]
    pub fn age_01(&self) -> f32 {
        f32::from(self.age_health >> 8) / 255.0
    }

    /// Normalized health `[0.0, 1.0]`.
    #[must_use]
    pub fn health_01(&self) -> f32 {
        f32::from(self.age_health & 0xFF) / 255.0
    }
}

// ============================================================================
// 2. 64 B CubicHermiteSegment64 POD (GPU WorkGraph Consumption)
// ============================================================================

/// 64-byte POD cubic Hermite branch segment ready for GPU WorkGraph tessellation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct CubicHermiteSegment64 {
    /// `[x, y, z, radius_start]`
    pub start_pos_radius: [f32; 4],
    /// `[x, y, z, radius_end]`
    pub end_pos_radius: [f32; 4],
    /// `[tx, ty, tz, stiffness]` (tangent scaled by segment chord length).
    pub start_tangent_stiffness: [f32; 4],
    /// `[tx, ty, tz]` (end tangent scaled by segment chord length).
    pub end_tangent: [f32; 3],
    /// Packed `(hierarchy_order << 24) | (branch_id & 0x00FF_FFFF)`.
    pub meta_bits: u32,
}

const _: () = assert!(std::mem::size_of::<CubicHermiteSegment64>() == 64);

impl CubicHermiteSegment64 {
    /// Evaluates the cubic Hermite centerline position at `t in [0.0, 1.0]`.
    #[must_use]
    pub fn eval_position(&self, t: f32) -> Vec3 {
        let u = t.clamp(0.0, 1.0);
        let u2 = u * u;
        let u3 = u2 * u;
        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;
        let p0 = Vec3::new(
            self.start_pos_radius[0],
            self.start_pos_radius[1],
            self.start_pos_radius[2],
        );
        let p1 = Vec3::new(
            self.end_pos_radius[0],
            self.end_pos_radius[1],
            self.end_pos_radius[2],
        );
        let m0 = Vec3::new(
            self.start_tangent_stiffness[0],
            self.start_tangent_stiffness[1],
            self.start_tangent_stiffness[2],
        );
        let m1 = Vec3::from_array(self.end_tangent);
        p0 * h00 + m0 * h10 + p1 * h01 + m1 * h11
    }

    /// Evaluates the unit tangent vector at `t in [0.0, 1.0]`.
    #[must_use]
    pub fn eval_tangent(&self, t: f32) -> Vec3 {
        let u = t.clamp(0.0, 1.0);
        let u2 = u * u;
        let dh00 = 6.0 * u2 - 6.0 * u;
        let dh10 = 3.0 * u2 - 4.0 * u + 1.0;
        let dh01 = -6.0 * u2 + 6.0 * u;
        let dh11 = 3.0 * u2 - 2.0 * u;
        let p0 = Vec3::new(
            self.start_pos_radius[0],
            self.start_pos_radius[1],
            self.start_pos_radius[2],
        );
        let p1 = Vec3::new(
            self.end_pos_radius[0],
            self.end_pos_radius[1],
            self.end_pos_radius[2],
        );
        let m0 = Vec3::new(
            self.start_tangent_stiffness[0],
            self.start_tangent_stiffness[1],
            self.start_tangent_stiffness[2],
        );
        let m1 = Vec3::from_array(self.end_tangent);
        (p0 * dh00 + m0 * dh10 + p1 * dh01 + m1 * dh11).normalize_or(Vec3::Y)
    }

    /// Evaluates linearly interpolated radius at `t in [0.0, 1.0]`.
    #[must_use]
    pub fn eval_radius(&self, t: f32) -> f32 {
        let u = t.clamp(0.0, 1.0);
        self.start_pos_radius[3] + (self.end_pos_radius[3] - self.start_pos_radius[3]) * u
    }

    /// Returns the branch hierarchy order (`0..=3`).
    #[must_use]
    pub const fn hierarchy_order(&self) -> u8 {
        (self.meta_bits >> 24) as u8
    }

    /// Returns the owning branch ID (`0..0x00FF_FFFF`).
    #[must_use]
    pub const fn branch_id(&self) -> u32 {
        self.meta_bits & 0x00FF_FFFF
    }

    /// Converts an entire [`BranchSkeleton`] into GPU-ready [`CubicHermiteSegment64`] splines.
    #[must_use]
    pub fn from_skeleton(skeleton: &BranchSkeleton) -> Vec<Self> {
        let mut out = Vec::new();
        for branch in &skeleton.branches {
            let n = branch.nodes.len();
            if n < 2 {
                continue;
            }
            let order = branch.order.as_u8();
            let base_stiffness = match branch.order {
                BranchOrder::Trunk => 0.85,
                BranchOrder::Bough => 0.55,
                BranchOrder::Limb => 0.35,
                BranchOrder::Twig => 0.14,
            };
            for i in 0..(n - 1) {
                let n0 = &branch.nodes[i];
                let n1 = &branch.nodes[i + 1];
                let p0 = Vec3::from_array(n0.pos);
                let p1 = Vec3::from_array(n1.pos);
                let chord = (p1 - p0).length().max(1e-4);
                let t0 = Vec3::from_array(n0.tangent).normalize_or(Vec3::Y) * chord;
                let t1 = Vec3::from_array(n1.tangent).normalize_or(Vec3::Y) * chord;
                let frac = i as f32 / (n - 1) as f32;
                let stiffness = (base_stiffness * (1.0 - 0.35 * frac)).clamp(0.04, 1.0);
                out.push(Self {
                    start_pos_radius: [p0.x, p0.y, p0.z, n0.radius],
                    end_pos_radius: [p1.x, p1.y, p1.z, n1.radius],
                    start_tangent_stiffness: [t0.x, t0.y, t0.z, stiffness],
                    end_tangent: t1.to_array(),
                    meta_bits: (u32::from(order) << 24) | ((branch.id as u32) & 0x00FF_FFFF),
                });
            }
        }
        out
    }
}

// ============================================================================
// 3. Eloy (2011) Wind-Buckling Pipe Exponent & Euler Cantilever Droop
// ============================================================================

/// Computes Eloy (2011) wind-buckling pipe exponent $\Delta \in [2.0, 2.3]$.
#[must_use]
pub fn eloy_pipe_exponent(wind_speed_mps: f32) -> f32 {
    let w = wind_speed_mps.max(0.0);
    // Calm air ~ 2.02 (area-preserving da Vinci), gale wind ~ 2.30 (stress-resistant Eloy).
    (2.02 + 0.28 * (w / 12.0).clamp(0.0, 1.0)).clamp(2.0, 2.3)
}

/// Applies Eloy (2011) bottom-up pipe radii ($\Delta \in [2.0, 2.3]$) and Euler buckling /
/// cantilever droop under gravity and prevailing wind.
pub fn apply_eloy_pipe_and_cantilever_droop(
    skeleton: &mut BranchSkeleton,
    pipe_exponent: f32,
    tip_radius_m: f32,
    min_base_radius_m: f32,
    gravity: f32,
    prevailing_wind: Vec3,
    wind_compliance: f32,
) {
    let delta = pipe_exponent.clamp(2.0, 2.3);
    skeleton.pipe_exponent = delta;
    let inv_delta = 1.0 / delta;
    let tip_r = tip_radius_m.max(0.004);

    // Bottom-up radius computation (reverse topological order).
    for b_idx in (0..skeleton.branches.len()).rev() {
        let n_nodes = skeleton.branches[b_idx].nodes.len();
        if n_nodes == 0 {
            continue;
        }
        let mut r_above = tip_r;
        skeleton.branches[b_idx].nodes[n_nodes - 1].radius = r_above;

        for n_idx in (0..n_nodes).rev() {
            let r_cont = if n_idx + 1 < n_nodes {
                let seg_len = (skeleton.branches[b_idx].nodes[n_idx + 1].arc_len
                    - skeleton.branches[b_idx].nodes[n_idx].arc_len)
                    .max(0.0);
                r_above * (1.0 + 0.035 * seg_len)
            } else {
                r_above
            };

            let mut sum_pow = r_cont.powf(delta);
            let child_ids = skeleton.branches[b_idx].nodes[n_idx].child_branches.clone();
            for cid in child_ids {
                if let Some(child_first) = skeleton.branches.get(cid).and_then(|b| b.nodes.first())
                {
                    sum_pow += child_first.radius.powf(delta);
                }
            }
            let mut r_node = sum_pow.powf(inv_delta);
            if b_idx == 0 {
                let total_arc = skeleton.branches[0]
                    .nodes
                    .last()
                    .map_or(1.0, |nd| nd.arc_len)
                    .max(0.1);
                let frac_from_top =
                    1.0 - (skeleton.branches[0].nodes[n_idx].arc_len / total_arc).clamp(0.0, 1.0);
                let min_r = min_base_radius_m * (0.25 + 0.75 * frac_from_top.powf(1.15));
                r_node = r_node.max(min_r);
            }
            r_node = r_node.max(r_above);
            skeleton.branches[b_idx].nodes[n_idx].radius = r_node;
            r_above = r_node;
        }
    }

    // Top-down cantilever droop & wind bending (Euler beam stiffness I ~ r^4).
    let g_norm = (gravity / 9.81).clamp(0.1, 3.0);
    let wind_speed = prevailing_wind.length();
    let wind_dir = prevailing_wind.normalize_or_zero();

    for b_idx in 0..skeleton.branches.len() {
        let is_trunk = skeleton.branches[b_idx].order == BranchOrder::Trunk;
        // Re-anchor branch origin to parent node in case parent drooped.
        if let Some(pid) = skeleton.branches[b_idx].parent_id {
            let p_node = skeleton.branches[b_idx].parent_node_idx;
            if let Some(parent_pos) = skeleton
                .branches
                .get(pid)
                .and_then(|p| p.nodes.get(p_node))
                .map(|nd| Vec3::from_array(nd.pos))
                && let Some(first) = skeleton.branches[b_idx].nodes.first()
            {
                let shift = parent_pos - Vec3::from_array(first.pos);
                if shift.length_squared() > 1e-8 {
                    for nd in &mut skeleton.branches[b_idx].nodes {
                        nd.pos[0] += shift.x;
                        nd.pos[1] += shift.y;
                        nd.pos[2] += shift.z;
                    }
                    skeleton.branches[b_idx].pivot_pos = parent_pos.to_array();
                }
            }
        }

        let n_nodes = skeleton.branches[b_idx].nodes.len();
        if n_nodes < 2 {
            continue;
        }
        let base_pos = Vec3::from_array(skeleton.branches[b_idx].nodes[0].pos);
        let base_r = skeleton.branches[b_idx].nodes[0].radius.max(0.01);
        let total_arc = skeleton.branches[b_idx].nodes[n_nodes - 1]
            .arc_len
            .max(0.05);

        // Critical slenderness factor proportional to L^3 / r^4 (clamped for stability).
        let slenderness = ((total_arc * total_arc) / (base_r * 16.0).max(0.05)).clamp(0.0, 2.5);
        for i in 1..n_nodes {
            let frac = i as f32 / (n_nodes - 1) as f32;
            let nd = &mut skeleton.branches[b_idx].nodes[i];
            let p = Vec3::from_array(nd.pos);
            let horiz = Vec3::new(p.x - base_pos.x, 0.0, p.z - base_pos.z).length();
            let horiz_ratio = (horiz / total_arc).clamp(0.0, 1.0);

            let droop_y = if is_trunk {
                0.0
            } else {
                0.14 * g_norm * slenderness * horiz_ratio * frac * frac
            };
            let wind_bend = wind_dir
                * (0.018
                    * wind_speed
                    * wind_compliance
                    * if is_trunk { 0.35 } else { 0.85 }
                    * frac
                    * frac);

            let next_y = (nd.pos[1] - droop_y + wind_bend.y).max(0.15);
            nd.pos = [nd.pos[0] + wind_bend.x, next_y, nd.pos[2] + wind_bend.z];
        }
        recompute_branch_tangents(&mut skeleton.branches[b_idx].nodes);
    }
}

fn recompute_branch_tangents(nodes: &mut [SkeletonNode]) {
    let n = nodes.len();
    if n < 2 {
        return;
    }
    for i in 0..n {
        let t = if i == 0 {
            Vec3::from_array(nodes[1].pos) - Vec3::from_array(nodes[0].pos)
        } else if i + 1 == n {
            Vec3::from_array(nodes[n - 1].pos) - Vec3::from_array(nodes[n - 2].pos)
        } else {
            Vec3::from_array(nodes[i + 1].pos) - Vec3::from_array(nodes[i - 1].pos)
        };
        let unit = t.normalize_or(Vec3::Y);
        nodes[i].tangent = unit.to_array();
    }
}

/// Computes `lengthScaled` node attachment indices along a branch so twigs and leaf sprays
/// distribute uniformly in arc-length without clumping into dense leaf balls.
#[must_use]
pub fn compute_length_scaled_stations(
    branch: &SkeletonBranch,
    min_spacing_m: f32,
    start_frac: f32,
) -> Vec<(usize, Vec3, Vec3)> {
    let n = branch.nodes.len();
    if n < 2 {
        return Vec::new();
    }
    let total_arc = branch.nodes[n - 1].arc_len;
    if total_arc <= 1e-4 {
        return Vec::new();
    }
    let spacing = min_spacing_m.max(0.08);
    let min_arc = total_arc * start_frac.clamp(0.0, 0.95);
    let mut stations = Vec::new();
    let mut next_arc = min_arc;

    for i in 1..n {
        let a0 = branch.nodes[i - 1].arc_len;
        let a1 = branch.nodes[i].arc_len;
        while next_arc <= a1 + 1e-4 && next_arc >= min_arc {
            let denom = (a1 - a0).max(1e-5);
            let t = ((next_arc - a0) / denom).clamp(0.0, 1.0);
            let p0 = Vec3::from_array(branch.nodes[i - 1].pos);
            let p1 = Vec3::from_array(branch.nodes[i].pos);
            let t0 = Vec3::from_array(branch.nodes[i - 1].tangent);
            let t1 = Vec3::from_array(branch.nodes[i].tangent);
            stations.push((i, p0.lerp(p1, t), t0.lerp(t1, t).normalize_or(Vec3::Y)));
            next_arc += spacing;
        }
    }
    if stations.is_empty() {
        let last = &branch.nodes[n - 1];
        stations.push((
            n - 1,
            Vec3::from_array(last.pos),
            Vec3::from_array(last.tangent).normalize_or(Vec3::Y),
        ));
    }
    stations
}

// ============================================================================
// 4. 3D k-d Tree Space Colonization + Palubicki (2009) Self-Organization
// ============================================================================

/// Lightweight 3D k-d tree for $O(\log N)$ Space Colonization attractor queries.
#[derive(Clone, Debug)]
pub struct KdTree3D {
    nodes: Vec<KdNode>,
    root: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
struct KdNode {
    point: Vec3,
    index: usize,
    axis: u8,
    left: Option<usize>,
    right: Option<usize>,
}

impl KdTree3D {
    /// Builds a balanced 3D k-d tree over `points`.
    #[must_use]
    pub fn build(points: &[Vec3]) -> Self {
        let mut items: Vec<(Vec3, usize)> = points
            .iter()
            .copied()
            .enumerate()
            .map(|(i, p)| (p, i))
            .collect();
        let mut nodes = Vec::with_capacity(items.len());
        let root = Self::build_recursive(&mut items, 0, &mut nodes);
        Self { nodes, root }
    }

    fn build_recursive(
        items: &mut [(Vec3, usize)],
        depth: usize,
        nodes: &mut Vec<KdNode>,
    ) -> Option<usize> {
        if items.is_empty() {
            return None;
        }
        let axis = (depth % 3) as u8;
        let mid = items.len() / 2;
        items.select_nth_unstable_by(mid, |a, b| {
            let va = a.0[axis as usize];
            let vb = b.0[axis as usize];
            va.total_cmp(&vb)
        });
        let (point, index) = items[mid];
        let node_idx = nodes.len();
        nodes.push(KdNode {
            point,
            index,
            axis,
            left: None,
            right: None,
        });
        let (left_slice, right_all) = items.split_at_mut(mid);
        let left = Self::build_recursive(left_slice, depth + 1, nodes);
        let right = Self::build_recursive(&mut right_all[1..], depth + 1, nodes);
        nodes[node_idx].left = left;
        nodes[node_idx].right = right;
        Some(node_idx)
    }

    /// Finds the nearest point `(original_index, distance_sq)` within `max_dist_sq`.
    #[must_use]
    pub fn nearest_within(&self, query: Vec3, max_dist_sq: f32) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        let mut best_sq = max_dist_sq;
        if let Some(r) = self.root {
            self.search_nearest(r, query, &mut best, &mut best_sq);
        }
        best
    }

    fn search_nearest(
        &self,
        node_idx: usize,
        query: Vec3,
        best: &mut Option<(usize, f32)>,
        best_sq: &mut f32,
    ) {
        let node = self.nodes[node_idx];
        let d_sq = node.point.distance_squared(query);
        if d_sq <= *best_sq {
            *best_sq = d_sq;
            *best = Some((node.index, d_sq));
        }

        let ax = node.axis as usize;
        let diff = query[ax] - node.point[ax];
        let (near, far) = if diff <= 0.0 {
            (node.left, node.right)
        } else {
            (node.right, node.left)
        };
        if let Some(n_idx) = near {
            self.search_nearest(n_idx, query, best, best_sq);
        }
        if diff * diff <= *best_sq
            && let Some(f_idx) = far
        {
            self.search_nearest(f_idx, query, best, best_sq);
        }
    }
}

/// Configuration for Palubicki (2009) self-organizing space-colonization tree growth.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PalubickiGrowthConfig {
    pub attractor_count: usize,
    pub perception_radius_m: f32,
    pub kill_distance_m: f32,
    pub internode_length_m: f32,
    /// Borchert-Honda apical bias $\lambda \in [0.35, 0.85]$.
    pub apical_lambda: f32,
    /// Vigor-per-internode threshold below which shaded interior limbs shed.
    pub shed_vigor_threshold: f32,
    pub max_iterations: usize,
}

impl Default for PalubickiGrowthConfig {
    fn default() -> Self {
        Self {
            attractor_count: 240,
            perception_radius_m: 3.4,
            kill_distance_m: 0.72,
            internode_length_m: 0.55,
            apical_lambda: 0.58,
            shed_vigor_threshold: 0.18,
            max_iterations: 16,
        }
    }
}

/// Runs Space Colonization (with `KdTree3D`) + Palubicki (2009) annual light-sampling,
/// basipetal light accumulation, acropetal vigor flux, and interior limb shedding.
#[must_use]
pub fn run_palubicki_growth(
    genome: &FloraGenome,
    env: &PlanetEnvelope,
    stand_envelope: Option<&StandCrownEnvelope>,
    config: &PalubickiGrowthConfig,
    seed: u64,
) -> BranchSkeleton {
    let mut rng = SeedTreeRng::from_seed(seed ^ 0xA2B0_7E33);
    let expressed = genome.express(env, 1.0);
    let h = expressed.height_m.max(2.0);
    let crown_base_y = h * 0.34;
    let crown_center = Vec3::new(0.0, crown_base_y + (h - crown_base_y) * 0.55, 0.0);
    let base_crown_r = (h * 0.42).max(1.2);

    // 1. Sample crown attractors constrained by StandCrownEnvelope (if present).
    let mut attractors = Vec::with_capacity(config.attractor_count);
    for _ in 0..config.attractor_count {
        let u = rng.next_f32() * 2.0 - 1.0;
        let theta = rng.range_f32(0.0, TAU);
        let r_frac = rng.next_f32().cbrt();
        let sin_phi = (1.0 - u * u).max(0.0).sqrt();
        let sector_reach = stand_envelope.map_or(base_crown_r, |env_st| {
            env_st.reach_at_azimuth(theta).min(base_crown_r)
        });
        let lean = stand_envelope.map_or(Vec3::ZERO, |env_st| Vec3::from_array(env_st.solar_lean));
        let p = crown_center
            + Vec3::new(
                theta.cos() * sin_phi * sector_reach * r_frac,
                u * (h - crown_base_y) * 0.52 * r_frac,
                theta.sin() * sin_phi * sector_reach * r_frac,
            )
            + lean * (h * 0.12)
            + expressed.wind_lean * (h * 0.18);
        if p.y > crown_base_y * 0.65 {
            attractors.push(p);
        }
    }

    // 2. Build initial trunk stem up to crown base.
    #[derive(Clone, Debug)]
    struct ColonizeNode {
        pos: Vec3,
        children: Vec<usize>,
        light: f32,
        vigor: f32,
        alive: bool,
    }

    let step = config.internode_length_m.max(0.15);
    let trunk_steps = ((crown_base_y / step).ceil() as usize).max(3);
    let mut nodes: Vec<ColonizeNode> = Vec::with_capacity(512);
    for i in 0..=trunk_steps {
        let frac = i as f32 / trunk_steps as f32;
        let pos = Vec3::new(
            expressed.wind_lean.x * frac * 0.4,
            frac * crown_base_y,
            expressed.wind_lean.z * frac * 0.4,
        );
        nodes.push(ColonizeNode {
            pos,
            children: Vec::new(),
            light: 1.0,
            vigor: 1.0,
            alive: true,
        });
        if i > 0 {
            nodes[i - 1].children.push(i);
        }
    }

    // 3. Space colonization iterations using KdTree3D over active nodes.
    let kill_sq = config.kill_distance_m * config.kill_distance_m;
    let perc_sq = config.perception_radius_m * config.perception_radius_m;

    for _iter in 0..config.max_iterations {
        if attractors.is_empty() || nodes.len() > 900 {
            break;
        }
        let node_pts: Vec<Vec3> = nodes.iter().map(|n| n.pos).collect();
        let kd = KdTree3D::build(&node_pts);
        let mut pull_sum = vec![Vec3::ZERO; nodes.len()];
        let mut pull_count = vec![0_u32; nodes.len()];

        attractors.retain(|&att| {
            if let Some((nearest_idx, d_sq)) = kd.nearest_within(att, perc_sq) {
                if d_sq <= kill_sq {
                    return false;
                }
                let dir = (att - nodes[nearest_idx].pos).normalize_or_zero();
                pull_sum[nearest_idx] += dir;
                pull_count[nearest_idx] += 1;
            }
            true
        });

        let mut grew = false;
        let cur_len = nodes.len();
        for idx in 0..cur_len {
            if pull_count[idx] == 0 {
                continue;
            }
            let dir = (pull_sum[idx] / pull_count[idx] as f32
                + Vec3::Y * genome.phototropism * 0.35)
                .normalize_or(Vec3::Y);
            let new_pos = nodes[idx].pos + dir * step;
            let new_idx = nodes.len();
            nodes.push(ColonizeNode {
                pos: new_pos,
                children: Vec::new(),
                light: 1.0,
                vigor: 0.0,
                alive: true,
            });
            nodes[idx].children.push(new_idx);
            grew = true;
        }
        if !grew {
            break;
        }
    }

    // 4. Palubicki (2009) annual light sampling (Beer-Lambert overhead shadow grid).
    let voxel_m = (step * 1.6).max(0.6);
    let mut column_counts: HashMap<(i32, i32), Vec<(i32, usize)>> = HashMap::new();
    for (idx, nd) in nodes.iter().enumerate() {
        let vx = (nd.pos.x / voxel_m).floor() as i32;
        let vy = (nd.pos.y / voxel_m).floor() as i32;
        let vz = (nd.pos.z / voxel_m).floor() as i32;
        column_counts.entry((vx, vz)).or_default().push((vy, idx));
    }
    for col in column_counts.values_mut() {
        col.sort_by_key(|b| std::cmp::Reverse(b.0));
        for (overhead, &(_, idx)) in col.iter().enumerate() {
            // Beer-Lambert light attenuation down the vertical column.
            let q = env.par_light * (-0.32 * overhead as f32).exp();
            nodes[idx].light = q.clamp(0.05, 1.5);
        }
    }

    // 5. Basipetal pass: accumulate light from distal leaves down to trunk root.
    for i in (0..nodes.len()).rev() {
        let child_q: f32 = nodes[i].children.iter().map(|&c| nodes[c].light).sum();
        nodes[i].light += child_q * 0.85;
    }

    // 6. Acropetal pass: Borchert-Honda / Palubicki vigor flux allocation.
    nodes[0].vigor = nodes[0].light;
    let lambda = config.apical_lambda.clamp(0.25, 0.85);
    for i in 0..nodes.len() {
        let children = nodes[i].children.clone();
        if children.is_empty() {
            continue;
        }
        let parent_vigor = nodes[i].vigor;
        if children.len() == 1 {
            nodes[children[0]].vigor = parent_vigor * 0.96;
        } else {
            let mut weights = Vec::with_capacity(children.len());
            let mut w_sum = 0.0_f32;
            for (k, &cid) in children.iter().enumerate() {
                let bias = if k == 0 { lambda } else { 1.0 - lambda };
                let w = (bias * nodes[cid].light).max(1e-4);
                weights.push(w);
                w_sum += w;
            }
            for (cid, w) in children.into_iter().zip(weights) {
                nodes[cid].vigor = parent_vigor * (w / w_sum.max(1e-4));
            }
        }
    }

    // 7. Interior limb shedding: prune non-trunk shaded nodes below vigor threshold.
    for node in nodes.iter_mut().skip(trunk_steps + 1) {
        if node.vigor < config.shed_vigor_threshold && node.children.is_empty() {
            node.alive = false;
        }
    }

    // 8. Convert surviving node DAG into BranchSkeleton polylines (splitting at forks).
    let mut skeleton = BranchSkeleton {
        branches: Vec::new(),
        pipe_exponent: expressed.pipe_exponent,
    };

    fn emit_chain(
        start_node: usize,
        parent_branch: Option<usize>,
        parent_node_idx: usize,
        order: BranchOrder,
        nodes: &[ColonizeNode],
        skeleton: &mut BranchSkeleton,
        rng: &mut SeedTreeRng,
    ) {
        let bid = skeleton.branches.len();
        let mut poly_nodes = Vec::new();
        let mut cur = start_node;
        let mut arc_len = 0.0_f32;
        let mut forks: Vec<(usize, usize)> = Vec::new();

        loop {
            if !nodes[cur].alive {
                break;
            }
            let pos = nodes[cur].pos;
            if let Some(prev) = poly_nodes.last() {
                let prev_p = Vec3::from_array(prev_pos_of(prev));
                arc_len += pos.distance(prev_p);
            }
            let local_idx = poly_nodes.len();
            poly_nodes.push(SkeletonNode {
                pos: pos.to_array(),
                tangent: [0.0, 1.0, 0.0],
                radius: 0.02,
                arc_len,
                child_branches: Vec::new(),
            });

            let alive_children: Vec<usize> = nodes[cur]
                .children
                .iter()
                .copied()
                .filter(|&c| nodes[c].alive)
                .collect();
            if alive_children.is_empty() {
                break;
            }
            for &side_c in alive_children.iter().skip(1) {
                forks.push((local_idx, side_c));
            }
            cur = alive_children[0];
        }

        if poly_nodes.len() < 2 {
            return;
        }
        recompute_branch_tangents(&mut poly_nodes);
        let pivot = poly_nodes[0].pos;
        skeleton.branches.push(SkeletonBranch {
            id: bid,
            parent_id: parent_branch,
            parent_node_idx,
            order,
            pivot_pos: pivot,
            phase_offset: rng.range_f32(0.0, TAU),
            nodes: poly_nodes,
        });
        if let Some(pb) = parent_branch {
            skeleton.branches[pb].nodes[parent_node_idx]
                .child_branches
                .push(bid);
        }

        let next_order = order.child_order().unwrap_or(BranchOrder::Twig);
        for (local_idx, child_start) in forks {
            emit_chain(
                child_start,
                Some(bid),
                local_idx,
                next_order,
                nodes,
                skeleton,
                rng,
            );
        }
    }

    fn prev_pos_of(nd: &SkeletonNode) -> [f32; 3] {
        nd.pos
    }

    emit_chain(
        0,
        None,
        0,
        BranchOrder::Trunk,
        &nodes,
        &mut skeleton,
        &mut rng,
    );
    apply_eloy_pipe_and_cantilever_droop(
        &mut skeleton,
        expressed.pipe_exponent,
        0.014,
        0.22 * expressed.basal_radius_scale,
        env.gravity,
        env.prevailing_wind,
        genome.wind_compliance,
    );
    skeleton
}

// ============================================================================
// 5. Dichotomous L-System & Pinnate Frond Builders (`SeedThree` MIT)
// ============================================================================

/// Builds a dichotomous L-system or pinnate frond [`BranchSkeleton`] for non-tree strata
/// (`SucculentCactus`, `ShrubMultiStem`, `PalmFrond`, `KelpStalk`, `Wildflower`).
#[must_use]
pub fn build_dichotomous_or_pinnate_skeleton(
    genome: &FloraGenome,
    env: &PlanetEnvelope,
    maturity: f32,
    seed: u64,
) -> BranchSkeleton {
    let mut rng = SeedTreeRng::from_seed(seed ^ 0x5EED_3333);
    let expressed = genome.express(env, maturity);
    let mut skeleton = BranchSkeleton {
        branches: Vec::new(),
        pipe_exponent: expressed.pipe_exponent,
    };

    match genome.archetype {
        FloraArchetype::SucculentCactus => {
            // Main ribbed columnar stem + dichotomous lateral arms curving upward.
            let h = expressed.height_m;
            skeleton.branches.push(make_curved_stem(
                0,
                None,
                0,
                BranchOrder::Trunk,
                Vec3::ZERO,
                Vec3::Y + expressed.wind_lean * 0.15,
                h,
                8,
                0.02,
                &mut rng,
            ));
            let arm_count = if maturity < 0.35 { 1 } else { 3 };
            let trunk_len = skeleton.branches[0].nodes.len();
            for a in 0..arm_count {
                let attach_idx = (trunk_len / 3 + a).min(trunk_len - 2);
                let attach_pos = Vec3::from_array(skeleton.branches[0].nodes[attach_idx].pos);
                let az = (a as f32) * GOLDEN_ANGLE_RAD + rng.range_f32(-0.2, 0.2);
                let radial = Vec3::new(az.cos(), 0.0, az.sin());
                let arm_id = skeleton.branches.len();
                let mut arm_nodes = Vec::with_capacity(6);
                let mut p = attach_pos;
                let mut arc = 0.0_f32;
                let arm_len = h * rng.range_f32(0.32, 0.48);
                for s in 0..=5 {
                    let t = s as f32 / 5.0;
                    // Classic cactus L-bend: shoot horizontally, then curve strictly vertically.
                    let offset = radial * (arm_len * 0.42 * (t * PI * 0.5).sin())
                        + Vec3::Y * (arm_len * t * t);
                    let np = attach_pos + offset;
                    if s > 0 {
                        arc += np.distance(p);
                    }
                    p = np;
                    arm_nodes.push(SkeletonNode {
                        pos: p.to_array(),
                        tangent: Vec3::Y.to_array(),
                        radius: 0.12,
                        arc_len: arc,
                        child_branches: Vec::new(),
                    });
                }
                recompute_branch_tangents(&mut arm_nodes);
                skeleton.branches[0].nodes[attach_idx]
                    .child_branches
                    .push(arm_id);
                skeleton.branches.push(SkeletonBranch {
                    id: arm_id,
                    parent_id: Some(0),
                    parent_node_idx: attach_idx,
                    order: BranchOrder::Bough,
                    pivot_pos: attach_pos.to_array(),
                    phase_offset: rng.range_f32(0.0, TAU),
                    nodes: arm_nodes,
                });
            }
            apply_eloy_pipe_and_cantilever_droop(
                &mut skeleton,
                2.04,
                0.08 * expressed.basal_radius_scale,
                0.16 * expressed.basal_radius_scale,
                env.gravity,
                Vec3::ZERO,
                0.05,
            );
        }
        FloraArchetype::ShrubMultiStem => {
            // Dichotomous L-system radiating from basal crown.
            let stems = 5usize;
            for i in 0..stems {
                let az = (i as f32) * GOLDEN_ANGLE_RAD + rng.range_f32(-0.15, 0.15);
                let elev = rng.range_f32(0.45, 0.95);
                let dir =
                    Vec3::new(az.cos() * elev.cos(), elev.sin(), az.sin() * elev.cos()).normalize();
                let stem_id = skeleton.branches.len();
                let stem = make_curved_stem(
                    stem_id,
                    None,
                    0,
                    BranchOrder::Trunk,
                    Vec3::ZERO,
                    dir,
                    expressed.height_m * rng.range_f32(0.75, 1.05),
                    5,
                    0.09,
                    &mut rng,
                );
                skeleton.branches.push(stem);
                // Dichotomous fork near mid-stem
                let mid_idx = 2;
                let attach = Vec3::from_array(skeleton.branches[stem_id].nodes[mid_idx].pos);
                let tan = Vec3::from_array(skeleton.branches[stem_id].nodes[mid_idx].tangent);
                for side in [-1.0_f32, 1.0_f32] {
                    let lat = tan.cross(Vec3::Y).normalize_or(Vec3::X) * side;
                    let fdir = (tan * 0.72 + lat * 0.55 + Vec3::Y * 0.25).normalize();
                    let fid = skeleton.branches.len();
                    let fork = make_curved_stem(
                        fid,
                        Some(stem_id),
                        mid_idx,
                        BranchOrder::Twig,
                        attach,
                        fdir,
                        expressed.height_m * 0.45,
                        4,
                        0.08,
                        &mut rng,
                    );
                    skeleton.branches[stem_id].nodes[mid_idx]
                        .child_branches
                        .push(fid);
                    skeleton.branches.push(fork);
                }
            }
            apply_eloy_pipe_and_cantilever_droop(
                &mut skeleton,
                expressed.pipe_exponent,
                0.012,
                0.045 * expressed.basal_radius_scale,
                env.gravity,
                env.prevailing_wind,
                genome.wind_compliance,
            );
        }
        FloraArchetype::KelpStalk => {
            // Buoyant underwater sinuous stalk with lateral pneumatocyst blade nodes.
            let h = expressed.height_m;
            let mut nodes = Vec::with_capacity(13);
            let mut arc = 0.0_f32;
            let mut prev = Vec3::ZERO;
            let current = env.prevailing_wind.normalize_or(Vec3::X);
            for i in 0..=12 {
                let t = i as f32 / 12.0;
                let sway = (t * TAU * 1.5).sin() * 0.35 + t * t * 1.1;
                let p = Vec3::new(current.x * sway, h * t, current.z * sway);
                if i > 0 {
                    arc += p.distance(prev);
                }
                prev = p;
                nodes.push(SkeletonNode {
                    pos: p.to_array(),
                    tangent: Vec3::Y.to_array(),
                    radius: (0.045 * (1.0 - 0.55 * t)).max(0.012),
                    arc_len: arc,
                    child_branches: Vec::new(),
                });
            }
            recompute_branch_tangents(&mut nodes);
            skeleton.branches.push(SkeletonBranch {
                id: 0,
                parent_id: None,
                parent_node_idx: 0,
                order: BranchOrder::Trunk,
                pivot_pos: [0.0, 0.0, 0.0],
                phase_offset: rng.range_f32(0.0, TAU),
                nodes,
            });
            // Lateral blade rachises at lengthScaled intervals
            let stations = compute_length_scaled_stations(&skeleton.branches[0], h * 0.14, 0.18);
            for (s_i, (n_idx, attach, _)) in stations.into_iter().enumerate() {
                let az = (s_i as f32) * GOLDEN_ANGLE_RAD;
                let dir = (Vec3::new(az.cos(), 0.25, az.sin()) + current * 0.5).normalize();
                let bid = skeleton.branches.len();
                let blade = make_curved_stem(
                    bid,
                    Some(0),
                    n_idx,
                    BranchOrder::Twig,
                    attach,
                    dir,
                    h * 0.22,
                    3,
                    0.05,
                    &mut rng,
                );
                skeleton.branches[0].nodes[n_idx].child_branches.push(bid);
                skeleton.branches.push(blade);
            }
        }
        _ => {
            // PalmFrond / Wildflower / fallback via BotanicalTreeGenerator or curved stalk + rosette.
            let h = expressed.height_m;
            let trunk = make_curved_stem(
                0,
                None,
                0,
                BranchOrder::Trunk,
                Vec3::ZERO,
                (Vec3::Y + expressed.wind_lean * 0.3).normalize(),
                h,
                8,
                0.04,
                &mut rng,
            );
            skeleton.branches.push(trunk);
            let top_idx = skeleton.branches[0].nodes.len() - 1;
            let top_pos = Vec3::from_array(skeleton.branches[0].nodes[top_idx].pos);
            let frond_count = if genome.archetype == FloraArchetype::PalmFrond {
                12
            } else {
                5
            };
            for i in 0..frond_count {
                let az = (i as f32) * GOLDEN_ANGLE_RAD;
                let radial = Vec3::new(az.cos(), 0.0, az.sin());
                let dir = (radial + Vec3::Y * 0.45).normalize();
                let fid = skeleton.branches.len();
                let frond = make_curved_stem(
                    fid,
                    Some(0),
                    top_idx,
                    BranchOrder::Bough,
                    top_pos,
                    dir,
                    (h * 0.34).max(0.45),
                    5,
                    0.12,
                    &mut rng,
                );
                skeleton.branches[0].nodes[top_idx].child_branches.push(fid);
                skeleton.branches.push(frond);
            }
            apply_eloy_pipe_and_cantilever_droop(
                &mut skeleton,
                expressed.pipe_exponent,
                0.012,
                0.16 * expressed.basal_radius_scale,
                env.gravity,
                env.prevailing_wind,
                genome.wind_compliance,
            );
        }
    }

    skeleton
}

#[allow(clippy::too_many_arguments)]
fn make_curved_stem(
    id: usize,
    parent_id: Option<usize>,
    parent_node_idx: usize,
    order: BranchOrder,
    start: Vec3,
    init_dir: Vec3,
    length: f32,
    steps: usize,
    gnarl: f32,
    rng: &mut SeedTreeRng,
) -> SkeletonBranch {
    let steps = steps.max(2);
    let step_len = length / steps as f32;
    let mut nodes = Vec::with_capacity(steps + 1);
    let mut pos = start;
    let mut dir = init_dir.normalize_or(Vec3::Y);
    let mut arc = 0.0_f32;
    nodes.push(SkeletonNode {
        pos: pos.to_array(),
        tangent: dir.to_array(),
        radius: 0.02,
        arc_len: 0.0,
        child_branches: Vec::new(),
    });
    for _ in 1..=steps {
        let jit = Vec3::new(
            rng.range_f32(-gnarl, gnarl),
            rng.range_f32(-gnarl * 0.5, gnarl * 0.5),
            rng.range_f32(-gnarl, gnarl),
        );
        dir = (dir + jit).normalize_or(dir);
        let next = pos + dir * step_len;
        arc += next.distance(pos);
        pos = next;
        nodes.push(SkeletonNode {
            pos: pos.to_array(),
            tangent: dir.to_array(),
            radius: 0.02,
            arc_len: arc,
            child_branches: Vec::new(),
        });
    }
    recompute_branch_tangents(&mut nodes);
    SkeletonBranch {
        id,
        parent_id,
        parent_node_idx,
        order,
        pivot_pos: start.to_array(),
        phase_offset: rng.range_f32(0.0, TAU),
        nodes,
    }
}

// ============================================================================
// 6. 3-Rib Needles, Vogel + Gielis Flowers/Cones, Gray-Scott Moss & Fungi
// ============================================================================

/// Emits a 3-rib curved needle spray (9 vertices, 8 triangles) consolidating `woodland.rs` needles.
#[allow(clippy::too_many_arguments)]
pub fn emit_three_rib_needle_spray(
    mesh: &mut BotanicalMeshSurface,
    origin: Vec3,
    forward: Vec3,
    roll_rad: f32,
    width: f32,
    length: f32,
    arch_ratio: f32,
    rgb: [f32; 3],
    ao: f32,
    pivot_pos: [f32; 3],
    phase_offset: f32,
) {
    let ref_up = if forward.y.abs() < 0.92 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let right0 = forward.cross(ref_up).normalize_or(Vec3::X);
    let up0 = right0.cross(forward).normalize_or(Vec3::Y);
    let (sr, cr) = roll_rad.sin_cos();
    let right = (right0 * cr + up0 * sr).normalize();
    let up = (up0 * cr - right0 * sr).normalize();

    let hw = width * 0.5;
    let arch = length * arch_ratio.clamp(0.02, 0.35);
    let center_t = 0.48_f32;
    let base_idx = mesh.positions.len() as u32;

    for (rib_i, t) in [0.0_f32, center_t, 1.0_f32].into_iter().enumerate() {
        let is_mid_rib = if rib_i == 1 { 1.0_f32 } else { 0.0_f32 };
        let taper = 1.0 - 0.22 * t;
        for col_i in 0..3_usize {
            let x_frac = col_i as f32 * 0.5 - 0.5; // -0.5, 0.0, 0.5
            let ridge_lift = if col_i == 1 { 1.0 } else { 0.66 };
            let pos = origin
                + forward * (length * t)
                + right * (x_frac * width * taper)
                + up * (arch * ridge_lift * is_mid_rib + hw * 0.14 * (1.0 - col_i as f32 % 2.0));
            let n = (up + forward * ((2.0 * t - 1.0) * arch_ratio * 0.85)).normalize_or(Vec3::Y);
            let flutter = 0.25 + 0.75 * t;
            mesh.positions.push(pos.to_array());
            mesh.normals.push(n.to_array());
            mesh.uvs.push([col_i as f32 * 0.5, t]);
            mesh.colors
                .push([rgb[0] * ao, rgb[1] * ao, rgb[2] * ao, ao]);
            mesh.wind_attribs.push(TreeWindVertexAttrib::for_canopy(
                pivot_pos,
                0.08 * (1.0 - flutter * 0.5),
                phase_offset,
                flutter,
            ));
        }
    }

    for row_start in [base_idx, base_idx + 3] {
        mesh.indices.extend_from_slice(&[
            row_start,
            row_start + 1,
            row_start + 4,
            row_start,
            row_start + 4,
            row_start + 3,
            row_start + 1,
            row_start + 2,
            row_start + 5,
            row_start + 1,
            row_start + 5,
            row_start + 4,
        ]);
    }
}

/// Evaluates Gielis Superformula radius $r(\phi)$ for flowers, pine cone scales, and fruits.
#[must_use]
pub fn gielis_superformula(phi: f32, m: f32, n1: f32, n2: f32, n3: f32, a: f32, b: f32) -> f32 {
    let t1 = ((m * phi * 0.25).cos() / a.max(1e-4)).abs().powf(n2);
    let t2 = ((m * phi * 0.25).sin() / b.max(1e-4)).abs().powf(n3);
    let sum = t1 + t2;
    if sum <= 1e-8 {
        0.0
    } else {
        sum.powf(-1.0 / n1.max(0.05))
    }
}

/// Evaluates Vogel/Fibonacci phyllotaxis polar coordinates `(radius, angle_rad)`.
#[must_use]
pub fn vogel_phyllotaxis_point(index: usize, total: usize, max_radius: f32) -> (f32, f32) {
    let denom = (total.max(1)) as f32;
    let r = max_radius * ((index as f32 + 0.5) / denom).sqrt();
    let theta = (index as f32) * GOLDEN_ANGLE_RAD;
    (r, theta)
}

/// Generates a flower/inflorescence/cone/fruit mesh using Vogel phyllotaxis + Gielis Superformula
/// with a dedicated `uv_nectar_guide` channel and gravity anti-clipping.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn generate_inflorescence_or_fruit(
    anchor: Vec3,
    up_dir: Vec3,
    petal_count: usize,
    radius_m: f32,
    petal_hue: [f32; 3],
    min_clearance_y: f32,
    pivot_pos: [f32; 3],
    phase_offset: f32,
) -> (BotanicalMeshSurface, Vec<[f32; 2]>) {
    let mut mesh = BotanicalMeshSurface {
        is_open_surface: true,
        ..Default::default()
    };
    let mut uv_nectar_guide = Vec::new();

    let count = petal_count.clamp(3, 48);
    let up = up_dir.normalize_or(Vec3::Y);
    let ref_ax = if up.y.abs() < 0.92 { Vec3::Y } else { Vec3::X };
    let tangent = up.cross(ref_ax).normalize();
    let bitangent = tangent.cross(up).normalize();

    for i in 0..count {
        let (vogel_r, theta) = vogel_phyllotaxis_point(i, count, radius_m * 0.45);
        let (st, ct) = theta.sin_cos();
        let radial = tangent * ct + bitangent * st;
        // Gielis 5-lobed floral modulation
        let gielis_scale =
            gielis_superformula(theta, 5.0, 1.8, 1.4, 1.4, 1.0, 1.0).clamp(0.45, 1.35);
        let petal_len = radius_m * 0.72 * gielis_scale;
        let petal_w = petal_len * 0.48;
        let lift = up * (radius_m * 0.14 * (1.0 - (i as f32 / count as f32) * 0.5));

        let mut p_base = anchor + radial * vogel_r + lift;
        let mut p_left = anchor + radial * (vogel_r + petal_len * 0.55)
            - radial.cross(up) * petal_w
            + lift * 1.4;
        let mut p_right = anchor
            + radial * (vogel_r + petal_len * 0.55)
            + radial.cross(up) * petal_w
            + lift * 1.4;
        let mut p_tip = anchor + radial * (vogel_r + petal_len) + lift * 1.15;

        // Gravity anti-clipping: clamp above clearance floor.
        for p in [&mut p_base, &mut p_left, &mut p_right, &mut p_tip] {
            if p.y < min_clearance_y {
                p.y = min_clearance_y;
            }
        }

        let base_idx = mesh.positions.len() as u32;
        let pts = [
            (p_base, [0.5, 0.0], [0.0, 0.0]),
            (p_left, [0.0, 0.5], [0.25, 0.6]),
            (p_tip, [0.5, 1.0], [1.0, 1.0]),
            (p_right, [1.0, 0.5], [0.75, 0.6]),
        ];
        for (pos, uv, nectar_uv) in pts {
            mesh.positions.push(pos.to_array());
            mesh.normals.push(up.to_array());
            mesh.uvs.push(uv);
            uv_nectar_guide.push(nectar_uv);
            mesh.colors
                .push([petal_hue[0], petal_hue[1], petal_hue[2], 1.0]);
            mesh.wind_attribs.push(TreeWindVertexAttrib::for_canopy(
                pivot_pos,
                0.10,
                phase_offset,
                0.65,
            ));
        }
        mesh.indices.extend_from_slice(&[
            base_idx,
            base_idx + 1,
            base_idx + 2,
            base_idx,
            base_idx + 2,
            base_idx + 3,
        ]);
    }

    (mesh, uv_nectar_guide)
}

/// Gray–Scott reaction-diffusion microclimate moss & lichen evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrayScottMossEvaluator {
    pub feed_rate: f32,
    pub kill_rate: f32,
    pub diff_u: f32,
    pub diff_v: f32,
    pub dt: f32,
}

impl Default for GrayScottMossEvaluator {
    fn default() -> Self {
        Self {
            feed_rate: 0.037,
            kill_rate: 0.060,
            diff_u: 0.16,
            diff_v: 0.08,
            dt: 1.0,
        }
    }
}

impl GrayScottMossEvaluator {
    /// Evaluates a `width x height` deterministic Gray–Scott moss/lichen coverage field `[0, 1]`
    /// modulated by local `moisture` (`0..1`), `shade` (`0..1`), and `temperature` (`0..1`).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_microclimate(
        &self,
        width: usize,
        height: usize,
        moisture: f32,
        shade: f32,
        temperature: f32,
        iterations: usize,
        seed: u64,
    ) -> Vec<f32> {
        let len = width * height;
        if width < 3 || height < 3 {
            return vec![0.0; len];
        }
        let mut rng = SeedTreeRng::from_seed(seed ^ 0x67AA_5C07);
        let mut u = vec![1.0_f32; len];
        let mut v = vec![0.0_f32; len];

        // Seed initial lichen/moss nucleation sites proportionally to moisture & shade.
        let suitability = (moisture.clamp(0.0, 1.0) * 0.6 + shade.clamp(0.0, 1.0) * 0.4)
            * (1.0 - (temperature.clamp(0.0, 1.0) - 0.45).abs() * 0.7);
        if suitability <= 0.05 {
            return v;
        }
        let seeds = ((len as f32 * 0.08 * suitability) as usize).max(2);
        for _ in 0..seeds {
            let x = (rng.next_u64() as usize % (width - 2)) + 1;
            let y = (rng.next_u64() as usize % (height - 2)) + 1;
            let idx = y * width + x;
            u[idx] = 0.50;
            v[idx] = 0.25 * suitability.clamp(0.2, 1.0);
        }

        let f = (self.feed_rate * (0.75 + 0.5 * moisture.clamp(0.0, 1.0))).clamp(0.015, 0.08);
        let k = (self.kill_rate * (1.15 - 0.35 * shade.clamp(0.0, 1.0))).clamp(0.04, 0.075);
        let mut next_u = u.clone();
        let mut next_v = v.clone();

        for _ in 0..iterations.min(64) {
            for y in 0..height {
                let ym = (y + height - 1) % height;
                let yp = (y + 1) % height;
                for x in 0..width {
                    let xm = (x + width - 1) % width;
                    let xp = (x + 1) % width;
                    let i = y * width + x;
                    let lap_u = u[y * width + xm]
                        + u[y * width + xp]
                        + u[ym * width + x]
                        + u[yp * width + x]
                        - 4.0 * u[i];
                    let lap_v = v[y * width + xm]
                        + v[y * width + xp]
                        + v[ym * width + x]
                        + v[yp * width + x]
                        - 4.0 * v[i];
                    let uvv = u[i] * v[i] * v[i];
                    next_u[i] = (u[i] + (self.diff_u * lap_u - uvv + f * (1.0 - u[i])) * self.dt)
                        .clamp(0.0, 1.0);
                    next_v[i] = (v[i] + (self.diff_v * lap_v + uvv - (f + k) * v[i]) * self.dt)
                        .clamp(0.0, 1.0);
                }
            }
            std::mem::swap(&mut u, &mut next_u);
            std::mem::swap(&mut v, &mut next_v);
        }

        for val in &mut v {
            *val = (*val * 2.2 * suitability).clamp(0.0, 1.0);
        }
        v
    }

    /// Evaluates a `width × height` Gray–Scott reaction-diffusion moss/lichen field
    /// driven by spatial `AnalyticalMasks` (`horizon_ao`, `moisture`, `insolation`,
    /// `crevice_curvature`, and surface `normal_y` `N.y`).
    #[must_use]
    pub fn evaluate_mask_driven_moss(
        &self,
        width: usize,
        height: usize,
        masks: &MossMicroclimateMasks,
        iterations: usize,
        seed: u64,
    ) -> Vec<f32> {
        let len = width * height;
        if width < 3 || height < 3 || len == 0 {
            return vec![0.0; len];
        }
        let mut rng = SeedTreeRng::from_seed(seed ^ 0x67AA_5C09);
        let mut u = vec![1.0_f32; len];
        let mut v = vec![0.0_f32; len];
        let mut suitability_grid = vec![0.0_f32; len];
        let mut feed_grid = vec![self.feed_rate; len];
        let mut kill_grid = vec![self.kill_rate; len];

        let mut total_suitability = 0.0_f32;
        for i in 0..len {
            let ao = masks.horizon_ao_at(i).clamp(0.0, 1.0);
            let moist = masks.moisture_at(i).clamp(0.0, 1.0);
            let insol = masks.insolation_at(i).clamp(0.0, 1.5);
            let curv = masks.crevice_curvature_at(i).clamp(-1.0, 1.0);
            let ny = masks.normal_y_at(i).clamp(-1.0, 1.0);

            // Crevices (negative curvature) trap moisture; shaded (low insolation, low horizon_ao sky openness)
            // and upward-facing (ny > 0) surfaces support dense moss, while dry sunlit overhangs stay bare.
            let shade = ((1.0 - insol * 0.65) * 0.6 + (1.0 - ao * 0.5) * 0.4).clamp(0.0, 1.0);
            let crevice_bonus = (-curv).clamp(0.0, 1.0) * 0.35;
            let upward_factor = (ny * 0.65 + 0.35).clamp(0.05, 1.0);
            let suit = ((moist * 0.58 + shade * 0.42 + crevice_bonus)
                * upward_factor
                * (1.0 - (insol - 0.85).max(0.0) * 0.6))
                .clamp(0.0, 1.0);
            suitability_grid[i] = suit;
            total_suitability += suit;

            feed_grid[i] =
                (self.feed_rate * (0.72 + 0.62 * moist + crevice_bonus * 0.3)).clamp(0.015, 0.085);
            kill_grid[i] =
                (self.kill_rate * (1.18 - 0.42 * shade - 0.15 * upward_factor)).clamp(0.038, 0.078);

            // Nucleate proportionally to local microclimate suitability
            if suit > 0.18 && rng.next_f32() < suit * 0.18 {
                u[i] = 0.50;
                v[i] = (0.24 * suit).clamp(0.05, 0.35);
            }
        }

        if total_suitability <= 0.05 {
            return v;
        }

        let mut next_u = u.clone();
        let mut next_v = v.clone();
        for _ in 0..iterations.min(64) {
            for y in 0..height {
                let ym = (y + height - 1) % height;
                let yp = (y + 1) % height;
                for x in 0..width {
                    let xm = (x + width - 1) % width;
                    let xp = (x + 1) % width;
                    let i = y * width + x;
                    let lap_u = u[y * width + xm]
                        + u[y * width + xp]
                        + u[ym * width + x]
                        + u[yp * width + x]
                        - 4.0 * u[i];
                    let lap_v = v[y * width + xm]
                        + v[y * width + xp]
                        + v[ym * width + x]
                        + v[yp * width + x]
                        - 4.0 * v[i];
                    let uvv = u[i] * v[i] * v[i];
                    let f = feed_grid[i];
                    let k = kill_grid[i];
                    next_u[i] = (u[i] + (self.diff_u * lap_u - uvv + f * (1.0 - u[i])) * self.dt)
                        .clamp(0.0, 1.0);
                    next_v[i] = (v[i] + (self.diff_v * lap_v + uvv - (f + k) * v[i]) * self.dt)
                        .clamp(0.0, 1.0);
                }
            }
            std::mem::swap(&mut u, &mut next_u);
            std::mem::swap(&mut v, &mut next_v);
        }

        for i in 0..len {
            v[i] = (v[i] * 2.4 * suitability_grid[i]).clamp(0.0, 1.0);
        }
        v
    }
}

/// Spatial microclimate masks driving [`GrayScottMossEvaluator::evaluate_mask_driven_moss`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MossMicroclimateMasks {
    pub horizon_ao: Vec<f32>,
    pub moisture: Vec<f32>,
    pub insolation: Vec<f32>,
    pub crevice_curvature: Vec<f32>,
    pub normal_y: Vec<f32>,
}

impl MossMicroclimateMasks {
    /// Creates a uniform `len`-element mask bundle for microclimate testing or homogeneous patches.
    #[must_use]
    pub fn uniform(
        len: usize,
        horizon_ao: f32,
        moisture: f32,
        insolation: f32,
        crevice_curvature: f32,
        normal_y: f32,
    ) -> Self {
        Self {
            horizon_ao: vec![horizon_ao; len],
            moisture: vec![moisture; len],
            insolation: vec![insolation; len],
            crevice_curvature: vec![crevice_curvature; len],
            normal_y: vec![normal_y; len],
        }
    }

    #[inline]
    fn horizon_ao_at(&self, i: usize) -> f32 {
        self.horizon_ao.get(i).copied().unwrap_or(0.5)
    }

    #[inline]
    fn moisture_at(&self, i: usize) -> f32 {
        self.moisture.get(i).copied().unwrap_or(0.5)
    }

    #[inline]
    fn insolation_at(&self, i: usize) -> f32 {
        self.insolation.get(i).copied().unwrap_or(0.5)
    }

    #[inline]
    fn crevice_curvature_at(&self, i: usize) -> f32 {
        self.crevice_curvature.get(i).copied().unwrap_or(0.0)
    }

    #[inline]
    fn normal_y_at(&self, i: usize) -> f32 {
        self.normal_y.get(i).copied().unwrap_or(1.0)
    }
}

/// Convenience wrapper evaluating mask-driven Gray–Scott moss/lichen growth from
/// `horizon_ao`, `moisture`, `insolation`, `crevice_curvature`, and `N.y`.
#[must_use]
pub fn evaluate_mask_driven_moss(
    evaluator: &GrayScottMossEvaluator,
    width: usize,
    height: usize,
    masks: &MossMicroclimateMasks,
    iterations: usize,
    seed: u64,
) -> Vec<f32> {
    evaluator.evaluate_mask_driven_moss(width, height, masks, iterations, seed)
}

/// Generates a deterministic Bezier-lathe gill fungus mesh (stem + curved pileus cap + radial gills).
#[must_use]
pub fn generate_gill_fungus_mesh(
    cap_radius_m: f32,
    stem_height_m: f32,
    radial_segments: usize,
    gill_count: usize,
    cap_rgb: [f32; 3],
    seed: u64,
) -> BotanicalMeshSurface {
    let mut rng = SeedTreeRng::from_seed(seed ^ 0xF066_1001);
    let mut mesh = BotanicalMeshSurface {
        is_open_surface: false,
        ..Default::default()
    };
    let sides = radial_segments.max(6);
    let cap_r = cap_radius_m.max(0.02);
    let stem_h = stem_height_m.max(0.02);
    let stem_r = cap_r * 0.18;

    // 1. Cubic Bezier lathe profile from stem base (0,0) -> stem neck -> cap dome apex.
    let profile: [(f32, f32); 6] = [
        (stem_r * 1.25, 0.0),
        (stem_r * 0.90, stem_h * 0.45),
        (stem_r * 0.85, stem_h * 0.92),
        (cap_r, stem_h * 0.94),
        (cap_r * 0.65, stem_h * (1.16 + rng.range_f32(0.0, 0.08))),
        (0.002, stem_h * 1.24),
    ];

    let ring_stride = sides + 1;
    for (p_idx, &(r, y)) in profile.iter().enumerate() {
        let v = p_idx as f32 / (profile.len() - 1) as f32;
        let is_cap = p_idx >= 3;
        let col = if is_cap { cap_rgb } else { [0.86, 0.82, 0.74] };
        for s in 0..=sides {
            let angle = (s % sides) as f32 / sides as f32 * TAU;
            let (sa, ca) = angle.sin_cos();
            let pos = Vec3::new(r * ca, y, r * sa);
            let n = if p_idx == profile.len() - 1 {
                Vec3::Y
            } else {
                Vec3::new(ca, if is_cap { 0.65 } else { 0.1 }, sa).normalize()
            };
            mesh.positions.push(pos.to_array());
            mesh.normals.push(n.to_array());
            mesh.uvs.push([s as f32 / sides as f32, v]);
            mesh.colors.push([col[0], col[1], col[2], 1.0]);
            mesh.wind_attribs.push(TreeWindVertexAttrib::for_bark(
                [0.0, 0.0, 0.0],
                0,
                0.85,
                0.0,
            ));
        }
    }

    for ring in 0..(profile.len() - 1) {
        let r0 = ring * ring_stride;
        let r1 = (ring + 1) * ring_stride;
        for s in 0..sides {
            let a = (r0 + s) as u32;
            let b = (r0 + s + 1) as u32;
            let c = (r1 + s) as u32;
            let d = (r1 + s + 1) as u32;
            mesh.indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }

    // 2. Radial lamellae (gills) under the cap.
    let gills = gill_count.clamp(4, 32);
    let gill_color = [0.72, 0.64, 0.56, 0.85];
    for g in 0..gills {
        let angle = (g as f32 / gills as f32) * TAU;
        let (sa, ca) = angle.sin_cos();
        let dir = Vec3::new(ca, 0.0, sa);
        let side_n = Vec3::new(-sa, 0.0, ca);
        let base_idx = mesh.positions.len() as u32;
        let p0 = dir * (stem_r * 0.95) + Vec3::Y * (stem_h * 0.88);
        let p1 = dir * (cap_r * 0.95) + Vec3::Y * (stem_h * 0.93);
        let p2 = dir * (cap_r * 0.92) + Vec3::Y * (stem_h * 0.98);
        for (pos, uv) in [(p0, [0.0, 0.0]), (p1, [1.0, 0.0]), (p2, [1.0, 1.0])] {
            mesh.positions.push(pos.to_array());
            mesh.normals.push(side_n.to_array());
            mesh.uvs.push(uv);
            mesh.colors.push(gill_color);
            mesh.wind_attribs
                .push(TreeWindVertexAttrib::for_bark([0.0, 0.0, 0.0], 0, 0.9, 0.0));
        }
        mesh.indices
            .extend_from_slice(&[base_idx, base_idx + 1, base_idx + 2]);
    }

    mesh
}

// ============================================================================
// 7. Stand-Level Crown Shyness (`StandCrownEnvelope`, 32 B POD)
// ============================================================================

/// 32-byte POD stand-level crown envelope encoding 8 azimuthal max-reach sectors,
/// solar phototropic lean vector, and light starvation factor.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct StandCrownEnvelope {
    /// 8 azimuthal max-reach sectors (`[0..8]` covering `0..2*PI`), quantized in `0.01 m` units.
    pub sector_reach_q: [u16; 8],
    /// Normalized solar lean direction vector `[x, y, z]`.
    pub solar_lean: [f32; 3],
    /// Light starvation factor in `[0.0, 1.0]` (`0.0` = open sun, `1.0` = heavily suppressed).
    pub light_starvation: f32,
}

const _: () = assert!(std::mem::size_of::<StandCrownEnvelope>() == 32);

impl StandCrownEnvelope {
    /// Constructs an uninhibited circular crown envelope of `radius_m`.
    #[must_use]
    pub fn open(radius_m: f32) -> Self {
        let q = (radius_m.clamp(0.1, 650.0) * 100.0).round() as u16;
        Self {
            sector_reach_q: [q; 8],
            solar_lean: [0.0, 1.0, 0.0],
            light_starvation: 0.0,
        }
    }

    /// Evaluates the interpolated max reach (meters) along horizontal `azimuth_rad`.
    #[must_use]
    pub fn reach_at_azimuth(&self, azimuth_rad: f32) -> f32 {
        let norm = (azimuth_rad.rem_euclid(TAU) / TAU) * 8.0;
        let i0 = (norm.floor() as usize) % 8;
        let i1 = (i0 + 1) % 8;
        let t = norm.fract();
        let r0 = f32::from(self.sector_reach_q[i0]) * 0.01;
        let r1 = f32::from(self.sector_reach_q[i1]) * 0.01;
        r0 + (r1 - r0) * t
    }

    /// Deterministic 16-bit hash for [`SeedToStandRecord`].
    #[must_use]
    pub fn compact_hash(&self) -> u16 {
        let mut h = 0x811C_9DC5_u32;
        for b in bytemuck::bytes_of(self) {
            h = (h ^ u32::from(*b)).wrapping_mul(0x0100_0193);
        }
        (h ^ (h >> 16)) as u16
    }
}

/// Input tree descriptor for [`solve_stand_crown_shyness`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StandTreeInput {
    pub position: Vec3,
    pub crown_radius_m: f32,
    pub height_m: f32,
    pub species: TreeSpeciesPreset,
}

/// Configuration for the sub-millisecond stand competition / crown-shyness solver.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StandCompetitionConfig {
    /// Minimum crown-shyness gap width carved between neighboring canopies (meters).
    pub shyness_gap_m: f32,
    /// Minimum fraction of original crown radius retained even under heavy crowding.
    pub min_reach_fraction: f32,
    /// Spatial grid bucket size in meters for $O(N)$ neighbor lookup.
    pub grid_cell_m: f32,
}

impl Default for StandCompetitionConfig {
    fn default() -> Self {
        Self {
            shyness_gap_m: 0.75,
            min_reach_fraction: 0.28,
            grid_cell_m: 12.0,
        }
    }
}

/// Solves stand-level crown shyness, azimuthal sector trimming, solar lean, and light
/// starvation across `trees` in $O(N)$ expected time (`< 1.5 ms` per chunk).
#[must_use]
pub fn solve_stand_crown_shyness(
    trees: &[StandTreeInput],
    config: &StandCompetitionConfig,
) -> Vec<StandCrownEnvelope> {
    if trees.is_empty() {
        return Vec::new();
    }

    let max_r = trees
        .iter()
        .map(|t| t.crown_radius_m)
        .fold(1.0_f32, f32::max);
    let cell_size = config
        .grid_cell_m
        .max(max_r * 2.0 + config.shyness_gap_m)
        .max(2.0);
    let inv_cell = 1.0 / cell_size;

    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(trees.len());
    for (idx, t) in trees.iter().enumerate() {
        let cx = (t.position.x * inv_cell).floor() as i32;
        let cz = (t.position.z * inv_cell).floor() as i32;
        grid.entry((cx, cz)).or_default().push(idx);
    }

    let mut out = Vec::with_capacity(trees.len());
    let gap = config.shyness_gap_m.max(0.0);
    let min_frac = config.min_reach_fraction.clamp(0.1, 0.9);

    for (i, tree) in trees.iter().enumerate() {
        let r_self = tree.crown_radius_m.max(0.3);
        let min_r = r_self * min_frac;
        let mut sectors = [r_self; 8];
        let mut pressure_vec = Vec2::ZERO;
        let mut shading_accum = 0.0_f32;

        let cx = (tree.position.x * inv_cell).floor() as i32;
        let cz = (tree.position.z * inv_cell).floor() as i32;

        for dx in -1..=1 {
            for dz in -1..=1 {
                if let Some(bucket) = grid.get(&(cx + dx, cz + dz)) {
                    for &j in bucket {
                        if i == j {
                            continue;
                        }
                        let other = trees[j];
                        let d_xz = Vec2::new(
                            other.position.x - tree.position.x,
                            other.position.z - tree.position.z,
                        );
                        let dist = d_xz.length();
                        let reach_sum = r_self + other.crown_radius_m.max(0.3) + gap;
                        if dist >= reach_sum || dist < 1e-4 {
                            continue;
                        }

                        // Height dominance: taller neighbors claim more of the shared gap.
                        let height_ratio =
                            (other.height_m / tree.height_m.max(0.5)).clamp(0.35, 2.2);
                        let self_share = 1.0 / (1.0 + height_ratio);
                        let max_allowed = ((dist - gap) * self_share).max(min_r);

                        let az = d_xz.y.atan2(d_xz.x).rem_euclid(TAU);
                        let center_sec = ((az / TAU) * 8.0).round() as usize % 8;
                        let left_sec = (center_sec + 7) % 8;
                        let right_sec = (center_sec + 1) % 8;

                        sectors[center_sec] = sectors[center_sec].min(max_allowed);
                        let side_allowed = (max_allowed * 0.65 + r_self * 0.35).max(min_r);
                        sectors[left_sec] = sectors[left_sec].min(side_allowed);
                        sectors[right_sec] = sectors[right_sec].min(side_allowed);

                        let overlap_frac = (1.0 - dist / reach_sum).clamp(0.0, 1.0);
                        pressure_vec -= (d_xz / dist) * (overlap_frac * height_ratio);
                        if other.height_m >= tree.height_m * 0.85 {
                            shading_accum += overlap_frac * height_ratio * 0.45;
                        }
                    }
                }
            }
        }

        let lean_xz = if pressure_vec.length_squared() > 1e-6 {
            pressure_vec.clamp_length_max(0.65)
        } else {
            Vec2::ZERO
        };
        let solar_lean = Vec3::new(lean_xz.x, 1.0, lean_xz.y).normalize();
        let sector_reach_q = sectors.map(|s| (s.clamp(0.1, 650.0) * 100.0).round() as u16);

        out.push(StandCrownEnvelope {
            sector_reach_q,
            solar_lean: solar_lean.to_array(),
            light_starvation: shading_accum.clamp(0.0, 1.0),
        });
    }

    out
}

// ============================================================================
// 8. BiomeFloraTable (BiomePreset + WaterZoneKind + RoadsideZone Mapping)
// ============================================================================

/// Six-zone roadside ecology classification matching `foreplay-terrain::roadside::RoadsideZone`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RoadsideZone {
    TravelledWay,
    VergeShoulder,
    DrainageDitch,
    CutOrFillSlope,
    ForestEcotone,
    Wilderness,
}

/// Output of [`BiomeFloraTable::resolve`] specifying botanical genome, maturity, and density.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BiomeFloraSelection {
    pub genome: FloraGenome,
    pub species_preset: Option<TreeSpeciesPreset>,
    pub maturity: f32,
    pub season: TreeSeasonState,
    pub density_multiplier: f32,
    pub assembly_id: &'static str,
}

/// Maps [`BiomePreset`] blend weights, [`WaterZoneKind`], and [`RoadsideZone`] to
/// [`FloraGenome`] / [`TreeSpeciesPreset`], maturity, and seasonality.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BiomeFloraTable;

impl BiomeFloraTable {
    /// Resolves the primary flora selection for a blended biome + water zone + roadside zone.
    #[must_use]
    pub fn resolve(
        biome_blend: &BiomeBlendResult,
        water_zone: WaterZoneKind,
        roadside_zone: RoadsideZone,
        env: &PlanetEnvelope,
        seed: u64,
    ) -> BiomeFloraSelection {
        let season = env.season_state();
        let unit = ((seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32) / 16_777_216.0;

        // 1. Strict roadway exclusion & road-edge stratification.
        match roadside_zone {
            RoadsideZone::TravelledWay => {
                return BiomeFloraSelection {
                    genome: FloraGenome::wildflower(),
                    species_preset: None,
                    maturity: 0.0,
                    season,
                    density_multiplier: 0.0,
                    assembly_id: "UnderstoryFernCluster",
                };
            }
            RoadsideZone::VergeShoulder => {
                return BiomeFloraSelection {
                    genome: FloraGenome::wildflower(),
                    species_preset: None,
                    maturity: 0.4 + 0.4 * unit,
                    season,
                    density_multiplier: 0.35,
                    assembly_id: "UnderstoryFernCluster",
                };
            }
            RoadsideZone::DrainageDitch => {
                return BiomeFloraSelection {
                    genome: FloraGenome::shrub_multi_stem(),
                    species_preset: None,
                    maturity: 0.55 + 0.35 * unit,
                    season,
                    density_multiplier: 0.80,
                    assembly_id: "RiparianReedCluster",
                };
            }
            RoadsideZone::CutOrFillSlope => {
                return BiomeFloraSelection {
                    genome: FloraGenome::shrub_multi_stem(),
                    species_preset: None,
                    maturity: 0.45 + 0.35 * unit,
                    season,
                    density_multiplier: 0.45,
                    assembly_id: "UnderstoryFernCluster",
                };
            }
            RoadsideZone::ForestEcotone | RoadsideZone::Wilderness => {}
        }

        // 2. Hydrological zone overrides for submerged kelp & riparian willows/reeds.
        match water_zone {
            WaterZoneKind::DeepChannel | WaterZoneKind::RapidsFoam => {
                return BiomeFloraSelection {
                    genome: FloraGenome::kelp_stalk(),
                    species_preset: None,
                    maturity: 0.65 + 0.35 * unit,
                    season,
                    density_multiplier: 0.40,
                    assembly_id: "RiparianReedCluster",
                };
            }
            WaterZoneKind::WetShoreBoulders => {
                return BiomeFloraSelection {
                    genome: FloraGenome::shrub_multi_stem(),
                    species_preset: None,
                    maturity: 0.5 + 0.4 * unit,
                    season,
                    density_multiplier: 0.70,
                    assembly_id: "RiparianReedCluster",
                };
            }
            WaterZoneKind::RiparianReeds => {
                let species = TreeSpeciesPreset::WeepingWillow;
                return BiomeFloraSelection {
                    genome: FloraGenome::from_species(species),
                    species_preset: Some(species),
                    maturity: 0.65 + 0.35 * unit,
                    season,
                    density_multiplier: 0.95,
                    assembly_id: "RiparianReedCluster",
                };
            }
            WaterZoneKind::DryUpland => {}
        }

        // 3. Stochastic weighted selection across BiomePreset blend weights.
        let mut chosen = BiomePreset::AlpineForest;
        let mut cursor = unit;
        for w in &biome_blend.weights {
            if let Some(preset) = BiomePreset::ALL.into_iter().find(|p| p.id() == w.biome_id) {
                chosen = preset;
                cursor -= w.weight;
                if cursor <= 0.0 {
                    break;
                }
            }
        }

        let (species_preset, genome, assembly_id) = match chosen {
            BiomePreset::TropicalCaribbeanCoast => {
                let sp = if unit < 0.72 {
                    TreeSpeciesPreset::CoastalPalm
                } else {
                    TreeSpeciesPreset::UrbanStreetOak
                };
                (
                    Some(sp),
                    FloraGenome::from_species(sp),
                    "BotanicalCoastalPalm",
                )
            }
            BiomePreset::AlpineForest => (
                Some(TreeSpeciesPreset::AlpinePine),
                FloraGenome::from_species(TreeSpeciesPreset::AlpinePine),
                "BotanicalAlpinePine",
            ),
            BiomePreset::NileOasisGarden => {
                if unit < 0.65 {
                    (
                        Some(TreeSpeciesPreset::CoastalPalm),
                        FloraGenome::from_species(TreeSpeciesPreset::CoastalPalm),
                        "BotanicalCoastalPalm",
                    )
                } else {
                    (
                        None,
                        FloraGenome::succulent_cactus(),
                        "UnderstoryFernCluster",
                    )
                }
            }
            BiomePreset::AegeanMarbleHill => (
                Some(TreeSpeciesPreset::JapaneseMaple),
                FloraGenome::from_species(TreeSpeciesPreset::JapaneseMaple),
                "BotanicalOakCanopy",
            ),
            BiomePreset::VolcanicBasaltCaldera => {
                if unit < 0.55 {
                    (
                        None,
                        FloraGenome::succulent_cactus(),
                        "UnderstoryFernCluster",
                    )
                } else {
                    (
                        None,
                        FloraGenome::shrub_multi_stem(),
                        "UnderstoryFernCluster",
                    )
                }
            }
        };

        let base_maturity = if roadside_zone == RoadsideZone::ForestEcotone {
            0.45 + 0.35 * unit
        } else {
            0.65 + 0.35 * unit
        };

        BiomeFloraSelection {
            genome,
            species_preset,
            maturity: base_maturity.clamp(0.25, 1.0),
            season,
            density_multiplier: 1.0,
            assembly_id,
        }
    }
}

// ============================================================================
// 9. Moonshot #7: KoopmanFloraModes64 (64 B POD)
// ============================================================================

/// 64-byte POD Koopman spectral eigenmode descriptor compressing nonlinear branch wind sway,
/// seasonal hue rotation, and snow-droop deformation for 100k-tree forest instancing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct KoopmanFloraModes64 {
    /// Four dominant Koopman modal angular frequencies (`rad/s`).
    pub mode_omega: [f32; 4],
    /// Four modal phase offsets (`radians`).
    pub mode_phase: [f32; 4],
    /// Four modal displacement amplitude gains.
    pub mode_gain: [f32; 4],
    /// Normalized prevailing horizontal sway axis `[dir_x, dir_z]`.
    pub wind_dir_xz: [f32; 2],
    /// Seasonal hue rotation in degrees.
    pub seasonal_hue_shift_deg: f32,
    /// Snow/rain canopy droop factor `[0.0, 1.0]`.
    pub snow_droop: f32,
}

const _: () = assert!(std::mem::size_of::<KoopmanFloraModes64>() == 64);

impl KoopmanFloraModes64 {
    /// Synthesizes a 64-byte [`KoopmanFloraModes64`] eigenmode bundle from genome + planet state.
    #[must_use]
    pub fn from_genome_and_env(genome: &FloraGenome, env: &PlanetEnvelope, seed: u64) -> Self {
        let mut rng = SeedTreeRng::from_seed(seed ^ 0x4B00_9AAA);
        let comp = genome.wind_compliance.clamp(0.05, 1.0);
        let base_omega = (1.1 + 1.8 * (1.0 - comp)).clamp(0.6, 4.0);
        let w_xz = Vec2::new(env.prevailing_wind.x, env.prevailing_wind.z).normalize_or(Vec2::X);
        let season = env.season_state();
        let (seasonal_hue_shift_deg, snow_droop) = match season {
            TreeSeasonState::Summer => (0.0, 0.0),
            TreeSeasonState::SpringBlossom => (-8.0, 0.04),
            TreeSeasonState::Autumn => (26.0, 0.08),
            TreeSeasonState::WinterSnow => (
                -14.0,
                if genome.archetype == FloraArchetype::ConiferTree {
                    0.38
                } else {
                    0.18
                },
            ),
        };
        Self {
            mode_omega: [
                base_omega,
                base_omega * 2.17,
                base_omega * 4.35,
                base_omega * 7.80,
            ],
            mode_phase: [
                rng.range_f32(0.0, TAU),
                rng.range_f32(0.0, TAU),
                rng.range_f32(0.0, TAU),
                rng.range_f32(0.0, TAU),
            ],
            mode_gain: [0.55 * comp, 0.28 * comp, 0.12 * comp, 0.05 * comp],
            wind_dir_xz: w_xz.to_array(),
            seasonal_hue_shift_deg,
            snow_droop,
        }
    }

    /// Evaluates continuous 3D Koopman modal wind + snow-droop displacement at `height_norm in [0, 1]`.
    #[must_use]
    pub fn evaluate_displacement(
        &self,
        height_norm: f32,
        lever_m: f32,
        time_sec: f32,
        wind_speed_mps: f32,
    ) -> Vec3 {
        let h = height_norm.clamp(0.0, 1.0);
        let cant = h * h * lever_m.max(0.0);
        let dir = Vec2::from_array(self.wind_dir_xz).normalize_or(Vec2::X);
        let perp = Vec2::new(-dir.y, dir.x);
        let amp_scale = (wind_speed_mps.max(0.0) * 0.08).min(2.5);

        let mut along = 0.0_f32;
        let mut cross = 0.0_f32;
        for m in 0..4 {
            let phase = self.mode_omega[m] * time_sec + self.mode_phase[m];
            along += self.mode_gain[m] * phase.sin();
            cross += self.mode_gain[m] * 0.42 * (phase * 1.13 + 0.7).cos();
        }
        let horiz = (dir * along + perp * cross) * (cant * amp_scale);
        let droop_y = -self.snow_droop * cant * 0.22;
        Vec3::new(horiz.x, droop_y, horiz.y)
    }
}

// ============================================================================
// 10. Unified ArborMeshOutput & ArborGenerator
// ============================================================================

/// Complete multi-strata botanical output ready for `foreplay-render` & `foreplay-polyamour`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArborMeshOutput {
    pub genome: FloraGenome,
    pub seed: u64,
    pub skeleton: BranchSkeleton,
    pub hermite_segments: Vec<CubicHermiteSegment64>,
    pub bark_mesh: BotanicalMeshSurface,
    pub canopy_mesh: BotanicalMeshSurface,
    pub flower_fruit_mesh: Option<BotanicalMeshSurface>,
    pub uv_nectar_guide: Vec<[f32; 2]>,
    pub koopman_modes: KoopmanFloraModes64,
    pub stand_envelope: Option<[u16; 8]>,
    pub stats: BotanicalTreeStats,
}

/// Unified clean-room botanical mesh & skeleton generator across all terrestrial/aquatic strata.
#[derive(Clone, Copy, Debug, Default)]
pub struct ArborGenerator;

impl ArborGenerator {
    /// Generates a full botanical asset from [`FloraGenome`], [`PlanetEnvelope`], optional
    /// [`StandCrownEnvelope`], `maturity`, and `seed`.
    #[must_use]
    pub fn generate(
        genome: &FloraGenome,
        env: &PlanetEnvelope,
        maturity: f32,
        stand_envelope: Option<&StandCrownEnvelope>,
        seed: u64,
    ) -> ArborMeshOutput {
        let koopman_modes = KoopmanFloraModes64::from_genome_and_env(genome, env, seed);
        let sector_q = stand_envelope.map(|s| s.sector_reach_q);

        // Tree archetypes use the high-detail BotanicalTreeGenerator + Hermite + Eloy/Palubicki bridges.
        match genome.archetype {
            FloraArchetype::BroadleafTree
            | FloraArchetype::ConiferTree
            | FloraArchetype::PalmFrond => {
                let mut cfg = genome.to_botanical_config(env, maturity);
                if let Some(st) = stand_envelope {
                    let mean_reach = st
                        .sector_reach_q
                        .iter()
                        .map(|&q| f32::from(q) * 0.01)
                        .sum::<f32>()
                        / 8.0;
                    if let CrownEnvelope::Ellipsoid {
                        center_y,
                        radius_xz,
                        half_height_y,
                    } = cfg.crown_envelope
                    {
                        cfg.crown_envelope = CrownEnvelope::Ellipsoid {
                            center_y,
                            radius_xz: radius_xz.min(mean_reach.max(1.2)),
                            half_height_y,
                        };
                    }
                }

                let mut tree = BotanicalTreeGenerator::generate(&cfg, seed);
                apply_eloy_pipe_and_cantilever_droop(
                    &mut tree.skeleton,
                    cfg.pipe_exponent,
                    cfg.tip_radius_m,
                    cfg.min_trunk_base_radius_m,
                    env.gravity,
                    env.prevailing_wind,
                    genome.wind_compliance,
                );
                let hermite_segments = CubicHermiteSegment64::from_skeleton(&tree.skeleton);

                // For conifers, enrich outer canopy with 3-rib curved needle sprays.
                if genome.archetype == FloraArchetype::ConiferTree
                    && let Some(tip_branch) = tree.skeleton.branches.last()
                    && let Some(tip_node) = tip_branch.nodes.last()
                {
                    emit_three_rib_needle_spray(
                        &mut tree.canopy_mesh,
                        Vec3::from_array(tip_node.pos),
                        Vec3::from_array(tip_node.tangent),
                        0.4,
                        cfg.leaf_card_size_m[0],
                        cfg.leaf_card_size_m[1],
                        0.12,
                        cfg.foliage_color,
                        0.85,
                        tip_branch.pivot_pos,
                        tip_branch.phase_offset,
                    );
                }

                // SpringBlossom or Wildflower generates Vogel + Gielis inflorescence accents.
                let (flower_fruit_mesh, uv_nectar_guide) = if env.season_state()
                    == TreeSeasonState::SpringBlossom
                    && let Some(tip_branch) = tree.skeleton.branches.last()
                    && let Some(tip_node) = tip_branch.nodes.last()
                {
                    let (fl_mesh, nectar) = generate_inflorescence_or_fruit(
                        Vec3::from_array(tip_node.pos),
                        Vec3::Y,
                        8,
                        0.18,
                        genome.flower_hue,
                        cfg.min_crown_clearance_m,
                        tip_branch.pivot_pos,
                        tip_branch.phase_offset,
                    );
                    (Some(fl_mesh), nectar)
                } else {
                    (None, Vec::new())
                };

                ArborMeshOutput {
                    genome: *genome,
                    seed,
                    skeleton: tree.skeleton,
                    hermite_segments,
                    bark_mesh: tree.bark_mesh,
                    canopy_mesh: tree.canopy_mesh,
                    flower_fruit_mesh,
                    uv_nectar_guide,
                    koopman_modes,
                    stand_envelope: sector_q,
                    stats: tree.stats,
                }
            }
            FloraArchetype::GillFungus => {
                let cap_r = (0.14 * (0.4 + 0.6 * maturity)).max(0.04);
                let stem_h = (0.22 * (0.4 + 0.6 * maturity)).max(0.05);
                let bark_mesh =
                    generate_gill_fungus_mesh(cap_r, stem_h, 12, 16, genome.flower_hue, seed);
                let canopy_mesh = BotanicalMeshSurface {
                    is_open_surface: true,
                    ..Default::default()
                };
                let stats = BotanicalTreeStats {
                    seed,
                    bark_vertex_count: bark_mesh.vertex_count(),
                    bark_triangle_count: bark_mesh.triangle_count(),
                    total_vertex_count: bark_mesh.vertex_count(),
                    total_triangle_count: bark_mesh.triangle_count(),
                    ..Default::default()
                };
                ArborMeshOutput {
                    genome: *genome,
                    seed,
                    skeleton: BranchSkeleton::default(),
                    hermite_segments: Vec::new(),
                    bark_mesh,
                    canopy_mesh,
                    flower_fruit_mesh: None,
                    uv_nectar_guide: Vec::new(),
                    koopman_modes,
                    stand_envelope: sector_q,
                    stats,
                }
            }
            _ => {
                // ShrubMultiStem / SucculentCactus / KelpStalk / Wildflower / MossLichen
                let skeleton = build_dichotomous_or_pinnate_skeleton(genome, env, maturity, seed);
                let hermite_segments = CubicHermiteSegment64::from_skeleton(&skeleton);
                let bark_mesh = mesh_skeleton_tubes(&skeleton, genome.bark_hue);
                let mut canopy_mesh = BotanicalMeshSurface {
                    is_open_surface: true,
                    ..Default::default()
                };
                let mut uv_nectar_guide = Vec::new();
                let mut flower_fruit_mesh = None;

                if genome.archetype != FloraArchetype::SucculentCactus {
                    for branch in &skeleton.branches {
                        let stations = compute_length_scaled_stations(branch, 0.32, 0.25);
                        for (s_i, (_, pos, tan)) in stations.into_iter().enumerate() {
                            emit_three_rib_needle_spray(
                                &mut canopy_mesh,
                                pos,
                                tan,
                                (s_i as f32) * GOLDEN_ANGLE_RAD,
                                0.32 * (0.5 + 0.5 * maturity),
                                0.45 * (0.5 + 0.5 * maturity),
                                0.10,
                                genome.foliage_hue,
                                0.88,
                                branch.pivot_pos,
                                branch.phase_offset,
                            );
                        }
                    }
                }
                if matches!(
                    genome.archetype,
                    FloraArchetype::Wildflower | FloraArchetype::SucculentCactus
                ) && let Some(top) = skeleton.branches.first().and_then(|b| b.nodes.last())
                {
                    let (fl, nectar) = generate_inflorescence_or_fruit(
                        Vec3::from_array(top.pos),
                        Vec3::Y,
                        9,
                        0.16,
                        genome.flower_hue,
                        0.05,
                        [0.0, 0.0, 0.0],
                        0.0,
                    );
                    flower_fruit_mesh = Some(fl);
                    uv_nectar_guide = nectar;
                }

                let stats = BotanicalTreeStats {
                    seed,
                    branch_count: skeleton.branches.len(),
                    bark_vertex_count: bark_mesh.vertex_count(),
                    bark_triangle_count: bark_mesh.triangle_count(),
                    canopy_vertex_count: canopy_mesh.vertex_count(),
                    canopy_triangle_count: canopy_mesh.triangle_count(),
                    total_vertex_count: bark_mesh.vertex_count() + canopy_mesh.vertex_count(),
                    total_triangle_count: bark_mesh.triangle_count() + canopy_mesh.triangle_count(),
                    ..Default::default()
                };

                ArborMeshOutput {
                    genome: *genome,
                    seed,
                    skeleton,
                    hermite_segments,
                    bark_mesh,
                    canopy_mesh,
                    flower_fruit_mesh,
                    uv_nectar_guide,
                    koopman_modes,
                    stand_envelope: sector_q,
                    stats,
                }
            }
        }
    }

    /// Generates an [`ArborMeshOutput`] directly from any of the `2,237` catalog entries in
    /// [`SpeciesDnaTable`], integrating multi-year [`GrowthSiteSim`] scaling, `1..=365`
    /// phenology evaluation, dense terminal compound twig clusters, and stand competition.
    #[must_use]
    pub fn from_dna(
        entry: &SpeciesDnaView<'_>,
        env: &PlanetEnvelope,
        maturity_years: f32,
        day_of_year: u16,
        stand_env: Option<&StandCrownEnvelope>,
        seed: u64,
    ) -> ArborMeshOutput {
        let dna = &entry.dna;
        let combined_seed = seed ^ u64::from(dna.seed).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let years = (maturity_years.round() as u16).clamp(1, 500);
        let growth = GrowthSiteSim::simulate(
            dna.height_m.max(0.4),
            dna.radius_m.max(0.02),
            years,
            1.0,
            &GrowthSiteConfig::default(),
            combined_seed,
        );
        let maturity_01 = growth.development_01.clamp(0.12, 1.0);
        let pheno = SpeciesDnaTable::embedded().evaluate_phenology_or_default(
            usize::from(entry.index),
            day_of_year.clamp(1, 365),
            combined_seed,
        );

        let rgb_lin = |c: [u8; 3]| -> [f32; 3] {
            [
                (f32::from(c[0]) / 255.0).powf(2.2),
                (f32::from(c[1]) / 255.0).powf(2.2),
                (f32::from(c[2]) / 255.0).powf(2.2),
            ]
        };
        let bark_hue = rgb_lin(dna.bark_rgb);
        let foliage_hue = rgb_lin(pheno.seasonal_tints.foliage_rgb);
        let flower_hue = rgb_lin(pheno.seasonal_tints.flower_rgb);

        // Handle Geological Presets (25 Rocks + 100 Minerals)
        if matches!(
            entry.category,
            SpeciesCategory::Rock | SpeciesCategory::Mineral
        ) {
            let bark_mesh = if entry.category == SpeciesCategory::Mineral {
                RockMineralGenerator::generate_mineral(
                    (dna.shape_id % 100) as u8,
                    dna.height_m.max(0.25),
                    combined_seed,
                )
            } else {
                let kind = RockFormationKind::ALL
                    [(dna.shape_id as usize) % RockFormationKind::ALL.len()];
                RockMineralGenerator::generate_rock(kind, dna.height_m.max(0.4), combined_seed)
            };
            let genome = FloraGenome {
                archetype: FloraArchetype::MossLichen,
                max_height_m: dna.height_m,
                bark_hue,
                foliage_hue,
                flower_hue,
                ..FloraGenome::wildflower()
            };
            let stats = BotanicalTreeStats {
                seed: combined_seed,
                bark_vertex_count: bark_mesh.vertex_count(),
                bark_triangle_count: bark_mesh.triangle_count(),
                total_vertex_count: bark_mesh.vertex_count(),
                total_triangle_count: bark_mesh.triangle_count(),
                ..Default::default()
            };
            return ArborMeshOutput {
                genome,
                seed: combined_seed,
                skeleton: BranchSkeleton::default(),
                hermite_segments: Vec::new(),
                bark_mesh,
                canopy_mesh: BotanicalMeshSurface {
                    is_open_surface: true,
                    ..Default::default()
                },
                flower_fruit_mesh: None,
                uv_nectar_guide: Vec::new(),
                koopman_modes: KoopmanFloraModes64::from_genome_and_env(&genome, env, combined_seed),
                stand_envelope: stand_env.map(|s| s.sector_reach_q),
                stats,
            };
        }

        let is_conifer = entry.has_tag("conifer")
            || entry.has_tag("evergreen")
            || entry.has_tag("pine")
            || entry.has_tag("spruce")
            || entry.has_tag("fir")
            || entry.has_tag("cypress")
            || entry.has_tag("cedar");
        let is_palm = entry.has_tag("palm") || entry.kind_name == "palm";
        let is_fungus = entry.kind_name == "fungus";

        let archetype = if is_fungus {
            FloraArchetype::GillFungus
        } else if entry.category == SpeciesCategory::Tree {
            if is_palm {
                FloraArchetype::PalmFrond
            } else if is_conifer {
                FloraArchetype::ConiferTree
            } else {
                FloraArchetype::BroadleafTree
            }
        } else if matches!(entry.category, SpeciesCategory::Shrub) {
            FloraArchetype::ShrubMultiStem
        } else if entry.kind_name == "cactus" || entry.kind_name == "succulent" {
            FloraArchetype::SucculentCactus
        } else if entry.kind_name == "marine" || entry.kind_name == "aquatic" {
            FloraArchetype::KelpStalk
        } else if entry.kind_name == "moss" || entry.kind_name == "lichen" {
            FloraArchetype::MossLichen
        } else {
            FloraArchetype::Wildflower
        };

        let species_preset = match archetype {
            FloraArchetype::ConiferTree => Some(TreeSpeciesPreset::AlpinePine),
            FloraArchetype::PalmFrond => Some(TreeSpeciesPreset::CoastalPalm),
            FloraArchetype::BroadleafTree => {
                if dna.droop > 0.55 {
                    Some(TreeSpeciesPreset::WeepingWillow)
                } else if dna.height_m < 9.0 {
                    Some(TreeSpeciesPreset::JapaneseMaple)
                } else {
                    Some(TreeSpeciesPreset::UrbanStreetOak)
                }
            }
            _ => None,
        };

        let genome = FloraGenome {
            archetype,
            species_preset,
            apical_dominance: (0.25 + 0.65 * dna.lift).clamp(0.1, 0.96),
            pipe_exponent: eloy_pipe_exponent(env.prevailing_wind.length()),
            branching_angle_rad: (0.35 + 0.75 * dna.spread).clamp(0.25, 1.35),
            phyllotaxis_angle_rad: GOLDEN_ANGLE_RAD,
            phototropism: (0.15 + 0.45 * dna.lift).clamp(0.05, 0.85),
            gravitropism: (0.15 - 0.55 * dna.droop).clamp(-0.6, 0.6),
            wind_compliance: (0.35 + 0.45 * dna.bend).clamp(0.1, 0.95),
            max_height_m: growth.final_height_m.max(0.3),
            slenderness_ratio: (dna.height_m / (dna.radius_m * 2.0).max(0.04)).clamp(4.0, 95.0),
            canopy_density: dna.density.clamp(0.15, 2.0),
            leaf_area_index: (dna.density * (0.4 + 0.6 * pheno.leaf_frac)).clamp(0.1, 2.2),
            bark_hue,
            foliage_hue,
            flower_hue,
            drought_tolerance: if entry.has_tag("desert") { 0.9 } else { 0.45 },
            cold_hardiness: if is_conifer || entry.has_tag("alpine") {
                0.92
            } else {
                0.55
            },
        };

        let mut env_tuned = *env;
        if pheno.flower_open > 0.35 {
            env_tuned.season_phase = 0.12;
        } else if pheno.weather.snow > 0.45 {
            env_tuned.season_phase = 0.85;
        }

        let mut out = Self::generate(&genome, &env_tuned, maturity_01, stand_env, combined_seed);

        // Upgrade tree/shrub canopy with dense terminal compound twig clusters & voxel sky-AO
        if matches!(
            archetype,
            FloraArchetype::BroadleafTree
                | FloraArchetype::ConiferTree
                | FloraArchetype::ShrubMultiStem
        ) && !out.skeleton.branches.is_empty()
        {
            let layout = ConiferBranchletLayout::from_species_dna(dna.shape_id, is_conifer);
            let dense_cfg = DenseCrownConfig {
                is_conifer,
                layout,
                base_card_size_m: (dna.leaf_size_m * 1.45).clamp(0.08, 0.28),
                terminal_multiplier: 6,
                voxel_resolution: 24,
                foliage_rgb: foliage_hue,
                tips_rgb: rgb_lin(dna.tips_rgb),
                height_cap_m: growth.final_height_m * 1.12,
                width_cap_m: (growth.final_height_m * (0.38 + 0.42 * dna.spread)).max(1.2),
                depth_cap_m: (growth.final_height_m * (0.38 + 0.42 * dna.spread)).max(1.2),
                ..DenseCrownConfig::default()
            };
            let dense = generate_dense_crown(&out.skeleton, &dense_cfg, combined_seed);
            if dense.canopy_mesh.triangle_count() > 0 {
                out.canopy_mesh = dense.canopy_mesh;
                out.stats.canopy_vertex_count = out.canopy_mesh.vertex_count();
                out.stats.canopy_triangle_count = out.canopy_mesh.triangle_count();
                out.stats.leaf_card_count = dense.card_count;
                out.stats.total_vertex_count =
                    out.bark_mesh.vertex_count() + out.canopy_mesh.vertex_count();
                out.stats.total_triangle_count =
                    out.bark_mesh.triangle_count() + out.canopy_mesh.triangle_count();
            }
        }

        out
    }
}

// ============================================================================
// 10b. Dense Compound Branchlet Crowns, Conifer Layouts, Sky-AO & Pruning
// ============================================================================

/// All 12 conifer & compound branchlet shoot layouts (`branchlet.js`, `shoot-layout.js`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum ConiferBranchletLayout {
    Awl = 0,
    Lance = 1,
    Ranks = 2,
    Whorl = 3,
    Spur = 4,
    Fir = 5,
    Larch = 6,
    Coastal = 7,
    Opposite = 8,
    Alternate = 9,
    Sequoia = 10,
    Fan = 11,
}

impl ConiferBranchletLayout {
    pub const ALL: [Self; 12] = [
        Self::Awl,
        Self::Lance,
        Self::Ranks,
        Self::Whorl,
        Self::Spur,
        Self::Fir,
        Self::Larch,
        Self::Coastal,
        Self::Opposite,
        Self::Alternate,
        Self::Sequoia,
        Self::Fan,
    ];

    #[must_use]
    pub const fn from_species_dna(shape_id: u16, is_conifer: bool) -> Self {
        if !is_conifer {
            return if shape_id.is_multiple_of(2) {
                Self::Alternate
            } else {
                Self::Opposite
            };
        }
        Self::ALL[(shape_id as usize) % Self::ALL.len()]
    }
}

/// Parametric specification for a compound terminal twig/branchlet cluster (`5–6` order shoots).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompoundBranchletSpec {
    pub layout: ConiferBranchletLayout,
    pub sub_orders: u8,
    pub leaves_per_twig: u8,
    pub card_size_m: f32,
    pub fascicle_spread_rad: f32,
}

impl Default for CompoundBranchletSpec {
    fn default() -> Self {
        Self {
            layout: ConiferBranchletLayout::Alternate,
            sub_orders: 5,
            leaves_per_twig: 11,
            card_size_m: 0.16,
            fascicle_spread_rad: 0.52,
        }
    }
}

/// Tight per-row UV silhouette `[left_u, right_u]` bounds (`bladeContours` from `maps.js`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BladeContourRow {
    pub left_u: f32,
    pub right_u: f32,
}

/// Configuration for [`generate_dense_crown`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DenseCrownConfig {
    pub is_conifer: bool,
    pub layout: ConiferBranchletLayout,
    /// Card width/length in meters (`~2.5x` smaller than legacy 0.65m cards, e.g. `0.18 m`).
    pub base_card_size_m: f32,
    /// Terminal card density multiplier (`6..=8` produces 6x–8x denser outer shoot sprays).
    pub terminal_multiplier: u8,
    /// Voxel sky-AO grid resolution (`24` or `48`).
    pub voxel_resolution: usize,
    pub foliage_rgb: [f32; 3],
    pub tips_rgb: [f32; 3],
    pub height_cap_m: f32,
    pub width_cap_m: f32,
    pub depth_cap_m: f32,
}

impl Default for DenseCrownConfig {
    fn default() -> Self {
        Self {
            is_conifer: false,
            layout: ConiferBranchletLayout::Alternate,
            base_card_size_m: 0.18,
            terminal_multiplier: 6,
            voxel_resolution: 24,
            foliage_rgb: [0.16, 0.34, 0.11],
            tips_rgb: [0.24, 0.46, 0.16],
            height_cap_m: 18.0,
            width_cap_m: 8.0,
            depth_cap_m: 8.0,
        }
    }
}

/// Output of [`generate_dense_crown`].
#[derive(Clone, Debug, PartialEq)]
pub struct DenseCrownOutput {
    pub canopy_mesh: BotanicalMeshSurface,
    pub card_count: usize,
    /// Per-card `[0.0, 1.0]` outer-crown illumination mask (`openShoots` bloom gating).
    pub open_shoots: Vec<f32>,
    /// Silhouette-hugging UV bounds along card height (`bladeContours`).
    pub blade_contours: Vec<BladeContourRow>,
    /// Computed coarse voxel sky attenuation grid (`res^3`).
    pub voxel_sky_ao: Vec<f32>,
}

/// Continuous volumetric rational asymptote pruning (`pruning.js`).
/// Leaves inner 80% untouched and smoothly compresses the outer 20% toward `cap`.
#[must_use]
pub fn rational_prune_scalar(x: f32, cap: f32) -> f32 {
    let c = cap.abs().max(0.1);
    let ax = x.abs();
    if ax <= 0.8 * c {
        x
    } else {
        x.signum() * c * (1.0 - 0.2 / (5.0 * ax / c - 3.0))
    }
}

/// Applies volumetric rational pruning to a 3D crown point (`heightCap`, `widthCap`, `depthCap`).
#[must_use]
pub fn rational_prune_point(p: Vec3, height_cap: f32, width_cap: f32, depth_cap: f32) -> Vec3 {
    let y = if p.y <= 0.8 * height_cap {
        p.y
    } else {
        rational_prune_scalar(p.y, height_cap)
    };
    Vec3::new(
        rational_prune_scalar(p.x, width_cap),
        y,
        rational_prune_scalar(p.z, depth_cap),
    )
}

/// Computes `openShoots` outer-crown bloom suitability (`0.0..=1.0`) per point by binning
/// `(height_bin, azimuth_bin)` radial maxima and favoring sunlit outer/crest shoots.
#[must_use]
pub fn compute_open_shoots_mask(points: &[Vec3]) -> Vec<f32> {
    if points.is_empty() {
        return Vec::new();
    }
    const H_BINS: usize = 8;
    const A_BINS: usize = 16;
    let min_y = points.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
    let max_y = points
        .iter()
        .map(|p| p.y)
        .fold(f32::NEG_INFINITY, f32::max)
        .max(min_y + 0.1);
    let mut max_r = [0.001f32; H_BINS * A_BINS];
    for &p in points {
        let hb = (((p.y - min_y) / (max_y - min_y) * (H_BINS as f32 - 0.01)) as usize)
            .min(H_BINS - 1);
        let az = (p.z.atan2(p.x) + PI) / TAU;
        let ab = ((az * A_BINS as f32) as usize).min(A_BINS - 1);
        let r = (p.x * p.x + p.z * p.z).sqrt();
        let slot = hb * A_BINS + ab;
        if r > max_r[slot] {
            max_r[slot] = r;
        }
    }
    points
        .iter()
        .map(|&p| {
            let hb = (((p.y - min_y) / (max_y - min_y) * (H_BINS as f32 - 0.01)) as usize)
                .min(H_BINS - 1);
            let az = (p.z.atan2(p.x) + PI) / TAU;
            let ab = ((az * A_BINS as f32) as usize).min(A_BINS - 1);
            let r = (p.x * p.x + p.z * p.z).sqrt();
            let rad_frac = (r / max_r[hb * A_BINS + ab]).clamp(0.0, 1.0);
            let crest = ((p.y - min_y) / (max_y - min_y)).clamp(0.0, 1.0);
            (0.65 * rad_frac.powf(1.4) + 0.35 * crest).clamp(0.0, 1.0)
        })
        .collect()
}

/// Evaluates `res^3` (`24^3` or `48^3`) top-down canopy sky-AO darkening interior cards
/// (`0.86 * (0.4 * above + 0.15 * 4-neighbors)` -> `0.18 + 0.82 * exp(-vox * 1.28)`).
#[must_use]
pub fn evaluate_canopy_voxel_sky_ao(points: &[Vec3], grid_res: usize) -> (Vec<f32>, Vec<f32>) {
    let res = grid_res.clamp(8, 48);
    let n3 = res * res * res;
    if points.is_empty() {
        return (Vec::new(), vec![1.0; n3]);
    }
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for &p in points {
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    let span = (bmax - bmin).max(Vec3::splat(0.25));
    let mut density = vec![0.0f32; n3];
    let idx_of = |x: usize, y: usize, z: usize| -> usize { (y * res + z) * res + x };

    let mut coords = Vec::with_capacity(points.len());
    for &p in points {
        let f = (p - bmin) / span;
        let x = ((f.x * (res - 1) as f32).round() as usize).min(res - 1);
        let y = ((f.y * (res - 1) as f32).round() as usize).min(res - 1);
        let z = ((f.z * (res - 1) as f32).round() as usize).min(res - 1);
        density[idx_of(x, y, z)] += 0.22;
        coords.push((x, y, z));
    }

    // Top-down cumulative sky attenuation propagation
    let mut accum = vec![0.0f32; n3];
    for y in (0..res).rev() {
        for z in 0..res {
            for x in 0..res {
                let id = idx_of(x, y, z);
                let above_att = if y + 1 < res {
                    let c = accum[idx_of(x, y + 1, z)];
                    let l = accum[idx_of(x.saturating_sub(1), y + 1, z)];
                    let r = accum[idx_of((x + 1).min(res - 1), y + 1, z)];
                    let b = accum[idx_of(x, y + 1, z.saturating_sub(1))];
                    let f = accum[idx_of(x, y + 1, (z + 1).min(res - 1))];
                    0.86 * (0.40 * c + 0.15 * (l + r + b + f))
                } else {
                    0.0
                };
                accum[id] = density[id] + above_att;
            }
        }
    }

    let ao_per_point = coords
        .into_iter()
        .map(|(x, y, z)| (0.18 + 0.82 * (-accum[idx_of(x, y, z)] * 1.28).exp()).clamp(0.18, 1.0))
        .collect();
    (ao_per_point, accum)
}

/// Synthesizes dense terminal compound twig clusters (`5-6` order sympodial shoots, `6x-8x`
/// density with `~2.5x` smaller cards), `openShoots` bloom masking, voxel canopy sky-AO,
/// `bladeContours` silhouette bounds, and volumetric rational pruning.
#[must_use]
pub fn generate_dense_crown(
    skeleton: &BranchSkeleton,
    config: &DenseCrownConfig,
    seed: u64,
) -> DenseCrownOutput {
    let mut rng = SeedTreeRng::from_seed(seed ^ 0xDE45_C001);
    let mut canopy_mesh = BotanicalMeshSurface {
        is_open_surface: true,
        ..Default::default()
    };

    let blade_contours: Vec<BladeContourRow> = (0..8)
        .map(|r| {
            let v = (r as f32 + 0.5) / 8.0;
            let hw = 0.46 * (v * PI).sin().powf(0.55);
            BladeContourRow {
                left_u: 0.5 - hw,
                right_u: 0.5 + hw,
            }
        })
        .collect();

    let mult = usize::from(config.terminal_multiplier.clamp(4, 10));
    let card_sz = config.base_card_size_m.clamp(0.06, 0.35);

    let mut card_centers = Vec::new();
    let mut card_dirs = Vec::new();
    let mut card_pivots = Vec::new();
    let mut card_phases = Vec::new();
    let mut card_is_tip = Vec::new();

    for br in &skeleton.branches {
        if br.order.as_u8() == 0 || br.nodes.len() < 2 {
            continue;
        }
        let n_nodes = br.nodes.len();
        let start_i = if br.order.as_u8() == 1 { n_nodes / 2 } else { 0 };
        for ni in start_i..n_nodes {
            let node = &br.nodes[ni];
            let base = Vec3::from_array(node.pos);
            let tan = Vec3::from_array(node.tangent).normalize_or(Vec3::Y);
            let side = tan.cross(Vec3::Y).normalize_or(Vec3::X);
            let up = side.cross(tan).normalize_or(Vec3::Y);

            // Spawn order-5/6 sympodial sub-shoots at terminal twig nodes
            let shoots_here = if br.order.as_u8() >= 2 { mult } else { (mult / 2).max(2) };
            for s in 0..shoots_here {
                let frac = s as f32 / shoots_here.max(1) as f32;
                let az = s as f32 * GOLDEN_ANGLE_RAD + rng.range_f32(-0.3, 0.3);
                let (sa, ca) = az.sin_cos();
                let layout_bank = match config.layout {
                    ConiferBranchletLayout::Whorl | ConiferBranchletLayout::Spur => 0.45,
                    ConiferBranchletLayout::Ranks | ConiferBranchletLayout::Fir => 0.15,
                    ConiferBranchletLayout::Sequoia | ConiferBranchletLayout::Fan => 0.25,
                    _ => 0.35,
                };
                let shoot_dir = (tan * (0.55 + 0.35 * ca)
                    + side * (sa * (0.6 + layout_bank))
                    + up * (ca * layout_bank + rng.range_f32(-0.15, 0.25)))
                .normalize_or(Vec3::Y);
                let reach = card_sz * (0.9 + 1.6 * frac);
                let raw_pt = base + shoot_dir * reach;
                let pruned_pt = rational_prune_point(
                    raw_pt,
                    config.height_cap_m,
                    config.width_cap_m,
                    config.depth_cap_m,
                );
                card_centers.push(pruned_pt);
                card_dirs.push(shoot_dir);
                card_pivots.push(br.pivot_pos);
                card_phases.push(br.phase_offset + s as f32 * 0.37);
                card_is_tip.push(frac > 0.65);
            }
        }
    }

    let open_shoots = compute_open_shoots_mask(&card_centers);
    let (sky_ao, voxel_sky_ao) =
        evaluate_canopy_voxel_sky_ao(&card_centers, config.voxel_resolution);

    for (i, &center) in card_centers.iter().enumerate() {
        let dir = card_dirs[i];
        let right = dir.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(dir).normalize_or(Vec3::Y);
        let ao = sky_ao.get(i).copied().unwrap_or(0.8);
        let open = open_shoots.get(i).copied().unwrap_or(0.5);
        let tint_base = if card_is_tip[i] || open > 0.72 {
            config.tips_rgb
        } else {
            config.foliage_rgb
        };
        let shade = 0.72 + 0.28 * ao;
        let col = [
            (tint_base[0] * shade).clamp(0.0, 1.0),
            (tint_base[1] * shade).clamp(0.0, 1.0),
            (tint_base[2] * shade).clamp(0.0, 1.0),
            ao,
        ];
        let hw = card_sz * 0.5;
        let hl = card_sz * if config.is_conifer { 1.15 } else { 1.05 };
        // Crossed 2-plane 3D cluster for volumetric silhouette from all angles
        let base_v = canopy_mesh.positions.len() as u32;
        let c0 = blade_contours[1];
        let c1 = blade_contours[6];
        let pts = [
            center - right * hw * (c0.right_u - c0.left_u),
            center + right * hw * (c0.right_u - c0.left_u),
            center - right * hw * (c1.right_u - c1.left_u) + up * hl,
            center + right * hw * (c1.right_u - c1.left_u) + up * hl,
        ];
        let uvs = [[c0.left_u, 0.0], [c0.right_u, 0.0], [c1.left_u, 1.0], [c1.right_u, 1.0]];
        let wind = TreeWindVertexAttrib {
            branch_pivot_pos: card_pivots[i],
            hierarchy_order: 3,
            stiffness: 0.12,
            leaf_flutter: 0.85,
            phase_offset: card_phases[i],
        };
        for (p, uv) in pts.into_iter().zip(uvs.into_iter()) {
            canopy_mesh.positions.push(p.to_array());
            canopy_mesh.normals.push(dir.to_array());
            canopy_mesh.uvs.push(uv);
            canopy_mesh.colors.push(col);
            canopy_mesh.wind_attribs.push(wind);
        }
        canopy_mesh.indices.extend_from_slice(&[
            base_v,
            base_v + 1,
            base_v + 2,
            base_v + 1,
            base_v + 3,
            base_v + 2,
        ]);
    }

    DenseCrownOutput {
        card_count: card_centers.len(),
        canopy_mesh,
        open_shoots,
        blade_contours,
        voxel_sky_ao,
    }
}

fn mesh_skeleton_tubes(skeleton: &BranchSkeleton, bark_rgb: [f32; 3]) -> BotanicalMeshSurface {
    let mut mesh = BotanicalMeshSurface {
        is_open_surface: false,
        ..Default::default()
    };
    const SIDES: usize = 6;
    let stride = SIDES + 1;
    for branch in &skeleton.branches {
        if branch.nodes.len() < 2 {
            continue;
        }
        let base_vert = mesh.positions.len() as u32;
        for (i, nd) in branch.nodes.iter().enumerate() {
            let center = Vec3::from_array(nd.pos);
            let tan = Vec3::from_array(nd.tangent).normalize_or(Vec3::Y);
            let ref_ax = if tan.y.abs() < 0.92 { Vec3::Y } else { Vec3::X };
            let n_ax = tan.cross(ref_ax).normalize();
            let b_ax = tan.cross(n_ax).normalize();
            let r = nd.radius.max(0.005);
            let stiff = (1.0 - (i as f32 / branch.nodes.len() as f32) * 0.65).clamp(0.1, 1.0);
            for s in 0..=SIDES {
                let ang = (s % SIDES) as f32 / SIDES as f32 * TAU;
                let radial = n_ax * ang.cos() + b_ax * ang.sin();
                mesh.positions.push((center + radial * r).to_array());
                mesh.normals.push(radial.to_array());
                mesh.uvs.push([s as f32 / SIDES as f32, nd.arc_len]);
                mesh.colors
                    .push([bark_rgb[0], bark_rgb[1], bark_rgb[2], 1.0]);
                mesh.wind_attribs.push(TreeWindVertexAttrib::for_bark(
                    branch.pivot_pos,
                    branch.order.as_u8(),
                    stiff,
                    branch.phase_offset,
                ));
            }
        }
        for i in 0..(branch.nodes.len() - 1) {
            let r0 = base_vert + (i * stride) as u32;
            let r1 = base_vert + ((i + 1) * stride) as u32;
            for s in 0..SIDES as u32 {
                let a = r0 + s;
                let b = r0 + s + 1;
                let c = r1 + s;
                let d = r1 + s + 1;
                mesh.indices.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }
    }
    mesh
}

// ============================================================================
// 11. Terrain-Anchored Root Buttresses, Soil Collars & Arbor CausalField Bridge
// ============================================================================

/// Single terrain-projected root buttress spline emerging from a tree trunk flare.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RootButtressSpline {
    pub lobe_index: usize,
    pub control_points: Vec<Vec3>,
    pub radii_m: Vec<f32>,
    pub azimuth_rad: f32,
    pub downslope_alignment: f32,
}

/// Soil collar height hump stamped around a trunk base and proximal root buttresses.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SoilCollarSample {
    pub x: f32,
    pub z: f32,
    pub radius_m: f32,
    pub height_delta_m: f32,
    pub compaction: f32,
}

/// Forest-floor litter mask stamped beneath root collars & canopy drip lines.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LitterMaskSample {
    pub x: f32,
    pub z: f32,
    pub radius_m: f32,
    pub litter_density: f32,
    pub fuel_boost: f32,
    pub moisture_retention: f32,
    pub response_card_id: u16,
}

/// Full terrain coupling result returned by [`project_root_buttresses_and_soil_collars`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RootButtressProjection {
    pub splines: Vec<RootButtressSpline>,
    pub soil_collars: Vec<SoilCollarSample>,
    pub litter_mask: Vec<LitterMaskSample>,
}

/// Projects radial root buttress splines onto an arbitrary terrain `surface_fn(x, z) -> (height, normal)`
/// callback and returns terrain soil-collar height humps and forest-floor litter masks.
pub fn project_root_buttresses_and_soil_collars<F>(
    trunk_xz: Vec2,
    trunk_radius_m: f32,
    buttress_lobes: u8,
    max_reach_m: f32,
    seed: u64,
    surface_fn: F,
) -> RootButtressProjection
where
    F: Fn(f32, f32) -> (f32, Vec3),
{
    let mut rng = SeedTreeRng::from_seed(seed ^ 0x524F_4F54);
    let lobes = usize::from(buttress_lobes.max(3));
    let trunk_r = trunk_radius_m.max(0.08);
    let reach = max_reach_m.max(trunk_r * 2.2);
    let (center_y, center_normal) = surface_fn(trunk_xz.x, trunk_xz.y);
    let center_n = center_normal.normalize_or(Vec3::Y);
    let downhill_xz = Vec2::new(center_n.x, center_n.z);

    let mut out = RootButtressProjection::default();

    // Central trunk root-collar mound + forest-floor litter apron
    out.soil_collars.push(SoilCollarSample {
        x: trunk_xz.x,
        z: trunk_xz.y,
        radius_m: trunk_r * 2.6,
        height_delta_m: trunk_r * 0.42,
        compaction: 0.78,
    });
    out.litter_mask.push(LitterMaskSample {
        x: trunk_xz.x,
        z: trunk_xz.y,
        radius_m: reach * 1.15,
        litter_density: 0.85,
        fuel_boost: 0.72,
        moisture_retention: 0.48,
        response_card_id: ResponseCardId::DryPineNeedles.as_u16(),
    });

    let base_phase = rng.range_f32(0.0, TAU);
    let stations = 6_usize;

    for lobe in 0..lobes {
        let az = base_phase + (lobe as f32 / lobes as f32) * TAU + rng.range_f32(-0.22, 0.22);
        let dir = Vec2::new(az.cos(), az.sin());
        let downslope_align = if downhill_xz.length_squared() > 1e-5 {
            dir.dot(downhill_xz.normalize()).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        // Downslope buttresses elongate for mechanical tension/compression bracing
        let lobe_reach =
            reach * (1.0 + 0.32 * downslope_align.max(0.0)) * rng.range_f32(0.85, 1.15);

        let mut control_points = Vec::with_capacity(stations);
        let mut radii_m = Vec::with_capacity(stations);

        for s in 0..stations {
            let t = s as f32 / (stations - 1) as f32;
            let dist = trunk_r * 0.55 + t * lobe_reach;
            let lateral_wiggle = (t * PI * 1.5 + lobe as f32).sin() * 0.14 * trunk_r * t;
            let perp = Vec2::new(-dir.y, dir.x);
            let p_xz = trunk_xz + dir * dist + perp * lateral_wiggle;
            let (ground_y, ground_n) = surface_fn(p_xz.x, p_xz.y);
            let gn = ground_n.normalize_or(Vec3::Y);
            let slope_steepness = (1.0 - gn.y).clamp(0.0, 1.0);

            // Emerge above trunk collar near t=0, hug ground at mid-span, dive below soil at tip
            let flare_y = if t < 0.2 {
                (center_y + trunk_r * 0.65 * (1.0 - t / 0.2)).max(ground_y + trunk_r * 0.12)
            } else if t < 0.78 {
                ground_y + trunk_r * 0.18 * (1.0 - t) * (1.0 + 0.4 * slope_steepness)
            } else {
                ground_y - trunk_r * 0.25 * ((t - 0.78) / 0.22)
            };

            let r = trunk_r * 0.46 * (1.0 - 0.85 * t).max(0.08);
            control_points.push(Vec3::new(p_xz.x, flare_y, p_xz.y));
            radii_m.push(r);

            if s == 1 || s == 2 {
                out.soil_collars.push(SoilCollarSample {
                    x: p_xz.x,
                    z: p_xz.y,
                    radius_m: r * 2.4,
                    height_delta_m: r * 0.55,
                    compaction: 0.70,
                });
            }
            if s == 3 {
                out.litter_mask.push(LitterMaskSample {
                    x: p_xz.x,
                    z: p_xz.y,
                    radius_m: reach * 0.48,
                    litter_density: 0.68,
                    fuel_boost: 0.58,
                    moisture_retention: 0.52,
                    response_card_id: ResponseCardId::DryPineNeedles.as_u16(),
                });
            }
        }

        out.splines.push(RootButtressSpline {
            lobe_index: lobe,
            control_points,
            radii_m,
            azimuth_rad: az,
            downslope_alignment: downslope_align,
        });
    }

    out
}

/// Live ecological and combustion response output from [`Arbor::step_causal_field`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ArborCausalResponse {
    pub hydration: f32,
    pub foliage_health: f32,
    pub burn_fraction: f32,
    pub char_fraction: f32,
    pub leaf_drop: f32,
    pub moss_coverage: f32,
    pub droop_factor: f32,
    pub emissive_glow: f32,
}

/// Stateful botanical instance bridging [`FloraGenome`] & [`KoopmanFloraModes64`]
/// to live [`WorldFieldCell32`] thermodynamics, moisture, and combustion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Arbor {
    pub genome: FloraGenome,
    pub koopman_modes: KoopmanFloraModes64,
    pub hydration: f32,
    pub foliage_health: f32,
    pub burn_fraction: f32,
    pub char_fraction: f32,
    pub leaf_drop: f32,
    pub moss_coverage: f32,
    pub droop_factor: f32,
    pub emissive_glow: f32,
}

impl Arbor {
    /// Initializes a live [`Arbor`] instance from a [`FloraGenome`] and [`PlanetEnvelope`].
    #[must_use]
    pub fn from_genome(genome: FloraGenome, env: &PlanetEnvelope, seed: u64) -> Self {
        let koopman_modes = KoopmanFloraModes64::from_genome_and_env(&genome, env, seed);
        Self {
            genome,
            koopman_modes,
            hydration: (1.0 - env.aridity).clamp(0.15, 1.0),
            foliage_health: 1.0,
            burn_fraction: 0.0,
            char_fraction: 0.0,
            leaf_drop: 0.0,
            moss_coverage: (0.35 * (1.0 - env.aridity)).clamp(0.0, 1.0),
            droop_factor: koopman_modes.snow_droop,
            emissive_glow: 0.0,
        }
    }

    /// Advances botanical physiological, moss, droop, scorch, and combustion state
    /// in response to a [`WorldFieldCell32`] and [`ResponseCardGpu128`].
    pub fn step_causal_field(
        &mut self,
        cell: &WorldFieldCell32,
        card: &ResponseCardGpu128,
        env: &PlanetEnvelope,
        dt_s: f32,
    ) -> ArborCausalResponse {
        let dt = dt_s.clamp(1e-4, 1.0);
        let resp_env = ResponseEnv {
            ambient_temp_c: cell.temperature_c(),
            humidity: (1.0 - env.aridity).clamp(0.0, 1.0),
            wind_speed_mps: env.prevailing_wind.length(),
            precip_rate: 0.0,
        };
        let eval = card.evaluate(cell, &resp_env);
        let temp_c = cell.temperature_c();
        let moisture = cell.moisture();
        let cell_char = cell.carbonization();
        let cell_fuel = cell.fuel();

        // 1. Hydration tracking & drought wilt
        let target_hydration = (moisture * 0.75 + (1.0 - env.aridity) * 0.25).clamp(0.0, 1.0);
        self.hydration =
            (self.hydration + (target_hydration - self.hydration) * (1.5 * dt)).clamp(0.0, 1.0);

        let drought_threshold = 0.35 * (1.0 - self.genome.drought_tolerance * 0.65);
        let drought_stress = if self.hydration < drought_threshold {
            ((drought_threshold - self.hydration) / drought_threshold.max(0.05)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // 2. Thermal / combustion scorch & char coupling
        let ignition_c = card.combustion[0].min(275.0);
        let is_burning = (temp_c >= ignition_c && (cell_fuel > 0.01 || self.foliage_health > 0.05))
            || eval.emissive_intensity > 0.05;
        if is_burning {
            let fire_intensity = ((temp_c - ignition_c).max(20.0) / 350.0).clamp(0.1, 2.0);
            self.burn_fraction = (self.burn_fraction + fire_intensity * 0.6 * dt).clamp(0.0, 1.0);
            self.char_fraction = self
                .char_fraction
                .max(cell_char)
                .max((self.char_fraction + fire_intensity * 0.45 * dt).clamp(0.0, 1.0));
            self.foliage_health =
                (self.foliage_health - fire_intensity * 0.85 * dt).clamp(0.0, 1.0);
            self.leaf_drop = (self.leaf_drop + fire_intensity * 0.9 * dt).clamp(0.0, 1.0);
            self.moss_coverage = (self.moss_coverage - fire_intensity * 1.2 * dt).clamp(0.0, 1.0);
            self.emissive_glow =
                (eval.emissive_intensity.max(fire_intensity * 0.8)).clamp(0.0, 3.0);
        } else {
            self.burn_fraction = (self.burn_fraction - 0.5 * dt).clamp(0.0, 1.0);
            self.char_fraction = self.char_fraction.max(cell_char).clamp(0.0, 1.0);
            self.emissive_glow = (self.emissive_glow - 1.5 * dt).clamp(0.0, 3.0);
            // Slow foliage health / moss recovery when uncharred and hydrated
            if self.char_fraction < 0.5 && temp_c > -15.0 && temp_c < 45.0 {
                let recover = (1.0 - drought_stress) * (1.0 - self.char_fraction) * 0.15 * dt;
                self.foliage_health =
                    (self.foliage_health + recover - drought_stress * 0.25 * dt).clamp(0.0, 1.0);
                let target_moss = eval.moss_affinity * (1.0 - self.char_fraction);
                self.moss_coverage = (self.moss_coverage
                    + (target_moss - self.moss_coverage) * 0.35 * dt)
                    .clamp(0.0, 1.0);
            }
        }

        // 3. Canopy droop (snow load, moisture weight, or drought wilt) -> sync Koopman snow_droop
        let snow_load = if cell.response_palette_id() == ResponseCardId::PowderSnow.as_u16()
            || (temp_c < 1.5 && moisture > 0.4)
        {
            moisture * 0.45
        } else {
            0.0
        };
        let target_droop =
            (snow_load + drought_stress * 0.35 + self.char_fraction * 0.25).clamp(0.0, 1.0);
        self.droop_factor =
            (self.droop_factor + (target_droop - self.droop_factor) * (2.0 * dt)).clamp(0.0, 1.0);
        self.koopman_modes.snow_droop = self.droop_factor;

        ArborCausalResponse {
            hydration: self.hydration,
            foliage_health: self.foliage_health,
            burn_fraction: self.burn_fraction,
            char_fraction: self.char_fraction,
            leaf_drop: self.leaf_drop,
            moss_coverage: self.moss_coverage,
            droop_factor: self.droop_factor,
            emissive_glow: self.emissive_glow,
        }
    }
}

// ============================================================================
// 12. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcg_biome_assemblies::BiomeBlendWeight;
    use std::time::Instant;

    #[test]
    fn pod_struct_sizes_and_roundtrips_are_exact() {
        assert_eq!(std::mem::size_of::<SeedToStandRecord>(), 20);
        assert_eq!(std::mem::size_of::<StandCrownEnvelope>(), 32);
        assert_eq!(std::mem::size_of::<CubicHermiteSegment64>(), 64);
        assert_eq!(std::mem::size_of::<KoopmanFloraModes64>(), 64);

        let origin = Vec2::new(128.0, 256.0);
        let pos = Vec3::new(145.32, 42.125, 290.87);
        let rec = SeedToStandRecord::encode(999, pos, origin, 0.75, 0.90, 0x1234, 0xDEAD_BEEF);
        let decoded = rec.decode_position(origin);
        assert!((decoded.x - pos.x).abs() < 0.015);
        assert!((decoded.y - pos.y).abs() < 0.002);
        assert!((decoded.z - pos.z).abs() < 0.015);
        assert!((rec.age_01() - 0.75).abs() < 0.01);
        assert!((rec.health_01() - 0.90).abs() < 0.01);
        assert_eq!(bytemuck::bytes_of(&rec).len(), 20);
    }

    #[test]
    fn planet_envelope_morphospace_adapts_flora_and_eloy_exponent() {
        let genome = FloraGenome::from_species(TreeSpeciesPreset::UrbanStreetOak);
        let calm = PlanetEnvelope::earth_temperate();
        let alpine = PlanetEnvelope::alpine_windswept();
        let desert = PlanetEnvelope::arid_desert();

        let t_calm = genome.express(&calm, 1.0);
        let t_alpine = genome.express(&alpine, 1.0);
        let t_desert = genome.express(&desert, 1.0);

        assert!(t_alpine.pipe_exponent > t_calm.pipe_exponent);
        assert!((2.0..=2.3).contains(&t_alpine.pipe_exponent));
        assert!(t_alpine.height_m < t_calm.height_m);
        assert!(t_desert.leaf_area_scale < t_calm.leaf_area_scale);
        assert!(t_alpine.wind_lean.length() > t_calm.wind_lean.length());
    }

    #[test]
    fn palubicki_space_colonization_and_hermite_segments_valid() {
        let genome = FloraGenome::from_species(TreeSpeciesPreset::UrbanStreetOak);
        let env = PlanetEnvelope::earth_temperate();
        let skel =
            run_palubicki_growth(&genome, &env, None, &PalubickiGrowthConfig::default(), 2026);
        assert!(skel.branches.len() >= 3);
        assert!((2.0..=2.3).contains(&skel.pipe_exponent));

        let segs = CubicHermiteSegment64::from_skeleton(&skel);
        assert!(!segs.is_empty());
        for s in &segs {
            let p_mid = s.eval_position(0.5);
            let t_mid = s.eval_tangent(0.5);
            assert!(p_mid.is_finite());
            assert!((t_mid.length() - 1.0).abs() < 1e-3);
            assert!(s.eval_radius(0.0) >= s.eval_radius(1.0) - 1e-5);
        }
    }

    #[test]
    fn multi_strata_archetypes_needles_flowers_moss_and_fungi_generate_valid_geometry() {
        let env = PlanetEnvelope {
            season_phase: 0.10, // SpringBlossom
            ..PlanetEnvelope::earth_temperate()
        };

        for genome in [
            FloraGenome::from_species(TreeSpeciesPreset::AlpinePine),
            FloraGenome::shrub_multi_stem(),
            FloraGenome::succulent_cactus(),
            FloraGenome::kelp_stalk(),
            FloraGenome::wildflower(),
            FloraGenome {
                archetype: FloraArchetype::GillFungus,
                ..FloraGenome::wildflower()
            },
        ] {
            let out = ArborGenerator::generate(&genome, &env, 0.9, None, 42);
            assert!(out.bark_mesh.vertex_count() > 0);
            assert!(out.bark_mesh.triangle_count() > 0);
            let disp = out.koopman_modes.evaluate_displacement(0.8, 4.0, 1.5, 8.0);
            assert!(disp.is_finite() && disp.length() > 0.0);
        }

        // Gray-Scott moss coverage responds to moisture & shade
        let gs = GrayScottMossEvaluator::default();
        let wet_moss = gs.evaluate_microclimate(16, 16, 0.9, 0.85, 0.45, 24, 7);
        let dry_moss = gs.evaluate_microclimate(16, 16, 0.05, 0.1, 0.95, 24, 7);
        let wet_sum: f32 = wet_moss.iter().sum();
        let dry_sum: f32 = dry_moss.iter().sum();
        assert!(wet_sum > dry_sum);

        // Nectar guide & anti-clipping
        let (fl, nectar) = generate_inflorescence_or_fruit(
            Vec3::new(0.0, 0.2, 0.0),
            Vec3::Y,
            10,
            0.35,
            [0.95, 0.4, 0.6],
            0.18,
            [0.0, 0.0, 0.0],
            0.0,
        );
        assert_eq!(fl.vertex_count(), nectar.len());
        assert!(fl.positions.iter().all(|p| p[1] >= 0.18 - 1e-5));
    }

    #[test]
    fn stand_crown_shyness_solver_carves_gaps_under_budget() {
        let mut trees = Vec::with_capacity(256);
        for gx in 0..16 {
            for gz in 0..16 {
                trees.push(StandTreeInput {
                    position: Vec3::new(gx as f32 * 5.0, 0.0, gz as f32 * 5.0),
                    crown_radius_m: 4.5,
                    height_m: 10.0 + ((gx + gz) % 4) as f32 * 1.5,
                    species: TreeSpeciesPreset::UrbanStreetOak,
                });
            }
        }
        // Add an isolated tree far away for comparison
        trees.push(StandTreeInput {
            position: Vec3::new(500.0, 0.0, 500.0),
            crown_radius_m: 4.5,
            height_m: 10.0,
            species: TreeSpeciesPreset::UrbanStreetOak,
        });

        let t0 = Instant::now();
        let envelopes = solve_stand_crown_shyness(&trees, &StandCompetitionConfig::default());
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(envelopes.len(), trees.len());
        // Interior crowded tree must have trimmed sectors & positive starvation; isolated tree stays open.
        let crowded = envelopes[5 * 16 + 5];
        let isolated = envelopes[trees.len() - 1];
        assert!(crowded.reach_at_azimuth(0.0) < 4.5);
        assert!(crowded.light_starvation > 0.1);
        assert!((isolated.reach_at_azimuth(0.0) - 4.5).abs() < 0.02);
        assert_eq!(isolated.light_starvation, 0.0);
        assert!(
            elapsed_ms < 25.0,
            "stand solver too slow even in debug: {elapsed_ms:.3} ms"
        );
    }

    #[test]
    fn biome_flora_table_maps_biomes_water_and_roadside_zones() {
        let env = PlanetEnvelope::earth_temperate();
        let blend = BiomeBlendResult {
            weights: vec![BiomeBlendWeight {
                biome_id: BiomePreset::AlpineForest.id().into(),
                weight: 1.0,
                priority: 25,
            }],
            dominant_biome_id: BiomePreset::AlpineForest.id().into(),
        };

        let road_sel = BiomeFloraTable::resolve(
            &blend,
            WaterZoneKind::DryUpland,
            RoadsideZone::TravelledWay,
            &env,
            1,
        );
        assert_eq!(road_sel.density_multiplier, 0.0);

        let wild_sel = BiomeFloraTable::resolve(
            &blend,
            WaterZoneKind::DryUpland,
            RoadsideZone::Wilderness,
            &env,
            2,
        );
        assert_eq!(wild_sel.species_preset, Some(TreeSpeciesPreset::AlpinePine));

        let rip_sel = BiomeFloraTable::resolve(
            &blend,
            WaterZoneKind::RiparianReeds,
            RoadsideZone::Wilderness,
            &env,
            3,
        );
        assert_eq!(
            rip_sel.species_preset,
            Some(TreeSpeciesPreset::WeepingWillow)
        );
    }

    #[test]
    fn root_buttresses_project_onto_sloped_terrain_with_soil_collars_and_litter() {
        let sloped_terrain = |x: f32, z: f32| -> (f32, Vec3) {
            let h = 5.0 - 0.35 * x + 0.1 * z.sin();
            let n = Vec3::new(0.35, 1.0, -0.1 * z.cos()).normalize();
            (h, n)
        };

        let proj = project_root_buttresses_and_soil_collars(
            Vec2::new(2.0, -1.0),
            0.65,
            6,
            3.2,
            2026,
            sloped_terrain,
        );
        assert_eq!(proj.splines.len(), 6);
        assert!(!proj.soil_collars.is_empty());
        assert!(!proj.litter_mask.is_empty());

        for sp in &proj.splines {
            assert_eq!(sp.control_points.len(), 6);
            // Mid-span root hugs terrain surface closely
            let mid = sp.control_points[3];
            let (ty, _) = sloped_terrain(mid.x, mid.z);
            assert!((mid.y - ty).abs() < 0.35);
            // Distal tip dives underground
            let tip = *sp.control_points.last().unwrap();
            let (tip_ty, _) = sloped_terrain(tip.x, tip.z);
            assert!(tip.y < tip_ty);
        }
    }

    #[test]
    fn mask_driven_moss_responds_to_horizon_ao_moisture_insolation_crevice_and_ny() {
        let gs = GrayScottMossEvaluator::default();
        let shaded_wet_crevice =
            MossMicroclimateMasks::uniform(16 * 16, 0.25, 0.92, 0.15, -0.65, 0.95);
        let sunlit_dry_overhang =
            MossMicroclimateMasks::uniform(16 * 16, 0.95, 0.08, 1.25, 0.45, -0.45);

        let lush = evaluate_mask_driven_moss(&gs, 16, 16, &shaded_wet_crevice, 24, 17);
        let bare = evaluate_mask_driven_moss(&gs, 16, 16, &sunlit_dry_overhang, 24, 17);

        let lush_sum: f32 = lush.iter().sum();
        let bare_sum: f32 = bare.iter().sum();
        assert!(lush_sum > bare_sum * 4.0 + 0.5);
    }

    #[test]
    fn arbor_step_causal_field_reacts_to_moisture_temp_burn_and_char() {
        let palette = crate::causal_field::ResponsePalette::curated_default();
        let env = PlanetEnvelope::earth_temperate();
        let mut arbor = Arbor::from_genome(
            FloraGenome::from_species(TreeSpeciesPreset::AlpinePine),
            &env,
            42,
        );

        let mut cold_snow = WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -4.0);
        cold_snow.set_moisture(0.85);
        let snow_card = palette.get(ResponseCardId::PowderSnow.as_u16()).gpu;
        for _ in 0..10 {
            arbor.step_causal_field(&cold_snow, &snow_card, &env, 0.2);
        }
        assert!(arbor.droop_factor > 0.2);
        assert!(arbor.foliage_health > 0.9);

        // Ignite dry pine needles underneath the tree
        let mut fire_cell = WorldFieldCell32::with_card(ResponseCardId::DryPineNeedles, 520.0);
        fire_cell.set_fuel(0.85);
        fire_cell.set_carbonization(0.65);
        let needle_card = palette.get(ResponseCardId::DryPineNeedles.as_u16()).gpu;
        for _ in 0..15 {
            arbor.step_causal_field(&fire_cell, &needle_card, &env, 0.2);
        }
        assert!(arbor.burn_fraction > 0.3);
        assert!(arbor.char_fraction >= 0.65);
        assert!(arbor.foliage_health < 0.35);
        assert!(arbor.emissive_glow > 0.1);
    }

    #[test]
    fn from_dna_generates_diverse_catalog_categories_and_dense_crown() {
        let tbl = SpeciesDnaTable::embedded();
        let env = PlanetEnvelope::earth_temperate();

        for cat in [
            SpeciesCategory::Tree,
            SpeciesCategory::Shrub,
            SpeciesCategory::Wildflower,
            SpeciesCategory::Grass,
            SpeciesCategory::Crop,
            SpeciesCategory::Fern,
            SpeciesCategory::Nature,
            SpeciesCategory::Scenery,
            SpeciesCategory::Rock,
            SpeciesCategory::Mineral,
        ] {
            let hits = tbl.search(&crate::arbor_catalog::SpeciesQuery {
                category: Some(cat),
                limit: Some(2),
                ..Default::default()
            });
            assert!(!hits.is_empty(), "missing category {cat:?}");
            let view = tbl.view(usize::from(hits[0])).unwrap();
            let out = ArborGenerator::from_dna(&view, &env, 35.0, 170, None, 101);
            assert!(
                out.bark_mesh.triangle_count() > 0,
                "from_dna produced empty bark/mesh for {:?} ({})",
                cat,
                view.common_name
            );
        }

        // Dense crown test across all 12 conifer layouts + pruning + sky AO
        let tree = ArborGenerator::generate(
            &FloraGenome::from_species(TreeSpeciesPreset::AlpinePine),
            &env,
            1.0,
            None,
            77,
        );
        for layout in ConiferBranchletLayout::ALL {
            let dense = generate_dense_crown(
                &tree.skeleton,
                &DenseCrownConfig {
                    is_conifer: true,
                    layout,
                    base_card_size_m: 0.16,
                    terminal_multiplier: 6,
                    voxel_resolution: 24,
                    ..DenseCrownConfig::default()
                },
                77,
            );
            assert!(dense.card_count > 40);
            assert_eq!(dense.open_shoots.len(), dense.card_count);
            assert_eq!(dense.blade_contours.len(), 8);
            assert_eq!(dense.voxel_sky_ao.len(), 24 * 24 * 24);
        }
        let pruned = rational_prune_point(Vec3::new(15.0, 25.0, -15.0), 18.0, 8.0, 8.0);
        assert!(pruned.y < 18.0 && pruned.x < 8.0 && pruned.z > -8.0);
    }
}
