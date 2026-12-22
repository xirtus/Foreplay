// SPDX-License-Identifier: MPL-2.0
//! Photorealistic, Nanite-Ready, Deterministic PCG Botanical Tree Generator
//! (`foreplay-core::pcg_botanical_tree`, `MPL-2.0`, zero `unsafe`).
//!
//! Inspired by Houdini Labs Tree Generator and SpeedTree botanical growth models,
//! built natively in pure Rust for Foreplay's Nanite + GPU wind pipeline:
//! - **5 Botanical Species Presets (`TreeSpeciesPreset`):**
//!   `UrbanStreetOak`, `CoastalPalm`, `AlpinePine`, `WeepingWillow`, `JapaneseMaple`.
//! - **Physically Accurate Multi-Order Branching (`Trunk -> Bough -> Limb -> Twig`):**
//!   da Vinci's Pipe Model ($r_p^\gamma = r_{\text{cont}}^\gamma + \sum r_c^\gamma$,
//!   $\gamma \in [2.0, 2.5]$), root flare with buttress lobes, phototropism,
//!   species-tuned gravitropism, golden-angle (`137.508°`) phyllotaxis, and
//!   crown-envelope + spatial bud-collision pruning.
//! - **Nanite-Ready Dual-Surface Mesh Output (`BotanicalTreeMeshOutput`):**
//!   - Closed/watertight bark tube mesh (`is_open_surface: false`, targeting
//!     `AdaptiveDagBuilder::LockedGroupDag`) built with twist-free parallel-transport
//!     (Bishop) frames, bark-furrow micro-displacement, world-scale tileable UVs
//!     (`u = angle * circumference`, `v = arc_length`), and clean caps.
//!   - Open-surface 3D crossed/cupped canopy leaf-spray cards (`is_open_surface: true`,
//!     targeting `AdaptiveDagBuilder::OpenSurfaceLodChain`) with per-card
//!     `season_hue_shift` tint variation and crown-core ambient occlusion.
//! - **Baked GPU Wind Hierarchy (`TreeWindVertexAttrib`):**
//!   Per-vertex `(branch_pivot_pos, hierarchy_order, stiffness, phase_offset, leaf_flutter)`
//!   aligned with `nanite_sw_raster::GpuSwDeformParams` multi-frequency wind sway.
//! - **LOD, Impostor & Nanite Codec Metadata (`BotanicalTreeStats`):**
//!   Exact triangle/vertex splits, crown AABB/sphere, `nanite_cluster_codec` VRAM
//!   estimates (`Full12B` & `DepthOnly8B`), and bit-exact FNV-1a determinism hash.

use std::f32::consts::{PI, TAU};

use bevy_math::{Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::seed_tree_pcg::SeedTreeRng;

/// Botanical golden angle (`137.507764°` in radians) used for phyllotactic
/// branch and frond azimuth distribution around parent stems.
pub const GOLDEN_ANGLE_RAD: f32 = 2.399_963_1;

/// Minimum lower-trunk clearance in meters required for `UrbanStreetOak`
/// boulevard trees (pedestrian and City Sample traffic envelope).
pub const URBAN_STREET_MIN_CLEARANCE_M: f32 = 2.4;

/// Maximum triangles per Nanite meshlet cluster (mirrors `nanite_cluster_codec`).
const NANITE_MAX_CLUSTER_TRIS: usize = 128;
/// Quantized cluster header size in bytes (mirrors `QuantizedClusterHeader`).
const NANITE_CLUSTER_HEADER_BYTES: usize = 64;

const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;

// ============================================================================
// 1. Species Presets & Botanical Configuration
// ============================================================================

/// Built-in photorealistic botanical tree species presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TreeSpeciesPreset {
    /// City Sample boulevard oak: high crown clearance (`>= 2.4 m`), gnarled
    /// spreading boughs, and dense broadleaf dome canopy.
    UrbanStreetOak,
    /// Curved fibrous ringed trunk, smooth crownshaft, and arching pinnate fronds.
    CoastalPalm,
    /// Conical tiered whorls, downward snow-shedding boughs, and dense needle clusters.
    AlpinePine,
    /// Broad spreading crown with strongly drooping pendulous shoots and trailing foliage.
    WeepingWillow,
    /// Sculptural multi-stem sinuous branching with layered horizontal foliage pads.
    JapaneseMaple,
}

impl TreeSpeciesPreset {
    /// All 5 built-in botanical species presets.
    pub const ALL: [Self; 5] = [
        Self::UrbanStreetOak,
        Self::CoastalPalm,
        Self::AlpinePine,
        Self::WeepingWillow,
        Self::JapaneseMaple,
    ];

    /// Canonical snake_case identifier for this species.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::UrbanStreetOak => "urban_street_oak",
            Self::CoastalPalm => "coastal_palm",
            Self::AlpinePine => "alpine_pine",
            Self::WeepingWillow => "weeping_willow",
            Self::JapaneseMaple => "japanese_maple",
        }
    }

    /// Returns the default botanical growth & meshing configuration for this species.
    #[must_use]
    pub fn default_config(self) -> BotanicalTreeConfig {
        BotanicalTreeConfig::for_species(self)
    }
}

/// Branching hierarchy order (`Trunk -> Bough -> Limb -> Twig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum BranchOrder {
    Trunk = 0,
    Bough = 1,
    Limb = 2,
    Twig = 3,
}

impl BranchOrder {
    /// Numeric hierarchy index (`0..=3`) matching GPU wind hierarchy order.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Returns the next finer child order, or `None` for `Twig`.
    #[must_use]
    pub const fn child_order(self) -> Option<Self> {
        match self {
            Self::Trunk => Some(Self::Bough),
            Self::Bough => Some(Self::Limb),
            Self::Limb => Some(Self::Twig),
            Self::Twig => None,
        }
    }
}

/// Crown envelope shape used for phototropic bud pruning and species silhouette control.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum CrownEnvelope {
    /// Rounded ellipsoid dome centered at `(0, center_y, 0)` with `(radius_xz, half_height_y)`.
    Ellipsoid {
        center_y: f32,
        radius_xz: f32,
        half_height_y: f32,
    },
    /// Conical alpine envelope from `base_y` (`base_radius`) tapering to `apex_y` (`0.0`).
    Cone {
        base_y: f32,
        apex_y: f32,
        base_radius: f32,
    },
    /// Palm apical rosette envelope around the crownshaft.
    PalmRosette {
        crown_y: f32,
        frond_reach: f32,
        drop_below_crown: f32,
    },
}

impl CrownEnvelope {
    /// Returns a signed normalized distance: `<= 0.0` inside envelope, `> 0.0` outside.
    #[must_use]
    pub fn signed_distance_norm(self, p: Vec3) -> f32 {
        let r_xz = (p.x * p.x + p.z * p.z).sqrt();
        match self {
            Self::Ellipsoid {
                center_y,
                radius_xz,
                half_height_y,
            } => {
                let nx = r_xz / radius_xz.max(0.1);
                let ny = (p.y - center_y) / half_height_y.max(0.1);
                (nx * nx + ny * ny).sqrt() - 1.0
            }
            Self::Cone {
                base_y,
                apex_y,
                base_radius,
            } => {
                let span = (apex_y - base_y).max(0.1);
                if p.y < base_y {
                    return (base_y - p.y) / span;
                }
                if p.y > apex_y {
                    return (p.y - apex_y) / span;
                }
                let t = (p.y - base_y) / span;
                let allowed_r = base_radius * (1.0 - t * 0.92);
                (r_xz - allowed_r) / base_radius.max(0.1)
            }
            Self::PalmRosette {
                crown_y,
                frond_reach,
                drop_below_crown,
            } => {
                let dy_down = (crown_y - p.y).max(0.0) / drop_below_crown.max(0.1);
                let dy_up = (p.y - crown_y).max(0.0) / (frond_reach * 0.65).max(0.1);
                let dr = r_xz / frond_reach.max(0.1);
                dr.max(dy_down).max(dy_up) - 1.0
            }
        }
    }
}

/// Seasonal foliage state controlling canopy palette, blossom accents, and winter leaf thinning.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub enum TreeSeasonState {
    #[default]
    Summer,
    SpringBlossom,
    Autumn,
    WinterSnow,
}

impl TreeSeasonState {
    /// All four seasonal states.
    pub const ALL: [Self; 4] = [
        Self::Summer,
        Self::SpringBlossom,
        Self::Autumn,
        Self::WinterSnow,
    ];

    /// Canonical snake_case identifier for this season.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Summer => "summer",
            Self::SpringBlossom => "spring_blossom",
            Self::Autumn => "autumn",
            Self::WinterSnow => "winter_snow",
        }
    }
}

fn default_volumetric_normal_blend() -> f32 {
    0.75
}

fn default_maturity() -> f32 {
    1.0
}

/// Complete parametric specification for deterministic botanical tree generation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BotanicalTreeConfig {
    pub species: TreeSpeciesPreset,
    /// da Vinci Pipe Model exponent $\gamma \in [2.0, 2.5]$.
    pub pipe_exponent: f32,
    /// Target total height of the main trunk/leader in meters.
    pub trunk_height_m: f32,
    /// Minimum radius at twig/frond tips in meters.
    pub tip_radius_m: f32,
    /// Minimum structural radius at trunk base (enforced after Pipe Model pass).
    pub min_trunk_base_radius_m: f32,
    /// Natural internode taper rate per meter of branch length.
    pub internode_taper_per_m: f32,
    /// Height above ground over which trunk root flare blends in (meters).
    pub root_flare_height_m: f32,
    /// Multiplicative flare boost at `y = 0` (e.g. `0.45` = +45% base radius).
    pub root_flare_strength: f32,
    /// Number of radial buttress root lobes at trunk base.
    pub buttress_lobes: u8,
    /// Guaranteed vertical clearance (meters) below which no boughs/limbs/twigs/leaves spawn.
    pub min_crown_clearance_m: f32,
    /// Apical dominance `[0.0, 1.0]` (high = strong central leader, low = spreading/multi-stem).
    pub apical_dominance: f32,
    /// Phototropism strength (attraction toward sky/open crown space per step).
    pub phototropism: f32,
    /// Gravitropism per order `[Trunk, Bough, Limb, Twig]` (`+` = upward, `-` = droop).
    pub gravitropism: [f32; 4],
    /// Random angular gnarliness/crookedness per order (radians per step).
    pub gnarliness: [f32; 4],
    /// Radial tube subdivisions per order `[Trunk, Bough, Limb, Twig]`.
    pub radial_segments: [u8; 4],
    /// Bark furrow micro-displacement depth in meters.
    pub bark_furrow_depth_m: f32,
    /// Bark furrow circumferential frequency (ridges around trunk).
    pub bark_furrow_freq: f32,
    /// Base bark albedo RGB (linear).
    pub bark_color: [f32; 3],
    /// Base foliage albedo RGB (linear).
    pub foliage_color: [f32; 3],
    /// Seasonal hue shift in degrees (`-180.0..=180.0`, e.g. autumn red/gold shift).
    pub season_hue_shift: f32,
    /// Per-card random hue jitter in degrees.
    pub card_hue_jitter_deg: f32,
    /// Leaf-spray card dimensions `(width_m, length_m)`.
    pub leaf_card_size_m: [f32; 2],
    /// Number of leaf-spray clusters spawned per twig tip / frond station.
    pub leaf_clusters_per_twig: u8,
    /// Minimum spatial clearance between non-parent branch nodes (bud-collision pruning).
    pub bud_pruning_radius_m: f32,
    /// Species crown silhouette envelope.
    pub crown_envelope: CrownEnvelope,
    /// Blend factor `[0.0, 1.0]` between each leaf card's geometric normal and the
    /// sphere-projected radial vector from the crown center (`0.75` default).
    #[serde(default = "default_volumetric_normal_blend")]
    pub volumetric_normal_blend: f32,
    /// Seasonal foliage & snow/blossom transition state (`Summer` default).
    #[serde(default)]
    pub season: TreeSeasonState,
    /// Botanical growth maturity `[0.0, 1.0]` (`1.0` = fully mature tree, `0.0` = young seedling).
    #[serde(default = "default_maturity")]
    pub maturity: f32,
}

impl Default for BotanicalTreeConfig {
    fn default() -> Self {
        Self::for_species(TreeSpeciesPreset::UrbanStreetOak)
    }
}

impl BotanicalTreeConfig {
    /// Builds the physically tuned botanical parameters for a [`TreeSpeciesPreset`].
    #[must_use]
    pub fn for_species(species: TreeSpeciesPreset) -> Self {
        match species {
            TreeSpeciesPreset::UrbanStreetOak => Self {
                species,
                pipe_exponent: 2.25,
                trunk_height_m: 8.6,
                tip_radius_m: 0.016,
                min_trunk_base_radius_m: 0.34,
                internode_taper_per_m: 0.045,
                root_flare_height_m: 1.35,
                root_flare_strength: 0.42,
                buttress_lobes: 5,
                min_crown_clearance_m: 2.75,
                apical_dominance: 0.38,
                phototropism: 0.24,
                gravitropism: [0.18, 0.14, 0.06, -0.02],
                gnarliness: [0.05, 0.16, 0.19, 0.14],
                radial_segments: [10, 7, 5, 4],
                bark_furrow_depth_m: 0.016,
                bark_furrow_freq: 11.0,
                bark_color: [0.24, 0.19, 0.14],
                foliage_color: [0.16, 0.34, 0.11],
                season_hue_shift: 0.0,
                card_hue_jitter_deg: 14.0,
                leaf_card_size_m: [0.68, 0.78],
                leaf_clusters_per_twig: 2,
                bud_pruning_radius_m: 0.35,
                crown_envelope: CrownEnvelope::Ellipsoid {
                    center_y: 6.4,
                    radius_xz: 4.9,
                    half_height_y: 3.7,
                },
                volumetric_normal_blend: 0.75,
                season: TreeSeasonState::Summer,
                maturity: 1.0,
            },
            TreeSpeciesPreset::CoastalPalm => Self {
                species,
                pipe_exponent: 2.10,
                trunk_height_m: 9.8,
                tip_radius_m: 0.014,
                min_trunk_base_radius_m: 0.26,
                internode_taper_per_m: 0.018,
                root_flare_height_m: 0.95,
                root_flare_strength: 0.38,
                buttress_lobes: 0,
                min_crown_clearance_m: 6.0,
                apical_dominance: 0.96,
                phototropism: 0.30,
                gravitropism: [0.12, -0.34, -0.20, -0.10],
                gnarliness: [0.035, 0.04, 0.03, 0.02],
                radial_segments: [10, 5, 4, 3],
                bark_furrow_depth_m: 0.012,
                bark_furrow_freq: 6.0,
                bark_color: [0.36, 0.30, 0.23],
                foliage_color: [0.18, 0.42, 0.14],
                season_hue_shift: 0.0,
                card_hue_jitter_deg: 10.0,
                leaf_card_size_m: [0.76, 1.05],
                leaf_clusters_per_twig: 1,
                bud_pruning_radius_m: 0.18,
                crown_envelope: CrownEnvelope::PalmRosette {
                    crown_y: 9.6,
                    frond_reach: 3.6,
                    drop_below_crown: 2.4,
                },
                volumetric_normal_blend: 0.75,
                season: TreeSeasonState::Summer,
                maturity: 1.0,
            },
            TreeSpeciesPreset::AlpinePine => Self {
                species,
                pipe_exponent: 2.20,
                trunk_height_m: 13.5,
                tip_radius_m: 0.012,
                min_trunk_base_radius_m: 0.30,
                internode_taper_per_m: 0.038,
                root_flare_height_m: 1.10,
                root_flare_strength: 0.34,
                buttress_lobes: 4,
                min_crown_clearance_m: 1.8,
                apical_dominance: 0.94,
                phototropism: 0.16,
                gravitropism: [0.25, -0.18, -0.05, 0.14],
                gnarliness: [0.025, 0.08, 0.10, 0.08],
                radial_segments: [10, 6, 4, 3],
                bark_furrow_depth_m: 0.018,
                bark_furrow_freq: 13.0,
                bark_color: [0.26, 0.18, 0.13],
                foliage_color: [0.08, 0.24, 0.12],
                season_hue_shift: 0.0,
                card_hue_jitter_deg: 9.0,
                leaf_card_size_m: [0.54, 0.70],
                leaf_clusters_per_twig: 2,
                bud_pruning_radius_m: 0.26,
                crown_envelope: CrownEnvelope::Cone {
                    base_y: 1.6,
                    apex_y: 14.2,
                    base_radius: 3.5,
                },
                volumetric_normal_blend: 0.75,
                season: TreeSeasonState::Summer,
                maturity: 1.0,
            },
            TreeSpeciesPreset::WeepingWillow => Self {
                species,
                pipe_exponent: 2.30,
                trunk_height_m: 7.4,
                tip_radius_m: 0.010,
                min_trunk_base_radius_m: 0.40,
                internode_taper_per_m: 0.048,
                root_flare_height_m: 1.50,
                root_flare_strength: 0.52,
                buttress_lobes: 6,
                min_crown_clearance_m: 1.9,
                apical_dominance: 0.30,
                phototropism: 0.18,
                gravitropism: [0.14, 0.08, -0.14, -0.62],
                gnarliness: [0.07, 0.15, 0.16, 0.07],
                radial_segments: [10, 7, 5, 3],
                bark_furrow_depth_m: 0.020,
                bark_furrow_freq: 12.0,
                bark_color: [0.25, 0.22, 0.17],
                foliage_color: [0.24, 0.44, 0.16],
                season_hue_shift: 0.0,
                card_hue_jitter_deg: 12.0,
                leaf_card_size_m: [0.46, 0.92],
                leaf_clusters_per_twig: 2,
                bud_pruning_radius_m: 0.28,
                crown_envelope: CrownEnvelope::Ellipsoid {
                    center_y: 5.0,
                    radius_xz: 5.4,
                    half_height_y: 4.3,
                },
                volumetric_normal_blend: 0.75,
                season: TreeSeasonState::Summer,
                maturity: 1.0,
            },
            TreeSpeciesPreset::JapaneseMaple => Self {
                species,
                pipe_exponent: 2.18,
                trunk_height_m: 4.6,
                tip_radius_m: 0.011,
                min_trunk_base_radius_m: 0.16,
                internode_taper_per_m: 0.042,
                root_flare_height_m: 0.65,
                root_flare_strength: 0.36,
                buttress_lobes: 4,
                min_crown_clearance_m: 0.85,
                apical_dominance: 0.22,
                phototropism: 0.12,
                gravitropism: [0.10, 0.02, -0.02, -0.04],
                gnarliness: [0.11, 0.18, 0.16, 0.10],
                radial_segments: [9, 6, 4, 3],
                bark_furrow_depth_m: 0.006,
                bark_furrow_freq: 8.0,
                bark_color: [0.30, 0.26, 0.24],
                foliage_color: [0.58, 0.13, 0.09],
                season_hue_shift: 8.0,
                card_hue_jitter_deg: 18.0,
                leaf_card_size_m: [0.58, 0.56],
                leaf_clusters_per_twig: 2,
                bud_pruning_radius_m: 0.24,
                crown_envelope: CrownEnvelope::Ellipsoid {
                    center_y: 3.1,
                    radius_xz: 3.4,
                    half_height_y: 2.2,
                },
                volumetric_normal_blend: 0.75,
                season: TreeSeasonState::Summer,
                maturity: 1.0,
            },
        }
    }

    /// Returns a copy of this configuration with dimensions and envelopes scaled by `maturity`.
    #[must_use]
    fn with_maturity_scaled(&self) -> Self {
        let m = self.maturity.clamp(0.0, 1.0);
        if (m - 1.0).abs() < 1e-6 {
            return self.clone();
        }
        let height_scale = 0.28 + 0.72 * m;
        let radial_scale = 0.35 + 0.65 * m;
        let card_scale = 0.55 + 0.45 * m;
        let mut scaled = self.clone();
        scaled.maturity = m;
        scaled.trunk_height_m *= height_scale;
        scaled.min_trunk_base_radius_m *= 0.25 + 0.75 * m;
        scaled.root_flare_height_m *= height_scale;
        scaled.min_crown_clearance_m *= height_scale;
        scaled.bud_pruning_radius_m *= 0.45 + 0.55 * m;
        scaled.leaf_card_size_m = [
            self.leaf_card_size_m[0] * card_scale,
            self.leaf_card_size_m[1] * card_scale,
        ];
        if m < 0.45 {
            scaled.leaf_clusters_per_twig = 1;
        }
        scaled.crown_envelope = match self.crown_envelope {
            CrownEnvelope::Ellipsoid {
                center_y,
                radius_xz,
                half_height_y,
            } => CrownEnvelope::Ellipsoid {
                center_y: center_y * height_scale,
                radius_xz: radius_xz * radial_scale,
                half_height_y: half_height_y * height_scale,
            },
            CrownEnvelope::Cone {
                base_y,
                apex_y,
                base_radius,
            } => CrownEnvelope::Cone {
                base_y: base_y * height_scale,
                apex_y: apex_y * height_scale,
                base_radius: base_radius * radial_scale,
            },
            CrownEnvelope::PalmRosette {
                crown_y,
                frond_reach,
                drop_below_crown,
            } => CrownEnvelope::PalmRosette {
                crown_y: crown_y * height_scale,
                frond_reach: frond_reach * radial_scale,
                drop_below_crown: drop_below_crown * height_scale,
            },
        };
        scaled
    }
}

// ============================================================================
// 2. Branching Skeleton Data Structures
// ============================================================================

/// Single node along a botanical branch centerline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkeletonNode {
    pub pos: [f32; 3],
    pub tangent: [f32; 3],
    pub radius: f32,
    pub arc_len: f32,
    /// Indices into `BranchSkeleton::branches` for child branches sprouting from this node.
    pub child_branches: Vec<usize>,
}

/// One continuous branch polyline (`Trunk`, `Bough`, `Limb`, or `Twig`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkeletonBranch {
    pub id: usize,
    pub parent_id: Option<usize>,
    pub parent_node_idx: usize,
    pub order: BranchOrder,
    pub pivot_pos: [f32; 3],
    pub phase_offset: f32,
    pub nodes: Vec<SkeletonNode>,
}

/// Complete multi-order branching skeleton generated prior to meshing.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BranchSkeleton {
    pub branches: Vec<SkeletonBranch>,
    pub pipe_exponent: f32,
}

// ============================================================================
// 3. GPU Wind Hierarchy, Nanite Surfaces & Stats
// ============================================================================

/// Per-vertex baked GPU wind hierarchy attributes aligned with
/// `nanite_sw_raster::GpuSwDeformParams` multi-frequency wind sway.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TreeWindVertexAttrib {
    /// Local-space pivot position of the owning branch (trunk base for order 0).
    pub branch_pivot_pos: [f32; 3],
    /// Branch hierarchy order (`0 = Trunk`, `1 = Bough`, `2 = Limb`, `3 = Twig/Canopy`).
    pub hierarchy_order: u8,
    /// Structural stiffness (`1.0` = rigid trunk base, `0.0` = flexible twig/leaf tip).
    pub stiffness: f32,
    /// Deterministic phase offset in radians `[0, 2*PI)` for out-of-phase sway.
    pub phase_offset: f32,
    /// High-frequency leaf flutter weight (`0.0` for bark, `(0.0, 1.0]` for canopy cards).
    pub leaf_flutter: f32,
}

impl TreeWindVertexAttrib {
    /// Constructs a bark-vertex wind attribute (`leaf_flutter = 0.0`).
    #[must_use]
    pub const fn for_bark(
        branch_pivot_pos: [f32; 3],
        hierarchy_order: u8,
        stiffness: f32,
        phase_offset: f32,
    ) -> Self {
        Self {
            branch_pivot_pos,
            hierarchy_order,
            stiffness,
            phase_offset,
            leaf_flutter: 0.0,
        }
    }

    /// Constructs a canopy/foliage-vertex wind attribute (`hierarchy_order = 3` Twig/Canopy).
    #[must_use]
    pub const fn for_canopy(
        branch_pivot_pos: [f32; 3],
        stiffness: f32,
        phase_offset: f32,
        leaf_flutter: f32,
    ) -> Self {
        Self {
            branch_pivot_pos,
            hierarchy_order: BranchOrder::Twig.as_u8(),
            stiffness,
            phase_offset,
            leaf_flutter,
        }
    }

    /// Evaluates CPU-reference multi-frequency wind displacement matching
    /// `GpuSwDeformParams` (`wind_dir_amp` + `time_freq_phase`).
    #[must_use]
    pub fn evaluate_wind_offset(
        self,
        local_pos: Vec3,
        wind_dir: Vec3,
        wind_amplitude_m: f32,
        time_sec: f32,
        base_freq_rad: f32,
    ) -> Vec3 {
        let dir = wind_dir.normalize_or_zero();
        if dir.length_squared() < 1e-6 || wind_amplitude_m.abs() < 1e-6 {
            return Vec3::ZERO;
        }
        let pivot = Vec3::from_array(self.branch_pivot_pos);
        let lever = (local_pos - pivot).length();
        let flexibility = (1.0 - self.stiffness).clamp(0.0, 1.0);

        // Primary trunk/bough sway
        let primary_wave = (time_sec * base_freq_rad + self.phase_offset).sin();
        let primary = dir * (wind_amplitude_m * flexibility * (0.25 + 0.18 * lever) * primary_wave);

        // Secondary branch harmonic + high-frequency leaf flutter
        let side = dir.cross(Vec3::Y).normalize_or_zero();
        let flutter_wave = (time_sec * base_freq_rad * 4.3 + self.phase_offset * 2.7).sin();
        let flutter = (side * 0.7 + Vec3::Y * 0.3)
            * (wind_amplitude_m * 0.22 * self.leaf_flutter * flutter_wave);

        primary + flutter
    }
}

/// Geometry surface emitted by [`BotanicalTreeGenerator`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BotanicalMeshSurface {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    /// Linear RGBA vertex color (`a` encodes ambient occlusion for canopy/bark).
    pub colors: Vec<[f32; 4]>,
    pub wind_attribs: Vec<TreeWindVertexAttrib>,
    pub indices: Vec<u32>,
    /// `false` for watertight bark (`AdaptiveDagBuilder::LockedGroupDag`);
    /// `true` for open-surface canopy cards (`AdaptiveDagBuilder::OpenSurfaceLodChain`).
    pub is_open_surface: bool,
}

impl BotanicalMeshSurface {
    /// Returns the triangle count (`indices.len() / 3`).
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Returns the vertex count.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }
}

/// LOD, impostor, bounds, and Nanite quantized VRAM statistics for a generated tree.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BotanicalTreeStats {
    pub species: Option<TreeSpeciesPreset>,
    pub seed: u64,
    pub branch_count: usize,
    pub leaf_card_count: usize,
    pub bark_vertex_count: usize,
    pub bark_triangle_count: usize,
    pub canopy_vertex_count: usize,
    pub canopy_triangle_count: usize,
    pub total_vertex_count: usize,
    pub total_triangle_count: usize,
    pub tree_bounds_min: [f32; 3],
    pub tree_bounds_max: [f32; 3],
    pub crown_aabb_min: [f32; 3],
    pub crown_aabb_max: [f32; 3],
    pub crown_sphere_center: [f32; 3],
    pub crown_sphere_radius: f32,
    /// Lowest world-Y coordinate among all non-trunk branches and canopy vertices.
    pub trunk_clearance_m: f32,
    /// Estimated uncompressed mesh size (`48 B/vert + 12 B/tri`).
    pub uncompressed_mesh_bytes: usize,
    /// Estimated `nanite_cluster_codec` VRAM bytes under `Full12B` (`12 B/vert + 3 B/tri + 64 B/cluster`).
    pub estimated_nanite_full12b_bytes: usize,
    /// Estimated `nanite_cluster_codec` VRAM bytes under `DepthOnly8B` (`8 B/vert + 3 B/tri + 64 B/cluster`).
    pub estimated_nanite_depth_only8b_bytes: usize,
    /// Bit-exact FNV-1a 64-bit hash over all generated mesh buffers and wind attributes.
    pub deterministic_hash: u64,
}

/// Complete output of the botanical tree generator: skeleton, dual Nanite surfaces, and stats.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BotanicalTreeMeshOutput {
    pub config: BotanicalTreeConfig,
    pub seed: u64,
    pub skeleton: BranchSkeleton,
    /// Watertight bark mesh (`is_open_surface: false`, for `AdaptiveDagBuilder::LockedGroupDag`).
    pub bark_mesh: BotanicalMeshSurface,
    /// Open-surface canopy leaf-spray cards (`is_open_surface: true`, for `AdaptiveDagBuilder::OpenSurfaceLodChain`).
    pub canopy_mesh: BotanicalMeshSurface,
    pub stats: BotanicalTreeStats,
}

// ============================================================================
// 4. Deterministic Botanical Tree Generator
// ============================================================================

/// Pure-Rust, zero-`unsafe`, deterministic botanical tree generator.
#[derive(Clone, Copy, Debug, Default)]
pub struct BotanicalTreeGenerator;

impl BotanicalTreeGenerator {
    /// Generates a photorealistic botanical tree from a [`TreeSpeciesPreset`] and `seed`.
    #[must_use]
    pub fn generate_preset(species: TreeSpeciesPreset, seed: u64) -> BotanicalTreeMeshOutput {
        let config = BotanicalTreeConfig::for_species(species);
        Self::generate(&config, seed)
    }

    /// Generates a photorealistic botanical tree from a custom [`BotanicalTreeConfig`] and `seed`.
    #[must_use]
    pub fn generate(config: &BotanicalTreeConfig, seed: u64) -> BotanicalTreeMeshOutput {
        let mut rng = SeedTreeRng::from_seed(mix_species_seed(config.species, seed));
        let effective_config = config.with_maturity_scaled();

        // 1. Multi-order botanical branching skeleton
        let mut skeleton = build_skeleton(&effective_config, &mut rng);

        // 2. Bottom-up da Vinci Pipe Model radius computation
        apply_pipe_model_radii(&mut skeleton, &effective_config);

        // 3. Watertight bark tube meshing (Bishop parallel-transport frames + furrows + caps)
        let bark_mesh = build_bark_mesh(&skeleton, &effective_config);

        // 4. Open-surface 3D crossed/cupped canopy leaf-spray cards + crown-core AO
        let (canopy_mesh, leaf_card_count) =
            build_canopy_mesh(&skeleton, &effective_config, &mut rng);

        // 5. LOD, impostor, bounds, Nanite codec VRAM estimates & deterministic hash
        let stats = compute_stats(
            config.species,
            seed,
            &skeleton,
            &bark_mesh,
            &canopy_mesh,
            leaf_card_count,
        );

        BotanicalTreeMeshOutput {
            config: config.clone(),
            seed,
            skeleton,
            bark_mesh,
            canopy_mesh,
            stats,
        }
    }
}

// ============================================================================
// 5. Multi-Order Branching Skeleton Synthesis
// ============================================================================

#[inline]
fn mix_species_seed(species: TreeSpeciesPreset, seed: u64) -> u64 {
    let tag = (species as u64)
        .wrapping_add(1)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    seed ^ tag ^ 0xB07A_41CA_72EE_0001
}

struct BudSpatialGrid {
    cell_size: f32,
    inv_cell_size: f32,
    /// 3D hashed grid cells storing `(pos, branch_id)` for O(1) bud-collision pruning.
    cells: std::collections::HashMap<(i32, i32, i32), Vec<(Vec3, usize)>>,
}

impl BudSpatialGrid {
    fn new(cell_size: f32) -> Self {
        let cell_size = cell_size.max(0.05);
        Self {
            cell_size,
            inv_cell_size: 1.0 / cell_size,
            cells: std::collections::HashMap::with_capacity(256),
        }
    }

    #[inline]
    fn cell_coord(&self, pos: Vec3) -> (i32, i32, i32) {
        (
            (pos.x * self.inv_cell_size).floor() as i32,
            (pos.y * self.inv_cell_size).floor() as i32,
            (pos.z * self.inv_cell_size).floor() as i32,
        )
    }

    fn insert(&mut self, pos: Vec3, branch_id: usize) {
        let coord = self.cell_coord(pos);
        self.cells.entry(coord).or_default().push((pos, branch_id));
    }

    fn collides(&self, pos: Vec3, ignore_branch_a: usize, ignore_branch_b: Option<usize>) -> bool {
        let (cx, cy, cz) = self.cell_coord(pos);
        let r_sq = self.cell_size * self.cell_size;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = self.cells.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &(p, bid) in bucket {
                            if bid == ignore_branch_a || ignore_branch_b == Some(bid) {
                                continue;
                            }
                            if p.distance_squared(pos) < r_sq {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }
}

fn build_skeleton(config: &BotanicalTreeConfig, rng: &mut SeedTreeRng) -> BranchSkeleton {
    let mut skeleton = BranchSkeleton {
        branches: Vec::with_capacity(96),
        pipe_exponent: config.pipe_exponent.clamp(2.0, 2.5),
    };
    let mut bud_grid = BudSpatialGrid::new(config.bud_pruning_radius_m);

    match config.species {
        TreeSpeciesPreset::CoastalPalm => {
            build_coastal_palm_skeleton(config, rng, &mut skeleton);
        }
        TreeSpeciesPreset::AlpinePine => {
            build_alpine_pine_skeleton(config, rng, &mut skeleton, &mut bud_grid);
        }
        TreeSpeciesPreset::JapaneseMaple => {
            build_japanese_maple_skeleton(config, rng, &mut skeleton, &mut bud_grid);
        }
        TreeSpeciesPreset::UrbanStreetOak | TreeSpeciesPreset::WeepingWillow => {
            build_broadleaf_skeleton(config, rng, &mut skeleton, &mut bud_grid);
        }
    }

    skeleton
}

/// Helper to grow a single branch polyline with phototropism, gravitropism, gnarliness,
/// crown-envelope steering, and optional clearance floor.
#[allow(clippy::too_many_arguments)]
fn grow_branch_polyline(
    branch_id: usize,
    parent_id: Option<usize>,
    parent_node_idx: usize,
    order: BranchOrder,
    start_pos: Vec3,
    initial_dir: Vec3,
    total_length: f32,
    steps: usize,
    config: &BotanicalTreeConfig,
    rng: &mut SeedTreeRng,
    bud_grid: &mut BudSpatialGrid,
    enforce_clearance: bool,
) -> SkeletonBranch {
    let steps = steps.max(2);
    let step_len = total_length / steps as f32;
    let order_idx = order.as_u8() as usize;
    let grav = config.gravitropism[order_idx];
    let gnarl = config.gnarliness[order_idx];

    let mut nodes = Vec::with_capacity(steps + 1);
    let mut pos = start_pos;
    let mut dir = initial_dir.normalize_or_zero();
    if dir.length_squared() < 1e-6 {
        dir = Vec3::Y;
    }

    nodes.push(SkeletonNode {
        pos: pos.to_array(),
        tangent: dir.to_array(),
        radius: config.tip_radius_m,
        arc_len: 0.0,
        child_branches: Vec::new(),
    });
    bud_grid.insert(pos, branch_id);

    let mut arc_len = 0.0_f32;
    for step in 1..=steps {
        let t = step as f32 / steps as f32;

        // Phototropism: pull gently toward sky and open radial space
        let outward_xz = Vec3::new(pos.x, 0.0, pos.z).normalize_or_zero();
        let photo_target = (Vec3::Y * 0.72 + outward_xz * 0.28).normalize_or_zero();
        let photo_scale = match order {
            BranchOrder::Trunk => config.phototropism * 0.45,
            BranchOrder::Bough => config.phototropism * 0.35,
            BranchOrder::Limb => config.phototropism * 0.28,
            BranchOrder::Twig => {
                if config.species == TreeSpeciesPreset::WeepingWillow {
                    0.02
                } else {
                    config.phototropism * 0.22
                }
            }
        };

        // Gravitropism (stronger toward branch tips for realistic cantilever droop)
        let grav_vec = Vec3::Y * (grav * (0.45 + 0.85 * t));

        // Deterministic organic gnarliness jitter
        let jitter = Vec3::new(
            rng.range_f32(-gnarl, gnarl),
            rng.range_f32(-gnarl * 0.6, gnarl * 0.6),
            rng.range_f32(-gnarl, gnarl),
        );

        let mut next_dir =
            (dir + photo_target * photo_scale + grav_vec + jitter).normalize_or_zero();
        if next_dir.length_squared() < 1e-6 {
            next_dir = dir;
        }

        // Crown envelope steering for non-trunk branches
        let mut candidate_pos = pos + next_dir * step_len;
        if order != BranchOrder::Trunk {
            let env_sd = config.crown_envelope.signed_distance_norm(candidate_pos);
            if env_sd > 0.05 {
                // Softly steer inward or prune outer bud
                let inward = (-Vec3::new(pos.x, 0.0, pos.z)).normalize_or_zero();
                next_dir = (next_dir * 0.65 + inward * 0.35).normalize_or_zero();
                candidate_pos = pos + next_dir * step_len;
                if env_sd > 0.28 && step >= 2 {
                    break;
                }
            }
        }

        // Enforce urban street / crown clearance floor on non-trunk branches,
        // and keep pendulous shoots (e.g. WeepingWillow) from clipping below ground.
        if order != BranchOrder::Trunk {
            let floor_y = if enforce_clearance {
                config.min_crown_clearance_m
            } else {
                0.25
            };
            if candidate_pos.y < floor_y {
                if enforce_clearance {
                    next_dir.y = next_dir.y.max(0.18);
                    next_dir = next_dir.normalize_or_zero();
                    candidate_pos = pos + next_dir * step_len;
                    if candidate_pos.y < floor_y {
                        candidate_pos.y = floor_y;
                        next_dir = (candidate_pos - pos).normalize_or_zero();
                    }
                } else {
                    break;
                }
            }
        }

        // Bud collision pruning (avoid colliding limbs)
        if order != BranchOrder::Trunk
            && step >= 2
            && bud_grid.collides(candidate_pos, branch_id, parent_id)
        {
            // Try steering slightly upward/outward once before pruning
            let escape_dir = (next_dir + Vec3::Y * 0.35 + outward_xz * 0.25).normalize_or_zero();
            let escaped_pos = pos + escape_dir * step_len;
            if bud_grid.collides(escaped_pos, branch_id, parent_id) {
                break;
            }
            next_dir = escape_dir;
            candidate_pos = escaped_pos;
        }

        let seg_len = (candidate_pos - pos).length();
        if seg_len < 1e-4 {
            break;
        }
        arc_len += seg_len;
        pos = candidate_pos;
        dir = next_dir;

        nodes.push(SkeletonNode {
            pos: pos.to_array(),
            tangent: dir.to_array(),
            radius: config.tip_radius_m,
            arc_len,
            child_branches: Vec::new(),
        });
        bud_grid.insert(pos, branch_id);
    }

    // Recompute smooth central-difference tangents along the polyline
    recompute_polyline_tangents(&mut nodes);

    SkeletonBranch {
        id: branch_id,
        parent_id,
        parent_node_idx,
        order,
        pivot_pos: start_pos.to_array(),
        phase_offset: rng.range_f32(0.0, TAU),
        nodes,
    }
}

fn recompute_polyline_tangents(nodes: &mut [SkeletonNode]) {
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
        let norm = t.normalize_or_zero();
        if norm.length_squared() > 1e-6 {
            nodes[i].tangent = norm.to_array();
        }
    }
}

/// Builds a branching broadleaf tree (`UrbanStreetOak` or `WeepingWillow`).
fn build_broadleaf_skeleton(
    config: &BotanicalTreeConfig,
    rng: &mut SeedTreeRng,
    skeleton: &mut BranchSkeleton,
    bud_grid: &mut BudSpatialGrid,
) {
    let is_willow = config.species == TreeSpeciesPreset::WeepingWillow;
    let enforce_clearance = config.species == TreeSpeciesPreset::UrbanStreetOak;
    let trunk_len = config.trunk_height_m * rng.range_f32(0.93, 1.07);
    let lean_x = rng.range_f32(-0.04, 0.04);
    let lean_z = rng.range_f32(-0.04, 0.04);
    let trunk_dir = Vec3::new(lean_x, 1.0, lean_z).normalize();

    let trunk = grow_branch_polyline(
        0,
        None,
        0,
        BranchOrder::Trunk,
        Vec3::ZERO,
        trunk_dir,
        trunk_len,
        10,
        config,
        rng,
        bud_grid,
        enforce_clearance,
    );
    skeleton.branches.push(trunk);

    // Spawn primary boughs above `min_crown_clearance_m` using golden-angle phyllotaxis
    let m = config.maturity.clamp(0.0, 1.0);
    let len_scale = 0.28 + 0.72 * m;
    let base_boughs: usize = if is_willow { 6 } else { 7 };
    let bough_count: usize = if (m - 1.0).abs() < 1e-6 {
        base_boughs
    } else {
        ((base_boughs as f32) * (0.45 + 0.55 * m)).round().max(3.0) as usize
    };
    let base_azimuth = rng.range_f32(0.0, TAU);
    let mut bough_ids = Vec::with_capacity(bough_count);

    for i in 0..bough_count {
        let trunk_nodes_len = skeleton.branches[0].nodes.len();
        // Find valid attachment nodes above clearance
        let min_node = skeleton.branches[0]
            .nodes
            .iter()
            .position(|nd| nd.pos[1] >= config.min_crown_clearance_m + 0.15)
            .unwrap_or(trunk_nodes_len / 2);
        let max_node = trunk_nodes_len.saturating_sub(1).max(min_node);
        let frac = if bough_count > 1 {
            i as f32 / (bough_count - 1) as f32
        } else {
            0.5
        };
        let node_idx = (min_node as f32 + frac * (max_node - min_node) as f32).round() as usize;
        let node_idx = node_idx.clamp(min_node, max_node);

        let attach_pos = Vec3::from_array(skeleton.branches[0].nodes[node_idx].pos);
        let az = base_azimuth + (i as f32) * GOLDEN_ANGLE_RAD + rng.range_f32(-0.14, 0.14);
        let elev = if is_willow {
            rng.range_f32(0.45, 0.85)
        } else {
            rng.range_f32(0.48, 0.92)
        };
        let bough_dir =
            Vec3::new(az.cos() * elev.cos(), elev.sin(), az.sin() * elev.cos()).normalize();
        let bough_len = if is_willow {
            rng.range_f32(3.4, 4.6) * (1.0 - 0.25 * frac) * len_scale
        } else {
            rng.range_f32(3.2, 4.4) * (1.0 - 0.28 * frac) * len_scale
        };

        let bid = skeleton.branches.len();
        let bough = grow_branch_polyline(
            bid,
            Some(0),
            node_idx,
            BranchOrder::Bough,
            attach_pos,
            bough_dir,
            bough_len,
            6,
            config,
            rng,
            bud_grid,
            enforce_clearance,
        );
        skeleton.branches[0].nodes[node_idx]
            .child_branches
            .push(bid);
        skeleton.branches.push(bough);
        bough_ids.push(bid);
    }

    // Spawn secondary limbs from each bough
    let mut limb_ids = Vec::with_capacity(bough_ids.len() * 3);
    for (b_idx, &bid) in bough_ids.iter().enumerate() {
        let num_nodes = skeleton.branches[bid].nodes.len();
        if num_nodes < 3 {
            continue;
        }
        let limbs_per_bough: usize = if m < 0.20 {
            1
        } else if m < 0.60 {
            2
        } else {
            3
        };
        for k in 0..limbs_per_bough {
            let frac = 0.35 + 0.60 * (k as f32 / (limbs_per_bough.max(1) as f32));
            let node_idx = ((num_nodes - 1) as f32 * frac).round() as usize;
            let node_idx = node_idx.clamp(1, num_nodes - 1);

            let attach_pos = Vec3::from_array(skeleton.branches[bid].nodes[node_idx].pos);
            let parent_tan = Vec3::from_array(skeleton.branches[bid].nodes[node_idx].tangent);
            let az = base_azimuth
                + ((b_idx * 5 + k) as f32) * GOLDEN_ANGLE_RAD
                + rng.range_f32(-0.2, 0.2);
            let radial = Vec3::new(az.cos(), 0.0, az.sin());
            let limb_dir = (parent_tan * 0.55 + radial * 0.55 + Vec3::Y * 0.28).normalize();
            let limb_len = rng.range_f32(1.6, 2.5) * len_scale;

            let lid = skeleton.branches.len();
            let limb = grow_branch_polyline(
                lid,
                Some(bid),
                node_idx,
                BranchOrder::Limb,
                attach_pos,
                limb_dir,
                limb_len,
                4,
                config,
                rng,
                bud_grid,
                enforce_clearance,
            );
            skeleton.branches[bid].nodes[node_idx]
                .child_branches
                .push(lid);
            skeleton.branches.push(limb);
            limb_ids.push(lid);
        }
    }

    // Spawn terminal twigs (long pendulous shoots for WeepingWillow, upward sprays for Oak)
    for (l_idx, &lid) in limb_ids.iter().enumerate() {
        let num_nodes = skeleton.branches[lid].nodes.len();
        if num_nodes < 2 {
            continue;
        }
        let twigs_per_limb: usize = if m < 0.30 {
            0
        } else if m < 0.65 {
            1
        } else if is_willow {
            3
        } else {
            2
        };
        for k in 0..twigs_per_limb {
            let node_idx = if k + 1 == twigs_per_limb {
                num_nodes - 1
            } else {
                (num_nodes / 2).clamp(1, num_nodes - 1)
            };
            let attach_pos = Vec3::from_array(skeleton.branches[lid].nodes[node_idx].pos);
            let parent_tan = Vec3::from_array(skeleton.branches[lid].nodes[node_idx].tangent);
            let az = base_azimuth + ((l_idx * 7 + k) as f32) * GOLDEN_ANGLE_RAD;
            let radial = Vec3::new(az.cos(), 0.0, az.sin());

            let (twig_dir, twig_len, twig_steps) = if is_willow {
                // Pendulous weeping curtains arching out and plunging downward
                let d = (radial * 0.45 + Vec3::Y * -0.82).normalize();
                (d, rng.range_f32(2.2, 3.4) * len_scale, 5)
            } else {
                let d = (parent_tan * 0.5 + radial * 0.45 + Vec3::Y * 0.40).normalize();
                (d, rng.range_f32(0.85, 1.35) * len_scale, 3)
            };

            let tid = skeleton.branches.len();
            let twig = grow_branch_polyline(
                tid,
                Some(lid),
                node_idx,
                BranchOrder::Twig,
                attach_pos,
                twig_dir,
                twig_len,
                twig_steps,
                config,
                rng,
                bud_grid,
                enforce_clearance,
            );
            skeleton.branches[lid].nodes[node_idx]
                .child_branches
                .push(tid);
            skeleton.branches.push(twig);
        }
    }
}

/// Builds a `CoastalPalm`: curved fibrous trunk + crownshaft + arching pinnate frond rachises.
fn build_coastal_palm_skeleton(
    config: &BotanicalTreeConfig,
    rng: &mut SeedTreeRng,
    skeleton: &mut BranchSkeleton,
) {
    let trunk_height = config.trunk_height_m * rng.range_f32(0.92, 1.08);
    let curve_az = rng.range_f32(0.0, TAU);
    let curve_dir = Vec3::new(curve_az.cos(), 0.0, curve_az.sin());
    let curve_amount = rng.range_f32(0.9, 1.85);
    let steps = 14usize;

    let mut nodes = Vec::with_capacity(steps + 1);
    let mut arc_len = 0.0_f32;
    let mut prev = Vec3::ZERO;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        // Classic coastal S-curve: leans outward then phototropically curves back skyward
        let lateral = curve_amount * (t * PI * 0.82).sin() * (0.45 + 0.55 * t);
        let pos = Vec3::new(
            curve_dir.x * lateral,
            trunk_height * t,
            curve_dir.z * lateral,
        );
        if i > 0 {
            arc_len += (pos - prev).length();
        }
        prev = pos;
        nodes.push(SkeletonNode {
            pos: pos.to_array(),
            tangent: Vec3::Y.to_array(),
            radius: config.tip_radius_m,
            arc_len,
            child_branches: Vec::new(),
        });
    }
    recompute_polyline_tangents(&mut nodes);

    skeleton.branches.push(SkeletonBranch {
        id: 0,
        parent_id: None,
        parent_node_idx: 0,
        order: BranchOrder::Trunk,
        pivot_pos: [0.0, 0.0, 0.0],
        phase_offset: rng.range_f32(0.0, TAU),
        nodes,
    });

    // Attach arching pinnate fronds in golden-angle phyllotaxis at the crownshaft
    let m = config.maturity.clamp(0.0, 1.0);
    let len_scale = 0.28 + 0.72 * m;
    let crown_node_idx = skeleton.branches[0].nodes.len() - 1;
    let crown_pos = Vec3::from_array(skeleton.branches[0].nodes[crown_node_idx].pos);
    let frond_count = if (m - 1.0).abs() < 1e-6 {
        13usize
    } else {
        ((13.0 * (0.45 + 0.55 * m)).round() as usize).max(5)
    };
    let base_az = rng.range_f32(0.0, TAU);

    for i in 0..frond_count {
        let tier = i as f32 / (frond_count - 1) as f32; // 0 = lower older fronds, 1 = upper young fronds
        let az = base_az + (i as f32) * GOLDEN_ANGLE_RAD + rng.range_f32(-0.08, 0.08);
        let radial = Vec3::new(az.cos(), 0.0, az.sin());
        let frond_len = rng.range_f32(2.7, 3.5) * (1.05 - 0.18 * tier) * len_scale;
        let initial_up = 0.25 + 0.65 * tier;
        let droop_strength = 0.72 - 0.36 * tier;

        let frond_steps = 7usize;
        let mut fnodes = Vec::with_capacity(frond_steps + 1);
        let mut pos = crown_pos + Vec3::Y * (-0.18 + 0.24 * tier);
        let mut dir = (radial + Vec3::Y * initial_up).normalize();
        let step_len = frond_len / frond_steps as f32;
        let mut f_arc = 0.0_f32;

        fnodes.push(SkeletonNode {
            pos: pos.to_array(),
            tangent: dir.to_array(),
            radius: config.tip_radius_m,
            arc_len: 0.0,
            child_branches: Vec::new(),
        });

        for s in 1..=frond_steps {
            let st = s as f32 / frond_steps as f32;
            dir = (dir + Vec3::Y * (-droop_strength * (0.25 + st * 0.75))).normalize();
            pos += dir * step_len;
            f_arc += step_len;
            fnodes.push(SkeletonNode {
                pos: pos.to_array(),
                tangent: dir.to_array(),
                radius: config.tip_radius_m,
                arc_len: f_arc,
                child_branches: Vec::new(),
            });
        }
        recompute_polyline_tangents(&mut fnodes);

        let fid = skeleton.branches.len();
        skeleton.branches[0].nodes[crown_node_idx]
            .child_branches
            .push(fid);
        skeleton.branches.push(SkeletonBranch {
            id: fid,
            parent_id: Some(0),
            parent_node_idx: crown_node_idx,
            order: BranchOrder::Bough,
            pivot_pos: crown_pos.to_array(),
            phase_offset: rng.range_f32(0.0, TAU),
            nodes: fnodes,
        });
    }
}

/// Builds an `AlpinePine`: straight apical leader + tiered conical whorls + snow-shedding boughs.
fn build_alpine_pine_skeleton(
    config: &BotanicalTreeConfig,
    rng: &mut SeedTreeRng,
    skeleton: &mut BranchSkeleton,
    bud_grid: &mut BudSpatialGrid,
) {
    let trunk_len = config.trunk_height_m * rng.range_f32(0.94, 1.06);
    let trunk = grow_branch_polyline(
        0,
        None,
        0,
        BranchOrder::Trunk,
        Vec3::ZERO,
        Vec3::new(rng.range_f32(-0.02, 0.02), 1.0, rng.range_f32(-0.02, 0.02)).normalize(),
        trunk_len,
        14,
        config,
        rng,
        bud_grid,
        false,
    );
    skeleton.branches.push(trunk);

    let m = config.maturity.clamp(0.0, 1.0);
    let len_scale = 0.28 + 0.72 * m;
    let trunk_nodes = skeleton.branches[0].nodes.len();
    let base_az = rng.range_f32(0.0, TAU);
    let mut bough_ids = Vec::new();

    // Create tiered whorls from ~20% trunk height up to the apex
    for node_idx in 3..trunk_nodes.saturating_sub(1) {
        let tier_t = (node_idx as f32) / ((trunk_nodes - 1) as f32);
        let whorl_count = if m < 0.35 {
            2usize
        } else if m < 0.70 {
            3usize
        } else if tier_t < 0.7 {
            4usize
        } else {
            3usize
        };
        let attach_pos = Vec3::from_array(skeleton.branches[0].nodes[node_idx].pos);
        let cone_radius = 3.2 * (1.0 - tier_t * 0.85).max(0.18) * len_scale;

        for w in 0..whorl_count {
            let az = base_az
                + (node_idx as f32) * GOLDEN_ANGLE_RAD
                + (w as f32) * (TAU / whorl_count as f32)
                + rng.range_f32(-0.18, 0.18);
            let radial = Vec3::new(az.cos(), 0.0, az.sin());
            // Snow-shedding downward angle on lower whorls, slightly flatter near top
            let droop = -0.26 * (1.0 - tier_t) + 0.08 * tier_t;
            let bough_dir = (radial + Vec3::Y * droop).normalize();
            let bough_len = cone_radius * rng.range_f32(0.85, 1.12);

            let bid = skeleton.branches.len();
            let bough = grow_branch_polyline(
                bid,
                Some(0),
                node_idx,
                BranchOrder::Bough,
                attach_pos,
                bough_dir,
                bough_len,
                4,
                config,
                rng,
                bud_grid,
                false,
            );
            skeleton.branches[0].nodes[node_idx]
                .child_branches
                .push(bid);
            skeleton.branches.push(bough);
            bough_ids.push(bid);
        }
    }

    // Lateral needle-bearing limbs/twigs off each whorl bough
    if m >= 0.30 {
        for (b_idx, &bid) in bough_ids.iter().enumerate() {
            let n = skeleton.branches[bid].nodes.len();
            if n < 3 {
                continue;
            }
            for side in [-1.0_f32, 1.0_f32] {
                let node_idx = (n / 2).clamp(1, n - 1);
                let attach_pos = Vec3::from_array(skeleton.branches[bid].nodes[node_idx].pos);
                let tan = Vec3::from_array(skeleton.branches[bid].nodes[node_idx].tangent);
                let lateral = tan.cross(Vec3::Y).normalize_or_zero() * side;
                let twig_dir = (tan * 0.65 + lateral * 0.55 + Vec3::Y * 0.14).normalize();
                let twig_len = rng.range_f32(0.55, 0.95) * len_scale;

                let tid = skeleton.branches.len();
                let twig = grow_branch_polyline(
                    tid,
                    Some(bid),
                    node_idx,
                    BranchOrder::Twig,
                    attach_pos,
                    twig_dir,
                    twig_len,
                    2,
                    config,
                    rng,
                    bud_grid,
                    false,
                );
                skeleton.branches[bid].nodes[node_idx]
                    .child_branches
                    .push(tid);
                skeleton.branches.push(twig);
                let _ = b_idx;
            }
        }
    }
}

/// Builds a `JapaneseMaple`: low-forking sculptural multi-stem boughs + horizontal foliage pads.
fn build_japanese_maple_skeleton(
    config: &BotanicalTreeConfig,
    rng: &mut SeedTreeRng,
    skeleton: &mut BranchSkeleton,
    bud_grid: &mut BudSpatialGrid,
) {
    // Short sculptural lower trunk splitting into 4 sinuous primary stems
    let lower_trunk = grow_branch_polyline(
        0,
        None,
        0,
        BranchOrder::Trunk,
        Vec3::ZERO,
        Vec3::new(rng.range_f32(-0.08, 0.08), 1.0, rng.range_f32(-0.08, 0.08)).normalize(),
        config.trunk_height_m * 0.36,
        5,
        config,
        rng,
        bud_grid,
        false,
    );
    skeleton.branches.push(lower_trunk);

    let m = config.maturity.clamp(0.0, 1.0);
    let len_scale = 0.28 + 0.72 * m;
    let base_az = rng.range_f32(0.0, TAU);
    let stem_count = if m < 0.35 {
        2usize
    } else if m < 0.70 {
        3usize
    } else {
        4usize
    };
    let trunk_last = skeleton.branches[0].nodes.len() - 1;
    let mut bough_ids = Vec::with_capacity(stem_count);

    for i in 0..stem_count {
        let node_idx = if i == 0 {
            (trunk_last.saturating_sub(1)).max(1)
        } else {
            trunk_last
        };
        let attach_pos = Vec3::from_array(skeleton.branches[0].nodes[node_idx].pos);
        let az = base_az + (i as f32) * GOLDEN_ANGLE_RAD + rng.range_f32(-0.15, 0.15);
        let elev = rng.range_f32(0.42, 0.76);
        let dir = Vec3::new(az.cos() * elev.cos(), elev.sin(), az.sin() * elev.cos()).normalize();
        let len = rng.range_f32(2.3, 3.1) * len_scale;

        let bid = skeleton.branches.len();
        let bough = grow_branch_polyline(
            bid,
            Some(0),
            node_idx,
            BranchOrder::Bough,
            attach_pos,
            dir,
            len,
            6,
            config,
            rng,
            bud_grid,
            false,
        );
        skeleton.branches[0].nodes[node_idx]
            .child_branches
            .push(bid);
        skeleton.branches.push(bough);
        bough_ids.push(bid);
    }

    // Horizontal tiered limbs + delicate horizontal pad twigs
    let mut limb_ids = Vec::new();
    for (bi, &bid) in bough_ids.iter().enumerate() {
        let n = skeleton.branches[bid].nodes.len();
        if n < 3 {
            continue;
        }
        let limbs_per_bough = if m < 0.25 {
            1usize
        } else if m < 0.65 {
            2usize
        } else {
            3usize
        };
        for k in 0..limbs_per_bough {
            let node_idx = (1 + k * (n - 2) / 2).clamp(1, n - 1);
            let attach_pos = Vec3::from_array(skeleton.branches[bid].nodes[node_idx].pos);
            let az = base_az + ((bi * 5 + k) as f32) * GOLDEN_ANGLE_RAD;
            let radial = Vec3::new(az.cos(), 0.0, az.sin());
            let dir = (radial * 0.92 + Vec3::Y * rng.range_f32(0.05, 0.25)).normalize();

            let lid = skeleton.branches.len();
            let limb = grow_branch_polyline(
                lid,
                Some(bid),
                node_idx,
                BranchOrder::Limb,
                attach_pos,
                dir,
                rng.range_f32(1.1, 1.75) * len_scale,
                4,
                config,
                rng,
                bud_grid,
                false,
            );
            skeleton.branches[bid].nodes[node_idx]
                .child_branches
                .push(lid);
            skeleton.branches.push(limb);
            limb_ids.push(lid);
        }
    }

    let twigs_per_limb = if m < 0.30 {
        0usize
    } else if m < 0.65 {
        1usize
    } else {
        2usize
    };
    if twigs_per_limb > 0 {
        for (li, &lid) in limb_ids.iter().enumerate() {
            let n = skeleton.branches[lid].nodes.len();
            if n < 2 {
                continue;
            }
            for k in 0..twigs_per_limb {
                let node_idx = if k == 0 { (n / 2).max(1) } else { n - 1 };
                let attach_pos = Vec3::from_array(skeleton.branches[lid].nodes[node_idx].pos);
                let az = base_az + ((li * 3 + k) as f32) * GOLDEN_ANGLE_RAD;
                let dir = (Vec3::new(az.cos(), rng.range_f32(-0.04, 0.14), az.sin())).normalize();

                let tid = skeleton.branches.len();
                let twig = grow_branch_polyline(
                    tid,
                    Some(lid),
                    node_idx,
                    BranchOrder::Twig,
                    attach_pos,
                    dir,
                    rng.range_f32(0.55, 0.95) * len_scale,
                    3,
                    config,
                    rng,
                    bud_grid,
                    false,
                );
                skeleton.branches[lid].nodes[node_idx]
                    .child_branches
                    .push(tid);
                skeleton.branches.push(twig);
            }
        }
    }
}

// ============================================================================
// 6. da Vinci's Pipe Model (Bottom-Up Area-Preserving Radius Pass)
// ============================================================================

/// Computes physically accurate branch radii bottom-up using da Vinci's Pipe Model:
/// $r_{\text{parent}}^\gamma = r_{\text{cont}}^\gamma + \sum r_{\text{child}}^\gamma$.
fn apply_pipe_model_radii(skeleton: &mut BranchSkeleton, config: &BotanicalTreeConfig) {
    let gamma = skeleton.pipe_exponent.clamp(2.0, 2.5);
    let inv_gamma = 1.0 / gamma;

    // Branches are always appended after their parents, so reverse order is a valid
    // bottom-up topological order!
    let branch_count = skeleton.branches.len();
    for b_idx in (0..branch_count).rev() {
        let node_count = skeleton.branches[b_idx].nodes.len();
        if node_count == 0 {
            continue;
        }

        // Tip radius
        let mut r_above = config.tip_radius_m;
        skeleton.branches[b_idx].nodes[node_count - 1].radius = r_above;

        for n_idx in (0..node_count).rev() {
            // Natural internode taper from child node (n_idx + 1) down to n_idx
            let r_cont = if n_idx + 1 < node_count {
                let seg_len = (skeleton.branches[b_idx].nodes[n_idx + 1].arc_len
                    - skeleton.branches[b_idx].nodes[n_idx].arc_len)
                    .max(0.0);
                r_above * (1.0 + config.internode_taper_per_m * seg_len)
            } else {
                r_above
            };

            // Accumulate r_child^gamma for all children sprouting from this node
            let mut sum_pow = r_cont.powf(gamma);
            let children_len = skeleton.branches[b_idx].nodes[n_idx].child_branches.len();
            for c_i in 0..children_len {
                let child_id = skeleton.branches[b_idx].nodes[n_idx].child_branches[c_i];
                if let Some(child_first) = skeleton.branches[child_id].nodes.first() {
                    sum_pow += child_first.radius.powf(gamma);
                }
            }

            let mut r_node = sum_pow.powf(inv_gamma);

            // For trunk, ensure structural minimum radius tapers smoothly to base
            if b_idx == 0 {
                let total_arc = skeleton.branches[0]
                    .nodes
                    .last()
                    .map_or(1.0, |nd| nd.arc_len)
                    .max(0.1);
                let frac_from_top =
                    1.0 - (skeleton.branches[0].nodes[n_idx].arc_len / total_arc).clamp(0.0, 1.0);
                let structural_min =
                    config.min_trunk_base_radius_m * (0.28 + 0.72 * frac_from_top.powf(1.15));
                r_node = r_node.max(structural_min);
            }

            // Guarantee non-decreasing radius toward base
            r_node = r_node.max(r_above);
            skeleton.branches[b_idx].nodes[n_idx].radius = r_node;
            r_above = r_node;
        }
    }
}

// ============================================================================
// 7. Watertight Bark Tube Mesh (Bishop Parallel-Transport Frames + Furrows)
// ============================================================================

/// Generates a closed, watertight bark mesh (`is_open_surface: false`) using
/// twist-free Bishop parallel-transport frames, bark furrows, root flare buttresses,
/// world-scale tileable UVs (`u = angle * circumference`, `v = arc_length`), and clean caps.
fn build_bark_mesh(
    skeleton: &BranchSkeleton,
    config: &BotanicalTreeConfig,
) -> BotanicalMeshSurface {
    let mut mesh = BotanicalMeshSurface {
        is_open_surface: false,
        ..Default::default()
    };

    let trunk_height = skeleton
        .branches
        .first()
        .and_then(|b| b.nodes.last())
        .map_or(config.trunk_height_m, |nd| nd.pos[1])
        .max(1.0);

    for branch in &skeleton.branches {
        let n_nodes = branch.nodes.len();
        if n_nodes < 2 {
            continue;
        }

        let order_idx = branch.order.as_u8() as usize;
        let sides = (config.radial_segments[order_idx] as usize).max(3);
        let ring_stride = sides + 1; // Duplicate seam vertex for clean tileable UVs

        // Initialize Bishop (parallel-transport) frame at node 0
        let t0 = Vec3::from_array(branch.nodes[0].tangent).normalize_or_zero();
        let t0 = if t0.length_squared() > 1e-6 {
            t0
        } else {
            Vec3::Y
        };
        let ref_axis = if t0.y.abs() < 0.92 { Vec3::Y } else { Vec3::X };
        let mut normal_frame = t0.cross(ref_axis).normalize();
        let mut prev_tangent = t0;

        let base_vert_start = mesh.positions.len() as u32;
        let is_trunk = branch.order == BranchOrder::Trunk;

        for (i, node) in branch.nodes.iter().enumerate() {
            let center = Vec3::from_array(node.pos);
            let tangent = Vec3::from_array(node.tangent).normalize_or_zero();
            let tangent = if tangent.length_squared() > 1e-6 {
                tangent
            } else {
                prev_tangent
            };

            // Parallel-transport the frame with minimal rotation (zero twist!)
            if i > 0 {
                let dot = prev_tangent.dot(tangent).clamp(-1.0, 1.0);
                if dot < -0.999 {
                    normal_frame = -normal_frame;
                } else {
                    let q = Quat::from_rotation_arc(prev_tangent, tangent);
                    normal_frame = (q * normal_frame).normalize();
                }
                // Re-orthonormalize against tangent
                normal_frame =
                    (normal_frame - tangent * normal_frame.dot(tangent)).normalize_or_zero();
                if normal_frame.length_squared() < 1e-6 {
                    let alt = if tangent.y.abs() < 0.92 {
                        Vec3::Y
                    } else {
                        Vec3::X
                    };
                    normal_frame = tangent.cross(alt).normalize();
                }
                prev_tangent = tangent;
            }
            let binormal_frame = tangent.cross(normal_frame).normalize();

            let base_radius = node.radius.max(0.004);
            let circumference = TAU * base_radius;

            // Root flare factor (only on trunk near ground)
            let flare_t = if is_trunk && config.root_flare_height_m > 1e-3 {
                (1.0 - (center.y / config.root_flare_height_m).clamp(0.0, 1.0)).powf(2.4)
            } else {
                0.0
            };

            // Wind stiffness: rigid at trunk base, progressively more flexible along hierarchy
            let height_norm = (center.y / trunk_height).clamp(0.0, 1.0);
            let branch_progress = i as f32 / (n_nodes - 1) as f32;
            let stiffness = match branch.order {
                BranchOrder::Trunk => (1.0 - 0.35 * height_norm * height_norm).clamp(0.55, 1.0),
                BranchOrder::Bough => (0.68 - 0.28 * branch_progress).clamp(0.32, 0.72),
                BranchOrder::Limb => (0.44 - 0.22 * branch_progress).clamp(0.18, 0.48),
                BranchOrder::Twig => (0.24 - 0.16 * branch_progress).clamp(0.05, 0.28),
            };

            // Taper furrow depth to zero at very tip to keep tip cap clean
            let tip_taper = if i + 1 == n_nodes { 0.0 } else { 1.0 };

            for s in 0..=sides {
                let s_wrapped = s % sides;
                let angle = (s_wrapped as f32 / sides as f32) * TAU;
                let cos_a = angle.cos();
                let sin_a = angle.sin();
                let radial_dir = (normal_frame * cos_a + binormal_frame * sin_a).normalize();

                // Root flare + buttress lobes
                let buttress = if flare_t > 0.0 && config.buttress_lobes > 0 {
                    let lobe = (angle * config.buttress_lobes as f32 + branch.phase_offset).cos();
                    1.0 + config.root_flare_strength * flare_t * (0.65 + 0.35 * lobe)
                } else {
                    1.0 + config.root_flare_strength * flare_t
                };

                // Bark furrow micro-displacement
                let furrow = if config.species == TreeSpeciesPreset::CoastalPalm && is_trunk {
                    // Annular palm leaf-scar rings along trunk
                    (node.arc_len * 18.0).sin() * config.bark_furrow_depth_m * 0.75 * tip_taper
                } else {
                    let ridge = (angle * config.bark_furrow_freq + node.arc_len * 2.4).sin() * 0.65
                        + (angle * (config.bark_furrow_freq * 2.1) - node.arc_len * 4.7).cos()
                            * 0.35;
                    ridge
                        * config.bark_furrow_depth_m
                        * (base_radius / 0.22).clamp(0.15, 1.2)
                        * tip_taper
                };

                let final_radius = (base_radius * buttress + furrow).max(0.0025);
                let vpos = center + radial_dir * final_radius;

                // World-scale tileable UVs: u = angle_frac * circumference (meters), v = arc_length (meters)
                let u = (s as f32 / sides as f32) * circumference;
                let v = node.arc_len;

                // Subtle crevice darkening in bark furrows
                let crevice_ao = (0.86 + 0.14 * (furrow / config.bark_furrow_depth_m.max(1e-4)))
                    .clamp(0.65, 1.0);
                let bc = config.bark_color;

                mesh.positions.push(vpos.to_array());
                mesh.normals.push(radial_dir.to_array()); // Refined from actual face normals below
                mesh.uvs.push([u, v]);
                mesh.colors.push([
                    bc[0] * crevice_ao,
                    bc[1] * crevice_ao,
                    bc[2] * crevice_ao,
                    crevice_ao,
                ]);
                mesh.wind_attribs.push(TreeWindVertexAttrib {
                    branch_pivot_pos: branch.pivot_pos,
                    hierarchy_order: branch.order.as_u8(),
                    stiffness,
                    phase_offset: branch.phase_offset,
                    leaf_flutter: 0.0,
                });
            }
        }

        // Stitch tube quads between consecutive rings (outward CCW winding)
        let tri_start = mesh.indices.len();
        for i in 0..(n_nodes - 1) {
            let r0 = base_vert_start + (i * ring_stride) as u32;
            let r1 = base_vert_start + ((i + 1) * ring_stride) as u32;
            for s in 0..sides as u32 {
                let a = r0 + s;
                let b = r0 + s + 1;
                let c = r1 + s;
                let d = r1 + s + 1;
                // Outward-facing CCW when looking from outside the tube
                mesh.indices.extend_from_slice(&[a, b, d, a, d, c]);
            }
        }

        // Clean watertight base cap (pointing along -t0)
        let base_center_idx = mesh.positions.len() as u32;
        let base_node = &branch.nodes[0];
        let bc = config.bark_color;
        mesh.positions.push(base_node.pos);
        mesh.normals.push((-t0).to_array());
        mesh.uvs.push([0.0, 0.0]);
        mesh.colors
            .push([bc[0] * 0.75, bc[1] * 0.75, bc[2] * 0.75, 0.75]);
        mesh.wind_attribs
            .push(mesh.wind_attribs[base_vert_start as usize]);
        for s in 0..sides as u32 {
            let a = base_vert_start + s;
            let b = base_vert_start + s + 1;
            mesh.indices.extend_from_slice(&[base_center_idx, b, a]);
        }

        // Clean watertight tip cap (pointing along +last_tangent)
        let tip_ring_start = base_vert_start + ((n_nodes - 1) * ring_stride) as u32;
        let tip_node = &branch.nodes[n_nodes - 1];
        let tip_tan = Vec3::from_array(tip_node.tangent).normalize_or_zero();
        let tip_tan = if tip_tan.length_squared() > 1e-6 {
            tip_tan
        } else {
            Vec3::Y
        };
        let tip_apex_pos =
            Vec3::from_array(tip_node.pos) + tip_tan * (tip_node.radius * 0.5).max(0.004);
        let tip_center_idx = mesh.positions.len() as u32;
        mesh.positions.push(tip_apex_pos.to_array());
        mesh.normals.push(tip_tan.to_array());
        mesh.uvs.push([0.0, tip_node.arc_len]);
        mesh.colors.push([bc[0], bc[1], bc[2], 1.0]);
        mesh.wind_attribs
            .push(mesh.wind_attribs[tip_ring_start as usize]);
        for s in 0..sides as u32 {
            let a = tip_ring_start + s;
            let b = tip_ring_start + s + 1;
            mesh.indices.extend_from_slice(&[tip_center_idx, a, b]);
        }

        // Smooth area-weighted normals over this branch's tube vertices (preserve cap center normals)
        recompute_smooth_tube_normals(
            &mesh.positions,
            &mesh.indices[tri_start..],
            base_vert_start as usize,
            base_center_idx as usize,
            &mut mesh.normals,
        );
    }

    mesh
}

fn recompute_smooth_tube_normals(
    positions: &[[f32; 3]],
    indices: &[u32],
    vert_start: usize,
    vert_end: usize,
    normals: &mut [[f32; 3]],
) {
    let count = vert_end.saturating_sub(vert_start);
    if count == 0 {
        return;
    }
    let mut accum = vec![Vec3::ZERO; count];

    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);
        let face_n = (p1 - p0).cross(p2 - p0);
        if face_n.length_squared() < 1e-12 {
            continue;
        }
        for idx in [i0, i1, i2] {
            if idx >= vert_start && idx < vert_end {
                accum[idx - vert_start] += face_n;
            }
        }
    }

    for (local_i, sum) in accum.into_iter().enumerate() {
        let n = sum.normalize_or_zero();
        if n.length_squared() > 1e-6 {
            normals[vert_start + local_i] = n.to_array();
        }
    }
}

// ============================================================================
// 8. Open-Surface 3D Crossed/Cupped Canopy Leaf-Spray Cards + Crown Core AO
// ============================================================================

/// Generates open-surface 3D crossed/cupped canopy leaf-spray cards (`is_open_surface: true`)
/// with per-card `season_hue_shift` tint variation and crown-core ambient occlusion.
fn build_canopy_mesh(
    skeleton: &BranchSkeleton,
    config: &BotanicalTreeConfig,
    rng: &mut SeedTreeRng,
) -> (BotanicalMeshSurface, usize) {
    let mut mesh = BotanicalMeshSurface {
        is_open_surface: true,
        ..Default::default()
    };

    // Collect canopy spawn anchors `(pos, dir, pivot_pos, phase, scale)`
    let mut anchors: Vec<(Vec3, Vec3, [f32; 3], f32, f32)> = Vec::new();

    if config.species == TreeSpeciesPreset::CoastalPalm {
        // Spawn pinnate leaflet sprays along every arching frond rachis
        for branch in skeleton.branches.iter().skip(1) {
            let n = branch.nodes.len();
            for (i, node) in branch.nodes.iter().enumerate().skip(1) {
                let t = i as f32 / (n.saturating_sub(1).max(1)) as f32;
                let pos = Vec3::from_array(node.pos);
                let tan = Vec3::from_array(node.tangent).normalize_or_zero();
                let scale = (1.15 - 0.55 * (t - 0.35).abs()).clamp(0.45, 1.15);
                anchors.push((pos, tan, branch.pivot_pos, branch.phase_offset, scale));
            }
        }
    } else {
        for branch in &skeleton.branches {
            let is_leaf_carrier = match config.species {
                TreeSpeciesPreset::AlpinePine => {
                    branch.order == BranchOrder::Twig || branch.order == BranchOrder::Bough
                }
                _ => branch.order == BranchOrder::Twig || branch.order == BranchOrder::Limb,
            };
            if !is_leaf_carrier || branch.nodes.len() < 2 {
                continue;
            }

            let n = branch.nodes.len();
            let start_node = if branch.order == BranchOrder::Twig {
                1
            } else {
                n - 1
            };

            for (i, node) in branch.nodes.iter().enumerate().skip(start_node) {
                let pos = Vec3::from_array(node.pos);
                let tan = Vec3::from_array(node.tangent).normalize_or_zero();
                let count = if branch.order == BranchOrder::Twig {
                    config.leaf_clusters_per_twig.max(1) as usize
                } else {
                    1
                };
                for c in 0..count {
                    let jitter_offset = if c == 0 {
                        Vec3::ZERO
                    } else {
                        Vec3::new(
                            rng.range_f32(-0.22, 0.22),
                            rng.range_f32(-0.12, 0.18),
                            rng.range_f32(-0.22, 0.22),
                        )
                    };
                    let mut anchor_pos = pos + jitter_offset;
                    if config.species == TreeSpeciesPreset::UrbanStreetOak {
                        let min_y =
                            config.min_crown_clearance_m + config.leaf_card_size_m[1] * 0.55;
                        anchor_pos.y = anchor_pos.y.max(min_y);
                    }
                    let scale = rng.range_f32(0.82, 1.22);
                    anchors.push((
                        anchor_pos,
                        tan,
                        branch.pivot_pos,
                        branch.phase_offset + (i as f32) * 0.37 + (c as f32) * 1.13,
                        scale,
                    ));
                }
            }
        }
    }

    // Compute crown centroid & radius for crown-core ambient occlusion
    let (crown_center, crown_radius) = compute_anchor_sphere(&anchors);

    let mut card_count = 0usize;
    let [card_w, card_l] = config.leaf_card_size_m;
    let normal_blend = config.volumetric_normal_blend.clamp(0.0, 1.0);

    for (anchor_idx, (anchor_pos, dir, pivot_pos, phase, scale)) in anchors.into_iter().enumerate()
    {
        // Orient spray outward from crown core blended with twig direction
        let outward = (anchor_pos - crown_center).normalize_or_zero();
        let mut forward = if config.species == TreeSpeciesPreset::WeepingWillow {
            (dir * 0.8 + Vec3::NEG_Y * 0.4 + outward * 0.15).normalize_or_zero()
        } else if config.species == TreeSpeciesPreset::JapaneseMaple {
            // Horizontal foliage pads
            (Vec3::new(outward.x, 0.18, outward.z) * 0.7 + dir * 0.3).normalize_or_zero()
        } else {
            (dir * 0.55 + outward * 0.45).normalize_or_zero()
        };
        if forward.length_squared() < 1e-6 {
            forward = Vec3::Y;
        }

        let hue_deg = config.season_hue_shift
            + rng.range_f32(-config.card_hue_jitter_deg, config.card_hue_jitter_deg);
        let value_jitter = rng.range_f32(0.88, 1.12);
        let base_rgb = shift_hue_rgb(config.foliage_color, hue_deg, value_jitter);

        let Some((card_rgb, season_scale)) = apply_seasonal_card_style(
            config.species,
            config.season,
            base_rgb,
            rng,
            anchor_idx == 0,
        ) else {
            continue;
        };

        // Emit 2 crossed, gently cupped 3D leaf-spray cards per anchor (zero flat-billboard pop)
        let roll_base = rng.range_f32(0.0, PI);
        for cross_idx in 0..2usize {
            let roll = roll_base + (cross_idx as f32) * (PI * 0.48);
            emit_cupped_leaf_card(
                &mut mesh,
                anchor_pos,
                forward,
                roll,
                card_w * scale * season_scale,
                card_l * scale * season_scale,
                card_rgb,
                crown_center,
                crown_radius,
                normal_blend,
                pivot_pos,
                phase + (cross_idx as f32) * 0.61,
                config.species == TreeSpeciesPreset::UrbanStreetOak,
                config.min_crown_clearance_m,
            );
            card_count += 1;
        }
    }

    (mesh, card_count)
}

/// Applies dynamic seasonal tinting, blossom accents, and winter deciduous thinning.
/// Returns `None` if the anchor is thinned out in `WinterSnow`.
fn apply_seasonal_card_style(
    species: TreeSpeciesPreset,
    season: TreeSeasonState,
    base_rgb: [f32; 3],
    rng: &mut SeedTreeRng,
    is_first: bool,
) -> Option<([f32; 3], f32)> {
    let lerp_rgb = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
        [
            (a[0] + (b[0] - a[0]) * t).clamp(0.01, 1.0),
            (a[1] + (b[1] - a[1]) * t).clamp(0.01, 1.0),
            (a[2] + (b[2] - a[2]) * t).clamp(0.01, 1.0),
        ]
    };

    match season {
        TreeSeasonState::Summer => Some((base_rgb, 1.0)),
        TreeSeasonState::SpringBlossom => {
            let p = rng.next_f32();
            match species {
                TreeSpeciesPreset::JapaneseMaple if p < 0.42 => {
                    let blossom = lerp_rgb([0.92, 0.56, 0.66], [0.98, 0.86, 0.90], rng.next_f32());
                    Some((blossom, 0.90))
                }
                TreeSpeciesPreset::UrbanStreetOak if p < 0.32 => {
                    let blossom = lerp_rgb([0.96, 0.92, 0.86], [0.95, 0.75, 0.80], rng.next_f32());
                    Some((blossom, 0.90))
                }
                _ => Some((shift_hue_rgb(base_rgb, -6.0, 1.10), 0.92)),
            }
        }
        TreeSeasonState::Autumn => match species {
            TreeSpeciesPreset::CoastalPalm | TreeSpeciesPreset::AlpinePine => {
                Some((shift_hue_rgb(base_rgb, 6.0, 0.93), 1.0))
            }
            TreeSpeciesPreset::JapaneseMaple => {
                let t = rng.next_f32();
                let palette = if t < 0.55 {
                    lerp_rgb([0.74, 0.10, 0.07], [0.88, 0.24, 0.09], rng.next_f32())
                } else {
                    lerp_rgb([0.85, 0.42, 0.08], [0.90, 0.62, 0.12], rng.next_f32())
                };
                Some((palette, 0.94))
            }
            TreeSpeciesPreset::UrbanStreetOak | TreeSpeciesPreset::WeepingWillow => {
                let t = rng.next_f32();
                let palette = if t < 0.40 {
                    lerp_rgb([0.82, 0.52, 0.10], [0.90, 0.66, 0.14], rng.next_f32())
                } else if t < 0.75 {
                    lerp_rgb([0.78, 0.30, 0.08], [0.84, 0.42, 0.10], rng.next_f32())
                } else {
                    lerp_rgb([0.66, 0.13, 0.08], [0.76, 0.20, 0.10], rng.next_f32())
                };
                Some((palette, 0.94))
            }
        },
        TreeSeasonState::WinterSnow => {
            let frost = [0.90, 0.94, 0.98];
            match species {
                TreeSpeciesPreset::AlpinePine => {
                    let snow_mix = rng.range_f32(0.55, 0.85);
                    Some((lerp_rgb(base_rgb, frost, snow_mix), 1.02))
                }
                TreeSpeciesPreset::CoastalPalm => Some((lerp_rgb(base_rgb, frost, 0.35), 0.95)),
                TreeSpeciesPreset::UrbanStreetOak
                | TreeSpeciesPreset::WeepingWillow
                | TreeSpeciesPreset::JapaneseMaple => {
                    if !is_first && rng.next_f32() > 0.28 {
                        return None;
                    }
                    let withered = lerp_rgb(base_rgb, [0.38, 0.30, 0.22], 0.65);
                    let frosted = lerp_rgb(withered, frost, rng.range_f32(0.58, 0.82));
                    Some((frosted, 0.68))
                }
            }
        }
    }
}

/// Emits a single 3D cupped leaf-spray card (6 vertices, 4 triangles) with
/// outward botanical normal shading and crown-core ambient occlusion.
#[allow(clippy::too_many_arguments)]
fn emit_cupped_leaf_card(
    mesh: &mut BotanicalMeshSurface,
    origin: Vec3,
    forward: Vec3,
    roll_rad: f32,
    width: f32,
    length: f32,
    rgb: [f32; 3],
    crown_center: Vec3,
    crown_radius: f32,
    volumetric_normal_blend: f32,
    pivot_pos: [f32; 3],
    phase_offset: f32,
    enforce_clearance: bool,
    clearance_y: f32,
) {
    let ref_up = if forward.y.abs() < 0.92 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let right0 = forward.cross(ref_up).normalize();
    let up0 = right0.cross(forward).normalize();
    let (sr, cr) = roll_rad.sin_cos();
    let right = (right0 * cr + up0 * sr).normalize();
    let up = (up0 * cr - right0 * sr).normalize();

    let hw = width * 0.5;
    let cup_lift = width * 0.14;
    let tip_droop = length * 0.08;

    // 6-vertex cupped diamond/leaf-spray silhouette:
    // 0: base-left, 1: base-spine, 2: base-right
    // 3: tip-left,  4: tip-spine,  5: tip-right
    let local_pts = [
        (-right * hw + up * cup_lift, [0.0, 0.0], 0.35_f32),
        (Vec3::ZERO, [0.5, 0.0], 0.25_f32),
        (right * hw + up * cup_lift, [1.0, 0.0], 0.35_f32),
        (
            forward * length - right * (hw * 0.78) + up * (cup_lift - tip_droop),
            [0.0, 1.0],
            0.95_f32,
        ),
        (
            forward * (length * 1.08) - up * tip_droop,
            [0.5, 1.0],
            1.0_f32,
        ),
        (
            forward * length + right * (hw * 0.78) + up * (cup_lift - tip_droop),
            [1.0, 1.0],
            0.95_f32,
        ),
    ];

    let base_idx = mesh.positions.len() as u32;
    for (offset, uv, flutter) in local_pts {
        let mut world_pos = origin + offset;
        let min_y = if enforce_clearance { clearance_y } else { 0.12 };
        if world_pos.y < min_y {
            world_pos.y = min_y + 0.02;
        }

        // Sphere-projected volumetric canopy normal: blend card geometric normal with
        // radial vector from crown center: normalize(lerp(card_normal, radial, blend))
        let outward_crown = (world_pos - crown_center).normalize_or_zero();
        let normal = if outward_crown.length_squared() > 1e-6 {
            let blended_n = up
                .lerp(outward_crown, volumetric_normal_blend)
                .normalize_or_zero();
            if blended_n.length_squared() > 1e-6 {
                blended_n
            } else {
                outward_crown
            }
        } else {
            up
        };

        // Crown-core ambient occlusion: darker inside crown core, bright on sunlit outer shell
        let dist_norm =
            ((world_pos - crown_center).length() / crown_radius.max(0.25)).clamp(0.0, 1.0);
        let smooth_radial = dist_norm * dist_norm * (3.0 - 2.0 * dist_norm);
        let sky_factor = (0.5 + 0.5 * normal.y).clamp(0.0, 1.0);
        let ao = (0.26 + 0.74 * smooth_radial) * (0.78 + 0.22 * sky_factor);
        let ao = ao.clamp(0.20, 1.0);

        mesh.positions.push(world_pos.to_array());
        mesh.normals.push(normal.to_array());
        mesh.uvs.push(uv);
        mesh.colors
            .push([rgb[0] * ao, rgb[1] * ao, rgb[2] * ao, ao]);
        mesh.wind_attribs.push(TreeWindVertexAttrib {
            branch_pivot_pos: pivot_pos,
            hierarchy_order: BranchOrder::Twig.as_u8(),
            stiffness: 0.08 * (1.0 - flutter * 0.5),
            phase_offset,
            leaf_flutter: flutter,
        });
    }

    // 4 triangles forming the left and right cupped wings
    mesh.indices.extend_from_slice(&[
        base_idx,
        base_idx + 1,
        base_idx + 4,
        base_idx,
        base_idx + 4,
        base_idx + 3,
        base_idx + 1,
        base_idx + 2,
        base_idx + 5,
        base_idx + 1,
        base_idx + 5,
        base_idx + 4,
    ]);
}

fn compute_anchor_sphere(anchors: &[(Vec3, Vec3, [f32; 3], f32, f32)]) -> (Vec3, f32) {
    if anchors.is_empty() {
        return (Vec3::new(0.0, 4.0, 0.0), 2.0);
    }
    let mut sum = Vec3::ZERO;
    for &(p, _, _, _, _) in anchors {
        sum += p;
    }
    let center = sum / anchors.len() as f32;
    let mut max_r_sq = 0.25_f32;
    for &(p, _, _, _, _) in anchors {
        max_r_sq = max_r_sq.max(p.distance_squared(center));
    }
    (center, max_r_sq.sqrt())
}

/// Applies Rodrigues hue rotation in RGB space + value multiplier, clamped to `[0.0, 1.0]`.
fn shift_hue_rgb(rgb: [f32; 3], degrees: f32, value_scale: f32) -> [f32; 3] {
    let rad = degrees.to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    let k = Vec3::splat(1.0 / 3.0_f32.sqrt());
    let c = Vec3::from_array(rgb);
    let rotated = c * cos_a + k.cross(c) * sin_a + k * (k.dot(c) * (1.0 - cos_a));
    [
        (rotated.x * value_scale).clamp(0.01, 1.0),
        (rotated.y * value_scale).clamp(0.01, 1.0),
        (rotated.z * value_scale).clamp(0.01, 1.0),
    ]
}

// ============================================================================
// 9. LOD, Impostor, Nanite Codec VRAM Estimates & Determinism Hash
// ============================================================================

fn compute_stats(
    species: TreeSpeciesPreset,
    seed: u64,
    skeleton: &BranchSkeleton,
    bark: &BotanicalMeshSurface,
    canopy: &BotanicalMeshSurface,
    leaf_card_count: usize,
) -> BotanicalTreeStats {
    let bark_verts = bark.vertex_count();
    let bark_tris = bark.triangle_count();
    let canopy_verts = canopy.vertex_count();
    let canopy_tris = canopy.triangle_count();
    let total_verts = bark_verts + canopy_verts;
    let total_tris = bark_tris + canopy_tris;

    let (tree_min, tree_max) = compute_aabb_pair(&bark.positions, &canopy.positions);
    let (crown_min, crown_max) = compute_aabb(&canopy.positions);
    let crown_center = [
        0.5 * (crown_min[0] + crown_max[0]),
        0.5 * (crown_min[1] + crown_max[1]),
        0.5 * (crown_min[2] + crown_max[2]),
    ];
    let crown_sphere_radius = canopy
        .positions
        .iter()
        .map(|p| Vec3::from_array(*p).distance(Vec3::from_array(crown_center)))
        .fold(0.0_f32, f32::max);

    // Lowest Y across all non-trunk branch nodes and canopy vertices
    let mut trunk_clearance_m = f32::INFINITY;
    for branch in &skeleton.branches {
        if branch.order != BranchOrder::Trunk {
            for node in &branch.nodes {
                trunk_clearance_m = trunk_clearance_m.min(node.pos[1]);
            }
        }
    }
    for p in &canopy.positions {
        trunk_clearance_m = trunk_clearance_m.min(p[1]);
    }
    if !trunk_clearance_m.is_finite() {
        trunk_clearance_m = 0.0;
    }

    // Nanite cluster codec VRAM estimates (`Full12B` & `DepthOnly8B`)
    let clusters = total_tris.div_ceil(NANITE_MAX_CLUSTER_TRIS).max(1);
    let header_bytes = clusters * NANITE_CLUSTER_HEADER_BYTES;
    let index_bytes = (total_tris * 3).next_multiple_of(4);
    let estimated_nanite_full12b_bytes = header_bytes + total_verts * 12 + index_bytes;
    let estimated_nanite_depth_only8b_bytes = header_bytes + total_verts * 8 + index_bytes;
    let uncompressed_mesh_bytes = total_verts * 48 + total_tris * 12;

    let deterministic_hash = hash_tree_output(bark, canopy);

    BotanicalTreeStats {
        species: Some(species),
        seed,
        branch_count: skeleton.branches.len(),
        leaf_card_count,
        bark_vertex_count: bark_verts,
        bark_triangle_count: bark_tris,
        canopy_vertex_count: canopy_verts,
        canopy_triangle_count: canopy_tris,
        total_vertex_count: total_verts,
        total_triangle_count: total_tris,
        tree_bounds_min: tree_min,
        tree_bounds_max: tree_max,
        crown_aabb_min: crown_min,
        crown_aabb_max: crown_max,
        crown_sphere_center: crown_center,
        crown_sphere_radius,
        trunk_clearance_m,
        uncompressed_mesh_bytes,
        estimated_nanite_full12b_bytes,
        estimated_nanite_depth_only8b_bytes,
        deterministic_hash,
    }
}

fn compute_aabb(positions: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    if positions.is_empty() {
        return ([0.0; 3], [0.0; 3]);
    }
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in positions {
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    (mn, mx)
}

fn compute_aabb_pair(a: &[[f32; 3]], b: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in a.iter().chain(b.iter()) {
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    if !mn[0].is_finite() {
        return ([0.0; 3], [0.0; 3]);
    }
    (mn, mx)
}

#[inline]
fn fnv1a_mix(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(FNV1A_64_PRIME);
    }
    h
}

fn hash_surface(mut h: u64, s: &BotanicalMeshSurface) -> u64 {
    h = fnv1a_mix(h, &[u8::from(s.is_open_surface)]);
    for p in &s.positions {
        for v in p {
            h = fnv1a_mix(h, &v.to_bits().to_le_bytes());
        }
    }
    for n in &s.normals {
        for v in n {
            h = fnv1a_mix(h, &v.to_bits().to_le_bytes());
        }
    }
    for uv in &s.uvs {
        for v in uv {
            h = fnv1a_mix(h, &v.to_bits().to_le_bytes());
        }
    }
    for c in &s.colors {
        for v in c {
            h = fnv1a_mix(h, &v.to_bits().to_le_bytes());
        }
    }
    for w in &s.wind_attribs {
        for v in w.branch_pivot_pos {
            h = fnv1a_mix(h, &v.to_bits().to_le_bytes());
        }
        h = fnv1a_mix(h, &[w.hierarchy_order]);
        h = fnv1a_mix(h, &w.stiffness.to_bits().to_le_bytes());
        h = fnv1a_mix(h, &w.phase_offset.to_bits().to_le_bytes());
        h = fnv1a_mix(h, &w.leaf_flutter.to_bits().to_le_bytes());
    }
    for idx in &s.indices {
        h = fnv1a_mix(h, &idx.to_le_bytes());
    }
    h
}

fn hash_tree_output(bark: &BotanicalMeshSurface, canopy: &BotanicalMeshSurface) -> u64 {
    let mut h = FNV1A_64_OFFSET_BASIS;
    h = fnv1a_mix(h, b"FP_BOTANICAL_TREE_V1");
    h = hash_surface(h, bark);
    hash_surface(h, canopy)
}

// ============================================================================
// 10. Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn assert_surface_valid(surface: &BotanicalMeshSurface, label: &str) {
        let vcount = surface.vertex_count();
        assert!(vcount > 0, "{label}: expected non-empty vertices");
        assert_eq!(
            surface.normals.len(),
            vcount,
            "{label}: normals len mismatch"
        );
        assert_eq!(surface.uvs.len(), vcount, "{label}: uvs len mismatch");
        assert_eq!(surface.colors.len(), vcount, "{label}: colors len mismatch");
        assert_eq!(
            surface.wind_attribs.len(),
            vcount,
            "{label}: wind_attribs len mismatch"
        );
        assert!(
            !surface.indices.is_empty() && surface.indices.len().is_multiple_of(3),
            "{label}: indices must be non-empty multiple of 3"
        );

        for (i, p) in surface.positions.iter().enumerate() {
            assert!(
                p.iter().all(|x| x.is_finite()),
                "{label}: non-finite position at vert {i}: {p:?}"
            );
        }
        for (i, n) in surface.normals.iter().enumerate() {
            assert!(
                n.iter().all(|x| x.is_finite()),
                "{label}: non-finite normal at vert {i}: {n:?}"
            );
            let len = Vec3::from_array(*n).length();
            assert!(
                (len - 1.0).abs() < 1e-3,
                "{label}: non-unit normal at vert {i}: len={len}"
            );
        }
        for (i, uv) in surface.uvs.iter().enumerate() {
            assert!(
                uv.iter().all(|x| x.is_finite()),
                "{label}: non-finite uv at vert {i}: {uv:?}"
            );
        }
        for (i, c) in surface.colors.iter().enumerate() {
            assert!(
                c.iter().all(|x| x.is_finite() && *x >= 0.0 && *x <= 1.001),
                "{label}: invalid color at vert {i}: {c:?}"
            );
        }
        for (i, w) in surface.wind_attribs.iter().enumerate() {
            assert!(
                w.branch_pivot_pos.iter().all(|x| x.is_finite())
                    && w.stiffness.is_finite()
                    && w.phase_offset.is_finite()
                    && w.leaf_flutter.is_finite(),
                "{label}: non-finite wind attrib at vert {i}: {w:?}"
            );
            assert!(
                (0.0..=1.0).contains(&w.stiffness),
                "{label}: stiffness out of range at vert {i}: {}",
                w.stiffness
            );
            assert!(
                (0.0..=1.0).contains(&w.leaf_flutter),
                "{label}: leaf_flutter out of range at vert {i}: {}",
                w.leaf_flutter
            );
        }

        // Verify every triangle has valid indices and strictly positive area
        for (t_i, tri) in surface.indices.chunks_exact(3).enumerate() {
            let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            assert!(
                i0 < vcount && i1 < vcount && i2 < vcount,
                "{label}: triangle {t_i} index out of bounds"
            );
            let p0 = Vec3::from_array(surface.positions[i0]);
            let p1 = Vec3::from_array(surface.positions[i1]);
            let p2 = Vec3::from_array(surface.positions[i2]);
            let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
            assert!(
                area.is_finite() && area > 1e-9,
                "{label}: degenerate triangle {t_i} with area={area}"
            );
        }
    }

    #[test]
    fn all_five_species_generate_valid_photorealistic_meshes() {
        for species in TreeSpeciesPreset::ALL {
            let out = BotanicalTreeGenerator::generate_preset(species, 42);
            let name = species.id();

            assert!(
                !out.bark_mesh.is_open_surface,
                "{name}: bark must be closed"
            );
            assert!(
                out.canopy_mesh.is_open_surface,
                "{name}: canopy must be open surface"
            );
            assert_surface_valid(&out.bark_mesh, &format!("{name}::bark"));
            assert_surface_valid(&out.canopy_mesh, &format!("{name}::canopy"));

            let height = out.stats.tree_bounds_max[1] - out.stats.tree_bounds_min[1];
            assert!(
                (3.0..=20.0).contains(&height),
                "{name}: unrealistic height {height} m"
            );
            assert!(
                out.stats.crown_sphere_radius >= 1.2,
                "{name}: crown sphere too small: {}",
                out.stats.crown_sphere_radius
            );
            assert!(
                out.stats.estimated_nanite_full12b_bytes < out.stats.uncompressed_mesh_bytes / 3,
                "{name}: expected >= 3x Full12B compression"
            );
            assert!(
                out.stats.estimated_nanite_depth_only8b_bytes
                    < out.stats.estimated_nanite_full12b_bytes,
                "{name}: DepthOnly8B must be smaller than Full12B"
            );
        }
    }

    #[test]
    fn pipe_model_radius_invariant_holds_at_all_junctions() {
        for species in TreeSpeciesPreset::ALL {
            for seed in [7u64, 1337, 9001] {
                let out = BotanicalTreeGenerator::generate_preset(species, seed);
                let gamma = out.skeleton.pipe_exponent;
                assert!(
                    (2.0..=2.5).contains(&gamma),
                    "pipe exponent must be in [2.0, 2.5], got {gamma}"
                );

                for branch in &out.skeleton.branches {
                    // Check Pipe Model at every branching junction
                    for (n_idx, node) in branch.nodes.iter().enumerate() {
                        if !node.child_branches.is_empty() {
                            let child_sum_pow: f32 = node
                                .child_branches
                                .iter()
                                .map(|&cid| out.skeleton.branches[cid].nodes[0].radius.powf(gamma))
                                .sum();
                            let parent_pow = node.radius.powf(gamma);
                            assert!(
                                parent_pow + 1e-4 >= child_sum_pow,
                                "{:?} seed={seed} branch={} node={n_idx}: Pipe Model violated: r_p^g={parent_pow} < sum(r_c^g)={child_sum_pow}",
                                species,
                                branch.id
                            );
                        }
                        // Check monotonic non-increasing radius toward tip
                        if n_idx + 1 < branch.nodes.len() {
                            let next_r = branch.nodes[n_idx + 1].radius;
                            assert!(
                                node.radius + 1e-6 >= next_r,
                                "{:?} branch={} node={n_idx}: radius increased toward tip ({} -> {next_r})",
                                species,
                                branch.id,
                                node.radius
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn deterministic_bit_exact_reproducibility_and_seed_uniqueness() {
        for species in TreeSpeciesPreset::ALL {
            let a = BotanicalTreeGenerator::generate_preset(species, 2026);
            let b = BotanicalTreeGenerator::generate_preset(species, 2026);
            let c = BotanicalTreeGenerator::generate_preset(species, 2027);

            assert_eq!(a.stats.deterministic_hash, b.stats.deterministic_hash);
            assert_eq!(a.bark_mesh.positions, b.bark_mesh.positions);
            assert_eq!(a.bark_mesh.indices, b.bark_mesh.indices);
            assert_eq!(a.bark_mesh.wind_attribs, b.bark_mesh.wind_attribs);
            assert_eq!(a.canopy_mesh.positions, b.canopy_mesh.positions);
            assert_eq!(a.canopy_mesh.indices, b.canopy_mesh.indices);
            assert_eq!(a.canopy_mesh.wind_attribs, b.canopy_mesh.wind_attribs);

            assert_ne!(
                a.stats.deterministic_hash, c.stats.deterministic_hash,
                "{:?}: distinct seeds must produce distinct trees",
                species
            );
        }
    }

    #[test]
    fn urban_street_oak_guarantees_pedestrian_and_traffic_clearance() {
        for seed in 0u64..20 {
            let out =
                BotanicalTreeGenerator::generate_preset(TreeSpeciesPreset::UrbanStreetOak, seed);

            assert!(
                out.stats.trunk_clearance_m >= URBAN_STREET_MIN_CLEARANCE_M,
                "seed={seed}: trunk_clearance_m={} < {URBAN_STREET_MIN_CLEARANCE_M}",
                out.stats.trunk_clearance_m
            );

            for branch in &out.skeleton.branches {
                if branch.order != BranchOrder::Trunk {
                    for node in &branch.nodes {
                        assert!(
                            node.pos[1] >= URBAN_STREET_MIN_CLEARANCE_M,
                            "seed={seed}: non-trunk branch node below clearance: y={}",
                            node.pos[1]
                        );
                    }
                }
            }
            for p in &out.canopy_mesh.positions {
                assert!(
                    p[1] >= URBAN_STREET_MIN_CLEARANCE_M,
                    "seed={seed}: canopy vertex below clearance: y={}",
                    p[1]
                );
            }

            // Lush upper crown
            let crown_width = out.stats.crown_aabb_max[0] - out.stats.crown_aabb_min[0];
            assert!(
                crown_width >= 4.0,
                "seed={seed}: UrbanStreetOak crown too narrow: {crown_width} m"
            );
            assert!(
                out.stats.canopy_triangle_count >= 400,
                "seed={seed}: UrbanStreetOak canopy too sparse: {} tris",
                out.stats.canopy_triangle_count
            );
        }
    }

    #[test]
    fn canopy_ao_darkens_inner_core_and_wind_hierarchy_is_consistent() {
        let out = BotanicalTreeGenerator::generate_preset(TreeSpeciesPreset::UrbanStreetOak, 99);
        let center = Vec3::from_array(out.stats.crown_sphere_center);
        let radius = out.stats.crown_sphere_radius.max(0.1);

        let mut inner_ao_sum = 0.0_f32;
        let mut inner_count = 0usize;
        let mut outer_ao_sum = 0.0_f32;
        let mut outer_count = 0usize;

        for (p, c) in out
            .canopy_mesh
            .positions
            .iter()
            .zip(out.canopy_mesh.colors.iter())
        {
            let d = Vec3::from_array(*p).distance(center) / radius;
            if d < 0.45 {
                inner_ao_sum += c[3];
                inner_count += 1;
            } else if d > 0.72 {
                outer_ao_sum += c[3];
                outer_count += 1;
            }
        }
        assert!(inner_count > 0 && outer_count > 0);
        let inner_avg = inner_ao_sum / inner_count as f32;
        let outer_avg = outer_ao_sum / outer_count as f32;
        assert!(
            outer_avg > inner_avg + 0.15,
            "expected outer crown AO ({outer_avg:.3}) > inner core AO ({inner_avg:.3})"
        );

        // Bark has zero leaf flutter; canopy has positive leaf flutter and responds to wind
        assert!(
            out.bark_mesh
                .wind_attribs
                .iter()
                .all(|w| w.leaf_flutter == 0.0)
        );
        assert!(
            out.canopy_mesh
                .wind_attribs
                .iter()
                .all(|w| w.leaf_flutter > 0.0)
        );
        let sample_disp = out.canopy_mesh.wind_attribs[0].evaluate_wind_offset(
            Vec3::from_array(out.canopy_mesh.positions[0]),
            Vec3::X,
            0.35,
            1.25,
            1.8,
        );
        assert!(sample_disp.is_finite() && sample_disp.length() > 0.0);
    }

    #[test]
    fn generation_speed_benchmark_100_distinct_trees() {
        let start = Instant::now();
        let mut total_tris = 0usize;
        let mut total_verts = 0usize;
        let mut hash_xor = 0u64;

        for i in 0..100u64 {
            let species = TreeSpeciesPreset::ALL[(i as usize) % TreeSpeciesPreset::ALL.len()];
            let tree = BotanicalTreeGenerator::generate_preset(species, 10_000 + i);
            total_tris += tree.stats.total_triangle_count;
            total_verts += tree.stats.total_vertex_count;
            hash_xor ^= tree.stats.deterministic_hash;
        }

        let elapsed = start.elapsed();
        let ms_per_tree = elapsed.as_secs_f64() * 1000.0 / 100.0;
        for species in TreeSpeciesPreset::ALL {
            let t = BotanicalTreeGenerator::generate_preset(species, 42);
            let s = &t.stats;
            eprintln!(
                "species={} branches={} cards={} bark=({}v/{}t) canopy=({}v/{}t) total=({}v/{}t) full12b={}B depth8b={}B raw={}B clearance={:.2}m",
                species.id(),
                s.branch_count,
                s.leaf_card_count,
                s.bark_vertex_count,
                s.bark_triangle_count,
                s.canopy_vertex_count,
                s.canopy_triangle_count,
                s.total_vertex_count,
                s.total_triangle_count,
                s.estimated_nanite_full12b_bytes,
                s.estimated_nanite_depth_only8b_bytes,
                s.uncompressed_mesh_bytes,
                s.trunk_clearance_m,
            );
        }
        eprintln!(
            "100_trees_total_ms={:.2} ms_per_tree={:.3}",
            elapsed.as_secs_f64() * 1000.0,
            ms_per_tree
        );
        assert!(total_tris > 100_000 && total_verts > 50_000 && hash_xor != 0);
        assert!(
            ms_per_tree < 50.0,
            "expected fast generation (< 50 ms/tree even in debug), got {ms_per_tree:.3} ms/tree"
        );
    }

    #[test]
    fn volumetric_normal_blend_produces_outward_unit_normals() {
        for species in TreeSpeciesPreset::ALL {
            let mut cfg_flat = BotanicalTreeConfig::for_species(species);
            cfg_flat.volumetric_normal_blend = 0.0;
            let flat = BotanicalTreeGenerator::generate(&cfg_flat, 42);

            let cfg_vol = BotanicalTreeConfig::for_species(species);
            assert!((cfg_vol.volumetric_normal_blend - 0.75).abs() < 1e-6);
            let vol = BotanicalTreeGenerator::generate(&cfg_vol, 42);

            let crown_center = Vec3::from_array(vol.stats.crown_sphere_center);
            let crown_radius = vol.stats.crown_sphere_radius.max(0.25);

            let mut flat_dot_sum = 0.0_f32;
            let mut vol_dot_sum = 0.0_f32;
            let mut outer_count = 0usize;

            for (i, (pos, (n_vol, n_flat))) in vol
                .canopy_mesh
                .positions
                .iter()
                .zip(
                    vol.canopy_mesh
                        .normals
                        .iter()
                        .zip(flat.canopy_mesh.normals.iter()),
                )
                .enumerate()
            {
                let nv = Vec3::from_array(*n_vol);
                assert!(
                    (nv.length() - 1.0).abs() < 1e-4,
                    "{}: non-unit volumetric normal at vert {i}: len={}",
                    species.id(),
                    nv.length()
                );

                let delta = Vec3::from_array(*pos) - crown_center;
                if delta.length() > crown_radius * 0.25 {
                    let radial = delta.normalize();
                    let d_vol = nv.dot(radial);
                    let d_flat = Vec3::from_array(*n_flat).dot(radial);
                    assert!(
                        d_vol > 0.0,
                        "{}: expected outward-facing normal at vert {i}, got dot={d_vol}",
                        species.id()
                    );
                    vol_dot_sum += d_vol;
                    flat_dot_sum += d_flat;
                    outer_count += 1;
                }
            }
            assert!(outer_count > 0);
            let avg_vol = vol_dot_sum / outer_count as f32;
            let avg_flat = flat_dot_sum / outer_count as f32;
            assert!(
                avg_vol > avg_flat + 0.15,
                "{}: expected volumetric avg outward dot ({avg_vol:.3}) > flat ({avg_flat:.3})",
                species.id()
            );
        }
    }

    #[test]
    fn seasonal_transitions_and_maturity_scaling_are_distinct_and_monotonic() {
        for species in TreeSpeciesPreset::ALL {
            let mut hashes = Vec::new();
            let mut avg_colors = Vec::new();

            for season in TreeSeasonState::ALL {
                let mut cfg = BotanicalTreeConfig::for_species(species);
                cfg.season = season;
                let a = BotanicalTreeGenerator::generate(&cfg, 777);
                let b = BotanicalTreeGenerator::generate(&cfg, 777);
                assert_eq!(
                    a.stats.deterministic_hash,
                    b.stats.deterministic_hash,
                    "{} {:?}: seasonal generation must be deterministic",
                    species.id(),
                    season
                );
                assert_surface_valid(&a.canopy_mesh, &format!("{}::{:?}", species.id(), season));

                let n = a.canopy_mesh.colors.len() as f32;
                let sum = a.canopy_mesh.colors.iter().fold([0.0_f32; 3], |acc, c| {
                    [acc[0] + c[0], acc[1] + c[1], acc[2] + c[2]]
                });
                avg_colors.push([sum[0] / n, sum[1] / n, sum[2] / n]);
                hashes.push(a.stats.deterministic_hash);
            }

            // All 4 seasons must produce distinct deterministic hashes and canopy palettes
            for i in 0..hashes.len() {
                for j in (i + 1)..hashes.len() {
                    assert_ne!(
                        hashes[i],
                        hashes[j],
                        "{}: seasons {:?} and {:?} collided",
                        species.id(),
                        TreeSeasonState::ALL[i],
                        TreeSeasonState::ALL[j]
                    );
                    let color_dist = ((avg_colors[i][0] - avg_colors[j][0]).powi(2)
                        + (avg_colors[i][1] - avg_colors[j][1]).powi(2)
                        + (avg_colors[i][2] - avg_colors[j][2]).powi(2))
                    .sqrt();
                    assert!(
                        color_dist > 0.01,
                        "{}: seasons {:?} and {:?} palette too close ({color_dist:.4})",
                        species.id(),
                        TreeSeasonState::ALL[i],
                        TreeSeasonState::ALL[j]
                    );
                }
            }

            // Maturity scaling: 0.25 vs 1.0 scales height and triangle count monotonically
            let mut cfg_young = BotanicalTreeConfig::for_species(species);
            cfg_young.maturity = 0.25;
            let young = BotanicalTreeGenerator::generate(&cfg_young, 777);
            let mature = BotanicalTreeGenerator::generate_preset(species, 777);

            assert_surface_valid(&young.bark_mesh, &format!("{}::young_bark", species.id()));
            assert_surface_valid(
                &young.canopy_mesh,
                &format!("{}::young_canopy", species.id()),
            );

            let young_h = young.stats.tree_bounds_max[1] - young.stats.tree_bounds_min[1];
            let mature_h = mature.stats.tree_bounds_max[1] - mature.stats.tree_bounds_min[1];
            assert!(
                young_h < mature_h,
                "{}: expected young height ({young_h:.2}) < mature ({mature_h:.2})",
                species.id()
            );
            assert!(
                young.stats.total_triangle_count < mature.stats.total_triangle_count,
                "{}: expected young tris ({}) < mature ({})",
                species.id(),
                young.stats.total_triangle_count,
                mature.stats.total_triangle_count
            );

            // Verify WinterSnow thins deciduous trees vs Summer
            if matches!(
                species,
                TreeSpeciesPreset::UrbanStreetOak
                    | TreeSpeciesPreset::WeepingWillow
                    | TreeSpeciesPreset::JapaneseMaple
            ) {
                let mut cfg_winter = BotanicalTreeConfig::for_species(species);
                cfg_winter.season = TreeSeasonState::WinterSnow;
                let winter = BotanicalTreeGenerator::generate(&cfg_winter, 777);
                assert!(
                    winter.stats.canopy_triangle_count < mature.stats.canopy_triangle_count,
                    "{}: expected WinterSnow to thin deciduous canopy ({} < {})",
                    species.id(),
                    winter.stats.canopy_triangle_count,
                    mature.stats.canopy_triangle_count
                );
            }
        }
    }
}
