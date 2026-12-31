// SPDX-License-Identifier: MPL-2.0
//! Pure-Rust `/fpdev` procedural planetary world & water cookers for **The Vibe (Project Starlight — KOTOR 3)**.
//!
//! Replaces legacy Three.js static terrain/water fakes with Foreplay's native procedural stack:
//! - **Shared Ground Revision (`SharedGroundField`):** One authoritative height, slope, moisture,
//!   riverbed, reef-clearance, and trail/corridor field drives every downstream pass.
//! - **Rivers & Waterfalls (`ProceduralRiverGenerator`):** Real 3D Catmull-Rom river ribbons with
//!   `WaterfallDrop` segmentation, `PlungePoolAnchor` mist/foam emitters, and riverbed carving.
//! - **Causal Surface Physics (`WorldField` + `ResponsePalette`):** Quantized 32-byte cells encoding
//!   wet basalt/moss banks, ocean spray piers, loose desert sand dunes, snow/ice, and hydrothermal heat.
//! - **Geological Cliffs & Mesas (`rock_forge`):** `RockForgeGenerator::build` outcrops +
//!   `generate_rock_cascade` boulders/talus with soil debris skirts stamped into the shared ground field.
//! - **Botanical Flora (`pcg_botanical_tree`):** Real multi-order `BotanicalTreeGenerator` prototypes
//!   instanced strictly outside river channels, reef approach lanes, and skimmer race corridors.
//! - **Water Gameplay Authority (`WaterGameplayState` + `WaterBiomeKind`):** Zero duplicate wave math;
//!   binds cleanly to `neptune` ocean / river parameters inside `foreplay-player`.

use std::collections::BTreeMap;

use bevy_math::{Vec2, Vec3};
use foreplay_core::causal_field::{
    ActiveTier, DIRTY_HYDRO, DIRTY_MECH, DIRTY_THERMO, PhysTalkCommand, ResponseCard,
    ResponseCardGpu128, ResponseCardId, ResponseEnv, ResponseEvaluation, ResponsePalette,
    WorldField, WorldFieldCell32, WorldFieldCellUnpacked,
};
use foreplay_core::pcg_biome_assemblies::{
    PlungePoolAnchor, ProceduralRiverConfig, ProceduralRiverGenerator, RiverCrossingCandidate,
    RiverSegmentKind, WaterSplineNodeMeta,
};
use foreplay_core::pcg_botanical_tree::{
    BotanicalTreeConfig, BotanicalTreeGenerator, BotanicalTreeStats, TreeSeasonState,
    TreeSpeciesPreset,
};
use foreplay_core::rock_forge::{
    RockArchetype, RockCascadeConfig, RockForgeConfig, RockForgeGenerator, TerrainSampleInput,
    apply_height_deltas_to_grid, generate_rock_cascade,
};
use foreplay_core::seed_tree_pcg::SeedTreeRng;
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use foreplay_rpg::kotor_modules::{
    AreaPlacement, AreaPlacementKind, FmodAreaPackage, KotorModuleError, RoomLayoutEntry,
    WalkmeshSurfaceKind, WalkmeshTriangle,
};
use serde::{Deserialize, Serialize};

use crate::scenes::export_playable_ir_scene;
use crate::world_water::{WaterBiomeKind, WaterGameplayState};

/// Custom [`ResponsePalette`] slot index appended after the 9 curated default cards for loose desert sand.
pub const LOOSE_DESERT_SAND_CARD_ID: u16 = 9;

const FNV_OFFSET_64: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME_64: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv_mix(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME_64);
    }
    hash
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() <= 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Planar XZ distance from point `p` to line segment `a..b`.
#[inline]
fn point_to_segment_dist_xz(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-8 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

// ============================================================================
// Shared Ground Revision & Exclusion Corridors
// ============================================================================

/// Kind of ground-level clearance corridor enforced by [`SharedGroundField`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CorridorKind {
    FootpathTrail,
    SkimmerRaceTrack,
    ArcologyPromenade,
    GalleonTrenchLane,
}

/// Polyline exclusion corridor in world XZ space guaranteed free of trees & rock obstructions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GroundCorridor {
    pub id: String,
    pub kind: CorridorKind,
    pub half_width_m: f32,
    pub waypoints_xz: Vec<[f32; 2]>,
}

impl GroundCorridor {
    /// Minimum planar distance (meters) from `(x, z)` to this corridor's centerline.
    #[must_use]
    pub fn distance_to_centerline_xz(&self, x: f32, z: f32) -> f32 {
        let p = Vec2::new(x, z);
        let mut best = f32::INFINITY;
        for seg in self.waypoints_xz.windows(2) {
            let d = point_to_segment_dist_xz(
                p,
                Vec2::from_array(seg[0]),
                Vec2::from_array(seg[1]),
            );
            best = best.min(d);
        }
        if self.waypoints_xz.len() == 1 {
            best = p.distance(Vec2::from_array(self.waypoints_xz[0]));
        }
        best
    }

    /// Returns `true` if a circular footprint of radius `prop_radius_m` centered at `(x, z)`
    /// intrudes into this corridor.
    #[must_use]
    pub fn overlaps_circle(&self, x: f32, z: f32, prop_radius_m: f32) -> bool {
        self.distance_to_centerline_xz(x, z) < (self.half_width_m + prop_radius_m.max(0.0))
    }
}

/// Circular clearance zone used on marine/arcology worlds (plaza foundations, reef lanes, vents).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReefClearanceZone {
    pub id: String,
    pub center_xz: [f32; 2],
    pub radius_m: f32,
    pub purpose: String,
}

impl ReefClearanceZone {
    #[must_use]
    pub fn overlaps_circle(&self, x: f32, z: f32, prop_radius_m: f32) -> bool {
        let d = Vec2::new(x, z).distance(Vec2::from_array(self.center_xz));
        d < (self.radius_m + prop_radius_m.max(0.0))
    }
}

/// Single authoritative ground revision driving terrain, river carving, `WorldField` surface
/// response cards, `RockForge` cliffs/mesas, and `pcg_botanical_tree` flora placement.
#[derive(Clone, Debug)]
pub struct SharedGroundField {
    pub revision: u64,
    pub seed: u64,
    pub bounds_min_xz: [f32; 2],
    pub bounds_max_xz: [f32; 2],
    pub cell_size_m: f32,
    pub grid_w: usize,
    pub grid_h: usize,
    pub heights: Vec<f32>,
    pub moisture: Vec<f32>,
    pub corridors: Vec<GroundCorridor>,
    pub reef_clearances: Vec<ReefClearanceZone>,
    pub river_bank_clearance_margin_m: f32,
    pub sea_level_m: Option<f32>,
}

impl SharedGroundField {
    /// Builds a new ground grid from an analytic `(height, moisture)` evaluator.
    pub fn from_analytic<F>(
        seed: u64,
        bounds_min_xz: [f32; 2],
        bounds_max_xz: [f32; 2],
        cell_size_m: f32,
        sea_level_m: Option<f32>,
        corridors: Vec<GroundCorridor>,
        reef_clearances: Vec<ReefClearanceZone>,
        river_bank_clearance_margin_m: f32,
        eval: F,
    ) -> Self
    where
        F: Fn(f32, f32) -> (f32, f32),
    {
        let step = cell_size_m.max(0.5);
        let grid_w = (((bounds_max_xz[0] - bounds_min_xz[0]) / step).ceil() as usize).max(2) + 1;
        let grid_h = (((bounds_max_xz[1] - bounds_min_xz[1]) / step).ceil() as usize).max(2) + 1;
        let mut heights = Vec::with_capacity(grid_w * grid_h);
        let mut moisture = Vec::with_capacity(grid_w * grid_h);

        for gz in 0..grid_h {
            let z = bounds_min_xz[1] + gz as f32 * step;
            for gx in 0..grid_w {
                let x = bounds_min_xz[0] + gx as f32 * step;
                let (h, m) = eval(x, z);
                heights.push(h);
                moisture.push(m.clamp(0.0, 1.0));
            }
        }

        let mut field = Self {
            revision: 1,
            seed,
            bounds_min_xz,
            bounds_max_xz,
            cell_size_m: step,
            grid_w,
            grid_h,
            heights,
            moisture,
            corridors,
            reef_clearances,
            river_bank_clearance_margin_m: river_bank_clearance_margin_m.max(0.0),
            sea_level_m,
        };
        field.bump_revision();
        field
    }

    /// Carves a [`ProceduralRiverGenerator`] directly into the shared ground heightfield & moisture map.
    pub fn apply_river_carve(&mut self, river: &ProceduralRiverGenerator) {
        river.carve_heightfield(
            self.bounds_min_xz,
            self.cell_size_m,
            self.grid_w,
            self.grid_h,
            &mut self.heights,
        );
        // Saturate moisture inside the channel and across the riparian bank shoulder.
        for gz in 0..self.grid_h {
            let z = self.bounds_min_xz[1] + gz as f32 * self.cell_size_m;
            for gx in 0..self.grid_w {
                let x = self.bounds_min_xz[0] + gx as f32 * self.cell_size_m;
                let idx = gz * self.grid_w + gx;
                let sample = river.evaluate_river_terrain_carve(x, z, self.heights[idx]);
                if sample.is_submerged {
                    self.moisture[idx] = 1.0;
                } else if sample.bank_blend_weight > 0.0 {
                    let riparian_wet = 0.55 + 0.42 * sample.bank_blend_weight;
                    self.moisture[idx] = self.moisture[idx].max(riparian_wet).clamp(0.0, 1.0);
                }
            }
        }
        self.bump_revision();
    }

    /// Deterministic FNV-1a digest over the shared heightfield and moisture grid.
    #[must_use]
    pub fn digest_fnv1a64(&self) -> u64 {
        let mut h = FNV_OFFSET_64;
        h = fnv_mix(h, &self.seed.to_le_bytes());
        h = fnv_mix(h, &self.revision.to_le_bytes());
        h = fnv_mix(h, &(self.grid_w as u64).to_le_bytes());
        h = fnv_mix(h, &(self.grid_h as u64).to_le_bytes());
        for &v in &self.heights {
            h = fnv_mix(h, &v.to_bits().to_le_bytes());
        }
        for &m in &self.moisture {
            h = fnv_mix(h, &m.to_bits().to_le_bytes());
        }
        h
    }

    pub fn bump_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    /// Bilinear terrain height sample at world `(x, z)`.
    #[must_use]
    pub fn sample_height(&self, x: f32, z: f32) -> f32 {
        self.sample_grid(&self.heights, x, z)
    }

    /// Bilinear soil moisture sample (`0.0..=1.0`) at world `(x, z)`.
    #[must_use]
    pub fn sample_moisture(&self, x: f32, z: f32) -> f32 {
        self.sample_grid(&self.moisture, x, z).clamp(0.0, 1.0)
    }

    fn sample_grid(&self, data: &[f32], x: f32, z: f32) -> f32 {
        let fx = ((x - self.bounds_min_xz[0]) / self.cell_size_m)
            .clamp(0.0, (self.grid_w - 1) as f32);
        let fz = ((z - self.bounds_min_xz[1]) / self.cell_size_m)
            .clamp(0.0, (self.grid_h - 1) as f32);
        let x0 = (fx.floor() as usize).min(self.grid_w - 1);
        let z0 = (fz.floor() as usize).min(self.grid_h - 1);
        let x1 = (x0 + 1).min(self.grid_w - 1);
        let z1 = (z0 + 1).min(self.grid_h - 1);
        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;

        let h00 = data[z0 * self.grid_w + x0];
        let h10 = data[z0 * self.grid_w + x1];
        let h01 = data[z1 * self.grid_w + x0];
        let h11 = data[z1 * self.grid_w + x1];
        let hx0 = h00 + (h10 - h00) * tx;
        let hx1 = h01 + (h11 - h01) * tx;
        hx0 + (hx1 - hx0) * tz
    }

    /// Central-difference unit surface normal at world `(x, z)`.
    #[must_use]
    pub fn sample_normal(&self, x: f32, z: f32) -> Vec3 {
        let eps = self.cell_size_m * 0.5;
        let hx_p = self.sample_height(x + eps, z);
        let hx_m = self.sample_height(x - eps, z);
        let hz_p = self.sample_height(x, z + eps);
        let hz_m = self.sample_height(x, z - eps);
        let dx = (hx_p - hx_m) / (2.0 * eps);
        let dz = (hz_p - hz_m) / (2.0 * eps);
        Vec3::new(-dx, 1.0, -dz).normalize_or(Vec3::Y)
    }

    /// Surface slope angle from vertical (`0.0` = flat, `PI/2` = vertical cliff).
    #[must_use]
    pub fn sample_slope_rad(&self, x: f32, z: f32) -> f32 {
        self.sample_normal(x, z).y.clamp(-1.0, 1.0).acos()
    }

    /// Returns `(min_height_m, max_height_m)` across the entire shared ground grid.
    #[must_use]
    pub fn elevation_range(&self) -> (f32, f32) {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &h in &self.heights {
            lo = lo.min(h);
            hi = hi.max(h);
        }
        (lo, hi)
    }

    /// Evaluates whether a prop of horizontal radius `prop_radius_m` centered at `(x, z)` is
    /// strictly clear of the river channel, all trails/skimmer race corridors, and all reef clearances.
    #[must_use]
    pub fn is_clear_for_prop(
        &self,
        x: f32,
        z: f32,
        prop_radius_m: f32,
        river: Option<&ProceduralRiverGenerator>,
    ) -> bool {
        let r = prop_radius_m.max(0.0);

        for corridor in &self.corridors {
            if corridor.overlaps_circle(x, z, r) {
                return false;
            }
        }
        for zone in &self.reef_clearances {
            if zone.overlaps_circle(x, z, r) {
                return false;
            }
        }
        if let Some(river_gen) = river {
            let base_h = self.sample_height(x, z);
            let sample = river_gen.evaluate_river_terrain_carve(x, z, base_h);
            if sample.is_submerged {
                return false;
            }
            // Also verify lateral distance exceeds local half-width + prop_radius + bank margin!
            let station_half_w = river_gen
                .stations()
                .iter()
                .min_by(|a, b| {
                    let da = (a.spline_distance_m - sample.spline_distance_m).abs();
                    let db = (b.spline_distance_m - sample.spline_distance_m).abs();
                    da.total_cmp(&db)
                })
                .map_or(4.0, |s| s.width * 0.5);
            if sample.lateral_distance_m < station_half_w + r + self.river_bank_clearance_margin_m {
                return false;
            }
        }
        true
    }
}

// ============================================================================
// Procedural World Artifacts & Telemetry
// ============================================================================

/// Mist-rainbow optical anchor emitted downstream of an epilogue waterfall plunge pool (Sanno Falls).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MistRainbowAnchor {
    pub position: [f32; 3],
    pub sun_azimuth_deg: f32,
    pub arc_radius_m: f32,
    pub mist_intensity: f32,
    pub source_plunge_station: usize,
}

/// Deep-ocean hydrothermal vent updraft anchor on Ahto Pacific Arcology's `-32 m` galleon trench.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HydrothermalVentAnchor {
    pub position: [f32; 3],
    pub depth_m: f32,
    pub updraft_speed_mps: f32,
    pub vent_temp_c: f32,
    pub plume_radius_m: f32,
}

/// Placed `RockForge` geological cliff/mesa/boulder instance tied to the shared ground revision.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacedRockOutcrop {
    pub id: String,
    pub archetype: RockArchetype,
    pub position: [f32; 3],
    pub rotation_yaw_deg: f32,
    pub radius_m: f32,
    pub height_m: f32,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub response_card_id: u16,
    pub ground_revision: u64,
}

/// Placed `pcg_botanical_tree` flora instance backed by real `BotanicalTreeGenerator` stats.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacedBotanicalTree {
    pub id: String,
    pub species: TreeSpeciesPreset,
    pub position: [f32; 3],
    pub rotation_yaw_deg: f32,
    pub scale: f32,
    pub trunk_radius_m: f32,
    pub bark_triangles: usize,
    pub canopy_triangles: usize,
    pub tree_hash: u64,
    pub ground_revision: u64,
}

/// Compact serializable telemetry receipt emitted by `examples/generate_worlds.rs` and tests.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProceduralWorldReceipt {
    pub world_id: String,
    pub display_name: String,
    pub scene_rel_path: Option<String>,
    pub water_biome: Option<WaterBiomeKind>,
    pub ground_revision: u64,
    pub ground_digest_hex: String,
    pub min_elevation_m: f32,
    pub max_elevation_m: f32,
    pub river_station_count: usize,
    pub waterfall_station_count: usize,
    pub plunge_pool_count: usize,
    pub max_waterfall_drop_m: f32,
    pub crossing_candidate_count: usize,
    pub mist_rainbow_count: usize,
    pub hydrothermal_vent_count: usize,
    pub reef_clearance_zone_count: usize,
    pub rock_outcrop_count: usize,
    pub botanical_tree_count: usize,
    pub world_field_populated_cells: usize,
    pub world_field_digest_hex: String,
    pub wet_probe_friction_mu: f32,
    pub dry_probe_friction_mu: f32,
    pub clearance_violations: usize,
    pub fscn_node_count: usize,
    pub fscn_bytes: usize,
}

/// Complete cooked procedural planetary world combining ONE shared ground revision,
/// `ProceduralRiverGenerator`, `WorldField` + `ResponsePalette`, `RockForge`, `pcg_botanical_tree`,
/// `WaterGameplayState`, and a validated playable `FmodAreaPackage` + `IrScene`.
#[derive(Clone, Debug)]
pub struct ProceduralPlanetCook {
    pub world_id: &'static str,
    pub display_name: &'static str,
    pub scene_rel_path: Option<&'static str>,
    pub water_biome: Option<WaterBiomeKind>,
    pub ground: SharedGroundField,
    pub river: Option<ProceduralRiverGenerator>,
    pub plunge_pools: Vec<PlungePoolAnchor>,
    pub crossings: Vec<RiverCrossingCandidate>,
    pub mist_rainbows: Vec<MistRainbowAnchor>,
    pub hydrothermal_vents: Vec<HydrothermalVentAnchor>,
    pub world_field: WorldField,
    pub response_palette: ResponsePalette,
    pub response_env: ResponseEnv,
    pub wet_probe_pos: Vec3,
    pub dry_probe_pos: Vec3,
    pub rocks: Vec<PlacedRockOutcrop>,
    pub trees: Vec<PlacedBotanicalTree>,
    pub water_state: WaterGameplayState,
    pub area_package: FmodAreaPackage,
    pub ir_scene: IrScene,
}

impl ProceduralPlanetCook {
    /// Evaluates the authoritative `WorldField` + `ResponsePalette` surface response at `pos`.
    #[must_use]
    pub fn evaluate_surface_at(&self, pos: Vec3) -> Option<ResponseEvaluation> {
        let coord = self.world_field.world_to_cell(pos);
        let cell = self.world_field.get_cell(coord)?;
        let card = self.response_palette.get(cell.response_palette_id());
        Some(card.evaluate(cell, &self.response_env))
    }

    /// Counts any placed rocks or trees that violate the shared ground river/corridor/reef clearance invariant.
    /// A valid cooked world ALWAYS returns `0`.
    #[must_use]
    pub fn count_clearance_violations(&self) -> usize {
        let mut violations = 0usize;
        for rock in &self.rocks {
            if !self.ground.is_clear_for_prop(
                rock.position[0],
                rock.position[2],
                rock.radius_m,
                self.river.as_ref(),
            ) {
                violations += 1;
            }
        }
        for tree in &self.trees {
            if !self.ground.is_clear_for_prop(
                tree.position[0],
                tree.position[2],
                tree.trunk_radius_m,
                self.river.as_ref(),
            ) {
                violations += 1;
            }
        }
        violations
    }

    /// Produces a compact deterministic telemetry receipt for CI, CLI export, and verification.
    #[must_use]
    pub fn receipt(&self) -> ProceduralWorldReceipt {
        let (min_e, max_e) = self.ground.elevation_range();
        let river_station_count = self.river.as_ref().map_or(0, |r| r.stations().len());
        let waterfall_station_count = self.river.as_ref().map_or(0, |r| {
            r.stations_of_kind(RiverSegmentKind::WaterfallDrop).len()
        });
        let max_waterfall_drop_m = self
            .plunge_pools
            .iter()
            .map(|p| p.drop_height_m)
            .fold(0.0_f32, f32::max);
        let wet_mu = self
            .evaluate_surface_at(self.wet_probe_pos)
            .map_or(0.0, |e| e.friction_mu);
        let dry_mu = self
            .evaluate_surface_at(self.dry_probe_pos)
            .map_or(0.0, |e| e.friction_mu);
        let fscn_bytes = self.ir_scene.to_fscn_string().len();

        ProceduralWorldReceipt {
            world_id: self.world_id.to_string(),
            display_name: self.display_name.to_string(),
            scene_rel_path: self.scene_rel_path.map(str::to_string),
            water_biome: self.water_biome,
            ground_revision: self.ground.revision,
            ground_digest_hex: format!("{:016x}", self.ground.digest_fnv1a64()),
            min_elevation_m: min_e,
            max_elevation_m: max_e,
            river_station_count,
            waterfall_station_count,
            plunge_pool_count: self.plunge_pools.len(),
            max_waterfall_drop_m,
            crossing_candidate_count: self.crossings.len(),
            mist_rainbow_count: self.mist_rainbows.len(),
            hydrothermal_vent_count: self.hydrothermal_vents.len(),
            reef_clearance_zone_count: self.ground.reef_clearances.len(),
            rock_outcrop_count: self.rocks.len(),
            botanical_tree_count: self.trees.len(),
            world_field_populated_cells: self.world_field.populated_cell_count(),
            world_field_digest_hex: format!("{:016x}", self.world_field.digest_fnv1a()),
            wet_probe_friction_mu: wet_mu,
            dry_probe_friction_mu: dry_mu,
            clearance_violations: self.count_clearance_violations(),
            fscn_node_count: self.ir_scene.nodes.len(),
            fscn_bytes,
        }
    }
}

// ============================================================================
// Shared Builders (ResponsePalette, FmodAreaPackage, IrScene Enrichment)
// ============================================================================

/// Builds the Foreplay [`ResponsePalette`] extended with a physically tuned
/// `LooseDesertSand` card (slot `9`) for Helios Dust dunes.
#[must_use]
pub fn build_starlight_response_palette() -> ResponsePalette {
    let mut palette = ResponsePalette::curated_default();
    palette.cards.push(ResponseCard {
        id: LOOSE_DESERT_SAND_CARD_ID,
        name: "LooseDesertSand".into(),
        gpu: ResponseCardGpu128 {
            // Strongly granular loose dune sand
            expert_bias: [0.08, 2.35, 0.08, 0.01],
            // [mu_dry, wet_grip_loss_k, bearing_pa_log10, loose_depth_m]
            mech_params: [0.44, 0.28, 3.85, 0.24],
            // [heat_cap, conductivity, water_cap, melt_temp_c]
            thermo_hydro: [830.0, 0.28, 0.30, 1700.0],
            // [ignition_temp_c, burn_rate, smoke_yield, char_albedo_floor]
            combustion: [9999.0, 0.0, 0.0, 0.45],
            // [porosity_darken, wet_clearcoat_rough, sss_trans, sparkle_gain]
            optical_wet: [0.48, 0.38, 0.04, 0.34],
            // [f0_hz_scale, modal_q_dry, wet_q_damp, crunch_grain_rate]
            acoustic_modal: [0.64, 1.35, 1.90, 2.60],
            // [moss_affinity, drought_stress_k, root_armor, canopy_porosity]
            eco_flora: [0.02, 0.96, 0.12, 0.0],
            // [temp_melt_gain, moisture_cohesive_gain, liquid_fluid_gain, looseness_granular_gain]
            expert_temp_moist_mtx: [0.02, 0.70, 0.20, 1.25],
        },
    });
    palette
}

fn next_node_id(scene: &IrScene) -> NodeId {
    let max_idx = scene.nodes.keys().map(|id| id.index).max().unwrap_or(1);
    NodeId::new(max_idx + 1, 1).expect("node index generation is non-zero")
}

fn push_walkmesh_quad(
    out: &mut Vec<WalkmeshTriangle>,
    room_id: &str,
    x0: f32,
    x1: f32,
    z0: f32,
    z1: f32,
    y_z0: f32,
    y_z1: f32,
    surface: WalkmeshSurfaceKind,
) {
    let a = [x0, y_z0, z0];
    let b = [x1, y_z0, z0];
    let c = [x1, y_z1, z1];
    let d = [x0, y_z1, z1];
    out.push(WalkmeshTriangle {
        room_id: room_id.to_string(),
        vertices: [a, b, c],
        surface,
    });
    out.push(WalkmeshTriangle {
        room_id: room_id.to_string(),
        vertices: [a, c, d],
        surface,
    });
}

fn flat_room_walkmesh(
    out: &mut Vec<WalkmeshTriangle>,
    room_id: &str,
    center: [f32; 3],
    half_x: f32,
    half_z: f32,
    surface: WalkmeshSurfaceKind,
) {
    push_walkmesh_quad(
        out,
        room_id,
        center[0] - half_x,
        center[0] + half_x,
        center[2] - half_z,
        center[2] + half_z,
        center[1],
        center[1],
        surface,
    );
}

fn link_rooms(vis: &mut BTreeMap<String, Vec<String>>, a: &str, b: &str) {
    let entry_a = vis.entry(a.to_string()).or_default();
    if !entry_a.iter().any(|r| r == b) {
        entry_a.push(b.to_string());
    }
    let entry_b = vis.entry(b.to_string()).or_default();
    if !entry_b.iter().any(|r| r == a) {
        entry_b.push(a.to_string());
    }
}

#[allow(clippy::too_many_arguments)]
fn make_placement(
    id: &str,
    room_id: &str,
    kind: AreaPlacementKind,
    display_name_id: &str,
    asset_res_path: Option<&str>,
    position: [f32; 3],
    rotation_yaw_deg: f32,
    tags: &[&str],
) -> AreaPlacement {
    AreaPlacement {
        id: id.to_string(),
        room_id: room_id.to_string(),
        kind,
        display_name_id: display_name_id.to_string(),
        asset_res_path: asset_res_path.map(str::to_string),
        position,
        rotation_yaw_deg,
        script_hooks: BTreeMap::new(),
        dialogue_ref: None,
        target_module: None,
        target_waypoint: None,
        locked: false,
        security_dc: 0,
        tags: tags.iter().map(|t| (*t).to_string()).collect(),
    }
}

struct ProceduralSceneEnrichment<'a> {
    solar_time_hours: f64,
    day_of_year: f64,
    latitude_deg: f64,
    turbidity: f64,
    fog_density: f64,
    wetness: f64,
    noir_mist: bool,
    ocean_node: Option<OceanWaterNodeSpec<'a>>,
    water_biome: Option<WaterBiomeKind>,
    ground: &'a SharedGroundField,
    world_field: &'a WorldField,
    plunge_pools: &'a [PlungePoolAnchor],
    mist_rainbows: &'a [MistRainbowAnchor],
    hydrothermal_vents: &'a [HydrothermalVentAnchor],
    rocks: &'a [PlacedRockOutcrop],
    trees: &'a [PlacedBotanicalTree],
}

struct OceanWaterNodeSpec<'a> {
    name: &'a str,
    position: [f32; 3],
    swell_height: f64,
    choppiness: f64,
    wind_speed: f64,
    foam_threshold: f64,
    jerlov_turbidity: f64,
    depth_min_m: f64,
    authority: &'a str,
    extra_groups: &'a [&'a str],
}

/// Validates `pkg`, calls `export_playable_ir_scene`, and attaches Foreplay procedural world nodes
/// (updated `WorldEnvironment`, `OceanWater3D`, `ProceduralGroundRevision`, `PlungePoolAnchor`,
/// `MistRainbowAnchor`, `HydrothermalVentAnchor`, `RockForge`, and `BotanicalTree` anchors).
fn build_enriched_procedural_ir_scene(
    pkg: &FmodAreaPackage,
    spec: &ProceduralSceneEnrichment<'_>,
) -> Result<IrScene, KotorModuleError> {
    let mut scene = export_playable_ir_scene(pkg)?;
    let root_id = NodeId::new(1, 1).expect("root node id");

    // 1. Update the single authoritative WorldEnvironment created by export_playable_ir_scene.
    for node in scene.nodes.values_mut() {
        if node.class_name == "WorldEnvironment" {
            node.properties
                .insert("solar_time_hours".into(), IrValue::F64(spec.solar_time_hours));
            node.properties
                .insert("day_of_year".into(), IrValue::F64(spec.day_of_year));
            node.properties
                .insert("latitude_deg".into(), IrValue::F64(spec.latitude_deg));
            node.properties
                .insert("turbidity".into(), IrValue::F64(spec.turbidity));
            node.properties
                .insert("fog_density".into(), IrValue::F64(spec.fog_density));
            node.properties
                .insert("wetness".into(), IrValue::F64(spec.wetness));
            if spec.noir_mist && !node.groups.iter().any(|g| g == "noir") {
                node.groups.push("noir".into());
            }
        }
    }

    // 2. Attach Neptune OceanWater3D / ProceduralRiverGenerator node when configured.
    if let Some(ocean) = &spec.ocean_node {
        let ocean_id = next_node_id(&scene);
        let mut props = BTreeMap::new();
        props.insert("position".into(), IrValue::Vec3(ocean.position));
        props.insert("swell_height".into(), IrValue::F64(ocean.swell_height));
        props.insert("choppiness".into(), IrValue::F64(ocean.choppiness));
        props.insert("wind_speed".into(), IrValue::F64(ocean.wind_speed));
        props.insert("foam_threshold".into(), IrValue::F64(ocean.foam_threshold));
        props.insert(
            "jerlov_turbidity".into(),
            IrValue::F64(ocean.jerlov_turbidity),
        );
        props.insert("depth_min_m".into(), IrValue::F64(ocean.depth_min_m));
        props.insert(
            "water_authority".into(),
            IrValue::String(ocean.authority.into()),
        );
        if let Some(biome) = spec.water_biome {
            props.insert(
                "water_biome".into(),
                IrValue::String(format!("{biome:?}")),
            );
        }
        if !spec.plunge_pools.is_empty() {
            let max_drop = spec
                .plunge_pools
                .iter()
                .map(|p| f64::from(p.drop_height_m))
                .fold(0.0_f64, f64::max);
            props.insert(
                "plunge_pool_count".into(),
                IrValue::I64(spec.plunge_pools.len() as i64),
            );
            props.insert("waterfall_drop_m".into(), IrValue::F64(max_drop));
        }

        let mut groups = vec!["water".into()];
        for &g in ocean.extra_groups {
            groups.push(g.into());
        }
        scene.nodes.insert(
            ocean_id,
            IrNode {
                id: ocean_id,
                name: ocean.name.into(),
                class_name: "OceanWater3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: props,
                groups,
            },
        );
        scene
            .feel_overrides
            .insert("water.swell_height".into(), ocean.swell_height);
        scene
            .feel_overrides
            .insert("water.wind_speed".into(), ocean.wind_speed);
        scene
            .feel_overrides
            .insert("water.choppiness".into(), ocean.choppiness);
    }

    // 3. Emit single-authority ProceduralGroundRevision metadata node.
    let (min_e, max_e) = spec.ground.elevation_range();
    let rev_id = next_node_id(&scene);
    let mut rev_props = BTreeMap::new();
    rev_props.insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
    rev_props.insert(
        "ground_revision".into(),
        IrValue::I64(spec.ground.revision as i64),
    );
    rev_props.insert(
        "ground_digest_hex".into(),
        IrValue::String(format!("{:016x}", spec.ground.digest_fnv1a64())),
    );
    rev_props.insert(
        "world_field_cells".into(),
        IrValue::I64(spec.world_field.populated_cell_count() as i64),
    );
    rev_props.insert(
        "world_field_digest_hex".into(),
        IrValue::String(format!("{:016x}", spec.world_field.digest_fnv1a())),
    );
    rev_props.insert("min_elevation_m".into(), IrValue::F64(f64::from(min_e)));
    rev_props.insert("max_elevation_m".into(), IrValue::F64(f64::from(max_e)));
    rev_props.insert(
        "rock_outcrop_count".into(),
        IrValue::I64(spec.rocks.len() as i64),
    );
    rev_props.insert(
        "botanical_tree_count".into(),
        IrValue::I64(spec.trees.len() as i64),
    );
    rev_props.insert(
        "corridor_count".into(),
        IrValue::I64(spec.ground.corridors.len() as i64),
    );
    rev_props.insert(
        "reef_clearance_count".into(),
        IrValue::I64(spec.ground.reef_clearances.len() as i64),
    );
    scene.nodes.insert(
        rev_id,
        IrNode {
            id: rev_id,
            name: "ProceduralGroundRevision".into(),
            class_name: "Node3D".into(),
            parent: Some(root_id),
            instance_scene: None,
            properties: rev_props,
            groups: vec!["procedural_ground".into(), "world_field".into()],
        },
    );

    // 4. Emit real PlungePoolAnchor nodes.
    for (idx, pool) in spec.plunge_pools.iter().enumerate() {
        let nid = next_node_id(&scene);
        let mut props = BTreeMap::new();
        props.insert("position".into(), IrValue::Vec3(pool.position.to_array()));
        props.insert(
            "drop_height_m".into(),
            IrValue::F64(f64::from(pool.drop_height_m)),
        );
        props.insert(
            "pool_radius_m".into(),
            IrValue::F64(f64::from(pool.pool_radius_m)),
        );
        props.insert(
            "foam_intensity".into(),
            IrValue::F64(f64::from(pool.foam_intensity)),
        );
        props.insert(
            "mist_intensity".into(),
            IrValue::F64(f64::from(pool.mist_intensity)),
        );
        props.insert(
            "audio_intensity".into(),
            IrValue::F64(f64::from(pool.audio_intensity)),
        );
        scene.nodes.insert(
            nid,
            IrNode {
                id: nid,
                name: format!("PlungePoolAnchor_{idx:02}"),
                class_name: "Node3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: props,
                groups: vec![
                    "water".into(),
                    "plunge_pool".into(),
                    "mist_emitter".into(),
                ],
            },
        );
    }

    // 5. Emit MistRainbowAnchor nodes (Sanno Falls epilogue waterfall).
    for (idx, rainbow) in spec.mist_rainbows.iter().enumerate() {
        let nid = next_node_id(&scene);
        let mut props = BTreeMap::new();
        props.insert("position".into(), IrValue::Vec3(rainbow.position));
        props.insert(
            "sun_azimuth_deg".into(),
            IrValue::F64(f64::from(rainbow.sun_azimuth_deg)),
        );
        props.insert(
            "arc_radius_m".into(),
            IrValue::F64(f64::from(rainbow.arc_radius_m)),
        );
        props.insert(
            "mist_intensity".into(),
            IrValue::F64(f64::from(rainbow.mist_intensity)),
        );
        scene.nodes.insert(
            nid,
            IrNode {
                id: nid,
                name: format!("MistRainbowAnchor_{idx:02}"),
                class_name: "Node3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: props,
                groups: vec!["water".into(), "mist_rainbow".into(), "vfx".into()],
            },
        );
    }

    // 6. Emit HydrothermalVentAnchor nodes (Ahto Pacific deep trench updrafts).
    for (idx, vent) in spec.hydrothermal_vents.iter().enumerate() {
        let nid = next_node_id(&scene);
        let mut props = BTreeMap::new();
        props.insert("position".into(), IrValue::Vec3(vent.position));
        props.insert("depth_m".into(), IrValue::F64(f64::from(vent.depth_m)));
        props.insert(
            "updraft_speed_mps".into(),
            IrValue::F64(f64::from(vent.updraft_speed_mps)),
        );
        props.insert(
            "vent_temp_c".into(),
            IrValue::F64(f64::from(vent.vent_temp_c)),
        );
        props.insert(
            "plume_radius_m".into(),
            IrValue::F64(f64::from(vent.plume_radius_m)),
        );
        scene.nodes.insert(
            nid,
            IrNode {
                id: nid,
                name: format!("HydrothermalVent_{idx:02}"),
                class_name: "Area3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: props,
                groups: vec![
                    "water".into(),
                    "hydrothermal_vent".into(),
                    "updraft_plume".into(),
                ],
            },
        );
    }

    // 7. Emit representative hero RockForge & BotanicalTree nodes into the IR scene
    //    (keeps `.fscn` lean while exposing real procedural geometry anchors to the editor & player).
    for rock in spec.rocks.iter().take(8) {
        let nid = next_node_id(&scene);
        let mut props = BTreeMap::new();
        props.insert("position".into(), IrValue::Vec3(rock.position));
        props.insert(
            "rotation_yaw_deg".into(),
            IrValue::F64(f64::from(rock.rotation_yaw_deg)),
        );
        props.insert("radius_m".into(), IrValue::F64(f64::from(rock.radius_m)));
        props.insert("height_m".into(), IrValue::F64(f64::from(rock.height_m)));
        props.insert(
            "rock_archetype".into(),
            IrValue::String(format!("{:?}", rock.archetype)),
        );
        props.insert(
            "triangle_count".into(),
            IrValue::I64(rock.triangle_count as i64),
        );
        props.insert(
            "response_card_id".into(),
            IrValue::I64(i64::from(rock.response_card_id)),
        );
        scene.nodes.insert(
            nid,
            IrNode {
                id: nid,
                name: rock.id.clone(),
                class_name: "Node3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: props,
                groups: vec!["rock_forge".into(), "procedural_geometry".into()],
            },
        );
    }

    for tree in spec.trees.iter().take(8) {
        let nid = next_node_id(&scene);
        let mut props = BTreeMap::new();
        props.insert("position".into(), IrValue::Vec3(tree.position));
        props.insert(
            "rotation_yaw_deg".into(),
            IrValue::F64(f64::from(tree.rotation_yaw_deg)),
        );
        props.insert("scale".into(), IrValue::F64(f64::from(tree.scale)));
        props.insert("species".into(), IrValue::String(tree.species.id().into()));
        props.insert(
            "bark_triangles".into(),
            IrValue::I64(tree.bark_triangles as i64),
        );
        props.insert(
            "canopy_triangles".into(),
            IrValue::I64(tree.canopy_triangles as i64),
        );
        props.insert(
            "tree_hash_hex".into(),
            IrValue::String(format!("{:016x}", tree.tree_hash)),
        );
        scene.nodes.insert(
            nid,
            IrNode {
                id: nid,
                name: tree.id.clone(),
                class_name: "Node3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: props,
                groups: vec!["flora".into(), "botanical_tree".into()],
            },
        );
    }

    Ok(scene)
}

/// Builds a prototype [`BotanicalTreeStats`] for a species preset using real `BotanicalTreeGenerator`.
fn cook_tree_prototype(
    species: TreeSpeciesPreset,
    season: TreeSeasonState,
    maturity: f32,
    seed: u64,
) -> BotanicalTreeStats {
    let mut cfg = BotanicalTreeConfig::for_species(species);
    cfg.season = season;
    cfg.maturity = maturity.clamp(0.2, 1.0);
    // Keep subdivision compact enough for fast headless builds while retaining real Pipe Model geometry.
    cfg.radial_segments = [6, 5, 4, 3];
    let output = BotanicalTreeGenerator::generate(&cfg, seed);
    output.stats
}

/// Builds a prototype `RockForge` mesh and returns `(vertex_count, triangle_count, response_card_id)`.
fn cook_rock_prototype(
    archetype: RockArchetype,
    radius_m: f32,
    height_m: f32,
    seed: u64,
) -> (usize, usize, u16) {
    let mut cfg = RockForgeConfig::preset(archetype, radius_m, height_m, seed);
    cfg.subdivisions = 6;
    let mesh = RockForgeGenerator::build(&cfg).expect("valid RockForge preset config");
    (
        mesh.vertices.len(),
        mesh.indices.len() / 3,
        mesh.response_card_id,
    )
}

/// Runs `rock_forge::generate_rock_cascade`, filters strictly through `SharedGroundField::is_clear_for_prop`,
/// stamps valid soil debris skirts into `ground`, and returns placed outcrops.
#[allow(clippy::too_many_arguments)]
fn place_cleared_rock_cascade(
    prefix: &str,
    ground: &mut SharedGroundField,
    river: Option<&ProceduralRiverGenerator>,
    cascade_cfg: &RockCascadeConfig,
    override_archetype: Option<RockArchetype>,
    proto_counts: (usize, usize, u16),
    max_rocks: usize,
) -> Vec<PlacedRockOutcrop> {
    let cascade = generate_rock_cascade(cascade_cfg, |x, z| {
        let h = ground.sample_height(x, z);
        let normal = ground.sample_normal(x, z);
        let slope_rad = normal.y.clamp(-1.0, 1.0).acos();
        let moisture = ground.sample_moisture(x, z);
        let flow_accum = river.map_or(0.5, |r| {
            let s = r.evaluate_river_terrain_carve(x, z, h);
            if s.is_submerged {
                20.0
            } else if s.is_levee_bank {
                4.0
            } else {
                0.5
            }
        });
        TerrainSampleInput {
            height_m: h,
            normal,
            slope_rad,
            curvature: 0.0,
            flow_accum,
            moisture,
        }
    });

    // Keep only rocks and soil skirts strictly outside riverbeds, trails, and race corridors!
    let cleared_deltas: Vec<_> = cascade
        .height_deltas
        .iter()
        .copied()
        .filter(|d| ground.is_clear_for_prop(d.x, d.z, d.radius_m, river))
        .collect();
    if !cleared_deltas.is_empty() {
        apply_height_deltas_to_grid(
            &mut ground.heights,
            ground.grid_w,
            ground.grid_h,
            ground.bounds_min_xz,
            ground.cell_size_m,
            &cleared_deltas,
        );
        ground.bump_revision();
    }

    let mut placed = Vec::new();
    for rock in cascade.rocks {
        if placed.len() >= max_rocks {
            break;
        }
        if !ground.is_clear_for_prop(rock.position.x, rock.position.z, rock.radius_m, river) {
            continue;
        }
        let ground_y = ground.sample_height(rock.position.x, rock.position.z);
        let (_, yaw, _) = rock.rotation.to_euler(bevy_math::EulerRot::YXZ);
        let arch = override_archetype.unwrap_or(rock.archetype);
        placed.push(PlacedRockOutcrop {
            id: format!("{prefix}_cascade_{:02}", placed.len()),
            archetype: arch,
            position: [rock.position.x, ground_y - rock.radius_m * 0.2, rock.position.z],
            rotation_yaw_deg: yaw.to_degrees(),
            radius_m: rock.radius_m,
            height_m: rock.radius_m * 1.35,
            vertex_count: proto_counts.0,
            triangle_count: proto_counts.1,
            response_card_id: proto_counts.2,
            ground_revision: ground.revision,
        });
    }
    placed
}

// ============================================================================
// 1. Waldaria River Gorge (Multi-Drop River, Plunge Pools, Canopy Trees, Cliffs)
// ============================================================================

/// Cooks the **Waldaria River Gorge** procedural world:
/// - Multi-drop [`ProceduralRiverGenerator`] carving two steep `WaterfallDrop` reaches and
///   emitting real [`PlungePoolAnchor`]s.
/// - [`WorldField`] wet mossy basalt/loam riverbanks vs. dry upland ridge granite/pine needles.
/// - [`RockForgeGenerator`] columnar basalt gorge walls & cleared talus cascade.
/// - [`BotanicalTreeGenerator`] giant canopy trees guaranteed strictly outside riverbeds & trails.
pub fn cook_waldaria_river_gorge() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0x5741_4C44_A101_u64;
    let canopy_trail = GroundCorridor {
        id: "waldaria_gorge_overlook_trail".into(),
        kind: CorridorKind::FootpathTrail,
        half_width_m: 4.5,
        waypoints_xz: vec![[-28.0, 42.0], [-20.0, 12.0], [-18.0, -16.0], [-22.0, -48.0]],
    };

    // Multi-drop 3D river spline descending north-to-south through two sheer waterfall drops!
    let river_points = vec![
        Vec3::new(16.0, 28.0, 52.0),  // Upper Sasquatch headwaters
        Vec3::new(18.0, 26.8, 34.0),  // Approach to Upper Falls crest
        Vec3::new(20.0, 25.5, 22.0),  // Upper Falls lip
        Vec3::new(21.0, 14.5, 14.0),  // Upper WaterfallDrop (11m drop over 8m horizontal -> slope ~0.81)
        Vec3::new(20.0, 13.4, 0.0),   // Mid-gorge plunge & rapids reach
        Vec3::new(22.0, 12.4, -14.0), // Lower Falls lip (slaver log-jam dam crest)
        Vec3::new(24.0, 2.2, -22.0),  // Lower WaterfallDrop (10.2m drop over 8m horizontal -> slope ~0.78)
        Vec3::new(25.0, 1.4, -38.0),  // Lower plunge pool basin
        Vec3::new(23.0, 0.8, -54.0),  // Gorge outflow
    ];
    let river_meta = vec![
        WaterSplineNodeMeta {
            depth: 1.4,
            flow_speed: 2.2,
            river_half_width: 5.5,
            audio_intensity: 0.55,
            turbulence: 0.25,
        },
        WaterSplineNodeMeta {
            depth: 1.6,
            flow_speed: 3.1,
            river_half_width: 6.0,
            audio_intensity: 0.72,
            turbulence: 0.50,
        },
        WaterSplineNodeMeta {
            depth: 1.3,
            flow_speed: 4.5,
            river_half_width: 5.8,
            audio_intensity: 0.90,
            turbulence: 0.78,
        },
        WaterSplineNodeMeta {
            depth: 3.4,
            flow_speed: 5.8,
            river_half_width: 7.2,
            audio_intensity: 1.0,
            turbulence: 0.95,
        },
        WaterSplineNodeMeta {
            depth: 1.8,
            flow_speed: 2.8,
            river_half_width: 6.2,
            audio_intensity: 0.65,
            turbulence: 0.42,
        },
        WaterSplineNodeMeta {
            depth: 1.4,
            flow_speed: 4.2,
            river_half_width: 6.0,
            audio_intensity: 0.88,
            turbulence: 0.75,
        },
        WaterSplineNodeMeta {
            depth: 3.8,
            flow_speed: 6.0,
            river_half_width: 8.0,
            audio_intensity: 1.0,
            turbulence: 0.98,
        },
        WaterSplineNodeMeta {
            depth: 2.6,
            flow_speed: 1.9,
            river_half_width: 7.5,
            audio_intensity: 0.60,
            turbulence: 0.30,
        },
        WaterSplineNodeMeta {
            depth: 1.5,
            flow_speed: 1.4,
            river_half_width: 6.5,
            audio_intensity: 0.45,
            turbulence: 0.18,
        },
    ];
    let river_cfg = ProceduralRiverConfig {
        sample_step_m: 1.5,
        rapids_slope_threshold: 0.08,
        waterfall_slope_threshold: 0.32,
        plunge_pool_radius_scale: 0.85,
        plunge_pool_mist_intensity: 1.25,
        bank_shoulder_width_m: 6.0,
        levee_height_m: 0.5,
        ..Default::default()
    };
    let river = ProceduralRiverGenerator::new(river_points, river_meta, false, river_cfg);

    // Build shared ground field: stepped highland valley sloping down from z=+56 to z=-56 with flanking cliffs.
    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-60.0, -60.0],
        [60.0, 60.0],
        2.0,
        None,
        vec![canopy_trail],
        Vec::new(),
        2.5,
        |x, z| {
            // Base stepped canyon terrace following the river's general drop.
            let upper = smoothstep(10.0, 24.0, z) * 12.5;
            let mid = smoothstep(-26.0, -12.0, z) * 11.5;
            let gorge_wall_w = smoothstep(-26.0, -48.0, x) * 18.0;
            let gorge_wall_e = smoothstep(34.0, 54.0, x) * 20.0;
            let undulation = (x * 0.09).sin() * (z * 0.07).cos() * 1.1;
            let h = 3.0 + upper + mid + gorge_wall_w + gorge_wall_e + undulation;
            let base_moist = (0.32 + 0.18 * (1.0 - smoothstep(0.0, 35.0, (x - 21.0).abs()))).clamp(0.15, 0.75);
            (h, base_moist)
        },
    );
    ground.apply_river_carve(&river);

    // Populate WorldField with wet moss/bank zones vs dry upland granite/pine needles.
    let palette = build_starlight_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: 13.5,
        humidity: 0.78,
        wind_speed_mps: 4.5,
        precip_rate: 0.15,
    };
    let mut world_field = WorldField::new(2.0);
    for gz in 0..ground.grid_h {
        let z = ground.bounds_min_xz[1] + gz as f32 * ground.cell_size_m;
        for gx in 0..ground.grid_w {
            let x = ground.bounds_min_xz[0] + gx as f32 * ground.cell_size_m;
            let h = ground.sample_height(x, z);
            let carve = river.evaluate_river_terrain_carve(x, z, h);
            let coord = world_field.world_to_cell(Vec3::new(x, h, z));
            let cell = if carve.is_submerged {
                WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
                    temperature_c: 10.5,
                    moisture: 1.0,
                    liquid_fraction: 1.0,
                    compaction: 0.1,
                    looseness: 0.9,
                    water_depth_m: carve.channel_depth.max(0.4),
                    response_palette_id: ResponseCardId::SeaFoamWater.as_u16(),
                    semantic_dict_id: ResponseCardId::SeaFoamWater.as_u16(),
                    active_tier: ActiveTier::Hz15,
                    dirty_bits: DIRTY_HYDRO,
                    ..Default::default()
                })
            } else if carve.is_levee_bank || ground.sample_moisture(x, z) > 0.62 {
                // Wet mossy river bank: high moisture + spray film -> slick low friction_mu.
                WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
                    temperature_c: 12.0,
                    moisture: 0.92,
                    liquid_fraction: 0.36,
                    compaction: 0.65,
                    looseness: 0.30,
                    water_depth_m: 0.08,
                    response_palette_id: ResponseCardId::WetBasalt.as_u16(),
                    semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
                    active_tier: ActiveTier::Hz5,
                    dirty_bits: DIRTY_HYDRO,
                    ..Default::default()
                })
            } else {
                // Dry highland ridge granite/pine deck.
                WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
                    temperature_c: 14.5,
                    moisture: 0.08,
                    liquid_fraction: 0.0,
                    compaction: 0.96,
                    looseness: 0.05,
                    water_depth_m: 0.0,
                    response_palette_id: ResponseCardId::Granite.as_u16(),
                    semantic_dict_id: ResponseCardId::Granite.as_u16(),
                    active_tier: ActiveTier::Hz1,
                    ..Default::default()
                })
            };
            world_field.set_cell(coord, cell);
        }
    }

    // Stamp explicit wet mossy plunge-bank & dry granite ridge probes so evaluation is deterministic.
    let wet_probe_pos = Vec3::new(11.0, ground.sample_height(11.0, -24.0), -24.0);
    world_field.set_cell(
        world_field.world_to_cell(wet_probe_pos),
        WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c: 11.5,
            moisture: 0.95,
            liquid_fraction: 0.42,
            compaction: 0.52,
            looseness: 0.35,
            water_depth_m: 0.14,
            response_palette_id: ResponseCardId::WetBasalt.as_u16(),
            semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
            active_tier: ActiveTier::Hz15,
            dirty_bits: DIRTY_HYDRO,
            ..Default::default()
        }),
    );
    let dry_probe_pos = Vec3::new(-38.0, ground.sample_height(-38.0, 26.0), 26.0);
    world_field.set_cell(
        world_field.world_to_cell(dry_probe_pos),
        WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c: 16.0,
            moisture: 0.06,
            liquid_fraction: 0.0,
            compaction: 0.98,
            looseness: 0.02,
            water_depth_m: 0.0,
            response_palette_id: ResponseCardId::Granite.as_u16(),
            semantic_dict_id: ResponseCardId::Granite.as_u16(),
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        }),
    );

    // RockForge columnar basalt gorge cliff walls + cleared cascade.
    let basalt_proto = cook_rock_prototype(RockArchetype::ColumnarBasalt, 4.2, 9.5, seed ^ 0xB45A);
    let mut rocks = Vec::new();
    let gorge_wall_anchors = [
        (-44.0_f32, 34.0_f32, 4.5_f32, 11.0_f32),
        (-46.0, 8.0, 4.8, 12.5),
        (-44.0, -20.0, 4.4, 10.8),
        (-46.0, -44.0, 4.6, 11.2),
        (44.0, 36.0, 4.6, 12.0),
        (46.0, 12.0, 4.8, 13.0),
        (48.0, -16.0, 4.5, 11.5),
        (46.0, -42.0, 4.4, 10.5),
    ];
    for (idx, &(rx, rz, rad, h_rock)) in gorge_wall_anchors.iter().enumerate() {
        if ground.is_clear_for_prop(rx, rz, rad, Some(&river)) {
            let gy = ground.sample_height(rx, rz);
            rocks.push(PlacedRockOutcrop {
                id: format!("waldaria_basalt_wall_{idx:02}"),
                archetype: RockArchetype::ColumnarBasalt,
                position: [rx, gy - 0.8, rz],
                rotation_yaw_deg: (idx as f32) * 41.0,
                radius_m: rad,
                height_m: h_rock,
                vertex_count: basalt_proto.0,
                triangle_count: basalt_proto.1,
                response_card_id: basalt_proto.2,
                ground_revision: ground.revision,
            });
        }
    }
    let cascade_rocks = place_cleared_rock_cascade(
        "waldaria_gorge",
        &mut ground,
        Some(&river),
        &RockCascadeConfig {
            bounds_min_xz: [-52.0, -52.0],
            bounds_max_xz: [52.0, 52.0],
            sample_step_m: 10.0,
            cliff_slope_min_rad: 0.36,
            seed: seed ^ 0xCA5C,
            ..Default::default()
        },
        None,
        basalt_proto,
        16,
    );
    rocks.extend(cascade_rocks);

    // Giant canopy trees via pcg_botanical_tree, guaranteed strictly outside river channel & trail.
    let pine_stats = cook_tree_prototype(
        TreeSpeciesPreset::AlpinePine,
        TreeSeasonState::Summer,
        1.0,
        seed ^ 0x72EE_01,
    );
    let oak_stats = cook_tree_prototype(
        TreeSpeciesPreset::UrbanStreetOak,
        TreeSeasonState::Summer,
        1.0,
        seed ^ 0x72EE_02,
    );
    let mut rng = SeedTreeRng::from_seed(seed ^ 0xF10A_1111);
    let mut trees = Vec::new();
    for attempt in 0..96 {
        if trees.len() >= 24 {
            break;
        }
        let tx = rng.range_f32(-48.0, 48.0);
        let tz = rng.range_f32(-48.0, 48.0);
        let trunk_r = rng.range_f32(1.4, 2.2);
        if !ground.is_clear_for_prop(tx, tz, trunk_r, Some(&river)) {
            continue;
        }
        // Keep canopy trees off vertical cliffs so roots seat cleanly.
        if ground.sample_slope_rad(tx, tz) > 0.65 {
            continue;
        }
        let use_pine = attempt % 3 != 0;
        let (species, stats) = if use_pine {
            (TreeSpeciesPreset::AlpinePine, &pine_stats)
        } else {
            (TreeSpeciesPreset::UrbanStreetOak, &oak_stats)
        };
        let gy = ground.sample_height(tx, tz);
        trees.push(PlacedBotanicalTree {
            id: format!("waldaria_canopy_tree_{:02}", trees.len()),
            species,
            position: [tx, gy, tz],
            rotation_yaw_deg: rng.range_f32(0.0, 360.0),
            scale: rng.range_f32(1.35, 2.10),
            trunk_radius_m: trunk_r,
            bark_triangles: stats.bark_triangle_count,
            canopy_triangles: stats.canopy_triangle_count,
            tree_hash: stats.deterministic_hash,
            ground_revision: ground.revision,
        });
    }

    let plunge_pools = river.plunge_pool_anchors().to_vec();
    let crossings = river.crossing_candidates().to_vec();
    let area_package = build_waldaria_gorge_package(&ground, &plunge_pools);
    let ir_scene = build_enriched_procedural_ir_scene(
        &area_package,
        &ProceduralSceneEnrichment {
            solar_time_hours: 9.2,
            day_of_year: 142.0,
            latitude_deg: 45.5,
            turbidity: 3.2,
            fog_density: 0.011,
            wetness: 0.78,
            noir_mist: true,
            ocean_node: Some(OceanWaterNodeSpec {
                name: "WaldariaMultiDropRiver".into(),
                position: [21.0, 2.0, -18.0],
                swell_height: 0.45,
                choppiness: 0.95,
                wind_speed: 7.5,
                foam_threshold: 0.40,
                jerlov_turbidity: 0.24,
                depth_min_m: -3.8,
                authority: "ProceduralRiverGenerator+neptune",
                extra_groups: &["procedural_river", "waterfall_plunge"],
            }),
            water_biome: Some(WaterBiomeKind::WaldariaRiverRapids),
            ground: &ground,
            world_field: &world_field,
            plunge_pools: &plunge_pools,
            mist_rainbows: &[],
            hydrothermal_vents: &[],
            rocks: &rocks,
            trees: &trees,
        },
    )?;

    Ok(ProceduralPlanetCook {
        world_id: "waldaria_river_gorge",
        display_name: "Waldaria River Gorge",
        scene_rel_path: None,
        water_biome: Some(WaterBiomeKind::WaldariaRiverRapids),
        ground,
        river: Some(river),
        plunge_pools,
        crossings,
        mist_rainbows: Vec::new(),
        hydrothermal_vents: Vec::new(),
        world_field,
        response_palette: palette,
        response_env,
        wet_probe_pos,
        dry_probe_pos,
        rocks,
        trees,
        water_state: WaterGameplayState::new(),
        area_package,
        ir_scene,
    })
}

fn build_waldaria_gorge_package(
    ground: &SharedGroundField,
    plunge_pools: &[PlungePoolAnchor],
) -> FmodAreaPackage {
    let upper_y = ground.sample_height(-20.0, 24.0);
    let mid_y = ground.sample_height(-18.0, -2.0);
    let lower_y = plunge_pools
        .last()
        .map_or(2.0, |p| p.position.y);

    let rooms = vec![
        RoomLayoutEntry {
            room_id: "upper_falls_overlook".into(),
            kit_asset: "res://assets/kits/waldaria/gorge_overlook.kit.json".into(),
            position: [-20.0, upper_y, 24.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [14.0, 6.0, 14.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "mid_gorge_terrace".into(),
            kit_asset: "res://assets/kits/waldaria/mid_gorge_terrace.kit.json".into(),
            position: [-18.0, mid_y, -4.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [14.0, 6.0, 14.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "lower_plunge_basin".into(),
            kit_asset: "res://assets/kits/waldaria/lower_plunge_basin.kit.json".into(),
            position: [14.0, lower_y, -34.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [16.0, 6.0, 16.0],
            planar_reflection: true,
        },
    ];
    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "upper_falls_overlook", "mid_gorge_terrace");
    link_rooms(&mut visibility, "mid_gorge_terrace", "lower_plunge_basin");

    let mut walkmesh = Vec::new();
    flat_room_walkmesh(
        &mut walkmesh,
        "upper_falls_overlook",
        [-20.0, upper_y, 24.0],
        14.0,
        14.0,
        WalkmeshSurfaceKind::Wood,
    );
    flat_room_walkmesh(
        &mut walkmesh,
        "mid_gorge_terrace",
        [-18.0, mid_y, -4.0],
        14.0,
        14.0,
        WalkmeshSurfaceKind::Walk,
    );
    flat_room_walkmesh(
        &mut walkmesh,
        "lower_plunge_basin",
        [14.0, lower_y, -34.0],
        16.0,
        16.0,
        WalkmeshSurfaceKind::Water,
    );

    let placements = vec![
        make_placement(
            "wp_waldaria_gorge_spawn",
            "upper_falls_overlook",
            AreaPlacementKind::Waypoint,
            "wp_waldaria_gorge_spawn",
            None,
            [-20.0, upper_y, 28.0],
            180.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_gorge_hero",
            "upper_falls_overlook",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [-20.0, upper_y, 24.0],
            180.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "npc_bramble_gorge_scout",
            "mid_gorge_terrace",
            AreaPlacementKind::Npc,
            "sasquatch_ally",
            Some("res://assets/characters/bramble_sasquatch.glb"),
            [-16.0, mid_y, -4.0],
            90.0,
            &["companion", "sasquatch", "npc"],
        ),
    ];

    FmodAreaPackage {
        module_id: "waldaria_river_gorge".into(),
        display_name_id: "planet_waldaria".into(),
        sky_preset: "waldaria_emerald_mist".into(),
        music_stem_manifest: "res://assets/audio/stems/waldaria_gorge_rapids.stems.json".into(),
        default_spawn_waypoint: "wp_waldaria_gorge_spawn".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    }
}

// ============================================================================
// 2. Sanno Falls Valley (Earth Homeworld Epilogue Waterfall + Mist Rainbow + Flora)
// ============================================================================

/// Cooks the **Sanno Falls Valley** procedural world (Earth Homeworld epilogue):
/// - [`ProceduralRiverGenerator`] sheer Sanno Falls cliff drop + plunge pool + [`MistRainbowAnchor`].
/// - Starlight Valley shared ground field + meadow footpath corridor.
/// - [`WorldField`] mist-slick plunge rocks vs. warm dry meadow granite/loam.
/// - [`RockForgeGenerator`] waterfall escarpment & mossy bank boulders + [`BotanicalTreeGenerator`]
///   willow, maple, and oak valley flora guaranteed outside riverbed & valley path.
pub fn cook_sanno_falls_valley() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0x5341_4E4E_0F41_u64;
    let valley_path = GroundCorridor {
        id: "starlight_valley_meadow_path".into(),
        kind: CorridorKind::FootpathTrail,
        half_width_m: 4.5,
        waypoints_xz: vec![[-30.0, -42.0], [-22.0, -18.0], [-18.0, 6.0], [-24.0, 34.0]],
    };

    // Sanno Falls 3D river spline: upland Starlight stream plunging 18m over the basalt lip into
    // the sunlit Sanno Falls pool and meandering gently across the epilogue meadow.
    let river_points = vec![
        Vec3::new(8.0, 24.5, 52.0),   // High alpine Starlight creek
        Vec3::new(6.0, 23.2, 34.0),   // Approach to Sanno Falls lip
        Vec3::new(4.0, 22.0, 20.0),   // Sanno Falls crest
        Vec3::new(4.0, 4.8, 10.0),    // Sheer WaterfallDrop (17.2m drop over 10m horizontal -> slope ~0.86)
        Vec3::new(5.0, 4.0, -6.0),    // Sanno Plunge Pool basin
        Vec3::new(9.0, 3.4, -24.0),   // Calm meadow reflection stream
        Vec3::new(14.0, 2.8, -48.0),  // Valley outlet
    ];
    let river_meta = vec![
        WaterSplineNodeMeta {
            depth: 1.1,
            flow_speed: 1.8,
            river_half_width: 4.8,
            audio_intensity: 0.45,
            turbulence: 0.20,
        },
        WaterSplineNodeMeta {
            depth: 1.2,
            flow_speed: 2.6,
            river_half_width: 5.2,
            audio_intensity: 0.65,
            turbulence: 0.45,
        },
        WaterSplineNodeMeta {
            depth: 1.1,
            flow_speed: 4.2,
            river_half_width: 5.5,
            audio_intensity: 0.92,
            turbulence: 0.80,
        },
        WaterSplineNodeMeta {
            depth: 4.2,
            flow_speed: 5.6,
            river_half_width: 9.0,
            audio_intensity: 1.0,
            turbulence: 0.95,
        },
        WaterSplineNodeMeta {
            depth: 2.8,
            flow_speed: 1.2,
            river_half_width: 8.5,
            audio_intensity: 0.70,
            turbulence: 0.28,
        },
        WaterSplineNodeMeta {
            depth: 0.8,
            flow_speed: 0.9,
            river_half_width: 5.2,
            audio_intensity: 0.35,
            turbulence: 0.12,
        },
        WaterSplineNodeMeta {
            depth: 0.7,
            flow_speed: 0.8,
            river_half_width: 5.0,
            audio_intensity: 0.30,
            turbulence: 0.10,
        },
    ];
    let river_cfg = ProceduralRiverConfig {
        sample_step_m: 1.5,
        rapids_slope_threshold: 0.08,
        waterfall_slope_threshold: 0.34,
        plunge_pool_radius_scale: 0.95,
        plunge_pool_mist_intensity: 1.45,
        bank_shoulder_width_m: 5.5,
        levee_height_m: 0.35,
        ..Default::default()
    };
    let river = ProceduralRiverGenerator::new(river_points, river_meta, false, river_cfg);

    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-58.0, -58.0],
        [58.0, 58.0],
        2.0,
        None,
        vec![valley_path],
        Vec::new(),
        2.2,
        |x, z| {
            // Northern basalt escarpment rising steeply behind Sanno Falls; open sunlit meadow south.
            let escarpment = smoothstep(8.0, 22.0, z) * 19.0;
            let valley_bowl = smoothstep(26.0, 56.0, x.abs()) * 9.5;
            let meadow_roll = (x * 0.06).sin() * (z * 0.08).cos() * 0.85;
            let h = 4.5 + escarpment + valley_bowl + meadow_roll;
            let moist = (0.35 + 0.25 * (1.0 - smoothstep(0.0, 26.0, (x - 6.0).abs()))).clamp(0.18, 0.8);
            (h, moist)
        },
    );
    ground.apply_river_carve(&river);

    let plunge_pools = river.plunge_pool_anchors().to_vec();
    let crossings = river.crossing_candidates().to_vec();

    // Anchor an optical MistRainbow downstream of the primary Sanno Falls plunge pool!
    let mist_rainbows: Vec<MistRainbowAnchor> = plunge_pools
        .iter()
        .map(|pool| {
            let spray_pos = pool.position
                + Vec3::new(
                    pool.downstream_tangent.x * 6.5,
                    3.2,
                    pool.downstream_tangent.z * 6.5,
                );
            MistRainbowAnchor {
                position: spray_pos.to_array(),
                sun_azimuth_deg: 218.0,
                arc_radius_m: (pool.pool_radius_m * 1.15).max(8.5),
                mist_intensity: pool.mist_intensity,
                source_plunge_station: pool.station_index,
            }
        })
        .collect();

    // WorldField: wet mist-soaked plunge rocks vs warm dry Starlight Valley stone/meadow.
    let palette = build_starlight_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: 20.5,
        humidity: 0.62,
        wind_speed_mps: 2.8,
        precip_rate: 0.0,
    };
    let mut world_field = WorldField::new(2.0);
    for gz in 0..ground.grid_h {
        let z = ground.bounds_min_xz[1] + gz as f32 * ground.cell_size_m;
        for gx in 0..ground.grid_w {
            let x = ground.bounds_min_xz[0] + gx as f32 * ground.cell_size_m;
            let h = ground.sample_height(x, z);
            let carve = river.evaluate_river_terrain_carve(x, z, h);
            let coord = world_field.world_to_cell(Vec3::new(x, h, z));
            let cell = if carve.is_submerged {
                WorldFieldCell32::with_card(ResponseCardId::SeaFoamWater, 14.0)
            } else if carve.is_levee_bank {
                WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
                    temperature_c: 16.0,
                    moisture: 0.88,
                    liquid_fraction: 0.34,
                    compaction: 0.60,
                    looseness: 0.25,
                    water_depth_m: 0.06,
                    response_palette_id: ResponseCardId::WetBasalt.as_u16(),
                    semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
                    active_tier: ActiveTier::Hz5,
                    dirty_bits: DIRTY_HYDRO,
                    ..Default::default()
                })
            } else {
                WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
                    temperature_c: 21.5,
                    moisture: 0.14,
                    liquid_fraction: 0.0,
                    compaction: 0.90,
                    looseness: 0.08,
                    water_depth_m: 0.0,
                    response_palette_id: ResponseCardId::Granite.as_u16(),
                    semantic_dict_id: ResponseCardId::Granite.as_u16(),
                    active_tier: ActiveTier::Hz1,
                    ..Default::default()
                })
            };
            world_field.set_cell(coord, cell);
        }
    }

    let wet_probe_pos = plunge_pools
        .first()
        .map_or(Vec3::new(-4.0, 4.5, 4.0), |p| {
            Vec3::new(p.position.x - 8.0, p.position.y + 0.3, p.position.z)
        });
    world_field.set_cell(
        world_field.world_to_cell(wet_probe_pos),
        WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c: 15.0,
            moisture: 0.94,
            liquid_fraction: 0.40,
            compaction: 0.56,
            looseness: 0.22,
            water_depth_m: 0.12,
            response_palette_id: ResponseCardId::WetBasalt.as_u16(),
            semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
            active_tier: ActiveTier::Hz15,
            dirty_bits: DIRTY_HYDRO,
            ..Default::default()
        }),
    );
    let dry_probe_pos = Vec3::new(-32.0, ground.sample_height(-32.0, -24.0), -24.0);
    world_field.set_cell(
        world_field.world_to_cell(dry_probe_pos),
        WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c: 22.0,
            moisture: 0.08,
            liquid_fraction: 0.0,
            compaction: 0.96,
            looseness: 0.04,
            water_depth_m: 0.0,
            response_palette_id: ResponseCardId::Granite.as_u16(),
            semantic_dict_id: ResponseCardId::Granite.as_u16(),
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        }),
    );

    // RockForge waterfall escarpment ledges & cleared valley outcrops.
    let granite_proto = cook_rock_prototype(RockArchetype::BlockyGranite, 3.6, 7.5, seed ^ 0x6AA1);
    let mut rocks = Vec::new();
    let escarpment_anchors = [
        (-12.0_f32, 22.0_f32, 4.0_f32, 8.5_f32),
        (22.0, 22.0, 4.2, 9.0),
        (32.0, 14.0, 3.8, 7.2),
        (-36.0, 16.0, 3.6, 6.8),
        (36.0, -14.0, 3.0, 5.2),
        (-42.0, -28.0, 3.2, 5.0),
    ];
    for (idx, &(rx, rz, rad, rh)) in escarpment_anchors.iter().enumerate() {
        if ground.is_clear_for_prop(rx, rz, rad, Some(&river)) {
            let gy = ground.sample_height(rx, rz);
            rocks.push(PlacedRockOutcrop {
                id: format!("sanno_escarpment_rock_{idx:02}"),
                archetype: RockArchetype::BlockyGranite,
                position: [rx, gy - 0.6, rz],
                rotation_yaw_deg: (idx as f32) * 55.0,
                radius_m: rad,
                height_m: rh,
                vertex_count: granite_proto.0,
                triangle_count: granite_proto.1,
                response_card_id: granite_proto.2,
                ground_revision: ground.revision,
            });
        }
    }
    let cascade_rocks = place_cleared_rock_cascade(
        "sanno_valley",
        &mut ground,
        Some(&river),
        &RockCascadeConfig {
            bounds_min_xz: [-50.0, -50.0],
            bounds_max_xz: [50.0, 50.0],
            sample_step_m: 10.0,
            cliff_slope_min_rad: 0.38,
            seed: seed ^ 0x5A00,
            ..Default::default()
        },
        None,
        granite_proto,
        12,
    );
    rocks.extend(cascade_rocks);

    // Epilogue meadow flora: WeepingWillow, JapaneseMaple (SpringBlossom), and UrbanStreetOak.
    let willow_stats = cook_tree_prototype(
        TreeSpeciesPreset::WeepingWillow,
        TreeSeasonState::Summer,
        0.95,
        seed ^ 0xF001,
    );
    let maple_stats = cook_tree_prototype(
        TreeSpeciesPreset::JapaneseMaple,
        TreeSeasonState::SpringBlossom,
        0.90,
        seed ^ 0xF002,
    );
    let oak_stats = cook_tree_prototype(
        TreeSpeciesPreset::UrbanStreetOak,
        TreeSeasonState::Summer,
        1.0,
        seed ^ 0xF003,
    );

    let mut rng = SeedTreeRng::from_seed(seed ^ 0x5A11_72EE);
    let mut trees = Vec::new();
    for attempt in 0..96 {
        if trees.len() >= 22 {
            break;
        }
        let tx = rng.range_f32(-46.0, 46.0);
        let tz = rng.range_f32(-46.0, 42.0);
        let trunk_r = rng.range_f32(1.0, 1.7);
        if !ground.is_clear_for_prop(tx, tz, trunk_r, Some(&river)) {
            continue;
        }
        if ground.sample_slope_rad(tx, tz) > 0.55 {
            continue;
        }
        let (species, stats) = match attempt % 3 {
            0 => (TreeSpeciesPreset::WeepingWillow, &willow_stats),
            1 => (TreeSpeciesPreset::JapaneseMaple, &maple_stats),
            _ => (TreeSpeciesPreset::UrbanStreetOak, &oak_stats),
        };
        let gy = ground.sample_height(tx, tz);
        trees.push(PlacedBotanicalTree {
            id: format!("sanno_meadow_tree_{:02}", trees.len()),
            species,
            position: [tx, gy, tz],
            rotation_yaw_deg: rng.range_f32(0.0, 360.0),
            scale: rng.range_f32(0.95, 1.45),
            trunk_radius_m: trunk_r,
            bark_triangles: stats.bark_triangle_count,
            canopy_triangles: stats.canopy_triangle_count,
            tree_hash: stats.deterministic_hash,
            ground_revision: ground.revision,
        });
    }

    let mut water_state = WaterGameplayState::new();
    if let Some(pool) = plunge_pools.first() {
        water_state.emit_cymatic_calming_pulse(pool.position, 0.85);
    }

    let area_package = build_sanno_falls_package(&ground, &plunge_pools);
    let ir_scene = build_enriched_procedural_ir_scene(
        &area_package,
        &ProceduralSceneEnrichment {
            solar_time_hours: 16.8,
            day_of_year: 168.0,
            latitude_deg: 36.2,
            turbidity: 2.1,
            fog_density: 0.007,
            wetness: 0.64,
            noir_mist: false,
            ocean_node: Some(OceanWaterNodeSpec {
                name: "SannoFallsProceduralPlunge".into(),
                position: [5.0, 4.0, -4.0],
                swell_height: 0.32,
                choppiness: 0.72,
                wind_speed: 5.5,
                foam_threshold: 0.38,
                jerlov_turbidity: 0.18,
                depth_min_m: -4.2,
                authority: "ProceduralRiverGenerator+neptune",
                extra_groups: &["procedural_river", "waterfall_plunge", "mist_rainbow"],
            }),
            water_biome: Some(WaterBiomeKind::SannoFallsPlunge),
            ground: &ground,
            world_field: &world_field,
            plunge_pools: &plunge_pools,
            mist_rainbows: &mist_rainbows,
            hydrothermal_vents: &[],
            rocks: &rocks,
            trees: &trees,
        },
    )?;

    Ok(ProceduralPlanetCook {
        world_id: "sanno_falls_valley",
        display_name: "Earth Homeworld — Sanno Falls Valley",
        scene_rel_path: Some("scenes/sanno_falls_valley.fscn"),
        water_biome: Some(WaterBiomeKind::SannoFallsPlunge),
        ground,
        river: Some(river),
        plunge_pools,
        crossings,
        mist_rainbows,
        hydrothermal_vents: Vec::new(),
        world_field,
        response_palette: palette,
        response_env,
        wet_probe_pos,
        dry_probe_pos,
        rocks,
        trees,
        water_state,
        area_package,
        ir_scene,
    })
}

fn build_sanno_falls_package(
    ground: &SharedGroundField,
    plunge_pools: &[PlungePoolAnchor],
) -> FmodAreaPackage {
    let meadow_y = ground.sample_height(-22.0, -24.0);
    let overlook_y = ground.sample_height(-20.0, 2.0);
    let crest_y = ground.sample_height(-22.0, 30.0);
    let pool_pos = plunge_pools
        .first()
        .map_or([5.0, 4.0, 2.0], |p| p.position.to_array());

    let rooms = vec![
        RoomLayoutEntry {
            room_id: "starlight_meadow_landing".into(),
            kit_asset: "res://assets/kits/earth_sanno/meadow_landing.kit.json".into(),
            position: [-22.0, meadow_y, -26.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [14.0, 6.0, 14.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "rainbow_overlook_terrace".into(),
            kit_asset: "res://assets/kits/earth_sanno/rainbow_overlook.kit.json".into(),
            position: [-20.0, overlook_y, 2.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [12.0, 6.0, 12.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "sanno_plunge_basin".into(),
            kit_asset: "res://assets/kits/earth_sanno/sanno_plunge_pool.kit.json".into(),
            position: [pool_pos[0], pool_pos[1], pool_pos[2] - 4.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [14.0, 8.0, 14.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "upper_cliff_shrine".into(),
            kit_asset: "res://assets/kits/earth_sanno/cliff_shrine.kit.json".into(),
            position: [-22.0, crest_y, 30.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [12.0, 6.0, 12.0],
            planar_reflection: false,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(
        &mut visibility,
        "starlight_meadow_landing",
        "rainbow_overlook_terrace",
    );
    link_rooms(
        &mut visibility,
        "rainbow_overlook_terrace",
        "sanno_plunge_basin",
    );
    link_rooms(
        &mut visibility,
        "rainbow_overlook_terrace",
        "upper_cliff_shrine",
    );
    link_rooms(
        &mut visibility,
        "sanno_plunge_basin",
        "upper_cliff_shrine",
    );

    let mut walkmesh = Vec::new();
    flat_room_walkmesh(
        &mut walkmesh,
        "starlight_meadow_landing",
        [-22.0, meadow_y, -26.0],
        14.0,
        14.0,
        WalkmeshSurfaceKind::Walk,
    );
    flat_room_walkmesh(
        &mut walkmesh,
        "rainbow_overlook_terrace",
        [-20.0, overlook_y, 2.0],
        12.0,
        12.0,
        WalkmeshSurfaceKind::Walk,
    );
    flat_room_walkmesh(
        &mut walkmesh,
        "sanno_plunge_basin",
        [pool_pos[0], pool_pos[1], pool_pos[2] - 4.0],
        14.0,
        14.0,
        WalkmeshSurfaceKind::Water,
    );
    flat_room_walkmesh(
        &mut walkmesh,
        "upper_cliff_shrine",
        [-22.0, crest_y, 30.0],
        12.0,
        12.0,
        WalkmeshSurfaceKind::Walk,
    );

    let mut return_dove = make_placement(
        "trans_return_dove_sanno",
        "starlight_meadow_landing",
        AreaPlacementKind::ModuleTransition,
        "ship_home",
        Some("res://assets/kits/platinum_dove/meadow_pad.kit.json"),
        [-22.0, meadow_y, -36.0],
        0.0,
        &["module_transition", "ship_return"],
    );
    return_dove.target_module = Some("platinum_dove".into());
    return_dove.target_waypoint = Some("wp_dove_boarding_ramp".into());

    let placements = vec![
        make_placement(
            "wp_sanno_meadow_arrival",
            "starlight_meadow_landing",
            AreaPlacementKind::Waypoint,
            "wp_sanno_meadow_arrival",
            None,
            [-22.0, meadow_y, -28.0],
            0.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_sanno_hero",
            "starlight_meadow_landing",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [-22.0, meadow_y, -24.0],
            0.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "npc_synergy_sanno_epilogue",
            "rainbow_overlook_terrace",
            AreaPlacementKind::Npc,
            "companion_synergy",
            Some("res://assets/personas/synergy.persona.json"),
            [-18.0, overlook_y, 2.0],
            -90.0,
            &["companion", "npc"],
        ),
        make_placement(
            "placeable_starlight_guitar_stand",
            "upper_cliff_shrine",
            AreaPlacementKind::Placeable,
            "placeable_starlight_guitar_stand",
            Some("res://assets/props/starlight_amp_shrine.mesh.json"),
            [-22.0, crest_y, 32.0],
            180.0,
            &["epilogue_shrine", "interactive"],
        ),
        make_placement(
            "cam_sanno_falls_vista",
            "rainbow_overlook_terrace",
            AreaPlacementKind::CameraAnchor,
            "cam_sanno_falls_vista",
            None,
            [-16.0, overlook_y + 3.2, -2.0],
            -60.0,
            &["camera_anchor"],
        ),
        return_dove,
    ];

    FmodAreaPackage {
        module_id: "sanno_falls_valley".into(),
        display_name_id: "planet_earth".into(),
        sky_preset: "sanno_golden_epilogue".into(),
        music_stem_manifest: "res://assets/audio/stems/sanno_falls_epilogue.stems.json".into(),
        default_spawn_waypoint: "wp_sanno_meadow_arrival".into(),
        combat_allowed: false,
        rooms,
        visibility,
        walkmesh,
        placements,
    }
}

// ============================================================================
// 3. Ahto Pacific Arcology (Manaan Deep Ocean, 0m -> -32m Trench, Reef Clearances, Vents)
// ============================================================================

/// Cooks the **Ahto Pacific Arcology** procedural world (Manaan-parity deep ocean):
/// - `WaterBiomeKind::AhtoDeepOcean` with Neptune depth profile from `0.0 m` white-marble
///   arcology plaza deck down to `-32.0 m` sunken galleon trench.
/// - Kelp/reef clearance zones keeping plaza foundations, submarine dock lanes, and trench
///   approaches clear of reef rock spires.
/// - Hydrothermal vent plunge/updraft anchors (`HydrothermalVentAnchor`) with live thermal
///   plumes injected into `WorldField` via `PhysTalkCommand::InjectHeat`.
/// - `WorldField` wet ocean-spray pier vs. dry elevated plaza marble (`Granite`) grip contrast.
pub fn cook_ahto_pacific_arcology() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0x4148_544F_0CEA_u64;

    let plaza_promenade = GroundCorridor {
        id: "ahto_plaza_concourse".into(),
        kind: CorridorKind::ArcologyPromenade,
        half_width_m: 8.5,
        waypoints_xz: vec![[0.0, 40.0], [0.0, 12.0], [0.0, -14.0]],
    };
    let trench_lane = GroundCorridor {
        id: "galleon_trench_approach_lane".into(),
        kind: CorridorKind::GalleonTrenchLane,
        half_width_m: 9.0,
        waypoints_xz: vec![[0.0, -18.0], [0.0, -40.0], [0.0, -64.0]],
    };
    let reef_clearances = vec![
        ReefClearanceZone {
            id: "ahto_central_plaza_foundation".into(),
            center_xz: [0.0, 20.0],
            radius_m: 22.0,
            purpose: "Keep main arcology marble plaza & landing deck clear of reef spires".into(),
        },
        ReefClearanceZone {
            id: "sub_dock_mooring_basin".into(),
            center_xz: [0.0, -10.0],
            radius_m: 14.0,
            purpose: "Keep bathysphere descent well unobstructed".into(),
        },
        ReefClearanceZone {
            id: "galleon_wreck_trench_floor".into(),
            center_xz: [0.0, -50.0],
            radius_m: 16.0,
            purpose: "Keep sunken galleon Echo Relay trench floor clear for dive combat".into(),
        },
    ];

    // Neptune bathymetry: 0.0m arcology deck at z >= +10 -> -4m lagoon shelf -> -14m kelp terrace -> -32.0m trench!
    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-68.0, -72.0],
        [68.0, 56.0],
        2.0,
        Some(0.0),
        vec![plaza_promenade, trench_lane],
        reef_clearances,
        0.0,
        |x, z| {
            let plaza_dist = Vec2::new(x, z - 20.0).length();
            if plaza_dist <= 20.0 {
                // Smooth 0.0m..+0.6m white arcology deck above Neptune datum.
                let rim = smoothstep(20.0, 15.0, plaza_dist);
                return (0.0 + rim * 0.4, 0.15 + (1.0 - rim) * 0.65);
            }
            // Bathymetric drop southward from lagoon shelf (-4m) into the -32m galleon trench.
            let shelf_drop = smoothstep(14.0, -4.0, z) * -6.0;
            let kelp_drop = smoothstep(-4.0, -26.0, z) * -10.0;
            let trench_drop = smoothstep(-26.0, -50.0, z) * -16.0;
            let trench_focus = 1.0 - smoothstep(10.0, 42.0, x.abs());
            let reef_ripple = (x * 0.11).sin() * (z * 0.09).cos() * 0.9 * (1.0 - trench_focus);
            // Clamp exactly to [-32.0, 0.4] so the trench bottoms cleanly at -32.0m.
            let depth = (shelf_drop + kelp_drop + trench_drop * (0.55 + 0.45 * trench_focus) + reef_ripple)
                .clamp(-32.0, 0.0);
            (depth, 1.0)
        },
    );

    // Guarantee exact -32.0m trench floor anchor & 0.0m plaza deck datum in the shared grid.
    for gz in 0..ground.grid_h {
        let z = ground.bounds_min_xz[1] + gz as f32 * ground.cell_size_m;
        for gx in 0..ground.grid_w {
            let x = ground.bounds_min_xz[0] + gx as f32 * ground.cell_size_m;
            if x.abs() <= 6.0 && (-56.0..=-46.0).contains(&z) {
                ground.heights[gz * ground.grid_w + gx] = -32.0;
            }
        }
    }
    ground.bump_revision();

    // Hydrothermal vent plunge/updraft anchors along the deep galleon trench walls.
    let hydrothermal_vents = vec![
        HydrothermalVentAnchor {
            position: [-12.0, ground.sample_height(-12.0, -44.0), -44.0],
            depth_m: -ground.sample_height(-12.0, -44.0),
            updraft_speed_mps: 6.4,
            vent_temp_c: 285.0,
            plume_radius_m: 5.5,
        },
        HydrothermalVentAnchor {
            position: [12.0, ground.sample_height(12.0, -52.0), -52.0],
            depth_m: -ground.sample_height(12.0, -52.0),
            updraft_speed_mps: 7.2,
            vent_temp_c: 315.0,
            plume_radius_m: 6.0,
        },
        HydrothermalVentAnchor {
            position: [0.0, -32.0, -58.0],
            depth_m: 32.0,
            updraft_speed_mps: 8.1,
            vent_temp_c: 340.0,
            plume_radius_m: 6.5,
        },
    ];

    // WorldField: wet ocean shore / pier spray deck + deep seabed + hydrothermal heat + dry plaza marble.
    let palette = build_starlight_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: 19.0,
        humidity: 0.82,
        wind_speed_mps: 9.5,
        precip_rate: 0.05,
    };
    let mut world_field = WorldField::new(2.0);
    for gz in 0..ground.grid_h {
        let z = ground.bounds_min_xz[1] + gz as f32 * ground.cell_size_m;
        for gx in 0..ground.grid_w {
            let x = ground.bounds_min_xz[0] + gx as f32 * ground.cell_size_m;
            let h = ground.sample_height(x, z);
            let coord = world_field.world_to_cell(Vec3::new(x, h, z));
            let cell = if h < -0.25 {
                WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
                    temperature_c: (16.0 + (h / 32.0) * 11.0).max(4.0),
                    moisture: 1.0,
                    liquid_fraction: 1.0,
                    compaction: 0.15,
                    looseness: 0.85,
                    water_depth_m: (-h).min(50.0),
                    response_palette_id: ResponseCardId::SeaFoamWater.as_u16(),
                    semantic_dict_id: ResponseCardId::SeaFoamWater.as_u16(),
                    active_tier: ActiveTier::Hz15,
                    dirty_bits: DIRTY_HYDRO,
                    ..Default::default()
                })
            } else {
                // Arcology marble plaza deck (dry interior vs wet outer spray rim).
                let plaza_r = Vec2::new(x, z - 20.0).length();
                if plaza_r > 15.0 {
                    WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
                        temperature_c: 18.0,
                        moisture: 0.90,
                        liquid_fraction: 0.40,
                        compaction: 0.92,
                        looseness: 0.04,
                        water_depth_m: 0.08,
                        response_palette_id: ResponseCardId::WetBasalt.as_u16(),
                        semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
                        active_tier: ActiveTier::Hz15,
                        dirty_bits: DIRTY_HYDRO,
                        ..Default::default()
                    })
                } else {
                    WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
                        temperature_c: 21.0,
                        moisture: 0.05,
                        liquid_fraction: 0.0,
                        compaction: 0.98,
                        looseness: 0.01,
                        water_depth_m: 0.0,
                        response_palette_id: ResponseCardId::Granite.as_u16(),
                        semantic_dict_id: ResponseCardId::Granite.as_u16(),
                        active_tier: ActiveTier::Hz1,
                        ..Default::default()
                    })
                }
            };
            world_field.set_cell(coord, cell);
        }
    }

    // Inject real hydrothermal plume heat into WorldField at each vent anchor!
    for vent in &hydrothermal_vents {
        world_field.apply_command(&PhysTalkCommand::InjectHeat {
            center: Vec3::from_array(vent.position),
            radius_m: vent.plume_radius_m,
            delta_temp_c: vent.vent_temp_c,
            max_temp_c: 360.0,
        });
    }

    let wet_probe_pos = Vec3::new(17.0, ground.sample_height(17.0, 20.0), 20.0);
    world_field.set_cell(
        world_field.world_to_cell(wet_probe_pos),
        WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c: 17.5,
            moisture: 0.94,
            liquid_fraction: 0.45,
            compaction: 0.90,
            looseness: 0.05,
            water_depth_m: 0.14,
            response_palette_id: ResponseCardId::WetBasalt.as_u16(),
            semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
            active_tier: ActiveTier::Hz15,
            dirty_bits: DIRTY_HYDRO,
            ..Default::default()
        }),
    );
    let dry_probe_pos = Vec3::new(0.0, ground.sample_height(0.0, 22.0), 22.0);
    world_field.set_cell(
        world_field.world_to_cell(dry_probe_pos),
        WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c: 21.5,
            moisture: 0.04,
            liquid_fraction: 0.0,
            compaction: 0.99,
            looseness: 0.01,
            water_depth_m: 0.0,
            response_palette_id: ResponseCardId::Granite.as_u16(),
            semantic_dict_id: ResponseCardId::Granite.as_u16(),
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        }),
    );

    // RockForge columnar basalt reef spires & trench outcrops strictly outside clearance zones.
    let reef_proto = cook_rock_prototype(RockArchetype::ColumnarBasalt, 3.8, 11.0, seed ^ 0xAEEC);
    let mut rng = SeedTreeRng::from_seed(seed ^ 0x5EAB_ED01);
    let mut rocks = Vec::new();
    for _ in 0..80 {
        if rocks.len() >= 18 {
            break;
        }
        let rx = rng.range_f32(-60.0, 60.0);
        let rz = rng.range_f32(-64.0, 44.0);
        let rad = rng.range_f32(2.2, 4.5);
        if !ground.is_clear_for_prop(rx, rz, rad, None) {
            continue;
        }
        let gy = ground.sample_height(rx, rz);
        if gy > -2.0 {
            continue; // Reef spires live submerged along the kelp shelf and trench rim.
        }
        rocks.push(PlacedRockOutcrop {
            id: format!("ahto_reef_spire_{:02}", rocks.len()),
            archetype: RockArchetype::ColumnarBasalt,
            position: [rx, gy - 0.5, rz],
            rotation_yaw_deg: rng.range_f32(0.0, 360.0),
            radius_m: rad,
            height_m: rad * rng.range_f32(2.1, 3.2),
            vertex_count: reef_proto.0,
            triangle_count: reef_proto.1,
            response_card_id: reef_proto.2,
            ground_revision: ground.revision,
        });
    }

    // Coastal palms on the arcology bio-terrace garden wings (strictly outside concourse & reef zones).
    let palm_stats = cook_tree_prototype(
        TreeSpeciesPreset::CoastalPalm,
        TreeSeasonState::Summer,
        0.95,
        seed ^ 0xAA10,
    );
    let garden_wing_spots = [
        (-28.0_f32, 26.0_f32),
        (-32.0, 18.0),
        (-26.0, 12.0),
        (28.0, 26.0),
        (32.0, 18.0),
        (26.0, 12.0),
        (-24.0, 34.0),
        (24.0, 34.0),
    ];
    let mut trees = Vec::new();
    for (idx, &(tx, tz)) in garden_wing_spots.iter().enumerate() {
        let trunk_r = 0.85;
        if !ground.is_clear_for_prop(tx, tz, trunk_r, None) {
            continue;
        }
        trees.push(PlacedBotanicalTree {
            id: format!("ahto_terrace_palm_{idx:02}"),
            species: TreeSpeciesPreset::CoastalPalm,
            position: [tx, 0.25, tz],
            rotation_yaw_deg: (idx as f32) * 47.0,
            scale: 1.05,
            trunk_radius_m: trunk_r,
            bark_triangles: palm_stats.bark_triangle_count,
            canopy_triangles: palm_stats.canopy_triangle_count,
            tree_hash: palm_stats.deterministic_hash,
            ground_revision: ground.revision,
        });
    }

    let mut water_state = WaterGameplayState::new();
    water_state.emit_cymatic_calming_pulse(Vec3::new(0.0, 0.0, 20.0), 1.0);

    let area_package = build_ahto_arcology_package(&hydrothermal_vents);
    let ir_scene = build_enriched_procedural_ir_scene(
        &area_package,
        &ProceduralSceneEnrichment {
            solar_time_hours: 13.4,
            day_of_year: 204.0,
            latitude_deg: 18.5,
            turbidity: 1.7,
            fog_density: 0.004,
            wetness: 0.72,
            noir_mist: false,
            ocean_node: Some(OceanWaterNodeSpec {
                name: "AhtoPacificNeptuneOcean".into(),
                position: [0.0, 0.0, -18.0],
                swell_height: 1.05,
                choppiness: 1.25,
                wind_speed: 14.0,
                foam_threshold: 0.48,
                jerlov_turbidity: 0.14,
                depth_min_m: -32.0,
                authority: "neptune_v0_3_0",
                extra_groups: &["neptune_ocean", "ahto_deep_ocean", "galleon_trench"],
            }),
            water_biome: Some(WaterBiomeKind::AhtoDeepOcean),
            ground: &ground,
            world_field: &world_field,
            plunge_pools: &[],
            mist_rainbows: &[],
            hydrothermal_vents: &hydrothermal_vents,
            rocks: &rocks,
            trees: &trees,
        },
    )?;

    Ok(ProceduralPlanetCook {
        world_id: "ahto_pacific_arcology",
        display_name: "Ahto Pacific — Deep Ocean Arcology",
        scene_rel_path: Some("scenes/ahto_pacific_arcology.fscn"),
        water_biome: Some(WaterBiomeKind::AhtoDeepOcean),
        ground,
        river: None,
        plunge_pools: Vec::new(),
        crossings: Vec::new(),
        mist_rainbows: Vec::new(),
        hydrothermal_vents,
        world_field,
        response_palette: palette,
        response_env,
        wet_probe_pos,
        dry_probe_pos,
        rocks,
        trees,
        water_state,
        area_package,
        ir_scene,
    })
}

fn build_ahto_arcology_package(vents: &[HydrothermalVentAnchor]) -> FmodAreaPackage {
    let rooms = vec![
        RoomLayoutEntry {
            room_id: "arcology_marble_plaza".into(),
            kit_asset: "res://assets/kits/ahto_pacific/arcology_plaza.kit.json".into(),
            position: [0.0, 0.2, 20.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [18.0, 8.0, 16.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "bathysphere_dock_pier".into(),
            kit_asset: "res://assets/kits/ahto_pacific/bathysphere_pier.kit.json".into(),
            position: [0.0, 0.0, -8.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [12.0, 6.0, 12.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "kelp_shelf_observatory".into(),
            kit_asset: "res://assets/kits/ahto_pacific/kelp_observatory.kit.json".into(),
            position: [0.0, -14.0, -28.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [14.0, 7.0, 12.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "galleon_trench_abyss".into(),
            kit_asset: "res://assets/kits/ahto_pacific/galleon_trench.kit.json".into(),
            position: [0.0, -32.0, -52.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [18.0, 10.0, 16.0],
            planar_reflection: false,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "arcology_marble_plaza", "bathysphere_dock_pier");
    link_rooms(
        &mut visibility,
        "bathysphere_dock_pier",
        "kelp_shelf_observatory",
    );
    link_rooms(
        &mut visibility,
        "kelp_shelf_observatory",
        "galleon_trench_abyss",
    );

    let mut walkmesh = Vec::new();
    flat_room_walkmesh(
        &mut walkmesh,
        "arcology_marble_plaza",
        [0.0, 0.2, 20.0],
        18.0,
        16.0,
        WalkmeshSurfaceKind::Walk,
    );
    flat_room_walkmesh(
        &mut walkmesh,
        "bathysphere_dock_pier",
        [0.0, 0.0, -8.0],
        12.0,
        12.0,
        WalkmeshSurfaceKind::Metal,
    );
    flat_room_walkmesh(
        &mut walkmesh,
        "kelp_shelf_observatory",
        [0.0, -14.0, -28.0],
        14.0,
        12.0,
        WalkmeshSurfaceKind::NeonGlass,
    );
    flat_room_walkmesh(
        &mut walkmesh,
        "galleon_trench_abyss",
        [0.0, -32.0, -52.0],
        18.0,
        16.0,
        WalkmeshSurfaceKind::Water,
    );

    let mut return_dove = make_placement(
        "trans_return_dove_ahto",
        "arcology_marble_plaza",
        AreaPlacementKind::ModuleTransition,
        "ship_home",
        Some("res://assets/kits/platinum_dove/ahto_docking_pad.kit.json"),
        [0.0, 0.2, 34.0],
        180.0,
        &["module_transition", "ship_return"],
    );
    return_dove.target_module = Some("platinum_dove".into());
    return_dove.target_waypoint = Some("wp_dove_boarding_ramp".into());

    let vent_pos = vents.last().map_or([0.0, -32.0, -58.0], |v| v.position);
    let placements = vec![
        make_placement(
            "wp_ahto_plaza_landing",
            "arcology_marble_plaza",
            AreaPlacementKind::Waypoint,
            "wp_ahto_plaza_landing",
            None,
            [0.0, 0.2, 28.0],
            180.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_ahto_hero",
            "arcology_marble_plaza",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [0.0, 0.2, 24.0],
            180.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "placeable_bathysphere_lift",
            "bathysphere_dock_pier",
            AreaPlacementKind::Placeable,
            "placeable_bathysphere_lift",
            Some("res://assets/kits/ahto_pacific/bathysphere_pod.kit.json"),
            [0.0, 0.0, -10.0],
            180.0,
            &["bathysphere", "interactive"],
        ),
        make_placement(
            "enemy_trench_leviathan_drone",
            "galleon_trench_abyss",
            AreaPlacementKind::Npc,
            "enemy_trench_drone",
            Some("res://assets/enemies/trench_sentinel.mesh.json"),
            [4.0, -32.0, -48.0],
            0.0,
            &["enemies", "gas_combatant", "ztarget_target"],
        ),
        make_placement(
            "loot_ahto_echo_relay",
            "galleon_trench_abyss",
            AreaPlacementKind::LootContainer,
            "holocron",
            Some("res://assets/props/echo_relay_beacon.mesh.json"),
            [0.0, -32.0, -54.0],
            0.0,
            &["echo_relay", "quest_item"],
        ),
        make_placement(
            "trig_hydrothermal_updraft",
            "galleon_trench_abyss",
            AreaPlacementKind::Trigger,
            "trig_hydrothermal_updraft",
            None,
            vent_pos,
            0.0,
            &["hydrothermal_vent", "updraft"],
        ),
        return_dove,
    ];

    FmodAreaPackage {
        module_id: "ahto_pacific_arcology".into(),
        display_name_id: "planet_ahto_pacific".into(),
        sky_preset: "ahto_cerulean_arcology".into(),
        music_stem_manifest: "res://assets/audio/stems/ahto_pacific_arcology.stems.json".into(),
        default_spawn_waypoint: "wp_ahto_plaza_landing".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    }
}

// ============================================================================
// 4. Helios Dust Canyons (Tatooine Loose Sand Dunes, Sandstone Mesas, Skimmer Corridor)
// ============================================================================

/// Cooks the **Helios Dust Canyons** procedural world (Tatooine-parity desert):
/// - Shared ground field sculpting wind-swept barchan sand dunes & canyon walls around an S-curved
///   **Skimmer Racing Corridor** (`half_width_m = 11.0`, guaranteed 100% free of rock obstructions!).
/// - [`WorldField`] loose desert sand response cards (`LOOSE_DESERT_SAND_CARD_ID = 9`) on dunes,
///   dry compacted canyon stone (`Granite`) on the track/mesas, and a desert oasis seep (`WetBasalt`)
///   verifying real surface grip differentiation.
/// - [`RockForgeGenerator`] carved `LayeredSandstone` mesas & talus skirts strictly outside the race track.
pub fn cook_helios_dust_canyons() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0x4845_4C10_5D05_u64;

    let skimmer_corridor = GroundCorridor {
        id: "helios_skimmer_race_corridor".into(),
        kind: CorridorKind::SkimmerRaceTrack,
        half_width_m: 11.0,
        waypoints_xz: vec![
            [-54.0, 44.0],
            [-26.0, 22.0],
            [0.0, 4.0],
            [24.0, -16.0],
            [52.0, -44.0],
        ],
    };

    let corridor_for_eval = skimmer_corridor.clone();
    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-64.0, -64.0],
        [64.0, 64.0],
        2.0,
        None,
        vec![skimmer_corridor],
        Vec::new(),
        0.0,
        move |x, z| {
            let d_track = corridor_for_eval.distance_to_centerline_xz(x, z);
            // Flat canyon floor inside the 22m skimmer corridor, rising into barchan dunes & mesa shelves outside.
            let canyon_blend = smoothstep(10.5, 24.0, d_track);
            let dune_wave = ((x * 0.11 + z * 0.06).sin() * 2.4
                + (x * 0.04 - z * 0.09).cos() * 1.8)
                * canyon_blend;
            let mesa_step = smoothstep(26.0, 44.0, d_track) * 14.5;
            let h = 1.0 + dune_wave.max(0.0) + mesa_step;
            // Oasis seep moisture pocket near (-34, -26); arid everywhere else.
            let oasis_d = Vec2::new(x + 34.0, z + 26.0).length();
            let moist = if oasis_d < 10.0 {
                0.85 * (1.0 - oasis_d / 10.0)
            } else {
                0.03
            };
            (h, moist)
        },
    );

    // WorldField: LooseDesertSand dunes, compacted Granite canyon floor, and WetBasalt oasis seep.
    let palette = build_starlight_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: 39.0,
        humidity: 0.12,
        wind_speed_mps: 8.5,
        precip_rate: 0.0,
    };
    let mut world_field = WorldField::new(2.0);
    for gz in 0..ground.grid_h {
        let z = ground.bounds_min_xz[1] + gz as f32 * ground.cell_size_m;
        for gx in 0..ground.grid_w {
            let x = ground.bounds_min_xz[0] + gx as f32 * ground.cell_size_m;
            let h = ground.sample_height(x, z);
            let m = ground.sample_moisture(x, z);
            let d_track = ground.corridors[0].distance_to_centerline_xz(x, z);
            let coord = world_field.world_to_cell(Vec3::new(x, h, z));
            let cell = if m > 0.50 {
                // Desert oasis wet basalt shelf.
                WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
                    temperature_c: 26.0,
                    moisture: 0.90,
                    liquid_fraction: 0.35,
                    compaction: 0.78,
                    looseness: 0.18,
                    water_depth_m: 0.10,
                    response_palette_id: ResponseCardId::WetBasalt.as_u16(),
                    semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
                    active_tier: ActiveTier::Hz15,
                    dirty_bits: DIRTY_HYDRO,
                    ..Default::default()
                })
            } else if d_track <= 11.0 {
                // Compacted hardpack canyon sandstone along the skimmer race track.
                WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
                    temperature_c: 42.0,
                    moisture: 0.02,
                    liquid_fraction: 0.0,
                    compaction: 0.96,
                    looseness: 0.04,
                    water_depth_m: 0.0,
                    response_palette_id: ResponseCardId::Granite.as_u16(),
                    semantic_dict_id: ResponseCardId::Granite.as_u16(),
                    active_tier: ActiveTier::Hz1,
                    dirty_bits: DIRTY_THERMO,
                    ..Default::default()
                })
            } else {
                // Loose wind-blown desert sand dunes (high looseness & deep sinkage!).
                WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
                    temperature_c: 46.0,
                    moisture: 0.02,
                    liquid_fraction: 0.0,
                    compaction: 0.16,
                    looseness: 0.90,
                    water_depth_m: 0.0,
                    response_palette_id: LOOSE_DESERT_SAND_CARD_ID,
                    semantic_dict_id: LOOSE_DESERT_SAND_CARD_ID,
                    active_tier: ActiveTier::Hz5,
                    dirty_bits: DIRTY_MECH,
                    ..Default::default()
                })
            };
            world_field.set_cell(coord, cell);
        }
    }

    // Explicit probe cells: oasis wet basalt rim vs loose desert sand dune vs dry canyon stone.
    let wet_probe_pos = Vec3::new(-34.0, ground.sample_height(-34.0, -26.0), -26.0);
    world_field.set_cell(
        world_field.world_to_cell(wet_probe_pos),
        WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c: 25.0,
            moisture: 0.92,
            liquid_fraction: 0.38,
            compaction: 0.72,
            looseness: 0.15,
            water_depth_m: 0.12,
            response_palette_id: ResponseCardId::WetBasalt.as_u16(),
            semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
            active_tier: ActiveTier::Hz15,
            dirty_bits: DIRTY_HYDRO,
            ..Default::default()
        }),
    );
    let dry_probe_pos = Vec3::new(0.0, ground.sample_height(0.0, 4.0), 4.0);
    world_field.set_cell(
        world_field.world_to_cell(dry_probe_pos),
        WorldFieldCell32::from_unpacked(&WorldFieldCellUnpacked {
            temperature_c: 43.0,
            moisture: 0.02,
            liquid_fraction: 0.0,
            compaction: 0.97,
            looseness: 0.03,
            water_depth_m: 0.0,
            response_palette_id: ResponseCardId::Granite.as_u16(),
            semantic_dict_id: ResponseCardId::Granite.as_u16(),
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        }),
    );

    // RockForge carved LayeredSandstone mesas & canyon buttresses — ZERO rocks inside skimmer corridor!
    let sandstone_proto =
        cook_rock_prototype(RockArchetype::LayeredSandstone, 5.4, 13.5, seed ^ 0x5A1D);
    let mut rocks = Vec::new();
    let mesa_candidates = [
        (36.0_f32, 34.0_f32, 6.2_f32, 16.0_f32),
        (18.0, 44.0, 5.5, 14.5),
        (46.0, 12.0, 6.0, 15.2),
        (-42.0, -4.0, 5.8, 14.0),
        (-28.0, -40.0, 6.4, 16.5),
        (4.0, -46.0, 5.6, 13.8),
        (-12.0, 48.0, 5.2, 12.8),
        (48.0, -10.0, 5.0, 13.4),
    ];
    for (idx, &(mx, mz, rad, mh)) in mesa_candidates.iter().enumerate() {
        if ground.is_clear_for_prop(mx, mz, rad, None) {
            let gy = ground.sample_height(mx, mz);
            rocks.push(PlacedRockOutcrop {
                id: format!("helios_sandstone_mesa_{idx:02}"),
                archetype: RockArchetype::LayeredSandstone,
                position: [mx, gy - 1.0, mz],
                rotation_yaw_deg: (idx as f32) * 37.0,
                radius_m: rad,
                height_m: mh,
                vertex_count: sandstone_proto.0,
                triangle_count: sandstone_proto.1,
                response_card_id: sandstone_proto.2,
                ground_revision: ground.revision,
            });
        }
    }
    let cascade_rocks = place_cleared_rock_cascade(
        "helios_canyon",
        &mut ground,
        None,
        &RockCascadeConfig {
            bounds_min_xz: [-56.0, -56.0],
            bounds_max_xz: [56.0, 56.0],
            sample_step_m: 10.0,
            cliff_slope_min_rad: 0.34,
            seed: seed ^ 0xD01E,
            ..Default::default()
        },
        Some(RockArchetype::LayeredSandstone),
        sandstone_proto,
        14,
    );
    rocks.extend(cascade_rocks);

    // Sparse desert oasis palms clustered around (-34, -26), guaranteed strictly outside skimmer corridor!
    let oasis_palm_stats = cook_tree_prototype(
        TreeSpeciesPreset::CoastalPalm,
        TreeSeasonState::Summer,
        0.85,
        seed ^ 0x0A51,
    );
    let oasis_spots = [
        (-39.0_f32, -23.0_f32),
        (-36.0, -31.0),
        (-29.0, -29.0),
        (-31.0, -21.0),
    ];
    let mut trees = Vec::new();
    for (idx, &(tx, tz)) in oasis_spots.iter().enumerate() {
        let trunk_r = 0.85;
        if !ground.is_clear_for_prop(tx, tz, trunk_r, None) {
            continue;
        }
        let gy = ground.sample_height(tx, tz);
        trees.push(PlacedBotanicalTree {
            id: format!("helios_oasis_palm_{idx:02}"),
            species: TreeSpeciesPreset::CoastalPalm,
            position: [tx, gy, tz],
            rotation_yaw_deg: (idx as f32) * 82.0,
            scale: 0.92,
            trunk_radius_m: trunk_r,
            bark_triangles: oasis_palm_stats.bark_triangle_count,
            canopy_triangles: oasis_palm_stats.canopy_triangle_count,
            tree_hash: oasis_palm_stats.deterministic_hash,
            ground_revision: ground.revision,
        });
    }

    let area_package = build_helios_canyons_package(&ground);
    let ir_scene = build_enriched_procedural_ir_scene(
        &area_package,
        &ProceduralSceneEnrichment {
            solar_time_hours: 15.2,
            day_of_year: 210.0,
            latitude_deg: 24.0,
            turbidity: 4.8,
            fog_density: 0.005,
            wetness: 0.04,
            noir_mist: false,
            ocean_node: None,
            water_biome: None,
            ground: &ground,
            world_field: &world_field,
            plunge_pools: &[],
            mist_rainbows: &[],
            hydrothermal_vents: &[],
            rocks: &rocks,
            trees: &trees,
        },
    )?;

    Ok(ProceduralPlanetCook {
        world_id: "helios_dust_canyons",
        display_name: "Helios Dust — Skimmer Dune Canyons",
        scene_rel_path: Some("scenes/helios_dust_canyons.fscn"),
        water_biome: None,
        ground,
        river: None,
        plunge_pools: Vec::new(),
        crossings: Vec::new(),
        mist_rainbows: Vec::new(),
        hydrothermal_vents: Vec::new(),
        world_field,
        response_palette: palette,
        response_env,
        wet_probe_pos,
        dry_probe_pos,
        rocks,
        trees,
        water_state: WaterGameplayState::new(),
        area_package,
        ir_scene,
    })
}

fn build_helios_canyons_package(ground: &SharedGroundField) -> FmodAreaPackage {
    let start_y = ground.sample_height(-44.0, 36.0);
    let canyon_y = ground.sample_height(0.0, 4.0);
    let oasis_y = ground.sample_height(-34.0, -26.0);
    let finish_y = ground.sample_height(42.0, -34.0);

    let rooms = vec![
        RoomLayoutEntry {
            room_id: "skimmer_start_gate".into(),
            kit_asset: "res://assets/kits/helios_dust/skimmer_start_gate.kit.json".into(),
            position: [-44.0, start_y, 36.0],
            rotation_yaw_deg: -45.0,
            bounds_half_extents: [14.0, 6.0, 14.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "red_mesa_chicane".into(),
            kit_asset: "res://assets/kits/helios_dust/red_mesa_chicane.kit.json".into(),
            position: [0.0, canyon_y, 4.0],
            rotation_yaw_deg: -45.0,
            bounds_half_extents: [16.0, 8.0, 16.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "mirage_oasis_seep".into(),
            kit_asset: "res://assets/kits/helios_dust/oasis_seep.kit.json".into(),
            position: [-34.0, oasis_y, -26.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [12.0, 5.0, 12.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "dune_finish_outpost".into(),
            kit_asset: "res://assets/kits/helios_dust/dune_outpost.kit.json".into(),
            position: [42.0, finish_y, -34.0],
            rotation_yaw_deg: -45.0,
            bounds_half_extents: [14.0, 6.0, 14.0],
            planar_reflection: false,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "skimmer_start_gate", "red_mesa_chicane");
    link_rooms(&mut visibility, "red_mesa_chicane", "mirage_oasis_seep");
    link_rooms(&mut visibility, "red_mesa_chicane", "dune_finish_outpost");

    let mut walkmesh = Vec::new();
    flat_room_walkmesh(
        &mut walkmesh,
        "skimmer_start_gate",
        [-44.0, start_y, 36.0],
        14.0,
        14.0,
        WalkmeshSurfaceKind::Walk,
    );
    flat_room_walkmesh(
        &mut walkmesh,
        "red_mesa_chicane",
        [0.0, canyon_y, 4.0],
        16.0,
        16.0,
        WalkmeshSurfaceKind::Walk,
    );
    flat_room_walkmesh(
        &mut walkmesh,
        "mirage_oasis_seep",
        [-34.0, oasis_y, -26.0],
        12.0,
        12.0,
        WalkmeshSurfaceKind::Water,
    );
    flat_room_walkmesh(
        &mut walkmesh,
        "dune_finish_outpost",
        [42.0, finish_y, -34.0],
        14.0,
        14.0,
        WalkmeshSurfaceKind::Walk,
    );

    let mut return_dove = make_placement(
        "trans_return_dove_helios",
        "skimmer_start_gate",
        AreaPlacementKind::ModuleTransition,
        "ship_home",
        Some("res://assets/kits/platinum_dove/desert_pad.kit.json"),
        [-50.0, start_y, 42.0],
        -45.0,
        &["module_transition", "ship_return"],
    );
    return_dove.target_module = Some("platinum_dove".into());
    return_dove.target_waypoint = Some("wp_dove_boarding_ramp".into());

    let placements = vec![
        make_placement(
            "wp_helios_skimmer_grid",
            "skimmer_start_gate",
            AreaPlacementKind::Waypoint,
            "wp_helios_skimmer_grid",
            None,
            [-44.0, start_y, 36.0],
            -45.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_helios_hero",
            "skimmer_start_gate",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [-40.0, start_y, 32.0],
            -45.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "placeable_sand_skimmer_rig",
            "skimmer_start_gate",
            AreaPlacementKind::Placeable,
            "placeable_sand_skimmer_rig",
            Some("res://assets/vehicles/starlight_skimmer.mesh.json"),
            [-36.0, start_y, 28.0],
            -45.0,
            &["skimmer_vehicle", "interactive"],
        ),
        make_placement(
            "enemy_dune_raider_01",
            "red_mesa_chicane",
            AreaPlacementKind::Npc,
            "enemy_dune_raider",
            Some("res://assets/enemies/dune_raider.mesh.json"),
            [2.0, canyon_y, 4.0],
            135.0,
            &["enemies", "gas_combatant", "ztarget_target"],
        ),
        make_placement(
            "loot_helios_echo_relay",
            "dune_finish_outpost",
            AreaPlacementKind::LootContainer,
            "holocron",
            Some("res://assets/props/echo_relay_beacon.mesh.json"),
            [44.0, finish_y, -36.0],
            0.0,
            &["echo_relay", "quest_item"],
        ),
        return_dove,
    ];

    FmodAreaPackage {
        module_id: "helios_dust_canyons".into(),
        display_name_id: "planet_helios_dust".into(),
        sky_preset: "helios_twin_sun_dunes".into(),
        music_stem_manifest: "res://assets/audio/stems/helios_dust_skimmer.stems.json".into(),
        default_spawn_waypoint: "wp_helios_skimmer_grid".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    }
}

/// Convenience helper returning all 4 flagship `/fpdev` cooked planetary worlds in canonical order.
pub fn cook_all_flagship_worlds() -> Result<Vec<ProceduralPlanetCook>, KotorModuleError> {
    Ok(vec![
        cook_waldaria_river_gorge()?,
        cook_sanno_falls_valley()?,
        cook_ahto_pacific_arcology()?,
        cook_helios_dust_canyons()?,
    ])
}

/// Exports the 3 new planetary showcase scenes (`ahto_pacific_arcology.fscn`,
/// `helios_dust_canyons.fscn`, `sanno_falls_valley.fscn`) with lossless round-trip verification.
pub fn cook_exportable_planetary_scenes() -> Result<Vec<ProceduralPlanetCook>, KotorModuleError> {
    Ok(vec![
        cook_ahto_pacific_arcology()?,
        cook_helios_dust_canyons()?,
        cook_sanno_falls_valley()?,
    ])
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waldaria_and_sanno_falls_emit_real_plunge_pool_anchors_with_positive_drop() {
        let waldaria = cook_waldaria_river_gorge().expect("cook Waldaria River Gorge");
        assert!(
            waldaria.plunge_pools.len() >= 2,
            "Waldaria multi-drop river must emit >= 2 PlungePoolAnchors, got {}",
            waldaria.plunge_pools.len()
        );
        for pool in &waldaria.plunge_pools {
            assert!(
                pool.drop_height_m > 4.0,
                "Waldaria plunge pool drop_height_m must be > 4m, got {}",
                pool.drop_height_m
            );
            assert!(pool.pool_radius_m > 2.0);
            assert!(pool.mist_intensity > 0.3);
        }

        let sanno = cook_sanno_falls_valley().expect("cook Sanno Falls Valley");
        assert!(
            !sanno.plunge_pools.is_empty(),
            "Sanno Falls must emit at least 1 PlungePoolAnchor"
        );
        assert!(
            sanno.plunge_pools[0].drop_height_m > 8.0,
            "Sanno Falls epilogue waterfall drop must be > 8m, got {}",
            sanno.plunge_pools[0].drop_height_m
        );
        assert_eq!(
            sanno.mist_rainbows.len(),
            sanno.plunge_pools.len(),
            "Every Sanno Falls plunge pool must anchor a MistRainbowAnchor"
        );
    }

    #[test]
    fn shared_ground_revision_keeps_riverbeds_and_skimmer_corridors_zero_obstruction() {
        let worlds = cook_all_flagship_worlds().expect("cook all 4 flagship worlds");
        for world in &worlds {
            assert!(
                !world.rocks.is_empty(),
                "{} must place real RockForge outcrops",
                world.world_id
            );
            assert!(
                !world.trees.is_empty(),
                "{} must place real BotanicalTree flora",
                world.world_id
            );
            assert_eq!(
                world.count_clearance_violations(),
                0,
                "{} had rocks/trees intruding into river channels, trails, reef clearances, or skimmer race corridor",
                world.world_id
            );

            // Verify every rock & tree carries the authoritative shared ground revision.
            for tree in &world.trees {
                assert_eq!(tree.ground_revision, world.ground.revision);
                assert!(tree.bark_triangles > 0 && tree.canopy_triangles > 0);
            }
            for rock in &world.rocks {
                assert!(rock.triangle_count > 0 && rock.vertex_count > 0);
            }
        }

        // Extra explicit sweep along Helios Dust skimmer race corridor: zero rock overlap anywhere along centerline!
        let helios = cook_helios_dust_canyons().expect("cook Helios Dust");
        let track = &helios.ground.corridors[0];
        assert_eq!(track.kind, CorridorKind::SkimmerRaceTrack);
        for rock in &helios.rocks {
            assert!(
                !track.overlaps_circle(rock.position[0], rock.position[2], rock.radius_m),
                "Rock {} intrudes on Helios Dust skimmer racing corridor!",
                rock.id
            );
        }
    }

    #[test]
    fn world_field_differentiates_wet_vs_dry_surface_grip_and_loose_sand() {
        let worlds = cook_all_flagship_worlds().expect("cook all 4 flagship worlds");
        for world in &worlds {
            let wet = world
                .evaluate_surface_at(world.wet_probe_pos)
                .expect("wet probe cell must exist in WorldField");
            let dry = world
                .evaluate_surface_at(world.dry_probe_pos)
                .expect("dry probe cell must exist in WorldField");

            assert!(
                (dry.friction_mu - wet.friction_mu).abs() > 0.15,
                "{} wet ({:.3}) vs dry ({:.3}) friction_mu must differ significantly",
                world.world_id,
                wet.friction_mu,
                dry.friction_mu
            );
            assert!(
                dry.friction_mu > wet.friction_mu,
                "{} dry rock/deck ({:.3}) must have higher grip than wet bank/pier ({:.3})",
                world.world_id,
                dry.friction_mu,
                wet.friction_mu
            );
        }

        // Verify Helios Dust loose dune sand has granular expert dominance & deep sinkage vs dry canyon rock.
        let helios = cook_helios_dust_canyons().expect("cook Helios Dust");
        let dune_pos = Vec3::new(30.0, helios.ground.sample_height(30.0, 20.0), 20.0);
        let dune_eval = helios
            .evaluate_surface_at(dune_pos)
            .expect("loose sand dune cell populated");
        let track_eval = helios
            .evaluate_surface_at(helios.dry_probe_pos)
            .expect("dry track cell populated");
        assert!(
            dune_eval.sinkage_m > track_eval.sinkage_m + 0.08,
            "Loose dune sand sinkage ({:.3}m) must exceed compacted canyon rock ({:.3}m)",
            dune_eval.sinkage_m,
            track_eval.sinkage_m
        );
        assert!(
            dune_eval.constitutive_weights[1] > 0.5,
            "Loose dune sand must be granular-expert dominant (got {:.3})",
            dune_eval.constitutive_weights[1]
        );
    }

    #[test]
    fn ahto_pacific_spans_zero_plaza_to_minus_32m_trench_with_hydrothermal_vents() {
        let ahto = cook_ahto_pacific_arcology().expect("cook Ahto Pacific Arcology");
        assert_eq!(ahto.water_biome, Some(WaterBiomeKind::AhtoDeepOcean));
        let (min_e, max_e) = ahto.ground.elevation_range();
        assert!(
            (min_e - (-32.0)).abs() < 0.05,
            "Ahto galleon trench must reach -32.0m, got {min_e}"
        );
        assert!(
            max_e >= 0.0,
            "Ahto arcology plaza deck must sit at >= 0.0m, got {max_e}"
        );
        assert!(
            ahto.hydrothermal_vents.len() >= 3,
            "Ahto must emit hydrothermal vent updraft anchors"
        );
        assert!(
            ahto.ground.reef_clearances.len() >= 3,
            "Ahto must define reef clearance zones"
        );
        // Verify thermal plume heat was injected into WorldField at the deepest vent!
        let deep_vent = ahto.hydrothermal_vents.last().unwrap();
        let vent_coord = ahto
            .world_field
            .world_to_cell(Vec3::from_array(deep_vent.position));
        let vent_cell = ahto
            .world_field
            .get_cell(vent_coord)
            .expect("hydrothermal vent cell exists in WorldField");
        assert!(
            vent_cell.temperature_c() > 150.0,
            "Hydrothermal vent must inject thermal plume into WorldField (got {:.1} C)",
            vent_cell.temperature_c()
        );
    }

    #[test]
    fn all_three_new_planetary_scenes_validate_and_roundtrip_fscn_losslessly() {
        let exportables = cook_exportable_planetary_scenes().expect("cook 3 exportable worlds");
        assert_eq!(exportables.len(), 3);
        let expected = [
            ("ahto_pacific_arcology", "scenes/ahto_pacific_arcology.fscn"),
            ("helios_dust_canyons", "scenes/helios_dust_canyons.fscn"),
            ("sanno_falls_valley", "scenes/sanno_falls_valley.fscn"),
        ];

        for (world, (exp_id, exp_path)) in exportables.iter().zip(expected.iter()) {
            assert_eq!(world.world_id, *exp_id);
            assert_eq!(world.scene_rel_path, Some(*exp_path));
            world
                .area_package
                .validate()
                .expect("FmodAreaPackage must validate");

            // Room connectivity BFS check
            let start = &world.area_package.rooms[0].room_id;
            let reachable = world
                .area_package
                .visible_rooms(start, world.area_package.rooms.len())
                .expect("room visibility BFS");
            assert_eq!(
                reachable.len(),
                world.area_package.rooms.len(),
                "{} rooms must all be connected via visibility graph",
                world.world_id
            );

            // Lossless `.fscn` serialization round-trip
            let fscn = world.ir_scene.to_fscn_string();
            let parsed = IrScene::from_fscn_str(&fscn).expect("round-trip parse .fscn");
            assert_eq!(
                parsed, world.ir_scene,
                "lossless .fscn round-trip failed for {}",
                world.world_id
            );
        }
    }
}
