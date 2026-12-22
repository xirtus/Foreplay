// SPDX-License-Identifier: MPL-2.0
//! Modular Sandbox Plugin Architecture for Fernbank Island.
//!
//! Provides clean, trait-based world/fluid abstractions, JSON-driven island
//! manifests (`SandboxManifest`), and diegetic quest/activity extension hooks
//! (`ActivityHook` + `SandboxRegistry`) so developers can port gameplay systems
//! or build brand-new games on top of Fernbank Island without coupling to
//! internal heightfield or rendering details.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::path::Path;

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

use super::types::{
    ALPINE_LAKE_POS, BUNKER_DOOR_POS, DARK_OPS_CORE_POS, FluidSample, HARBOR_VILLAGE_POS,
    ISLAND_RADIUS_M, ISLAND_SEED, LOOKOUT_SPIRE_POS, OLD_TOWN_POS, PLATEAU_HEIGHT_M,
    PLUNGE_POOL_POS, PlayMode, SDF_CAVE_POS, SEA_LEVEL_M, SURF_COVE_POS, TUNNEL_RING_RADIUS_M,
    TUNNEL_RING_Y_M, WORLD_RADIUS_M,
};
use super::world_gen::IslandWorld;

/// Default relative path to the Fernbank Island JSON manifest from the workspace root.
pub const DEFAULT_MANIFEST_PATH: &str = "templates/fernbank-island/island_config.json";

/// Pure-math terrain query contract for any modular sandbox island.
///
/// Systems such as vehicle suspension, character locomotion, PCG foliage/rock
/// scatter, AI navigation, and audio footstep selectors can depend solely on
/// `&dyn SandboxTerrain` instead of a concrete world generator.
pub trait SandboxTerrain {
    /// World-space terrain elevation (meters, Y-up, sea level = `0.0`).
    fn height(&self, x: f32, z: f32) -> f32;

    /// Unit-length surface normal at `(x, z)`.
    fn normal(&self, x: f32, z: f32) -> Vec3;

    /// Procedural PBR surface material ID at `(x, z)` (e.g., `MAT_SAND`, `MAT_GRASS_MOSS`).
    fn surface_material(&self, x: f32, z: f32) -> u32;

    /// Returns `true` if `(x, z)` lies on any paved road, switchback, or cobbled ramp.
    fn is_on_road(&self, x: f32, z: f32) -> bool;

    /// Diegetic human-readable zone name for HUD/telemetry at world position `pos`.
    fn zone_name(&self, pos: Vec3) -> &'static str;
}

/// Unified fluid sampling contract for ocean swells, surf breaks, rivers,
/// plunge pools, alpine lakes, and dry underwater interiors.
pub trait FluidSurfaceProvider {
    /// Sample fluid elevation, surface normal, flow velocity, foam, depth, and
    /// dry-interior mask at world position `pos` and simulation timestamp `time_s`.
    fn sample_fluid(&self, pos: Vec3, time_s: f32) -> FluidSample;
}

impl SandboxTerrain for IslandWorld {
    #[inline]
    fn height(&self, x: f32, z: f32) -> f32 {
        self.terrain_height(x, z)
    }

    #[inline]
    fn normal(&self, x: f32, z: f32) -> Vec3 {
        self.terrain_normal(x, z)
    }

    #[inline]
    fn surface_material(&self, x: f32, z: f32) -> u32 {
        IslandWorld::surface_material(self, x, z)
    }

    #[inline]
    fn is_on_road(&self, x: f32, z: f32) -> bool {
        IslandWorld::is_on_road(self, x, z)
    }

    #[inline]
    fn zone_name(&self, pos: Vec3) -> &'static str {
        self.zone_name_at(pos)
    }
}

impl FluidSurfaceProvider for IslandWorld {
    #[inline]
    fn sample_fluid(&self, pos: Vec3, time_s: f32) -> FluidSample {
        IslandWorld::sample_fluid(self, pos, time_s)
    }
}

/// Serializable island manifest matching `templates/fernbank-island/island_config.json`.
///
/// Swap in any custom JSON manifest to reconfigure seed, landmark coordinates,
/// radii, or external prop roots without recompiling the player binary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SandboxManifest {
    pub schema_version: String,
    pub id: String,
    pub name: String,
    pub seed: u64,
    pub island_radius_m: f32,
    pub world_radius_m: f32,
    pub sea_level_m: f32,
    pub plateau_elevation_m: f32,
    pub tunnel_ring_radius_m: f32,
    pub tunnel_ring_depth_m: f32,
    pub waterfall_cliff_z_m: f32,
    pub alpine_lake_center: [f32; 3],
    pub plunge_pool_center: [f32; 3],
    pub surf_break_center: [f32; 3],
    pub harbor_village_center: [f32; 3],
    pub old_town_center: [f32; 3],
    pub lookout_spire_center: [f32; 3],
    pub bunker_door_center: [f32; 3],
    pub dark_ops_core_center: [f32; 3],
    pub sdf_cave_center: [f32; 3],
    pub recycled_asset_roots: Vec<String>,
}

impl Default for SandboxManifest {
    fn default() -> Self {
        Self {
            schema_version: "1.0.0".to_string(),
            id: "fernbank-island".to_string(),
            name: "Fernbank Island".to_string(),
            seed: ISLAND_SEED,
            island_radius_m: ISLAND_RADIUS_M,
            world_radius_m: WORLD_RADIUS_M,
            sea_level_m: SEA_LEVEL_M,
            plateau_elevation_m: PLATEAU_HEIGHT_M,
            tunnel_ring_radius_m: TUNNEL_RING_RADIUS_M,
            tunnel_ring_depth_m: TUNNEL_RING_Y_M,
            waterfall_cliff_z_m: 4.0,
            alpine_lake_center: ALPINE_LAKE_POS.to_array(),
            plunge_pool_center: PLUNGE_POOL_POS.to_array(),
            surf_break_center: SURF_COVE_POS.to_array(),
            harbor_village_center: HARBOR_VILLAGE_POS.to_array(),
            old_town_center: OLD_TOWN_POS.to_array(),
            lookout_spire_center: LOOKOUT_SPIRE_POS.to_array(),
            bunker_door_center: BUNKER_DOOR_POS.to_array(),
            dark_ops_core_center: DARK_OPS_CORE_POS.to_array(),
            sdf_cave_center: SDF_CAVE_POS.to_array(),
            recycled_asset_roots: vec!["port_mounts/fernbank/props".to_string()],
        }
    }
}

impl SandboxManifest {
    /// Load and parse a `SandboxManifest` JSON file from `path`.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let raw = std::fs::read_to_string(path_ref).map_err(|e| {
            format!(
                "Failed to read sandbox manifest {}: {e}",
                path_ref.display()
            )
        })?;
        serde_json::from_str(&raw).map_err(|e| {
            format!(
                "Failed to parse sandbox manifest {}: {e}",
                path_ref.display()
            )
        })
    }

    /// Load `templates/fernbank-island/island_config.json` from the workspace
    /// (checking both repo root and crate-relative paths), falling back cleanly
    /// to `SandboxManifest::default()` if the file is absent or unreadable.
    pub fn load_or_default() -> Self {
        let candidates = [
            DEFAULT_MANIFEST_PATH,
            "../../templates/fernbank-island/island_config.json",
            "../templates/fernbank-island/island_config.json",
        ];
        for candidate in candidates {
            if let Ok(manifest) = Self::load_from_path(candidate) {
                return manifest;
            }
        }
        Self::default()
    }

    /// Construct a deterministic `IslandWorld` seeded from this manifest.
    pub fn build_world(&self) -> IslandWorld {
        IslandWorld::new(self.seed)
    }

    /// Convert `surf_break_center` into a `Vec3`.
    #[inline]
    pub fn surf_break_pos(&self) -> Vec3 {
        Vec3::from_array(self.surf_break_center)
    }

    /// Convert `harbor_village_center` into a `Vec3`.
    #[inline]
    pub fn harbor_village_pos(&self) -> Vec3 {
        Vec3::from_array(self.harbor_village_center)
    }

    /// Convert `lookout_spire_center` into a `Vec3`.
    #[inline]
    pub fn lookout_spire_pos(&self) -> Vec3 {
        Vec3::from_array(self.lookout_spire_center)
    }
}

/// Diegetic quest or sandbox activity descriptor attached to a landmark / NPC.
#[derive(Clone, Debug, PartialEq)]
pub struct ActivityHook {
    pub id: String,
    pub title: String,
    pub npc_name: String,
    pub position: Vec3,
    pub target_mode: PlayMode,
    pub completed: bool,
}

impl ActivityHook {
    /// Construct a new incomplete `ActivityHook`.
    pub fn new(
        id: impl Into<String>,
        title: impl Into<String>,
        npc_name: impl Into<String>,
        position: Vec3,
        target_mode: PlayMode,
    ) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            npc_name: npc_name.into(),
            position,
            target_mode,
            completed: false,
        }
    }
}

/// Registry tracking active and completed diegetic sandbox activities.
///
/// Games built on Fernbank Island can register custom `ActivityHook` entries,
/// query nearby hooks for diegetic prompts, and track progression cleanly.
#[derive(Clone, Debug, Default)]
pub struct SandboxRegistry {
    activities: Vec<ActivityHook>,
}

impl SandboxRegistry {
    /// Create an empty `SandboxRegistry`.
    pub fn new() -> Self {
        Self {
            activities: Vec::new(),
        }
    }

    /// Create a registry pre-populated with Fernbank Island's signature diegetic activities.
    pub fn with_fernbank_defaults() -> Self {
        let mut reg = Self::new();
        reg.register(ActivityHook::new(
            "surf_cove_barrel",
            "Ride the Fernbank Barrel",
            "Koa",
            SURF_COVE_POS,
            PlayMode::Surfing,
        ));
        reg.register(ActivityHook::new(
            "coastal_highway_lap",
            "Coastal Highway & Switchback Run",
            "Mina",
            HARBOR_VILLAGE_POS + Vec3::new(-10.0, 0.0, 8.0),
            PlayMode::Driving,
        ));
        reg.register(ActivityHook::new(
            "harbor_craft_repair",
            "Harbor Workshop & Boat Launch",
            "Bram",
            HARBOR_VILLAGE_POS + Vec3::new(8.0, 0.0, 4.0),
            PlayMode::Boating,
        ));
        reg.register(ActivityHook::new(
            "dark_ops_power",
            "Restore Dark-Ops Core & Clear Caverns",
            "Vex",
            DARK_OPS_CORE_POS,
            PlayMode::VoyagerFPS1P,
        ));
        reg.register(ActivityHook::new(
            "spire_wingsuit_glide",
            "Highland Spire Wingsuit Launch",
            "Nori",
            LOOKOUT_SPIRE_POS,
            PlayMode::Wingsuit,
        ));
        reg
    }

    /// Register a new activity hook (or replace an existing hook with the same `id`).
    pub fn register(&mut self, hook: ActivityHook) {
        if let Some(existing) = self.activities.iter_mut().find(|a| a.id == hook.id) {
            *existing = hook;
        } else {
            self.activities.push(hook);
        }
    }

    /// Mark the activity with `id` as completed. Returns `true` if it transitioned
    /// from incomplete to completed, or `false` if not found / already completed.
    pub fn complete(&mut self, id: &str) -> bool {
        if let Some(hook) = self.activities.iter_mut().find(|a| a.id == id) {
            if !hook.completed {
                hook.completed = true;
                return true;
            }
        }
        false
    }

    /// Returns `true` if an activity with `id` exists and is completed.
    pub fn is_completed(&self, id: &str) -> bool {
        self.activities
            .iter()
            .find(|a| a.id == id)
            .is_some_and(|a| a.completed)
    }

    /// Look up an activity hook by `id`.
    pub fn get(&self, id: &str) -> Option<&ActivityHook> {
        self.activities.iter().find(|a| a.id == id)
    }

    /// Slice of all registered activities.
    pub fn activities(&self) -> &[ActivityHook] {
        &self.activities
    }

    /// Iterator over all currently active (incomplete) activities.
    pub fn active_activities(&self) -> impl Iterator<Item = &ActivityHook> {
        self.activities.iter().filter(|a| !a.completed)
    }

    /// Number of completed activities.
    pub fn completed_count(&self) -> usize {
        self.activities.iter().filter(|a| a.completed).count()
    }

    /// Total number of registered activities.
    pub fn total_count(&self) -> usize {
        self.activities.len()
    }

    /// Completion fraction in `[0.0, 1.0]`.
    pub fn completion_ratio(&self) -> f32 {
        if self.activities.is_empty() {
            return 0.0;
        }
        self.completed_count() as f32 / self.activities.len() as f32
    }

    /// Find the nearest active (incomplete) activity within `max_dist` meters of `pos`.
    pub fn nearest_active(&self, pos: Vec3, max_dist: f32) -> Option<(&ActivityHook, f32)> {
        let mut best: Option<(&ActivityHook, f32)> = None;
        for hook in self.active_activities() {
            let d = hook.position.distance(pos);
            if d <= max_dist && best.is_none_or(|(_, best_d)| d < best_d) {
                best = Some((hook, d));
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::super::types::{MAT_ASPHALT_ROAD, TUNNEL_RING_RADIUS_M, TUNNEL_RING_Y_M};
    use super::*;

    #[test]
    fn manifest_loads_or_defaults_cleanly() {
        let manifest = SandboxManifest::load_or_default();
        assert_eq!(manifest.id, "fernbank-island");
        assert_eq!(manifest.name, "Fernbank Island");
        assert!((manifest.island_radius_m - 240.0).abs() < 1e-3);
        assert!((manifest.plateau_elevation_m - 40.0).abs() < 1e-3);
        assert!((manifest.tunnel_ring_radius_m - 272.0).abs() < 1e-3);

        // Partial JSON should deserialize cleanly using serde defaults
        let partial: SandboxManifest =
            serde_json::from_str(r#"{"id":"custom-atoll","name":"Custom Atoll","seed":12345}"#)
                .expect("partial manifest should deserialize with defaults");
        assert_eq!(partial.id, "custom-atoll");
        assert_eq!(partial.name, "Custom Atoll");
        assert_eq!(partial.seed, 12345);
        assert!((partial.island_radius_m - ISLAND_RADIUS_M).abs() < 1e-3);
    }

    #[test]
    fn terrain_and_fluid_traits_dispatch_on_island_world() {
        let world = IslandWorld::new(ISLAND_SEED);
        let terrain: &dyn SandboxTerrain = &world;
        let fluid: &dyn FluidSurfaceProvider = &world;

        // Verify SandboxTerrain trait dispatch matches IslandWorld methods
        let h = terrain.height(OLD_TOWN_POS.x, OLD_TOWN_POS.z);
        assert!(
            (h - 40.5).abs() < 1.5,
            "Expected Old Town terrace ~40.5 m, got {h:.2}"
        );

        let n = terrain.normal(OLD_TOWN_POS.x, OLD_TOWN_POS.z);
        assert!(n.is_finite() && (n.length() - 1.0).abs() < 1e-3 && n.y > 0.0);

        let road_pt = world.road_spline()[0];
        assert!(terrain.is_on_road(road_pt.x, road_pt.z));
        assert_eq!(
            terrain.surface_material(road_pt.x, road_pt.z),
            MAT_ASPHALT_ROAD
        );
        assert_eq!(terrain.zone_name(OLD_TOWN_POS), "Old Town Citadel");

        // Verify FluidSurfaceProvider trait dispatch on ocean & dry tunnel
        let surf_sample = fluid.sample_fluid(SURF_COVE_POS, 1.5);
        assert!(!surf_sample.in_dry_tunnel);
        assert!(surf_sample.normal.is_finite() && surf_sample.normal.y > 0.0);

        let tunnel_pt = Vec3::new(TUNNEL_RING_RADIUS_M, TUNNEL_RING_Y_M, 0.0);
        let tunnel_sample = fluid.sample_fluid(tunnel_pt, 1.5);
        assert!(tunnel_sample.in_dry_tunnel);
        assert_eq!(tunnel_sample.depth, 0.0);
    }

    #[test]
    fn sandbox_registry_tracks_activity_progression() {
        let mut reg = SandboxRegistry::with_fernbank_defaults();
        assert_eq!(reg.total_count(), 5);
        assert_eq!(reg.completed_count(), 0);
        assert_eq!(reg.active_activities().count(), 5);
        assert!((reg.completion_ratio() - 0.0).abs() < 1e-6);

        // Nearest active query near Surf Cove should find Koa's surf activity
        let (nearest, dist) = reg
            .nearest_active(SURF_COVE_POS + Vec3::new(3.0, 0.0, 4.0), 25.0)
            .expect("Expected active surf activity near Surf Cove");
        assert_eq!(nearest.id, "surf_cove_barrel");
        assert_eq!(nearest.target_mode, PlayMode::Surfing);
        assert!((dist - 5.0).abs() < 1e-3);

        // Completing transitions state once and updates counts/ratio
        assert!(reg.complete("surf_cove_barrel"));
        assert!(!reg.complete("surf_cove_barrel")); // idempotent
        assert!(reg.is_completed("surf_cove_barrel"));
        assert_eq!(reg.completed_count(), 1);
        assert_eq!(reg.active_activities().count(), 4);
        assert!((reg.completion_ratio() - 0.2).abs() < 1e-6);

        // Registering a custom extension hook works seamlessly
        reg.register(ActivityHook::new(
            "alpine_photo_spot",
            "Photograph the Alpine Source Lake",
            "Talia",
            ALPINE_LAKE_POS,
            PlayMode::OnFoot3P,
        ));
        assert_eq!(reg.total_count(), 6);
        assert!(reg.get("alpine_photo_spot").is_some());
    }
}
