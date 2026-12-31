// SPDX-License-Identifier: MPL-2.0
//! Procedural `/fpdev` world cookers completing all **17/17 KOTOR-3 star systems**
//! for **The Vibe (Project Starlight — KOTOR 3)**.
//!
//! Complements the 5 worlds covered by [`crate::scenes`] and [`crate::procedural_worlds`]
//! (`station_zero`, `earth`, `ahto_pacific`, `helios_dust`, `waldaria`) by cooking the
//! remaining **12 playable worlds** with exact `data/planets.2da.tsv` zone counts,
//! biomes, contiguous walkable `WalkmeshTriangle`s, connected `.vis` room graphs,
//! `SharedGroundField` clearance invariants, `WorldField` + `ResponsePalette` surface
//! physics, `RockForge` geological outcrops, `BotanicalTreeGenerator` flora,
//! `ProceduralRiverGenerator` waterways, and real `FactoryNetwork` + `BeltTransportLine`
//! automation metadata for **Mutan's Foundry World** (`mutan_foundry`):
//!
//! 1. `neon_angeles` (Taris parity, 6 zones)
//! 2. `orbital_ring` (Telos parity, 5 zones, `PowderSnow` polar ice vault)
//! 3. `obsidian_choir` (Korriban parity, 6 zones, 4 tombs + Dobrai Boss ichor cavern)
//! 4. `shadow_arcade` (Nar Shaddaa parity, 5 zones, Misfits' Gig Casino + Chime-01 solo heist vault)
//! 5. `gabor_ridge` (Dxun parity, 4 zones, swamp minefield + Iron Tour bunker)
//! 6. `citadel_city` (Onderon parity, 4 zones, siege plazas + Gabor Tower crown palace)
//! 7. `coral_crown` (Lehon parity, 4 zones, Neptune tidal shorebreak + sunken acoustic spire)
//! 8. `mutan_foundry` (M4-78 parity, 4 zones, real `FactoryNetwork` + `BeltTransportLine` megabase)
//! 9. `duel_spire` (Yavin/Arena parity, 3 zones, Hologram Duel Ring + Mod Dock)
//! 10. `oracle_dread` (Leviathan mid-game twist, 5 zones, detention block + curved gold galleries)
//! 11. `mainframe` (K2 Force-Echo mindspace, 4 zones, Follow-the-Light maze + Memory Mirror Vault)
//! 12. `shattered_echo` (Star Forge + Malachor V climax, 5 zones, Armada Wall + Shattered Echo core)

use std::collections::BTreeMap;

use bevy_math::{Vec2, Vec3};
use foreplay_core::causal_field::{
    ActiveTier, DIRTY_HYDRO, DIRTY_MECH, DIRTY_THERMO, ResponseCard, ResponseCardGpu128,
    ResponseCardId, ResponseEnv, ResponsePalette, WorldField, WorldFieldCell32,
    WorldFieldCellUnpacked,
};
use foreplay_core::pcg_biome_assemblies::{
    PlungePoolAnchor, ProceduralRiverConfig, ProceduralRiverGenerator, WaterSplineNodeMeta,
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
use foreplay_rpg::factory_waves::{
    BeltLink, BeltTier, BeltTransportLine, FactoryError, FactoryNetwork, FactoryRecipe,
    FactoryTickReport, GeneratorKind, MachineNode,
};
use foreplay_rpg::kotor_modules::{
    AreaPlacement, AreaPlacementKind, FmodAreaPackage, KotorModuleError, RoomLayoutEntry,
    WalkmeshSurfaceKind, WalkmeshTriangle,
};
use foreplay_rpg::{ItemStack, RecipeIngredient};
use serde::{Deserialize, Serialize};

use crate::procedural_worlds::{
    CorridorKind, GroundCorridor, HydrothermalVentAnchor, PlacedBotanicalTree, PlacedRockOutcrop,
    ProceduralPlanetCook, ReefClearanceZone, SharedGroundField, build_starlight_response_palette,
};
use crate::scenes::export_playable_ir_scene;
use crate::world_water::{WaterBiomeKind, WaterGameplayState};

/// Extended [`ResponsePalette`] card IDs appended cleanly after [`crate::procedural_worlds::LOOSE_DESERT_SAND_CARD_ID`] (`9`).
pub const WET_NEON_ASPHALT_CARD_ID: u16 = 10;
pub const VOLCANIC_ASH_CARD_ID: u16 = 11;
pub const ALLOY_HULL_DECK_CARD_ID: u16 = 12;
pub const TIDAL_CORAL_SAND_CARD_ID: u16 = 13;

/// Canonical list of all 12 Tier-2/3/4 planet IDs cooked by this module, in galaxy order.
pub const TIER2_PLANET_IDS: [&str; 12] = [
    "neon_angeles",
    "orbital_ring",
    "obsidian_choir",
    "shadow_arcade",
    "gabor_ridge",
    "citadel_city",
    "coral_crown",
    "mutan_foundry",
    "duel_spire",
    "oracle_dread",
    "mainframe",
    "shattered_echo",
];

/// Summary of how each of the 17 planets in `data/planets.2da.tsv` maps to its authoritative
/// playable scene across `scenes.rs`, `procedural_worlds.rs`, and `galaxy_worlds_tier2.rs`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GalaxyPlanetSceneEntry {
    pub planet_id: &'static str,
    pub authority_module: &'static str,
    pub scene_rel_path: &'static str,
}

/// Returns the complete 17/17 galaxy planet-to-scene registry covering every row in `planets.2da.tsv`.
#[must_use]
pub fn all_17_galaxy_planet_scenes() -> Vec<GalaxyPlanetSceneEntry> {
    vec![
        GalaxyPlanetSceneEntry {
            planet_id: "station_zero",
            authority_module: "scenes",
            scene_rel_path: "scenes/station_zero.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "earth",
            authority_module: "scenes+procedural_worlds",
            scene_rel_path: "scenes/earth_coastal_pier.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "orbital_ring",
            authority_module: "galaxy_worlds_tier2",
            scene_rel_path: "scenes/orbital_ring.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "neon_angeles",
            authority_module: "galaxy_worlds_tier2",
            scene_rel_path: "scenes/neon_angeles.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "ahto_pacific",
            authority_module: "procedural_worlds",
            scene_rel_path: "scenes/ahto_pacific_arcology.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "helios_dust",
            authority_module: "procedural_worlds",
            scene_rel_path: "scenes/helios_dust_canyons.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "waldaria",
            authority_module: "scenes+procedural_worlds",
            scene_rel_path: "scenes/waldaria_sasquatch_canopy.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "obsidian_choir",
            authority_module: "galaxy_worlds_tier2",
            scene_rel_path: "scenes/obsidian_choir.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "shadow_arcade",
            authority_module: "galaxy_worlds_tier2",
            scene_rel_path: "scenes/shadow_arcade.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "gabor_ridge",
            authority_module: "galaxy_worlds_tier2",
            scene_rel_path: "scenes/gabor_ridge.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "citadel_city",
            authority_module: "galaxy_worlds_tier2",
            scene_rel_path: "scenes/citadel_city.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "coral_crown",
            authority_module: "galaxy_worlds_tier2",
            scene_rel_path: "scenes/coral_crown.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "mutan_foundry",
            authority_module: "galaxy_worlds_tier2",
            scene_rel_path: "scenes/mutan_foundry.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "duel_spire",
            authority_module: "galaxy_worlds_tier2",
            scene_rel_path: "scenes/duel_spire.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "oracle_dread",
            authority_module: "galaxy_worlds_tier2",
            scene_rel_path: "scenes/oracle_dread.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "mainframe",
            authority_module: "galaxy_worlds_tier2",
            scene_rel_path: "scenes/mainframe.fscn",
        },
        GalaxyPlanetSceneEntry {
            planet_id: "shattered_echo",
            authority_module: "galaxy_worlds_tier2",
            scene_rel_path: "scenes/shattered_echo.fscn",
        },
    ]
}

// ============================================================================
// Extended ResponsePalette & Shared World-Building Helpers
// ============================================================================

/// Builds the full Starlight [`ResponsePalette`] (curated 0..=8 + `LooseDesertSand` 9 +
/// `WetNeonAsphalt` 10, `VolcanicAsh` 11, `AlloyHullDeck` 12, `TidalCoralSand` 13).
#[must_use]
pub fn build_galaxy_response_palette() -> ResponsePalette {
    let mut palette = build_starlight_response_palette();
    palette.cards.push(ResponseCard {
        id: WET_NEON_ASPHALT_CARD_ID,
        name: "WetNeonAsphalt".into(),
        gpu: ResponseCardGpu128 {
            expert_bias: [1.45, 0.12, 0.35, 0.18],
            mech_params: [0.88, 0.48, 5.4, 0.01],
            thermo_hydro: [920.0, 0.75, 0.18, 1200.0],
            combustion: [9999.0, 0.0, 0.0, 0.12],
            optical_wet: [0.58, 0.06, 0.0, 0.18],
            acoustic_modal: [1.12, 2.2, 1.8, 0.35],
            eco_flora: [0.05, 0.85, 0.05, 0.0],
            expert_temp_moist_mtx: [0.05, 0.65, 1.15, 0.15],
        },
    });
    palette.cards.push(ResponseCard {
        id: VOLCANIC_ASH_CARD_ID,
        name: "VolcanicAsh".into(),
        gpu: ResponseCardGpu128 {
            expert_bias: [0.12, 2.15, 0.25, 0.02],
            mech_params: [0.52, 0.35, 3.65, 0.22],
            thermo_hydro: [810.0, 0.19, 0.35, 1150.0],
            combustion: [9999.0, 0.0, 0.0, 0.18],
            optical_wet: [0.42, 0.42, 0.02, 0.10],
            acoustic_modal: [0.58, 1.1, 1.7, 2.9],
            eco_flora: [0.01, 0.98, 0.05, 0.0],
            expert_temp_moist_mtx: [0.08, 0.85, 0.35, 1.30],
        },
    });
    palette.cards.push(ResponseCard {
        id: ALLOY_HULL_DECK_CARD_ID,
        name: "AlloyHullDeck".into(),
        gpu: ResponseCardGpu128 {
            expert_bias: [2.40, 0.04, 0.08, 0.02],
            mech_params: [0.84, 0.42, 6.2, 0.0],
            thermo_hydro: [500.0, 18.0, 0.05, 1450.0],
            combustion: [9999.0, 0.0, 0.0, 0.22],
            optical_wet: [0.24, 0.05, 0.0, 0.32],
            acoustic_modal: [1.48, 3.1, 1.6, 0.15],
            eco_flora: [0.0, 1.0, 0.0, 0.0],
            expert_temp_moist_mtx: [0.02, 0.35, 0.90, 0.05],
        },
    });
    palette.cards.push(ResponseCard {
        id: TIDAL_CORAL_SAND_CARD_ID,
        name: "TidalCoralSand".into(),
        gpu: ResponseCardGpu128 {
            expert_bias: [0.10, 2.05, 0.45, 0.12],
            mech_params: [0.50, 0.40, 3.9, 0.19],
            thermo_hydro: [860.0, 0.34, 0.48, 1650.0],
            combustion: [9999.0, 0.0, 0.0, 0.50],
            optical_wet: [0.54, 0.18, 0.06, 0.42],
            acoustic_modal: [0.68, 1.4, 2.0, 2.4],
            eco_flora: [0.20, 0.72, 0.15, 0.0],
            expert_temp_moist_mtx: [0.02, 0.95, 0.65, 1.15],
        },
    });
    palette
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() <= 1e-6 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn next_node_id(scene: &IrScene) -> NodeId {
    let max_idx = scene.nodes.keys().map(|id| id.index).max().unwrap_or(1);
    NodeId::new(max_idx + 1, 1).expect("node generation is non-zero")
}

fn link_rooms(vis: &mut BTreeMap<String, Vec<String>>, a: &str, b: &str) {
    let ea = vis.entry(a.to_string()).or_default();
    if !ea.iter().any(|r| r == b) {
        ea.push(b.to_string());
    }
    let eb = vis.entry(b.to_string()).or_default();
    if !eb.iter().any(|r| r == a) {
        eb.push(a.to_string());
    }
}

fn push_flat_walkmesh(
    out: &mut Vec<WalkmeshTriangle>,
    room_id: &str,
    center: [f32; 3],
    half_x: f32,
    half_z: f32,
    surface: WalkmeshSurfaceKind,
) {
    let x0 = center[0] - half_x;
    let x1 = center[0] + half_x;
    let z0 = center[2] - half_z;
    let z1 = center[2] + half_z;
    let y = center[1];
    let a = [x0, y, z0];
    let b = [x1, y, z0];
    let c = [x1, y, z1];
    let d = [x0, y, z1];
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

/// Appends a contiguous sloped walkable bridge quad joining room `a`'s center to room `b`'s center
/// so every `.vis`-connected room pair has zero unwalkable gaps between zones.
fn push_contiguous_corridor_walkmesh(
    out: &mut Vec<WalkmeshTriangle>,
    owner_room_id: &str,
    a: [f32; 3],
    b: [f32; 3],
    half_width_m: f32,
    surface: WalkmeshSurfaceKind,
) {
    let pa = Vec2::new(a[0], a[2]);
    let pb = Vec2::new(b[0], b[2]);
    let delta = pb - pa;
    if delta.length_squared() <= 1e-4 {
        return;
    }
    let dir = delta.normalize();
    let perp = Vec2::new(-dir.y, dir.x) * half_width_m.max(2.0);
    let v0 = [a[0] + perp.x, a[1], a[2] + perp.y];
    let v1 = [a[0] - perp.x, a[1], a[2] - perp.y];
    let v2 = [b[0] - perp.x, b[1], b[2] - perp.y];
    let v3 = [b[0] + perp.x, b[1], b[2] + perp.y];
    out.push(WalkmeshTriangle {
        room_id: owner_room_id.to_string(),
        vertices: [v0, v1, v2],
        surface,
    });
    out.push(WalkmeshTriangle {
        room_id: owner_room_id.to_string(),
        vertices: [v0, v2, v3],
        surface,
    });
}

/// Generates both per-room floor quads and contiguous sloped connecting strips across every
/// room link in `visibility`.
fn build_contiguous_zone_walkmesh(
    rooms: &[RoomLayoutEntry],
    visibility: &BTreeMap<String, Vec<String>>,
    room_surfaces: &BTreeMap<&str, WalkmeshSurfaceKind>,
    bridge_surface: WalkmeshSurfaceKind,
) -> Vec<WalkmeshTriangle> {
    let mut walkmesh = Vec::with_capacity(rooms.len() * 4);
    let by_id: BTreeMap<&str, &RoomLayoutEntry> =
        rooms.iter().map(|r| (r.room_id.as_str(), r)).collect();

    for room in rooms {
        let surface = room_surfaces
            .get(room.room_id.as_str())
            .copied()
            .unwrap_or(WalkmeshSurfaceKind::Walk);
        push_flat_walkmesh(
            &mut walkmesh,
            &room.room_id,
            room.position,
            room.bounds_half_extents[0],
            room.bounds_half_extents[2],
            surface,
        );
    }

    for (src, dsts) in visibility {
        let Some(room_a) = by_id.get(src.as_str()) else {
            continue;
        };
        for dst in dsts {
            if src.as_str() >= dst.as_str() {
                continue;
            }
            let Some(room_b) = by_id.get(dst.as_str()) else {
                continue;
            };
            push_contiguous_corridor_walkmesh(
                &mut walkmesh,
                src,
                room_a.position,
                room_b.position,
                4.0,
                bridge_surface,
            );
        }
    }

    walkmesh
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

fn make_return_dove_transition(
    id: &str,
    room_id: &str,
    position: [f32; 3],
    yaw_deg: f32,
) -> AreaPlacement {
    let mut pl = make_placement(
        id,
        room_id,
        AreaPlacementKind::ModuleTransition,
        "ship_home",
        Some("res://assets/kits/platinum_dove/landing_pad.kit.json"),
        position,
        yaw_deg,
        &["module_transition", "ship_return"],
    );
    pl.target_module = Some("platinum_dove".into());
    pl.target_waypoint = Some("wp_dove_boarding_ramp".into());
    pl
}

fn cook_rock_proto(
    archetype: RockArchetype,
    radius_m: f32,
    height_m: f32,
    seed: u64,
) -> (usize, usize, u16) {
    let mut cfg = RockForgeConfig::preset(archetype, radius_m, height_m, seed);
    cfg.subdivisions = 6;
    let mesh = RockForgeGenerator::build(&cfg).expect("valid RockForge preset");
    (
        mesh.vertices.len(),
        mesh.indices.len() / 3,
        mesh.response_card_id,
    )
}

fn cook_tree_proto(
    species: TreeSpeciesPreset,
    season: TreeSeasonState,
    maturity: f32,
    seed: u64,
) -> BotanicalTreeStats {
    let mut cfg = BotanicalTreeConfig::for_species(species);
    cfg.season = season;
    cfg.maturity = maturity.clamp(0.25, 1.0);
    cfg.radial_segments = [6, 5, 4, 3];
    BotanicalTreeGenerator::generate(&cfg, seed).stats
}

#[allow(clippy::too_many_arguments)]
fn scatter_cleared_rocks(
    prefix: &str,
    ground: &mut SharedGroundField,
    river: Option<&ProceduralRiverGenerator>,
    archetype: RockArchetype,
    seed: u64,
    anchors: &[(f32, f32, f32, f32)],
    max_cascade: usize,
) -> Vec<PlacedRockOutcrop> {
    let proto = cook_rock_proto(archetype, 3.8, 8.2, seed ^ 0xA0C4);
    let mut out = Vec::new();

    for (idx, &(x, z, radius, height)) in anchors.iter().enumerate() {
        if ground.is_clear_for_prop(x, z, radius, river) {
            let gy = ground.sample_height(x, z);
            out.push(PlacedRockOutcrop {
                id: format!("{prefix}_outcrop_{idx:02}"),
                archetype,
                position: [x, gy - 0.5, z],
                rotation_yaw_deg: (idx as f32 * 43.0) % 360.0,
                radius_m: radius,
                height_m: height,
                vertex_count: proto.0,
                triangle_count: proto.1,
                response_card_id: proto.2,
                ground_revision: ground.revision,
            });
        }
    }

    if max_cascade > 0 {
        let cascade = generate_rock_cascade(
            &RockCascadeConfig {
                bounds_min_xz: [ground.bounds_min_xz[0] + 6.0, ground.bounds_min_xz[1] + 6.0],
                bounds_max_xz: [ground.bounds_max_xz[0] - 6.0, ground.bounds_max_xz[1] - 6.0],
                sample_step_m: 12.0,
                cliff_slope_min_rad: 0.28,
                seed: seed ^ 0xCA5C_AD3E,
                ..Default::default()
            },
            |x, z| {
                let h = ground.sample_height(x, z);
                let normal = ground.sample_normal(x, z);
                let slope_rad = normal.y.clamp(-1.0, 1.0).acos();
                let moisture = ground.sample_moisture(x, z);
                TerrainSampleInput {
                    height_m: h,
                    normal,
                    slope_rad,
                    curvature: 0.0,
                    flow_accum: 1.0 + moisture * 4.0,
                    moisture,
                }
            },
        );

        let valid_deltas: Vec<_> = cascade
            .height_deltas
            .iter()
            .copied()
            .filter(|d| ground.is_clear_for_prop(d.x, d.z, d.radius_m, river))
            .collect();
        if !valid_deltas.is_empty() {
            apply_height_deltas_to_grid(
                &mut ground.heights,
                ground.grid_w,
                ground.grid_h,
                ground.bounds_min_xz,
                ground.cell_size_m,
                &valid_deltas,
            );
            ground.bump_revision();
        }

        let mut added = 0usize;
        for rock in cascade.rocks {
            if added >= max_cascade {
                break;
            }
            if !ground.is_clear_for_prop(rock.position.x, rock.position.z, rock.radius_m, river) {
                continue;
            }
            let gy = ground.sample_height(rock.position.x, rock.position.z);
            let (_, yaw, _) = rock.rotation.to_euler(bevy_math::EulerRot::YXZ);
            out.push(PlacedRockOutcrop {
                id: format!("{prefix}_cascade_{added:02}"),
                archetype,
                position: [rock.position.x, gy - rock.radius_m * 0.2, rock.position.z],
                rotation_yaw_deg: yaw.to_degrees(),
                radius_m: rock.radius_m,
                height_m: rock.radius_m * 1.35,
                vertex_count: proto.0,
                triangle_count: proto.1,
                response_card_id: proto.2,
                ground_revision: ground.revision,
            });
            added += 1;
        }
    }

    // Stamp final authoritative ground_revision on all placed outcrops.
    for rock in &mut out {
        rock.ground_revision = ground.revision;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn scatter_cleared_trees(
    prefix: &str,
    ground: &SharedGroundField,
    river: Option<&ProceduralRiverGenerator>,
    species: TreeSpeciesPreset,
    season: TreeSeasonState,
    seed: u64,
    target_count: usize,
    scale_range: (f32, f32),
) -> Vec<PlacedBotanicalTree> {
    if target_count == 0 {
        return Vec::new();
    }
    let stats = cook_tree_proto(species, season, 0.9, seed ^ 0x72EE);
    let mut rng = SeedTreeRng::from_seed(seed ^ 0xF10A_9999);
    let mut out = Vec::with_capacity(target_count);

    for _ in 0..(target_count * 12) {
        if out.len() >= target_count {
            break;
        }
        let tx = rng.range_f32(ground.bounds_min_xz[0] + 6.0, ground.bounds_max_xz[0] - 6.0);
        let tz = rng.range_f32(ground.bounds_min_xz[1] + 6.0, ground.bounds_max_xz[1] - 6.0);
        let trunk_r = rng.range_f32(0.85, 1.45);
        if !ground.is_clear_for_prop(tx, tz, trunk_r, river) {
            continue;
        }
        if ground.sample_slope_rad(tx, tz) > 0.72 {
            continue;
        }
        if let Some(sea_y) = ground.sea_level_m
            && ground.sample_height(tx, tz) < sea_y + 0.6
        {
            continue;
        }
        let gy = ground.sample_height(tx, tz);
        out.push(PlacedBotanicalTree {
            id: format!("{prefix}_tree_{:02}", out.len()),
            species,
            position: [tx, gy, tz],
            rotation_yaw_deg: rng.range_f32(0.0, 360.0),
            scale: rng.range_f32(scale_range.0, scale_range.1),
            trunk_radius_m: trunk_r,
            bark_triangles: stats.bark_triangle_count,
            canopy_triangles: stats.canopy_triangle_count,
            tree_hash: stats.deterministic_hash,
            ground_revision: ground.revision,
        });
    }
    out
}

/// Populates a [`WorldField`] over `ground` using a biome-specific cell classifier, then stamps
/// deterministic wet/low-grip and dry/high-grip probe cells so surface physics verification is exact.
fn populate_world_field<F>(
    ground: &SharedGroundField,
    wet_probe_pos: Vec3,
    wet_probe_cell: WorldFieldCellUnpacked,
    dry_probe_pos: Vec3,
    dry_probe_cell: WorldFieldCellUnpacked,
    classify: F,
) -> WorldField
where
    F: Fn(f32, f32, f32, f32) -> WorldFieldCellUnpacked,
{
    let mut wf = WorldField::new(ground.cell_size_m);
    for gz in 0..ground.grid_h {
        let z = ground.bounds_min_xz[1] + gz as f32 * ground.cell_size_m;
        for gx in 0..ground.grid_w {
            let x = ground.bounds_min_xz[0] + gx as f32 * ground.cell_size_m;
            let h = ground.sample_height(x, z);
            let m = ground.sample_moisture(x, z);
            let coord = wf.world_to_cell(Vec3::new(x, h, z));
            let unpacked = classify(x, h, z, m);
            wf.set_cell(coord, WorldFieldCell32::from_unpacked(&unpacked));
        }
    }
    wf.set_cell(
        wf.world_to_cell(wet_probe_pos),
        WorldFieldCell32::from_unpacked(&wet_probe_cell),
    );
    wf.set_cell(
        wf.world_to_cell(dry_probe_pos),
        WorldFieldCell32::from_unpacked(&dry_probe_cell),
    );
    wf
}

struct Tier2WaterSpec<'a> {
    name: &'a str,
    position: [f32; 3],
    swell_height: f64,
    choppiness: f64,
    wind_speed: f64,
    foam_threshold: f64,
    jerlov_turbidity: f64,
    depth_min_m: f64,
    authority: &'a str,
    biome_tag: &'a str,
}

struct Tier2EnvSpec<'a> {
    solar_time_hours: f64,
    day_of_year: f64,
    latitude_deg: f64,
    turbidity: f64,
    fog_density: f64,
    wetness: f64,
    noir_mist: bool,
    kotor_parity: &'a str,
    biome_name: &'a str,
    surface_card_label: &'a str,
    water: Option<Tier2WaterSpec<'a>>,
}

/// Validates `pkg`, exports via [`export_playable_ir_scene`], and enriches the `IrScene` with
/// WorldEnvironment tuning, `ProceduralGroundRevision`, optional `OceanWater3D`, `RockForge`,
/// `BotanicalTree`, and optional extra domain nodes (such as Mutan Foundry's `FactoryNetwork`).
#[allow(clippy::too_many_arguments)]
fn enrich_tier2_ir_scene(
    pkg: &FmodAreaPackage,
    env: &Tier2EnvSpec<'_>,
    ground: &SharedGroundField,
    world_field: &WorldField,
    plunge_pools: &[PlungePoolAnchor],
    vents: &[HydrothermalVentAnchor],
    rocks: &[PlacedRockOutcrop],
    trees: &[PlacedBotanicalTree],
) -> Result<IrScene, KotorModuleError> {
    let mut scene = export_playable_ir_scene(pkg)?;
    let root_id = NodeId::new(1, 1).expect("root node exists");

    for node in scene.nodes.values_mut() {
        if node.class_name == "WorldEnvironment" {
            node.properties
                .insert("solar_time_hours".into(), IrValue::F64(env.solar_time_hours));
            node.properties
                .insert("day_of_year".into(), IrValue::F64(env.day_of_year));
            node.properties
                .insert("latitude_deg".into(), IrValue::F64(env.latitude_deg));
            node.properties
                .insert("turbidity".into(), IrValue::F64(env.turbidity));
            node.properties
                .insert("fog_density".into(), IrValue::F64(env.fog_density));
            node.properties
                .insert("wetness".into(), IrValue::F64(env.wetness));
            node.properties.insert(
                "kotor_parity".into(),
                IrValue::String(env.kotor_parity.into()),
            );
            node.properties
                .insert("biome".into(), IrValue::String(env.biome_name.into()));
            if env.noir_mist && !node.groups.iter().any(|g| g == "noir") {
                node.groups.push("noir".into());
            }
        }
    }

    if let Some(water) = &env.water {
        let wid = next_node_id(&scene);
        let mut props = BTreeMap::new();
        props.insert("position".into(), IrValue::Vec3(water.position));
        props.insert("swell_height".into(), IrValue::F64(water.swell_height));
        props.insert("choppiness".into(), IrValue::F64(water.choppiness));
        props.insert("wind_speed".into(), IrValue::F64(water.wind_speed));
        props.insert("foam_threshold".into(), IrValue::F64(water.foam_threshold));
        props.insert(
            "jerlov_turbidity".into(),
            IrValue::F64(water.jerlov_turbidity),
        );
        props.insert("depth_min_m".into(), IrValue::F64(water.depth_min_m));
        props.insert(
            "water_authority".into(),
            IrValue::String(water.authority.into()),
        );
        props.insert(
            "water_biome_tag".into(),
            IrValue::String(water.biome_tag.into()),
        );
        scene.nodes.insert(
            wid,
            IrNode {
                id: wid,
                name: water.name.into(),
                class_name: "OceanWater3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: props,
                groups: vec!["water".into(), water.biome_tag.into()],
            },
        );
        scene
            .feel_overrides
            .insert("water.swell_height".into(), water.swell_height);
        scene
            .feel_overrides
            .insert("water.wind_speed".into(), water.wind_speed);
        scene
            .feel_overrides
            .insert("water.choppiness".into(), water.choppiness);
    }

    let (min_e, max_e) = ground.elevation_range();
    let rev_id = next_node_id(&scene);
    let mut rev_props = BTreeMap::new();
    rev_props.insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
    rev_props.insert(
        "ground_revision".into(),
        IrValue::I64(ground.revision as i64),
    );
    rev_props.insert(
        "ground_digest_hex".into(),
        IrValue::String(format!("{:016x}", ground.digest_fnv1a64())),
    );
    rev_props.insert(
        "world_field_cells".into(),
        IrValue::I64(world_field.populated_cell_count() as i64),
    );
    rev_props.insert(
        "world_field_digest_hex".into(),
        IrValue::String(format!("{:016x}", world_field.digest_fnv1a())),
    );
    rev_props.insert(
        "surface_response_profile".into(),
        IrValue::String(env.surface_card_label.into()),
    );
    rev_props.insert("min_elevation_m".into(), IrValue::F64(f64::from(min_e)));
    rev_props.insert("max_elevation_m".into(), IrValue::F64(f64::from(max_e)));
    rev_props.insert("rock_outcrop_count".into(), IrValue::I64(rocks.len() as i64));
    rev_props.insert("botanical_tree_count".into(), IrValue::I64(trees.len() as i64));
    rev_props.insert(
        "corridor_count".into(),
        IrValue::I64(ground.corridors.len() as i64),
    );
    rev_props.insert(
        "reef_clearance_count".into(),
        IrValue::I64(ground.reef_clearances.len() as i64),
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

    for (idx, pool) in plunge_pools.iter().enumerate() {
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
            "mist_intensity".into(),
            IrValue::F64(f64::from(pool.mist_intensity)),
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
                groups: vec!["water".into(), "plunge_pool".into()],
            },
        );
    }

    for (idx, vent) in vents.iter().enumerate() {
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
        scene.nodes.insert(
            nid,
            IrNode {
                id: nid,
                name: format!("ThermalVentAnchor_{idx:02}"),
                class_name: "Area3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: props,
                groups: vec!["thermal_vent".into(), "hazard_plume".into()],
            },
        );
    }

    for rock in rocks.iter().take(6) {
        let nid = next_node_id(&scene);
        let mut props = BTreeMap::new();
        props.insert("position".into(), IrValue::Vec3(rock.position));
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

    for tree in trees.iter().take(6) {
        let nid = next_node_id(&scene);
        let mut props = BTreeMap::new();
        props.insert("position".into(), IrValue::Vec3(tree.position));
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

// ============================================================================
// 1. Neon Angeles (Taris parity, 6 zones, NeonCyberCity, rain_puddles)
// ============================================================================

/// Cooks **Neon Angeles** (Taris parity, 6 zones): rain-drenched cyber-city with
/// JemMobile neon highway lanes, Misfits broadcast plaza, storm drainage canal,
/// and `WetNeonAsphalt` rain puddles in `WorldField`.
pub fn cook_neon_angeles() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0x4E45_4F4E_0001_u64;
    let jemmobile_lane = GroundCorridor {
        id: "neon_angeles_jemmobile_lanes".into(),
        kind: CorridorKind::SkimmerRaceTrack,
        half_width_m: 8.5,
        waypoints_xz: vec![[-40.0, 36.0], [-14.0, 14.0], [16.0, -8.0], [42.0, -32.0]],
    };
    let plaza_clearance = ReefClearanceZone {
        id: "misfits_broadcast_plaza_pad".into(),
        center_xz: [-12.0, -18.0],
        radius_m: 15.0,
        purpose: "Misfits broadcast stage & crowd amphitheater".into(),
    };

    // Urban storm drain canal carved on the eastern understreet edge.
    let canal_pts = vec![
        Vec3::new(34.0, 1.8, 44.0),
        Vec3::new(36.0, 1.2, 16.0),
        Vec3::new(35.0, 0.5, -14.0),
        Vec3::new(36.0, -0.2, -44.0),
    ];
    let canal_meta = vec![
        WaterSplineNodeMeta {
            depth: 0.9,
            flow_speed: 2.0,
            river_half_width: 4.0,
            audio_intensity: 0.5,
            turbulence: 0.3,
        };
        4
    ];
    let river = ProceduralRiverGenerator::new(
        canal_pts,
        canal_meta,
        false,
        ProceduralRiverConfig {
            sample_step_m: 2.0,
            bank_shoulder_width_m: 3.5,
            ..Default::default()
        },
    );

    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-54.0, -54.0],
        [54.0, 54.0],
        3.0,
        None,
        vec![jemmobile_lane],
        vec![plaza_clearance],
        2.0,
        |x, z| {
            let tier_upper = smoothstep(8.0, 26.0, z) * 4.5;
            let understreet = -smoothstep(-28.0, -44.0, z) * 3.0;
            let h = 2.0 + tier_upper + understreet + (x * 0.05).sin() * 0.35;
            let rain_moist = (0.58 + 0.25 * (x * 0.14 + z * 0.11).sin().abs()).clamp(0.2, 0.95);
            (h, rain_moist)
        },
    );
    ground.apply_river_carve(&river);

    let palette = build_galaxy_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: 15.0,
        humidity: 0.88,
        wind_speed_mps: 6.5,
        precip_rate: 0.45,
    };

    let wet_probe_pos = Vec3::new(-12.0, ground.sample_height(-12.0, 12.0), 12.0);
    let dry_probe_pos = Vec3::new(-38.0, ground.sample_height(-38.0, 34.0), 34.0);
    let world_field = populate_world_field(
        &ground,
        wet_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 14.0,
            moisture: 0.96,
            liquid_fraction: 0.48,
            compaction: 0.92,
            looseness: 0.04,
            water_depth_m: 0.06,
            response_palette_id: WET_NEON_ASPHALT_CARD_ID,
            semantic_dict_id: WET_NEON_ASPHALT_CARD_ID,
            active_tier: ActiveTier::Hz15,
            dirty_bits: DIRTY_HYDRO,
            ..Default::default()
        },
        dry_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 18.0,
            moisture: 0.04,
            liquid_fraction: 0.0,
            compaction: 0.98,
            looseness: 0.01,
            water_depth_m: 0.0,
            response_palette_id: ResponseCardId::Granite.as_u16(),
            semantic_dict_id: ResponseCardId::Granite.as_u16(),
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        },
        |x, h, z, m| {
            let carve = river.evaluate_river_terrain_carve(x, z, h);
            if carve.is_submerged {
                WorldFieldCellUnpacked {
                    temperature_c: 13.0,
                    moisture: 1.0,
                    liquid_fraction: 1.0,
                    water_depth_m: carve.channel_depth.max(0.3),
                    response_palette_id: ResponseCardId::SeaFoamWater.as_u16(),
                    semantic_dict_id: ResponseCardId::SeaFoamWater.as_u16(),
                    active_tier: ActiveTier::Hz15,
                    dirty_bits: DIRTY_HYDRO,
                    ..Default::default()
                }
            } else {
                WorldFieldCellUnpacked {
                    temperature_c: 15.0,
                    moisture: m,
                    liquid_fraction: (m * 0.42).clamp(0.0, 0.5),
                    compaction: 0.94,
                    looseness: 0.03,
                    water_depth_m: if m > 0.72 { 0.04 } else { 0.0 },
                    response_palette_id: WET_NEON_ASPHALT_CARD_ID,
                    semantic_dict_id: WET_NEON_ASPHALT_CARD_ID,
                    active_tier: ActiveTier::Hz5,
                    dirty_bits: DIRTY_HYDRO,
                    ..Default::default()
                }
            }
        },
    );

    let rocks = scatter_cleared_rocks(
        "neon_angeles_pier",
        &mut ground,
        Some(&river),
        RockArchetype::BlockyGranite,
        seed,
        &[(-44.0, -36.0, 3.8, 7.5), (46.0, 28.0, 4.0, 8.2), (-46.0, 6.0, 3.5, 6.8)],
        6,
    );
    let trees = scatter_cleared_trees(
        "neon_angeles_boulevard",
        &ground,
        Some(&river),
        TreeSpeciesPreset::UrbanStreetOak,
        TreeSeasonState::Summer,
        seed,
        10,
        (0.95, 1.3),
    );

    let rooms = vec![
        RoomLayoutEntry {
            room_id: "skyway_landing_pad".into(),
            kit_asset: "res://assets/kits/neon_angeles/skyway_pad.kit.json".into(),
            position: [-36.0, ground.sample_height(-36.0, 34.0), 34.0],
            rotation_yaw_deg: -45.0,
            bounds_half_extents: [12.0, 6.0, 12.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "jemmobile_neon_lanes".into(),
            kit_asset: "res://assets/kits/neon_angeles/jemmobile_lanes.kit.json".into(),
            position: [-12.0, ground.sample_height(-12.0, 12.0), 12.0],
            rotation_yaw_deg: -45.0,
            bounds_half_extents: [14.0, 6.0, 14.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "misfits_broadcast_plaza".into(),
            kit_asset: "res://assets/kits/neon_angeles/misfits_plaza.kit.json".into(),
            position: [-12.0, ground.sample_height(-12.0, -18.0), -18.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [14.0, 8.0, 14.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "starlight_arcade_strip".into(),
            kit_asset: "res://assets/kits/neon_angeles/arcade_strip.kit.json".into(),
            position: [14.0, ground.sample_height(14.0, 8.0), 8.0],
            rotation_yaw_deg: 90.0,
            bounds_half_extents: [12.0, 6.0, 12.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "understreet_rain_drain".into(),
            kit_asset: "res://assets/kits/neon_angeles/rain_drain.kit.json".into(),
            position: [18.0, ground.sample_height(18.0, -22.0), -22.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [12.0, 5.0, 12.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "static_choir_substation".into(),
            kit_asset: "res://assets/kits/neon_angeles/static_substation.kit.json".into(),
            position: [-12.0, ground.sample_height(-12.0, -44.0), -44.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [12.0, 6.0, 10.0],
            planar_reflection: false,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "skyway_landing_pad", "jemmobile_neon_lanes");
    link_rooms(&mut visibility, "jemmobile_neon_lanes", "misfits_broadcast_plaza");
    link_rooms(&mut visibility, "jemmobile_neon_lanes", "starlight_arcade_strip");
    link_rooms(&mut visibility, "starlight_arcade_strip", "understreet_rain_drain");
    link_rooms(&mut visibility, "misfits_broadcast_plaza", "understreet_rain_drain");
    link_rooms(&mut visibility, "misfits_broadcast_plaza", "static_choir_substation");

    let mut surfaces = BTreeMap::new();
    surfaces.insert("skyway_landing_pad", WalkmeshSurfaceKind::Metal);
    surfaces.insert("jemmobile_neon_lanes", WalkmeshSurfaceKind::NeonGlass);
    surfaces.insert("misfits_broadcast_plaza", WalkmeshSurfaceKind::NeonGlass);
    surfaces.insert("starlight_arcade_strip", WalkmeshSurfaceKind::Walk);
    surfaces.insert("understreet_rain_drain", WalkmeshSurfaceKind::Water);
    surfaces.insert("static_choir_substation", WalkmeshSurfaceKind::Metal);
    let walkmesh = build_contiguous_zone_walkmesh(
        &rooms,
        &visibility,
        &surfaces,
        WalkmeshSurfaceKind::Walk,
    );

    let p0 = rooms[0].position;
    let p1 = rooms[1].position;
    let p2 = rooms[2].position;
    let p3 = rooms[3].position;
    let p4 = rooms[4].position;
    let p5 = rooms[5].position;

    let mut ice_term = make_placement(
        "term_neon_substation_ice",
        "static_choir_substation",
        AreaPlacementKind::IceTerminal,
        "term_neon_substation_ice",
        Some("res://assets/kits/neon_angeles/ice_console.kit.json"),
        [p5[0] + 4.0, p5[1], p5[2]],
        -90.0,
        &["ice_terminal", "interactive"],
    );
    ice_term.locked = true;
    ice_term.security_dc = 14;

    let placements = vec![
        make_placement(
            "wp_neon_angeles_arrival",
            "skyway_landing_pad",
            AreaPlacementKind::Waypoint,
            "wp_neon_angeles_arrival",
            None,
            p0,
            -45.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_neon_hero",
            "skyway_landing_pad",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [p0[0] + 2.0, p0[1], p0[2] - 2.0],
            -45.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "placeable_jemmobile_coupe",
            "jemmobile_neon_lanes",
            AreaPlacementKind::Placeable,
            "placeable_jemmobile_coupe",
            Some("res://assets/vehicles/jemmobile.mesh.json"),
            p1,
            -45.0,
            &["jemmobile", "vehicle", "interactive"],
        ),
        make_placement(
            "npc_pizzazz_broadcast",
            "misfits_broadcast_plaza",
            AreaPlacementKind::Npc,
            "rival_pizzazz",
            Some("res://assets/personas/vesper.persona.json"),
            [p2[0], p2[1], p2[2] - 4.0],
            180.0,
            &["rivals", "misfits", "dialogue"],
        ),
        make_placement(
            "wb_neon_arcade_bench",
            "starlight_arcade_strip",
            AreaPlacementKind::Workbench,
            "wb_neon_arcade_bench",
            Some("res://assets/props/amp_workbench.mesh.json"),
            [p3[0] + 3.0, p3[1], p3[2]],
            -90.0,
            &["workbench", "interactive"],
        ),
        make_placement(
            "enemy_understreet_static_01",
            "understreet_rain_drain",
            AreaPlacementKind::Npc,
            "order_bad",
            Some("res://assets/enemies/static_raider.mesh.json"),
            p4,
            90.0,
            &["enemies", "gas_combatant", "ztarget_target"],
        ),
        ice_term,
        make_return_dove_transition(
            "trans_return_dove_neon_angeles",
            "skyway_landing_pad",
            [p0[0] - 5.0, p0[1], p0[2] + 5.0],
            135.0,
        ),
    ];

    let area_package = FmodAreaPackage {
        module_id: "neon_angeles".into(),
        display_name_id: "planet_neon_angeles".into(),
        sky_preset: "neon_cyber_rain_noir".into(),
        music_stem_manifest: "res://assets/audio/stems/neon_angeles.stems.json".into(),
        default_spawn_waypoint: "wp_neon_angeles_arrival".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    };

    let plunge_pools = river.plunge_pool_anchors().to_vec();
    let crossings = river.crossing_candidates().to_vec();
    let ir_scene = enrich_tier2_ir_scene(
        &area_package,
        &Tier2EnvSpec {
            solar_time_hours: 21.8,
            day_of_year: 310.0,
            latitude_deg: 34.05,
            turbidity: 4.2,
            fog_density: 0.015,
            wetness: 0.88,
            noir_mist: true,
            kotor_parity: "Taris",
            biome_name: "NeonCyberCity",
            surface_card_label: "WetNeonAsphalt+RainPuddles",
            water: Some(Tier2WaterSpec {
                name: "NeonAngelesRainCanal",
                position: [35.0, 0.5, 0.0],
                swell_height: 0.14,
                choppiness: 0.42,
                wind_speed: 6.5,
                foam_threshold: 0.65,
                jerlov_turbidity: 0.48,
                depth_min_m: -1.4,
                authority: "ProceduralRiverGenerator+WorldField",
                biome_tag: "rain_puddles",
            }),
        },
        &ground,
        &world_field,
        &plunge_pools,
        &[],
        &rocks,
        &trees,
    )?;

    Ok(ProceduralPlanetCook {
        world_id: "neon_angeles",
        display_name: "Neon Angeles (Hologram City)",
        scene_rel_path: Some("scenes/neon_angeles.fscn"),
        water_biome: None,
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

// ============================================================================
// 2. Orbital Ring (Telos parity, 5 zones, OrbitalPolarIce, PowderSnow vault)
// ============================================================================

/// Cooks **Orbital Ring (Haven Wheel)** (Telos parity, 5 zones): orbital concourse
/// promenade, restoration bio-dome, cryo-tram bridge, and polar `PowderSnow` ice vault.
pub fn cook_orbital_ring() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0x0B17_A102_u64;
    let promenade = GroundCorridor {
        id: "orbital_ring_promenade_arc".into(),
        kind: CorridorKind::ArcologyPromenade,
        half_width_m: 7.5,
        waypoints_xz: vec![[-34.0, 26.0], [-12.0, 12.0], [10.0, -4.0], [28.0, -28.0]],
    };

    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-52.0, -52.0],
        [52.0, 52.0],
        3.0,
        None,
        vec![promenade],
        Vec::new(),
        2.0,
        |x, z| {
            let polar_drop = -smoothstep(-8.0, -34.0, z) * 9.5;
            let ring_camber = (x * 0.04).cos() * 0.8;
            let h = 6.0 + polar_drop + ring_camber;
            let snow_moist = smoothstep(-4.0, -28.0, z) * 0.72 + 0.08;
            (h, snow_moist)
        },
    );

    let palette = build_galaxy_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: -8.0,
        humidity: 0.62,
        wind_speed_mps: 5.5,
        precip_rate: 0.30,
    };

    // Wet/low-grip probe in the sub-zero polar PowderSnow / WetSlush ice vault vs dry heated AlloyHullDeck.
    let wet_probe_pos = Vec3::new(28.0, ground.sample_height(28.0, -32.0), -32.0);
    let dry_probe_pos = Vec3::new(-34.0, ground.sample_height(-34.0, 26.0), 26.0);
    let world_field = populate_world_field(
        &ground,
        wet_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: -14.0,
            moisture: 0.82,
            liquid_fraction: 0.18,
            compaction: 0.22,
            looseness: 0.88,
            water_depth_m: 0.0,
            response_palette_id: ResponseCardId::PowderSnow.as_u16(),
            semantic_dict_id: ResponseCardId::PowderSnow.as_u16(),
            active_tier: ActiveTier::Hz15,
            dirty_bits: DIRTY_THERMO | DIRTY_MECH,
            ..Default::default()
        },
        dry_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 20.5,
            moisture: 0.03,
            liquid_fraction: 0.0,
            compaction: 0.99,
            looseness: 0.0,
            water_depth_m: 0.0,
            response_palette_id: ALLOY_HULL_DECK_CARD_ID,
            semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        },
        |_x, _h, z, m| {
            if z < -18.0 {
                WorldFieldCellUnpacked {
                    temperature_c: -12.5,
                    moisture: m.max(0.75),
                    liquid_fraction: 0.14,
                    compaction: 0.28,
                    looseness: 0.82,
                    response_palette_id: ResponseCardId::PowderSnow.as_u16(),
                    semantic_dict_id: ResponseCardId::PowderSnow.as_u16(),
                    active_tier: ActiveTier::Hz15,
                    dirty_bits: DIRTY_THERMO | DIRTY_MECH,
                    ..Default::default()
                }
            } else if z < -6.0 {
                WorldFieldCellUnpacked {
                    temperature_c: -1.5,
                    moisture: 0.70,
                    liquid_fraction: 0.45,
                    compaction: 0.45,
                    looseness: 0.45,
                    response_palette_id: ResponseCardId::WetSlush.as_u16(),
                    semantic_dict_id: ResponseCardId::WetSlush.as_u16(),
                    active_tier: ActiveTier::Hz15,
                    dirty_bits: DIRTY_THERMO | DIRTY_HYDRO,
                    ..Default::default()
                }
            } else {
                WorldFieldCellUnpacked {
                    temperature_c: 20.0,
                    moisture: 0.06,
                    liquid_fraction: 0.0,
                    compaction: 0.98,
                    looseness: 0.02,
                    response_palette_id: ALLOY_HULL_DECK_CARD_ID,
                    semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
                    active_tier: ActiveTier::Hz1,
                    ..Default::default()
                }
            }
        },
    );

    let rocks = scatter_cleared_rocks(
        "orbital_ice_rib",
        &mut ground,
        None,
        RockArchetype::SlateSlabs,
        seed,
        &[(42.0, -34.0, 4.2, 9.5), (12.0, -44.0, 4.0, 8.8), (-28.0, -38.0, 3.6, 7.6)],
        5,
    );
    let trees = scatter_cleared_trees(
        "orbital_biodome",
        &ground,
        None,
        TreeSpeciesPreset::AlpinePine,
        TreeSeasonState::WinterSnow,
        seed,
        8,
        (0.85, 1.25),
    );

    let rooms = vec![
        RoomLayoutEntry {
            room_id: "haven_docking_spoke".into(),
            kit_asset: "res://assets/kits/orbital_ring/docking_spoke.kit.json".into(),
            position: [-34.0, ground.sample_height(-34.0, 26.0), 26.0],
            rotation_yaw_deg: -35.0,
            bounds_half_extents: [11.0, 6.0, 11.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "orbital_promenade".into(),
            kit_asset: "res://assets/kits/orbital_ring/promenade.kit.json".into(),
            position: [-12.0, ground.sample_height(-12.0, 12.0), 12.0],
            rotation_yaw_deg: -35.0,
            bounds_half_extents: [13.0, 7.0, 13.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "restoration_conservatory".into(),
            kit_asset: "res://assets/kits/orbital_ring/conservatory.kit.json".into(),
            position: [18.0, ground.sample_height(18.0, 16.0), 16.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [12.0, 8.0, 12.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "cryo_tram_causeway".into(),
            kit_asset: "res://assets/kits/orbital_ring/cryo_causeway.kit.json".into(),
            position: [10.0, ground.sample_height(10.0, -6.0), -6.0],
            rotation_yaw_deg: -40.0,
            bounds_half_extents: [10.0, 5.0, 12.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "polar_ice_vault".into(),
            kit_asset: "res://assets/kits/orbital_ring/polar_ice_vault.kit.json".into(),
            position: [28.0, ground.sample_height(28.0, -32.0), -32.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [14.0, 8.0, 14.0],
            planar_reflection: true,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "haven_docking_spoke", "orbital_promenade");
    link_rooms(&mut visibility, "orbital_promenade", "restoration_conservatory");
    link_rooms(&mut visibility, "orbital_promenade", "cryo_tram_causeway");
    link_rooms(&mut visibility, "cryo_tram_causeway", "polar_ice_vault");

    let mut surfaces = BTreeMap::new();
    surfaces.insert("haven_docking_spoke", WalkmeshSurfaceKind::Metal);
    surfaces.insert("orbital_promenade", WalkmeshSurfaceKind::NeonGlass);
    surfaces.insert("restoration_conservatory", WalkmeshSurfaceKind::Walk);
    surfaces.insert("cryo_tram_causeway", WalkmeshSurfaceKind::Metal);
    surfaces.insert("polar_ice_vault", WalkmeshSurfaceKind::Walk);
    let walkmesh = build_contiguous_zone_walkmesh(
        &rooms,
        &visibility,
        &surfaces,
        WalkmeshSurfaceKind::Metal,
    );

    let p0 = rooms[0].position;
    let p1 = rooms[1].position;
    let p2 = rooms[2].position;
    let p4 = rooms[4].position;

    let placements = vec![
        make_placement(
            "wp_orbital_ring_dock",
            "haven_docking_spoke",
            AreaPlacementKind::Waypoint,
            "wp_orbital_ring_dock",
            None,
            p0,
            -35.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_orbital_hero",
            "haven_docking_spoke",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [p0[0] + 2.0, p0[1], p0[2] - 2.0],
            -35.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "wb_orbital_promenade",
            "orbital_promenade",
            AreaPlacementKind::Workbench,
            "wb_orbital_promenade",
            Some("res://assets/props/amp_workbench.mesh.json"),
            [p1[0] - 4.0, p1[1], p1[2]],
            45.0,
            &["workbench", "interactive"],
        ),
        make_placement(
            "npc_harmonic_restorer",
            "restoration_conservatory",
            AreaPlacementKind::Npc,
            "order_good",
            Some("res://assets/personas/tuner_archivist.persona.json"),
            p2,
            180.0,
            &["friendly", "dialogue"],
        ),
        make_placement(
            "loot_polar_ice_holocron",
            "polar_ice_vault",
            AreaPlacementKind::LootContainer,
            "holocron",
            Some("res://assets/props/prism_cassette_vault.mesh.json"),
            [p4[0], p4[1], p4[2] - 4.0],
            0.0,
            &["ice_vault", "quest_item"],
        ),
        make_return_dove_transition(
            "trans_return_dove_orbital_ring",
            "haven_docking_spoke",
            [p0[0] - 5.0, p0[1], p0[2] + 5.0],
            145.0,
        ),
    ];

    let area_package = FmodAreaPackage {
        module_id: "orbital_ring".into(),
        display_name_id: "planet_orbital_ring".into(),
        sky_preset: "orbital_aurora_ice".into(),
        music_stem_manifest: "res://assets/audio/stems/orbital_ring.stems.json".into(),
        default_spawn_waypoint: "wp_orbital_ring_dock".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    };

    let ir_scene = enrich_tier2_ir_scene(
        &area_package,
        &Tier2EnvSpec {
            solar_time_hours: 10.5,
            day_of_year: 15.0,
            latitude_deg: 72.0,
            turbidity: 1.8,
            fog_density: 0.008,
            wetness: 0.35,
            noir_mist: false,
            kotor_parity: "Telos",
            biome_name: "OrbitalPolarIce",
            surface_card_label: "PowderSnow+WetSlush+AlloyHullDeck",
            water: Some(Tier2WaterSpec {
                name: "PolarIceVaultMeltBasin",
                position: [28.0, p4[1] - 0.5, -32.0],
                swell_height: 0.05,
                choppiness: 0.15,
                wind_speed: 3.0,
                foam_threshold: 0.85,
                jerlov_turbidity: 0.12,
                depth_min_m: -2.0,
                authority: "WorldField+PowderSnow",
                biome_tag: "ice_vault",
            }),
        },
        &ground,
        &world_field,
        &[],
        &[],
        &rocks,
        &trees,
    )?;

    Ok(ProceduralPlanetCook {
        world_id: "orbital_ring",
        display_name: "Orbital Ring (Haven Wheel)",
        scene_rel_path: Some("scenes/orbital_ring.fscn"),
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

// ============================================================================
// 3. Obsidian Choir (Korriban parity, 6 zones, 4 tombs + Dobrai Boss cavern)
// ============================================================================

/// Cooks **Obsidian Choir (Radam Tombworld)** (Korriban parity, 6 zones): ash canyons,
/// 4 ancient Static Choir tombs, Echo Relay vault, and **Dobrai Boss** ichor cavern.
pub fn cook_obsidian_choir() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0x0B51_D1A3_u64;
    let ash_canyon_trail = GroundCorridor {
        id: "obsidian_valley_tomb_road".into(),
        kind: CorridorKind::FootpathTrail,
        half_width_m: 6.5,
        waypoints_xz: vec![[0.0, 40.0], [0.0, 12.0], [0.0, -14.0], [0.0, -40.0]],
    };

    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-54.0, -54.0],
        [54.0, 54.0],
        3.0,
        None,
        vec![ash_canyon_trail],
        Vec::new(),
        2.0,
        |x, z| {
            let canyon_walls = smoothstep(14.0, 42.0, x.abs()) * 14.0;
            let descent = smoothstep(-44.0, 38.0, z) * 6.0;
            let h = 1.0 + descent + canyon_walls + (x * 0.11).cos() * (z * 0.08).sin() * 0.9;
            let ichor_moist = smoothstep(-22.0, -42.0, z) * 0.85 + 0.05;
            (h, ichor_moist)
        },
    );

    let palette = build_galaxy_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: 34.0,
        humidity: 0.18,
        wind_speed_mps: 11.0,
        precip_rate: 0.0,
    };

    // Wet/low-grip ichor shore in Dobrai's cavern vs dry obsidian granite plinth at landing.
    let wet_probe_pos = Vec3::new(0.0, ground.sample_height(0.0, -40.0), -40.0);
    let dry_probe_pos = Vec3::new(0.0, ground.sample_height(0.0, 40.0), 40.0);
    let world_field = populate_world_field(
        &ground,
        wet_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 145.0,
            moisture: 0.94,
            liquid_fraction: 0.56,
            compaction: 0.40,
            looseness: 0.42,
            water_depth_m: 0.12,
            response_palette_id: ResponseCardId::WetBasalt.as_u16(),
            semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
            active_tier: ActiveTier::Hz30,
            dirty_bits: DIRTY_THERMO | DIRTY_HYDRO,
            ..Default::default()
        },
        dry_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 29.0,
            moisture: 0.02,
            liquid_fraction: 0.0,
            compaction: 0.98,
            looseness: 0.02,
            water_depth_m: 0.0,
            response_palette_id: ResponseCardId::Granite.as_u16(),
            semantic_dict_id: ResponseCardId::Granite.as_u16(),
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        },
        |x, _h, z, m| {
            if z < -30.0 && x.abs() < 18.0 {
                WorldFieldCellUnpacked {
                    temperature_c: 130.0,
                    moisture: 0.92,
                    liquid_fraction: 0.52,
                    compaction: 0.42,
                    looseness: 0.35,
                    water_depth_m: 0.15,
                    response_palette_id: ResponseCardId::WetBasalt.as_u16(),
                    semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
                    active_tier: ActiveTier::Hz15,
                    dirty_bits: DIRTY_THERMO | DIRTY_HYDRO,
                    ..Default::default()
                }
            } else {
                WorldFieldCellUnpacked {
                    temperature_c: 36.0,
                    moisture: m.min(0.18),
                    liquid_fraction: 0.0,
                    compaction: 0.34,
                    looseness: 0.78,
                    response_palette_id: VOLCANIC_ASH_CARD_ID,
                    semantic_dict_id: VOLCANIC_ASH_CARD_ID,
                    active_tier: ActiveTier::Hz5,
                    dirty_bits: DIRTY_MECH,
                    ..Default::default()
                }
            }
        },
    );

    let rocks = scatter_cleared_rocks(
        "obsidian_obelisk",
        &mut ground,
        None,
        RockArchetype::ColumnarBasalt,
        seed,
        &[
            (-42.0, 32.0, 4.5, 13.0),
            (42.0, 32.0, 4.5, 13.0),
            (-44.0, -4.0, 4.8, 14.5),
            (44.0, -4.0, 4.8, 14.5),
            (-40.0, -38.0, 4.2, 12.0),
            (40.0, -38.0, 4.2, 12.0),
        ],
        8,
    );

    let ichor_vents = vec![
        HydrothermalVentAnchor {
            position: [-8.0, ground.sample_height(-8.0, -42.0), -42.0],
            depth_m: 1.8,
            updraft_speed_mps: 3.4,
            vent_temp_c: 165.0,
            plume_radius_m: 3.2,
        },
        HydrothermalVentAnchor {
            position: [8.0, ground.sample_height(8.0, -42.0), -42.0],
            depth_m: 1.8,
            updraft_speed_mps: 3.6,
            vent_temp_c: 172.0,
            plume_radius_m: 3.4,
        },
    ];

    let rooms = vec![
        RoomLayoutEntry {
            room_id: "ash_valley_landing".into(),
            kit_asset: "res://assets/kits/obsidian_choir/ash_landing.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, 40.0), 40.0],
            rotation_yaw_deg: 180.0,
            bounds_half_extents: [12.0, 6.0, 10.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "tomb_of_first_chord".into(),
            kit_asset: "res://assets/kits/obsidian_choir/tomb_01.kit.json".into(),
            position: [-26.0, ground.sample_height(-26.0, 16.0), 16.0],
            rotation_yaw_deg: 90.0,
            bounds_half_extents: [10.0, 7.0, 10.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "tomb_of_broken_crown".into(),
            kit_asset: "res://assets/kits/obsidian_choir/tomb_02.kit.json".into(),
            position: [26.0, ground.sample_height(26.0, 16.0), 16.0],
            rotation_yaw_deg: -90.0,
            bounds_half_extents: [10.0, 7.0, 10.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "tomb_of_hollow_amp".into(),
            kit_asset: "res://assets/kits/obsidian_choir/tomb_03.kit.json".into(),
            position: [-26.0, ground.sample_height(-26.0, -14.0), -14.0],
            rotation_yaw_deg: 90.0,
            bounds_half_extents: [10.0, 7.0, 10.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "tomb_of_iron_choir".into(),
            kit_asset: "res://assets/kits/obsidian_choir/tomb_04.kit.json".into(),
            position: [26.0, ground.sample_height(26.0, -14.0), -14.0],
            rotation_yaw_deg: -90.0,
            bounds_half_extents: [10.0, 7.0, 10.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "dobrai_ichor_cavern".into(),
            kit_asset: "res://assets/kits/obsidian_choir/dobrai_cavern.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, -40.0), -40.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [15.0, 9.0, 12.0],
            planar_reflection: true,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "ash_valley_landing", "tomb_of_first_chord");
    link_rooms(&mut visibility, "ash_valley_landing", "tomb_of_broken_crown");
    link_rooms(&mut visibility, "tomb_of_first_chord", "tomb_of_hollow_amp");
    link_rooms(&mut visibility, "tomb_of_broken_crown", "tomb_of_iron_choir");
    link_rooms(&mut visibility, "tomb_of_hollow_amp", "dobrai_ichor_cavern");
    link_rooms(&mut visibility, "tomb_of_iron_choir", "dobrai_ichor_cavern");

    let mut surfaces = BTreeMap::new();
    surfaces.insert("ash_valley_landing", WalkmeshSurfaceKind::Walk);
    surfaces.insert("tomb_of_first_chord", WalkmeshSurfaceKind::Walk);
    surfaces.insert("tomb_of_broken_crown", WalkmeshSurfaceKind::Walk);
    surfaces.insert("tomb_of_hollow_amp", WalkmeshSurfaceKind::Metal);
    surfaces.insert("tomb_of_iron_choir", WalkmeshSurfaceKind::Walk);
    surfaces.insert("dobrai_ichor_cavern", WalkmeshSurfaceKind::Water);
    let walkmesh = build_contiguous_zone_walkmesh(
        &rooms,
        &visibility,
        &surfaces,
        WalkmeshSurfaceKind::Walk,
    );

    let p0 = rooms[0].position;
    let p1 = rooms[1].position;
    let p3 = rooms[3].position;
    let p4 = rooms[4].position;
    let p5 = rooms[5].position;

    let placements = vec![
        make_placement(
            "wp_obsidian_choir_landing",
            "ash_valley_landing",
            AreaPlacementKind::Waypoint,
            "wp_obsidian_choir_landing",
            None,
            p0,
            180.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_obsidian_hero",
            "ash_valley_landing",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [p0[0] + 2.0, p0[1], p0[2] - 2.0],
            180.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "enemy_static_acolyte_01",
            "tomb_of_first_chord",
            AreaPlacementKind::Npc,
            "order_bad",
            Some("res://assets/enemies/static_acolyte.mesh.json"),
            p1,
            -90.0,
            &["enemies", "gas_combatant", "ztarget_target"],
        ),
        make_placement(
            "term_hollow_amp_ice",
            "tomb_of_hollow_amp",
            AreaPlacementKind::IceTerminal,
            "term_hollow_amp_ice",
            Some("res://assets/kits/obsidian_choir/tomb_console.kit.json"),
            p3,
            90.0,
            &["ice_terminal", "interactive"],
        ),
        make_placement(
            "loot_obsidian_echo_relay",
            "tomb_of_iron_choir",
            AreaPlacementKind::LootContainer,
            "holocron",
            Some("res://assets/props/echo_relay_beacon.mesh.json"),
            p4,
            0.0,
            &["echo_relay", "quest_item"],
        ),
        make_placement(
            "boss_dobrai_ichor_lord",
            "dobrai_ichor_cavern",
            AreaPlacementKind::Npc,
            "boss_dobrai",
            Some("res://assets/characters/dobrai_boss_ue5.glb"),
            [p5[0], p5[1], p5[2] - 3.0],
            0.0,
            &["boss", "enemies", "gas_combatant", "ztarget_target"],
        ),
        make_return_dove_transition(
            "trans_return_dove_obsidian",
            "ash_valley_landing",
            [p0[0], p0[1], p0[2] + 6.0],
            0.0,
        ),
    ];

    let area_package = FmodAreaPackage {
        module_id: "obsidian_choir".into(),
        display_name_id: "planet_obsidian_choir".into(),
        sky_preset: "obsidian_ash_eclipse".into(),
        music_stem_manifest: "res://assets/audio/stems/obsidian_choir.stems.json".into(),
        default_spawn_waypoint: "wp_obsidian_choir_landing".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    };

    let ir_scene = enrich_tier2_ir_scene(
        &area_package,
        &Tier2EnvSpec {
            solar_time_hours: 17.2,
            day_of_year: 290.0,
            latitude_deg: -18.0,
            turbidity: 6.2,
            fog_density: 0.018,
            wetness: 0.25,
            noir_mist: true,
            kotor_parity: "Korriban",
            biome_name: "AshTombworld",
            surface_card_label: "VolcanicAsh+IchorWetBasalt",
            water: Some(Tier2WaterSpec {
                name: "DobraiIchorPool",
                position: [0.0, p5[1] - 0.3, -40.0],
                swell_height: 0.22,
                choppiness: 0.65,
                wind_speed: 8.0,
                foam_threshold: 0.55,
                jerlov_turbidity: 0.78,
                depth_min_m: -3.2,
                authority: "WorldField+ThermalIchor",
                biome_tag: "ichor_pool",
            }),
        },
        &ground,
        &world_field,
        &[],
        &ichor_vents,
        &rocks,
        &[],
    )?;

    Ok(ProceduralPlanetCook {
        world_id: "obsidian_choir",
        display_name: "Obsidian Choir (Radam Tombworld)",
        scene_rel_path: Some("scenes/obsidian_choir.fscn"),
        water_biome: None,
        ground,
        river: None,
        plunge_pools: Vec::new(),
        crossings: Vec::new(),
        mist_rainbows: Vec::new(),
        hydrothermal_vents: ichor_vents,
        world_field,
        response_palette: palette,
        response_env,
        wet_probe_pos,
        dry_probe_pos,
        rocks,
        trees: Vec::new(),
        water_state: WaterGameplayState::new(),
        area_package,
        ir_scene,
    })
}

// ============================================================================
// 4. Shadow Arcade (Nar Shaddaa parity, 5 zones, Casino + Chime-01 Heist Vault)
// ============================================================================

/// Cooks **Shadow Arcade (Refugee Moon)** (Nar Shaddaa parity, 5 zones): vertical neon
/// bazaar, Misfits' Gig Casino, rain-slick skybridges, and **Chime-01 solo heist vault**.
pub fn cook_shadow_arcade() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0x54AD_0A04_u64;
    let bazaar_promenade = GroundCorridor {
        id: "shadow_arcade_neon_spine".into(),
        kind: CorridorKind::ArcologyPromenade,
        half_width_m: 7.0,
        waypoints_xz: vec![[-34.0, 28.0], [-8.0, 14.0], [18.0, 4.0], [32.0, -24.0]],
    };

    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-50.0, -50.0],
        [50.0, 50.0],
        3.0,
        None,
        vec![bazaar_promenade],
        Vec::new(),
        2.0,
        |x, z| {
            let vertical_tier = smoothstep(-24.0, 24.0, x) * 6.5;
            let terrace = smoothstep(-32.0, 26.0, z) * 3.0;
            let h = 2.0 + vertical_tier + terrace;
            let rain_slick = (0.72 + 0.18 * (x * 0.13 - z * 0.09).cos()).clamp(0.3, 0.95);
            (h, rain_slick)
        },
    );

    let palette = build_galaxy_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: 16.5,
        humidity: 0.90,
        wind_speed_mps: 8.5,
        precip_rate: 0.55,
    };

    let wet_probe_pos = Vec3::new(-8.0, ground.sample_height(-8.0, 14.0), 14.0);
    let dry_probe_pos = Vec3::new(32.0, ground.sample_height(32.0, -28.0), -28.0);
    let world_field = populate_world_field(
        &ground,
        wet_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 15.0,
            moisture: 0.95,
            liquid_fraction: 0.50,
            compaction: 0.90,
            looseness: 0.04,
            water_depth_m: 0.07,
            response_palette_id: WET_NEON_ASPHALT_CARD_ID,
            semantic_dict_id: WET_NEON_ASPHALT_CARD_ID,
            active_tier: ActiveTier::Hz15,
            dirty_bits: DIRTY_HYDRO,
            ..Default::default()
        },
        dry_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 21.0,
            moisture: 0.02,
            liquid_fraction: 0.0,
            compaction: 0.99,
            looseness: 0.0,
            water_depth_m: 0.0,
            response_palette_id: ALLOY_HULL_DECK_CARD_ID,
            semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        },
        |_x, _h, z, m| {
            if z < -18.0 {
                WorldFieldCellUnpacked {
                    temperature_c: 20.5,
                    moisture: 0.06,
                    liquid_fraction: 0.0,
                    compaction: 0.98,
                    looseness: 0.01,
                    response_palette_id: ALLOY_HULL_DECK_CARD_ID,
                    semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
                    active_tier: ActiveTier::Hz1,
                    ..Default::default()
                }
            } else {
                WorldFieldCellUnpacked {
                    temperature_c: 15.5,
                    moisture: m,
                    liquid_fraction: 0.38,
                    compaction: 0.92,
                    looseness: 0.04,
                    water_depth_m: 0.05,
                    response_palette_id: WET_NEON_ASPHALT_CARD_ID,
                    semantic_dict_id: WET_NEON_ASPHALT_CARD_ID,
                    active_tier: ActiveTier::Hz5,
                    dirty_bits: DIRTY_HYDRO,
                    ..Default::default()
                }
            }
        },
    );

    let rocks = scatter_cleared_rocks(
        "shadow_moon_slag",
        &mut ground,
        None,
        RockArchetype::BlockyGranite,
        seed,
        &[(-42.0, -34.0, 4.0, 8.0), (42.0, 34.0, 3.8, 7.5)],
        4,
    );
    let trees = scatter_cleared_trees(
        "shadow_rooftop_maple",
        &ground,
        None,
        TreeSpeciesPreset::JapaneseMaple,
        TreeSeasonState::Autumn,
        seed,
        6,
        (0.75, 1.05),
    );

    let rooms = vec![
        RoomLayoutEntry {
            room_id: "refugee_landing_gantry".into(),
            kit_asset: "res://assets/kits/shadow_arcade/landing_gantry.kit.json".into(),
            position: [-34.0, ground.sample_height(-34.0, 28.0), 28.0],
            rotation_yaw_deg: -30.0,
            bounds_half_extents: [11.0, 6.0, 11.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "vertical_neon_bazaar".into(),
            kit_asset: "res://assets/kits/shadow_arcade/neon_bazaar.kit.json".into(),
            position: [-8.0, ground.sample_height(-8.0, 14.0), 14.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [14.0, 8.0, 13.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "misfits_gig_casino".into(),
            kit_asset: "res://assets/kits/shadow_arcade/gig_casino.kit.json".into(),
            position: [-16.0, ground.sample_height(-16.0, -18.0), -18.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [13.0, 7.0, 13.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "skybridge_back_alley".into(),
            kit_asset: "res://assets/kits/shadow_arcade/skybridge_alley.kit.json".into(),
            position: [18.0, ground.sample_height(18.0, 4.0), 4.0],
            rotation_yaw_deg: -60.0,
            bounds_half_extents: [10.0, 6.0, 10.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "chime_solo_heist_vault".into(),
            kit_asset: "res://assets/kits/shadow_arcade/heist_vault.kit.json".into(),
            position: [32.0, ground.sample_height(32.0, -28.0), -28.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [12.0, 6.0, 12.0],
            planar_reflection: false,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "refugee_landing_gantry", "vertical_neon_bazaar");
    link_rooms(&mut visibility, "vertical_neon_bazaar", "misfits_gig_casino");
    link_rooms(&mut visibility, "vertical_neon_bazaar", "skybridge_back_alley");
    link_rooms(&mut visibility, "skybridge_back_alley", "chime_solo_heist_vault");

    let mut surfaces = BTreeMap::new();
    surfaces.insert("refugee_landing_gantry", WalkmeshSurfaceKind::Metal);
    surfaces.insert("vertical_neon_bazaar", WalkmeshSurfaceKind::NeonGlass);
    surfaces.insert("misfits_gig_casino", WalkmeshSurfaceKind::Carpet);
    surfaces.insert("skybridge_back_alley", WalkmeshSurfaceKind::Metal);
    surfaces.insert("chime_solo_heist_vault", WalkmeshSurfaceKind::Metal);
    let walkmesh = build_contiguous_zone_walkmesh(
        &rooms,
        &visibility,
        &surfaces,
        WalkmeshSurfaceKind::Metal,
    );

    let p0 = rooms[0].position;
    let p1 = rooms[1].position;
    let p2 = rooms[2].position;
    let p4 = rooms[4].position;

    let mut vault_ice = make_placement(
        "term_chime_heist_vault_ice",
        "chime_solo_heist_vault",
        AreaPlacementKind::IceTerminal,
        "term_chime_heist_vault_ice",
        Some("res://assets/kits/shadow_arcade/vault_ice.kit.json"),
        [p4[0] + 4.0, p4[1], p4[2]],
        -90.0,
        &["ice_terminal", "chime_solo_heist"],
    );
    vault_ice.locked = true;
    vault_ice.security_dc = 16;

    let placements = vec![
        make_placement(
            "wp_shadow_arcade_gantry",
            "refugee_landing_gantry",
            AreaPlacementKind::Waypoint,
            "wp_shadow_arcade_gantry",
            None,
            p0,
            -30.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_shadow_hero",
            "refugee_landing_gantry",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [p0[0] + 2.0, p0[1], p0[2] - 2.0],
            -30.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "wb_shadow_bazaar",
            "vertical_neon_bazaar",
            AreaPlacementKind::Workbench,
            "wb_shadow_bazaar",
            Some("res://assets/props/amp_workbench.mesh.json"),
            [p1[0] - 4.0, p1[1], p1[2]],
            90.0,
            &["workbench", "interactive"],
        ),
        make_placement(
            "placeable_misfits_echo_deck_table",
            "misfits_gig_casino",
            AreaPlacementKind::Placeable,
            "pazaak",
            Some("res://assets/props/echo_deck_table.mesh.json"),
            p2,
            0.0,
            &["echo_deck", "casino", "interactive"],
        ),
        make_placement(
            "bot_chime01_heist_specialist",
            "chime_solo_heist_vault",
            AreaPlacementKind::CuteBot,
            "bot_mutan",
            Some("res://assets/personas/chime01.bot.json"),
            [p4[0] - 3.0, p4[1], p4[2] + 3.0],
            45.0,
            &["companion", "chime_solo_heist"],
        ),
        vault_ice,
        make_return_dove_transition(
            "trans_return_dove_shadow_arcade",
            "refugee_landing_gantry",
            [p0[0] - 5.0, p0[1], p0[2] + 5.0],
            150.0,
        ),
    ];

    let area_package = FmodAreaPackage {
        module_id: "shadow_arcade".into(),
        display_name_id: "planet_shadow_arcade".into(),
        sky_preset: "shadow_arcade_neon_smog".into(),
        music_stem_manifest: "res://assets/audio/stems/shadow_arcade.stems.json".into(),
        default_spawn_waypoint: "wp_shadow_arcade_gantry".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    };

    let ir_scene = enrich_tier2_ir_scene(
        &area_package,
        &Tier2EnvSpec {
            solar_time_hours: 22.8,
            day_of_year: 260.0,
            latitude_deg: 18.0,
            turbidity: 5.5,
            fog_density: 0.017,
            wetness: 0.85,
            noir_mist: true,
            kotor_parity: "NarShaddaa",
            biome_name: "RefugeeNeonMoon",
            surface_card_label: "WetNeonAsphalt+AlloyHullDeck",
            water: Some(Tier2WaterSpec {
                name: "ShadowArcadeStormRunoff",
                position: [-8.0, p1[1] - 0.6, 14.0],
                swell_height: 0.10,
                choppiness: 0.35,
                wind_speed: 8.5,
                foam_threshold: 0.72,
                jerlov_turbidity: 0.55,
                depth_min_m: -0.9,
                authority: "WorldField+RainSlick",
                biome_tag: "rain_slick_streets",
            }),
        },
        &ground,
        &world_field,
        &[],
        &[],
        &rocks,
        &trees,
    )?;

    Ok(ProceduralPlanetCook {
        world_id: "shadow_arcade",
        display_name: "Shadow Arcade (Refugee Moon)",
        scene_rel_path: Some("scenes/shadow_arcade.fscn"),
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

// ============================================================================
// 5. Gabor Ridge (Dxun parity, 4 zones, WarTornJungle, swamp_rain)
// ============================================================================

/// Cooks **Gabor Ridge** (Dxun parity, 4 zones): rain-soaked jungle drop camp,
/// boggy minefield swamp (`MuddyLoam`), Iron Tour war camp, and subterranean bunker.
pub fn cook_gabor_ridge() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0x6AB0_0005_u64;
    let safe_jungle_path = GroundCorridor {
        id: "gabor_ridge_minefield_safe_path".into(),
        kind: CorridorKind::FootpathTrail,
        half_width_m: 6.5,
        waypoints_xz: vec![[-34.0, 26.0], [-6.0, 6.0], [20.0, -8.0], [32.0, -32.0]],
    };

    let creek_pts = vec![
        Vec3::new(-22.0, 2.2, -38.0),
        Vec3::new(-18.0, 1.5, -14.0),
        Vec3::new(-20.0, 0.9, 10.0),
        Vec3::new(-24.0, 0.4, 38.0),
    ];
    let creek_meta = vec![
        WaterSplineNodeMeta {
            depth: 1.1,
            flow_speed: 1.4,
            river_half_width: 4.5,
            audio_intensity: 0.45,
            turbulence: 0.25,
        };
        4
    ];
    let river = ProceduralRiverGenerator::new(
        creek_pts,
        creek_meta,
        false,
        ProceduralRiverConfig {
            sample_step_m: 2.0,
            bank_shoulder_width_m: 4.5,
            ..Default::default()
        },
    );

    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-50.0, -50.0],
        [50.0, 50.0],
        3.0,
        None,
        vec![safe_jungle_path],
        Vec::new(),
        2.0,
        |x, z| {
            let ridge_climb = smoothstep(-20.0, 34.0, x) * 7.0;
            let swamp_bowl = -smoothstep(18.0, 0.0, Vec2::new(x + 6.0, z - 6.0).length()) * 2.2;
            let h = 2.5 + ridge_climb + swamp_bowl + (z * 0.08).sin() * 0.6;
            let swamp_moist = (0.78 - smoothstep(10.0, 34.0, x) * 0.55).clamp(0.15, 0.96);
            (h, swamp_moist)
        },
    );
    ground.apply_river_carve(&river);

    let palette = build_galaxy_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: 24.5,
        humidity: 0.94,
        wind_speed_mps: 6.0,
        precip_rate: 0.72,
    };

    let wet_probe_pos = Vec3::new(-6.0, ground.sample_height(-6.0, 6.0), 6.0);
    let dry_probe_pos = Vec3::new(32.0, ground.sample_height(32.0, -32.0), -32.0);
    let world_field = populate_world_field(
        &ground,
        wet_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 24.0,
            moisture: 0.98,
            liquid_fraction: 0.45,
            compaction: 0.24,
            looseness: 0.74,
            water_depth_m: 0.14,
            response_palette_id: ResponseCardId::MuddyLoam.as_u16(),
            semantic_dict_id: ResponseCardId::MuddyLoam.as_u16(),
            active_tier: ActiveTier::Hz15,
            dirty_bits: DIRTY_HYDRO | DIRTY_MECH,
            ..Default::default()
        },
        dry_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 21.0,
            moisture: 0.04,
            liquid_fraction: 0.0,
            compaction: 0.98,
            looseness: 0.01,
            water_depth_m: 0.0,
            response_palette_id: ALLOY_HULL_DECK_CARD_ID,
            semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        },
        |x, h, z, m| {
            let carve = river.evaluate_river_terrain_carve(x, z, h);
            if carve.is_submerged {
                WorldFieldCellUnpacked {
                    temperature_c: 22.0,
                    moisture: 1.0,
                    liquid_fraction: 1.0,
                    water_depth_m: carve.channel_depth.max(0.4),
                    response_palette_id: ResponseCardId::SeaFoamWater.as_u16(),
                    semantic_dict_id: ResponseCardId::SeaFoamWater.as_u16(),
                    active_tier: ActiveTier::Hz15,
                    dirty_bits: DIRTY_HYDRO,
                    ..Default::default()
                }
            } else if x > 22.0 && z < -20.0 {
                WorldFieldCellUnpacked {
                    temperature_c: 21.0,
                    moisture: 0.08,
                    liquid_fraction: 0.0,
                    compaction: 0.97,
                    looseness: 0.02,
                    response_palette_id: ALLOY_HULL_DECK_CARD_ID,
                    semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
                    active_tier: ActiveTier::Hz1,
                    ..Default::default()
                }
            } else {
                WorldFieldCellUnpacked {
                    temperature_c: 24.0,
                    moisture: m.max(0.75),
                    liquid_fraction: 0.34,
                    compaction: 0.30,
                    looseness: 0.65,
                    water_depth_m: 0.08,
                    response_palette_id: ResponseCardId::MuddyLoam.as_u16(),
                    semantic_dict_id: ResponseCardId::MuddyLoam.as_u16(),
                    active_tier: ActiveTier::Hz5,
                    dirty_bits: DIRTY_HYDRO | DIRTY_MECH,
                    ..Default::default()
                }
            }
        },
    );

    let rocks = scatter_cleared_rocks(
        "gabor_ridge_slate",
        &mut ground,
        Some(&river),
        RockArchetype::SlateSlabs,
        seed,
        &[(40.0, 26.0, 4.2, 9.0), (-42.0, -34.0, 3.8, 7.8)],
        6,
    );
    let trees = scatter_cleared_trees(
        "gabor_jungle_willow",
        &ground,
        Some(&river),
        TreeSpeciesPreset::WeepingWillow,
        TreeSeasonState::Summer,
        seed,
        14,
        (1.1, 1.65),
    );

    let rooms = vec![
        RoomLayoutEntry {
            room_id: "jungle_drop_clearing".into(),
            kit_asset: "res://assets/kits/gabor_ridge/drop_clearing.kit.json".into(),
            position: [-34.0, ground.sample_height(-34.0, 26.0), 26.0],
            rotation_yaw_deg: -35.0,
            bounds_half_extents: [11.0, 6.0, 11.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "minefield_swamp".into(),
            kit_asset: "res://assets/kits/gabor_ridge/minefield_swamp.kit.json".into(),
            position: [-6.0, ground.sample_height(-6.0, 6.0), 6.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [14.0, 6.0, 14.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "iron_tour_war_camp".into(),
            kit_asset: "res://assets/kits/gabor_ridge/war_camp.kit.json".into(),
            position: [20.0, ground.sample_height(20.0, -8.0), -8.0],
            rotation_yaw_deg: -45.0,
            bounds_half_extents: [12.0, 6.0, 12.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "iron_tour_bunker".into(),
            kit_asset: "res://assets/kits/gabor_ridge/iron_bunker.kit.json".into(),
            position: [32.0, ground.sample_height(32.0, -32.0), -32.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [12.0, 6.0, 12.0],
            planar_reflection: false,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "jungle_drop_clearing", "minefield_swamp");
    link_rooms(&mut visibility, "minefield_swamp", "iron_tour_war_camp");
    link_rooms(&mut visibility, "iron_tour_war_camp", "iron_tour_bunker");

    let mut surfaces = BTreeMap::new();
    surfaces.insert("jungle_drop_clearing", WalkmeshSurfaceKind::Walk);
    surfaces.insert("minefield_swamp", WalkmeshSurfaceKind::Water);
    surfaces.insert("iron_tour_war_camp", WalkmeshSurfaceKind::Walk);
    surfaces.insert("iron_tour_bunker", WalkmeshSurfaceKind::Metal);
    let walkmesh = build_contiguous_zone_walkmesh(
        &rooms,
        &visibility,
        &surfaces,
        WalkmeshSurfaceKind::Walk,
    );

    let p0 = rooms[0].position;
    let p1 = rooms[1].position;
    let p2 = rooms[2].position;
    let p3 = rooms[3].position;

    let mut shuttle_citadel = make_placement(
        "trans_gabor_shuttle_citadel",
        "iron_tour_bunker",
        AreaPlacementKind::ModuleTransition,
        "planet_citadel_city",
        Some("res://assets/kits/gabor_ridge/iron_shuttle.kit.json"),
        [p3[0] + 5.0, p3[1], p3[2] - 4.0],
        0.0,
        &["module_transition", "iron_tour_shuttle"],
    );
    shuttle_citadel.target_module = Some("citadel_city".into());
    shuttle_citadel.target_waypoint = Some("wp_citadel_starport".into());

    let placements = vec![
        make_placement(
            "wp_gabor_ridge_lz",
            "jungle_drop_clearing",
            AreaPlacementKind::Waypoint,
            "wp_gabor_ridge_lz",
            None,
            p0,
            -35.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_gabor_hero",
            "jungle_drop_clearing",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [p0[0] + 2.0, p0[1], p0[2] - 2.0],
            -35.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "trig_minefield_perimeter",
            "minefield_swamp",
            AreaPlacementKind::Trigger,
            "trig_minefield_perimeter",
            None,
            [p1[0] - 4.0, p1[1], p1[2] - 4.0],
            0.0,
            &["minefield", "demolitions_check"],
        ),
        make_placement(
            "wb_iron_tour_armory",
            "iron_tour_war_camp",
            AreaPlacementKind::Workbench,
            "wb_iron_tour_armory",
            Some("res://assets/props/amp_workbench.mesh.json"),
            [p2[0] + 3.0, p2[1], p2[2]],
            -90.0,
            &["workbench", "interactive"],
        ),
        shuttle_citadel,
        make_return_dove_transition(
            "trans_return_dove_gabor_ridge",
            "jungle_drop_clearing",
            [p0[0] - 5.0, p0[1], p0[2] + 5.0],
            145.0,
        ),
    ];

    let area_package = FmodAreaPackage {
        module_id: "gabor_ridge".into(),
        display_name_id: "planet_gabor_ridge".into(),
        sky_preset: "gabor_monsoon_jungle".into(),
        music_stem_manifest: "res://assets/audio/stems/gabor_ridge.stems.json".into(),
        default_spawn_waypoint: "wp_gabor_ridge_lz".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    };

    let plunge_pools = river.plunge_pool_anchors().to_vec();
    let crossings = river.crossing_candidates().to_vec();
    let ir_scene = enrich_tier2_ir_scene(
        &area_package,
        &Tier2EnvSpec {
            solar_time_hours: 13.5,
            day_of_year: 195.0,
            latitude_deg: 9.0,
            turbidity: 4.8,
            fog_density: 0.019,
            wetness: 0.94,
            noir_mist: true,
            kotor_parity: "Dxun",
            biome_name: "WarTornJungle",
            surface_card_label: "MuddyLoam+SwampRain+AlloyBunker",
            water: Some(Tier2WaterSpec {
                name: "GaborSwampCreek",
                position: [-20.0, 1.0, 0.0],
                swell_height: 0.18,
                choppiness: 0.55,
                wind_speed: 6.0,
                foam_threshold: 0.62,
                jerlov_turbidity: 0.68,
                depth_min_m: -1.6,
                authority: "ProceduralRiverGenerator+WorldField",
                biome_tag: "swamp_rain",
            }),
        },
        &ground,
        &world_field,
        &plunge_pools,
        &[],
        &rocks,
        &trees,
    )?;

    Ok(ProceduralPlanetCook {
        world_id: "gabor_ridge",
        display_name: "Gabor Ridge (Iron Tour Jungle)",
        scene_rel_path: Some("scenes/gabor_ridge.fscn"),
        water_biome: None,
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

// ============================================================================
// 6. Citadel City (Onderon parity, 4 zones, SiegeCapital, Gabor Tower palace)
// ============================================================================

/// Cooks **Citadel City** (Onderon parity, 4 zones): besieged starport barricade,
/// merchant fountain plazas, royal siege causeway, and **Gabor Tower crown palace**.
pub fn cook_citadel_city() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0xC17A_0006_u64;
    let royal_boulevard = GroundCorridor {
        id: "citadel_royal_causeway".into(),
        kind: CorridorKind::ArcologyPromenade,
        half_width_m: 7.5,
        waypoints_xz: vec![[0.0, 38.0], [0.0, 12.0], [0.0, -14.0], [0.0, -38.0]],
    };
    let fountain_zone = ReefClearanceZone {
        id: "merchant_plaza_fountain".into(),
        center_xz: [0.0, 12.0],
        radius_m: 11.0,
        purpose: "Tiered capital marble fountain basin".into(),
    };

    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-50.0, -50.0],
        [50.0, 50.0],
        3.0,
        None,
        vec![royal_boulevard],
        vec![fountain_zone],
        2.0,
        |x, z| {
            let palace_climb = smoothstep(38.0, -38.0, z) * 11.0;
            let flank = smoothstep(18.0, 44.0, x.abs()) * 3.5;
            let h = 2.0 + palace_climb + flank;
            let fountain_spray = smoothstep(16.0, 2.0, Vec2::new(x, z - 12.0).length()) * 0.88;
            (h, (0.12 + fountain_spray).clamp(0.05, 0.96))
        },
    );

    let palette = build_galaxy_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: 21.0,
        humidity: 0.56,
        wind_speed_mps: 5.0,
        precip_rate: 0.0,
    };

    let wet_probe_pos = Vec3::new(0.0, ground.sample_height(0.0, 12.0), 12.0);
    let dry_probe_pos = Vec3::new(0.0, ground.sample_height(0.0, -38.0), -38.0);
    let world_field = populate_world_field(
        &ground,
        wet_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 19.0,
            moisture: 0.96,
            liquid_fraction: 0.48,
            compaction: 0.90,
            looseness: 0.05,
            water_depth_m: 0.12,
            response_palette_id: ResponseCardId::WetBasalt.as_u16(),
            semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
            active_tier: ActiveTier::Hz15,
            dirty_bits: DIRTY_HYDRO,
            ..Default::default()
        },
        dry_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 22.0,
            moisture: 0.04,
            liquid_fraction: 0.0,
            compaction: 0.98,
            looseness: 0.01,
            water_depth_m: 0.0,
            response_palette_id: ResponseCardId::Granite.as_u16(),
            semantic_dict_id: ResponseCardId::Granite.as_u16(),
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        },
        |x, _h, z, m| {
            if Vec2::new(x, z - 12.0).length() < 9.0 {
                WorldFieldCellUnpacked {
                    temperature_c: 19.0,
                    moisture: 0.94,
                    liquid_fraction: 0.45,
                    compaction: 0.88,
                    looseness: 0.04,
                    water_depth_m: 0.18,
                    response_palette_id: ResponseCardId::WetBasalt.as_u16(),
                    semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
                    active_tier: ActiveTier::Hz15,
                    dirty_bits: DIRTY_HYDRO,
                    ..Default::default()
                }
            } else {
                WorldFieldCellUnpacked {
                    temperature_c: 22.0,
                    moisture: m.min(0.18),
                    liquid_fraction: 0.0,
                    compaction: 0.96,
                    looseness: 0.02,
                    response_palette_id: ResponseCardId::Granite.as_u16(),
                    semantic_dict_id: ResponseCardId::Granite.as_u16(),
                    active_tier: ActiveTier::Hz1,
                    ..Default::default()
                }
            }
        },
    );

    let rocks = scatter_cleared_rocks(
        "citadel_bastion",
        &mut ground,
        None,
        RockArchetype::LayeredSandstone,
        seed,
        &[(-34.0, 22.0, 4.2, 9.5), (34.0, 22.0, 4.2, 9.5), (-34.0, -24.0, 4.5, 11.0), (34.0, -24.0, 4.5, 11.0)],
        4,
    );
    let trees = scatter_cleared_trees(
        "citadel_courtyard_oak",
        &ground,
        None,
        TreeSpeciesPreset::UrbanStreetOak,
        TreeSeasonState::SpringBlossom,
        seed,
        10,
        (1.0, 1.35),
    );

    let rooms = vec![
        RoomLayoutEntry {
            room_id: "starport_barricade".into(),
            kit_asset: "res://assets/kits/citadel_city/starport_barricade.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, 38.0), 38.0],
            rotation_yaw_deg: 180.0,
            bounds_half_extents: [13.0, 6.0, 10.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "merchant_fountain_plaza".into(),
            kit_asset: "res://assets/kits/citadel_city/fountain_plaza.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, 12.0), 12.0],
            rotation_yaw_deg: 180.0,
            bounds_half_extents: [15.0, 7.0, 13.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "royal_causeway_siege".into(),
            kit_asset: "res://assets/kits/citadel_city/royal_causeway.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, -14.0), -14.0],
            rotation_yaw_deg: 180.0,
            bounds_half_extents: [10.0, 6.0, 12.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "gabor_tower_crown_palace".into(),
            kit_asset: "res://assets/kits/citadel_city/gabor_tower_palace.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, -38.0), -38.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [16.0, 11.0, 12.0],
            planar_reflection: true,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "starport_barricade", "merchant_fountain_plaza");
    link_rooms(&mut visibility, "merchant_fountain_plaza", "royal_causeway_siege");
    link_rooms(&mut visibility, "royal_causeway_siege", "gabor_tower_crown_palace");

    let mut surfaces = BTreeMap::new();
    surfaces.insert("starport_barricade", WalkmeshSurfaceKind::Metal);
    surfaces.insert("merchant_fountain_plaza", WalkmeshSurfaceKind::Walk);
    surfaces.insert("royal_causeway_siege", WalkmeshSurfaceKind::Walk);
    surfaces.insert("gabor_tower_crown_palace", WalkmeshSurfaceKind::Carpet);
    let walkmesh = build_contiguous_zone_walkmesh(
        &rooms,
        &visibility,
        &surfaces,
        WalkmeshSurfaceKind::Walk,
    );

    let p0 = rooms[0].position;
    let p1 = rooms[1].position;
    let p2 = rooms[2].position;
    let p3 = rooms[3].position;

    let placements = vec![
        make_placement(
            "wp_citadel_starport",
            "starport_barricade",
            AreaPlacementKind::Waypoint,
            "wp_citadel_starport",
            None,
            p0,
            180.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_citadel_hero",
            "starport_barricade",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [p0[0] + 2.0, p0[1], p0[2] - 2.0],
            180.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "placeable_citadel_grand_fountain",
            "merchant_fountain_plaza",
            AreaPlacementKind::Placeable,
            "placeable_citadel_grand_fountain",
            Some("res://assets/kits/citadel_city/marble_fountain.kit.json"),
            p1,
            0.0,
            &["fountain", "water_landmark"],
        ),
        make_placement(
            "enemy_siege_vanguard_01",
            "royal_causeway_siege",
            AreaPlacementKind::Npc,
            "order_ancient",
            Some("res://assets/enemies/siege_trooper.mesh.json"),
            p2,
            0.0,
            &["enemies", "gas_combatant", "ztarget_target"],
        ),
        make_placement(
            "npc_gabor_tower_sovereign",
            "gabor_tower_crown_palace",
            AreaPlacementKind::Npc,
            "npc_gabor_tower_sovereign",
            Some("res://assets/personas/citadel_sovereign.persona.json"),
            [p3[0], p3[1], p3[2] - 4.0],
            0.0,
            &["palace", "dialogue", "quest_climax"],
        ),
        make_return_dove_transition(
            "trans_return_dove_citadel",
            "starport_barricade",
            [p0[0], p0[1], p0[2] + 6.0],
            0.0,
        ),
    ];

    let area_package = FmodAreaPackage {
        module_id: "citadel_city".into(),
        display_name_id: "planet_citadel_city".into(),
        sky_preset: "citadel_golden_siege".into(),
        music_stem_manifest: "res://assets/audio/stems/citadel_city.stems.json".into(),
        default_spawn_waypoint: "wp_citadel_starport".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    };

    let ir_scene = enrich_tier2_ir_scene(
        &area_package,
        &Tier2EnvSpec {
            solar_time_hours: 16.4,
            day_of_year: 175.0,
            latitude_deg: 37.5,
            turbidity: 3.4,
            fog_density: 0.008,
            wetness: 0.30,
            noir_mist: false,
            kotor_parity: "Onderon",
            biome_name: "SiegeCapital",
            surface_card_label: "GraniteFlagstone+FountainWetBasalt",
            water: Some(Tier2WaterSpec {
                name: "CitadelFountainPlazas",
                position: [0.0, p1[1] - 0.1, 12.0],
                swell_height: 0.08,
                choppiness: 0.30,
                wind_speed: 4.5,
                foam_threshold: 0.70,
                jerlov_turbidity: 0.18,
                depth_min_m: -1.1,
                authority: "WorldField+FountainBasin",
                biome_tag: "fountain_plazas",
            }),
        },
        &ground,
        &world_field,
        &[],
        &[],
        &rocks,
        &trees,
    )?;

    Ok(ProceduralPlanetCook {
        world_id: "citadel_city",
        display_name: "Citadel City (Gabor Tower)",
        scene_rel_path: Some("scenes/citadel_city.fscn"),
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

// ============================================================================
// 7. Coral Crown (Lehon parity, 4 zones, Neptune tidal shorebreak archipelago)
// ============================================================================

/// Cooks **Coral Crown** (Lehon parity, 4 zones): tropical archipelago with **Neptune**
/// tidal shorebreak (`WaterBiomeKind::CoralCrownTidalBay`), low-tide exposed Armada wrecks,
/// elder coral atoll, and the sunken acoustic spire.
pub fn cook_coral_crown() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0xC04A_0007_u64;
    let tidal_causeway = GroundCorridor {
        id: "coral_crown_tidal_causeway".into(),
        kind: CorridorKind::FootpathTrail,
        half_width_m: 7.0,
        waypoints_xz: vec![[-34.0, 26.0], [-6.0, 4.0], [18.0, -10.0], [32.0, -32.0]],
    };
    let spire_lagoon = ReefClearanceZone {
        id: "sunken_acoustic_spire_lagoon".into(),
        center_xz: [32.0, -32.0],
        radius_m: 15.0,
        purpose: "Sunken acoustic spire tidal amphitheater".into(),
    };

    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-54.0, -54.0],
        [54.0, 54.0],
        3.0,
        Some(0.0),
        vec![tidal_causeway],
        vec![spire_lagoon],
        2.5,
        |x, z| {
            let beach_island = smoothstep(32.0, 6.0, Vec2::new(x + 32.0, z - 24.0).length()) * 4.8;
            let atoll_island = smoothstep(26.0, 6.0, Vec2::new(x - 18.0, z + 10.0).length()) * 4.2;
            let causeway_bar = smoothstep(14.0, 2.0, (x + z * 0.95).abs()) * 1.4;
            let h = -2.2 + beach_island + atoll_island + causeway_bar;
            let wet_shore = smoothstep(2.4, -0.5, h);
            (h, (0.22 + wet_shore * 0.76).clamp(0.1, 1.0))
        },
    );

    let palette = build_galaxy_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: 28.0,
        humidity: 0.76,
        wind_speed_mps: 9.5,
        precip_rate: 0.0,
    };

    let wet_probe_pos = Vec3::new(-6.0, ground.sample_height(-6.0, 4.0), 4.0);
    let dry_probe_pos = Vec3::new(-34.0, ground.sample_height(-34.0, 26.0), 26.0);
    let world_field = populate_world_field(
        &ground,
        wet_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 25.0,
            moisture: 0.98,
            liquid_fraction: 0.62,
            compaction: 0.35,
            looseness: 0.68,
            water_depth_m: 0.20,
            response_palette_id: TIDAL_CORAL_SAND_CARD_ID,
            semantic_dict_id: TIDAL_CORAL_SAND_CARD_ID,
            active_tier: ActiveTier::Hz15,
            dirty_bits: DIRTY_HYDRO | DIRTY_MECH,
            ..Default::default()
        },
        dry_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 31.0,
            moisture: 0.06,
            liquid_fraction: 0.0,
            compaction: 0.96,
            looseness: 0.04,
            water_depth_m: 0.0,
            response_palette_id: ResponseCardId::Granite.as_u16(),
            semantic_dict_id: ResponseCardId::Granite.as_u16(),
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        },
        |_x, h, _z, m| {
            if h < 0.0 {
                WorldFieldCellUnpacked {
                    temperature_c: 24.5,
                    moisture: 1.0,
                    liquid_fraction: 1.0,
                    water_depth_m: (-h).max(0.2),
                    response_palette_id: ResponseCardId::SeaFoamWater.as_u16(),
                    semantic_dict_id: ResponseCardId::SeaFoamWater.as_u16(),
                    active_tier: ActiveTier::Hz15,
                    dirty_bits: DIRTY_HYDRO,
                    ..Default::default()
                }
            } else {
                WorldFieldCellUnpacked {
                    temperature_c: 28.0,
                    moisture: m,
                    liquid_fraction: (m * 0.30).clamp(0.0, 0.4),
                    compaction: 0.42,
                    looseness: 0.62,
                    response_palette_id: TIDAL_CORAL_SAND_CARD_ID,
                    semantic_dict_id: TIDAL_CORAL_SAND_CARD_ID,
                    active_tier: ActiveTier::Hz5,
                    dirty_bits: DIRTY_HYDRO,
                    ..Default::default()
                }
            }
        },
    );

    let rocks = scatter_cleared_rocks(
        "coral_sea_stack",
        &mut ground,
        None,
        RockArchetype::RiverCobble,
        seed,
        &[(-44.0, -28.0, 4.4, 8.5), (42.0, 26.0, 4.6, 9.2), (-14.0, -40.0, 3.8, 7.2)],
        6,
    );
    let trees = scatter_cleared_trees(
        "coral_crown_palm",
        &ground,
        None,
        TreeSpeciesPreset::CoastalPalm,
        TreeSeasonState::Summer,
        seed,
        12,
        (0.95, 1.45),
    );

    let rooms = vec![
        RoomLayoutEntry {
            room_id: "reef_beach_landing".into(),
            kit_asset: "res://assets/kits/coral_crown/reef_beach.kit.json".into(),
            position: [-34.0, ground.sample_height(-34.0, 26.0).max(0.8), 26.0],
            rotation_yaw_deg: -40.0,
            bounds_half_extents: [13.0, 6.0, 12.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "tidal_wreck_causeway".into(),
            kit_asset: "res://assets/kits/coral_crown/tidal_wreck.kit.json".into(),
            position: [-6.0, ground.sample_height(-6.0, 4.0).max(0.25), 4.0],
            rotation_yaw_deg: -40.0,
            bounds_half_extents: [13.0, 5.0, 12.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "elder_coral_atoll".into(),
            kit_asset: "res://assets/kits/coral_crown/elder_atoll.kit.json".into(),
            position: [18.0, ground.sample_height(18.0, -10.0).max(1.2), -10.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [13.0, 7.0, 12.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "sunken_acoustic_spire".into(),
            kit_asset: "res://assets/kits/coral_crown/acoustic_spire.kit.json".into(),
            position: [32.0, 0.4, -32.0],
            rotation_yaw_deg: -45.0,
            bounds_half_extents: [14.0, 12.0, 14.0],
            planar_reflection: true,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "reef_beach_landing", "tidal_wreck_causeway");
    link_rooms(&mut visibility, "tidal_wreck_causeway", "elder_coral_atoll");
    link_rooms(&mut visibility, "elder_coral_atoll", "sunken_acoustic_spire");

    let mut surfaces = BTreeMap::new();
    surfaces.insert("reef_beach_landing", WalkmeshSurfaceKind::Walk);
    surfaces.insert("tidal_wreck_causeway", WalkmeshSurfaceKind::Water);
    surfaces.insert("elder_coral_atoll", WalkmeshSurfaceKind::Walk);
    surfaces.insert("sunken_acoustic_spire", WalkmeshSurfaceKind::Water);
    let walkmesh = build_contiguous_zone_walkmesh(
        &rooms,
        &visibility,
        &surfaces,
        WalkmeshSurfaceKind::Water,
    );

    let p0 = rooms[0].position;
    let p1 = rooms[1].position;
    let p2 = rooms[2].position;
    let p3 = rooms[3].position;

    let placements = vec![
        make_placement(
            "wp_coral_crown_beach",
            "reef_beach_landing",
            AreaPlacementKind::Waypoint,
            "wp_coral_crown_beach",
            None,
            p0,
            -40.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_coral_hero",
            "reef_beach_landing",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [p0[0] + 2.0, p0[1], p0[2] - 2.0],
            -40.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "loot_low_tide_armada_wreck",
            "tidal_wreck_causeway",
            AreaPlacementKind::LootContainer,
            "holocron",
            Some("res://assets/kits/coral_crown/sunken_wreck_cache.kit.json"),
            p1,
            0.0,
            &["tidal_wreck", "low_tide_exposed"],
        ),
        make_placement(
            "wb_coral_elder_bench",
            "elder_coral_atoll",
            AreaPlacementKind::Workbench,
            "wb_coral_elder_bench",
            Some("res://assets/props/amp_workbench.mesh.json"),
            [p2[0] - 4.0, p2[1], p2[2]],
            90.0,
            &["workbench", "interactive"],
        ),
        make_placement(
            "placeable_acoustic_spire_beacon",
            "sunken_acoustic_spire",
            AreaPlacementKind::Placeable,
            "placeable_acoustic_spire_beacon",
            Some("res://assets/kits/coral_crown/disruptor_spire.kit.json"),
            p3,
            0.0,
            &["acoustic_spire", "shattered_echo_unlock"],
        ),
        make_return_dove_transition(
            "trans_return_dove_coral_crown",
            "reef_beach_landing",
            [p0[0] - 6.0, p0[1], p0[2] + 6.0],
            140.0,
        ),
    ];

    let area_package = FmodAreaPackage {
        module_id: "coral_crown".into(),
        display_name_id: "planet_coral_crown".into(),
        sky_preset: "coral_crown_tropical_zenith".into(),
        music_stem_manifest: "res://assets/audio/stems/coral_crown.stems.json".into(),
        default_spawn_waypoint: "wp_coral_crown_beach".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    };

    let ir_scene = enrich_tier2_ir_scene(
        &area_package,
        &Tier2EnvSpec {
            solar_time_hours: 11.4,
            day_of_year: 165.0,
            latitude_deg: 16.5,
            turbidity: 2.1,
            fog_density: 0.005,
            wetness: 0.68,
            noir_mist: false,
            kotor_parity: "Lehon",
            biome_name: "TropicalArchipelago",
            surface_card_label: "TidalCoralSand+NeptuneShorebreak",
            water: Some(Tier2WaterSpec {
                name: "CoralCrownNeptuneTidalBay",
                position: [0.0, 0.0, 0.0],
                swell_height: 1.15,
                choppiness: 1.25,
                wind_speed: 10.5,
                foam_threshold: 0.44,
                jerlov_turbidity: 0.16,
                depth_min_m: -4.5,
                authority: "neptune_v0_3_0",
                biome_tag: "tidal_shorebreak",
            }),
        },
        &ground,
        &world_field,
        &[],
        &[],
        &rocks,
        &trees,
    )?;

    Ok(ProceduralPlanetCook {
        world_id: "coral_crown",
        display_name: "Coral Crown (Tidal Archipelago)",
        scene_rel_path: Some("scenes/coral_crown.fscn"),
        water_biome: Some(WaterBiomeKind::CoralCrownTidalBay),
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

// ============================================================================
// 8. Mutan's Foundry World (M4-78 parity, 4 zones, real FactoryNetwork!)
// ============================================================================

/// Builds and steps the live [`FactoryNetwork`] + $O(1)$ gap-compressed [`BeltTransportLine`]
/// assembly backbone running inside **Mutan's Foundry World** (`mutan_foundry`, M4-78 parity).
pub fn build_mutan_foundry_factory() -> Result<(FactoryNetwork, FactoryTickReport), FactoryError> {
    let mut net = FactoryNetwork::new();

    net.register_recipe(FactoryRecipe {
        id: "smelt_servo_frame".into(),
        inputs: vec![RecipeIngredient {
            item_id: "chassis_alloy".into(),
            quantity: 2,
        }],
        outputs: vec![ItemStack {
            item_id: "servo_frame".into(),
            quantity: 1,
        }],
        ticks_required: 2.0,
        required_tech: None,
    });
    net.register_recipe(FactoryRecipe {
        id: "assemble_chime_chassis".into(),
        inputs: vec![
            RecipeIngredient {
                item_id: "servo_frame".into(),
                quantity: 1,
            },
            RecipeIngredient {
                item_id: "harmonic_quartz".into(),
                quantity: 1,
            },
        ],
        outputs: vec![ItemStack {
            item_id: "chime_buddy_unit".into(),
            quantity: 1,
        }],
        ticks_required: 3.0,
        required_tech: None,
    });

    net.add_machine(MachineNode::generator(
        "coolant_geothermal_core",
        GeneratorKind::GeothermalGenerator,
        120.0,
    ))?;
    net.add_machine(MachineNode::generator(
        "orbital_solar_spire",
        GeneratorKind::SolarPanel,
        40.0,
    ))?;
    net.add_machine(MachineNode::miner(
        "chassis_alloy_extractor",
        "chassis_alloy",
        2.0,
        24.0,
        128,
    ))?;
    net.add_machine(MachineNode::miner(
        "harmonic_quartz_miner",
        "harmonic_quartz",
        1.5,
        18.0,
        128,
    ))?;
    net.add_machine(MachineNode::smelter(
        "arc_foundry_smelter",
        Some("smelt_servo_frame".into()),
        1.5,
        32.0,
        128,
    ))?;
    net.add_machine(MachineNode::assembler(
        "chime_core_assembler",
        Some("assemble_chime_chassis".into()),
        1.25,
        36.0,
        128,
    ))?;
    net.add_machine(MachineNode::storage("droid_dispatch_vault", 256))?;

    net.add_belt(BeltLink::new(
        "belt_alloy_to_smelter",
        "chassis_alloy_extractor",
        "arc_foundry_smelter",
        BeltTier::Mk3,
    ))?;
    net.add_belt(BeltLink::new(
        "belt_frame_to_assembler",
        "arc_foundry_smelter",
        "chime_core_assembler",
        BeltTier::Mk2,
    ))?;
    net.add_belt(BeltLink::new(
        "belt_quartz_to_assembler",
        "harmonic_quartz_miner",
        "chime_core_assembler",
        BeltTier::Mk2,
    ))?;
    net.add_belt(BeltLink::new(
        "belt_assembler_to_dispatch",
        "chime_core_assembler",
        "droid_dispatch_vault",
        BeltTier::Mk2,
    ))?;

    // Real O(1) gap-compressed BeltTransportLines for Mutan's Foundry megabase bus!
    let mut main_chassis_bus = BeltTransportLine::new(256);
    for item_id in [101_u32, 102, 103, 104, 105, 106] {
        assert!(main_chassis_bus.try_push_back(item_id));
        assert_eq!(main_chassis_bus.advance(6), 6);
    }
    let mut coolant_cell_line = BeltTransportLine::new(128);
    for item_id in [201_u32, 202, 203, 204] {
        assert!(coolant_cell_line.try_push_back(item_id));
        assert_eq!(coolant_cell_line.advance(4), 4);
    }
    net.add_belt_line("main_chassis_bus", main_chassis_bus);
    net.add_belt_line("coolant_cell_line", coolant_cell_line);

    let mut last_report = FactoryTickReport::default();
    for _ in 0..24 {
        last_report = net.tick();
    }
    Ok((net, last_report))
}

/// Cooks **Mutan's Foundry World** (M4-78 parity, 4 zones): robot megabase powered by a real
/// [`FactoryNetwork`] + [`BeltTransportLine`] assembly hall and thermal coolant basins.
pub fn cook_mutan_foundry() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0x4D34_7808_u64;
    let factory_gantry = GroundCorridor {
        id: "mutan_foundry_gantry_spine".into(),
        kind: CorridorKind::ArcologyPromenade,
        half_width_m: 7.5,
        waypoints_xz: vec![[-34.0, 26.0], [-8.0, 8.0], [16.0, -8.0], [34.0, -30.0]],
    };
    let coolant_clearance = ReefClearanceZone {
        id: "mutan_coolant_basin_zone".into(),
        center_xz: [16.0, -8.0],
        radius_m: 13.0,
        purpose: "Industrial thermal coolant exchange basin".into(),
    };

    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-50.0, -50.0],
        [50.0, 50.0],
        3.0,
        Some(-1.5),
        vec![factory_gantry],
        vec![coolant_clearance],
        2.0,
        |x, z| {
            let basin = -smoothstep(18.0, 4.0, Vec2::new(x - 16.0, z + 8.0).length()) * 4.5;
            let nexus_rise = smoothstep(-16.0, -36.0, z) * 4.0;
            let h = 2.0 + basin + nexus_rise;
            let coolant_moist = smoothstep(20.0, 5.0, Vec2::new(x - 16.0, z + 8.0).length()) * 0.92;
            (h, (0.06 + coolant_moist).clamp(0.04, 0.98))
        },
    );

    let palette = build_galaxy_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: 29.0,
        humidity: 0.42,
        wind_speed_mps: 3.5,
        precip_rate: 0.0,
    };

    let wet_probe_pos = Vec3::new(16.0, ground.sample_height(16.0, -8.0), -8.0);
    let dry_probe_pos = Vec3::new(-34.0, ground.sample_height(-34.0, 26.0), 26.0);
    let world_field = populate_world_field(
        &ground,
        wet_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 54.0,
            moisture: 0.98,
            liquid_fraction: 0.65,
            compaction: 0.85,
            looseness: 0.08,
            water_depth_m: 0.18,
            response_palette_id: ResponseCardId::WetBasalt.as_u16(),
            semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
            active_tier: ActiveTier::Hz15,
            dirty_bits: DIRTY_THERMO | DIRTY_HYDRO,
            ..Default::default()
        },
        dry_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 24.0,
            moisture: 0.02,
            liquid_fraction: 0.0,
            compaction: 0.99,
            looseness: 0.0,
            water_depth_m: 0.0,
            response_palette_id: ALLOY_HULL_DECK_CARD_ID,
            semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        },
        |x, h, z, m| {
            if h < -1.0 || Vec2::new(x - 16.0, z + 8.0).length() < 11.0 {
                WorldFieldCellUnpacked {
                    temperature_c: 58.0,
                    moisture: 1.0,
                    liquid_fraction: 0.85,
                    water_depth_m: (-h).max(0.25),
                    response_palette_id: ResponseCardId::SeaFoamWater.as_u16(),
                    semantic_dict_id: ResponseCardId::SeaFoamWater.as_u16(),
                    active_tier: ActiveTier::Hz15,
                    dirty_bits: DIRTY_THERMO | DIRTY_HYDRO,
                    ..Default::default()
                }
            } else {
                WorldFieldCellUnpacked {
                    temperature_c: 26.0,
                    moisture: m.min(0.15),
                    liquid_fraction: 0.0,
                    compaction: 0.98,
                    looseness: 0.01,
                    response_palette_id: ALLOY_HULL_DECK_CARD_ID,
                    semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
                    active_tier: ActiveTier::Hz1,
                    ..Default::default()
                }
            }
        },
    );

    let rocks = scatter_cleared_rocks(
        "foundry_slag_ore",
        &mut ground,
        None,
        RockArchetype::BlockyGranite,
        seed,
        &[(-42.0, -30.0, 4.2, 8.5), (42.0, 28.0, 4.0, 7.8)],
        4,
    );

    let rooms = vec![
        RoomLayoutEntry {
            room_id: "foundry_receiving_bay".into(),
            kit_asset: "res://assets/kits/mutan_foundry/receiving_bay.kit.json".into(),
            position: [-34.0, 2.0, 26.0],
            rotation_yaw_deg: -35.0,
            bounds_half_extents: [12.0, 7.0, 11.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "assembly_conveyor_hall".into(),
            kit_asset: "res://assets/kits/mutan_foundry/assembly_hall.kit.json".into(),
            position: [-8.0, 2.0, 8.0],
            rotation_yaw_deg: -35.0,
            bounds_half_extents: [15.0, 9.0, 13.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "coolant_basin_atrium".into(),
            kit_asset: "res://assets/kits/mutan_foundry/coolant_atrium.kit.json".into(),
            position: [16.0, 2.0, -8.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [14.0, 8.0, 13.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "architect_core_nexus".into(),
            kit_asset: "res://assets/kits/mutan_foundry/architect_nexus.kit.json".into(),
            position: [34.0, 6.0, -30.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [13.0, 10.0, 12.0],
            planar_reflection: true,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "foundry_receiving_bay", "assembly_conveyor_hall");
    link_rooms(&mut visibility, "assembly_conveyor_hall", "coolant_basin_atrium");
    link_rooms(&mut visibility, "coolant_basin_atrium", "architect_core_nexus");

    let mut surfaces = BTreeMap::new();
    surfaces.insert("foundry_receiving_bay", WalkmeshSurfaceKind::Metal);
    surfaces.insert("assembly_conveyor_hall", WalkmeshSurfaceKind::Metal);
    surfaces.insert("coolant_basin_atrium", WalkmeshSurfaceKind::Metal);
    surfaces.insert("architect_core_nexus", WalkmeshSurfaceKind::NeonGlass);
    let walkmesh = build_contiguous_zone_walkmesh(
        &rooms,
        &visibility,
        &surfaces,
        WalkmeshSurfaceKind::Metal,
    );

    let p0 = rooms[0].position;
    let p1 = rooms[1].position;
    let p2 = rooms[2].position;
    let p3 = rooms[3].position;

    let placements = vec![
        make_placement(
            "wp_mutan_foundry_arrival",
            "foundry_receiving_bay",
            AreaPlacementKind::Waypoint,
            "wp_mutan_foundry_arrival",
            None,
            p0,
            -35.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_foundry_hero",
            "foundry_receiving_bay",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [p0[0] + 2.0, p0[1], p0[2] - 2.0],
            -35.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "bot_mutan_foundry_foreman",
            "assembly_conveyor_hall",
            AreaPlacementKind::CuteBot,
            "bot_mutan",
            Some("res://assets/personas/chime01.bot.json"),
            [p1[0] - 3.0, p1[1], p1[2]],
            45.0,
            &["factory_network", "companion"],
        ),
        make_placement(
            "wb_foundry_fabrication_bench",
            "assembly_conveyor_hall",
            AreaPlacementKind::Workbench,
            "wb_foundry_fabrication_bench",
            Some("res://assets/props/amp_workbench.mesh.json"),
            [p1[0] + 4.0, p1[1], p1[2]],
            -90.0,
            &["workbench", "interactive"],
        ),
        make_placement(
            "enemy_rogue_sentinel_01",
            "coolant_basin_atrium",
            AreaPlacementKind::Npc,
            "bot_hk",
            Some("res://assets/enemies/foundry_sentinel.mesh.json"),
            p2,
            135.0,
            &["enemies", "gas_combatant", "ztarget_target"],
        ),
        make_placement(
            "term_architect_core_ice",
            "architect_core_nexus",
            AreaPlacementKind::IceTerminal,
            "term_architect_core_ice",
            Some("res://assets/kits/mutan_foundry/archon_console.kit.json"),
            p3,
            0.0,
            &["ice_terminal", "factory_override"],
        ),
        make_return_dove_transition(
            "trans_return_dove_mutan_foundry",
            "foundry_receiving_bay",
            [p0[0] - 5.0, p0[1], p0[2] + 5.0],
            145.0,
        ),
    ];

    let area_package = FmodAreaPackage {
        module_id: "mutan_foundry".into(),
        display_name_id: "planet_mutan_foundry".into(),
        sky_preset: "foundry_smelter_overcast".into(),
        music_stem_manifest: "res://assets/audio/stems/mutan_foundry.stems.json".into(),
        default_spawn_waypoint: "wp_mutan_foundry_arrival".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    };

    let mut ir_scene = enrich_tier2_ir_scene(
        &area_package,
        &Tier2EnvSpec {
            solar_time_hours: 14.0,
            day_of_year: 90.0,
            latitude_deg: 22.0,
            turbidity: 5.0,
            fog_density: 0.014,
            wetness: 0.42,
            noir_mist: true,
            kotor_parity: "M4_78",
            biome_name: "RobotMegabase",
            surface_card_label: "AlloyHullDeck+CoolantWetBasalt",
            water: Some(Tier2WaterSpec {
                name: "MutanCoolantBasins",
                position: [16.0, -1.5, -8.0],
                swell_height: 0.12,
                choppiness: 0.35,
                wind_speed: 4.0,
                foam_threshold: 0.68,
                jerlov_turbidity: 0.34,
                depth_min_m: -4.0,
                authority: "WorldField+CoolantExchanger",
                biome_tag: "coolant_basins",
            }),
        },
        &ground,
        &world_field,
        &[],
        &[],
        &rocks,
        &[],
    )?;

    // Attach real foreplay-rpg::factory_waves FactoryNetwork + BeltTransportLine telemetry node!
    let (factory_net, report) = build_mutan_foundry_factory().map_err(|e| {
        KotorModuleError::InvalidModule {
            module_id: "mutan_foundry".into(),
            issues: vec![format!("factory network build failed: {e}")],
        }
    })?;
    let total_belt_line_slots: u32 = factory_net
        .belt_lines
        .values()
        .map(BeltTransportLine::total_slots)
        .sum();
    let total_belt_line_items: usize = factory_net
        .belt_lines
        .values()
        .map(BeltTransportLine::len)
        .sum();
    let dispatched_units = factory_net
        .machine("droid_dispatch_vault")
        .map_or(0, |m| m.output_count("chime_buddy_unit"));
    let root_id = NodeId::new(1, 1).expect("root node");
    let fn_id = next_node_id(&ir_scene);
    let mut fn_props = BTreeMap::new();
    fn_props.insert("position".into(), IrValue::Vec3([-8.0, 2.0, 8.0]));
    fn_props.insert(
        "factory_authority".into(),
        IrValue::String("foreplay_rpg::factory_waves::FactoryNetwork".into()),
    );
    fn_props.insert(
        "machine_count".into(),
        IrValue::I64(factory_net.machines.len() as i64),
    );
    fn_props.insert(
        "belt_link_count".into(),
        IrValue::I64(factory_net.belts.len() as i64),
    );
    fn_props.insert(
        "belt_transport_line_count".into(),
        IrValue::I64(factory_net.belt_lines.len() as i64),
    );
    fn_props.insert(
        "belt_transport_total_slots".into(),
        IrValue::I64(i64::from(total_belt_line_slots)),
    );
    fn_props.insert(
        "belt_transport_active_items".into(),
        IrValue::I64(total_belt_line_items as i64),
    );
    fn_props.insert(
        "power_generation_mw".into(),
        IrValue::F64(report.total_generation_mw),
    );
    fn_props.insert(
        "power_demand_mw".into(),
        IrValue::F64(report.total_demand_mw),
    );
    fn_props.insert(
        "satisfaction_ratio".into(),
        IrValue::F64(report.satisfaction_ratio),
    );
    fn_props.insert(
        "dispatched_chime_units".into(),
        IrValue::I64(i64::from(dispatched_units)),
    );
    fn_props.insert(
        "ticks_simulated".into(),
        IrValue::I64(factory_net.tick_count as i64),
    );
    ir_scene.nodes.insert(
        fn_id,
        IrNode {
            id: fn_id,
            name: "MutanFoundryFactoryNetwork".into(),
            class_name: "Node3D".into(),
            parent: Some(root_id),
            instance_scene: None,
            properties: fn_props,
            groups: vec![
                "factory_network".into(),
                "belt_transport_line".into(),
                "m4_78_megabase".into(),
            ],
        },
    );

    Ok(ProceduralPlanetCook {
        world_id: "mutan_foundry",
        display_name: "Mutan's Foundry World (M4-78 Megabase)",
        scene_rel_path: Some("scenes/mutan_foundry.fscn"),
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
        trees: Vec::new(),
        water_state: WaterGameplayState::new(),
        area_package,
        ir_scene,
    })
}

// ============================================================================
// 9. Duel Spire (Yavin/Arena parity, 3 zones, Hologram Duel Ring + Mod Dock)
// ============================================================================

/// Cooks **Orbital Bazaar & Duel Spire** (Yavin/Arena parity, 3 zones): collector's hangar,
/// **Hologram Duel Ring**, and **Starlight Mod Dock**.
pub fn cook_duel_spire() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0xD0E1_0009_u64;
    let spire_ring = GroundCorridor {
        id: "duel_spire_concourse".into(),
        kind: CorridorKind::ArcologyPromenade,
        half_width_m: 7.5,
        waypoints_xz: vec![[-26.0, 20.0], [0.0, 0.0], [26.0, -20.0]],
    };

    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-44.0, -44.0],
        [44.0, 44.0],
        3.0,
        None,
        vec![spire_ring],
        Vec::new(),
        2.0,
        |x, z| {
            let arena_bowl = -smoothstep(14.0, 4.0, Vec2::new(x, z).length()) * 1.4;
            let h = 2.0 + arena_bowl;
            let service_spill = smoothstep(10.0, 2.0, Vec2::new(x - 26.0, z + 20.0).length()) * 0.7;
            (h, (0.04 + service_spill).clamp(0.02, 0.90))
        },
    );

    let palette = build_galaxy_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: 20.5,
        humidity: 0.35,
        wind_speed_mps: 1.5,
        precip_rate: 0.0,
    };

    let wet_probe_pos = Vec3::new(26.0, ground.sample_height(26.0, -20.0), -20.0);
    let dry_probe_pos = Vec3::new(0.0, ground.sample_height(0.0, 0.0), 0.0);
    let world_field = populate_world_field(
        &ground,
        wet_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 22.0,
            moisture: 0.94,
            liquid_fraction: 0.45,
            compaction: 0.92,
            looseness: 0.04,
            water_depth_m: 0.08,
            response_palette_id: ResponseCardId::WetBasalt.as_u16(),
            semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
            active_tier: ActiveTier::Hz5,
            dirty_bits: DIRTY_HYDRO,
            ..Default::default()
        },
        dry_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 20.5,
            moisture: 0.02,
            liquid_fraction: 0.0,
            compaction: 0.99,
            looseness: 0.0,
            water_depth_m: 0.0,
            response_palette_id: ALLOY_HULL_DECK_CARD_ID,
            semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        },
        |_x, _h, _z, m| WorldFieldCellUnpacked {
            temperature_c: 20.5,
            moisture: m.min(0.18),
            liquid_fraction: 0.0,
            compaction: 0.98,
            looseness: 0.01,
            response_palette_id: ALLOY_HULL_DECK_CARD_ID,
            semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        },
    );

    let rocks = scatter_cleared_rocks(
        "duel_spire_trophy_mineral",
        &mut ground,
        None,
        RockArchetype::ColumnarBasalt,
        seed,
        &[(-32.0, -26.0, 3.2, 6.5), (32.0, 26.0, 3.2, 6.5)],
        0,
    );
    let trees = scatter_cleared_trees(
        "duel_spire_bonsai",
        &ground,
        None,
        TreeSpeciesPreset::JapaneseMaple,
        TreeSeasonState::Autumn,
        seed,
        4,
        (0.65, 0.9),
    );

    let rooms = vec![
        RoomLayoutEntry {
            room_id: "collectors_hangar".into(),
            kit_asset: "res://assets/kits/duel_spire/collectors_hangar.kit.json".into(),
            position: [-26.0, 2.0, 20.0],
            rotation_yaw_deg: -38.0,
            bounds_half_extents: [12.0, 7.0, 12.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "hologram_duel_ring".into(),
            kit_asset: "res://assets/kits/duel_spire/hologram_duel_ring.kit.json".into(),
            position: [0.0, 0.6, 0.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [14.0, 10.0, 14.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "starlight_mod_dock".into(),
            kit_asset: "res://assets/kits/duel_spire/mod_dock.kit.json".into(),
            position: [26.0, 2.0, -20.0],
            rotation_yaw_deg: -38.0,
            bounds_half_extents: [11.0, 6.0, 11.0],
            planar_reflection: false,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "collectors_hangar", "hologram_duel_ring");
    link_rooms(&mut visibility, "hologram_duel_ring", "starlight_mod_dock");

    let mut surfaces = BTreeMap::new();
    surfaces.insert("collectors_hangar", WalkmeshSurfaceKind::Metal);
    surfaces.insert("hologram_duel_ring", WalkmeshSurfaceKind::NeonGlass);
    surfaces.insert("starlight_mod_dock", WalkmeshSurfaceKind::Metal);
    let walkmesh = build_contiguous_zone_walkmesh(
        &rooms,
        &visibility,
        &surfaces,
        WalkmeshSurfaceKind::Metal,
    );

    let p0 = rooms[0].position;
    let p1 = rooms[1].position;
    let p2 = rooms[2].position;

    let placements = vec![
        make_placement(
            "wp_duel_spire_hangar",
            "collectors_hangar",
            AreaPlacementKind::Waypoint,
            "wp_duel_spire_hangar",
            None,
            p0,
            -38.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_duel_hero",
            "collectors_hangar",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [p0[0] + 2.0, p0[1], p0[2] - 2.0],
            -38.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "enemy_hologram_champion",
            "hologram_duel_ring",
            AreaPlacementKind::Npc,
            "knight_rio",
            Some("res://assets/enemies/holo_duelist.mesh.json"),
            [p1[0] + 3.0, p1[1], p1[2] - 3.0],
            142.0,
            &["duel_arena", "enemies", "gas_combatant", "ztarget_target"],
        ),
        make_placement(
            "wb_duel_spire_master_mod_dock",
            "starlight_mod_dock",
            AreaPlacementKind::Workbench,
            "wb_duel_spire_master_mod_dock",
            Some("res://assets/props/master_mod_bench.mesh.json"),
            p2,
            0.0,
            &["workbench", "mod_dock", "interactive"],
        ),
        make_return_dove_transition(
            "trans_return_dove_duel_spire",
            "collectors_hangar",
            [p0[0] - 5.0, p0[1], p0[2] + 5.0],
            142.0,
        ),
    ];

    let area_package = FmodAreaPackage {
        module_id: "duel_spire".into(),
        display_name_id: "planet_duel_spire".into(),
        sky_preset: "orbital_nebula_arena".into(),
        music_stem_manifest: "res://assets/audio/stems/duel_spire.stems.json".into(),
        default_spawn_waypoint: "wp_duel_spire_hangar".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    };

    let ir_scene = enrich_tier2_ir_scene(
        &area_package,
        &Tier2EnvSpec {
            solar_time_hours: 20.5,
            day_of_year: 120.0,
            latitude_deg: 0.0,
            turbidity: 1.5,
            fog_density: 0.006,
            wetness: 0.15,
            noir_mist: false,
            kotor_parity: "Yavin_Arena",
            biome_name: "OrbitalBazaar",
            surface_card_label: "AlloyHullDeck+ModDockCoolant",
            water: None,
        },
        &ground,
        &world_field,
        &[],
        &[],
        &rocks,
        &trees,
    )?;

    Ok(ProceduralPlanetCook {
        world_id: "duel_spire",
        display_name: "Orbital Bazaar & Duel Spire",
        scene_rel_path: Some("scenes/duel_spire.fscn"),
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

// ============================================================================
// 10. Oracle Dreadnought (Leviathan mid-game twist, 5 zones, GoldDreadnought)
// ============================================================================

/// Cooks **Waldarian Oracle Dreadnought** (Leviathan mid-game twist, 5 zones):
/// detention block breakout, interrogation wing, curved gold observation galleries,
/// armory turbolift, and the Oracle command bridge.
pub fn cook_oracle_dread() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0x04AC_0010_u64;
    let dread_spine = GroundCorridor {
        id: "oracle_gold_gallery_spine".into(),
        kind: CorridorKind::ArcologyPromenade,
        half_width_m: 7.0,
        waypoints_xz: vec![[0.0, 40.0], [0.0, 18.0], [0.0, -4.0], [0.0, -24.0], [0.0, -42.0]],
    };

    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-48.0, -52.0],
        [48.0, 52.0],
        3.0,
        None,
        vec![dread_spine],
        Vec::new(),
        2.0,
        |x, z| {
            let deck_climb = smoothstep(40.0, -42.0, z) * 8.0;
            let hull_curve = (x * 0.04).cos() * 0.4;
            (deck_climb + hull_curve, 0.05)
        },
    );

    let palette = build_galaxy_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: 21.0,
        humidity: 0.30,
        wind_speed_mps: 0.5,
        precip_rate: 0.0,
    };

    // Damaged bridge conduit coolant spill vs dry gilded warship hull deck.
    let wet_probe_pos = Vec3::new(0.0, ground.sample_height(0.0, -24.0), -24.0);
    let dry_probe_pos = Vec3::new(0.0, ground.sample_height(0.0, 40.0), 40.0);
    let world_field = populate_world_field(
        &ground,
        wet_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 48.0,
            moisture: 0.95,
            liquid_fraction: 0.50,
            compaction: 0.90,
            looseness: 0.03,
            water_depth_m: 0.09,
            response_palette_id: ResponseCardId::WetBasalt.as_u16(),
            semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
            active_tier: ActiveTier::Hz15,
            dirty_bits: DIRTY_THERMO | DIRTY_HYDRO,
            ..Default::default()
        },
        dry_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 21.0,
            moisture: 0.02,
            liquid_fraction: 0.0,
            compaction: 0.99,
            looseness: 0.0,
            water_depth_m: 0.0,
            response_palette_id: ALLOY_HULL_DECK_CARD_ID,
            semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        },
        |_x, _h, _z, _m| WorldFieldCellUnpacked {
            temperature_c: 21.0,
            moisture: 0.03,
            liquid_fraction: 0.0,
            compaction: 0.99,
            looseness: 0.0,
            response_palette_id: ALLOY_HULL_DECK_CARD_ID,
            semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        },
    );

    let rocks = scatter_cleared_rocks(
        "oracle_gold_monolith",
        &mut ground,
        None,
        RockArchetype::ColumnarBasalt,
        seed,
        &[(-28.0, -4.0, 3.4, 9.5), (28.0, -4.0, 3.4, 9.5)],
        0,
    );

    let rooms = vec![
        RoomLayoutEntry {
            room_id: "detention_block".into(),
            kit_asset: "res://assets/kits/oracle_dread/detention_block.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, 40.0), 40.0],
            rotation_yaw_deg: 180.0,
            bounds_half_extents: [11.0, 5.0, 10.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "interrogation_cell_wing".into(),
            kit_asset: "res://assets/kits/oracle_dread/interrogation_wing.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, 18.0), 18.0],
            rotation_yaw_deg: 180.0,
            bounds_half_extents: [11.0, 5.0, 10.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "gold_observation_gallery".into(),
            kit_asset: "res://assets/kits/oracle_dread/curved_gold_gallery.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, -4.0), -4.0],
            rotation_yaw_deg: 180.0,
            bounds_half_extents: [16.0, 9.0, 11.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "armory_turbolift_bay".into(),
            kit_asset: "res://assets/kits/oracle_dread/armory_turbolift.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, -24.0), -24.0],
            rotation_yaw_deg: 180.0,
            bounds_half_extents: [11.0, 6.0, 9.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "oracle_command_bridge".into(),
            kit_asset: "res://assets/kits/oracle_dread/command_bridge.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, -42.0), -42.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [15.0, 9.0, 10.0],
            planar_reflection: true,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "detention_block", "interrogation_cell_wing");
    link_rooms(&mut visibility, "interrogation_cell_wing", "gold_observation_gallery");
    link_rooms(&mut visibility, "gold_observation_gallery", "armory_turbolift_bay");
    link_rooms(&mut visibility, "armory_turbolift_bay", "oracle_command_bridge");

    let mut surfaces = BTreeMap::new();
    surfaces.insert("detention_block", WalkmeshSurfaceKind::Metal);
    surfaces.insert("interrogation_cell_wing", WalkmeshSurfaceKind::Metal);
    surfaces.insert("gold_observation_gallery", WalkmeshSurfaceKind::NeonGlass);
    surfaces.insert("armory_turbolift_bay", WalkmeshSurfaceKind::Metal);
    surfaces.insert("oracle_command_bridge", WalkmeshSurfaceKind::NeonGlass);
    let walkmesh = build_contiguous_zone_walkmesh(
        &rooms,
        &visibility,
        &surfaces,
        WalkmeshSurfaceKind::Metal,
    );

    let p0 = rooms[0].position;
    let p1 = rooms[1].position;
    let p2 = rooms[2].position;
    let p3 = rooms[3].position;
    let p4 = rooms[4].position;

    let mut cell_ice = make_placement(
        "term_detention_release_ice",
        "interrogation_cell_wing",
        AreaPlacementKind::IceTerminal,
        "term_detention_release_ice",
        Some("res://assets/kits/oracle_dread/security_console.kit.json"),
        [p1[0] + 4.0, p1[1], p1[2]],
        -90.0,
        &["ice_terminal", "prison_break"],
    );
    cell_ice.locked = true;
    cell_ice.security_dc = 15;

    let placements = vec![
        make_placement(
            "wp_oracle_detention_cell",
            "detention_block",
            AreaPlacementKind::Waypoint,
            "wp_oracle_detention_cell",
            None,
            p0,
            180.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_oracle_captive",
            "detention_block",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [p0[0] + 2.0, p0[1], p0[2] - 2.0],
            180.0,
            &["players", "hero", "gas_combatant"],
        ),
        cell_ice,
        make_placement(
            "enemy_golden_armada_guard_01",
            "gold_observation_gallery",
            AreaPlacementKind::Npc,
            "order_ancient",
            Some("res://assets/enemies/golden_armada_elite.mesh.json"),
            p2,
            0.0,
            &["enemies", "gas_combatant", "ztarget_target"],
        ),
        make_placement(
            "wb_oracle_armory_bench",
            "armory_turbolift_bay",
            AreaPlacementKind::Workbench,
            "wb_oracle_armory_bench",
            Some("res://assets/props/amp_workbench.mesh.json"),
            [p3[0] - 4.0, p3[1], p3[2]],
            90.0,
            &["workbench", "interactive"],
        ),
        make_placement(
            "boss_oracle_bridge_nemesis",
            "oracle_command_bridge",
            AreaPlacementKind::Npc,
            "infiltrator_andro",
            Some("res://assets/enemies/oracle_commander.mesh.json"),
            [p4[0], p4[1], p4[2] - 3.0],
            0.0,
            &["boss", "leviathan_twist", "enemies", "gas_combatant"],
        ),
        make_return_dove_transition(
            "trans_escape_platinum_dove_oracle",
            "oracle_command_bridge",
            [p4[0] + 6.0, p4[1], p4[2] + 3.0],
            -90.0,
        ),
    ];

    let area_package = FmodAreaPackage {
        module_id: "oracle_dread".into(),
        display_name_id: "planet_oracle_dread".into(),
        sky_preset: "oracle_deep_space_gold".into(),
        music_stem_manifest: "res://assets/audio/stems/oracle_dread.stems.json".into(),
        default_spawn_waypoint: "wp_oracle_detention_cell".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    };

    let ir_scene = enrich_tier2_ir_scene(
        &area_package,
        &Tier2EnvSpec {
            solar_time_hours: 23.4,
            day_of_year: 180.0,
            latitude_deg: 0.0,
            turbidity: 1.2,
            fog_density: 0.007,
            wetness: 0.20,
            noir_mist: true,
            kotor_parity: "Leviathan",
            biome_name: "GoldDreadnought",
            surface_card_label: "AlloyHullDeck+ConduitCoolant",
            water: None,
        },
        &ground,
        &world_field,
        &[],
        &[],
        &rocks,
        &[],
    )?;

    Ok(ProceduralPlanetCook {
        world_id: "oracle_dread",
        display_name: "Waldarian Oracle Dreadnought",
        scene_rel_path: Some("scenes/oracle_dread.fscn"),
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
        trees: Vec::new(),
        water_state: WaterGameplayState::new(),
        area_package,
        ir_scene,
    })
}

// ============================================================================
// 11. Synergy's Mainframe (K2 Force-Echo mindspace, 4 zones, mirror_pool)
// ============================================================================

/// Cooks **Synergy's Mainframe** (K2 Force-Echo mindspace, 4 zones): Echo Threshold,
/// **Follow-the-Light darkness maze**, **Memory Mirror Vault**, and Harmonic Core Sanctum.
pub fn cook_mainframe() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0x514E_0011_u64;
    let light_maze_path = GroundCorridor {
        id: "mainframe_follow_the_light_path".into(),
        kind: CorridorKind::FootpathTrail,
        half_width_m: 6.5,
        waypoints_xz: vec![[-30.0, 26.0], [-4.0, 10.0], [16.0, -8.0], [32.0, -28.0]],
    };
    let mirror_clearance = ReefClearanceZone {
        id: "memory_mirror_pool_ring".into(),
        center_xz: [16.0, -8.0],
        radius_m: 14.0,
        purpose: "Planar Memory Mirror Vault reflection pool".into(),
    };

    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-48.0, -48.0],
        [48.0, 48.0],
        3.0,
        Some(-0.4),
        vec![light_maze_path],
        vec![mirror_clearance],
        2.0,
        |x, z| {
            let mirror_dip = -smoothstep(18.0, 4.0, Vec2::new(x - 16.0, z + 8.0).length()) * 1.1;
            let sanctum_plinth = smoothstep(-16.0, -32.0, z) * 2.4;
            let h = 0.6 + mirror_dip + sanctum_plinth;
            let pool_moist = smoothstep(0.4, -0.3, h);
            (h, (0.12 + pool_moist * 0.86).clamp(0.05, 1.0))
        },
    );

    let palette = build_galaxy_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: 18.0,
        humidity: 0.50,
        wind_speed_mps: 2.0,
        precip_rate: 0.0,
    };

    let wet_probe_pos = Vec3::new(16.0, ground.sample_height(16.0, -8.0), -8.0);
    let dry_probe_pos = Vec3::new(-30.0, ground.sample_height(-30.0, 26.0), 26.0);
    let world_field = populate_world_field(
        &ground,
        wet_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 17.0,
            moisture: 1.0,
            liquid_fraction: 0.92,
            compaction: 0.25,
            looseness: 0.50,
            water_depth_m: 0.35,
            response_palette_id: ResponseCardId::SeaFoamWater.as_u16(),
            semantic_dict_id: ResponseCardId::SeaFoamWater.as_u16(),
            active_tier: ActiveTier::Hz15,
            dirty_bits: DIRTY_HYDRO,
            ..Default::default()
        },
        dry_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 19.0,
            moisture: 0.02,
            liquid_fraction: 0.0,
            compaction: 0.99,
            looseness: 0.0,
            water_depth_m: 0.0,
            response_palette_id: ALLOY_HULL_DECK_CARD_ID,
            semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        },
        |_x, h, _z, m| {
            if h < 0.0 {
                WorldFieldCellUnpacked {
                    temperature_c: 17.5,
                    moisture: 1.0,
                    liquid_fraction: 0.95,
                    water_depth_m: (-h).max(0.2),
                    response_palette_id: ResponseCardId::SeaFoamWater.as_u16(),
                    semantic_dict_id: ResponseCardId::SeaFoamWater.as_u16(),
                    active_tier: ActiveTier::Hz15,
                    dirty_bits: DIRTY_HYDRO,
                    ..Default::default()
                }
            } else {
                WorldFieldCellUnpacked {
                    temperature_c: 19.0,
                    moisture: m.min(0.15),
                    liquid_fraction: 0.0,
                    compaction: 0.98,
                    looseness: 0.01,
                    response_palette_id: ALLOY_HULL_DECK_CARD_ID,
                    semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
                    active_tier: ActiveTier::Hz1,
                    ..Default::default()
                }
            }
        },
    );

    let rocks = scatter_cleared_rocks(
        "mainframe_memory_shard",
        &mut ground,
        None,
        RockArchetype::SlateSlabs,
        seed,
        &[(-38.0, -26.0, 3.6, 8.8), (38.0, 26.0, 3.6, 8.8)],
        3,
    );
    let trees = scatter_cleared_trees(
        "mainframe_echo_willow",
        &ground,
        None,
        TreeSpeciesPreset::WeepingWillow,
        TreeSeasonState::Autumn,
        seed,
        6,
        (0.9, 1.3),
    );

    let rooms = vec![
        RoomLayoutEntry {
            room_id: "echo_threshold_nexus".into(),
            kit_asset: "res://assets/kits/mainframe/echo_threshold.kit.json".into(),
            position: [-30.0, 0.8, 26.0],
            rotation_yaw_deg: -40.0,
            bounds_half_extents: [11.0, 7.0, 11.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "follow_the_light_maze".into(),
            kit_asset: "res://assets/kits/mainframe/light_darkness_maze.kit.json".into(),
            position: [-4.0, 0.6, 10.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [14.0, 8.0, 14.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "memory_mirror_vault".into(),
            kit_asset: "res://assets/kits/mainframe/memory_mirror_vault.kit.json".into(),
            position: [16.0, 0.2, -8.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [14.0, 9.0, 14.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "harmonic_core_sanctum".into(),
            kit_asset: "res://assets/kits/mainframe/harmonic_sanctum.kit.json".into(),
            position: [32.0, 2.8, -28.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [12.0, 10.0, 12.0],
            planar_reflection: true,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "echo_threshold_nexus", "follow_the_light_maze");
    link_rooms(&mut visibility, "follow_the_light_maze", "memory_mirror_vault");
    link_rooms(&mut visibility, "memory_mirror_vault", "harmonic_core_sanctum");

    let mut surfaces = BTreeMap::new();
    surfaces.insert("echo_threshold_nexus", WalkmeshSurfaceKind::NeonGlass);
    surfaces.insert("follow_the_light_maze", WalkmeshSurfaceKind::NeonGlass);
    surfaces.insert("memory_mirror_vault", WalkmeshSurfaceKind::Water);
    surfaces.insert("harmonic_core_sanctum", WalkmeshSurfaceKind::NeonGlass);
    let walkmesh = build_contiguous_zone_walkmesh(
        &rooms,
        &visibility,
        &surfaces,
        WalkmeshSurfaceKind::NeonGlass,
    );

    let p0 = rooms[0].position;
    let p1 = rooms[1].position;
    let p2 = rooms[2].position;
    let p3 = rooms[3].position;

    let placements = vec![
        make_placement(
            "wp_mainframe_threshold",
            "echo_threshold_nexus",
            AreaPlacementKind::Waypoint,
            "wp_mainframe_threshold",
            None,
            p0,
            -40.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_mindspace_hero",
            "echo_threshold_nexus",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [p0[0] + 2.0, p0[1], p0[2] - 2.0],
            -40.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "npc_synergy_hologram_guide",
            "echo_threshold_nexus",
            AreaPlacementKind::Npc,
            "ai_synergy",
            Some("res://assets/personas/synergy.persona.json"),
            [p0[0] + 4.0, p0[1], p0[2] - 4.0],
            140.0,
            &["synergy", "dialogue", "follow_the_light"],
        ),
        make_placement(
            "trig_follow_the_light_beacon",
            "follow_the_light_maze",
            AreaPlacementKind::Trigger,
            "trig_follow_the_light_beacon",
            None,
            p1,
            0.0,
            &["follow_the_light", "darkness_maze"],
        ),
        make_placement(
            "enemy_shadow_echo_reflection",
            "memory_mirror_vault",
            AreaPlacementKind::Npc,
            "hero_armor",
            Some("res://assets/enemies/shadow_echo_self.mesh.json"),
            p2,
            135.0,
            &["mirror_trial", "enemies", "gas_combatant", "ztarget_target"],
        ),
        make_placement(
            "loot_starlight_knight_crystal",
            "harmonic_core_sanctum",
            AreaPlacementKind::LootContainer,
            "holocron",
            Some("res://assets/props/harmonic_core_crystal.mesh.json"),
            p3,
            0.0,
            &["prestige_awakening", "quest_item"],
        ),
        make_return_dove_transition(
            "trans_return_dove_mainframe",
            "harmonic_core_sanctum",
            [p3[0] + 5.0, p3[1], p3[2] - 4.0],
            0.0,
        ),
    ];

    let area_package = FmodAreaPackage {
        module_id: "mainframe".into(),
        display_name_id: "planet_mainframe".into(),
        sky_preset: "mainframe_starlight_void".into(),
        music_stem_manifest: "res://assets/audio/stems/mainframe.stems.json".into(),
        default_spawn_waypoint: "wp_mainframe_threshold".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    };

    let ir_scene = enrich_tier2_ir_scene(
        &area_package,
        &Tier2EnvSpec {
            solar_time_hours: 0.5,
            day_of_year: 1.0,
            latitude_deg: 0.0,
            turbidity: 1.0,
            fog_density: 0.022,
            wetness: 0.60,
            noir_mist: true,
            kotor_parity: "ForceEcho",
            biome_name: "HoloMindspace",
            surface_card_label: "SeaFoamMirrorPool+AlloyHoloDeck",
            water: Some(Tier2WaterSpec {
                name: "MainframeMirrorPool",
                position: [16.0, -0.4, -8.0],
                swell_height: 0.03,
                choppiness: 0.08,
                wind_speed: 1.2,
                foam_threshold: 0.95,
                jerlov_turbidity: 0.06,
                depth_min_m: -1.5,
                authority: "WorldField+PlanarMirrorPool",
                biome_tag: "mirror_pool",
            }),
        },
        &ground,
        &world_field,
        &[],
        &[],
        &rocks,
        &trees,
    )?;

    Ok(ProceduralPlanetCook {
        world_id: "mainframe",
        display_name: "Synergy's Mainframe (Echo Mindspace)",
        scene_rel_path: Some("scenes/mainframe.fscn"),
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

// ============================================================================
// 12. Shattered Echo (Star Forge + Malachor V climax, 5 zones, MegaStormRuin)
// ============================================================================

/// Cooks **Armada Wall & Shattered Echo** (Star Forge + Malachor V climax, 5 zones):
/// storm-ocean orbital dive breach, **Armada Wall mech trench**, **Starlight Rooftop uplink**,
/// shattering abyss gauntlet, and the **Shattered Echo core** finale.
pub fn cook_shattered_echo() -> Result<ProceduralPlanetCook, KotorModuleError> {
    let seed = 0x54A7_0012_u64;
    let armada_trench_lane = GroundCorridor {
        id: "armada_wall_mech_trench_lane".into(),
        kind: CorridorKind::GalleonTrenchLane,
        half_width_m: 8.0,
        waypoints_xz: vec![[0.0, 44.0], [0.0, 20.0], [0.0, -2.0], [0.0, -24.0], [0.0, -44.0]],
    };

    // Storm runoff cascade pouring off the ruined Armada Wall into the storm ocean!
    let storm_pts = vec![
        Vec3::new(26.0, 19.5, -20.0),
        Vec3::new(27.0, 14.0, -6.0),
        Vec3::new(28.0, 4.5, 4.0),
        Vec3::new(29.0, 0.8, 28.0),
    ];
    let storm_meta = vec![
        WaterSplineNodeMeta {
            depth: 1.5,
            flow_speed: 4.2,
            river_half_width: 5.0,
            audio_intensity: 0.9,
            turbulence: 0.85,
        };
        4
    ];
    let river = ProceduralRiverGenerator::new(
        storm_pts,
        storm_meta,
        false,
        ProceduralRiverConfig {
            sample_step_m: 2.0,
            waterfall_slope_threshold: 0.30,
            bank_shoulder_width_m: 4.5,
            ..Default::default()
        },
    );

    let mut ground = SharedGroundField::from_analytic(
        seed,
        [-54.0, -54.0],
        [54.0, 54.0],
        3.0,
        Some(0.0),
        vec![armada_trench_lane],
        Vec::new(),
        2.5,
        |x, z| {
            let ascent = smoothstep(46.0, -46.0, z) * 26.0;
            let wall_buttress = smoothstep(14.0, 42.0, x.abs()) * 9.0;
            let h = 0.6 + ascent + wall_buttress + (x * 0.08).sin() * (z * 0.08).cos() * 1.1;
            let storm_spray = smoothstep(-28.0, 42.0, z) * 0.85 + 0.12;
            (h, storm_spray.clamp(0.1, 1.0))
        },
    );
    ground.apply_river_carve(&river);

    let palette = build_galaxy_response_palette();
    let response_env = ResponseEnv {
        ambient_temp_c: 9.5,
        humidity: 0.96,
        wind_speed_mps: 24.0,
        precip_rate: 0.90,
    };

    let wet_probe_pos = Vec3::new(0.0, ground.sample_height(0.0, 44.0), 44.0);
    let dry_probe_pos = Vec3::new(0.0, ground.sample_height(0.0, -44.0), -44.0);
    let world_field = populate_world_field(
        &ground,
        wet_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 8.5,
            moisture: 0.99,
            liquid_fraction: 0.65,
            compaction: 0.72,
            looseness: 0.18,
            water_depth_m: 0.24,
            response_palette_id: ResponseCardId::WetBasalt.as_u16(),
            semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
            active_tier: ActiveTier::Hz30,
            dirty_bits: DIRTY_HYDRO,
            ..Default::default()
        },
        dry_probe_pos,
        WorldFieldCellUnpacked {
            temperature_c: 22.0,
            moisture: 0.03,
            liquid_fraction: 0.0,
            compaction: 0.99,
            looseness: 0.0,
            water_depth_m: 0.0,
            response_palette_id: ALLOY_HULL_DECK_CARD_ID,
            semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
            active_tier: ActiveTier::Hz1,
            ..Default::default()
        },
        |x, h, z, m| {
            let carve = river.evaluate_river_terrain_carve(x, z, h);
            if carve.is_submerged || h < 0.2 {
                WorldFieldCellUnpacked {
                    temperature_c: 8.0,
                    moisture: 1.0,
                    liquid_fraction: 1.0,
                    water_depth_m: carve.channel_depth.max(0.5),
                    response_palette_id: ResponseCardId::SeaFoamWater.as_u16(),
                    semantic_dict_id: ResponseCardId::SeaFoamWater.as_u16(),
                    active_tier: ActiveTier::Hz30,
                    dirty_bits: DIRTY_HYDRO,
                    ..Default::default()
                }
            } else if z < -30.0 {
                WorldFieldCellUnpacked {
                    temperature_c: 21.0,
                    moisture: 0.06,
                    liquid_fraction: 0.0,
                    compaction: 0.98,
                    looseness: 0.01,
                    response_palette_id: ALLOY_HULL_DECK_CARD_ID,
                    semantic_dict_id: ALLOY_HULL_DECK_CARD_ID,
                    active_tier: ActiveTier::Hz1,
                    ..Default::default()
                }
            } else {
                WorldFieldCellUnpacked {
                    temperature_c: 10.0,
                    moisture: m.max(0.80),
                    liquid_fraction: 0.44,
                    compaction: 0.78,
                    looseness: 0.14,
                    water_depth_m: 0.08,
                    response_palette_id: ResponseCardId::WetBasalt.as_u16(),
                    semantic_dict_id: ResponseCardId::WetBasalt.as_u16(),
                    active_tier: ActiveTier::Hz15,
                    dirty_bits: DIRTY_HYDRO,
                    ..Default::default()
                }
            }
        },
    );

    let rocks = scatter_cleared_rocks(
        "shattered_echo_monolith",
        &mut ground,
        Some(&river),
        RockArchetype::ColumnarBasalt,
        seed,
        &[
            (-42.0, 34.0, 4.8, 15.0),
            (-44.0, 0.0, 5.0, 17.0),
            (-42.0, -34.0, 4.6, 16.0),
            (46.0, -34.0, 4.6, 16.5),
            (46.0, 34.0, 4.4, 14.5),
        ],
        8,
    );

    let rooms = vec![
        RoomLayoutEntry {
            room_id: "storm_ocean_dive_breach".into(),
            kit_asset: "res://assets/kits/shattered_echo/storm_ocean_breach.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, 44.0), 44.0],
            rotation_yaw_deg: 180.0,
            bounds_half_extents: [14.0, 7.0, 10.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "armada_wall_mech_trench".into(),
            kit_asset: "res://assets/kits/shattered_echo/armada_mech_trench.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, 20.0), 20.0],
            rotation_yaw_deg: 180.0,
            bounds_half_extents: [13.0, 8.0, 11.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "starlight_rooftop_uplink".into(),
            kit_asset: "res://assets/kits/shattered_echo/rooftop_uplink.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, -2.0), -2.0],
            rotation_yaw_deg: 180.0,
            bounds_half_extents: [14.0, 9.0, 10.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "echo_bridge_gauntlet".into(),
            kit_asset: "res://assets/kits/shattered_echo/echo_gauntlet.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, -24.0), -24.0],
            rotation_yaw_deg: 180.0,
            bounds_half_extents: [10.0, 8.0, 10.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "shattered_echo_core".into(),
            kit_asset: "res://assets/kits/shattered_echo/shattered_core.kit.json".into(),
            position: [0.0, ground.sample_height(0.0, -44.0), -44.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [16.0, 14.0, 12.0],
            planar_reflection: true,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "storm_ocean_dive_breach", "armada_wall_mech_trench");
    link_rooms(&mut visibility, "armada_wall_mech_trench", "starlight_rooftop_uplink");
    link_rooms(&mut visibility, "starlight_rooftop_uplink", "echo_bridge_gauntlet");
    link_rooms(&mut visibility, "echo_bridge_gauntlet", "shattered_echo_core");

    let mut surfaces = BTreeMap::new();
    surfaces.insert("storm_ocean_dive_breach", WalkmeshSurfaceKind::Water);
    surfaces.insert("armada_wall_mech_trench", WalkmeshSurfaceKind::Metal);
    surfaces.insert("starlight_rooftop_uplink", WalkmeshSurfaceKind::NeonGlass);
    surfaces.insert("echo_bridge_gauntlet", WalkmeshSurfaceKind::Metal);
    surfaces.insert("shattered_echo_core", WalkmeshSurfaceKind::NeonGlass);
    let walkmesh = build_contiguous_zone_walkmesh(
        &rooms,
        &visibility,
        &surfaces,
        WalkmeshSurfaceKind::Metal,
    );

    let p0 = rooms[0].position;
    let p1 = rooms[1].position;
    let p2 = rooms[2].position;
    let p3 = rooms[3].position;
    let p4 = rooms[4].position;

    let placements = vec![
        make_placement(
            "wp_shattered_echo_breach",
            "storm_ocean_dive_breach",
            AreaPlacementKind::Waypoint,
            "wp_shattered_echo_breach",
            None,
            p0,
            180.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_climax_hero",
            "storm_ocean_dive_breach",
            AreaPlacementKind::Npc,
            "hero_armor",
            Some("res://assets/personas/tekkajem_armor.persona.json"),
            [p0[0] + 2.0, p0[1], p0[2] - 2.0],
            180.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "placeable_pegas_mech_trench_support",
            "armada_wall_mech_trench",
            AreaPlacementKind::Placeable,
            "mech_pegas",
            Some("res://assets/personas/pegas.mech.json"),
            [p1[0] - 4.0, p1[1], p1[2]],
            180.0,
            &["mech_support", "armada_wall"],
        ),
        make_placement(
            "wb_starlight_rooftop_rally",
            "starlight_rooftop_uplink",
            AreaPlacementKind::Workbench,
            "wb_starlight_rooftop_rally",
            Some("res://assets/props/amp_workbench.mesh.json"),
            [p2[0] + 4.0, p2[1], p2[2]],
            -90.0,
            &["workbench", "rooftop_uplink", "interactive"],
        ),
        make_placement(
            "enemy_armada_gauntlet_captain",
            "echo_bridge_gauntlet",
            AreaPlacementKind::Npc,
            "order_ancient",
            Some("res://assets/enemies/armada_vanguard.mesh.json"),
            p3,
            0.0,
            &["enemies", "gas_combatant", "ztarget_target"],
        ),
        make_placement(
            "boss_shattered_echo_finale",
            "shattered_echo_core",
            AreaPlacementKind::Npc,
            "order_bad",
            Some("res://assets/enemies/shattered_echo_boss.mesh.json"),
            [p4[0], p4[1], p4[2] - 4.0],
            0.0,
            &["final_boss", "encore_showdown", "enemies", "gas_combatant", "ztarget_target"],
        ),
        make_return_dove_transition(
            "trans_extract_platinum_dove_climax",
            "storm_ocean_dive_breach",
            [p0[0], p0[1], p0[2] + 6.0],
            0.0,
        ),
    ];

    let area_package = FmodAreaPackage {
        module_id: "shattered_echo".into(),
        display_name_id: "planet_shattered_echo".into(),
        sky_preset: "shattered_echo_lightning_maelstrom".into(),
        music_stem_manifest: "res://assets/audio/stems/shattered_echo.stems.json".into(),
        default_spawn_waypoint: "wp_shattered_echo_breach".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    };

    let plunge_pools = river.plunge_pool_anchors().to_vec();
    let crossings = river.crossing_candidates().to_vec();
    let ir_scene = enrich_tier2_ir_scene(
        &area_package,
        &Tier2EnvSpec {
            solar_time_hours: 19.6,
            day_of_year: 355.0,
            latitude_deg: -62.0,
            turbidity: 6.5,
            fog_density: 0.020,
            wetness: 0.96,
            noir_mist: true,
            kotor_parity: "StarForge_Malachor",
            biome_name: "MegaStormRuin",
            surface_card_label: "StormWetBasalt+SeaFoamOceanDive+AlloyCore",
            water: Some(Tier2WaterSpec {
                name: "ShatteredEchoStormOcean",
                position: [0.0, 0.0, 44.0],
                swell_height: 2.6,
                choppiness: 1.85,
                wind_speed: 24.0,
                foam_threshold: 0.34,
                jerlov_turbidity: 0.42,
                depth_min_m: -45.0,
                authority: "neptune_v0_3_0+ProceduralRiverGenerator",
                biome_tag: "storm_ocean_dive",
            }),
        },
        &ground,
        &world_field,
        &plunge_pools,
        &[],
        &rocks,
        &[],
    )?;

    Ok(ProceduralPlanetCook {
        world_id: "shattered_echo",
        display_name: "Armada Wall & Shattered Echo",
        scene_rel_path: Some("scenes/shattered_echo.fscn"),
        water_biome: Some(WaterBiomeKind::AhtoDeepOcean),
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
        trees: Vec::new(),
        water_state: WaterGameplayState::new(),
        area_package,
        ir_scene,
    })
}

// ============================================================================
// Master Tier-2/3/4 Batch Cooker
// ============================================================================

/// Cooks all **12 remaining KOTOR-3 planets** in canonical order so that combined with
/// [`crate::scenes`] and [`crate::procedural_worlds`], **17/17 planets** in `planets.2da.tsv`
/// have real, validated `FmodAreaPackage` + `.fscn` scenes.
pub fn cook_all_tier2_worlds() -> Result<Vec<ProceduralPlanetCook>, KotorModuleError> {
    Ok(vec![
        cook_neon_angeles()?,
        cook_orbital_ring()?,
        cook_obsidian_choir()?,
        cook_shadow_arcade()?,
        cook_gabor_ridge()?,
        cook_citadel_city()?,
        cook_coral_crown()?,
        cook_mutan_foundry()?,
        cook_duel_spire()?,
        cook_oracle_dread()?,
        cook_mainframe()?,
        cook_shattered_echo()?,
    ])
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use foreplay_rpg::kotor_modules::DisplayNameMode;

    use super::*;
    use crate::procedural_worlds::cook_all_flagship_worlds;
    use crate::scenes::build_all_vertical_slice_zones;
    use crate::universe::GalaxyCatalog;

    #[test]
    fn all_12_tier2_worlds_match_planets_2da_validate_walkmesh_bfs_worldfield_and_fscn() {
        let catalog = GalaxyCatalog::load_embedded(DisplayNameMode::Codename)
            .expect("load embedded planets.2da.tsv");
        let worlds = cook_all_tier2_worlds().expect("cook all 12 tier2 worlds");
        assert_eq!(worlds.len(), 12);

        for world in &worlds {
            let record = catalog
                .planet(world.world_id)
                .unwrap_or_else(|| panic!("missing `{}` in planets.2da.tsv", world.world_id));

            // 1. Exact zone count parity with planets.2da.tsv!
            assert_eq!(
                world.area_package.rooms.len(),
                record.zones as usize,
                "world `{}` room count must match planets.2da.tsv zones ({})",
                world.world_id,
                record.zones
            );

            // 2. FmodAreaPackage structural validation + connected .vis BFS!
            world
                .area_package
                .validate()
                .unwrap_or_else(|e| panic!("{} failed validate(): {e}", world.world_id));
            let start_room = &world.area_package.rooms[0].room_id;
            let reachable = world
                .area_package
                .visible_rooms(start_room, world.area_package.rooms.len())
                .expect("room visibility BFS");
            assert_eq!(
                reachable.len(),
                world.area_package.rooms.len(),
                "world `{}` has unreachable rooms: BFS reached {}/{}",
                world.world_id,
                reachable.len(),
                world.area_package.rooms.len()
            );

            // 3. Contiguous walkable WalkmeshTriangles across EVERY room & EVERY .vis link!
            let by_id: BTreeMap<&str, &RoomLayoutEntry> = world
                .area_package
                .rooms
                .iter()
                .map(|r| (r.room_id.as_str(), r))
                .collect();
            for room in &world.area_package.rooms {
                let (surf, y, hit_room) = world
                    .area_package
                    .query_walkmesh(room.position[0], room.position[2])
                    .unwrap_or_else(|| {
                        panic!(
                            "{} room `{}` center ({}, {}) missed walkmesh!",
                            world.world_id, room.room_id, room.position[0], room.position[2]
                        )
                    });
                assert!(
                    surf.is_walkable(),
                    "{} room `{}` surface {surf:?} must be walkable",
                    world.world_id,
                    room.room_id
                );
                assert!(
                    (y - room.position[1]).abs() < 0.15,
                    "{} room `{}` walkmesh height {y} diverged from room Y {} (hit {hit_room})",
                    world.world_id,
                    room.room_id,
                    room.position[1]
                );
            }
            for (src, dsts) in &world.area_package.visibility {
                let a = by_id[src.as_str()].position;
                for dst in dsts {
                    let b = by_id[dst.as_str()].position;
                    for step in 1..16 {
                        let t = step as f32 / 16.0;
                        let sx = a[0] + (b[0] - a[0]) * t;
                        let sz = a[2] + (b[2] - a[2]) * t;
                        let hit = world.area_package.query_walkmesh(sx, sz);
                        assert!(
                            hit.is_some_and(|(surf, _, _)| surf.is_walkable()),
                            "{} corridor `{src} -> {dst}` has walkmesh gap at t={t:.2} ({sx:.1}, {sz:.1})",
                            world.world_id
                        );
                    }
                }
            }

            // 4. SharedGroundField clearance invariant & WorldField wet/dry differentiation!
            assert_eq!(
                world.count_clearance_violations(),
                0,
                "{} has clearance violations!",
                world.world_id
            );
            assert!(
                world.world_field.populated_cell_count() > 500,
                "{} must populate WorldField cells",
                world.world_id
            );
            let wet = world
                .evaluate_surface_at(world.wet_probe_pos)
                .expect("wet probe cell exists");
            let dry = world
                .evaluate_surface_at(world.dry_probe_pos)
                .expect("dry probe cell exists");
            assert!(
                dry.friction_mu > wet.friction_mu + 0.15,
                "{} dry grip ({:.3}) must exceed wet/snow/ash/mud grip ({:.3}) by > 0.15",
                world.world_id,
                dry.friction_mu,
                wet.friction_mu
            );

            // 5. Lossless IrScene .fscn round-trip!
            let fscn = world.ir_scene.to_fscn_string();
            let parsed = IrScene::from_fscn_str(&fscn)
                .unwrap_or_else(|e| panic!("{} .fscn parse failed: {e}", world.world_id));
            assert_eq!(
                parsed, world.ir_scene,
                "lossless .fscn round-trip mismatch for {}",
                world.world_id
            );
        }
    }

    #[test]
    fn orbital_ring_polar_ice_vault_uses_real_powder_snow_response_card() {
        let ring = cook_orbital_ring().expect("cook orbital_ring");
        let snow_coord = ring.world_field.world_to_cell(ring.wet_probe_pos);
        let snow_cell = ring
            .world_field
            .get_cell(snow_coord)
            .expect("polar ice vault snow cell exists");
        assert_eq!(
            snow_cell.response_palette_id(),
            ResponseCardId::PowderSnow.as_u16()
        );
        assert!(snow_cell.temperature_c() < -5.0);
        let eval = ring
            .evaluate_surface_at(ring.wet_probe_pos)
            .expect("evaluate PowderSnow");
        assert!(eval.sinkage_m > 0.12, "PowderSnow should yield deep sinkage");
    }

    #[test]
    fn mutan_foundry_runs_real_factory_network_and_belt_transport_lines() {
        let (net, report) = build_mutan_foundry_factory().expect("build Mutan Foundry factory");
        assert_eq!(net.tick_count, 24);
        assert!((report.satisfaction_ratio - 1.0).abs() < 1e-6);
        assert!(!report.is_brownout);
        assert_eq!(net.belt_lines.len(), 2);
        let main_bus = &net.belt_lines["main_chassis_bus"];
        assert_eq!(main_bus.total_slots(), 256);
        assert!(!main_bus.is_empty());
        let dispatched = net
            .machine("droid_dispatch_vault")
            .expect("dispatch storage")
            .output_count("chime_buddy_unit");
        assert!(
            dispatched >= 1,
            "Mutan Foundry must produce >= 1 chime_buddy_unit across 24 ticks, got {dispatched}"
        );

        let world = cook_mutan_foundry().expect("cook mutan_foundry");
        let factory_node = world
            .ir_scene
            .nodes
            .values()
            .find(|n| n.name == "MutanFoundryFactoryNetwork")
            .expect("IrScene must embed MutanFoundryFactoryNetwork telemetry node");
        assert_eq!(
            factory_node.properties.get("belt_transport_line_count"),
            Some(&IrValue::I64(2))
        );
    }

    #[test]
    fn scenes_plus_procedural_worlds_plus_tier2_cover_all_17_of_17_planets() {
        let catalog = GalaxyCatalog::load_embedded(DisplayNameMode::Codename)
            .expect("load planets.2da.tsv");
        assert_eq!(catalog.planets.len(), 17);

        let mut covered: BTreeSet<String> = BTreeSet::new();

        // 1. Vertical slice scenes in scenes.rs
        for z in build_all_vertical_slice_zones() {
            match z.id {
                "station_zero" => {
                    covered.insert("station_zero".into());
                }
                "earth_coastal_pier" => {
                    covered.insert("earth".into());
                }
                "waldaria_sasquatch_canopy" => {
                    covered.insert("waldaria".into());
                }
                _ => {}
            }
        }

        // 2. Flagship procedural worlds in procedural_worlds.rs
        for w in cook_all_flagship_worlds().expect("cook flagship worlds") {
            match w.world_id {
                "ahto_pacific_arcology" => {
                    covered.insert("ahto_pacific".into());
                }
                "helios_dust_canyons" => {
                    covered.insert("helios_dust".into());
                }
                "sanno_falls_valley" => {
                    covered.insert("earth".into());
                }
                "waldaria_river_gorge" => {
                    covered.insert("waldaria".into());
                }
                _ => {}
            }
        }

        // 3. All 12 Tier-2/3/4 worlds in galaxy_worlds_tier2.rs
        for w in cook_all_tier2_worlds().expect("cook all 12 tier2 worlds") {
            assert!(
                covered.insert(w.world_id.to_string()),
                "duplicate planet cooker for `{}`",
                w.world_id
            );
        }

        let expected: BTreeSet<String> = catalog.planets.iter().map(|p| p.id.clone()).collect();
        assert_eq!(
            covered, expected,
            "scenes.rs + procedural_worlds.rs + galaxy_worlds_tier2.rs must cover 17/17 planets in planets.2da.tsv"
        );

        // Also confirm the canonical 17/17 scene registry matches every planet ID exactly.
        let registry_ids: BTreeSet<String> = all_17_galaxy_planet_scenes()
            .into_iter()
            .map(|e| e.planet_id.to_string())
            .collect();
        assert_eq!(registry_ids, expected);
    }
}
