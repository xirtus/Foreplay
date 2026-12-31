// SPDX-License-Identifier: MPL-2.0
//! Phase-2 Vertical Slice 3D Area Modules (`FmodAreaPackage` -> canonical `foreplay_ir::IrScene` / `.fscn`)
//! and `project.foreplay` generator for **The Vibe (Project Starlight — KOTOR 3)**.
//!
//! All four playable vertical-slice zones share a single source of truth:
//! 1. `station_zero` — *Peragus*-style derelict carrier opener (Cryo-Bay, Chime-01 vent route,
//!    Reactor Deck, Airlock Corridor, Hangar Bay, ICE terminal).
//! 2. `platinum_dove` — *Ebon Hawk*-faithful walkable 12-room home starship built via
//!    [`crate::platinum_dove_interior`] (`main_hold` octagonal sunken Vibe-Map pit,
//!    `bow_security_corridor`, `cockpit_bridge`, `boarding_airlock`, `roof_turret_pods`,
//!    `engine_hyperdrive_room`, `port_corridor`, `medical_bay`, `port_dormitory`,
//!    `starboard_corridor`, `starboard_lounge_workbench`, `cargo_hold`) plus `foreplay-polyamour`
//!    procedural interior architecture.
//! 3. `earth_coastal_pier` — Santa Monica Bay **Neptune** ocean pier (Preview Stage, Pilings,
//!    Jib Crane, Harmonic Cymatics buoys, Voltekka Steam Flash corridor, Evacuation Lane).
//! 4. `waldaria_sasquatch_canopy` — Giant **Flora** canopy walkways, Bramble's Sasquatch village &
//!    signal drums, **ProceduralRiverGenerator** waterfall lip & plunge pool, Slaver Log-Jam dam-break trigger.

use std::collections::BTreeMap;

use foreplay_ir::{InputBinding, InputMapIr, IrNode, IrScene, IrValue, NodeId, ProjectSettingsIr};
use foreplay_rpg::kotor_modules::{
    AreaPlacement, AreaPlacementKind, FmodAreaPackage, KotorModuleError, RoomLayoutEntry,
    WalkmeshSurfaceKind, WalkmeshTriangle,
};

/// Canonical vertical-slice scene entry pairing a validated [`FmodAreaPackage`] with its
/// output filename inside `scenes/`.
#[derive(Clone, Debug, PartialEq)]
pub struct VerticalSliceZone {
    pub id: &'static str,
    pub scene_rel_path: &'static str,
    pub package: FmodAreaPackage,
}

/// Builds all 4 Phase-2 vertical-slice zones in deterministic canonical order.
pub fn build_all_vertical_slice_zones() -> Vec<VerticalSliceZone> {
    vec![
        VerticalSliceZone {
            id: "station_zero",
            scene_rel_path: "scenes/station_zero.fscn",
            package: build_station_zero(),
        },
        VerticalSliceZone {
            id: "platinum_dove",
            scene_rel_path: "scenes/platinum_dove.fscn",
            package: build_platinum_dove(),
        },
        VerticalSliceZone {
            id: "earth_coastal_pier",
            scene_rel_path: "scenes/earth_coastal_pier.fscn",
            package: build_earth_coastal_pier(),
        },
        VerticalSliceZone {
            id: "waldaria_sasquatch_canopy",
            scene_rel_path: "scenes/waldaria_sasquatch_canopy.fscn",
            package: build_waldaria_sasquatch_canopy(),
        },
    ]
}

// ============================================================================
// Geometry / Placement Helpers
// ============================================================================

/// Appends two non-degenerate walkmesh triangles covering `[x0..=x1] x [z0..=z1]` with linear
/// elevation interpolation from `y_z0` (along `z = z0`) to `y_z1` (along `z = z1`).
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

// ============================================================================
// 1. Station Zero (Peragus Derelict Carrier Opener)
// ============================================================================

/// Builds the **Station Zero** derelict carrier opener area package.
pub fn build_station_zero() -> FmodAreaPackage {
    let rooms = vec![
        RoomLayoutEntry {
            room_id: "cryo_bay".into(),
            kit_asset: "res://assets/kits/station_zero/cryo_bay.kit.json".into(),
            position: [0.0, 0.0, 0.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [10.0, 4.0, 10.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "chime_vent_duct".into(),
            kit_asset: "res://assets/kits/station_zero/service_vent.kit.json".into(),
            position: [14.0, 1.5, -12.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [4.0, 1.5, 12.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "reactor_deck".into(),
            kit_asset: "res://assets/kits/station_zero/reactor_deck.kit.json".into(),
            position: [0.0, 0.0, -24.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [12.0, 6.0, 12.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "airlock_corridor".into(),
            kit_asset: "res://assets/kits/station_zero/airlock_corridor.kit.json".into(),
            position: [0.0, 2.4, -44.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [6.0, 3.5, 8.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "hangar_bay".into(),
            kit_asset: "res://assets/kits/station_zero/hangar_bay.kit.json".into(),
            position: [0.0, 2.4, -68.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [18.0, 9.0, 16.0],
            planar_reflection: true,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "cryo_bay", "chime_vent_duct");
    link_rooms(&mut visibility, "cryo_bay", "reactor_deck");
    link_rooms(&mut visibility, "chime_vent_duct", "reactor_deck");
    link_rooms(&mut visibility, "reactor_deck", "airlock_corridor");
    link_rooms(&mut visibility, "airlock_corridor", "hangar_bay");

    let mut walkmesh = Vec::new();
    // Cryo-Bay polished deck (y = 0.0)
    flat_room_walkmesh(
        &mut walkmesh,
        "cryo_bay",
        [0.0, 0.0, 0.0],
        10.0,
        10.0,
        WalkmeshSurfaceKind::Metal,
    );
    // Chime-01 overhead maintenance vent bypass (y = 1.5)
    flat_room_walkmesh(
        &mut walkmesh,
        "chime_vent_duct",
        [14.0, 1.5, -12.0],
        4.0,
        12.0,
        WalkmeshSurfaceKind::Metal,
    );
    // Reactor Deck: main sloped catwalk climbing y=0.0 at z=-12 to y=2.4 at z=-36
    push_walkmesh_quad(
        &mut walkmesh,
        "reactor_deck",
        -8.0,
        8.0,
        -36.0,
        -12.0,
        2.4,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );
    // Reactor Deck side coolant hazard trench (x in -12..-8)
    flat_room_walkmesh(
        &mut walkmesh,
        "reactor_deck",
        [-10.0, -0.4, -24.0],
        2.0,
        12.0,
        WalkmeshSurfaceKind::Hazard,
    );
    // Airlock Corridor pressurized floor (y = 2.4)
    flat_room_walkmesh(
        &mut walkmesh,
        "airlock_corridor",
        [0.0, 2.4, -44.0],
        6.0,
        8.0,
        WalkmeshSurfaceKind::Metal,
    );
    // Hangar Bay docking apron (y = 2.4)
    flat_room_walkmesh(
        &mut walkmesh,
        "hangar_bay",
        [0.0, 2.4, -68.0],
        18.0,
        16.0,
        WalkmeshSurfaceKind::Metal,
    );

    let mut door_cryo = make_placement(
        "door_cryo_bulkhead",
        "cryo_bay",
        AreaPlacementKind::Door,
        "door_cryo_bulkhead",
        Some("res://assets/kits/station_zero/bulkhead_door.kit.json"),
        [0.0, 0.0, -9.8],
        0.0,
        &["door", "locked_bulkhead"],
    );
    door_cryo.locked = true;
    door_cryo.security_dc = 14;

    let mut ice_term = make_placement(
        "term_station_ice",
        "reactor_deck",
        AreaPlacementKind::IceTerminal,
        "term_station_ice",
        Some("res://assets/kits/station_zero/ice_terminal.kit.json"),
        [6.0, 1.2, -24.0],
        -90.0,
        &["ice_terminal", "interactive"],
    );
    ice_term.locked = true;
    ice_term.security_dc = 12;
    ice_term
        .script_hooks
        .insert("on_use".into(), "station_zero_ice_grid".into());

    let mut door_airlock = make_placement(
        "door_airlock_seal",
        "airlock_corridor",
        AreaPlacementKind::Door,
        "door_airlock_seal",
        Some("res://assets/kits/station_zero/airlock_door.kit.json"),
        [0.0, 2.4, -51.5],
        0.0,
        &["door", "airlock"],
    );
    door_airlock.locked = true;
    door_airlock.security_dc = 15;

    let mut trans_dove = make_placement(
        "trans_board_platinum_dove",
        "hangar_bay",
        AreaPlacementKind::ModuleTransition,
        "ship_home",
        Some("res://assets/kits/platinum_dove/boarding_ramp.kit.json"),
        [0.0, 2.4, -76.0],
        0.0,
        &["module_transition", "ship_boarding"],
    );
    trans_dove.target_module = Some("platinum_dove".into());
    trans_dove.target_waypoint = Some("wp_dove_boarding_ramp".into());

    let placements = vec![
        make_placement(
            "wp_cryo_bay_wake",
            "cryo_bay",
            AreaPlacementKind::Waypoint,
            "wp_cryo_bay_wake",
            None,
            [0.0, 0.0, 4.0],
            180.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_opener",
            "cryo_bay",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [0.0, 0.0, 3.0],
            180.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "bot_chime01_vent",
            "chime_vent_duct",
            AreaPlacementKind::CuteBot,
            "bot_mutan",
            Some("res://assets/personas/chime01.bot.json"),
            [14.0, 1.5, -6.0],
            180.0,
            &["companion", "hover_drone", "vent_route"],
        ),
        door_cryo,
        ice_term,
        make_placement(
            "enemy_mining_sentinel_01",
            "reactor_deck",
            AreaPlacementKind::Npc,
            "enemy_mining_sentinel",
            Some("res://assets/enemies/mining_sentinel.mesh.json"),
            [-2.5, 1.2, -26.0],
            0.0,
            &["enemies", "gas_combatant", "ztarget_target"],
        ),
        make_placement(
            "loot_star_blade_case",
            "reactor_deck",
            AreaPlacementKind::LootContainer,
            "saber",
            Some("res://assets/weapons/twin-blades-of-the-moon.mesh.json"),
            [5.5, 0.8, -19.0],
            -45.0,
            &["loot", "quest_item"],
        ),
        door_airlock,
        make_placement(
            "trig_airlock_vent_override",
            "airlock_corridor",
            AreaPlacementKind::Trigger,
            "trig_airlock_vent_override",
            None,
            [0.0, 2.4, -44.0],
            0.0,
            &["trigger", "vent_override"],
        ),
        trans_dove,
        make_placement(
            "cam_station_zero_opener",
            "cryo_bay",
            AreaPlacementKind::CameraAnchor,
            "cam_station_zero_opener",
            None,
            [0.0, 2.6, 8.5],
            180.0,
            &["camera_anchor"],
        ),
    ];

    FmodAreaPackage {
        module_id: "station_zero".into(),
        display_name_id: "planet_station_zero".into(),
        sky_preset: "orbital_derelict_void".into(),
        music_stem_manifest: "res://assets/audio/stems/station_zero_derelict.stems.json".into(),
        default_spawn_waypoint: "wp_cryo_bay_wake".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    }
}

// ============================================================================
// 2. The Platinum Dove (Walkable 12-Room Ebon Hawk Home Starship)
// ============================================================================

/// Rewrites legacy un-prefixed `res://...` paths (such as those emitted by read-only interior
/// builders) into canonical on-disk `res://assets/...` VFS paths.
#[must_use]
pub fn canonicalize_starlight_res_path(path: &str) -> String {
    if path.starts_with("res://assets/") || path.starts_with("res://scenes/") {
        return path.to_string();
    }
    match path {
        "res://characters/bramble_sasquatch.glb" => {
            return "res://assets/characters/bramble_sasquatch.glb".to_string();
        }
        "res://enemies/dobrai_boss.glb" => {
            return "res://assets/characters/dobrai_boss_ue5.glb".to_string();
        }
        "res://characters/jem_stage.glb" => {
            return "res://assets/personas/jem.persona.json".to_string();
        }
        "res://characters/cassidy_stage.glb" => {
            return "res://assets/personas/cassidy.persona.json".to_string();
        }
        "res://characters/nadia_stage.glb" => {
            return "res://assets/personas/nadia.persona.json".to_string();
        }
        "res://characters/tessa_stage.glb" => {
            return "res://assets/personas/tessa.persona.json".to_string();
        }
        "res://characters/pizzazz.glb" | "res://characters/pizzazz_rival.glb" => {
            return "res://assets/personas/vesper.persona.json".to_string();
        }
        "res://characters/rio_guardian.glb" => {
            return "res://assets/personas/rio.persona.json".to_string();
        }
        "res://characters/chime01.glb" | "res://characters/mutan_bot.glb" => {
            return "res://assets/personas/chime01.bot.json".to_string();
        }
        "res://characters/static9_droid.glb" => {
            return "res://assets/personas/static9.bot.json".to_string();
        }
        "res://characters/pegas_mech.glb" => {
            return "res://assets/personas/pegas.mech.json".to_string();
        }
        "res://characters/synergy_holo.glb" | "res://characters/synergy_avatar.glb" => {
            return "res://assets/personas/synergy.persona.json".to_string();
        }
        "res://characters/citadel_sovereign.glb" => {
            return "res://assets/personas/citadel_sovereign.persona.json".to_string();
        }
        "res://characters/tuner_archivist.glb" => {
            return "res://assets/personas/tuner_archivist.persona.json".to_string();
        }
        "res://characters/tekkajem_armor.glb" => {
            return "res://assets/personas/tekkajem_armor.persona.json".to_string();
        }
        _ => {}
    }
    if let Some(rest) = path.strip_prefix("res://audio/stems/") {
        return format!("res://assets/audio/stems/{rest}");
    }
    if let Some(rest) = path.strip_prefix("res://dialogue/") {
        return format!("res://assets/dialogue/{rest}");
    }
    if let Some(rest) = path
        .strip_prefix("res://kits/")
        .and_then(|s| s.strip_suffix(".glb"))
    {
        return format!("res://assets/kits/{rest}.kit.json");
    }
    for prefix in ["enemies", "props", "vehicles", "weapons"] {
        let full_prefix = format!("res://{prefix}/");
        if let Some(rest) = path
            .strip_prefix(&full_prefix)
            .and_then(|s| s.strip_suffix(".glb"))
        {
            return format!("res://assets/{prefix}/{rest}.mesh.json");
        }
    }
    path.to_string()
}

/// Canonicalizes every `res://` path inside an [`FmodAreaPackage`] (music stem manifest, room kits,
/// placement asset paths, and dialogue references).
pub fn canonicalize_area_package_res_paths(pkg: &mut FmodAreaPackage) {
    pkg.music_stem_manifest = canonicalize_starlight_res_path(&pkg.music_stem_manifest);
    for room in &mut pkg.rooms {
        room.kit_asset = canonicalize_starlight_res_path(&room.kit_asset);
    }
    for pl in &mut pkg.placements {
        if let Some(ref mut asset) = pl.asset_res_path {
            *asset = canonicalize_starlight_res_path(asset);
        }
        if let Some(ref mut dlg) = pl.dialogue_ref {
            *dlg = canonicalize_starlight_res_path(dlg);
        }
    }
}

/// Builds **The Platinum Dove** walkable 12-room Ebon-Hawk-faithful home starship area package
/// by delegating to [`crate::platinum_dove_interior::build_platinum_dove_ebon_hawk_package`] and
/// canonicalizing every `res://` reference onto on-disk `res://assets/...` assets.
pub fn build_platinum_dove() -> FmodAreaPackage {
    let mut pkg = crate::platinum_dove_interior::build_platinum_dove_ebon_hawk_package();
    canonicalize_area_package_res_paths(&mut pkg);
    pkg
}

// ============================================================================
// 3. Earth Coastal Pier (Santa Monica Bay Neptune Ocean Pier)
// ============================================================================

/// Builds the **Earth Coastal Pier** (Santa Monica Bay Neptune ocean vertical slice) area package.
pub fn build_earth_coastal_pier() -> FmodAreaPackage {
    let rooms = vec![
        RoomLayoutEntry {
            room_id: "evacuation_lane".into(),
            kit_asset: "res://assets/kits/earth_pier/evacuation_lane.kit.json".into(),
            position: [0.0, 3.2, 34.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [12.0, 4.0, 12.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "pier_pilings_deck".into(),
            kit_asset: "res://assets/kits/earth_pier/pier_pilings.kit.json".into(),
            position: [0.0, 2.8, 10.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [10.0, 4.0, 12.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "preview_stage".into(),
            kit_asset: "res://assets/kits/earth_pier/preview_stage.kit.json".into(),
            position: [0.0, 3.0, -14.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [12.0, 5.0, 12.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "jib_crane_berth".into(),
            kit_asset: "res://assets/kits/earth_pier/jib_crane_berth.kit.json".into(),
            position: [19.0, 4.2, -14.0],
            rotation_yaw_deg: -90.0,
            bounds_half_extents: [7.0, 6.0, 10.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "cymatic_buoy_basin".into(),
            kit_asset: "res://assets/kits/earth_pier/cymatic_buoy_basin.kit.json".into(),
            position: [-24.0, 0.2, -14.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [12.0, 3.0, 16.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "voltekka_steam_corridor".into(),
            kit_asset: "res://assets/kits/earth_pier/voltekka_breakwater.kit.json".into(),
            position: [0.0, 2.8, -38.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [10.0, 4.5, 12.0],
            planar_reflection: true,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "evacuation_lane", "pier_pilings_deck");
    link_rooms(&mut visibility, "pier_pilings_deck", "preview_stage");
    link_rooms(&mut visibility, "pier_pilings_deck", "cymatic_buoy_basin");
    link_rooms(&mut visibility, "preview_stage", "jib_crane_berth");
    link_rooms(&mut visibility, "preview_stage", "cymatic_buoy_basin");
    link_rooms(&mut visibility, "preview_stage", "voltekka_steam_corridor");
    link_rooms(&mut visibility, "jib_crane_berth", "voltekka_steam_corridor");
    link_rooms(
        &mut visibility,
        "cymatic_buoy_basin",
        "voltekka_steam_corridor",
    );

    let mut walkmesh = Vec::new();
    // Evacuation Lane sloped boardwalk descending from y=3.6 at z=46 to y=2.8 at z=22
    push_walkmesh_quad(
        &mut walkmesh,
        "evacuation_lane",
        -12.0,
        12.0,
        22.0,
        46.0,
        2.8,
        3.6,
        WalkmeshSurfaceKind::Wood,
    );
    // Pier Pilings weathered timber deck (y = 2.8)
    flat_room_walkmesh(
        &mut walkmesh,
        "pier_pilings_deck",
        [0.0, 2.8, 10.0],
        10.0,
        12.0,
        WalkmeshSurfaceKind::Wood,
    );
    // Preview Stage illuminated concert floor (y = 3.0)
    flat_room_walkmesh(
        &mut walkmesh,
        "preview_stage",
        [0.0, 3.0, -14.0],
        12.0,
        12.0,
        WalkmeshSurfaceKind::NeonGlass,
    );
    // Elevated Jib Crane steel berth (y = 4.2)
    flat_room_walkmesh(
        &mut walkmesh,
        "jib_crane_berth",
        [19.0, 4.2, -14.0],
        7.0,
        10.0,
        WalkmeshSurfaceKind::Metal,
    );
    // Harmonic Cymatics ocean surf basin (y = 0.2, Water)
    flat_room_walkmesh(
        &mut walkmesh,
        "cymatic_buoy_basin",
        [-24.0, 0.2, -14.0],
        12.0,
        16.0,
        WalkmeshSurfaceKind::Water,
    );
    // Voltekka Steam Flash breakwater corridor (y = 2.8)
    flat_room_walkmesh(
        &mut walkmesh,
        "voltekka_steam_corridor",
        [0.0, 2.8, -38.0],
        10.0,
        12.0,
        WalkmeshSurfaceKind::Metal,
    );

    let mut cymatic_north = make_placement(
        "trig_cymatic_buoy_north",
        "cymatic_buoy_basin",
        AreaPlacementKind::Trigger,
        "trig_cymatic_buoy_north",
        Some("res://assets/kits/earth_pier/harmonic_buoy.kit.json"),
        [-22.0, 0.4, -22.0],
        0.0,
        &["cymatics", "neptune_event", "interactive"],
    );
    cymatic_north
        .script_hooks
        .insert("on_enter".into(), "emit_cymatic_calming_pulse".into());

    let mut cymatic_south = make_placement(
        "trig_cymatic_buoy_south",
        "cymatic_buoy_basin",
        AreaPlacementKind::Trigger,
        "trig_cymatic_buoy_south",
        Some("res://assets/kits/earth_pier/harmonic_buoy.kit.json"),
        [-22.0, 0.4, -6.0],
        0.0,
        &["cymatics", "neptune_event", "interactive"],
    );
    cymatic_south
        .script_hooks
        .insert("on_enter".into(), "emit_cymatic_calming_pulse".into());

    let mut steam_flash = make_placement(
        "trig_voltekka_steam_flash",
        "voltekka_steam_corridor",
        AreaPlacementKind::Trigger,
        "trig_voltekka_steam_flash",
        None,
        [0.0, 2.8, -36.0],
        0.0,
        &["voltekka", "steam_wall", "neptune_event"],
    );
    steam_flash
        .script_hooks
        .insert("on_trigger".into(), "trigger_voltekka_steam_flash".into());

    let mut return_dove = make_placement(
        "trans_return_dove_pier",
        "evacuation_lane",
        AreaPlacementKind::ModuleTransition,
        "ship_home",
        Some("res://assets/kits/platinum_dove/shuttle_beacon.kit.json"),
        [0.0, 3.5, 43.0],
        180.0,
        &["module_transition", "ship_return"],
    );
    return_dove.target_module = Some("platinum_dove".into());
    return_dove.target_waypoint = Some("wp_dove_boarding_ramp".into());

    let placements = vec![
        make_placement(
            "wp_pier_landfall",
            "evacuation_lane",
            AreaPlacementKind::Waypoint,
            "wp_pier_landfall",
            None,
            [0.0, 3.4, 38.0],
            180.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_pier_hero",
            "preview_stage",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [0.0, 3.0, -10.0],
            180.0,
            &["players", "hero", "gas_combatant"],
        ),
        make_placement(
            "npc_rio_evac_warden",
            "evacuation_lane",
            AreaPlacementKind::Npc,
            "knight_rio",
            Some("res://assets/personas/rio.persona.json"),
            [-4.0, 3.2, 32.0],
            165.0,
            &["companion", "allies", "npc"],
        ),
        make_placement(
            "enemy_pizzazz_rival",
            "voltekka_steam_corridor",
            AreaPlacementKind::Npc,
            "rival_pizzazz",
            Some("res://assets/personas/vesper.persona.json"),
            [0.0, 2.8, -42.0],
            0.0,
            &["boss", "enemies", "gas_combatant", "ztarget_target"],
        ),
        make_placement(
            "placeable_jib_crane",
            "jib_crane_berth",
            AreaPlacementKind::Placeable,
            "placeable_jib_crane",
            Some("res://assets/kits/earth_pier/jib_crane.kit.json"),
            [19.5, 4.2, -14.0],
            -90.0,
            &["crane", "destructible", "interactive"],
        ),
        cymatic_north,
        cymatic_south,
        steam_flash,
        make_placement(
            "trig_evacuation_checkpoint",
            "evacuation_lane",
            AreaPlacementKind::Trigger,
            "trig_evacuation_checkpoint",
            None,
            [0.0, 3.2, 30.0],
            0.0,
            &["evacuation", "quest_objective"],
        ),
        return_dove,
        make_placement(
            "cam_coastal_pier_stage",
            "preview_stage",
            AreaPlacementKind::CameraAnchor,
            "cam_coastal_pier_stage",
            None,
            [0.0, 6.2, 2.0],
            180.0,
            &["camera_anchor"],
        ),
    ];

    FmodAreaPackage {
        module_id: "earth_coastal_pier".into(),
        display_name_id: "planet_earth".into(),
        sky_preset: "santa_monica_golden_hour".into(),
        music_stem_manifest: "res://assets/audio/stems/earth_coastal_pier_encore.stems.json".into(),
        default_spawn_waypoint: "wp_pier_landfall".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    }
}

// ============================================================================
// 4. Waldaria Sasquatch Canopy (Flora Walkways + ProceduralRiverGenerator)
// ============================================================================

/// Builds the **Waldaria Sasquatch Canopy** area package with giant Flora walkways,
/// Bramble's village & signal drums, waterfall lip & plunge pool, and Slaver Log-Jam trigger.
pub fn build_waldaria_sasquatch_canopy() -> FmodAreaPackage {
    let rooms = vec![
        RoomLayoutEntry {
            room_id: "canopy_landing_walkway".into(),
            kit_asset: "res://assets/kits/waldaria/flora_canopy_walkway.kit.json".into(),
            position: [0.0, 18.0, 26.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [12.0, 5.0, 10.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "bramble_village_deck".into(),
            kit_asset: "res://assets/kits/waldaria/sasquatch_village_deck.kit.json".into(),
            position: [0.0, 18.0, 0.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [14.0, 6.0, 14.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "signal_drum_bough".into(),
            kit_asset: "res://assets/kits/waldaria/signal_drum_bough.kit.json".into(),
            position: [-24.0, 20.5, -4.0],
            rotation_yaw_deg: 90.0,
            bounds_half_extents: [8.0, 5.0, 8.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "waterfall_lip_dam".into(),
            kit_asset: "res://assets/kits/waldaria/waterfall_lip_dam.kit.json".into(),
            position: [26.0, 14.0, -14.0],
            rotation_yaw_deg: -90.0,
            bounds_half_extents: [10.0, 5.0, 12.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "plunge_pool_gorge".into(),
            kit_asset: "res://assets/kits/waldaria/plunge_pool_gorge.kit.json".into(),
            position: [26.0, 2.0, -44.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [14.0, 6.0, 14.0],
            planar_reflection: true,
        },
    ];

    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "canopy_landing_walkway", "bramble_village_deck");
    link_rooms(&mut visibility, "bramble_village_deck", "signal_drum_bough");
    link_rooms(&mut visibility, "bramble_village_deck", "waterfall_lip_dam");
    link_rooms(&mut visibility, "waterfall_lip_dam", "plunge_pool_gorge");

    let mut walkmesh = Vec::new();
    // Giant Flora canopy bough walkway (y = 18.0)
    flat_room_walkmesh(
        &mut walkmesh,
        "canopy_landing_walkway",
        [0.0, 18.0, 26.0],
        12.0,
        10.0,
        WalkmeshSurfaceKind::Wood,
    );
    // Bramble's Sasquatch village deck (y = 18.0)
    flat_room_walkmesh(
        &mut walkmesh,
        "bramble_village_deck",
        [0.0, 18.0, 0.0],
        14.0,
        14.0,
        WalkmeshSurfaceKind::Wood,
    );
    // Signal drum overlook bough (y = 20.5)
    flat_room_walkmesh(
        &mut walkmesh,
        "signal_drum_bough",
        [-24.0, 20.5, -4.0],
        8.0,
        8.0,
        WalkmeshSurfaceKind::Wood,
    );
    // Waterfall lip sloped river terrace descending from y=16.0 at z=-2 to y=12.0 at z=-26
    push_walkmesh_quad(
        &mut walkmesh,
        "waterfall_lip_dam",
        16.0,
        36.0,
        -26.0,
        -2.0,
        12.0,
        16.0,
        WalkmeshSurfaceKind::Water,
    );
    // Plunge pool gorge floor (y = 2.0, Water basin + walkable shoreline)
    flat_room_walkmesh(
        &mut walkmesh,
        "plunge_pool_gorge",
        [26.0, 2.0, -44.0],
        14.0,
        14.0,
        WalkmeshSurfaceKind::Water,
    );

    let mut bramble_chief = make_placement(
        "npc_bramble_chief",
        "bramble_village_deck",
        AreaPlacementKind::Npc,
        "sasquatch_ally",
        Some("res://assets/characters/bramble_sasquatch.glb"),
        [0.0, 18.0, -3.0],
        0.0,
        &["companion", "sasquatch", "npc"],
    );
    bramble_chief.dialogue_ref = Some("res://assets/dialogue/waldaria_bramble.dlg.json".into());

    let mut dam_trigger = make_placement(
        "trig_slaver_log_jam_dam",
        "waterfall_lip_dam",
        AreaPlacementKind::Trigger,
        "trig_slaver_log_jam_dam",
        Some("res://assets/kits/waldaria/slaver_log_jam.kit.json"),
        [26.0, 13.5, -18.0],
        0.0,
        &["dam_break", "river_surge", "quest_objective"],
    );
    dam_trigger
        .script_hooks
        .insert("on_trigger".into(), "break_waldaria_log_jam".into());

    let mut return_dove = make_placement(
        "trans_return_dove_waldaria",
        "canopy_landing_walkway",
        AreaPlacementKind::ModuleTransition,
        "ship_home",
        Some("res://assets/kits/platinum_dove/canopy_landing_pad.kit.json"),
        [0.0, 18.0, 33.0],
        180.0,
        &["module_transition", "ship_return"],
    );
    return_dove.target_module = Some("platinum_dove".into());
    return_dove.target_waypoint = Some("wp_dove_boarding_ramp".into());

    let placements = vec![
        make_placement(
            "wp_canopy_landing_pad",
            "canopy_landing_walkway",
            AreaPlacementKind::Waypoint,
            "wp_canopy_landing_pad",
            None,
            [0.0, 18.0, 30.0],
            180.0,
            &["spawn"],
        ),
        make_placement(
            "npc_jem_canopy_hero",
            "canopy_landing_walkway",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [0.0, 18.0, 26.0],
            180.0,
            &["players", "hero", "gas_combatant"],
        ),
        bramble_chief,
        make_placement(
            "placeable_signal_drums",
            "signal_drum_bough",
            AreaPlacementKind::Placeable,
            "placeable_signal_drums",
            Some("res://assets/kits/waldaria/sasquatch_signal_drums.kit.json"),
            [-25.0, 20.5, -4.0],
            90.0,
            &["signal_drums", "repair_check", "interactive"],
        ),
        make_placement(
            "enemy_slaver_logger_01",
            "waterfall_lip_dam",
            AreaPlacementKind::Npc,
            "enemy_slaver_logger",
            Some("res://assets/enemies/slaver_logger_bot.mesh.json"),
            [24.0, 14.0, -14.0],
            -90.0,
            &["enemies", "gas_combatant", "ztarget_target"],
        ),
        dam_trigger,
        make_placement(
            "loot_echo_relay_plunge",
            "plunge_pool_gorge",
            AreaPlacementKind::LootContainer,
            "holocron",
            Some("res://assets/props/echo_relay_beacon.mesh.json"),
            [26.0, 2.0, -46.0],
            0.0,
            &["echo_relay", "quest_item"],
        ),
        return_dove,
        make_placement(
            "cam_waldaria_canopy",
            "bramble_village_deck",
            AreaPlacementKind::CameraAnchor,
            "cam_waldaria_canopy",
            None,
            [0.0, 21.8, 12.0],
            180.0,
            &["camera_anchor"],
        ),
    ];

    FmodAreaPackage {
        module_id: "waldaria_sasquatch_canopy".into(),
        display_name_id: "planet_waldaria".into(),
        sky_preset: "waldaria_emerald_mist".into(),
        music_stem_manifest: "res://assets/audio/stems/waldaria_canopy_drums.stems.json".into(),
        default_spawn_waypoint: "wp_canopy_landing_pad".into(),
        combat_allowed: true,
        rooms,
        visibility,
        walkmesh,
        placements,
    }
}

// ============================================================================
// Canonical IrScene Export + Foreplay Runtime Subsystem Hydration Enrichment
// ============================================================================

fn next_node_id(scene: &IrScene) -> NodeId {
    let max_idx = scene.nodes.keys().map(|id| id.index).max().unwrap_or(1);
    NodeId::new(max_idx + 1, 1).expect("node index generation is non-zero")
}

/// Validates `pkg`, exports its canonical [`IrScene`] via [`FmodAreaPackage::to_ir_scene`],
/// and enriches it with standard Foreplay runtime nodes (`WorldEnvironment`, `StaticBody3D` room
/// collision floors, `OceanWater3D` on Neptune/river zones, `WorldDirector`, `SpringArm3D` +
/// `Camera3D`, lighting, and GAS/Duel hero/enemy attributes) so `foreplay-player --run-fscn-headless`
/// and `foreplay-editor` hydrate real 120 Hz subsystems directly from the `.fscn`.
pub fn export_playable_ir_scene(pkg: &FmodAreaPackage) -> Result<IrScene, KotorModuleError> {
    pkg.validate()?;
    let mut scene = pkg.to_ir_scene();
    let root_id = NodeId::new(1, 1).expect("root node id");

    // 1. Enrich combatant CharacterBody3D nodes exported from placements with GAS + Duel stats.
    let mut hero_node_id: Option<NodeId> = None;
    for (&nid, node) in &mut scene.nodes {
        let is_hero = node.groups.iter().any(|g| g == "hero" || g == "players");
        let is_enemy = node.groups.iter().any(|g| g == "enemies" || g == "boss");
        if is_hero {
            hero_node_id = Some(nid);
            node.properties.insert("gas_health".into(), IrValue::F64(120.0));
            node.properties
                .insert("gas_max_health".into(), IrValue::F64(120.0));
            node.properties.insert("gas_mana".into(), IrValue::F64(100.0));
            node.properties
                .insert("gas_max_mana".into(), IrValue::F64(100.0));
            node.properties
                .insert("gas_stamina".into(), IrValue::F64(100.0));
            node.properties
                .insert("gas_attack_power".into(), IrValue::F64(24.0));
            node.properties
                .insert("gas_defense_power".into(), IrValue::F64(14.0));
            node.properties.insert("move_speed".into(), IrValue::F64(6.5));
            node.properties
                .insert("posture_max".into(), IrValue::F64(100.0));
            node.properties
                .insert("combat_stance".into(), IrValue::String("Operator".into()));
            node.properties.insert(
                "gas_abilities".into(),
                IrValue::Array(vec![
                    IrValue::String("ga_star_blade_combo".into()),
                    IrValue::String("ga_good_vibe_cymatic_pulse".into()),
                    IrValue::String("ga_voltekka_encore_burst".into()),
                    IrValue::String("ga_roll_evade".into()),
                ]),
            );
            node.properties.insert(
                "gas_tags".into(),
                IrValue::Array(vec![
                    IrValue::String("Faction.Starlight".into()),
                    IrValue::String("Vibe.Good".into()),
                ]),
            );
        } else if is_enemy {
            let is_boss = node.groups.iter().any(|g| g == "boss");
            let hp = if is_boss { 950.0 } else { 110.0 };
            let posture = if is_boss { 200.0 } else { 85.0 };
            node.properties.insert("gas_health".into(), IrValue::F64(hp));
            node.properties
                .insert("gas_max_health".into(), IrValue::F64(hp));
            node.properties
                .insert("gas_attack_power".into(), IrValue::F64(if is_boss { 26.0 } else { 12.0 }));
            node.properties
                .insert("gas_defense_power".into(), IrValue::F64(if is_boss { 14.0 } else { 8.0 }));
            node.properties
                .insert("posture_max".into(), IrValue::F64(posture));
            node.properties.insert(
                "ai_tier".into(),
                IrValue::String("Tier0FullActive".into()),
            );
        }
    }

    // 2. Add static cuboid physics floors matching each room's deck footprint for PhysicsWorldState.
    for room in &pkg.rooms {
        let floor_id = next_node_id(&scene);
        let mut props = BTreeMap::new();
        props.insert(
            "position".into(),
            IrValue::Vec3([room.position[0], room.position[1] - 0.25, room.position[2]]),
        );
        props.insert(
            "size".into(),
            IrValue::Vec3([
                room.bounds_half_extents[0] * 2.0,
                0.5,
                room.bounds_half_extents[2] * 2.0,
            ]),
        );
        props.insert(
            "room_id".into(),
            IrValue::String(room.room_id.clone()),
        );
        scene.nodes.insert(
            floor_id,
            IrNode {
                id: floor_id,
                name: format!("floor_{}", room.room_id),
                class_name: "StaticBody3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: props,
                groups: vec!["room_floor".into(), "geometry".into()],
            },
        );
    }

    // 3. Add WorldEnvironment (CelestialClock + SkyAtmosphereConfig; noir mist on atmospheric zones).
    let env_id = next_node_id(&scene);
    let mut env_props = BTreeMap::new();
    env_props.insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
    env_props.insert(
        "sky_preset".into(),
        IrValue::String(pkg.sky_preset.clone()),
    );
    let mut env_groups = vec!["environment".into()];
    match pkg.module_id.as_str() {
        "station_zero" => {
            env_props.insert("solar_time_hours".into(), IrValue::F64(23.2));
            env_props.insert("day_of_year".into(), IrValue::F64(14.0));
            env_props.insert("latitude_deg".into(), IrValue::F64(0.0));
            env_props.insert("star_brightness".into(), IrValue::F64(2.6));
            env_props.insert("fog_density".into(), IrValue::F64(0.014));
            env_groups.push("noir".into());
        }
        "platinum_dove" => {
            env_props.insert("solar_time_hours".into(), IrValue::F64(22.5));
            env_props.insert("day_of_year".into(), IrValue::F64(180.0));
            env_props.insert("latitude_deg".into(), IrValue::F64(12.0));
            env_props.insert("star_brightness".into(), IrValue::F64(2.8));
        }
        "earth_coastal_pier" => {
            // Santa Monica Bay golden hour
            env_props.insert("solar_time_hours".into(), IrValue::F64(17.8));
            env_props.insert("day_of_year".into(), IrValue::F64(228.0));
            env_props.insert("latitude_deg".into(), IrValue::F64(34.01));
            env_props.insert("turbidity".into(), IrValue::F64(2.4));
            env_props.insert("fog_density".into(), IrValue::F64(0.006));
            env_props.insert("wetness".into(), IrValue::F64(0.55));
            env_groups.push("noir".into());
        }
        "waldaria_sasquatch_canopy" => {
            // Emerald highland morning mist
            env_props.insert("solar_time_hours".into(), IrValue::F64(9.2));
            env_props.insert("day_of_year".into(), IrValue::F64(142.0));
            env_props.insert("latitude_deg".into(), IrValue::F64(45.5));
            env_props.insert("turbidity".into(), IrValue::F64(3.2));
            env_props.insert("fog_density".into(), IrValue::F64(0.011));
            env_props.insert("wetness".into(), IrValue::F64(0.75));
            env_groups.push("noir".into());
        }
        _ => {
            env_props.insert("solar_time_hours".into(), IrValue::F64(12.0));
        }
    }
    scene.nodes.insert(
        env_id,
        IrNode {
            id: env_id,
            name: format!("env_{}", pkg.module_id),
            class_name: "WorldEnvironment".into(),
            parent: Some(root_id),
            instance_scene: None,
            properties: env_props,
            groups: env_groups,
        },
    );

    // 4. Add Neptune OceanWater3D, ProceduralRiverGenerator / Flora, or Polyamour shell nodes.
    if pkg.module_id == "platinum_dove" {
        let poly_geo = crate::platinum_dove_interior::build_platinum_dove_procedural_geometry();
        let shell_id = next_node_id(&scene);
        let mut shell_props = BTreeMap::new();
        shell_props.insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
        shell_props.insert(
            "procedural_authority".into(),
            IrValue::String("foreplay-polyamour".into()),
        );
        shell_props.insert(
            "exterior_hull_asset".into(),
            IrValue::String(crate::runtime_bridge::PLATINUM_DOVE_EXTERIOR_RES_PATH.into()),
        );
        shell_props.insert(
            "part_count".into(),
            IrValue::I64(poly_geo.report.part_count as i64),
        );
        shell_props.insert(
            "vertex_count".into(),
            IrValue::I64(poly_geo.report.vertex_count as i64),
        );
        shell_props.insert(
            "face_count".into(),
            IrValue::I64(poly_geo.report.face_count as i64),
        );
        shell_props.insert(
            "triangle_count".into(),
            IrValue::I64(poly_geo.report.triangle_count as i64),
        );
        shell_props.insert(
            "is_manifold".into(),
            IrValue::Bool(poly_geo.report.is_manifold),
        );
        shell_props.insert(
            "boundary_edge_count".into(),
            IrValue::I64(poly_geo.report.boundary_edge_count as i64),
        );
        shell_props.insert(
            "sop_dag_nodes_cooked".into(),
            IrValue::I64(poly_geo.report.sop_dag_nodes_cooked as i64),
        );
        shell_props.insert(
            "bounds_min".into(),
            IrValue::Vec3(poly_geo.report.bounds_min),
        );
        shell_props.insert(
            "bounds_max".into(),
            IrValue::Vec3(poly_geo.report.bounds_max),
        );
        scene.nodes.insert(
            shell_id,
            IrNode {
                id: shell_id,
                name: "PlatinumDovePolyamourShell".into(),
                class_name: "Node3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: shell_props,
                groups: vec!["polyamour_shell".into(), "architecture".into()],
            },
        );

        // Wire the real validated 30k-tri exterior hull GLB (`res://assets/ships/platinum_dove_exterior.glb`)
        let dove_ext = crate::runtime_bridge::StarlightCharacterRoster::platinum_dove_exterior();
        let hull_id = next_node_id(&scene);
        let mut hull_props = BTreeMap::new();
        hull_props.insert("position".into(), IrValue::Vec3([0.0, 1.5, 0.0]));
        hull_props.insert(
            "asset_res_path".into(),
            IrValue::String(dove_ext.res_path.clone()),
        );
        hull_props.insert("mount_scale".into(), IrValue::F64(f64::from(dove_ext.mount_scale)));
        hull_props.insert(
            "mounted_bounds_m".into(),
            IrValue::Vec3(dove_ext.mounted_bounds_m()),
        );
        hull_props.insert(
            "triangle_count".into(),
            IrValue::I64(i64::from(dove_ext.triangle_count)),
        );
        scene.nodes.insert(
            hull_id,
            IrNode {
                id: hull_id,
                name: "PlatinumDoveExteriorHull".into(),
                class_name: "MeshInstance3D".into(),
                parent: Some(shell_id),
                instance_scene: None,
                properties: hull_props,
                groups: vec!["ship_exterior".into(), "hero_asset".into()],
            },
        );

        for part in &poly_geo.report.parts {
            let part_id = next_node_id(&scene);
            let center = [
                0.5 * (part.bounds_min[0] + part.bounds_max[0]),
                0.5 * (part.bounds_min[1] + part.bounds_max[1]),
                0.5 * (part.bounds_min[2] + part.bounds_max[2]),
            ];
            let mut props = BTreeMap::new();
            props.insert("position".into(), IrValue::Vec3(center));
            props.insert("room_id".into(), IrValue::String(part.room_id.clone()));
            props.insert(
                "vertex_count".into(),
                IrValue::I64(part.vertex_count as i64),
            );
            props.insert(
                "triangle_count".into(),
                IrValue::I64(part.triangle_count as i64),
            );
            props.insert("is_manifold".into(), IrValue::Bool(part.is_manifold));
            props.insert(
                "boundary_edge_count".into(),
                IrValue::I64(part.boundary_edge_count as i64),
            );
            props.insert("bounds_min".into(), IrValue::Vec3(part.bounds_min));
            props.insert("bounds_max".into(), IrValue::Vec3(part.bounds_max));
            scene.nodes.insert(
                part_id,
                IrNode {
                    id: part_id,
                    name: format!("poly_{}", part.name),
                    class_name: "MeshInstance3D".into(),
                    parent: Some(shell_id),
                    instance_scene: None,
                    properties: props,
                    groups: vec!["polyamour_mesh".into(), "geometry".into()],
                },
            );
        }
    } else if pkg.module_id == "earth_coastal_pier" {
        let ocean_id = next_node_id(&scene);
        let mut props = BTreeMap::new();
        props.insert("position".into(), IrValue::Vec3([0.0, 0.2, -16.0]));
        props.insert("swell_height".into(), IrValue::F64(0.85));
        props.insert("choppiness".into(), IrValue::F64(1.15));
        props.insert("wind_speed".into(), IrValue::F64(12.5));
        props.insert("foam_threshold".into(), IrValue::F64(0.52));
        props.insert("jerlov_turbidity".into(), IrValue::F64(0.28));
        props.insert(
            "water_authority".into(),
            IrValue::String("neptune_v0_3_0".into()),
        );
        scene.nodes.insert(
            ocean_id,
            IrNode {
                id: ocean_id,
                name: "SantaMonicaNeptuneOcean".into(),
                class_name: "OceanWater3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: props,
                groups: vec!["water".into(), "neptune_ocean".into()],
            },
        );
        scene.feel_overrides.insert("water.swell_height".into(), 0.85);
        scene.feel_overrides.insert("water.wind_speed".into(), 12.5);
        scene.feel_overrides.insert("water.choppiness".into(), 1.15);
    } else if pkg.module_id == "waldaria_sasquatch_canopy" {
        let river_id = next_node_id(&scene);
        let mut props = BTreeMap::new();
        props.insert("position".into(), IrValue::Vec3([26.0, 2.0, -32.0]));
        props.insert("swell_height".into(), IrValue::F64(0.45));
        props.insert("choppiness".into(), IrValue::F64(0.95));
        props.insert("wind_speed".into(), IrValue::F64(7.5));
        props.insert("foam_threshold".into(), IrValue::F64(0.42));
        props.insert(
            "river_generator".into(),
            IrValue::String("ProceduralRiverGenerator".into()),
        );
        props.insert("waterfall_drop_m".into(), IrValue::F64(12.0));
        props.insert("log_jam_dam_active".into(), IrValue::Bool(true));
        scene.nodes.insert(
            river_id,
            IrNode {
                id: river_id,
                name: "WaldariaProceduralRiverPlunge".into(),
                class_name: "OceanWater3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: props,
                groups: vec![
                    "water".into(),
                    "procedural_river".into(),
                    "waterfall_plunge".into(),
                ],
            },
        );

        let flora_id = next_node_id(&scene);
        let mut flora_props = BTreeMap::new();
        flora_props.insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
        flora_props.insert(
            "flora_biome".into(),
            IrValue::String("waldaria_giant_redwood_canopy".into()),
        );
        flora_props.insert("canopy_deck_elevation_m".into(), IrValue::F64(18.0));
        flora_props.insert("wind_sway_strength".into(), IrValue::F64(0.35));
        scene.nodes.insert(
            flora_id,
            IrNode {
                id: flora_id,
                name: "WaldariaFloraCanopy".into(),
                class_name: "Node3D".into(),
                parent: Some(root_id),
                instance_scene: None,
                properties: flora_props,
                groups: vec!["flora".into(), "canopy".into()],
            },
        );
        scene.feel_overrides.insert("water.swell_height".into(), 0.45);
        scene.feel_overrides.insert("water.choppiness".into(), 0.95);
    }

    // 5. Add WorldDirector for tiered NPC/companion/enemy simulation.
    let dir_id = next_node_id(&scene);
    let mut dir_props = BTreeMap::new();
    dir_props.insert("tier0_promote_radius".into(), IrValue::F64(35.0));
    dir_props.insert("tier0_demote_radius".into(), IrValue::F64(45.0));
    dir_props.insert("tier1_promote_radius".into(), IrValue::F64(90.0));
    dir_props.insert("tier1_demote_radius".into(), IrValue::F64(110.0));
    dir_props.insert("tier2_promote_radius".into(), IrValue::F64(220.0));
    dir_props.insert("tier2_demote_radius".into(), IrValue::F64(260.0));
    dir_props.insert("max_promotions_per_tick".into(), IrValue::I64(64));
    dir_props.insert("max_demotions_per_tick".into(), IrValue::I64(128));
    scene.nodes.insert(
        dir_id,
        IrNode {
            id: dir_id,
            name: "WorldDirector".into(),
            class_name: "Node".into(),
            parent: Some(root_id),
            instance_scene: None,
            properties: dir_props,
            groups: vec!["ai_director".into(), "world_director".into()],
        },
    );

    // 6. Add SpringArm3D + current Camera3D so CameraRig hydrates with hero tracking + lock-on.
    let arm_parent = hero_node_id.unwrap_or(root_id);
    let arm_id = next_node_id(&scene);
    let mut arm_props = BTreeMap::new();
    arm_props.insert("position".into(), IrValue::Vec3([0.0, 1.65, 0.0]));
    arm_props.insert("desired_length".into(), IrValue::F64(5.5));
    arm_props.insert("min_length".into(), IrValue::F64(0.9));
    arm_props.insert("margin".into(), IrValue::F64(0.22));
    arm_props.insert("recovery_speed".into(), IrValue::F64(7.5));
    arm_props.insert("z_target_enabled".into(), IrValue::Bool(true));
    scene.nodes.insert(
        arm_id,
        IrNode {
            id: arm_id,
            name: "StarlightSpringArm".into(),
            class_name: "SpringArm3D".into(),
            parent: Some(arm_parent),
            instance_scene: None,
            properties: arm_props,
            groups: vec!["cameras".into(), "ztarget".into()],
        },
    );

    let cam_id = next_node_id(&scene);
    let mut cam_props = BTreeMap::new();
    cam_props.insert("position".into(), IrValue::Vec3([0.0, 1.2, 5.5]));
    cam_props.insert("current".into(), IrValue::Bool(true));
    cam_props.insert("fov".into(), IrValue::F64(68.0));
    cam_props.insert("near".into(), IrValue::F64(0.05));
    cam_props.insert("far".into(), IrValue::F64(2500.0));
    scene.nodes.insert(
        cam_id,
        IrNode {
            id: cam_id,
            name: "StarlightMainCamera3D".into(),
            class_name: "Camera3D".into(),
            parent: Some(arm_id),
            instance_scene: None,
            properties: cam_props,
            groups: vec!["cameras".into()],
        },
    );

    // 7. Add key DirectionalLight3D and accent OmniLight3D.
    let key_light_id = next_node_id(&scene);
    let mut key_props = BTreeMap::new();
    key_props.insert("position".into(), IrValue::Vec3([14.0, 26.0, 18.0]));
    key_props.insert(
        "rotation".into(),
        IrValue::Quat([-0.34, 0.30, 0.11, 0.88]),
    );
    key_props.insert(
        "light_color".into(),
        IrValue::Color([1.0, 0.94, 0.86, 1.0]),
    );
    key_props.insert("light_energy".into(), IrValue::F64(1.65));
    scene.nodes.insert(
        key_light_id,
        IrNode {
            id: key_light_id,
            name: "KeySunLight".into(),
            class_name: "DirectionalLight3D".into(),
            parent: Some(root_id),
            instance_scene: None,
            properties: key_props,
            groups: vec!["lights".into()],
        },
    );

    let rim_light_id = next_node_id(&scene);
    let mut rim_props = BTreeMap::new();
    rim_props.insert("position".into(), IrValue::Vec3([-10.0, 6.0, -12.0]));
    rim_props.insert(
        "light_color".into(),
        IrValue::Color([0.96, 0.42, 0.78, 1.0]),
    );
    rim_props.insert("light_energy".into(), IrValue::F64(2.8));
    rim_props.insert("omni_range".into(), IrValue::F64(36.0));
    scene.nodes.insert(
        rim_light_id,
        IrNode {
            id: rim_light_id,
            name: "StarlightAccentLight".into(),
            class_name: "OmniLight3D".into(),
            parent: Some(root_id),
            instance_scene: None,
            properties: rim_props,
            groups: vec!["lights".into()],
        },
    );

    // 8. Canonical FeelSpec overrides for 120 Hz RPG/Duel tuning.
    scene.feel_overrides.insert("hero.MaxHealth".into(), 120.0);
    scene.feel_overrides.insert("hero.Health".into(), 120.0);
    scene.feel_overrides.insert("hero.MoveSpeed".into(), 6.5);
    scene.feel_overrides.insert("duel.posture_max".into(), 100.0);
    scene
        .feel_overrides
        .insert("duel.deflect_window_ticks".into(), 8.0);
    scene
        .feel_overrides
        .insert("world_director.tier0_promote_radius".into(), 35.0);

    Ok(scene)
}

// ============================================================================
// project.foreplay Generator
// ============================================================================

/// Builds the canonical [`ProjectSettingsIr`] for **The Vibe (Project Starlight — KOTOR 3)**
/// pointing `main_scene` at `res://scenes/platinum_dove.fscn` (120 Hz fixed step).
pub fn build_project_settings() -> ProjectSettingsIr {
    let mut input_map = InputMapIr::default_godot_actions();
    input_map.bind("interact", InputBinding::key("E"));
    input_map.bind("interact", InputBinding::joy_button(2));
    input_map.bind("tactical_pause", InputBinding::key("Space"));
    input_map.bind("toggle_combat_mode", InputBinding::key("Tab"));
    input_map.bind("vibe_pulse", InputBinding::key("Q"));
    input_map.bind("galaxy_map", InputBinding::key("M"));

    ProjectSettingsIr {
        name: "The Vibe (Project Starlight - KOTOR 3)".into(),
        main_scene: "res://scenes/platinum_dove.fscn".into(),
        physics_ticks_per_second: 120,
        renderer: "Forward+".into(),
        window_width: 1920,
        window_height: 1080,
        input_map,
        custom_settings: BTreeMap::new(),
    }
}

/// Returns the canonical list of all **19** playable `.fscn` scene entries indexed in
/// `project.foreplay`:
/// - 4 vertical-slice hub & opener zones (`station_zero`, `platinum_dove`,
///   `earth_coastal_pier`, `waldaria_sasquatch_canopy`)
/// - 3 flagship procedural worlds (`ahto_pacific_arcology`, `helios_dust_canyons`,
///   `sanno_falls_valley`)
/// - All 12 Tier-2/3/4 galaxy worlds from [`crate::galaxy_worlds_tier2::all_17_galaxy_planet_scenes`]
pub fn indexed_starlight_scene_entries() -> Vec<(&'static str, &'static str)> {
    let mut entries: Vec<(&'static str, &'static str)> = build_all_vertical_slice_zones()
        .into_iter()
        .map(|z| (z.id, z.scene_rel_path))
        .collect();
    entries.extend([
        ("ahto_pacific_arcology", "scenes/ahto_pacific_arcology.fscn"),
        ("helios_dust_canyons", "scenes/helios_dust_canyons.fscn"),
        ("sanno_falls_valley", "scenes/sanno_falls_valley.fscn"),
    ]);
    let galaxy_scenes = crate::galaxy_worlds_tier2::all_17_galaxy_planet_scenes();
    for tier2_id in crate::galaxy_worlds_tier2::TIER2_PLANET_IDS {
        let scene_entry = galaxy_scenes
            .iter()
            .find(|e| e.planet_id == tier2_id)
            .expect("every TIER2_PLANET_IDS world must exist in all_17_galaxy_planet_scenes");
        entries.push((scene_entry.planet_id, scene_entry.scene_rel_path));
    }
    entries
}

/// Emits the full `project.foreplay` TOML document compatible with `foreplay-editor` and
/// `foreplay-player`, including the `[starlight_scenes]` index of all **19** playable scenes.
pub fn build_project_foreplay_toml() -> String {
    let mut out = build_project_settings().to_toml_string();
    out.push_str("\n[starlight_scenes]\n");
    for (id, rel) in indexed_starlight_scene_entries() {
        out.push_str(&format!("{id} = \"res://{rel}\"\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::Path;

    fn extract_res_paths(text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0;
        while i + 6 < bytes.len() {
            if &bytes[i..i + 6] == b"res://" {
                let start = i;
                i += 6;
                while i < bytes.len() {
                    let b = bytes[i];
                    if b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-') {
                        i += 1;
                    } else {
                        break;
                    }
                }
                if i > start + 6 {
                    out.push(text[start..i].to_string());
                }
            } else {
                i += 1;
            }
        }
        out
    }

    #[test]
    fn all_scene_and_roster_res_paths_exist_on_disk() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut all_refs = BTreeSet::new();

        // 1. Scan all 19 indexed scenes/*.fscn on disk
        let entries = indexed_starlight_scene_entries();
        assert_eq!(entries.len(), 19, "expected all 19 playable .fscn scenes");
        for (id, rel) in &entries {
            let scene_path = manifest_dir.join(rel);
            assert!(
                scene_path.is_file(),
                "scene `{id}` missing on disk: {}",
                scene_path.display()
            );
            let fscn_text = fs::read_to_string(&scene_path)
                .unwrap_or_else(|e| panic!("failed reading {}: {e}", scene_path.display()));
            for r in extract_res_paths(&fscn_text) {
                all_refs.insert(r);
            }
        }

        // 2. Scan StarlightCharacterRoster + Platinum Dove exterior + core Instinct pack
        let roster = crate::runtime_bridge::StarlightCharacterRoster::canonical();
        for actor in roster.actors() {
            all_refs.insert(actor.canonical_res_path());
        }
        all_refs.insert(crate::runtime_bridge::StarlightCharacterRoster::platinum_dove_exterior().res_path);
        all_refs.insert(crate::runtime_bridge::STARLIGHT_CORE_FIPACK_RES_PATH.to_string());

        assert!(
            all_refs.len() >= 180,
            "expected comprehensive res:// coverage, got {}",
            all_refs.len()
        );

        // 3. Assert 100% (0 missing) resolve to real, non-empty, structurally valid files!
        let mut missing = Vec::new();
        for res in &all_refs {
            let rel = res.strip_prefix("res://").expect("res:// prefix");
            let full = manifest_dir.join(rel);
            if !full.is_file() {
                missing.push(res.clone());
                continue;
            }
            let bytes = fs::read(&full)
                .unwrap_or_else(|e| panic!("failed reading asset `{}`: {e}", full.display()));
            assert!(
                !bytes.is_empty(),
                "asset `{res}` ({}) must not be an empty placeholder file",
                full.display()
            );
            if rel.ends_with(".json") {
                let parsed: serde_json::Value = serde_json::from_slice(&bytes)
                    .unwrap_or_else(|e| panic!("invalid JSON in `{res}`: {e}"));
                assert!(
                    parsed.is_object() && !parsed.as_object().unwrap().is_empty(),
                    "JSON asset `{res}` must contain a non-empty object"
                );
            } else if rel.ends_with(".glb") {
                assert!(
                    bytes.len() >= 20 && &bytes[0..4] == b"glTF",
                    "GLB asset `{res}` must have valid glTF binary header"
                );
            } else if rel.ends_with(".fipack") {
                assert!(
                    bytes.len() >= 12 && &bytes[0..7] == b"FPACK02",
                    "Instinct pack `{res}` must have valid FPACK02 binary header"
                );
            }
        }

        assert!(
            missing.is_empty(),
            "found {} dangling res:// references out of {}: {:?}",
            missing.len(),
            all_refs.len(),
            missing
        );

        // Verify key hero GLBs are wired into their canonical scenes!
        let dove_fscn = fs::read_to_string(manifest_dir.join("scenes/platinum_dove.fscn")).unwrap();
        assert!(
            dove_fscn.contains("res://assets/ships/platinum_dove_exterior.glb"),
            "platinum_dove.fscn must reference res://assets/ships/platinum_dove_exterior.glb"
        );
        let obsidian_fscn = fs::read_to_string(manifest_dir.join("scenes/obsidian_choir.fscn")).unwrap();
        assert!(
            obsidian_fscn.contains("res://assets/characters/dobrai_boss_ue5.glb"),
            "obsidian_choir.fscn must reference res://assets/characters/dobrai_boss_ue5.glb"
        );
        let waldaria_fscn = fs::read_to_string(manifest_dir.join("scenes/waldaria_sasquatch_canopy.fscn")).unwrap();
        assert!(
            waldaria_fscn.contains("res://assets/characters/bramble_sasquatch.glb"),
            "waldaria_sasquatch_canopy.fscn must reference res://assets/characters/bramble_sasquatch.glb"
        );
    }
}
