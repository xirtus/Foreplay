// SPDX-License-Identifier: MPL-2.0
//! Procedural **Ebon Hawk**-faithful interior architecture, `foreplay-polyamour` geometry,
//! and 12-room [`FmodAreaPackage`] for **The Platinum Dove** (*The Vibe / Project Starlight*).
//!
//! Spatial convention (matching Foreplay right-handed Y-up coordinates):
//! - `-Z` = North (Bow / Cockpit Bridge)
//! - `+Z` = South (Stern / Hyperdrive Engine Room)
//! - `-X` = West (Port / Medical Bay, Crew Dormitory, Boarding Ramp)
//! - `+X` = East (Starboard / Amp & Star-Blade Workbench Lounge, Cargo Hold)
//! - `+Y` = Up (Main Deck at `y = 0.0 m`, Sunken Vibe-Map Pit at `y = -0.35 m`,
//!   Port Boarding Ramp sloping down to `y = -1.10 m`, Dorsal Roof Turret Pod at `y = +4.20 m`).

use std::collections::BTreeMap;
use std::f32::consts::{FRAC_PI_8, PI, TAU};

use bevy_math::Vec3;
use foreplay_polyamour::{
    AttrDomain, HalfEdgeMesh, PolyMesh, PolyModifier, SopCache, SopDag, SopOp, SopPrimitiveKind,
    TriangulatedMesh, WrangleEvalContext, apply_modifier, bevel_edges, export_obj, extrude_faces,
    inset_faces, primitive_cone, primitive_cube, primitive_cylinder, primitive_ico_sphere,
    primitive_torus,
};
use foreplay_rpg::kotor_modules::{
    AreaPlacement, AreaPlacementKind, FmodAreaPackage, RoomLayoutEntry, WalkmeshSurfaceKind,
    WalkmeshTriangle,
};
use serde::{Deserialize, Serialize};

// ============================================================================
// Material Slots & Ship Dimensional Constants
// ============================================================================

/// Material slot assignments across the procedural interior shell.
pub const MAT_PLATINUM_HULL: u16 = 0;
pub const MAT_DECK_PLATE: u16 = 1;
pub const MAT_LOUNGE_CARPET: u16 = 2;
pub const MAT_HOLO_CYAN: u16 = 3;
pub const MAT_WARM_WOOD: u16 = 4;
pub const MAT_CANOPY_GLASS: u16 = 5;
pub const MAT_CHROME_ACCENT: u16 = 6;
pub const MAT_EMISSIVE_AMBER: u16 = 7;

/// Outer apothem of the octagonal `main_hold` deck (meters).
pub const MAIN_HOLD_APOTHEM: f32 = 7.5;
/// Outer rim apothem where the sunken pit slope begins (meters).
pub const MAIN_HOLD_RIM_APOTHEM: f32 = 4.6;
/// Inner sunken pit apothem (meters).
pub const MAIN_HOLD_PIT_APOTHEM: f32 = 3.4;
/// Depth of the sunken central Vibe-Map pit (meters).
pub const MAIN_HOLD_PIT_Y: f32 = -0.35;
/// Elevation of the upper dorsal/ventral gunnery deck (meters).
pub const ROOF_TURRET_DECK_Y: f32 = 4.2;
/// Lowest touchdown height of the port boarding ramp (meters).
pub const BOARDING_RAMP_BOTTOM_Y: f32 = -1.10;

/// Canonical 12-room ordering for The Platinum Dove (Ebon Hawk floorplan).
pub const PLATINUM_DOVE_ROOM_IDS: [&str; 12] = [
    "main_hold",
    "bow_security_corridor",
    "cockpit_bridge",
    "boarding_airlock",
    "roof_turret_pods",
    "engine_hyperdrive_room",
    "port_corridor",
    "medical_bay",
    "port_dormitory",
    "starboard_corridor",
    "starboard_lounge_workbench",
    "cargo_hold",
];

// ============================================================================
// Procedural Geometry Reports & Containers
// ============================================================================

/// Topology & bounds telemetry for a single procedural architectural sub-assembly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProceduralPartStats {
    pub name: String,
    pub room_id: String,
    pub vertex_count: usize,
    pub face_count: usize,
    pub triangle_count: usize,
    pub is_manifold: bool,
    pub boundary_edge_count: usize,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

/// Complete mesh verification report for **The Platinum Dove** procedural interior shell.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlatinumDoveGeometryReport {
    pub part_count: usize,
    pub vertex_count: usize,
    pub face_count: usize,
    pub triangle_count: usize,
    pub is_manifold: bool,
    pub boundary_edge_count: usize,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub sop_dag_nodes_cooked: usize,
    pub parts: Vec<ProceduralPartStats>,
}

/// Built `foreplay-polyamour` procedural interior geometry for **The Platinum Dove**.
#[derive(Clone, Debug)]
pub struct PlatinumDoveInteriorGeometry {
    pub combined_mesh: PolyMesh,
    pub triangulated: TriangulatedMesh,
    pub parts: Vec<(String, String, PolyMesh)>,
    pub report: PlatinumDoveGeometryReport,
}

// ============================================================================
// 1. Walkable 12-Room Ebon Hawk FmodAreaPackage Builder
// ============================================================================

/// Builds the full 12-room **Ebon Hawk**-faithful [`FmodAreaPackage`] for
/// **The Platinum Dove** (rooms, `.vis` adjacency graph, contiguous `WalkmeshTriangle`
/// coverage including sunken pit, sloped boarding ramp, and upper turret deck, plus
/// every interactive station, companion, trigger, and security locker).
pub fn build_platinum_dove_ebon_hawk_package() -> FmodAreaPackage {
    let rooms = vec![
        RoomLayoutEntry {
            room_id: "main_hold".into(),
            kit_asset: "res://assets/kits/platinum_dove/main_hold_octagon.kit.json".into(),
            position: [0.0, 0.0, 0.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [7.5, 4.2, 7.5],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "bow_security_corridor".into(),
            kit_asset: "res://assets/kits/platinum_dove/bow_security_corridor.kit.json".into(),
            position: [0.0, 0.0, -11.5],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [3.1, 3.4, 4.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "cockpit_bridge".into(),
            kit_asset: "res://assets/kits/platinum_dove/cockpit_bridge_canopy.kit.json".into(),
            position: [0.0, 0.0, -20.5],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [5.4, 3.4, 5.0],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "boarding_airlock".into(),
            kit_asset: "res://assets/kits/platinum_dove/boarding_airlock_ramp.kit.json".into(),
            position: [-1.5, 0.0, 11.5],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [8.0, 4.0, 4.0],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "roof_turret_pods".into(),
            kit_asset: "res://assets/kits/platinum_dove/roof_turret_pods.kit.json".into(),
            position: [0.0, ROOF_TURRET_DECK_Y, 11.5],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [2.4, 2.5, 2.4],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "engine_hyperdrive_room".into(),
            kit_asset: "res://assets/kits/platinum_dove/engine_hyperdrive_room.kit.json".into(),
            position: [0.0, 0.0, 20.0],
            rotation_yaw_deg: 180.0,
            bounds_half_extents: [6.5, 4.4, 4.5],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "port_corridor".into(),
            kit_asset: "res://assets/kits/platinum_dove/port_corridor_ring.kit.json".into(),
            position: [-9.5, 0.0, 2.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [5.0, 3.4, 8.2],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "medical_bay".into(),
            kit_asset: "res://assets/kits/platinum_dove/medical_bay.kit.json".into(),
            position: [-10.5, 0.0, -10.5],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [5.0, 3.4, 4.5],
            planar_reflection: true,
        },
        RoomLayoutEntry {
            room_id: "port_dormitory".into(),
            kit_asset: "res://assets/kits/platinum_dove/port_dormitory_bunks.kit.json".into(),
            position: [-16.0, 0.0, 1.5],
            rotation_yaw_deg: 90.0,
            bounds_half_extents: [4.5, 3.4, 7.5],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "starboard_corridor".into(),
            kit_asset: "res://assets/kits/platinum_dove/starboard_corridor_ring.kit.json".into(),
            position: [9.5, 0.0, 2.0],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [5.0, 3.4, 8.2],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "starboard_lounge_workbench".into(),
            kit_asset: "res://assets/kits/platinum_dove/starboard_lounge_workbench.kit.json".into(),
            position: [12.5, 0.0, -10.5],
            rotation_yaw_deg: 0.0,
            bounds_half_extents: [7.0, 3.6, 4.5],
            planar_reflection: false,
        },
        RoomLayoutEntry {
            room_id: "cargo_hold".into(),
            kit_asset: "res://assets/kits/platinum_dove/cargo_hold_gallery.kit.json".into(),
            position: [16.0, 0.0, 2.5],
            rotation_yaw_deg: -90.0,
            bounds_half_extents: [4.5, 3.8, 8.5],
            planar_reflection: false,
        },
    ];

    // Authentic Ebon Hawk portal visibility graph (.vis):
    // Central hub (main_hold) links N/S/W/E; side ring corridors connect main_hold <-> wings <-> boarding_airlock.
    let mut visibility = BTreeMap::new();
    link_rooms(&mut visibility, "main_hold", "bow_security_corridor");
    link_rooms(&mut visibility, "bow_security_corridor", "cockpit_bridge");
    link_rooms(&mut visibility, "main_hold", "boarding_airlock");
    link_rooms(&mut visibility, "boarding_airlock", "roof_turret_pods");
    link_rooms(&mut visibility, "boarding_airlock", "engine_hyperdrive_room");
    link_rooms(&mut visibility, "main_hold", "port_corridor");
    link_rooms(&mut visibility, "port_corridor", "boarding_airlock");
    link_rooms(&mut visibility, "port_corridor", "medical_bay");
    link_rooms(&mut visibility, "port_corridor", "port_dormitory");
    link_rooms(&mut visibility, "main_hold", "starboard_corridor");
    link_rooms(&mut visibility, "starboard_corridor", "boarding_airlock");
    link_rooms(
        &mut visibility,
        "starboard_corridor",
        "starboard_lounge_workbench",
    );
    link_rooms(&mut visibility, "starboard_corridor", "cargo_hold");

    let walkmesh = build_platinum_dove_walkmesh();
    let placements = build_platinum_dove_placements();

    FmodAreaPackage {
        module_id: "platinum_dove".into(),
        display_name_id: "ship_home".into(),
        sky_preset: "starfield_transit_nebula".into(),
        music_stem_manifest: "res://assets/audio/stems/platinum_dove_lounge.stems.json".into(),
        default_spawn_waypoint: "wp_dove_boarding_ramp".into(),
        combat_allowed: false,
        rooms,
        visibility,
        walkmesh,
        placements,
    }
}

/// Builds the complete pairwise-disjoint, portal-flush `WalkmeshTriangle` floor, ramp,
/// sunken pit, and upper turret deck layout for all 12 rooms.
fn build_platinum_dove_walkmesh() -> Vec<WalkmeshTriangle> {
    let mut wm = Vec::with_capacity(96);

    // 1. main_hold — Octagonal outer ring (y=0.0) -> 8 sloped pit transition facets -> sunken pit (y=-0.35)
    let outer_oct = octagon_vertices_xz(MAIN_HOLD_APOTHEM);
    let rim_oct = octagon_vertices_xz(MAIN_HOLD_RIM_APOTHEM);
    let pit_oct = octagon_vertices_xz(MAIN_HOLD_PIT_APOTHEM);
    for i in 0..8 {
        let next = (i + 1) % 8;
        // Outer octagonal ring (y = 0.0)
        push_quad_3d(
            &mut wm,
            "main_hold",
            [outer_oct[i].0, 0.0, outer_oct[i].1],
            [outer_oct[next].0, 0.0, outer_oct[next].1],
            [rim_oct[next].0, 0.0, rim_oct[next].1],
            [rim_oct[i].0, 0.0, rim_oct[i].1],
            WalkmeshSurfaceKind::Carpet,
        );
        // Sloped step-down from rim (y=0.0) to sunken pit (y=-0.35)
        // Cardinal edges (even indices: E, N, W, S) are walkable Carpet step ramps;
        // diagonal edges carry warm Wood bench plinth trim (still walkable).
        let slope_surface = if i % 2 == 0 {
            WalkmeshSurfaceKind::Carpet
        } else {
            WalkmeshSurfaceKind::Wood
        };
        push_quad_3d(
            &mut wm,
            "main_hold",
            [rim_oct[i].0, 0.0, rim_oct[i].1],
            [rim_oct[next].0, 0.0, rim_oct[next].1],
            [pit_oct[next].0, MAIN_HOLD_PIT_Y, pit_oct[next].1],
            [pit_oct[i].0, MAIN_HOLD_PIT_Y, pit_oct[i].1],
            slope_surface,
        );
        // Sunken central octagonal pit floor (y = -0.35)
        wm.push(WalkmeshTriangle {
            room_id: "main_hold".into(),
            vertices: [
                [0.0, MAIN_HOLD_PIT_Y, 0.0],
                [pit_oct[i].0, MAIN_HOLD_PIT_Y, pit_oct[i].1],
                [pit_oct[next].0, MAIN_HOLD_PIT_Y, pit_oct[next].1],
            ],
            surface: WalkmeshSurfaceKind::Carpet,
        });
    }

    // 2. bow_security_corridor — flush with main_hold North face at z = -7.5 up to z = -15.5
    push_flat_quad(
        &mut wm,
        "bow_security_corridor",
        -3.1,
        3.1,
        -15.5,
        -7.5,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );

    // 3. cockpit_bridge — aft console deck + tapered bow panoramic canopy deck
    push_flat_quad(
        &mut wm,
        "cockpit_bridge",
        -5.4,
        5.4,
        -20.5,
        -15.5,
        0.0,
        WalkmeshSurfaceKind::NeonGlass,
    );
    push_quad_3d(
        &mut wm,
        "cockpit_bridge",
        [-5.4, 0.0, -20.5],
        [5.4, 0.0, -20.5],
        [3.2, 0.0, -25.5],
        [-3.2, 0.0, -25.5],
        WalkmeshSurfaceKind::NeonGlass,
    );

    // 4. boarding_airlock — 4-sided ring around central Turret Ladder Shaft ([-1.5..1.5] x [10.0..13.0])
    //    plus sloped Port Boarding Ramp descending westward from x = -4.5 (y = 0.0) to x = -9.5 (y = -1.10)
    // North airlock vestibule (flush with main_hold South face at z = 7.5)
    push_flat_quad(
        &mut wm,
        "boarding_airlock",
        -4.5,
        4.5,
        7.5,
        10.0,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );
    // West aisle around turret ladder shaft (connects to Port Boarding Ramp)
    push_flat_quad(
        &mut wm,
        "boarding_airlock",
        -4.5,
        -1.5,
        10.0,
        13.0,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );
    // East aisle around turret ladder shaft (Chime-01 utility charging alcove)
    push_flat_quad(
        &mut wm,
        "boarding_airlock",
        1.5,
        4.5,
        10.0,
        13.0,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );
    // South airlock vestibule (flush with engine_hyperdrive_room at z = 15.5)
    push_flat_quad(
        &mut wm,
        "boarding_airlock",
        -4.5,
        4.5,
        13.0,
        15.5,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );
    // Sloped Port Boarding Ramp: x = -4.5 (y = 0.0) -> x = -9.5 (y = -1.10), z in [10.5, 14.5]
    push_quad_3d(
        &mut wm,
        "boarding_airlock",
        [-9.5, BOARDING_RAMP_BOTTOM_Y, 10.5],
        [-4.5, 0.0, 10.5],
        [-4.5, 0.0, 14.5],
        [-9.5, BOARDING_RAMP_BOTTOM_Y, 14.5],
        WalkmeshSurfaceKind::Metal,
    );

    // 5. roof_turret_pods — Upper deck at y = +4.2 m directly above the central ladder shaft
    //    (non-overlapping XZ footprint [-1.5..1.5] x [10.0..13.0] so 2D XZ queries resolve cleanly!)
    push_flat_quad(
        &mut wm,
        "roof_turret_pods",
        -1.5,
        1.5,
        10.0,
        13.0,
        ROOF_TURRET_DECK_Y,
        WalkmeshSurfaceKind::Metal,
    );

    // 6. engine_hyperdrive_room — South stern hyperdrive & Aegis-11 ventral drop bay
    push_flat_quad(
        &mut wm,
        "engine_hyperdrive_room",
        -6.5,
        6.5,
        15.5,
        24.5,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );

    // 7. port_corridor — West semi-circular ring connector (main spine + aft boarding dogleg)
    push_flat_quad(
        &mut wm,
        "port_corridor",
        -11.5,
        -7.5,
        -6.0,
        7.5,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );
    push_flat_quad(
        &mut wm,
        "port_corridor",
        -11.5,
        -4.5,
        7.5,
        10.2,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );

    // 8. medical_bay — North-West port clinical suite (flush with port_corridor at z = -6.0)
    push_flat_quad(
        &mut wm,
        "medical_bay",
        -15.5,
        -5.5,
        -15.0,
        -6.0,
        0.0,
        WalkmeshSurfaceKind::NeonGlass,
    );

    // 9. port_dormitory — West curved-hull crew quarters (flush with port_corridor at x = -11.5)
    push_flat_quad(
        &mut wm,
        "port_dormitory",
        -20.5,
        -11.5,
        -6.0,
        9.0,
        0.0,
        WalkmeshSurfaceKind::Carpet,
    );

    // 10. starboard_corridor — East semi-circular ring connector (mirror of port_corridor)
    push_flat_quad(
        &mut wm,
        "starboard_corridor",
        7.5,
        11.5,
        -6.0,
        7.5,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );
    push_flat_quad(
        &mut wm,
        "starboard_corridor",
        4.5,
        11.5,
        7.5,
        10.2,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );

    // 11. starboard_lounge_workbench — North-East starboard workshop + Vibe sparring mat + holding alcove
    // Split cleanly into non-overlapping quads so the Vibe-sparring mat reports Carpet!
    // South entry apron (z in [-8.0, -6.0])
    push_flat_quad(
        &mut wm,
        "starboard_lounge_workbench",
        5.5,
        19.5,
        -8.0,
        -6.0,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );
    // North workbench strip (z in [-15.0, -13.0])
    push_flat_quad(
        &mut wm,
        "starboard_lounge_workbench",
        5.5,
        19.5,
        -15.0,
        -13.0,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );
    // West flank beside sparring mat (x in [5.5, 7.5], z in [-13.0, -8.0])
    push_flat_quad(
        &mut wm,
        "starboard_lounge_workbench",
        5.5,
        7.5,
        -13.0,
        -8.0,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );
    // Central Vibe-training / sparring mat (x in [7.5, 12.5], z in [-13.0, -8.0])
    push_flat_quad(
        &mut wm,
        "starboard_lounge_workbench",
        7.5,
        12.5,
        -13.0,
        -8.0,
        0.0,
        WalkmeshSurfaceKind::Carpet,
    );
    // East workshop & holding alcove bay (x in [12.5, 19.5], z in [-13.0, -8.0])
    push_flat_quad(
        &mut wm,
        "starboard_lounge_workbench",
        12.5,
        19.5,
        -13.0,
        -8.0,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );

    // 12. cargo_hold — South-East starboard hold: Bramble's Wood hammock corner + Metal cargo deck
    // North cargo deck & Chime-01 Fabricator gallery (z in [-6.0, 4.0])
    push_flat_quad(
        &mut wm,
        "cargo_hold",
        11.5,
        20.5,
        -6.0,
        4.0,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );
    // South-west cargo aisle (x in [11.5, 14.5], z in [4.0, 11.0])
    push_flat_quad(
        &mut wm,
        "cargo_hold",
        11.5,
        14.5,
        4.0,
        11.0,
        0.0,
        WalkmeshSurfaceKind::Metal,
    );
    // South-east Bramble Sasquatch hammock & signal drum timber platform (x in [14.5, 20.5], z in [4.0, 11.0])
    push_flat_quad(
        &mut wm,
        "cargo_hold",
        14.5,
        20.5,
        4.0,
        11.0,
        0.0,
        WalkmeshSurfaceKind::Wood,
    );

    wm
}

/// Builds every interactive placement, companion, station, door, locker, hatch, and trigger
/// across all 12 rooms of **The Platinum Dove**.
fn build_platinum_dove_placements() -> Vec<AreaPlacement> {
    let mut vibe_map = make_placement(
        "placeable_vibe_galaxy_map",
        "main_hold",
        AreaPlacementKind::Placeable,
        "force_name",
        Some("res://assets/kits/platinum_dove/holo_galaxy_map.kit.json"),
        [0.0, MAIN_HOLD_PIT_Y, 0.0],
        0.0,
        &["galaxy_map", "vibe_map", "interactive"],
    );
    vibe_map
        .script_hooks
        .insert("on_use".into(), "open_galaxy_map_ui".into());

    let mut echo_console = make_placement(
        "term_echo_os_console",
        "bow_security_corridor",
        AreaPlacementKind::IceTerminal,
        "ai_synergy",
        Some("res://assets/kits/platinum_dove/echo_os_console.kit.json"),
        [-2.2, 0.0, -11.5],
        90.0,
        &["echo_os", "ship_systems", "interactive"],
    );
    echo_console
        .script_hooks
        .insert("on_use".into(), "open_echo_os_diagnostics".into());

    let mut bow_locker = make_placement(
        "loot_bow_security_locker",
        "bow_security_corridor",
        AreaPlacementKind::LootContainer,
        "loot_bow_security_locker",
        Some("res://assets/kits/platinum_dove/security_locker.kit.json"),
        [2.3, 0.0, -12.0],
        -90.0,
        &["security_locker", "stash", "interactive"],
    );
    bow_locker.locked = true;
    bow_locker.security_dc = 12;

    let mut nav_console = make_placement(
        "placeable_cockpit_nav_console",
        "cockpit_bridge",
        AreaPlacementKind::Placeable,
        "ship_home",
        Some("res://assets/kits/platinum_dove/nav_console.kit.json"),
        [0.0, 0.0, -23.0],
        0.0,
        &["cockpit", "navigation", "interactive"],
    );
    nav_console
        .script_hooks
        .insert("on_use".into(), "open_galaxy_map_ui".into());

    let mut boarding_exit = make_placement(
        "trans_dove_boarding_ramp",
        "boarding_airlock",
        AreaPlacementKind::ModuleTransition,
        "planet_earth",
        Some("res://assets/kits/platinum_dove/boarding_ramp.kit.json"),
        [-9.0, BOARDING_RAMP_BOTTOM_Y, 12.5],
        -90.0,
        &["module_transition", "boarding_ramp", "planet_exit"],
    );
    boarding_exit.target_module = Some("earth_coastal_pier".into());
    boarding_exit.target_waypoint = Some("wp_pier_landfall".into());

    let mut turret_ladder = make_placement(
        "trig_turret_ladder_shaft",
        "boarding_airlock",
        AreaPlacementKind::Trigger,
        "trig_turret_ladder_shaft",
        Some("res://assets/kits/platinum_dove/turret_ladder_shaft.kit.json"),
        [0.0, 0.0, 9.6],
        0.0,
        &["turret_ladder", "deck_transition", "interactive"],
    );
    turret_ladder
        .script_hooks
        .insert("on_use".into(), "climb_to_roof_turret_pods".into());

    let mut turret_chair = make_placement(
        "trig_roof_turret_pod",
        "roof_turret_pods",
        AreaPlacementKind::Trigger,
        "trig_roof_turret_pod",
        Some("res://assets/kits/platinum_dove/turret_chair.kit.json"),
        [0.0, ROOF_TURRET_DECK_Y, 11.5],
        0.0,
        &["turret", "orbital_ambush", "minigame", "interactive"],
    );
    turret_chair
        .script_hooks
        .insert("on_use".into(), "launch_orbital_turret_defense".into());

    let mut engine_diag = make_placement(
        "term_engine_diagnostics",
        "engine_hyperdrive_room",
        AreaPlacementKind::Placeable,
        "term_engine_diagnostics",
        Some("res://assets/kits/platinum_dove/hyperdrive_console.kit.json"),
        [0.0, 0.0, 17.6],
        180.0,
        &["hyperdrive", "diagnostics", "interactive"],
    );
    engine_diag
        .script_hooks
        .insert("on_use".into(), "inspect_hyperdrive_core".into());

    let mut med_tank = make_placement(
        "placeable_pitch_tonic_tank",
        "medical_bay",
        AreaPlacementKind::Placeable,
        "placeable_pitch_tonic_tank",
        Some("res://assets/kits/platinum_dove/pitch_tonic_tank.kit.json"),
        [-12.5, 0.0, -12.2],
        35.0,
        &["medbay", "kolto_tank", "heal", "interactive"],
    );
    med_tank
        .script_hooks
        .insert("on_use".into(), "restore_party_vitals".into());

    let mut wardrobe = make_placement(
        "placeable_wardrobe_mirror",
        "port_dormitory",
        AreaPlacementKind::Placeable,
        "placeable_wardrobe_mirror",
        Some("res://assets/kits/platinum_dove/wardrobe_mirror.kit.json"),
        [-14.2, 0.0, 7.6],
        180.0,
        &["wardrobe", "appearance", "interactive"],
    );
    wardrobe
        .script_hooks
        .insert("on_use".into(), "open_persona_wardrobe".into());

    let mut workbench = make_placement(
        "wb_amp_star_blade",
        "starboard_lounge_workbench",
        AreaPlacementKind::Workbench,
        "saber",
        Some("res://assets/kits/platinum_dove/amp_workbench_console.kit.json"),
        [15.5, 0.0, -12.8],
        180.0,
        &["workbench", "five_slot_mod", "interactive"],
    );
    workbench
        .script_hooks
        .insert("on_use".into(), "open_five_slot_workbench".into());

    let mut holding_door = make_placement(
        "door_holding_alcove",
        "starboard_lounge_workbench",
        AreaPlacementKind::Door,
        "door_holding_alcove",
        Some("res://assets/kits/platinum_dove/force_cage_door.kit.json"),
        [17.5, 0.0, -8.2],
        -90.0,
        &["holding_alcove", "force_cage", "door"],
    );
    holding_door.locked = true;
    holding_door.security_dc = 14;

    let mut bramble_npc = make_placement(
        "npc_bramble_hammock",
        "cargo_hold",
        AreaPlacementKind::Npc,
        "sasquatch_ally",
        Some("res://assets/characters/bramble_sasquatch.glb"),
        [17.6, 0.0, 7.8],
        -125.0,
        &["companion", "sasquatch", "npc"],
    );
    bramble_npc.dialogue_ref = Some("res://assets/dialogue/bramble_dove.dlg.json".into());

    let mut smuggler_hatch = make_placement(
        "smuggler_compartment",
        "cargo_hold",
        AreaPlacementKind::LootContainer,
        "smuggler_compartment",
        Some("res://assets/kits/platinum_dove/smuggler_floor_hatch.kit.json"),
        [17.2, 0.0, 1.5],
        0.0,
        &["smuggler_compartment", "secret_hatch", "stash", "interactive"],
    );
    smuggler_hatch.locked = true;
    smuggler_hatch.security_dc = 16;
    smuggler_hatch
        .script_hooks
        .insert("on_use".into(), "open_smuggler_compartment".into());

    vec![
        // --- Room 1: main_hold ---
        make_placement(
            "npc_star_light_captain",
            "main_hold",
            AreaPlacementKind::Npc,
            "hero_stage",
            Some("res://assets/personas/jem.persona.json"),
            [0.0, MAIN_HOLD_PIT_Y, 2.1],
            180.0,
            &["players", "hero", "gas_combatant"],
        ),
        vibe_map,
        make_placement(
            "placeable_echo_deck_table",
            "main_hold",
            AreaPlacementKind::Placeable,
            "pazaak",
            Some("res://assets/kits/platinum_dove/echo_deck_table.kit.json"),
            [-4.8, 0.0, 2.0],
            45.0,
            &["minigame", "echo_deck", "interactive"],
        ),
        make_placement(
            "cam_dove_main_hold",
            "main_hold",
            AreaPlacementKind::CameraAnchor,
            "cam_dove_main_hold",
            None,
            [0.0, 2.9, 6.2],
            180.0,
            &["camera_anchor"],
        ),
        // --- Room 2: bow_security_corridor ---
        make_placement(
            "npc_echo_os_holo",
            "bow_security_corridor",
            AreaPlacementKind::Npc,
            "ai_synergy",
            Some("res://assets/personas/synergy.persona.json"),
            [-1.8, 0.0, -10.4],
            65.0,
            &["companion", "holo_ai", "npc"],
        ),
        echo_console,
        bow_locker,
        // --- Room 3: cockpit_bridge ---
        nav_console,
        make_placement(
            "placeable_pilot_helm",
            "cockpit_bridge",
            AreaPlacementKind::Placeable,
            "placeable_pilot_helm",
            Some("res://assets/kits/platinum_dove/pilot_chair.kit.json"),
            [-1.45, 0.0, -21.8],
            0.0,
            &["cockpit", "pilot_seat"],
        ),
        make_placement(
            "placeable_copilot_station",
            "cockpit_bridge",
            AreaPlacementKind::Placeable,
            "placeable_copilot_station",
            Some("res://assets/kits/platinum_dove/copilot_chair.kit.json"),
            [1.45, 0.0, -21.8],
            0.0,
            &["cockpit", "copilot_seat"],
        ),
        make_placement(
            "npc_rio_pilot",
            "cockpit_bridge",
            AreaPlacementKind::Npc,
            "knight_rio",
            Some("res://assets/personas/rio.persona.json"),
            [-1.45, 0.0, -20.6],
            0.0,
            &["companion", "pilot", "npc"],
        ),
        // --- Room 4: boarding_airlock ---
        make_placement(
            "wp_dove_boarding_ramp",
            "boarding_airlock",
            AreaPlacementKind::Waypoint,
            "wp_dove_boarding_ramp",
            None,
            [-3.2, 0.0, 12.2],
            90.0,
            &["spawn"],
        ),
        boarding_exit,
        turret_ladder,
        make_placement(
            "bot_chime01_charging_bay",
            "boarding_airlock",
            AreaPlacementKind::CuteBot,
            "bot_mutan",
            Some("res://assets/personas/chime01.bot.json"),
            [3.4, 0.0, 11.8],
            -90.0,
            &["companion", "hover_drone", "charging_bay"],
        ),
        // --- Room 5: roof_turret_pods ---
        turret_chair,
        // --- Room 6: engine_hyperdrive_room ---
        engine_diag,
        make_placement(
            "placeable_hyperdrive_port",
            "engine_hyperdrive_room",
            AreaPlacementKind::Placeable,
            "placeable_hyperdrive_port",
            Some("res://assets/kits/platinum_dove/hyperdrive_turbine.kit.json"),
            [-4.4, 0.0, 22.0],
            90.0,
            &["hyperdrive", "turbine"],
        ),
        make_placement(
            "placeable_hyperdrive_starboard",
            "engine_hyperdrive_room",
            AreaPlacementKind::Placeable,
            "placeable_hyperdrive_starboard",
            Some("res://assets/kits/platinum_dove/hyperdrive_turbine.kit.json"),
            [4.4, 0.0, 22.0],
            -90.0,
            &["hyperdrive", "turbine"],
        ),
        make_placement(
            "npc_aegis11_mech",
            "engine_hyperdrive_room",
            AreaPlacementKind::Npc,
            "mech_pegas",
            Some("res://assets/personas/pegas.mech.json"),
            [0.0, 0.0, 21.8],
            180.0,
            &["companion", "mech", "ventral_drop_bay", "npc"],
        ),
        make_placement(
            "placeable_ventral_drop_hatch",
            "engine_hyperdrive_room",
            AreaPlacementKind::Trigger,
            "mech_pegas",
            Some("res://assets/kits/platinum_dove/ventral_drop_hatch.kit.json"),
            [0.0, 0.0, 22.6],
            0.0,
            &["ventral_drop_bay", "interactive"],
        ),
        // --- Room 7: port_corridor ---
        make_placement(
            "door_port_ring_bulkhead",
            "port_corridor",
            AreaPlacementKind::Door,
            "door_port_ring_bulkhead",
            Some("res://assets/kits/platinum_dove/ring_bulkhead_door.kit.json"),
            [-7.6, 0.0, 0.0],
            90.0,
            &["door", "bulkhead"],
        ),
        // --- Room 8: medical_bay ---
        med_tank,
        make_placement(
            "placeable_med_bed",
            "medical_bay",
            AreaPlacementKind::Placeable,
            "placeable_med_bed",
            Some("res://assets/kits/platinum_dove/med_bed.kit.json"),
            [-8.4, 0.0, -11.8],
            180.0,
            &["medbay", "med_bed"],
        ),
        make_placement(
            "wp_medbay_quiet_corner",
            "medical_bay",
            AreaPlacementKind::Waypoint,
            "wp_medbay_quiet_corner",
            None,
            [-13.2, 0.0, -8.2],
            -45.0,
            &["companion_conversation", "quiet_corner"],
        ),
        // --- Room 9: port_dormitory ---
        make_placement(
            "wp_bunk_star_light",
            "port_dormitory",
            AreaPlacementKind::Waypoint,
            "hero_stage",
            None,
            [-18.6, 0.0, -4.2],
            90.0,
            &["bunk", "quarters"],
        ),
        make_placement(
            "npc_cassidy_bunk",
            "port_dormitory",
            AreaPlacementKind::Npc,
            "band_kimber",
            Some("res://assets/personas/cassidy.persona.json"),
            [-18.2, 0.0, -0.6],
            90.0,
            &["companion", "bandmate", "npc"],
        ),
        make_placement(
            "npc_nadia_bunk",
            "port_dormitory",
            AreaPlacementKind::Npc,
            "band_aja",
            Some("res://assets/personas/nadia.persona.json"),
            [-18.2, 0.0, 3.0],
            90.0,
            &["companion", "bandmate", "npc"],
        ),
        make_placement(
            "npc_tessa_bunk",
            "port_dormitory",
            AreaPlacementKind::Npc,
            "band_shana",
            Some("res://assets/personas/tessa.persona.json"),
            [-18.2, 0.0, 6.6],
            90.0,
            &["companion", "bandmate", "npc"],
        ),
        wardrobe,
        make_placement(
            "loot_crew_footlocker",
            "port_dormitory",
            AreaPlacementKind::LootContainer,
            "loot_crew_footlocker",
            Some("res://assets/kits/platinum_dove/tour_case_locker.kit.json"),
            [-13.6, 0.0, -4.4],
            -45.0,
            &["storage", "stash"],
        ),
        // --- Room 10: starboard_corridor ---
        make_placement(
            "door_starboard_ring_bulkhead",
            "starboard_corridor",
            AreaPlacementKind::Door,
            "door_starboard_ring_bulkhead",
            Some("res://assets/kits/platinum_dove/ring_bulkhead_door.kit.json"),
            [7.6, 0.0, 0.0],
            -90.0,
            &["door", "bulkhead"],
        ),
        // --- Room 11: starboard_lounge_workbench ---
        workbench,
        make_placement(
            "placeable_vibe_sparring_mat",
            "starboard_lounge_workbench",
            AreaPlacementKind::Placeable,
            "force_name",
            Some("res://assets/kits/platinum_dove/vibe_sparring_mat.kit.json"),
            [10.0, 0.0, -10.5],
            0.0,
            &["sparring_mat", "vibe_training", "interactive"],
        ),
        make_placement(
            "placeable_starboard_holo_projector",
            "starboard_lounge_workbench",
            AreaPlacementKind::Placeable,
            "ai_synergy",
            Some("res://assets/kits/platinum_dove/holo_projector.kit.json"),
            [7.4, 0.0, -13.6],
            135.0,
            &["echo_os", "holo_projector", "interactive"],
        ),
        holding_door,
        make_placement(
            "npc_static9_guard",
            "starboard_lounge_workbench",
            AreaPlacementKind::Npc,
            "bot_hk",
            Some("res://assets/personas/static9.bot.json"),
            [15.4, 0.0, -8.8],
            -120.0,
            &["companion", "droid", "npc"],
        ),
        // --- Room 12: cargo_hold ---
        bramble_npc,
        make_placement(
            "placeable_bramble_signal_drums",
            "cargo_hold",
            AreaPlacementKind::Placeable,
            "placeable_bramble_signal_drums",
            Some("res://assets/kits/waldaria/sasquatch_signal_drums.kit.json"),
            [18.4, 0.0, 5.2],
            -90.0,
            &["signal_drums", "sasquatch", "interactive"],
        ),
        make_placement(
            "placeable_chime_fabricator_gallery",
            "cargo_hold",
            AreaPlacementKind::Placeable,
            "bot_mutan",
            Some("res://assets/kits/platinum_dove/fabricator_diorama_gallery.kit.json"),
            [14.2, 0.0, -3.5],
            180.0,
            &["fabricator", "diorama_gallery", "interactive"],
        ),
        smuggler_hatch,
        make_placement(
            "loot_cargo_crates",
            "cargo_hold",
            AreaPlacementKind::LootContainer,
            "loot_cargo_crates",
            Some("res://assets/kits/platinum_dove/cargo_crate_stack.kit.json"),
            [18.2, 0.0, -1.8],
            -90.0,
            &["cargo", "crates", "loot"],
        ),
    ]
}

// ============================================================================
// 2. Real `foreplay-polyamour` Procedural Architectural Geometry Builder
// ============================================================================

/// Generates the full procedural `foreplay-polyamour` architectural shell and hero
/// assemblies for **The Platinum Dove** (10 manifold, watertight sub-assemblies + `SopDag`
/// cargo bay crates), triangulates them, and validates every shell with [`HalfEdgeMesh`].
pub fn build_platinum_dove_procedural_geometry() -> PlatinumDoveInteriorGeometry {
    let (cargo_crates_mesh, sop_dag_nodes_cooked) = build_cargo_crates_via_sop_dag();

    let raw_parts: Vec<(&str, &str, PolyMesh)> = vec![
        (
            "main_hold_octagonal_pit",
            "main_hold",
            build_main_hold_octagonal_pit_shell(),
        ),
        (
            "vibe_map_pedestal",
            "main_hold",
            build_vibe_map_pedestal_mesh(),
        ),
        (
            "corridor_bulkhead_ribs",
            "bow_security_corridor",
            build_corridor_bulkhead_ribs_mesh(),
        ),
        (
            "cockpit_canopy_frame",
            "cockpit_bridge",
            build_cockpit_canopy_frame_mesh(),
        ),
        (
            "boarding_ramp_and_turret_shaft",
            "boarding_airlock",
            build_boarding_ramp_and_turret_shaft_mesh(),
        ),
        (
            "roof_turret_pod_assembly",
            "roof_turret_pods",
            build_roof_turret_pod_mesh(),
        ),
        (
            "hyperdrive_turbines_and_drop_bay",
            "engine_hyperdrive_room",
            build_hyperdrive_and_drop_bay_mesh(),
        ),
        (
            "starboard_workbench_and_holding_alcove",
            "starboard_lounge_workbench",
            build_starboard_workbench_and_holding_mesh(),
        ),
        (
            "medbay_kolto_tank_and_dorm_bunks",
            "medical_bay",
            build_medbay_and_dormitory_mesh(),
        ),
        (
            "cargo_hold_diorama_and_smuggler_hatch",
            "cargo_hold",
            build_cargo_hold_hero_props_mesh(cargo_crates_mesh),
        ),
    ];

    let mut combined_mesh = PolyMesh::new();
    let mut parts = Vec::with_capacity(raw_parts.len());
    let mut part_stats = Vec::with_capacity(raw_parts.len());

    for (name, room_id, mesh) in raw_parts {
        let he = HalfEdgeMesh::from_polymesh(&mesh);
        let tri = mesh.triangulate();
        let (bmin, bmax) = mesh.bounding_box();
        part_stats.push(ProceduralPartStats {
            name: name.to_string(),
            room_id: room_id.to_string(),
            vertex_count: mesh.positions.len(),
            face_count: mesh.faces.len(),
            triangle_count: tri.indices.len() / 3,
            is_manifold: he.is_manifold(),
            boundary_edge_count: he.boundary_edges().len(),
            bounds_min: bmin.to_array(),
            bounds_max: bmax.to_array(),
        });
        append_mesh(&mut combined_mesh, &mesh);
        parts.push((name.to_string(), room_id.to_string(), mesh));
    }

    let combined_he = HalfEdgeMesh::from_polymesh(&combined_mesh);
    let triangulated = combined_mesh.triangulate();
    let (bmin, bmax) = combined_mesh.bounding_box();

    let report = PlatinumDoveGeometryReport {
        part_count: parts.len(),
        vertex_count: combined_mesh.positions.len(),
        face_count: combined_mesh.faces.len(),
        triangle_count: triangulated.indices.len() / 3,
        is_manifold: combined_he.is_manifold(),
        boundary_edge_count: combined_he.boundary_edges().len(),
        bounds_min: bmin.to_array(),
        bounds_max: bmax.to_array(),
        sop_dag_nodes_cooked,
        parts: part_stats,
    };

    PlatinumDoveInteriorGeometry {
        combined_mesh,
        triangulated,
        parts,
        report,
    }
}

/// Exports the full procedural **Platinum Dove** interior mesh to Wavefront OBJ via
/// `foreplay_polyamour::export_obj`.
pub fn export_platinum_dove_mesh_obj() -> String {
    let geo = build_platinum_dove_procedural_geometry();
    export_obj(&geo.combined_mesh)
}

/// Builds the complete watertight, 2-manifold (`boundary_edge_count == 0`) architectural
/// **enclosed starship cabin shell** (perimeter bulkhead walls, bevelled room doorway headers,
/// structural ceiling deck slabs, and emissive ceiling light strips across all 12 rooms).
///
/// Leaving the bow panoramic cockpit glass open to the starfield ensures looking forward from
/// the Main Hold or Cockpit Bridge frames the cosmos naturally while completely eliminating
/// any open-top dollhouse appearance.
pub fn build_enclosed_cabin_shell() -> PolyMesh {
    build_enclosed_cabin_shell_cutaway(false)
}

/// Builds the watertight enclosed starship cabin shell with an optional cutaway (`cutaway_open_se`):
/// - `false`: 100% enclosed interior cabin (ceilings + all perimeter bulkheads) for live third-person
///   playthroughs and interior camera shots.
/// - `true`: Keeps all far bulkheads, main-hold ceiling vault, cockpit canopy, and glowing light
///   strips intact while lifting only the south-east upper ceiling slab for dramatic 3/4 cutaways.
pub fn build_enclosed_cabin_shell_cutaway(cutaway_open_se: bool) -> PolyMesh {
    let mut out = PolyMesh::new();

    fn push_wall(out: &mut PolyMesh, center: Vec3, size: Vec3, yaw_deg: f32, mat: u16) {
        let b = build_box_mesh(center, size, yaw_deg, mat);
        append_mesh(out, &b);
    }

    // 1. Main Hold upper vault dome cap & coffered emissive light ring (y = 4.05..4.35)
    let hold_cap = octagon_vertices_xz(4.45);
    let dome_slab = build_prism_from_polygon_xz(&hold_cap, 4.02, 4.32, MAT_PLATINUM_HULL);
    append_mesh(&mut out, &dome_slab);
    let mut ceiling_halo = primitive_torus(3.45, 0.08, 24, 8);
    set_material_all(&mut ceiling_halo, MAT_HOLO_CYAN);
    transform_mesh(&mut ceiling_halo, Vec3::new(0.0, 3.96, 0.0), 0.0, Vec3::ONE);
    append_mesh(&mut out, &ceiling_halo);
    let mut ceiling_amber_halo = primitive_torus(2.25, 0.06, 20, 8);
    set_material_all(&mut ceiling_amber_halo, MAT_EMISSIVE_AMBER);
    transform_mesh(
        &mut ceiling_amber_halo,
        Vec3::new(0.0, 3.98, 0.0),
        0.0,
        Vec3::ONE,
    );
    append_mesh(&mut out, &ceiling_amber_halo);

    // 2. Bow Security Corridor & Cockpit Bridge ceilings + overhead light strips
    push_wall(
        &mut out,
        Vec3::new(0.0, 3.45, -11.5),
        Vec3::new(6.8, 0.28, 8.2),
        0.0,
        MAT_PLATINUM_HULL,
    );
    push_wall(
        &mut out,
        Vec3::new(0.0, 3.48, -18.0),
        Vec3::new(10.8, 0.28, 5.2),
        0.0,
        MAT_PLATINUM_HULL,
    );
    push_wall(
        &mut out,
        Vec3::new(0.0, 3.30, -18.2),
        Vec3::new(0.36, 0.08, 4.2),
        0.0,
        MAT_HOLO_CYAN,
    );

    // 3. Medical Bay (NW: x in [-15.5, -5.5], z in [-15.0, -6.0]) perimeter bulkheads + lights
    push_wall(&mut out, Vec3::new(-10.5, 1.85, -15.15), Vec3::new(10.4, 3.7, 0.32), 0.0, MAT_PLATINUM_HULL);
    push_wall(&mut out, Vec3::new(-15.65, 1.85, -10.5), Vec3::new(0.32, 3.7, 9.4), 0.0, MAT_PLATINUM_HULL);
    push_wall(&mut out, Vec3::new(-5.35, 1.85, -10.5), Vec3::new(0.32, 3.7, 9.4), 0.0, MAT_PLATINUM_HULL);
    push_wall(&mut out, Vec3::new(-10.5, 3.35, -10.5), Vec3::new(4.8, 0.08, 0.28), 0.0, MAT_HOLO_CYAN);
    push_wall(&mut out, Vec3::new(-15.35, 1.15, -10.5), Vec3::new(0.08, 0.09, 7.6), 0.0, MAT_EMISSIVE_AMBER);
    if !cutaway_open_se {
        push_wall(&mut out, Vec3::new(-10.5, 3.75, -10.5), Vec3::new(10.6, 0.28, 9.4), 0.0, MAT_PLATINUM_HULL);
    }

    // 4. Port Dormitory (W: x in [-20.5, -11.5], z in [-6.0, 9.0]) perimeter bulkheads + warm accents
    push_wall(&mut out, Vec3::new(-20.65, 1.85, 1.5), Vec3::new(0.34, 3.7, 15.4), 0.0, MAT_PLATINUM_HULL);
    push_wall(&mut out, Vec3::new(-16.0, 1.85, -6.15), Vec3::new(9.4, 3.7, 0.32), 0.0, MAT_PLATINUM_HULL);
    push_wall(&mut out, Vec3::new(-16.0, 1.85, 9.15), Vec3::new(9.4, 3.7, 0.32), 0.0, MAT_PLATINUM_HULL);
    push_wall(&mut out, Vec3::new(-16.0, 3.35, 1.5), Vec3::new(0.28, 0.08, 12.0), 0.0, MAT_EMISSIVE_AMBER);
    if !cutaway_open_se {
        push_wall(&mut out, Vec3::new(-16.0, 3.75, 1.5), Vec3::new(9.6, 0.28, 15.4), 0.0, MAT_PLATINUM_HULL);
    }

    // 5. Starboard Lounge & Workbench (NE: x in [5.5, 19.5], z in [-15.0, -6.0])
    push_wall(&mut out, Vec3::new(12.5, 1.85, -15.15), Vec3::new(14.4, 3.7, 0.32), 0.0, MAT_PLATINUM_HULL);
    push_wall(&mut out, Vec3::new(19.65, 1.85, -10.5), Vec3::new(0.34, 3.7, 9.4), 0.0, MAT_PLATINUM_HULL);
    push_wall(&mut out, Vec3::new(5.35, 1.85, -10.5), Vec3::new(0.32, 3.7, 9.4), 0.0, MAT_PLATINUM_HULL);
    push_wall(&mut out, Vec3::new(12.5, 3.35, -10.5), Vec3::new(9.0, 0.08, 0.30), 0.0, MAT_HOLO_CYAN);
    push_wall(&mut out, Vec3::new(12.5, 1.20, -14.85), Vec3::new(12.0, 0.09, 0.08), 0.0, MAT_EMISSIVE_AMBER);
    if !cutaway_open_se {
        push_wall(&mut out, Vec3::new(12.5, 3.75, -10.5), Vec3::new(14.6, 0.28, 9.4), 0.0, MAT_PLATINUM_HULL);
    }

    // 6. Cargo Hold (SE: x in [11.5, 20.5], z in [-6.0, 11.0])
    push_wall(&mut out, Vec3::new(20.65, 1.95, 2.5), Vec3::new(0.34, 3.9, 17.4), 0.0, MAT_PLATINUM_HULL);
    push_wall(&mut out, Vec3::new(16.0, 1.95, 11.15), Vec3::new(9.4, 3.9, 0.32), 0.0, MAT_PLATINUM_HULL);
    push_wall(&mut out, Vec3::new(16.0, 3.55, 2.5), Vec3::new(0.32, 0.08, 13.5), 0.0, MAT_EMISSIVE_AMBER);
    if !cutaway_open_se {
        push_wall(&mut out, Vec3::new(16.0, 3.95, 2.5), Vec3::new(9.6, 0.28, 17.4), 0.0, MAT_PLATINUM_HULL);
    }

    // 7. Engine Hyperdrive Room (S: x in [-6.5, 6.5], z in [15.5, 24.5])
    push_wall(&mut out, Vec3::new(0.0, 2.15, 24.65), Vec3::new(13.4, 4.3, 0.36), 0.0, MAT_PLATINUM_HULL);
    push_wall(&mut out, Vec3::new(-6.65, 2.15, 20.0), Vec3::new(0.34, 4.3, 9.4), 0.0, MAT_PLATINUM_HULL);
    push_wall(&mut out, Vec3::new(6.65, 2.15, 20.0), Vec3::new(0.34, 4.3, 9.4), 0.0, MAT_PLATINUM_HULL);
    push_wall(&mut out, Vec3::new(0.0, 3.95, 20.0), Vec3::new(8.2, 0.09, 0.32), 0.0, MAT_HOLO_CYAN);
    push_wall(&mut out, Vec3::new(0.0, 1.25, 24.32), Vec3::new(10.8, 0.10, 0.09), 0.0, MAT_EMISSIVE_AMBER);
    if !cutaway_open_se {
        push_wall(&mut out, Vec3::new(0.0, 4.35, 20.0), Vec3::new(13.6, 0.30, 9.4), 0.0, MAT_PLATINUM_HULL);
    }

    // 8. Boarding Airlock & Side Corridors ceilings + bevelled doorway lintels
    push_wall(&mut out, Vec3::new(4.65, 1.85, 12.8), Vec3::new(0.32, 3.7, 5.4), 0.0, MAT_PLATINUM_HULL);
    let mut engine_door = build_chamfered_rib_arch(2.65, 3.45, 0.38, 0.42, MAT_CHROME_ACCENT);
    transform_mesh(&mut engine_door, Vec3::new(0.0, 0.0, 15.5), 0.0, Vec3::ONE);
    append_mesh(&mut out, &engine_door);

    if !cutaway_open_se {
        push_wall(&mut out, Vec3::new(-9.5, 3.55, 1.8), Vec3::new(4.4, 0.28, 16.4), 0.0, MAT_PLATINUM_HULL);
        push_wall(&mut out, Vec3::new(9.5, 3.55, 1.8), Vec3::new(4.4, 0.28, 16.4), 0.0, MAT_PLATINUM_HULL);
        push_wall(&mut out, Vec3::new(0.0, 3.85, 8.8), Vec3::new(9.4, 0.28, 2.8), 0.0, MAT_PLATINUM_HULL);
        push_wall(&mut out, Vec3::new(0.0, 3.85, 14.3), Vec3::new(9.4, 0.28, 2.8), 0.0, MAT_PLATINUM_HULL);
    }

    out
}

// ============================================================================
// Sub-Assembly 1: Octagonal Main Hold Sunken Pit, Rehearsal Benches & Portals
// ============================================================================

fn build_main_hold_octagonal_pit_shell() -> PolyMesh {
    let mut out = PolyMesh::new();

    let outer = octagon_vertices_xz(MAIN_HOLD_APOTHEM);
    let rim = octagon_vertices_xz(MAIN_HOLD_RIM_APOTHEM);
    let pit = octagon_vertices_xz(MAIN_HOLD_PIT_APOTHEM);

    // 1. Outer octagonal deck collar slab (y = -0.45 .. 0.0)
    let outer_ring = build_annular_extrusion_xz(&outer, &rim, -0.45, 0.0, MAT_DECK_PLATE);
    append_mesh(&mut out, &outer_ring);

    // 2. Sunken octagonal center pit slab (y = -0.60 .. -0.35)
    let pit_floor = build_prism_from_polygon_xz(&pit, -0.60, MAIN_HOLD_PIT_Y, MAT_LOUNGE_CARPET);
    append_mesh(&mut out, &pit_floor);

    // 3. Stepped octagonal chamfer curb transitioning from rim (y = 0.0) to pit (y = -0.35)
    let step_mid = octagon_vertices_xz((MAIN_HOLD_RIM_APOTHEM + MAIN_HOLD_PIT_APOTHEM) * 0.5);
    let step_upper = build_annular_extrusion_xz(&rim, &step_mid, -0.48, -0.14, MAT_PLATINUM_HULL);
    let step_lower =
        build_annular_extrusion_xz(&step_mid, &pit, -0.54, MAIN_HOLD_PIT_Y + 0.06, MAT_PLATINUM_HULL);
    append_mesh(&mut out, &step_upper);
    append_mesh(&mut out, &step_lower);

    // 4. Overhead octagonal coffered ceiling ring (y = 3.70 .. 4.15)
    let ceil_inner = octagon_vertices_xz(4.2);
    let ceil_ring = build_annular_extrusion_xz(&outer, &ceil_inner, 3.70, 4.15, MAT_PLATINUM_HULL);
    append_mesh(&mut out, &ceil_ring);

    // 4b. Eight arched structural ceiling ribs + recessed warm-amber pit rim accent lights
    for i in 0..8 {
        let next = (i + 1) % 8;
        let p_out = Vec3::new(outer[i].0, 0.0, outer[i].1);
        let p_next = Vec3::new(outer[next].0, 0.0, outer[next].1);
        let mid_out = (p_out + p_next) * 0.5;
        let dir_in = Vec3::new(-mid_out.x, 0.0, -mid_out.z).normalize_or_zero();

        // Structural corner pier + arched ceiling rib rising from outer corner to ceiling ring
        let corner_dir = Vec3::new(-p_out.x, 0.0, -p_out.z).normalize_or_zero();
        let rib_pts = [
            Vec3::new(p_out.x, 0.0, p_out.z) + corner_dir * 0.14,
            Vec3::new(p_out.x, 2.35, p_out.z) + corner_dir * 0.22,
            Vec3::new(p_out.x, 3.55, p_out.z) + corner_dir * 0.95,
            Vec3::new(p_out.x, 3.88, p_out.z) + corner_dir * 2.95,
        ];
        let ceil_rib = build_swept_tube(&rib_pts, 0.14, 6, false, MAT_CHROME_ACCENT);
        append_mesh(&mut out, &ceil_rib);

        // Warm amber deck accent strip embedded along the sunken pit rim
        let r0 = Vec3::new(rim[i].0, -0.02, rim[i].1);
        let r1 = Vec3::new(rim[next].0, -0.02, rim[next].1);
        let r_mid = (r0 + r1) * 0.5;
        let r_len = r0.distance(r1) * 0.72;
        let r_yaw = (r1.x - r0.x).atan2(r1.z - r0.z).to_degrees();
        let amber_strip = build_box_mesh(
            r_mid + Vec3::Y * 0.04,
            Vec3::new(0.08, 0.06, r_len),
            r_yaw,
            MAT_EMISSIVE_AMBER,
        );
        append_mesh(&mut out, &amber_strip);

        // Solid architectural diagonal bulkhead walls on NE, NW, SE, SW octagonal facets (odd i)
        if i % 2 == 1 {
            let wall_len = p_out.distance(p_next);
            let wall_yaw = (p_next.x - p_out.x).atan2(p_next.z - p_out.z).to_degrees();
            // Main brushed-titanium bulkhead wall (watertight box)
            let wall = build_box_mesh(
                mid_out - dir_in * 0.18 + Vec3::Y * 1.92,
                Vec3::new(0.36, 3.84, wall_len + 0.20),
                wall_yaw,
                MAT_PLATINUM_HULL,
            );
            append_mesh(&mut out, &wall);

            // Recessed lower dark deck-plate wainscoting panel
            let wainscot = build_box_mesh(
                mid_out + dir_in * 0.04 + Vec3::Y * 0.58,
                Vec3::new(0.10, 1.05, wall_len * 0.82),
                wall_yaw,
                MAT_DECK_PLATE,
            );
            append_mesh(&mut out, &wainscot);

            // Warm amber bulkhead cove accent light bar (mid-height horizontal sconce)
            let wall_sconce = build_box_mesh(
                mid_out + dir_in * 0.08 + Vec3::Y * 1.24,
                Vec3::new(0.08, 0.10, wall_len * 0.72),
                wall_yaw,
                MAT_EMISSIVE_AMBER,
            );
            append_mesh(&mut out, &wall_sconce);

            // Overhead cyan ceiling cove light strip
            let ceil_light = build_box_mesh(
                mid_out + dir_in * 0.55 + Vec3::Y * 3.64,
                Vec3::new(0.12, 0.08, wall_len * 0.68),
                wall_yaw,
                MAT_HOLO_CYAN,
            );
            append_mesh(&mut out, &ceil_light);
        }
    }

    // 5. Four curved/angled rehearsal seating benches around the diagonal pit facets
    for diag_idx in [1usize, 3, 5, 7] {
        let angle = diag_idx as f32 * (TAU / 8.0);
        let bench = build_rehearsal_bench_arc(4.25, angle - 0.34, angle + 0.34, 6);
        append_mesh(&mut out, &bench);
    }

    // 6. Four chamfered cardinal bulkhead portal frames (North, South, West, East) + illuminated headers
    let cardinal_portals = [
        (Vec3::new(0.0, 0.0, -7.35), 0.0f32),
        (Vec3::new(0.0, 0.0, 7.35), 180.0f32),
        (Vec3::new(-7.35, 0.0, 0.0), 90.0f32),
        (Vec3::new(7.35, 0.0, 0.0), -90.0f32),
    ];
    let base_portal = build_chamfered_rib_arch(2.75, 3.55, 0.42, 0.46, MAT_PLATINUM_HULL);
    let portal_trim = build_chamfered_rib_arch(2.58, 3.42, 0.14, 0.54, MAT_CHROME_ACCENT);
    for (pos, yaw) in cardinal_portals {
        let mut p = base_portal.clone();
        transform_mesh(&mut p, pos, yaw, Vec3::ONE);
        append_mesh(&mut out, &p);

        let mut tr = portal_trim.clone();
        transform_mesh(&mut tr, pos, yaw, Vec3::ONE);
        append_mesh(&mut out, &tr);

        let header_light = build_box_mesh(
            pos + Vec3::Y * 3.42,
            Vec3::new(2.2, 0.09, 0.58),
            yaw,
            MAT_EMISSIVE_AMBER,
        );
        append_mesh(&mut out, &header_light);
    }

    out
}

/// Builds a closed, 2-manifold curved rehearsal lounge bench (seat + backrest) sweeping
/// across `[angle_start..angle_end]` at radius `radius` around the sunken pit.
fn build_rehearsal_bench_arc(
    radius: f32,
    angle_start: f32,
    angle_end: f32,
    segments: usize,
) -> PolyMesh {
    // 6-point L-shaped cross-section in local (radial_outward, height) coordinates
    let section_ru: [(f32, f32); 6] = [
        (-0.32, 0.0),
        (0.32, 0.0),
        (0.32, 0.88),
        (0.14, 0.88),
        (0.14, 0.46),
        (-0.32, 0.46),
    ];

    let mut rings = Vec::with_capacity(segments + 1);
    for s in 0..=segments {
        let t = s as f32 / segments as f32;
        let theta = angle_start + (angle_end - angle_start) * t;
        let radial = Vec3::new(theta.cos(), 0.0, -theta.sin());
        let ring: Vec<Vec3> = section_ru
            .iter()
            .map(|&(dr, y)| radial * (radius + dr) + Vec3::Y * y)
            .collect();
        rings.push(ring);
    }
    build_swept_closed_profile(&rings, false, false, MAT_WARM_WOOD)
}

// ============================================================================
// Sub-Assembly 2: Glowing 3D Vibe-Map Pedestal
// ============================================================================

fn build_vibe_map_pedestal_mesh() -> PolyMesh {
    let mut out = PolyMesh::new();

    // Stepped octagonal pedestal forged via inset_faces + extrude_faces
    let mut base = primitive_cylinder(1.38, 0.30, 8);
    set_material_all(&mut base, MAT_PLATINUM_HULL);
    // Top cap is face index 0 in primitive_cylinder
    inset_faces(&mut base, &[0], 0.32, 0.0);
    extrude_faces(&mut base, &[0], 0.56);
    inset_faces(&mut base, &[0], 0.16, -0.06);
    transform_mesh(
        &mut base,
        Vec3::new(0.0, MAIN_HOLD_PIT_Y + 0.15, 0.0),
        22.5,
        Vec3::ONE,
    );
    append_mesh(&mut out, &base);

    // Glowing cyan holo-emitter torus rim around the console waist
    let mut emitter_ring = primitive_torus(1.06, 0.075, 24, 10);
    set_material_all(&mut emitter_ring, MAT_HOLO_CYAN);
    transform_mesh(
        &mut emitter_ring,
        Vec3::new(0.0, MAIN_HOLD_PIT_Y + 0.96, 0.0),
        0.0,
        Vec3::ONE,
    );
    append_mesh(&mut out, &emitter_ring);

    // Floating holographic galaxy orbital rings + central star prism
    let mut orbit_a = primitive_torus(0.78, 0.028, 24, 8);
    set_material_all(&mut orbit_a, MAT_HOLO_CYAN);
    rotate_mesh_x(&mut orbit_a, 24.0);
    transform_mesh(
        &mut orbit_a,
        Vec3::new(0.0, MAIN_HOLD_PIT_Y + 1.62, 0.0),
        18.0,
        Vec3::ONE,
    );
    append_mesh(&mut out, &orbit_a);

    let mut orbit_b = primitive_torus(0.56, 0.024, 20, 8);
    set_material_all(&mut orbit_b, MAT_HOLO_CYAN);
    rotate_mesh_x(&mut orbit_b, -32.0);
    transform_mesh(
        &mut orbit_b,
        Vec3::new(0.0, MAIN_HOLD_PIT_Y + 1.62, 0.0),
        -40.0,
        Vec3::ONE,
    );
    append_mesh(&mut out, &orbit_b);

    let mut core_prism = primitive_ico_sphere(0.24, 1);
    set_material_all(&mut core_prism, MAT_HOLO_CYAN);
    transform_mesh(
        &mut core_prism,
        Vec3::new(0.0, MAIN_HOLD_PIT_Y + 1.62, 0.0),
        0.0,
        Vec3::ONE,
    );
    append_mesh(&mut out, &core_prism);

    // Translucent holographic projection beam cone rising from the emitter ring
    let beam_rings = [
        (0.92_f32, MAIN_HOLD_PIT_Y + 0.96),
        (0.36_f32, MAIN_HOLD_PIT_Y + 1.56),
        (0.84_f32, MAIN_HOLD_PIT_Y + 2.55),
    ];
    let beam_sides = 16usize;
    let swept_beam: Vec<Vec<Vec3>> = beam_rings
        .iter()
        .map(|&(rad, y)| {
            (0..beam_sides)
                .map(|s| {
                    let th = TAU * (s as f32 / beam_sides as f32);
                    Vec3::new(rad * th.cos(), y, rad * th.sin())
                })
                .collect()
        })
        .collect();
    let holo_beam = build_swept_closed_profile(&swept_beam, false, true, MAT_CANOPY_GLASS);
    append_mesh(&mut out, &holo_beam);

    // Six miniature holographic planet nodes orbiting the galaxy chart
    for i in 0..6 {
        let ang = TAU * (i as f32 / 6.0) + 0.35;
        let r = 0.52 + 0.30 * ((i % 3) as f32 * 0.5);
        let y = MAIN_HOLD_PIT_Y + 1.48 + 0.34 * ((i as f32 * 1.1).sin());
        let mut node = primitive_ico_sphere(0.065, 1);
        set_material_all(
            &mut node,
            if i % 2 == 0 {
                MAT_HOLO_CYAN
            } else {
                MAT_EMISSIVE_AMBER
            },
        );
        transform_mesh(
            &mut node,
            Vec3::new(r * ang.cos(), y, r * ang.sin()),
            0.0,
            Vec3::ONE,
        );
        append_mesh(&mut out, &node);
    }

    out
}

// ============================================================================
// Sub-Assembly 3: Chamfered Ebon-Hawk Corridor Bulkhead Ribs (Array + Mirror)
// ============================================================================

fn build_corridor_bulkhead_ribs_mesh() -> PolyMesh {
    let mut out = PolyMesh::new();

    // 1. Bow Security Corridor: 4 chamfered octagonal ribs arrayed along -Z
    let mut bow_rib = build_chamfered_rib_arch(2.95, 3.25, 0.34, 0.38, MAT_PLATINUM_HULL);
    transform_mesh(&mut bow_rib, Vec3::new(0.0, 0.0, -8.5), 0.0, Vec3::ONE);
    let bow_array = apply_modifier(
        &bow_rib,
        &PolyModifier::Array {
            count: 4,
            relative_offset: Vec3::ZERO,
            constant_offset: Vec3::new(0.0, 0.0, -2.1),
        },
    );
    append_mesh(&mut out, &bow_array);

    // 2. Port Corridor spine (5 ribs) + aft curved dogleg (2 angled ribs), then mirrored across X
    //    via PolyModifier::Mirror to create the exact symmetric Starboard Corridor ribs!
    let mut port_rib = build_chamfered_rib_arch(2.05, 3.20, 0.30, 0.34, MAT_PLATINUM_HULL);
    transform_mesh(&mut port_rib, Vec3::new(-9.5, 0.0, -4.8), 0.0, Vec3::ONE);
    let mut port_wing = apply_modifier(
        &port_rib,
        &PolyModifier::Array {
            count: 5,
            relative_offset: Vec3::ZERO,
            constant_offset: Vec3::new(0.0, 0.0, 2.8),
        },
    );

    // Two aft connector ribs curving from port_corridor into boarding_airlock
    for &(pos, yaw) in &[
        (Vec3::new(-8.4, 0.0, 8.8), 65.0f32),
        (Vec3::new(-5.6, 0.0, 8.8), 90.0f32),
    ] {
        let mut connector = build_chamfered_rib_arch(1.45, 3.15, 0.28, 0.32, MAT_PLATINUM_HULL);
        transform_mesh(&mut connector, pos, yaw, Vec3::ONE);
        append_mesh(&mut port_wing, &connector);
    }

    let both_wings = apply_modifier(
        &port_wing,
        &PolyModifier::Mirror {
            axis_x: true,
            axis_y: false,
            axis_z: false,
            merge_distance: 0.0,
        },
    );
    append_mesh(&mut out, &both_wings);

    // 3. Echo-OS holo-console plinth & Bow Security Locker inside bow_security_corridor
    let mut echo_pedestal = primitive_cube(0.9);
    set_material_all(&mut echo_pedestal, MAT_CHROME_ACCENT);
    bevel_edges(&mut echo_pedestal, 0.08, 1);
    transform_mesh(
        &mut echo_pedestal,
        Vec3::new(-2.2, 0.55, -11.5),
        0.0,
        Vec3::new(0.75, 1.2, 1.3),
    );
    append_mesh(&mut out, &echo_pedestal);

    let mut sec_locker = primitive_cube(1.0);
    set_material_all(&mut sec_locker, MAT_PLATINUM_HULL);
    bevel_edges(&mut sec_locker, 0.06, 1);
    transform_mesh(
        &mut sec_locker,
        Vec3::new(2.35, 1.05, -12.0),
        0.0,
        Vec3::new(0.65, 2.1, 1.15),
    );
    append_mesh(&mut out, &sec_locker);

    // 4. Watertight Bow Security Corridor side bulkhead walls, overhead ceiling light strip & warm deck rails
    for &side_x in &[-3.25_f32, 3.25_f32] {
        let side_wall = build_box_mesh(
            Vec3::new(side_x, 1.72, -11.5),
            Vec3::new(0.28, 3.44, 8.1),
            0.0,
            MAT_PLATINUM_HULL,
        );
        append_mesh(&mut out, &side_wall);

        let amber_rail = build_box_mesh(
            Vec3::new(side_x * 0.92, 0.22, -11.5),
            Vec3::new(0.08, 0.08, 7.6),
            0.0,
            MAT_EMISSIVE_AMBER,
        );
        append_mesh(&mut out, &amber_rail);
    }
    let bow_ceil_strip = build_box_mesh(
        Vec3::new(0.0, 3.26, -11.5),
        Vec3::new(0.42, 0.08, 7.4),
        0.0,
        MAT_HOLO_CYAN,
    );
    append_mesh(&mut out, &bow_ceil_strip);

    // 5. Overhead cyan ceiling light strips along Port & Starboard ring corridors
    for &corr_x in &[-9.5_f32, 9.5_f32] {
        let strip = build_box_mesh(
            Vec3::new(corr_x, 3.22, 0.8),
            Vec3::new(0.32, 0.08, 11.8),
            0.0,
            MAT_HOLO_CYAN,
        );
        append_mesh(&mut out, &strip);
    }

    out
}

// ============================================================================
// Sub-Assembly 4: Panoramic Curved Cockpit Canopy Frame & Command Seats
// ============================================================================

fn build_cockpit_canopy_frame_mesh() -> PolyMesh {
    let mut out = PolyMesh::new();

    // 1. Curved wraparound lower coaming / wraparound nav console desk (semicircular bow arc)
    let mut console_rings = Vec::new();
    let arc_steps = 12usize;
    let desk_profile: [(f32, f32); 5] = [
        (-0.42, 0.0),
        (0.45, 0.0),
        (0.45, 0.92),
        (0.05, 1.08),
        (-0.42, 0.78),
    ];
    for s in 0..=arc_steps {
        let t = s as f32 / arc_steps as f32;
        // Sweep from West (-X) around North Bow (-Z) to East (+X)
        let theta = PI * (1.0 - t); // PI -> 0
        let cx = 4.35 * theta.cos();
        let cz = -20.4 - 4.35 * theta.sin();
        let radial = Vec3::new(theta.cos(), 0.0, -theta.sin());
        let ring: Vec<Vec3> = desk_profile
            .iter()
            .map(|&(dr, y)| Vec3::new(cx, y, cz) + radial * dr)
            .collect();
        console_rings.push(ring);
    }
    let console_desk = build_swept_closed_profile(&console_rings, false, false, MAT_PLATINUM_HULL);
    append_mesh(&mut out, &console_desk);

    // 2. Seven swept curved wraparound canopy mullion struts radiating from roof spine to coaming
    for m in 0..7 {
        let frac = m as f32 / 6.0;
        let theta = PI * (0.92 - 0.84 * frac);
        let dir_xz = Vec3::new(theta.cos(), 0.0, -theta.sin());
        let mut pts = Vec::with_capacity(7);
        for k in 0..=6 {
            let u = k as f32 / 6.0;
            // Curved aerodynamic bow profile from lower coaming up to upper cockpit brow
            let r = 4.65 - 1.55 * u * u;
            let y = 0.95 + 2.35 * (u * (PI * 0.5)).sin();
            pts.push(Vec3::new(0.0, y, -20.4) + dir_xz * r);
        }
        let mullion = build_swept_tube(&pts, 0.095, 6, false, MAT_CHROME_ACCENT);
        append_mesh(&mut out, &mullion);
    }

    // 3. Upper panoramic canopy crown arch connecting all 7 mullions
    let mut crown_pts = Vec::with_capacity(13);
    for s in 0..=12 {
        let t = s as f32 / 12.0;
        let theta = PI * (0.92 - 0.84 * t);
        crown_pts.push(Vec3::new(
            3.10 * theta.cos(),
            3.30,
            -20.4 - 3.10 * theta.sin(),
        ));
    }
    let crown_beam = build_swept_tube(&crown_pts, 0.13, 6, false, MAT_PLATINUM_HULL);
    append_mesh(&mut out, &crown_beam);

    // 3b. Horizontal curved canopy window transom mullions + glowing console instrument readouts
    for &(u_transom, mat_slot) in &[(0.42_f32, MAT_CHROME_ACCENT), (0.76_f32, MAT_CHROME_ACCENT)] {
        let mut t_pts = Vec::with_capacity(13);
        for s in 0..=12 {
            let t = s as f32 / 12.0;
            let theta = PI * (0.92 - 0.84 * t);
            let r = 4.65 - 1.55 * u_transom * u_transom;
            let y = 0.95 + 2.35 * (u_transom * (PI * 0.5)).sin();
            t_pts.push(Vec3::new(r * theta.cos(), y, -20.4 - r * theta.sin()));
        }
        let transom = build_swept_tube(&t_pts, 0.062, 6, false, mat_slot);
        append_mesh(&mut out, &transom);
    }
    // Glowing wraparound cockpit instrumentation strip (cyan & amber nav readouts)
    for (idx, &ang_frac) in [0.22_f32, 0.36, 0.50, 0.64, 0.78].iter().enumerate() {
        let theta = PI * (1.0 - ang_frac);
        let cx = 4.02 * theta.cos();
        let cz = -20.4 - 4.02 * theta.sin();
        let yaw = theta.to_degrees() - 90.0;
        let screen = build_box_mesh(
            Vec3::new(cx, 1.09, cz),
            Vec3::new(0.88, 0.07, 0.32),
            yaw,
            if idx == 2 {
                MAT_HOLO_CYAN
            } else {
                MAT_EMISSIVE_AMBER
            },
        );
        append_mesh(&mut out, &screen);
    }
    // Side cockpit bulkhead cheeks framing the aft cockpit transition into the bow corridor
    for &side in &[-1.0_f32, 1.0_f32] {
        let cheek = build_box_mesh(
            Vec3::new(side * 5.25, 1.72, -18.0),
            Vec3::new(0.32, 3.44, 5.2),
            0.0,
            MAT_PLATINUM_HULL,
        );
        append_mesh(&mut out, &cheek);
        let aft_wing = build_box_mesh(
            Vec3::new(side * 4.25, 1.72, -15.55),
            Vec3::new(2.3, 3.44, 0.34),
            0.0,
            MAT_PLATINUM_HULL,
        );
        append_mesh(&mut out, &aft_wing);
    }
    let cockpit_arch = build_chamfered_rib_arch(2.95, 3.35, 0.36, 0.42, MAT_PLATINUM_HULL);
    let mut cockpit_entry = cockpit_arch;
    transform_mesh(&mut cockpit_entry, Vec3::new(0.0, 0.0, -15.55), 0.0, Vec3::ONE);
    append_mesh(&mut out, &cockpit_entry);

    // 4. Curved panoramic viewport glass glazing panels (thin solid curved arch ribbon)
    let mut glass_rings = Vec::new();
    let glass_profile: [(f32, f32); 4] = [
        (0.0, 1.05),
        (0.06, 1.05),
        (0.06, 3.15),
        (0.0, 3.15),
    ];
    for s in 0..=10 {
        let t = s as f32 / 10.0;
        let theta = PI * (0.88 - 0.76 * t);
        let radial = Vec3::new(theta.cos(), 0.0, -theta.sin());
        let ring: Vec<Vec3> = glass_profile
            .iter()
            .map(|&(dr, y)| {
                let taper = 4.50 - 0.45 * ((y - 1.05) / 2.10);
                Vec3::new(0.0, y, -20.4) + radial * (taper + dr)
            })
            .collect();
        glass_rings.push(ring);
    }
    let canopy_glass = build_swept_closed_profile(&glass_rings, false, true, MAT_CANOPY_GLASS);
    append_mesh(&mut out, &canopy_glass);

    // 5. Pilot & Co-Pilot Command Chairs (mirrored cleanly across X)
    let mut pilot_chair = build_command_chair_mesh();
    transform_mesh(
        &mut pilot_chair,
        Vec3::new(-1.45, 0.0, -21.8),
        0.0,
        Vec3::ONE,
    );
    let both_chairs = apply_modifier(
        &pilot_chair,
        &PolyModifier::Mirror {
            axis_x: true,
            axis_y: false,
            axis_z: false,
            merge_distance: 0.0,
        },
    );
    append_mesh(&mut out, &both_chairs);

    out
}

fn build_command_chair_mesh() -> PolyMesh {
    let mut chair = PolyMesh::new();
    let mut pedestal = primitive_cylinder(0.28, 0.45, 8);
    set_material_all(&mut pedestal, MAT_CHROME_ACCENT);
    transform_mesh(&mut pedestal, Vec3::new(0.0, 0.225, 0.0), 0.0, Vec3::ONE);
    append_mesh(&mut chair, &pedestal);

    let mut seat = primitive_cube(0.74);
    set_material_all(&mut seat, MAT_LOUNGE_CARPET);
    bevel_edges(&mut seat, 0.06, 1);
    transform_mesh(
        &mut seat,
        Vec3::new(0.0, 0.54, 0.0),
        0.0,
        Vec3::new(1.0, 0.24, 0.95),
    );
    append_mesh(&mut chair, &seat);

    let mut backrest = primitive_cube(0.70);
    set_material_all(&mut backrest, MAT_LOUNGE_CARPET);
    bevel_edges(&mut backrest, 0.06, 1);
    transform_mesh(
        &mut backrest,
        Vec3::new(0.0, 1.06, 0.30),
        0.0,
        Vec3::new(0.92, 1.15, 0.22),
    );
    append_mesh(&mut chair, &backrest);
    chair
}

// ============================================================================
// Sub-Assembly 5: Port Boarding Ramp & Central Turret Ladder Shaft
// ============================================================================

fn build_boarding_ramp_and_turret_shaft_mesh() -> PolyMesh {
    let mut out = PolyMesh::new();

    // 1. Sloped Port Boarding Ramp with raised safety curbs swept along X = -4.5 .. -9.5
    // Cross-section in local (z_offset, y_offset) for a U-channel boarding ramp (4.0 m wide)
    let ramp_profile: [(f32, f32); 8] = [
        (-2.0, -0.22),
        (2.0, -0.22),
        (2.0, 0.36),
        (1.78, 0.36),
        (1.78, 0.0),
        (-1.78, 0.0),
        (-1.78, 0.36),
        (-2.0, 0.36),
    ];
    let mut ramp_rings = Vec::with_capacity(6);
    for s in 0..=5 {
        let t = s as f32 / 5.0;
        let x = -4.5 - 5.0 * t;
        let y = BOARDING_RAMP_BOTTOM_Y * t;
        let ring: Vec<Vec3> = ramp_profile
            .iter()
            .map(|&(dz, dy)| Vec3::new(x, y + dy, 12.5 + dz))
            .collect();
        ramp_rings.push(ring);
    }
    let ramp_body = build_swept_closed_profile(&ramp_rings, false, false, MAT_DECK_PLATE);
    append_mesh(&mut out, &ramp_body);

    // 2. Port airlock hull portal framing the boarding ramp threshold (x = -4.5, z = 12.5)
    let mut airlock_portal = build_chamfered_rib_arch(2.15, 3.30, 0.42, 0.46, MAT_PLATINUM_HULL);
    transform_mesh(
        &mut airlock_portal,
        Vec3::new(-4.5, 0.0, 12.5),
        90.0,
        Vec3::ONE,
    );
    append_mesh(&mut out, &airlock_portal);

    // 3. Central Turret Ladder Shaft collars (y = 0.0 and y = 4.2) + twin rails + 12 arrayed rungs
    for &y in &[0.06f32, ROOF_TURRET_DECK_Y - 0.06] {
        let mut collar = primitive_torus(1.42, 0.14, 16, 8);
        set_material_all(&mut collar, MAT_CHROME_ACCENT);
        transform_mesh(&mut collar, Vec3::new(0.0, y, 11.5), 0.0, Vec3::ONE);
        append_mesh(&mut out, &collar);
    }
    for &rx in &[-0.36f32, 0.36] {
        let mut rail = primitive_cylinder(0.045, ROOF_TURRET_DECK_Y, 8);
        set_material_all(&mut rail, MAT_CHROME_ACCENT);
        transform_mesh(
            &mut rail,
            Vec3::new(rx, ROOF_TURRET_DECK_Y * 0.5, 10.35),
            0.0,
            Vec3::ONE,
        );
        append_mesh(&mut out, &rail);
    }
    let mut rung = primitive_cylinder(0.03, 0.72, 8);
    set_material_all(&mut rung, MAT_CHROME_ACCENT);
    rotate_mesh_z(&mut rung, 90.0);
    transform_mesh(&mut rung, Vec3::new(0.0, 0.35, 10.35), 0.0, Vec3::ONE);
    let rungs = apply_modifier(
        &rung,
        &PolyModifier::Array {
            count: 12,
            relative_offset: Vec3::ZERO,
            constant_offset: Vec3::new(0.0, 0.33, 0.0),
        },
    );
    append_mesh(&mut out, &rungs);

    // 4. Chime-01 / Mutan utility charging dock alcove on east airlock wall
    let mut dock_base = primitive_cylinder(0.75, 0.16, 12);
    set_material_all(&mut dock_base, MAT_HOLO_CYAN);
    transform_mesh(&mut dock_base, Vec3::new(3.4, 0.08, 11.8), 0.0, Vec3::ONE);
    append_mesh(&mut out, &dock_base);

    out
}

// ============================================================================
// Sub-Assembly 6: Upper Dorsal Roof Turret Pod (y = +4.2 m)
// ============================================================================

fn build_roof_turret_pod_mesh() -> PolyMesh {
    let mut out = PolyMesh::new();
    let origin = Vec3::new(0.0, ROOF_TURRET_DECK_Y, 11.5);

    // 1. Annular gunnery deck platform around the ladder hatch opening
    let outer = octagon_vertices_xz(2.25);
    let inner = octagon_vertices_xz(0.85);
    let mut deck = build_annular_extrusion_xz(&outer, &inner, -0.18, 0.0, MAT_DECK_PLATE);
    transform_mesh(&mut deck, origin, 0.0, Vec3::ONE);
    append_mesh(&mut out, &deck);

    // 2. Equatorial turret canopy ring + 6 curved meridian canopy struts
    let mut eq_ring = primitive_torus(2.20, 0.11, 20, 8);
    set_material_all(&mut eq_ring, MAT_PLATINUM_HULL);
    transform_mesh(&mut eq_ring, origin + Vec3::Y * 0.45, 0.0, Vec3::ONE);
    append_mesh(&mut out, &eq_ring);

    for m in 0..6 {
        let theta = m as f32 * (TAU / 6.0);
        let dir = Vec3::new(theta.cos(), 0.0, -theta.sin());
        let mut pts = Vec::with_capacity(6);
        for k in 0..=5 {
            let phi = (k as f32 / 5.0) * (PI * 0.48);
            let p = origin
                + Vec3::Y * (0.45 + 2.05 * phi.sin())
                + dir * (2.20 * phi.cos());
            pts.push(p);
        }
        let rib = build_swept_tube(&pts, 0.075, 6, false, MAT_CHROME_ACCENT);
        append_mesh(&mut out, &rib);
    }

    // 3. Twin dorsal quad-laser cannon barrels aimed forward (-Z)
    for &bx in &[-0.65f32, 0.65] {
        let mut barrel = primitive_cylinder(0.085, 2.35, 10);
        set_material_all(&mut barrel, MAT_CHROME_ACCENT);
        rotate_mesh_x(&mut barrel, 90.0);
        transform_mesh(
            &mut barrel,
            origin + Vec3::new(bx, 1.35, -1.65),
            0.0,
            Vec3::ONE,
        );
        append_mesh(&mut out, &barrel);

        let mut muzzle = primitive_cone(0.125, 0.34, 10);
        set_material_all(&mut muzzle, MAT_HOLO_CYAN);
        rotate_mesh_x(&mut muzzle, -90.0);
        transform_mesh(
            &mut muzzle,
            origin + Vec3::new(bx, 1.35, -2.95),
            0.0,
            Vec3::ONE,
        );
        append_mesh(&mut out, &muzzle);
    }

    out
}

// ============================================================================
// Sub-Assembly 7: Twin Platinum Vibe-Core Hyperdrive Turbines & Ventral Drop Hatch
// ============================================================================

fn build_hyperdrive_and_drop_bay_mesh() -> PolyMesh {
    let mut out = PolyMesh::new();

    // 1. Port hyperdrive turbine assembly (extruded flanged drum + 3 arrayed glowing plasma coils)
    let mut port_turbine = PolyMesh::new();
    let mut drum = primitive_cylinder(1.32, 3.30, 16);
    set_material_all(&mut drum, MAT_PLATINUM_HULL);
    inset_faces(&mut drum, &[0], 0.34, 0.0);
    extrude_faces(&mut drum, &[0], 0.42);
    transform_mesh(&mut drum, Vec3::new(-4.4, 1.65, 22.0), 0.0, Vec3::ONE);
    append_mesh(&mut port_turbine, &drum);

    let mut coil = primitive_torus(1.42, 0.12, 20, 8);
    set_material_all(&mut coil, MAT_HOLO_CYAN);
    transform_mesh(&mut coil, Vec3::new(-4.4, 0.72, 22.0), 0.0, Vec3::ONE);
    let coils = apply_modifier(
        &coil,
        &PolyModifier::Array {
            count: 3,
            relative_offset: Vec3::ZERO,
            constant_offset: Vec3::new(0.0, 0.96, 0.0),
        },
    );
    append_mesh(&mut port_turbine, &coils);

    // Mirror port turbine across X -> twin Port & Starboard Platinum Vibe-Core Hyperdrives!
    let twin_turbines = apply_modifier(
        &port_turbine,
        &PolyModifier::Mirror {
            axis_x: true,
            axis_y: false,
            axis_z: false,
            merge_distance: 0.0,
        },
    );
    append_mesh(&mut out, &twin_turbines);

    // 2. Aegis-11 / Pegas ventral drop-bay octagonal hatch collar in center of engine room
    let hatch_outer = octagon_vertices_xz(2.25);
    let hatch_inner = octagon_vertices_xz(1.65);
    let mut hatch_collar =
        build_annular_extrusion_xz(&hatch_outer, &hatch_inner, -0.10, 0.12, MAT_CHROME_ACCENT);
    transform_mesh(&mut hatch_collar, Vec3::new(0.0, 0.0, 21.8), 0.0, Vec3::ONE);
    append_mesh(&mut out, &hatch_collar);

    let mut hatch_plate =
        build_prism_from_polygon_xz(&hatch_inner, -0.14, 0.02, MAT_DECK_PLATE);
    transform_mesh(&mut hatch_plate, Vec3::new(0.0, 0.0, 21.8), 0.0, Vec3::ONE);
    append_mesh(&mut out, &hatch_plate);

    // 3. Engine room stern diagnostic console
    let mut diag = primitive_cube(1.0);
    set_material_all(&mut diag, MAT_PLATINUM_HULL);
    bevel_edges(&mut diag, 0.06, 1);
    transform_mesh(
        &mut diag,
        Vec3::new(0.0, 0.60, 17.6),
        0.0,
        Vec3::new(2.2, 1.2, 0.72),
    );
    append_mesh(&mut out, &diag);

    out
}

// ============================================================================
// Sub-Assembly 8: 5-Slot Amp & Star-Blade Workbench, Sparring Mat & Holding Alcove
// ============================================================================

fn build_starboard_workbench_and_holding_mesh() -> PolyMesh {
    let mut out = PolyMesh::new();

    // 1. Chamfered 5-Slot Amp & Star-Blade Workbench body + overhead gantry arch
    let mut bench_body = primitive_cube(1.0);
    set_material_all(&mut bench_body, MAT_PLATINUM_HULL);
    bevel_edges(&mut bench_body, 0.06, 1);
    transform_mesh(
        &mut bench_body,
        Vec3::new(15.5, 0.52, -13.4),
        0.0,
        Vec3::new(3.6, 1.04, 1.15),
    );
    append_mesh(&mut out, &bench_body);

    // 5 arrayed mod-socket holo-cradles along the bench top (Array modifier!)
    let mut socket = primitive_cylinder(0.16, 0.14, 10);
    set_material_all(&mut socket, MAT_HOLO_CYAN);
    transform_mesh(&mut socket, Vec3::new(14.1, 1.11, -13.4), 0.0, Vec3::ONE);
    let five_sockets = apply_modifier(
        &socket,
        &PolyModifier::Array {
            count: 5,
            relative_offset: Vec3::ZERO,
            constant_offset: Vec3::new(0.70, 0.0, 0.0),
        },
    );
    append_mesh(&mut out, &five_sockets);

    // Overhead workshop gantry arch
    let mut gantry = build_chamfered_rib_arch(1.85, 2.55, 0.16, 0.18, MAT_CHROME_ACCENT);
    transform_mesh(&mut gantry, Vec3::new(15.5, 0.0, -13.4), 0.0, Vec3::ONE);
    append_mesh(&mut out, &gantry);

    // 2. Raised octagonal Vibe-training / sparring mat pad
    let mat_ring = octagon_vertices_xz(2.25);
    let mut sparring_mat =
        build_prism_from_polygon_xz(&mat_ring, 0.0, 0.06, MAT_LOUNGE_CARPET);
    transform_mesh(&mut sparring_mat, Vec3::new(10.0, 0.0, -10.5), 0.0, Vec3::ONE);
    append_mesh(&mut out, &sparring_mat);

    // 3. Guest / prisoner holding alcove force-cage stanchion arch
    let mut cage_frame = build_chamfered_rib_arch(1.55, 2.95, 0.24, 0.24, MAT_CHROME_ACCENT);
    transform_mesh(&mut cage_frame, Vec3::new(17.5, 0.0, -8.2), 90.0, Vec3::ONE);
    append_mesh(&mut out, &cage_frame);

    out
}

// ============================================================================
// Sub-Assembly 9: Medical Bay Pitch-Tonic Tank & Curved Port Dormitory Bunks
// ============================================================================

fn build_medbay_and_dormitory_mesh() -> PolyMesh {
    let mut out = PolyMesh::new();

    // 1. Kolto / Pitch-Tonic vertical recovery tank (machined base + glass vat + top manifold)
    let mut tank_base = primitive_cylinder(1.05, 0.42, 16);
    set_material_all(&mut tank_base, MAT_PLATINUM_HULL);
    transform_mesh(&mut tank_base, Vec3::new(-12.5, 0.21, -12.2), 0.0, Vec3::ONE);
    append_mesh(&mut out, &tank_base);

    let mut tank_glass = primitive_cylinder(0.84, 2.25, 16);
    set_material_all(&mut tank_glass, MAT_CANOPY_GLASS);
    transform_mesh(&mut tank_glass, Vec3::new(-12.5, 1.54, -12.2), 0.0, Vec3::ONE);
    append_mesh(&mut out, &tank_glass);

    let mut tank_cap = primitive_cylinder(1.02, 0.36, 16);
    set_material_all(&mut tank_cap, MAT_CHROME_ACCENT);
    transform_mesh(&mut tank_cap, Vec3::new(-12.5, 2.84, -12.2), 0.0, Vec3::ONE);
    append_mesh(&mut out, &tank_cap);

    // Med-bed plinth
    let mut med_bed = primitive_cube(1.0);
    set_material_all(&mut med_bed, MAT_PLATINUM_HULL);
    bevel_edges(&mut med_bed, 0.07, 1);
    transform_mesh(
        &mut med_bed,
        Vec3::new(-8.4, 0.44, -11.8),
        0.0,
        Vec3::new(1.15, 0.88, 2.35),
    );
    append_mesh(&mut out, &med_bed);

    // 2. Four curved-hull dormitory bunk alcoves arrayed along the outer port wall (x = -19.2)
    let mut bunk = build_chamfered_rib_arch(1.25, 2.35, 0.22, 1.10, MAT_PLATINUM_HULL);
    transform_mesh(&mut bunk, Vec3::new(-19.2, 0.0, -4.2), 90.0, Vec3::ONE);
    let bunk_mattress = {
        let mut m = primitive_cube(1.0);
        set_material_all(&mut m, MAT_LOUNGE_CARPET);
        bevel_edges(&mut m, 0.05, 1);
        transform_mesh(
            &mut m,
            Vec3::new(-19.1, 0.42, -4.2),
            0.0,
            Vec3::new(1.05, 0.36, 2.15),
        );
        m
    };
    append_mesh(&mut bunk, &bunk_mattress);

    let four_bunks = apply_modifier(
        &bunk,
        &PolyModifier::Array {
            count: 4,
            relative_offset: Vec3::ZERO,
            constant_offset: Vec3::new(0.0, 0.0, 3.6),
        },
    );
    append_mesh(&mut out, &four_bunks);

    // 3. Wardrobe Mirror illuminated frame in port_dormitory
    let mut mirror_frame = build_chamfered_rib_arch(0.95, 2.35, 0.14, 0.16, MAT_HOLO_CYAN);
    transform_mesh(&mut mirror_frame, Vec3::new(-14.2, 0.0, 7.6), 0.0, Vec3::ONE);
    append_mesh(&mut out, &mirror_frame);

    out
}

// ============================================================================
// Sub-Assembly 10: Cargo Hold (Bramble Drums, Diorama Pedestal, Smuggler Hatch & SopDag Crates)
// ============================================================================

/// Builds stacked Cargo Hold crates through a live [`SopDag`] (`PrimitiveGen` -> `Transform` ->
/// `AttrWrangle` -> `Merge`) cooked with [`SopCache`], proving real procedural SOP DAG execution.
fn build_cargo_crates_via_sop_dag() -> (PolyMesh, usize) {
    let mut dag = SopDag::new();
    let crate_base = dag.add_node(
        "cargo_crate_base",
        SopOp::PrimitiveGen {
            kind: SopPrimitiveKind::Cube,
            size: [1.35, 1.05, 1.35],
            segments: 1,
            rings: 1,
        },
    );
    let crate_a = dag.add_node(
        "cargo_crate_lower_a",
        SopOp::Transform {
            translate: [18.4, 0.525, -2.5],
            rotate_deg: [0.0, 8.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        },
    );
    let crate_b = dag.add_node(
        "cargo_crate_lower_b",
        SopOp::Transform {
            translate: [18.4, 0.525, -0.95],
            rotate_deg: [0.0, -6.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        },
    );
    let crate_top = dag.add_node(
        "cargo_crate_upper",
        SopOp::Transform {
            translate: [18.35, 1.50, -1.72],
            rotate_deg: [0.0, 14.0, 0.0],
            scale: [0.85, 0.85, 0.85],
        },
    );
    let merge = dag.add_node("cargo_crates_merge", SopOp::Merge);
    let tag_wrangle = dag.add_node(
        "cargo_crates_tag",
        SopOp::AttrWrangle {
            domain: AttrDomain::Point,
            code: "@cargo_tier = 1.0;".into(),
        },
    );

    dag.connect(crate_base, 0, crate_a, 0)
        .expect("connect crate_base -> crate_a");
    dag.connect(crate_base, 0, crate_b, 0)
        .expect("connect crate_base -> crate_b");
    dag.connect(crate_base, 0, crate_top, 0)
        .expect("connect crate_base -> crate_top");
    dag.connect(crate_a, 0, merge, 0)
        .expect("connect crate_a -> merge");
    dag.connect(crate_b, 0, merge, 0)
        .expect("connect crate_b -> merge");
    dag.connect(crate_top, 0, merge, 0)
        .expect("connect crate_top -> merge");
    dag.connect(merge, 0, tag_wrangle, 0)
        .expect("connect merge -> tag_wrangle");
    dag.set_display_node(tag_wrangle)
        .expect("set display node");

    let mut cache = SopCache::new();
    let ctx = WrangleEvalContext::default();
    let (geo, report) = dag
        .cook_node_with_report(tag_wrangle, &mut cache, &[], &ctx)
        .expect("cook cargo crates SopDag");
    let mut mesh = geo.to_polymesh();
    set_material_all(&mut mesh, MAT_DECK_PLATE);
    (mesh, report.cooked_nodes)
}

fn build_cargo_hold_hero_props_mesh(sop_crates: PolyMesh) -> PolyMesh {
    let mut out = sop_crates;

    // 1. Bramble's 3 graduated Sasquatch signal drums (inset drumheads!)
    let drums = [
        (Vec3::new(18.6, 0.48, 5.2), 0.44f32, 0.96f32),
        (Vec3::new(18.0, 0.38, 6.1), 0.36f32, 0.76f32),
        (Vec3::new(19.1, 0.32, 6.2), 0.30f32, 0.64f32),
    ];
    for (pos, radius, height) in drums {
        let mut d = primitive_cylinder(radius, height, 12);
        set_material_all(&mut d, MAT_WARM_WOOD);
        inset_faces(&mut d, &[0], radius * 0.18, 0.05);
        transform_mesh(&mut d, pos, 0.0, Vec3::ONE);
        append_mesh(&mut out, &d);
    }

    // 2. Bramble's timber hammock stanchion posts
    for &pz in &[6.6f32, 9.4] {
        let mut post = primitive_cylinder(0.11, 2.35, 8);
        set_material_all(&mut post, MAT_WARM_WOOD);
        transform_mesh(&mut post, Vec3::new(19.2, 1.175, pz), 0.0, Vec3::ONE);
        append_mesh(&mut out, &post);
    }

    // 3. Chime-01's Fabricator diorama gallery pedestal
    let mut diorama_base = primitive_cylinder(1.15, 0.85, 10);
    set_material_all(&mut diorama_base, MAT_PLATINUM_HULL);
    inset_faces(&mut diorama_base, &[0], 0.20, 0.0);
    extrude_faces(&mut diorama_base, &[0], 0.12);
    transform_mesh(&mut diorama_base, Vec3::new(14.2, 0.425, -3.5), 0.0, Vec3::ONE);
    append_mesh(&mut out, &diorama_base);

    let mut diorama_halo = primitive_torus(0.95, 0.045, 20, 8);
    set_material_all(&mut diorama_halo, MAT_HOLO_CYAN);
    transform_mesh(&mut diorama_halo, Vec3::new(14.2, 1.05, -3.5), 0.0, Vec3::ONE);
    append_mesh(&mut out, &diorama_halo);

    // 4. Secret smuggler floor hatch (`smuggler_compartment`) with beveled locking rim
    let mut hatch = primitive_cube(1.0);
    set_material_all(&mut hatch, MAT_CHROME_ACCENT);
    bevel_edges(&mut hatch, 0.06, 1);
    transform_mesh(
        &mut hatch,
        Vec3::new(17.2, 0.04, 1.5),
        0.0,
        Vec3::new(1.65, 0.12, 1.45),
    );
    append_mesh(&mut out, &hatch);

    out
}

// ============================================================================
// Manifold Procedural Geometry Primitives & Transform Helpers
// ============================================================================

/// Returns 8 vertices of a regular axis-aligned octagon with flat faces at `±apothem`
/// on N/S/W/E, ordered counter-clockwise when viewed from `+Y` (`(cos θ, -sin θ)`).
fn octagon_vertices_xz(apothem: f32) -> [(f32, f32); 8] {
    let circumradius = apothem / FRAC_PI_8.cos();
    let mut verts = [(0.0f32, 0.0f32); 8];
    for (i, slot) in verts.iter_mut().enumerate() {
        let theta = -FRAC_PI_8 + (i as f32) * (TAU / 8.0);
        *slot = (circumradius * theta.cos(), -circumradius * theta.sin());
    }
    verts
}

/// Builds a closed, 2-manifold extruded prism from a `+Y`-CCW polygon `ring_xz`.
fn build_prism_from_polygon_xz(
    ring_xz: &[(f32, f32)],
    y_bottom: f32,
    y_top: f32,
    material: u16,
) -> PolyMesh {
    let mut mesh = PolyMesh::new();
    let n = ring_xz.len();
    assert!(n >= 3, "polygon ring requires at least 3 vertices");

    for &(x, z) in ring_xz {
        mesh.add_vertex(Vec3::new(x, y_top, z));
    }
    for &(x, z) in ring_xz {
        mesh.add_vertex(Vec3::new(x, y_bottom, z));
    }

    let n_u32 = n as u32;
    // Top cap (+Y outward)
    let top_verts: Vec<u32> = (0..n_u32).collect();
    mesh.add_face(top_verts, vec![[0.5, 0.5]; n], false, material);

    // Bottom cap (-Y outward)
    let bot_verts: Vec<u32> = (0..n_u32).rev().map(|i| n_u32 + i).collect();
    mesh.add_face(bot_verts, vec![[0.5, 0.5]; n], false, material);

    // Side quads (outward normals, exact opposite directed edges to top/bottom caps)
    for i in 0..n_u32 {
        let next = (i + 1) % n_u32;
        mesh.add_face(
            vec![next, i, n_u32 + i, n_u32 + next],
            vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            false,
            material,
        );
    }
    mesh
}

/// Builds a closed, 2-manifold annular slab between `+Y`-CCW rings `outer` and `inner`.
fn build_annular_extrusion_xz(
    outer: &[(f32, f32)],
    inner: &[(f32, f32)],
    y_bottom: f32,
    y_top: f32,
    material: u16,
) -> PolyMesh {
    assert_eq!(outer.len(), inner.len());
    let n = outer.len() as u32;
    let mut mesh = PolyMesh::new();

    for &(x, z) in outer {
        mesh.add_vertex(Vec3::new(x, y_top, z));
    }
    for &(x, z) in inner {
        mesh.add_vertex(Vec3::new(x, y_top, z));
    }
    for &(x, z) in outer {
        mesh.add_vertex(Vec3::new(x, y_bottom, z));
    }
    for &(x, z) in inner {
        mesh.add_vertex(Vec3::new(x, y_bottom, z));
    }

    let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    for i in 0..n {
        let next = (i + 1) % n;
        let ot0 = i;
        let ot1 = next;
        let it0 = n + i;
        let it1 = n + next;
        let ob0 = 2 * n + i;
        let ob1 = 2 * n + next;
        let ib0 = 3 * n + i;
        let ib1 = 3 * n + next;

        // Top annular quad (+Y)
        mesh.add_face(vec![ot0, ot1, it1, it0], uvs.clone(), false, material);
        // Bottom annular quad (-Y)
        mesh.add_face(vec![ob1, ob0, ib0, ib1], uvs.clone(), false, material);
        // Outer wall quad (outward)
        mesh.add_face(vec![ot1, ot0, ob0, ob1], uvs.clone(), false, material);
        // Inner wall quad (inward toward hole)
        mesh.add_face(vec![it0, it1, ib1, ib0], uvs.clone(), false, material);
    }

    mesh
}

/// Builds a closed, 2-manifold chamfered Ebon-Hawk octagonal rib arch spanning `[-half_width..half_width]`
/// in X and `[0..height]` in Y, with thickness `rib_thickness` radially and `rib_depth` along Z.
fn build_chamfered_rib_arch(
    half_width: f32,
    height: f32,
    rib_thickness: f32,
    rib_depth: f32,
    material: u16,
) -> PolyMesh {
    let hw = half_width;
    let h = height;
    let chamfer_x = hw * 0.66;
    let shoulder_y = h * 0.64;

    // 6-point chamfered octagonal arch centerline in XY plane (from left foot up and over to right foot)
    let inner_path: [(f32, f32); 6] = [
        (-hw, 0.0),
        (-hw, shoulder_y),
        (-chamfer_x, h),
        (chamfer_x, h),
        (hw, shoulder_y),
        (hw, 0.0),
    ];
    let outer_path: [(f32, f32); 6] = [
        (-hw - rib_thickness, 0.0),
        (-hw - rib_thickness, shoulder_y + rib_thickness * 0.4),
        (-chamfer_x - rib_thickness * 0.4, h + rib_thickness),
        (chamfer_x + rib_thickness * 0.4, h + rib_thickness),
        (hw + rib_thickness, shoulder_y + rib_thickness * 0.4),
        (hw + rib_thickness, 0.0),
    ];

    let hz = rib_depth * 0.5;
    let mut rings = Vec::with_capacity(inner_path.len());
    for i in 0..inner_path.len() {
        let (ix, iy) = inner_path[i];
        let (ox, oy) = outer_path[i];
        // Rectangular cross-section of the arch rib at station i
        rings.push(vec![
            Vec3::new(ix, iy, -hz),
            Vec3::new(ox, oy, -hz),
            Vec3::new(ox, oy, hz),
            Vec3::new(ix, iy, hz),
        ]);
    }
    build_swept_closed_profile(&rings, false, false, material)
}

/// Builds a closed, 2-manifold swept hexagonal/n-sided tube along a 3D polyline `points`.
fn build_swept_tube(
    points: &[Vec3],
    radius: f32,
    sides: usize,
    smooth: bool,
    material: u16,
) -> PolyMesh {
    assert!(points.len() >= 2 && sides >= 3);
    let mut rings = Vec::with_capacity(points.len());
    for i in 0..points.len() {
        let tangent = if i == 0 {
            (points[1] - points[0]).normalize_or_zero()
        } else if i + 1 == points.len() {
            (points[i] - points[i - 1]).normalize_or_zero()
        } else {
            (points[i + 1] - points[i - 1]).normalize_or_zero()
        };
        let ref_up = if tangent.y.abs() > 0.95 {
            Vec3::X
        } else {
            Vec3::Y
        };
        let right = ref_up.cross(tangent).normalize_or_zero();
        let up = tangent.cross(right).normalize_or_zero();

        let mut ring = Vec::with_capacity(sides);
        for s in 0..sides {
            let theta = TAU * (s as f32 / sides as f32);
            let offset = (right * theta.cos() + up * theta.sin()) * radius;
            ring.push(points[i] + offset);
        }
        rings.push(ring);
    }
    build_swept_closed_profile(&rings, false, smooth, material)
}

/// Builds a closed, 2-manifold swept surface from a sequence of equal-length 3D cross-section rings.
fn build_swept_closed_profile(
    rings: &[Vec<Vec3>],
    closed_loop: bool,
    smooth: bool,
    material: u16,
) -> PolyMesh {
    let m = rings.len();
    assert!(m >= 2, "swept profile requires at least 2 rings");
    let k = rings[0].len();
    assert!(k >= 3, "swept ring requires at least 3 vertices");

    let mut mesh = PolyMesh::new();
    for ring in rings {
        assert_eq!(ring.len(), k);
        for &p in ring {
            mesh.add_vertex(p);
        }
    }

    let k_u32 = k as u32;
    let ring_count = if closed_loop { m } else { m - 1 };
    let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];

    for s in 0..ring_count {
        let s_next = (s + 1) % m;
        let base0 = (s as u32) * k_u32;
        let base1 = (s_next as u32) * k_u32;
        for j in 0..k_u32 {
            let j_next = (j + 1) % k_u32;
            mesh.add_face(
                vec![base0 + j, base0 + j_next, base1 + j_next, base1 + j],
                uvs.clone(),
                smooth,
                material,
            );
        }
    }

    if !closed_loop {
        // Start cap (opposite edge orientation to ring 0 side quads)
        let start_cap: Vec<u32> = (0..k_u32).rev().collect();
        mesh.add_face(start_cap, vec![[0.5, 0.5]; k], false, material);
        // End cap (opposite edge orientation to last ring side quads)
        let last_base = ((m - 1) as u32) * k_u32;
        let end_cap: Vec<u32> = (0..k_u32).map(|j| last_base + j).collect();
        mesh.add_face(end_cap, vec![[0.5, 0.5]; k], false, material);
    }

    mesh
}

fn set_material_all(mesh: &mut PolyMesh, slot: u16) {
    for face in &mut mesh.faces {
        face.material_slot = slot;
    }
}

/// Builds a closed, 2-manifold axis-oriented box centered at `center` with extents `size` and Y-yaw `yaw_deg`.
fn build_box_mesh(center: Vec3, size: Vec3, yaw_deg: f32, material: u16) -> PolyMesh {
    let mut m = primitive_cube(1.0);
    set_material_all(&mut m, material);
    transform_mesh(&mut m, center, yaw_deg, size);
    m
}

fn transform_mesh(mesh: &mut PolyMesh, translate: Vec3, yaw_deg: f32, scale: Vec3) {
    let rad = yaw_deg.to_radians();
    let (s, c) = rad.sin_cos();
    for p in &mut mesh.positions {
        let sx = p.x * scale.x;
        let sy = p.y * scale.y;
        let sz = p.z * scale.z;
        let rx = sx * c + sz * s;
        let rz = -sx * s + sz * c;
        *p = Vec3::new(rx, sy, rz) + translate;
    }
}

fn rotate_mesh_x(mesh: &mut PolyMesh, deg: f32) {
    let (s, c) = deg.to_radians().sin_cos();
    for p in &mut mesh.positions {
        let y = p.y * c - p.z * s;
        let z = p.y * s + p.z * c;
        p.y = y;
        p.z = z;
    }
}

fn rotate_mesh_z(mesh: &mut PolyMesh, deg: f32) {
    let (s, c) = deg.to_radians().sin_cos();
    for p in &mut mesh.positions {
        let x = p.x * c - p.y * s;
        let y = p.x * s + p.y * c;
        p.x = x;
        p.y = y;
    }
}

fn append_mesh(dst: &mut PolyMesh, src: &PolyMesh) {
    let offset = dst.positions.len() as u32;
    dst.positions.extend_from_slice(&src.positions);
    for face in &src.faces {
        let verts: Vec<u32> = face.verts.iter().map(|&v| v + offset).collect();
        dst.add_face(verts, face.uvs.clone(), face.smooth, face.material_slot);
    }
}

// ============================================================================
// Walkmesh & Placement Builders
// ============================================================================

fn push_quad_3d(
    out: &mut Vec<WalkmeshTriangle>,
    room_id: &str,
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    d: [f32; 3],
    surface: WalkmeshSurfaceKind,
) {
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

#[allow(clippy::too_many_arguments)]
fn push_flat_quad(
    out: &mut Vec<WalkmeshTriangle>,
    room_id: &str,
    x0: f32,
    x1: f32,
    z0: f32,
    z1: f32,
    y: f32,
    surface: WalkmeshSurfaceKind,
) {
    push_quad_3d(
        out,
        room_id,
        [x0, y, z0],
        [x1, y, z0],
        [x1, y, z1],
        [x0, y, z1],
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
// Unit Tests (Topology, Manifoldness, Walkmesh Continuity, BFS & .fscn)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenes::export_playable_ir_scene;
    use foreplay_ir::IrScene;

    #[test]
    fn platinum_dove_ebon_hawk_has_all_12_rooms_and_valid_bfs_visibility() {
        let pkg = build_platinum_dove_ebon_hawk_package();
        pkg.validate().expect("Platinum Dove package must validate");
        assert_eq!(pkg.rooms.len(), 12);

        for expected_id in PLATINUM_DOVE_ROOM_IDS {
            assert!(
                pkg.rooms.iter().any(|r| r.room_id == expected_id),
                "missing Ebon Hawk room `{expected_id}`"
            );
        }

        // From main_hold: 1 hop sees the 4 cardinal connectors (bow, airlock, port, starboard)
        let hop1 = pkg.visible_rooms("main_hold", 1).expect("hop1");
        assert_eq!(hop1.len(), 5);
        for neighbor in [
            "bow_security_corridor",
            "boarding_airlock",
            "port_corridor",
            "starboard_corridor",
        ] {
            assert!(hop1.contains(neighbor), "main_hold must link `{neighbor}`");
        }
        assert!(!hop1.contains("cockpit_bridge"));
        assert!(!hop1.contains("engine_hyperdrive_room"));

        // 2 hops from main_hold reaches every single room on the ship (12/12)
        let hop2 = pkg.visible_rooms("main_hold", 2).expect("hop2");
        assert_eq!(hop2.len(), 12);

        // From cockpit_bridge: 1 hop only sees bow_security_corridor; 4 hops reaches all 12 rooms
        let bow1 = pkg.visible_rooms("cockpit_bridge", 1).expect("bow1");
        assert_eq!(bow1.len(), 2);
        assert!(bow1.contains("bow_security_corridor"));
        let bow_all = pkg.visible_rooms("cockpit_bridge", 4).expect("bow_all");
        assert_eq!(bow_all.len(), 12);
    }

    #[test]
    fn platinum_dove_walkmesh_covers_every_room_pit_ramp_and_turret_deck() {
        let pkg = build_platinum_dove_ebon_hawk_package();

        let probes: &[(&str, f32, f32, WalkmeshSurfaceKind, f32)] = &[
            // 1. main_hold: sunken Vibe-Map pit (-0.35m), north slope (-0.175m), outer deck (0.0m)
            ("main_hold", 0.0, 0.0, WalkmeshSurfaceKind::Carpet, -0.35),
            ("main_hold", 0.0, -4.0, WalkmeshSurfaceKind::Carpet, -0.175),
            ("main_hold", 0.0, -6.2, WalkmeshSurfaceKind::Carpet, 0.0),
            // 2. bow_security_corridor
            (
                "bow_security_corridor",
                0.0,
                -11.5,
                WalkmeshSurfaceKind::Metal,
                0.0,
            ),
            // 3. cockpit_bridge (aft + tapered nose)
            (
                "cockpit_bridge",
                0.0,
                -18.0,
                WalkmeshSurfaceKind::NeonGlass,
                0.0,
            ),
            (
                "cockpit_bridge",
                0.0,
                -24.0,
                WalkmeshSurfaceKind::NeonGlass,
                0.0,
            ),
            // 4. boarding_airlock (west aisle, east charging bay, mid sloped port boarding ramp)
            (
                "boarding_airlock",
                -3.0,
                11.5,
                WalkmeshSurfaceKind::Metal,
                0.0,
            ),
            (
                "boarding_airlock",
                3.0,
                11.5,
                WalkmeshSurfaceKind::Metal,
                0.0,
            ),
            (
                "boarding_airlock",
                -7.0,
                12.5,
                WalkmeshSurfaceKind::Metal,
                -0.55,
            ),
            // 5. roof_turret_pods (upper deck +4.2 m directly above central ladder shaft)
            (
                "roof_turret_pods",
                0.0,
                11.5,
                WalkmeshSurfaceKind::Metal,
                ROOF_TURRET_DECK_Y,
            ),
            // 6. engine_hyperdrive_room
            (
                "engine_hyperdrive_room",
                0.0,
                20.0,
                WalkmeshSurfaceKind::Metal,
                0.0,
            ),
            // 7. port_corridor (spine + aft dogleg into boarding_airlock)
            ("port_corridor", -9.5, 0.0, WalkmeshSurfaceKind::Metal, 0.0),
            ("port_corridor", -6.5, 8.8, WalkmeshSurfaceKind::Metal, 0.0),
            // 8. medical_bay
            (
                "medical_bay",
                -10.5,
                -10.5,
                WalkmeshSurfaceKind::NeonGlass,
                0.0,
            ),
            // 9. port_dormitory
            (
                "port_dormitory",
                -16.0,
                1.5,
                WalkmeshSurfaceKind::Carpet,
                0.0,
            ),
            // 10. starboard_corridor (spine + aft dogleg)
            (
                "starboard_corridor",
                9.5,
                0.0,
                WalkmeshSurfaceKind::Metal,
                0.0,
            ),
            (
                "starboard_corridor",
                6.5,
                8.8,
                WalkmeshSurfaceKind::Metal,
                0.0,
            ),
            // 11. starboard_lounge_workbench (sparring mat Carpet + workbench bay Metal)
            (
                "starboard_lounge_workbench",
                10.0,
                -10.5,
                WalkmeshSurfaceKind::Carpet,
                0.0,
            ),
            (
                "starboard_lounge_workbench",
                15.5,
                -13.5,
                WalkmeshSurfaceKind::Metal,
                0.0,
            ),
            // 12. cargo_hold (Fabricator Metal + Bramble Wood platform)
            ("cargo_hold", 14.0, -2.0, WalkmeshSurfaceKind::Metal, 0.0),
            ("cargo_hold", 17.5, 7.5, WalkmeshSurfaceKind::Wood, 0.0),
        ];

        for &(expected_room, x, z, expected_surface, expected_y) in probes {
            let (surf, y, room) = pkg
                .query_walkmesh(x, z)
                .unwrap_or_else(|| panic!("walkmesh miss at ({x}, {z}) for `{expected_room}`"));
            assert_eq!(room, expected_room, "wrong room at ({x}, {z})");
            assert_eq!(surf, expected_surface, "wrong surface at ({x}, {z})");
            assert!(
                (y - expected_y).abs() < 0.05,
                "wrong elevation at ({x}, {z}) in `{expected_room}`: expected {expected_y}, got {y}"
            );
            assert!(surf.is_walkable(), "surface in `{expected_room}` must be walkable");
        }
    }

    #[test]
    fn platinum_dove_key_interactive_stations_and_smuggler_hatch_exist() {
        let pkg = build_platinum_dove_ebon_hawk_package();
        for required in [
            "placeable_vibe_galaxy_map",
            "term_echo_os_console",
            "loot_bow_security_locker",
            "placeable_cockpit_nav_console",
            "wp_dove_boarding_ramp",
            "trans_dove_boarding_ramp",
            "bot_chime01_charging_bay",
            "trig_turret_ladder_shaft",
            "trig_roof_turret_pod",
            "placeable_hyperdrive_port",
            "placeable_hyperdrive_starboard",
            "npc_aegis11_mech",
            "placeable_ventral_drop_hatch",
            "placeable_pitch_tonic_tank",
            "placeable_wardrobe_mirror",
            "wb_amp_star_blade",
            "placeable_vibe_sparring_mat",
            "door_holding_alcove",
            "npc_bramble_hammock",
            "placeable_chime_fabricator_gallery",
            "smuggler_compartment",
        ] {
            assert!(
                pkg.find_placement(required).is_some(),
                "missing placement `{required}`"
            );
        }
        let hatch = pkg.find_placement("smuggler_compartment").unwrap();
        assert_eq!(hatch.room_id, "cargo_hold");
        assert!(hatch.locked);
        assert_eq!(hatch.security_dc, 16);
    }

    #[test]
    fn platinum_dove_polyamour_procedural_geometry_is_manifold_watertight_and_finite() {
        let geo = build_platinum_dove_procedural_geometry();
        assert_eq!(geo.report.part_count, 10);
        assert!(
            geo.report.vertex_count > 1000,
            "expected rich procedural geometry, got {} vertices",
            geo.report.vertex_count
        );
        assert!(
            geo.report.triangle_count > 1500,
            "expected rich procedural geometry, got {} triangles",
            geo.report.triangle_count
        );
        assert!(
            geo.report.sop_dag_nodes_cooked >= 5,
            "expected SopDag cargo crates to cook"
        );
        assert!(
            geo.report.is_manifold,
            "combined Platinum Dove PolyMesh must be 2-manifold"
        );
        assert_eq!(
            geo.report.boundary_edge_count, 0,
            "combined Platinum Dove PolyMesh must be watertight (0 boundary edges)"
        );

        for part in &geo.report.parts {
            assert!(
                part.is_manifold,
                "part `{}` must be 2-manifold",
                part.name
            );
            assert_eq!(
                part.boundary_edge_count, 0,
                "part `{}` must have 0 boundary edges",
                part.name
            );
            assert!(part.triangle_count > 0, "part `{}` has 0 triangles", part.name);
            for v in part.bounds_min.iter().chain(part.bounds_max.iter()) {
                assert!(v.is_finite(), "non-finite bound in part `{}`", part.name);
            }
        }

        // Verify full ship bounding box spans bow-to-stern & port-to-starboard realistically
        assert!(geo.report.bounds_min[2] < -23.0, "bow canopy must reach z < -23 m");
        assert!(geo.report.bounds_max[2] > 23.0, "stern hyperdrives must reach z > 23 m");
        assert!(geo.report.bounds_min[0] < -19.0, "port dormitory must reach x < -19 m");
        assert!(geo.report.bounds_max[0] > 18.0, "starboard cargo hold must reach x > 18 m");
        assert!(geo.report.bounds_max[1] > 6.0, "dorsal turret canopy must reach y > 6 m");

        // Verify OBJ export works cleanly
        let obj = export_obj(&geo.combined_mesh);
        assert!(obj.contains("v "));
        assert!(obj.contains("f "));
    }

    #[test]
    fn platinum_dove_portal_seams_are_contiguous_across_all_connected_doorways() {
        let pkg = build_platinum_dove_ebon_hawk_package();

        // Every connected main-deck portal seam: stepping 0.15 m across the boundary transitions
        // cleanly from room_a to room_b with zero gap and continuous floor height (|dy| < 0.05).
        let portal_seams: &[(&str, (f32, f32), &str, (f32, f32))] = &[
            ("main_hold", (0.0, -7.35), "bow_security_corridor", (0.0, -7.65)),
            ("bow_security_corridor", (0.0, -15.35), "cockpit_bridge", (0.0, -15.65)),
            ("main_hold", (0.0, 7.35), "boarding_airlock", (0.0, 7.65)),
            ("boarding_airlock", (0.0, 15.35), "engine_hyperdrive_room", (0.0, 15.65)),
            ("main_hold", (-7.35, 0.0), "port_corridor", (-7.65, 0.0)),
            ("port_corridor", (-4.65, 8.8), "boarding_airlock", (-4.35, 8.8)),
            ("port_corridor", (-9.5, -5.85), "medical_bay", (-9.5, -6.15)),
            ("port_corridor", (-11.35, 1.5), "port_dormitory", (-11.65, 1.5)),
            ("main_hold", (7.35, 0.0), "starboard_corridor", (7.65, 0.0)),
            ("starboard_corridor", (4.65, 8.8), "boarding_airlock", (4.35, 8.8)),
            (
                "starboard_corridor",
                (9.5, -5.85),
                "starboard_lounge_workbench",
                (9.5, -6.15),
            ),
            ("starboard_corridor", (11.35, 1.5), "cargo_hold", (11.65, 1.5)),
        ];

        for &(room_a, (ax, az), room_b, (bx, bz)) in portal_seams {
            let (sa, ya, ra) = pkg
                .query_walkmesh(ax, az)
                .unwrap_or_else(|| panic!("walkmesh miss before portal {room_a} -> {room_b}"));
            let (sb, yb, rb) = pkg
                .query_walkmesh(bx, bz)
                .unwrap_or_else(|| panic!("walkmesh miss after portal {room_a} -> {room_b}"));
            assert_eq!(ra, room_a, "expected `{room_a}` at ({ax}, {az})");
            assert_eq!(rb, room_b, "expected `{room_b}` at ({bx}, {bz})");
            assert!(sa.is_walkable() && sb.is_walkable());
            assert!(
                (ya - yb).abs() < 0.05,
                "elevation discontinuity across portal {room_a} -> {room_b}: {ya} vs {yb}"
            );
        }
    }

    #[test]
    fn platinum_dove_fscn_export_roundtrips_losslessly() {
        let pkg = build_platinum_dove_ebon_hawk_package();
        let ir = export_playable_ir_scene(&pkg).expect("export Platinum Dove IrScene");
        let fscn = ir.to_fscn_string();
        let reparsed = IrScene::from_fscn_str(&fscn).expect("round-trip parse .fscn");
        assert_eq!(reparsed, ir);
        assert!(
            ir.nodes
                .values()
                .any(|n| n.name == "PlatinumDovePolyamourShell"),
            "Platinum Dove IrScene must embed procedural Polyamour shell summary"
        );
    }

    #[test]
    fn platinum_dove_enclosed_cabin_shell_is_manifold_and_watertight() {
        for cutaway in [false, true] {
            let shell = build_enclosed_cabin_shell_cutaway(cutaway);
            let he = HalfEdgeMesh::from_polymesh(&shell);
            let tri = shell.triangulate();
            assert!(
                he.is_manifold(),
                "enclosed cabin shell (cutaway={cutaway}) must be 2-manifold"
            );
            assert_eq!(
                he.boundary_edges().len(),
                0,
                "enclosed cabin shell (cutaway={cutaway}) must have 0 boundary edges"
            );
            assert!(
                tri.indices.len() / 3 > 300,
                "enclosed cabin shell (cutaway={cutaway}) must contain architectural walls & ribs"
            );
        }
        let default_shell = build_enclosed_cabin_shell();
        assert_eq!(
            default_shell.positions.len(),
            build_enclosed_cabin_shell_cutaway(false).positions.len()
        );
    }
}
