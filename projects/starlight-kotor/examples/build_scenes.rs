// SPDX-License-Identifier: MPL-2.0
//! Validates all 4 Phase-2 vertical-slice `FmodAreaPackage` modules, checks room visibility BFS
//! and walkmesh elevation queries, serializes canonical `.fscn` files into `scenes/`, and writes
//! `project.foreplay` openable in `foreplay-editor` and `foreplay-player`.
//!
//! Usage:
//!   cargo run --example build_scenes
//!   cargo run --example build_scenes -- --out-dir /path/to/output

use std::fs;
use std::path::PathBuf;

use foreplay_core::shared_anim::{
    CoordFrame, FIPACK_CLIPS_SECTION_MAGIC, InstinctPackContainerInfo, RigSkeletonMap,
    SharedAnimRuntime,
};
use foreplay_ir::{IrScene, ProjectSettingsIr};
use starlight_kotor::platinum_dove_interior::build_platinum_dove_procedural_geometry;
use starlight_kotor::runtime_bridge::{
    InstinctPackLicenseTier, build_starlight_core_fipack_bytes, classify_instinct_license,
};
use starlight_kotor::scenes::{
    build_all_vertical_slice_zones, build_project_foreplay_toml, export_playable_ir_scene,
};

struct WalkmeshProbe {
    label: &'static str,
    x: f32,
    z: f32,
    expected_room: &'static str,
}

fn probes_for_zone(id: &str) -> &'static [WalkmeshProbe] {
    match id {
        "station_zero" => &[
            WalkmeshProbe {
                label: "Cryo-Bay spawn",
                x: 0.0,
                z: 4.0,
                expected_room: "cryo_bay",
            },
            WalkmeshProbe {
                label: "Chime-01 vent bypass",
                x: 14.0,
                z: -12.0,
                expected_room: "chime_vent_duct",
            },
            WalkmeshProbe {
                label: "Reactor Deck sloped catwalk",
                x: 0.0,
                z: -24.0,
                expected_room: "reactor_deck",
            },
            WalkmeshProbe {
                label: "Hangar Bay docking apron",
                x: 0.0,
                z: -68.0,
                expected_room: "hangar_bay",
            },
        ],
        "platinum_dove" => &[
            WalkmeshProbe {
                label: "Main Hold Sunken Vibe-Map Pit",
                x: 0.0,
                z: 0.0,
                expected_room: "main_hold",
            },
            WalkmeshProbe {
                label: "Bow Cockpit Bridge",
                x: 0.0,
                z: -21.0,
                expected_room: "cockpit_bridge",
            },
            WalkmeshProbe {
                label: "Port Boarding Ramp Midpoint",
                x: -7.0,
                z: 12.5,
                expected_room: "boarding_airlock",
            },
            WalkmeshProbe {
                label: "Dorsal Roof Turret Pod",
                x: 0.0,
                z: 11.5,
                expected_room: "roof_turret_pods",
            },
            WalkmeshProbe {
                label: "Stern Hyperdrive Room",
                x: 0.0,
                z: 20.0,
                expected_room: "engine_hyperdrive_room",
            },
            WalkmeshProbe {
                label: "Starboard 5-Slot Workbench",
                x: 15.5,
                z: -13.5,
                expected_room: "starboard_lounge_workbench",
            },
            WalkmeshProbe {
                label: "Cargo Hold Bramble Hammock",
                x: 17.5,
                z: 7.5,
                expected_room: "cargo_hold",
            },
            WalkmeshProbe {
                label: "Port Medical Bay",
                x: -10.5,
                z: -10.5,
                expected_room: "medical_bay",
            },
            WalkmeshProbe {
                label: "Port Dormitory Quarters",
                x: -16.0,
                z: 1.5,
                expected_room: "port_dormitory",
            },
        ],
        "earth_coastal_pier" => &[
            WalkmeshProbe {
                label: "Evacuation Lane boardwalk",
                x: 0.0,
                z: 34.0,
                expected_room: "evacuation_lane",
            },
            WalkmeshProbe {
                label: "Preview Stage",
                x: 0.0,
                z: -14.0,
                expected_room: "preview_stage",
            },
            WalkmeshProbe {
                label: "Jib Crane Berth",
                x: 19.0,
                z: -14.0,
                expected_room: "jib_crane_berth",
            },
            WalkmeshProbe {
                label: "Harmonic Cymatics Buoy Basin",
                x: -24.0,
                z: -14.0,
                expected_room: "cymatic_buoy_basin",
            },
        ],
        "waldaria_sasquatch_canopy" => &[
            WalkmeshProbe {
                label: "Canopy Landing Walkway",
                x: 0.0,
                z: 26.0,
                expected_room: "canopy_landing_walkway",
            },
            WalkmeshProbe {
                label: "Signal Drum Bough",
                x: -24.0,
                z: -4.0,
                expected_room: "signal_drum_bough",
            },
            WalkmeshProbe {
                label: "Waterfall Lip Dam",
                x: 26.0,
                z: -14.0,
                expected_room: "waterfall_lip_dam",
            },
            WalkmeshProbe {
                label: "Plunge Pool Gorge",
                x: 26.0,
                z: -44.0,
                expected_room: "plunge_pool_gorge",
            },
        ],
        _ => &[],
    }
}

fn parse_out_dir() -> Result<PathBuf, String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--out-dir" {
            let dir = args
                .next()
                .ok_or_else(|| "--out-dir requires a directory path".to_string())?;
            return Ok(PathBuf::from(dir));
        }
    }
    Ok(PathBuf::from(env!("CARGO_MANIFEST_DIR")))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = parse_out_dir()?;
    let scenes_dir = out_dir.join("scenes");
    fs::create_dir_all(&scenes_dir)?;

    let zones = build_all_vertical_slice_zones();
    println!(
        "=== Building {} Vertical-Slice Foreplay IR Scenes into {} ===",
        zones.len(),
        out_dir.display()
    );

    for zone in &zones {
        // 1. Structural FmodAreaPackage validation
        zone.package.validate()?;

        // 2. Room visibility BFS verification from the first room
        let start_room = &zone.package.rooms[0].room_id;
        let hop1 = zone.package.visible_rooms(start_room, 1)?;
        let full = zone
            .package
            .visible_rooms(start_room, zone.package.rooms.len())?;
        if full.len() != zone.package.rooms.len() {
            return Err(format!(
                "zone `{}` has disconnected rooms: BFS reached {}/{}",
                zone.id,
                full.len(),
                zone.package.rooms.len()
            )
            .into());
        }

        // 3. Walkmesh elevation & surface probes
        let mut probe_summaries = Vec::new();
        for probe in probes_for_zone(zone.id) {
            let (surface, y, room) = zone
                .package
                .query_walkmesh(probe.x, probe.z)
                .ok_or_else(|| {
                    format!(
                        "walkmesh miss in `{}` at ({}, {}) for `{}`",
                        zone.id, probe.x, probe.z, probe.label
                    )
                })?;
            if room != probe.expected_room {
                return Err(format!(
                    "walkmesh room mismatch in `{}` for `{}`: expected `{}`, got `{}`",
                    zone.id, probe.label, probe.expected_room, room
                )
                .into());
            }
            probe_summaries.push(format!("{room}@y={y:.1}m({surface:?})"));
        }

        // 4. Export canonical IrScene, serialize .fscn, verify lossless parse round-trip, and write
        let ir_scene = export_playable_ir_scene(&zone.package)?;
        let fscn_text = ir_scene.to_fscn_string();
        let reparsed = IrScene::from_fscn_str(&fscn_text)?;
        if reparsed != ir_scene {
            return Err(format!("lossless .fscn round-trip mismatch in `{}`", zone.id).into());
        }

        let dst_path = out_dir.join(zone.scene_rel_path);
        fs::write(&dst_path, &fscn_text)?;

        println!(
            "  [OK] {:<26} rooms={:<2} placements={:<2} walk_tris={:<2} ir_nodes={:<2} bfs_hop1={}/{} bytes={} -> {}",
            zone.id,
            zone.package.rooms.len(),
            zone.package.placements.len(),
            zone.package.walkmesh.len(),
            ir_scene.nodes.len(),
            hop1.len(),
            full.len(),
            fscn_text.len(),
            zone.scene_rel_path
        );
        println!("       walkmesh probes: {}", probe_summaries.join(" | "));
        if zone.id == "platinum_dove" {
            let poly = build_platinum_dove_procedural_geometry();
            let r = &poly.report;
            println!(
                "       Polyamour Ebon-Hawk Shell: parts={} verts={} faces={} tris={} manifold={} boundary_edges={} sop_dag_cooked={} bounds=[{:.1},{:.1},{:.1}]..[{:.1},{:.1},{:.1}]",
                r.part_count,
                r.vertex_count,
                r.face_count,
                r.triangle_count,
                r.is_manifold,
                r.boundary_edge_count,
                r.sop_dag_nodes_cooked,
                r.bounds_min[0],
                r.bounds_min[1],
                r.bounds_min[2],
                r.bounds_max[0],
                r.bounds_max[1],
                r.bounds_max[2],
            );
            for p in &r.parts {
                println!(
                    "         - {:<38} room={:<26} verts={:<4} faces={:<4} tris={:<4} manifold={} bnd={}",
                    p.name,
                    p.room_id,
                    p.vertex_count,
                    p.face_count,
                    p.triangle_count,
                    p.is_manifold,
                    p.boundary_edge_count,
                );
            }
            let room_names: Vec<&str> = zone
                .package
                .rooms
                .iter()
                .map(|rm| rm.room_id.as_str())
                .collect();
            println!("       12-room deckplan: {}", room_names.join(" | "));
        }
    }

    // 5. Write and verify project.foreplay
    let project_toml = build_project_foreplay_toml();
    let project_path = out_dir.join("project.foreplay");
    fs::write(&project_path, &project_toml)?;

    let parsed_project = ProjectSettingsIr::from_toml_str(&project_toml)
        .map_err(|e| format!("project.foreplay parse verification failed: {e}"))?;
    let resolved_main = parsed_project
        .main_scene_path(&project_path)
        .map_err(|e| format!("project.foreplay main_scene resolution failed: {e}"))?;
    if !resolved_main.is_file() {
        return Err(format!(
            "resolved main_scene does not exist: {}",
            resolved_main.display()
        )
        .into());
    }

    // 6. Write and verify open-licensed (CC0-1.0) canonical FPCLIPS1 Instinct animation pack (`starlight_core.fipack`)
    let anim_dir = out_dir.join("assets/animations");
    fs::create_dir_all(&anim_dir)?;
    let fipack_bytes = build_starlight_core_fipack_bytes();
    if !fipack_bytes
        .windows(FIPACK_CLIPS_SECTION_MAGIC.len())
        .any(|w| w == FIPACK_CLIPS_SECTION_MAGIC)
    {
        return Err("starlight_core.fipack missing canonical FPCLIPS1 keyframe section".into());
    }
    let fipack_info = InstinctPackContainerInfo::inspect_fipack_bytes(&fipack_bytes)?;
    let fipack_tier = classify_instinct_license(&fipack_info.header_manifest);
    if fipack_tier != InstinctPackLicenseTier::ShippableOpenLicense {
        return Err("starlight_core.fipack must be ShippableOpenLicense (CC0-1.0)".into());
    }
    let mut probe_rt =
        SharedAnimRuntime::new(RigSkeletonMap::canonical_humanoid(CoordFrame::ForeplayYUpPlusXLeft));
    probe_rt.load_instinct_fipack_bytes(&fipack_bytes)?;
    if probe_rt.clip_bank().len() < 8 {
        return Err(format!(
            "starlight_core.fipack decoded only {} clips into SharedClipBank (expected >= 8)",
            probe_rt.clip_bank().len()
        )
        .into());
    }
    let fipack_path = anim_dir.join("starlight_core.fipack");
    fs::write(&fipack_path, &fipack_bytes)?;

    println!(
        "  [OK] project.foreplay -> main_scene={} ({} Hz) resolved={}",
        parsed_project.main_scene,
        parsed_project.physics_ticks_per_second,
        resolved_main.display()
    );
    println!(
        "  [OK] assets/animations/starlight_core.fipack -> {} / FPCLIPS1 ({} bytes, {} decoded clips, {}, {:?})",
        fipack_info.format_magic,
        fipack_bytes.len(),
        probe_rt.clip_bank().len(),
        fipack_info.header_manifest.license,
        fipack_tier
    );
    Ok(())
}
