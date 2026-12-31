//! Standalone native Foreplay Game Engine runtime executable (`foreplay-player`).
//!
//! Supports:
//! - Automatic embedded `FPCKEXEC` package boot
//! - `--self-test`: Comprehensive end-to-end self-test suite exiting 0
//! - `--run-fscn-headless <path> [ticks]`: Hydrate `.fscn` scene and run at 120 Hz
//! - `--headless --ticks <N>`: Batch headless simulation
//! - `--scene <file.fscn>`: Custom scene loading
//! - `--debug-ipc <127.0.0.1:port>`: Loopback PIE debug server
//! - `--windowed`: Desktop window loop via `winit 0.30`
//! - `--oxide --oxide-manual-sandbox`: Use manual sandbox behavior selection in Oxide
//! - `--windowed --baked-probes FILE [--baked-probe-groups 10]`: Preview a matching scene-space SH9 bake
//! - `--frames N`: Stop after N presented frames in windowed mode
//! - `--mute`: Start the Coastal Temple scene with sound disabled
//! - `--hyper [menu|showcase|LEVEL]`: Play a locally mounted GDS project
//! - `--hyper --delivery|--circuits|--carpentry [--movie NEW.mp4]`: Guided walks
//! - `--showcase [beacon|adventure|drive|skate|fly] [--replay]`: Interactive game trials
//! - `--verify-gameplay [--gallery NEW_DIR]`: Replay and optionally capture all trials
//! - `--benchmark-showcase [--frames N]`: Profile synchronized 720p trial renders

mod baked_probe_view;
mod fernbank_enemies;
mod fernbank_grade;
#[allow(dead_code)]
mod fernbank_hud;
#[allow(dead_code)]
mod fernbank_micro_realism;
#[allow(dead_code)]
mod fernbank_raingame;
#[allow(dead_code)]
mod fernbank_sports;
#[allow(dead_code)]
mod fernbank_vehicles;
mod fernbank_vfx_pass;
#[allow(dead_code)]
mod fernbank_waterfall;
#[allow(dead_code)]
mod fernbank_world_population;
#[allow(dead_code)]
mod fernbank_world_props;
#[allow(dead_code)]
mod fernbank_zones;
mod hyper_actor;
mod hyper_audio;
mod hyper_chart;
mod hyper_draw;
mod hyper_geometry;
mod hyper_inspect;
mod hyper_keys;
mod hyper_land;
mod hyper_light;
mod hyper_link;
mod hyper_preferences;
mod hyper_signs;
mod hyper_starwheel;
mod hyper_story;
#[allow(dead_code)]
mod hyper_survival_world;
mod hyper_view;
mod hyper_widgets;
mod local_apps;
mod oxide_mst_view;
mod presentation;
mod showcase_audio;
mod showcase_beacons;
mod showcase_biome;
mod showcase_botany;
mod showcase_coast;
mod showcase_conditions;
mod showcase_district;
mod showcase_draw;
mod showcase_grove;
mod showcase_headlands;
mod showcase_hud;
mod showcase_landmarks;
mod showcase_mesh;
mod showcase_models;
mod showcase_pose;
mod showcase_view;
mod showcase_village;
mod showcase_waypoints;
mod showcase_wisp;
mod temple_sound;
mod temple_view;

use bevy_math::{Vec2, Vec3};
use foreplay_ir::{IrScene, IrValue, NodeId};
use foreplay_platform::KeyCode as PlatformKeyCode;
use foreplay_platform::input_map::InputEvent;
use foreplay_player::portable_persona::PortablePersonaScene;
use foreplay_player::runtime::create_ir_node;
use foreplay_player::showcase::Game;
use foreplay_player::{
    DebugCommand, DebugEvent, DebugIpcClient, HydratedGameSession, PlayerBootMode, PlayerRuntime,
    SessionTelemetryReceipt, detect_current_exe_embedded_pack, embed_pack_trailer,
    extract_embedded_pack_from_bytes, pack_node_id,
};
use foreplay_polyamour::{PolyLinkMessage, PolyamourLiveLinkClient};
use foreplay_render::SurfaceSwapchainPresenter;
use std::num::NonZeroU32;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

fn main() {
    let mut args: Vec<String> = std::env::args().collect();
    if let Err(e) = local_apps::launch(&mut args) {
        eprintln!("{e}");
        std::process::exit(2);
    }
    if baked_probe_view::Launch::requested(&args)
        && (!args.iter().any(|arg| arg == "--windowed")
            || args.iter().any(|arg| {
                matches!(
                    arg.as_str(),
                    "--oxide"
                        | "--mst"
                        | "--oxide-join"
                        | "--oxide-host"
                        | "--hyper"
                        | "--fernbank"
                        | "--atheneon"
                        | "--raingame"
                        | "--showcase"
                        | "--benchmark-showcase"
                        | "--verify-gameplay"
                        | "--self-test"
                        | "--run-fscn-headless"
                        | "--headless"
                )
            }))
    {
        eprintln!("Baked probes require ordinary --windowed scene playback");
        std::process::exit(2);
    }
    // A locally packaged macOS trial app opens the course chooser on launch.
    if std::path::Path::new(&args[0])
        .file_stem()
        .is_some_and(|stem| stem == "coastal-trials")
        && !args
            .iter()
            .any(|s| s.starts_with("--") && !matches!(s.as_str(), "--mute" | "--frames"))
    {
        args.push("--showcase".into());
    }

    if args
        .iter()
        .any(|a| matches!(a.as_str(), "--atheneon" | "--raingame"))
        && !args.iter().any(|a| a == "--fernbank")
    {
        args.push("--fernbank".into());
    }
    if let Some(index) = args.iter().position(|arg| arg == "--oxide-export-terrain") {
        let result = args
            .get(index + 1)
            .filter(|arg| !arg.starts_with("--"))
            .ok_or_else(|| "Usage: foreplay-player --oxide-export-terrain <directory>".to_owned())
            .and_then(|dir| oxide_mst_view::terrain_source::export(std::path::Path::new(dir)));
        if let Err(error) = result {
            eprintln!("{error}");
            std::process::exit(2);
        }
        return;
    }
    if let Some(index) = args.iter().position(|arg| arg == "--oxide-host") {
        let result = (|| {
            let address = args
                .get(index + 1)
                .ok_or("pass a socket address to --oxide-host")?
                .parse()
                .map_err(|_| "invalid Oxide host socket address")?;
            let save_path = oxide_path_arg(&args, "--oxide-save")?;
            oxide_mst_view::host_lan(address, save_path)
        })();
        if let Err(error) = result {
            eprintln!("{error}");
            std::process::exit(2);
        }
        return;
    }
    if args
        .iter()
        .any(|a| matches!(a.as_str(), "--oxide" | "--mst" | "--oxide-join"))
    {
        if let Err(error) = oxide_join_args(&args) {
            eprintln!("{error}");
            std::process::exit(2);
        }
        run_windowed(IrScene::new("OxideFramework"), None, &args, None);
        return;
    }
    if args
        .iter()
        .any(|a| matches!(a.as_str(), "--hyper" | "--fernbank"))
    {
        let options = hyper_view::Options::parse(&args).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2);
        });
        if let Some(i) = args.iter().position(|a| a == "--movie") {
            let Some(out) = args.get(i + 1).filter(|s| !s.starts_with("--")) else {
                eprintln!("Pass --movie NEW.mp4");
                std::process::exit(2)
            };
            if args.iter().any(|s| s == "--gallery") {
                eprintln!("Choose --movie or --gallery");
                std::process::exit(2)
            }
            if let Err(e) = hyper_view::movie::record(options, std::path::Path::new(out)) {
                eprintln!("{e}");
                std::process::exit(1)
            }
        } else if let Some(i) = args.iter().position(|a| a == "--gallery") {
            let Some(dir) = args.get(i + 1).filter(|s| !s.starts_with("--")) else {
                eprintln!("Pass --gallery NEW_DIR");
                std::process::exit(2)
            };
            if let Err(e) = hyper_view::gallery(options, std::path::Path::new(dir)) {
                eprintln!("{e}");
                std::process::exit(1)
            }
        } else {
            run_windowed(IrScene::new("MountedGame"), None, &args, None);
        }
        return;
    }
    if args.iter().any(|a| a == "--benchmark-showcase") {
        let result = window_frame_limit(&args)
            .map_err(str::to_owned)
            .and_then(|n| showcase_draw::benchmark(n.unwrap_or(60)));
        if let Err(message) = result {
            eprintln!("{message}");
            std::process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--verify-gameplay") {
        let gallery = args.iter().position(|a| a == "--gallery").map(|i| {
            args.get(i + 1)
                .filter(|s| !s.starts_with("--"))
                .map(std::path::Path::new)
                .unwrap_or_else(|| {
                    eprintln!("--gallery requires an unused directory path");
                    std::process::exit(2);
                })
        });
        if let Err(error) = showcase_view::verify(gallery) {
            eprintln!("Gameplay verification failed: {error}");
            std::process::exit(1);
        }
        return;
    }
    if let Some(i) = args.iter().position(|s| s == "--showcase") {
        let name = args
            .get(i + 1)
            .filter(|s| !s.starts_with("--"))
            .map_or("beacon", String::as_str);
        let game = Game::parse(name).unwrap_or_else(|| {
            eprintln!("Choose --showcase beacon, adventure, drive, skate or fly");
            std::process::exit(2);
        });
        // The individual trials hydrate their own IR when selected.
        run_windowed(IrScene::new("CoastalTrials"), None, &args, Some(game));
        return;
    }
    // 1. Check for --self-test flag
    if args.iter().any(|a| a == "--self-test") {
        run_self_test();
        return;
    }

    // 1b. Check for --run-fscn-headless <path> [ticks]
    if let Some((path, headless_ticks)) = parse_run_fscn_headless_args(&args) {
        match run_fscn_headless_file(&path, headless_ticks) {
            Ok(receipt) => {
                println!(
                    "Foreplay 120Hz Hydrated Session [{}]: ticks={}, subsystems={:?}, camera_pos={:?}, water_height={:?}, sky_daylight={:?}, state_hash=0x{:016x}",
                    receipt.scene_name,
                    receipt.frame_count,
                    receipt.active_subsystems,
                    receipt.camera_pos,
                    receipt.water_height_at_origin,
                    receipt.sky_daylight_factor,
                    receipt.state_hash_u64,
                );
                return;
            }
            Err(err) => {
                eprintln!("Error running --run-fscn-headless {path}: {err}");
                std::process::exit(1);
            }
        }
    } else if args.iter().any(|a| a == "--run-fscn-headless") {
        eprintln!("Usage: foreplay-player --run-fscn-headless <path.fscn> [ticks]");
        std::process::exit(1);
    }

    // 2. Check for embedded FPCKEXEC package in current binary
    if let Ok(Some(pack_bytes)) = detect_current_exe_embedded_pack() {
        println!(
            "Booting self-contained FPCKEXEC binary: detected {} embedded pack bytes",
            pack_bytes.len()
        );
        let scene = load_scene_from_pack_bytes(&pack_bytes)
            .unwrap_or_else(|_| IrScene::new("EmbeddedGame"));
        boot_runtime(scene, &args, PlayerBootMode::EmbeddedFpck);
        return;
    }

    // 3. Parse command-line flags
    let mut scene_path: Option<String> = None;
    let mut debug_ipc_addr: Option<String> = None;
    let mut ticks: Option<u32> = None;
    let mut windowed = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--scene" if args.get(i + 1).is_some_and(|s| !s.starts_with("--")) => {
                scene_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--scene" => {
                eprintln!("--scene requires a path to a .fscn file");
                std::process::exit(2);
            }
            "--debug-ipc" if i + 1 < args.len() => {
                debug_ipc_addr = Some(args[i + 1].clone());
                i += 2;
            }
            "--ticks" if i + 1 < args.len() => {
                ticks = args[i + 1].parse().ok();
                i += 2;
            }
            "--headless" => {
                if ticks.is_none() {
                    ticks = Some(60);
                }
                i += 1;
            }
            "--windowed" => {
                windowed = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    // Build or load scene
    let (scene, personas) = if let Some(path) = &scene_path {
        load_scene_from_path(path).unwrap_or_else(|error| {
            eprintln!("Cannot launch scene {path}: {error}");
            std::process::exit(1);
        })
    } else {
        (create_default_demo_scene(), PortablePersonaScene::default())
    };

    let mode = if let Some(n) = ticks {
        PlayerBootMode::Headless { ticks: n }
    } else if let Some(ref p) = scene_path {
        PlayerBootMode::ExternalFpck(p.clone())
    } else {
        PlayerBootMode::Headless { ticks: 60 }
    };

    if windowed {
        run_windowed_with_personas(scene, debug_ipc_addr.as_deref(), &args, None, personas);
    } else {
        boot_runtime_with_ipc(
            scene,
            ticks.unwrap_or(60),
            debug_ipc_addr.as_deref(),
            mode,
            personas,
        );
    }
}

fn boot_runtime_with_ipc(
    scene: IrScene,
    ticks: u32,
    debug_ipc_addr: Option<&str>,
    mode: PlayerBootMode,
    personas: PortablePersonaScene,
) {
    println!("Foreplay Player Runtime v1.0.0 initializing ({mode:?})...");
    let mut runtime = PlayerRuntime::new(scene);
    for (&id, instance) in personas.instances() {
        println!(
            "Persona node {} revision {}: {} controls, {} source skins, {} source clips",
            id.index,
            instance.revision,
            instance.controls.len(),
            instance.source_skins,
            instance.source_clips,
        );
        if let Some(clip) = instance.selected_clip() {
            println!("Persona node {} playing clip '{clip}'", id.index);
        }
    }
    runtime.set_portable_personas(personas);

    if let Some(addr) = debug_ipc_addr {
        match runtime.bind_debug_server(addr) {
            Ok(bound) => println!("Debug IPC server listening on {bound}"),
            Err(e) => eprintln!("Failed to bind debug IPC server on {addr}: {e}"),
        }
    }

    let summary = runtime.run_headless_ticks(ticks, 1.0 / 60.0);
    println!(
        "Foreplay Player Runtime finished: tick={}, bodies={}, coroutines={}",
        summary.tick, summary.active_physics_bodies, summary.active_coroutines
    );
}

fn boot_runtime(scene: IrScene, args: &[String], mode: PlayerBootMode) {
    let ticks = args
        .iter()
        .position(|a| a == "--ticks")
        .and_then(|pos| args.get(pos + 1))
        .and_then(|t| t.parse().ok())
        .unwrap_or(60);

    let debug_ipc = args
        .iter()
        .position(|a| a == "--debug-ipc")
        .and_then(|pos| args.get(pos + 1))
        .map(|s| s.as_str());

    if args.iter().any(|a| a == "--windowed") {
        run_windowed(scene, debug_ipc, args, None);
    } else {
        boot_runtime_with_ipc(
            scene,
            ticks,
            debug_ipc,
            mode,
            PortablePersonaScene::default(),
        );
    }
}

/// Executes the comprehensive self-test suite verifying:
/// 1. 3D physics + GDScript coroutines + GDExtension initialization
/// 2. Hardware wgpu offscreen rendering
/// 3. Remote PIE TCP Debug IPC server & client communication
/// 4. Breakpoint suspension, state inspection, feel knob tuning & resume
/// 5. Self-contained FPCKEXEC binary embedding & extraction round-trip
fn run_self_test() {
    println!("============================================================");
    println!(" FOREPLAY PLAYER RUNTIME: RUNNING COMPREHENSIVE SELF-TEST  ");
    println!("============================================================");

    // 1. Create a rich test scene
    let mut scene = IrScene::new("SelfTestScene");

    let player_id = NodeId {
        generation: NonZeroU32::new(1).unwrap(),
        index: 1,
    };
    let mut player_node = create_ir_node(player_id, "Player", "RigidBody3D");
    player_node
        .properties
        .insert("position".into(), IrValue::Vec3([0.0, 5.0, 0.0]));
    player_node.properties.insert(
        "script_source".into(),
        IrValue::String(
            "extends RigidBody3D\n\
            var jump_power: float = 10.0\n\
            var step_count: int = 0\n\
            func _ready():\n\
                print(\"SelfTest script ready\")\n\
            func _process(delta: float):\n\
                step_count += 1\n\
            func _physics_process(delta: float):\n\
                pass\n"
                .into(),
        ),
    );
    player_node.properties.insert(
        "script_path".into(),
        IrValue::String("res://scripts/player.gd".into()),
    );
    scene.nodes.insert(player_id, player_node);

    let ground_id = NodeId {
        generation: NonZeroU32::new(1).unwrap(),
        index: 2,
    };
    let mut ground_node = create_ir_node(ground_id, "Ground", "StaticBody3D");
    ground_node
        .properties
        .insert("position".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
    ground_node
        .properties
        .insert("albedo_color".into(), IrValue::Color([0.1, 0.6, 0.2, 1.0]));
    scene.nodes.insert(ground_id, ground_node);

    println!("[1/6] Booting PlayerRuntime with 3D physics + GDScript + GDExtension...");
    let mut runtime = PlayerRuntime::new(scene);
    assert_eq!(runtime.physics_space.bodies.len(), 2);
    assert!(runtime.gdext_host.class_db.class_count() > 100);
    println!(
        "      Physics bodies registered: {}",
        runtime.physics_space.bodies.len()
    );
    println!(
        "      GDExtension classes synchronized: {}",
        runtime.gdext_host.class_db.class_count()
    );

    println!("[2/6] Testing hardware offscreen wgpu PBR rendering...");
    let frame = runtime
        .render_rgba(128, 128)
        .expect("wgpu offscreen render succeeds");
    assert_eq!(frame.width, 128);
    assert_eq!(frame.height, 128);
    assert_eq!(frame.rgba8.len(), 128 * 128 * 4);
    println!(
        "      Hardware render output: 128x128 RGBA8 ({} bytes), adapter: {}",
        frame.rgba8.len(),
        frame.telemetry.adapter_name
    );

    println!("[3/6] Starting Remote PIE TCP IPC Debug Server on loopback...");
    let bind_addr = runtime
        .bind_debug_server("127.0.0.1:0")
        .expect("server binds");
    let mut client = DebugIpcClient::connect(bind_addr).expect("debug client connects");
    println!("      Debug server listening on {bind_addr}, client connected");

    println!("[4/6] Executing PIE debug protocol validation...");
    // Ping -> Pong
    let pong = sync_request(&mut client, &mut runtime, &DebugCommand::Ping);
    assert_eq!(pong, DebugEvent::Pong);
    println!("      Verified: Ping -> Pong");

    // GetSceneTree
    let tree = sync_request(&mut client, &mut runtime, &DebugCommand::GetSceneTree);
    match tree {
        DebugEvent::SceneTreeSnapshot {
            node_count,
            ref nodes,
            ..
        } => {
            assert!(node_count >= 2);
            assert!(nodes.iter().any(|n| n.name == "Player"));
            println!("      Verified: SceneTreeSnapshot with {node_count} nodes");
        }
        other => panic!("expected SceneTreeSnapshot, got {other:?}"),
    }

    // SetBreakpoint -> StepFrame -> PausedAtBreakpoint
    let bp_ack = sync_request(
        &mut client,
        &mut runtime,
        &DebugCommand::SetBreakpoint {
            script_path: "res://scripts/player.gd".into(),
            line: 7,
            enabled: true,
        },
    );
    assert!(matches!(bp_ack, DebugEvent::Ack { .. }));
    println!("      Verified: SetBreakpoint on res://scripts/player.gd:7");

    let step_summary = runtime.step_frame(0.016);
    assert!(step_summary.paused, "Runtime should pause on breakpoint!");
    assert!(step_summary.hit_breakpoint.is_some());

    let paused_event = client.read_event().expect("read breakpoint event");
    match paused_event {
        DebugEvent::PausedAtBreakpoint {
            script_path, line, ..
        } => {
            assert_eq!(script_path, "res://scripts/player.gd");
            assert_eq!(line, 7);
            println!("      Verified: PausedAtBreakpoint caught on {script_path}:{line}");
        }
        other => panic!("expected PausedAtBreakpoint, got {other:?}"),
    }

    // Step single frame while paused
    let step_ack = sync_request(&mut client, &mut runtime, &DebugCommand::StepFrame);
    assert!(matches!(step_ack, DebugEvent::Ack { .. }));
    println!("      Verified: Single frame stepped while paused");

    // Tune Feel Knob
    let knob_ack = sync_request(
        &mut client,
        &mut runtime,
        &DebugCommand::SetFeelKnob {
            name: "jump_gravity".into(),
            value: 28.5,
        },
    );
    assert!(matches!(knob_ack, DebugEvent::Ack { .. }));
    assert_eq!(*runtime.feel_knobs().get("jump_gravity").unwrap(), 28.5);
    println!("      Verified: Live feel knob tuning ('jump_gravity' -> 28.5)");

    // Resume
    let resume_ack = sync_request(&mut client, &mut runtime, &DebugCommand::Resume);
    assert!(matches!(resume_ack, DebugEvent::Ack { .. }));
    assert!(!runtime.is_paused());
    println!("      Verified: Runtime resumed successfully");

    println!("[5/6] Testing FPCKEXEC self-contained binary trailer embedding & extraction...");
    let dummy_exe = b"MZ_STUB_EXECUTABLE_BASE_PAYLOAD_FOREPLAY_V1";
    let mock_pack = b"FPCK_BINARY_DATA_WITH_MULTIPLE_SCENES_AND_TEXTURES";
    let embedded = embed_pack_trailer(dummy_exe, mock_pack);
    let extracted = extract_embedded_pack_from_bytes(&embedded)
        .expect("extraction succeeds")
        .expect("pack found");
    assert_eq!(extracted, mock_pack);
    println!(
        "      Verified: Embedded FPCKEXEC binary trailer round-trip verified ({} bytes total)",
        embedded.len()
    );

    println!(
        "[6/6] Testing live poly:// PLNK mid-gameplay mesh & RapierSpace3D collider hot-streaming..."
    );
    let poly_addr = runtime
        .bind_polyamour_live_link("127.0.0.1:0")
        .expect("polyamour live-link server binds");
    let mut link_client =
        PolyamourLiveLinkClient::connect_timeout(poly_addr, std::time::Duration::from_secs(2))
            .expect("polyamour live-link client connects");

    // Impart high dynamic velocity and momentum to the moving player body
    let moving_vel = Vec3::new(12.5, 0.0, 3.2);
    let moving_ang = Vec3::new(0.0, 1.5, 0.0);
    runtime
        .physics_space
        .set_body_velocity(player_id, moving_vel);
    runtime
        .physics_space
        .set_body_angular_velocity(player_id, moving_ang);

    let pre_sync_vel = runtime.physics_space.get_body_velocity(player_id).unwrap();
    let pre_sync_ang = runtime
        .physics_space
        .get_body_angular_velocity(player_id)
        .unwrap();
    assert_eq!(pre_sync_vel, moving_vel);
    assert_eq!(pre_sync_ang, moving_ang);

    // Stream mid-gameplay MeshDeltaSync for ground geometry with grind_edge and collision_trimesh
    let packed_ground = pack_node_id(ground_id);
    let delta = PolyLinkMessage::MeshDeltaSync {
        node_id: packed_ground,
        revision: 42,
        updated_vertices: vec![
            (0, [0.0, 0.0, 0.0]),
            (1, [10.0, 1.5, 0.0]),
            (2, [10.0, 1.5, 10.0]),
            (3, [0.0, 0.0, 10.0]),
        ],
        replaced_faces: Some(vec![vec![0, 1, 2], vec![0, 2, 3]]),
        edge_tags: vec![([1, 2], "grind_edge".to_string())],
        face_tags: vec![
            (0, "collision_trimesh".to_string()),
            (1, "collision_trimesh".to_string()),
        ],
    };

    link_client
        .send_message(&delta)
        .expect("send delta succeeds");
    let polled = runtime.poll_polyamour_live_link_timeout(std::time::Duration::from_millis(500));
    assert!(polled > 0, "Server must have polled at least 1 message");

    // Client receives Ack { revision: 42 }
    let start_read = std::time::Instant::now();
    let mut client_replies = Vec::new();
    while start_read.elapsed() < std::time::Duration::from_millis(500) {
        if let Ok(msgs) = link_client.try_recv_messages()
            && !msgs.is_empty()
        {
            client_replies = msgs;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(
        client_replies
            .iter()
            .any(|m| matches!(m, PolyLinkMessage::Ack { revision: 42 })),
        "Client must receive Ack for revision 42"
    );

    // Verify ground state updated in runtime
    let ground_state = runtime
        .live_polyamour_meshes()
        .get(&ground_id)
        .expect("ground state exists in live_polyamour_meshes");
    assert_eq!(ground_state.revision, 42);
    assert_eq!(
        ground_state.compiled_bundle.grind_rail_splines.len(),
        1,
        "Grind rail spline extracted"
    );
    assert!(
        !ground_state.compiled_bundle.trimesh_collider.0.is_empty(),
        "TriMesh vertices present"
    );

    // Verify ground collider in RapierSpace3D was hot-rebuilt as TriMesh
    let ground_collider_handle = runtime
        .physics_space
        .node_to_collider
        .get(&ground_id)
        .copied()
        .expect("ground collider handle");
    let ground_collider = runtime
        .physics_space
        .colliders
        .get(ground_collider_handle)
        .expect("ground collider in space");
    assert!(
        ground_collider.shape().as_trimesh().is_some(),
        "Collider must be a TriMesh"
    );

    // Verify dynamic player body momentum was completely preserved (zero momentum loss)
    let post_sync_vel = runtime.physics_space.get_body_velocity(player_id).unwrap();
    let post_sync_ang = runtime
        .physics_space
        .get_body_angular_velocity(player_id)
        .unwrap();
    assert_eq!(
        post_sync_vel, pre_sync_vel,
        "Dynamic player linear velocity preserved with zero momentum loss"
    );
    assert_eq!(
        post_sync_ang, pre_sync_ang,
        "Dynamic player angular velocity preserved with zero momentum loss"
    );
    println!(
        "      Verified: Mid-gameplay poly:// live-link MeshDeltaSync hot-rebuilt collider & splines with zero player momentum loss"
    );

    println!(
        "[7/7] Verifying MegawaveWorldRuntime (WorldField + Continuum + Tessera + Clipmap + Flora + Zero-WAV Audio)..."
    );
    let mut megawave = foreplay_player::MegawaveWorldRuntime::new(
        Some(&runtime.render_device),
        0x4D45_4741,
        Vec3::new(0.0, 2.0, 0.0),
    )
    .expect("MegawaveWorldRuntime initializes");
    megawave.enqueue_event(foreplay_player::MegawaveCausalEvent::Rain {
        center: Vec3::new(0.0, 2.0, 0.0),
        radius_m: 3.0,
        intensity: 0.85,
    });
    megawave.enqueue_event(foreplay_player::MegawaveCausalEvent::TireRut {
        center: Vec3::new(-2.0, 2.0, 0.0),
        velocity: Vec3::new(8.0, 0.0, 1.5),
        load_n: 4200.0,
        area_m2: 0.045,
    });
    let cam = foreplay_render::PerspectiveCamera3D::new(Vec3::new(0.0, 4.0, 6.0), 60.0, 16.0 / 9.0);
    let mw_receipt = megawave
        .step(Some(&runtime.render_device), 1.0 / 60.0, &[], &cam)
        .expect("MegawaveWorldRuntime step succeeds");
    assert!(mw_receipt.tessera_dgf_blocks >= 1 && mw_receipt.relightable_splat_count >= 1);
    println!(
        "      Verified: MegawaveWorldRuntime tick={} cells={} dgf_blocks={} splats={} modal_rms={:.4} canopy_rms={:.4}",
        mw_receipt.tick,
        mw_receipt.populated_cells,
        mw_receipt.tessera_dgf_blocks,
        mw_receipt.relightable_splat_count,
        mw_receipt.modal_audio_rms,
        mw_receipt.canopy_audio_rms,
    );

    println!("============================================================");
    println!(" ALL SELF-TESTS PASSED (100% GREEN) — EXITING CODE 0       ");
    println!("============================================================");
}

fn sync_request(
    client: &mut DebugIpcClient,
    runtime: &mut PlayerRuntime,
    cmd: &DebugCommand,
) -> DebugEvent {
    client.send_command(cmd).expect("send cmd succeeds");
    runtime.poll_debug_ipc_timeout(std::time::Duration::from_millis(500));
    client.read_event().expect("read event succeeds")
}

/// Interactive input + swapchain-blit controller for generic `.fscn` scenes launched in
/// `--windowed` mode (forwarding WASD / Arrow / Space / E into both [`HydratedGameSession`]
/// and [`PlayerRuntime::input_server`] and uploading rendered RGBA8 frames into the swapchain).
struct GenericFscnView {
    session: HydratedGameSession,
    pressed_keys: std::collections::BTreeSet<KeyCode>,
    jump_queued: bool,
    interact_queued: bool,
    blitter: wgpu::util::TextureBlitter,
    staging: Option<(wgpu::Texture, u32, u32, wgpu::TextureFormat)>,
}

impl GenericFscnView {
    fn new(scene: IrScene, device: &wgpu::Device, swapchain_format: wgpu::TextureFormat) -> Self {
        Self {
            session: HydratedGameSession::from_ir_scene(scene),
            pressed_keys: std::collections::BTreeSet::new(),
            jump_queued: false,
            interact_queued: false,
            blitter: wgpu::util::TextureBlitter::new(device, swapchain_format),
            staging: None,
        }
    }

    fn map_platform_key(code: KeyCode) -> Option<PlatformKeyCode> {
        match code {
            KeyCode::KeyW => Some(PlatformKeyCode::KeyW),
            KeyCode::KeyA => Some(PlatformKeyCode::KeyA),
            KeyCode::KeyS => Some(PlatformKeyCode::KeyS),
            KeyCode::KeyD => Some(PlatformKeyCode::KeyD),
            KeyCode::KeyE => Some(PlatformKeyCode::KeyE),
            KeyCode::Space => Some(PlatformKeyCode::Space),
            KeyCode::ArrowUp => Some(PlatformKeyCode::ArrowUp),
            KeyCode::ArrowDown => Some(PlatformKeyCode::ArrowDown),
            KeyCode::ArrowLeft => Some(PlatformKeyCode::ArrowLeft),
            KeyCode::ArrowRight => Some(PlatformKeyCode::ArrowRight),
            KeyCode::ShiftLeft => Some(PlatformKeyCode::ShiftLeft),
            KeyCode::ShiftRight => Some(PlatformKeyCode::ShiftRight),
            KeyCode::Enter => Some(PlatformKeyCode::Enter),
            KeyCode::Tab => Some(PlatformKeyCode::Tab),
            _ => None,
        }
    }

    fn key(&mut self, code: KeyCode, pressed: bool, runtime: Option<&mut PlayerRuntime>) {
        if pressed {
            self.pressed_keys.insert(code);
            if code == KeyCode::Space {
                self.jump_queued = true;
            }
            if code == KeyCode::KeyE {
                self.interact_queued = true;
            }
        } else {
            self.pressed_keys.remove(&code);
        }

        if let (Some(rt), Some(pk)) = (runtime, Self::map_platform_key(code)) {
            let shift = self.pressed_keys.contains(&KeyCode::ShiftLeft)
                || self.pressed_keys.contains(&KeyCode::ShiftRight);
            rt.input_server.feed_event(InputEvent::Key {
                key: pk,
                pressed,
                ctrl: false,
                shift,
                alt: false,
                meta: false,
            });
        }
    }

    fn focus_lost(&mut self, mut runtime: Option<&mut PlayerRuntime>) {
        let held: Vec<KeyCode> = self.pressed_keys.iter().copied().collect();
        self.pressed_keys.clear();
        self.jump_queued = false;
        self.interact_queued = false;
        if let Some(rt) = runtime.as_mut() {
            for code in held {
                if let Some(pk) = Self::map_platform_key(code) {
                    rt.input_server.feed_event(InputEvent::Key {
                        key: pk,
                        pressed: false,
                        ctrl: false,
                        shift: false,
                        alt: false,
                        meta: false,
                    });
                }
            }
        }
    }

    fn step(&mut self, runtime: &mut PlayerRuntime) {
        let mut x = 0.0_f32;
        let mut y = 0.0_f32;
        if self.pressed_keys.contains(&KeyCode::KeyA)
            || self.pressed_keys.contains(&KeyCode::ArrowLeft)
        {
            x -= 1.0;
        }
        if self.pressed_keys.contains(&KeyCode::KeyD)
            || self.pressed_keys.contains(&KeyCode::ArrowRight)
        {
            x += 1.0;
        }
        if self.pressed_keys.contains(&KeyCode::KeyW)
            || self.pressed_keys.contains(&KeyCode::ArrowUp)
        {
            y += 1.0;
        }
        if self.pressed_keys.contains(&KeyCode::KeyS)
            || self.pressed_keys.contains(&KeyCode::ArrowDown)
        {
            y -= 1.0;
        }
        let jump = std::mem::take(&mut self.jump_queued);
        let interact = std::mem::take(&mut self.interact_queued);

        self.session
            .apply_generic_input(Vec2::new(x, y), jump, interact);
        // Step HydratedGameSession at 120 Hz (2 fixed substeps per 60 Hz frame).
        self.session.step_120hz();
        self.session.step_120hz();

        // Mirror live focal movement back onto the scene's primary player/hero node so
        // `runtime.render_rgba` reflects interactive WASD/Space/Arrow movement immediately.
        let focal = self.session.focal_position().to_array();
        if let Some(player_node) = runtime
            .scene_tree
            .active_scene
            .nodes
            .values_mut()
            .find(|n| {
                n.groups.iter().any(|g| g == "players" || g == "hero")
                    || n.class_name == "CharacterBody3D"
                    || n.name.to_ascii_lowercase().contains("player")
                    || n.name.to_ascii_lowercase().contains("hero")
            })
        {
            player_node
                .properties
                .insert("position".into(), IrValue::Vec3(focal));
        }
    }

    fn draw(&mut self, runtime: &mut PlayerRuntime, target: &wgpu::Texture) -> Result<(), String> {
        let width = target.width().max(1);
        let height = target.height().max(1);
        let rendered = runtime
            .render_rgba(width, height)
            .map_err(|err| format!("generic .fscn render_rgba failed: {err}"))?;
        let device = runtime
            .render_device
            .device()
            .ok_or("missing GPU device for generic .fscn blit")?;
        let queue = runtime
            .render_device
            .queue()
            .ok_or("missing GPU queue for generic .fscn blit")?;

        let src_format = if target.format().is_srgb() {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };

        let needs_recreate = !matches!(
            &self.staging,
            Some((_, w, h, fmt)) if *w == rendered.width && *h == rendered.height && *fmt == src_format
        );
        if needs_recreate {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("generic_fscn_rgba8_staging"),
                size: wgpu::Extent3d {
                    width: rendered.width.max(1),
                    height: rendered.height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: src_format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            self.staging = Some((tex, rendered.width, rendered.height, src_format));
        }

        let Some((staging_tex, tex_w, tex_h, _)) = &self.staging else {
            return Err("missing staging texture for generic .fscn blit".into());
        };
        let expected_bytes = (*tex_w as usize)
            .saturating_mul(*tex_h as usize)
            .saturating_mul(4);
        if rendered.rgba8.len() < expected_bytes {
            return Err(format!(
                "short RGBA8 buffer: got {} bytes, need {expected_bytes}",
                rendered.rgba8.len()
            ));
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: staging_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rendered.rgba8[..expected_bytes],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * (*tex_w)),
                rows_per_image: Some(*tex_h),
            },
            wgpu::Extent3d {
                width: *tex_w,
                height: *tex_h,
                depth_or_array_layers: 1,
            },
        );

        let src_view = staging_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let dst_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("generic_fscn_swapchain_blit"),
        });
        self.blitter.copy(device, &mut encoder, &src_view, &dst_view);
        queue.submit(Some(encoder.finish()));
        Ok(())
    }
}

/// Minimal winit 0.30 desktop window runner
struct PlayerApp {
    scene: IrScene,
    personas: PortablePersonaScene,
    debug_ipc_addr: Option<String>,
    runtime: Option<PlayerRuntime>,
    window: Option<Arc<Window>>,
    presenter: Option<SurfaceSwapchainPresenter<'static>>,
    baked_probe_launch: Option<baked_probe_view::Launch>,
    baked_probe_view: Option<baked_probe_view::View>,
    generic_fscn: Option<GenericFscnView>,
    temple: Option<temple_view::TempleView>,
    mounted: Option<hyper_view::Options>,
    hyper: Option<hyper_view::View>,
    oxide_mode: bool,
    oxide_island: bool,
    oxide_manual_sandbox: bool,
    oxide_join: Option<OxideJoin>,
    oxide: Option<oxide_mst_view::OxideMstView>,
    trial: Option<(Game, bool, bool)>,
    showcase: Option<showcase_view::ShowcaseView>,
    max_frames: Option<u64>,
    presented: u64,
    retry: presentation::Retry,
    muted: bool,
    cursor_captured: bool,
    failure: Option<String>,
}

impl PlayerApp {
    fn sync_cursor_capture(&mut self) {
        let want = self
            .hyper
            .as_ref()
            .is_some_and(hyper_view::View::wants_cursor_capture)
            || self
                .oxide
                .as_ref()
                .is_some_and(oxide_mst_view::OxideMstView::wants_cursor_capture);
        if want == self.cursor_captured {
            return;
        }
        if let Some(window) = &self.window {
            if want {
                let grabbed = window
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined))
                    .is_ok();
                if grabbed {
                    window.set_cursor_visible(false);
                    self.cursor_captured = true;
                } else if let Some(view) = &mut self.hyper {
                    view.release_cursor_capture();
                } else if let Some(view) = &mut self.oxide {
                    view.release_cursor_capture();
                }
            } else {
                let _ = window.set_cursor_grab(CursorGrabMode::None);
                window.set_cursor_visible(true);
                self.cursor_captured = false;
            }
        } else {
            self.cursor_captured = false;
        }
    }
}

impl ApplicationHandler for PlayerApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let temple = self
                .scene
                .nodes
                .values()
                .any(|node| node.properties.contains_key("temple_route"))
                .then(|| HydratedGameSession::from_ir_scene(self.scene.clone()))
                .filter(|session| session.temple_walk.is_some());
            let (title, width, height) = if let Some(options) = &self.mounted {
                (options.profile.window_title(), 1280., 720.)
            } else if self.oxide_mode {
                (oxide_mst_view::OXIDE_WINDOW_TITLE, 1280.0, 720.0)
            } else if self.trial.is_some() {
                ("Coastal Trials  •  Foreplay", 1280.0, 720.0)
            } else if temple.is_some() {
                ("Coastal Temple Island  •  Foreplay", 1152.0, 648.0)
            } else {
                ("Foreplay Player Runtime", 800.0, 600.0)
            };
            let win_attrs = WindowAttributes::default()
                .with_title(title)
                .with_inner_size(winit::dpi::LogicalSize::new(width, height));
            if let Ok(win) = event_loop.create_window(win_attrs) {
                let arc_win = Arc::new(win);
                self.window = Some(arc_win.clone());

                let mut runtime = PlayerRuntime::new(self.scene.clone());
                runtime.set_portable_personas(std::mem::take(&mut self.personas));
                let has_personas = !runtime.portable_personas().instances().is_empty();
                if let Some(ref addr) = self.debug_ipc_addr {
                    let _ = runtime.bind_debug_server(addr);
                }

                if let (Some(adapter), Some(device)) = (
                    runtime.render_device.adapter(),
                    runtime.render_device.device(),
                ) && let Ok(surface) = runtime
                    .render_device
                    .instance()
                    .create_surface(arc_win.clone())
                {
                    let size = arc_win.inner_size();
                    let presenter = SurfaceSwapchainPresenter::new(
                        surface,
                        adapter,
                        device,
                        size.width.max(1),
                        size.height.max(1),
                        true,
                    );
                    if let Some(launch) = &self.baked_probe_launch {
                        self.baked_probe_view = Some(baked_probe_view::View::new(
                            launch,
                            device,
                            presenter.format(),
                        ));
                    } else if has_personas {
                        self.baked_probe_view = Some(baked_probe_view::View::from_scene(
                            Default::default(),
                            device,
                            presenter.format(),
                        ));
                    }
                    if let Some(options) = self.mounted.clone() {
                        let Some(queue) = runtime.render_device.queue() else {
                            self.failure = Some("Missing level GPU queue".into());
                            event_loop.exit();
                            return;
                        };
                        match hyper_view::View::new(device, queue, presenter.format(), options) {
                            Ok(view) => self.hyper = Some(view),
                            Err(e) => {
                                self.failure = Some(e);
                                event_loop.exit();
                                return;
                            }
                        }
                    }
                    if self.oxide_mode {
                        let Some(queue) = runtime.render_device.queue() else {
                            self.failure = Some("Missing GPU queue".into());
                            event_loop.exit();
                            return;
                        };
                        match oxide_mst_view::OxideMstView::new(
                            device,
                            queue,
                            presenter.format(),
                            size.width,
                            size.height,
                            self.muted,
                            self.oxide_island,
                        ) {
                            Ok(mut view) => {
                                view.set_automatic_sandbox(!self.oxide_manual_sandbox);
                                if let Some(join) = &self.oxide_join
                                    && let Err(error) = view.connect_lan(
                                        join.address,
                                        join.name.clone(),
                                        join.profile.as_deref(),
                                    )
                                {
                                    self.failure = Some(error);
                                    event_loop.exit();
                                    return;
                                }
                                self.oxide = Some(view);
                            }
                            Err(e) => {
                                self.failure = Some(e);
                                event_loop.exit();
                                return;
                            }
                        }
                    }
                    if let Some(session) = temple {
                        match temple_view::TempleView::new(
                            device,
                            presenter.format(),
                            session,
                            self.muted,
                        ) {
                            Ok(view) => self.temple = Some(view),
                            Err(err) => {
                                self.failure = Some(err);
                                event_loop.exit();
                                return;
                            }
                        }
                    }
                    if let Some((game, replay, chooser)) = self.trial {
                        let Some(queue) = runtime.render_device.queue() else {
                            self.failure = Some("Missing GPU queue for showcase".into());
                            event_loop.exit();
                            return;
                        };
                        match showcase_view::ShowcaseView::new(
                            device,
                            queue,
                            presenter.format(),
                            game,
                            replay,
                            chooser,
                            self.muted,
                        ) {
                            Ok(view) => self.showcase = Some(view),
                            Err(err) => {
                                self.failure = Some(err);
                                event_loop.exit();
                                return;
                            }
                        }
                    }
                    if self.hyper.is_none()
                        && self.oxide.is_none()
                        && self.temple.is_none()
                        && self.showcase.is_none()
                        && self.baked_probe_view.is_none()
                    {
                        self.generic_fscn = Some(GenericFscnView::new(
                            self.scene.clone(),
                            device,
                            presenter.format(),
                        ));
                    }
                    self.presenter = Some(presenter);
                } else if self.mounted.is_some()
                    || self.oxide_mode
                    || temple.is_some()
                    || self.trial.is_some()
                    || self.max_frames.is_some()
                    || self.baked_probe_launch.is_some()
                    || has_personas
                {
                    self.failure = Some("No hardware surface for windowed playback".into());
                    event_loop.exit();
                    return;
                }

                self.runtime = Some(runtime);
                arc_win.request_redraw();
            } else {
                self.failure = Some("Could not open player window".into());
                event_loop.exit();
            }
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(at) = self.retry.retry_at() {
            if std::time::Instant::now() < at {
                event_loop.set_control_flow(ControlFlow::WaitUntil(at));
                return;
            }
            self.retry.wake();
            if let Some(window) = &self.window {
                window.request_redraw();
            }
        }
        event_loop.set_control_flow(ControlFlow::Wait);
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if let Some(view) = &mut self.hyper
                && view.wants_cursor_capture()
            {
                view.mouse_motion([dx as f32, dy as f32]);
            }
            if let Some(view) = &mut self.oxide
                && view.wants_cursor_capture()
            {
                view.mouse_motion([dx as f32, dy as f32]);
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                if let Some(view) = &mut self.hyper {
                    view.release_cursor_capture();
                    view.closing();
                }
                if let Some(view) = &mut self.oxide {
                    view.release_cursor_capture();
                }
                self.sync_cursor_capture();
                event_loop.exit();
            }
            WindowEvent::KeyboardInput { event, .. }
                if !event.repeat || self.hyper.is_some() || self.oxide.is_some() =>
            {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if let Some(view) = &mut self.hyper {
                        if let Err(e) = view.keyboard(
                            code,
                            event.state.is_pressed(),
                            event.repeat,
                            event.text.as_deref(),
                        ) {
                            self.failure = Some(e);
                            event_loop.exit();
                        }
                        let quit = view.quit;
                        self.sync_cursor_capture();
                        if quit {
                            event_loop.exit();
                        }
                    } else if let Some(view) = &mut self.oxide {
                        view.keyboard(code, event.state.is_pressed(), event.repeat);
                        let quit = view.quit;
                        self.sync_cursor_capture();
                        if quit {
                            event_loop.exit();
                        }
                    } else if code == KeyCode::Escape && event.state.is_pressed() {
                        event_loop.exit();
                    } else if let Some(view) = &mut self.showcase {
                        if let Err(e) = view.key(code, event.state.is_pressed()) {
                            self.failure = Some(e);
                            event_loop.exit();
                        }
                    } else if let Some(view) = &mut self.temple {
                        view.key(code, event.state.is_pressed());
                        if code == KeyCode::KeyR && event.state.is_pressed() {
                            view.restart(&self.scene);
                        }
                    } else if let Some(view) = &mut self.generic_fscn {
                        view.key(code, event.state.is_pressed(), self.runtime.as_mut());
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let (Some(v), Some(w)) = (&mut self.hyper, &self.window) {
                    let s = w.inner_size();
                    v.cursor([position.x as f32, position.y as f32], [s.width, s.height]);
                }
                if let Some(v) = &mut self.oxide {
                    v.cursor([position.x as f32, position.y as f32]);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                use winit::event::MouseButton;
                if let Some(v) = &mut self.hyper
                    && matches!(button, MouseButton::Left | MouseButton::Right)
                {
                    if let Err(e) = v.click(button == MouseButton::Right, state.is_pressed()) {
                        self.failure = Some(e);
                        event_loop.exit();
                    }
                    let quit = v.quit;
                    self.sync_cursor_capture();
                    if quit {
                        event_loop.exit();
                    }
                }
                if let Some(v) = &mut self.oxide
                    && matches!(button, MouseButton::Left | MouseButton::Right)
                {
                    v.click(button == MouseButton::Right, state.is_pressed());
                    let quit = v.quit;
                    self.sync_cursor_capture();
                    if quit {
                        event_loop.exit();
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                use winit::event::MouseScrollDelta::*;
                let dy = match delta {
                    LineDelta(_, y) => y,
                    PixelDelta(p) => p.y as f32 / 32.,
                };
                if let Some(v) = &mut self.hyper {
                    v.scroll(dy);
                }
                if let Some(v) = &mut self.oxide {
                    v.scroll(dy);
                }
            }
            WindowEvent::Focused(false) => {
                if let Some(v) = &mut self.hyper {
                    v.focus_lost();
                }
                if let Some(v) = &mut self.oxide {
                    v.focus_lost();
                    if let Some(runtime) = &mut self.runtime {
                        runtime.gamepad_bridge.release_active_gamepad();
                    }
                }
                self.sync_cursor_capture();
                if let Some(view) = &mut self.showcase {
                    view.focus_lost();
                }
                if let Some(view) = &mut self.temple {
                    view.focus_lost();
                }
                if let Some(view) = &mut self.generic_fscn {
                    view.focus_lost(self.runtime.as_mut());
                }
            }
            WindowEvent::Occluded(false) => {
                self.retry.wake();
                if let Some(win) = &self.window {
                    win.request_redraw();
                }
            }
            WindowEvent::Resized(new_size) => {
                if let (Some(presenter), Some(runtime)) =
                    (self.presenter.as_mut(), self.runtime.as_mut())
                    && let Some(device) = runtime.render_device.device()
                {
                    presenter.resize(device, new_size.width, new_size.height);
                }
            }
            WindowEvent::RedrawRequested => {
                if self
                    .retry
                    .retry_at()
                    .is_some_and(|at| std::time::Instant::now() < at)
                {
                    return;
                }
                if let Some(runtime) = self.runtime.as_mut() {
                    if self.hyper.is_some()
                        || self.oxide.is_some()
                        || self.temple.is_some()
                        || self.showcase.is_some()
                    {
                        runtime.poll_debug_ipc();
                        runtime.poll_polyamour_live_link();
                    } else {
                        if let Some(view) = &mut self.generic_fscn {
                            view.step(runtime);
                        }
                        runtime.step_frame(1.0 / 60.0);
                    }

                    if let (Some(presenter), Some(device), Some(queue)) = (
                        self.presenter.as_mut(),
                        runtime.render_device.device(),
                        runtime.render_device.queue(),
                    ) {
                        let frame = match presenter.acquire_frame(device) {
                            Ok(frame) => frame,
                            Err(err) => {
                                if let Err(message) = self.retry.miss(
                                    std::time::Instant::now(),
                                    err,
                                    self.max_frames.is_some(),
                                ) {
                                    self.failure = Some(message);
                                    event_loop.exit();
                                }
                                return;
                            }
                        };
                        if let Some(view) = &mut self.temple
                            && let Err(error) = view.draw(runtime, &frame.texture)
                        {
                            self.failure = Some(error.into());
                            event_loop.exit();
                            return;
                        }
                        if let Some(view) = &mut self.showcase
                            && let Err(error) = view.draw(runtime, &frame.texture)
                        {
                            self.failure = Some(error);
                            event_loop.exit();
                            return;
                        }
                        if let Some(v) = &mut self.hyper
                            && let Err(e) =
                                v.draw(device, queue, &frame.texture, &runtime.audio_driver)
                        {
                            self.failure = Some(e);
                            event_loop.exit();
                            return;
                        }
                        let mut oxide_quit = false;
                        if let Some(v) = &mut self.oxide {
                            let scale = self
                                .window
                                .as_ref()
                                .map_or(1.0, |w| w.scale_factor() as f32);
                            if let Err(e) = v.draw(device, queue, &frame.texture, scale) {
                                self.failure = Some(e);
                                event_loop.exit();
                                return;
                            }
                            let focused = self
                                .window
                                .as_ref()
                                .is_some_and(|window| window.has_focus());
                            v.sync_tire_rumble(
                                &mut runtime.gamepad_bridge,
                                &mut runtime.input_server,
                                focused,
                            );
                            oxide_quit = v.quit;
                        }
                        if let Some(view) = &mut self.baked_probe_view
                            && let Err(error) = view.draw(runtime, &frame.texture)
                        {
                            self.failure = Some(error);
                            event_loop.exit();
                            return;
                        }
                        if let Some(view) = &mut self.generic_fscn
                            && let Err(error) = view.draw(runtime, &frame.texture)
                        {
                            self.failure = Some(error);
                            event_loop.exit();
                            return;
                        }
                        let queue = runtime
                            .render_device
                            .queue()
                            .expect("validated presenter queue");
                        presenter.present(queue, frame);
                        self.retry.presented();
                        self.presented += 1;
                        if oxide_quit {
                            event_loop.exit();
                            return;
                        }
                        if self.max_frames.is_some_and(|n| self.presented >= n) {
                            println!("Presented {} frames", self.presented);
                            event_loop.exit();
                        }
                    }
                }
                self.sync_cursor_capture();
                if let Some(win) = &self.window {
                    win.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn window_frame_limit(args: &[String]) -> Result<Option<u64>, &'static str> {
    let mut limit = None;
    for (i, arg) in args.iter().enumerate() {
        if arg == "--frames" {
            if limit.is_some() {
                return Err("Only one --frames limit is allowed");
            }
            let value = args
                .get(i + 1)
                .and_then(|s| s.parse::<u64>().ok())
                .filter(|&n| n > 0)
                .ok_or("--frames requires a positive frame count")?;
            limit = Some(value);
        }
    }
    Ok(limit)
}

fn run_windowed(scene: IrScene, debug_ipc_addr: Option<&str>, args: &[String], game: Option<Game>) {
    run_windowed_with_personas(
        scene,
        debug_ipc_addr,
        args,
        game,
        PortablePersonaScene::default(),
    );
}

fn run_windowed_with_personas(
    scene: IrScene,
    debug_ipc_addr: Option<&str>,
    args: &[String],
    game: Option<Game>,
    personas: PortablePersonaScene,
) {
    let baked_probe_launch = baked_probe_view::Launch::parse(args).unwrap_or_else(|error| {
        eprintln!("{error}");
        std::process::exit(2);
    });
    if baked_probe_launch.is_some()
        && scene
            .nodes
            .values()
            .any(|node| node.properties.contains_key("temple_route"))
    {
        eprintln!("Baked probes require an ordinary scene without a custom renderer");
        std::process::exit(2);
    }
    let max_frames = window_frame_limit(args).unwrap_or_else(|message| {
        eprintln!("{message}");
        std::process::exit(2);
    });
    let event_loop = EventLoop::new().expect("event loop creates");
    event_loop.set_control_flow(ControlFlow::Wait);

    let mut app = PlayerApp {
        scene,
        personas,
        debug_ipc_addr: debug_ipc_addr.map(|s| s.to_string()),
        runtime: None,
        window: None,
        presenter: None,
        baked_probe_launch,
        baked_probe_view: None,
        generic_fscn: None,
        temple: None,
        hyper: None,
        oxide_mode: args
            .iter()
            .any(|s| matches!(s.as_str(), "--oxide" | "--mst" | "--oxide-join")),
        oxide_island: args
            .iter()
            .any(|s| matches!(s.as_str(), "--island" | "--oxide-join")),
        oxide_manual_sandbox: args.iter().any(|s| s == "--oxide-manual-sandbox"),
        oxide_join: oxide_join_args(args).expect("validated Oxide LAN arguments"),
        oxide: None,
        mounted: args
            .iter()
            .any(|s| matches!(s.as_str(), "--hyper" | "--fernbank"))
            .then(|| hyper_view::Options::parse(args).expect("validated mount")),
        trial: game.map(|g| {
            let replay = args.iter().any(|s| s == "--replay");
            let chooser = !replay
                && args
                    .iter()
                    .position(|s| s == "--showcase")
                    .is_some_and(|i| args.get(i + 1).is_none_or(|s| s.starts_with("--")));
            (g, replay, chooser)
        }),
        showcase: None,
        max_frames,
        presented: 0,
        retry: presentation::Retry::default(),
        muted: args.iter().any(|s| s == "--mute"),
        cursor_captured: false,
        failure: None,
    };

    event_loop.run_app(&mut app).expect("player event loop");
    if let Some(error) = app.failure {
        eprintln!("Player startup or render failed: {error}");
        std::process::exit(1);
    }
}

struct OxideJoin {
    address: std::net::SocketAddr,
    name: String,
    profile: Option<std::path::PathBuf>,
}

fn oxide_path_arg(args: &[String], flag: &str) -> Result<Option<std::path::PathBuf>, String> {
    args.iter()
        .position(|arg| arg == flag)
        .map(|index| {
            args.get(index + 1)
                .filter(|arg| !arg.is_empty() && !arg.starts_with("--"))
                .map(std::path::PathBuf::from)
                .ok_or_else(|| format!("pass a file path to {flag}"))
        })
        .transpose()
}

fn oxide_join_args(args: &[String]) -> Result<Option<OxideJoin>, String> {
    let Some(join_index) = args.iter().position(|arg| arg == "--oxide-join") else {
        return Ok(None);
    };
    let address = args
        .get(join_index + 1)
        .ok_or("pass a socket address to --oxide-join")?
        .parse()
        .map_err(|_| "invalid Oxide join socket address")?;
    let name = match args.iter().position(|arg| arg == "--oxide-name") {
        Some(index) => args
            .get(index + 1)
            .ok_or("pass a name to --oxide-name")?
            .trim()
            .to_owned(),
        None => "Traveler".to_owned(),
    };
    if name.is_empty() || name.len() > 32 || name.chars().any(char::is_control) {
        return Err(
            "Oxide traveler names must contain 1–32 bytes and no control characters".to_owned(),
        );
    }
    Ok(Some(OxideJoin {
        address,
        name,
        profile: oxide_path_arg(args, "--oxide-traveler")?,
    }))
}

fn create_default_demo_scene() -> IrScene {
    let mut scene = IrScene::new("DemoScene");
    let root_id = NodeId {
        generation: NonZeroU32::new(1).unwrap(),
        index: 0,
    };
    let mut root = create_ir_node(root_id, "PlayerBox", "RigidBody3D");
    root.properties
        .insert("position".into(), IrValue::Vec3([0.0, 5.0, 0.0]));
    scene.nodes.insert(root_id, root);
    scene
}

fn main_scene_path(path: &std::path::Path) -> Result<std::path::PathBuf, String> {
    if path
        .extension()
        .is_none_or(|extension| extension != "foreplay")
    {
        return Ok(path.to_owned());
    }
    let config = std::fs::read_to_string(path)
        .map_err(|error| format!("Could not read project {}: {error}", path.display()))?;
    foreplay_ir::ProjectSettingsIr::from_toml_str(&config)?.main_scene_path(path)
}

fn load_scene_from_path(path: &str) -> Result<(IrScene, PortablePersonaScene), String> {
    let scene_path = main_scene_path(std::path::Path::new(path))?;
    let content = std::fs::read_to_string(&scene_path)
        .map_err(|error| format!("Could not read scene {}: {error}", scene_path.display()))?;
    let scene = IrScene::from_fscn_str(&content).map_err(|e| format!("parse error: {e:?}"))?;
    let personas = PortablePersonaScene::load(&scene_path, &scene)?;
    Ok((scene, personas))
}

fn load_scene_from_pack_bytes(bytes: &[u8]) -> Result<IrScene, String> {
    // If pack bytes start with FSCN or JSON, parse directly
    if let Ok(text) = std::str::from_utf8(bytes)
        && let Ok(scene) = IrScene::from_fscn_str(text)
    {
        return Ok(scene);
    }
    // Otherwise fallback to default scene
    Ok(create_default_demo_scene())
}

fn parse_run_fscn_headless_args(args: &[String]) -> Option<(String, u32)> {
    let idx = args.iter().position(|a| a == "--run-fscn-headless")?;
    let path = args.get(idx + 1).filter(|p| !p.starts_with("--"))?.clone();
    let ticks = args
        .get(idx + 2)
        .filter(|t| !t.starts_with("--"))
        .and_then(|t| t.parse::<u32>().ok())
        .or_else(|| {
            args.iter()
                .position(|a| a == "--ticks")
                .and_then(|pos| args.get(pos + 1))
                .and_then(|t| t.parse::<u32>().ok())
        })
        .unwrap_or(120);
    Some((path, ticks))
}

fn run_fscn_headless_file(path: &str, ticks: u32) -> Result<SessionTelemetryReceipt, String> {
    let (scene, _) = load_scene_from_path(path)?;
    let mut session = HydratedGameSession::from_ir_scene(scene);
    Ok(session.run_headless_ticks(ticks))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windowed_smoke_cannot_silently_run_forever() {
        let parse = |input: &str| {
            window_frame_limit(
                &input
                    .split_whitespace()
                    .map(String::from)
                    .collect::<Vec<_>>(),
            )
        };
        assert_eq!(parse("--windowed"), Ok(None));
        assert_eq!(parse("--frames 12 --mute"), Ok(Some(12)));
        for bad in [
            "--frames",
            "--frames 0",
            "--frames --mute",
            "--frames 4 --frames 1",
        ] {
            assert!(parse(bad).is_err());
        }
    }

    #[test]
    fn parse_run_fscn_headless_flags() {
        let with_ticks = vec![
            "foreplay-player".to_string(),
            "--run-fscn-headless".to_string(),
            "templates/skate-sandbox/havana_1960s.fscn".to_string(),
            "240".to_string(),
        ];
        assert_eq!(
            parse_run_fscn_headless_args(&with_ticks),
            Some(("templates/skate-sandbox/havana_1960s.fscn".to_string(), 240))
        );

        let default_ticks = vec![
            "foreplay-player".to_string(),
            "--run-fscn-headless".to_string(),
            "templates/hyper-rpg/combat_arena.fscn".to_string(),
        ];
        assert_eq!(
            parse_run_fscn_headless_args(&default_ticks),
            Some(("templates/hyper-rpg/combat_arena.fscn".to_string(), 120))
        );

        let missing_path = vec![
            "foreplay-player".to_string(),
            "--run-fscn-headless".to_string(),
        ];
        assert_eq!(parse_run_fscn_headless_args(&missing_path), None);
    }
}
