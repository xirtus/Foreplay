// SPDX-License-Identifier: MPL-2.0
//! Athenaion Aegean Open World (`athenaion_open_world`)
//!
//! A GTA-scale (`6 km × 6 km`, 36 km²) ultralight procedural Greek open world:
//! - Acropolis limestone massif, Parthenon Doric temple, colossal Athena statue & Island Tholos
//! - Tensor-field + Jobard–Lefer dense Athenaion Old Town with tight winding alleys & 10 marble fountain plazas
//! - 5.5 km coastal ring highway & countryside spur roads with real `raingame` `.glb` cars + AI traffic
//! - Seamless 1P / 3P on-foot locomotion (`V` toggles 1P/3P, `E`/`F` enters/exits car, `C` cycles car cam)
//! - Zero-texture analytical world-space PBR + Gerstner Aegean Sea + Rayleigh/Mie sky + AgX filmic grade
//! - Entire world seed packs into `< 64 KiB` (`.fpck-v2` style micro-cartridge)
//!
//! Usage:
//!   athenaion_open_world                         # Interactive windowed mode
//!   athenaion_open_world --verify                # Deterministic headless verification & telemetry
//!   athenaion_open_world --capture <DIR>         # Render 5 scenic GPU screenshots (default 1920x1080)
//!   athenaion_open_world --capture <DIR> --4k    # Render 5 scenic GPU screenshots in 3840x2160 4K
//!   athenaion_open_world --smoke                 # Run 5 windowed frames and exit

#![forbid(unsafe_code)]

#[path = "athenaion_open_world/arch_mesh.rs"]
mod arch_mesh;
#[path = "athenaion_open_world/audio.rs"]
mod audio;
#[path = "athenaion_open_world/city_plan.rs"]
mod city_plan;
#[path = "athenaion_open_world/crowds.rs"]
mod crowds;
#[path = "athenaion_open_world/demolition.rs"]
mod demolition;
#[path = "athenaion_open_world/gameplay_gta.rs"]
mod gameplay_gta;
#[path = "athenaion_open_world/lookdev_nature.rs"]
mod lookdev_nature;
#[path = "athenaion_open_world/player.rs"]
mod player;
#[path = "athenaion_open_world/reactive_props.rs"]
mod reactive_props;
#[path = "athenaion_open_world/renderer.rs"]
mod renderer;
#[path = "athenaion_open_world/traffic_hud.rs"]
mod traffic_hud;
#[path = "athenaion_open_world/types.rs"]
mod types;
#[path = "athenaion_open_world/vehicles.rs"]
mod vehicles;
#[path = "athenaion_open_world/weather_water.rs"]
mod weather_water;
#[path = "athenaion_open_world/world_gen.rs"]
mod world_gen;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

use arch_mesh::{WorldGeometry, build_world_geometry};
use audio::AegeanAudio;
use city_plan::CityLayout;
use crowds::PedestrianCrowd;
use player::{InputState, PlayerController};
use renderer::WorldRenderer;
use types::{CameraFrame, CameraMode, MESH_ID_BOAT, MESH_ID_YACHT, WORLD_SIZE_M, WorldStats};
use vehicles::{VehicleFleet, VehicleMeshBank, compose_trs_matrix};
use world_gen::AegeanTerrain;

const DEFAULT_SEED: u64 = 0x4154_4845_4E41_2026; // "ATHENA 2026"
const FIXED_DT: f32 = 1.0 / 120.0;

struct WorldBundle {
    terrain: AegeanTerrain,
    layout: CityLayout,
    geometry: WorldGeometry,
    mesh_bank: VehicleMeshBank,
    fleet: VehicleFleet,
    crowds: PedestrianCrowd,
    player: PlayerController,
    stats: WorldStats,
    // Wave 2 subsystems
    crush_rigs: Vec<demolition::VehicleCrushRig>,
    suspensions: Vec<demolition::WheelTerrainSuspension>,
    handoff: demolition::VehicleHandoffAndCollision,
    weather: weather_water::WeatherController,
    drainage: weather_water::StormDrainageField,
    waterfalls: weather_water::WaterfallCascadeSystem,
    props: reactive_props::ReactivePropWorld,
    prop_mesh_bank: reactive_props::PropMeshBank,
    ped_reactions: reactive_props::PedestrianReactionSystem,
    gta_loop: gameplay_gta::AthenaionGtaLoop,
    zone_traffic: traffic_hud::ZoneGraphTraffic,
    roster: traffic_hud::DiverseAssetRoster,
    hud: traffic_hud::DiegeticHudState,
}

impl WorldBundle {
    fn build(seed: u64) -> Self {
        let t0 = Instant::now();
        let terrain = AegeanTerrain::new(seed);
        let layout = CityLayout::generate(&terrain, seed);
        let mut geometry = build_world_geometry(&terrain, &layout);

        // Append Wave 2 procedural Athenaion landmarks, ruined porticos, aqueducts & flora
        let lookdev_chunks = lookdev_nature::build_athenaion_lookdev_landmarks();
        for c in lookdev_chunks {
            geometry.total_triangles += c.indices.len() / 3;
            geometry.chunks.push(c);
        }

        // Append Wave 2 57-site waterfall cascades
        let waterfalls = weather_water::WaterfallCascadeSystem::generate(&terrain, seed);
        let (wf_verts, wf_indices) =
            waterfalls.build_cascade_mesh(0.0, 0.25, [0.0, 0.0, 0.0], 6000.0);
        if !wf_indices.is_empty() {
            geometry.total_triangles += wf_indices.len() / 3;
            geometry.chunks.push(types::MeshChunk {
                key: (99, 99),
                center: [0.0, 40.0, 0.0],
                radius: 3500.0,
                lod: 0,
                vertices: wf_verts,
                indices: wf_indices,
            });
        }

        let mesh_bank = VehicleMeshBank::load_default();
        let fleet = VehicleFleet::from_spawns(&layout.vehicle_spawns);
        let crowds = PedestrianCrowd::spawn(&terrain, &layout, 75);

        let crush_rigs = (0..fleet.vehicles.len())
            .map(|_| demolition::VehicleCrushRig::new())
            .collect();
        let suspensions = (0..fleet.vehicles.len())
            .map(|_| demolition::WheelTerrainSuspension::new())
            .collect();
        let handoff = demolition::VehicleHandoffAndCollision::new();
        let weather =
            weather_water::WeatherController::new(weather_water::WeatherPreset::AegeanSun);
        let drainage = weather_water::StormDrainageField::from_terrain(&terrain, 20.0);
        let props = reactive_props::ReactivePropWorld::spawn(&terrain, &layout, seed);
        let prop_mesh_bank = reactive_props::PropMeshBank::build();
        let ped_reactions = reactive_props::PedestrianReactionSystem::new();
        let (car0_pos, car0_yaw) = fleet
            .vehicles
            .first()
            .map(|v| (v.pos, v.yaw))
            .unwrap_or(([-120.0, 10.0, 140.0], 0.0));
        let gta_loop = gameplay_gta::AthenaionGtaLoop::new(car0_pos, car0_yaw);
        let zone_traffic = traffic_hud::ZoneGraphTraffic::new(600.0);
        let roster = traffic_hud::DiverseAssetRoster::new(traffic_hud::RosterRoots::default());
        let hud = traffic_hud::DiegeticHudState::default();

        // Spawn player near the main Agora Fountain Plaza facing the Acropolis & parked car
        let spawn = if let Some(first_car) = layout.vehicle_spawns.first() {
            let x = first_car.pos[0] - 4.5;
            let z = first_car.pos[2] - 2.0;
            [x, terrain.height_at(x, z), z]
        } else {
            let x = -120.0;
            let z = 140.0;
            [x, terrain.height_at(x, z), z]
        };
        let player = PlayerController::new(spawn, 0.75);

        let stats = WorldStats {
            world_size_m: WORLD_SIZE_M,
            total_lots: layout.lots.len(),
            total_streets: layout.streets.len(),
            total_fountains: layout.fountains.len(),
            total_trees: layout.trees.len(),
            total_vehicles: fleet.vehicles.len(),
            total_chunks: geometry.chunks.len(),
            total_triangles: geometry.total_triangles,
            fpck_v2_seed_bytes: layout.fpck_v2_seed_bytes.len(),
        };

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[Athenaion] Built 6km×6km world in {:.1} ms | lots={} streets={} fountains={} trees={} cars={} chunks={} tris={} | .fpck-v2 seed={} B ({:.2} KiB)",
            elapsed_ms,
            stats.total_lots,
            stats.total_streets,
            stats.total_fountains,
            stats.total_trees,
            stats.total_vehicles,
            stats.total_chunks,
            stats.total_triangles,
            stats.fpck_v2_seed_bytes,
            stats.fpck_v2_seed_bytes as f64 / 1024.0,
        );

        Self {
            terrain,
            layout,
            geometry,
            mesh_bank,
            fleet,
            crowds,
            player,
            stats,
            crush_rigs,
            suspensions,
            handoff,
            weather,
            drainage,
            waterfalls,
            props,
            prop_mesh_bank,
            ped_reactions,
            gta_loop,
            zone_traffic,
            roster,
            hud,
        }
    }

    fn all_dynamic_meshes(&self) -> Vec<vehicles::DynamicMeshData> {
        let mut meshes = self.mesh_bank.meshes();
        // Pad up to MESH_ID_PROP_DEBRIS_SHARD (108) with reactive prop meshes
        let max_id = reactive_props::MESH_ID_PROP_DEBRIS_SHARD as usize;
        if meshes.len() <= max_id {
            meshes.resize_with(max_id + 1, vehicles::DynamicMeshData::default);
        }
        for id in reactive_props::MESH_ID_PROP_AMPHORA..=reactive_props::MESH_ID_PROP_DEBRIS_SHARD {
            if let Some((_, verts, indices)) = self.prop_mesh_bank.get(id) {
                meshes[id as usize] = vehicles::DynamicMeshData {
                    vertices: verts.clone(),
                    indices: indices.clone(),
                };
            }
        }
        meshes
    }
}

fn sun_dir_from_time(tod_hours: f32) -> [f32; 3] {
    // Golden Mediterranean afternoon by default (~15.5h)
    let angle = ((tod_hours - 6.0) / 12.0) * std::f32::consts::PI;
    let elev = angle.sin().clamp(0.14, 0.92);
    let az = (tod_hours - 12.0) * 0.24 - 0.55;
    let horiz = (1.0 - elev * elev).max(0.0).sqrt();
    let v = [az.sin() * horiz, elev, az.cos() * horiz];
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-5);
    [v[0] / len, v[1] / len, v[2] / len]
}

fn run_verify(seed: u64) -> Result<(), String> {
    let mut bundle = WorldBundle::build(seed);
    if bundle.stats.fpck_v2_seed_bytes == 0 || bundle.stats.fpck_v2_seed_bytes > 65_536 {
        return Err(format!(
            "fpck-v2 seed exceeded 64 KiB: {} bytes",
            bundle.stats.fpck_v2_seed_bytes
        ));
    }
    if bundle.stats.total_lots < 300 {
        return Err(format!(
            "Expected >= 300 city lots, got {}",
            bundle.stats.total_lots
        ));
    }
    if bundle.stats.total_fountains < 6 {
        return Err(format!(
            "Expected >= 6 fountain plazas, got {}",
            bundle.stats.total_fountains
        ));
    }
    if bundle.stats.total_vehicles < 10 {
        return Err(format!(
            "Expected >= 10 vehicles (player + traffic), got {}",
            bundle.stats.total_vehicles
        ));
    }

    // 1. Test 1P -> 3P on-foot locomotion for 120 ticks
    let start_pos = bundle.player.pos;
    for tick in 0..120 {
        let input = InputState {
            forward: true,
            sprint: true,
            toggle_view_pressed: tick == 30,
            ..Default::default()
        };
        bundle.player.step(
            FIXED_DT,
            &input,
            &bundle.terrain,
            &bundle.layout,
            &mut bundle.fleet,
        );
        bundle
            .crowds
            .step(FIXED_DT, &bundle.terrain, &bundle.layout);
    }
    let foot_dist = ((bundle.player.pos[0] - start_pos[0]).powi(2)
        + (bundle.player.pos[2] - start_pos[2]).powi(2))
    .sqrt();
    if foot_dist < 1.0 {
        return Err(format!("On-foot locomotion moved only {foot_dist:.2} m"));
    }

    // Verify 0 invisible forcefields along the entire 5.5 km coastal highway
    let mut blocked_hw = 0usize;
    for i in 0..500 {
        let (hp, _) = bundle.terrain.coastal_highway_point(i as f32 / 500.0);
        if bundle.layout.is_blocked_for_actor(hp[0], hp[2], 2.0) {
            blocked_hw += 1;
        }
    }
    if blocked_hw > 0 {
        return Err(format!("Highway has {blocked_hw}/500 blocked samples!"));
    }

    // 2. Teleport beside first parked car, enter it, drive for 180 ticks, cycle cameras
    let car0_pos = bundle.fleet.vehicles[0].pos;
    bundle.player.pos = [car0_pos[0] - 2.0, car0_pos[1], car0_pos[2]];
    let enter_input = InputState {
        interact_pressed: true,
        ..Default::default()
    };
    bundle.player.step(
        FIXED_DT,
        &enter_input,
        &bundle.terrain,
        &bundle.layout,
        &mut bundle.fleet,
    );
    if bundle.player.driving_vehicle.is_none() {
        return Err("Failed to enter nearest parked vehicle".into());
    }
    let drive_start = bundle.fleet.vehicles[0].pos;
    for tick in 0..180 {
        let drive_input = InputState {
            forward: true,
            right: tick > 90 && tick < 130,
            cycle_car_cam_pressed: tick == 60 || tick == 120,
            ..Default::default()
        };
        bundle.player.step(
            FIXED_DT,
            &drive_input,
            &bundle.terrain,
            &bundle.layout,
            &mut bundle.fleet,
        );
    }
    let drive_end = bundle.fleet.vehicles[0].pos;
    let drive_dist =
        ((drive_end[0] - drive_start[0]).powi(2) + (drive_end[2] - drive_start[2]).powi(2)).sqrt();
    if drive_dist < 5.0 {
        return Err(format!("Vehicle driving moved only {drive_dist:.2} m"));
    }

    if bundle.waterfalls.len() != 57 {
        return Err(format!(
            "Expected 57 waterfall sites, got {}",
            bundle.waterfalls.len()
        ));
    }
    if bundle.props.intact_count() < 500 {
        return Err(format!(
            "Expected >= 500 reactive props, got {}",
            bundle.props.intact_count()
        ));
    }
    if bundle.roster.entries().len() < 15 {
        return Err(format!(
            "Expected >= 15 asset roster entries, got {}",
            bundle.roster.entries().len()
        ));
    }

    let meshes = bundle.all_dynamic_meshes();
    println!(
        "[VERIFY PASS] on_foot_dist={:.1}m drive_dist={:.1}m dynamic_meshes={} (sedan_tris={}, coupe_tris={}, classic_tris={}, avatar_tris={}, ped_tris={}, yacht_tris={}, boat_tris={}, tree_a_tris={}) waterfalls={} props={} roster={} fpck_seed={} B",
        foot_dist,
        drive_dist,
        meshes.len(),
        meshes[0].indices.len() / 3,
        meshes[1].indices.len() / 3,
        meshes[2].indices.len() / 3,
        meshes[3].indices.len() / 3,
        meshes[5].indices.len() / 3,
        meshes[6].indices.len() / 3,
        meshes[7].indices.len() / 3,
        meshes[8].indices.len() / 3,
        bundle.waterfalls.len(),
        bundle.props.intact_count(),
        bundle.roster.entries().len(),
        bundle.stats.fpck_v2_seed_bytes,
    );
    Ok(())
}

fn run_capture(seed: u64, out_dir: PathBuf, width: u32, height: u32) -> Result<(), String> {
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir failed: {e}"))?;
    let mut bundle = WorldBundle::build(seed);

    // Advance AI traffic a few seconds so cars are actively cruising the coastal highway
    for _ in 0..240 {
        bundle.fleet.step_all(
            FIXED_DT,
            None,
            0.0,
            0.0,
            0.0,
            false,
            &bundle.terrain,
            &bundle.layout,
        );
        bundle
            .crowds
            .step(FIXED_DT, &bundle.terrain, &bundle.layout);
    }

    // Create headless wgpu device (Metal on macOS)
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|e| format!("Failed to acquire GPU adapter: {e:?}"))?;
    let info = adapter.get_info();
    println!(
        "[GPU] Capturing {}x{} on {} ({:?})",
        width, height, info.name, info.backend
    );

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("Athenaion Capture Device"),
        ..Default::default()
    }))
    .map_err(|e| format!("Failed to create GPU device: {e}"))?;

    let meshes = bundle.all_dynamic_meshes();
    let mut world_renderer = WorldRenderer::new(
        &device,
        &queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        width,
        height,
        &bundle.geometry,
        &meshes,
    );

    let sun = sun_dir_from_time(15.6);
    let mut dynamics = bundle.fleet.collect_draws();
    if let Some(av) = bundle.player.avatar_draw() {
        dynamics.push(av);
    }
    for b in &bundle.layout.boats {
        let mesh_id = if b.scale >= 1.05 {
            MESH_ID_YACHT
        } else {
            MESH_ID_BOAT
        };
        let bob = (4.5 * 1.2 + b.seed * 6.28).sin() * 0.12;
        let roll = (4.5 * 0.9 + b.seed * 4.1).cos() * 0.03;
        dynamics.push(types::DynamicMeshDraw {
            mesh_id,
            model_mat: compose_trs_matrix([b.x, bob, b.z], b.rot_y, 0.0, roll),
            tint: [1.0, 1.0, 1.0, 1.0],
        });
    }

    // Build 5 iconic viewpoints showcasing every requested aspect of the world
    let f0 = bundle
        .layout
        .fountains
        .first()
        .copied()
        .unwrap_or(types::FountainPlaza {
            x: -120.0,
            y: bundle.terrain.height_at(-120.0, 120.0),
            z: 120.0,
            radius: 16.0,
            tiers: 3,
            seed: 1,
            name: "Agora",
        });

    let car0 = &bundle.fleet.vehicles[0];
    let car_fwd = [car0.yaw.sin(), 0.0, car0.yaw.cos()];

    let shots: [(&str, CameraFrame); 5] = [
        (
            "01_acropolis_vista.png",
            CameraFrame {
                eye: [-140.0, 138.0, 290.0],
                target: [315.0, 84.0, -135.0],
                fov_y_rad: 52.0_f32.to_radians(),
                near: 0.5,
                far: 4500.0,
                time_sec: 4.2,
                sun_dir: sun,
                first_person: false,
            },
        ),
        (
            "02_old_town_fountain_alley.png",
            CameraFrame {
                eye: [f0.x - 16.0, f0.y + 4.8, f0.z + 18.0],
                target: [f0.x + 2.0, f0.y + 2.4, f0.z - 2.0],
                fov_y_rad: 62.0_f32.to_radians(),
                near: 0.25,
                far: 3200.0,
                time_sec: 4.5,
                sun_dir: sun,
                first_person: true,
            },
        ),
        (
            "03_coastal_highway_driving.png",
            CameraFrame {
                eye: [
                    car0.pos[0] - car_fwd[0] * 7.8,
                    car0.pos[1] + 2.9,
                    car0.pos[2] - car_fwd[2] * 7.8,
                ],
                target: [
                    car0.pos[0] + car_fwd[0] * 14.0,
                    car0.pos[1] + 1.3,
                    car0.pos[2] + car_fwd[2] * 14.0,
                ],
                fov_y_rad: 60.0_f32.to_radians(),
                near: 0.25,
                far: 4200.0,
                time_sec: 5.0,
                sun_dir: sun,
                first_person: false,
            },
        ),
        (
            "04_harbor_lagoon_boats.png",
            CameraFrame {
                eye: [-480.0, 72.0, 740.0],
                target: [40.0, 22.0, 160.0],
                fov_y_rad: 55.0_f32.to_radians(),
                near: 0.5,
                far: 4500.0,
                time_sec: 6.1,
                sun_dir: sun,
                first_person: false,
            },
        ),
        (
            "05_countryside_parnassus.png",
            CameraFrame {
                eye: [
                    -520.0,
                    bundle.terrain.height_at(-520.0, -560.0) + 42.0,
                    -560.0,
                ],
                target: [120.0, 68.0, -1450.0],
                fov_y_rad: 56.0_f32.to_radians(),
                near: 0.5,
                far: 5000.0,
                time_sec: 7.0,
                sun_dir: sun_dir_from_time(16.4),
                first_person: false,
            },
        ),
    ];

    for (filename, cam) in shots {
        let path = out_dir.join(filename);
        let mut shot_dynamics = dynamics.clone();
        shot_dynamics.extend(bundle.crowds.collect_draws(cam.eye));
        bundle.props.emit_draws(cam.eye, &mut shot_dynamics);
        let t0 = Instant::now();
        world_renderer.capture_png(&device, &queue, width, height, &cam, &shot_dynamics, &path)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[CAPTURE] {} ({:.1} ms | chunks={} tris={})",
            path.display(),
            ms,
            world_renderer.last_drawn_chunks,
            world_renderer.last_drawn_triangles
        );
    }

    Ok(())
}

struct LiveApp {
    bundle: WorldBundle,
    audio: AegeanAudio,
    smoke_frames: Option<u32>,
    presented_frames: u32,
    window: Option<Arc<Window>>,
    surface: Option<wgpu::Surface<'static>>,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    config: Option<wgpu::SurfaceConfiguration>,
    renderer: Option<WorldRenderer>,
    input: InputState,
    cursor_grabbed: bool,
    last_frame: Instant,
    accum_dt: f32,
    elapsed_sec: f32,
    tod_hours: f32,
    fps_smooth: f32,
}

impl LiveApp {
    fn new(bundle: WorldBundle, smoke_frames: Option<u32>) -> Self {
        Self {
            bundle,
            audio: AegeanAudio::new(),
            smoke_frames,
            presented_frames: 0,
            window: None,
            surface: None,
            device: None,
            queue: None,
            config: None,
            renderer: None,
            input: InputState::default(),
            cursor_grabbed: false,
            last_frame: Instant::now(),
            accum_dt: 0.0,
            elapsed_sec: 0.0,
            tod_hours: 15.6,
            fps_smooth: 120.0,
        }
    }

    fn teleport_preset(&mut self, slot: u8) {
        self.bundle.player.driving_vehicle = None;
        self.bundle.player.mode = CameraMode::ThirdPerson;
        let (x, z, yaw) = match slot {
            1 => (310.0, -105.0, 2.7), // Acropolis Parthenon Terrace
            2 => {
                if let Some(f) = self.bundle.layout.fountains.first() {
                    (f.x - 10.0, f.z + 10.0, 0.7)
                } else {
                    (-120.0, 120.0, 0.7)
                }
            }
            3 => {
                let c = &self.bundle.fleet.vehicles[0];
                (c.pos[0] - 3.5, c.pos[2] - 2.0, c.yaw)
            }
            4 => (-80.0, 390.0, 0.1),    // Harbor Promenade
            _ => (-640.0, -640.0, 0.55), // Olive Countryside Overlook
        };
        self.bundle.player.pos = [x, self.bundle.terrain.height_at(x, z), z];
        self.bundle.player.yaw = yaw;
        self.bundle.player.pitch = -0.05;
    }

    fn update_title(&self) {
        if let Some(win) = &self.window {
            let p = self.bundle.player.pos;
            let biome = self.bundle.terrain.biome_at(p[0], p[2]).label();
            let speed_kmh = self
                .bundle
                .player
                .driving_vehicle
                .map(|i| self.bundle.fleet.vehicles[i].speed_mps.abs() * 3.6)
                .unwrap_or(0.0);
            let drawn_tris = self
                .renderer
                .as_ref()
                .map(|r| r.last_drawn_triangles)
                .unwrap_or(0);
            win.set_title(&format!(
                "Athenaion Open World (6×6 km) | {:.0} FPS | {} | {} | {:.0} km/h | {} tris | {:.1} KiB seed | [WASD/E/V/C/1-5/T]",
                self.fps_smooth,
                biome,
                self.bundle.player.mode.label(),
                speed_kmh,
                drawn_tris,
                self.bundle.stats.fpck_v2_seed_bytes as f32 / 1024.0
            ));
        }
    }
}

impl ApplicationHandler for LiveApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title("Athenaion Open World (6×6 km) — Loading GPU...")
            .with_inner_size(winit::dpi::LogicalSize::new(1440.0, 900.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(Arc::clone(&window))
            .expect("create surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("GPU adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Athenaion Live Device"),
            ..Default::default()
        }))
        .expect("GPU device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
            wgpu::PresentMode::Immediate
        } else if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        surface.configure(&device, &config);

        let meshes = self.bundle.all_dynamic_meshes();
        let renderer = WorldRenderer::new(
            &device,
            &queue,
            format,
            width,
            height,
            &self.bundle.geometry,
            &meshes,
        );

        self.window = Some(window);
        self.surface = Some(surface);
        self.device = Some(device);
        self.queue = Some(queue);
        self.config = Some(config);
        self.renderer = Some(renderer);
        self.last_frame = Instant::now();
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if self.cursor_grabbed {
                self.input.mouse_dx += dx as f32;
                self.input.mouse_dy += dy as f32;
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let (Some(surface), Some(device), Some(config), Some(renderer)) = (
                    &self.surface,
                    &self.device,
                    &mut self.config,
                    &mut self.renderer,
                ) {
                    config.width = new_size.width.max(1);
                    config.height = new_size.height.max(1);
                    surface.configure(device, config);
                    renderer.resize(device, config.width, config.height);
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if let Some(win) = &self.window {
                    let _ = win
                        .set_cursor_grab(CursorGrabMode::Locked)
                        .or_else(|_| win.set_cursor_grab(CursorGrabMode::Confined));
                    win.set_cursor_visible(false);
                    self.cursor_grabbed = true;
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state,
                        repeat: false,
                        ..
                    },
                ..
            } => {
                let down = state == ElementState::Pressed;
                match code {
                    KeyCode::KeyW | KeyCode::ArrowUp => self.input.forward = down,
                    KeyCode::KeyS | KeyCode::ArrowDown => self.input.backward = down,
                    KeyCode::KeyA | KeyCode::ArrowLeft => self.input.left = down,
                    KeyCode::KeyD | KeyCode::ArrowRight => self.input.right = down,
                    KeyCode::ShiftLeft | KeyCode::ShiftRight => self.input.sprint = down,
                    KeyCode::Space => {
                        self.input.jump = down;
                        self.input.handbrake = down;
                    }
                    KeyCode::KeyV if down => self.input.toggle_view_pressed = true,
                    KeyCode::KeyE | KeyCode::KeyF if down => self.input.interact_pressed = true,
                    KeyCode::KeyC if down => self.input.cycle_car_cam_pressed = true,
                    KeyCode::KeyT if down => {
                        self.tod_hours += 1.5;
                        if self.tod_hours > 18.5 {
                            self.tod_hours = 8.0;
                        }
                    }
                    KeyCode::KeyN if down => {
                        let next = self.bundle.weather.cycle_next();
                        self.bundle.hud.weather_label = next.label().to_string();
                    }
                    KeyCode::KeyB if down => {
                        if let Some(idx) = self.bundle.player.driving_vehicle {
                            if let Some(rig) = self.bundle.crush_rigs.get_mut(idx) {
                                rig.repair();
                            }
                        }
                    }
                    KeyCode::Digit1 if down => self.teleport_preset(1),
                    KeyCode::Digit2 if down => self.teleport_preset(2),
                    KeyCode::Digit3 if down => self.teleport_preset(3),
                    KeyCode::Digit4 if down => self.teleport_preset(4),
                    KeyCode::Digit5 if down => self.teleport_preset(5),
                    KeyCode::Escape if down => {
                        if self.cursor_grabbed {
                            if let Some(win) = &self.window {
                                let _ = win.set_cursor_grab(CursorGrabMode::None);
                                win.set_cursor_visible(true);
                            }
                            self.cursor_grabbed = false;
                        } else {
                            event_loop.exit();
                        }
                    }
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().clamp(0.0005, 0.05);
                self.last_frame = now;
                self.elapsed_sec += dt;
                self.fps_smooth = self.fps_smooth * 0.92 + (1.0 / dt) * 0.08;

                // Fixed 120 Hz physics stepping
                self.accum_dt = (self.accum_dt + dt).min(0.05);
                while self.accum_dt >= FIXED_DT {
                    self.bundle.player.step(
                        FIXED_DT,
                        &self.input,
                        &self.bundle.terrain,
                        &self.bundle.layout,
                        &mut self.bundle.fleet,
                    );
                    self.bundle
                        .crowds
                        .step(FIXED_DT, &self.bundle.terrain, &self.bundle.layout);
                    self.bundle.weather.update(FIXED_DT);
                    self.bundle.zone_traffic.step(FIXED_DT);
                    reactive_props::ChaosPropSolver::step(
                        &mut self.bundle.props,
                        &self.bundle.terrain,
                        FIXED_DT,
                    );
                    self.bundle
                        .ped_reactions
                        .step(&self.bundle.terrain, FIXED_DT);
                    if let Some(idx) = self.bundle.player.driving_vehicle {
                        if let Some(v) = self.bundle.fleet.vehicles.get(idx) {
                            let _film = self.bundle.drainage.water_film_mm(
                                v.pos[0],
                                v.pos[2],
                                &self.bundle.terrain,
                                &self.bundle.weather,
                            );
                            let mut heave_vel = 0.0;
                            if let Some(susp) = self.bundle.suspensions.get_mut(idx) {
                                susp.step(FIXED_DT, v.pos, 0.0, v.yaw, |x, z| {
                                    self.bundle.terrain.height_at(x, z)
                                });
                                heave_vel = susp.heave_vel;
                            }
                            if let Some(rig) = self.bundle.crush_rigs.get_mut(idx) {
                                rig.step(FIXED_DT, v.speed_mps, heave_vel, |x, z| {
                                    self.bundle.terrain.height_at(x, z)
                                });
                            }
                            reactive_props::ChaosPropSolver::apply_vehicle_impact(
                                &mut self.bundle.props,
                                v.pos,
                                [v.yaw.sin() * v.speed_mps, 0.0, v.yaw.cos() * v.speed_mps],
                                1.6,
                            );
                        }
                    }
                    self.input.mouse_dx = 0.0;
                    self.input.mouse_dy = 0.0;
                    self.input.toggle_view_pressed = false;
                    self.input.interact_pressed = false;
                    self.input.cycle_car_cam_pressed = false;
                    self.accum_dt -= FIXED_DT;
                }

                let sun = sun_dir_from_time(self.tod_hours);
                let cam =
                    self.bundle
                        .player
                        .camera_frame(&self.bundle.fleet, self.elapsed_sec, sun);

                // Step procedural Mediterranean audio (engine, tire scrub, surf, fountains, footsteps)
                let driving_speed = self
                    .bundle
                    .player
                    .driving_vehicle
                    .map(|idx| self.bundle.fleet.vehicles[idx].speed_mps);
                let throttle = if self.input.forward { 1.0 } else { 0.0 };
                let drifting = driving_speed
                    .map(|s| {
                        s.abs() > 14.0
                            && (self.input.handbrake || self.input.left || self.input.right)
                    })
                    .unwrap_or(false);
                let on_foot_speed = if driving_speed.is_none()
                    && (self.input.forward
                        || self.input.backward
                        || self.input.left
                        || self.input.right)
                {
                    if self.input.sprint { 11.0 } else { 5.2 }
                } else {
                    0.0
                };
                self.audio.step_and_push(
                    dt,
                    cam.eye,
                    driving_speed,
                    throttle,
                    drifting,
                    on_foot_speed,
                    self.bundle.player.walk_phase,
                    &self.bundle.terrain,
                    &self.bundle.layout.fountains,
                );

                let mut dynamics = self.bundle.fleet.collect_draws();
                if let Some(av) = self.bundle.player.avatar_draw() {
                    dynamics.push(av);
                }
                for b in &self.bundle.layout.boats {
                    let mesh_id = if b.scale >= 1.05 {
                        MESH_ID_YACHT
                    } else {
                        MESH_ID_BOAT
                    };
                    let bob = (self.elapsed_sec * 1.2 + b.seed * 6.28).sin() * 0.12;
                    let roll = (self.elapsed_sec * 0.9 + b.seed * 4.1).cos() * 0.03;
                    dynamics.push(types::DynamicMeshDraw {
                        mesh_id,
                        model_mat: compose_trs_matrix([b.x, bob, b.z], b.rot_y, 0.0, roll),
                        tint: [1.0, 1.0, 1.0, 1.0],
                    });
                }
                dynamics.extend(self.bundle.crowds.collect_draws(cam.eye));
                self.bundle.props.emit_draws(cam.eye, &mut dynamics);

                if let (Some(surface), Some(device), Some(queue), Some(renderer)) =
                    (&self.surface, &self.device, &self.queue, &mut self.renderer)
                {
                    match surface.get_current_texture() {
                        wgpu::CurrentSurfaceTexture::Success(frame)
                        | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                            let view = frame
                                .texture
                                .create_view(&wgpu::TextureViewDescriptor::default());
                            renderer.render_to_view(device, queue, &view, &cam, &dynamics);
                            queue.present(frame);
                            self.presented_frames += 1;
                        }
                        wgpu::CurrentSurfaceTexture::Lost
                        | wgpu::CurrentSurfaceTexture::Outdated => {
                            if let Some(cfg) = &self.config {
                                surface.configure(device, cfg);
                            }
                        }
                        _ => {}
                    }
                }

                if self.presented_frames % 15 == 0 {
                    self.update_title();
                }

                if let Some(limit) = self.smoke_frames {
                    if self.presented_frames >= limit {
                        println!(
                            "[SMOKE PASS] Presented {} live frames ({:.0} FPS)",
                            self.presented_frames, self.fps_smooth
                        );
                        event_loop.exit();
                        return;
                    }
                }

                if let Some(win) = &self.window {
                    win.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut verify = false;
    let mut smoke = false;
    let mut capture_dir: Option<PathBuf> = None;
    let mut width = 1920u32;
    let mut height = 1080u32;
    let mut seed = DEFAULT_SEED;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--verify" => verify = true,
            "--smoke" => smoke = true,
            "--capture" => {
                capture_dir = Some(PathBuf::from(
                    args.next().ok_or("Missing directory after --capture")?,
                ));
            }
            "--4k" => {
                width = 3840;
                height = 2160;
            }
            "--w" => {
                width = args
                    .next()
                    .ok_or("Missing width")?
                    .parse()
                    .map_err(|_| "Invalid width")?;
            }
            "--h" => {
                height = args
                    .next()
                    .ok_or("Missing height")?
                    .parse()
                    .map_err(|_| "Invalid height")?;
            }
            "--seed" => {
                seed = args
                    .next()
                    .ok_or("Missing seed")?
                    .parse()
                    .map_err(|_| "Invalid seed")?;
            }
            "-h" | "--help" => {
                println!(
                    "Athenaion Open World (6km×6km Greek GTA-scale procedural world)\n\
                     Usage:\n\
                       athenaion_open_world [--verify | --smoke | --capture <DIR> [--4k] [--w N --h N]] [--seed N]\n\
                     Controls:\n\
                       Click window: grab mouse look | Esc: release/exit\n\
                       WASD + Shift + Space: move/sprint/jump or drive/handbrake\n\
                       E / F: enter or exit nearest car\n\
                       V: toggle 1P / 3P on foot (or cycle car camera)\n\
                       C: cycle car camera (Chase / 1P Cockpit / Hood)\n\
                       1-5: fast-travel (Acropolis, Fountain Plaza, Car, Harbor, Countryside)\n\
                       T: advance time of day"
                );
                return Ok(());
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }

    if verify {
        return run_verify(seed);
    }
    if let Some(dir) = capture_dir {
        return run_capture(seed, dir, width, height);
    }

    let bundle = WorldBundle::build(seed);
    let event_loop = EventLoop::new().map_err(|e| format!("EventLoop error: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = LiveApp::new(bundle, if smoke { Some(5) } else { None });
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("Run error: {e}"))?;
    Ok(())
}
