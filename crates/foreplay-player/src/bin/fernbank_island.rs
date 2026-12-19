// SPDX-License-Identifier: MPL-2.0
//! Fernbank Island — Diegetic All-In-One Foreplay Showcase Template (`fernbank_island`)
//!
//! Unifies Foreplay's signature systems into one dense, pure-math coastal island:
//! - Mid-island Great Basalt Cliff & Triple Waterfalls (FluidFlux hydrology)
//! - SW Barrel Surf Cove & Boats (SupraSurfer `foreplay-physics::surf` + `fluid_buoyancy`)
//! - 360° Coastal Highway & East Cliff Switchbacks (`vehicle` + `xtricky_snow` Gaussian causal ground)
//! - NW Croatian/Greek Cliffside Walled Old Town (terracotta roofs, alleys, domed church & bell tower)
//! - SE Timber Harbor Village & SupraSurfer Beach NPC Cast (diegetic RPG/crafting/quests)
//! - Subterranean Voyager Dark-Ops Facility & Tartarus 3D SDF Spider Caverns
//! - Full-Ring Submerged Underwater Glass Tunnel & Observation Domes (`y = -7.5 m`)
//! - NE Highland Lookout, Weather Spire & Wingsuit Flight (`wingsuit_aerial`)
//!
//! Usage:
//!   fernbank_island                   # Interactive windowed demo
//!   fernbank_island --verify          # Deterministic headless multi-mode verification
//!   fernbank_island --capture <DIR>   # Capture 8 scenic 1920x1080 GPU screenshots
//!   fernbank_island --smoke           # 5-frame windowed smoke test

#![forbid(unsafe_code)]

#[path = "fernbank_island/arch_mesh.rs"]
mod arch_mesh;
#[path = "fernbank_island/assets.rs"]
mod assets;
#[path = "fernbank_island/gameplay.rs"]
mod gameplay;
#[path = "fernbank_island/pcg_flora.rs"]
mod pcg_flora;
#[path = "fernbank_island/renderer.rs"]
mod renderer;
#[path = "fernbank_island/rt_proving_ground.rs"]
mod rt_proving_ground;
#[path = "fernbank_island/sandbox.rs"]
mod sandbox;
#[path = "fernbank_island/types.rs"]
mod types;
#[path = "fernbank_island/world_gen.rs"]
mod world_gen;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use bevy_math::Vec3;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

use arch_mesh::{IslandGeometry, build_island_geometry};
use assets::{PropKind, PropMeshBank};
use gameplay::{InputState, IslandGameplay};
use pcg_flora::{GrassInstance, build_grass_instances};
use renderer::IslandRenderer;
use sandbox::{SandboxManifest, SandboxRegistry};
use types::{
    CameraFrame, DARK_OPS_CORE_POS, DynamicInstance, HARBOR_VILLAGE_POS,
    ISLAND_SEED, OLD_TOWN_POS, PLUNGE_POOL_POS, PlayMode, SURF_COVE_POS, TUNNEL_RING_RADIUS_M,
    TUNNEL_RING_Y_M, TranslucentVertex, WeatherPreset,
};
use world_gen::IslandWorld;

const FIXED_DT: f32 = 1.0 / 60.0;

struct IslandState {
    manifest: SandboxManifest,
    registry: SandboxRegistry,
    world: IslandWorld,
    geometry: IslandGeometry,
    grass: Vec<GrassInstance>,
    props: PropMeshBank,
    gameplay: IslandGameplay,
    time_s: f32,
}

impl IslandState {
    fn new() -> Self {
        let manifest = SandboxManifest::load_or_default();
        let registry = SandboxRegistry::with_fernbank_defaults();
        let world = IslandWorld::new(ISLAND_SEED);
        let geometry = build_island_geometry(&world);
        let grass = build_grass_instances(&world);
        let props = PropMeshBank::load_with_fallbacks();
        let gameplay = IslandGameplay::new(&world);
        Self {
            manifest,
            registry,
            world,
            geometry,
            grass,
            props,
            gameplay,
            time_s: 1.5,
        }
    }

    fn prop_slot(kind: PropKind) -> usize {
        PropKind::ALL
            .iter()
            .position(|k| *k == kind)
            .unwrap_or(0)
    }

    fn upload_to_renderer(&self, renderer: &mut IslandRenderer) {
        renderer.upload_static_world(
            &self.geometry.solid_vertices,
            &self.geometry.solid_indices,
            &self.geometry.translucent_vertices,
            &self.geometry.translucent_indices,
        );
        renderer.upload_grass_instances(&self.grass);
        for (kind, verts, idx) in self.props.meshes() {
            renderer.upload_prop_mesh(Self::prop_slot(*kind), verts, idx);
        }
        self.sync_barrel_mesh(renderer);
    }

    fn sync_barrel_mesh(&self, renderer: &mut IslandRenderer) {
        let u_segs = 48usize;
        let v_segs = 28usize;
        let pts = self.gameplay.barrel_wave_mesh_points(u_segs, v_segs);
        if pts.len() < (u_segs + 1) * (v_segs + 1) {
            return;
        }
        let mut verts = Vec::with_capacity(pts.len());
        for (pos, norm, foam, uv) in pts {
            verts.push(TranslucentVertex {
                position: pos,
                kind: 4, // Barrel surf wave
                normal: norm,
                foam,
                uv,
            });
        }
        let mut indices = Vec::with_capacity(u_segs * v_segs * 6);
        let stride = (u_segs + 1) as u32;
        for v in 0..v_segs as u32 {
            for u in 0..u_segs as u32 {
                let i0 = v * stride + u;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
        renderer.update_dynamic_barrel(&verts, &indices);
    }

    fn collect_render_instances(&self) -> Vec<(usize, DynamicInstance)> {
        self.gameplay
            .collect_instances(&self.world)
            .into_iter()
            .map(|(k, inst)| (Self::prop_slot(k), inst))
            .collect()
    }
}

fn run_verify() -> Result<(), String> {
    let mut state = IslandState::new();
    println!("=== Fernbank Island Verification Gate ===");
    println!(
        "Sandbox manifest: {} ({}) | activities={} | grass_tufts={}",
        state.manifest.name,
        state.manifest.id,
        state.registry.active_activities().count(),
        state.grass.len(),
    );
    println!(
        "Static geometry: {} solid verts ({} tris), {} translucent verts ({} tris)",
        state.geometry.solid_vertices.len(),
        state.geometry.solid_indices.len() / 3,
        state.geometry.translucent_vertices.len(),
        state.geometry.translucent_indices.len() / 3
    );
    println!("{}", state.props.report());

    let modes = [
        PlayMode::OnFoot3P,
        PlayMode::Surfing,
        PlayMode::Driving,
        PlayMode::Boating,
        PlayMode::Wingsuit,
        PlayMode::VoyagerFPS1P,
    ];
    for mode in modes {
        state.gameplay.switch_mode(mode, &state.world);
        for step in 0..45 {
            let input = InputState {
                forward: 1.0,
                right: if step % 20 < 10 { 0.35 } else { -0.25 },
                jump: step == 20,
                sprint: true,
                crouch: false,
                interact: step == 5,
                fire: mode == PlayMode::VoyagerFPS1P && step % 6 == 0,
                aim: mode == PlayMode::VoyagerFPS1P,
                switch_mode: None,
                cycle_weather: false,
                yaw_delta: 0.0,
                pitch_delta: 0.0,
            };
            state.gameplay.step(FIXED_DT, input, &state.world);
            state.time_s += FIXED_DT;
        }
        let pos = state.gameplay.player_position();
        if !pos.is_finite() {
            return Err(format!("Non-finite player position in mode {mode:?}: {pos:?}"));
        }
        let hud = state.gameplay.hud_snapshot(&state.world);
        println!(
            "  [{:<11}] zone={:<32} pos=({:6.1},{:5.1},{:6.1}) speed={:4.1} m/s surf_score={} rut={:.2}",
            mode.label(),
            hud.zone_name,
            pos.x,
            pos.y,
            pos.z,
            hud.speed_mps,
            hud.surf_score,
            state.gameplay.last_rut_compaction(),
        );
    }

    // Determinism check: run a fresh instance with identical inputs and compare digests
    let mut state_a = IslandState::new();
    let mut state_b = IslandState::new();
    for state_run in [&mut state_a, &mut state_b] {
        state_run.gameplay.switch_mode(PlayMode::Surfing, &state_run.world);
        for i in 0..60 {
            state_run.gameplay.step(
                FIXED_DT,
                InputState {
                    forward: 1.0,
                    right: 0.25,
                    jump: i == 30,
                    ..InputState::default()
                },
                &state_run.world,
            );
        }
    }
    let da = state_a.gameplay.state_digest();
    let db = state_b.gameplay.state_digest();
    if da != db {
        return Err(format!("Determinism mismatch: {da:#018x} != {db:#018x}"));
    }
    println!("Determinism digest PASS: {da:#018x}");
    Ok(())
}

fn run_capture(out_dir: &Path, width: u32, height: u32) -> Result<(), String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create capture dir {}: {e}", out_dir.display()))?;

    let mut state = IslandState::new();
    // Advance surfing slightly so barrel wave & surfer are mid-carve for shot 2
    state.gameplay.switch_mode(PlayMode::Surfing, &state.world);
    for _ in 0..35 {
        state.gameplay.step(
            FIXED_DT,
            InputState {
                forward: 1.0,
                right: 0.2,
                ..InputState::default()
            },
            &state.world,
        );
        state.time_s += FIXED_DT;
    }

    let mut renderer = IslandRenderer::new_headless(width, height)?;
    state.upload_to_renderer(&mut renderer);
    let instances = state.collect_render_instances();

    // Tunnel interior point along the SW/S ring (submerged at y = -7.5 m)
    let tunnel_angle: f32 = -std::f32::consts::FRAC_PI_2 - 0.35;
    let tunnel_next: f32 = tunnel_angle + 0.14;
    let tunnel_eye = Vec3::new(
        TUNNEL_RING_RADIUS_M * tunnel_angle.cos(),
        TUNNEL_RING_Y_M + 1.7,
        TUNNEL_RING_RADIUS_M * tunnel_angle.sin(),
    );
    let tunnel_target = Vec3::new(
        TUNNEL_RING_RADIUS_M * tunnel_next.cos(),
        TUNNEL_RING_Y_M + 1.6,
        TUNNEL_RING_RADIUS_M * tunnel_next.sin(),
    );

    let shots: Vec<(&str, CameraFrame, WeatherPreset)> = vec![
        (
            "01_aerial_island.png",
            CameraFrame {
                eye: Vec3::new(15.0, 195.0, -395.0),
                target: Vec3::new(0.0, 14.0, 10.0),
                up: Vec3::Y,
                fov_deg: 52.0,
                near: 0.5,
                far: 1800.0,
                underwater: false,
                inside_tunnel: false,
                inside_bunker: false,
            },
            WeatherPreset::CoastalSun,
        ),
        (
            "02_surf_barrel_cove.png",
            CameraFrame {
                eye: SURF_COVE_POS + Vec3::new(-22.0, 6.5, -24.0),
                target: SURF_COVE_POS + Vec3::new(6.0, 2.2, 6.0),
                up: Vec3::Y,
                fov_deg: 58.0,
                near: 0.3,
                far: 1400.0,
                underwater: false,
                inside_tunnel: false,
                inside_bunker: false,
            },
            WeatherPreset::CoastalSun,
        ),
        (
            "03_waterfall_cliff_bunker.png",
            CameraFrame {
                eye: PLUNGE_POOL_POS + Vec3::new(18.0, 14.0, -68.0),
                target: Vec3::new(10.0, 18.0, 4.0),
                up: Vec3::Y,
                fov_deg: 54.0,
                near: 0.3,
                far: 1400.0,
                underwater: false,
                inside_tunnel: false,
                inside_bunker: false,
            },
            WeatherPreset::CoastalSun,
        ),
        (
            "04_switchback_driving.png",
            CameraFrame {
                eye: Vec3::new(235.0, 52.0, -55.0),
                target: Vec3::new(138.0, 22.0, 12.0),
                up: Vec3::Y,
                fov_deg: 52.0,
                near: 0.3,
                far: 1400.0,
                underwater: false,
                inside_tunnel: false,
                inside_bunker: false,
            },
            WeatherPreset::GoldenHour,
        ),
        (
            "05_nw_walled_old_town.png",
            CameraFrame {
                eye: OLD_TOWN_POS + Vec3::new(-64.0, 48.0, -76.0),
                target: OLD_TOWN_POS + Vec3::new(4.0, 8.0, 4.0),
                up: Vec3::Y,
                fov_deg: 50.0,
                near: 0.3,
                far: 1400.0,
                underwater: false,
                inside_tunnel: false,
                inside_bunker: false,
            },
            WeatherPreset::GoldenHour,
        ),
        (
            "06_voyager_dark_ops.png",
            CameraFrame {
                eye: Vec3::new(DARK_OPS_CORE_POS.x + 18.0, DARK_OPS_CORE_POS.y + 1.8, DARK_OPS_CORE_POS.z - 22.0),
                target: Vec3::new(DARK_OPS_CORE_POS.x, DARK_OPS_CORE_POS.y + 1.6, DARK_OPS_CORE_POS.z + 8.0),
                up: Vec3::Y,
                fov_deg: 66.0,
                near: 0.15,
                far: 400.0,
                underwater: false,
                inside_tunnel: false,
                inside_bunker: true,
            },
            WeatherPreset::CoastalSun,
        ),
        (
            "07_underwater_glass_tunnel.png",
            CameraFrame {
                eye: tunnel_eye,
                target: tunnel_target,
                up: Vec3::Y,
                fov_deg: 68.0,
                near: 0.15,
                far: 500.0,
                underwater: false,
                inside_tunnel: true,
                inside_bunker: false,
            },
            WeatherPreset::CoastalSun,
        ),
        (
            "08_harbor_village_boats.png",
            CameraFrame {
                eye: HARBOR_VILLAGE_POS + Vec3::new(62.0, 24.0, -78.0),
                target: HARBOR_VILLAGE_POS + Vec3::new(-8.0, 4.0, 6.0),
                up: Vec3::Y,
                fov_deg: 52.0,
                near: 0.3,
                far: 1400.0,
                underwater: false,
                inside_tunnel: false,
                inside_bunker: false,
            },
            WeatherPreset::CoastalSun,
        ),
    ];

    for (filename, cam, weather) in shots {
        let path = out_dir.join(filename);
        renderer.render_to_png(&path, &cam, weather, state.time_s, &instances)?;
        println!("Captured {}", path.display());
    }
    Ok(())
}

struct IslandApp {
    smoke_frames: Option<u32>,
    frames_rendered: u32,
    window: Option<Arc<Window>>,
    renderer: Option<IslandRenderer>,
    rays_runner: rt_proving_ground::InteractiveRaysRunner,
    state: IslandState,
    keys: HashSet<KeyCode>,
    pending_interact: bool,
    pending_jump: bool,
    pending_weather: bool,
    pending_mode: Option<PlayMode>,
    mouse_fire: bool,
    mouse_aim: bool,
    yaw_delta: f32,
    pitch_delta: f32,
    cursor_grabbed: bool,
    last_frame: Instant,
    accumulator: f32,
}

impl IslandApp {
    fn new(smoke_frames: Option<u32>, rays_enabled: bool) -> Self {
        Self {
            smoke_frames,
            frames_rendered: 0,
            window: None,
            renderer: None,
            rays_runner: rt_proving_ground::InteractiveRaysRunner::new(rays_enabled),
            state: IslandState::new(),
            keys: HashSet::new(),
            pending_interact: false,
            pending_jump: false,
            pending_weather: false,
            pending_mode: None,
            mouse_fire: false,
            mouse_aim: false,
            yaw_delta: 0.0,
            pitch_delta: 0.0,
            cursor_grabbed: false,
            last_frame: Instant::now(),
            accumulator: 0.0,
        }
    }

    fn build_input(&mut self) -> InputState {
        let forward = (self.keys.contains(&KeyCode::KeyW) as i32
            - self.keys.contains(&KeyCode::KeyS) as i32) as f32;
        let right = (self.keys.contains(&KeyCode::KeyD) as i32
            - self.keys.contains(&KeyCode::KeyA) as i32) as f32;
        let input = InputState {
            forward,
            right,
            jump: std::mem::take(&mut self.pending_jump) || self.keys.contains(&KeyCode::Space),
            sprint: self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight),
            crouch: self.keys.contains(&KeyCode::ControlLeft) || self.keys.contains(&KeyCode::KeyC),
            interact: std::mem::take(&mut self.pending_interact),
            fire: self.mouse_fire,
            aim: self.mouse_aim,
            switch_mode: self.pending_mode.take(),
            cycle_weather: std::mem::take(&mut self.pending_weather),
            yaw_delta: std::mem::take(&mut self.yaw_delta),
            pitch_delta: std::mem::take(&mut self.pitch_delta),
        };
        input
    }
}

impl ApplicationHandler for IslandApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title("Fernbank Island — Foreplay Engine")
            .with_inner_size(winit::dpi::LogicalSize::new(1440.0, 900.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let mut renderer = IslandRenderer::new_windowed(window.clone()).expect("init renderer");
        self.state.upload_to_renderer(&mut renderer);
        self.window = Some(window);
        self.renderer = Some(renderer);
        self.last_frame = Instant::now();
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if self.cursor_grabbed {
                self.yaw_delta += (dx as f32) * 0.0025;
                self.pitch_delta += (dy as f32) * 0.0022;
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer.resize(size.width.max(1), size.height.max(1));
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => {
                        self.mouse_fire = pressed;
                        if pressed && !self.cursor_grabbed {
                            if let Some(w) = self.window.as_ref() {
                                let _ = w
                                    .set_cursor_grab(CursorGrabMode::Locked)
                                    .or_else(|_| w.set_cursor_grab(CursorGrabMode::Confined));
                                w.set_cursor_visible(false);
                                self.cursor_grabbed = true;
                            }
                        }
                    }
                    MouseButton::Right => self.mouse_aim = pressed,
                    _ => {}
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state,
                        repeat,
                        ..
                    },
                ..
            } => {
                if state == ElementState::Pressed {
                    self.keys.insert(code);
                    if !repeat {
                        match code {
                            KeyCode::Escape => {
                                if self.cursor_grabbed {
                                    if let Some(w) = self.window.as_ref() {
                                        let _ = w.set_cursor_grab(CursorGrabMode::None);
                                        w.set_cursor_visible(true);
                                    }
                                    self.cursor_grabbed = false;
                                } else {
                                    event_loop.exit();
                                }
                            }
                            KeyCode::KeyE => self.pending_interact = true,
                            KeyCode::Space => self.pending_jump = true,
                            KeyCode::KeyT => self.pending_weather = true,
                            KeyCode::KeyR => {
                                let on = self.rays_runner.toggle();
                                println!(
                                    "[Rays House] Interactive toggle: {}",
                                    if on { "ON" } else { "OFF" }
                                );
                                if let Some(w) = self.window.as_ref() {
                                    w.set_title(if on {
                                        "Fernbank Island — Foreplay Engine [RAYS: ON]"
                                    } else {
                                        "Fernbank Island — Foreplay Engine"
                                    });
                                }
                            }
                            KeyCode::KeyB => {
                                let backend = self.rays_runner.cycle_backend();
                                println!("[Rays House] Switched backend to {backend:?}");
                            }
                            KeyCode::Digit1 => self.pending_mode = Some(PlayMode::OnFoot3P),
                            KeyCode::Digit2 => self.pending_mode = Some(PlayMode::Surfing),
                            KeyCode::Digit3 => self.pending_mode = Some(PlayMode::Driving),
                            KeyCode::Digit4 => self.pending_mode = Some(PlayMode::Boating),
                            KeyCode::Digit5 => self.pending_mode = Some(PlayMode::Wingsuit),
                            KeyCode::Digit6 => self.pending_mode = Some(PlayMode::VoyagerFPS1P),
                            KeyCode::KeyV => {
                                let next = if self.state.gameplay.mode() == PlayMode::VoyagerFPS1P {
                                    PlayMode::OnFoot3P
                                } else {
                                    PlayMode::VoyagerFPS1P
                                };
                                self.pending_mode = Some(next);
                            }
                            _ => {}
                        }
                    }
                } else {
                    self.keys.remove(&code);
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().clamp(0.0, 0.1);
                self.last_frame = now;
                self.accumulator += dt;
                while self.accumulator >= FIXED_DT {
                    let input = self.build_input();
                    self.state.gameplay.step(FIXED_DT, input, &self.state.world);
                    self.state.time_s += FIXED_DT;
                    self.accumulator -= FIXED_DT;
                }

                let cam = self.state.gameplay.camera_frame(&self.state.world);
                let hud = self.state.gameplay.hud_snapshot(&self.state.world);
                let weather = self.state.gameplay.weather();
                let instances = self.state.collect_render_instances();

                if let Some(renderer) = self.renderer.as_mut() {
                    self.state.sync_barrel_mesh(renderer);
                    if let Err(err) = renderer.render_frame(
                        &cam,
                        weather,
                        self.state.time_s,
                        &instances,
                        Some(&hud),
                    ) {
                        eprintln!("render error: {err}");
                    }
                }

                if self.rays_runner.is_enabled() {
                    match self.rays_runner.step_frame(
                        &self.state.world,
                        &cam,
                        weather,
                        self.state.time_s,
                        &instances,
                    ) {
                        Ok(Some(_)) => {
                            if self.frames_rendered % 30 == 0 {
                                if let (Some(w), Some(stats)) =
                                    (self.window.as_ref(), self.rays_runner.last_stats())
                                {
                                    w.set_title(&format!(
                                        "Fernbank Island — Foreplay Engine [RAYS: {:?} | shd={:.2}ms gi={:.2}ms den={:.2}ms tot={:.1}ms | vram={:.1}MB]",
                                        stats.backend_used,
                                        stats.rt_shadow_pass_ms,
                                        stats.rt_gi_pass_ms,
                                        stats.denoiser_ms,
                                        stats.total_frame_ms,
                                        (stats.rt_vram_bytes as f64) / (1024.0 * 1024.0),
                                    ));
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(err) => eprintln!("Rays House step error: {err}"),
                    }
                }

                self.frames_rendered += 1;
                if let Some(limit) = self.smoke_frames {
                    if self.frames_rendered >= limit {
                        event_loop.exit();
                        return;
                    }
                }
                if let Some(w) = self.window.as_ref() {
                    w.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut verify = false;
    let mut smoke = false;
    let mut capture_dir: Option<PathBuf> = None;
    let mut rt_verify = false;
    let mut rt_benchmark = false;
    let mut rt_capture_dir: Option<PathBuf> = None;
    let mut rays_enabled = false;
    let mut width = 1920u32;
    let mut height = 1080u32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--verify" => verify = true,
            "--smoke" => smoke = true,
            "--rays" => rays_enabled = true,
            "--rt-verify" => rt_verify = true,
            "--rt-benchmark" => rt_benchmark = true,
            "--rt-capture" => {
                if let Some(dir) = args.get(i + 1) {
                    rt_capture_dir = Some(PathBuf::from(dir));
                    i += 1;
                }
            }
            "--capture" => {
                if let Some(dir) = args.get(i + 1) {
                    capture_dir = Some(PathBuf::from(dir));
                    i += 1;
                }
            }
            "--4k" => {
                width = 3840;
                height = 2160;
            }
            _ => {}
        }
        i += 1;
    }

    if rt_verify {
        if let Err(err) = rt_proving_ground::run_rt_verify() {
            eprintln!("RT VERIFY FAILED: {err}");
            std::process::exit(1);
        }
        if rt_capture_dir.is_none() && !rt_benchmark && !verify && capture_dir.is_none() && !smoke {
            return;
        }
    }

    if let Some(dir) = &rt_capture_dir {
        if let Err(err) = rt_proving_ground::run_rt_capture(dir, width, height) {
            eprintln!("RT CAPTURE FAILED: {err}");
            std::process::exit(1);
        }
        if !rt_benchmark && !verify && capture_dir.is_none() && !smoke {
            return;
        }
    }

    if rt_benchmark {
        if let Err(err) =
            rt_proving_ground::run_rt_benchmark(rt_capture_dir.as_deref(), width, height)
        {
            eprintln!("RT BENCHMARK FAILED: {err}");
            std::process::exit(1);
        }
        if !verify && capture_dir.is_none() && !smoke {
            return;
        }
    }

    if verify {
        if let Err(err) = run_verify() {
            eprintln!("VERIFY FAILED: {err}");
            std::process::exit(1);
        }
        if capture_dir.is_none() && !smoke {
            return;
        }
    }

    if let Some(dir) = capture_dir {
        if let Err(err) = run_capture(&dir, width, height) {
            eprintln!("CAPTURE FAILED: {err}");
            std::process::exit(1);
        }
        return;
    }

    let event_loop = EventLoop::new().expect("create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = IslandApp::new(if smoke { Some(5) } else { None }, rays_enabled);
    event_loop.run_app(&mut app).expect("run app");
}
