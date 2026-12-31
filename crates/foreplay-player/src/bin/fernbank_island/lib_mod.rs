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
//! Promoted as a reusable library basis under `foreplay_player::fernbank_island` and also
//! exposed via the `fernbank_island` CLI binary (`run_cli()`).

#![forbid(unsafe_code)]

pub mod arch_mesh;
pub mod assets;
mod coastal_relief;
mod emerald_beach_rt;
mod ford;
pub mod gameplay;
mod habitat_trail;
mod live_terrain;
mod live_terrain_runoff;
mod paved_causeway;
mod paved_replay;
pub mod pcg_flora;
pub mod renderer;
mod rocky_shore;
mod rocky_shore_sim;
mod rt_proving_ground;
mod sandbox;
mod shore_band;
mod shore_bed;
mod shore_breakers;
mod shore_camps;
mod shore_checkpoint;
mod shore_dragon;
mod shore_hearth;
mod shore_landscape;
mod shore_residue;
mod shore_rockforge;
mod shore_tracks;
mod shore_weather;
mod terrain_benchmark;
pub mod types;
pub mod waterfall;
pub mod world_gen;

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
    CameraFrame, DARK_OPS_CORE_POS, DynamicInstance, HARBOR_VILLAGE_POS, INSTANCE_SLOT_TAG_BUILTIN,
    INSTANCE_SLOT_TAG_EXPLICIT, ISLAND_SEED, OLD_TOWN_POS, PLUNGE_POOL_POS, PlayMode,
    SURF_COVE_POS, TUNNEL_RING_RADIUS_M, TUNNEL_RING_Y_M, TranslucentVertex, WeatherPreset,
};
use world_gen::IslandWorld;

const FIXED_DT: f32 = 1.0 / 60.0;

/// First renderer prop slot reserved for external games' custom meshes (after built-in [`PropKind::ALL`]).
pub const CUSTOM_PROP_SLOT_BASE: usize = PropKind::ALL.len();

/// Minimum custom prop slot capacity guaranteed for external games (`0..32`; renderer grows dynamically beyond this).
pub const CUSTOM_PROP_SLOT_COUNT: usize = 32;

/// Reusable all-in-one Fernbank Island world, geometry, flora, prop bank, and gameplay state.
pub struct IslandState {
    manifest: SandboxManifest,
    registry: SandboxRegistry,
    world: IslandWorld,
    geometry: IslandGeometry,
    grass: Vec<GrassInstance>,
    live_flora: Option<pcg_flora::FloraCache>,
    props: PropMeshBank,
    gameplay: IslandGameplay,
    time_s: f32,
}

impl std::fmt::Debug for IslandState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IslandState")
            .field("seed", &self.world.seed)
            .field("solid_vertices", &self.geometry.solid_vertices.len())
            .field("grass_instances", &self.grass.len())
            .field("mode", &self.gameplay.mode())
            .field("weather", &self.gameplay.weather())
            .field("time_s", &self.time_s)
            .finish()
    }
}

impl IslandState {
    /// Builds the default Fernbank Island world (`ISLAND_SEED` + habitat trail), static geometry,
    /// instanced wind-sway grass, prop mesh bank, and all-in-one [`IslandGameplay`] state machine.
    #[must_use]
    pub fn new_default() -> Self {
        let base = IslandWorld::new(ISLAND_SEED);
        let world = base.clone().with_habitat_trail().unwrap_or(base);
        Self::from_world(world)
    }

    /// Builds an [`IslandState`] from a pre-configured [`IslandWorld`].
    #[must_use]
    pub fn from_world(world: IslandWorld) -> Self {
        Self::from_world_with_live_flora(world, false)
    }

    fn from_world_with_live_flora(world: IslandWorld, live: bool) -> Self {
        let manifest = SandboxManifest::load_or_default();
        let registry = SandboxRegistry::with_fernbank_defaults();
        let mut live_flora = live.then(|| pcg_flora::FloraCache::new(&world));
        let (geometry, grass) = match &mut live_flora {
            Some(cache) => (
                arch_mesh::build_island_geometry_with_flora(&world, cache),
                Vec::new(),
            ),
            None => (build_island_geometry(&world), build_grass_instances(&world)),
        };
        let props = if world.paved.is_some() {
            PropMeshBank::load_for_paved_causeway()
        } else {
            PropMeshBank::load_with_fallbacks()
        };
        let mut gameplay = IslandGameplay::new(&world);
        if let Some(road) = &world.paved {
            let start = road.sections[12];
            let right = Vec3::new(start.tangent.y, 0.0, -start.tangent.x);
            gameplay.start_paved_drive(&world, start.center + right * 1.8, start.tangent);
        }
        Self {
            manifest,
            registry,
            world,
            geometry,
            grass,
            live_flora,
            props,
            gameplay,
            time_s: 1.5,
        }
    }

    /// Returns a shared reference to the procedural [`IslandWorld`].
    #[must_use]
    pub fn world(&self) -> &IslandWorld {
        &self.world
    }

    /// Returns a shared reference to the multi-mode [`IslandGameplay`] state machine.
    #[must_use]
    pub fn gameplay(&self) -> &IslandGameplay {
        &self.gameplay
    }

    /// Returns a mutable reference to the multi-mode [`IslandGameplay`] state machine.
    pub fn gameplay_mut(&mut self) -> &mut IslandGameplay {
        &mut self.gameplay
    }

    fn prop_slot(kind: PropKind) -> usize {
        PropKind::ALL.iter().position(|k| *k == kind).unwrap_or(0)
    }

    /// Uploads the static world geometry, instanced grass tufts, built-in prop meshes, and
    /// dynamic barrel surf wave mesh into `renderer`.
    pub fn upload_to_renderer(&self, renderer: &mut IslandRenderer) {
        renderer.upload_static_world(
            &self.geometry.solid_vertices,
            &self.geometry.solid_indices,
            &self.geometry.translucent_vertices,
            &self.geometry.translucent_indices,
        );
        renderer.upload_grass_instances(self.live_flora.as_ref().map_or(
            self.grass.as_slice(),
            pcg_flora::FloraCache::grass_instances,
        ));
        for (kind, verts, idx) in self.props.meshes() {
            renderer.upload_prop_mesh(Self::prop_slot(*kind), verts, idx);
        }
        self.sync_barrel_mesh(renderer);
    }

    /// Uploads a custom game prop mesh into custom slot `slot` (stored at
    /// `CUSTOM_PROP_SLOT_BASE + slot`, supporting `0..32` and growing dynamically beyond).
    pub fn upload_custom_prop(
        &self,
        renderer: &mut IslandRenderer,
        slot: usize,
        verts: &[types::IslandVertex],
        idx: &[u32],
    ) {
        renderer.upload_prop_mesh(CUSTOM_PROP_SLOT_BASE + slot, verts, idx);
    }

    /// Returns the island's standard animated props, vehicles, boats, sharks, spiders, and NPCs
    /// with their built-in prop slots encoded in `_pad`, so external games can inspect or extend
    /// the slice with custom instances.
    #[must_use]
    pub fn build_dynamic_instances(&self) -> Vec<DynamicInstance> {
        self.gameplay
            .collect_instances(&self.world)
            .into_iter()
            .map(|(kind, mut inst)| {
                inst._pad = [Self::prop_slot(kind) as u32, INSTANCE_SLOT_TAG_BUILTIN, 0];
                inst
            })
            .collect()
    }

    /// Steps Fernbank's built-in multi-mode mechanics (on-foot, swimming/diving, SupraSurfer
    /// surfing, driving, boating, wingsuit, and Voyager FPS) by `dt` seconds.
    pub fn step_mechanics(&mut self, input: &InputState, dt: f32) {
        self.gameplay.step(dt, *input, &self.world);
        if dt.is_finite() && dt > 0.0 {
            self.time_s += dt.clamp(1.0 / 240.0, 0.05);
        }
    }

    /// Renders a full AAA Fernbank frame (2048² PCF shadow map, Rayleigh/Mie sky + clouds,
    /// static world PBR, instanced wind-sway grass, dynamic props, translucent ocean/waterfalls/
    /// barrel wave/glass domes) into an [`image::RgbaImage`].
    ///
    /// `extra_instances` may contain:
    /// - only custom instances (tagged via [`DynamicInstance::with_custom_slot`],
    ///   [`DynamicInstance::with_prop_slot`], or `_pad[0]` custom slot index), in which case
    ///   Fernbank's standard dynamic instances are automatically included; OR
    /// - a slice built by extending [`Self::build_dynamic_instances`], which is rendered
    ///   without duplicating the built-in props.
    pub fn render_capture_rgba(
        &self,
        renderer: &mut IslandRenderer,
        cam: &CameraFrame,
        extra_instances: &[DynamicInstance],
        time_s: f32,
    ) -> Result<image::RgbaImage, String> {
        self.sync_barrel_mesh(renderer);
        let includes_builtin = extra_instances
            .iter()
            .any(|inst| inst._pad[1] == INSTANCE_SLOT_TAG_BUILTIN);
        let mut slotted = if includes_builtin {
            Vec::with_capacity(extra_instances.len())
        } else {
            let mut base = self.collect_render_instances();
            base.reserve(extra_instances.len());
            base
        };
        for &inst in extra_instances {
            let slot = Self::resolve_instance_slot(renderer, &inst);
            slotted.push((slot, inst));
        }
        renderer.render_to_rgba(cam, self.gameplay.weather(), time_s, &slotted)
    }

    /// Renders a full AAA Fernbank frame into an [`image::RgbaImage`] with explicit
    /// `(prop_slot, DynamicInstance)` pairs.
    pub fn render_capture_slotted_rgba(
        &self,
        renderer: &mut IslandRenderer,
        cam: &CameraFrame,
        instances: &[(usize, DynamicInstance)],
        time_s: f32,
    ) -> Result<image::RgbaImage, String> {
        self.sync_barrel_mesh(renderer);
        renderer.render_to_rgba(cam, self.gameplay.weather(), time_s, instances)
    }

    /// Launches the interactive windowed Fernbank Island experience with default world settings.
    pub fn run_windowed_default() {
        run_windowed_default();
    }

    fn resolve_instance_slot(renderer: &IslandRenderer, inst: &DynamicInstance) -> usize {
        let raw = inst._pad[0] as usize;
        match inst._pad[1] {
            INSTANCE_SLOT_TAG_EXPLICIT | INSTANCE_SLOT_TAG_BUILTIN => raw,
            _ => {
                if raw >= CUSTOM_PROP_SLOT_BASE {
                    raw
                } else {
                    let custom_slot = CUSTOM_PROP_SLOT_BASE + raw;
                    if renderer.has_prop_mesh(custom_slot) {
                        custom_slot
                    } else {
                        raw
                    }
                }
            }
        }
    }

    fn install_live_terrain(
        &mut self,
        renderer: &mut IslandRenderer,
        edit: &mut live_terrain::AcceptedEdit,
    ) -> live_terrain::EditDisplayUpdate {
        let flora = self
            .live_flora
            .as_mut()
            .expect("live terrain starts with a local flora cache");
        let prepared = edit
            .prepared
            .take()
            .unwrap_or_else(|| edit.prepare_display(flora));
        let start = Instant::now();
        let mut terrain_vertices = 0;
        for (offset, vertices) in &prepared.terrain {
            let count = vertices.len();
            self.geometry.solid_vertices[*offset..*offset + count].copy_from_slice(vertices);
            renderer.update_solid_vertices(*offset, vertices);
            terrain_vertices += count;
        }
        let solid = flora.patch_solid_geometry(&mut self.geometry);
        for range in &solid {
            renderer
                .update_solid_vertices(range.start, &self.geometry.solid_vertices[range.clone()]);
        }
        let grass_buffer_bytes =
            renderer.patch_grass_instances(flora.grass_instances(), flora.grass_dirty_spans());
        self.world = edit.world.clone();
        live_terrain::EditDisplayUpdate {
            flora: prepared.flora,
            terrain_vertices,
            terrain_bytes: terrain_vertices * size_of::<types::IslandVertex>(),
            flora_solid_bytes: solid.iter().map(std::ops::Range::len).sum::<usize>()
                * size_of::<types::IslandVertex>(),
            grass_buffer_bytes,
            prepare_ms: prepared.prepare_ms,
            update_ms: start.elapsed().as_secs_f64() * 1000.0,
        }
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

    /// Collects the island's standard animated props paired with their renderer prop slot indices.
    #[must_use]
    pub fn collect_render_instances(&self) -> Vec<(usize, DynamicInstance)> {
        self.gameplay
            .collect_instances(&self.world)
            .into_iter()
            .map(|(k, inst)| (Self::prop_slot(k), inst))
            .collect()
    }
}

/// Launches the interactive windowed Fernbank Island experience with default world settings.
pub fn run_windowed_default() {
    let base = IslandWorld::new(ISLAND_SEED);
    let world = base.clone().with_habitat_trail().unwrap_or(base);
    let event_loop = EventLoop::new().expect("create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = IslandApp::new(None, false, world, None);
    event_loop.run_app(&mut app).expect("run app");
}

fn run_verify(world: IslandWorld) -> Result<(), String> {
    let mut state = IslandState::from_world(world.clone());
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
            return Err(format!(
                "Non-finite player position in mode {mode:?}: {pos:?}"
            ));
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
    let mut state_a = IslandState::from_world(world.clone());
    let mut state_b = IslandState::from_world(world);
    for state_run in [&mut state_a, &mut state_b] {
        state_run
            .gameplay
            .switch_mode(PlayMode::Surfing, &state_run.world);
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

fn run_capture(out_dir: &Path, width: u32, height: u32, world: IslandWorld) -> Result<(), String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create capture dir {}: {e}", out_dir.display()))?;

    let mut state = IslandState::from_world(world);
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
            "06_tactical_command.png",
            CameraFrame {
                eye: Vec3::new(
                    DARK_OPS_CORE_POS.x + 18.0,
                    DARK_OPS_CORE_POS.y + 1.8,
                    DARK_OPS_CORE_POS.z - 22.0,
                ),
                target: Vec3::new(
                    DARK_OPS_CORE_POS.x,
                    DARK_OPS_CORE_POS.y + 1.6,
                    DARK_OPS_CORE_POS.z + 8.0,
                ),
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
        (
            "09_river_mouth_bridge.png",
            CameraFrame {
                eye: Vec3::new(-32.0, 12.0, -221.0),
                target: Vec3::new(-18.0, 4.5, -194.0),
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
    state
        .gameplay
        .start_alpine_ford_drive(&state.world)
        .ok_or("surveyed Alpine ford is unavailable")?;
    let mut submerged_vehicle = None;
    for _ in 0..(60 * 14) {
        state.gameplay.step(
            FIXED_DT,
            InputState {
                forward: 0.7,
                ..InputState::default()
            },
            &state.world,
        );
        state.time_s += FIXED_DT;
        let car = state.gameplay.driving_position();
        if state
            .world
            .alpine_water_sample(bevy_math::Vec2::new(car.x, car.z))
            .is_some_and(|water| water.depth >= 0.31)
        {
            submerged_vehicle = Some(car);
            break;
        }
    }
    let car = submerged_vehicle.ok_or("capture drive did not reach the wet shoal")?;
    let cam = CameraFrame {
        eye: car + Vec3::new(6.0, 7.0, 12.0),
        target: car + Vec3::new(-3.2, -0.35, -2.0),
        up: Vec3::Y,
        fov_deg: 51.0,
        near: 0.3,
        far: 1400.0,
        underwater: false,
        inside_tunnel: false,
        inside_bunker: false,
    };
    let path = out_dir.join("10_alpine_ford.png");
    renderer.render_to_png(
        &path,
        &cam,
        WeatherPreset::CoastalSun,
        state.time_s,
        &state.collect_render_instances(),
    )?;
    println!("Captured {}", path.display());
    Ok(())
}

struct IslandApp {
    smoke_frames: Option<u32>,
    frames_rendered: u32,
    window: Option<Arc<Window>>,
    renderer: Option<IslandRenderer>,
    rays_runner: rt_proving_ground::InteractiveRaysRunner,
    state: IslandState,
    live_terrain: Option<live_terrain::LiveTerrain>,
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
    fn new(
        smoke_frames: Option<u32>,
        rays_enabled: bool,
        world: IslandWorld,
        live_terrain: Option<live_terrain::LiveTerrain>,
    ) -> Self {
        Self {
            smoke_frames,
            frames_rendered: 0,
            window: None,
            renderer: None,
            rays_runner: rt_proving_ground::InteractiveRaysRunner::new(rays_enabled),
            state: IslandState::from_world_with_live_flora(world, live_terrain.is_some()),
            live_terrain,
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
        InputState {
            forward,
            right,
            jump: std::mem::take(&mut self.pending_jump) || self.keys.contains(&KeyCode::Space),
            sprint: self.keys.contains(&KeyCode::ShiftLeft)
                || self.keys.contains(&KeyCode::ShiftRight),
            crouch: self.keys.contains(&KeyCode::ControlLeft) || self.keys.contains(&KeyCode::KeyC),
            interact: std::mem::take(&mut self.pending_interact),
            fire: self.mouse_fire,
            aim: self.mouse_aim,
            switch_mode: self.pending_mode.take(),
            cycle_weather: std::mem::take(&mut self.pending_weather),
            yaw_delta: std::mem::take(&mut self.yaw_delta),
            pitch_delta: std::mem::take(&mut self.pitch_delta),
        }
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
                if let (Some(live), Some(renderer)) = (&mut self.live_terrain, &mut self.renderer) {
                    match live.poll(&self.state.world, &mut self.state.live_flora) {
                        Ok(Some(mut edit)) => {
                            let display = self.state.install_live_terrain(renderer, &mut edit);
                            live.complete(edit, display);
                        }
                        Ok(None) => {}
                        Err(error) => {
                            eprintln!("TerrainForge rejected revision: {error}");
                            if self.state.live_flora.is_none() {
                                // Preserve the last installed GPU buffers if a worker exits during preparation.
                                self.live_terrain = None;
                            }
                        }
                    }
                }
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

/// CLI entrypoint backing the `fernbank_island` binary.
pub fn run_cli() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(mode) = args.first().map(String::as_str) {
        let result = match mode {
            "--rocky-shore" => Some(rocky_shore::windowed(
                args.iter().any(|arg| arg == "--smoke"),
            )),
            "--rocky-shore-verify" => Some(rocky_shore::verify()),
            "--rocky-shore-capture" | "--rocky-shore-frames" => Some(
                args.get(1)
                    .filter(|path| !path.starts_with("--"))
                    .ok_or_else(|| format!("Usage: fernbank_island {mode} <DIR>"))
                    .and_then(|path| {
                        rocky_shore::capture(Path::new(path), mode.ends_with("frames"))
                    }),
            ),
            _ => None,
        };
        if let Some(result) = result {
            if let Err(error) = result {
                eprintln!("ROCKY SHORE FAILED: {error}");
                std::process::exit(1);
            }
            return;
        }
    }
    let mut verify = false;
    let mut smoke = false;
    let mut capture_dir: Option<PathBuf> = None;
    let mut rt_verify = false;
    let mut rt_benchmark = false;
    let mut rt_capture_dir: Option<PathBuf> = None;
    let mut rt_ab_moonshots_dir: Option<PathBuf> = None;
    let mut rt_emerald_beach_dir: Option<PathBuf> = None;
    let mut rt_soma = false;
    let mut rt_turbo = false;
    let mut rt_fused_denoise = false;
    let mut rt_sasos = false;
    let mut rt_ploc = false;
    let mut rt_sms = false;
    let mut rt_gaussian_relief_dir: Option<PathBuf> = None;
    let mut terrain_benchmark_dir: Option<PathBuf> = None;
    let mut terrain_recipe_path: Option<PathBuf> = None;
    let mut live_terrain_path: Option<PathBuf> = None;
    let mut live_terrain_review_dir: Option<PathBuf> = None;
    let mut paved_replay_dir: Option<PathBuf> = None;
    let mut paved = false;
    let mut rays_enabled = false;
    let mut width = 1920u32;
    let mut height = 1080u32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--verify" => verify = true,
            "--smoke" => smoke = true,
            "--rays" => rays_enabled = true,
            "--paved-causeway" => paved = true,
            "--paved-replay" => {
                let Some(dir) = args.get(i + 1).filter(|path| !path.starts_with("--")) else {
                    eprintln!("Usage: fernbank_island --paved-replay <DIR>");
                    std::process::exit(2);
                };
                paved_replay_dir = Some(PathBuf::from(dir));
                i += 1;
            }
            "--rt-verify" => rt_verify = true,
            "--rt-benchmark" => rt_benchmark = true,
            "--rt-soma" => rt_soma = true,
            "--rt-turbo" => rt_turbo = true,
            "--rt-fused-denoise" => rt_fused_denoise = true,
            "--rt-sasos" => rt_sasos = true,
            "--rt-ploc" => rt_ploc = true,
            "--rt-sms" => rt_sms = true,
            "--rt-emerald-beach" => {
                let Some(dir) = args.get(i + 1).filter(|dir| !dir.starts_with("--")) else {
                    eprintln!("Usage: fernbank_island --rt-emerald-beach <DIR>");
                    std::process::exit(2);
                };
                rt_emerald_beach_dir = Some(PathBuf::from(dir));
                i += 1;
            }
            "--rt-ab-moonshots" => {
                let Some(dir) = args.get(i + 1).filter(|dir| !dir.starts_with("--")) else {
                    eprintln!("Usage: fernbank_island --rt-ab-moonshots <DIR>");
                    std::process::exit(2);
                };
                rt_ab_moonshots_dir = Some(PathBuf::from(dir));
                i += 1;
            }
            "--terrain-benchmark"
            | "--terrain-recipe"
            | "--terrain-live"
            | "--terrain-live-review" => {
                let flag = args[i].as_str();
                let Some(path) = args.get(i + 1).filter(|path| !path.starts_with("--")) else {
                    eprintln!("Usage: fernbank_island {flag} <PATH>");
                    std::process::exit(2);
                };
                match flag {
                    "--terrain-benchmark" => terrain_benchmark_dir = Some(PathBuf::from(path)),
                    "--terrain-live" => live_terrain_path = Some(PathBuf::from(path)),
                    "--terrain-live-review" => live_terrain_review_dir = Some(PathBuf::from(path)),
                    _ => terrain_recipe_path = Some(PathBuf::from(path)),
                }
                i += 1;
            }
            "--rt-gaussian-relief" => {
                let Some(dir) = args.get(i + 1).filter(|dir| !dir.starts_with("--")) else {
                    eprintln!("Usage: fernbank_island --rt-gaussian-relief <DIR>");
                    std::process::exit(2);
                };
                rt_gaussian_relief_dir = Some(PathBuf::from(dir));
                i += 1;
            }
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
            "--720p" => {
                width = 1280;
                height = 720;
            }
            _ => {}
        }
        i += 1;
    }

    if let Some(dir) = live_terrain_review_dir {
        if let Err(error) = live_terrain::capture_review(&dir, width, height) {
            eprintln!("TERRAINFORGE REVIEW FAILED: {error}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(dir) = paved_replay_dir {
        if let Err(error) = paved_replay::run(&dir, width, height) {
            eprintln!("PAVED CAUSEWAY REPLAY FAILED: {error}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(dir) = terrain_benchmark_dir {
        if terrain_recipe_path.is_some()
            || capture_dir.is_some()
            || verify
            || smoke
            || rt_verify
            || rt_benchmark
            || rt_capture_dir.is_some()
            || rt_gaussian_relief_dir.is_some()
        {
            eprintln!("--terrain-benchmark runs its own matched replays and captures");
            std::process::exit(2);
        }
        match terrain_benchmark::run(&dir, width, height) {
            Ok(()) => return,
            Err(error) => {
                eprintln!("TERRAIN BENCHMARK FAILED: {error}");
                std::process::exit(1);
            }
        }
    }

    if terrain_recipe_path.is_some()
        && (rt_verify
            || rt_benchmark
            || rt_capture_dir.is_some()
            || rt_gaussian_relief_dir.is_some()
            || rays_enabled)
    {
        eprintln!("--terrain-recipe applies to the native island renderer and vehicle simulation");
        std::process::exit(2);
    }

    if let Some(dir) = rt_emerald_beach_dir {
        let any_toggle =
            rt_soma || rt_turbo || rt_fused_denoise || rt_sasos || rt_ploc || rt_sms;
        let flags = if any_toggle {
            rt_proving_ground::MoonshotAbFlags {
                soma: rt_soma,
                turbo: rt_turbo,
                fused_denoise: rt_fused_denoise,
                sasos: rt_sasos,
                ploc: rt_ploc,
                sms: rt_sms,
            }
        } else {
            rt_proving_ground::MoonshotAbFlags::default()
        };
        if let Err(err) = emerald_beach_rt::run_rt_emerald_beach(&dir, width, height, flags) {
            eprintln!("RT EMERALD BEACH FAILED: {err}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(dir) = rt_ab_moonshots_dir {
        let any_toggle =
            rt_soma || rt_turbo || rt_fused_denoise || rt_sasos || rt_ploc || rt_sms;
        let flags = if any_toggle {
            rt_proving_ground::MoonshotAbFlags {
                soma: rt_soma,
                turbo: rt_turbo,
                fused_denoise: rt_fused_denoise,
                sasos: rt_sasos,
                ploc: rt_ploc,
                sms: rt_sms,
            }
        } else {
            rt_proving_ground::MoonshotAbFlags::default()
        };
        if let Err(err) = rt_proving_ground::run_rt_ab_moonshots(&dir, width, height, flags) {
            eprintln!("RT AB MOONSHOTS FAILED: {err}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(dir) = rt_gaussian_relief_dir {
        if let Err(err) = rt_proving_ground::run_gaussian_relief_capture(&dir) {
            eprintln!("GAUSSIAN RELIEF CAPTURE FAILED: {err}");
            std::process::exit(1);
        }
        return;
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

    if live_terrain_path.is_some() && terrain_recipe_path.is_some() {
        eprintln!("Choose --terrain-live or --terrain-recipe for Fernbank terrain");
        std::process::exit(2);
    }
    let custom_terrain = terrain_recipe_path.is_some();
    let (mut world, live_terrain) = match (live_terrain_path, terrain_recipe_path) {
        (Some(path), _) => match live_terrain::LiveTerrain::open(path) {
            Ok((world, live)) => (world, Some(live)),
            Err(error) => {
                eprintln!("TERRAINFORGE LIVE FAILED: {error}");
                std::process::exit(1);
            }
        },
        (None, Some(path)) => match terrain_benchmark::load_world(&path) {
            Ok(world) => (world, None),
            Err(error) => {
                eprintln!("TERRAIN RECIPE FAILED: {error}");
                std::process::exit(1);
            }
        },
        (None, None) => (IslandWorld::new(ISLAND_SEED), None),
    };
    if paved && live_terrain.is_none() {
        if !custom_terrain {
            match coastal_relief::prepare(world) {
                Ok((weathered, _)) => world = weathered,
                Err(error) => {
                    eprintln!("FERNBANK COASTAL WEATHERING FAILED: {error}");
                    std::process::exit(1);
                }
            }
        }
        match world.with_paved_causeway() {
            Ok(cooked) => world = cooked,
            Err(error) => {
                eprintln!("PAVED CAUSEWAY COOK FAILED: {error}");
                std::process::exit(1);
            }
        }
    }
    if live_terrain.is_none() {
        match world.with_habitat_trail() {
            Ok(habitat) => world = habitat,
            Err(error) => {
                eprintln!("FERNBANK HABITAT TRAIL FAILED: {error}");
                std::process::exit(1);
            }
        }
    }
    if verify {
        if let Err(err) = run_verify(world.clone()) {
            eprintln!("VERIFY FAILED: {err}");
            std::process::exit(1);
        }
        if capture_dir.is_none() && !smoke {
            return;
        }
    }

    if let Some(dir) = capture_dir {
        if let Err(err) = run_capture(&dir, width, height, world) {
            eprintln!("CAPTURE FAILED: {err}");
            std::process::exit(1);
        }
        return;
    }

    let event_loop = EventLoop::new().expect("create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = IslandApp::new(
        if smoke { Some(5) } else { None },
        rays_enabled,
        world,
        live_terrain,
    );
    event_loop.run_app(&mut app).expect("run app");
}

#[cfg(test)]
mod library_api_tests {
    use super::*;

    #[test]
    fn promoted_library_api_exposes_default_state_and_custom_slot_mapping() {
        let mut state = IslandState::new_default();
        assert!(state.world().terrain_height(0.0, 0.0).is_finite());
        let instances = state.build_dynamic_instances();
        assert!(!instances.is_empty());
        assert_eq!(CUSTOM_PROP_SLOT_BASE, PropKind::ALL.len());
        assert!(CUSTOM_PROP_SLOT_COUNT >= 32);

        let before_pos = state.gameplay().player_position();
        state.step_mechanics(
            &InputState {
                forward: 1.0,
                ..InputState::default()
            },
            FIXED_DT,
        );
        let after_pos = state.gameplay().player_position();
        assert!(before_pos.is_finite() && after_pos.is_finite());
    }
}
