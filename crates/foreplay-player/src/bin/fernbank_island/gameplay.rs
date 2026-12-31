// SPDX-License-Identifier: MPL-2.0
//! Diegetic Gameplay, Multi-Mode Physics & Dynamic World Entities for Fernbank Island.
//!
//! Integrates 6 hot-swappable gameplay modes (`OnFoot3P`, `VoyagerFPS1P`, `Surfing`,
//! `Driving`, `Boating`, `Wingsuit`), SupraSurfer beach NPC cast, Tartarus cave spiders,
//! underwater hammerhead shark schools, Voyager FPS combat, and Hyper/Fernbank survival vitals.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec3Swizzles, Vec4};
use foreplay_fps::voyager_port::{
    VoyagerStanceModifiers, VoyagerWeaponArchetype, VoyagerWeaponController, VoyagerWeaponEvent,
    VoyagerWeaponInput,
};
use foreplay_fps::wingsuit_aerial::{
    AerialInput, AerialMode, WingsuitAerialConfig, WingsuitAerialController,
};
use foreplay_physics::fluid_buoyancy::{
    BuoyancyConfig, FluidDomainKind, FluidSample as PhysFluidSample, FluidSurfaceSampler,
    RigidBuoyancyState, step_pontoon_buoyancy,
};
use foreplay_physics::surf::{PerfectWaveField, SurfFeelConfig, SurfInput, SurfboardController};
use foreplay_physics::vehicle::{RaycastVehicle, VehicleFeelSpec, VehicleInput};
use foreplay_physics::xtricky_snow::SnowpackField;
use foreplay_physics::{PhysicsWorldState, RayHit3D};
use foreplay_sim::events::{SimEventQueue, SimOutcome};
use foreplay_sim::ids::{MeterId, StableSimId};
use foreplay_sim::vitals::{MeterDef, SurvivalMeters, SurvivalSchema};

use super::assets::{PropKind, make_instance};
use super::paved_causeway::SupportId;
use super::types::{
    BUNKER_DOOR_POS, CameraFrame, DARK_OPS_CORE_POS, DynamicInstance, HARBOR_VILLAGE_POS,
    HudSnapshot, LOOKOUT_SPIRE_POS, MAT_ASPHALT_ROAD, MAT_BASALT_CLIFF, MAT_CHARACTER_SKIN,
    MAT_COBBLESTONE, MAT_DARK_GUNMETAL, MAT_GRASS_MOSS, MAT_SAND, MAT_SPIDER_CHITIN,
    MAT_VEHICLE_PAINT, OLD_TOWN_POS, PlayMode, SDF_CAVE_POS, SEA_LEVEL_M, SURF_COVE_POS,
    TUNNEL_RING_RADIUS_M, TUNNEL_RING_Y_M, WATERFALL_LIP_POS, WeatherPreset,
};
use super::world_gen::IslandWorld;

const METER_HEALTH: MeterId = MeterId(0);
const METER_STAMINA: MeterId = MeterId(1);
const METER_OXYGEN: MeterId = MeterId(2);
const PLAYER_SIM_ID: StableSimId = StableSimId(1);

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Per-frame player control state fed into [`IslandGameplay::step`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InputState {
    pub forward: f32,
    pub right: f32,
    pub jump: bool,
    pub sprint: bool,
    pub crouch: bool,
    pub interact: bool,
    pub fire: bool,
    pub aim: bool,
    pub switch_mode: Option<PlayMode>,
    pub cycle_weather: bool,
    pub yaw_delta: f32,
    pub pitch_delta: f32,
}

/// Interactive role of a named SupraSurfer / Fernbank Island NPC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NpcRole {
    SurfCoach,
    GarageMechanic,
    HarborCaptain,
    WeatherLookout,
    VillageCampfire,
    DarkOpsBriefing,
}

/// Named diegetic NPC standing at a landmark with an interaction hook.
#[derive(Clone, Debug)]
pub struct NamedNpc {
    pub name: &'static str,
    pub role: NpcRole,
    pub position: Vec3,
    pub yaw: f32,
    pub shirt_tint: Vec4,
    pub prompt: &'static str,
    pub greeting: &'static str,
}

/// Ambient islander strolling or lounging along beaches and Old Town.
#[derive(Clone, Debug)]
struct AmbientNpc {
    anchor: Vec3,
    patrol_radius: f32,
    phase: f32,
    speed: f32,
    tint: Vec4,
}

/// Underwater hammerhead shark patrolling outside the submerged glass tunnel ring.
#[derive(Clone, Debug)]
struct SharkAgent {
    orbit_radius: f32,
    depth_y: f32,
    angle: f32,
    angular_speed: f32,
    scale: f32,
}

/// Tartarus procedural spider monster patrolling the subterranean SDF cavern.
#[derive(Clone, Debug)]
pub struct SpiderAgent {
    pub id: u32,
    pub home: Vec3,
    pub position: Vec3,
    pub yaw: f32,
    pub health: f32,
    pub alive: bool,
    pub patrol_phase: f32,
    pub attack_cooldown_s: f32,
}

/// Speedboat rigid-body state coupled to [`foreplay_physics::fluid_buoyancy`].
#[derive(Clone, Debug)]
struct BoatController {
    buoyancy_cfg: BuoyancyConfig,
    body: RigidBuoyancyState,
    yaw: f32,
    speed_mps: f32,
}

struct IslandFluidAdapter<'a> {
    world: &'a IslandWorld,
}

impl std::fmt::Debug for IslandFluidAdapter<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("IslandFluidAdapter")
    }
}

impl FluidSurfaceSampler for IslandFluidAdapter<'_> {
    fn sample_fluid(&self, world_pos: Vec3, time_secs: f32) -> PhysFluidSample {
        let s = self.world.sample_fluid(world_pos, time_secs);
        PhysFluidSample {
            surface_height: s.height,
            normal: s.normal,
            flow_velocity: s.flow_velocity,
            foam_density: s.foam_density,
            domain: FluidDomainKind::Ocean,
        }
    }
}

/// Full multi-mode gameplay, physics, NPC, wildlife, and combat simulation state.
pub struct IslandGameplay {
    mode: PlayMode,
    weather: WeatherPreset,
    sim_time_s: f32,
    tick_count: u64,

    // On-foot & FPS state
    player_pos: Vec3,
    player_vel: Vec3,
    player_yaw: f32,
    player_pitch: f32,
    player_grounded: bool,
    ground_normal: Vec3,

    // Survival vitals (Hyper/Fernbank foreplay-sim)
    vitals_schema: SurvivalSchema,
    vitals: SurvivalMeters,

    // Voyager FPS weapon controller
    weapon: VoyagerWeaponController,
    muzzle_flash_timer_s: f32,

    // Surfing (foreplay-physics::surf)
    wave_field: PerfectWaveField,
    surfboard: SurfboardController,

    // Driving (foreplay-physics::vehicle + xtricky_snow Gaussian causal ground field)
    vehicle: RaycastVehicle,
    base_vehicle_feel: VehicleFeelSpec,
    physics_world: PhysicsWorldState,
    causal_ground: SnowpackField,
    last_surface_material: u32,
    last_rut_compaction: f32,

    // Boating (foreplay-physics::fluid_buoyancy)
    boat: BoatController,

    // Wingsuit (foreplay-fps::wingsuit_aerial)
    wingsuit: WingsuitAerialController,

    // World actors & mission state
    named_npcs: Vec<NamedNpc>,
    ambient_npcs: Vec<AmbientNpc>,
    sharks: Vec<SharkAgent>,
    spiders: Vec<SpiderAgent>,
    power_restored: bool,
    spiders_cleared: u32,

    // Diegetic dialogue & edge latches
    active_npc_name: Option<String>,
    active_npc_line: Option<String>,
    dialogue_timer_s: f32,
    prev_interact: bool,
    prev_cycle_weather: bool,
    road_rain_clock_s: f32,
    wheel_support_ids: [Option<SupportId>; 4],
    prev_jump: bool,
}

impl std::fmt::Debug for IslandGameplay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IslandGameplay")
            .field("mode", &self.mode)
            .field("weather", &self.weather)
            .field("sim_time_s", &self.sim_time_s)
            .field("tick_count", &self.tick_count)
            .field("player_pos", &self.player_pos)
            .finish()
    }
}

impl IslandGameplay {
    /// Initialize all 6 gameplay physics rigs, SupraSurfer NPC cast, sharks, and cave spiders.
    #[must_use]
    pub fn new(world: &IslandWorld) -> Self {
        let start_xz = Vec2::new(HARBOR_VILLAGE_POS.x - 16.0, HARBOR_VILLAGE_POS.z - 6.0);
        let start_y = world.terrain_height(start_xz.x, start_xz.y);
        let player_pos = Vec3::new(start_xz.x, start_y, start_xz.y);

        // 1. Hyper/Fernbank Survival Vitals Schema
        let mut vitals_schema = SurvivalSchema::new();
        vitals_schema.register_meter(MeterDef {
            id: METER_HEALTH,
            min: 0.0,
            max: 100.0,
            initial: 100.0,
            rate_per_sec: 0.0,
            low_threshold: Some(25.0),
            high_threshold: None,
        });
        vitals_schema.register_meter(MeterDef {
            id: METER_STAMINA,
            min: 0.0,
            max: 100.0,
            initial: 100.0,
            rate_per_sec: 0.0,
            low_threshold: Some(15.0),
            high_threshold: None,
        });
        vitals_schema.register_meter(MeterDef {
            id: METER_OXYGEN,
            min: 0.0,
            max: 100.0,
            initial: 100.0,
            rate_per_sec: 0.0,
            low_threshold: Some(20.0),
            high_threshold: None,
        });
        let vitals = SurvivalMeters::from_schema(&vitals_schema);

        // 2. Voyager Tactical Carbine
        let weapon = VoyagerWeaponController::new(VoyagerWeaponArchetype::Carbine, 180);

        // 3. Surf Cove Barrel Wave Field + Surfboard Controller
        let surf_center = Vec2::new(SURF_COVE_POS.x, SURF_COVE_POS.z);
        let peel_axis = Vec2::new(0.78, -0.62).normalize();
        let wave_field = PerfectWaveField::new(surf_center, peel_axis, SurfFeelConfig::default());
        let surf_spawn = surf_center + peel_axis * 4.0;
        let surf_yaw = peel_axis.x.atan2(peel_axis.y);
        let surfboard = SurfboardController::new(&wave_field, surf_spawn, surf_yaw);

        // 4. Raycast Sports Car + Causal Ground Deformation Field
        let car_xz = Vec2::new(HARBOR_VILLAGE_POS.x - 14.0, HARBOR_VILLAGE_POS.z + 10.0);
        let car_y = world.terrain_height(car_xz.x, car_xz.y) + 0.85;
        let base_vehicle_feel = VehicleFeelSpec {
            engine_force: 16_500.0,
            brake_force: 22_000.0,
            lateral_grip: 1.48,
            max_speed: 44.0,
            ..VehicleFeelSpec::default()
        };
        let vehicle = RaycastVehicle::new(Vec3::new(car_xz.x, car_y, car_xz.y), base_vehicle_feel);
        let causal_ground = SnowpackField::new(96, 96, 5.0, 0.32);

        // 5. Buoyant Speedboat moored off Harbor Pier
        let boat_pos = Vec3::new(
            HARBOR_VILLAGE_POS.x + 22.0,
            SEA_LEVEL_M,
            HARBOR_VILLAGE_POS.z - 26.0,
        );
        let boat = BoatController::new(boat_pos, -2.3);

        // 6. Wingsuit Controller ready at Lookout Spire
        let wingsuit = WingsuitAerialController::new(WingsuitAerialConfig::default());

        // 7. Named SupraSurfer Beach NPC Cast (6 named landmarks)
        let named_npcs = build_named_npcs(world);
        let ambient_npcs = build_ambient_npcs(world);
        let sharks = build_shark_school();
        let spiders = build_cave_spiders();

        Self {
            mode: PlayMode::OnFoot3P,
            weather: WeatherPreset::CoastalSun,
            sim_time_s: 0.0,
            tick_count: 0,
            player_pos,
            player_vel: Vec3::ZERO,
            player_yaw: -2.4,
            player_pitch: -0.06,
            player_grounded: true,
            ground_normal: world.terrain_normal(start_xz.x, start_xz.y),
            vitals_schema,
            vitals,
            weapon,
            muzzle_flash_timer_s: 0.0,
            wave_field,
            surfboard,
            vehicle,
            base_vehicle_feel,
            physics_world: PhysicsWorldState::new(),
            causal_ground,
            last_surface_material: world.surface_material(start_xz.x, start_xz.y),
            last_rut_compaction: 0.08,
            boat,
            wingsuit,
            named_npcs,
            ambient_npcs,
            sharks,
            spiders,
            power_restored: false,
            spiders_cleared: 0,
            active_npc_name: None,
            active_npc_line: None,
            dialogue_timer_s: 0.0,
            prev_interact: false,
            prev_cycle_weather: false,
            road_rain_clock_s: 0.0,
            wheel_support_ids: [None; 4],
            prev_jump: false,
        }
    }

    #[must_use]
    pub fn mode(&self) -> PlayMode {
        self.mode
    }

    #[must_use]
    pub fn weather(&self) -> WeatherPreset {
        self.weather
    }

    #[must_use]
    pub fn player_position(&self) -> Vec3 {
        self.player_pos
    }

    #[must_use]
    pub fn power_restored(&self) -> bool {
        self.power_restored
    }

    #[must_use]
    pub fn spiders_cleared(&self) -> u32 {
        self.spiders_cleared
    }

    #[must_use]
    pub fn named_npcs(&self) -> &[NamedNpc] {
        &self.named_npcs
    }

    #[must_use]
    pub fn spiders(&self) -> &[SpiderAgent] {
        &self.spiders
    }

    #[must_use]
    pub fn last_rut_compaction(&self) -> f32 {
        self.last_rut_compaction
    }

    /// Cycle weather between Coastal Sun -> Golden Hour -> Tropical Storm.
    pub fn cycle_weather(&mut self) {
        self.weather = self.weather.next();
    }

    /// Expose live barrel wave mesh vertices `(position, normal, foam, uv)` for the renderer.
    #[must_use]
    pub fn barrel_wave_mesh_points(
        &self,
        u_segs: usize,
        v_segs: usize,
    ) -> Vec<([f32; 3], [f32; 3], f32, [f32; 2])> {
        self.wave_field
            .build_barrel_mesh_points(self.sim_time_s, u_segs, v_segs)
    }

    /// Convenience list of world-space barrel wave surface positions.
    #[must_use]
    pub fn barrel_wave_points(&self) -> Vec<Vec3> {
        self.barrel_wave_mesh_points(24, 14)
            .into_iter()
            .map(|(p, _, _, _)| Vec3::from_array(p))
            .collect()
    }

    /// Seamlessly hot-swap to any of the 6 gameplay modes, positioning the active rig cleanly.
    pub fn switch_mode(&mut self, target: PlayMode, world: &IslandWorld) {
        if target == self.mode {
            return;
        }
        self.mode = target;
        match target {
            PlayMode::OnFoot3P | PlayMode::VoyagerFPS1P => {
                let floor_y = self.ground_floor_height(self.player_pos, world);
                self.player_pos.y = self.player_pos.y.max(floor_y);
                self.player_vel = Vec3::ZERO;
                self.player_grounded = true;
            }
            PlayMode::Surfing => {
                let peel = Vec2::new(0.78, -0.62).normalize();
                let curl_xz = self.wave_field.curl_world_xz(self.sim_time_s);
                let spawn_xz = curl_xz + peel * 3.5;
                let yaw = peel.x.atan2(peel.y);
                self.surfboard = SurfboardController::new(&self.wave_field, spawn_xz, yaw);
                self.surfboard.velocity = Vec3::new(peel.x * 8.5, 0.0, peel.y * 8.5);
                self.player_pos = self.surfboard.position;
                self.player_yaw = yaw;
                self.player_pitch = -0.10;
            }
            PlayMode::Driving => {
                let dist_to_car = self.player_pos.distance(self.vehicle.position);
                if dist_to_car > 28.0 {
                    // Place car near player if they hot-swapped far from harbor garage.
                    let y = world
                        .river_bridge_support_below(self.player_pos + Vec3::Y * 0.1)
                        .map_or_else(
                            || world.terrain_height(self.player_pos.x, self.player_pos.z),
                            |deck| deck.height_m,
                        )
                        + 0.85;
                    self.vehicle.position = Vec3::new(self.player_pos.x, y, self.player_pos.z);
                    self.vehicle.rotation = Quat::from_rotation_y(self.player_yaw);
                    self.vehicle.linear_velocity = Vec3::ZERO;
                    self.vehicle.angular_velocity = Vec3::ZERO;
                }
                self.player_pos = self.vehicle.position;
            }
            PlayMode::Boating => {
                let dist_to_boat = self.player_pos.distance(self.boat.body.position);
                if dist_to_boat > 45.0 {
                    let bx = HARBOR_VILLAGE_POS.x + 22.0;
                    let bz = HARBOR_VILLAGE_POS.z - 26.0;
                    let wy = world
                        .sample_fluid(Vec3::new(bx, 0.0, bz), self.sim_time_s)
                        .height;
                    self.boat = BoatController::new(Vec3::new(bx, wy, bz), -2.3);
                }
                self.player_pos = self.boat.body.position;
                self.player_yaw = self.boat.yaw;
            }
            PlayMode::Wingsuit => {
                let ground_y = world.terrain_height(self.player_pos.x, self.player_pos.z);
                let launch_pos = if self.player_pos.y - ground_y < 14.0 {
                    // Launch off Lookout Spire lip if currently low on the ground.
                    LOOKOUT_SPIRE_POS + Vec3::new(-4.0, 6.0, -8.0)
                } else {
                    self.player_pos + Vec3::new(0.0, 2.0, 0.0)
                };
                let launch_yaw = if self.player_pos.y - ground_y < 14.0 {
                    -2.45
                } else {
                    self.player_yaw
                };
                let fwd = Vec3::new(launch_yaw.sin(), -0.18, launch_yaw.cos()).normalize();
                self.wingsuit = WingsuitAerialController::airborne(
                    WingsuitAerialConfig::default(),
                    AerialMode::Wingsuit,
                    launch_pos,
                    fwd * 24.0,
                    launch_yaw,
                    -0.16,
                );
                self.player_pos = launch_pos;
                self.player_yaw = launch_yaw;
                self.player_pitch = -0.14;
            }
        }
    }

    /// Advance the entire island simulation by `dt` seconds.
    pub fn step(&mut self, dt: f32, input: InputState, world: &IslandWorld) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.clamp(1.0 / 240.0, 0.05);
        self.sim_time_s += dt;
        self.tick_count = self.tick_count.wrapping_add(1);
        self.muzzle_flash_timer_s = (self.muzzle_flash_timer_s - dt).max(0.0);

        if self.dialogue_timer_s > 0.0 {
            self.dialogue_timer_s = (self.dialogue_timer_s - dt).max(0.0);
            if self.dialogue_timer_s <= 0.0 {
                self.active_npc_name = None;
                self.active_npc_line = None;
            }
        }

        // Camera look deltas
        if input.yaw_delta.is_finite() {
            self.player_yaw = wrap_angle(self.player_yaw + input.yaw_delta);
        }
        if input.pitch_delta.is_finite() {
            self.player_pitch = (self.player_pitch + input.pitch_delta).clamp(-1.25, 1.20);
        }

        // Edge-triggered weather cycle
        if input.cycle_weather && !self.prev_cycle_weather {
            self.cycle_weather();
        }
        self.prev_cycle_weather = input.cycle_weather;
        if let Some(road) = &world.paved {
            self.road_rain_clock_s += dt;
            if self.road_rain_clock_s >= 0.25 {
                self.road_rain_clock_s -= 0.25;
                let rate = if self.weather == WeatherPreset::TropicalStorm {
                    0.00004
                } else {
                    0.0
                };
                if let Err(error) = road.advance_drain(0.25, rate) {
                    eprintln!("Fernbank road drainage: {error}");
                }
            }
        }

        // Direct hot-swap request
        if let Some(next_mode) = input.switch_mode {
            self.switch_mode(next_mode, world);
        }

        // Edge-triggered diegetic NPC / bunker power core interaction
        let interact_pressed = input.interact && !self.prev_interact;
        self.prev_interact = input.interact;
        if interact_pressed {
            self.handle_interaction(world);
        }

        // Mode-specific physics update
        match self.mode {
            PlayMode::OnFoot3P | PlayMode::VoyagerFPS1P => self.step_on_foot(dt, input, world),
            PlayMode::Surfing => self.step_surfing(dt, input),
            PlayMode::Driving => self.step_driving(dt, input, world),
            PlayMode::Boating => self.step_boating(dt, input, world),
            PlayMode::Wingsuit => self.step_wingsuit(dt, input, world),
        }

        // Voyager weapon controller & cave spider hitscan (active in OnFoot3P / VoyagerFPS1P)
        self.step_combat(dt, input);

        // Update wildlife & cave spiders
        self.step_sharks(dt);
        self.step_spiders(dt);

        // Update survival vitals (stamina, oxygen, health)
        self.step_vitals(dt, input, world);

        self.prev_jump = input.jump;
    }

    fn ground_floor_height(&self, pos: Vec3, world: &IslandWorld) -> f32 {
        if world.is_inside_dry_tunnel(pos) {
            let radial = Vec2::new(pos.x, pos.z).length();
            if (radial - TUNNEL_RING_RADIUS_M).abs() <= 14.0 {
                return TUNNEL_RING_Y_M - 3.2;
            }
            // Interpolate along south tunnel spur spline.
            let spur = world.tunnel_spur_spline();
            if !spur.is_empty() {
                let mut best_y = TUNNEL_RING_Y_M - 3.2;
                let mut best_d = f32::INFINITY;
                for &pt in spur {
                    let d = Vec2::new(pos.x - pt.x, pos.z - pt.z).length();
                    if d < best_d {
                        best_d = d;
                        best_y = pt.y - 2.2;
                    }
                }
                return best_y;
            }
            return TUNNEL_RING_Y_M - 3.2;
        }
        if world.is_inside_bunker(pos) {
            return if pos.x < -10.0 {
                SDF_CAVE_POS.y
            } else {
                BUNKER_DOOR_POS.y
            };
        }
        if let Some(hit) = world
            .paved
            .as_ref()
            .and_then(|road| road.raycast(pos + Vec3::Y * 0.25, pos - Vec3::Y * 3.0))
        {
            return hit.point.y;
        }
        world
            .river_bridge_support_below(pos + Vec3::Y * 0.15)
            .map_or_else(|| world.terrain_height(pos.x, pos.z), |deck| deck.height_m)
    }

    fn step_on_foot(&mut self, dt: f32, input: InputState, world: &IslandWorld) {
        let fwd_in = input.forward.clamp(-1.0, 1.0);
        let right_in = input.right.clamp(-1.0, 1.0);

        let forward = Vec3::new(self.player_yaw.sin(), 0.0, self.player_yaw.cos());
        let right = Vec3::new(self.player_yaw.cos(), 0.0, -self.player_yaw.sin());
        let wish_dir = (forward * fwd_in + right * right_in).normalize_or_zero();

        let stamina = self.vitals.get(METER_STAMINA).unwrap_or(100.0) as f32;
        let can_sprint = input.sprint && !input.crouch && stamina > 5.0;
        let max_speed = if input.crouch {
            2.8
        } else if can_sprint {
            9.8
        } else {
            5.6
        };

        let target_vx = wish_dir.x * max_speed;
        let target_vz = wish_dir.z * max_speed;
        let accel = if self.player_grounded { 14.0 } else { 4.2 };
        let blend = (accel * dt).clamp(0.0, 1.0);
        self.player_vel.x += (target_vx - self.player_vel.x) * blend;
        self.player_vel.z += (target_vz - self.player_vel.z) * blend;

        if self.player_grounded && input.jump && !self.prev_jump {
            self.player_vel.y = 7.4;
            self.player_grounded = false;
        }

        // Gravity & fluid swimming buoyancy
        let fluid = world.sample_fluid(self.player_pos, self.sim_time_s);
        let swimming =
            !fluid.in_dry_tunnel && fluid.depth > 1.35 && self.player_pos.y < fluid.height - 0.6;
        if swimming {
            let buoy = (fluid.height - 0.85 - self.player_pos.y) * 10.0;
            self.player_vel.y += buoy * dt;
            self.player_vel.y *= (1.0 - 4.5 * dt).clamp(0.0, 1.0);
            if input.jump {
                self.player_vel.y = 3.2;
            }
        } else {
            self.player_vel.y -= 21.0 * dt;
        }

        self.player_pos += self.player_vel * dt;

        // Keep within outer ocean ring
        let radial = Vec2::new(self.player_pos.x, self.player_pos.z).length();
        if radial > 380.0 {
            let scale = 380.0 / radial;
            self.player_pos.x *= scale;
            self.player_pos.z *= scale;
        }

        let floor_y = self.ground_floor_height(self.player_pos, world);
        if self.player_pos.y <= floor_y {
            self.player_pos.y = floor_y;
            if self.player_vel.y < 0.0 {
                self.player_vel.y = 0.0;
            }
            self.player_grounded = true;
        } else if !swimming {
            self.player_grounded = false;
        }

        self.ground_normal = if world.is_inside_dry_tunnel(self.player_pos)
            || world.is_inside_bunker(self.player_pos)
        {
            Vec3::Y
        } else {
            world.terrain_normal(self.player_pos.x, self.player_pos.z)
        };
        self.last_surface_material = world.surface_material(self.player_pos.x, self.player_pos.z);
    }

    fn step_surfing(&mut self, dt: f32, input: InputState) {
        let surf_input = SurfInput {
            throttle: input.forward.clamp(-1.0, 1.0),
            steer: -input.right.clamp(-1.0, 1.0),
            pump_crouch: input.crouch,
            jump_pressed: input.jump && !self.prev_jump,
            grab_trick: input.fire || input.aim,
            trim_lean: input.right.clamp(-1.0, 1.0),
        };
        let _out = self.surfboard.step(&self.wave_field, surf_input, dt);
        self.player_pos = self.surfboard.position;
        self.player_vel = self.surfboard.velocity;
        self.player_yaw = self.surfboard.yaw;
        self.last_surface_material = MAT_SAND;
    }

    fn step_driving(&mut self, dt: f32, input: InputState, world: &IslandWorld) {
        // 1. Sample surface material & causal ground compaction under chassis
        let pos = self.vehicle.position;
        let mat = world.surface_material(pos.x, pos.z);
        self.last_surface_material = mat;
        let ford = world.alpine_ford();
        let ford_water =
            ford.and_then(|ford| ford.water_at(world, Vec2::new(pos.x, pos.z), self.sim_time_s));
        let wading = ford_water.map_or(0.0, |water| (water.sample.depth / 0.60).clamp(0.0, 1.0));

        // Carve persistent wheel ruts on deformable off-road surfaces via xtricky_snow::SnowpackField
        let speed = self.vehicle.linear_velocity.length();
        if speed > 0.6 && mat != MAT_ASPHALT_ROAD && mat != MAT_COBBLESTONE {
            let pressure = (0.45 + 0.03 * speed).clamp(0.4, 1.6);
            let _ = self.causal_ground.carve_trench(
                pos.x,
                pos.z,
                1.9,
                pressure,
                self.vehicle.linear_velocity,
            );
        }
        let ground_sample = self.causal_ground.sample_snow(pos.x, pos.z);
        self.last_rut_compaction = ground_sample.compaction;

        // 2. Modulate vehicle Pacejka grip & rolling resistance causally from surface + rut compaction
        let (grip_mult, drag_mult, roll_mult) = match mat {
            MAT_ASPHALT_ROAD => (1.15, 0.95, 0.85),
            MAT_COBBLESTONE => (1.02, 1.0, 1.05),
            MAT_SAND => (0.68 + 0.18 * ground_sample.compaction, 1.25, 2.35),
            MAT_GRASS_MOSS => (0.82 + 0.12 * ground_sample.compaction, 1.08, 1.45),
            MAT_BASALT_CLIFF => (0.90, 1.05, 1.20),
            _ => (0.85, 1.0, 1.30),
        };
        let film = world
            .paved
            .as_ref()
            .map_or(0.0, |road| road.water_depth(pos.xz()));
        let wet_grip = 1.0 - (film / 0.012).clamp(0.0, 1.0) * 0.22;
        self.vehicle.feel.lateral_grip =
            self.base_vehicle_feel.lateral_grip * grip_mult * (1.0 - wading * 0.22) * wet_grip;
        self.vehicle.feel.drag_coefficient =
            self.base_vehicle_feel.drag_coefficient * drag_mult * (1.0 + wading * 1.5);
        self.vehicle.feel.rolling_resistance =
            self.base_vehicle_feel.rolling_resistance * roll_mult;

        // 3. Step against the separate bridge deck and underlying terrain.
        let veh_input = VehicleInput {
            throttle: input.forward.clamp(-1.0, 1.0),
            brake: if input.crouch { 1.0 } else { 0.0 },
            steer: -input.right.clamp(-1.0, 1.0),
            handbrake: input.jump,
        };

        self.wheel_support_ids.fill(None);
        let mut wheel = 0;
        self.vehicle
            .step_with_ground_cast(dt, veh_input, &self.physics_world, |a, b, _mask| {
                let support_id = &mut self.wheel_support_ids[wheel];
                wheel += 1;
                let seg = b - a;
                let ray_len = seg.length().max(1e-4);
                if let Some(hit) = world.paved.as_ref().and_then(|road| road.raycast(a, b)) {
                    *support_id = Some(hit.id);
                    return Some(RayHit3D {
                        body_id: None,
                        point: hit.point,
                        normal: hit.normal,
                        distance: hit.fraction * ray_len,
                    });
                }
                let ford_bed = ford.and_then(|f| f.support_below(a + Vec3::Y * 0.6));
                let ground_y =
                    ford_bed.map_or_else(|| world.terrain_height(a.x, a.z), |f| f.height_m);
                if world.paved.is_none()
                    && let Some((fraction, deck)) = world.raycast_river_bridge(a, b)
                    && deck.height_m >= ground_y
                {
                    *support_id = Some(SupportId::BridgeDeck);
                    return Some(RayHit3D {
                        body_id: None,
                        point: a + seg * fraction,
                        normal: deck.normal,
                        distance: fraction * ray_len,
                    });
                }
                if a.y >= ground_y - 0.6 && b.y <= ground_y + 0.05 {
                    if ford_bed.is_some() {
                        *support_id = Some(SupportId::AlpineBed);
                    }
                    let dist = (a.y - ground_y).clamp(0.0, ray_len);
                    Some(RayHit3D {
                        body_id: None,
                        point: Vec3::new(a.x, ground_y, a.z),
                        normal: ford_bed
                            .map_or_else(|| world.terrain_normal(a.x, a.z), |f| f.normal),
                        distance: dist,
                    })
                } else {
                    None
                }
            });

        if let Some(water) = ford_water
            && wading > 0.0
        {
            let current = Vec3::new(water.sample.flow.x, 0.0, water.sample.flow.y);
            let horizontal = self.vehicle.linear_velocity.with_y(0.0);
            self.vehicle.linear_velocity += (current - horizontal) * (wading * 0.40 * dt).min(1.0);
        }

        // Prevent chassis from dipping beneath terrain or deep ocean floor
        let pos = self.vehicle.position;
        let paved_floor = world
            .paved
            .as_ref()
            .and_then(|road| road.raycast(pos + Vec3::Y * 0.5, pos - Vec3::Y * 3.0));
        let floor_y = paved_floor.map(|hit| hit.point.y).unwrap_or_else(|| {
            world
                .river_bridge_support_below(pos + Vec3::Y * 0.05)
                .or_else(|| ford.and_then(|f| f.support_below(pos + Vec3::Y * 0.6)))
                .map_or_else(
                    || world.terrain_height(pos.x, pos.z),
                    |support| support.height_m,
                )
        }) + 0.45;
        if self.vehicle.position.y < floor_y {
            self.vehicle.position.y = floor_y;
            if self.vehicle.linear_velocity.y < 0.0 {
                self.vehicle.linear_velocity.y = 0.0;
            }
        }

        self.player_pos = self.vehicle.position;
        self.player_vel = self.vehicle.linear_velocity;
        let fwd = self.vehicle.forward();
        self.player_yaw = fwd.x.atan2(fwd.z);
    }

    pub(super) fn start_paved_drive(&mut self, world: &IslandWorld, position: Vec3, tangent: Vec2) {
        self.switch_mode(PlayMode::Driving, world);
        let heading = Vec3::new(tangent.x, 0.0, tangent.y);
        self.vehicle.position = position + Vec3::Y * 0.78;
        self.vehicle.rotation = Quat::from_rotation_arc(Vec3::NEG_Z, heading);
        self.vehicle.linear_velocity = Vec3::ZERO;
        self.vehicle.angular_velocity = Vec3::ZERO;
        self.player_pos = self.vehicle.position;
        self.player_yaw = heading.x.atan2(heading.z);
    }

    pub(super) fn paved_drive_pose(&self) -> (Vec3, Vec3, f32) {
        (
            self.vehicle.position,
            self.vehicle.forward(),
            self.vehicle.linear_velocity.length(),
        )
    }

    pub(super) fn paved_wheel_contacts(
        &self,
    ) -> impl Iterator<Item = (usize, Vec3, f32, Option<SupportId>)> + '_ {
        self.vehicle
            .wheel_states
            .iter()
            .enumerate()
            .filter(|(_, wheel)| wheel.grounded)
            .map(|(index, wheel)| {
                (
                    index,
                    wheel.contact_point,
                    wheel.suspension_force,
                    self.wheel_support_ids[index],
                )
            })
    }

    pub(super) fn start_alpine_ford_drive(&mut self, world: &IslandWorld) -> Option<()> {
        let ford = world.alpine_ford()?;
        self.switch_mode(PlayMode::Driving, world);
        let heading = (ford.to - ford.from).with_y(0.0).normalize();
        self.vehicle.position = ford.from + Vec3::Y * 0.78;
        self.vehicle.rotation = Quat::from_rotation_arc(Vec3::NEG_Z, heading);
        self.vehicle.linear_velocity = Vec3::ZERO;
        self.vehicle.angular_velocity = Vec3::ZERO;
        self.player_pos = self.vehicle.position;
        self.player_yaw = heading.x.atan2(heading.z);
        Some(())
    }

    pub(super) fn driving_position(&self) -> Vec3 {
        self.vehicle.position
    }

    fn step_boating(&mut self, dt: f32, input: InputState, world: &IslandWorld) {
        let adapter = IslandFluidAdapter { world };
        let _outcome = step_pontoon_buoyancy(
            &self.boat.buoyancy_cfg,
            &mut self.boat.body,
            &adapter,
            self.sim_time_s,
            dt,
        );

        let throttle = input.forward.clamp(-0.6, 1.0);
        let steer = input.right.clamp(-1.0, 1.0);

        // Rudder yaw & twin-propeller forward thrust
        let turn_authority = 0.95 + 0.55 * (self.boat.speed_mps / 14.0).clamp(0.0, 1.0);
        self.boat.yaw = wrap_angle(self.boat.yaw - steer * turn_authority * dt);

        let forward = Vec3::new(self.boat.yaw.sin(), 0.0, self.boat.yaw.cos());
        let thrust_accel = throttle * 16.5;
        self.boat.body.linear_velocity += forward * (thrust_accel * dt);

        // Hydrodynamic keel damping so the boat tracks cleanly through turns
        let v_fwd = self.boat.body.linear_velocity.dot(forward);
        let right = Vec3::new(forward.z, 0.0, -forward.x);
        let v_lat = self.boat.body.linear_velocity.dot(right);
        let damped_lat = v_lat * (-3.8 * dt).exp();
        let damped_fwd = v_fwd.clamp(-8.0, 24.0) * (-0.45 * dt).exp();
        self.boat.body.linear_velocity.x = forward.x * damped_fwd + right.x * damped_lat;
        self.boat.body.linear_velocity.z = forward.z * damped_fwd + right.z * damped_lat;

        // Keep boat above seabed & within outer ocean radius
        let bed_y = world.terrain_height(self.boat.body.position.x, self.boat.body.position.z);
        let fluid = world.sample_fluid(self.boat.body.position, self.sim_time_s);
        let min_y = (bed_y + 0.35).min(fluid.height + 0.15);
        if self.boat.body.position.y < min_y {
            self.boat.body.position.y = min_y;
            self.boat.body.linear_velocity.y = self.boat.body.linear_velocity.y.max(0.0);
        }

        // Blend boat pitch/roll toward wave surface normal for crisp visual wake ride
        let pitch = (-fluid.normal.dot(forward)).clamp(-0.35, 0.35);
        let roll = (fluid.normal.dot(right) - steer * 0.18).clamp(-0.40, 0.40);
        let target_rot =
            Quat::from_euler(bevy_math::EulerRot::YXZ, self.boat.yaw + PI, pitch, roll);
        self.boat.body.rotation = self
            .boat
            .body
            .rotation
            .slerp(target_rot, (6.0 * dt).clamp(0.0, 1.0));
        self.boat.speed_mps = Vec2::new(
            self.boat.body.linear_velocity.x,
            self.boat.body.linear_velocity.z,
        )
        .length();

        self.player_pos = self.boat.body.position;
        self.player_vel = self.boat.body.linear_velocity;
        self.player_yaw = self.boat.yaw;
    }

    fn step_wingsuit(&mut self, dt: f32, input: InputState, world: &IslandWorld) {
        let ground_y = world
            .terrain_height(self.wingsuit.position.x, self.wingsuit.position.z)
            .max(SEA_LEVEL_M);
        let aerial_in = AerialInput {
            pitch_input: -input.forward.clamp(-1.0, 1.0),
            roll_input: input.right.clamp(-1.0, 1.0),
            yaw_input: 0.0,
            deploy_wingsuit: self.wingsuit.mode != AerialMode::Wingsuit,
            deploy_parachute: input.crouch,
            flare_held: input.jump,
            grapple_fire_anchor: None,
            grapple_release: false,
            weapon_aim_held: input.aim,
            weapon_fire_pressed: input.fire,
            ground_height_m: ground_y,
        };
        let out = self.wingsuit.tick(dt, aerial_in);
        self.player_pos = self.wingsuit.position;
        self.player_vel = self.wingsuit.velocity;
        self.player_yaw = self.wingsuit.yaw_rad;
        self.player_pitch = self.wingsuit.pitch_rad;

        if out.touched_down {
            self.mode = PlayMode::OnFoot3P;
            self.player_grounded = true;
            self.player_vel = Vec3::ZERO;
        }
    }

    fn step_combat(&mut self, dt: f32, input: InputState) {
        let in_foot_mode = matches!(self.mode, PlayMode::OnFoot3P | PlayMode::VoyagerFPS1P);
        let auto_reload = self.weapon.total_loaded_rounds() == 0 && !self.weapon.is_reloading();
        let w_input = VoyagerWeaponInput {
            trigger_held: in_foot_mode && input.fire,
            ads_held: in_foot_mode && input.aim,
            reload_pressed: in_foot_mode && auto_reload,
            cycle_fire_mode_pressed: false,
            stance_modifiers: VoyagerStanceModifiers::default(),
        };
        let events = self.weapon.tick(dt, w_input);
        for ev in events {
            if matches!(ev, VoyagerWeaponEvent::Fired { .. }) {
                self.muzzle_flash_timer_s = 0.06;
                self.fire_hitscan_at_spiders();
            }
        }
    }

    fn fire_hitscan_at_spiders(&mut self) {
        let eye = self.player_pos + Vec3::new(0.0, 1.62, 0.0);
        let (sy, cy) = self.player_yaw.sin_cos();
        let (sp, cp) = self.player_pitch.sin_cos();
        let ray_dir = Vec3::new(sy * cp, sp, cy * cp).normalize_or_zero();

        let mut best_idx: Option<usize> = None;
        let mut best_t = 48.0_f32;
        for (idx, spider) in self.spiders.iter().enumerate() {
            if !spider.alive {
                continue;
            }
            let center = spider.position + Vec3::new(0.0, 0.9, 0.0);
            let oc = center - eye;
            let proj = oc.dot(ray_dir);
            if proj < 0.0 || proj > best_t {
                continue;
            }
            let closest = eye + ray_dir * proj;
            if closest.distance(center) <= 1.65 {
                best_t = proj;
                best_idx = Some(idx);
            }
        }

        if let Some(idx) = best_idx {
            let dmg = self.weapon.spec.base_damage;
            let spider = &mut self.spiders[idx];
            spider.health = (spider.health - dmg).max(0.0);
            if spider.health <= 0.0 && spider.alive {
                spider.alive = false;
                self.spiders_cleared = self.spiders_cleared.saturating_add(1);
                self.show_dialogue(
                    "Dr. Vance (Comms)",
                    &format!(
                        "Tartarus arachnid neutralized ({}/{} cleared).",
                        self.spiders_cleared,
                        self.spiders.len()
                    ),
                );
            }
        }
    }

    fn step_sharks(&mut self, dt: f32) {
        for shark in &mut self.sharks {
            shark.angle = wrap_angle(shark.angle + shark.angular_speed * dt);
        }
    }

    fn step_spiders(&mut self, dt: f32) {
        let mut damage_taken = 0.0_f64;
        for spider in &mut self.spiders {
            if !spider.alive {
                continue;
            }
            spider.patrol_phase += dt * 0.85;
            spider.attack_cooldown_s = (spider.attack_cooldown_s - dt).max(0.0);

            let to_player = self.player_pos - spider.position;
            let dist = to_player.length();
            if dist < 18.0 && matches!(self.mode, PlayMode::OnFoot3P | PlayMode::VoyagerFPS1P) {
                let dir = Vec3::new(to_player.x, 0.0, to_player.z).normalize_or_zero();
                spider.yaw = dir.x.atan2(dir.z);
                if dist > 2.4 {
                    spider.position += dir * (3.4 * dt);
                } else if spider.attack_cooldown_s <= 0.0 {
                    damage_taken += 12.0;
                    spider.attack_cooldown_s = 1.4;
                }
            } else {
                // Orbit around cave patrol home
                let target = spider.home
                    + Vec3::new(
                        spider.patrol_phase.cos() * 4.5,
                        0.0,
                        spider.patrol_phase.sin() * 4.5,
                    );
                let delta = target - spider.position;
                let dir = Vec3::new(delta.x, 0.0, delta.z).normalize_or_zero();
                spider.position += dir * (2.2 * dt);
                if dir.length_squared() > 1e-4 {
                    spider.yaw = dir.x.atan2(dir.z);
                }
            }
        }

        if damage_taken > 0.0 {
            let mut outcomes = SimEventQueue::<SimOutcome>::new();
            let _ = self.vitals.apply_delta(
                PLAYER_SIM_ID,
                METER_HEALTH,
                -damage_taken,
                &self.vitals_schema,
                &mut outcomes,
            );
        }
    }

    fn step_vitals(&mut self, dt: f32, input: InputState, world: &IslandWorld) {
        let mut outcomes = SimEventQueue::<SimOutcome>::new();

        // Stamina drain when sprinting on foot; regen otherwise
        let sprinting = matches!(self.mode, PlayMode::OnFoot3P | PlayMode::VoyagerFPS1P)
            && input.sprint
            && (input.forward.abs() > 0.1 || input.right.abs() > 0.1);
        let stamina_delta = if sprinting {
            -18.0 * f64::from(dt)
        } else {
            14.0 * f64::from(dt)
        };
        let _ = self.vitals.apply_delta(
            PLAYER_SIM_ID,
            METER_STAMINA,
            stamina_delta,
            &self.vitals_schema,
            &mut outcomes,
        );

        // Oxygen drains only when submerged outside dry glass tunnel & bunker
        let fluid = world.sample_fluid(self.player_pos + Vec3::new(0.0, 1.5, 0.0), self.sim_time_s);
        let underwater = !fluid.in_dry_tunnel && self.player_pos.y + 1.5 < fluid.height;
        let oxy_delta = if underwater {
            -12.0 * f64::from(dt)
        } else {
            25.0 * f64::from(dt)
        };
        let _ = self.vitals.apply_delta(
            PLAYER_SIM_ID,
            METER_OXYGEN,
            oxy_delta,
            &self.vitals_schema,
            &mut outcomes,
        );
    }

    fn handle_interaction(&mut self, world: &IslandWorld) {
        // 1. Check Dark-Ops Power Core console
        if !self.power_restored && self.player_pos.distance(DARK_OPS_CORE_POS) < 7.0 {
            self.power_restored = true;
            self.show_dialogue(
                "Dr. Vance (Comms)",
                "Main generator online! Underwater glass tunnel floodlights restored.",
            );
            return;
        }

        // 2. Check nearest named SupraSurfer / Fernbank NPC within 7.5 m
        let Some(npc_idx) = self.nearest_npc_index(7.5) else {
            return;
        };
        let npc = self.named_npcs[npc_idx].clone();
        match npc.role {
            NpcRole::SurfCoach => {
                self.show_dialogue(npc.name, npc.greeting);
                self.switch_mode(PlayMode::Surfing, world);
            }
            NpcRole::GarageMechanic => {
                self.show_dialogue(npc.name, npc.greeting);
                self.switch_mode(PlayMode::Driving, world);
            }
            NpcRole::HarborCaptain => {
                self.show_dialogue(npc.name, npc.greeting);
                self.switch_mode(PlayMode::Boating, world);
            }
            NpcRole::WeatherLookout => {
                if self.mode == PlayMode::OnFoot3P {
                    self.cycle_weather();
                    self.show_dialogue(npc.name, npc.greeting);
                    self.switch_mode(PlayMode::Wingsuit, world);
                } else {
                    self.cycle_weather();
                    self.show_dialogue(npc.name, npc.greeting);
                }
            }
            NpcRole::VillageCampfire => {
                let mut outcomes = SimEventQueue::<SimOutcome>::new();
                let _ = self.vitals.apply_delta(
                    PLAYER_SIM_ID,
                    METER_HEALTH,
                    100.0,
                    &self.vitals_schema,
                    &mut outcomes,
                );
                let _ = self.vitals.apply_delta(
                    PLAYER_SIM_ID,
                    METER_STAMINA,
                    100.0,
                    &self.vitals_schema,
                    &mut outcomes,
                );
                self.weapon.reserve_ammo = self.weapon.reserve_ammo.max(180);
                self.show_dialogue(npc.name, npc.greeting);
            }
            NpcRole::DarkOpsBriefing => {
                let status = if self.power_restored {
                    format!(
                        "Power is back online! Cave arachnids cleared: {}/{}.",
                        self.spiders_cleared,
                        self.spiders.len()
                    )
                } else {
                    npc.greeting.to_owned()
                };
                self.show_dialogue(npc.name, &status);
                self.switch_mode(PlayMode::VoyagerFPS1P, world);
            }
        }
    }

    fn nearest_npc_index(&self, max_dist: f32) -> Option<usize> {
        let mut best = None;
        let mut best_d = max_dist;
        for (i, npc) in self.named_npcs.iter().enumerate() {
            let d = self.player_pos.distance(npc.position);
            if d < best_d {
                best_d = d;
                best = Some(i);
            }
        }
        best
    }

    fn show_dialogue(&mut self, name: &str, line: &str) {
        self.active_npc_name = Some(name.to_owned());
        self.active_npc_line = Some(line.to_owned());
        self.dialogue_timer_s = 6.0;
    }

    fn active_car_model(&self) -> Mat4 {
        // Prop meshes are normalized to the bottom of the tire. The live vehicle
        // stores its center of mass. Use the rest geometry plus static spring sag
        // so the render pivot follows suspension motion without shifting collision.
        let wheels = &self.vehicle.wheel_configs;
        let per_wheel_load =
            self.vehicle.mass * self.physics_world.gravity.length() / wheels.len() as f32;
        let sag = per_wheel_load / self.vehicle.feel.spring_stiffness.max(1.0);
        let local_floor = wheels
            .iter()
            .map(|wheel| {
                wheel.mount_local.y - wheel.wheel_radius - wheel.suspension_rest_length
                    + sag.clamp(0.0, wheel.suspension_travel)
            })
            .sum::<f32>()
            / wheels.len() as f32;
        Mat4::from_rotation_translation(
            self.vehicle.rotation,
            self.vehicle.position + self.vehicle.up() * local_floor,
        )
    }

    /// Collect all dynamic world entities (vehicles, boats, yacht, surfboards, NPCs, sharks, spiders)
    /// for instanced GPU rendering.
    #[must_use]
    pub fn collect_instances(&self, world: &IslandWorld) -> Vec<(PropKind, DynamicInstance)> {
        let mut out = Vec::with_capacity(48);

        // 1. Active sports car + 1 parked classic car in Old Town
        let car_model = self.active_car_model();
        out.push((
            PropKind::SportsCar,
            make_instance(
                car_model,
                if world.paved.is_some() {
                    Vec4::ONE
                } else {
                    Vec4::new(0.88, 0.18, 0.20, 1.0)
                },
                MAT_VEHICLE_PAINT,
            ),
        ));
        let ot_car_y = world.terrain_height(OLD_TOWN_POS.x + 14.0, OLD_TOWN_POS.z - 8.0);
        out.push((
            PropKind::SportsCar,
            make_instance(
                Mat4::from_rotation_translation(
                    Quat::from_rotation_y(0.95),
                    Vec3::new(OLD_TOWN_POS.x + 14.0, ot_car_y, OLD_TOWN_POS.z - 8.0),
                ),
                Vec4::new(0.16, 0.56, 0.86, 1.0),
                MAT_VEHICLE_PAINT,
            ),
        ));

        // 2. Active speedboat + moored coastal yacht in Harbor Bay
        let boat_model =
            Mat4::from_rotation_translation(self.boat.body.rotation, self.boat.body.position);
        out.push((
            PropKind::Boat,
            make_instance(
                boat_model,
                Vec4::new(0.96, 0.98, 1.0, 1.0),
                MAT_VEHICLE_PAINT,
            ),
        ));
        let yacht_xz = Vec2::new(HARBOR_VILLAGE_POS.x + 56.0, HARBOR_VILLAGE_POS.z - 42.0);
        let yacht_fluid =
            world.sample_fluid(Vec3::new(yacht_xz.x, 0.0, yacht_xz.y), self.sim_time_s);
        let yacht_bob = 0.08 * (self.sim_time_s * 1.4).sin();
        out.push((
            PropKind::Yacht,
            make_instance(
                Mat4::from_rotation_translation(
                    Quat::from_euler(bevy_math::EulerRot::YXZ, 0.65, yacht_bob, yacht_bob * 0.7),
                    Vec3::new(yacht_xz.x, yacht_fluid.height - 0.25, yacht_xz.y),
                ),
                Vec4::new(0.98, 0.98, 0.96, 1.0),
                MAT_VEHICLE_PAINT,
            ),
        ));

        // 3. Surfboard (active in barrel or planted on Surf Cove sand)
        let board_model = if self.mode == PlayMode::Surfing {
            Mat4::from_rotation_translation(
                Quat::from_euler(
                    bevy_math::EulerRot::YXZ,
                    self.surfboard.yaw,
                    self.surfboard.pitch,
                    self.surfboard.roll,
                ),
                self.surfboard.position,
            )
        } else {
            let bx = SURF_COVE_POS.x + 11.0;
            let bz = SURF_COVE_POS.z + 10.0;
            let by = world.terrain_height(bx, bz) + 0.95;
            Mat4::from_rotation_translation(
                Quat::from_euler(bevy_math::EulerRot::YXZ, 0.4, FRAC_PI_2 - 0.12, 0.0),
                Vec3::new(bx, by, bz),
            )
        };
        out.push((
            PropKind::Surfboard,
            make_instance(
                board_model,
                Vec4::new(0.18, 0.88, 0.92, 1.0),
                MAT_VEHICLE_PAINT,
            ),
        ));

        // 4. Player avatar in 3P / Surfing / Wingsuit or rifle in VoyagerFPS1P
        match self.mode {
            PlayMode::OnFoot3P => {
                let p_model = Mat4::from_rotation_translation(
                    Quat::from_rotation_y(self.player_yaw),
                    self.player_pos,
                );
                out.push((
                    PropKind::BeachNpc,
                    make_instance(
                        p_model,
                        Vec4::new(0.22, 0.72, 0.92, 1.0),
                        MAT_CHARACTER_SKIN,
                    ),
                ));
            }
            PlayMode::Surfing => {
                let surfer_model = Mat4::from_rotation_translation(
                    Quat::from_euler(
                        bevy_math::EulerRot::YXZ,
                        self.surfboard.yaw + 0.55,
                        0.0,
                        self.surfboard.roll * 0.5,
                    ),
                    self.surfboard.position + Vec3::new(0.0, 0.08, 0.0),
                );
                out.push((
                    PropKind::BeachNpc,
                    make_instance(
                        surfer_model,
                        Vec4::new(0.95, 0.55, 0.28, 1.0),
                        MAT_CHARACTER_SKIN,
                    ),
                ));
            }
            PlayMode::Wingsuit => {
                let ws_model = Mat4::from_rotation_translation(
                    Quat::from_euler(
                        bevy_math::EulerRot::YXZ,
                        self.wingsuit.yaw_rad + PI,
                        self.wingsuit.pitch_rad,
                        self.wingsuit.roll_rad,
                    ),
                    self.wingsuit.position,
                );
                out.push((
                    PropKind::WingsuitPlayer,
                    make_instance(
                        ws_model,
                        Vec4::new(0.96, 0.42, 0.18, 1.0),
                        MAT_VEHICLE_PAINT,
                    ),
                ));
            }
            PlayMode::VoyagerFPS1P => {
                // First-person viewmodel rifle positioned in front-right of eye
                let eye = self.player_pos + Vec3::new(0.0, 1.62, 0.0);
                let ads = self.weapon.ads_alpha;
                let rot = Quat::from_euler(
                    bevy_math::EulerRot::YXZ,
                    self.player_yaw + PI,
                    -self.player_pitch,
                    0.0,
                );
                let local_off =
                    Vec3::new(0.24 * (1.0 - ads), -0.22 + 0.06 * ads, -0.52 + 0.08 * ads);
                let gun_pos = eye + rot * local_off;
                out.push((
                    PropKind::WeaponRifle,
                    make_instance(
                        Mat4::from_rotation_translation(rot, gun_pos),
                        Vec4::new(0.32, 0.36, 0.42, 1.0),
                        MAT_DARK_GUNMETAL,
                    ),
                ));
            }
            PlayMode::Driving | PlayMode::Boating => {}
        }

        // 5. All 6 named SupraSurfer / Fernbank NPCs
        for (i, npc) in self.named_npcs.iter().enumerate() {
            let idle_yaw = npc.yaw + 0.12 * (self.sim_time_s * 0.9 + i as f32).sin();
            let model =
                Mat4::from_rotation_translation(Quat::from_rotation_y(idle_yaw), npc.position);
            out.push((
                PropKind::BeachNpc,
                make_instance(model, npc.shirt_tint, MAT_CHARACTER_SKIN),
            ));
        }

        // 6. 12 ambient beachgoers & Old Town locals
        for amb in &self.ambient_npcs {
            let t = self.sim_time_s * amb.speed + amb.phase;
            let x = amb.anchor.x + t.cos() * amb.patrol_radius;
            let z = amb.anchor.z + t.sin() * amb.patrol_radius;
            let y = world.terrain_height(x, z);
            let yaw = (-t.sin()).atan2(t.cos());
            let model =
                Mat4::from_rotation_translation(Quat::from_rotation_y(yaw), Vec3::new(x, y, z));
            out.push((
                PropKind::BeachNpc,
                make_instance(model, amb.tint, MAT_CHARACTER_SKIN),
            ));
        }

        // 7. School of underwater hammerhead sharks circling outside the glass ring tunnel
        for (i, shark) in self.sharks.iter().enumerate() {
            let x = shark.orbit_radius * shark.angle.cos();
            let z = shark.orbit_radius * shark.angle.sin();
            let bob = 0.65 * (self.sim_time_s * 1.2 + i as f32).sin();
            let tangent_yaw = (-shark.angle.sin()).atan2(shark.angle.cos());
            let swim_sway = 0.10 * (self.sim_time_s * 3.6 + i as f32 * 1.3).sin();
            let model = Mat4::from_scale_rotation_translation(
                Vec3::splat(shark.scale),
                Quat::from_rotation_y(tangent_yaw + PI + swim_sway),
                Vec3::new(x, shark.depth_y + bob, z),
            );
            out.push((
                PropKind::HammerheadShark,
                make_instance(model, Vec4::new(0.48, 0.56, 0.64, 1.0), MAT_DARK_GUNMETAL),
            ));
        }

        // 8. 4 Tartarus procedural spider monsters patrolling the SDF cavern
        for spider in &self.spiders {
            if !spider.alive {
                continue;
            }
            let bob = 0.08 * (self.sim_time_s * 6.0 + spider.patrol_phase).sin().abs();
            let model = Mat4::from_rotation_translation(
                Quat::from_rotation_y(spider.yaw + PI),
                spider.position + Vec3::new(0.0, bob, 0.0),
            );
            out.push((
                PropKind::SpiderMonster,
                make_instance(model, Vec4::new(0.24, 0.16, 0.28, 1.0), MAT_SPIDER_CHITIN),
            ));
        }

        out
    }

    /// Compute active camera framing for the current play mode.
    #[must_use]
    pub fn camera_frame(&self, world: &IslandWorld) -> CameraFrame {
        let (sy, cy) = self.player_yaw.sin_cos();
        let (sp, cp) = self.player_pitch.sin_cos();
        let look_dir = Vec3::new(sy * cp, sp, cy * cp).normalize_or_zero();

        let (eye, target, fov_deg) = match self.mode {
            PlayMode::VoyagerFPS1P => {
                let eye = self.player_pos + Vec3::new(0.0, 1.64, 0.0);
                let fov = self.weapon.current_fov_deg().clamp(28.0, 90.0);
                (eye, eye + look_dir * 20.0, fov)
            }
            PlayMode::OnFoot3P => {
                let pivot = self.player_pos + Vec3::new(0.0, 1.65, 0.0);
                let eye = pivot - look_dir * 5.8 + Vec3::new(0.0, 1.15, 0.0);
                (eye, pivot + look_dir * 8.0, 68.0)
            }
            PlayMode::Surfing => {
                let fwd = Vec3::new(self.surfboard.yaw.sin(), 0.0, self.surfboard.yaw.cos());
                let eye = self.surfboard.position - fwd * 6.4 + Vec3::new(0.0, 2.5, 0.0);
                let target = self.surfboard.position + fwd * 8.0 + Vec3::new(0.0, 0.9, 0.0);
                let fov = if self.surfboard.in_barrel { 78.0 } else { 70.0 };
                (eye, target, fov)
            }
            PlayMode::Driving => {
                let fwd = self.vehicle.forward();
                let eye = self.vehicle.position - fwd * 7.8 + Vec3::new(0.0, 2.85, 0.0);
                let target = self.vehicle.position + fwd * 12.0 + Vec3::new(0.0, 1.0, 0.0);
                let speed = self.vehicle.linear_velocity.length();
                let fov = (68.0 + speed * 0.45).clamp(68.0, 88.0);
                (eye, target, fov)
            }
            PlayMode::Boating => {
                let fwd = Vec3::new(self.boat.yaw.sin(), 0.0, self.boat.yaw.cos());
                let eye = self.boat.body.position - fwd * 10.5 + Vec3::new(0.0, 3.8, 0.0);
                let target = self.boat.body.position + fwd * 14.0 + Vec3::new(0.0, 1.2, 0.0);
                (eye, target, 72.0)
            }
            PlayMode::Wingsuit => {
                let fwd = self.wingsuit.body_forward();
                let eye = self.wingsuit.position - fwd * 5.2 + Vec3::new(0.0, 1.7, 0.0);
                let target = self.wingsuit.position + fwd * 18.0;
                (
                    eye,
                    target,
                    self.wingsuit.last_cue.fov_deg.clamp(78.0, 114.0),
                )
            }
        };

        let inside_tunnel = world.is_inside_dry_tunnel(eye);
        let inside_bunker = world.is_inside_bunker(eye);
        let fluid = world.sample_fluid(eye, self.sim_time_s);
        let underwater = !inside_tunnel && !inside_bunker && eye.y < fluid.height;

        CameraFrame {
            eye,
            target,
            up: Vec3::Y,
            fov_deg,
            near: 0.18,
            far: 1200.0,
            underwater,
            inside_tunnel,
            inside_bunker,
        }
    }

    /// Build the Fernbank-branded HUD telemetry snapshot.
    #[must_use]
    pub fn hud_snapshot(&self, world: &IslandWorld) -> HudSnapshot {
        let interaction_prompt =
            if !self.power_restored && self.player_pos.distance(DARK_OPS_CORE_POS) < 7.0 {
                Some("[E] Restore Island Dark-Ops Power Core".to_owned())
            } else {
                self.nearest_npc_index(7.5).map(|idx| {
                    format!(
                        "[E] {} — {}",
                        self.named_npcs[idx].name, self.named_npcs[idx].prompt
                    )
                })
            };

        let surface_kind = match self.mode {
            PlayMode::Surfing => "Barrel Wave Face",
            PlayMode::Boating => "Open Ocean",
            PlayMode::Wingsuit => "Airborne",
            _ => match self.last_surface_material {
                MAT_ASPHALT_ROAD => "Asphalt Road",
                MAT_SAND => "Golden Sand",
                MAT_GRASS_MOSS => "Coastal Grass",
                MAT_COBBLESTONE => "Old Town Cobble",
                MAT_BASALT_CLIFF => "Basalt Cliff",
                _ => "Island Terrain",
            },
        };

        HudSnapshot {
            mode: self.mode,
            weather: self.weather,
            zone_name: world.zone_name_at(self.player_pos).to_owned(),
            speed_mps: self.player_vel.length(),
            altitude_m: self.player_pos.y,
            health: self.vitals.get(METER_HEALTH).unwrap_or(100.0) as f32,
            stamina: self.vitals.get(METER_STAMINA).unwrap_or(100.0) as f32,
            surf_score: self.surfboard.score.min(u64::from(u32::MAX)) as u32,
            surf_combo: self.surfboard.combo_count,
            surf_in_tube: self.surfboard.in_barrel,
            surf_balance: self.surfboard.balance_meter.balance,
            surface_kind: surface_kind.to_owned(),
            active_npc_name: self.active_npc_name.clone(),
            active_npc_line: self.active_npc_line.clone(),
            interaction_prompt,
            power_restored: self.power_restored,
            spiders_cleared: self.spiders_cleared,
            weapon_name: self.weapon.spec.archetype.display_name().to_owned(),
            ammo_mag: self.weapon.total_loaded_rounds(),
            ammo_reserve: self.weapon.reserve_ammo,
            player_xz: Vec2::new(self.player_pos.x, self.player_pos.z),
            player_yaw: self.player_yaw,
        }
    }

    /// Deterministic 64-bit FNV-1a digest over all active gameplay & physics state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = FNV_OFFSET_BASIS;
        fnv_u64(&mut h, self.tick_count);
        fnv_u32(&mut h, self.mode as u32);
        fnv_u32(&mut h, self.weather as u32);
        fnv_vec3(&mut h, self.player_pos);
        fnv_vec3(&mut h, self.player_vel);
        fnv_f32(&mut h, self.player_yaw);
        fnv_f32(&mut h, self.player_pitch);
        fnv_u64(&mut h, self.vehicle.state_hash());
        fnv_u64(&mut h, self.surfboard.state_digest());
        fnv_vec3(&mut h, self.boat.body.position);
        fnv_vec3(&mut h, self.wingsuit.position);
        fnv_u32(&mut h, u32::from(self.power_restored));
        fnv_u32(&mut h, self.spiders_cleared);
        fnv_u32(&mut h, u32::from(self.weapon.total_loaded_rounds()));
        for spider in &self.spiders {
            fnv_u32(&mut h, u32::from(spider.alive));
            fnv_f32(&mut h, spider.health);
            fnv_vec3(&mut h, spider.position);
        }
        h
    }
}

impl BoatController {
    fn new(position: Vec3, yaw: f32) -> Self {
        let cfg = BuoyancyConfig::boat_5_pontoon();
        Self {
            buoyancy_cfg: cfg,
            body: RigidBuoyancyState {
                position,
                rotation: Quat::from_rotation_y(yaw + PI),
                linear_velocity: Vec3::ZERO,
                angular_velocity: Vec3::ZERO,
                mass: 2_200.0,
                inertia_diag: Vec3::new(3_200.0, 4_200.0, 2_000.0),
            },
            yaw,
            speed_mps: 0.0,
        }
    }
}

fn build_named_npcs(world: &IslandWorld) -> Vec<NamedNpc> {
    let place = |x: f32, z: f32| Vec3::new(x, world.terrain_height(x, z), z);
    vec![
        NamedNpc {
            name: "Koa",
            role: NpcRole::SurfCoach,
            position: place(SURF_COVE_POS.x + 14.0, SURF_COVE_POS.z + 12.0),
            yaw: -2.2,
            shirt_tint: Vec4::new(0.16, 0.84, 0.88, 1.0),
            prompt: "Grab Board & Paddle Into Barrel Break",
            greeting: "Swell's hollowing out nicely! Pump the face and tuck into the tube!",
        },
        NamedNpc {
            name: "Mina",
            role: NpcRole::GarageMechanic,
            position: place(HARBOR_VILLAGE_POS.x - 10.0, HARBOR_VILLAGE_POS.z + 8.0),
            yaw: -1.4,
            shirt_tint: Vec4::new(0.92, 0.28, 0.30, 1.0),
            prompt: "Take the Coastal Sports Car",
            greeting: "Tuned the coilovers for the basalt switchbacks. Watch the beach sand!",
        },
        NamedNpc {
            name: "Captain Sal",
            role: NpcRole::HarborCaptain,
            position: place(HARBOR_VILLAGE_POS.x + 10.0, HARBOR_VILLAGE_POS.z - 14.0),
            yaw: -2.6,
            shirt_tint: Vec4::new(0.20, 0.44, 0.78, 1.0),
            prompt: "Launch Speedboat From Pier",
            greeting: "Reef tide is high—take the Waveracer around the glass tunnel ring!",
        },
        NamedNpc {
            name: "Rhea",
            role: NpcRole::WeatherLookout,
            position: place(LOOKOUT_SPIRE_POS.x - 4.0, LOOKOUT_SPIRE_POS.z - 5.0),
            yaw: -2.4,
            shirt_tint: Vec4::new(0.96, 0.64, 0.22, 1.0),
            prompt: "Shift Weather & Wingsuit Cliff Launch",
            greeting: "Updrafts off the waterfall lip are clean—spread your wings!",
        },
        NamedNpc {
            name: "Bram & Talia",
            role: NpcRole::VillageCampfire,
            position: place(HARBOR_VILLAGE_POS.x + 2.0, HARBOR_VILLAGE_POS.z + 4.0),
            yaw: -0.6,
            shirt_tint: Vec4::new(0.32, 0.76, 0.42, 1.0),
            prompt: "Rest & Resupply at Harbor Campfire",
            greeting: "Grab some grilled snapper and fresh mags—you're topped off for the cliff run.",
        },
        NamedNpc {
            name: "Dr. Vance",
            role: NpcRole::DarkOpsBriefing,
            position: place(BUNKER_DOOR_POS.x + 3.5, BUNKER_DOOR_POS.z - 4.0),
            yaw: -3.0,
            shirt_tint: Vec4::new(0.84, 0.86, 0.90, 1.0),
            prompt: "Equip Tactical Loadout & Read Briefing",
            greeting: "Tunnel power is out and Tartarus arachnids nested in the west SDF cave. Flip the core and clear them!",
        },
    ]
}

fn build_ambient_npcs(world: &IslandWorld) -> Vec<AmbientNpc> {
    let spots: [(f32, f32, f32, Vec4); 12] = [
        // 6 beachgoers along South Beach & Surf Cove
        (-92.0, -138.0, 4.2, Vec4::new(0.96, 0.46, 0.34, 1.0)),
        (-68.0, -148.0, 5.0, Vec4::new(0.24, 0.78, 0.84, 1.0)),
        (-36.0, -156.0, 4.6, Vec4::new(0.95, 0.82, 0.28, 1.0)),
        (16.0, -152.0, 5.2, Vec4::new(0.92, 0.38, 0.58, 1.0)),
        (48.0, -138.0, 4.4, Vec4::new(0.38, 0.82, 0.48, 1.0)),
        (72.0, -124.0, 4.0, Vec4::new(0.94, 0.56, 0.26, 1.0)),
        // 6 Harbor Village & Old Town locals
        (
            HARBOR_VILLAGE_POS.x - 4.0,
            HARBOR_VILLAGE_POS.z - 6.0,
            3.8,
            Vec4::new(0.82, 0.76, 0.64, 1.0),
        ),
        (
            HARBOR_VILLAGE_POS.x + 14.0,
            HARBOR_VILLAGE_POS.z + 2.0,
            4.2,
            Vec4::new(0.34, 0.58, 0.82, 1.0),
        ),
        (
            OLD_TOWN_POS.x - 10.0,
            OLD_TOWN_POS.z + 6.0,
            4.5,
            Vec4::new(0.86, 0.44, 0.32, 1.0),
        ),
        (
            OLD_TOWN_POS.x + 8.0,
            OLD_TOWN_POS.z - 4.0,
            4.0,
            Vec4::new(0.56, 0.74, 0.44, 1.0),
        ),
        (
            OLD_TOWN_POS.x - 4.0,
            OLD_TOWN_POS.z - 14.0,
            3.6,
            Vec4::new(0.78, 0.62, 0.84, 1.0),
        ),
        (
            WATERFALL_LIP_POS.x + 18.0,
            WATERFALL_LIP_POS.z + 10.0,
            3.5,
            Vec4::new(0.90, 0.74, 0.34, 1.0),
        ),
    ];

    spots
        .into_iter()
        .enumerate()
        .map(|(i, (x, z, radius, tint))| AmbientNpc {
            anchor: Vec3::new(x, world.terrain_height(x, z), z),
            patrol_radius: radius,
            phase: i as f32 * 0.95,
            speed: 0.22 + (i % 3) as f32 * 0.06,
            tint,
        })
        .collect()
}

fn build_shark_school() -> Vec<SharkAgent> {
    (0..6)
        .map(|i| SharkAgent {
            orbit_radius: TUNNEL_RING_RADIUS_M + 11.5 + (i as f32 % 3.0) * 4.2,
            depth_y: TUNNEL_RING_Y_M - 1.2 + (i as f32 % 4.0) * 0.95,
            angle: (i as f32 / 6.0) * TAU,
            angular_speed: 0.045 + (i as f32 % 2.0) * 0.012,
            scale: 0.92 + (i as f32 % 3.0) * 0.14,
        })
        .collect()
}

fn build_cave_spiders() -> Vec<SpiderAgent> {
    let offsets = [
        Vec3::new(-6.0, 0.0, -5.0),
        Vec3::new(6.0, 0.0, -4.0),
        Vec3::new(-5.0, 0.0, 7.0),
        Vec3::new(7.0, 0.0, 6.0),
    ];
    offsets
        .into_iter()
        .enumerate()
        .map(|(i, off)| {
            let pos = SDF_CAVE_POS + off;
            SpiderAgent {
                id: i as u32 + 1,
                home: pos,
                position: pos,
                yaw: i as f32 * 1.4,
                health: 80.0,
                alive: true,
                patrol_phase: i as f32 * 1.57,
                attack_cooldown_s: 0.0,
            }
        })
        .collect()
}

fn wrap_angle(mut a: f32) -> f32 {
    while a > PI {
        a -= TAU;
    }
    while a < -PI {
        a += TAU;
    }
    a
}

fn fnv_u64(h: &mut u64, v: u64) {
    for b in v.to_le_bytes() {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(FNV_PRIME);
    }
}

fn fnv_u32(h: &mut u64, v: u32) {
    for b in v.to_le_bytes() {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(FNV_PRIME);
    }
}

fn fnv_f32(h: &mut u64, v: f32) {
    let bits = if v == 0.0 { 0 } else { v.to_bits() };
    fnv_u32(h, bits);
}

fn fnv_vec3(h: &mut u64, v: Vec3) {
    fnv_f32(h, v.x);
    fnv_f32(h, v.y);
    fnv_f32(h, v.z);
}

#[derive(Debug, PartialEq)]
pub(super) struct WheelSupportWitness {
    pub tick: u32,
    pub wheel: usize,
    pub height_m: f32,
    pub support_m: f32,
    pub load_n: f32,
    pub support_id: Option<SupportId>,
}

#[derive(Debug, PartialEq)]
pub(super) struct CrossingWitness {
    pub advance_m: f32,
    pub depth_m: f32,
    pub current_mps: f32,
    pub wheels: Vec<WheelSupportWitness>,
}

pub(super) fn replay_bridge(world: &IslandWorld) -> Result<CrossingWitness, String> {
    use super::world_gen::ROAD_RIBBON_LIFT_M;

    let road = world.road_spline();
    let crossing = Vec3::new(-18.0, 5.5, -195.0);
    let index = (1..road.len() - 2)
        .min_by(|&a, &b| {
            road[a]
                .distance_squared(crossing)
                .total_cmp(&road[b].distance_squared(crossing))
        })
        .ok_or("river-mouth bridge has no approach")?;
    let a = road[index - 1];
    let b = road[index];
    let direction = (b - a).with_y(0.0).normalize();
    let mut game = IslandGameplay::new(world);
    game.switch_mode(PlayMode::Driving, world);
    game.vehicle.position = a.lerp(b, 0.15) + Vec3::Y * (ROAD_RIBBON_LIFT_M + 0.8);
    game.vehicle.rotation = Quat::from_rotation_arc(Vec3::NEG_Z, direction);

    let wet_probe = crossing.with_y(0.05);
    let water = world.sample_fluid(wet_probe, 1.0);
    let current = water.flow_velocity.length();
    if water.depth <= 0.3 || current <= 1.0 || world.river_bridge_support_below(wet_probe).is_some()
    {
        return Err("river-mouth bridge lacks separate deck and flowing water".into());
    }
    let input = InputState {
        forward: 0.7,
        ..InputState::default()
    };
    let mut wheels = Vec::new();
    for tick in 0..180 {
        game.step_driving(1.0 / 60.0, input, world);
        for (index, wheel) in game
            .vehicle
            .wheel_states
            .iter()
            .enumerate()
            .filter(|(_, wheel)| wheel.grounded)
        {
            let contact = wheel.contact_point;
            if !contact.is_finite() {
                return Err("non-finite bridge contact".into());
            }
            if let Some(deck) = world.river_bridge_support_below(contact + Vec3::Y * 0.01) {
                wheels.push(WheelSupportWitness {
                    tick,
                    wheel: index,
                    height_m: contact.y,
                    support_m: deck.height_m,
                    load_n: wheel.suspension_force,
                    support_id: game.wheel_support_ids[index],
                });
            }
        }
        if (game.vehicle.position - b).dot(direction) >= 2.0 {
            break;
        }
    }
    let advance = (game.vehicle.position - b).dot(direction);
    let after = world.sample_fluid(wet_probe, 1.0);
    if advance < 2.0
        || game.vehicle.position.y <= b.y
        || wheels.len() < 20
        || wheels
            .iter()
            .any(|wheel| (wheel.height_m - wheel.support_m).abs() >= 0.01)
        || after.depth != water.depth
        || after.flow_velocity != water.flow_velocity
    {
        return Err(format!(
            "river-mouth replay failed at {advance:.2} m with {} contacts",
            wheels.len()
        ));
    }
    Ok(CrossingWitness {
        advance_m: advance,
        depth_m: water.depth,
        current_mps: current,
        wheels,
    })
}

pub(super) fn replay_ford(world: &IslandWorld) -> Result<CrossingWitness, String> {
    let ford = world
        .alpine_ford()
        .ok_or("surveyed Alpine ford is unavailable")?;
    let mut game = IslandGameplay::new(world);
    game.start_alpine_ford_drive(world)
        .ok_or("Alpine ford does not accept the car")?;
    let direction = (ford.to - ford.from).with_y(0.0).normalize();
    if [ford.from, ford.to]
        .iter()
        .any(|point| world.sample_fluid(*point, 0.0).depth >= 0.015)
    {
        return Err("Alpine ford approaches must be dry".into());
    }
    let mut depth = 0.0_f32;
    let mut current = 0.0_f32;
    let mut wheels = Vec::new();
    let mut dry_exit = false;
    let input = InputState {
        forward: 0.7,
        ..InputState::default()
    };
    for tick in 0..(60 * 14) {
        game.step(1.0 / 60.0, input, world);
        let p = game.vehicle.position;
        let xz = Vec2::new(p.x, p.z);
        if let Some(water) = ford.water_at(world, xz, game.sim_time_s) {
            let owned = world
                .alpine_water_sample(xz)
                .ok_or("ford water has no Neptune owner")?;
            if (owned.depth - water.sample.depth).abs() >= 1e-5
                || Vec2::new(owned.flow_velocity.x, owned.flow_velocity.z) != water.sample.flow
            {
                return Err("Alpine ford and Neptune disagree on depth or current".into());
            }
            depth = depth.max(water.sample.depth);
            current = current.max(water.sample.flow.length());
            if water.sample.depth > 0.12 {
                for (index, wheel) in game
                    .vehicle
                    .wheel_states
                    .iter()
                    .enumerate()
                    .filter(|(_, wheel)| wheel.grounded)
                {
                    let p = wheel.contact_point;
                    if let Some(bed) = ford.support_below(p + Vec3::Y * 0.01) {
                        if (world.terrain_height(p.x, p.z) - bed.height_m).abs() >= 0.015 {
                            return Err("ford support does not match terrain".into());
                        }
                        wheels.push(WheelSupportWitness {
                            tick,
                            wheel: index,
                            height_m: p.y,
                            support_m: bed.height_m,
                            load_n: wheel.suspension_force,
                            support_id: game.wheel_support_ids[index],
                        });
                    }
                }
            }
        }
        if (p - ford.to).dot(direction) >= 0.4 {
            dry_exit = world.sample_fluid(p, game.sim_time_s).depth < 0.025;
            break;
        }
    }
    if !dry_exit
        || !(0.25..0.75).contains(&depth)
        || current <= 0.6
        || wheels.len() < 20
        || wheels
            .iter()
            .any(|wheel| (wheel.height_m - wheel.support_m).abs() > 0.01)
    {
        return Err(format!(
            "Alpine ford replay failed with {} wet contacts and dry exit {dry_exit}",
            wheels.len()
        ));
    }
    Ok(CrossingWitness {
        advance_m: (game.vehicle.position - ford.to).dot(direction),
        depth_m: depth,
        current_mps: current,
        wheels,
    })
}

#[cfg(test)]
mod tests {
    use super::super::types::ISLAND_SEED;
    use super::*;

    #[test]
    fn all_six_modes_step_cleanly_and_produce_valid_camera_and_hud() {
        let world = IslandWorld::new(ISLAND_SEED);
        let mut gp = IslandGameplay::new(&world);

        for mode in [
            PlayMode::OnFoot3P,
            PlayMode::VoyagerFPS1P,
            PlayMode::Surfing,
            PlayMode::Driving,
            PlayMode::Boating,
            PlayMode::Wingsuit,
        ] {
            gp.switch_mode(mode, &world);
            assert_eq!(gp.mode(), mode);
            for _ in 0..30 {
                gp.step(
                    1.0 / 60.0,
                    InputState {
                        forward: 1.0,
                        right: 0.25,
                        ..InputState::default()
                    },
                    &world,
                );
            }
            let cam = gp.camera_frame(&world);
            assert!(cam.eye.is_finite() && cam.target.is_finite());
            let hud = gp.hud_snapshot(&world);
            assert!(!hud.zone_name.is_empty());
            let instances = gp.collect_instances(&world);
            assert!(instances.len() >= 25);
        }
    }

    #[test]
    fn npc_interactions_trigger_modes_and_vitals_restore() {
        let world = IslandWorld::new(ISLAND_SEED);
        let mut gp = IslandGameplay::new(&world);

        // Interact with Koa -> Surfing
        gp.player_pos = gp.named_npcs()[0].position + Vec3::new(0.5, 0.0, 0.0);
        gp.step(
            1.0 / 60.0,
            InputState {
                interact: true,
                ..InputState::default()
            },
            &world,
        );
        assert_eq!(gp.mode(), PlayMode::Surfing);

        // Release interact, then interact with Mina -> Driving
        gp.step(1.0 / 60.0, InputState::default(), &world);
        gp.switch_mode(PlayMode::OnFoot3P, &world);
        gp.player_pos = gp.named_npcs()[1].position + Vec3::new(0.5, 0.0, 0.0);
        gp.step(
            1.0 / 60.0,
            InputState {
                interact: true,
                ..InputState::default()
            },
            &world,
        );
        assert_eq!(gp.mode(), PlayMode::Driving);

        // Release interact, then interact with Captain Sal -> Boating
        gp.step(1.0 / 60.0, InputState::default(), &world);
        gp.switch_mode(PlayMode::OnFoot3P, &world);
        gp.player_pos = gp.named_npcs()[2].position + Vec3::new(0.5, 0.0, 0.0);
        gp.step(
            1.0 / 60.0,
            InputState {
                interact: true,
                ..InputState::default()
            },
            &world,
        );
        assert_eq!(gp.mode(), PlayMode::Boating);
    }

    #[test]
    fn driving_carves_causal_ground_ruts_on_sand() {
        let world = IslandWorld::new(ISLAND_SEED);
        let mut gp = IslandGameplay::new(&world);
        gp.switch_mode(PlayMode::Driving, &world);
        // Move car onto golden beach sand
        let sand_y = world.terrain_height(-60.0, -145.0) + 0.85;
        gp.vehicle.position = Vec3::new(-60.0, sand_y, -145.0);
        let initial_compaction = gp.last_rut_compaction();

        for _ in 0..90 {
            gp.step(
                1.0 / 60.0,
                InputState {
                    forward: 1.0,
                    ..InputState::default()
                },
                &world,
            );
        }
        assert!(gp.vehicle.linear_velocity.length() > 3.0);
        assert!(gp.last_rut_compaction() >= initial_compaction);
    }

    #[test]
    fn fernbank_river_mouth_car_uses_the_deck_while_water_flows_below() {
        let world = IslandWorld::new(ISLAND_SEED);
        let replay = replay_bridge(&world).unwrap();
        println!(
            "Fernbank river-mouth crossing advanced {:.2} m beyond bridge center, {} deck wheel hits, depth {:.2} m, flow {:.2} m/s",
            replay.advance_m,
            replay.wheels.len(),
            replay.depth_m,
            replay.current_mps,
        );
    }

    #[test]
    fn fernbank_alpine_ford_drives_from_dry_bank_through_neptune_water() {
        let world = IslandWorld::new(ISLAND_SEED);
        let replay = replay_ford(&world).unwrap();
        println!(
            "Fernbank Alpine ford depth {:.2} m, current {:.2} m/s, wet bed contacts {}, dry exit true",
            replay.depth_m,
            replay.current_mps,
            replay.wheels.len(),
        );
    }

    #[test]
    fn active_car_visual_pivot_is_under_its_chassis() {
        let world = IslandWorld::new(ISLAND_SEED);
        let mut game = IslandGameplay::new(&world);
        game.vehicle.rotation = Quat::IDENTITY;
        let position = game.vehicle.position;
        let ground_aligned = game.active_car_model().transform_point3(Vec3::ZERO);
        assert_eq!(ground_aligned.x, position.x);
        assert_eq!(ground_aligned.z, position.z);
        assert!((0.40..0.55).contains(&(position.y - ground_aligned.y)));
        assert_eq!(game.vehicle.position, position);
    }

    #[test]
    fn voyager_weapon_kills_cave_spider_and_increments_counter() {
        let world = IslandWorld::new(ISLAND_SEED);
        let mut gp = IslandGameplay::new(&world);
        gp.switch_mode(PlayMode::VoyagerFPS1P, &world);

        let target_pos = gp.spiders()[0].position;
        gp.player_pos = target_pos + Vec3::new(0.0, 0.0, -6.0);
        let delta =
            (target_pos + Vec3::new(0.0, 0.9, 0.0)) - (gp.player_pos + Vec3::new(0.0, 1.62, 0.0));
        gp.player_yaw = delta.x.atan2(delta.z);
        gp.player_pitch = (delta.y / delta.length()).asin();

        for _ in 0..45 {
            gp.step(
                1.0 / 60.0,
                InputState {
                    fire: true,
                    aim: true,
                    ..InputState::default()
                },
                &world,
            );
        }
        assert!(gp.spiders_cleared() >= 1);
        assert!(!gp.spiders()[0].alive);
    }

    #[test]
    fn deterministic_state_digest_matches_across_identical_runs() {
        let world = IslandWorld::new(ISLAND_SEED);
        let run = || {
            let mut gp = IslandGameplay::new(&world);
            for i in 0..120 {
                let input = InputState {
                    forward: 0.8,
                    right: if i % 40 < 20 { 0.3 } else { -0.3 },
                    sprint: i % 30 < 15,
                    ..InputState::default()
                };
                gp.step(1.0 / 60.0, input, &world);
            }
            gp.state_digest()
        };
        assert_eq!(run(), run());
    }
}
