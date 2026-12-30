// SPDX-License-Identifier: MPL-2.0
//! Headless Bevy `0.20.1` ECS Multi-Pontoon Buoyancy & Swimming Systems (`MPL-2.0`).
//!
//! Zero-rendering ECS integration for:
//! - [`FluidSurfaceResource`]: pluggable `Box<dyn FluidSurfaceSampler>` surface query backend.
//! - [`BuoyancyBodyComponent`]: multi-pontoon spherical-cap Archimedes lift + anisotropic drag
//!   (`DA_BuoyancyBoat`, `DA_BuoyancyCrate`, `DA_BuoyancyRagdoll`).
//! - [`SwimmingActorComponent`]: wading/swimming/diving depth hysteresis (`1.45 m` / `1.30 m`)
//!   with vertical spring-damping buoyancy and yaw alignment (`BP_FluxSwimmingComponent`).
//! - [`FluidEcsWorld`]: self-contained fixed-timestep ECS driver benchmarked at `10,000+` ticks/sec.

use std::f32::consts::{PI, TAU};
use std::fmt;

use bevy_ecs::prelude::{
    Component, Entity, Mut, Query, Res, ResMut, Resource, SystemSet, World,
};
use bevy_math::Vec3;
use foreplay_core::causal_field::{DIRTY_HYDRO, ResponseEnv, WorldField};
pub use foreplay_physics::fluid_buoyancy::SwimmingMode;
use foreplay_physics::fluid_buoyancy::{
    BuoyancyConfig, BuoyancyStepOutcome, CausalWorldFluidSampler, FlatFluidSurface,
    FluidDomainKind, FluidSurfaceSampler, RigidBuoyancyState, SwimmingConfig, SwimmingInput,
    SwimmingState, SwimmingStepOutcome, evaluate_causal_fluid_drag, step_pontoon_buoyancy,
    step_swimming,
};

use crate::causal_ecs::{CausalEnvResource, CausalWorldFieldResource, ResponsePaletteResource};
use crate::direct_pipeline::CachedSystemRunner;

/// Fixed ECS schedule stages for [`FluidEcsWorld`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FluidEcsPhase {
    Clock,
    Buoyancy,
    Swimming,
}

/// Deterministic simulation time resource for standalone [`FluidEcsWorld`] execution.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct FluidEcsClock {
    pub tick: u64,
    pub hz: u32,
    pub dt: f32,
    pub elapsed_secs: f32,
}

impl FluidEcsClock {
    #[must_use]
    pub fn new(hz: u32) -> Self {
        let clamped_hz = hz.max(1);
        Self {
            tick: 0,
            hz: clamped_hz,
            dt: 1.0 / (clamped_hz as f32),
            elapsed_secs: 0.0,
        }
    }
}

impl Default for FluidEcsClock {
    fn default() -> Self {
        Self::new(120)
    }
}

/// Headless fluid surface sampler resource queried by buoyancy and swimming ECS systems.
#[derive(Resource)]
pub struct FluidSurfaceResource {
    pub sampler: Box<dyn FluidSurfaceSampler>,
}

impl fmt::Debug for FluidSurfaceResource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FluidSurfaceResource")
            .field("sampler", &self.sampler)
            .finish()
    }
}

impl Default for FluidSurfaceResource {
    fn default() -> Self {
        Self {
            sampler: Box::new(FlatFluidSurface::default()),
        }
    }
}

/// Controls how [`step_fluid_buoyancy_system`] and [`step_fluid_swimming_system`] sample
/// fluid depth, current velocity, and viscous drag from [`CausalWorldFieldResource`].
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub enum CausalFluidCouplingMode {
    /// Always use [`FluidSurfaceResource`].
    #[default]
    SurfaceSamplerOnly,
    /// Sample [`WorldField`] when the cell at the entity's position has `water_depth_m > 0.0`,
    /// falling back to [`FluidSurfaceResource`] otherwise.
    WorldFieldWithFallback { base_ground_y: f32 },
    /// Always sample [`CausalWorldFluidSampler`] backed by [`WorldField`] & [`ResponsePalette`].
    PreferWorldField { base_ground_y: f32 },
}

/// Bevy ECS component attaching a [`BuoyancyConfig`] + [`RigidBuoyancyState`] to an entity.
#[derive(Component, Clone, Debug, PartialEq)]
pub struct BuoyancyBodyComponent {
    pub config: BuoyancyConfig,
    pub state: RigidBuoyancyState,
    pub last_outcome: BuoyancyStepOutcome,
}

impl BuoyancyBodyComponent {
    #[must_use]
    pub fn new(config: BuoyancyConfig, state: RigidBuoyancyState) -> Self {
        Self {
            config,
            state,
            last_outcome: BuoyancyStepOutcome::default(),
        }
    }

    #[must_use]
    pub fn boat_5_pontoon(position: Vec3) -> Self {
        Self::new(
            BuoyancyConfig::boat_5_pontoon(),
            RigidBuoyancyState {
                position,
                mass: 2400.0,
                inertia_diag: Vec3::new(3500.0, 4500.0, 2200.0),
                ..Default::default()
            },
        )
    }

    #[must_use]
    pub fn crate_body(position: Vec3) -> Self {
        Self::new(
            BuoyancyConfig::crate_preset(),
            RigidBuoyancyState {
                position,
                mass: 650.0,
                inertia_diag: Vec3::splat(300.0),
                ..Default::default()
            },
        )
    }

    #[must_use]
    pub fn ragdoll_8_bone(position: Vec3) -> Self {
        Self::new(
            BuoyancyConfig::ragdoll_8_bone(),
            RigidBuoyancyState {
                position,
                mass: 85.0,
                inertia_diag: Vec3::splat(25.0),
                ..Default::default()
            },
        )
    }
}

/// Bevy ECS component attaching [`SwimmingConfig`], [`SwimmingState`], and [`SwimmingInput`].
#[derive(Component, Clone, Debug, PartialEq)]
pub struct SwimmingActorComponent {
    pub config: SwimmingConfig,
    pub state: SwimmingState,
    pub input: SwimmingInput,
    pub last_outcome: SwimmingStepOutcome,
}

impl SwimmingActorComponent {
    #[must_use]
    pub fn new(position: Vec3, ground_height: f32) -> Self {
        Self {
            config: SwimmingConfig::default(),
            state: SwimmingState {
                position,
                ground_height,
                ..Default::default()
            },
            input: SwimmingInput::default(),
            last_outcome: SwimmingStepOutcome::default(),
        }
    }

    #[must_use]
    pub fn mode(&self) -> SwimmingMode {
        self.state.mode
    }
}

/// Per-tick fluid interaction feedback returned by [`SwimmingAvatarController::step`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AvatarFluidFeedback {
    /// Active immersion locomotion mode (`Dry` / `Wading` / `Swimming` / `Diving`).
    pub state: SwimmingMode,
    /// Vertical depth of the avatar's feet below the live water surface in meters (`>= 0.0`).
    pub submersion_depth_m: f32,
    /// World-space waterline ripple injection position `[x, surface_y, z]`, or `None` when dry/deep.
    pub wake_ripple_pos: Option<[f32; 3]>,
    /// Ripple impulse strength in `[0.0, 1.8]` (`0.0` when dry).
    pub wake_ripple_strength: f32,
    /// True on water-entry or wading/surface-stroke footstep splashes.
    pub emit_wade_splash: bool,
    /// True when the avatar's eye camera elevation is below `surface_y`.
    pub eye_underwater: bool,
}

/// Live wading / swimming / diving avatar controller built directly atop
/// [`foreplay_physics::fluid_buoyancy::SwimmingState`] and its `1.45 m` / `1.30 m` depth hysteresis.
#[derive(Component, Clone, Debug, PartialEq)]
pub struct SwimmingAvatarController {
    /// World-space feet/root position in meters (`+Y` up).
    pub position: Vec3,
    /// World-space linear velocity in `m/s`.
    pub velocity: Vec3,
    /// Facing yaw angle in radians (`atan2(z, x)` matching `step_swimming`).
    pub yaw: f32,
    /// Current immersion locomotion state (`Dry` / `Wading` / `Swimming` / `Diving`).
    pub state: SwimmingMode,
    /// Continuous stride / swim-stroke phase in radians.
    pub stride_phase: f32,
    /// Underlying hysteresis & swimming physics configuration.
    pub config: SwimmingConfig,
    /// Underlying [`SwimmingState`] stepped via [`step_swimming`].
    pub swimming_state: SwimmingState,
    /// Vertical offset from feet (`position.y`) to chest waterline reference in meters.
    pub chest_offset_m: f32,
    /// Vertical offset from feet (`position.y`) to eye level in meters.
    pub eye_height_m: f32,
    /// Dry-ground walking speed in `m/s`.
    pub walk_speed_mps: f32,
    prev_stride_step: i32,
}

impl Default for SwimmingAvatarController {
    fn default() -> Self {
        Self::new(Vec3::ZERO)
    }
}

impl SwimmingAvatarController {
    /// Construct a new [`SwimmingAvatarController`] at `position` (feet elevation).
    #[must_use]
    pub fn new(position: Vec3) -> Self {
        let safe_pos = if position.is_finite() {
            position
        } else {
            Vec3::ZERO
        };
        let config = SwimmingConfig {
            actor_surface_y_offset: -0.22,
            diving_submersion_threshold: 0.45,
            diving_exit_threshold: 0.25,
            floating_force: 18.0,
            vertical_swim_accel: 24.0,
            ..SwimmingConfig::default()
        };
        let chest_offset_m = 1.25;
        let swimming_state = SwimmingState {
            position: Vec3::new(safe_pos.x, safe_pos.y + chest_offset_m, safe_pos.z),
            ground_height: safe_pos.y,
            ..Default::default()
        };
        Self {
            position: safe_pos,
            velocity: Vec3::ZERO,
            yaw: 0.0,
            state: SwimmingMode::Dry,
            stride_phase: 0.0,
            config,
            swimming_state,
            chest_offset_m,
            eye_height_m: 1.62,
            walk_speed_mps: 4.2,
            prev_stride_step: 0,
        }
    }

    /// Advance the avatar by `dt` seconds against live SWE / IFFT water height `surface_y`,
    /// terrain elevation `floor_y`, and water current velocity `water_vel_xz`.
    ///
    /// `move_input` carries desired planar motion in `(x, z)` and dive (`< 0`) / surface (`> 0`)
    /// intent in `y`.
    pub fn step(
        &mut self,
        dt: f32,
        move_input: Vec3,
        surface_y: f32,
        floor_y: f32,
        water_vel_xz: [f32; 2],
    ) -> AvatarFluidFeedback {
        let clamped_dt = if dt.is_finite() && dt > 0.0 {
            dt.min(0.1)
        } else {
            0.0
        };
        let safe_surface_y = if surface_y.is_finite() {
            surface_y
        } else {
            0.0
        };
        let safe_floor_y = if floor_y.is_finite() {
            floor_y
        } else {
            self.position.y
        };
        let safe_wvel = [
            if water_vel_xz[0].is_finite() {
                water_vel_xz[0].clamp(-20.0, 20.0)
            } else {
                0.0
            },
            if water_vel_xz[1].is_finite() {
                water_vel_xz[1].clamp(-20.0, 20.0)
            } else {
                0.0
            },
        ];

        let mut planar_input = Vec3::new(
            if move_input.x.is_finite() {
                move_input.x
            } else {
                0.0
            },
            0.0,
            if move_input.z.is_finite() {
                move_input.z
            } else {
                0.0
            },
        );
        let planar_len = planar_input.length();
        if planar_len > 1.0 {
            planar_input /= planar_len;
        }
        let swim_up = if move_input.y.is_finite() {
            move_input.y.clamp(-1.0, 1.0)
        } else {
            0.0
        };

        let water_depth = (safe_surface_y - safe_floor_y).max(0.0);
        let prev_mode = self.state;

        // Keep grounded feet aligned with terrain before evaluating SwimmingState hysteresis,
        // while allowing smooth entry into surface swimming when stepping into deep water.
        if matches!(self.state, SwimmingMode::Dry | SwimmingMode::Wading) {
            if water_depth < self.config.fluid_depth_to_activation {
                self.position.y = safe_floor_y;
            } else {
                let swim_entry_feet_y = (safe_surface_y - self.chest_offset_m
                    + self.config.actor_surface_y_offset)
                    .max(safe_floor_y);
                self.position.y = swim_entry_feet_y;
            }
        }

        // Delegate hysteresis & swimming/diving physics directly to `step_swimming`.
        self.swimming_state.position = Vec3::new(
            self.position.x,
            self.position.y + self.chest_offset_m,
            self.position.z,
        );
        self.swimming_state.velocity = self.velocity;
        self.swimming_state.yaw_rad = self.yaw;
        self.swimming_state.ground_height = safe_floor_y;
        self.swimming_state.mode = self.state;

        let live_surface = FlatFluidSurface {
            surface_height: safe_surface_y,
            flow_velocity: Vec3::new(safe_wvel[0], 0.0, safe_wvel[1]),
            domain: FluidDomainKind::LocalFluxPool,
        };
        let swim_input = SwimmingInput {
            move_dir: planar_input,
            swim_up,
        };
        let outcome = step_swimming(
            &self.config,
            &mut self.swimming_state,
            &swim_input,
            &live_surface,
            0.0,
            clamped_dt,
        );
        self.state = outcome.mode;

        if clamped_dt > 0.0 {
            match self.state {
                SwimmingMode::Dry => {
                    let target_vel = planar_input * self.walk_speed_mps;
                    let blend = (10.0 * clamped_dt).clamp(0.0, 1.0);
                    self.velocity.x += (target_vel.x - self.velocity.x) * blend;
                    self.velocity.z += (target_vel.z - self.velocity.z) * blend;
                    self.velocity.y = 0.0;
                    self.position.x += self.velocity.x * clamped_dt;
                    self.position.z += self.velocity.z * clamped_dt;
                    self.position.y = safe_floor_y;
                    self.yaw = turn_yaw_toward(
                        self.yaw,
                        planar_input,
                        self.config.min_direction_length,
                        self.config.swimming_rotation_speed_deg * 1.5,
                        clamped_dt,
                    );
                }
                SwimmingMode::Wading => {
                    let depth_ratio = (water_depth
                        / self.config.fluid_depth_to_activation.max(0.1))
                    .clamp(0.0, 1.0);
                    let wade_speed = self.walk_speed_mps * (1.0 - 0.55 * depth_ratio);
                    let target_vx =
                        planar_input.x * wade_speed + safe_wvel[0] * (0.35 * depth_ratio);
                    let target_vz =
                        planar_input.z * wade_speed + safe_wvel[1] * (0.35 * depth_ratio);
                    let blend = (7.0 * clamped_dt).clamp(0.0, 1.0);
                    self.velocity.x += (target_vx - self.velocity.x) * blend;
                    self.velocity.z += (target_vz - self.velocity.z) * blend;
                    self.velocity.y = 0.0;
                    self.position.x += self.velocity.x * clamped_dt;
                    self.position.z += self.velocity.z * clamped_dt;
                    self.position.y = safe_floor_y;
                    self.yaw = turn_yaw_toward(
                        self.yaw,
                        planar_input,
                        self.config.min_direction_length,
                        self.config.swimming_rotation_speed_deg * 1.2,
                        clamped_dt,
                    );
                }
                SwimmingMode::Swimming | SwimmingMode::Diving => {
                    let feet_y =
                        (self.swimming_state.position.y - self.chest_offset_m).max(safe_floor_y);
                    self.position = Vec3::new(
                        self.swimming_state.position.x,
                        feet_y,
                        self.swimming_state.position.z,
                    );
                    self.velocity = self.swimming_state.velocity;
                    if self.position.y <= safe_floor_y + 1e-4 && self.velocity.y < 0.0 {
                        self.velocity.y = 0.0;
                    }
                    self.yaw = self.swimming_state.yaw_rad;
                }
            }
        } else if matches!(self.state, SwimmingMode::Dry | SwimmingMode::Wading) {
            self.position.y = safe_floor_y;
        }

        // Keep cached inner `SwimmingState` synchronized with final avatar kinematics.
        self.swimming_state.position = Vec3::new(
            self.position.x,
            self.position.y + self.chest_offset_m,
            self.position.z,
        );
        self.swimming_state.velocity = self.velocity;
        self.swimming_state.yaw_rad = self.yaw;

        let speed_xz = self.velocity.x.hypot(self.velocity.z);
        let speed_3d = self.velocity.length();
        let stride_rate = match self.state {
            SwimmingMode::Dry => speed_xz * 1.9,
            SwimmingMode::Wading => speed_xz * 1.65,
            SwimmingMode::Swimming | SwimmingMode::Diving => speed_3d * 1.45 + 0.75,
        };
        self.stride_phase += stride_rate * clamped_dt;
        let step_idx = (self.stride_phase / PI).floor() as i32;
        let step_crossed = step_idx != self.prev_stride_step;
        self.prev_stride_step = step_idx;

        let submersion_depth_m = (safe_surface_y - self.position.y).max(0.0);
        let eye_y = self.position.y + self.eye_height_m;
        let eye_underwater = eye_y < safe_surface_y;
        let rel_speed = (self.velocity.x - safe_wvel[0]).hypot(self.velocity.z - safe_wvel[1]);
        let motion = rel_speed.max(speed_xz * 0.75);
        let entered_water = prev_mode == SwimmingMode::Dry && self.state != SwimmingMode::Dry;

        let (wake_ripple_pos, wake_ripple_strength, emit_wade_splash) = match self.state {
            SwimmingMode::Dry => (None, 0.0, false),
            SwimmingMode::Wading => {
                let depth_factor = (submersion_depth_m
                    / self.config.fluid_depth_to_activation.max(0.1))
                .clamp(0.25, 1.0);
                let (pos, strength) = if motion > 0.05 || entered_water {
                    let s = (motion * 0.45 * depth_factor + if entered_water { 0.45 } else { 0.0 })
                        .clamp(0.05, 1.5);
                    (Some([self.position.x, safe_surface_y, self.position.z]), s)
                } else {
                    (None, 0.0)
                };
                let splash = entered_water || (speed_xz > 0.25 && step_crossed);
                (pos, strength, splash)
            }
            SwimmingMode::Swimming => {
                let s = (0.14
                    + motion * 0.45
                    + self.velocity.y.abs() * 0.35
                    + if entered_water { 0.40 } else { 0.0 })
                .clamp(0.10, 1.8);
                let splash = entered_water || (speed_xz > 0.55 && step_crossed);
                (
                    Some([self.position.x, safe_surface_y, self.position.z]),
                    s,
                    splash,
                )
            }
            SwimmingMode::Diving => {
                let head_depth = (safe_surface_y - eye_y).max(0.0);
                let surface_reach = ((1.2 - head_depth) / 1.2).clamp(0.0, 1.0);
                if surface_reach > 0.05 {
                    let s = ((0.10 + motion * 0.35 + self.velocity.y.abs() * 0.40) * surface_reach)
                        .clamp(0.02, 1.4);
                    (
                        Some([self.position.x, safe_surface_y, self.position.z]),
                        s,
                        false,
                    )
                } else {
                    (None, 0.0, false)
                }
            }
        };

        AvatarFluidFeedback {
            state: self.state,
            submersion_depth_m,
            wake_ripple_pos,
            wake_ripple_strength,
            emit_wade_splash,
            eye_underwater,
        }
    }

    /// Advances the avatar against [`WorldField`] (`water_depth_m` + `flow_xz`) at `self.position`.
    pub fn step_with_world_field(
        &mut self,
        dt: f32,
        move_input: Vec3,
        field: &WorldField,
        base_ground_y: f32,
    ) -> AvatarFluidFeedback {
        let coord = field.world_to_cell(self.position);
        let (surface_y, flow_xz) = if let Some(cell) = field.get_cell(coord) {
            (base_ground_y + cell.water_depth_m(), cell.flow_xz())
        } else {
            (base_ground_y, [0.0, 0.0])
        };
        self.step(dt, move_input, surface_y, base_ground_y, flow_xz)
    }
}

#[inline]
fn wrap_angle_pi(angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    let wrapped = (angle + PI).rem_euclid(TAU) - PI;
    if wrapped.is_finite() { wrapped } else { 0.0 }
}

#[inline]
fn turn_yaw_toward(
    current_yaw: f32,
    planar_dir: Vec3,
    min_dir_len: f32,
    rot_speed_deg: f32,
    dt: f32,
) -> f32 {
    if !current_yaw.is_finite() {
        return 0.0;
    }
    if !planar_dir.is_finite() || planar_dir.length() <= min_dir_len {
        return current_yaw;
    }
    let target_yaw = planar_dir.z.atan2(planar_dir.x);
    let diff = wrap_angle_pi(target_yaw - current_yaw);
    let max_step = rot_speed_deg.to_radians() * dt;
    if !max_step.is_finite() || max_step <= 0.0 {
        return current_yaw;
    }
    current_yaw + diff.clamp(-max_step, max_step)
}

/// ECS system advancing [`FluidEcsClock`].
pub fn advance_fluid_ecs_clock(mut clock: ResMut<FluidEcsClock>) {
    clock.tick = clock.tick.saturating_add(1);
    clock.elapsed_secs = (clock.tick as f32) * clock.dt;
}

/// ECS system stepping all [`BuoyancyBodyComponent`] entities against [`FluidSurfaceResource`]
/// and (when enabled by [`CausalFluidCouplingMode`]) [`CausalWorldFieldResource`].
#[allow(clippy::too_many_arguments)]
pub fn step_fluid_buoyancy_system(
    clock: Option<Res<FluidEcsClock>>,
    sim_clock: Option<Res<crate::clock::SimClock>>,
    fluid: Option<Res<FluidSurfaceResource>>,
    coupling: Option<Res<CausalFluidCouplingMode>>,
    world_field: Option<Res<CausalWorldFieldResource>>,
    palette: Option<Res<ResponsePaletteResource>>,
    causal_env: Option<Res<CausalEnvResource>>,
    mut query: Query<&mut BuoyancyBodyComponent>,
) {
    let (time_secs, dt) = if let Some(c) = clock.as_deref() {
        (c.elapsed_secs, c.dt)
    } else if let Some(c) = sim_clock.as_deref() {
        (c.elapsed_secs() as f32, c.dt_secs() as f32)
    } else {
        (0.0, 1.0 / 120.0)
    };
    let mode = coupling.as_deref().copied().unwrap_or_default();
    let env_val = causal_env
        .as_deref()
        .map_or_else(ResponseEnv::default, |e| e.0);
    let cards = if world_field.is_some()
        && !matches!(mode, CausalFluidCouplingMode::SurfaceSamplerOnly)
    {
        palette.as_deref().map_or_else(
            || ResponsePaletteResource::cached_default().gpu_cards(),
            ResponsePaletteResource::gpu_cards,
        )
    } else {
        &[]
    };

    for mut body in &mut query {
        let BuoyancyBodyComponent {
            config,
            state,
            last_outcome,
        } = &mut *body;

        let use_wf = match (mode, world_field.as_deref()) {
            (CausalFluidCouplingMode::PreferWorldField { base_ground_y }, Some(wf)) => {
                Some((wf, base_ground_y))
            }
            (CausalFluidCouplingMode::WorldFieldWithFallback { base_ground_y }, Some(wf)) => {
                let coord = wf.0.world_to_cell(state.position);
                let ground_coord = wf.0.world_to_cell(Vec3::new(
                    state.position.x,
                    base_ground_y,
                    state.position.z,
                ));
                wf.0.get_cell(coord)
                    .or_else(|| wf.0.get_cell(ground_coord))
                    .filter(|c| c.water_depth_m() > 0.0)
                    .map(|_| (wf, base_ground_y))
            }
            _ => None,
        };

        if let Some((wf, base_ground_y)) = use_wf {
            let sampler = CausalWorldFluidSampler::new(&wf.0, cards, env_val, base_ground_y);
            let saved_drag = config.drag;
            let saved_density = config.fluid_density;
            let coord = wf.0.world_to_cell(state.position);
            if let Some(cell) = wf.0.get_cell(coord)
                && let Some(card) = cards
                    .get(usize::from(cell.response_palette_id()))
                    .or_else(|| cards.first())
            {
                let causal_drag = evaluate_causal_fluid_drag(card, cell, &env_val);
                config.drag *= causal_drag.fluid_drag_multiplier;
                config.fluid_density = causal_drag.effective_fluid_density_kg_m3;
            }
            *last_outcome = step_pontoon_buoyancy(config, state, &sampler, time_secs, dt);
            config.drag = saved_drag;
            config.fluid_density = saved_density;
        } else if let Some(fluid) = fluid.as_deref() {
            *last_outcome =
                step_pontoon_buoyancy(config, state, fluid.sampler.as_ref(), time_secs, dt);
        }
    }
}

/// ECS system stepping all [`SwimmingActorComponent`] entities against [`FluidSurfaceResource`]
/// and (when enabled by [`CausalFluidCouplingMode`]) [`CausalWorldFieldResource`].
#[allow(clippy::too_many_arguments)]
pub fn step_fluid_swimming_system(
    clock: Option<Res<FluidEcsClock>>,
    sim_clock: Option<Res<crate::clock::SimClock>>,
    fluid: Option<Res<FluidSurfaceResource>>,
    coupling: Option<Res<CausalFluidCouplingMode>>,
    world_field: Option<Res<CausalWorldFieldResource>>,
    palette: Option<Res<ResponsePaletteResource>>,
    causal_env: Option<Res<CausalEnvResource>>,
    mut query: Query<&mut SwimmingActorComponent>,
) {
    let (time_secs, dt) = if let Some(c) = clock.as_deref() {
        (c.elapsed_secs, c.dt)
    } else if let Some(c) = sim_clock.as_deref() {
        (c.elapsed_secs() as f32, c.dt_secs() as f32)
    } else {
        (0.0, 1.0 / 120.0)
    };
    let mode = coupling.as_deref().copied().unwrap_or_default();
    let env_val = causal_env
        .as_deref()
        .map_or_else(ResponseEnv::default, |e| e.0);
    let cards = if world_field.is_some()
        && !matches!(mode, CausalFluidCouplingMode::SurfaceSamplerOnly)
    {
        palette.as_deref().map_or_else(
            || ResponsePaletteResource::cached_default().gpu_cards(),
            ResponsePaletteResource::gpu_cards,
        )
    } else {
        &[]
    };

    for mut actor in &mut query {
        let SwimmingActorComponent {
            config,
            state,
            input,
            last_outcome,
        } = &mut *actor;

        let use_wf = match (mode, world_field.as_deref()) {
            (CausalFluidCouplingMode::PreferWorldField { base_ground_y }, Some(wf)) => {
                Some((wf, base_ground_y))
            }
            (CausalFluidCouplingMode::WorldFieldWithFallback { base_ground_y }, Some(wf)) => {
                let coord = wf.0.world_to_cell(state.position);
                let ground_coord = wf.0.world_to_cell(Vec3::new(
                    state.position.x,
                    base_ground_y,
                    state.position.z,
                ));
                wf.0.get_cell(coord)
                    .or_else(|| wf.0.get_cell(ground_coord))
                    .filter(|c| c.water_depth_m() > 0.0)
                    .map(|_| (wf, base_ground_y))
            }
            _ => None,
        };

        if let Some((wf, base_ground_y)) = use_wf {
            let sampler = CausalWorldFluidSampler::new(&wf.0, cards, env_val, base_ground_y);
            *last_outcome = step_swimming(config, state, input, &sampler, time_secs, dt);
        } else if let Some(fluid) = fluid.as_deref() {
            *last_outcome =
                step_swimming(config, state, input, fluid.sampler.as_ref(), time_secs, dt);
        }
    }
}

/// Optional two-way wake coupling: injects submerged buoyant body planar velocity impulses into
/// [`WorldFieldCell32::flow_xz`] at the body's cell coordinate.
pub fn step_fluid_wake_to_world_field_system(
    world_field: Option<ResMut<CausalWorldFieldResource>>,
    query: Query<&BuoyancyBodyComponent>,
) {
    let Some(mut wf) = world_field else {
        return;
    };
    if wf.0.chunks.is_empty() {
        return;
    }
    let epoch = wf.0.epoch;
    for body in &query {
        if body.last_outcome.submerged_fraction <= 0.05 {
            continue;
        }
        let vx = body.state.linear_velocity.x;
        let vz = body.state.linear_velocity.z;
        if vx.hypot(vz) <= 0.05 {
            continue;
        }
        let coord = wf.0.world_to_cell(body.state.position);
        if let Some(mut cell) = wf.0.get_cell(coord).copied()
            && cell.water_depth_m() > 0.01
        {
            let [fx, fz] = cell.flow_xz();
            let blend = 0.05 * body.last_outcome.submerged_fraction.clamp(0.0, 1.0);
            cell.set_flow_xz(fx + (vx - fx) * blend, fz + (vz - fz) * blend);
            cell.mark_dirty(DIRTY_HYDRO, epoch);
            wf.0.set_cell(coord, cell);
        }
    }
}

/// Single-dispatch coupled fluid ECS system (buoyancy + swimming + wake feedback) with
/// an early-exit fast path when no fluid entities exist.
#[allow(clippy::too_many_arguments)]
pub fn step_fluid_coupled_system(
    clock: Option<Res<FluidEcsClock>>,
    sim_clock: Option<Res<crate::clock::SimClock>>,
    fluid: Option<Res<FluidSurfaceResource>>,
    coupling: Option<Res<CausalFluidCouplingMode>>,
    mut world_field: Option<ResMut<CausalWorldFieldResource>>,
    palette: Option<Res<ResponsePaletteResource>>,
    causal_env: Option<Res<CausalEnvResource>>,
    mut body_q: Query<&mut BuoyancyBodyComponent>,
    mut swim_q: Query<&mut SwimmingActorComponent>,
) {
    if body_q.is_empty() && swim_q.is_empty() {
        return;
    }
    let (time_secs, dt) = if let Some(c) = clock.as_deref() {
        (c.elapsed_secs, c.dt)
    } else if let Some(c) = sim_clock.as_deref() {
        (c.elapsed_secs() as f32, c.dt_secs() as f32)
    } else {
        (0.0, 1.0 / 120.0)
    };
    let mode = coupling.as_deref().copied().unwrap_or_default();
    let env_val = causal_env
        .as_deref()
        .map_or_else(ResponseEnv::default, |e| e.0);
    let cards = if world_field.is_some()
        && !matches!(mode, CausalFluidCouplingMode::SurfaceSamplerOnly)
    {
        palette.as_deref().map_or_else(
            || ResponsePaletteResource::cached_default().gpu_cards(),
            ResponsePaletteResource::gpu_cards,
        )
    } else {
        &[]
    };

    if let Some(wf) = world_field.as_deref() {
        for mut body in &mut body_q {
            let BuoyancyBodyComponent {
                config,
                state,
                last_outcome,
            } = &mut *body;
            let base_ground_opt = match mode {
                CausalFluidCouplingMode::PreferWorldField { base_ground_y } => Some(base_ground_y),
                CausalFluidCouplingMode::WorldFieldWithFallback { base_ground_y } => {
                    let coord = wf.0.world_to_cell(state.position);
                    let ground_coord = wf.0.world_to_cell(Vec3::new(
                        state.position.x,
                        base_ground_y,
                        state.position.z,
                    ));
                    wf.0.get_cell(coord)
                        .or_else(|| wf.0.get_cell(ground_coord))
                        .filter(|c| c.water_depth_m() > 0.0)
                        .map(|_| base_ground_y)
                }
                CausalFluidCouplingMode::SurfaceSamplerOnly => None,
            };
            if let Some(base_ground_y) = base_ground_opt {
                let sampler = CausalWorldFluidSampler::new(&wf.0, cards, env_val, base_ground_y);
                let saved_drag = config.drag;
                let saved_density = config.fluid_density;
                let coord = wf.0.world_to_cell(state.position);
                if let Some(cell) = wf.0.get_cell(coord)
                    && let Some(card) = cards
                        .get(usize::from(cell.response_palette_id()))
                        .or_else(|| cards.first())
                {
                    let causal_drag = evaluate_causal_fluid_drag(card, cell, &env_val);
                    config.drag *= causal_drag.fluid_drag_multiplier;
                    config.fluid_density = causal_drag.effective_fluid_density_kg_m3;
                }
                *last_outcome = step_pontoon_buoyancy(config, state, &sampler, time_secs, dt);
                config.drag = saved_drag;
                config.fluid_density = saved_density;
            } else if let Some(fluid) = fluid.as_deref() {
                *last_outcome =
                    step_pontoon_buoyancy(config, state, fluid.sampler.as_ref(), time_secs, dt);
            }
        }
        for mut actor in &mut swim_q {
            let SwimmingActorComponent {
                config,
                state,
                input,
                last_outcome,
            } = &mut *actor;
            let base_ground_opt = match mode {
                CausalFluidCouplingMode::PreferWorldField { base_ground_y } => Some(base_ground_y),
                CausalFluidCouplingMode::WorldFieldWithFallback { base_ground_y } => {
                    let coord = wf.0.world_to_cell(state.position);
                    let ground_coord = wf.0.world_to_cell(Vec3::new(
                        state.position.x,
                        base_ground_y,
                        state.position.z,
                    ));
                    wf.0.get_cell(coord)
                        .or_else(|| wf.0.get_cell(ground_coord))
                        .filter(|c| c.water_depth_m() > 0.0)
                        .map(|_| base_ground_y)
                }
                CausalFluidCouplingMode::SurfaceSamplerOnly => None,
            };
            if let Some(base_ground_y) = base_ground_opt {
                let sampler = CausalWorldFluidSampler::new(&wf.0, cards, env_val, base_ground_y);
                *last_outcome = step_swimming(config, state, input, &sampler, time_secs, dt);
            } else if let Some(fluid) = fluid.as_deref() {
                *last_outcome =
                    step_swimming(config, state, input, fluid.sampler.as_ref(), time_secs, dt);
            }
        }
    } else if let Some(fluid) = fluid.as_deref() {
        for mut body in &mut body_q {
            let BuoyancyBodyComponent {
                config,
                state,
                last_outcome,
            } = &mut *body;
            *last_outcome =
                step_pontoon_buoyancy(config, state, fluid.sampler.as_ref(), time_secs, dt);
        }
        for mut actor in &mut swim_q {
            let SwimmingActorComponent {
                config,
                state,
                input,
                last_outcome,
            } = &mut *actor;
            *last_outcome =
                step_swimming(config, state, input, fluid.sampler.as_ref(), time_secs, dt);
        }
    }

    if let Some(ref mut wf) = world_field
        && !wf.0.chunks.is_empty()
    {
        let epoch = wf.0.epoch;
        for body in &body_q {
            if body.last_outcome.submerged_fraction <= 0.05 {
                continue;
            }
            let vx = body.state.linear_velocity.x;
            let vz = body.state.linear_velocity.z;
            if vx.hypot(vz) <= 0.05 {
                continue;
            }
            let coord = wf.0.world_to_cell(body.state.position);
            if let Some(mut cell) = wf.0.get_cell(coord).copied()
                && cell.water_depth_m() > 0.01
            {
                let [fx, fz] = cell.flow_xz();
                let blend = 0.05 * body.last_outcome.submerged_fraction.clamp(0.0, 1.0);
                cell.set_flow_xz(fx + (vx - fx) * blend, fz + (vz - fz) * blend);
                cell.mark_dirty(DIRTY_HYDRO, epoch);
                wf.0.set_cell(coord, cell);
            }
        }
    }
}

#[allow(clippy::type_complexity)]
type FluidBuoyancyParams = (
    Option<Res<'static, FluidEcsClock>>,
    Option<Res<'static, crate::clock::SimClock>>,
    Option<Res<'static, FluidSurfaceResource>>,
    Option<Res<'static, CausalFluidCouplingMode>>,
    Option<Res<'static, CausalWorldFieldResource>>,
    Option<Res<'static, ResponsePaletteResource>>,
    Option<Res<'static, CausalEnvResource>>,
    Query<'static, 'static, &'static mut BuoyancyBodyComponent>,
);

#[allow(clippy::type_complexity)]
type FluidSwimmingParams = (
    Option<Res<'static, FluidEcsClock>>,
    Option<Res<'static, crate::clock::SimClock>>,
    Option<Res<'static, FluidSurfaceResource>>,
    Option<Res<'static, CausalFluidCouplingMode>>,
    Option<Res<'static, CausalWorldFieldResource>>,
    Option<Res<'static, ResponsePaletteResource>>,
    Option<Res<'static, CausalEnvResource>>,
    Query<'static, 'static, &'static mut SwimmingActorComponent>,
);

struct FluidEcsRunners {
    buoyancy: CachedSystemRunner<FluidBuoyancyParams>,
    swimming: CachedSystemRunner<FluidSwimmingParams>,
}

impl FluidEcsRunners {
    fn new(world: &mut World) -> Self {
        Self {
            buoyancy: CachedSystemRunner::new(world),
            swimming: CachedSystemRunner::new(world),
        }
    }

    #[inline]
    fn step(&mut self, world: &mut World) {
        self.buoyancy
            .run_deferred_manual(
                world,
                |(clock, sim_clock, fluid, coupling, world_field, palette, causal_env, query)| {
                    step_fluid_buoyancy_system(
                        clock,
                        sim_clock,
                        fluid,
                        coupling,
                        world_field,
                        palette,
                        causal_env,
                        query,
                    );
                },
            )
            .expect("step_fluid_buoyancy_system params valid");
        self.swimming
            .run_deferred_manual(
                world,
                |(clock, sim_clock, fluid, coupling, world_field, palette, causal_env, query)| {
                    step_fluid_swimming_system(
                        clock,
                        sim_clock,
                        fluid,
                        coupling,
                        world_field,
                        palette,
                        causal_env,
                        query,
                    );
                },
            )
            .expect("step_fluid_swimming_system params valid");
    }
}

/// Standalone headless Bevy `0.20.1` ECS world for multi-pontoon buoyancy and swimming.
pub struct FluidEcsWorld {
    world: World,
    runners: FluidEcsRunners,
}

impl fmt::Debug for FluidEcsWorld {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FluidEcsWorld")
            .field("clock", &self.clock())
            .field("entities", &self.world.entities().len())
            .finish()
    }
}

impl Default for FluidEcsWorld {
    fn default() -> Self {
        Self::new(120, Box::new(FlatFluidSurface::default()))
    }
}

impl FluidEcsWorld {
    /// Construct a new headless [`FluidEcsWorld`] at `hz` with the supplied [`FluidSurfaceSampler`].
    #[must_use]
    pub fn new(hz: u32, sampler: Box<dyn FluidSurfaceSampler>) -> Self {
        let mut world = World::new();
        world.insert_resource(FluidEcsClock::new(hz));
        world.insert_resource(FluidSurfaceResource { sampler });
        world.insert_resource(CausalFluidCouplingMode::SurfaceSamplerOnly);

        let runners = FluidEcsRunners::new(&mut world);

        Self { world, runners }
    }

    /// Replace the active [`FluidSurfaceSampler`] backend.
    pub fn set_sampler(&mut self, sampler: Box<dyn FluidSurfaceSampler>) {
        self.world.resource_mut::<FluidSurfaceResource>().sampler = sampler;
    }

    #[must_use]
    pub fn clock(&self) -> FluidEcsClock {
        *self.world.resource::<FluidEcsClock>()
    }

    /// Spawn a buoyant rigid body (`Boat`, `Crate`, or `Ragdoll`).
    pub fn spawn_buoyant_body(&mut self, body: BuoyancyBodyComponent) -> Entity {
        self.world.spawn(body).id()
    }

    /// Spawn a swimming/wading actor.
    pub fn spawn_swimmer(&mut self, actor: SwimmingActorComponent) -> Entity {
        self.world.spawn(actor).id()
    }

    /// Advance the headless ECS world by one fixed tick.
    pub fn tick(&mut self) {
        self.world.increment_change_tick();
        let next_tick = {
            let mut clock = self.world.resource_mut::<FluidEcsClock>();
            clock.tick = clock.tick.saturating_add(1);
            clock.elapsed_secs = (clock.tick as f32) * clock.dt;
            clock.tick
        };
        if (next_tick & 0xFFFF) == 0 {
            self.world.check_change_ticks();
        }
        self.runners.step(&mut self.world);
    }

    /// Advance `count` fixed ticks.
    pub fn step_ticks(&mut self, count: u32) {
        for _ in 0..count {
            self.tick();
        }
    }

    #[must_use]
    pub fn body(&self, entity: Entity) -> Option<&BuoyancyBodyComponent> {
        self.world.get::<BuoyancyBodyComponent>(entity)
    }

    #[must_use]
    pub fn swimmer(&self, entity: Entity) -> Option<&SwimmingActorComponent> {
        self.world.get::<SwimmingActorComponent>(entity)
    }

    #[must_use]
    pub fn swimmer_mut(&mut self, entity: Entity) -> Option<&mut SwimmingActorComponent> {
        self.world
            .get_mut::<SwimmingActorComponent>(entity)
            .map(Mut::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use foreplay_physics::fluid_buoyancy::{FluidDomainKind, SineWaveFluidSurface};

    use super::*;

    #[test]
    fn headless_ecs_exceeds_10000_ticks_per_second() {
        let mut ecs = FluidEcsWorld::new(
            120,
            Box::new(SineWaveFluidSurface {
                mean_height: 0.0,
                amplitude: 0.25,
                wavelength: 14.0,
                angular_freq: 1.5,
                flow_velocity: Vec3::new(0.6, 0.0, 0.1),
            }),
        );

        let boat = ecs.spawn_buoyant_body(BuoyancyBodyComponent::boat_5_pontoon(Vec3::new(
            0.0, -0.35, 0.0,
        )));
        let crate_e = ecs.spawn_buoyant_body(BuoyancyBodyComponent::crate_body(Vec3::new(
            4.0, -0.40, 0.0,
        )));
        let rag = ecs.spawn_buoyant_body(BuoyancyBodyComponent::ragdoll_8_bone(Vec3::new(
            -4.0, -0.20, 0.0,
        )));
        let swimmer = ecs.spawn_swimmer(SwimmingActorComponent::new(
            Vec3::new(2.0, -0.25, 2.0),
            -2.5,
        ));
        if let Some(s) = ecs.swimmer_mut(swimmer) {
            s.input.move_dir = Vec3::new(1.0, 0.0, 0.25);
        }

        // Warmup
        ecs.step_ticks(200);

        let start = Instant::now();
        let ticks = 10_000_u32;
        ecs.step_ticks(ticks);
        let elapsed = start.elapsed();
        let tps = (ticks as f64) / elapsed.as_secs_f64().max(1e-9);

        assert!(
            tps >= 10_000.0,
            "expected >= 10,000 ticks/sec, measured {tps:.1} ticks/sec ({elapsed:?})"
        );

        let b = ecs.body(boat).expect("boat");
        let c = ecs.body(crate_e).expect("crate");
        let r = ecs.body(rag).expect("ragdoll");
        let s = ecs.swimmer(swimmer).expect("swimmer");
        assert!(b.state.position.is_finite() && b.last_outcome.buoyancy_force.y >= 0.0);
        assert!(c.state.position.is_finite());
        assert!(r.state.position.is_finite());
        assert_eq!(s.mode(), SwimmingMode::Swimming);
    }

    #[test]
    fn ecs_swimming_depth_hysteresis_and_deactivation_stack() {
        let mut ecs = FluidEcsWorld::new(
            60,
            Box::new(FlatFluidSurface {
                surface_height: 0.0,
                flow_velocity: Vec3::ZERO,
                domain: FluidDomainKind::LocalFluxPool,
            }),
        );
        let actor = ecs.spawn_swimmer(SwimmingActorComponent::new(
            Vec3::new(0.0, -0.2, 0.0),
            -1.35,
        ));
        ecs.tick();
        assert_eq!(ecs.swimmer(actor).unwrap().mode(), SwimmingMode::Wading);

        ecs.swimmer_mut(actor).unwrap().state.ground_height = -1.55;
        ecs.tick();
        assert_eq!(ecs.swimmer(actor).unwrap().mode(), SwimmingMode::Swimming);

        ecs.swimmer_mut(actor).unwrap().state.ground_height = -1.35;
        ecs.tick();
        assert_eq!(ecs.swimmer(actor).unwrap().mode(), SwimmingMode::Swimming);

        ecs.swimmer_mut(actor)
            .unwrap()
            .state
            .set_deactivation_stack(true);
        ecs.tick();
        assert_eq!(ecs.swimmer(actor).unwrap().mode(), SwimmingMode::Dry);
    }

    #[test]
    fn swimming_avatar_controller_transitions_wake_and_finite_motion() {
        let dt = 1.0 / 60.0;
        let surface_y = 0.0_f32;
        let mut avatar = SwimmingAvatarController::new(Vec3::new(0.0, 0.6, 0.0));

        // 1. Dry beach walking: Dry state, zero wake, no splash, eyes above water
        for _ in 0..30 {
            let fb = avatar.step(dt, Vec3::new(1.0, 0.0, 0.0), surface_y, 0.6, [0.0, 0.0]);
            assert_eq!(fb.state, SwimmingMode::Dry);
            assert_eq!(fb.wake_ripple_pos, None);
            assert_eq!(fb.wake_ripple_strength, 0.0);
            assert!(!fb.emit_wade_splash);
            assert!(!fb.eye_underwater);
            assert!(avatar.position.is_finite() && avatar.velocity.is_finite());
        }
        assert!(avatar.position.x > 0.5, "avatar should walk on dry beach");
        assert!(avatar.stride_phase > 0.0);

        // 2. Wading in 0.70 m shallow water: Wading state, emits wake ripples & wade splashes
        let mut saw_wade_wake = false;
        let mut saw_wade_splash = false;
        for _ in 0..90 {
            let fb = avatar.step(dt, Vec3::new(1.0, 0.0, 0.2), surface_y, -0.70, [0.3, 0.0]);
            assert_eq!(fb.state, SwimmingMode::Wading);
            assert!((fb.submersion_depth_m - 0.70).abs() < 0.05);
            assert!(!fb.eye_underwater);
            if fb.wake_ripple_pos.is_some() && fb.wake_ripple_strength > 0.05 {
                saw_wade_wake = true;
            }
            if fb.emit_wade_splash {
                saw_wade_splash = true;
            }
            assert!(avatar.position.is_finite() && avatar.velocity.is_finite());
        }
        assert!(saw_wade_wake, "wading avatar must emit wake ripples");
        assert!(
            saw_wade_splash,
            "wading avatar must emit footstep/entry wade splashes"
        );

        // 3. Hysteresis check: 1.38 m (< 1.45 m activation) stays Wading
        let fb_hyst_pre = avatar.step(dt, Vec3::X, surface_y, -1.38, [0.1, 0.0]);
        assert_eq!(fb_hyst_pre.state, SwimmingMode::Wading);

        // 4. Deep water (-3.0 m >= 1.45 m activation) -> Swimming with active surface wake
        let mut max_swim_wake = 0.0_f32;
        for _ in 0..60 {
            let fb = avatar.step(dt, Vec3::new(1.0, 0.0, 0.0), surface_y, -3.0, [0.2, 0.0]);
            assert_eq!(fb.state, SwimmingMode::Swimming);
            assert!(fb.wake_ripple_pos.is_some());
            max_swim_wake = max_swim_wake.max(fb.wake_ripple_strength);
            assert!(
                !fb.eye_underwater,
                "surface swimming keeps eyes above waterline"
            );
            assert!(avatar.position.is_finite() && avatar.velocity.is_finite());
        }
        assert!(max_swim_wake > 0.1, "swimming avatar must emit strong wake");

        // 5. Hysteresis retention: returning to 1.38 m (> 1.30 m deactivation) stays Swimming
        let fb_hyst_post = avatar.step(dt, Vec3::X, surface_y, -1.38, [0.0, 0.0]);
        assert_eq!(fb_hyst_post.state, SwimmingMode::Swimming);

        // 6. Diving underwater (`move_input.y = -1.0` in deep water): Diving + eye_underwater
        let mut saw_diving = false;
        let mut saw_eye_underwater = false;
        for _ in 0..90 {
            let fb = avatar.step(dt, Vec3::new(0.6, -1.0, 0.0), surface_y, -4.0, [0.1, 0.0]);
            if fb.state == SwimmingMode::Diving {
                saw_diving = true;
            }
            if fb.eye_underwater {
                saw_eye_underwater = true;
            }
            assert!(avatar.position.is_finite() && avatar.velocity.is_finite());
            assert!(
                avatar.position.y >= -4.0 - 1e-4,
                "avatar must not clip below seabed"
            );
        }
        assert!(
            saw_diving,
            "negative vertical input should transition to Diving"
        );
        assert!(
            saw_eye_underwater,
            "diving should submerge eyes below water surface"
        );

        // 7. Surfacing (`move_input.y = +1.0`): returns cleanly to Swimming with eyes above water
        for _ in 0..120 {
            let fb = avatar.step(dt, Vec3::new(0.4, 1.0, 0.0), surface_y, -4.0, [0.0, 0.0]);
            assert!(avatar.position.is_finite() && avatar.velocity.is_finite());
            assert!(fb.submersion_depth_m >= 0.0);
        }
        let fb_surfaced = avatar.step(dt, Vec3::new(0.4, 0.0, 0.0), surface_y, -4.0, [0.0, 0.0]);
        assert_eq!(fb_surfaced.state, SwimmingMode::Swimming);
        assert!(!fb_surfaced.eye_underwater);
    }

    #[test]
    fn fluid_world_field_water_depth_and_flow_coupling() {
        use foreplay_core::causal_field::{FieldCellCoord, ResponseCardId, WorldFieldCell32};

        let mut ecs = FluidEcsWorld::new(120, Box::new(FlatFluidSurface::default()));
        ecs.world
            .insert_resource(CausalFluidCouplingMode::PreferWorldField { base_ground_y: 0.0 });
        ecs.world
            .insert_resource(ResponsePaletteResource::default());
        ecs.world.insert_resource(CausalEnvResource::default());

        let mut wf = WorldField::new(2.0);
        for x in -4..=4 {
            for y in 0..=1 {
                for z in -4..=4 {
                    let mut cell = WorldFieldCell32::with_card(ResponseCardId::SeaFoamWater, 15.0);
                    cell.set_water_depth_m(2.5);
                    cell.set_flow_xz(2.0, -0.5);
                    wf.set_cell(FieldCellCoord { x, y, z }, cell);
                }
            }
        }
        ecs.world.insert_resource(CausalWorldFieldResource(wf));

        let boat = ecs.spawn_buoyant_body(BuoyancyBodyComponent::boat_5_pontoon(Vec3::new(
            0.0, 2.0, 0.0,
        )));
        let swimmer =
            ecs.spawn_swimmer(SwimmingActorComponent::new(Vec3::new(0.0, 2.35, 0.0), 0.0));

        ecs.step_ticks(240);

        let b = ecs.body(boat).expect("boat");
        assert!(b.last_outcome.buoyancy_force.y > 0.0);
        assert!(
            b.state.position.x > 0.2
                && b.state.position.z < -0.1
                && b.state.linear_velocity.x > 0.15,
            "boat should advect along WorldField flow_xz: pos={:?}, vel={:?}",
            b.state.position,
            b.state.linear_velocity
        );

        let s = ecs.swimmer(swimmer).expect("swimmer");
        assert_eq!(s.mode(), SwimmingMode::Swimming);
        assert!(s.state.position.x > 0.05);
    }

    #[test]
    fn turn_yaw_toward_is_o1_and_finite_guarded() {
        assert_eq!(wrap_angle_pi(0.0), 0.0);
        for x in [PI, -PI, 1.5e8_f32, -1.5e8_f32] {
            let w = wrap_angle_pi(x);
            assert!(w.is_finite() && (-PI..=PI).contains(&w), "x={x}, w={w}");
        }
        assert_eq!(wrap_angle_pi(f32::INFINITY), 0.0);
        assert_eq!(wrap_angle_pi(f32::NEG_INFINITY), 0.0);
        assert_eq!(wrap_angle_pi(f32::NAN), 0.0);

        // Non-hang O(1) checks on extreme finite and non-finite yaw values.
        let dir = Vec3::new(1.0, 0.0, 0.0);
        for extreme in [1.5e8_f32, -1.5e8_f32] {
            let out = turn_yaw_toward(extreme, dir, 0.05, 180.0, 1.0 / 60.0);
            assert!(out.is_finite(), "extreme={extreme}, out={out}");
        }
        assert_eq!(
            turn_yaw_toward(f32::INFINITY, dir, 0.05, 180.0, 1.0 / 60.0),
            0.0
        );
        assert_eq!(
            turn_yaw_toward(f32::NEG_INFINITY, dir, 0.05, 180.0, 1.0 / 60.0),
            0.0
        );
        assert_eq!(turn_yaw_toward(f32::NAN, dir, 0.05, 180.0, 1.0 / 60.0), 0.0);

        // Shortest-arc wrap across +/-PI and non-finite input resilience.
        let toward_neg = turn_yaw_toward(3.0, Vec3::new(-1.0, 0.0, -0.14), 0.05, 180.0, 0.1);
        assert!(
            toward_neg > 3.0,
            "expected positive shortest-arc turn across +PI, got {toward_neg}"
        );
        let toward_pos = turn_yaw_toward(-3.0, Vec3::new(-1.0, 0.0, 0.14), 0.05, 180.0, 0.1);
        assert!(
            toward_pos < -3.0,
            "expected negative shortest-arc turn across -PI, got {toward_pos}"
        );
        assert_eq!(
            turn_yaw_toward(1.0, Vec3::new(f32::NAN, 0.0, 1.0), 0.05, 180.0, 0.1),
            1.0
        );
        assert_eq!(turn_yaw_toward(1.0, dir, 0.05, 180.0, f32::NAN), 1.0);
        assert_eq!(turn_yaw_toward(1.0, dir, 0.05, 180.0, -0.1), 1.0);

        // End-to-end avatar controller survives extreme/non-finite yaw in Dry & Wading modes.
        for yaw in [1.5e8_f32, -1.5e8_f32, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let mut dry_avatar = SwimmingAvatarController::new(Vec3::new(0.0, 0.5, 0.0));
            dry_avatar.yaw = yaw;
            dry_avatar.step(1.0 / 60.0, Vec3::X, 0.0, 0.5, [0.0, 0.0]);
            assert!(dry_avatar.yaw.is_finite(), "dry yaw={yaw} -> {}", dry_avatar.yaw);

            let mut wade_avatar = SwimmingAvatarController::new(Vec3::new(0.0, -0.6, 0.0));
            wade_avatar.yaw = yaw;
            wade_avatar.step(1.0 / 60.0, Vec3::X, 0.0, -0.6, [0.0, 0.0]);
            assert!(wade_avatar.yaw.is_finite(), "wade yaw={yaw} -> {}", wade_avatar.yaw);
        }
    }
}
