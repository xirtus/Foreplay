// SPDX-License-Identifier: MPL-2.0
//! Headless Multi-Pontoon Spherical-Cap Buoyancy & Swimming Hysteresis (`MPL-2.0`).
//!
//! Clean-room Rust port of `BP_FluxBuoyancyComponent` (`DA_BuoyancyBoat`,
//! `DA_BuoyancyCrate`, `DA_BuoyancyRagdoll`) and `BP_FluxSwimmingComponent`:
//! - Exact analytical sphere-under-plane submerged cap volume
//!   $V(h) = \frac{\pi h^2 (3R - h)}{3}$ for $h \in [0, 2R]$.
//! - Anisotropic body-local directional drag (`map_resistance`) with optional
//!   quadratic velocity damping (`-area * drag * v * |v|`) or linear-in-`v`
//!   FluidFlux `AreaInFluid` drag.
//! - Wading / Swimming / Diving state machine with `1.45 m` / `1.30 m` depth
//!   hysteresis so characters at chest depth never flicker between modes.

use std::f32::consts::{PI, TAU};

use bevy_math::{EulerRot, Mat4, Quat, Vec3};
use foreplay_core::causal_field::{
    ActiveTier, DIRTY_HYDRO, ResponseCardGpu128, ResponseCardId, ResponseEnv, ResponseEvaluation,
    WorldField, WorldFieldCell32,
};
use serde::{Deserialize, Serialize};

/// Standard seawater density in `kg/m^3`.
pub const DEFAULT_SEAWATER_DENSITY_KG_M3: f32 = 1025.0;

/// Standard freshwater density in `kg/m^3`.
pub const DEFAULT_FRESHWATER_DENSITY_KG_M3: f32 = 1000.0;

/// Standard gravitational acceleration in `m/s^2`.
pub const DEFAULT_GRAVITY_M_S2: f32 = 9.81;

// ============================================================================
// 1. Analytical Sphere-Cap Submerged Volume & Area
// ============================================================================

/// Full sphere volume $\frac{4}{3} \pi R^3$ in `m^3`.
#[inline]
#[must_use]
pub fn sphere_volume(radius: f32) -> f32 {
    let r = radius.max(0.0);
    (4.0 / 3.0) * PI * r * r * r
}

/// Analytical submerged spherical-cap volume $V = \frac{\pi h^2 (3R - h)}{3}$
/// where `submerged_height = h` is measured upward from the bottom of the sphere
/// (`0.0` = dry, `2R` = fully submerged).
#[inline]
#[must_use]
pub fn sphere_cap_submerged_volume(submerged_height: f32, radius: f32) -> f32 {
    if !radius.is_finite() || radius <= 0.0 || !submerged_height.is_finite() {
        return 0.0;
    }
    let h = submerged_height.clamp(0.0, 2.0 * radius);
    if h <= 0.0 {
        return 0.0;
    }
    if h >= 2.0 * radius {
        return sphere_volume(radius);
    }
    PI * h * h * (3.0 * radius - h) / 3.0
}

/// Analytical submerged volume given signed plane distance
/// `plane_distance = sphere_center_y - fluid_surface_y` (matches FluidFlux
/// `GetSphereUnderPlaneVolume`: `<= -R` is full sphere, `>= R` is `0.0`).
#[inline]
#[must_use]
pub fn sphere_under_plane_volume(plane_distance: f32, radius: f32) -> f32 {
    if !plane_distance.is_finite() || !radius.is_finite() || radius <= 0.0 {
        return 0.0;
    }
    sphere_cap_submerged_volume(radius - plane_distance, radius)
}

/// Wetted circular horizontal cross-section area $\pi (2Rh - h^2)$ at the
/// waterline for `h <= R`, saturating at $\pi R^2$ once past the equator
/// (plus FluidFlux `V^(2/3)` projected drag area helper).
#[inline]
#[must_use]
pub fn sphere_push_area(submerged_height: f32, radius: f32) -> f32 {
    if !radius.is_finite() || radius <= 0.0 || !submerged_height.is_finite() {
        return 0.0;
    }
    let h = submerged_height.clamp(0.0, 2.0 * radius);
    if h <= 0.0 {
        return 0.0;
    }
    if h >= radius {
        PI * radius * radius
    } else {
        PI * h * (2.0 * radius - h)
    }
}

/// FluidFlux `AreaInFluid = VolumeInFluid^(2/3)` approximation from
/// `BP_FluxBuoyancyComponent::UpdateBuoyancy`.
#[inline]
#[must_use]
pub fn fluidflux_area_in_fluid(submerged_volume: f32) -> f32 {
    if !submerged_volume.is_finite() || submerged_volume <= 0.0 {
        return 0.0;
    }
    submerged_volume.powf(2.0 / 3.0)
}

// ============================================================================
// 2. Headless Fluid Surface Sampling Contract
// ============================================================================

/// Dominant fluid simulation domain at a sampled world location.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FluidDomainKind {
    #[default]
    Ocean,
    River,
    LocalFluxPool,
}

/// Headless fluid surface query output consumed by buoyancy, swimming, and ECS.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FluidSample {
    /// World-space water surface elevation (`+Y` up) in meters.
    pub surface_height: f32,
    /// Unit surface normal (`+Y` on still water).
    pub normal: Vec3,
    /// Fluid current / orbital velocity in `m/s`.
    pub flow_velocity: Vec3,
    /// Surface foam / turbulence density in `[0.0, 1.0]`.
    pub foam_density: f32,
    /// Dominant fluid domain.
    pub domain: FluidDomainKind,
}

impl Default for FluidSample {
    fn default() -> Self {
        Self {
            surface_height: 0.0,
            normal: Vec3::Y,
            flow_velocity: Vec3::ZERO,
            foam_density: 0.0,
            domain: FluidDomainKind::Ocean,
        }
    }
}

/// Pure-Rust, zero-rendering trait for sampling a fluid surface in headless physics/ECS.
pub trait FluidSurfaceSampler: std::fmt::Debug + Send + Sync {
    /// Sample fluid surface elevation, normal, current velocity, and foam at `world_pos` and `time_secs`.
    fn sample_fluid(&self, world_pos: Vec3, time_secs: f32) -> FluidSample;
}

/// CausalField-derived hydrodynamic drag and effective fluid density extracted from a
/// [`ResponseCardGpu128`] + [`WorldFieldCell32`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CausalFluidDragSample {
    pub evaluation: ResponseEvaluation,
    /// Hydrodynamic drag multiplier driven by `fluid_like` + `wet_cohesive` experts and `q_damp`.
    pub fluid_drag_multiplier: f32,
    /// Linear viscous damping scale for settling in fluid / wet slush.
    pub viscous_damping_scale: f32,
    /// Effective fluid density (`kg/m^3`), smoothly scaling from fresh water to dense wet slush.
    pub effective_fluid_density_kg_m3: f32,
}

/// Evaluates fluid and viscous drag parameters directly from a CausalField [`ResponseCardGpu128`]
/// and [`WorldFieldCell32`].
#[must_use]
pub fn evaluate_causal_fluid_drag(
    card: &ResponseCardGpu128,
    cell: &WorldFieldCell32,
    env: &ResponseEnv,
) -> CausalFluidDragSample {
    let evaluation = card.evaluate(cell, env);
    let w_cohesive = evaluation.constitutive_weights[2];
    let w_fluid = evaluation.constitutive_weights[3];
    let liq = cell.liquid_fraction().clamp(0.0, 1.0);
    let fluid_drag_multiplier =
        (0.35 + 1.15 * w_fluid + 2.40 * w_cohesive + 0.25 * evaluation.q_damp).clamp(0.1, 8.0);
    let viscous_damping_scale = (0.5
        + 0.22 * evaluation.q_damp * (0.25 + 0.75 * w_cohesive)
        + 3.0 * w_cohesive * (1.0 - 0.35 * liq))
        .clamp(0.25, 6.0);
    let effective_fluid_density_kg_m3 =
        DEFAULT_FRESHWATER_DENSITY_KG_M3 * (1.0 + 0.25 * w_cohesive + 0.025 * w_fluid);

    CausalFluidDragSample {
        evaluation,
        fluid_drag_multiplier,
        viscous_damping_scale,
        effective_fluid_density_kg_m3,
    }
}

/// [`FluidSurfaceSampler`] backed by a CausalField [`WorldField`] and [`ResponseCardGpu128`] palette.
#[derive(Clone, Copy, Debug)]
pub struct CausalWorldFluidSampler<'a> {
    pub field: &'a WorldField,
    pub cards: &'a [ResponseCardGpu128],
    pub env: ResponseEnv,
    pub base_ground_y: f32,
}

impl<'a> CausalWorldFluidSampler<'a> {
    /// Creates a new sampler reading fluid depth, flow velocity, and response cards from `field`.
    #[must_use]
    pub fn new(
        field: &'a WorldField,
        cards: &'a [ResponseCardGpu128],
        env: ResponseEnv,
        base_ground_y: f32,
    ) -> Self {
        Self {
            field,
            cards,
            env,
            base_ground_y,
        }
    }

    /// Queries both the [`FluidSample`] and [`CausalFluidDragSample`] at `world_pos`.
    #[must_use]
    pub fn sample_fluid_and_drag(
        &self,
        world_pos: Vec3,
    ) -> (FluidSample, Option<CausalFluidDragSample>) {
        let coord = self.field.world_to_cell(world_pos);
        if let Some(cell) = self.field.get_cell(coord) {
            let [fx, fz] = cell.flow_xz();
            let depth = cell.water_depth_m();
            let card_idx = usize::from(cell.response_palette_id());
            let drag = self
                .cards
                .get(card_idx)
                .or_else(|| self.cards.first())
                .map(|c| evaluate_causal_fluid_drag(c, cell, &self.env));
            let sample = FluidSample {
                surface_height: self.base_ground_y + depth,
                normal: Vec3::Y,
                flow_velocity: Vec3::new(fx, 0.0, fz),
                foam_density: (cell.liquid_fraction() * 0.5).clamp(0.0, 1.0),
                domain: FluidDomainKind::LocalFluxPool,
            };
            (sample, drag)
        } else {
            (
                FluidSample {
                    surface_height: self.base_ground_y,
                    normal: Vec3::Y,
                    flow_velocity: Vec3::ZERO,
                    foam_density: 0.0,
                    domain: FluidDomainKind::LocalFluxPool,
                },
                None,
            )
        }
    }
}

impl FluidSurfaceSampler for CausalWorldFluidSampler<'_> {
    fn sample_fluid(&self, world_pos: Vec3, _time_secs: f32) -> FluidSample {
        self.sample_fluid_and_drag(world_pos).0
    }
}

/// Simple flat-plane fluid surface for deterministic headless unit tests & benchmarks.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlatFluidSurface {
    pub surface_height: f32,
    pub flow_velocity: Vec3,
    pub domain: FluidDomainKind,
}

impl Default for FlatFluidSurface {
    fn default() -> Self {
        Self {
            surface_height: 0.0,
            flow_velocity: Vec3::ZERO,
            domain: FluidDomainKind::LocalFluxPool,
        }
    }
}

impl FluidSurfaceSampler for FlatFluidSurface {
    #[inline]
    fn sample_fluid(&self, _world_pos: Vec3, _time_secs: f32) -> FluidSample {
        FluidSample {
            surface_height: self.surface_height,
            normal: Vec3::Y,
            flow_velocity: self.flow_velocity,
            foam_density: 0.0,
            domain: self.domain,
        }
    }
}

/// Deterministic traveling sinusoidal swell sampler for pure-headless wave-response tests.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SineWaveFluidSurface {
    pub mean_height: f32,
    pub amplitude: f32,
    pub wavelength: f32,
    pub angular_freq: f32,
    pub flow_velocity: Vec3,
}

impl Default for SineWaveFluidSurface {
    fn default() -> Self {
        Self {
            mean_height: 0.0,
            amplitude: 0.35,
            wavelength: 12.0,
            angular_freq: 1.8,
            flow_velocity: Vec3::new(0.4, 0.0, 0.0),
        }
    }
}

impl FluidSurfaceSampler for SineWaveFluidSurface {
    #[inline]
    fn sample_fluid(&self, world_pos: Vec3, time_secs: f32) -> FluidSample {
        let k = (2.0 * PI) / self.wavelength.max(0.1);
        let phase = k * world_pos.x - self.angular_freq * time_secs;
        let (s, c) = phase.sin_cos();
        let slope_x = self.amplitude * k * c;
        FluidSample {
            surface_height: self.mean_height + self.amplitude * s,
            normal: Vec3::new(-slope_x, 1.0, 0.0).normalize_or_zero(),
            flow_velocity: self.flow_velocity,
            foam_density: (s * 0.5 + 0.5) * 0.25,
            domain: FluidDomainKind::Ocean,
        }
    }
}

// ============================================================================
// 3. Multi-Pontoon Buoyancy Solver (BP_FluxBuoyancyComponent)
// ============================================================================

/// Single spherical pontoon / bone probe (`BS_FluxBuoyancyPontoon`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BuoyancyPontoon {
    /// Optional skeletal bone / socket identifier (`"None"` for rigid hull pontoons).
    pub socket: String,
    /// Offset in local body/bone space (meters, `+Y` up).
    pub offset: Vec3,
    /// Pontoon sphere radius (meters).
    pub radius: f32,
    /// Relative Archimedes buoyancy weight (default `1.0`).
    pub density_weight: f32,
    /// Relative hydrodynamic drag weight (default `1.0`).
    pub drag_weight: f32,
}

impl BuoyancyPontoon {
    #[must_use]
    pub fn rigid(offset: Vec3, radius: f32) -> Self {
        Self {
            socket: String::new(),
            offset,
            radius,
            density_weight: 1.0,
            drag_weight: 1.0,
        }
    }

    #[must_use]
    pub fn bone(socket: impl Into<String>, offset: Vec3, radius: f32) -> Self {
        Self {
            socket: socket.into(),
            offset,
            radius,
            density_weight: 1.0,
            drag_weight: 1.0,
        }
    }
}

/// Buoyancy preset / DataAsset configuration (`PDA_FluxBuoyancyData`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BuoyancyConfig {
    /// Spherical pontoons distributed across the hull or skeleton.
    pub pontoons: Vec<BuoyancyPontoon>,
    /// Nominal body-to-fluid relative density factor (`0.24` boat, `0.8` crate/ragdoll).
    pub body_density: f32,
    /// Fluid density in `kg/m^3` (`1025.0` seawater, `1000.0` freshwater).
    pub fluid_density: f32,
    /// Gravity acceleration magnitude in `m/s^2`.
    pub gravity: f32,
    /// Global drag coefficient scalar (`0.1` boat, `0.005` crate, `0.017` ragdoll).
    pub drag: f32,
    /// Anisotropic local-space drag multipliers `[forward_x, vertical_y, lateral_z]`.
    pub drag_axes: Vec3,
    /// Whether to use quadratic velocity drag `v * |v|` (true) or linear FluidFlux drag (false).
    pub quadratic_drag: bool,
    /// Fluid current coupling scale (`DataAsset.Current`, default `1.0`).
    pub current_scale: f32,
    /// Angular damping applied when submerged.
    pub angular_drag: f32,
    /// Reference data-asset mass in `kg`.
    pub reference_mass: f32,
    /// Local center of mass offset in meters.
    pub center_of_mass: Vec3,
}

impl Default for BuoyancyConfig {
    fn default() -> Self {
        Self::crate_preset()
    }
}

impl BuoyancyConfig {
    /// `DA_BuoyancyBoat` 5-pontoon boat preset converted from UE cm to Foreplay meters (`+Y` up).
    #[must_use]
    pub fn boat_5_pontoon() -> Self {
        let mut center = BuoyancyPontoon::rigid(Vec3::new(-0.30, 0.50, 0.0), 1.20);
        center.density_weight = 0.05;
        center.drag_weight = 0.5;
        Self {
            pontoons: vec![
                BuoyancyPontoon::rigid(Vec3::new(1.10, 0.50, 0.60), 0.70),
                BuoyancyPontoon::rigid(Vec3::new(-1.90, 0.50, 0.80), 0.70),
                BuoyancyPontoon::rigid(Vec3::new(1.15, 0.50, -0.60), 0.70),
                BuoyancyPontoon::rigid(Vec3::new(-1.90, 0.50, -0.80), 0.70),
                center,
            ],
            body_density: 0.24,
            fluid_density: DEFAULT_SEAWATER_DENSITY_KG_M3,
            gravity: DEFAULT_GRAVITY_M_S2,
            drag: 0.1,
            drag_axes: Vec3::new(0.15, 1.0, 0.5),
            quadratic_drag: true,
            current_scale: 1.0,
            angular_drag: 1.8,
            reference_mass: 6108.93,
            center_of_mass: Vec3::new(-0.3823, 0.50, 0.0),
        }
    }

    /// `DA_BuoyancyCrate` single-pontoon crate preset converted from UE cm to meters.
    #[must_use]
    pub fn crate_preset() -> Self {
        Self {
            pontoons: vec![BuoyancyPontoon::rigid(Vec3::new(0.0, 0.05, 0.0), 0.70)],
            body_density: 0.8,
            fluid_density: DEFAULT_FRESHWATER_DENSITY_KG_M3,
            gravity: DEFAULT_GRAVITY_M_S2,
            drag: 0.005,
            drag_axes: Vec3::ONE,
            quadratic_drag: true,
            current_scale: 1.0,
            angular_drag: 1.2,
            reference_mass: 1436.75,
            center_of_mass: Vec3::ZERO,
        }
    }

    /// 8-corner wooden crate preset (`BP_FluxCrate_C`) with overlapping upper/lower corner
    /// spherical pontoons for smooth waterline righting torque and bobbing across arbitrary scales.
    #[must_use]
    pub fn crate_8_corner(half_extents: Vec3) -> Self {
        let hx_raw = if half_extents.x.is_finite() {
            half_extents.x.abs().max(0.1)
        } else {
            0.5
        };
        let hy_raw = if half_extents.y.is_finite() {
            half_extents.y.abs().max(0.1)
        } else {
            0.5
        };
        let hz_raw = if half_extents.z.is_finite() {
            half_extents.z.abs().max(0.1)
        } else {
            0.5
        };

        let hx = hx_raw * 0.76;
        let hy = hy_raw * 0.52;
        let hz = hz_raw * 0.76;
        let avg_h = (hx_raw + hy_raw + hz_raw) / 3.0;
        // Radius exceeds `hy` so upper & lower corner spheres overlap across the waterline with no deadband.
        let r = (0.68 * avg_h).max(0.58 * hy_raw);

        let mut pontoons = Vec::with_capacity(8);
        for sx in [-1.0_f32, 1.0] {
            for sy in [-1.0_f32, 1.0] {
                for sz in [-1.0_f32, 1.0] {
                    pontoons.push(BuoyancyPontoon::rigid(
                        Vec3::new(sx * hx, sy * hy, sz * hz),
                        r,
                    ));
                }
            }
        }

        let total_vol = 8.0 * sphere_volume(r);
        let body_density = 0.52;
        let fluid_density = DEFAULT_SEAWATER_DENSITY_KG_M3;
        let reference_mass = (total_vol * fluid_density * body_density).max(1.0);
        let avg_side = avg_h * 2.0;

        Self {
            pontoons,
            body_density,
            fluid_density,
            gravity: DEFAULT_GRAVITY_M_S2,
            drag: 0.42,
            drag_axes: Vec3::new(0.9, 1.35, 0.9),
            quadratic_drag: true,
            current_scale: 1.0,
            angular_drag: (1.1 * avg_side * avg_side).clamp(0.15, 2.5),
            reference_mass,
            center_of_mass: Vec3::new(0.0, -0.16 * hy_raw, 0.0),
        }
    }

    /// `DA_BuoyancyRagdoll` 8-bone skeletal pontoon preset converted from UE cm to meters.
    #[must_use]
    pub fn ragdoll_8_bone() -> Self {
        Self {
            pontoons: vec![
                BuoyancyPontoon::bone("spine_02", Vec3::ZERO, 0.40),
                BuoyancyPontoon::bone("neck_01", Vec3::new(0.0, 0.10, 0.0), 0.30),
                BuoyancyPontoon::bone("lowerarm_l", Vec3::ZERO, 0.17),
                BuoyancyPontoon::bone("lowerarm_r", Vec3::ZERO, 0.17),
                BuoyancyPontoon::bone("thigh_l", Vec3::ZERO, 0.205),
                BuoyancyPontoon::bone("thigh_r", Vec3::ZERO, 0.205),
                BuoyancyPontoon::bone("calf_l", Vec3::ZERO, 0.18),
                BuoyancyPontoon::bone("calf_r", Vec3::ZERO, 0.18),
            ],
            body_density: 0.8,
            fluid_density: DEFAULT_FRESHWATER_DENSITY_KG_M3,
            gravity: DEFAULT_GRAVITY_M_S2,
            drag: 0.017,
            drag_axes: Vec3::new(0.5, 1.0, 0.5),
            quadratic_drag: true,
            current_scale: 1.0,
            angular_drag: 1.5,
            reference_mass: 543.37,
            center_of_mass: Vec3::ZERO,
        }
    }
}

/// Rigid-body kinematic state for multi-pontoon buoyancy integration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigidBuoyancyState {
    pub position: Vec3,
    pub rotation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    pub mass: f32,
    pub inertia_diag: Vec3,
}

impl Default for RigidBuoyancyState {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass: 500.0,
            inertia_diag: Vec3::new(400.0, 600.0, 400.0),
        }
    }
}

/// Output forces, torques, and submerged telemetry from evaluating a [`BuoyancyConfig`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BuoyancyStepOutcome {
    pub buoyancy_force: Vec3,
    pub drag_force: Vec3,
    pub total_force: Vec3,
    pub total_torque: Vec3,
    pub total_submerged_volume: f32,
    pub submerged_fraction: f32,
    pub submerged_pontoons: usize,
}

/// Transform `velocity` into body-local space, scale by anisotropic `resistance_axes`,
/// and rotate back to world space (`BP_FluxBuoyancyComponent::MapResistance`).
#[inline]
#[must_use]
pub fn map_directional_resistance(rotation: Quat, velocity: Vec3, resistance_axes: Vec3) -> Vec3 {
    if (resistance_axes - Vec3::ONE).length_squared() <= 1e-6 {
        return velocity;
    }
    let local_v = rotation.conjugate() * velocity;
    rotation * (local_v * resistance_axes)
}

fn evaluate_pontoon_buoyancy_with_fn<F>(
    config: &BuoyancyConfig,
    body: &RigidBuoyancyState,
    bone_world_poses: Option<&[(Vec3, Quat)]>,
    sample_fn: &mut F,
) -> (BuoyancyStepOutcome, f32, [f32; 2])
where
    F: FnMut(Vec3) -> FluidSample,
{
    if config.pontoons.is_empty() {
        return (BuoyancyStepOutcome::default(), body.position.y, [0.0, 0.0]);
    }

    let mut buoyancy_force = Vec3::ZERO;
    let mut drag_force = Vec3::ZERO;
    let mut total_torque = Vec3::ZERO;
    let mut total_submerged_volume = 0.0_f32;
    let mut total_capacity = 0.0_f32;
    let mut submerged_pontoons = 0usize;
    let mut surface_sum = 0.0_f32;
    let mut flow_sum_x = 0.0_f32;
    let mut flow_sum_z = 0.0_f32;

    let com_world = body.position + (body.rotation * config.center_of_mass);

    for (idx, pontoon) in config.pontoons.iter().enumerate() {
        let r = pontoon.radius.max(0.01);
        total_capacity += sphere_volume(r);

        let world_pos = if let Some(poses) = bone_world_poses.and_then(|p| p.get(idx)) {
            poses.0 + (poses.1 * pontoon.offset)
        } else {
            body.position + (body.rotation * pontoon.offset)
        };
        let arm = world_pos - com_world;

        let sample = sample_fn(world_pos);
        surface_sum += sample.surface_height;
        flow_sum_x += sample.flow_velocity.x;
        flow_sum_z += sample.flow_velocity.z;

        let h_sub = (sample.surface_height - (world_pos.y - r)).clamp(0.0, 2.0 * r);
        let vol = sphere_cap_submerged_volume(h_sub, r);
        if vol <= 0.0 {
            continue;
        }

        submerged_pontoons += 1;
        total_submerged_volume += vol;

        // Archimedes lift: rho * g * V_sub * density_weight
        let lift_mag = config.fluid_density.max(1.0)
            * config.gravity.max(0.0)
            * vol
            * pontoon.density_weight.max(0.0);
        let f_buoy = Vec3::Y * lift_mag;

        // Relative velocity at pontoon arm (body motion minus fluid current)
        let point_vel = body.linear_velocity + body.angular_velocity.cross(arm);
        let rel_vel = point_vel - (sample.flow_velocity * config.current_scale);
        let mapped_vel = map_directional_resistance(body.rotation, rel_vel, config.drag_axes);

        let area = fluidflux_area_in_fluid(vol);
        let f_drag = if config.quadratic_drag {
            let speed = rel_vel.length();
            -mapped_vel
                * (0.5
                    * config.fluid_density.max(1.0)
                    * area
                    * pontoon.drag_weight.max(0.0)
                    * config.drag.max(0.0)
                    * speed)
        } else {
            -mapped_vel
                * (config.fluid_density.max(1.0)
                    * area
                    * pontoon.drag_weight.max(0.0)
                    * config.drag.max(0.0))
        };

        let f_total = f_buoy + f_drag;
        buoyancy_force += f_buoy;
        drag_force += f_drag;
        total_torque += arm.cross(f_total);
    }

    let submerged_fraction = if total_capacity > 1e-6 {
        (total_submerged_volume / total_capacity).clamp(0.0, 1.0)
    } else {
        0.0
    };

    if submerged_fraction > 0.0 {
        total_torque -=
            body.angular_velocity * (config.angular_drag * submerged_fraction * body.mass);
    }

    let inv_count = 1.0 / (config.pontoons.len() as f32);
    let outcome = BuoyancyStepOutcome {
        buoyancy_force,
        drag_force,
        total_force: buoyancy_force + drag_force,
        total_torque,
        total_submerged_volume,
        submerged_fraction,
        submerged_pontoons,
    };
    (
        outcome,
        surface_sum * inv_count,
        [flow_sum_x * inv_count, flow_sum_z * inv_count],
    )
}

/// Evaluate exact spherical-cap buoyancy lift + anisotropic hydrodynamic drag across all
/// pontoons against any [`FluidSurfaceSampler`].
#[must_use]
pub fn evaluate_pontoon_buoyancy<S: FluidSurfaceSampler + ?Sized>(
    config: &BuoyancyConfig,
    body: &RigidBuoyancyState,
    sampler: &S,
    time_secs: f32,
    bone_world_poses: Option<&[(Vec3, Quat)]>,
) -> BuoyancyStepOutcome {
    evaluate_pontoon_buoyancy_with_fn(config, body, bone_world_poses, &mut |world_pos| {
        sampler.sample_fluid(world_pos, time_secs)
    })
    .0
}

/// Integrate `body` forward by `dt` seconds under gravity + multi-pontoon buoyancy & drag.
pub fn step_pontoon_buoyancy<S: FluidSurfaceSampler + ?Sized>(
    config: &BuoyancyConfig,
    body: &mut RigidBuoyancyState,
    sampler: &S,
    time_secs: f32,
    dt: f32,
) -> BuoyancyStepOutcome {
    let outcome = evaluate_pontoon_buoyancy(config, body, sampler, time_secs, None);
    if dt <= 0.0 || body.mass <= 1e-6 {
        return outcome;
    }

    let gravity_force = Vec3::new(0.0, -body.mass * config.gravity, 0.0);
    let accel = (outcome.total_force + gravity_force) / body.mass;
    body.linear_velocity += accel * dt;
    body.position += body.linear_velocity * dt;

    let inv_rot = body.rotation.conjugate();
    let local_torque = inv_rot * outcome.total_torque;
    let local_ang_accel = Vec3::new(
        local_torque.x / body.inertia_diag.x.max(1e-4),
        local_torque.y / body.inertia_diag.y.max(1e-4),
        local_torque.z / body.inertia_diag.z.max(1e-4),
    );
    body.angular_velocity += (body.rotation * local_ang_accel) * dt;

    let omega = body.angular_velocity.length();
    if omega > 1e-6 {
        let axis = body.angular_velocity / omega;
        body.rotation = (Quat::from_axis_angle(axis, omega * dt) * body.rotation).normalize();
    }

    outcome
}

/// High-level floating rigid-body stepper (`BP_FluxBoatPawn_C` / `BP_FluxCrate_C`) wrapping
/// the analytical spherical-cap multi-pontoon solver ([`evaluate_pontoon_buoyancy`]) for
/// live SWE / IFFT / `FluxAsyncQueryRing` water surface and current queries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloatingRigidBody {
    pub config: BuoyancyConfig,
    pub state: RigidBuoyancyState,
    pub scale: Vec3,
    pub anchor_xz: [f32; 2],
    pub tether_radius: f32,
    pub tether_stiffness: f32,
    pub linear_viscous_damping: Vec3,
    pub keel_righting_arm: f32,
    pub characteristic_radius: f32,
    pub wake_gain: f32,
    pub last_outcome: BuoyancyStepOutcome,
    pub last_surface_y: f32,
    pub last_water_vel_xz: [f32; 2],
}

impl FloatingRigidBody {
    /// Construct a 5-pontoon floating boat matching `BP_FluxBoatPawn_C` from a world transform.
    #[must_use]
    pub fn boat_from_matrix(model: Mat4, water_y: f32) -> Self {
        let (raw_scale, raw_rot, raw_tr) = model.to_scale_rotation_translation();
        let scale = sanitize_positive_scale(raw_scale);
        let rot = sanitize_quat(raw_rot);
        let safe_water_y = if water_y.is_finite() { water_y } else { 0.0 };
        let tr = sanitize_vec3(raw_tr, Vec3::new(0.0, safe_water_y, 0.0));

        let avg_scale = (scale.x + scale.y + scale.z) / 3.0;
        let mut config = BuoyancyConfig::boat_5_pontoon();
        if (scale - Vec3::ONE).length_squared() > 1e-4 {
            for p in &mut config.pontoons {
                p.offset *= scale;
                p.radius *= avg_scale;
            }
            config.center_of_mass *= scale;
        }
        let s3 = (avg_scale * avg_scale * avg_scale).max(0.01);
        let s5 = (s3 * avg_scale * avg_scale).max(0.01);

        let init_y = if (tr.y - safe_water_y).abs() <= 3.0 {
            tr.y
        } else {
            safe_water_y - 0.35 * scale.y
        };
        let position = Vec3::new(tr.x, init_y, tr.z);

        Self {
            config,
            state: RigidBuoyancyState {
                position,
                rotation: rot,
                linear_velocity: Vec3::ZERO,
                angular_velocity: Vec3::ZERO,
                mass: 2400.0 * s3,
                inertia_diag: Vec3::new(3500.0, 4500.0, 2200.0) * s5,
            },
            scale,
            anchor_xz: [position.x, position.z],
            tether_radius: 0.0,
            tether_stiffness: 0.0,
            linear_viscous_damping: Vec3::new(0.35, 2.2, 0.75),
            keel_righting_arm: 0.25 * scale.y,
            characteristic_radius: 1.6 * avg_scale,
            wake_gain: 1.0,
            last_outcome: BuoyancyStepOutcome::default(),
            last_surface_y: safe_water_y,
            last_water_vel_xz: [0.0, 0.0],
        }
    }

    /// Construct an 8-corner floating wooden crate matching `BP_FluxCrate_C` (`scale ~ 1.0–1.5 m`)
    /// with realistic bobbing, pitch/roll, current drift, and a default soft showcase tether.
    #[must_use]
    pub fn crate_from_matrix(model: Mat4, water_y: f32) -> Self {
        let (raw_scale, raw_rot, raw_tr) = model.to_scale_rotation_translation();
        let scale = sanitize_positive_scale(raw_scale);
        let rot = sanitize_quat(raw_rot);
        let safe_water_y = if water_y.is_finite() { water_y } else { 0.0 };
        let tr = sanitize_vec3(raw_tr, Vec3::new(0.0, safe_water_y, 0.0));

        let half_extents = scale * 0.5;
        let config = BuoyancyConfig::crate_8_corner(half_extents);
        let mass = config.reference_mass;
        let sx2 = scale.x * scale.x;
        let sy2 = scale.y * scale.y;
        let sz2 = scale.z * scale.z;
        // Hollow/plank-reinforced wooden crate moment of inertia (~ m * (a^2 + b^2) / 6).
        let inertia_diag = Vec3::new(
            (mass * (sy2 + sz2) / 6.0).max(1.0),
            (mass * (sx2 + sz2) / 6.0).max(1.0),
            (mass * (sx2 + sy2) / 6.0).max(1.0),
        );

        let init_y = if (tr.y - safe_water_y).abs() <= 3.0 {
            tr.y
        } else {
            safe_water_y
        };
        let position = Vec3::new(tr.x, init_y, tr.z);
        let avg_scale = (scale.x + scale.y + scale.z) / 3.0;

        Self {
            config,
            state: RigidBuoyancyState {
                position,
                rotation: rot,
                linear_velocity: Vec3::ZERO,
                angular_velocity: Vec3::ZERO,
                mass,
                inertia_diag,
            },
            scale,
            anchor_xz: [position.x, position.z],
            tether_radius: 6.0,
            tether_stiffness: 1.2,
            linear_viscous_damping: Vec3::new(0.85, 2.0, 0.85),
            keel_righting_arm: 0.14 * scale.y,
            characteristic_radius: 0.65 * avg_scale,
            wake_gain: 0.85,
            last_outcome: BuoyancyStepOutcome::default(),
            last_surface_y: safe_water_y,
            last_water_vel_xz: [0.0, 0.0],
        }
    }

    /// Configure an optional soft planar tether around the initial spawn `(x, z)` anchor.
    /// Pass `radius_m <= 0.0` or `stiffness <= 0.0` to disable tethering.
    #[must_use]
    pub fn with_soft_tether(mut self, radius_m: f32, stiffness: f32) -> Self {
        self.set_soft_tether(radius_m, stiffness);
        self
    }

    /// Update the soft planar tether radius and stiffness in-place.
    pub fn set_soft_tether(&mut self, radius_m: f32, stiffness: f32) {
        self.tether_radius = if radius_m.is_finite() {
            radius_m.max(0.0)
        } else {
            0.0
        };
        self.tether_stiffness = if stiffness.is_finite() {
            stiffness.max(0.0)
        } else {
            0.0
        };
    }

    /// Current world-space model transform (`scale * rotation * translation`).
    #[must_use]
    pub fn model_matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.state.rotation, self.state.position)
    }

    /// Current `(pitch_rad, roll_rad)` extracted in `YXZ` Euler order.
    #[must_use]
    pub fn pitch_roll_rad(&self) -> (f32, f32) {
        let (_yaw, pitch, roll) = self.state.rotation.to_euler(EulerRot::YXZ);
        (pitch, roll)
    }

    /// Advance the floating rigid body by `dt` seconds using live `(surface_y_m, vel_xz_mps)`
    /// water queries from SWE / IFFT / `FluxAsyncQueryRing` and return the updated world `Mat4`.
    pub fn step_with_sampler<F>(&mut self, dt: f32, mut sample_water: F) -> Mat4
    where
        F: FnMut(f32, f32) -> (f32, [f32; 2]),
    {
        if !dt.is_finite() || dt <= 0.0 || self.state.mass <= 1e-6 {
            return self.model_matrix();
        }

        let clamped_dt = dt.min(0.1);
        let max_substep = 1.0_f32 / 120.0;
        let substeps = ((clamped_dt / max_substep).ceil() as usize).clamp(1, 16);
        let h = clamped_dt / (substeps as f32);

        let fallback_surface_y = self.last_surface_y;

        for _ in 0..substeps {
            let (outcome, avg_surface_y, avg_vel_xz) =
                evaluate_pontoon_buoyancy_with_fn(&self.config, &self.state, None, &mut |pos| {
                    let (sy, vxz) = sample_water(pos.x, pos.z);
                    let surface_height = if sy.is_finite() {
                        sy
                    } else {
                        fallback_surface_y
                    };
                    let vx = if vxz[0].is_finite() {
                        vxz[0].clamp(-30.0, 30.0)
                    } else {
                        0.0
                    };
                    let vz = if vxz[1].is_finite() {
                        vxz[1].clamp(-30.0, 30.0)
                    } else {
                        0.0
                    };
                    FluidSample {
                        surface_height,
                        normal: Vec3::Y,
                        flow_velocity: Vec3::new(vx, 0.0, vz),
                        foam_density: 0.0,
                        domain: FluidDomainKind::LocalFluxPool,
                    }
                });

            let mut total_force =
                outcome.total_force + Vec3::new(0.0, -self.state.mass * self.config.gravity, 0.0);
            let mut total_torque = outcome.total_torque;

            // Stokes viscous damping relative to local water flow for smooth equilibrium settling
            if outcome.submerged_fraction > 0.0 {
                let water_vel =
                    Vec3::new(avg_vel_xz[0], 0.0, avg_vel_xz[1]) * self.config.current_scale;
                let rel_lin = self.state.linear_velocity - water_vel;
                let viscous = map_directional_resistance(
                    self.state.rotation,
                    rel_lin,
                    self.linear_viscous_damping,
                );
                total_force -= viscous * (outcome.submerged_fraction * self.state.mass);

                // Subtle keel-ballast righting torque prevents permanent capsize on steep surf spikes
                if self.keel_righting_arm > 0.0 {
                    let up_world = self.state.rotation * Vec3::Y;
                    let righting_axis = up_world.cross(Vec3::Y);
                    total_torque += righting_axis
                        * (self.state.mass
                            * self.config.gravity
                            * self.keel_righting_arm
                            * outcome.submerged_fraction);
                }
            }

            // Optional soft planar tether to keep showcase crates/props inside frame
            if self.tether_radius > 0.0 && self.tether_stiffness > 0.0 {
                let dx = self.state.position.x - self.anchor_xz[0];
                let dz = self.state.position.z - self.anchor_xz[1];
                let dist = dx.hypot(dz);
                if dist > self.tether_radius && dist > 1e-5 {
                    let excess = dist - self.tether_radius;
                    let nx = dx / dist;
                    let nz = dz / dist;
                    let radial_vel =
                        self.state.linear_velocity.x * nx + self.state.linear_velocity.z * nz;
                    let pull = (excess * self.tether_stiffness + radial_vel.max(0.0) * 1.5)
                        * self.state.mass;
                    total_force.x -= nx * pull;
                    total_force.z -= nz * pull;
                }
            }

            let accel = total_force / self.state.mass;
            if accel.is_finite() {
                self.state.linear_velocity += accel * h;
                let speed = self.state.linear_velocity.length();
                if speed > 25.0 {
                    self.state.linear_velocity *= 25.0 / speed;
                }
                self.state.position += self.state.linear_velocity * h;
            }

            let inv_rot = self.state.rotation.conjugate();
            let local_torque = inv_rot * total_torque;
            let local_ang_accel = Vec3::new(
                local_torque.x / self.state.inertia_diag.x.max(1e-4),
                local_torque.y / self.state.inertia_diag.y.max(1e-4),
                local_torque.z / self.state.inertia_diag.z.max(1e-4),
            );
            let world_ang_accel = self.state.rotation * local_ang_accel;
            if world_ang_accel.is_finite() {
                self.state.angular_velocity += world_ang_accel * h;
                let omega = self.state.angular_velocity.length();
                if omega > 8.0 {
                    self.state.angular_velocity *= 8.0 / omega;
                }
                let clamped_omega = self.state.angular_velocity.length();
                if clamped_omega > 1e-6 {
                    let axis = self.state.angular_velocity / clamped_omega;
                    self.state.rotation = (Quat::from_axis_angle(axis, clamped_omega * h)
                        * self.state.rotation)
                        .normalize();
                }
            }

            self.last_outcome = outcome;
            self.last_surface_y = avg_surface_y;
            self.last_water_vel_xz = avg_vel_xz;
        }

        self.model_matrix()
    }

    /// Advances the floating rigid body using [`WorldField`] water depth/flow and
    /// [`ResponseCardGpu128`] fluid/viscous drag modulation.
    pub fn step_with_world_field(
        &mut self,
        dt: f32,
        field: &WorldField,
        cards: &[ResponseCardGpu128],
        env: &ResponseEnv,
        base_ground_y: f32,
    ) -> Mat4 {
        let sampler = CausalWorldFluidSampler::new(field, cards, *env, base_ground_y);
        let saved_drag = self.config.drag;
        let saved_viscous = self.linear_viscous_damping;
        let saved_density = self.config.fluid_density;

        if let (_, Some(causal_drag)) = sampler.sample_fluid_and_drag(self.state.position) {
            self.config.drag *= causal_drag.fluid_drag_multiplier;
            self.linear_viscous_damping *= causal_drag.viscous_damping_scale;
            self.config.fluid_density = causal_drag.effective_fluid_density_kg_m3;
        }

        let ref_y = self.state.position.y;
        let mat = self.step_with_sampler(dt, |wx, wz| {
            let s = sampler.sample_fluid(Vec3::new(wx, ref_y, wz), 0.0);
            (s.surface_height, [s.flow_velocity.x, s.flow_velocity.z])
        });

        self.config.drag = saved_drag;
        self.linear_viscous_damping = saved_viscous;
        self.config.fluid_density = saved_density;
        mat
    }

    /// Return `(world_pos, vel_xz, splash_strength)` for injecting real concentric ripples into
    /// `FluxInteractionRippleGpu` when the body is moving, bobbing, or pitching in water.
    #[must_use]
    pub fn wake_impulses(&self) -> ([f32; 3], [f32; 2], f32) {
        let pos = self.state.position;
        let vel_xz = [self.state.linear_velocity.x, self.state.linear_velocity.z];
        if self.last_outcome.submerged_fraction <= 1e-4 {
            return ([pos.x, pos.y, pos.z], vel_xz, 0.0);
        }

        let rel_vx = vel_xz[0] - self.last_water_vel_xz[0];
        let rel_vz = vel_xz[1] - self.last_water_vel_xz[1];
        let rel_planar_speed = rel_vx.hypot(rel_vz);
        let body_planar_speed = vel_xz[0].hypot(vel_xz[1]);
        let vertical_speed = self.state.linear_velocity.y.abs();
        let angular_slap = self.state.angular_velocity.length() * self.characteristic_radius;

        let raw_energy = rel_planar_speed * 0.45
            + body_planar_speed * 0.20
            + vertical_speed * 0.90
            + angular_slap * 0.35;
        let waterline_factor = (self.last_outcome.submerged_fraction * 2.5).clamp(0.15, 1.0);
        let splash_strength = (raw_energy * waterline_factor * self.wake_gain).clamp(0.0, 2.0);

        ([pos.x, self.last_surface_y, pos.z], vel_xz, splash_strength)
    }
}

#[inline]
fn sanitize_positive_scale(scale: Vec3) -> Vec3 {
    Vec3::new(
        if scale.x.is_finite() && scale.x.abs() > 1e-3 {
            scale.x.abs()
        } else {
            1.0
        },
        if scale.y.is_finite() && scale.y.abs() > 1e-3 {
            scale.y.abs()
        } else {
            1.0
        },
        if scale.z.is_finite() && scale.z.abs() > 1e-3 {
            scale.z.abs()
        } else {
            1.0
        },
    )
}

#[inline]
fn sanitize_quat(q: Quat) -> Quat {
    if q.is_finite() && q.length_squared() > 1e-6 {
        q.normalize()
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn sanitize_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.is_finite() { v } else { fallback }
}

// ============================================================================
// 4. Swimming & Wading Depth Hysteresis (BP_FluxSwimmingComponent)
// ============================================================================

/// Locomotion water-immersion state derived from `BP_FluxSwimmingComponent`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SwimmingMode {
    #[default]
    Dry,
    Wading,
    Swimming,
    Diving,
}

/// Configuration for [`SwimmingState`] matching `BP_FluxSwimmingComponent` defaults
/// (converted from UE cm to Foreplay meters).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SwimmingConfig {
    /// Minimum water depth above ground to enter `Wading` (m, default `0.15`).
    pub wading_depth_threshold: f32,
    /// Water depth required to activate `Swimming` when currently `Dry`/`Wading` (m, default `1.45`).
    pub fluid_depth_to_activation: f32,
    /// Water depth below which an active swimmer exits back to `Wading`/`Dry` (m, default `1.30`).
    pub fluid_depth_to_deactivation: f32,
    /// Distance below surface required to enter `Swimming` (m, default `0.50`).
    pub distance_to_fluid_activation: f32,
    /// Submersion depth below surface at which `Swimming` becomes `Diving` (m, default `0.35`).
    pub diving_submersion_threshold: f32,
    /// Hysteresis exit depth below surface to return from `Diving` to `Swimming` (m, default `0.15`).
    pub diving_exit_threshold: f32,
    /// Surface-treading vertical spring gain (`BP_FluxSwimmingComponent.FloatingForce`, default `35.0`).
    pub floating_force: f32,
    /// Vertical water damping (`BP_FluxSwimmingComponent.FloatingDamping`, default `8.0`).
    pub floating_damping: f32,
    /// Target vertical offset relative to water surface when treading (m, default `-0.30`).
    pub actor_surface_y_offset: f32,
    /// Max yaw rotation rate in `deg/s` while swimming (`180.0`).
    pub swimming_rotation_speed_deg: f32,
    /// Minimum planar velocity/acceleration magnitude to rotate yaw (m/s, default `0.02`).
    pub min_direction_length: f32,
    /// Horizontal swim thrust acceleration in `m/s^2`.
    pub swim_accel: f32,
    /// Vertical dive/ascend input acceleration in `m/s^2`.
    pub vertical_swim_accel: f32,
}

impl Default for SwimmingConfig {
    fn default() -> Self {
        Self {
            wading_depth_threshold: 0.15,
            fluid_depth_to_activation: 1.45,
            fluid_depth_to_deactivation: 1.30,
            distance_to_fluid_activation: 0.50,
            diving_submersion_threshold: 0.35,
            diving_exit_threshold: 0.15,
            floating_force: 35.0,
            floating_damping: 8.0,
            actor_surface_y_offset: -0.30,
            swimming_rotation_speed_deg: 180.0,
            min_direction_length: 0.02,
            swim_accel: 12.0,
            vertical_swim_accel: 9.0,
        }
    }
}

/// Per-frame player/AI swimming control input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SwimmingInput {
    /// Planar movement direction in world XZ (`x`, `z`).
    pub move_dir: Vec3,
    /// Vertical dive (`< 0`) / surface (`> 0`) input in `[-1.0, 1.0]`.
    pub swim_up: f32,
}

/// Mutable runtime state of an actor governed by [`SwimmingConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SwimmingState {
    pub active: bool,
    pub allow_swimming: bool,
    pub deactivation_stack: u32,
    pub mode: SwimmingMode,
    pub position: Vec3,
    pub velocity: Vec3,
    pub yaw_rad: f32,
    pub ground_height: f32,
    pub last_water_depth: f32,
    pub last_submersion: f32,
}

impl Default for SwimmingState {
    fn default() -> Self {
        Self {
            active: true,
            allow_swimming: true,
            deactivation_stack: 0,
            mode: SwimmingMode::Dry,
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            yaw_rad: 0.0,
            ground_height: -10.0,
            last_water_depth: 0.0,
            last_submersion: 0.0,
        }
    }
}

impl SwimmingState {
    /// Reference-counted swimming suppression stack (`BP_FluxSwimmingComponent::SetDeactivationStack`).
    pub fn set_deactivation_stack(&mut self, deactivate: bool) {
        if deactivate {
            self.deactivation_stack = self.deactivation_stack.saturating_add(1);
        } else {
            self.deactivation_stack = self.deactivation_stack.saturating_sub(1);
        }
    }
}

/// Telemetry returned by [`step_swimming`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SwimmingStepOutcome {
    pub mode: SwimmingMode,
    pub mode_changed: bool,
    pub water_depth: f32,
    pub submersion: f32,
    pub underwater_buoyancy_factor: f32,
    pub surface_height: f32,
}

#[inline]
fn wrap_angle_pi(angle: f32) -> f32 {
    if !angle.is_finite() {
        return 0.0;
    }
    (angle + PI).rem_euclid(TAU) - PI
}

/// Evaluate & advance [`SwimmingState`] by `dt` seconds against any [`FluidSurfaceSampler`].
pub fn step_swimming<S: FluidSurfaceSampler + ?Sized>(
    config: &SwimmingConfig,
    state: &mut SwimmingState,
    input: &SwimmingInput,
    sampler: &S,
    time_secs: f32,
    dt: f32,
) -> SwimmingStepOutcome {
    let sample = sampler.sample_fluid(state.position, time_secs);
    let water_depth = (sample.surface_height - state.ground_height).max(0.0);
    // Positive when actor's reference point is below the target treading line.
    let target_y = sample.surface_height + config.actor_surface_y_offset;
    let actor_to_surface_dist = target_y - state.position.y;
    let submersion = sample.surface_height - state.position.y;
    state.last_water_depth = water_depth;
    state.last_submersion = submersion;

    let prev_mode = state.mode;
    let can_swim = state.active && state.allow_swimming && state.deactivation_stack == 0;

    let next_mode = if !can_swim || water_depth < config.wading_depth_threshold {
        SwimmingMode::Dry
    } else {
        let was_swimming = matches!(prev_mode, SwimmingMode::Swimming | SwimmingMode::Diving);
        let in_swimming_depth = if was_swimming {
            water_depth > config.fluid_depth_to_deactivation
        } else {
            water_depth >= config.fluid_depth_to_activation
                && submersion > -config.distance_to_fluid_activation
        };

        if !in_swimming_depth {
            SwimmingMode::Wading
        } else if prev_mode == SwimmingMode::Diving {
            if submersion < config.diving_exit_threshold && input.swim_up >= 0.0 {
                SwimmingMode::Swimming
            } else {
                SwimmingMode::Diving
            }
        } else if submersion >= config.diving_submersion_threshold
            || (input.swim_up < -0.1 && submersion > 0.0)
        {
            SwimmingMode::Diving
        } else {
            SwimmingMode::Swimming
        }
    };
    state.mode = next_mode;

    // BP_FluxSwimmingComponent::UpdateMovementInput vertical floating + swim thrust
    let underwater_factor = (1.0 - (actor_to_surface_dist / 0.50 - 0.10)).clamp(0.0, 1.0);
    if dt > 0.0 {
        match state.mode {
            SwimmingMode::Swimming | SwimmingMode::Diving => {
                // Yaw alignment toward movement direction
                let planar_dir = Vec3::new(input.move_dir.x, 0.0, input.move_dir.z);
                if planar_dir.length() > config.min_direction_length {
                    let target_yaw = planar_dir.z.atan2(planar_dir.x);
                    let diff = wrap_angle_pi(target_yaw - state.yaw_rad);
                    let max_step = config.swimming_rotation_speed_deg.to_radians() * dt;
                    state.yaw_rad += diff.clamp(-max_step, max_step);
                }

                // Planar thrust + water current drift + quadratic/linear damping
                let planar_norm = if planar_dir.length_squared() > 1e-6 {
                    planar_dir.normalize()
                } else {
                    Vec3::ZERO
                };
                state.velocity.x += (planar_norm.x * config.swim_accel
                    + (sample.flow_velocity.x - state.velocity.x) * config.floating_damping)
                    * dt;
                state.velocity.z += (planar_norm.z * config.swim_accel
                    + (sample.flow_velocity.z - state.velocity.z) * config.floating_damping)
                    * dt;

                // Vertical floating spring + dive input (mirrors BP_FluxSwimmingComponent)
                let spring_vy = actor_to_surface_dist * config.floating_force;
                let damped_vy =
                    state.velocity.y * (1.0 - (config.floating_damping * dt).clamp(0.0, 1.0));
                let target_vy = damped_vy + spring_vy * dt;
                let dive_vy = input.swim_up.clamp(-1.0, 1.0) * config.vertical_swim_accel * dt;
                let blend_v = target_vy * (1.0 - underwater_factor)
                    + (state.velocity.y + dive_vy) * underwater_factor;
                state.velocity.y = if input.swim_up < 0.0 {
                    blend_v + dive_vy
                } else {
                    blend_v.max(target_vy)
                };

                state.position += state.velocity * dt;
                // Keep actor above seabed
                if state.position.y < state.ground_height {
                    state.position.y = state.ground_height;
                    state.velocity.y = state.velocity.y.max(0.0);
                }
            }
            SwimmingMode::Wading => {
                // Wading slows movement smoothly by depth fraction
                let wading_drag =
                    (water_depth / config.fluid_depth_to_activation.max(0.1)).clamp(0.0, 1.0) * 3.0;
                state.velocity.x +=
                    (sample.flow_velocity.x * 0.35 - state.velocity.x * wading_drag) * dt;
                state.velocity.z +=
                    (sample.flow_velocity.z * 0.35 - state.velocity.z * wading_drag) * dt;
                state.position += state.velocity * dt;
            }
            SwimmingMode::Dry => {}
        }
    }

    SwimmingStepOutcome {
        mode: state.mode,
        mode_changed: state.mode != prev_mode,
        water_depth,
        submersion,
        underwater_buoyancy_factor: underwater_factor,
        surface_height: sample.surface_height,
    }
}

// ============================================================================
// 5. Urban Storm-Drainage & Hydroplaning Runoff Grid (`raingame` + NASA Horne)
// ============================================================================

/// A storm-drain grate sink embedded in a street cell.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct StormGrateCell {
    /// Maximum drainage throughput (`m/s` vertical drawdown when clean).
    pub max_drain_rate_m_per_s: f32,
    /// Clog fraction (`0.0` = completely clear, `1.0` = completely blocked by storm debris).
    pub clog_factor: f32,
}

impl StormGrateCell {
    /// Effective drainage rate (`m/s`) accounting for debris clogging.
    #[must_use]
    pub fn effective_drain_rate(&self) -> f32 {
        self.max_drain_rate_m_per_s.max(0.0) * (1.0 - self.clog_factor.clamp(0.0, 1.0))
    }
}

/// Tire & surface parameters for NASA Horne dynamic hydroplaning evaluation.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct HydroplaneConfig {
    /// Tire inflation pressure in PSI (NASA Horne $V_p \approx 10.35\sqrt{p_{\text{psi}}}$ knots).
    pub tire_pressure_psi: f32,
    /// Tire tread groove depth in meters (e.g. `0.008` m = 8 mm).
    pub tread_depth_m: f32,
    /// Minimum water film depth (`m`) required to initiate hydrodynamic wedge build-up.
    pub min_film_threshold_m: f32,
    /// Baseline dry asphalt friction multiplier (`1.0`).
    pub dry_grip: f32,
    /// Lubricated wet asphalt grip before hydrodynamic liftoff (`e.g. 0.72`).
    pub wet_grip: f32,
    /// Residual traction when fully hydroplaning (`e.g. 0.08`).
    pub hydroplaning_floor_grip: f32,
}

impl Default for HydroplaneConfig {
    fn default() -> Self {
        Self {
            tire_pressure_psi: 32.0,
            tread_depth_m: 0.008,
            min_film_threshold_m: 0.0015,
            dry_grip: 1.0,
            wet_grip: 0.72,
            hydroplaning_floor_grip: 0.08,
        }
    }
}

/// Per-wheel hydroplaning & traction loss telemetry returned by [`StormDrainageGrid`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TireHydroplaneState {
    /// Sampled water film thickness `h(x, z)` under the tire patch (`m`).
    pub water_film_depth_m: f32,
    /// NASA Horne critical dynamic hydroplaning speed (`m/s`).
    pub horne_critical_speed_mps: f32,
    /// Normalized hydroplaning severity (`0.0` = full contact, `1.0` = full dynamic liftoff).
    pub hydroplane_factor: f32,
    /// Combined tire traction multiplier (`0.08..=1.0`).
    pub traction_multiplier: f32,
    /// True once hydrodynamic liftoff exceeds `0.5`.
    pub is_hydroplaning: bool,
}

/// 2D shallow-water street-crown runoff & cloggable storm-grate simulation grid.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct StormDrainageGrid {
    pub width: usize,
    pub height: usize,
    pub cell_size_m: f32,
    pub origin_x: f32,
    pub origin_z: f32,
    pub runoff_rate: f32,
    pub evaporation_m_per_s: f32,
    elevation_m: Vec<f32>,
    water_depth_m: Vec<f32>,
    grates: Vec<Option<StormGrateCell>>,
    pub total_rainfall_volume_m3: f32,
    pub total_drained_volume_m3: f32,
}

impl StormDrainageGrid {
    /// Construct a flat drainage grid of size `width x height`.
    #[must_use]
    pub fn new(
        width: usize,
        height: usize,
        cell_size_m: f32,
        origin_x: f32,
        origin_z: f32,
    ) -> Self {
        let width = width.max(2);
        let height = height.max(2);
        let len = width * height;
        Self {
            width,
            height,
            cell_size_m: cell_size_m.max(0.1),
            origin_x,
            origin_z,
            runoff_rate: 1.8,
            evaporation_m_per_s: 0.0,
            elevation_m: vec![0.0; len],
            water_depth_m: vec![0.0; len],
            grates: vec![None; len],
            total_rainfall_volume_m3: 0.0,
            total_drained_volume_m3: 0.0,
        }
    }

    /// Construct a crowned urban street running along `+Z` with a raised center crown, sunken
    /// curb gutters along the outer `x` edges, and raised curbs beyond the gutters.
    #[must_use]
    pub fn new_crowned_street(
        width: usize,
        height: usize,
        cell_size_m: f32,
        crown_height_m: f32,
        gutter_depth_m: f32,
    ) -> Self {
        let mut grid = Self::new(
            width,
            height,
            cell_size_m,
            -((width as f32) * cell_size_m) * 0.5,
            -((height as f32) * cell_size_m) * 0.5,
        );
        let half_w = ((grid.width - 1) as f32) * 0.5;
        for iz in 0..grid.height {
            for ix in 0..grid.width {
                let norm_x = if half_w > 0.0 {
                    ((ix as f32) - half_w).abs() / half_w
                } else {
                    0.0
                };
                // Center crown slopes laterally down into curb gutters near norm_x ~ 0.8,
                // then steps up onto the raised sidewalk lip at the outer perimeter.
                let elev = if norm_x >= 0.92 {
                    crown_height_m + 0.12
                } else if norm_x >= 0.72 {
                    -gutter_depth_m
                } else {
                    let t = (norm_x / 0.72).clamp(0.0, 1.0);
                    crown_height_m * (1.0 - t.powf(1.62))
                };
                let idx = iz * grid.width + ix;
                grid.elevation_m[idx] = elev;
            }
        }
        grid
    }

    /// Set terrain elevation (`m`) at grid coordinates `(ix, iz)`.
    pub fn set_elevation(&mut self, ix: usize, iz: usize, elevation_m: f32) {
        if ix < self.width && iz < self.height && elevation_m.is_finite() {
            self.elevation_m[iz * self.width + ix] = elevation_m;
        }
    }

    /// Install or update a storm grate sink at `(ix, iz)`.
    pub fn set_grate(
        &mut self,
        ix: usize,
        iz: usize,
        max_drain_rate_m_per_s: f32,
        clog_factor: f32,
    ) {
        if ix < self.width && iz < self.height {
            self.grates[iz * self.width + ix] = Some(StormGrateCell {
                max_drain_rate_m_per_s: max_drain_rate_m_per_s.max(0.0),
                clog_factor: clog_factor.clamp(0.0, 1.0),
            });
        }
    }

    /// Update clogging factor (`0.0..=1.0`) of an existing storm grate.
    pub fn set_grate_clog(&mut self, ix: usize, iz: usize, clog_factor: f32) -> bool {
        if ix < self.width
            && iz < self.height
            && let Some(grate) = &mut self.grates[iz * self.width + ix]
        {
            grate.clog_factor = clog_factor.clamp(0.0, 1.0);
            return true;
        }
        false
    }

    /// Read water film depth `h` (`m`) at cell `(ix, iz)`.
    #[must_use]
    pub fn cell_water_depth(&self, ix: usize, iz: usize) -> f32 {
        if ix < self.width && iz < self.height {
            self.water_depth_m[iz * self.width + ix]
        } else {
            0.0
        }
    }

    /// Advance rainfall accumulation, CFL-safe overland runoff, and storm-grate sinks.
    pub fn step(&mut self, rainfall_rate_m_per_s: f32, dt_seconds: f32) {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return;
        }
        let cell_area = self.cell_size_m * self.cell_size_m;
        let rain_add = rainfall_rate_m_per_s.max(0.0) * dt_seconds;
        if rain_add > 0.0 {
            for h in &mut self.water_depth_m {
                *h += rain_add;
            }
            self.total_rainfall_volume_m3 +=
                rain_add * cell_area * (self.water_depth_m.len() as f32);
        }

        // Shallow-water overland flux along negative hydraulic head gradients.
        let n = self.width * self.height;
        let mut net_delta = vec![0.0_f32; n];
        let flow_k = (self.runoff_rate * dt_seconds / self.cell_size_m).clamp(0.0, 0.24);

        for iz in 0..self.height {
            for ix in 0..self.width {
                let idx = iz * self.width + ix;
                let h_self = self.water_depth_m[idx];
                if h_self <= 1e-7 {
                    continue;
                }
                let head_self = self.elevation_m[idx] + h_self;
                let mut diffs = [0.0_f32; 4];
                let mut neighbors = [usize::MAX; 4];
                let mut total_diff = 0.0_f32;

                let candidates = [
                    (ix > 0).then(|| idx - 1),
                    (ix + 1 < self.width).then(|| idx + 1),
                    (iz > 0).then(|| idx - self.width),
                    (iz + 1 < self.height).then(|| idx + self.width),
                ];

                for (slot, cand) in candidates.into_iter().enumerate() {
                    if let Some(nidx) = cand {
                        let head_n = self.elevation_m[nidx] + self.water_depth_m[nidx];
                        let dh = (head_self - head_n).min(h_self);
                        if dh > 0.0 {
                            diffs[slot] = dh;
                            neighbors[slot] = nidx;
                            total_diff += dh;
                        }
                    }
                }

                if total_diff > 1e-7 {
                    // Clamp outflow to available water depth to guarantee strict positivity & mass balance.
                    let max_out = h_self * 0.95;
                    let raw_out = (total_diff * flow_k).min(max_out);
                    for slot in 0..4 {
                        let nidx = neighbors[slot];
                        if nidx != usize::MAX && diffs[slot] > 0.0 {
                            let flux = raw_out * (diffs[slot] / total_diff);
                            net_delta[idx] -= flux;
                            net_delta[nidx] += flux;
                        }
                    }
                }
            }
        }

        for (h, d) in self.water_depth_m.iter_mut().zip(net_delta) {
            *h = (*h + d).max(0.0);
        }

        // Apply storm-grate sinks and optional ambient evaporation.
        let evap = self.evaporation_m_per_s.max(0.0) * dt_seconds;
        for (idx, h) in self.water_depth_m.iter_mut().enumerate() {
            if let Some(grate) = &self.grates[idx] {
                let cap = grate.effective_drain_rate() * dt_seconds;
                let drained = h.min(cap);
                *h -= drained;
                self.total_drained_volume_m3 += drained * cell_area;
            }
            if evap > 0.0 {
                *h = (*h - evap).max(0.0);
            }
        }
    }

    /// Bilinearly sample standing water film thickness `h(x, z)` at world coordinates `(x, z)`.
    #[must_use]
    pub fn sample_film_depth(&self, world_x: f32, world_z: f32) -> f32 {
        let fx = ((world_x - self.origin_x) / self.cell_size_m - 0.5)
            .clamp(0.0, (self.width - 1) as f32);
        let fz = ((world_z - self.origin_z) / self.cell_size_m - 0.5)
            .clamp(0.0, (self.height - 1) as f32);
        let ix0 = (fx.floor() as usize).min(self.width - 1);
        let iz0 = (fz.floor() as usize).min(self.height - 1);
        let ix1 = (ix0 + 1).min(self.width - 1);
        let iz1 = (iz0 + 1).min(self.height - 1);
        let tx = fx - (ix0 as f32);
        let tz = fz - (iz0 as f32);

        let h00 = self.water_depth_m[iz0 * self.width + ix0];
        let h10 = self.water_depth_m[iz0 * self.width + ix1];
        let h01 = self.water_depth_m[iz1 * self.width + ix0];
        let h11 = self.water_depth_m[iz1 * self.width + ix1];

        let h0 = h00 + (h10 - h00) * tx;
        let h1 = h01 + (h11 - h01) * tx;
        h0 + (h1 - h0) * tz
    }

    /// Compute tire hydroplaning traction loss at `(world_x, world_z)` and `tire_speed_mps` using
    /// the NASA Horne critical speed equation $V_p \approx 10.35\sqrt{p_{\text{psi}}}$ knots
    /// ($\approx 5.324\sqrt{p_{\text{psi}}}$ m/s; wait—10.35 knots = 5.324 m/s, while NASA TN D-2056
    /// rolling vs locked wheel uses $10.35\sqrt{p}$ knots = $5.32\sqrt{p}$ m/s, or $9\sqrt{p}$ knots
    /// = $4.63\sqrt{p}$ m/s for spin-down onset).
    #[must_use]
    pub fn evaluate_tire_hydroplane(
        &self,
        world_x: f32,
        world_z: f32,
        tire_speed_mps: f32,
        config: &HydroplaneConfig,
    ) -> TireHydroplaneState {
        let film = self.sample_film_depth(world_x, world_z);
        let psi = config.tire_pressure_psi.max(5.0);
        // NASA Horne dynamic hydroplaning onset: 9.0 * sqrt(p_psi) knots ~= 4.63 * sqrt(p_psi) m/s.
        let horne_critical_speed_mps = 4.63 * psi.sqrt();

        let film_span = (config.tread_depth_m - config.min_film_threshold_m).max(1e-4);
        let film_severity = ((film - config.min_film_threshold_m) / film_span).clamp(0.0, 1.0);
        let speed_ratio =
            (tire_speed_mps.abs() / horne_critical_speed_mps.max(0.1)).clamp(0.0, 1.5);
        // Hydrodynamic wedge lift scales quadratically with speed ratio above 0.65 * Vp.
        let speed_lift = ((speed_ratio - 0.65) / 0.35).clamp(0.0, 1.0).powi(2);

        let hydroplane_factor = (film_severity * speed_lift).clamp(0.0, 1.0);
        let wetness = (film / config.min_film_threshold_m.max(1e-4)).clamp(0.0, 1.0);
        let lubricated_grip = config.dry_grip + (config.wet_grip - config.dry_grip) * wetness;
        let traction_multiplier = lubricated_grip
            + (config.hydroplaning_floor_grip - lubricated_grip) * hydroplane_factor;

        TireHydroplaneState {
            water_film_depth_m: film,
            horne_critical_speed_mps,
            hydroplane_factor,
            traction_multiplier: traction_multiplier.clamp(0.0, 1.0),
            is_hydroplaning: hydroplane_factor >= 0.5,
        }
    }

    /// Synchronizes standing water film depths from [`StormDrainageGrid`] into [`WorldField`].
    pub fn sync_to_world_field(&self, field: &mut WorldField) -> usize {
        let mut updated = 0_usize;
        for iz in 0..self.height {
            for ix in 0..self.width {
                let depth = self.water_depth_m[iz * self.width + ix];
                if depth <= 1.0e-5 {
                    continue;
                }
                let wx = self.origin_x + (ix as f32 + 0.5) * self.cell_size_m;
                let wz = self.origin_z + (iz as f32 + 0.5) * self.cell_size_m;
                let elev = self.elevation_m[iz * self.width + ix];
                let coord = field.world_to_cell(Vec3::new(wx, elev, wz));
                let mut cell = field.get_cell(coord).copied().unwrap_or_else(|| {
                    WorldFieldCell32::with_card(ResponseCardId::SeaFoamWater, 16.0)
                });
                cell.set_water_depth_m(depth);
                cell.set_liquid_fraction((depth * 20.0).clamp(0.2, 1.0));
                cell.set_moisture(1.0);
                cell.set_active_tier(ActiveTier::Hz30);
                cell.set_dirty_bits(DIRTY_HYDRO);
                field.set_cell(coord, cell);
                updated += 1;
            }
        }
        updated
    }
}

// ============================================================================
// 4. NiagaraFluids 3D Staggered MAC-Grid Eulerian Gas / Fire / Smoke Solver
// ============================================================================

/// Configuration parameters for [`NiagaraGasGrid3D`] (`NiagaraFluids`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct NiagaraGasConfig {
    /// Grid resolution `[nx, ny, nz]`.
    pub dims: [usize; 3],
    /// Voxel spacing $h$ (m).
    pub cell_size: f32,
    /// Boussinesq thermal upward buoyancy strength per unit temperature.
    pub buoyancy_alpha: f32,
    /// Soot/smoke gravitational settling weight per unit density.
    pub density_weight_beta: f32,
    /// Ambient reference temperature.
    pub ambient_temperature: f32,
    /// Exponential temperature cooling rate ($s^{-1}$).
    pub cooling_rate: f32,
    /// Exponential smoke density dissipation rate ($s^{-1}$).
    pub density_dissipation: f32,
    /// Exponential velocity damping rate ($s^{-1}$).
    pub velocity_dissipation: f32,
    /// Vorticity confinement coefficient $\varepsilon_{\text{vort}}$.
    pub vorticity_confinement: f32,
    /// Minimum temperature for fuel combustion ignition.
    pub combustion_ignition_temp: f32,
    /// Fuel burn rate ($s^{-1}$).
    pub combustion_burn_rate: f32,
    /// Heat released per unit burned fuel.
    pub combustion_heat_release: f32,
    /// Smoke soot produced per unit burned fuel.
    pub combustion_soot_yield: f32,
    /// Number of symmetric Jacobi/Richardson pressure projection passes per step.
    pub pressure_iterations: u32,
    /// Enable error-compensated MacCormack advection with min/max clamp.
    pub use_maccormack: bool,
}

impl Default for NiagaraGasConfig {
    fn default() -> Self {
        Self {
            dims: [16, 24, 16],
            cell_size: 0.25,
            buoyancy_alpha: 2.8,
            density_weight_beta: 0.12,
            ambient_temperature: 0.0,
            cooling_rate: 0.25,
            density_dissipation: 0.08,
            velocity_dissipation: 0.02,
            vorticity_confinement: 1.2,
            combustion_ignition_temp: 0.8,
            combustion_burn_rate: 1.5,
            combustion_heat_release: 2.5,
            combustion_soot_yield: 0.5,
            pressure_iterations: 36,
            use_maccormack: true,
        }
    }
}

/// Telemetry and divergence-projection metrics from [`NiagaraGasGrid3D::step`].
#[derive(Clone, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct GasStepStats {
    pub initial_divergence_l2: f32,
    pub final_divergence_l2: f32,
    /// Post-iteration $L_2$ divergence norm trace across each pressure solver pass.
    pub divergence_history: Vec<f32>,
    pub total_density: f32,
    pub max_temperature: f32,
    pub max_speed: f32,
}

/// Reusable zero-allocation scratch buffers for [`NiagaraGasGrid3D::step`] and pressure projection.
#[derive(Clone, Debug, Default)]
struct NiagaraGasScratch {
    cell_vel: Vec<Vec3>,
    omega: Vec<Vec3>,
    omega_mag: Vec<f32>,
    cell_forces: Vec<Vec3>,
    next_u: Vec<f32>,
    next_v: Vec<f32>,
    next_w: Vec<f32>,
    rhs: Vec<f32>,
    p_red: Vec<f32>,
    p_black: Vec<f32>,
    rhs_red: Vec<f32>,
    rhs_black: Vec<f32>,
    inv_deg: Vec<f32>,
    neighbor_mask: Vec<u8>,
    phi_hat_d: Vec<f32>,
    phi_hat_t: Vec<f32>,
    phi_hat_f: Vec<f32>,
    min_d: Vec<f32>,
    max_d: Vec<f32>,
    min_t: Vec<f32>,
    max_t: Vec<f32>,
    min_f: Vec<f32>,
    max_f: Vec<f32>,
    out_d: Vec<f32>,
    out_t: Vec<f32>,
    out_f: Vec<f32>,
}

impl PartialEq for NiagaraGasScratch {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl NiagaraGasScratch {
    fn ensure_sized(&mut self, dims: [usize; 3]) {
        let [nx, ny, nz] = dims;
        let n_cells = nx * ny * nz;
        let half_cells = (nx / 2) * ny * nz;
        let n_u = (nx + 1) * ny * nz;
        let n_v = nx * (ny + 1) * nz;
        let n_w = nx * ny * (nz + 1);
        if self.rhs.len() == n_cells
            && self.p_red.len() == half_cells
            && self.next_u.len() == n_u
            && self.next_v.len() == n_v
            && self.next_w.len() == n_w
        {
            return;
        }
        self.cell_vel.resize(n_cells, Vec3::ZERO);
        self.omega.resize(n_cells, Vec3::ZERO);
        self.omega_mag.resize(n_cells, 0.0);
        self.cell_forces.resize(n_cells, Vec3::ZERO);
        self.next_u.resize(n_u, 0.0);
        self.next_v.resize(n_v, 0.0);
        self.next_w.resize(n_w, 0.0);
        self.rhs.resize(n_cells, 0.0);
        self.p_red.resize(half_cells, 0.0);
        self.p_black.resize(half_cells, 0.0);
        self.rhs_red.resize(half_cells, 0.0);
        self.rhs_black.resize(half_cells, 0.0);
        self.inv_deg.resize(n_cells, 0.0);
        self.neighbor_mask.resize(n_cells, 0);
        self.phi_hat_d.resize(n_cells, 0.0);
        self.phi_hat_t.resize(n_cells, 0.0);
        self.phi_hat_f.resize(n_cells, 0.0);
        self.min_d.resize(n_cells, 0.0);
        self.max_d.resize(n_cells, 0.0);
        self.min_t.resize(n_cells, 0.0);
        self.max_t.resize(n_cells, 0.0);
        self.min_f.resize(n_cells, 0.0);
        self.max_f.resize(n_cells, 0.0);
        self.out_d.resize(n_cells, 0.0);
        self.out_t.resize(n_cells, 0.0);
        self.out_f.resize(n_cells, 0.0);
    }
}

/// Staggered 3D MAC-Grid Navier-Stokes Eulerian gas/fire/smoke solver (`NiagaraFluids`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct NiagaraGasGrid3D {
    pub config: NiagaraGasConfig,
    /// Staggered $x$-face velocities, size `(nx + 1) * ny * nz`.
    pub u: Vec<f32>,
    /// Staggered $y$-face velocities, size `nx * (ny + 1) * nz`.
    pub v: Vec<f32>,
    /// Staggered $z$-face velocities, size `nx * ny * (nz + 1)`.
    pub w: Vec<f32>,
    /// Cell-centered smoke density ($\ge 0$).
    pub density: Vec<f32>,
    /// Cell-centered temperature ($\ge 0$).
    pub temperature: Vec<f32>,
    /// Cell-centered unburned fuel ($\ge 0$).
    pub fuel: Vec<f32>,
    /// Cell-centered pressure scalar.
    pub pressure: Vec<f32>,
    /// Cell-centered velocity divergence $\nabla \cdot u$.
    pub divergence: Vec<f32>,
    /// Solid boundary obstacle mask (`true` = solid wall voxel).
    pub solid: Vec<bool>,
    /// Pre-allocated scratch buffers eliminating per-step heap churn.
    #[serde(skip)]
    scratch: NiagaraGasScratch,
}

impl NiagaraGasGrid3D {
    /// Allocate a 3D MAC fluid grid from `config`.
    #[must_use]
    pub fn new(mut config: NiagaraGasConfig) -> Self {
        config.dims = [
            config.dims[0].max(3),
            config.dims[1].max(3),
            config.dims[2].max(3),
        ];
        config.cell_size = if config.cell_size.is_finite() {
            config.cell_size.max(1e-3)
        } else {
            0.25
        };
        let [nx, ny, nz] = config.dims;
        let n_cells = nx * ny * nz;
        let mut scratch = NiagaraGasScratch::default();
        scratch.ensure_sized(config.dims);
        Self {
            config,
            u: vec![0.0; (nx + 1) * ny * nz],
            v: vec![0.0; nx * (ny + 1) * nz],
            w: vec![0.0; nx * ny * (nz + 1)],
            density: vec![0.0; n_cells],
            temperature: vec![0.0; n_cells],
            fuel: vec![0.0; n_cells],
            pressure: vec![0.0; n_cells],
            divergence: vec![0.0; n_cells],
            solid: vec![false; n_cells],
            scratch,
        }
    }

    #[inline]
    #[must_use]
    pub const fn cell_idx(&self, x: usize, y: usize, z: usize) -> usize {
        let [nx, ny, _] = self.config.dims;
        (z * ny + y) * nx + x
    }

    #[inline]
    #[must_use]
    const fn u_idx(&self, i: usize, j: usize, k: usize) -> usize {
        let [nx, ny, _] = self.config.dims;
        (k * ny + j) * (nx + 1) + i
    }

    #[inline]
    #[must_use]
    const fn v_idx(&self, i: usize, j: usize, k: usize) -> usize {
        let [nx, ny, _] = self.config.dims;
        (k * (ny + 1) + j) * nx + i
    }

    #[inline]
    #[must_use]
    const fn w_idx(&self, i: usize, j: usize, k: usize) -> usize {
        let [nx, ny, _] = self.config.dims;
        (k * ny + j) * nx + i
    }

    /// Cell-centered interpolated velocity vector at `(x, y, z)`.
    #[must_use]
    pub fn cell_velocity(&self, x: usize, y: usize, z: usize) -> Vec3 {
        let vx = 0.5 * (self.u[self.u_idx(x, y, z)] + self.u[self.u_idx(x + 1, y, z)]);
        let vy = 0.5 * (self.v[self.v_idx(x, y, z)] + self.v[self.v_idx(x, y + 1, z)]);
        let vz = 0.5 * (self.w[self.w_idx(x, y, z)] + self.w[self.w_idx(x, y, z + 1)]);
        Vec3::new(vx, vy, vz)
    }

    /// Inject a spherical smoke/fire/velocity source centered at grid coordinate `center_cell`.
    pub fn inject_sphere_source(
        &mut self,
        center_cell: Vec3,
        radius_cells: f32,
        add_density: f32,
        add_temperature: f32,
        add_fuel: f32,
        add_velocity: Vec3,
    ) {
        if !center_cell.is_finite()
            || !radius_cells.is_finite()
            || !add_density.is_finite()
            || !add_temperature.is_finite()
            || !add_fuel.is_finite()
            || !add_velocity.is_finite()
        {
            return;
        }
        let [nx, ny, nz] = self.config.dims;
        let r2 = (radius_cells.max(0.5)).powi(2);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let cid = self.cell_idx(i, j, k);
                    if self.solid[cid] {
                        continue;
                    }
                    let pos = Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5);
                    let d2 = (pos - center_cell).length_squared();
                    if d2 <= r2 {
                        let falloff = 1.0 - (d2 / r2).sqrt() * 0.5;
                        self.density[cid] = (self.density[cid] + add_density * falloff).max(0.0);
                        self.temperature[cid] =
                            (self.temperature[cid] + add_temperature * falloff).max(0.0);
                        self.fuel[cid] = (self.fuel[cid] + add_fuel * falloff).max(0.0);
                    }
                }
            }
        }
        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let pos = Vec3::new(i as f32, j as f32 + 0.5, k as f32 + 0.5);
                    if (pos - center_cell).length_squared() <= r2 {
                        let uid = self.u_idx(i, j, k);
                        self.u[uid] += add_velocity.x;
                    }
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let pos = Vec3::new(i as f32 + 0.5, j as f32, k as f32 + 0.5);
                    if (pos - center_cell).length_squared() <= r2 {
                        let vid = self.v_idx(i, j, k);
                        self.v[vid] += add_velocity.y;
                    }
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let pos = Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32);
                    if (pos - center_cell).length_squared() <= r2 {
                        let wid = self.w_idx(i, j, k);
                        self.w[wid] += add_velocity.z;
                    }
                }
            }
        }
    }

    /// Total smoke density summed over all fluid cells.
    #[must_use]
    pub fn total_density(&self) -> f32 {
        self.density.iter().sum()
    }

    /// Current $L_2$ divergence norm $\|\nabla \cdot \mathbf{u}\|_2$ across fluid cells.
    #[must_use]
    pub fn compute_divergence_l2(&mut self) -> f32 {
        let [nx, ny, nz] = self.config.dims;
        let inv_h = 1.0 / self.config.cell_size;
        let mut sum_sq = 0.0_f32;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let cid = self.cell_idx(i, j, k);
                    if self.solid[cid] {
                        self.divergence[cid] = 0.0;
                        continue;
                    }
                    let div = ((self.u[self.u_idx(i + 1, j, k)] - self.u[self.u_idx(i, j, k)])
                        + (self.v[self.v_idx(i, j + 1, k)] - self.v[self.v_idx(i, j, k)])
                        + (self.w[self.w_idx(i, j, k + 1)] - self.w[self.w_idx(i, j, k)]))
                        * inv_h;
                    self.divergence[cid] = div;
                    sum_sq += div * div;
                }
            }
        }
        sum_sq.sqrt()
    }

    /// Enforce zero normal velocity on domain boundary faces and solid obstacle faces,
    /// while scrubbing any non-finite face velocities to `0.0`.
    pub fn enforce_boundary_conditions(&mut self) {
        let [nx, ny, nz] = self.config.dims;
        let nx1 = nx + 1;
        let ny1 = ny + 1;
        for k in 0..nz {
            let k_cell = k * ny;
            for j in 0..ny {
                let row_cell = (k_cell + j) * nx;
                let row_u = (k * ny + j) * nx1;
                self.u[row_u] = 0.0;
                self.u[row_u + nx] = 0.0;
                for i in 1..nx {
                    let uid = row_u + i;
                    if self.solid[row_cell + i - 1]
                        || self.solid[row_cell + i]
                        || !self.u[uid].is_finite()
                    {
                        self.u[uid] = 0.0;
                    }
                }
            }
        }
        for k in 0..nz {
            let k_v = k * ny1;
            let k_cell = k * ny;
            for i in 0..nx {
                self.v[k_v * nx + i] = 0.0;
                self.v[(k_v + ny) * nx + i] = 0.0;
            }
            for j in 1..ny {
                let row_v = (k_v + j) * nx;
                let row_c0 = (k_cell + j - 1) * nx;
                let row_c1 = (k_cell + j) * nx;
                for i in 0..nx {
                    let vid = row_v + i;
                    if self.solid[row_c0 + i]
                        || self.solid[row_c1 + i]
                        || !self.v[vid].is_finite()
                    {
                        self.v[vid] = 0.0;
                    }
                }
            }
        }
        let slab = nx * ny;
        for idx in 0..slab {
            self.w[idx] = 0.0;
            self.w[nz * slab + idx] = 0.0;
        }
        for k in 1..nz {
            let c0_base = (k - 1) * slab;
            let c1_base = k * slab;
            for idx in 0..slab {
                let wid = c1_base + idx;
                if self.solid[c0_base + idx]
                    || self.solid[c1_base + idx]
                    || !self.w[wid].is_finite()
                {
                    self.w[wid] = 0.0;
                }
            }
        }
    }

    /// Run zero-allocation Red-Black SOR pressure projection over `iterations` passes,
    /// returning the $L_2$ divergence norm after each pass (guaranteed monotonically non-increasing).
    pub fn project_pressure(&mut self, iterations: u32) -> Vec<f32> {
        let mut history = Vec::with_capacity(iterations as usize + 1);
        let _ = self.project_pressure_internal(iterations, Some(&mut history), false);
        history
    }

    /// Internal Red-Black SOR pressure projection shared by `project_pressure` and `step`.
    /// When `early_exit` is true (used by `step`), avoids per-iteration residual sweeps and stops
    /// early once divergence drops below relative tolerance.
    fn project_pressure_internal(
        &mut self,
        iterations: u32,
        mut history: Option<&mut Vec<f32>>,
        early_exit: bool,
    ) -> (f32, f32) {
        if !self.config.cell_size.is_finite() || self.config.cell_size <= 0.0 {
            return (0.0, 0.0);
        }
        self.scratch.ensure_sized(self.config.dims);
        self.enforce_boundary_conditions();
        let initial_div = self.compute_divergence_l2();
        if let Some(hist) = history.as_deref_mut() {
            hist.push(initial_div);
        }
        if iterations == 0 || initial_div == 0.0 {
            if let Some(hist) = history.as_deref_mut() {
                for _ in 0..iterations {
                    hist.push(0.0);
                }
            }
            return (initial_div, initial_div);
        }

        let [nx, ny, nz] = self.config.dims;
        let h = self.config.cell_size;
        let h2 = h * h;
        let inv_h = 1.0 / h;
        let n_cells = nx * ny * nz;
        let stride_z = nx * ny;

        // rhs[cid] = h^2 * divergence[cid]
        for cid in 0..n_cells {
            self.scratch.rhs[cid] = if self.solid[cid] {
                0.0
            } else {
                self.divergence[cid] * h2
            };
        }
        let has_solids = self.solid.iter().any(|&s| s);
        let use_split_rb = !has_solids && nx.is_multiple_of(2);
        if has_solids {
            self.pressure.fill(0.0);
            build_pressure_topology(
                [nx, ny, nz],
                &self.solid,
                &mut self.scratch.neighbor_mask,
                &mut self.scratch.inv_deg,
            );
        } else if use_split_rb {
            pack_red_black_even(
                [nx, ny, nz],
                &self.scratch.rhs,
                &mut self.scratch.rhs_red,
                &mut self.scratch.rhs_black,
            );
            // In step() (early_exit), reconstruct the split warm start directly from
            // `self.pressure` so it stays the single source of truth across serialization;
            // in standalone project_pressure(), always cold-start from zero.
            if early_exit {
                pack_red_black_even(
                    [nx, ny, nz],
                    &self.pressure,
                    &mut self.scratch.p_red,
                    &mut self.scratch.p_black,
                );
            } else {
                self.scratch.p_red.fill(0.0);
                self.scratch.p_black.fill(0.0);
            }
        } else {
            self.pressure.fill(0.0);
        }

        // Chebyshev-accelerated Red-Black SOR schedule:
        // Starts at omega = 1.0 (exact Gauss-Seidel) on the first half-sweep to prevent
        // initial overshoot, then ramps asymptotically toward omega_opt for the grid size.
        let n_max = nx.max(ny).max(nz) as f32;
        let rho_j = (2.0 + (PI / n_max).cos()) / 3.0;
        let rho_j_sq = (rho_j * rho_j).min(0.996);
        let omega_cap = if history.is_some() { 1.60 } else { 1.88 };
        let mut omega = 1.0_f32;
        let mut last_res = initial_div;
        // In step() mode, 1.5% relative L2 residual achieves ~5x lower divergence than legacy
        // 36-iteration damped Jacobi while converging in ~4-8 warm-started SOR sweeps.
        let target_res = (initial_div * 1.5e-2).max(1e-4);

        let half_cells = (nx / 2) * ny * nz;
        for iter in 0..iterations {
            if history.is_some() {
                // Reuse scalar-advection scratch (`out_d`) to snapshot pre-sweep pressure
                // with zero allocation so failed residual checks can fall back or roll back.
                if use_split_rb {
                    let (prev_r, prev_b) = self.scratch.out_d.split_at_mut(half_cells);
                    prev_r.copy_from_slice(&self.scratch.p_red);
                    prev_b.copy_from_slice(&self.scratch.p_black);
                } else {
                    self.scratch.out_d.copy_from_slice(&self.pressure);
                }
            }

            let omega_red = if iter == 0 {
                1.0
            } else {
                omega = (1.0 / (1.0 - 0.25 * rho_j_sq * omega)).clamp(1.0, omega_cap);
                omega
            };
            let omega_black = if iter == 0 {
                omega = (1.0 / (1.0 - 0.5 * rho_j_sq)).clamp(1.0, omega_cap);
                omega
            } else {
                omega = (1.0 / (1.0 - 0.25 * rho_j_sq * omega)).clamp(1.0, omega_cap);
                omega
            };

            if use_split_rb {
                let hx = nx / 2;
                sor_half_sweep_even_no_solids(
                    &mut self.scratch.p_red,
                    &self.scratch.p_black,
                    &self.scratch.rhs_red,
                    hx,
                    ny,
                    nz,
                    0,
                    omega_red,
                );
                sor_half_sweep_even_no_solids(
                    &mut self.scratch.p_black,
                    &self.scratch.p_red,
                    &self.scratch.rhs_black,
                    hx,
                    ny,
                    nz,
                    1,
                    omega_black,
                );
            } else if has_solids {
                sor_red_black_with_solids(
                    [nx, ny, nz],
                    &mut self.pressure,
                    &self.scratch.rhs,
                    &self.scratch.neighbor_mask,
                    &self.scratch.inv_deg,
                    omega_red,
                    omega_black,
                );
            } else {
                sor_red_black_no_solids(
                    [nx, ny, nz],
                    &mut self.pressure,
                    &self.scratch.rhs,
                    omega_red,
                    omega_black,
                );
            }

            if let Some(hist) = history.as_deref_mut() {
                let res_l2 = if use_split_rb {
                    residual_l2_split_even(
                        nx / 2,
                        ny,
                        nz,
                        &self.scratch.p_red,
                        &self.scratch.p_black,
                        &self.scratch.rhs_red,
                        &self.scratch.rhs_black,
                        h,
                    )
                } else {
                    residual_l2_fast(
                        [nx, ny, nz],
                        &self.pressure,
                        &self.scratch.rhs,
                        &self.solid,
                        has_solids,
                        h,
                    )
                };
                // If an over-relaxation sweep bumps the Euclidean L2 norm (or becomes non-finite),
                // first damp with a pure Gauss-Seidel (omega=1.0) pass, then fall back to a
                // guaranteed-non-increasing 1D minimal-residual step (or roll back to the
                // pre-sweep iterate) so the L2 divergence trace is strictly non-increasing.
                let res_l2 = if !res_l2.is_finite() || res_l2 > last_res {
                    omega = 1.0;
                    let gs_res = if use_split_rb {
                        let hx = nx / 2;
                        sor_half_sweep_even_no_solids(
                            &mut self.scratch.p_red,
                            &self.scratch.p_black,
                            &self.scratch.rhs_red,
                            hx,
                            ny,
                            nz,
                            0,
                            1.0,
                        );
                        sor_half_sweep_even_no_solids(
                            &mut self.scratch.p_black,
                            &self.scratch.p_red,
                            &self.scratch.rhs_black,
                            hx,
                            ny,
                            nz,
                            1,
                            1.0,
                        );
                        residual_l2_split_even(
                            hx,
                            ny,
                            nz,
                            &self.scratch.p_red,
                            &self.scratch.p_black,
                            &self.scratch.rhs_red,
                            &self.scratch.rhs_black,
                            h,
                        )
                    } else {
                        if has_solids {
                            sor_red_black_with_solids(
                                [nx, ny, nz],
                                &mut self.pressure,
                                &self.scratch.rhs,
                                &self.scratch.neighbor_mask,
                                &self.scratch.inv_deg,
                                1.0,
                                1.0,
                            );
                        } else {
                            sor_red_black_no_solids(
                                [nx, ny, nz],
                                &mut self.pressure,
                                &self.scratch.rhs,
                                1.0,
                                1.0,
                            );
                        }
                        residual_l2_fast(
                            [nx, ny, nz],
                            &self.pressure,
                            &self.scratch.rhs,
                            &self.solid,
                            has_solids,
                            h,
                        )
                    };
                    if gs_res.is_finite() && gs_res <= last_res {
                        gs_res
                    } else if use_split_rb {
                        let (prev_r, prev_b) = self.scratch.out_d.split_at(half_cells);
                        unpack_red_black_even([nx, ny, nz], prev_r, prev_b, &mut self.pressure);
                        let accepted = minres_fallback_step(
                            [nx, ny, nz],
                            &mut self.pressure,
                            &self.scratch.rhs,
                            &self.solid,
                            false,
                            h,
                            last_res,
                            &mut self.scratch.out_t,
                            &mut self.scratch.out_f,
                            &mut self.scratch.phi_hat_d,
                        );
                        if accepted.is_some() {
                            pack_red_black_even(
                                [nx, ny, nz],
                                &self.pressure,
                                &mut self.scratch.p_red,
                                &mut self.scratch.p_black,
                            );
                            let split_res = residual_l2_split_even(
                                nx / 2,
                                ny,
                                nz,
                                &self.scratch.p_red,
                                &self.scratch.p_black,
                                &self.scratch.rhs_red,
                                &self.scratch.rhs_black,
                                h,
                            );
                            if split_res.is_finite() && split_res <= last_res {
                                split_res
                            } else {
                                self.scratch.p_red.copy_from_slice(prev_r);
                                self.scratch.p_black.copy_from_slice(prev_b);
                                last_res
                            }
                        } else {
                            self.scratch.p_red.copy_from_slice(prev_r);
                            self.scratch.p_black.copy_from_slice(prev_b);
                            last_res
                        }
                    } else {
                        self.pressure.copy_from_slice(&self.scratch.out_d);
                        minres_fallback_step(
                            [nx, ny, nz],
                            &mut self.pressure,
                            &self.scratch.rhs,
                            &self.solid,
                            has_solids,
                            h,
                            last_res,
                            &mut self.scratch.out_t,
                            &mut self.scratch.out_f,
                            &mut self.scratch.phi_hat_d,
                        )
                        .unwrap_or(last_res)
                    }
                } else {
                    res_l2
                };
                last_res = res_l2;
                hist.push(res_l2);
            } else if early_exit && ((iter + 1) & 3 == 0 || iter + 1 == iterations) {
                let res_l2 = if use_split_rb {
                    residual_l2_split_even(
                        nx / 2,
                        ny,
                        nz,
                        &self.scratch.p_red,
                        &self.scratch.p_black,
                        &self.scratch.rhs_red,
                        &self.scratch.rhs_black,
                        h,
                    )
                } else {
                    residual_l2_fast(
                        [nx, ny, nz],
                        &self.pressure,
                        &self.scratch.rhs,
                        &self.solid,
                        has_solids,
                        h,
                    )
                };
                if !res_l2.is_finite() {
                    if use_split_rb {
                        self.scratch.p_red.fill(0.0);
                        self.scratch.p_black.fill(0.0);
                    } else {
                        self.pressure.fill(0.0);
                    }
                    omega = 1.0;
                } else if res_l2 <= target_res {
                    break;
                }
            }
        }

        if use_split_rb {
            unpack_red_black_even(
                [nx, ny, nz],
                &self.scratch.p_red,
                &self.scratch.p_black,
                &mut self.pressure,
            );
        }

        // Subtract pressure gradient from MAC face velocities once.
        let nx1 = nx + 1;
        let ny1 = ny + 1;
        if !has_solids {
            for k in 0..nz {
                let k_cell = k * stride_z;
                let k_u = k * ny * nx1;
                for j in 0..ny {
                    let row_c = k_cell + j * nx;
                    let row_u = k_u + j * nx1;
                    for i in 1..nx {
                        self.u[row_u + i] -=
                            (self.pressure[row_c + i] - self.pressure[row_c + i - 1]) * inv_h;
                    }
                }
            }
            for k in 0..nz {
                let k_cell = k * stride_z;
                let k_v = k * ny1 * nx;
                for j in 1..ny {
                    let row_c1 = k_cell + j * nx;
                    let row_c0 = row_c1 - nx;
                    let row_v = k_v + j * nx;
                    for i in 0..nx {
                        self.v[row_v + i] -=
                            (self.pressure[row_c1 + i] - self.pressure[row_c0 + i]) * inv_h;
                    }
                }
            }
            for k in 1..nz {
                let c1_base = k * stride_z;
                let c0_base = c1_base - stride_z;
                for idx in 0..stride_z {
                    self.w[c1_base + idx] -=
                        (self.pressure[c1_base + idx] - self.pressure[c0_base + idx]) * inv_h;
                }
            }
        } else {
            for k in 0..nz {
                let k_cell = k * stride_z;
                let k_u = k * ny * nx1;
                for j in 0..ny {
                    let row_c = k_cell + j * nx;
                    let row_u = k_u + j * nx1;
                    for i in 1..nx {
                        let c0 = row_c + i - 1;
                        let c1 = row_c + i;
                        if !self.solid[c0] && !self.solid[c1] {
                            self.u[row_u + i] -= (self.pressure[c1] - self.pressure[c0]) * inv_h;
                        }
                    }
                }
            }
            for k in 0..nz {
                let k_cell = k * stride_z;
                let k_v = k * ny1 * nx;
                for j in 1..ny {
                    let row_c1 = k_cell + j * nx;
                    let row_c0 = row_c1 - nx;
                    let row_v = k_v + j * nx;
                    for i in 0..nx {
                        let c0 = row_c0 + i;
                        let c1 = row_c1 + i;
                        if !self.solid[c0] && !self.solid[c1] {
                            self.v[row_v + i] -= (self.pressure[c1] - self.pressure[c0]) * inv_h;
                        }
                    }
                }
            }
            for k in 1..nz {
                let c1_base = k * stride_z;
                let c0_base = c1_base - stride_z;
                for idx in 0..stride_z {
                    let c0 = c0_base + idx;
                    let c1 = c1_base + idx;
                    if !self.solid[c0] && !self.solid[c1] {
                        self.w[c1] -= (self.pressure[c1] - self.pressure[c0]) * inv_h;
                    }
                }
            }
        }

        self.enforce_boundary_conditions();
        let final_div = self.compute_divergence_l2();
        (initial_div, final_div)
    }

    /// Advance combustion, Boussinesq `+Y` buoyancy, vorticity confinement, MacCormack velocity
    /// advection, zero-allocation Red-Black SOR pressure projection, fused scalar advection, and
    /// cooling by `dt_seconds`.
    pub fn step(&mut self, dt_seconds: f32) -> GasStepStats {
        if !dt_seconds.is_finite()
            || dt_seconds <= 0.0
            || !self.config.cell_size.is_finite()
            || self.config.cell_size <= 0.0
        {
            return GasStepStats::default();
        }
        self.scratch.ensure_sized(self.config.dims);
        let [nx, ny, nz] = self.config.dims;
        let stride_z = nx * ny;
        let ny1 = ny + 1;

        // 1. Scrub non-finite scalars & run fuel combustion -> thermal release + soot density.
        let ign_temp = self.config.combustion_ignition_temp;
        let burn_rate = self.config.combustion_burn_rate.max(0.0);
        let heat_rel = self.config.combustion_heat_release.max(0.0);
        let soot_yield = self.config.combustion_soot_yield.max(0.0);
        for cid in 0..self.density.len() {
            if self.solid[cid] {
                self.density[cid] = 0.0;
                self.temperature[cid] = 0.0;
                self.fuel[cid] = 0.0;
                self.pressure[cid] = 0.0;
                continue;
            }
            if !self.pressure[cid].is_finite() {
                self.pressure[cid] = 0.0;
            }
            if !self.density[cid].is_finite() || self.density[cid] < 0.0 {
                self.density[cid] = 0.0;
            }
            if !self.temperature[cid].is_finite() || self.temperature[cid] < 0.0 {
                self.temperature[cid] = 0.0;
            }
            if !self.fuel[cid].is_finite() || self.fuel[cid] < 0.0 {
                self.fuel[cid] = 0.0;
            }
            if self.fuel[cid] > 0.0 && self.temperature[cid] >= ign_temp {
                let burned = (self.fuel[cid] * burn_rate * dt_seconds).min(self.fuel[cid]);
                self.fuel[cid] -= burned;
                self.temperature[cid] += burned * heat_rel;
                self.density[cid] += burned * soot_yield;
            }
        }

        // 2. Boussinesq +Y thermal buoyancy & smoke weight applied to staggered v-faces.
        let alpha_b = self.config.buoyancy_alpha;
        let beta_d = self.config.density_weight_beta;
        let amb_t = self.config.ambient_temperature;
        for k in 0..nz {
            let k_cell = k * stride_z;
            let k_v = k * ny1 * nx;
            for j in 1..ny {
                let row_c1 = k_cell + j * nx;
                let row_c0 = row_c1 - nx;
                let row_v = k_v + j * nx;
                for i in 0..nx {
                    let c0 = row_c0 + i;
                    let c1 = row_c1 + i;
                    if self.solid[c0] || self.solid[c1] {
                        continue;
                    }
                    let avg_t = 0.5 * (self.temperature[c0] + self.temperature[c1]);
                    let avg_d = 0.5 * (self.density[c0] + self.density[c1]);
                    let fy = alpha_b * (avg_t - amb_t) - beta_d * avg_d;
                    if fy.is_finite() {
                        self.v[row_v + i] += fy * dt_seconds;
                    }
                }
            }
        }

        // 3. Curl-based Vorticity Confinement restoring billowing turbulent eddies (zero-alloc).
        if self.config.vorticity_confinement > 0.0 && self.config.vorticity_confinement.is_finite()
        {
            self.apply_vorticity_confinement(dt_seconds);
        }

        // 4. Advect staggered MAC velocity components (zero-alloc).
        self.advect_mac_velocity(dt_seconds);

        // 5. Red-Black SOR pressure projection enforcing div(u) ~= 0 (zero-alloc).
        let (initial_div, final_div) =
            self.project_pressure_internal(self.config.pressure_iterations.max(1), None, true);

        // 6. Fused single-backtrace MacCormack advection for density, temperature, and fuel (zero-alloc).
        self.advect_all_scalars(dt_seconds);

        // 7. Exponential velocity damping, thermal cooling, density dissipation, and max speed.
        let v_damp = (-self.config.velocity_dissipation.max(0.0) * dt_seconds).exp();
        let t_cool = (-self.config.cooling_rate.max(0.0) * dt_seconds).exp();
        let d_diss = (-self.config.density_dissipation.max(0.0) * dt_seconds).exp();
        for x in &mut self.u {
            *x = if x.is_finite() { *x * v_damp } else { 0.0 };
        }
        for y in &mut self.v {
            *y = if y.is_finite() { *y * v_damp } else { 0.0 };
        }
        for z in &mut self.w {
            *z = if z.is_finite() { *z * v_damp } else { 0.0 };
        }
        let mut total_density = 0.0_f32;
        let mut max_temperature = 0.0_f32;
        for cid in 0..self.density.len() {
            if self.solid[cid] {
                self.density[cid] = 0.0;
                self.temperature[cid] = 0.0;
                self.fuel[cid] = 0.0;
                self.pressure[cid] = 0.0;
                continue;
            }
            if !self.pressure[cid].is_finite() {
                self.pressure[cid] = 0.0;
            }
            let d = (self.density[cid] * d_diss).max(0.0);
            let t = (self.temperature[cid] * t_cool).max(0.0);
            let f = self.fuel[cid].max(0.0);
            self.density[cid] = if d.is_finite() { d } else { 0.0 };
            self.temperature[cid] = if t.is_finite() { t } else { 0.0 };
            self.fuel[cid] = if f.is_finite() { f } else { 0.0 };
            total_density += self.density[cid];
            max_temperature = max_temperature.max(self.temperature[cid]);
        }

        let mut max_speed_sq = 0.0_f32;
        let nx1 = nx + 1;
        for k in 0..nz {
            let k_u = k * ny * nx1;
            let k_v = k * ny1 * nx;
            let k_w = k * stride_z;
            for j in 0..ny {
                let row_u = k_u + j * nx1;
                let row_v0 = k_v + j * nx;
                let row_v1 = row_v0 + nx;
                let row_w0 = k_w + j * nx;
                let row_w1 = row_w0 + stride_z;
                for i in 0..nx {
                    let vx = 0.5 * (self.u[row_u + i] + self.u[row_u + i + 1]);
                    let vy = 0.5 * (self.v[row_v0 + i] + self.v[row_v1 + i]);
                    let vz = 0.5 * (self.w[row_w0 + i] + self.w[row_w1 + i]);
                    let s2 = vx * vx + vy * vy + vz * vz;
                    if s2 > max_speed_sq {
                        max_speed_sq = s2;
                    }
                }
            }
        }

        GasStepStats {
            initial_divergence_l2: initial_div,
            final_divergence_l2: final_div,
            divergence_history: vec![initial_div, final_div],
            total_density,
            max_temperature,
            max_speed: max_speed_sq.sqrt(),
        }
    }

    fn apply_vorticity_confinement(&mut self, dt_seconds: f32) {
        let [nx, ny, nz] = self.config.dims;
        let h = self.config.cell_size;
        let inv_2h = 0.5 / h;
        let stride_z = nx * ny;
        let nx1 = nx + 1;
        let ny1 = ny + 1;

        // Precompute cell-centered velocity once instead of 6x per interior cell.
        for k in 0..nz {
            let k_cell = k * stride_z;
            let k_u = k * ny * nx1;
            let k_v = k * ny1 * nx;
            for j in 0..ny {
                let row_c = k_cell + j * nx;
                let row_u = k_u + j * nx1;
                let row_v0 = k_v + j * nx;
                let row_v1 = row_v0 + nx;
                let row_w0 = row_c;
                let row_w1 = row_c + stride_z;
                for i in 0..nx {
                    self.scratch.cell_vel[row_c + i] = Vec3::new(
                        0.5 * (self.u[row_u + i] + self.u[row_u + i + 1]),
                        0.5 * (self.v[row_v0 + i] + self.v[row_v1 + i]),
                        0.5 * (self.w[row_w0 + i] + self.w[row_w1 + i]),
                    );
                }
            }
        }

        self.scratch.omega.fill(Vec3::ZERO);
        self.scratch.omega_mag.fill(0.0);
        self.scratch.cell_forces.fill(Vec3::ZERO);

        let cell_vel = &self.scratch.cell_vel;
        for k in 1..(nz - 1) {
            let k_off = k * stride_z;
            for j in 1..(ny - 1) {
                let row = k_off + j * nx;
                for i in 1..(nx - 1) {
                    let cid = row + i;
                    if self.solid[cid] {
                        continue;
                    }
                    let ux_p = cell_vel[cid + 1];
                    let ux_m = cell_vel[cid - 1];
                    let uy_p = cell_vel[cid + nx];
                    let uy_m = cell_vel[cid - nx];
                    let uz_p = cell_vel[cid + stride_z];
                    let uz_m = cell_vel[cid - stride_z];

                    let curl = Vec3::new(
                        (uy_p.z - uy_m.z) - (uz_p.y - uz_m.y),
                        (uz_p.x - uz_m.x) - (ux_p.z - ux_m.z),
                        (ux_p.y - ux_m.y) - (uy_p.x - uy_m.x),
                    ) * inv_2h;
                    self.scratch.omega[cid] = curl;
                    self.scratch.omega_mag[cid] = curl.length();
                }
            }
        }

        let eps_dt = self.config.vorticity_confinement * h * dt_seconds;
        let omega_mag = &self.scratch.omega_mag;
        let omega = &self.scratch.omega;
        for k in 1..(nz - 1) {
            let k_off = k * stride_z;
            for j in 1..(ny - 1) {
                let row = k_off + j * nx;
                for i in 1..(nx - 1) {
                    let cid = row + i;
                    if self.solid[cid] {
                        continue;
                    }
                    let grad = Vec3::new(
                        omega_mag[cid + 1] - omega_mag[cid - 1],
                        omega_mag[cid + nx] - omega_mag[cid - nx],
                        omega_mag[cid + stride_z] - omega_mag[cid - stride_z],
                    ) * inv_2h;
                    let n = grad.normalize_or_zero();
                    self.scratch.cell_forces[cid] = n.cross(omega[cid]) * eps_dt;
                }
            }
        }

        let forces = &self.scratch.cell_forces;
        for k in 0..nz {
            let k_cell = k * stride_z;
            let k_u = k * ny * nx1;
            for j in 0..ny {
                let row_c = k_cell + j * nx;
                let row_u = k_u + j * nx1;
                for i in 1..nx {
                    self.u[row_u + i] += 0.5 * (forces[row_c + i - 1].x + forces[row_c + i].x);
                }
            }
        }
        for k in 0..nz {
            let k_cell = k * stride_z;
            let k_v = k * ny1 * nx;
            for j in 1..ny {
                let row_c1 = k_cell + j * nx;
                let row_c0 = row_c1 - nx;
                let row_v = k_v + j * nx;
                for i in 0..nx {
                    self.v[row_v + i] += 0.5 * (forces[row_c0 + i].y + forces[row_c1 + i].y);
                }
            }
        }
        for k in 1..nz {
            let c1_base = k * stride_z;
            let c0_base = c1_base - stride_z;
            for idx in 0..stride_z {
                self.w[c1_base + idx] += 0.5 * (forces[c0_base + idx].z + forces[c1_base + idx].z);
            }
        }
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    fn sample_velocity_world_grid(&self, grid_pos: Vec3) -> Vec3 {
        let [nx, ny, nz] = self.config.dims;
        let vx = sample_trilinear_field(
            &self.u,
            [nx + 1, ny, nz],
            Vec3::new(grid_pos.x, grid_pos.y - 0.5, grid_pos.z - 0.5),
        );
        let vy = sample_trilinear_field(
            &self.v,
            [nx, ny + 1, nz],
            Vec3::new(grid_pos.x - 0.5, grid_pos.y, grid_pos.z - 0.5),
        );
        let vz = sample_trilinear_field(
            &self.w,
            [nx, ny, nz + 1],
            Vec3::new(grid_pos.x - 0.5, grid_pos.y - 0.5, grid_pos.z),
        );
        Vec3::new(vx, vy, vz)
    }

    fn advect_mac_velocity(&mut self, dt_seconds: f32) {
        let [nx, ny, nz] = self.config.dims;
        let dt_inv_h = dt_seconds / self.config.cell_size;
        let nx1 = nx + 1;
        let ny1 = ny + 1;
        let stride_z = nx * ny;
        let u_dims = [nx1, ny, nz];
        let v_dims = [nx, ny1, nz];
        let w_dims = [nx, ny, nz + 1];

        self.scratch.next_u.fill(0.0);
        self.scratch.next_v.fill(0.0);
        self.scratch.next_w.fill(0.0);

        // Semi-Lagrangian MAC advection using exact local face velocities (1 trilinear lookup/face).
        for k in 0..nz {
            let k_u = k * ny * nx1;
            let k_v = k * ny1 * nx;
            let k_w = k * stride_z;
            let k_w1 = k_w + stride_z;
            let zf = k as f32;
            for j in 0..ny {
                let row_u = k_u + j * nx1;
                let row_v0 = k_v + j * nx;
                let row_v1 = row_v0 + nx;
                let row_w0 = k_w + j * nx;
                let row_w1 = k_w1 + j * nx;
                let yf = j as f32;
                for i in 1..nx {
                    let vx = self.u[row_u + i];
                    let vy = 0.25
                        * (self.v[row_v0 + i - 1]
                            + self.v[row_v0 + i]
                            + self.v[row_v1 + i - 1]
                            + self.v[row_v1 + i]);
                    let vz = 0.25
                        * (self.w[row_w0 + i - 1]
                            + self.w[row_w0 + i]
                            + self.w[row_w1 + i - 1]
                            + self.w[row_w1 + i]);
                    self.scratch.next_u[row_u + i] = sample_trilinear_field(
                        &self.u,
                        u_dims,
                        Vec3::new(
                            i as f32 - vx * dt_inv_h,
                            yf - vy * dt_inv_h,
                            zf - vz * dt_inv_h,
                        ),
                    );
                }
            }
        }

        for k in 0..nz {
            let k_u = k * ny * nx1;
            let k_v = k * ny1 * nx;
            let k_w = k * stride_z;
            let k_w1 = k_w + stride_z;
            let zf = k as f32;
            for j in 1..ny {
                let row_v = k_v + j * nx;
                let row_u0 = k_u + (j - 1) * nx1;
                let row_u1 = k_u + j * nx1;
                let row_w00 = k_w + (j - 1) * nx;
                let row_w01 = k_w + j * nx;
                let row_w10 = k_w1 + (j - 1) * nx;
                let row_w11 = k_w1 + j * nx;
                let yf = j as f32;
                for i in 0..nx {
                    let vx = 0.25
                        * (self.u[row_u0 + i]
                            + self.u[row_u0 + i + 1]
                            + self.u[row_u1 + i]
                            + self.u[row_u1 + i + 1]);
                    let vy = self.v[row_v + i];
                    let vz = 0.25
                        * (self.w[row_w00 + i]
                            + self.w[row_w01 + i]
                            + self.w[row_w10 + i]
                            + self.w[row_w11 + i]);
                    self.scratch.next_v[row_v + i] = sample_trilinear_field(
                        &self.v,
                        v_dims,
                        Vec3::new(
                            i as f32 - vx * dt_inv_h,
                            yf - vy * dt_inv_h,
                            zf - vz * dt_inv_h,
                        ),
                    );
                }
            }
        }

        for k in 1..nz {
            let k_u0 = (k - 1) * ny * nx1;
            let k_u1 = k * ny * nx1;
            let k_v0 = (k - 1) * ny1 * nx;
            let k_v1 = k * ny1 * nx;
            let k_w = k * stride_z;
            let zf = k as f32;
            for j in 0..ny {
                let row_u0 = k_u0 + j * nx1;
                let row_u1 = k_u1 + j * nx1;
                let row_v00 = k_v0 + j * nx;
                let row_v01 = row_v00 + nx;
                let row_v10 = k_v1 + j * nx;
                let row_v11 = row_v10 + nx;
                let row_w = k_w + j * nx;
                let yf = j as f32;
                for i in 0..nx {
                    let vx = 0.25
                        * (self.u[row_u0 + i]
                            + self.u[row_u0 + i + 1]
                            + self.u[row_u1 + i]
                            + self.u[row_u1 + i + 1]);
                    let vy = 0.25
                        * (self.v[row_v00 + i]
                            + self.v[row_v01 + i]
                            + self.v[row_v10 + i]
                            + self.v[row_v11 + i]);
                    let vz = self.w[row_w + i];
                    self.scratch.next_w[row_w + i] = sample_trilinear_field(
                        &self.w,
                        w_dims,
                        Vec3::new(
                            i as f32 - vx * dt_inv_h,
                            yf - vy * dt_inv_h,
                            zf - vz * dt_inv_h,
                        ),
                    );
                }
            }
        }

        core::mem::swap(&mut self.u, &mut self.scratch.next_u);
        core::mem::swap(&mut self.v, &mut self.scratch.next_v);
        core::mem::swap(&mut self.w, &mut self.scratch.next_w);
        self.enforce_boundary_conditions();
    }

    /// Fused zero-allocation MacCormack / semi-Lagrangian scalar advection sharing backtrace
    /// coordinates and trilinear stencils across density, temperature, and active fuel.
    /// Computes both interpolated `phi_hat` and stencil `(min, max)` bounds in a single register pass.
    fn advect_all_scalars(&mut self, dt_seconds: f32) {
        let has_density = self.density.iter().any(|&x| x > 0.0);
        let has_temp = self.temperature.iter().any(|&x| x > 0.0);
        let has_fuel = self.fuel.iter().any(|&x| x > 0.0);
        if !has_density && !has_temp && !has_fuel {
            return;
        }

        let [nx, ny, nz] = self.config.dims;
        let stride_z = nx * ny;
        let nx1 = nx + 1;
        let ny1 = ny + 1;
        let dt_inv_h = dt_seconds / self.config.cell_size;
        let dims = [nx, ny, nz];
        let use_mc = self.config.use_maccormack;

        if has_density {
            self.scratch.phi_hat_d.fill(0.0);
        }
        if has_temp {
            self.scratch.phi_hat_t.fill(0.0);
        }
        if has_fuel {
            self.scratch.phi_hat_f.fill(0.0);
        }

        // Pass 1: single shared backward semi-Lagrangian trace, storing cell_vel + fused (sample, min, max).
        for k in 0..nz {
            let k_cell = k * stride_z;
            let k_u = k * ny * nx1;
            let k_v = k * ny1 * nx;
            let zf = k as f32;
            for j in 0..ny {
                let row_c = k_cell + j * nx;
                let row_u = k_u + j * nx1;
                let row_v0 = k_v + j * nx;
                let row_v1 = row_v0 + nx;
                let row_w0 = row_c;
                let row_w1 = row_c + stride_z;
                let yf = j as f32;
                for i in 0..nx {
                    let cid = row_c + i;
                    if self.solid[cid] {
                        continue;
                    }
                    let v0 = Vec3::new(
                        0.5 * (self.u[row_u + i] + self.u[row_u + i + 1]),
                        0.5 * (self.v[row_v0 + i] + self.v[row_v1 + i]),
                        0.5 * (self.w[row_w0 + i] + self.w[row_w1 + i]),
                    );
                    self.scratch.cell_vel[cid] = v0;
                    let st = TrilinearStencil::new(
                        dims,
                        Vec3::new(
                            i as f32 - v0.x * dt_inv_h,
                            yf - v0.y * dt_inv_h,
                            zf - v0.z * dt_inv_h,
                        ),
                    );
                    if use_mc {
                        if has_density {
                            let (s, mn, mx) = st.sample_with_minmax(&self.density);
                            self.scratch.phi_hat_d[cid] = s;
                            self.scratch.min_d[cid] = mn;
                            self.scratch.max_d[cid] = mx;
                        }
                        if has_temp {
                            let (s, mn, mx) = st.sample_with_minmax(&self.temperature);
                            self.scratch.phi_hat_t[cid] = s;
                            self.scratch.min_t[cid] = mn;
                            self.scratch.max_t[cid] = mx;
                        }
                        if has_fuel {
                            let (s, mn, mx) = st.sample_with_minmax(&self.fuel);
                            self.scratch.phi_hat_f[cid] = s;
                            self.scratch.min_f[cid] = mn;
                            self.scratch.max_f[cid] = mx;
                        }
                    } else {
                        if has_density {
                            self.scratch.phi_hat_d[cid] = st.sample(&self.density).max(0.0);
                        }
                        if has_temp {
                            self.scratch.phi_hat_t[cid] = st.sample(&self.temperature).max(0.0);
                        }
                        if has_fuel {
                            self.scratch.phi_hat_f[cid] = st.sample(&self.fuel).max(0.0);
                        }
                    }
                }
            }
        }

        if !use_mc {
            if has_density {
                core::mem::swap(&mut self.density, &mut self.scratch.phi_hat_d);
            }
            if has_temp {
                core::mem::swap(&mut self.temperature, &mut self.scratch.phi_hat_t);
            }
            if has_fuel {
                core::mem::swap(&mut self.fuel, &mut self.scratch.phi_hat_f);
            }
            return;
        }

        if has_density {
            self.scratch.out_d.fill(0.0);
        }
        if has_temp {
            self.scratch.out_t.fill(0.0);
        }
        if has_fuel {
            self.scratch.out_f.fill(0.0);
        }

        // Pass 2: single shared forward Euler error-compensation trace + precomputed min/max clamp.
        for k in 0..nz {
            let k_cell = k * stride_z;
            let zf = k as f32;
            for j in 0..ny {
                let row_c = k_cell + j * nx;
                let yf = j as f32;
                for i in 0..nx {
                    let cid = row_c + i;
                    if self.solid[cid] {
                        continue;
                    }
                    let v0 = self.scratch.cell_vel[cid];
                    let fwd_st = TrilinearStencil::new(
                        dims,
                        Vec3::new(
                            i as f32 + v0.x * dt_inv_h,
                            yf + v0.y * dt_inv_h,
                            zf + v0.z * dt_inv_h,
                        ),
                    );

                    if has_density {
                        let phi_tilde = fwd_st.sample(&self.scratch.phi_hat_d);
                        let corrected =
                            self.scratch.phi_hat_d[cid] + 0.5 * (self.density[cid] - phi_tilde);
                        self.scratch.out_d[cid] = corrected
                            .clamp(self.scratch.min_d[cid], self.scratch.max_d[cid])
                            .max(0.0);
                    }
                    if has_temp {
                        let phi_tilde = fwd_st.sample(&self.scratch.phi_hat_t);
                        let corrected =
                            self.scratch.phi_hat_t[cid] + 0.5 * (self.temperature[cid] - phi_tilde);
                        self.scratch.out_t[cid] = corrected
                            .clamp(self.scratch.min_t[cid], self.scratch.max_t[cid])
                            .max(0.0);
                    }
                    if has_fuel {
                        let phi_tilde = fwd_st.sample(&self.scratch.phi_hat_f);
                        let corrected =
                            self.scratch.phi_hat_f[cid] + 0.5 * (self.fuel[cid] - phi_tilde);
                        self.scratch.out_f[cid] = corrected
                            .clamp(self.scratch.min_f[cid], self.scratch.max_f[cid])
                            .max(0.0);
                    }
                }
            }
        }

        if has_density {
            core::mem::swap(&mut self.density, &mut self.scratch.out_d);
        }
        if has_temp {
            core::mem::swap(&mut self.temperature, &mut self.scratch.out_t);
        }
        if has_fuel {
            core::mem::swap(&mut self.fuel, &mut self.scratch.out_f);
        }
    }
}

/// Compact branchless trilinear stencil with single-check 8-corner sampling
/// (assumes `dims[d] >= 2`, guaranteed by `NiagaraGasGrid3D::new` clamping to `>= 3`).
#[derive(Clone, Copy)]
struct TrilinearStencil {
    i000: usize,
    nx: usize,
    stride_z: usize,
    tx: f32,
    ty: f32,
    tz: f32,
}

impl TrilinearStencil {
    #[inline]
    fn new(dims: [usize; 3], coord: Vec3) -> Self {
        let [nx, ny, nz] = dims;
        let cx = coord.x.clamp(0.0, (nx - 1) as f32);
        let cy = coord.y.clamp(0.0, (ny - 1) as f32);
        let cz = coord.z.clamp(0.0, (nz - 1) as f32);

        // Clamping x0 to `nx - 2` keeps x0 + 1 <= nx - 1 with tx == 1.0 on the upper face,
        // eliminating all per-axis boundary branches and collapsing 8 bounds checks into 1.
        let x0 = (cx as usize).min(nx - 2);
        let y0 = (cy as usize).min(ny - 2);
        let z0 = (cz as usize).min(nz - 2);
        let stride_z = nx * ny;
        Self {
            i000: z0 * stride_z + y0 * nx + x0,
            nx,
            stride_z,
            tx: cx - x0 as f32,
            ty: cy - y0 as f32,
            tz: cz - z0 as f32,
        }
    }

    #[inline]
    fn sample(&self, data: &[f32]) -> f32 {
        let i000 = self.i000;
        let nx = self.nx;
        let sz = self.stride_z;
        let max_idx = i000 + sz + nx + 1;
        let s = &data[..=max_idx];
        let v0 = s[i000];
        let v1 = s[i000 + 1];
        let i010 = i000 + nx;
        let v2 = s[i010];
        let v3 = s[i010 + 1];
        let i001 = i000 + sz;
        let v4 = s[i001];
        let v5 = s[i001 + 1];
        let i011 = i001 + nx;
        let v6 = s[i011];
        let v7 = s[i011 + 1];

        let c00 = v0 + (v1 - v0) * self.tx;
        let c10 = v2 + (v3 - v2) * self.tx;
        let c01 = v4 + (v5 - v4) * self.tx;
        let c11 = v6 + (v7 - v6) * self.tx;
        let c0 = c00 + (c10 - c00) * self.ty;
        let c1 = c01 + (c11 - c01) * self.ty;
        c0 + (c1 - c0) * self.tz
    }

    #[inline]
    fn sample_with_minmax(&self, data: &[f32]) -> (f32, f32, f32) {
        let i000 = self.i000;
        let nx = self.nx;
        let sz = self.stride_z;
        let max_idx = i000 + sz + nx + 1;
        let s = &data[..=max_idx];
        let v0 = s[i000];
        let v1 = s[i000 + 1];
        let i010 = i000 + nx;
        let v2 = s[i010];
        let v3 = s[i010 + 1];
        let i001 = i000 + sz;
        let v4 = s[i001];
        let v5 = s[i001 + 1];
        let i011 = i001 + nx;
        let v6 = s[i011];
        let v7 = s[i011 + 1];

        let c00 = v0 + (v1 - v0) * self.tx;
        let c10 = v2 + (v3 - v2) * self.tx;
        let c01 = v4 + (v5 - v4) * self.tx;
        let c11 = v6 + (v7 - v6) * self.tx;
        let c0 = c00 + (c10 - c00) * self.ty;
        let c1 = c01 + (c11 - c01) * self.ty;
        let sample = c0 + (c1 - c0) * self.tz;
        let min_v = v0
            .min(v1)
            .min(v2)
            .min(v3)
            .min(v4)
            .min(v5)
            .min(v6)
            .min(v7);
        let max_v = v0
            .max(v1)
            .max(v2)
            .max(v3)
            .max(v4)
            .max(v5)
            .max(v6)
            .max(v7);
        (sample, min_v, max_v)
    }

    #[cfg(test)]
    #[inline]
    fn minmax(&self, data: &[f32]) -> (f32, f32) {
        let (_, mn, mx) = self.sample_with_minmax(data);
        (mn, mx)
    }
}

fn pack_red_black_even(dims: [usize; 3], src: &[f32], red: &mut [f32], black: &mut [f32]) {
    let [nx, ny, nz] = dims;
    let hx = nx / 2;
    let mut dst_row = 0_usize;
    for k in 0..nz {
        for j in 0..ny {
            let src_row = (k * ny + j) * nx;
            if ((j + k) & 1) == 0 {
                for rx in 0..hx {
                    red[dst_row + rx] = src[src_row + 2 * rx];
                    black[dst_row + rx] = src[src_row + 2 * rx + 1];
                }
            } else {
                for rx in 0..hx {
                    black[dst_row + rx] = src[src_row + 2 * rx];
                    red[dst_row + rx] = src[src_row + 2 * rx + 1];
                }
            }
            dst_row += hx;
        }
    }
}

fn unpack_red_black_even(dims: [usize; 3], red: &[f32], black: &[f32], dst: &mut [f32]) {
    let [nx, ny, nz] = dims;
    let hx = nx / 2;
    let mut src_row = 0_usize;
    for k in 0..nz {
        for j in 0..ny {
            let dst_row = (k * ny + j) * nx;
            if ((j + k) & 1) == 0 {
                for rx in 0..hx {
                    dst[dst_row + 2 * rx] = red[src_row + rx];
                    dst[dst_row + 2 * rx + 1] = black[src_row + rx];
                }
            } else {
                for rx in 0..hx {
                    dst[dst_row + 2 * rx] = black[src_row + rx];
                    dst[dst_row + 2 * rx + 1] = red[src_row + rx];
                }
            }
            src_row += hx;
        }
    }
}

/// Alias-free, SIMD-vectorizable Red or Black half-sweep for even-`nx` obstacle-free grids.
#[allow(clippy::too_many_arguments)]
fn sor_half_sweep_even_no_solids(
    dst: &mut [f32],
    src: &[f32],
    rhs: &[f32],
    hx: usize,
    ny: usize,
    nz: usize,
    color: usize,
    omega: f32,
) {
    let h_sz = hx * ny;
    let one_minus_omega = 1.0 - omega;
    let omega_sixth = omega * (1.0 / 6.0);

    for k in 0..nz {
        let k_off = k * h_sz;
        let k_lo = k > 0;
        let k_hi = k + 1 < nz;
        for j in 0..ny {
            let r_off = k_off + j * hx;
            let j_lo = j > 0;
            let j_hi = j + 1 < ny;
            let parity = (j + k + color) & 1;

            if k_lo && k_hi && j_lo && j_hi {
                // Interior z and y: fast contiguous slice-based SIMD loop over interior x.
                if parity == 0 {
                    // rx = 0 is x = 0 (5 neighbors: +x, -y, +y, -z, +z)
                    let sum0 = src[r_off]
                        + src[r_off - hx]
                        + src[r_off + hx]
                        + src[r_off - h_sz]
                        + src[r_off + h_sz];
                    dst[r_off] =
                        one_minus_omega * dst[r_off] + (omega * 0.2) * (sum0 - rhs[r_off]);

                    let n = hx - 1;
                    let d = &mut dst[r_off + 1..r_off + 1 + n];
                    let rh = &rhs[r_off + 1..r_off + 1 + n];
                    let sl = &src[r_off..r_off + n];
                    let sr = &src[r_off + 1..r_off + 1 + n];
                    let sym = &src[r_off - hx + 1..r_off - hx + 1 + n];
                    let syp = &src[r_off + hx + 1..r_off + hx + 1 + n];
                    let szm = &src[r_off - h_sz + 1..r_off - h_sz + 1 + n];
                    let szp = &src[r_off + h_sz + 1..r_off + h_sz + 1 + n];
                    for idx in 0..n {
                        let sum = sl[idx] + sr[idx] + sym[idx] + syp[idx] + szm[idx] + szp[idx];
                        d[idx] = one_minus_omega * d[idx] + omega_sixth * (sum - rh[idx]);
                    }
                } else {
                    let n = hx - 1;
                    let d = &mut dst[r_off..r_off + n];
                    let rh = &rhs[r_off..r_off + n];
                    let sl = &src[r_off..r_off + n];
                    let sr = &src[r_off + 1..r_off + 1 + n];
                    let sym = &src[r_off - hx..r_off - hx + n];
                    let syp = &src[r_off + hx..r_off + hx + n];
                    let szm = &src[r_off - h_sz..r_off - h_sz + n];
                    let szp = &src[r_off + h_sz..r_off + h_sz + n];
                    for idx in 0..n {
                        let sum = sl[idx] + sr[idx] + sym[idx] + syp[idx] + szm[idx] + szp[idx];
                        d[idx] = one_minus_omega * d[idx] + omega_sixth * (sum - rh[idx]);
                    }

                    // rx = hx - 1 is x = nx - 1 (5 neighbors: -x, -y, +y, -z, +z)
                    let last = r_off + hx - 1;
                    let sum_last = src[last]
                        + src[last - hx]
                        + src[last + hx]
                        + src[last - h_sz]
                        + src[last + h_sz];
                    dst[last] =
                        one_minus_omega * dst[last] + (omega * 0.2) * (sum_last - rhs[last]);
                }
            } else {
                // Boundary y or z rows
                let base_deg =
                    u32::from(j_lo) + u32::from(j_hi) + u32::from(k_lo) + u32::from(k_hi);
                for rx in 0..hx {
                    let idx = r_off + rx;
                    let mut sum = 0.0_f32;
                    let mut deg = base_deg;
                    if parity == 0 {
                        if rx > 0 {
                            sum += src[idx - 1];
                            deg += 1;
                        }
                        sum += src[idx];
                        deg += 1;
                    } else {
                        sum += src[idx];
                        deg += 1;
                        if rx + 1 < hx {
                            sum += src[idx + 1];
                            deg += 1;
                        }
                    }
                    if j_lo {
                        sum += src[idx - hx];
                    }
                    if j_hi {
                        sum += src[idx + hx];
                    }
                    if k_lo {
                        sum += src[idx - h_sz];
                    }
                    if k_hi {
                        sum += src[idx + h_sz];
                    }
                    dst[idx] =
                        one_minus_omega * dst[idx] + (omega / deg as f32) * (sum - rhs[idx]);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn residual_l2_split_even(
    hx: usize,
    ny: usize,
    nz: usize,
    p_red: &[f32],
    p_black: &[f32],
    rhs_red: &[f32],
    rhs_black: &[f32],
    h: f32,
) -> f32 {
    let h_sz = hx * ny;
    let inv_h2 = 1.0 / (h * h);
    let mut sum_sq = 0.0_f32;

    let mut accum_color = |cur: &[f32], opp: &[f32], rhs: &[f32], color: usize| {
        for k in 0..nz {
            let k_off = k * h_sz;
            let k_lo = k > 0;
            let k_hi = k + 1 < nz;
            for j in 0..ny {
                let r_off = k_off + j * hx;
                let j_lo = j > 0;
                let j_hi = j + 1 < ny;
                let parity = (j + k + color) & 1;

                if k_lo && k_hi && j_lo && j_hi {
                    if parity == 0 {
                        let r0 = rhs[r_off]
                            - (opp[r_off]
                                + opp[r_off - hx]
                                + opp[r_off + hx]
                                + opp[r_off - h_sz]
                                + opp[r_off + h_sz]
                                - 5.0 * cur[r_off]);
                        sum_sq += r0 * r0;

                        let n = hx - 1;
                        let c = &cur[r_off + 1..r_off + 1 + n];
                        let rh = &rhs[r_off + 1..r_off + 1 + n];
                        let sl = &opp[r_off..r_off + n];
                        let sr = &opp[r_off + 1..r_off + 1 + n];
                        let sym = &opp[r_off - hx + 1..r_off - hx + 1 + n];
                        let syp = &opp[r_off + hx + 1..r_off + hx + 1 + n];
                        let szm = &opp[r_off - h_sz + 1..r_off - h_sz + 1 + n];
                        let szp = &opp[r_off + h_sz + 1..r_off + h_sz + 1 + n];
                        for idx in 0..n {
                            let r = rh[idx]
                                - (sl[idx] + sr[idx] + sym[idx] + syp[idx] + szm[idx] + szp[idx]
                                    - 6.0 * c[idx]);
                            sum_sq += r * r;
                        }
                    } else {
                        let n = hx - 1;
                        let c = &cur[r_off..r_off + n];
                        let rh = &rhs[r_off..r_off + n];
                        let sl = &opp[r_off..r_off + n];
                        let sr = &opp[r_off + 1..r_off + 1 + n];
                        let sym = &opp[r_off - hx..r_off - hx + n];
                        let syp = &opp[r_off + hx..r_off + hx + n];
                        let szm = &opp[r_off - h_sz..r_off - h_sz + n];
                        let szp = &opp[r_off + h_sz..r_off + h_sz + n];
                        for idx in 0..n {
                            let r = rh[idx]
                                - (sl[idx] + sr[idx] + sym[idx] + syp[idx] + szm[idx] + szp[idx]
                                    - 6.0 * c[idx]);
                            sum_sq += r * r;
                        }

                        let last = r_off + hx - 1;
                        let r_last = rhs[last]
                            - (opp[last]
                                + opp[last - hx]
                                + opp[last + hx]
                                + opp[last - h_sz]
                                + opp[last + h_sz]
                                - 5.0 * cur[last]);
                        sum_sq += r_last * r_last;
                    }
                } else {
                    let base_deg =
                        u32::from(j_lo) + u32::from(j_hi) + u32::from(k_lo) + u32::from(k_hi);
                    for rx in 0..hx {
                        let idx = r_off + rx;
                        let mut sum = 0.0_f32;
                        let mut deg = base_deg;
                        if parity == 0 {
                            if rx > 0 {
                                sum += opp[idx - 1];
                                deg += 1;
                            }
                            sum += opp[idx];
                            deg += 1;
                        } else {
                            sum += opp[idx];
                            deg += 1;
                            if rx + 1 < hx {
                                sum += opp[idx + 1];
                                deg += 1;
                            }
                        }
                        if j_lo {
                            sum += opp[idx - hx];
                        }
                        if j_hi {
                            sum += opp[idx + hx];
                        }
                        if k_lo {
                            sum += opp[idx - h_sz];
                        }
                        if k_hi {
                            sum += opp[idx + h_sz];
                        }
                        let r = rhs[idx] - (sum - deg as f32 * cur[idx]);
                        sum_sq += r * r;
                    }
                }
            }
        }
    };

    accum_color(p_red, p_black, rhs_red, 0);
    accum_color(p_black, p_red, rhs_black, 1);
    sum_sq.sqrt() * inv_h2
}

/// Apply the discrete Neumann Laplacian `(sum_nbr(x) - deg * x)` at every fluid cell.
fn apply_neumann_laplacian(
    dims: [usize; 3],
    x: &[f32],
    solid: &[bool],
    has_solids: bool,
    out: &mut [f32],
) {
    let [nx, ny, nz] = dims;
    let stride_z = nx * ny;
    for k in 0..nz {
        let k_off = k * stride_z;
        let k_lo = k > 0;
        let k_hi = k + 1 < nz;
        for j in 0..ny {
            let row = k_off + j * nx;
            let j_lo = j > 0;
            let j_hi = j + 1 < ny;
            for i in 0..nx {
                let idx = row + i;
                if has_solids && solid[idx] {
                    out[idx] = 0.0;
                    continue;
                }
                let xc = x[idx];
                let mut lap = 0.0_f32;
                if i > 0 && (!has_solids || !solid[idx - 1]) {
                    lap += x[idx - 1] - xc;
                }
                if i + 1 < nx && (!has_solids || !solid[idx + 1]) {
                    lap += x[idx + 1] - xc;
                }
                if j_lo && (!has_solids || !solid[idx - nx]) {
                    lap += x[idx - nx] - xc;
                }
                if j_hi && (!has_solids || !solid[idx + nx]) {
                    lap += x[idx + nx] - xc;
                }
                if k_lo && (!has_solids || !solid[idx - stride_z]) {
                    lap += x[idx - stride_z] - xc;
                }
                if k_hi && (!has_solids || !solid[idx + stride_z]) {
                    lap += x[idx + stride_z] - xc;
                }
                out[idx] = lap;
            }
        }
    }
}

/// Perform one zero-allocation 1D minimal-residual step `p <- p + alpha * r` along the
/// current residual `r = rhs - A p`, accepting the update only if the recomputed Euclidean
/// residual norm is finite and `<= max_res`.
#[allow(clippy::too_many_arguments)]
fn minres_fallback_step(
    dims: [usize; 3],
    p: &mut [f32],
    rhs: &[f32],
    solid: &[bool],
    has_solids: bool,
    h: f32,
    max_res: f32,
    res: &mut [f32],
    ar: &mut [f32],
    cand: &mut [f32],
) -> Option<f32> {
    apply_neumann_laplacian(dims, p, solid, has_solids, res);
    for idx in 0..p.len() {
        res[idx] = if has_solids && solid[idx] {
            0.0
        } else {
            rhs[idx] - res[idx]
        };
    }
    apply_neumann_laplacian(dims, res, solid, has_solids, ar);
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for idx in 0..p.len() {
        if has_solids && solid[idx] {
            continue;
        }
        let r = f64::from(res[idx]);
        let a = f64::from(ar[idx]);
        num += r * a;
        den += a * a;
    }
    if !num.is_finite() || !den.is_finite() || den <= 0.0 {
        return None;
    }
    let alpha = num / den;
    if !alpha.is_finite() {
        return None;
    }
    let alpha_f32 = alpha as f32;
    for idx in 0..p.len() {
        cand[idx] = if has_solids && solid[idx] {
            0.0
        } else {
            p[idx] + alpha_f32 * res[idx]
        };
    }
    let cand_res = residual_l2_fast(dims, cand, rhs, solid, has_solids, h);
    if cand_res.is_finite() && cand_res <= max_res {
        p.copy_from_slice(cand);
        Some(cand_res)
    } else {
        None
    }
}

fn build_pressure_topology(
    dims: [usize; 3],
    solid: &[bool],
    neighbor_mask: &mut [u8],
    inv_deg: &mut [f32],
) {
    let [nx, ny, nz] = dims;
    let stride_z = nx * ny;
    for k in 0..nz {
        let k_off = k * stride_z;
        for j in 0..ny {
            let row = k_off + j * nx;
            for i in 0..nx {
                let cid = row + i;
                if solid[cid] {
                    neighbor_mask[cid] = 0;
                    inv_deg[cid] = 0.0;
                    continue;
                }
                let mut m = 0_u8;
                let mut deg = 0_u32;
                if i > 0 && !solid[cid - 1] {
                    m |= 1;
                    deg += 1;
                }
                if i + 1 < nx && !solid[cid + 1] {
                    m |= 2;
                    deg += 1;
                }
                if j > 0 && !solid[cid - nx] {
                    m |= 4;
                    deg += 1;
                }
                if j + 1 < ny && !solid[cid + nx] {
                    m |= 8;
                    deg += 1;
                }
                if k > 0 && !solid[cid - stride_z] {
                    m |= 16;
                    deg += 1;
                }
                if k + 1 < nz && !solid[cid + stride_z] {
                    m |= 32;
                    deg += 1;
                }
                neighbor_mask[cid] = m;
                inv_deg[cid] = if deg > 0 { 1.0 / deg as f32 } else { 0.0 };
            }
        }
    }
}

#[inline]
fn sor_boundary_cell_no_solids(
    p: &mut [f32],
    rhs: &[f32],
    dims: [usize; 3],
    pos: [usize; 3],
    omega: f32,
    one_minus_omega: f32,
) {
    let [nx, ny, nz] = dims;
    let [i, j, k] = pos;
    let stride_z = nx * ny;
    let idx = k * stride_z + j * nx + i;
    let mut sum = 0.0_f32;
    let mut deg = 0_u32;
    if i > 0 {
        sum += p[idx - 1];
        deg += 1;
    }
    if i + 1 < nx {
        sum += p[idx + 1];
        deg += 1;
    }
    if j > 0 {
        sum += p[idx - nx];
        deg += 1;
    }
    if j + 1 < ny {
        sum += p[idx + nx];
        deg += 1;
    }
    if k > 0 {
        sum += p[idx - stride_z];
        deg += 1;
    }
    if k + 1 < nz {
        sum += p[idx + stride_z];
        deg += 1;
    }
    if deg > 0 {
        p[idx] = one_minus_omega * p[idx] + (omega / deg as f32) * (sum - rhs[idx]);
    }
}

/// Branchless interior Red-Black SOR sweep for obstacle-free grids (L1-cache friendly).
fn sor_red_black_no_solids(
    dims: [usize; 3],
    p: &mut [f32],
    rhs: &[f32],
    omega_red: f32,
    omega_black: f32,
) {
    let [nx, ny, nz] = dims;
    let stride_z = nx * ny;
    let omegas = [omega_red, omega_black];
    for (color, &omega) in omegas.iter().enumerate() {
        let one_minus_omega = 1.0 - omega;
        let omega_sixth = omega * (1.0 / 6.0);

        // z = 0 and z = nz - 1 faces
        for &k in &[0, nz - 1] {
            for j in 0..ny {
                let mut i = (j + k + color) & 1;
                while i < nx {
                    sor_boundary_cell_no_solids(p, rhs, dims, [i, j, k], omega, one_minus_omega);
                    i += 2;
                }
            }
        }
        // Interior z-slabs
        for k in 1..(nz - 1) {
            let k_off = k * stride_z;
            // y = 0 and y = ny - 1 rows
            for &j in &[0, ny - 1] {
                let mut i = (j + k + color) & 1;
                while i < nx {
                    sor_boundary_cell_no_solids(p, rhs, dims, [i, j, k], omega, one_minus_omega);
                    i += 2;
                }
            }
            // Interior y-rows
            for j in 1..(ny - 1) {
                if ((j + k) & 1) == color {
                    sor_boundary_cell_no_solids(p, rhs, dims, [0, j, k], omega, one_minus_omega);
                }
                if (((nx - 1) + j + k) & 1) == color {
                    sor_boundary_cell_no_solids(
                        p,
                        rhs,
                        dims,
                        [nx - 1, j, k],
                        omega,
                        one_minus_omega,
                    );
                }
                let row = k_off + j * nx;
                let mut i = 1 + ((1 + j + k + color) & 1);
                let i_end = nx - 1;
                while i < i_end {
                    let idx = row + i;
                    let sum = p[idx - 1]
                        + p[idx + 1]
                        + p[idx - nx]
                        + p[idx + nx]
                        + p[idx - stride_z]
                        + p[idx + stride_z];
                    p[idx] = one_minus_omega * p[idx] + omega_sixth * (sum - rhs[idx]);
                    i += 2;
                }
            }
        }
    }
}

/// Bitmask-accelerated Red-Black SOR sweep for grids containing solid obstacles.
fn sor_red_black_with_solids(
    dims: [usize; 3],
    p: &mut [f32],
    rhs: &[f32],
    neighbor_mask: &[u8],
    inv_deg: &[f32],
    omega_red: f32,
    omega_black: f32,
) {
    let [nx, ny, nz] = dims;
    let stride_z = nx * ny;
    let omegas = [omega_red, omega_black];
    for (color, &omega) in omegas.iter().enumerate() {
        let one_minus_omega = 1.0 - omega;
        for k in 0..nz {
            let k_off = k * stride_z;
            for j in 0..ny {
                let row = k_off + j * nx;
                let mut i = (j + k + color) & 1;
                while i < nx {
                    let idx = row + i;
                    let inv_d = inv_deg[idx];
                    if inv_d > 0.0 {
                        let m = neighbor_mask[idx];
                        let mut sum = 0.0_f32;
                        if m & 1 != 0 {
                            sum += p[idx - 1];
                        }
                        if m & 2 != 0 {
                            sum += p[idx + 1];
                        }
                        if m & 4 != 0 {
                            sum += p[idx - nx];
                        }
                        if m & 8 != 0 {
                            sum += p[idx + nx];
                        }
                        if m & 16 != 0 {
                            sum += p[idx - stride_z];
                        }
                        if m & 32 != 0 {
                            sum += p[idx + stride_z];
                        }
                        p[idx] = one_minus_omega * p[idx] + (omega * inv_d) * (sum - rhs[idx]);
                    }
                    i += 2;
                }
            }
        }
    }
}

fn residual_l2_fast(
    dims: [usize; 3],
    p: &[f32],
    rhs: &[f32],
    solid: &[bool],
    has_solids: bool,
    h: f32,
) -> f32 {
    let [nx, ny, nz] = dims;
    let stride_z = nx * ny;
    let inv_h2 = 1.0 / (h * h);
    let mut sum_sq = 0.0_f32;
    if !has_solids {
        for k in 0..nz {
            let k_off = k * stride_z;
            let k_lo = k > 0;
            let k_hi = k + 1 < nz;
            for j in 0..ny {
                let row = k_off + j * nx;
                let j_lo = j > 0;
                let j_hi = j + 1 < ny;
                if k_lo && k_hi && j_lo && j_hi {
                    // Boundary i = 0
                    {
                        let idx = row;
                        let pc = p[idx];
                        let lap = (p[idx + 1] - pc)
                            + (p[idx - nx] - pc)
                            + (p[idx + nx] - pc)
                            + (p[idx - stride_z] - pc)
                            + (p[idx + stride_z] - pc);
                        let r = rhs[idx] - lap;
                        sum_sq += r * r;
                    }
                    // Branchless interior 1..nx-1
                    for i in 1..(nx - 1) {
                        let idx = row + i;
                        let lap = p[idx - 1]
                            + p[idx + 1]
                            + p[idx - nx]
                            + p[idx + nx]
                            + p[idx - stride_z]
                            + p[idx + stride_z]
                            - 6.0 * p[idx];
                        let r = rhs[idx] - lap;
                        sum_sq += r * r;
                    }
                    // Boundary i = nx - 1
                    {
                        let idx = row + nx - 1;
                        let pc = p[idx];
                        let lap = (p[idx - 1] - pc)
                            + (p[idx - nx] - pc)
                            + (p[idx + nx] - pc)
                            + (p[idx - stride_z] - pc)
                            + (p[idx + stride_z] - pc);
                        let r = rhs[idx] - lap;
                        sum_sq += r * r;
                    }
                } else {
                    for i in 0..nx {
                        let idx = row + i;
                        let pc = p[idx];
                        let mut lap = 0.0_f32;
                        if i > 0 {
                            lap += p[idx - 1] - pc;
                        }
                        if i + 1 < nx {
                            lap += p[idx + 1] - pc;
                        }
                        if j_lo {
                            lap += p[idx - nx] - pc;
                        }
                        if j_hi {
                            lap += p[idx + nx] - pc;
                        }
                        if k_lo {
                            lap += p[idx - stride_z] - pc;
                        }
                        if k_hi {
                            lap += p[idx + stride_z] - pc;
                        }
                        let r = rhs[idx] - lap;
                        sum_sq += r * r;
                    }
                }
            }
        }
    } else {
        for k in 0..nz {
            let k_off = k * stride_z;
            for j in 0..ny {
                let row = k_off + j * nx;
                for i in 0..nx {
                    let idx = row + i;
                    if solid[idx] {
                        continue;
                    }
                    let pc = p[idx];
                    let mut lap = 0.0_f32;
                    if i > 0 && !solid[idx - 1] {
                        lap += p[idx - 1] - pc;
                    }
                    if i + 1 < nx && !solid[idx + 1] {
                        lap += p[idx + 1] - pc;
                    }
                    if j > 0 && !solid[idx - nx] {
                        lap += p[idx - nx] - pc;
                    }
                    if j + 1 < ny && !solid[idx + nx] {
                        lap += p[idx + nx] - pc;
                    }
                    if k > 0 && !solid[idx - stride_z] {
                        lap += p[idx - stride_z] - pc;
                    }
                    if k + 1 < nz && !solid[idx + stride_z] {
                        lap += p[idx + stride_z] - pc;
                    }
                    let r = rhs[idx] - lap;
                    sum_sq += r * r;
                }
            }
        }
    }
    sum_sq.sqrt() * inv_h2
}

#[inline]
#[must_use]
fn sample_trilinear_field(data: &[f32], dims: [usize; 3], coord: Vec3) -> f32 {
    TrilinearStencil::new(dims, coord).sample(data)
}

#[cfg(test)]
#[inline]
#[must_use]
fn sample_stencil_minmax(data: &[f32], dims: [usize; 3], coord: Vec3) -> (f32, f32) {
    TrilinearStencil::new(dims, coord).minmax(data)
}

// ============================================================================
// Unit Tests (>= 15 Verification Gates)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_sphere_cap_volume_matches_calculus_to_1e5() {
        let r = 0.70_f32;
        assert!((sphere_cap_submerged_volume(0.0, r)).abs() < 1e-7);
        assert!((sphere_cap_submerged_volume(r, r) - 0.5 * sphere_volume(r)).abs() < 1e-6);
        assert!((sphere_cap_submerged_volume(2.0 * r, r) - sphere_volume(r)).abs() < 1e-6);

        // Numerical slice integration check across 20_000 slices over h in (0, 2R)
        for frac in [0.15_f32, 0.37, 0.5, 0.73, 0.91] {
            let h = 2.0 * r * frac;
            let exact = sphere_cap_submerged_volume(h, r);
            let slices = 20_000;
            let dz = h / slices as f32;
            let mut numeric = 0.0_f64;
            for i in 0..slices {
                let y = (i as f64 + 0.5) * dz as f64;
                let area = std::f64::consts::PI * y * (2.0 * r as f64 - y);
                numeric += area * dz as f64;
            }
            assert!(
                (exact as f64 - numeric).abs() < 1e-5,
                "frac={frac} exact={exact} numeric={numeric}"
            );
        }
    }

    #[test]
    fn boat_crate_ragdoll_presets_float_and_stabilize() {
        let sampler = FlatFluidSurface {
            surface_height: 0.0,
            flow_velocity: Vec3::new(0.8, 0.0, 0.0),
            domain: FluidDomainKind::River,
        };

        // 1. 5-pontoon boat
        let boat_cfg = BuoyancyConfig::boat_5_pontoon();
        assert_eq!(boat_cfg.pontoons.len(), 5);
        let mut boat = RigidBuoyancyState {
            position: Vec3::new(0.0, -0.35, 0.0),
            rotation: Quat::from_euler(bevy_math::EulerRot::XYZ, 0.15, 0.0, -0.1),
            mass: 2400.0,
            inertia_diag: Vec3::new(3500.0, 4500.0, 2200.0),
            ..Default::default()
        };
        for i in 0..1200 {
            let out = step_pontoon_buoyancy(
                &boat_cfg,
                &mut boat,
                &sampler,
                i as f32 / 120.0,
                1.0 / 120.0,
            );
            assert!(out.total_force.is_finite() && boat.position.is_finite());
        }
        assert!(boat.position.y > -0.7 && boat.position.y < 0.5);
        assert!(
            boat.linear_velocity.x > 0.02 && boat.linear_velocity.x < 0.85,
            "river current should drift boat (vx={})",
            boat.linear_velocity.x
        );

        // 2. Crate
        let crate_cfg = BuoyancyConfig::crate_preset();
        assert_eq!(crate_cfg.pontoons.len(), 1);
        let mut crate_body = RigidBuoyancyState {
            position: Vec3::new(0.0, -0.5, 0.0),
            mass: 650.0,
            ..Default::default()
        };
        for i in 0..480 {
            step_pontoon_buoyancy(
                &crate_cfg,
                &mut crate_body,
                &sampler,
                i as f32 / 120.0,
                1.0 / 120.0,
            );
        }
        assert!(crate_body.position.y > -0.4 && crate_body.position.y < 0.4);

        // 3. 8-bone ragdoll
        let rag_cfg = BuoyancyConfig::ragdoll_8_bone();
        assert_eq!(rag_cfg.pontoons.len(), 8);
        let mut rag_body = RigidBuoyancyState {
            position: Vec3::new(0.0, -0.3, 0.0),
            mass: 85.0,
            ..Default::default()
        };
        let out = evaluate_pontoon_buoyancy(&rag_cfg, &rag_body, &sampler, 0.0, None);
        assert_eq!(out.submerged_pontoons, 8);
        assert!(out.buoyancy_force.y > 0.0);
        step_pontoon_buoyancy(&rag_cfg, &mut rag_body, &sampler, 0.0, 1.0 / 120.0);
        assert!(rag_body.position.is_finite());
    }

    #[test]
    fn swimming_hysteresis_prevents_boundary_chatter() {
        let cfg = SwimmingConfig::default();
        let sampler = FlatFluidSurface {
            surface_height: 0.0,
            flow_velocity: Vec3::ZERO,
            domain: FluidDomainKind::LocalFluxPool,
        };
        let mut st = SwimmingState {
            position: Vec3::new(0.0, -0.25, 0.0),
            ground_height: -1.40, // water depth = 1.40 m (inside [1.30, 1.45] hysteresis band)
            ..Default::default()
        };

        // Entering from Dry at 1.40 m (< 1.45 m activation) -> Wading, NOT Swimming
        let out1 = step_swimming(
            &cfg,
            &mut st,
            &SwimmingInput::default(),
            &sampler,
            0.0,
            1.0 / 60.0,
        );
        assert_eq!(out1.mode, SwimmingMode::Wading);

        // Deepen bed to 1.50 m (>= 1.45 m) -> activates Swimming
        st.ground_height = -1.50;
        let out2 = step_swimming(
            &cfg,
            &mut st,
            &SwimmingInput::default(),
            &sampler,
            0.0,
            1.0 / 60.0,
        );
        assert_eq!(out2.mode, SwimmingMode::Swimming);

        // Return to 1.38 m (inside [1.30, 1.45]) -> remains Swimming due to hysteresis
        st.ground_height = -1.38;
        let out3 = step_swimming(
            &cfg,
            &mut st,
            &SwimmingInput::default(),
            &sampler,
            0.0,
            1.0 / 60.0,
        );
        assert_eq!(out3.mode, SwimmingMode::Swimming);

        // Drop below 1.30 m deactivation -> returns to Wading
        st.ground_height = -1.25;
        let out4 = step_swimming(
            &cfg,
            &mut st,
            &SwimmingInput::default(),
            &sampler,
            0.0,
            1.0 / 60.0,
        );
        assert_eq!(out4.mode, SwimmingMode::Wading);

        // Diving transition when deeply submerged
        st.ground_height = -3.0;
        st.position.y = -0.50;
        let out5 = step_swimming(
            &cfg,
            &mut st,
            &SwimmingInput {
                move_dir: Vec3::X,
                swim_up: -0.5,
            },
            &sampler,
            0.0,
            1.0 / 60.0,
        );
        assert_eq!(out5.mode, SwimmingMode::Diving);
    }

    #[test]
    fn floating_boat_reaches_equilibrium_responds_to_waves_current_and_emits_wake() {
        let water_y = 2.0_f32;
        let init_model = Mat4::from_rotation_translation(
            Quat::from_euler(EulerRot::YXZ, 0.25, 0.14, -0.12),
            Vec3::new(10.0, water_y + 0.15, -4.0),
        );
        let mut boat = FloatingRigidBody::boat_from_matrix(init_model, water_y);
        assert_eq!(boat.config.pontoons.len(), 5);

        // 1. Calm flat water: settles to stable upright equilibrium over 600 steps (10 s @ 60 Hz)
        let dt = 1.0 / 60.0;
        for _ in 0..600 {
            let m = boat.step_with_sampler(dt, |_x, _z| (water_y, [0.0, 0.0]));
            assert!(m.is_finite(), "boat transform must remain finite");
        }
        let (eq_pitch, eq_roll) = boat.pitch_roll_rad();
        assert!(
            eq_pitch.abs() < 0.08 && eq_roll.abs() < 0.08,
            "calm boat should level out: pitch={eq_pitch:.4}, roll={eq_roll:.4}"
        );
        assert!(
            boat.state.linear_velocity.y.abs() < 0.05,
            "calm boat vertical velocity should damp out: vy={}",
            boat.state.linear_velocity.y
        );
        assert!(
            boat.state.position.y > water_y - 0.8 && boat.state.position.y < water_y + 0.4,
            "calm boat equilibrium y={} out of expected waterline band",
            boat.state.position.y
        );

        // 2. Traveling sloped wave + river current: responds with bounded pitch/roll, drifts, emits wake
        let start_x = boat.state.position.x;
        let start_z = boat.state.position.z;
        let mut max_tilt = 0.0_f32;
        let mut max_wake = 0.0_f32;
        for step in 0..600 {
            let t = step as f32 * dt;
            let m = boat.step_with_sampler(dt, |x, z| {
                let h =
                    water_y + 0.28 * (0.45 * x - 1.6 * t).sin() + 0.14 * (0.55 * z + 1.1 * t).cos();
                (h, [1.25, 0.35])
            });
            assert!(
                m.is_finite(),
                "wave boat transform must remain finite at step {step}"
            );
            let (p, r) = boat.pitch_roll_rad();
            max_tilt = max_tilt.max(p.abs().max(r.abs()));
            assert!(
                p.abs() < 0.75 && r.abs() < 0.75,
                "boat pitch/roll must stay bounded: pitch={p:.3}, roll={r:.3}"
            );
            let (wpos, _wvel, strength) = boat.wake_impulses();
            assert!(wpos[0].is_finite() && wpos[1].is_finite() && wpos[2].is_finite());
            max_wake = max_wake.max(strength);
        }

        assert!(
            max_tilt > 0.02,
            "boat should tilt on sloped waves (max_tilt={max_tilt:.4})"
        );
        assert!(
            boat.state.position.x - start_x > 1.0 && boat.state.position.z - start_z > 0.2,
            "boat should drift with current: dx={}, dz={}",
            boat.state.position.x - start_x,
            boat.state.position.z - start_z
        );
        assert!(
            max_wake > 0.05,
            "moving/bobbing boat must emit non-zero wake (max_wake={max_wake:.4})"
        );
    }

    #[test]
    fn floating_crate_8_corner_equilibrium_wave_current_tether_and_wake() {
        let water_y = -1.5_f32;
        let init_model = Mat4::from_scale_rotation_translation(
            Vec3::splat(1.25),
            Quat::from_euler(EulerRot::YXZ, 0.4, 0.22, -0.18),
            Vec3::new(-3.0, water_y + 0.35, 6.0),
        );
        let mut crate_body =
            FloatingRigidBody::crate_from_matrix(init_model, water_y).with_soft_tether(4.0, 1.5);
        assert_eq!(crate_body.config.pontoons.len(), 8);

        // 1. Calm flat water: settles upright and stops bouncing
        let dt = 1.0 / 60.0;
        let mut initial_splash = 0.0_f32;
        for step in 0..600 {
            let m = crate_body.step_with_sampler(dt, |_x, _z| (water_y, [0.0, 0.0]));
            assert!(
                m.is_finite(),
                "crate transform must remain finite at step {step}"
            );
            if step < 30 {
                initial_splash = initial_splash.max(crate_body.wake_impulses().2);
            }
        }
        assert!(
            initial_splash > 0.05,
            "dropping crate into water should emit splash wake"
        );
        let (eq_pitch, eq_roll) = crate_body.pitch_roll_rad();
        assert!(
            eq_pitch.abs() < 0.06 && eq_roll.abs() < 0.06,
            "calm crate should settle upright: pitch={eq_pitch:.4}, roll={eq_roll:.4}"
        );
        assert!(
            (crate_body.state.position.y - water_y).abs() < 0.45,
            "calm crate should float near waterline: y={}, water_y={water_y}",
            crate_body.state.position.y
        );

        // 2. Sloped wave + strong current with soft tether: pitches/rolls, drifts then stays in frame
        let start_x = crate_body.state.position.x;
        let mut max_tilt = 0.0_f32;
        let mut max_wake = 0.0_f32;
        for step in 0..600 {
            let t = step as f32 * dt;
            let m = crate_body.step_with_sampler(dt, |x, z| {
                let h =
                    water_y + 0.24 * (0.7 * x - 2.0 * t).sin() + 0.16 * (0.8 * z - 1.5 * t).cos();
                (h, [1.6, 0.0])
            });
            assert!(
                m.is_finite(),
                "wave crate transform must remain finite at step {step}"
            );
            let (p, r) = crate_body.pitch_roll_rad();
            max_tilt = max_tilt.max(p.abs().max(r.abs()));
            assert!(
                p.abs() < 0.85 && r.abs() < 0.85,
                "crate pitch/roll must remain bounded: pitch={p:.3}, roll={r:.3}"
            );
            let (_, _, strength) = crate_body.wake_impulses();
            max_wake = max_wake.max(strength);
        }

        let drifted_x = crate_body.state.position.x - start_x;
        let anchor_dist = (crate_body.state.position.x - crate_body.anchor_xz[0])
            .hypot(crate_body.state.position.z - crate_body.anchor_xz[1]);
        assert!(
            max_tilt > 0.03,
            "crate should pitch/roll on sloped waves (max_tilt={max_tilt:.4})"
        );
        assert!(
            drifted_x > 1.0,
            "crate should drift with current (dx={drifted_x:.3})"
        );
        assert!(
            anchor_dist < 7.0,
            "soft tether should keep showcase crate bounded near anchor (dist={anchor_dist:.3})"
        );
        assert!(
            max_wake > 0.05,
            "moving crate should emit non-zero wake (max_wake={max_wake:.4})"
        );

        // 3. Dry crate above water emits zero wake
        let dry_m = crate_body.step_with_sampler(dt, |_x, _z| (water_y - 10.0, [0.0, 0.0]));
        assert!(dry_m.is_finite());
        assert_eq!(crate_body.wake_impulses().2, 0.0);
    }

    #[test]
    fn storm_drainage_clean_grates_keep_gutter_clear_while_clogged_grates_pool_and_hydroplane() {
        // Build two identical crowned streets: one with open storm grates, one with clogged grates.
        let mut clean = StormDrainageGrid::new_crowned_street(16, 16, 1.0, 0.12, 0.06);
        let mut clogged = clean.clone();

        for iz in [4, 11] {
            for ix in [1, 14] {
                clean.set_grate(ix, iz, 0.05, 0.0);
                clogged.set_grate(ix, iz, 0.05, 0.96);
            }
        }

        // Heavy tropical downpour for 6 seconds.
        for _ in 0..120 {
            clean.step(0.002, 0.05);
            clogged.step(0.002, 0.05);
        }

        // Gutter coordinates near ix=1 (world_x = -6.5, world_z = -3.5 -> near grate (1, 4)).
        let gx = clean.origin_x + 1.5 * clean.cell_size_m;
        let gz = clean.origin_z + 4.5 * clean.cell_size_m;
        let clean_depth = clean.sample_film_depth(gx, gz);
        let clogged_depth = clogged.sample_film_depth(gx, gz);

        assert!(
            clogged_depth > clean_depth * 3.0 && clogged_depth > 0.004,
            "clogged grate should pool gutter water: clean={clean_depth}, clogged={clogged_depth}"
        );
        assert!(clean.total_drained_volume_m3 > clogged.total_drained_volume_m3);

        let cfg = HydroplaneConfig::default();
        let slow = clogged.evaluate_tire_hydroplane(gx, gz, 8.0, &cfg);
        let fast = clogged.evaluate_tire_hydroplane(gx, gz, 30.0, &cfg);
        assert!(!slow.is_hydroplaning);
        assert!(fast.is_hydroplaning);
        assert!(fast.traction_multiplier < slow.traction_multiplier * 0.5);
    }

    #[test]
    fn storm_drainage_conserves_water_volume_with_closed_grates() {
        let mut grid = StormDrainageGrid::new_crowned_street(10, 10, 1.0, 0.10, 0.05);
        for _ in 0..40 {
            grid.step(0.001, 0.05);
        }
        let cell_area = grid.cell_size_m * grid.cell_size_m;
        let stored_volume: f32 = grid.water_depth_m.iter().map(|&h| h * cell_area).sum();
        assert!(
            (stored_volume - grid.total_rainfall_volume_m3).abs() < 1e-4,
            "closed street water volume must match cumulative rainfall"
        );
    }

    #[test]
    fn niagara_gas_hot_smoke_plume_rises_with_non_negative_density() {
        let mut grid = NiagaraGasGrid3D::new(NiagaraGasConfig {
            dims: [12, 18, 12],
            cell_size: 0.25,
            pressure_iterations: 24,
            ..Default::default()
        });

        for _ in 0..8 {
            grid.inject_sphere_source(Vec3::new(6.0, 3.0, 6.0), 2.0, 1.2, 4.0, 0.0, Vec3::ZERO);
            let stats = grid.step(1.0 / 30.0);
            assert!(stats.total_density > 0.0);
        }

        // Velocity above the hot plume source must be strictly upward (+Y > 0) due to buoyancy.
        let plume_vel = grid.cell_velocity(6, 5, 6);
        assert!(
            plume_vel.y > 0.1,
            "hot plume must rise via +Y buoyancy, got vy={}",
            plume_vel.y
        );
        assert!(
            grid.density.iter().all(|&d| d >= 0.0 && d.is_finite()),
            "smoke density must stay non-negative and finite"
        );
        assert!(grid.temperature.iter().all(|&t| t >= 0.0 && t.is_finite()));
    }

    #[test]
    fn niagara_gas_pressure_projection_reduces_divergence_monotonically() {
        let mut grid = NiagaraGasGrid3D::new(NiagaraGasConfig {
            dims: [10, 10, 10],
            cell_size: 0.5,
            ..Default::default()
        });
        // Inject a strongly divergent radial source velocity field.
        for k in 2..8 {
            for j in 2..8 {
                for i in 2..8 {
                    let uid = grid.u_idx(i, j, k);
                    let vid = grid.v_idx(i, j, k);
                    let wid = grid.w_idx(i, j, k);
                    grid.u[uid] = (i as f32 - 5.0) * 1.5;
                    grid.v[vid] = (j as f32 - 5.0) * 1.5;
                    grid.w[wid] = (k as f32 - 5.0) * 1.5;
                }
            }
        }

        let history = grid.project_pressure(48);
        assert!(history.len() == 49);
        assert!(history[0] > 1.0);
        for win in history.windows(2) {
            assert!(
                win[1] <= win[0] + 1e-6,
                "pressure projection must reduce L2 divergence monotonically: {} -> {}",
                win[0],
                win[1]
            );
        }
        assert!(
            history[48] < history[0] * 0.05,
            "48 iterations should suppress >95% of divergence: {} -> {}",
            history[0],
            history[48]
        );
    }

    #[test]
    fn niagara_gas_project_pressure_1_smooth_divergence_is_non_increasing() {
        let make_grid = || {
            let mut grid = NiagaraGasGrid3D::new(NiagaraGasConfig {
                dims: [8, 8, 8],
                cell_size: 1.0,
                ..Default::default()
            });
            for k in 0..8 {
                for j in 0..8 {
                    for i in 0..=8 {
                        let uid = grid.u_idx(i, j, k);
                        let ii = i as f32;
                        grid.u[uid] = ii * (ii - 8.0) * 0.5;
                    }
                }
            }
            grid
        };

        let mut g1 = make_grid();
        let history1 = g1.project_pressure(1);
        assert_eq!(history1.len(), 2);
        assert!(
            (history1[0] - 51.845_924).abs() < 1e-3,
            "unexpected initial divergence norm: {}",
            history1[0]
        );
        assert!(
            history1[1] <= history1[0],
            "project_pressure(1) must not increase residual norm: {} -> {}",
            history1[0],
            history1[1]
        );
        let actual_div = g1.compute_divergence_l2();
        assert!(
            actual_div <= history1[0] + 1e-4,
            "project_pressure(1) must not increase actual velocity divergence: {} -> {}",
            history1[0],
            actual_div
        );

        let mut g48 = make_grid();
        let history48 = g48.project_pressure(48);
        assert_eq!(history48.len(), 49);
        for win in history48.windows(2) {
            assert!(
                win[1] <= win[0],
                "48-iter smooth divergence history must be non-increasing: {} -> {}",
                win[0],
                win[1]
            );
        }
        assert!(
            history48[48] < history48[0] * 0.05,
            "48 iterations should suppress >95% of divergence: {} -> {}",
            history48[0],
            history48[48]
        );
    }

    #[test]
    fn niagara_gas_serde_roundtrip_preserves_warm_start_trajectory() {
        let mut original = NiagaraGasGrid3D::new(NiagaraGasConfig {
            dims: [8, 8, 8],
            cell_size: 0.5,
            pressure_iterations: 6,
            ..Default::default()
        });
        original.inject_sphere_source(
            Vec3::new(4.0, 2.5, 4.0),
            2.0,
            1.2,
            4.5,
            0.3,
            Vec3::new(0.4, 2.0, -0.3),
        );
        let _ = original.step(1.0 / 30.0);
        let _ = original.step(1.0 / 30.0);

        // Exact equivalent of serde roundtrip where `#[serde(skip)] scratch` is reset to Default.
        let mut restored = NiagaraGasGrid3D {
            config: original.config,
            u: original.u.clone(),
            v: original.v.clone(),
            w: original.w.clone(),
            density: original.density.clone(),
            temperature: original.temperature.clone(),
            fuel: original.fuel.clone(),
            pressure: original.pressure.clone(),
            divergence: original.divergence.clone(),
            solid: original.solid.clone(),
            scratch: NiagaraGasScratch::default(),
        };
        assert_eq!(original, restored);

        for frame in 0..4 {
            original.inject_sphere_source(
                Vec3::new(4.0, 2.5, 4.0),
                1.8,
                0.8,
                3.0,
                0.1,
                Vec3::new(-0.2, 1.5, 0.3),
            );
            restored.inject_sphere_source(
                Vec3::new(4.0, 2.5, 4.0),
                1.8,
                0.8,
                3.0,
                0.1,
                Vec3::new(-0.2, 1.5, 0.3),
            );
            let s_orig = original.step(1.0 / 30.0);
            let s_rest = restored.step(1.0 / 30.0);
            assert_eq!(
                s_orig.final_divergence_l2.to_bits(),
                s_rest.final_divergence_l2.to_bits(),
                "frame {frame} final_divergence_l2 diverged: {} vs {}",
                s_orig.final_divergence_l2,
                s_rest.final_divergence_l2
            );
            assert_eq!(
                original
                    .pressure
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                restored
                    .pressure
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "frame {frame} pressure diverged"
            );
            assert_eq!(
                original.u.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                restored.u.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "frame {frame} u velocity diverged"
            );
            assert_eq!(
                original.v.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                restored.v.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "frame {frame} v velocity diverged"
            );
            assert_eq!(
                original.w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                restored.w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "frame {frame} w velocity diverged"
            );
            assert_eq!(
                original
                    .density
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                restored
                    .density
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "frame {frame} density diverged"
            );
        }

        // Verify standalone project_pressure() also matches bit-for-bit after roundtrip.
        let mut restored_proj = NiagaraGasGrid3D {
            config: original.config,
            u: original.u.clone(),
            v: original.v.clone(),
            w: original.w.clone(),
            density: original.density.clone(),
            temperature: original.temperature.clone(),
            fuel: original.fuel.clone(),
            pressure: original.pressure.clone(),
            divergence: original.divergence.clone(),
            solid: original.solid.clone(),
            scratch: NiagaraGasScratch::default(),
        };
        let h_orig = original.project_pressure(4);
        let h_rest = restored_proj.project_pressure(4);
        assert_eq!(
            h_orig.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            h_rest.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "project_pressure history diverged across roundtrip"
        );
        assert_eq!(
            original
                .pressure
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            restored_proj
                .pressure
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "project_pressure output pressure diverged across roundtrip"
        );
    }

    #[test]
    fn niagara_gas_combustion_burns_fuel_into_heat_and_soot() {
        let mut grid = NiagaraGasGrid3D::new(NiagaraGasConfig {
            dims: [8, 12, 8],
            cell_size: 0.25,
            density_dissipation: 0.0,
            cooling_rate: 0.0,
            ..Default::default()
        });
        grid.inject_sphere_source(Vec3::new(4.0, 3.0, 4.0), 1.5, 0.0, 2.0, 2.0, Vec3::ZERO);
        let fuel_before: f32 = grid.fuel.iter().sum();
        let temp_before_sum: f32 = grid.temperature.iter().sum();
        let dens_before = grid.total_density();
        assert!(fuel_before > 0.0);
        assert_eq!(dens_before, 0.0);

        let stats = grid.step(0.1);
        let fuel_after: f32 = grid.fuel.iter().sum();
        let temp_after_sum: f32 = grid.temperature.iter().sum();
        assert!(
            fuel_after < fuel_before,
            "fuel must combust above ignition temperature"
        );
        assert!(
            stats.total_density > 0.0,
            "combustion must yield soot density"
        );
        assert!(
            temp_after_sum > temp_before_sum,
            "combustion must release heat"
        );
    }

    #[test]
    fn niagara_gas_solid_obstacle_enforces_zero_normal_flux() {
        let mut grid = NiagaraGasGrid3D::new(NiagaraGasConfig {
            dims: [10, 12, 10],
            cell_size: 0.25,
            pressure_iterations: 20,
            ..Default::default()
        });
        let solid_cid = grid.cell_idx(5, 6, 5);
        grid.solid[solid_cid] = true;
        grid.inject_sphere_source(
            Vec3::new(5.0, 3.0, 5.0),
            2.0,
            1.0,
            5.0,
            0.0,
            Vec3::new(0.0, 3.0, 0.0),
        );
        for _ in 0..6 {
            let stats = grid.step(1.0 / 30.0);
            assert!(stats.final_divergence_l2 <= stats.initial_divergence_l2 + 1e-5);
        }
        assert_eq!(grid.density[solid_cid], 0.0);
        assert_eq!(grid.v[grid.v_idx(5, 6, 5)], 0.0);
        assert_eq!(grid.v[grid.v_idx(5, 7, 5)], 0.0);
    }

    #[test]
    fn causal_field_response_card_drives_fluid_buoyancy_and_viscous_drag() {
        use foreplay_core::causal_field::ResponsePalette;

        let palette = ResponsePalette::curated_default();
        let cards = palette.gpu_cards();
        let env = ResponseEnv::default();

        let mut field = WorldField::new(1.0);
        let mut water_cell = WorldFieldCell32::with_card(ResponseCardId::SeaFoamWater, 18.0);
        water_cell.set_water_depth_m(2.5);
        water_cell.set_flow_xz(1.2, 0.0);

        let mut slush_cell = WorldFieldCell32::with_card(ResponseCardId::WetSlush, 0.5);
        slush_cell.set_water_depth_m(2.5);
        slush_cell.set_liquid_fraction(0.45);

        let water_drag = evaluate_causal_fluid_drag(
            &cards[usize::from(ResponseCardId::SeaFoamWater.as_u16())],
            &water_cell,
            &env,
        );
        let slush_drag = evaluate_causal_fluid_drag(
            &cards[usize::from(ResponseCardId::WetSlush.as_u16())],
            &slush_cell,
            &env,
        );
        assert!(
            slush_drag.viscous_damping_scale > water_drag.viscous_damping_scale,
            "wet slush should exert higher viscous damping than open water"
        );
        assert!(
            slush_drag.effective_fluid_density_kg_m3 > water_drag.effective_fluid_density_kg_m3
        );

        let coord = field.world_to_cell(Vec3::new(0.0, 0.5, 0.0));
        field.set_cell(coord, water_cell);

        let mut crate_body = FloatingRigidBody::crate_from_matrix(
            Mat4::from_translation(Vec3::new(0.2, 1.0, 0.2)),
            1.5,
        );
        for _ in 0..30 {
            let m = crate_body.step_with_world_field(1.0 / 60.0, &field, &cards, &env, -1.0);
            assert!(m.is_finite());
        }
        assert!(crate_body.last_outcome.submerged_fraction > 0.0);
        assert!(crate_body.state.linear_velocity.x > 0.0);
    }

    #[test]
    fn wrap_angle_pi_is_o1_and_finite_guarded() {
        assert_eq!(wrap_angle_pi(0.0), 0.0);
        for x in [PI, -PI, 1.5e8_f32, -1.5e8_f32] {
            let w = wrap_angle_pi(x);
            assert!(w.is_finite() && (-PI..=PI).contains(&w), "x={x}, w={w}");
        }
        assert_eq!(wrap_angle_pi(f32::INFINITY), 0.0);
        assert_eq!(wrap_angle_pi(f32::NEG_INFINITY), 0.0);
        assert_eq!(wrap_angle_pi(f32::NAN), 0.0);
    }

    #[test]
    fn niagara_gas_guards_non_finite_dt_and_sanitizes_corrupted_fields() {
        let mut grid = NiagaraGasGrid3D::new(NiagaraGasConfig {
            dims: [8, 10, 8],
            cell_size: 0.25,
            ..Default::default()
        });
        grid.inject_sphere_source(Vec3::new(4.0, 2.0, 4.0), 1.5, 1.0, 3.0, 0.5, Vec3::Y);

        // Non-finite source injections must be ignored without corrupting fields.
        grid.inject_sphere_source(Vec3::NAN, 1.5, 1.0, 1.0, 1.0, Vec3::ZERO);
        grid.inject_sphere_source(Vec3::new(4.0, 2.0, 4.0), 1.5, f32::NAN, 1.0, 1.0, Vec3::ZERO);

        // Non-finite or non-positive dt must return default stats cleanly.
        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.05] {
            let st = grid.step(bad_dt);
            assert_eq!(st.total_density, 0.0);
            assert_eq!(st.max_speed, 0.0);
        }

        // Manually inject NaN/Inf into grid state; step() must scrub and recover cleanly.
        grid.u[5] = f32::NAN;
        grid.v[10] = f32::INFINITY;
        grid.density[3] = f32::NAN;
        grid.temperature[4] = f32::NEG_INFINITY;
        grid.fuel[5] = f32::NAN;

        let stats = grid.step(1.0 / 30.0);
        assert!(stats.initial_divergence_l2.is_finite());
        assert!(stats.final_divergence_l2.is_finite());
        assert!(stats.total_density.is_finite());
        assert!(stats.max_temperature.is_finite());
        assert!(stats.max_speed.is_finite());
        assert!(grid.u.iter().all(|v| v.is_finite()));
        assert!(grid.v.iter().all(|v| v.is_finite()));
        assert!(grid.w.iter().all(|v| v.is_finite()));
        assert!(grid.density.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(grid.temperature.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(grid.fuel.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    // Legacy 17-Vec-allocating double-sweep Jacobi baseline kept strictly inside #[cfg(test)]
    // for exact BEFORE vs AFTER --release microbenchmark comparison.
    fn legacy_jacobi_step(grid: &mut NiagaraGasGrid3D, dt_seconds: f32) -> GasStepStats {
        if dt_seconds <= 0.0 || !dt_seconds.is_finite() {
            return GasStepStats::default();
        }
        let [nx, ny, nz] = grid.config.dims;
        let h = grid.config.cell_size;
        let inv_h = 1.0 / h;
        let inv_h2 = inv_h * inv_h;

        // 1. Combustion
        for cid in 0..grid.density.len() {
            if grid.solid[cid] {
                continue;
            }
            if grid.fuel[cid] > 0.0 && grid.temperature[cid] >= grid.config.combustion_ignition_temp
            {
                let burned = (grid.fuel[cid] * grid.config.combustion_burn_rate * dt_seconds)
                    .min(grid.fuel[cid]);
                grid.fuel[cid] -= burned;
                grid.temperature[cid] += burned * grid.config.combustion_heat_release;
                grid.density[cid] += burned * grid.config.combustion_soot_yield;
            }
        }
        // 2. Buoyancy
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let c0 = grid.cell_idx(i, j - 1, k);
                    let c1 = grid.cell_idx(i, j, k);
                    if grid.solid[c0] || grid.solid[c1] {
                        continue;
                    }
                    let avg_t = 0.5 * (grid.temperature[c0] + grid.temperature[c1]);
                    let avg_d = 0.5 * (grid.density[c0] + grid.density[c1]);
                    let fy = grid.config.buoyancy_alpha * (avg_t - grid.config.ambient_temperature)
                        - grid.config.density_weight_beta * avg_d;
                    let vid = grid.v_idx(i, j, k);
                    grid.v[vid] += fy * dt_seconds;
                }
            }
        }
        // 3. Legacy vorticity confinement (3 allocations + 6x cell_velocity)
        if grid.config.vorticity_confinement > 0.0 {
            let inv_2h = 0.5 / h;
            let mut omega = vec![Vec3::ZERO; nx * ny * nz];
            let mut omega_mag = vec![0.0_f32; nx * ny * nz];
            for k in 1..(nz - 1) {
                for j in 1..(ny - 1) {
                    for i in 1..(nx - 1) {
                        let cid = grid.cell_idx(i, j, k);
                        if grid.solid[cid] {
                            continue;
                        }
                        let ux_p = grid.cell_velocity(i + 1, j, k);
                        let ux_m = grid.cell_velocity(i - 1, j, k);
                        let uy_p = grid.cell_velocity(i, j + 1, k);
                        let uy_m = grid.cell_velocity(i, j - 1, k);
                        let uz_p = grid.cell_velocity(i, j, k + 1);
                        let uz_m = grid.cell_velocity(i, j, k - 1);
                        let curl = Vec3::new(
                            (uy_p.z - uy_m.z) - (uz_p.y - uz_m.y),
                            (uz_p.x - uz_m.x) - (ux_p.z - ux_m.z),
                            (ux_p.y - ux_m.y) - (uy_p.x - uy_m.x),
                        ) * inv_2h;
                        omega[cid] = curl;
                        omega_mag[cid] = curl.length();
                    }
                }
            }
            let eps = grid.config.vorticity_confinement * h;
            let mut cell_forces = vec![Vec3::ZERO; nx * ny * nz];
            for k in 1..(nz - 1) {
                for j in 1..(ny - 1) {
                    for i in 1..(nx - 1) {
                        let cid = grid.cell_idx(i, j, k);
                        if grid.solid[cid] {
                            continue;
                        }
                        let grad = Vec3::new(
                            omega_mag[grid.cell_idx(i + 1, j, k)]
                                - omega_mag[grid.cell_idx(i - 1, j, k)],
                            omega_mag[grid.cell_idx(i, j + 1, k)]
                                - omega_mag[grid.cell_idx(i, j - 1, k)],
                            omega_mag[grid.cell_idx(i, j, k + 1)]
                                - omega_mag[grid.cell_idx(i, j, k - 1)],
                        ) * inv_2h;
                        cell_forces[cid] = grad.normalize_or_zero().cross(omega[cid]) * eps * dt_seconds;
                    }
                }
            }
            for k in 0..nz {
                for j in 0..ny {
                    for i in 1..nx {
                        let uid = grid.u_idx(i, j, k);
                        grid.u[uid] += 0.5
                            * (cell_forces[grid.cell_idx(i - 1, j, k)].x
                                + cell_forces[grid.cell_idx(i, j, k)].x);
                    }
                }
            }
            for k in 0..nz {
                for j in 1..ny {
                    for i in 0..nx {
                        let vid = grid.v_idx(i, j, k);
                        grid.v[vid] += 0.5
                            * (cell_forces[grid.cell_idx(i, j - 1, k)].y
                                + cell_forces[grid.cell_idx(i, j, k)].y);
                    }
                }
            }
            for k in 1..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let wid = grid.w_idx(i, j, k);
                        grid.w[wid] += 0.5
                            * (cell_forces[grid.cell_idx(i, j, k - 1)].z
                                + cell_forces[grid.cell_idx(i, j, k)].z);
                    }
                }
            }
        }
        // 4. Legacy velocity advection (3 allocations + 2x full trilinear backtrace)
        let legacy_backtrace = |g: &NiagaraGasGrid3D, pos: Vec3, dt: f32| -> Vec3 {
            let v0 = g.sample_velocity_world_grid(pos);
            let mid = pos - v0 * (0.5 * dt * inv_h);
            let vm = g.sample_velocity_world_grid(mid);
            pos - vm * (dt * inv_h)
        };
        let mut next_u = vec![0.0_f32; grid.u.len()];
        let mut next_v = vec![0.0_f32; grid.v.len()];
        let mut next_w = vec![0.0_f32; grid.w.len()];
        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let src = legacy_backtrace(
                        grid,
                        Vec3::new(i as f32, j as f32 + 0.5, k as f32 + 0.5),
                        dt_seconds,
                    );
                    next_u[grid.u_idx(i, j, k)] = sample_trilinear_field(
                        &grid.u,
                        [nx + 1, ny, nz],
                        Vec3::new(src.x, src.y - 0.5, src.z - 0.5),
                    );
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let src = legacy_backtrace(
                        grid,
                        Vec3::new(i as f32 + 0.5, j as f32, k as f32 + 0.5),
                        dt_seconds,
                    );
                    next_v[grid.v_idx(i, j, k)] = sample_trilinear_field(
                        &grid.v,
                        [nx, ny + 1, nz],
                        Vec3::new(src.x - 0.5, src.y, src.z - 0.5),
                    );
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let src = legacy_backtrace(
                        grid,
                        Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32),
                        dt_seconds,
                    );
                    next_w[grid.w_idx(i, j, k)] = sample_trilinear_field(
                        &grid.w,
                        [nx, ny, nz + 1],
                        Vec3::new(src.x - 0.5, src.y - 0.5, src.z),
                    );
                }
            }
        }
        grid.u = next_u;
        grid.v = next_v;
        grid.w = next_w;
        grid.enforce_boundary_conditions();

        // 5. Legacy double-sweep Jacobi pressure projection
        let initial_div = grid.compute_divergence_l2();
        let iters = grid.config.pressure_iterations.max(1);
        let alpha = (h * h) / 8.0;
        grid.pressure.fill(0.0);
        let mut next_p = vec![0.0_f32; grid.pressure.len()];
        let d_raw = grid.divergence.clone();
        let mut history = Vec::with_capacity(iters as usize + 1);
        history.push(initial_div);
        for _ in 0..iters {
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let cid = grid.cell_idx(i, j, k);
                        if grid.solid[cid] {
                            next_p[cid] = 0.0;
                            continue;
                        }
                        let pc = grid.pressure[cid];
                        let mut lap = 0.0_f32;
                        if i > 0 && !grid.solid[grid.cell_idx(i - 1, j, k)] {
                            lap += grid.pressure[grid.cell_idx(i - 1, j, k)] - pc;
                        }
                        if i + 1 < nx && !grid.solid[grid.cell_idx(i + 1, j, k)] {
                            lap += grid.pressure[grid.cell_idx(i + 1, j, k)] - pc;
                        }
                        if j > 0 && !grid.solid[grid.cell_idx(i, j - 1, k)] {
                            lap += grid.pressure[grid.cell_idx(i, j - 1, k)] - pc;
                        }
                        if j + 1 < ny && !grid.solid[grid.cell_idx(i, j + 1, k)] {
                            lap += grid.pressure[grid.cell_idx(i, j + 1, k)] - pc;
                        }
                        if k > 0 && !grid.solid[grid.cell_idx(i, j, k - 1)] {
                            lap += grid.pressure[grid.cell_idx(i, j, k - 1)] - pc;
                        }
                        if k + 1 < nz && !grid.solid[grid.cell_idx(i, j, k + 1)] {
                            lap += grid.pressure[grid.cell_idx(i, j, k + 1)] - pc;
                        }
                        next_p[cid] = pc - alpha * (d_raw[cid] - lap * inv_h2);
                    }
                }
            }
            grid.pressure.copy_from_slice(&next_p);
            let mut sum_sq = 0.0_f32;
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let cid = grid.cell_idx(i, j, k);
                        if grid.solid[cid] {
                            continue;
                        }
                        let pc = grid.pressure[cid];
                        let mut lap = 0.0_f32;
                        if i > 0 && !grid.solid[grid.cell_idx(i - 1, j, k)] {
                            lap += grid.pressure[grid.cell_idx(i - 1, j, k)] - pc;
                        }
                        if i + 1 < nx && !grid.solid[grid.cell_idx(i + 1, j, k)] {
                            lap += grid.pressure[grid.cell_idx(i + 1, j, k)] - pc;
                        }
                        if j > 0 && !grid.solid[grid.cell_idx(i, j - 1, k)] {
                            lap += grid.pressure[grid.cell_idx(i, j - 1, k)] - pc;
                        }
                        if j + 1 < ny && !grid.solid[grid.cell_idx(i, j + 1, k)] {
                            lap += grid.pressure[grid.cell_idx(i, j + 1, k)] - pc;
                        }
                        if k > 0 && !grid.solid[grid.cell_idx(i, j, k - 1)] {
                            lap += grid.pressure[grid.cell_idx(i, j, k - 1)] - pc;
                        }
                        if k + 1 < nz && !grid.solid[grid.cell_idx(i, j, k + 1)] {
                            lap += grid.pressure[grid.cell_idx(i, j, k + 1)] - pc;
                        }
                        let r = d_raw[cid] - lap * inv_h2;
                        sum_sq += r * r;
                    }
                }
            }
            history.push(sum_sq.sqrt());
        }
        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let c0 = grid.cell_idx(i - 1, j, k);
                    let c1 = grid.cell_idx(i, j, k);
                    if !grid.solid[c0] && !grid.solid[c1] {
                        let uid = grid.u_idx(i, j, k);
                        grid.u[uid] -= (grid.pressure[c1] - grid.pressure[c0]) * inv_h;
                    }
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let c0 = grid.cell_idx(i, j - 1, k);
                    let c1 = grid.cell_idx(i, j, k);
                    if !grid.solid[c0] && !grid.solid[c1] {
                        let vid = grid.v_idx(i, j, k);
                        grid.v[vid] -= (grid.pressure[c1] - grid.pressure[c0]) * inv_h;
                    }
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c0 = grid.cell_idx(i, j, k - 1);
                    let c1 = grid.cell_idx(i, j, k);
                    if !grid.solid[c0] && !grid.solid[c1] {
                        let wid = grid.w_idx(i, j, k);
                        grid.w[wid] -= (grid.pressure[c1] - grid.pressure[c0]) * inv_h;
                    }
                }
            }
        }
        grid.enforce_boundary_conditions();
        let final_div = grid.compute_divergence_l2();

        // 6. Legacy 3x separate MacCormack scalar advections (9 allocations)
        let advect_scalar = |g: &NiagaraGasGrid3D, field: &[f32]| -> Vec<f32> {
            let mut phi_hat = vec![0.0_f32; field.len()];
            let mut back_coords = vec![Vec3::ZERO; field.len()];
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let cid = g.cell_idx(i, j, k);
                        if g.solid[cid] {
                            continue;
                        }
                        let src = legacy_backtrace(
                            g,
                            Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5),
                            dt_seconds,
                        );
                        back_coords[cid] = src;
                        phi_hat[cid] = sample_trilinear_field(
                            field,
                            [nx, ny, nz],
                            Vec3::new(src.x - 0.5, src.y - 0.5, src.z - 0.5),
                        );
                    }
                }
            }
            let mut out = vec![0.0_f32; field.len()];
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let cid = g.cell_idx(i, j, k);
                        if g.solid[cid] {
                            continue;
                        }
                        let fwd = legacy_backtrace(
                            g,
                            Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5),
                            -dt_seconds,
                        );
                        let phi_tilde = sample_trilinear_field(
                            &phi_hat,
                            [nx, ny, nz],
                            Vec3::new(fwd.x - 0.5, fwd.y - 0.5, fwd.z - 0.5),
                        );
                        let corr = phi_hat[cid] + 0.5 * (field[cid] - phi_tilde);
                        let src = back_coords[cid];
                        let (min_v, max_v) = sample_stencil_minmax(
                            field,
                            [nx, ny, nz],
                            Vec3::new(src.x - 0.5, src.y - 0.5, src.z - 0.5),
                        );
                        out[cid] = corr.clamp(min_v, max_v).max(0.0);
                    }
                }
            }
            out
        };
        grid.density = advect_scalar(grid, &grid.density);
        grid.temperature = advect_scalar(grid, &grid.temperature);
        grid.fuel = advect_scalar(grid, &grid.fuel);

        let v_damp = (-grid.config.velocity_dissipation.max(0.0) * dt_seconds).exp();
        let t_cool = (-grid.config.cooling_rate.max(0.0) * dt_seconds).exp();
        let d_diss = (-grid.config.density_dissipation.max(0.0) * dt_seconds).exp();
        for x in &mut grid.u {
            *x *= v_damp;
        }
        for y in &mut grid.v {
            *y *= v_damp;
        }
        for z in &mut grid.w {
            *z *= v_damp;
        }
        let mut total_density = 0.0_f32;
        let mut max_temperature = 0.0_f32;
        for cid in 0..grid.density.len() {
            grid.density[cid] = (grid.density[cid] * d_diss).max(0.0);
            grid.temperature[cid] = (grid.temperature[cid] * t_cool).max(0.0);
            total_density += grid.density[cid];
            max_temperature = max_temperature.max(grid.temperature[cid]);
        }
        GasStepStats {
            initial_divergence_l2: initial_div,
            final_divergence_l2: final_div,
            divergence_history: history,
            total_density,
            max_temperature,
            max_speed: 0.0,
        }
    }

    #[test]
    #[ignore = "W14A moonshot --release microbenchmark"]
    fn bench_w14a_niagara_gas_step_sor_vs_jacobi() {
        use std::hint::black_box;
        use std::time::Instant;

        let cfg = NiagaraGasConfig::default(); // [16, 24, 16], 36 iters, MacCormack
        let mut grid_before = NiagaraGasGrid3D::new(cfg);
        let mut grid_after = NiagaraGasGrid3D::new(cfg);
        let steps = 40_usize;
        let dt = 1.0 / 30.0;

        let t0 = Instant::now();
        let mut last_before = GasStepStats::default();
        for _ in 0..steps {
            grid_before.inject_sphere_source(
                Vec3::new(8.0, 3.5, 8.0),
                2.5,
                1.2,
                4.5,
                0.0,
                Vec3::new(0.0, 2.5, 0.0),
            );
            last_before = black_box(legacy_jacobi_step(black_box(&mut grid_before), black_box(dt)));
        }
        let before_us = t0.elapsed().as_nanos() as f64 / (steps as f64 * 1_000.0);

        let t1 = Instant::now();
        let mut last_after = GasStepStats::default();
        for _ in 0..steps {
            grid_after.inject_sphere_source(
                Vec3::new(8.0, 3.5, 8.0),
                2.5,
                1.2,
                4.5,
                0.0,
                Vec3::new(0.0, 2.5, 0.0),
            );
            last_after = black_box(grid_after.step(black_box(dt)));
        }
        let after_us = t1.elapsed().as_nanos() as f64 / (steps as f64 * 1_000.0);

        println!(
            "bench_w14a_niagara_gas_step_sor_vs_jacobi ([16,24,16]): BEFORE={:.1} us/step (div={:.4e}), AFTER={:.1} us/step (div={:.4e}), speedup={:.2}x",
            before_us,
            last_before.final_divergence_l2,
            after_us,
            last_after.final_divergence_l2,
            before_us / after_us.max(0.1),
        );
    }
}
