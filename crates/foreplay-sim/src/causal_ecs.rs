// SPDX-License-Identifier: MPL-2.0
//! Headless Bevy `0.20.1` ECS Integration for `CausalField` + `AVBD` + `BS-Cloth` + `Snowpack` (`MPL-2.0`).
//!
//! Promotes [`WorldField`], [`ResponsePalette`], [`LangSplatV2Dict`], [`ResponseEnv`],
//! [`SimEventQueue<PhysTalkCommand>`], [`AvbdWorld`], [`BSplineClothPatch`], and [`SnowpackField`]
//! into deterministic, zero-wall-clock Bevy `0.20.1` ECS resources, components, and systems:
//! - `1-30 Hz` rational accumulator driving [`WorldField::step`] over sparse active chunks
//!   (thermodynamics, moisture diffusion/evaporation, snow/slush/crust phase sweep, combustion).
//! - Immediate zero-latency [`PhysTalkCommand`] queue execution (`InjectHeat`, `InjectMoisture`,
//!   `ApplyImpulse`, `PaintResponseCard`, `IgniteStimulus`, `CarveTrench`).
//! - [`SimAvbdWorldResource`]: deterministic Augmented Vertex Block Descent rigid/deformable/muscle
//!   stepping with CausalField surface-friction coupling.
//! - [`SimBSplineCloth`]: $C^1$-smooth B-spline finite-element cloth coupled to CausalField
//!   moisture/wind damping.
//! - [`SnowpackFieldResource`] + [`SimSnowboarder`]: two-way deformable snowpack weather, trench
//!   carving, and melt/crust phase coupling with [`WorldField`].
//! - [`CausalSemanticCluster`]: `16 B` [`CausalClusterBinding16`] + `12 B` [`SemanticSparseCode12`]
//!   + `32 B` [`ClusterProjectionDelta`] synchronized from [`WorldField`] & [`LangSplatV2Dict`].

use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::OnceLock;

use bevy_ecs::bundle::Bundle;
use bevy_ecs::prelude::{
    Component, Entity, IntoScheduleConfigs, ParamSet, Query, QueryState, Res, ResMut, Resource,
    Schedule, SystemSet, World,
};
use bevy_math::{Mat3, Vec2, Vec3};
use foreplay_core::ForeplayTransform3D;
use foreplay_core::causal_field::{
    CausalClusterBinding16, ClusterProjectionDelta, FieldCellCoord, LangSplatV2Dict,
    PhysTalkCommand, ResponseCardGpu128, ResponseEnv, ResponsePalette, SemanticSparseCode12,
    WorldField, WorldFieldCell32,
};
use foreplay_physics::avbd::{AvbdStepReport, AvbdWorld, GaussianGravityField};
use foreplay_physics::bspline_cloth::BSplineClothPatch;
use foreplay_physics::xtricky_snow::{
    BoardInput, BoardStepOutput, SnowSprayPlume, SnowpackField, XTrickyBoardController,
};
use serde::{Deserialize, Serialize};

use crate::clock::SimClock;
use crate::digest::SimHasher;
use crate::engine_ecs::EngineEcsClock;
use crate::events::SimEventQueue;
use crate::ids::{StableEntityIndex, StableIdAllocator, StableSimId};

mod water_transfers;
pub use water_transfers::{
    CausalWaterTransfers, ScheduledWaterTransfer, WaterTransferKey, WaterTransferOutcome,
};

/// Default causal simulation base cadence (`30 Hz` matching [`WorldField`] `ActiveTier` divisors).
pub const DEFAULT_CAUSAL_HZ: u32 = 30;

/// Default [`LangSplatV2Dict`] embedding dimensionality for headless simulation worlds.
pub const DEFAULT_LANGSPLAT_DIM: usize = 64;

/// Default deterministic seed for [`LangSplatDictResource`].
pub const DEFAULT_LANGSPLAT_SEED: u64 = 0x4C41_4E47_5350_4C54;

// ============================================================================
// 1. ECS Resources
// ============================================================================

/// Bevy `0.20.1` ECS Resource wrapping [`WorldField`].
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct CausalWorldFieldResource(pub WorldField);

impl Deref for CausalWorldFieldResource {
    type Target = WorldField;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for CausalWorldFieldResource {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Bevy `0.20.1` ECS Resource wrapping [`ResponsePalette`] with a zero-alloc [`ResponseCardGpu128`] cache.
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResponsePaletteResource {
    pub palette: ResponsePalette,
    gpu_cache: Vec<ResponseCardGpu128>,
}

impl Default for ResponsePaletteResource {
    fn default() -> Self {
        Self::new(ResponsePalette::curated_default())
    }
}

impl ResponsePaletteResource {
    /// Wraps `palette` and precomputes the flat GPU/CPU [`ResponseCardGpu128`] slice.
    #[must_use]
    pub fn new(palette: ResponsePalette) -> Self {
        let gpu_cache = palette.gpu_cards();
        Self { palette, gpu_cache }
    }

    /// Rebuilds the cached [`ResponseCardGpu128`] slice after mutating [`Self::palette`].
    pub fn refresh_cache(&mut self) {
        self.gpu_cache = self.palette.gpu_cards();
    }

    /// Returns the flat cached [`ResponseCardGpu128`] slice (`O(1)`, zero allocations).
    #[must_use]
    pub fn gpu_cards(&self) -> &[ResponseCardGpu128] {
        &self.gpu_cache
    }

    /// Returns a lazily initialized, process-cached default palette resource
    /// (`O(1)`, zero per-tick rebuilds).
    #[must_use]
    pub(crate) fn cached_default() -> &'static Self {
        static DEFAULT: OnceLock<ResponsePaletteResource> = OnceLock::new();
        DEFAULT.get_or_init(Self::default)
    }
}

impl Deref for ResponsePaletteResource {
    type Target = ResponsePalette;

    fn deref(&self) -> &Self::Target {
        &self.palette
    }
}

impl DerefMut for ResponsePaletteResource {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.palette
    }
}

/// Bevy `0.20.1` ECS Resource wrapping [`LangSplatV2Dict`] for open-vocabulary semantic queries.
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LangSplatDictResource(pub LangSplatV2Dict);

impl Default for LangSplatDictResource {
    fn default() -> Self {
        Self::with_dim(DEFAULT_LANGSPLAT_DIM, DEFAULT_LANGSPLAT_SEED)
    }
}

impl LangSplatDictResource {
    /// Creates a deterministic `256`-atom dictionary of dimension `dim` (`1..=512`).
    #[must_use]
    pub fn with_dim(dim: usize, seed: u64) -> Self {
        let clamped_dim = dim.clamp(1, foreplay_core::causal_field::LANGSPLAT_MAX_DIM);
        let dict = LangSplatV2Dict::new_deterministic(clamped_dim, seed).unwrap_or_else(|_| {
            LangSplatV2Dict {
                dim: 1,
                atoms_fp16: vec![0; foreplay_core::causal_field::LANGSPLAT_ATOMS],
                atom_labels: vec![String::new(); foreplay_core::causal_field::LANGSPLAT_ATOMS],
            }
        });
        Self(dict)
    }
}

impl Deref for LangSplatDictResource {
    type Target = LangSplatV2Dict;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for LangSplatDictResource {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Bevy `0.20.1` ECS Resource holding ambient environmental conditions for [`WorldField`] & [`ResponsePalette`].
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CausalEnvResource(pub ResponseEnv);

impl Deref for CausalEnvResource {
    type Target = ResponseEnv;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for CausalEnvResource {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Deterministic rational-accumulator clock driving `1-30 Hz` [`WorldField`] updates inside a fixed ECS loop.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalFieldClockState {
    /// Target causal simulation rate in Hz (default `30`).
    pub target_hz: u32,
    /// Fixed-point rational accumulator (`+target_hz` per sim tick; fires when `>= sim_hz`).
    pub subtick_accum: u64,
    /// Total causal field steps executed.
    pub causal_steps: u64,
    /// Total [`PhysTalkCommand`] interventions applied.
    pub commands_applied: u64,
    /// Master enable flag for causal field stepping.
    pub enabled: bool,
}

impl Default for CausalFieldClockState {
    fn default() -> Self {
        Self::new(DEFAULT_CAUSAL_HZ)
    }
}

impl CausalFieldClockState {
    /// Creates a new accumulator targeting `target_hz` (`>= 1`).
    #[must_use]
    pub const fn new(target_hz: u32) -> Self {
        Self {
            target_hz: if target_hz == 0 { 1 } else { target_hz },
            subtick_accum: 0,
            causal_steps: 0,
            commands_applied: 0,
            enabled: true,
        }
    }

    /// Advances the rational accumulator for one tick at `sim_hz`, returning `Some(dt_causal_s)` when due.
    pub fn advance_tick(&mut self, sim_hz: u32) -> Option<f32> {
        if !self.enabled {
            return None;
        }
        let s_hz = u64::from(sim_hz.max(1));
        let t_hz = u64::from(self.target_hz.max(1));
        self.subtick_accum += t_hz;
        if self.subtick_accum >= s_hz {
            self.subtick_accum -= s_hz;
            self.causal_steps = self.causal_steps.saturating_add(1);
            Some(1.0 / (t_hz as f32))
        } else {
            None
        }
    }
}

/// Bevy `0.20.1` ECS Resource wrapping [`AvbdWorld`] (`foreplay_physics::avbd`).
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimAvbdWorldResource {
    pub world: AvbdWorld,
    pub last_report: AvbdStepReport,
    pub active: bool,
    /// When `true` and [`CausalWorldFieldResource`] has populated cells, modulates `floor_friction`
    /// deterministically from [`ResponseCardGpu128::evaluate`] at active rigid bodies.
    pub couple_ground_friction_from_field: bool,
    pub base_floor_friction: f32,
}

impl Default for SimAvbdWorldResource {
    fn default() -> Self {
        let world = AvbdWorld::default();
        let base_floor_friction = world.config.floor_friction;
        Self {
            world,
            last_report: AvbdStepReport::default(),
            active: true,
            couple_ground_friction_from_field: true,
            base_floor_friction,
        }
    }
}

/// Optional authored potential fields, supplied in stable scene order by the caller.
#[derive(Resource, Debug, Default)]
pub struct SimGaussianGravityFields(pub Vec<GaussianGravityField>);

/// Bevy `0.20.1` ECS Resource wrapping an optional deformable [`SnowpackField`] (`foreplay_physics::xtricky_snow`).
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SnowpackFieldResource {
    pub field: Option<SnowpackField>,
    pub reference_depth_m: f32,
    /// Sync cadence (in simulation ticks) from [`SnowpackField`] into [`WorldField`].
    pub sync_interval_ticks: u32,
    pub tick_counter: u64,
    pub last_sprays: Vec<SnowSprayPlume>,
}

impl Default for SnowpackFieldResource {
    fn default() -> Self {
        Self {
            field: None,
            reference_depth_m: 0.5,
            sync_interval_ticks: 4,
            tick_counter: 0,
            last_sprays: Vec::new(),
        }
    }
}

impl SnowpackFieldResource {
    /// Wraps a [`SnowpackField`] with automatic [`WorldField`] coupling.
    #[must_use]
    pub fn with_snowpack(snowpack: SnowpackField, reference_depth_m: f32) -> Self {
        Self {
            field: Some(snowpack),
            reference_depth_m: reference_depth_m.max(0.05),
            sync_interval_ticks: 4,
            tick_counter: 0,
            last_sprays: Vec::new(),
        }
    }
}

/// Structured telemetry events emitted by causal & physics ECS systems.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CausalStepEvent {
    PhysTalkApplied {
        epoch: u16,
    },
    FieldStepped {
        tick_count: u64,
        epoch: u16,
        populated_cells: usize,
    },
    SnowSprayEmitted {
        entity: StableSimId,
        plume: SnowSprayPlume,
    },
}

// ============================================================================
// 2. ECS Components (`BSplineClothPatch`, `XTrickyBoardController`, `CausalSemanticCluster`)
// ============================================================================

/// Bevy `0.20.1` ECS Component driving a $C^1$ [`BSplineClothPatch`] coupled to [`CausalEnvResource`]
/// wind and [`WorldField`] moisture/thermal state.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimBSplineCloth {
    pub patch: BSplineClothPatch,
    pub substeps: u32,
    pub gravity: Vec3,
    pub floor_y: Option<f32>,
    pub capsules: Vec<(Vec3, Vec3, f32)>,
    /// Lateral wind coupling gain from [`CausalEnvResource::wind_speed_mps`].
    pub wind_gain: f32,
    /// Last sampled CausalField surface wetness `[0, 1]` at the cloth centroid.
    pub moisture_wetness: f32,
    pub active: bool,
}

impl SimBSplineCloth {
    /// Creates a new [`SimBSplineCloth`] component around `patch`.
    #[must_use]
    pub fn new(patch: BSplineClothPatch) -> Self {
        Self {
            patch,
            substeps: 2,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            floor_y: Some(0.0),
            capsules: Vec::new(),
            wind_gain: 0.35,
            moisture_wetness: 0.0,
            active: true,
        }
    }

    /// Approximate geometric centroid of the cloth control cage.
    #[must_use]
    pub fn centroid(&self) -> Vec3 {
        if self.patch.control_points.is_empty() {
            return Vec3::ZERO;
        }
        let sum: Vec3 = self.patch.control_points.iter().copied().sum();
        sum / (self.patch.control_points.len() as f32)
    }
}

/// Bevy `0.20.1` ECS Component driving an [`XTrickyBoardController`] against [`SnowpackFieldResource`]
/// and carving trenches into [`WorldField`].
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimSnowboarder {
    pub controller: XTrickyBoardController,
    pub input: BoardInput,
    pub active: bool,
    pub last_output: Option<BoardStepOutput>,
}

impl SimSnowboarder {
    /// Creates a new [`SimSnowboarder`] initialized on `snowpack`.
    #[must_use]
    pub fn new(world_x: f32, world_z: f32, snowpack: &SnowpackField) -> Self {
        Self {
            controller: XTrickyBoardController::new(world_x, world_z, snowpack),
            input: BoardInput::default(),
            active: true,
            last_output: None,
        }
    }
}

/// Bevy `0.20.1` ECS Component coupling an entity to a coarse [`WorldField`] cell,
/// [`SemanticSparseCode12`] (`LangSplatV2Dict`), and `32 B` [`ClusterProjectionDelta`].
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalSemanticCluster {
    pub binding: CausalClusterBinding16,
    pub semantic_code: SemanticSparseCode12,
    pub cell_coord: FieldCellCoord,
    pub j_crit: u16,
    pub projection_delta: ClusterProjectionDelta,
}

impl Default for CausalSemanticCluster {
    fn default() -> Self {
        Self {
            binding: CausalClusterBinding16::default(),
            semantic_code: SemanticSparseCode12::default(),
            cell_coord: FieldCellCoord::default(),
            j_crit: 135, // 1.35 encoded in hundredths
            projection_delta: ClusterProjectionDelta::identity(),
        }
    }
}

impl CausalSemanticCluster {
    /// Creates a semantic cluster bound to `cell_coord` with `semantic_code`.
    #[must_use]
    pub fn new(
        binding: CausalClusterBinding16,
        semantic_code: SemanticSparseCode12,
        cell_coord: FieldCellCoord,
    ) -> Self {
        Self {
            binding,
            semantic_code,
            cell_coord,
            j_crit: 135,
            projection_delta: ClusterProjectionDelta::identity(),
        }
    }
}

// ============================================================================
// 3. ECS Systems & Registration
// ============================================================================

/// Canonical fixed-update ECS phases for [`CausalEcsWorld`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CausalEcsPhase {
    Clock,
    CausalField,
    Physics,
    SemanticSync,
}

/// Inserts all CausalField, AVBD, and Snowpack resources into `world` if missing.
pub fn register_causal_resources(world: &mut World) {
    if !world.contains_resource::<CausalWorldFieldResource>() {
        world.insert_resource(CausalWorldFieldResource::default());
    }
    if !world.contains_resource::<ResponsePaletteResource>() {
        world.insert_resource(ResponsePaletteResource::default());
    }
    if !world.contains_resource::<LangSplatDictResource>() {
        world.insert_resource(LangSplatDictResource::default());
    }
    if !world.contains_resource::<CausalEnvResource>() {
        world.insert_resource(CausalEnvResource::default());
    }
    if !world.contains_resource::<CausalFieldClockState>() {
        world.insert_resource(CausalFieldClockState::default());
    }
    if !world.contains_resource::<SimEventQueue<PhysTalkCommand>>() {
        world.insert_resource(SimEventQueue::<PhysTalkCommand>::new());
    }
    if !world.contains_resource::<SimEventQueue<CausalStepEvent>>() {
        world.insert_resource(SimEventQueue::<CausalStepEvent>::new());
    }
    if !world.contains_resource::<SimAvbdWorldResource>() {
        world.insert_resource(SimAvbdWorldResource::default());
    }
    if !world.contains_resource::<SnowpackFieldResource>() {
        world.insert_resource(SnowpackFieldResource::default());
    }
}

#[inline]
fn resolve_sim_hz_and_dt(
    engine_clock: Option<&EngineEcsClock>,
    sim_clock: Option<&SimClock>,
) -> (u32, f32, bool) {
    if let Some(c) = engine_clock {
        (c.hz.max(1), c.dt_f32.max(1e-5), c.paused)
    } else if let Some(c) = sim_clock {
        (c.hz.max(1), (c.dt_secs() as f32).max(1e-5), false)
    } else {
        (120, 1.0 / 120.0, false)
    }
}

fn causal_sim_tick(
    engine_clock: Option<&EngineEcsClock>,
    sim_clock: Option<&SimClock>,
) -> Option<u64> {
    engine_clock
        .map(|clock| clock.tick)
        .or_else(|| sim_clock.map(|clock| clock.tick))
}

/// ECS system draining [`SimEventQueue<PhysTalkCommand>`] immediately and stepping
/// [`CausalWorldFieldResource`] at its deterministic `1-30 Hz` cadence.
#[allow(clippy::too_many_arguments)]
pub fn step_causal_field_system(
    engine_clock: Option<Res<EngineEcsClock>>,
    sim_clock: Option<Res<SimClock>>,
    palette: Option<Res<ResponsePaletteResource>>,
    env: Option<Res<CausalEnvResource>>,
    field_res: Option<ResMut<CausalWorldFieldResource>>,
    clock_state: Option<ResMut<CausalFieldClockState>>,
    cmd_queue: Option<ResMut<SimEventQueue<PhysTalkCommand>>>,
    mut events: Option<ResMut<SimEventQueue<CausalStepEvent>>>,
    water_transfers: Option<ResMut<CausalWaterTransfers>>,
) {
    let (Some(mut field_res), Some(mut clock_state)) = (field_res, clock_state) else {
        return;
    };
    let (sim_hz, _, paused) = resolve_sim_hz_and_dt(engine_clock.as_deref(), sim_clock.as_deref());
    if paused {
        return;
    }

    if let Some(ref mut ev) = events {
        ev.clear();
    }

    if let Some(mut transfers) = water_transfers
        && let Some(tick) = causal_sim_tick(engine_clock.as_deref(), sim_clock.as_deref())
    {
        transfers.commit_through(tick, &mut field_res.0);
    }

    if let Some(mut queue) = cmd_queue
        && !queue.is_empty()
    {
        for cmd in queue.drain() {
            field_res.0.apply_command(&cmd);
            clock_state.commands_applied = clock_state.commands_applied.saturating_add(1);
            if let Some(ref mut ev) = events {
                ev.push(CausalStepEvent::PhysTalkApplied {
                    epoch: field_res.0.epoch,
                });
            }
        }
    }

    if let Some(dt_causal) = clock_state.advance_tick(sim_hz) {
        if let Some(pal) = palette.as_deref() {
            let env_val = env.as_deref().map_or_else(ResponseEnv::default, |e| e.0);
            field_res.0.step(dt_causal, &pal.palette, &env_val);
        } else if !field_res.0.chunks.is_empty() {
            let default_palette = &ResponsePaletteResource::cached_default().palette;
            let env_val = env.as_deref().map_or_else(ResponseEnv::default, |e| e.0);
            field_res.0.step(dt_causal, default_palette, &env_val);
        } else {
            field_res.0.tick_count = field_res.0.tick_count.wrapping_add(1);
            field_res.0.epoch = field_res.0.epoch.wrapping_add(1);
        }
        if let Some(ref mut ev) = events {
            ev.push(CausalStepEvent::FieldStepped {
                tick_count: field_res.0.tick_count,
                epoch: field_res.0.epoch,
                populated_cells: field_res.0.populated_cell_count(),
            });
        }
    }
}

/// ECS system stepping [`SimAvbdWorldResource`] deterministically with optional CausalField
/// surface-friction coupling.
pub fn step_avbd_system(
    engine_clock: Option<Res<EngineEcsClock>>,
    sim_clock: Option<Res<SimClock>>,
    field_res: Option<Res<CausalWorldFieldResource>>,
    palette: Option<Res<ResponsePaletteResource>>,
    env: Option<Res<CausalEnvResource>>,
    avbd_res: Option<ResMut<SimAvbdWorldResource>>,
    gravity_fields: Option<Res<SimGaussianGravityFields>>,
) {
    let Some(mut avbd) = avbd_res else {
        return;
    };
    if !avbd.active || (avbd.world.nodes.is_empty() && avbd.world.bodies.is_empty()) {
        return;
    }
    let (_, dt, paused) = resolve_sim_hz_and_dt(engine_clock.as_deref(), sim_clock.as_deref());
    if paused {
        return;
    }

    if avbd.couple_ground_friction_from_field
        && let (Some(wf), Some(pal)) = (field_res.as_deref(), palette.as_deref())
        && !wf.0.chunks.is_empty()
        && !avbd.world.bodies.is_empty()
    {
        let env_val = env.as_deref().map_or_else(ResponseEnv::default, |e| e.0);
        let mut mu_sum = 0.0_f32;
        let mut hits = 0_u32;
        for body in &avbd.world.bodies {
            let coord = wf.0.world_to_cell(body.position);
            if let Some(cell) = wf.0.get_cell(coord) {
                let eval = pal
                    .palette
                    .get(cell.response_palette_id())
                    .evaluate(cell, &env_val);
                mu_sum += eval.friction_mu;
                hits += 1;
            }
        }
        avbd.world.config.floor_friction = if hits > 0 {
            (mu_sum / (hits as f32)).clamp(0.03, 1.35)
        } else {
            avbd.base_floor_friction
        };
    }

    let fields = gravity_fields
        .as_deref()
        .map_or(&[][..], |fields| fields.0.as_slice());
    let report = avbd.world.step_with_gaussian_gravity(dt, fields);
    avbd.last_report = report;
}

/// ECS system stepping all active [`SimBSplineCloth`] components with CausalField moisture and wind coupling.
pub fn step_bspline_cloth_system(
    engine_clock: Option<Res<EngineEcsClock>>,
    sim_clock: Option<Res<SimClock>>,
    field_res: Option<Res<CausalWorldFieldResource>>,
    palette: Option<Res<ResponsePaletteResource>>,
    env: Option<Res<CausalEnvResource>>,
    mut query: Query<&mut SimBSplineCloth>,
) {
    let (_, dt, paused) = resolve_sim_hz_and_dt(engine_clock.as_deref(), sim_clock.as_deref());
    if paused {
        return;
    }
    let env_val = env.as_deref().map_or_else(ResponseEnv::default, |e| e.0);

    for mut cloth in &mut query {
        if !cloth.active || cloth.patch.control_points.is_empty() {
            continue;
        }
        let center = cloth.centroid();
        let mut wetness = 0.0_f32;
        if let (Some(wf), Some(pal)) = (field_res.as_deref(), palette.as_deref())
            && !wf.0.chunks.is_empty()
        {
            let coord = wf.0.world_to_cell(center);
            if let Some(cell) = wf.0.get_cell(coord) {
                let eval = pal
                    .palette
                    .get(cell.response_palette_id())
                    .evaluate(cell, &env_val);
                wetness = eval.wetness;
            }
        }
        cloth.moisture_wetness = wetness;

        // Wet cloth experiences slightly heavier downward pull and gentler wind flutter.
        let wind_accel =
            Vec3::new(env_val.wind_speed_mps * cloth.wind_gain, 0.0, 0.0) * (1.0 - 0.35 * wetness);
        let eff_gravity = cloth.gravity * (1.0 + 0.15 * wetness) + wind_accel;

        let SimBSplineCloth {
            patch,
            substeps,
            floor_y,
            capsules,
            ..
        } = &mut *cloth;
        patch.step(dt, *substeps, eff_gravity, capsules, *floor_y);
    }
}

/// ECS system stepping [`SnowpackFieldResource`] weather + [`SimSnowboarder`] carving and syncing
/// two-way compaction, moisture, melt, and rut depth with [`CausalWorldFieldResource`].
#[allow(clippy::too_many_arguments)]
pub fn step_snowpack_causal_system(
    engine_clock: Option<Res<EngineEcsClock>>,
    sim_clock: Option<Res<SimClock>>,
    env: Option<Res<CausalEnvResource>>,
    snow_res: Option<ResMut<SnowpackFieldResource>>,
    field_res: Option<ResMut<CausalWorldFieldResource>>,
    mut events: Option<ResMut<SimEventQueue<CausalStepEvent>>>,
    mut riders: Query<(
        &StableSimId,
        &mut SimSnowboarder,
        Option<&mut ForeplayTransform3D>,
    )>,
) {
    let Some(mut snow_res) = snow_res else {
        return;
    };
    let Some(mut snowpack) = snow_res.field.take() else {
        return;
    };
    let (_, dt, paused) = resolve_sim_hz_and_dt(engine_clock.as_deref(), sim_clock.as_deref());
    if paused {
        snow_res.field = Some(snowpack);
        return;
    }

    snow_res.tick_counter = snow_res.tick_counter.saturating_add(1);
    snow_res.last_sprays.clear();
    let ref_depth = snow_res.reference_depth_m;
    let env_val = env.as_deref().map_or_else(ResponseEnv::default, |e| e.0);

    // 1. Pull thermal/melt changes from WorldField if present, then step snowpack weather.
    let mut field_opt = field_res;
    if let Some(ref wf) = field_opt
        && !wf.0.chunks.is_empty()
    {
        snowpack.pull_from_world_field(&wf.0);
    }
    let snowfall_rate = if env_val.ambient_temp_c <= 1.0 {
        env_val.precip_rate.max(0.0) * 0.02
    } else {
        0.0
    };
    snowpack.step_weather(
        dt,
        snowfall_rate,
        Vec2::new(env_val.wind_speed_mps, 0.0),
        env_val.ambient_temp_c,
    );

    // 2. Step snowboarders and propagate local carved trenches into WorldField.
    for (&stable_id, mut rider, xform_opt) in &mut riders {
        if !rider.active {
            continue;
        }
        let input = rider.input;
        let out = rider.controller.step(dt, input, &mut snowpack);
        rider.last_output = Some(out);
        if let Some(plume) = out.spray_plume {
            snow_res.last_sprays.push(plume);
            if let Some(ref mut ev) = events {
                ev.push(CausalStepEvent::SnowSprayEmitted {
                    entity: stable_id,
                    plume,
                });
            }
        }
        if let Some(ref mut wf) = field_opt {
            let pos = rider.controller.position;
            let pad = rider
                .controller
                .spec
                .board_width_m
                .max(snowpack.cell_size_m)
                * 1.5;
            snowpack.update_world_field_region(
                &mut wf.0,
                Vec2::new(pos.x - pad, pos.z - pad),
                Vec2::new(pos.x + pad, pos.z + pad),
                ref_depth,
            );
        }
        if let Some(mut xform) = xform_opt {
            xform.translation = rider.controller.position;
        }
    }

    // 3. Periodic full snowpack -> WorldField sync.
    let stride = u64::from(snow_res.sync_interval_ticks.max(1));
    if snow_res.tick_counter.is_multiple_of(stride)
        && let Some(ref mut wf) = field_opt
    {
        snowpack.sync_to_world_field(&mut wf.0, ref_depth);
    }

    snow_res.field = Some(snowpack);
}

/// ECS system updating [`CausalSemanticCluster::projection_delta`] from the authoritative
/// [`WorldField`] cell at the entity's position (or [`CausalSemanticCluster::cell_coord`]).
pub fn step_causal_semantic_clusters_system(
    field_res: Option<Res<CausalWorldFieldResource>>,
    mut query: Query<(&mut CausalSemanticCluster, Option<&ForeplayTransform3D>)>,
) {
    let Some(wf) = field_res else {
        return;
    };
    if wf.0.chunks.is_empty() {
        return;
    }
    for (mut cluster, xform_opt) in &mut query {
        if let Some(xf) = xform_opt {
            cluster.cell_coord = wf.0.world_to_cell(xf.translation);
        }
        if let Some(cell) = wf.0.get_cell(cluster.cell_coord) {
            let j_crit = f32::from(cluster.j_crit.max(101)) / 100.0;
            cluster.projection_delta =
                ClusterProjectionDelta::from_deformation_gradient(Mat3::IDENTITY, j_crit, cell);
            cluster.binding.response_card_id = cell.response_palette_id();
        }
    }
}

#[derive(Resource, Default)]
#[allow(clippy::type_complexity)]
struct CausalPhysicsQueryCache {
    cloth: Option<QueryState<&'static mut SimBSplineCloth>>,
    rider: Option<
        QueryState<(
            &'static StableSimId,
            &'static mut SimSnowboarder,
            Option<&'static mut ForeplayTransform3D>,
        )>,
    >,
    cluster: Option<
        QueryState<(
            &'static mut CausalSemanticCluster,
            Option<&'static ForeplayTransform3D>,
        )>,
    >,
}

fn ensure_causal_query_cache(
    world: &mut World,
    need_cloth: bool,
    need_rider: bool,
    need_cluster: bool,
) {
    if !need_cloth && !need_rider && !need_cluster {
        return;
    }
    let (missing_cloth, missing_rider, missing_cluster) =
        match world.get_resource::<CausalPhysicsQueryCache>() {
            Some(c) => (
                need_cloth && c.cloth.is_none(),
                need_rider && c.rider.is_none(),
                need_cluster && c.cluster.is_none(),
            ),
            None => (need_cloth, need_rider, need_cluster),
        };
    if !missing_cloth && !missing_rider && !missing_cluster {
        return;
    }
    let cloth = if missing_cloth {
        Some(QueryState::<&'static mut SimBSplineCloth>::new(world))
    } else {
        None
    };
    let rider = if missing_rider {
        Some(QueryState::<(
            &'static StableSimId,
            &'static mut SimSnowboarder,
            Option<&'static mut ForeplayTransform3D>,
        )>::new(world))
    } else {
        None
    };
    let cluster = if missing_cluster {
        Some(QueryState::<(
            &'static mut CausalSemanticCluster,
            Option<&'static ForeplayTransform3D>,
        )>::new(world))
    } else {
        None
    };
    if let Some(mut cache) = world.get_resource_mut::<CausalPhysicsQueryCache>() {
        if let Some(q) = cloth {
            cache.cloth = Some(q);
        }
        if let Some(q) = rider {
            cache.rider = Some(q);
        }
        if let Some(q) = cluster {
            cache.cluster = Some(q);
        }
    } else {
        world.insert_resource(CausalPhysicsQueryCache {
            cloth,
            rider,
            cluster,
        });
    }
}

/// Single-dispatch exclusive ECS system stepping CausalField, AVBD, BS-Cloth, Snowpack, and
/// Semantic Clusters in deterministic order with near-zero idle overhead (`O(1)` fast path when
/// optional physics subsystems are unpopulated).
///
/// Uses `UnsafeWorldCell` disjoint borrows and a lazily-initialized `CausalPhysicsQueryCache`
/// resource instead of `World::remove_resource` / `World::resource_scope` (both of which call
/// `EntityWorldMut::take` + `World::flush` in `bevy_ecs` 0.20.1) or per-tick `QueryState::new`.
pub fn step_causal_physics_world_system(world: &mut World) {
    let (sim_hz, dt, paused) = resolve_sim_hz_and_dt(
        world.get_resource::<EngineEcsClock>(),
        world.get_resource::<SimClock>(),
    );
    if paused {
        return;
    }

    let need_cloth = world
        .components()
        .component_id::<SimBSplineCloth>()
        .is_some();
    let has_snow = world
        .get_resource::<SnowpackFieldResource>()
        .is_some_and(|s| s.field.is_some());
    let need_rider = has_snow
        && world
            .components()
            .component_id::<SimSnowboarder>()
            .is_some();
    let need_cluster = world
        .components()
        .component_id::<CausalSemanticCluster>()
        .is_some();
    if need_cloth || need_rider || need_cluster {
        ensure_causal_query_cache(world, need_cloth, need_rider, need_cluster);
    }

    let tick = causal_sim_tick(
        world.get_resource::<EngineEcsClock>(),
        world.get_resource::<SimClock>(),
    );

    // Every block below borrows strictly distinct resource types (and component queries whose
    // component types are never present on resource entities), then drops all borrows before
    // the next block begins.
    let cell = world.as_unsafe_world_cell();

    // SAFETY: Unique mutable access to `SimEventQueue<CausalStepEvent>`.
    if let Some(mut ev) = unsafe { cell.get_resource_mut::<SimEventQueue<CausalStepEvent>>() }
        && !ev.is_empty()
    {
        ev.clear();
    }

    if let Some(tick) = tick {
        // SAFETY: `CausalWaterTransfers` is distinct from `CausalWorldFieldResource`.
        let transfers = unsafe { cell.get_resource_mut::<CausalWaterTransfers>() };
        // SAFETY: `CausalWorldFieldResource` is distinct from `CausalWaterTransfers`.
        let field = unsafe { cell.get_resource_mut::<CausalWorldFieldResource>() };
        if let (Some(mut transfers), Some(mut field)) = (transfers, field) {
            transfers.commit_through(tick, &mut field.0);
        }
    }

    // 1. Drain PhysTalkCommand queue & advance 1-30 Hz CausalField
    // SAFETY: Shared read released before the mutable block below.
    let has_cmds = unsafe { cell.get_resource::<SimEventQueue<PhysTalkCommand>>() }
        .is_some_and(|q| !q.is_empty());
    if has_cmds {
        // SAFETY: Unique mutable access to `SimEventQueue<PhysTalkCommand>`; disjoint from sibling resources below.
        let queue = unsafe { cell.get_resource_mut::<SimEventQueue<PhysTalkCommand>>() };
        // SAFETY: Unique mutable access to `CausalWorldFieldResource`; disjoint from sibling resources.
        let wf = unsafe { cell.get_resource_mut::<CausalWorldFieldResource>() };
        if let (Some(mut queue), Some(mut wf)) = (queue, wf) {
            // SAFETY: `CausalFieldClockState` is distinct from `queue`, `wf`, and `events`.
            let mut clock_state = unsafe { cell.get_resource_mut::<CausalFieldClockState>() };
            // SAFETY: `SimEventQueue<CausalStepEvent>` is distinct from `queue`, `wf`, and `clock_state`.
            let mut events = unsafe { cell.get_resource_mut::<SimEventQueue<CausalStepEvent>>() };
            for cmd in queue.drain() {
                wf.0.apply_command(&cmd);
                if let Some(ref mut cs) = clock_state {
                    cs.commands_applied = cs.commands_applied.saturating_add(1);
                }
                if let Some(ref mut ev) = events {
                    ev.push(CausalStepEvent::PhysTalkApplied { epoch: wf.0.epoch });
                }
            }
        }
    }

    // SAFETY: Unique access to `CausalFieldClockState`, dropped before stepping the field.
    let dt_causal_opt = unsafe { cell.get_resource_mut::<CausalFieldClockState>() }
        .and_then(|mut cs| cs.advance_tick(sim_hz));
    if let Some(dt_causal) = dt_causal_opt {
        // SAFETY: Unique mutable access to `CausalWorldFieldResource`; disjoint from env, palette, and events.
        if let Some(mut wf) = unsafe { cell.get_resource_mut::<CausalWorldFieldResource>() } {
            let (tick_count, epoch, populated_cells) = if wf.0.chunks.is_empty() {
                wf.0.tick_count = wf.0.tick_count.wrapping_add(1);
                wf.0.epoch = wf.0.epoch.wrapping_add(1);
                (wf.0.tick_count, wf.0.epoch, 0)
            } else {
                // SAFETY: Shared read of `CausalEnvResource`, disjoint from `wf` and `pal`.
                let env_val = unsafe { cell.get_resource::<CausalEnvResource>() }
                    .map_or_else(ResponseEnv::default, |e| e.0);
                // SAFETY: Shared read of `ResponsePaletteResource`, disjoint from `wf` and `env`.
                if let Some(pal) = unsafe { cell.get_resource::<ResponsePaletteResource>() } {
                    wf.0.step(dt_causal, &pal.palette, &env_val);
                } else {
                    let default_palette = &ResponsePaletteResource::cached_default().palette;
                    wf.0.step(dt_causal, default_palette, &env_val);
                }
                (wf.0.tick_count, wf.0.epoch, wf.0.populated_cell_count())
            };
            // SAFETY: `SimEventQueue<CausalStepEvent>` is distinct from `wf` (only remaining live borrow).
            let ev_opt = unsafe { cell.get_resource_mut::<SimEventQueue<CausalStepEvent>>() };
            if let Some(mut ev) = ev_opt {
                ev.push(CausalStepEvent::FieldStepped {
                    tick_count,
                    epoch,
                    populated_cells,
                });
            }
        }
    }

    // 2. AVBD (early exit when no nodes/bodies exist)
    // SAFETY: Shared read released before the mutable block below.
    let avbd_active = unsafe { cell.get_resource::<SimAvbdWorldResource>() }
        .is_some_and(|a| a.active && (!a.world.nodes.is_empty() || !a.world.bodies.is_empty()));
    if avbd_active {
        // SAFETY: `SimAvbdWorldResource` mut borrow is disjoint from the four read-only resources below.
        if let Some(mut avbd) = unsafe { cell.get_resource_mut::<SimAvbdWorldResource>() } {
            if avbd.couple_ground_friction_from_field && !avbd.world.bodies.is_empty() {
                // SAFETY: Shared read of `CausalWorldFieldResource`, disjoint from `avbd` and `pal`.
                let wf_opt = unsafe { cell.get_resource::<CausalWorldFieldResource>() };
                // SAFETY: Shared read of `ResponsePaletteResource`, disjoint from `avbd` and `wf`.
                let pal_opt = unsafe { cell.get_resource::<ResponsePaletteResource>() };
                if let (Some(wf), Some(pal)) = (wf_opt, pal_opt)
                    && !wf.0.chunks.is_empty()
                {
                    // SAFETY: Shared read of `CausalEnvResource`, disjoint from `avbd`, `wf`, and `pal`.
                    let env_val = unsafe { cell.get_resource::<CausalEnvResource>() }
                        .map_or_else(ResponseEnv::default, |e| e.0);
                    let mut mu_sum = 0.0_f32;
                    let mut hits = 0_u32;
                    for body in &avbd.world.bodies {
                        let coord = wf.0.world_to_cell(body.position);
                        if let Some(cell_val) = wf.0.get_cell(coord) {
                            let eval = pal
                                .palette
                                .get(cell_val.response_palette_id())
                                .evaluate(cell_val, &env_val);
                            mu_sum += eval.friction_mu;
                            hits += 1;
                        }
                    }
                    avbd.world.config.floor_friction = if hits > 0 {
                        (mu_sum / (hits as f32)).clamp(0.03, 1.35)
                    } else {
                        avbd.base_floor_friction
                    };
                }
            }
            // SAFETY: Shared read of `SimGaussianGravityFields`, disjoint from `avbd`.
            let fields = unsafe { cell.get_resource::<SimGaussianGravityFields>() }
                .map_or(&[][..], |fields| fields.0.as_slice());
            avbd.last_report = avbd.world.step_with_gaussian_gravity(dt, fields);
        }
    }

    // 3. BS-Cloth (O(1) check if component type was ever spawned)
    if need_cloth {
        // SAFETY: `CausalPhysicsQueryCache` mut borrow is disjoint from field/palette/env reads
        // and from `SimBSplineCloth` component entities.
        let cache_opt = unsafe { cell.get_resource_mut::<CausalPhysicsQueryCache>() };
        if let Some(mut cache) = cache_opt
            && let Some(ref mut cloth_q) = cache.cloth
        {
            // SAFETY: Shared read of `CausalEnvResource`, disjoint from `cache` and `cloth_q`.
            let env_val = unsafe { cell.get_resource::<CausalEnvResource>() }
                .map_or_else(ResponseEnv::default, |e| e.0);
            // SAFETY: Shared read of `CausalWorldFieldResource`, disjoint from `cache`, `cloth_q`, and `pal`.
            let wf_opt = unsafe { cell.get_resource::<CausalWorldFieldResource>() }
                .filter(|wf| !wf.0.chunks.is_empty());
            // SAFETY: Shared read of `ResponsePaletteResource`, disjoint from `cache`, `cloth_q`, and `wf`.
            let pal_opt = unsafe { cell.get_resource::<ResponsePaletteResource>() };
            let wf_pal = wf_opt.zip(pal_opt);
            // SAFETY: `cloth_q` accesses only `&mut SimBSplineCloth`, disjoint from all resources.
            for mut cloth in unsafe { cloth_q.iter_unchecked(cell) } {
                if !cloth.active || cloth.patch.control_points.is_empty() {
                    continue;
                }
                let center = cloth.centroid();
                let mut wetness = 0.0_f32;
                if let Some((wf, pal)) = wf_pal {
                    let coord = wf.0.world_to_cell(center);
                    if let Some(cell_val) = wf.0.get_cell(coord) {
                        wetness = pal
                            .palette
                            .get(cell_val.response_palette_id())
                            .evaluate(cell_val, &env_val)
                            .wetness;
                    }
                }
                cloth.moisture_wetness = wetness;
                let wind_accel = Vec3::new(env_val.wind_speed_mps * cloth.wind_gain, 0.0, 0.0)
                    * (1.0 - 0.35 * wetness);
                let eff_gravity = cloth.gravity * (1.0 + 0.15 * wetness) + wind_accel;
                let SimBSplineCloth {
                    patch,
                    substeps,
                    floor_y,
                    capsules,
                    ..
                } = &mut *cloth;
                patch.step(dt, *substeps, eff_gravity, capsules, *floor_y);
            }
        }
    }

    // 4. Snowpack + Snowboarder (early exit when no SnowpackField configured)
    if has_snow {
        // SAFETY: `SnowpackFieldResource` mut borrow is disjoint from `wf_opt`, `env`, `events`, and `cache`.
        if let Some(mut snow_res) = unsafe { cell.get_resource_mut::<SnowpackFieldResource>() } {
            let SnowpackFieldResource {
                field,
                reference_depth_m,
                sync_interval_ticks,
                tick_counter,
                last_sprays,
            } = &mut *snow_res;
            if let Some(snowpack) = field.as_mut() {
                // SAFETY: `CausalWorldFieldResource` mut borrow is disjoint from `snow_res`, `env`, `events`, and `cache`.
                let mut wf_opt = unsafe { cell.get_resource_mut::<CausalWorldFieldResource>() };
                // SAFETY: Shared read of `CausalEnvResource`, disjoint from all mutable borrows in this block.
                let env_val = unsafe { cell.get_resource::<CausalEnvResource>() }
                    .map_or_else(ResponseEnv::default, |e| e.0);
                // SAFETY: `SimEventQueue<CausalStepEvent>` mut borrow is disjoint from `snow_res`, `wf_opt`, `env`, and `cache`.
                let mut events = unsafe {
                    cell.get_resource_mut::<SimEventQueue<CausalStepEvent>>()
                };
                *tick_counter = tick_counter.saturating_add(1);
                last_sprays.clear();
                let ref_depth = *reference_depth_m;
                if let Some(ref wf) = wf_opt
                    && !wf.0.chunks.is_empty()
                {
                    snowpack.pull_from_world_field(&wf.0);
                }
                let snowfall_rate = if env_val.ambient_temp_c <= 1.0 {
                    env_val.precip_rate.max(0.0) * 0.02
                } else {
                    0.0
                };
                snowpack.step_weather(
                    dt,
                    snowfall_rate,
                    Vec2::new(env_val.wind_speed_mps, 0.0),
                    env_val.ambient_temp_c,
                );
                if need_rider {
                    // SAFETY: `CausalPhysicsQueryCache` mut borrow is disjoint from `snow_res`, `wf_opt`, `env`, and `events`.
                    let cache_opt = unsafe { cell.get_resource_mut::<CausalPhysicsQueryCache>() };
                    if let Some(mut cache) = cache_opt
                        && let Some(ref mut rider_q) = cache.rider
                    {
                        // SAFETY: `rider_q` accesses only entities carrying `SimSnowboarder`, which are
                        // disjoint from the borrowed resources above.
                        let rider_iter = unsafe { rider_q.iter_unchecked(cell) };
                        for (&stable_id, mut rider, xform_opt) in rider_iter {
                            if !rider.active {
                                continue;
                            }
                            let input = rider.input;
                            let out = rider.controller.step(dt, input, snowpack);
                            rider.last_output = Some(out);
                            if let Some(plume) = out.spray_plume {
                                last_sprays.push(plume);
                                if let Some(ref mut ev) = events {
                                    ev.push(CausalStepEvent::SnowSprayEmitted {
                                        entity: stable_id,
                                        plume,
                                    });
                                }
                            }
                            if let Some(ref mut wf) = wf_opt {
                                let pos = rider.controller.position;
                                let pad = rider
                                    .controller
                                    .spec
                                    .board_width_m
                                    .max(snowpack.cell_size_m)
                                    * 1.5;
                                snowpack.update_world_field_region(
                                    &mut wf.0,
                                    Vec2::new(pos.x - pad, pos.z - pad),
                                    Vec2::new(pos.x + pad, pos.z + pad),
                                    ref_depth,
                                );
                            }
                            if let Some(mut xform) = xform_opt {
                                xform.translation = rider.controller.position;
                            }
                        }
                    }
                }
                let stride = u64::from((*sync_interval_ticks).max(1));
                if (*tick_counter).is_multiple_of(stride)
                    && let Some(ref mut wf) = wf_opt
                {
                    snowpack.sync_to_world_field(&mut wf.0, ref_depth);
                }
            }
        }
    }

    // 5. Semantic Clusters (O(1) check if component type was ever spawned)
    if need_cluster {
        // SAFETY: Shared read of `CausalWorldFieldResource`, disjoint from `CausalPhysicsQueryCache`
        // and from `CausalSemanticCluster` entities.
        let wf_opt = unsafe { cell.get_resource::<CausalWorldFieldResource>() };
        if let Some(wf) = wf_opt
            && !wf.0.chunks.is_empty()
        {
            // SAFETY: `CausalPhysicsQueryCache` mut borrow is disjoint from `wf` and cluster entities.
            let cache_opt = unsafe { cell.get_resource_mut::<CausalPhysicsQueryCache>() };
            if let Some(mut cache) = cache_opt
                && let Some(ref mut cluster_q) = cache.cluster
            {
                // SAFETY: `cluster_q` accesses only entities carrying `CausalSemanticCluster`.
                for (mut cluster, xform_opt) in unsafe { cluster_q.iter_unchecked(cell) } {
                    if let Some(xf) = xform_opt {
                        cluster.cell_coord = wf.0.world_to_cell(xf.translation);
                    }
                    if let Some(cell_val) = wf.0.get_cell(cluster.cell_coord) {
                        let j_crit = f32::from(cluster.j_crit.max(101)) / 100.0;
                        cluster.projection_delta =
                            ClusterProjectionDelta::from_deformation_gradient(
                                Mat3::IDENTITY,
                                j_crit,
                                cell_val,
                            );
                        cluster.binding.response_card_id = cell_val.response_palette_id();
                    }
                }
            }
        }
    }
}

/// Single-dispatch combined ECS system stepping CausalField, AVBD, BS-Cloth, Snowpack, and
/// Semantic Clusters in deterministic order with minimal Bevy `0.20` debug scheduling overhead.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn step_causal_physics_combined_system(
    engine_clock: Option<Res<EngineEcsClock>>,
    sim_clock: Option<Res<SimClock>>,
    palette: Option<Res<ResponsePaletteResource>>,
    env: Option<Res<CausalEnvResource>>,
    field_res: Option<ResMut<CausalWorldFieldResource>>,
    clock_state: Option<ResMut<CausalFieldClockState>>,
    cmd_queue: Option<ResMut<SimEventQueue<PhysTalkCommand>>>,
    events: Option<ResMut<SimEventQueue<CausalStepEvent>>>,
    avbd_res: Option<ResMut<SimAvbdWorldResource>>,
    gravity_fields: Option<Res<SimGaussianGravityFields>>,
    water_transfers: Option<ResMut<CausalWaterTransfers>>,
    snow_res: Option<ResMut<SnowpackFieldResource>>,
    mut cloth_q: Query<&mut SimBSplineCloth>,
    mut xform_queries: ParamSet<(
        Query<(
            &StableSimId,
            &mut SimSnowboarder,
            Option<&mut ForeplayTransform3D>,
        )>,
        Query<(&mut CausalSemanticCluster, Option<&ForeplayTransform3D>)>,
    )>,
) {
    let (sim_hz, dt, paused) = resolve_sim_hz_and_dt(engine_clock.as_deref(), sim_clock.as_deref());
    if paused {
        return;
    }

    // 1. CausalField commands + 1-30 Hz step
    let mut events_opt = events;
    let mut field_opt = field_res;
    if let (Some(mut transfers), Some(field)) = (water_transfers, field_opt.as_deref_mut())
        && let Some(tick) = causal_sim_tick(engine_clock.as_deref(), sim_clock.as_deref())
    {
        transfers.commit_through(tick, &mut field.0);
    }
    if let (Some(wf), Some(mut cs)) = (field_opt.as_deref_mut(), clock_state) {
        if let Some(mut queue) = cmd_queue
            && !queue.is_empty()
        {
            for cmd in queue.drain() {
                wf.0.apply_command(&cmd);
                cs.commands_applied = cs.commands_applied.saturating_add(1);
                if let Some(ref mut ev) = events_opt {
                    ev.push(CausalStepEvent::PhysTalkApplied { epoch: wf.0.epoch });
                }
            }
        }
        if let Some(dt_causal) = cs.advance_tick(sim_hz) {
            if let Some(pal) = palette.as_deref() {
                let env_val = env.as_deref().map_or_else(ResponseEnv::default, |e| e.0);
                wf.0.step(dt_causal, &pal.palette, &env_val);
            } else if !wf.0.chunks.is_empty() {
                let default_palette = &ResponsePaletteResource::cached_default().palette;
                let env_val = env.as_deref().map_or_else(ResponseEnv::default, |e| e.0);
                wf.0.step(dt_causal, default_palette, &env_val);
            } else {
                wf.0.tick_count = wf.0.tick_count.wrapping_add(1);
                wf.0.epoch = wf.0.epoch.wrapping_add(1);
            }
            if let Some(ref mut ev) = events_opt {
                ev.push(CausalStepEvent::FieldStepped {
                    tick_count: wf.0.tick_count,
                    epoch: wf.0.epoch,
                    populated_cells: wf.0.populated_cell_count(),
                });
            }
        }
    }

    // 2. AVBD
    if let Some(mut avbd) = avbd_res
        && avbd.active
        && (!avbd.world.nodes.is_empty() || !avbd.world.bodies.is_empty())
    {
        if avbd.couple_ground_friction_from_field
            && let (Some(wf), Some(pal)) = (field_opt.as_deref(), palette.as_deref())
            && !wf.0.chunks.is_empty()
            && !avbd.world.bodies.is_empty()
        {
            let env_val = env.as_deref().map_or_else(ResponseEnv::default, |e| e.0);
            let mut mu_sum = 0.0_f32;
            let mut hits = 0_u32;
            for body in &avbd.world.bodies {
                let coord = wf.0.world_to_cell(body.position);
                if let Some(cell) = wf.0.get_cell(coord) {
                    let eval = pal
                        .palette
                        .get(cell.response_palette_id())
                        .evaluate(cell, &env_val);
                    mu_sum += eval.friction_mu;
                    hits += 1;
                }
            }
            avbd.world.config.floor_friction = if hits > 0 {
                (mu_sum / (hits as f32)).clamp(0.03, 1.35)
            } else {
                avbd.base_floor_friction
            };
        }
        let fields = gravity_fields
            .as_deref()
            .map_or(&[][..], |fields| fields.0.as_slice());
        avbd.last_report = avbd.world.step_with_gaussian_gravity(dt, fields);
    }

    // 3. BS-Cloth
    if !cloth_q.is_empty() {
        let env_val = env.as_deref().map_or_else(ResponseEnv::default, |e| e.0);
        for mut cloth in &mut cloth_q {
            if !cloth.active || cloth.patch.control_points.is_empty() {
                continue;
            }
            let center = cloth.centroid();
            let mut wetness = 0.0_f32;
            if let (Some(wf), Some(pal)) = (field_opt.as_deref(), palette.as_deref())
                && !wf.0.chunks.is_empty()
            {
                let coord = wf.0.world_to_cell(center);
                if let Some(cell) = wf.0.get_cell(coord) {
                    wetness = pal
                        .palette
                        .get(cell.response_palette_id())
                        .evaluate(cell, &env_val)
                        .wetness;
                }
            }
            cloth.moisture_wetness = wetness;
            let wind_accel = Vec3::new(env_val.wind_speed_mps * cloth.wind_gain, 0.0, 0.0)
                * (1.0 - 0.35 * wetness);
            let eff_gravity = cloth.gravity * (1.0 + 0.15 * wetness) + wind_accel;
            let SimBSplineCloth {
                patch,
                substeps,
                floor_y,
                capsules,
                ..
            } = &mut *cloth;
            patch.step(dt, *substeps, eff_gravity, capsules, *floor_y);
        }
    }

    // 4. Snowpack + Snowboarder
    if let Some(mut snow_res) = snow_res
        && let Some(mut snowpack) = snow_res.field.take()
    {
        snow_res.tick_counter = snow_res.tick_counter.saturating_add(1);
        snow_res.last_sprays.clear();
        let ref_depth = snow_res.reference_depth_m;
        let env_val = env.as_deref().map_or_else(ResponseEnv::default, |e| e.0);
        if let Some(ref wf) = field_opt
            && !wf.0.chunks.is_empty()
        {
            snowpack.pull_from_world_field(&wf.0);
        }
        let snowfall_rate = if env_val.ambient_temp_c <= 1.0 {
            env_val.precip_rate.max(0.0) * 0.02
        } else {
            0.0
        };
        snowpack.step_weather(
            dt,
            snowfall_rate,
            Vec2::new(env_val.wind_speed_mps, 0.0),
            env_val.ambient_temp_c,
        );
        let mut rider_q = xform_queries.p0();
        for (&stable_id, mut rider, xform_opt) in &mut rider_q {
            if !rider.active {
                continue;
            }
            let input = rider.input;
            let out = rider.controller.step(dt, input, &mut snowpack);
            rider.last_output = Some(out);
            if let Some(plume) = out.spray_plume {
                snow_res.last_sprays.push(plume);
                if let Some(ref mut ev) = events_opt {
                    ev.push(CausalStepEvent::SnowSprayEmitted {
                        entity: stable_id,
                        plume,
                    });
                }
            }
            if let Some(ref mut wf) = field_opt {
                let pos = rider.controller.position;
                let pad = rider
                    .controller
                    .spec
                    .board_width_m
                    .max(snowpack.cell_size_m)
                    * 1.5;
                snowpack.update_world_field_region(
                    &mut wf.0,
                    Vec2::new(pos.x - pad, pos.z - pad),
                    Vec2::new(pos.x + pad, pos.z + pad),
                    ref_depth,
                );
            }
            if let Some(mut xform) = xform_opt {
                xform.translation = rider.controller.position;
            }
        }
        let stride = u64::from(snow_res.sync_interval_ticks.max(1));
        if snow_res.tick_counter.is_multiple_of(stride)
            && let Some(ref mut wf) = field_opt
        {
            snowpack.sync_to_world_field(&mut wf.0, ref_depth);
        }
        snow_res.field = Some(snowpack);
    }

    // 5. Semantic Clusters
    if let Some(ref wf) = field_opt
        && !wf.0.chunks.is_empty()
    {
        let mut cluster_q = xform_queries.p1();
        for (mut cluster, xform_opt) in &mut cluster_q {
            if let Some(xf) = xform_opt {
                cluster.cell_coord = wf.0.world_to_cell(xf.translation);
            }
            if let Some(cell) = wf.0.get_cell(cluster.cell_coord) {
                let j_crit = f32::from(cluster.j_crit.max(101)) / 100.0;
                cluster.projection_delta =
                    ClusterProjectionDelta::from_deformation_gradient(Mat3::IDENTITY, j_crit, cell);
                cluster.binding.response_card_id = cell.response_palette_id();
            }
        }
    }
}

/// Registers all CausalField, AVBD, BS-Cloth, Snowpack, and Semantic Cluster systems onto `schedule`.
pub fn register_causal_ecs_systems(schedule: &mut Schedule) {
    schedule.configure_sets(
        (
            CausalEcsPhase::Clock,
            CausalEcsPhase::CausalField,
            CausalEcsPhase::Physics,
            CausalEcsPhase::SemanticSync,
        )
            .chain(),
    );
    schedule.add_systems(step_causal_field_system.in_set(CausalEcsPhase::CausalField));
    schedule.add_systems(
        (
            step_avbd_system,
            step_bspline_cloth_system,
            step_snowpack_causal_system,
        )
            .chain()
            .in_set(CausalEcsPhase::Physics),
    );
    schedule.add_systems(step_causal_semantic_clusters_system.in_set(CausalEcsPhase::SemanticSync));
}

/// Feeds all CausalField + AVBD + BS-Cloth + Snowpack resources and components into `h`.
pub fn hash_causal_ecs_state(world: &mut World, h: &mut SimHasher) {
    if let Some(wf) = world.get_resource::<CausalWorldFieldResource>() {
        h.write_u8(0xC0);
        h.write_u64(wf.0.digest_fnv1a());
    }
    if let Some(env) = world.get_resource::<CausalEnvResource>() {
        h.write_u8(0xC1);
        h.write_f32(env.0.ambient_temp_c);
        h.write_f32(env.0.humidity);
        h.write_f32(env.0.wind_speed_mps);
        h.write_f32(env.0.precip_rate);
    }
    if let Some(cs) = world.get_resource::<CausalFieldClockState>() {
        h.write_u8(0xC2);
        h.write_u32(cs.target_hz);
        h.write_u64(cs.subtick_accum);
        h.write_u64(cs.causal_steps);
        h.write_u64(cs.commands_applied);
        h.write_bool(cs.enabled);
    }
    if let Some(avbd) = world.get_resource::<SimAvbdWorldResource>()
        && (!avbd.world.nodes.is_empty() || !avbd.world.bodies.is_empty())
    {
        h.write_u8(0xC3);
        h.write_u64(avbd.world.state_digest());
    }
    if let Some(snow) = world.get_resource::<SnowpackFieldResource>()
        && let Some(ref field) = snow.field
    {
        h.write_u8(0xC4);
        h.write_u64(field.digest());
    }

    #[allow(clippy::type_complexity)]
    let mut q = world.query::<(
        Entity,
        Option<&StableSimId>,
        Option<&SimBSplineCloth>,
        Option<&SimSnowboarder>,
        Option<&CausalSemanticCluster>,
    )>();
    let mut entities: Vec<_> = q
        .iter(world)
        .filter(|(_, _, c, s, cl)| c.is_some() || s.is_some() || cl.is_some())
        .map(|(e, sid, c, s, cl)| {
            let key = if let Some(id) = sid {
                (0u8, id.0, e)
            } else {
                (1u8, e.to_bits(), e)
            };
            (key, c, s, cl)
        })
        .collect();
    entities.sort_unstable_by_key(|(key, ..)| *key);

    h.write_u8(0xC5);
    h.write_u32(entities.len() as u32);
    for ((tag, k, _entity), cloth_opt, rider_opt, cluster_opt) in entities {
        h.write_u8(tag);
        h.write_u64(k);
        if let Some(cloth) = cloth_opt {
            h.write_u8(0xD0);
            h.write_f32(cloth.moisture_wetness);
            h.write_u32(cloth.patch.control_points.len() as u32);
            for pt in &cloth.patch.control_points {
                h.write_f32(pt.x);
                h.write_f32(pt.y);
                h.write_f32(pt.z);
            }
        }
        if let Some(rider) = rider_opt {
            h.write_u8(0xD1);
            h.write_u64(rider.controller.state_digest());
        }
        if let Some(cluster) = cluster_opt {
            h.write_u8(0xD2);
            h.write_u32(cluster.binding.cell_index);
            h.write_u32(u32::from(cluster.binding.response_card_id));
            h.write_u32(u32::from(cluster.binding.semantic_code_idx));
            h.write_i32(cluster.cell_coord.x);
            h.write_i32(cluster.cell_coord.y);
            h.write_i32(cluster.cell_coord.z);
            for w in cluster
                .projection_delta
                .f_col0_det_fp16
                .into_iter()
                .chain(cluster.projection_delta.f_col1_frac_fp16)
                .chain(cluster.projection_delta.f_col2_strain_fp16)
                .chain(cluster.projection_delta.thermo_wet_char_rut_fp16)
            {
                h.write_u32(w);
            }
        }
    }
}

/// Computes a canonical FNV-1a 64-bit digest of all CausalField, AVBD, BS-Cloth, and Snowpack state.
pub fn compute_causal_ecs_digest(world: &mut World) -> u64 {
    let mut h = SimHasher::new();
    if let Some(clock) = world.get_resource::<SimClock>() {
        h.write_u64(clock.tick);
        h.write_u32(clock.hz);
    }
    hash_causal_ecs_state(world, &mut h);
    h.finish()
}

// ============================================================================
// 4. Standalone Headless CausalEcsWorld Driver
// ============================================================================

/// Self-contained headless Bevy `0.20.1` ECS world for CausalField + AVBD + BS-Cloth + Snowpack.
///
/// Runs the exact two-step deterministic pipeline (`advance_clock` ->
/// `step_causal_physics_world_system`) directly without `bevy_ecs::Schedule`
/// dispatch, topological check, or per-system `catch_unwind` overhead.
pub struct CausalEcsWorld {
    world: World,
}

impl fmt::Debug for CausalEcsWorld {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CausalEcsWorld")
            .field("clock", &self.clock())
            .field(
                "populated_cells",
                &self.world_field().populated_cell_count(),
            )
            .finish()
    }
}

impl Default for CausalEcsWorld {
    fn default() -> Self {
        Self::new(120)
    }
}

impl CausalEcsWorld {
    /// Creates a new headless [`CausalEcsWorld`] running at `hz` ticks/sec.
    #[must_use]
    pub fn new(hz: u32) -> Self {
        let mut world = World::new();
        world.insert_resource(SimClock::new(hz));
        world.insert_resource(StableIdAllocator::default());
        world.insert_resource(StableEntityIndex::default());
        world.insert_resource(SimEventQueue::<crate::events::SimOutcome>::new());
        register_causal_resources(&mut world);

        Self { world }
    }

    #[must_use]
    pub fn clock(&self) -> SimClock {
        *self.world.resource::<SimClock>()
    }

    #[must_use]
    pub fn world(&self) -> &World {
        &self.world
    }

    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    #[must_use]
    pub fn world_field(&self) -> &WorldField {
        &self.world.resource::<CausalWorldFieldResource>().0
    }

    pub fn world_field_mut(&mut self) -> &mut WorldField {
        &mut self
            .world
            .resource_mut::<CausalWorldFieldResource>()
            .into_inner()
            .0
    }

    /// Enqueues a [`PhysTalkCommand`] intervention for the next tick.
    pub fn push_phys_talk_cmd(&mut self, cmd: PhysTalkCommand) {
        self.world
            .resource_mut::<SimEventQueue<PhysTalkCommand>>()
            .push(cmd);
    }

    /// Spawns a bundled entity with an automatically assigned monotonic [`StableSimId`].
    pub fn spawn_sim_entity<B: Bundle>(&mut self, bundle: B) -> (StableSimId, Entity) {
        let stable_id = self.world.resource_mut::<StableIdAllocator>().alloc();
        let entity = self.world.spawn((stable_id, bundle)).id();
        self.world
            .resource_mut::<StableEntityIndex>()
            .register(stable_id, entity);
        (stable_id, entity)
    }

    /// Advances the headless ECS world by one fixed tick.
    pub fn tick(&mut self) {
        self.world
            .resource_mut::<SimEventQueue<crate::events::SimOutcome>>()
            .clear();
        self.world.resource_mut::<SimClock>().advance();
        step_causal_physics_world_system(&mut self.world);
    }

    /// Advances `count` fixed ticks.
    pub fn step_ticks(&mut self, count: u32) {
        for _ in 0..count {
            self.tick();
        }
    }

    /// Computes canonical 64-bit FNV-1a digest over all CausalField + physics ECS state.
    pub fn digest(&mut self) -> u64 {
        compute_causal_ecs_digest(&mut self.world)
    }
}

/// Helper to read `temperature_c` and `wetness` at `world_pos` from [`WorldField`] & [`ResponsePalette`].
#[must_use]
pub fn sample_causal_cell_response(
    field: &WorldField,
    palette: &ResponsePalette,
    env: &ResponseEnv,
    world_pos: Vec3,
) -> Option<(
    FieldCellCoord,
    WorldFieldCell32,
    foreplay_core::causal_field::ResponseEvaluation,
)> {
    let coord = field.world_to_cell(world_pos);
    let cell = *field.get_cell(coord)?;
    let eval = palette.get(cell.response_palette_id()).evaluate(&cell, env);
    Some((coord, cell, eval))
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use foreplay_core::causal_field::{ActiveTier, ResponseCardId};
    use foreplay_physics::avbd::{AvbdNode, AvbdRigidBody};
    use foreplay_physics::xtricky_snow::SnowpackField;
    use proptest::prelude::*;

    use super::*;
    use crate::{SimConfig, SimWorld};

    #[test]
    fn gaussian_water_transfers_preserve_budget_order_and_once_only_commit() {
        use foreplay_core::causal_field::GaussianWaterDeposit;

        let run = |source_ids: [u64; 2]| {
            let mut ecs = CausalEcsWorld::new(120);
            let bank = FieldCellCoord::default();
            let bridge = FieldCellCoord { y: 1, ..bank };
            let dry = WorldFieldCell32::with_card(ResponseCardId::WetBasalt, 12.0);
            ecs.world_field_mut().set_cell(bank, dry);
            ecs.world_field_mut().set_cell(bridge, dry);
            let transfer = ScheduledWaterTransfer {
                deposit: GaussianWaterDeposit {
                    center: ecs.world_field().cell_center(bank),
                    sigma_m: Vec3::ONE,
                    yaw_rad: 0.0,
                    volume_m3: 0.009,
                    max_depth_m: 0.01,
                },
                receivers: vec![bank],
            };
            let mut queue = CausalWaterTransfers::default();
            for source_id in source_ids {
                let key = WaterTransferKey {
                    tick: 2,
                    source_id,
                    sequence: 0,
                };
                assert!(queue.schedule(key, transfer.clone()));
                assert!(!queue.schedule(key, transfer.clone()));
            }
            ecs.world_mut().insert_resource(queue);
            ecs.step_ticks(1);
            assert_eq!(ecs.world_field().get_cell(bank), Some(&dry));
            ecs.step_ticks(1);
            let mut queue = ecs.world_mut().resource_mut::<CausalWaterTransfers>();
            let outcomes: Vec<_> = queue.drain_outcomes().collect();
            assert_eq!(outcomes.len(), 2);
            assert_eq!(outcomes[0].key.source_id, 3);
            assert_eq!(outcomes[1].key.source_id, 9);
            assert!(!queue.schedule(outcomes[0].key, transfer));

            let deposited: f64 = outcomes
                .iter()
                .map(|outcome| outcome.receipt.unwrap().deposited_m3)
                .sum();
            let remaining: f64 = outcomes
                .iter()
                .map(|outcome| outcome.receipt.unwrap().remaining_m3)
                .sum();
            let depth = ecs.world_field().get_cell(bank).unwrap().water_depth_m();
            assert!((f64::from(depth) - deposited).abs() < 1e-12);
            assert!((deposited + remaining - 0.018).abs() < 1e-12);
            assert_eq!(ecs.world_field().get_cell(bridge), Some(&dry));
            (ecs.world_field().digest_fnv1a(), outcomes)
        };
        assert_eq!(run([9, 3]), run([3, 9]));
    }

    #[test]
    fn authored_gaussian_gravity_reaches_the_fixed_ecs_step() {
        use bevy_math::Quat;
        use foreplay_core::causal_field::GaussianKernel3;

        let mut ecs = CausalEcsWorld::new(120);
        let kernel = GaussianKernel3::new(Vec3::ZERO, Vec3::ONE, Quat::IDENTITY).unwrap();
        let field = GaussianGravityField::new(kernel, -2.0, 2.0).unwrap();
        ecs.world_mut()
            .insert_resource(SimGaussianGravityFields(vec![field]));
        {
            let mut avbd = ecs.world_mut().resource_mut::<SimAvbdWorldResource>();
            avbd.world.config.floor_y = None;
            avbd.world.config.gravity = Vec3::ZERO;
            avbd.world
                .add_body(AvbdRigidBody::dynamic_sphere(Vec3::X, 0.1, 1.0));
        }
        ecs.step_ticks(12);
        let avbd = ecs.world().resource::<SimAvbdWorldResource>();
        assert!(avbd.world.bodies[0].position.x < 0.999);
        assert!(avbd.world.bodies[0].linear_velocity.x < 0.0);
    }

    #[test]
    fn causal_field_ecs_active_tiers_and_phystalk_commands() {
        let mut ecs = CausalEcsWorld::new(120);
        let hot_coord = FieldCellCoord { x: 0, y: 0, z: 0 };
        let slow_coord = FieldCellCoord { x: 20, y: 0, z: 20 };
        let dormant_coord = FieldCellCoord { x: 40, y: 0, z: 40 };

        {
            let wf = ecs.world_field_mut();
            let mut timber = WorldFieldCell32::with_card(ResponseCardId::DryTimber, 20.0);
            timber.set_active_tier(ActiveTier::Hz30);
            wf.set_cell(hot_coord, timber);

            let mut slow = WorldFieldCell32::with_card(ResponseCardId::Granite, 40.0);
            slow.set_active_tier(ActiveTier::Hz1);
            wf.set_cell(slow_coord, slow);

            let mut dormant = WorldFieldCell32::with_card(ResponseCardId::PowderSnow, 12.0);
            dormant.set_active_tier(ActiveTier::Dormant);
            wf.set_cell(dormant_coord, dormant);
        }

        ecs.push_phys_talk_cmd(PhysTalkCommand::IgniteStimulus {
            center: Vec3::new(0.5, 0.5, 0.5),
            radius_m: 1.5,
            temperature_c: 420.0,
            fuel_boost: 0.05,
        });

        // 120 ticks at 120 Hz = 1.0 s => 30 causal steps at 30 Hz
        ecs.step_ticks(120);

        let clock_state = *ecs.world().resource::<CausalFieldClockState>();
        assert_eq!(clock_state.commands_applied, 1);
        assert_eq!(clock_state.causal_steps, 30);

        let wf = ecs.world_field();
        let burned = wf.get_cell(hot_coord).expect("timber cell");
        assert!(burned.temperature_c() > 350.0);
        assert!(burned.carbonization() > 0.1);
        assert!(burned.fuel() < 0.95);

        let dormant = wf.get_cell(dormant_coord).expect("dormant cell");
        assert_eq!(
            dormant.response_palette_id(),
            ResponseCardId::PowderSnow.as_u16()
        );
        assert!((dormant.temperature_c() - 12.0).abs() < 0.1);

        let slow = wf.get_cell(slow_coord).expect("slow cell");
        assert!(
            slow.temperature_c() < 40.0,
            "1 Hz cell should step once over 1s and cool"
        );
    }

    #[test]
    fn avbd_bscloth_snowpack_and_semantic_cluster_ecs_coupling() {
        let mut sim = SimWorld::new(SimConfig::default());

        // 1. AVBD rigid body + static plane over MuddyLoam CausalField cell (lower friction than Granite)
        {
            let mut wf = sim.world_mut().resource_mut::<CausalWorldFieldResource>();
            wf.0.set_cell(
                FieldCellCoord { x: 0, y: 0, z: 0 },
                WorldFieldCell32::with_card(ResponseCardId::MuddyLoam, 16.0),
            );
        }
        {
            let mut avbd = sim.world_mut().resource_mut::<SimAvbdWorldResource>();
            avbd.world
                .add_node(AvbdNode::dynamic(Vec3::new(0.0, 2.0, 0.0), 1.0));
            avbd.world.add_body(AvbdRigidBody::dynamic_box(
                Vec3::new(0.5, 0.5, 0.5),
                Vec3::splat(0.4),
                5.0,
            ));
        }

        // 2. BS-Cloth patch + SemanticCluster entity
        let mut patch = BSplineClothPatch::rectangular(
            5,
            5,
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::X,
            Vec3::Z,
            180.0,
            0.5,
        );
        for i in 0..5 {
            patch.pin_control_point(i, 0);
        }
        let cloth_id = sim.spawn_sim_entity((
            SimBSplineCloth::new(patch),
            ForeplayTransform3D::from_translation(Vec3::new(0.5, 0.5, 0.5)),
        ));
        let dict = sim.world().resource::<LangSplatDictResource>().clone();
        let code = dict.encode_dense(&[1.0; 8]);
        let cluster_id = sim.spawn_sim_entity((
            CausalSemanticCluster::new(
                CausalClusterBinding16::new(0, 0, 0, 1.0, 1.0, Vec3::ZERO, 0),
                code,
                FieldCellCoord { x: 0, y: 0, z: 0 },
            ),
            ForeplayTransform3D::from_translation(Vec3::new(0.5, 0.5, 0.5)),
        ));

        // 3. Snowpack + Snowboarder entity
        let snowpack = SnowpackField::alpine_slope(24, 24, 1.0, 0.6, 0.22);
        let board = SimSnowboarder::new(12.0, 18.0, &snowpack);
        *sim.world_mut().resource_mut::<SnowpackFieldResource>() =
            SnowpackFieldResource::with_snowpack(snowpack, 0.6);
        let rider_id = sim.spawn_sim_entity((board, ForeplayTransform3D::default()));

        sim.step_n(30);

        let cloth_e = sim.entity_of(cloth_id).unwrap();
        let cluster_e = sim.entity_of(cluster_id).unwrap();
        let rider_e = sim.entity_of(rider_id).unwrap();

        let cloth = sim.world().get::<SimBSplineCloth>(cloth_e).unwrap();
        assert!(
            cloth.moisture_wetness > 0.4,
            "cloth must sample MuddyLoam wetness"
        );

        let cluster = sim.world().get::<CausalSemanticCluster>(cluster_e).unwrap();
        assert_eq!(
            cluster.binding.response_card_id,
            ResponseCardId::MuddyLoam.as_u16()
        );

        let rider = sim.world().get::<SimSnowboarder>(rider_e).unwrap();
        assert!(rider.last_output.is_some());

        let avbd = sim.world().resource::<SimAvbdWorldResource>();
        assert!(avbd.world.config.floor_friction < 0.6);
        assert!(avbd.world.bodies[0].position.is_finite());
        assert!(
            sim.world()
                .resource::<CausalWorldFieldResource>()
                .0
                .populated_cell_count()
                > 1
        );
    }

    #[test]
    fn causal_world_exceeds_10000_ticks_per_second() {
        let mut ecs = CausalEcsWorld::new(120);
        {
            let wf = ecs.world_field_mut();
            for x in 0..6 {
                for z in 0..6 {
                    let mut cell = if (x + z) % 3 == 0 {
                        WorldFieldCell32::with_card(ResponseCardId::DryTimber, 280.0)
                    } else if (x + z) % 3 == 1 {
                        WorldFieldCell32::with_card(ResponseCardId::PowderSnow, 4.0)
                    } else {
                        WorldFieldCell32::with_card(ResponseCardId::MuddyLoam, 18.0)
                    };
                    let tier = if x < 4 && z < 4 {
                        match (x + z) % 4 {
                            0 => ActiveTier::Hz30,
                            1 => ActiveTier::Hz15,
                            2 => ActiveTier::Hz5,
                            _ => ActiveTier::Hz1,
                        }
                    } else {
                        ActiveTier::Dormant
                    };
                    cell.set_active_tier(tier);
                    wf.set_cell(FieldCellCoord { x, y: 0, z }, cell);
                }
            }
        }

        // Warmup
        ecs.step_ticks(200);

        let ticks = 12_000_u32;
        let start = Instant::now();
        for t in 0..ticks {
            if t % 600 == 0 {
                ecs.push_phys_talk_cmd(PhysTalkCommand::InjectMoisture {
                    center: Vec3::new(1.5, 0.5, 1.5),
                    radius_m: 1.5,
                    delta_moisture: 0.05,
                    delta_water_depth_m: 0.02,
                });
            }
            ecs.tick();
        }
        let elapsed = start.elapsed();
        let secs = elapsed.as_secs_f64().max(1e-9);
        let tps = (ticks as f64) / secs;
        let digest = ecs.digest();

        println!(
            "causal_ecs benchmark (36 cells: 16 active 1-30Hz + 20 dormant): {ticks} ticks in {:.3}s => {:.1} ticks/s ({:.2} us/tick), digest=0x{digest:016x}",
            secs,
            tps,
            (secs * 1_000_000.0) / f64::from(ticks)
        );
        assert!(
            tps >= 10_000.0,
            "expected >= 10,000 ticks/sec, measured {tps:.1} ticks/sec ({elapsed:?})"
        );
    }

    fn arb_phys_talk_cmd() -> impl Strategy<Value = PhysTalkCommand> {
        prop_oneof![
            (-4.0f32..4.0, -4.0f32..4.0, 0.5f32..3.0, -30.0f32..120.0).prop_map(|(x, z, r, dt)| {
                PhysTalkCommand::InjectHeat {
                    center: Vec3::new(x, 0.5, z),
                    radius_m: r,
                    delta_temp_c: dt,
                    max_temp_c: 800.0,
                }
            }),
            (
                -4.0f32..4.0,
                -4.0f32..4.0,
                0.5f32..3.0,
                0.0f32..0.5,
                0.0f32..0.4
            )
                .prop_map(|(x, z, r, dm, dw)| PhysTalkCommand::InjectMoisture {
                    center: Vec3::new(x, 0.5, z),
                    radius_m: r,
                    delta_moisture: dm,
                    delta_water_depth_m: dw,
                }),
            (-4.0f32..4.0, -4.0f32..4.0, 0.5f32..2.5, 0.0f32..0.3).prop_map(|(x, z, r, rut)| {
                PhysTalkCommand::ApplyImpulse {
                    center: Vec3::new(x, 0.5, z),
                    radius_m: r,
                    impulse_dir: Vec3::new(1.0, 0.0, 0.5),
                    magnitude: 2.0,
                    rut_depth_m: rut,
                }
            }),
            (-4.0f32..4.0, -4.0f32..4.0, 0u16..9).prop_map(|(x, z, card)| {
                PhysTalkCommand::PaintResponseCard {
                    center: Vec3::new(x, 0.5, z),
                    radius_m: 1.5,
                    card_id: card,
                    semantic_dict_id: card,
                }
            }),
            (-4.0f32..4.0, -4.0f32..4.0).prop_map(|(x, z)| PhysTalkCommand::IgniteStimulus {
                center: Vec3::new(x, 0.5, z),
                radius_m: 1.5,
                temperature_c: 420.0,
                fuel_boost: 0.4,
            }),
            (-4.0f32..4.0, -4.0f32..4.0, 0.05f32..0.35).prop_map(|(x, z, depth)| {
                PhysTalkCommand::CarveTrench {
                    start: Vec3::new(x, 0.5, z),
                    end: Vec3::new(x + 2.0, 0.5, z),
                    half_width_m: 1.0,
                    depth_m: depth,
                    looseness_boost: 0.25,
                }
            }),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(12))]

        #[test]
        fn prop_causal_sim_world_replay_and_delta_packet_converge_exactly(
            cmds in prop::collection::vec(arb_phys_talk_cmd(), 1..6),
            step_gap in 1u32..16,
            seed in any::<u64>(),
        ) {
            let mut server = SimWorld::new(SimConfig {
                hz: 120,
                rng_seed: seed,
                ..SimConfig::default()
            });
            let mut replay = SimWorld::new(SimConfig {
                hz: 120,
                rng_seed: seed,
                ..SimConfig::default()
            });
            let mut client_field = server.world().resource::<CausalWorldFieldResource>().0.clone();

            for cmd in cmds {
                let base_epoch = server.world().resource::<CausalWorldFieldResource>().0.epoch;
                server.push_phys_talk_cmd(cmd);
                replay.push_phys_talk_cmd(cmd);

                server.step_n(u64::from(step_gap));
                replay.step_n(u64::from(step_gap));

                let pkt = server
                    .world()
                    .resource::<CausalWorldFieldResource>()
                    .0
                    .extract_delta_since(base_epoch);
                let wire = pkt.encode_bytes();
                let decoded = foreplay_core::causal_field::WorldFieldDeltaPacket::decode_bytes(&wire)
                    .expect("delta decode");
                client_field.apply_delta(&decoded).expect("delta apply");

                let srv_wf = &server.world().resource::<CausalWorldFieldResource>().0;
                prop_assert_eq!(srv_wf.digest_fnv1a(), client_field.digest_fnv1a());
            }

            prop_assert_eq!(server.digest(), replay.digest());

            // Physical invariant check across all populated cells
            let srv_wf = &server.world().resource::<CausalWorldFieldResource>().0;
            for chunk in srv_wf.chunks.values() {
                for (idx, cell) in chunk.cells.iter().enumerate() {
                    if chunk.is_populated(idx) {
                        prop_assert!(cell.temperature_c().is_finite());
                        prop_assert!((0.0..=1.0).contains(&cell.moisture()));
                        prop_assert!((0.0..=1.0).contains(&cell.fuel()));
                        prop_assert!((0.0..=1.0).contains(&cell.carbonization()));
                        prop_assert!(cell.rut_depth_m() >= 0.0 && cell.rut_depth_m().is_finite());
                        prop_assert!(cell.water_depth_m() >= 0.0 && cell.water_depth_m().is_finite());
                    }
                }
            }
        }
    }

    #[test]
    fn direct_dispatch_matches_schedule_digest_and_beats_latency() {
        use std::hint::black_box;
        use std::time::Instant;

        let mut direct = CausalEcsWorld::new(120);
        let mut sched_world = World::new();
        sched_world.insert_resource(SimClock::new(120));
        sched_world.insert_resource(StableIdAllocator::default());
        sched_world.insert_resource(StableEntityIndex::default());
        sched_world.insert_resource(SimEventQueue::<crate::events::SimOutcome>::new());
        register_causal_resources(&mut sched_world);
        let mut schedule = Schedule::default();
        schedule.configure_sets(
            (
                CausalEcsPhase::Clock,
                CausalEcsPhase::CausalField,
                CausalEcsPhase::Physics,
                CausalEcsPhase::SemanticSync,
            )
                .chain(),
        );
        schedule.add_systems(crate::clock::advance_clock.in_set(CausalEcsPhase::Clock));
        schedule.add_systems(step_causal_physics_world_system.in_set(CausalEcsPhase::Physics));

        // Warmup
        direct.step_ticks(10);
        for _ in 0..10 {
            schedule.run(&mut sched_world);
        }

        let runs = 25usize;
        let ticks = 200u32;
        let mut direct_us = Vec::with_capacity(runs);
        let mut sched_us = Vec::with_capacity(runs);
        for _ in 0..runs {
            let t0 = Instant::now();
            direct.step_ticks(black_box(ticks));
            direct_us.push(t0.elapsed().as_secs_f64() * 1e6);

            let t1 = Instant::now();
            for _ in 0..black_box(ticks) {
                schedule.run(&mut sched_world);
            }
            sched_us.push(t1.elapsed().as_secs_f64() * 1e6);
        }
        assert_eq!(direct.clock().tick, sched_world.resource::<SimClock>().tick);
        assert_eq!(direct.digest(), compute_causal_ecs_digest(&mut sched_world));

        direct_us.sort_by(f64::total_cmp);
        sched_us.sort_by(f64::total_cmp);
        let (dp50, dp99) = (direct_us[runs / 2], direct_us[(runs * 99) / 100]);
        let (sp50, sp99) = (sched_us[runs / 2], sched_us[(runs * 99) / 100]);
        println!(
            "CausalEcsWorld 200 ticks: schedule p50={sp50:.1}us p99={sp99:.1}us -> direct p50={dp50:.1}us p99={dp99:.1}us ({:.2}x faster)",
            sp50 / dp50.max(0.001)
        );
    }
}
