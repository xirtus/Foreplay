// SPDX-License-Identifier: MPL-2.0
//! Neptune-backed creek surface, detached waterfall and plunge-pool spray.

use std::{
    collections::BTreeMap,
    f32::consts::{PI, TAU},
    sync::Arc,
};

pub(crate) mod bank_film;
mod cave;

use bevy_math::{Vec2, Vec3};
use cave::{
    CaveBranch, CaveOutlet, CavePressureConfig, CaveRouteId, CaveWater, CaveWaterCheckpoint,
    CaveWaterStep, StackedCaveCheckpoint, StackedCaveRoute, StackedCaveWater,
};
pub(super) use cave::{CavePressureStats, StackedCaveStep};
use foreplay_ir::{IrScene, IrValue};
use foreplay_player::road_neptune::{RoadNeptuneReceipt, transfer_road_outlet_to_neptune};
use foreplay_player::rock_water::{RockWaterEdit, RockWaterMesh, RockWaterObstacles};
use foreplay_terrain::roads::surface_state::{RoadRainStep, RoadSurfaceState, RoadWaterReceipt};
use neptune::{
    FluidLipExtractorConfig, GpuLipSegment, ShallowWaterGrid, extract_lip_segments_cpu,
    swe::GpuFluxCell,
    water::{JerlovWaterOptics, RiverSplineEmitter},
};
use serde::{Deserialize, Serialize};

use super::{Mesh, Vertex, live_cave::LiveCave, river_surface, river_x, road, terrain_height};

const CELL: f32 = 0.28;
const FALL_Z: f32 = -22.0;
const GRAVITY: f32 = 9.81;
pub(super) const SURFACE: u32 = 7;
const FOAM: u32 = 8;
const FALL_BODY: u32 = 9;
const MIN_WET: f32 = 0.024;
pub const LIVE_DT: f32 = 1.0 / 30.0;
const EMITTER_PERIOD: u64 = 5;
const MAX_EDIT_BALANCE_ERROR_M3: f64 = 5e-4;
const FLOW_CHANGE_EPSILON_M2_S: f32 = 1e-5;
const RUNOFF_FLOW_EPSILON_M2_S: f32 = 1e-8;
const ROAD_OUTLET: usize = 0;
pub(super) const PRESSURE_PROPERTY: &str = "rainline_neptune_surcharge_m3";
pub(super) type CavePressureInputs = BTreeMap<CaveRouteId, CavePressureConfig>;
const RAIN_STEP: RoadRainStep = RoadRainStep {
    dt_s: 1.0 / 30.0,
    rain_m_per_s: 0.000_043,
    infiltration_m_per_s: 0.000_004,
    evaporation_m_per_s: 0.0,
};

#[derive(Clone, Debug)]
pub struct Creek {
    grid: ShallowWaterGrid,
    rocks: RockWaterObstacles,
    emitter: RiverSplineEmitter,
    runoff: RoadSurfaceState,
    cave: Option<Underground>,
    cave_pressure: Arc<CavePressureInputs>,
    ditch_bed_applied: bool,
    tick: u64,
}

#[derive(Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CreekCheckpoint {
    pub tick: u64,
    depth: Vec<f32>,
    flux_x: Vec<f32>,
    flux_z: Vec<f32>,
    foam: Vec<f32>,
    runoff: RoadSurfaceState,
    #[serde(default)]
    cave: Option<CaveWaterCheckpoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stacked_cave: Option<StackedCaveCheckpoint>,
}

impl CreekCheckpoint {
    pub fn has_cave(&self) -> bool {
        self.cave.is_some() || self.stacked_cave.is_some()
    }

    pub fn has_stacked_cave(&self) -> bool {
        self.stacked_cave.is_some() && self.cave.is_none()
    }
}

#[derive(Clone, Debug)]
enum Underground {
    Single(CaveWater),
    Stacked(StackedCaveWater),
}

enum CaveTick {
    Single(CaveWaterStep),
    Stacked(StackedCaveStep),
}

pub(super) enum CaveWaterReceipts {
    Single {
        original: CaveWaterStep,
        redirected: CaveWaterStep,
    },
    Stacked {
        original: StackedCaveStep,
        redirected: StackedCaveStep,
        unchanged_layers: usize,
        pressure: CavePressureStats,
    },
}

pub(super) struct CaveWaterEdit {
    pub receipts: CaveWaterReceipts,
    pub changed_surface_faces: usize,
    pub changed_cave_faces: usize,
    pub max_cave_delta_m2_s: f32,
    pub surface_balance_error_m3: f64,
    pub tick: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CreekEdit {
    pub changed_cells: usize,
    pub solid_cells: usize,
    pub submerged_cells: usize,
    pub reopened_cells: usize,
    pub newly_solid_cells: usize,
    pub flow_changed_faces: usize,
    pub max_flow_delta_m2_s: f32,
    pub volume_before_m3: f64,
    pub volume_after_m3: f64,
    pub source_delta_m3: f64,
    pub volume_residual_m3: f64,
    pub tick: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DitchWaterEdit {
    pub old_cell: [u32; 2],
    pub new_cell: [u32; 2],
    pub bed_changed_cells: usize,
    pub max_bed_delta_m: f32,
    pub old_accepted_m3: f64,
    pub new_accepted_m3: f64,
    pub old_depth_delta_m: f32,
    pub new_depth_delta_m: f32,
    pub queued_before_m3: f64,
    pub queued_after_m3: f64,
    pub road_balance_error_m3: f64,
    pub receiver_balance_error_m3: f64,
    pub volume_residual_m3: f64,
    pub flow_changed_faces: usize,
    pub max_flow_delta_m2_s: f32,
    pub tick: u64,
}

struct MeasuredTick {
    transfer: Option<RoadNeptuneReceipt>,
    cave: Option<CaveTick>,
    source_delta_m3: f64,
    road_balance_error_m3: f64,
    receiver_balance_error_m3: f64,
}

impl Creek {
    pub fn build(obstacles: &[Mesh]) -> Result<Self, String> {
        simulate_creek(obstacles)
    }

    pub fn set_cave_pressure(&mut self, pressure: CavePressureInputs) {
        self.cave_pressure = Arc::new(pressure);
    }

    pub fn cave_pressure_stats(&self) -> Option<CavePressureStats> {
        match &self.cave {
            Some(Underground::Stacked(stack)) => Some(stack.pressure_stats()),
            _ => None,
        }
    }

    pub fn render(&self) -> Result<(Mesh, Vec<GpuLipSegment>), String> {
        let (mut surface, lips) = render_creek(&self.grid, self.tick == 0)?;
        if let Some(cave) = &self.cave {
            surface.append(match cave {
                Underground::Single(cave) => cave.render(),
                Underground::Stacked(cave) => cave.render(),
            });
        }
        Ok((surface, lips))
    }

    pub(super) fn bank_film(&self, lips: &[GpuLipSegment]) -> bank_film::BankFilm {
        bank_film::BankFilm::cook(&self.grid, lips)
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn checkpoint(&self) -> CreekCheckpoint {
        CreekCheckpoint {
            tick: self.tick,
            depth: self.grid.water_depth.clone(),
            flux_x: self.grid.flux_x.clone(),
            flux_z: self.grid.flux_z.clone(),
            foam: self.grid.foam.clone(),
            runoff: self.runoff.clone(),
            cave: match &self.cave {
                Some(Underground::Single(cave)) => Some(cave.checkpoint()),
                _ => None,
            },
            stacked_cave: match &self.cave {
                Some(Underground::Stacked(cave)) => Some(cave.checkpoint()),
                _ => None,
            },
        }
    }

    pub fn verify_next_runoff(&self) -> Result<([u32; 2], f64), String> {
        let transfer = self
            .clone()
            .measured_tick()?
            .transfer
            .filter(|receipt| receipt.accepted_m3 > 0.0)
            .ok_or("reopened Neptune receiver accepted no runoff")?;
        Ok((transfer.owned_cell, transfer.accepted_m3))
    }

    pub fn restored(
        &self,
        state: CreekCheckpoint,
        rock_id: u64,
        boulder: &Mesh,
        current_ditch: &road::LiveDitch,
        ditch: &road::LiveDitch,
        cave: &LiveCave,
    ) -> Result<Self, String> {
        let count = self.grid.bed_height.len();
        let valid = |values: &[f32], range: std::ops::RangeInclusive<f32>| {
            values.len() == count && values.iter().all(|value| range.contains(value))
        };
        if state.tick > u64::MAX / 2
            || !valid(&state.depth, 0.0..=1e4)
            || !valid(&state.flux_x, -1e6..=1e6)
            || !valid(&state.flux_z, -1e6..=1e6)
            || !valid(&state.foam, 0.0..=1.0)
        {
            return Err("invalid Rainline Neptune checkpoint grid".into());
        }
        road::validate_runoff(&state.runoff)?;
        let [saved] = state.runoff.outlets() else {
            return Err("Rainline project must have exactly one Causeway outfall".into());
        };
        let [x, _, z] = saved.outlet.receiver_xyz_m;
        if saved.outlet.inlet_xz_m != ditch.outlet().inlet_xz.to_array()
            || Vec2::new(x, z) != ditch.outlet().receiver_xz
            || water_cell(&self.grid, Vec2::new(x, z)).is_none()
        {
            return Err("Rainline project outfall does not match its Causeway ditch".into());
        }
        let mut candidate = self.clone();
        let stamp = stamp_rock(&mut candidate.rocks, &mut candidate.grid, rock_id, boulder)?;
        if stamp.rock_solid_cells + stamp.rock_submerged_cells == 0 {
            return Err("saved Rainline rock has no Neptune footprint".into());
        }
        update_ditch_bed(&mut candidate.grid, Some(current_ditch), ditch)?;
        candidate.grid.water_depth = state.depth;
        candidate.grid.flux_x = state.flux_x;
        candidate.grid.flux_z = state.flux_z;
        candidate.grid.foam = state.foam;
        candidate.runoff = state.runoff;
        candidate.tick = state.tick;
        update_surface_cave_bed(&mut candidate.grid, cave, false)?;
        candidate.cave = Some(match (state.cave, state.stacked_cave, cave.is_scene()) {
            (Some(state), None, false) => Underground::Single(CaveWater::restored(
                cave.route(),
                cave.half_width_m(),
                state,
            )?),
            (None, None, false) => {
                Underground::Single(CaveWater::new(cave.route(), cave.half_width_m())?)
            }
            (None, Some(state), true) => {
                let stack = StackedCaveWater::restored(
                    &stacked_routes(cave, &candidate.grid, &candidate.cave_pressure),
                    state,
                )?;
                if stack.tick() != candidate.tick {
                    return Err("Rainline surface and stacked Neptune clocks differ".into());
                }
                Underground::Stacked(bind_cave_roofs(stack, cave)?)
            }
            _ => return Err("Rainline checkpoint does not match the cave water layout".into()),
        });
        Ok(candidate)
    }

    pub fn volume_m3(&self) -> f64 {
        volume_m3(&self.grid)
    }

    pub fn depth_at(&self, point: Vec2) -> Option<f32> {
        let [x, z] = water_cell(&self.grid, point)?.map(|value| value as usize);
        Some(if self.grid.is_cell_solid(x, z) {
            0.0
        } else {
            self.grid.water_depth[z * self.grid.width + x]
        })
    }

    /// Sample an open, sufficiently deep parcel of the cooked Neptune reach.
    /// Adjacent cells reserve space for a floe without crossing banks or rocks.
    pub(super) fn floe_flow_sample(&self, point: Vec2) -> Option<(f32, f32)> {
        let [x, z] = water_cell(&self.grid, point)?.map(|i| i as usize);
        for offset in [-0.38, 0.0, 0.38] {
            if self.depth_at(point + Vec2::X * offset)? < 0.12 {
                return None;
            }
        }
        let i = z * self.grid.width + x;
        let speed = self.grid.flux_z[i] / self.grid.water_depth[i];
        let stage = sample(&self.grid, point.x, point.y)?.0;
        (stage.is_finite() && speed.is_finite()).then_some((stage + 0.013, speed.clamp(0.19, 1.65)))
    }

    pub fn step(&mut self) -> Option<RoadNeptuneReceipt> {
        // A rejected underground tick must leave both clocks and the surface
        // state untouched so a subsequent project checkpoint can reopen.
        if let Err(error) = self.route_cave() {
            eprintln!("Rainline cave runoff: {error}");
            return None;
        }
        apply_live_sources(&mut self.grid, &self.emitter, self.tick);
        let runoff = match self.route_runoff() {
            Ok((_, transfer)) => transfer,
            Err(error) => {
                eprintln!("Rainline Causeway runoff: {error}");
                None
            }
        };
        self.step_grid();
        runoff
    }

    fn route_cave(&mut self) -> Result<Option<CaveTick>, String> {
        self.cave
            .as_mut()
            .map(|cave| match cave {
                Underground::Single(cave) => {
                    cave.step(&mut self.grid, LIVE_DT).map(CaveTick::Single)
                }
                Underground::Stacked(cave) => {
                    cave.step(&mut self.grid, LIVE_DT).map(CaveTick::Stacked)
                }
            })
            .transpose()
    }

    fn step_grid(&mut self) {
        self.grid.step(LIVE_DT);
        self.tick += 1;
    }

    fn route_runoff(&mut self) -> Result<(RoadWaterReceipt, Option<RoadNeptuneReceipt>), String> {
        let outlet = self.runoff.outlets()[ROAD_OUTLET].outlet;
        let [receiver_x, receiver_y, receiver_z] = outlet.receiver_xyz_m;
        let cell = water_cell(&self.grid, Vec2::new(receiver_x, receiver_z))
            .ok_or("Causeway receiver leaves the Neptune grid")?;
        let [x, z] = cell.map(|value| value as usize);
        let rain = self
            .runoff
            .step_water(RAIN_STEP)
            .map_err(|error| error.to_string())?;
        if self.grid.is_cell_solid(x, z) || self.grid.effective_bed_height(x, z) > receiver_y + 0.05
        {
            return Ok((rain, None));
        }
        let max_depth_m = self.grid.water_depth[z * self.grid.width + x] + 0.025;
        let receipt = transfer_road_outlet_to_neptune(
            &mut self.runoff,
            ROAD_OUTLET,
            &mut self.grid,
            cell,
            max_depth_m,
        )?;
        Ok((rain, Some(receipt)))
    }

    fn measured_tick(&mut self) -> Result<MeasuredTick, String> {
        let stored_before_m3 = self.runoff.stored_water_m3() + self.runoff.queued_outflow_m3();
        let before_sources_m3 = self.volume_m3();
        let cave = self.route_cave()?;
        apply_live_sources(&mut self.grid, &self.emitter, self.tick);
        let before_transfer_m3 = self.volume_m3();
        let (rain, transfer) = self.route_runoff()?;
        let before_solver_m3 = self.volume_m3();
        let accepted_m3 = transfer.map_or(0.0, |receipt| receipt.accepted_m3);
        let road_balance_error_m3 = stored_before_m3 + rain.rainfall_m3
            - rain.infiltrated_m3
            - rain.evaporated_m3
            - rain.stored_m3
            - self.runoff.queued_outflow_m3()
            - accepted_m3;
        let receiver_balance_error_m3 = before_solver_m3 - before_transfer_m3 - accepted_m3;
        if !road_balance_error_m3.is_finite()
            || road_balance_error_m3.abs() > 1e-10
            || !receiver_balance_error_m3.is_finite()
            || receiver_balance_error_m3.abs() > 1e-7
        {
            return Err("Rainline Causeway and Neptune volumes did not reconcile".into());
        }
        self.step_grid();
        Ok(MeasuredTick {
            transfer,
            cave,
            source_delta_m3: before_transfer_m3 - before_sources_m3 + accepted_m3,
            road_balance_error_m3,
            receiver_balance_error_m3,
        })
    }

    pub fn apply_initial_cave(&mut self, cave: &LiveCave) -> Result<(), String> {
        update_surface_cave_bed(&mut self.grid, cave, true)?;
        self.cave = Some(if cave.is_scene() {
            let routes = stacked_routes(cave, &self.grid, &self.cave_pressure);
            if self
                .cave_pressure
                .keys()
                .any(|id| !routes.iter().any(|route| route.id == *id))
            {
                return Err(
                    "pressurized passage is outside the Rainline Neptune route limits".into(),
                );
            }
            Underground::Stacked(bind_cave_roofs(
                StackedCaveWater::new(&routes, self.tick)?,
                cave,
            )?)
        } else {
            Underground::Single(CaveWater::new(cave.route(), cave.half_width_m())?)
        });
        Ok(())
    }

    pub fn prepare_cave_move(&self, cave: &LiveCave) -> Result<(Self, CaveWaterEdit), String> {
        let live = self
            .cave
            .as_ref()
            .ok_or("Rainline cave has no Neptune reach")?;
        let mut candidate = self.clone();
        update_surface_cave_bed(&mut candidate.grid, cave, false)?;
        // Advance both portal routes against the same edited creek bed.
        let mut control = candidate.clone();
        let selected = CaveRouteId {
            source: cave.source_id(),
            passage: cave.passage_index(),
        };
        let routes = stacked_routes(cave, &candidate.grid, &self.cave_pressure);
        candidate.cave = Some(match live {
            Underground::Single(live) => Underground::Single(live.retarget(cave.route())?),
            Underground::Stacked(live) => {
                Underground::Stacked(bind_cave_roofs(live.retarget_routes(&routes)?, cave)?)
            }
        });
        let redirected = candidate.measured_tick()?;
        let original = control.measured_tick()?;
        let volume = validate_edit_volume(
            &candidate.grid,
            self.volume_m3(),
            redirected.source_delta_m3,
        )?;
        let (changed_surface_faces, _) =
            compare_flow(&candidate.grid, &control.grid, RUNOFF_FLOW_EPSILON_M2_S)?;
        let (Some(edited_flow), Some(control_flow), Some(original_tick), Some(redirected_tick)) = (
            &candidate.cave,
            &control.cave,
            original.cave,
            redirected.cave,
        ) else {
            return Err("cave edit did not stage both hydraulic candidates".into());
        };
        let ((changed_cave_faces, max_cave_delta_m2_s), receipts) =
            match (edited_flow, control_flow, original_tick, redirected_tick) {
                (
                    Underground::Single(new),
                    Underground::Single(old),
                    CaveTick::Single(original),
                    CaveTick::Single(redirected),
                ) => (
                    new.compare_flux(old, RUNOFF_FLOW_EPSILON_M2_S)?,
                    CaveWaterReceipts::Single {
                        original,
                        redirected,
                    },
                ),
                (
                    Underground::Stacked(new),
                    Underground::Stacked(old),
                    CaveTick::Stacked(original),
                    CaveTick::Stacked(redirected),
                ) => {
                    let change = if routes.iter().any(|route| route.id == selected) {
                        new.compare_flux(old, selected, RUNOFF_FLOW_EPSILON_M2_S)?
                    } else {
                        (0, 0.0)
                    };
                    let unchanged_layers = routes
                        .iter()
                        .filter(|route| route.id != selected && new.same_layer_state(old, route.id))
                        .count();
                    (
                        change,
                        CaveWaterReceipts::Stacked {
                            original,
                            redirected,
                            unchanged_layers,
                            pressure: new.pressure_stats(),
                        },
                    )
                }
                _ => return Err("cave edit changed the accepted hydraulic layout".into()),
            };
        let receipt = CaveWaterEdit {
            receipts,
            changed_surface_faces,
            changed_cave_faces,
            max_cave_delta_m2_s,
            surface_balance_error_m3: volume,
            tick: candidate.tick,
        };
        Ok((candidate, receipt))
    }

    pub fn apply_initial_ditch(&mut self, ditch: &road::LiveDitch) -> Result<(), String> {
        let outlet = ditch.outlet();
        let original = self.runoff.outlets()[ROAD_OUTLET].outlet;
        let [x, _, z] = original.receiver_xyz_m;
        if outlet.inlet_xz.to_array() != original.inlet_xz_m
            || outlet.receiver_xz != Vec2::new(x, z)
        {
            return Err("initial Causeway ditch does not match the Neptune runoff outlet".into());
        }
        if !self.ditch_bed_applied {
            update_ditch_bed(&mut self.grid, None, ditch)?;
            self.ditch_bed_applied = true;
        }
        Ok(())
    }

    pub fn prepare_ditch_move(
        &self,
        old: &road::LiveDitch,
        ditch: &road::LiveDitch,
    ) -> Result<(Self, DitchWaterEdit), String> {
        if !self.ditch_bed_applied {
            return Err("initial Causeway ditch bed has not been installed".into());
        }
        let outlet = ditch.outlet();
        if outlet.inlet_xz.to_array() != self.runoff.outlets()[ROAD_OUTLET].outlet.inlet_xz_m {
            return Err("moved Causeway ditch changed its runoff inlet".into());
        }
        let cell = water_cell(&self.grid, outlet.receiver_xz)
            .ok_or("moved Causeway ditch leaves the Neptune grid")?;
        let [old_x, _, old_z] = self.runoff.outlets()[ROAD_OUTLET].outlet.receiver_xyz_m;
        if old.outlet().receiver_xz != Vec2::new(old_x, old_z) {
            return Err("stale Causeway ditch bed revision".into());
        }
        let old_cell = water_cell(&self.grid, Vec2::new(old_x, old_z))
            .ok_or("prior Causeway ditch leaves the Neptune grid")?;
        let [x, z] = cell.map(|value| value as usize);
        let queued_before_m3 = self.runoff.queued_outflow_m3();
        let mut candidate = self.clone();
        let (bed_changed_cells, max_bed_delta_m) =
            update_ditch_bed(&mut candidate.grid, Some(old), ditch)?;
        // Compare the two outlet choices with the same edited bed, runoff state and clock.
        let mut control = candidate.clone();
        let receiver_y = candidate.grid.surface_elevation(x, z);
        candidate
            .runoff
            .retarget_outlet_receiver(
                ROAD_OUTLET,
                [outlet.receiver_xz.x, receiver_y, outlet.receiver_xz.y],
            )
            .map_err(|error| error.to_string())?;

        let edited = candidate.measured_tick()?;
        let new = edited
            .transfer
            .ok_or("moved Causeway ditch receiver is obstructed")?;
        let old = control.measured_tick()?.transfer;
        let volume_residual_m3 =
            validate_edit_volume(&candidate.grid, self.volume_m3(), edited.source_delta_m3)?;
        let (flow_changed_faces, max_flow_delta_m2_s) =
            compare_flow(&candidate.grid, &control.grid, RUNOFF_FLOW_EPSILON_M2_S)?;
        let receipt = DitchWaterEdit {
            old_cell,
            new_cell: new.owned_cell,
            bed_changed_cells,
            max_bed_delta_m,
            old_accepted_m3: old.map_or(0.0, |receipt| receipt.accepted_m3),
            new_accepted_m3: new.accepted_m3,
            old_depth_delta_m: old
                .map_or(0.0, |receipt| receipt.depth_m - receipt.previous_depth_m),
            new_depth_delta_m: new.depth_m - new.previous_depth_m,
            queued_before_m3,
            queued_after_m3: new.remaining_m3,
            road_balance_error_m3: edited.road_balance_error_m3,
            receiver_balance_error_m3: edited.receiver_balance_error_m3,
            volume_residual_m3,
            flow_changed_faces,
            max_flow_delta_m2_s,
            tick: candidate.tick,
        };
        Ok((candidate, receipt))
    }

    /// Prepare the next tick without mutating the currently published reach.
    /// Compare against a no-edit tick from the same checkpoint to isolate the rock's effect.
    pub fn prepare_rock_move(&self, id: u64, moved: &Mesh) -> Result<(Self, CreekEdit), String> {
        let mut candidate = self.clone();
        let edit = stamp_rock(&mut candidate.rocks, &mut candidate.grid, id, moved)?;
        if edit.rock_solid_cells + edit.rock_submerged_cells == 0 {
            return Err("moved Rainline rock has no footprint on the Neptune reach".into());
        }
        let mut reopened_cells = 0;
        let mut newly_solid_cells = 0;
        for z in 0..self.grid.height {
            for x in 0..self.grid.width {
                let before = self.grid.is_cell_solid(x, z);
                let after = candidate.grid.is_cell_solid(x, z);
                reopened_cells += usize::from(before && !after);
                newly_solid_cells += usize::from(!before && after);
            }
        }

        let volume_before_m3 = self.volume_m3();
        let source_delta_m3 = candidate.measured_tick()?.source_delta_m3;
        let volume_after_m3 = candidate.volume_m3();
        let volume_residual_m3 =
            validate_edit_volume(&candidate.grid, volume_before_m3, source_delta_m3)?;
        let mut control = self.clone();
        control.measured_tick()?;
        let (flow_changed_faces, max_flow_delta_m2_s) =
            compare_flow(&candidate.grid, &control.grid, FLOW_CHANGE_EPSILON_M2_S)?;

        let receipt = CreekEdit {
            changed_cells: edit.changed_cells,
            solid_cells: edit.rock_solid_cells,
            submerged_cells: edit.rock_submerged_cells,
            reopened_cells,
            newly_solid_cells,
            flow_changed_faces,
            max_flow_delta_m2_s,
            volume_before_m3,
            volume_after_m3,
            source_delta_m3,
            volume_residual_m3,
            tick: candidate.tick,
        };
        Ok((candidate, receipt))
    }
}

pub(super) fn authored_pressure(
    scene: &IrScene,
    cave: &LiveCave,
) -> Result<CavePressureInputs, String> {
    let mut inputs = CavePressureInputs::new();
    for node in scene.nodes.values() {
        let Some(value) = node.properties.get(PRESSURE_PROPERTY) else {
            continue;
        };
        let IrValue::Map(config) = value else {
            return Err(format!(
                "{} must map passage indices to surcharge in cubic metres",
                PRESSURE_PROPERTY
            ));
        };
        for (index, value) in config {
            let passage = index
                .parse::<usize>()
                .map_err(|_| "Neptune pressure passage index is invalid")?;
            let Some(route) = cave
                .passages()
                .iter()
                .find(|p| p.source == node.id && p.index == passage)
            else {
                return Err("Neptune pressure references an unbound RockForge passage".into());
            };
            let IrValue::F64(initial_surcharge_m3) = value else {
                return Err("Neptune surcharge must be a floating-point volume".into());
            };
            if !(0.0..=64.0).contains(initial_surcharge_m3) {
                return Err("Neptune surcharge must be between 0 and 64 m³".into());
            }
            if inputs
                .insert(
                    CaveRouteId {
                        source: node.id,
                        passage,
                    },
                    CavePressureConfig {
                        headroom_m: route.headroom_m,
                        initial_surcharge_m3: *initial_surcharge_m3,
                    },
                )
                .is_some()
            {
                return Err("duplicate Neptune pressure passage index".into());
            }
        }
    }
    Ok(inputs)
}

fn bind_cave_roofs(
    mut stack: StackedCaveWater,
    cave: &LiveCave,
) -> Result<StackedCaveWater, String> {
    stack.sample_roofs(|_, floor| cave.ceiling_above(floor + Vec3::Y * 0.08))?;
    Ok(stack)
}

fn stacked_routes(
    cave: &LiveCave,
    grid: &ShallowWaterGrid,
    pressure: &CavePressureInputs,
) -> Vec<StackedCaveRoute> {
    if !cave.is_scene() {
        return Vec::new();
    }
    let mut routes: Vec<_> = cave
        .passages()
        .iter()
        .filter_map(|passage| {
            let id = CaveRouteId {
                source: passage.source,
                passage: passage.index,
            };
            let pressure_config = pressure.get(&id).copied();
            let mut points = passage.route.clone();
            let selected = cave.selected_endpoint();
            if selected.source == passage.source
                && selected.passage == passage.index
                && selected.endpoint == super::live_cave::CaveEndpoint::Start
            {
                points.reverse();
            }
            // Gravity-fed routes follow grade. A filled conduit retains its
            // authored inlet and outlet even when the net grade rises.
            if pressure_config.is_none() && points[0].y < points[points.len() - 1].y {
                points.reverse();
            }
            let end = *points.last()?;
            if (pressure_config.is_none() && points[0].y <= end.y + 0.05)
                || passage.headroom_m < 0.5
                || !StackedCaveWater::eligible(&points, passage.half_width_m)
            {
                return None;
            }
            let outlet_xz = Vec2::new(end.x, end.z);
            let surface_open = cave
                .top_support(outlet_xz)
                .is_some_and(|support| support.position.y <= end.y + 0.35);
            let outlet = if surface_open && water_cell(grid, outlet_xz).is_some() {
                CaveOutlet::Surface(outlet_xz)
            } else {
                CaveOutlet::Closed
            };
            Some(StackedCaveRoute {
                id,
                points,
                half_width_m: passage.half_width_m,
                outlet,
                catchment_area_m2: 64.0,
                initial_depth_m: 0.13,
                pressure: pressure_config,
            })
        })
        .collect();
    let inlets: Vec<_> = routes
        .iter()
        .map(|route| (route.id, route.points[0], 2.0 * route.half_width_m))
        .collect();
    for route in &mut routes {
        let end = route.points[route.points.len() - 1];
        // A shared world-space endpoint is an authored junction. Stacked
        // passages that overlap only in XZ retain independent water.
        let attached: Vec<_> = inlets
            .iter()
            .filter(|(id, inlet, _)| *id != route.id && inlet.distance_squared(end) < 1e-8)
            .map(|(id, _, opening_m)| CaveBranch {
                inlet: *id,
                opening_m: *opening_m,
            })
            .collect();
        route.outlet = match attached.as_slice() {
            [] => continue,
            [branch] => CaveOutlet::CaveInlet(branch.inlet),
            _ => CaveOutlet::CaveSplit(attached),
        };
    }
    routes
}

fn update_surface_cave_bed(
    grid: &mut ShallowWaterGrid,
    cave: &LiveCave,
    migrate_uncarved_water: bool,
) -> Result<(), String> {
    for z in 0..grid.height {
        for x in 0..grid.width {
            let point = grid.cell_world_center(x, z);
            if !cave.contains_point(point) {
                continue;
            }
            let bed = cave
                .top_support(point)
                .ok_or("cave patch leaves a hole in the surface bed")?
                .position
                .y;
            let i = z * grid.width + x;
            if migrate_uncarved_water {
                let uncooked_bed = terrain_height(point.x, point.y);
                grid.water_depth[i] = (grid.water_depth[i] + uncooked_bed - bed).max(0.0);
                if grid.water_depth[i] == 0.0 {
                    grid.flux_x[i] = 0.0;
                    grid.flux_z[i] = 0.0;
                    grid.foam[i] = 0.0;
                }
            }
            grid.bed_height[i] = bed;
        }
    }
    Ok(())
}

fn update_ditch_bed(
    grid: &mut ShallowWaterGrid,
    old: Option<&road::LiveDitch>,
    moved: &road::LiveDitch,
) -> Result<(usize, f32), String> {
    let [mut low, mut high] = moved.influence_bounds();
    if let Some(old) = old {
        let [old_low, old_high] = old.influence_bounds();
        low = low.min(old_low);
        high = high.max(old_high);
    }
    let max_cell = Vec2::new((grid.width - 1) as f32, (grid.height - 1) as f32);
    let cell_coord = |point: Vec2| (point - grid.origin_xz) / grid.cell_size - 0.5;
    let low = cell_coord(low).ceil().max(Vec2::ZERO);
    let high = cell_coord(high).floor().min(max_cell);
    if !low.cmple(high).all() {
        return Err("Causeway ditch bed has no footprint on the Neptune reach".into());
    }

    let mut patch = Vec::new();
    let mut max_delta_m = 0.0_f32;
    for z in low.y as usize..=high.y as usize {
        for x in low.x as usize..=high.x as usize {
            let center = grid.cell_world_center(x, z);
            let new_cut = moved.cut_depth_m(center);
            let index = z * grid.width + x;
            let before = grid.bed_height[index];
            let after = terrain_height(center.x, center.y) - new_cut;
            if !after.is_finite() {
                return Err("Causeway ditch produced a non-finite Neptune bed".into());
            }
            if after != before {
                max_delta_m = max_delta_m.max((after - before).abs());
                patch.push((index, after));
            }
        }
    }
    // Keep water columns and face fluxes intact. Raising or lowering their bases
    // changes head without creating water; the next SWE step redistributes it.
    let changed_cells = patch.len();
    for (index, height) in patch {
        grid.bed_height[index] = height;
    }
    Ok((changed_cells, max_delta_m))
}

fn water_cell(grid: &ShallowWaterGrid, point: Vec2) -> Option<[u32; 2]> {
    let cell = ((point - grid.origin_xz) / grid.cell_size).floor();
    ((0.0..grid.width as f32).contains(&cell.x) && (0.0..grid.height as f32).contains(&cell.y))
        .then(|| [cell.x as u32, cell.y as u32])
}

#[cfg(test)]
mod live_ditch_tests {
    use super::*;

    #[test]
    fn ditch_bed_patch_matches_fresh_cook_and_preserves_water_before_flux_step() {
        let original = road::LiveDitch::build().unwrap();
        let moved = original
            .edited_to(road::LiveDitch::original_xz() + road::LiveDitch::EDIT_OFFSET_XZ)
            .unwrap();
        let mut base = ShallowWaterGrid::new(72, 479, CELL, Vec2::new(-10.08, -67.0), 0.4);
        for z in 0..base.height {
            for x in 0..base.width {
                let center = base.cell_world_center(x, z);
                base.set_bed_height(x, z, terrain_height(center.x, center.y));
            }
        }
        base.flux_z.fill(0.12);
        let mut edited = base.clone();
        update_ditch_bed(&mut edited, None, &original).unwrap();
        let original_bed = edited.bed_height.clone();
        let (cells, max_delta) = update_ditch_bed(&mut edited, Some(&original), &moved).unwrap();
        assert!(cells > 0 && max_delta > 0.0);

        let mut fresh = base.clone();
        update_ditch_bed(&mut fresh, None, &moved).unwrap();
        assert_eq!(edited.bed_height, fresh.bed_height);
        update_ditch_bed(&mut edited, Some(&moved), &original).unwrap();
        assert_eq!(edited.bed_height, original_bed);
        assert_eq!(edited.water_depth, base.water_depth);
        assert_eq!(edited.flux_x, base.flux_x);
        assert_eq!(edited.flux_z, base.flux_z);
    }
}

fn validate_edit_volume(
    grid: &ShallowWaterGrid,
    before_m3: f64,
    source_delta_m3: f64,
) -> Result<f64, String> {
    let residual_m3 = volume_m3(grid) - before_m3 - source_delta_m3;
    if !residual_m3.is_finite()
        || residual_m3.abs() > MAX_EDIT_BALANCE_ERROR_M3
        || grid
            .water_depth
            .iter()
            .any(|depth| *depth < 0.0 || !depth.is_finite())
    {
        return Err(format!(
            "Rainline edit failed Neptune volume accounting ({residual_m3:+.9} m³)"
        ));
    }
    Ok(residual_m3)
}

fn compare_flow(
    grid: &ShallowWaterGrid,
    control: &ShallowWaterGrid,
    epsilon_m2_s: f32,
) -> Result<(usize, f32), String> {
    let mut changed_faces = 0;
    let mut max_delta_m2_s = 0.0_f32;
    for (after, before) in grid
        .flux_x
        .iter()
        .chain(&grid.flux_z)
        .zip(control.flux_x.iter().chain(&control.flux_z))
    {
        let change = (after - before).abs();
        if !change.is_finite() {
            return Err("Rainline edit produced non-finite Neptune flux".into());
        }
        changed_faces += usize::from(change > epsilon_m2_s);
        max_delta_m2_s = max_delta_m2_s.max(change);
    }
    Ok((changed_faces, max_delta_m2_s))
}

fn apply_live_sources(grid: &mut ShallowWaterGrid, emitter: &RiverSplineEmitter, tick: u64) {
    if (tick + 1).is_multiple_of(EMITTER_PERIOD) {
        emitter.apply(grid, LIVE_DT * EMITTER_PERIOD as f32);
    }
}

fn volume_m3(grid: &ShallowWaterGrid) -> f64 {
    grid.water_depth
        .iter()
        .map(|&depth| f64::from(depth))
        .sum::<f64>()
        * f64::from(grid.cell_size).powi(2)
}

fn stamp_rock(
    raster: &mut RockWaterObstacles,
    grid: &mut ShallowWaterGrid,
    id: u64,
    obstacle: &Mesh,
) -> Result<RockWaterEdit, String> {
    let positions: Vec<_> = obstacle
        .vertices
        .iter()
        .map(|vertex| vertex.position.into())
        .collect();
    raster.upsert(
        grid,
        RockWaterMesh {
            id,
            positions: &positions,
            indices: &obstacle.indices,
        },
        |center| river_surface(center.y),
    )
}

fn render_creek(
    grid: &ShallowWaterGrid,
    report_startup: bool,
) -> Result<(Mesh, Vec<GpuLipSegment>), String> {
    let mut lips = detected_lips(grid);
    let detected = lips.len();
    if lips.is_empty() {
        lips = authored_lips(grid);
    }
    if lips.is_empty() {
        return Err("Rainline creek has no connected waterfall lip".to_owned());
    }
    let impacts: Vec<_> = lips.iter().map(impact).collect();
    let mut mesh = creek_surface(grid, &impacts);
    let apron_samples = mesh
        .vertices
        .iter()
        .filter(|v| v.surface == SURFACE && v.uv[1] > 0.10)
        .count();
    let body_triangles = place_fall_body(&mut mesh, grid, &lips, &impacts);
    if body_triangles == 0 || apron_samples == 0 {
        return Err("Rainline cascade has no connected water beneath its spray".to_owned());
    }
    place_foam(&mut mesh, grid, &impacts);
    place_obstacle_foam(&mut mesh, grid);
    if report_startup {
        println!(
            "Rainline Neptune creek: {}×{} cells, {} detected lips, {} impact points, {body_triangles} cascade body triangles, {apron_samples} wetted apron samples, {:.1} m³",
            grid.width,
            grid.height,
            detected,
            impacts.len(),
            grid.total_volume()
        );
    }
    Ok((mesh, lips))
}

fn simulate_creek(obstacles: &[Mesh]) -> Result<Creek, String> {
    let mut grid = ShallowWaterGrid::new(72, 479, CELL, Vec2::new(-10.08, -67.0), 0.0);
    grid.flux_damping = 0.45;
    grid.shoreline_foam_depth = 0.26;
    grid.foam_decay = 0.8;
    let mut centerline = Vec::new();
    for z in (-67..=65).step_by(6) {
        let z = z as f32;
        centerline.push(Vec3::new(river_x(z), river_surface(z), z));
    }
    let mut emitter = RiverSplineEmitter::new(centerline, 8.4, 1.4);
    emitter.target_depth = 0.69;
    emitter.inflow_rate = 0.7;
    emitter.outflow_sink_rate = 0.28;
    for z in 0..grid.height {
        for x in 0..grid.width {
            let point = grid.cell_world_center(x, z);
            let y = terrain_height(point.x, point.y);
            let i = z * grid.width + x;
            grid.bed_height[i] = y;
            let channel_offset = (point.x - river_x(point.y)).abs();
            if channel_offset < 5.8 {
                let depth = (river_surface(point.y) - y).clamp(0.0, 3.0);
                grid.water_depth[i] = depth;
                grid.flux_z[i] = depth * (1.05 + 0.33 * (point.y * 0.11).sin());
                grid.flux_x[i] = grid.flux_z[i] * river_tangent(point.y).x;
            }
        }
    }
    let mut rocks = RockWaterObstacles::new(&grid)?;
    for (id, obstacle) in obstacles.iter().enumerate() {
        let edit = stamp_rock(&mut rocks, &mut grid, id as u64, obstacle)?;
        if edit.changed_cells == 0 {
            return Err(format!(
                "Rainline rock {id} was unresolved by the Neptune grid"
            ));
        }
    }

    let dt = 1.0 / 90.0;
    for step in 0..30 {
        if step % 5 == 0 {
            emitter.apply(&mut grid, dt * 5.0);
        }
        grid.step(dt);
    }
    let volume = grid.total_volume();
    let sections_are_wet = (-61..=60)
        .filter(|z| (*z as f32 - FALL_Z).abs() > 2.0)
        .all(|z| {
            let z = z as f32;
            let x = river_x(z);
            sample(&grid, x, z)
                .is_some_and(|(surface, _, _)| surface - terrain_height(x, z) > MIN_WET)
        });
    if !volume.is_finite() || !sections_are_wet {
        return Err("Rainline Neptune grid did not retain a continuous creek".to_owned());
    }

    // Reconcile the authored outfall with the grid that will supply the
    // visible creek. Use f64 aggregation to resolve the small rain pulse
    // against the roughly thousand cubic metres already in the channel.
    let before = volume_m3(&grid);
    let (runoff, receipt) = road::apply_runoff(&mut grid)?;
    let after = volume_m3(&grid);
    let [x, z] = receipt.owned_cell.map(|coordinate| coordinate as usize);
    if !after.is_finite()
        || receipt.previous_depth_m < MIN_WET
        || receipt.accepted_m3 <= 0.0
        || x >= grid.width
        || z >= grid.height
        || grid.water_depth[z * grid.width + x] != receipt.depth_m
        || (after - before - receipt.accepted_m3).abs() > 1.0e-7
    {
        return Err("Rainline road runoff did not reconcile with its live Neptune receiver".into());
    }
    println!(
        "Rainline live Neptune receiver [{x},{z}]: {before:.9} → {after:.9} m³ (delta {:+.9} m³)",
        after - before
    );
    Ok(Creek {
        grid,
        rocks,
        emitter,
        runoff,
        cave: None,
        cave_pressure: Arc::new(CavePressureInputs::new()),
        ditch_bed_applied: false,
        tick: 0,
    })
}

fn river_tangent(z: f32) -> Vec3 {
    Vec3::new(river_x(z + 0.35) - river_x(z - 0.35), 0.0, 0.7).normalize()
}

fn sample(grid: &ShallowWaterGrid, x: f32, z: f32) -> Option<(f32, Vec3, f32)> {
    // Neptune's CPU sample grid is based at the stored-cell origin, while
    // authored terrain is sampled at cell centers.
    grid.sample_world(x - 0.5 * CELL, z - 0.5 * CELL)
}

fn creek_surface(grid: &ShallowWaterGrid, impacts: &[Vec3]) -> Mesh {
    let mut mesh = Mesh::default();
    let optics = JerlovWaterOptics::from_turbidity(0.25);
    // Neptune closes whole cells at the wetted obstacle boundary. Extend the
    // rendered surface to the actual mesh silhouette so that the coarser
    // fluid boundary does not cut a visible moat around convex stones.
    let mut display_depth = grid.water_depth.clone();
    let mut display_stage: Vec<_> = (0..grid.height)
        .flat_map(|z| (0..grid.width).map(move |x| grid.surface_elevation(x, z)))
        .collect();
    for z in 0..grid.height {
        for x in 0..grid.width {
            if !grid.is_cell_solid(x, z) {
                continue;
            }
            let mut stage = 0.0;
            let mut weight = 0.0;
            for nz in z.saturating_sub(3)..=(z + 3).min(grid.height - 1) {
                for nx in x.saturating_sub(3)..=(x + 3).min(grid.width - 1) {
                    let i = nz * grid.width + nx;
                    if !grid.is_cell_solid(nx, nz) && grid.water_depth[i] >= MIN_WET {
                        let distance = (x.abs_diff(nx) + z.abs_diff(nz)) as f32;
                        let w = 1.0 / (1.0 + distance);
                        stage += display_stage[i] * w;
                        weight += w;
                    }
                }
            }
            let i = z * grid.width + x;
            let nearby_stage = if weight > 0.0 {
                stage / weight
            } else {
                river_surface(grid.cell_world_center(x, z).y)
            };
            display_stage[i] = nearby_stage;
            display_depth[i] = (display_stage[i] - grid.bed_height[i]).max(0.0);
        }
    }
    let mut blend = vec![0.0_f32; display_stage.len()];
    if let Some(raster) = &grid.obstacle_mask {
        let continuous = display_stage.clone();
        let occupied: Vec<_> = raster
            .obstacle_height
            .iter()
            .enumerate()
            .filter_map(|(i, height)| {
                height
                    .is_finite()
                    .then_some((i % grid.width, i / grid.width))
            })
            .collect();
        for (x, z) in occupied {
            for nz in z.saturating_sub(3)..=(z + 3).min(grid.height - 1) {
                for nx in x.saturating_sub(3)..=(x + 3).min(grid.width - 1) {
                    let distance = x.abs_diff(nx).max(z.abs_diff(nz)) as f32;
                    let weight = 0.86 * (1.0 - distance / 3.5).max(0.0);
                    let i = nz * grid.width + nx;
                    blend[i] = blend[i].max(weight);
                }
            }
        }
        for (i, weight) in blend.iter().copied().enumerate() {
            if weight == 0.0 || display_depth[i] < MIN_WET {
                continue;
            }
            let [x, z] = [i % grid.width, i / grid.width];
            let mut sum = 0.0;
            let mut count = 0.0;
            for nz in z.saturating_sub(2)..=(z + 2).min(grid.height - 1) {
                for nx in x.saturating_sub(2)..=(x + 2).min(grid.width - 1) {
                    let neighbor = nz * grid.width + nx;
                    if display_depth[neighbor] >= MIN_WET {
                        sum += continuous[neighbor];
                        count += 1.0;
                    }
                }
            }
            let smoothed = continuous[i] * (1.0 - weight) + sum / count * weight;
            // Contact geometry occludes the optical extension at the rock triangle.
            // Clamping to the rasterized crest introduces a visible bowl at each rock.
            display_stage[i] = smoothed;
        }
    }
    for z in 0..grid.height {
        for x in 0..grid.width {
            let i = z * grid.width + x;
            let point = grid.cell_world_center(x, z);
            let depth = display_depth[i];
            let left = x.saturating_sub(1);
            let right = (x + 1).min(grid.width - 1);
            let back = z.saturating_sub(1);
            let front = (z + 1).min(grid.height - 1);
            let mut normal = if blend[i] > 0.0 {
                Vec3::new(
                    display_stage[z * grid.width + left] - display_stage[z * grid.width + right],
                    2.0 * CELL,
                    display_stage[back * grid.width + x] - display_stage[front * grid.width + x],
                )
                .normalize_or(Vec3::Y)
            } else {
                sample(grid, point.x, point.y).map_or(Vec3::Y, |s| s.1)
            };
            normal = Vec3::new(normal.x * 0.35, normal.y.max(0.38), normal.z * 0.35)
                .normalize_or(Vec3::Y);
            let color = Vec3::new(0.117, 0.136, 0.092) * optics.transmittance(depth * 4.0)
                + Vec3::new(0.009, 0.042, 0.035) * (1.0 - (-2.2 * depth).exp());
            let aeration = pool_aeration(point, depth, impacts);
            mesh.vertices.push(
                Vertex::new(
                    Vec3::new(point.x, display_stage[i] + 0.013, point.y),
                    normal,
                    color.to_array(),
                    SURFACE,
                )
                .with_uv(depth, aeration),
            );
        }
    }

    for z in 0..grid.height - 1 {
        for x in 0..grid.width - 1 {
            let a = z * grid.width + x;
            let b = a + 1;
            let c = a + grid.width;
            let d = c + 1;
            let downstream = grid.cell_world_center(x, z + 1).y;
            let steep = (grid.bed_height[a] - grid.bed_height[c])
                .max(grid.bed_height[b] - grid.bed_height[d])
                > 0.24;
            if (FALL_Z - 1.0..FALL_Z + 1.4).contains(&downstream) && steep {
                continue;
            }
            wet_triangle(&mut mesh, &display_depth, [a, c, b]);
            wet_triangle(&mut mesh, &display_depth, [b, c, d]);
        }
    }
    mesh
}

/// Clip the waterline to minimum column depth rather than exposing square
/// stair steps along shallow gravel bars.
fn wet_triangle(mesh: &mut Mesh, display_depth: &[f32], ids: [usize; 3]) {
    let depth = ids.map(|i| display_depth[i]);
    let wet = depth.map(|value| value >= MIN_WET);
    if wet.iter().all(|is_wet| *is_wet) {
        mesh.indices.extend(ids.map(|id| id as u32));
        return;
    }
    if !wet.iter().any(|is_wet| *is_wet) {
        return;
    }
    let mut polygon = [0_u32; 4];
    let mut count = 0;
    for edge in 0..3 {
        let next = (edge + 1) % 3;
        let a = ids[edge];
        let b = ids[next];
        if wet[edge] {
            polygon[count] = a as u32;
            count += 1;
        }
        if wet[edge] != wet[next] {
            let alpha = (MIN_WET - depth[edge]) / (depth[next] - depth[edge]);
            let start = &mesh.vertices[a];
            let end = &mesh.vertices[b];
            let pos = Vec3::from_array(start.position).lerp(Vec3::from_array(end.position), alpha);
            let normal = Vec3::from_array(start.normal)
                .lerp(Vec3::from_array(end.normal), alpha)
                .normalize_or(Vec3::Y);
            let color = Vec3::from_array(start.color).lerp(Vec3::from_array(end.color), alpha);
            let aeration = start.uv[1] + (end.uv[1] - start.uv[1]) * alpha;
            polygon[count] = mesh.vertices.len() as u32;
            count += 1;
            mesh.vertices.push(
                Vertex::new(pos, normal, color.to_array(), SURFACE).with_uv(MIN_WET, aeration),
            );
        }
    }
    for i in 1..count - 1 {
        mesh.indices
            .extend([polygon[0], polygon[i], polygon[i + 1]]);
    }
}

fn detected_lips(grid: &ShallowWaterGrid) -> Vec<GpuLipSegment> {
    let cells: Vec<_> = grid
        .water_depth
        .iter()
        .enumerate()
        .map(|(i, &depth)| GpuFluxCell {
            terrain_height: grid.bed_height[i],
            water_depth: depth,
            vel_x: grid.flux_x[i] / depth.max(0.05),
            vel_z: grid.flux_z[i] / depth.max(0.05),
            foam_density: grid.foam[i],
            ..GpuFluxCell::default()
        })
        .collect();
    let config = FluidLipExtractorConfig {
        grid_w: grid.width as u32,
        grid_h: grid.height as u32,
        domain_origin_xz: grid.origin_xz.to_array(),
        cell_size_m: CELL,
        water_level_y: river_surface(FALL_Z + 3.0),
        min_depth_m: 0.14,
        min_drop_m: 0.65,
        min_slope_tan: 0.60,
        max_segments: 256,
        ..FluidLipExtractorConfig::default()
    };
    let mut lips = extract_lip_segments_cpu(&cells, &config);
    lips.retain(|lip| {
        let [x, _, z, _] = lip.pos_q;
        (z - FALL_Z).abs() < 2.1
            && (x - river_x(z)).abs() < 3.4
            && lip.outward_meta[1] > 0.55
            && lip.vel_tau[3] > 0.24
    });
    lips.sort_by(|a, b| a.pos_q[0].total_cmp(&b.pos_q[0]));
    lips.dedup_by(|a, b| (a.pos_q[0] - b.pos_q[0]).abs() < 0.5 * CELL);
    lips
}

/// A gently modeled sill may have no grid cell sharp enough for a convex
/// brink. Trace the actual authored bed in that case, keeping both ends of
/// each fall ribbon constrained to the wet shelf and its receiving pool.
fn authored_lips(grid: &ShallowWaterGrid) -> Vec<GpuLipSegment> {
    let mut lips = Vec::new();
    for i in -9..=9 {
        let offset = i as f32 * CELL;
        let x = river_x(FALL_Z) + offset;
        let z = FALL_Z - 0.45 + 0.22 * (offset * 2.17).sin();
        let crest = terrain_height(x, z);
        let Some((surface_y, _, _)) = sample(grid, x, z) else {
            continue;
        };
        let drop = surface_y - river_surface(FALL_Z + 3.0);
        if drop < 0.75 || surface_y - crest < 0.03 {
            continue;
        }
        let v = river_tangent(z) * 1.6;
        let tau = (2.0 * drop / GRAVITY).sqrt();
        lips.push(GpuLipSegment {
            pos_q: [x, surface_y, z, 0.17],
            vel_tau: [v.x, -0.18, v.z, tau],
            outward_meta: [v.x / 1.6, v.z / 1.6, CELL, surface_y - crest],
        });
    }
    lips
}

pub fn impact(lip: &GpuLipSegment) -> Vec3 {
    let [x, y, z, _] = lip.pos_q;
    let [vx, vy, vz, t] = lip.vel_tau;
    Vec3::new(x + vx * t, y + vy * t - 0.5 * GRAVITY * t * t, z + vz * t)
}

pub(super) fn impact_velocity(lip: &GpuLipSegment) -> Vec3 {
    let [vx, vy, vz, t] = lip.vel_tau;
    Vec3::new(vx, vy - GRAVITY * t, vz)
}

fn pool_aeration(point: Vec2, depth: f32, impacts: &[Vec3]) -> f32 {
    if depth < MIN_WET || !(FALL_Z + 1.0..=FALL_Z + 9.0).contains(&point.y) {
        return 0.0;
    }
    let depth_weight = smooth(0.035, 0.34, depth);
    let away_from_sill = smooth(FALL_Z + 1.05, FALL_Z + 2.08, point.y);
    impacts.iter().fold(0.0_f32, |strongest, hit| {
        let down = point.y - (hit.z + 1.11);
        let along = if down < 0.0 { 1.45 } else { 3.9 };
        let across = (point.x - hit.x) / (0.76 + 0.10 * down.max(0.0));
        let radius = across * across + (down / along).powi(2);
        strongest.max(1.0 - smooth(0.04, 1.0, radius))
    }) * depth_weight
        * away_from_sill
        * 0.83
}

/// The native Neptune pass still provides the detached refractive surface,
/// droplets and mist. This lower sheet carries coherent water from the crest
/// to the wetted floor under those effects.
fn place_fall_body(
    mesh: &mut Mesh,
    grid: &ShallowWaterGrid,
    lips: &[GpuLipSegment],
    impacts: &[Vec3],
) -> usize {
    const ROWS: u32 = 30;
    const COLS: u32 = 7;
    let paths: Vec<_> = lips
        .iter()
        .zip(impacts)
        .map(|(&lip, &hit)| AttachedFlow::new(grid, lip, hit))
        .collect();
    let initial = mesh.indices.len();
    for (i, flow) in paths.iter().enumerate() {
        let left = i
            .checked_sub(1)
            .and_then(|j| paths.get(j))
            .filter(|other| flow.joins(other));
        let right = paths.get(i + 1).filter(|other| flow.joins(other));
        let base = mesh.vertices.len() as u32;
        for row in 0..=ROWS {
            let t = row as f32 / ROWS as f32;
            let center = flow.point(t);
            let flare = 0.57 + 0.12 * smooth(0.42, 1.0, t);
            let lip_width = flow.lip.outward_meta[2];
            let a = left.map_or(center - flow.side * lip_width * flare, |neighbor| {
                center.lerp(neighbor.point(t), 0.5)
            });
            let b = right.map_or(center + flow.side * lip_width * flare, |neighbor| {
                center.lerp(neighbor.point(t), 0.5)
            });
            let down = flow.point((t + 0.025).min(1.0)) - flow.point((t - 0.025).max(0.0));
            let normal = down.cross(b - a).normalize_or(Vec3::Y);
            for col in 0..=COLS {
                let u = col as f32 / COLS as f32;
                let p = a.lerp(b, u);
                let warp = (p.x * 26.8 + p.y * 2.18).sin() * 0.009
                    + (p.x * 11.8 - p.y * 3.4).sin() * 0.012;
                let point = p + normal * warp * (t * PI).sin();
                let edge_a = if left.is_some() {
                    1.0
                } else {
                    smooth(0.0, 0.30, u)
                };
                let edge_b = if right.is_some() {
                    1.0
                } else {
                    smooth(1.0, 0.70, u)
                };
                let envelope = smooth(0.0, 0.14, t) * (1.0 - smooth(0.86, 1.0, t));
                let turbulence = 0.17 + smooth(0.24, 0.90, t) * 0.68;
                let strength =
                    (0.52 + 0.13 * (p.x * 6.5 + p.y * 1.9).sin()) * edge_a * edge_b * envelope;
                mesh.vertices.push(
                    Vertex::new(
                        point,
                        normal,
                        [0.72 * strength, 0.88 * strength, strength],
                        FALL_BODY,
                    )
                    .with_uv(t, turbulence),
                );
            }
        }
        for row in 0..ROWS {
            for col in 0..COLS {
                let a = base + row * (COLS + 1) + col;
                let b = a + 1;
                let c = a + COLS + 1;
                mesh.indices.extend([a, c, b, b, c, c + 1]);
            }
        }
    }
    (mesh.indices.len() - initial) / 3
}

struct AttachedFlow {
    lip: GpuLipSegment,
    outward: Vec3,
    side: Vec3,
    crest: Vec3,
    pool: Vec3,
}

impl AttachedFlow {
    fn new(grid: &ShallowWaterGrid, lip: GpuLipSegment, hit: Vec3) -> Self {
        let [x, y, z, _] = lip.pos_q;
        let [out_x, out_z, _, _] = lip.outward_meta;
        let outward = Vec3::new(out_x, 0.0, out_z).normalize_or(Vec3::Z);
        let side = Vec3::new(outward.z, 0.0, -outward.x);
        let mut crest = Vec3::new(x, y, z) - outward * 0.38;
        crest.y = sample(grid, crest.x, crest.z)
            .map_or(y, |(surface, _, _)| surface.clamp(y, y + 0.87))
            + 0.011;
        let pool_reach = ((FALL_Z + 2.15 - hit.z) / outward.z.max(0.55)).max(0.56);
        let mut pool = hit + outward * pool_reach;
        let pool_y = river_surface(pool.z);
        pool.y = sample(grid, pool.x, pool.z).map_or(pool_y, |(surface, _, _)| {
            surface.clamp(pool_y - 0.15, pool_y + 0.17)
        }) + 0.038;
        Self {
            lip,
            outward,
            side,
            crest,
            pool,
        }
    }

    fn point(&self, t: f32) -> Vec3 {
        let [x, y, z, _] = self.lip.pos_q;
        let [vx, vy, vz, duration] = self.lip.vel_tau;
        let head = Vec3::new(x, y, z);
        let elapsed = duration * t;
        let center =
            head + Vec3::new(vx, vy, vz) * elapsed - Vec3::Y * (0.5 * GRAVITY * elapsed * elapsed);
        let back = self.outward * ((PI * t).sin() * 0.24);
        let crest_join = (self.crest - head) * (1.0 - smooth(0.0, 0.40, t));
        let path = center + crest_join - back - Vec3::Y * ((PI * t).sin() * 0.10);
        path.lerp(self.pool, smooth(0.46, 1.0, t))
    }

    fn joins(&self, other: &Self) -> bool {
        let delta = other.crest - self.crest;
        delta.x.abs() < CELL * 1.60
            && delta.y.abs() < 0.58
            && delta.z.abs() < 0.67
            && self.pool.distance(other.pool) < 0.86
    }
}

fn smooth(from: f32, to: f32, value: f32) -> f32 {
    let t = ((value - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn place_foam(mesh: &mut Mesh, grid: &ShallowWaterGrid, impacts: &[Vec3]) {
    for (i, impact) in impacts.iter().enumerate().step_by(2) {
        for instance in 0..8 {
            let key = 41 + (i * 8 + instance) as u32 * 17;
            let spread = scatter(key);
            let origin = Vec2::new(impact.x, impact.z)
                + Vec2::new(
                    (scatter(key + 1) * 2.0 - 1.0) * (0.34 + spread * 1.12),
                    0.11 + spread.powf(1.65) * 4.8,
                );
            let length = 0.18 + scatter(key + 2).powf(1.55) * 1.72;
            let width = 0.028 + scatter(key + 3).powi(2) * 0.16;
            let curl = (scatter(key + 4) * 2.0 - 1.0) * (0.25 + 0.63 * width);
            let tint = 0.19 + 0.36 * (1.0 - spread);
            let angle = (scatter(key + 5) - 0.5) * 2.9;
            foam_strip(mesh, grid, width, tint, key, |t| {
                let angle = angle * (1.0 - 0.78 * t);
                let direction = Vec2::new(angle.sin(), angle.cos());
                let across = Vec2::new(direction.y, -direction.x);
                let point =
                    origin + direction * ((t - 0.22) * length) + across * curl * (t * 4.8).sin();
                Some((point, across))
            });
        }
    }

    // Follow the actual wet edge through the bends. Staggered lengths and
    // inward offsets leave room for the reflective water between streaks.
    for i in 0..220_u32 {
        let key = 4219 + i * 13;
        let origin_z = -57.0 + i as f32 * 0.53 + scatter(key) * 0.82;
        if (origin_z - FALL_Z).abs() < 2.4 {
            continue;
        }
        let side = if i.is_multiple_of(2) { -1.0 } else { 1.0 };
        let inset = 0.08 + scatter(key + 1).powi(2) * 0.67;
        let width = 0.015 + scatter(key + 2).powi(2) * 0.12;
        let length = 0.27 + scatter(key + 3).powf(1.8) * 2.3;
        let phase = scatter(key + 4) * TAU;
        let tint = 0.18 + scatter(key + 5) * 0.36;
        foam_strip(mesh, grid, width, tint, key, |t| {
            let z = origin_z + t * length;
            let edge = shore_x(grid, z, side)?;
            let wave = (t * 5.0 + phase).sin() * (0.037 + 0.08 * t);
            Some((
                Vec2::new(edge - side * (inset + wave).max(0.06), z),
                Vec2::X,
            ))
        });
    }
}

/// Trace short reflective foam ribbons in solved flow at impacted wet cells.
fn place_obstacle_foam(mesh: &mut Mesh, grid: &ShallowWaterGrid) {
    let Some(raster) = &grid.obstacle_mask else {
        return;
    };
    let near_rock = |x: usize, z: usize| {
        (-3_i32..=3).any(|dz| {
            (-3_i32..=3).any(|dx| {
                let x = x as i32 + dx;
                let z = z as i32 + dz;
                x >= 0
                    && z >= 0
                    && (x as usize) < grid.width
                    && (z as usize) < grid.height
                    && raster.obstacle_height[z as usize * grid.width + x as usize].is_finite()
            })
        })
    };
    let flow = |point: Vec2| grid.sample_flux_world(point.x - 0.5 * CELL, point.y - 0.5 * CELL);
    let mut candidates = Vec::new();
    for i in (0..grid.foam.len()).step_by(2) {
        let [x, z] = [i % grid.width, i / grid.width];
        if grid.foam[i] < 0.055 || grid.water_depth[i] < 0.06 || !near_rock(x, z) {
            continue;
        }
        let origin = grid.cell_world_center(x, z);
        let Some(flux) = flow(origin) else {
            continue;
        };
        let speed = flux.length() / grid.water_depth[i];
        if speed > 0.10 {
            candidates.push((
                i,
                origin,
                flux / flux.length(),
                speed,
                grid.foam[i] * speed.min(1.7),
            ));
        }
    }
    candidates.sort_unstable_by(|a, b| b.4.total_cmp(&a.4).then(a.0.cmp(&b.0)));
    let mut occupied: Vec<Vec2> = Vec::with_capacity(12);
    for (i, origin, direction, speed, _) in candidates {
        if occupied
            .iter()
            .any(|center| center.distance_squared(origin) < 0.38 * 0.38)
        {
            continue;
        }
        occupied.push(origin);
        let key = i as u32;
        let length = 0.18 + speed.min(1.4) * (0.16 + 0.20 * scatter(key + 1));
        foam_strip(
            mesh,
            grid,
            0.023 + 0.037 * scatter(key + 2),
            (0.17 + 0.31 * grid.foam[i].sqrt()) * (0.60 + 0.4 * scatter(key + 3)),
            key,
            |t| {
                let middle = origin + direction * (t * length * 0.5);
                let direction = flow(middle)?.try_normalize()?;
                let point = middle + direction * (t * length * 0.5);
                let cell = ((point - grid.origin_xz) / grid.cell_size).floor();
                (!grid.is_cell_solid(cell.x as usize, cell.y as usize))
                    .then_some((point, Vec2::new(direction.y, -direction.x)))
            },
        );
        if occupied.len() >= 12 {
            break;
        }
    }
}

fn shore_x(grid: &ShallowWaterGrid, z: f32, side: f32) -> Option<f32> {
    let center = river_x(z);
    let depth_at = |distance| {
        let x = center + side * distance;
        let cell = ((Vec2::new(x, z) - grid.origin_xz) / CELL).floor();
        let covered = grid.is_cell_solid(cell.x as usize, cell.y as usize);
        let height = if covered {
            river_surface(z)
        } else {
            sample(grid, x, z)?.0
        };
        Some(height - terrain_height(x, z))
    };
    let mut last_depth = depth_at(0.0)?;
    for step in 1..=28 {
        let distance = step as f32 * 0.25;
        let depth = depth_at(distance)?;
        if depth <= 0.045 {
            let t = ((last_depth - 0.045) / (last_depth - depth).max(1.0e-5)).clamp(0.0, 1.0);
            return Some(center + side * (distance - 0.25 + 0.25 * t));
        }
        last_depth = depth;
    }
    None
}

fn foam_strip(
    mesh: &mut Mesh,
    grid: &ShallowWaterGrid,
    width: f32,
    tint: f32,
    key: u32,
    path: impl Fn(f32) -> Option<(Vec2, Vec2)>,
) {
    let mut previous = None;
    let mut phase = 0.0_f32;
    for row in 0..12 {
        let t = row as f32 / 11.0;
        let Some((center, across)) = path(t) else {
            previous = None;
            continue;
        };
        let taper = (t * PI).sin().abs().powf(0.63);
        let breaks = 0.58 + 0.42 * (t * 13.0 + scatter(key + 7) * TAU).sin().abs();
        let reach = (width * taper * breaks).max(0.002);
        let mut vertices = [
            Vertex::new(Vec3::ZERO, Vec3::Y, [0.0; 3], FOAM),
            Vertex::new(Vec3::ZERO, Vec3::Y, [0.0; 3], FOAM),
            Vertex::new(Vec3::ZERO, Vec3::Y, [0.0; 3], FOAM),
        ];
        let wet = vertices.iter_mut().enumerate().all(|(column, vertex)| {
            let offset = [-(reach * 0.72 + 0.007), 0.0, reach * 1.15][column];
            let p = center + across * offset;
            let cell = ((p - grid.origin_xz) / CELL).floor();
            if grid.is_cell_solid(cell.x as usize, cell.y as usize) {
                return false;
            }
            let Some((height, _, _)) = sample(grid, p.x, p.y) else {
                return false;
            };
            if height - terrain_height(p.x, p.y) < MIN_WET {
                return false;
            }
            let density = if column == 1 {
                let flicker = (phase.sin() * 0.42 + 0.58) * (0.64 + 0.36 * scatter(key + row));
                tint * taper * breaks * flicker
            } else {
                0.0
            };
            *vertex = Vertex::new(
                Vec3::new(p.x, height + 0.026, p.y),
                Vec3::Y,
                optical_density(density),
                FOAM,
            );
            true
        });
        phase += 0.82 + scatter(key + row + 19) * 0.9;
        if !wet {
            previous = None;
            continue;
        }
        let current = mesh.vertices.len() as u32;
        mesh.vertices.extend(vertices);
        if let Some(last) = previous {
            for i in 0..2 {
                let a = last + i;
                let b = a + 1;
                let c = current + i;
                let d = c + 1;
                mesh.indices.extend([a, c, b, b, c, d]);
            }
        }
        previous = Some(current);
    }
}

fn optical_density(density: f32) -> [f32; 3] {
    [density * 0.75, density * 0.9, density]
}

fn scatter(mut value: u32) -> f32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^= value >> 16;
    (value >> 8) as f32 * (1.0 / 16_777_216.0)
}
