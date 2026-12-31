// SPDX-License-Identifier: MPL-2.0
//! Conservatively couple independently owned underground Neptune grids.

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_ir::NodeId;
use neptune::ShallowWaterGrid;
use serde::{Deserialize, Serialize};

use super::{
    CELL_M, CROSS_CELLS, CavePressureConfig, CavePressureStats, CaveWater, CaveWaterCheckpoint,
    LONG_CELLS, MAX_CROSS_CELLS, MAX_LEDGER_RESIDUAL_M3, MAX_LONG_CELLS, WaterReceiver,
    layout_fits, route_distances, water_cell,
};
use crate::rainline::Mesh;

const MAX_ROUTES: usize = 32;
const MAX_STACKED_CELLS: usize = 8192;
const MAX_SURFACE_OUTLET_OFFSET_M: f32 = 1.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) struct CaveRouteId {
    pub source: NodeId,
    pub passage: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum CaveOutlet {
    Closed,
    Surface(Vec2),
    /// Directed open connection to the other route's inlet cell.
    CaveInlet(CaveRouteId),
    /// Every opening takes part in the same junction transfer.
    CaveSplit(Vec<CaveBranch>),
}

impl CaveOutlet {
    fn sort_branches(&mut self) {
        if let Self::CaveSplit(branches) = self {
            branches.sort_unstable_by_key(|branch| branch.inlet);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CaveBranch {
    pub inlet: CaveRouteId,
    pub opening_m: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct StackedCaveRoute {
    pub id: CaveRouteId,
    pub points: Vec<Vec3>,
    pub half_width_m: f32,
    pub outlet: CaveOutlet,
    pub catchment_area_m2: f64,
    pub initial_depth_m: f32,
    pub pressure: Option<CavePressureConfig>,
}

#[derive(Clone, Debug)]
struct Layer {
    config: StackedCaveRoute,
    water: CaveWater,
}

#[derive(Clone, Debug)]
pub(crate) struct StackedCaveWater {
    layers: BTreeMap<CaveRouteId, Layer>,
    tick: u64,
}

#[derive(Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StackedCaveCheckpoint {
    tick: u64,
    layers: Vec<LayerCheckpoint>,
}

#[derive(Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct LayerCheckpoint {
    id: CaveRouteId,
    state: CaveWaterCheckpoint,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StackedRouteStep {
    pub id: CaveRouteId,
    pub surface_cell: Option<[u32; 2]>,
    pub to_cave: Option<CaveRouteId>,
    pub transferred_m3: f64,
    pub storage_before_m3: f64,
    pub storage_after_m3: f64,
    pub moving_faces: usize,
    pub receiver_before_m: f32,
    pub receiver_after_m: f32,
    pub branches: Vec<CaveBranchStep>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CaveBranchStep {
    pub inlet: CaveRouteId,
    pub opening_m: f32,
    /// Signed volume, positive from the route's outlet into the branch inlet.
    pub transferred_m3: f64,
    pub receiver_before_m: f32,
    pub receiver_after_m: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StackedCaveStep {
    pub routes: Vec<StackedRouteStep>,
    pub rain_m3: f64,
    pub surface_discharge_m3: f64,
    pub balance_error_m3: f64,
    pub tick: u64,
}

struct LayerStep {
    rain_m3: f64,
    incoming_m3: f64,
    receipt: StackedRouteStep,
}

struct BranchTransfer {
    receiver_stage_m: f32,
    requested_m3: f64,
    receipt: CaveBranchStep,
}

impl StackedCaveWater {
    pub fn eligible(points: &[Vec3], half_width_m: f32) -> bool {
        if !(0.32..=4.0).contains(&half_width_m) {
            return false;
        }
        let Ok(distances) = route_distances(points) else {
            return false;
        };
        let length = distances[points.len() - 1];
        let across = ((half_width_m * 1.65 / CELL_M).round() as usize).max(2);
        let along = ((length / CELL_M).round() as usize).max(2);
        across <= MAX_CROSS_CELLS && along <= MAX_LONG_CELLS && layout_fits(length, along)
    }

    pub fn new(routes: &[StackedCaveRoute], tick: u64) -> Result<Self, String> {
        Self::configured(routes, tick, None)
    }

    fn configured(
        routes: &[StackedCaveRoute],
        tick: u64,
        mut saved: Option<BTreeMap<CaveRouteId, CaveWaterCheckpoint>>,
    ) -> Result<Self, String> {
        if routes.len() > MAX_ROUTES || tick > u64::MAX / 2 {
            return Err("invalid Rainline stacked cave route count".into());
        }
        let mut layers = BTreeMap::new();
        let mut cells_used = 0;
        for config in routes {
            let state = saved
                .as_mut()
                .map(|saved| {
                    saved
                        .remove(&config.id)
                        .ok_or("missing cave route checkpoint")
                })
                .transpose()?;
            let layout = state
                .as_ref()
                .map(|state| state.dimensions.unwrap_or([CROSS_CELLS, LONG_CELLS]));
            let mut water = CaveWater::configured(
                &config.points,
                config.half_width_m,
                config.catchment_area_m2,
                config.initial_depth_m,
                tick,
                layout,
            )?
            .with_pressure(config.pressure, state.is_none())?;
            if let Some(state) = state {
                if state.tick != tick {
                    return Err("Rainline stacked cave checkpoint clocks disagree".into());
                }
                water = water.with_checkpoint(state)?;
            }
            cells_used += water.grid.water_depth.len();
            if cells_used > MAX_STACKED_CELLS {
                return Err("Rainline stacked cave water exceeds its total cell budget".into());
            }
            let mut config = config.clone();
            config.outlet.sort_branches();
            if layers.insert(config.id, Layer { config, water }).is_some() {
                return Err("duplicate Rainline stacked cave route identity".into());
            }
        }
        if saved.is_some_and(|saved| !saved.is_empty()) {
            return Err("unbound Rainline stacked cave checkpoint route".into());
        }
        let network = Self { layers, tick };
        network.validate_outlets()?;
        Ok(network)
    }

    pub fn retarget_routes(&self, routes: &[StackedCaveRoute]) -> Result<Self, String> {
        if routes.len() != self.layers.len() {
            return Err("a portal move must retain all accepted Neptune layers".into());
        }
        let mut candidate = self.clone();
        let mut seen = BTreeSet::new();
        let mut moved = false;
        for route in routes {
            let layer = candidate
                .layers
                .get_mut(&route.id)
                .ok_or("unknown Rainline cave route")?;
            if !seen.insert(route.id)
                || layer.config.half_width_m != route.half_width_m
                || layer.config.catchment_area_m2 != route.catchment_area_m2
                || layer.config.initial_depth_m != route.initial_depth_m
                || layer.config.pressure != route.pressure
            {
                return Err(
                    "a portal move must retain accepted Neptune layer dimensions and sources"
                        .into(),
                );
            }
            let original = &layer.config.points;
            let points = &route.points;
            if points != original {
                if moved
                    || points.len() != original.len()
                    || points[1..points.len() - 1] != original[1..original.len() - 1]
                    || (points.first() != original.first() && points.last() != original.last())
                {
                    return Err(
                        "cave portal move must preserve the oriented hydraulic route".into(),
                    );
                }
                layer.water = layer
                    .water
                    .relocate(points)?
                    .with_pressure(route.pressure, false)?;
                layer.config.points.clone_from(points);
                moved = true;
            }
            layer.config.outlet.clone_from(&route.outlet);
            layer.config.outlet.sort_branches();
        }
        candidate.validate_outlets()?;
        Ok(candidate)
    }

    pub fn checkpoint(&self) -> StackedCaveCheckpoint {
        StackedCaveCheckpoint {
            tick: self.tick,
            layers: self
                .layers
                .iter()
                .map(|(&id, layer)| LayerCheckpoint {
                    id,
                    state: layer.water.checkpoint(),
                })
                .collect(),
        }
    }

    pub fn restored(
        routes: &[StackedCaveRoute],
        state: StackedCaveCheckpoint,
    ) -> Result<Self, String> {
        let mut saved = BTreeMap::new();
        for layer in state.layers {
            if saved.insert(layer.id, layer.state).is_some() {
                return Err("duplicate Rainline stacked cave checkpoint route".into());
            }
        }
        Self::configured(routes, state.tick, Some(saved))
    }

    pub fn volume_m3(&self) -> f64 {
        self.layers
            .values()
            .map(|layer| layer.water.volume_m3())
            .sum()
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn pressure_stats(&self) -> CavePressureStats {
        let mut result = CavePressureStats::default();
        for layer in self.layers.values() {
            let stats = layer.water.pressure_stats();
            result.storage_m3 += stats.storage_m3;
            result.max_head_m = result.max_head_m.max(stats.max_head_m);
            result.moving_faces += stats.moving_faces;
        }
        result
    }

    pub fn sample_roofs(
        &mut self,
        mut roof_y_at: impl FnMut(CaveRouteId, Vec3) -> Option<f32>,
    ) -> Result<(), String> {
        let mut candidate = self.clone();
        for (&id, layer) in &mut candidate.layers {
            layer.water.sample_roof(|floor| roof_y_at(id, floor))?;
        }
        *self = candidate;
        Ok(())
    }

    pub fn compare_flux(
        &self,
        control: &Self,
        id: CaveRouteId,
        epsilon_m2_s: f32,
    ) -> Result<(usize, f32), String> {
        let edited = self.layers.get(&id).ok_or("unknown edited cave route")?;
        let control = control
            .layers
            .get(&id)
            .ok_or("unknown control cave route")?;
        edited.water.compare_flux(&control.water, epsilon_m2_s)
    }

    pub fn same_layer_state(&self, control: &Self, id: CaveRouteId) -> bool {
        self.layers
            .get(&id)
            .zip(control.layers.get(&id))
            .is_some_and(|(a, b)| {
                a.water.grid.water_depth == b.water.grid.water_depth
                    && a.water.grid.flux_x == b.water.grid.flux_x
                    && a.water.grid.flux_z == b.water.grid.flux_z
                    && a.water.grid.foam == b.water.grid.foam
                    && a.water.inlet_storage_m3 == b.water.inlet_storage_m3
                    && a.water.outlet_storage_m3 == b.water.outlet_storage_m3
                    && a.water.tick == b.water.tick
                    && a.water.same_pressure_state(&b.water)
            })
    }

    pub fn render(&self) -> Mesh {
        let mut mesh = Mesh::default();
        for layer in self.layers.values() {
            let water = layer.water.render();
            if !water.indices.is_empty() {
                mesh.append(water);
            }
        }
        mesh
    }

    /// All local solvers advance before any connection runs. Junction requests
    /// use the same starting head. Shared cells resolve in stable route-ID order.
    pub fn step(
        &mut self,
        surface: &mut ShallowWaterGrid,
        dt: f32,
    ) -> Result<StackedCaveStep, String> {
        if !(0.0..=0.1).contains(&dt) || dt == 0.0 || self.tick >= u64::MAX / 2 {
            return Err("invalid Rainline stacked cave water time step".into());
        }
        let volume_before_m3 = self.volume_m3();
        let mut next = self.clone();
        let mut receipts = BTreeMap::new();
        for (&id, layer) in &mut next.layers {
            let storage_before_m3 = layer.water.volume_m3();
            let rain_m3 = layer.water.advance_local(dt)?;
            receipts.insert(
                id,
                LayerStep {
                    rain_m3,
                    incoming_m3: 0.0,
                    receipt: StackedRouteStep {
                        id,
                        surface_cell: None,
                        to_cave: None,
                        transferred_m3: 0.0,
                        storage_before_m3,
                        storage_after_m3: 0.0,
                        moving_faces: 0,
                        receiver_before_m: 0.0,
                        receiver_after_m: 0.0,
                        branches: Vec::new(),
                    },
                },
            );
        }

        let mut surface_patch = BTreeMap::<usize, f32>::new();
        let mut surface_discharge_m3 = 0.0;
        for (&id, old_layer) in &self.layers {
            let receipt = &mut receipts
                .get_mut(&id)
                .expect("a receipt for each route")
                .receipt;
            match &old_layer.config.outlet {
                CaveOutlet::Closed => {}
                CaveOutlet::Surface(xz) => {
                    let cell = water_cell(surface, *xz)
                        .ok_or("authored cave outlet leaves its surface Neptune receiver grid")?;
                    let [x, z] = cell.map(|coordinate| coordinate as usize);
                    let index = z * surface.width + x;
                    let receiver = WaterReceiver {
                        depth_m: surface_patch
                            .get(&index)
                            .copied()
                            .unwrap_or(surface.water_depth[index]),
                        bed_y_m: surface.effective_bed_height(x, z),
                        area_m2: f64::from(surface.cell_size).powi(2),
                        blocked: surface.is_cell_solid(x, z),
                    };
                    let layer = next.layers.get_mut(&id).expect("validated cave route");
                    let (depth, accepted) = layer.water.drain_to(receiver, dt)?;
                    surface_patch.insert(index, depth);
                    surface_discharge_m3 += accepted;
                    receipt.surface_cell = Some(cell);
                    receipt.transferred_m3 = accepted;
                    receipt.receiver_before_m = receiver.depth_m;
                    receipt.receiver_after_m = depth;
                }
                CaveOutlet::CaveInlet(target_id) => {
                    let opening_m = 2.0
                        * old_layer
                            .config
                            .half_width_m
                            .min(next.layers[target_id].config.half_width_m);
                    let branches = [CaveBranch {
                        inlet: *target_id,
                        opening_m,
                    }];
                    next.route_junction(id, &branches, dt, &mut receipts)?;
                }
                CaveOutlet::CaveSplit(branches) => {
                    next.route_junction(id, branches, dt, &mut receipts)?;
                }
            }
        }

        let mut rain_m3 = 0.0;
        let mut routes = Vec::with_capacity(receipts.len());
        for (id, stage) in receipts {
            rain_m3 += stage.rain_m3;
            let mut receipt = stage.receipt;
            let layer = &next.layers[&id];
            receipt.storage_after_m3 = layer.water.volume_m3();
            let residual = receipt.storage_after_m3 + receipt.transferred_m3
                - receipt.storage_before_m3
                - stage.rain_m3
                - stage.incoming_m3;
            receipt.moving_faces = layer.water.validate_step(residual)?;
            routes.push(receipt);
        }
        let balance_error_m3 = next.volume_m3() + surface_discharge_m3 - volume_before_m3 - rain_m3;
        if !balance_error_m3.is_finite()
            || balance_error_m3.abs() > MAX_LEDGER_RESIDUAL_M3 * routes.len() as f64
        {
            return Err(format!(
                "Rainline stacked cave water ledger failed ({balance_error_m3:+.9} m³)"
            ));
        }
        next.tick += 1;
        let tick = next.tick;
        for (index, depth) in surface_patch {
            surface.water_depth[index] = depth;
        }
        *self = next;
        Ok(StackedCaveStep {
            routes,
            rain_m3,
            surface_discharge_m3,
            balance_error_m3,
            tick,
        })
    }

    fn route_junction(
        &mut self,
        source: CaveRouteId,
        branches: &[CaveBranch],
        dt: f32,
        receipts: &mut BTreeMap<CaveRouteId, LayerStep>,
    ) -> Result<(), String> {
        // This graph is already a staged candidate. Temporarily removing the
        // source allows each distinct receiver to be borrowed independently.
        let mut layer = self
            .layers
            .remove(&source)
            .expect("validated junction source");
        let source_water = &mut layer.water;
        let source_stage_m = source_water.outlet_stage_m();
        let source_receive_stage_m = source_water.outlet_receive_stage_m();
        let mut requests = Vec::with_capacity(branches.len());
        for &branch in branches {
            let receiver = &self.layers[&branch.inlet].water;
            let receiver_stage_m = receiver.inlet_stage_m();
            let requested_m3 = if source_stage_m >= receiver_stage_m {
                source_water
                    .quote_outlet_m3(receiver_stage_m, branch.opening_m, dt)
                    .min(receiver.inlet_capacity_m3(source_stage_m))
            } else {
                -receiver
                    .quote_inlet_m3(source_receive_stage_m, branch.opening_m, dt)
                    .min(source_water.outlet_capacity_m3(receiver_stage_m))
            };
            if !source_stage_m.is_finite()
                || !source_receive_stage_m.is_finite()
                || !receiver_stage_m.is_finite()
                || !requested_m3.is_finite()
            {
                return Err("non-finite Rainline cave junction request".into());
            }
            let depth = receiver.grid.water_depth[receiver.grid.width / 2];
            requests.push(BranchTransfer {
                receiver_stage_m,
                requested_m3,
                receipt: CaveBranchStep {
                    inlet: branch.inlet,
                    opening_m: branch.opening_m,
                    transferred_m3: 0.0,
                    receiver_before_m: depth,
                    receiver_after_m: depth,
                },
            });
        }
        self.distribute_forward(source_water, source_stage_m, &mut requests)?;
        self.distribute_backflow(source_water, source_receive_stage_m, &mut requests)?;
        self.layers.insert(source, layer);

        let mut total = 0.0;
        let mut branch_receipts = Vec::with_capacity(requests.len());
        for mut request in requests {
            let target = &self.layers[&request.receipt.inlet].water.grid;
            request.receipt.receiver_after_m = target.water_depth[target.width / 2];
            total += request.receipt.transferred_m3;
            receipts
                .get_mut(&request.receipt.inlet)
                .expect("junction target receipt")
                .incoming_m3 += request.receipt.transferred_m3;
            branch_receipts.push(request.receipt);
        }
        let receipt = &mut receipts
            .get_mut(&source)
            .expect("junction source receipt")
            .receipt;
        if let [branch] = branch_receipts.as_slice() {
            receipt.to_cave = Some(branch.inlet);
            receipt.receiver_before_m = branch.receiver_before_m;
            receipt.receiver_after_m = branch.receiver_after_m;
        }
        receipt.transferred_m3 = total;
        receipt.branches = branch_receipts;
        Ok(())
    }

    fn distribute_forward(
        &mut self,
        donor: &mut CaveWater,
        donor_stage_m: f32,
        requests: &mut [BranchTransfer],
    ) -> Result<(), String> {
        // Each round uses the water available above the highest active intake.
        // Lower branches keep their remaining demand as the head band falls.
        while let Some(highest_stage_m) = requests
            .iter()
            .filter(|r| r.requested_m3 > 0.0)
            .map(|r| r.receiver_stage_m)
            .reduce(f32::max)
        {
            let mut demand_m3: f64 = requests.iter().map(|r| r.requested_m3.max(0.0)).sum();
            let queued_m3 = donor.outlet_storage_m3.min(demand_m3);
            donor.outlet_storage_m3 -= queued_m3;
            let mut supply_m3 =
                queued_m3 + donor.take_outlet_m3(demand_m3 - queued_m3, highest_stage_m);
            for request in requests.iter_mut().filter(|r| r.requested_m3 > 0.0) {
                let wanted_m3 = request.requested_m3;
                let share_m3 = proportional_share(supply_m3, demand_m3, wanted_m3);
                supply_m3 -= share_m3;
                demand_m3 -= wanted_m3;
                let target = &mut self
                    .layers
                    .get_mut(&request.receipt.inlet)
                    .expect("junction target")
                    .water;
                let received_m3 = target.receive_inlet_m3(share_m3, donor_stage_m);
                retain_unused(&mut donor.outlet_storage_m3, share_m3, received_m3)?;
                request.receipt.transferred_m3 += received_m3;
                request.requested_m3 = if request.receiver_stage_m == highest_stage_m {
                    0.0
                } else {
                    wanted_m3 - received_m3
                };
            }
            retain_unused(&mut donor.outlet_storage_m3, supply_m3, 0.0)?;
        }
        Ok(())
    }

    fn distribute_backflow(
        &mut self,
        receiver: &mut CaveWater,
        receiver_stage_m: f32,
        requests: &mut [BranchTransfer],
    ) -> Result<(), String> {
        // Several branches can back up to the same outlet. Use their common
        // receiving capacity once per head band, with stable proportional shares.
        while let Some(lowest_stage_m) = requests
            .iter()
            .filter(|r| r.requested_m3 < 0.0)
            .map(|r| r.receiver_stage_m)
            .reduce(f32::min)
        {
            let mut demand_m3: f64 = requests.iter().map(|r| (-r.requested_m3).max(0.0)).sum();
            let mut capacity_m3 = receiver.outlet_capacity_m3(lowest_stage_m).min(demand_m3);
            for request in requests.iter_mut().filter(|r| r.requested_m3 < 0.0) {
                let wanted_m3 = -request.requested_m3;
                let share_m3 = proportional_share(capacity_m3, demand_m3, wanted_m3);
                capacity_m3 -= share_m3;
                demand_m3 -= wanted_m3;
                let target = &mut self
                    .layers
                    .get_mut(&request.receipt.inlet)
                    .expect("junction target")
                    .water;
                let withdrawn_m3 = target.take_inlet_m3(share_m3, receiver_stage_m);
                let received_m3 = receiver.receive_outlet_m3(withdrawn_m3, lowest_stage_m);
                retain_unused(&mut target.inlet_storage_m3, withdrawn_m3, received_m3)?;
                request.receipt.transferred_m3 -= received_m3;
                request.requested_m3 = if request.receiver_stage_m == lowest_stage_m {
                    0.0
                } else {
                    received_m3 - wanted_m3
                };
            }
        }
        Ok(())
    }

    fn validate_outlets(&self) -> Result<(), String> {
        for layer in self.layers.values() {
            let mouth = *layer
                .config
                .points
                .last()
                .expect("validated route has endpoints");
            match &layer.config.outlet {
                CaveOutlet::Closed => {}
                CaveOutlet::Surface(xz) => {
                    if !xz.is_finite() || xz.distance(mouth.xz()) > MAX_SURFACE_OUTLET_OFFSET_M {
                        return Err(
                            "Rainline cave surface receiver is detached from its portal".into()
                        );
                    }
                }
                CaveOutlet::CaveInlet(id) => self.validate_branch(layer.config.id, mouth, *id)?,
                CaveOutlet::CaveSplit(branches) => {
                    if !(2..MAX_ROUTES).contains(&branches.len())
                        || branches
                            .windows(2)
                            .any(|pair| pair[0].inlet == pair[1].inlet)
                    {
                        return Err("Rainline cave split needs at least two distinct inlets".into());
                    }
                    for branch in branches {
                        if !(0.01..=8.0).contains(&branch.opening_m) {
                            return Err(
                                "Rainline cave split opening is outside the supported width".into(),
                            );
                        }
                        self.validate_branch(layer.config.id, mouth, branch.inlet)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn validate_branch(
        &self,
        source: CaveRouteId,
        mouth: Vec3,
        id: CaveRouteId,
    ) -> Result<(), String> {
        let target = self
            .layers
            .get(&id)
            .ok_or("unknown stacked cave connection target")?;
        let inlet = target.config.points[0];
        if id == source
            || inlet.y > mouth.y + 0.0001
            || inlet.xz().distance(mouth.xz()) > MAX_SURFACE_OUTLET_OFFSET_M
        {
            return Err("Rainline stacked cave connection needs a distinct level or downhill inlet at its portal".into());
        }
        Ok(())
    }
}

fn proportional_share(supply_m3: f64, demand_m3: f64, wanted_m3: f64) -> f64 {
    if wanted_m3 >= demand_m3 {
        return supply_m3.min(wanted_m3);
    }
    (supply_m3 * (wanted_m3 / demand_m3))
        .min(supply_m3)
        .min(wanted_m3)
}

fn retain_unused(storage_m3: &mut f64, offered_m3: f64, accepted_m3: f64) -> Result<(), String> {
    if !offered_m3.is_finite() || !(0.0..=offered_m3).contains(&accepted_m3) {
        return Err("invalid Rainline cave junction debit or credit".into());
    }
    *storage_m3 += offered_m3 - accepted_m3;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(passage: usize, rise_m: f32, outlet_z: f32) -> StackedCaveRoute {
        let outlet = Vec2::new(4.62, outlet_z);
        StackedCaveRoute {
            id: CaveRouteId {
                source: NodeId::new(13, 1).unwrap(),
                passage,
            },
            points: vec![
                Vec3::new(16.75, 1.7 + rise_m, 43.0),
                Vec3::new(14.0, 1.37 + rise_m, 43.0),
                Vec3::new(7.3, 0.69 + rise_m, 43.0),
                Vec3::new(outlet.x, 0.32 + rise_m, outlet.y),
            ],
            half_width_m: 1.04,
            outlet: CaveOutlet::Surface(outlet),
            catchment_area_m2: 36.0,
            initial_depth_m: 0.13,
            pressure: None,
        }
    }

    #[test]
    fn stacked_portal_move_preserves_the_other_solver_and_reopens() {
        let upper = route(0, 3.0, 42.90);
        let lower = route(1, 0.0, 43.46);
        let mut control = StackedCaveWater::new(&[lower.clone(), upper.clone()], 9).unwrap();
        let mut new_upper = upper.clone();
        new_upper.points[3].z += 1.12;
        new_upper.outlet = CaveOutlet::Surface(new_upper.points[3].xz());
        let mut moved = control
            .retarget_routes(&[lower.clone(), new_upper.clone()])
            .unwrap();
        let before = control.checkpoint();
        assert_eq!(moved.checkpoint(), before);
        let mut surface = ShallowWaterGrid::new(18, 25, 0.28, Vec2::new(3.0, 40.0), 0.36);
        let mut control_surface = surface.clone();
        let old = control.step(&mut control_surface, 1.0 / 30.0).unwrap();
        let new = moved.step(&mut surface, 1.0 / 30.0).unwrap();
        assert_eq!(new.tick, 10);
        assert_ne!(old.routes[0].surface_cell, new.routes[0].surface_cell);
        assert_eq!(old.routes[1], new.routes[1]);
        assert!(moved.same_layer_state(&control, lower.id));
        assert!(moved.compare_flux(&control, upper.id, 1e-7).unwrap().0 > 0);
        assert!(new.routes.iter().all(|route| route.transferred_m3 > 0.0));
        assert!(new.balance_error_m3.abs() < 1e-5);
        assert_ne!(surface.water_depth, control_surface.water_depth);
        let positions = moved.render().vertices;
        assert!(positions.iter().any(|v| v.position[1] < 1.0));
        assert!(positions.iter().any(|v| v.position[1] > 4.0));

        let bytes = serde_json::to_vec(&moved.checkpoint()).unwrap();
        let mut reopened = StackedCaveWater::restored(
            &[new_upper, lower],
            serde_json::from_slice(&bytes).unwrap(),
        )
        .unwrap();
        let mut reopened_surface = surface.clone();
        assert_eq!(
            moved.step(&mut surface, 1.0 / 30.0).unwrap(),
            reopened.step(&mut reopened_surface, 1.0 / 30.0).unwrap()
        );
        assert_eq!(moved.checkpoint(), reopened.checkpoint());
        assert_eq!(surface, reopened_surface);
    }

    #[test]
    fn moved_cave_inlet_delivers_exact_volume_at_an_authored_3d_join() {
        let mut upper = route(0, 4.0, 42.90);
        let mut lower = route(1, 0.0, 43.46);
        lower.points = vec![
            Vec3::new(4.62, 4.32, 43.46),
            Vec3::new(3.15, 4.22, 42.95),
            Vec3::new(1.62, 4.13, 43.20),
        ];
        lower.outlet = CaveOutlet::Closed;
        upper.outlet = CaveOutlet::Closed;
        let live = StackedCaveWater::new(&[upper.clone(), lower.clone()], 1).unwrap();
        lower.points[0] = *upper.points.last().unwrap();
        let mut control = live
            .retarget_routes(&[upper.clone(), lower.clone()])
            .unwrap();
        upper.outlet = CaveOutlet::CaveInlet(lower.id);
        let mut connected = live.retarget_routes(&[upper, lower.clone()]).unwrap();
        assert_eq!(connected.checkpoint(), live.checkpoint());
        let mut surface = ShallowWaterGrid::new(18, 25, 0.28, Vec2::new(3.0, 40.0), 0.36);
        let mut control_surface = surface.clone();
        let old = control.step(&mut control_surface, 1.0 / 30.0).unwrap();
        let new = connected.step(&mut surface, 1.0 / 30.0).unwrap();
        let accepted = new.routes[0].transferred_m3;
        assert_eq!(new.routes[0].to_cave, Some(lower.id));
        assert!(accepted > 0.0);
        assert!(
            (new.routes[1].storage_after_m3 - old.routes[1].storage_after_m3 - accepted).abs()
                < 1e-9
        );
        assert!(
            (new.routes[0].storage_after_m3 + accepted - old.routes[0].storage_after_m3).abs()
                < 1e-9
        );
        assert!(new.balance_error_m3.abs() < 1e-5);
        assert_eq!(surface, control_surface);
    }

    #[test]
    fn split_junction_shares_discharge_and_reopens_after_one_branch_moves() {
        let mut upstream = route(0, 4.0, 42.9);
        let junction = *upstream.points.last().unwrap();
        let make_branch = |passage, side: f32| {
            let mut branch = route(passage, 0.0, 42.9);
            branch.points = vec![
                junction,
                junction + Vec3::new(-1.50, -0.10, side * 1.15),
                junction + Vec3::new(-3.00, -0.19, side * 1.75),
            ];
            branch.outlet = CaveOutlet::Closed;
            branch
        };
        let small = make_branch(1, -1.0);
        let large = make_branch(2, 1.0);
        let openings = [
            CaveBranch {
                inlet: small.id,
                opening_m: 0.60,
            },
            CaveBranch {
                inlet: large.id,
                opening_m: 1.20,
            },
        ];
        upstream.outlet = CaveOutlet::CaveSplit(openings.iter().rev().copied().collect());
        let mut network =
            StackedCaveWater::new(&[large.clone(), upstream.clone(), small.clone()], 5).unwrap();
        let mut surface = ShallowWaterGrid::new(18, 25, 0.28, Vec2::new(3.0, 40.0), 0.36);
        let dry_surface = surface.clone();
        let delivered = network.step(&mut surface, 1.0 / 30.0).unwrap();
        let [a, b] = delivered.routes[0].branches.as_slice() else {
            panic!("missing split transfer")
        };
        assert_eq!([a.inlet, b.inlet], [small.id, large.id]);
        assert!(a.transferred_m3 > 0.0 && b.transferred_m3 > 0.0);
        assert!((b.transferred_m3 / a.transferred_m3 - 2.0).abs() < 0.02);
        assert_eq!(
            delivered.routes[0].transferred_m3,
            a.transferred_m3 + b.transferred_m3
        );
        assert_eq!(surface, dry_surface);
        assert!(delivered.balance_error_m3.abs() < MAX_LEDGER_RESIDUAL_M3);

        let before_edit = network.checkpoint();
        let mut moved_large = large.clone();
        moved_large.points[0].z += 0.60;
        upstream.outlet = CaveOutlet::CaveInlet(small.id);
        let changed = [small, moved_large, upstream];
        let mut moved = network.retarget_routes(&changed).unwrap();
        assert_eq!(moved.checkpoint(), before_edit);
        let saved = serde_json::to_vec(&moved.checkpoint()).unwrap();
        let mut reopened =
            StackedCaveWater::restored(&changed, serde_json::from_slice(&saved).unwrap()).unwrap();
        let mut restored_surface = surface.clone();
        let next = moved.step(&mut surface, 1.0 / 30.0).unwrap();
        assert_eq!(next.routes[0].to_cave, Some(openings[0].inlet));
        assert_eq!(next.routes[0].branches.len(), 1);
        assert_eq!(
            next,
            reopened.step(&mut restored_surface, 1.0 / 30.0).unwrap()
        );
        assert_eq!(moved.checkpoint(), reopened.checkpoint());
        assert_eq!(surface, restored_surface);
    }

    #[test]
    fn a_split_can_discharge_and_backflow_on_separate_branches() {
        let mut upstream = route(0, 4.0, 42.9);
        let junction = *upstream.points.last().unwrap();
        let make_branch = |passage, side: f32, depth| {
            let mut branch = route(passage, 0.0, 42.9);
            branch.points = vec![
                junction,
                junction + Vec3::new(-1.50, -0.10, side),
                junction + Vec3::new(-3.00, -0.19, side * 2.0),
            ];
            branch.outlet = CaveOutlet::Closed;
            branch.initial_depth_m = depth;
            branch
        };
        let shallow = make_branch(1, -1.0, 0.02);
        let backed_up = make_branch(2, 1.0, 0.26);
        let mut control =
            StackedCaveWater::new(&[upstream.clone(), shallow.clone(), backed_up.clone()], 5)
                .unwrap();
        upstream.outlet = CaveOutlet::CaveSplit(vec![
            CaveBranch {
                inlet: shallow.id,
                opening_m: 1.0,
            },
            CaveBranch {
                inlet: backed_up.id,
                opening_m: 1.0,
            },
        ]);
        let mut mixed = StackedCaveWater::new(&[upstream, shallow, backed_up], 5).unwrap();
        let mut surface = ShallowWaterGrid::new(18, 25, 0.28, Vec2::new(3.0, 40.0), 0.36);
        let mut unconnected_surface = surface.clone();
        let unconnected = control.step(&mut unconnected_surface, 1.0 / 30.0).unwrap();
        let connected = mixed.step(&mut surface, 1.0 / 30.0).unwrap();
        let branches = &connected.routes[0].branches;
        assert!(branches[0].transferred_m3 > 0.0);
        assert!(branches[1].transferred_m3 < 0.0);
        for (&plain, (linked, branch)) in unconnected.routes[1..]
            .iter()
            .map(|r| &r.storage_after_m3)
            .zip(connected.routes[1..].iter().zip(branches))
        {
            assert!((linked.storage_after_m3 - plain - branch.transferred_m3).abs() < 1e-9);
        }
        assert!(connected.balance_error_m3.abs() < MAX_LEDGER_RESIDUAL_M3);
    }
}
