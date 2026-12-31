// SPDX-License-Identifier: MPL-2.0
//! Independent Neptune layer for the authored Rainline passage.

#[path = "cave/pressure.rs"]
mod pressure;
#[path = "stacked.rs"]
mod stacked;
pub(crate) use pressure::{CavePressureConfig, CavePressureStats};
pub(crate) use stacked::{
    CaveBranch, CaveOutlet, CaveRouteId, StackedCaveCheckpoint, StackedCaveRoute, StackedCaveStep,
    StackedCaveWater,
};

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use neptune::ShallowWaterGrid;
use serde::{Deserialize, Serialize};

use super::{GRAVITY, SURFACE, compare_flow, volume_m3, water_cell};
use crate::rainline::{Mesh, Vertex};

const CELL_M: f32 = 0.28;
// Fixed stations keep the running solver and its checkpoint stable when the portal moves.
const CROSS_CELLS: usize = 6;
const LONG_CELLS: usize = 44;
const MAX_CROSS_CELLS: usize = 24;
const MAX_LONG_CELLS: usize = 256;
const CATCHMENT_AREA_M2: f64 = 64.0;
const RAIN_M_PER_S: f64 = 0.000_043;
const INITIAL_FILM_M: f32 = 0.13;
const MIN_VISIBLE_DEPTH_M: f32 = 0.012;
const MAX_INLET_DEPTH_M: f32 = 0.38;
const MAX_SURFACE_RISE_PER_TICK_M: f32 = 0.015;
const MAX_LEDGER_RESIDUAL_M3: f64 = 1e-5;
// A transient backwater column at an open portal can exceed two metres.
// Bound numerical state independently from measured crown and surcharge limits.
const MAX_HYDRAULIC_DEPTH_M: f32 = 4.0;

#[derive(Clone, Copy, Debug)]
struct Station {
    floor: Vec3,
    forward: Vec3,
}

impl Station {
    fn lateral(self) -> Vec3 {
        self.forward.cross(Vec3::Y)
    }
}

#[derive(Clone, Debug)]
pub(super) struct CaveWater {
    grid: ShallowWaterGrid,
    stations: Vec<Station>,
    inlet_xz_m: Vec2,
    outlet_m: Vec3,
    half_width_m: f32,
    catchment_area_m2: f64,
    // Quantized Neptune cell transfers retain unapplied water at their owning portal.
    inlet_storage_m3: f64,
    outlet_storage_m3: f64,
    pressure: Option<pressure::Pressure>,
    tick: u64,
}

#[derive(Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CaveWaterCheckpoint {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dimensions: Option<[usize; 2]>,
    depth: Vec<f32>,
    flux_x: Vec<f32>,
    flux_z: Vec<f32>,
    foam: Vec<f32>,
    inlet_storage_m3: f64,
    outlet_storage_m3: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    surcharge_m3: Vec<f64>,
    tick: u64,
}

#[derive(Clone, Copy)]
struct WaterReceiver {
    depth_m: f32,
    bed_y_m: f32,
    area_m2: f64,
    blocked: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CaveWaterStep {
    pub outlet_cell: [u32; 2],
    pub rain_m3: f64,
    pub discharged_m3: f64,
    pub storage_before_m3: f64,
    pub storage_after_m3: f64,
    pub balance_error_m3: f64,
    pub receiver_before_m: f32,
    pub receiver_after_m: f32,
    pub moving_faces: usize,
    pub tick: u64,
}

impl CaveWater {
    pub fn new(route: &[Vec3], half_width_m: f32) -> Result<Self, String> {
        if !(0.95..=1.25).contains(&half_width_m) {
            return Err("Rainline cave is too narrow or wide for its fixed water corridor".into());
        }
        let route_length = *route_distances(route)?.last().expect("checked centerline");
        if !(9.0..=16.0).contains(&route_length) || route[0].y <= route[route.len() - 1].y {
            return Err("Rainline cave needs a bounded downhill water route".into());
        }
        Self::configured(
            route,
            half_width_m,
            CATCHMENT_AREA_M2,
            INITIAL_FILM_M,
            0,
            Some([CROSS_CELLS, LONG_CELLS]),
        )
    }

    fn configured(
        route: &[Vec3],
        half_width_m: f32,
        catchment_area_m2: f64,
        initial_depth_m: f32,
        tick: u64,
        layout: Option<[usize; 2]>,
    ) -> Result<Self, String> {
        if !(0.32..=4.0).contains(&half_width_m)
            || !(0.0..=2000.0).contains(&catchment_area_m2)
            || !(0.0..=0.30).contains(&initial_depth_m)
            || tick > u64::MAX / 2
        {
            return Err(
                "invalid Rainline cave water dimensions, rainfall, or initial state".into(),
            );
        }
        let distances = route_distances(route)?;
        let length = distances[route.len() - 1];
        let cross = ((half_width_m * 1.65 / CELL_M).round() as usize).max(2);
        let along = ((length / CELL_M).round() as usize).max(2);
        let [width, height] = layout.unwrap_or([cross, along]);
        if !(2..=MAX_CROSS_CELLS).contains(&width)
            || !(2..=MAX_LONG_CELLS).contains(&height)
            || width.abs_diff(cross) > 1
            || !layout_fits(length, height)
        {
            return Err("Rainline cave water corridor exceeds its fixed grid budget".into());
        }
        let stations = cave_stations(route, &distances, height);
        let mut grid = ShallowWaterGrid::new(width, height, CELL_M, Vec2::ZERO, initial_depth_m);
        grid.flux_damping = 0.75;
        grid.shoreline_foam_depth = 0.115;
        grid.foam_decay = 1.2;
        apply_floor(&mut grid, &stations);
        Ok(Self {
            grid,
            stations,
            inlet_xz_m: route[0].xz(),
            outlet_m: route[route.len() - 1],
            half_width_m,
            catchment_area_m2,
            inlet_storage_m3: 0.0,
            outlet_storage_m3: 0.0,
            pressure: None,
            tick,
        })
    }

    pub fn retarget(&self, route: &[Vec3]) -> Result<Self, String> {
        if route.first().map(|point| point.xz()) != Some(self.inlet_xz_m) {
            return Err("Rainline cave outlet edits must retain the high inlet".into());
        }
        let route_length = *route_distances(route)?.last().expect("checked centerline");
        if !(9.0..=16.0).contains(&route_length) || route[0].y <= route[route.len() - 1].y {
            return Err("Rainline cave needs a bounded downhill water route".into());
        }
        self.relocate(route)
    }

    fn relocate(&self, route: &[Vec3]) -> Result<Self, String> {
        let distances = route_distances(route)?;
        if !layout_fits(distances[route.len() - 1], self.grid.height) {
            return Err("moved Rainline cave exceeds the running water grid bounds".into());
        }
        let stations = cave_stations(route, &distances, self.grid.height);
        let mut candidate = self.clone();
        apply_floor(&mut candidate.grid, &stations);
        candidate.stations = stations;
        candidate.inlet_xz_m = route[0].xz();
        candidate.outlet_m = route[route.len() - 1];
        Ok(candidate)
    }

    pub fn volume_m3(&self) -> f64 {
        volume_m3(&self.grid)
            + self.inlet_storage_m3
            + self.outlet_storage_m3
            + self.pressure_volume_m3()
    }

    pub fn compare_flux(&self, control: &Self, epsilon_m2_s: f32) -> Result<(usize, f32), String> {
        compare_flow(&self.grid, &control.grid, epsilon_m2_s)
    }

    pub fn checkpoint(&self) -> CaveWaterCheckpoint {
        CaveWaterCheckpoint {
            dimensions: ([self.grid.width, self.grid.height] != [CROSS_CELLS, LONG_CELLS])
                .then_some([self.grid.width, self.grid.height]),
            depth: self.grid.water_depth.clone(),
            flux_x: self.grid.flux_x.clone(),
            flux_z: self.grid.flux_z.clone(),
            foam: self.grid.foam.clone(),
            inlet_storage_m3: self.inlet_storage_m3,
            outlet_storage_m3: self.outlet_storage_m3,
            surcharge_m3: self.pressure_checkpoint(),
            tick: self.tick,
        }
    }

    pub fn restored(
        route: &[Vec3],
        half_width_m: f32,
        state: CaveWaterCheckpoint,
    ) -> Result<Self, String> {
        Self::new(route, half_width_m)?.with_checkpoint(state)
    }

    fn with_checkpoint(mut self, state: CaveWaterCheckpoint) -> Result<Self, String> {
        let valid = |values: &[f32], range: std::ops::RangeInclusive<f32>| {
            values.len() == self.grid.width * self.grid.height
                && values.iter().all(|value| range.contains(value))
        };
        if state.dimensions.unwrap_or([CROSS_CELLS, LONG_CELLS])
            != [self.grid.width, self.grid.height]
            || state.tick > u64::MAX / 2
            || !valid(&state.depth, 0.0..=MAX_HYDRAULIC_DEPTH_M)
            || !valid(&state.flux_x, -100.0..=100.0)
            || !valid(&state.flux_z, -100.0..=100.0)
            || !valid(&state.foam, 0.0..=1.0)
            || !(0.0..=1e8).contains(&state.inlet_storage_m3)
            || !(0.0..=2.0).contains(&state.outlet_storage_m3)
        {
            return Err("invalid Rainline cave water checkpoint".into());
        }
        self.grid.water_depth = state.depth;
        self.grid.flux_x = state.flux_x;
        self.grid.flux_z = state.flux_z;
        self.grid.foam = state.foam;
        self.inlet_storage_m3 = state.inlet_storage_m3;
        self.outlet_storage_m3 = state.outlet_storage_m3;
        self.tick = state.tick;
        self.restore_pressure(state.surcharge_m3)?;
        Ok(self)
    }

    /// Advance one underground SWE tick and hand off exact, representable volume to the creek.
    /// The resulting creek cell is published only after both boundary and solver ledgers validate.
    pub fn step(
        &mut self,
        surface: &mut ShallowWaterGrid,
        dt: f32,
    ) -> Result<CaveWaterStep, String> {
        let outlet_cell = water_cell(surface, self.outlet_m.xz())
            .ok_or("Rainline cave outlet leaves the surface Neptune grid")?;
        let [x, z] = outlet_cell.map(|cell| cell as usize);
        let receiver_index = z * surface.width + x;
        let receiver = WaterReceiver {
            depth_m: surface.water_depth[receiver_index],
            bed_y_m: surface.effective_bed_height(x, z),
            area_m2: f64::from(surface.cell_size).powi(2),
            blocked: surface.is_cell_solid(x, z),
        };
        let storage_before_m3 = self.volume_m3();
        let mut candidate = self.clone();
        let rain_m3 = candidate.advance_local(dt)?;
        let (receiver_after_m, discharged_m3) = candidate.drain_to(receiver, dt)?;
        let storage_after_m3 = candidate.volume_m3();
        let balance_error_m3 = storage_after_m3 + discharged_m3 - storage_before_m3 - rain_m3;
        let moving_faces = candidate.validate_step(balance_error_m3)?;
        let tick = candidate.tick;
        surface.water_depth[receiver_index] = receiver_after_m;
        *self = candidate;
        Ok(CaveWaterStep {
            outlet_cell,
            rain_m3,
            discharged_m3,
            storage_before_m3,
            storage_after_m3,
            balance_error_m3,
            receiver_before_m: receiver.depth_m,
            receiver_after_m,
            moving_faces,
            tick,
        })
    }

    fn advance_local(&mut self, dt: f32) -> Result<f64, String> {
        if !(0.0..=0.1).contains(&dt) || dt == 0.0 || self.tick >= u64::MAX / 2 {
            return Err("invalid Rainline cave water time step".into());
        }
        let cave_cell_area = f64::from(self.grid.cell_size).powi(2);
        let rain_m3 = self.catchment_area_m2 * RAIN_M_PER_S * f64::from(dt);
        self.inlet_storage_m3 += rain_m3;
        let first = (self.grid.width - 2) / 2;
        for index in first..first + 2 {
            let share = self.inlet_storage_m3 / (first + 2 - index) as f64;
            let (depth, accepted) = add_volume(
                self.grid.water_depth[index],
                self.inlet_fill_ceiling(index),
                share,
                cave_cell_area,
            );
            self.grid.water_depth[index] = depth;
            self.inlet_storage_m3 -= accepted;
        }
        self.advance_pressure(dt)?;
        self.grid.step(dt);
        self.settle_pressure()?;
        self.tick += 1;
        Ok(rain_m3)
    }

    fn drain_to(&mut self, receiver: WaterReceiver, dt: f32) -> Result<(f32, f64), String> {
        if !receiver.depth_m.is_finite()
            || receiver.depth_m < 0.0
            || !receiver.bed_y_m.is_finite()
            || !receiver.area_m2.is_finite()
            || receiver.area_m2 <= 0.0
        {
            return Err("invalid Rainline cave water receiver".into());
        }
        if self.outlet_has_pressure() {
            return Ok(self.drain_pressurized_surface(receiver, dt));
        }
        let receiver_stage_m = receiver.bed_y_m + receiver.depth_m;
        // The authored sill can stand above both the last cell and the receiver.
        let control_height_m = receiver_stage_m.max(self.outlet_m.y);
        let face_start = (self.grid.height - 1) * self.grid.width;
        let floor = self.grid.bed_height[face_start];
        let max_stage_m = self.grid.water_depth[face_start..]
            .iter()
            .copied()
            .fold(0.0, f32::max)
            + floor;
        if receiver.blocked || max_stage_m <= control_height_m {
            return Ok((receiver.depth_m, 0.0));
        }
        let receiver_ceiling =
            (max_stage_m - receiver.bed_y_m).min(receiver.depth_m + MAX_SURFACE_RISE_PER_TICK_M);
        let capacity_m3 =
            f64::from((receiver_ceiling - receiver.depth_m).max(0.0)) * receiver.area_m2;
        let mut capacity_m3 = (capacity_m3 - self.outlet_storage_m3).max(0.0);
        let cave_cell_area = f64::from(self.grid.cell_size).powi(2);
        for depth in &mut self.grid.water_depth[face_start..] {
            let head_m = (floor + *depth - control_height_m).max(0.0);
            let max_take_m3 = f64::from(head_m.min(*depth)) * cave_cell_area;
            // The open throat is gravity fed and backs up against the downstream head.
            let requested_m3 = f64::from(
                0.42 * CELL_M * head_m.min(*depth) * (2.0 * GRAVITY * head_m).sqrt() * dt,
            );
            let take_m3 = requested_m3.min(capacity_m3).min(max_take_m3);
            let (remaining_depth, removed) = remove_volume(*depth, take_m3, cave_cell_area);
            *depth = remaining_depth;
            self.outlet_storage_m3 += removed;
            capacity_m3 -= removed;
        }

        // Receiving f32 storage rounds down. The remainder stays in the donor's throat.
        let (depth_m, accepted_m3) = add_volume(
            receiver.depth_m,
            receiver_ceiling,
            self.outlet_storage_m3,
            receiver.area_m2,
        );
        self.outlet_storage_m3 -= accepted_m3;
        Ok((depth_m, accepted_m3))
    }

    fn validate_step(&self, balance_error_m3: f64) -> Result<usize, String> {
        if !balance_error_m3.is_finite() || balance_error_m3.abs() > MAX_LEDGER_RESIDUAL_M3 {
            return Err(format!(
                "Rainline cave water ledger failed ({balance_error_m3:+.9} m³)"
            ));
        }
        if let Some((index, depth)) = self
            .grid
            .water_depth
            .iter()
            .enumerate()
            .find(|(_, depth)| !(0.0..=MAX_HYDRAULIC_DEPTH_M).contains(*depth))
        {
            return Err(format!(
                "Rainline cave water depth {depth:.6} m at cell {index} leaves the 0–{MAX_HYDRAULIC_DEPTH_M} m solver range"
            ));
        }
        let mut moving_faces = 0;
        for flux in self.grid.flux_x.iter().chain(&self.grid.flux_z) {
            if !flux.is_finite() {
                return Err("Rainline underground Neptune flux is non-finite".into());
            }
            moving_faces += usize::from(flux.abs() > 1e-5);
        }
        Ok(moving_faces)
    }

    pub fn render(&self) -> Mesh {
        let mut mesh = Mesh::default();
        let (width, height) = (self.grid.width, self.grid.height);
        let across_m = self.half_width_m * 1.65 / width as f32;
        for (z, &station) in self.stations.iter().enumerate() {
            for x in 0..width {
                let i = z * width + x;
                let offset_m = (x as f32 + 0.5 - width as f32 * 0.5) * across_m;
                let mut position = station.floor + station.lateral() * offset_m;
                position.y =
                    (self.grid.surface_elevation(x, z) + 0.009).min(self.visual_ceiling(i));
                let foam = self.grid.foam[i] * 0.45;
                mesh.vertices.push(
                    Vertex::new(position, Vec3::Y, [0.081, 0.115, 0.104], SURFACE)
                        .with_uv(self.grid.water_depth[i], foam),
                );
            }
        }
        for z in 0..height - 1 {
            for x in 0..width - 1 {
                let a = z * width + x;
                let b = a + 1;
                let c = a + width;
                let d = c + 1;
                for triangle in [[a, b, c], [b, d, c]] {
                    if triangle
                        .iter()
                        .all(|&i| self.grid.water_depth[i] > MIN_VISIBLE_DEPTH_M)
                    {
                        mesh.indices.extend(triangle.map(|i| i as u32));
                    }
                }
            }
        }
        mesh
    }
}

fn route_distances(route: &[Vec3]) -> Result<Vec<f32>, String> {
    if !(2..=64).contains(&route.len()) || route.iter().any(|point| !point.is_finite()) {
        return Err("invalid Rainline cave water centreline".into());
    }
    let mut distances = Vec::with_capacity(route.len());
    let mut cumulative = 0.0;
    distances.push(cumulative);
    for pair in route.windows(2) {
        let length = pair[0].xz().distance(pair[1].xz());
        if !(0.05..=72.0).contains(&length) {
            return Err("invalid Rainline cave water centreline interval".into());
        }
        cumulative += length;
        distances.push(cumulative);
    }
    if cumulative > MAX_LONG_CELLS as f32 * CELL_M {
        return Err("Rainline cave water centreline exceeds its length budget".into());
    }
    Ok(distances)
}

fn layout_fits(length: f32, stations: usize) -> bool {
    let nominal_m = stations as f32 * CELL_M;
    (nominal_m * 0.55..=nominal_m * 1.5).contains(&length)
}

fn cave_stations(route: &[Vec3], distances: &[f32], height: usize) -> Vec<Station> {
    let length = distances[route.len() - 1];
    (0..height)
        .map(|z| {
            let station_m = (z as f32 + 0.5) / height as f32 * length;
            let s = distances.partition_point(|&distance| distance <= station_m) - 1;
            let t = (station_m - distances[s]) / (distances[s + 1] - distances[s]);
            let delta = route[s + 1].xz() - route[s].xz();
            Station {
                floor: route[s].lerp(route[s + 1], t),
                forward: Vec3::new(delta.x, 0.0, delta.y).normalize(),
            }
        })
        .collect()
}

fn apply_floor(grid: &mut ShallowWaterGrid, stations: &[Station]) {
    for (row, station) in grid.bed_height.chunks_exact_mut(grid.width).zip(stations) {
        row.fill(station.floor.y);
    }
}

fn add_volume(depth: f32, ceiling: f32, available_m3: f64, area_m2: f64) -> (f32, f64) {
    let initial = f64::from(depth);
    let target = (initial + available_m3 / area_m2).min(f64::from(ceiling));
    if target <= initial {
        return (depth, 0.0);
    }
    let mut stored = target as f32;
    if f64::from(stored) > target {
        stored = stored.next_down();
    }
    // Reconcile the actual depth difference, including the final f64 multiplication.
    let mut accepted = (f64::from(stored) - initial) * area_m2;
    if accepted > available_m3 {
        stored = stored.next_down();
        accepted = (f64::from(stored) - initial) * area_m2;
    }
    (stored, accepted)
}

fn remove_volume(depth: f32, transfer_m3: f64, area_m2: f64) -> (f32, f64) {
    if transfer_m3 <= 0.0 {
        return (depth, 0.0);
    }
    let initial = f64::from(depth);
    let target = (initial - transfer_m3 / area_m2).max(0.0);
    let mut stored = target as f32;
    if f64::from(stored) < target {
        stored = stored.next_up();
    }
    let mut removed = (initial - f64::from(stored)) * area_m2;
    if removed > transfer_m3 {
        stored = stored.next_up();
        removed = (initial - f64::from(stored)) * area_m2;
    }
    (stored, removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route() -> [Vec3; 4] {
        [
            Vec3::new(16.75, 1.7, 43.0),
            Vec3::new(14.0, 1.37, 43.0),
            Vec3::new(7.3, 0.69, 43.0),
            Vec3::new(4.62, 0.32, 42.9),
        ]
    }

    #[test]
    fn neptune_cave_outlet_move_preserves_water_and_reroutes_surface_flux() {
        let mut surface = ShallowWaterGrid::new(18, 25, 0.28, Vec2::new(3.0, 40.0), 0.36);
        let authored = route();
        let mut old = CaveWater::new(&authored, 1.04).unwrap();
        let mut moved = authored;
        moved[3].z += 1.12;
        let mut new = old.retarget(&moved).unwrap();
        assert_eq!(old.checkpoint(), new.checkpoint());
        let mut control = surface.clone();
        let a = old.step(&mut control, 1.0 / 30.0).unwrap();
        let b = new.step(&mut surface, 1.0 / 30.0).unwrap();
        assert_ne!(a.outlet_cell, b.outlet_cell);
        assert!(a.discharged_m3 > 0.0 && b.discharged_m3 > 0.0);
        assert!(b.moving_faces > 0 && b.balance_error_m3.abs() < 1e-5);
        let (changed_faces, max_delta) = new.compare_flux(&old, 1e-7).unwrap();
        assert!(changed_faces > 0 && max_delta > 1e-7);
        control.step(1.0 / 30.0);
        surface.step(1.0 / 30.0);
        assert_ne!(control.flux_z, surface.flux_z);
        let mesh = new.render();
        mesh.validate().unwrap();
        assert!(mesh.vertices.iter().all(|v| v.position[1] < 2.0));

        let bytes = serde_json::to_vec(&new.checkpoint()).unwrap();
        let mut reopened =
            CaveWater::restored(&moved, 1.04, serde_json::from_slice(&bytes).unwrap()).unwrap();
        let mut reopened_surface = surface.clone();
        assert_eq!(
            new.step(&mut surface, 1.0 / 30.0).unwrap(),
            reopened.step(&mut reopened_surface, 1.0 / 30.0).unwrap()
        );
        assert_eq!(new.checkpoint(), reopened.checkpoint());
        assert_eq!(surface, reopened_surface);
    }

    #[test]
    fn closed_surface_outlet_keeps_water_in_the_neptune_cave() {
        let mut cave = CaveWater::new(&route(), 1.04).unwrap();
        let mut surface = ShallowWaterGrid::new(18, 25, 0.28, Vec2::new(3.0, 40.0), 1.0);
        let [x, z] = water_cell(&surface, cave.outlet_m.xz())
            .unwrap()
            .map(|cell| cell as usize);
        surface
            .enable_obstacles()
            .set_cell(x, z, true, 1.0, Vec2::ZERO);
        let surface_before = surface.clone();
        let step = cave.step(&mut surface, 1.0 / 30.0).unwrap();
        assert_eq!(surface, surface_before);
        assert_eq!(step.discharged_m3, 0.0);
        assert!(step.moving_faces > 0);
        assert!((step.storage_after_m3 - step.storage_before_m3 - step.rain_m3).abs() < 1e-5);
    }

    #[test]
    fn water_below_the_exact_portal_sill_cannot_reach_a_lower_receiver() {
        let route = [
            Vec3::new(7.42, 1.60, 42.90),
            Vec3::new(5.04, 0.30, 42.90),
            Vec3::new(4.62, 1.00, 42.90),
        ];
        let mut cave = CaveWater::configured(&route, 1.04, 0.0, INITIAL_FILM_M, 0, None).unwrap();
        let mut surface = ShallowWaterGrid::new(18, 25, 0.28, Vec2::new(3.0, 40.0), 0.02);
        let surface_before = surface.clone();
        let step = cave.step(&mut surface, 1.0 / 30.0).unwrap();
        assert!(step.moving_faces > 0);
        assert_eq!(step.discharged_m3, 0.0);
        assert_eq!(surface, surface_before);
    }

    #[test]
    fn open_cave_backwater_can_rise_above_two_metres_and_reopen() {
        let route = route();
        let mut cave = CaveWater::new(&route, 1.04).unwrap();
        let width = cave.grid.width;
        let count = cave.grid.water_depth.len();
        cave.grid.water_depth[count - width * 3..].fill(1.77);
        // A moving column reaches a deep pool backed by the surface tailwater.
        cave.grid.flux_z[count - width * 2..count - width].fill(2.7);
        let mut surface = ShallowWaterGrid::new(18, 25, 0.28, Vec2::new(3.0, 40.0), 3.5);
        let step = cave.step(&mut surface, 1.0 / 30.0).unwrap();
        assert_eq!(step.tick, 1);
        assert_eq!(step.discharged_m3, 0.0);
        assert!(step.balance_error_m3.abs() < MAX_LEDGER_RESIDUAL_M3);
        assert!(
            cave.grid.water_depth[count - width..]
                .iter()
                .any(|&depth| depth > 2.0)
        );

        let bytes = serde_json::to_vec(&cave.checkpoint()).unwrap();
        let mut reopened =
            CaveWater::restored(&route, 1.04, serde_json::from_slice(&bytes).unwrap()).unwrap();
        assert_eq!(reopened.checkpoint(), cave.checkpoint());
        let mut reopened_surface = surface.clone();
        assert_eq!(
            reopened.step(&mut reopened_surface, 1.0 / 30.0).unwrap(),
            cave.step(&mut surface, 1.0 / 30.0).unwrap()
        );
        assert_eq!(reopened.checkpoint(), cave.checkpoint());
    }
}
