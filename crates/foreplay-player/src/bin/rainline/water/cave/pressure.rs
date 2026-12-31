// SPDX-License-Identifier: MPL-2.0
//! Local storage-head model for closed cave cells. Neptune still solves the
//! free surface; only stored surcharge adds head and moves across wet faces.

use super::{
    CELL_M, CaveWater, GRAVITY, MAX_HYDRAULIC_DEPTH_M, MAX_INLET_DEPTH_M,
    MAX_SURFACE_RISE_PER_TICK_M,
};
use super::{Vec3, WaterReceiver, add_volume, remove_volume};

const MAX_SURCHARGE_HEAD_M: f32 = 1.5;
// A metre of surcharge head occupies 12% of a metre of open-cell storage.
const COMPLIANCE: f64 = 0.12;
const VOLUME_EPSILON_M3: f64 = 1e-9;
const MAX_RELIEF_CELLS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CavePressureConfig {
    pub headroom_m: f32,
    pub initial_surcharge_m3: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct CavePressureStats {
    pub storage_m3: f64,
    /// Maximum surcharge head above the local crown, in metres of water.
    pub max_head_m: f32,
    pub moving_faces: usize,
}

#[derive(Clone, Debug)]
pub(super) struct Pressure {
    roof_depth_m: Vec<Option<f32>>,
    surcharge_m3: Vec<f64>,
    // The nominal authored crown can initialize a route before a native mesh
    // is available. A first native sample replaces only this provisional seed.
    initial_seed: Option<(f64, f32)>,
    moving_faces: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum Face {
    Inlet,
    Outlet,
}

impl CaveWater {
    pub(super) fn with_pressure(
        mut self,
        config: Option<CavePressureConfig>,
        initialize: bool,
    ) -> Result<Self, String> {
        let Some(config) = config else {
            if self.pressure.is_some() {
                return Err("a Rainline cave edit cannot detach its hydraulic roof".into());
            }
            return Ok(self);
        };
        if !(0.05..=MAX_HYDRAULIC_DEPTH_M).contains(&config.headroom_m)
            || !config.initial_surcharge_m3.is_finite()
            || config.initial_surcharge_m3 < 0.0
        {
            return Err("invalid Rainline cave crown or initial surcharge".into());
        }
        if self.pressure.is_none() {
            let count = self.grid.water_depth.len();
            self.pressure = Some(Pressure {
                roof_depth_m: vec![Some(config.headroom_m); count],
                surcharge_m3: vec![0.0; count],
                initial_seed: None,
                moving_faces: 0,
            });
        }
        if initialize && config.initial_surcharge_m3 > 0.0 {
            let seed_depth = self.grid.water_depth[0];
            self.seed_pressure(config.initial_surcharge_m3)?;
            self.pressure.as_mut().unwrap().initial_seed =
                Some((config.initial_surcharge_m3, seed_depth));
        }
        Ok(self)
    }

    pub(in crate::rainline::water) fn sample_roof(
        &mut self,
        mut roof_y_at: impl FnMut(Vec3) -> Option<f32>,
    ) -> Result<(), String> {
        let Some(pressure) = &mut self.pressure else {
            return Ok(());
        };
        let width = self.grid.width;
        let across_m = self.half_width_m * 1.65 / width as f32;
        for (z, station) in self.stations.iter().enumerate() {
            for x in 0..width {
                let across = (x as f32 + 0.5 - width as f32 * 0.5) * across_m;
                let floor = station.floor + station.lateral() * across;
                let depth = roof_y_at(floor).map(|roof| roof - floor.y);
                if depth.is_some_and(|value| !(0.05..=MAX_HYDRAULIC_DEPTH_M).contains(&value)) {
                    return Err(
                        "Rainline sampled cave roof leaves the hydraulic depth range".into(),
                    );
                }
                pressure.roof_depth_m[z * width + x] = depth;
            }
        }
        if let Some((surcharge_m3, original_depth)) = pressure.initial_seed.take() {
            self.grid.water_depth.fill(original_depth);
            pressure.surcharge_m3.fill(0.0);
            self.seed_pressure(surcharge_m3)?;
        }
        self.settle_pressure()
    }

    fn seed_pressure(&mut self, surcharge_m3: f64) -> Result<(), String> {
        let capacity = self.surcharge_capacity_m3(MAX_SURCHARGE_HEAD_M);
        let Some(pressure) = &mut self.pressure else {
            return Err("Rainline cave pressure seed requires a hydraulic roof".into());
        };
        let width = self.grid.width;
        let quarter = self.grid.height / 4;
        let core = quarter * width..(self.grid.height - quarter) * width;
        let cells = core
            .clone()
            .filter(|&index| pressure.roof_depth_m[index].is_some())
            .count();
        if cells == 0 || surcharge_m3 > cells as f64 * capacity {
            return Err("Rainline initial cave surcharge exceeds its sealed core capacity".into());
        }
        for index in core {
            if let Some(roof) = pressure.roof_depth_m[index] {
                self.grid.water_depth[index] = roof;
                pressure.surcharge_m3[index] = surcharge_m3 / cells as f64;
            }
        }
        Ok(())
    }

    pub(in crate::rainline::water) fn pressure_stats(&self) -> CavePressureStats {
        let Some(pressure) = &self.pressure else {
            return CavePressureStats::default();
        };
        let compliance_area = COMPLIANCE * self.cell_area_m2();
        CavePressureStats {
            storage_m3: self.pressure_volume_m3(),
            max_head_m: (pressure.surcharge_m3.iter().copied().fold(0.0, f64::max)
                / compliance_area) as f32,
            moving_faces: pressure.moving_faces,
        }
    }

    pub(super) fn pressure_volume_m3(&self) -> f64 {
        self.pressure
            .as_ref()
            .map_or(0.0, |pressure| pressure.surcharge_m3.iter().sum())
    }

    pub(super) fn same_pressure_state(&self, other: &Self) -> bool {
        match (&self.pressure, &other.pressure) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.roof_depth_m == b.roof_depth_m && a.surcharge_m3 == b.surcharge_m3
            }
            _ => false,
        }
    }

    pub(super) fn pressure_checkpoint(&self) -> Vec<f64> {
        self.pressure
            .as_ref()
            .filter(|pressure| pressure.surcharge_m3.iter().any(|&value| value > 0.0))
            .map(|pressure| pressure.surcharge_m3.clone())
            .unwrap_or_default()
    }

    pub(super) fn restore_pressure(&mut self, surcharge_m3: Vec<f64>) -> Result<(), String> {
        if surcharge_m3.is_empty() {
            return Ok(());
        }
        let capacity = self.surcharge_capacity_m3(MAX_SURCHARGE_HEAD_M) + VOLUME_EPSILON_M3;
        let pressure = self
            .pressure
            .as_mut()
            .ok_or("Rainline cave pressure checkpoint requires an authored hydraulic roof")?;
        if surcharge_m3.len() != pressure.surcharge_m3.len()
            || surcharge_m3
                .iter()
                .any(|volume| !(0.0..=capacity).contains(volume))
        {
            return Err("invalid Rainline cave surcharge checkpoint".into());
        }
        pressure.surcharge_m3 = surcharge_m3;
        Ok(())
    }

    fn cell_area_m2(&self) -> f64 {
        f64::from(self.grid.cell_size).powi(2)
    }

    fn roof(&self, index: usize) -> Option<f32> {
        self.pressure.as_ref()?.roof_depth_m[index]
    }

    fn surcharge(&self, index: usize) -> f64 {
        self.pressure
            .as_ref()
            .map_or(0.0, |pressure| pressure.surcharge_m3[index])
    }

    fn surcharge_capacity_m3(&self, head_m: f32) -> f64 {
        f64::from(head_m.clamp(0.0, MAX_SURCHARGE_HEAD_M)) * COMPLIANCE * self.cell_area_m2()
    }

    pub(super) fn inlet_fill_ceiling(&self, index: usize) -> f32 {
        self.roof(index)
            .unwrap_or(MAX_HYDRAULIC_DEPTH_M)
            .min(MAX_INLET_DEPTH_M)
    }

    pub(super) fn visual_ceiling(&self, index: usize) -> f32 {
        self.roof(index).map_or(f32::INFINITY, |depth| {
            self.grid.bed_height[index] + depth - 0.001
        })
    }

    fn stage(&self, index: usize) -> f32 {
        self.grid.bed_height[index]
            + self.grid.water_depth[index]
            + (self.surcharge(index) / (COMPLIANCE * self.cell_area_m2())) as f32
    }

    fn storage_below(&self, index: usize, ceiling_y_m: f32) -> (f32, f64) {
        let head_m = ceiling_y_m - self.grid.bed_height[index];
        let roof = self.roof(index);
        let liquid_ceiling = head_m.clamp(0.0, roof.unwrap_or(MAX_HYDRAULIC_DEPTH_M));
        let pressure_ceiling = roof.map_or(0.0, |depth| self.surcharge_capacity_m3(head_m - depth));
        (liquid_ceiling, pressure_ceiling)
    }

    fn credit_capacity_m3(&self, index: usize, ceiling_y_m: f32) -> f64 {
        let (depth_m, pressure_m3) = self.storage_below(index, ceiling_y_m);
        (f64::from(depth_m) - f64::from(self.grid.water_depth[index])).max(0.0)
            * self.cell_area_m2()
            + (pressure_m3 - self.surcharge(index)).max(0.0)
    }

    fn debit_capacity_m3(&self, index: usize, floor_y_m: f32) -> f64 {
        let (depth_m, pressure_m3) = self.storage_below(index, floor_y_m);
        (f64::from(self.grid.water_depth[index]) - f64::from(depth_m)).max(0.0)
            * self.cell_area_m2()
            + (self.surcharge(index) - pressure_m3).max(0.0)
    }

    fn credit(&mut self, index: usize, volume_m3: f64, ceiling_y_m: f32) -> f64 {
        let roof = self.roof(index);
        let (ceiling_m, held_pressure_m3) = self.storage_below(index, ceiling_y_m);
        let (depth, liquid_credit) = add_volume(
            self.grid.water_depth[index],
            ceiling_m,
            volume_m3,
            self.cell_area_m2(),
        );
        self.grid.water_depth[index] = depth;
        if let Some(pressure) = &mut self.pressure
            && roof.is_some_and(|roof| depth >= roof)
        {
            let held = &mut pressure.surcharge_m3[index];
            let pressure_credit =
                (volume_m3 - liquid_credit).min((held_pressure_m3 - *held).max(0.0));
            *held += pressure_credit;
            liquid_credit + pressure_credit
        } else {
            liquid_credit
        }
    }

    fn debit(&mut self, index: usize, volume_m3: f64, floor_y_m: f32) -> f64 {
        let volume_m3 = volume_m3.min(self.debit_capacity_m3(index, floor_y_m));
        let (_, held_pressure_m3) = self.storage_below(index, floor_y_m);
        let mut pressure_debit = 0.0;
        if let Some(pressure) = &mut self.pressure {
            let held = &mut pressure.surcharge_m3[index];
            pressure_debit = volume_m3.min((*held - held_pressure_m3).max(0.0));
            *held -= pressure_debit;
        }
        let (depth, liquid_debit) = remove_volume(
            self.grid.water_depth[index],
            volume_m3 - pressure_debit,
            self.cell_area_m2(),
        );
        self.grid.water_depth[index] = depth;
        liquid_debit + pressure_debit
    }

    pub(super) fn settle_pressure(&mut self) -> Result<(), String> {
        if self.pressure.is_none() {
            return Ok(());
        }
        self.normalize_cells();
        let capacity = self.surcharge_capacity_m3(MAX_SURCHARGE_HEAD_M);
        let depth_quantum_m3 = f64::from(MAX_HYDRAULIC_DEPTH_M.next_up() - MAX_HYDRAULIC_DEPTH_M)
            * self.cell_area_m2();
        let count = self.grid.water_depth.len();
        let mut relieved = false;
        for index in 0..count {
            let local_capacity = if self.roof(index).is_some() {
                capacity
            } else {
                0.0
            };
            let overflow = self.surcharge(index) - local_capacity;
            if overflow <= 0.0 {
                continue;
            }
            let ceiling_y_m = self.grid.bed_height[index]
                + self.roof(index).unwrap_or(MAX_HYDRAULIC_DEPTH_M)
                + if local_capacity > 0.0 {
                    MAX_SURCHARGE_HEAD_M
                } else {
                    0.0
                };
            let left = self.route_relief(index, overflow, ceiling_y_m);
            if left > depth_quantum_m3 {
                return Err(format!(
                    "Rainline cave surcharge at cell {index} leaves the bounded crown capacity ({left:.9e} m³)"
                ));
            }
            // An open-cell f32 column may be unable to represent the final
            // increment. Queue that quantum in the exact inlet reservoir.
            self.inlet_storage_m3 += left;
            self.pressure.as_mut().unwrap().surcharge_m3[index] = local_capacity;
            relieved = true;
        }
        if relieved {
            self.normalize_cells();
        }
        Ok(())
    }

    fn normalize_cells(&mut self) {
        let area = self.cell_area_m2();
        for index in 0..self.grid.water_depth.len() {
            let ceiling = self.roof(index).unwrap_or(MAX_HYDRAULIC_DEPTH_M);
            let depth = &mut self.grid.water_depth[index];
            let stored = &mut self.pressure.as_mut().unwrap().surcharge_m3[index];
            if *depth > ceiling {
                *stored += (f64::from(*depth) - f64::from(ceiling)) * area;
                *depth = ceiling;
            }
            if *stored > 0.0 && *depth < ceiling {
                let (new_depth, received) = add_volume(*depth, ceiling, *stored, area);
                *depth = new_depth;
                *stored -= received;
            }
        }
    }

    fn route_relief(&mut self, source: usize, mut left: f64, ceiling_y_m: f32) -> f64 {
        // Neptune's open-water step can overshoot a newly saturated row.
        // Return that water to bounded, connected space before publishing.
        let width = self.grid.width;
        let count = self.grid.water_depth.len();
        let mut visited = [usize::MAX; MAX_RELIEF_CELLS];
        visited[0] = source;
        let mut accepted = 1;
        for item in 0..MAX_RELIEF_CELLS {
            if item == accepted || left <= VOLUME_EPSILON_M3 {
                break;
            }
            let index = visited[item];
            let neighbors = [
                (index % width != 0).then(|| index - 1),
                (index % width + 1 != width).then(|| index + 1),
                (index >= width).then(|| index - width),
                (index + width < count).then(|| index + width),
            ];
            for neighbor in neighbors.into_iter().flatten() {
                if accepted == MAX_RELIEF_CELLS {
                    break;
                }
                if self.grid.bed_height[neighbor] >= ceiling_y_m
                    || visited[..accepted].contains(&neighbor)
                {
                    continue;
                }
                visited[accepted] = neighbor;
                accepted += 1;
                left -= self.credit(neighbor, left, ceiling_y_m);
            }
        }
        left
    }

    pub(super) fn advance_pressure(&mut self, dt: f32) -> Result<(), String> {
        let Some(pressure) = &mut self.pressure else {
            return Ok(());
        };
        pressure.initial_seed = None;
        self.settle_pressure()?;
        if !self
            .pressure
            .as_ref()
            .unwrap()
            .surcharge_m3
            .iter()
            .any(|&volume| volume > VOLUME_EPSILON_M3)
        {
            self.pressure.as_mut().unwrap().moving_faces = 0;
            return Ok(());
        }
        let width = self.grid.width;
        let count = self.grid.water_depth.len();
        let mut moving_faces = 0;
        for index in 0..count {
            if index % width + 1 < width {
                moving_faces += usize::from(self.pressure_face(index, index + 1, dt));
            }
            if index + width < count {
                moving_faces += usize::from(self.pressure_face(index, index + width, dt));
            }
        }
        self.pressure.as_mut().unwrap().moving_faces = moving_faces;
        Ok(())
    }

    fn pressure_face(&mut self, a: usize, b: usize, dt: f32) -> bool {
        let (source, target) = if self.stage(a) >= self.stage(b) {
            (a, b)
        } else {
            (b, a)
        };
        let held_m3 = self.surcharge(source);
        if held_m3 <= VOLUME_EPSILON_M3 {
            return false;
        }
        let source_y_m = self.stage(source);
        let sill_y_m = self.stage(target).max(self.grid.bed_height[target]);
        let head_m = source_y_m - sill_y_m;
        if head_m <= 0.0 {
            return false;
        }
        // Limit the explicit update to one quarter of the head difference
        // in source compliance, before capping by the target's storage.
        let requested = throat_volume(head_m, self.grid.water_depth[source], CELL_M, dt)
            .min(COMPLIANCE * self.cell_area_m2() * f64::from(head_m) * 0.25)
            .min(held_m3);
        let transferred = self.credit(target, requested, source_y_m);
        self.pressure.as_mut().unwrap().surcharge_m3[source] -= transferred;
        transferred > VOLUME_EPSILON_M3
    }

    fn boundary_index(&self, face: Face) -> usize {
        match face {
            Face::Inlet => self.grid.width / 2,
            Face::Outlet => (self.grid.height - 1) * self.grid.width + self.grid.width / 2,
        }
    }

    fn throat_indices(&self, face: Face) -> std::ops::Range<usize> {
        let first = self.boundary_index(face) - self.grid.width / 2;
        first..first + self.grid.width
    }

    fn boundary_sill(&self, face: Face) -> f32 {
        match face {
            Face::Inlet => self.stations[0].floor.y,
            Face::Outlet => self.outlet_m.y,
        }
    }

    fn boundary_capacity_m3(&self, face: Face, ceiling_m: f32) -> f64 {
        if ceiling_m <= self.boundary_sill(face) {
            return 0.0;
        }
        let pending = match face {
            Face::Inlet => self.inlet_storage_m3,
            Face::Outlet => self.outlet_storage_m3,
        };
        (self.credit_capacity_m3(self.boundary_index(face), ceiling_m) - pending).max(0.0)
    }

    fn quote_boundary_m3(&self, face: Face, receiver_stage_m: f32, opening_m: f32, dt: f32) -> f64 {
        let sill_m = receiver_stage_m.max(self.boundary_sill(face));
        let across = opening_m.min(self.grid.width as f32 * CELL_M) / self.grid.width as f32;
        self.throat_indices(face)
            .map(|i| {
                throat_volume(self.stage(i) - sill_m, self.grid.water_depth[i], across, dt)
                    .min(self.debit_capacity_m3(i, sill_m))
            })
            .sum()
    }

    fn take_boundary_m3(&mut self, face: Face, limit_m3: f64, receiver_stage_m: f32) -> f64 {
        let sill_y_m = receiver_stage_m.max(self.boundary_sill(face));
        let mut remaining = limit_m3;
        for index in self.throat_indices(face) {
            if remaining <= 0.0 {
                break;
            }
            remaining -= self.debit(index, remaining, sill_y_m);
        }
        limit_m3 - remaining
    }

    fn receive_boundary_m3(&mut self, face: Face, volume_m3: f64, ceiling_m: f32) -> f64 {
        let accepted = volume_m3.min(self.boundary_capacity_m3(face, ceiling_m));
        let pending = match face {
            Face::Inlet => self.inlet_storage_m3,
            Face::Outlet => self.outlet_storage_m3,
        };
        let index = self.boundary_index(face);
        let stored = self.credit(index, pending + accepted, ceiling_m);
        let residual = pending + accepted - stored;
        match face {
            Face::Inlet => self.inlet_storage_m3 = residual,
            Face::Outlet => self.outlet_storage_m3 = residual,
        }
        accepted
    }

    pub(super) fn inlet_stage_m(&self) -> f32 {
        self.stage(self.boundary_index(Face::Inlet))
    }

    pub(super) fn outlet_stage_m(&self) -> f32 {
        self.throat_indices(Face::Outlet)
            .map(|i| self.stage(i))
            .fold(f32::NEG_INFINITY, f32::max)
    }

    pub(super) fn outlet_has_pressure(&self) -> bool {
        self.throat_indices(Face::Outlet)
            .any(|index| self.surcharge(index) > VOLUME_EPSILON_M3)
    }

    pub(super) fn outlet_receive_stage_m(&self) -> f32 {
        self.stage(self.boundary_index(Face::Outlet))
    }

    pub(super) fn inlet_capacity_m3(&self, ceiling_m: f32) -> f64 {
        self.boundary_capacity_m3(Face::Inlet, ceiling_m)
    }

    pub(super) fn outlet_capacity_m3(&self, ceiling_m: f32) -> f64 {
        self.boundary_capacity_m3(Face::Outlet, ceiling_m)
    }

    pub(super) fn quote_outlet_m3(&self, receiver_stage_m: f32, opening_m: f32, dt: f32) -> f64 {
        self.quote_boundary_m3(Face::Outlet, receiver_stage_m, opening_m, dt)
    }

    pub(super) fn quote_inlet_m3(&self, receiver_stage_m: f32, opening_m: f32, dt: f32) -> f64 {
        self.quote_boundary_m3(Face::Inlet, receiver_stage_m, opening_m, dt)
    }

    pub(super) fn take_outlet_m3(&mut self, limit_m3: f64, receiver_stage_m: f32) -> f64 {
        self.take_boundary_m3(Face::Outlet, limit_m3, receiver_stage_m)
    }

    pub(super) fn take_inlet_m3(&mut self, limit_m3: f64, receiver_stage_m: f32) -> f64 {
        self.take_boundary_m3(Face::Inlet, limit_m3, receiver_stage_m)
    }

    pub(super) fn receive_inlet_m3(&mut self, volume_m3: f64, ceiling_m: f32) -> f64 {
        self.receive_boundary_m3(Face::Inlet, volume_m3, ceiling_m)
    }

    pub(super) fn receive_outlet_m3(&mut self, volume_m3: f64, ceiling_m: f32) -> f64 {
        self.receive_boundary_m3(Face::Outlet, volume_m3, ceiling_m)
    }

    pub(super) fn drain_pressurized_surface(
        &mut self,
        receiver: WaterReceiver,
        dt: f32,
    ) -> (f32, f64) {
        let stage_y_m = receiver.bed_y_m + receiver.depth_m;
        let sill_y_m = stage_y_m.max(self.outlet_m.y);
        let donor_y_m = self.outlet_stage_m();
        if receiver.blocked || donor_y_m <= sill_y_m {
            return (receiver.depth_m, 0.0);
        }
        let ceiling =
            (donor_y_m - receiver.bed_y_m).min(receiver.depth_m + MAX_SURFACE_RISE_PER_TICK_M);
        let available = f64::from(ceiling - receiver.depth_m) * receiver.area_m2;
        let requested = self
            .quote_outlet_m3(sill_y_m, self.grid.width as f32 * CELL_M, dt)
            .min((available - self.outlet_storage_m3).max(0.0));
        let removed = self.take_outlet_m3(requested, sill_y_m);
        self.outlet_storage_m3 += removed;
        let (depth, accepted) = add_volume(
            receiver.depth_m,
            ceiling,
            self.outlet_storage_m3,
            receiver.area_m2,
        );
        self.outlet_storage_m3 -= accepted;
        (depth, accepted)
    }
}

fn throat_volume(head_m: f32, local_depth_m: f32, opening_m: f32, dt: f32) -> f64 {
    if head_m <= 0.0 {
        return 0.0;
    }
    f64::from(0.42 * opening_m * head_m.min(local_depth_m) * (2.0 * GRAVITY * head_m).sqrt() * dt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rainline::water::cave::CaveWaterCheckpoint;

    fn route() -> [Vec3; 4] {
        [
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, 1.12),
            Vec3::new(0.0, 1.4, 1.68),
            Vec3::new(0.0, 1.4, 3.36),
        ]
    }

    fn model(config: Option<CavePressureConfig>, initialize: bool) -> CaveWater {
        CaveWater::configured(&route(), 0.34, 0.0, 0.04, 0, None)
            .unwrap()
            .with_pressure(config, initialize)
            .unwrap()
    }

    #[test]
    fn surcharge_crosses_a_native_grid_sill_above_the_geometric_water_level() {
        let config = CavePressureConfig {
            headroom_m: 0.55,
            initial_surcharge_m3: 0.0,
        };
        let mut cave = model(Some(config), true);
        cave.sample_roof(|floor| Some(floor.y + 0.64)).unwrap();
        let width = cave.grid.width;
        let target = (1..cave.grid.height)
            .map(|row| row * width)
            .find(|&i| cave.grid.bed_height[i] - cave.grid.bed_height[i - width] > 0.60)
            .unwrap();
        let source = target - width;
        cave.grid.water_depth[source] = cave.roof(source).unwrap();
        // Use an actual rising sill above the native crown in this lane.
        let geometric_stage = cave.stage(source);
        assert!(geometric_stage < cave.grid.bed_height[target]);
        let held = cave.surcharge_capacity_m3(0.9);
        cave.pressure.as_mut().unwrap().surcharge_m3[source] = held;
        assert!(cave.stage(source) > cave.stage(target));
        let mass = cave.volume_m3();
        let original_target = cave.grid.water_depth[target];
        let mut control = cave.clone();
        control.pressure.as_mut().unwrap().surcharge_m3[source] = 0.0;
        assert!(!control.pressure_face(source, target, 1.0 / 30.0));
        assert_eq!(control.grid.water_depth[target], original_target);
        assert!(cave.pressure_face(source, target, 1.0 / 30.0));
        assert!(cave.grid.water_depth[target] > original_target);
        assert!(cave.surcharge(source) < held);
        assert!((cave.volume_m3() - mass).abs() < 1e-12);
        let mesh = cave.render();
        assert!(
            mesh.vertices
                .iter()
                .enumerate()
                .all(|(index, vertex)| { vertex.position[1] <= cave.visual_ceiling(index) })
        );
    }

    #[test]
    fn native_measured_crown_precharge_and_legacy_checkpoints_conserve_water() {
        let config = CavePressureConfig {
            headroom_m: 0.55,
            initial_surcharge_m3: 0.06,
        };
        let mut cave = model(Some(config), true);
        let native_roof = |floor: Vec3| (0.4..3.0).contains(&floor.z).then_some(floor.y + 0.76);
        cave.sample_roof(native_roof).unwrap();
        let seeded = cave.pressure_stats();
        assert!((seeded.storage_m3 - config.initial_surcharge_m3).abs() < 1e-12);
        assert!(seeded.max_head_m > 0.1 && seeded.max_head_m < MAX_SURCHARGE_HEAD_M);

        let mut moving_faces = 0;
        for _ in 0..12 {
            let before = cave.volume_m3();
            let rain = cave.advance_local(1.0 / 30.0).unwrap();
            cave.validate_step(cave.volume_m3() - before - rain)
                .unwrap();
            moving_faces += cave.pressure_stats().moving_faces;
        }
        assert!(moving_faces > 0);

        let serialized = serde_json::to_string(&cave.checkpoint()).unwrap();
        assert!(serialized.contains("\"surcharge_m3\""));
        let decoded = serde_json::from_str::<CaveWaterCheckpoint>(&serialized).unwrap();
        let mut fresh = model(Some(config), false).with_checkpoint(decoded).unwrap();
        fresh.sample_roof(native_roof).unwrap();
        assert_eq!(fresh.checkpoint(), cave.checkpoint());
        cave.advance_local(1.0 / 30.0).unwrap();
        fresh.advance_local(1.0 / 30.0).unwrap();
        assert_eq!(fresh.checkpoint(), cave.checkpoint());

        let legacy = serde_json::to_string(&model(None, false).checkpoint()).unwrap();
        assert!(!legacy.contains("surcharge_m3"));
        let legacy_state = serde_json::from_str::<CaveWaterCheckpoint>(&legacy).unwrap();
        let mut migrated = model(Some(config), false)
            .with_checkpoint(legacy_state)
            .unwrap();
        migrated.sample_roof(native_roof).unwrap();
        assert_eq!(migrated.pressure_stats().storage_m3, 0.0);
        assert_eq!(
            serde_json::to_string(&migrated.checkpoint()).unwrap(),
            legacy
        );
    }

    #[test]
    fn unrepresentable_relief_waits_in_the_persisted_inlet_reservoir() {
        let config = CavePressureConfig {
            headroom_m: 0.55,
            initial_surcharge_m3: 0.0,
        };
        let make = || {
            CaveWater::configured(&[Vec3::ZERO, Vec3::Z * 3.36], 0.34, 0.0, 0.04, 0, None)
                .unwrap()
                .with_pressure(Some(config), false)
                .unwrap()
        };
        let mut cave = make();
        let area = cave.cell_area_m2();
        let quantum = f64::from(MAX_HYDRAULIC_DEPTH_M.next_up() - MAX_HYDRAULIC_DEPTH_M) * area;
        let cap = cave.surcharge_capacity_m3(MAX_SURCHARGE_HEAD_M);
        cave.grid.water_depth.fill(config.headroom_m);
        cave.pressure.as_mut().unwrap().surcharge_m3.fill(cap);
        // Every neighbor is at its physical ceiling and has no usable storage.
        // An unresolved sub-f32 increment used to abort and repeat this tick.
        let source = cave.grid.width;
        cave.pressure.as_mut().unwrap().surcharge_m3[source] += quantum * 0.25;
        let before = cave.volume_m3();
        cave.settle_pressure().unwrap();
        assert_eq!(cave.surcharge(source), cap);
        assert!(cave.inlet_storage_m3 > VOLUME_EPSILON_M3);
        assert!((cave.inlet_storage_m3 - quantum * 0.25).abs() < 1e-15);
        assert!((cave.volume_m3() - before).abs() < 1e-12);
        let state = serde_json::to_vec(&cave.checkpoint()).unwrap();
        let mut reopened = make()
            .with_checkpoint(serde_json::from_slice(&state).unwrap())
            .unwrap();
        assert_eq!(reopened.checkpoint(), cave.checkpoint());
        reopened.advance_local(1.0 / 30.0).unwrap();
        cave.advance_local(1.0 / 30.0).unwrap();
        assert_eq!(reopened.checkpoint(), cave.checkpoint());

        reopened.pressure.as_mut().unwrap().surcharge_m3[source] += quantum * 4.0;
        let err = reopened.settle_pressure().unwrap_err();
        assert!(err.contains("bounded crown capacity") && err.contains("e-"));
    }

    #[test]
    fn tailwater_backs_up_a_pressurized_outlet_and_low_tailwater_preserves_mass() {
        let config = CavePressureConfig {
            headroom_m: 0.7,
            initial_surcharge_m3: 0.0,
        };
        let mut cave = model(Some(config), true);
        let index = cave.boundary_index(Face::Outlet);
        cave.grid.water_depth[index] = cave.roof(index).unwrap();
        cave.pressure.as_mut().unwrap().surcharge_m3[index] = cave.surcharge_capacity_m3(0.8);
        let volume = cave.volume_m3();
        let mut receiver = WaterReceiver {
            depth_m: 0.15,
            bed_y_m: cave.outlet_stage_m() + 0.01,
            area_m2: 0.25,
            blocked: false,
        };
        assert_eq!(
            cave.drain_to(receiver, 1.0 / 30.0).unwrap(),
            (receiver.depth_m, 0.0)
        );
        assert_eq!(cave.volume_m3(), volume);
        // The lower tailwater is still above the geometric crown.
        receiver.bed_y_m = cave.grid.bed_height[index] + 0.72;
        let (depth, discharged) = cave.drain_to(receiver, 1.0 / 30.0).unwrap();
        assert!(discharged > 0.0 && depth > receiver.depth_m);
        assert!((cave.volume_m3() + discharged - volume).abs() < 1e-12);
    }

    #[test]
    fn bounded_pressure_transfers_between_confined_routes_and_can_reverse() {
        let donor_config = CavePressureConfig {
            headroom_m: 0.7,
            initial_surcharge_m3: 0.0,
        };
        let receiver_config = CavePressureConfig {
            headroom_m: 2.25,
            initial_surcharge_m3: 0.0,
        };
        let mut donor = model(Some(donor_config), true);
        let mut receiver = model(Some(receiver_config), true);
        let outlet = donor.boundary_index(Face::Outlet);
        let inlet = receiver.boundary_index(Face::Inlet);
        donor.grid.water_depth[outlet] = donor.roof(outlet).unwrap();
        receiver.grid.water_depth[inlet] = receiver.roof(inlet).unwrap();
        assert!(donor.outlet_stage_m() < receiver.inlet_stage_m());
        assert_eq!(
            donor.quote_outlet_m3(receiver.inlet_stage_m(), 0.28, 1.0 / 30.0),
            0.0
        );
        donor.pressure.as_mut().unwrap().surcharge_m3[outlet] = donor.surcharge_capacity_m3(0.9);
        let donor_stage = donor.outlet_stage_m();
        let receiving_stage = receiver.inlet_stage_m();
        let before = donor.volume_m3() + receiver.volume_m3();
        let quote = donor
            .quote_outlet_m3(receiving_stage, 0.28, 1.0 / 30.0)
            .min(receiver.inlet_capacity_m3(donor_stage));
        let sent = donor.take_outlet_m3(quote, receiving_stage);
        assert!(sent > 0.0);
        assert_eq!(receiver.receive_inlet_m3(sent, donor_stage), sent);
        assert!(receiver.pressure_stats().max_head_m > 0.0);
        assert!((donor.volume_m3() + receiver.volume_m3() - before).abs() < 1e-12);

        receiver.pressure.as_mut().unwrap().surcharge_m3[inlet] =
            receiver.surcharge_capacity_m3(1.4);
        let donor_stage = donor.outlet_receive_stage_m();
        let receiving_stage = receiver.inlet_stage_m();
        let before = donor.volume_m3() + receiver.volume_m3();
        let quote = receiver
            .quote_inlet_m3(donor_stage, 0.28, 1.0 / 30.0)
            .min(donor.outlet_capacity_m3(receiving_stage));
        let backed_up = receiver.take_inlet_m3(quote, donor_stage);
        assert!(backed_up > 0.0);
        assert_eq!(
            donor.receive_outlet_m3(backed_up, receiving_stage),
            backed_up
        );
        assert!((donor.volume_m3() + receiver.volume_m3() - before).abs() < 1e-12);
    }
}
