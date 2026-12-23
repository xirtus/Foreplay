// SPDX-License-Identifier: MPL-2.0
//! Explicit handoff from an authored road outlet into an owned Neptune grid cell.

use bevy_math::Vec2;
use foreplay_terrain::roads::surface_state::RoadSurfaceState;
use neptune::ShallowWaterGrid;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoadNeptuneGridSpec {
    pub dimensions: [u32; 2],
    /// Minimum corner of the receiving grid, in world-space meters.
    pub origin_xz_m: [f32; 2],
    pub cell_size_m: f32,
    pub bed_y_m: f32,
    pub initial_depth_m: f32,
    pub max_depth_m: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct RoadNeptuneReceipt {
    pub outlet_index: usize,
    pub owned_cell: [u32; 2],
    pub previous_depth_m: f32,
    pub depth_m: f32,
    pub accepted_m3: f64,
    pub remaining_m3: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoadNeptuneGridSnapshot {
    pub spec: RoadNeptuneGridSpec,
    pub depths_m: Vec<f32>,
}

/// A bounded, explicitly configured receiving basin. An existing scene water
/// owner can instead pass its own grid to [`transfer_road_outlet_to_neptune`].
#[derive(Debug)]
pub struct RoadNeptuneReceiver {
    grid: ShallowWaterGrid,
    spec: RoadNeptuneGridSpec,
}

impl RoadNeptuneReceiver {
    pub fn new(spec: RoadNeptuneGridSpec) -> Result<Self, String> {
        let [width, height] = spec.dimensions;
        if width < 2
            || height < 2
            || u64::from(width) * u64::from(height) > 65_536
            || !Vec2::from_array(spec.origin_xz_m).is_finite()
            || !(0.01..=100.0).contains(&spec.cell_size_m)
            || !spec.bed_y_m.is_finite()
            || !(0.0..=500.0).contains(&spec.max_depth_m)
            || !(0.0..=spec.max_depth_m).contains(&spec.initial_depth_m)
        {
            return Err("invalid bounded Neptune road receiver grid".into());
        }
        let mut grid = ShallowWaterGrid::new(
            width as usize,
            height as usize,
            spec.cell_size_m,
            Vec2::from_array(spec.origin_xz_m),
            spec.initial_depth_m,
        );
        grid.bed_height.fill(spec.bed_y_m);
        Ok(Self { grid, spec })
    }

    pub fn restore(snapshot: RoadNeptuneGridSnapshot) -> Result<Self, String> {
        let mut receiver = Self::new(snapshot.spec)?;
        if snapshot.depths_m.len() != receiver.grid.water_depth.len()
            || snapshot
                .depths_m
                .iter()
                .any(|depth| !(0.0..=snapshot.spec.max_depth_m).contains(depth))
        {
            return Err("invalid Neptune receiver depth checkpoint".into());
        }
        receiver.grid.water_depth = snapshot.depths_m;
        Ok(receiver)
    }

    pub fn snapshot(&self) -> RoadNeptuneGridSnapshot {
        RoadNeptuneGridSnapshot {
            spec: self.spec,
            depths_m: self.grid.water_depth.clone(),
        }
    }

    pub fn grid(&self) -> &ShallowWaterGrid {
        &self.grid
    }

    pub fn transfer_outlet(
        &mut self,
        state: &mut RoadSurfaceState,
        outlet_index: usize,
        owned_cell: [u32; 2],
    ) -> Result<RoadNeptuneReceipt, String> {
        transfer_road_outlet_to_neptune(
            state,
            outlet_index,
            &mut self.grid,
            owned_cell,
            self.spec.max_depth_m,
        )
    }
}

/// Transfer pending road runoff to one exact receiver cell. Unlike a visual
/// splash, it increments the owned grid's stored depth and debits the road by
/// the actual quantized volume accepted. Everything beyond capacity queues at
/// the road outlet. A coordinate that points outside the named cell fails.
pub fn transfer_road_outlet_to_neptune(
    state: &mut RoadSurfaceState,
    outlet_index: usize,
    grid: &mut ShallowWaterGrid,
    owned_cell: [u32; 2],
    max_depth_m: f32,
) -> Result<RoadNeptuneReceipt, String> {
    let outlet = state
        .outlets()
        .get(outlet_index)
        .ok_or("unknown road outlet")?
        .outlet;
    let [x, z] = owned_cell.map(|cell| cell as usize);
    if x >= grid.width
        || z >= grid.height
        || !(0.01..=100.0).contains(&grid.cell_size)
        || !grid.origin_xz.is_finite()
        || !(0.0..=500.0).contains(&max_depth_m)
        || grid.width.checked_mul(grid.height) != Some(grid.water_depth.len())
        || grid.water_depth.len() != grid.bed_height.len()
        || grid.is_cell_solid(x, z)
    {
        return Err("invalid or obstructed Neptune receiver cell".into());
    }
    let [receiver_x, receiver_y, receiver_z] = outlet.receiver_xyz_m;
    let receiver_grid = (Vec2::new(receiver_x, receiver_z) - grid.origin_xz) / grid.cell_size;
    let bed_y = grid.effective_bed_height(x, z);
    if receiver_grid.floor() != Vec2::new(x as f32, z as f32)
        || !bed_y.is_finite()
        || bed_y > receiver_y + 0.05
    {
        return Err("road outlet is outside the named receiver cell or below its bed".into());
    }
    let address = z * grid.width + x;
    let before = grid.water_depth[address];
    if !before.is_finite() || before < 0.0 {
        return Err("invalid Neptune receiver depth".into());
    }
    let inlet_y = state
        .outlet_inlet_elevation_m(outlet_index)
        .ok_or("unknown road inlet elevation")?;
    let transferred = state
        .transfer_outlet(outlet_index, |_, pending| {
            store_outfall_volume(grid, x, z, before, bed_y, inlet_y, max_depth_m, pending)
        })
        .map_err(|error| error.to_string())?;
    Ok(RoadNeptuneReceipt {
        outlet_index,
        owned_cell,
        previous_depth_m: before,
        depth_m: grid.water_depth[address],
        accepted_m3: transferred,
        remaining_m3: state.outlets()[outlet_index].queued_m3,
    })
}

/// Deliver only the representable volume that fits below the inlet head.
/// The caller retains every cubic meter this receiver did not accept.
pub fn deliver_neptune_cell_volume(
    grid: &mut ShallowWaterGrid,
    owned_cell: [u32; 2],
    inlet_head_y_m: f32,
    max_depth_m: f32,
    pending_m3: f64,
) -> Result<f64, String> {
    let [x, z] = owned_cell.map(|cell| cell as usize);
    if x >= grid.width
        || z >= grid.height
        || !(0.01..=100.0).contains(&grid.cell_size)
        || !(0.0..=500.0).contains(&max_depth_m)
        || !inlet_head_y_m.is_finite()
        || !pending_m3.is_finite()
        || pending_m3 < 0.0
        || grid.width.checked_mul(grid.height) != Some(grid.water_depth.len())
        || grid.water_depth.len() != grid.bed_height.len()
    {
        return Err("invalid Neptune outfall transfer".into());
    }
    if grid.is_cell_solid(x, z) {
        return Ok(0.0);
    }
    let before = grid.water_depth[z * grid.width + x];
    let bed_y = grid.effective_bed_height(x, z);
    if !bed_y.is_finite() || !before.is_finite() || before < 0.0 {
        return Err("invalid Neptune outfall cell".into());
    }
    Ok(store_outfall_volume(
        grid,
        x,
        z,
        before,
        bed_y,
        inlet_head_y_m,
        max_depth_m,
        pending_m3,
    ))
}

fn store_outfall_volume(
    grid: &mut ShallowWaterGrid,
    x: usize,
    z: usize,
    before: f32,
    bed_y: f32,
    inlet_y: f32,
    max_depth_m: f32,
    pending_m3: f64,
) -> f64 {
    let area = f64::from(grid.cell_size).powi(2);
    let downstream_limit =
        f64::from(max_depth_m).min((f64::from(inlet_y) - f64::from(bed_y)).max(0.0));
    let previous = f64::from(before);
    let target = (previous + pending_m3 / area).min(downstream_limit);
    if target <= previous {
        return 0.0;
    }
    let mut stored = target as f32;
    if f64::from(stored) > target {
        stored = stored.next_down();
    }
    let amount = (f64::from(stored) - previous) * area;
    if amount <= 0.0 || amount > pending_m3 {
        return 0.0;
    }
    grid.set_water_depth(x, z, stored);
    amount
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_ir::road::{RoadSpec, RoadTerrain};
    use foreplay_terrain::roads::authored::cook_bound_network;
    use foreplay_terrain::roads::surface_state::{RoadDrainOutlet, RoadRainStep};

    #[test]
    fn authored_road_debits_only_received_neptune_volume_and_restores_both_owners() {
        let terrain = RoadTerrain {
            width: 49,
            height: 41,
            origin_xz_m: [-24.0, -20.0],
            cell_size_m: 1.0,
            heights_m: (0..41)
                .flat_map(|_| (0..49).map(|x| (24.0 - x as f32) * 0.04))
                .collect(),
        };
        let road = RoadSpec {
            points_m: vec![[-6.0, 0.0, 0.0], [6.0, 0.0, 0.0]],
            ..Default::default()
        };
        let network = cook_bound_network(&terrain, &[road]).unwrap();
        let inlet = [4.25, 1.75];
        let inlet_y = network.sample_height(Vec2::from_array(inlet)).unwrap();
        let outlet = RoadDrainOutlet {
            inlet_xz_m: inlet,
            receiver_xyz_m: [6.5, inlet_y - 1.0, 3.5],
        };
        let mut state = RoadSurfaceState::from_network(&network, &[outlet]).unwrap();
        for _ in 0..16 {
            state
                .step_water(RoadRainStep {
                    dt_s: 0.25,
                    rain_m_per_s: 0.02,
                    infiltration_m_per_s: 0.0,
                    evaporation_m_per_s: 0.0,
                })
                .unwrap();
        }
        let specification = RoadNeptuneGridSpec {
            dimensions: [5, 4],
            origin_xz_m: [5.0, 2.0],
            cell_size_m: 1.0,
            bed_y_m: outlet.receiver_xyz_m[1] - 0.2,
            initial_depth_m: 0.01,
            max_depth_m: 0.02,
        };
        let mut receiver = RoadNeptuneReceiver::new(specification).unwrap();
        let queued = state.queued_outflow_m3();
        assert!(receiver.transfer_outlet(&mut state, 0, [1, 0]).is_err());
        assert_eq!(state.queued_outflow_m3(), queued);
        let receipt = receiver.transfer_outlet(&mut state, 0, [1, 1]).unwrap();
        assert!(receipt.accepted_m3 > 0.0099 && receipt.remaining_m3 > 0.0);
        assert!((queued - receipt.accepted_m3 - receipt.remaining_m3).abs() < 1e-12);
        assert_eq!(
            f64::from(receipt.depth_m) - f64::from(receipt.previous_depth_m),
            receipt.accepted_m3
        );
        assert!(
            receiver
                .grid()
                .water_depth
                .iter()
                .enumerate()
                .all(|(i, &d)| if i == 6 {
                    d == receipt.depth_m
                } else {
                    d == specification.initial_depth_m
                })
        );
        let encoded = serde_json::to_vec(&(state, receiver.snapshot())).unwrap();
        let (mut state, snapshot): (RoadSurfaceState, RoadNeptuneGridSnapshot) =
            serde_json::from_slice(&encoded).unwrap();
        state.validate_against(&network).unwrap();
        let mut receiver = RoadNeptuneReceiver::restore(snapshot).unwrap();
        let full = receiver.transfer_outlet(&mut state, 0, [1, 1]).unwrap();
        assert_eq!(full.accepted_m3, 0.0);
        assert_eq!(full.remaining_m3, receipt.remaining_m3);
        if let Some(path) = std::env::var_os("FP_ROAD_NEPTUNE_CSV") {
            std::fs::write(path, format!("outlet,cell_x,cell_z,queued_before_m3,received_m3,queued_after_m3,depth_before_m,depth_after_m\n0,1,1,{queued:.12},{:.12},{:.12},{:.9},{:.9}\n", receipt.accepted_m3, receipt.remaining_m3, receipt.previous_depth_m, receipt.depth_m)).unwrap();
        }
    }
}
