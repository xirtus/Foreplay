// SPDX-License-Identifier: MPL-2.0
//! Paired, isolated Neptune storm replay for accepted Fernbank terrain edits.

use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_ir::{
    road::RoadTerrain,
    terrain_recipe::{TerrainFeature, TerrainRecipeBinding},
};
use foreplay_terrain::{HeightField, local_edit::trace_terrain_path};
use neptune::ShallowWaterGrid;
use serde::Serialize;

use super::{terrain_benchmark::protected_probes, world_gen::IslandWorld};

const STORM_ID: &str = "fernbank-brush-pulse-v1";
const STEPS: usize = 180;
const RAIN_STEPS: usize = 32;
const DT_S: f32 = 0.15;
const RAIN_DEPTH_M: f64 = 0.024;
const MAX_GRID_AXIS: usize = 96;

/// Both replays use the same cell centres, rain pulse, and absorbing receivers.
/// Depth arrays are row-major with +X across each row and +Z between rows.
#[derive(Debug, PartialEq, Serialize)]
pub(super) struct RunoffComparison {
    pub storm_id: &'static str,
    pub origin_xz_m: [f32; 2],
    pub grid_size: [usize; 2],
    pub cell_size_m: f32,
    pub rain_duration_s: f32,
    pub replay_duration_s: f32,
    pub protected_probes: usize,
    pub protected_river_cells: usize,
    pub before: RunoffReplay,
    pub after: RunoffReplay,
}

#[derive(Debug, PartialEq, Serialize)]
pub(super) struct RunoffReplay {
    /// Scheduled water volume after conversion to the solver's input precision.
    pub rain_m3: f64,
    /// Water actually added to the live depth array, including addition roundoff.
    pub applied_rain_m3: f64,
    pub final_storage_m3: f64,
    /// Subset of storage on the simulation rim. A wet rim flags crop influence.
    pub final_boundary_storage_m3: f64,
    pub outlet_m3: f64,
    pub balance_error_m3: f64,
    pub peak_depth_m: Vec<f32>,
    pub final_depth_m: Vec<f32>,
    pub outlets: Vec<OutletReceipt>,
}

#[derive(Debug, PartialEq, Serialize)]
pub(super) struct OutletReceipt {
    pub id: String,
    pub cells: Vec<[usize; 2]>,
    pub received_m3: f64,
    pub first_arrival_s: Option<f32>,
}

struct ReplayDomain {
    size: [usize; 2],
    origin: Vec2,
    pitch: f32,
    rain_weights: Vec<f64>,
    receivers: Vec<(String, Vec<usize>)>,
    river_bed_cells: Vec<usize>,
    baseline_bed: Vec<f32>,
}

pub(super) fn replay_pair(
    before: &IslandWorld,
    after: &IslandWorld,
    before_terrain: &RoadTerrain,
    after_binding: &TerrainRecipeBinding,
) -> Result<RunoffComparison, String> {
    before_terrain.validate()?;
    let after_tile = &after_binding.terrain;
    after_tile.validate()?;
    if before_terrain.origin_xz_m != after_tile.origin_xz_m
        || before_terrain.width != after_tile.width
        || before_terrain.height != after_tile.height
        || before_terrain.cell_size_m != after_tile.cell_size_m
    {
        return Err("Fernbank runoff comparisons require the same accepted sample grid".into());
    }

    let [low, high] = changed_bounds(before_terrain, after_tile)
        .ok_or("runoff replay requires a terrain change")?;
    let clearance = before_terrain.cell_size_m;
    let mut protected_count = 0;
    for p in protected_probes(before)
        .into_iter()
        .filter(|p| p.cmpge(low - clearance).all() && p.cmple(high + clearance).all())
    {
        if before.terrain_height(p.x, p.y).to_bits() != after.terrain_height(p.x, p.y).to_bits() {
            return Err(format!(
                "runoff replay found a moved road or river support sample at {p}"
            ));
        }
        protected_count += 1;
    }

    let domain = ReplayDomain::new(before, after_binding, low, high)?;
    let edited_bed: Vec<_> = (0..domain.baseline_bed.len())
        .map(|i| {
            let p = replay_cell_center(domain.origin, domain.pitch, domain.size[0], i);
            after.terrain_height(p.x, p.y)
        })
        .collect();
    for &i in &domain.river_bed_cells {
        if domain.baseline_bed[i].to_bits() != edited_bed[i].to_bits() {
            let p = replay_cell_center(domain.origin, domain.pitch, domain.size[0], i);
            return Err(format!(
                "runoff replay found a moved river receiver bed at {p}"
            ));
        }
    }

    Ok(RunoffComparison {
        storm_id: STORM_ID,
        origin_xz_m: domain.origin.to_array(),
        grid_size: domain.size,
        cell_size_m: domain.pitch,
        rain_duration_s: DT_S * RAIN_STEPS as f32,
        replay_duration_s: DT_S * STEPS as f32,
        protected_probes: protected_count,
        protected_river_cells: domain.river_bed_cells.len(),
        before: domain.replay(domain.baseline_bed.clone())?,
        after: domain.replay(edited_bed)?,
    })
}

fn changed_bounds(before: &RoadTerrain, after: &RoadTerrain) -> Option<[Vec2; 2]> {
    let mut low = Vec2::splat(f32::INFINITY);
    let mut high = Vec2::splat(f32::NEG_INFINITY);
    let width = before.width as usize;
    for (i, (a, b)) in before.heights_m.iter().zip(&after.heights_m).enumerate() {
        if a.to_bits() != b.to_bits() {
            let p = Vec2::new((i % width) as f32, (i / width) as f32);
            low = low.min(p);
            high = high.max(p);
        }
    }
    low.is_finite().then(|| {
        let origin = Vec2::from_array(before.origin_xz_m);
        [
            origin + low * before.cell_size_m,
            origin + high * before.cell_size_m,
        ]
    })
}

impl ReplayDomain {
    fn new(
        baseline: &IslandWorld,
        binding: &TerrainRecipeBinding,
        low: Vec2,
        high: Vec2,
    ) -> Result<Self, String> {
        let center = (low + high) * 0.5;
        let radius = ((high - low) * 0.5).max(Vec2::splat(3.0));
        let padding = Vec2::splat(14.0);
        let minimum = center - radius - padding;
        let maximum = center + radius + padding;
        let extent = maximum - minimum;
        let pitch = binding
            .terrain
            .cell_size_m
            .max(0.75)
            .max(extent.max_element() / (MAX_GRID_AXIS - 2) as f32);
        let origin = (minimum / pitch).floor() * pitch;
        let size = ((maximum - origin) / pitch)
            .ceil()
            .to_array()
            .map(|dim| dim as usize);
        if size.iter().any(|n| !(3..=MAX_GRID_AXIS).contains(n)) {
            return Err("Fernbank runoff patch exceeds its bounded simulation resolution".into());
        }
        let [width, height] = size;
        let mut baseline_bed = Vec::with_capacity(width * height);
        let mut rain_weights = Vec::with_capacity(width * height);
        let mut river_cells = Vec::new();
        let mut fixed_cells = vec![false; width * height];
        for i in 0..width * height {
            let p = replay_cell_center(origin, pitch, width, i);
            let elevation = baseline.terrain_height(p.x, p.y);
            baseline_bed.push(elevation);
            let distance = ((p - center) / (radius + pitch)).length();
            // Compact, smooth rainfall footprint aligned to the comparison grid.
            let weight = (1.0 - distance).max(0.0).powi(4) * (1.0 + 4.0 * distance);
            let river_receiver = on_river_receiver(baseline.river_spline(), p, elevation);
            if river_receiver {
                river_cells.push(i);
            }
            rain_weights.push(if river_receiver {
                0.0
            } else {
                f64::from(weight)
            });
        }

        let mut receivers = Vec::new();
        for feature in &binding.recipe.features {
            let TerrainFeature::Stream {
                points_m,
                outlet_id,
                ..
            } = feature
            else {
                continue;
            };
            let Some([x, _, z]) = points_m.last().copied() else {
                continue;
            };
            let point = Vec2::new(x, z);
            let xy = ((point - origin) / pitch).floor();
            if xy.cmplt(Vec2::ZERO).any() || xy.cmpge(Vec2::new(width as f32, height as f32)).any()
            {
                continue;
            }
            let i = xy.y as usize * width + xy.x as usize;
            if !fixed_cells[i] {
                fixed_cells[i] = true;
                rain_weights[i] = 0.0;
                receivers.push((outlet_id.clone(), vec![i]));
            } else {
                let Some((label, _)) = receivers.iter_mut().find(|(_, cells)| cells.contains(&i))
                else {
                    return Err("named runoff receiver lost its assigned grid cell".into());
                };
                // Co-located stream IDs share a measured port. Its volume is
                // counted once even when several authored paths reach it.
                label.push_str(" + ");
                label.push_str(outlet_id);
            }
        }
        let remaining_river_cells: Vec<_> = river_cells
            .iter()
            .copied()
            .filter(|&i| !std::mem::replace(&mut fixed_cells[i], true))
            .collect();
        if !remaining_river_cells.is_empty() {
            receivers.push(("south-river".into(), remaining_river_cells));
        }

        // Local patches can lie outside the existing river. The baseline's
        // routed boundary ports then capture measured outflow from this patch,
        // without claiming that water reached an authored downstream endpoint.
        let baseline_field = HeightField::from_data(
            width as u32,
            height as u32,
            replay_cell_center(origin, pitch, width, 0),
            pitch,
            baseline_bed,
        )
        .map_err(|error| error.to_string())?;
        let mut boundary_cells = Vec::new();
        for offset in [Vec2::ZERO, Vec2::X, Vec2::NEG_X, Vec2::Y, Vec2::NEG_Y] {
            let inlet = center + offset * radius * 0.55;
            let path = trace_terrain_path(&baseline_field, inlet).map_err(|err| err.to_string())?;
            if path
                .iter()
                .any(|[x, z]| fixed_cells[*z as usize * width + *x as usize])
            {
                continue;
            }
            if let Some([x, z]) = path.last().copied().map(|value| value.map(|v| v as usize))
                && (x == 0 || z == 0 || x + 1 == width || z + 1 == height)
            {
                let i = z * width + x;
                if !fixed_cells[i] {
                    fixed_cells[i] = true;
                    boundary_cells.push(i);
                }
            }
        }
        if !boundary_cells.is_empty() {
            receivers.push(("local-survey-boundary".into(), boundary_cells));
        }
        if rain_weights.iter().all(|weight| *weight == 0.0) {
            return Err("runoff replay patch has no land rainfall cells".into());
        }
        Ok(Self {
            size,
            origin,
            pitch,
            rain_weights,
            receivers,
            river_bed_cells: river_cells,
            baseline_bed: baseline_field.data,
        })
    }

    fn replay(&self, bed: Vec<f32>) -> Result<RunoffReplay, String> {
        let [width, height] = self.size;
        let mut grid = ShallowWaterGrid::new(width, height, self.pitch, self.origin, 0.0);
        grid.bed_height = bed;
        let cell_area = f64::from(self.pitch).powi(2);
        let mut rain_m3 = 0.0;
        let mut applied_rain_m3 = 0.0;
        let mut peak_depth_m = vec![0.0_f32; grid.water_depth.len()];
        let mut outlets: Vec<_> = self
            .receivers
            .iter()
            .map(|(id, indices)| OutletReceipt {
                id: id.clone(),
                cells: indices.iter().map(|i| [i % width, i / width]).collect(),
                received_m3: 0.0,
                first_arrival_s: None,
            })
            .collect();

        for step in 0..STEPS {
            if step < RAIN_STEPS {
                let phase = (step as f64 + 0.5) / RAIN_STEPS as f64;
                let intensity = RAIN_DEPTH_M / RAIN_STEPS as f64
                    * (1.0 - (std::f64::consts::TAU * phase).cos());
                for (depth, &weight) in grid.water_depth.iter_mut().zip(&self.rain_weights) {
                    let increment = (weight * intensity) as f32;
                    let previous = *depth;
                    *depth += increment;
                    rain_m3 += f64::from(increment) * cell_area;
                    applied_rain_m3 += (f64::from(*depth) - f64::from(previous)) * cell_area;
                }
            }
            grid.step(DT_S);
            for (peak, &depth) in peak_depth_m.iter_mut().zip(&grid.water_depth) {
                *peak = peak.max(depth);
            }
            for ((_, indices), outlet) in self.receivers.iter().zip(&mut outlets) {
                let mut volume = 0.0;
                for &i in indices {
                    // A surveyed absorbing receiver is an explicit diagnostic
                    // boundary. This never writes to the live river or deck.
                    volume += f64::from(std::mem::take(&mut grid.water_depth[i])) * cell_area;
                }
                outlet.received_m3 += volume;
                if volume > 1.0e-8 && outlet.first_arrival_s.is_none() {
                    outlet.first_arrival_s = Some((step + 1) as f32 * DT_S);
                }
            }
        }
        let mut final_storage_m3 = 0.0;
        let mut final_boundary_storage_m3 = 0.0;
        for (i, &depth) in grid.water_depth.iter().enumerate() {
            let volume = f64::from(depth) * cell_area;
            final_storage_m3 += volume;
            let (x, z) = (i % width, i / width);
            if x == 0 || z == 0 || x + 1 == width || z + 1 == height {
                final_boundary_storage_m3 += volume;
            }
        }
        let outlet_m3 = outlets.iter().map(|outlet| outlet.received_m3).sum::<f64>();
        let balance_error_m3 = rain_m3 - final_storage_m3 - outlet_m3;
        if !balance_error_m3.is_finite() || balance_error_m3.abs() > rain_m3 * 0.001 + 1.0e-5 {
            return Err(format!(
                "Fernbank runoff replay lost mass: {balance_error_m3:.8} m³ from {rain_m3:.8} m³"
            ));
        }

        Ok(RunoffReplay {
            rain_m3,
            applied_rain_m3,
            final_storage_m3,
            final_boundary_storage_m3,
            outlet_m3,
            balance_error_m3,
            peak_depth_m,
            final_depth_m: grid.water_depth,
            outlets,
        })
    }
}

fn replay_cell_center(origin: Vec2, pitch: f32, width: usize, index: usize) -> Vec2 {
    origin + Vec2::new((index % width) as f32 + 0.5, (index / width) as f32 + 0.5) * pitch
}

fn on_river_receiver(river: &[Vec3], point: Vec2, bed_y: f32) -> bool {
    river.windows(2).any(|pair| {
        let a = pair[0].xz();
        let ab = pair[1].xz() - a;
        let t = ((point - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
        let water_y = pair[0].y + (pair[1].y - pair[0].y) * t;
        point.distance_squared(a + ab * t) <= 10.5_f32.powi(2) && bed_y < water_y - 0.1
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fernbank_island::{coastal_relief, types::ISLAND_SEED};

    #[test]
    fn live_runoff_uses_one_storm_and_conserves_measured_storage() {
        let before = IslandWorld::new(ISLAND_SEED);
        let (after, terrain) =
            coastal_relief::prepare(before.clone()).expect("accepted coastal relief");
        let report = replay_pair(&before, &after, &terrain.source, &terrain).expect("paired storm");
        assert_eq!(
            report,
            replay_pair(&before, &after, &terrain.source, &terrain).unwrap()
        );
        assert!(report.before.rain_m3 > 0.0);
        assert_eq!(report.before.rain_m3, report.after.rain_m3);
        assert!(report.protected_probes > 0);
        assert!(report.protected_river_cells > 0);
        for replay in [&report.before, &report.after] {
            assert!(replay.balance_error_m3.abs() < replay.rain_m3 * 0.001);
            assert!((replay.applied_rain_m3 - replay.rain_m3).abs() < 1e-5);
            assert!((0.0..=replay.final_storage_m3).contains(&replay.final_boundary_storage_m3));
            assert!(replay.peak_depth_m.iter().any(|d| *d > 0.001));
            assert!(
                replay
                    .outlets
                    .iter()
                    .any(|outlet| outlet.id == "south-river")
            );
            assert!(replay.outlet_m3 > 0.0, "{:?}", replay.outlets);
        }
        assert_ne!(report.before.peak_depth_m, report.after.peak_depth_m);
        eprintln!(
            "Fernbank paired runoff: {} protected river cells, {:.6} m³ rain, {:.6} → {:.6} m³ crossing measured receivers, closure {:.9} / {:.9} m³",
            report.protected_river_cells,
            report.before.rain_m3,
            report.before.outlet_m3,
            report.after.outlet_m3,
            report.before.balance_error_m3,
            report.after.balance_error_m3,
        );
    }

    #[test]
    fn named_outlets_at_one_cell_preserve_both_names_and_one_volume() {
        let before = IslandWorld::new(ISLAND_SEED);
        let (_, mut binding) =
            coastal_relief::prepare(before.clone()).expect("accepted coastal relief");
        let join = before.river_spline()[20];
        for name in ["east-creek", "north-creek"] {
            binding.recipe.features.push(TerrainFeature::Stream {
                id: format!("{name}-course"),
                points_m: vec![
                    (join + Vec3::new(6.0, 1.0, 0.0)).to_array(),
                    join.to_array(),
                ],
                half_width_m: 1.0,
                depth_m: 0.15,
                outlet_id: name.into(),
            });
        }
        let middle = join.xz() + Vec2::X * 12.0;
        let domain = ReplayDomain::new(&before, &binding, middle - 4.0, middle + 4.0).unwrap();
        let stream = domain
            .receivers
            .iter()
            .find(|(name, _)| name == "east-creek + north-creek")
            .unwrap();
        assert!(domain.river_bed_cells.contains(&stream.1[0]));
        assert_eq!(
            domain
                .receivers
                .iter()
                .flat_map(|(_, cells)| cells)
                .filter(|&&i| i == stream.1[0])
                .count(),
            1
        );
    }
}
