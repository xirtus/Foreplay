// SPDX-License-Identifier: MPL-2.0

use std::collections::BTreeSet;

use bevy_math::{Vec2, Vec3};
use foreplay_player::road_neptune::transfer_road_outlet_to_neptune;
use foreplay_terrain::roads::surface_state::{RoadDrainOutlet, RoadSurfaceState};
use foreplay_terrain::roads::{GradedRoadPolyline, authored::AuthoredRoadNetwork};
use neptune::ShallowWaterGrid;

use super::{Mesh, MudReceipt, MudWaterSurface, Vertex, WATER, at_height, normal, xz_at};

const PITCH: f32 = 0.125;
const SIDE: usize = 42;
pub(super) const CUT_DEPTH: f32 = 0.004;

pub(super) struct Basin {
    center: Vec2,
    axis: Vec2,
    radii_m: Vec2,
    depression_m: f32,
    retained: bool,
}

impl Basin {
    fn height_at(&self, p: Vec2, original: f32, datum: f32) -> f32 {
        let delta = p - self.center;
        let q = Vec2::new(delta.dot(self.axis), delta.dot(normal(self.axis))) / self.radii_m;
        let radius = q.length_squared();
        let rim = 1.0 + 0.14 * (q.x * 5.1 + q.y * 2.2).sin() * (q.y * 5.5 + q.x).cos();
        let cut = (1.0 - radius * rim).max(0.0).powi(2) * self.depression_m;
        if self.retained {
            let r = (radius * rim).sqrt();
            let lip = 0.074 * super::smooth(0.61, 0.86, r) * (1.0 - super::smooth(1.06, 1.39, r));
            let apron = 1.0 - super::smooth(0.84, 1.47, r);
            original + (datum - cut + lip - original) * apron
        } else {
            original - cut
        }
    }
}

pub(super) fn basins(line: &GradedRoadPolyline) -> Vec<Basin> {
    [
        (7.65, -0.77, 1.99, 0.65, 0.153, false),
        (11.83, 0.80, 1.68, 0.66, 0.129, false),
        (29.91, 1.33, 0.91, 0.56, 0.123, true),
        (32.28, -1.33, 0.92, 0.58, 0.125, true),
    ]
    .into_iter()
    .map(|(station, offset, length, width, depth, retained)| {
        let (center, axis) = xz_at(line, station, offset).expect("depression station lies on road");
        Basin {
            center,
            axis,
            radii_m: Vec2::new(length, width),
            depression_m: depth,
            retained,
        }
    })
    .collect()
}

pub(super) fn cut_basins(road: &mut AuthoredRoadNetwork, basins: &[Basin]) {
    let datums: Vec<_> = basins
        .iter()
        .map(|b| {
            road.sample_height(b.center)
                .expect("puddles stay on the terrace")
        })
        .collect();
    carve_support(road, |p, y| {
        basins
            .iter()
            .zip(&datums)
            .fold(y, |current, (basin, datum)| {
                basin.height_at(p, current, *datum)
            })
    });
}

pub(super) fn carve_support(road: &mut AuthoredRoadNetwork, height_at: impl Fn(Vec2, f32) -> f32) {
    // Updating every shared knot keeps visible terrain, wheel support, and
    // the sampled Neptune bed on the same physical surface.
    for patch in &mut road.patches {
        let n = patch.subdivisions;
        for z in 0..=n {
            for x in 0..=n {
                let grid_xz = Vec2::new(
                    patch.cell[0] as f32 + x as f32 / n as f32,
                    patch.cell[1] as f32 + z as f32 / n as f32,
                );
                let p = road.surface.bounds_min + grid_xz * road.surface.cell_size;
                let y = &mut patch.heights_m[(z * (n + 1) + x) as usize];
                let changed = height_at(p, *y);
                if changed != *y {
                    *y = changed;
                    if (x == 0 || x == n) && (z == 0 || z == n) {
                        road.surface.set(
                            patch.cell[0] + u32::from(x == n),
                            patch.cell[1] + u32::from(z == n),
                            *y,
                        );
                    }
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(in super::super) struct Puddle {
    pub(in super::super) grid: ShallowWaterGrid,
    sediment: f32,
    wetted_bed: Vec<f32>,
}

pub(super) fn heights(
    grid: &mut ShallowWaterGrid,
    road: &AuthoredRoadNetwork,
) -> Result<(), String> {
    for z in 0..grid.height {
        for x in 0..grid.width {
            let p = grid.cell_world_center(x, z);
            grid.bed_height[z * grid.width + x] =
                road.sample_height(p).ok_or("mud pool left the terrace")?;
        }
    }
    Ok(())
}

pub(super) fn receivers(
    road: &AuthoredRoadNetwork,
    basins: &[Basin],
) -> Result<Vec<Puddle>, String> {
    basins
        .iter()
        .map(|basin| {
            let origin = basin.center - Vec2::splat(SIDE as f32 * PITCH * 0.5);
            let mut grid = ShallowWaterGrid::new(SIDE, SIDE, PITCH, origin, 0.0);
            grid.flux_damping = 2.8;
            heights(&mut grid, road)?;
            Ok(Puddle::new(grid, 0.0))
        })
        .collect()
}

pub(super) type Outlet = (usize, [u32; 2], RoadDrainOutlet);

pub(super) fn bind_outlets(state: &RoadSurfaceState, pools: &[Puddle]) -> Vec<Outlet> {
    let mut used = BTreeSet::new();
    let mut outlets = Vec::new();
    for (index, pool) in pools.iter().enumerate() {
        let grid = &pool.grid;
        let center = grid.cell_world_center(SIDE / 2, SIDE / 2);
        let (receiver_cell, &bed) = grid
            .bed_height
            .iter()
            .enumerate()
            .filter(|&(i, _)| {
                let p = grid.cell_world_center(i % SIDE, i / SIDE);
                p.distance_squared(center) < 0.48 * 0.48
            })
            .min_by(|a, b| a.1.total_cmp(b.1))
            .expect("center cell exists");
        let owned = [
            receiver_cell as u32 % SIDE as u32,
            receiver_cell as u32 / SIDE as u32,
        ];
        let p = grid.cell_world_center(owned[0] as usize, owned[1] as usize);
        let mut catchment: Vec<_> = state
            .samples()
            .iter()
            .enumerate()
            .filter_map(|(i, sample)| {
                let delta = Vec2::from_array(sample.position_xz_m) - p;
                let d2 = delta.length_squared();
                // Pickup only adjacent cells with a credible downhill drop to the pocket.
                (d2 <= 1.72 * 1.72 && sample.support_y_m - bed >= 0.105).then_some((i, d2))
            })
            .collect();
        catchment.sort_by(|a, b| a.1.total_cmp(&b.1));
        for (i, _) in catchment
            .into_iter()
            .filter(|(i, _)| used.insert(*i))
            .take(10)
        {
            let sample = &state.samples()[i];
            outlets.push((
                index,
                owned,
                RoadDrainOutlet {
                    inlet_xz_m: sample.position_xz_m,
                    receiver_xyz_m: at_height(p, bed).to_array(),
                },
            ));
        }
    }
    outlets
}

pub(super) fn solve(
    road: &AuthoredRoadNetwork,
    basins: &[Basin],
    mut pools: Vec<Puddle>,
    outlets: &[Outlet],
    state: &mut RoadSurfaceState,
    receipt: &mut MudReceipt,
) -> Result<Vec<Puddle>, String> {
    for (pool, basin) in pools.iter_mut().zip(basins) {
        heights(&mut pool.grid, road)?;
        let sediment: f64 = state
            .samples()
            .iter()
            .filter_map(|sample| {
                let distance = basin
                    .center
                    .distance_squared(Vec2::from_array(sample.position_xz_m));
                (distance <= 4.0).then_some(sample.sediment_m3 * (1.0 - distance as f64 / 4.0))
            })
            .sum();
        pool.sediment = (0.30 + (sediment * 19.0) as f32).min(1.0);
    }
    for _ in 0..140 {
        for (outlet, &(pool, receiver, _)) in outlets.iter().enumerate() {
            let handoff = transfer_road_outlet_to_neptune(
                state,
                outlet,
                &mut pools[pool].grid,
                receiver,
                if basins[pool].retained { 0.145 } else { 0.18 },
            )?;
            receipt.delivered_neptune_m3 += handoff.accepted_m3;
        }
        for pool in &mut pools {
            pool.grid.step(0.05);
        }
    }
    for pool in &mut pools {
        let area = f64::from(pool.grid.cell_size).powi(2);
        let wet_count = pool
            .grid
            .water_depth
            .iter()
            .filter(|&&h| h > CUT_DEPTH)
            .count();
        if wet_count > 0 {
            receipt.puddle_count += 1;
        }
        receipt.wet_puddle_cells += wet_count;
        for &depth in &pool.grid.water_depth {
            receipt.puddle_volume_m3 += f64::from(depth) * area;
            receipt.max_puddle_depth_m = receipt.max_puddle_depth_m.max(depth);
        }
        pool.wet_bed();
    }
    Ok(pools)
}

#[derive(Clone, Copy)]
struct WaterVertex {
    position: Vec3,
    depth: f32,
    churn: f32,
}

impl WaterVertex {
    fn clip_to(self, other: Self) -> Self {
        let (wet, dry) = if self.depth >= CUT_DEPTH {
            (self, other)
        } else {
            (other, self)
        };
        // Empty cells have no water height. Their bed instead determines where
        // the nearby solved water level intersects the shoreline.
        let dry_bed = dry.position.y - dry.depth;
        let dry_depth = dry.depth.min(wet.position.y - dry_bed);
        let t = ((wet.depth - CUT_DEPTH) / (wet.depth - dry_depth)).clamp(0.0, 1.0);
        let horizontal = wet.position.lerp(dry.position, t);
        let y = if dry.depth < 0.001 {
            wet.position.y
        } else {
            horizontal.y
        };
        Self {
            position: Vec3::new(horizontal.x, y, horizontal.z),
            depth: CUT_DEPTH,
            churn: wet.churn + (dry.churn - wet.churn) * t,
        }
    }
}

impl Puddle {
    pub(super) fn new(grid: ShallowWaterGrid, sediment: f32) -> Self {
        let wetted_bed = vec![0.0; grid.width * grid.height];
        Self {
            grid,
            sediment,
            wetted_bed,
        }
    }

    fn sample(&self, p: Vec2, values: &[f32]) -> Option<f32> {
        let width = self.grid.width;
        let index = (p - self.grid.origin_xz) / self.grid.cell_size - Vec2::splat(0.5);
        let a = index.floor();
        if a.min_element() < 0.0
            || a.x >= (width - 1) as f32
            || a.y >= (self.grid.height - 1) as f32
        {
            return None;
        }
        let i = a.y as usize * width + a.x as usize;
        let t = index - a;
        let top = values[i] + (values[i + 1] - values[i]) * t.x;
        let bottom = values[i + width] + (values[i + width + 1] - values[i + width]) * t.x;
        Some(top + (bottom - top) * t.y)
    }

    pub(in super::super) fn water_surface(&self, p: Vec2, bog: bool) -> Option<MudWaterSurface> {
        let depth_m = self.depth_at(p)?;
        if depth_m <= CUT_DEPTH {
            return None;
        }
        Some(MudWaterSurface {
            height_m: self.sample(p, &self.grid.bed_height)? + depth_m,
            depth_m,
            velocity: Vec2::new(
                self.sample(p, &self.grid.flux_x)?,
                self.sample(p, &self.grid.flux_z)?,
            ) / depth_m,
            bog,
        })
    }

    pub(super) fn depth_at(&self, p: Vec2) -> Option<f32> {
        self.sample(p, &self.grid.water_depth)
    }

    pub(super) fn wetted_bed_at(&self, p: Vec2) -> Option<f32> {
        self.sample(p, &self.wetted_bed)
    }

    pub(super) fn wet_bed(&mut self) {
        // Precompute optical saturation on the damp clay just outside the
        // solved water. This does not add any water depth or alter the grid.
        for (i, &depth) in self.grid.water_depth.iter().enumerate() {
            if depth < CUT_DEPTH {
                continue;
            }
            let width = self.grid.width;
            let x = i % width;
            let z = i / width;
            for j in z.saturating_sub(1)..=(z + 1).min(self.grid.height - 1) {
                for k in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    let d = Vec2::new(x.abs_diff(k) as f32, z.abs_diff(j) as f32).length()
                        * self.grid.cell_size;
                    let t = super::smooth(0.03, 0.21, d);
                    let target = &mut self.wetted_bed[j * width + k];
                    *target = target.max(1.0 - t);
                }
            }
        }
    }

    fn point(&self, x: usize, z: usize) -> WaterVertex {
        let grid = &self.grid;
        let index = z * grid.width + x;
        let depth = grid.water_depth[index];
        let flux = Vec2::new(grid.flux_x[index], grid.flux_z[index]).length();
        WaterVertex {
            position: at_height(
                grid.cell_world_center(x, z),
                grid.surface_elevation(x, z) + 0.002,
            ),
            depth,
            churn: (flux / depth.max(0.005) * 2.20).min(1.0),
        }
    }

    pub(super) fn mesh(&self, mesh: &mut Mesh) {
        for z in 0..self.grid.height - 1 {
            for x in 0..self.grid.width - 1 {
                let a = self.point(x, z);
                let b = self.point(x, z + 1);
                let c = self.point(x + 1, z);
                let d = self.point(x + 1, z + 1);
                self.clip(mesh, [a, b, c]);
                self.clip(mesh, [b, d, c]);
            }
        }
    }

    fn clip(&self, mesh: &mut Mesh, triangle: [WaterVertex; 3]) {
        let mut polygon = [triangle[0]; 4];
        let mut count = 0;
        for (current, next) in [0, 1, 2].map(|i| (triangle[i], triangle[(i + 1) % 3])) {
            if current.depth >= CUT_DEPTH {
                polygon[count] = current;
                count += 1;
            }
            if (current.depth >= CUT_DEPTH) != (next.depth >= CUT_DEPTH) {
                polygon[count] = current.clip_to(next);
                count += 1;
            }
        }
        if count < 3 {
            return;
        }
        let base = mesh.vertices.len() as u32;
        for point in &polygon[..count] {
            mesh.vertices.push(
                Vertex::new(point.position, Vec3::Y, [self.sediment, 1.0, 1.0], WATER)
                    .with_uv(point.depth, point.churn),
            );
        }
        for i in 1..count as u32 - 1 {
            mesh.indices
                .extend_from_slice(&[base, base + i, base + i + 1]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mud_trail_shore_wets_nearby_clay_without_adding_water() {
        let mut grid = ShallowWaterGrid::new(SIDE, SIDE, PITCH, Vec2::ZERO, 0.0);
        let center = SIDE / 2;
        let wet = grid.cell_world_center(center, center);
        grid.set_water_depth(center, center, 0.08);
        let mut pool = Puddle {
            grid,
            sediment: 0.0,
            wetted_bed: vec![0.0; SIDE * SIDE],
        };
        let volume = pool.grid.total_volume();
        pool.wet_bed();
        assert_eq!(pool.grid.total_volume(), volume);
        assert_eq!(pool.wetted_bed_at(wet), Some(1.0));
        let nearby = wet + Vec2::X * 0.17;
        assert_eq!(pool.depth_at(nearby), Some(0.0));
        assert!((0.12..0.55).contains(&pool.wetted_bed_at(nearby).unwrap()));
        assert_eq!(pool.wetted_bed_at(wet + Vec2::X * 0.27), Some(0.0));
    }
}
