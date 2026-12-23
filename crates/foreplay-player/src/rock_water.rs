// SPDX-License-Identifier: MPL-2.0
//! Rasterize committed rock triangles into a Neptune reach's obstacle layer.

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::{Vec2, Vec3};
use neptune::{ShallowWaterGrid, water::FluxObstacleMask};

/// Stable geometry identity and a mesh in the same world metre frame as the reach.
#[derive(Clone, Copy, Debug)]
pub struct RockWaterMesh<'a> {
    pub id: u64,
    pub positions: &'a [Vec3],
    pub indices: &'a [u32],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RockWaterEdit {
    pub changed_cells: usize,
    pub rock_solid_cells: usize,
    pub rock_submerged_cells: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Crest {
    top_m: f32,
    solid: bool,
}

/// Owns the obstacle layer for one reach. Capture any pre-existing obstacle
/// mask at creation so moving or removing rock restores the original layer.
/// Neptune continues to own water depth, face flux and accumulated foam.
#[derive(Clone, Debug)]
pub struct RockWaterObstacles {
    dimensions: [usize; 2],
    origin: Vec2,
    pitch: f32,
    base: Option<FluxObstacleMask>,
    stamps: BTreeMap<u64, BTreeMap<usize, Crest>>,
}

impl RockWaterObstacles {
    pub fn new(grid: &ShallowWaterGrid) -> Result<Self, String> {
        let count = grid.bed_height.len();
        if grid.width < 2
            || grid.height < 2
            || grid.width.checked_mul(grid.height) != Some(count)
            || !grid.origin_xz.is_finite()
            || !(0.01..=100.0).contains(&grid.cell_size)
            || grid.obstacle_mask.as_ref().is_some_and(|mask| {
                mask.width != grid.width
                    || mask.height != grid.height
                    || mask.obstacle_height.len() != count
                    || mask.solid_mask.len() != count
                    || mask.obstacle_velocity.len() != count
            })
        {
            return Err("invalid RockForge reach raster".into());
        }
        Ok(Self {
            dimensions: [grid.width, grid.height],
            origin: grid.origin_xz,
            pitch: grid.cell_size,
            base: grid.obstacle_mask.clone(),
            stamps: BTreeMap::new(),
        })
    }

    /// Place or update one obstacle. Rising water can convert previously dry
    /// crest cells into passable bed cells by refreshing the same mesh with
    /// the reach's new reference stage.
    pub fn upsert(
        &mut self,
        grid: &mut ShallowWaterGrid,
        rock: RockWaterMesh<'_>,
        stage_m: impl Fn(Vec2) -> f32,
    ) -> Result<RockWaterEdit, String> {
        self.validate_grid(grid)?;
        let stamp = self.rasterize(grid, rock, stage_m)?;
        let dirty = self
            .stamps
            .get(&rock.id)
            .into_iter()
            .flatten()
            .map(|(&cell, _)| cell)
            .chain(stamp.keys().copied())
            .collect();
        let mut edit = RockWaterEdit {
            rock_solid_cells: stamp.values().filter(|crest| crest.solid).count(),
            ..Default::default()
        };
        edit.rock_submerged_cells = stamp.len() - edit.rock_solid_cells;
        if stamp.is_empty() {
            self.stamps.remove(&rock.id);
        } else {
            self.stamps.insert(rock.id, stamp);
        }
        edit.changed_cells = self.refresh(grid, dirty);
        Ok(edit)
    }

    pub fn remove(&mut self, grid: &mut ShallowWaterGrid, id: u64) -> Result<usize, String> {
        self.validate_grid(grid)?;
        let Some(old) = self.stamps.remove(&id) else {
            return Ok(0);
        };
        Ok(self.refresh(grid, old.into_keys().collect()))
    }

    fn validate_grid(&self, grid: &ShallowWaterGrid) -> Result<(), String> {
        if self.dimensions != [grid.width, grid.height]
            || self.origin != grid.origin_xz
            || self.pitch != grid.cell_size
            || grid.width.checked_mul(grid.height) != Some(grid.bed_height.len())
        {
            return Err("RockForge obstacle update targets a different Neptune grid".into());
        }
        Ok(())
    }

    fn refresh(&self, grid: &mut ShallowWaterGrid, dirty: BTreeSet<usize>) -> usize {
        if dirty.is_empty() {
            return 0;
        }
        let existing = grid.enable_obstacles();
        let [width, _] = self.dimensions;
        let mut changed = 0;
        for cell in dirty {
            let (mut top, mut solid, velocity) =
                self.base
                    .as_ref()
                    .map_or((f32::NEG_INFINITY, false, Vec2::ZERO), |base| {
                        (
                            base.obstacle_height[cell],
                            base.solid_mask[cell] != 0,
                            base.obstacle_velocity[cell],
                        )
                    });
            for crest in self.stamps.values().filter_map(|stamp| stamp.get(&cell)) {
                top = top.max(crest.top_m);
                solid |= crest.solid;
            }
            if existing.obstacle_height[cell] != top
                || existing.solid_mask[cell] != u8::from(solid)
                || existing.obstacle_velocity[cell] != velocity
            {
                existing.set_cell(cell % width, cell / width, solid, top, velocity);
                changed += 1;
            }
        }
        if self.stamps.is_empty() && self.base.is_none() {
            grid.set_obstacle_mask(None);
        }
        changed
    }

    fn rasterize(
        &self,
        grid: &ShallowWaterGrid,
        rock: RockWaterMesh<'_>,
        stage_m: impl Fn(Vec2) -> f32,
    ) -> Result<BTreeMap<usize, Crest>, String> {
        if !rock.indices.len().is_multiple_of(3)
            || rock.positions.iter().any(|v| !v.is_finite())
            || rock
                .indices
                .iter()
                .any(|&i| i as usize >= rock.positions.len())
        {
            return Err("invalid committed RockForge obstacle mesh".into());
        }
        let [width, height] = self.dimensions;
        let to_cell = |position: Vec2| (position - self.origin) / self.pitch - Vec2::splat(0.5);
        let project = |p: Vec3| Vec2::new(p.x, p.z);
        let mut tops = BTreeMap::<usize, f32>::new();
        for triangle in rock.indices.chunks_exact(3) {
            let [a, b, c] =
                [triangle[0], triangle[1], triangle[2]].map(|i| rock.positions[i as usize]);
            let [pa, pb, pc] = [a, b, c].map(project);
            let ab = pb - pa;
            let ac = pc - pa;
            let area = ab.perp_dot(ac);
            if area.abs() < 1e-8 {
                continue;
            }
            let lo = to_cell(pa.min(pb).min(pc)).ceil();
            let hi = to_cell(pa.max(pb).max(pc)).floor();
            let x0 = (lo.x as i64).max(0);
            let z0 = (lo.y as i64).max(0);
            let x1 = (hi.x as i64).min(width as i64 - 1);
            let z1 = (hi.y as i64).min(height as i64 - 1);
            for z in z0..=z1 {
                for x in x0..=x1 {
                    let offset = grid.cell_world_center(x as usize, z as usize) - pa;
                    let u = offset.perp_dot(ac) / area;
                    let v = ab.perp_dot(offset) / area;
                    if u >= -1e-5 && v >= -1e-5 && u + v <= 1.00001 {
                        let top = a.y + u * (b.y - a.y) + v * (c.y - a.y);
                        let cell = z as usize * width + x as usize;
                        if top > grid.bed_height[cell] {
                            tops.entry(cell)
                                .and_modify(|value| *value = value.max(top))
                                .or_insert(top);
                        }
                    }
                }
            }
        }
        tops.into_iter()
            .map(|(cell, top_m)| {
                let stage = stage_m(grid.cell_world_center(cell % width, cell / width));
                if !stage.is_finite() {
                    return Err("RockForge obstacle stage must be finite".into());
                }
                Ok((
                    cell,
                    Crest {
                        top_m,
                        solid: top_m >= stage,
                    },
                ))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rock_deflects_flux_and_can_overtop_move_and_be_removed() {
        let mut grid = ShallowWaterGrid::new(19, 31, 0.25, Vec2::ZERO, 0.5);
        for z in 0..grid.height - 1 {
            for x in 0..grid.width {
                grid.flux_z[z * grid.width + x] = 0.45;
            }
        }
        let positions = [
            Vec3::new(1.75, 0.9, 2.75),
            Vec3::new(3.0, 0.9, 2.75),
            Vec3::new(1.75, 0.9, 3.5),
            Vec3::new(3.0, 0.9, 3.5),
        ];
        let indices = [0, 1, 2, 1, 3, 2];
        let rock = RockWaterMesh {
            id: 1,
            positions: &positions,
            indices: &indices,
        };
        let mut clean = grid.clone();
        let mut obstacles = RockWaterObstacles::new(&grid).unwrap();
        let edit = obstacles.upsert(&mut grid, rock, |_| 0.5).unwrap();
        assert_eq!(edit.rock_solid_cells, 15);
        assert_eq!(edit.rock_submerged_cells, 0);
        let volume = grid.total_volume();
        for _ in 0..15 {
            grid.step(1.0 / 120.0);
            clean.step(1.0 / 120.0);
        }
        assert!((grid.total_volume() - volume).abs() < 1e-3);
        assert_eq!(grid.flux_z[10 * grid.width + 9], 0.0);
        assert!(clean.flux_z[10 * grid.width + 9] > 0.1);
        assert!(grid.flux_x.iter().any(|f| f.abs() > 0.01));
        assert!(grid.foam.iter().any(|foam| *foam > 0.01));
        assert_eq!(
            obstacles
                .upsert(&mut grid, rock, |_| 1.2)
                .unwrap()
                .rock_submerged_cells,
            15
        );
        assert!(!grid.is_cell_solid(9, 12));
        assert_eq!(grid.effective_bed_height(9, 12), 0.9);
        let moved = positions.map(|position| position + Vec3::X);
        obstacles
            .upsert(
                &mut grid,
                RockWaterMesh {
                    positions: &moved,
                    ..rock
                },
                |_| 0.5,
            )
            .unwrap();
        assert_eq!(grid.effective_bed_height(9, 12), 0.0);
        assert!(grid.is_cell_solid(13, 12));
        assert_eq!(obstacles.remove(&mut grid, 1).unwrap(), 15);
        assert!(grid.obstacle_mask.is_none());
    }
}
