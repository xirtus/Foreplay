// SPDX-License-Identifier: MPL-2.0
//! Stable plant sites and bounded updates against an accepted terrain edit.

use std::ops::Range;

use bevy_math::Vec2;
use serde::Serialize;

use super::{
    GRASS_EXTENT_M, GRASS_STEP_M, GrassInstance, IslandGeometry, IslandWorld, grass_candidates,
    grass_grid_side, sample_grass,
};
use crate::fernbank_island::world_gen::TERRAIN_NORMAL_RADIUS_M;

#[derive(Clone, Copy)]
struct DirtyBounds {
    min: Vec2,
    max: Vec2,
}

impl DirtyBounds {
    fn contains(self, point: Vec2) -> bool {
        point.cmpge(self.min).all() && point.cmple(self.max).all()
    }

    fn grow(self, radius: f32) -> Self {
        Self {
            min: self.min - Vec2::splat(radius),
            max: self.max + Vec2::splat(radius),
        }
    }

    fn grid_range(min: f32, max: f32) -> Range<i32> {
        let to_cell = |p: f32| ((p + GRASS_EXTENT_M) / GRASS_STEP_M).floor() as i32;
        let side = grass_grid_side();
        to_cell(min).clamp(0, side)..to_cell(max).saturating_add(1).clamp(0, side)
    }
}

/// Stable terrain cells index packed GPU slots without resampling the island.
pub(super) struct GrassGrid {
    rows: Vec<Vec<(u16, u32)>>,
    pub(super) instances: Vec<GrassInstance>,
    cells: Vec<(u16, u16)>,
    dirty: Vec<Range<usize>>,
}

impl GrassGrid {
    pub(super) fn new(world: &IslandWorld) -> Self {
        let side = grass_grid_side();
        let salt = world.seed ^ 0x6A09_E667_F3BC_C908;
        let mut rows = vec![Vec::new(); side as usize];
        let mut instances = Vec::with_capacity(48_000);
        let mut cells = Vec::with_capacity(48_000);
        for gz in 0..side {
            for gx in 0..side {
                for (key, point, h) in grass_candidates(world, salt, gx, gz) {
                    if let Some(instance) = sample_grass(world, point, h) {
                        rows[gz as usize].push((key, instances.len() as u32));
                        instances.push(instance);
                        cells.push((key, gz as u16));
                    }
                }
            }
        }
        Self {
            rows,
            instances,
            cells,
            dirty: Vec::new(),
        }
    }

    fn update(&mut self, world: &IslandWorld, bounds: DirtyBounds, report: &mut FloraUpdate) {
        let bounds = bounds.grow(TERRAIN_NORMAL_RADIUS_M);
        let columns = DirtyBounds::grid_range(bounds.min.x, bounds.max.x);
        let rows = DirtyBounds::grid_range(bounds.min.y, bounds.max.y);
        let salt = world.seed ^ 0x6A09_E667_F3BC_C908;
        let mut touched = Vec::new();
        for gz in rows {
            for gx in columns.clone() {
                for (gx, point, h) in grass_candidates(world, salt, gx, gz) {
                    if !bounds.contains(point) {
                        continue;
                    }
                    report.grass_candidates_sampled += 1;
                    let gz = gz as usize;
                    let row_index = self.rows[gz].binary_search_by_key(&gx, |&(x, _)| x);
                    match (row_index, sample_grass(world, point, h)) {
                        (Err(index), Some(instance)) => {
                            let slot = self.instances.len();
                            self.instances.push(instance);
                            self.cells.push((gx, gz as u16));
                            self.rows[gz].insert(index, (gx, slot as u32));
                            touched.push(slot);
                            report.grass_added += 1;
                        }
                        (Ok(index), None) => {
                            let (_, slot) = self.rows[gz].remove(index);
                            let slot = slot as usize;
                            self.instances.swap_remove(slot);
                            self.cells.swap_remove(slot);
                            if let Some(&(moved_x, moved_z)) = self.cells.get(slot) {
                                let row = &mut self.rows[moved_z as usize];
                                let moved_index = row
                                    .binary_search_by_key(&moved_x, |&(x, _)| x)
                                    .expect("every packed grass slot belongs to a cell");
                                row[moved_index].1 = slot as u32;
                                touched.push(slot);
                            }
                            report.grass_removed += 1;
                        }
                        (Ok(index), Some(instance)) => {
                            let slot = self.rows[gz][index].1 as usize;
                            if bytemuck::bytes_of(&self.instances[slot])
                                != bytemuck::bytes_of(&instance)
                            {
                                self.instances[slot] = instance;
                                touched.push(slot);
                                report.grass_updated += 1;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        self.dirty.clear();
        touched.sort_unstable();
        touched.dedup();
        for slot in touched
            .into_iter()
            .take_while(|&i| i < self.instances.len())
        {
            report.grass_gpu_slots_touched += 1;
            if let Some(range) = self.dirty.last_mut()
                && range.end == slot
            {
                range.end += 1;
            } else {
                self.dirty.push(slot..slot + 1);
            }
        }
    }
}

struct AnchoredPlant {
    point: Vec2,
    initial_support: f32,
    current_support: f32,
    vertices: Range<usize>,
    heights: Range<usize>,
}

#[derive(Default)]
pub(super) struct FloraAnchors {
    capture: bool,
    plants: Vec<AnchoredPlant>,
    baseline_heights: Vec<f32>,
    by_z: Vec<usize>,
    moved: Vec<usize>,
}

impl FloraAnchors {
    /// Track one terrain-rooted plant. Bridge and apron roots use their original support.
    pub(super) fn record(
        &mut self,
        geometry: &IslandGeometry,
        start: usize,
        point: Vec2,
        support: f32,
    ) {
        let vertices = start..geometry.solid_vertices.len();
        if !self.capture || vertices.is_empty() {
            return;
        }
        let heights_start = self.baseline_heights.len();
        self.baseline_heights.extend(
            geometry.solid_vertices[vertices.clone()]
                .iter()
                .map(|vertex| vertex.position[1]),
        );
        self.plants.push(AnchoredPlant {
            point,
            initial_support: support,
            current_support: support,
            vertices,
            heights: heights_start..self.baseline_heights.len(),
        });
    }

    fn index(&mut self) {
        self.by_z = (0..self.plants.len()).collect();
        self.by_z
            .sort_by(|&a, &b| self.plants[a].point.y.total_cmp(&self.plants[b].point.y));
    }

    fn update(&mut self, world: &IslandWorld, bounds: DirtyBounds, report: &mut FloraUpdate) {
        self.moved.clear();
        let first = self
            .by_z
            .partition_point(|&id| self.plants[id].point.y < bounds.min.y);
        let end = self
            .by_z
            .partition_point(|&id| self.plants[id].point.y <= bounds.max.y);
        for &id in &self.by_z[first..end] {
            let plant = &mut self.plants[id];
            if !bounds.contains(plant.point) {
                continue;
            }
            report.solid_supports_sampled += 1;
            let support = world.terrain_height(plant.point.x, plant.point.y);
            if support.to_bits() == plant.current_support.to_bits() {
                continue;
            }
            plant.current_support = support;
            self.moved.push(id);
            report.solid_roots_reseated += 1;
            report.solid_vertices_touched += plant.vertices.len();
        }
    }
}

/// Candidate terrain samples and vertex writes for a single accepted edit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub(crate) struct FloraUpdate {
    pub grass_candidates_sampled: usize,
    pub grass_added: usize,
    pub grass_removed: usize,
    pub grass_updated: usize,
    pub grass_gpu_slots_touched: usize,
    pub solid_supports_sampled: usize,
    pub solid_roots_reseated: usize,
    pub solid_vertices_touched: usize,
}

pub(crate) struct FloraCache {
    seed: u64,
    pending_mesh: Option<IslandGeometry>,
    vertex_base: Option<usize>,
    grass: GrassGrid,
    anchors: FloraAnchors,
}

impl FloraCache {
    pub(crate) fn new(world: &IslandWorld) -> Self {
        let mut geometry = IslandGeometry::default();
        let mut anchors = FloraAnchors {
            capture: true,
            ..FloraAnchors::default()
        };
        super::build_anchored_flora(world, &mut geometry, &mut anchors);
        anchors.index();
        Self {
            seed: world.seed,
            pending_mesh: Some(geometry),
            vertex_base: None,
            grass: GrassGrid::new(world),
            anchors,
        }
    }

    /// The bounds enclose surface changes. Reuse the same scene and surveyed
    /// supports for successive edits.
    pub(crate) fn update(&mut self, world: &IslandWorld, min: Vec2, max: Vec2) -> FloraUpdate {
        assert_eq!(world.seed, self.seed, "a new seed needs a new flora cache");
        assert!(
            self.vertex_base.is_some(),
            "install flora geometry before editing it"
        );
        let mut report = FloraUpdate::default();
        if min.is_finite() && max.is_finite() && min.cmple(max).all() {
            let bounds = DirtyBounds { min, max };
            self.grass.update(world, bounds, &mut report);
            self.anchors.update(world, bounds, &mut report);
        } else {
            self.anchors.moved.clear();
            self.grass.dirty.clear();
        }
        report
    }

    pub(crate) fn grass_instances(&self) -> &[GrassInstance] {
        &self.grass.instances
    }

    pub(crate) fn grass_dirty_spans(&self) -> &[Range<usize>] {
        &self.grass.dirty
    }

    /// Install the initial mesh once, freeing its separate CPU allocation.
    pub(crate) fn append_solid_geometry(&mut self, geometry: &mut IslandGeometry) {
        let mut pending = self
            .pending_mesh
            .take()
            .expect("install flora geometry only once");
        let start = geometry.solid_vertices.len();
        self.vertex_base = Some(start);
        geometry.solid_vertices.append(&mut pending.solid_vertices);
        geometry
            .solid_indices
            .extend(pending.solid_indices.into_iter().map(|i| i + start as u32));
    }

    /// Re-seat only affected flora in the geometry installed by this cache.
    /// Original per-vertex heights avoid accumulated rounding across edits.
    pub(crate) fn patch_solid_geometry(&self, geometry: &mut IslandGeometry) -> Vec<Range<usize>> {
        let start = self
            .vertex_base
            .expect("install flora geometry before patching it");
        self.anchors
            .moved
            .iter()
            .map(|&id| {
                let plant = &self.anchors.plants[id];
                let range = (start + plant.vertices.start)..(start + plant.vertices.end);
                let offset = plant.current_support - plant.initial_support;
                for (vertex, &original_height) in geometry.solid_vertices[range.clone()]
                    .iter_mut()
                    .zip(&self.anchors.baseline_heights[plant.heights.clone()])
                {
                    vertex.position[1] = if offset == 0.0 {
                        original_height
                    } else {
                        original_height + offset
                    };
                }
                range
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use foreplay_terrain::HeightField;

    use super::*;
    use crate::fernbank_island::{
        arch_mesh::build_island_geometry_with_flora,
        pcg_flora::{build_dryad_flora_and_rocks, build_grass_instances},
        types::ISLAND_SEED,
    };

    fn grass_by_id(grid: &GrassGrid) -> BTreeMap<(usize, u16), GrassInstance> {
        grid.rows
            .iter()
            .enumerate()
            .flat_map(|(z, row)| {
                row.iter()
                    .map(move |&(x, slot)| ((z, x), grid.instances[slot as usize]))
            })
            .collect()
    }

    fn apply_grass_upload(cache: &FloraCache, gpu_grass: &mut Vec<GrassInstance>) {
        gpu_grass.resize_with(cache.grass_instances().len(), bytemuck::Zeroable::zeroed);
        for span in cache.grass_dirty_spans() {
            gpu_grass[span.clone()].copy_from_slice(&cache.grass_instances()[span.clone()]);
        }
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(gpu_grass),
            bytemuck::cast_slice::<_, u8>(cache.grass_instances())
        );
    }

    #[test]
    fn local_flora_matches_grass_recook_and_restores_original_support_on_undo() {
        let baseline = IslandWorld::new(ISLAND_SEED);
        let mut cache = FloraCache::new(&baseline);
        let center = cache.anchors.plants[0].point;
        let min = center - Vec2::splat(5.0);
        let max = center + Vec2::splat(5.0);
        let grid = HeightField::from_data(
            11,
            11,
            min,
            1.0,
            (0..11)
                .flat_map(|z| {
                    (0..11).map(move |x| {
                        let offset = Vec2::new(x as f32 - 5.0, z as f32 - 5.0);
                        0.55 * (1.0 - offset.length() / 5.0).max(0.0).powi(2)
                    })
                })
                .collect(),
        )
        .unwrap();
        let edited = baseline.clone().with_terrain_delta(grid);

        let mut geometry = build_island_geometry_with_flora(&baseline, &mut cache);
        assert!(cache.pending_mesh.is_none());
        let mut reference_mesh = IslandGeometry::default();
        build_dryad_flora_and_rocks(&baseline, &mut reference_mesh);
        let base = cache.vertex_base.unwrap();
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&geometry.solid_vertices[base..]),
            bytemuck::cast_slice::<_, u8>(&reference_mesh.solid_vertices),
        );
        let first_flora_index = geometry.solid_indices.len() - reference_mesh.solid_indices.len();
        assert!(
            geometry.solid_indices[first_flora_index..]
                .iter()
                .zip(&reference_mesh.solid_indices)
                .all(|(&installed, &reference)| installed == reference + base as u32)
        );
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(cache.grass_instances()),
            bytemuck::cast_slice::<_, u8>(&build_grass_instances(&baseline))
        );
        let holdfast = cache
            .anchors
            .plants
            .iter()
            .find(|plant| plant.point.length() > 260.0 && plant.initial_support < 0.0)
            .unwrap();
        let holdfast_vertices = (base + holdfast.vertices.start)..(base + holdfast.vertices.end);
        let initial_vertices = geometry.solid_vertices.clone();
        let initial_grass = grass_by_id(&cache.grass);
        let mut gpu_grass = cache.grass_instances().to_vec();
        let report = cache.update(&edited, min, max);
        let ranges = cache.patch_solid_geometry(&mut geometry);
        apply_grass_upload(&cache, &mut gpu_grass);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&initial_vertices[holdfast_vertices.clone()]),
            bytemuck::cast_slice::<_, u8>(&geometry.solid_vertices[holdfast_vertices])
        );
        assert!(report.grass_candidates_sampled > 0 && report.grass_candidates_sampled < 100);
        assert!(report.grass_updated > 0, "{report:?}");
        assert!(report.solid_roots_reseated > 0, "{report:?}");
        assert_eq!(
            report.solid_vertices_touched,
            ranges.iter().map(Range::len).sum::<usize>()
        );

        let after_grass = grass_by_id(&cache.grass);
        let full_recook = grass_by_id(&GrassGrid::new(&edited));
        assert_eq!(
            after_grass.keys().collect::<Vec<_>>(),
            full_recook.keys().collect::<Vec<_>>()
        );
        for (id, instance) in after_grass {
            assert_eq!(
                bytemuck::bytes_of(&instance),
                bytemuck::bytes_of(&full_recook[&id])
            );
            let point = Vec2::new(instance.root_pos[0], instance.root_pos[2]);
            if !(DirtyBounds { min, max })
                .grow(TERRAIN_NORMAL_RADIUS_M)
                .contains(point)
            {
                assert_eq!(
                    bytemuck::bytes_of(&instance),
                    bytemuck::bytes_of(&initial_grass[&id])
                );
            }
            assert_eq!(
                instance.root_pos[1],
                edited.terrain_height(point.x, point.y) - 0.03
            );
        }
        assert_eq!(
            edited.terrain_height(center.x, center.y),
            cache.anchors.plants[0].current_support
        );
        for (id, (before, after)) in initial_vertices
            .iter()
            .zip(&geometry.solid_vertices)
            .enumerate()
        {
            if !ranges.iter().any(|range| range.contains(&id)) {
                assert_eq!(bytemuck::bytes_of(before), bytemuck::bytes_of(after));
            }
        }

        let duplicate = cache.update(&edited, min, max);
        assert_eq!(duplicate.grass_gpu_slots_touched, 0);
        assert_eq!(duplicate.solid_vertices_touched, 0);
        assert!(cache.patch_solid_geometry(&mut geometry).is_empty());
        assert!(cache.grass_dirty_spans().is_empty());

        cache.update(&baseline, min, max);
        cache.patch_solid_geometry(&mut geometry);
        apply_grass_upload(&cache, &mut gpu_grass);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&initial_vertices),
            bytemuck::cast_slice::<_, u8>(&geometry.solid_vertices)
        );
        let restored_grass = grass_by_id(&cache.grass);
        assert_eq!(restored_grass.len(), initial_grass.len());
        for (id, instance) in restored_grass {
            assert_eq!(
                bytemuck::bytes_of(&instance),
                bytemuck::bytes_of(&initial_grass[&id])
            );
        }

        // Force a habitat threshold crossing in the same window and verify
        // swap-removes and new births never leave stale packed GPU entries.
        let cut_m = -(baseline.terrain_height(center.x, center.y) + 2.0);
        let mut pit = vec![0.0; 11 * 11];
        for row in pit.chunks_exact_mut(11).skip(2).take(7) {
            row[2..9].fill(cut_m);
        }
        let flooded = baseline
            .clone()
            .with_terrain_delta(HeightField::from_data(11, 11, min, 1.0, pit).unwrap());
        let deletion = cache.update(&flooded, min, max);
        assert!(deletion.grass_removed > 0);
        assert!(deletion.grass_gpu_slots_touched > 0);
        apply_grass_upload(&cache, &mut gpu_grass);
        let restoration = cache.update(&baseline, min, max);
        assert_eq!(restoration.grass_added, deletion.grass_removed);
        apply_grass_upload(&cache, &mut gpu_grass);
        assert_eq!(gpu_grass.len(), initial_grass.len());
        println!("Flora update: {report:?}");
    }
}
