// SPDX-License-Identifier: MPL-2.0

use std::{cell::Cell, collections::BTreeSet};

use bevy_math::Vec3;
use foreplay_core::causal_field::{
    FIELD_CHUNK_CELLS, FieldCellCoord, FieldChunk3D, FieldChunkCoord, WorldField, WorldFieldCell32,
};
use foreplay_gameplay::surface::surface_cell_coord;
use foreplay_render::nanite_virtual_stream::{ResidentClusterPool, VramPoolBudget};
use foreplay_render::tessera::{
    CausalFootprintPlan, CausalGripQuery, CausalResponseScope, CausalSweptFootprint,
    plan_causal_grip_footprint,
};

use super::{Vehicle, World};

const VEHICLE_ACTOR: u64 = 1;
const TIMBER_CAMP_TERRAIN: u64 = 1;
const SUPPORT_TOLERANCE_M: f32 = 0.08;
const MAX_COPIES_PER_TICK: usize = 2;
pub(super) const RESIDENT_SLOTS: usize = 8;
const PAGE_BYTES: u64 = (FIELD_CHUNK_CELLS * size_of::<WorldFieldCell32>()) as u64;

#[derive(Debug)]
struct ResidentPage {
    id: u32,
    chunk: FieldChunk3D,
    validated: bool,
}

/// Camera-independent staging for the fixed-tick tire solver. The canonical WorldField
/// keeps durable weather and contact edits across eviction. Validate the complete page
/// before opening a read view for this tick, including edits made within the same epoch.
#[derive(Debug)]
pub(super) struct ActorResponsePages {
    slots: ResidentClusterPool,
    pages: [Option<ResidentPage>; RESIDENT_SLOTS],
    next_id: u32,
    hits: Cell<u64>,
    refreshed: u64,
}

impl ActorResponsePages {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            slots: ResidentClusterPool::new(VramPoolBudget::new(
                capacity.min(RESIDENT_SLOTS) as u64 * PAGE_BYTES,
                PAGE_BYTES,
                u64::from(u32::MAX) * PAGE_BYTES,
            )),
            pages: std::array::from_fn(|_| None),
            next_id: 0,
            hits: Cell::new(0),
            refreshed: 0,
        }
    }

    pub(super) fn prepare(&mut self, field: &WorldField, car: &Vehicle, world: &World<'_>) {
        let capacity = self.slots.budget().max_resident_slots();
        if capacity == 0 {
            return;
        }
        let scope = CausalResponseScope {
            revision: u64::from(field.epoch),
            domain_id: VEHICLE_ACTOR,
        };
        let mut contact_pages = BTreeSet::new();
        let mut swept_pages = BTreeSet::new();
        for wheel in &car.wheels {
            if !wheel.contact || !wheel.attached {
                continue;
            }
            let start = wheel.contact_point;
            let Some(terrain_y) = world
                .0
                .collision
                .heightfield
                .sample_height(start.x, start.z)
            else {
                continue;
            };
            if (terrain_y - start.y).abs() > SUPPORT_TOLERANCE_M {
                continue;
            }
            contact_pages.insert(surface_cell_coord(field, start).to_chunk_and_local().0);
            let end = start + car.vel * (4.0 * super::SIM_DT);
            let reach = car.spec.wheel_radius_m + car.spec.wheel_width_m * 0.5;
            let footprint = CausalSweptFootprint {
                actor_id: VEHICLE_ACTOR,
                surface_id: TIMBER_CAMP_TERRAIN,
                start,
                end,
                half_extent_m: Vec3::new(reach, SUPPORT_TOLERANCE_M, reach),
            };
            // Unbound runtime materials require exact fine reads. The standalone cooker
            // can supply a certified coarse interval once a scene publishes that binding.
            let query = CausalGripQuery {
                threshold_mu: 0.70,
                max_span_mu: 0.08,
            };
            if let Ok(CausalFootprintPlan::Fine { requests }) =
                plan_causal_grip_footprint(field, &Default::default(), scope, footprint, query)
            {
                swept_pages.extend(requests.into_iter().map(|request| request.page.chunk));
            }
        }
        // Solve the immediate contacts first. Keep already resident pages inside the
        // swept demand before filling spare slots with cold predictions.
        let hot_pages = self
            .pages
            .iter()
            .flatten()
            .map(|page| page.chunk.coord)
            .filter(|coord| swept_pages.contains(coord));
        let priorities = contact_pages
            .into_iter()
            .chain(hot_pages)
            .chain(swept_pages.iter().copied());
        let mut wanted = Vec::with_capacity(capacity);
        for coord in priorities {
            if wanted.len() == capacity {
                break;
            }
            if !wanted.contains(&coord) && field.chunks.contains_key(&coord) {
                wanted.push(coord);
            }
        }
        self.prepare_chunks(field, &wanted);
    }

    fn prepare_chunks(&mut self, field: &WorldField, wanted: &[FieldChunkCoord]) {
        self.slots.begin_frame();
        for page in self.pages.iter_mut().flatten() {
            page.validated = wanted.contains(&page.chunk.coord)
                && field.chunks.get(&page.chunk.coord) == Some(&page.chunk);
            if page.validated {
                self.slots.touch_page(page.id);
            }
        }
        let mut copies = 0;
        for coord in wanted {
            if copies == MAX_COPIES_PER_TICK {
                break;
            }
            let Some(source) = field.chunks.get(coord) else {
                continue;
            };
            if let Some(page) = self
                .pages
                .iter_mut()
                .flatten()
                .find(|page| page.chunk.coord == *coord)
            {
                if !page.validated {
                    page.chunk.clone_from(source);
                    page.validated = true;
                    self.slots.touch_page(page.id);
                    copies += 1;
                    self.refreshed += 1;
                }
                continue;
            }
            let Some(next_id) = self.next_id.checked_add(1) else {
                break;
            };
            let Some((slot, _)) = self.slots.stream_in_page(self.next_id) else {
                break;
            };
            self.pages[slot as usize] = Some(ResidentPage {
                id: self.next_id,
                chunk: source.clone(),
                validated: true,
            });
            self.next_id = next_id;
            copies += 1;
        }
    }

    pub(super) fn read(&self, coord: FieldCellCoord) -> Option<WorldFieldCell32> {
        let (key, [x, y, z]) = coord.to_chunk_and_local();
        let page = self
            .pages
            .iter()
            .flatten()
            .find(|page| page.validated && page.chunk.coord == key)?;
        let index = FieldChunk3D::local_index(x, y, z);
        if !page.chunk.is_populated(index) {
            return None;
        }
        self.hits.set(self.hits.get().saturating_add(1));
        page.chunk.cells.get(index).copied()
    }

    #[cfg(test)]
    pub(super) fn receipt(&self) -> (u64, u64, u64, u64, u64) {
        (
            self.hits.get(),
            self.slots.total_stream_ins(),
            self.slots.total_evictions(),
            self.refreshed,
            self.slots.used_vram_bytes(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_core::causal_field::ResponseCardId;

    #[test]
    fn actor_response_pages_bound_copies_fall_back_and_reject_stale_same_epoch() {
        let coord = |n| FieldCellCoord {
            x: n * 8,
            y: 0,
            z: 0,
        };
        let key = |n| coord(n).to_chunk_and_local().0;
        let mut field = WorldField::new(0.8);
        let dry = WorldFieldCell32::with_card(ResponseCardId::Granite, 12.0);
        let wet = WorldFieldCell32::with_card(ResponseCardId::MuddyLoam, 12.0);
        for n in 0..4 {
            field.set_cell(coord(n), dry);
        }
        let mut pages = ActorResponsePages::new(3);
        let wanted = [key(0), key(1), key(2)];
        pages.prepare_chunks(&field, &wanted);
        assert!(pages.read(coord(2)).is_none());
        assert_eq!(pages.receipt().1, 2);
        pages.prepare_chunks(&field, &wanted);
        assert_eq!(pages.read(coord(2)), field.get_cell(coord(2)).copied());
        assert_eq!(pages.receipt().4, 3 * PAGE_BYTES);
        for n in 0..3 {
            field.set_cell(coord(n), wet);
        }
        pages.prepare_chunks(&field, &wanted);
        assert_eq!(pages.read(coord(0)), field.get_cell(coord(0)).copied());
        assert!(pages.read(coord(2)).is_none());
        assert_eq!(pages.receipt().3, 2);
        pages.prepare_chunks(&field, &[key(2), key(3)]);
        assert_eq!(pages.read(coord(2)), field.get_cell(coord(2)).copied());
        assert!(pages.read(coord(0)).is_none());
        assert_eq!(pages.receipt().2, 1);
    }
}
