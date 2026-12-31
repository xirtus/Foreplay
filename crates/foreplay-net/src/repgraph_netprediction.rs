// SPDX-License-Identifier: MPL-2.0
//! UE 5.9 `ReplicationGraph` 2D Spatial Dormancy Grid & `NetworkPrediction` Generic Fixed-Tick Rewind.
//!
//! Clean-room `MPL-2.0` Rust netcode covering Roadmap `#081–#083`:
//! - **ReplicationGraph (`ReplicationGraphGrid2D`, `RepActorRoutingClass`, `RepDormancyState`):**
//!   Replaces $O(N_{\text{clients}} \times N_{\text{actors}})$ relevancy scans with $O(k)$ 2D
//!   spatial grid cell gathering, `AlwaysRelevant` broadcast lists, zero-CPU-scan `SpatialDormant`
//!   actors woken exclusively on `flush_dormancy(actor_id)`, and once-per-client `TearOff` delivery.
//! - **NetworkPrediction (`PredictedTickEntry<S, I>`, `NetworkPredictionBuffer<S, I>`):**
//!   Power-of-two generic fixed-tick prediction ring buffer supporting tolerance-gated server
//!   reconciliation, deterministic replay of `(server_tick + 1)..=latest_predicted_tick` only on
//!   misprediction, and exponential decay of `visual_smoothing_offset: [f32; 3]`.

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::{Quat, Vec3};
use foreplay_core::causal_field::FieldChunkCoord;

#[inline]
fn sanitize_f32(val: f32, fallback: f32) -> f32 {
    if val.is_finite() { val } else { fallback }
}

#[inline]
fn sanitize_pos(pos: [f32; 3]) -> [f32; 3] {
    [
        sanitize_f32(pos[0], 0.0),
        sanitize_f32(pos[1], 0.0),
        sanitize_f32(pos[2], 0.0),
    ]
}

#[inline]
fn dist_sq_3d(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

/// Replication graph routing category mirroring UE 5.9 `UReplicationGraph` node classes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RepActorRoutingClass {
    /// Global game state, raid bosses, or squad anchors replicated to every client.
    AlwaysRelevant,
    /// Moving dynamic entities bucketed into $O(1)$ 2D spatial cells.
    SpatialDynamic,
    /// Sleeping static/interactive props (chests, doors) incurring zero scan until `flush_dormancy`.
    SpatialDormant,
    /// Ragdolls/debris delivered in a single final packet per client before handing off to local physics.
    TearOff,
}

/// Dormancy lifecycle state mirroring UE 5.9 `ENetDormancy` / `UReplicationGraphNode_DormancyNode`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RepDormancyState {
    Awake,
    DormantInitial,
    DormantAll,
    FlushedPending,
}

/// 2D horizontal coordinate plane used for spatial cell bucketing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum RepGridPlane2D {
    /// Bevy / Godot / Foreplay Y-up horizontal ground plane `(x, z)`.
    #[default]
    XZ,
    /// Unreal-style Z-up horizontal ground plane `(x, y)`.
    XY,
}

/// Per-gather instrumentation metrics verifying $O(k)$ spatial culling and dormancy skipping.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct RepGraphGatherStats {
    pub cells_visited: usize,
    pub always_relevant_scanned: usize,
    pub dynamic_actors_scanned: usize,
    pub dirty_dormant_actors_scanned: usize,
    pub sleeping_dormant_actors_total: usize,
    pub tear_off_actors_scanned: usize,
    pub actors_returned: usize,
}

#[derive(Clone, Copy, Debug)]
struct ActorRecord {
    routing: RepActorRoutingClass,
    pos: [f32; 3],
    cell: (i32, i32),
    bucket_idx: usize,
    dormancy: RepDormancyState,
    dormancy_epoch: u64,
    in_dirty_dormant_queue: bool,
    tear_off_global: bool,
}

/// 2D spatial dormancy replication graph mirroring UE 5.9 `UReplicationGraphNode_GridSpatialization2D`.
///
/// Separates `AlwaysRelevant`, `SpatialDynamic`, `SpatialDormant`, and `TearOff` routing classes
/// so per-client interest gathering touches only overlapping grid cells, `AlwaysRelevant` actors,
/// and explicitly flushed dirty-dormant actors in $O(k)$ rather than $O(N_{\text{clients}} \times N_{\text{actors}})$.
#[derive(Clone, Debug)]
pub struct ReplicationGraphGrid2D {
    cell_size_m: f32,
    plane: RepGridPlane2D,
    actors: BTreeMap<u64, ActorRecord>,
    always_relevant: Vec<u64>,
    dynamic_cells: BTreeMap<(i32, i32), Vec<u64>>,
    dirty_dormant_cells: BTreeMap<(i32, i32), Vec<u64>>,
    tear_off_cells: BTreeMap<(i32, i32), Vec<u64>>,
    global_tear_off: Vec<u64>,
    dormant_total_count: usize,
    /// Tracks last replicated `dormancy_epoch` for `(client_id, actor_id)` so each flush delivers once per client.
    client_dormancy_epochs: BTreeMap<(u64, u64), u64>,
    /// Tracks `(client_id, actor_id)` pairs that have already received their single `TearOff` packet.
    tear_off_delivered: BTreeSet<(u64, u64)>,
    /// Reusable sorted scratch buffer for cell gather queries (zero-alloc in steady state).
    scratch_cells_to_visit: Vec<(i32, i32)>,
    last_gather_stats: RepGraphGatherStats,
}

impl ReplicationGraphGrid2D {
    /// Construct a 2D spatial replication grid on the default Y-up `(x, z)` horizontal plane.
    #[must_use]
    pub fn new(cell_size_m: f32) -> Self {
        Self::with_plane(cell_size_m, RepGridPlane2D::XZ)
    }

    /// Construct a 2D spatial replication grid with an explicit [`RepGridPlane2D`].
    #[must_use]
    pub fn with_plane(cell_size_m: f32, plane: RepGridPlane2D) -> Self {
        let size = sanitize_f32(cell_size_m, 50.0).max(0.25);
        Self {
            cell_size_m: size,
            plane,
            actors: BTreeMap::new(),
            always_relevant: Vec::new(),
            dynamic_cells: BTreeMap::new(),
            dirty_dormant_cells: BTreeMap::new(),
            tear_off_cells: BTreeMap::new(),
            global_tear_off: Vec::new(),
            dormant_total_count: 0,
            client_dormancy_epochs: BTreeMap::new(),
            tear_off_delivered: BTreeSet::new(),
            scratch_cells_to_visit: Vec::new(),
            last_gather_stats: RepGraphGatherStats::default(),
        }
    }

    #[must_use]
    pub const fn cell_size_m(&self) -> f32 {
        self.cell_size_m
    }

    #[must_use]
    pub fn actor_count(&self) -> usize {
        self.actors.len()
    }

    #[must_use]
    pub const fn dormant_actor_count(&self) -> usize {
        self.dormant_total_count
    }

    #[must_use]
    pub const fn last_gather_stats(&self) -> RepGraphGatherStats {
        self.last_gather_stats
    }

    #[inline]
    fn extract_2d(&self, pos: [f32; 3]) -> (f32, f32) {
        match self.plane {
            RepGridPlane2D::XZ => (pos[0], pos[2]),
            RepGridPlane2D::XY => (pos[0], pos[1]),
        }
    }

    #[inline]
    fn cell_for_pos(&self, pos: [f32; 3]) -> (i32, i32) {
        let (x, y) = self.extract_2d(pos);
        let cx = (x / self.cell_size_m)
            .floor()
            .clamp(-1_000_000.0, 1_000_000.0) as i32;
        let cy = (y / self.cell_size_m)
            .floor()
            .clamp(-1_000_000.0, 1_000_000.0) as i32;
        (cx, cy)
    }

    fn detach_from_current_bucket(&mut self, actor_id: u64, rec: ActorRecord) {
        match rec.routing {
            RepActorRoutingClass::AlwaysRelevant => {
                Self::swap_remove_from_vec(
                    &mut self.always_relevant,
                    &mut self.actors,
                    rec.bucket_idx,
                    actor_id,
                );
            }
            RepActorRoutingClass::SpatialDynamic => {
                Self::swap_remove_from_cell_map(
                    &mut self.dynamic_cells,
                    &mut self.actors,
                    rec.cell,
                    rec.bucket_idx,
                    actor_id,
                );
            }
            RepActorRoutingClass::SpatialDormant => {
                self.dormant_total_count = self.dormant_total_count.saturating_sub(1);
                if rec.in_dirty_dormant_queue {
                    Self::swap_remove_from_cell_map(
                        &mut self.dirty_dormant_cells,
                        &mut self.actors,
                        rec.cell,
                        rec.bucket_idx,
                        actor_id,
                    );
                }
            }
            RepActorRoutingClass::TearOff => {
                if rec.tear_off_global {
                    Self::swap_remove_from_vec(
                        &mut self.global_tear_off,
                        &mut self.actors,
                        rec.bucket_idx,
                        actor_id,
                    );
                } else {
                    Self::swap_remove_from_cell_map(
                        &mut self.tear_off_cells,
                        &mut self.actors,
                        rec.cell,
                        rec.bucket_idx,
                        actor_id,
                    );
                }
            }
        }
    }

    fn swap_remove_from_vec(
        vec: &mut Vec<u64>,
        actors: &mut BTreeMap<u64, ActorRecord>,
        idx: usize,
        expected_id: u64,
    ) {
        if idx < vec.len() {
            debug_assert_eq!(vec[idx], expected_id);
            vec.swap_remove(idx);
            if let Some(&moved_id) = vec.get(idx)
                && let Some(moved) = actors.get_mut(&moved_id)
            {
                moved.bucket_idx = idx;
            }
        }
    }

    fn swap_remove_from_cell_map(
        map: &mut BTreeMap<(i32, i32), Vec<u64>>,
        actors: &mut BTreeMap<u64, ActorRecord>,
        cell: (i32, i32),
        idx: usize,
        expected_id: u64,
    ) {
        if let Some(vec) = map.get_mut(&cell) {
            Self::swap_remove_from_vec(vec, actors, idx, expected_id);
            if vec.is_empty() {
                map.remove(&cell);
            }
        }
    }

    /// Add or re-register an actor into the replication graph under `routing`.
    pub fn add_actor(&mut self, actor_id: u64, pos: [f32; 3], routing: RepActorRoutingClass) {
        if let Some(existing) = self.actors.remove(&actor_id) {
            self.detach_from_current_bucket(actor_id, existing);
        }

        let clean_pos = sanitize_pos(pos);
        let cell = self.cell_for_pos(clean_pos);

        let (bucket_idx, dormancy, tear_off_global) = match routing {
            RepActorRoutingClass::AlwaysRelevant => {
                let idx = self.always_relevant.len();
                self.always_relevant.push(actor_id);
                (idx, RepDormancyState::Awake, false)
            }
            RepActorRoutingClass::SpatialDynamic => {
                let vec = self.dynamic_cells.entry(cell).or_default();
                let idx = vec.len();
                vec.push(actor_id);
                (idx, RepDormancyState::Awake, false)
            }
            RepActorRoutingClass::SpatialDormant => {
                self.dormant_total_count += 1;
                (0, RepDormancyState::DormantInitial, false)
            }
            RepActorRoutingClass::TearOff => {
                let vec = self.tear_off_cells.entry(cell).or_default();
                let idx = vec.len();
                vec.push(actor_id);
                (idx, RepDormancyState::Awake, false)
            }
        };

        self.actors.insert(
            actor_id,
            ActorRecord {
                routing,
                pos: clean_pos,
                cell,
                bucket_idx,
                dormancy,
                dormancy_epoch: 0,
                in_dirty_dormant_queue: false,
                tear_off_global,
            },
        );
    }

    /// Remove an actor completely from the graph and clear associated tracking metadata.
    pub fn remove_actor(&mut self, actor_id: u64) -> bool {
        let Some(rec) = self.actors.remove(&actor_id) else {
            return false;
        };
        self.detach_from_current_bucket(actor_id, rec);
        self.client_dormancy_epochs
            .retain(|&(_, aid), _| aid != actor_id);
        self.tear_off_delivered.retain(|&(_, aid)| aid != actor_id);
        true
    }

    /// Update a tracked actor's world position, migrating grid cells in $O(1)$ if boundaries crossed.
    pub fn update_actor_position(&mut self, actor_id: u64, new_pos: [f32; 3]) -> bool {
        let clean_pos = sanitize_pos(new_pos);
        let new_cell = self.cell_for_pos(clean_pos);

        let Some(mut rec) = self.actors.get(&actor_id).copied() else {
            return false;
        };

        if rec.cell != new_cell {
            match rec.routing {
                RepActorRoutingClass::SpatialDynamic => {
                    Self::swap_remove_from_cell_map(
                        &mut self.dynamic_cells,
                        &mut self.actors,
                        rec.cell,
                        rec.bucket_idx,
                        actor_id,
                    );
                    let dst = self.dynamic_cells.entry(new_cell).or_default();
                    rec.bucket_idx = dst.len();
                    dst.push(actor_id);
                }
                RepActorRoutingClass::SpatialDormant => {
                    if rec.in_dirty_dormant_queue {
                        Self::swap_remove_from_cell_map(
                            &mut self.dirty_dormant_cells,
                            &mut self.actors,
                            rec.cell,
                            rec.bucket_idx,
                            actor_id,
                        );
                        let dst = self.dirty_dormant_cells.entry(new_cell).or_default();
                        rec.bucket_idx = dst.len();
                        dst.push(actor_id);
                    }
                }
                RepActorRoutingClass::TearOff if !rec.tear_off_global => {
                    Self::swap_remove_from_cell_map(
                        &mut self.tear_off_cells,
                        &mut self.actors,
                        rec.cell,
                        rec.bucket_idx,
                        actor_id,
                    );
                    let dst = self.tear_off_cells.entry(new_cell).or_default();
                    rec.bucket_idx = dst.len();
                    dst.push(actor_id);
                }
                RepActorRoutingClass::AlwaysRelevant | RepActorRoutingClass::TearOff => {}
            }
            rec.cell = new_cell;
        }

        rec.pos = clean_pos;
        if let Some(slot) = self.actors.get_mut(&actor_id) {
            *slot = rec;
        }
        true
    }

    /// Wake a `SpatialDormant` actor for a single replication update mirroring `FlushNetDormancy`.
    ///
    /// Returns `true` if the actor exists and is routed as `SpatialDormant`.
    pub fn flush_dormancy(&mut self, actor_id: u64) -> bool {
        let Some(rec) = self.actors.get_mut(&actor_id) else {
            return false;
        };
        if rec.routing != RepActorRoutingClass::SpatialDormant {
            return false;
        }
        rec.dormancy_epoch = rec.dormancy_epoch.saturating_add(1);
        rec.dormancy = RepDormancyState::FlushedPending;
        if !rec.in_dirty_dormant_queue {
            let vec = self.dirty_dormant_cells.entry(rec.cell).or_default();
            rec.bucket_idx = vec.len();
            vec.push(actor_id);
            rec.in_dirty_dormant_queue = true;
        }
        true
    }

    /// Return a flushed dormant actor back to sleeping `DormantAll`, removing it from the dirty queue.
    pub fn reset_dormancy_to_sleep(&mut self, actor_id: u64) -> bool {
        let Some((routing, cell, bucket_idx, in_dirty)) = self
            .actors
            .get(&actor_id)
            .map(|r| (r.routing, r.cell, r.bucket_idx, r.in_dirty_dormant_queue))
        else {
            return false;
        };
        if routing != RepActorRoutingClass::SpatialDormant {
            return false;
        }
        if in_dirty {
            Self::swap_remove_from_cell_map(
                &mut self.dirty_dormant_cells,
                &mut self.actors,
                cell,
                bucket_idx,
                actor_id,
            );
        }
        if let Some(rec) = self.actors.get_mut(&actor_id) {
            rec.dormancy = RepDormancyState::DormantAll;
            rec.in_dirty_dormant_queue = false;
            rec.bucket_idx = 0;
        }
        true
    }

    /// Clear the per-frame flushed dormant queue after all clients have gathered this server frame.
    pub fn end_replication_frame(&mut self) {
        for list in self.dirty_dormant_cells.values() {
            for &id in list {
                if let Some(rec) = self.actors.get_mut(&id) {
                    rec.in_dirty_dormant_queue = false;
                    rec.bucket_idx = 0;
                    if rec.routing == RepActorRoutingClass::SpatialDormant {
                        rec.dormancy = RepDormancyState::DormantAll;
                    }
                }
            }
        }
        self.dirty_dormant_cells.clear();
    }

    /// Transition an existing actor into `TearOff` mode (delivered one final time per client).
    pub fn tear_off_actor(&mut self, actor_id: u64) -> bool {
        let Some(rec) = self.actors.get(&actor_id).copied() else {
            return false;
        };
        if rec.routing == RepActorRoutingClass::TearOff {
            return true;
        }
        self.detach_from_current_bucket(actor_id, rec);

        let tear_off_global = rec.routing == RepActorRoutingClass::AlwaysRelevant;
        let new_bucket_idx = if tear_off_global {
            let idx = self.global_tear_off.len();
            self.global_tear_off.push(actor_id);
            idx
        } else {
            let vec = self.tear_off_cells.entry(rec.cell).or_default();
            let idx = vec.len();
            vec.push(actor_id);
            idx
        };

        if let Some(slot) = self.actors.get_mut(&actor_id) {
            slot.routing = RepActorRoutingClass::TearOff;
            slot.bucket_idx = new_bucket_idx;
            slot.dormancy = RepDormancyState::Awake;
            slot.in_dirty_dormant_queue = false;
            slot.tear_off_global = tear_off_global;
        }
        true
    }

    /// Query the dormancy state of a tracked actor.
    #[must_use]
    pub fn dormancy_state(&self, actor_id: u64) -> Option<RepDormancyState> {
        self.actors.get(&actor_id).map(|r| r.dormancy)
    }

    /// Forget per-client delivery tracking when a client disconnects.
    pub fn unregister_client(&mut self, client_id: u64) {
        self.client_dormancy_epochs
            .retain(|&(cid, _), _| cid != client_id);
        self.tear_off_delivered.retain(|&(cid, _)| cid != client_id);
    }

    /// Gather all relevant actor IDs for `client_id` within `cull_radius_m` around `view_pos`.
    ///
    /// Complexity: touches ONLY overlapping grid cells + `AlwaysRelevant` + dirty-dormant list ($O(k)$),
    /// completely skipping sleeping `SpatialDormant` actors and already-delivered `TearOff` packets.
    pub fn gather_relevant_actors_for_client(
        &mut self,
        client_id: u64,
        view_pos: [f32; 3],
        cull_radius_m: f32,
    ) -> Vec<u64> {
        let vpos = sanitize_pos(view_pos);
        let radius = sanitize_f32(cull_radius_m, 0.0).max(0.0);
        let radius_sq = radius * radius;

        let mut stats = RepGraphGatherStats {
            always_relevant_scanned: self.always_relevant.len(),
            sleeping_dormant_actors_total: self.dormant_total_count,
            ..RepGraphGatherStats::default()
        };

        let mut result = Vec::with_capacity(self.always_relevant.len() + 16);

        // 1. AlwaysRelevant actors
        result.extend_from_slice(&self.always_relevant);

        // Global TearOff actors (were AlwaysRelevant when torn off)
        for &aid in &self.global_tear_off {
            stats.tear_off_actors_scanned += 1;
            if self.tear_off_delivered.insert((client_id, aid)) {
                result.push(aid);
            }
        }

        // 2. Determine overlapping 2D grid cells
        let (vx, vy) = self.extract_2d(vpos);
        let min_cx = ((vx - radius) / self.cell_size_m)
            .floor()
            .clamp(-1_000_000.0, 1_000_000.0) as i32;
        let max_cx = ((vx + radius) / self.cell_size_m)
            .floor()
            .clamp(-1_000_000.0, 1_000_000.0) as i32;
        let min_cy = ((vy - radius) / self.cell_size_m)
            .floor()
            .clamp(-1_000_000.0, 1_000_000.0) as i32;
        let max_cy = ((vy + radius) / self.cell_size_m)
            .floor()
            .clamp(-1_000_000.0, 1_000_000.0) as i32;

        let span_cells = (i64::from(max_cx) - i64::from(min_cx) + 1)
            * (i64::from(max_cy) - i64::from(min_cy) + 1);
        let mut cells_to_visit = std::mem::take(&mut self.scratch_cells_to_visit);
        cells_to_visit.clear();
        if span_cells <= 4096 {
            cells_to_visit.reserve(span_cells as usize);
            for cx in min_cx..=max_cx {
                for cy in min_cy..=max_cy {
                    cells_to_visit.push((cx, cy));
                }
            }
        } else {
            let range_start = (min_cx, min_cy);
            let range_end = (max_cx, max_cy);
            for (&cell, _) in self.dynamic_cells.range(range_start..=range_end) {
                if cell.1 >= min_cy && cell.1 <= max_cy {
                    cells_to_visit.push(cell);
                }
            }
            for (&cell, _) in self.dirty_dormant_cells.range(range_start..=range_end) {
                if cell.1 >= min_cy && cell.1 <= max_cy {
                    cells_to_visit.push(cell);
                }
            }
            for (&cell, _) in self.tear_off_cells.range(range_start..=range_end) {
                if cell.1 >= min_cy && cell.1 <= max_cy {
                    cells_to_visit.push(cell);
                }
            }
            cells_to_visit.sort_unstable();
            cells_to_visit.dedup();
        }

        stats.cells_visited = cells_to_visit.len();

        for &cell in &cells_to_visit {
            if let Some(dyn_list) = self.dynamic_cells.get(&cell) {
                stats.dynamic_actors_scanned += dyn_list.len();
                for &aid in dyn_list {
                    if let Some(rec) = self.actors.get(&aid)
                        && dist_sq_3d(rec.pos, vpos) <= radius_sq
                    {
                        result.push(aid);
                    }
                }
            }

            if let Some(dirty_list) = self.dirty_dormant_cells.get(&cell) {
                stats.dirty_dormant_actors_scanned += dirty_list.len();
                for &aid in dirty_list {
                    if let Some(rec) = self.actors.get(&aid)
                        && dist_sq_3d(rec.pos, vpos) <= radius_sq
                    {
                        let last_seen = self
                            .client_dormancy_epochs
                            .get(&(client_id, aid))
                            .copied()
                            .unwrap_or(0);
                        if last_seen < rec.dormancy_epoch {
                            self.client_dormancy_epochs
                                .insert((client_id, aid), rec.dormancy_epoch);
                            result.push(aid);
                        }
                    }
                }
            }

            if let Some(tear_list) = self.tear_off_cells.get(&cell) {
                stats.tear_off_actors_scanned += tear_list.len();
                for &aid in tear_list {
                    if let Some(rec) = self.actors.get(&aid)
                        && dist_sq_3d(rec.pos, vpos) <= radius_sq
                        && self.tear_off_delivered.insert((client_id, aid))
                    {
                        result.push(aid);
                    }
                }
            }
        }

        self.scratch_cells_to_visit = cells_to_visit;
        stats.actors_returned = result.len();
        self.last_gather_stats = stats;
        result
    }

    /// Registers a [`FieldChunkCoord`] as a `SpatialDormant` causal-field actor at `chunk_center`.
    ///
    /// Returns the deterministic actor ID (`>= 2^63`) or `None` if coordinates exceed encodable bounds.
    pub fn register_causal_chunk(
        &mut self,
        coord: FieldChunkCoord,
        chunk_center: [f32; 3],
    ) -> Option<u64> {
        let actor_id = causal_chunk_actor_id(coord)?;
        self.add_actor(actor_id, chunk_center, RepActorRoutingClass::SpatialDormant);
        Some(actor_id)
    }

    /// Wakes a registered `SpatialDormant` causal chunk for replication on the current frame.
    pub fn flush_causal_chunk(&mut self, coord: FieldChunkCoord) -> bool {
        let Some(actor_id) = causal_chunk_actor_id(coord) else {
            return false;
        };
        self.flush_dormancy(actor_id)
    }

    /// Gathers dirty/flushed causal chunks relevant to `client_id` within `cull_radius_m`.
    pub fn gather_relevant_causal_chunks_for_client(
        &mut self,
        client_id: u64,
        view_pos: [f32; 3],
        cull_radius_m: f32,
    ) -> Vec<FieldChunkCoord> {
        self.gather_relevant_actors_for_client(client_id, view_pos, cull_radius_m)
            .into_iter()
            .filter_map(decode_causal_chunk_actor_id)
            .collect()
    }
}

/// Bit flag reserving the upper half of `u64` actor IDs for [`FieldChunkCoord`] actors.
const CAUSAL_CHUNK_ACTOR_TAG: u64 = 1u64 << 63;

/// Encodes a [`FieldChunkCoord`] into a deterministic `u64` actor ID (`>= 2^63`) for [`ReplicationGraphGrid2D`].
#[must_use]
pub const fn causal_chunk_actor_id(coord: FieldChunkCoord) -> Option<u64> {
    if coord.x < -1_048_576
        || coord.x > 1_048_575
        || coord.y < -524_288
        || coord.y > 524_287
        || coord.z < -1_048_576
        || coord.z > 1_048_575
    {
        return None;
    }
    let ux = ((coord.x + 1_048_576) as u64) & 0x1F_FFFF;
    let uy = ((coord.y + 524_288) as u64) & 0xF_FFFF;
    let uz = ((coord.z + 1_048_576) as u64) & 0x1F_FFFF;
    Some(CAUSAL_CHUNK_ACTOR_TAG | ux | (uy << 21) | (uz << 41))
}

/// Decodes a `u64` actor ID produced by [`causal_chunk_actor_id`] back into its [`FieldChunkCoord`].
#[must_use]
pub const fn decode_causal_chunk_actor_id(actor_id: u64) -> Option<FieldChunkCoord> {
    if (actor_id & CAUSAL_CHUNK_ACTOR_TAG) == 0 || ((actor_id >> 62) & 1) != 0 {
        return None;
    }
    let ux = (actor_id & 0x1F_FFFF) as i32;
    let uy = ((actor_id >> 21) & 0xF_FFFF) as i32;
    let uz = ((actor_id >> 41) & 0x1F_FFFF) as i32;
    Some(FieldChunkCoord {
        x: ux - 1_048_576,
        y: uy - 524_288,
        z: uz - 1_048_576,
    })
}

/// Fixed-tick ring buffer entry storing predicted state `S` produced by applying `I` at `tick`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PredictedTickEntry<S, I> {
    pub tick: u64,
    pub state: S,
    pub input: I,
}

/// Configuration for [`NetworkPredictionBuffer`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct NetworkPredictionConfig {
    /// Fixed deterministic simulation delta time in seconds.
    pub fixed_dt_secs: f32,
    /// Exponential decay rate $\lambda$ (`1/s`) applied via $e^{-\lambda \Delta t}$ to `visual_smoothing_offset`.
    pub visual_smoothing_decay_rate: f32,
    /// Position error threshold (meters) above which corrections snap immediately (e.g. teleports).
    pub snap_teleport_threshold_m: f32,
}

/// An optional covariance ellipse for render offsets after authoritative replay.
#[derive(Clone, Copy, Debug)]
pub struct GaussianVisualEnvelope {
    orientation: Quat,
    radii_m: Vec3,
}

impl GaussianVisualEnvelope {
    #[must_use]
    pub fn new(orientation: Quat, sigma_m: Vec3, standard_deviations: f32) -> Option<Self> {
        let radii_m = sigma_m * standard_deviations;
        if !orientation.is_finite()
            || !orientation.is_normalized()
            || !radii_m.is_finite()
            || radii_m.min_element() <= 0.0
            || sigma_m.min_element() <= 0.0
            || !standard_deviations.is_finite()
            || standard_deviations <= 0.0
        {
            return None;
        }
        Some(Self {
            orientation,
            radii_m,
        })
    }
}

impl Default for NetworkPredictionConfig {
    fn default() -> Self {
        Self {
            fixed_dt_secs: 1.0 / 60.0,
            visual_smoothing_decay_rate: 12.0,
            snap_teleport_threshold_m: 8.0,
        }
    }
}

/// Outcome returned by [`NetworkPredictionBuffer::reconcile_with_server`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ReconcileOutcome {
    /// Authoritative server state matched predicted state within tolerance (0 replay ticks).
    AcceptedNoReplay {
        server_tick: u64,
        confirmed_tick: u64,
    },
    /// Misprediction detected; snapped `server_tick` to authority and replayed `(server_tick + 1)..=latest_predicted_tick`.
    MispredictedReplayed {
        server_tick: u64,
        latest_predicted_tick: u64,
        replayed_ticks: usize,
        visual_correction_delta: [f32; 3],
    },
    /// Server tick was overwritten because RTT exceeded ring buffer capacity.
    StaleServerTick {
        server_tick: u64,
        oldest_retained_tick: u64,
    },
    /// Server tick was ahead of any locally predicted tick (or buffer is empty).
    FutureOrMissingTick {
        server_tick: u64,
        latest_predicted_tick: Option<u64>,
    },
}

/// Generic power-of-two fixed-tick client prediction & rollback ring buffer mirroring UE 5.9
/// `TNetworkPredictionBuffer` + `TFixedRollbackService` + `TFixedSmoothingService`.
#[derive(Clone, Debug)]
pub struct NetworkPredictionBuffer<S, I> {
    entries: Vec<Option<PredictedTickEntry<S, I>>>,
    mask: usize,
    latest_predicted_tick: Option<u64>,
    confirmed_tick: Option<u64>,
    pub config: NetworkPredictionConfig,
    /// Visual presentation offset decayed exponentially so reconciliation corrections never snap the camera.
    pub visual_smoothing_offset: [f32; 3],
    reconcile_count: u64,
    replay_tick_count: u64,
}

impl<S: Clone, I: Clone> NetworkPredictionBuffer<S, I> {
    /// Construct a ring buffer rounded up to the next power-of-two capacity (`>= 4`).
    #[must_use]
    pub fn new(capacity: usize, config: NetworkPredictionConfig) -> Self {
        let cap = capacity.max(4).next_power_of_two();
        Self {
            entries: vec![None; cap],
            mask: cap - 1,
            latest_predicted_tick: None,
            confirmed_tick: None,
            config,
            visual_smoothing_offset: [0.0; 3],
            reconcile_count: 0,
            replay_tick_count: 0,
        }
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub const fn latest_predicted_tick(&self) -> Option<u64> {
        self.latest_predicted_tick
    }

    #[must_use]
    pub const fn confirmed_tick(&self) -> Option<u64> {
        self.confirmed_tick
    }

    #[must_use]
    pub const fn reconcile_count(&self) -> u64 {
        self.reconcile_count
    }

    #[must_use]
    pub const fn replay_tick_count(&self) -> u64 {
        self.replay_tick_count
    }

    /// Record a locally predicted `(tick, state, input)` entry into the ring buffer.
    pub fn record_predicted_tick(&mut self, tick: u64, state: S, input: I) {
        let slot = (tick as usize) & self.mask;
        self.entries[slot] = Some(PredictedTickEntry { tick, state, input });
        self.latest_predicted_tick = Some(match self.latest_predicted_tick {
            Some(prev) => prev.max(tick),
            None => tick,
        });
    }

    /// Step simulation forward by 1 tick from the latest predicted state using `sim_step` and record it.
    pub fn step_and_record(
        &mut self,
        input: I,
        mut sim_step: impl FnMut(&mut S, &I, f32),
    ) -> Option<PredictedTickEntry<S, I>> {
        let latest_tick = self.latest_predicted_tick?;
        let mut next_state = self.entry_at_tick(latest_tick)?.state.clone();
        let next_tick = latest_tick.checked_add(1)?;
        sim_step(&mut next_state, &input, self.config.fixed_dt_secs);
        self.record_predicted_tick(next_tick, next_state.clone(), input.clone());
        Some(PredictedTickEntry {
            tick: next_tick,
            state: next_state,
            input,
        })
    }

    /// Lookup retained entry for `tick`, returning `None` if overwritten or never recorded.
    #[must_use]
    pub fn entry_at_tick(&self, tick: u64) -> Option<&PredictedTickEntry<S, I>> {
        let slot = (tick as usize) & self.mask;
        self.entries[slot].as_ref().filter(|e| e.tick == tick)
    }

    /// Latest predicted state stored in the buffer.
    #[must_use]
    pub fn latest_state(&self) -> Option<&S> {
        self.latest_predicted_tick
            .and_then(|t| self.entry_at_tick(t))
            .map(|e| &e.state)
    }

    /// Compare incoming authoritative `(server_tick, server_state)` against the stored prediction.
    ///
    /// - If `states_within_tolerance(&predicted, &server_state)` returns `true`, returns
    ///   [`ReconcileOutcome::AcceptedNoReplay`] with zero replay calls.
    /// - If mispredicted, restores `server_state` at `server_tick`, replays stored inputs
    ///   `(server_tick + 1)..=latest_predicted_tick` via `sim_step`, and accumulates the
    ///   visual correction offset into `self.visual_smoothing_offset`.
    pub fn reconcile_with_server<FMatch, FStep, FPos>(
        &mut self,
        server_tick: u64,
        server_state: S,
        mut states_within_tolerance: FMatch,
        mut sim_step: FStep,
        mut extract_pos: FPos,
    ) -> ReconcileOutcome
    where
        FMatch: FnMut(&S, &S) -> bool,
        FStep: FnMut(&mut S, &I, f32),
        FPos: FnMut(&S) -> [f32; 3],
    {
        let Some(latest_tick) = self.latest_predicted_tick else {
            return ReconcileOutcome::FutureOrMissingTick {
                server_tick,
                latest_predicted_tick: None,
            };
        };

        if server_tick > latest_tick {
            return ReconcileOutcome::FutureOrMissingTick {
                server_tick,
                latest_predicted_tick: Some(latest_tick),
            };
        }

        let oldest_retained_tick = latest_tick.saturating_sub((self.entries.len() - 1) as u64);
        let slot = (server_tick as usize) & self.mask;

        let Some(predicted_entry) = self.entries[slot]
            .as_ref()
            .filter(|e| e.tick == server_tick)
        else {
            return ReconcileOutcome::StaleServerTick {
                server_tick,
                oldest_retained_tick,
            };
        };

        if states_within_tolerance(&predicted_entry.state, &server_state) {
            self.confirmed_tick = Some(
                self.confirmed_tick
                    .map_or(server_tick, |prev| prev.max(server_tick)),
            );
            return ReconcileOutcome::AcceptedNoReplay {
                server_tick,
                confirmed_tick: server_tick,
            };
        }

        let old_latest_pos = self
            .entry_at_tick(latest_tick)
            .map_or([0.0; 3], |e| sanitize_pos(extract_pos(&e.state)));

        if let Some(entry_mut) = self.entries[slot].as_mut() {
            entry_mut.state = server_state.clone();
        }

        let mut sim_state = server_state;
        let mut replayed_ticks = 0_usize;
        let dt = self.config.fixed_dt_secs;

        if server_tick < latest_tick {
            for tick in (server_tick + 1)..=latest_tick {
                let t_slot = (tick as usize) & self.mask;
                if let Some(entry) = self.entries[t_slot].as_mut().filter(|e| e.tick == tick) {
                    sim_step(&mut sim_state, &entry.input, dt);
                    entry.state = sim_state.clone();
                    replayed_ticks += 1;
                }
            }
        }

        let new_latest_pos = sanitize_pos(extract_pos(&sim_state));
        let delta = [
            old_latest_pos[0] - new_latest_pos[0],
            old_latest_pos[1] - new_latest_pos[1],
            old_latest_pos[2] - new_latest_pos[2],
        ];

        let snap_thresh = sanitize_f32(self.config.snap_teleport_threshold_m, 8.0).max(0.0);
        let err_sq = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
        if err_sq.is_finite() && err_sq <= snap_thresh * snap_thresh {
            self.visual_smoothing_offset[0] += delta[0];
            self.visual_smoothing_offset[1] += delta[1];
            self.visual_smoothing_offset[2] += delta[2];
        } else {
            self.visual_smoothing_offset = [0.0; 3];
        }

        self.confirmed_tick = Some(
            self.confirmed_tick
                .map_or(server_tick, |prev| prev.max(server_tick)),
        );
        self.reconcile_count += 1;
        self.replay_tick_count += replayed_ticks as u64;

        ReconcileOutcome::MispredictedReplayed {
            server_tick,
            latest_predicted_tick: latest_tick,
            replayed_ticks,
            visual_correction_delta: delta,
        }
    }

    /// Exponentially decay `visual_smoothing_offset` over render delta time `dt_secs`.
    pub fn decay_visual_smoothing(&mut self, dt_secs: f32) {
        let dt = sanitize_f32(dt_secs, 0.0).max(0.0);
        if dt <= 0.0 {
            return;
        }
        let rate = sanitize_f32(self.config.visual_smoothing_decay_rate, 12.0).max(0.0);
        let factor = (-rate * dt).exp();
        for c in &mut self.visual_smoothing_offset {
            *c *= factor;
            if c.abs() < 1e-5 || !c.is_finite() {
                *c = 0.0;
            }
        }
    }

    /// Bound presentation lag by an oriented uncertainty ellipsoid. Call after
    /// server reconciliation and before sampling the rendered position. The ring
    /// buffer, replay decisions and original teleport rule retain their state.
    pub fn clamp_visual_smoothing_to(&mut self, envelope: GaussianVisualEnvelope) {
        let offset = Vec3::from_array(sanitize_pos(self.visual_smoothing_offset));
        let local = envelope.orientation.conjugate() * offset;
        let radius = (local.as_dvec3() / envelope.radii_m.as_dvec3()).length();
        self.visual_smoothing_offset = (offset.as_dvec3() / radius.max(1.0)).as_vec3().to_array();
    }

    /// Compute rendered world position (`latest_state_pos + visual_smoothing_offset`) without camera pop.
    #[must_use]
    pub fn smoothed_render_position(
        &self,
        extract_pos: impl Fn(&S) -> [f32; 3],
    ) -> Option<[f32; 3]> {
        let pos = sanitize_pos(extract_pos(self.latest_state()?));
        Some([
            pos[0] + self.visual_smoothing_offset[0],
            pos[1] + self.visual_smoothing_offset[1],
            pos[2] + self.visual_smoothing_offset[2],
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_presentation_envelope_preserves_exact_prediction_and_teleports() {
        let mut buffer =
            NetworkPredictionBuffer::<[f32; 3], ()>::new(8, NetworkPredictionConfig::default());
        buffer.record_predicted_tick(1, [1.0, 0.0, 1.0], ());
        buffer.reconcile_with_server(1, [0.0; 3], |a, b| a == b, |_, _, _| {}, |pos| *pos);
        let mut forward = buffer.clone();
        let mut sideways = buffer.clone();
        forward.visual_smoothing_offset = [0.0, 0.0, 1.0];
        sideways.visual_smoothing_offset = [1.0, 0.0, 0.0];
        let envelope =
            GaussianVisualEnvelope::new(Quat::IDENTITY, Vec3::new(0.15, 0.2, 1.0), 2.0).unwrap();
        forward.clamp_visual_smoothing_to(envelope);
        sideways.clamp_visual_smoothing_to(envelope);
        assert_eq!(
            forward.smoothed_render_position(|pos| *pos),
            Some([0.0, 0.0, 1.0])
        );
        assert_eq!(
            sideways.smoothed_render_position(|pos| *pos),
            Some([0.3, 0.0, 0.0])
        );
        assert_eq!(forward.latest_state(), sideways.latest_state());
        assert_eq!(sideways.latest_state(), Some(&[0.0; 3]));

        sideways.reconcile_with_server(
            1,
            [80.0, 0.0, 0.0],
            |a, b| a == b,
            |_, _, _| {},
            |pos| *pos,
        );
        sideways.clamp_visual_smoothing_to(envelope);
        assert_eq!(
            sideways.smoothed_render_position(|pos| *pos),
            Some([80.0, 0.0, 0.0])
        );
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    struct TestPlayerState {
        pos: [f32; 3],
        vel: [f32; 3],
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    struct TestPlayerInput {
        accel: [f32; 3],
    }

    fn sim_step(state: &mut TestPlayerState, input: &TestPlayerInput, dt: f32) {
        for i in 0..3 {
            state.vel[i] += input.accel[i] * dt;
            state.pos[i] += state.vel[i] * dt;
        }
    }

    #[test]
    fn repgraph_spatial_dormant_actors_skipped_until_flush_dormancy() {
        let mut graph = ReplicationGraphGrid2D::new(50.0);

        // Populate 2,000 sleeping dormant chests inside and near origin cell
        for id in 1..=2_000_u64 {
            let x = ((id % 40) as f32) * 1.0;
            let z = ((id / 40) as f32) * 1.0;
            graph.add_actor(id, [x, 0.0, z], RepActorRoutingClass::SpatialDormant);
        }

        // Gather for client 1: zero dormant actors should be returned or scanned!
        let g1 = graph.gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 100.0);
        assert!(g1.is_empty());
        let stats1 = graph.last_gather_stats();
        assert_eq!(stats1.sleeping_dormant_actors_total, 2_000);
        assert_eq!(stats1.dirty_dormant_actors_scanned, 0);

        // Player opens chest #42 -> flush_dormancy wakes ONLY chest #42!
        assert!(graph.flush_dormancy(42));
        let g2_c1 = graph.gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 100.0);
        assert_eq!(g2_c1, vec![42]);
        assert_eq!(graph.last_gather_stats().dirty_dormant_actors_scanned, 1);

        // Client 2 also receives flushed chest #42 once
        let g2_c2 = graph.gather_relevant_actors_for_client(2, [0.0, 0.0, 0.0], 100.0);
        assert_eq!(g2_c2, vec![42]);

        // Subsequent gather for Client 1 without another flush skips chest #42 again
        let g3_c1 = graph.gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 100.0);
        assert!(g3_c1.is_empty());

        // End of server replication frame drains the dirty queue cleanly
        graph.end_replication_frame();
        let g4_c3 = graph.gather_relevant_actors_for_client(3, [0.0, 0.0, 0.0], 100.0);
        assert!(g4_c3.is_empty());
        assert_eq!(graph.last_gather_stats().dirty_dormant_actors_scanned, 0);
    }

    #[test]
    fn repgraph_tear_off_delivered_exactly_once_per_client() {
        let mut graph = ReplicationGraphGrid2D::new(40.0);
        graph.add_actor(100, [5.0, 0.0, 5.0], RepActorRoutingClass::TearOff);
        graph.add_actor(101, [6.0, 0.0, 5.0], RepActorRoutingClass::SpatialDynamic);

        // Client 1: receives 100 (TearOff) and 101 (Dynamic)
        let mut c1_first = graph.gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 50.0);
        c1_first.sort_unstable();
        assert_eq!(c1_first, vec![100, 101]);

        // Client 1 next frame: 100 is NEVER sent again, 101 continues replicating
        let c1_second = graph.gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 50.0);
        assert_eq!(c1_second, vec![101]);

        // Client 2: still receives 100 exactly once, then only 101
        let mut c2_first = graph.gather_relevant_actors_for_client(2, [0.0, 0.0, 0.0], 50.0);
        c2_first.sort_unstable();
        assert_eq!(c2_first, vec![100, 101]);
        let c2_second = graph.gather_relevant_actors_for_client(2, [0.0, 0.0, 0.0], 50.0);
        assert_eq!(c2_second, vec![101]);

        // Dynamic actor transitions to TearOff mid-match -> delivered once per client
        assert!(graph.tear_off_actor(101));
        assert_eq!(
            graph.gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 50.0),
            vec![101]
        );
        assert!(
            graph
                .gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 50.0)
                .is_empty()
        );
    }

    #[test]
    fn repgraph_ok_spatial_cell_culling_and_always_relevant() {
        let mut graph = ReplicationGraphGrid2D::new(50.0);
        graph.add_actor(1, [0.0, 0.0, 0.0], RepActorRoutingClass::AlwaysRelevant);

        // Scatter 1,000 dynamic actors across a 2km x 2km world
        for i in 0..1_000_u64 {
            let gx = ((i % 50) as f32) * 40.0;
            let gz = ((i / 50) as f32) * 100.0;
            graph.add_actor(
                1000 + i,
                [gx, 0.0, gz],
                RepActorRoutingClass::SpatialDynamic,
            );
        }

        // Client at origin with 60 m radius should scan only nearby cells, not all 1,000 actors
        let gathered = graph.gather_relevant_actors_for_client(7, [0.0, 0.0, 0.0], 60.0);
        let stats = graph.last_gather_stats();
        assert!(gathered.contains(&1)); // AlwaysRelevant present
        assert!(stats.dynamic_actors_scanned < 20);
        assert!(stats.cells_visited <= 16);

        // Every returned spatial actor must lie within 60 m; distant actors outside 60 m are culled
        assert!(gathered.contains(&1000)); // (0, 0, 0)
        assert!(gathered.contains(&1001)); // (40, 0, 0)
        assert!(!gathered.contains(&1002)); // (80, 0, 0) > 60 m
    }

    #[test]
    fn repgraph_dynamic_actor_cell_migration_and_removal() {
        let mut graph = ReplicationGraphGrid2D::new(25.0);
        graph.add_actor(55, [10.0, 0.0, 10.0], RepActorRoutingClass::SpatialDynamic);

        assert_eq!(
            graph.gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 30.0),
            vec![55]
        );

        // Move actor far away to [500, 0, 500] -> leaves origin cell and enters distant cell
        assert!(graph.update_actor_position(55, [500.0, 0.0, 500.0]));
        assert!(
            graph
                .gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 30.0)
                .is_empty()
        );
        assert_eq!(
            graph.gather_relevant_actors_for_client(1, [495.0, 0.0, 495.0], 30.0),
            vec![55]
        );

        assert!(graph.remove_actor(55));
        assert!(
            graph
                .gather_relevant_actors_for_client(1, [495.0, 0.0, 495.0], 30.0)
                .is_empty()
        );
    }

    #[test]
    fn netprediction_matching_server_ack_triggers_zero_replay() {
        let cfg = NetworkPredictionConfig {
            fixed_dt_secs: 0.1,
            visual_smoothing_decay_rate: 10.0,
            snap_teleport_threshold_m: 8.0,
        };
        let mut buf = NetworkPredictionBuffer::new(32, cfg);
        let init_state = TestPlayerState {
            pos: [0.0; 3],
            vel: [0.0; 3],
        };
        buf.record_predicted_tick(0, init_state, TestPlayerInput { accel: [0.0; 3] });

        for _ in 1..=6 {
            buf.step_and_record(
                TestPlayerInput {
                    accel: [10.0, 0.0, 0.0],
                },
                sim_step,
            );
        }
        assert_eq!(buf.latest_predicted_tick(), Some(6));

        // Server ACK for tick 3 matches client predicted tick 3 within 1e-4 m
        let auth_tick3 = *buf.entry_at_tick(3).unwrap();
        let mut replay_calls = 0_usize;
        let outcome = buf.reconcile_with_server(
            3,
            auth_tick3.state,
            |pred, auth| dist_sq_3d(pred.pos, auth.pos) < 1e-6,
            |s, i, dt| {
                replay_calls += 1;
                sim_step(s, i, dt);
            },
            |s| s.pos,
        );

        assert_eq!(
            outcome,
            ReconcileOutcome::AcceptedNoReplay {
                server_tick: 3,
                confirmed_tick: 3,
            }
        );
        assert_eq!(replay_calls, 0);
        assert_eq!(buf.reconcile_count(), 0);
        assert_eq!(buf.replay_tick_count(), 0);
        assert_eq!(buf.visual_smoothing_offset, [0.0; 3]);
    }

    #[test]
    fn netprediction_misprediction_replays_subsequent_inputs_and_decays_visual_offset() {
        let cfg = NetworkPredictionConfig {
            fixed_dt_secs: 0.1,
            visual_smoothing_decay_rate: 10.0,
            snap_teleport_threshold_m: 8.0,
        };
        let mut buf = NetworkPredictionBuffer::new(32, cfg);
        buf.record_predicted_tick(
            0,
            TestPlayerState {
                pos: [0.0; 3],
                vel: [0.0; 3],
            },
            TestPlayerInput { accel: [0.0; 3] },
        );

        // Predict ticks 1..=5 with constant +10 m/s^2 along +X
        for _ in 1..=5 {
            buf.step_and_record(
                TestPlayerInput {
                    accel: [10.0, 0.0, 0.0],
                },
                sim_step,
            );
        }
        let pre_correction_pos = buf.latest_state().unwrap().pos;

        // Server says at tick 2, an external knockback shifted player by +2.0 m along X!
        let mut auth_tick2 = buf.entry_at_tick(2).unwrap().state;
        auth_tick2.pos[0] += 2.0;

        let mut replayed_ticks_observed = 0_usize;
        let outcome = buf.reconcile_with_server(
            2,
            auth_tick2,
            |pred, auth| dist_sq_3d(pred.pos, auth.pos) < 1e-4,
            |s, i, dt| {
                replayed_ticks_observed += 1;
                sim_step(s, i, dt);
            },
            |s| s.pos,
        );

        // Must replay strictly ticks 3..=5 (3 ticks)
        assert_eq!(replayed_ticks_observed, 3);
        assert!(matches!(
            outcome,
            ReconcileOutcome::MispredictedReplayed {
                server_tick: 2,
                latest_predicted_tick: 5,
                replayed_ticks: 3,
                ..
            }
        ));

        // Latest simulation state now incorporates the +2.0 m authoritative shift
        let post_correction_pos = buf.latest_state().unwrap().pos;
        assert!((post_correction_pos[0] - (pre_correction_pos[0] + 2.0)).abs() < 1e-4);

        // Rendered camera position immediately after correction has ZERO snap (equals pre-correction pos!)
        let rendered_immediately = buf.smoothed_render_position(|s| s.pos).unwrap();
        assert!((rendered_immediately[0] - pre_correction_pos[0]).abs() < 1e-4);
        assert!((buf.visual_smoothing_offset[0] - (-2.0)).abs() < 1e-4);

        // Exponential decay shrinks visual_smoothing_offset monotonically toward 0
        let err0 = buf.visual_smoothing_offset[0].abs();
        buf.decay_visual_smoothing(0.05);
        let err1 = buf.visual_smoothing_offset[0].abs();
        buf.decay_visual_smoothing(0.05);
        let err2 = buf.visual_smoothing_offset[0].abs();
        assert!(err1 < err0 && err2 < err1);

        // After 2 seconds, visual offset converges to zero and render pos equals sim pos
        for _ in 0..40 {
            buf.decay_visual_smoothing(0.05);
        }
        assert_eq!(buf.visual_smoothing_offset, [0.0; 3]);
        assert_eq!(
            buf.smoothed_render_position(|s| s.pos).unwrap(),
            post_correction_pos
        );
    }

    #[test]
    fn netprediction_large_teleport_snaps_without_smoothing_lag() {
        let cfg = NetworkPredictionConfig {
            fixed_dt_secs: 0.1,
            visual_smoothing_decay_rate: 10.0,
            snap_teleport_threshold_m: 5.0,
        };
        let mut buf = NetworkPredictionBuffer::new(16, cfg);
        buf.record_predicted_tick(
            0,
            TestPlayerState {
                pos: [0.0; 3],
                vel: [0.0; 3],
            },
            TestPlayerInput { accel: [0.0; 3] },
        );
        buf.step_and_record(TestPlayerInput { accel: [0.0; 3] }, sim_step);

        // Server teleports player 100 m away (> 5 m snap threshold)
        let outcome = buf.reconcile_with_server(
            0,
            TestPlayerState {
                pos: [100.0, 0.0, 0.0],
                vel: [0.0; 3],
            },
            |a, b| dist_sq_3d(a.pos, b.pos) < 1e-4,
            sim_step,
            |s| s.pos,
        );
        assert!(matches!(
            outcome,
            ReconcileOutcome::MispredictedReplayed { .. }
        ));
        assert_eq!(buf.visual_smoothing_offset, [0.0; 3]);
        assert!((buf.smoothed_render_position(|s| s.pos).unwrap()[0] - 100.0).abs() < 1e-4);
    }

    #[test]
    fn netprediction_handles_stale_and_future_server_ticks_without_panic() {
        let mut buf = NetworkPredictionBuffer::new(4, NetworkPredictionConfig::default());
        assert_eq!(
            buf.reconcile_with_server(
                1,
                TestPlayerState {
                    pos: [0.0; 3],
                    vel: [0.0; 3]
                },
                |a, b| a == b,
                sim_step,
                |s| s.pos
            ),
            ReconcileOutcome::FutureOrMissingTick {
                server_tick: 1,
                latest_predicted_tick: None
            }
        );

        for tick in 0..10_u64 {
            buf.record_predicted_tick(
                tick,
                TestPlayerState {
                    pos: [tick as f32, 0.0, 0.0],
                    vel: [0.0; 3],
                },
                TestPlayerInput { accel: [0.0; 3] },
            );
        }

        // Tick 1 was overwritten in 4-slot ring buffer
        assert!(matches!(
            buf.reconcile_with_server(
                1,
                TestPlayerState {
                    pos: [0.0; 3],
                    vel: [0.0; 3]
                },
                |a, b| a == b,
                sim_step,
                |s| s.pos
            ),
            ReconcileOutcome::StaleServerTick { server_tick: 1, .. }
        ));

        // Future tick 99 > latest_predicted_tick (9)
        assert_eq!(
            buf.reconcile_with_server(
                99,
                TestPlayerState {
                    pos: [0.0; 3],
                    vel: [0.0; 3]
                },
                |a, b| a == b,
                sim_step,
                |s| s.pos
            ),
            ReconcileOutcome::FutureOrMissingTick {
                server_tick: 99,
                latest_predicted_tick: Some(9)
            }
        );
    }

    #[test]
    fn repgraph_flush_dormancy_respects_cull_radius_and_xy_plane_mode() {
        let mut graph = ReplicationGraphGrid2D::with_plane(30.0, RepGridPlane2D::XY);
        graph.add_actor(10, [15.0, 15.0, 0.0], RepActorRoutingClass::SpatialDormant);
        graph.add_actor(
            20,
            [200.0, 200.0, 0.0],
            RepActorRoutingClass::SpatialDormant,
        );

        assert!(graph.flush_dormancy(10));
        assert!(graph.flush_dormancy(20));

        // Viewer at origin with 50 m radius gets #10, culls #20
        let list = graph.gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 50.0);
        assert_eq!(list, vec![10]);

        // Unregistering and resetting dormancy to sleep works cleanly
        assert!(graph.reset_dormancy_to_sleep(20));
        assert_eq!(graph.dormancy_state(20), Some(RepDormancyState::DormantAll));
        graph.unregister_client(1);
    }

    #[test]
    fn repgraph_causal_chunk_actor_roundtrip_and_dormant_flush() {
        let mut graph = ReplicationGraphGrid2D::new(32.0);
        let near = FieldChunkCoord { x: 0, y: 0, z: 0 };
        let far = FieldChunkCoord {
            x: -42,
            y: 3,
            z: 19,
        };

        let near_id = graph.register_causal_chunk(near, [4.0, 2.0, 4.0]).unwrap();
        let far_id = graph
            .register_causal_chunk(far, [-336.0, 12.0, 152.0])
            .unwrap();
        assert_eq!(decode_causal_chunk_actor_id(near_id), Some(near));
        assert_eq!(decode_causal_chunk_actor_id(far_id), Some(far));
        assert_eq!(decode_causal_chunk_actor_id(42), None);

        // Dormant until flushed
        assert!(
            graph
                .gather_relevant_causal_chunks_for_client(1, [0.0, 0.0, 0.0], 40.0)
                .is_empty()
        );

        assert!(graph.flush_causal_chunk(near));
        assert!(graph.flush_causal_chunk(far));
        let gathered = graph.gather_relevant_causal_chunks_for_client(1, [0.0, 0.0, 0.0], 40.0);
        assert_eq!(gathered, vec![near]);
    }

    #[test]
    fn repgraph_wide_radius_gather_is_deterministic_and_reuses_scratch() {
        let build_graph = || {
            let mut graph = ReplicationGraphGrid2D::new(10.0);
            for i in 0..48_u64 {
                let cx = ((i % 8) as f32) * 120.0 - 400.0;
                let cz = ((i / 8) as f32) * 140.0 - 300.0;
                let routing = match i % 3 {
                    0 => RepActorRoutingClass::SpatialDynamic,
                    1 => RepActorRoutingClass::SpatialDormant,
                    _ => RepActorRoutingClass::TearOff,
                };
                graph.add_actor(100 + i, [cx, 0.0, cz], routing);
                if routing == RepActorRoutingClass::SpatialDormant {
                    assert!(graph.flush_dormancy(100 + i));
                }
            }
            graph
        };

        let mut g1 = build_graph();
        let mut g2 = build_graph();

        // 1000 m radius with 10 m cells spans ~40,000 cells (> 4096 wide-radius branch).
        let first = g1.gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 1000.0);
        assert!(!first.is_empty());
        let cap_after_first = g1.scratch_cells_to_visit.capacity();
        let ptr_after_first = g1.scratch_cells_to_visit.as_ptr();

        let second = g1.gather_relevant_actors_for_client(2, [0.0, 0.0, 0.0], 1000.0);
        assert_eq!(first, second);
        assert_eq!(g1.scratch_cells_to_visit.capacity(), cap_after_first);
        assert_eq!(g1.scratch_cells_to_visit.as_ptr(), ptr_after_first);

        let cross_instance = g2.gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 1000.0);
        assert_eq!(first, cross_instance);
    }

    #[test]
    fn repgraph_removal_and_migration_clean_dormant_and_tear_off_buckets() {
        let mut graph = ReplicationGraphGrid2D::new(20.0);

        // 3 flushed dormant actors sharing cell (0, 0) to exercise swap-remove index updates.
        for id in [10_u64, 11, 12] {
            graph.add_actor(id, [1.0, 0.0, 1.0], RepActorRoutingClass::SpatialDormant);
            assert!(graph.flush_dormancy(id));
        }
        // 3 global tear-off actors (promoted from AlwaysRelevant).
        for id in [20_u64, 21, 22] {
            graph.add_actor(id, [0.0, 0.0, 0.0], RepActorRoutingClass::AlwaysRelevant);
            assert!(graph.tear_off_actor(id));
        }
        // 3 spatial tear-off actors sharing cell (0, 0).
        for id in [30_u64, 31, 32] {
            graph.add_actor(id, [2.0, 0.0, 2.0], RepActorRoutingClass::TearOff);
        }

        // Remove middle elements first so swap-remove moves tail elements into their slots.
        assert!(graph.remove_actor(10));
        assert!(graph.update_actor_position(11, [100.0, 0.0, 100.0]));
        assert!(graph.reset_dormancy_to_sleep(12));
        assert_eq!(graph.dirty_dormant_cells.len(), 1);
        assert!(!graph.dirty_dormant_cells.contains_key(&(0, 0)));
        assert_eq!(graph.dirty_dormant_cells.get(&(5, 5)), Some(&vec![11]));
        assert!(graph.remove_actor(11));
        assert!(graph.dirty_dormant_cells.is_empty());
        assert!(graph.remove_actor(12));
        assert_eq!(graph.dormant_actor_count(), 0);

        // Remove global tear-off actors in swap-remove order.
        assert!(graph.remove_actor(20));
        assert_eq!(graph.global_tear_off, vec![22, 21]);
        assert!(graph.remove_actor(22));
        assert_eq!(graph.global_tear_off, vec![21]);
        assert!(graph.remove_actor(21));
        assert!(graph.global_tear_off.is_empty());

        // Migrate and remove spatial tear-off actors, leaving zero stale cell entries.
        assert!(graph.remove_actor(30));
        assert!(graph.update_actor_position(31, [60.0, 0.0, 60.0]));
        assert_eq!(graph.tear_off_cells.get(&(0, 0)), Some(&vec![32]));
        assert_eq!(graph.tear_off_cells.get(&(3, 3)), Some(&vec![31]));
        assert!(graph.remove_actor(31));
        assert!(graph.remove_actor(32));
        assert!(graph.tear_off_cells.is_empty());

        // Verify gather returns nothing and client tracking maps contain no stale IDs.
        assert!(
            graph
                .gather_relevant_actors_for_client(1, [0.0, 0.0, 0.0], 200.0)
                .is_empty()
        );
        assert!(graph.client_dormancy_epochs.is_empty());
        assert!(graph.tear_off_delivered.is_empty());
        assert_eq!(graph.actor_count(), 0);
    }

    #[test]
    fn netprediction_max_u64_tick_does_not_overflow_or_panic() {
        let mut buf: NetworkPredictionBuffer<[f32; 3], f32> =
            NetworkPredictionBuffer::new(8, NetworkPredictionConfig::default());
        buf.record_predicted_tick(u64::MAX, [1.0, 2.0, 3.0], 0.0);
        assert!(
            buf.step_and_record(1.0, |s, i, dt| s[0] += i * dt)
                .is_none()
        );
        let outcome = buf.reconcile_with_server(
            u64::MAX,
            [2.0, 2.0, 3.0],
            |a, b| (a[0] - b[0]).abs() < 0.01,
            |s, i, dt| s[0] += i * dt,
            |s| *s,
        );
        assert!(matches!(
            outcome,
            ReconcileOutcome::MispredictedReplayed {
                server_tick: u64::MAX,
                replayed_ticks: 0,
                ..
            }
        ));
    }
}
