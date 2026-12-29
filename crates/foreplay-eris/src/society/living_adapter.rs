// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-edit adapter uniting [`crate::living::World`] with [`crate::society`].
//!
//! `living::World` retains single ownership of people, cash, streets, and cars:
//! this module requires zero edits to `src/living/*`, adds `0 B` to
//! `living::Person`, and is 100% safe Rust.

use std::collections::VecDeque;

use bevy_math::Vec2;

use crate::living::land::Land;
use crate::living::life::HOUR;
use crate::living::story::What;
use crate::living::world::World;

use super::SocietyState;
use super::host::{BodyBridge, DispatchKind, RoadGraph};
use super::traffic::SupplyLedger;

const DEFAULT_LENGTH_M: f32 = 100.0;
const DEFAULT_SPEED_MPS: f32 = 13.9;
const MIN_CAPACITY: u32 = 4;

/// Summary returned by [`LivingLandRoadGraph::sync_world`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LivingSyncReport {
    pub roads: usize,
    pub synced_cars: usize,
    pub danger_roads: usize,
    pub reported_incidents: usize,
    pub town_cash_total_cents: i128,
}

/// Compact uniform spatial grid over road segment AABBs for exact amortized `O(1)` lookup.
#[derive(Clone, Debug, Default)]
struct RoadSpatialGrid {
    min_x: f32,
    min_y: f32,
    cell_size: f32,
    dim: usize,
    buckets: Vec<Vec<u32>>,
}

impl RoadSpatialGrid {
    fn build(land: &Land) -> Self {
        if land.roads.len() <= 64 {
            return Self::default();
        }
        let (mut min_x, mut min_y) = (f32::INFINITY, f32::INFINITY);
        let (mut max_x, mut max_y) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for road in &land.roads {
            let (Some(&a), Some(&b)) =
                (land.nodes.get(road.a as usize), land.nodes.get(road.b as usize))
            else {
                continue;
            };
            if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
                continue;
            }
            min_x = min_x.min(a.x.min(b.x));
            min_y = min_y.min(a.y.min(b.y));
            max_x = max_x.max(a.x.max(b.x));
            max_y = max_y.max(a.y.max(b.y));
        }
        let span = (max_x - min_x).max(max_y - min_y);
        if !span.is_finite() || span <= f32::EPSILON {
            return Self::default();
        }
        let dim = ((land.roads.len() as f32).sqrt().ceil() as usize).clamp(4, 128);
        let cell_size = (span / dim as f32).max(1.0);
        let mut buckets = vec![Vec::new(); dim * dim];
        for (i, road) in land.roads.iter().enumerate() {
            let (Some(&a), Some(&b)) =
                (land.nodes.get(road.a as usize), land.nodes.get(road.b as usize))
            else {
                continue;
            };
            if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
                continue;
            }
            let x0 = (((a.x.min(b.x) - min_x) / cell_size).floor() as isize).clamp(0, dim as isize - 1) as usize;
            let x1 = (((a.x.max(b.x) - min_x) / cell_size).floor() as isize).clamp(0, dim as isize - 1) as usize;
            let y0 = (((a.y.min(b.y) - min_y) / cell_size).floor() as isize).clamp(0, dim as isize - 1) as usize;
            let y1 = (((a.y.max(b.y) - min_y) / cell_size).floor() as isize).clamp(0, dim as isize - 1) as usize;
            for cy in y0..=y1 {
                for cx in x0..=x1 {
                    buckets[cy * dim + cx].push(i as u32);
                }
            }
        }
        Self { min_x, min_y, cell_size, dim, buckets }
    }

    fn nearest(&self, land: &Land, pos: Vec2) -> Option<u32> {
        if !pos.x.is_finite() || !pos.y.is_finite() {
            return None;
        }
        if self.dim == 0 || self.buckets.is_empty() {
            return nearest_road_edge(land, pos);
        }
        let cx0 = (((pos.x - self.min_x) / self.cell_size).floor() as isize)
            .clamp(0, self.dim as isize - 1);
        let cy0 = (((pos.y - self.min_y) / self.cell_size).floor() as isize)
            .clamp(0, self.dim as isize - 1);
        let mut best_edge = None;
        let mut best_d2 = f32::INFINITY;
        let max_r = self.dim as isize;
        for r in 0..=max_r {
            if best_edge.is_some() {
                let min_ring_dist = (r.saturating_sub(1) as f32) * self.cell_size;
                if min_ring_dist * min_ring_dist >= best_d2 {
                    break;
                }
            }
            let y_lo = (cy0 - r).max(0);
            let y_hi = (cy0 + r).min(self.dim as isize - 1);
            let x_lo = (cx0 - r).max(0);
            let x_hi = (cx0 + r).min(self.dim as isize - 1);
            for cy in y_lo..=y_hi {
                for cx in x_lo..=x_hi {
                    if r > 0 && cy != cy0 - r && cy != cy0 + r && cx != cx0 - r && cx != cx0 + r {
                        continue;
                    }
                    for &edge in &self.buckets[cy as usize * self.dim + cx as usize] {
                        let road = land.roads[edge as usize];
                        let (Some(&a), Some(&b)) =
                            (land.nodes.get(road.a as usize), land.nodes.get(road.b as usize))
                        else {
                            continue;
                        };
                        if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
                            continue;
                        }
                        let d2 = point_to_segment_dist_sq(pos, a, b);
                        if d2.is_finite()
                            && (d2 < best_d2 || (d2 == best_d2 && Some(edge) < best_edge))
                        {
                            best_d2 = d2;
                            best_edge = Some(edge);
                        }
                    }
                }
            }
        }
        best_edge.or_else(|| nearest_road_edge(land, pos))
    }
}

/// Zero-copy-derived [`RoadGraph`] built directly from [`Land`].
#[derive(Clone, Debug, Default)]
pub struct LivingLandRoadGraph {
    lengths_m: Vec<f32>,
    speeds_mps: Vec<f32>,
    capacities: Vec<u32>,
    towns: Vec<u16>,
    neighbors: Vec<Vec<u32>>,
    grid: RoadSpatialGrid,
}

impl LivingLandRoadGraph {
    /// Builds a deterministic road graph view from a [`Land`] without mutating it.
    #[must_use]
    pub fn from_land(land: &Land) -> Self {
        let road_count = land.roads.len();
        let mut lengths_m = Vec::with_capacity(road_count);
        let mut speeds_mps = Vec::with_capacity(road_count);
        let mut capacities = Vec::with_capacity(road_count);

        for road in &land.roads {
            let length_m = if road.length.is_finite() && road.length > 0.0 {
                road.length
            } else {
                DEFAULT_LENGTH_M
            };
            let free_speed_mps = if road.limit.is_finite() && road.limit > 0.0 {
                road.limit
            } else {
                DEFAULT_SPEED_MPS
            };
            let width_m = if road.half.is_finite() && road.half > 0.0 {
                (road.half * 2.0).max(4.0)
            } else {
                4.0
            };
            let scaled = (width_m * 2.0) * (length_m / 25.0);
            let capacity = if scaled.is_finite() && scaled >= MIN_CAPACITY as f32 {
                scaled.min(u32::MAX as f32) as u32
            } else {
                MIN_CAPACITY
            };
            lengths_m.push(length_m);
            speeds_mps.push(free_speed_mps);
            capacities.push(capacity);
        }

        // Symmetric contiguous road adjacency directly from `land.joins` (built first for BFS).
        let mut neighbors = vec![Vec::new(); road_count];
        for joined in &land.joins {
            for &r in joined {
                let ri = r as usize;
                if ri >= road_count {
                    continue;
                }
                for &other in joined {
                    let oi = other as usize;
                    if oi < road_count && oi != ri {
                        neighbors[ri].push(other);
                    }
                }
            }
        }
        for list in &mut neighbors {
            list.sort_unstable();
            list.dedup();
        }

        // Town ownership: smallest town among places standing on the road, propagated
        // in O(R + E) via deterministic multi-source BFS over `neighbors`; nearest-place
        // fallback runs only for disconnected components with zero attached places.
        let mut towns = vec![u16::MAX; road_count];
        for place in &land.places {
            if let Some(slot) = towns.get_mut(place.road as usize)
                && place.town < *slot
            {
                *slot = place.town;
            }
        }
        let mut depth = vec![u32::MAX; road_count];
        let mut queue = VecDeque::new();
        for (i, &t) in towns.iter().enumerate() {
            if t != u16::MAX {
                depth[i] = 0;
                queue.push_back(i);
            }
        }
        while let Some(u) = queue.pop_front() {
            let next_d = depth[u].saturating_add(1);
            let t_u = towns[u];
            for &v_u32 in &neighbors[u] {
                let v = v_u32 as usize;
                if depth[v] == u32::MAX {
                    depth[v] = next_d;
                    towns[v] = t_u;
                    queue.push_back(v);
                } else if depth[v] == next_d && t_u < towns[v] {
                    towns[v] = t_u;
                }
            }
        }
        for (i, slot) in towns.iter_mut().enumerate() {
            if *slot != u16::MAX {
                continue;
            }
            let road = land.roads[i];
            let mut best_town = 0u16;
            if let (Some(&na), Some(&nb)) =
                (land.nodes.get(road.a as usize), land.nodes.get(road.b as usize))
            {
                let mid = (na + nb) * 0.5;
                if mid.x.is_finite() && mid.y.is_finite() {
                    let mut best_d2 = f32::INFINITY;
                    for place in &land.places {
                        if !place.pos.x.is_finite() || !place.pos.y.is_finite() {
                            continue;
                        }
                        let d2 = mid.distance_squared(place.pos);
                        if d2.is_finite()
                            && (d2 < best_d2 || (d2 == best_d2 && place.town < best_town))
                        {
                            best_d2 = d2;
                            best_town = place.town;
                        }
                    }
                }
            }
            *slot = best_town;
        }

        let grid = RoadSpatialGrid::build(land);

        Self {
            lengths_m,
            speeds_mps,
            capacities,
            towns,
            neighbors,
            grid,
        }
    }

    /// Builds a road graph view directly from [`World::land`].
    #[must_use]
    pub fn from_world(world: &World) -> Self {
        Self::from_land(&world.land)
    }

    /// Total number of roads exposed by this adapter.
    #[must_use]
    pub fn road_count(&self) -> usize {
        self.lengths_m.len()
    }

    /// Projects live cars (`world.street.cars`) and active street danger/scars
    /// (`world.streets`) onto `society.traffic.edges` without mutating `world`.
    ///
    /// Calling `sync_world` repeatedly on the same `World` is idempotent:
    /// `edge.vehicles` is replaced from `world.street.cars` and `edge.bad_hours`
    /// takes the element-wise maximum with `world.streets` scars.
    pub fn sync_world(&self, world: &World, society: &mut SocietyState) -> LivingSyncReport {
        for edge in &mut society.traffic.edges {
            edge.vehicles = 0;
        }

        // Note: `living::street::Street::place_of` performs an O(C) lookup because
        // `Car::legs` is private under the zero-edit `src/living/*` rule; road
        // matching itself uses `self.grid` for amortized O(1) exact lookup.
        let mut synced_cars = 0usize;
        for car in &world.street.cars {
            let Some((pos, _)) = world.street.place_of(car.id, &world.land) else {
                continue;
            };
            let Some(road_edge) = self.grid.nearest(&world.land, pos) else {
                continue;
            };
            if let Some(edge) = society.traffic.edges.get_mut(road_edge as usize) {
                edge.vehicles = edge.vehicles.saturating_add(1);
                synced_cars += 1;
            }
        }

        let mut danger_roads = 0usize;
        let mut reported_incidents = 0usize;
        for (&road, street) in &world.streets {
            let Some(edge) = society.traffic.edges.get_mut(road as usize) else {
                continue;
            };
            let bad = if street.bad.is_finite() && street.bad > 0.0 {
                street.bad
            } else {
                0.0
            };
            let name = if street.name.is_finite() && street.name > 0.0 {
                street.name
            } else {
                0.0
            };
            let scar = bad.max(name);
            if scar <= 0.0 {
                continue;
            }
            let severity = (scar.min(2.0) * 127.5).round().clamp(1.0, 255.0) as u8;
            let mut has_live_event = false;
            let when = if street.event != 0 {
                let ev = world.book.events[street.event as usize];
                if ev.what != What::Nothing {
                    has_live_event = true;
                    ev.when
                } else {
                    world.now
                }
            } else {
                world.now
            };
            let bin = (((when / HOUR) % 24) / 3) as usize;
            edge.bad_hours[bin] = edge.bad_hours[bin].max(severity);
            danger_roads += 1;
            if has_live_event {
                reported_incidents += 1;
            }
        }

        for edge in &mut society.traffic.edges {
            edge.recompute();
        }

        let town_cash_total_cents = world.town_cash.iter().copied().map(i128::from).sum();

        LivingSyncReport {
            roads: self.road_count(),
            synced_cars,
            danger_roads,
            reported_incidents,
            town_cash_total_cents,
        }
    }
}

impl RoadGraph for LivingLandRoadGraph {
    fn edge_count(&self) -> usize {
        self.lengths_m.len()
    }

    fn edge_length_m(&self, edge: u32) -> f32 {
        self.lengths_m
            .get(edge as usize)
            .copied()
            .unwrap_or(DEFAULT_LENGTH_M)
    }

    fn edge_speed_mps(&self, edge: u32) -> f32 {
        self.speeds_mps
            .get(edge as usize)
            .copied()
            .unwrap_or(DEFAULT_SPEED_MPS)
    }

    fn edge_capacity(&self, edge: u32) -> u32 {
        self.capacities
            .get(edge as usize)
            .copied()
            .unwrap_or(MIN_CAPACITY)
    }

    fn edge_town(&self, edge: u32) -> u16 {
        self.towns.get(edge as usize).copied().unwrap_or(0)
    }

    fn edge_neighbors(&self, edge: u32) -> &[u32] {
        self.neighbors
            .get(edge as usize)
            .map_or(&[], Vec::as_slice)
    }
}

/// Seeds a zero-drift [`SupplyLedger`] from exact `i128` sums of `world.town_cash`
/// (treasury), `world.firms[i].cash` (merchants), and `world.folk[i].money`
/// (households), each clamped to `i64` range. `world.outside` is intentionally
/// excluded because it tracks off-map external trade.
#[must_use]
pub fn ledger_from_world(world: &World) -> SupplyLedger {
    let clamp_i64 = |v: i128| v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
    let treasury: i128 = world.town_cash.iter().copied().map(i128::from).sum();
    let merchants: i128 = world.firms.iter().map(|f| i128::from(f.cash)).sum();
    let households: i128 = world.folk.iter().map(|p| i128::from(p.money)).sum();
    SupplyLedger::new(clamp_i64(treasury), clamp_i64(merchants), clamp_i64(households), 0)
}

/// Reusable [`BodyBridge`] collector for hosts driving [`crate::living::World`].
#[derive(Clone, Debug, Default)]
pub struct LivingBodyBridge {
    pub focus_edge: Option<u32>,
    promoted: Vec<(u32, u32, f32, u8)>,
    dispatches: Vec<(DispatchKind, u32, u32)>,
}

impl LivingBodyBridge {
    /// Creates a bridge focused on `focus_edge`.
    #[must_use]
    pub fn with_focus(focus_edge: Option<u32>) -> Self {
        Self {
            focus_edge,
            promoted: Vec::new(),
            dispatches: Vec::new(),
        }
    }

    /// Clears recorded promotions and dispatches while retaining allocated capacity.
    pub fn clear(&mut self) {
        self.promoted.clear();
        self.dispatches.clear();
    }

    /// Drivers promoted since creation or the last [`Self::clear`].
    #[must_use]
    pub fn promoted(&self) -> &[(u32, u32, f32, u8)] {
        &self.promoted
    }

    /// Emergency/freight dispatches emitted since creation or the last [`Self::clear`].
    #[must_use]
    pub fn dispatches(&self) -> &[(DispatchKind, u32, u32)] {
        &self.dispatches
    }

    /// Returns the nearest road edge to a camera/player world position, or `None`
    /// if `land` has no valid roads or `pos` is non-finite.
    #[must_use]
    pub fn focus_from_world_pos(land: &Land, pos: Vec2) -> Option<u32> {
        nearest_road_edge(land, pos)
    }
}

impl BodyBridge for LivingBodyBridge {
    fn focus_edge(&self) -> Option<u32> {
        self.focus_edge
    }

    fn on_promote_driver(&mut self, resident: u32, edge: u32, speed_mps: f32, alert_level: u8) {
        self.promoted.push((resident, edge, speed_mps, alert_level));
    }

    fn on_dispatch(&mut self, kind: DispatchKind, target_edge: u32, incident_id: u32) {
        self.dispatches.push((kind, target_edge, incident_id));
    }
}

fn nearest_road_edge(land: &Land, pos: Vec2) -> Option<u32> {
    if !pos.x.is_finite() || !pos.y.is_finite() {
        return None;
    }
    let mut best_edge = None;
    let mut best_d2 = f32::INFINITY;
    for (i, road) in land.roads.iter().enumerate() {
        let (Some(&a), Some(&b)) = (land.nodes.get(road.a as usize), land.nodes.get(road.b as usize))
        else {
            continue;
        };
        if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
            continue;
        }
        let d2 = point_to_segment_dist_sq(pos, a, b);
        if d2.is_finite() && d2 < best_d2 {
            best_d2 = d2;
            best_edge = Some(i as u32);
        }
    }
    best_edge
}

fn point_to_segment_dist_sq(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= f32::EPSILON || !len_sq.is_finite() {
        return p.distance_squared(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance_squared(a + ab * t)
}
