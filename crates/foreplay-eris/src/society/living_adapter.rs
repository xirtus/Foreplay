// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Adapter uniting [`crate::living::World`] with [`crate::society`].
//!
//! `living::World` retains single ownership of people, cash, streets, and cars:
//! live car projection runs in pure `O(C)` time with zero allocations via
//! [`crate::living::street::Street::iter_car_roads`], adds `0 B` to
//! `living::Person`, `living::street::Car`, and `living::street::Street`, and
//! is 100% safe Rust.

use std::collections::VecDeque;

use bevy_math::Vec2;

use crate::living::land::{Land, PlaceKind};
use crate::living::life::HOUR;
use crate::living::rumor::CityRumorBoard;
use crate::living::story::{Event, EventId, What};
use crate::living::world::World;

use super::SocietyState;
use super::host::{BodyBridge, DispatchKind, HostIncident, RoadGraph};
use super::media::{MemeKind, OutletKind};
use super::traffic::SupplyLedger;

const DEFAULT_LENGTH_M: f32 = 100.0;
const DEFAULT_SPEED_MPS: f32 = 13.9;
const MIN_CAPACITY: u32 = 4;
const MAX_GRID_DIM: usize = 64;
const MAX_CELLS_PER_ROAD: usize = 32;
const TOWN_ISOLATION_CONGESTION: f32 = 0.50;
const TOWN_ISOLATION_BLOCKED_RATIO: f32 = 0.50;
const TOWN_ISOLATION_GRIDLOCK: f32 = 0.85;
const MEDIA_RUMOR_EVENT_BASE: EventId = 0x8000_0000;
const MAX_RUMOR_BROADCASTS_PER_SYNC: u32 = 16;

/// Summary returned by [`LivingLandRoadGraph::sync_world`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LivingSyncReport {
    pub roads: usize,
    pub synced_cars: usize,
    pub danger_roads: usize,
    pub reported_incidents: usize,
    pub town_cash_total_cents: i128,
}

/// Incremental watermark cursor for [`LivingLandRoadGraph::sync_bidirectional`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LivingSyncCursor {
    /// Next `world.book.events` index to inspect on the next bidirectional sync.
    pub last_event: usize,
    /// Highest `TownMedia` meme ID already mirrored into `world.rumor_board`.
    pub last_media_id: u32,
}

/// Summary returned by [`LivingLandRoadGraph::sync_bidirectional`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LivingCouplerReport {
    pub towns_closed: u32,
    pub towns_reopened: u32,
    pub chronicle_broadcasts: u32,
    pub shortage_incidents: u32,
    pub venue_rumors_injected: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct TownTrafficAgg {
    edge_count: u32,
    blocked_edges: u32,
    blocked_vehicles: u64,
    congestion_sum: f64,
    first_edge: Option<u32>,
}

/// Compact uniform spatial grid over road segment AABBs for exact amortized `O(1)` lookup.
///
/// Roads whose AABB spans more than [`MAX_CELLS_PER_ROAD`] cells (e.g., long diagonal
/// highways) are stored once in `overflow` instead of flooding up to `dim^2` grid buckets.
#[derive(Clone, Debug, Default)]
struct RoadSpatialGrid {
    min_x: f32,
    min_y: f32,
    cell_size: f32,
    dim: usize,
    buckets: Vec<Vec<u32>>,
    overflow: Vec<u32>,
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
        let dim = ((land.roads.len() as f32).sqrt().ceil() as usize).clamp(4, MAX_GRID_DIM);
        let cell_size = (span / dim as f32).max(1.0);
        let mut buckets = vec![Vec::new(); dim * dim];
        let mut overflow = Vec::new();
        for (i, road) in land.roads.iter().enumerate() {
            let (Some(&a), Some(&b)) =
                (land.nodes.get(road.a as usize), land.nodes.get(road.b as usize))
            else {
                continue;
            };
            if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
                continue;
            }
            let x0 = (((a.x.min(b.x) - min_x) / cell_size).floor() as isize)
                .clamp(0, dim as isize - 1) as usize;
            let x1 = (((a.x.max(b.x) - min_x) / cell_size).floor() as isize)
                .clamp(0, dim as isize - 1) as usize;
            let y0 = (((a.y.min(b.y) - min_y) / cell_size).floor() as isize)
                .clamp(0, dim as isize - 1) as usize;
            let y1 = (((a.y.max(b.y) - min_y) / cell_size).floor() as isize)
                .clamp(0, dim as isize - 1) as usize;
            let cell_count = (x1 - x0 + 1).saturating_mul(y1 - y0 + 1);
            if cell_count > MAX_CELLS_PER_ROAD {
                overflow.push(i as u32);
                continue;
            }
            for cy in y0..=y1 {
                for cx in x0..=x1 {
                    buckets[cy * dim + cx].push(i as u32);
                }
            }
        }
        Self {
            min_x,
            min_y,
            cell_size,
            dim,
            buckets,
            overflow,
        }
    }

    fn nearest(&self, land: &Land, pos: Vec2) -> Option<u32> {
        if !pos.x.is_finite() || !pos.y.is_finite() {
            return None;
        }
        if self.dim == 0 || self.buckets.is_empty() {
            return nearest_road_edge(land, pos);
        }
        let dim_i = self.dim as isize;
        let cx0 = (((pos.x - self.min_x) / self.cell_size).floor() as isize).clamp(0, dim_i - 1);
        let cy0 = (((pos.y - self.min_y) / self.cell_size).floor() as isize).clamp(0, dim_i - 1);
        let mut best_edge = None;
        let mut best_d2 = f32::INFINITY;

        // Evaluate long/diagonal overflow roads once up front; any close hit also
        // tightens `best_d2` so the expanding bucket ring terminates earlier.
        for &edge in &self.overflow {
            consider_road(land, pos, edge, &mut best_edge, &mut best_d2);
        }

        let max_r = cx0.max(dim_i - 1 - cx0).max(cy0).max(dim_i - 1 - cy0);
        for r in 0..=max_r {
            // Rings 0 and 1 can both touch `pos` (including exact `d2 == 0` ties with a
            // smaller edge index than an overflow road), so pruning begins at `r >= 2`.
            if r >= 2 && best_edge.is_some() {
                let min_ring_dist = ((r - 1) as f32) * self.cell_size * 0.999;
                if min_ring_dist * min_ring_dist > best_d2 {
                    break;
                }
            }
            let y_lo = (cy0 - r).max(0);
            let y_hi = (cy0 + r).min(dim_i - 1);
            let x_lo = (cx0 - r).max(0);
            let x_hi = (cx0 + r).min(dim_i - 1);
            for cy in y_lo..=y_hi {
                for cx in x_lo..=x_hi {
                    if r > 0 && cy != cy0 - r && cy != cy0 + r && cx != cx0 - r && cx != cx0 + r {
                        continue;
                    }
                    for &edge in &self.buckets[cy as usize * self.dim + cx as usize] {
                        consider_road(land, pos, edge, &mut best_edge, &mut best_d2);
                    }
                }
            }
        }
        best_edge.or_else(|| nearest_road_edge(land, pos))
    }
}

#[inline]
fn consider_road(
    land: &Land,
    pos: Vec2,
    edge: u32,
    best_edge: &mut Option<u32>,
    best_d2: &mut f32,
) {
    let Some(road) = land.roads.get(edge as usize) else {
        return;
    };
    let (Some(&a), Some(&b)) = (land.nodes.get(road.a as usize), land.nodes.get(road.b as usize))
    else {
        return;
    };
    if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
        return;
    }
    let d2 = point_to_segment_dist_sq(pos, a, b);
    if d2.is_finite() && (d2 < *best_d2 || (d2 == *best_d2 && Some(edge) < *best_edge)) {
        *best_d2 = d2;
        *best_edge = Some(edge);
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

    /// Returns the nearest road edge to `pos` in amortized `O(1)` time using the
    /// prebuilt spatial grid, matching [`LivingBodyBridge::focus_from_world_pos`]
    /// identically (returning `None` on empty land or non-finite coordinates).
    #[must_use]
    pub fn nearest_road(&self, land: &Land, pos: Vec2) -> Option<u32> {
        self.grid.nearest(land, pos)
    }

    /// Projects live cars (`world.street.cars`) and active street danger/scars
    /// (`world.streets`) onto `society.traffic.edges` without mutating `world`.
    ///
    /// Live car projection runs in pure `O(C)` time with zero allocations via
    /// [`crate::living::street::Street::iter_car_roads`].
    ///
    /// Calling `sync_world` repeatedly on the same `World` is idempotent:
    /// `edge.vehicles` is replaced from `world.street.cars` and `edge.bad_hours`
    /// takes the element-wise maximum with `world.streets` scars.
    pub fn sync_world(&self, world: &World, society: &mut SocietyState) -> LivingSyncReport {
        for edge in &mut society.traffic.edges {
            edge.vehicles = 0;
        }

        let mut synced_cars = 0usize;
        for (_car_id, road_edge) in world.street.iter_car_roads() {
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

    /// Runs a full bidirectional closed-loop synchronization step between `world` and `society`.
    ///
    /// 1. Projects live car density and street scars via [`Self::sync_world`].
    /// 2. **Society → World (`Traffic` → `Market::open_road`):** aggregates per-town edge counts,
    ///    blocked vehicles, and congestion. A town with at least one edge is isolated
    ///    (`open_road = false`) when `(blocked_vehicles > 0 && mean_congestion >= 0.50)`,
    ///    `blocked_edges / edge_count >= 0.50`, or `mean_congestion >= 0.85`; once dispatches
    ///    clear traffic below those thresholds, `open_road` is restored to `true`.
    /// 3. **World → Society (Chronicle & Market → Media & Supply):** incrementally scans
    ///    `world.book.events[cursor.last_event..]` for major events (`FoodDear`, `Crashed`,
    ///    `CrashedAlone`, `WentUnder`, `Foreclosed`, `Strike`, `Elected`, `Died`, `Mugged`,
    ///    `Burgled`), ensures any `dear` market carries an active `SupplyAlert` (and reports a
    ///    bounded zero-drift `HostIncident::SupplyShortage` when depot stock is available), and
    ///    mirrors newly created breaking `TownMedia` interrupts into `world.rumor_board`.
    pub fn sync_bidirectional(
        &self,
        world: &mut World,
        society: &mut SocietyState,
        cursor: &mut LivingSyncCursor,
    ) -> LivingCouplerReport {
        let _ = self.sync_world(world, society);
        let mut report = LivingCouplerReport::default();
        let market_count = world.markets.len();

        // 1. Society -> World: aggregate per-town traffic blockage/congestion -> Market::open_road.
        let mut town_agg = vec![TownTrafficAgg::default(); market_count];
        for (idx, edge) in society.traffic.edges.iter().enumerate() {
            let edge_id = idx as u32;
            let t = self.edge_town(edge_id) as usize;
            let Some(agg) = town_agg.get_mut(t) else {
                continue;
            };
            agg.edge_count = agg.edge_count.saturating_add(1);
            if agg.first_edge.is_none() {
                agg.first_edge = Some(edge_id);
            }
            if edge.blocked_vehicles > 0 {
                agg.blocked_edges = agg.blocked_edges.saturating_add(1);
                agg.blocked_vehicles = agg
                    .blocked_vehicles
                    .saturating_add(u64::from(edge.blocked_vehicles));
            }
            if edge.congestion.is_finite() {
                agg.congestion_sum += f64::from(edge.congestion.clamp(0.0, 1.0));
            }
        }

        for (t, agg) in town_agg.iter().enumerate() {
            if agg.edge_count == 0 {
                continue;
            }
            let mean_congestion = (agg.congestion_sum / f64::from(agg.edge_count)) as f32;
            let blocked_ratio = agg.blocked_edges as f32 / agg.edge_count as f32;
            let isolated = (agg.blocked_vehicles > 0
                && mean_congestion >= TOWN_ISOLATION_CONGESTION)
                || blocked_ratio >= TOWN_ISOLATION_BLOCKED_RATIO
                || mean_congestion >= TOWN_ISOLATION_GRIDLOCK;
            let want_open = !isolated;
            if world.markets[t].set_road_access(want_open) {
                if want_open {
                    report.towns_reopened = report.towns_reopened.saturating_add(1);
                } else {
                    report.towns_closed = report.towns_closed.saturating_add(1);
                }
            }
        }

        // Snapshot towns that already carry a live SupplyAlert before scanning new chronicle events.
        let mut had_supply_alert = vec![false; market_count];
        for (t, slot) in had_supply_alert.iter_mut().enumerate() {
            let town = t as u16;
            *slot = society
                .media
                .active_in(town)
                .iter()
                .any(|m| m.kind == MemeKind::SupplyAlert);
        }

        // 2. World -> Society: incremental chronicle scan -> TownMedia.
        let total_events = world.book.events.len();
        if cursor.last_event > total_events {
            cursor.last_event = total_events;
        }
        let start = cursor.last_event.max(1).min(total_events);
        let mut rumors_emitted = 0u32;
        for ev in &world.book.events[start..] {
            let Some((kind, outlet, headline)) = chronicle_event_broadcast(world, ev) else {
                continue;
            };
            if !kind.is_interrupt() {
                if rumors_emitted >= MAX_RUMOR_BROADCASTS_PER_SYNC {
                    continue;
                }
                rumors_emitted = rumors_emitted.saturating_add(1);
            }
            let (town, edge) =
                event_town_and_edge(world, ev, &town_agg, society.traffic.edges.len());
            if society
                .media
                .broadcast(town, kind, outlet, edge, headline)
                .is_some()
            {
                report.chronicle_broadcasts = report.chronicle_broadcasts.saturating_add(1);
            }
        }
        cursor.last_event = total_events;

        // 3. World -> Society: active `dear` markets -> SupplyAlert & zero-drift SupplyShortage.
        for (t, market) in world.markets.iter().enumerate() {
            if market.dear == 0 {
                continue;
            }
            let town = t as u16;
            let has_active_alert = society
                .media
                .active_in(town)
                .iter()
                .any(|m| m.kind == MemeKind::SupplyAlert);
            let has_pending_freight = society.traffic.dispatches.iter().any(|d| {
                d.kind == DispatchKind::Freight && self.edge_town(d.target_edge) == town
            });

            if !had_supply_alert[t]
                && !has_pending_freight
                && society.ledger.depot_stock_units > 0
                && let Some(depot_edge) = town_agg[t].first_edge
            {
                let target_meals = if market.eaten.is_finite() && market.eaten > 0.0 {
                    market.eaten.round().clamp(1.0, 32.0) as u32
                } else {
                    1
                };
                let deficit_units = target_meals.min(society.ledger.depot_stock_units);
                if society
                    .report_incident(
                        self,
                        HostIncident::SupplyShortage {
                            town,
                            depot_edge,
                            deficit_units,
                        },
                        None,
                    )
                    .is_some()
                {
                    report.shortage_incidents = report.shortage_incidents.saturating_add(1);
                    if !has_active_alert {
                        report.chronicle_broadcasts =
                            report.chronicle_broadcasts.saturating_add(1);
                    }
                    continue;
                }
            }

            if !has_active_alert {
                let town_name = world
                    .land
                    .towns
                    .get(t)
                    .map_or("town", |tw| tw.name.as_str());
                let edge = town_agg[t].first_edge.unwrap_or(u32::MAX);
                if society
                    .media
                    .broadcast(
                        town,
                        MemeKind::SupplyAlert,
                        OutletKind::Radio,
                        edge,
                        format!("Food shortage ongoing in {town_name}"),
                    )
                    .is_some()
                {
                    report.chronicle_broadcasts = report.chronicle_broadcasts.saturating_add(1);
                }
            }
        }

        // 4. Society -> World: mirror newly created breaking TownMedia interrupts into rumor_board.
        let media_next_id = society.media.next_id();
        if cursor.last_media_id >= media_next_id {
            cursor.last_media_id = 0;
        }
        let mut new_interrupts: Vec<(u16, u32, MemeKind)> = Vec::new();
        for (town, memes) in society.media.towns() {
            for meme in memes {
                if meme.kind.is_interrupt() && meme.id > cursor.last_media_id {
                    new_interrupts.push((town, meme.id, meme.kind));
                }
            }
        }
        if !new_interrupts.is_empty() && !world.land.places.is_empty() {
            new_interrupts.sort_unstable_by_key(|&(_, id, _)| id);
            let now_s = world.now as f32;
            let mut venues_buf = [0usize; 3];
            if world.rumor_board.is_none() {
                world.rumor_board = Some(CityRumorBoard::new(world.land.places.len()));
            }
            for (town, meme_id, kind) in new_interrupts {
                let venue_count = collect_town_rumor_venues(&world.land, town, &mut venues_buf);
                if venue_count == 0 {
                    continue;
                }
                let mapped_what = match kind {
                    MemeKind::SupplyAlert => What::WentUnder,
                    MemeKind::TrafficAlert => What::Crashed,
                    MemeKind::News => What::Elected,
                    _ => continue,
                };
                let rumor_event_id = MEDIA_RUMOR_EVENT_BASE | (meme_id & 0x7FFF_FFFF);
                if let Some(board) = world.rumor_board.as_mut() {
                    for &venue in &venues_buf[..venue_count] {
                        if board.post_event(venue, rumor_event_id, mapped_what, 0, now_s) {
                            report.venue_rumors_injected =
                                report.venue_rumors_injected.saturating_add(1);
                            world.rumor_note_posts = world.rumor_note_posts.saturating_add(1);
                        }
                    }
                }
            }
        }
        cursor.last_media_id = media_next_id.saturating_sub(1);

        report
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

/// Seeds a zero-drift [`SupplyLedger`] from exact `i128` cash sums across `world`
/// plus real `depot_stock_units` aggregated from `world.markets` meal reserves.
#[must_use]
pub fn ledger_from_world_with_markets(world: &World) -> SupplyLedger {
    let mut ledger = ledger_from_world(world);
    let mut total_meals = 0u64;
    for market in &world.markets {
        if market.food.is_finite() && market.food > 0.0 {
            let meals = market.food.floor().min(u32::MAX as f32) as u64;
            total_meals = total_meals.saturating_add(meals);
        }
    }
    ledger.depot_stock_units = total_meals.min(u64::from(u32::MAX)) as u32;
    ledger
}

fn chronicle_event_broadcast(
    world: &World,
    ev: &Event,
) -> Option<(MemeKind, OutletKind, String)> {
    let place_name = ev
        .place
        .and_then(|p| world.land.places.get(p as usize))
        .map(|p| p.name.as_str());
    let town_id = ev
        .place
        .and_then(|p| world.land.places.get(p as usize))
        .map(|p| p.town)
        .or_else(|| world.beings.get(ev.who as usize).map(|b| b.town))
        .unwrap_or(0);
    let town_name = world
        .land
        .towns
        .get(town_id as usize)
        .map_or("town", |t| t.name.as_str());
    let location = place_name.unwrap_or(town_name);
    let who_name = world
        .beings
        .get(ev.who as usize)
        .map_or("A resident", |b| b.name.as_str());

    match ev.what {
        What::FoodDear => Some((
            MemeKind::SupplyAlert,
            OutletKind::Radio,
            format!(
                "Food prices surging in {town_name} (${:.2})",
                (ev.n.max(0) as f64) / 100.0
            ),
        )),
        What::Crashed | What::CrashedAlone => Some((
            MemeKind::TrafficAlert,
            OutletKind::Radio,
            format!("Crash reported near {location} — expect delays"),
        )),
        What::WentUnder => Some((
            MemeKind::News,
            OutletKind::Newspaper,
            format!("{location} closed after rent default"),
        )),
        What::Foreclosed => Some((
            MemeKind::News,
            OutletKind::Newspaper,
            format!("Bank foreclosed on home in {town_name}"),
        )),
        What::Strike => Some((
            MemeKind::News,
            OutletKind::Radio,
            format!("Workers on strike at {location}"),
        )),
        What::Elected => Some((
            MemeKind::News,
            OutletKind::Tv,
            format!("{who_name} elected in {town_name}"),
        )),
        What::Died => Some((
            MemeKind::News,
            OutletKind::Newspaper,
            format!("{who_name} passed away in {town_name}"),
        )),
        What::Mugged => Some((
            MemeKind::Rumor,
            OutletKind::Eristagram,
            format!("Mugging reported near {location}"),
        )),
        What::Burgled => Some((
            MemeKind::Rumor,
            OutletKind::Eristagram,
            format!("Break-in reported at {location}"),
        )),
        _ => None,
    }
}

fn event_town_and_edge(
    world: &World,
    ev: &Event,
    town_agg: &[TownTrafficAgg],
    edge_count: usize,
) -> (u16, u32) {
    if let Some(place_id) = ev.place
        && let Some(place) = world.land.places.get(place_id as usize)
    {
        let town = place.town;
        let edge = if (place.road as usize) < edge_count {
            place.road
        } else {
            town_agg
                .get(town as usize)
                .and_then(|a| a.first_edge)
                .unwrap_or(u32::MAX)
        };
        return (town, edge);
    }
    let town = world.beings.get(ev.who as usize).map_or(0, |b| b.town);
    let edge = town_agg
        .get(town as usize)
        .and_then(|a| a.first_edge)
        .unwrap_or(u32::MAX);
    (town, edge)
}

fn collect_town_rumor_venues(land: &Land, town: u16, out: &mut [usize; 3]) -> usize {
    let Some(town_info) = land.towns.get(town as usize) else {
        return 0;
    };
    let mut count = 0usize;
    for kind in [PlaceKind::Bar, PlaceKind::Diner, PlaceKind::Grocery] {
        if let Some(place_id) = land.in_town(town, kind).next() {
            let idx = place_id as usize;
            if idx < land.places.len() && count < out.len() {
                out[count] = idx;
                count += 1;
            }
        }
    }
    if count == 0 && !town_info.places.is_empty() {
        let first = town_info.places.start as usize;
        if first < land.places.len() {
            out[0] = first;
            count = 1;
        }
    }
    count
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

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_city_with_diagonal_highway() -> (Land, u32) {
        let mut land = Land::default();
        let cols = 8usize;
        let rows = 8usize;
        let step = 128.0_f32;
        for y in 0..rows {
            for x in 0..cols {
                land.nodes.push(Vec2::new(x as f32 * step, y as f32 * step));
            }
        }
        let node = |x: usize, y: usize| (y * cols + x) as u32;

        // 56 horizontal + 43 vertical local streets = 99 local roads across [0, 896]^2.
        for y in 0..rows {
            for x in 0..(cols - 1) {
                land.road(node(x, y), node(x + 1, y), 13.9);
            }
        }
        'vert: for y in 0..(rows - 1) {
            for x in 0..cols {
                if land.roads.len() == 99 {
                    break 'vert;
                }
                land.road(node(x, y), node(x, y + 1), 13.9);
            }
        }
        // Road #99: full-map diagonal highway spanning (0, 0) -> (896, 896).
        let diag_edge = land.road(node(0, 0), node(cols - 1, rows - 1), 27.8);
        land.finish();
        (land, diag_edge)
    }

    #[test]
    fn road_spatial_grid_diagonal_guard_matches_brute_force_identically() {
        let (land, diag_edge) = synthetic_city_with_diagonal_highway();
        assert_eq!(land.roads.len(), 100);
        assert_eq!(diag_edge, 99);

        let grid = RoadSpatialGrid::build(&land);
        assert_eq!(grid.dim, 10);
        assert_eq!(
            grid.overflow,
            vec![diag_edge],
            "full-map diagonal road must route to overflow instead of flooding dim^2 cells"
        );
        assert!(
            !grid.buckets.iter().flatten().any(|&edge| edge == diag_edge),
            "overflow road must not also be duplicated across grid buckets"
        );
        let bucket_entries: usize = grid.buckets.iter().map(Vec::len).sum();
        assert!(
            bucket_entries <= 99 * MAX_CELLS_PER_ROAD,
            "unexpected bucket entry count: {bucket_entries}"
        );

        let mut queries = Vec::with_capacity(64);
        // 8 points strictly closest to the diagonal highway (mid-block along y = x).
        queries.extend([
            Vec2::new(64.0, 64.0),
            Vec2::new(192.0, 192.0),
            Vec2::new(320.0, 320.0),
            Vec2::new(448.0, 448.0),
            Vec2::new(576.0, 576.0),
            Vec2::new(704.0, 704.0),
            Vec2::new(832.0, 832.0),
            Vec2::new(440.0, 456.0),
        ]);
        // 4 exact-tie junctions shared by local streets (< diag_edge) and the diagonal highway.
        queries.extend([
            Vec2::new(0.0, 0.0),
            Vec2::new(896.0, 896.0),
            Vec2::new(128.0, 128.0),
            Vec2::new(512.0, 512.0),
        ]);
        // 12 points far outside the map across all compass directions.
        queries.extend([
            Vec2::new(-5000.0, -5000.0),
            Vec2::new(6000.0, 6000.0),
            Vec2::new(-4000.0, 5000.0),
            Vec2::new(5000.0, -4000.0),
            Vec2::new(448.0, -3000.0),
            Vec2::new(448.0, 4000.0),
            Vec2::new(-3000.0, 448.0),
            Vec2::new(4000.0, 448.0),
            Vec2::new(-200.0, 20.0),
            Vec2::new(1100.0, 880.0),
            Vec2::new(10.0, -250.0),
            Vec2::new(890.0, 1150.0),
        ]);
        // 40 interior local-street and cell-boundary points.
        for iy in 0..5 {
            for ix in 0..8 {
                queries.push(Vec2::new(
                    17.0 + ix as f32 * 123.0,
                    23.0 + iy as f32 * 212.5,
                ));
            }
        }
        assert_eq!(queries.len(), 64);

        let mut diag_hits = 0usize;
        let mut local_hits = 0usize;
        for p in queries {
            let got = grid.nearest(&land, p);
            let expected = nearest_road_edge(&land, p);
            assert_eq!(got, expected, "RoadSpatialGrid::nearest mismatch at {p:?}");
            match got {
                Some(edge) if edge == diag_edge => diag_hits += 1,
                Some(_) => local_hits += 1,
                None => panic!("expected nearest road for finite query {p:?}"),
            }
        }
        assert!(diag_hits >= 8, "expected >= 8 diagonal highway hits, got {diag_hits}");
        assert!(local_hits >= 30, "expected >= 30 local street hits, got {local_hits}");

        // Exact tie at (0, 0) between local edge 0 and overflow diag_edge 99 must pick edge 0.
        assert_eq!(grid.nearest(&land, Vec2::ZERO), Some(0));
        // Non-finite queries return None identically to brute force.
        assert_eq!(grid.nearest(&land, Vec2::new(f32::NAN, 10.0)), None);
        assert_eq!(grid.nearest(&land, Vec2::new(10.0, f32::INFINITY)), None);
    }

    #[test]
    fn road_spatial_grid_caps_dim_at_64_without_diagonal_flood() {
        let mut land = Land::default();
        // 4_499 short roads across [0, 6600]^2 + 1 full-map diagonal road = 4_500 roads.
        let per_side = 67usize;
        let step = 100.0_f32;
        for y in 0..per_side {
            for x in 0..per_side {
                land.nodes.push(Vec2::new(x as f32 * step, y as f32 * step));
            }
        }
        let node = |x: usize, y: usize| (y * per_side + x) as u32;
        'horiz: for y in 0..per_side {
            for x in 0..(per_side - 1) {
                if land.roads.len() == 4_499 {
                    break 'horiz;
                }
                land.road(node(x, y), node(x + 1, y), 13.9);
            }
        }
        'vert: for x in 0..per_side {
            for y in 0..(per_side - 1) {
                if land.roads.len() == 4_499 {
                    break 'vert;
                }
                land.road(node(x, y), node(x, y + 1), 13.9);
            }
        }
        let diag_edge = land.road(node(0, 0), node(per_side - 1, per_side - 1), 27.8);
        assert_eq!(land.roads.len(), 4_500);
        land.finish();

        let grid = RoadSpatialGrid::build(&land);
        assert_eq!(grid.dim, MAX_GRID_DIM);
        assert_eq!(grid.buckets.len(), MAX_GRID_DIM * MAX_GRID_DIM);
        assert_eq!(grid.overflow, vec![diag_edge]);

        for p in [
            Vec2::new(50.0, 50.0),
            Vec2::new(3350.0, 3350.0),
            Vec2::new(6550.0, 6550.0),
            Vec2::new(-2000.0, -2000.0),
            Vec2::new(9000.0, 9000.0),
        ] {
            assert_eq!(grid.nearest(&land, p), nearest_road_edge(&land, p));
        }
    }

    #[test]
    fn bidirectional_roadblock_isolates_market_and_reopens_idempotently() {
        let mut world = World::county(11, 2, 16);
        assert!(world.markets[0].is_road_open());
        assert!(world.markets[1].is_road_open());

        let graph = LivingLandRoadGraph::from_world(&world);
        let ledger = ledger_from_world_with_markets(&world);
        assert_eq!(ledger.delta_cents(), 0);

        let mut society = SocietyState::new(&graph, ledger);
        let mut cursor = LivingSyncCursor::default();

        let town0_edges: Vec<u32> = (0..graph.edge_count() as u32)
            .filter(|&e| graph.edge_town(e) == 0)
            .collect();
        assert!(!town0_edges.is_empty());
        for &edge in &town0_edges {
            society
                .report_incident(
                    &graph,
                    HostIncident::RoadBlock {
                        edge,
                        severity_u8: 2,
                    },
                    None,
                )
                .expect("valid town 0 road edge");
        }

        // RoadBlock closes town 0's market road while leaving town 1 open.
        let r_block = graph.sync_bidirectional(&mut world, &mut society, &mut cursor);
        assert!(!world.markets[0].open_road);
        assert!(world.markets[1].open_road);
        assert_eq!(r_block.towns_closed, 1);
        assert_eq!(r_block.towns_reopened, 0);
        assert!(r_block.venue_rumors_injected > 0);
        assert_eq!(society.ledger.delta_cents(), 0);

        // Immediate re-sync with unchanged state is strictly idempotent.
        let chk_before = society.state_checksum();
        let media_before = society.media.total_active();
        let r_idem = graph.sync_bidirectional(&mut world, &mut society, &mut cursor);
        assert_eq!(r_idem, LivingCouplerReport::default());
        assert!(!world.markets[0].open_road);
        assert_eq!(society.state_checksum(), chk_before);
        assert_eq!(society.media.total_active(), media_before);
        assert_eq!(society.ledger.delta_cents(), 0);

        // Police dispatches clear roadblocks within 1 hour; next sync reopens town 0.
        society.step_hour(&graph);
        assert!(society.traffic.edges.iter().all(|e| e.blocked_vehicles == 0));
        let r_reopen = graph.sync_bidirectional(&mut world, &mut society, &mut cursor);
        assert!(world.markets[0].open_road);
        assert!(world.markets[1].open_road);
        assert_eq!(r_reopen.towns_closed, 0);
        assert_eq!(r_reopen.towns_reopened, 1);
        assert_eq!(society.ledger.delta_cents(), 0);

        // Re-sync after reopen remains idempotent with zero ledger drift.
        let r_after = graph.sync_bidirectional(&mut world, &mut society, &mut cursor);
        assert_eq!(r_after, LivingCouplerReport::default());
        assert_eq!(society.ledger.delta_cents(), 0);
    }
}
