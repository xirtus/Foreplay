//! Live bridge between Fernbank's playable road/traffic/audio stack and
//! `foreplay_eris::society`.
//!
//! - [`NetworkRoadGraph`] adapts [`Network`] lanes and junctions into a
//!   [`RoadGraph`], preserving bidirectional lane↔edge index mappings.
//! - [`IslandSocietyBridge`] owns a live [`SocietyState`] and zero-alloc
//!   [`AcousticRing`], mirrors active driver density and crash events from
//!   [`Traffic`], writes congestion-derived speed scales back through
//!   [`Traffic::set_lane_speed_scale`], and pushes sanitized
//!   [`CrowdMoodHistogram`] updates to [`GameAudio::apply_society_acoustics`].

use super::audio::GameAudio;
use super::traffic::{Network, Traffic};
use crate::layout::{Layout, Road};
use foreplay_audio::CrowdMoodHistogram;
use foreplay_eris::society::{
    AcousticRing, CrowdAcousticProfile, HostIncident, RoadGraph, SocietyState, SupplyLedger,
};

const MIN_EDGE_LENGTH_M: f32 = 1.0;
const DEFAULT_FREE_SPEED_MPS: f32 = 10.0;
const DEFAULT_LANE_WIDTH_M: f32 = 4.0;
const MIN_EDGE_CAPACITY: u32 = 4;
const MAX_EDGE_CAPACITY: u32 = 200;
const MIN_SPEED_SCALE: f32 = 0.15;
const MAX_SPEED_SCALE: f32 = 2.0;
const DEFAULT_LISTENER_DISTANCE_M: f32 = 25.0;
const MAX_LISTENER_DISTANCE_M: f32 = 2_000.0;
const PEOPLE_PER_EDGE_ESTIMATE: u32 = 40;
const SECONDS_PER_HOUR: u32 = 3_600;
const MAX_STEP_SECONDS: f32 = 86_400.0 * 31.0;

#[inline]
fn clean_f32(v: f32) -> f32 {
    if !v.is_finite() || v == 0.0 { 0.0 } else { v }
}

#[inline]
fn clean_unit(v: f32) -> f32 {
    let x = clean_f32(v);
    if x <= 0.0 { 0.0 } else { x.min(1.0) }
}

#[inline]
fn sanitize_distance_m(distance_m: f32) -> f32 {
    if !distance_m.is_finite() {
        return MAX_LISTENER_DISTANCE_M;
    }
    let d = distance_m.clamp(0.0, MAX_LISTENER_DISTANCE_M);
    if d == 0.0 { 0.0 } else { d }
}

#[inline]
fn speed_scale_for_edge(vehicles: u32, blocked_vehicles: u32, congestion: f32) -> f32 {
    if vehicles == 0 && blocked_vehicles == 0 {
        return 1.0;
    }
    if !congestion.is_finite() {
        return 1.0;
    }
    (1.0 - congestion.clamp(0.0, 1.0)).clamp(MIN_SPEED_SCALE, MAX_SPEED_SCALE)
}

#[inline]
fn sanitize_histogram(h: CrowdMoodHistogram) -> CrowdMoodHistogram {
    CrowdMoodHistogram {
        total_people: h.total_people,
        happy: clean_unit(h.happy),
        angry: clean_unit(h.angry),
        panic: clean_unit(h.panic),
        mourn: clean_unit(h.mourn),
        density: clean_unit(h.density),
        distance_m: sanitize_distance_m(h.distance_m),
    }
}

#[inline]
fn profile_to_histogram(profile: CrowdAcousticProfile) -> CrowdMoodHistogram {
    sanitize_histogram(CrowdMoodHistogram {
        total_people: profile.total_people,
        happy: profile.happy,
        angry: profile.angry,
        panic: profile.panic,
        mourn: profile.mourn,
        density: profile.density,
        distance_m: profile.distance_m,
    })
}

/// Blends a local visual-crowd [`CrowdMoodHistogram`] with a macro society
/// [`CrowdMoodHistogram`] without overwriting either non-empty source with zeros.
///
/// - If either source has `total_people == 0`, returns the other source sanitized.
/// - When both are active, sums `total_people` saturating, blends mood weights by
///   population share while preserving local/macro anger and panic peaks, keeps the
///   higher packing density, and uses the nearer effective listener distance.
#[must_use]
pub fn merge_crowd_histograms(
    local: CrowdMoodHistogram,
    society: CrowdMoodHistogram,
) -> CrowdMoodHistogram {
    let local = sanitize_histogram(local);
    let society = sanitize_histogram(society);
    if local.total_people == 0 {
        return society;
    }
    if society.total_people == 0 {
        return local;
    }
    let total_people = local.total_people.saturating_add(society.total_people);
    let lw = f64::from(local.total_people);
    let sw = f64::from(society.total_people);
    let inv = 1.0 / (lw + sw);
    let blend = |a: f32, b: f32| clean_unit(((f64::from(a) * lw + f64::from(b) * sw) * inv) as f32);
    sanitize_histogram(CrowdMoodHistogram {
        total_people,
        happy: blend(local.happy, society.happy),
        angry: blend(local.angry, society.angry).max(local.angry.max(society.angry) * 0.75),
        panic: blend(local.panic, society.panic).max(local.panic.max(society.panic) * 0.85),
        mourn: blend(local.mourn, society.mourn),
        density: local.density.max(society.density),
        distance_m: local.distance_m.min(society.distance_m),
    })
}

/// Effective listener distance (m) from `eye` to the nearest active town plaza
/// (hill town or harbour when distinct), clamped to `0.0..=2000.0` m.
#[must_use]
pub fn nearest_plaza_distance_m(lay: &Layout, eye: bevy_math::Vec3) -> f32 {
    if !eye.is_finite() {
        return MAX_LISTENER_DISTANCE_M;
    }
    let town_d = eye.distance(lay.town.plaza);
    let dist = if lay.harbor.plaza.distance_squared(lay.town.plaza) > 1.0 {
        town_d.min(eye.distance(lay.harbor.plaza))
    } else {
        town_d
    };
    sanitize_distance_m(dist)
}

/// Builds a minimal [`Layout`] containing only `roads`, useful for fast
/// headless society and traffic tests without generating terrain or calling
/// `Scene::build_level`.
#[must_use]
pub fn minimal_layout(roads: Vec<Road>) -> Layout {
    let mut lay = Layout::with_grid(2, 2, 1.0);
    lay.roads = roads;
    lay
}

#[derive(Clone, Debug, Default)]
struct NetworkEdge {
    length_m: f32,
    free_speed_mps: f32,
    capacity: u32,
    town: u16,
    neighbors: Vec<u32>,
}

/// Adapter exposing Fernbank's [`Network`] lanes and junctions as a
/// `foreplay_eris::society::RoadGraph`, preserving lane↔edge index mappings.
#[derive(Clone, Debug, Default)]
pub struct NetworkRoadGraph {
    edges: Vec<NetworkEdge>,
    lane_to_edge: Vec<Option<u32>>,
    edge_to_lane: Vec<usize>,
    town_edge_counts: Vec<u32>,
    town_count: u16,
}

impl NetworkRoadGraph {
    /// Builds a road graph from the island [`Layout`] and compiled [`Network`].
    ///
    /// When the layout defines distinct hill-town and harbour plazas, each
    /// lane is assigned to the nearer town (`0` = hill town, `1` = harbour).
    /// Degenerate lanes with zero or non-finite length are skipped safely.
    #[must_use]
    pub fn from_layout(lay: &Layout, net: &Network) -> Self {
        let has_harbor = lay.harbor.plaza.distance_squared(lay.town.plaza) > 1.0;
        let town_plaza = lay.town.plaza;
        let harbor_plaza = lay.harbor.plaza;
        Self::build(net, move |pts| {
            if !has_harbor || pts.is_empty() {
                return 0;
            }
            let mid = pts[pts.len() / 2];
            if mid.distance_squared(harbor_plaza) < mid.distance_squared(town_plaza) {
                1
            } else {
                0
            }
        })
    }

    /// Builds a single-town road graph directly from a [`Network`].
    #[must_use]
    pub fn from_network(net: &Network) -> Self {
        Self::build(net, |_| 0)
    }

    fn build(net: &Network, mut town_of: impl FnMut(&[bevy_math::Vec3]) -> u16) -> Self {
        let mut edges = Vec::with_capacity(net.lanes.len());
        let mut lane_to_edge = Vec::with_capacity(net.lanes.len());
        let mut edge_to_lane = Vec::with_capacity(net.lanes.len());

        for (lane_idx, lane) in net.lanes.iter().enumerate() {
            let raw_len = lane.length_m();
            if !raw_len.is_finite() || raw_len <= 0.0 {
                lane_to_edge.push(None);
                continue;
            }
            let length_m = raw_len.max(MIN_EDGE_LENGTH_M);
            let free_speed_mps = if lane.cruise.is_finite() && lane.cruise > 0.0 {
                lane.cruise
            } else {
                DEFAULT_FREE_SPEED_MPS
            };
            let width = if lane.width.is_finite() && lane.width > 0.0 {
                lane.width
            } else {
                DEFAULT_LANE_WIDTH_M
            };
            let cap_f = (length_m / 12.0) * (width / 4.0).clamp(1.0, 4.0);
            let capacity = if cap_f.is_finite() {
                cap_f.round().clamp(MIN_EDGE_CAPACITY as f32, MAX_EDGE_CAPACITY as f32) as u32
            } else {
                MIN_EDGE_CAPACITY
            };
            let town = town_of(&lane.pts);
            let edge_idx = match u32::try_from(edges.len()) {
                Ok(id) => id,
                Err(_) => {
                    lane_to_edge.push(None);
                    continue;
                }
            };
            edges.push(NetworkEdge {
                length_m,
                free_speed_mps,
                capacity,
                town,
                neighbors: Vec::new(),
            });
            lane_to_edge.push(Some(edge_idx));
            edge_to_lane.push(lane_idx);
        }

        for j in &net.junctions {
            let (Some(&Some(a)), Some(&Some(b))) =
                (lane_to_edge.get(j.lane), lane_to_edge.get(j.other))
            else {
                continue;
            };
            if a == b {
                continue;
            }
            let (ai, bi) = (a as usize, b as usize);
            if !edges[ai].neighbors.contains(&b) {
                edges[ai].neighbors.push(b);
            }
            if !edges[bi].neighbors.contains(&a) {
                edges[bi].neighbors.push(a);
            }
        }
        for edge in &mut edges {
            edge.neighbors.sort_unstable();
        }

        let town_count = edges.iter().map(|e| e.town).max().map_or(0, |t| t.saturating_add(1));
        let mut town_edge_counts = vec![0_u32; usize::from(town_count)];
        for edge in &edges {
            if let Some(slot) = town_edge_counts.get_mut(usize::from(edge.town)) {
                *slot = slot.saturating_add(1);
            }
        }

        Self {
            edges,
            lane_to_edge,
            edge_to_lane,
            town_edge_counts,
            town_count,
        }
    }

    /// Number of valid road edges assigned to `town` (`0` if out of range).
    #[must_use]
    pub fn town_edge_count(&self, town: u16) -> u32 {
        self.town_edge_counts.get(usize::from(town)).copied().unwrap_or(0)
    }

    /// Number of showcase lanes mapped (including any skipped degenerate lanes).
    #[must_use]
    pub fn lane_count(&self) -> usize {
        self.lane_to_edge.len()
    }

    /// Number of distinct town buckets represented (`0` when empty).
    #[must_use]
    pub const fn town_count(&self) -> u16 {
        self.town_count
    }

    /// Returns `true` if no valid drivable edges were mapped.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    /// Maps a showcase lane index to its society edge index, if present.
    #[must_use]
    pub fn edge_for_lane(&self, lane: usize) -> Option<u32> {
        self.lane_to_edge.get(lane).copied().flatten()
    }

    /// Maps a society edge index back to its showcase lane index, if valid.
    #[must_use]
    pub fn lane_for_edge(&self, edge: u32) -> Option<usize> {
        self.edge_to_lane.get(edge as usize).copied()
    }
}

impl RoadGraph for NetworkRoadGraph {
    fn edge_count(&self) -> usize {
        self.edges.len()
    }

    fn edge_length_m(&self, edge: u32) -> f32 {
        self.edges.get(edge as usize).map_or(MIN_EDGE_LENGTH_M, |e| e.length_m)
    }

    fn edge_speed_mps(&self, edge: u32) -> f32 {
        self.edges.get(edge as usize).map_or(DEFAULT_FREE_SPEED_MPS, |e| e.free_speed_mps)
    }

    fn edge_capacity(&self, edge: u32) -> u32 {
        self.edges.get(edge as usize).map_or(MIN_EDGE_CAPACITY, |e| e.capacity)
    }

    fn edge_town(&self, edge: u32) -> u16 {
        self.edges.get(edge as usize).map_or(0, |e| e.town)
    }

    fn edge_neighbors(&self, edge: u32) -> &[u32] {
        self.edges.get(edge as usize).map_or(&[], |e| e.neighbors.as_slice())
    }
}

/// Compact read-only snapshot of live island society state for HUD, tests, and
/// game-loop telemetry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IslandSocietySnapshot {
    pub day: u32,
    pub hour: u8,
    pub edge_count: usize,
    pub active_drivers: u32,
    pub crashing_drivers: u32,
    pub blocked_vehicles: u32,
    pub mean_congestion: f32,
    pub max_congestion: f32,
    pub mean_speed_scale: f32,
    pub active_dispatches: usize,
    pub resolved_dispatches: u32,
    pub active_memes: usize,
    pub ledger_delta_cents: i128,
    pub ambient_db_spl: f32,
    pub checksum: u64,
    pub histogram: CrowdMoodHistogram,
}

/// Live playable society simulator bound to a Fernbank [`Traffic`] network.
#[derive(Clone, Debug)]
pub struct IslandSocietyBridge {
    graph: NetworkRoadGraph,
    society: SocietyState,
    acoustic_ring: AcousticRing,
    lane_counts: Vec<u32>,
    lane_crashes: Vec<u32>,
    last_lane_crashes: Vec<u32>,
    last_unmapped_crashing: usize,
    seed: u64,
    population_estimate: u32,
    listener_distance_m: f32,
    accum_s: f64,
    hour_accum_s: u32,
}

impl IslandSocietyBridge {
    /// Creates a deterministic society bridge from a [`Layout`], [`Traffic`],
    /// and `seed`.
    #[must_use]
    pub fn new(lay: &Layout, traffic: &Traffic, seed: u64) -> Self {
        let graph = NetworkRoadGraph::from_layout(lay, &traffic.net);
        Self::from_graph(graph, traffic.net.lanes.len(), seed)
    }

    /// Creates a deterministic single-town society bridge directly from a
    /// [`Traffic`] network and `seed`.
    #[must_use]
    pub fn from_traffic(traffic: &Traffic, seed: u64) -> Self {
        let graph = NetworkRoadGraph::from_network(&traffic.net);
        Self::from_graph(graph, traffic.net.lanes.len(), seed)
    }

    fn from_graph(graph: NetworkRoadGraph, lane_len: usize, seed: u64) -> Self {
        let jitter = (seed % 50_000) as i64;
        let treasury = 5_000_000_i64 + jitter;
        let merchants = 3_000_000_i64 + jitter;
        let households = 10_000_000_i64 + jitter * 2;
        let stock = 1_000_u32 + (seed % 500) as u32;
        let ledger = SupplyLedger::new(treasury, merchants, households, stock);
        let population_estimate = (graph.edge_count() as u32).saturating_mul(PEOPLE_PER_EDGE_ESTIMATE);
        let society = SocietyState::new(&graph, ledger);
        Self {
            graph,
            society,
            acoustic_ring: AcousticRing::new(),
            lane_counts: vec![0; lane_len],
            lane_crashes: vec![0; lane_len],
            last_lane_crashes: vec![0; lane_len],
            last_unmapped_crashing: 0,
            seed,
            population_estimate,
            listener_distance_m: DEFAULT_LISTENER_DISTANCE_M,
            accum_s: 0.0,
            hour_accum_s: 0,
        }
    }

    /// Underlying road-graph adapter.
    #[must_use]
    pub const fn graph(&self) -> &NetworkRoadGraph {
        &self.graph
    }

    /// Shared reference to the live [`SocietyState`].
    #[must_use]
    pub const fn society(&self) -> &SocietyState {
        &self.society
    }

    /// Mutable reference to the live [`SocietyState`].
    pub fn society_mut(&mut self) -> &mut SocietyState {
        &mut self.society
    }

    /// Zero-allocation voice staging ring populated by [`Self::push_acoustics`].
    #[must_use]
    pub const fn acoustic_ring(&self) -> &AcousticRing {
        &self.acoustic_ring
    }

    /// Seed used to initialize this bridge.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Estimated total population feeding the crowd acoustic model.
    #[must_use]
    pub const fn population_estimate(&self) -> u32 {
        self.population_estimate
    }

    /// Override the population estimate feeding the crowd acoustic model.
    pub fn set_population_estimate(&mut self, population: u32) {
        self.population_estimate = population;
    }

    /// Effective distance (m) from listener to town crowd centroid.
    #[must_use]
    pub const fn listener_distance_m(&self) -> f32 {
        self.listener_distance_m
    }

    /// Set effective listener distance (m); non-finite values clamp to `2000.0`.
    pub fn set_listener_distance_m(&mut self, distance_m: f32) {
        self.listener_distance_m = sanitize_distance_m(distance_m);
    }

    /// Mirrors live traffic density and crash state into society edges and
    /// writes congestion-derived speed scales back onto `traffic`.
    ///
    /// Performs zero heap allocations per call.
    pub fn sync_traffic(&mut self, traffic: &mut Traffic) {
        self.lane_counts.fill(0);
        for lane in traffic.active_driver_lanes() {
            if let Some(count) = self.lane_counts.get_mut(lane) {
                *count = count.saturating_add(1);
            }
        }

        let mut busiest_edge: Option<(u32, u32)> = None;
        for (lane_idx, &count) in self.lane_counts.iter().enumerate() {
            if let Some(edge_idx) = self.graph.edge_for_lane(lane_idx) {
                if let Some(edge) = self.society.traffic.edges.get_mut(edge_idx as usize) {
                    edge.vehicles = count;
                    edge.recompute();
                }
                if count > 0 && busiest_edge.is_none_or(|(_, best)| count > best) {
                    busiest_edge = Some((edge_idx, count));
                }
            }
        }

        self.lane_crashes.fill(0);
        let mut total_crashing = 0usize;
        let mut unmapped_crashing = 0usize;
        for lane in traffic.crashing_driver_lanes() {
            total_crashing = total_crashing.saturating_add(1);
            if self.graph.edge_for_lane(lane).is_some()
                && let Some(slot) = self.lane_crashes.get_mut(lane)
            {
                *slot = slot.saturating_add(1);
            } else {
                unmapped_crashing = unmapped_crashing.saturating_add(1);
            }
        }

        if !self.graph.is_empty() {
            let driver_tag = u32::try_from(total_crashing).unwrap_or(u32::MAX);
            for (lane_idx, (&cur, &prev)) in
                self.lane_crashes.iter().zip(&self.last_lane_crashes).enumerate()
            {
                if cur > prev
                    && let Some(edge) = self.graph.edge_for_lane(lane_idx)
                {
                    let new_crashes = (cur - prev).min(u32::from(u8::MAX)) as u8;
                    let _ = self.society.report_incident(
                        &self.graph,
                        HostIncident::Crash {
                            edge,
                            driver: driver_tag,
                            severity_u8: new_crashes.max(1),
                        },
                        None,
                    );
                }
            }
            if unmapped_crashing > self.last_unmapped_crashing {
                let target_edge = busiest_edge.map_or(0, |(e, _)| e);
                let new_crashes =
                    (unmapped_crashing - self.last_unmapped_crashing).min(u8::MAX as usize) as u8;
                let _ = self.society.report_incident(
                    &self.graph,
                    HostIncident::Crash {
                        edge: target_edge,
                        driver: driver_tag,
                        severity_u8: new_crashes.max(1),
                    },
                    None,
                );
            }
        }
        self.last_lane_crashes.copy_from_slice(&self.lane_crashes);
        self.last_unmapped_crashing = unmapped_crashing;

        for lane_idx in 0..self.lane_counts.len() {
            let scale = match self
                .graph
                .edge_for_lane(lane_idx)
                .and_then(|e| self.society.traffic.edges.get(e as usize))
            {
                Some(edge) => speed_scale_for_edge(edge.vehicles, edge.blocked_vehicles, edge.congestion),
                None => 1.0,
            };
            traffic.set_lane_speed_scale(lane_idx, scale);
        }
    }

    /// Nearest mapped society edge to world position `pos` (xz) within `max_dist_m`.
    ///
    /// Returns `None` when `pos` or `max_dist_m` is non-finite, `max_dist_m < 0.0`,
    /// or no mapped lane lies within range. Zero heap allocations.
    #[must_use]
    pub fn nearest_edge(
        &self,
        traffic: &Traffic,
        pos: bevy_math::Vec3,
        max_dist_m: f32,
    ) -> Option<u32> {
        if !pos.is_finite() || !max_dist_m.is_finite() || max_dist_m < 0.0 || self.graph.is_empty()
        {
            return None;
        }
        let mut best: Option<(u32, f32)> = None;
        for (lane_idx, lane) in traffic.net.lanes.iter().enumerate() {
            let Some(edge_idx) = self.graph.edge_for_lane(lane_idx) else {
                continue;
            };
            if lane.pts.len() < 2 {
                continue;
            }
            let (_, d) = lane.project(pos);
            if d.is_finite() && d <= max_dist_m && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((edge_idx, d));
            }
        }
        best.map(|(edge, _)| edge)
    }

    /// Reports a physical incident through both macro traffic and town media.
    pub fn report_incident(&mut self, incident: HostIncident) -> Option<(u32, Option<u32>)> {
        self.society.report_incident(&self.graph, incident, None)
    }

    /// Advances the society simulation by `dt_s` seconds.
    ///
    /// Non-finite or non-positive `dt_s` values are ignored safely. Sub-second
    /// remainders accumulate in `f64` and step `MacroTraffic` in whole seconds;
    /// `TownMedia` decays and the clock advances once per 3,600 simulated seconds.
    pub fn step(&mut self, dt_s: f32) {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        let dt_clamped = dt_s.min(MAX_STEP_SECONDS);
        self.accum_s += f64::from(dt_clamped);
        let whole_s = self.accum_s.floor().min(u32::MAX as f64) as u32;
        if whole_s == 0 {
            return;
        }
        self.accum_s = (self.accum_s - f64::from(whole_s)).max(0.0);
        if self.accum_s == 0.0 {
            self.accum_s = 0.0;
        }

        self.society.traffic.step_edges(
            &self.graph,
            self.society.hour,
            whole_s,
            &mut self.society.ledger,
        );

        self.hour_accum_s = self.hour_accum_s.saturating_add(whole_s);
        while self.hour_accum_s >= SECONDS_PER_HOUR {
            self.hour_accum_s -= SECONDS_PER_HOUR;
            self.society.media.decay_hour();
            self.society.hour = (self.society.hour + 1) % 24;
            if self.society.hour == 0 {
                self.society.day = self.society.day.wrapping_add(1);
            }
        }
    }

    /// Computes the current closed-loop crowd acoustic profile across the
    /// island's active town buckets.
    #[must_use]
    pub fn acoustic_profile(&self) -> CrowdAcousticProfile {
        let towns = self.graph.town_count();
        let dist = sanitize_distance_m(self.listener_distance_m);
        if towns <= 1 {
            return self.society.town_acoustic_profile(
                &self.graph,
                0,
                self.population_estimate,
                dist,
            );
        }

        let total_edges = self.graph.edge_count().max(1);
        let mut happy = 0.0_f64;
        let mut angry = 0.0_f64;
        let mut panic = 0.0_f64;
        let mut mourn = 0.0_f64;
        let mut density = 0.0_f64;
        let mut ambient_db = 0.0_f32;
        let mut weight_sum = 0.0_f64;
        let mut total_people = 0_u32;

        for town in 0..towns {
            let town_edges = self.graph.town_edge_count(town) as usize;
            if town_edges == 0 {
                continue;
            }
            let town_pop = ((u64::from(self.population_estimate) * town_edges as u64)
                / total_edges as u64) as u32;
            let prof = self.society.town_acoustic_profile(&self.graph, town, town_pop, dist);
            let w = town_edges as f64;
            happy += f64::from(clean_unit(prof.happy)) * w;
            angry += f64::from(clean_unit(prof.angry)) * w;
            panic += f64::from(clean_unit(prof.panic)) * w;
            mourn += f64::from(clean_unit(prof.mourn)) * w;
            density += f64::from(clean_unit(prof.density)) * w;
            let db = clean_f32(prof.ambient_db_spl);
            if weight_sum == 0.0 || db > ambient_db {
                ambient_db = db;
            }
            weight_sum += w;
            total_people = total_people.saturating_add(prof.total_people);
        }

        if weight_sum <= 0.0 {
            return self.society.town_acoustic_profile(&self.graph, 0, 0, dist);
        }

        let inv = 1.0 / weight_sum;
        CrowdAcousticProfile {
            total_people,
            happy: clean_unit((happy * inv) as f32),
            angry: clean_unit((angry * inv) as f32),
            panic: clean_unit((panic * inv) as f32),
            mourn: clean_unit((mourn * inv) as f32),
            density: clean_unit((density * inv) as f32),
            distance_m: dist,
            ambient_db_spl: clean_f32(ambient_db),
        }
    }

    /// Current sanitized [`CrowdMoodHistogram`] ready for `foreplay-audio`.
    #[must_use]
    pub fn mood_histogram(&self) -> CrowdMoodHistogram {
        profile_to_histogram(self.acoustic_profile())
    }

    /// Collects town broadcasts into [`Self::acoustic_ring`] and pushes the
    /// live [`CrowdMoodHistogram`] into `audio`.
    pub fn push_acoustics(&mut self, audio: &mut GameAudio) -> CrowdMoodHistogram {
        let towns = self.graph.town_count().max(1);
        if towns == 1 {
            let _ = self.society.collect_acoustics(0, &mut self.acoustic_ring);
        } else {
            self.acoustic_ring.clear();
            for town in 0..towns {
                for m in self.society.media.active_in(town) {
                    if self.acoustic_ring.was_seen(m.id) {
                        continue;
                    }
                    let pkt = foreplay_eris::society::AcousticBroadcast::from_meme(m);
                    let _ = self.acoustic_ring.push_prioritized(pkt);
                }
            }
        }
        let hist = self.mood_histogram();
        audio.apply_society_acoustics(hist);
        hist
    }

    /// Builds a compact, finite, deterministic [`IslandSocietySnapshot`].
    #[must_use]
    pub fn snapshot(&self, traffic: &Traffic) -> IslandSocietySnapshot {
        let edge_count = self.society.traffic.edges.len();
        let mut cong_sum = 0.0_f64;
        let mut max_cong = 0.0_f32;
        let mut blocked_vehicles = 0_u32;
        let mut scale_sum = 0.0_f64;

        for (edge_idx, edge) in self.society.traffic.edges.iter().enumerate() {
            let c = clean_unit(edge.congestion);
            cong_sum += f64::from(c);
            if c > max_cong {
                max_cong = c;
            }
            blocked_vehicles = blocked_vehicles.saturating_add(edge.blocked_vehicles);
            let scale = self
                .graph
                .lane_for_edge(edge_idx as u32)
                .map_or(1.0, |lane| {
                    let s = traffic.lane_speed_scale(lane);
                    if s.is_finite() { s.clamp(0.0, MAX_SPEED_SCALE) } else { 1.0 }
                });
            scale_sum += f64::from(scale);
        }

        let (mean_congestion, mean_speed_scale) = if edge_count > 0 {
            let inv = 1.0 / edge_count as f64;
            (clean_unit((cong_sum * inv) as f32), clean_f32((scale_sum * inv) as f32))
        } else {
            (0.0, 1.0)
        };

        let profile = self.acoustic_profile();
        let histogram = profile_to_histogram(profile);
        let active_drivers = u32::try_from(traffic.active_driver_lanes().count()).unwrap_or(u32::MAX);
        let crashing_drivers = u32::try_from(traffic.crashing_drivers()).unwrap_or(u32::MAX);

        IslandSocietySnapshot {
            day: self.society.day,
            hour: self.society.hour,
            edge_count,
            active_drivers,
            crashing_drivers,
            blocked_vehicles,
            mean_congestion,
            max_congestion: clean_unit(max_cong),
            mean_speed_scale,
            active_dispatches: self.society.traffic.dispatches.len(),
            resolved_dispatches: self.society.traffic.resolved_dispatches,
            active_memes: self.society.media.total_active(),
            ledger_delta_cents: self.society.ledger.delta_cents(),
            ambient_db_spl: clean_f32(profile.ambient_db_spl),
            checksum: self.society.state_checksum(),
            histogram,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::drive::Garage;
    use super::super::traffic::{Junction, Lane};
    use super::*;
    use crate::layout::RoadKind;
    use bevy_math::{Vec2, Vec3};
    use foreplay_gameplay::{Surface, WaterSample, WorldQuery};

    struct FlatWorld;

    impl WorldQuery for FlatWorld {
        fn height(&self, _x: f32, _z: f32) -> f32 {
            2.0
        }

        fn blocked(&self, _p: Vec3, _r: f32) -> bool {
            false
        }

        fn push_out(&self, _p: Vec3, _r: f32) -> Vec2 {
            Vec2::ZERO
        }

        fn surface(&self, _x: f32, _z: f32) -> Surface {
            Surface::Asphalt
        }

        fn water(&self, _x: f32, _z: f32, _t: f32) -> Option<WaterSample> {
            None
        }
    }

    fn synthetic_cross_layout() -> Layout {
        let ew_pts: Vec<Vec3> = (0..=10)
            .map(|i| Vec3::new(-150.0 + i as f32 * 30.0, 2.0, 0.0))
            .collect();
        let ns_pts: Vec<Vec3> = (0..=10)
            .map(|i| Vec3::new(0.0, 2.0, -150.0 + i as f32 * 30.0))
            .collect();
        let harbor_pts: Vec<Vec3> = (0..=6)
            .map(|i| Vec3::new(260.0 + i as f32 * 20.0, 2.0, 240.0))
            .collect();

        let mut lay = minimal_layout(vec![
            Road {
                pts: ew_pts,
                width: 8.0,
                kind: RoadKind::Asphalt,
                closed: false,
            },
            Road {
                pts: ns_pts,
                width: 6.0,
                kind: RoadKind::Lane,
                closed: false,
            },
            Road {
                pts: harbor_pts,
                width: 6.0,
                kind: RoadKind::Asphalt,
                closed: false,
            },
        ]);
        lay.town.plaza = Vec3::new(0.0, 2.0, 0.0);
        lay.harbor.plaza = Vec3::new(320.0, 2.0, 240.0);
        lay
    }

    fn assert_finite_non_neg_zero(v: f32, label: &str) {
        assert!(v.is_finite(), "{label} must be finite, got {v}");
        assert!(
            !(v == 0.0 && v.is_sign_negative()),
            "{label} must not be negative zero"
        );
    }

    #[test]
    fn network_road_graph_maps_lanes_junctions_towns_and_skips_degenerate() {
        let lay = synthetic_cross_layout();
        let traffic = Traffic::new(&lay);
        let graph = NetworkRoadGraph::from_layout(&lay, &traffic.net);

        assert_eq!(graph.edge_count(), 3);
        assert_eq!(graph.lane_count(), 3);
        assert!(!graph.is_empty());
        assert_eq!(graph.town_count(), 2);
        assert_eq!(graph.town_edge_count(0), 2);
        assert_eq!(graph.town_edge_count(1), 1);
        assert_eq!(graph.town_edge_count(9), 0);

        for lane in 0..traffic.net.lanes.len() {
            let edge = graph.edge_for_lane(lane).expect("lane mapped to edge");
            assert_eq!(graph.lane_for_edge(edge), Some(lane));
            assert!(graph.edge_length_m(edge).is_finite() && graph.edge_length_m(edge) > 0.0);
            assert!(graph.edge_speed_mps(edge).is_finite() && graph.edge_speed_mps(edge) > 0.0);
            assert!(graph.edge_capacity(edge) >= MIN_EDGE_CAPACITY);
        }

        let e0 = graph.edge_for_lane(0).unwrap();
        let e1 = graph.edge_for_lane(1).unwrap();
        let e2 = graph.edge_for_lane(2).unwrap();
        assert!(graph.edge_neighbors(e0).contains(&e1));
        assert!(graph.edge_neighbors(e1).contains(&e0));
        assert_eq!(graph.edge_town(e0), 0);
        assert_eq!(graph.edge_town(e2), 1);

        let single = NetworkRoadGraph::from_network(&traffic.net);
        assert_eq!(single.town_count(), 1);
        assert_eq!(single.town_edge_count(0), 3);

        // Degenerate lanes (empty, single point, NaN length) are skipped while preserving valid lane<->edge mapping.
        let net = Network {
            lanes: vec![
                Lane {
                    pts: vec![Vec3::ZERO],
                    cum: vec![0.0],
                    width: 4.0,
                    closed: false,
                    cruise: 10.0,
                },
                Lane {
                    pts: vec![Vec3::ZERO, Vec3::new(60.0, 0.0, 0.0)],
                    cum: vec![0.0, 60.0],
                    width: f32::NAN,
                    closed: false,
                    cruise: f32::INFINITY,
                },
                Lane {
                    pts: vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(f32::NAN, 0.0, 0.0)],
                    cum: vec![0.0, f32::NAN],
                    width: 4.0,
                    closed: false,
                    cruise: 10.0,
                },
                Lane {
                    pts: vec![Vec3::new(30.0, 0.0, -30.0), Vec3::new(30.0, 0.0, 30.0)],
                    cum: vec![0.0, 60.0],
                    width: 6.0,
                    closed: false,
                    cruise: 12.0,
                },
            ],
            junctions: vec![
                Junction {
                    lane: 0,
                    s: 0.0,
                    other: 1,
                    other_s: 0.0,
                    pos: Vec3::ZERO,
                },
                Junction {
                    lane: 1,
                    s: 30.0,
                    other: 3,
                    other_s: 30.0,
                    pos: Vec3::new(30.0, 0.0, 0.0),
                },
            ],
        };
        let filtered = NetworkRoadGraph::from_network(&net);
        assert_eq!(filtered.lane_count(), 4);
        assert_eq!(filtered.edge_count(), 2);
        assert_eq!(filtered.edge_for_lane(0), None);
        assert_eq!(filtered.edge_for_lane(1), Some(0));
        assert_eq!(filtered.edge_for_lane(2), None);
        assert_eq!(filtered.edge_for_lane(3), Some(1));
        assert_eq!(filtered.lane_for_edge(0), Some(1));
        assert_eq!(filtered.lane_for_edge(1), Some(3));
        assert_eq!(filtered.edge_speed_mps(0), DEFAULT_FREE_SPEED_MPS);
        assert!(filtered.edge_neighbors(0).contains(&1));
        assert!(filtered.edge_neighbors(1).contains(&0));
    }

    #[test]
    fn sync_traffic_step_and_snapshot_bounds_and_hour_advance() {
        let lay = synthetic_cross_layout();
        let mut traffic = Traffic::new(&lay);
        let mut garage = Garage::new();
        traffic.spawn(&mut garage, &FlatWorld, Vec3::new(0.0, 2.0, -500.0));

        let mut bridge = IslandSocietyBridge::new(&lay, &traffic, 123);
        bridge.sync_traffic(&mut traffic);
        for _ in 0..240 {
            bridge.sync_traffic(&mut traffic);
            bridge.step(1.0 / 120.0);
        }
        bridge.step(3_600.0);
        bridge.sync_traffic(&mut traffic);

        let snap = bridge.snapshot(&traffic);
        assert_eq!(snap.edge_count, 3);
        assert_eq!(snap.hour, 9);
        assert_eq!(snap.ledger_delta_cents, 0);
        assert!(snap.active_drivers > 0);
        assert_finite_non_neg_zero(snap.mean_congestion, "mean_congestion");
        assert_finite_non_neg_zero(snap.max_congestion, "max_congestion");
        assert_finite_non_neg_zero(snap.mean_speed_scale, "mean_speed_scale");
        assert_finite_non_neg_zero(snap.ambient_db_spl, "ambient_db_spl");
        assert!((0.0..=1.0).contains(&snap.mean_congestion));
        assert!((0.0..=1.0).contains(&snap.max_congestion));
        assert!((0.0..=2.0).contains(&snap.mean_speed_scale));

        let mut occupied = [false; 3];
        for lane in traffic.active_driver_lanes() {
            if let Some(slot) = occupied.get_mut(lane) {
                *slot = true;
            }
        }
        for lane in 0..traffic.net.lanes.len() {
            let s = traffic.lane_speed_scale(lane);
            assert!(s.is_finite() && (0.0..=2.0).contains(&s));
            if !occupied[lane] {
                assert_eq!(s, 1.0);
            }
        }
    }

    #[test]
    fn crash_lane_attribution_targets_exact_crashed_lanes_including_concurrent_crashes() {
        let lay = synthetic_cross_layout();
        let mut traffic = Traffic::new(&lay);
        let mut garage = Garage::new();
        traffic.spawn(&mut garage, &FlatWorld, Vec3::new(0.0, 2.0, -500.0));

        let mut bridge = IslandSocietyBridge::new(&lay, &traffic, 77);
        bridge.sync_traffic(&mut traffic);
        assert_eq!(bridge.snapshot(&traffic).crashing_drivers, 0);
        assert_eq!(bridge.snapshot(&traffic).blocked_vehicles, 0);

        // Pick two drivers on distinct lanes (harbour lane 2 first, then a hill-town lane).
        let (car_a, lane_a) = traffic
            .drivers
            .iter()
            .find(|d| d.lane == 2)
            .map(|d| (d.car, d.lane))
            .expect("driver spawned on lane 2");
        let (car_b, lane_b) = traffic
            .drivers
            .iter()
            .find(|d| d.lane != lane_a)
            .map(|d| (d.car, d.lane))
            .expect("driver spawned on distinct lane");
        let edge_a = bridge.graph().edge_for_lane(lane_a).unwrap();
        let edge_b = bridge.graph().edge_for_lane(lane_b).unwrap();
        assert_ne!(edge_a, edge_b);

        // First crash on lane_a: attributed strictly to edge_a, not edge_b.
        garage.cars[car_a].wrecked = true;
        traffic.step(1.0 / 120.0, &mut garage, &FlatWorld, None, Vec3::ZERO, &[]);
        bridge.sync_traffic(&mut traffic);

        assert!(bridge.society().traffic.edges[edge_a as usize].blocked_vehicles > 0);
        assert_eq!(bridge.society().traffic.edges[edge_b as usize].blocked_vehicles, 0);
        assert!(
            bridge
                .society()
                .traffic
                .dispatches
                .iter()
                .any(|d| d.target_edge == edge_a)
        );
        assert!(traffic.lane_speed_scale(lane_a) < 1.0);
        let snap_after_a = bridge.snapshot(&traffic);
        assert_eq!(snap_after_a.crashing_drivers, 1);
        assert!(snap_after_a.active_memes >= 1);

        // Second concurrent crash on lane_b while car_a remains crashed: attributed to edge_b.
        garage.cars[car_b].wrecked = true;
        traffic.step(1.0 / 120.0, &mut garage, &FlatWorld, None, Vec3::ZERO, &[]);
        bridge.sync_traffic(&mut traffic);

        assert!(bridge.society().traffic.edges[edge_b as usize].blocked_vehicles > 0);
        assert!(
            bridge
                .society()
                .traffic
                .dispatches
                .iter()
                .any(|d| d.target_edge == edge_b)
        );
        assert!(traffic.lane_speed_scale(lane_b) < 1.0);
        let snap_after_b = bridge.snapshot(&traffic);
        assert_eq!(snap_after_b.crashing_drivers, 2);

        // Tow dispatch ETA is 420 s: stepping 420 s clears both road blockages cleanly.
        bridge.step(420.0);
        bridge.sync_traffic(&mut traffic);
        let cleared = bridge.snapshot(&traffic);
        assert_eq!(cleared.blocked_vehicles, 0);
        assert!(cleared.resolved_dispatches >= 6);
        assert_eq!(cleared.ledger_delta_cents, 0);
    }

    #[test]
    fn incident_reduces_lane_speed_scale_and_clears_after_dispatch() {
        let lay = synthetic_cross_layout();
        let mut traffic = Traffic::new(&lay);
        let mut bridge = IslandSocietyBridge::new(&lay, &traffic, 99);

        bridge.sync_traffic(&mut traffic);
        assert_eq!(traffic.lane_speed_scale(0), 1.0);

        let incident = bridge.report_incident(HostIncident::RoadBlock {
            edge: 0,
            severity_u8: 3,
        });
        assert!(incident.is_some());

        bridge.sync_traffic(&mut traffic);
        let slowed = traffic.lane_speed_scale(0);
        assert!(slowed < 1.0 && slowed >= MIN_SPEED_SCALE);
        let during = bridge.snapshot(&traffic);
        assert!(during.blocked_vehicles > 0);
        assert!(during.active_dispatches > 0);
        assert!(during.active_memes > 0);

        bridge.step(240.0);
        bridge.sync_traffic(&mut traffic);
        assert_eq!(traffic.lane_speed_scale(0), 1.0);
        let after = bridge.snapshot(&traffic);
        assert_eq!(after.blocked_vehicles, 0);
        assert!(after.resolved_dispatches >= 1);
    }

    #[test]
    fn nearest_edge_and_plaza_distance_handle_spatial_and_non_finite_inputs() {
        let lay = synthetic_cross_layout();
        let traffic = Traffic::new(&lay);
        let bridge = IslandSocietyBridge::new(&lay, &traffic, 11);

        assert_eq!(
            bridge.nearest_edge(&traffic, Vec3::new(310.0, 2.0, 242.0), 20.0),
            bridge.graph().edge_for_lane(2)
        );
        assert_eq!(
            bridge.nearest_edge(&traffic, Vec3::new(0.0, 2.0, 500.0), 20.0),
            None
        );
        assert_eq!(
            bridge.nearest_edge(&traffic, Vec3::new(f32::NAN, 0.0, 0.0), 50.0),
            None
        );
        assert_eq!(
            bridge.nearest_edge(&traffic, Vec3::ZERO, -1.0),
            None
        );

        let d_harbor = nearest_plaza_distance_m(&lay, Vec3::new(325.0, 2.0, 240.0));
        assert!((d_harbor - 5.0).abs() < 1e-3);
        let d_town = nearest_plaza_distance_m(&lay, Vec3::new(0.0, 2.0, 0.0));
        assert_eq!(d_town, 0.0);
        assert!(!d_town.is_sign_negative());
        assert_eq!(
            nearest_plaza_distance_m(&lay, Vec3::splat(f32::NAN)),
            MAX_LISTENER_DISTANCE_M
        );
    }

    #[test]
    fn step_caps_f32_max_and_ignores_non_positive_or_non_finite_dt() {
        let lay = synthetic_cross_layout();
        let traffic = Traffic::new(&lay);
        let mut bridge = IslandSocietyBridge::new(&lay, &traffic, 314);
        let before = bridge.snapshot(&traffic);

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -5.0, 0.0, -0.0] {
            bridge.step(bad);
        }
        assert_eq!(bridge.snapshot(&traffic), before);

        // f32::MAX must clamp to MAX_STEP_SECONDS (31 days = 744 hours), never hang or overflow.
        bridge.step(f32::MAX);
        let after = bridge.snapshot(&traffic);
        assert_eq!(after.day, 31);
        assert_eq!(after.hour, 8);
        assert_eq!(after.ledger_delta_cents, 0);
        assert_finite_non_neg_zero(after.mean_congestion, "mean_congestion");
        assert_finite_non_neg_zero(after.max_congestion, "max_congestion");
        assert_finite_non_neg_zero(after.mean_speed_scale, "mean_speed_scale");
        assert_finite_non_neg_zero(after.ambient_db_spl, "ambient_db_spl");
    }

    #[test]
    fn identical_seeds_are_deterministic_and_distinct_seeds_diverge() {
        let lay = synthetic_cross_layout();
        let mut t1 = Traffic::new(&lay);
        let mut t2 = Traffic::new(&lay);

        let mut b1 = IslandSocietyBridge::new(&lay, &t1, 4242);
        let mut b2 = IslandSocietyBridge::new(&lay, &t2, 4242);
        let other = IslandSocietyBridge::new(&lay, &t1, 4243);
        assert_ne!(b1.snapshot(&t1).checksum, other.snapshot(&t1).checksum);

        for tick in 0..12 {
            if tick == 4 {
                let inc = HostIncident::Crash {
                    edge: 0,
                    driver: 1,
                    severity_u8: 2,
                };
                b1.report_incident(inc);
                b2.report_incident(inc);
            }
            b1.sync_traffic(&mut t1);
            b2.sync_traffic(&mut t2);
            b1.step(0.65);
            b2.step(0.65);
        }

        assert_eq!(b1.snapshot(&t1), b2.snapshot(&t2));
        for lane in 0..t1.net.lanes.len() {
            assert_eq!(t1.lane_speed_scale(lane), t2.lane_speed_scale(lane));
        }
    }

    #[test]
    fn push_acoustics_and_merge_crowd_histograms_preserve_mood_without_zero_overwrite() {
        let lay = synthetic_cross_layout();
        let mut traffic = Traffic::new(&lay);
        let mut bridge = IslandSocietyBridge::new(&lay, &traffic, 5);
        let mut audio = GameAudio::new();

        bridge.report_incident(HostIncident::Fire {
            edge: 0,
            severity_u8: 2,
        });
        bridge.sync_traffic(&mut traffic);

        let soc_hist = bridge.push_acoustics(&mut audio);
        assert!(!bridge.acoustic_ring().is_empty());
        assert!(soc_hist.total_people > 0);
        for (v, name) in [
            (soc_hist.happy, "happy"),
            (soc_hist.angry, "angry"),
            (soc_hist.panic, "panic"),
            (soc_hist.mourn, "mourn"),
            (soc_hist.density, "density"),
            (soc_hist.distance_m, "distance_m"),
        ] {
            assert_finite_non_neg_zero(v, name);
        }

        // Empty local crowd never overwrites live society histogram with zeros.
        assert_eq!(
            merge_crowd_histograms(CrowdMoodHistogram::CALM_EMPTY, soc_hist),
            soc_hist
        );

        // Empty society histogram never overwrites live local crowd with zeros.
        let local_panic = CrowdMoodHistogram {
            total_people: 16,
            happy: 0.1,
            angry: 0.4,
            panic: 0.9,
            mourn: 0.0,
            density: 0.5,
            distance_m: 10.0,
        };
        assert_eq!(
            merge_crowd_histograms(local_panic, CrowdMoodHistogram::CALM_EMPTY),
            local_panic
        );

        // Merging both sums populations, takes nearer distance, and preserves panic peak.
        let merged = merge_crowd_histograms(local_panic, soc_hist);
        assert_eq!(
            merged.total_people,
            local_panic.total_people + soc_hist.total_people
        );
        assert!(merged.panic >= local_panic.panic * 0.85 - 1e-5);
        assert!(merged.distance_m <= local_panic.distance_m);
        assert!(merged.density >= local_panic.density.max(soc_hist.density) - 1e-5);

        // Non-finite and negative-zero inputs sanitize cleanly and render finite PCM.
        let dirty = merge_crowd_histograms(
            CrowdMoodHistogram {
                total_people: 10,
                happy: f32::NAN,
                angry: f32::INFINITY,
                panic: -0.0,
                mourn: -4.0,
                density: 5.0,
                distance_m: f32::NAN,
            },
            soc_hist,
        );
        assert_finite_non_neg_zero(dirty.happy, "dirty.happy");
        assert_finite_non_neg_zero(dirty.angry, "dirty.angry");
        assert_finite_non_neg_zero(dirty.panic, "dirty.panic");
        assert_finite_non_neg_zero(dirty.mourn, "dirty.mourn");
        assert_finite_non_neg_zero(dirty.density, "dirty.density");
        assert_finite_non_neg_zero(dirty.distance_m, "dirty.distance_m");

        audio.apply_society_acoustics(dirty);
        let mut frames = [[0.0_f32; 2]; 256];
        audio.mix.render(&mut frames);
        for [l, r] in frames {
            assert!(l.is_finite() && r.is_finite());
        }
    }

    #[test]
    fn empty_layout_and_degenerate_inputs_are_safe() {
        for lay in [
            minimal_layout(Vec::new()),
            minimal_layout(vec![Road {
                pts: vec![Vec3::ZERO],
                width: 4.0,
                kind: RoadKind::Asphalt,
                closed: false,
            }]),
        ] {
            let mut traffic = Traffic::new(&lay);
            let mut bridge = IslandSocietyBridge::new(&lay, &traffic, 0);
            let mut audio = GameAudio::new();

            assert!(bridge.graph().is_empty());
            assert_eq!(bridge.graph().edge_count(), 0);
            assert_eq!(bridge.graph().town_count(), 0);
            assert_eq!(bridge.nearest_edge(&traffic, Vec3::ZERO, 100.0), None);
            assert_eq!(
                bridge.report_incident(HostIncident::Fire {
                    edge: 0,
                    severity_u8: 1,
                }),
                None
            );

            bridge.set_listener_distance_m(f32::NAN);
            assert_eq!(bridge.listener_distance_m(), MAX_LISTENER_DISTANCE_M);
            bridge.set_listener_distance_m(-0.0);
            assert_eq!(bridge.listener_distance_m(), 0.0);
            assert!(!bridge.listener_distance_m().is_sign_negative());
            bridge.set_population_estimate(0);

            bridge.step(f32::NAN);
            bridge.step(f32::INFINITY);
            bridge.step(f32::MAX);
            bridge.step(-10.0);
            bridge.step(0.0);
            bridge.sync_traffic(&mut traffic);
            let _ = bridge.push_acoustics(&mut audio);

            let snap = bridge.snapshot(&traffic);
            assert_eq!(snap.edge_count, 0);
            assert_eq!(snap.active_drivers, 0);
            assert_eq!(snap.crashing_drivers, 0);
            assert_eq!(snap.mean_congestion, 0.0);
            assert_eq!(snap.max_congestion, 0.0);
            assert_eq!(snap.mean_speed_scale, 1.0);
            assert_eq!(snap.ledger_delta_cents, 0);
            assert_finite_non_neg_zero(snap.ambient_db_spl, "ambient_db_spl");
            assert_eq!(snap.histogram.total_people, 0);
        }
    }
}
