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
fn profile_to_histogram(profile: CrowdAcousticProfile) -> CrowdMoodHistogram {
    CrowdMoodHistogram {
        total_people: profile.total_people,
        happy: clean_unit(profile.happy),
        angry: clean_unit(profile.angry),
        panic: clean_unit(profile.panic),
        mourn: clean_unit(profile.mourn),
        density: clean_unit(profile.density),
        distance_m: sanitize_distance_m(profile.distance_m),
    }
    .sanitize()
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
    seed: u64,
    population_estimate: u32,
    listener_distance_m: f32,
    last_crashing_drivers: usize,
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
            seed,
            population_estimate,
            listener_distance_m: DEFAULT_LISTENER_DISTANCE_M,
            last_crashing_drivers: 0,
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

        let crashing = traffic.crashing_drivers();
        if crashing > self.last_crashing_drivers && !self.graph.is_empty() {
            let crash_edge = traffic
                .crashing_driver_lanes()
                .filter_map(|lane_idx| self.graph.edge_for_lane(lane_idx))
                .next();
            let target_edge = crash_edge.or_else(|| busiest_edge.map(|(e, _)| e)).unwrap_or(0);
            let new_crashes = (crashing - self.last_crashing_drivers).min(u8::MAX as usize) as u8;
            let _ = self.society.report_incident(
                &self.graph,
                HostIncident::Crash {
                    edge: target_edge,
                    driver: u32::try_from(crashing).unwrap_or(u32::MAX),
                    severity_u8: new_crashes.max(1),
                },
                None,
            );
        }
        self.last_crashing_drivers = crashing;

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
