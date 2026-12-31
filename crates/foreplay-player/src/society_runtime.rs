// SPDX-License-Identifier: MPL-2.0
//! Unified `MPL-2.0` living-society runtime hub bridging:
//! - [`foreplay_eris::society`] (`SocietyState`, `RoadGraph`, `HostIncident`, `SupplyLedger`,
//!   `AcousticRing`, `CrowdAcousticProfile`, `DualCultureField`)
//! - [`foreplay_core::city_sample_benchmark`] (`MetropolisWorld`, `MetropolisRoadNetwork`,
//!   `RoadTier`, `ZoningDistrict`) and [`crate::nanite_metropolis_runtime::NaniteMetropolisRuntime`]
//! - [`foreplay_audio`] (`CrowdMoodHistogram`, `CrowdMurmurBed`, `IslandSoundscape`)
//! - [`foreplay_sim`] (`SimWorld`, `ReputationLedger`, `FactionMatrix`, `VendorCatalog`,
//!   `SocietyWorldEnv`)
//!
//! Zero `unsafe`, zero per-tick audio heap allocations, and strictly finite,
//! non-negative-zero numeric outputs across degenerate inputs.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use bevy_math::Vec3;
use foreplay_audio::{CrowdMoodHistogram, CrowdMurmurBed, IslandSoundscape};
use foreplay_core::city_sample_benchmark::{
    MetropolisRoadNetwork, MetropolisWorld, RoadTier, ZoningDistrict,
};
use foreplay_eris::acoustic::DEFAULT_AMBIENT_DB;
use foreplay_eris::society::{
    AcousticBroadcast, AcousticRing, BodyBridge, CrowdAcousticProfile, DriverState,
    DualCultureField, HostIncident, RoadGraph, SocietyState, SupplyLedger,
};
use foreplay_sim::npc_society::{
    ReputationLedger, ReputationTier, ReputationTierChanged, SocietyWorldEnv,
};
use foreplay_sim::social_economy::{
    AffiliationStanding, BASIS_POINTS_DENOM, FactionId, FactionMatrix, VendorCatalog,
};
use foreplay_sim::{SimEventQueue, SimWorld, StableSimId};

use crate::nanite_metropolis_runtime::NaniteMetropolisRuntime;

/// Maximum simulated wall time accepted in a single [`SocietyRuntime::step`] call (31 days).
pub const MAX_SOCIETY_STEP_SECONDS: f64 = 86_400.0 * 31.0;

/// Default stereo sample rate (Hz) used by the owned [`CrowdMurmurBed`].
pub const SOCIETY_AUDIO_SAMPLE_RATE_HZ: f32 = 48_000.0;

const SECONDS_PER_HOUR: u32 = 3_600;
const DEFAULT_EDGE_LENGTH_M: f32 = 120.0;
const DEFAULT_EDGE_SPEED_MPS: f32 = 13.9;
const MIN_EDGE_CAPACITY: u32 = 4;
const MAX_CROWD_DISTANCE_M: f32 = 2_000.0;

#[inline]
fn clean_unit(v: f32) -> f32 {
    if !v.is_finite() || v <= 0.0 {
        0.0
    } else if v >= 1.0 {
        1.0
    } else {
        v
    }
}

#[inline]
fn clean_distance_m(distance_m: f32) -> f32 {
    if !distance_m.is_finite() {
        MAX_CROWD_DISTANCE_M
    } else if distance_m <= 0.0 {
        0.0
    } else {
        distance_m.min(MAX_CROWD_DISTANCE_M)
    }
}

#[inline]
fn sanitize_positive(v: f32, fallback: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        fallback
    }
}

#[inline]
fn tier_speed_mps(tier: RoadTier, is_ramp: bool) -> f32 {
    match tier {
        RoadTier::FreewayElevated => {
            if is_ramp {
                16.7
            } else {
                27.8
            }
        }
        RoadTier::ArterialBoulevard => 16.7,
        RoadTier::CollectorStreet => 11.1,
        RoadTier::Alleyway => 5.6,
    }
}

#[inline]
fn segment_capacity(lane_count: u8, length_m: f32) -> u32 {
    let lanes = u32::from(lane_count.max(1));
    let scaled = ((lanes as f32) * (length_m / 18.0)).round();
    if scaled.is_finite() && scaled >= MIN_EDGE_CAPACITY as f32 {
        scaled.min(u32::MAX as f32) as u32
    } else {
        MIN_EDGE_CAPACITY
    }
}

#[inline]
const fn zoning_town_id(zoning: ZoningDistrict) -> u16 {
    match zoning {
        ZoningDistrict::DowntownHighrise => 0,
        ZoningDistrict::MidriseCommercial => 1,
        ZoningDistrict::HistoricMasonry => 2,
        ZoningDistrict::WaterfrontPlaza => 3,
        ZoningDistrict::IndustrialLoft => 4,
    }
}

fn segment_town(network: &MetropolisRoadNetwork, start: Vec3, end: Vec3) -> u16 {
    let cfg = &network.config;
    if network.blocks.is_empty()
        || cfg.blocks_x == 0
        || cfg.blocks_z == 0
        || !cfg.span_x_m.is_finite()
        || !cfg.span_z_m.is_finite()
        || cfg.span_x_m <= 0.0
        || cfg.span_z_m <= 0.0
    {
        return 0;
    }
    let mid_x = 0.5 * (start.x + end.x);
    let mid_z = 0.5 * (start.z + end.z);
    if !mid_x.is_finite() || !mid_z.is_finite() {
        return 0;
    }
    let half_x = cfg.span_x_m * 0.5;
    let half_z = cfg.span_z_m * 0.5;
    let u = ((mid_x + half_x) / cfg.span_x_m).clamp(0.0, 0.999_999);
    let v = ((mid_z + half_z) / cfg.span_z_m).clamp(0.0, 0.999_999);
    let bx = ((u * cfg.blocks_x as f32).floor() as usize).min(cfg.blocks_x as usize - 1);
    let bz = ((v * cfg.blocks_z as f32).floor() as usize).min(cfg.blocks_z as usize - 1);
    let block_idx = bz * (cfg.blocks_x as usize) + bx;
    network
        .blocks
        .get(block_idx)
        .map_or(0, |b| zoning_town_id(b.zoning))
}

/// Converts a [`CrowdAcousticProfile`] into a sanitized, non-negative-zero
/// [`CrowdMoodHistogram`] ready for [`CrowdMurmurBed`] or [`IslandSoundscape`].
#[must_use]
pub fn profile_to_crowd_histogram(profile: CrowdAcousticProfile) -> CrowdMoodHistogram {
    CrowdMoodHistogram {
        total_people: profile.total_people,
        happy: clean_unit(profile.happy),
        angry: clean_unit(profile.angry),
        panic: clean_unit(profile.panic),
        mourn: clean_unit(profile.mourn),
        density: clean_unit(profile.density),
        distance_m: clean_distance_m(profile.distance_m),
    }
}

/// Single road edge inside [`MetropolisRoadGraph`].
#[derive(Clone, Debug, PartialEq)]
pub struct MetropolisRoadEdge {
    pub length_m: f32,
    pub free_speed_mps: f32,
    pub capacity: u32,
    pub town: u16,
    pub tier: RoadTier,
    pub neighbors: Vec<u32>,
}

/// City road graph implementing [`RoadGraph`] for [`SocietyState`].
///
/// Constructible from ring specs, arterial/collector city grids, or directly from
/// a live [`MetropolisRoadNetwork`] / [`MetropolisWorld`] / [`NaniteMetropolisRuntime`].
#[derive(Clone, Debug, Default)]
pub struct MetropolisRoadGraph {
    edges: Vec<MetropolisRoadEdge>,
    town_count: u16,
}

impl MetropolisRoadGraph {
    /// Builds a sanitized road graph from explicit edges.
    #[must_use]
    pub fn new(mut edges: Vec<MetropolisRoadEdge>) -> Self {
        let len_u32 = u32::try_from(edges.len()).unwrap_or(u32::MAX);
        let mut max_town = 0_u16;
        for (idx, edge) in edges.iter_mut().enumerate() {
            let self_id = idx as u32;
            edge.length_m = sanitize_positive(edge.length_m, DEFAULT_EDGE_LENGTH_M);
            edge.free_speed_mps = sanitize_positive(edge.free_speed_mps, DEFAULT_EDGE_SPEED_MPS);
            edge.capacity = edge.capacity.max(1);
            edge.neighbors.retain(|&n| n < len_u32 && n != self_id);
            edge.neighbors.sort_unstable();
            edge.neighbors.dedup();
            max_town = max_town.max(edge.town);
        }
        let town_count = if edges.is_empty() {
            0
        } else {
            max_town.saturating_add(1).max(1)
        };
        Self { edges, town_count }
    }

    /// Builds a deterministic bidirectional ring road of `edges` spans across `towns`.
    /// Returns an empty graph when `edges == 0`.
    #[must_use]
    pub fn ring(edges: usize, towns: u16) -> Self {
        if edges == 0 {
            return Self::default();
        }
        let t_count = towns.max(1);
        let built = (0..edges)
            .map(|i| {
                let prev = ((i + edges - 1) % edges) as u32;
                let next = ((i + 1) % edges) as u32;
                let neighbors = if edges == 1 {
                    Vec::new()
                } else if prev == next {
                    vec![next]
                } else {
                    vec![prev, next]
                };
                let tier = if i.is_multiple_of(4) {
                    RoadTier::ArterialBoulevard
                } else {
                    RoadTier::CollectorStreet
                };
                MetropolisRoadEdge {
                    length_m: DEFAULT_EDGE_LENGTH_M,
                    free_speed_mps: DEFAULT_EDGE_SPEED_MPS,
                    capacity: 24,
                    town: (i % usize::from(t_count)) as u16,
                    tier,
                    neighbors,
                }
            })
            .collect();
        Self {
            edges: built,
            town_count: t_count,
        }
    }

    /// Builds a connected rectangular arterial/collector city street grid of
    /// `cols × rows` blocks partitioned across `towns` districts.
    #[must_use]
    pub fn from_grid(cols: u32, rows: u32, block_span_m: f32, towns: u16) -> Self {
        if cols == 0 || rows == 0 {
            return Self::default();
        }
        let span = sanitize_positive(block_span_m, DEFAULT_EDGE_LENGTH_M).clamp(20.0, 2_000.0);
        let t_count = towns.max(1);
        let nx = cols.saturating_add(1);
        let total_blocks = (cols as usize).saturating_mul(rows as usize).max(1);
        let stride = 4_u32;
        let is_arterial =
            |idx: u32, max_idx: u32| idx == 0 || idx == max_idx || idx.is_multiple_of(stride);
        let district_for = |bx: u32, bz: u32| -> u16 {
            let block_idx = (bz as usize)
                .saturating_mul(cols as usize)
                .saturating_add(bx as usize);
            let scaled = block_idx.saturating_mul(usize::from(t_count)) / total_blocks;
            scaled.min(usize::from(t_count) - 1) as u16
        };

        let mut raw_segments: Vec<(u32, u32, RoadTier, u16)> = Vec::new();
        for iz in 0..=rows {
            let tier = if is_arterial(iz, rows) {
                RoadTier::ArterialBoulevard
            } else {
                RoadTier::CollectorStreet
            };
            let bz = iz.min(rows - 1);
            for ix in 0..cols {
                let u = iz.saturating_mul(nx).saturating_add(ix);
                let v = u.saturating_add(1);
                raw_segments.push((u, v, tier, district_for(ix, bz)));
            }
        }
        for ix in 0..=cols {
            let tier = if is_arterial(ix, cols) {
                RoadTier::ArterialBoulevard
            } else {
                RoadTier::CollectorStreet
            };
            let bx = ix.min(cols - 1);
            for iz in 0..rows {
                let u = iz.saturating_mul(nx).saturating_add(ix);
                let v = (iz.saturating_add(1)).saturating_mul(nx).saturating_add(ix);
                raw_segments.push((u, v, tier, district_for(bx, iz)));
            }
        }

        let mut incident: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (idx, &(u, v, _, _)) in raw_segments.iter().enumerate() {
            let eid = idx as u32;
            incident.entry(u).or_default().push(eid);
            if v != u {
                incident.entry(v).or_default().push(eid);
            }
        }

        let mut edges = Vec::with_capacity(raw_segments.len());
        let mut max_town = 0_u16;
        for (idx, &(u, v, tier, town)) in raw_segments.iter().enumerate() {
            let eid = idx as u32;
            max_town = max_town.max(town);
            let mut neighbors = Vec::new();
            if let Some(list) = incident.get(&u) {
                for &other in list {
                    if other != eid {
                        neighbors.push(other);
                    }
                }
            }
            if v != u
                && let Some(list) = incident.get(&v)
            {
                for &other in list {
                    if other != eid {
                        neighbors.push(other);
                    }
                }
            }
            neighbors.sort_unstable();
            neighbors.dedup();
            edges.push(MetropolisRoadEdge {
                length_m: span,
                free_speed_mps: tier_speed_mps(tier, false),
                capacity: segment_capacity(tier.lane_count(), span),
                town,
                tier,
                neighbors,
            });
        }

        Self {
            edges,
            town_count: max_town.saturating_add(1).max(1),
        }
    }

    /// Converts a generated [`MetropolisRoadNetwork`] directly into a [`RoadGraph`].
    #[must_use]
    pub fn from_metropolis_network(network: &MetropolisRoadNetwork) -> Self {
        let seg_count = network.segments.len();
        if seg_count == 0 {
            return Self::default();
        }

        let mut incident: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (idx, seg) in network.segments.iter().enumerate() {
            let eid = idx as u32;
            incident.entry(seg.start_node).or_default().push(eid);
            if seg.end_node != seg.start_node {
                incident.entry(seg.end_node).or_default().push(eid);
            }
        }

        let mut edges = Vec::with_capacity(seg_count);
        let mut max_town = 0_u16;
        for (idx, seg) in network.segments.iter().enumerate() {
            let eid = idx as u32;
            let length_m = sanitize_positive(seg.length_m, DEFAULT_EDGE_LENGTH_M);
            let free_speed_mps = tier_speed_mps(seg.tier, seg.is_ramp);
            let capacity = segment_capacity(seg.lane_count, length_m);
            let town = segment_town(network, seg.start, seg.end);
            max_town = max_town.max(town);

            let mut neighbors = Vec::new();
            if let Some(list) = incident.get(&seg.start_node) {
                for &other in list {
                    if other != eid {
                        neighbors.push(other);
                    }
                }
            }
            if seg.end_node != seg.start_node
                && let Some(list) = incident.get(&seg.end_node)
            {
                for &other in list {
                    if other != eid {
                        neighbors.push(other);
                    }
                }
            }
            neighbors.sort_unstable();
            neighbors.dedup();

            edges.push(MetropolisRoadEdge {
                length_m,
                free_speed_mps,
                capacity,
                town,
                tier: seg.tier,
                neighbors,
            });
        }

        Self {
            edges,
            town_count: max_town.saturating_add(1).max(1),
        }
    }

    /// Converts a generated [`MetropolisWorld`]'s road network into a [`RoadGraph`].
    #[must_use]
    pub fn from_metropolis_world(world: &MetropolisWorld) -> Self {
        Self::from_metropolis_network(&world.roads)
    }

    /// Converts the procedural metropolis inside a live [`NaniteMetropolisRuntime`]
    /// into a [`RoadGraph`].
    #[must_use]
    pub fn from_nanite_metropolis(runtime: &NaniteMetropolisRuntime) -> Self {
        Self::from_metropolis_world(runtime.world())
    }

    /// Number of towns/districts spanned by this road graph.
    #[must_use]
    pub const fn town_count(&self) -> u16 {
        self.town_count
    }

    /// Read-only slice of all road edges.
    #[must_use]
    pub fn edges(&self) -> &[MetropolisRoadEdge] {
        &self.edges
    }

    /// Returns the [`RoadTier`] of `edge`, if in bounds.
    #[must_use]
    pub fn edge_tier(&self, edge: u32) -> Option<RoadTier> {
        self.edges.get(edge as usize).map(|e| e.tier)
    }
}

impl RoadGraph for MetropolisRoadGraph {
    fn edge_count(&self) -> usize {
        self.edges.len()
    }

    fn edge_length_m(&self, edge: u32) -> f32 {
        self.edges
            .get(edge as usize)
            .map_or(DEFAULT_EDGE_LENGTH_M, |e| {
                sanitize_positive(e.length_m, DEFAULT_EDGE_LENGTH_M)
            })
    }

    fn edge_speed_mps(&self, edge: u32) -> f32 {
        self.edges
            .get(edge as usize)
            .map_or(DEFAULT_EDGE_SPEED_MPS, |e| {
                sanitize_positive(e.free_speed_mps, DEFAULT_EDGE_SPEED_MPS)
            })
    }

    fn edge_capacity(&self, edge: u32) -> u32 {
        self.edges.get(edge as usize).map_or(1, |e| e.capacity.max(1))
    }

    fn edge_town(&self, edge: u32) -> u16 {
        self.edges.get(edge as usize).map_or(0, |e| e.town)
    }

    fn edge_neighbors(&self, edge: u32) -> &[u32] {
        self.edges
            .get(edge as usize)
            .map_or(&[], |e| e.neighbors.as_slice())
    }
}

/// Compact per-step telemetry receipt emitted by [`SocietyRuntime::receipt`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SocietyRuntimeReceipt {
    pub day: u32,
    pub hour: u8,
    pub active_memes: usize,
    pub barge_in_count: usize,
    pub mean_congestion: f32,
    pub active_dispatches: usize,
    pub ledger_delta_cents: i128,
    pub ambient_db_spl: f32,
    pub crowd_murmur_rms: f32,
    pub sim_price_multiplier: f32,
    pub checksum: u64,
}

/// Structured summary returned by [`SocietyRuntime::sync_to_sim`] and
/// [`SocietyRuntime::sync_sim_components`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SocietySimSyncReport {
    pub town: u16,
    pub shortage_ratio: f32,
    pub mean_congestion: f32,
    pub media_tension: f32,
    pub price_multiplier: f32,
    pub price_multiplier_bps: u64,
    pub reputation_score: i32,
    pub reputation_tier: ReputationTier,
    pub faction_standing_score: i32,
    pub faction_standing: AffiliationStanding,
    pub updated_vendor_items: usize,
    pub world_env_synced: bool,
}

#[derive(Clone, Copy, Debug)]
struct TownMetrics {
    active_memes: usize,
    barge_in_count: usize,
    mean_congestion: f32,
    shortage_ratio: f32,
    media_tension: f32,
    civic_stress: f32,
    price_multiplier: f32,
    price_multiplier_bps: u64,
}

/// Unified `MPL-2.0` runtime bridge coupling `foreplay-eris::society`,
/// `foreplay-sim`, `foreplay-audio::CrowdMurmurBed`, and `MetropolisRoadGraph`.
#[derive(Clone, Debug)]
pub struct SocietyRuntime {
    graph: MetropolisRoadGraph,
    state: SocietyState,
    acoustic_ring: AcousticRing,
    crowd_murmur: CrowdMurmurBed,
    seed: u64,
    accum_s: f64,
    hour_elapsed_s: u32,
    last_crowd_murmur_rms: f32,
    last_sim_price_multiplier: f32,
}

impl SocietyRuntime {
    /// Creates a new runtime over a ring road of `edges` spans across `towns`.
    #[must_use]
    pub fn new(edges: usize, towns: u16, initial_ledger: SupplyLedger, seed: u64) -> Self {
        let graph = MetropolisRoadGraph::ring(edges, towns);
        Self::from_graph(graph, initial_ledger, seed)
    }

    /// Creates a new runtime over an explicit [`MetropolisRoadGraph`].
    #[must_use]
    pub fn from_graph(
        graph: MetropolisRoadGraph,
        initial_ledger: SupplyLedger,
        seed: u64,
    ) -> Self {
        let state = SocietyState::new(&graph, initial_ledger);
        Self {
            graph,
            state,
            acoustic_ring: AcousticRing::new(),
            crowd_murmur: CrowdMurmurBed::new(SOCIETY_AUDIO_SAMPLE_RATE_HZ),
            seed,
            accum_s: 0.0,
            hour_elapsed_s: 0,
            last_crowd_murmur_rms: 0.0,
            last_sim_price_multiplier: 1.0,
        }
    }

    /// Creates a new runtime directly over a procedural [`MetropolisWorld`].
    #[must_use]
    pub fn from_metropolis_world(
        world: &MetropolisWorld,
        initial_ledger: SupplyLedger,
        seed: u64,
    ) -> Self {
        Self::from_graph(
            MetropolisRoadGraph::from_metropolis_world(world),
            initial_ledger,
            seed,
        )
    }

    /// Creates a new runtime directly over a live [`NaniteMetropolisRuntime`].
    #[must_use]
    pub fn from_nanite_metropolis(
        runtime: &NaniteMetropolisRuntime,
        initial_ledger: SupplyLedger,
        seed: u64,
    ) -> Self {
        Self::from_graph(
            MetropolisRoadGraph::from_nanite_metropolis(runtime),
            initial_ledger,
            seed,
        )
    }

    /// Configures the audio sample rate (Hz) of the owned [`CrowdMurmurBed`].
    #[must_use]
    pub fn with_sample_rate(mut self, sample_rate_hz: f32) -> Self {
        self.crowd_murmur = CrowdMurmurBed::new(sample_rate_hz);
        self
    }

    /// Deterministically seeds `count` resident commuters across the road graph
    /// using this runtime's seed. Returns the number of added drivers.
    pub fn seed_commuters(&mut self, count: usize) -> usize {
        let edge_count = self.graph.edge_count();
        if edge_count == 0 || count == 0 {
            return 0;
        }
        let base = self.state.traffic.drivers.len();
        let mut added = 0usize;
        for i in 0..count {
            let seq = base.saturating_add(i);
            let mut h = self
                .seed
                .wrapping_add((seq as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            h ^= h >> 30;
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 27;
            let resident = u32::try_from(seq)
                .unwrap_or(u32::MAX)
                .saturating_add(1);
            let edge = (h as usize % edge_count) as u32;
            let origin = ((h >> 16) as u32) % 64;
            let dest = ((h >> 24) as u32) % 64;
            let tired = ((h >> 32) & 0xFF) as f32 / 510.0;
            let late = ((h >> 40) & 7) == 0;
            let driver =
                DriverState::from_resident(resident, edge, origin, dest, 0.0, tired, late, false);
            if self.state.traffic.add_driver(driver) {
                added += 1;
            }
        }
        added
    }

    /// Processes a physical [`HostIncident`] through traffic, zero-sum ledger, town media,
    /// and stages any newly emitted unseen acoustic broadcast packet into the owned
    /// zero-alloc [`AcousticRing`].
    ///
    /// Returns `None` if the target road edge is out of bounds.
    pub fn report_incident(&mut self, incident: HostIncident) -> Option<(u32, Option<u32>)> {
        self.report_incident_with_bridge(incident, None)
    }

    /// Same as [`Self::report_incident`] with an optional host [`BodyBridge`] receiver.
    pub fn report_incident_with_bridge(
        &mut self,
        incident: HostIncident,
        bridge: Option<&mut dyn BodyBridge>,
    ) -> Option<(u32, Option<u32>)> {
        let (inc_id, meme_id) = self.state.report_incident(&self.graph, incident, bridge)?;
        if let Some(id) = meme_id {
            let town = match incident {
                HostIncident::SupplyShortage { town, .. } => town,
                HostIncident::Crash { edge, .. }
                | HostIncident::RoadBlock { edge, .. }
                | HostIncident::Fire { edge, .. } => self.graph.edge_town(edge),
            };
            if !self.acoustic_ring.was_seen(id)
                && !self
                    .acoustic_ring
                    .as_slice()
                    .iter()
                    .any(|pkt| pkt.meme_id == id)
                && let Some(meme) = self
                    .state
                    .media
                    .active_in(town)
                    .iter()
                    .find(|m| m.id == id)
            {
                let _ = self
                    .acoustic_ring
                    .push_prioritized(AcousticBroadcast::from_meme(meme));
            }
        }
        Some((inc_id, meme_id))
    }

    /// Advances simulated time by `dt_s` seconds using a clean `f64` accumulator
    /// capped at [`MAX_SOCIETY_STEP_SECONDS`] (`86_400.0 * 31.0`).
    ///
    /// Executes whole-second traffic / dispatch updates via `MacroTraffic::step_edges`,
    /// decays town media via `TownMedia::decay_hour` on every exact hour rollover,
    /// and advances `(hour, day)` deterministically. Ignores non-finite or `<= 0.0` inputs.
    pub fn step(&mut self, dt_s: f32) {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return;
        }
        let clamped_dt = f64::from(dt_s).min(MAX_SOCIETY_STEP_SECONDS);
        self.accum_s = (self.accum_s + clamped_dt).min(MAX_SOCIETY_STEP_SECONDS);
        let whole_secs = self.accum_s.floor() as u32;
        if whole_secs == 0 {
            return;
        }
        self.accum_s -= f64::from(whole_secs);
        if !self.accum_s.is_finite() || self.accum_s < 0.0 {
            self.accum_s = 0.0;
        }

        let mut remaining = whole_secs;
        while remaining > 0 {
            let until_hour = SECONDS_PER_HOUR.saturating_sub(self.hour_elapsed_s).max(1);
            let chunk = remaining.min(until_hour);
            self.state
                .traffic
                .step_edges(&self.graph, self.state.hour, chunk, &mut self.state.ledger);
            self.hour_elapsed_s = self.hour_elapsed_s.saturating_add(chunk);
            remaining -= chunk;

            if self.hour_elapsed_s >= SECONDS_PER_HOUR {
                self.hour_elapsed_s = 0;
                self.state.media.decay_hour();
                self.state.hour = (self.state.hour + 1) % 24;
                if self.state.hour == 0 {
                    self.state.day = self.state.day.wrapping_add(1);
                }
            }
        }
    }

    /// Projects unseen active memes for `town` into the owned zero-alloc [`AcousticRing`],
    /// returning the number of queued packets.
    pub fn collect_acoustics(&mut self, town: u16) -> usize {
        self.state.collect_acoustics(town, &mut self.acoustic_ring)
    }

    /// Drains up to `max_packets` highest-priority packets from the owned [`AcousticRing`],
    /// marking each aired meme ID as seen in its inline dedup history.
    pub fn drain_acoustics(
        &mut self,
        max_packets: usize,
        f: impl FnMut(&AcousticBroadcast),
    ) -> usize {
        self.acoustic_ring.drain_up_to(max_packets, f)
    }

    /// Computes the closed-loop [`CrowdAcousticProfile`] for `town`.
    #[must_use]
    pub fn acoustic_profile(
        &self,
        town: u16,
        population: u32,
        distance_m: f32,
    ) -> CrowdAcousticProfile {
        self.state
            .town_acoustic_profile(&self.graph, town, population, distance_m)
    }

    /// Converts `town`'s live [`CrowdAcousticProfile`] into a strictly finite,
    /// non-negative-zero [`CrowdMoodHistogram`].
    #[must_use]
    pub fn crowd_histogram(
        &self,
        town: u16,
        population: u32,
        distance_m: f32,
    ) -> CrowdMoodHistogram {
        profile_to_crowd_histogram(self.acoustic_profile(town, population, distance_m))
    }

    /// Feeds `town`'s live [`CrowdMoodHistogram`] into the owned [`CrowdMurmurBed`],
    /// renders stereo audio frames into `out_frames`, and returns the finite stereo RMS.
    pub fn render_crowd_murmur(
        &mut self,
        town: u16,
        population: u32,
        distance_m: f32,
        out_frames: &mut [[f32; 2]],
    ) -> f32 {
        let hist = self.crowd_histogram(town, population, distance_m);
        self.crowd_murmur.set_histogram(hist);
        if out_frames.is_empty() {
            self.last_crowd_murmur_rms = 0.0;
            return 0.0;
        }
        out_frames.fill([0.0, 0.0]);
        self.crowd_murmur.render_stereo(out_frames);

        let mut sum_sq = 0.0_f64;
        for frame in out_frames.iter_mut() {
            if !frame[0].is_finite() {
                frame[0] = 0.0;
            }
            if !frame[1].is_finite() {
                frame[1] = 0.0;
            }
            sum_sq += f64::from(frame[0]) * f64::from(frame[0])
                + f64::from(frame[1]) * f64::from(frame[1]);
        }
        let rms = (sum_sq / ((out_frames.len() as f64) * 2.0)).sqrt() as f32;
        let clean_rms = if rms.is_finite() && rms > 0.0 {
            rms
        } else {
            0.0
        };
        self.last_crowd_murmur_rms = clean_rms;
        clean_rms
    }

    /// Pushes `town`'s live [`CrowdMoodHistogram`] into an [`IslandSoundscape`]'s
    /// unified crowd murmur bed.
    pub fn sync_island_soundscape(
        &self,
        soundscape: &mut IslandSoundscape,
        town: u16,
        population: u32,
        distance_m: f32,
    ) -> CrowdMoodHistogram {
        let hist = self.crowd_histogram(town, population, distance_m);
        soundscape.set_crowd_murmur(hist);
        hist
    }

    /// Synchronizes `town`'s live shortage, road congestion, media tension, and clock
    /// into a live [`SimWorld`] (updating `SocietyWorldEnv`, `ReputationLedger`,
    /// `FactionMatrix`, `SimEventQueue<ReputationTierChanged>`, and either the passed
    /// `vendor_catalog` or a `VendorCatalog` resource on `sim_world`).
    ///
    /// Idempotent across repeated calls on identical society state (no price compounding
    /// or runaway reputation drift).
    pub fn sync_to_sim(
        &mut self,
        town: u16,
        civic_actor: StableSimId,
        town_faction: FactionId,
        civic_faction: FactionId,
        sim_world: &mut SimWorld,
        vendor_catalog: Option<&mut VendorCatalog>,
    ) -> SocietySimSyncReport {
        let m = self.town_metrics(town);
        self.last_sim_price_multiplier = m.price_multiplier;

        let sim_tick = sim_world.clock().tick;
        let target_rep = -((m.civic_stress * 450.0).round() as i32);
        let target_faction_score = -((m.civic_stress * 70.0).round() as i32).clamp(0, 100);

        let mut world_env_synced = false;
        if let Some(mut env) = sim_world
            .world_mut()
            .get_resource_mut::<SocietyWorldEnv>()
        {
            self.apply_world_env(&mut env, m);
            world_env_synced = true;
        }

        let mut tier_changed = None;
        let mut rep_score = target_rep;
        let mut rep_tier = ReputationTier::from_score(target_rep);
        if let Some(mut ledger) = sim_world
            .world_mut()
            .get_resource_mut::<ReputationLedger>()
        {
            tier_changed = ledger.set_reputation(civic_actor, town_faction, target_rep, sim_tick);
            rep_score = ledger.score(civic_actor, town_faction);
            rep_tier = ledger.tier(civic_actor, town_faction);
        }
        if let Some(ev) = tier_changed
            && let Some(mut queue) = sim_world
                .world_mut()
                .get_resource_mut::<SimEventQueue<ReputationTierChanged>>()
        {
            queue.push(ev);
        }

        let mut faction_standing_score = if civic_faction == town_faction {
            100
        } else {
            target_faction_score
        };
        let mut faction_standing = if civic_faction == town_faction {
            AffiliationStanding::Allied
        } else if target_faction_score <= -25 {
            AffiliationStanding::Hostile
        } else {
            AffiliationStanding::Neutral
        };
        if let Some(mut factions) = sim_world.world_mut().get_resource_mut::<FactionMatrix>() {
            if civic_faction != town_faction {
                factions.set_score_symmetric(civic_faction, town_faction, target_faction_score);
            }
            faction_standing_score = factions.score(civic_faction, town_faction);
            faction_standing = factions.standing(civic_faction, town_faction);
        }

        let updated_vendor_items = if let Some(catalog) = vendor_catalog {
            sync_vendor_catalog(catalog, town_faction, m.price_multiplier_bps)
        } else if let Some(mut catalog) =
            sim_world.world_mut().get_resource_mut::<VendorCatalog>()
        {
            sync_vendor_catalog(&mut catalog, town_faction, m.price_multiplier_bps)
        } else {
            0
        };

        SocietySimSyncReport {
            town,
            shortage_ratio: m.shortage_ratio,
            mean_congestion: m.mean_congestion,
            media_tension: m.media_tension,
            price_multiplier: m.price_multiplier,
            price_multiplier_bps: m.price_multiplier_bps,
            reputation_score: rep_score,
            reputation_tier: rep_tier,
            faction_standing_score,
            faction_standing,
            updated_vendor_items,
            world_env_synced,
        }
    }

    /// Synchronizes `town`'s live society pressure directly into standalone `foreplay-sim`
    /// structs without requiring a full [`SimWorld`].
    #[allow(clippy::too_many_arguments)]
    pub fn sync_sim_components(
        &mut self,
        town: u16,
        civic_actor: StableSimId,
        town_faction: FactionId,
        civic_faction: FactionId,
        sim_tick: u64,
        reputation: Option<&mut ReputationLedger>,
        factions: Option<&mut FactionMatrix>,
        vendor_catalog: Option<&mut VendorCatalog>,
        world_env: Option<&mut SocietyWorldEnv>,
    ) -> SocietySimSyncReport {
        let m = self.town_metrics(town);
        self.last_sim_price_multiplier = m.price_multiplier;

        let target_rep = -((m.civic_stress * 450.0).round() as i32);
        let target_faction_score = -((m.civic_stress * 70.0).round() as i32).clamp(0, 100);

        let world_env_synced = if let Some(env) = world_env {
            self.apply_world_env(env, m);
            true
        } else {
            false
        };

        let (rep_score, rep_tier) = if let Some(ledger) = reputation {
            let _ = ledger.set_reputation(civic_actor, town_faction, target_rep, sim_tick);
            (
                ledger.score(civic_actor, town_faction),
                ledger.tier(civic_actor, town_faction),
            )
        } else {
            (target_rep, ReputationTier::from_score(target_rep))
        };

        let (faction_standing_score, faction_standing) = if let Some(matrix) = factions {
            if civic_faction != town_faction {
                matrix.set_score_symmetric(civic_faction, town_faction, target_faction_score);
            }
            (
                matrix.score(civic_faction, town_faction),
                matrix.standing(civic_faction, town_faction),
            )
        } else if civic_faction == town_faction {
            (100, AffiliationStanding::Allied)
        } else if target_faction_score <= -25 {
            (target_faction_score, AffiliationStanding::Hostile)
        } else {
            (target_faction_score, AffiliationStanding::Neutral)
        };

        let updated_vendor_items = vendor_catalog
            .map_or(0, |cat| sync_vendor_catalog(cat, town_faction, m.price_multiplier_bps));

        SocietySimSyncReport {
            town,
            shortage_ratio: m.shortage_ratio,
            mean_congestion: m.mean_congestion,
            media_tension: m.media_tension,
            price_multiplier: m.price_multiplier,
            price_multiplier_bps: m.price_multiplier_bps,
            reputation_score: rep_score,
            reputation_tier: rep_tier,
            faction_standing_score,
            faction_standing,
            updated_vendor_items,
            world_env_synced,
        }
    }

    /// Emits a compact deterministic [`SocietyRuntimeReceipt`] for `town`.
    #[must_use]
    pub fn receipt(&self, town: u16, population: u32, distance_m: f32) -> SocietyRuntimeReceipt {
        let m = self.town_metrics(town);
        let profile = self.acoustic_profile(town, population, distance_m);
        let ambient_db_spl = if profile.ambient_db_spl.is_finite() {
            profile.ambient_db_spl
        } else {
            DEFAULT_AMBIENT_DB
        };
        SocietyRuntimeReceipt {
            day: self.state.day,
            hour: self.state.hour,
            active_memes: m.active_memes,
            barge_in_count: m.barge_in_count,
            mean_congestion: m.mean_congestion,
            active_dispatches: self.state.traffic.dispatches.len(),
            ledger_delta_cents: self.state.ledger.delta_cents(),
            ambient_db_spl,
            crowd_murmur_rms: self.last_crowd_murmur_rms,
            sim_price_multiplier: m.price_multiplier,
            checksum: self.state.state_checksum(),
        }
    }

    /// Borrow the underlying [`MetropolisRoadGraph`].
    #[must_use]
    pub const fn graph(&self) -> &MetropolisRoadGraph {
        &self.graph
    }

    /// Borrow the underlying [`SocietyState`].
    #[must_use]
    pub const fn state(&self) -> &SocietyState {
        &self.state
    }

    /// Mutably borrow the underlying [`SocietyState`].
    pub fn state_mut(&mut self) -> &mut SocietyState {
        &mut self.state
    }

    /// Borrow the owned zero-alloc [`AcousticRing`].
    #[must_use]
    pub const fn acoustic_ring(&self) -> &AcousticRing {
        &self.acoustic_ring
    }

    /// Mutably borrow the owned zero-alloc [`AcousticRing`].
    pub fn acoustic_ring_mut(&mut self) -> &mut AcousticRing {
        &mut self.acoustic_ring
    }

    /// Borrow the owned [`CrowdMurmurBed`].
    #[must_use]
    pub const fn crowd_murmur(&self) -> &CrowdMurmurBed {
        &self.crowd_murmur
    }

    /// Mutably borrow the owned [`CrowdMurmurBed`].
    pub fn crowd_murmur_mut(&mut self) -> &mut CrowdMurmurBed {
        &mut self.crowd_murmur
    }

    /// Deterministic seed associated with this runtime.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Most recent price multiplier pushed via [`Self::sync_to_sim`] or [`Self::sync_sim_components`].
    #[must_use]
    pub const fn last_sim_price_multiplier(&self) -> f32 {
        self.last_sim_price_multiplier
    }

    fn apply_world_env(&self, env: &mut SocietyWorldEnv, m: TownMetrics) {
        let hour_frac = (f64::from(self.hour_elapsed_s) + self.accum_s) / f64::from(SECONDS_PER_HOUR);
        let hour_of_day = (f64::from(self.state.hour) + hour_frac).clamp(0.0, 23.999) as f32;
        env.hour_of_day = if hour_of_day.is_finite() {
            hour_of_day
        } else {
            f32::from(self.state.hour)
        };
        env.day = self.state.day.saturating_add(1);
        env.weather_shelter_required = m.barge_in_count >= 2 && m.civic_stress >= 0.65;
    }

    fn town_metrics(&self, town: u16) -> TownMetrics {
        let mut cong_sum = 0.0_f64;
        let mut edge_cnt = 0usize;
        for (i, e) in self.state.traffic.edges.iter().enumerate() {
            if self.graph.edge_town(i as u32) == town {
                cong_sum += f64::from(clean_unit(e.congestion));
                edge_cnt += 1;
            }
        }
        let mean_congestion = if edge_cnt > 0 {
            clean_unit((cong_sum / edge_cnt as f64) as f32)
        } else {
            0.0
        };

        let memes = self.state.media.active_in(town);
        let active_memes = memes.len();
        let barge_in_count = memes
            .iter()
            .filter(|m| m.kind.is_interrupt() && m.sentiment.is_finite() && m.sentiment >= 0.0)
            .count();

        let shortage_ratio = if edge_cnt == 0 && active_memes == 0 {
            0.0
        } else {
            let delayed = self.state.ledger.delayed_units;
            let total_stock = self
                .state
                .ledger
                .depot_stock_units
                .saturating_add(delayed);
            if total_stock > 0 {
                clean_unit(delayed as f32 / total_stock as f32)
            } else {
                0.0
            }
        };

        let dual: DualCultureField = self.state.town_dual_culture(town);
        let pos_interrupt = clean_unit(dual.channels[0]);
        let backlash = if dual.channels[4].is_finite() && dual.channels[4] < 0.0 {
            (-dual.channels[4]).min(1.0)
        } else {
            0.0
        };
        let barge_pressure = clean_unit(barge_in_count as f32 / 4.0);
        let media_tension = clean_unit(
            0.40 * pos_interrupt
                + 0.30 * backlash
                + 0.30 * barge_pressure.max(dual.interrupt_ratio() * 0.5),
        );

        let civic_stress =
            clean_unit(0.45 * shortage_ratio + 0.30 * mean_congestion + 0.25 * media_tension);
        let price_multiplier =
            (1.0 + 0.50 * shortage_ratio + 0.25 * mean_congestion + 0.15 * media_tension)
                .clamp(1.0, 2.0);
        let price_multiplier_bps =
            (f64::from(price_multiplier) * BASIS_POINTS_DENOM as f64).round() as u64;

        TownMetrics {
            active_memes,
            barge_in_count,
            mean_congestion,
            shortage_ratio,
            media_tension,
            civic_stress,
            price_multiplier,
            price_multiplier_bps,
        }
    }
}

fn sync_vendor_catalog(
    catalog: &mut VendorCatalog,
    town_faction: FactionId,
    price_multiplier_bps: u64,
) -> usize {
    let mut updated = 0usize;
    for vendor in catalog.vendors.values_mut() {
        if let Some(vf) = vendor.faction
            && vf != town_faction
        {
            continue;
        }
        for (&item_id, entry) in &mut vendor.stock {
            let base_price = *catalog
                .base_prices
                .entry(item_id)
                .or_insert(entry.unit_buy_price);
            entry.unit_buy_price = if base_price == 0 {
                0
            } else {
                base_price
                    .saturating_mul(price_multiplier_bps)
                    .div_ceil(BASIS_POINTS_DENOM)
                    .max(1)
            };
            updated += 1;
        }
    }
    updated
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use foreplay_audio::CROWD_MURMUR_MAX_GAIN;
    use foreplay_core::city_sample_benchmark::MetropolisConfig;
    use foreplay_sim::social_economy::{
        ResaleRounding, VendorId, VendorInventory, VendorStockEntry, Wallet, execute_buy,
    };
    use foreplay_sim::{ItemId, SimConfig, SimInventory, SimItemCatalog, SimItemDef};

    use super::*;

    fn assert_clean_non_neg_zero(v: f32, label: &str) {
        assert!(v.is_finite(), "{label} must be finite, got {v}");
        assert!(v >= 0.0, "{label} must be >= 0.0, got {v}");
        assert!(!v.is_sign_negative(), "{label} must not be -0.0, got {v:?}");
    }

    #[test]
    fn closed_loop_society_runtime_audio_sim_and_recovery() {
        let ledger = SupplyLedger::new(100_000, 50_000, 50_000, 100);
        let mut rt = SocietyRuntime::new(16, 4, ledger, 0x50C1_E771);

        let mut sim_world = SimWorld::with_advanced_systems(SimConfig::default());
        let civic_actor = sim_world.alloc_stable_id();
        let town_faction = FactionId(10);
        let civic_faction = FactionId(1);

        let mut item_catalog = SimItemCatalog::new();
        item_catalog.register(SimItemDef {
            id: ItemId(1),
            max_stack: 20,
            weight: 1.0,
            equip_slot: None,
        });
        item_catalog.register(SimItemDef {
            id: ItemId(2),
            max_stack: 20,
            weight: 2.0,
            equip_slot: None,
        });

        let mut vendor = VendorInventory::new(VendorId(1), 10_000, 5_000, ResaleRounding::HalfUp);
        vendor.faction = Some(town_faction);
        vendor.add_stock_entry(VendorStockEntry {
            item: ItemId(1),
            unit_buy_price: 100,
            quantity: 20,
            max_stock: 20,
            restock_amount: 5,
            restock_interval_ticks: 120,
            ticks_until_restock: 0,
        });
        vendor.add_stock_entry(VendorStockEntry {
            item: ItemId(2),
            unit_buy_price: 250,
            quantity: 10,
            max_stock: 10,
            restock_amount: 2,
            restock_interval_ticks: 120,
            ticks_until_restock: 0,
        });
        let mut vendor_catalog = VendorCatalog::new();
        vendor_catalog.set_base_price(ItemId(1), 100);
        vendor_catalog.set_base_price(ItemId(2), 250);
        vendor_catalog.register_vendor(vendor);

        // 1. Calm baseline before any incidents.
        let base_receipt = rt.receipt(0, 600, 25.0);
        assert_eq!(base_receipt.active_memes, 0);
        assert_eq!(base_receipt.barge_in_count, 0);
        assert_eq!(base_receipt.active_dispatches, 0);
        assert_eq!(base_receipt.ledger_delta_cents, 0);
        assert_eq!(base_receipt.sim_price_multiplier, 1.0);

        let base_sync = rt.sync_to_sim(
            0,
            civic_actor,
            town_faction,
            civic_faction,
            &mut sim_world,
            Some(&mut vendor_catalog),
        );
        assert_eq!(base_sync.price_multiplier, 1.0);
        assert_eq!(base_sync.reputation_tier, ReputationTier::Neutral);
        assert_eq!(base_sync.updated_vendor_items, 2);
        assert!(base_sync.world_env_synced);
        assert_eq!(
            vendor_catalog.vendors[&VendorId(1)].stock[&ItemId(1)].unit_buy_price,
            100
        );

        // 2. Seed commuters and inject physical Crash + SupplyShortage in town 0.
        assert_eq!(rt.seed_commuters(12), 12);

        let crash = rt.report_incident(HostIncident::Crash {
            edge: 0,
            driver: 1,
            severity_u8: 5,
        });
        assert!(matches!(crash, Some((_, Some(_)))));

        let shortage = rt.report_incident(HostIncident::SupplyShortage {
            town: 0,
            depot_edge: 4,
            deficit_units: 40,
        });
        assert!(matches!(shortage, Some((_, Some(_)))));

        assert!(
            rt.acoustic_ring().len() >= 2,
            "expected >= 2 staged acoustic packets, got {}",
            rt.acoustic_ring().len()
        );
        assert!(rt.acoustic_ring().has_barge_in());
        for pkt in rt.acoustic_ring().as_slice() {
            assert!(!pkt.headline().is_empty());
            for &viseme in &pkt.viseme_hints {
                assert!(viseme <= 14, "viseme hint {viseme} out of 0..=14 range");
            }
        }

        // 3. Step 60s: audio murmur bed renders finite RMS > 0 and soundscape syncs cleanly.
        rt.step(60.0);

        let hist = rt.crowd_histogram(0, 600, 25.0);
        assert_eq!(hist.total_people, 600);
        assert_clean_non_neg_zero(hist.happy, "hist.happy");
        assert_clean_non_neg_zero(hist.angry, "hist.angry");
        assert_clean_non_neg_zero(hist.panic, "hist.panic");
        assert_clean_non_neg_zero(hist.mourn, "hist.mourn");
        assert_clean_non_neg_zero(hist.density, "hist.density");
        assert_clean_non_neg_zero(hist.distance_m, "hist.distance_m");
        assert!(hist.panic > 0.0, "expected panic > 0 during civic crisis");
        assert!(hist.angry > 0.0, "expected angry > 0 under road congestion");
        assert!(hist.density > 0.0, "expected density > 0 for 600 people");

        let mut soundscape = IslandSoundscape::new(SOCIETY_AUDIO_SAMPLE_RATE_HZ);
        let synced_hist = rt.sync_island_soundscape(&mut soundscape, 0, 600, 25.0);
        assert_eq!(synced_hist, hist);

        let mut stereo_frames = vec![[0.0_f32; 2]; 512];
        let rms = rt.render_crowd_murmur(0, 600, 25.0, &mut stereo_frames);
        assert!(
            rms.is_finite() && rms > 0.0,
            "expected finite RMS > 0, got {rms}"
        );
        for frame in &stereo_frames {
            assert!(frame[0].is_finite() && frame[1].is_finite());
            assert!(frame[0].abs() <= CROWD_MURMUR_MAX_GAIN + 1e-6);
            assert!(frame[1].abs() <= CROWD_MURMUR_MAX_GAIN + 1e-6);
        }

        let crisis_receipt = rt.receipt(0, 600, 25.0);
        assert_eq!(crisis_receipt.ledger_delta_cents, 0);
        assert!(crisis_receipt.active_memes >= 2);
        assert!(crisis_receipt.barge_in_count >= 2);
        assert!(crisis_receipt.mean_congestion > 0.0);
        assert!(crisis_receipt.active_dispatches >= 4);
        assert!(crisis_receipt.ambient_db_spl.is_finite());
        assert_eq!(crisis_receipt.crowd_murmur_rms, rms);
        assert!(crisis_receipt.sim_price_multiplier > 1.0);

        // 4. Push live crisis into SimWorld and verify strict idempotency on repeat sync.
        let crisis_sync = rt.sync_to_sim(
            0,
            civic_actor,
            town_faction,
            civic_faction,
            &mut sim_world,
            Some(&mut vendor_catalog),
        );
        assert!(crisis_sync.price_multiplier > 1.0);
        assert_eq!(crisis_sync.updated_vendor_items, 2);
        assert!(crisis_sync.world_env_synced);
        assert!(crisis_sync.reputation_score < 0);
        assert_ne!(crisis_sync.reputation_tier, ReputationTier::Neutral);
        assert!(crisis_sync.faction_standing_score < 0);

        let crisis_price_1 = vendor_catalog.vendors[&VendorId(1)].stock[&ItemId(1)].unit_buy_price;
        let crisis_price_2 = vendor_catalog.vendors[&VendorId(1)].stock[&ItemId(2)].unit_buy_price;
        assert!(crisis_price_1 > 100);
        assert!(crisis_price_2 > 250);

        let repeat_sync = rt.sync_to_sim(
            0,
            civic_actor,
            town_faction,
            civic_faction,
            &mut sim_world,
            Some(&mut vendor_catalog),
        );
        assert_eq!(repeat_sync, crisis_sync);
        assert_eq!(
            vendor_catalog.vendors[&VendorId(1)].stock[&ItemId(1)].unit_buy_price,
            crisis_price_1
        );

        {
            let rep = sim_world.world().resource::<ReputationLedger>();
            assert_eq!(
                rep.score(civic_actor, town_faction),
                crisis_sync.reputation_score
            );
            assert!(rep.vendor_price_multiplier_bps(civic_actor, town_faction) > 10_000);

            let factions = sim_world.world().resource::<FactionMatrix>();
            assert_eq!(
                factions.score(civic_faction, town_faction),
                crisis_sync.faction_standing_score
            );

            let env = sim_world.world().resource::<SocietyWorldEnv>();
            assert_eq!(env.day, 1);
            assert!(env.hour_of_day > 8.0);

            let tier_events = sim_world
                .world()
                .resource::<SimEventQueue<ReputationTierChanged>>();
            assert!(!tier_events.is_empty());
        }

        let mut wallet = Wallet::new(1_000);
        let mut buyer_inv = SimInventory::new(8, 50.0);
        let trade = execute_buy(
            vendor_catalog
                .vendors
                .get_mut(&VendorId(1))
                .expect("vendor registered"),
            &mut wallet,
            &mut buyer_inv,
            &item_catalog,
            ItemId(1),
            2,
        )
        .expect("crisis buy should succeed");
        assert_eq!(trade.unit_price, crisis_price_1);
        assert_eq!(trade.total_price, crisis_price_1 * 2);

        // 5. Draining urgent barge-in acoustics marks memes seen against duplicate collection.
        let mut aired = 0usize;
        let drained = rt.drain_acoustics(8, |pkt| {
            assert!(pkt.barge_in);
            aired += 1;
        });
        assert!(drained >= 2);
        assert_eq!(aired, drained);
        assert_eq!(rt.collect_acoustics(0), 0);

        // 6. Step past dispatch ETAs: congestion clears, depot stock restores, prices ease.
        rt.step(2_400.0);
        let recovered_receipt = rt.receipt(0, 600, 25.0);
        assert_eq!(recovered_receipt.ledger_delta_cents, 0);
        assert_eq!(recovered_receipt.active_dispatches, 0);
        assert_eq!(rt.state().ledger.delayed_units, 0);
        assert_eq!(rt.state().ledger.depot_stock_units, 100);
        assert!(recovered_receipt.mean_congestion < crisis_receipt.mean_congestion);

        let recovered_sync = rt.sync_to_sim(
            0,
            civic_actor,
            town_faction,
            civic_faction,
            &mut sim_world,
            Some(&mut vendor_catalog),
        );
        assert!(recovered_sync.price_multiplier < crisis_sync.price_multiplier);
        let recovered_price_1 =
            vendor_catalog.vendors[&VendorId(1)].stock[&ItemId(1)].unit_buy_price;
        assert!(recovered_price_1 < crisis_price_1);

        // Also cover VendorCatalog-as-SimWorld-resource and standalone sync_sim_components.
        sim_world.world_mut().insert_resource(vendor_catalog.clone());
        let resource_sync = rt.sync_to_sim(
            0,
            civic_actor,
            town_faction,
            civic_faction,
            &mut sim_world,
            None,
        );
        assert_eq!(resource_sync.updated_vendor_items, 2);

        let mut standalone_rep = ReputationLedger::new();
        let mut standalone_factions = FactionMatrix::new();
        let mut standalone_env = SocietyWorldEnv::default();
        let comp_sync = rt.sync_sim_components(
            0,
            civic_actor,
            town_faction,
            civic_faction,
            42,
            Some(&mut standalone_rep),
            Some(&mut standalone_factions),
            Some(&mut vendor_catalog),
            Some(&mut standalone_env),
        );
        assert!(comp_sync.world_env_synced);
        assert_eq!(comp_sync.updated_vendor_items, 2);
        assert_eq!(standalone_env.day, 1);

        // 7. Full-day rollover advances day counter while conserving zero-sum ledger.
        rt.step(86_400.0);
        let next_day_receipt = rt.receipt(0, 600, 25.0);
        assert_eq!(next_day_receipt.day, 1);
        assert_eq!(next_day_receipt.ledger_delta_cents, 0);
    }

    #[test]
    fn metropolis_road_graph_from_grid_and_metropolis_world() {
        // Rectangular arterial/collector city street grid.
        let grid = MetropolisRoadGraph::from_grid(4, 4, 120.0, 4);
        assert_eq!(grid.edge_count(), 40);
        assert_eq!(grid.town_count(), 4);
        for edge in 0..(grid.edge_count() as u32) {
            assert_eq!(grid.edge_length_m(edge), 120.0);
            let spd = grid.edge_speed_mps(edge);
            assert!(spd.is_finite() && spd > 0.0);
            assert!(grid.edge_capacity(edge) >= 1);
            assert!(grid.edge_town(edge) < 4);
            assert!(grid.edge_tier(edge).is_some());
            let neighbors = grid.edge_neighbors(edge);
            assert!(!neighbors.is_empty());
            assert!(neighbors.windows(2).all(|w| w[0] < w[1]));
            for &n in neighbors {
                assert!(n != edge && (n as usize) < grid.edge_count());
            }
        }
        assert_eq!(MetropolisRoadGraph::from_grid(0, 4, 120.0, 2).edge_count(), 0);
        assert_eq!(MetropolisRoadGraph::from_grid(4, 0, 120.0, 2).edge_count(), 0);

        // Procedural 1 km x 1 km MetropolisWorld road network bridge.
        let metro_world = MetropolisWorld::generate(MetropolisConfig::district_1km(0xCAFE_BEEF));
        let metro_graph = MetropolisRoadGraph::from_metropolis_world(&metro_world);
        assert_eq!(metro_graph.edge_count(), metro_world.roads.segments.len());
        assert!(metro_graph.edge_count() > 0);
        assert!(metro_graph.town_count() >= 1);

        let mut edges_with_neighbors = 0usize;
        for edge in 0..(metro_graph.edge_count() as u32) {
            let len = metro_graph.edge_length_m(edge);
            let spd = metro_graph.edge_speed_mps(edge);
            assert!(len.is_finite() && len > 0.0);
            assert!(spd.is_finite() && spd > 0.0);
            assert!(metro_graph.edge_capacity(edge) >= 1);
            let neighbors = metro_graph.edge_neighbors(edge);
            assert!(neighbors.windows(2).all(|w| w[0] < w[1]));
            for &n in neighbors {
                assert!(n != edge && (n as usize) < metro_graph.edge_count());
            }
            if !neighbors.is_empty() {
                edges_with_neighbors += 1;
            }
        }
        assert!(edges_with_neighbors > 0);

        let ledger = SupplyLedger::new(250_000, 120_000, 80_000, 500);
        let mut from_graph_rt = SocietyRuntime::from_graph(metro_graph, ledger, 77);
        let mut from_world_rt = SocietyRuntime::from_metropolis_world(&metro_world, ledger, 77);
        let town0 = from_world_rt.graph().edge_town(0);
        for rt in [&mut from_graph_rt, &mut from_world_rt] {
            assert!(
                rt.report_incident(HostIncident::Crash {
                    edge: 0,
                    driver: 42,
                    severity_u8: 3,
                })
                .is_some()
            );
            rt.step(120.0);
        }
        let r_graph = from_graph_rt.receipt(town0, 800, 35.0);
        let r_world = from_world_rt.receipt(town0, 800, 35.0);
        assert_eq!(r_graph, r_world);
        assert_eq!(r_world.ledger_delta_cents, 0);
        assert!(r_world.active_memes >= 1);
        assert!(r_world.active_dispatches >= 1);
    }

    #[test]
    fn seed_commuters_multiple_calls_assign_distinct_ids_and_match_single_batch() {
        let ledger = SupplyLedger::new(40_000, 20_000, 20_000, 50);
        let mut split = SocietyRuntime::new(12, 3, ledger, 0x5EED_C0DE);

        assert_eq!(split.seed_commuters(5), 5);
        assert_eq!(split.seed_commuters(7), 7);
        assert_eq!(split.seed_commuters(4), 4);
        assert_eq!(split.seed_commuters(0), 0);
        assert_eq!(split.state().traffic.drivers.len(), 16);

        let ids: BTreeSet<u32> = split
            .state()
            .traffic
            .drivers
            .iter()
            .map(|d| d.resident)
            .collect();
        let expected: BTreeSet<u32> = (1..=16).collect();
        assert_eq!(ids, expected);

        let mut single = SocietyRuntime::new(12, 3, ledger, 0x5EED_C0DE);
        assert_eq!(single.seed_commuters(16), 16);
        assert_eq!(split.state().traffic.drivers, single.state().traffic.drivers);
        assert_eq!(split.state().state_checksum(), single.state().state_checksum());

        let mut empty = SocietyRuntime::new(0, 0, ledger, 1);
        assert_eq!(empty.seed_commuters(8), 0);
        assert!(empty.state().traffic.drivers.is_empty());
    }

    #[test]
    fn determinism_and_degenerate_input_safety() {
        let ledger = SupplyLedger::new(80_000, 40_000, 30_000, 75);
        let mut a = SocietyRuntime::new(12, 3, ledger, 1337);
        let mut b = SocietyRuntime::new(12, 3, ledger, 1337);

        assert_eq!(a.seed_commuters(10), 10);
        assert_eq!(b.seed_commuters(10), 10);
        for rt in [&mut a, &mut b] {
            rt.report_incident(HostIncident::Crash {
                edge: 0,
                driver: 3,
                severity_u8: 4,
            });
            rt.report_incident(HostIncident::SupplyShortage {
                town: 0,
                depot_edge: 3,
                deficit_units: 25,
            });
            rt.step(0.5);
            rt.step(0.5);
            rt.step(119.0);
        }

        let mut frames_a = vec![[0.0_f32; 2]; 256];
        let mut frames_b = vec![[0.0_f32; 2]; 256];
        let rms_a = a.render_crowd_murmur(0, 400, 30.0, &mut frames_a);
        let rms_b = b.render_crowd_murmur(0, 400, 30.0, &mut frames_b);
        assert_eq!(rms_a, rms_b);
        assert_eq!(frames_a, frames_b);
        assert_eq!(a.receipt(0, 400, 30.0), b.receipt(0, 400, 30.0));

        // Non-finite and negative dt_s are strict no-ops.
        let before = a.receipt(0, 400, 30.0);
        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, -0.0, 0.0] {
            a.step(bad_dt);
        }
        assert_eq!(a.receipt(0, 400, 30.0).checksum, before.checksum);

        // Out-of-bounds incidents return None and preserve zero-sum ledger.
        assert!(
            a.report_incident(HostIncident::Crash {
                edge: 99_999,
                driver: 1,
                severity_u8: 5,
            })
            .is_none()
        );
        assert!(
            a.report_incident(HostIncident::SupplyShortage {
                town: 999,
                depot_edge: 99_999,
                deficit_units: 50,
            })
            .is_none()
        );
        assert_eq!(a.state().ledger.delta_cents(), 0);

        // Degenerate crowd histograms & audio renders: NaN/±inf/-1.0 distance, 0 pop, OOB town.
        for (town, pop, dist) in [
            (999_u16, 0_u32, f32::NAN),
            (999, 0, f32::INFINITY),
            (999, 0, f32::NEG_INFINITY),
            (999, 0, -1.0),
            (0, 0, -0.0),
            (0, 500, f32::NAN),
            (0, 500, f32::INFINITY),
            (0, 500, f32::NEG_INFINITY),
            (0, 500, -1.0),
        ] {
            let h = a.crowd_histogram(town, pop, dist);
            assert_clean_non_neg_zero(h.happy, "degenerate happy");
            assert_clean_non_neg_zero(h.angry, "degenerate angry");
            assert_clean_non_neg_zero(h.panic, "degenerate panic");
            assert_clean_non_neg_zero(h.mourn, "degenerate mourn");
            assert_clean_non_neg_zero(h.density, "degenerate density");
            assert_clean_non_neg_zero(h.distance_m, "degenerate distance_m");
        }

        let mut silent_rt = SocietyRuntime::new(4, 2, ledger, 9);
        let mut silent_frames = vec![[1.0_f32; 2]; 128];
        let silent_rms = silent_rt.render_crowd_murmur(999, 0, f32::NAN, &mut silent_frames);
        assert_clean_non_neg_zero(silent_rms, "silent_rms");
        assert_eq!(silent_rms, 0.0);
        for frame in &silent_frames {
            assert_eq!(*frame, [0.0, 0.0]);
        }
        assert_eq!(silent_rt.render_crowd_murmur(0, 500, 20.0, &mut []), 0.0);

        // Huge dt_s is cleanly capped at MAX_SOCIETY_STEP_SECONDS.
        let mut capped = SocietyRuntime::new(4, 2, ledger, 99);
        capped.step(1.0e12);
        let capped_receipt = capped.receipt(0, 100, 40.0);
        assert!(capped_receipt.day <= (MAX_SOCIETY_STEP_SECONDS as u32 / 86_400) + 1);
        assert!(capped_receipt.hour < 24);
        assert_eq!(capped_receipt.ledger_delta_cents, 0);

        // Empty 0-edge graph remains panic-free and strictly finite.
        let mut empty_rt = SocietyRuntime::new(0, 0, ledger, 0);
        assert_eq!(empty_rt.seed_commuters(4), 0);
        assert!(
            empty_rt
                .report_incident(HostIncident::Crash {
                    edge: 0,
                    driver: 1,
                    severity_u8: 2,
                })
                .is_none()
        );
        empty_rt.step(3_600.0);
        let empty_receipt = empty_rt.receipt(0, 0, 10.0);
        assert_eq!(empty_receipt.ledger_delta_cents, 0);
        assert_clean_non_neg_zero(empty_receipt.mean_congestion, "empty mean_congestion");
        assert_eq!(empty_receipt.sim_price_multiplier, 1.0);

        // Zero-stock ledger exercises total_stock == 0 branch cleanly without NaN/div-by-zero.
        let zero_stock = SupplyLedger::new(5_000, 2_500, 2_500, 0);
        let mut zero_stock_rt = SocietyRuntime::new(4, 2, zero_stock, 5);
        assert!(
            zero_stock_rt
                .report_incident(HostIncident::SupplyShortage {
                    town: 0,
                    depot_edge: 0,
                    deficit_units: 10,
                })
                .is_some()
        );
        let report = zero_stock_rt.sync_sim_components(
            0,
            StableSimId(1),
            FactionId(10),
            FactionId(1),
            0,
            None,
            None,
            None,
            None,
        );
        assert_clean_non_neg_zero(report.shortage_ratio, "zero-stock shortage_ratio");
        assert_eq!(report.shortage_ratio, 0.0);
        assert!(report.price_multiplier.is_finite() && report.price_multiplier >= 1.0);
        assert_eq!(zero_stock_rt.state().ledger.delta_cents(), 0);
    }
}
