// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Drop-in living-society layer uniting:
//! - [`host`] — universal Host Seam (`RoadGraph`, `BodyBridge`)
//! - [`media`] — `O(32)` **per-town** memetics, radio/TV/ads & diegetic phone feed (**0 B** added to `living::Person`)
//! - [`traffic`] — macro↔micro causal road flows over `RoadGraph::edge_neighbors`, resident `DriverState`, decaying 8-byte `bad_hours`, clearing dispatches & `i128` zero-sum [`SupplyLedger`]
//! - [`scorecard`] — strict RFC-8259 JSON verification scorecard
//!
//! Deliberately zero-coupling with `living/*` so `living::Person` stays
//! strictly unchanged in size and any game can reuse this layer cleanly.
//! Planned thin `living::World` adapters follow `#1057` Day-6 and PR `#1135`.

pub mod acoustic_gossip;
pub mod cartridge;
pub mod causal_ledger;
pub mod city_bridge;
pub mod culture_field;
pub mod host;
pub mod living_adapter;
pub mod media;
pub mod scorecard;
pub mod time_crystal;
pub mod timeline;
pub mod traffic;

pub use acoustic_gossip::{
    AcousticBroadcast, AcousticRing, CrowdAcousticProfile, emit_town_acoustics,
    town_crowd_acoustic_profile,
};
pub use cartridge::ErisCityCartridge;
pub use causal_ledger::{CausalLedger, LedgerEntry};
pub use city_bridge::{CitySocietyBridge, QuarterSocietySnapshot};
pub use culture_field::{
    CULTURE_AXES, CultureField, DUAL_CULTURE_LANES, DualCultureField, SPLIT_KIND_LANES,
    SplitCultureField, basis_for_kind,
};
pub use host::{BodyBridge, DispatchKind, HostIncident, RoadGraph, SimpleEdge, SimpleRoadGraph};
pub use living_adapter::{LivingBodyBridge, LivingLandRoadGraph, LivingSyncReport};
pub use media::{
    ActiveMeme, MAX_ACTIVE_MEMES, MemeKind, MemeReaction, OutletKind, PersonaTraits, PhoneFeedCard,
    TownMedia,
};
pub use scorecard::{ConvergenceScorecard, SocietyScorecard};
pub use time_crystal::{EventSchedule, RareEvent, RareEventKind, TimeCrystalCity, TimeCrystalQuarter};
pub use timeline::{CounterfactualDiff, CounterfactualShock, TimeCrystalTimeline};
pub use traffic::{DispatchOrder, DriverReason, DriverState, EdgeFlow, MacroTraffic, SupplyLedger};

/// Unified society state over any host [`RoadGraph`].
#[derive(Clone, Debug)]
pub struct SocietyState {
    pub traffic: MacroTraffic,
    pub media: TownMedia,
    pub ledger: SupplyLedger,
    pub hour: u8,
    pub day: u32,
}

impl SocietyState {
    #[must_use]
    pub fn new(graph: &impl RoadGraph, ledger: SupplyLedger) -> Self {
        Self {
            traffic: MacroTraffic::from_graph(graph),
            media: TownMedia::new(),
            ledger,
            hour: 8,
            day: 0,
        }
    }

    /// Processes a physical incident through BOTH [`MacroTraffic`] and [`TownMedia`].
    /// Returns `None` if the target road edge is out of bounds.
    pub fn report_incident(
        &mut self,
        graph: &impl RoadGraph,
        incident: HostIncident,
        bridge: Option<&mut dyn BodyBridge>,
    ) -> Option<(u32, Option<u32>)> {
        let incident = match incident {
            HostIncident::SupplyShortage { town, depot_edge, deficit_units } => {
                if (depot_edge as usize) >= self.traffic.edges.len() {
                    return None;
                }
                // Strictly conserve internal depot stock: delayed == removed == cleared.
                let take = deficit_units.min(self.ledger.depot_stock_units);
                self.ledger.depot_stock_units -= take;
                self.ledger.delayed_units = self.ledger.delayed_units.saturating_add(take);
                HostIncident::SupplyShortage { town, depot_edge, deficit_units: take }
            }
            other => other,
        };
        let (inc_id, _) = self.traffic.apply_incident(incident, self.hour, bridge)?;
        let meme_id = match incident {
            HostIncident::Crash { edge, .. } => self.media.broadcast(
                graph.edge_town(edge),
                MemeKind::TrafficAlert,
                OutletKind::Radio,
                edge,
                format!("Crash on edge {edge} — heavy delays, emergency units en route"),
            ),
            HostIncident::RoadBlock { edge, .. } => self.media.broadcast(
                graph.edge_town(edge),
                MemeKind::TrafficAlert,
                OutletKind::Radio,
                edge,
                format!("Road blocked on edge {edge} — take detour"),
            ),
            HostIncident::SupplyShortage { town, depot_edge, deficit_units } => {
                self.media.broadcast(
                    town,
                    MemeKind::SupplyAlert,
                    OutletKind::Radio,
                    depot_edge,
                    format!("Supply shortage: {deficit_units} crates delayed near edge {depot_edge}"),
                )
            }
            HostIncident::Fire { edge, .. } => self.media.broadcast(
                graph.edge_town(edge),
                MemeKind::News,
                OutletKind::Tv,
                edge,
                format!("Breaking: fire near edge {edge} — crews responding"),
            ),
        };
        Some((inc_id, meme_id))
    }

    /// Advances one simulated hour across traffic flows, dispatches, `bad_hours`, and town media.
    pub fn step_hour(&mut self, graph: &impl RoadGraph) {
        self.traffic.step_edges(graph, self.hour, 3_600, &mut self.ledger);
        self.media.decay_hour();
        self.hour = (self.hour + 1) % 24;
        if self.hour == 0 {
            self.day = self.day.wrapping_add(1);
        }
    }

    /// Projects active memes for `town` into zero-alloc [`AcousticBroadcast`] voice
    /// packets inside `out`, prioritizing live non-debunked `barge_in` alerts first.
    /// Adds zero bytes to [`SocietyState`] and preserves [`Self::state_checksum`].
    pub fn collect_acoustics(&self, town: u16, out: &mut AcousticRing) -> usize {
        emit_town_acoustics(&self.media, town, out)
    }

    /// Exact 32-byte [`DualCultureField`] summary for `town`.
    #[must_use]
    pub fn town_dual_culture(&self, town: u16) -> DualCultureField {
        DualCultureField::from_town(&self.media, town)
    }

    /// Closed-loop crowd acoustic profile (matching `foreplay-audio::CrowdMoodHistogram`
    /// plus inverse-square `ambient_db_spl`) derived from `town`'s live media climate
    /// and road congestion. Adds zero bytes to [`SocietyState`].
    #[must_use]
    pub fn town_acoustic_profile(
        &self,
        graph: &impl RoadGraph,
        town: u16,
        total_people: u32,
        distance_m: f32,
    ) -> CrowdAcousticProfile {
        let mut cong_sum = 0.0_f64;
        let mut edge_cnt = 0usize;
        for (i, e) in self.traffic.edges.iter().enumerate() {
            if graph.edge_town(i as u32) == town {
                cong_sum += f64::from(if e.congestion.is_finite() {
                    e.congestion.clamp(0.0, 1.0)
                } else {
                    0.0
                });
                edge_cnt += 1;
            }
        }
        let mean_congestion = if edge_cnt > 0 {
            (cong_sum / edge_cnt as f64) as f32
        } else {
            0.0
        };
        let dual = self.town_dual_culture(town);
        let barge_ins = self
            .media
            .active_in(town)
            .iter()
            .filter(|m| m.kind.is_interrupt() && m.sentiment.is_finite() && m.sentiment >= 0.0)
            .count() as u32;
        town_crowd_acoustic_profile(&dual, mean_congestion, barge_ins, total_people, distance_m)
    }

    /// Full deterministic FNV-1a 64-bit checksum over **every** field in `SocietyState`.
    #[must_use]
    pub fn state_checksum(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let mix_str = |h: &mut u64, s: &str| {
            mix(h, &(s.len() as u64).to_le_bytes());
            mix(h, s.as_bytes());
        };
        mix(&mut h, &self.day.to_le_bytes());
        mix(&mut h, &[self.hour]);
        mix(&mut h, &self.ledger.initial_total_cents.to_le_bytes());
        mix(&mut h, &self.ledger.city_treasury_cents.to_le_bytes());
        mix(&mut h, &self.ledger.merchants_cents.to_le_bytes());
        mix(&mut h, &self.ledger.households_cents.to_le_bytes());
        mix(&mut h, &self.ledger.depot_stock_units.to_le_bytes());
        mix(&mut h, &self.ledger.delayed_units.to_le_bytes());
        mix(&mut h, &self.traffic.next_incident_id.to_le_bytes());
        mix(&mut h, &self.traffic.late_shift_events.to_le_bytes());
        mix(&mut h, &self.traffic.supply_delay_events.to_le_bytes());
        mix(&mut h, &self.traffic.resolved_dispatches.to_le_bytes());
        mix(&mut h, &self.traffic.decay_remainder_s.to_le_bytes());

        mix(&mut h, &(self.traffic.edges.len() as u64).to_le_bytes());
        for e in &self.traffic.edges {
            mix(&mut h, &e.vehicles.to_le_bytes());
            mix(&mut h, &e.capacity.to_le_bytes());
            mix(&mut h, &e.free_speed_mps.to_bits().to_le_bytes());
            mix(&mut h, &e.blocked_vehicles.to_le_bytes());
            mix(&mut h, &e.congestion.to_bits().to_le_bytes());
            mix(&mut h, &e.bad_hours);
        }
        mix(&mut h, &(self.traffic.drivers.len() as u64).to_le_bytes());
        for d in &self.traffic.drivers {
            mix(&mut h, &d.resident.to_le_bytes());
            mix(&mut h, &d.edge.to_le_bytes());
            mix(&mut h, &d.origin_place.to_le_bytes());
            mix(&mut h, &d.dest_place.to_le_bytes());
            mix(&mut h, &d.bold.to_bits().to_le_bytes());
            mix(&mut h, &d.hot.to_bits().to_le_bytes());
            mix(&mut h, &d.diligent.to_bits().to_le_bytes());
            mix(&mut h, &d.able.to_bits().to_le_bytes());
            mix(&mut h, &d.drunk.to_bits().to_le_bytes());
            mix(&mut h, &d.tired.to_bits().to_le_bytes());
            mix(&mut h, &[u8::from(d.late), u8::from(d.panicked), u8::from(d.belt), d.reason as u8]);
            mix(&mut h, &d.edge_progress_m.to_bits().to_le_bytes());
        }
        mix(&mut h, &(self.traffic.dispatches.len() as u64).to_le_bytes());
        for d in &self.traffic.dispatches {
            mix(&mut h, &d.incident_id.to_le_bytes());
            mix(&mut h, &(d.kind as u8).to_le_bytes());
            mix(&mut h, &d.target_edge.to_le_bytes());
            mix(&mut h, &d.eta_seconds.to_le_bytes());
            mix(&mut h, &d.clears_blockage.to_le_bytes());
            mix(&mut h, &d.clears_deficit.to_le_bytes());
        }
        mix(&mut h, &self.media.next_id().to_le_bytes());
        for (town, list) in self.media.towns() {
            mix(&mut h, &town.to_le_bytes());
            mix(&mut h, &(list.len() as u64).to_le_bytes());
            for m in list {
                mix(&mut h, &m.id.to_le_bytes());
                mix(&mut h, &m.town.to_le_bytes());
                mix(&mut h, &[m.kind as u8, m.outlet as u8]);
                mix(&mut h, &m.edge.to_le_bytes());
                mix(&mut h, &m.freshness.to_bits().to_le_bytes());
                mix(&mut h, &m.exposures.to_le_bytes());
                mix(&mut h, &m.fatigue.to_bits().to_le_bytes());
                mix(&mut h, &m.backlash.to_bits().to_le_bytes());
                mix(&mut h, &m.sentiment.to_bits().to_le_bytes());
                mix(&mut h, &m.contradiction.to_bits().to_le_bytes());
                mix(&mut h, &m.mutated_from.unwrap_or(0).to_le_bytes());
                mix_str(&mut h, &m.headline);
            }
        }
        h
    }
}
