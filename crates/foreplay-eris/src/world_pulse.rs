// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#![forbid(unsafe_code)]

//! Connected regional civilization layer unifying [`TimeCrystalCity`],
//! [`RoadGraph`]/[`MacroTraffic`], [`DualCultureField`], [`TownMedia`], and
//! [`AcousticRing`].
//!
//! Models `Q` quarters linked by arbitrary [`RegionCorridor`] topologies with
//! live congestion throttling (`0.0..=1.0`):
//! - **Global `i128` zero-sum inter-quarter trade clearing** (`cash_drift == 0`,
//!   `trade_food_drift == 0`, and full-day `food_drift == 0`) at dynamic
//!   scarcity- and congestion-aware prices.
//! - **Integer-conserving migration waves** (`delta_total_population == 0`,
//!   carrying proportional household savings with `cash_drift == 0`).
//! - **Cross-region [`TownMedia`] & [`DualCultureField`] contagion** scaled by
//!   corridor openness, with clean mood decay and live [`AcousticRing`] /
//!   [`CrowdAcousticProfile`] projections.
//! - **Deterministic ranked [`WorldLead`] press & quest wire** with strict
//!   RFC-8259 JSON export (zero `NaN`/`Inf`/`-0.0`) and `postcard` binary
//!   round-trip.
//!
//! Zero bytes are added to `living::*` resident structs.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::society::acoustic_gossip::{
    AcousticBroadcast, AcousticRing, CrowdAcousticProfile, emit_town_acoustics,
    town_crowd_acoustic_profile,
};
use crate::society::city_bridge::CitySocietyBridge;
use crate::society::culture_field::{DUAL_CULTURE_LANES, DualCultureField};
use crate::society::host::RoadGraph;
use crate::society::media::{MAX_ACTIVE_MEMES, MemeKind, OutletKind, TownMedia};
use crate::society::time_crystal::{TimeCrystalCity, TimeCrystalQuarter};
use crate::society::traffic::MacroTraffic;

/// Maximum number of ranked [`WorldLead`] items emitted per simulated day.
pub const MAX_WORLD_LEADS: usize = 16;
/// Target days of food reserve each quarter aims to maintain via trade.
pub const TARGET_FOOD_RESERVE_DAYS: u32 = 5;
/// Baseline wholesale food price in cents per crate under balanced supply.
pub const BASE_FOOD_PRICE_CENTS: i64 = 120;
/// Floor wholesale food price in cents per crate during heavy abundance.
pub const MIN_FOOD_PRICE_CENTS: i64 = 60;
/// Ceiling wholesale food price in cents per crate during severe scarcity.
pub const MAX_FOOD_PRICE_CENTS: i64 = 600;

const DAILY_MEDIA_DECAY_HOURS: u8 = 4;
const CONTAGION_MIN_OPENNESS: f32 = 0.15;
const BLOCKADE_CONGESTION_THRESHOLD: f32 = 0.75;
const MAX_HEADLINE_BYTES: usize = 96;
/// Maximum `TownMedia::decay_hour()` steps before an interrupt meme (`-0.04/h`) expires (`<= 0.01`).
const MAX_INTERRUPT_LIVE_AGE_HOURS: u16 = 24;
/// Maximum `TownMedia::decay_hour()` steps before a non-interrupt meme (`-0.06/h`) expires (`<= 0.01`).
const MAX_NON_INTERRUPT_LIVE_AGE_HOURS: u16 = 16;
const CULTURE_DECAY_FLOOR: f32 = 1e-5;

#[inline]
fn norm_zero_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn sanitize_unit(v: f32) -> f32 {
    if v.is_finite() {
        norm_zero_f32(v.clamp(0.0, 1.0))
    } else if v.is_infinite() && v.is_sign_positive() {
        1.0
    } else {
        0.0
    }
}

#[inline]
fn sanitize_distance_m(v: f32) -> f32 {
    if v.is_finite() && v >= 1.0 { v } else { 250.0 }
}

#[inline]
fn sanitize_non_negative_unit(v: f32) -> f32 {
    if v.is_finite() {
        let clamped = v.clamp(0.0, 1.0);
        if clamped < CULTURE_DECAY_FLOOR {
            0.0
        } else {
            clamped
        }
    } else {
        0.0
    }
}

#[inline]
fn sanitize_non_positive_unit(v: f32) -> f32 {
    if v.is_finite() {
        let clamped = v.clamp(-1.0, 0.0);
        if clamped > -CULTURE_DECAY_FLOOR {
            0.0
        } else {
            clamped
        }
    } else {
        0.0
    }
}

#[inline]
fn sanitize_dual_culture(raw: DualCultureField) -> DualCultureField {
    DualCultureField {
        channels: [
            sanitize_non_negative_unit(raw.channels[0]),
            sanitize_non_negative_unit(raw.channels[1]),
            sanitize_non_negative_unit(raw.channels[2]),
            sanitize_non_negative_unit(raw.channels[3]),
            sanitize_non_positive_unit(raw.channels[4]),
            sanitize_non_negative_unit(raw.channels[5]),
            sanitize_non_negative_unit(raw.channels[6]),
            sanitize_non_negative_unit(raw.channels[7]),
        ],
    }
}

#[inline]
const fn clamp_i128_to_i64(v: i128) -> i64 {
    if v > i64::MAX as i128 {
        i64::MAX
    } else if v < i64::MIN as i128 {
        i64::MIN
    } else {
        v as i64
    }
}

#[inline]
const fn clamp_i64_to_i32(v: i64) -> i32 {
    if v > i32::MAX as i64 {
        i32::MAX
    } else if v < i32::MIN as i64 {
        i32::MIN
    } else {
        v as i32
    }
}

fn truncate_utf8(mut text: String, max_bytes: usize) -> String {
    while text.len() > max_bytes {
        text.pop();
    }
    text
}

/// Parses a relayed wire headline (`"Wire Q<origin>: <body>"`) into `(origin_quarter, body)`.
fn parse_wire_headline(headline: &str) -> Option<(usize, &str)> {
    let rest = headline.strip_prefix("Wire Q")?;
    let (digits, body) = rest.split_once(": ")?;
    if digits.is_empty() || body.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let origin = digits.parse::<usize>().ok()?;
    Some((origin, body))
}

fn write_json_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        // Snap sub-half-ULP rounding values to +0.0 so formatted output can never emit "-0.0000".
        let clean = if v.abs() < 5e-5 { 0.0 } else { v };
        let _ = write!(out, "{clean:.4}");
    } else {
        out.push_str("null");
    }
}

fn write_json_f32(out: &mut String, v: f32) {
    write_json_f64(out, f64::from(v));
}

fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json_opt_u16(out: &mut String, v: Option<u16>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn fnv1a_mix(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn fnv1a_mix_str(h: &mut u64, s: &str) {
    fnv1a_mix(h, &(s.len() as u64).to_le_bytes());
    fnv1a_mix(h, s.as_bytes());
}

#[inline]
fn f32_canonical_bits(v: f32) -> u32 {
    if !v.is_finite() {
        0
    } else if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

#[inline]
const fn meme_kind_to_u8(kind: MemeKind) -> u8 {
    match kind {
        MemeKind::News => 0,
        MemeKind::TrafficAlert => 1,
        MemeKind::SupplyAlert => 2,
        MemeKind::ProductAd => 3,
        MemeKind::Rumor => 4,
        MemeKind::Cultural => 5,
    }
}

#[inline]
const fn meme_kind_from_u8(code: u8) -> Option<MemeKind> {
    match code {
        0 => Some(MemeKind::News),
        1 => Some(MemeKind::TrafficAlert),
        2 => Some(MemeKind::SupplyAlert),
        3 => Some(MemeKind::ProductAd),
        4 => Some(MemeKind::Rumor),
        5 => Some(MemeKind::Cultural),
        _ => None,
    }
}

#[inline]
const fn outlet_kind_to_u8(outlet: OutletKind) -> u8 {
    match outlet {
        OutletKind::Radio => 0,
        OutletKind::Tv => 1,
        OutletKind::Ad => 2,
        OutletKind::Eristagram => 3,
        OutletKind::Newspaper => 4,
    }
}

#[inline]
const fn outlet_kind_from_u8(code: u8) -> Option<OutletKind> {
    match code {
        0 => Some(OutletKind::Radio),
        1 => Some(OutletKind::Tv),
        2 => Some(OutletKind::Ad),
        3 => Some(OutletKind::Eristagram),
        4 => Some(OutletKind::Newspaper),
        _ => None,
    }
}

/// Directed or bidirectional logistics, migration, and cultural link between two quarters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegionCorridor {
    /// Index of the origin quarter (`0..quarter_count`).
    pub from_quarter: u16,
    /// Index of the destination quarter (`0..quarter_count`).
    pub to_quarter: u16,
    /// Representative [`RoadGraph`] edge ID (`u32::MAX` when synthetic).
    pub road_edge: u32,
    /// Corridor length in metres (clamped finite `>= 1.0`).
    pub distance_m: f32,
    /// Maximum food crates transferable per day when completely uncongested (`congestion == 0.0`).
    pub max_food_per_day: u32,
    /// Maximum citizens able to migrate per day when completely uncongested (`congestion == 0.0`).
    pub max_migrants_per_day: u32,
    /// Whether trade, migration, and contagion flow in both directions (`true`)
    /// or strictly `from_quarter -> to_quarter` (`false`).
    pub bidirectional: bool,
}

impl RegionCorridor {
    /// Creates a bidirectional regional corridor with default distance (`250.0` m).
    #[must_use]
    pub const fn new(
        from_quarter: u16,
        to_quarter: u16,
        max_food_per_day: u32,
        max_migrants_per_day: u32,
    ) -> Self {
        Self {
            from_quarter,
            to_quarter,
            road_edge: u32::MAX,
            distance_m: 250.0,
            max_food_per_day,
            max_migrants_per_day,
            bidirectional: true,
        }
    }

    /// Creates a strictly directed corridor (`from_quarter -> to_quarter`).
    #[must_use]
    pub const fn directed(
        from_quarter: u16,
        to_quarter: u16,
        max_food_per_day: u32,
        max_migrants_per_day: u32,
    ) -> Self {
        Self {
            from_quarter,
            to_quarter,
            road_edge: u32::MAX,
            distance_m: 250.0,
            max_food_per_day,
            max_migrants_per_day,
            bidirectional: false,
        }
    }

    /// Attaches a representative [`RoadGraph`] edge ID and sanitized length in metres.
    #[must_use]
    pub fn with_road_edge(mut self, road_edge: u32, distance_m: f32) -> Self {
        self.road_edge = road_edge;
        self.distance_m = sanitize_distance_m(distance_m);
        self
    }

    /// Converts raw congestion (`0.0..=1.0`, sanitizing `NaN`/`-inf` to `0.0` and `+inf` to `1.0`)
    /// into corridor openness in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn openness(congestion: f32) -> f32 {
        let cong = sanitize_unit(congestion);
        norm_zero_f32((1.0 - cong).clamp(0.0, 1.0))
    }

    /// Effective daily food throughput scaled proportionally by corridor openness.
    #[inline]
    #[must_use]
    pub fn effective_food_capacity(&self, congestion: f32) -> u32 {
        let open = f64::from(Self::openness(congestion));
        (f64::from(self.max_food_per_day) * open).floor().max(0.0) as u32
    }

    /// Effective daily migration capacity scaled proportionally by corridor openness.
    #[inline]
    #[must_use]
    pub fn effective_migration_capacity(&self, congestion: f32) -> u32 {
        let open = f64::from(Self::openness(congestion));
        (f64::from(self.max_migrants_per_day) * open)
            .floor()
            .max(0.0) as u32
    }

    /// Extracts deterministic deduplicated corridors connecting distinct quarters
    /// (`0..quarter_count`) directly from any [`RoadGraph`].
    #[must_use]
    pub fn from_road_graph(graph: &impl RoadGraph, quarter_count: usize) -> Vec<Self> {
        let edge_count = graph.edge_count();
        if quarter_count < 2 || edge_count == 0 {
            return Vec::new();
        }
        let max_q = quarter_count.min(usize::from(u16::MAX));
        struct LinkAccum {
            rep_edge: u32,
            len_sum: f64,
            count: u32,
            cap_sum: u64,
            has_fwd: bool,
            has_rev: bool,
        }

        let mut links: BTreeMap<(u16, u16), LinkAccum> = BTreeMap::new();

        for edge_idx in 0..edge_count {
            let edge = edge_idx as u32;
            let town_a = usize::from(graph.edge_town(edge));
            if town_a >= max_q {
                continue;
            }
            let len_a = f64::from(sanitize_distance_m(graph.edge_length_m(edge)));
            let cap_a = u64::from(graph.edge_capacity(edge).max(1));
            for &nbr in graph.edge_neighbors(edge) {
                if (nbr as usize) >= edge_count {
                    continue;
                }
                let town_b = usize::from(graph.edge_town(nbr));
                if town_b >= max_q || town_a == town_b {
                    continue;
                }
                let len_b = f64::from(sanitize_distance_m(graph.edge_length_m(nbr)));
                let cap_b = u64::from(graph.edge_capacity(nbr).max(1));
                let link_len = (len_a + len_b) * 0.5;
                let link_cap = cap_a.min(cap_b);
                let qa = town_a as u16;
                let qb = town_b as u16;
                let (lo, hi, is_fwd) = if qa < qb {
                    (qa, qb, true)
                } else {
                    (qb, qa, false)
                };
                let entry = links.entry((lo, hi)).or_insert(LinkAccum {
                    rep_edge: edge,
                    len_sum: 0.0,
                    count: 0,
                    cap_sum: 0,
                    has_fwd: false,
                    has_rev: false,
                });
                entry.rep_edge = entry.rep_edge.min(edge);
                entry.len_sum += link_len;
                entry.count = entry.count.saturating_add(1);
                entry.cap_sum = entry.cap_sum.saturating_add(link_cap);
                if is_fwd {
                    entry.has_fwd = true;
                } else {
                    entry.has_rev = true;
                }
            }
        }

        let mut corridors = Vec::with_capacity(links.len());
        for ((lo, hi), acc) in links {
            let mean_len = if acc.count > 0 {
                sanitize_distance_m((acc.len_sum / f64::from(acc.count)) as f32)
            } else {
                250.0
            };
            let max_food = acc
                .cap_sum
                .saturating_mul(20)
                .clamp(24, u64::from(u32::MAX)) as u32;
            let max_migrants = acc.cap_sum.saturating_mul(4).clamp(8, u64::from(u32::MAX)) as u32;
            let (from_quarter, to_quarter, bidirectional) = match (acc.has_fwd, acc.has_rev) {
                (true, true) => (lo, hi, true),
                (true, false) => (lo, hi, false),
                (false, true) => (hi, lo, false),
                (false, false) => continue,
            };
            corridors.push(Self {
                from_quarter,
                to_quarter,
                road_edge: acc.rep_edge,
                distance_m: mean_len,
                max_food_per_day: max_food,
                max_migrants_per_day: max_migrants,
                bidirectional,
            });
        }
        corridors
    }
}

/// Category of an emergent regional press or quest-wire lead.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LeadKind {
    SupplyCrisis,
    TradeOpportunity,
    MigrationWave,
    CorridorBlockade,
    CivicUnrest,
    CulturalBoom,
}

impl LeadKind {
    /// Canonical stable snake_case identifier emitted in strict RFC-8259 JSON.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SupplyCrisis => "supply_crisis",
            Self::TradeOpportunity => "trade_opportunity",
            Self::MigrationWave => "migration_wave",
            Self::CorridorBlockade => "corridor_blockade",
            Self::CivicUnrest => "civic_unrest",
            Self::CulturalBoom => "cultural_boom",
        }
    }
}

/// Deterministic, ranked emergent press & quest lead for players and NPCs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldLead {
    /// Simulated day on which this lead was generated.
    pub day: u32,
    /// Structured event/opportunity category.
    pub kind: LeadKind,
    /// Primary affected quarter index (`0..quarter_count`).
    pub primary_quarter: u16,
    /// Optional partner/destination quarter index.
    pub secondary_quarter: Option<u16>,
    /// Optional corridor index (`0..corridor_count`) if tied to a transit corridor.
    pub corridor_index: Option<u16>,
    /// Urgency/severity rank in `0..=100`.
    pub severity: u8,
    /// Estimated quest payout or regional economic impact in cents (`>= 0`).
    pub estimated_impact_cents: i64,
    /// Crisp diegetic UTF-8 headline (`<= 96` bytes).
    pub headline: String,
}

impl WorldLead {
    /// Returns affected quarter indices in deterministic `[primary, secondary?]` order.
    #[must_use]
    pub fn affected_quarters(&self) -> Vec<u16> {
        match self.secondary_quarter {
            Some(sec) if sec != self.primary_quarter => vec![self.primary_quarter, sec],
            _ => vec![self.primary_quarter],
        }
    }

    fn write_json_into(&self, out: &mut String) {
        out.push_str("{\"day\":");
        let _ = write!(out, "{}", self.day);
        out.push_str(",\"kind\":");
        write_json_str(out, self.kind.as_str());
        out.push_str(",\"primary_quarter\":");
        let _ = write!(out, "{}", self.primary_quarter);
        out.push_str(",\"secondary_quarter\":");
        write_json_opt_u16(out, self.secondary_quarter);
        out.push_str(",\"corridor_index\":");
        write_json_opt_u16(out, self.corridor_index);
        out.push_str(",\"severity\":");
        let _ = write!(out, "{}", self.severity.min(100));
        out.push_str(",\"estimated_impact_cents\":");
        let _ = write!(out, "{}", self.estimated_impact_cents.max(0));
        out.push_str(",\"headline\":");
        write_json_str(out, &self.headline);
        out.push('}');
    }

    /// Emits strict zero-dependency RFC-8259 JSON for this lead.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(192);
        self.write_json_into(&mut out);
        out
    }
}

/// Aggregated inter-quarter food & cash clearing outcome for one simulated day.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TradeClearingSummary {
    pub active_corridors: u32,
    pub shipments: u32,
    pub total_food_shipped: u64,
    pub total_value_cents: i128,
    pub highest_unit_price_cents: i64,
    pub trade_cash_drift: i128,
    pub trade_food_drift: i128,
}

/// Aggregated integer-conserving regional migration outcome for one simulated day.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationWaveSummary {
    pub active_corridors: u32,
    pub total_migrants: u64,
    pub savings_transferred_cents: i128,
    pub delta_total_population: i64,
    pub migration_cash_drift: i128,
}

/// Aggregated cross-region [`TownMedia`] & [`DualCultureField`] contagion outcome.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ContagionSummary {
    pub local_alerts_emitted: u32,
    pub memes_propagated: u32,
    pub mean_corridor_openness: f32,
    pub max_interrupt_pressure: f32,
}

/// Unified daily telemetry snapshot for one quarter (economy + culture + acoustics).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuarterPulseSnapshot {
    pub quarter_index: u16,
    pub town: u16,
    pub day: u32,
    pub population: u32,
    pub food_stock: u32,
    pub daily_food_produced: u32,
    pub households_cents: i64,
    pub merchants_cents: i64,
    pub shortages: u32,
    pub incidents: u32,
    pub food_imported: u32,
    pub food_exported: u32,
    pub net_migration: i32,
    pub active_memes: u16,
    pub barge_in_count: u16,
    pub dual_culture_channels: [f32; DUAL_CULTURE_LANES],
    pub ambient_db_spl: f32,
    pub unrest_score: f32,
    pub prosperity_score: f32,
}

impl QuarterPulseSnapshot {
    /// Returns this quarter's exact 32-byte [`DualCultureField`].
    #[must_use]
    pub const fn dual_culture(&self) -> DualCultureField {
        DualCultureField {
            channels: self.dual_culture_channels,
        }
    }

    fn write_json_into(&self, out: &mut String) {
        let _ = write!(
            out,
            concat!(
                "{{\"quarter_index\":{},\"town\":{},\"day\":{},\"population\":{},",
                "\"food_stock\":{},\"daily_food_produced\":{},\"households_cents\":{},",
                "\"merchants_cents\":{},\"shortages\":{},\"incidents\":{},",
                "\"food_imported\":{},\"food_exported\":{},\"net_migration\":{},",
                "\"active_memes\":{},\"barge_in_count\":{},\"dual_culture_channels\":["
            ),
            self.quarter_index,
            self.town,
            self.day,
            self.population,
            self.food_stock,
            self.daily_food_produced,
            self.households_cents,
            self.merchants_cents,
            self.shortages,
            self.incidents,
            self.food_imported,
            self.food_exported,
            self.net_migration,
            self.active_memes,
            self.barge_in_count,
        );
        for (idx, &ch) in self.dual_culture_channels.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            write_json_f32(out, ch);
        }
        out.push_str("],\"ambient_db_spl\":");
        write_json_f32(out, self.ambient_db_spl);
        out.push_str(",\"unrest_score\":");
        write_json_f32(out, self.unrest_score);
        out.push_str(",\"prosperity_score\":");
        write_json_f32(out, self.prosperity_score);
        out.push('}');
    }
}

/// Complete deterministic daily report returned by [`WorldPulse::step_day`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldPulseReport {
    pub day: u32,
    pub quarter_count: usize,
    pub corridor_count: usize,
    pub total_population: u64,
    pub delta_total_population: i64,
    pub total_money_cents: i128,
    pub cash_drift: i128,
    pub total_food_stock: i128,
    pub food_produced_today: i128,
    pub food_consumed_today: i128,
    pub food_spoiled_today: i128,
    pub food_drift: i128,
    pub trade: TradeClearingSummary,
    pub migration: MigrationWaveSummary,
    pub contagion: ContagionSummary,
    pub quarter_snapshots: Vec<QuarterPulseSnapshot>,
    pub leads: Vec<WorldLead>,
    pub checksum: u64,
}

impl WorldPulseReport {
    /// Returns `true` when every global and phase conservation invariant is strictly zero.
    #[must_use]
    pub const fn is_conserved(&self) -> bool {
        self.cash_drift == 0
            && self.food_drift == 0
            && self.delta_total_population == 0
            && self.trade.trade_cash_drift == 0
            && self.trade.trade_food_drift == 0
            && self.migration.delta_total_population == 0
            && self.migration.migration_cash_drift == 0
    }

    /// Emits strict zero-dependency RFC-8259 JSON (zero `NaN`/`Inf`/`-0.0`).
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512 + self.quarter_snapshots.len() * 256);
        let _ = write!(
            out,
            concat!(
                "{{\"day\":{},\"quarter_count\":{},\"corridor_count\":{},",
                "\"conserved\":{},\"total_population\":{},\"delta_total_population\":{},",
                "\"total_money_cents\":{},\"cash_drift\":{},\"total_food_stock\":{},",
                "\"food_produced_today\":{},\"food_consumed_today\":{},",
                "\"food_spoiled_today\":{},\"food_drift\":{},",
                "\"checksum\":\"0x{:016x}\",",
                "\"trade\":{{\"active_corridors\":{},\"shipments\":{},",
                "\"total_food_shipped\":{},\"total_value_cents\":{},",
                "\"highest_unit_price_cents\":{},\"trade_cash_drift\":{},",
                "\"trade_food_drift\":{}}},",
                "\"migration\":{{\"active_corridors\":{},\"total_migrants\":{},",
                "\"savings_transferred_cents\":{},\"delta_total_population\":{},",
                "\"migration_cash_drift\":{}}},",
                "\"contagion\":{{\"local_alerts_emitted\":{},\"memes_propagated\":{},",
                "\"mean_corridor_openness\":"
            ),
            self.day,
            self.quarter_count,
            self.corridor_count,
            self.is_conserved(),
            self.total_population,
            self.delta_total_population,
            self.total_money_cents,
            self.cash_drift,
            self.total_food_stock,
            self.food_produced_today,
            self.food_consumed_today,
            self.food_spoiled_today,
            self.food_drift,
            self.checksum,
            self.trade.active_corridors,
            self.trade.shipments,
            self.trade.total_food_shipped,
            self.trade.total_value_cents,
            self.trade.highest_unit_price_cents,
            self.trade.trade_cash_drift,
            self.trade.trade_food_drift,
            self.migration.active_corridors,
            self.migration.total_migrants,
            self.migration.savings_transferred_cents,
            self.migration.delta_total_population,
            self.migration.migration_cash_drift,
            self.contagion.local_alerts_emitted,
            self.contagion.memes_propagated,
        );
        write_json_f32(&mut out, self.contagion.mean_corridor_openness);
        out.push_str(",\"max_interrupt_pressure\":");
        write_json_f32(&mut out, self.contagion.max_interrupt_pressure);
        out.push_str("},\"quarter_snapshots\":[");
        for (idx, snap) in self.quarter_snapshots.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            snap.write_json_into(&mut out);
        }
        out.push_str("],\"leads\":[");
        for (idx, lead) in self.leads.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            lead.write_json_into(&mut out);
        }
        out.push_str("]}");
        out
    }

    /// Encodes this report into compact `postcard` binary bytes.
    pub fn to_postcard_bytes(&self) -> Result<Vec<u8>, postcard::Error> {
        postcard::to_allocvec(self)
    }

    /// Decodes a report from `postcard` bytes, rejecting trailing bytes or corrupted payloads.
    pub fn from_postcard_bytes(bytes: &[u8]) -> Result<Self, postcard::Error> {
        let (report, rest): (Self, &[u8]) = postcard::take_from_bytes(bytes)?;
        if !rest.is_empty() || !report.validate_wire() {
            return Err(postcard::Error::DeserializeBadEncoding);
        }
        Ok(report)
    }

    fn validate_wire(&self) -> bool {
        if self.quarter_snapshots.len() != self.quarter_count {
            return false;
        }
        if !self.contagion.mean_corridor_openness.is_finite()
            || !self.contagion.max_interrupt_pressure.is_finite()
        {
            return false;
        }
        for snap in &self.quarter_snapshots {
            if !snap.ambient_db_spl.is_finite()
                || !snap.unrest_score.is_finite()
                || !snap.prosperity_score.is_finite()
                || snap.dual_culture_channels.iter().any(|ch| !ch.is_finite())
            {
                return false;
            }
        }
        for lead in &self.leads {
            if lead.severity > 100
                || lead.estimated_impact_cents < 0
                || lead.headline.len() > MAX_HEADLINE_BYTES
            {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct QuarterWire {
    town: u16,
    population: u32,
    day: u32,
    food_stock: u32,
    daily_food_produced: u32,
    daily_wages_cents: i64,
    daily_rent_cents: i64,
    households_cents: i64,
    merchants_cents: i64,
    incidents: u32,
    shortages: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct MemeWire {
    orig_id: u32,
    town: u16,
    kind_code: u8,
    outlet_code: u8,
    edge: u32,
    exposures: u32,
    contradiction: f32,
    age_hours: u16,
    headline: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct WorldPulseWire {
    quarters: Vec<QuarterWire>,
    corridors: Vec<RegionCorridor>,
    memes: Vec<MemeWire>,
    culture_fields: Vec<[f32; DUAL_CULTURE_LANES]>,
    last_corridor_congestion: Vec<f32>,
    last_leads: Vec<WorldLead>,
    day: u32,
    seed: u64,
    initial_total_cents: i128,
    initial_total_population: u64,
    initial_total_food_stock: i128,
    cumulative_food_produced: i128,
    cumulative_food_consumed: i128,
    cumulative_food_spoiled: i128,
}

#[derive(Clone, Copy)]
struct TradeCandidate {
    urgency_bps: u64,
    surplus: u32,
    corridor_index: usize,
    src: usize,
    dst: usize,
}

#[derive(Clone, Copy)]
struct MigrationCandidate {
    gradient_bps: u32,
    corridor_index: usize,
    src: usize,
    dst: usize,
}

#[derive(Clone, Copy)]
struct TradeArcOpportunity {
    corridor_index: usize,
    src: usize,
    dst: usize,
    volume: u32,
    unit_price_cents: i64,
    estimated_value_cents: i64,
}

#[derive(Clone, Copy)]
struct MigrationArcRecord {
    corridor_index: usize,
    src: usize,
    dst: usize,
    migrants: u32,
    savings_cents: i64,
}

/// Connected multi-quarter regional civilization simulator unifying
/// [`TimeCrystalCity`], [`RoadGraph`]/[`MacroTraffic`], [`DualCultureField`],
/// [`TownMedia`], and [`AcousticRing`].
#[derive(Clone, Debug)]
pub struct WorldPulse {
    city: TimeCrystalCity,
    corridors: Vec<RegionCorridor>,
    media: TownMedia,
    media_ages: BTreeMap<u32, u16>,
    culture_fields: Vec<DualCultureField>,
    last_corridor_congestion: Vec<f32>,
    last_leads: Vec<WorldLead>,
    day: u32,
    seed: u64,
    initial_total_cents: i128,
    initial_total_population: u64,
    initial_total_food_stock: i128,
    cumulative_food_produced: i128,
    cumulative_food_consumed: i128,
    cumulative_food_spoiled: i128,
}

impl Serialize for WorldPulse {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.to_wire().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for WorldPulse {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = WorldPulseWire::deserialize(deserializer)?;
        Self::from_wire(wire).map_err(serde::de::Error::custom)
    }
}

impl WorldPulse {
    /// Creates a new regional [`WorldPulse`] from a [`TimeCrystalCity`], explicit
    /// corridor topology, and deterministic simulation `seed`.
    #[must_use]
    pub fn new(city: TimeCrystalCity, mut corridors: Vec<RegionCorridor>, seed: u64) -> Self {
        for c in &mut corridors {
            c.distance_m = sanitize_distance_m(c.distance_m);
        }
        let q_count = city.quarters.len();
        let initial_total_cents: i128 = city
            .quarters
            .iter()
            .map(|q| i128::from(q.households_cents) + i128::from(q.merchants_cents))
            .sum();
        let initial_total_population = city.total_population();
        let initial_total_food_stock: i128 =
            city.quarters.iter().map(|q| i128::from(q.food_stock)).sum();
        let day = city.quarters.iter().map(|q| q.day).max().unwrap_or(0);
        let last_corridor_congestion = vec![0.0_f32; corridors.len()];

        Self {
            city,
            corridors,
            media: TownMedia::new(),
            media_ages: BTreeMap::new(),
            culture_fields: vec![DualCultureField::default(); q_count],
            last_corridor_congestion,
            last_leads: Vec::new(),
            day,
            seed,
            initial_total_cents,
            initial_total_population,
            initial_total_food_stock,
            cumulative_food_produced: 0,
            cumulative_food_consumed: 0,
            cumulative_food_spoiled: 0,
        }
    }

    /// Creates a deterministic bidirectional ring connecting consecutive quarters.
    #[must_use]
    pub fn ring(
        city: TimeCrystalCity,
        max_food_per_day: u32,
        max_migrants_per_day: u32,
        seed: u64,
    ) -> Self {
        let q_count = city.quarters.len().min(usize::from(u16::MAX));
        let mut corridors = Vec::new();
        if q_count == 2 {
            corridors.push(RegionCorridor::new(
                0,
                1,
                max_food_per_day,
                max_migrants_per_day,
            ));
        } else if q_count > 2 {
            for i in 0..q_count {
                let next = (i + 1) % q_count;
                corridors.push(RegionCorridor::new(
                    i as u16,
                    next as u16,
                    max_food_per_day,
                    max_migrants_per_day,
                ));
            }
        }
        Self::new(city, corridors, seed)
    }

    /// Builds a [`WorldPulse`] extracting regional corridors directly from any [`RoadGraph`].
    #[must_use]
    pub fn from_road_graph(city: TimeCrystalCity, graph: &impl RoadGraph, seed: u64) -> Self {
        let corridors = RegionCorridor::from_road_graph(graph, city.quarters.len());
        Self::new(city, corridors, seed)
    }

    /// Builds a [`WorldPulse`] from a zero-unfold [`CitySocietyBridge`], preserving each
    /// quarter's live [`DualCultureField`] climate and [`TimeCrystalCity`] balances.
    #[must_use]
    pub fn from_city_bridge(
        bridge: &CitySocietyBridge,
        corridors: Vec<RegionCorridor>,
        seed: u64,
    ) -> Self {
        let mut pulse = Self::new(bridge.timeline().city().clone(), corridors, seed);
        for (dst, snap) in pulse.culture_fields.iter_mut().zip(bridge.snapshots()) {
            *dst = sanitize_dual_culture(snap.dual_culture);
        }
        pulse
    }

    /// Builds a [`WorldPulse`] from a [`CitySocietyBridge`] and live [`RoadGraph`].
    #[must_use]
    pub fn from_city_bridge_and_graph(
        bridge: &CitySocietyBridge,
        graph: &impl RoadGraph,
        seed: u64,
    ) -> Self {
        let corridors = RegionCorridor::from_road_graph(graph, bridge.quarter_count());
        Self::from_city_bridge(bridge, corridors, seed)
    }

    /// Current simulated day.
    #[must_use]
    pub const fn day(&self) -> u32 {
        self.day
    }

    /// Deterministic simulation seed.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Number of quarters tracked by this regional simulator.
    #[must_use]
    pub fn quarter_count(&self) -> usize {
        self.city.quarters.len()
    }

    /// Number of inter-quarter corridors.
    #[must_use]
    pub fn corridor_count(&self) -> usize {
        self.corridors.len()
    }

    /// Shared reference to the underlying [`TimeCrystalCity`].
    #[must_use]
    pub fn city(&self) -> &TimeCrystalCity {
        &self.city
    }

    /// Slice of configured inter-quarter [`RegionCorridor`] links.
    #[must_use]
    pub fn corridors(&self) -> &[RegionCorridor] {
        &self.corridors
    }

    /// Shared reference to the regional [`TownMedia`] engine.
    #[must_use]
    pub fn media(&self) -> &TownMedia {
        &self.media
    }

    /// Current sanitized 32-byte [`DualCultureField`] for `quarter`, if in bounds.
    #[must_use]
    pub fn culture_field(&self, quarter: usize) -> Option<DualCultureField> {
        self.culture_fields.get(quarter).copied()
    }

    /// Slice of all per-quarter [`DualCultureField`] vectors.
    #[must_use]
    pub fn culture_fields(&self) -> &[DualCultureField] {
        &self.culture_fields
    }

    /// Most recently emitted ranked [`WorldLead`] wire.
    #[must_use]
    pub fn last_leads(&self) -> &[WorldLead] {
        &self.last_leads
    }

    /// Total population summed across all quarters.
    #[must_use]
    pub fn total_population(&self) -> u64 {
        self.city.total_population()
    }

    /// Net regional population change since creation (must always be `0`).
    #[must_use]
    pub fn delta_total_population(&self) -> i64 {
        clamp_i128_to_i64(
            i128::from(self.total_population()) - i128::from(self.initial_total_population),
        )
    }

    /// Exact total regional cash (`households + merchants`) in `i128` cents.
    #[must_use]
    pub fn total_money_cents(&self) -> i128 {
        self.city
            .quarters
            .iter()
            .map(|q| i128::from(q.households_cents) + i128::from(q.merchants_cents))
            .sum()
    }

    /// Exact global zero-sum cash conservation drift in `i128` (must always be `0`).
    #[must_use]
    pub fn cash_drift(&self) -> i128 {
        self.total_money_cents() - self.initial_total_cents
    }

    /// Exact total regional food inventory in `i128` crates.
    #[must_use]
    pub fn total_food_stock(&self) -> i128 {
        self.city
            .quarters
            .iter()
            .map(|q| i128::from(q.food_stock))
            .sum()
    }

    /// Exact global food balance conservation drift in `i128` (must always be `0`).
    #[must_use]
    pub fn food_drift(&self) -> i128 {
        (self.total_food_stock() - self.initial_total_food_stock) - self.cumulative_food_produced
            + self.cumulative_food_consumed
            + self.cumulative_food_spoiled
    }

    /// Broadcasts a meme into `quarter`'s [`TownMedia`] bucket while preserving
    /// exact age metadata for deterministic `postcard` round-trips.
    pub fn broadcast_media(
        &mut self,
        quarter: usize,
        kind: MemeKind,
        outlet: OutletKind,
        edge: u32,
        headline: impl Into<String>,
    ) -> Option<u32> {
        let town = self.city.quarters.get(quarter)?.town;
        self.broadcast_meme_for_town(town, kind, outlet, edge, headline.into())
    }

    /// Projects unseen active memes for `quarter` into a zero-alloc [`AcousticRing`].
    pub fn collect_acoustics(&self, quarter: usize, out: &mut AcousticRing) -> usize {
        let Some(q) = self.city.quarters.get(quarter) else {
            out.clear();
            return 0;
        };
        emit_town_acoustics(&self.media, q.town, out)
    }

    /// Aggregates highest-priority unseen voice packets across all quarters into `out`.
    pub fn emit_regional_acoustics(&self, out: &mut AcousticRing) -> usize {
        out.clear();
        let mut visited_towns = BTreeSet::new();
        for q in &self.city.quarters {
            if !visited_towns.insert(q.town) {
                continue;
            }
            for meme in self.media.active_in(q.town) {
                if out.was_seen(meme.id) {
                    continue;
                }
                let _ = out.push_prioritized(AcousticBroadcast::from_meme(meme));
            }
        }
        out.len()
    }

    /// Computes a closed-loop [`CrowdAcousticProfile`] for `quarter` at `distance_m`.
    #[must_use]
    pub fn quarter_acoustic_profile(
        &self,
        quarter: usize,
        distance_m: f32,
    ) -> Option<CrowdAcousticProfile> {
        let q = self.city.quarters.get(quarter)?;
        let dual = self
            .culture_fields
            .get(quarter)
            .copied()
            .unwrap_or_default();
        let mean_cong = self.quarter_mean_congestion(quarter);
        let barge_ins = u32::try_from(self.media.barge_in_count(q.town)).unwrap_or(u32::MAX);
        Some(town_crowd_acoustic_profile(
            &dual,
            mean_cong,
            barge_ins,
            q.population,
            distance_m,
        ))
    }

    /// Samples live per-corridor congestion (`0.0..=1.0`) from a [`RoadGraph`] and [`MacroTraffic`].
    #[must_use]
    pub fn sample_traffic_congestion(
        &self,
        graph: &impl RoadGraph,
        traffic: &MacroTraffic,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.corridors.len());
        let q_count = self.city.quarters.len();
        let edge_count = graph.edge_count().min(traffic.edges.len());

        for c in &self.corridors {
            let from = usize::from(c.from_quarter);
            let to = usize::from(c.to_quarter);
            if from >= q_count || to >= q_count || edge_count == 0 {
                out.push(0.0);
                continue;
            }
            let town_a = self.city.quarters[from].town;
            let town_b = self.city.quarters[to].town;

            let mut cross_sum = 0.0_f64;
            let mut cross_cnt = 0usize;
            let mut local_sum = 0.0_f64;
            let mut local_cnt = 0usize;

            for (edge_idx, flow) in traffic.edges.iter().take(edge_count).enumerate() {
                let edge = edge_idx as u32;
                let et = graph.edge_town(edge);
                let cong_e = sanitize_unit(flow.congestion);
                let mut crossed_here = false;
                if et == town_a || et == town_b {
                    let other = if et == town_a { town_b } else { town_a };
                    for &nbr in graph.edge_neighbors(edge) {
                        let ni = nbr as usize;
                        if ni < edge_count && graph.edge_town(nbr) == other {
                            // Series crossing bottleneck is governed by the more congested endpoint.
                            let cong_n = sanitize_unit(traffic.edges[ni].congestion);
                            cross_sum += f64::from(cong_e.max(cong_n));
                            cross_cnt += 1;
                            crossed_here = true;
                        }
                    }
                    if !crossed_here {
                        local_sum += f64::from(cong_e);
                        local_cnt += 1;
                    }
                }
            }

            let sampled = if cross_cnt > 0 {
                sanitize_unit((cross_sum / cross_cnt as f64) as f32)
            } else if c.road_edge != u32::MAX && (c.road_edge as usize) < edge_count {
                sanitize_unit(traffic.edges[c.road_edge as usize].congestion)
            } else if local_cnt > 0 {
                sanitize_unit((local_sum / local_cnt as f64) as f32)
            } else {
                0.0
            };
            out.push(sampled);
        }
        out
    }

    /// Convenience step that samples live road congestion from [`MacroTraffic`] and advances one day.
    pub fn step_day_with_traffic(
        &mut self,
        graph: &impl RoadGraph,
        traffic: &MacroTraffic,
    ) -> WorldPulseReport {
        let congestion = self.sample_traffic_congestion(graph, traffic);
        self.step_day(&congestion)
    }

    /// Advances the entire connected region by one simulated day:
    /// 1. Global `i128` zero-sum inter-quarter trade clearing throttled by `corridor_congestion`.
    /// 2. Daily local [`TimeCrystalCity`] economic & food integration with exact balance accounting.
    /// 3. Integer-conserving migration waves carrying proportional household savings.
    /// 4. Cross-region [`TownMedia`] & [`DualCultureField`] contagion + stale mood decay.
    /// 5. Deterministic ranked [`WorldLead`] synthesis and FNV-1a checksum.
    pub fn step_day(&mut self, corridor_congestion: &[f32]) -> WorldPulseReport {
        self.day = self.day.saturating_add(1);
        let q_count = self.city.quarters.len();
        let c_count = self.corridors.len();

        let sanitized_cong: Vec<f32> = (0..c_count)
            .map(|ci| {
                corridor_congestion
                    .get(ci)
                    .copied()
                    .map_or(0.0, sanitize_unit)
            })
            .collect();
        self.last_corridor_congestion = sanitized_cong.clone();

        if q_count == 0 {
            self.decay_media_hours(DAILY_MEDIA_DECAY_HOURS);
            self.last_leads.clear();
            let checksum = self.checksum();
            return WorldPulseReport {
                day: self.day,
                quarter_count: 0,
                corridor_count: c_count,
                total_population: 0,
                delta_total_population: self.delta_total_population(),
                total_money_cents: self.total_money_cents(),
                cash_drift: self.cash_drift(),
                total_food_stock: self.total_food_stock(),
                food_produced_today: 0,
                food_consumed_today: 0,
                food_spoiled_today: 0,
                food_drift: self.food_drift(),
                trade: TradeClearingSummary::default(),
                migration: MigrationWaveSummary::default(),
                contagion: ContagionSummary::default(),
                quarter_snapshots: Vec::new(),
                leads: Vec::new(),
                checksum,
            };
        }

        // Phase A: Zero-sum inter-quarter food & cash trade clearing.
        let mut food_imported = vec![0_u32; q_count];
        let mut food_exported = vec![0_u32; q_count];
        let mut trade_opportunities: Vec<TradeArcOpportunity> = Vec::new();
        let trade = self.run_trade_clearing(
            &sanitized_cong,
            &mut food_imported,
            &mut food_exported,
            &mut trade_opportunities,
        );

        // Phase B: Local daily TimeCrystalCity production, consumption, wages & rent.
        let mut new_shortages_today = vec![0_u32; q_count];
        let mut food_produced_today = 0_i128;
        let mut food_consumed_today = 0_i128;
        let mut food_spoiled_today = 0_i128;

        for (qi, q) in self.city.quarters.iter_mut().enumerate() {
            if q.day == u32::MAX {
                continue;
            }
            let stock_before = i128::from(q.food_stock);
            let produced = i128::from(q.daily_food_produced);
            let demand = i128::from(q.population / 5);
            let avail = stock_before + produced;
            let consumed = avail.min(demand);
            let unclamped_after = avail - consumed;
            let clamped_after = unclamped_after.min(i128::from(u32::MAX));
            let spoiled = unclamped_after - clamped_after;
            let shortages_before = q.shortages;

            q.fast_forward(1, &[]);

            food_produced_today += produced;
            food_consumed_today += consumed;
            food_spoiled_today += spoiled;
            new_shortages_today[qi] = q.shortages.saturating_sub(shortages_before);
        }

        self.cumulative_food_produced += food_produced_today;
        self.cumulative_food_consumed += food_consumed_today;
        self.cumulative_food_spoiled += food_spoiled_today;

        // Compute pre-migration unrest & prosperity scores for migration pressure.
        let (pre_unrest, pre_prosperity) = self.compute_quarter_scores(&new_shortages_today);

        // Phase C: Integer-conserving migration waves carrying proportional household savings.
        let mut net_migration = vec![0_i64; q_count];
        let mut migration_arcs: Vec<MigrationArcRecord> = Vec::new();
        let migration = self.run_migration_waves(
            &sanitized_cong,
            &pre_unrest,
            &pre_prosperity,
            &mut net_migration,
            &mut migration_arcs,
        );

        // Recompute post-migration scores for media & lead accuracy.
        let (unrest, prosperity) = self.compute_quarter_scores(&new_shortages_today);

        // Phase D: Cross-region TownMedia & DualCultureField contagion + decay.
        let contagion = self.run_media_and_culture_contagion(
            &sanitized_cong,
            &new_shortages_today,
            &net_migration,
            &unrest,
            &prosperity,
        );

        // Phase E: Synthesize deterministic ranked WorldLeads & per-quarter snapshots.
        let mut quarter_snapshots = Vec::with_capacity(q_count);
        let mut barge_in_counts = vec![0_u32; q_count];
        for (qi, q) in self.city.quarters.iter().enumerate() {
            let dual = self.culture_fields[qi];
            let barge_ins = u32::try_from(self.media.barge_in_count(q.town)).unwrap_or(u32::MAX);
            barge_in_counts[qi] = barge_ins;
            let mean_cong = self.quarter_mean_congestion(qi);
            let acoustic =
                town_crowd_acoustic_profile(&dual, mean_cong, barge_ins, q.population, 25.0);
            let active_memes =
                u16::try_from(self.media.active_in(q.town).len()).unwrap_or(u16::MAX);
            quarter_snapshots.push(QuarterPulseSnapshot {
                quarter_index: u16::try_from(qi).unwrap_or(u16::MAX),
                town: q.town,
                day: q.day,
                population: q.population,
                food_stock: q.food_stock,
                daily_food_produced: q.daily_food_produced,
                households_cents: q.households_cents,
                merchants_cents: q.merchants_cents,
                shortages: q.shortages,
                incidents: q.incidents,
                food_imported: food_imported[qi],
                food_exported: food_exported[qi],
                net_migration: clamp_i64_to_i32(net_migration[qi]),
                active_memes,
                barge_in_count: u16::try_from(barge_ins).unwrap_or(u16::MAX),
                dual_culture_channels: dual.channels,
                ambient_db_spl: norm_zero_f32(acoustic.ambient_db_spl),
                unrest_score: unrest[qi],
                prosperity_score: prosperity[qi],
            });
        }

        let leads = self.synthesize_leads(
            &sanitized_cong,
            &new_shortages_today,
            &trade_opportunities,
            &migration_arcs,
            &unrest,
            &prosperity,
            &barge_in_counts,
        );
        self.last_leads = leads.clone();

        let checksum = self.checksum();
        WorldPulseReport {
            day: self.day,
            quarter_count: q_count,
            corridor_count: c_count,
            total_population: self.total_population(),
            delta_total_population: self.delta_total_population(),
            total_money_cents: self.total_money_cents(),
            cash_drift: self.cash_drift(),
            total_food_stock: self.total_food_stock(),
            food_produced_today,
            food_consumed_today,
            food_spoiled_today,
            food_drift: self.food_drift(),
            trade,
            migration,
            contagion,
            quarter_snapshots,
            leads,
            checksum,
        }
    }

    fn run_trade_clearing(
        &mut self,
        corridor_cong: &[f32],
        food_imported: &mut [u32],
        food_exported: &mut [u32],
        opportunities: &mut Vec<TradeArcOpportunity>,
    ) -> TradeClearingSummary {
        let q_count = self.city.quarters.len();
        let c_count = self.corridors.len();
        let cash_before = self.total_money_cents();
        let food_before = self.total_food_stock();

        let mut remaining_cap: Vec<u32> = self
            .corridors
            .iter()
            .zip(corridor_cong.iter().copied())
            .map(|(c, cong)| c.effective_food_capacity(cong))
            .collect();
        let mut active_corridor_flags = vec![false; c_count];
        let mut shipments = 0_u32;
        let mut total_food_shipped = 0_u64;
        let mut total_value_cents = 0_i128;
        let mut highest_unit_price_cents = 0_i64;

        // Run up to 2 deterministic clearing passes so multi-hop supply chains relay cleanly.
        for _pass in 0..2 {
            let mut arcs: Vec<TradeCandidate> = Vec::new();
            for (ci, c) in self.corridors.iter().enumerate() {
                if remaining_cap[ci] == 0 {
                    continue;
                }
                let a = usize::from(c.from_quarter);
                let b = usize::from(c.to_quarter);
                if a >= q_count || b >= q_count || a == b {
                    continue;
                }
                Self::push_trade_candidate(&self.city.quarters, ci, a, b, &mut arcs);
                if c.bidirectional {
                    Self::push_trade_candidate(&self.city.quarters, ci, b, a, &mut arcs);
                }
            }
            if arcs.is_empty() {
                break;
            }
            // Highest importer urgency first, then largest exporter surplus, then deterministic indices.
            arcs.sort_by(|x, y| {
                y.urgency_bps
                    .cmp(&x.urgency_bps)
                    .then_with(|| y.surplus.cmp(&x.surplus))
                    .then_with(|| x.corridor_index.cmp(&y.corridor_index))
                    .then_with(|| x.src.cmp(&y.src))
                    .then_with(|| x.dst.cmp(&y.dst))
            });

            let mut moved_in_pass = false;
            for cand in arcs {
                let ci = cand.corridor_index;
                let src = cand.src;
                let dst = cand.dst;
                let cap = remaining_cap[ci];
                if cap == 0 {
                    continue;
                }
                let surplus = exportable_surplus(&self.city.quarters[src]);
                let deficit = import_deficit(&self.city.quarters[dst]);
                if surplus == 0 || deficit == 0 {
                    continue;
                }

                let cong = corridor_cong[ci];
                let unit_price = dynamic_food_price_cents(
                    &self.city.quarters[src],
                    &self.city.quarters[dst],
                    cong,
                );
                let desired_qty = surplus.min(deficit).min(cap);

                let dst_q = self.city.quarters[dst];
                let src_q = self.city.quarters[src];
                let dst_food_room = u32::MAX.saturating_sub(dst_q.food_stock);
                let daily_need_dst = dst_q.population / 5;
                let is_famine = dst_q.food_stock < daily_need_dst;

                let src_recv_cap = (i128::from(i64::MAX) - i128::from(src_q.merchants_cents))
                    .clamp(0, i128::from(i64::MAX));
                let dst_merch_avail = i128::from(dst_q.merchants_cents.max(0));
                let dst_house_avail = if is_famine {
                    i128::from(dst_q.households_cents.max(0))
                } else {
                    0_i128
                };
                let max_budget = dst_merch_avail
                    .saturating_add(dst_house_avail)
                    .min(src_recv_cap);
                let max_affordable_qty =
                    (max_budget / i128::from(unit_price)).min(i128::from(u32::MAX)) as u32;

                let qty = desired_qty
                    .min(dst_food_room)
                    .min(max_affordable_qty)
                    .min(src_q.food_stock);

                if qty > 0 {
                    let total_cost = i128::from(qty) * i128::from(unit_price);
                    let from_merch = total_cost.min(dst_merch_avail) as i64;
                    let from_house = (total_cost - i128::from(from_merch)) as i64;
                    let credit = total_cost as i64;

                    self.city.quarters[dst].merchants_cents -= from_merch;
                    self.city.quarters[dst].households_cents -= from_house;
                    self.city.quarters[src].merchants_cents += credit;
                    self.city.quarters[src].food_stock -= qty;
                    self.city.quarters[dst].food_stock += qty;

                    remaining_cap[ci] -= qty;
                    active_corridor_flags[ci] = true;
                    shipments = shipments.saturating_add(1);
                    total_food_shipped = total_food_shipped.saturating_add(u64::from(qty));
                    total_value_cents += total_cost;
                    highest_unit_price_cents = highest_unit_price_cents.max(unit_price);
                    food_exported[src] = food_exported[src].saturating_add(qty);
                    food_imported[dst] = food_imported[dst].saturating_add(qty);
                    moved_in_pass = true;

                    opportunities.push(TradeArcOpportunity {
                        corridor_index: ci,
                        src,
                        dst,
                        volume: qty,
                        unit_price_cents: unit_price,
                        estimated_value_cents: clamp_i128_to_i64(total_cost),
                    });
                }
            }
            if !moved_in_pass {
                break;
            }
        }

        // Also record unmet profitable trade opportunities across partially open corridors.
        for (ci, c) in self.corridors.iter().enumerate() {
            if RegionCorridor::openness(corridor_cong[ci]) <= 0.0 {
                continue;
            }
            let a = usize::from(c.from_quarter);
            let b = usize::from(c.to_quarter);
            if a >= q_count || b >= q_count || a == b {
                continue;
            }
            let pairs: [(usize, usize); 2] = [(a, b), (b, a)];
            let pair_count = if c.bidirectional { 2 } else { 1 };
            for &(src, dst) in &pairs[..pair_count] {
                let unmet = import_deficit(&self.city.quarters[dst])
                    .min(exportable_surplus(&self.city.quarters[src]));
                if unmet >= 20 {
                    let price = dynamic_food_price_cents(
                        &self.city.quarters[src],
                        &self.city.quarters[dst],
                        corridor_cong[ci],
                    );
                    if price > BASE_FOOD_PRICE_CENTS {
                        let est = clamp_i128_to_i64(i128::from(unmet) * i128::from(price));
                        opportunities.push(TradeArcOpportunity {
                            corridor_index: ci,
                            src,
                            dst,
                            volume: unmet,
                            unit_price_cents: price,
                            estimated_value_cents: est,
                        });
                    }
                }
            }
        }

        let active_corridors = active_corridor_flags.iter().filter(|&&f| f).count() as u32;
        TradeClearingSummary {
            active_corridors,
            shipments,
            total_food_shipped,
            total_value_cents,
            highest_unit_price_cents,
            trade_cash_drift: self.total_money_cents() - cash_before,
            trade_food_drift: self.total_food_stock() - food_before,
        }
    }

    fn push_trade_candidate(
        quarters: &[TimeCrystalQuarter],
        corridor_index: usize,
        src: usize,
        dst: usize,
        arcs: &mut Vec<TradeCandidate>,
    ) {
        let surplus = exportable_surplus(&quarters[src]);
        let deficit = import_deficit(&quarters[dst]);
        if surplus == 0 || deficit == 0 {
            return;
        }
        let daily_need = u64::from(quarters[dst].population / 5).max(1);
        let urgency_bps = u64::from(deficit)
            .saturating_mul(10_000)
            .checked_div(daily_need)
            .unwrap_or(0);
        arcs.push(TradeCandidate {
            urgency_bps,
            surplus,
            corridor_index,
            src,
            dst,
        });
    }

    fn run_migration_waves(
        &mut self,
        corridor_cong: &[f32],
        unrest: &[f32],
        prosperity: &[f32],
        net_migration: &mut [i64],
        records: &mut Vec<MigrationArcRecord>,
    ) -> MigrationWaveSummary {
        let q_count = self.city.quarters.len();
        let c_count = self.corridors.len();
        let pop_before = self.total_population();
        let cash_before = self.total_money_cents();

        let mut remaining_cap: Vec<u32> = self
            .corridors
            .iter()
            .zip(corridor_cong.iter().copied())
            .map(|(c, cong)| c.effective_migration_capacity(cong))
            .collect();
        let mut max_outflow: Vec<u32> = self
            .city
            .quarters
            .iter()
            .map(|q| {
                if q.population == 0 {
                    0
                } else {
                    (q.population / 10).max(1)
                }
            })
            .collect();

        // Candidate directed migration arcs sorted by push-pull gradient descending.
        let mut candidates: Vec<MigrationCandidate> = Vec::new();
        for (ci, c) in self.corridors.iter().enumerate() {
            if remaining_cap[ci] == 0 {
                continue;
            }
            let a = usize::from(c.from_quarter);
            let b = usize::from(c.to_quarter);
            if a >= q_count || b >= q_count || a == b {
                continue;
            }
            Self::push_migration_candidate(unrest, prosperity, ci, a, b, &mut candidates);
            if c.bidirectional {
                Self::push_migration_candidate(unrest, prosperity, ci, b, a, &mut candidates);
            }
        }
        candidates.sort_by(|x, y| {
            y.gradient_bps
                .cmp(&x.gradient_bps)
                .then_with(|| x.corridor_index.cmp(&y.corridor_index))
                .then_with(|| x.src.cmp(&y.src))
                .then_with(|| x.dst.cmp(&y.dst))
        });

        let mut active_corridor_flags = vec![false; c_count];
        let mut total_migrants = 0_u64;
        let mut savings_transferred_cents = 0_i128;

        for cand in candidates {
            let gradient_bps = cand.gradient_bps;
            let ci = cand.corridor_index;
            let src = cand.src;
            let dst = cand.dst;
            let cap = remaining_cap[ci];
            let out_budget = max_outflow[src];
            let src_pop = self.city.quarters[src].population;
            if cap == 0 || out_budget == 0 || src_pop == 0 {
                continue;
            }
            let dst_pop = self.city.quarters[dst].population;
            let dst_pop_room = u32::MAX.saturating_sub(dst_pop);
            if dst_pop_room == 0 {
                continue;
            }
            let gradient = f64::from(gradient_bps) / 10_000.0;
            let scaled = (f64::from(src_pop) * 0.06 * gradient).round() as u32;
            let desired = if scaled == 0 && src_pop >= 5 {
                1
            } else {
                scaled
            };
            let migrants = desired
                .min(cap)
                .min(out_budget)
                .min(dst_pop_room)
                .min(src_pop);
            if migrants == 0 {
                continue;
            }

            // Proportional household savings transfer strictly conserved in i128.
            let src_house_pos = i128::from(self.city.quarters[src].households_cents.max(0));
            let raw_savings = (src_house_pos * i128::from(migrants)) / i128::from(src_pop);
            let dst_recv_cap = (i128::from(i64::MAX)
                - i128::from(self.city.quarters[dst].households_cents))
            .clamp(0, i128::from(i64::MAX));
            let savings = raw_savings.min(dst_recv_cap) as i64;

            self.city.quarters[src].population -= migrants;
            self.city.quarters[dst].population += migrants;
            self.city.quarters[src].households_cents -= savings;
            self.city.quarters[dst].households_cents += savings;

            remaining_cap[ci] -= migrants;
            max_outflow[src] -= migrants;
            active_corridor_flags[ci] = true;
            net_migration[src] -= i64::from(migrants);
            net_migration[dst] += i64::from(migrants);
            total_migrants = total_migrants.saturating_add(u64::from(migrants));
            savings_transferred_cents += i128::from(savings);

            records.push(MigrationArcRecord {
                corridor_index: ci,
                src,
                dst,
                migrants,
                savings_cents: savings,
            });
        }

        let active_corridors = active_corridor_flags.iter().filter(|&&f| f).count() as u32;
        let delta_pop =
            clamp_i128_to_i64(i128::from(self.total_population()) - i128::from(pop_before));
        MigrationWaveSummary {
            active_corridors,
            total_migrants,
            savings_transferred_cents,
            delta_total_population: delta_pop,
            migration_cash_drift: self.total_money_cents() - cash_before,
        }
    }

    fn push_migration_candidate(
        unrest: &[f32],
        prosperity: &[f32],
        corridor_index: usize,
        src: usize,
        dst: usize,
        out: &mut Vec<MigrationCandidate>,
    ) {
        let u_src = unrest[src];
        let p_diff = prosperity[dst] - prosperity[src];
        if u_src < 0.30 || p_diff < 0.12 {
            return;
        }
        let gradient = (f64::from(u_src) * 0.65 + f64::from(p_diff) * 0.70).clamp(0.0, 1.0);
        let gradient_bps = (gradient * 10_000.0).round() as u32;
        if gradient_bps > 0 {
            out.push(MigrationCandidate {
                gradient_bps,
                corridor_index,
                src,
                dst,
            });
        }
    }

    fn run_media_and_culture_contagion(
        &mut self,
        corridor_cong: &[f32],
        new_shortages_today: &[u32],
        net_migration: &[i64],
        unrest: &[f32],
        prosperity: &[f32],
    ) -> ContagionSummary {
        let q_count = self.city.quarters.len();

        // 1. Decay stale memes cleanly before emitting today's news.
        self.decay_media_hours(DAILY_MEDIA_DECAY_HOURS);

        // 2. Emit local breaking alerts & reality-check contradictions based on physical state.
        let mut local_alerts_emitted = 0_u32;
        for qi in 0..q_count {
            let q = self.city.quarters[qi];
            let town = q.town;
            let daily_need = q.population / 5;
            let in_food_crisis =
                new_shortages_today[qi] > 0 || (daily_need > 0 && q.food_stock < daily_need);

            if in_food_crisis {
                // Reality-check optimistic ads/cultural boasts during a famine to drive authentic backlash.
                let mismatch_ids: Vec<u32> = self
                    .media
                    .active_in(town)
                    .iter()
                    .filter(|m| matches!(m.kind, MemeKind::ProductAd | MemeKind::Cultural))
                    .map(|m| m.id)
                    .collect();
                for id in mismatch_ids {
                    let _ = self.media.apply_reality_check(id, 0.85);
                }
                let rep_edge = self.quarter_rep_edge(qi);
                let headline = format!(
                    "Q{qi} supply alert: {} crates left for {} citizens",
                    q.food_stock, q.population
                );
                if self
                    .broadcast_meme_for_town(
                        town,
                        MemeKind::SupplyAlert,
                        OutletKind::Radio,
                        rep_edge,
                        headline,
                    )
                    .is_some()
                {
                    local_alerts_emitted = local_alerts_emitted.saturating_add(1);
                }
            } else if daily_need > 0
                && u64::from(q.food_stock)
                    >= u64::from(daily_need).saturating_mul(u64::from(TARGET_FOOD_RESERVE_DAYS))
            {
                // Debunk outdated supply panic once shelves are solidly restocked.
                let stale_alerts: Vec<u32> = self
                    .media
                    .active_in(town)
                    .iter()
                    .filter(|m| m.kind == MemeKind::SupplyAlert && m.sentiment >= 0.0)
                    .map(|m| m.id)
                    .collect();
                for id in stale_alerts {
                    let _ = self.media.apply_reality_check(id, 0.85);
                }
            }

            if unrest[qi] >= 0.55 {
                let headline = format!(
                    "Unrest rumors sweeping Q{qi} (pressure {}%)",
                    (f64::from(unrest[qi]) * 100.0).round() as u32
                );
                if self
                    .broadcast_meme_for_town(
                        town,
                        MemeKind::Rumor,
                        OutletKind::Eristagram,
                        u32::MAX,
                        headline,
                    )
                    .is_some()
                {
                    local_alerts_emitted = local_alerts_emitted.saturating_add(1);
                }
            }

            if net_migration[qi].abs() >= 5 {
                let headline = format!(
                    "Migration wave in Q{qi}: {:+} residents today",
                    net_migration[qi]
                );
                if self
                    .broadcast_meme_for_town(
                        town,
                        MemeKind::News,
                        OutletKind::Newspaper,
                        u32::MAX,
                        headline,
                    )
                    .is_some()
                {
                    local_alerts_emitted = local_alerts_emitted.saturating_add(1);
                }
            }

            if prosperity[qi] >= 0.68 && unrest[qi] <= 0.20 && q.population > 0 {
                let headline = format!("Cultural boom in Q{qi}: festivals & packed plazas");
                if self
                    .broadcast_meme_for_town(
                        town,
                        MemeKind::Cultural,
                        OutletKind::Eristagram,
                        u32::MAX,
                        headline,
                    )
                    .is_some()
                {
                    local_alerts_emitted = local_alerts_emitted.saturating_add(1);
                }
            }
        }

        // Emit traffic blockade alerts on heavily congested corridors.
        for ci in 0..self.corridors.len() {
            let c = self.corridors[ci];
            let cong = corridor_cong[ci];
            if cong < BLOCKADE_CONGESTION_THRESHOLD {
                continue;
            }
            let a = usize::from(c.from_quarter);
            let b = usize::from(c.to_quarter);
            if a >= q_count || b >= q_count || a == b {
                continue;
            }
            let pct = (f64::from(cong) * 100.0).round() as u32;
            let headline = format!("Corridor Q{a}-Q{b} gridlocked at {pct}% congestion");
            for qi in [a, b] {
                let town = self.city.quarters[qi].town;
                if self
                    .broadcast_meme_for_town(
                        town,
                        MemeKind::TrafficAlert,
                        OutletKind::Radio,
                        c.road_edge,
                        headline.clone(),
                    )
                    .is_some()
                {
                    local_alerts_emitted = local_alerts_emitted.saturating_add(1);
                }
            }
        }

        // 3. Snapshot top high-salience stories per quarter BEFORE cross-region propagation
        //    so a rumor moves one hop per day (never teleports across the whole graph).
        let mut source_stories: Vec<Vec<(MemeKind, f32, String)>> = Vec::with_capacity(q_count);
        for q in &self.city.quarters {
            let picked: Vec<(MemeKind, f32, String)> = self
                .media
                .active_in(q.town)
                .iter()
                .filter(|m| {
                    m.freshness.is_finite()
                        && m.freshness >= 0.45
                        && (m.kind.is_interrupt() || m.sentiment.abs() >= 0.55)
                })
                .take(2)
                .map(|m| (m.kind, m.freshness, m.headline.clone()))
                .collect();
            source_stories.push(picked);
        }

        // Propagate stories across open corridors scaled by corridor openness & distance.
        let mut memes_propagated = 0_u32;
        let mut openness_sum = 0.0_f64;
        let mut valid_corridors = 0usize;

        for ci in 0..self.corridors.len() {
            let c = self.corridors[ci];
            let a = usize::from(c.from_quarter);
            let b = usize::from(c.to_quarter);
            if a >= q_count || b >= q_count || a == b {
                continue;
            }
            let open = RegionCorridor::openness(corridor_cong[ci]);
            openness_sum += f64::from(open);
            valid_corridors += 1;

            if open < CONTAGION_MIN_OPENNESS {
                continue;
            }
            let dist_scale = (250.0 / sanitize_distance_m(c.distance_m)).clamp(0.35, 1.0);
            let attenuation = (open * dist_scale).clamp(0.0, 1.0);
            let pairs: [(usize, usize); 2] = [(a, b), (b, a)];
            let pair_count = if c.bidirectional { 2 } else { 1 };

            for &(src, dst) in &pairs[..pair_count] {
                let src_town = self.city.quarters[src].town;
                let dst_town = self.city.quarters[dst].town;
                if src_town == dst_town {
                    continue;
                }
                for (kind, freshness, headline) in &source_stories[src] {
                    if freshness * attenuation < 0.30 {
                        continue;
                    }
                    let (origin, body) =
                        parse_wire_headline(headline).unwrap_or((src, headline.as_str()));
                    if origin == dst {
                        continue;
                    }
                    let outlet = if kind.is_interrupt() {
                        OutletKind::Radio
                    } else {
                        OutletKind::Eristagram
                    };
                    let relayed =
                        truncate_utf8(format!("Wire Q{origin}: {body}"), MAX_HEADLINE_BYTES);
                    let already_present = self.media.active_in(dst_town).iter().any(|m| {
                        m.kind == *kind
                            && (m.headline == relayed
                                || parse_wire_headline(&m.headline)
                                    .map_or(m.headline.as_str(), |(_, b)| b)
                                    == body)
                    });
                    if already_present {
                        continue;
                    }
                    if self
                        .broadcast_meme_for_town(dst_town, *kind, outlet, c.road_edge, relayed)
                        .is_some()
                    {
                        memes_propagated = memes_propagated.saturating_add(1);
                    }
                }
            }
        }

        // 4. Project live DualCultureField per quarter, decay stale mood, and diffuse across open corridors.
        let live_duals: Vec<DualCultureField> = self
            .city
            .quarters
            .iter()
            .map(|q| sanitize_dual_culture(DualCultureField::from_town(&self.media, q.town)))
            .collect();

        let mut neighbor_acc = vec![[0.0_f64; DUAL_CULTURE_LANES]; q_count];
        let mut neighbor_weight = vec![0.0_f64; q_count];

        for (ci, c) in self.corridors.iter().enumerate() {
            let a = usize::from(c.from_quarter);
            let b = usize::from(c.to_quarter);
            if a >= q_count || b >= q_count || a == b {
                continue;
            }
            let open = f64::from(RegionCorridor::openness(corridor_cong[ci]));
            if open <= 0.0 {
                continue;
            }
            let pairs: [(usize, usize); 2] = [(a, b), (b, a)];
            let pair_count = if c.bidirectional { 2 } else { 1 };
            for &(src, dst) in &pairs[..pair_count] {
                for (acc, &ch) in neighbor_acc[dst].iter_mut().zip(&live_duals[src].channels) {
                    *acc += f64::from(ch) * open;
                }
                neighbor_weight[dst] += open;
            }
        }

        let mut max_interrupt_pressure = 0.0_f32;
        for qi in 0..q_count {
            let prev = self.culture_fields[qi];
            let live = live_duals[qi];
            let nw = neighbor_weight[qi];
            let mut blended = [0.0_f32; DUAL_CULTURE_LANES];
            for lane in 0..DUAL_CULTURE_LANES {
                let decayed_prev = f64::from(prev.channels[lane]) * 0.35;
                let local_live = f64::from(live.channels[lane]) * 0.65;
                let val = if nw > 0.0 {
                    let nbr_avg = neighbor_acc[qi][lane] / nw;
                    let diff_w = (0.20 * nw.min(1.0)).min(0.20);
                    (decayed_prev + local_live) * (1.0 - diff_w) + nbr_avg * diff_w
                } else {
                    decayed_prev + local_live
                };
                blended[lane] = val as f32;
            }
            let clean = sanitize_dual_culture(DualCultureField { channels: blended });
            self.culture_fields[qi] = clean;
            max_interrupt_pressure = max_interrupt_pressure.max(clean.interrupt_ratio());
        }

        let mean_corridor_openness = if valid_corridors > 0 {
            sanitize_unit((openness_sum / valid_corridors as f64) as f32)
        } else {
            0.0
        };

        ContagionSummary {
            local_alerts_emitted,
            memes_propagated,
            mean_corridor_openness,
            max_interrupt_pressure: sanitize_unit(max_interrupt_pressure),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn synthesize_leads(
        &self,
        corridor_cong: &[f32],
        new_shortages_today: &[u32],
        trade_opportunities: &[TradeArcOpportunity],
        migration_arcs: &[MigrationArcRecord],
        unrest: &[f32],
        prosperity: &[f32],
        barge_in_counts: &[u32],
    ) -> Vec<WorldLead> {
        let q_count = self.city.quarters.len();
        let mut leads: Vec<WorldLead> = Vec::new();

        // 1. SupplyCrisis, CivicUnrest, CulturalBoom per quarter.
        for (qi, q) in self.city.quarters.iter().enumerate() {
            let qi_u16 = u16::try_from(qi).unwrap_or(u16::MAX);
            let daily_need = q.population / 5;
            let in_crisis =
                new_shortages_today[qi] > 0 || (daily_need > 0 && q.food_stock < daily_need);
            if in_crisis {
                let deficit = import_deficit(q).max(daily_need);
                let ratio = if daily_need > 0 {
                    (1.0 - (f64::from(q.food_stock) / f64::from(daily_need)).min(1.0))
                        .clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let sev = (55.0 + f64::from(new_shortages_today[qi].min(2)) * 18.0 + ratio * 27.0)
                    .round()
                    .clamp(35.0, 100.0) as u8;
                let impact =
                    clamp_i128_to_i64(i128::from(deficit) * i128::from(BASE_FOOD_PRICE_CENTS))
                        .max(0);
                leads.push(WorldLead {
                    day: self.day,
                    kind: LeadKind::SupplyCrisis,
                    primary_quarter: qi_u16,
                    secondary_quarter: None,
                    corridor_index: None,
                    severity: sev,
                    estimated_impact_cents: impact,
                    headline: truncate_utf8(
                        format!(
                            "Supply crisis in Q{qi}: {} crates left ({} needed/day)",
                            q.food_stock, daily_need
                        ),
                        MAX_HEADLINE_BYTES,
                    ),
                });
            }

            if unrest[qi] >= 0.48 || barge_in_counts[qi] >= 2 {
                let sev = (f64::from(unrest[qi]) * 85.0
                    + f64::from(barge_in_counts[qi].min(3)) * 5.0)
                    .round()
                    .clamp(35.0, 100.0) as u8;
                let impact = i64::from(q.population).saturating_mul(25).max(0);
                leads.push(WorldLead {
                    day: self.day,
                    kind: LeadKind::CivicUnrest,
                    primary_quarter: qi_u16,
                    secondary_quarter: None,
                    corridor_index: None,
                    severity: sev,
                    estimated_impact_cents: impact,
                    headline: truncate_utf8(
                        format!(
                            "Civic unrest rising in Q{qi} (index {}%, {} live alerts)",
                            (f64::from(unrest[qi]) * 100.0).round() as u32,
                            barge_in_counts[qi]
                        ),
                        MAX_HEADLINE_BYTES,
                    ),
                });
            }

            let dual = self.culture_fields[qi];
            if prosperity[qi] >= 0.65
                && unrest[qi] <= 0.25
                && q.population > 0
                && (dual.channels[3] >= 0.05
                    || u64::from(q.food_stock) >= u64::from(daily_need).saturating_mul(4))
            {
                let sev = (f64::from(prosperity[qi]) * 60.0 + f64::from(dual.channels[3]) * 30.0)
                    .round()
                    .clamp(15.0, 85.0) as u8;
                let impact = i64::from(q.population).saturating_mul(40).max(0);
                leads.push(WorldLead {
                    day: self.day,
                    kind: LeadKind::CulturalBoom,
                    primary_quarter: qi_u16,
                    secondary_quarter: None,
                    corridor_index: None,
                    severity: sev,
                    estimated_impact_cents: impact,
                    headline: truncate_utf8(
                        format!(
                            "Cultural boom in Q{qi}: thriving plazas & {}% prosperity",
                            (f64::from(prosperity[qi]) * 100.0).round() as u32
                        ),
                        MAX_HEADLINE_BYTES,
                    ),
                });
            }
        }

        // 2. CorridorBlockade leads.
        for (ci, c) in self.corridors.iter().enumerate() {
            let cong = corridor_cong[ci];
            if cong < BLOCKADE_CONGESTION_THRESHOLD {
                continue;
            }
            let a = usize::from(c.from_quarter);
            let b = usize::from(c.to_quarter);
            if a >= q_count || b >= q_count || a == b {
                continue;
            }
            let blocked_crates = c
                .max_food_per_day
                .saturating_sub(c.effective_food_capacity(cong));
            let sev = (60.0 + (f64::from(cong) - f64::from(BLOCKADE_CONGESTION_THRESHOLD)) * 160.0)
                .round()
                .clamp(60.0, 100.0) as u8;
            let impact =
                clamp_i128_to_i64(i128::from(blocked_crates) * i128::from(BASE_FOOD_PRICE_CENTS))
                    .max(0);
            leads.push(WorldLead {
                day: self.day,
                kind: LeadKind::CorridorBlockade,
                primary_quarter: c.from_quarter,
                secondary_quarter: Some(c.to_quarter),
                corridor_index: u16::try_from(ci).ok(),
                severity: sev,
                estimated_impact_cents: impact,
                headline: truncate_utf8(
                    format!(
                        "Corridor Q{a}-Q{b} blockaded ({}% congestion, {blocked_crates} crates stalled)",
                        (f64::from(cong) * 100.0).round() as u32
                    ),
                    MAX_HEADLINE_BYTES,
                ),
            });
        }

        // 3. TradeOpportunity leads (deduplicated per directed corridor arc by max value).
        let mut best_trade: BTreeMap<(usize, usize, usize), TradeArcOpportunity> = BTreeMap::new();
        for &opp in trade_opportunities {
            let key = (opp.corridor_index, opp.src, opp.dst);
            match best_trade.get_mut(&key) {
                Some(existing) if opp.estimated_value_cents > existing.estimated_value_cents => {
                    *existing = opp;
                }
                None => {
                    best_trade.insert(key, opp);
                }
                _ => {}
            }
        }
        for opp in best_trade.into_values() {
            let margin_bps = ((opp.unit_price_cents - MIN_FOOD_PRICE_CENTS).max(0) * 100)
                / (MAX_FOOD_PRICE_CENTS - MIN_FOOD_PRICE_CENTS).max(1);
            let vol_score = (u64::from(opp.volume).min(500) * 40 / 500) as i64;
            let sev = (20 + (margin_bps * 45) / 100 + vol_score).clamp(20, 92) as u8;
            leads.push(WorldLead {
                day: self.day,
                kind: LeadKind::TradeOpportunity,
                primary_quarter: u16::try_from(opp.src).unwrap_or(u16::MAX),
                secondary_quarter: Some(u16::try_from(opp.dst).unwrap_or(u16::MAX)),
                corridor_index: u16::try_from(opp.corridor_index).ok(),
                severity: sev,
                estimated_impact_cents: opp.estimated_value_cents.max(0),
                headline: truncate_utf8(
                    format!(
                        "Trade opportunity Q{}->Q{}: {} crates at {}c/crate",
                        opp.src, opp.dst, opp.volume, opp.unit_price_cents
                    ),
                    MAX_HEADLINE_BYTES,
                ),
            });
        }

        // 4. MigrationWave leads.
        for rec in migration_arcs {
            let sev = (25 + (u64::from(rec.migrants).min(500) * 70 / 500)).clamp(20, 95) as u8;
            leads.push(WorldLead {
                day: self.day,
                kind: LeadKind::MigrationWave,
                primary_quarter: u16::try_from(rec.src).unwrap_or(u16::MAX),
                secondary_quarter: Some(u16::try_from(rec.dst).unwrap_or(u16::MAX)),
                corridor_index: u16::try_from(rec.corridor_index).ok(),
                severity: sev,
                estimated_impact_cents: rec.savings_cents.max(0),
                headline: truncate_utf8(
                    format!(
                        "Migration wave: {} citizens moving Q{}->Q{}",
                        rec.migrants, rec.src, rec.dst
                    ),
                    MAX_HEADLINE_BYTES,
                ),
            });
        }

        // Deterministic total order: severity DESC, impact DESC, kind ASC, quarters/corridor ASC.
        leads.sort_by(|a, b| {
            b.severity
                .cmp(&a.severity)
                .then_with(|| b.estimated_impact_cents.cmp(&a.estimated_impact_cents))
                .then_with(|| a.kind.cmp(&b.kind))
                .then_with(|| a.primary_quarter.cmp(&b.primary_quarter))
                .then_with(|| a.secondary_quarter.cmp(&b.secondary_quarter))
                .then_with(|| a.corridor_index.cmp(&b.corridor_index))
                .then_with(|| a.headline.cmp(&b.headline))
        });
        leads.truncate(MAX_WORLD_LEADS);
        leads
    }

    fn compute_quarter_scores(&self, new_shortages_today: &[u32]) -> (Vec<f32>, Vec<f32>) {
        let q_count = self.city.quarters.len();
        let mut unrest = Vec::with_capacity(q_count);
        let mut prosperity = Vec::with_capacity(q_count);

        for (qi, q) in self.city.quarters.iter().enumerate() {
            let dual = self.culture_fields[qi];
            let daily_need = q.population / 5;
            let food_stress = if daily_need == 0 {
                0.0
            } else {
                let days_cover = f64::from(q.food_stock) / f64::from(daily_need);
                let stock_stress = (3.0 - days_cover.min(3.0)) / 3.0;
                let shortage_bump = if new_shortages_today[qi] > 0 {
                    0.45
                } else {
                    f64::from(q.shortages.min(10)) / 25.0
                };
                (stock_stress * 0.65 + shortage_bump).clamp(0.0, 1.0)
            };
            let backlash = f64::from((-dual.channels[4]).clamp(0.0, 1.0));
            let interrupt = f64::from(dual.interrupt_ratio());

            let u_val = (0.55 * food_stress + 0.25 * backlash + 0.20 * interrupt).clamp(0.0, 1.0);
            let per_capita_savings = if q.population > 0 {
                i128::from(q.households_cents.max(0)) / i128::from(q.population)
            } else {
                0
            };
            let savings_factor = (per_capita_savings as f64 / 5_000.0).clamp(0.0, 1.0);
            let wage_health = if q.daily_wages_cents >= q.daily_rent_cents {
                1.0
            } else {
                0.4
            };
            let p_val = ((0.50 * (1.0 - food_stress) + 0.30 * savings_factor + 0.20 * wage_health)
                * (1.0 - 0.50 * backlash))
                .clamp(0.0, 1.0);

            unrest.push(norm_zero_f32(u_val as f32));
            prosperity.push(norm_zero_f32(p_val as f32));
        }

        (unrest, prosperity)
    }

    fn quarter_mean_congestion(&self, quarter: usize) -> f32 {
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for (ci, c) in self.corridors.iter().enumerate() {
            if usize::from(c.from_quarter) == quarter || usize::from(c.to_quarter) == quarter {
                let cong = self
                    .last_corridor_congestion
                    .get(ci)
                    .copied()
                    .unwrap_or(0.0);
                sum += f64::from(sanitize_unit(cong));
                cnt += 1;
            }
        }
        if cnt > 0 {
            sanitize_unit((sum / cnt as f64) as f32)
        } else {
            0.0
        }
    }

    fn quarter_rep_edge(&self, quarter: usize) -> u32 {
        for c in &self.corridors {
            if (usize::from(c.from_quarter) == quarter || usize::from(c.to_quarter) == quarter)
                && c.road_edge != u32::MAX
            {
                return c.road_edge;
            }
        }
        u32::MAX
    }

    fn broadcast_meme_for_town(
        &mut self,
        town: u16,
        kind: MemeKind,
        outlet: OutletKind,
        edge: u32,
        headline: String,
    ) -> Option<u32> {
        let clean = truncate_utf8(headline, MAX_HEADLINE_BYTES);
        let id = self.media.broadcast(town, kind, outlet, edge, clean)?;
        self.media_ages.insert(id, 0);
        self.prune_media_ages();
        Some(id)
    }

    fn decay_media_hours(&mut self, hours: u8) {
        if hours == 0 {
            return;
        }
        for _ in 0..hours {
            self.media.decay_hour();
        }
        for age in self.media_ages.values_mut() {
            *age = age.saturating_add(u16::from(hours));
        }
        self.prune_media_ages();
    }

    fn prune_media_ages(&mut self) {
        let mut live_ids = BTreeSet::new();
        for (_, list) in self.media.towns() {
            for m in list {
                live_ids.insert(m.id);
            }
        }
        self.media_ages.retain(|id, _| live_ids.contains(id));
    }

    /// Deterministic FNV-1a 64-bit checksum over the full semantic state of this [`WorldPulse`].
    ///
    /// Preserved bit-for-bit across `postcard` serialization round-trips.
    #[must_use]
    pub fn checksum(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        fnv1a_mix(&mut h, &self.seed.to_le_bytes());
        fnv1a_mix(&mut h, &self.day.to_le_bytes());
        fnv1a_mix(&mut h, &self.initial_total_cents.to_le_bytes());
        fnv1a_mix(&mut h, &self.initial_total_population.to_le_bytes());
        fnv1a_mix(&mut h, &self.initial_total_food_stock.to_le_bytes());
        fnv1a_mix(&mut h, &self.cumulative_food_produced.to_le_bytes());
        fnv1a_mix(&mut h, &self.cumulative_food_consumed.to_le_bytes());
        fnv1a_mix(&mut h, &self.cumulative_food_spoiled.to_le_bytes());

        fnv1a_mix(&mut h, &(self.city.quarters.len() as u64).to_le_bytes());
        for q in &self.city.quarters {
            fnv1a_mix(&mut h, &q.town.to_le_bytes());
            fnv1a_mix(&mut h, &q.population.to_le_bytes());
            fnv1a_mix(&mut h, &q.day.to_le_bytes());
            fnv1a_mix(&mut h, &q.food_stock.to_le_bytes());
            fnv1a_mix(&mut h, &q.daily_food_produced.to_le_bytes());
            fnv1a_mix(&mut h, &q.daily_wages_cents.to_le_bytes());
            fnv1a_mix(&mut h, &q.daily_rent_cents.to_le_bytes());
            fnv1a_mix(&mut h, &q.households_cents.to_le_bytes());
            fnv1a_mix(&mut h, &q.merchants_cents.to_le_bytes());
            fnv1a_mix(&mut h, &q.incidents.to_le_bytes());
            fnv1a_mix(&mut h, &q.shortages.to_le_bytes());
        }

        fnv1a_mix(&mut h, &(self.corridors.len() as u64).to_le_bytes());
        for (c, &cong) in self
            .corridors
            .iter()
            .zip(self.last_corridor_congestion.iter())
        {
            fnv1a_mix(&mut h, &c.from_quarter.to_le_bytes());
            fnv1a_mix(&mut h, &c.to_quarter.to_le_bytes());
            fnv1a_mix(&mut h, &c.road_edge.to_le_bytes());
            fnv1a_mix(&mut h, &f32_canonical_bits(c.distance_m).to_le_bytes());
            fnv1a_mix(&mut h, &c.max_food_per_day.to_le_bytes());
            fnv1a_mix(&mut h, &c.max_migrants_per_day.to_le_bytes());
            fnv1a_mix(&mut h, &[u8::from(c.bidirectional)]);
            fnv1a_mix(&mut h, &f32_canonical_bits(cong).to_le_bytes());
        }

        fnv1a_mix(&mut h, &(self.culture_fields.len() as u64).to_le_bytes());
        for cf in &self.culture_fields {
            for &ch in &cf.channels {
                fnv1a_mix(&mut h, &f32_canonical_bits(ch).to_le_bytes());
            }
        }

        // Semantic media hash (independent of ephemeral internal ID counters across serde round-trips).
        for (town, list) in self.media.towns() {
            fnv1a_mix(&mut h, &town.to_le_bytes());
            fnv1a_mix(&mut h, &(list.len() as u64).to_le_bytes());
            for m in list {
                fnv1a_mix(
                    &mut h,
                    &[meme_kind_to_u8(m.kind), outlet_kind_to_u8(m.outlet)],
                );
                fnv1a_mix(&mut h, &m.edge.to_le_bytes());
                fnv1a_mix(&mut h, &f32_canonical_bits(m.freshness).to_le_bytes());
                fnv1a_mix(&mut h, &m.exposures.to_le_bytes());
                fnv1a_mix(&mut h, &f32_canonical_bits(m.fatigue).to_le_bytes());
                fnv1a_mix(&mut h, &f32_canonical_bits(m.backlash).to_le_bytes());
                fnv1a_mix(&mut h, &f32_canonical_bits(m.sentiment).to_le_bytes());
                fnv1a_mix(&mut h, &f32_canonical_bits(m.contradiction).to_le_bytes());
                fnv1a_mix_str(&mut h, &m.headline);
            }
        }

        fnv1a_mix(&mut h, &(self.last_leads.len() as u64).to_le_bytes());
        for lead in &self.last_leads {
            fnv1a_mix(&mut h, &lead.day.to_le_bytes());
            fnv1a_mix_str(&mut h, lead.kind.as_str());
            fnv1a_mix(&mut h, &lead.primary_quarter.to_le_bytes());
            fnv1a_mix(
                &mut h,
                &lead.secondary_quarter.unwrap_or(u16::MAX).to_le_bytes(),
            );
            fnv1a_mix(
                &mut h,
                &lead.corridor_index.unwrap_or(u16::MAX).to_le_bytes(),
            );
            fnv1a_mix(&mut h, &[lead.severity]);
            fnv1a_mix(&mut h, &lead.estimated_impact_cents.to_le_bytes());
            fnv1a_mix_str(&mut h, &lead.headline);
        }

        h
    }

    /// Emits strict zero-dependency RFC-8259 JSON snapshot of this [`WorldPulse`].
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512 + self.city.quarters.len() * 192);
        let _ = write!(
            out,
            concat!(
                "{{\"day\":{},\"seed\":{},\"quarter_count\":{},\"corridor_count\":{},",
                "\"total_population\":{},\"delta_total_population\":{},",
                "\"total_money_cents\":{},\"cash_drift\":{},",
                "\"total_food_stock\":{},\"food_drift\":{},",
                "\"checksum\":\"0x{:016x}\",\"corridors\":["
            ),
            self.day,
            self.seed,
            self.city.quarters.len(),
            self.corridors.len(),
            self.total_population(),
            self.delta_total_population(),
            self.total_money_cents(),
            self.cash_drift(),
            self.total_food_stock(),
            self.food_drift(),
            self.checksum(),
        );
        for (ci, c) in self.corridors.iter().enumerate() {
            if ci > 0 {
                out.push(',');
            }
            let cong = self
                .last_corridor_congestion
                .get(ci)
                .copied()
                .unwrap_or(0.0);
            let _ = write!(
                out,
                concat!(
                    "{{\"from_quarter\":{},\"to_quarter\":{},\"road_edge\":{},",
                    "\"max_food_per_day\":{},\"max_migrants_per_day\":{},\"bidirectional\":{},",
                    "\"distance_m\":"
                ),
                c.from_quarter,
                c.to_quarter,
                c.road_edge,
                c.max_food_per_day,
                c.max_migrants_per_day,
                c.bidirectional,
            );
            write_json_f32(&mut out, sanitize_distance_m(c.distance_m));
            out.push_str(",\"congestion\":");
            write_json_f32(&mut out, sanitize_unit(cong));
            out.push_str(",\"openness\":");
            write_json_f32(&mut out, RegionCorridor::openness(cong));
            out.push('}');
        }
        out.push_str("],\"quarters\":[");
        for (qi, q) in self.city.quarters.iter().enumerate() {
            if qi > 0 {
                out.push(',');
            }
            let dual = self.culture_fields[qi];
            let barge_ins = self.media.barge_in_count(q.town);
            let _ = write!(
                out,
                concat!(
                    "{{\"quarter_index\":{},\"town\":{},\"day\":{},\"population\":{},",
                    "\"food_stock\":{},\"daily_food_produced\":{},\"households_cents\":{},",
                    "\"merchants_cents\":{},\"shortages\":{},\"incidents\":{},",
                    "\"barge_in_count\":{},\"dual_culture_channels\":["
                ),
                qi,
                q.town,
                q.day,
                q.population,
                q.food_stock,
                q.daily_food_produced,
                q.households_cents,
                q.merchants_cents,
                q.shortages,
                q.incidents,
                barge_ins,
            );
            for (lane, &ch) in dual.channels.iter().enumerate() {
                if lane > 0 {
                    out.push(',');
                }
                write_json_f32(&mut out, ch);
            }
            out.push_str("]}");
        }
        out.push_str("],\"leads\":[");
        for (idx, lead) in self.last_leads.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            lead.write_json_into(&mut out);
        }
        out.push_str("]}");
        out
    }

    /// Encodes the full [`WorldPulse`] state into compact `postcard` binary bytes.
    pub fn to_postcard_bytes(&self) -> Result<Vec<u8>, postcard::Error> {
        postcard::to_allocvec(&self.to_wire())
    }

    /// Decodes a [`WorldPulse`] from `postcard` bytes, rejecting trailing garbage or invalid invariants.
    pub fn from_postcard_bytes(bytes: &[u8]) -> Result<Self, postcard::Error> {
        let (wire, rest): (WorldPulseWire, &[u8]) = postcard::take_from_bytes(bytes)?;
        if !rest.is_empty() {
            return Err(postcard::Error::DeserializeBadEncoding);
        }
        Self::from_wire(wire).map_err(|_| postcard::Error::DeserializeBadEncoding)
    }

    fn to_wire(&self) -> WorldPulseWire {
        let quarters = self
            .city
            .quarters
            .iter()
            .map(|q| QuarterWire {
                town: q.town,
                population: q.population,
                day: q.day,
                food_stock: q.food_stock,
                daily_food_produced: q.daily_food_produced,
                daily_wages_cents: q.daily_wages_cents,
                daily_rent_cents: q.daily_rent_cents,
                households_cents: q.households_cents,
                merchants_cents: q.merchants_cents,
                incidents: q.incidents,
                shortages: q.shortages,
            })
            .collect();

        let mut memes = Vec::new();
        for (_, list) in self.media.towns() {
            for m in list {
                let age_hours = self.media_ages.get(&m.id).copied().unwrap_or(0);
                memes.push(MemeWire {
                    orig_id: m.id,
                    town: m.town,
                    kind_code: meme_kind_to_u8(m.kind),
                    outlet_code: outlet_kind_to_u8(m.outlet),
                    edge: m.edge,
                    exposures: m.exposures,
                    contradiction: if m.contradiction.is_finite() {
                        norm_zero_f32(m.contradiction.clamp(0.0, 1.0))
                    } else {
                        0.0
                    },
                    age_hours,
                    headline: m.headline.clone(),
                });
            }
        }

        WorldPulseWire {
            quarters,
            corridors: self.corridors.clone(),
            memes,
            culture_fields: self.culture_fields.iter().map(|c| c.channels).collect(),
            last_corridor_congestion: self.last_corridor_congestion.clone(),
            last_leads: self.last_leads.clone(),
            day: self.day,
            seed: self.seed,
            initial_total_cents: self.initial_total_cents,
            initial_total_population: self.initial_total_population,
            initial_total_food_stock: self.initial_total_food_stock,
            cumulative_food_produced: self.cumulative_food_produced,
            cumulative_food_consumed: self.cumulative_food_consumed,
            cumulative_food_spoiled: self.cumulative_food_spoiled,
        }
    }

    fn from_wire(wire: WorldPulseWire) -> Result<Self, &'static str> {
        let q_count = wire.quarters.len();
        if wire.culture_fields.len() != q_count
            || wire.last_corridor_congestion.len() != wire.corridors.len()
        {
            return Err("mismatched world_pulse vector lengths");
        }
        for c in &wire.corridors {
            if !c.distance_m.is_finite() || c.distance_m < 1.0 {
                return Err("invalid corridor distance");
            }
        }
        for &cong in &wire.last_corridor_congestion {
            if !cong.is_finite() || !(0.0..=1.0).contains(&cong) {
                return Err("invalid corridor congestion");
            }
        }
        for channels in &wire.culture_fields {
            if channels.iter().any(|ch| !ch.is_finite()) {
                return Err("non-finite dual culture channel");
            }
        }
        for lead in &wire.last_leads {
            if lead.severity > 100
                || lead.estimated_impact_cents < 0
                || lead.headline.len() > MAX_HEADLINE_BYTES
            {
                return Err("invalid world lead");
            }
        }

        struct ReplayEntry {
            wire: MemeWire,
            kind: MemeKind,
            outlet: OutletKind,
            birth_age: u16,
            new_id: Option<u32>,
        }

        let mut per_town_counts: BTreeMap<u16, usize> = BTreeMap::new();
        let mut seen_orig_ids: BTreeSet<u32> = BTreeSet::new();
        let mut seen_keys: BTreeSet<(u16, u8, u32, String)> = BTreeSet::new();
        let mut interrupts: Vec<ReplayEntry> = Vec::new();
        let mut non_interrupts: Vec<ReplayEntry> = Vec::new();

        for m in wire.memes {
            let kind = meme_kind_from_u8(m.kind_code).ok_or("invalid meme kind")?;
            let outlet = outlet_kind_from_u8(m.outlet_code).ok_or("invalid outlet kind")?;
            let max_live_age = if kind.is_interrupt() {
                MAX_INTERRUPT_LIVE_AGE_HOURS
            } else {
                MAX_NON_INTERRUPT_LIVE_AGE_HOURS
            };
            if m.orig_id == 0
                || m.exposures == 0
                || !m.contradiction.is_finite()
                || !(0.0..=1.0).contains(&m.contradiction)
                || m.age_hours > max_live_age
                || m.headline.len() > MAX_HEADLINE_BYTES
                || !seen_orig_ids.insert(m.orig_id)
                || !seen_keys.insert((m.town, m.kind_code, m.edge, m.headline.clone()))
            {
                return Err("invalid media entry");
            }
            let cnt = per_town_counts.entry(m.town).or_insert(0);
            *cnt += 1;
            if *cnt > MAX_ACTIVE_MEMES {
                return Err("town media exceeds MAX_ACTIVE_MEMES");
            }
            let entry = ReplayEntry {
                wire: m,
                kind,
                outlet,
                birth_age: 0,
                new_id: None,
            };
            if kind.is_interrupt() {
                interrupts.push(entry);
            } else {
                non_interrupts.push(entry);
            }
        }

        // Preserve exact relative `orig_id` ordering within each interrupt class even when an
        // older meme was coalesced (`exposures >= 2`) more recently than a younger peer.
        for class in [&mut interrupts, &mut non_interrupts] {
            class.sort_by_key(|e| e.wire.orig_id);
            let mut suffix_max = 0_u16;
            for entry in class.iter_mut().rev() {
                suffix_max = suffix_max.max(entry.wire.age_hours);
                entry.birth_age = suffix_max;
                if entry.birth_age > entry.wire.age_hours && entry.wire.exposures < 2 {
                    return Err("inconsistent coalesced media age ordering");
                }
            }
        }

        let mut entries: Vec<ReplayEntry> =
            Vec::with_capacity(interrupts.len() + non_interrupts.len());
        entries.extend(interrupts);
        entries.extend(non_interrupts);
        entries.sort_by_key(|e| e.wire.orig_id);

        let mut quarters = Vec::with_capacity(q_count);
        for qw in wire.quarters {
            let mut q = TimeCrystalQuarter::new(
                qw.town,
                qw.population,
                qw.food_stock,
                qw.daily_food_produced,
                qw.daily_wages_cents,
                qw.daily_rent_cents,
                qw.households_cents,
                qw.merchants_cents,
            );
            q.day = qw.day;
            q.incidents = qw.incidents;
            q.shortages = qw.shortages;
            quarters.push(q);
        }

        // Replay descending from `max_birth_age` to `0` so both relative IDs within each class
        // and exact step-by-step IEEE-754 `TownMedia::decay_hour()` freshness are preserved.
        let mut media = TownMedia::new();
        let mut media_ages = BTreeMap::new();
        if let Some(max_birth_age) = entries.iter().map(|e| e.birth_age).max() {
            for t in (0..=max_birth_age).rev() {
                for entry in &mut entries {
                    if entry.birth_age == t {
                        let new_id = media
                            .broadcast(
                                entry.wire.town,
                                entry.kind,
                                entry.outlet,
                                entry.wire.edge,
                                entry.wire.headline.clone(),
                            )
                            .ok_or("media replay broadcast failed")?;
                        entry.new_id = Some(new_id);
                        if entry.birth_age == entry.wire.age_hours
                            && entry.wire.exposures > 1
                            && !media.repeat_broadcast(new_id, entry.wire.exposures - 1)
                        {
                            return Err("media replay repeat failed");
                        }
                        media_ages.insert(new_id, entry.wire.age_hours);
                    }
                }
                for entry in &entries {
                    if entry.birth_age > entry.wire.age_hours && entry.wire.age_hours == t {
                        let new_id = entry.new_id.ok_or("missing replay id")?;
                        if !media.repeat_broadcast(new_id, entry.wire.exposures - 1) {
                            return Err("media replay refresh failed");
                        }
                    }
                }
                if t > 0 {
                    media.decay_hour();
                }
            }
            for entry in &entries {
                if entry.wire.contradiction > 0.0 {
                    let new_id = entry.new_id.ok_or("missing replay id")?;
                    if !media.apply_reality_check(new_id, entry.wire.contradiction) {
                        return Err("media replay reality check failed");
                    }
                }
            }
        }

        let culture_fields: Vec<DualCultureField> = wire
            .culture_fields
            .into_iter()
            .map(|channels| sanitize_dual_culture(DualCultureField { channels }))
            .collect();

        let mut pulse = Self {
            city: TimeCrystalCity { quarters },
            corridors: wire.corridors,
            media,
            media_ages,
            culture_fields,
            last_corridor_congestion: wire
                .last_corridor_congestion
                .into_iter()
                .map(sanitize_unit)
                .collect(),
            last_leads: wire.last_leads,
            day: wire.day,
            seed: wire.seed,
            initial_total_cents: wire.initial_total_cents,
            initial_total_population: wire.initial_total_population,
            initial_total_food_stock: wire.initial_total_food_stock,
            cumulative_food_produced: wire.cumulative_food_produced,
            cumulative_food_consumed: wire.cumulative_food_consumed,
            cumulative_food_spoiled: wire.cumulative_food_spoiled,
        };
        pulse.prune_media_ages();
        Ok(pulse)
    }
}

fn exportable_surplus(q: &TimeCrystalQuarter) -> u32 {
    let daily_need = u64::from(q.population / 5);
    let reserve_floor = if u64::from(q.daily_food_produced) > daily_need {
        daily_need.saturating_mul(2)
    } else {
        daily_need.saturating_mul(u64::from(TARGET_FOOD_RESERVE_DAYS))
    };
    u64::from(q.food_stock)
        .saturating_sub(reserve_floor)
        .min(u64::from(u32::MAX)) as u32
}

fn import_deficit(q: &TimeCrystalQuarter) -> u32 {
    let daily_need = u64::from(q.population / 5);
    if daily_need == 0 {
        return 0;
    }
    let desired = daily_need.saturating_mul(u64::from(TARGET_FOOD_RESERVE_DAYS));
    let projected = u64::from(q.food_stock).saturating_add(u64::from(q.daily_food_produced));
    desired.saturating_sub(projected).min(u64::from(u32::MAX)) as u32
}

fn dynamic_food_price_cents(
    src: &TimeCrystalQuarter,
    dst: &TimeCrystalQuarter,
    congestion: f32,
) -> i64 {
    let dst_need = u64::from(dst.population / 5).max(1);
    let dst_days_x100 = u64::from(dst.food_stock)
        .saturating_mul(100)
        .checked_div(dst_need)
        .unwrap_or(500);
    let scarcity_bps = (500_u64.saturating_sub(dst_days_x100.min(500)) * 20) as i64;

    let src_need = u64::from(src.population / 5).max(1);
    let src_days_x100 = u64::from(src.food_stock)
        .saturating_mul(100)
        .checked_div(src_need)
        .unwrap_or(1_000);
    let abundance_discount_bps = if src_days_x100 > 1_000 {
        ((src_days_x100 - 1_000).min(1_000) * 2) as i64
    } else {
        0
    };

    let cong_bps = (f64::from(sanitize_unit(congestion)) * 5_000.0).round() as i64;
    let factor_bps = (10_000 + scarcity_bps * 2 + cong_bps - abundance_discount_bps).max(1_000);
    ((i128::from(BASE_FOOD_PRICE_CENTS) * i128::from(factor_bps)) / 10_000).clamp(
        i128::from(MIN_FOOD_PRICE_CENTS),
        i128::from(MAX_FOOD_PRICE_CENTS),
    ) as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::society::host::{HostIncident, SimpleRoadGraph};
    use crate::society::media::PersonaTraits;

    /// Strict zero-dependency RFC-8259 JSON structural validator for unit tests.
    struct JsonValidator<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> JsonValidator<'a> {
        fn validate(input: &'a str) -> Result<(), String> {
            let mut v = Self {
                bytes: input.as_bytes(),
                pos: 0,
            };
            v.skip_ws();
            v.parse_value()?;
            v.skip_ws();
            if v.pos != v.bytes.len() {
                return Err(format!("trailing bytes at {}", v.pos));
            }
            Ok(())
        }

        fn skip_ws(&mut self) {
            while self.pos < self.bytes.len()
                && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
            {
                self.pos += 1;
            }
        }

        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn parse_value(&mut self) -> Result<(), String> {
            self.skip_ws();
            match self.peek() {
                Some(b'{') => self.parse_object(),
                Some(b'[') => self.parse_array(),
                Some(b'"') => self.parse_string(),
                Some(b't') => self.expect_lit(b"true"),
                Some(b'f') => self.expect_lit(b"false"),
                Some(b'n') => self.expect_lit(b"null"),
                Some(b'-' | b'0'..=b'9') => self.parse_number(),
                other => Err(format!("unexpected byte {other:?} at {}", self.pos)),
            }
        }

        fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
            if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
                self.pos += lit.len();
                Ok(())
            } else {
                Err(format!("expected literal at {}", self.pos))
            }
        }

        fn parse_string(&mut self) -> Result<(), String> {
            if self.peek() != Some(b'"') {
                return Err(format!("expected '\"' at {}", self.pos));
            }
            self.pos += 1;
            while let Some(b) = self.peek() {
                self.pos += 1;
                if b == b'"' {
                    return Ok(());
                }
                if b < 0x20 {
                    return Err(format!("unescaped control byte 0x{b:02x}"));
                }
                if b == b'\\' {
                    let esc = self
                        .peek()
                        .ok_or_else(|| "unterminated escape".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                        b'u' => {
                            for _ in 0..4 {
                                let hex =
                                    self.peek().ok_or_else(|| "short \\u escape".to_string())?;
                                if !hex.is_ascii_hexdigit() {
                                    return Err("invalid hex digit in \\u escape".to_string());
                                }
                                self.pos += 1;
                            }
                        }
                        _ => return Err(format!("invalid escape 0x{esc:02x}")),
                    }
                }
            }
            Err("unterminated string".to_string())
        }

        fn parse_number(&mut self) -> Result<(), String> {
            let start = self.pos;
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            match self.peek() {
                Some(b'0') => self.pos += 1,
                Some(b'1'..=b'9') => {
                    while matches!(self.peek(), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                _ => return Err(format!("invalid number at {start}")),
            }
            if self.peek() == Some(b'.') {
                self.pos += 1;
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("expected fraction digit at {}", self.pos));
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                self.pos += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("expected exponent digit at {}", self.pos));
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            let num = &self.bytes[start..self.pos];
            if num.starts_with(b"-0") && num[1..].iter().all(|&b| b == b'0' || b == b'.') {
                return Err(format!("negative zero JSON number at {start}"));
            }
            Ok(())
        }

        fn parse_array(&mut self) -> Result<(), String> {
            self.pos += 1;
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.parse_value()?;
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(());
                    }
                    _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
                }
            }
        }

        fn parse_object(&mut self) -> Result<(), String> {
            self.pos += 1;
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.skip_ws();
                self.parse_string()?;
                self.skip_ws();
                if self.peek() != Some(b':') {
                    return Err(format!("expected ':' at {}", self.pos));
                }
                self.pos += 1;
                self.parse_value()?;
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(());
                    }
                    _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
                }
            }
        }
    }

    fn assert_strict_json(json: &str) {
        assert!(!json.contains("NaN"), "JSON contained NaN: {json}");
        assert!(
            !json.contains("Infinity"),
            "JSON contained Infinity: {json}"
        );
        // Exact negative-zero number rejection (`-0`, `-0.0`, `-0.0000`, without
        // false-positiving on negative floats like `-0.0170`) is enforced by
        // `JsonValidator::parse_number`.
        JsonValidator::validate(json)
            .unwrap_or_else(|e| panic!("invalid RFC-8259 JSON ({e}): {json}"));
    }

    fn two_quarter_imbalanced_city() -> TimeCrystalCity {
        // Q0: hungry urban importer (1000 people -> eats 200/day, produces 40/day, starts at 20 crates).
        let q0 = TimeCrystalQuarter::new(0, 1_000, 20, 40, 90_000, 110_000, 5_000_000, 25_000_000);
        // Q1: fertile rural exporter (500 people -> eats 100/day, produces 450/day, starts at 4000 crates).
        let q1 = TimeCrystalQuarter::new(1, 500, 4_000, 450, 80_000, 50_000, 6_000_000, 20_000_000);
        TimeCrystalCity {
            quarters: vec![q0, q1],
        }
    }

    #[test]
    fn empty_zero_quarter_world_is_safe_and_conserved() {
        let mut pulse = WorldPulse::new(
            TimeCrystalCity::default(),
            vec![RegionCorridor::new(0, 1, 200, 50)],
            7,
        );
        for day in 1..=5 {
            let report = pulse.step_day(&[f32::NAN, f32::INFINITY]);
            assert_eq!(report.day, day);
            assert_eq!(report.quarter_count, 0);
            assert!(report.is_conserved());
            assert!(report.leads.is_empty());
            assert!(report.quarter_snapshots.is_empty());
            assert_strict_json(&report.to_json());
        }
        assert_strict_json(&pulse.to_json());
        let bytes = pulse.to_postcard_bytes().expect("encode empty pulse");
        let restored = WorldPulse::from_postcard_bytes(&bytes).expect("decode empty pulse");
        assert_eq!(pulse.checksum(), restored.checksum());
        let mut ring = AcousticRing::new();
        assert_eq!(pulse.collect_acoustics(0, &mut ring), 0);
        assert_eq!(pulse.emit_regional_acoustics(&mut ring), 0);
        assert!(pulse.quarter_acoustic_profile(0, 25.0).is_none());
    }

    #[test]
    fn open_vs_congested_corridor_throttles_trade_and_conserves_exactly() {
        let mut open_world = WorldPulse::ring(two_quarter_imbalanced_city(), 600, 40, 11);
        let mut half_world = WorldPulse::ring(two_quarter_imbalanced_city(), 600, 40, 11);
        let mut blocked_world = WorldPulse::ring(two_quarter_imbalanced_city(), 600, 40, 11);

        let r_open = open_world.step_day(&[0.0]);
        let r_half = half_world.step_day(&[0.5]);
        let r_blocked = blocked_world.step_day(&[1.0]);

        assert!(r_open.is_conserved());
        assert!(r_half.is_conserved());
        assert!(r_blocked.is_conserved());
        assert_eq!(open_world.city().total_delta_cents(), 0);
        assert_eq!(half_world.city().total_delta_cents(), 0);
        assert_eq!(blocked_world.city().total_delta_cents(), 0);

        // Open ships strictly more than half-congested; blocked ships exactly 0.
        assert!(r_open.trade.total_food_shipped > r_half.trade.total_food_shipped);
        assert!(r_half.trade.total_food_shipped > 0);
        assert_eq!(r_blocked.trade.total_food_shipped, 0);
        assert_eq!(r_blocked.trade.total_value_cents, 0);

        // Open corridor prevents Q0 shortage; blocked corridor triggers Q0 shortage & blockade lead.
        assert_eq!(open_world.city().quarters[0].shortages, 0);
        assert!(blocked_world.city().quarters[0].shortages > 0);
        assert!(
            r_blocked
                .leads
                .iter()
                .any(|l| l.kind == LeadKind::CorridorBlockade)
        );
        assert!(
            r_blocked
                .leads
                .iter()
                .any(|l| l.kind == LeadKind::SupplyCrisis)
        );
        // Scarcity-aware pricing exceeds baseline when Q0 is near empty.
        assert!(r_open.trade.highest_unit_price_cents > BASE_FOOD_PRICE_CENTS);
    }

    #[test]
    fn migration_conserves_population_and_savings_and_respects_congestion() {
        // Make trade capacity small so Q0 stays hungry while migration corridor is open.
        let mut city = two_quarter_imbalanced_city();
        city.quarters[0].food_stock = 0;
        city.quarters[0].shortages = 6;
        let corridor = RegionCorridor::new(0, 1, 20, 120);

        let mut open_world = WorldPulse::new(city.clone(), vec![corridor], 21);
        let mut blocked_world = WorldPulse::new(city, vec![corridor], 21);

        let r_open = open_world.step_day(&[0.0]);
        let r_blocked = blocked_world.step_day(&[1.0]);

        assert!(r_open.is_conserved());
        assert!(r_blocked.is_conserved());
        assert!(r_open.migration.total_migrants > 0);
        assert!(r_open.migration.savings_transferred_cents > 0);
        assert_eq!(r_open.delta_total_population, 0);
        assert_eq!(open_world.total_population(), 1_500);
        assert!(open_world.city().quarters[1].population > 500);
        assert!(open_world.city().quarters[0].population < 1_000);
        assert!(
            r_open
                .leads
                .iter()
                .any(|l| l.kind == LeadKind::MigrationWave)
        );

        assert_eq!(r_blocked.migration.total_migrants, 0);
        assert_eq!(r_blocked.migration.savings_transferred_cents, 0);
        assert_eq!(blocked_world.city().quarters[0].population, 1_000);
    }

    #[test]
    fn cross_region_media_contagion_acoustics_and_mood_decay() {
        let city = TimeCrystalCity::metropolis(2, 400);
        let mut open_world = WorldPulse::ring(city.clone(), 400, 40, 33);
        let mut blocked_world = WorldPulse::ring(city, 400, 40, 33);

        assert!(
            open_world
                .broadcast_media(
                    0,
                    MemeKind::News,
                    OutletKind::Tv,
                    7,
                    "Harbor lighthouse fire spreads smoke across coast"
                )
                .is_some()
        );
        assert!(
            blocked_world
                .broadcast_media(
                    0,
                    MemeKind::News,
                    OutletKind::Tv,
                    7,
                    "Harbor lighthouse fire spreads smoke across coast"
                )
                .is_some()
        );

        let r_open = open_world.step_day(&[0.0]);
        let r_blocked = blocked_world.step_day(&[1.0]);

        assert!(r_open.contagion.memes_propagated > 0);
        assert!(
            open_world
                .media()
                .active_in(1)
                .iter()
                .any(|m| m.headline.starts_with("Wire Q0:"))
        );
        assert_eq!(r_blocked.contagion.memes_propagated, 0);
        assert!(
            !blocked_world
                .media()
                .active_in(1)
                .iter()
                .any(|m| m.headline.starts_with("Wire Q0:"))
        );

        // AcousticRing receives urgent barge-in packets cleanly.
        let mut ring = AcousticRing::new();
        let aired = open_world.emit_regional_acoustics(&mut ring);
        assert!(aired > 0);
        assert!(ring.has_barge_in());
        let profile = open_world
            .quarter_acoustic_profile(0, 20.0)
            .expect("quarter 0 acoustic profile");
        assert!(profile.ambient_db_spl.is_finite());
        assert!((30.0..=90.0).contains(&profile.ambient_db_spl));

        // DualCultureField evaluates cleanly for residents and decays over calm days.
        let mut calm_city = TimeCrystalCity {
            quarters: vec![TimeCrystalQuarter::new(
                0, 100, 60, 20, 1_000, 1_000, 10_000, 10_000,
            )],
        };
        calm_city.quarters[0].food_stock = 40;
        let mut calm = WorldPulse::new(calm_city, Vec::new(), 44);
        calm.broadcast_media(
            0,
            MemeKind::Rumor,
            OutletKind::Eristagram,
            u32::MAX,
            "Quiet rumor",
        );
        let _ = calm.step_day(&[]);
        let peak_rumor = calm.culture_field(0).unwrap().channels[2];
        assert!(peak_rumor > 0.0);
        for _ in 0..12 {
            let _ = calm.step_day(&[]);
        }
        let decayed = calm.culture_field(0).unwrap();
        assert!(decayed.channels[2] < peak_rumor);
        let score = decayed.eval_traits(PersonaTraits::from_resident(1, 0));
        assert!(score.is_finite() && (-1.0..=1.0).contains(&score));
    }

    #[test]
    fn all_six_lead_kinds_emerge_and_rank_deterministically() {
        let quarters = vec![
            // Q0: severe shortage + unrest (triggers SupplyCrisis, CivicUnrest, MigrationWave out)
            TimeCrystalQuarter::new(0, 1_200, 0, 20, 80_000, 120_000, 4_000_000, 15_000_000),
            // Q1: prosperous cultural hub & trade exporter (triggers CulturalBoom, TradeOpportunity, MigrationWave in)
            TimeCrystalQuarter::new(1, 600, 6_000, 500, 100_000, 40_000, 8_000_000, 25_000_000),
            // Q2: secondary depot behind blockaded corridor (triggers CorridorBlockade)
            TimeCrystalQuarter::new(2, 400, 3_000, 200, 60_000, 30_000, 5_000_000, 15_000_000),
        ];
        let corridors = vec![
            RegionCorridor::new(0, 1, 60, 100), // open enough for trade + migration
            RegionCorridor::new(0, 2, 300, 80), // heavily congested blockade
        ];
        let mut pulse = WorldPulse::new(TimeCrystalCity { quarters }, corridors, 55);
        pulse.broadcast_media(
            0,
            MemeKind::ProductAd,
            OutletKind::Ad,
            u32::MAX,
            "Luxury yacht sale",
        );
        let report = pulse.step_day(&[0.10, 0.92]);

        assert!(report.is_conserved());
        assert!(report.leads.len() <= MAX_WORLD_LEADS);
        for pair in report.leads.windows(2) {
            assert!(pair[0].severity >= pair[1].severity);
        }
        let kinds: BTreeSet<LeadKind> = report.leads.iter().map(|l| l.kind).collect();
        for expected in [
            LeadKind::SupplyCrisis,
            LeadKind::TradeOpportunity,
            LeadKind::MigrationWave,
            LeadKind::CorridorBlockade,
            LeadKind::CivicUnrest,
            LeadKind::CulturalBoom,
        ] {
            assert!(
                kinds.contains(&expected),
                "expected {expected:?} in leads: {:?}",
                report.leads
            );
        }
        assert_strict_json(&report.to_json());
        for lead in &report.leads {
            assert!(lead.severity <= 100);
            assert!(!lead.affected_quarters().is_empty());
            assert_strict_json(&lead.to_json());
        }
    }

    #[test]
    fn nan_inf_negative_zero_and_mismatched_congestion_safety() {
        let mut pulse = WorldPulse::ring(TimeCrystalCity::metropolis(4, 500), 300, 60, 77);
        let hostile = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, -4.5, 12.0];
        let r1 = pulse.step_day(&hostile);
        let r2 = pulse.step_day(&[]);
        assert!(r1.is_conserved());
        assert!(r2.is_conserved());
        assert_strict_json(&r1.to_json());
        assert_strict_json(&r2.to_json());
        assert_strict_json(&pulse.to_json());
        for snap in &r1.quarter_snapshots {
            assert!(snap.ambient_db_spl.is_finite());
            assert!(snap.unrest_score.is_finite());
            assert!(snap.prosperity_score.is_finite());
            assert!(!snap.unrest_score.is_sign_negative());
            assert!(!snap.prosperity_score.is_sign_negative());
            for ch in snap.dual_culture_channels {
                assert!(ch.is_finite());
            }
        }
    }

    #[test]
    fn determinism_and_exact_conservation_across_365_days() {
        let make_world = || {
            let quarters = vec![
                TimeCrystalQuarter::new(
                    0, 1_500, 400, 150, 180_000, 160_000, 9_000_000, 35_000_000,
                ),
                TimeCrystalQuarter::new(1, 800, 4_500, 420, 110_000, 80_000, 7_500_000, 28_000_000),
                TimeCrystalQuarter::new(
                    2, 1_100, 1_000, 180, 130_000, 125_000, 6_000_000, 22_000_000,
                ),
                TimeCrystalQuarter::new(3, 600, 3_500, 320, 95_000, 70_000, 5_500_000, 19_000_000),
            ];
            let corridors = vec![
                RegionCorridor::new(0, 1, 350, 50),
                RegionCorridor::new(1, 2, 280, 40),
                RegionCorridor::new(2, 3, 260, 40),
                RegionCorridor::new(3, 0, 300, 45),
                RegionCorridor::directed(1, 3, 180, 30),
            ];
            WorldPulse::new(TimeCrystalCity { quarters }, corridors, 2026)
        };

        let mut w_a = make_world();
        let mut w_b = make_world();

        for day in 0..365_u32 {
            let c0 = ((day * 7) % 100) as f32 / 100.0;
            let c1 = if day % 19 == 0 { 0.95 } else { 0.15 };
            let c2 = ((day * 13) % 85) as f32 / 100.0;
            let c3 = if day % 29 == 0 { 1.0 } else { 0.05 };
            let c4 = 0.20;
            let cong = [c0, c1, c2, c3, c4];

            let ra = w_a.step_day(&cong);
            let rb = w_b.step_day(&cong);

            assert!(ra.is_conserved(), "day {day} conservation failed: {ra:?}");
            assert_eq!(w_a.city().total_delta_cents(), 0);
            assert_eq!(ra, rb, "day {day} report diverged");
            assert_eq!(
                w_a.checksum(),
                w_b.checksum(),
                "day {day} checksum diverged"
            );
            if day % 60 == 0 || day == 364 {
                let ja = ra.to_json();
                let jb = rb.to_json();
                assert_eq!(ja, jb);
                assert_strict_json(&ja);
            }
        }
        assert_eq!(w_a.to_json(), w_b.to_json());
        assert_eq!(
            w_a.to_postcard_bytes().unwrap(),
            w_b.to_postcard_bytes().unwrap()
        );
    }

    #[test]
    fn postcard_roundtrip_and_corruption_rejection() {
        let mut pulse = WorldPulse::ring(two_quarter_imbalanced_city(), 250, 50, 99);
        pulse.broadcast_media(
            0,
            MemeKind::News,
            OutletKind::Tv,
            3,
            "Quote \"test\" \\ slash\nand newline",
        );
        let mut last_report = None;
        for d in 0..10_u32 {
            let cong = [if d % 3 == 0 { 0.85 } else { 0.15 }];
            last_report = Some(pulse.step_day(&cong));
        }
        let report = last_report.expect("report produced");
        assert_strict_json(&report.to_json());
        assert_strict_json(&pulse.to_json());

        // Report postcard round-trip.
        let report_bytes = report.to_postcard_bytes().expect("encode report");
        let report_decoded =
            WorldPulseReport::from_postcard_bytes(&report_bytes).expect("decode report");
        assert_eq!(report, report_decoded);

        // WorldPulse postcard round-trip preserves checksum, JSON, and future steps bit-for-bit.
        let pulse_bytes = pulse.to_postcard_bytes().expect("encode pulse");
        let mut restored = WorldPulse::from_postcard_bytes(&pulse_bytes).expect("decode pulse");
        assert_eq!(pulse.checksum(), restored.checksum());
        assert_eq!(pulse.to_json(), restored.to_json());

        for d in 0..12_u32 {
            let cong = [((d * 11) % 90) as f32 / 100.0];
            let r1 = pulse.step_day(&cong);
            let r2 = restored.step_day(&cong);
            assert_eq!(r1, r2);
            assert_eq!(r1.to_json(), r2.to_json());
            assert_eq!(pulse.checksum(), restored.checksum());
        }

        // Reject truncated, empty, and trailing-garbage payloads.
        assert!(WorldPulse::from_postcard_bytes(&[]).is_err());
        assert!(WorldPulse::from_postcard_bytes(&pulse_bytes[..pulse_bytes.len() - 1]).is_err());
        let mut trailing = pulse_bytes.clone();
        trailing.push(0xAA);
        assert!(WorldPulse::from_postcard_bytes(&trailing).is_err());
        let mut report_trailing = report_bytes.clone();
        report_trailing.push(0x55);
        assert!(WorldPulseReport::from_postcard_bytes(&report_trailing).is_err());
    }

    #[test]
    fn postcard_roundtrip_preserves_relative_ids_after_coalescing() {
        let city = TimeCrystalCity {
            quarters: vec![
                TimeCrystalQuarter::new(0, 100, 40, 20, 1_000, 1_000, 10_000, 10_000),
                TimeCrystalQuarter::new(1, 100, 40, 20, 1_000, 1_000, 10_000, 10_000),
            ],
        };
        let mut live = WorldPulse::ring(city, 100, 20, 404);

        // Broadcast three interrupts (A < B < C) and two non-interrupt rumors (R1 < R2).
        live.broadcast_media(0, MemeKind::News, OutletKind::Tv, 1, "Alpha harbor curfew");
        live.broadcast_media(
            0,
            MemeKind::News,
            OutletKind::Tv,
            2,
            "Beta bridge inspection",
        );
        live.broadcast_media(0, MemeKind::News, OutletKind::Tv, 3, "Gamma pier convoy");
        live.broadcast_media(0, MemeKind::Rumor, OutletKind::Eristagram, 4, "Rumor one");
        live.broadcast_media(0, MemeKind::Rumor, OutletKind::Eristagram, 5, "Rumor two");

        // Advance one day at 0.70 congestion (below blockade threshold, below propagation threshold)
        // so all five memes age 4 hours without auto-alerts or cross-region contagion.
        let _ = live.step_day(&[0.70]);

        // Coalesce the oldest meme in each class so age(A)=0 < age(B)=age(C)=4 while orig_id(A) < orig_id(B) < orig_id(C).
        live.broadcast_media(0, MemeKind::News, OutletKind::Tv, 1, "Alpha harbor curfew");
        live.broadcast_media(0, MemeKind::Rumor, OutletKind::Eristagram, 4, "Rumor one");

        let bytes = live.to_postcard_bytes().expect("encode coalesced pulse");
        let mut restored = WorldPulse::from_postcard_bytes(&bytes).expect("decode coalesced pulse");
        assert_eq!(live.checksum(), restored.checksum());

        let id_of = |w: &WorldPulse, headline: &str| -> u32 {
            w.media()
                .active_in(0)
                .iter()
                .find(|m| m.headline == headline)
                .map(|m| m.id)
                .expect("meme present")
        };
        assert!(
            id_of(&restored, "Alpha harbor curfew") < id_of(&restored, "Beta bridge inspection")
        );
        assert!(id_of(&restored, "Beta bridge inspection") < id_of(&restored, "Gamma pier convoy"));
        assert!(id_of(&restored, "Rumor one") < id_of(&restored, "Rumor two"));

        // Coalesce all peers on the same post-resume tick so TownMedia::sort_bucket breaks ties by ID.
        for target in [&mut live, &mut restored] {
            target.broadcast_media(0, MemeKind::News, OutletKind::Tv, 1, "Alpha harbor curfew");
            target.broadcast_media(
                0,
                MemeKind::News,
                OutletKind::Tv,
                2,
                "Beta bridge inspection",
            );
            target.broadcast_media(0, MemeKind::News, OutletKind::Tv, 3, "Gamma pier convoy");
            target.broadcast_media(0, MemeKind::Rumor, OutletKind::Eristagram, 4, "Rumor one");
            target.broadcast_media(0, MemeKind::Rumor, OutletKind::Eristagram, 5, "Rumor two");
        }
        assert_eq!(live.checksum(), restored.checksum());
        let live_order: Vec<&str> = live
            .media()
            .active_in(0)
            .iter()
            .map(|m| m.headline.as_str())
            .collect();
        let restored_order: Vec<&str> = restored
            .media()
            .active_in(0)
            .iter()
            .map(|m| m.headline.as_str())
            .collect();
        assert_eq!(
            live_order,
            vec![
                "Gamma pier convoy",
                "Beta bridge inspection",
                "Alpha harbor curfew",
                "Rumor two",
                "Rumor one",
            ]
        );
        assert_eq!(live_order, restored_order);

        // Open the corridor: source_stories.take(2) must pick Gamma + Beta identically on both runs.
        for _ in 0..3 {
            let r_live = live.step_day(&[0.0]);
            let r_restored = restored.step_day(&[0.0]);
            assert!(r_live.is_conserved());
            assert_eq!(r_live, r_restored);
            assert_eq!(r_live.to_json(), r_restored.to_json());
            assert_eq!(live.checksum(), restored.checksum());
        }
        assert!(
            restored
                .media()
                .active_in(1)
                .iter()
                .any(|m| m.headline == "Wire Q0: Gamma pier convoy")
        );
        assert!(
            restored
                .media()
                .active_in(1)
                .iter()
                .any(|m| m.headline == "Wire Q0: Beta bridge inspection")
        );
        assert!(
            !restored
                .media()
                .active_in(1)
                .iter()
                .any(|m| m.headline == "Wire Q0: Alpha harbor curfew")
        );

        // Tampered wire payload with older orig_id having smaller age_hours yet exposures == 1 must be rejected.
        let mut tampered = live.to_wire();
        tampered.memes = vec![
            MemeWire {
                orig_id: 1,
                town: 0,
                kind_code: meme_kind_to_u8(MemeKind::News),
                outlet_code: outlet_kind_to_u8(OutletKind::Tv),
                edge: 1,
                exposures: 1,
                contradiction: 0.0,
                age_hours: 0,
                headline: "Older uncoalesced".to_string(),
            },
            MemeWire {
                orig_id: 2,
                town: 0,
                kind_code: meme_kind_to_u8(MemeKind::News),
                outlet_code: outlet_kind_to_u8(OutletKind::Tv),
                edge: 2,
                exposures: 1,
                contradiction: 0.0,
                age_hours: 4,
                headline: "Newer aged".to_string(),
            },
        ];
        let bad_bytes = postcard::to_allocvec(&tampered).expect("encode tampered wire");
        assert!(WorldPulse::from_postcard_bytes(&bad_bytes).is_err());
    }

    #[test]
    fn road_graph_and_macro_traffic_unification() {
        let graph = SimpleRoadGraph::ring(8, 4);
        let mut traffic = MacroTraffic::from_graph(&graph);
        let _ = traffic.apply_incident(
            HostIncident::RoadBlock {
                edge: 0,
                severity_u8: 5,
            },
            9,
            None,
        );

        let mut pulse =
            WorldPulse::from_road_graph(TimeCrystalCity::metropolis(4, 300), &graph, 123);
        assert!(pulse.corridor_count() > 0);
        let cong = pulse.sample_traffic_congestion(&graph, &traffic);
        assert_eq!(cong.len(), pulse.corridor_count());
        assert!(cong.iter().any(|&c| c > 0.3));

        let report = pulse.step_day_with_traffic(&graph, &traffic);
        assert!(report.is_conserved());
        assert_strict_json(&report.to_json());
    }

    #[test]
    fn city_bridge_unification_preserves_conservation_and_mood() {
        let living_city = crate::living::city::City::new(7, 4, 8);
        let bridge = CitySocietyBridge::from_city(&living_city);
        let graph = SimpleRoadGraph::ring(8, 4);
        let mut pulse = WorldPulse::from_city_bridge_and_graph(&bridge, &graph, 707);

        assert_eq!(pulse.quarter_count(), bridge.quarter_count());
        assert_eq!(pulse.total_population(), bridge.total_population());
        assert_eq!(pulse.cash_drift(), 0);
        assert_eq!(pulse.food_drift(), 0);

        for day in 0..14_u32 {
            let cong: Vec<f32> = (0..pulse.corridor_count())
                .map(|i| (((day as usize + i) * 17) % 100) as f32 / 100.0)
                .collect();
            let report = pulse.step_day(&cong);
            assert!(report.is_conserved());
            assert_eq!(pulse.city().total_delta_cents(), 0);
            if day == 13 {
                assert_strict_json(&report.to_json());
            }
        }
    }

    #[test]
    fn extreme_i64_and_u32_boundary_conservation_zero_overflow() {
        let mut q0 = TimeCrystalQuarter::new(0, 500, 0, 0, 100, 100, i64::MAX - 10, i64::MAX - 10);
        let mut q1 = TimeCrystalQuarter::new(
            1,
            500,
            u32::MAX - 5,
            1_000,
            100,
            100,
            i64::MIN + 100,
            i64::MAX - 5,
        );
        q0.day = u32::MAX;
        q1.day = u32::MAX - 1;
        let mut pulse = WorldPulse::ring(
            TimeCrystalCity {
                quarters: vec![q0, q1],
            },
            500,
            100,
            88,
        );
        let r1 = pulse.step_day(&[0.0]);
        let r2 = pulse.step_day(&[0.0]);
        assert!(r1.is_conserved());
        assert!(r2.is_conserved());
        assert_strict_json(&r1.to_json());
        assert_strict_json(&r2.to_json());
    }

    #[test]
    fn relayed_story_propagates_one_hop_per_day_without_echo() {
        // 1. Strictly directed open chain of calm neutral quarters: Q0 -> Q1 -> Q2
        //    (no auto-generated shortage or cultural-boom alerts).
        let city = TimeCrystalCity {
            quarters: (0..3_u16)
                .map(|t| TimeCrystalQuarter::new(t, 100, 100, 20, 900, 1_000, 10_000, 10_000))
                .collect(),
        };
        let mut directed = WorldPulse::new(
            city.clone(),
            vec![
                RegionCorridor::directed(0, 1, 200, 20),
                RegionCorridor::directed(1, 2, 200, 20),
            ],
            77,
        );
        assert!(
            directed
                .broadcast_media(
                    0,
                    MemeKind::News,
                    OutletKind::Tv,
                    42,
                    "Upper bridge washout closes lane"
                )
                .is_some()
        );

        // Day 1: moves Q0 -> Q1 only (strictly one hop per day).
        let d1 = directed.step_day(&[0.0, 0.0]);
        assert_eq!(d1.contagion.memes_propagated, 1);
        assert!(
            directed
                .media()
                .active_in(1)
                .iter()
                .any(|m| m.headline == "Wire Q0: Upper bridge washout closes lane")
        );
        assert!(
            directed.media().active_in(2).is_empty(),
            "story must not teleport from Q0 to Q2 on day 1"
        );

        // Day 2: moves Q1 -> Q2 preserving origin provenance without duplicating into Q1.
        let d2 = directed.step_day(&[0.0, 0.0]);
        assert_eq!(d2.contagion.memes_propagated, 1);
        assert!(
            directed
                .media()
                .active_in(2)
                .iter()
                .any(|m| m.headline == "Wire Q0: Upper bridge washout closes lane"),
            "relayed story must reach Q2 on day 2"
        );

        // Day 3: all three quarters already hold the story -> zero redundant relays.
        let d3 = directed.step_day(&[0.0, 0.0]);
        assert_eq!(d3.contagion.memes_propagated, 0);

        // 2. Bidirectional open chain: Q0 <-> Q1 <-> Q2
        let mut bidir = WorldPulse::new(
            city,
            vec![
                RegionCorridor::new(0, 1, 200, 20),
                RegionCorridor::new(1, 2, 200, 20),
            ],
            77,
        );
        assert!(
            bidir
                .broadcast_media(
                    0,
                    MemeKind::News,
                    OutletKind::Tv,
                    42,
                    "Upper bridge washout closes lane"
                )
                .is_some()
        );
        let b1 = bidir.step_day(&[0.0, 0.0]);
        assert_eq!(b1.contagion.memes_propagated, 1);
        assert!(bidir.media().active_in(2).is_empty());

        let b2 = bidir.step_day(&[0.0, 0.0]);
        assert_eq!(b2.contagion.memes_propagated, 1);
        assert!(
            bidir
                .media()
                .active_in(2)
                .iter()
                .any(|m| m.headline == "Wire Q0: Upper bridge washout closes lane")
        );
        assert!(
            !bidir
                .media()
                .active_in(0)
                .iter()
                .any(|m| m.headline.starts_with("Wire Q")),
            "relayed story must never echo back to its origin quarter"
        );

        let b3 = bidir.step_day(&[0.0, 0.0]);
        assert_eq!(b3.contagion.memes_propagated, 0);
        for town in 0..3_u16 {
            assert!(
                !bidir
                    .media()
                    .active_in(town)
                    .iter()
                    .any(|m| m.headline.contains("Wire Q1: Wire Q0")),
                "relayed stories must never nest Wire prefixes"
            );
        }
    }
}
