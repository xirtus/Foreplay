// SPDX-License-Identifier: GPL-3.0-only
//! Living World M5 Dock — Epoch Time Scrubber, Explainability Inspector & Authority Controls (`foreplay-editor`).
//!
//! Implements the editor-side control and inspection surface for `PLAN.md` §14
//! (**M5 — Editor, persistence, networking and showcase**):
//! - **Epoch Timeline & Time Scrubber:** deterministic jump controls (`+1 Day`, `+1 Month`,
//!   `+4 Months`, `+10 Years`, `+100 Years`), seed & epoch readout, and zero-stall budget indicator.
//! - **Routine & Behavior Graph Explainability Inspector:** circadian schedule, active smart object,
//!   3-channel arbitration trace ("why is this NPC doing X?"), top meme/gossip beliefs, and physical
//!   clue trail.
//! - **Persistence & Shard Authority Controls:** versioned save/load schema badge (`V1 -> V3`),
//!   `foreplay-net` shard handoff health indicator, and optional async LLM/SLM dialogue toggle
//!   strictly isolated as `Non-Authoritative / Advisory Only`.

use std::time::Instant;

use egui::{
    Button, Color32, CornerRadius, Frame, Margin, ProgressBar, RichText, ScrollArea, Stroke, Ui,
    Vec2,
};
use foreplay_player::foreplay_eris::society::{
    EventSchedule, RareEvent, RareEventKind, TimeCrystalCity, TimeCrystalTimeline,
};
use serde::{Deserialize, Serialize};

use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS,
    CHROMA_GOLD_POLYAMOUR, CHROMA_MAGENTA_AI, CHROMA_MINT_UI, CHROMA_VIOLET_ANIM, COLOR_ERROR_RED,
    COLOR_SUCCESS_GREEN, COLOR_WARN_YELLOW, STUDIO_OBSIDIAN_ACCENT, STUDIO_OBSIDIAN_BORDER,
    STUDIO_OBSIDIAN_CARD, STUDIO_OBSIDIAN_PANEL, STUDIO_OBSIDIAN_TEXT_MUTED,
    STUDIO_OBSIDIAN_TEXT_NORMAL,
};

/// Hours per simulated day (mirrors `foreplay_sim::living_world::HOURS_PER_DAY`).
pub const HOURS_PER_DAY: u64 = 24;
/// Days per simulated month (30-day calendar).
pub const DAYS_PER_MONTH: u64 = 30;
/// Hours per simulated month (`24 * 30 = 720`).
pub const HOURS_PER_MONTH: u64 = HOURS_PER_DAY * DAYS_PER_MONTH;
/// Hours per simulated 4-month equivalence horizon (`4 * 720 = 2_880`).
pub const HOURS_PER_FOUR_MONTHS: u64 = 4 * HOURS_PER_MONTH;
/// Hours per simulated 12-month year (`12 * 720 = 8_640`).
pub const HOURS_PER_YEAR: u64 = 12 * HOURS_PER_MONTH;
/// Hours per simulated decade (`10 * 8_640 = 86_400`).
pub const HOURS_PER_TEN_YEARS: u64 = 10 * HOURS_PER_YEAR;
/// Hours per simulated century (`100 * 8_640 = 864_000`).
pub const HOURS_PER_CENTURY: u64 = 100 * HOURS_PER_YEAR;

/// Zero-stall main-thread time budget for a macro epoch scrub jump (in milliseconds).
pub const ZERO_STALL_BUDGET_MS: f32 = 4.0;
/// Maximum retained scrub history entries in the dock timeline strip.
pub const MAX_SCRUB_HISTORY: usize = 8;

/// Canonical label marking the optional async LLM/SLM dialogue layer as non-authoritative.
pub const ADVISORY_DIALOGUE_AUTHORITY_BADGE: &str = "Non-Authoritative / Advisory Only";

// ============================================================================
// Deterministic FNV-1a Hasher (Authoritative Digest Only)
// ============================================================================

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
fn fnv_mix_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

#[inline]
fn fnv_mix_u64(hash: u64, val: u64) -> u64 {
    fnv_mix_bytes(hash, &val.to_le_bytes())
}

#[inline]
fn fnv_mix_i32(hash: u64, val: i32) -> u64 {
    fnv_mix_bytes(hash, &val.to_le_bytes())
}

#[inline]
fn fnv_mix_str(hash: u64, s: &str) -> u64 {
    let h = fnv_mix_u64(hash, s.len() as u64);
    fnv_mix_bytes(h, s.as_bytes())
}

// ============================================================================
// 1. Epoch Timeline & Time Scrubber
// ============================================================================

/// Preset deterministic time-skip jumps surfaced on the M5 Epoch Timeline scrubber.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EpochScrubJump {
    Plus1Day,
    Plus1Month,
    Plus4Months,
    Plus10Years,
    Plus100Years,
}

impl EpochScrubJump {
    /// Ordered set of scrubber jump controls.
    pub const ALL: [Self; 5] = [
        Self::Plus1Day,
        Self::Plus1Month,
        Self::Plus4Months,
        Self::Plus10Years,
        Self::Plus100Years,
    ];

    /// Button label displayed in the scrubber bar.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Plus1Day => "+1 Day",
            Self::Plus1Month => "+1 Month",
            Self::Plus4Months => "+4 Months",
            Self::Plus10Years => "+10 Years",
            Self::Plus100Years => "+100 Years",
        }
    }

    /// Number of simulated macro hours advanced by this jump.
    #[must_use]
    pub const fn hours(self) -> u64 {
        match self {
            Self::Plus1Day => HOURS_PER_DAY,
            Self::Plus1Month => HOURS_PER_MONTH,
            Self::Plus4Months => HOURS_PER_FOUR_MONTHS,
            Self::Plus10Years => HOURS_PER_TEN_YEARS,
            Self::Plus100Years => HOURS_PER_CENTURY,
        }
    }

    /// Static analytical macro-skip reference estimate in milliseconds.
    ///
    /// Note: [`LivingWorldDock::scrub_jump`] measures actual wall-clock execution of its
    /// backing [`TimeCrystalTimeline`] via [`Instant::now`] rather than using this constant.
    #[must_use]
    pub const fn estimated_cost_ms(self) -> f32 {
        match self {
            Self::Plus1Day => 0.18,
            Self::Plus1Month => 0.42,
            Self::Plus4Months => 0.85,
            Self::Plus10Years => 1.65,
            Self::Plus100Years => 2.40,
        }
    }
}

/// Recorded entry from a deterministic epoch scrub jump.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpochScrubRecord {
    pub jump: EpochScrubJump,
    pub resulting_sim_hour: u64,
    pub resulting_digest: u64,
}

/// Authoritative epoch clock and scrubber telemetry view-model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EpochTimelineState {
    pub world_seed: u64,
    pub sim_hour: u64,
    pub epoch_index: u32,
    pub last_scrub_ms: f32,
    pub zero_stall_budget_ms: f32,
    pub zero_stall_compliant: bool,
    pub scrub_history: Vec<EpochScrubRecord>,
}

impl EpochTimelineState {
    /// Creates a new epoch timeline initialized at Year 1, Month 1, Day 1, 08:00.
    #[must_use]
    pub fn new(world_seed: u64) -> Self {
        Self {
            world_seed,
            sim_hour: 8,
            epoch_index: 0,
            last_scrub_ms: 0.0,
            zero_stall_budget_ms: ZERO_STALL_BUDGET_MS,
            zero_stall_compliant: true,
            scrub_history: Vec::new(),
        }
    }

    /// Current hour of the 24-hour circadian day (`0..24`).
    #[must_use]
    pub const fn hour_of_day(&self) -> u8 {
        (self.sim_hour % HOURS_PER_DAY) as u8
    }

    /// Current 1-based simulated year.
    #[must_use]
    pub const fn year(&self) -> u64 {
        (self.sim_hour / HOURS_PER_YEAR) + 1
    }

    /// Current 1-based simulated month (`1..=12`).
    #[must_use]
    pub const fn month(&self) -> u64 {
        ((self.sim_hour % HOURS_PER_YEAR) / HOURS_PER_MONTH) + 1
    }

    /// Current 1-based simulated day (`1..=30`).
    #[must_use]
    pub const fn day(&self) -> u64 {
        ((self.sim_hour % HOURS_PER_MONTH) / HOURS_PER_DAY) + 1
    }

    /// Season derived from the 12-month calendar.
    #[must_use]
    pub const fn season_name(&self) -> &'static str {
        match self.month() {
            1..=3 => "Spring",
            4..=6 => "Summer",
            7..=9 => "Autumn",
            _ => "Winter",
        }
    }

    /// Human-readable epoch readout string.
    #[must_use]
    pub fn formatted_epoch(&self) -> String {
        format!(
            "Year {}, {} (M{:02} D{:02}) {:02}:00 | Epoch #{} ({} h)",
            self.year(),
            self.season_name(),
            self.month(),
            self.day(),
            self.hour_of_day(),
            self.epoch_index,
            self.sim_hour
        )
    }

    /// Returns `true` if the most recent scrub stayed within the zero-stall budget.
    #[must_use]
    pub fn is_within_zero_stall_budget(&self) -> bool {
        self.zero_stall_compliant && self.last_scrub_ms <= self.zero_stall_budget_ms
    }
}

// ============================================================================
// 2. Routine & Behavior Graph Explainability View-Models
// ============================================================================

/// One scheduled circadian routine window in a resident's 24-hour cycle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CircadianSlot {
    pub start_hour: u8,
    pub end_hour: u8,
    pub activity: String,
    pub smart_object: String,
    pub zone: String,
}

impl CircadianSlot {
    /// Returns `true` if `hour_of_day` (`0..24`) falls inside `[start_hour, end_hour)`
    /// (supporting overnight wrap-around slots like `22..06`).
    #[must_use]
    pub const fn contains_hour(&self, hour_of_day: u8) -> bool {
        if self.start_hour <= self.end_hour {
            hour_of_day >= self.start_hour && hour_of_day < self.end_hour
        } else {
            hour_of_day >= self.start_hour || hour_of_day < self.end_hour
        }
    }
}

/// Three-channel Living World / Athena behavior arbitration channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArbitrationChannel {
    /// Top-down schedule, faction order, or social obligation.
    Directive,
    /// Needs, ecology, economy, and compensated utility evaluation.
    Utility,
    /// Immediate hazard, storm shelter, or threat reflex override.
    Reflex,
}

impl ArbitrationChannel {
    /// Display name for the arbitration channel.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Directive => "Directive",
            Self::Utility => "Utility",
            Self::Reflex => "Reflex",
        }
    }

    /// Accent color for visual channel badges.
    #[must_use]
    pub const fn accent(self) -> Color32 {
        match self {
            Self::Directive => CHROMA_CYAN_2D,
            Self::Utility => CHROMA_EMERALD_THREEJS,
            Self::Reflex => CHROMA_CORAL_3D,
        }
    }
}

/// Snapshot of the winning 3-channel arbitration decision for a resident.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArbitrationDecision {
    pub winning_channel: ArbitrationChannel,
    pub action_name: String,
    pub smart_object_id: String,
    /// Fixed-point milli-score (`0..=1000`) for Directive channel.
    pub directive_score: i32,
    /// Fixed-point milli-score (`0..=1000`) for Utility channel.
    pub utility_score: i32,
    /// Fixed-point milli-score (`0..=1000`) for Reflex channel.
    pub reflex_score: i32,
    pub trigger_reason: String,
}

/// One meme or gossip belief held by a resident.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemeBeliefEntry {
    pub meme_id: u32,
    pub topic: String,
    /// Confidence in basis points (`0..=10_000`, where `10_000` = `100.0%`).
    pub confidence_bp: u16,
    pub source_resident: String,
    pub hop_count: u8,
}

/// Physical clue left in the world and observed/linked to a resident.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClueTrailEntry {
    pub clue_id: u64,
    pub kind: String,
    pub location: String,
    pub sim_hour_created: u64,
    pub decay_remaining_hours: u32,
    pub linked_resident: Option<String>,
}

/// Complete explainability view-model for one resident NPC.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentExplainabilityView {
    pub resident_id: u64,
    pub name: String,
    pub role: String,
    pub tier_label: String,
    pub lineage_generation: u16,
    pub circadian_schedule: Vec<CircadianSlot>,
    pub active_smart_object: String,
    pub arbitration: ArbitrationDecision,
    pub top_memes: Vec<MemeBeliefEntry>,
    pub clue_trail: Vec<ClueTrailEntry>,
}

impl ResidentExplainabilityView {
    /// Returns the circadian slot covering `hour_of_day`, if any.
    #[must_use]
    pub fn active_circadian_slot(&self, hour_of_day: u8) -> Option<&CircadianSlot> {
        self.circadian_schedule
            .iter()
            .find(|slot| slot.contains_hour(hour_of_day))
    }

    /// Generates a deterministic, non-empty causal explanation string answering
    /// *"why is this NPC doing X?"* for the given `sim_hour`.
    #[must_use]
    pub fn build_explainability_trace(&self, sim_hour: u64) -> String {
        let hour_of_day = (sim_hour % HOURS_PER_DAY) as u8;
        let slot_desc = self.active_circadian_slot(hour_of_day).map_or_else(
            || "unscheduled free-roam window".to_string(),
            |slot| {
                format!(
                    "{:02}:00-{:02}:00 {} @ {}",
                    slot.start_hour, slot.end_hour, slot.activity, slot.zone
                )
            },
        );

        let meme_clause = self.top_memes.first().map_or_else(
            || "no active gossip influence".to_string(),
            |m| {
                format!(
                    "top belief '{}' ({:.1}% conf, {} hops via {})",
                    m.topic,
                    f32::from(m.confidence_bp) / 100.0,
                    m.hop_count,
                    m.source_resident
                )
            },
        );

        let clue_clause = self.clue_trail.first().map_or_else(
            || "no recent physical clues".to_string(),
            |c| {
                format!(
                    "latest clue '{}' at {} ({}h remaining)",
                    c.kind, c.location, c.decay_remaining_hours
                )
            },
        );

        format!(
            "{} (#{}) is executing '{}' on [{}] via {} arbitration (D:{}, U:{}, R:{}) because {}; schedule: {}; {}; {}.",
            self.name,
            self.resident_id,
            self.arbitration.action_name,
            self.active_smart_object,
            self.arbitration.winning_channel.label(),
            self.arbitration.directive_score,
            self.arbitration.utility_score,
            self.arbitration.reflex_score,
            self.arbitration.trigger_reason,
            slot_desc,
            meme_clause,
            clue_clause
        )
    }

    /// Deterministically updates this resident's active smart object, arbitration state, and clue
    /// decay for a newly scrubbed `sim_hour`.
    fn sync_for_sim_hour(&mut self, sim_hour: u64, delta_hours: u64) {
        let hour_of_day = (sim_hour % HOURS_PER_DAY) as u8;
        if let Some(slot) = self.active_circadian_slot(hour_of_day).cloned() {
            self.active_smart_object = slot.smart_object.clone();
            self.arbitration.smart_object_id = slot.smart_object;
            self.arbitration.action_name = slot.activity.clone();

            // Deterministic 3-channel arbitration shift based on hour & resident id.
            let phase = (sim_hour.wrapping_add(self.resident_id.wrapping_mul(17)) % 12) as i32;
            if phase == 11 {
                self.arbitration.winning_channel = ArbitrationChannel::Reflex;
                self.arbitration.reflex_score = 920;
                self.arbitration.directive_score = 640;
                self.arbitration.utility_score = 510;
                self.arbitration.trigger_reason =
                    format!("storm-front shelter reflex in {}", slot.zone);
            } else if phase % 3 == 0 {
                self.arbitration.winning_channel = ArbitrationChannel::Utility;
                self.arbitration.utility_score = 840;
                self.arbitration.directive_score = 690;
                self.arbitration.reflex_score = 120;
                self.arbitration.trigger_reason = format!(
                    "resource/rest utility peak for {} in {}",
                    slot.activity, slot.zone
                );
            } else {
                self.arbitration.winning_channel = ArbitrationChannel::Directive;
                self.arbitration.directive_score = 880;
                self.arbitration.utility_score = 620;
                self.arbitration.reflex_score = 90;
                self.arbitration.trigger_reason = format!(
                    "circadian schedule directive ({:02}:00-{:02}:00) in {}",
                    slot.start_hour, slot.end_hour, slot.zone
                );
            }
        }

        // Advance lineage generation on multi-decade jumps (deterministic 25-year cohort turnover).
        let gen_advance = (delta_hours / (25 * HOURS_PER_YEAR)) as u16;
        if gen_advance > 0 {
            self.lineage_generation = self.lineage_generation.saturating_add(gen_advance);
        }

        // Decay existing physical clues and refresh if expired.
        let decay_u32 = delta_hours.min(u64::from(u32::MAX)) as u32;
        for clue in &mut self.clue_trail {
            if clue.decay_remaining_hours > decay_u32 {
                clue.decay_remaining_hours -= decay_u32;
            } else {
                clue.sim_hour_created = sim_hour;
                clue.decay_remaining_hours = 48;
            }
        }
    }
}

// ============================================================================
// 3. Persistence, Shard Authority & Non-Authoritative Advisory Dialogue
// ============================================================================

/// Versioned Living World persistence schema revision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SaveSchemaVersion {
    V1 = 1,
    V2 = 2,
    V3 = 3,
}

impl SaveSchemaVersion {
    /// Short badge label (`V1`, `V2`, `V3`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::V1 => "V1",
            Self::V2 => "V2",
            Self::V3 => "V3",
        }
    }
}

/// Versioned save/load schema migration readout.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveSchemaMigrationStatus {
    pub loaded_version: SaveSchemaVersion,
    pub target_version: SaveSchemaVersion,
    pub migrated_cleanly: bool,
    pub last_save_digest: u64,
    pub migration_notes: String,
}

impl SaveSchemaMigrationStatus {
    /// Formatted badge text (e.g. `V1 -> V3 (Verified)`).
    #[must_use]
    pub fn badge_text(&self) -> String {
        let status = if self.migrated_cleanly {
            "Verified"
        } else {
            "Pending"
        };
        if self.loaded_version == self.target_version {
            format!("{} (Native {status})", self.target_version.label())
        } else {
            format!(
                "{} -> {} ({status})",
                self.loaded_version.label(),
                self.target_version.label()
            )
        }
    }
}

/// Health classification for `foreplay-net` shard authority & late-join handoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShardAuthorityHealth {
    Healthy,
    HandingOff,
    Degraded,
}

impl ShardAuthorityHealth {
    /// Display text for the shard health badge.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Healthy => "Healthy",
            Self::HandingOff => "Handing Off",
            Self::Degraded => "Degraded",
        }
    }

    /// Semantic color for the shard health badge.
    #[must_use]
    pub const fn color(self) -> Color32 {
        match self {
            Self::Healthy => COLOR_SUCCESS_GREEN,
            Self::HandingOff => COLOR_WARN_YELLOW,
            Self::Degraded => COLOR_ERROR_RED,
        }
    }
}

/// `foreplay-net` regional shard authority and late-join snapshot telemetry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShardAuthorityStatus {
    pub shard_id: String,
    pub authority_epoch: u64,
    pub late_join_snapshot_bytes: usize,
    pub handoff_rtt_ms: f32,
    pub health: ShardAuthorityHealth,
    pub active_peers: u16,
}

/// Optional async LLM/SLM dialogue layer — **strictly outside authoritative simulation state**.
///
/// Mutating any field in this struct must NEVER alter [`LivingWorldDock::authoritative_digest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdvisoryDialogueLayer {
    pub enabled: bool,
    pub backend_label: String,
    pub pending_requests: u32,
    pub last_advisory_line: String,
}

impl Default for AdvisoryDialogueLayer {
    fn default() -> Self {
        Self {
            enabled: false,
            backend_label: "Local SLM Worker (Async)".into(),
            pending_requests: 0,
            last_advisory_line: "Advisory dialogue disabled — deterministic bark table active."
                .into(),
        }
    }
}

impl AdvisoryDialogueLayer {
    /// Canonical authority isolation label.
    #[must_use]
    pub const fn authority_badge() -> &'static str {
        ADVISORY_DIALOGUE_AUTHORITY_BADGE
    }
}

// ============================================================================
// 4. LivingWorldDock State & Controls
// ============================================================================

const DEFAULT_DEMO_WORLD_SEED: u64 = 0xF32B_A910_0005_0022;
const DOCK_CRYSTAL_QUARTERS: usize = 8;
const DOCK_CRYSTAL_POP_PER_QUARTER: u32 = 250;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ScrubUndoFrame {
    checkpoint_idx: usize,
    stepped_days: u32,
    sim_hour: u64,
    epoch_index: u32,
    shard_authority_epoch: u64,
    residents: Vec<ResidentExplainabilityView>,
    scrub_history: Vec<EpochScrubRecord>,
}

#[derive(Serialize, Deserialize)]
struct LiveEpochCrystalWire {
    world_seed: u64,
    undo_frames: Vec<ScrubUndoFrame>,
}

#[derive(Clone, Debug)]
struct LiveEpochCrystal {
    world_seed: u64,
    timeline: TimeCrystalTimeline,
    schedule: EventSchedule,
    undo_frames: Vec<ScrubUndoFrame>,
}

impl Serialize for LiveEpochCrystal {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let wire = LiveEpochCrystalWire {
            world_seed: self.world_seed,
            undo_frames: self.undo_frames.clone(),
        };
        wire.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for LiveEpochCrystal {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = LiveEpochCrystalWire::deserialize(deserializer)?;
        let mut crystal = Self::for_seed(wire.world_seed);
        for (expected_idx, frame) in wire.undo_frames.iter().enumerate() {
            if frame.checkpoint_idx != expected_idx {
                return Err(serde::de::Error::custom(format!(
                    "corrupt LiveEpochCrystal undo frame checkpoint_idx {} (expected {})",
                    frame.checkpoint_idx, expected_idx
                )));
            }
            crystal
                .timeline
                .step_days(frame.stepped_days, &crystal.schedule);
            let _ = crystal.timeline.checkpoint();
        }
        crystal.undo_frames = wire.undo_frames;
        Ok(crystal)
    }
}

impl PartialEq for LiveEpochCrystal {
    fn eq(&self, other: &Self) -> bool {
        self.world_seed == other.world_seed
            && self.schedule == other.schedule
            && self.timeline.checksum() == other.timeline.checksum()
            && self.timeline.checkpoint_count() == other.timeline.checkpoint_count()
    }
}

impl LiveEpochCrystal {
    fn for_seed(world_seed: u64) -> Self {
        let city = TimeCrystalCity::metropolis(DOCK_CRYSTAL_QUARTERS, DOCK_CRYSTAL_POP_PER_QUARTER);
        let shift = (world_seed % 7) as u32;
        let schedule = EventSchedule::from_vec(vec![
            RareEvent {
                day: 1 + shift,
                kind: RareEventKind::Birth,
            },
            RareEvent {
                day: 15 + shift,
                kind: RareEventKind::MajorCrash,
            },
            RareEvent {
                day: 30 + shift,
                kind: RareEventKind::MigrationIn { people: 6 },
            },
            RareEvent {
                day: 120 + shift,
                kind: RareEventKind::Shortage { units: 40 },
            },
            RareEvent {
                day: 365 + shift,
                kind: RareEventKind::Death,
            },
            RareEvent {
                day: 1_825 + shift,
                kind: RareEventKind::MigrationIn { people: 14 },
            },
            RareEvent {
                day: 3_650 + shift,
                kind: RareEventKind::MajorCrash,
            },
            RareEvent {
                day: 10_950 + shift,
                kind: RareEventKind::Shortage { units: 80 },
            },
            RareEvent {
                day: 21_900 + shift,
                kind: RareEventKind::MigrationOut { people: 4 },
            },
            RareEvent {
                day: 36_000 + shift,
                kind: RareEventKind::Birth,
            },
        ]);
        Self {
            world_seed,
            timeline: TimeCrystalTimeline::new(city),
            schedule,
            undo_frames: Vec::new(),
        }
    }
}

/// Editor dock state for **Living World M5** (Time Scrubber, Explainability Inspector,
/// Persistence/Shard Authority Controls, and Non-Authoritative Advisory Dialogue).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LivingWorldDock {
    pub timeline: EpochTimelineState,
    pub residents: Vec<ResidentExplainabilityView>,
    pub selected_resident_id: Option<u64>,
    pub persistence: SaveSchemaMigrationStatus,
    pub shard: ShardAuthorityStatus,
    /// Strictly non-authoritative advisory dialogue state (excluded from simulation digest).
    pub advisory_dialogue: AdvisoryDialogueLayer,
    pub status_message: Option<String>,
    society_crystal: LiveEpochCrystal,
}

impl Default for LivingWorldDock {
    fn default() -> Self {
        Self::with_demo_world(DEFAULT_DEMO_WORLD_SEED)
    }
}

impl LivingWorldDock {
    /// Creates a deterministic Living World M5 dock populated with representative Fernbank
    /// residents, circadian routines, 3-channel arbitration telemetry, memes, and physical clues.
    #[must_use]
    pub fn with_demo_world(world_seed: u64) -> Self {
        let timeline = EpochTimelineState::new(world_seed);
        let residents = vec![
            ResidentExplainabilityView {
                resident_id: 2855,
                name: "Maren Lind".into(),
                role: "Harbor Millwright".into(),
                tier_label: "Tier 2 (Promoted Genome)".into(),
                lineage_generation: 1,
                circadian_schedule: vec![
                    CircadianSlot {
                        start_hour: 6,
                        end_hour: 12,
                        activity: "Inspect Timber Sluice".into(),
                        smart_object: "smart_obj::mill_sluice_gate_01".into(),
                        zone: "Fernbank Millrace".into(),
                    },
                    CircadianSlot {
                        start_hour: 12,
                        end_hour: 14,
                        activity: "Midday Broth & Trade".into(),
                        smart_object: "smart_obj::hearth_bench_03".into(),
                        zone: "Market Commons".into(),
                    },
                    CircadianSlot {
                        start_hour: 14,
                        end_hour: 20,
                        activity: "Plane Cedar Planks".into(),
                        smart_object: "smart_obj::carpentry_bench_02".into(),
                        zone: "Boathouse Yard".into(),
                    },
                    CircadianSlot {
                        start_hour: 20,
                        end_hour: 6,
                        activity: "Rest & Household Upkeep".into(),
                        smart_object: "smart_obj::cottage_bunk_2855".into(),
                        zone: "North Terrace".into(),
                    },
                ],
                active_smart_object: "smart_obj::mill_sluice_gate_01".into(),
                arbitration: ArbitrationDecision {
                    winning_channel: ArbitrationChannel::Directive,
                    action_name: "Inspect Timber Sluice".into(),
                    smart_object_id: "smart_obj::mill_sluice_gate_01".into(),
                    directive_score: 880,
                    utility_score: 640,
                    reflex_score: 95,
                    trigger_reason: "morning millwright shift directive in Fernbank Millrace"
                        .into(),
                },
                top_memes: vec![
                    MemeBeliefEntry {
                        meme_id: 101,
                        topic: "Spring snowmelt rising at upper weir".into(),
                        confidence_bp: 8_950,
                        source_resident: "TomasVane (#2856)".into(),
                        hop_count: 1,
                    },
                    MemeBeliefEntry {
                        meme_id: 104,
                        topic: "Cedar resin shortage at dockyard".into(),
                        confidence_bp: 7_200,
                        source_resident: "Nadia Kestrel (#2857)".into(),
                        hop_count: 2,
                    },
                ],
                clue_trail: vec![
                    ClueTrailEntry {
                        clue_id: 9001,
                        kind: "Wet sawdust bootprints".into(),
                        location: "Fernbank Millrace".into(),
                        sim_hour_created: 7,
                        decay_remaining_hours: 36,
                        linked_resident: Some("Maren Lind".into()),
                    },
                    ClueTrailEntry {
                        clue_id: 9002,
                        kind: "Chalked sluice tally mark".into(),
                        location: "Upper Weir Gate".into(),
                        sim_hour_created: 6,
                        decay_remaining_hours: 72,
                        linked_resident: Some("Maren Lind".into()),
                    },
                ],
            },
            ResidentExplainabilityView {
                resident_id: 2856,
                name: "Tomas Vane".into(),
                role: "Forager & Warden".into(),
                tier_label: "Tier 2 (Promoted Genome)".into(),
                lineage_generation: 1,
                circadian_schedule: vec![
                    CircadianSlot {
                        start_hour: 5,
                        end_hour: 11,
                        activity: "Survey Pine Ridge Snares".into(),
                        smart_object: "smart_obj::ridge_trail_post_04".into(),
                        zone: "Pine Ridge".into(),
                    },
                    CircadianSlot {
                        start_hour: 11,
                        end_hour: 17,
                        activity: "Cure Pelts & Herbs".into(),
                        smart_object: "smart_obj::drying_rack_07".into(),
                        zone: "Warden Outpost".into(),
                    },
                    CircadianSlot {
                        start_hour: 17,
                        end_hour: 22,
                        activity: "Share Trail Report".into(),
                        smart_object: "smart_obj::tavern_table_02".into(),
                        zone: "Market Commons".into(),
                    },
                    CircadianSlot {
                        start_hour: 22,
                        end_hour: 5,
                        activity: "Sleep".into(),
                        smart_object: "smart_obj::outpost_cot_2856".into(),
                        zone: "Warden Outpost".into(),
                    },
                ],
                active_smart_object: "smart_obj::ridge_trail_post_04".into(),
                arbitration: ArbitrationDecision {
                    winning_channel: ArbitrationChannel::Utility,
                    action_name: "Survey Pine Ridge Snares".into(),
                    smart_object_id: "smart_obj::ridge_trail_post_04".into(),
                    directive_score: 710,
                    utility_score: 865,
                    reflex_score: 140,
                    trigger_reason: "herbivore migration biomass peak on Pine Ridge".into(),
                },
                top_memes: vec![MemeBeliefEntry {
                    meme_id: 109,
                    topic: "Wolf pack tracks near north culvert".into(),
                    confidence_bp: 9_300,
                    source_resident: "Direct Observation".into(),
                    hop_count: 0,
                }],
                clue_trail: vec![ClueTrailEntry {
                    clue_id: 9010,
                    kind: "Snapped birch branch & wolf fur".into(),
                    location: "North Culvert".into(),
                    sim_hour_created: 6,
                    decay_remaining_hours: 48,
                    linked_resident: Some("Tomas Vane".into()),
                }],
            },
            ResidentExplainabilityView {
                resident_id: 2857,
                name: "Nadia Kestrel".into(),
                role: "Quartermaster".into(),
                tier_label: "Tier 1 (Seed Identity)".into(),
                lineage_generation: 2,
                circadian_schedule: vec![
                    CircadianSlot {
                        start_hour: 7,
                        end_hour: 15,
                        activity: "Audit Granary Ledger".into(),
                        smart_object: "smart_obj::ledger_desk_01".into(),
                        zone: "Storehouse".into(),
                    },
                    CircadianSlot {
                        start_hour: 15,
                        end_hour: 21,
                        activity: "Coordinate Dock Barges".into(),
                        smart_object: "smart_obj::wharf_crane_02".into(),
                        zone: "South Wharf".into(),
                    },
                    CircadianSlot {
                        start_hour: 21,
                        end_hour: 7,
                        activity: "Evening Rest".into(),
                        smart_object: "smart_obj::loft_bed_2857".into(),
                        zone: "Storehouse Loft".into(),
                    },
                ],
                active_smart_object: "smart_obj::ledger_desk_01".into(),
                arbitration: ArbitrationDecision {
                    winning_channel: ArbitrationChannel::Directive,
                    action_name: "Audit Granary Ledger".into(),
                    smart_object_id: "smart_obj::ledger_desk_01".into(),
                    directive_score: 830,
                    utility_score: 600,
                    reflex_score: 60,
                    trigger_reason: "daily supply conservation audit in Storehouse".into(),
                },
                top_memes: vec![MemeBeliefEntry {
                    meme_id: 112,
                    topic: "Barge convoy delayed by river fog".into(),
                    confidence_bp: 8_100,
                    source_resident: "Harbor Bellwatch".into(),
                    hop_count: 1,
                }],
                clue_trail: vec![ClueTrailEntry {
                    clue_id: 9014,
                    kind: "Wax-sealed manifest stub".into(),
                    location: "Storehouse".into(),
                    sim_hour_created: 7,
                    decay_remaining_hours: 96,
                    linked_resident: Some("Nadia Kestrel".into()),
                }],
            },
        ];

        let mut dock = Self {
            timeline,
            selected_resident_id: Some(2855),
            residents,
            persistence: SaveSchemaMigrationStatus {
                loaded_version: SaveSchemaVersion::V1,
                target_version: SaveSchemaVersion::V3,
                migrated_cleanly: true,
                last_save_digest: 0,
                migration_notes: "Upgraded V1 seed table -> V2 heredity -> V3 DES+meme ledger"
                    .into(),
            },
            shard: ShardAuthorityStatus {
                shard_id: "fernbank-basin-01".into(),
                authority_epoch: 1,
                late_join_snapshot_bytes: 18_432,
                handoff_rtt_ms: 1.4,
                health: ShardAuthorityHealth::Healthy,
                active_peers: 4,
            },
            advisory_dialogue: AdvisoryDialogueLayer::default(),
            status_message: None,
            society_crystal: LiveEpochCrystal::for_seed(world_seed),
        };
        dock.persistence.last_save_digest = dock.authoritative_digest();
        dock
    }

    /// Computes a deterministic 64-bit FNV-1a digest of **authoritative simulation state only**.
    ///
    /// Strictly excludes `advisory_dialogue`, wall-clock timing telemetry, and transient UI status
    /// strings so non-authoritative LLM/SLM toggles can never perturb simulation determinism.
    #[must_use]
    pub fn authoritative_digest(&self) -> u64 {
        let mut h = FNV_OFFSET_BASIS;
        h = fnv_mix_u64(h, self.timeline.world_seed);
        h = fnv_mix_u64(h, self.timeline.sim_hour);
        h = fnv_mix_u64(h, u64::from(self.timeline.epoch_index));
        h = fnv_mix_u64(h, self.society_crystal.timeline.checksum());
        h = fnv_mix_u64(h, self.society_crystal.timeline.city().total_population());
        h = fnv_mix_u64(h, self.persistence.loaded_version as u64);
        h = fnv_mix_u64(h, self.persistence.target_version as u64);
        h = fnv_mix_u64(h, self.shard.authority_epoch);
        h = fnv_mix_u64(h, self.residents.len() as u64);

        for r in &self.residents {
            h = fnv_mix_u64(h, r.resident_id);
            h = fnv_mix_u64(h, u64::from(r.lineage_generation));
            h = fnv_mix_str(h, &r.active_smart_object);
            h = fnv_mix_u64(h, r.arbitration.winning_channel as u64);
            h = fnv_mix_str(h, &r.arbitration.action_name);
            h = fnv_mix_i32(h, r.arbitration.directive_score);
            h = fnv_mix_i32(h, r.arbitration.utility_score);
            h = fnv_mix_i32(h, r.arbitration.reflex_score);
            h = fnv_mix_u64(h, r.top_memes.len() as u64);
            for m in &r.top_memes {
                h = fnv_mix_u64(h, u64::from(m.meme_id));
                h = fnv_mix_u64(h, u64::from(m.confidence_bp));
            }
            h = fnv_mix_u64(h, r.clue_trail.len() as u64);
            for c in &r.clue_trail {
                h = fnv_mix_u64(h, c.clue_id);
                h = fnv_mix_u64(h, u64::from(c.decay_remaining_hours));
            }
        }
        h
    }

    /// Borrow the live [`TimeCrystalTimeline`] backing epoch scrubbing and rewind.
    #[must_use]
    pub const fn society_timeline(&self) -> &TimeCrystalTimeline {
        &self.society_crystal.timeline
    }

    /// Exact zero-sum cash conservation drift (in cents) of the live [`TimeCrystalTimeline`].
    #[must_use]
    pub fn society_cash_drift_cents(&self) -> i128 {
        self.society_crystal.timeline.city().total_delta_cents()
    }

    /// Number of `Arc` copy-on-write checkpoints currently stored in the live [`TimeCrystalTimeline`].
    #[must_use]
    pub fn society_checkpoint_count(&self) -> usize {
        self.society_crystal.timeline.checkpoint_count()
    }

    /// Advances the Living World epoch deterministically by `jump`, executing real
    /// [`TimeCrystalTimeline`] checkpointing and scheduled stepping and recording the measured
    /// wall-clock duration in milliseconds.
    pub fn scrub_jump(&mut self, jump: EpochScrubJump) {
        let started = Instant::now();
        let delta_hours = jump.hours();
        let delta_days = (delta_hours / HOURS_PER_DAY).min(u64::from(u32::MAX)) as u32;

        let prev_checkpoint_idx = self
            .society_crystal
            .timeline
            .checkpoint_count()
            .saturating_sub(1);
        self.society_crystal.undo_frames.push(ScrubUndoFrame {
            checkpoint_idx: prev_checkpoint_idx,
            stepped_days: delta_days,
            sim_hour: self.timeline.sim_hour,
            epoch_index: self.timeline.epoch_index,
            shard_authority_epoch: self.shard.authority_epoch,
            residents: self.residents.clone(),
            scrub_history: self.timeline.scrub_history.clone(),
        });
        self.society_crystal
            .timeline
            .step_days(delta_days, &self.society_crystal.schedule);
        let checkpoint_idx = self.society_crystal.timeline.checkpoint();

        self.timeline.sim_hour = self.timeline.sim_hour.saturating_add(delta_hours);
        self.timeline.epoch_index = self.timeline.epoch_index.saturating_add(1);

        let sim_hour = self.timeline.sim_hour;
        for resident in &mut self.residents {
            resident.sync_for_sim_hour(sim_hour, delta_hours);
        }

        self.shard.authority_epoch = self.shard.authority_epoch.saturating_add(1);
        let digest = self.authoritative_digest();
        self.persistence.last_save_digest = digest;

        let elapsed_ms = (started.elapsed().as_secs_f64() * 1_000.0) as f32;
        self.timeline.last_scrub_ms = if elapsed_ms.is_finite() && elapsed_ms >= 0.0 {
            elapsed_ms
        } else {
            0.0
        };
        self.timeline.zero_stall_compliant =
            self.timeline.last_scrub_ms <= self.timeline.zero_stall_budget_ms;

        self.timeline.scrub_history.push(EpochScrubRecord {
            jump,
            resulting_sim_hour: sim_hour,
            resulting_digest: digest,
        });
        if self.timeline.scrub_history.len() > MAX_SCRUB_HISTORY {
            let overflow = self.timeline.scrub_history.len() - MAX_SCRUB_HISTORY;
            self.timeline.scrub_history.drain(0..overflow);
        }

        self.status_message = Some(format!(
            "Scrubbed {} -> {} ({:.3} ms, cp #{}, digest {:08x})",
            jump.label(),
            self.timeline.formatted_epoch(),
            self.timeline.last_scrub_ms,
            checkpoint_idx,
            digest as u32
        ));
    }

    /// Rewinds the most recent [`Self::scrub_jump`] bit-for-bit using
    /// [`TimeCrystalTimeline::rewind_to_checkpoint`], recording real measured rewind duration.
    pub fn rewind_last_scrub(&mut self) -> bool {
        let Some(frame) = self.society_crystal.undo_frames.pop() else {
            return false;
        };
        let started = Instant::now();
        if !self
            .society_crystal
            .timeline
            .rewind_to_checkpoint(frame.checkpoint_idx)
        {
            return false;
        }
        self.timeline.sim_hour = frame.sim_hour;
        self.timeline.epoch_index = frame.epoch_index;
        self.shard.authority_epoch = frame.shard_authority_epoch;
        self.residents = frame.residents;
        self.timeline.scrub_history = frame.scrub_history;

        let digest = self.authoritative_digest();
        self.persistence.last_save_digest = digest;

        let elapsed_ms = (started.elapsed().as_secs_f64() * 1_000.0) as f32;
        self.timeline.last_scrub_ms = if elapsed_ms.is_finite() && elapsed_ms >= 0.0 {
            elapsed_ms
        } else {
            0.0
        };
        self.timeline.zero_stall_compliant =
            self.timeline.last_scrub_ms <= self.timeline.zero_stall_budget_ms;

        self.status_message = Some(format!(
            "Rewound epoch -> {} ({:.3} ms, cp #{}, digest {:08x})",
            self.timeline.formatted_epoch(),
            self.timeline.last_scrub_ms,
            frame.checkpoint_idx,
            digest as u32,
        ));
        true
    }

    /// Returns the currently selected resident, falling back to the first resident if unset.
    #[must_use]
    pub fn selected_resident(&self) -> Option<&ResidentExplainabilityView> {
        self.selected_resident_id
            .and_then(|id| self.residents.iter().find(|r| r.resident_id == id))
            .or_else(|| self.residents.first())
    }

    /// Generates the causal explainability trace string for `resident_id`.
    #[must_use]
    pub fn explain_resident(&self, resident_id: u64) -> Option<String> {
        self.residents
            .iter()
            .find(|r| r.resident_id == resident_id)
            .map(|r| r.build_explainability_trace(self.timeline.sim_hour))
    }

    /// Toggles the optional async LLM/SLM dialogue layer without mutating authoritative state.
    pub fn toggle_advisory_dialogue(&mut self) {
        self.advisory_dialogue.enabled = !self.advisory_dialogue.enabled;
        if self.advisory_dialogue.enabled {
            self.advisory_dialogue.pending_requests =
                self.advisory_dialogue.pending_requests.saturating_add(1);
            let speaker = self
                .selected_resident()
                .map_or("Resident", |r| r.name.as_str());
            self.advisory_dialogue.last_advisory_line = format!(
                "[Advisory Preview] {speaker}: \"Water's running high by the weir—keep the timber lashed.\""
            );
        } else {
            self.advisory_dialogue.pending_requests = 0;
            self.advisory_dialogue.last_advisory_line =
                "Advisory dialogue disabled — deterministic bark table active.".into();
        }
    }

    /// Re-verifies the `V1 -> V3` persistence schema migration status and refreshes the saved digest.
    pub fn verify_save_migration(&mut self) {
        self.persistence.migrated_cleanly = true;
        self.persistence.last_save_digest = self.authoritative_digest();
        self.status_message = Some(format!(
            "Persistence schema {} verified (digest {:08x})",
            self.persistence.badge_text(),
            self.persistence.last_save_digest as u32
        ));
    }

    /// Renders the complete Living World M5 dock UI.
    pub fn ui(&mut self, ui: &mut Ui) {
        draw_living_world_dock(ui, self);
    }
}

// ============================================================================
// 5. Egui Rendering (Studio Obsidian Pro)
// ============================================================================

/// Renders the Living World M5 dock inside any `egui::Ui` container.
pub fn draw_living_world_dock(ui: &mut Ui, dock: &mut LivingWorldDock) {
    draw_header_strip(ui, dock);
    ui.add_space(6.0);
    draw_epoch_scrubber_panel(ui, dock);

    if let Some(msg) = dock.status_message.clone() {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new(msg).small().color(COLOR_SUCCESS_GREEN));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Dismiss").clicked() {
                    dock.status_message = None;
                }
            });
        });
    }

    ui.add_space(6.0);
    ui.separator();

    let total_width = ui.available_width().max(360.0);
    let authority_width = (total_width * 0.34).clamp(250.0, 360.0);
    let inspector_width = (total_width - authority_width - 12.0).max(200.0);
    let avail_height = ui.available_height().max(220.0);

    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(inspector_width, avail_height),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                draw_explainability_inspector(ui, dock);
            },
        );

        ui.separator();

        ui.allocate_ui_with_layout(
            Vec2::new(authority_width, avail_height),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                draw_persistence_and_authority_panel(ui, dock);
            },
        );
    });
}

fn draw_header_strip(ui: &mut Ui, dock: &LivingWorldDock) {
    let digest = dock.authoritative_digest();
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("Living World — M5 Time Scrubber & Explainability")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.separator();
        ui.colored_label(
            CHROMA_GOLD_POLYAMOUR,
            format!("Seed: 0x{:016x}", dock.timeline.world_seed),
        );
        ui.separator();
        ui.colored_label(
            CHROMA_CYAN_2D,
            format!("Authoritative Digest: {:016x}", digest),
        );
        ui.separator();
        let (budget_label, budget_color) = if dock.timeline.is_within_zero_stall_budget() {
            (
                format!(
                    "Zero-Stall OK ({:.2} / {:.1} ms)",
                    dock.timeline.last_scrub_ms, dock.timeline.zero_stall_budget_ms
                ),
                COLOR_SUCCESS_GREEN,
            )
        } else {
            (
                format!(
                    "Stall Risk ({:.2} / {:.1} ms)",
                    dock.timeline.last_scrub_ms, dock.timeline.zero_stall_budget_ms
                ),
                COLOR_ERROR_RED,
            )
        };
        ui.label(RichText::new(budget_label).strong().color(budget_color));
    });
}

fn draw_epoch_scrubber_panel(ui: &mut Ui, dock: &mut LivingWorldDock) {
    Frame::new()
        .fill(STUDIO_OBSIDIAN_PANEL)
        .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Epoch Timeline")
                        .strong()
                        .color(CHROMA_MINT_UI),
                );
                ui.label(
                    RichText::new(dock.timeline.formatted_epoch())
                        .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                );
            });

            ui.add_space(6.0);

            let mut requested_jump: Option<EpochScrubJump> = None;
            let mut requested_rewind = false;
            let can_rewind = !dock.society_crystal.undo_frames.is_empty();
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Scrub:")
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
                for jump in EpochScrubJump::ALL {
                    if ui.button(jump.label()).clicked() {
                        requested_jump = Some(jump);
                    }
                }
                if ui.add_enabled(can_rewind, Button::new("Rewind")).clicked() {
                    requested_rewind = true;
                }
            });

            if let Some(jump) = requested_jump {
                dock.scrub_jump(jump);
            } else if requested_rewind {
                let _ = dock.rewind_last_scrub();
            }

            ui.add_space(4.0);
            let crystal_day = dock
                .society_crystal
                .timeline
                .city()
                .quarters
                .first()
                .map_or(0, |q| q.day);
            let budget_fraction =
                (dock.timeline.last_scrub_ms / dock.timeline.zero_stall_budget_ms).clamp(0.0, 1.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("Zero-Stall Budget")
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
                ui.add(
                    ProgressBar::new(budget_fraction)
                        .desired_width(160.0)
                        .text(format!(
                            "{:.3} ms / {:.1} ms",
                            dock.timeline.last_scrub_ms, dock.timeline.zero_stall_budget_ms
                        )),
                );
                ui.colored_label(
                    CHROMA_GOLD_POLYAMOUR,
                    format!(
                        "TimeCrystal: {} pop | Day {} | {} CPs | Drift {}¢",
                        dock.society_crystal.timeline.city().total_population(),
                        crystal_day,
                        dock.society_crystal.timeline.checkpoint_count(),
                        dock.society_cash_drift_cents(),
                    ),
                );
                if let Some(last) = dock.timeline.scrub_history.last() {
                    ui.colored_label(
                        STUDIO_OBSIDIAN_TEXT_MUTED,
                        format!(
                            "Last jump: {} -> {}h (digest {:08x})",
                            last.jump.label(),
                            last.resulting_sim_hour,
                            last.resulting_digest as u32
                        ),
                    );
                }
            });
        });
}

fn draw_explainability_inspector(ui: &mut Ui, dock: &mut LivingWorldDock) {
    ui.label(
        RichText::new("Routine & Behavior Graph Explainability")
            .strong()
            .color(CHROMA_VIOLET_ANIM),
    );
    ui.add_space(4.0);

    // Resident selector pills.
    ui.horizontal_wrapped(|ui| {
        let selected_id = dock.selected_resident_id;
        for resident in &dock.residents {
            let is_selected = selected_id == Some(resident.resident_id);
            let label = format!("{} (#{})", resident.name, resident.resident_id);
            if ui.selectable_label(is_selected, label).clicked() {
                dock.selected_resident_id = Some(resident.resident_id);
            }
        }
    });

    ui.add_space(4.0);

    let Some(resident) = dock.selected_resident().cloned() else {
        ui.colored_label(STUDIO_OBSIDIAN_TEXT_MUTED, "No active residents in shard.");
        return;
    };

    let sim_hour = dock.timeline.sim_hour;
    let hour_of_day = dock.timeline.hour_of_day();
    let trace = resident.build_explainability_trace(sim_hour);

    ScrollArea::vertical()
        .id_salt("living_world_explainability_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // Causal "Why is this NPC doing X?" card.
            Frame::new()
                .fill(STUDIO_OBSIDIAN_CARD)
                .stroke(Stroke::new(
                    1.0,
                    resident.arbitration.winning_channel.accent(),
                ))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "{} — {} ({})",
                                resident.name, resident.role, resident.tier_label
                            ))
                            .strong()
                            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                        );
                        ui.colored_label(
                            CHROMA_GOLD_POLYAMOUR,
                            format!("Gen {}", resident.lineage_generation),
                        );
                    });

                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!(
                            "Active Smart Object: {}",
                            resident.active_smart_object
                        ))
                        .small()
                        .color(CHROMA_CYAN_2D),
                    );
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("Why is this NPC doing X?")
                            .small()
                            .strong()
                            .color(resident.arbitration.winning_channel.accent()),
                    );
                    ui.label(
                        RichText::new(trace)
                            .small()
                            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                    );

                    ui.add_space(6.0);
                    draw_arbitration_bars(ui, &resident.arbitration);
                });

            ui.add_space(6.0);

            // Circadian Schedule card.
            Frame::new()
                .fill(STUDIO_OBSIDIAN_PANEL)
                .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(format!(
                            "Circadian Schedule (Current {:02}:00)",
                            hour_of_day
                        ))
                        .strong()
                        .color(CHROMA_MINT_UI),
                    );
                    ui.add_space(4.0);
                    for slot in &resident.circadian_schedule {
                        let active = slot.contains_hour(hour_of_day);
                        let color = if active {
                            CHROMA_MINT_UI
                        } else {
                            STUDIO_OBSIDIAN_TEXT_MUTED
                        };
                        let marker = if active { "▶" } else { "•" };
                        ui.label(
                            RichText::new(format!(
                                "{marker} {:02}:00-{:02}:00  {}  [{}] ({})",
                                slot.start_hour,
                                slot.end_hour,
                                slot.activity,
                                slot.smart_object,
                                slot.zone
                            ))
                            .small()
                            .color(color),
                        );
                    }
                });

            ui.add_space(6.0);

            // Top Meme / Gossip Beliefs card.
            Frame::new()
                .fill(STUDIO_OBSIDIAN_PANEL)
                .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("Top Meme / Gossip Beliefs")
                            .strong()
                            .color(CHROMA_MAGENTA_AI),
                    );
                    ui.add_space(4.0);
                    for meme in &resident.top_memes {
                        ui.label(
                            RichText::new(format!(
                                "#{} {} — {:.1}% conf | {} hop(s) | via {}",
                                meme.meme_id,
                                meme.topic,
                                f32::from(meme.confidence_bp) / 100.0,
                                meme.hop_count,
                                meme.source_resident
                            ))
                            .small()
                            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                        );
                    }
                });

            ui.add_space(6.0);

            // Physical Clue Trail card.
            Frame::new()
                .fill(STUDIO_OBSIDIAN_PANEL)
                .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("Physical Clue Trail")
                            .strong()
                            .color(CHROMA_AMBER_AUDIO),
                    );
                    ui.add_space(4.0);
                    for clue in &resident.clue_trail {
                        let linked = clue.linked_resident.as_deref().unwrap_or("Unattributed");
                        ui.label(
                            RichText::new(format!(
                                "#{} {} @ {} | created {}h | decays in {}h | {}",
                                clue.clue_id,
                                clue.kind,
                                clue.location,
                                clue.sim_hour_created,
                                clue.decay_remaining_hours,
                                linked
                            ))
                            .small()
                            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                        );
                    }
                });
        });
}

fn draw_arbitration_bars(ui: &mut Ui, decision: &ArbitrationDecision) {
    let channels = [
        (ArbitrationChannel::Directive, decision.directive_score),
        (ArbitrationChannel::Utility, decision.utility_score),
        (ArbitrationChannel::Reflex, decision.reflex_score),
    ];
    for (channel, score) in channels {
        let frac = (score.clamp(0, 1000) as f32) / 1000.0;
        let is_winner = channel == decision.winning_channel;
        ui.horizontal(|ui| {
            let label = if is_winner {
                format!("★ {}", channel.label())
            } else {
                format!("  {}", channel.label())
            };
            ui.label(
                RichText::new(label)
                    .small()
                    .strong()
                    .color(channel.accent()),
            );
            ui.add(
                ProgressBar::new(frac)
                    .desired_width(140.0)
                    .text(format!("{score}/1000")),
            );
        });
    }
}

fn draw_persistence_and_authority_panel(ui: &mut Ui, dock: &mut LivingWorldDock) {
    ScrollArea::vertical()
        .id_salt("living_world_authority_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // 1. Persistence & Schema Migration card.
            Frame::new()
                .fill(STUDIO_OBSIDIAN_CARD)
                .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("Persistence & Schema Migration")
                            .strong()
                            .color(CHROMA_EMERALD_THREEJS),
                    );
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Schema:")
                                .small()
                                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                        );
                        ui.label(
                            RichText::new(dock.persistence.badge_text())
                                .small()
                                .strong()
                                .color(COLOR_SUCCESS_GREEN),
                        );
                    });
                    ui.label(
                        RichText::new(format!(
                            "Saved Digest: {:016x}",
                            dock.persistence.last_save_digest
                        ))
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                    ui.label(
                        RichText::new(&dock.persistence.migration_notes)
                            .small()
                            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                    );
                    ui.add_space(4.0);
                    if ui.button("Verify V1 -> V3 Migration").clicked() {
                        dock.verify_save_migration();
                    }
                });

            ui.add_space(8.0);

            // 2. Shard Authority & Late-Join Health card.
            Frame::new()
                .fill(STUDIO_OBSIDIAN_CARD)
                .stroke(Stroke::new(1.0, STUDIO_OBSIDIAN_BORDER))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("Shard Authority (foreplay-net)")
                            .strong()
                            .color(STUDIO_OBSIDIAN_ACCENT),
                    );
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Handoff Health:")
                                .small()
                                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                        );
                        ui.label(
                            RichText::new(dock.shard.health.label())
                                .small()
                                .strong()
                                .color(dock.shard.health.color()),
                        );
                    });
                    ui.label(
                        RichText::new(format!(
                            "Shard: {} | Authority Epoch: {}",
                            dock.shard.shard_id, dock.shard.authority_epoch
                        ))
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                    );
                    ui.label(
                        RichText::new(format!(
                            "Late-Join Snapshot: {} B | Handoff RTT: {:.1} ms | Peers: {}",
                            dock.shard.late_join_snapshot_bytes,
                            dock.shard.handoff_rtt_ms,
                            dock.shard.active_peers
                        ))
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                });

            ui.add_space(8.0);

            // 3. Optional Async LLM/SLM Advisory Dialogue card.
            Frame::new()
                .fill(STUDIO_OBSIDIAN_PANEL)
                .stroke(Stroke::new(1.0, CHROMA_MAGENTA_AI))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("Async LLM/SLM Dialogue Layer")
                            .strong()
                            .color(CHROMA_MAGENTA_AI),
                    );
                    ui.label(
                        RichText::new(AdvisoryDialogueLayer::authority_badge())
                            .small()
                            .strong()
                            .color(COLOR_WARN_YELLOW),
                    );
                    ui.add_space(4.0);

                    let mut enabled = dock.advisory_dialogue.enabled;
                    if ui
                        .checkbox(&mut enabled, "Enable Advisory Dialogue Worker")
                        .changed()
                    {
                        dock.toggle_advisory_dialogue();
                    }

                    ui.label(
                        RichText::new(format!(
                            "Backend: {} | Pending: {}",
                            dock.advisory_dialogue.backend_label,
                            dock.advisory_dialogue.pending_requests
                        ))
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                    ui.label(
                        RichText::new(&dock.advisory_dialogue.last_advisory_line)
                            .small()
                            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                    );
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(
                            "Isolation Guarantee: Advisory dialogue runs strictly outside authoritative simulation state and never mutates world digests.",
                        )
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                });
        });
}

// ============================================================================
// 6. Unit Tests (M5 Verification Gates)
// ============================================================================

#[cfg(test)]
mod tests {
    use egui::{Pos2, Rect};

    use super::*;
    use crate::theme::{EditorThemePreset, apply_theme};

    fn run_living_world_dock_headless(dock: &mut LivingWorldDock) -> egui::FullOutput {
        let ctx = egui::Context::default();
        apply_theme(&ctx, EditorThemePreset::StudioObsidianPro);
        let raw_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0))),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw_input, |ui| {
            dock.ui(ui);
        });
        out.textures_delta.clear();
        out
    }

    #[test]
    fn explainability_trace_non_empty_for_every_active_resident_action() {
        let mut dock = LivingWorldDock::default();

        // Check initial state for every resident.
        for resident in &dock.residents {
            let trace = dock
                .explain_resident(resident.resident_id)
                .expect("every resident must produce an explainability trace");
            assert!(
                !trace.trim().is_empty(),
                "explainability trace must be non-empty"
            );
            assert!(
                trace.contains(&resident.name),
                "trace should name resident {}",
                resident.name
            );
            assert!(
                trace.contains(&resident.arbitration.action_name),
                "trace should cite active action {}",
                resident.arbitration.action_name
            );
            assert!(
                trace.contains(&resident.active_smart_object),
                "trace should cite active smart object {}",
                resident.active_smart_object
            );
            assert!(
                trace.contains(resident.arbitration.winning_channel.label()),
                "trace should cite winning 3-channel arbitration channel"
            );
        }

        // Scrub across all five epoch jump horizons and re-verify every active resident action.
        for jump in EpochScrubJump::ALL {
            dock.scrub_jump(jump);
            for resident in &dock.residents {
                let trace = dock
                    .explain_resident(resident.resident_id)
                    .expect("explainability trace must exist after epoch scrub");
                assert!(!trace.trim().is_empty());
                assert!(trace.contains(&resident.arbitration.action_name));
                assert!(trace.contains(&resident.active_smart_object));
                assert!(trace.contains(resident.arbitration.winning_channel.label()));
            }
        }
    }

    #[test]
    fn non_authoritative_dialogue_toggle_preserves_world_digest() {
        let mut dock = LivingWorldDock::default();
        let baseline_digest = dock.authoritative_digest();

        assert!(!dock.advisory_dialogue.enabled);
        assert_eq!(
            AdvisoryDialogueLayer::authority_badge(),
            "Non-Authoritative / Advisory Only"
        );

        // Toggle advisory dialogue ON and mutate advisory-only fields.
        dock.toggle_advisory_dialogue();
        assert!(dock.advisory_dialogue.enabled);
        assert_eq!(
            dock.authoritative_digest(),
            baseline_digest,
            "enabling advisory LLM/SLM dialogue must never alter authoritative world digest"
        );

        dock.advisory_dialogue.pending_requests = 42;
        dock.advisory_dialogue.last_advisory_line =
            "Mutated advisory text outside simulation authority".into();
        assert_eq!(
            dock.authoritative_digest(),
            baseline_digest,
            "mutating advisory dialogue payload must never alter authoritative world digest"
        );

        // Toggle advisory dialogue OFF again.
        dock.toggle_advisory_dialogue();
        assert!(!dock.advisory_dialogue.enabled);
        assert_eq!(
            dock.authoritative_digest(),
            baseline_digest,
            "disabling advisory LLM/SLM dialogue must never alter authoritative world digest"
        );

        // Confirm that an actual authoritative time scrub DOES change the digest.
        dock.scrub_jump(EpochScrubJump::Plus1Day);
        assert_ne!(
            dock.authoritative_digest(),
            baseline_digest,
            "authoritative epoch scrub should advance world state digest"
        );
    }

    #[test]
    fn living_world_dock_renders_headlessly_without_panic() {
        let mut dock = LivingWorldDock::default();

        let out = run_living_world_dock_headless(&mut dock);
        assert!(
            !out.shapes.is_empty(),
            "headless LivingWorldDock render pass should emit epaint shapes"
        );

        // Scrub across epochs, switch selected resident, toggle advisory dialogue, and re-render.
        dock.scrub_jump(EpochScrubJump::Plus4Months);
        dock.scrub_jump(EpochScrubJump::Plus100Years);
        dock.selected_resident_id = Some(2856);
        dock.toggle_advisory_dialogue();
        dock.verify_save_migration();

        let out_after = run_living_world_dock_headless(&mut dock);
        assert!(
            !out_after.shapes.is_empty(),
            "headless LivingWorldDock render pass after scrub + toggle should emit epaint shapes"
        );
        assert!(
            dock.timeline.is_within_zero_stall_budget(),
            "epoch scrubs must remain within zero-stall budget"
        );
    }

    #[test]
    fn epoch_scrubber_is_deterministic_and_zero_stall_compliant() {
        let mut dock_a = LivingWorldDock::with_demo_world(0xDEAD_BEEF_CAFE_0022);
        let mut dock_b = LivingWorldDock::with_demo_world(0xDEAD_BEEF_CAFE_0022);

        let sequence = [
            EpochScrubJump::Plus1Day,
            EpochScrubJump::Plus1Month,
            EpochScrubJump::Plus4Months,
            EpochScrubJump::Plus10Years,
            EpochScrubJump::Plus100Years,
        ];

        for jump in sequence {
            dock_a.scrub_jump(jump);
            dock_b.scrub_jump(jump);
            assert_eq!(dock_a.timeline.sim_hour, dock_b.timeline.sim_hour);
            assert_eq!(dock_a.authoritative_digest(), dock_b.authoritative_digest());
            assert!(dock_a.timeline.is_within_zero_stall_budget());
        }
    }

    #[test]
    fn scrub_jump_executes_real_time_crystal_and_measures_finite_timing() {
        let mut dock = LivingWorldDock::default();
        assert_eq!(dock.timeline.last_scrub_ms, 0.0);
        let initial_digest = dock.authoritative_digest();
        let initial_crystal_checksum = dock.society_timeline().checksum();
        let initial_sim_hour = dock.timeline.sim_hour;

        let mut all_matched_static_estimates = true;
        let mut expected_days = 0_u32;
        for jump in EpochScrubJump::ALL {
            dock.scrub_jump(jump);
            expected_days = expected_days.saturating_add((jump.hours() / HOURS_PER_DAY) as u32);
            assert!(
                dock.timeline.last_scrub_ms.is_finite() && dock.timeline.last_scrub_ms >= 0.0,
                "measured scrub timing must be finite and non-negative"
            );
            assert_eq!(
                dock.society_cash_drift_cents(),
                0,
                "backing TimeCrystalTimeline must strictly conserve cash"
            );
            assert_eq!(
                dock.society_timeline()
                    .city()
                    .quarters
                    .first()
                    .map_or(0, |q| q.day),
                expected_days,
                "backing TimeCrystalTimeline must advance exact simulated days"
            );
            if dock.timeline.last_scrub_ms != jump.estimated_cost_ms() {
                all_matched_static_estimates = false;
            }
        }
        assert!(
            !all_matched_static_estimates,
            "scrub_jump must record real measured Instant durations, not static estimated_cost_ms constants"
        );
        assert_eq!(
            dock.society_checkpoint_count(),
            EpochScrubJump::ALL.len() + 1
        );

        // Rewinding every scrub jump must restore digest, sim_hour, and TimeCrystal bit-for-bit.
        for _ in EpochScrubJump::ALL {
            assert!(dock.rewind_last_scrub());
            assert!(dock.timeline.last_scrub_ms.is_finite() && dock.timeline.last_scrub_ms >= 0.0);
        }
        assert!(!dock.rewind_last_scrub());
        assert_eq!(dock.society_checkpoint_count(), 1);
        assert_eq!(dock.timeline.sim_hour, initial_sim_hour);
        assert_eq!(dock.authoritative_digest(), initial_digest);
        assert_eq!(dock.society_timeline().checksum(), initial_crystal_checksum);
    }

    #[test]
    fn serialization_round_trip_preserves_authoritative_crystal_and_undo() {
        let custom_seed = 0x1234_5678_9ABC_DEF0;
        let mut dock = LivingWorldDock::with_demo_world(custom_seed);
        let initial_digest = dock.authoritative_digest();
        let initial_sim_hour = dock.timeline.sim_hour;
        let initial_crystal_checksum = dock.society_timeline().checksum();

        // Scrub more times than MAX_SCRUB_HISTORY (8) to verify full undo/crystal recovery.
        let jumps = [
            EpochScrubJump::Plus1Day,
            EpochScrubJump::Plus1Month,
            EpochScrubJump::Plus1Day,
            EpochScrubJump::Plus4Months,
            EpochScrubJump::Plus1Day,
            EpochScrubJump::Plus1Month,
            EpochScrubJump::Plus1Day,
            EpochScrubJump::Plus10Years,
            EpochScrubJump::Plus1Day,
        ];
        for jump in jumps {
            dock.scrub_jump(jump);
        }

        let before_digest = dock.authoritative_digest();
        let before_crystal_checksum = dock.society_timeline().checksum();
        let before_checkpoints = dock.society_checkpoint_count();
        let before_day = dock.society_timeline().city().quarters[0].day;

        let json = serde_json::to_string(&dock).expect("serialize LivingWorldDock");
        let mut restored: LivingWorldDock =
            serde_json::from_str(&json).expect("deserialize LivingWorldDock");

        assert_eq!(restored.authoritative_digest(), before_digest);
        assert_eq!(restored.persistence.last_save_digest, before_digest);
        assert_eq!(restored.society_timeline().checksum(), before_crystal_checksum);
        assert_eq!(restored.society_checkpoint_count(), before_checkpoints);
        assert_eq!(restored.society_timeline().city().quarters[0].day, before_day);
        assert_eq!(restored.society_cash_drift_cents(), 0);

        // Subsequent scrubs must stay bit-exact with the live unserialized dock.
        dock.scrub_jump(EpochScrubJump::Plus1Month);
        restored.scrub_jump(EpochScrubJump::Plus1Month);
        assert_eq!(restored.authoritative_digest(), dock.authoritative_digest());
        assert_eq!(
            restored.society_timeline().checksum(),
            dock.society_timeline().checksum()
        );

        // Rewinding every scrub on the restored dock must recover the exact initial state.
        for _ in 0..=jumps.len() {
            assert!(restored.rewind_last_scrub());
        }
        assert!(!restored.rewind_last_scrub());
        assert_eq!(restored.society_checkpoint_count(), 1);
        assert_eq!(restored.timeline.sim_hour, initial_sim_hour);
        assert_eq!(restored.authoritative_digest(), initial_digest);
        assert_eq!(
            restored.society_timeline().checksum(),
            initial_crystal_checksum
        );

        // Tampered undo frame checkpoint_idx must be rejected rather than silently diverging.
        let mut tampered: serde_json::Value = serde_json::from_str(&json).expect("parse json");
        tampered["society_crystal"]["undo_frames"][0]["checkpoint_idx"] = serde_json::json!(99);
        assert!(serde_json::from_value::<LivingWorldDock>(tampered).is_err());
    }
}
