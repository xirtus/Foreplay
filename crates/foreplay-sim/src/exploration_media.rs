// SPDX-License-Identifier: MPL-2.0
//! World inspection, databank/codex, visual novel director, and adaptive music mood director (`foreplay-sim`).
//!
//! Clean-room, headless, deterministic pure-Rust ECS modules:
//! - **Inspection:** [`InspectHotspot`], [`InspectableDef`], [`InspectableCatalog`], [`InspectionSession`],
//!   [`InspectionEvent`] — spherical orbit/zoom inspection and idempotent hotspot reward discovery.
//! - **Databank & Codex:** [`CodexCategory`], [`CodexEntryId`], [`CodexEntryDef`], [`CodexCatalog`],
//!   [`CodexJournal`] — entry unlocking, `u64` unread bitset, category filtering, case-insensitive
//!   keyword search, [`DynamicBookState`] page navigation, and completion tracking.
//! - **Visual Novel:** [`VnPortraitSlot`], [`VnExpression`], [`VnCharacterLayer`], [`VnSceneState`] —
//!   layered atop [`DialogueId`] / [`DialogueNodeId`] with CG backgrounds, portrait slots, 120 Hz
//!   typewriter progression, auto-advance timers, unread skip policies, and choice backlog history.
//! - **Background Music:** [`MusicMood`], [`MusicDirectorInput`], [`MusicCueDirective`], [`MusicCueChanged`],
//!   [`MusicDirectorState`] — 120 Hz anti-thrash hysteresis and smooth vertical stem intensity ramping
//!   emitting deterministic directives for `foreplay-audio::imuse`.

use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

use bevy_ecs::prelude::{Res, ResMut, Resource, World};
use foreplay_core::minigames::DynamicBookState;
use serde::{Deserialize, Serialize};

use crate::clock::DEFAULT_SIM_HZ;
use crate::digest::SimHasher;
use crate::events::SimEventQueue;
use crate::finite_math::clamp_finite_f32;
use crate::ids::StableSimId;
use crate::narrative_orchestrator::{DialogueId, FlagId, SpeakerId};
use crate::social_economy::{AlertnessTier, DialogueNodeId, DialogueOptionId, QuestJournal};

// ============================================================================
// Interned Identifiers
// ============================================================================

macro_rules! define_media_id {
    ($name:ident, $doc:expr) => {
        #[doc = $doc]
        #[derive(
            Debug,
            Clone,
            Copy,
            Default,
            PartialEq,
            Eq,
            PartialOrd,
            Ord,
            Hash,
            Serialize,
            Deserialize,
        )]
        pub struct $name(pub u32);
    };
}

define_media_id!(HotspotId, "Dense interned inspection hotspot identifier.");
define_media_id!(
    InspectableId,
    "Dense interned inspectable object identifier."
);
define_media_id!(
    CodexEntryId,
    "Dense interned databank/codex entry identifier."
);
define_media_id!(
    VnBackgroundId,
    "Dense interned visual novel background CG identifier."
);
define_media_id!(
    MusicCueId,
    "Dense interned interactive music cue identifier."
);

// ============================================================================
// 1. Inspection
// ============================================================================

/// Authored point of interest on an inspectable 3D object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectHotspot {
    /// Hotspot identifier unique within its [`InspectableDef`].
    pub hotspot_id: HotspotId,
    /// Localization key or display label shown on alignment.
    pub label_key: String,
    /// Target orbit yaw in radians.
    pub yaw_rad: f32,
    /// Target orbit pitch in radians (`[-pi/2, pi/2]`).
    pub pitch_rad: f32,
    /// Maximum spherical angular tolerance in radians for hotspot alignment.
    pub tolerance_rad: f32,
    /// Optional codex entry unlocked on first discovery.
    pub unlocks_codex: Option<CodexEntryId>,
    /// Optional quest/narrative flag set on first discovery.
    pub grants_flag: Option<FlagId>,
}

/// Authored inspectable object definition with orbit/zoom limits and hotspots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectableDef {
    /// Inspectable object identifier.
    pub id: InspectableId,
    /// Title or localization key.
    pub title: String,
    /// Minimum allowed zoom distance/factor.
    pub min_zoom: f32,
    /// Maximum allowed zoom distance/factor.
    pub max_zoom: f32,
    /// Initial zoom when opening inspection.
    pub default_zoom: f32,
    /// Initial yaw in radians.
    pub default_yaw_rad: f32,
    /// Initial pitch in radians.
    pub default_pitch_rad: f32,
    /// Hotspots authored on this object.
    pub hotspots: Vec<InspectHotspot>,
}

/// Catalog of authored [`InspectableDef`] objects.
#[derive(Resource, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct InspectableCatalog {
    items: BTreeMap<InspectableId, InspectableDef>,
}

impl InspectableCatalog {
    /// Creates an empty inspectable catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces an inspectable object definition.
    pub fn register(&mut self, def: InspectableDef) {
        self.items.insert(def.id, def);
    }

    /// Looks up an inspectable object definition by ID.
    #[must_use]
    pub fn get(&self, id: InspectableId) -> Option<&InspectableDef> {
        self.items.get(&id)
    }
}

/// Typed event emitted during object inspection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum InspectionEvent {
    /// Opened an inspection session on `inspectable`.
    SessionStarted { inspectable: InspectableId },
    /// Aligned with a previously undiscovered hotspot and granted its rewards.
    HotspotInspected {
        inspectable: InspectableId,
        hotspot_id: HotspotId,
        unlocked_codex: Option<CodexEntryId>,
        granted_flag: Option<FlagId>,
    },
    /// Closed the active inspection session.
    SessionClosed { inspectable: InspectableId },
}

/// Stateful orbit/zoom inspection session with idempotent hotspot reward discovery.
///
/// In Bevy `0.20`, deriving [`Resource`] also implements `Component`, so this type can be
/// used either as a singleton `World` resource or attached to entities.
#[derive(Resource, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct InspectionSession {
    /// Currently inspected object, if active.
    pub active_inspectable: Option<InspectableId>,
    /// Current orbit yaw in `[0, 2π)`.
    pub yaw_rad: f32,
    /// Current orbit pitch in `[-π/2, π/2]`.
    pub pitch_rad: f32,
    /// Current clamped zoom level.
    pub zoom: f32,
    /// Persistent map of discovered hotspots per inspectable object.
    pub discovered_hotspots: BTreeMap<InspectableId, BTreeSet<HotspotId>>,
}

impl InspectionSession {
    /// Creates an idle inspection session.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Begins inspecting `def` at its default orbit and zoom angles.
    pub fn begin(&mut self, def: &InspectableDef) -> Vec<InspectionEvent> {
        self.active_inspectable = Some(def.id);
        self.set_view(
            def,
            def.default_yaw_rad,
            def.default_pitch_rad,
            def.default_zoom,
        );
        vec![InspectionEvent::SessionStarted {
            inspectable: def.id,
        }]
    }

    /// Closes the active inspection session if one is open.
    pub fn close(&mut self) -> Option<InspectionEvent> {
        let id = self.active_inspectable.take()?;
        Some(InspectionEvent::SessionClosed { inspectable: id })
    }

    /// Applies relative orbit/zoom deltas clamped to `def`'s zoom bounds and pitch limits.
    pub fn orbit_and_zoom(
        &mut self,
        def: &InspectableDef,
        delta_yaw_rad: f32,
        delta_pitch_rad: f32,
        delta_zoom: f32,
    ) {
        let next_yaw = if delta_yaw_rad.is_finite() {
            self.yaw_rad + delta_yaw_rad
        } else {
            self.yaw_rad
        };
        let next_pitch = if delta_pitch_rad.is_finite() {
            self.pitch_rad + delta_pitch_rad
        } else {
            self.pitch_rad
        };
        let next_zoom = if delta_zoom.is_finite() {
            self.zoom + delta_zoom
        } else {
            self.zoom
        };
        self.set_view(def, next_yaw, next_pitch, next_zoom);
    }

    /// Sets absolute orbit angles and zoom, wrapping yaw to `[0, 2π)` and clamping pitch/zoom.
    pub fn set_view(&mut self, def: &InspectableDef, yaw_rad: f32, pitch_rad: f32, zoom: f32) {
        self.yaw_rad = wrap_yaw_tau(yaw_rad);
        self.pitch_rad = if pitch_rad.is_finite() {
            pitch_rad.clamp(-FRAC_PI_2, FRAC_PI_2)
        } else {
            0.0
        };
        let (min_z, max_z) = normalized_zoom_bounds(def.min_zoom, def.max_zoom);
        self.zoom = if zoom.is_finite() {
            zoom.clamp(min_z, max_z)
        } else {
            min_z
        };
    }

    /// Returns `true` if `hotspot_id` on `inspectable_id` has already been discovered.
    #[must_use]
    pub fn is_hotspot_discovered(
        &self,
        inspectable_id: InspectableId,
        hotspot_id: HotspotId,
    ) -> bool {
        self.discovered_hotspots
            .get(&inspectable_id)
            .is_some_and(|set| set.contains(&hotspot_id))
    }

    /// Returns all hotspots on `def` currently within spherical alignment tolerance.
    #[must_use]
    pub fn aligned_hotspots(&self, def: &InspectableDef) -> Vec<HotspotId> {
        def.hotspots
            .iter()
            .filter(|h| is_hotspot_aligned(self.yaw_rad, self.pitch_rad, h))
            .map(|h| h.hotspot_id)
            .collect()
    }

    /// Checks aligned hotspots on `def`, emitting [`InspectionEvent::HotspotInspected`] and
    /// applying codex/flag rewards once per `(inspectable, hotspot)` pair.
    pub fn probe_alignment(
        &mut self,
        def: &InspectableDef,
        mut codex: Option<&mut CodexJournal>,
        mut quest_journal: Option<&mut QuestJournal>,
    ) -> Vec<InspectionEvent> {
        if self.active_inspectable != Some(def.id) {
            return Vec::new();
        }

        let mut events = Vec::new();
        for hotspot in &def.hotspots {
            if !is_hotspot_aligned(self.yaw_rad, self.pitch_rad, hotspot) {
                continue;
            }
            let discovered = self.discovered_hotspots.entry(def.id).or_default();
            if !discovered.insert(hotspot.hotspot_id) {
                continue;
            }

            let unlocked_codex = hotspot.unlocks_codex.and_then(|entry_id| {
                if let Some(journal) = codex.as_deref_mut() {
                    if journal.unlock(entry_id) {
                        Some(entry_id)
                    } else {
                        None
                    }
                } else {
                    Some(entry_id)
                }
            });

            let granted_flag = hotspot.grants_flag.and_then(|flag_id| {
                if let Some(journal) = quest_journal.as_deref_mut() {
                    if !journal.has_flag(flag_id) {
                        journal.set_flag(flag_id, true);
                        Some(flag_id)
                    } else {
                        None
                    }
                } else {
                    Some(flag_id)
                }
            });

            events.push(InspectionEvent::HotspotInspected {
                inspectable: def.id,
                hotspot_id: hotspot.hotspot_id,
                unlocked_codex,
                granted_flag,
            });
        }
        events
    }

    /// Computes a canonical FNV-1a digest of the inspection session state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = SimHasher::new();
        match self.active_inspectable {
            Some(id) => {
                h.write_bool(true);
                h.write_u32(id.0);
            }
            None => h.write_bool(false),
        }
        h.write_f32(self.yaw_rad);
        h.write_f32(self.pitch_rad);
        h.write_f32(self.zoom);
        h.write_u32(self.discovered_hotspots.len() as u32);
        for (insp_id, hotspots) in &self.discovered_hotspots {
            h.write_u32(insp_id.0);
            h.write_u32(hotspots.len() as u32);
            for hs in hotspots {
                h.write_u32(hs.0);
            }
        }
        h.finish()
    }
}

fn wrap_yaw_tau(yaw_rad: f32) -> f32 {
    if !yaw_rad.is_finite() {
        return 0.0;
    }
    let mut wrapped = yaw_rad.rem_euclid(TAU);
    if wrapped >= TAU {
        wrapped -= TAU;
    }
    if wrapped < 0.0 {
        wrapped = 0.0;
    }
    wrapped
}

fn normalized_zoom_bounds(min_zoom: f32, max_zoom: f32) -> (f32, f32) {
    let min_v = if min_zoom.is_finite() {
        min_zoom.max(0.05)
    } else {
        0.5
    };
    let max_v = if max_zoom.is_finite() {
        max_zoom.max(min_v)
    } else {
        min_v.max(2.0)
    };
    (min_v, max_v)
}

fn spherical_angular_distance(yaw_a: f32, pitch_a: f32, yaw_b: f32, pitch_b: f32) -> f32 {
    let (sin_pa, cos_pa) = (pitch_a.sin(), pitch_a.cos());
    let (sin_pb, cos_pb) = (pitch_b.sin(), pitch_b.cos());
    let dot = (sin_pa * sin_pb + cos_pa * cos_pb * (yaw_a - yaw_b).cos()).clamp(-1.0, 1.0);
    dot.acos()
}

fn is_hotspot_aligned(yaw_rad: f32, pitch_rad: f32, hotspot: &InspectHotspot) -> bool {
    if !hotspot.tolerance_rad.is_finite() || hotspot.tolerance_rad < 0.0 {
        return false;
    }
    let dist = spherical_angular_distance(
        yaw_rad,
        pitch_rad,
        wrap_yaw_tau(hotspot.yaw_rad),
        clamp_finite_f32(hotspot.pitch_rad, -FRAC_PI_2, FRAC_PI_2, 0.0),
    );
    dist.is_finite() && dist <= hotspot.tolerance_rad
}

// ============================================================================
// 2. Databank & Codex
// ============================================================================

/// High-level organizational category for databank / codex entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CodexCategory {
    Lore,
    Bestiary,
    Locations,
    Items,
    Tutorials,
    People,
}

/// Authored codex entry definition with multi-page body text and cross-references.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodexEntryDef {
    /// Entry identifier.
    pub id: CodexEntryId,
    /// Category used for filtering tabs.
    pub category: CodexCategory,
    /// Display title or localization key.
    pub title: String,
    /// Pre-paginated text pages rendered via [`DynamicBookState`].
    pub pages: Vec<String>,
    /// Related cross-referenced codex entries.
    pub related: Vec<CodexEntryId>,
}

/// Catalog of all authored codex entries.
#[derive(Resource, Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodexCatalog {
    entries: BTreeMap<CodexEntryId, CodexEntryDef>,
}

impl CodexCatalog {
    /// Creates an empty codex catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces a codex entry.
    pub fn register(&mut self, entry: CodexEntryDef) {
        self.entries.insert(entry.id, entry);
    }

    /// Looks up a codex entry by ID.
    #[must_use]
    pub fn get(&self, id: CodexEntryId) -> Option<&CodexEntryDef> {
        self.entries.get(&id)
    }

    /// Total number of authored entries in the catalog.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the catalog has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns all entries ordered by [`CodexEntryId`].
    #[must_use]
    pub fn entries(&self) -> &BTreeMap<CodexEntryId, CodexEntryDef> {
        &self.entries
    }

    /// Returns all entries matching `category` ordered by [`CodexEntryId`].
    #[must_use]
    pub fn entries_in_category(&self, category: CodexCategory) -> Vec<&CodexEntryDef> {
        self.entries
            .values()
            .filter(|e| e.category == category)
            .collect()
    }
}

/// Player codex progression, unread `u64` bitset, search/filter queries, and active [`DynamicBookState`] reader.
#[derive(Resource, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CodexJournal {
    unlocked: BTreeSet<CodexEntryId>,
    unread_bits: Vec<u64>,
    active_entry: Option<CodexEntryId>,
    active_book: Option<DynamicBookState>,
}

impl CodexJournal {
    /// Creates an empty codex journal.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Unlocks `id` and marks it unread in the unread bitset.
    /// Returns `true` if `id` was newly unlocked, `false` if already unlocked.
    pub fn unlock(&mut self, id: CodexEntryId) -> bool {
        if !self.unlocked.insert(id) {
            return false;
        }
        self.set_unread_bit(id, true);
        true
    }

    /// Returns `true` if `id` has been unlocked.
    #[must_use]
    pub fn is_unlocked(&self, id: CodexEntryId) -> bool {
        self.unlocked.contains(&id)
    }

    /// Returns all unlocked entry IDs in deterministic ascending order.
    #[must_use]
    pub fn unlocked_ids(&self) -> Vec<CodexEntryId> {
        self.unlocked.iter().copied().collect()
    }

    /// Returns `true` if `id` has its unread bit set.
    #[must_use]
    pub fn is_unread(&self, id: CodexEntryId) -> bool {
        let word_idx = (id.0 as usize) / 64;
        let bit_idx = (id.0 as usize) % 64;
        self.unread_bits
            .get(word_idx)
            .is_some_and(|word| (word & (1u64 << bit_idx)) != 0)
    }

    /// Clears the unread bit for `id`. Returns `true` if it was previously unread.
    pub fn mark_read(&mut self, id: CodexEntryId) -> bool {
        let was_unread = self.is_unread(id);
        if was_unread {
            self.set_unread_bit(id, false);
        }
        was_unread
    }

    /// Returns the total number of unread entries in the bitset.
    #[must_use]
    pub fn unread_count(&self) -> usize {
        self.unread_bits
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    /// Returns read-only access to the underlying `u64` unread bitset words.
    #[must_use]
    pub fn unread_bitset_words(&self) -> &[u64] {
        &self.unread_bits
    }

    /// Returns unlocked entries in `category` sorted by [`CodexEntryId`].
    #[must_use]
    pub fn filter_by_category(
        &self,
        catalog: &CodexCatalog,
        category: CodexCategory,
    ) -> Vec<CodexEntryId> {
        catalog
            .entries()
            .iter()
            .filter(|(id, def)| def.category == category && self.is_unlocked(**id))
            .map(|(id, _)| *id)
            .collect()
    }

    /// Performs a case-insensitive keyword search across entry titles and pages.
    ///
    /// Optionally restricts matches to `category` and/or unlocked-only entries.
    #[must_use]
    pub fn search(
        &self,
        catalog: &CodexCatalog,
        keyword: &str,
        category: Option<CodexCategory>,
        unlocked_only: bool,
    ) -> Vec<CodexEntryId> {
        let needle = keyword.trim().to_lowercase();
        catalog
            .entries()
            .iter()
            .filter(|(id, def)| {
                if unlocked_only && !self.is_unlocked(**id) {
                    return false;
                }
                if let Some(cat) = category
                    && def.category != cat
                {
                    return false;
                }
                if needle.is_empty() {
                    return true;
                }
                if def.title.to_lowercase().contains(&needle) {
                    return true;
                }
                def.pages
                    .iter()
                    .any(|page| page.to_lowercase().contains(&needle))
            })
            .map(|(id, _)| *id)
            .collect()
    }

    /// Returns completion percentage in `0.0..=100.0` against `catalog`.
    #[must_use]
    pub fn completion_percentage(&self, catalog: &CodexCatalog) -> f32 {
        if catalog.is_empty() {
            return 0.0;
        }
        let unlocked_in_catalog = catalog
            .entries()
            .keys()
            .filter(|id| self.is_unlocked(**id))
            .count();
        ((unlocked_in_catalog as f32) / (catalog.len() as f32) * 100.0).clamp(0.0, 100.0)
    }

    /// Opens an unlocked codex entry in [`DynamicBookState`] for spread/page navigation and marks it read.
    pub fn open_entry_book(
        &mut self,
        catalog: &CodexCatalog,
        id: CodexEntryId,
    ) -> Option<&DynamicBookState> {
        if !self.is_unlocked(id) {
            return None;
        }
        let def = catalog.get(id)?;
        self.mark_read(id);
        let book = DynamicBookState::from_pages(def.title.clone(), def.pages.clone());
        self.active_entry = Some(id);
        self.active_book = Some(book);
        self.active_book.as_ref()
    }

    /// Closes the currently open [`DynamicBookState`] reader.
    pub fn close_book(&mut self) {
        self.active_entry = None;
        self.active_book = None;
    }

    /// Returns the currently open [`CodexEntryId`], if any.
    #[must_use]
    pub const fn active_entry(&self) -> Option<CodexEntryId> {
        self.active_entry
    }

    /// Read-only access to the active [`DynamicBookState`].
    #[must_use]
    pub const fn active_book(&self) -> Option<&DynamicBookState> {
        self.active_book.as_ref()
    }

    /// Mutable access to the active [`DynamicBookState`] for page turns, stepping, and bookmarks.
    pub fn active_book_mut(&mut self) -> Option<&mut DynamicBookState> {
        self.active_book.as_mut()
    }

    /// Computes a canonical FNV-1a digest of unlocked entries and unread state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = SimHasher::new();
        h.write_u32(self.unlocked.len() as u32);
        for id in &self.unlocked {
            h.write_u32(id.0);
        }
        h.write_u32(self.unread_bits.len() as u32);
        for &word in &self.unread_bits {
            h.write_u64(word);
        }
        match self.active_entry {
            Some(id) => {
                h.write_bool(true);
                h.write_u32(id.0);
            }
            None => h.write_bool(false),
        }
        if let Some(book) = &self.active_book {
            h.write_bool(true);
            h.write_u32(book.current_spread_index() as u32);
            h.write_u32(book.page_count() as u32);
        } else {
            h.write_bool(false);
        }
        h.finish()
    }

    fn set_unread_bit(&mut self, id: CodexEntryId, unread: bool) {
        let word_idx = (id.0 as usize) / 64;
        let bit_idx = (id.0 as usize) % 64;
        let mask = 1u64 << bit_idx;
        if unread {
            if word_idx >= self.unread_bits.len() {
                self.unread_bits.resize(word_idx + 1, 0);
            }
            self.unread_bits[word_idx] |= mask;
        } else if let Some(word) = self.unread_bits.get_mut(word_idx) {
            *word &= !mask;
        }
    }
}

// ============================================================================
// 3. Visual Novel
// ============================================================================

/// Screen-space portrait slot for visual novel stage direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum VnPortraitSlot {
    Left,
    Center,
    Right,
}

/// Facial/emotional portrait variant.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum VnExpression {
    #[default]
    Neutral,
    Happy,
    Angry,
    Sad,
    Surprised,
    Thinking,
}

/// Active portrait layer positioned in one [`VnPortraitSlot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VnCharacterLayer {
    /// Speaker rendered in this portrait slot.
    pub speaker: SpeakerId,
    /// Stage slot occupied by this speaker.
    pub slot: VnPortraitSlot,
    /// Active expression pose.
    pub expression: VnExpression,
    /// Whether this portrait is illuminated as the active speaker.
    pub highlighted: bool,
}

/// Policy controlling whether fast-skip may advance through unread dialogue nodes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VnSkipPolicy {
    /// Skip only nodes already seen in `read_nodes`.
    #[default]
    ReadOnly,
    /// Allow skipping both read and unread nodes.
    AllowUnread,
}

/// Outcome returned by [`VnSceneState::step_tick`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VnStepOutcome {
    /// Scene idle or waiting for player input.
    Idle,
    /// Typewriter revealed one or more additional characters this tick.
    RevealedChars {
        visible_chars: u32,
        total_chars: u32,
    },
    /// Typewriter finished and auto-advance dwell timer expired.
    AutoAdvanceReady,
    /// Skip policy permits immediate advance to the next node.
    SkipAdvanceReady,
}

/// Historical dialogue line + optional chosen option recorded in the VN backlog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VnBacklogEntry {
    pub dialogue: DialogueId,
    pub node: DialogueNodeId,
    pub speaker: SpeakerId,
    pub text: String,
    pub chosen_option: Option<DialogueOptionId>,
    pub chosen_label: Option<String>,
}

/// Stateful Visual Novel presentation layer synchronized atop [`DialogueId`] / [`DialogueNodeId`].
#[derive(Resource, Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VnSceneState {
    /// Active dialogue graph ID, if presenting.
    pub dialogue: Option<DialogueId>,
    /// Active dialogue node ID, if presenting.
    pub node: Option<DialogueNodeId>,
    /// Active background CG identifier.
    pub background_cg: Option<VnBackgroundId>,
    /// Active portraits keyed by [`VnPortraitSlot`].
    pub portraits: BTreeMap<VnPortraitSlot, VnCharacterLayer>,
    /// Full unclipped line text for the active node.
    pub full_text: String,
    /// Cached character count of `full_text`.
    pub total_chars: u32,
    /// Number of currently revealed characters.
    pub visible_chars: u32,
    /// Simulation ticks between consecutive typewriter character reveals (`>= 1`).
    pub typewriter_ticks_per_char: u32,
    /// Accumulated ticks since last revealed character.
    pub typewriter_tick_accum: u32,
    /// Optional auto-advance dwell threshold in ticks once typewriter finishes.
    pub auto_advance_ticks: Option<u32>,
    /// Ticks elapsed since typewriter finished while `auto_mode` is enabled.
    pub auto_advance_elapsed_ticks: u32,
    /// Whether automatic advancement is enabled.
    pub auto_mode: bool,
    /// Policy governing fast-skip behavior on unread nodes.
    pub skip_unread_policy: VnSkipPolicy,
    /// Whether fast-skip is currently held/toggled active.
    pub skip_active: bool,
    /// Set of `(DialogueId, DialogueNodeId)` pairs already read by the player.
    pub read_nodes: BTreeSet<(DialogueId, DialogueNodeId)>,
    /// Ordered history of presented lines and player choices.
    pub backlog: Vec<VnBacklogEntry>,
}

impl Default for VnSceneState {
    fn default() -> Self {
        Self {
            dialogue: None,
            node: None,
            background_cg: None,
            portraits: BTreeMap::new(),
            full_text: String::new(),
            total_chars: 0,
            visible_chars: 0,
            typewriter_ticks_per_char: 3,
            typewriter_tick_accum: 0,
            auto_advance_ticks: Some(DEFAULT_SIM_HZ),
            auto_advance_elapsed_ticks: 0,
            auto_mode: false,
            skip_unread_policy: VnSkipPolicy::ReadOnly,
            skip_active: false,
            read_nodes: BTreeSet::new(),
            backlog: Vec::new(),
        }
    }
}

impl VnSceneState {
    /// Creates an idle Visual Novel scene state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Presents a dialogue node line, resets typewriter progress, updates speaker highlight,
    /// and appends an entry to `backlog`.
    pub fn present_node(
        &mut self,
        dialogue: DialogueId,
        node: DialogueNodeId,
        speaker: SpeakerId,
        text: impl Into<String>,
        background_cg: Option<VnBackgroundId>,
    ) {
        let text = text.into();
        let total_chars = text.chars().count() as u32;

        self.dialogue = Some(dialogue);
        self.node = Some(node);
        if background_cg.is_some() {
            self.background_cg = background_cg;
        }
        self.full_text = text.clone();
        self.total_chars = total_chars;
        self.visible_chars = 0;
        self.typewriter_tick_accum = 0;
        self.auto_advance_elapsed_ticks = 0;
        self.highlight_speaker(speaker);

        self.backlog.push(VnBacklogEntry {
            dialogue,
            node,
            speaker,
            text,
            chosen_option: None,
            chosen_label: None,
        });
    }

    /// Places or updates a character portrait in `layer.slot`.
    pub fn set_portrait(&mut self, layer: VnCharacterLayer) {
        self.portraits.insert(layer.slot, layer);
    }

    /// Removes any portrait occupying `slot`.
    pub fn clear_portrait(&mut self, slot: VnPortraitSlot) -> Option<VnCharacterLayer> {
        self.portraits.remove(&slot)
    }

    /// Highlights portraits belonging to `speaker` and dims all other slots.
    pub fn highlight_speaker(&mut self, speaker: SpeakerId) {
        for layer in self.portraits.values_mut() {
            layer.highlighted = layer.speaker == speaker;
        }
    }

    /// Records the player's chosen option onto the latest backlog entry for the active node.
    pub fn record_choice(&mut self, option: DialogueOptionId, label: impl Into<String>) -> bool {
        let (Some(d), Some(n)) = (self.dialogue, self.node) else {
            return false;
        };
        if let Some(entry) = self
            .backlog
            .iter_mut()
            .rev()
            .find(|e| e.dialogue == d && e.node == n)
        {
            entry.chosen_option = Some(option);
            entry.chosen_label = Some(label.into());
            return true;
        }
        false
    }

    /// Marks the currently presented `(dialogue, node)` pair as read.
    pub fn mark_current_node_read(&mut self) {
        if let (Some(d), Some(n)) = (self.dialogue, self.node) {
            self.read_nodes.insert((d, n));
        }
    }

    /// Returns `true` if fast-skip is permitted on the currently active node.
    #[must_use]
    pub fn can_skip_current(&self) -> bool {
        let (Some(d), Some(n)) = (self.dialogue, self.node) else {
            return false;
        };
        match self.skip_unread_policy {
            VnSkipPolicy::AllowUnread => true,
            VnSkipPolicy::ReadOnly => self.read_nodes.contains(&(d, n)),
        }
    }

    /// Immediately reveals the entire active line.
    pub fn complete_typewriter(&mut self) {
        self.visible_chars = self.total_chars;
        self.typewriter_tick_accum = 0;
    }

    /// Returns `true` when all characters of the active line are visible.
    #[must_use]
    pub const fn is_typewriter_complete(&self) -> bool {
        self.visible_chars >= self.total_chars
    }

    /// Returns the currently revealed UTF-8 prefix slice of `full_text`.
    #[must_use]
    pub fn visible_text(&self) -> &str {
        if self.visible_chars >= self.total_chars {
            return &self.full_text;
        }
        let target = self.visible_chars as usize;
        match self.full_text.char_indices().nth(target) {
            Some((byte_idx, _)) => &self.full_text[..byte_idx],
            None => &self.full_text,
        }
    }

    /// Advances Visual Novel typewriter, skip, and auto-advance timers by 1 tick (120 Hz).
    pub fn step_tick(&mut self) -> VnStepOutcome {
        if self.dialogue.is_none() || self.node.is_none() {
            return VnStepOutcome::Idle;
        }

        if self.skip_active && self.can_skip_current() {
            self.complete_typewriter();
            return VnStepOutcome::SkipAdvanceReady;
        }

        if !self.is_typewriter_complete() {
            let interval = self.typewriter_ticks_per_char.max(1);
            self.typewriter_tick_accum = self.typewriter_tick_accum.saturating_add(1);
            if self.typewriter_tick_accum >= interval {
                self.typewriter_tick_accum -= interval;
                self.visible_chars = (self.visible_chars + 1).min(self.total_chars);
                return VnStepOutcome::RevealedChars {
                    visible_chars: self.visible_chars,
                    total_chars: self.total_chars,
                };
            }
            return VnStepOutcome::Idle;
        }

        if self.auto_mode
            && let Some(delay) = self.auto_advance_ticks
        {
            self.auto_advance_elapsed_ticks = self.auto_advance_elapsed_ticks.saturating_add(1);
            if self.auto_advance_elapsed_ticks >= delay {
                return VnStepOutcome::AutoAdvanceReady;
            }
        }

        VnStepOutcome::Idle
    }

    /// Computes a canonical FNV-1a digest of the Visual Novel state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = SimHasher::new();
        h.write_u32(self.dialogue.map_or(u32::MAX, |d| d.0));
        h.write_u32(self.node.map_or(u32::MAX, |n| n.0));
        h.write_u32(self.background_cg.map_or(u32::MAX, |bg| bg.0));
        h.write_u32(self.visible_chars);
        h.write_u32(self.total_chars);
        h.write_u32(self.auto_advance_elapsed_ticks);
        h.write_bool(self.auto_mode);
        h.write_u8(self.skip_unread_policy as u8);
        h.write_bool(self.skip_active);
        h.write_u32(self.read_nodes.len() as u32);
        for &(dialogue_id, node_id) in &self.read_nodes {
            h.write_u32(dialogue_id.0);
            h.write_u32(node_id.0);
        }
        h.write_u32(self.portraits.len() as u32);
        for (slot, layer) in &self.portraits {
            h.write_u8(*slot as u8);
            h.write_u32(layer.speaker.0);
            h.write_u8(layer.expression as u8);
            h.write_bool(layer.highlighted);
        }
        h.write_u32(self.backlog.len() as u32);
        for entry in &self.backlog {
            h.write_u32(entry.dialogue.0);
            h.write_u32(entry.node.0);
            h.write_u32(entry.speaker.0);
            h.write_bytes(entry.text.as_bytes());
            h.write_u32(entry.chosen_option.map_or(u32::MAX, |o| o.0));
        }
        h.finish()
    }
}

// ============================================================================
// 4. Background Music Director
// ============================================================================

/// Time-of-day phase influencing ambient explore/stealth music cues.
/// Re-exported from [`crate::world_env::DayPhase`] so `foreplay-sim` has a single canonical type.
pub use crate::world_env::DayPhase;

/// High-level adaptive music mood resolved from world and combat state.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum MusicMood {
    #[default]
    Silent,
    Explore,
    Town,
    Stealth,
    Combat,
    Boss,
    Victory,
    Cutscene,
}

impl MusicMood {
    const fn priority_rank(self) -> u8 {
        match self {
            Self::Silent => 0,
            Self::Town => 1,
            Self::Explore => 2,
            Self::Victory => 3,
            Self::Stealth => 4,
            Self::Combat => 5,
            Self::Boss => 6,
            Self::Cutscene => 7,
        }
    }

    const fn default_cue_id(self, day_phase: DayPhase) -> MusicCueId {
        let base = match self {
            Self::Silent => 0,
            Self::Explore => 100,
            Self::Town => 200,
            Self::Stealth => 300,
            Self::Combat => 400,
            Self::Boss => 500,
            Self::Victory => 600,
            Self::Cutscene => 700,
        };
        let phase_offset = match (self, day_phase) {
            (Self::Explore | Self::Town | Self::Stealth, DayPhase::Night) => 1,
            (Self::Explore | Self::Town | Self::Stealth, DayPhase::Dawn | DayPhase::Dusk) => 2,
            _ => 0,
        };
        MusicCueId(base + phase_offset)
    }
}

/// Per-tick world state inputs sampled by [`MusicDirectorState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MusicDirectorInput {
    /// Ambient mood authored on the current region volume.
    pub region_mood: MusicMood,
    /// Highest active AI perception alertness tier among nearby hostiles.
    pub max_alert_tier: AlertnessTier,
    /// Whether an active combat wave encounter is running.
    pub wave_active: bool,
    /// Whether a boss encounter is currently active.
    pub boss_active: bool,
    /// Whether the player is in a dialogue conversation (applies stem ducking).
    pub in_dialogue: bool,
    /// Current time-of-day phase.
    pub day_phase: DayPhase,
}

impl Default for MusicDirectorInput {
    fn default() -> Self {
        Self {
            region_mood: MusicMood::default(),
            max_alert_tier: AlertnessTier::default(),
            wave_active: false,
            boss_active: false,
            in_dialogue: false,
            // Preserve the pre-dedup default of `Day` (world_env::DayPhase defaults to Dawn).
            day_phase: DayPhase::Day,
        }
    }
}

/// Deterministic cue & vertical stem directive emitted for `foreplay-audio::imuse`.
///
/// Stem indices correspond to `foreplay-audio::imuse::StemRole`:
/// `[ExploreStem, StealthPulseStem, CombatPercussionStem, BossChoirStem]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MusicCueDirective {
    /// Selected cue identifier.
    pub cue_id: MusicCueId,
    /// Target master intensity in `0.0..=1.0`.
    pub intensity: f32,
    /// Target vertical stem weights `[Explore, StealthPulse, CombatPercussion, BossChoir]`.
    pub target_stem_weights: [f32; 4],
    /// When `true`, `foreplay-audio::imuse` quantizes cue switch to the next musical bar.
    pub transition_quantize_bar: bool,
}

/// Event emitted when [`MusicDirectorState`] commits a mood/cue transition after hysteresis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MusicCueChanged {
    pub previous_mood: MusicMood,
    pub new_mood: MusicMood,
    pub directive: MusicCueDirective,
}

/// Tuning parameters for 120 Hz music hysteresis and stem ramping.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MusicDirectorConfig {
    /// Required consecutive 120 Hz ticks before escalating into Stealth/Combat/Boss.
    pub escalate_dwell_ticks: u32,
    /// Required consecutive 120 Hz ticks before de-escalating out of active tension/combat.
    pub deescalate_dwell_ticks: u32,
    /// Required consecutive 120 Hz ticks before entering `Cutscene` (`1` = immediate).
    pub cutscene_dwell_ticks: u32,
    /// Maximum stem weight & intensity slew per second (`1.0` = 1s full sweep).
    pub stem_ramp_rate_per_sec: f32,
    /// Multiplier applied to intensity during dialogue.
    pub dialogue_duck_scale: f32,
}

impl Default for MusicDirectorConfig {
    fn default() -> Self {
        Self {
            escalate_dwell_ticks: 12,
            deescalate_dwell_ticks: 180,
            cutscene_dwell_ticks: 1,
            stem_ramp_rate_per_sec: 1.5,
            dialogue_duck_scale: 0.55,
        }
    }
}

/// Deterministic 120 Hz adaptive music mood director with anti-thrash hysteresis and stem ramping.
#[derive(Resource, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MusicDirectorState {
    pub config: MusicDirectorConfig,
    pub active_mood: MusicMood,
    pub active_cue_id: MusicCueId,
    pub pending_mood: Option<MusicMood>,
    pub pending_ticks: u32,
    pub smoothed_intensity: f32,
    pub smoothed_stem_weights: [f32; 4],
    pub target_directive: MusicCueDirective,
}

impl Default for MusicDirectorState {
    fn default() -> Self {
        Self::new(MusicDirectorConfig::default())
    }
}

impl MusicDirectorState {
    /// Creates a new music director initialized in [`MusicMood::Silent`].
    #[must_use]
    pub fn new(config: MusicDirectorConfig) -> Self {
        let initial_directive = MusicCueDirective {
            cue_id: MusicMood::Silent.default_cue_id(DayPhase::Day),
            intensity: 0.0,
            target_stem_weights: [0.0; 4],
            transition_quantize_bar: false,
        };
        Self {
            config,
            active_mood: MusicMood::Silent,
            active_cue_id: initial_directive.cue_id,
            pending_mood: None,
            pending_ticks: 0,
            smoothed_intensity: 0.0,
            smoothed_stem_weights: [0.0; 4],
            target_directive: initial_directive,
        }
    }

    /// Resolves the instantaneous desired [`MusicMood`] from world inputs without hysteresis.
    #[must_use]
    pub fn resolve_desired_mood(input: MusicDirectorInput) -> MusicMood {
        if input.region_mood == MusicMood::Cutscene {
            return MusicMood::Cutscene;
        }
        if input.boss_active {
            return MusicMood::Boss;
        }
        if input.wave_active || input.max_alert_tier == AlertnessTier::Combat {
            return MusicMood::Combat;
        }
        if matches!(
            input.max_alert_tier,
            AlertnessTier::Suspicious | AlertnessTier::Alerted
        ) {
            return MusicMood::Stealth;
        }
        input.region_mood
    }

    /// Advances the music director by 1 canonical 120 Hz tick.
    ///
    /// Returns `Some(MusicCueChanged)` when hysteresis commits a mood transition.
    pub fn step_tick(&mut self, input: MusicDirectorInput) -> Option<MusicCueChanged> {
        let desired = Self::resolve_desired_mood(input);
        let mut changed_event = None;

        if desired == self.active_mood {
            self.pending_mood = None;
            self.pending_ticks = 0;
        } else {
            if self.pending_mood == Some(desired) {
                self.pending_ticks = self.pending_ticks.saturating_add(1);
            } else {
                self.pending_mood = Some(desired);
                self.pending_ticks = 1;
            }

            let required_ticks = self.required_dwell_ticks(self.active_mood, desired).max(1);
            if self.pending_ticks >= required_ticks {
                let previous_mood = self.active_mood;
                self.active_mood = desired;
                self.pending_mood = None;
                self.pending_ticks = 0;

                let directive = self.compute_directive(desired, input);
                self.active_cue_id = directive.cue_id;
                self.target_directive = directive;

                changed_event = Some(MusicCueChanged {
                    previous_mood,
                    new_mood: desired,
                    directive,
                });
            }
        }

        // Always update target stem weights/intensity for current active mood (e.g. dialogue ducking)
        let active_directive = self.compute_directive(self.active_mood, input);
        self.target_directive = active_directive;
        self.active_cue_id = active_directive.cue_id;

        let max_step = if self.config.stem_ramp_rate_per_sec.is_finite() {
            (self.config.stem_ramp_rate_per_sec.max(0.0)) / (DEFAULT_SIM_HZ as f32)
        } else {
            0.0
        };

        self.smoothed_intensity = slew_toward(
            self.smoothed_intensity,
            active_directive.intensity,
            max_step,
        );
        for (current, target) in self
            .smoothed_stem_weights
            .iter_mut()
            .zip(active_directive.target_stem_weights)
        {
            *current = slew_toward(*current, target, max_step);
        }

        changed_event
    }

    /// Computes a canonical FNV-1a digest of the music director state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = SimHasher::new();
        h.write_u8(self.active_mood as u8);
        h.write_u32(self.active_cue_id.0);
        h.write_u8(self.pending_mood.map_or(u8::MAX, |m| m as u8));
        h.write_u32(self.pending_ticks);
        h.write_f32(self.smoothed_intensity);
        for w in self.smoothed_stem_weights {
            h.write_f32(w);
        }
        h.write_f32(self.target_directive.intensity);
        for w in self.target_directive.target_stem_weights {
            h.write_f32(w);
        }
        h.finish()
    }

    fn required_dwell_ticks(&self, current: MusicMood, desired: MusicMood) -> u32 {
        if desired == MusicMood::Cutscene {
            return self.config.cutscene_dwell_ticks;
        }
        if desired.priority_rank() > current.priority_rank() {
            self.config.escalate_dwell_ticks
        } else {
            self.config.deescalate_dwell_ticks
        }
    }

    fn compute_directive(&self, mood: MusicMood, input: MusicDirectorInput) -> MusicCueDirective {
        let (mut intensity, mut stems, quantize_bar): (f32, [f32; 4], bool) = match mood {
            MusicMood::Silent => (0.0, [0.0, 0.0, 0.0, 0.0], false),
            MusicMood::Town => (0.30, [0.90, 0.0, 0.0, 0.0], true),
            MusicMood::Explore => {
                let stealth_hint = if input.day_phase == DayPhase::Night {
                    0.15
                } else {
                    0.0
                };
                (0.35, [1.0, stealth_hint, 0.0, 0.0], true)
            }
            MusicMood::Stealth => (0.55, [0.40, 1.0, 0.0, 0.0], true),
            MusicMood::Combat => (0.85, [0.20, 0.30, 1.0, 0.0], false),
            MusicMood::Boss => (1.0, [0.10, 0.20, 1.0, 1.0], false),
            MusicMood::Victory => (0.75, [0.80, 0.0, 0.40, 0.30], true),
            MusicMood::Cutscene => (0.50, [0.70, 0.0, 0.0, 0.20], false),
        };

        if input.in_dialogue {
            let duck = clamp_finite_f32(self.config.dialogue_duck_scale, 0.0, 1.0, 0.55);
            intensity *= duck;
            stems[2] *= 0.5;
            stems[3] *= 0.5;
        }

        MusicCueDirective {
            cue_id: mood.default_cue_id(input.day_phase),
            intensity: clamp_finite_f32(intensity, 0.0, 1.0, 0.0),
            target_stem_weights: stems.map(|w| clamp_finite_f32(w, 0.0, 1.0, 0.0)),
            transition_quantize_bar: quantize_bar,
        }
    }
}

/// Resource holding the current per-tick [`MusicDirectorInput`] sampled by [`step_exploration_media_system`].
#[derive(Resource, Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MusicDirectorInputResource(pub MusicDirectorInput);

/// Inserts exploration & media resources into `world` if not already present.
pub fn register_exploration_media_resources(world: &mut World) {
    if !world.contains_resource::<InspectableCatalog>() {
        world.insert_resource(InspectableCatalog::new());
    }
    if !world.contains_resource::<InspectionSession>() {
        world.insert_resource(InspectionSession::new());
    }
    if !world.contains_resource::<CodexCatalog>() {
        world.insert_resource(CodexCatalog::new());
    }
    if !world.contains_resource::<CodexJournal>() {
        world.insert_resource(CodexJournal::new());
    }
    if !world.contains_resource::<VnSceneState>() {
        world.insert_resource(VnSceneState::new());
    }
    if !world.contains_resource::<MusicDirectorInputResource>() {
        world.insert_resource(MusicDirectorInputResource::default());
    }
    if !world.contains_resource::<MusicDirectorState>() {
        world.insert_resource(MusicDirectorState::default());
    }
    if !world.contains_resource::<SimEventQueue<MusicCueChanged>>() {
        world.insert_resource(SimEventQueue::<MusicCueChanged>::new());
    }
}

/// Deterministic 120 Hz ECS system stepping [`MusicDirectorState`] and [`VnSceneState`].
pub fn step_exploration_media_system(
    input: Res<MusicDirectorInputResource>,
    mut music: ResMut<MusicDirectorState>,
    mut vn: ResMut<VnSceneState>,
    mut cues: ResMut<SimEventQueue<MusicCueChanged>>,
) {
    if let Some(ev) = music.step_tick(input.0) {
        cues.push(ev);
    }
    let _ = vn.step_tick();
}

/// Computes a deterministic 64-bit FNV-1a digest over [`VnSceneState`], [`MusicDirectorState`],
/// [`CodexJournal`], and [`InspectionSession`] (singleton resource and entity components sorted by [`StableSimId`]).
#[must_use]
pub fn compute_exploration_media_digest(world: &World) -> u64 {
    let mut h = SimHasher::new();
    if let Some(vn) = world.get_resource::<VnSceneState>() {
        h.write_u8(0x01);
        h.write_u64(vn.state_digest());
    }
    if let Some(music) = world.get_resource::<MusicDirectorState>() {
        h.write_u8(0x02);
        h.write_u64(music.state_digest());
    }
    if let Some(codex) = world.get_resource::<CodexJournal>() {
        h.write_u8(0x03);
        h.write_u64(codex.state_digest());
    }
    if let Some(session) = world.get_resource::<InspectionSession>() {
        h.write_u8(0x04);
        h.write_u64(session.state_digest());
    }
    let mut entity_sessions: Vec<(StableSimId, u64)> = world
        .iter_entities()
        .filter_map(|e| {
            let id = e.get::<StableSimId>()?;
            let session = e.get::<InspectionSession>()?;
            Some((*id, session.state_digest()))
        })
        .collect();
    entity_sessions.sort_by_key(|(id, _)| *id);
    h.write_u8(0x05);
    h.write_u32(entity_sessions.len() as u32);
    for (id, digest) in entity_sessions {
        h.write_u64(id.0);
        h.write_u64(digest);
    }
    h.finish()
}

fn slew_toward(current: f32, target: f32, max_delta: f32) -> f32 {
    if !current.is_finite() || !target.is_finite() {
        return 0.0;
    }
    if !max_delta.is_finite() || max_delta <= 0.0 {
        return clamp_finite_f32(current, 0.0, 1.0, 0.0);
    }
    let diff = target - current;
    if diff.abs() <= max_delta {
        clamp_finite_f32(target, 0.0, 1.0, 0.0)
    } else {
        clamp_finite_f32(current + diff.signum() * max_delta, 0.0, 1.0, 0.0)
    }
}

// Keep PI referenced cleanly in tests/helpers if needed; ensure no unused import warnings.
const _: f32 = PI;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspection_hotspot_alignment_and_idempotent_rewards() {
        let def = InspectableDef {
            id: InspectableId(10),
            title: "Ancient Compass".to_owned(),
            min_zoom: 0.5,
            max_zoom: 3.0,
            default_zoom: 1.0,
            default_yaw_rad: 0.0,
            default_pitch_rad: 0.0,
            hotspots: vec![InspectHotspot {
                hotspot_id: HotspotId(1),
                label_key: "compass.rune".to_owned(),
                yaw_rad: 0.1,
                pitch_rad: 0.2,
                tolerance_rad: 0.15,
                unlocks_codex: Some(CodexEntryId(7)),
                grants_flag: Some(FlagId(42)),
            }],
        };

        let mut session = InspectionSession::new();
        let mut codex = CodexJournal::new();
        let mut quest_journal = QuestJournal::new();

        let start_ev = session.begin(&def);
        assert_eq!(
            start_ev,
            vec![InspectionEvent::SessionStarted {
                inspectable: InspectableId(10)
            }]
        );

        // Far away -> no alignment
        session.set_view(&def, 2.5, -0.5, 5.0);
        assert!(
            (session.zoom - 3.0).abs() < 1e-6,
            "zoom must clamp to max_zoom"
        );
        assert!(
            session
                .probe_alignment(&def, Some(&mut codex), Some(&mut quest_journal))
                .is_empty()
        );

        // Rotate near hotspot across 2pi wrap (0.05 rad is within 0.15 rad of 0.10 rad)
        session.set_view(&def, TAU + 0.05, 0.22, 1.5);
        let events = session.probe_alignment(&def, Some(&mut codex), Some(&mut quest_journal));
        assert_eq!(
            events,
            vec![InspectionEvent::HotspotInspected {
                inspectable: InspectableId(10),
                hotspot_id: HotspotId(1),
                unlocked_codex: Some(CodexEntryId(7)),
                granted_flag: Some(FlagId(42)),
            }]
        );
        assert!(codex.is_unlocked(CodexEntryId(7)));
        assert!(codex.is_unread(CodexEntryId(7)));
        assert!(quest_journal.has_flag(FlagId(42)));

        // Re-probing at the exact same angle must NOT duplicate events or rewards
        codex.mark_read(CodexEntryId(7));
        let repeat_events =
            session.probe_alignment(&def, Some(&mut codex), Some(&mut quest_journal));
        assert!(repeat_events.is_empty());
        assert!(!codex.is_unread(CodexEntryId(7)));
    }

    #[test]
    fn codex_unlock_unread_bitset_search_book_and_completion() {
        let mut catalog = CodexCatalog::new();
        catalog.register(CodexEntryDef {
            id: CodexEntryId(1),
            category: CodexCategory::Lore,
            title: "The Sunken Spire".to_owned(),
            pages: vec![
                "Built beneath tidal cliffs.".to_owned(),
                "Inscriptions mention the Ember Choir.".to_owned(),
            ],
            related: vec![CodexEntryId(65)],
        });
        catalog.register(CodexEntryDef {
            id: CodexEntryId(65),
            category: CodexCategory::Bestiary,
            title: "Tideclaw Stalker".to_owned(),
            pages: vec!["Ambushes travelers along wet stone.".to_owned()],
            related: vec![CodexEntryId(1)],
        });
        catalog.register(CodexEntryDef {
            id: CodexEntryId(2),
            category: CodexCategory::Items,
            title: "Brass Astrolabe".to_owned(),
            pages: vec!["Measures stellar altitude.".to_owned()],
            related: vec![],
        });
        catalog.register(CodexEntryDef {
            id: CodexEntryId(3),
            category: CodexCategory::Locations,
            title: "Fernbank Harbor".to_owned(),
            pages: vec!["Quiet coastal port.".to_owned()],
            related: vec![],
        });

        let mut journal = CodexJournal::new();
        assert!(journal.unlock(CodexEntryId(1)));
        assert!(
            !journal.unlock(CodexEntryId(1)),
            "duplicate unlock returns false"
        );
        assert!(journal.unlock(CodexEntryId(65)));

        // Unread bitset spanning >64 entries
        assert!(journal.is_unread(CodexEntryId(1)));
        assert!(journal.is_unread(CodexEntryId(65)));
        assert_eq!(journal.unread_count(), 2);
        assert!(journal.unread_bitset_words().len() >= 2);

        // Completion percentage: 2 / 4 = 50%
        assert!((journal.completion_percentage(&catalog) - 50.0).abs() < 1e-4);

        // Category filter
        assert_eq!(
            journal.filter_by_category(&catalog, CodexCategory::Bestiary),
            vec![CodexEntryId(65)]
        );

        // Case-insensitive keyword search across pages and titles
        assert_eq!(
            journal.search(&catalog, "EMBER CHOIR", None, true),
            vec![CodexEntryId(1)]
        );
        assert_eq!(
            journal.search(&catalog, "harbor", None, true),
            Vec::<CodexEntryId>::new()
        );
        assert_eq!(
            journal.search(&catalog, "harbor", None, false),
            vec![CodexEntryId(3)]
        );

        // Page navigation via DynamicBookState clears unread bit
        let spread = journal
            .open_entry_book(&catalog, CodexEntryId(1))
            .expect("unlocked entry opens")
            .current_spread_view();
        assert_eq!(spread.left_page_index, Some(0));
        assert_eq!(spread.right_page_index, Some(1));
        assert!(!journal.is_unread(CodexEntryId(1)));
        assert_eq!(journal.unread_count(), 1);
    }

    #[test]
    fn visual_novel_portraits_typewriter_skip_and_backlog() {
        let mut vn = VnSceneState::new();
        vn.typewriter_ticks_per_char = 2;
        vn.auto_mode = true;
        vn.auto_advance_ticks = Some(3);

        vn.set_portrait(VnCharacterLayer {
            speaker: SpeakerId(1),
            slot: VnPortraitSlot::Left,
            expression: VnExpression::Happy,
            highlighted: false,
        });
        vn.set_portrait(VnCharacterLayer {
            speaker: SpeakerId(2),
            slot: VnPortraitSlot::Right,
            expression: VnExpression::Thinking,
            highlighted: true,
        });

        vn.present_node(
            DialogueId(5),
            DialogueNodeId(10),
            SpeakerId(1),
            "Hey!",
            Some(VnBackgroundId(9)),
        );

        assert!(vn.portraits[&VnPortraitSlot::Left].highlighted);
        assert!(!vn.portraits[&VnPortraitSlot::Right].highlighted);
        assert_eq!(vn.visible_text(), "");

        // 4 chars * 2 ticks = 8 ticks to complete
        for _ in 0..7 {
            let _ = vn.step_tick();
            assert!(!vn.is_typewriter_complete());
        }
        assert_eq!(
            vn.step_tick(),
            VnStepOutcome::RevealedChars {
                visible_chars: 4,
                total_chars: 4
            }
        );
        assert_eq!(vn.visible_text(), "Hey!");

        // Auto-advance fires after 3 ticks
        assert_eq!(vn.step_tick(), VnStepOutcome::Idle);
        assert_eq!(vn.step_tick(), VnStepOutcome::Idle);
        assert_eq!(vn.step_tick(), VnStepOutcome::AutoAdvanceReady);

        // Skip policy respects unread nodes
        vn.skip_active = true;
        vn.skip_unread_policy = VnSkipPolicy::ReadOnly;
        assert!(!vn.can_skip_current());
        vn.mark_current_node_read();
        assert!(vn.can_skip_current());
        assert_eq!(vn.step_tick(), VnStepOutcome::SkipAdvanceReady);

        // Choice recording in backlog
        assert!(vn.record_choice(DialogueOptionId(3), "Inspect dock"));
        assert_eq!(vn.backlog.len(), 1);
        assert_eq!(vn.backlog[0].chosen_option, Some(DialogueOptionId(3)));
        assert_eq!(vn.backlog[0].chosen_label.as_deref(), Some("Inspect dock"));
    }

    #[test]
    fn music_director_hysteresis_ignores_spikes_and_ramps_stems() {
        let mut director = MusicDirectorState::default();
        let explore = MusicDirectorInput {
            region_mood: MusicMood::Explore,
            max_alert_tier: AlertnessTier::Unaware,
            wave_active: false,
            boss_active: false,
            in_dialogue: false,
            day_phase: DayPhase::Day,
        };

        // Enter Explore after escalate dwell (12 ticks)
        let mut transitions = Vec::new();
        for _ in 0..12 {
            if let Some(ev) = director.step_tick(explore) {
                transitions.push(ev);
            }
        }
        assert_eq!(transitions.len(), 1);
        assert_eq!(transitions[0].new_mood, MusicMood::Explore);
        assert!(transitions[0].directive.transition_quantize_bar);

        // 3-tick Combat spike must NOT switch mood out of Explore
        let combat = MusicDirectorInput {
            max_alert_tier: AlertnessTier::Combat,
            ..explore
        };
        for _ in 0..3 {
            assert_eq!(director.step_tick(combat), None);
        }
        assert_eq!(director.active_mood, MusicMood::Explore);
        assert!(director.step_tick(explore).is_none());
        assert_eq!(director.pending_mood, None);

        // Sustained Combat (>= 12 ticks) transitions cleanly with immediate/beat quantize
        let mut combat_ev = None;
        for _ in 0..12 {
            if let Some(ev) = director.step_tick(combat) {
                combat_ev = Some(ev);
            }
        }
        let combat_ev = combat_ev.expect("sustained combat triggers transition");
        assert_eq!(combat_ev.previous_mood, MusicMood::Explore);
        assert_eq!(combat_ev.new_mood, MusicMood::Combat);
        assert!(!combat_ev.directive.transition_quantize_bar);

        // Stem weights ramp smoothly rather than snapping instantaneously
        let prev_perc = director.smoothed_stem_weights[2];
        assert!(prev_perc > 0.0 && prev_perc < 1.0);
        for _ in 0..120 {
            let _ = director.step_tick(combat);
        }
        assert!((director.smoothed_stem_weights[2] - 1.0).abs() < 1e-4);

        // De-escalation requires full 180 ticks; 30 ticks of Explore keeps Combat active
        for _ in 0..30 {
            assert_eq!(director.step_tick(explore), None);
        }
        assert_eq!(director.active_mood, MusicMood::Combat);
    }

    #[test]
    fn serde_round_trip_and_determinism_all_media_systems() {
        let mut inspect = InspectionSession::new();
        let def = InspectableDef {
            id: InspectableId(1),
            title: "Relic".to_owned(),
            min_zoom: 0.5,
            max_zoom: 2.0,
            default_zoom: 1.0,
            default_yaw_rad: 0.4,
            default_pitch_rad: 0.1,
            hotspots: vec![],
        };
        inspect.begin(&def);
        inspect.orbit_and_zoom(&def, 0.25, -0.05, 0.4);

        let mut codex = CodexJournal::new();
        codex.unlock(CodexEntryId(5));

        let mut vn = VnSceneState::new();
        vn.present_node(
            DialogueId(1),
            DialogueNodeId(2),
            SpeakerId(3),
            "Hello",
            None,
        );
        let _ = vn.step_tick();

        let mut music = MusicDirectorState::default();
        let input = MusicDirectorInput {
            region_mood: MusicMood::Stealth,
            max_alert_tier: AlertnessTier::Suspicious,
            wave_active: false,
            boss_active: false,
            in_dialogue: true,
            day_phase: DayPhase::Night,
        };
        for _ in 0..20 {
            let _ = music.step_tick(input);
        }

        let inspect_json = serde_json::to_string(&inspect).expect("serialize inspect");
        let codex_json = serde_json::to_string(&codex).expect("serialize codex");
        let vn_json = serde_json::to_string(&vn).expect("serialize vn");
        let music_json = serde_json::to_string(&music).expect("serialize music");

        let inspect_de: InspectionSession =
            serde_json::from_str(&inspect_json).expect("deserialize inspect");
        let codex_de: CodexJournal = serde_json::from_str(&codex_json).expect("deserialize codex");
        let vn_de: VnSceneState = serde_json::from_str(&vn_json).expect("deserialize vn");
        let music_de: MusicDirectorState =
            serde_json::from_str(&music_json).expect("deserialize music");

        assert_eq!(inspect.state_digest(), inspect_de.state_digest());
        assert_eq!(codex.state_digest(), codex_de.state_digest());
        assert_eq!(vn.state_digest(), vn_de.state_digest());
        assert_eq!(music.state_digest(), music_de.state_digest());
    }

    #[test]
    fn day_phase_reexports_world_env_and_preserves_input_default() {
        assert_eq!(
            std::any::TypeId::of::<DayPhase>(),
            std::any::TypeId::of::<crate::world_env::DayPhase>()
        );
        assert_eq!(MusicDirectorInput::default().day_phase, DayPhase::Day);
    }
}
