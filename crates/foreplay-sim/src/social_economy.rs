// SPDX-License-Identifier: MPL-2.0
//! Headless, deterministic Hyper Social & Economy ECS domains (`foreplay-sim`).
//!
//! Covers the remaining core Hyper RPG ECS domains using dense interned integer IDs,
//! typed once-per-tick event queues, zero rendering, zero `unsafe`, and canonical
//! FNV-1a 64-bit state digests:
//! - **QuestLog & Objectives:** [`QuestState`], [`ObjectiveProgress`], [`QuestJournal`],
//!   [`QuestCatalog`] — multi-stage quests, prerequisite gating, discovery/delivery/kill
//!   objective increments, shared late-join journal snapshot export, and atomic reward payout.
//! - **Dialogue Branching:** [`DialogueCatalog`], [`DialogueGraphDef`], [`DialogueSession`] —
//!   flag/quest/faction/item gated branching options and deterministic side-effect application.
//! - **Vendor Economy:** [`VendorCatalog`], [`VendorInventory`], [`VendorStockEntry`],
//!   [`TradeResult`], [`execute_buy`], [`execute_sell`], [`step_vendor_restock`] — exact
//!   stack-quantity cost checks, overdraft refusal, resale price rounding, and 120 Hz restock
//!   timers.
//! - **AI Perception & Affiliation:** [`FactionId`], [`AffiliationStanding`], [`FactionMatrix`],
//!   [`AlertnessTier`], [`PerceptionMemory`], [`step_perception_8hz`] — exact canonical
//!   **8 Hz (15-tick @ 120 Hz)** perception cadence (from `HYPER_SPEC.md`), sight-cone/occlusion
//!   and hearing stimulus decay, last-known position memory, and faction standing queries.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::{Component, Query, Res, ResMut, Resource, World};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::SimError;
use crate::clock::SimClock;
use crate::digest::SimHasher;
use crate::events::SimEventQueue;
use crate::ids::{ItemId, StableSimId};
use crate::inventory::{SimInventory, SimItemCatalog};
pub use crate::narrative_orchestrator::{DialogueId, FlagId, QuestId, SpeakerId};

/// Canonical AI perception cadence at 120 Hz (`120 / 8 = 15` ticks = exact `8 Hz`).
///
/// Matches `HYPER_SPEC.md` (`AC_CH_Perception` / `BP_AIController_Perception`).
pub const PERCEPTION_CADENCE_TICKS: u64 = 15;

/// Basis-point denominator (`10_000` bps = `100%`).
pub const BASIS_POINTS_DENOM: u64 = 10_000;

// ============================================================================
// Interned Identifiers
// ============================================================================

macro_rules! define_social_id {
    ($name:ident, $doc:expr) => {
        #[doc = $doc]
        #[derive(
            Clone,
            Copy,
            Debug,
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

define_social_id!(ObjectiveId, "Dense interned quest objective identifier.");
define_social_id!(
    TargetId,
    "Dense interned target identifier (location, NPC recipient, or enemy archetype)."
);
define_social_id!(DialogueNodeId, "Dense interned dialogue node identifier.");
define_social_id!(
    DialogueOptionId,
    "Dense interned dialogue option identifier."
);
define_social_id!(VendorId, "Dense interned vendor identifier.");
define_social_id!(FactionId, "Dense interned faction identifier.");

// ============================================================================
// Shared Errors & Wallet
// ============================================================================

/// Deterministic error returned by social, quest, dialogue, and vendor economy operations.
#[derive(Debug, Error, Clone, PartialEq, Serialize, Deserialize)]
pub enum SocialEconomyError {
    #[error("unknown quest {0:?}")]
    UnknownQuest(QuestId),
    #[error("quest {0:?} is already tracked in journal")]
    QuestAlreadyTracked(QuestId),
    #[error("quest {0:?} is not tracked in journal")]
    QuestNotTracked(QuestId),
    #[error("quest {quest:?} prerequisite not met: missing completed quest {missing:?}")]
    MissingPrerequisiteQuest { quest: QuestId, missing: QuestId },
    #[error("quest {quest:?} prerequisite not met: missing flag {missing:?}")]
    MissingPrerequisiteFlag { quest: QuestId, missing: FlagId },
    #[error("quest {0:?} is not completed")]
    QuestNotCompleted(QuestId),
    #[error("quest {0:?} reward has already been claimed")]
    RewardAlreadyClaimed(QuestId),
    #[error("unknown dialogue {0:?}")]
    UnknownDialogue(DialogueId),
    #[error("unknown dialogue node {0:?}")]
    UnknownDialogueNode(DialogueNodeId),
    #[error("no active dialogue session")]
    NoActiveDialogue,
    #[error("unknown dialogue option {0:?}")]
    UnknownDialogueOption(DialogueOptionId),
    #[error("dialogue option {0:?} gate requirements not satisfied")]
    DialogueOptionGated(DialogueOptionId),
    #[error("trade quantity must be >= 1")]
    InvalidTradeQuantity,
    #[error("vendor {vendor:?} does not stock item {item:?}")]
    ItemNotStocked { vendor: VendorId, item: ItemId },
    #[error(
        "vendor {vendor:?} has insufficient stock of {item:?} (need {needed}, have {available})"
    )]
    InsufficientVendorStock {
        vendor: VendorId,
        item: ItemId,
        needed: u32,
        available: u32,
    },
    #[error("no base price configured for item {0:?}")]
    UnpricedItem(ItemId),
    #[error("trade price calculation overflow")]
    PriceOverflow,
    #[error("insufficient currency (need {needed}, have {available})")]
    InsufficientCurrency { needed: u64, available: u64 },
    #[error("vendor {vendor:?} has insufficient currency (need {needed}, have {available})")]
    InsufficientVendorCurrency {
        vendor: VendorId,
        needed: u64,
        available: u64,
    },
    #[error("inventory error: {0}")]
    Inventory(#[from] SimError),
}

/// Persistent currency & experience wallet component for players and actors.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Wallet {
    /// Liquid currency balance (e.g., gold/credits).
    pub currency: u64,
    /// Accumulated experience points.
    pub experience: u64,
}

impl Wallet {
    /// Creates a wallet with an initial currency balance and zero experience.
    #[must_use]
    pub const fn new(currency: u64) -> Self {
        Self {
            currency,
            experience: 0,
        }
    }

    /// Feeds wallet state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u64(self.currency);
        hasher.write_u64(self.experience);
    }

    /// Computes canonical FNV-1a 64-bit digest of this wallet.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

// ============================================================================
// Domain 1 — QuestLog & Objectives
// ============================================================================

/// Objective trigger category for Hyper quests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ObjectiveKind {
    /// Discover a location or point of interest.
    Discovery { target: TargetId },
    /// Deliver `item` to `recipient`.
    Delivery { item: ItemId, recipient: TargetId },
    /// Defeat `target` archetype.
    Kill { target: TargetId },
}

impl ObjectiveKind {
    fn hash_into(self, h: &mut SimHasher) {
        match self {
            Self::Discovery { target } => {
                h.write_u8(1);
                h.write_u32(target.0);
            }
            Self::Delivery { item, recipient } => {
                h.write_u8(2);
                h.write_u32(item.0);
                h.write_u32(recipient.0);
            }
            Self::Kill { target } => {
                h.write_u8(3);
                h.write_u32(target.0);
            }
        }
    }
}

/// Authored objective definition inside a quest stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectiveDef {
    /// Unique objective ID within the stage.
    pub id: ObjectiveId,
    /// Objective trigger kind.
    pub kind: ObjectiveKind,
    /// Required progress count to complete this objective (`>= 1`).
    pub required_count: u32,
    /// Optional objectives do not block stage progression.
    pub optional: bool,
}

/// Authored stage within a multi-stage quest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestStageDef {
    /// Zero-based stage index.
    pub stage_index: u32,
    /// Objectives active during this stage.
    pub objectives: Vec<ObjectiveDef>,
}

/// Atomic reward payload granted upon claiming a completed quest.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestReward {
    /// Currency payout.
    pub currency: u64,
    /// Experience payout.
    pub experience: u64,
    /// Item stacks granted to the player's inventory.
    pub items: Vec<(ItemId, u32)>,
    /// Narrative/world flags set when the reward is claimed.
    pub set_flags: Vec<FlagId>,
}

/// Authored multi-stage quest definition.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestDef {
    /// Unique interned quest ID.
    pub id: QuestId,
    /// Quests that must be `Completed` before accepting this quest.
    pub prerequisite_quests: Vec<QuestId>,
    /// Flags that must be set before accepting this quest.
    pub prerequisite_flags: Vec<FlagId>,
    /// Ordered stages (stage 0, stage 1, ...).
    pub stages: Vec<QuestStageDef>,
    /// Atomic reward granted when claimed after completion.
    pub reward: QuestReward,
}

/// Immutable-during-tick catalog of authored [`QuestDef`] entries.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestCatalog {
    quests: BTreeMap<QuestId, QuestDef>,
}

impl QuestCatalog {
    /// Creates an empty quest catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces a quest definition.
    pub fn register(&mut self, def: QuestDef) {
        self.quests.insert(def.id, def);
    }

    /// Looks up a quest definition by ID.
    #[must_use]
    pub fn get(&self, id: QuestId) -> Option<&QuestDef> {
        self.quests.get(&id)
    }
}

/// Lifecycle state of an active or finished quest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QuestLifecycle {
    /// Currently active and accepting objective updates.
    Active,
    /// All stages completed; eligible for reward claim.
    Completed,
    /// Failed and closed.
    Failed,
}

impl QuestLifecycle {
    const fn tag(self) -> u8 {
        match self {
            Self::Active => 1,
            Self::Completed => 2,
            Self::Failed => 3,
        }
    }
}

/// Live progress tracker for a single objective in the current stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectiveProgress {
    /// Objective identifier.
    pub objective_id: ObjectiveId,
    /// Trigger kind cached from the stage definition.
    pub kind: ObjectiveKind,
    /// Current count (clamped to `required`).
    pub current: u32,
    /// Target count needed to complete this objective.
    pub required: u32,
    /// Whether this objective is optional for stage completion.
    pub optional: bool,
}

impl ObjectiveProgress {
    /// Returns `true` when `current >= required`.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.current >= self.required
    }

    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u32(self.objective_id.0);
        self.kind.hash_into(h);
        h.write_u32(self.current);
        h.write_u32(self.required);
        h.write_bool(self.optional);
    }
}

/// Live per-quest state inside a [`QuestJournal`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestState {
    /// Interned quest ID.
    pub quest_id: QuestId,
    /// Current lifecycle status.
    pub lifecycle: QuestLifecycle,
    /// Active stage index (or final stage index when completed).
    pub current_stage: u32,
    /// Live objective progress entries for `current_stage`.
    pub objectives: Vec<ObjectiveProgress>,
    /// Whether the atomic completion reward has been paid out.
    pub reward_claimed: bool,
}

impl QuestState {
    fn from_stage(quest_id: QuestId, stage: &QuestStageDef) -> Self {
        let objectives = stage
            .objectives
            .iter()
            .map(|o| ObjectiveProgress {
                objective_id: o.id,
                kind: o.kind,
                current: 0,
                required: o.required_count.max(1),
                optional: o.optional,
            })
            .collect();
        Self {
            quest_id,
            lifecycle: QuestLifecycle::Active,
            current_stage: stage.stage_index,
            objectives,
            reward_claimed: false,
        }
    }

    fn required_objectives_complete(&self) -> bool {
        self.objectives
            .iter()
            .filter(|o| !o.optional)
            .all(ObjectiveProgress::is_complete)
    }

    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u32(self.quest_id.0);
        h.write_u8(self.lifecycle.tag());
        h.write_u32(self.current_stage);
        h.write_bool(self.reward_claimed);
        h.write_u32(self.objectives.len() as u32);
        for obj in &self.objectives {
            obj.hash_into(h);
        }
    }
}

/// Typed once-per-tick quest events emitted by [`QuestJournal`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuestEvent {
    /// A quest was accepted and initialized at stage 0.
    Accepted { quest: QuestId, stage: u32 },
    /// An objective's progress count incremented.
    ObjectiveUpdated {
        quest: QuestId,
        stage: u32,
        objective: ObjectiveId,
        current: u32,
        required: u32,
    },
    /// A quest advanced to its next stage.
    StageAdvanced {
        quest: QuestId,
        from_stage: u32,
        to_stage: u32,
    },
    /// All stages of a quest completed.
    Completed { quest: QuestId },
    /// Completion reward was atomically paid out.
    RewardClaimed {
        quest: QuestId,
        currency: u64,
        experience: u64,
    },
}

/// Typed once-per-tick quest commands processed by [`step_quest_commands`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuestCmd {
    /// Accept `quest` on `actor`.
    Accept { actor: StableSimId, quest: QuestId },
    /// Record a discovery of `target` by `actor`.
    RecordDiscovery {
        actor: StableSimId,
        target: TargetId,
    },
    /// Record a delivery of `quantity` units of `item` to `recipient` by `actor`.
    RecordDelivery {
        actor: StableSimId,
        item: ItemId,
        recipient: TargetId,
        quantity: u32,
    },
    /// Record `count` kills of `target` by `actor`.
    RecordKill {
        actor: StableSimId,
        target: TargetId,
        count: u32,
    },
}

/// Shared late-join journal snapshot exported for multiplayer sync or save hydration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LateJoinJournalSnapshot {
    /// Simulation tick when the snapshot was captured.
    pub captured_tick: u64,
    /// Ordered quest states (sorted by [`QuestId`]).
    pub quests: Vec<QuestState>,
    /// Sorted narrative/world flags.
    pub flags: Vec<FlagId>,
    /// Canonical FNV-1a digest of the journal state at capture time.
    pub journal_digest: u64,
}

/// Authoritative quest journal component & shared-world resource.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestJournal {
    quests: BTreeMap<QuestId, QuestState>,
    flags: BTreeSet<FlagId>,
}

impl QuestJournal {
    /// Creates an empty quest journal.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets or clears a journal flag.
    pub fn set_flag(&mut self, flag: FlagId, value: bool) {
        if value {
            self.flags.insert(flag);
        } else {
            self.flags.remove(&flag);
        }
    }

    /// Returns `true` if `flag` is currently set.
    #[must_use]
    pub fn has_flag(&self, flag: FlagId) -> bool {
        self.flags.contains(&flag)
    }

    /// Returns the state of `quest_id` if tracked.
    #[must_use]
    pub fn get(&self, quest_id: QuestId) -> Option<&QuestState> {
        self.quests.get(&quest_id)
    }

    /// Returns `true` if `quest_id` is completed.
    #[must_use]
    pub fn is_completed(&self, quest_id: QuestId) -> bool {
        self.quests
            .get(&quest_id)
            .is_some_and(|q| q.lifecycle == QuestLifecycle::Completed)
    }

    /// Returns `true` if `quest_id` is currently active.
    #[must_use]
    pub fn is_active(&self, quest_id: QuestId) -> bool {
        self.quests
            .get(&quest_id)
            .is_some_and(|q| q.lifecycle == QuestLifecycle::Active)
    }

    /// Accepts a quest after validating prerequisite quests and flags.
    pub fn accept_quest(
        &mut self,
        catalog: &QuestCatalog,
        quest_id: QuestId,
    ) -> Result<Vec<QuestEvent>, SocialEconomyError> {
        if self.quests.contains_key(&quest_id) {
            return Err(SocialEconomyError::QuestAlreadyTracked(quest_id));
        }
        let def = catalog
            .get(quest_id)
            .ok_or(SocialEconomyError::UnknownQuest(quest_id))?;

        for &prereq in &def.prerequisite_quests {
            if !self.is_completed(prereq) {
                return Err(SocialEconomyError::MissingPrerequisiteQuest {
                    quest: quest_id,
                    missing: prereq,
                });
            }
        }
        for &flag in &def.prerequisite_flags {
            if !self.flags.contains(&flag) {
                return Err(SocialEconomyError::MissingPrerequisiteFlag {
                    quest: quest_id,
                    missing: flag,
                });
            }
        }

        let mut events = Vec::new();
        if let Some(first_stage) = def.stages.first() {
            let state = QuestState::from_stage(quest_id, first_stage);
            let stage_idx = state.current_stage;
            self.quests.insert(quest_id, state);
            events.push(QuestEvent::Accepted {
                quest: quest_id,
                stage: stage_idx,
            });
        } else {
            self.quests.insert(
                quest_id,
                QuestState {
                    quest_id,
                    lifecycle: QuestLifecycle::Completed,
                    current_stage: 0,
                    objectives: Vec::new(),
                    reward_claimed: false,
                },
            );
            events.push(QuestEvent::Accepted {
                quest: quest_id,
                stage: 0,
            });
            events.push(QuestEvent::Completed { quest: quest_id });
        }

        Ok(events)
    }

    /// Increments matching `Discovery` objectives across all active quests.
    pub fn record_discovery(
        &mut self,
        catalog: &QuestCatalog,
        target: TargetId,
    ) -> Vec<QuestEvent> {
        self.advance_matching(catalog, ObjectiveKind::Discovery { target }, 1)
    }

    /// Increments matching `Delivery` objectives across all active quests.
    pub fn record_delivery(
        &mut self,
        catalog: &QuestCatalog,
        item: ItemId,
        recipient: TargetId,
        quantity: u32,
    ) -> Vec<QuestEvent> {
        if quantity == 0 {
            return Vec::new();
        }
        self.advance_matching(
            catalog,
            ObjectiveKind::Delivery { item, recipient },
            quantity,
        )
    }

    /// Increments matching `Kill` objectives across all active quests.
    pub fn record_kill(
        &mut self,
        catalog: &QuestCatalog,
        target: TargetId,
        count: u32,
    ) -> Vec<QuestEvent> {
        if count == 0 {
            return Vec::new();
        }
        self.advance_matching(catalog, ObjectiveKind::Kill { target }, count)
    }

    fn advance_matching(
        &mut self,
        catalog: &QuestCatalog,
        kind: ObjectiveKind,
        delta: u32,
    ) -> Vec<QuestEvent> {
        let mut events = Vec::new();
        let active_ids: Vec<QuestId> = self
            .quests
            .iter()
            .filter_map(|(&id, q)| (q.lifecycle == QuestLifecycle::Active).then_some(id))
            .collect();

        for quest_id in active_ids {
            let Some(def) = catalog.get(quest_id) else {
                continue;
            };
            let Some(state) = self.quests.get_mut(&quest_id) else {
                continue;
            };

            let mut any_updated = false;
            for obj in &mut state.objectives {
                if obj.kind == kind && obj.current < obj.required {
                    obj.current = obj.current.saturating_add(delta).min(obj.required);
                    any_updated = true;
                    events.push(QuestEvent::ObjectiveUpdated {
                        quest: quest_id,
                        stage: state.current_stage,
                        objective: obj.objective_id,
                        current: obj.current,
                        required: obj.required,
                    });
                }
            }

            if any_updated && state.required_objectives_complete() {
                let current_pos = def
                    .stages
                    .iter()
                    .position(|s| s.stage_index == state.current_stage);
                if let Some(next_stage) = current_pos.and_then(|pos| def.stages.get(pos + 1)) {
                    let from_stage = state.current_stage;
                    state.current_stage = next_stage.stage_index;
                    state.objectives = next_stage
                        .objectives
                        .iter()
                        .map(|o| ObjectiveProgress {
                            objective_id: o.id,
                            kind: o.kind,
                            current: 0,
                            required: o.required_count.max(1),
                            optional: o.optional,
                        })
                        .collect();
                    events.push(QuestEvent::StageAdvanced {
                        quest: quest_id,
                        from_stage,
                        to_stage: next_stage.stage_index,
                    });
                } else {
                    state.lifecycle = QuestLifecycle::Completed;
                    events.push(QuestEvent::Completed { quest: quest_id });
                }
            }
        }

        events
    }

    /// Atomically pays out a completed quest's reward into `wallet`, `inventory`, and journal flags.
    ///
    /// If any reward item fails inventory capacity or weight validation, no currency, XP, items,
    /// flags, or claim status are mutated.
    pub fn claim_reward_atomic(
        &mut self,
        catalog: &QuestCatalog,
        quest_id: QuestId,
        wallet: &mut Wallet,
        inventory: &mut SimInventory,
        item_catalog: &SimItemCatalog,
    ) -> Result<(QuestReward, QuestEvent), SocialEconomyError> {
        let state = self
            .quests
            .get(&quest_id)
            .ok_or(SocialEconomyError::QuestNotTracked(quest_id))?;
        if state.lifecycle != QuestLifecycle::Completed {
            return Err(SocialEconomyError::QuestNotCompleted(quest_id));
        }
        if state.reward_claimed {
            return Err(SocialEconomyError::RewardAlreadyClaimed(quest_id));
        }
        let def = catalog
            .get(quest_id)
            .ok_or(SocialEconomyError::UnknownQuest(quest_id))?;

        // Stage inventory mutations on a clone so reward payout is strictly all-or-nothing.
        let mut staged_inventory = inventory.clone();
        for &(item, qty) in &def.reward.items {
            if qty > 0 {
                staged_inventory.add(item, qty, item_catalog)?;
            }
        }

        // All checks passed: commit atomically.
        *inventory = staged_inventory;
        wallet.currency = wallet.currency.saturating_add(def.reward.currency);
        wallet.experience = wallet.experience.saturating_add(def.reward.experience);
        for &flag in &def.reward.set_flags {
            self.flags.insert(flag);
        }
        if let Some(q) = self.quests.get_mut(&quest_id) {
            q.reward_claimed = true;
        }

        let event = QuestEvent::RewardClaimed {
            quest: quest_id,
            currency: def.reward.currency,
            experience: def.reward.experience,
        };
        Ok((def.reward.clone(), event))
    }

    /// Exports a canonical late-join snapshot for newly connected clients.
    #[must_use]
    pub fn export_late_join_snapshot(&self, captured_tick: u64) -> LateJoinJournalSnapshot {
        LateJoinJournalSnapshot {
            captured_tick,
            quests: self.quests.values().cloned().collect(),
            flags: self.flags.iter().copied().collect(),
            journal_digest: self.digest(),
        }
    }

    /// Hydrates a [`QuestJournal`] from a [`LateJoinJournalSnapshot`].
    #[must_use]
    pub fn from_late_join_snapshot(snapshot: &LateJoinJournalSnapshot) -> Self {
        let quests = snapshot
            .quests
            .iter()
            .cloned()
            .map(|q| (q.quest_id, q))
            .collect();
        let flags = snapshot.flags.iter().copied().collect();
        Self { quests, flags }
    }

    /// Feeds canonical journal state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u32(self.quests.len() as u32);
        for state in self.quests.values() {
            state.hash_into(hasher);
        }
        hasher.write_u32(self.flags.len() as u32);
        for &flag in &self.flags {
            hasher.write_u32(flag.0);
        }
    }

    /// Computes canonical FNV-1a 64-bit digest of this quest journal.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

/// Bevy ECS once-per-tick system processing queued [`QuestCmd`] commands.
pub fn step_quest_commands(
    catalog: Res<QuestCatalog>,
    mut cmds: ResMut<SimEventQueue<QuestCmd>>,
    mut events: ResMut<SimEventQueue<QuestEvent>>,
    mut journals: Query<(&StableSimId, &mut QuestJournal)>,
) {
    let batch: Vec<QuestCmd> = cmds.drain().collect();
    for cmd in batch {
        let actor = match cmd {
            QuestCmd::Accept { actor, .. }
            | QuestCmd::RecordDiscovery { actor, .. }
            | QuestCmd::RecordDelivery { actor, .. }
            | QuestCmd::RecordKill { actor, .. } => actor,
        };
        let Some((_, mut journal)) = journals.iter_mut().find(|(id, _)| **id == actor) else {
            continue;
        };
        let emitted = match cmd {
            QuestCmd::Accept { quest, .. } => {
                journal.accept_quest(&catalog, quest).unwrap_or_default()
            }
            QuestCmd::RecordDiscovery { target, .. } => journal.record_discovery(&catalog, target),
            QuestCmd::RecordDelivery {
                item,
                recipient,
                quantity,
                ..
            } => journal.record_delivery(&catalog, item, recipient, quantity),
            QuestCmd::RecordKill { target, count, .. } => {
                journal.record_kill(&catalog, target, count)
            }
        };
        for ev in emitted {
            events.push(ev);
        }
    }
}

// ============================================================================
// Domain 2 — Dialogue Branching
// ============================================================================

/// Prerequisite gate evaluated on a dialogue option.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialogueGate {
    /// All flags in this list must be set in the player's journal.
    pub required_flags: Vec<FlagId>,
    /// None of these flags may be set in the player's journal.
    pub forbidden_flags: Vec<FlagId>,
    /// All listed quests must be completed.
    pub required_completed_quests: Vec<QuestId>,
    /// All listed quests must be currently active.
    pub required_active_quests: Vec<QuestId>,
    /// Optional minimum faction standing between player faction and target faction.
    pub min_faction_standing: Option<(FactionId, AffiliationStanding)>,
    /// Optional required item quantity in player's inventory.
    pub required_item: Option<(ItemId, u32)>,
}

impl DialogueGate {
    /// Evaluates whether all gate predicates are satisfied.
    #[must_use]
    pub fn is_satisfied(&self, ctx: &DialogueEvalContext<'_>) -> bool {
        if !self.required_flags.iter().all(|&f| ctx.journal.has_flag(f)) {
            return false;
        }
        if self
            .forbidden_flags
            .iter()
            .any(|&f| ctx.journal.has_flag(f))
        {
            return false;
        }
        if !self
            .required_completed_quests
            .iter()
            .all(|&q| ctx.journal.is_completed(q))
        {
            return false;
        }
        if !self
            .required_active_quests
            .iter()
            .all(|&q| ctx.journal.is_active(q))
        {
            return false;
        }
        if let Some((faction, min_standing)) = self.min_faction_standing {
            let actual = ctx.factions.standing(ctx.player_faction, faction);
            if actual.rank() < min_standing.rank() {
                return false;
            }
        }
        if let Some((item, qty)) = self.required_item
            && ctx.inventory.count(item) < qty
        {
            return false;
        }
        true
    }
}

/// Typed side-effect executed when entering a dialogue node or selecting an option.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DialogueEffect {
    /// Set or clear a journal flag.
    SetFlag { flag: FlagId, value: bool },
    /// Accept a quest from the quest catalog.
    AcceptQuest { quest: QuestId },
    /// Grant currency directly to the player's wallet.
    GrantCurrency { amount: u64 },
    /// Signal opening a vendor trade session.
    OpenVendor { vendor: VendorId },
    /// Adjust standing score with `faction` by `delta`.
    AdjustFactionStanding { faction: FactionId, delta: i32 },
}

/// Authored player response option on a dialogue node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialogueOptionDef {
    /// Unique option ID within the node.
    pub id: DialogueOptionId,
    /// Gate controlling option availability.
    pub gate: DialogueGate,
    /// Side-effects applied when chosen.
    pub effects: Vec<DialogueEffect>,
    /// Next node to enter, or `None` to end the dialogue.
    pub next_node: Option<DialogueNodeId>,
}

/// Authored dialogue node owned by a speaker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialogueNodeDef {
    /// Node identifier.
    pub id: DialogueNodeId,
    /// Speaking actor/archetype ID.
    pub speaker: SpeakerId,
    /// Side-effects executed automatically upon entering this node.
    pub on_enter_effects: Vec<DialogueEffect>,
    /// Ordered branching options presented to the player.
    pub options: Vec<DialogueOptionDef>,
}

/// Complete authored dialogue graph.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialogueGraphDef {
    /// Interned dialogue graph ID.
    pub id: DialogueId,
    /// Entry node when starting this dialogue.
    pub entry_node: DialogueNodeId,
    /// Ordered map of nodes in this graph.
    pub nodes: BTreeMap<DialogueNodeId, DialogueNodeDef>,
}

/// Catalog of authored dialogue graphs.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialogueCatalog {
    graphs: BTreeMap<DialogueId, DialogueGraphDef>,
}

impl DialogueCatalog {
    /// Creates an empty dialogue catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces a dialogue graph.
    pub fn register(&mut self, graph: DialogueGraphDef) {
        self.graphs.insert(graph.id, graph);
    }

    /// Looks up a dialogue graph by ID.
    #[must_use]
    pub fn get(&self, id: DialogueId) -> Option<&DialogueGraphDef> {
        self.graphs.get(&id)
    }
}

/// Read-only evaluation context for checking [`DialogueGate`] conditions.
#[derive(Debug)]
pub struct DialogueEvalContext<'a> {
    pub player_faction: FactionId,
    pub journal: &'a QuestJournal,
    pub inventory: &'a SimInventory,
    pub factions: &'a FactionMatrix,
}

/// Mutable execution context for applying [`DialogueEffect`] mutations.
#[derive(Debug)]
pub struct DialogueMutContext<'a> {
    pub player_faction: FactionId,
    pub quest_catalog: &'a QuestCatalog,
    pub journal: &'a mut QuestJournal,
    pub wallet: &'a mut Wallet,
    pub inventory: &'a SimInventory,
    pub factions: &'a mut FactionMatrix,
}

impl DialogueMutContext<'_> {
    fn as_eval(&self) -> DialogueEvalContext<'_> {
        DialogueEvalContext {
            player_faction: self.player_faction,
            journal: self.journal,
            inventory: self.inventory,
            factions: self.factions,
        }
    }
}

/// Typed events emitted during dialogue branching.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DialogueEvent {
    /// Dialogue started at `entry_node`.
    Started {
        dialogue: DialogueId,
        entry_node: DialogueNodeId,
    },
    /// Entered a node spoken by `speaker`.
    NodeEntered {
        dialogue: DialogueId,
        node: DialogueNodeId,
        speaker: SpeakerId,
        visit_count: u32,
    },
    /// Player selected an eligible option.
    OptionSelected {
        dialogue: DialogueId,
        node: DialogueNodeId,
        option: DialogueOptionId,
    },
    /// A vendor handoff effect was triggered.
    VendorRequested { vendor: VendorId },
    /// Dialogue ended cleanly.
    Ended { dialogue: DialogueId },
}

/// Per-actor dialogue session component tracking active graph, node, and visit memory.
#[derive(Component, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialogueSession {
    pub active_dialogue: Option<DialogueId>,
    pub current_node: Option<DialogueNodeId>,
    pub visited_nodes: BTreeMap<DialogueNodeId, u32>,
    pub history: Vec<(DialogueNodeId, DialogueOptionId)>,
}

impl DialogueSession {
    /// Creates an idle dialogue session.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts `dialogue_id` at its entry node and applies `on_enter_effects`.
    pub fn start(
        &mut self,
        catalog: &DialogueCatalog,
        dialogue_id: DialogueId,
        ctx: &mut DialogueMutContext<'_>,
    ) -> Result<Vec<DialogueEvent>, SocialEconomyError> {
        let graph = catalog
            .get(dialogue_id)
            .ok_or(SocialEconomyError::UnknownDialogue(dialogue_id))?;
        let entry = graph
            .nodes
            .get(&graph.entry_node)
            .ok_or(SocialEconomyError::UnknownDialogueNode(graph.entry_node))?;

        self.active_dialogue = Some(dialogue_id);
        self.current_node = Some(entry.id);
        let visits = self.visited_nodes.entry(entry.id).or_insert(0);
        *visits = visits.saturating_add(1);
        let visit_count = *visits;

        let mut events = vec![
            DialogueEvent::Started {
                dialogue: dialogue_id,
                entry_node: entry.id,
            },
            DialogueEvent::NodeEntered {
                dialogue: dialogue_id,
                node: entry.id,
                speaker: entry.speaker,
                visit_count,
            },
        ];
        Self::apply_effects(&entry.on_enter_effects, ctx, &mut events);
        Ok(events)
    }

    /// Returns all option IDs on the current node whose gates are satisfied.
    #[must_use]
    pub fn available_options(
        &self,
        catalog: &DialogueCatalog,
        ctx: &DialogueEvalContext<'_>,
    ) -> Vec<DialogueOptionId> {
        let (Some(dialogue_id), Some(node_id)) = (self.active_dialogue, self.current_node) else {
            return Vec::new();
        };
        let Some(node) = catalog.get(dialogue_id).and_then(|g| g.nodes.get(&node_id)) else {
            return Vec::new();
        };
        node.options
            .iter()
            .filter(|opt| opt.gate.is_satisfied(ctx))
            .map(|opt| opt.id)
            .collect()
    }

    /// Selects `option_id` on the current node after validating its gate, applying effects,
    /// and advancing to `next_node` (or ending the dialogue).
    pub fn select_option(
        &mut self,
        catalog: &DialogueCatalog,
        option_id: DialogueOptionId,
        ctx: &mut DialogueMutContext<'_>,
    ) -> Result<Vec<DialogueEvent>, SocialEconomyError> {
        let (Some(dialogue_id), Some(node_id)) = (self.active_dialogue, self.current_node) else {
            return Err(SocialEconomyError::NoActiveDialogue);
        };
        let graph = catalog
            .get(dialogue_id)
            .ok_or(SocialEconomyError::UnknownDialogue(dialogue_id))?;
        let node = graph
            .nodes
            .get(&node_id)
            .ok_or(SocialEconomyError::UnknownDialogueNode(node_id))?;
        let option = node
            .options
            .iter()
            .find(|o| o.id == option_id)
            .ok_or(SocialEconomyError::UnknownDialogueOption(option_id))?;

        if !option.gate.is_satisfied(&ctx.as_eval()) {
            return Err(SocialEconomyError::DialogueOptionGated(option_id));
        }

        self.history.push((node_id, option_id));
        let mut events = vec![DialogueEvent::OptionSelected {
            dialogue: dialogue_id,
            node: node_id,
            option: option_id,
        }];
        Self::apply_effects(&option.effects, ctx, &mut events);

        if let Some(next_id) = option.next_node {
            let next_node = graph
                .nodes
                .get(&next_id)
                .ok_or(SocialEconomyError::UnknownDialogueNode(next_id))?;
            self.current_node = Some(next_id);
            let visits = self.visited_nodes.entry(next_id).or_insert(0);
            *visits = visits.saturating_add(1);
            let visit_count = *visits;

            events.push(DialogueEvent::NodeEntered {
                dialogue: dialogue_id,
                node: next_id,
                speaker: next_node.speaker,
                visit_count,
            });
            Self::apply_effects(&next_node.on_enter_effects, ctx, &mut events);
        } else {
            self.active_dialogue = None;
            self.current_node = None;
            events.push(DialogueEvent::Ended {
                dialogue: dialogue_id,
            });
        }

        Ok(events)
    }

    fn apply_effects(
        effects: &[DialogueEffect],
        ctx: &mut DialogueMutContext<'_>,
        events: &mut Vec<DialogueEvent>,
    ) {
        for &effect in effects {
            match effect {
                DialogueEffect::SetFlag { flag, value } => {
                    ctx.journal.set_flag(flag, value);
                }
                DialogueEffect::AcceptQuest { quest } => {
                    let _ = ctx.journal.accept_quest(ctx.quest_catalog, quest);
                }
                DialogueEffect::GrantCurrency { amount } => {
                    ctx.wallet.currency = ctx.wallet.currency.saturating_add(amount);
                }
                DialogueEffect::OpenVendor { vendor } => {
                    events.push(DialogueEvent::VendorRequested { vendor });
                }
                DialogueEffect::AdjustFactionStanding { faction, delta } => {
                    ctx.factions
                        .adjust_score_symmetric(ctx.player_faction, faction, delta);
                }
            }
        }
    }

    /// Feeds canonical dialogue session state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_bool(self.active_dialogue.is_some());
        if let Some(id) = self.active_dialogue {
            hasher.write_u32(id.0);
        }
        hasher.write_bool(self.current_node.is_some());
        if let Some(id) = self.current_node {
            hasher.write_u32(id.0);
        }
        hasher.write_u32(self.visited_nodes.len() as u32);
        for (&node, &count) in &self.visited_nodes {
            hasher.write_u32(node.0);
            hasher.write_u32(count);
        }
        hasher.write_u32(self.history.len() as u32);
        for &(node, opt) in &self.history {
            hasher.write_u32(node.0);
            hasher.write_u32(opt.0);
        }
    }

    /// Computes canonical FNV-1a 64-bit digest of this dialogue session.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

// ============================================================================
// Domain 3 — Vendor Economy (Trade, Resale Rounding, 120 Hz Restock)
// ============================================================================

/// Integer rounding policy for vendor resale pricing (zero floating-point drift).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResaleRounding {
    /// Standard half-up rounding: `(base * bps + 5_000) / 10_000`.
    #[default]
    HalfUp,
    /// Always round down: `(base * bps) / 10_000`.
    Floor,
    /// Always round up: `(base * bps + 9_999) / 10_000`.
    Ceil,
}

impl ResaleRounding {
    const fn tag(self) -> u8 {
        match self {
            Self::HalfUp => 1,
            Self::Floor => 2,
            Self::Ceil => 3,
        }
    }
}

/// Computes exact integer resale unit price using basis points and [`ResaleRounding`].
#[must_use]
pub fn compute_resale_unit_price(
    base_price: u64,
    resale_bps: u32,
    rounding: ResaleRounding,
) -> u64 {
    let numer = u128::from(base_price) * u128::from(resale_bps);
    let denom = u128::from(BASIS_POINTS_DENOM);
    let rounded = match rounding {
        ResaleRounding::HalfUp => (numer + denom / 2) / denom,
        ResaleRounding::Floor => numer / denom,
        ResaleRounding::Ceil => numer.div_ceil(denom),
    };
    u64::try_from(rounded).unwrap_or(u64::MAX)
}

/// Single stocked item entry on a vendor shelf with 120 Hz restock timer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VendorStockEntry {
    /// Interned item ID.
    pub item: ItemId,
    /// Unit price charged to players buying this item.
    pub unit_buy_price: u64,
    /// Current stock quantity available.
    pub quantity: u32,
    /// Maximum shelf capacity.
    pub max_stock: u32,
    /// Quantity added per restock pulse.
    pub restock_amount: u32,
    /// Restock interval in canonical 120 Hz ticks (`0` = never restocks).
    pub restock_interval_ticks: u64,
    /// Remaining ticks until next restock pulse (`0` when at `max_stock` or inactive).
    pub ticks_until_restock: u64,
}

impl VendorStockEntry {
    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u32(self.item.0);
        h.write_u64(self.unit_buy_price);
        h.write_u32(self.quantity);
        h.write_u32(self.max_stock);
        h.write_u32(self.restock_amount);
        h.write_u64(self.restock_interval_ticks);
        h.write_u64(self.ticks_until_restock);
    }
}

/// Per-vendor inventory & pricing state component.
#[derive(Component, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VendorInventory {
    /// Interned vendor ID.
    pub vendor_id: VendorId,
    /// Optional owning faction.
    pub faction: Option<FactionId>,
    /// Vendor's liquid currency reserve for buying items from players.
    pub vendor_currency: u64,
    /// Resale rate in basis points (e.g., `5_000` = 50% of buy price).
    pub resale_bps: u32,
    /// Deterministic rounding policy for resale prices.
    pub resale_rounding: ResaleRounding,
    /// Ordered stock table keyed by [`ItemId`].
    pub stock: BTreeMap<ItemId, VendorStockEntry>,
}

impl VendorInventory {
    /// Creates a new vendor inventory with configurable currency reserve and resale basis points.
    #[must_use]
    pub fn new(
        vendor_id: VendorId,
        vendor_currency: u64,
        resale_bps: u32,
        resale_rounding: ResaleRounding,
    ) -> Self {
        Self {
            vendor_id,
            faction: None,
            vendor_currency,
            resale_bps,
            resale_rounding,
            stock: BTreeMap::new(),
        }
    }

    /// Registers or replaces a shelf stock entry.
    pub fn add_stock_entry(&mut self, entry: VendorStockEntry) {
        self.stock.insert(entry.item, entry);
    }

    /// Feeds canonical vendor state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_u32(self.vendor_id.0);
        hasher.write_bool(self.faction.is_some());
        if let Some(f) = self.faction {
            hasher.write_u32(f.0);
        }
        hasher.write_u64(self.vendor_currency);
        hasher.write_u32(self.resale_bps);
        hasher.write_u8(self.resale_rounding.tag());
        hasher.write_u32(self.stock.len() as u32);
        for entry in self.stock.values() {
            entry.hash_into(hasher);
        }
    }

    /// Computes canonical FNV-1a 64-bit digest of this vendor inventory.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

/// Global catalog of vendors and fallback base item prices.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VendorCatalog {
    /// Vendors indexed by [`VendorId`].
    pub vendors: BTreeMap<VendorId, VendorInventory>,
    /// Fallback base prices for items sold to vendors that do not stock them.
    pub base_prices: BTreeMap<ItemId, u64>,
}

impl VendorCatalog {
    /// Creates an empty vendor catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a vendor.
    pub fn register_vendor(&mut self, vendor: VendorInventory) {
        self.vendors.insert(vendor.vendor_id, vendor);
    }

    /// Registers a fallback base price for an item.
    pub fn set_base_price(&mut self, item: ItemId, price: u64) {
        self.base_prices.insert(item, price);
    }

    /// Computes canonical FNV-1a 64-bit digest of the entire vendor catalog.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        h.write_u32(self.vendors.len() as u32);
        for vendor in self.vendors.values() {
            vendor.hash_into(&mut h);
        }
        h.write_u32(self.base_prices.len() as u32);
        for (&item, &price) in &self.base_prices {
            h.write_u32(item.0);
            h.write_u64(price);
        }
        h.finish()
    }
}

/// Direction of a completed trade transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TradeKind {
    Buy,
    Sell,
}

/// Receipt returned by [`execute_buy`] and [`execute_sell`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TradeResult {
    pub kind: TradeKind,
    pub vendor_id: VendorId,
    pub item: ItemId,
    pub quantity: u32,
    pub unit_price: u64,
    pub total_price: u64,
    pub player_currency_after: u64,
    pub vendor_currency_after: u64,
}

/// Typed vendor lifecycle event emitted during restock ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VendorEvent {
    /// A shelf item restocked by `added` units.
    Restocked {
        vendor_id: VendorId,
        item: ItemId,
        added: u32,
        new_quantity: u32,
    },
}

/// Executes an atomic player buy from `vendor` with exact stack-quantity cost checks
/// and overdraft refusal.
pub fn execute_buy(
    vendor: &mut VendorInventory,
    wallet: &mut Wallet,
    inventory: &mut SimInventory,
    item_catalog: &SimItemCatalog,
    item: ItemId,
    quantity: u32,
) -> Result<TradeResult, SocialEconomyError> {
    if quantity == 0 {
        return Err(SocialEconomyError::InvalidTradeQuantity);
    }
    let entry = vendor
        .stock
        .get(&item)
        .ok_or(SocialEconomyError::ItemNotStocked {
            vendor: vendor.vendor_id,
            item,
        })?;
    if entry.quantity < quantity {
        return Err(SocialEconomyError::InsufficientVendorStock {
            vendor: vendor.vendor_id,
            item,
            needed: quantity,
            available: entry.quantity,
        });
    }
    let unit_price = entry.unit_buy_price;
    let total_price = unit_price
        .checked_mul(u64::from(quantity))
        .ok_or(SocialEconomyError::PriceOverflow)?;
    if wallet.currency < total_price {
        return Err(SocialEconomyError::InsufficientCurrency {
            needed: total_price,
            available: wallet.currency,
        });
    }

    // Validate & apply inventory addition before committing currency/stock changes.
    inventory.add(item, quantity, item_catalog)?;

    wallet.currency -= total_price;
    vendor.vendor_currency = vendor.vendor_currency.saturating_add(total_price);

    if let Some(stock_mut) = vendor.stock.get_mut(&item) {
        stock_mut.quantity -= quantity;
        if stock_mut.quantity < stock_mut.max_stock
            && stock_mut.restock_interval_ticks > 0
            && stock_mut.ticks_until_restock == 0
        {
            stock_mut.ticks_until_restock = stock_mut.restock_interval_ticks;
        }
    }

    Ok(TradeResult {
        kind: TradeKind::Buy,
        vendor_id: vendor.vendor_id,
        item,
        quantity,
        unit_price,
        total_price,
        player_currency_after: wallet.currency,
        vendor_currency_after: vendor.vendor_currency,
    })
}

/// Executes an atomic player sell to `vendor` with deterministic resale price rounding
/// and vendor overdraft refusal.
pub fn execute_sell(
    vendor: &mut VendorInventory,
    base_prices: &BTreeMap<ItemId, u64>,
    wallet: &mut Wallet,
    inventory: &mut SimInventory,
    item: ItemId,
    quantity: u32,
) -> Result<TradeResult, SocialEconomyError> {
    if quantity == 0 {
        return Err(SocialEconomyError::InvalidTradeQuantity);
    }
    let base_price = vendor
        .stock
        .get(&item)
        .map(|e| e.unit_buy_price)
        .or_else(|| base_prices.get(&item).copied())
        .ok_or(SocialEconomyError::UnpricedItem(item))?;

    let unit_price =
        compute_resale_unit_price(base_price, vendor.resale_bps, vendor.resale_rounding);
    let total_price = unit_price
        .checked_mul(u64::from(quantity))
        .ok_or(SocialEconomyError::PriceOverflow)?;

    if vendor.vendor_currency < total_price {
        return Err(SocialEconomyError::InsufficientVendorCurrency {
            vendor: vendor.vendor_id,
            needed: total_price,
            available: vendor.vendor_currency,
        });
    }

    // Remove from player inventory first; fails cleanly without side effects if player lacks items.
    inventory.remove(item, quantity)?;

    vendor.vendor_currency -= total_price;
    wallet.currency = wallet.currency.saturating_add(total_price);

    if let Some(stock_mut) = vendor.stock.get_mut(&item) {
        stock_mut.quantity = stock_mut
            .quantity
            .saturating_add(quantity)
            .min(stock_mut.max_stock);
        if stock_mut.quantity >= stock_mut.max_stock {
            stock_mut.ticks_until_restock = 0;
        }
    }

    Ok(TradeResult {
        kind: TradeKind::Sell,
        vendor_id: vendor.vendor_id,
        item,
        quantity,
        unit_price,
        total_price,
        player_currency_after: wallet.currency,
        vendor_currency_after: vendor.vendor_currency,
    })
}

/// Advances all 120 Hz restock timers on `vendor` by `elapsed_ticks` and returns restock events.
pub fn step_vendor_restock(vendor: &mut VendorInventory, elapsed_ticks: u64) -> Vec<VendorEvent> {
    if elapsed_ticks == 0 {
        return Vec::new();
    }
    let mut events = Vec::new();
    let vendor_id = vendor.vendor_id;

    for entry in vendor.stock.values_mut() {
        if entry.quantity >= entry.max_stock
            || entry.restock_interval_ticks == 0
            || entry.restock_amount == 0
        {
            entry.ticks_until_restock = 0;
            continue;
        }

        if entry.ticks_until_restock == 0 {
            entry.ticks_until_restock = entry.restock_interval_ticks;
        }

        let mut remaining = elapsed_ticks;
        let mut total_added = 0u32;

        while remaining > 0 && entry.quantity < entry.max_stock {
            if remaining >= entry.ticks_until_restock {
                remaining -= entry.ticks_until_restock;
                let before = entry.quantity;
                entry.quantity = entry
                    .quantity
                    .saturating_add(entry.restock_amount)
                    .min(entry.max_stock);
                total_added = total_added.saturating_add(entry.quantity - before);
                if entry.quantity < entry.max_stock {
                    entry.ticks_until_restock = entry.restock_interval_ticks;
                } else {
                    entry.ticks_until_restock = 0;
                }
            } else {
                entry.ticks_until_restock -= remaining;
                remaining = 0;
            }
        }

        if total_added > 0 {
            events.push(VendorEvent::Restocked {
                vendor_id,
                item: entry.item,
                added: total_added,
                new_quantity: entry.quantity,
            });
        }
    }

    events
}

/// Bevy ECS once-per-tick (120 Hz) system advancing restock timers on all [`VendorInventory`] entities.
pub fn step_vendor_restock_system(
    mut vendors: Query<&mut VendorInventory>,
    mut events: ResMut<SimEventQueue<VendorEvent>>,
) {
    for mut vendor in &mut vendors {
        for ev in step_vendor_restock(&mut vendor, 1) {
            events.push(ev);
        }
    }
}

// ============================================================================
// Domain 4 — AI Perception (8 Hz / 15-tick @ 120 Hz) & Faction Affiliation
// ============================================================================

/// Discrete standing tier between two factions.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum AffiliationStanding {
    Hostile,
    #[default]
    Neutral,
    Allied,
}

impl AffiliationStanding {
    /// Numeric rank (`Hostile = 0`, `Neutral = 1`, `Allied = 2`) for gate comparisons.
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Hostile => 0,
            Self::Neutral => 1,
            Self::Allied => 2,
        }
    }
}

/// Faction membership component attached to actors and NPCs.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FactionAffiliation {
    pub faction: FactionId,
}

/// Pairwise faction standing matrix (`Resource`) supporting symmetric & asymmetric relations.
#[derive(Resource, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactionMatrix {
    /// Score threshold `>= allied_threshold` maps to [`AffiliationStanding::Allied`].
    pub allied_threshold: i32,
    /// Score threshold `<= hostile_threshold` maps to [`AffiliationStanding::Hostile`].
    pub hostile_threshold: i32,
    /// Directed standing scores in `[-100, 100]` keyed by `(observer, target)`.
    scores: BTreeMap<(FactionId, FactionId), i32>,
}

impl Default for FactionMatrix {
    fn default() -> Self {
        Self {
            allied_threshold: 50,
            hostile_threshold: -25,
            scores: BTreeMap::new(),
        }
    }
}

impl FactionMatrix {
    /// Creates a faction standing matrix with default thresholds (`+50` allied, `-25` hostile).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the numeric standing score from `observer` toward `target` (`[-100, 100]`).
    #[must_use]
    pub fn score(&self, observer: FactionId, target: FactionId) -> i32 {
        if let Some(&s) = self.scores.get(&(observer, target)) {
            return s;
        }
        if observer == target { 100 } else { 0 }
    }

    /// Returns the discrete [`AffiliationStanding`] from `observer` toward `target`.
    #[must_use]
    pub fn standing(&self, observer: FactionId, target: FactionId) -> AffiliationStanding {
        let s = self.score(observer, target);
        if s >= self.allied_threshold {
            AffiliationStanding::Allied
        } else if s <= self.hostile_threshold {
            AffiliationStanding::Hostile
        } else {
            AffiliationStanding::Neutral
        }
    }

    /// Returns `true` when `observer` treats `target` as hostile.
    #[must_use]
    pub fn is_hostile(&self, observer: FactionId, target: FactionId) -> bool {
        self.standing(observer, target) == AffiliationStanding::Hostile
    }

    /// Sets a directed standing score clamped to `[-100, 100]`.
    pub fn set_score(&mut self, observer: FactionId, target: FactionId, score: i32) {
        self.scores
            .insert((observer, target), score.clamp(-100, 100));
    }

    /// Sets a symmetric standing score for both `(a, b)` and `(b, a)`.
    pub fn set_score_symmetric(&mut self, a: FactionId, b: FactionId, score: i32) {
        self.set_score(a, b, score);
        self.set_score(b, a, score);
    }

    /// Sets a symmetric discrete standing tier for `(a, b)` and `(b, a)`.
    pub fn set_standing_symmetric(
        &mut self,
        a: FactionId,
        b: FactionId,
        standing: AffiliationStanding,
    ) {
        let score = match standing {
            AffiliationStanding::Allied => 100,
            AffiliationStanding::Neutral => 0,
            AffiliationStanding::Hostile => -100,
        };
        self.set_score_symmetric(a, b, score);
    }

    /// Adjusts symmetric standing score by `delta`, clamped to `[-100, 100]`.
    pub fn adjust_score_symmetric(&mut self, a: FactionId, b: FactionId, delta: i32) {
        let next_ab = self.score(a, b).saturating_add(delta).clamp(-100, 100);
        let next_ba = self.score(b, a).saturating_add(delta).clamp(-100, 100);
        self.scores.insert((a, b), next_ab);
        self.scores.insert((b, a), next_ba);
    }

    /// Feeds canonical faction matrix state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        hasher.write_i32(self.allied_threshold);
        hasher.write_i32(self.hostile_threshold);
        hasher.write_u32(self.scores.len() as u32);
        for (&(a, b), &score) in &self.scores {
            hasher.write_u32(a.0);
            hasher.write_u32(b.0);
            hasher.write_i32(score);
        }
    }

    /// Computes canonical FNV-1a 64-bit digest of this faction matrix.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

/// AI alertness escalation tier.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum AlertnessTier {
    #[default]
    Unaware,
    Suspicious,
    Alerted,
    Combat,
}

impl AlertnessTier {
    const fn tag(self) -> u8 {
        match self {
            Self::Unaware => 0,
            Self::Suspicious => 1,
            Self::Alerted => 2,
            Self::Combat => 3,
        }
    }
}

/// Sensory tuning parameters for an AI observer evaluated at 8 Hz (15 ticks @ 120 Hz).
#[derive(Component, Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerceptionConfig {
    /// Maximum sight distance in meters.
    pub sight_range: f32,
    /// Cosine of half the field-of-view angle (`0.5` = 60° half-angle / 120° total cone).
    pub sight_half_angle_cos: f32,
    /// Maximum hearing distance in meters.
    pub hearing_range: f32,
    /// Threat added per 8 Hz step while a hostile target is inside the unoccluded sight cone.
    pub sight_threat_per_step: f32,
    /// Threat multiplier for audible stimuli attenuated linearly by distance.
    pub hearing_threat_scale: f32,
    /// Threat decayed per 8 Hz step when a tracked target is not sensed.
    pub threat_decay_per_step: f32,
    /// Number of unsensed 8 Hz steps at zero threat before forgetting the target.
    pub memory_expiry_steps: u32,
    /// Threat threshold to enter [`AlertnessTier::Suspicious`].
    pub suspicious_threshold: f32,
    /// Threat threshold to enter [`AlertnessTier::Alerted`].
    pub alerted_threshold: f32,
    /// Threat threshold to enter [`AlertnessTier::Combat`].
    pub combat_threshold: f32,
}

impl Default for PerceptionConfig {
    fn default() -> Self {
        Self {
            sight_range: 25.0,
            sight_half_angle_cos: 0.5, // 120-degree total cone
            hearing_range: 15.0,
            sight_threat_per_step: 35.0,
            hearing_threat_scale: 30.0,
            threat_decay_per_step: 15.0,
            memory_expiry_steps: 4,
            suspicious_threshold: 25.0,
            alerted_threshold: 60.0,
            combat_threshold: 100.0,
        }
    }
}

impl PerceptionConfig {
    /// Classifies `threat` into its [`AlertnessTier`].
    #[must_use]
    pub fn classify_alertness(&self, threat: f32) -> AlertnessTier {
        if threat >= self.combat_threshold {
            AlertnessTier::Combat
        } else if threat >= self.alerted_threshold {
            AlertnessTier::Alerted
        } else if threat >= self.suspicious_threshold {
            AlertnessTier::Suspicious
        } else {
            AlertnessTier::Unaware
        }
    }
}

/// Sensory stimulus modality delivered to an observer's perception queue.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum StimulusKind {
    /// Visual contact check (`occluded = true` blocks line-of-sight).
    Sight { occluded: bool },
    /// Acoustic event with normalized loudness (`>= 0.0`).
    Sound { loudness: f32 },
}

/// Pending sensory stimulus queued for evaluation on the next 8 Hz boundary.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerceptionStimulus {
    pub target: StableSimId,
    pub target_faction: FactionId,
    pub position: [f32; 3],
    pub kind: StimulusKind,
}

/// Tracked threat & last-known-position memory for one perceived target.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerceivedTargetMemory {
    pub target: StableSimId,
    pub threat: f32,
    pub last_known_pos: [f32; 3],
    pub last_sensed_tick: u64,
    pub steps_since_sensed: u32,
    pub visible_now: bool,
}

impl PerceivedTargetMemory {
    fn hash_into(&self, h: &mut SimHasher) {
        h.write_u64(self.target.0);
        h.write_f32(self.threat);
        for coord in self.last_known_pos {
            h.write_f32(coord);
        }
        h.write_u64(self.last_sensed_tick);
        h.write_u32(self.steps_since_sensed);
        h.write_bool(self.visible_now);
    }
}

/// Typed once-per-tick perception transition events.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum PerceptionEvent {
    /// Observer's alertness tier changed on an 8 Hz evaluation boundary.
    AlertnessChanged {
        observer: StableSimId,
        previous: AlertnessTier,
        current: AlertnessTier,
        primary_target: Option<StableSimId>,
        tick: u64,
    },
    /// Observer forgot a previously tracked target after threat decayed to zero.
    TargetLost {
        observer: StableSimId,
        target: StableSimId,
        last_known_pos: [f32; 3],
        tick: u64,
    },
}

/// Per-observer AI perception memory component evaluated on exact 8 Hz (15-tick @ 120 Hz) cadence.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerceptionMemory {
    /// Observer's current world position `[x, y, z]`.
    pub observer_pos: [f32; 3],
    /// Observer's normalized facing vector `[x, y, z]`.
    pub observer_forward: [f32; 3],
    /// Observer's faction for hostility filtering.
    pub faction: FactionId,
    /// Current alertness tier derived from peak tracked threat.
    pub alertness: AlertnessTier,
    /// Highest-threat tracked target (deterministic tie-break by lowest [`StableSimId`]).
    pub primary_target: Option<StableSimId>,
    /// Tracked targets ordered by [`StableSimId`].
    pub targets: BTreeMap<StableSimId, PerceivedTargetMemory>,
    /// Last 120 Hz tick on which an 8 Hz evaluation ran.
    pub last_eval_tick: u64,
    /// Stimuli accumulated between 8 Hz boundaries.
    pub pending_stimuli: Vec<PerceptionStimulus>,
}

impl PerceptionMemory {
    /// Creates a new unaware perception memory at `observer_pos` facing `observer_forward`.
    #[must_use]
    pub fn new(observer_pos: [f32; 3], observer_forward: [f32; 3], faction: FactionId) -> Self {
        Self {
            observer_pos,
            observer_forward: normalize3(observer_forward),
            faction,
            alertness: AlertnessTier::Unaware,
            primary_target: None,
            targets: BTreeMap::new(),
            last_eval_tick: 0,
            pending_stimuli: Vec::new(),
        }
    }

    /// Queues a sensory stimulus to be evaluated on the next 8 Hz (15-tick) boundary.
    pub fn push_stimulus(&mut self, stimulus: PerceptionStimulus) {
        self.pending_stimuli.push(stimulus);
    }

    /// Returns the last-known world position of `target`, if currently remembered.
    #[must_use]
    pub fn last_known_position(&self, target: StableSimId) -> Option<[f32; 3]> {
        self.targets.get(&target).map(|m| m.last_known_pos)
    }

    /// Feeds canonical perception memory state into `hasher`.
    pub fn hash_into(&self, hasher: &mut SimHasher) {
        for c in self.observer_pos {
            hasher.write_f32(c);
        }
        for c in self.observer_forward {
            hasher.write_f32(c);
        }
        hasher.write_u32(self.faction.0);
        hasher.write_u8(self.alertness.tag());
        hasher.write_bool(self.primary_target.is_some());
        if let Some(id) = self.primary_target {
            hasher.write_u64(id.0);
        }
        hasher.write_u64(self.last_eval_tick);
        hasher.write_u32(self.targets.len() as u32);
        for mem in self.targets.values() {
            mem.hash_into(hasher);
        }
    }

    /// Computes canonical FNV-1a 64-bit digest of this perception memory.
    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut h = SimHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq <= f32::EPSILON {
        [0.0, 0.0, 1.0]
    } else {
        let inv = len_sq.sqrt().recip();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    }
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn len3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

/// Evaluates AI perception strictly on the canonical **8 Hz (15-tick @ 120 Hz)** boundary.
///
/// On non-boundary ticks (`tick == 0 || tick % 15 != 0`), returns immediately without
/// mutating memory or draining `pending_stimuli`.
pub fn step_perception_8hz(
    tick: u64,
    observer_id: StableSimId,
    config: &PerceptionConfig,
    memory: &mut PerceptionMemory,
    factions: &FactionMatrix,
) -> Vec<PerceptionEvent> {
    if tick == 0 || !tick.is_multiple_of(PERCEPTION_CADENCE_TICKS) {
        return Vec::new();
    }

    memory.last_eval_tick = tick;
    let stimuli: Vec<PerceptionStimulus> = memory.pending_stimuli.drain(..).collect();
    let forward = normalize3(memory.observer_forward);
    let mut sensed_this_step: BTreeSet<StableSimId> = BTreeSet::new();

    // Clear instantaneous visibility before processing this step's stimuli.
    for entry in memory.targets.values_mut() {
        entry.visible_now = false;
    }

    for stim in stimuli {
        if !factions.is_hostile(memory.faction, stim.target_faction) {
            continue;
        }
        let delta = sub3(stim.position, memory.observer_pos);
        let dist = len3(delta);

        let (threat_gain, is_visible) = match stim.kind {
            StimulusKind::Sight { occluded } => {
                if occluded || dist > config.sight_range {
                    (0.0, false)
                } else if dist <= f32::EPSILON {
                    (config.sight_threat_per_step, true)
                } else {
                    let dir = [delta[0] / dist, delta[1] / dist, delta[2] / dist];
                    if dot3(dir, forward) >= config.sight_half_angle_cos {
                        (config.sight_threat_per_step, true)
                    } else {
                        (0.0, false)
                    }
                }
            }
            StimulusKind::Sound { loudness } => {
                if loudness <= 0.0 || dist > config.hearing_range || config.hearing_range <= 0.0 {
                    (0.0, false)
                } else {
                    let attenuation = (1.0 - dist / config.hearing_range).clamp(0.0, 1.0);
                    (loudness * config.hearing_threat_scale * attenuation, false)
                }
            }
        };

        if threat_gain > 0.0 {
            sensed_this_step.insert(stim.target);
            let entry = memory
                .targets
                .entry(stim.target)
                .or_insert(PerceivedTargetMemory {
                    target: stim.target,
                    threat: 0.0,
                    last_known_pos: stim.position,
                    last_sensed_tick: tick,
                    steps_since_sensed: 0,
                    visible_now: false,
                });
            entry.threat = (entry.threat + threat_gain).min(config.combat_threshold.max(100.0));
            entry.last_known_pos = stim.position;
            entry.last_sensed_tick = tick;
            entry.steps_since_sensed = 0;
            if is_visible {
                entry.visible_now = true;
            }
        }
    }

    let mut events = Vec::new();
    let mut expired = Vec::new();

    for (&target_id, entry) in &mut memory.targets {
        if !sensed_this_step.contains(&target_id) {
            entry.threat = (entry.threat - config.threat_decay_per_step).max(0.0);
            entry.steps_since_sensed = entry.steps_since_sensed.saturating_add(1);
            if entry.threat <= 0.0 && entry.steps_since_sensed >= config.memory_expiry_steps {
                expired.push((target_id, entry.last_known_pos));
            }
        }
    }

    for (target_id, last_known_pos) in expired {
        memory.targets.remove(&target_id);
        events.push(PerceptionEvent::TargetLost {
            observer: observer_id,
            target: target_id,
            last_known_pos,
            tick,
        });
    }

    // Recompute primary target (max threat, tie-broken by lowest StableSimId) and alertness tier.
    let mut best_target: Option<StableSimId> = None;
    let mut peak_threat = 0.0_f32;
    for (&target_id, entry) in &memory.targets {
        if entry.threat > peak_threat {
            peak_threat = entry.threat;
            best_target = Some(target_id);
        }
    }

    let previous = memory.alertness;
    let current = config.classify_alertness(peak_threat);
    memory.primary_target = if peak_threat > 0.0 { best_target } else { None };
    memory.alertness = current;

    if current != previous {
        events.push(PerceptionEvent::AlertnessChanged {
            observer: observer_id,
            previous,
            current,
            primary_target: memory.primary_target,
            tick,
        });
    }

    events
}

/// Bevy ECS once-per-tick system driving 8 Hz AI perception across all observers.
pub fn step_perception_8hz_system(
    clock: Res<SimClock>,
    factions: Res<FactionMatrix>,
    mut events: ResMut<SimEventQueue<PerceptionEvent>>,
    mut observers: Query<(&StableSimId, &PerceptionConfig, &mut PerceptionMemory)>,
) {
    if clock.tick == 0 || !clock.tick.is_multiple_of(PERCEPTION_CADENCE_TICKS) {
        return;
    }
    let mut ordered: Vec<(StableSimId, PerceptionConfig)> =
        observers.iter().map(|(id, cfg, _)| (*id, *cfg)).collect();
    ordered.sort_by_key(|(id, _)| *id);

    for (observer_id, cfg) in ordered {
        if let Some((_, _, mut mem)) = observers.iter_mut().find(|(id, _, _)| **id == observer_id) {
            for ev in step_perception_8hz(clock.tick, observer_id, &cfg, &mut mem, &factions) {
                events.push(ev);
            }
        }
    }
}

// ============================================================================
// Canonical World-Level Social & Economy FNV-1a Digest
// ============================================================================

/// Computes a canonical FNV-1a 64-bit digest across all social & economy resources and
/// entity components in `world`, strictly sorted by [`StableSimId`].
#[must_use]
pub fn compute_social_economy_digest(world: &mut World) -> u64 {
    let mut h = SimHasher::new();

    if let Some(factions) = world.get_resource::<FactionMatrix>() {
        h.write_u8(1);
        factions.hash_into(&mut h);
    } else {
        h.write_u8(0);
    }

    if let Some(vendors) = world.get_resource::<VendorCatalog>() {
        h.write_u8(1);
        h.write_u64(vendors.digest());
    } else {
        h.write_u8(0);
    }

    if let Some(shared_journal) = world.get_resource::<QuestJournal>() {
        h.write_u8(1);
        shared_journal.hash_into(&mut h);
    } else {
        h.write_u8(0);
    }

    let mut ids: Vec<StableSimId> = {
        let mut q = world.query::<&StableSimId>();
        q.iter(world).copied().collect()
    };
    ids.sort();

    h.write_u32(ids.len() as u32);
    for id in ids {
        h.write_u64(id.0);

        let wallet = {
            let mut q = world.query::<(&StableSimId, &Wallet)>();
            q.iter(world).find(|(sid, _)| **sid == id).map(|(_, w)| *w)
        };
        h.write_bool(wallet.is_some());
        if let Some(w) = wallet {
            w.hash_into(&mut h);
        }

        let journal_digest = {
            let mut q = world.query::<(&StableSimId, &QuestJournal)>();
            q.iter(world)
                .find(|(sid, _)| **sid == id)
                .map(|(_, j)| j.digest())
        };
        h.write_bool(journal_digest.is_some());
        if let Some(d) = journal_digest {
            h.write_u64(d);
        }

        let dialogue_digest = {
            let mut q = world.query::<(&StableSimId, &DialogueSession)>();
            q.iter(world)
                .find(|(sid, _)| **sid == id)
                .map(|(_, s)| s.digest())
        };
        h.write_bool(dialogue_digest.is_some());
        if let Some(d) = dialogue_digest {
            h.write_u64(d);
        }

        let vendor_digest = {
            let mut q = world.query::<(&StableSimId, &VendorInventory)>();
            q.iter(world)
                .find(|(sid, _)| **sid == id)
                .map(|(_, v)| v.digest())
        };
        h.write_bool(vendor_digest.is_some());
        if let Some(d) = vendor_digest {
            h.write_u64(d);
        }

        let perception_digest = {
            let mut q = world.query::<(&StableSimId, &PerceptionMemory)>();
            q.iter(world)
                .find(|(sid, _)| **sid == id)
                .map(|(_, p)| p.digest())
        };
        h.write_bool(perception_digest.is_some());
        if let Some(d) = perception_digest {
            h.write_u64(d);
        }
    }

    h.finish()
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inventory::SimItemDef;

    fn sample_item_catalog() -> SimItemCatalog {
        let mut cat = SimItemCatalog::new();
        cat.register(SimItemDef {
            id: ItemId(1),
            max_stack: 20,
            weight: 1.0,
            equip_slot: None,
        });
        cat.register(SimItemDef {
            id: ItemId(2),
            max_stack: 10,
            weight: 2.0,
            equip_slot: None,
        });
        cat.register(SimItemDef {
            id: ItemId(3),
            max_stack: 5,
            weight: 50.0,
            equip_slot: None,
        });
        cat
    }

    fn sample_quest_catalog() -> QuestCatalog {
        let mut catalog = QuestCatalog::new();
        // Quest 1: multi-stage (discover outpost -> kill 2 raiders + deliver 3 herbs)
        catalog.register(QuestDef {
            id: QuestId(1),
            prerequisite_quests: vec![],
            prerequisite_flags: vec![],
            stages: vec![
                QuestStageDef {
                    stage_index: 0,
                    objectives: vec![ObjectiveDef {
                        id: ObjectiveId(10),
                        kind: ObjectiveKind::Discovery {
                            target: TargetId(100),
                        },
                        required_count: 1,
                        optional: false,
                    }],
                },
                QuestStageDef {
                    stage_index: 1,
                    objectives: vec![
                        ObjectiveDef {
                            id: ObjectiveId(20),
                            kind: ObjectiveKind::Kill {
                                target: TargetId(200),
                            },
                            required_count: 2,
                            optional: false,
                        },
                        ObjectiveDef {
                            id: ObjectiveId(21),
                            kind: ObjectiveKind::Delivery {
                                item: ItemId(1),
                                recipient: TargetId(300),
                            },
                            required_count: 3,
                            optional: false,
                        },
                    ],
                },
            ],
            reward: QuestReward {
                currency: 250,
                experience: 500,
                items: vec![(ItemId(2), 2)],
                set_flags: vec![FlagId(42)],
            },
        });
        // Quest 2: gated on Quest 1 completion AND FlagId(42)
        catalog.register(QuestDef {
            id: QuestId(2),
            prerequisite_quests: vec![QuestId(1)],
            prerequisite_flags: vec![FlagId(42)],
            stages: vec![QuestStageDef {
                stage_index: 0,
                objectives: vec![ObjectiveDef {
                    id: ObjectiveId(30),
                    kind: ObjectiveKind::Discovery {
                        target: TargetId(400),
                    },
                    required_count: 1,
                    optional: false,
                }],
            }],
            reward: QuestReward {
                currency: 100,
                experience: 100,
                items: vec![],
                set_flags: vec![],
            },
        });
        catalog
    }

    #[test]
    fn multi_stage_quest_progression_atomic_reward_and_late_join_sync() {
        let quest_catalog = sample_quest_catalog();
        let item_catalog = sample_item_catalog();
        let mut journal = QuestJournal::new();

        // Prerequisite gate rejects Quest 2 before Quest 1 completes.
        assert_eq!(
            journal.accept_quest(&quest_catalog, QuestId(2)),
            Err(SocialEconomyError::MissingPrerequisiteQuest {
                quest: QuestId(2),
                missing: QuestId(1),
            })
        );

        // Accept Quest 1 -> Stage 0.
        let accepted = journal.accept_quest(&quest_catalog, QuestId(1)).unwrap();
        assert_eq!(
            accepted,
            vec![QuestEvent::Accepted {
                quest: QuestId(1),
                stage: 0
            }]
        );

        // Discovery advances Stage 0 -> Stage 1.
        let disc_ev = journal.record_discovery(&quest_catalog, TargetId(100));
        assert!(disc_ev.contains(&QuestEvent::StageAdvanced {
            quest: QuestId(1),
            from_stage: 0,
            to_stage: 1,
        }));
        assert_eq!(journal.get(QuestId(1)).unwrap().current_stage, 1);

        // Partial kill + delivery progress, then completion.
        journal.record_kill(&quest_catalog, TargetId(200), 1);
        journal.record_delivery(&quest_catalog, ItemId(1), TargetId(300), 3);
        assert!(journal.is_active(QuestId(1)));

        let finish_ev = journal.record_kill(&quest_catalog, TargetId(200), 1);
        assert!(finish_ev.contains(&QuestEvent::Completed { quest: QuestId(1) }));
        assert!(journal.is_completed(QuestId(1)));

        // Atomic reward refusal when inventory weight limit is exceeded.
        let mut wallet = Wallet::new(10);
        let mut tiny_inv = SimInventory::new(1, 1.0); // Reward ItemId(2) x2 weighs 4.0 > 1.0
        assert!(matches!(
            journal.claim_reward_atomic(
                &quest_catalog,
                QuestId(1),
                &mut wallet,
                &mut tiny_inv,
                &item_catalog
            ),
            Err(SocialEconomyError::Inventory(
                SimError::WeightExceeded { .. }
            ))
        ));
        assert_eq!(wallet.currency, 10);
        assert_eq!(wallet.experience, 0);
        assert!(!journal.has_flag(FlagId(42)));
        assert!(!journal.get(QuestId(1)).unwrap().reward_claimed);

        // Atomic reward succeeds when inventory has room.
        let mut bag = SimInventory::new(10, 100.0);
        let (reward, ev) = journal
            .claim_reward_atomic(
                &quest_catalog,
                QuestId(1),
                &mut wallet,
                &mut bag,
                &item_catalog,
            )
            .unwrap();
        assert_eq!(reward.currency, 250);
        assert_eq!(wallet.currency, 260);
        assert_eq!(wallet.experience, 500);
        assert_eq!(bag.count(ItemId(2)), 2);
        assert!(journal.has_flag(FlagId(42)));
        assert_eq!(
            ev,
            QuestEvent::RewardClaimed {
                quest: QuestId(1),
                currency: 250,
                experience: 500,
            }
        );

        // Double-claim is rejected.
        assert_eq!(
            journal.claim_reward_atomic(
                &quest_catalog,
                QuestId(1),
                &mut wallet,
                &mut bag,
                &item_catalog
            ),
            Err(SocialEconomyError::RewardAlreadyClaimed(QuestId(1)))
        );

        // Now Quest 2 prerequisite (Quest 1 + FlagId(42)) is satisfied!
        journal.accept_quest(&quest_catalog, QuestId(2)).unwrap();

        // Late-join snapshot export and hydration match bit-for-bit.
        let snapshot = journal.export_late_join_snapshot(1200);
        let hydrated = QuestJournal::from_late_join_snapshot(&snapshot);
        assert_eq!(hydrated, journal);
        assert_eq!(hydrated.digest(), snapshot.journal_digest);
    }

    #[test]
    fn dialogue_branching_gates_and_effects() {
        let quest_catalog = sample_quest_catalog();
        let mut dialogue_catalog = DialogueCatalog::new();
        let mut nodes = BTreeMap::new();
        nodes.insert(
            DialogueNodeId(1),
            DialogueNodeDef {
                id: DialogueNodeId(1),
                speaker: SpeakerId(7),
                on_enter_effects: vec![],
                options: vec![
                    DialogueOptionDef {
                        id: DialogueOptionId(1),
                        gate: DialogueGate {
                            min_faction_standing: Some((FactionId(2), AffiliationStanding::Allied)),
                            ..DialogueGate::default()
                        },
                        effects: vec![
                            DialogueEffect::GrantCurrency { amount: 75 },
                            DialogueEffect::OpenVendor {
                                vendor: VendorId(9),
                            },
                        ],
                        next_node: None,
                    },
                    DialogueOptionDef {
                        id: DialogueOptionId(2),
                        gate: DialogueGate::default(),
                        effects: vec![
                            DialogueEffect::AcceptQuest { quest: QuestId(1) },
                            DialogueEffect::AdjustFactionStanding {
                                faction: FactionId(2),
                                delta: 60,
                            },
                        ],
                        next_node: Some(DialogueNodeId(2)),
                    },
                ],
            },
        );
        nodes.insert(
            DialogueNodeId(2),
            DialogueNodeDef {
                id: DialogueNodeId(2),
                speaker: SpeakerId(7),
                on_enter_effects: vec![DialogueEffect::SetFlag {
                    flag: FlagId(99),
                    value: true,
                }],
                options: vec![DialogueOptionDef {
                    id: DialogueOptionId(3),
                    gate: DialogueGate::default(),
                    effects: vec![],
                    next_node: None,
                }],
            },
        );
        dialogue_catalog.register(DialogueGraphDef {
            id: DialogueId(5),
            entry_node: DialogueNodeId(1),
            nodes,
        });

        let mut journal = QuestJournal::new();
        let mut wallet = Wallet::new(0);
        let inv = SimInventory::new(10, 100.0);
        let mut factions = FactionMatrix::new();
        let mut session = DialogueSession::new();

        {
            let mut ctx = DialogueMutContext {
                player_faction: FactionId(1),
                quest_catalog: &quest_catalog,
                journal: &mut journal,
                wallet: &mut wallet,
                inventory: &inv,
                factions: &mut factions,
            };
            session
                .start(&dialogue_catalog, DialogueId(5), &mut ctx)
                .unwrap();
            // Option 1 requires Allied standing with Faction 2, so only Option 2 is available.
            assert_eq!(
                session.available_options(&dialogue_catalog, &ctx.as_eval()),
                vec![DialogueOptionId(2)]
            );
            assert_eq!(
                session.select_option(&dialogue_catalog, DialogueOptionId(1), &mut ctx),
                Err(SocialEconomyError::DialogueOptionGated(DialogueOptionId(1)))
            );

            // Selecting Option 2 accepts Quest 1, boosts faction standing to Allied, and enters Node 2.
            session
                .select_option(&dialogue_catalog, DialogueOptionId(2), &mut ctx)
                .unwrap();
            assert_eq!(session.current_node, Some(DialogueNodeId(2)));
        }

        assert!(journal.is_active(QuestId(1)));
        assert!(journal.has_flag(FlagId(99)));
        assert_eq!(
            factions.standing(FactionId(1), FactionId(2)),
            AffiliationStanding::Allied
        );
    }

    #[test]
    fn vendor_buy_overdraft_refusal_sell_rounding_and_restock_cycle() {
        let item_catalog = sample_item_catalog();
        let mut vendor = VendorInventory::new(VendorId(1), 500, 3_333, ResaleRounding::HalfUp);
        vendor.add_stock_entry(VendorStockEntry {
            item: ItemId(1),
            unit_buy_price: 15,
            quantity: 5,
            max_stock: 5,
            restock_amount: 2,
            restock_interval_ticks: 120, // 1.0 s @ 120 Hz
            ticks_until_restock: 0,
        });

        let mut wallet = Wallet::new(40);
        let mut inv = SimInventory::new(10, 100.0);

        // Overdraft refusal: 3 * 15 = 45 > 40 -> rejected with zero side effects.
        assert_eq!(
            execute_buy(
                &mut vendor,
                &mut wallet,
                &mut inv,
                &item_catalog,
                ItemId(1),
                3
            ),
            Err(SocialEconomyError::InsufficientCurrency {
                needed: 45,
                available: 40,
            })
        );
        assert_eq!(wallet.currency, 40);
        assert_eq!(vendor.stock[&ItemId(1)].quantity, 5);
        assert_eq!(inv.count(ItemId(1)), 0);

        // Valid buy: 2 * 15 = 30.
        let buy = execute_buy(
            &mut vendor,
            &mut wallet,
            &mut inv,
            &item_catalog,
            ItemId(1),
            2,
        )
        .unwrap();
        assert_eq!(buy.total_price, 30);
        assert_eq!(wallet.currency, 10);
        assert_eq!(vendor.vendor_currency, 530);
        assert_eq!(vendor.stock[&ItemId(1)].quantity, 3);
        assert_eq!(vendor.stock[&ItemId(1)].ticks_until_restock, 120);

        // Resale rounding check: 15 * 3333 / 10000 = 4.9995 -> HalfUp = 5, Floor = 4, Ceil = 5.
        assert_eq!(
            compute_resale_unit_price(15, 3_333, ResaleRounding::HalfUp),
            5
        );
        assert_eq!(
            compute_resale_unit_price(15, 3_333, ResaleRounding::Floor),
            4
        );
        assert_eq!(
            compute_resale_unit_price(15, 3_333, ResaleRounding::Ceil),
            5
        );

        let sell = execute_sell(
            &mut vendor,
            &BTreeMap::new(),
            &mut wallet,
            &mut inv,
            ItemId(1),
            1,
        )
        .unwrap();
        assert_eq!(sell.unit_price, 5);
        assert_eq!(sell.total_price, 5);
        assert_eq!(wallet.currency, 15);
        assert_eq!(vendor.vendor_currency, 525);
        assert_eq!(vendor.stock[&ItemId(1)].quantity, 4);

        // Step 119 ticks: no restock yet.
        assert!(step_vendor_restock(&mut vendor, 119).is_empty());
        assert_eq!(vendor.stock[&ItemId(1)].quantity, 4);

        // Step 1 more tick (total 120): restocks clamped to max_stock (5).
        let restock_ev = step_vendor_restock(&mut vendor, 1);
        assert_eq!(
            restock_ev,
            vec![VendorEvent::Restocked {
                vendor_id: VendorId(1),
                item: ItemId(1),
                added: 1,
                new_quantity: 5,
            }]
        );
        assert_eq!(vendor.stock[&ItemId(1)].quantity, 5);
        assert_eq!(vendor.stock[&ItemId(1)].ticks_until_restock, 0);
    }

    #[test]
    fn perception_8hz_15_tick_cadence_escalation_occlusion_and_decay() {
        let mut factions = FactionMatrix::new();
        let guard_faction = FactionId(1);
        let bandit_faction = FactionId(2);
        let ally_faction = FactionId(3);
        factions.set_standing_symmetric(
            guard_faction,
            bandit_faction,
            AffiliationStanding::Hostile,
        );
        factions.set_standing_symmetric(guard_faction, ally_faction, AffiliationStanding::Allied);

        let config = PerceptionConfig {
            sight_range: 20.0,
            sight_half_angle_cos: 0.5,
            hearing_range: 10.0,
            sight_threat_per_step: 40.0,
            hearing_threat_scale: 30.0,
            threat_decay_per_step: 20.0,
            memory_expiry_steps: 2,
            suspicious_threshold: 25.0,
            alerted_threshold: 60.0,
            combat_threshold: 100.0,
        };
        let observer_id = StableSimId(10);
        let bandit_id = StableSimId(20);
        let ally_id = StableSimId(30);
        let mut mem = PerceptionMemory::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], guard_faction);

        // Queue visible hostile + visible ally stimuli before tick 15.
        mem.push_stimulus(PerceptionStimulus {
            target: bandit_id,
            target_faction: bandit_faction,
            position: [0.0, 0.0, 10.0],
            kind: StimulusKind::Sight { occluded: false },
        });
        mem.push_stimulus(PerceptionStimulus {
            target: ally_id,
            target_faction: ally_faction,
            position: [0.0, 0.0, 5.0],
            kind: StimulusKind::Sight { occluded: false },
        });

        // Ticks 1..=14 must NOT evaluate (strict 8 Hz = 15-tick cadence).
        for tick in 1..15 {
            assert!(
                step_perception_8hz(tick, observer_id, &config, &mut mem, &factions).is_empty()
            );
        }
        assert_eq!(mem.alertness, AlertnessTier::Unaware);

        // Tick 15 evaluates: bandit -> 40 threat (Suspicious), ally ignored.
        let ev15 = step_perception_8hz(15, observer_id, &config, &mut mem, &factions);
        assert_eq!(mem.alertness, AlertnessTier::Suspicious);
        assert_eq!(mem.primary_target, Some(bandit_id));
        assert!(!mem.targets.contains_key(&ally_id));
        assert_eq!(
            ev15,
            vec![PerceptionEvent::AlertnessChanged {
                observer: observer_id,
                previous: AlertnessTier::Unaware,
                current: AlertnessTier::Suspicious,
                primary_target: Some(bandit_id),
                tick: 15,
            }]
        );

        // Tick 30: second sight hit -> 80 threat (Alerted).
        mem.push_stimulus(PerceptionStimulus {
            target: bandit_id,
            target_faction: bandit_faction,
            position: [1.0, 0.0, 8.0],
            kind: StimulusKind::Sight { occluded: false },
        });
        step_perception_8hz(30, observer_id, &config, &mut mem, &factions);
        assert_eq!(mem.alertness, AlertnessTier::Alerted);
        assert_eq!(mem.last_known_position(bandit_id), Some([1.0, 0.0, 8.0]));

        // Tick 45: third sight hit -> 100 threat (Combat).
        mem.push_stimulus(PerceptionStimulus {
            target: bandit_id,
            target_faction: bandit_faction,
            position: [2.0, 0.0, 6.0],
            kind: StimulusKind::Sight { occluded: false },
        });
        step_perception_8hz(45, observer_id, &config, &mut mem, &factions);
        assert_eq!(mem.alertness, AlertnessTier::Combat);

        // Tick 60: occluded sight -> decays by 20 (100 -> 80, Alerted), retains last-known pos.
        mem.push_stimulus(PerceptionStimulus {
            target: bandit_id,
            target_faction: bandit_faction,
            position: [2.0, 0.0, 6.0],
            kind: StimulusKind::Sight { occluded: true },
        });
        step_perception_8hz(60, observer_id, &config, &mut mem, &factions);
        assert_eq!(mem.alertness, AlertnessTier::Alerted);
        assert_eq!(mem.last_known_position(bandit_id), Some([2.0, 0.0, 6.0]));

        // Decay down to 0 and expire memory over subsequent 8 Hz steps (75, 90, 105, 120, 135).
        let mut saw_lost = false;
        for step in 5..=10 {
            let events = step_perception_8hz(step * 15, observer_id, &config, &mut mem, &factions);
            if events.iter().any(
                |e| matches!(e, PerceptionEvent::TargetLost { target, .. } if *target == bandit_id),
            ) {
                saw_lost = true;
            }
        }
        assert!(saw_lost);
        assert_eq!(mem.alertness, AlertnessTier::Unaware);
        assert_eq!(mem.primary_target, None);
        assert!(mem.targets.is_empty());
    }

    #[test]
    fn perception_hearing_stimulus_and_fov_cone_filtering() {
        let mut factions = FactionMatrix::new();
        factions.set_standing_symmetric(FactionId(1), FactionId(2), AffiliationStanding::Hostile);
        let config = PerceptionConfig::default();
        let mut mem = PerceptionMemory::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], FactionId(1));

        // Behind observer: sight is outside cone, so ignored.
        mem.push_stimulus(PerceptionStimulus {
            target: StableSimId(5),
            target_faction: FactionId(2),
            position: [0.0, 0.0, -5.0],
            kind: StimulusKind::Sight { occluded: false },
        });
        step_perception_8hz(15, StableSimId(1), &config, &mut mem, &factions);
        assert_eq!(mem.alertness, AlertnessTier::Unaware);

        // Loud sound behind observer at 5m (range 15m): attenuation = 2/3, loudness = 1.5 -> +30 threat.
        mem.push_stimulus(PerceptionStimulus {
            target: StableSimId(5),
            target_faction: FactionId(2),
            position: [0.0, 0.0, -5.0],
            kind: StimulusKind::Sound { loudness: 1.5 },
        });
        step_perception_8hz(30, StableSimId(1), &config, &mut mem, &factions);
        assert_eq!(mem.alertness, AlertnessTier::Suspicious);
        assert_eq!(
            mem.last_known_position(StableSimId(5)),
            Some([0.0, 0.0, -5.0])
        );
    }

    #[test]
    fn faction_standing_matrix_defaults_asymmetry_and_clamping() {
        let mut matrix = FactionMatrix::new();
        let f1 = FactionId(1);
        let f2 = FactionId(2);
        let f3 = FactionId(3);

        assert_eq!(matrix.standing(f1, f1), AffiliationStanding::Allied);
        assert_eq!(matrix.standing(f1, f2), AffiliationStanding::Neutral);

        // Asymmetric hostility: f2 hates f1, f1 remains neutral toward f2.
        matrix.set_score(f2, f1, -60);
        assert_eq!(matrix.standing(f2, f1), AffiliationStanding::Hostile);
        assert_eq!(matrix.standing(f1, f2), AffiliationStanding::Neutral);

        // Clamping to [-100, 100].
        matrix.adjust_score_symmetric(f1, f3, 500);
        assert_eq!(matrix.score(f1, f3), 100);
        assert_eq!(matrix.standing(f1, f3), AffiliationStanding::Allied);
        matrix.adjust_score_symmetric(f1, f3, -500);
        assert_eq!(matrix.score(f1, f3), -100);
        assert_eq!(matrix.standing(f1, f3), AffiliationStanding::Hostile);
    }

    #[test]
    fn bit_exact_determinism_across_fresh_worlds() {
        fn run_once() -> u64 {
            let mut world = World::new();
            let quest_catalog = sample_quest_catalog();
            let item_catalog = sample_item_catalog();

            let mut factions = FactionMatrix::new();
            factions.set_standing_symmetric(
                FactionId(1),
                FactionId(2),
                AffiliationStanding::Hostile,
            );
            world.insert_resource(factions.clone());

            let mut journal = QuestJournal::new();
            journal.accept_quest(&quest_catalog, QuestId(1)).unwrap();
            journal.record_discovery(&quest_catalog, TargetId(100));
            journal.record_kill(&quest_catalog, TargetId(200), 2);
            journal.record_delivery(&quest_catalog, ItemId(1), TargetId(300), 3);

            let mut wallet = Wallet::new(100);
            let mut inv = SimInventory::new(10, 100.0);
            journal
                .claim_reward_atomic(
                    &quest_catalog,
                    QuestId(1),
                    &mut wallet,
                    &mut inv,
                    &item_catalog,
                )
                .unwrap();

            let mut vendor = VendorInventory::new(VendorId(1), 500, 5_000, ResaleRounding::HalfUp);
            vendor.add_stock_entry(VendorStockEntry {
                item: ItemId(1),
                unit_buy_price: 20,
                quantity: 5,
                max_stock: 5,
                restock_amount: 1,
                restock_interval_ticks: 60,
                ticks_until_restock: 0,
            });
            execute_buy(
                &mut vendor,
                &mut wallet,
                &mut inv,
                &item_catalog,
                ItemId(1),
                2,
            )
            .unwrap();
            step_vendor_restock(&mut vendor, 60);

            let mut mem = PerceptionMemory::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], FactionId(1));
            mem.push_stimulus(PerceptionStimulus {
                target: StableSimId(99),
                target_faction: FactionId(2),
                position: [0.0, 0.0, 10.0],
                kind: StimulusKind::Sight { occluded: false },
            });
            let cfg = PerceptionConfig::default();
            step_perception_8hz(15, StableSimId(1), &cfg, &mut mem, &factions);

            world.spawn((StableSimId(1), wallet, journal, DialogueSession::new(), mem));
            world.spawn((StableSimId(2), vendor));

            compute_social_economy_digest(&mut world)
        }

        let d1 = run_once();
        let d2 = run_once();
        assert_eq!(d1, d2);
        assert_ne!(d1, 0);
    }
}
