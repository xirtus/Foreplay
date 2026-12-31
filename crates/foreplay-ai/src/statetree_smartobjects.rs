//! Clean-room UE 5.9 `StateTree`, `SmartObjects`, and `ZoneGraph` AI architecture.
//!
//! Upgrades Unreal Engine 5.9's modern AI stack (`StateTree`, `SmartObjects`, `ZoneGraph`,
//! `MassAI`, `MassCrowd`) into deterministic, rollback-ready Rust / Bevy `0.20` ECS primitives:
//! - [`StateTreeAsset`] & [`StateTreeInstance`]: Hierarchical HFSM + BT + Utility hybrid with
//!   transactional selection, event/tick/completion/failure triggers, delayed transitions, and
//!   exact shared-ancestor path diffing (`exited_states` bottom-up, `entered_states` top-down).
//! - [`SmartObjectRegistry`]: World affordance registry (`SmartObjectDef`, `SmartObjectSlot`,
//!   `SlotClaimHandle`) with typed slots, local entry transforms, tag merging/filtering,
//!   single-call atomic `find_and_claim_slot`, monotonic claim generations, tick-based
//!   reservation expiry, interruption release, and `use_slot` completion.
//! - [`ZoneGraphTopology`]: Multi-lane 3D road & pedestrian network (`ZoneLane`, `ZoneLaneLink`,
//!   `LaneLinkKind`) supporting directed passing-lane queries (`find_adjacent_passing_lane`),
//!   lane closure gating, and consistent admissible A\* routing (`route_lanes`) including
//!   mid-route lane changes.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};

use bevy_ecs::prelude::{Component, Resource};
use bevy_math::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::blackboard::{Blackboard, EntityId};
use crate::finite_math::{
    fnv1a_init, mix_bool, mix_f32, mix_quat, mix_str, mix_u8, mix_u32, mix_u64, mix_usize,
    mix_vec3, safe_clamp_f32, sanitize_f32, sanitize_quat, sanitize_unit_vec3, sanitize_vec3,
};
use crate::htn::{WorldCondition, WorldEffect};
use crate::serde_math;
use crate::utility::Consideration;

mod quat_serde {
    use bevy_math::Quat;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use crate::finite_math::sanitize_quat;

    pub(crate) fn serialize<S: Serializer>(q: &Quat, serializer: S) -> Result<S::Ok, S::Error> {
        [q.x, q.y, q.z, q.w].serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Quat, D::Error> {
        let [x, y, z, w] = <[f32; 4]>::deserialize(deserializer)?;
        Ok(sanitize_quat(Quat::from_xyzw(x, y, z, w)))
    }
}

mod vec3_vec_serde {
    use bevy_math::Vec3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(crate) fn serialize<S: Serializer>(v: &[Vec3], serializer: S) -> Result<S::Ok, S::Error> {
        let triples: Vec<[f32; 3]> = v.iter().map(|p| [p.x, p.y, p.z]).collect();
        triples.serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Vec3>, D::Error> {
        let triples = Vec::<[f32; 3]>::deserialize(deserializer)?;
        Ok(triples
            .into_iter()
            .map(|[x, y, z]| Vec3::new(x, y, z))
            .collect())
    }
}

// ============================================================================
// 1. StateTree (HFSM + BT + Utility Hybrid)
// ============================================================================

/// Index-based handle identifying a [`StateNode`] inside a [`StateTreeAsset`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct StateNodeId(pub usize);

impl From<usize> for StateNodeId {
    fn from(value: usize) -> Self {
        Self(value)
    }
}

/// Child-selection strategy when entering a composite [`StateNode`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SelectionBehavior {
    /// Selects the first enabled child in declaration order whose prerequisites pass.
    #[default]
    FirstValid,
    /// Scores enabled valid children via utility considerations and picks the highest.
    HighestUtility,
}

/// Event/condition trigger that fires a [`StateTransition`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StateTransitionTrigger {
    /// Fires when the owning state completes (`Succeeded` or `Failed`).
    OnStateCompleted,
    /// Fires specifically when the owning state completes with `Failed`.
    OnStateFailed,
    /// Fires when a matching event tag is present in the instance event queue.
    OnEvent(String),
    /// Evaluated every simulation tick while the owning state is active.
    OnTickCondition,
}

/// Priority ordering when multiple transitions fire in the same tick.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum TransitionPriority {
    Low = 1,
    #[default]
    Normal = 2,
    Medium = 3,
    High = 4,
    Critical = 5,
}

/// Destination of a [`StateTransition`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StateTarget {
    /// Transition to a specific state node (validating ancestor prerequisites).
    State(StateNodeId),
    /// Complete the entire StateTree execution with [`StateRunStatus::Succeeded`].
    TreeSucceeded,
    /// Complete the entire StateTree execution with [`StateRunStatus::Failed`].
    TreeFailed,
    /// Re-run selection starting from the asset's root state.
    RestartRoot,
}

/// Runtime status of a [`StateTreeInstance`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StateRunStatus {
    #[default]
    Running,
    Succeeded,
    Failed,
    Stopped,
}

/// Declarative transition edge attached to a [`StateNode`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StateTransition {
    pub trigger: StateTransitionTrigger,
    pub conditions: Vec<WorldCondition>,
    pub target: StateTarget,
    pub priority: TransitionPriority,
    /// Optional delay in simulation ticks after trigger+conditions first match.
    pub delay_ticks: u32,
    /// Consumes the matching queued event when this transition is selected.
    pub consume_event: bool,
    /// Forces re-entry of `target` even if it is already an active ancestor.
    pub reselect_target_as_new: bool,
    pub enabled: bool,
}

impl StateTransition {
    /// Creates an enabled transition targeting `target_state` at `Normal` priority.
    pub fn to_state(trigger: StateTransitionTrigger, target_state: StateNodeId) -> Self {
        Self {
            trigger,
            conditions: Vec::new(),
            target: StateTarget::State(target_state),
            priority: TransitionPriority::Normal,
            delay_ticks: 0,
            consume_event: true,
            reselect_target_as_new: false,
            enabled: true,
        }
    }

    /// Creates an enabled transition completing the tree (`TreeSucceeded` or `TreeFailed`).
    pub fn to_outcome(trigger: StateTransitionTrigger, succeeded: bool) -> Self {
        Self {
            trigger,
            conditions: Vec::new(),
            target: if succeeded {
                StateTarget::TreeSucceeded
            } else {
                StateTarget::TreeFailed
            },
            priority: TransitionPriority::Normal,
            delay_ticks: 0,
            consume_event: true,
            reselect_target_as_new: false,
            enabled: true,
        }
    }

    /// Attaches a blackboard condition to this transition.
    pub fn with_condition(mut self, condition: WorldCondition) -> Self {
        self.conditions.push(condition);
        self
    }

    /// Sets transition priority.
    pub fn with_priority(mut self, priority: TransitionPriority) -> Self {
        self.priority = priority;
        self
    }

    /// Sets optional delay ticks before firing.
    pub fn with_delay_ticks(mut self, delay_ticks: u32) -> Self {
        self.delay_ticks = delay_ticks;
        self
    }

    /// Controls whether the target state should be exited/re-entered if already active.
    pub fn with_reselect_target_as_new(mut self, reselect: bool) -> Self {
        self.reselect_target_as_new = reselect;
        self
    }
}

/// Single node inside a [`StateTreeAsset`] hierarchy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StateNode {
    pub id: StateNodeId,
    pub name: String,
    pub parent: Option<StateNodeId>,
    pub children: Vec<StateNodeId>,
    pub selection_behavior: SelectionBehavior,
    pub enter_conditions: Vec<WorldCondition>,
    pub considerations: Vec<Consideration>,
    pub utility_weight: f64,
    pub transitions: Vec<StateTransition>,
    pub on_enter_effects: Vec<WorldEffect>,
    pub on_exit_effects: Vec<WorldEffect>,
    /// Optional automatic success completion after running `N` ticks.
    pub auto_complete_ticks: Option<u32>,
    pub enabled: bool,
}

impl StateNode {
    /// Creates a new enabled state node.
    pub fn new(id: StateNodeId, name: impl Into<String>, parent: Option<StateNodeId>) -> Self {
        Self {
            id,
            name: name.into(),
            parent,
            children: Vec::new(),
            selection_behavior: SelectionBehavior::FirstValid,
            enter_conditions: Vec::new(),
            considerations: Vec::new(),
            utility_weight: 1.0,
            transitions: Vec::new(),
            on_enter_effects: Vec::new(),
            on_exit_effects: Vec::new(),
            auto_complete_ticks: None,
            enabled: true,
        }
    }

    pub fn enter_conditions_met(&self, blackboard: &Blackboard) -> bool {
        self.enabled && self.enter_conditions.iter().all(|c| c.evaluate(blackboard))
    }

    /// Evaluates the utility score for [`SelectionBehavior::HighestUtility`].
    pub fn evaluate_utility(&self, blackboard: &Blackboard) -> f64 {
        let base = if self.utility_weight.is_finite() {
            self.utility_weight.max(0.0)
        } else {
            0.0
        };
        if self.considerations.is_empty() {
            return base;
        }
        let mut product = 1.0;
        for c in &self.considerations {
            let v = c.evaluate(blackboard).clamp(0.0, 1.0);
            if v <= 0.0 {
                return 0.0;
            }
            product *= v;
        }
        let count = self.considerations.len() as f64;
        let mod_factor = 1.0 - (1.0 / count);
        let makeup = (1.0 - product) * mod_factor;
        let compensated = product + makeup * product;
        (base * compensated).max(0.0)
    }
}

/// Errors produced when building, validating, or stepping a StateTree.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum StateTreeError {
    #[error("state node {0:?} does not exist in StateTreeAsset")]
    UnknownState(StateNodeId),
    #[error("state tree cycle or invalid parent chain detected at {0:?}")]
    InvalidHierarchy(StateNodeId),
    #[error("failed to select any valid initial state from root {0:?}")]
    NoValidEntryState(StateNodeId),
}

/// Immutable compiled-style StateTree asset shared across any number of NPCs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StateTreeAsset {
    pub name: String,
    pub root: StateNodeId,
    pub nodes: Vec<StateNode>,
}

impl StateTreeAsset {
    /// Creates a new [`StateTreeAsset`] with a root node at index `0`.
    pub fn new(name: impl Into<String>, root_name: impl Into<String>) -> Self {
        let root_id = StateNodeId(0);
        let root_node = StateNode::new(root_id, root_name, None);
        Self {
            name: name.into(),
            root: root_id,
            nodes: vec![root_node],
        }
    }

    /// Appends a child node under `parent` and returns its [`StateNodeId`].
    pub fn add_child(
        &mut self,
        parent: StateNodeId,
        name: impl Into<String>,
    ) -> Result<StateNodeId, StateTreeError> {
        if parent.0 >= self.nodes.len() {
            return Err(StateTreeError::UnknownState(parent));
        }
        let id = StateNodeId(self.nodes.len());
        let node = StateNode::new(id, name, Some(parent));
        self.nodes.push(node);
        self.nodes[parent.0].children.push(id);
        Ok(id)
    }

    /// Returns a reference to node `id`.
    pub fn node(&self, id: StateNodeId) -> Option<&StateNode> {
        self.nodes.get(id.0)
    }

    /// Returns a mutable reference to node `id`.
    pub fn node_mut(&mut self, id: StateNodeId) -> Option<&mut StateNode> {
        self.nodes.get_mut(id.0)
    }

    /// Finds the first state node matching `name`.
    pub fn find_by_name(&self, name: &str) -> Option<StateNodeId> {
        self.nodes.iter().find(|n| n.name == name).map(|n| n.id)
    }

    /// Validates parent/child links and cycle-freedom.
    pub fn validate(&self) -> Result<(), StateTreeError> {
        if self.root.0 >= self.nodes.len() {
            return Err(StateTreeError::UnknownState(self.root));
        }
        for (idx, node) in self.nodes.iter().enumerate() {
            if node.id.0 != idx {
                return Err(StateTreeError::InvalidHierarchy(node.id));
            }
            if let Some(parent) = node.parent
                && (parent.0 >= self.nodes.len() || parent == node.id)
            {
                return Err(StateTreeError::InvalidHierarchy(node.id));
            }
            for &child in &node.children {
                let child_node = self
                    .nodes
                    .get(child.0)
                    .ok_or(StateTreeError::UnknownState(child))?;
                if child_node.parent != Some(node.id) {
                    return Err(StateTreeError::InvalidHierarchy(child));
                }
            }
            // Cycle guard along parent chain
            let mut cursor = node.parent;
            let mut steps = 0usize;
            while let Some(p) = cursor {
                steps += 1;
                if steps > self.nodes.len() {
                    return Err(StateTreeError::InvalidHierarchy(node.id));
                }
                cursor = self
                    .nodes
                    .get(p.0)
                    .ok_or(StateTreeError::UnknownState(p))?
                    .parent;
            }
        }
        Ok(())
    }

    /// Selects a complete path from `root` passing through `target` down to a leaf.
    fn select_path_through(
        &self,
        target: StateNodeId,
        blackboard: &Blackboard,
    ) -> Option<Vec<StateNodeId>> {
        let mut prefix = Vec::new();
        let mut cursor = Some(target);
        let mut guard = 0usize;
        while let Some(id) = cursor {
            guard += 1;
            if guard > self.nodes.len() {
                return None;
            }
            let node = self.node(id)?;
            if !node.enter_conditions_met(blackboard) {
                return None;
            }
            prefix.push(id);
            if id == self.root {
                break;
            }
            cursor = node.parent;
        }
        if prefix.last().copied() != Some(self.root) {
            return None;
        }
        prefix.reverse();

        let mut full_path = prefix;
        self.descend_selection(target, blackboard, &mut full_path)?;
        Some(full_path)
    }

    fn descend_selection(
        &self,
        current: StateNodeId,
        blackboard: &Blackboard,
        out_path: &mut Vec<StateNodeId>,
    ) -> Option<()> {
        let node = self.node(current)?;
        if node.children.is_empty() {
            return Some(());
        }

        match node.selection_behavior {
            SelectionBehavior::FirstValid => {
                for &child_id in &node.children {
                    let child = self.node(child_id)?;
                    if !child.enter_conditions_met(blackboard) {
                        continue;
                    }
                    let saved_len = out_path.len();
                    out_path.push(child_id);
                    if self
                        .descend_selection(child_id, blackboard, out_path)
                        .is_some()
                    {
                        return Some(());
                    }
                    out_path.truncate(saved_len);
                }
                None
            }
            SelectionBehavior::HighestUtility => {
                let mut candidates: Vec<(usize, StateNodeId, f64)> = node
                    .children
                    .iter()
                    .enumerate()
                    .filter_map(|(order, &child_id)| {
                        let child = self.node(child_id)?;
                        if !child.enter_conditions_met(blackboard) {
                            return None;
                        }
                        let score = child.evaluate_utility(blackboard);
                        Some((order, child_id, score))
                    })
                    .collect();

                candidates.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

                for (_, child_id, _) in candidates {
                    let saved_len = out_path.len();
                    out_path.push(child_id);
                    if self
                        .descend_selection(child_id, blackboard, out_path)
                        .is_some()
                    {
                        return Some(());
                    }
                    out_path.truncate(saved_len);
                }
                None
            }
        }
    }
}

/// Queued event delivered to a [`StateTreeInstance`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateTreeEvent {
    pub tag: String,
    pub origin: Option<String>,
}

/// Armed delayed transition waiting for `remaining_ticks == 0`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingDelayedTransition {
    pub source_state: StateNodeId,
    pub transition_index: usize,
    pub remaining_ticks: u32,
    pub event_tag: Option<String>,
}

/// Summary returned by [`StateTreeInstance::start`], [`StateTreeInstance::step_tick`], and [`StateTreeInstance::stop`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StateTreeStepOutput {
    /// States exited during this step in strict bottom-up (leaf-to-ancestor) order.
    pub exited_states: Vec<StateNodeId>,
    /// States entered during this step in strict top-down (ancestor-to-leaf) order.
    pub entered_states: Vec<StateNodeId>,
    /// Shared active ancestors that remained running with zero exit/re-entry churn.
    pub sustained_states: Vec<StateNodeId>,
    /// Full active root-to-leaf path after this step.
    pub active_path: Vec<StateNodeId>,
    pub run_status: StateRunStatus,
    pub triggered_transition: Option<StateTransitionTrigger>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TransitionCandidate {
    priority: TransitionPriority,
    depth: usize,
    trans_idx: usize,
    matched_event_idx: Option<usize>,
}

impl TransitionCandidate {
    fn cmp_order(a: &Self, b: &Self) -> Ordering {
        b.priority
            .cmp(&a.priority)
            .then_with(|| b.depth.cmp(&a.depth))
            .then_with(|| a.trans_idx.cmp(&b.trans_idx))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CompletionCandidate {
    priority: TransitionPriority,
    specificity: u8,
    trans_idx: usize,
}

impl CompletionCandidate {
    fn cmp_order(a: &Self, b: &Self) -> Ordering {
        b.priority
            .cmp(&a.priority)
            .then_with(|| b.specificity.cmp(&a.specificity))
            .then_with(|| a.trans_idx.cmp(&b.trans_idx))
    }
}

fn fnv1a_str(s: &str) -> u64 {
    mix_str(fnv1a_init(), s)
}

#[derive(Debug, Default)]
struct StateTreeTransitionScratch {
    candidates: Vec<TransitionCandidate>,
    completion_candidates: Vec<CompletionCandidate>,
    /// Epoch-stamped open-addressed table mapping event tag hashes to their first `pending_events` index.
    event_table_slots: Vec<usize>,
    event_table_epochs: Vec<u32>,
    event_table_hashes: Vec<u64>,
    event_epoch: u32,
}

impl Clone for StateTreeTransitionScratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl StateTreeTransitionScratch {
    fn next_event_epoch(&mut self) -> u32 {
        self.event_epoch = self.event_epoch.wrapping_add(1);
        if self.event_epoch == 0 {
            self.event_table_epochs.fill(0);
            self.event_epoch = 1;
        }
        self.event_epoch
    }

    fn rebuild_event_lookup(&mut self, pending_events: &VecDeque<StateTreeEvent>) {
        if pending_events.is_empty() {
            return;
        }
        let needed = pending_events
            .len()
            .saturating_mul(2)
            .next_power_of_two()
            .max(16);
        if self.event_table_slots.len() < needed {
            self.event_table_slots.resize(needed, 0);
            self.event_table_epochs.resize(needed, 0);
            self.event_table_hashes.resize(needed, 0);
        }
        let epoch = self.next_event_epoch();
        let mask = self.event_table_slots.len() - 1;
        for (ev_idx, ev) in pending_events.iter().enumerate() {
            let hash = fnv1a_str(&ev.tag);
            let mut slot = (hash as usize) & mask;
            loop {
                if self.event_table_epochs[slot] != epoch {
                    self.event_table_epochs[slot] = epoch;
                    self.event_table_slots[slot] = ev_idx;
                    self.event_table_hashes[slot] = hash;
                    break;
                }
                let existing_idx = self.event_table_slots[slot];
                if self.event_table_hashes[slot] == hash
                    && pending_events
                        .get(existing_idx)
                        .is_some_and(|e| e.tag == ev.tag)
                {
                    // Preserve the earliest matching event index to match `Iterator::position`.
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
    }

    fn find_event_index(
        &self,
        pending_events: &VecDeque<StateTreeEvent>,
        tag: &str,
    ) -> Option<usize> {
        if pending_events.is_empty() || self.event_table_slots.is_empty() {
            return None;
        }
        let hash = fnv1a_str(tag);
        let mask = self.event_table_slots.len() - 1;
        let epoch = self.event_epoch;
        let mut slot = (hash as usize) & mask;
        loop {
            if self.event_table_epochs[slot] != epoch {
                return None;
            }
            let ev_idx = self.event_table_slots[slot];
            if self.event_table_hashes[slot] == hash
                && pending_events.get(ev_idx).is_some_and(|e| e.tag == tag)
            {
                return Some(ev_idx);
            }
            slot = (slot + 1) & mask;
        }
    }
}

/// Per-entity Bevy `0.20` ECS runtime instance for executing a [`StateTreeAsset`].
#[derive(Component, Clone, Debug, Serialize, Deserialize)]
pub struct StateTreeInstance {
    pub active_path: Vec<StateNodeId>,
    pub state_ticks: BTreeMap<StateNodeId, u32>,
    pub pending_events: VecDeque<StateTreeEvent>,
    pub delayed_transition: Option<PendingDelayedTransition>,
    pub pending_completion: Option<(StateNodeId, StateRunStatus)>,
    pub run_status: StateRunStatus,
    pub total_ticks: u64,
    #[serde(skip)]
    scratch: StateTreeTransitionScratch,
}

impl PartialEq for StateTreeInstance {
    fn eq(&self, other: &Self) -> bool {
        self.active_path == other.active_path
            && self.state_ticks == other.state_ticks
            && self.pending_events == other.pending_events
            && self.delayed_transition == other.delayed_transition
            && self.pending_completion == other.pending_completion
            && self.run_status == other.run_status
            && self.total_ticks == other.total_ticks
    }
}

impl Default for StateTreeInstance {
    fn default() -> Self {
        Self::new()
    }
}

impl StateTreeInstance {
    pub fn new() -> Self {
        Self {
            active_path: Vec::new(),
            state_ticks: BTreeMap::new(),
            pending_events: VecDeque::new(),
            delayed_transition: None,
            pending_completion: None,
            run_status: StateRunStatus::Running,
            total_ticks: 0,
            scratch: StateTreeTransitionScratch::default(),
        }
    }

    /// Queues an event tag to be evaluated during the next [`Self::step_tick`].
    pub fn send_event(&mut self, tag: impl Into<String>) {
        self.pending_events.push_back(StateTreeEvent {
            tag: tag.into(),
            origin: None,
        });
    }

    /// Queues an event tag with an optional origin label.
    pub fn send_event_with_origin(&mut self, tag: impl Into<String>, origin: impl Into<String>) {
        self.pending_events.push_back(StateTreeEvent {
            tag: tag.into(),
            origin: Some(origin.into()),
        });
    }

    /// Signals completion (`Succeeded` or `Failed`) for the currently active leaf state.
    pub fn complete_active_state(&mut self, status: StateRunStatus) {
        if let Some(&leaf) = self.active_path.last() {
            self.complete_state(leaf, status);
        }
    }

    /// Signals completion (`Succeeded` or `Failed`) for a specific active state.
    pub fn complete_state(&mut self, state_id: StateNodeId, status: StateRunStatus) {
        if matches!(status, StateRunStatus::Succeeded | StateRunStatus::Failed)
            && self.active_path.contains(&state_id)
        {
            self.pending_completion = Some((state_id, status));
        }
    }

    /// Returns the currently active leaf [`StateNodeId`], if any.
    pub fn active_leaf(&self) -> Option<StateNodeId> {
        self.active_path.last().copied()
    }

    /// Returns `true` if `state_id` is anywhere along the active root-to-leaf path.
    pub fn is_state_active(&self, state_id: StateNodeId) -> bool {
        self.active_path.contains(&state_id)
    }

    /// Returns how many ticks `state_id` has remained continuously active (without re-entry).
    pub fn state_elapsed_ticks(&self, state_id: StateNodeId) -> Option<u32> {
        self.state_ticks.get(&state_id).copied()
    }

    /// Starts (or restarts) the StateTree from `asset.root`, returning top-down entered states.
    pub fn start(
        &mut self,
        asset: &StateTreeAsset,
        blackboard: &mut Blackboard,
    ) -> Result<StateTreeStepOutput, StateTreeError> {
        asset.validate()?;
        let exited = self.exit_range_bottom_up(0, asset, blackboard);
        self.pending_completion = None;
        self.delayed_transition = None;
        self.run_status = StateRunStatus::Running;

        let new_path = asset
            .select_path_through(asset.root, blackboard)
            .ok_or(StateTreeError::NoValidEntryState(asset.root))?;

        let entered = self.enter_range_top_down(&new_path, 0, asset, blackboard);
        self.active_path.clone_from(&new_path);

        Ok(StateTreeStepOutput {
            exited_states: exited,
            entered_states: entered,
            sustained_states: Vec::new(),
            active_path: new_path,
            run_status: self.run_status,
            triggered_transition: None,
        })
    }

    /// Stops all active states bottom-up and transitions to [`StateRunStatus::Stopped`].
    pub fn stop(
        &mut self,
        asset: &StateTreeAsset,
        blackboard: &mut Blackboard,
    ) -> StateTreeStepOutput {
        let exited = self.exit_range_bottom_up(0, asset, blackboard);
        self.active_path.clear();
        self.pending_completion = None;
        self.delayed_transition = None;
        self.pending_events.clear();
        self.run_status = StateRunStatus::Stopped;
        StateTreeStepOutput {
            exited_states: exited,
            entered_states: Vec::new(),
            sustained_states: Vec::new(),
            active_path: Vec::new(),
            run_status: StateRunStatus::Stopped,
            triggered_transition: None,
        }
    }

    /// Advances the StateTree by one deterministic fixed simulation tick.
    pub fn step_tick(
        &mut self,
        asset: &StateTreeAsset,
        blackboard: &mut Blackboard,
    ) -> Result<StateTreeStepOutput, StateTreeError> {
        if matches!(
            self.run_status,
            StateRunStatus::Succeeded | StateRunStatus::Failed | StateRunStatus::Stopped
        ) {
            self.pending_events.clear();
            return Ok(StateTreeStepOutput {
                active_path: self.active_path.clone(),
                run_status: self.run_status,
                ..Default::default()
            });
        }

        if self.active_path.is_empty() {
            return self.start(asset, blackboard);
        }

        self.total_ticks = self.total_ticks.saturating_add(1);
        for &state_id in &self.active_path {
            let entry = self.state_ticks.entry(state_id).or_insert(0);
            *entry = entry.saturating_add(1);
        }

        // Check automatic timed completion from leaf up to root if no manual completion was set.
        if self.pending_completion.is_none() {
            for &state_id in self.active_path.iter().rev() {
                if let Some(node) = asset.node(state_id)
                    && let Some(limit) = node.auto_complete_ticks
                    && self.state_ticks.get(&state_id).copied().unwrap_or(0) >= limit
                {
                    self.pending_completion = Some((state_id, StateRunStatus::Succeeded));
                    break;
                }
            }
        }

        // Advance any armed delayed transition; clear if its source state is no longer active.
        if let Some(delayed) = &mut self.delayed_transition {
            if !self.active_path.contains(&delayed.source_state) {
                self.delayed_transition = None;
            } else {
                delayed.remaining_ticks = delayed.remaining_ticks.saturating_sub(1);
            }
        }

        let mut output = self.evaluate_and_apply_transitions(asset, blackboard);
        self.pending_events.clear();
        if output.active_path.is_empty() && !self.active_path.is_empty() {
            output.active_path = self.active_path.clone();
        }
        output.run_status = self.run_status;
        Ok(output)
    }

    fn evaluate_and_apply_transitions(
        &mut self,
        asset: &StateTreeAsset,
        blackboard: &mut Blackboard,
    ) -> StateTreeStepOutput {
        // 1. Check expired delayed transition first without cloning while armed.
        if self
            .delayed_transition
            .as_ref()
            .is_some_and(|d| d.remaining_ticks == 0)
            && let Some(delayed) = self.delayed_transition.take()
            && let Some(depth) = self
                .active_path
                .iter()
                .position(|&s| s == delayed.source_state)
            && let Some(node) = asset.node(delayed.source_state)
            && let Some(trans) = node.transitions.get(delayed.transition_index)
            && trans.enabled
            && trans.conditions.iter().all(|c| c.evaluate(blackboard))
            && let Some(result) = self.commit_transition(
                asset,
                blackboard,
                depth,
                trans,
                false,
                delayed.event_tag.as_deref(),
            )
        {
            return result;
        }

        // 2. Collect non-completion transition candidates (OnEvent / OnTickCondition) into
        //    reusable scratch, tracking the best winner in one pass and sorting only on fallback.
        let mut candidates = std::mem::take(&mut self.scratch.candidates);
        candidates.clear();
        let mut best_pos: Option<usize> = None;
        let mut event_lookup_built = false;

        for (depth, &state_id) in self.active_path.iter().enumerate() {
            let Some(node) = asset.node(state_id) else {
                continue;
            };
            for (trans_idx, trans) in node.transitions.iter().enumerate() {
                if !trans.enabled {
                    continue;
                }
                let matched_event_idx = match &trans.trigger {
                    StateTransitionTrigger::OnTickCondition => {
                        if !trans.conditions.iter().all(|c| c.evaluate(blackboard)) {
                            continue;
                        }
                        None
                    }
                    StateTransitionTrigger::OnEvent(tag) => {
                        if self.pending_events.is_empty() {
                            continue;
                        }
                        if !event_lookup_built {
                            self.scratch.rebuild_event_lookup(&self.pending_events);
                            event_lookup_built = true;
                        }
                        let Some(ev_idx) = self.scratch.find_event_index(&self.pending_events, tag)
                        else {
                            continue;
                        };
                        if !trans.conditions.iter().all(|c| c.evaluate(blackboard)) {
                            continue;
                        }
                        Some(ev_idx)
                    }
                    StateTransitionTrigger::OnStateCompleted
                    | StateTransitionTrigger::OnStateFailed => continue,
                };
                let cand = TransitionCandidate {
                    priority: trans.priority,
                    depth,
                    trans_idx,
                    matched_event_idx,
                };
                let pos = candidates.len();
                if best_pos.is_none_or(|b| {
                    TransitionCandidate::cmp_order(&cand, &candidates[b]) == Ordering::Less
                }) {
                    best_pos = Some(pos);
                }
                candidates.push(cand);
            }
        }

        let applied = if let Some(best_i) = best_pos {
            let best = candidates[best_i];
            if let Some(out) = self.try_apply_candidate(asset, blackboard, best) {
                Some(out)
            } else if candidates.len() > 1 {
                candidates.swap_remove(best_i);
                candidates.sort_by(TransitionCandidate::cmp_order);
                let mut found = None;
                for &cand in &candidates {
                    if let Some(out) = self.try_apply_candidate(asset, blackboard, cand) {
                        found = Some(out);
                        break;
                    }
                }
                found
            } else {
                None
            }
        } else {
            None
        };
        self.scratch.candidates = candidates;
        if let Some(out) = applied {
            return out;
        }

        // 3. Evaluate completion transitions from completed state up toward root.
        if let Some((completed_state, status)) = self.pending_completion.take()
            && let Some(start_depth) = self.active_path.iter().position(|&s| s == completed_state)
        {
            let mut comp_candidates = std::mem::take(&mut self.scratch.completion_candidates);
            let mut comp_out = None;

            for depth in (0..=start_depth).rev() {
                let state_id = self.active_path[depth];
                let Some(node) = asset.node(state_id) else {
                    continue;
                };
                comp_candidates.clear();
                let mut best_comp: Option<usize> = None;
                for (idx, trans) in node.transitions.iter().enumerate() {
                    if !trans.enabled {
                        continue;
                    }
                    let specificity = match (&trans.trigger, status) {
                        (StateTransitionTrigger::OnStateFailed, StateRunStatus::Failed) => 2u8,
                        (
                            StateTransitionTrigger::OnStateCompleted,
                            StateRunStatus::Succeeded | StateRunStatus::Failed,
                        ) => 1u8,
                        _ => continue,
                    };
                    if trans.conditions.iter().all(|c| c.evaluate(blackboard)) {
                        let cand = CompletionCandidate {
                            priority: trans.priority,
                            specificity,
                            trans_idx: idx,
                        };
                        let pos = comp_candidates.len();
                        if best_comp.is_none_or(|b| {
                            CompletionCandidate::cmp_order(&cand, &comp_candidates[b])
                                == Ordering::Less
                        }) {
                            best_comp = Some(pos);
                        }
                        comp_candidates.push(cand);
                    }
                }

                if let Some(best_i) = best_comp {
                    let best = comp_candidates[best_i];
                    let trans = &node.transitions[best.trans_idx];
                    if let Some(result) =
                        self.commit_transition(asset, blackboard, depth, trans, true, None)
                    {
                        comp_out = Some(result);
                        break;
                    }
                    if comp_candidates.len() > 1 {
                        comp_candidates.swap_remove(best_i);
                        comp_candidates.sort_by(CompletionCandidate::cmp_order);
                        for &cand in &comp_candidates {
                            let trans = &node.transitions[cand.trans_idx];
                            if let Some(result) =
                                self.commit_transition(asset, blackboard, depth, trans, true, None)
                            {
                                comp_out = Some(result);
                                break;
                            }
                        }
                        if comp_out.is_some() {
                            break;
                        }
                    }
                }
            }
            self.scratch.completion_candidates = comp_candidates;
            if let Some(result) = comp_out {
                return result;
            }

            // Unhandled completion propagates terminal status and cleans active states bottom-up.
            let exited = self.exit_range_bottom_up(0, asset, blackboard);
            self.active_path.clear();
            self.delayed_transition = None;
            self.run_status = status;
            return StateTreeStepOutput {
                exited_states: exited,
                entered_states: Vec::new(),
                sustained_states: Vec::new(),
                active_path: Vec::new(),
                run_status: status,
                triggered_transition: None,
            };
        }

        StateTreeStepOutput {
            sustained_states: self.active_path.clone(),
            active_path: Vec::new(),
            run_status: self.run_status,
            ..Default::default()
        }
    }

    fn try_apply_candidate(
        &mut self,
        asset: &StateTreeAsset,
        blackboard: &mut Blackboard,
        cand: TransitionCandidate,
    ) -> Option<StateTreeStepOutput> {
        let source_state = self.active_path[cand.depth];
        let trans = &asset.nodes[source_state.0].transitions[cand.trans_idx];
        if trans.delay_ticks > 0 {
            let already_armed = self.delayed_transition.as_ref().is_some_and(|d| {
                d.source_state == source_state && d.transition_index == cand.trans_idx
            });
            if !already_armed {
                let event_tag = cand
                    .matched_event_idx
                    .and_then(|i| self.pending_events.get(i))
                    .map(|e| e.tag.clone());
                self.delayed_transition = Some(PendingDelayedTransition {
                    source_state,
                    transition_index: cand.trans_idx,
                    remaining_ticks: trans.delay_ticks,
                    event_tag,
                });
            }
            return Some(StateTreeStepOutput {
                sustained_states: self.active_path.clone(),
                active_path: Vec::new(),
                run_status: self.run_status,
                ..Default::default()
            });
        }

        if let Some(result) =
            self.commit_transition(asset, blackboard, cand.depth, trans, false, None)
        {
            if trans.consume_event
                && let Some(ev_idx) = cand.matched_event_idx
            {
                self.pending_events.remove(ev_idx);
            }
            return Some(result);
        }
        None
    }

    fn commit_transition(
        &mut self,
        asset: &StateTreeAsset,
        blackboard: &mut Blackboard,
        source_depth: usize,
        trans: &StateTransition,
        is_completion: bool,
        _event_tag: Option<&str>,
    ) -> Option<StateTreeStepOutput> {
        match trans.target {
            StateTarget::TreeSucceeded | StateTarget::TreeFailed => {
                let outcome = if matches!(trans.target, StateTarget::TreeSucceeded) {
                    StateRunStatus::Succeeded
                } else {
                    StateRunStatus::Failed
                };
                let exited = self.exit_range_bottom_up(0, asset, blackboard);
                self.active_path.clear();
                self.delayed_transition = None;
                self.pending_completion = None;
                self.run_status = outcome;
                Some(StateTreeStepOutput {
                    exited_states: exited,
                    entered_states: Vec::new(),
                    sustained_states: Vec::new(),
                    active_path: Vec::new(),
                    run_status: outcome,
                    triggered_transition: Some(trans.trigger.clone()),
                })
            }
            StateTarget::RestartRoot | StateTarget::State(_) => {
                let target_id = match trans.target {
                    StateTarget::State(id) => id,
                    StateTarget::RestartRoot => asset.root,
                    StateTarget::TreeSucceeded | StateTarget::TreeFailed => unreachable!(),
                };
                let new_path = asset.select_path_through(target_id, blackboard)?;

                // Longest common prefix of shared ancestors.
                let mut lcp = 0usize;
                while lcp < self.active_path.len()
                    && lcp < new_path.len()
                    && self.active_path[lcp] == new_path[lcp]
                {
                    lcp += 1;
                }

                //UE5.9 CompletedTransitionStatesCreateNewStates: if a completed state (or target)
                // lies in the common prefix, force re-entry at that depth without churning parents above it.
                if is_completion {
                    lcp = lcp.min(source_depth);
                }
                if trans.reselect_target_as_new
                    && let Some(target_depth) = new_path.iter().position(|&s| s == target_id)
                {
                    lcp = lcp.min(target_depth);
                }

                let exited_states = self.exit_range_bottom_up(lcp, asset, blackboard);
                let sustained_states = new_path[..lcp].to_vec();
                let entered_states = self.enter_range_top_down(&new_path, lcp, asset, blackboard);

                self.active_path.clone_from(&new_path);
                self.pending_completion = None;
                if let Some(delayed) = &self.delayed_transition
                    && !self.active_path.contains(&delayed.source_state)
                {
                    self.delayed_transition = None;
                }

                Some(StateTreeStepOutput {
                    exited_states,
                    entered_states,
                    sustained_states,
                    active_path: new_path,
                    run_status: self.run_status,
                    triggered_transition: Some(trans.trigger.clone()),
                })
            }
        }
    }

    fn exit_range_bottom_up(
        &mut self,
        keep_prefix_len: usize,
        asset: &StateTreeAsset,
        blackboard: &mut Blackboard,
    ) -> Vec<StateNodeId> {
        let mut exited = Vec::new();
        for &state_id in self.active_path[keep_prefix_len..].iter().rev() {
            if let Some(node) = asset.node(state_id) {
                for effect in &node.on_exit_effects {
                    effect.apply(blackboard);
                }
            }
            self.state_ticks.remove(&state_id);
            exited.push(state_id);
        }
        exited
    }

    fn enter_range_top_down(
        &mut self,
        new_path: &[StateNodeId],
        start_depth: usize,
        asset: &StateTreeAsset,
        blackboard: &mut Blackboard,
    ) -> Vec<StateNodeId> {
        let mut entered = Vec::new();
        for &state_id in &new_path[start_depth..] {
            self.state_ticks.insert(state_id, 0);
            if let Some(node) = asset.node(state_id) {
                for effect in &node.on_enter_effects {
                    effect.apply(blackboard);
                }
            }
            entered.push(state_id);
        }
        entered
    }

    /// Computes a canonical FNV-1a state digest over the active path, tick counters,
    /// queued events, delayed transitions, completion state, and run status.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        fn mix_status(h: u64, status: StateRunStatus) -> u64 {
            let tag = match status {
                StateRunStatus::Running => 0u8,
                StateRunStatus::Succeeded => 1,
                StateRunStatus::Failed => 2,
                StateRunStatus::Stopped => 3,
            };
            mix_u8(h, tag)
        }

        let mut h = fnv1a_init();
        h = mix_usize(h, self.active_path.len());
        for &id in &self.active_path {
            h = mix_usize(h, id.0);
        }
        h = mix_usize(h, self.state_ticks.len());
        for (&id, &ticks) in &self.state_ticks {
            h = mix_usize(h, id.0);
            h = mix_u32(h, ticks);
        }
        h = mix_usize(h, self.pending_events.len());
        for ev in &self.pending_events {
            h = mix_str(h, &ev.tag);
            match &ev.origin {
                Some(origin) => {
                    h = mix_u8(h, 1);
                    h = mix_str(h, origin);
                }
                None => {
                    h = mix_u8(h, 0);
                }
            }
        }
        match &self.delayed_transition {
            Some(delayed) => {
                h = mix_u8(h, 1);
                h = mix_usize(h, delayed.source_state.0);
                h = mix_usize(h, delayed.transition_index);
                h = mix_u32(h, delayed.remaining_ticks);
                match &delayed.event_tag {
                    Some(tag) => {
                        h = mix_u8(h, 1);
                        h = mix_str(h, tag);
                    }
                    None => {
                        h = mix_u8(h, 0);
                    }
                }
            }
            None => {
                h = mix_u8(h, 0);
            }
        }
        match self.pending_completion {
            Some((state_id, status)) => {
                h = mix_u8(h, 1);
                h = mix_usize(h, state_id.0);
                h = mix_status(h, status);
            }
            None => {
                h = mix_u8(h, 0);
            }
        }
        h = mix_status(h, self.run_status);
        mix_u64(h, self.total_ticks)
    }
}

// ============================================================================
// 2. SmartObjects (Affordance Slots, Atomic Claim/Expiry & Usage Lifecycle)
// ============================================================================

/// Unique identifier for a registered world SmartObject instance.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct SmartObjectId(pub u64);

/// Reservation priority for SmartObject slots (higher values can preempt lower `Claimed` reservations).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ClaimPriority {
    Low = 1,
    BelowNormal = 2,
    #[default]
    Normal = 3,
    AboveNormal = 4,
    High = 5,
}

/// How slot activity tags interact with their parent [`SmartObjectDef`] tags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TagMergingPolicy {
    /// Merge parent object tags and slot tags.
    #[default]
    Combine,
    /// Use slot tags exclusively if non-empty; otherwise inherit parent tags.
    Override,
}

/// Generational handle proving ownership of a claimed or occupied [`SmartObjectSlot`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct SlotClaimHandle {
    pub object_id: SmartObjectId,
    pub slot_index: usize,
    pub agent_id: EntityId,
    pub claim_generation: u64,
}

/// Runtime reservation state of a [`SmartObjectSlot`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SmartObjectSlotState {
    #[default]
    Free,
    Claimed {
        agent_id: EntityId,
        priority: ClaimPriority,
        claim_generation: u64,
        claimed_at_tick: u64,
        expires_at_tick: Option<u64>,
    },
    Occupied {
        agent_id: EntityId,
        priority: ClaimPriority,
        claim_generation: u64,
        started_at_tick: u64,
    },
}

/// Template describing one typed interactive slot inside a [`SmartObjectDef`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmartObjectSlotTemplate {
    pub name: String,
    /// Semantic slot type (e.g., `"bench_seat"`, `"cover_left"`, `"anvil_work"`, `"arcade_p1"`, `"cafe_chair"`).
    pub slot_kind: String,
    pub activity_tags: BTreeSet<String>,
    pub required_user_tags: BTreeSet<String>,
    #[serde(with = "serde_math::vec3")]
    pub entry_offset: Vec3,
    #[serde(with = "quat_serde")]
    pub entry_rotation: Quat,
    /// Default ticks before an unclaimed/unused `Claimed` reservation automatically expires (`0` = never expires).
    pub reservation_ttl_ticks: u32,
    pub enabled: bool,
}

impl SmartObjectSlotTemplate {
    /// Creates a new slot template with `entry_offset`, identity rotation, and a `120`-tick reservation TTL.
    pub fn new(name: impl Into<String>, slot_kind: impl Into<String>, entry_offset: Vec3) -> Self {
        Self {
            name: name.into(),
            slot_kind: slot_kind.into(),
            activity_tags: BTreeSet::new(),
            required_user_tags: BTreeSet::new(),
            entry_offset,
            entry_rotation: Quat::IDENTITY,
            reservation_ttl_ticks: 120,
            enabled: true,
        }
    }

    pub fn with_entry_rotation(mut self, rotation: Quat) -> Self {
        self.entry_rotation = sanitize_quat(rotation);
        self
    }

    pub fn with_activity_tag(mut self, tag: impl Into<String>) -> Self {
        self.activity_tags.insert(tag.into());
        self
    }

    pub fn with_required_user_tag(mut self, tag: impl Into<String>) -> Self {
        self.required_user_tags.insert(tag.into());
        self
    }

    pub fn with_reservation_ttl_ticks(mut self, ttl_ticks: u32) -> Self {
        self.reservation_ttl_ticks = ttl_ticks;
        self
    }
}

/// Reusable definition for world SmartObjects (benches, cover points, forging anvils, arcade cabinets, cafe chairs).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmartObjectDef {
    pub def_id: String,
    pub activity_tags: BTreeSet<String>,
    pub required_user_tags: BTreeSet<String>,
    pub tag_merging_policy: TagMergingPolicy,
    pub slots: Vec<SmartObjectSlotTemplate>,
}

impl SmartObjectDef {
    pub fn new(def_id: impl Into<String>) -> Self {
        Self {
            def_id: def_id.into(),
            activity_tags: BTreeSet::new(),
            required_user_tags: BTreeSet::new(),
            tag_merging_policy: TagMergingPolicy::Combine,
            slots: Vec::new(),
        }
    }

    pub fn with_activity_tag(mut self, tag: impl Into<String>) -> Self {
        self.activity_tags.insert(tag.into());
        self
    }

    pub fn with_required_user_tag(mut self, tag: impl Into<String>) -> Self {
        self.required_user_tags.insert(tag.into());
        self
    }

    pub fn with_tag_merging_policy(mut self, policy: TagMergingPolicy) -> Self {
        self.tag_merging_policy = policy;
        self
    }

    pub fn with_slot(mut self, slot: SmartObjectSlotTemplate) -> Self {
        self.slots.push(slot);
        self
    }
}

/// Live runtime slot on a spawned SmartObject instance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmartObjectSlot {
    pub name: String,
    pub slot_kind: String,
    pub activity_tags: BTreeSet<String>,
    pub required_user_tags: BTreeSet<String>,
    #[serde(with = "serde_math::vec3")]
    pub entry_offset: Vec3,
    #[serde(with = "quat_serde")]
    pub entry_rotation: Quat,
    pub reservation_ttl_ticks: u32,
    pub enabled: bool,
    pub state: SmartObjectSlotState,
}

impl SmartObjectSlot {
    fn from_template(t: &SmartObjectSlotTemplate) -> Self {
        Self {
            name: t.name.clone(),
            slot_kind: t.slot_kind.clone(),
            activity_tags: t.activity_tags.clone(),
            required_user_tags: t.required_user_tags.clone(),
            entry_offset: sanitize_vec3(t.entry_offset, Vec3::ZERO),
            entry_rotation: sanitize_quat(t.entry_rotation),
            reservation_ttl_ticks: t.reservation_ttl_ticks,
            enabled: t.enabled,
            state: SmartObjectSlotState::Free,
        }
    }

    /// Computes effective activity tags according to parent `TagMergingPolicy`.
    pub fn matches_activity_tags(
        &self,
        parent_tags: &BTreeSet<String>,
        policy: TagMergingPolicy,
        required_tags: &[&str],
    ) -> bool {
        self.matches_activity_tags_generic(parent_tags, policy, required_tags)
    }

    fn matches_activity_tags_generic<S: AsRef<str>>(
        &self,
        parent_tags: &BTreeSet<String>,
        policy: TagMergingPolicy,
        required_tags: &[S],
    ) -> bool {
        if required_tags.is_empty() {
            return true;
        }
        match policy {
            TagMergingPolicy::Combine => required_tags.iter().all(|tag| {
                let tag = tag.as_ref();
                self.activity_tags.contains(tag) || parent_tags.contains(tag)
            }),
            TagMergingPolicy::Override => {
                let effective = if self.activity_tags.is_empty() {
                    parent_tags
                } else {
                    &self.activity_tags
                };
                required_tags
                    .iter()
                    .all(|tag| effective.contains(tag.as_ref()))
            }
        }
    }

    pub fn matches_user_tags(
        &self,
        parent_required_user_tags: &BTreeSet<String>,
        user_tags: &BTreeSet<String>,
    ) -> bool {
        parent_required_user_tags
            .iter()
            .all(|req| user_tags.contains(req))
            && self
                .required_user_tags
                .iter()
                .all(|req| user_tags.contains(req))
    }

    fn matches_slot_user_tags_opt(&self, user_tags: Option<&BTreeSet<String>>) -> bool {
        match user_tags {
            None => self.required_user_tags.is_empty(),
            Some(tags) => self.required_user_tags.iter().all(|req| tags.contains(req)),
        }
    }
}

/// Spawned world SmartObject instance containing one or more [`SmartObjectSlot`]s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmartObjectInstance {
    pub id: SmartObjectId,
    pub def_id: String,
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    #[serde(with = "quat_serde")]
    pub rotation: Quat,
    pub enabled: bool,
    pub activity_tags: BTreeSet<String>,
    pub required_user_tags: BTreeSet<String>,
    pub tag_merging_policy: TagMergingPolicy,
    pub slots: Vec<SmartObjectSlot>,
}

impl SmartObjectInstance {
    /// Computes world-space entry `(position, rotation)` for `slot_index`.
    pub fn slot_world_transform(&self, slot_index: usize) -> Option<(Vec3, Quat)> {
        let slot = self.slots.get(slot_index)?;
        let rot = sanitize_quat(self.rotation);
        let entry_rot = sanitize_quat(slot.entry_rotation);
        let base_pos = sanitize_vec3(self.position, Vec3::ZERO);
        let entry_offset = sanitize_vec3(slot.entry_offset, Vec3::ZERO);
        let world_pos = sanitize_vec3(base_pos + rot * entry_offset, base_pos);
        let world_rot = sanitize_quat(rot * entry_rot);
        Some((world_pos, world_rot))
    }
}

/// Query parameters for [`SmartObjectRegistry::find_and_claim_slot_filtered`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmartObjectClaimQuery {
    pub agent_id: EntityId,
    #[serde(with = "serde_math::vec3")]
    pub query_pos: Vec3,
    pub required_tags: Vec<String>,
    pub user_tags: BTreeSet<String>,
    pub max_distance: Option<f32>,
    pub priority: ClaimPriority,
    /// Optional override for reservation expiry TTL (`Some(0)` disables expiry).
    pub reservation_ttl_ticks: Option<u32>,
}

/// Result returned when completing a slot interaction via [`SmartObjectRegistry::use_slot`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmartObjectUseOutcome {
    pub object_id: SmartObjectId,
    pub slot_index: usize,
    pub slot_kind: String,
    pub agent_id: EntityId,
    pub completed_at_tick: u64,
}

/// Errors produced by [`SmartObjectRegistry`] operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SmartObjectError {
    #[error("unknown SmartObject definition `{0}`")]
    UnknownDefinition(String),
    #[error("unknown SmartObject instance {0:?}")]
    UnknownObject(SmartObjectId),
    #[error("invalid slot index {slot_index} on SmartObject {object_id:?}")]
    InvalidSlot {
        object_id: SmartObjectId,
        slot_index: usize,
    },
    #[error("SmartObject {0:?} or its slot is disabled")]
    Disabled(SmartObjectId),
    #[error("slot {slot_index} on {object_id:?} is unavailable or claimed at higher priority")]
    SlotUnavailable {
        object_id: SmartObjectId,
        slot_index: usize,
    },
    #[error("claim handle {0:?} is stale, expired, or does not own the slot")]
    InvalidClaimHandle(SlotClaimHandle),
}

/// Central deterministic world SmartObject registry & reservation allocator.
#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmartObjectRegistry {
    pub current_tick: u64,
    next_object_id: u64,
    next_claim_generation: u64,
    pub definitions: BTreeMap<String, SmartObjectDef>,
    pub objects: BTreeMap<SmartObjectId, SmartObjectInstance>,
}

impl Default for SmartObjectRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl SmartObjectRegistry {
    pub fn new() -> Self {
        Self {
            current_tick: 0,
            next_object_id: 1,
            next_claim_generation: 1,
            definitions: BTreeMap::new(),
            objects: BTreeMap::new(),
        }
    }

    /// Registers or replaces a reusable [`SmartObjectDef`] template.
    pub fn register_definition(&mut self, def: SmartObjectDef) {
        self.definitions.insert(def.def_id.clone(), def);
    }

    /// Spawns a world instance from a previously registered [`SmartObjectDef`].
    pub fn spawn_object(
        &mut self,
        def_id: &str,
        position: Vec3,
        rotation: Quat,
    ) -> Result<SmartObjectId, SmartObjectError> {
        let def = self
            .definitions
            .get(def_id)
            .ok_or_else(|| SmartObjectError::UnknownDefinition(def_id.to_string()))?
            .clone();
        Ok(self.register_object(&def, position, rotation))
    }

    /// Registers a world SmartObject instance directly from a [`SmartObjectDef`].
    pub fn register_object(
        &mut self,
        def: &SmartObjectDef,
        position: Vec3,
        rotation: Quat,
    ) -> SmartObjectId {
        let id = SmartObjectId(self.next_object_id);
        self.next_object_id = self.next_object_id.saturating_add(1);
        let slots = def
            .slots
            .iter()
            .map(SmartObjectSlot::from_template)
            .collect();
        self.objects.insert(
            id,
            SmartObjectInstance {
                id,
                def_id: def.def_id.clone(),
                position: sanitize_vec3(position, Vec3::ZERO),
                rotation: sanitize_quat(rotation),
                enabled: true,
                activity_tags: def.activity_tags.clone(),
                required_user_tags: def.required_user_tags.clone(),
                tag_merging_policy: def.tag_merging_policy,
                slots,
            },
        );
        id
    }

    /// Removes a SmartObject from the world registry.
    pub fn despawn_object(&mut self, object_id: SmartObjectId) -> bool {
        self.objects.remove(&object_id).is_some()
    }

    /// Enables or disables a SmartObject instance.
    pub fn set_object_enabled(&mut self, object_id: SmartObjectId, enabled: bool) -> bool {
        if let Some(obj) = self.objects.get_mut(&object_id) {
            obj.enabled = enabled;
            true
        } else {
            false
        }
    }

    /// Enables or disables an individual slot on a SmartObject instance.
    pub fn set_slot_enabled(
        &mut self,
        object_id: SmartObjectId,
        slot_index: usize,
        enabled: bool,
    ) -> bool {
        if let Some(obj) = self.objects.get_mut(&object_id)
            && let Some(slot) = obj.slots.get_mut(slot_index)
        {
            slot.enabled = enabled;
            true
        } else {
            false
        }
    }

    /// Returns world-space entry `(position, rotation)` for an object slot.
    pub fn slot_world_transform(
        &self,
        object_id: SmartObjectId,
        slot_index: usize,
    ) -> Option<(Vec3, Quat)> {
        self.objects
            .get(&object_id)
            .and_then(|obj| obj.slot_world_transform(slot_index))
    }

    /// Atomically finds the nearest available slot matching `required_tag` and claims it for `agent_id`.
    ///
    /// Eliminates UE 5.9's two-step `FindSmartObjects` -> `MarkSlotAsClaimed` contention race:
    /// two agents querying the same single-slot object in the same frame will never be handed
    /// the same slot.
    pub fn find_and_claim_slot(
        &mut self,
        agent_id: EntityId,
        query_pos: Vec3,
        required_tag: &str,
    ) -> Option<SlotClaimHandle> {
        if required_tag.is_empty() {
            self.find_and_claim_slot_with_tags(
                agent_id,
                query_pos,
                &[],
                None,
                None,
                ClaimPriority::Normal,
                None,
            )
        } else {
            let tags = [required_tag];
            self.find_and_claim_slot_with_tags(
                agent_id,
                query_pos,
                &tags,
                None,
                None,
                ClaimPriority::Normal,
                None,
            )
        }
    }

    /// Zero-allocation slice-based variant of [`Self::find_and_claim_slot_filtered`].
    ///
    /// Avoids heap allocations for required activity tags and empty user tag sets, and
    /// prunes objects/slots by coarse squared distance before computing slot entry transforms.
    #[allow(clippy::too_many_arguments)]
    pub fn find_and_claim_slot_with_tags(
        &mut self,
        agent_id: EntityId,
        query_pos: Vec3,
        required_tags: &[&str],
        user_tags: Option<&BTreeSet<String>>,
        max_distance: Option<f32>,
        priority: ClaimPriority,
        reservation_ttl_ticks: Option<u32>,
    ) -> Option<SlotClaimHandle> {
        self.find_and_claim_slot_impl(
            agent_id,
            query_pos,
            required_tags,
            user_tags,
            max_distance,
            priority,
            reservation_ttl_ticks,
        )
    }

    /// Atomically finds and claims the best matching slot under full tag, range, priority, and TTL filters.
    pub fn find_and_claim_slot_filtered(
        &mut self,
        query: &SmartObjectClaimQuery,
    ) -> Option<SlotClaimHandle> {
        self.find_and_claim_slot_impl(
            query.agent_id,
            query.query_pos,
            &query.required_tags,
            Some(&query.user_tags),
            query.max_distance,
            query.priority,
            query.reservation_ttl_ticks,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn find_and_claim_slot_impl<S: AsRef<str>>(
        &mut self,
        agent_id: EntityId,
        query_pos: Vec3,
        required_tags: &[S],
        user_tags: Option<&BTreeSet<String>>,
        max_distance: Option<f32>,
        priority: ClaimPriority,
        reservation_ttl_ticks: Option<u32>,
    ) -> Option<SlotClaimHandle> {
        if !query_pos.is_finite() {
            return None;
        }
        let max_dist = match max_distance {
            None => None,
            Some(d) if d.is_nan() || d < 0.0 => return None,
            Some(d) if d.is_infinite() => None,
            Some(d) => Some(d),
        };
        let max_dist_sq = max_dist.map(|d| d * d);

        // Candidate tuple: (needs_preemption, dist_sq, object_id, slot_index)
        let mut best: Option<(bool, f32, SmartObjectId, usize)> = None;
        let mut best_free_dist = f32::INFINITY;

        for (&object_id, obj) in &self.objects {
            if !obj.enabled || obj.slots.is_empty() {
                continue;
            }
            let parent_user_ok = match user_tags {
                None => obj.required_user_tags.is_empty(),
                Some(tags) => obj.required_user_tags.iter().all(|req| tags.contains(req)),
            };
            if !parent_user_ok {
                continue;
            }

            let obj_base = sanitize_vec3(obj.position, Vec3::ZERO);
            let obj_dist_sq = query_pos.distance_squared(obj_base);

            // Coarse object-level squared-distance reject before touching slot transforms or tags.
            let obj_cap_dist = match max_dist {
                Some(limit) if best.is_some_and(|b| !b.0) => Some(limit.min(best_free_dist)),
                Some(limit) => Some(limit),
                None if best.is_some_and(|b| !b.0) => Some(best_free_dist),
                None => None,
            };
            if let Some(cap) = obj_cap_dist
                && cap.is_finite()
                && obj_dist_sq.is_finite()
            {
                let mut max_offset_sq = 0.0f32;
                let mut any_enabled = false;
                for slot in &obj.slots {
                    if !slot.enabled {
                        continue;
                    }
                    any_enabled = true;
                    let off = sanitize_vec3(slot.entry_offset, Vec3::ZERO);
                    let r_sq = off.length_squared();
                    if r_sq > max_offset_sq {
                        max_offset_sq = r_sq;
                    }
                }
                if !any_enabled {
                    continue;
                }
                if max_offset_sq.is_finite() {
                    let max_r = max_offset_sq.sqrt() * 1.001 + 1e-3;
                    let bound = cap + max_r;
                    let bound_sq = bound * bound;
                    if bound_sq.is_finite() && obj_dist_sq > bound_sq {
                        continue;
                    }
                }
            }

            let mut obj_rot: Option<Quat> = None;

            for (slot_index, slot) in obj.slots.iter().enumerate() {
                if !slot.enabled {
                    continue;
                }

                let needs_preemption = match slot.state {
                    SmartObjectSlotState::Free => false,
                    SmartObjectSlotState::Claimed {
                        agent_id: holder,
                        priority: holder_prio,
                        expires_at_tick,
                        ..
                    } => {
                        if expires_at_tick.is_some_and(|exp| self.current_tick >= exp) {
                            false
                        } else if holder != agent_id && priority > holder_prio {
                            true
                        } else {
                            continue;
                        }
                    }
                    SmartObjectSlotState::Occupied { .. } => continue,
                };

                // A free slot always outranks a preemptable slot regardless of distance.
                if needs_preemption && best.is_some_and(|b| !b.0) {
                    continue;
                }
                if !slot.matches_activity_tags_generic(
                    &obj.activity_tags,
                    obj.tag_merging_policy,
                    required_tags,
                ) {
                    continue;
                }
                if !slot.matches_slot_user_tags_opt(user_tags) {
                    continue;
                }

                let slot_offset = sanitize_vec3(slot.entry_offset, Vec3::ZERO);
                let dist_sq = if slot_offset == Vec3::ZERO {
                    obj_dist_sq
                } else {
                    // Per-slot coarse squared-distance reject before quaternion rotation.
                    let slot_cap = if !needs_preemption {
                        obj_cap_dist
                    } else {
                        max_dist
                    };
                    if let Some(cap) = slot_cap
                        && cap.is_finite()
                        && obj_dist_sq.is_finite()
                    {
                        let r_sq = slot_offset.length_squared();
                        if r_sq.is_finite() {
                            let safe_r = r_sq.sqrt() * 1.001 + 1e-3;
                            let bound = cap + safe_r;
                            let bound_sq = bound * bound;
                            if bound_sq.is_finite() && obj_dist_sq > bound_sq {
                                continue;
                            }
                        }
                    }

                    let rot = *obj_rot.get_or_insert_with(|| sanitize_quat(obj.rotation));
                    let entry_pos = sanitize_vec3(obj_base + rot * slot_offset, obj_base);
                    query_pos.distance_squared(entry_pos)
                };
                if !dist_sq.is_finite() {
                    continue;
                }
                if let Some(limit_sq) = max_dist_sq
                    && dist_sq > limit_sq
                {
                    continue;
                }

                let cand = (needs_preemption, dist_sq, object_id, slot_index);
                let replace = match best {
                    None => true,
                    Some(cur) => {
                        cand.0
                            .cmp(&cur.0)
                            .then_with(|| cand.1.total_cmp(&cur.1))
                            .then_with(|| cand.2.cmp(&cur.2))
                            .then_with(|| cand.3.cmp(&cur.3))
                            == Ordering::Less
                    }
                };
                if replace {
                    best = Some(cand);
                    if !needs_preemption {
                        best_free_dist = dist_sq.sqrt();
                    }
                }
            }
        }

        let (_, _, object_id, slot_index) = best?;
        self.claim_slot(object_id, slot_index, agent_id, priority, reservation_ttl_ticks)
            .ok()
    }

    /// Explicitly claims `(object_id, slot_index)` for `agent_id`.
    pub fn claim_slot(
        &mut self,
        object_id: SmartObjectId,
        slot_index: usize,
        agent_id: EntityId,
        priority: ClaimPriority,
        ttl_ticks_override: Option<u32>,
    ) -> Result<SlotClaimHandle, SmartObjectError> {
        let obj = self
            .objects
            .get_mut(&object_id)
            .ok_or(SmartObjectError::UnknownObject(object_id))?;
        if !obj.enabled {
            return Err(SmartObjectError::Disabled(object_id));
        }
        let slot = obj
            .slots
            .get_mut(slot_index)
            .ok_or(SmartObjectError::InvalidSlot {
                object_id,
                slot_index,
            })?;
        if !slot.enabled {
            return Err(SmartObjectError::Disabled(object_id));
        }

        match slot.state {
            SmartObjectSlotState::Free => {}
            SmartObjectSlotState::Claimed {
                expires_at_tick: Some(exp),
                ..
            } if self.current_tick >= exp => {}
            SmartObjectSlotState::Claimed {
                agent_id: holder,
                priority: holder_prio,
                ..
            } if holder != agent_id && priority > holder_prio => {}
            _ => {
                return Err(SmartObjectError::SlotUnavailable {
                    object_id,
                    slot_index,
                });
            }
        }

        let claim_generation = self.next_claim_generation;
        self.next_claim_generation = self.next_claim_generation.saturating_add(1);
        let ttl = ttl_ticks_override.unwrap_or(slot.reservation_ttl_ticks);
        let expires_at_tick = if ttl > 0 {
            Some(self.current_tick.saturating_add(u64::from(ttl)))
        } else {
            None
        };

        slot.state = SmartObjectSlotState::Claimed {
            agent_id,
            priority,
            claim_generation,
            claimed_at_tick: self.current_tick,
            expires_at_tick,
        };

        Ok(SlotClaimHandle {
            object_id,
            slot_index,
            agent_id,
            claim_generation,
        })
    }

    /// Transitions a `Claimed` slot into `Occupied` once the agent reaches the entry transform.
    pub fn begin_use_slot(
        &mut self,
        handle: SlotClaimHandle,
    ) -> Result<(Vec3, Quat), SmartObjectError> {
        let obj = self
            .objects
            .get_mut(&handle.object_id)
            .ok_or(SmartObjectError::InvalidClaimHandle(handle))?;
        if !obj.enabled {
            return Err(SmartObjectError::Disabled(handle.object_id));
        }
        let slot_enabled = obj
            .slots
            .get(handle.slot_index)
            .ok_or(SmartObjectError::InvalidClaimHandle(handle))?
            .enabled;
        if !slot_enabled {
            return Err(SmartObjectError::Disabled(handle.object_id));
        }
        let world_tf = obj
            .slot_world_transform(handle.slot_index)
            .ok_or(SmartObjectError::InvalidClaimHandle(handle))?;
        let slot = obj
            .slots
            .get_mut(handle.slot_index)
            .ok_or(SmartObjectError::InvalidClaimHandle(handle))?;

        match slot.state {
            SmartObjectSlotState::Claimed {
                agent_id,
                priority,
                claim_generation,
                expires_at_tick,
                ..
            } if agent_id == handle.agent_id
                && claim_generation == handle.claim_generation
                && expires_at_tick.is_none_or(|exp| self.current_tick < exp) =>
            {
                slot.state = SmartObjectSlotState::Occupied {
                    agent_id,
                    priority,
                    claim_generation,
                    started_at_tick: self.current_tick,
                };
                Ok(world_tf)
            }
            _ => Err(SmartObjectError::InvalidClaimHandle(handle)),
        }
    }

    /// Completes slot interaction from `Claimed` or `Occupied` and frees the slot cleanly.
    pub fn use_slot(
        &mut self,
        handle: SlotClaimHandle,
    ) -> Result<SmartObjectUseOutcome, SmartObjectError> {
        let obj = self
            .objects
            .get_mut(&handle.object_id)
            .ok_or(SmartObjectError::InvalidClaimHandle(handle))?;
        if !obj.enabled {
            return Err(SmartObjectError::Disabled(handle.object_id));
        }
        let slot = obj
            .slots
            .get_mut(handle.slot_index)
            .ok_or(SmartObjectError::InvalidClaimHandle(handle))?;
        if !slot.enabled {
            return Err(SmartObjectError::Disabled(handle.object_id));
        }

        let valid = match slot.state {
            SmartObjectSlotState::Claimed {
                agent_id,
                claim_generation,
                expires_at_tick,
                ..
            } => {
                agent_id == handle.agent_id
                    && claim_generation == handle.claim_generation
                    && expires_at_tick.is_none_or(|exp| self.current_tick < exp)
            }
            SmartObjectSlotState::Occupied {
                agent_id,
                claim_generation,
                ..
            } => agent_id == handle.agent_id && claim_generation == handle.claim_generation,
            SmartObjectSlotState::Free => false,
        };

        if !valid {
            return Err(SmartObjectError::InvalidClaimHandle(handle));
        }

        let slot_kind = slot.slot_kind.clone();
        slot.state = SmartObjectSlotState::Free;

        Ok(SmartObjectUseOutcome {
            object_id: handle.object_id,
            slot_index: handle.slot_index,
            slot_kind,
            agent_id: handle.agent_id,
            completed_at_tick: self.current_tick,
        })
    }

    /// Releases a claimed or occupied slot (e.g., on StateTree interruption or cancellation).
    pub fn release_slot(&mut self, handle: SlotClaimHandle) -> bool {
        let Some(obj) = self.objects.get_mut(&handle.object_id) else {
            return false;
        };
        let Some(slot) = obj.slots.get_mut(handle.slot_index) else {
            return false;
        };
        let matches = match slot.state {
            SmartObjectSlotState::Claimed {
                agent_id,
                claim_generation,
                ..
            }
            | SmartObjectSlotState::Occupied {
                agent_id,
                claim_generation,
                ..
            } => agent_id == handle.agent_id && claim_generation == handle.claim_generation,
            SmartObjectSlotState::Free => false,
        };
        if matches {
            slot.state = SmartObjectSlotState::Free;
            true
        } else {
            false
        }
    }

    /// Releases all `Claimed` or `Occupied` slots held by `agent_id` (e.g., on despawn/death/interrupt).
    pub fn release_agent_claims(&mut self, agent_id: EntityId) -> usize {
        let mut released = 0usize;
        for obj in self.objects.values_mut() {
            for slot in &mut obj.slots {
                let held = match slot.state {
                    SmartObjectSlotState::Claimed {
                        agent_id: holder, ..
                    }
                    | SmartObjectSlotState::Occupied {
                        agent_id: holder, ..
                    } => holder == agent_id,
                    SmartObjectSlotState::Free => false,
                };
                if held {
                    slot.state = SmartObjectSlotState::Free;
                    released += 1;
                }
            }
        }
        released
    }

    /// Advances the registry simulation clock by one tick and expires overdue `Claimed` reservations.
    ///
    /// Returns the expired [`SlotClaimHandle`]s so callers can notify interrupted agents.
    pub fn step_tick(&mut self) -> Vec<SlotClaimHandle> {
        self.current_tick = self.current_tick.saturating_add(1);
        let mut expired = Vec::new();

        for (&object_id, obj) in &mut self.objects {
            for (slot_index, slot) in obj.slots.iter_mut().enumerate() {
                if let SmartObjectSlotState::Claimed {
                    agent_id,
                    claim_generation,
                    expires_at_tick: Some(exp),
                    ..
                } = slot.state
                    && self.current_tick >= exp
                {
                    slot.state = SmartObjectSlotState::Free;
                    expired.push(SlotClaimHandle {
                        object_id,
                        slot_index,
                        agent_id,
                        claim_generation,
                    });
                }
            }
        }
        expired
    }

    /// Computes a canonical FNV-1a state digest over all registered objects, slots, and claims.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = fnv1a_init();
        h = mix_u64(h, self.current_tick);
        h = mix_u64(h, self.next_object_id);
        h = mix_u64(h, self.next_claim_generation);
        h = mix_usize(h, self.objects.len());
        for (&obj_id, obj) in &self.objects {
            h = mix_u64(h, obj_id.0);
            h = mix_str(h, &obj.def_id);
            h = mix_vec3(h, obj.position);
            h = mix_quat(h, obj.rotation);
            h = mix_bool(h, obj.enabled);
            h = mix_u8(
                h,
                match obj.tag_merging_policy {
                    TagMergingPolicy::Combine => 0,
                    TagMergingPolicy::Override => 1,
                },
            );
            h = mix_usize(h, obj.slots.len());
            for slot in &obj.slots {
                h = mix_str(h, &slot.name);
                h = mix_str(h, &slot.slot_kind);
                h = mix_vec3(h, slot.entry_offset);
                h = mix_quat(h, slot.entry_rotation);
                h = mix_u32(h, slot.reservation_ttl_ticks);
                h = mix_bool(h, slot.enabled);
                match slot.state {
                    SmartObjectSlotState::Free => {
                        h = mix_u8(h, 0);
                    }
                    SmartObjectSlotState::Claimed {
                        agent_id,
                        priority,
                        claim_generation,
                        claimed_at_tick,
                        expires_at_tick,
                    } => {
                        h = mix_u8(h, 1);
                        h = mix_u64(h, agent_id.0);
                        h = mix_u8(h, priority as u8);
                        h = mix_u64(h, claim_generation);
                        h = mix_u64(h, claimed_at_tick);
                        match expires_at_tick {
                            Some(exp) => {
                                h = mix_u8(h, 1);
                                h = mix_u64(h, exp);
                            }
                            None => {
                                h = mix_u8(h, 0);
                            }
                        }
                    }
                    SmartObjectSlotState::Occupied {
                        agent_id,
                        priority,
                        claim_generation,
                        started_at_tick,
                    } => {
                        h = mix_u8(h, 2);
                        h = mix_u64(h, agent_id.0);
                        h = mix_u8(h, priority as u8);
                        h = mix_u64(h, claim_generation);
                        h = mix_u64(h, started_at_tick);
                    }
                }
            }
        }
        h
    }
}

// ============================================================================
// 3. ZoneGraph Topology & Consistent Multi-Lane A* Routing
// ============================================================================

/// Identifier for a lane inside a [`ZoneGraphTopology`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct LaneId(pub u32);

impl From<u32> for LaneId {
    fn from(value: u32) -> Self {
        Self(value)
    }
}

/// Travel direction of a [`ZoneLane`] relative to its point ordering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LaneDirection {
    /// Non-traversable median or spacer lane.
    None,
    #[default]
    Forward,
    Backward,
}

/// Spatial relationship between connected [`ZoneLane`]s (mirroring UE 5.9 `EZoneLaneLinkType` + `EZoneLaneLinkFlags`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LaneLinkKind {
    Outgoing,
    Incoming,
    AdjacentLeft,
    AdjacentRight,
    Merging,
    Splitting,
    Intersecting,
}

/// Directed topological edge between two [`ZoneLane`]s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoneLaneLink {
    pub target_lane: LaneId,
    pub kind: LaneLinkKind,
    pub opposite_direction: bool,
    pub source_distance: Option<f32>,
    pub target_distance: Option<f32>,
}

impl ZoneLaneLink {
    pub fn new(target_lane: LaneId, kind: LaneLinkKind) -> Self {
        Self {
            target_lane,
            kind,
            opposite_direction: false,
            source_distance: None,
            target_distance: None,
        }
    }

    pub fn with_opposite_direction(mut self, opposite: bool) -> Self {
        self.opposite_direction = opposite;
        self
    }
}

/// Single polyline traffic or pedestrian lane inside a [`ZoneGraphTopology`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoneLane {
    pub id: LaneId,
    pub zone_id: u32,
    #[serde(with = "vec3_vec_serde")]
    pub points: Vec<Vec3>,
    pub cumulative_distances: Vec<f32>,
    pub width: f32,
    pub speed_limit: f32,
    pub direction: LaneDirection,
    pub tags: BTreeSet<String>,
    pub closed: bool,
    pub links: Vec<ZoneLaneLink>,
}

impl ZoneLane {
    /// Builds a new arc-length-parameterized [`ZoneLane`].
    pub fn new(id: LaneId, zone_id: u32, points: Vec<Vec3>, width: f32, speed_limit: f32) -> Self {
        let mut lane = Self {
            id,
            zone_id,
            points,
            cumulative_distances: Vec::new(),
            width: sanitize_f32(width, 0.25).max(0.25),
            speed_limit: sanitize_f32(speed_limit, 0.1).max(0.1),
            direction: LaneDirection::Forward,
            tags: BTreeSet::new(),
            closed: false,
            links: Vec::new(),
        };
        lane.rebuild_distances();
        lane
    }

    pub fn with_tag(mut self, tag: impl Into<String>) -> Self {
        self.tags.insert(tag.into());
        self
    }

    pub fn with_direction(mut self, direction: LaneDirection) -> Self {
        self.direction = direction;
        self
    }

    pub fn with_closed(mut self, closed: bool) -> Self {
        self.closed = closed;
        self
    }

    pub fn rebuild_distances(&mut self) {
        self.cumulative_distances.clear();
        if self.points.is_empty() {
            return;
        }
        self.cumulative_distances.push(0.0);
        let mut total = 0.0f32;
        for pair in self.points.windows(2) {
            let seg = (pair[1] - pair[0]).length();
            if seg.is_finite() {
                let next = total + seg;
                if next.is_finite() {
                    total = next;
                }
            }
            self.cumulative_distances.push(total);
        }
    }

    pub fn total_length(&self) -> f32 {
        self.cumulative_distances.last().copied().unwrap_or(0.0)
    }

    pub fn start_point(&self) -> Vec3 {
        self.points.first().copied().unwrap_or(Vec3::ZERO)
    }

    pub fn end_point(&self) -> Vec3 {
        self.points.last().copied().unwrap_or(Vec3::ZERO)
    }

    pub fn passes_tags(&self, required_tags: &[&str]) -> bool {
        required_tags.iter().all(|tag| self.tags.contains(*tag))
    }

    pub fn is_traversable(&self, required_tags: &[&str]) -> bool {
        !self.closed && self.direction != LaneDirection::None && self.passes_tags(required_tags)
    }

    /// Samples `(world_position, forward_tangent)` at `distance` along the lane.
    pub fn sample_at_distance(&self, distance: f32) -> Option<(Vec3, Vec3)> {
        if self.points.is_empty() || !distance.is_finite() {
            return None;
        }
        if self.points.len() == 1 {
            let p0 = self.points[0];
            return p0.is_finite().then_some((p0, Vec3::X));
        }
        if self.cumulative_distances.len() != self.points.len() {
            return None;
        }
        let total_len = self.total_length();
        if !total_len.is_finite() || total_len < 0.0 {
            return None;
        }
        let clamped = distance.clamp(0.0, total_len);
        for i in 0..(self.points.len() - 1) {
            let d0 = self.cumulative_distances[i];
            let d1 = self.cumulative_distances[i + 1];
            if !d0.is_finite() || !d1.is_finite() {
                return None;
            }
            if clamped <= d1 || i + 2 == self.points.len() {
                let p0 = self.points[i];
                let p1 = self.points[i + 1];
                if !p0.is_finite() || !p1.is_finite() {
                    return None;
                }
                let seg_len = d1 - d0;
                let t = if seg_len > f32::EPSILON {
                    safe_clamp_f32((clamped - d0) / seg_len, 0.0, 1.0)
                } else {
                    0.0
                };
                let pos = p0.lerp(p1, t);
                let tan = sanitize_unit_vec3(p1 - p0, Vec3::X);
                return pos.is_finite().then_some((pos, tan));
            }
        }
        None
    }

    /// Finds `(distance_along_lane, distance_squared, closest_point)` for `point`.
    pub fn nearest_point(&self, point: Vec3) -> Option<(f32, f32, Vec3)> {
        if self.points.is_empty() || !point.is_finite() {
            return None;
        }
        if self.points.len() == 1 {
            let p = self.points[0];
            if !p.is_finite() {
                return None;
            }
            let dist_sq = point.distance_squared(p);
            return dist_sq.is_finite().then_some((0.0, dist_sq, p));
        }
        if self.cumulative_distances.len() != self.points.len() {
            return None;
        }
        let mut best_dist_sq = f32::INFINITY;
        let mut best_along = 0.0;
        let mut best_pos = self.points[0];
        let mut found = false;
        for i in 0..(self.points.len() - 1) {
            let a = self.points[i];
            let b = self.points[i + 1];
            let d0 = self.cumulative_distances[i];
            let d1 = self.cumulative_distances[i + 1];
            if !a.is_finite() || !b.is_finite() || !d0.is_finite() || !d1.is_finite() {
                continue;
            }
            let ab = b - a;
            let ab_len_sq = ab.length_squared();
            let t = if ab_len_sq.is_finite() && ab_len_sq > f32::EPSILON {
                safe_clamp_f32((point - a).dot(ab) / ab_len_sq, 0.0, 1.0)
            } else {
                0.0
            };
            let proj = a + ab * t;
            let dist_sq = point.distance_squared(proj);
            if dist_sq.is_finite() && dist_sq < best_dist_sq {
                best_dist_sq = dist_sq;
                best_along = d0 + (d1 - d0) * t;
                best_pos = proj;
                found = true;
            }
        }
        if found && best_along.is_finite() && best_pos.is_finite() {
            Some((best_along, best_dist_sq, best_pos))
        } else {
            None
        }
    }
}

/// One hop in a [`ZoneLaneRoute`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoneLaneRouteStep {
    pub lane_id: LaneId,
    pub via_link: Option<LaneLinkKind>,
    pub cumulative_cost: f32,
}

/// Optimal A\* lane route returned by [`ZoneGraphTopology::route_lanes`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoneLaneRoute {
    pub lanes: Vec<LaneId>,
    pub steps: Vec<ZoneLaneRouteStep>,
    pub total_cost: f32,
}

const NO_LANE_SLOT: u32 = u32::MAX;

#[inline]
fn hash_lane_id(id: u32) -> usize {
    (id.wrapping_mul(0x9E37_79B1)) as usize
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct AStarDenseQueueEntry {
    f_score: f32,
    g_score: f32,
    slot_idx: u32,
}

impl Eq for AStarDenseQueueEntry {}

impl Ord for AStarDenseQueueEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order for min-heap via BinaryHeap<AStarDenseQueueEntry>.
        // `slot_idx` increases monotonically with `LaneId` (built from BTreeMap order).
        other
            .f_score
            .total_cmp(&self.f_score)
            .then_with(|| other.g_score.total_cmp(&self.g_score))
            .then_with(|| other.slot_idx.cmp(&self.slot_idx))
    }
}

impl PartialOrd for AStarDenseQueueEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy, Debug)]
struct DenseLaneEdge {
    target_slot: u32,
    kind: LaneLinkKind,
    opposite_direction: bool,
}

#[derive(Clone, Copy, Debug)]
struct DenseLaneNode {
    lane_id: LaneId,
    end_point: Vec3,
    total_length: f32,
    width: f32,
    closed: bool,
    direction: LaneDirection,
    edge_start: u32,
    edge_len: u32,
    tag_start: u32,
    tag_len: u32,
    tag_mask: u64,
}

impl DenseLaneNode {
    #[inline]
    fn is_open_directed(&self) -> bool {
        !self.closed && self.direction != LaneDirection::None
    }
}

#[inline]
fn lane_passes_tags(
    node: &DenseLaneNode,
    required_mask: u64,
    needs_slice_check: bool,
    required_tag_ids: &[u32],
    lane_tags: &[u32],
) -> bool {
    if (node.tag_mask & required_mask) != required_mask {
        return false;
    }
    if !needs_slice_check {
        return true;
    }
    let start = node.tag_start as usize;
    let tags = &lane_tags[start..start + node.tag_len as usize];
    required_tag_ids
        .iter()
        .all(|req| tags.binary_search(req).is_ok())
}

#[derive(Clone, Copy, Debug)]
struct AStarSlotState {
    epoch: u32,
    closed: bool,
    g_score: f32,
    parent_slot: u32,
    via_link: LaneLinkKind,
}

impl Default for AStarSlotState {
    fn default() -> Self {
        Self {
            epoch: 0,
            closed: false,
            g_score: f32::INFINITY,
            parent_slot: NO_LANE_SLOT,
            via_link: LaneLinkKind::Outgoing,
        }
    }
}

#[derive(Debug)]
struct ZoneGraphAStarScratch {
    dirty: bool,
    nodes: Vec<DenseLaneNode>,
    edges: Vec<DenseLaneEdge>,
    id_table_keys: Vec<u32>,
    id_table_vals: Vec<u32>,
    tag_ids: BTreeMap<String, u32>,
    lane_tags: Vec<u32>,
    required_tag_ids: Vec<u32>,
    slot_states: Vec<AStarSlotState>,
    open: BinaryHeap<AStarDenseQueueEntry>,
    search_epoch: u32,
}

impl Default for ZoneGraphAStarScratch {
    fn default() -> Self {
        Self {
            dirty: true,
            nodes: Vec::new(),
            edges: Vec::new(),
            id_table_keys: Vec::new(),
            id_table_vals: Vec::new(),
            tag_ids: BTreeMap::new(),
            lane_tags: Vec::new(),
            required_tag_ids: Vec::new(),
            slot_states: Vec::new(),
            open: BinaryHeap::new(),
            search_epoch: 0,
        }
    }
}

impl ZoneGraphAStarScratch {
    fn next_search_epoch(&mut self) -> u32 {
        self.search_epoch = self.search_epoch.wrapping_add(1);
        if self.search_epoch == 0 {
            for st in &mut self.slot_states {
                st.epoch = 0;
            }
            self.search_epoch = 1;
        }
        self.search_epoch
    }

    fn slot_of(&self, id: LaneId) -> Option<usize> {
        if self.id_table_vals.is_empty() {
            return None;
        }
        let mask = self.id_table_vals.len() - 1;
        let mut probe = hash_lane_id(id.0) & mask;
        loop {
            let val = self.id_table_vals[probe];
            if val == NO_LANE_SLOT {
                return None;
            }
            if self.id_table_keys[probe] == id.0 {
                return Some(val as usize);
            }
            probe = (probe + 1) & mask;
        }
    }

    fn rebuild_dense(&mut self, lanes: &BTreeMap<LaneId, ZoneLane>) {
        self.nodes.clear();
        self.edges.clear();
        self.lane_tags.clear();
        self.tag_ids.clear();

        let lane_count = lanes.len();
        let table_len = if lane_count == 0 {
            0
        } else {
            lane_count.saturating_mul(2).next_power_of_two().max(16)
        };
        self.id_table_keys.clear();
        self.id_table_vals.clear();
        if table_len > 0 {
            self.id_table_keys.resize(table_len, 0);
            self.id_table_vals.resize(table_len, NO_LANE_SLOT);
            let mask = table_len - 1;
            for (slot_idx, (&lane_id, _)) in lanes.iter().enumerate() {
                let mut probe = hash_lane_id(lane_id.0) & mask;
                while self.id_table_vals[probe] != NO_LANE_SLOT {
                    probe = (probe + 1) & mask;
                }
                self.id_table_keys[probe] = lane_id.0;
                self.id_table_vals[probe] = slot_idx as u32;
            }
        }

        self.nodes.reserve(lane_count);
        for (&lane_id, lane) in lanes {
            let edge_start = self.edges.len() as u32;
            for link in &lane.links {
                if let Some(target_slot) = self.slot_of(link.target_lane) {
                    self.edges.push(DenseLaneEdge {
                        target_slot: target_slot as u32,
                        kind: link.kind,
                        opposite_direction: link.opposite_direction,
                    });
                }
            }
            let edge_len = (self.edges.len() as u32) - edge_start;

            let tag_start_usize = self.lane_tags.len();
            let mut tag_mask = 0u64;
            for tag in &lane.tags {
                let tag_id = if let Some(&existing) = self.tag_ids.get(tag) {
                    existing
                } else {
                    let id = self.tag_ids.len() as u32;
                    self.tag_ids.insert(tag.clone(), id);
                    id
                };
                if tag_id < 64 {
                    tag_mask |= 1u64 << tag_id;
                }
                self.lane_tags.push(tag_id);
            }
            if self.lane_tags.len() - tag_start_usize > 1 {
                self.lane_tags[tag_start_usize..].sort_unstable();
            }
            let tag_len = (self.lane_tags.len() - tag_start_usize) as u32;

            self.nodes.push(DenseLaneNode {
                lane_id,
                end_point: lane.end_point(),
                total_length: sanitize_f32(lane.total_length(), 0.0).max(0.0),
                width: sanitize_f32(lane.width, 0.25).max(0.25),
                closed: lane.closed,
                direction: lane.direction,
                edge_start,
                edge_len,
                tag_start: tag_start_usize as u32,
                tag_len,
                tag_mask,
            });
        }

        self.slot_states
            .resize(lane_count, AStarSlotState::default());
        self.dirty = false;
    }
}

#[derive(Default)]
struct AStarScratchCell(std::sync::Mutex<ZoneGraphAStarScratch>);

impl AStarScratchCell {
    #[inline]
    fn mark_dirty(&mut self) {
        self.0
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .dirty = true;
    }
}

impl Clone for AStarScratchCell {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for AStarScratchCell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AStarScratchCell(..)")
    }
}

/// Multi-lane ZoneGraph topology supporting passing-lane queries and admissible A\* lane routing.
#[derive(Resource, Clone, Debug, Serialize, Deserialize)]
pub struct ZoneGraphTopology {
    lanes: BTreeMap<LaneId, ZoneLane>,
    /// Extra cost penalty applied when executing an adjacent lane change during [`Self::route_lanes`].
    pub lane_change_penalty: f32,
    #[serde(skip)]
    astar_scratch: AStarScratchCell,
}

impl PartialEq for ZoneGraphTopology {
    fn eq(&self, other: &Self) -> bool {
        self.lanes == other.lanes && self.lane_change_penalty == other.lane_change_penalty
    }
}

impl Default for ZoneGraphTopology {
    fn default() -> Self {
        Self::new()
    }
}

impl ZoneGraphTopology {
    pub fn new() -> Self {
        Self {
            lanes: BTreeMap::new(),
            lane_change_penalty: 2.5,
            astar_scratch: AStarScratchCell::default(),
        }
    }

    pub fn add_lane(&mut self, lane: ZoneLane) -> LaneId {
        let id = lane.id;
        self.lanes.insert(id, lane);
        self.astar_scratch.mark_dirty();
        id
    }

    /// Read-only view of all lanes indexed by [`LaneId`].
    ///
    /// Mutations must go through [`Self::add_lane`], [`Self::lane_mut`],
    /// [`Self::set_lane_closed`], or [`Self::connect_lanes`] so the internal
    /// dense A\* routing cache is always invalidated.
    pub fn lanes(&self) -> &BTreeMap<LaneId, ZoneLane> {
        &self.lanes
    }

    pub fn lane(&self, id: LaneId) -> Option<&ZoneLane> {
        self.lanes.get(&id)
    }

    pub fn lane_mut(&mut self, id: LaneId) -> Option<&mut ZoneLane> {
        let lane = self.lanes.get_mut(&id)?;
        self.astar_scratch.mark_dirty();
        Some(lane)
    }

    pub fn set_lane_closed(&mut self, id: LaneId, closed: bool) -> bool {
        if let Some(lane) = self.lanes.get_mut(&id) {
            if lane.closed != closed {
                lane.closed = closed;
                self.astar_scratch.mark_dirty();
            }
            true
        } else {
            false
        }
    }

    /// Adds a directed [`ZoneLaneLink`] from `from` to `to`.
    pub fn connect_lanes(
        &mut self,
        from: LaneId,
        to: LaneId,
        kind: LaneLinkKind,
        opposite_direction: bool,
    ) -> bool {
        if !self.lanes.contains_key(&to) {
            return false;
        }
        if let Some(src) = self.lanes.get_mut(&from) {
            src.links
                .push(ZoneLaneLink::new(to, kind).with_opposite_direction(opposite_direction));
            self.astar_scratch.mark_dirty();
            true
        } else {
            false
        }
    }

    /// Connects `from` -> `to` as `Outgoing` and `to` -> `from` as `Incoming`.
    pub fn connect_sequential(&mut self, from: LaneId, to: LaneId) -> bool {
        if !self.lanes.contains_key(&from) || !self.lanes.contains_key(&to) {
            return false;
        }
        self.connect_lanes(from, to, LaneLinkKind::Outgoing, false);
        self.connect_lanes(to, from, LaneLinkKind::Incoming, false);
        true
    }

    /// Connects two parallel lanes symmetrically (`left_lane -> right_lane` via `AdjacentRight`
    /// and `right_lane -> left_lane` via `AdjacentLeft`).
    pub fn connect_adjacent_lanes(
        &mut self,
        left_lane: LaneId,
        right_lane: LaneId,
        opposite_direction: bool,
    ) -> bool {
        if !self.lanes.contains_key(&left_lane) || !self.lanes.contains_key(&right_lane) {
            return false;
        }
        self.connect_lanes(
            left_lane,
            right_lane,
            LaneLinkKind::AdjacentRight,
            opposite_direction,
        );
        self.connect_lanes(
            right_lane,
            left_lane,
            LaneLinkKind::AdjacentLeft,
            opposite_direction,
        );
        true
    }

    /// Finds the nearest traversable lane to `world_pos` matching `required_tags`.
    pub fn find_nearest_lane(
        &self,
        world_pos: Vec3,
        required_tags: &[&str],
    ) -> Option<(LaneId, f32, Vec3)> {
        if !world_pos.is_finite() {
            return None;
        }
        let mut best: Option<(f32, LaneId, f32, Vec3)> = None;
        for (&id, lane) in &self.lanes {
            if !lane.is_traversable(required_tags) {
                continue;
            }
            let Some((along, dist_sq, closest)) = lane.nearest_point(world_pos) else {
                continue;
            };
            if !dist_sq.is_finite() || !along.is_finite() || !closest.is_finite() {
                continue;
            }
            let replace = match best {
                None => true,
                Some((best_sq, best_id, _, _)) => {
                    dist_sq.total_cmp(&best_sq).then_with(|| id.cmp(&best_id)) == Ordering::Less
                }
            };
            if replace {
                best = Some((dist_sq, id, along, closest));
            }
        }
        best.map(|(_, id, along, closest)| (id, along, closest))
    }

    /// Queries a valid same-direction adjacent lane for passing or lane-changing.
    ///
    /// Rejects closed lanes, `LaneDirection::None` medians, tag mismatches, and
    /// `opposite_direction` oncoming lanes. Orders `AdjacentLeft` vs. `AdjacentRight`
    /// according to `prefer_left`, then breaks ties by higher `speed_limit` and lower [`LaneId`].
    pub fn find_adjacent_passing_lane(
        &self,
        lane_id: LaneId,
        required_tags: &[&str],
        prefer_left: bool,
    ) -> Option<LaneId> {
        let lane = self.lanes.get(&lane_id)?;
        let mut best: Option<(u8, Reverse<u32>, LaneId)> = None;

        for link in &lane.links {
            if link.opposite_direction {
                continue;
            }
            let side_rank = match link.kind {
                LaneLinkKind::AdjacentLeft => {
                    if prefer_left {
                        0u8
                    } else {
                        1u8
                    }
                }
                LaneLinkKind::AdjacentRight => {
                    if prefer_left {
                        1u8
                    } else {
                        0u8
                    }
                }
                _ => continue,
            };

            let Some(dest) = self.lanes.get(&link.target_lane) else {
                continue;
            };
            if !dest.is_traversable(required_tags) {
                continue;
            }

            // Encode sanitized speed_limit descending deterministically via Reverse(f32::to_bits).
            let safe_speed = sanitize_f32(dest.speed_limit, 0.0).max(0.0);
            let key = (side_rank, Reverse(safe_speed.to_bits()), dest.id);
            let replace = match best {
                None => true,
                Some(cur) => key < cur,
            };
            if replace {
                best = Some(key);
            }
        }

        best.map(|(_, _, target)| target)
    }

    /// Computes the shortest valid lane path from `start_lane` to `goal_lane` using A\*.
    ///
    /// Upgrades UE 5.9's `FZoneGraphAStar` by supporting mid-route `AdjacentLeft` /
    /// `AdjacentRight` lane changes (when `allow_lane_changes == true` and `!opposite_direction`),
    /// `Merging`, `Splitting`, `Intersecting`, and `Outgoing` transitions, while gating out
    /// `closed` lanes, `Incoming`-only edges, and tag mismatches with an admissible Euclidean heuristic.
    pub fn route_lanes(
        &self,
        start_lane: LaneId,
        goal_lane: LaneId,
        required_tags: &[&str],
        allow_lane_changes: bool,
    ) -> Option<ZoneLaneRoute> {
        let mut guard = self
            .astar_scratch
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let scratch = &mut *guard;
        if scratch.dirty {
            scratch.rebuild_dense(&self.lanes);
        }

        let start_slot = scratch.slot_of(start_lane)?;
        let goal_slot = scratch.slot_of(goal_lane)?;

        let mut required_mask = 0u64;
        let mut needs_tag_slice_check = false;
        scratch.required_tag_ids.clear();
        for &req in required_tags {
            let Some(&tag_id) = scratch.tag_ids.get(req) else {
                return None;
            };
            if tag_id < 64 {
                required_mask |= 1u64 << tag_id;
            } else {
                needs_tag_slice_check = true;
                scratch.required_tag_ids.push(tag_id);
            }
        }

        let start_node = scratch.nodes[start_slot];
        let goal_node = scratch.nodes[goal_slot];
        if !start_node.is_open_directed()
            || !goal_node.is_open_directed()
            || !lane_passes_tags(
                &start_node,
                required_mask,
                needs_tag_slice_check,
                &scratch.required_tag_ids,
                &scratch.lane_tags,
            )
            || !lane_passes_tags(
                &goal_node,
                required_mask,
                needs_tag_slice_check,
                &scratch.required_tag_ids,
                &scratch.lane_tags,
            )
        {
            return None;
        }

        if start_slot == goal_slot {
            return Some(ZoneLaneRoute {
                lanes: vec![start_lane],
                steps: vec![ZoneLaneRouteStep {
                    lane_id: start_lane,
                    via_link: None,
                    cumulative_cost: 0.0,
                }],
                total_cost: 0.0,
            });
        }

        let start_anchor = start_node.end_point;
        let goal_anchor = goal_node.end_point;
        if !start_anchor.is_finite() || !goal_anchor.is_finite() {
            return None;
        }
        let initial_h = start_anchor.distance(goal_anchor);
        if !initial_h.is_finite() {
            return None;
        }
        let penalty = sanitize_f32(self.lane_change_penalty, 0.0).max(0.0);

        let epoch = scratch.next_search_epoch();
        scratch.open.clear();

        scratch.slot_states[start_slot] = AStarSlotState {
            epoch,
            closed: false,
            g_score: 0.0,
            parent_slot: NO_LANE_SLOT,
            via_link: LaneLinkKind::Outgoing,
        };
        scratch.open.push(AStarDenseQueueEntry {
            f_score: initial_h,
            g_score: 0.0,
            slot_idx: start_slot as u32,
        });

        while let Some(current) = scratch.open.pop() {
            let cur_slot = current.slot_idx as usize;
            if cur_slot == goal_slot {
                let mut rev_steps = Vec::new();
                let mut cursor = goal_slot;
                loop {
                    let st = scratch.slot_states[cursor];
                    let g = if st.epoch == epoch { st.g_score } else { 0.0 };
                    let (parent, via) = if st.epoch == epoch && st.parent_slot != NO_LANE_SLOT {
                        (Some(st.parent_slot as usize), Some(st.via_link))
                    } else {
                        (None, None)
                    };
                    let lane_id = scratch.nodes[cursor].lane_id;
                    rev_steps.push(ZoneLaneRouteStep {
                        lane_id,
                        via_link: via,
                        cumulative_cost: g,
                    });
                    if cursor == start_slot {
                        break;
                    }
                    cursor = parent?;
                }
                rev_steps.reverse();
                let lanes = rev_steps.iter().map(|s| s.lane_id).collect();
                return Some(ZoneLaneRoute {
                    lanes,
                    steps: rev_steps,
                    total_cost: current.g_score,
                });
            }

            let cur_state = &mut scratch.slot_states[cur_slot];
            if cur_state.epoch == epoch && cur_state.closed {
                continue;
            }
            cur_state.epoch = epoch;
            cur_state.closed = true;

            let cur_node = scratch.nodes[cur_slot];
            let cur_end = cur_node.end_point;
            if !cur_end.is_finite() {
                continue;
            }
            let edge_start = cur_node.edge_start as usize;
            let edge_end = edge_start + cur_node.edge_len as usize;

            for edge in &scratch.edges[edge_start..edge_end] {
                let traversable_link = match edge.kind {
                    LaneLinkKind::Outgoing
                    | LaneLinkKind::Merging
                    | LaneLinkKind::Splitting
                    | LaneLinkKind::Intersecting => true,
                    LaneLinkKind::AdjacentLeft | LaneLinkKind::AdjacentRight => {
                        allow_lane_changes && !edge.opposite_direction
                    }
                    LaneLinkKind::Incoming => false,
                };
                if !traversable_link {
                    continue;
                }

                let next_slot = edge.target_slot as usize;
                let prev_state = scratch.slot_states[next_slot];
                if prev_state.epoch == epoch && prev_state.closed {
                    continue;
                }
                let next_node = scratch.nodes[next_slot];
                if !next_node.is_open_directed()
                    || !lane_passes_tags(
                        &next_node,
                        required_mask,
                        needs_tag_slice_check,
                        &scratch.required_tag_ids,
                        &scratch.lane_tags,
                    )
                {
                    continue;
                }
                let next_end = next_node.end_point;
                if !next_end.is_finite() {
                    continue;
                }

                let anchor_dist = cur_end.distance(next_end);
                if !anchor_dist.is_finite() {
                    continue;
                }
                let step_cost = match edge.kind {
                    LaneLinkKind::AdjacentLeft | LaneLinkKind::AdjacentRight => {
                        let min_lateral = 0.5 * (cur_node.width + next_node.width);
                        anchor_dist.max(min_lateral) + penalty
                    }
                    _ => next_node.total_length.max(anchor_dist).max(0.01),
                };
                if !step_cost.is_finite() {
                    continue;
                }

                let tentative_g = current.g_score + step_cost;
                if !tentative_g.is_finite() {
                    continue;
                }
                let prev_best = if prev_state.epoch == epoch {
                    prev_state.g_score
                } else {
                    f32::INFINITY
                };
                if tentative_g < prev_best {
                    let h = if next_slot == goal_slot {
                        0.0
                    } else {
                        next_end.distance(goal_anchor)
                    };
                    let f = tentative_g + h;
                    if !h.is_finite() || !f.is_finite() {
                        continue;
                    }
                    scratch.slot_states[next_slot] = AStarSlotState {
                        epoch,
                        closed: false,
                        g_score: tentative_g,
                        parent_slot: cur_slot as u32,
                        via_link: edge.kind,
                    };
                    scratch.open.push(AStarDenseQueueEntry {
                        f_score: f,
                        g_score: tentative_g,
                        slot_idx: edge.target_slot,
                    });
                }
            }
        }

        None
    }

    /// Computes a canonical FNV-1a state digest over the lane graph topology and settings.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = fnv1a_init();
        h = mix_f32(h, self.lane_change_penalty);
        h = mix_usize(h, self.lanes.len());
        for (&lane_id, lane) in &self.lanes {
            h = mix_u32(h, lane_id.0);
            h = mix_u32(h, lane.zone_id);
            h = mix_usize(h, lane.points.len());
            for &pt in &lane.points {
                h = mix_vec3(h, pt);
            }
            h = mix_f32(h, lane.width);
            h = mix_f32(h, lane.speed_limit);
            h = mix_u8(
                h,
                match lane.direction {
                    LaneDirection::None => 0,
                    LaneDirection::Forward => 1,
                    LaneDirection::Backward => 2,
                },
            );
            h = mix_bool(h, lane.closed);
            h = mix_usize(h, lane.tags.len());
            for tag in &lane.tags {
                h = mix_str(h, tag);
            }
            h = mix_usize(h, lane.links.len());
            for link in &lane.links {
                h = mix_u32(h, link.target_lane.0);
                h = mix_u8(
                    h,
                    match link.kind {
                        LaneLinkKind::Outgoing => 0,
                        LaneLinkKind::Incoming => 1,
                        LaneLinkKind::AdjacentLeft => 2,
                        LaneLinkKind::AdjacentRight => 3,
                        LaneLinkKind::Merging => 4,
                        LaneLinkKind::Splitting => 5,
                        LaneLinkKind::Intersecting => 6,
                    },
                );
                h = mix_bool(h, link.opposite_direction);
                match link.source_distance {
                    Some(d) => {
                        h = mix_u8(h, 1);
                        h = mix_f32(h, d);
                    }
                    None => h = mix_u8(h, 0),
                }
                match link.target_distance {
                    Some(d) => {
                        h = mix_u8(h, 1);
                        h = mix_f32(h, d);
                    }
                    None => h = mix_u8(h, 0),
                }
            }
        }
        h
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blackboard::BlackboardValue;
    use crate::utility::ResponseCurve;

    fn build_combat_statetree() -> (StateTreeAsset, [StateNodeId; 7]) {
        let mut tree = StateTreeAsset::new("npc_combat", "Root");
        let root = tree.root;
        let combat = tree.add_child(root, "Combat").unwrap();
        let melee = tree.add_child(combat, "Melee").unwrap();
        let ranged = tree.add_child(combat, "Ranged").unwrap();
        let aim = tree.add_child(ranged, "Aim").unwrap();
        let reload = tree.add_child(ranged, "Reload").unwrap();
        let patrol = tree.add_child(root, "Patrol").unwrap();

        // Combat enters only when in_combat == true; otherwise falls through to Patrol.
        tree.node_mut(combat)
            .unwrap()
            .enter_conditions
            .push(WorldCondition::Equals {
                key: "in_combat".into(),
                value: BlackboardValue::Bool(true),
            });

        // Combat uses HighestUtility between Melee and Ranged.
        tree.node_mut(combat).unwrap().selection_behavior = SelectionBehavior::HighestUtility;
        tree.node_mut(melee)
            .unwrap()
            .considerations
            .push(Consideration {
                blackboard_key: "melee_score".into(),
                min_input: 0.0,
                max_input: 1.0,
                curve: ResponseCurve::Linear {
                    slope: 1.0,
                    intercept: 0.0,
                },
                invert: false,
            });
        tree.node_mut(ranged)
            .unwrap()
            .considerations
            .push(Consideration {
                blackboard_key: "ranged_score".into(),
                min_input: 0.0,
                max_input: 1.0,
                curve: ResponseCurve::Linear {
                    slope: 1.0,
                    intercept: 0.0,
                },
                invert: false,
            });

        // Counter effects on enter/exit to prove zero re-entry churn on shared ancestors!
        tree.node_mut(root)
            .unwrap()
            .on_enter_effects
            .push(WorldEffect::AddInt {
                key: "root_enters".into(),
                delta: 1,
            });
        tree.node_mut(combat)
            .unwrap()
            .on_enter_effects
            .push(WorldEffect::AddInt {
                key: "combat_enters".into(),
                delta: 1,
            });
        tree.node_mut(ranged)
            .unwrap()
            .on_enter_effects
            .push(WorldEffect::AddInt {
                key: "ranged_enters".into(),
                delta: 1,
            });
        tree.node_mut(aim)
            .unwrap()
            .on_enter_effects
            .push(WorldEffect::AddInt {
                key: "aim_enters".into(),
                delta: 1,
            });
        tree.node_mut(aim)
            .unwrap()
            .on_exit_effects
            .push(WorldEffect::AddInt {
                key: "aim_exits".into(),
                delta: 1,
            });
        tree.node_mut(reload)
            .unwrap()
            .on_enter_effects
            .push(WorldEffect::AddInt {
                key: "reload_enters".into(),
                delta: 1,
            });

        // Aim -> Reload on out_of_ammo event; Reload -> Aim on OnStateCompleted;
        // Ranged -> Melee on OnStateFailed; Combat -> Patrol on tick when in_combat == false.
        tree.node_mut(aim)
            .unwrap()
            .transitions
            .push(StateTransition::to_state(
                StateTransitionTrigger::OnEvent("out_of_ammo".into()),
                reload,
            ));
        tree.node_mut(reload)
            .unwrap()
            .transitions
            .push(StateTransition::to_state(
                StateTransitionTrigger::OnStateCompleted,
                aim,
            ));
        tree.node_mut(ranged)
            .unwrap()
            .transitions
            .push(StateTransition::to_state(
                StateTransitionTrigger::OnStateFailed,
                melee,
            ));
        tree.node_mut(combat).unwrap().transitions.push(
            StateTransition::to_state(StateTransitionTrigger::OnTickCondition, patrol)
                .with_condition(WorldCondition::Equals {
                    key: "in_combat".into(),
                    value: BlackboardValue::Bool(false),
                })
                .with_priority(TransitionPriority::High),
        );

        (tree, [root, combat, melee, ranged, aim, reload, patrol])
    }

    #[test]
    fn statetree_shared_ancestor_diffing_event_and_completion_transitions() {
        let (tree, [root, combat, melee, ranged, aim, reload, patrol]) = build_combat_statetree();
        let mut bb = Blackboard::new();
        bb.set_bool("in_combat", true);
        bb.set_float("melee_score", 0.2);
        bb.set_float("ranged_score", 0.9);

        let mut inst = StateTreeInstance::new();
        let start = inst.start(&tree, &mut bb).unwrap();
        assert_eq!(start.entered_states, vec![root, combat, ranged, aim]);
        assert!(start.exited_states.is_empty());
        assert_eq!(inst.active_path, vec![root, combat, ranged, aim]);

        // Tick twice so shared ancestors accumulate ticks.
        inst.step_tick(&tree, &mut bb).unwrap();
        inst.step_tick(&tree, &mut bb).unwrap();
        assert_eq!(inst.state_elapsed_ticks(combat), Some(2));
        assert_eq!(inst.state_elapsed_ticks(ranged), Some(2));

        // Event triggers Aim -> Reload. Shared ancestors [Root, Combat, Ranged] MUST NOT exit or re-enter!
        inst.send_event("out_of_ammo");
        let reload_step = inst.step_tick(&tree, &mut bb).unwrap();
        assert_eq!(reload_step.exited_states, vec![aim]);
        assert_eq!(reload_step.entered_states, vec![reload]);
        assert_eq!(reload_step.sustained_states, vec![root, combat, ranged]);
        assert_eq!(bb.get_int("root_enters"), Some(1));
        assert_eq!(bb.get_int("combat_enters"), Some(1));
        assert_eq!(bb.get_int("ranged_enters"), Some(1));
        assert_eq!(bb.get_int("aim_exits"), Some(1));
        assert_eq!(bb.get_int("reload_enters"), Some(1));
        // Shared ancestor tick counters kept intact!
        assert_eq!(inst.state_elapsed_ticks(combat), Some(3));
        assert_eq!(inst.state_elapsed_ticks(ranged), Some(3));

        // Complete Reload -> transitions back to Aim without churning Ranged/Combat/Root.
        inst.complete_active_state(StateRunStatus::Succeeded);
        let back_to_aim = inst.step_tick(&tree, &mut bb).unwrap();
        assert_eq!(back_to_aim.exited_states, vec![reload]);
        assert_eq!(back_to_aim.entered_states, vec![aim]);
        assert_eq!(back_to_aim.sustained_states, vec![root, combat, ranged]);
        assert_eq!(bb.get_int("combat_enters"), Some(1));
        assert_eq!(bb.get_int("aim_enters"), Some(2));

        // Fail Aim without a leaf OnStateFailed handler -> bubbles up to Ranged::OnStateFailed -> Melee!
        // Notice bottom-up exit: [Aim, Ranged] (leaving Combat and Root intact!).
        inst.complete_active_state(StateRunStatus::Failed);
        let fail_step = inst.step_tick(&tree, &mut bb).unwrap();
        assert_eq!(fail_step.exited_states, vec![aim, ranged]);
        assert_eq!(fail_step.entered_states, vec![melee]);
        assert_eq!(fail_step.sustained_states, vec![root, combat]);
        assert_eq!(bb.get_int("combat_enters"), Some(1));

        // Tick condition on parent Combat interrupts Melee -> Patrol (bottom-up exit [Melee, Combat]).
        bb.set_bool("in_combat", false);
        let exit_combat = inst.step_tick(&tree, &mut bb).unwrap();
        assert_eq!(exit_combat.exited_states, vec![melee, combat]);
        assert_eq!(exit_combat.entered_states, vec![patrol]);
        assert_eq!(exit_combat.sustained_states, vec![root]);
    }

    #[test]
    fn statetree_utility_fallback_and_delayed_transition() {
        let mut tree = StateTreeAsset::new("utility_tree", "Root");
        let root = tree.root;
        tree.node_mut(root).unwrap().selection_behavior = SelectionBehavior::HighestUtility;

        let locked_high = tree.add_child(root, "LockedHigh").unwrap();
        tree.node_mut(locked_high).unwrap().utility_weight = 10.0;
        tree.node_mut(locked_high)
            .unwrap()
            .enter_conditions
            .push(WorldCondition::Equals {
                key: "has_key".into(),
                value: BlackboardValue::Bool(true),
            });

        let fallback = tree.add_child(root, "FallbackMid").unwrap();
        tree.node_mut(fallback).unwrap().utility_weight = 3.0;

        let done = tree.add_child(root, "Done").unwrap();
        tree.node_mut(fallback).unwrap().transitions.push(
            StateTransition::to_state(StateTransitionTrigger::OnTickCondition, done)
                .with_condition(WorldCondition::Equals {
                    key: "advance".into(),
                    value: BlackboardValue::Bool(true),
                })
                .with_delay_ticks(2),
        );

        let mut bb = Blackboard::new();
        bb.set_bool("has_key", false);
        bb.set_bool("advance", false);

        let mut inst = StateTreeInstance::new();
        inst.start(&tree, &mut bb).unwrap();
        // LockedHigh fails enter_condition -> falls back cleanly to FallbackMid.
        assert_eq!(inst.active_leaf(), Some(fallback));

        // Arm 2-tick delayed transition.
        bb.set_bool("advance", true);
        inst.step_tick(&tree, &mut bb).unwrap();
        assert_eq!(inst.active_leaf(), Some(fallback));
        inst.step_tick(&tree, &mut bb).unwrap();
        assert_eq!(inst.active_leaf(), Some(fallback));
        let final_step = inst.step_tick(&tree, &mut bb).unwrap();
        assert_eq!(final_step.exited_states, vec![fallback]);
        assert_eq!(final_step.entered_states, vec![done]);
    }

    #[test]
    fn smartobject_atomic_claim_contention_expiry_and_use_completion() {
        let mut registry = SmartObjectRegistry::new();

        // 2-seat park bench and 1-slot forging anvil.
        let bench_def = SmartObjectDef::new("park_bench")
            .with_activity_tag("sit")
            .with_activity_tag("rest")
            .with_slot(
                SmartObjectSlotTemplate::new("LeftSeat", "bench_seat", Vec3::new(-0.5, 0.0, 0.4))
                    .with_reservation_ttl_ticks(3),
            )
            .with_slot(
                SmartObjectSlotTemplate::new("RightSeat", "bench_seat", Vec3::new(0.5, 0.0, 0.4))
                    .with_reservation_ttl_ticks(3),
            );

        let anvil_def = SmartObjectDef::new("forging_anvil")
            .with_activity_tag("craft")
            .with_required_user_tag("blacksmith")
            .with_slot(
                SmartObjectSlotTemplate::new("SmithSpot", "anvil_work", Vec3::new(0.0, 0.0, -1.0))
                    .with_activity_tag("forge")
                    .with_reservation_ttl_ticks(10),
            );

        registry.register_definition(bench_def);
        registry.register_definition(anvil_def);

        let bench_id = registry
            .spawn_object("park_bench", Vec3::new(10.0, 0.0, 0.0), Quat::IDENTITY)
            .unwrap();
        let anvil_id = registry
            .spawn_object("forging_anvil", Vec3::new(2.0, 0.0, 0.0), Quat::IDENTITY)
            .unwrap();

        // Multi-agent contention on 2-slot bench: 3 agents race atomically; 3rd gets None!
        let c1 = registry
            .find_and_claim_slot(EntityId(1), Vec3::new(9.0, 0.0, 0.0), "sit")
            .expect("agent 1 claims left seat");
        let c2 = registry
            .find_and_claim_slot(EntityId(2), Vec3::new(11.0, 0.0, 0.0), "sit")
            .expect("agent 2 claims right seat");
        assert_ne!(c1.slot_index, c2.slot_index);
        assert_eq!(c1.object_id, bench_id);
        assert_eq!(c2.object_id, bench_id);
        assert_eq!(
            registry.find_and_claim_slot(EntityId(3), Vec3::new(10.0, 0.0, 0.0), "sit"),
            None
        );

        // Agent 1 arrives and enters Occupied state; Agent 2 stalls and its reservation expires at tick 3!
        let (entry_pos, _) = registry.begin_use_slot(c1).unwrap();
        assert!((entry_pos - Vec3::new(9.5, 0.0, 0.4)).length() < 1e-4);

        assert!(registry.step_tick().is_empty()); // tick 1
        assert!(registry.step_tick().is_empty()); // tick 2
        let expired = registry.step_tick(); // tick 3 -> c2 expires, c1 (Occupied) stays valid!
        assert_eq!(expired, vec![c2]);

        // Stale claim c2 can no longer be used (ABA protection).
        assert_eq!(
            registry.use_slot(c2),
            Err(SmartObjectError::InvalidClaimHandle(c2))
        );

        // Agent 3 can now atomically claim the freed slot.
        let c3 = registry
            .find_and_claim_slot(EntityId(3), Vec3::new(11.0, 0.0, 0.0), "sit")
            .expect("agent 3 takes expired seat");
        assert_eq!(c3.slot_index, c2.slot_index);
        assert_ne!(c3.claim_generation, c2.claim_generation);

        // Agent 1 finishes using slot via use_slot completion, freeing slot 0.
        let outcome = registry.use_slot(c1).unwrap();
        assert_eq!(outcome.slot_kind, "bench_seat");
        assert_eq!(outcome.agent_id, EntityId(1));
        assert_eq!(
            registry.objects[&bench_id].slots[c1.slot_index].state,
            SmartObjectSlotState::Free
        );

        // Interruption cleanup releases Agent 3's claim.
        assert_eq!(registry.release_agent_claims(EntityId(3)), 1);
        assert_eq!(
            registry.objects[&bench_id].slots[c3.slot_index].state,
            SmartObjectSlotState::Free
        );

        // Required user tag gating on anvil: civilian rejected, blacksmith accepted.
        let civilian_try = registry.find_and_claim_slot_filtered(&SmartObjectClaimQuery {
            agent_id: EntityId(4),
            query_pos: Vec3::ZERO,
            required_tags: vec!["forge".into()],
            user_tags: BTreeSet::new(),
            max_distance: None,
            priority: ClaimPriority::Normal,
            reservation_ttl_ticks: None,
        });
        assert_eq!(civilian_try, None);

        let smith_claim = registry
            .find_and_claim_slot_filtered(&SmartObjectClaimQuery {
                agent_id: EntityId(5),
                query_pos: Vec3::ZERO,
                required_tags: vec!["forge".into()],
                user_tags: BTreeSet::from(["blacksmith".into()]),
                max_distance: None,
                priority: ClaimPriority::Normal,
                reservation_ttl_ticks: None,
            })
            .unwrap();
        assert_eq!(smith_claim.object_id, anvil_id);
    }

    #[test]
    fn zonegraph_adjacent_passing_lane_and_astar_routing() {
        let mut graph = ZoneGraphTopology::new();

        // 2-lane highway segment A (lanes 1=slow right, 2=fast left, 3=oncoming left)
        // connecting into intersection / exit segment B (lane 4 from lane 2, longer detour 5 from lane 1)
        // and final destination lane 6.
        let l1 = graph.add_lane(
            ZoneLane::new(
                LaneId(1),
                1,
                vec![Vec3::new(0.0, 0.0, 3.5), Vec3::new(50.0, 0.0, 3.5)],
                3.5,
                15.0,
            )
            .with_tag("vehicle"),
        );
        let l2 = graph.add_lane(
            ZoneLane::new(
                LaneId(2),
                1,
                vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(50.0, 0.0, 0.0)],
                3.5,
                25.0,
            )
            .with_tag("vehicle")
            .with_tag("passing"),
        );
        let l3_oncoming = graph.add_lane(
            ZoneLane::new(
                LaneId(3),
                1,
                vec![Vec3::new(50.0, 0.0, -3.5), Vec3::new(0.0, 0.0, -3.5)],
                3.5,
                25.0,
            )
            .with_tag("vehicle"),
        );
        let l4_direct = graph.add_lane(
            ZoneLane::new(
                LaneId(4),
                2,
                vec![Vec3::new(50.0, 0.0, 0.0), Vec3::new(80.0, 0.0, 0.0)],
                3.5,
                20.0,
            )
            .with_tag("vehicle"),
        );
        let l5_detour = graph.add_lane(
            ZoneLane::new(
                LaneId(5),
                3,
                vec![
                    Vec3::new(50.0, 0.0, 3.5),
                    Vec3::new(65.0, 0.0, 40.0),
                    Vec3::new(80.0, 0.0, 0.0),
                ],
                3.5,
                12.0,
            )
            .with_tag("vehicle"),
        );
        let l6_goal = graph.add_lane(
            ZoneLane::new(
                LaneId(6),
                4,
                vec![Vec3::new(80.0, 0.0, 0.0), Vec3::new(120.0, 0.0, 0.0)],
                3.5,
                20.0,
            )
            .with_tag("vehicle"),
        );

        // Adjacent links: l2 is left of l1 (same direction); l3 is left of l2 (opposite direction!).
        assert!(graph.connect_adjacent_lanes(l2, l1, false));
        assert!(graph.connect_adjacent_lanes(l3_oncoming, l2, true));

        // Sequential highway exits.
        assert!(graph.connect_sequential(l2, l4_direct));
        assert!(graph.connect_sequential(l4_direct, l6_goal));
        assert!(graph.connect_sequential(l1, l5_detour));
        assert!(graph.connect_sequential(l5_detour, l6_goal));

        // Passing lane queries:
        // From l1 (right lane), left passing lane is l2.
        assert_eq!(
            graph.find_adjacent_passing_lane(l1, &["vehicle"], true),
            Some(l2)
        );
        // From l2 (fast lane), oncoming l3 MUST NOT be returned as a passing lane!
        assert_eq!(
            graph.find_adjacent_passing_lane(l2, &["vehicle", "passing"], true),
            None
        );
        // Right lane change from l2 -> l1 works when not requiring "passing" tag.
        assert_eq!(
            graph.find_adjacent_passing_lane(l2, &["vehicle"], false),
            Some(l1)
        );

        // A* route from l1 to l6_goal:
        // With lane changes enabled, shortest path shifts l1 -> l2 -> l4_direct -> l6_goal!
        let route_with_lc = graph.route_lanes(l1, l6_goal, &["vehicle"], true).unwrap();
        assert_eq!(route_with_lc.lanes, vec![l1, l2, l4_direct, l6_goal]);
        assert_eq!(
            route_with_lc.steps[1].via_link,
            Some(LaneLinkKind::AdjacentLeft)
        );

        // Without lane changes, A* must take the longer l1 -> l5_detour -> l6_goal route.
        let route_no_lc = graph.route_lanes(l1, l6_goal, &["vehicle"], false).unwrap();
        assert_eq!(route_no_lc.lanes, vec![l1, l5_detour, l6_goal]);
        assert!(route_with_lc.total_cost < route_no_lc.total_cost);

        // Closing l4_direct dynamically reroutes even with lane changes enabled.
        assert!(graph.set_lane_closed(l4_direct, true));
        let reroute = graph.route_lanes(l1, l6_goal, &["vehicle"], true).unwrap();
        assert_eq!(reroute.lanes, vec![l1, l5_detour, l6_goal]);
    }

    #[test]
    fn statetree_first_valid_backtracking_self_loop_and_failed_transition_safety() {
        let mut tree = StateTreeAsset::new("bt_hfsm", "Root");
        let root = tree.root;
        let group_a = tree.add_child(root, "GroupA").unwrap();
        let locked_leaf = tree.add_child(group_a, "LockedLeaf").unwrap();
        tree.node_mut(locked_leaf)
            .unwrap()
            .enter_conditions
            .push(WorldCondition::Equals {
                key: "allow_a".into(),
                value: BlackboardValue::Bool(true),
            });

        let group_b = tree.add_child(root, "GroupB").unwrap();
        let work_leaf = tree.add_child(group_b, "WorkLeaf").unwrap();
        tree.node_mut(work_leaf).unwrap().auto_complete_ticks = Some(2);
        tree.node_mut(work_leaf)
            .unwrap()
            .on_enter_effects
            .push(WorldEffect::AddInt {
                key: "work_runs".into(),
                delta: 1,
            });
        tree.node_mut(group_b)
            .unwrap()
            .on_enter_effects
            .push(WorldEffect::AddInt {
                key: "group_b_enters".into(),
                delta: 1,
            });

        // Self-loop on WorkLeaf completion; event "try_a" attempts locked_leaf (must NOT tear down WorkLeaf if locked);
        // event "finish_tree" completes entire tree with Succeeded.
        tree.node_mut(work_leaf)
            .unwrap()
            .transitions
            .push(StateTransition::to_state(
                StateTransitionTrigger::OnStateCompleted,
                work_leaf,
            ));
        tree.node_mut(work_leaf)
            .unwrap()
            .transitions
            .push(StateTransition::to_state(
                StateTransitionTrigger::OnEvent("try_a".into()),
                locked_leaf,
            ));
        tree.node_mut(root)
            .unwrap()
            .transitions
            .push(StateTransition::to_outcome(
                StateTransitionTrigger::OnEvent("finish_tree".into()),
                true,
            ));

        let mut bb = Blackboard::new();
        bb.set_bool("allow_a", false);

        let mut inst = StateTreeInstance::new();
        // FirstValid tries GroupA -> LockedLeaf fails -> backtracks cleanly to GroupB -> WorkLeaf!
        let start = inst.start(&tree, &mut bb).unwrap();
        assert_eq!(start.entered_states, vec![root, group_b, work_leaf]);

        // Failed transition target selection MUST preserve active state without teardown!
        inst.send_event("try_a");
        let noop_step = inst.step_tick(&tree, &mut bb).unwrap();
        assert!(noop_step.exited_states.is_empty());
        assert!(noop_step.entered_states.is_empty());
        assert_eq!(inst.active_leaf(), Some(work_leaf));

        // Tick 2 triggers auto_complete_ticks=2 -> self-loop re-enters WorkLeaf without churning GroupB/Root.
        let loop_step = inst.step_tick(&tree, &mut bb).unwrap();
        assert_eq!(loop_step.exited_states, vec![work_leaf]);
        assert_eq!(loop_step.entered_states, vec![work_leaf]);
        assert_eq!(loop_step.sustained_states, vec![root, group_b]);
        assert_eq!(bb.get_int("work_runs"), Some(2));
        assert_eq!(bb.get_int("group_b_enters"), Some(1));

        // Event completes tree with Succeeded and exits bottom-up.
        inst.send_event("finish_tree");
        let finish_step = inst.step_tick(&tree, &mut bb).unwrap();
        assert_eq!(finish_step.run_status, StateRunStatus::Succeeded);
        assert_eq!(finish_step.exited_states, vec![work_leaf, group_b, root]);

        // Verify Serialize + Deserialize bounds and deterministic stop() teardown.
        fn assert_serde<T: Serialize + for<'de> Deserialize<'de>>() {}
        assert_serde::<StateTreeAsset>();
        assert_serde::<StateTreeInstance>();
        assert_serde::<SmartObjectRegistry>();
        assert_serde::<ZoneGraphTopology>();

        let mut inst_stop = StateTreeInstance::new();
        let mut bb_stop = Blackboard::new();
        bb_stop.set_bool("allow_a", false);
        inst_stop.start(&tree, &mut bb_stop).unwrap();
        let stopped = inst_stop.stop(&tree, &mut bb_stop);
        assert_eq!(stopped.run_status, StateRunStatus::Stopped);
        assert_eq!(stopped.exited_states, vec![work_leaf, group_b, root]);
        assert!(inst_stop.active_path.is_empty());
    }

    #[test]
    fn smartobject_priority_preemption_rotated_transform_and_override_tags() {
        let mut registry = SmartObjectRegistry::new();

        let arcade_def = SmartObjectDef::new("arcade_cabinet")
            .with_activity_tag("play_generic")
            .with_tag_merging_policy(TagMergingPolicy::Override)
            .with_slot(
                SmartObjectSlotTemplate::new("P1", "arcade_p1", Vec3::new(0.0, 0.0, 1.0))
                    .with_activity_tag("arcade_play")
                    .with_entry_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2)),
            );

        // Rotate cabinet 90 degrees around Y: local +Z offset maps to +X in world space.
        let rot_90 = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let obj_id = registry.register_object(&arcade_def, Vec3::new(5.0, 0.0, 2.0), rot_90);

        // Override policy hides parent "play_generic" on P1 because P1 defines non-empty activity_tags.
        assert_eq!(
            registry.find_and_claim_slot(EntityId(1), Vec3::ZERO, "play_generic"),
            None
        );

        // Low priority agent claims P1.
        let low_claim = registry
            .find_and_claim_slot_filtered(&SmartObjectClaimQuery {
                agent_id: EntityId(10),
                query_pos: Vec3::ZERO,
                required_tags: vec!["arcade_play".into()],
                user_tags: BTreeSet::new(),
                max_distance: None,
                priority: ClaimPriority::Low,
                reservation_ttl_ticks: None,
            })
            .unwrap();

        // High priority agent preempts Low priority Claimed reservation!
        let high_claim = registry
            .find_and_claim_slot_filtered(&SmartObjectClaimQuery {
                agent_id: EntityId(20),
                query_pos: Vec3::ZERO,
                required_tags: vec!["arcade_play".into()],
                user_tags: BTreeSet::new(),
                max_distance: None,
                priority: ClaimPriority::High,
                reservation_ttl_ticks: None,
            })
            .unwrap();
        assert_eq!(high_claim.object_id, obj_id);
        assert!(!registry.release_slot(low_claim));

        // High priority agent begins using -> Occupied cannot be preempted even by High priority.
        let (world_pos, _) = registry.begin_use_slot(high_claim).unwrap();
        assert!((world_pos - Vec3::new(6.0, 0.0, 2.0)).length() < 1e-4);

        let blocked = registry.find_and_claim_slot_filtered(&SmartObjectClaimQuery {
            agent_id: EntityId(30),
            query_pos: Vec3::ZERO,
            required_tags: vec!["arcade_play".into()],
            user_tags: BTreeSet::new(),
            max_distance: None,
            priority: ClaimPriority::High,
            reservation_ttl_ticks: None,
        });
        assert_eq!(blocked, None);
    }

    #[test]
    fn zonegraph_mid_route_multihop_lane_change_merge_split_and_3d_queries() {
        let mut graph = ZoneGraphTopology::new();

        // Entry lane -> 3-lane highway middle zone (right, center, left) -> split ramp -> goal.
        // Mid-route right -> center -> left tests multi-hop non-start/non-end adjacent routing!
        let entry = graph.add_lane(
            ZoneLane::new(
                LaneId(10),
                1,
                vec![Vec3::new(0.0, 0.0, 7.0), Vec3::new(20.0, 0.0, 7.0)],
                3.5,
                20.0,
            )
            .with_tag("ped_or_car"),
        );
        let mid_right = graph.add_lane(
            ZoneLane::new(
                LaneId(11),
                2,
                vec![Vec3::new(20.0, 0.0, 7.0), Vec3::new(70.0, 5.0, 7.0)],
                3.5,
                20.0,
            )
            .with_tag("ped_or_car"),
        );
        let mid_center = graph.add_lane(
            ZoneLane::new(
                LaneId(12),
                2,
                vec![Vec3::new(20.0, 0.0, 3.5), Vec3::new(70.0, 5.0, 3.5)],
                3.5,
                25.0,
            )
            .with_tag("ped_or_car"),
        );
        let mid_left = graph.add_lane(
            ZoneLane::new(
                LaneId(13),
                2,
                vec![Vec3::new(20.0, 0.0, 0.0), Vec3::new(70.0, 5.0, 0.0)],
                3.5,
                30.0,
            )
            .with_tag("ped_or_car"),
        );
        let ramp_split = graph.add_lane(
            ZoneLane::new(
                LaneId(14),
                3,
                vec![Vec3::new(70.0, 5.0, 0.0), Vec3::new(90.0, 5.0, -5.0)],
                3.5,
                20.0,
            )
            .with_tag("ped_or_car"),
        );
        let merge_goal = graph.add_lane(
            ZoneLane::new(
                LaneId(15),
                4,
                vec![Vec3::new(90.0, 5.0, -5.0), Vec3::new(110.0, 5.0, -5.0)],
                3.5,
                20.0,
            )
            .with_tag("ped_or_car"),
        );

        assert!(graph.connect_sequential(entry, mid_right));
        assert!(graph.connect_adjacent_lanes(mid_center, mid_right, false));
        assert!(graph.connect_adjacent_lanes(mid_left, mid_center, false));
        assert!(graph.connect_lanes(mid_left, ramp_split, LaneLinkKind::Splitting, false));
        assert!(graph.connect_lanes(ramp_split, merge_goal, LaneLinkKind::Merging, false));
        // Add an Incoming link back to entry; reverse traversal MUST NOT be allowed.
        assert!(graph.connect_lanes(entry, merge_goal, LaneLinkKind::Incoming, false));

        let route = graph
            .route_lanes(entry, merge_goal, &["ped_or_car"], true)
            .expect("multi-hop mid-route lane change path should succeed");
        assert_eq!(
            route.lanes,
            vec![
                entry, mid_right, mid_center, mid_left, ramp_split, merge_goal
            ]
        );
        assert_eq!(route.steps[2].via_link, Some(LaneLinkKind::AdjacentLeft));
        assert_eq!(route.steps[3].via_link, Some(LaneLinkKind::AdjacentLeft));
        assert_eq!(route.steps[4].via_link, Some(LaneLinkKind::Splitting));
        assert_eq!(route.steps[5].via_link, Some(LaneLinkKind::Merging));

        // Incoming-only reverse routing from merge_goal to entry must return None.
        assert_eq!(
            graph.route_lanes(merge_goal, entry, &["ped_or_car"], true),
            None
        );

        // 3D nearest lane + midpoint sampling on ramp_split.
        let (nearest, along, _) = graph
            .find_nearest_lane(Vec3::new(80.0, 5.0, -2.5), &["ped_or_car"])
            .unwrap();
        assert_eq!(nearest, ramp_split);
        let (sample_pos, _) = graph
            .lane(ramp_split)
            .unwrap()
            .sample_at_distance(along)
            .unwrap();
        assert!((sample_pos - Vec3::new(80.0, 5.0, -2.5)).length() < 1e-3);
    }
}

#[cfg(test)]
mod wave6_tests {
    use super::*;
    use crate::blackboard::BlackboardValue;

    #[derive(Clone, Copy, PartialEq)]
    struct OracleQueueEntry {
        f_score: f32,
        g_score: f32,
        lane_id: LaneId,
    }

    impl Eq for OracleQueueEntry {}

    impl Ord for OracleQueueEntry {
        fn cmp(&self, other: &Self) -> Ordering {
            other
                .f_score
                .total_cmp(&self.f_score)
                .then_with(|| other.g_score.total_cmp(&self.g_score))
                .then_with(|| other.lane_id.cmp(&self.lane_id))
        }
    }

    impl PartialOrd for OracleQueueEntry {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    fn oracle_route_lanes(
        graph: &ZoneGraphTopology,
        start_lane: LaneId,
        goal_lane: LaneId,
        required_tags: &[&str],
        allow_lane_changes: bool,
    ) -> Option<ZoneLaneRoute> {
        let start = graph.lanes.get(&start_lane)?;
        let goal = graph.lanes.get(&goal_lane)?;
        if !start.is_traversable(required_tags) || !goal.is_traversable(required_tags) {
            return None;
        }
        if start_lane == goal_lane {
            return Some(ZoneLaneRoute {
                lanes: vec![start_lane],
                steps: vec![ZoneLaneRouteStep {
                    lane_id: start_lane,
                    via_link: None,
                    cumulative_cost: 0.0,
                }],
                total_cost: 0.0,
            });
        }
        let start_anchor = start.end_point();
        let goal_anchor = goal.end_point();
        if !start_anchor.is_finite() || !goal_anchor.is_finite() {
            return None;
        }
        let initial_h = start_anchor.distance(goal_anchor);
        if !initial_h.is_finite() {
            return None;
        }
        let penalty = sanitize_f32(graph.lane_change_penalty, 0.0).max(0.0);

        let mut g_scores: BTreeMap<LaneId, f32> = BTreeMap::new();
        let mut came_from: BTreeMap<LaneId, (LaneId, LaneLinkKind)> = BTreeMap::new();
        let mut closed_set: BTreeSet<LaneId> = BTreeSet::new();
        let mut open = BinaryHeap::new();
        g_scores.insert(start_lane, 0.0);
        open.push(OracleQueueEntry {
            f_score: initial_h,
            g_score: 0.0,
            lane_id: start_lane,
        });

        while let Some(current) = open.pop() {
            if current.lane_id == goal_lane {
                let mut rev_steps = Vec::new();
                let mut cursor = goal_lane;
                loop {
                    let g = g_scores.get(&cursor).copied().unwrap_or(0.0);
                    let via = came_from.get(&cursor).map(|(_, kind)| *kind);
                    rev_steps.push(ZoneLaneRouteStep {
                        lane_id: cursor,
                        via_link: via,
                        cumulative_cost: g,
                    });
                    if cursor == start_lane {
                        break;
                    }
                    cursor = came_from.get(&cursor)?.0;
                }
                rev_steps.reverse();
                let lanes = rev_steps.iter().map(|s| s.lane_id).collect();
                return Some(ZoneLaneRoute {
                    lanes,
                    steps: rev_steps,
                    total_cost: current.g_score,
                });
            }
            if !closed_set.insert(current.lane_id) {
                continue;
            }
            let Some(cur_lane) = graph.lanes.get(&current.lane_id) else {
                continue;
            };
            let cur_end = cur_lane.end_point();
            if !cur_end.is_finite() {
                continue;
            }
            for link in &cur_lane.links {
                let ok = match link.kind {
                    LaneLinkKind::Outgoing
                    | LaneLinkKind::Merging
                    | LaneLinkKind::Splitting
                    | LaneLinkKind::Intersecting => true,
                    LaneLinkKind::AdjacentLeft | LaneLinkKind::AdjacentRight => {
                        allow_lane_changes && !link.opposite_direction
                    }
                    LaneLinkKind::Incoming => false,
                };
                if !ok {
                    continue;
                }
                let next_id = link.target_lane;
                if closed_set.contains(&next_id) {
                    continue;
                }
                let Some(next_lane) = graph.lanes.get(&next_id) else {
                    continue;
                };
                if !next_lane.is_traversable(required_tags) {
                    continue;
                }
                let next_end = next_lane.end_point();
                if !next_end.is_finite() {
                    continue;
                }
                let anchor_dist = cur_end.distance(next_end);
                if !anchor_dist.is_finite() {
                    continue;
                }
                let step_cost = match link.kind {
                    LaneLinkKind::AdjacentLeft | LaneLinkKind::AdjacentRight => {
                        let cur_w = sanitize_f32(cur_lane.width, 0.25).max(0.25);
                        let next_w = sanitize_f32(next_lane.width, 0.25).max(0.25);
                        anchor_dist.max(0.5 * (cur_w + next_w)) + penalty
                    }
                    _ => sanitize_f32(next_lane.total_length(), 0.0)
                        .max(0.0)
                        .max(anchor_dist)
                        .max(0.01),
                };
                if !step_cost.is_finite() {
                    continue;
                }
                let tentative_g = current.g_score + step_cost;
                if !tentative_g.is_finite() {
                    continue;
                }
                let prev_best = g_scores.get(&next_id).copied().unwrap_or(f32::INFINITY);
                if tentative_g < prev_best {
                    let h = if next_id == goal_lane {
                        0.0
                    } else {
                        next_end.distance(goal_anchor)
                    };
                    let f = tentative_g + h;
                    if !h.is_finite() || !f.is_finite() {
                        continue;
                    }
                    g_scores.insert(next_id, tentative_g);
                    came_from.insert(next_id, (current.lane_id, link.kind));
                    open.push(OracleQueueEntry {
                        f_score: f,
                        g_score: tentative_g,
                        lane_id: next_id,
                    });
                }
            }
        }
        None
    }

    fn oracle_find_and_claim_slot_filtered(
        registry: &mut SmartObjectRegistry,
        query: &SmartObjectClaimQuery,
    ) -> Option<SlotClaimHandle> {
        if !query.query_pos.is_finite() {
            return None;
        }
        let max_dist_sq = match query.max_distance {
            None => None,
            Some(d) if d.is_nan() || d < 0.0 => return None,
            Some(d) if d.is_infinite() => None,
            Some(d) => Some(d * d),
        };
        let req_refs: Vec<&str> = query.required_tags.iter().map(String::as_str).collect();
        let mut best: Option<(bool, f32, SmartObjectId, usize)> = None;
        for (&object_id, obj) in &registry.objects {
            if !obj.enabled {
                continue;
            }
            for (slot_index, slot) in obj.slots.iter().enumerate() {
                if !slot.enabled
                    || !slot.matches_activity_tags(
                        &obj.activity_tags,
                        obj.tag_merging_policy,
                        &req_refs,
                    )
                    || !slot.matches_user_tags(&obj.required_user_tags, &query.user_tags)
                {
                    continue;
                }
                let needs_preemption = match slot.state {
                    SmartObjectSlotState::Free => false,
                    SmartObjectSlotState::Claimed {
                        agent_id: holder,
                        priority: holder_prio,
                        expires_at_tick,
                        ..
                    } => {
                        if expires_at_tick.is_some_and(|exp| registry.current_tick >= exp) {
                            false
                        } else if holder != query.agent_id && query.priority > holder_prio {
                            true
                        } else {
                            continue;
                        }
                    }
                    SmartObjectSlotState::Occupied { .. } => continue,
                };
                let Some((entry_pos, _)) = obj.slot_world_transform(slot_index) else {
                    continue;
                };
                let dist_sq = query.query_pos.distance_squared(entry_pos);
                if !dist_sq.is_finite() {
                    continue;
                }
                if let Some(limit_sq) = max_dist_sq
                    && dist_sq > limit_sq
                {
                    continue;
                }
                let cand = (needs_preemption, dist_sq, object_id, slot_index);
                if best.is_none_or(|cur| {
                    cand.0
                        .cmp(&cur.0)
                        .then_with(|| cand.1.total_cmp(&cur.1))
                        .then_with(|| cand.2.cmp(&cur.2))
                        .then_with(|| cand.3.cmp(&cur.3))
                        == Ordering::Less
                }) {
                    best = Some(cand);
                }
            }
        }
        let (_, _, object_id, slot_index) = best?;
        registry
            .claim_slot(
                object_id,
                slot_index,
                query.agent_id,
                query.priority,
                query.reservation_ttl_ticks,
            )
            .ok()
    }

    #[test]
    fn statetree_scratch_reuse_fallback_and_digest_parity() {
        let mut tree = StateTreeAsset::new("wave6_tree", "Root");
        let root = tree.root;
        let active = tree.add_child(root, "Active").unwrap();
        let locked = tree.add_child(root, "Locked").unwrap();
        let alt = tree.add_child(root, "Alt").unwrap();
        let sub_a = tree.add_child(active, "SubA").unwrap();
        let sub_b = tree.add_child(active, "SubB").unwrap();

        tree.node_mut(locked)
            .unwrap()
            .enter_conditions
            .push(WorldCondition::Equals {
                key: "unlock".into(),
                value: BlackboardValue::Bool(true),
            });

        // High-priority event targets Locked (fails enter condition) -> lazy sort falls back to sub_b!
        tree.node_mut(sub_a).unwrap().transitions.push(
            StateTransition::to_state(StateTransitionTrigger::OnEvent("go".into()), locked)
                .with_priority(TransitionPriority::Critical),
        );
        tree.node_mut(sub_a).unwrap().transitions.push(
            StateTransition::to_state(StateTransitionTrigger::OnEvent("go".into()), sub_b)
                .with_priority(TransitionPriority::High),
        );
        tree.node_mut(sub_b).unwrap().transitions.push(
            StateTransition::to_state(StateTransitionTrigger::OnEvent("back".into()), sub_a)
                .with_priority(TransitionPriority::Normal),
        );
        tree.node_mut(active).unwrap().transitions.push(
            StateTransition::to_state(StateTransitionTrigger::OnEvent("escape".into()), alt)
                .with_priority(TransitionPriority::Medium),
        );
        tree.node_mut(alt).unwrap().transitions.push(
            StateTransition::to_state(StateTransitionTrigger::OnStateFailed, active)
                .with_priority(TransitionPriority::High),
        );
        tree.node_mut(alt).unwrap().transitions.push(
            StateTransition::to_state(StateTransitionTrigger::OnStateCompleted, active)
                .with_priority(TransitionPriority::Low),
        );

        let mut bb = Blackboard::new();
        bb.set_bool("unlock", false);
        let mut inst = StateTreeInstance::new();
        inst.start(&tree, &mut bb).unwrap();
        assert_eq!(inst.active_path, vec![root, active, sub_a]);

        // Warm transition + event table scratch with duplicate event tags and fallback.
        for i in 0..12 {
            inst.send_event(format!("noise_{i}"));
        }
        inst.send_event("go");
        inst.send_event("go");
        let step1 = inst.step_tick(&tree, &mut bb).unwrap();
        assert_eq!(step1.exited_states, vec![sub_a]);
        assert_eq!(step1.entered_states, vec![sub_b]);
        assert_eq!(step1.sustained_states, vec![root, active]);

        let cand_ptr = inst.scratch.candidates.as_ptr();
        let cand_cap = inst.scratch.candidates.capacity();
        let ev_ptr = inst.scratch.event_table_slots.as_ptr();
        let ev_cap = inst.scratch.event_table_slots.capacity();
        let path_ptr = inst.active_path.as_ptr();
        let path_cap = inst.active_path.capacity();

        // Steady-state ping-pong transitions must reuse all scratch buffers with zero reallocation.
        for tick in 0..32 {
            for i in 0..8 {
                inst.send_event(format!("noise_{i}"));
            }
            if tick % 2 == 0 {
                inst.send_event("back");
            } else {
                inst.send_event("go");
            }
            let _ = inst.step_tick(&tree, &mut bb).unwrap();
            assert_eq!(inst.scratch.candidates.as_ptr(), cand_ptr);
            assert_eq!(inst.scratch.candidates.capacity(), cand_cap);
            assert_eq!(inst.scratch.event_table_slots.as_ptr(), ev_ptr);
            assert_eq!(inst.scratch.event_table_slots.capacity(), ev_cap);
            assert_eq!(inst.active_path.as_ptr(), path_ptr);
            assert_eq!(inst.active_path.capacity(), path_cap);
        }

        // Round-trip serialization ignores scratch while keeping PartialEq and state_digest identical.
        let digest_before = inst.state_digest();
        let cloned = inst.clone();
        assert_eq!(inst, cloned);
        assert_eq!(cloned.state_digest(), digest_before);

        // Completion transition uses reusable completion_candidates buffer.
        inst.send_event("escape");
        let esc = inst.step_tick(&tree, &mut bb).unwrap();
        assert_eq!(esc.active_path, vec![root, alt]);
        inst.complete_active_state(StateRunStatus::Failed);
        let recovered = inst.step_tick(&tree, &mut bb).unwrap();
        assert_eq!(recovered.active_path, vec![root, active, sub_a]);
        let comp_ptr = inst.scratch.completion_candidates.as_ptr();
        let comp_cap = inst.scratch.completion_candidates.capacity();
        assert!(comp_cap > 0);
        inst.send_event("escape");
        inst.step_tick(&tree, &mut bb).unwrap();
        inst.complete_active_state(StateRunStatus::Failed);
        inst.step_tick(&tree, &mut bb).unwrap();
        assert_eq!(inst.scratch.completion_candidates.as_ptr(), comp_ptr);
        assert_eq!(inst.scratch.completion_candidates.capacity(), comp_cap);
    }

    #[test]
    fn smartobject_zero_alloc_slice_claim_and_distance_reject_parity() {
        let mut fast_reg = SmartObjectRegistry::new();
        let mut oracle_reg = SmartObjectRegistry::new();

        let bench_def = SmartObjectDef::new("bench")
            .with_activity_tag("sit")
            .with_activity_tag("rest")
            .with_slot(SmartObjectSlotTemplate::new(
                "left",
                "seat",
                Vec3::new(-1.5, 0.0, 0.25),
            ))
            .with_slot(SmartObjectSlotTemplate::new(
                "right",
                "seat",
                Vec3::new(1.5, 0.0, -0.25),
            ))
            .with_slot(
                SmartObjectSlotTemplate::new("vip", "seat", Vec3::new(0.0, 0.0, 1.0))
                    .with_required_user_tag("vip"),
            )
            .with_slot(
                SmartObjectSlotTemplate::new("origin_slot", "stand", Vec3::ZERO)
                    .with_activity_tag("idle"),
            );

        let override_def = SmartObjectDef::new("booth")
            .with_activity_tag("sit")
            .with_tag_merging_policy(TagMergingPolicy::Override)
            .with_slot(
                SmartObjectSlotTemplate::new("s0", "terminal", Vec3::new(2.0, 0.0, 0.0))
                    .with_activity_tag("hack"),
            );

        for i in 0..64u32 {
            let angle = (i as f32) * 0.37;
            let pos = Vec3::new((i as f32) * 4.0, 0.0, ((i % 8) as f32) * 3.0);
            let rot = Quat::from_rotation_y(angle);
            let def = if i % 7 == 0 { &override_def } else { &bench_def };
            fast_reg.register_object(def, pos, rot);
            oracle_reg.register_object(def, pos, rot);
        }

        let mut vip_tags = BTreeSet::new();
        vip_tags.insert("vip".into());

        // Compare slice API, filtered API, and reference oracle across rotated multi-slot objects.
        for agent in 1..40u64 {
            let qpos = Vec3::new((agent as f32) * 6.5, 0.0, ((agent % 5) as f32) * 4.0);
            let (tags_slice, tags_owned, user_opt, user_owned, max_d, prio): (
                &[&str],
                Vec<String>,
                Option<&BTreeSet<String>>,
                BTreeSet<String>,
                Option<f32>,
                ClaimPriority,
            ) = match agent % 4 {
                0 => (&["sit"], vec!["sit".into()], None, BTreeSet::new(), Some(25.0), ClaimPriority::Normal),
                1 => (&["idle"], vec!["idle".into()], None, BTreeSet::new(), Some(18.0), ClaimPriority::Low),
                2 => (&["sit", "rest"], vec!["sit".into(), "rest".into()], Some(&vip_tags), vip_tags.clone(), Some(40.0), ClaimPriority::High),
                _ => (&["hack"], vec!["hack".into()], None, BTreeSet::new(), None, ClaimPriority::AboveNormal),
            };

            let fast_claim = fast_reg.find_and_claim_slot_with_tags(
                EntityId(agent),
                qpos,
                tags_slice,
                user_opt,
                max_d,
                prio,
                Some(10),
            );
            let oracle_claim = oracle_find_and_claim_slot_filtered(
                &mut oracle_reg,
                &SmartObjectClaimQuery {
                    agent_id: EntityId(agent),
                    query_pos: qpos,
                    required_tags: tags_owned,
                    user_tags: user_owned,
                    max_distance: max_d,
                    priority: prio,
                    reservation_ttl_ticks: Some(10),
                },
            );
            assert_eq!(fast_claim, oracle_claim, "claim mismatch at agent {agent}");
            assert_eq!(
                fast_reg.state_digest(),
                oracle_reg.state_digest(),
                "digest mismatch at agent {agent}"
            );
        }

        // Single-tag shortcut matches oracle identically.
        let short_fast = fast_reg.find_and_claim_slot(EntityId(200), Vec3::new(12.0, 0.0, 3.0), "sit");
        let short_oracle = oracle_find_and_claim_slot_filtered(
            &mut oracle_reg,
            &SmartObjectClaimQuery {
                agent_id: EntityId(200),
                query_pos: Vec3::new(12.0, 0.0, 3.0),
                required_tags: vec!["sit".into()],
                user_tags: BTreeSet::new(),
                max_distance: None,
                priority: ClaimPriority::Normal,
                reservation_ttl_ticks: None,
            },
        );
        assert_eq!(short_fast, short_oracle);
        assert_eq!(fast_reg.state_digest(), oracle_reg.state_digest());

        // Filtered API matches oracle identically under preemption.
        let pre_query = SmartObjectClaimQuery {
            agent_id: EntityId(201),
            query_pos: Vec3::new(12.0, 0.0, 3.0),
            required_tags: vec!["sit".into()],
            user_tags: BTreeSet::new(),
            max_distance: Some(12.0),
            priority: ClaimPriority::High,
            reservation_ttl_ticks: Some(5),
        };
        assert_eq!(
            fast_reg.find_and_claim_slot_filtered(&pre_query),
            oracle_find_and_claim_slot_filtered(&mut oracle_reg, &pre_query)
        );
        assert_eq!(fast_reg.state_digest(), oracle_reg.state_digest());
    }

    #[test]
    fn zonegraph_dense_epoch_astar_route_parity_and_scratch_reuse() {
        let mut graph = ZoneGraphTopology::new();
        let cols = 16u32;
        let rows = 8u32;
        for r in 0..rows {
            for c in 0..cols {
                let id = LaneId(r * cols + c + 1);
                let x0 = (c as f32) * 10.0;
                let z0 = (r as f32) * 4.0;
                let mut lane = ZoneLane::new(
                    id,
                    r,
                    vec![Vec3::new(x0, 0.0, z0), Vec3::new(x0 + 10.0, 0.0, z0)],
                    3.5,
                    15.0 + (r as f32) * 2.0,
                )
                .with_tag("common");
                if r % 2 == 0 {
                    lane = lane.with_tag("even_row");
                }
                if (r * 3 + c) % 13 == 0 && !(r == 0 && c == 0) && !(r == rows - 1 && c == cols - 1)
                {
                    lane = lane.with_closed(true);
                }
                // Exercise the >64-tag dense slice fallback alongside the u64 mask fast path.
                lane = lane.with_tag(format!("unique_tag_{}", r * cols + c));
                graph.add_lane(lane);
            }
        }
        for r in 0..rows {
            for c in 0..cols {
                let id = LaneId(r * cols + c + 1);
                if c + 1 < cols {
                    let next = LaneId(r * cols + c + 2);
                    let kind = match (r + c) % 3 {
                        0 => LaneLinkKind::Outgoing,
                        1 => LaneLinkKind::Merging,
                        _ => LaneLinkKind::Splitting,
                    };
                    graph.connect_lanes(id, next, kind, false);
                }
                if r + 1 < rows {
                    let adj = LaneId((r + 1) * cols + c + 1);
                    graph.connect_adjacent_lanes(id, adj, (r + c) % 7 == 0);
                }
            }
        }

        let start = LaneId(1);
        let goal = LaneId(rows * cols);
        let digest_before = graph.state_digest();

        let fast_with_lc = graph.route_lanes(start, goal, &["common"], true);
        let oracle_with_lc = oracle_route_lanes(&graph, start, goal, &["common"], true);
        assert_eq!(fast_with_lc, oracle_with_lc);
        assert!(fast_with_lc.is_some());

        // Exercise >64-tag slice fallback returning Ok on a single-lane match.
        let self_tag = format!("unique_tag_{}", rows * cols - 1);
        assert_eq!(
            graph.route_lanes(goal, goal, &["common", self_tag.as_str()], true),
            oracle_route_lanes(&graph, goal, goal, &["common", self_tag.as_str()], true)
        );

        // Warm open heap + scratch across all test queries before asserting steady-state reuse.
        for step in 0..40u32 {
            let s = LaneId((step % (rows * cols)) + 1);
            let g = LaneId(((step * 17 + 9) % (rows * cols)) + 1);
            let allow_lc = step % 2 == 0;
            let unique_tag = format!("unique_tag_{}", (step * 17 + 9) % (rows * cols));
            let tags: &[&str] = match step % 3 {
                0 => &["common"],
                1 => &["common", "even_row"],
                _ => &["common", unique_tag.as_str()],
            };
            assert_eq!(
                graph.route_lanes(s, g, tags, allow_lc),
                oracle_route_lanes(&graph, s, g, tags, allow_lc),
                "warmup route mismatch at step {step}"
            );
        }

        let (states_ptr, states_cap, nodes_ptr, edges_ptr, open_cap) = {
            let guard = graph.astar_scratch.0.lock().unwrap();
            (
                guard.slot_states.as_ptr(),
                guard.slot_states.capacity(),
                guard.nodes.as_ptr(),
                guard.edges.as_ptr(),
                guard.open.capacity(),
            )
        };

        // Repeated steady-state queries reuse all buffers with zero reallocation.
        for step in 0..40u32 {
            let s = LaneId((step % (rows * cols)) + 1);
            let g = LaneId(((step * 17 + 9) % (rows * cols)) + 1);
            let allow_lc = step % 2 == 0;
            let unique_tag = format!("unique_tag_{}", (step * 17 + 9) % (rows * cols));
            let tags: &[&str] = match step % 3 {
                0 => &["common"],
                1 => &["common", "even_row"],
                _ => &["common", unique_tag.as_str()],
            };
            assert_eq!(
                graph.route_lanes(s, g, tags, allow_lc),
                oracle_route_lanes(&graph, s, g, tags, allow_lc),
                "route mismatch at step {step}"
            );
            let guard = graph.astar_scratch.0.lock().unwrap();
            assert!(!guard.dirty);
            assert_eq!(guard.slot_states.as_ptr(), states_ptr);
            assert_eq!(guard.slot_states.capacity(), states_cap);
            assert_eq!(guard.nodes.as_ptr(), nodes_ptr);
            assert_eq!(guard.edges.as_ptr(), edges_ptr);
            assert_eq!(guard.open.capacity(), open_cap);
        }

        // Topology mutation marks dirty and produces exact rerouted parity.
        assert!(graph.set_lane_closed(LaneId(2), true));
        assert_eq!(
            graph.route_lanes(start, goal, &["common"], true),
            oracle_route_lanes(&graph, start, goal, &["common"], true)
        );
        assert_ne!(graph.state_digest(), digest_before);
        let cloned = graph.clone();
        assert_eq!(graph, cloned);
        assert_eq!(graph.state_digest(), cloned.state_digest());
    }

    #[test]
    fn zonegraph_lane_mut_invalidates_dense_routing_cache() {
        let mut graph = ZoneGraphTopology::new();
        let l1 = LaneId(1);
        let l2 = LaneId(2);
        let l3 = LaneId(3);
        let l4 = LaneId(4);
        graph.add_lane(
            ZoneLane::new(
                l1,
                0,
                vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(10.0, 0.0, 0.0)],
                3.5,
                15.0,
            )
            .with_tag("car"),
        );
        graph.add_lane(
            ZoneLane::new(
                l2,
                0,
                vec![Vec3::new(10.0, 0.0, 0.0), Vec3::new(20.0, 0.0, 0.0)],
                3.5,
                15.0,
            )
            .with_tag("car"),
        );
        graph.add_lane(
            ZoneLane::new(
                l3,
                0,
                vec![Vec3::new(20.0, 0.0, 0.0), Vec3::new(30.0, 0.0, 0.0)],
                3.5,
                15.0,
            )
            .with_tag("car"),
        );
        graph.add_lane(
            ZoneLane::new(
                l4,
                1,
                vec![Vec3::new(10.0, 0.0, 4.0), Vec3::new(20.0, 0.0, 4.0)],
                3.5,
                15.0,
            )
            .with_tag("car"),
        );
        graph.connect_lanes(l1, l2, LaneLinkKind::Outgoing, false);
        graph.connect_lanes(l2, l3, LaneLinkKind::Outgoing, false);
        graph.connect_lanes(l1, l4, LaneLinkKind::Outgoing, false);
        graph.connect_lanes(l4, l3, LaneLinkKind::Outgoing, false);

        // Read-only accessor reflects all lanes.
        assert_eq!(graph.lanes().len(), 4);

        // Warm dense cache.
        let initial = graph.route_lanes(l1, l3, &["car"], true);
        assert_eq!(initial, oracle_route_lanes(&graph, l1, l3, &["car"], true));
        assert_eq!(initial.as_ref().unwrap().lanes, vec![l1, l2, l3]);
        assert!(!graph.astar_scratch.0.lock().unwrap().dirty);

        // No-op lookups / unchanged closed state must not spuriously dirty the cache.
        assert!(graph.lane_mut(LaneId(999)).is_none());
        assert!(!graph.astar_scratch.0.lock().unwrap().dirty);
        assert!(graph.set_lane_closed(l2, false));
        assert!(!graph.astar_scratch.0.lock().unwrap().dirty);

        // Same-length mutation via lane_mut (closing a lane) must invalidate cache.
        graph.lane_mut(l2).unwrap().closed = true;
        assert!(graph.astar_scratch.0.lock().unwrap().dirty);
        let rerouted = graph.route_lanes(l1, l3, &["car"], true);
        assert_eq!(rerouted, oracle_route_lanes(&graph, l1, l3, &["car"], true));
        assert_eq!(rerouted.as_ref().unwrap().lanes, vec![l1, l4, l3]);

        // Tag removal via lane_mut must invalidate cache.
        graph.lane_mut(l4).unwrap().tags.remove("car");
        assert!(graph.route_lanes(l1, l3, &["car"], true).is_none());
        assert_eq!(
            graph.route_lanes(l1, l3, &["car"], true),
            oracle_route_lanes(&graph, l1, l3, &["car"], true)
        );

        // Re-opening l2 and removing its outgoing link via lane_mut must invalidate cache.
        {
            let lane = graph.lane_mut(l2).unwrap();
            lane.closed = false;
            lane.links.clear();
        }
        assert!(graph.route_lanes(l1, l3, &["car"], true).is_none());
        assert_eq!(
            graph.route_lanes(l1, l3, &["car"], true),
            oracle_route_lanes(&graph, l1, l3, &["car"], true)
        );

        // Geometry mutation via lane_mut must invalidate cache.
        graph.lane_mut(l4).unwrap().tags.insert("car".into());
        graph.lane_mut(l4).unwrap().points =
            vec![Vec3::new(10.0, 0.0, 50.0), Vec3::new(20.0, 0.0, 50.0)];
        assert_eq!(
            graph.route_lanes(l1, l3, &["car"], true),
            oracle_route_lanes(&graph, l1, l3, &["car"], true)
        );
    }
}
