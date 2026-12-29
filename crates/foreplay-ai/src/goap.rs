//! True regressive backward-chaining A* Goal-Oriented Action Planning (`GOAP`).
//!
//! Complements [`crate::htn::HtnPlanner`] (forward hierarchical decomposition):
//! [`plan_goap_astar`] searches backward from a desired [`GoapWorldState`] toward the
//! agent's current state using an admissible and consistent `h_max` heuristic,
//! deterministic tie-breaking, bounded node expansion, full world-state closed-set
//! deduplication, procedural costs, and spatial `required_range` checks.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::blackboard::{Blackboard, BlackboardValue, EntityId};
use crate::finite_math::{
    canonical_f32_bits, canonical_f64_bits, fnv1a_init, mix_f32, mix_str, mix_u8, mix_usize,
    mix_vec3,
};
use crate::serde_math;

/// Errors returned by the regressive A* GOAP planner.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum GoapError {
    #[error("no valid GOAP plan satisfies the desired goal state")]
    NoValidPlan,
    #[error("GOAP planner exceeded max node expansions ({0})")]
    MaxExpansionsExceeded(usize),
    #[error("GOAP action `{action_id}` has invalid non-finite or negative cost ({cost})")]
    InvalidActionCost { action_id: String, cost: f32 },
}

/// Canonical bitwise representation of [`BlackboardValue`] for deterministic closed-set ordering.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum CanonicalValue {
    Bool(bool),
    Int(i64),
    Float(u64),
    Vec3([u32; 3]),
    String(String),
    EntityId(EntityId),
}

impl From<&BlackboardValue> for CanonicalValue {
    fn from(value: &BlackboardValue) -> Self {
        match value {
            BlackboardValue::Bool(b) => Self::Bool(*b),
            BlackboardValue::Int(i) => Self::Int(*i),
            BlackboardValue::Float(f) => Self::Float(canonical_f64_bits(*f)),
            BlackboardValue::Vec3(v) => Self::Vec3([
                canonical_f32_bits(v.x),
                canonical_f32_bits(v.y),
                canonical_f32_bits(v.z),
            ]),
            BlackboardValue::String(s) => Self::String(s.clone()),
            BlackboardValue::EntityId(id) => Self::EntityId(*id),
        }
    }
}

type CanonicalWorldKey = Vec<(String, CanonicalValue)>;

/// Symbolic world state mapping atom keys to typed [`BlackboardValue`]s.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GoapWorldState {
    pub atoms: BTreeMap<String, BlackboardValue>,
}

impl GoapWorldState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }

    pub fn len(&self) -> usize {
        self.atoms.len()
    }

    pub fn set(&mut self, key: impl Into<String>, value: BlackboardValue) {
        self.atoms.insert(key.into(), value);
    }

    pub fn get(&self, key: &str) -> Option<&BlackboardValue> {
        self.atoms.get(key)
    }

    pub fn remove(&mut self, key: &str) -> Option<BlackboardValue> {
        self.atoms.remove(key)
    }

    pub fn set_bool(&mut self, key: impl Into<String>, value: bool) {
        self.set(key, BlackboardValue::Bool(value));
    }

    pub fn set_int(&mut self, key: impl Into<String>, value: i64) {
        self.set(key, BlackboardValue::Int(value));
    }

    pub fn set_float(&mut self, key: impl Into<String>, value: f64) {
        self.set(key, BlackboardValue::Float(value));
    }

    pub fn set_str(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.set(key, BlackboardValue::String(value.into()));
    }

    pub fn set_entity(&mut self, key: impl Into<String>, value: EntityId) {
        self.set(key, BlackboardValue::EntityId(value));
    }

    pub fn set_vec3(&mut self, key: impl Into<String>, value: Vec3) {
        self.set(key, BlackboardValue::Vec3(value));
    }

    pub fn with_bool(mut self, key: impl Into<String>, value: bool) -> Self {
        self.set_bool(key, value);
        self
    }

    pub fn with_int(mut self, key: impl Into<String>, value: i64) -> Self {
        self.set_int(key, value);
        self
    }

    pub fn with_float(mut self, key: impl Into<String>, value: f64) -> Self {
        self.set_float(key, value);
        self
    }

    pub fn with_str(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.set_str(key, value);
        self
    }

    pub fn with_entity(mut self, key: impl Into<String>, value: EntityId) -> Self {
        self.set_entity(key, value);
        self
    }

    pub fn with_vec3(mut self, key: impl Into<String>, value: Vec3) -> Self {
        self.set_vec3(key, value);
        self
    }

    /// Builds a [`GoapWorldState`] snapshot from an existing [`Blackboard`].
    pub fn from_blackboard(blackboard: &Blackboard) -> Self {
        Self {
            atoms: blackboard.entries.clone(),
        }
    }

    /// Applies all atoms in this state onto a mutable [`Blackboard`].
    pub fn apply_to_blackboard(&self, blackboard: &mut Blackboard) {
        for (k, v) in &self.atoms {
            blackboard.set(k.clone(), v.clone());
        }
    }

    /// Returns `true` if every atom in `requirements` matches `self`.
    pub fn satisfies(&self, requirements: &GoapWorldState) -> bool {
        requirements
            .atoms
            .iter()
            .all(|(k, req)| self.atoms.get(k) == Some(req))
    }

    /// Counts how many atoms in `requirements` are missing or mismatched in `self`.
    pub fn unsatisfied_count(&self, requirements: &GoapWorldState) -> usize {
        requirements
            .atoms
            .iter()
            .filter(|(k, req)| self.atoms.get(*k) != Some(*req))
            .count()
    }

    /// Merges all atoms from `effects` into `self`, overwriting matching keys.
    pub fn merge(&mut self, effects: &GoapWorldState) {
        for (k, v) in &effects.atoms {
            self.atoms.insert(k.clone(), v.clone());
        }
    }

    fn canonical_key(&self) -> CanonicalWorldKey {
        self.atoms
            .iter()
            .map(|(k, v)| (k.clone(), CanonicalValue::from(v)))
            .collect()
    }
}

/// Declarative GOAP operator with preconditions, effects, procedural travel cost, and range limit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GoapAction {
    pub id: String,
    pub cost: f32,
    pub preconditions: GoapWorldState,
    pub effects: GoapWorldState,
    #[serde(with = "serde_math::option_vec3")]
    pub target_position: Option<Vec3>,
    /// Optional maximum interaction range (meters) from `agent_position` to `target_position`.
    pub required_range: Option<f32>,
    /// Additional cost per meter between `agent_position` and `target_position`.
    pub cost_per_meter: f32,
    /// Optional precondition key (e.g. `"in_melee_range"`) that, when satisfied only by a prior
    /// movement action rather than `current` world state, defers direct range gating.
    pub range_satisfied_by_key: Option<String>,
}

impl GoapAction {
    pub fn new(id: impl Into<String>, cost: f32) -> Self {
        Self {
            id: id.into(),
            cost,
            preconditions: GoapWorldState::new(),
            effects: GoapWorldState::new(),
            target_position: None,
            required_range: None,
            cost_per_meter: 0.0,
            range_satisfied_by_key: None,
        }
    }

    pub fn with_precondition(mut self, key: impl Into<String>, value: BlackboardValue) -> Self {
        self.preconditions.set(key, value);
        self
    }

    pub fn with_bool_precondition(mut self, key: impl Into<String>, value: bool) -> Self {
        self.preconditions.set_bool(key, value);
        self
    }

    pub fn with_effect(mut self, key: impl Into<String>, value: BlackboardValue) -> Self {
        self.effects.set(key, value);
        self
    }

    pub fn with_bool_effect(mut self, key: impl Into<String>, value: bool) -> Self {
        self.effects.set_bool(key, value);
        self
    }

    pub fn with_target(
        mut self,
        target_position: Vec3,
        required_range: Option<f32>,
        cost_per_meter: f32,
    ) -> Self {
        self.target_position = Some(target_position);
        self.required_range = required_range;
        self.cost_per_meter = cost_per_meter;
        self
    }

    pub fn with_range_key(mut self, key: impl Into<String>) -> Self {
        self.range_satisfied_by_key = Some(key.into());
        self
    }
}

/// Spatial and blackboard context passed to [`GoapProceduralEvaluator`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GoapContext {
    #[serde(with = "serde_math::option_vec3")]
    pub agent_position: Option<Vec3>,
    pub blackboard: Option<Blackboard>,
}

impl GoapContext {
    pub fn with_agent_position(agent_position: Vec3) -> Self {
        Self {
            agent_position: Some(agent_position),
            blackboard: None,
        }
    }
}

/// Result of procedural action evaluation before A* graph expansion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoapActionEval {
    pub allowed: bool,
    pub cost: f32,
}

/// Hook for computing procedural preconditions and dynamic action costs.
pub trait GoapProceduralEvaluator {
    fn evaluate(
        &self,
        action: &GoapAction,
        context: &GoapContext,
        current: &GoapWorldState,
    ) -> GoapActionEval;
}

/// Default procedural evaluator enforcing spatial `required_range` and `cost_per_meter`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DefaultGoapEvaluator;

impl GoapProceduralEvaluator for DefaultGoapEvaluator {
    fn evaluate(
        &self,
        action: &GoapAction,
        context: &GoapContext,
        current: &GoapWorldState,
    ) -> GoapActionEval {
        if !action.cost_per_meter.is_finite() || action.cost_per_meter < 0.0 {
            return GoapActionEval {
                allowed: false,
                cost: action.cost_per_meter,
            };
        }

        let mut dist = 0.0f32;
        let has_positions = match (context.agent_position, action.target_position) {
            (Some(a), Some(t)) => {
                if !a.is_finite() || !t.is_finite() {
                    return GoapActionEval {
                        allowed: false,
                        cost: action.cost,
                    };
                }
                dist = a.distance(t);
                if !dist.is_finite() {
                    return GoapActionEval {
                        allowed: false,
                        cost: action.cost,
                    };
                }
                true
            }
            _ => false,
        };

        if let Some(max_range) = action.required_range
            && has_positions
        {
            let check_range_now = match &action.range_satisfied_by_key {
                None => true,
                Some(key) => {
                    // Only enforce current spatial range if the precondition is already true
                    // in `current` (no prior MoveTo step will run before this action).
                    action
                        .preconditions
                        .get(key)
                        .is_some_and(|req| current.get(key) == Some(req))
                }
            };
            if check_range_now && (!max_range.is_finite() || max_range < 0.0 || dist > max_range) {
                return GoapActionEval {
                    allowed: false,
                    cost: action.cost,
                };
            }
        }

        let travel_cost = if has_positions {
            dist * action.cost_per_meter
        } else {
            0.0
        };
        let total_cost = action.cost + travel_cost;
        if !travel_cost.is_finite() || !total_cost.is_finite() {
            return GoapActionEval {
                allowed: false,
                cost: total_cost,
            };
        }

        GoapActionEval {
            allowed: true,
            cost: total_cost,
        }
    }
}

/// Single step in a compiled [`GoapPlan`], ordered from first executed to last.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GoapPlanStep {
    pub action_id: String,
    pub cost: f32,
    #[serde(with = "serde_math::option_vec3")]
    pub target_position: Option<Vec3>,
}

/// Optimal lowest-cost action sequence returned by [`plan_goap_astar`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GoapPlan {
    pub steps: Vec<GoapPlanStep>,
    pub total_cost: f32,
    pub expanded_nodes: usize,
}

impl GoapPlan {
    pub fn action_ids(&self) -> Vec<&str> {
        self.steps.iter().map(|s| s.action_id.as_str()).collect()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Computes a canonical FNV-1a state digest over all plan steps, costs, and search stats.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = fnv1a_init();
        h = mix_usize(h, self.steps.len());
        for step in &self.steps {
            h = mix_str(h, &step.action_id);
            h = mix_f32(h, step.cost);
            match step.target_position {
                Some(pos) => {
                    h = mix_u8(h, 1);
                    h = mix_vec3(h, pos);
                }
                None => h = mix_u8(h, 0),
            }
        }
        h = mix_f32(h, self.total_cost);
        mix_usize(h, self.expanded_nodes)
    }
}

#[derive(Clone, Debug)]
struct SearchNode {
    need: GoapWorldState,
    g: f32,
    depth: usize,
    action_idx: Option<usize>,
    parent: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    f: f32,
    g: f32,
    depth: usize,
    push_seq: usize,
    node_idx: usize,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.f.to_bits() == other.f.to_bits()
            && self.g.to_bits() == other.g.to_bits()
            && self.depth == other.depth
            && self.push_seq == other.push_seq
            && self.node_idx == other.node_idx
    }
}

impl Eq for HeapEntry {}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max-heap, so invert comparison for lowest `f`.
        // Deterministic tie-break: higher `g` (smaller remaining `h`), shallower `depth`, earlier `push_seq`.
        other
            .f
            .total_cmp(&self.f)
            .then_with(|| self.g.total_cmp(&other.g))
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.push_seq.cmp(&self.push_seq))
    }
}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Attempts STRIPS-style backward regression of `need` through `action`.
///
/// Returns `Some(next_need)` if `action`:
/// 1. Achieves at least one atom present in `need` (relevance).
/// 2. Does not clobber any atom in `need` with a conflicting effect value.
/// 3. Has preconditions consistent with all remaining unsatisfied atoms in `need`.
fn regress_state(need: &GoapWorldState, action: &GoapAction) -> Option<GoapWorldState> {
    let mut satisfies_any = false;
    for (k, needed_val) in &need.atoms {
        if let Some(eff_val) = action.effects.atoms.get(k) {
            if eff_val != needed_val {
                // Action clobbers a required post-condition.
                return None;
            }
            satisfies_any = true;
        }
    }
    if !satisfies_any {
        return None;
    }

    let mut next_need = GoapWorldState::new();
    for (k, needed_val) in &need.atoms {
        if action.effects.atoms.get(k) != Some(needed_val) {
            next_need.atoms.insert(k.clone(), needed_val.clone());
        }
    }

    for (k, pre_val) in &action.preconditions.atoms {
        if let Some(existing) = next_need.atoms.get(k) {
            if existing != pre_val {
                // Inconsistent subgoal requirement across action boundary.
                return None;
            }
        } else {
            next_need.atoms.insert(k.clone(), pre_val.clone());
        }
    }

    Some(next_need)
}

/// Admissible and consistent `h_max` heuristic: maximum over unsatisfied atoms of the
/// cheapest allowed action achieving that atom. Returns `None` if an unsatisfied atom
/// has no producer in `min_atom_cost` (provable dead-end).
fn compute_h_max(
    need: &GoapWorldState,
    current: &GoapWorldState,
    min_atom_cost: &BTreeMap<(String, CanonicalValue), f32>,
) -> Option<f32> {
    let mut h = 0.0f32;
    for (k, needed_val) in &need.atoms {
        if current.atoms.get(k) != Some(needed_val) {
            let key = (k.clone(), CanonicalValue::from(needed_val));
            let min_cost = min_atom_cost.get(&key)?;
            h = h.max(*min_cost);
        }
    }
    Some(h)
}

/// Plans an optimal lowest-cost action sequence from `current` to `goal` using
/// regressive backward-chaining A* with default spatial/procedural evaluation.
pub fn plan_goap_astar(
    current: &GoapWorldState,
    goal: &GoapWorldState,
    actions: &[GoapAction],
    max_expansions: usize,
) -> Result<GoapPlan, GoapError> {
    plan_goap_astar_with_context(
        current,
        goal,
        actions,
        &GoapContext::default(),
        None,
        max_expansions,
    )
}

/// Plans an optimal lowest-cost action sequence with explicit [`GoapContext`] and an
/// optional custom [`GoapProceduralEvaluator`].
pub fn plan_goap_astar_with_context(
    current: &GoapWorldState,
    goal: &GoapWorldState,
    actions: &[GoapAction],
    context: &GoapContext,
    evaluator: Option<&dyn GoapProceduralEvaluator>,
    max_expansions: usize,
) -> Result<GoapPlan, GoapError> {
    if current.satisfies(goal) {
        return Ok(GoapPlan {
            steps: Vec::new(),
            total_cost: 0.0,
            expanded_nodes: 0,
        });
    }

    let default_eval = DefaultGoapEvaluator;
    let eval_ref: &dyn GoapProceduralEvaluator = evaluator.unwrap_or(&default_eval);

    let mut action_evals = Vec::with_capacity(actions.len());
    let mut min_atom_cost: BTreeMap<(String, CanonicalValue), f32> = BTreeMap::new();

    for action in actions {
        let res = eval_ref.evaluate(action, context, current);
        if !res.cost.is_finite() || res.cost < 0.0 {
            return Err(GoapError::InvalidActionCost {
                action_id: action.id.clone(),
                cost: res.cost,
            });
        }
        if res.allowed {
            for (k, v) in &action.effects.atoms {
                let key = (k.clone(), CanonicalValue::from(v));
                min_atom_cost
                    .entry(key)
                    .and_modify(|prev| *prev = prev.min(res.cost))
                    .or_insert(res.cost);
            }
        }
        action_evals.push(res);
    }

    let Some(root_h) = compute_h_max(goal, current, &min_atom_cost) else {
        return Err(GoapError::NoValidPlan);
    };

    let mut nodes = vec![SearchNode {
        need: goal.clone(),
        g: 0.0,
        depth: 0,
        action_idx: None,
        parent: None,
    }];
    let mut best_g: BTreeMap<CanonicalWorldKey, f32> = BTreeMap::new();
    best_g.insert(goal.canonical_key(), 0.0);

    let mut open = BinaryHeap::new();
    let mut push_seq = 0usize;
    open.push(HeapEntry {
        f: root_h,
        g: 0.0,
        depth: 0,
        push_seq,
        node_idx: 0,
    });
    push_seq += 1;

    let mut expanded_nodes = 0usize;
    let mut closed: BTreeMap<CanonicalWorldKey, f32> = BTreeMap::new();

    while let Some(entry) = open.pop() {
        let node = &nodes[entry.node_idx];
        let state_key = node.need.canonical_key();

        if closed
            .get(&state_key)
            .is_some_and(|&settled_g| settled_g <= node.g)
        {
            continue;
        }
        closed.insert(state_key, node.g);

        if current.satisfies(&node.need) {
            // Reconstruct forward plan directly by walking parent links from current -> goal.
            let mut steps = Vec::with_capacity(node.depth);
            let total_cost = node.g;
            let mut cursor = Some(entry.node_idx);
            while let Some(idx) = cursor {
                let n = &nodes[idx];
                if let Some(a_idx) = n.action_idx {
                    let act = &actions[a_idx];
                    steps.push(GoapPlanStep {
                        action_id: act.id.clone(),
                        cost: action_evals[a_idx].cost,
                        target_position: act.target_position,
                    });
                }
                cursor = n.parent;
            }
            return Ok(GoapPlan {
                steps,
                total_cost,
                expanded_nodes,
            });
        }

        if expanded_nodes >= max_expansions {
            return Err(GoapError::MaxExpansionsExceeded(max_expansions));
        }
        expanded_nodes += 1;

        let parent_need = node.need.clone();
        let parent_g = node.g;
        let parent_depth = node.depth;

        for (a_idx, action) in actions.iter().enumerate() {
            let eval = action_evals[a_idx];
            if !eval.allowed {
                continue;
            }
            let Some(next_need) = regress_state(&parent_need, action) else {
                continue;
            };
            let next_g = parent_g + eval.cost;
            if !next_g.is_finite() {
                continue;
            }
            let next_key = next_need.canonical_key();

            if best_g
                .get(&next_key)
                .is_some_and(|&prev_g| prev_g <= next_g)
            {
                continue;
            }

            let Some(next_h) = compute_h_max(&next_need, current, &min_atom_cost) else {
                continue;
            };
            let next_f = next_g + next_h;
            if !next_h.is_finite() || !next_f.is_finite() {
                continue;
            }

            best_g.insert(next_key, next_g);
            let child_idx = nodes.len();
            nodes.push(SearchNode {
                need: next_need,
                g: next_g,
                depth: parent_depth + 1,
                action_idx: Some(a_idx),
                parent: Some(entry.node_idx),
            });

            open.push(HeapEntry {
                f: next_f,
                g: next_g,
                depth: parent_depth + 1,
                push_seq,
                node_idx: child_idx,
            });
            push_seq += 1;
        }
    }

    Err(GoapError::NoValidPlan)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regressive_astar_selects_optimal_lowest_cost_diamond_plan() {
        let current = GoapWorldState::new()
            .with_bool("has_weapon", false)
            .with_bool("has_gold", true)
            .with_bool("enemy_alive", true);

        let goal = GoapWorldState::new().with_bool("enemy_alive", false);

        // Two routes:
        // Route A (cheap total = 4): buy_dagger (cost 1) -> ambush (cost 3)
        // Route B (expensive total = 10): buy_rifle (cost 8) -> snipe (cost 2)
        // Plus irrelevant noise actions that forward search would waste expansions on.
        let actions = vec![
            GoapAction::new("idle_chat", 0.5)
                .with_bool_precondition("has_gold", true)
                .with_bool_effect("chatted", true),
            GoapAction::new("buy_rifle", 8.0)
                .with_bool_precondition("has_gold", true)
                .with_bool_effect("has_rifle", true),
            GoapAction::new("snipe", 2.0)
                .with_bool_precondition("has_rifle", true)
                .with_bool_effect("enemy_alive", false),
            GoapAction::new("buy_dagger", 1.0)
                .with_bool_precondition("has_gold", true)
                .with_bool_effect("has_dagger", true),
            GoapAction::new("ambush", 3.0)
                .with_bool_precondition("has_dagger", true)
                .with_bool_effect("enemy_alive", false),
        ];

        let plan = plan_goap_astar(&current, &goal, &actions, 64).unwrap();
        assert_eq!(plan.action_ids(), vec!["buy_dagger", "ambush"]);
        assert!((plan.total_cost - 4.0).abs() < 1e-6);
        // Backward chaining never expands irrelevant `idle_chat`.
        assert!(plan.expanded_nodes <= 4);
    }

    #[test]
    fn regressive_astar_solves_clobber_and_restore_sussman_anomaly() {
        // Start has `a = true`, `b = false`. Goal needs `a = true` AND `b = true`.
        // `get_b` clobbers `a` to false, so planner must order `get_b` BEFORE `restore_a`!
        let current = GoapWorldState::new()
            .with_bool("a", true)
            .with_bool("b", false);
        let goal = GoapWorldState::new()
            .with_bool("a", true)
            .with_bool("b", true);

        let actions = vec![
            GoapAction::new("get_b", 2.0)
                .with_bool_effect("b", true)
                .with_bool_effect("a", false),
            GoapAction::new("restore_a", 1.0).with_bool_effect("a", true),
        ];

        let plan = plan_goap_astar(&current, &goal, &actions, 32).unwrap();
        assert_eq!(plan.action_ids(), vec!["get_b", "restore_a"]);
        assert!((plan.total_cost - 3.0).abs() < 1e-6);

        // Execute plan forward and verify final state satisfies goal.
        let mut sim = current;
        for step in &plan.steps {
            let act = actions.iter().find(|a| a.id == step.action_id).unwrap();
            assert!(sim.satisfies(&act.preconditions));
            sim.merge(&act.effects);
        }
        assert!(sim.satisfies(&goal));
    }

    #[test]
    fn procedural_travel_cost_and_spatial_range_gating() {
        let enemy_pos = Vec3::new(10.0, 0.0, 0.0);
        let current = GoapWorldState::new().with_bool("threat_down", false);
        let goal = GoapWorldState::new().with_bool("threat_down", true);

        let actions = vec![
            GoapAction::new("melee_strike", 1.0)
                .with_bool_effect("threat_down", true)
                .with_target(enemy_pos, Some(2.0), 0.1),
            GoapAction::new("bow_shot", 3.0)
                .with_bool_effect("threat_down", true)
                .with_target(enemy_pos, Some(20.0), 0.1),
        ];

        // At 10m away, melee_strike (range 2m) is disallowed -> bow_shot chosen (cost 3.0 + 10*0.1 = 4.0).
        let far_ctx = GoapContext::with_agent_position(Vec3::ZERO);
        let far_plan =
            plan_goap_astar_with_context(&current, &goal, &actions, &far_ctx, None, 32).unwrap();
        assert_eq!(far_plan.action_ids(), vec!["bow_shot"]);
        assert!((far_plan.total_cost - 4.0).abs() < 1e-5);

        // At 1m away, melee_strike (range 2m) is allowed and cheaper (1.0 + 1*0.1 = 1.1).
        let near_ctx = GoapContext::with_agent_position(Vec3::new(9.0, 0.0, 0.0));
        let near_plan =
            plan_goap_astar_with_context(&current, &goal, &actions, &near_ctx, None, 32).unwrap();
        assert_eq!(near_plan.action_ids(), vec!["melee_strike"]);
        assert!((near_plan.total_cost - 1.1).abs() < 1e-5);
    }

    #[test]
    fn multi_step_move_then_interact_with_deferred_range_key() {
        let chest_pos = Vec3::new(12.0, 0.0, 0.0);
        let current = GoapWorldState::new()
            .with_bool("at_chest", false)
            .with_bool("has_key", true)
            .with_bool("has_loot", false);
        let goal = GoapWorldState::new().with_bool("has_loot", true);

        let actions = vec![
            GoapAction::new("move_to_chest", 0.5)
                .with_bool_effect("at_chest", true)
                .with_target(chest_pos, None, 0.25),
            GoapAction::new("open_chest", 1.0)
                .with_bool_precondition("at_chest", true)
                .with_bool_precondition("has_key", true)
                .with_bool_effect("has_loot", true)
                .with_target(chest_pos, Some(2.0), 0.0)
                .with_range_key("at_chest"),
        ];

        let ctx = GoapContext::with_agent_position(Vec3::ZERO);
        let plan = plan_goap_astar_with_context(&current, &goal, &actions, &ctx, None, 32).unwrap();
        assert_eq!(plan.action_ids(), vec!["move_to_chest", "open_chest"]);
        // 0.5 + 12.0 * 0.25 + 1.0 = 4.5
        assert!((plan.total_cost - 4.5).abs() < 1e-5);
    }

    #[test]
    fn bounded_expansions_unreachable_goal_and_invalid_cost_guards() {
        let current = GoapWorldState::new().with_int("step", 0);
        let goal = GoapWorldState::new().with_bool("unreachable", true);
        let actions = vec![GoapAction::new("noop", 1.0).with_bool_effect("other", true)];
        assert_eq!(
            plan_goap_astar(&current, &goal, &actions, 16),
            Err(GoapError::NoValidPlan)
        );

        // Negative cost rejected cleanly.
        let bad = vec![GoapAction::new("cheat", -1.0).with_bool_effect("unreachable", true)];
        assert_eq!(
            plan_goap_astar(&current, &goal, &bad, 16),
            Err(GoapError::InvalidActionCost {
                action_id: "cheat".into(),
                cost: -1.0,
            })
        );

        // Chain longer than expansion budget triggers MaxExpansionsExceeded.
        let chain_goal = GoapWorldState::new().with_bool("done", true);
        let chain = vec![
            GoapAction::new("s1", 1.0).with_bool_effect("a", true),
            GoapAction::new("s2", 1.0)
                .with_bool_precondition("a", true)
                .with_bool_effect("b", true),
            GoapAction::new("s3", 1.0)
                .with_bool_precondition("b", true)
                .with_bool_effect("done", true),
        ];
        assert_eq!(
            plan_goap_astar(&current, &chain_goal, &chain, 1),
            Err(GoapError::MaxExpansionsExceeded(1))
        );
        assert_eq!(
            plan_goap_astar(&current, &chain_goal, &chain, 10)
                .unwrap()
                .action_ids(),
            vec!["s1", "s2", "s3"]
        );
    }
}
