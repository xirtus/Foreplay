//! Compact, deterministic Hierarchical Task Network (HTN) / GOAP planner.
//!
//! Supports compound task decomposition, primitive operators with preconditions/effects,
//! bounded depth & expansion budgets, and runtime precondition invalidation for replanning.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::blackboard::{Blackboard, BlackboardValue};
use crate::finite_math::{fnv1a_init, mix_f32, mix_str, mix_u32, mix_usize, sanitize_f32};

/// Errors produced by [`HtnPlanner`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PlanError {
    #[error("unknown HTN task `{0}`")]
    UnknownTask(String),
    #[error("HTN decomposition exceeded max depth ({0})")]
    MaxDepthExceeded(usize),
    #[error("HTN planner exceeded max node expansions ({0})")]
    MaxExpansionsExceeded(usize),
    #[error("no valid HTN plan found for root task `{0}`")]
    NoValidPlan(String),
}

/// Declarative precondition evaluated against a [`Blackboard`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum WorldCondition {
    Equals { key: String, value: BlackboardValue },
    NotEquals { key: String, value: BlackboardValue },
    GreaterThan { key: String, threshold: f64 },
    LessThan { key: String, threshold: f64 },
    Exists { key: String },
}

impl WorldCondition {
    pub fn evaluate(&self, world: &Blackboard) -> bool {
        match self {
            Self::Equals { key, value } => world.get(key) == Some(value),
            Self::NotEquals { key, value } => world.get(key) != Some(value),
            Self::GreaterThan { key, threshold } => {
                threshold.is_finite()
                    && world
                        .get_number(key)
                        .is_some_and(|v| v.is_finite() && v > *threshold)
            }
            Self::LessThan { key, threshold } => {
                threshold.is_finite()
                    && world
                        .get_number(key)
                        .is_some_and(|v| v.is_finite() && v < *threshold)
            }
            Self::Exists { key } => world.contains(key),
        }
    }
}

/// Declarative world-state mutation applied by a [`PrimitiveTask`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum WorldEffect {
    Set { key: String, value: BlackboardValue },
    AddFloat { key: String, delta: f64 },
    AddInt { key: String, delta: i64 },
    Remove { key: String },
}

impl WorldEffect {
    pub fn apply(&self, world: &mut Blackboard) {
        match self {
            Self::Set { key, value } => {
                world.set(key.clone(), value.clone());
            }
            Self::AddFloat { key, delta } => {
                if delta.is_finite() {
                    let cur = world.get_number(key).unwrap_or(0.0);
                    if cur.is_finite() {
                        let next = cur + *delta;
                        if next.is_finite() {
                            world.set_float(key.clone(), next);
                        }
                    }
                }
            }
            Self::AddInt { key, delta } => {
                let cur = world.get_int(key).unwrap_or(0);
                world.set_int(key.clone(), cur.saturating_add(*delta));
            }
            Self::Remove { key } => {
                world.remove(key);
            }
        }
    }
}

/// Executable leaf operator in an [`HtnDomain`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrimitiveTask {
    pub id: String,
    pub preconditions: Vec<WorldCondition>,
    pub effects: Vec<WorldEffect>,
    pub cost: f32,
    pub duration_ticks: u32,
}

impl PrimitiveTask {
    pub fn preconditions_met(&self, world: &Blackboard) -> bool {
        self.preconditions.iter().all(|c| c.evaluate(world))
    }

    pub fn apply_effects(&self, world: &mut Blackboard) {
        for effect in &self.effects {
            effect.apply(world);
        }
    }
}

/// Ordered decomposition branch inside a [`CompoundTask`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Method {
    pub name: String,
    pub preconditions: Vec<WorldCondition>,
    pub subtasks: Vec<String>,
}

impl Method {
    pub fn preconditions_met(&self, world: &Blackboard) -> bool {
        self.preconditions.iter().all(|c| c.evaluate(world))
    }
}

/// Non-primitive task that decomposes via the first valid [`Method`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompoundTask {
    pub id: String,
    pub methods: Vec<Method>,
}

/// Collection of primitive and compound tasks defining an AI planning domain.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HtnDomain {
    pub primitives: BTreeMap<String, PrimitiveTask>,
    pub compounds: BTreeMap<String, CompoundTask>,
}

impl HtnDomain {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_primitive(&mut self, task: PrimitiveTask) {
        self.primitives.insert(task.id.clone(), task);
    }

    pub fn add_compound(&mut self, task: CompoundTask) {
        self.compounds.insert(task.id.clone(), task);
    }
}

/// Single scheduled primitive operator inside an [`HtnPlan`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanStep {
    pub task_id: String,
    pub remaining_ticks: u32,
}

/// Compiled linear sequence of primitive operators produced by [`HtnPlanner`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HtnPlan {
    pub root_task: String,
    pub steps: Vec<PlanStep>,
    pub current_index: usize,
    pub total_cost: f32,
}

impl HtnPlan {
    pub fn is_complete(&self) -> bool {
        self.current_index >= self.steps.len()
    }

    pub fn current_step(&self) -> Option<&PlanStep> {
        self.steps.get(self.current_index)
    }

    pub fn task_ids(&self) -> Vec<&str> {
        self.steps.iter().map(|s| s.task_id.as_str()).collect()
    }

    /// Computes a canonical FNV-1a state digest over root task, steps, cursor, and total cost.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = fnv1a_init();
        h = mix_str(h, &self.root_task);
        h = mix_usize(h, self.steps.len());
        for step in &self.steps {
            h = mix_str(h, &step.task_id);
            h = mix_u32(h, step.remaining_ticks);
        }
        h = mix_usize(h, self.current_index);
        mix_f32(h, self.total_cost)
    }
}

/// Result of advancing an [`HtnPlan`] by one simulation tick.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlanStepStatus {
    /// Current primitive task is still executing.
    Running(String),
    /// Current primitive task finished and applied its effects.
    StepCompleted(String),
    /// All steps in the plan have completed.
    PlanCompleted,
    /// Current primitive task's preconditions failed; caller should replan.
    Invalidated(String),
}

/// Bounded, deterministic HTN planner and plan runner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HtnPlanner {
    pub max_depth: usize,
    pub max_expansions: usize,
}

impl Default for HtnPlanner {
    fn default() -> Self {
        Self {
            max_depth: 32,
            max_expansions: 512,
        }
    }
}

impl HtnPlanner {
    pub fn new(max_depth: usize, max_expansions: usize) -> Self {
        Self {
            max_depth,
            max_expansions,
        }
    }

    /// Compiles a deterministic primitive plan for `root_task` from the current `world` state.
    pub fn plan(
        &self,
        domain: &HtnDomain,
        root_task: &str,
        world: &Blackboard,
    ) -> Result<HtnPlan, PlanError> {
        let mut expansions = 0usize;
        let tasks = vec![root_task.to_string()];
        let mut out_steps = Vec::new();
        let mut total_cost = 0.0f32;

        match self.decompose(
            domain,
            &tasks,
            world,
            0,
            &mut expansions,
            &mut out_steps,
            &mut total_cost,
        )? {
            true => Ok(HtnPlan {
                root_task: root_task.to_string(),
                steps: out_steps,
                current_index: 0,
                total_cost,
            }),
            false => Err(PlanError::NoValidPlan(root_task.to_string())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decompose(
        &self,
        domain: &HtnDomain,
        pending: &[String],
        world: &Blackboard,
        depth: usize,
        expansions: &mut usize,
        out_steps: &mut Vec<PlanStep>,
        total_cost: &mut f32,
    ) -> Result<bool, PlanError> {
        if pending.is_empty() {
            return Ok(true);
        }
        if depth > self.max_depth {
            return Err(PlanError::MaxDepthExceeded(self.max_depth));
        }
        if *expansions >= self.max_expansions {
            return Err(PlanError::MaxExpansionsExceeded(self.max_expansions));
        }
        *expansions += 1;

        let head = &pending[0];
        let rest = &pending[1..];

        if let Some(prim) = domain.primitives.get(head) {
            if !prim.preconditions_met(world) {
                return Ok(false);
            }
            let mut next_world = world.clone();
            prim.apply_effects(&mut next_world);

            let saved_len = out_steps.len();
            let saved_cost = *total_cost;
            out_steps.push(PlanStep {
                task_id: prim.id.clone(),
                remaining_ticks: prim.duration_ticks.max(1),
            });
            let step_cost = sanitize_f32(prim.cost, 0.0).max(0.0);
            let next_cost = *total_cost + step_cost;
            *total_cost = if next_cost.is_finite() {
                next_cost
            } else {
                f32::MAX
            };

            if self.decompose(
                domain,
                rest,
                &next_world,
                depth,
                expansions,
                out_steps,
                total_cost,
            )? {
                return Ok(true);
            }

            out_steps.truncate(saved_len);
            *total_cost = saved_cost;
            return Ok(false);
        }

        if let Some(comp) = domain.compounds.get(head) {
            for method in &comp.methods {
                if !method.preconditions_met(world) {
                    continue;
                }
                let mut next_pending = Vec::with_capacity(method.subtasks.len() + rest.len());
                next_pending.extend(method.subtasks.iter().cloned());
                next_pending.extend(rest.iter().cloned());

                let saved_len = out_steps.len();
                let saved_cost = *total_cost;

                if self.decompose(
                    domain,
                    &next_pending,
                    world,
                    depth + 1,
                    expansions,
                    out_steps,
                    total_cost,
                )? {
                    return Ok(true);
                }

                out_steps.truncate(saved_len);
                *total_cost = saved_cost;
            }
            return Ok(false);
        }

        Err(PlanError::UnknownTask(head.clone()))
    }

    /// Checks whether the current step of `plan` still satisfies its preconditions.
    pub fn is_plan_valid(&self, domain: &HtnDomain, plan: &HtnPlan, world: &Blackboard) -> bool {
        let Some(step) = plan.current_step() else {
            return true;
        };
        domain
            .primitives
            .get(&step.task_id)
            .is_some_and(|prim| prim.preconditions_met(world))
    }

    /// Advances an active [`HtnPlan`] by one simulation tick, applying effects on step completion.
    pub fn step_plan(
        &self,
        domain: &HtnDomain,
        plan: &mut HtnPlan,
        world: &mut Blackboard,
    ) -> PlanStepStatus {
        let Some(step) = plan.steps.get_mut(plan.current_index) else {
            return PlanStepStatus::PlanCompleted;
        };

        let task_id = step.task_id.clone();
        let Some(prim) = domain.primitives.get(&task_id) else {
            return PlanStepStatus::Invalidated(task_id);
        };

        if !prim.preconditions_met(world) {
            return PlanStepStatus::Invalidated(task_id);
        }

        if step.remaining_ticks > 1 {
            step.remaining_ticks -= 1;
            return PlanStepStatus::Running(task_id);
        }

        step.remaining_ticks = 0;
        prim.apply_effects(world);
        plan.current_index += 1;

        if plan.is_complete() {
            PlanStepStatus::PlanCompleted
        } else {
            PlanStepStatus::StepCompleted(task_id)
        }
    }
}
