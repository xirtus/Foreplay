//! `foreplay-ai`: Universal, deterministic, rollback-ready Rust NPC AI Toolkit.
//!
//! Designed as a fast, cache-friendly Bevy `0.20` ECS alternative to polling-heavy
//! Behavior Trees, combining:
//! - [`Blackboard`]: Deterministic typed `BTreeMap` memory with `FeelSpecKnob` exports.
//! - [`SensoryPerception`] & [`MemoryBank`]: Event-driven sight, hearing, and damage
//!   stimuli with fixed-tick confidence decay (zero polling).
//! - [`EyesAcuityConfig`] & [`GazeController`]: Biophysical foveal vs. peripheral vision,
//!   illumination/shadow/crouch visibility multipliers, and head/eye saccade sweeps.
//! - [`UtilityBrain`]: Parametric response-curve scoring (`Linear`, `Quadratic`,
//!   `Logistic`, `Step`) with hysteresis/inertia and deterministic tie-breaking.
//! - [`brain`]: The decision maker for games: one shared `Mind` of facts, tasks, watches
//!   and curves for each kind of being, and a small `Brain` for each one, with staying
//!   power, weariness, setbacks, steps and reasons that can be read.
//! - [`HtnPlanner`]: Compact Hierarchical Task Network planner with bounded
//!   depth/expansion budgets and runtime precondition replanning.
//! - [`goap::plan_goap_astar`]: True regressive backward-chaining A* GOAP planner with
//!   procedural cost and spatial range checks.
//! - [`CrowdAvoidance`] & [`SidewalkLane`]: Zero-allocation 2D/XZ RVO2/ORCA steering,
//!   bi-directional sidewalk passing bias, and crowd-density speed throttling.
//! - [`FlockSimulation`]: Spatial-hashed 3D Reynolds boids with predator evasion and
//!   aquarium bounds containment.
//! - [`CompanionController`] & [`SquadFormation`]: Tactical squad formations, speed
//!   matching, leash catch-up hysteresis, unstuck teleport gate, and downed-leader revive.
//! - [`StateTreeAsset`], [`StateTreeInstance`], [`SmartObjectRegistry`], &
//!   [`ZoneGraphTopology`]: Clean-room UE 5.9 StateTree HFSM/BT hybrid, atomic SmartObject
//!   slot reservation/expiry, and multi-lane ZoneGraph topology with A\* routing.
//! - [`UnitPossessionDirector`], [`EchelonGroup`], & [`SquadOrder`]: *Battalion Wars 2*-style
//!   zero-momentum-loss consciousness hotswap, 4-echelon tactical command ring, and emergency
//!   auto-swap on fatal damage.
//! - [`EncounterPacingDirector`], [`CombatAttackTokenPool`], & [`SquadCallout`]:
//!   Left 4 Dead / Doom Eternal / Hades intensity-curve pacing director, hard-capped
//!   simultaneous combat attack token pool, and global bark-cooldown squad callouts.
//! - [`NneSequentialModel`], [`NneGruCell`], [`QuantizedInt8DenseLayer`],
//!   [`ObservationSchemaBuilder`], [`MaskedDiscreteAction`], [`LearningAgentsPolicy`], &
//!   [`PpoRolloutBuffer`]: Clean-room UE 5.9 `NNE` zero-alloc portable neural runtime
//!   and `LearningAgents` ego-centric RL / PPO trainer.
//! - [`AiAgentComponent`] & [`AiAgentSnapshot`]: Bevy `0.20` `Component` with bit-exact
//!   rollback snapshot/restore.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

pub mod athena_ecs;
pub mod blackboard;
pub mod brain;
pub mod companion;
pub mod crowd;
pub mod encounter_director;
pub mod eyes;
pub(crate) mod finite_math;
pub mod flock;
pub mod flow_lane;
pub mod goap;
pub mod htn;
pub mod living_routines;
pub mod multiverse_mcts;
pub mod nne_learning_agents;
pub mod perception;
pub mod pollinator_ecology;
pub mod pulls;
mod serde_math;
pub mod statetree_smartobjects;
pub mod tactical_hotswap;
pub mod tactics;
pub mod utility;

use bevy_ecs::prelude::Component;
use bevy_math::Vec3;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use blackboard::{Blackboard, BlackboardValue, EntityId, KnobRange};
pub use companion::{
    CompanionArchetype, CompanionCommand, CompanionConfig, CompanionController,
    CompanionEnvironmentSample, CompanionGait, CompanionStance, CompanionTickOutput, LeaderState,
    SquadFormation, forward_from_yaw, yaw_from_forward,
};
pub use crowd::{CrowdAgent, CrowdAvoidance, CrowdConfig, CrowdGridScratch, MAX_ORCA_NEIGHBORS};
pub use encounter_director::{
    CombatAttackTokenPool, CombatRoleToken, EncounterDirectorConfig, EncounterDirectorDecision,
    EncounterPacingDirector, PacingPhase, PlayerTelemetry, SquadCallout,
};
pub use eyes::{
    BodyPointObservation, EyeDetectionResult, EyeTargetObservation, EyesAcuityConfig,
    GazeController, GazeMode, LightKind, LightSourceSample, SaccadeFixation, VisionZone,
    compute_point_illumination, evaluate_target_visibility,
};
pub use flock::{
    AquariumBounds, FlockConfig, FlockMember, FlockObstacle, FlockSimulation, FlockThreat,
};
pub use flow_lane::{
    FlowLaneConfig, LaneAgentState, LaneProjection, LaneTravelDirection, SidewalkLane,
    compute_density_speed_factor, compute_lane_preferred_velocity, step_lane_crowd,
};
pub use goap::{
    DefaultGoapEvaluator, GoapAction, GoapActionEval, GoapContext, GoapError, GoapPlan,
    GoapPlanStep, GoapProceduralEvaluator, GoapWorldState, plan_goap_astar,
    plan_goap_astar_with_context,
};
pub use htn::{
    CompoundTask, HtnDomain, HtnPlan, HtnPlanner, Method, PlanError, PlanStep, PlanStepStatus,
    PrimitiveTask, WorldCondition, WorldEffect,
};
pub use multiverse_mcts::*;
pub use nne_learning_agents::*;
pub use perception::{
    HearingConfig, MemoryBank, MemoryRecord, SenseKind, SensoryConfig, SensoryPerception,
    SightConfig, StimulusEvent,
};
pub use statetree_smartobjects::{
    ClaimPriority, LaneDirection, LaneId, LaneLinkKind, SelectionBehavior, SlotClaimHandle,
    SmartObjectClaimQuery, SmartObjectDef, SmartObjectError, SmartObjectId, SmartObjectInstance,
    SmartObjectRegistry, SmartObjectSlot, SmartObjectSlotState, SmartObjectSlotTemplate,
    SmartObjectUseOutcome, StateNode, StateNodeId, StateRunStatus, StateTarget, StateTransition,
    StateTransitionTrigger, StateTreeAsset, StateTreeError, StateTreeEvent, StateTreeInstance,
    StateTreeStepOutput, TagMergingPolicy, TransitionPriority, ZoneGraphTopology, ZoneLane,
    ZoneLaneLink, ZoneLaneRoute, ZoneLaneRouteStep,
};
pub use tactical_hotswap::{
    COMMAND_RING_ECHELON_COUNT, CameraWarpBlend, DamageOutcome, DirectorTickOutput, EchelonFilter,
    EchelonGroup, HotswapOutcome, SquadOrder, TacticalHotswapConfig, TacticalHotswapError,
    TacticalUnitClass, TacticalUnitState, UnitControlMode, UnitFaction, UnitPossessionDirector,
    UnitPossessionSnapshot,
};
pub use tactics::{
    CombatSlotAllocator, CombatSlotAssignment, CombatSlotKind, NpcSchedule, ScheduleBlock,
    SlotRequestOutcome, normalize_solar_hour,
};
pub use utility::{Consideration, ResponseCurve, UtilityAction, UtilityBrain, UtilityDecision};

/// Errors returned by [`AiAgentComponent`] high-level operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AiError {
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error("no root HTN task configured on AI agent")]
    NoRootTask,
}

/// Summary of decisions produced during a single [`AiAgentComponent::step_tick`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AiTickOutput {
    pub tick: u64,
    pub selected_utility: Option<UtilityDecision>,
    pub plan_status: Option<PlanStepStatus>,
    pub replanned: bool,
}

/// Bit-exact serializable rollback snapshot of an [`AiAgentComponent`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AiAgentSnapshot {
    pub tick: u64,
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    #[serde(with = "serde_math::vec3")]
    pub forward: Vec3,
    #[serde(with = "serde_math::vec3")]
    pub velocity: Vec3,
    pub blackboard: Blackboard,
    pub perception: SensoryPerception,
    pub utility_brain: UtilityBrain,
    pub planner: HtnPlanner,
    pub root_task: Option<String>,
    pub active_plan: Option<HtnPlan>,
}

/// Per-entity Bevy `0.20` ECS Universal AI Agent component.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AiAgentComponent {
    pub tick: u64,
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    #[serde(with = "serde_math::vec3")]
    pub forward: Vec3,
    #[serde(with = "serde_math::vec3")]
    pub velocity: Vec3,
    pub blackboard: Blackboard,
    pub perception: SensoryPerception,
    pub utility_brain: UtilityBrain,
    pub planner: HtnPlanner,
    pub root_task: Option<String>,
    pub active_plan: Option<HtnPlan>,
}

impl Default for AiAgentComponent {
    fn default() -> Self {
        Self {
            tick: 0,
            position: Vec3::ZERO,
            forward: Vec3::NEG_Z,
            velocity: Vec3::ZERO,
            blackboard: Blackboard::new(),
            perception: SensoryPerception::default(),
            utility_brain: UtilityBrain::default(),
            planner: HtnPlanner::default(),
            root_task: None,
            active_plan: None,
        }
    }
}

impl AiAgentComponent {
    pub fn new(position: Vec3, forward: Vec3) -> Self {
        Self {
            position: finite_math::sanitize_vec3(position, Vec3::ZERO),
            forward: finite_math::sanitize_unit_vec3(forward, Vec3::NEG_Z),
            ..Self::default()
        }
    }

    /// Event-driven sensory ingestion (no polling). Returns `true` if the stimulus was perceived.
    pub fn on_stimulus(&mut self, event: &StimulusEvent) -> bool {
        let perceived =
            self.perception
                .process_stimulus(self.position, self.forward, self.tick, event);
        if perceived && let Some(top) = self.perception.memory.highest_threat() {
            self.blackboard.set_entity("primary_threat", top.source);
            self.blackboard
                .set_float("primary_threat_confidence", f64::from(top.confidence));
            self.blackboard
                .set_vec3("primary_threat_pos", top.last_known_position);
        }
        perceived
    }

    /// Forces an immediate HTN plan compilation from `root_task`.
    pub fn replan(&mut self, domain: &HtnDomain) -> Result<&HtnPlan, AiError> {
        let root = self.root_task.as_deref().ok_or(AiError::NoRootTask)?;
        let plan = self.planner.plan(domain, root, &self.blackboard)?;
        self.active_plan = Some(plan);
        Ok(self.active_plan.as_ref().expect("just inserted plan"))
    }

    /// Advances the agent by one deterministic fixed simulation tick:
    /// 1. Decays sensory memory confidence.
    /// 2. Evaluates [`UtilityBrain`] considerations with hysteresis.
    /// 3. Validates/replans and advances the active [`HtnPlan`] (when `domain` is provided).
    pub fn step_tick(&mut self, domain: Option<&HtnDomain>) -> AiTickOutput {
        self.tick = self.tick.saturating_add(1);
        self.perception.step_tick();

        if let Some(top) = self.perception.memory.highest_threat() {
            self.blackboard.set_entity("primary_threat", top.source);
            self.blackboard
                .set_float("primary_threat_confidence", f64::from(top.confidence));
            self.blackboard
                .set_vec3("primary_threat_pos", top.last_known_position);
        } else {
            self.blackboard.remove("primary_threat");
            self.blackboard.remove("primary_threat_pos");
            self.blackboard.set_float("primary_threat_confidence", 0.0);
        }

        let selected_utility = self.utility_brain.select(&self.blackboard);
        let mut replanned = false;
        let mut plan_status = None;

        if let Some(dom) = domain {
            let needs_plan = match &self.active_plan {
                None => true,
                Some(plan) => {
                    plan.is_complete() || !self.planner.is_plan_valid(dom, plan, &self.blackboard)
                }
            };

            if needs_plan && let Some(root) = self.root_task.as_deref() {
                match self.planner.plan(dom, root, &self.blackboard) {
                    Ok(new_plan) => {
                        self.active_plan = Some(new_plan);
                        replanned = true;
                    }
                    Err(_) => {
                        self.active_plan = None;
                    }
                }
            }

            if let Some(plan) = &mut self.active_plan {
                let status = self.planner.step_plan(dom, plan, &mut self.blackboard);
                if matches!(
                    status,
                    PlanStepStatus::PlanCompleted | PlanStepStatus::Invalidated(_)
                ) {
                    self.active_plan = None;
                }
                plan_status = Some(status);
            }
        }

        AiTickOutput {
            tick: self.tick,
            selected_utility,
            plan_status,
            replanned,
        }
    }

    /// Exports blackboard and sensory tuning parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    pub fn to_feel_spec_knobs(&self, prefix: &str) -> Vec<FeelSpecKnob> {
        let mut knobs = self.blackboard.to_feel_spec_knobs(prefix);
        knobs.extend(self.perception.config.to_feel_spec_knobs(prefix));
        knobs
    }

    /// Captures a bit-exact rollback snapshot.
    pub fn snapshot(&self) -> AiAgentSnapshot {
        AiAgentSnapshot {
            tick: self.tick,
            position: self.position,
            forward: self.forward,
            velocity: self.velocity,
            blackboard: self.blackboard.clone(),
            perception: self.perception.clone(),
            utility_brain: self.utility_brain.clone(),
            planner: self.planner,
            root_task: self.root_task.clone(),
            active_plan: self.active_plan.clone(),
        }
    }

    /// Restores a bit-exact rollback snapshot.
    pub fn restore(&mut self, snap: AiAgentSnapshot) {
        self.tick = snap.tick;
        self.position = snap.position;
        self.forward = snap.forward;
        self.velocity = snap.velocity;
        self.blackboard = snap.blackboard;
        self.perception = snap.perception;
        self.utility_brain = snap.utility_brain;
        self.planner = snap.planner;
        self.root_task = snap.root_task;
        self.active_plan = snap.active_plan;
    }

    /// Computes a canonical FNV-1a state digest across kinematics, blackboard, perception,
    /// utility brain, planner configuration, and active HTN plan.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = finite_math::fnv1a_init();
        h = finite_math::mix_u64(h, self.tick);
        h = finite_math::mix_vec3(h, self.position);
        h = finite_math::mix_vec3(h, self.forward);
        h = finite_math::mix_vec3(h, self.velocity);
        h = finite_math::mix_u64(h, self.blackboard.state_digest());
        h = finite_math::mix_u64(h, self.perception.state_digest());
        h = finite_math::mix_u64(h, self.utility_brain.state_digest());
        h = finite_math::mix_usize(h, self.planner.max_depth);
        h = finite_math::mix_usize(h, self.planner.max_expansions);
        match &self.root_task {
            Some(root) => {
                h = finite_math::mix_u8(h, 1);
                h = finite_math::mix_str(h, root);
            }
            None => {
                h = finite_math::mix_u8(h, 0);
            }
        }
        match &self.active_plan {
            Some(plan) => {
                h = finite_math::mix_u8(h, 1);
                h = finite_math::mix_u64(h, plan.state_digest());
            }
            None => {
                h = finite_math::mix_u8(h, 0);
            }
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec2;

    #[test]
    fn blackboard_typed_access_and_feel_spec_knobs() {
        let mut bb = Blackboard::new();
        bb.set_bool("in_combat", true);
        bb.set_int("ammo", 12);
        bb.define_float_knob(
            "aggression",
            0.75,
            0.0,
            1.0,
            "ratio",
            "NPC offensive aggression bias",
        );
        bb.set_vec3("home", Vec3::new(1.0, 2.0, 3.0));
        bb.set_str("role", "guardian");
        bb.set_entity("target", EntityId(42));

        assert_eq!(bb.get_bool("in_combat"), Some(true));
        assert_eq!(bb.get_int("ammo"), Some(12));
        assert_eq!(bb.get_float("aggression"), Some(0.75));
        assert_eq!(bb.get_vec3("home"), Some(Vec3::new(1.0, 2.0, 3.0)));
        assert_eq!(bb.get_str("role"), Some("guardian"));
        assert_eq!(bb.get_entity("target"), Some(EntityId(42)));

        let knobs = bb.to_feel_spec_knobs("npc");
        assert_eq!(knobs.len(), 2);
        assert!(knobs.iter().any(|k| {
            k.key == "npc.aggression" && k.unit == "ratio" && (k.default_value - 0.75).abs() < 1e-9
        }));
    }

    #[test]
    fn event_driven_perception_cone_occlusion_hearing_damage_and_decay() {
        let config = SensoryConfig {
            sight: SightConfig {
                range: 15.0,
                half_fov_radians: std::f32::consts::FRAC_PI_4,
                peripheral_range: 1.5,
            },
            hearing: HearingConfig {
                max_range: 12.0,
                min_priority: 2,
            },
            decay_per_tick: 0.2,
            forget_threshold: 0.1,
            max_memories: 4,
        };
        let mut perception = SensoryPerception::new(config);
        let pos = Vec3::ZERO;
        let fwd = Vec3::NEG_Z;

        // Occluded sight event is rejected.
        let occluded = StimulusEvent {
            source: EntityId(1),
            sense: SenseKind::Sight,
            position: Vec3::new(0.0, 0.0, -5.0),
            strength: 1.0,
            priority: 1,
            occluded: true,
        };
        assert!(!perception.process_stimulus(pos, fwd, 1, &occluded));

        // Out-of-cone sight event (behind observer) is rejected.
        let behind = StimulusEvent {
            occluded: false,
            position: Vec3::new(0.0, 0.0, 8.0),
            ..occluded
        };
        assert!(!perception.process_stimulus(pos, fwd, 1, &behind));

        // In-cone, unoccluded sight event is perceived.
        let visible = StimulusEvent {
            occluded: false,
            position: Vec3::new(1.0, 0.0, -5.0),
            ..occluded
        };
        assert!(perception.process_stimulus(pos, fwd, 1, &visible));
        assert!(perception.memory.get(EntityId(1)).is_some());

        // Low-priority sound is ignored; high-priority sound within range is heard.
        let quiet_noise = StimulusEvent {
            source: EntityId(2),
            sense: SenseKind::Hearing,
            position: Vec3::new(4.0, 0.0, 0.0),
            strength: 1.0,
            priority: 1,
            occluded: true,
        };
        assert!(!perception.process_stimulus(pos, fwd, 2, &quiet_noise));

        let loud_noise = StimulusEvent {
            priority: 5,
            ..quiet_noise
        };
        assert!(perception.process_stimulus(pos, fwd, 2, &loud_noise));
        assert!(perception.memory.get(EntityId(2)).is_some());

        // Damage stimulus always registers at max confidence regardless of occlusion/angle.
        let dmg = StimulusEvent {
            source: EntityId(3),
            sense: SenseKind::Damage,
            position: Vec3::new(0.0, 0.0, 50.0),
            strength: 25.0,
            priority: 4,
            occluded: true,
        };
        assert!(perception.process_stimulus(pos, fwd, 3, &dmg));
        assert_eq!(
            perception.memory.highest_threat().map(|r| r.source),
            Some(EntityId(3))
        );

        // Decay ticks eventually forget all memories deterministically.
        for _ in 0..6 {
            perception.step_tick();
        }
        assert!(perception.memory.is_empty());
    }

    #[test]
    fn utility_response_curves_hysteresis_inertia_and_tie_breaking() {
        // Verify all 4 response curve families.
        assert!(
            (ResponseCurve::Linear {
                slope: 1.0,
                intercept: 0.0
            }
            .evaluate(0.4)
                - 0.4)
                .abs()
                < 1e-9
        );
        assert!(
            (ResponseCurve::Quadratic {
                exponent: 2.0,
                slope: 1.0,
                x_shift: 0.0,
                y_shift: 0.0
            }
            .evaluate(0.5)
                - 0.25)
                .abs()
                < 1e-9
        );
        assert!(
            (ResponseCurve::Logistic {
                steepness: 10.0,
                midpoint: 0.5
            }
            .evaluate(0.5)
                - 0.5)
                .abs()
                < 1e-9
        );
        assert_eq!(
            ResponseCurve::Step {
                threshold: 0.5,
                low: 0.1,
                high: 0.9
            }
            .evaluate(0.49),
            0.1
        );
        assert_eq!(
            ResponseCurve::Step {
                threshold: 0.5,
                low: 0.1,
                high: 0.9
            }
            .evaluate(0.5),
            0.9
        );

        let mut bb = Blackboard::new();
        bb.set_float("threat", 0.60);
        bb.set_float("health", 0.60);

        let mut brain = UtilityBrain {
            switch_threshold: 0.05,
            ..UtilityBrain::default()
        };
        brain.add_action(UtilityAction {
            id: "attack".into(),
            base_weight: 1.0,
            inertia_bonus: 0.10,
            priority: 10,
            considerations: vec![Consideration {
                blackboard_key: "threat".into(),
                min_input: 0.0,
                max_input: 1.0,
                curve: ResponseCurve::Linear {
                    slope: 1.0,
                    intercept: 0.0,
                },
                invert: false,
            }],
        });
        brain.add_action(UtilityAction {
            id: "retreat".into(),
            base_weight: 1.0,
            inertia_bonus: 0.05,
            priority: 5,
            considerations: vec![Consideration {
                blackboard_key: "health".into(),
                min_input: 0.0,
                max_input: 1.0,
                curve: ResponseCurve::Linear {
                    slope: 1.0,
                    intercept: 0.0,
                },
                invert: true,
            }],
        });

        // Initial selection picks "attack" (0.60 vs 0.40).
        let d1 = brain.select(&bb).unwrap();
        assert_eq!(d1.action_id, "attack");

        // Health drops so retreat is 0.65 vs attack's base 0.60, but attack has +0.10 inertia -> 0.70.
        bb.set_float("health", 0.35);
        let d2 = brain.select(&bb).unwrap();
        assert_eq!(d2.action_id, "attack");

        // Health drops further so retreat reaches 0.90, overcoming inertia + switch_threshold.
        bb.set_float("health", 0.10);
        let d3 = brain.select(&bb).unwrap();
        assert_eq!(d3.action_id, "retreat");

        // Tie-breaking check: identical scores choose higher priority.
        let mut tie_brain = UtilityBrain::new();
        tie_brain.add_action(UtilityAction {
            id: "alpha".into(),
            base_weight: 1.0,
            inertia_bonus: 0.0,
            priority: 1,
            considerations: vec![],
        });
        tie_brain.add_action(UtilityAction {
            id: "beta".into(),
            base_weight: 1.0,
            inertia_bonus: 0.0,
            priority: 5,
            considerations: vec![],
        });
        assert_eq!(tie_brain.select(&bb).unwrap().action_id, "beta");
    }

    fn combat_htn_domain() -> HtnDomain {
        let mut domain = HtnDomain::new();

        domain.add_primitive(PrimitiveTask {
            id: "reload".into(),
            preconditions: vec![WorldCondition::LessThan {
                key: "ammo".into(),
                threshold: 1.0,
            }],
            effects: vec![WorldEffect::Set {
                key: "ammo".into(),
                value: BlackboardValue::Int(6),
            }],
            cost: 1.0,
            duration_ticks: 2,
        });
        domain.add_primitive(PrimitiveTask {
            id: "shoot".into(),
            preconditions: vec![WorldCondition::GreaterThan {
                key: "ammo".into(),
                threshold: 0.0,
            }],
            effects: vec![
                WorldEffect::AddInt {
                    key: "ammo".into(),
                    delta: -1,
                },
                WorldEffect::Set {
                    key: "target_hit".into(),
                    value: BlackboardValue::Bool(true),
                },
            ],
            cost: 1.5,
            duration_ticks: 1,
        });
        domain.add_primitive(PrimitiveTask {
            id: "melee_strike".into(),
            preconditions: vec![],
            effects: vec![WorldEffect::Set {
                key: "target_hit".into(),
                value: BlackboardValue::Bool(true),
            }],
            cost: 2.0,
            duration_ticks: 1,
        });

        domain.add_compound(CompoundTask {
            id: "engage_enemy".into(),
            methods: vec![
                Method {
                    name: "ranged_ready".into(),
                    preconditions: vec![WorldCondition::GreaterThan {
                        key: "ammo".into(),
                        threshold: 0.0,
                    }],
                    subtasks: vec!["shoot".into()],
                },
                Method {
                    name: "reload_then_shoot".into(),
                    preconditions: vec![WorldCondition::Equals {
                        key: "has_magazines".into(),
                        value: BlackboardValue::Bool(true),
                    }],
                    subtasks: vec!["reload".into(), "shoot".into()],
                },
                Method {
                    name: "fallback_melee".into(),
                    preconditions: vec![],
                    subtasks: vec!["melee_strike".into()],
                },
            ],
        });

        domain
    }

    #[test]
    fn htn_planning_execution_and_dynamic_replanning() {
        let domain = combat_htn_domain();
        let planner = HtnPlanner::default();
        let mut world = Blackboard::new();
        world.set_int("ammo", 0);
        world.set_bool("has_magazines", true);

        let mut plan = planner.plan(&domain, "engage_enemy", &world).unwrap();
        assert_eq!(plan.task_ids(), vec!["reload", "shoot"]);

        // Tick 1 of reload (duration 2).
        assert_eq!(
            planner.step_plan(&domain, &mut plan, &mut world),
            PlanStepStatus::Running("reload".into())
        );

        // External world event gives ammo mid-reload -> invalidates reload precondition!
        world.set_int("ammo", 3);
        assert!(!planner.is_plan_valid(&domain, &plan, &world));
        assert_eq!(
            planner.step_plan(&domain, &mut plan, &mut world),
            PlanStepStatus::Invalidated("reload".into())
        );

        // Replanning immediately picks the direct "shoot" method.
        let mut replanned = planner.plan(&domain, "engage_enemy", &world).unwrap();
        assert_eq!(replanned.task_ids(), vec!["shoot"]);
        assert_eq!(
            planner.step_plan(&domain, &mut replanned, &mut world),
            PlanStepStatus::PlanCompleted
        );
        assert_eq!(world.get_int("ammo"), Some(2));
        assert_eq!(world.get_bool("target_hit"), Some(true));
    }

    #[test]
    fn htn_bounded_depth_and_unknown_task_errors() {
        let mut domain = HtnDomain::new();
        domain.add_compound(CompoundTask {
            id: "loop_a".into(),
            methods: vec![Method {
                name: "recurse".into(),
                preconditions: vec![],
                subtasks: vec!["loop_a".into()],
            }],
        });

        let planner = HtnPlanner::new(4, 100);
        let world = Blackboard::new();
        assert_eq!(
            planner.plan(&domain, "loop_a", &world),
            Err(PlanError::MaxDepthExceeded(4))
        );
        assert_eq!(
            planner.plan(&domain, "does_not_exist", &world),
            Err(PlanError::UnknownTask("does_not_exist".into()))
        );
    }

    #[test]
    fn rvo_crowd_avoidance_zero_collisions_across_16_agents() {
        const N: usize = 16;
        let circle_radius = 10.0f32;
        let agent_radius = 0.45f32;
        let max_speed = 3.0f32;

        let mut agents = [CrowdAgent {
            id: EntityId(0),
            position: Vec2::ZERO,
            velocity: Vec2::ZERO,
            preferred_velocity: Vec2::ZERO,
            radius: agent_radius,
            max_speed,
        }; N];
        let mut goals = [Vec2::ZERO; N];
        let mut scratch = [Vec2::ZERO; N];

        for i in 0..N {
            let angle = (i as f32) * std::f32::consts::TAU / (N as f32);
            let pos = Vec2::new(angle.cos(), angle.sin()) * circle_radius;
            agents[i].id = EntityId(i as u64 + 1);
            agents[i].position = pos;
            goals[i] = -pos;
        }

        let crowd = CrowdAvoidance::new(CrowdConfig {
            neighbor_dist: 6.0,
            time_horizon: 2.0,
            dt: 1.0 / 30.0,
            safety_margin: 0.04,
        });

        // Simulate 360 ticks (12 seconds) of antipodal circle crossing with zero heap allocations.
        for _tick in 0..360 {
            for i in 0..N {
                let to_goal = goals[i] - agents[i].position;
                let dist = to_goal.length();
                agents[i].preferred_velocity = if dist > 0.05 {
                    to_goal.normalize_or_zero() * max_speed.min(dist * 3.0)
                } else {
                    Vec2::ZERO
                };
            }

            crowd.step_positions(&mut agents, &mut scratch);

            // Verify ZERO collisions between any pair of the 16 agents on every single tick.
            for i in 0..N {
                for j in (i + 1)..N {
                    let dist = (agents[j].position - agents[i].position).length();
                    let min_sep = agents[i].radius + agents[j].radius;
                    assert!(
                        dist >= min_sep - 1e-3,
                        "collision between agent {i} and {j}: dist={dist}, min_sep={min_sep}"
                    );
                }
            }
        }

        // Verify all 16 agents crossed the center and reached near their antipodal goals.
        for i in 0..N {
            let remaining = (goals[i] - agents[i].position).length();
            assert!(
                remaining < 1.5,
                "agent {i} failed to reach antipodal goal: remaining={remaining}"
            );
        }
    }

    #[test]
    fn ai_agent_component_bit_exact_rollback_snapshot_restore() {
        let domain = combat_htn_domain();
        let mut agent = AiAgentComponent::new(Vec3::ZERO, Vec3::NEG_Z);
        agent.blackboard.set_int("ammo", 0);
        agent.blackboard.set_bool("has_magazines", true);
        agent.root_task = Some("engage_enemy".into());
        agent.utility_brain.add_action(UtilityAction {
            id: "fight".into(),
            base_weight: 1.0,
            inertia_bonus: 0.1,
            priority: 1,
            considerations: vec![Consideration {
                blackboard_key: "primary_threat_confidence".into(),
                min_input: 0.0,
                max_input: 1.0,
                curve: ResponseCurve::Linear {
                    slope: 1.0,
                    intercept: 0.0,
                },
                invert: false,
            }],
        });

        let snap = agent.snapshot();

        // Mutate state through perception + multiple ticks.
        let seen = agent.on_stimulus(&StimulusEvent {
            source: EntityId(99),
            sense: SenseKind::Sight,
            position: Vec3::new(0.0, 0.0, -4.0),
            strength: 1.0,
            priority: 3,
            occluded: false,
        });
        assert!(seen);

        let out1 = agent.step_tick(Some(&domain));
        assert!(out1.replanned);
        assert_eq!(
            out1.selected_utility.as_ref().map(|d| d.action_id.as_str()),
            Some("fight")
        );
        agent.step_tick(Some(&domain));
        agent.step_tick(Some(&domain));
        assert_eq!(agent.tick, 3);
        assert_eq!(agent.blackboard.get_bool("target_hit"), Some(true));

        // Rollback to snapshot and verify bit-exact equality & identical deterministic replay.
        let post_run = agent.clone();
        agent.restore(snap);
        assert_eq!(agent.tick, 0);
        assert!(agent.perception.memory.is_empty());
        assert_eq!(agent.blackboard.get_int("ammo"), Some(0));
        assert_eq!(agent.blackboard.get_bool("target_hit"), None);

        agent.on_stimulus(&StimulusEvent {
            source: EntityId(99),
            sense: SenseKind::Sight,
            position: Vec3::new(0.0, 0.0, -4.0),
            strength: 1.0,
            priority: 3,
            occluded: false,
        });
        agent.step_tick(Some(&domain));
        agent.step_tick(Some(&domain));
        agent.step_tick(Some(&domain));
        assert_eq!(agent, post_run);
    }

    #[test]
    fn eyes_perception_bridge_and_feel_spec_knobs_integration() {
        let eyes_cfg = EyesAcuityConfig::default();
        assert_eq!(eyes_cfg.to_feel_spec_knobs("guard").len(), 4);

        let mut perception = SensoryPerception::default();
        let target = EyeTargetObservation::new(EntityId(77), Vec3::new(0.0, 0.0, -10.0));
        let res =
            perception.process_eyes_observation(&eyes_cfg, Vec3::ZERO, Vec3::NEG_Z, 5, 3, &target);
        assert!(res.detected);
        assert_eq!(res.zone, Some(VisionZone::Foveal));
        let mem = perception.memory.get(EntityId(77)).unwrap();
        assert_eq!(mem.last_sense, SenseKind::Sight);
        assert_eq!(mem.last_perceived_tick, 5);
    }
}
