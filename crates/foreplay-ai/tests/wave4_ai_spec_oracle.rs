#![forbid(unsafe_code)]
//! Wave 4 (`foreplay-ai`) headless spec-sheet oracle harnesses, Kintsugi regression
//! suite (`W4-AI-G1..W4-AI-G9`), 0-ULP JSON round-trip verifier, and throughput bench.

use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::Instant;

use bevy_math::{Quat, Vec3};
use foreplay_ai::encounter_director::{
    AuthoredChallenge, ChallengeDirector, ChallengeDirectorConfig, ChallengeObservation,
};
use foreplay_ai::living_routines::{
    ActionChannel, AgentLifespan, AgentMemeBank, ChannelCandidate, Chronotype, ClueKind,
    EvidenceLedger, GossipGraph, MemeToken, OrthogonalChannelArbiter, RoutineBlock,
    RoutineSchedule, Season, SmartObjectAffordance, SmartObjectAffordanceRegistry, SocialEdge,
    WorldClock,
};
use foreplay_ai::{
    AiAgentComponent, Blackboard, BlackboardValue, ClaimPriority, CombatAttackTokenPool,
    CombatRoleToken, CompanionController, CompanionEnvironmentSample, CompoundTask, Consideration,
    EncounterDirectorConfig, EncounterPacingDirector, EntityId, GoapAction, GoapContext, GoapError,
    GoapWorldState, HearingConfig, HtnDomain, HtnPlanner, LaneId, LeaderState, MemoryBank,
    MemoryRecord, Method, PlayerTelemetry, PrimitiveTask, ResponseCurve, SelectionBehavior,
    SenseKind, SensoryConfig, SensoryPerception, SightConfig, SmartObjectClaimQuery,
    SmartObjectDef, SmartObjectError, SmartObjectRegistry, SmartObjectSlotTemplate, SquadFormation,
    StateRunStatus, StateTransition, StateTransitionTrigger, StateTreeAsset, StateTreeInstance,
    StimulusEvent, UtilityAction, UtilityBrain, WorldCondition, WorldEffect, ZoneGraphTopology,
    ZoneLane, plan_goap_astar_with_context,
};
use foreplay_ir::oracle_trace::{
    OracleFrame, OracleTolerance, OracleTrace, SpecSheetHarness, diff_traces,
    verify_sheet_determinism_and_finiteness,
};

// ============================================================================
// 1. Canonical Oracle Harnesses (7 Sheets)
// ============================================================================

struct SheetAiUtilityBlackboardHarness;

impl SpecSheetHarness for SheetAiUtilityBlackboardHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_ai_utility_blackboard"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), 60, seed);
        let bias = ((seed % 17) as f64) * 0.01;

        let mut bb = Blackboard::new();
        bb.define_float_knob(
            "aggression",
            0.5 + bias,
            0.0,
            1.0,
            "ratio",
            "baseline aggression",
        );
        bb.set_float("threat", 0.2 + bias);
        bb.set_float("health", 0.9);
        bb.set_float("stamina", 0.8);

        let mut brain = UtilityBrain {
            switch_threshold: 0.05,
            tie_epsilon: 1e-6,
            ..UtilityBrain::default()
        };
        brain.add_action(UtilityAction {
            id: "attack".into(),
            base_weight: 1.0,
            inertia_bonus: 0.08,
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
            priority: 8,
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
        brain.add_action(UtilityAction {
            id: "patrol".into(),
            base_weight: 0.55,
            inertia_bonus: 0.02,
            priority: 3,
            considerations: vec![Consideration {
                blackboard_key: "stamina".into(),
                min_input: 0.0,
                max_input: 1.0,
                curve: ResponseCurve::Step {
                    threshold: 0.3,
                    low: 0.1,
                    high: 0.8,
                },
                invert: false,
            }],
        });

        let mut prev_action: Option<String> = None;
        for tick in 0..48u64 {
            let phase = (tick as f64) / 48.0;
            let threat = (0.15 + bias + 0.75 * (1.0 - (2.0 * phase - 1.0).abs())).clamp(0.0, 1.0);
            let health = (0.95 - 0.85 * phase).clamp(0.05, 1.0);
            bb.set_float("threat", threat);
            bb.set_float("health", health);

            let decision = brain.select(&bb);
            let score = decision.as_ref().map_or(0.0, |d| d.score);
            let chosen = decision
                .as_ref()
                .map_or_else(|| "none".to_string(), |d| d.action_id.clone());

            let digest = bb.state_digest() ^ brain.state_digest().rotate_left(19);
            let mut frame = OracleFrame::new(tick, digest)
                .with_scalar("threat", threat)
                .with_scalar("health", health)
                .with_scalar("selected_score", score)
                .with_counter("knobs_count", bb.to_feel_spec_knobs("ai").len() as i64)
                .with_tag(format!("action:{chosen}"));

            if prev_action.as_deref() != Some(chosen.as_str()) {
                frame = frame.with_event(format!("switch:{chosen}"));
                prev_action = Some(chosen);
            }
            trace.push_frame(frame);
        }
        trace
    }
}

struct SheetAiPerceptionMemoryHarness;

impl SpecSheetHarness for SheetAiPerceptionMemoryHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_ai_perception_memory"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), 60, seed);
        let offset = ((seed % 7) as f32) * 0.25;

        let mut perception = SensoryPerception::new(SensoryConfig {
            sight: SightConfig {
                range: 20.0,
                half_fov_radians: std::f32::consts::FRAC_PI_3,
                peripheral_range: 2.0,
            },
            hearing: HearingConfig {
                max_range: 16.0,
                min_priority: 2,
            },
            decay_per_tick: 0.04,
            forget_threshold: 0.08,
            max_memories: 4,
        });

        let observer_pos = Vec3::ZERO;
        let observer_fwd = Vec3::NEG_Z;

        for tick in 0..48u64 {
            let mut events = Vec::new();
            if tick == 2 {
                let seen = perception.process_stimulus(
                    observer_pos,
                    observer_fwd,
                    tick,
                    &StimulusEvent {
                        source: EntityId(10),
                        sense: SenseKind::Sight,
                        position: Vec3::new(offset, 0.0, -6.0),
                        strength: 0.9,
                        priority: 2,
                        occluded: false,
                    },
                );
                if seen {
                    events.push("perceived_sight");
                }
            }
            if tick == 10 {
                let heard = perception.process_stimulus(
                    observer_pos,
                    observer_fwd,
                    tick,
                    &StimulusEvent {
                        source: EntityId(20),
                        sense: SenseKind::Hearing,
                        position: Vec3::new(5.0 + offset, 0.0, 0.0),
                        strength: 1.0,
                        priority: 4,
                        occluded: true,
                    },
                );
                if heard {
                    events.push("perceived_hearing");
                }
            }
            if tick == 18 {
                let hit = perception.process_stimulus(
                    observer_pos,
                    observer_fwd,
                    tick,
                    &StimulusEvent {
                        source: EntityId(30),
                        sense: SenseKind::Damage,
                        position: Vec3::new(0.0, 0.0, 12.0 + offset),
                        strength: 18.0,
                        priority: 5,
                        occluded: true,
                    },
                );
                if hit {
                    events.push("perceived_damage");
                }
            }

            perception.step_tick();

            let (top_threat, top_conf) =
                perception.memory.highest_threat().map_or((0.0, 0.0), |r| {
                    (f64::from(r.threat_level), f64::from(r.confidence))
                });
            let digest =
                perception.state_digest() ^ perception.memory.state_digest().rotate_left(13);
            let mut frame = OracleFrame::new(tick, digest)
                .with_scalar("top_threat", top_threat)
                .with_scalar("top_confidence", top_conf)
                .with_counter("memory_count", perception.memory.len() as i64)
                .with_tag(if perception.memory.is_empty() {
                    "memory:empty"
                } else {
                    "memory:active"
                });
            for ev in events {
                frame = frame.with_event(ev);
            }
            trace.push_frame(frame);
        }
        trace
    }
}

struct SheetAiCompanionSystemHarness;

impl SpecSheetHarness for SheetAiCompanionSystemHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_ai_companion_system"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), 10, seed);
        let z_offset = (seed % 5) as f32;

        let mut ctrl = CompanionController::new(
            Vec3::new(0.0, 0.0, 12.0 + z_offset),
            SquadFormation::Wedge,
            0,
            3,
        );
        ctrl.config.revive_duration_secs = 1.0;

        let mut leader = LeaderState::new(EntityId(1), Vec3::ZERO, 0.0, 3.0, false);
        let env = CompanionEnvironmentSample::default();

        for tick in 0..60u64 {
            if tick < 25 {
                leader.downed = false;
                leader.speed_mps = 3.0;
                leader.position += Vec3::new(0.0, 0.0, -0.3);
            } else if tick < 48 {
                leader.downed = true;
                leader.speed_mps = 0.0;
            } else {
                leader.downed = false;
                leader.speed_mps = 2.0;
            }

            let out = ctrl.step_kinematic(0.1, &leader, &env);
            let mut frame = OracleFrame::new(tick, ctrl.state_digest())
                .with_scalar("pos_x", f64::from(ctrl.position.x))
                .with_scalar("pos_z", f64::from(ctrl.position.z))
                .with_scalar("speed_mps", f64::from(out.current_speed_mps))
                .with_scalar("slot_error", f64::from(out.slot_error_meters))
                .with_scalar("revive_progress", f64::from(out.revive_progress))
                .with_tag(format!("gait:{:?}", out.gait));

            if out.catchup_active {
                frame = frame.with_tag("catchup");
            }
            if out.revive_active {
                frame = frame.with_tag("revive_active");
            }
            if out.preempted_for_revive {
                frame = frame.with_event("preempted_for_revive");
            }
            if out.revive_completed {
                frame = frame.with_event("revive_completed");
            }
            if out.teleported {
                frame = frame.with_event("teleported");
            }
            trace.push_frame(frame);
        }
        trace
    }
}

struct SheetAiStateTreeSmartObjectsHarness;

impl SpecSheetHarness for SheetAiStateTreeSmartObjectsHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_ai_statetree_smartobjects"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), 60, seed);
        let bias = ((seed % 7) as f64) * 0.01;
        let geo_shift = ((seed % 5) as f32) * 0.5;

        let mut tree = StateTreeAsset::new("guard_tree", "Root");
        let root = tree.root;
        let work = tree.add_child(root, "Work").unwrap();
        let rest = tree.add_child(root, "Rest").unwrap();
        tree.node_mut(root).unwrap().selection_behavior = SelectionBehavior::HighestUtility;
        tree.node_mut(work).unwrap().utility_weight = 1.0 + bias;
        tree.node_mut(rest).unwrap().utility_weight = 0.6;
        tree.node_mut(work)
            .unwrap()
            .transitions
            .push(StateTransition::to_state(
                StateTransitionTrigger::OnEvent("take_break".into()),
                rest,
            ));
        tree.node_mut(rest)
            .unwrap()
            .transitions
            .push(StateTransition::to_state(
                StateTransitionTrigger::OnStateCompleted,
                work,
            ));

        let mut bb = Blackboard::new();
        let mut inst = StateTreeInstance::new();
        inst.start(&tree, &mut bb).unwrap();

        let mut registry = SmartObjectRegistry::new();
        let bench_def = SmartObjectDef::new("bench")
            .with_activity_tag("rest")
            .with_slot(
                SmartObjectSlotTemplate::new("Seat0", "bench_seat", Vec3::new(-0.5, 0.0, 0.0))
                    .with_reservation_ttl_ticks(4),
            )
            .with_slot(
                SmartObjectSlotTemplate::new("Seat1", "bench_seat", Vec3::new(0.5, 0.0, 0.0))
                    .with_reservation_ttl_ticks(4),
            );
        registry.register_definition(bench_def);
        let _bench = registry
            .spawn_object(
                "bench",
                Vec3::new(10.0 + geo_shift, 0.0, 0.0),
                Quat::IDENTITY,
            )
            .unwrap();

        let mut graph = ZoneGraphTopology::new();
        let l1 = graph.add_lane(
            ZoneLane::new(
                LaneId(1),
                1,
                vec![Vec3::new(0.0, 0.0, 3.5), Vec3::new(20.0, 0.0, 3.5)],
                3.5,
                15.0,
            )
            .with_tag("ped"),
        );
        let l2 = graph.add_lane(
            ZoneLane::new(
                LaneId(2),
                1,
                vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(20.0, 0.0, 0.0)],
                3.5,
                20.0,
            )
            .with_tag("ped"),
        );
        let l3 = graph.add_lane(
            ZoneLane::new(
                LaneId(3),
                2,
                vec![
                    Vec3::new(20.0, 0.0, 0.0),
                    Vec3::new(40.0 + geo_shift, 0.0, 0.0),
                ],
                3.5,
                20.0,
            )
            .with_tag("ped"),
        );
        let l4 = graph.add_lane(
            ZoneLane::new(
                LaneId(4),
                3,
                vec![
                    Vec3::new(20.0, 0.0, 3.5),
                    Vec3::new(30.0, 0.0, 15.0),
                    Vec3::new(40.0, 0.0, 0.0),
                ],
                3.5,
                12.0,
            )
            .with_tag("ped"),
        );
        graph.connect_adjacent_lanes(l2, l1, false);
        graph.connect_sequential(l2, l3);
        graph.connect_sequential(l1, l4);
        graph.connect_sequential(l4, l3);

        let mut active_claim = None;
        for tick in 0..30u64 {
            let mut events = Vec::new();
            if tick == 4 {
                inst.send_event("take_break");
                active_claim = registry.find_and_claim_slot(EntityId(1), Vec3::ZERO, "rest");
                if active_claim.is_some() {
                    events.push("claimed_bench");
                }
            }
            if tick == 6
                && let Some(h) = active_claim
            {
                let _ = registry.begin_use_slot(h);
                events.push("occupied_bench");
            }
            if tick == 12 {
                if let Some(h) = active_claim.take() {
                    let _ = registry.use_slot(h);
                    events.push("finished_bench");
                }
                inst.complete_active_state(StateRunStatus::Succeeded);
            }
            if tick == 16 {
                graph.set_lane_closed(l2, true);
                events.push("closed_lane_2");
            }

            let step = inst.step_tick(&tree, &mut bb).unwrap();
            let expired = registry.step_tick();
            let route = graph.route_lanes(l1, l3, &["ped"], true);
            let route_cost = route.as_ref().map_or(0.0, |r| f64::from(r.total_cost));

            let digest = inst.state_digest()
                ^ registry.state_digest().rotate_left(17)
                ^ graph.state_digest().rotate_left(31);
            let mut frame = OracleFrame::new(tick, digest)
                .with_scalar("route_cost", route_cost)
                .with_counter("active_path_len", step.active_path.len() as i64)
                .with_counter("expired_claims", expired.len() as i64)
                .with_tag(format!(
                    "leaf:{}",
                    inst.active_leaf().map_or(999, |id| id.0)
                ));
            for ev in events {
                frame = frame.with_event(ev);
            }
            trace.push_frame(frame);
        }
        trace
    }
}

struct SheetAiLivingRoutinesHarness;

impl SpecSheetHarness for SheetAiLivingRoutinesHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_ai_living_routines"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), 10, seed);
        let mut clock = WorldClock::new(0, 6.0 + (seed % 4) as f32, 1, Season::Spring);

        let mut schedule = RoutineSchedule::new(Chronotype::Diurnal, 2);
        schedule.add_block(RoutineBlock {
            id: "morning_market".into(),
            start_hour: 6.0,
            end_hour: 15.0,
            channel: ActionChannel::Locomotion,
            desired_affordance: Some("market".into()),
            base_utility: 0.9,
            preferred_seasons: vec![Season::Spring, Season::Summer],
        });
        schedule.add_block(RoutineBlock {
            id: "evening_hearth".into(),
            start_hour: 15.0,
            end_hour: 23.0,
            channel: ActionChannel::Locomotion,
            desired_affordance: Some("hearth".into()),
            base_utility: 0.85,
            preferred_seasons: Vec::new(),
        });

        let mut aff_reg = SmartObjectAffordanceRegistry::new();
        aff_reg.register(SmartObjectAffordance::new(
            1,
            "market",
            Vec3::new(3.0, 0.0, 0.0),
            2,
            1.1,
            4,
        ));
        aff_reg.register(SmartObjectAffordance::new(
            2,
            "hearth",
            Vec3::new(-2.0, 0.0, 1.0),
            2,
            1.0,
            4,
        ));

        let mut arbiter = OrthogonalChannelArbiter::new(EntityId(1), 0.1);
        let mut lifespan = AgentLifespan::new(EntityId(1), 7, 0, 10, 24, 36);
        let mut gossip = GossipGraph::new(seed ^ 0xA11C_E001);
        gossip.register_agent(EntityId(1), 8);
        gossip.register_agent(EntityId(2), 8);
        gossip.register_agent(EntityId(3), 8);
        gossip.add_edge(SocialEdge::new(EntityId(1), EntityId(2), 0.9, 0.85, 0.6));
        gossip.add_edge(SocialEdge::new(EntityId(2), EntityId(3), 0.85, 0.8, 0.5));
        gossip.seed_meme(
            EntityId(1),
            MemeToken::new(101, "spring_fair", 0.7, 0.95, 0),
            0,
        );
        let mut ledger = EvidenceLedger::new(32);

        for tick in 0..40u64 {
            clock.advance(1, 0.75);
            let mut candidates = schedule.evaluate_candidates(clock);
            candidates.push(ChannelCandidate {
                channel: ActionChannel::UpperBody,
                action_id: "carry_basket".into(),
                score: 0.7,
                priority: 1,
                hesitation_ticks: 0,
                reason: "daily chore".into(),
                smart_object_id: None,
            });
            let _ = aff_reg.reserve_best(EntityId(1), Chronotype::Diurnal, clock, Vec3::ZERO, None);
            let _decision = arbiter.arbitrate(clock, &candidates);
            let life_events = lifespan.advance(1, clock.tick);
            let gossip_rep = gossip.step_diffusion(clock.tick);
            if tick % 5 == 0 {
                ledger.spawn_clue(
                    ClueKind::Footprint,
                    Vec3::new(tick as f32 * 0.25, 0.0, 0.0),
                    clock.tick,
                    15,
                    Some(EntityId(1)),
                    "routine_step",
                    "boots on gravel",
                );
            }
            ledger.step_decay(1);

            let digest = schedule.state_digest()
                ^ lifespan.state_digest().rotate_left(11)
                ^ gossip.state_digest().rotate_left(23)
                ^ aff_reg.state_digest().rotate_left(37)
                ^ arbiter.state_digest().rotate_left(49)
                ^ ledger.state_digest().rotate_left(57);
            let mut frame = OracleFrame::new(tick, digest)
                .with_scalar("hour_of_day", f64::from(clock.hour_of_day))
                .with_scalar("age_ticks", lifespan.age_ticks as f64)
                .with_counter("gossip_tx", gossip_rep.transmissions as i64)
                .with_counter("active_clues", ledger.len() as i64)
                .with_tag(format!("stage:{:?}", lifespan.stage()))
                .with_tag(if lifespan.alive { "alive" } else { "passed" });
            for ev in life_events {
                frame = frame.with_event(format!("life:{:?}", ev.kind));
            }
            trace.push_frame(frame);
        }
        trace
    }
}

struct SheetAiEncounterDirectorHarness;

impl SpecSheetHarness for SheetAiEncounterDirectorHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_ai_encounter_director"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), 10, seed);
        let dmg_delta = ((seed % 5) as f32) * 0.02;

        let mut director = EncounterPacingDirector::default();
        let variants = vec![
            AuthoredChallenge {
                id: 1,
                difficulty: 150,
            },
            AuthoredChallenge {
                id: 2,
                difficulty: 450,
            },
            AuthoredChallenge {
                id: 3,
                difficulty: 800,
            },
        ];
        let mut challenge =
            ChallengeDirector::new(ChallengeDirectorConfig::default(), variants, 2).unwrap();
        challenge.set_enabled(true);

        let mut attempt_id = 1u64;
        for tick in 0..60u64 {
            let now = tick as f32 * 0.25;
            let telemetry = if tick < 30 {
                PlayerTelemetry {
                    hp_fraction: 0.45,
                    recent_damage_taken: 0.42 + dmg_delta,
                    recent_kills: 4,
                    accuracy_ratio: 0.50,
                    ammo_fraction: 0.40,
                }
            } else if tick < 46 {
                PlayerTelemetry {
                    hp_fraction: 0.92,
                    recent_damage_taken: 0.0,
                    recent_kills: 0,
                    accuracy_ratio: 0.70,
                    ammo_fraction: 0.90,
                }
            } else {
                PlayerTelemetry {
                    hp_fraction: 0.10,
                    recent_damage_taken: 0.95,
                    recent_kills: 1,
                    accuracy_ratio: 0.20,
                    ammo_fraction: 0.10,
                }
            };

            let decision = director.tick(0.25, &telemetry);
            for enemy in 1..=6u32 {
                let _ = director.request_token_with_callout(
                    enemy,
                    CombatRoleToken::MeleeEngage,
                    3.0,
                    now,
                );
            }
            if tick % 4 == 3 {
                director
                    .token_pool
                    .release_token((tick % 6) as u32 + 1, now);
            }
            if tick % 5 == 0 {
                let score = if tick < 30 { 0.88 } else { 0.35 };
                let _ = challenge.observe_completed(ChallengeObservation {
                    attempt_id,
                    variant_id: 2,
                    completion: score,
                    pace_reserve: score,
                    control_margin: score,
                });
                attempt_id += 1;
            }
            let rec = challenge.recommend(None);

            let digest = director.state_digest()
                ^ director.token_pool.state_digest().rotate_left(13)
                ^ challenge.state_digest().rotate_left(29);
            let mut frame = OracleFrame::new(tick, digest)
                .with_scalar("stress", f64::from(decision.player_stress))
                .with_scalar("spawn_mult", f64::from(decision.spawn_pressure_multiplier))
                .with_scalar(
                    "aggression_scale",
                    f64::from(decision.token_aggression_scale),
                )
                .with_counter(
                    "melee_active",
                    director
                        .token_pool
                        .active_count(CombatRoleToken::MeleeEngage) as i64,
                )
                .with_counter(
                    "flank_active",
                    director.token_pool.active_flank_count() as i64,
                )
                .with_counter("rec_variant", i64::from(rec.variant.id))
                .with_tag(format!("phase:{:?}", decision.phase));
            if decision.breather_active {
                frame = frame.with_tag("breather");
            }
            trace.push_frame(frame);
        }
        trace
    }
}

struct SheetAiGoapHtnHarness;

impl SpecSheetHarness for SheetAiGoapHtnHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_ai_goap_htn"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), 60, seed);
        let x_bias = ((seed % 5) as f32) * 0.5;

        let mut domain = HtnDomain::new();
        domain.add_primitive(PrimitiveTask {
            id: "reload".into(),
            preconditions: vec![WorldCondition::LessThan {
                key: "ammo".into(),
                threshold: 1.0,
            }],
            effects: vec![WorldEffect::Set {
                key: "ammo".into(),
                value: BlackboardValue::Int(4),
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
                WorldEffect::AddFloat {
                    key: "score_acc".into(),
                    delta: 1.5,
                },
            ],
            cost: 1.5,
            duration_ticks: 1,
        });
        domain.add_compound(CompoundTask {
            id: "engage".into(),
            methods: vec![
                Method {
                    name: "fire".into(),
                    preconditions: vec![WorldCondition::GreaterThan {
                        key: "ammo".into(),
                        threshold: 0.0,
                    }],
                    subtasks: vec!["shoot".into()],
                },
                Method {
                    name: "reload_and_fire".into(),
                    preconditions: vec![],
                    subtasks: vec!["reload".into(), "shoot".into()],
                },
            ],
        });

        let mut agent = AiAgentComponent::new(Vec3::ZERO, Vec3::NEG_Z);
        agent.perception.config.decay_per_tick = 0.08;
        agent.perception.config.forget_threshold = 0.1;
        agent.blackboard.set_int("ammo", 0);
        agent.blackboard.set_float("score_acc", 0.0);
        agent.root_task = Some("engage".into());
        agent.utility_brain.add_action(UtilityAction {
            id: "fight".into(),
            base_weight: 1.0,
            inertia_bonus: 0.05,
            priority: 5,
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

        agent.on_stimulus(&StimulusEvent {
            source: EntityId(99),
            sense: SenseKind::Sight,
            position: Vec3::new(x_bias, 0.0, -5.0),
            strength: 1.0,
            priority: 3,
            occluded: false,
        });

        let enemy_pos = Vec3::new(10.0, 0.0, 0.0);
        let goap_current = GoapWorldState::new().with_bool("threat_down", false);
        let goap_goal = GoapWorldState::new().with_bool("threat_down", true);
        let goap_actions = vec![
            GoapAction::new("melee_strike", 1.0)
                .with_bool_effect("threat_down", true)
                .with_target(enemy_pos, Some(3.0), 0.1),
            GoapAction::new("bow_shot", 3.0)
                .with_bool_effect("threat_down", true)
                .with_target(enemy_pos, Some(25.0), 0.1),
        ];

        for tick in 0..24u64 {
            let out = agent.step_tick(Some(&domain));
            let ctx =
                GoapContext::with_agent_position(Vec3::new(x_bias + (tick as f32) * 0.4, 0.0, 0.0));
            let plan = plan_goap_astar_with_context(
                &goap_current,
                &goap_goal,
                &goap_actions,
                &ctx,
                None,
                32,
            )
            .expect("valid GOAP plan");

            let htn_digest = agent.active_plan.as_ref().map_or(0, |p| p.state_digest());
            let digest = agent.state_digest()
                ^ plan.state_digest().rotate_left(17)
                ^ htn_digest.rotate_left(33);
            let mut frame = OracleFrame::new(tick, digest)
                .with_scalar("goap_cost", f64::from(plan.total_cost))
                .with_scalar(
                    "threat_conf",
                    agent
                        .blackboard
                        .get_float("primary_threat_confidence")
                        .unwrap_or(0.0),
                )
                .with_scalar(
                    "score_acc",
                    agent.blackboard.get_float("score_acc").unwrap_or(0.0),
                )
                .with_counter("goap_steps", plan.steps.len() as i64)
                .with_tag(if agent.blackboard.contains("primary_threat_pos") {
                    "has_threat_pos"
                } else {
                    "no_threat_pos"
                });
            if out.replanned {
                frame = frame.with_event("htn_replanned");
            }
            trace.push_frame(frame);
        }
        trace
    }
}

fn verify_sheet_with_divergence<H: SpecSheetHarness>(harness: &H, expected_frames: usize) {
    let trace = verify_sheet_determinism_and_finiteness(harness, 42)
        .unwrap_or_else(|e| panic!("oracle verification failed for {}: {e}", harness.sheet_id()));
    assert_eq!(trace.frames.len(), expected_frames);

    let json = trace.to_json_canonical().expect("canonical JSON encode");
    let decoded = OracleTrace::from_json(&json).expect("canonical JSON decode");
    assert_eq!(trace.trace_digest(), decoded.trace_digest());
    assert!(diff_traces(&trace, &decoded, OracleTolerance::EXACT).passed);

    let other = harness.run_trace(43);
    assert!(!diff_traces(&trace, &other, OracleTolerance::EXACT).passed);
}

#[test]
fn wave4_ai_all_seven_canonical_spec_sheets_pass_determinism_and_json_roundtrip() {
    verify_sheet_with_divergence(&SheetAiUtilityBlackboardHarness, 48);
    verify_sheet_with_divergence(&SheetAiPerceptionMemoryHarness, 48);
    verify_sheet_with_divergence(&SheetAiCompanionSystemHarness, 60);
    verify_sheet_with_divergence(&SheetAiStateTreeSmartObjectsHarness, 30);
    verify_sheet_with_divergence(&SheetAiLivingRoutinesHarness, 40);
    verify_sheet_with_divergence(&SheetAiEncounterDirectorHarness, 60);
    verify_sheet_with_divergence(&SheetAiGoapHtnHarness, 24);
}

// ============================================================================
// 2. Adversarial Regression Tests for W4-AI-G1..G8
// ============================================================================

#[test]
fn w4_ai_g1_utility_driftsort_tie_cycle_and_non_finite_curve_sanitization() {
    // Classic non-transitive cycle under naive `|sa - sb| <= eps`:
    // scores stepped by 0.06 with eps = 0.10 and descending priorities would panic Rust driftsort!
    let mut brain = UtilityBrain {
        tie_epsilon: 0.10,
        switch_threshold: f64::INFINITY,
        ..UtilityBrain::default()
    };
    for i in 0..32 {
        brain.add_action(UtilityAction {
            id: format!("act_{i:02}"),
            base_weight: 1.0 + (i as f64) * 0.06,
            inertia_bonus: if i % 5 == 0 { f64::INFINITY } else { 0.0 },
            priority: 100 - i,
            considerations: Vec::new(),
        });
    }
    // Add pathological NaN / +Inf base_weight and ResponseCurve::Step actions.
    brain.add_action(UtilityAction {
        id: "nan_step".into(),
        base_weight: f64::NAN,
        inertia_bonus: f64::NAN,
        priority: 999,
        considerations: vec![Consideration {
            blackboard_key: "x".into(),
            min_input: 0.0,
            max_input: 1.0,
            curve: ResponseCurve::Step {
                threshold: f64::NAN,
                low: f64::INFINITY,
                high: f64::NAN,
            },
            invert: false,
        }],
    });
    brain.add_action(UtilityAction {
        id: "inf_weight".into(),
        base_weight: f64::INFINITY,
        inertia_bonus: f64::NEG_INFINITY,
        priority: 500,
        considerations: Vec::new(),
    });

    let mut bb = Blackboard::new();
    bb.set_float("x", 0.5);

    let ranked = brain.evaluate_all(&bb);
    assert_eq!(ranked.len(), 34);
    for d in &ranked {
        assert!(d.score.is_finite() && d.score >= 0.0);
    }
    let chosen = brain.select(&bb).expect("finite winner");
    assert!(chosen.score.is_finite());

    // Step curve with NaN/Inf inputs/params always stays finite in [0, 1].
    let bad_step = ResponseCurve::Step {
        threshold: f64::NAN,
        low: f64::INFINITY,
        high: f64::NEG_INFINITY,
    };
    assert_eq!(bad_step.evaluate(0.5), 0.0);
    assert_eq!(bad_step.evaluate(f64::NAN), 0.0);
    assert_eq!(
        ResponseCurve::Step {
            threshold: 0.5,
            low: f64::INFINITY,
            high: f64::NAN,
        }
        .evaluate(0.2),
        0.0
    );
}

#[test]
fn w4_ai_g2_blackboard_inverted_nan_bounds_and_non_finite_writes() {
    let mut bb = Blackboard::new();
    // Inverted bounds & NaN bounds must never panic.
    bb.define_float_knob("inv", 0.5, 1.0, 0.0, "ratio", "inverted");
    assert_eq!(bb.get_float("inv"), Some(0.5));
    bb.define_float_knob("nan_min", 0.5, f64::NAN, 1.0, "ratio", "nan min");
    assert!(bb.get_float("nan_min").unwrap().is_finite());
    bb.define_float_knob("nan_all", f64::NAN, f64::NAN, f64::NAN, "ratio", "all nan");
    assert_eq!(bb.get_float("nan_all"), Some(0.0));

    // Reject non-finite float and Vec3 writes without corrupting existing valid entries.
    bb.set_float("hp", 75.0);
    bb.set_float("hp", f64::NAN);
    bb.set_float("hp", f64::INFINITY);
    bb.set_float("hp", f64::NEG_INFINITY);
    assert_eq!(bb.get_float("hp"), Some(75.0));

    bb.set_float("never_set", f64::NAN);
    assert_eq!(bb.get_float("never_set"), None);

    bb.set_vec3("pos", Vec3::new(1.0, 2.0, 3.0));
    bb.set_vec3("pos", Vec3::new(f32::NAN, 0.0, 0.0));
    bb.set_vec3("pos", Vec3::new(0.0, f32::INFINITY, 0.0));
    assert_eq!(bb.get_vec3("pos"), Some(Vec3::new(1.0, 2.0, 3.0)));

    for knob in bb.to_feel_spec_knobs("test") {
        assert!(knob.min.is_finite() && knob.max.is_finite() && knob.min <= knob.max);
        assert!(knob.default_value.is_finite());
    }
    assert_ne!(bb.state_digest(), 0);
}

#[test]
fn w4_ai_g3_perception_sight_hearing_damage_and_memory_nan_guards() {
    // 1. Sight: range <= 0 must NOT perceive target even at dist == 0, and NaN range/FOV must not bypass!
    let mut blind = SensoryPerception::new(SensoryConfig {
        sight: SightConfig {
            range: 0.0,
            half_fov_radians: 1.0,
            peripheral_range: 0.0,
        },
        ..SensoryConfig::default()
    });
    assert!(!blind.process_stimulus(
        Vec3::ZERO,
        Vec3::NEG_Z,
        1,
        &StimulusEvent {
            source: EntityId(1),
            sense: SenseKind::Sight,
            position: Vec3::ZERO,
            strength: 1.0,
            priority: 1,
            occluded: false,
        }
    ));

    let mut nan_sight = SensoryPerception::new(SensoryConfig {
        sight: SightConfig {
            range: f32::NAN,
            half_fov_radians: f32::NAN,
            peripheral_range: f32::NAN,
        },
        ..SensoryConfig::default()
    });
    assert!(!nan_sight.process_stimulus(
        Vec3::ZERO,
        Vec3::NEG_Z,
        1,
        &StimulusEvent {
            source: EntityId(2),
            sense: SenseKind::Sight,
            position: Vec3::new(0.0, 0.0, 5.0),
            strength: 1.0,
            priority: 1,
            occluded: false,
        }
    ));

    // 2. Hearing: NaN strength must NOT produce effective_range == max_range via NaN.min(max_range).
    let mut hear = SensoryPerception::default();
    assert!(!hear.process_stimulus(
        Vec3::ZERO,
        Vec3::NEG_Z,
        1,
        &StimulusEvent {
            source: EntityId(3),
            sense: SenseKind::Hearing,
            position: Vec3::new(1.0, 0.0, 0.0),
            strength: f32::NAN,
            priority: 10,
            occluded: false,
        }
    ));

    // 3. Damage: +Inf / NaN strength accumulation stays finite.
    assert!(hear.process_stimulus(
        Vec3::ZERO,
        Vec3::NEG_Z,
        2,
        &StimulusEvent {
            source: EntityId(4),
            sense: SenseKind::Damage,
            position: Vec3::new(f32::NAN, 0.0, 0.0),
            strength: f32::INFINITY,
            priority: 5,
            occluded: true,
        }
    ));
    let rec = hear.memory.get(EntityId(4)).unwrap();
    assert!(rec.threat_level.is_finite());
    assert!(rec.confidence.is_finite());
    assert!(rec.last_known_position.is_finite());

    // 4. MemoryBank::record_stimulus NaN confidence does not leak NaN; decay_tick NaN forget_threshold does not wipe!
    let mut bank = MemoryBank::new();
    bank.record_stimulus(
        MemoryRecord {
            source: EntityId(5),
            last_sense: SenseKind::Sight,
            last_known_position: Vec3::new(1.0, 0.0, 0.0),
            confidence: 0.8,
            threat_level: 2.0,
            last_perceived_tick: 1,
        },
        false,
        4,
    );
    bank.record_stimulus(
        MemoryRecord {
            source: EntityId(6),
            last_sense: SenseKind::Sight,
            last_known_position: Vec3::ZERO,
            confidence: f32::NAN,
            threat_level: f32::NAN,
            last_perceived_tick: 2,
        },
        false,
        4,
    );
    assert!(bank.get(EntityId(6)).unwrap().confidence.is_finite());
    assert!(bank.get(EntityId(6)).unwrap().threat_level.is_finite());

    bank.decay_tick(0.0, f32::NAN);
    assert!(bank.get(EntityId(5)).is_some());
    bank.decay_tick(f32::INFINITY, f32::INFINITY);
    assert!(bank.get(EntityId(5)).is_some());
}

#[test]
fn w4_ai_g4_companion_inf_dt_protective_circle_and_non_finite_inputs() {
    // ProtectiveCircle with +Inf follow_distance must not compute 0.0 * Inf = NaN.
    let slot = SquadFormation::ProtectiveCircle.compute_slot_world_position(
        Vec3::new(f32::NAN, 0.0, 0.0),
        f32::INFINITY,
        0,
        4,
        f32::INFINITY,
        f32::NAN,
    );
    assert!(slot.is_finite());

    // step_kinematic with dt = +Inf must not poison position via Vec3::ZERO * +Inf = NaN.
    let mut ctrl = CompanionController::new(Vec3::new(0.0, 0.0, 3.0), SquadFormation::Wedge, 0, 2);
    ctrl.config.catchup_exit_distance = f32::NAN;
    ctrl.config.catchup_enter_distance = f32::NAN;
    ctrl.config.acceleration_mps2 = f32::INFINITY;
    let bad_leader = LeaderState {
        entity_id: EntityId(1),
        position: Vec3::new(f32::NAN, f32::INFINITY, 0.0),
        yaw_radians: f32::NAN,
        speed_mps: f32::INFINITY,
        downed: false,
    };
    let out_inf = ctrl.step_kinematic(
        f32::INFINITY,
        &bad_leader,
        &CompanionEnvironmentSample::default(),
    );
    assert!(ctrl.position.is_finite());
    assert!(ctrl.velocity.is_finite());
    assert!(out_inf.desired_velocity.is_finite());
    assert!(out_inf.desired_target_position.is_finite());
    assert!(out_inf.current_speed_mps.is_finite());

    // evaluate_tick with NaN observed_position preserves finite state.
    let out_obs = ctrl.evaluate_tick(
        0.1,
        &bad_leader,
        &CompanionEnvironmentSample::default(),
        Vec3::NAN,
    );
    assert!(ctrl.position.is_finite());
    assert!(out_obs.slot_error_meters.is_finite());
    assert_ne!(ctrl.state_digest(), 0);
}

#[test]
fn w4_ai_g5_smartobject_zero_quat_expiry_disabled_and_zonegraph_guards() {
    let mut reg = SmartObjectRegistry::new();
    let def = SmartObjectDef::new("chair")
        .with_activity_tag("sit")
        .with_slot(
            SmartObjectSlotTemplate::new("S0", "seat", Vec3::new(0.0, 0.0, 1.0))
                .with_entry_rotation(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0))
                .with_reservation_ttl_ticks(2),
        );
    // Zero and NaN Quat must never panic and must sanitize to Quat::IDENTITY.
    let obj_id = reg.register_object(&def, Vec3::ZERO, Quat::from_xyzw(0.0, 0.0, 0.0, 0.0));
    let (pos, rot) = reg.slot_world_transform(obj_id, 0).unwrap();
    assert!(pos.is_finite());
    assert!(rot.is_finite() && (rot.length() - 1.0).abs() < 1e-5);

    // NaN query_pos or negative/NaN max_distance returns None cleanly.
    assert_eq!(reg.find_and_claim_slot(EntityId(1), Vec3::NAN, "sit"), None);
    assert_eq!(
        reg.find_and_claim_slot_filtered(&SmartObjectClaimQuery {
            agent_id: EntityId(1),
            query_pos: Vec3::ZERO,
            required_tags: vec!["sit".into()],
            user_tags: BTreeSet::new(),
            max_distance: Some(f32::NAN),
            priority: ClaimPriority::Normal,
            reservation_ttl_ticks: None,
        }),
        None
    );

    // Expired claim (current_tick >= expires_at_tick without step_tick) is reclaimable.
    let h1 = reg
        .claim_slot(obj_id, 0, EntityId(1), ClaimPriority::High, Some(2))
        .unwrap();
    reg.current_tick = 5;
    let h2 = reg
        .find_and_claim_slot(EntityId(2), Vec3::ZERO, "sit")
        .expect("expired reservation must be claimable");
    assert_ne!(h1.claim_generation, h2.claim_generation);

    // Disabling slot blocks both begin_use_slot and use_slot.
    assert!(reg.set_slot_enabled(obj_id, 0, false));
    assert_eq!(
        reg.begin_use_slot(h2),
        Err(SmartObjectError::Disabled(obj_id))
    );
    assert_eq!(reg.use_slot(h2), Err(SmartObjectError::Disabled(obj_id)));
    assert!(reg.set_slot_enabled(obj_id, 0, true));
    assert!(reg.set_object_enabled(obj_id, false));
    assert_eq!(reg.use_slot(h2), Err(SmartObjectError::Disabled(obj_id)));

    // ZoneLane OOB cumulative_distances & NaN guards.
    let mut lane = ZoneLane::new(
        LaneId(1),
        1,
        vec![Vec3::ZERO, Vec3::new(10.0, 0.0, 0.0)],
        3.5,
        10.0,
    );
    assert_eq!(lane.sample_at_distance(f32::NAN), None);
    lane.cumulative_distances.clear(); // Corrupted OOB lengths must return None, never panic!
    assert_eq!(lane.sample_at_distance(5.0), None);
    assert_eq!(lane.nearest_point(Vec3::new(5.0, 0.0, 0.0)), None);

    let mut graph = ZoneGraphTopology::new();
    graph.lane_change_penalty = f32::INFINITY;
    let a = graph.add_lane(ZoneLane::new(
        LaneId(1),
        1,
        vec![Vec3::ZERO, Vec3::new(10.0, 0.0, 0.0)],
        3.5,
        10.0,
    ));
    let b = graph.add_lane(ZoneLane::new(
        LaneId(2),
        1,
        vec![Vec3::new(0.0, 0.0, 3.5), Vec3::new(10.0, 0.0, 3.5)],
        3.5,
        10.0,
    ));
    graph.connect_adjacent_lanes(a, b, false);
    assert_eq!(graph.find_nearest_lane(Vec3::NAN, &[]), None);
    let route = graph.route_lanes(a, b, &[], true).expect("finite route");
    assert!(route.total_cost.is_finite());
}

#[test]
fn w4_ai_g6_living_routines_viral_nan_meme_clock_inf_and_hysteresis() {
    // 1. Viral NaN meme diffusion eliminated: NaN MemeToken / SocialEdge never transmits 100%.
    let mut graph = GossipGraph::new(0x1234);
    graph.register_agent(EntityId(1), 8);
    graph.register_agent(EntityId(2), 8);
    graph.add_edge(SocialEdge::new(
        EntityId(1),
        EntityId(2),
        f32::NAN,
        f32::NAN,
        f32::NAN,
    ));
    let nan_meme = MemeToken::new(1, "corrupt", f32::NAN, f32::NAN, 0);
    assert_eq!(nan_meme.salience, 0.0);
    assert_eq!(nan_meme.valence, 0.0);
    graph.seed_meme(EntityId(1), nan_meme, 0);
    let rep = graph.step_diffusion(1);
    assert_eq!(rep.transmissions, 0);
    assert!(graph.bank(EntityId(2)).unwrap().is_empty());

    // Direct bank adopt rejects raw NaN salience token.
    let mut bank = AgentMemeBank::new(4);
    assert!(!bank.adopt(
        MemeToken {
            id: 9,
            origin_id: 9,
            generation: 0,
            topic: "raw_nan".into(),
            valence: f32::NAN,
            salience: f32::NAN,
            last_reinforced_tick: 0,
            mutations: 0,
        },
        0
    ));

    // 2. WorldClock::advance(+Inf) must not overflow day to u32::MAX.
    let mut clock = WorldClock::new(0, 10.0, 3, Season::Summer);
    clock.advance(1, f32::INFINITY);
    assert_eq!(clock.day, 3);
    assert!(clock.hour_of_day.is_finite());
    clock.advance(1, f32::NAN);
    assert_eq!(clock.day, 3);

    // 3. SmartObjectAffordanceRegistry::reserve_best rejects NaN utility.
    let mut reg = SmartObjectAffordanceRegistry::new();
    let mut bad_aff = SmartObjectAffordance::new(1, "bad", Vec3::ZERO, 2, 1.0, 5);
    bad_aff.base_utility = f32::NAN;
    reg.register(bad_aff);
    assert!(
        reg.reserve_best(EntityId(1), Chronotype::Diurnal, clock, Vec3::ZERO, None)
            .is_none()
    );

    // 4. OrthogonalChannelArbiter guards +Inf / NaN switch_hysteresis and candidate scores.
    let mut arbiter = OrthogonalChannelArbiter::new(EntityId(1), f32::INFINITY);
    let c1 = vec![ChannelCandidate {
        channel: ActionChannel::Locomotion,
        action_id: "walk".into(),
        score: 0.5,
        priority: 1,
        hesitation_ticks: 0,
        reason: "base".into(),
        smart_object_id: None,
    }];
    arbiter.arbitrate(clock, &c1);
    arbiter.switch_hysteresis = f32::INFINITY;
    let c2 = vec![
        ChannelCandidate {
            channel: ActionChannel::Locomotion,
            action_id: "sprint".into(),
            score: 0.9,
            priority: 1,
            hesitation_ticks: 0,
            reason: "faster".into(),
            smart_object_id: None,
        },
        ChannelCandidate {
            channel: ActionChannel::Locomotion,
            action_id: "inf_cheat".into(),
            score: f32::INFINITY,
            priority: 9,
            hesitation_ticks: 0,
            reason: "invalid".into(),
            smart_object_id: None,
        },
    ];
    arbiter.arbitrate(clock, &c2);
    assert_eq!(
        arbiter
            .active_action(ActionChannel::Locomotion)
            .map(|a| a.action_id.as_str()),
        Some("sprint")
    );
}

#[test]
fn w4_ai_g7_encounter_director_relax_cap_refresh_cooldown_and_sentinel() {
    // 1. Existing preferred role refresh must obey Relax effective_caps() throttling!
    let mut pool = CombatAttackTokenPool::new(2, 2, 2).with_cooldown(2.0);
    assert_eq!(
        pool.request_token(1, CombatRoleToken::MeleeEngage, 2.0, 1.0),
        CombatRoleToken::MeleeEngage
    );
    assert_eq!(
        pool.request_token(2, CombatRoleToken::MeleeEngage, 2.0, 1.0),
        CombatRoleToken::MeleeEngage
    );
    assert_eq!(pool.active_count(CombatRoleToken::MeleeEngage), 2);

    // Relax phase drops aggression_scale to 0.35 -> effective melee cap is floor(2 * 0.35) = 0!
    pool.set_aggression_scale(0.35);
    assert_eq!(pool.effective_caps(), (0, 0, 0));
    let refreshed_1 = pool.request_token(1, CombatRoleToken::MeleeEngage, 2.0, 2.0);
    let refreshed_2 = pool.request_token(2, CombatRoleToken::MeleeEngage, 2.0, 2.0);
    assert_eq!(refreshed_1, CombatRoleToken::HoldCover);
    assert_eq!(refreshed_2, CombatRoleToken::HoldCover);
    assert_eq!(pool.active_count(CombatRoleToken::MeleeEngage), 0);

    // Partial throttling (cap 3 -> 1 under 0.35): first excess agent drops, last remaining keeps 1 slot.
    let mut partial = CombatAttackTokenPool::new(3, 0, 0);
    assert_eq!(
        partial.request_token(1, CombatRoleToken::MeleeEngage, 2.0, 1.0),
        CombatRoleToken::MeleeEngage
    );
    assert_eq!(
        partial.request_token(2, CombatRoleToken::MeleeEngage, 2.0, 1.0),
        CombatRoleToken::MeleeEngage
    );
    partial.set_aggression_scale(0.35);
    assert_eq!(partial.effective_caps().0, 1);
    assert_eq!(
        partial.request_token(1, CombatRoleToken::MeleeEngage, 2.0, 2.0),
        CombatRoleToken::HoldCover
    );
    assert_eq!(
        partial.request_token(2, CombatRoleToken::MeleeEngage, 2.0, 2.0),
        CombatRoleToken::MeleeEngage
    );
    assert_eq!(partial.active_count(CombatRoleToken::MeleeEngage), 1);

    // 2. token_cooldown_secs NaN/+Inf never poisons cooldown map.
    pool.token_cooldown_secs = f32::INFINITY;
    pool.set_aggression_scale(1.0);
    let _ = pool.request_token(3, CombatRoleToken::MeleeEngage, 2.0, 3.0);
    pool.release_token(3, 3.5);
    assert!(!pool.is_on_cooldown(3, 4.0));

    // 3. EncounterPacingDirector guards NaN config, huge dt overflow, and large-cooldown first callout!
    let cfg = EncounterDirectorConfig {
        peak_duration_secs: f32::NAN,
        global_bark_cooldown_secs: 2.0e6,
        ..EncounterDirectorConfig::default()
    };
    let mut director = EncounterPacingDirector::new(cfg, CombatAttackTokenPool::default());

    // First callout at now_secs=0.0 must succeed even with 2.0e6s global cooldown (no -1e6 sentinel bug!).
    let first_bark =
        director.try_emit_callout(1, CombatRoleToken::MeleeEngage, "squad.melee_push", 0.0);
    assert!(first_bark.is_some());

    // Huge dt must never overflow elapsed_secs or phase_elapsed_secs to +Inf.
    let d1 = director.tick(f32::MAX, &PlayerTelemetry::default());
    let d2 = director.tick(f32::INFINITY, &PlayerTelemetry::default());
    assert!(director.elapsed_secs().is_finite());
    assert!(d1.phase_elapsed_secs.is_finite());
    assert!(d2.player_stress.is_finite());
    assert!(d2.spawn_pressure_multiplier.is_finite());
}

#[test]
fn w4_ai_g8_agent_forward_inf_stale_threat_pos_goap_and_htn_guards() {
    // 1. AiAgentComponent::new with +Inf forward sanitizes to finite unit vector.
    let mut agent = AiAgentComponent::new(
        Vec3::new(f32::NAN, 0.0, 0.0),
        Vec3::new(f32::INFINITY, 0.0, 0.0),
    );
    assert!(agent.position.is_finite());
    assert!(agent.forward.is_finite());
    assert!((agent.forward.length() - 1.0).abs() < 1e-5);

    // 2. Stale primary_threat_pos is cleared when threat decays away.
    agent.perception.config.decay_per_tick = 0.6;
    agent.perception.config.forget_threshold = 0.5;
    assert!(agent.on_stimulus(&StimulusEvent {
        source: EntityId(7),
        sense: SenseKind::Sight,
        position: Vec3::new(0.0, 0.0, -4.0),
        strength: 1.0,
        priority: 2,
        occluded: false,
    }));
    assert!(agent.blackboard.contains("primary_threat_pos"));
    agent.step_tick(None);
    assert!(!agent.blackboard.contains("primary_threat"));
    assert!(!agent.blackboard.contains("primary_threat_pos"));

    // 3. GOAP rejects NaN/+Inf cost_per_meter and guards parent_g + eval.cost overflow.
    let current = GoapWorldState::new().with_bool("done", false);
    let goal = GoapWorldState::new().with_bool("done", true);
    let nan_cpm = vec![
        GoapAction::new("bad_walk", 1.0)
            .with_bool_effect("done", true)
            .with_target(Vec3::X, None, f32::NAN),
    ];
    assert!(matches!(
        plan_goap_astar_with_context(
            &current,
            &goal,
            &nan_cpm,
            &GoapContext::with_agent_position(Vec3::ZERO),
            None,
            16
        ),
        Err(GoapError::InvalidActionCost { .. })
    ));

    let overflow_chain = vec![
        GoapAction::new("s1", f32::MAX * 0.6).with_bool_effect("mid", true),
        GoapAction::new("s2", f32::MAX * 0.6)
            .with_bool_precondition("mid", true)
            .with_bool_effect("done", true),
    ];
    assert_eq!(
        plan_goap_astar_with_context(
            &current,
            &goal,
            &overflow_chain,
            &GoapContext::default(),
            None,
            16
        ),
        Err(GoapError::NoValidPlan)
    );

    // 4. HTN AddFloat ignores NaN/+Inf delta and prim.cost NaN/+Inf stays finite.
    let mut bb = Blackboard::new();
    bb.set_float("energy", 10.0);
    WorldEffect::AddFloat {
        key: "energy".into(),
        delta: f64::NAN,
    }
    .apply(&mut bb);
    WorldEffect::AddFloat {
        key: "energy".into(),
        delta: f64::INFINITY,
    }
    .apply(&mut bb);
    assert_eq!(bb.get_float("energy"), Some(10.0));

    let mut dom = HtnDomain::new();
    dom.add_primitive(PrimitiveTask {
        id: "nan_cost_op".into(),
        preconditions: Vec::new(),
        effects: Vec::new(),
        cost: f32::NAN,
        duration_ticks: 1,
    });
    let plan = HtnPlanner::default()
        .plan(&dom, "nan_cost_op", &bb)
        .expect("plan with sanitized cost");
    assert!(plan.total_cost.is_finite() && plan.total_cost >= 0.0);
    assert_ne!(plan.state_digest(), 0);
}

// ============================================================================
// 3. Throughput Micro-Bench (`black_box`)
// ============================================================================

#[test]
fn wave4_ai_throughput_micro_bench() {
    let mut agent = AiAgentComponent::new(Vec3::ZERO, Vec3::NEG_Z);
    agent.utility_brain.add_action(UtilityAction {
        id: "engage".into(),
        base_weight: 1.0,
        inertia_bonus: 0.05,
        priority: 5,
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
    let mut companion =
        CompanionController::new(Vec3::new(0.0, 0.0, 3.0), SquadFormation::Wedge, 0, 2);
    let mut leader = LeaderState::new(EntityId(1), Vec3::ZERO, 0.0, 3.0, false);
    let env = CompanionEnvironmentSample::default();
    let mut director = EncounterPacingDirector::default();
    let telemetry = PlayerTelemetry {
        hp_fraction: 0.65,
        recent_damage_taken: 0.25,
        recent_kills: 2,
        accuracy_ratio: 0.60,
        ammo_fraction: 0.70,
    };

    const TICKS: usize = 10_000;
    for _ in 0..128 {
        let _ = agent.step_tick(None);
        let _ = companion.step_kinematic(1.0 / 60.0, &leader, &env);
        let _ = director.tick(1.0 / 60.0, &telemetry);
    }

    let start = Instant::now();
    let mut digest_acc = 0u64;
    for i in 0..TICKS {
        leader.position.z -= 0.05;
        let _ = agent.step_tick(None);
        let _ = companion.step_kinematic(1.0 / 60.0, &leader, &env);
        let _ = director.tick(1.0 / 60.0, &telemetry);
        if i % 100 == 0 {
            digest_acc ^= agent.state_digest()
                ^ companion.state_digest().rotate_left(17)
                ^ director.state_digest().rotate_left(31);
        }
    }
    let elapsed = start.elapsed();
    black_box(digest_acc);

    let secs = elapsed.as_secs_f64().max(1e-9);
    let ticks_per_sec = (TICKS as f64) / secs;
    eprintln!(
        "WAVE4_AI_BENCH ticks={TICKS} elapsed_ms={:.3} ticks_per_sec={ticks_per_sec:.0}",
        secs * 1e3
    );

    assert!(companion.position.is_finite());
    assert!(director.elapsed_secs().is_finite());
    #[cfg(not(debug_assertions))]
    assert!(
        ticks_per_sec >= 25_000.0,
        "foreplay-ai release throughput {ticks_per_sec:.0} ticks/s fell below 25,000 ticks/s floor"
    );
}
