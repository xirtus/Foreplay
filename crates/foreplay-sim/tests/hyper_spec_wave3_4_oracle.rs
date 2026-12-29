// SPDX-License-Identifier: MPL-2.0
//! Headless Wave 3/4 `HYPER_SPEC.md` Oracle Conformance, `OracleTrace`, & Adversarial Suite (Sheets 13–19).
//!
//! Covers all 7 Hyper-Advanced `foreplay-sim` modules with canonical `parity.json`-aligned sheet IDs:
//! - `sheet_13_lock_system` (`security` + `foreplay_core::minigames::LockpickMinigame`)
//! - `sheet_14_time_weather_regions` (`world_env` + `CausalEnvResource` sync)
//! - `sheet_15_progression_abilities` (`progression`)
//! - `sheet_16_world_interaction` (`world_interaction`)
//! - `sheet_17_npc_society` (`npc_society`)
//! - `sheet_18_exploration_media` (`exploration_media`)
//! - `sheet_19_multiplayer_ops` (`multiplayer_ops`)
//!
//! Also verifies every P0/P1 adversarial hardening invariant (`W4-SIM-G1..G12`) and a
//! `std::hint::black_box` combined 7-module throughput gate (`>= 50_000 ticks/s`).

use std::collections::BTreeSet;
use std::f32::consts::PI;
use std::hint::black_box;
use std::time::Instant;

use bevy_ecs::prelude::{IntoScheduleConfigs, Schedule, World};
use bevy_math::Vec3;
use foreplay_abilities::ModifierOp;
use foreplay_ai::companion::{LeaderState, SquadFormation};
use foreplay_ai::living_routines::{
    ActionChannel, Chronotype, RoutineBlock, Season as AiSeason, SmartObjectAffordance,
    SmartObjectAffordanceRegistry,
};
use foreplay_core::minigames::{LockDifficulty, LockpickConfig, LockpickMinigame, LockpickStatus};
use foreplay_ir::oracle_trace::{
    OracleFrame, OracleTrace, SpecSheetHarness, verify_sheet_determinism_and_finiteness,
};
use foreplay_sim::exploration_media::{
    CodexCatalog, CodexCategory, CodexEntryDef, CodexEntryId, CodexJournal, HotspotId,
    InspectHotspot, InspectableCatalog, InspectableDef, InspectableId, InspectionSession,
    MusicCueChanged, MusicDirectorConfig, MusicDirectorInput, MusicDirectorInputResource,
    MusicDirectorState, MusicMood, VnBackgroundId, VnCharacterLayer, VnExpression, VnPortraitSlot,
    VnSceneState, compute_exploration_media_digest, register_exploration_media_resources,
    step_exploration_media_system,
};
use foreplay_sim::multiplayer_ops::{
    ChatChannel, ChatEventQueue, ChatParticipant, ChatRateLimitConfig, ChatRichToken, ChatRouter,
    ChatSendCommand, CommandArgSpec, CommandDef, CommandPrivilege, ConsoleCommandRegistry,
    EmoteCatalog, EmoteDef, EmoteEventQueue, EmoteId, EmoteMotionState, EmoteNpcListener,
    EmoteState, GuildDiplomacyStanding, GuildId as MpGuildId, GuildRankId, GuildRegistry,
    MAX_EMOTE_EVENTS_PER_TICK, ScoreTracker, ScorestreakDef, WaveDirector, WaveEnemyArchetype,
    WaveScheduleDef, compute_multiplayer_ops_digest, step_chat_router_system, step_emotes_system,
    step_single_emote, step_wave_director_system, trigger_emote,
};
use foreplay_sim::narrative_orchestrator::{DialogueId, FlagId, SpeakerId};
use foreplay_sim::npc_society::{
    CompanionController, CompanionEvent, CompanionRoster, EnhancedPerceptionAgent,
    EnhancedPerceptionConfig, EnhancedPerceptionStimulus, LeaderActorState, NpcRoutineAgent,
    OwnedItemTag, ReputationLedger, ReputationTierChanged, RoutineEvent,
    SocietySmartObjectRegistry, SocietyWorldEnv, SquadAlertShared, StealthProfile,
    StolenInventoryTags, SuspicionMeter, TheftAttemptInput, TheftSeverity, TheftWitnessCandidate,
    compute_npc_society_digest, evaluate_theft_attempt, resolve_theft_surrender,
    step_companions_120hz_system, step_enhanced_perception_8hz_system, step_npc_routines_system,
    step_reputation_decay_system,
};
use foreplay_sim::progression::{
    AbilityCasterState, AbilityCatalog, AbilityCost, AbilityCueEvent, AbilityCueSpec,
    AbilityDelivery, AbilityEffectPayload, AbilityEffectTargets, AbilityGrantSource,
    AbilityResourceId, AbilityResourcePool, AbilitySpec, AbilitySpecId, BodyProfile,
    CharacterAppearance, CharacterPreviewState, CharacterRoster, ClassCatalog, ClassDef, ClassId,
    DEFAULT_PREVIEW_MAX_ZOOM, DEFAULT_PREVIEW_MIN_ZOOM, ExampleRpgSkillTree, ProgressionCmd,
    ProgressionError, SelectedClass, SkillStatGrant, SkillTreeCatalog, SkillTreeId,
    SkillTreeProgress, TagBitSet, UnlockCatalog, UnlockCategory, UnlockDef, UnlockGrantedEvent,
    UnlockId, UnlockPredicate, UnlockState, compute_progression_digest, evaluate_unlocks_system,
    register_progression_resources, register_progression_systems, step_abilities_system,
    step_entity_abilities, try_cast_ability,
};
use foreplay_sim::security::{
    ActorCredentials, KeyTagId, LockState, PermissionAction, PermissionSet, PrincipalId,
    SecurityCmd, SecurityError, SecurityEvent, compute_security_digest, step_security_system,
};
use foreplay_sim::social_economy::{
    AffiliationStanding, AlertnessTier, DialogueNodeId, DialogueOptionId, FactionId, FactionMatrix,
    PerceptionEvent, QuestJournal, Wallet,
};
use foreplay_sim::world_env::{
    AlarmSchedule, BiomeId, BiomeWeatherCatalog, BiomeWeatherProfile, DayPhase, RegionDef,
    RegionId, RegionMembership, RegionRegistry, RegionShape, Season, TimeScale, WeatherKind,
    WeatherModifiers, WeatherState, WorldCalendar, WorldEnvCmd, WorldEnvEvent,
    compute_world_env_digest, step_world_env_system, sync_world_env_to_causal_env_system,
};
use foreplay_sim::world_interaction::{
    ChopAttempt, CorpseEvent, HarvestableTree, KinematicSurfaceMover, MountEvent, MountKind,
    MountSeats, RiderState, RouteEvent, RouteFollower, RouteId, RouteLoopMode, SeatDef, SeatRole,
    SurfaceMoverMode, SurfaceRider, TreeEvent, TreeLifecycle, WaypointNode, WaypointRoute,
    WaypointRouteCatalog, compute_world_interaction_digest, dismount_entity, dismount_entity_from,
    loot_from_corpse_in_world, mount_entity, spawn_lootable_corpse, step_choppable_trees_system,
    step_corpses_system, step_route_follower, step_surface_movers_system,
    step_waypoint_routes_system, switch_seat,
};
use foreplay_sim::{
    CausalEnvResource, DEFAULT_SIM_HZ, ItemId, MeterDef, MeterId, SimClock, SimConfig,
    SimEventQueue, SimHasher, SimInventory, SimItemCatalog, SimItemDef, SimOutcome, SimRng,
    SimWorld, StableEntityIndex, StableIdAllocator, StableSimId, StatId, StatModifierStack,
    SurvivalMeters, SurvivalSchema, TagId, advance_clock,
};

fn spawn_with_stable_id<B: bevy_ecs::bundle::Bundle>(world: &mut World, bundle: B) -> StableSimId {
    let id = world.resource_mut::<StableIdAllocator>().alloc();
    let entity = world.spawn((id, bundle)).id();
    world
        .resource_mut::<StableEntityIndex>()
        .register(id, entity);
    id
}

// ============================================================================
// Sheet 13 — Lock System & Security ACLs (`sheet_13_lock_system`)
// ============================================================================

struct Sheet13LockSystemHarness;

impl SpecSheetHarness for Sheet13LockSystemHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_13_lock_system"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), DEFAULT_SIM_HZ, seed);
        let mut world = World::new();
        world.insert_resource(SimClock::new(DEFAULT_SIM_HZ));
        world.insert_resource(SimRng::new(seed));
        world.insert_resource(StableIdAllocator::default());
        world.insert_resource(StableEntityIndex::default());
        world.insert_resource(SimEventQueue::<SecurityCmd>::new());
        world.insert_resource(SimEventQueue::<SecurityEvent>::new());
        world.insert_resource(SimEventQueue::<SimOutcome>::new());

        let owner_p = PrincipalId(1);
        let thief_p = PrincipalId(2);
        let key_tag = KeyTagId(9);

        let mut owner_creds = ActorCredentials::new(owner_p);
        owner_creds.grant_key(key_tag);
        let owner = spawn_with_stable_id(&mut world, owner_creds);
        let thief = spawn_with_stable_id(&mut world, ActorCredentials::new(thief_p));

        let safe = spawn_with_stable_id(
            &mut world,
            (
                PermissionSet::owned_by(owner_p).with_public(PermissionAction::VIEW),
                LockState::new(LockDifficulty::Novice, true)
                    .with_alarm_noise_radius(14.0)
                    .with_relock_after_ticks(12),
            ),
        );

        let mut schedule = Schedule::default();
        schedule.add_systems((advance_clock, step_security_system).chain());

        for tick in 1_u64..=36 {
            match tick {
                1 => {
                    world
                        .resource_mut::<SimEventQueue<SecurityCmd>>()
                        .push(SecurityCmd::Authorize {
                            actor: owner,
                            target: safe,
                            action: PermissionAction::ADMIN,
                        });
                    world
                        .resource_mut::<SimEventQueue<SecurityCmd>>()
                        .push(SecurityCmd::StartLockpick {
                            actor: thief,
                            lock: safe,
                            picks_available: 3,
                            sweet_spot_deg: Some(25.0),
                        });
                }
                2 => {
                    world
                        .resource_mut::<SimEventQueue<SecurityCmd>>()
                        .push(SecurityCmd::SetLockpickAngle {
                            actor: thief,
                            lock: safe,
                            angle_deg: 25.0,
                        });
                }
                3..=22 => {
                    world
                        .resource_mut::<SimEventQueue<SecurityCmd>>()
                        .push(SecurityCmd::StepLockpick {
                            actor: thief,
                            lock: safe,
                            tension_torque: 1.0,
                        });
                }
                _ => {}
            }

            schedule.run(&mut world);
            let digest = compute_security_digest(&mut world);
            let safe_ent = world.resource::<StableEntityIndex>().get(safe).unwrap();
            let lock = world.get::<LockState>(safe_ent).unwrap().clone();
            let events: Vec<SecurityEvent> = world
                .resource_mut::<SimEventQueue<SecurityEvent>>()
                .drain()
                .collect();

            let (progress, durability, picks) = lock.minigame.as_ref().map_or((0.0, 0.0, 0), |m| {
                (m.cylinder_progress, m.pick_durability, m.picks_remaining)
            });

            let mut frame = OracleFrame::new(tick, digest)
                .with_scalar("cylinder_progress", f64::from(progress))
                .with_scalar("pick_durability", f64::from(durability))
                .with_scalar("alarm_noise_radius", f64::from(lock.alarm_noise_radius))
                .with_counter("picks_remaining", i64::from(picks))
                .with_counter("relock_remaining", i64::from(lock.relock_remaining_ticks))
                .with_tag(if lock.locked { "locked" } else { "unlocked" });
            for ev in events {
                frame = frame.with_event(format!("{ev:?}"));
            }
            trace.push_frame(frame);
        }

        trace
    }
}

// ============================================================================
// Sheet 14 — Time, Weather & Regions (`sheet_14_time_weather_regions`)
// ============================================================================

struct Sheet14TimeWeatherRegionsHarness;

impl SpecSheetHarness for Sheet14TimeWeatherRegionsHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_14_time_weather_regions"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), DEFAULT_SIM_HZ, seed);
        let mut world = World::new();
        world.insert_resource(SimClock::new(DEFAULT_SIM_HZ));
        world.insert_resource(SimRng::new(seed));
        world.insert_resource(StableIdAllocator::default());
        world.insert_resource(StableEntityIndex::default());
        world.insert_resource(WorldCalendar::new(5 * 3600 + 3000, TimeScale::new(600, 1)));
        let mut biomes = BiomeWeatherCatalog::default();
        biomes.register(BiomeWeatherProfile::arctic(BiomeId(2)));
        world.insert_resource(biomes);
        world.insert_resource(WeatherState::default());
        let mut regions = RegionRegistry::new();
        regions.register(RegionDef {
            id: RegionId(1),
            priority: 1,
            biome: BiomeId(0),
            weather_override: None,
            music_mood_tag: TagId(10),
            discover_xp: 25,
            shape: RegionShape::Sphere {
                center: Vec3::ZERO,
                radius: 80.0,
            },
        });
        regions.register(RegionDef {
            id: RegionId(2),
            priority: 10,
            biome: BiomeId(2),
            weather_override: Some(WeatherKind::Blizzard),
            music_mood_tag: TagId(20),
            discover_xp: 100,
            shape: RegionShape::Aabb {
                min: Vec3::new(-10.0, -10.0, -10.0),
                max: Vec3::new(10.0, 10.0, 10.0),
            },
        });
        world.insert_resource(regions);
        world.insert_resource(CausalEnvResource::default());
        world.insert_resource(SimEventQueue::<WorldEnvCmd>::new());
        world.insert_resource(SimEventQueue::<WorldEnvEvent>::new());
        world.insert_resource(SimEventQueue::<SimOutcome>::new());

        let obs = spawn_with_stable_id(&mut world, RegionMembership::at(Vec3::new(40.0, 0.0, 0.0)));
        world
            .resource_mut::<SimEventQueue<WorldEnvCmd>>()
            .push(WorldEnvCmd::SetPrimaryObserver(Some(obs)));
        world
            .resource_mut::<SimEventQueue<WorldEnvCmd>>()
            .push(WorldEnvCmd::ScheduleAlarm {
                tag: 7,
                schedule: AlarmSchedule::Recurring {
                    next_trigger_game_secs: 5 * 3600 + 3600,
                    interval_secs: 600,
                },
            });

        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                advance_clock,
                step_world_env_system,
                sync_world_env_to_causal_env_system,
            )
                .chain(),
        );

        for tick in 1_u64..=36 {
            if tick == 10 {
                world
                    .resource_mut::<SimEventQueue<WorldEnvCmd>>()
                    .push(WorldEnvCmd::SetEntityPosition {
                        entity: obs,
                        position: Vec3::new(0.0, 0.0, 0.0),
                    });
            } else if tick == 24 {
                world
                    .resource_mut::<SimEventQueue<WorldEnvCmd>>()
                    .push(WorldEnvCmd::SetEntityPosition {
                        entity: obs,
                        position: Vec3::new(50.0, 0.0, 0.0),
                    });
            }
            schedule.run(&mut world);
            let digest = compute_world_env_digest(&mut world);
            let cal = world.resource::<WorldCalendar>().clone();
            let ws = world.resource::<WeatherState>().clone();
            let cenv = world.resource::<CausalEnvResource>().0;
            let evs: Vec<WorldEnvEvent> = world
                .resource_mut::<SimEventQueue<WorldEnvEvent>>()
                .drain()
                .collect();

            let mut frame = OracleFrame::new(tick, digest)
                .with_scalar("solar_elevation_rad", f64::from(cal.solar_elevation_rad))
                .with_scalar("moon_phase", f64::from(cal.moon_phase))
                .with_scalar("ambient_lux", f64::from(cal.ambient_lux))
                .with_scalar("wetness_rate", f64::from(ws.modifiers.wetness_rate))
                .with_scalar("ambient_temp_c", f64::from(ws.modifiers.ambient_temp_c))
                .with_scalar("causal_precip_rate", f64::from(cenv.precip_rate))
                .with_counter("year", i64::from(cal.year))
                .with_counter("month", i64::from(cal.month))
                .with_counter("day", i64::from(cal.day))
                .with_counter("second_of_day", i64::from(cal.second_of_day))
                .with_tag(format!("phase:{:?}", cal.day_phase))
                .with_tag(format!("season:{:?}", cal.season))
                .with_tag(format!("weather:{:?}", ws.current));
            for ev in evs {
                frame = frame.with_event(format!("{ev:?}"));
            }
            trace.push_frame(frame);
        }

        trace
    }
}

// ============================================================================
// Sheet 15 — Progression & Abilities (`sheet_15_progression_abilities`)
// ============================================================================

struct Sheet15ProgressionAbilitiesHarness;

impl SpecSheetHarness for Sheet15ProgressionAbilitiesHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_15_progression_abilities"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), DEFAULT_SIM_HZ, seed);
        let mut world = World::new();
        world.insert_resource(SimClock::new(DEFAULT_SIM_HZ));
        world.insert_resource(StableIdAllocator::default());
        world.insert_resource(StableEntityIndex::default());
        world.insert_resource(SimItemCatalog::new());
        world.insert_resource(SimEventQueue::<SimOutcome>::new());

        let stamina = MeterId(0);
        let mut schema = SurvivalSchema::new();
        schema.register_meter(MeterDef {
            id: stamina,
            min: 0.0,
            max: 100.0,
            initial: 80.0,
            rate_per_sec: 0.0,
            low_threshold: Some(20.0),
            high_threshold: None,
        });
        let meters = SurvivalMeters::from_schema(&schema);
        world.insert_resource(schema);
        register_progression_resources(&mut world);

        let mana = AbilityResourceId(1);
        let bolt = AbilitySpecId(1);
        let bastion_ab = AbilitySpecId(10);
        let assassin_ab = AbilitySpecId(11);
        let unlock_mastery = UnlockId(1);
        let tree_id = SkillTreeId(1);
        let atk = StatId(1);
        let hp = StatId(2);
        let crit = StatId(3);

        world.resource_mut::<AbilityCatalog>().register(AbilitySpec {
            id: bolt,
            name_key: "ab.frost_bolt".to_owned(),
            delivery: AbilityDelivery::Projectile {
                speed_mps: 28.0,
                range_m: 35.0,
                radius_m: 0.3,
            },
            windup_ticks: 2,
            active_ticks: 1,
            channel_ticks: 2,
            recovery_ticks: 1,
            cooldown_ticks: 10,
            required_tags: TagBitSet::new(),
            blocked_tags: TagBitSet::new(),
            costs: vec![
                AbilityCost::Meter {
                    meter: stamina,
                    amount: 10.0,
                },
                AbilityCost::Resource {
                    resource: mana,
                    amount: 15.0,
                },
            ],
            on_windup_cues: vec![AbilityCueSpec::Montage {
                montage_id: 1,
                play_rate: 1.0,
            }],
            on_active_cues: vec![AbilityCueSpec::Vfx {
                cue_id: 2,
                attach_socket: Some(1),
            }],
            on_channel_cues: vec![],
            on_recovery_cues: vec![AbilityCueSpec::Audio { cue_id: 3 }],
            effects: vec![AbilityEffectPayload::StatDelta {
                stat: atk,
                op: ModifierOp::Add,
                magnitude: 6.0,
                source_id: 77,
            }],
            channel_pulse_interval_ticks: Some(1),
            channel_pulse_effects: vec![AbilityEffectPayload::MeterDelta {
                meter: stamina,
                delta: 1.0,
            }],
        });

        let tree = ExampleRpgSkillTree::build(
            tree_id,
            atk,
            hp,
            crit,
            bastion_ab,
            assassin_ab,
            unlock_mastery,
        );
        world
            .resource_mut::<SkillTreeCatalog>()
            .register(tree)
            .unwrap();

        world.resource_mut::<UnlockCatalog>().register(UnlockDef {
            id: unlock_mastery,
            category: UnlockCategory::Ability,
            name_key: "unlock.root_trained".to_owned(),
            predicate: UnlockPredicate::HasNode {
                tree: tree_id,
                node: ExampleRpgSkillTree::ROOT_NODE,
            },
        });

        world.resource_mut::<ClassCatalog>().register_class(ClassDef {
            id: ClassId(1),
            name_key: "class.warden".to_owned(),
            starter_items: vec![],
            starter_abilities: vec![bolt],
            passive_modifiers: vec![SkillStatGrant {
                stat: atk,
                op: ModifierOp::Add,
                magnitude: 5.0,
            }],
            starter_skill_tree: Some(tree_id),
        });

        let mut pool = AbilityResourcePool::new();
        pool.set_slot(mana, 60.0, 100.0, 12.0);
        let mut stats = StatModifierStack::new();
        stats.set_base(atk, 10.0);

        let hero = spawn_with_stable_id(
            &mut world,
            (
                AbilityCasterState::new(),
                pool,
                meters,
                stats,
                SkillTreeProgress::new(5),
                UnlockState::new(),
                SelectedClass::default(),
            ),
        );

        {
            let mut roster = world.resource_mut::<CharacterRoster>();
            let slot = roster
                .create_character(
                    "Vael",
                    CharacterAppearance {
                        body: BodyProfile::Neutral,
                        ..CharacterAppearance::default()
                    },
                    Some(ClassId(1)),
                )
                .unwrap();
            let _ = roster.handoff_to_world(slot, hero, 0, None);
        }

        let mut schedule = Schedule::default();
        register_progression_systems(&mut schedule);

        for tick in 1_u64..=24 {
            world.resource_mut::<SimClock>().advance();
            match tick {
                1 => {
                    world
                        .resource_mut::<SimEventQueue<ProgressionCmd>>()
                        .push(ProgressionCmd::SelectClass {
                            entity: hero,
                            class_id: ClassId(1),
                        });
                }
                2 => {
                    world
                        .resource_mut::<SimEventQueue<ProgressionCmd>>()
                        .push(ProgressionCmd::SpendSkillPoint {
                            entity: hero,
                            tree: tree_id,
                            node: ExampleRpgSkillTree::ROOT_NODE,
                        });
                }
                3 => {
                    world
                        .resource_mut::<SimEventQueue<ProgressionCmd>>()
                        .push(ProgressionCmd::CastAbility {
                            entity: hero,
                            ability: bolt,
                            target: None,
                        });
                }
                16 => {
                    world
                        .resource_mut::<SimEventQueue<ProgressionCmd>>()
                        .push(ProgressionCmd::RespecAll { entity: hero });
                }
                _ => {}
            }
            {
                let mut preview = world.resource_mut::<CharacterPreviewState>();
                preview.rotate_yaw_rad(0.15);
                preview.set_zoom(1.0 + (tick as f32) * 0.05);
            }

            schedule.run(&mut world);
            let digest = compute_progression_digest(&mut world);
            let hero_ent = world.resource::<StableEntityIndex>().get(hero).unwrap();
            let caster = world.get::<AbilityCasterState>(hero_ent).unwrap().clone();
            let pool_val = world
                .get::<AbilityResourcePool>(hero_ent)
                .unwrap()
                .get(mana)
                .unwrap_or(0.0);
            let stam_val = world
                .get::<SurvivalMeters>(hero_ent)
                .unwrap()
                .get(stamina)
                .unwrap_or(0.0);
            let progress = world.get::<SkillTreeProgress>(hero_ent).unwrap().clone();
            let unlock_cnt = world
                .get::<UnlockState>(hero_ent)
                .unwrap()
                .unlocked_ids()
                .len();
            let preview = world.resource::<CharacterPreviewState>().clone();
            let cues: Vec<AbilityCueEvent> = world
                .resource_mut::<SimEventQueue<AbilityCueEvent>>()
                .drain()
                .collect();
            let unlocks: Vec<UnlockGrantedEvent> = world
                .resource_mut::<SimEventQueue<UnlockGrantedEvent>>()
                .drain()
                .collect();

            let mut frame = OracleFrame::new(tick, digest)
                .with_scalar("mana", pool_val)
                .with_scalar("stamina", stam_val)
                .with_scalar("preview_yaw_rad", f64::from(preview.yaw_rad))
                .with_scalar("preview_zoom", f64::from(preview.zoom))
                .with_counter("spent_points", i64::from(progress.spent_points))
                .with_counter("available_points", i64::from(progress.available_points))
                .with_counter("unlocked_count", unlock_cnt as i64)
                .with_counter(
                    "cooldown_remaining",
                    i64::from(caster.cooldown_remaining(bolt)),
                )
                .with_tag(format!("stage:{:?}", caster.current_stage()));
            for cue in cues {
                frame = frame.with_event(format!("cue:{cue:?}"));
            }
            for u in unlocks {
                frame = frame.with_event(format!("unlock:{u:?}"));
            }
            trace.push_frame(frame);
        }

        trace
    }
}

// ============================================================================
// Sheet 16 — World Interaction (`sheet_16_world_interaction`)
// ============================================================================

struct Sheet16WorldInteractionHarness;

impl SpecSheetHarness for Sheet16WorldInteractionHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_16_world_interaction"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), DEFAULT_SIM_HZ, seed);
        let mut world = World::new();
        world.insert_resource(SimClock::new(DEFAULT_SIM_HZ));
        world.insert_resource(StableIdAllocator::default());
        world.insert_resource(StableEntityIndex::default());
        world.insert_resource(SimEventQueue::<SimOutcome>::new());
        world.insert_resource(SimEventQueue::<CorpseEvent>::new());
        world.insert_resource(SimEventQueue::<TreeEvent>::new());
        world.insert_resource(SimEventQueue::<ChopAttempt>::new());
        world.insert_resource(SimEventQueue::<MountEvent>::new());
        world.insert_resource(SimEventQueue::<RouteEvent>::new());

        let wood = ItemId(1);
        let mut item_cat = SimItemCatalog::new();
        item_cat.register(SimItemDef {
            id: wood,
            max_stack: 50,
            weight: 1.0,
            equip_slot: None,
        });
        world.insert_resource(item_cat.clone());

        let mut victim_inv = SimInventory::new(8, 100.0);
        victim_inv.add(wood, 6, &item_cat).unwrap();
        let victim = spawn_with_stable_id(&mut world, victim_inv);
        let killer = spawn_with_stable_id(&mut world, SimInventory::new(8, 100.0));
        let corpse = spawn_lootable_corpse(&mut world, victim, Some(killer), None, 30, 5).unwrap();

        let mut tree = HarvestableTree::new(101, 40.0, 1, wood, 4, 10);
        tree.fall_duration_ticks = 8;
        let tree_id = spawn_with_stable_id(&mut world, tree);

        let mount = spawn_with_stable_id(
            &mut world,
            MountSeats::new(
                MountKind::GroundVehicle,
                vec![
                    SeatDef {
                        local_offset: [-0.5, 0.5, 0.0],
                        role: SeatRole::Driver,
                        exit_offset: [-2.0, 0.0, 0.0],
                    },
                    SeatDef {
                        local_offset: [0.5, 0.5, 0.0],
                        role: SeatRole::Passenger,
                        exit_offset: [2.0, 0.0, 0.0],
                    },
                ],
            ),
        );

        let mut mover = KinematicSurfaceMover::new(
            SurfaceMoverMode::PingPong,
            vec![[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]],
            6.0,
            2,
        );
        mover.waypoint_yaws = vec![0.0, PI * 0.5];
        let platform = spawn_with_stable_id(&mut world, mover);
        let rider = spawn_with_stable_id(
            &mut world,
            SurfaceRider {
                surface_entity: Some(platform),
                carried_pos: [0.25, 1.0, 0.0],
                carried_yaw: 0.0,
            },
        );

        let mut route_cat = WaypointRouteCatalog::new();
        let rid = RouteId(0);
        route_cat.register(WaypointRoute {
            id: rid,
            mode: RouteLoopMode::PingPong,
            default_speed_mps: 12.0,
            nodes: vec![
                WaypointNode {
                    pos: [0.0, 0.0, 0.0],
                    dwell_ticks: 0,
                    speed_override: None,
                    action_tag: None,
                },
                WaypointNode {
                    pos: [0.8, 0.0, 0.0],
                    dwell_ticks: 2,
                    speed_override: None,
                    action_tag: Some(TagId(5)),
                },
            ],
        });
        world.insert_resource(route_cat);
        let follower = spawn_with_stable_id(&mut world, RouteFollower::new(rid, [0.0, 0.0, 0.0]));

        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                advance_clock,
                step_corpses_system,
                step_choppable_trees_system,
                step_surface_movers_system,
                step_waypoint_routes_system,
            )
                .chain(),
        );

        for tick in 1_u64..=30 {
            if tick == 2 {
                world
                    .resource_mut::<SimEventQueue<ChopAttempt>>()
                    .push(ChopAttempt {
                        actor_id: killer,
                        tree_entity: tree_id,
                        tool_tier: 1,
                        damage: 40.0,
                        hit_dir: [1.0, 0.0, 0.0],
                    });
                let _ = mount_entity(&mut world, killer, mount, Some(0));
            } else if tick == 6 {
                let _ = switch_seat(&mut world, killer, 1);
                let _ = loot_from_corpse_in_world(&mut world, corpse, killer, wood, 6);
            } else if tick == 10 {
                let _ = dismount_entity(&mut world, killer, [5.0, 0.0, 0.0], 0.0, |_| false);
            }

            schedule.run(&mut world);
            let digest = compute_world_interaction_digest(&mut world);
            let plat_e = world.resource::<StableEntityIndex>().get(platform).unwrap();
            let rider_e = world.resource::<StableEntityIndex>().get(rider).unwrap();
            let fol_e = world.resource::<StableEntityIndex>().get(follower).unwrap();
            let tree_e = world.resource::<StableEntityIndex>().get(tree_id).unwrap();
            let mover_pos = world
                .get::<KinematicSurfaceMover>(plat_e)
                .unwrap()
                .current_pos;
            let rider_pos = world.get::<SurfaceRider>(rider_e).unwrap().carried_pos;
            let fol_state = *world.get::<RouteFollower>(fol_e).unwrap();
            let tree_state = *world.get::<HarvestableTree>(tree_e).unwrap();

            let mut frame = OracleFrame::new(tick, digest)
                .with_scalar("mover_x", f64::from(mover_pos[0]))
                .with_scalar("rider_x", f64::from(rider_pos[0]))
                .with_scalar("follower_x", f64::from(fol_state.pos[0]))
                .with_scalar("tree_hp", f64::from(tree_state.hp))
                .with_scalar(
                    "tree_fall_angle",
                    f64::from(tree_state.lifecycle.fall_angle_rad()),
                )
                .with_counter("follower_node", fol_state.current_node as i64)
                .with_tag(match tree_state.lifecycle {
                    TreeLifecycle::Standing => "tree:standing",
                    TreeLifecycle::Falling { .. } => "tree:falling",
                    TreeLifecycle::Stump { .. } => "tree:stump",
                });
            for ev in world
                .resource_mut::<SimEventQueue<TreeEvent>>()
                .drain()
                .collect::<Vec<_>>()
            {
                frame = frame.with_event(format!("tree:{ev:?}"));
            }
            for ev in world
                .resource_mut::<SimEventQueue<RouteEvent>>()
                .drain()
                .collect::<Vec<_>>()
            {
                frame = frame.with_event(format!("route:{ev:?}"));
            }
            for ev in world
                .resource_mut::<SimEventQueue<CorpseEvent>>()
                .drain()
                .collect::<Vec<_>>()
            {
                frame = frame.with_event(format!("corpse:{ev:?}"));
            }
            trace.push_frame(frame);
        }

        trace
    }
}

// ============================================================================
// Sheet 17 — NPC Society (`sheet_17_npc_society`)
// ============================================================================

struct Sheet17NpcSocietyHarness;

impl SpecSheetHarness for Sheet17NpcSocietyHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_17_npc_society"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), DEFAULT_SIM_HZ, seed);
        let mut world = World::new();
        world.insert_resource(SimClock::new(DEFAULT_SIM_HZ));
        let guard_fac = FactionId(1);
        let bandit_fac = FactionId(2);
        let mut factions = FactionMatrix::new();
        factions.set_standing_symmetric(guard_fac, bandit_fac, AffiliationStanding::Hostile);
        world.insert_resource(factions);
        world.insert_resource(ReputationLedger::with_decay_config(5, 5, 5));
        world.insert_resource(SocietyWorldEnv {
            hour_of_day: 8.0,
            day: 1,
            season: AiSeason::Spring,
            weather_shelter_required: false,
            hours_per_tick: 1.0 / 60.0,
        });
        let mut smart_reg = SmartObjectAffordanceRegistry::new();
        smart_reg.register(SmartObjectAffordance::new(
            1,
            "anvil",
            Vec3::new(2.0, 0.0, 0.0),
            2,
            10.0,
            12,
        ));
        smart_reg.register(SmartObjectAffordance::new(
            2,
            "shelter",
            Vec3::new(-3.0, 0.0, 0.0),
            2,
            12.0,
            24,
        ));
        world.insert_resource(SocietySmartObjectRegistry {
            registry: smart_reg,
        });

        let player_id = StableSimId(1);
        let guard_id = StableSimId(10);
        let comp_id = StableSimId(20);
        world.insert_resource(LeaderActorState::new(
            player_id,
            [0.0, 0.0, 0.0],
            0.0,
            1.2,
            false,
        ));
        let mut roster = CompanionRoster::new();
        let _ = roster.recruit(comp_id, player_id, "Lyra", SquadFormation::Wedge, 0);
        world.insert_resource(roster);
        world.insert_resource(SimEventQueue::<ReputationTierChanged>::new());
        world.insert_resource(SimEventQueue::<PerceptionEvent>::new());
        world.insert_resource(SimEventQueue::<SquadAlertShared>::new());
        world.insert_resource(SimEventQueue::<RoutineEvent>::new());
        world.insert_resource(SimEventQueue::<CompanionEvent>::new());

        let mut routine = NpcRoutineAgent::new(guard_id, Chronotype::Diurnal, 1, [0.0; 3]);
        routine.schedule.add_block(RoutineBlock {
            id: "patrol_forge".to_owned(),
            start_hour: 6.0,
            end_hour: 18.0,
            channel: ActionChannel::Locomotion,
            desired_affordance: Some("anvil".to_owned()),
            base_utility: 10.0,
            preferred_seasons: vec![],
        });
        let perc = EnhancedPerceptionAgent::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], guard_fac, 1);
        let guard_ent = world.spawn((guard_id, perc, routine)).id();

        let comp = CompanionController::new(
            comp_id,
            player_id,
            [-2.0, 0.0, -2.0],
            SquadFormation::Wedge,
            0,
            1,
        );
        let comp_ent = world.spawn((comp_id, comp)).id();

        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                step_reputation_decay_system,
                step_enhanced_perception_8hz_system,
                step_npc_routines_system,
                step_companions_120hz_system,
            )
                .chain(),
        );

        let mut wallet = Wallet::new(500);
        let mut stolen_tags = StolenInventoryTags::default();

        for tick in 1_u64..=32 {
            world.resource_mut::<SimClock>().advance();
            if tick == 10 {
                // Witnessed theft + surrender cycle.
                let guard_snap = world.get::<EnhancedPerceptionAgent>(guard_ent).unwrap().clone();
                let mut rep = world.resource_mut::<ReputationLedger>();
                let mut out = evaluate_theft_attempt(
                    tick,
                    &TheftAttemptInput {
                        incident_id: 1,
                        perpetrator: player_id,
                        item: Some(ItemId(7)),
                        ownership: OwnedItemTag {
                            owner_faction: guard_fac,
                            value_gold: 50,
                        },
                        severity: TheftSeverity::Larceny,
                        position: [0.0, 0.0, 4.0],
                        stealth: StealthProfile::default(),
                        occluded_for_all: false,
                    },
                    &[TheftWitnessCandidate {
                        witness_id: guard_id,
                        perception: &guard_snap,
                        occluded: false,
                    }],
                    &mut rep,
                    Some(&mut stolen_tags),
                );
                let _ = resolve_theft_surrender(
                    &mut out.incident,
                    &mut rep,
                    &mut wallet,
                    Some(&mut stolen_tags),
                );
            }
            if tick == 15 {
                world
                    .get_mut::<EnhancedPerceptionAgent>(guard_ent)
                    .unwrap()
                    .push_stimulus(EnhancedPerceptionStimulus {
                        target: StableSimId(99),
                        target_faction: bandit_fac,
                        position: [0.0, 0.0, 6.0],
                        occluded: false,
                        stealth: StealthProfile {
                            weapon_drawn: true,
                            ..StealthProfile::default()
                        },
                        force_suspicious: false,
                    });
            }
            if tick == 20 {
                world
                    .resource_mut::<SocietyWorldEnv>()
                    .weather_shelter_required = true;
            }
            if tick == 26 {
                world
                    .resource_mut::<SocietyWorldEnv>()
                    .weather_shelter_required = false;
            }

            schedule.run(&mut world);
            let digest = compute_npc_society_digest(&mut world);
            let env = *world.resource::<SocietyWorldEnv>();
            let rep_score = world
                .resource::<ReputationLedger>()
                .score(player_id, guard_fac);
            let comp_pos = world.get::<CompanionController>(comp_ent).unwrap().position();
            let rev_prog = world
                .get::<CompanionController>(comp_ent)
                .unwrap()
                .revive_progress();
            let guard_perc = world.get::<EnhancedPerceptionAgent>(guard_ent).unwrap();
            let peak_susp = guard_perc
                .suspicion_by_target
                .values()
                .map(|m| m.level)
                .fold(0.0_f32, f32::max);

            let mut frame = OracleFrame::new(tick, digest)
                .with_scalar("world_hour", f64::from(env.hour_of_day))
                .with_scalar("suspicion_level", f64::from(peak_susp))
                .with_scalar("companion_x", f64::from(comp_pos[0]))
                .with_scalar("revive_progress", f64::from(rev_prog))
                .with_counter("rep_score", i64::from(rep_score))
                .with_counter("wallet_gold", wallet.currency as i64)
                .with_tag(format!("alert:{:?}", guard_perc.memory.alertness));
            for ev in world
                .resource_mut::<SimEventQueue<PerceptionEvent>>()
                .drain()
                .collect::<Vec<_>>()
            {
                frame = frame.with_event(format!("perc:{ev:?}"));
            }
            for ev in world
                .resource_mut::<SimEventQueue<RoutineEvent>>()
                .drain()
                .collect::<Vec<_>>()
            {
                frame = frame.with_event(format!("routine:{ev:?}"));
            }
            trace.push_frame(frame);
        }

        trace
    }
}

// ============================================================================
// Sheet 18 — Exploration & Media (`sheet_18_exploration_media`)
// ============================================================================

struct Sheet18ExplorationMediaHarness;

impl SpecSheetHarness for Sheet18ExplorationMediaHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_18_exploration_media"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), DEFAULT_SIM_HZ, seed);
        let mut world = World::new();
        register_exploration_media_resources(&mut world);

        let relic_def = InspectableDef {
            id: InspectableId(1),
            title: "Astrolabe".to_owned(),
            min_zoom: 0.5,
            max_zoom: 2.5,
            default_zoom: 1.0,
            default_yaw_rad: 0.0,
            default_pitch_rad: 0.0,
            hotspots: vec![InspectHotspot {
                hotspot_id: HotspotId(1),
                label_key: "astrolabe.dial".to_owned(),
                yaw_rad: 0.3,
                pitch_rad: 0.1,
                tolerance_rad: 0.15,
                unlocks_codex: Some(CodexEntryId(1)),
                grants_flag: Some(FlagId(7)),
            }],
        };
        world
            .resource_mut::<InspectableCatalog>()
            .register(relic_def.clone());
        world.resource_mut::<CodexCatalog>().register(CodexEntryDef {
            id: CodexEntryId(1),
            category: CodexCategory::Lore,
            title: "Astrolabe Charter".to_owned(),
            pages: vec!["Page 1".to_owned(), "Page 2".to_owned()],
            related: vec![],
        });
        {
            let mut vn = world.resource_mut::<VnSceneState>();
            vn.typewriter_ticks_per_char = 1;
            vn.set_portrait(VnCharacterLayer {
                speaker: SpeakerId(1),
                slot: VnPortraitSlot::Left,
                expression: VnExpression::Happy,
                highlighted: true,
            });
            vn.present_node(
                DialogueId(1),
                DialogueNodeId(1),
                SpeakerId(1),
                "Look at this dial.",
                Some(VnBackgroundId(2)),
            );
        }

        let mut quests = QuestJournal::new();
        let mut schedule = Schedule::default();
        schedule.add_systems(step_exploration_media_system);

        for tick in 1_u64..=24 {
            match tick {
                1 => {
                    world.resource_mut::<MusicDirectorInputResource>().0 = MusicDirectorInput {
                        region_mood: MusicMood::Explore,
                        max_alert_tier: AlertnessTier::Unaware,
                        wave_active: false,
                        boss_active: false,
                        in_dialogue: false,
                        day_phase: DayPhase::Day,
                    };
                    let _ = world.resource_mut::<InspectionSession>().begin(&relic_def);
                }
                5 => {
                    let mut session = world.resource::<InspectionSession>().clone();
                    session.set_view(&relic_def, 0.3, 0.1, 1.5);
                    let mut codex = world.resource::<CodexJournal>().clone();
                    let _ = session.probe_alignment(&relic_def, Some(&mut codex), Some(&mut quests));
                    *world.resource_mut::<InspectionSession>() = session;
                    *world.resource_mut::<CodexJournal>() = codex;
                }
                10 => {
                    let catalog = world.resource::<CodexCatalog>().clone();
                    let _ = world
                        .resource_mut::<CodexJournal>()
                        .open_entry_book(&catalog, CodexEntryId(1));
                    world.resource_mut::<VnSceneState>().mark_current_node_read();
                    world
                        .resource_mut::<VnSceneState>()
                        .record_choice(DialogueOptionId(1), "Examine");
                }
                14 => {
                    world.resource_mut::<MusicDirectorInputResource>().0 = MusicDirectorInput {
                        region_mood: MusicMood::Explore,
                        max_alert_tier: AlertnessTier::Combat,
                        wave_active: true,
                        boss_active: false,
                        in_dialogue: true,
                        day_phase: DayPhase::Night,
                    };
                }
                _ => {}
            }

            schedule.run(&mut world);
            let digest = compute_exploration_media_digest(&world);
            let session = world.resource::<InspectionSession>().clone();
            let codex_cat = world.resource::<CodexCatalog>().clone();
            let codex = world.resource::<CodexJournal>().clone();
            let vn = world.resource::<VnSceneState>().clone();
            let music = world.resource::<MusicDirectorState>().clone();
            let cues: Vec<MusicCueChanged> = world
                .resource_mut::<SimEventQueue<MusicCueChanged>>()
                .drain()
                .collect();

            let mut frame = OracleFrame::new(tick, digest)
                .with_scalar("inspect_yaw", f64::from(session.yaw_rad))
                .with_scalar("inspect_zoom", f64::from(session.zoom))
                .with_scalar(
                    "codex_completion",
                    f64::from(codex.completion_percentage(&codex_cat)),
                )
                .with_scalar("music_intensity", f64::from(music.smoothed_intensity))
                .with_counter("unread_count", codex.unread_count() as i64)
                .with_counter("vn_visible_chars", i64::from(vn.visible_chars))
                .with_counter("vn_read_nodes", vn.read_nodes.len() as i64)
                .with_tag(format!("mood:{:?}", music.active_mood));
            for c in cues {
                frame = frame.with_event(format!("music:{:?}->{:?}", c.previous_mood, c.new_mood));
            }
            trace.push_frame(frame);
        }

        trace
    }
}

// ============================================================================
// Sheet 19 — Multiplayer Ops (`sheet_19_multiplayer_ops`)
// ============================================================================

struct Sheet19MultiplayerOpsHarness;

impl SpecSheetHarness for Sheet19MultiplayerOpsHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_19_multiplayer_ops"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut trace = OracleTrace::new(self.sheet_id(), DEFAULT_SIM_HZ, seed);
        let mut world = World::new();
        world.insert_resource(SimClock::new(DEFAULT_SIM_HZ));

        let p1 = StableSimId(1);
        let p2 = StableSimId(2);
        let npc_id = StableSimId(3);
        let greet_tag = TagId(1);

        let mut router = ChatRouter::new(ChatRateLimitConfig::from_rate_hz(4, 2.0, 120), 20.0, 16);
        router.upsert_participant(ChatParticipant {
            id: p1,
            position: [0.0, 0.0, 0.0],
            party_id: Some(1),
            guild_id: Some(MpGuildId(1)),
        });
        router.upsert_participant(ChatParticipant {
            id: p2,
            position: [5.0, 0.0, 0.0],
            party_id: Some(1),
            guild_id: Some(MpGuildId(1)),
        });
        world.insert_resource(router);
        world.insert_resource(ChatEventQueue::default());

        let mut console = ConsoleCommandRegistry::default();
        console
            .register(CommandDef {
                name: "bonus".to_owned(),
                help: "Award bonus points".to_owned(),
                min_privilege: CommandPrivilege::Admin,
                args: vec![CommandArgSpec::Int],
                cheats_flagged: true,
            })
            .unwrap();
        world.insert_resource(console);

        let mut emote_cat = EmoteCatalog::new();
        emote_cat.register(EmoteDef {
            id: EmoteId(1),
            name: "wave".to_owned(),
            duration_ticks: 4,
            looping: false,
            cancel_on_move: true,
            social_tag: greet_tag,
        });
        world.insert_resource(emote_cat);
        world.insert_resource(EmoteEventQueue::default());

        let mut guilds = GuildRegistry::default();
        let gid = guilds.create_guild(p1, "Dawnwatch", "DAWN", 0).unwrap();
        let gid2 = guilds
            .create_guild(StableSimId(99), "Ironhold", "IRON", 0)
            .unwrap();
        guilds.invite(gid, p1, p2, 0).unwrap();
        guilds.accept(gid, p2, 0).unwrap();
        guilds.promote(gid, p1, p2, GuildRankId(1)).unwrap();
        guilds
            .set_diplomacy(gid, p1, gid2, GuildDiplomacyStanding::Ally)
            .unwrap();
        world.insert_resource(guilds);

        let waves = WaveDirector::new(
            WaveScheduleDef {
                base_budget: 10,
                budget_per_wave_linear: 5,
                budget_growth_factor: 1.2,
                player_budget_scale: 0.5,
                boss_wave_interval: 2,
                boss_budget_multiplier: 1.5,
                max_concurrent_alive: 3,
                spawn_interval_ticks: 2,
                intermission_ticks: 4,
                spawn_point_count: 4,
                max_waves: Some(3),
            },
            vec![
                WaveEnemyArchetype {
                    archetype_id: 1,
                    cost_points: 5,
                    min_wave: 1,
                    is_boss: false,
                },
                WaveEnemyArchetype {
                    archetype_id: 99,
                    cost_points: 15,
                    min_wave: 2,
                    is_boss: true,
                },
            ],
            2,
            100,
            seed,
        );
        world.insert_resource(waves);

        let scores = ScoreTracker::new(
            vec![ScorestreakDef {
                reward_id: 1,
                name: "SupplyDrop".to_owned(),
                point_threshold: 200,
            }],
            100,
            50,
            false,
        );
        world.insert_resource(scores);

        let p1_ent = world
            .spawn((
                p1,
                EmoteState::default(),
                EmoteMotionState {
                    is_moving: false,
                    position: [0.0, 0.0, 0.0],
                },
            ))
            .id();
        world.spawn(EmoteNpcListener {
            npc_id,
            reaction_radius: 10.0,
            position: [3.0, 0.0, 0.0],
            watched_tags: BTreeSet::from([greet_tag]),
            last_reaction: None,
        });

        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                step_chat_router_system,
                step_emotes_system,
                step_wave_director_system,
            )
                .chain(),
        );

        for tick in 1_u64..=24 {
            world.resource_mut::<SimClock>().advance();
            match tick {
                1 => {
                    world.resource_mut::<WaveDirector>().start();
                    world
                        .resource_mut::<ChatEventQueue>()
                        .outbound
                        .push(ChatSendCommand {
                            sender: p1,
                            channel: ChatChannel::Proximity,
                            recipient: None,
                            tokens: vec![ChatRichToken::Plain("Ready\x07!".to_owned())],
                        });
                    let cat = world.resource::<EmoteCatalog>().clone();
                    let mut st = *world.get::<EmoteState>(p1_ent).unwrap();
                    let mut q = world.resource::<EmoteEventQueue>().clone();
                    trigger_emote(p1, EmoteId(1), Some(npc_id), &mut st, &cat, &mut q, tick)
                        .unwrap();
                    *world.get_mut::<EmoteState>(p1_ent).unwrap() = st;
                    *world.resource_mut::<EmoteEventQueue>() = q;
                }
                6 => {
                    let _ = world.resource_mut::<ConsoleCommandRegistry>().execute(
                        p1,
                        CommandPrivilege::Admin,
                        "bonus 50",
                        tick,
                    );
                    let _ = world.resource_mut::<WaveDirector>().notify_enemy_died(1);
                    let _ = world.resource_mut::<ScoreTracker>().record_kill(p1, 0);
                    let _ = world.resource_mut::<ScoreTracker>().record_assist(p2, 0);
                }
                12 => {
                    let _ = world.resource_mut::<WaveDirector>().notify_enemy_died(1);
                    let _ = world.resource_mut::<ScoreTracker>().record_kill(p1, 25);
                }
                _ => {}
            }

            schedule.run(&mut world);
            let digest = compute_multiplayer_ops_digest(
                world.resource::<ChatRouter>(),
                world.resource::<ConsoleCommandRegistry>(),
                world.resource::<EmoteCatalog>(),
                world.resource::<GuildRegistry>(),
                world.resource::<WaveDirector>(),
                world.resource::<ScoreTracker>(),
            );
            let chat_len = world.resource::<ChatRouter>().scrollback().len();
            let audit_len = world.resource::<ConsoleCommandRegistry>().audit_log().len();
            let wd = world.resource::<WaveDirector>().clone();
            let p1_score = world
                .resource::<ScoreTracker>()
                .player(p1)
                .map_or(0, |r| r.total_score);

            let mut frame = OracleFrame::new(tick, digest)
                .with_scalar(
                    "wave_budget",
                    f64::from(wd.compute_wave_budget(wd.current_wave().max(1))),
                )
                .with_counter("chat_scrollback", chat_len as i64)
                .with_counter("audit_entries", audit_len as i64)
                .with_counter("wave_number", i64::from(wd.current_wave()))
                .with_counter("alive_enemies", wd.alive_enemies() as i64)
                .with_counter("player_score", p1_score as i64)
                .with_tag(format!("wave_phase:{:?}", wd.phase()));
            for b in &world.resource::<EmoteEventQueue>().broadcasts {
                frame = frame.with_event(format!("emote:{:?}", b.kind));
            }
            trace.push_frame(frame);
        }

        trace
    }
}

// ============================================================================
// Oracle Determinism & Canonical JSON Round-Trip Suite (Sheets 13–19)
// ============================================================================

#[test]
fn wave3_4_all_seven_sheets_oracle_determinism_finiteness_and_json_roundtrip() {
    let seed = 0x2026_CAFE_BEEF_1319;
    let t13 = verify_sheet_determinism_and_finiteness(&Sheet13LockSystemHarness, seed)
        .expect("sheet_13_lock_system oracle trace");
    let t14 = verify_sheet_determinism_and_finiteness(&Sheet14TimeWeatherRegionsHarness, seed)
        .expect("sheet_14_time_weather_regions oracle trace");
    let t15 = verify_sheet_determinism_and_finiteness(&Sheet15ProgressionAbilitiesHarness, seed)
        .expect("sheet_15_progression_abilities oracle trace");
    let t16 = verify_sheet_determinism_and_finiteness(&Sheet16WorldInteractionHarness, seed)
        .expect("sheet_16_world_interaction oracle trace");
    let t17 = verify_sheet_determinism_and_finiteness(&Sheet17NpcSocietyHarness, seed)
        .expect("sheet_17_npc_society oracle trace");
    let t18 = verify_sheet_determinism_and_finiteness(&Sheet18ExplorationMediaHarness, seed)
        .expect("sheet_18_exploration_media oracle trace");
    let t19 = verify_sheet_determinism_and_finiteness(&Sheet19MultiplayerOpsHarness, seed)
        .expect("sheet_19_multiplayer_ops oracle trace");

    for (expected_id, trace) in [
        ("sheet_13_lock_system", &t13),
        ("sheet_14_time_weather_regions", &t14),
        ("sheet_15_progression_abilities", &t15),
        ("sheet_16_world_interaction", &t16),
        ("sheet_17_npc_society", &t17),
        ("sheet_18_exploration_media", &t18),
        ("sheet_19_multiplayer_ops", &t19),
    ] {
        assert_eq!(trace.sheet_id, expected_id);
        assert!(!trace.frames.is_empty());
        assert_ne!(trace.trace_digest(), 0);
    }
}

// ============================================================================
// Adversarial P0/P1 Regression Tests (W4-SIM-G1 .. W4-SIM-G12)
// ============================================================================

#[test]
fn adversarial_g1_g9_world_env_u64_max_calendar_recurring_alarm_and_nan_weather() {
    // G1: AdvanceGameSeconds(u64::MAX) with recurring alarm interval=1 must run in O(1),
    // never overflow, never OOM, and disable/break saturated recurring alarm cleanly.
    let mut cal = WorldCalendar::default();
    let _ = cal.schedule_alarm(
        1,
        AlarmSchedule::Recurring {
            next_trigger_game_secs: cal.total_game_seconds + 1,
            interval_secs: 1,
        },
    );
    let _ = cal.schedule_alarm(
        2,
        AlarmSchedule::OneShot {
            trigger_at_game_secs: cal.total_game_seconds + 5,
        },
    );
    let _ = cal.schedule_alarm(
        3,
        AlarmSchedule::Daily {
            target_second_of_day: 0,
            last_fired_day_index: None,
        },
    );

    let mut events = Vec::new();
    cal.advance_game_seconds(u64::MAX, &mut events);
    assert_eq!(cal.total_game_seconds, u64::MAX);
    assert!(events.len() <= 16, "rollover & alarm events must be O(1) bounded");
    assert!(cal.solar_elevation_rad.is_finite());
    assert!(cal.moon_phase.is_finite());
    assert!(cal.ambient_lux.is_finite());

    // Subsequent step at u64::MAX must NOT hang on saturated recurring alarm.
    let mut events2 = Vec::new();
    cal.advance_game_seconds(10, &mut events2);
    assert!(events2.len() <= 16);

    // G1 (:864): min_hold_ticks = u32::MAX must not overflow.
    let mut profile = BiomeWeatherProfile::temperate(BiomeId(5));
    profile.min_hold_ticks = u32::MAX;
    profile.max_hold_ticks = u32::MAX;
    profile.base_temp_c = f32::NAN;
    let mut rng = SimRng::new(99);
    let mut ws = WeatherState::new(WeatherKind::Clear, BiomeId(5), 1);
    let mut w_evs = Vec::new();
    ws.step_tick(&profile, Season::Winter, &mut rng, &mut w_evs);
    assert!(ws.modifiers.ambient_temp_c.is_finite());

    // G9: WeatherModifiers::lerp guards NaN/Inf t and sanitizes fields.
    let lerped_nan = WeatherModifiers::lerp(
        WeatherKind::Clear.baseline_modifiers(f32::NAN),
        WeatherKind::Storm.baseline_modifiers(f32::INFINITY),
        f32::NAN,
    );
    assert!(lerped_nan.wetness_rate.is_finite());
    assert!(lerped_nan.visibility_mult.is_finite());
    assert!(lerped_nan.hearing_noise_floor.is_finite());
    assert!(lerped_nan.wind_speed.is_finite());
    assert!(lerped_nan.ambient_temp_c.is_finite());

    // G9: BiomeWeatherCatalog sanitizes base_temp_c and CausalEnvResource sync stays finite.
    let mut catalog = BiomeWeatherCatalog::default();
    catalog.register(profile);
    assert!(catalog.get(BiomeId(5)).unwrap().base_temp_c.is_finite());

    let mut world = World::new();
    ws.modifiers = WeatherModifiers {
        wetness_rate: f32::NAN,
        visibility_mult: f32::INFINITY,
        hearing_noise_floor: f32::NEG_INFINITY,
        wind_speed: f32::NAN,
        ambient_temp_c: f32::INFINITY,
    };
    world.insert_resource(ws);
    world.insert_resource(CausalEnvResource::default());
    let mut sched = Schedule::default();
    sched.add_systems(sync_world_env_to_causal_env_system);
    sched.run(&mut world);
    let env = world.resource::<CausalEnvResource>().0;
    assert!(env.ambient_temp_c.is_finite());
    assert!(env.wind_speed_mps.is_finite() && env.wind_speed_mps >= 0.0);
    assert!(env.precip_rate.is_finite() && (0.0..=1.0).contains(&env.precip_rate));
    assert!(env.humidity.is_finite() && (0.0..=1.0).contains(&env.humidity));
}

#[test]
fn adversarial_g2_g3_world_interaction_huge_yaw_o1_and_non_finite_guards() {
    // G2: 1.5e8_f32 yaw must wrap in O(1) without infinite loop!
    let mut mover = KinematicSurfaceMover::new(
        SurfaceMoverMode::Loop,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        10.0,
        0,
    );
    mover.waypoint_yaws = vec![1.5e8_f32, -1.5e8_f32];
    mover.current_yaw = 1.5e8_f32;
    mover.segment_start_yaw = 1.5e8_f32;
    mover.step_one_tick(0.05);
    assert!(mover.current_yaw.is_finite() && (-PI..=PI).contains(&mover.current_yaw));
    assert!(mover.delta_yaw.is_finite() && (-PI..=PI).contains(&mover.delta_yaw));

    // G3: Non-finite speed / dt in KinematicSurfaceMover must not corrupt position.
    let saved_pos = mover.current_pos;
    mover.speed_mps = f32::NAN;
    mover.step_one_tick(0.05);
    assert_eq!(mover.current_pos, saved_pos);
    mover.speed_mps = f32::INFINITY;
    mover.step_one_tick(0.05);
    assert_eq!(mover.current_pos, saved_pos);
    mover.speed_mps = 5.0;
    mover.step_one_tick(f64::NAN);
    assert_eq!(mover.current_pos, saved_pos);
    mover.step_one_tick(f64::INFINITY);
    assert_eq!(mover.current_pos, saved_pos);
    mover.step_one_tick(-1.0);
    assert_eq!(mover.current_pos, saved_pos);

    // G3: Non-finite speed / dt in RouteFollower must not corrupt position.
    let route = WaypointRoute {
        id: RouteId(1),
        mode: RouteLoopMode::Once,
        default_speed_mps: f32::NAN,
        nodes: vec![WaypointNode {
            pos: [10.0, 0.0, 0.0],
            dwell_ticks: 0,
            speed_override: Some(f32::INFINITY),
            action_tag: None,
        }],
    };
    let mut follower = RouteFollower::new(RouteId(1), [1.0, 2.0, 3.0]);
    assert!(step_route_follower(StableSimId(1), &mut follower, &route, 0.01).is_empty());
    assert_eq!(follower.pos, [1.0, 2.0, 3.0]);
    assert!(step_route_follower(StableSimId(1), &mut follower, &route, f64::NAN).is_empty());
    assert_eq!(follower.pos, [1.0, 2.0, 3.0]);

    // G3: Non-finite mount_pos / mount_yaw in dismount_entity_from must return finite exit.
    let mut seats = MountSeats::new(
        MountKind::GroundVehicle,
        vec![SeatDef {
            local_offset: [0.0, 0.0, 0.0],
            role: SeatRole::Driver,
            exit_offset: [-2.0, 0.0, 0.0],
        }],
    );
    seats.occupants[0] = Some(StableSimId(7));
    let mut rider_state = Some(RiderState {
        mount: StableSimId(9),
        seat_index: 0,
    });
    let exit = dismount_entity_from(
        StableSimId(7),
        &mut rider_state,
        &mut seats,
        [f32::NAN, f32::INFINITY, 5.0],
        1.5e8_f32,
        |_| false,
    )
    .expect("dismount sanitizes non-finite mount pose");
    assert!(exit.iter().all(|c| c.is_finite()));
}

#[test]
fn adversarial_g4_g7_g10_progression_duplicate_costs_atomicity_zoom_and_determinism() {
    let mana = AbilityResourceId(1);
    let missing_res = AbilityResourceId(99);
    let stamina = MeterId(0);
    let mut schema = SurvivalSchema::new();
    schema.register_meter(MeterDef {
        id: stamina,
        min: 0.0,
        max: 100.0,
        initial: 40.0,
        rate_per_sec: 0.0,
        low_threshold: None,
        high_threshold: None,
    });
    let mut meters = SurvivalMeters::from_schema(&schema);

    // G4: AbilityResourcePool rejects NaN / Inf / negative values.
    let mut pool = AbilityResourcePool::new();
    pool.set_slot(mana, f64::NAN, 100.0, 5.0);
    assert_eq!(pool.get(mana), None);
    pool.set_slot(mana, -5.0, 100.0, 5.0);
    assert_eq!(pool.get(mana), None);
    pool.set_slot(mana, 40.0, 100.0, 5.0);
    assert!(pool.apply_delta(mana, f64::NAN).is_err());
    assert!(pool.consume(mana, -10.0).is_err());
    assert!(pool.consume(mana, f64::NAN).is_err());
    assert_eq!(pool.get(mana), Some(40.0));

    // G4: Duplicate costs aggregated by ID (30 + 30 = 60 > 40) rejected atomically.
    let ab_dup = AbilitySpecId(1);
    let ab_bad_payload = AbilitySpecId(2);
    let ab_nan_cost = AbilitySpecId(3);
    let mut catalog = AbilityCatalog::new();
    catalog.register(AbilitySpec {
        id: ab_dup,
        name_key: "dup".to_owned(),
        delivery: AbilityDelivery::InstantSelf,
        windup_ticks: 0,
        active_ticks: 0,
        channel_ticks: 0,
        recovery_ticks: 0,
        cooldown_ticks: 20,
        required_tags: TagBitSet::new(),
        blocked_tags: TagBitSet::new(),
        costs: vec![
            AbilityCost::Resource {
                resource: mana,
                amount: 30.0,
            },
            AbilityCost::Resource {
                resource: mana,
                amount: 30.0,
            },
        ],
        on_windup_cues: vec![],
        on_active_cues: vec![AbilityCueSpec::Audio { cue_id: 1 }],
        on_channel_cues: vec![],
        on_recovery_cues: vec![],
        effects: vec![],
        channel_pulse_interval_ticks: None,
        channel_pulse_effects: vec![],
    });
    catalog.register(AbilitySpec {
        id: ab_bad_payload,
        name_key: "bad_payload".to_owned(),
        delivery: AbilityDelivery::InstantSelf,
        windup_ticks: 0,
        active_ticks: 0,
        channel_ticks: 0,
        recovery_ticks: 0,
        cooldown_ticks: 30,
        required_tags: TagBitSet::new(),
        blocked_tags: TagBitSet::new(),
        costs: vec![
            AbilityCost::Meter {
                meter: stamina,
                amount: 10.0,
            },
            AbilityCost::Resource {
                resource: mana,
                amount: 10.0,
            },
        ],
        on_windup_cues: vec![],
        on_active_cues: vec![AbilityCueSpec::Vfx {
            cue_id: 9,
            attach_socket: None,
        }],
        on_channel_cues: vec![],
        on_recovery_cues: vec![],
        effects: vec![AbilityEffectPayload::ResourceDelta {
            resource: missing_res,
            delta: 5.0,
        }],
        channel_pulse_interval_ticks: None,
        channel_pulse_effects: vec![],
    });
    catalog.register(AbilitySpec {
        id: ab_nan_cost,
        name_key: "nan_cost".to_owned(),
        delivery: AbilityDelivery::InstantSelf,
        windup_ticks: 0,
        active_ticks: 0,
        channel_ticks: 0,
        recovery_ticks: 0,
        cooldown_ticks: 10,
        required_tags: TagBitSet::new(),
        blocked_tags: TagBitSet::new(),
        costs: vec![AbilityCost::Resource {
            resource: mana,
            amount: f64::NAN,
        }],
        on_windup_cues: vec![],
        on_active_cues: vec![],
        on_channel_cues: vec![],
        on_recovery_cues: vec![],
        effects: vec![],
        channel_pulse_interval_ticks: None,
        channel_pulse_effects: vec![],
    });

    let mut caster = AbilityCasterState::new();
    caster.grant(ab_dup, AbilityGrantSource::Base);
    caster.grant(ab_bad_payload, AbilityGrantSource::Base);
    caster.grant(ab_nan_cost, AbilityGrantSource::Base);
    let mut cues = SimEventQueue::new();
    let mut outcomes = SimEventQueue::new();

    {
        let mut targets = AbilityEffectTargets {
            entity_id: StableSimId(1),
            meters: Some(&mut meters),
            survival_schema: Some(&schema),
            resources: Some(&mut pool),
            stats: None,
            asc: None,
            outcomes: &mut outcomes,
        };
        assert_eq!(
            try_cast_ability(&catalog, &mut caster, ab_dup, None, &mut targets, &mut cues),
            Err(ProgressionError::InsufficientResource {
                resource: mana,
                needed: 60.0,
                available: 40.0,
            })
        );
        assert_eq!(
            try_cast_ability(
                &catalog,
                &mut caster,
                ab_bad_payload,
                None,
                &mut targets,
                &mut cues
            ),
            Err(ProgressionError::UnknownResource(missing_res))
        );
        assert!(matches!(
            try_cast_ability(
                &catalog,
                &mut caster,
                ab_nan_cost,
                None,
                &mut targets,
                &mut cues
            ),
            Err(ProgressionError::InvalidAmount { .. })
        ));
    }

    // Strict atomicity: zero cooldowns, zero drained meters/resources, zero emitted cues!
    assert_eq!(pool.get(mana), Some(40.0));
    assert_eq!(meters.get(stamina), Some(40.0));
    assert_eq!(caster.cooldown_remaining(ab_dup), 0);
    assert_eq!(caster.cooldown_remaining(ab_bad_payload), 0);
    assert!(caster.active_cast.is_none());
    assert!(cues.is_empty());

    // G7: CharacterPreviewState::set_zoom validates NaN/inverted/negative min_zoom/max_zoom.
    let mut preview = CharacterPreviewState::new();
    preview.min_zoom = f32::NAN;
    preview.max_zoom = f32::NAN;
    preview.set_zoom(f32::NAN);
    assert!(preview.zoom.is_finite() && preview.zoom >= DEFAULT_PREVIEW_MIN_ZOOM);
    assert!(preview.min_zoom.is_finite() && preview.max_zoom.is_finite());
    assert!(preview.min_zoom <= preview.max_zoom);

    preview.min_zoom = 3.0;
    preview.max_zoom = 1.0;
    preview.set_zoom(2.0);
    assert!((preview.zoom - 2.0).abs() < 1e-6);
    assert_eq!(preview.min_zoom, 1.0);
    assert_eq!(preview.max_zoom, 3.0);

    preview.min_zoom = -5.0;
    preview.max_zoom = 0.0;
    preview.set_zoom(99.0);
    assert_eq!(preview.zoom, DEFAULT_PREVIEW_MAX_ZOOM);

    // G10: step_abilities_system & evaluate_unlocks_system produce identical event order regardless of spawn order.
    fn run_spawn_order(reverse: bool) -> (Vec<AbilityCueEvent>, Vec<UnlockGrantedEvent>) {
        let mut world = World::new();
        world.insert_resource(SimClock::new(DEFAULT_SIM_HZ));
        world.insert_resource(SimEventQueue::<SimOutcome>::new());
        register_progression_resources(&mut world);

        let ab = AbilitySpecId(1);
        world.resource_mut::<AbilityCatalog>().register(AbilitySpec {
            id: ab,
            name_key: "ping".to_owned(),
            delivery: AbilityDelivery::InstantSelf,
            windup_ticks: 1,
            active_ticks: 1,
            channel_ticks: 0,
            recovery_ticks: 0,
            cooldown_ticks: 0,
            required_tags: TagBitSet::new(),
            blocked_tags: TagBitSet::new(),
            costs: vec![],
            on_windup_cues: vec![],
            on_active_cues: vec![AbilityCueSpec::Audio { cue_id: 7 }],
            on_channel_cues: vec![],
            on_recovery_cues: vec![],
            effects: vec![],
            channel_pulse_interval_ticks: None,
            channel_pulse_effects: vec![],
        });
        world.resource_mut::<UnlockCatalog>().register(UnlockDef {
            id: UnlockId(1),
            category: UnlockCategory::Codex,
            name_key: "u1".to_owned(),
            predicate: UnlockPredicate::Always,
        });

        let ids = if reverse {
            [StableSimId(20), StableSimId(10)]
        } else {
            [StableSimId(10), StableSimId(20)]
        };
        for id in ids {
            let mut caster = AbilityCasterState::new();
            caster.grant(ab, AbilityGrantSource::Base);
            let mut dummy_cues = SimEventQueue::new();
            let mut dummy_out = SimEventQueue::new();
            let cat = world.resource::<AbilityCatalog>().clone();
            let mut targets = AbilityEffectTargets {
                entity_id: id,
                meters: None,
                survival_schema: None,
                resources: None,
                stats: None,
                asc: None,
                outcomes: &mut dummy_out,
            };
            let _ = try_cast_ability(&cat, &mut caster, ab, None, &mut targets, &mut dummy_cues);
            world.spawn((id, caster, UnlockState::new()));
        }

        let mut schedule = Schedule::default();
        schedule.add_systems((step_abilities_system, evaluate_unlocks_system).chain());
        schedule.run(&mut world);

        let cues = world
            .resource_mut::<SimEventQueue<AbilityCueEvent>>()
            .drain()
            .collect();
        let unlocks = world
            .resource_mut::<SimEventQueue<UnlockGrantedEvent>>()
            .drain()
            .collect();
        (cues, unlocks)
    }

    let (c_fwd, u_fwd) = run_spawn_order(false);
    let (c_rev, u_rev) = run_spawn_order(true);
    assert_eq!(c_fwd, c_rev);
    assert_eq!(u_fwd, u_rev);
    assert_eq!(c_fwd.len(), 2);
    assert_eq!(u_fwd.len(), 2);
    assert_eq!(u_fwd[0].entity, StableSimId(10));
    assert_eq!(u_fwd[1].entity, StableSimId(20));
    assert!(matches!(
        c_fwd[0],
        AbilityCueEvent::Audio {
            entity: StableSimId(10),
            ..
        }
    ));
    assert!(matches!(
        c_fwd[1],
        AbilityCueEvent::Audio {
            entity: StableSimId(20),
            ..
        }
    ));
}

#[test]
fn adversarial_g5_security_nan_lockpick_and_alarm_radius() {
    let lock_nan = LockState::new(LockDifficulty::Adept, true)
        .with_alarm_noise_radius(f32::NAN)
        .with_relock_after_secs(f32::INFINITY, 120);
    assert_eq!(lock_nan.alarm_noise_radius, 0.0);
    let lock_inf = LockState::new(LockDifficulty::Adept, true)
        .with_alarm_noise_radius(f32::INFINITY);
    assert_eq!(lock_inf.alarm_noise_radius, 0.0);

    // Direct LockpickMinigame guards against NaN/Inf config and inputs.
    let mut mg = LockpickMinigame::new(
        LockpickConfig {
            sweet_spot_deg: f32::NAN,
            sweet_spot_half_width_deg: f32::NAN,
            partial_turn_falloff_deg: f32::NAN,
            max_pick_durability: f32::INFINITY,
            binding_damage_per_sec: f32::NAN,
            turn_speed: f32::NAN,
            return_speed: f32::NAN,
        },
        2,
    );
    mg.set_pick_angle(f32::NAN);
    mg.rotate_pick(f32::INFINITY);
    let _ = mg.step(0.016, f32::NAN);
    assert!(mg.pick_angle_deg.is_finite());
    assert!(mg.tension_torque.is_finite());
    assert!(mg.cylinder_progress.is_finite());
    assert!(mg.pick_durability.is_finite());
    assert!(mg.max_allowed_progress().is_finite());

    // SecurityCmd handlers reject NaN/Inf cleanly.
    let mut world = World::new();
    world.insert_resource(SimClock::new(DEFAULT_SIM_HZ));
    world.insert_resource(SimRng::new(77));
    world.insert_resource(StableIdAllocator::default());
    world.insert_resource(StableEntityIndex::default());
    world.insert_resource(SimEventQueue::<SecurityCmd>::new());
    world.insert_resource(SimEventQueue::<SecurityEvent>::new());
    world.insert_resource(SimEventQueue::<SimOutcome>::new());

    let actor = spawn_with_stable_id(&mut world, ActorCredentials::new(PrincipalId(1)));
    let chest = spawn_with_stable_id(&mut world, LockState::new(LockDifficulty::Adept, true));
    let mut sched = Schedule::default();
    sched.add_systems((advance_clock, step_security_system).chain());

    {
        let mut q = world.resource_mut::<SimEventQueue<SecurityCmd>>();
        q.push(SecurityCmd::StartLockpick {
            actor,
            lock: chest,
            picks_available: 2,
            sweet_spot_deg: Some(f32::NAN),
        });
        q.push(SecurityCmd::StartLockpick {
            actor,
            lock: chest,
            picks_available: 2,
            sweet_spot_deg: Some(15.0),
        });
        q.push(SecurityCmd::SetLockpickAngle {
            actor,
            lock: chest,
            angle_deg: f32::NAN,
        });
        q.push(SecurityCmd::RotateLockpick {
            actor,
            lock: chest,
            delta_deg: f32::INFINITY,
        });
        q.push(SecurityCmd::StepLockpick {
            actor,
            lock: chest,
            tension_torque: f32::NAN,
        });
    }
    sched.run(&mut world);
    let evs: Vec<SecurityEvent> = world
        .resource_mut::<SimEventQueue<SecurityEvent>>()
        .drain()
        .collect();
    let non_finite_rejects = evs
        .iter()
        .filter(|e| {
            matches!(
                e,
                SecurityEvent::CommandRejected {
                    error: SecurityError::NonFiniteParameter { .. }
                }
            )
        })
        .count();
    assert_eq!(non_finite_rejects, 4);

    let chest_ent = world.resource::<StableEntityIndex>().get(chest).unwrap();
    let active_mg = world
        .get::<LockState>(chest_ent)
        .unwrap()
        .minigame
        .as_ref()
        .expect("valid start succeeded");
    assert!(active_mg.pick_angle_deg.is_finite());
    assert!(active_mg.cylinder_progress.is_finite());
    assert!(active_mg.pick_durability.is_finite());
}

#[test]
fn adversarial_g6_npc_society_nan_stealth_suspicion_world_env_and_companion_dt() {
    let bad_stealth = StealthProfile {
        crouching: false,
        light_level: f32::NAN,
        weather_visibility_mult: f32::NAN,
        weather_noise_floor: f32::NAN,
        weapon_drawn: true,
        speed_mps: f32::INFINITY,
    };
    assert!(bad_stealth.visual_conspicuity().is_finite() && bad_stealth.visual_conspicuity() > 0.0);
    assert!(bad_stealth.acoustic_signature().is_finite() && bad_stealth.acoustic_signature() >= 0.0);

    let cfg = EnhancedPerceptionConfig::default();
    let mut meter = SuspicionMeter::default();
    meter.apply_delta(f32::NAN, 1, &cfg);
    assert!(meter.level.is_finite() && meter.peak_level.is_finite());
    meter.apply_delta(f32::INFINITY, 2, &cfg);
    assert!(meter.level.is_finite() && meter.level <= 100.0);

    let agent = EnhancedPerceptionAgent::new(
        [0.0, 0.0, 0.0],
        [f32::NAN, f32::INFINITY, 0.0],
        FactionId(1),
        1,
    );
    let (gain, _) = agent.sample_target_detectability([0.0, 0.0, 5.0], &bad_stealth, false);
    assert!(gain.is_finite() && gain >= 0.0);

    let mut env = SocietyWorldEnv {
        hour_of_day: f32::NAN,
        day: 1,
        season: AiSeason::Summer,
        weather_shelter_required: false,
        hours_per_tick: f32::INFINITY,
    };
    env.step_one_tick();
    assert!(env.hour_of_day.is_finite() && (0.0..24.0).contains(&env.hour_of_day));
    env.hours_per_tick = f32::NAN;
    env.step_one_tick();
    assert!(env.hour_of_day.is_finite() && (0.0..24.0).contains(&env.hour_of_day));

    let leader = LeaderState::default();
    let mut comp = CompanionController::new(
        StableSimId(2),
        StableSimId(1),
        [1.0, 0.0, 1.0],
        SquadFormation::Wedge,
        0,
        1,
    );
    for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
        let _ = comp.step_tick(bad_dt, 1, &leader);
        assert!(comp.position().iter().all(|c| c.is_finite()));
        assert!(comp.revive_progress().is_finite());
    }
}

#[test]
fn adversarial_g8_exploration_media_nan_duck_and_digest_coverage() {
    let mut music = MusicDirectorState::new(MusicDirectorConfig {
        escalate_dwell_ticks: 1,
        dialogue_duck_scale: f32::NAN,
        stem_ramp_rate_per_sec: f32::NAN,
        ..MusicDirectorConfig::default()
    });
    let _ = music.step_tick(MusicDirectorInput {
        region_mood: MusicMood::Combat,
        max_alert_tier: AlertnessTier::Combat,
        wave_active: true,
        boss_active: false,
        in_dialogue: true,
        day_phase: DayPhase::Day,
    });
    assert!(music.smoothed_intensity.is_finite());
    assert!(music.target_directive.intensity.is_finite());
    assert!(
        music
            .target_directive
            .target_stem_weights
            .iter()
            .all(|w| w.is_finite())
    );

    let mut world = World::new();
    register_exploration_media_resources(&mut world);
    assert!(world.contains_resource::<CodexJournal>());
    assert!(world.contains_resource::<InspectionSession>());

    let d0 = compute_exploration_media_digest(&world);
    world
        .resource_mut::<CodexJournal>()
        .unlock(CodexEntryId(42));
    let d1 = compute_exploration_media_digest(&world);
    assert_ne!(d0, d1, "CodexJournal mutation must affect media digest");

    world.resource_mut::<InspectionSession>().yaw_rad = 1.25;
    let d2 = compute_exploration_media_digest(&world);
    assert_ne!(d1, d2, "InspectionSession resource mutation must affect media digest");

    world
        .resource_mut::<VnSceneState>()
        .read_nodes
        .insert((DialogueId(3), DialogueNodeId(9)));
    let d3 = compute_exploration_media_digest(&world);
    assert_ne!(d2, d3, "VnSceneState::read_nodes mutation must affect media digest");
}

#[test]
fn adversarial_g11_multiplayer_ops_negative_radius_emote_bounds_and_wave_overflow() {
    // Negative / NaN / Inf proximity_radius must never match via squaring (-10)^2 = +100.
    let mut router = ChatRouter::default();
    let p1 = StableSimId(1);
    let p2 = StableSimId(2);
    router.upsert_participant(ChatParticipant {
        id: p1,
        position: [0.0, 0.0, 0.0],
        party_id: None,
        guild_id: None,
    });
    router.upsert_participant(ChatParticipant {
        id: p2,
        position: [1.0, 0.0, 0.0],
        party_id: None,
        guild_id: None,
    });
    for bad_radius in [-10.0, f64::NAN, f64::INFINITY] {
        router.proximity_radius = bad_radius;
        let rec = router
            .route_message(
                p1,
                ChatChannel::Proximity,
                None,
                vec![ChatRichToken::Plain("hi".to_owned())],
                1000,
            )
            .expect("routes with 0 recipients");
        assert!(
            rec.recipients.is_empty(),
            "bad proximity_radius {bad_radius} must yield 0 recipients"
        );
    }

    // Negative / NaN / Inf EmoteNpcListener::reaction_radius must never fire reactions,
    // and EmoteEventQueue must stay bounded across ticks.
    let mut world = World::new();
    let mut cat = EmoteCatalog::new();
    cat.register(EmoteDef {
        id: EmoteId(1),
        name: "cheer".to_owned(),
        duration_ticks: 1,
        looping: false,
        cancel_on_move: false,
        social_tag: TagId(5),
    });
    world.insert_resource(cat.clone());
    world.insert_resource(SimClock::default());
    world.insert_resource(EmoteEventQueue::default());
    let actor_ent = world
        .spawn((
            p1,
            EmoteState::default(),
            EmoteMotionState {
                is_moving: false,
                position: [0.0, 0.0, 0.0],
            },
        ))
        .id();
    let npc_ent = world
        .spawn(EmoteNpcListener {
            npc_id: StableSimId(50),
            reaction_radius: -5.0,
            position: [1.0, 0.0, 0.0],
            watched_tags: BTreeSet::new(),
            last_reaction: None,
        })
        .id();

    let mut sched = Schedule::default();
    sched.add_systems(step_emotes_system);
    for tick in 1_u64..=300 {
        world.resource_mut::<SimClock>().advance();
        let mut st = *world.get::<EmoteState>(actor_ent).unwrap();
        let mut q = world.resource::<EmoteEventQueue>().clone();
        trigger_emote(p1, EmoteId(1), None, &mut st, &cat, &mut q, tick).unwrap();
        *world.get_mut::<EmoteState>(actor_ent).unwrap() = st;
        *world.resource_mut::<EmoteEventQueue>() = q;
        sched.run(&mut world);
        assert!(
            world.resource::<EmoteEventQueue>().broadcasts.len() <= MAX_EMOTE_EVENTS_PER_TICK
                && world.resource::<EmoteEventQueue>().broadcasts.len() <= 2,
            "EmoteEventQueue must purge stale prior-tick events"
        );
    }
    assert!(
        world
            .get::<EmoteNpcListener>(npc_ent)
            .unwrap()
            .last_reaction
            .is_none(),
        "negative reaction_radius must never trigger NPC reaction"
    );

    // WaveDirector: compute_wave_budget(u32::MAX), NaN growth, and u32::MAX wave saturation.
    let mut wd = WaveDirector::new(
        WaveScheduleDef {
            base_budget: 10,
            budget_per_wave_linear: 5,
            budget_growth_factor: 1.2,
            player_budget_scale: 0.5,
            boss_wave_interval: 5,
            boss_budget_multiplier: 1.5,
            ..WaveScheduleDef::default()
        },
        vec![WaveEnemyArchetype {
            archetype_id: 1,
            cost_points: 5,
            min_wave: 1,
            is_boss: false,
        }],
        2,
        100,
        7,
    );
    assert_eq!(wd.compute_wave_budget(u32::MAX), u32::MAX);
    wd.schedule.budget_growth_factor = f64::NAN;
    assert!(wd.compute_wave_budget(5) >= 1);
    wd.schedule.budget_growth_factor = -2.0;
    assert!(wd.compute_wave_budget(5) >= 1);
    wd.schedule.base_budget = 0;
    wd.schedule.budget_growth_factor = 1.2;
    assert!(wd.compute_wave_budget(u32::MAX) >= 1);

    // Saturate wave rollover at u32::MAX cleanly via serde state fixture.
    let mut wd_json: serde_json::Value = serde_json::to_value(&wd).unwrap();
    wd_json["current_wave"] = serde_json::json!(u32::MAX);
    wd_json["phase"] = serde_json::json!({ "Intermission": { "remaining_ticks": 1 } });
    let mut wd_max: WaveDirector = serde_json::from_value(wd_json).unwrap();
    let _ = wd_max.tick();
    assert_eq!(wd_max.current_wave(), u32::MAX);
}

#[test]
fn adversarial_g12_advanced_digest_covers_all_required_resources_and_components() {
    let mut sim = SimWorld::with_advanced_systems(SimConfig::default());
    let actor = sim.spawn_sim_entity(EmoteState::default());

    let d0 = sim.advanced_digest();

    sim.world_mut()
        .resource_mut::<ConsoleCommandRegistry>()
        .register(CommandDef {
            name: "ping".to_owned(),
            help: "Ping".to_owned(),
            min_privilege: CommandPrivilege::Player,
            args: vec![],
            cheats_flagged: false,
        })
        .unwrap();
    let d1 = sim.advanced_digest();
    assert_ne!(d0, d1, "ConsoleCommandRegistry must affect advanced_digest");

    sim.world_mut()
        .resource_mut::<EmoteCatalog>()
        .register(EmoteDef {
            id: EmoteId(1),
            name: "bow".to_owned(),
            duration_ticks: 10,
            looping: false,
            cancel_on_move: true,
            social_tag: TagId(1),
        });
    let d2 = sim.advanced_digest();
    assert_ne!(d1, d2, "EmoteCatalog must affect advanced_digest");

    let actor_ent = sim.entity_of(actor).unwrap();
    sim.world_mut()
        .get_mut::<EmoteState>(actor_ent)
        .unwrap()
        .active_emote = Some(EmoteId(1));
    let d3 = sim.advanced_digest();
    assert_ne!(d2, d3, "EmoteState must affect advanced_digest");

    sim.world_mut()
        .resource_mut::<ScoreTracker>()
        .record_kill(actor, 50);
    let d4 = sim.advanced_digest();
    assert_ne!(d3, d4, "ScoreTracker must affect advanced_digest");

    sim.world_mut()
        .resource_mut::<CodexJournal>()
        .unlock(CodexEntryId(3));
    let d5 = sim.advanced_digest();
    assert_ne!(d4, d5, "CodexJournal must affect advanced_digest");

    sim.world_mut()
        .resource_mut::<InspectionSession>()
        .zoom = 1.75;
    let d6 = sim.advanced_digest();
    assert_ne!(d5, d6, "InspectionSession must affect advanced_digest");

    sim.world_mut()
        .resource_mut::<LeaderActorState>()
        .state
        .downed = true;
    let d7 = sim.advanced_digest();
    assert_ne!(d6, d7, "LeaderActorState must affect advanced_digest");
}

// ============================================================================
// Combined 7-Module Throughput Gate (`std::hint::black_box`, >= 50k ticks/s)
// ============================================================================

fn run_combined_wave3_4_bench(ticks: u64) -> (f64, u64) {
    let mut rng = SimRng::new(0x5741_5645_3400);

    // 1. Security (LockpickMinigame)
    let mut lockpick = LockpickMinigame::from_difficulty(LockDifficulty::Adept, 20.0, 5);
    lockpick.set_pick_angle(20.0);

    // 2. WorldEnv (WorldCalendar + WeatherState)
    let mut cal = WorldCalendar::new(6 * 3600, TimeScale::new(12, 1));
    let profile = BiomeWeatherProfile::temperate(BiomeId(0));
    let mut weather = WeatherState::new(WeatherKind::Clear, BiomeId(0), 600);
    let mut env_events = Vec::with_capacity(8);

    // 3. Progression (AbilityCasterState + AbilityResourcePool)
    let mana = AbilityResourceId(0);
    let ab_id = AbilitySpecId(1);
    let mut ab_cat = AbilityCatalog::new();
    ab_cat.register(AbilitySpec {
        id: ab_id,
        name_key: "spark".to_owned(),
        delivery: AbilityDelivery::InstantSelf,
        windup_ticks: 1,
        active_ticks: 1,
        channel_ticks: 0,
        recovery_ticks: 1,
        cooldown_ticks: 8,
        required_tags: TagBitSet::new(),
        blocked_tags: TagBitSet::new(),
        costs: vec![AbilityCost::Resource {
            resource: mana,
            amount: 5.0,
        }],
        on_windup_cues: vec![],
        on_active_cues: vec![],
        on_channel_cues: vec![],
        on_recovery_cues: vec![],
        effects: vec![],
        channel_pulse_interval_ticks: None,
        channel_pulse_effects: vec![],
    });
    let mut caster = AbilityCasterState::new();
    caster.grant(ab_id, AbilityGrantSource::Base);
    let mut pool = AbilityResourcePool::new();
    pool.set_slot(mana, 100.0, 100.0, 15.0);
    let mut cues = SimEventQueue::new();
    let mut outcomes = SimEventQueue::new();

    // 4. WorldInteraction (KinematicSurfaceMover + RouteFollower)
    let mut mover = KinematicSurfaceMover::new(
        SurfaceMoverMode::PingPong,
        vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        4.0,
        4,
    );
    let route = WaypointRoute {
        id: RouteId(0),
        mode: RouteLoopMode::PingPong,
        default_speed_mps: 6.0,
        nodes: vec![
            WaypointNode {
                pos: [0.0, 0.0, 0.0],
                dwell_ticks: 0,
                speed_override: None,
                action_tag: None,
            },
            WaypointNode {
                pos: [8.0, 0.0, 0.0],
                dwell_ticks: 0,
                speed_override: None,
                action_tag: None,
            },
        ],
    };
    let mut follower = RouteFollower::new(RouteId(0), [0.0, 0.0, 0.0]);

    // 5. NpcSociety (ReputationLedger + CompanionController)
    let mut rep = ReputationLedger::new();
    rep.adjust_reputation(StableSimId(1), FactionId(1), 200, 0);
    let leader = LeaderState::default();
    let mut comp = CompanionController::new(
        StableSimId(2),
        StableSimId(1),
        [-2.0, 0.0, -2.0],
        SquadFormation::Wedge,
        0,
        1,
    );

    // 6. ExplorationMedia (MusicDirectorState + VnSceneState)
    let mut music = MusicDirectorState::default();
    let music_in = MusicDirectorInput {
        region_mood: MusicMood::Explore,
        max_alert_tier: AlertnessTier::Unaware,
        wave_active: false,
        boss_active: false,
        in_dialogue: false,
        day_phase: DayPhase::Day,
    };
    let mut vn = VnSceneState::new();
    vn.present_node(
        DialogueId(1),
        DialogueNodeId(1),
        SpeakerId(1),
        "Steady horizon.",
        None,
    );

    // 7. MultiplayerOps (Emote + WaveDirector)
    let mut emote_cat = EmoteCatalog::new();
    emote_cat.register(EmoteDef {
        id: EmoteId(1),
        name: "idle_wave".to_owned(),
        duration_ticks: 30,
        looping: true,
        cancel_on_move: false,
        social_tag: TagId(1),
    });
    let mut emote_state = EmoteState {
        active_emote: Some(EmoteId(1)),
        elapsed_ticks: 0,
        target_entity: None,
    };
    let mut waves = WaveDirector::new(
        WaveScheduleDef {
            spawn_interval_ticks: 30,
            intermission_ticks: 60,
            ..WaveScheduleDef::default()
        },
        vec![WaveEnemyArchetype {
            archetype_id: 1,
            cost_points: 5,
            min_wave: 1,
            is_boss: false,
        }],
        1,
        100,
        0xCAFE,
    );
    let _ = waves.start();

    let dt_f32 = 1.0 / (DEFAULT_SIM_HZ as f32);
    let dt_f64 = 1.0 / f64::from(DEFAULT_SIM_HZ);

    let start = Instant::now();
    for tick in 1_u64..=ticks {
        env_events.clear();
        if lockpick.status == LockpickStatus::Unlocked {
            lockpick = LockpickMinigame::from_difficulty(LockDifficulty::Adept, 20.0, 5);
            lockpick.set_pick_angle(20.0);
        }
        let _ = lockpick.step(dt_f32, 0.5);

        cal.step_tick(DEFAULT_SIM_HZ, &mut env_events);
        weather.step_tick(&profile, cal.season, &mut rng, &mut env_events);

        {
            let mut targets = AbilityEffectTargets {
                entity_id: StableSimId(1),
                meters: None,
                survival_schema: None,
                resources: Some(&mut pool),
                stats: None,
                asc: None,
                outcomes: &mut outcomes,
            };
            if tick % 16 == 0 {
                let _ = try_cast_ability(&ab_cat, &mut caster, ab_id, None, &mut targets, &mut cues);
            }
            let _ = step_entity_abilities(&ab_cat, DEFAULT_SIM_HZ, &mut caster, &mut targets, &mut cues);
        }
        if !cues.is_empty() {
            cues.clear();
        }
        if !outcomes.is_empty() {
            outcomes.clear();
        }

        mover.step_one_tick(dt_f64);
        let _ = step_route_follower(StableSimId(1), &mut follower, &route, dt_f64);
        let _ = rep.step_decay(1, tick);
        let _ = comp.step_tick(dt_f32, tick, &leader);
        let _ = music.step_tick(music_in);
        let _ = vn.step_tick();
        let _ = step_single_emote(StableSimId(1), &mut emote_state, false, &emote_cat, tick);
        let _ = waves.tick();

        black_box((
            lockpick.cylinder_progress,
            cal.second_of_day,
            weather.modifiers.ambient_temp_c,
            mover.current_pos[0],
            follower.pos[0],
            comp.position()[0],
            music.smoothed_intensity,
            emote_state.elapsed_ticks,
            waves.alive_enemies(),
        ));
    }
    let elapsed = start.elapsed().as_secs_f64();

    let mut h = SimHasher::new();
    h.write_f32(lockpick.cylinder_progress);
    h.write_u64(cal.total_game_seconds);
    h.write_f32(weather.modifiers.ambient_temp_c);
    h.write_f64(pool.get(mana).unwrap_or(0.0));
    h.write_f32(mover.current_pos[0]);
    h.write_f32(follower.pos[0]);
    h.write_u64(rep.digest());
    h.write_u64(comp.digest());
    h.write_u64(music.state_digest());
    h.write_u64(vn.state_digest());
    h.write_u64(waves.digest());
    (elapsed, h.finish())
}

#[test]
fn wave3_4_combined_throughput_bench_black_box() {
    const TICKS: u64 = 10_000;
    let (elapsed_a, digest_a) = run_combined_wave3_4_bench(TICKS);
    let (_elapsed_b, digest_b) = run_combined_wave3_4_bench(TICKS);

    assert_eq!(
        digest_a, digest_b,
        "Wave 3/4 combined throughput bench must be bit-deterministic"
    );
    assert_ne!(digest_a, 0);

    let ticks_per_sec = (TICKS as f64) / elapsed_a.max(1e-9);
    let ns_per_tick = (elapsed_a * 1e9) / (TICKS as f64);
    println!(
        "Wave 3/4 Combined (Sheets 13-19) | {TICKS} ticks | {ticks_per_sec:.0} ticks/s | {ns_per_tick:.1} ns/tick | digest={digest_a:#018x}"
    );
    #[cfg(not(debug_assertions))]
    assert!(
        ticks_per_sec >= 50_000.0,
        "expected >= 50_000 ticks/s, measured {ticks_per_sec:.0} ticks/s ({ns_per_tick:.1} ns/tick)"
    );
}
