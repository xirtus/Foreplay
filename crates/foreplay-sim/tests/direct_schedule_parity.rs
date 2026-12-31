// SPDX-License-Identifier: MPL-2.0
//! Bit-exact parity & throughput benchmark suite comparing zero-overhead `CachedSystemRunner`
//! direct execution against reference `bevy_ecs::Schedule` execution across all 4 production
//! ECS worlds in `foreplay-sim`:
//! 1. [`FluidEcsWorld`]
//! 2. [`EngineEcsWorld`]
//! 3. [`SimWorld`] (core 15 systems & full 33 advanced systems + idempotent enable guard)
//! 4. [`HyperDemoWorld`]

use std::f32::consts::TAU;
use std::hint::black_box;
use std::time::Instant;

use bevy_ecs::prelude::{Entity, IntoScheduleConfigs, Schedule, World};
use bevy_math::Vec3;
use foreplay_abilities::ModifierOp;
use foreplay_core::ForeplayTransform3D;
use foreplay_core::anim_tree::{AnimationNodeAnimation, AnimationTreeNode, Bone3D, Skeleton3D};
use foreplay_core::animation::{AnimationClip, AnimationTrack, InterpolationMode, Keyframe, LoopMode};
use foreplay_core::causal_field::{
    ActiveTier, FieldCellCoord, PhysTalkCommand, ResponseCardId, WorldFieldCell32,
};
use foreplay_core::nav_crowd::{CrowdAgent, NavigationObstacle3D};
use foreplay_core::skeleton_modifiers::{
    AnimGraphNode, LookAtModifier3D, SpringBoneJointConfig, SpringBoneSimulator3D,
    SpringChainConfig,
};
use foreplay_core::tween_theme::{EaseType, TransitionType, Tween, TweenValue};
use foreplay_ir::curves_noise::Curve3D;
use foreplay_physics::fluid_buoyancy::{FlatFluidSurface, FluidDomainKind, SineWaveFluidSurface};
use foreplay_rpg::GridCoord;
use foreplay_rpg::inventory::EquipSlot;
use foreplay_sim::hyper_demo::{
    DemoInput, HeroKind, HyperDemoConfig, HyperDemoWorld, MeleeStrikeKind,
};
use foreplay_sim::{
    ActiveStateEffects, BuildCmd, BuildMaterial, BuildPieceKind, BuoyancyBodyComponent,
    CardinalDir, CausalFluidCouplingMode, CraftCmd, CraftingQueue, DirtyInventory, EffectiveStats,
    EngineEcsWorld, FluidEcsClock, FluidEcsPhase, FluidEcsWorld, FluidSurfaceResource,
    InventoryCmd, MeterDef, ModifierCmd, PerishableDef, RecipeCatalog, RecipeIngredient, SimConfig,
    SimCrowdResource, SimCurveFollower, SimEventQueue, SimHasher, SimInventory, SimItemCatalog,
    SimItemDef, SimNavCrowdAgent, SimRecipe, SimSkeletonModifiers, SimTween, SimWorld, SnapSlot,
    StableSimId, StatModifier, StatModifierStack, StateEffectDef, StringInterner, SurvivalMeters,
    SurvivalSchema, SwimmingActorComponent, SwimmingMode, VitalsCmd, advance_fluid_ecs_clock,
    multiplayer_ops, npc_society, register_engine_ecs_systems, security, social_economy,
    step_fluid_buoyancy_system, step_fluid_swimming_system, world_env, world_interaction,
};

// ============================================================================
// Shared Builders & Digest Helpers
// ============================================================================

fn sample_sine_surface() -> SineWaveFluidSurface {
    SineWaveFluidSurface {
        mean_height: 0.0,
        amplitude: 0.25,
        wavelength: 14.0,
        angular_freq: 1.5,
        flow_velocity: Vec3::new(0.6, 0.0, 0.1),
    }
}

fn hash_vec3(h: &mut SimHasher, v: Vec3) {
    h.write_f32(v.x);
    h.write_f32(v.y);
    h.write_f32(v.z);
}

fn hash_buoyancy_body(h: &mut SimHasher, body: &BuoyancyBodyComponent) {
    hash_vec3(h, body.state.position);
    for c in body.state.rotation.to_array() {
        h.write_f32(c);
    }
    hash_vec3(h, body.state.linear_velocity);
    hash_vec3(h, body.state.angular_velocity);
    hash_vec3(h, body.last_outcome.buoyancy_force);
    hash_vec3(h, body.last_outcome.drag_force);
    hash_vec3(h, body.last_outcome.total_force);
    hash_vec3(h, body.last_outcome.total_torque);
    h.write_f32(body.last_outcome.total_submerged_volume);
    h.write_f32(body.last_outcome.submerged_fraction);
    h.write_u64(body.last_outcome.submerged_pontoons as u64);
}

fn hash_swimmer(h: &mut SimHasher, sw: &SwimmingActorComponent) {
    h.write_u8(match sw.state.mode {
        SwimmingMode::Dry => 0,
        SwimmingMode::Wading => 1,
        SwimmingMode::Swimming => 2,
        SwimmingMode::Diving => 3,
    });
    hash_vec3(h, sw.state.position);
    hash_vec3(h, sw.state.velocity);
    h.write_f32(sw.state.yaw_rad);
    h.write_f32(sw.state.ground_height);
    h.write_f32(sw.state.last_water_depth);
    h.write_f32(sw.state.last_submersion);
    h.write_bool(sw.last_outcome.mode_changed);
    h.write_f32(sw.last_outcome.water_depth);
    h.write_f32(sw.last_outcome.submersion);
    h.write_f32(sw.last_outcome.underwater_buoyancy_factor);
    h.write_f32(sw.last_outcome.surface_height);
}

fn fluid_world_digest(
    clock: FluidEcsClock,
    bodies: [&BuoyancyBodyComponent; 3],
    swimmer: &SwimmingActorComponent,
) -> u64 {
    let mut h = SimHasher::new();
    h.write_u64(clock.tick);
    h.write_u32(clock.hz);
    h.write_f32(clock.elapsed_secs);
    for b in bodies {
        hash_buoyancy_body(&mut h, b);
    }
    hash_swimmer(&mut h, swimmer);
    h.finish()
}

fn build_fluid_reference_world(
    hz: u32,
) -> (World, Schedule, [Entity; 3], Entity) {
    let mut world = World::new();
    world.insert_resource(FluidEcsClock::new(hz));
    world.insert_resource(FluidSurfaceResource {
        sampler: Box::new(sample_sine_surface()),
    });
    world.insert_resource(CausalFluidCouplingMode::SurfaceSamplerOnly);

    let boat = world
        .spawn(BuoyancyBodyComponent::boat_5_pontoon(Vec3::new(0.0, -0.35, 0.0)))
        .id();
    let crate_e = world
        .spawn(BuoyancyBodyComponent::crate_body(Vec3::new(4.0, -0.40, 0.0)))
        .id();
    let rag = world
        .spawn(BuoyancyBodyComponent::ragdoll_8_bone(Vec3::new(-4.0, -0.20, 0.0)))
        .id();
    let mut swimmer_comp = SwimmingActorComponent::new(Vec3::new(2.0, -0.25, 2.0), -2.5);
    swimmer_comp.input.move_dir = Vec3::new(1.0, 0.0, 0.25);
    let swimmer = world.spawn(swimmer_comp).id();

    let mut schedule = Schedule::default();
    schedule.configure_sets(
        (
            FluidEcsPhase::Clock,
            FluidEcsPhase::Buoyancy,
            FluidEcsPhase::Swimming,
        )
            .chain(),
    );
    schedule.add_systems(advance_fluid_ecs_clock.in_set(FluidEcsPhase::Clock));
    schedule.add_systems(step_fluid_buoyancy_system.in_set(FluidEcsPhase::Buoyancy));
    schedule.add_systems(step_fluid_swimming_system.in_set(FluidEcsPhase::Swimming));

    (world, schedule, [boat, crate_e, rag], swimmer)
}

fn build_fluid_direct_world(hz: u32) -> (FluidEcsWorld, [Entity; 3], Entity) {
    let mut direct = FluidEcsWorld::new(hz, Box::new(sample_sine_surface()));
    let boat = direct.spawn_buoyant_body(BuoyancyBodyComponent::boat_5_pontoon(Vec3::new(
        0.0, -0.35, 0.0,
    )));
    let crate_e =
        direct.spawn_buoyant_body(BuoyancyBodyComponent::crate_body(Vec3::new(4.0, -0.40, 0.0)));
    let rag = direct.spawn_buoyant_body(BuoyancyBodyComponent::ragdoll_8_bone(Vec3::new(
        -4.0, -0.20, 0.0,
    )));
    let swimmer = direct.spawn_swimmer(SwimmingActorComponent::new(
        Vec3::new(2.0, -0.25, 2.0),
        -2.5,
    ));
    if let Some(s) = direct.swimmer_mut(swimmer) {
        s.input.move_dir = Vec3::new(1.0, 0.0, 0.25);
    }
    (direct, [boat, crate_e, rag], swimmer)
}

fn sample_curve() -> Curve3D {
    let mut c = Curve3D::new();
    c.bake_interval = 0.25;
    c.add_point([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -4.0], 0.0);
    c.add_point([6.0, 1.0, -8.0], [-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], 0.2);
    c.add_point([12.0, 0.0, 0.0], [0.0, 0.0, -4.0], [0.0, 0.0, 0.0], 0.0);
    c
}

fn sample_skeleton_mods() -> SimSkeletonModifiers {
    let mut skel = Skeleton3D::new();
    skel.add_bone(
        Bone3D::new("RootBone", None)
            .with_rest(bevy_math::Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0))),
    );
    skel.add_bone(
        Bone3D::new("Head", Some(0))
            .with_rest(bevy_math::Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0))),
    );
    skel.add_bone(
        Bone3D::new("HairTip", Some(1))
            .with_rest(bevy_math::Mat4::from_translation(Vec3::new(0.0, -0.3, 0.0))),
    );

    let mut clip = AnimationClip::new("Walk", 1.0).with_loop(LoopMode::Linear);
    clip.add_track(AnimationTrack::Position3DTrack {
        node_path: "Root".to_owned(),
        keyframes: vec![
            Keyframe::new(0.0, [0.0, 0.0, 0.0]),
            Keyframe::new(1.0, [0.0, 0.0, 2.4]),
        ],
        interpolation: InterpolationMode::Linear,
    });

    let mut mods = SimSkeletonModifiers::new(skel);
    mods.clips.insert("Walk".to_owned(), clip);
    mods.anim_graph = Some(AnimGraphNode::Base(AnimationTreeNode::Animation(
        AnimationNodeAnimation::new("Walk"),
    )));

    let mut look = LookAtModifier3D::new("Head");
    look.target_position = Vec3::new(2.0, 1.5, 2.0);
    mods.stack.push(look);

    let mut spring = SpringBoneSimulator3D::new();
    spring.substeps = 2;
    spring.add_chain(SpringChainConfig::new(
        vec![1, 2],
        SpringBoneJointConfig::default(),
    ));
    mods.stack.push(spring);
    mods
}

fn sample_tween() -> SimTween {
    let mut tw = Tween::new();
    tw.set_loops(0);
    tw.tween_property(0, "alpha", TweenValue::F64(1.0), 1.0)
        .with_trans(TransitionType::Quad)
        .with_ease(EaseType::Out);
    tw.parallel()
        .tween_property(0, "translation", TweenValue::Vec3([4.0, 2.0, 0.0]), 1.0)
        .with_from(TweenValue::Vec3([0.0, 0.0, 0.0]));
    SimTween::new(tw).with_value("alpha", TweenValue::F64(0.0))
}

fn populate_engine_ecs_world(ecs: &mut EngineEcsWorld) -> (Entity, Entity, Entity, Vec<Entity>) {
    ecs.world_mut()
        .resource_mut::<SimCrowdResource>()
        .manager
        .add_obstacle(NavigationObstacle3D::cylinder(100, Vec3::ZERO, 0.6, 2.0));

    let mut timber = WorldFieldCell32::with_card(ResponseCardId::DryTimber, 24.0);
    timber.set_active_tier(ActiveTier::Hz30);
    ecs.world_field_mut()
        .set_cell(FieldCellCoord { x: 0, y: 0, z: 0 }, timber);

    let (_, tween_e) = ecs.spawn_sim_entity((sample_tween(), ForeplayTransform3D::default()));
    let (_, curve_e) = ecs.spawn_sim_entity((
        SimCurveFollower::new(sample_curve(), 3.0),
        ForeplayTransform3D::default(),
    ));
    let (_, skel_e) = ecs.spawn_sim_entity((sample_skeleton_mods(), ForeplayTransform3D::default()));
    let mut crowd_entities = Vec::with_capacity(4);
    for i in 0..4u64 {
        let angle = (i as f32 / 4.0) * TAU;
        let pos = Vec3::new(5.0 * angle.cos(), 0.0, 5.0 * angle.sin());
        let ag = CrowdAgent::new(i + 1, pos, 0.35, 3.0);
        let (_, e) = ecs.spawn_sim_entity((
            SimNavCrowdAgent::new(ag).with_goal(-pos),
            ForeplayTransform3D::from_translation(pos),
        ));
        crowd_entities.push(e);
    }
    (tween_e, curve_e, skel_e, crowd_entities)
}

struct CoreScenarioIds {
    wood: foreplay_sim::ItemId,
    plank: foreplay_sim::ItemId,
    berry: foreplay_sim::ItemId,
    rot: foreplay_sim::ItemId,
    plank_recipe: foreplay_sim::RecipeId,
    bp_floor: foreplay_sim::BlueprintId,
    bp_wall: foreplay_sim::BlueprintId,
    thirst: foreplay_sim::MeterId,
    poison: foreplay_sim::EffectId,
    speed: foreplay_sim::StatId,
    player: StableSimId,
    chest: StableSimId,
    station: StableSimId,
}

fn populate_sim_core_scenario(sim: &mut SimWorld) -> CoreScenarioIds {
    let (
        wood,
        plank,
        berry,
        rot,
        bench_station,
        plank_recipe,
        bp_floor,
        bp_wall,
        health,
        hunger,
        thirst,
        poison,
        speed,
    ) = {
        let mut interner = sim.world_mut().resource_mut::<StringInterner>();
        (
            interner.intern_item("wood_log"),
            interner.intern_item("wood_plank"),
            interner.intern_item("wild_berry"),
            interner.intern_item("spoiled_berry"),
            interner.intern_station("sawmill"),
            interner.intern_recipe("saw_planks"),
            interner.intern_blueprint("wood_foundation"),
            interner.intern_blueprint("wood_wall"),
            interner.intern_meter("health"),
            interner.intern_meter("hunger"),
            interner.intern_meter("thirst"),
            interner.intern_effect("dirty_water_sickness"),
            interner.intern_stat("move_speed"),
        )
    };

    {
        let mut items = sim.world_mut().resource_mut::<SimItemCatalog>();
        items.register(SimItemDef {
            id: wood,
            max_stack: 200,
            weight: 1.0,
            equip_slot: None,
        });
        items.register(SimItemDef {
            id: plank,
            max_stack: 200,
            weight: 0.5,
            equip_slot: None,
        });
        items.register(SimItemDef {
            id: berry,
            max_stack: 50,
            weight: 0.1,
            equip_slot: None,
        });
        items.register(SimItemDef {
            id: rot,
            max_stack: 50,
            weight: 0.1,
            equip_slot: None,
        });
        // Short decay limit so `step_perishables` triggers `Commands::insert(DirtyInventory)` within 500 ticks.
        items.register_perishable(berry, PerishableDef::new(150, Some(rot)));
    }

    {
        let mut recipes = sim.world_mut().resource_mut::<RecipeCatalog>();
        recipes.register(SimRecipe {
            id: plank_recipe,
            station: Some(bench_station),
            inputs: vec![RecipeIngredient {
                item: wood,
                quantity: 2,
            }],
            outputs: vec![RecipeIngredient {
                item: plank,
                quantity: 4,
            }],
            duration_ticks: 30,
        });
    }

    {
        let mut schema = sim.world_mut().resource_mut::<SurvivalSchema>();
        schema.register_meter(MeterDef {
            id: health,
            min: 0.0,
            max: 100.0,
            initial: 95.0,
            rate_per_sec: 0.05,
            low_threshold: Some(20.0),
            high_threshold: None,
        });
        schema.register_meter(MeterDef {
            id: hunger,
            min: 0.0,
            max: 100.0,
            initial: 80.0,
            rate_per_sec: -0.5,
            low_threshold: Some(20.0),
            high_threshold: None,
        });
        schema.register_meter(MeterDef {
            id: thirst,
            min: 0.0,
            max: 100.0,
            initial: 70.0,
            rate_per_sec: -1.0,
            low_threshold: Some(20.0),
            high_threshold: None,
        });
        schema.register_effect(StateEffectDef {
            id: poison,
            duration_secs: 2.0,
            pulse_interval_secs: Some(0.5),
            pulse_meter: Some(hunger),
            pulse_delta: -2.0,
            cancels: vec![],
            successor: None,
        });
    }

    let schema_clone = sim.world().resource::<SurvivalSchema>().clone();
    let mut base_stats = StatModifierStack::new();
    base_stats.set_base(speed, 5.0);

    let player = sim.spawn_sim_entity((
        SimInventory::new(32, 1_000.0),
        SurvivalMeters::from_schema(&schema_clone),
        ActiveStateEffects::default(),
        base_stats,
        EffectiveStats::default(),
        ForeplayTransform3D::default(),
    ));
    let chest = sim.spawn_sim_entity(SimInventory::new(24, 2_000.0));
    let station = sim.spawn_sim_entity(CraftingQueue::bench(bench_station));

    // Also exercise Bookkeeping engine + fluid + causal systems in SimWorld.
    sim.spawn_sim_entity((sample_tween(), ForeplayTransform3D::default()));
    sim.spawn_sim_entity((
        SimCurveFollower::new(sample_curve(), 2.5),
        ForeplayTransform3D::default(),
    ));
    let ag = CrowdAgent::new(1, Vec3::new(-3.0, 0.0, 0.0), 0.35, 3.0);
    sim.spawn_sim_entity((
        SimNavCrowdAgent::new(ag).with_goal(Vec3::new(3.0, 0.0, 0.0)),
        ForeplayTransform3D::from_translation(Vec3::new(-3.0, 0.0, 0.0)),
    ));
    sim.spawn_sim_entity(BuoyancyBodyComponent::crate_body(Vec3::new(0.0, -0.3, 0.0)));
    sim.spawn_sim_entity(SwimmingActorComponent::new(
        Vec3::new(1.0, -0.2, 1.0),
        -2.2,
    ));

    let mut dry_needles = WorldFieldCell32::with_card(ResponseCardId::DryPineNeedles, 20.0);
    dry_needles.set_active_tier(ActiveTier::Hz30);
    sim.world_field_mut()
        .set_cell(FieldCellCoord { x: 0, y: 0, z: 0 }, dry_needles);

    CoreScenarioIds {
        wood,
        plank,
        berry,
        rot,
        plank_recipe,
        bp_floor,
        bp_wall,
        thirst,
        poison,
        speed,
        player,
        chest,
        station,
    }
}

fn push_core_tick_commands(sim: &mut SimWorld, ids: &CoreScenarioIds, tick: u64) {
    match tick {
        0 => {
            sim.push_inventory_cmd(InventoryCmd::Add {
                entity: ids.player,
                item: ids.wood,
                quantity: 40,
            });
            sim.push_inventory_cmd(InventoryCmd::Add {
                entity: ids.player,
                item: ids.berry,
                quantity: 3,
            });
            sim.push_modifier_cmd(ModifierCmd::AddModifier {
                entity: ids.player,
                modifier: StatModifier {
                    source_id: 1,
                    stat: ids.speed,
                    op: ModifierOp::Multiply,
                    magnitude: 1.25,
                },
            });
            sim.push_build_cmd(BuildCmd::Place {
                actor: ids.player,
                blueprint: ids.bp_floor,
                kind: BuildPieceKind::Foundation,
                material: BuildMaterial::Wood,
                slot: SnapSlot::floor(0, 0, 0),
                facing: CardinalDir::North,
                is_grounded: true,
                world_pos: Vec3::ZERO,
            });
        }
        1 => {
            sim.push_craft_cmd(CraftCmd::Enqueue {
                station: ids.station,
                actor: ids.player,
                recipe: ids.plank_recipe,
                batches: 3,
            });
            sim.push_vitals_cmd(VitalsCmd::DrinkWater {
                entity: ids.player,
                meter: ids.thirst,
                hydration_gain: 15.0,
                dirty_chance: 0.5,
                dirty_effect: ids.poison,
            });
        }
        100 => {
            // Mutate StatModifierStack after 99 idle ticks to test `Changed<StatModifierStack>`.
            sim.push_modifier_cmd(ModifierCmd::SetBase {
                entity: ids.player,
                stat: ids.speed,
                base: 7.5,
            });
            sim.push_modifier_cmd(ModifierCmd::AddModifier {
                entity: ids.player,
                modifier: StatModifier {
                    source_id: 2,
                    stat: ids.speed,
                    op: ModifierOp::Add,
                    magnitude: 1.5,
                },
            });
        }
        250 => {
            sim.push_modifier_cmd(ModifierCmd::RemoveSource {
                entity: ids.player,
                source_id: 1,
            });
            sim.push_inventory_cmd(InventoryCmd::Transfer {
                from: ids.player,
                to: ids.chest,
                item: ids.plank,
                quantity: 4,
            });
            sim.push_craft_cmd(CraftCmd::Enqueue {
                station: ids.station,
                actor: ids.player,
                recipe: ids.plank_recipe,
                batches: 2,
            });
        }
        400 => {
            sim.push_build_cmd(BuildCmd::Place {
                actor: ids.player,
                blueprint: ids.bp_wall,
                kind: BuildPieceKind::Wall,
                material: BuildMaterial::Wood,
                slot: SnapSlot::wall(GridCoord::new(0, 0, 0), CardinalDir::North),
                facing: CardinalDir::North,
                is_grounded: false,
                world_pos: Vec3::new(0.0, 0.0, -2.0),
            });
            sim.push_inventory_cmd(InventoryCmd::SplitStack {
                entity: ids.player,
                slot_index: 0,
                split_qty: 2,
            });
        }
        _ => {}
    }
}

fn dirty_inventory_ids(sim: &SimWorld) -> Vec<StableSimId> {
    let mut out = Vec::new();
    for arch in sim.world().archetypes().iter() {
        for row in arch.entities() {
            let e = row.id();
            if sim.world().get::<DirtyInventory>(e).is_some()
                && let Some(&sid) = sim.world().get::<StableSimId>(e)
            {
                out.push(sid);
            }
        }
    }
    out.sort();
    out
}

fn populate_advanced_entities(
    sim: &mut SimWorld,
    ids: &CoreScenarioIds,
) -> (StableSimId, StableSimId, StableSimId) {
    let sec_actor = sim.spawn_sim_entity((
        security::ActorCredentials {
            principal: security::PrincipalId(1),
            party: None,
            guild: None,
            guild_rank: 0,
            faction: None,
            is_admin: false,
            held_keys: vec![],
        },
        world_env::RegionMembership::default(),
    ));

    // Corpse expiring at tick 180 exercises `step_corpses_system`'s `Commands::despawn` + `Local<u64>`.
    let corpse = sim.spawn_sim_entity(world_interaction::CorpseState {
        victim_id: sec_actor,
        killer_id: Some(ids.player),
        owner_faction: None,
        created_tick: 0,
        despawn_at_tick: 180,
        ragdoll_settled: true,
        looted_empty: false,
        loot_lock_ticks: 60,
    });

    // Harvestable tree chopped on tick 20 exercises `step_choppable_trees_system`'s `Local<u64>`.
    let tree = sim.spawn_sim_entity(world_interaction::HarvestableTree::new(
        77, 100.0, 1, ids.wood, 4, 240,
    ));

    // Surface mover + attached rider.
    let mover = sim.spawn_sim_entity(world_interaction::KinematicSurfaceMover::new(
        world_interaction::SurfaceMoverMode::PingPong,
        vec![[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]],
        2.0,
        15,
    ));
    sim.spawn_sim_entity(world_interaction::SurfaceRider {
        surface_entity: Some(mover),
        carried_pos: [0.0, 0.0, 0.0],
        carried_yaw: 0.0,
    });

    // 8 Hz enhanced perception observer + chat participant.
    sim.spawn_sim_entity(npc_society::EnhancedPerceptionAgent::new(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        social_economy::FactionId(1),
        1,
    ));
    sim.spawn_sim_entity(multiplayer_ops::ChatParticipantState {
        stable_id: ids.player,
        position: [0.0, 0.0, 0.0],
        party_id: None,
        guild_id: None,
    });

    (sec_actor, corpse, tree)
}

fn push_advanced_tick_commands(
    sim: &mut SimWorld,
    sec_actor: StableSimId,
    player: StableSimId,
    tree: StableSimId,
    tick: u64,
) {
    match tick {
        5 => {
            sim.world_mut()
                .resource_mut::<SimEventQueue<world_env::WorldEnvCmd>>()
                .push(world_env::WorldEnvCmd::SetWeather {
                    target: world_env::WeatherKind::Storm,
                    transition_ticks: 0,
                });
            sim.world_mut()
                .resource_mut::<SimEventQueue<security::SecurityCmd>>()
                .push(security::SecurityCmd::Authorize {
                    actor: sec_actor,
                    target: sec_actor,
                    action: security::PermissionAction::VIEW,
                });
        }
        20 => {
            sim.world_mut()
                .resource_mut::<SimEventQueue<world_interaction::ChopAttempt>>()
                .push(world_interaction::ChopAttempt {
                    actor_id: player,
                    tree_entity: tree,
                    tool_tier: 2,
                    damage: 120.0,
                    hit_dir: [1.0, 0.0, 0.0],
                });
        }
        _ => {}
    }
}

fn scripted_hyper_demo_input(tick: u64) -> DemoInput {
    match tick {
        0 => DemoInput {
            gather_nearest: true,
            set_weapon_drawn: Some(true),
            ..DemoInput::default()
        },
        1..=35 => DemoInput {
            move_xz: [1.0, 0.4],
            sprint: tick % 5 == 0,
            ..DemoInput::default()
        },
        60 => DemoInput {
            bow_shot: true,
            aim_dir: Some([1.0, 0.0, 0.0]),
            ..DemoInput::default()
        },
        120 => DemoInput {
            melee_strike: Some(MeleeStrikeKind::Light),
            ..DemoInput::default()
        },
        155 => DemoInput {
            melee_strike: Some(MeleeStrikeKind::Heavy),
            ..DemoInput::default()
        },
        180..=210 => DemoInput {
            guard_held: true,
            ..DemoInput::default()
        },
        240 => DemoInput {
            dodge_roll: true,
            move_xz: [0.0, 1.0],
            ..DemoInput::default()
        },
        300 => DemoInput {
            bow_shot: true,
            aim_dir: Some([1.0, 0.0, 0.0]),
            ..DemoInput::default()
        },
        360 => DemoInput {
            use_healing_tonic: true,
            ..DemoInput::default()
        },
        420 => DemoInput {
            collect_loot: true,
            melee_strike: Some(MeleeStrikeKind::Light),
            ..DemoInput::default()
        },
        _ => DemoInput::default(),
    }
}

// ============================================================================
// 1. FluidEcsWorld Direct vs Schedule Parity
// ============================================================================

#[test]
fn fluid_ecs_world_direct_vs_schedule_bit_exact_parity() {
    let (mut direct, d_bodies, d_swimmer) = build_fluid_direct_world(120);
    let (mut ref_world, mut ref_schedule, r_bodies, r_swimmer) = build_fluid_reference_world(120);

    let checkpoints = [1u32, 10, 50, 200, 400, 600];
    for tick in 1..=600u32 {
        // Test swimming depth hysteresis transitions & live sampler swap mid-run.
        if tick == 150 {
            direct.swimmer_mut(d_swimmer).unwrap().state.ground_height = -1.35;
            ref_world
                .get_mut::<SwimmingActorComponent>(r_swimmer)
                .unwrap()
                .state
                .ground_height = -1.35;
        } else if tick == 250 {
            direct.set_sampler(Box::new(FlatFluidSurface {
                surface_height: 0.15,
                flow_velocity: Vec3::new(0.4, 0.0, -0.2),
                domain: FluidDomainKind::LocalFluxPool,
            }));
            ref_world
                .resource_mut::<FluidSurfaceResource>()
                .sampler = Box::new(FlatFluidSurface {
                surface_height: 0.15,
                flow_velocity: Vec3::new(0.4, 0.0, -0.2),
                domain: FluidDomainKind::LocalFluxPool,
            });
        } else if tick == 350 {
            direct.swimmer_mut(d_swimmer).unwrap().input.swim_up = -1.0;
            ref_world
                .get_mut::<SwimmingActorComponent>(r_swimmer)
                .unwrap()
                .input
                .swim_up = -1.0;
        }

        direct.tick();
        ref_schedule.run(&mut ref_world);

        if checkpoints.contains(&tick) {
            let d_clock = direct.clock();
            let r_clock = *ref_world.resource::<FluidEcsClock>();
            assert_eq!(d_clock, r_clock, "FluidEcsClock diverged at tick {tick}");

            let db = [
                direct.body(d_bodies[0]).unwrap(),
                direct.body(d_bodies[1]).unwrap(),
                direct.body(d_bodies[2]).unwrap(),
            ];
            let rb = [
                ref_world.get::<BuoyancyBodyComponent>(r_bodies[0]).unwrap(),
                ref_world.get::<BuoyancyBodyComponent>(r_bodies[1]).unwrap(),
                ref_world.get::<BuoyancyBodyComponent>(r_bodies[2]).unwrap(),
            ];
            let ds = direct.swimmer(d_swimmer).unwrap();
            let rs = ref_world.get::<SwimmingActorComponent>(r_swimmer).unwrap();

            assert_eq!(
                fluid_world_digest(d_clock, db, ds),
                fluid_world_digest(r_clock, rb, rs),
                "FluidEcsWorld digest diverged at tick {tick}"
            );
            assert_eq!(db, rb, "BuoyancyBodyComponent diverged at tick {tick}");
            assert_eq!(ds, rs, "SwimmingActorComponent diverged at tick {tick}");
        }
    }
}

// ============================================================================
// 2. EngineEcsWorld Direct vs Schedule Parity
// ============================================================================

#[test]
fn engine_ecs_world_direct_vs_schedule_bit_exact_parity() {
    let mut direct = EngineEcsWorld::new(120);
    let mut ref_ecs = EngineEcsWorld::new(120);
    let mut ref_schedule = Schedule::default();
    register_engine_ecs_systems(&mut ref_schedule);

    let (d_tw, d_cf, d_sk, d_crowd) = populate_engine_ecs_world(&mut direct);
    let (r_tw, r_cf, r_sk, r_crowd) = populate_engine_ecs_world(&mut ref_ecs);

    let checkpoints = [1u32, 15, 60, 120, 300, 600];
    for tick in 1..=600u32 {
        if tick == 10 {
            let cmd = PhysTalkCommand::IgniteStimulus {
                center: Vec3::new(0.5, 0.5, 0.5),
                radius_m: 1.5,
                temperature_c: 420.0,
                fuel_boost: 0.05,
            };
            direct.push_phys_talk_cmd(cmd);
            ref_ecs.push_phys_talk_cmd(cmd);
        }

        direct.tick();
        ref_schedule.run(ref_ecs.world_mut());

        if checkpoints.contains(&tick) {
            assert_eq!(
                direct.digest(),
                ref_ecs.digest(),
                "EngineEcsWorld digest diverged at tick {tick}"
            );
            assert_eq!(
                direct.world().get::<ForeplayTransform3D>(d_tw),
                ref_ecs.world().get::<ForeplayTransform3D>(r_tw),
                "tween transform diverged at tick {tick}"
            );
            assert_eq!(
                direct.world().get::<ForeplayTransform3D>(d_cf),
                ref_ecs.world().get::<ForeplayTransform3D>(r_cf),
                "curve transform diverged at tick {tick}"
            );
            assert_eq!(
                direct.world().get::<ForeplayTransform3D>(d_sk),
                ref_ecs.world().get::<ForeplayTransform3D>(r_sk),
                "skeleton transform diverged at tick {tick}"
            );
            for (de, re) in d_crowd.iter().zip(r_crowd.iter()) {
                assert_eq!(
                    direct.world().get::<SimNavCrowdAgent>(*de),
                    ref_ecs.world().get::<SimNavCrowdAgent>(*re),
                    "crowd agent diverged at tick {tick}"
                );
            }
        }
    }
}

// ============================================================================
// 3. SimWorld Core (15 Systems) Direct vs Schedule Parity
// ============================================================================

#[test]
fn sim_world_core_direct_vs_schedule_bit_exact_parity() {
    let cfg = SimConfig {
        hz: 120,
        rng_seed: 0x1234_5678_9abc_def0,
        ..SimConfig::default()
    };
    let mut direct = SimWorld::new(cfg.clone());
    let mut ref_sim = SimWorld::new(cfg);
    let mut ref_schedule = Schedule::default();
    SimWorld::register_core_schedule(&mut ref_schedule);

    let d_ids = populate_sim_core_scenario(&mut direct);
    let r_ids = populate_sim_core_scenario(&mut ref_sim);

    let checkpoints = [1u64, 2, 50, 100, 101, 200, 251, 401, 600];
    for tick in 0..600u64 {
        push_core_tick_commands(&mut direct, &d_ids, tick);
        push_core_tick_commands(&mut ref_sim, &r_ids, tick);

        direct.step_tick();
        ref_schedule.run(ref_sim.world_mut());

        let completed_tick = tick + 1;
        if completed_tick == 1 {
            // Confirm `Commands::entity(e).insert(DirtyInventory)` applied immediately on tick 1.
            assert!(
                !dirty_inventory_ids(&direct).is_empty(),
                "expected DirtyInventory marker after InventoryCmd::Add"
            );
        }
        if completed_tick == 50 {
            let pe = direct.entity_of(d_ids.player).unwrap();
            let eff = direct.world().get::<EffectiveStats>(pe).unwrap();
            assert!(
                (eff.get(d_ids.speed).unwrap_or(0.0) - 6.25).abs() < 1e-12,
                "initial StatModifierStack should yield 5.0 * 1.25 = 6.25: got {:?}",
                eff.get(d_ids.speed)
            );
        }
        if completed_tick == 101 {
            // Confirm `Changed<StatModifierStack>` updated `EffectiveStats` after 99 idle ticks:
            // (7.5 + 1.5) * 1.25 = 11.25.
            let pe = direct.entity_of(d_ids.player).unwrap();
            let eff = direct.world().get::<EffectiveStats>(pe).unwrap();
            assert!(
                (eff.get(d_ids.speed).unwrap_or(0.0) - 11.25).abs() < 1e-12,
                "Changed<StatModifierStack> must recompute EffectiveStats: got {:?}",
                eff.get(d_ids.speed)
            );
        }
        if completed_tick == 251 {
            // Confirm `RemoveSource(1)` updated `EffectiveStats` after 149 idle ticks:
            // 7.5 + 1.5 = 9.0.
            let pe = direct.entity_of(d_ids.player).unwrap();
            let eff = direct.world().get::<EffectiveStats>(pe).unwrap();
            assert!(
                (eff.get(d_ids.speed).unwrap_or(0.0) - 9.0).abs() < 1e-12,
                "RemoveSource(1) must recompute EffectiveStats to 9.0: got {:?}",
                eff.get(d_ids.speed)
            );
        }
        if checkpoints.contains(&completed_tick) {
            assert_eq!(
                direct.digest(),
                ref_sim.digest(),
                "SimWorld core digest diverged at tick {completed_tick}"
            );
            assert_eq!(
                direct.outcomes(),
                ref_sim.outcomes(),
                "SimWorld core outcomes diverged at tick {completed_tick}"
            );
            assert_eq!(
                dirty_inventory_ids(&direct),
                dirty_inventory_ids(&ref_sim),
                "DirtyInventory set diverged at tick {completed_tick}"
            );
            assert_eq!(
                direct.snapshot(),
                ref_sim.snapshot(),
                "SimWorld core snapshot diverged at tick {completed_tick}"
            );
        }
    }

    // Confirm perishable decay produced spoiled byproduct identically in both worlds.
    let d_pe = direct.entity_of(d_ids.player).unwrap();
    let r_pe = ref_sim.entity_of(r_ids.player).unwrap();
    let d_rot = direct
        .world()
        .get::<SimInventory>(d_pe)
        .unwrap()
        .count(d_ids.rot);
    let r_rot = ref_sim
        .world()
        .get::<SimInventory>(r_pe)
        .unwrap()
        .count(r_ids.rot);
    assert!(d_rot > 0, "expected perishable berry to decay into rot");
    assert_eq!(d_rot, r_rot);
}

// ============================================================================
// 4. SimWorld Advanced (33 Systems + Idempotent Enable) Direct vs Schedule Parity
// ============================================================================

#[test]
fn sim_world_advanced_direct_vs_schedule_bit_exact_parity() {
    let cfg = SimConfig {
        hz: 120,
        rng_seed: 0xfeed_face_cafe_babe,
        ..SimConfig::default()
    };
    let mut direct = SimWorld::with_advanced_systems(cfg.clone());
    // Calling `enable_advanced_systems` a second time must be safely idempotent.
    direct.enable_advanced_systems();

    let mut ref_sim = SimWorld::with_advanced_systems(cfg);
    let mut ref_schedule = Schedule::default();
    SimWorld::register_core_schedule(&mut ref_schedule);
    SimWorld::register_advanced_schedule(&mut ref_schedule);

    let d_core = populate_sim_core_scenario(&mut direct);
    let r_core = populate_sim_core_scenario(&mut ref_sim);
    let (d_sec, d_corpse, d_tree) = populate_advanced_entities(&mut direct, &d_core);
    let (r_sec, r_corpse, r_tree) = populate_advanced_entities(&mut ref_sim, &r_core);

    let checkpoints = [1u64, 15, 30, 120, 185, 300, 600];
    for tick in 0..600u64 {
        push_core_tick_commands(&mut direct, &d_core, tick);
        push_core_tick_commands(&mut ref_sim, &r_core, tick);
        push_advanced_tick_commands(&mut direct, d_sec, d_core.player, d_tree, tick);
        push_advanced_tick_commands(&mut ref_sim, r_sec, r_core.player, r_tree, tick);

        direct.step_tick();
        ref_schedule.run(ref_sim.world_mut());

        let completed_tick = tick + 1;
        if completed_tick == 185 {
            // Confirm `step_corpses_system` applied `Commands::despawn` cleanly in both worlds.
            assert!(
                direct.entity_of(d_corpse).is_none(),
                "corpse should have despawned by tick 185"
            );
            assert!(
                ref_sim.entity_of(r_corpse).is_none(),
                "reference corpse should have despawned by tick 185"
            );
        }
        if checkpoints.contains(&completed_tick) {
            assert_eq!(
                direct.digest(),
                ref_sim.digest(),
                "SimWorld advanced core digest diverged at tick {completed_tick}"
            );
            assert_eq!(
                direct.advanced_digest(),
                ref_sim.advanced_digest(),
                "SimWorld advanced_digest diverged at tick {completed_tick}"
            );
        }
    }
}

// ============================================================================
// 5. HyperDemoWorld (10 Systems + Ref<SimInventory>::is_changed) Parity
// ============================================================================

#[test]
fn hyper_demo_world_direct_vs_schedule_bit_exact_parity() {
    let cfg = HyperDemoConfig {
        hz: 120,
        rng_seed: 0x0ddc_0ffe_e123_4567,
        ..HyperDemoConfig::default()
    };
    let mut direct = HyperDemoWorld::new(cfg);
    let mut ref_demo = HyperDemoWorld::new(cfg);
    let mut ref_schedule = Schedule::default();
    HyperDemoWorld::register_schedule(&mut ref_schedule);

    // Step 5 CaveMenu ticks BEFORE `start_demo` so runners advance `last_run` prior to spawning hero.
    for _ in 0..5 {
        direct.step_input(DemoInput::default());
        *ref_demo.world_mut().resource_mut::<DemoInput>() = DemoInput::default();
        ref_schedule.run(ref_demo.world_mut());
    }
    assert_eq!(direct.digest(), ref_demo.digest());

    direct.start_demo(HeroKind::Quinn).expect("start direct");
    ref_demo.start_demo(HeroKind::Quinn).expect("start ref");

    // Position player right next to the first gather spot so tick 0 gathers immediately.
    let first_spot_pos = direct.gather_spots()[0].position;
    direct
        .set_player_position(first_spot_pos)
        .expect("set direct pos");
    ref_demo
        .set_player_position(first_spot_pos)
        .expect("set ref pos");

    let ids = direct.ids();
    let player_id = direct.session().player_id.expect("player id");

    let checkpoints = [1u64, 10, 50, 90, 150, 300, 600];
    for tick in 0..600u64 {
        // At tick 45, move player within combat range of the boss and equip `item_iron_blade`
        // strictly through `InventoryCmd` (WITHOUT calling `HyperDemoWorld::equip_item`),
        // proving `step_bookkeeping_system`'s `Ref<SimInventory>::is_changed()` fires identically!
        if tick == 45 {
            let boss_pos = direct.boss().expect("boss").position;
            let engage_pos = [boss_pos[0] - 2.2, boss_pos[1], boss_pos[2]];
            direct.set_player_position(engage_pos).unwrap();
            ref_demo.set_player_position(engage_pos).unwrap();

            for w in [direct.world_mut(), ref_demo.world_mut()] {
                let mut inv_q = w.resource_mut::<SimEventQueue<InventoryCmd>>();
                inv_q.push(InventoryCmd::Add {
                    entity: player_id,
                    item: ids.item_iron_blade,
                    quantity: 1,
                });
                inv_q.push(InventoryCmd::Equip {
                    entity: player_id,
                    slot: EquipSlot::MainHand,
                    item: ids.item_iron_blade,
                });
            }
        }

        // At tick 99, grant crafting ingredients so tick 100 personal crafting completes via `step_crafting`.
        if tick == 99 {
            for w in [direct.world_mut(), ref_demo.world_mut()] {
                let mut inv_q = w.resource_mut::<SimEventQueue<InventoryCmd>>();
                inv_q.push(InventoryCmd::Add {
                    entity: player_id,
                    item: ids.item_wood,
                    quantity: 2,
                });
                inv_q.push(InventoryCmd::Add {
                    entity: player_id,
                    item: ids.item_stone,
                    quantity: 2,
                });
            }
        }

        // At tick 100, enqueue personal crafting of arrows to exercise `step_crafting` `Commands`.
        if tick == 100 {
            direct
                .craft_personal(ids.recipe_arrows, 1)
                .expect("direct craft_personal");
            ref_demo
                .craft_personal(ids.recipe_arrows, 1)
                .expect("ref craft_personal");
        }

        let input = scripted_hyper_demo_input(tick);
        direct.step_input(input);
        *ref_demo.world_mut().resource_mut::<DemoInput>() = input;
        ref_schedule.run(ref_demo.world_mut());

        let completed_tick = tick + 1;
        if completed_tick == 46 {
            // Confirm `Ref<SimInventory>::is_changed()` applied the iron blade bonus (`42.0`).
            let d_dmg = direct
                .player_combat()
                .expect("direct combat")
                .melee_spec
                .attributes
                .base_damage;
            let r_dmg = ref_demo
                .player_combat()
                .expect("ref combat")
                .melee_spec
                .attributes
                .base_damage;
            assert!(
                (d_dmg - 42.0).abs() < 1e-9,
                "expected iron blade base_damage 42.0 via Ref<SimInventory>::is_changed(), got {d_dmg}"
            );
            assert_eq!(d_dmg.to_bits(), r_dmg.to_bits());
        }

        if completed_tick == 150 {
            assert!(
                direct.session().items_crafted >= 1,
                "expected personal arrow craft to complete by tick 150"
            );
            assert_eq!(
                direct.session().items_crafted,
                ref_demo.session().items_crafted
            );
        }

        if checkpoints.contains(&completed_tick) {
            assert_eq!(
                direct.digest(),
                ref_demo.digest(),
                "HyperDemoWorld digest diverged at tick {completed_tick}"
            );
            assert_eq!(
                direct.events(),
                ref_demo.events(),
                "HyperDemoWorld events diverged at tick {completed_tick}"
            );
            assert_eq!(
                direct.player_combat(),
                ref_demo.player_combat(),
                "HyperDemoWorld player_combat diverged at tick {completed_tick}"
            );
            assert_eq!(
                direct.boss(),
                ref_demo.boss(),
                "HyperDemoWorld boss diverged at tick {completed_tick}"
            );
            assert_eq!(
                direct.deer_herd(),
                ref_demo.deer_herd(),
                "HyperDemoWorld deer_herd diverged at tick {completed_tick}"
            );
        }
    }
}

// ============================================================================
// 6. Direct vs Schedule Throughput Benchmark Summary (Warmup + 10,000 Ticks)
// ============================================================================

fn format_bench_line(
    label: &str,
    ticks: u64,
    direct_secs: f64,
    sched_secs: f64,
    digest: u64,
) -> String {
    let direct_tps = (ticks as f64) / direct_secs.max(1e-9);
    let direct_us = (direct_secs * 1_000_000.0) / (ticks as f64);
    let sched_tps = (ticks as f64) / sched_secs.max(1e-9);
    let sched_us = (sched_secs * 1_000_000.0) / (ticks as f64);
    let speedup = sched_secs / direct_secs.max(1e-9);
    format!(
        "{label:<22} | direct: {direct_tps:10.1} tps ({direct_us:6.2} us/t) | schedule: {sched_tps:10.1} tps ({sched_us:6.2} us/t) | speedup: {speedup:5.2}x | digest=0x{digest:016x}"
    )
}

#[test]
fn direct_vs_schedule_throughput_summary() {
    const WARMUP: u64 = 200;
    const TICKS: u64 = 10_000;

    // 1. FluidEcsWorld
    let (mut f_dir, f_db, f_ds) = build_fluid_direct_world(120);
    let (mut f_ref, mut f_sched, f_rb, f_rs) = build_fluid_reference_world(120);
    f_dir.step_ticks(WARMUP as u32);
    for _ in 0..WARMUP {
        f_sched.run(&mut f_ref);
    }
    let t0 = Instant::now();
    for _ in 0..TICKS {
        f_dir.tick();
    }
    let f_dir_secs = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    for _ in 0..TICKS {
        f_sched.run(&mut f_ref);
    }
    let f_ref_secs = t0.elapsed().as_secs_f64();
    let f_d_dig = fluid_world_digest(
        f_dir.clock(),
        [
            f_dir.body(f_db[0]).unwrap(),
            f_dir.body(f_db[1]).unwrap(),
            f_dir.body(f_db[2]).unwrap(),
        ],
        f_dir.swimmer(f_ds).unwrap(),
    );
    let f_r_dig = fluid_world_digest(
        *f_ref.resource::<FluidEcsClock>(),
        [
            f_ref.get::<BuoyancyBodyComponent>(f_rb[0]).unwrap(),
            f_ref.get::<BuoyancyBodyComponent>(f_rb[1]).unwrap(),
            f_ref.get::<BuoyancyBodyComponent>(f_rb[2]).unwrap(),
        ],
        f_ref.get::<SwimmingActorComponent>(f_rs).unwrap(),
    );
    assert_eq!(black_box(f_d_dig), black_box(f_r_dig));

    // 2. EngineEcsWorld
    let mut e_dir = EngineEcsWorld::new(120);
    let mut e_ref = EngineEcsWorld::new(120);
    let mut e_sched = Schedule::default();
    register_engine_ecs_systems(&mut e_sched);
    populate_engine_ecs_world(&mut e_dir);
    populate_engine_ecs_world(&mut e_ref);
    e_dir.step_ticks(WARMUP as u32);
    for _ in 0..WARMUP {
        e_sched.run(e_ref.world_mut());
    }
    let t0 = Instant::now();
    e_dir.step_ticks(TICKS as u32);
    let e_dir_secs = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    for _ in 0..TICKS {
        e_sched.run(e_ref.world_mut());
    }
    let e_ref_secs = t0.elapsed().as_secs_f64();
    let e_dig = e_dir.digest();
    assert_eq!(black_box(e_dig), black_box(e_ref.digest()));

    // 3. SimWorld (core 15 systems)
    let mut sc_dir = SimWorld::new(SimConfig::default());
    let mut sc_ref = SimWorld::new(SimConfig::default());
    let mut sc_sched = Schedule::default();
    SimWorld::register_core_schedule(&mut sc_sched);
    let sc_d_ids = populate_sim_core_scenario(&mut sc_dir);
    let sc_r_ids = populate_sim_core_scenario(&mut sc_ref);
    push_core_tick_commands(&mut sc_dir, &sc_d_ids, 0);
    push_core_tick_commands(&mut sc_ref, &sc_r_ids, 0);
    sc_dir.step_n(WARMUP);
    for _ in 0..WARMUP {
        sc_sched.run(sc_ref.world_mut());
    }
    let t0 = Instant::now();
    sc_dir.step_n(TICKS);
    let sc_dir_secs = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    for _ in 0..TICKS {
        sc_sched.run(sc_ref.world_mut());
    }
    let sc_ref_secs = t0.elapsed().as_secs_f64();
    let sc_dig = sc_dir.digest();
    assert_eq!(black_box(sc_dig), black_box(sc_ref.digest()));

    // 4. SimWorld (advanced 33 systems)
    let mut sa_dir = SimWorld::with_advanced_systems(SimConfig::default());
    let mut sa_ref = SimWorld::with_advanced_systems(SimConfig::default());
    let mut sa_sched = Schedule::default();
    SimWorld::register_core_schedule(&mut sa_sched);
    SimWorld::register_advanced_schedule(&mut sa_sched);
    let sa_d_ids = populate_sim_core_scenario(&mut sa_dir);
    let sa_r_ids = populate_sim_core_scenario(&mut sa_ref);
    populate_advanced_entities(&mut sa_dir, &sa_d_ids);
    populate_advanced_entities(&mut sa_ref, &sa_r_ids);
    sa_dir.step_n(WARMUP);
    for _ in 0..WARMUP {
        sa_sched.run(sa_ref.world_mut());
    }
    let t0 = Instant::now();
    sa_dir.step_n(TICKS);
    let sa_dir_secs = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    for _ in 0..TICKS {
        sa_sched.run(sa_ref.world_mut());
    }
    let sa_ref_secs = t0.elapsed().as_secs_f64();
    let sa_dig = sa_dir.advanced_digest();
    assert_eq!(black_box(sa_dig), black_box(sa_ref.advanced_digest()));

    // 5. HyperDemoWorld
    let mut hd_dir = HyperDemoWorld::new(HyperDemoConfig::default());
    let mut hd_ref = HyperDemoWorld::new(HyperDemoConfig::default());
    let mut hd_sched = Schedule::default();
    HyperDemoWorld::register_schedule(&mut hd_sched);
    hd_dir.start_demo(HeroKind::Quinn).unwrap();
    hd_ref.start_demo(HeroKind::Quinn).unwrap();
    hd_dir.step_n(WARMUP);
    *hd_ref.world_mut().resource_mut::<DemoInput>() = DemoInput::default();
    for _ in 0..WARMUP {
        hd_sched.run(hd_ref.world_mut());
    }
    let t0 = Instant::now();
    hd_dir.step_n(TICKS);
    let hd_dir_secs = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    for _ in 0..TICKS {
        hd_sched.run(hd_ref.world_mut());
    }
    let hd_ref_secs = t0.elapsed().as_secs_f64();
    let hd_dig = hd_dir.digest();
    assert_eq!(black_box(hd_dig), black_box(hd_ref.digest()));

    println!("\n=== foreplay-sim Direct CachedSystemRunner vs Schedule Throughput ({TICKS} ticks) ===");
    println!(
        "{}",
        format_bench_line("FluidEcsWorld", TICKS, f_dir_secs, f_ref_secs, f_d_dig)
    );
    println!(
        "{}",
        format_bench_line("EngineEcsWorld", TICKS, e_dir_secs, e_ref_secs, e_dig)
    );
    println!(
        "{}",
        format_bench_line("SimWorld (core 15)", TICKS, sc_dir_secs, sc_ref_secs, sc_dig)
    );
    println!(
        "{}",
        format_bench_line("SimWorld (adv 33)", TICKS, sa_dir_secs, sa_ref_secs, sa_dig)
    );
    println!(
        "{}",
        format_bench_line("HyperDemoWorld", TICKS, hd_dir_secs, hd_ref_secs, hd_dig)
    );
}
