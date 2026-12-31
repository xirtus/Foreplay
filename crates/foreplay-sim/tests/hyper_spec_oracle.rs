//! Headless oracle conformance & gap tests for the first 5 Wave 1A `HYPER_SPEC.md` sheets.
//!
//! Covered specs (`docs/ports/hyper-gamedev-suite/HYPER_SPEC.md`):
//! 1. Inventory (audit rows 19, 15, 20, 21) -> `foreplay_sim::inventory`
//! 2. Crafting (audit rows 22, 25) -> `foreplay_sim::crafting`
//! 3. Building snap sockets (audit rows 42, 43) -> `foreplay_sim::building`
//! 4. Stat modifiers (audit rows 9, 11, 15, 16) -> `foreplay_sim::modifiers`
//! 5. Survival vitals (audit rows 9, 10, 4) -> `foreplay_sim::vitals`
//!
//! Honesty rules:
//! - Passing tests assert exact behaviors backed by `HYPER_SPEC.md` that `foreplay-sim` satisfies
//!   today. They prove "matches the spec" only — never "equivalent" (zero Windows UE 5.8 oracle
//!   packs exist yet; see `docs/ports/hyper-gamedev-suite/ORACLE_RECORDING_LIST.md`).
//! - `#[ignore = "spec gap: ..."]` tests encode genuine unimplemented behaviors or bugs in
//!   `foreplay-sim` and are expected to FAIL when run with `-- --ignored`. Never mock them green.

use bevy_math::Vec3;
use foreplay_abilities::ModifierOp;
use foreplay_rpg::building_survival::BuildGridGraph;
use foreplay_rpg::inventory::EquipSlot;
use foreplay_sim::{
    ActiveStateEffects, BoxObstacleSnapSurface, BuildCmd, BuildMaterial,
    BuildPieceKind, BuildingSnapConfig, CRAFT_QUEUE_CAP_BENCH, CRAFT_QUEUE_CAP_PORTABLE,
    CardinalDir, CraftCmd, CraftingQueue, EffectRules, EffectTickAges, EffectiveStats,
    InventoryCmd, MeterDef, MeterRules, ModifierCmd, RecipeCatalog, RecipeIngredient, SimConfig,
    SimError, SimInventory, SimItemCatalog, SimItemDef, SimOutcome, SimRecipe, SimWorld,
    SnapSlot, StateEffectDef, StatModifier, StatModifierStack, StringInterner, SurvivalMeters,
    SurvivalSchema, VitalsCmd, VitalsTickInput, duration_to_ticks, grid_to_world, rotate_facing,
    snap_world_to_grid,
};

// ============================================================================
// 1. Inventory (HYPER_SPEC.md §1, audit rows 19, 15, 20, 21)
// ============================================================================

#[test]
fn spec1_inventory_caps_stacking_atomic_transfer_split_and_equip_rollback() {
    let mut interner = StringInterner::new();
    let wood = interner.intern_item("wood_log");
    let stone = interner.intern_item("stone_block");
    let blade_a = interner.intern_item("iron_blade_a");
    let blade_b = interner.intern_item("iron_blade_b");

    let mut catalog = SimItemCatalog::new();
    // Hyper default stack cap is 100 (`HYPER_SPEC.md` §1).
    catalog.register(SimItemDef {
        id: wood,
        max_stack: 100,
        weight: 1.0,
        equip_slot: None,
    });
    catalog.register(SimItemDef {
        id: stone,
        max_stack: 100,
        weight: 50.0,
        equip_slot: None,
    });
    catalog.register(SimItemDef {
        id: blade_a,
        max_stack: 1,
        weight: 1.0,
        equip_slot: Some(EquipSlot::MainHand),
    });
    catalog.register(SimItemDef {
        id: blade_b,
        max_stack: 2,
        weight: 1.0,
        equip_slot: Some(EquipSlot::MainHand),
    });

    // Hyper player base capacity: 36 slots, 250.0 weight units.
    let mut bag = SimInventory::new(36, 250.0);
    // Zero-quantity add/remove are strict no-ops.
    bag.add(wood, 0, &catalog).unwrap();
    bag.remove(wood, 0).unwrap();
    assert!(bag.slots.is_empty());

    // Fill 250 weight exactly via 250 wood across 3 stacks (100, 100, 50).
    bag.add(wood, 250, &catalog).unwrap();
    assert_eq!(bag.slots.len(), 3);
    assert_eq!(bag.slots[0].quantity, 100);
    assert_eq!(bag.slots[1].quantity, 100);
    assert_eq!(bag.slots[2].quantity, 50);

    // Over-weight add fails atomically with zero mutation.
    let before = bag.clone();
    assert!(matches!(
        bag.add(stone, 1, &catalog),
        Err(SimError::WeightExceeded { .. })
    ));
    assert_eq!(bag, before);

    // Overdraft remove fails atomically with zero mutation.
    assert!(matches!(
        bag.remove(wood, 251),
        Err(SimError::InsufficientItems { .. })
    ));
    assert_eq!(bag, before);

    // Split validation: rejects 0 and >= stack count, splits valid slice cleanly.
    assert!(matches!(
        bag.split_stack(0, 0),
        Err(SimError::InvalidSplitQuantity { .. })
    ));
    assert!(matches!(
        bag.split_stack(0, 100),
        Err(SimError::InvalidSplitQuantity { .. })
    ));
    bag.split_stack(0, 40).unwrap();
    assert_eq!(bag.slots.len(), 4);
    assert_eq!(bag.slots[0].quantity, 60);
    assert_eq!(bag.slots[3].quantity, 40);

    // Atomic chest transfer: exceeding destination capacity leaves both containers unchanged.
    let mut chest = SimInventory::new(12, 30.0);
    let bag_before = bag.clone();
    let chest_before = chest.clone();
    assert!(matches!(
        bag.transfer(&mut chest, wood, 40, &catalog),
        Err(SimError::WeightExceeded { .. })
    ));
    assert_eq!(bag, bag_before);
    assert_eq!(chest, chest_before);

    // Valid transfer commits both sides together.
    bag.transfer(&mut chest, wood, 20, &catalog).unwrap();
    assert_eq!(bag.count(wood), 230);
    assert_eq!(chest.count(wood), 20);

    // Atomic equip swap rollback: swapping MainHand when bag has no free slot for previous item
    // must leave both the bag and equipped slot unchanged.
    let mut tight = SimInventory::new(1, 10.0);
    tight.add(blade_a, 1, &catalog).unwrap();
    tight.equip(EquipSlot::MainHand, blade_a, &catalog).unwrap();
    tight.add(blade_b, 2, &catalog).unwrap();
    let tight_before = tight.clone();
    assert!(matches!(
        tight.equip(EquipSlot::MainHand, blade_b, &catalog),
        Err(SimError::InventoryFull { max_slots: 1 })
    ));
    assert_eq!(tight, tight_before);
}

#[test]
#[ignore = "spec gap: HYPER_SPEC §1 defines 15 E_Equipment_Slots (incl. Hands, Necklace, Ring1/2, PrimaryWeapon, Throwable, Backpack, Ammo); foreplay_rpg::EquipSlot currently has 10"]
fn gap_spec1_equipment_slot_count_matches_hyper_15_slots() {
    let all_slots = [
        EquipSlot::MainHand,
        EquipSlot::OffHand,
        EquipSlot::Head,
        EquipSlot::Chest,
        EquipSlot::Legs,
        EquipSlot::Feet,
        EquipSlot::Accessory1,
        EquipSlot::Accessory2,
        EquipSlot::Consumable1,
        EquipSlot::Consumable2,
    ];
    assert_eq!(
        all_slots.len(),
        15,
        "Hyper E_Equipment_Slots requires 15 distinct slots"
    );
}

#[test]
#[ignore = "spec gap: HYPER_SPEC §1 requires front-unit age_ticks perishable decay (120,000 ticks bag / 480,000 preserving bin), merge_stacks keeping older age_ticks, and nested-container transfer rejection"]
fn gap_spec1_inventory_tracks_perishable_age_and_merge_older_age() {
    panic!(
        "SimItemStack lacks age_ticks/durability/instance_id, SimInventory lacks preserving/dynamic_sizing/merge_stacks, and transfer() does not reject nested containers"
    );
}

// ============================================================================
// 2. Crafting (HYPER_SPEC.md §2, audit rows 22, 25)
// ============================================================================

#[test]
fn spec2_crafting_caps_upfront_reservation_exact_120hz_duration_and_partial_cancel() {
    let mut world = SimWorld::new(SimConfig {
        hz: 120,
        ..SimConfig::default()
    });
    let (log, plank, sawmill, other_station, recipe_id) = {
        let mut interner = world.world_mut().resource_mut::<StringInterner>();
        (
            interner.intern_item("wood_log"),
            interner.intern_item("wood_plank"),
            interner.intern_station("sawmill"),
            interner.intern_station("forge"),
            interner.intern_recipe("saw_planks"),
        )
    };
    {
        let mut items = world.world_mut().resource_mut::<SimItemCatalog>();
        items.register(SimItemDef {
            id: log,
            max_stack: 100,
            weight: 1.0,
            equip_slot: None,
        });
        items.register(SimItemDef {
            id: plank,
            max_stack: 100,
            weight: 0.25,
            equip_slot: None,
        });
    }
    // HYPER_SPEC §2 default recipe duration: 5 s = exact 600 ticks at 120 Hz.
    world
        .world_mut()
        .resource_mut::<RecipeCatalog>()
        .register(SimRecipe {
            id: recipe_id,
            station: Some(sawmill),
            inputs: vec![RecipeIngredient {
                item: log,
                quantity: 2,
            }],
            outputs: vec![RecipeIngredient {
                item: plank,
                quantity: 4,
            }],
            duration_ticks: 600,
        });

    assert_eq!(CRAFT_QUEUE_CAP_BENCH, 6);
    assert_eq!(CRAFT_QUEUE_CAP_PORTABLE, 4);

    // Zero-batch and wrong-station rejections do not consume inputs.
    {
        let items = world.world().resource::<SimItemCatalog>().clone();
        let recipes = world.world().resource::<RecipeCatalog>().clone();
        let mut inv = SimInventory::new(36, 250.0);
        inv.add(log, 10, &items).unwrap();
        let mut wrong_q = CraftingQueue::bench(other_station);
        let mut right_q = CraftingQueue::bench(sawmill);
        let actor = world.alloc_stable_id();
        assert_eq!(
            right_q.enqueue(actor, recipe_id, 0, &recipes, &mut inv),
            Err(SimError::InvalidBatchCount)
        );
        assert!(matches!(
            wrong_q.enqueue(actor, recipe_id, 1, &recipes, &mut inv),
            Err(SimError::StationMismatch { .. })
        ));
        assert_eq!(inv.count(log), 10);
    }

    // Production exhibit scenario: 10 logs, enqueue 5 batches (reserves all 10 logs upfront),
    // wait exact 600 ticks (5 s) for batch 1 -> 4 planks, then cancel -> refunds 4 unfinished batches (8 logs).
    let mut inv = SimInventory::new(36, 250.0);
    inv.add(log, 10, world.world().resource::<SimItemCatalog>())
        .unwrap();
    let actor = world.spawn_sim_entity(inv);
    let station = world.spawn_sim_entity(CraftingQueue::bench(sawmill));

    world.push_craft_cmd(CraftCmd::Enqueue {
        station,
        actor,
        recipe: recipe_id,
        batches: 5,
    });
    world.step_tick();
    let actor_ent = world.entity_of(actor).unwrap();
    let station_ent = world.entity_of(station).unwrap();
    assert_eq!(world.world().get::<SimInventory>(actor_ent).unwrap().count(log), 0);

    let job_id = world
        .world()
        .get::<CraftingQueue>(station_ent)
        .unwrap()
        .active
        .as_ref()
        .unwrap()
        .job_id;

    // 598 more ticks = 599 ticks elapsed since enqueue -> batch 1 must NOT be delivered yet.
    world.step_n(598);
    assert_eq!(
        world
            .world()
            .get::<SimInventory>(actor_ent)
            .unwrap()
            .count(plank),
        0
    );

    // Tick 600 -> exact 5 s completion delivers 4 planks.
    world.step_tick();
    assert_eq!(
        world
            .world()
            .get::<SimInventory>(actor_ent)
            .unwrap()
            .count(plank),
        4
    );

    // Cancel remaining 4 batches -> refunds 8 logs, keeps 4 planks.
    world.push_craft_cmd(CraftCmd::Cancel {
        station,
        actor,
        job_id,
    });
    world.step_tick();
    assert!(matches!(
        world.outcomes().first(),
        Some(SimOutcome::CraftCancelled {
            refunded_batches: 4,
            ..
        })
    ));
    let final_inv = world.world().get::<SimInventory>(actor_ent).unwrap();
    assert_eq!(final_inv.count(log), 8);
    assert_eq!(final_inv.count(plank), 4);
    assert!(
        world
            .world()
            .get::<CraftingQueue>(station_ent)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn spec2_crafting_blocked_output_retries_instead_of_dropping() {
    let mut world = SimWorld::new(SimConfig::default());
    let (log, heavy_plank, sawmill, recipe_id) = {
        let mut interner = world.world_mut().resource_mut::<StringInterner>();
        (
            interner.intern_item("wood_log"),
            interner.intern_item("heavy_plank"),
            interner.intern_station("sawmill"),
            interner.intern_recipe("saw_heavy_plank"),
        )
    };
    {
        let mut items = world.world_mut().resource_mut::<SimItemCatalog>();
        items.register(SimItemDef {
            id: log,
            max_stack: 10,
            weight: 1.0,
            equip_slot: None,
        });
        items.register(SimItemDef {
            id: heavy_plank,
            max_stack: 10,
            weight: 1.0,
            equip_slot: None,
        });
    }
    world
        .world_mut()
        .resource_mut::<RecipeCatalog>()
        .register(SimRecipe {
            id: recipe_id,
            station: Some(sawmill),
            inputs: vec![RecipeIngredient {
                item: log,
                quantity: 2,
            }],
            outputs: vec![RecipeIngredient {
                item: heavy_plank,
                quantity: 4,
            }],
            duration_ticks: 5,
        });

    // Actor bag fits the 2 input logs (weight 2.0) but cannot fit 4 output planks (weight 4.0).
    let mut inv = SimInventory::new(1, 2.0);
    inv.add(log, 2, world.world().resource::<SimItemCatalog>())
        .unwrap();
    let actor = world.spawn_sim_entity(inv);
    let station = world.spawn_sim_entity(CraftingQueue::bench(sawmill));

    world.push_craft_cmd(CraftCmd::Enqueue {
        station,
        actor,
        recipe: recipe_id,
        batches: 1,
    });
    world.step_n(5);

    // Blocked batch must stay active with retry timer set to 120 ticks (1 s @ 120 Hz).
    let station_ent = world.entity_of(station).unwrap();
    let actor_ent = world.entity_of(actor).unwrap();
    let q = world.world().get::<CraftingQueue>(station_ent).unwrap();
    let active = q
        .active
        .as_ref()
        .expect("blocked batch must stay active for retry instead of dropping output");
    assert_eq!(active.completed_batches, 0);
    assert_eq!(active.ticks_remaining_in_batch, 120);
    assert!(matches!(
        world.outcomes().first(),
        Some(SimOutcome::CommandRejected {
            error: SimError::WeightExceeded { .. }
        })
    ));

    // Once output space frees up, the next retry delivers all 4 planks cleanly.
    world
        .world_mut()
        .get_mut::<SimInventory>(actor_ent)
        .unwrap()
        .max_weight = 10.0;
    world.step_n(120);
    assert!(
        world
            .world()
            .get::<CraftingQueue>(station_ent)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        world
            .world()
            .get::<SimInventory>(actor_ent)
            .unwrap()
            .count(heavy_plank),
        4
    );
}

#[test]
#[ignore = "spec gap: HYPER_SPEC §2 requires FuelBurner (logs/coal 7,200, planks 4,200, sticks 1,800 ticks, burns while idle), RecipeKnowledge/lesson unlock rejecting Sprinkler, deferred carried debit, and XP grants"]
fn gap_spec2_crafting_fuel_burner_pauses_and_burns_when_idle() {
    panic!(
        "CraftingQueue has no FuelBurner, no RecipeKnowledge bitset/lesson unlock, no deferred carried-order debit, no separate StationStorage, and no XP grant event"
    );
}

// ============================================================================
// 3. Building snap sockets (HYPER_SPEC.md §3, audit rows 42, 43)
// ============================================================================

#[test]
fn spec3_building_grid_snap_rotation_slope_overlap_and_dismantle_salvage() {
    // Grid snap & world round-trip (4.0 m cell, 3.0 m story height).
    let coord = snap_world_to_grid(Vec3::new(3.9, 3.1, -4.1), 4.0, 3.0);
    assert_eq!(grid_to_world(coord, 4.0, 3.0), Vec3::new(4.0, 3.0, -4.0));

    // Deterministic 4-way 90-degree rotation cycle.
    let mut dir = CardinalDir::North;
    for expected in [
        CardinalDir::East,
        CardinalDir::South,
        CardinalDir::West,
        CardinalDir::North,
    ] {
        dir = rotate_facing(dir, true);
        assert_eq!(dir, expected);
    }
    assert_eq!(rotate_facing(CardinalDir::North, false), CardinalDir::West);

    let mut world = SimWorld::new(SimConfig::default());
    let (wood, bp) = {
        let mut interner = world.world_mut().resource_mut::<StringInterner>();
        (
            interner.intern_item("wood_plank"),
            interner.intern_blueprint("wood_foundation"),
        )
    };
    world
        .world_mut()
        .resource_mut::<SimItemCatalog>()
        .register(SimItemDef {
            id: wood,
            max_stack: 100,
            weight: 0.5,
            equip_slot: None,
        });
    let player = world.spawn_sim_entity(SimInventory::new(36, 250.0));

    // Place grounded foundation.
    world.push_build_cmd(BuildCmd::Place {
        actor: player,
        blueprint: bp,
        kind: BuildPieceKind::Foundation,
        material: BuildMaterial::Wood,
        slot: SnapSlot::floor(0, 0, 0),
        facing: CardinalDir::North,
        is_grounded: true,
        world_pos: Vec3::ZERO,
    });
    world.step_tick();
    let piece_id = match world.outcomes().first() {
        Some(SimOutcome::StructurePlaced { piece_id, .. }) => *piece_id,
        other => panic!("expected StructurePlaced, got {other:?}"),
    };

    // Slope rejection (> 35 deg default).
    world
        .world_mut()
        .resource_mut::<BuildingSnapConfig>()
        .surface = Box::new(BoxObstacleSnapSurface {
        height: 0.0,
        slope_deg: 42.0,
        obstacles: Vec::new(),
    });
    world.push_build_cmd(BuildCmd::Place {
        actor: player,
        blueprint: bp,
        kind: BuildPieceKind::Foundation,
        material: BuildMaterial::Wood,
        slot: SnapSlot::floor(1, 0, 0),
        facing: CardinalDir::North,
        is_grounded: true,
        world_pos: Vec3::new(4.0, 0.0, 0.0),
    });
    world.step_tick();
    assert!(matches!(
        world.outcomes().first(),
        Some(SimOutcome::CommandRejected {
            error: SimError::SlopeTooSteep { .. }
        })
    ));

    // Overlap rejection.
    world
        .world_mut()
        .resource_mut::<BuildingSnapConfig>()
        .surface = Box::new(BoxObstacleSnapSurface {
        height: 0.0,
        slope_deg: 5.0,
        obstacles: vec![(Vec3::new(4.0, 0.0, 0.0), Vec3::splat(1.0))],
    });
    world.push_build_cmd(BuildCmd::Place {
        actor: player,
        blueprint: bp,
        kind: BuildPieceKind::Foundation,
        material: BuildMaterial::Wood,
        slot: SnapSlot::floor(1, 0, 0),
        facing: CardinalDir::North,
        is_grounded: true,
        world_pos: Vec3::new(4.0, 0.0, 0.0),
    });
    world.step_tick();
    assert!(matches!(
        world.outcomes().first(),
        Some(SimOutcome::CommandRejected {
            error: SimError::PlacementOverlap
        })
    ));

    // Dismantle reclaims salvage into player inventory and removes piece from graph.
    world.push_build_cmd(BuildCmd::Dismantle {
        actor: player,
        piece_id,
    });
    world.step_tick();
    assert_eq!(world.world().resource::<BuildGridGraph>().piece_count(), 0);
    let ent = world.entity_of(player).unwrap();
    assert!(world.world().get::<SimInventory>(ent).unwrap().count(wood) > 0);
}

#[test]
fn spec3_building_dismantle_preserves_salvage_when_bag_full_and_blocks_live_station() {
    let mut world = SimWorld::new(SimConfig::default());
    let (wood, bp) = {
        let mut interner = world.world_mut().resource_mut::<StringInterner>();
        (
            interner.intern_item("wood_plank"),
            interner.intern_blueprint("wood_foundation"),
        )
    };
    world
        .world_mut()
        .resource_mut::<SimItemCatalog>()
        .register(SimItemDef {
            id: wood,
            max_stack: 100,
            weight: 0.5,
            equip_slot: None,
        });
    // Zero capacity bag cannot receive salvage.
    let player = world.spawn_sim_entity(SimInventory::new(0, 0.0));
    world.push_build_cmd(BuildCmd::Place {
        actor: player,
        blueprint: bp,
        kind: BuildPieceKind::Foundation,
        material: BuildMaterial::Wood,
        slot: SnapSlot::floor(0, 0, 0),
        facing: CardinalDir::North,
        is_grounded: true,
        world_pos: Vec3::ZERO,
    });
    world.step_tick();
    let piece_id = match world.outcomes().first() {
        Some(SimOutcome::StructurePlaced { piece_id, .. }) => *piece_id,
        other => panic!("expected StructurePlaced, got {other:?}"),
    };

    world.push_build_cmd(BuildCmd::Dismantle {
        actor: player,
        piece_id,
    });
    world.step_tick();
    // Spec forbids silently destroying items/salvage on dismantle.
    assert_eq!(
        world.world().resource::<BuildGridGraph>().piece_count(),
        1,
        "dismantle must refuse or preserve salvage rather than silently dropping items"
    );
    assert!(matches!(
        world.outcomes().first(),
        Some(SimOutcome::CommandRejected {
            error: SimError::WeightExceeded { .. } | SimError::InventoryFull { .. }
        })
    ));

    // Also refuse dismantling a live station entity with non-empty inventory.
    let mut struct_q = world
        .world_mut()
        .query::<(bevy_ecs::prelude::Entity, &foreplay_sim::PlacedStructure)>();
    let ent = struct_q
        .iter(world.world())
        .find(|(_, p)| p.piece_id == piece_id)
        .map(|(e, _)| e)
        .unwrap();
    let mut station_inv = SimInventory::new(4, 50.0);
    station_inv
        .add(wood, 2, world.world().resource::<SimItemCatalog>())
        .unwrap();
    world.world_mut().entity_mut(ent).insert(station_inv);
    let player_ent = world.entity_of(player).unwrap();
    let mut player_inv = world.world_mut().get_mut::<SimInventory>(player_ent).unwrap();
    player_inv.max_slots = 10;
    player_inv.max_weight = 100.0;
    world.push_build_cmd(BuildCmd::Dismantle {
        actor: player,
        piece_id,
    });
    world.step_tick();
    assert_eq!(world.world().resource::<BuildGridGraph>().piece_count(), 1);
    assert!(matches!(
        world.outcomes().first(),
        Some(SimOutcome::CommandRejected {
            error: SimError::Building(_)
        })
    ));
}

// ============================================================================
// 4. Stat modifiers (HYPER_SPEC.md §4, audit rows 9, 11, 15, 16)
// ============================================================================

#[test]
fn spec4_stat_modifiers_precedence_bulk_remove_and_dirty_flag_skip() {
    let mut world = SimWorld::new(SimConfig::default());
    let speed = world.world_mut().resource_mut::<StringInterner>().intern_stat("move_speed");

    let mut stack = StatModifierStack::new();
    stack.set_base(speed, 10.0);
    let entity = world.spawn_sim_entity((stack, EffectiveStats::default()));
    let ent = world.entity_of(entity).unwrap();

    world.step_tick();
    assert_eq!(world.world().get::<EffectiveStats>(ent).unwrap().get(speed), Some(10.0));
    assert_eq!(world.world().get::<EffectiveStats>(ent).unwrap().recalc_count, 1);

    // Idle ticks must not recompute EffectiveStats (dirty-flag contract).
    world.step_n(20);
    assert_eq!(world.world().get::<EffectiveStats>(ent).unwrap().recalc_count, 1);

    // (base 10 + Add 5) * Mul 1.2 * Mul 0.5 = 15 * 0.6 = 9.0 (exact product of effect multipliers).
    world.push_modifier_cmd(ModifierCmd::AddModifier {
        entity,
        modifier: StatModifier {
            source_id: 1,
            stat: speed,
            op: ModifierOp::Add,
            magnitude: 5.0,
        },
    });
    world.push_modifier_cmd(ModifierCmd::AddModifier {
        entity,
        modifier: StatModifier {
            source_id: 2,
            stat: speed,
            op: ModifierOp::Multiply,
            magnitude: 1.2,
        },
    });
    world.push_modifier_cmd(ModifierCmd::AddModifier {
        entity,
        modifier: StatModifier {
            source_id: 3,
            stat: speed,
            op: ModifierOp::Multiply,
            magnitude: 0.5,
        },
    });
    world.step_tick();
    let val = world.world().get::<EffectiveStats>(ent).unwrap().get(speed).unwrap();
    assert!((val - 9.0).abs() < 1e-12);
    assert_eq!(world.world().get::<EffectiveStats>(ent).unwrap().recalc_count, 2);

    // Override takes precedence over Add and Multiply.
    world.push_modifier_cmd(ModifierCmd::AddModifier {
        entity,
        modifier: StatModifier {
            source_id: 4,
            stat: speed,
            op: ModifierOp::Override,
            magnitude: 0.0,
        },
    });
    world.step_tick();
    assert_eq!(world.world().get::<EffectiveStats>(ent).unwrap().get(speed), Some(0.0));

    // Bulk removal of override source restores exact (10 + 5) * 1.2 * 0.5 = 9.0.
    world.push_modifier_cmd(ModifierCmd::RemoveSource {
        entity,
        source_id: 4,
    });
    world.step_tick();
    let restored = world.world().get::<EffectiveStats>(ent).unwrap().get(speed).unwrap();
    assert!((restored - 9.0).abs() < 1e-12);
}

#[test]
fn spec4_stat_modifiers_reject_or_clamp_non_finite_values() {
    let mut stack = StatModifierStack::new();
    let hp = foreplay_sim::StatId(0);
    stack.set_base(hp, 100.0);
    stack.add_modifier(StatModifier {
        source_id: 1,
        stat: hp,
        op: ModifierOp::Add,
        magnitude: f64::NAN,
    });
    stack.add_modifier(StatModifier {
        source_id: 2,
        stat: hp,
        op: ModifierOp::Multiply,
        magnitude: f64::INFINITY,
    });
    assert_eq!(stack.evaluate(hp), 100.0);

    // Even if a non-finite modifier is injected directly into the public field, evaluate stays finite.
    stack.modifiers.push(StatModifier {
        source_id: 3,
        stat: hp,
        op: ModifierOp::Add,
        magnitude: f64::NEG_INFINITY,
    });
    assert!(stack.evaluate(hp).is_finite());

    // Command ingress explicitly rejects non-finite values with NonFiniteStatValue.
    let mut world = SimWorld::new(SimConfig::default());
    let entity = world.spawn_sim_entity((stack, EffectiveStats::default()));
    world.push_modifier_cmd(ModifierCmd::AddModifier {
        entity,
        modifier: StatModifier {
            source_id: 4,
            stat: hp,
            op: ModifierOp::Add,
            magnitude: f64::NAN,
        },
    });
    world.step_tick();
    assert!(matches!(
        world.outcomes().first(),
        Some(SimOutcome::CommandRejected {
            error: SimError::NonFiniteStatValue { .. }
        })
    ));
}

// ============================================================================
// 5. Survival vitals (HYPER_SPEC.md §5, audit rows 9, 10, 4)
// ============================================================================

#[test]
fn spec5_vitals_coincident_pulse_before_expiry_cancels_successor_and_oxygen() {
    // Part A: Scheduled `step_survival_vitals` coincident-tick pulse-before-expiry & cancels.
    let mut world = SimWorld::new(SimConfig {
        hz: 120,
        ..SimConfig::default()
    });
    let (health, bleeding, bandage, wet, damp) = {
        let mut i = world.world_mut().resource_mut::<StringInterner>();
        (
            i.intern_meter("health"),
            i.intern_effect("bleeding"),
            i.intern_effect("bandage"),
            i.intern_effect("wet"),
            i.intern_effect("damp"),
        )
    };
    {
        let mut schema = world.world_mut().resource_mut::<SurvivalSchema>();
        schema.register_meter(MeterDef {
            id: health,
            min: 0.0,
            max: 100.0,
            initial: 100.0,
            rate_per_sec: 0.0,
            low_threshold: Some(10.0),
            high_threshold: None,
        });
        // Bleeding: -2.0 Health every 5.0 s (600 ticks), expires at 5.0 s (600 ticks), successor damp.
        schema.register_effect(StateEffectDef {
            id: bleeding,
            duration_secs: 5.0,
            pulse_interval_secs: Some(5.0),
            pulse_meter: Some(health),
            pulse_delta: -2.0,
            cancels: vec![],
            successor: Some(damp),
        });
        schema.register_effect(StateEffectDef {
            id: bandage,
            duration_secs: 10.0,
            pulse_interval_secs: None,
            pulse_meter: None,
            pulse_delta: 0.0,
            cancels: vec![bleeding],
            successor: None,
        });
        schema.register_effect(StateEffectDef {
            id: wet,
            duration_secs: 1.0,
            pulse_interval_secs: None,
            pulse_meter: None,
            pulse_delta: 0.0,
            cancels: vec![],
            successor: Some(damp),
        });
        schema.register_effect(StateEffectDef {
            id: damp,
            duration_secs: 10.0,
            pulse_interval_secs: None,
            pulse_meter: None,
            pulse_delta: 0.0,
            cancels: vec![],
            successor: None,
        });
    }
    let schema_snap = world.world().resource::<SurvivalSchema>().clone();
    let entity = world.spawn_sim_entity((
        SurvivalMeters::from_schema(&schema_snap),
        ActiveStateEffects::default(),
    ));
    let ent = world.entity_of(entity).unwrap();

    // Removing absent `wet` MUST be a no-op and MUST NOT trigger `damp`.
    assert!(world.remove_effect_authoritative(entity, wet, true).is_empty());
    assert!(!world.world().get::<ActiveStateEffects>(ent).unwrap().has_effect(damp));

    // Apply `bleeding` and step exactly 600 ticks (5.0 s).
    world.push_vitals_cmd(VitalsCmd::ApplyEffect {
        entity,
        effect: bleeding,
    });
    world.step_tick(); // applies bleeding, then steps 1 of 600 ticks
    world.step_n(599); // reaches tick 600 -> pulse AND expiry coincide!
    let hp = world.world().get::<SurvivalMeters>(ent).unwrap().get(health).unwrap();
    assert!((hp - 98.0).abs() < 1e-9, "pulse must fire BEFORE expiry on tick 600, got hp={hp}");
    let fx = world.world().get::<ActiveStateEffects>(ent).unwrap();
    assert!(!fx.has_effect(bleeding));
    assert!(fx.has_effect(damp), "successor must activate on expiry");

    // `cancels`: applying `bandage` cancels `bleeding`.
    world.push_vitals_cmd(VitalsCmd::ApplyEffect {
        entity,
        effect: bleeding,
    });
    world.step_tick();
    world.push_vitals_cmd(VitalsCmd::ApplyEffect {
        entity,
        effect: bandage,
    });
    world.step_tick();
    let fx = world.world().get::<ActiveStateEffects>(ent).unwrap();
    assert!(!fx.has_effect(bleeding));
    assert!(fx.has_effect(bandage));

    // Part B: Authoritative 120 Hz swimming oxygen (-4/s underwater, +30/s air) & exposure scaling.
    let mut auth = SimWorld::new(SimConfig {
        hz: 120,
        ..SimConfig::default()
    });
    let (a_hp, a_o2, a_bleed) = {
        let mut i = auth.world_mut().resource_mut::<StringInterner>();
        (
            i.intern_meter("health"),
            i.intern_meter("oxygen"),
            i.intern_effect("bleeding"),
        )
    };
    {
        let mut s = auth.world_mut().resource_mut::<SurvivalSchema>();
        s.register_meter(MeterDef {
            id: a_hp,
            min: 0.0,
            max: 100.0,
            initial: 100.0,
            rate_per_sec: 0.0,
            low_threshold: Some(10.0),
            high_threshold: None,
        });
        s.register_meter(MeterDef {
            id: a_o2,
            min: 0.0,
            max: 100.0,
            initial: 100.0,
            rate_per_sec: 0.0,
            low_threshold: Some(10.0),
            high_threshold: None,
        });
        s.register_meter_rules(
            a_o2,
            MeterRules {
                regen: 30.0,
                drain: 4.0,
                default_drains: false,
                low_effect: None,
                zero_effect: None,
            },
        );
        s.register_effect(StateEffectDef {
            id: a_bleed,
            duration_secs: 5.0,
            pulse_interval_secs: Some(5.0),
            pulse_meter: Some(a_hp),
            pulse_delta: -2.0,
            cancels: vec![],
            successor: None,
        });
        s.register_effect_rules(
            a_bleed,
            EffectRules {
                speed_multiplier: 1.0,
                pulses: vec![(5.0, -2.0)],
                rate_modifiers: vec![],
                successors: vec![],
            },
        );
    }
    let s_snap = auth.world().resource::<SurvivalSchema>().clone();
    let p = auth.spawn_sim_entity((
        SurvivalMeters::from_schema(&s_snap),
        ActiveStateEffects::default(),
        EffectTickAges::default(),
    ));
    let p_ent = auth.entity_of(p).unwrap();

    // 1 s underwater drains oxygen by 4.0 (100 -> 96).
    let underwater = VitalsTickInput {
        forced_drain: Some(a_o2),
        pulse_meter: Some(a_hp),
        external_pulse_delta: 0.0,
        negative_pulse_scale: 1.0,
        effect_deadlines: &[],
    };
    for _ in 0..120 {
        auth.step_vitals_authoritative(p, &underwater);
    }
    let o2_after_dive = auth.world().get::<SurvivalMeters>(p_ent).unwrap().get(a_o2).unwrap();
    assert!((o2_after_dive - 96.0).abs() < 1e-6, "expected 96.0 O2, got {o2_after_dive}");

    // 1 s in air regenerates +30/s clamped to 100.0; coincident bleeding pulse scaled by 1.5x exposure.
    assert!(auth.activate_effect_authoritative(p, a_bleed));
    let exposed_air = VitalsTickInput {
        forced_drain: None,
        pulse_meter: Some(a_hp),
        external_pulse_delta: 0.0,
        negative_pulse_scale: 1.5,
        effect_deadlines: &[],
    };
    for _ in 0..600 {
        auth.step_vitals_authoritative(p, &exposed_air);
    }
    let meters = auth.world().get::<SurvivalMeters>(p_ent).unwrap();
    assert!((meters.get(a_o2).unwrap() - 100.0).abs() < 1e-9);
    // -2.0 * 1.5 exposure = -3.0 -> 97.0 HP, fired BEFORE expiry on tick 600.
    assert!((meters.get(a_hp).unwrap() - 97.0).abs() < 1e-9);
    assert!(!auth.world().get::<ActiveStateEffects>(p_ent).unwrap().has_effect(a_bleed));
}

#[test]
fn spec5_duration_to_ticks_uses_half_up_rounding_at_120hz() {
    assert_eq!(duration_to_ticks(0.0, 120), 0);
    assert_eq!(duration_to_ticks(0.001, 120), 1);
    assert_eq!(duration_to_ticks(0.01, 120), 1);
    assert_eq!(duration_to_ticks(0.1, 120), 12);
    assert_eq!(duration_to_ticks(0.25, 120), 30);
    assert_eq!(duration_to_ticks(5.0, 120), 600);
    assert_eq!(duration_to_ticks(f64::NAN, 120), 0);
}

#[test]
#[ignore = "spec gap: HYPER_SPEC §5 requires Bleeding auto-recovery SplitMix64 counter (0.75 -> 1,200 ticks / 10 s, else 14,400 ticks / 120 s) and unified MeterRules/EffectRules/ActorHealth inside scheduled foreplay-sim::vitals"]
fn gap_spec5_vitals_authoritative_matches_scheduled_bleeding_auto_recovery() {
    panic!(
        "Bleeding auto-recovery RNG counter is not owned by foreplay-sim::vitals (only external effect_deadlines exists), step_survival_vitals ignores MeterRules/EffectRules/EffectTickAges, and ActorHealth component is absent"
    );
}

// ============================================================================
// Combined 120 Hz Determinism Gate
// ============================================================================

#[test]
fn oracle_all_five_specs_deterministic_replay_digest() {
    fn run_once() -> (u64, foreplay_sim::SimSnapshot) {
        let mut world = SimWorld::new(SimConfig {
            hz: 120,
            rng_seed: 0x0102_0304_0506_0708,
            ..SimConfig::default()
        });
        let (log, plank, bench, recipe, bp, health, bleeding, speed) = {
            let mut i = world.world_mut().resource_mut::<StringInterner>();
            (
                i.intern_item("wood_log"),
                i.intern_item("wood_plank"),
                i.intern_station("sawmill"),
                i.intern_recipe("saw_planks"),
                i.intern_blueprint("wood_foundation"),
                i.intern_meter("health"),
                i.intern_effect("bleeding"),
                i.intern_stat("move_speed"),
            )
        };
        {
            let mut items = world.world_mut().resource_mut::<SimItemCatalog>();
            items.register(SimItemDef {
                id: log,
                max_stack: 100,
                weight: 1.0,
                equip_slot: None,
            });
            items.register(SimItemDef {
                id: plank,
                max_stack: 100,
                weight: 0.25,
                equip_slot: None,
            });
        }
        world
            .world_mut()
            .resource_mut::<RecipeCatalog>()
            .register(SimRecipe {
                id: recipe,
                station: Some(bench),
                inputs: vec![RecipeIngredient {
                    item: log,
                    quantity: 2,
                }],
                outputs: vec![RecipeIngredient {
                    item: plank,
                    quantity: 4,
                }],
                duration_ticks: 60,
            });
        world
            .world_mut()
            .resource_mut::<SurvivalSchema>()
            .register_meter(MeterDef {
                id: health,
                min: 0.0,
                max: 100.0,
                initial: 100.0,
                rate_per_sec: 0.0,
                low_threshold: Some(10.0),
                high_threshold: None,
            });
        world
            .world_mut()
            .resource_mut::<SurvivalSchema>()
            .register_effect(StateEffectDef {
                id: bleeding,
                duration_secs: 1.0,
                pulse_interval_secs: Some(0.5),
                pulse_meter: Some(health),
                pulse_delta: -2.0,
                cancels: vec![],
                successor: None,
            });

        let schema = world.world().resource::<SurvivalSchema>().clone();
        let mut stats = StatModifierStack::new();
        stats.set_base(speed, 4.5);
        let player = world.spawn_sim_entity((
            SimInventory::new(36, 250.0),
            SurvivalMeters::from_schema(&schema),
            ActiveStateEffects::default(),
            stats,
            EffectiveStats::default(),
        ));
        let station = world.spawn_sim_entity(CraftingQueue::bench(bench));

        world.push_inventory_cmd(InventoryCmd::Add {
            entity: player,
            item: log,
            quantity: 6,
        });
        world.push_modifier_cmd(ModifierCmd::AddModifier {
            entity: player,
            modifier: StatModifier {
                source_id: 9,
                stat: speed,
                op: ModifierOp::Multiply,
                magnitude: 1.1,
            },
        });
        world.push_build_cmd(BuildCmd::Place {
            actor: player,
            blueprint: bp,
            kind: BuildPieceKind::Foundation,
            material: BuildMaterial::Wood,
            slot: SnapSlot::floor(0, 0, 0),
            facing: CardinalDir::North,
            is_grounded: true,
            world_pos: Vec3::ZERO,
        });
        world.step_tick();

        world.push_craft_cmd(CraftCmd::Enqueue {
            station,
            actor: player,
            recipe,
            batches: 2,
        });
        world.push_vitals_cmd(VitalsCmd::ApplyEffect {
            entity: player,
            effect: bleeding,
        });
        world.step_n(120);
        (world.digest(), world.snapshot())
    }

    let (da, sa) = run_once();
    let (db, sb) = run_once();
    assert_eq!(da, db);
    assert_eq!(sa, sb);
}
