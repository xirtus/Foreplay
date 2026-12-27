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

use std::collections::BTreeSet;

use bevy_math::Vec3;
use foreplay_abilities::ModifierOp;
use foreplay_rpg::building_survival::BuildGridGraph;
use foreplay_rpg::inventory::EquipSlot;
use foreplay_rpg::perks_upgrades::EquipmentVisualMount;
use foreplay_sim::{
    ActiveStateEffects, ActorHealth, AutoRecoveryPolicy, BoxObstacleSnapSurface, BuildCmd,
    BuildMaterial, BuildPieceKind, BuildingSnapConfig, CRAFT_QUEUE_CAP_BENCH,
    CRAFT_QUEUE_CAP_PORTABLE, CardinalDir, CraftCmd, CraftingQueue, EffectRules, EffectTickAges,
    EffectiveStats, FUEL_BURN_TICKS_COAL, FUEL_BURN_TICKS_LOG, FUEL_BURN_TICKS_PLANK,
    FUEL_BURN_TICKS_STICK, FuelBurner, HYPER_BLEEDING_EARLY_TICKS, HYPER_BLEEDING_LATE_TICKS,
    HYPER_BLEEDING_RECOVERY_CHANCE, HYPER_DECAY_BAG_TICKS, HYPER_DECAY_PRESERVING_TICKS,
    HYPER_PRESERVING_RATE, InventoryCmd, MeterDef, MeterRules, ModifierCmd, PerishableDef,
    RecipeCatalog, RecipeIngredient, RecipeKnowledge, RecoveryRngState, SimConfig, SimError,
    SimInventory, SimItemCatalog, SimItemDef, SimOutcome, SimRecipe, SimWorld, SnapSlot,
    StatModifier, StatModifierStack, StateEffectDef, StationStorage, StringInterner,
    SurvivalMeters, SurvivalSchema, VitalsCmd, VitalsTickInput, duration_to_ticks, grid_to_world,
    rotate_facing, snap_world_to_grid,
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
fn gap_spec1_equipment_slot_count_matches_hyper_15_slots() {
    assert_eq!(
        EquipSlot::ALL.len(),
        15,
        "Hyper E_Equipment_Slots requires 15 distinct slots"
    );
    let unique_slots: BTreeSet<EquipSlot> = EquipSlot::ALL.iter().copied().collect();
    assert_eq!(unique_slots.len(), 15);

    let unique_names: BTreeSet<&'static str> = EquipSlot::ALL.iter().map(EquipSlot::as_str).collect();
    assert_eq!(unique_names.len(), 15);
    for expected in [
        "MainHand",
        "OffHand",
        "Head",
        "Chest",
        "Legs",
        "Feet",
        "Accessory1",
        "Accessory2",
        "Consumable1",
        "Consumable2",
        "Hands",
        "Necklace",
        "Throwable",
        "Backpack",
        "Ammo",
    ] {
        assert!(
            unique_names.contains(expected),
            "missing EquipSlot string name {expected}"
        );
    }

    // Visual mount defaults must cover all 15 slots.
    let mount = EquipmentVisualMount::adventurer_default();
    for slot in EquipSlot::ALL {
        assert!(
            mount.slot_sockets.contains_key(&slot),
            "EquipmentVisualMount::adventurer_default missing socket mapping for {slot:?}"
        );
    }

    // End-to-end equip/unequip across the 5 newly added Hyper slots.
    let mut interner = StringInterner::new();
    let mut catalog = SimItemCatalog::new();
    let mut bag = SimInventory::new(16, 250.0);
    for (name, slot) in [
        ("leather_gloves", EquipSlot::Hands),
        ("bone_necklace", EquipSlot::Necklace),
        ("throwing_knife", EquipSlot::Throwable),
        ("field_pack", EquipSlot::Backpack),
        ("iron_arrows", EquipSlot::Ammo),
    ] {
        let id = interner.intern_item(name);
        catalog.register(SimItemDef {
            id,
            max_stack: 1,
            weight: 1.0,
            equip_slot: Some(slot),
        });
        bag.add(id, 1, &catalog).unwrap();
        bag.equip(slot, id, &catalog).unwrap();
        assert_eq!(bag.equipped_in(slot), Some(id));
    }
    assert_eq!(bag.equipped.len(), 5);
}

#[test]
fn gap_spec1_inventory_tracks_perishable_age_and_merge_older_age() {
    assert_eq!(HYPER_DECAY_BAG_TICKS, 120_000);
    assert_eq!(HYPER_DECAY_PRESERVING_TICKS, 480_000);
    assert_eq!(HYPER_PRESERVING_RATE, 4);

    let mut world = SimWorld::new(SimConfig {
        hz: 120,
        ..SimConfig::default()
    });
    let (meat, spoiled, crate_item, herb) = {
        let mut i = world.world_mut().resource_mut::<StringInterner>();
        (
            i.intern_item("raw_meat"),
            i.intern_item("spoiled_meat"),
            i.intern_item("storage_box"),
            i.intern_item("dried_herb"),
        )
    };
    {
        let mut catalog = world.world_mut().resource_mut::<SimItemCatalog>();
        catalog.register(SimItemDef {
            id: meat,
            max_stack: 10,
            weight: 1.0,
            equip_slot: None,
        });
        catalog.register(SimItemDef {
            id: spoiled,
            max_stack: 10,
            weight: 1.0,
            equip_slot: None,
        });
        catalog.register(SimItemDef {
            id: crate_item,
            max_stack: 1,
            weight: 5.0,
            equip_slot: None,
        });
        catalog.register(SimItemDef {
            id: herb,
            max_stack: 10,
            weight: 0.5,
            equip_slot: None,
        });
        // 10 bag ticks (= 40 preserving bin ticks) with spoiled_meat byproduct.
        catalog.register_perishable(meat, PerishableDef::new(10, Some(spoiled)));
        catalog.mark_container(crate_item, true);
    }

    let catalog_snap = world.world().resource::<SimItemCatalog>().clone();

    let mut regular_bag = SimInventory::new(10, 100.0);
    regular_bag.add(meat, 2, &catalog_snap).unwrap();

    let mut preserving_bin = SimInventory::new(10, 100.0);
    preserving_bin.preserving = true;
    preserving_bin.add(meat, 2, &catalog_snap).unwrap();

    let mut vendor_shelf = SimInventory::new(10, 100.0);
    vendor_shelf.is_vendor = true;
    vendor_shelf.add(meat, 2, &catalog_snap).unwrap();

    let bag_id = world.spawn_sim_entity(regular_bag);
    let bin_id = world.spawn_sim_entity(preserving_bin);
    let vendor_id = world.spawn_sim_entity(vendor_shelf);

    // 9 ticks: regular bag (+4/tick = 36 < 40), preserving bin (+1/tick = 9 < 40), vendor (immune = 0).
    world.step_n(9);
    let bag_ent = world.entity_of(bag_id).unwrap();
    let bin_ent = world.entity_of(bin_id).unwrap();
    let vendor_ent = world.entity_of(vendor_id).unwrap();
    assert_eq!(world.world().get::<SimInventory>(bag_ent).unwrap().slots[0].age_ticks, Some(36));
    assert_eq!(world.world().get::<SimInventory>(bin_ent).unwrap().slots[0].age_ticks, Some(9));
    assert_eq!(world.world().get::<SimInventory>(vendor_ent).unwrap().slots[0].age_ticks, Some(0));

    // Tick 10: regular bag front unit expires -> 1 meat left (age reset to 0), 1 spoiled_meat credited.
    world.step_tick();
    assert!(world.outcomes().iter().any(|o| matches!(
        o,
        SimOutcome::ItemExpired { entity, item, byproduct }
            if *entity == bag_id && *item == meat && *byproduct == Some(spoiled)
    )));
    let bag_after_10 = world.world().get::<SimInventory>(bag_ent).unwrap();
    assert_eq!(bag_after_10.count(meat), 1);
    assert_eq!(bag_after_10.count(spoiled), 1);
    assert_eq!(bag_after_10.slots[0].age_ticks, Some(0));
    assert_eq!(world.world().get::<SimInventory>(bin_ent).unwrap().count(meat), 2);
    assert_eq!(world.world().get::<SimInventory>(bin_ent).unwrap().slots[0].age_ticks, Some(10));

    // Tick 40: preserving bin front unit expires at exact 4x duration; vendor shelf remains immune.
    world.step_n(30);
    let bin_after_40 = world.world().get::<SimInventory>(bin_ent).unwrap();
    assert_eq!(bin_after_40.count(meat), 1);
    assert_eq!(bin_after_40.count(spoiled), 1);
    assert_eq!(bin_after_40.slots[0].age_ticks, Some(0));
    let vendor_after_40 = world.world().get::<SimInventory>(vendor_ent).unwrap();
    assert_eq!(vendor_after_40.count(meat), 2);
    assert_eq!(vendor_after_40.count(spoiled), 0);
    assert_eq!(vendor_after_40.slots[0].age_ticks, Some(0));

    // Split inherits age_ticks; merge_stacks retains older (max) age_ticks in either direction.
    let mut inv = SimInventory::new(4, 100.0);
    inv.add_with_age(meat, 5, Some(24), &catalog_snap).unwrap();
    inv.split_stack(0, 2).unwrap();
    assert_eq!(inv.slots[0].age_ticks, Some(24));
    assert_eq!(inv.slots[1].age_ticks, Some(24));
    inv.slots[0].age_ticks = Some(8);
    inv.merge_stacks(0, 1, &catalog_snap).unwrap();
    assert_eq!(inv.slots.len(), 1);
    assert_eq!(inv.slots[0].quantity, 5);
    assert_eq!(inv.slots[0].age_ticks, Some(24));

    // Nested-container transfer rejection leaves both inventories untouched.
    let mut src = SimInventory::new(4, 100.0);
    let mut dst = SimInventory::new(4, 100.0);
    src.add(crate_item, 1, &catalog_snap).unwrap();
    let src_before = src.clone();
    let dst_before = dst.clone();
    assert_eq!(
        src.transfer(&mut dst, crate_item, 1, &catalog_snap),
        Err(SimError::NestedContainerTransfer { item: crate_item })
    );
    assert_eq!(src, src_before);
    assert_eq!(dst, dst_before);

    // Valid transfer preserves / max-merges perishable age_ticks.
    src.add_with_age(meat, 2, Some(28), &catalog_snap).unwrap();
    dst.add_with_age(meat, 2, Some(4), &catalog_snap).unwrap();
    src.transfer(&mut dst, meat, 2, &catalog_snap).unwrap();
    assert_eq!(dst.count(meat), 4);
    assert_eq!(dst.slots[0].age_ticks, Some(28));

    // Dynamic sizing grows beyond max_slots and compacts gaps on removal.
    let mut dyn_inv = SimInventory::new(1, 100.0);
    dyn_inv.dynamic_sizing = true;
    dyn_inv.add(meat, 1, &catalog_snap).unwrap();
    dyn_inv.add(herb, 1, &catalog_snap).unwrap();
    dyn_inv.add(spoiled, 1, &catalog_snap).unwrap();
    assert_eq!(dyn_inv.slots.len(), 3);
    dyn_inv.remove(herb, 1).unwrap();
    assert_eq!(dyn_inv.slots.len(), 2);
    assert_eq!(dyn_inv.slots[0].item, meat);
    assert_eq!(dyn_inv.slots[1].item, spoiled);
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
fn gap_spec2_crafting_fuel_burner_pauses_and_burns_when_idle() {
    assert_eq!(FUEL_BURN_TICKS_LOG, 7_200);
    assert_eq!(FUEL_BURN_TICKS_COAL, 7_200);
    assert_eq!(FUEL_BURN_TICKS_PLANK, 4_200);
    assert_eq!(FUEL_BURN_TICKS_STICK, 1_800);

    let mut world = SimWorld::new(SimConfig {
        hz: 120,
        ..SimConfig::default()
    });
    let (ore, ingot, stick, fiber, rope, scroll, forge, r_smelt, r_rope, r_sprinkler) = {
        let mut i = world.world_mut().resource_mut::<StringInterner>();
        (
            i.intern_item("iron_ore"),
            i.intern_item("iron_ingot"),
            i.intern_item("wood_stick"),
            i.intern_item("plant_fiber"),
            i.intern_item("fiber_rope"),
            i.intern_item("lesson_scroll"),
            i.intern_station("forge"),
            i.intern_recipe("smelt_iron"),
            i.intern_recipe("twist_rope"),
            i.intern_recipe("Sprinkler"),
        )
    };
    {
        let mut items = world.world_mut().resource_mut::<SimItemCatalog>();
        for id in [ore, ingot, stick, fiber, rope, scroll] {
            items.register(SimItemDef {
                id,
                max_stack: 100,
                weight: 0.5,
                equip_slot: None,
            });
        }
    }
    {
        let mut recipes = world.world_mut().resource_mut::<RecipeCatalog>();
        recipes.register(SimRecipe {
            id: r_smelt,
            station: Some(forge),
            inputs: vec![RecipeIngredient {
                item: ore,
                quantity: 2,
            }],
            outputs: vec![RecipeIngredient {
                item: ingot,
                quantity: 1,
            }],
            duration_ticks: 10,
        });
        recipes.register_xp(r_smelt, 25);

        recipes.register(SimRecipe {
            id: r_rope,
            station: None,
            inputs: vec![RecipeIngredient {
                item: fiber,
                quantity: 3,
            }],
            outputs: vec![RecipeIngredient {
                item: rope,
                quantity: 1,
            }],
            duration_ticks: 4,
        });
        recipes.register_xp(r_rope, 10);

        // Hyper `Sprinkler`: output-less recipe must be rejected cleanly without consuming lessons.
        recipes.register(SimRecipe {
            id: r_sprinkler,
            station: None,
            inputs: vec![],
            outputs: vec![],
            duration_ticks: 10,
        });
    }

    let items_snap = world.world().resource::<SimItemCatalog>().clone();
    let mut actor_inv = SimInventory::new(36, 250.0);
    actor_inv.add(ore, 10, &items_snap).unwrap();
    actor_inv.add(fiber, 6, &items_snap).unwrap();
    actor_inv.add(scroll, 2, &items_snap).unwrap();
    let mut knowledge = RecipeKnowledge::new();
    knowledge.unlock(r_rope);
    let actor = world.spawn_sim_entity((actor_inv, knowledge, CraftingQueue::portable()));

    let mut station_storage = SimInventory::new(12, 100.0);
    station_storage.add(stick, 1, &items_snap).unwrap();
    let mut burner = FuelBurner::new(true).with_fuel_durations(vec![(stick, 8)]);
    burner.lit = true;
    burner.remaining_burn_ticks = 5;
    let station = world.spawn_sim_entity((
        CraftingQueue::bench(forge),
        burner,
        StationStorage(station_storage),
    ));

    let actor_ent = world.entity_of(actor).unwrap();
    let station_ent = world.entity_of(station).unwrap();

    // 1. RecipeKnowledge rejects output-less `Sprinkler` without consuming the lesson scroll.
    world.push_craft_cmd(CraftCmd::LearnRecipe {
        actor,
        recipe: r_sprinkler,
        lesson_item: Some(scroll),
    });
    world.step_tick();
    assert!(matches!(
        world.outcomes().first(),
        Some(SimOutcome::CommandRejected {
            error: SimError::InvalidRecipeOutput(r)
        }) if *r == r_sprinkler
    ));
    assert_eq!(world.world().get::<SimInventory>(actor_ent).unwrap().count(scroll), 2);
    // Note: lit station was idle during that tick, so burner burned 1 tick while idle (5 -> 4)!
    assert_eq!(world.world().get::<FuelBurner>(station_ent).unwrap().remaining_burn_ticks, 4);

    // 2. Burn 1 more idle tick (4 -> 3) while testing unknown-recipe rejection on Enqueue.
    world.push_craft_cmd(CraftCmd::Enqueue {
        station,
        actor,
        recipe: r_smelt,
        batches: 1,
    });
    world.step_tick();
    assert!(matches!(
        world.outcomes().first(),
        Some(SimOutcome::CommandRejected {
            error: SimError::RecipeNotKnown(r)
        }) if *r == r_smelt
    ));
    assert_eq!(world.world().get::<FuelBurner>(station_ent).unwrap().remaining_burn_ticks, 3);

    // 3. Unlock `r_smelt` consuming 1 lesson scroll; duplicate learn rejects without consuming 2nd scroll.
    world.push_craft_cmd(CraftCmd::LearnRecipe {
        actor,
        recipe: r_smelt,
        lesson_item: Some(scroll),
    });
    world.step_tick();
    assert!(world.outcomes().iter().any(|o| matches!(
        o,
        SimOutcome::RecipeUnlocked { actor: a, recipe: r } if *a == actor && *r == r_smelt
    )));
    assert_eq!(world.world().get::<SimInventory>(actor_ent).unwrap().count(scroll), 1);
    assert!(world.world().get::<RecipeKnowledge>(actor_ent).unwrap().is_known(r_smelt));
    assert_eq!(world.world().get::<FuelBurner>(station_ent).unwrap().remaining_burn_ticks, 2);

    world.push_craft_cmd(CraftCmd::LearnRecipe {
        actor,
        recipe: r_smelt,
        lesson_item: Some(scroll),
    });
    world.step_tick();
    assert!(matches!(
        world.outcomes().first(),
        Some(SimOutcome::CommandRejected {
            error: SimError::RecipeAlreadyKnown(r)
        }) if *r == r_smelt
    ));
    assert_eq!(world.world().get::<SimInventory>(actor_ent).unwrap().count(scroll), 1);
    assert_eq!(world.world().get::<FuelBurner>(station_ent).unwrap().remaining_burn_ticks, 1);

    // 4. Enqueue 2 batches of `r_smelt`: consumes remaining 1 burn tick on enqueue tick -> progress 10->9.
    world.push_craft_cmd(CraftCmd::Enqueue {
        station,
        actor,
        recipe: r_smelt,
        batches: 2,
    });
    world.step_tick();
    assert_eq!(world.world().get::<FuelBurner>(station_ent).unwrap().remaining_burn_ticks, 0);
    let job_id = world
        .world()
        .get::<CraftingQueue>(station_ent)
        .unwrap()
        .active
        .as_ref()
        .unwrap()
        .job_id;
    assert_eq!(
        world
            .world()
            .get::<CraftingQueue>(station_ent)
            .unwrap()
            .active
            .as_ref()
            .unwrap()
            .ticks_remaining_in_batch,
        9
    );

    // 5. Turn burner OFF -> pauses crafting WITHOUT losing progress or consuming StationStorage stick!
    world.push_craft_cmd(CraftCmd::ToggleBurner {
        station,
        lit: false,
    });
    world.step_n(5);
    assert_eq!(
        world
            .world()
            .get::<CraftingQueue>(station_ent)
            .unwrap()
            .active
            .as_ref()
            .unwrap()
            .ticks_remaining_in_batch,
        9
    );
    assert_eq!(
        world
            .world()
            .get::<StationStorage>(station_ent)
            .unwrap()
            .0
            .count(stick),
        1
    );

    // 6. Re-light burner -> auto-consumes stick (8 burn ticks) from StationStorage.
    // After 8 ticks: progress goes 9 -> 1, fuel hits 0, then pauses cleanly at 1 tick remaining!
    world.push_craft_cmd(CraftCmd::ToggleBurner { station, lit: true });
    world.step_tick();
    assert!(world.outcomes().iter().any(|o| matches!(
        o,
        SimOutcome::FuelConsumed { station: s, item, remaining_ticks: 7 }
            if *s == station && *item == stick
    )));
    assert_eq!(
        world
            .world()
            .get::<StationStorage>(station_ent)
            .unwrap()
            .0
            .count(stick),
        0
    );
    world.step_n(7); // finishes the 8 burn ticks from stick -> 1 tick left in batch 1, fuel=0.
    assert_eq!(world.world().get::<FuelBurner>(station_ent).unwrap().remaining_burn_ticks, 0);
    assert_eq!(
        world
            .world()
            .get::<CraftingQueue>(station_ent)
            .unwrap()
            .active
            .as_ref()
            .unwrap()
            .ticks_remaining_in_batch,
        1
    );
    // Step 4 more ticks out of fuel -> progress stays paused at 1!
    world.step_n(4);
    assert_eq!(
        world
            .world()
            .get::<CraftingQueue>(station_ent)
            .unwrap()
            .active
            .as_ref()
            .unwrap()
            .ticks_remaining_in_batch,
        1
    );

    // 7. Add 1 stick to StationStorage -> batch 1 finishes on next tick and grants 25 XP!
    world
        .world_mut()
        .get_mut::<StationStorage>(station_ent)
        .unwrap()
        .0
        .add(stick, 1, &items_snap)
        .unwrap();
    world.step_tick();
    assert_eq!(world.world().get::<SimInventory>(actor_ent).unwrap().count(ingot), 1);
    assert!(world.outcomes().iter().any(|o| matches!(
        o,
        SimOutcome::CraftXpGranted { actor: a, recipe: r, xp: 25 }
            if *a == actor && *r == r_smelt
    )));

    // 8. Cancel unfinished batch 2 -> refunds 2 ore and NEVER grants XP!
    world.push_craft_cmd(CraftCmd::Cancel {
        station,
        actor,
        job_id,
    });
    world.step_tick();
    assert!(world.outcomes().iter().any(|o| matches!(
        o,
        SimOutcome::CraftCancelled { refunded_batches: 1, .. }
    )));
    assert!(
        !world
            .outcomes()
            .iter()
            .any(|o| matches!(o, SimOutcome::CraftXpGranted { .. }))
    );
    assert_eq!(world.world().get::<SimInventory>(actor_ent).unwrap().count(ore), 8);

    // 9. Deferred carried/portable debit: inputs stay in bag until batch delivery.
    world.push_craft_cmd(CraftCmd::EnqueueDeferred {
        station: actor,
        actor,
        recipe: r_rope,
        batches: 2,
    });
    world.step_tick(); // tick 1 of 4
    assert_eq!(
        world.world().get::<SimInventory>(actor_ent).unwrap().count(fiber),
        6,
        "deferred carried craft must NOT debit inputs on enqueue"
    );
    world.step_n(2); // tick 3 of 4
    assert_eq!(world.world().get::<SimInventory>(actor_ent).unwrap().count(fiber), 6);
    world.step_tick(); // tick 4 of 4 -> batch 1 delivers 1 rope, debits 3 fiber, grants 10 XP!
    let inv_after_deferred = world.world().get::<SimInventory>(actor_ent).unwrap();
    assert_eq!(inv_after_deferred.count(fiber), 3);
    assert_eq!(inv_after_deferred.count(rope), 1);
    assert!(world.outcomes().iter().any(|o| matches!(
        o,
        SimOutcome::CraftXpGranted { actor: a, recipe: r, xp: 10 }
            if *a == actor && *r == r_rope
    )));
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
fn gap_spec5_vitals_authoritative_matches_scheduled_bleeding_auto_recovery() {
    assert_eq!(HYPER_BLEEDING_RECOVERY_CHANCE, 0.75);
    assert_eq!(HYPER_BLEEDING_EARLY_TICKS, 1_200);
    assert_eq!(HYPER_BLEEDING_LATE_TICKS, 14_400);

    fn setup_world() -> (
        SimWorld,
        foreplay_sim::StableSimId,
        foreplay_sim::MeterId,
        foreplay_sim::MeterId,
        foreplay_sim::EffectId,
        foreplay_sim::EffectId,
    ) {
        let mut world = SimWorld::new(SimConfig {
            hz: 120,
            ..SimConfig::default()
        });
        let (health, oxygen, bleeding, winded) = {
            let mut i = world.world_mut().resource_mut::<StringInterner>();
            (
                i.intern_meter("health"),
                i.intern_meter("oxygen"),
                i.intern_effect("bleeding"),
                i.intern_effect("winded"),
            )
        };
        {
            let mut s = world.world_mut().resource_mut::<SurvivalSchema>();
            s.register_meter(MeterDef {
                id: health,
                min: 0.0,
                max: 100.0,
                initial: 100.0,
                rate_per_sec: 0.0,
                low_threshold: Some(10.0),
                high_threshold: None,
            });
            s.register_meter(MeterDef {
                id: oxygen,
                min: 0.0,
                max: 100.0,
                initial: 15.0,
                rate_per_sec: 0.0,
                low_threshold: Some(10.0),
                high_threshold: None,
            });
            s.register_meter_rules(
                oxygen,
                MeterRules {
                    regen: 30.0,
                    drain: 4.0,
                    default_drains: true,
                    low_effect: Some(winded),
                    zero_effect: None,
                },
            );
            s.register_effect(StateEffectDef {
                id: bleeding,
                duration_secs: 0.0, // indefinite until SplitMix64 auto-recovery deadline
                pulse_interval_secs: Some(5.0),
                pulse_meter: Some(health),
                pulse_delta: -2.0,
                cancels: vec![],
                successor: None,
            });
            s.register_effect_rules(
                bleeding,
                EffectRules {
                    speed_multiplier: 1.0,
                    pulses: vec![(5.0, -2.0)],
                    rate_modifiers: vec![],
                    successors: vec![],
                },
            );
            s.register_auto_recovery(AutoRecoveryPolicy::bleeding_default(bleeding));
            s.register_effect(StateEffectDef {
                id: winded,
                duration_secs: 0.0,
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
            EffectTickAges::default(),
            RecoveryRngState::default(),
        ));
        (world, entity, health, oxygen, bleeding, winded)
    }

    // 1. Verify SplitMix64 counter draws match conditions.rs:41-46 and hit both 1,200 and 14,400.
    let policy = AutoRecoveryPolicy::bleeding_default(foreplay_sim::EffectId(0));
    let mut observed = BTreeSet::new();
    for n in 1u64..=16 {
        let mut x = n.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let sample = ((x ^ (x >> 31)) >> 11) as f64 / 9_007_199_254_740_992.0;
        let expected = if sample < 0.75 { 1_200 } else { 14_400 };
        let got = policy.sample_deadline(n);
        assert_eq!(got, expected, "SplitMix64 mismatch at activation_count={n}");
        observed.insert(got);
    }
    assert_eq!(observed, BTreeSet::from([1_200, 14_400]));

    // 2. Compare scheduled ECS `step_survival_vitals` vs `step_vitals_authoritative_in_world` tick-for-tick!
    let (mut sched, sched_id, s_hp, s_o2, s_bleed, s_winded) = setup_world();
    let (mut auth, auth_id, a_hp, a_o2, a_bleed, a_winded) = setup_world();

    let expected_first_deadline = policy.sample_deadline(1);
    sched.push_vitals_cmd(VitalsCmd::ApplyEffect {
        entity: sched_id,
        effect: s_bleed,
    });
    assert!(auth.activate_effect_authoritative(auth_id, a_bleed));

    let auth_input = VitalsTickInput {
        forced_drain: None,
        pulse_meter: Some(a_hp),
        external_pulse_delta: 0.0,
        negative_pulse_scale: 1.0,
        effect_deadlines: &[],
    };
    let sched_ent = sched.entity_of(sched_id).unwrap();
    let auth_ent = auth.entity_of(auth_id).unwrap();

    for tick in 1..=u64::from(expected_first_deadline) {
        sched.step_tick();
        auth.step_vitals_authoritative(auth_id, &auth_input);

        let sm = sched.world().get::<SurvivalMeters>(sched_ent).unwrap();
        let am = auth.world().get::<SurvivalMeters>(auth_ent).unwrap();
        assert_eq!(
            sm.get(s_hp).unwrap().to_bits(),
            am.get(a_hp).unwrap().to_bits(),
            "health bit mismatch at tick {tick}"
        );
        assert_eq!(
            sm.get(s_o2).unwrap().to_bits(),
            am.get(a_o2).unwrap().to_bits(),
            "oxygen bit mismatch at tick {tick}"
        );
        let se = sched.world().get::<ActiveStateEffects>(sched_ent).unwrap();
        let ae = auth.world().get::<ActiveStateEffects>(auth_ent).unwrap();
        assert_eq!(se.has_effect(s_bleed), ae.has_effect(a_bleed), "bleeding mismatch at tick {tick}");
        assert_eq!(se.has_effect(s_winded), ae.has_effect(a_winded), "winded threshold mismatch at tick {tick}");
        assert_eq!(
            sched.world().get::<EffectTickAges>(sched_ent).unwrap(),
            auth.world().get::<EffectTickAges>(auth_ent).unwrap(),
            "EffectTickAges mismatch at tick {tick}"
        );
        assert_eq!(
            sched.world().get::<RecoveryRngState>(sched_ent).unwrap(),
            auth.world().get::<RecoveryRngState>(auth_ent).unwrap(),
            "RecoveryRngState mismatch at tick {tick}"
        );
    }

    // Bleeding expired on exact deadline tick AFTER its coincident final pulse (-2.0 per 600 ticks).
    let expected_pulses = f64::from(expected_first_deadline / 600);
    let expected_hp = 100.0 - 2.0 * expected_pulses;
    assert!(
        (sched.world().get::<SurvivalMeters>(sched_ent).unwrap().get(s_hp).unwrap() - expected_hp).abs() < 1e-9
    );
    assert!(!sched.world().get::<ActiveStateEffects>(sched_ent).unwrap().has_effect(s_bleed));
    // Oxygen crossed <= 10.0 during stepping -> `winded` low_effect activated in scheduled ECS too!
    assert!(sched.world().get::<ActiveStateEffects>(sched_ent).unwrap().has_effect(s_winded));

    // 3. Persisted `override_deadline` overrides a fresh SplitMix64 draw cleanly.
    sched.push_vitals_cmd(VitalsCmd::ApplyEffect {
        entity: sched_id,
        effect: s_bleed,
    });
    sched.step_tick();
    sched
        .world_mut()
        .get_mut::<RecoveryRngState>(sched_ent)
        .unwrap()
        .override_deadline = Some(5);
    sched.step_n(3); // age = 4 < 5
    assert!(sched.world().get::<ActiveStateEffects>(sched_ent).unwrap().has_effect(s_bleed));
    sched.step_tick(); // age = 5 -> expires via override_deadline!
    assert!(!sched.world().get::<ActiveStateEffects>(sched_ent).unwrap().has_effect(s_bleed));

    // 4. `ActorHealth` component (default 100/100), non-finite rejection, and `HealthZero`.
    let prop = sched.spawn_sim_entity(ActorHealth::default());
    let prop_ent = sched.entity_of(prop).unwrap();
    let hp0 = sched.world().get::<ActorHealth>(prop_ent).unwrap();
    assert_eq!((hp0.current, hp0.max), (100.0, 100.0));

    // Rejects NaN and Infinity without mutating health.
    sched.push_vitals_cmd(VitalsCmd::DamageActorHealth {
        entity: prop,
        amount: f32::NAN,
    });
    sched.push_vitals_cmd(VitalsCmd::DamageActorHealth {
        entity: prop,
        amount: f32::INFINITY,
    });
    sched.step_tick();
    assert_eq!(sched.world().get::<ActorHealth>(prop_ent).unwrap().current, 100.0);
    assert_eq!(
        sched
            .outcomes()
            .iter()
            .filter(|o| matches!(
                o,
                SimOutcome::CommandRejected {
                    error: SimError::NonFiniteVitalValue { .. }
                }
            ))
            .count(),
        2
    );

    // Partial damage does not emit HealthZero; lethal damage clamps to 0 and emits HealthZero once.
    sched.push_vitals_cmd(VitalsCmd::DamageActorHealth {
        entity: prop,
        amount: 40.0,
    });
    sched.step_tick();
    assert_eq!(sched.world().get::<ActorHealth>(prop_ent).unwrap().current, 60.0);
    assert!(!sched.outcomes().iter().any(|o| matches!(o, SimOutcome::HealthZero { .. })));

    sched.push_vitals_cmd(VitalsCmd::DamageActorHealth {
        entity: prop,
        amount: 75.0,
    });
    sched.step_tick();
    assert_eq!(sched.world().get::<ActorHealth>(prop_ent).unwrap().current, 0.0);
    assert!(sched.outcomes().iter().any(|o| matches!(
        o,
        SimOutcome::HealthZero { entity } if *entity == prop
    )));

    // Damaging an already-zero prop does not re-emit HealthZero.
    sched.push_vitals_cmd(VitalsCmd::DamageActorHealth {
        entity: prop,
        amount: 10.0,
    });
    sched.step_tick();
    assert!(!sched.outcomes().iter().any(|o| matches!(o, SimOutcome::HealthZero { .. })));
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
