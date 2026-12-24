//! Throughput gate for `foreplay-sim`: verifies `>= 10,000 ticks/second` on a representative survival world.

use std::time::Instant;

use bevy_math::Vec3;
use foreplay_abilities::ModifierOp;
use foreplay_sim::{
    ActiveStateEffects, BuildCmd, BuildMaterial, BuildPieceKind, CardinalDir, CraftCmd,
    CraftingQueue, EffectiveStats, InventoryCmd, MeterDef, ModifierCmd, RecipeCatalog,
    RecipeIngredient, SimConfig, SimInventory, SimItemCatalog, SimItemDef, SimRecipe, SimWorld,
    SnapSlot, StatModifier, StatModifierStack, StateEffectDef, StringInterner, SurvivalMeters,
    SurvivalSchema, VitalsCmd,
};

#[test]
fn survival_world_throughput_exceeds_10k_ticks_per_sec() {
    let mut world = SimWorld::new(SimConfig::default());

    let (wood, plank, ingot, bench, recipe_id, bp, hunger, thirst, health, poison, speed) = {
        let mut interner = world.world_mut().resource_mut::<StringInterner>();
        (
            interner.intern_item("wood_log"),
            interner.intern_item("wood_plank"),
            interner.intern_item("iron_ingot"),
            interner.intern_station("workbench"),
            interner.intern_recipe("saw_planks"),
            interner.intern_blueprint("wood_foundation"),
            interner.intern_meter("hunger"),
            interner.intern_meter("thirst"),
            interner.intern_meter("health"),
            interner.intern_effect("mild_poison"),
            interner.intern_stat("move_speed"),
        )
    };

    {
        let mut items = world.world_mut().resource_mut::<SimItemCatalog>();
        for (id, max_stack, weight) in [(wood, 1000, 0.5), (plank, 1000, 0.25), (ingot, 500, 1.0)] {
            items.register(SimItemDef {
                id,
                max_stack,
                weight,
                equip_slot: None,
            });
        }
    }

    {
        let mut recipes = world.world_mut().resource_mut::<RecipeCatalog>();
        recipes.register(SimRecipe {
            id: recipe_id,
            station: Some(bench),
            inputs: vec![RecipeIngredient {
                item: wood,
                quantity: 1,
            }],
            outputs: vec![RecipeIngredient {
                item: plank,
                quantity: 2,
            }],
            duration_ticks: 60,
        });
    }

    {
        let mut schema = world.world_mut().resource_mut::<SurvivalSchema>();
        schema.register_meter(MeterDef {
            id: health,
            min: 0.0,
            max: 100.0,
            initial: 100.0,
            rate_per_sec: 0.1,
            low_threshold: Some(20.0),
            high_threshold: None,
        });
        schema.register_meter(MeterDef {
            id: hunger,
            min: 0.0,
            max: 100.0,
            initial: 90.0,
            rate_per_sec: -0.25,
            low_threshold: Some(15.0),
            high_threshold: None,
        });
        schema.register_meter(MeterDef {
            id: thirst,
            min: 0.0,
            max: 100.0,
            initial: 85.0,
            rate_per_sec: -0.4,
            low_threshold: Some(15.0),
            high_threshold: None,
        });
        schema.register_effect(StateEffectDef {
            id: poison,
            duration_secs: 5.0,
            pulse_interval_secs: Some(1.0),
            pulse_meter: Some(health),
            pulse_delta: -0.5,
            cancels: vec![],
            successor: None,
        });
    }

    let schema_clone = world.world().resource::<SurvivalSchema>().clone();

    // 1 player with inventory, survival meters, active effects, and stat modifiers.
    let mut player_stats = StatModifierStack::new();
    player_stats.set_base(speed, 6.0);
    let player = world.spawn_sim_entity((
        SimInventory::new(64, 50_000.0),
        SurvivalMeters::from_schema(&schema_clone),
        ActiveStateEffects::default(),
        player_stats,
        EffectiveStats::default(),
    ));
    world.push_inventory_cmd(InventoryCmd::Add {
        entity: player,
        item: wood,
        quantity: 20_000,
    });
    world.push_vitals_cmd(VitalsCmd::ApplyEffect {
        entity: player,
        effect: poison,
    });

    // 16 storage chests.
    let mut chests = Vec::with_capacity(16);
    for i in 0..16 {
        let chest = world.spawn_sim_entity(SimInventory::new(24, 5_000.0));
        world.push_inventory_cmd(InventoryCmd::Add {
            entity: chest,
            item: ingot,
            quantity: 20 + i,
        });
        chests.push(chest);
    }

    // 8 active crafting stations.
    let mut stations = Vec::with_capacity(8);
    for _ in 0..8 {
        let st = world.spawn_sim_entity(CraftingQueue::bench(bench));
        stations.push(st);
    }

    // 32 placed build pieces (4x8 grounded foundation pad).
    for x in 0..8 {
        for z in 0..4 {
            world.push_build_cmd(BuildCmd::Place {
                actor: player,
                blueprint: bp,
                kind: BuildPieceKind::Foundation,
                material: BuildMaterial::Wood,
                slot: SnapSlot::floor(x, 0, z),
                facing: CardinalDir::North,
                is_grounded: true,
                world_pos: Vec3::new((x as f32) * 4.0, 0.0, (z as f32) * 4.0),
            });
        }
    }

    world.step_tick();
    for &st in &stations {
        world.push_craft_cmd(CraftCmd::Enqueue {
            station: st,
            actor: player,
            recipe: recipe_id,
            batches: 5,
        });
    }

    // Warm up 120 ticks.
    world.step_n(120);

    // Measure 12,000 ticks with periodic inventory, crafting, modifier, and vitals commands.
    let total_ticks: u64 = 12_000;
    let start = Instant::now();
    for t in 0..total_ticks {
        if t % 240 == 0 {
            let chest = chests[((t / 240) as usize) % chests.len()];
            world.push_inventory_cmd(InventoryCmd::Transfer {
                from: player,
                to: chest,
                item: plank,
                quantity: 1,
            });
            world.push_vitals_cmd(VitalsCmd::DrinkWater {
                entity: player,
                meter: thirst,
                hydration_gain: 5.0,
                dirty_chance: 0.1,
                dirty_effect: poison,
            });
        }
        if t % 600 == 0 {
            let st = stations[((t / 600) as usize) % stations.len()];
            world.push_craft_cmd(CraftCmd::Enqueue {
                station: st,
                actor: player,
                recipe: recipe_id,
                batches: 2,
            });
            world.push_modifier_cmd(ModifierCmd::AddModifier {
                entity: player,
                modifier: StatModifier {
                    source_id: 99,
                    stat: speed,
                    op: ModifierOp::Add,
                    magnitude: 0.1,
                },
            });
            world.push_modifier_cmd(ModifierCmd::RemoveSource {
                entity: player,
                source_id: 99,
            });
        }
        world.step_tick();
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64().max(1e-9);
    let ticks_per_sec = (total_ticks as f64) / secs;
    let us_per_tick = (secs * 1_000_000.0) / (total_ticks as f64);
    let digest = world.digest();

    println!(
        "foreplay-sim throughput: {total_ticks} ticks in {:.3}s => {:.1} ticks/s ({:.2} us/tick), digest=0x{digest:016x}",
        secs, ticks_per_sec, us_per_tick
    );

    assert!(
        ticks_per_sec >= 10_000.0,
        "expected >= 10,000 ticks/s, measured {ticks_per_sec:.1} ticks/s ({us_per_tick:.2} us/tick)"
    );
}
