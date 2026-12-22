//! Wave 14 (Lane 14D) Convergence Performance & Determinism Gate for `foreplay-sim`.
//!
//! Measures headless throughput (`>= 10,000 ticks/s`) and bit-exact FNV-1a determinism across all
//! six `foreplay-sim` domains:
//! 1. `SimWorld` (survival vitals, inventory, crafting, building snap math, stat modifiers)
//! 2. `combat_defense` (melee/ranged combat windows, guard/block/parry, armor/crit resolution)
//! 3. `narrative_orchestrator` (multi-beat episodes, timed choice windows, visit branches, effects)
//! 4. `social_economy` (8 Hz AI perception, vendor restock/trade, faction standings, world digest)
//! 5. `living_world` (50,000-tick micro cadence + 4-month analytical macro skip)
//! 6. `large_battle` (`InstantActionMatch` with 64 units, command posts, and vehicles)

use std::collections::BTreeMap;
use std::time::Instant;

use bevy_ecs::prelude::World;
use bevy_math::Vec3;
use foreplay_abilities::ModifierOp;
use foreplay_sim::combat_defense::{
    CombatAttributes, DefenseAttributes, DefenseState, FireMode, MeleeAttackKind,
    WeaponCombatState, WeaponSpec, resolve_attack_hit,
};
use foreplay_sim::large_battle::{
    BattleTheatre, FactionId as BattleFactionId, InstantActionMatch, MatchConfig, UnitClass,
    VehicleKind,
};
use foreplay_sim::living_world::{
    BiomeEcology, DesEventKind, HOURS_PER_FOUR_MONTHS, IdentityFidelity, LivingWorldSim,
    Tier0Cohort,
};
use foreplay_sim::narrative_orchestrator::{
    BeatChoice, BeatDef, BeatId, ChoiceId, DialogueId, EpisodeDef, EpisodeId, FlagId, GestureId,
    NarrativeEffect, NarrativeGate, NarrativeOrchestrator, QuestId, SpeakerId, TimedChoiceWindow,
    VisitBranch,
};
use foreplay_sim::social_economy::{
    AffiliationStanding, DialogueSession, FactionId as SocialFactionId, FactionMatrix,
    PERCEPTION_CADENCE_TICKS, PerceptionConfig, PerceptionMemory, PerceptionStimulus, QuestJournal,
    ResaleRounding, StimulusKind, VendorId, VendorInventory, VendorStockEntry, Wallet,
    compute_social_economy_digest, execute_buy, step_perception_8hz, step_vendor_restock,
};
use foreplay_sim::{
    ActiveStateEffects, BuildCmd, BuildMaterial, BuildPieceKind, CardinalDir, CraftCmd,
    CraftingQueue, EffectiveStats, InventoryCmd, ItemId, MeterDef, ModifierCmd, RecipeCatalog,
    RecipeIngredient, SimConfig, SimHasher, SimInventory, SimItemCatalog, SimItemDef, SimRecipe,
    SimRng, SimWorld, SnapSlot, StableSimId, StatModifier, StatModifierStack, StateEffectDef,
    StringInterner, SurvivalMeters, SurvivalSchema, VitalsCmd,
};

const MIN_TICKS_PER_SEC: f64 = 10_000.0;

#[derive(Clone, Debug)]
struct PerfReceipt {
    domain: &'static str,
    scenario: &'static str,
    ticks: u64,
    elapsed_secs: f64,
    ticks_per_sec: f64,
    us_per_tick: f64,
    digest: u64,
    deterministic: bool,
    notes: String,
}

impl PerfReceipt {
    fn from_timing(
        domain: &'static str,
        scenario: &'static str,
        ticks: u64,
        elapsed_secs: f64,
        digest: u64,
        deterministic: bool,
        notes: impl Into<String>,
    ) -> Self {
        let secs = elapsed_secs.max(1e-9);
        let ticks_per_sec = (ticks as f64) / secs;
        let us_per_tick = (secs * 1_000_000.0) / (ticks as f64);
        Self {
            domain,
            scenario,
            ticks,
            elapsed_secs: secs,
            ticks_per_sec,
            us_per_tick,
            digest,
            deterministic,
            notes: notes.into(),
        }
    }
}

// ============================================================================
// 1. SimWorld (Survival, Inventory, Crafting, Modifiers, Building)
// ============================================================================

fn run_sim_world_once(total_ticks: u64) -> (f64, u64) {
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

    let mut stations = Vec::with_capacity(8);
    for _ in 0..8 {
        stations.push(world.spawn_sim_entity(CraftingQueue::bench(bench)));
    }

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
    world.step_n(120);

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
    let elapsed = start.elapsed().as_secs_f64();
    let digest = world.digest();
    (elapsed, digest)
}

fn bench_sim_world() -> PerfReceipt {
    const TICKS: u64 = 12_000;
    let (elapsed, digest_a) = run_sim_world_once(TICKS);
    let (_, digest_b) = run_sim_world_once(TICKS);
    let deterministic = digest_a == digest_b && digest_a != 0;
    PerfReceipt::from_timing(
        "SimWorld",
        "12k ticks (vitals/inv/craft/mod/build)",
        TICKS,
        elapsed,
        digest_a,
        deterministic,
        "1 player, 16 chests, 8 benches, 32 build pieces",
    )
}

// ============================================================================
// 2. combat_defense (Melee/Ranged + Guard/Block/Parry + Hit Resolution)
// ============================================================================

fn run_combat_defense_once(total_ticks: u64) -> (f64, u64) {
    let sword = WeaponSpec::melee(1, MeleeAttackKind::Medium, CombatAttributes::default());
    let rifle = WeaponSpec::ranged(
        2,
        FireMode::Automatic,
        CombatAttributes {
            base_damage: 18.0,
            stamina_cost: 2.0,
            crit_chance: 0.2,
            crit_multiplier: 1.75,
            armor_penetration: 10.0,
            stun_damage: 8.0,
            time_between_attacks_ticks: 12,
            ..CombatAttributes::default()
        },
        30,
        120,
    );
    let def_attrs = DefenseAttributes::default();

    let mut melee_state = WeaponCombatState::for_weapon(&sword, 0);
    let mut ranged_state = WeaponCombatState::for_weapon(&rifle, 600);
    let mut defender = DefenseState::new(100.0, def_attrs.max_poise);
    let mut attacker_stamina = 100.0_f64;
    let mut rng = SimRng::new(0xc0ba_7000_0000_0001);

    let mut total_damage = 0.0_f64;
    let mut hit_count: u64 = 0;

    let start = Instant::now();
    for t in 1..=total_ticks {
        attacker_stamina = (attacker_stamina + 0.35).min(100.0);
        defender.stamina = (defender.stamina + 0.25).min(defender.max_stamina);

        if t % 90 == 1 {
            let _ = defender.raise_guard(&def_attrs, t);
        } else if t % 90 == 45 {
            defender.lower_guard();
        }

        if melee_state
            .try_start_attack(&sword, &mut attacker_stamina)
            .is_ok()
        {
            let outcome = resolve_attack_hit(
                &sword.attributes,
                35.0,
                &mut defender,
                &def_attrs,
                t,
                rng.next_f64(),
            );
            total_damage += outcome.final_damage;
            hit_count += 1;
        }

        if ranged_state.ammo_in_mag == 0 && ranged_state.reload_remaining_ticks == 0 {
            if ranged_state.reserve_ammo == 0 {
                ranged_state.reserve_ammo = 600;
            }
            let _ = ranged_state.try_reload(&rifle);
        } else if ranged_state
            .try_start_attack(&rifle, &mut attacker_stamina)
            .is_ok()
        {
            let outcome = resolve_attack_hit(
                &rifle.attributes,
                25.0,
                &mut defender,
                &def_attrs,
                t,
                rng.next_f64(),
            );
            total_damage += outcome.final_damage;
            hit_count += 1;
        }

        melee_state.step_tick(&sword);
        ranged_state.step_tick(&rifle);
        defender.step_tick(&def_attrs);
    }
    let elapsed = start.elapsed().as_secs_f64();

    let mut h = SimHasher::new();
    h.write_u64(total_ticks);
    h.write_u64(hit_count);
    h.write_f64(total_damage);
    h.write_f64(attacker_stamina);
    h.write_f64(defender.stamina);
    h.write_f64(defender.poise);
    h.write_u32(melee_state.cooldown_remaining_ticks);
    h.write_u32(ranged_state.ammo_in_mag);
    h.write_u32(ranged_state.reserve_ammo);
    h.write_u64(rng.state());
    (elapsed, h.finish())
}

fn bench_combat_defense() -> PerfReceipt {
    const TICKS: u64 = 12_000;
    let (elapsed, digest_a) = run_combat_defense_once(TICKS);
    let (_, digest_b) = run_combat_defense_once(TICKS);
    let deterministic = digest_a == digest_b && digest_a != 0;
    PerfReceipt::from_timing(
        "combat_defense",
        "12k ticks (melee+ranged+guard/parry)",
        TICKS,
        elapsed,
        digest_a,
        deterministic,
        "attack windows, reloads, crit/armor/parry",
    )
}

// ============================================================================
// 3. narrative_orchestrator (Multi-beat + Timed Choice + Visit Branching)
// ============================================================================

fn build_sample_episode() -> EpisodeDef {
    const EP_HARBOR: EpisodeId = EpisodeId(1);
    const BEAT_INTRO: BeatId = BeatId(10);
    const BEAT_CHOICE: BeatId = BeatId(11);
    const BEAT_TRUSTED: BeatId = BeatId(12);
    const BEAT_SILENT: BeatId = BeatId(13);
    const BEAT_REVISIT: BeatId = BeatId(14);

    let mut beats = BTreeMap::new();
    beats.insert(
        BEAT_INTRO,
        BeatDef {
            id: BEAT_INTRO,
            speaker: SpeakerId(100),
            gesture: Some(GestureId(200)),
            line_key: 1001,
            auto_next: Some(BEAT_CHOICE),
            visit_branches: vec![VisitBranch {
                min_visits: 2,
                target_beat: BEAT_REVISIT,
            }],
            choices: Vec::new(),
            timed_window: None,
            on_enter_effects: vec![NarrativeEffect::SetFlag {
                flag: FlagId(300),
                value: true,
            }],
        },
    );
    beats.insert(
        BEAT_CHOICE,
        BeatDef {
            id: BEAT_CHOICE,
            speaker: SpeakerId(100),
            gesture: Some(GestureId(201)),
            line_key: 1002,
            auto_next: None,
            visit_branches: Vec::new(),
            choices: vec![
                BeatChoice {
                    id: ChoiceId(1),
                    label_key: 2001,
                    gate: NarrativeGate::default(),
                    next_beat: Some(BEAT_TRUSTED),
                    effects: vec![
                        NarrativeEffect::SetFlag {
                            flag: FlagId(301),
                            value: true,
                        },
                        NarrativeEffect::AdvanceQuest {
                            quest: QuestId(400),
                            stage: 1,
                        },
                    ],
                },
                BeatChoice {
                    id: ChoiceId(2),
                    label_key: 2002,
                    gate: NarrativeGate::default(),
                    next_beat: Some(BEAT_SILENT),
                    effects: vec![NarrativeEffect::DialogueHandoff {
                        dialogue: DialogueId(500),
                        speaker: SpeakerId(101),
                    }],
                },
            ],
            timed_window: Some(TimedChoiceWindow {
                duration_ticks: 60,
                timeout_choice: ChoiceId(2),
            }),
            on_enter_effects: Vec::new(),
        },
    );
    beats.insert(
        BEAT_TRUSTED,
        BeatDef {
            id: BEAT_TRUSTED,
            speaker: SpeakerId(101),
            gesture: None,
            line_key: 1003,
            auto_next: None,
            visit_branches: Vec::new(),
            choices: Vec::new(),
            timed_window: None,
            on_enter_effects: Vec::new(),
        },
    );
    beats.insert(
        BEAT_SILENT,
        BeatDef {
            id: BEAT_SILENT,
            speaker: SpeakerId(101),
            gesture: None,
            line_key: 1004,
            auto_next: None,
            visit_branches: Vec::new(),
            choices: Vec::new(),
            timed_window: None,
            on_enter_effects: Vec::new(),
        },
    );
    beats.insert(
        BEAT_REVISIT,
        BeatDef {
            id: BEAT_REVISIT,
            speaker: SpeakerId(100),
            gesture: Some(GestureId(201)),
            line_key: 1005,
            auto_next: Some(BEAT_CHOICE),
            visit_branches: Vec::new(),
            choices: Vec::new(),
            timed_window: None,
            on_enter_effects: Vec::new(),
        },
    );

    EpisodeDef {
        id: EP_HARBOR,
        entry_beat: BEAT_INTRO,
        gate: NarrativeGate::default(),
        visit_branches: Vec::new(),
        beats,
    }
}

fn run_narrative_once(total_ticks: u64) -> (f64, u64) {
    let mut orchestrator = NarrativeOrchestrator::new();
    orchestrator.register_episode(build_sample_episode());

    let start = Instant::now();
    for t in 0..total_ticks {
        if t % 120 == 0 {
            let _ = orchestrator.start_episode(EpisodeId(1));
        } else if t % 120 == 10 {
            let _ = orchestrator.advance_beat();
        } else if t % 120 == 30 && (t / 120) % 2 == 0 {
            let _ = orchestrator.select_choice(ChoiceId(1));
        } else if t % 120 == 100 {
            let _ = orchestrator.advance_beat();
        }
        orchestrator.step_tick();
    }
    let elapsed = start.elapsed().as_secs_f64();
    let digest = orchestrator.state_digest();
    (elapsed, digest)
}

fn bench_narrative_orchestrator() -> PerfReceipt {
    const TICKS: u64 = 12_000;
    let (elapsed, digest_a) = run_narrative_once(TICKS);
    let (_, digest_b) = run_narrative_once(TICKS);
    let deterministic = digest_a == digest_b && digest_a != 0;
    PerfReceipt::from_timing(
        "narrative_orchestrator",
        "12k ticks (beats/timers/choices/flags)",
        TICKS,
        elapsed,
        digest_a,
        deterministic,
        "100 episode cycles, timed fallbacks + branches",
    )
}

// ============================================================================
// 4. social_economy (8 Hz Perception + Vendor Restock & Trade)
// ============================================================================

fn run_social_economy_once(total_ticks: u64) -> (f64, u64) {
    let mut factions = FactionMatrix::new();
    let guard_faction = SocialFactionId(1);
    let bandit_faction = SocialFactionId(2);
    factions.set_standing_symmetric(guard_faction, bandit_faction, AffiliationStanding::Hostile);

    let mut item_catalog = SimItemCatalog::new();
    item_catalog.register(SimItemDef {
        id: ItemId(1),
        max_stack: 500,
        weight: 0.5,
        equip_slot: None,
    });
    item_catalog.register(SimItemDef {
        id: ItemId(2),
        max_stack: 500,
        weight: 1.0,
        equip_slot: None,
    });

    let config = PerceptionConfig::default();
    let mut observers: Vec<(StableSimId, PerceptionMemory)> = (0..8u64)
        .map(|i| {
            let pos = [(i as f32) * 2.0, 0.0, 0.0];
            (
                StableSimId(100 + i),
                PerceptionMemory::new(pos, [0.0, 0.0, 1.0], guard_faction),
            )
        })
        .collect();

    let mut vendors: Vec<(StableSimId, VendorInventory)> = (0..4u32)
        .map(|v| {
            let mut vendor =
                VendorInventory::new(VendorId(v + 1), 10_000, 5_000, ResaleRounding::HalfUp);
            vendor.add_stock_entry(VendorStockEntry {
                item: ItemId(1),
                unit_buy_price: 15,
                quantity: 20,
                max_stock: 20,
                restock_amount: 2,
                restock_interval_ticks: 120,
                ticks_until_restock: 0,
            });
            vendor.add_stock_entry(VendorStockEntry {
                item: ItemId(2),
                unit_buy_price: 40,
                quantity: 10,
                max_stock: 10,
                restock_amount: 1,
                restock_interval_ticks: 240,
                ticks_until_restock: 0,
            });
            (StableSimId(200 + u64::from(v)), vendor)
        })
        .collect();

    let mut player_wallet = Wallet::new(100_000);
    let mut player_inv = SimInventory::new(64, 50_000.0);

    let start = Instant::now();
    for t in 1..=total_ticks {
        if t % PERCEPTION_CADENCE_TICKS == 0 {
            let phase = (t / PERCEPTION_CADENCE_TICKS) % 8;
            for (idx, (obs_id, mem)) in observers.iter_mut().enumerate() {
                if phase < 4 {
                    mem.push_stimulus(PerceptionStimulus {
                        target: StableSimId(900 + (idx as u64 % 3)),
                        target_faction: bandit_faction,
                        position: [(idx as f32) * 2.0, 0.0, 8.0 + (phase as f32)],
                        kind: StimulusKind::Sight {
                            occluded: phase == 3,
                        },
                    });
                } else if phase == 5 {
                    mem.push_stimulus(PerceptionStimulus {
                        target: StableSimId(900),
                        target_faction: bandit_faction,
                        position: [(idx as f32) * 2.0, 0.0, -4.0],
                        kind: StimulusKind::Sound { loudness: 1.2 },
                    });
                }
                let _ = step_perception_8hz(t, *obs_id, &config, mem, &factions);
            }
        }

        if t % 120 == 0 {
            let v_idx = ((t / 120) as usize) % vendors.len();
            let _ = execute_buy(
                &mut vendors[v_idx].1,
                &mut player_wallet,
                &mut player_inv,
                &item_catalog,
                ItemId(1),
                1,
            );
        }

        for (_, vendor) in &mut vendors {
            let _ = step_vendor_restock(vendor, 1);
        }
    }
    let elapsed = start.elapsed().as_secs_f64();

    let mut world = World::new();
    world.insert_resource(factions);
    world.spawn((
        StableSimId(1),
        player_wallet,
        QuestJournal::new(),
        DialogueSession::new(),
    ));
    for (id, mem) in observers {
        world.spawn((id, mem));
    }
    for (id, vendor) in vendors {
        world.spawn((id, vendor));
    }
    let digest = compute_social_economy_digest(&mut world);
    (elapsed, digest)
}

fn bench_social_economy() -> PerfReceipt {
    const TICKS: u64 = 12_000;
    let (elapsed, digest_a) = run_social_economy_once(TICKS);
    let (_, digest_b) = run_social_economy_once(TICKS);
    let deterministic = digest_a == digest_b && digest_a != 0;
    PerfReceipt::from_timing(
        "social_economy",
        "12k ticks (8 Hz perception + restock)",
        TICKS,
        elapsed,
        digest_a,
        deterministic,
        "8 observers @ 8 Hz, 4 vendors + periodic buys",
    )
}

// ============================================================================
// 5. living_world (50,000 Micro Ticks + 4-Month Macro Skip)
// ============================================================================

fn run_living_world_once(micro_ticks: u64) -> (f64, f64, u64) {
    let mut sim = LivingWorldSim::new(
        0xbeac_0000_0001_0001,
        IdentityFidelity::PromotedLineages {
            max_dna_records: 64,
        },
        512,
    );
    for b in 0..8u32 {
        sim.register_biome(BiomeEcology::temperate_default(b));
        sim.identity_mut()
            .register_cohort(Tier0Cohort::new(b, b, b % 4, 100, 1_000, 120));
    }
    for h in (24..=HOURS_PER_FOUR_MONTHS).step_by(120) {
        sim.schedule_des_event(
            h,
            DesEventKind::CohortBirthWave {
                cohort_id: (h as u32) % 8,
                count: 2,
            },
        );
    }

    let start_micro = Instant::now();
    for _ in 0..micro_ticks {
        let _ = sim.step_micro_ticks(1);
    }
    let micro_elapsed = start_micro.elapsed().as_secs_f64();

    let start_skip = Instant::now();
    sim.skip_hours(HOURS_PER_FOUR_MONTHS);
    let skip_elapsed = start_skip.elapsed().as_secs_f64();

    let digest = sim.digest();
    (micro_elapsed, skip_elapsed, digest)
}

fn bench_living_world() -> PerfReceipt {
    const MICRO_TICKS: u64 = 50_000;
    let (micro_elapsed, skip_elapsed, digest_a) = run_living_world_once(MICRO_TICKS);
    let (_, _, digest_b) = run_living_world_once(MICRO_TICKS);
    let deterministic = digest_a == digest_b && digest_a != 0;
    let total_elapsed = micro_elapsed + skip_elapsed;
    PerfReceipt::from_timing(
        "living_world",
        "50k micro ticks + 4-month (2880h) skip",
        MICRO_TICKS,
        total_elapsed,
        digest_a,
        deterministic,
        format!(
            "8 biomes/cohorts; micro={:.2}ms, 4mo_skip={:.2}ms",
            micro_elapsed * 1_000.0,
            skip_elapsed * 1_000.0
        ),
    )
}

// ============================================================================
// 6. large_battle (InstantActionMatch — 64 Units, 6,000 Ticks)
// ============================================================================

fn run_large_battle_once(total_ticks: u64) -> (f64, u64, u64) {
    let mut m = InstantActionMatch::new(MatchConfig {
        hz: 120,
        rng_seed: 0x14d0_0000_0000_0064,
        tickets_per_faction: 10_000,
        bleed_tickets_per_sec_per_excess_post: 1.5,
        respawn_delay_ticks: 240,
        vehicle_mount_radius: 12.0,
        theatre: BattleTheatre::GroundConquest,
    });

    m.add_command_post(
        "CP_North",
        Vec3::new(0.0, 0.0, -80.0),
        18.0,
        Some(BattleFactionId::Helios),
    );
    m.add_command_post("CP_MidWest", Vec3::new(-40.0, 0.0, 0.0), 18.0, None);
    m.add_command_post("CP_MidEast", Vec3::new(40.0, 0.0, 0.0), 18.0, None);
    m.add_command_post(
        "CP_South",
        Vec3::new(0.0, 0.0, 80.0),
        18.0,
        Some(BattleFactionId::Umbra),
    );

    let classes = [
        UnitClass::Vanguard,
        UnitClass::HeavyOrdnance,
        UnitClass::ScoutSniper,
        UnitClass::FieldEngineer,
    ];
    for i in 0..32u32 {
        let class = classes[(i as usize) % classes.len()];
        let x = ((i % 8) as f32 - 3.5) * 8.0;
        let z_h = -70.0 + ((i / 8) as f32) * 5.0;
        let z_u = 70.0 - ((i / 8) as f32) * 5.0;
        m.spawn_unit(BattleFactionId::Helios, class, Vec3::new(x, 0.0, z_h));
        m.spawn_unit(BattleFactionId::Umbra, class, Vec3::new(x, 0.0, z_u));
    }

    m.spawn_vehicle(
        VehicleKind::HoverTank,
        Some(BattleFactionId::Helios),
        Vec3::new(-12.0, 0.0, -65.0),
        false,
    );
    m.spawn_vehicle(
        VehicleKind::HoverTank,
        Some(BattleFactionId::Umbra),
        Vec3::new(12.0, 0.0, 65.0),
        false,
    );

    assert_eq!(m.units.len(), 64, "expected exactly 64 battle units");

    let start = Instant::now();
    m.step_n(total_ticks);
    let elapsed = start.elapsed().as_secs_f64();
    let digest = m.state_digest();
    (elapsed, digest, m.tick)
}

fn bench_large_battle() -> PerfReceipt {
    const TICKS: u64 = 6_000;
    let (elapsed, digest_a, executed_ticks) = run_large_battle_once(TICKS);
    let (_, digest_b, _) = run_large_battle_once(TICKS);
    assert_eq!(
        executed_ticks, TICKS,
        "large_battle match terminated early at tick {executed_ticks}/{TICKS}"
    );
    let deterministic = digest_a == digest_b && digest_a != 0;
    PerfReceipt::from_timing(
        "large_battle",
        "6k ticks (64 units, 4 CPs, 2 tanks)",
        TICKS,
        elapsed,
        digest_a,
        deterministic,
        "32v32 InstantActionMatch",
    )
}

// ============================================================================
// Unified Convergence Performance Gate & Receipt Printer
// ============================================================================

fn print_receipt_table(receipts: &[PerfReceipt]) {
    println!();
    println!("=== foreplay-sim Convergence Performance & Determinism Gate Receipt ===");
    println!(
        "{:<24} | {:>8} | {:>12} | {:>9} | {:<18} | {:<4} | Notes",
        "Domain", "Ticks", "Ticks/sec", "us/tick", "FNV-1a Digest", "Det"
    );
    println!("{}", "-".repeat(120));
    for r in receipts {
        println!(
            "{:<24} | {:>8} | {:>12.1} | {:>9.2} | 0x{:016x} | {:<4} | {}",
            r.domain,
            r.ticks,
            r.ticks_per_sec,
            r.us_per_tick,
            r.digest,
            if r.deterministic { "PASS" } else { "FAIL" },
            r.notes,
        );
    }
    println!("{}", "-".repeat(120));
    let min_tps = receipts
        .iter()
        .map(|r| r.ticks_per_sec)
        .fold(f64::INFINITY, f64::min);
    let total_ticks: u64 = receipts.iter().map(|r| r.ticks).sum();
    let total_secs: f64 = receipts.iter().map(|r| r.elapsed_secs).sum();
    println!(
        "Gate: >= {MIN_TICKS_PER_SEC:.0} ticks/s per domain | Min observed: {min_tps:.1} ticks/s | Total: {total_ticks} ticks in {total_secs:.3}s"
    );
    println!();
}

#[test]
fn convergence_perf_gate_all_domains() {
    let receipts = vec![
        bench_sim_world(),
        bench_combat_defense(),
        bench_narrative_orchestrator(),
        bench_social_economy(),
        bench_living_world(),
        bench_large_battle(),
    ];

    print_receipt_table(&receipts);

    for r in &receipts {
        assert!(
            r.deterministic,
            "domain '{}' ({}) failed bit-exact determinism check (digest=0x{:016x})",
            r.domain, r.scenario, r.digest
        );
        assert!(
            r.ticks_per_sec >= MIN_TICKS_PER_SEC,
            "domain '{}' ({}) measured {:.1} ticks/s ({:.2} us/tick), below {:.0} ticks/s gate",
            r.domain,
            r.scenario,
            r.ticks_per_sec,
            r.us_per_tick,
            MIN_TICKS_PER_SEC
        );
    }
}
