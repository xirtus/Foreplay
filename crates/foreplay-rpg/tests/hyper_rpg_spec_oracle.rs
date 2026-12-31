// SPDX-License-Identifier: MPL-2.0
//! Hyper Wave 3 (`W3-S2`) RPG Spec-Oracle & Kintsugi Adversarial Verification Suite.
//!
//! Verifies all closed gaps `W3-G6..W3-G10` across `inventory`, `building_survival`,
//! `perks_upgrades`, `crafting`, `loot`, and `progression` (`AC_PS_LevelManager`),
//! enforces bit-exact `OracleTrace` determinism & 0-ULP canonical JSON round-trips via
//! `foreplay_ir::oracle_trace::verify_sheet_determinism_and_finiteness`, and measures
//! `--release` throughput.

use std::collections::BTreeMap;
use std::time::Instant;

use foreplay_abilities::{
    AbilityFrameData, AbilitySystemComponent, AttributeModifier, AttributeSet, EffectDuration,
    GameplayAbilitySpec, GameplayEffect, GameplayTagContainer, ModifierOp,
};
use foreplay_ir::oracle_trace::{
    OracleFrame, OracleTolerance, OracleTrace, SpecSheetHarness, diff_traces,
    verify_sheet_determinism_and_finiteness,
};
use foreplay_rpg::building_survival::{
    BuildingSurvivalError, BuybackEntry, DynamicVendorShop, FactionStandingMatrix,
    FastTravelBeacon, FastTravelNetwork, TravelContext, VendorStockEntry,
};
use foreplay_rpg::crafting::{CraftingRecipe, CraftingRegistry, RecipeIngredient};
use foreplay_rpg::inventory::{EquipSlot, EquipmentSlots, Inventory, ItemStack};
use foreplay_rpg::loot::{LootEntry, LootTable, sanitize_spawn_chance};
use foreplay_rpg::perks_upgrades::{
    GearAttributeMapping, GearUpgradeTable, NonlinearCurveParams, PerkDefinition, PerkRegistry,
    PerkSlotColor, PerkSocket, PerkUpgradeError, SynthesizedPerkLoadout, UpgradeCurveStats,
    UpgradeMaterialCost, UpgradeTierSpec, UpgradeableItem,
};
use foreplay_rpg::progression::{
    HYPER_CHARACTER_SKILL_TAG, HYPER_INTERVAL_COUNT, HYPER_MAX_LEVEL, HYPER_SKILL_TRACK_COUNT,
    HYPER_SKILL_TRACKS, HYPER_XP_CURVE_THRESHOLDS, HyperSkillTrack, LevelError, LevelManager,
    PointPoolKind, compute_hyper_xp_thresholds,
};
use foreplay_rpg::{ItemCatalog, ItemCategory, ItemDef, ItemRarity, RpgError, SaveLedger};

fn oracle_catalog() -> ItemCatalog {
    let mut catalog = ItemCatalog::new();
    let add = |cat: &mut ItemCatalog,
               id: &str,
               category: ItemCategory,
               rarity: ItemRarity,
               max_stack: u32,
               weight: f64,
               equip_slot: Option<EquipSlot>,
               atk_bonus: Option<f64>,
               ability_id: Option<&str>| {
        let equip_effects = atk_bonus
            .map(|mag| {
                vec![GameplayEffect {
                    id: format!("{id}_fx"),
                    duration: EffectDuration::Infinite,
                    period_ticks: None,
                    modifiers: vec![AttributeModifier {
                        attribute: "AttackPower".into(),
                        op: ModifierOp::Add,
                        magnitude: mag,
                    }],
                    granted_tags: GameplayTagContainer::from_strs(&[&format!("Gear.{id}")]),
                    max_stacks: 1,
                }]
            })
            .unwrap_or_default();
        let granted_ability = ability_id.map(|ab| GameplayAbilitySpec {
            id: ab.into(),
            ability_level: 1,
            ability_tags: GameplayTagContainer::from_strs(&["Ability.Melee"]),
            activation_required_tags: GameplayTagContainer::new(),
            activation_blocked_tags: GameplayTagContainer::new(),
            cancel_abilities_with_tags: GameplayTagContainer::new(),
            cooldown_ticks: 6,
            cooldown_tags: GameplayTagContainer::new(),
            costs: vec![],
            frame_data: AbilityFrameData::default(),
            on_activate_effects: vec![],
            event_triggers: vec![],
            effect_containers: BTreeMap::new(),
        });
        cat.register(ItemDef {
            id: id.into(),
            name: id.into(),
            category,
            rarity,
            max_stack,
            weight,
            equip_slot,
            equip_effects,
            granted_ability,
        });
    };

    add(
        &mut catalog,
        "heavy_greatsword",
        ItemCategory::Weapon,
        ItemRarity::Epic,
        1,
        15.0,
        Some(EquipSlot::MainHand),
        Some(40.0),
        Some("heavy_cleave"),
    );
    add(
        &mut catalog,
        "light_dagger",
        ItemCategory::Weapon,
        ItemRarity::Rare,
        1,
        2.0,
        Some(EquipSlot::MainHand),
        Some(12.0),
        Some("quick_stab"),
    );
    add(
        &mut catalog,
        "potion_red",
        ItemCategory::Consumable,
        ItemRarity::Common,
        5,
        0.5,
        Some(EquipSlot::Consumable1),
        None,
        None,
    );
    add(
        &mut catalog,
        "potion_blue",
        ItemCategory::Consumable,
        ItemRarity::Uncommon,
        5,
        0.5,
        Some(EquipSlot::Consumable1),
        None,
        None,
    );
    add(
        &mut catalog,
        "wood_plank",
        ItemCategory::Material,
        ItemRarity::Common,
        50,
        0.5,
        None,
        None,
        None,
    );
    add(
        &mut catalog,
        "upgrade_stone",
        ItemCategory::Material,
        ItemRarity::Uncommon,
        99,
        0.2,
        None,
        None,
        None,
    );
    add(
        &mut catalog,
        "sun_gem",
        ItemCategory::Material,
        ItemRarity::Rare,
        20,
        0.1,
        None,
        None,
        None,
    );
    add(
        &mut catalog,
        "gold_coin",
        ItemCategory::Currency,
        ItemRarity::Common,
        999,
        0.01,
        None,
        None,
        None,
    );
    catalog
}

fn oracle_asc() -> AbilitySystemComponent {
    let mut attrs = AttributeSet::new();
    attrs.define("AttackPower", 10.0, 0.0, 2000.0);
    attrs.define("DefensePower", 5.0, 0.0, 2000.0);
    attrs.define("Poise", 0.0, 0.0, 1000.0);
    AbilitySystemComponent::new(attrs)
}

// ============================================================================
// W3-G6: Atomic EquipmentSlots::equip Swap Rollback
// ============================================================================

#[test]
fn w3_g6_equip_swap_failure_preserves_inventory_equipment_and_gas_atomically() {
    let cat = oracle_catalog();
    let mut inv = Inventory::new(4, 16.0);
    let mut equip = EquipmentSlots::new();
    let mut asc = oracle_asc();

    // Equip heavy_greatsword (15 kg), then fill bag with light_dagger (2 kg) + wood_plank (6 kg).
    inv.add_item("heavy_greatsword", 1, &cat).unwrap();
    equip
        .equip(
            EquipSlot::MainHand,
            "heavy_greatsword",
            &mut inv,
            &mut asc,
            &cat,
        )
        .unwrap();
    inv.add_item("light_dagger", 1, &cat).unwrap();
    inv.add_item("wood_plank", 12, &cat).unwrap(); // 6.0 kg -> total 8.0 kg

    let inv_before = inv.clone();
    let equip_before = equip.clone();
    let inv_digest_before = inv.state_digest();
    let equip_digest_before = equip.state_digest();

    // Swapping light_dagger (2 kg) for heavy_greatsword (15 kg) yields 6 + 15 = 21 kg > 16 kg!
    let err = equip
        .equip(
            EquipSlot::MainHand,
            "light_dagger",
            &mut inv,
            &mut asc,
            &cat,
        )
        .unwrap_err();
    assert!(matches!(err, RpgError::WeightExceeded { .. }));
    assert_eq!(inv, inv_before, "light_dagger must NOT be deleted on swap failure");
    assert_eq!(equip, equip_before);
    assert_eq!(inv.state_digest(), inv_digest_before);
    assert_eq!(equip.state_digest(), equip_digest_before);
    assert_eq!(inv.count("light_dagger"), 1);
    assert_eq!(asc.attributes.current("AttackPower"), Some(50.0));
    assert_eq!(asc.try_activate_slot("MainHand").unwrap(), "heavy_cleave");

    // Slot-full swap failure: 1-slot bag holds a stack of 2x potion_red while potion_blue is equipped.
    let mut tight_inv = Inventory::new(1, 50.0);
    let mut tight_equip = EquipmentSlots::new();
    let mut tight_asc = oracle_asc();
    tight_inv.add_item("potion_blue", 1, &cat).unwrap();
    tight_equip
        .equip(
            EquipSlot::Consumable1,
            "potion_blue",
            &mut tight_inv,
            &mut tight_asc,
            &cat,
        )
        .unwrap();
    tight_inv.add_item("potion_red", 2, &cat).unwrap();
    let tight_before = tight_inv.clone();

    let err_full = tight_equip
        .equip(
            EquipSlot::Consumable1,
            "potion_red",
            &mut tight_inv,
            &mut tight_asc,
            &cat,
        )
        .unwrap_err();
    assert!(matches!(err_full, RpgError::InventoryFull(1)));
    assert_eq!(tight_inv, tight_before);
    assert_eq!(tight_inv.count("potion_red"), 2);
    assert_eq!(
        tight_equip.equipped.get(&EquipSlot::Consumable1).map(String::as_str),
        Some("potion_blue")
    );

    // Exact 1-slot valid swap when stack has qty=1 (removing frees the slot for prev_item).
    tight_inv.remove_item("potion_red", 1).unwrap();
    let swapped = tight_equip
        .equip(
            EquipSlot::Consumable1,
            "potion_red",
            &mut tight_inv,
            &mut tight_asc,
            &cat,
        )
        .unwrap();
    assert_eq!(swapped.as_deref(), Some("potion_blue"));
    assert_eq!(tight_inv.count("potion_blue"), 1);
    assert_eq!(tight_inv.count("potion_red"), 0);
}

// ============================================================================
// W3-G7: Inventory NaN/Negative Weight Guards & Saturating Sums
// ============================================================================

#[test]
fn w3_g7_inventory_rejects_nan_negative_weights_and_saturates_sums() {
    let mut cat = oracle_catalog();
    for (id, bad_w) in [
        ("nan_rock", f64::NAN),
        ("inf_rock", f64::INFINITY),
        ("neginf_rock", f64::NEG_INFINITY),
        ("anti_gravity", -2.5),
    ] {
        cat.register(ItemDef {
            id: id.into(),
            name: id.into(),
            category: ItemCategory::Material,
            rarity: ItemRarity::Common,
            max_stack: 10,
            weight: bad_w,
            equip_slot: None,
            equip_effects: vec![],
            granted_ability: None,
        });
    }

    let mut inv = Inventory::new(10, 100.0);
    for id in ["nan_rock", "inf_rock", "neginf_rock", "anti_gravity"] {
        assert!(
            matches!(
                inv.add_item(id, 1, &cat),
                Err(RpgError::WeightExceeded { .. })
            ),
            "item `{id}` with invalid weight must be rejected"
        );
    }
    assert!(inv.slots.is_empty());

    for bad_max in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        let mut bad_inv = Inventory::new(4, bad_max);
        assert!(
            matches!(
                bad_inv.add_item("wood_plank", 1, &cat),
                Err(RpgError::WeightExceeded { .. })
            ),
            "inventory with max_weight={bad_max} must reject add_item"
        );
        assert!(bad_inv.slots.is_empty());
    }

    // Overflow-safe saturating count() and sort_deterministic().
    let mut overflow_inv = Inventory::new(4, 1e12);
    overflow_inv.slots.push(ItemStack {
        item_id: "wood_plank".into(),
        quantity: u32::MAX - 5,
    });
    overflow_inv.slots.push(ItemStack {
        item_id: "wood_plank".into(),
        quantity: 20,
    });
    assert_eq!(overflow_inv.count("wood_plank"), u32::MAX);

    let mut huge_cat = oracle_catalog();
    huge_cat.register(ItemDef {
        id: "huge_stack".into(),
        name: "Huge Stack".into(),
        category: ItemCategory::Material,
        rarity: ItemRarity::Common,
        max_stack: u32::MAX,
        weight: 0.0,
        equip_slot: None,
        equip_effects: vec![],
        granted_ability: None,
    });
    let mut sort_inv = Inventory::new(4, 100.0);
    sort_inv.slots.push(ItemStack {
        item_id: "huge_stack".into(),
        quantity: u32::MAX - 10,
    });
    sort_inv.slots.push(ItemStack {
        item_id: "huge_stack".into(),
        quantity: 50,
    });
    sort_inv.sort_deterministic(&huge_cat);
    assert_eq!(sort_inv.count("huge_stack"), u32::MAX);
}

// ============================================================================
// W3-G8: Economy/Vendor/Buyback/Reputation/Fast-Travel Numerical Hardening
// ============================================================================

#[test]
fn w3_g8_vendor_scarcity_buyback_ceil_zero_cap_reputation_and_travel_finiteness() {
    let cat = oracle_catalog();
    let mut standings = FactionStandingMatrix::new();
    standings.register_faction("Guild", "Trade Guild", 0);
    standings.register_faction("Rivals", "Rival Syndicate", 0);
    // Inject non-finite relation weights directly (e.g. malformed save payload).
    standings
        .relations
        .insert(("Guild".into(), "Rivals".into()), f64::INFINITY);
    let rep = standings.adjust_reputation("Guild", 100).unwrap();
    assert_eq!(rep.changes.len(), 1, "Inf relation weight must be ignored");
    assert_eq!(standings.standing("Rivals"), Some(0));

    standings
        .relations
        .insert(("Guild".into(), "Rivals".into()), f64::NAN);
    let rep_nan = standings.adjust_reputation("Guild", 50).unwrap();
    assert_eq!(rep_nan.changes.len(), 1, "NaN relation weight must be ignored");
    assert_eq!(standings.standing("Rivals"), Some(0));

    // Scarcity multiplier: NaN elasticity must NOT collapse price to 1; reversed bounds must NOT panic.
    let mut stock = VendorStockEntry::new("wood_plank", 100, 2, 10);
    stock.elasticity = f64::NAN;
    let mult_nan = stock.scarcity_multiplier(0.4, 3.5);
    assert!(mult_nan.is_finite());
    assert!((mult_nan - 1.0).abs() < 1e-9);

    stock.elasticity = 0.65;
    let mult_reversed = stock.scarcity_multiplier(3.5, 0.4);
    assert!(mult_reversed.is_finite());
    assert!((0.4..=3.5).contains(&mult_reversed));

    // sell_spread = +Inf must NOT saturate payout to u64::MAX.
    let mut shop = DynamicVendorShop::new("v1", "Merchant", Some("Guild".into()), 10_000);
    shop.sell_spread = f64::INFINITY;
    shop.add_stock(VendorStockEntry::new("wood_plank", 100, 10, 10));
    let mut inv = Inventory::new(10, 100.0);
    let mut ledger = SaveLedger::new();
    inv.add_item("wood_plank", 2, &cat).unwrap();
    let sell_rec = shop
        .sell_to_vendor("wood_plank", 1, &mut inv, &mut ledger, &cat, &standings)
        .unwrap();
    assert!(sell_rec.total_gold < 500, "Inf sell_spread must sanitize to safe spread");
    assert_eq!(sell_rec.total_gold, 50); // fallback spread 0.50 * 100 = 50

    // Partial buyback ceiling division: (1 * 1) / 2 must cost 1 (NO 0-gold free-item exploit),
    // and large total_payout must NOT overflow u64 multiplication.
    shop.buyback_ledger.clear();
    shop.buyback_ledger.push(BuybackEntry {
        entry_id: 9001,
        item_id: "wood_plank".into(),
        quantity: 2,
        total_payout: 1,
    });
    ledger.gold = 100;
    let bb_rec = shop
        .buyback(9001, 1, &mut inv, &mut ledger, &cat, &standings)
        .unwrap();
    assert_eq!(bb_rec.total_gold, 1, "partial buyback must use ceil >= 1");

    shop.buyback_ledger.clear();
    shop.buyback_ledger.push(BuybackEntry {
        entry_id: 9002,
        item_id: "wood_plank".into(),
        quantity: 4,
        total_payout: u64::MAX / 2,
    });
    ledger.gold = u64::MAX;
    let bb_huge = shop
        .buyback(9002, 3, &mut inv, &mut ledger, &cat, &standings)
        .unwrap();
    let expected_huge = ((u128::from(u64::MAX / 2) * 3).div_ceil(4)) as u64;
    assert_eq!(bb_huge.total_gold, expected_huge);

    // max_buyback_entries == 0 must keep buyback_ledger strictly empty.
    shop.max_buyback_entries = 0;
    shop.vendor_gold = 10_000;
    shop.sell_to_vendor("wood_plank", 1, &mut inv, &mut ledger, &cat, &standings)
        .unwrap();
    assert!(
        shop.buyback_ledger.is_empty(),
        "max_buyback_entries == 0 must clear/cap ledger to 0 entries"
    );

    // FastTravelNetwork::quote_travel rejects all non-finite float inputs.
    let mut net = FastTravelNetwork::new();
    let mut beacon = FastTravelBeacon::new("b1", "Haven", "Area.1", [100.0, 0.0, 0.0], true);
    net.register_beacon(beacon.clone());

    let clean_inv = Inventory::new(4, 100.0);
    let bad_origin = TravelContext {
        origin_position: [f64::NAN, 0.0, 0.0],
        ..TravelContext::default()
    };
    assert!(matches!(
        net.quote_travel("b1", &bad_origin, &clean_inv, &cat, &standings),
        Err(BuildingSurvivalError::InvalidAmount(_))
    ));

    let bad_speed = TravelContext {
        meters_per_second: f64::INFINITY,
        ..TravelContext::default()
    };
    assert!(matches!(
        net.quote_travel("b1", &bad_speed, &clean_inv, &cat, &standings),
        Err(BuildingSurvivalError::InvalidAmount(_))
    ));

    let bad_inv = Inventory::new(4, f64::NAN);
    assert!(matches!(
        net.quote_travel("b1", &TravelContext::default(), &bad_inv, &cat, &standings),
        Err(BuildingSurvivalError::InvalidAmount(_))
    ));

    beacon.per_meter_gold_cost = f64::NAN;
    net.register_beacon(beacon);
    assert!(matches!(
        net.quote_travel("b1", &TravelContext::default(), &clean_inv, &cat, &standings),
        Err(BuildingSurvivalError::InvalidAmount(_))
    ));
}

// ============================================================================
// W3-G9: Duplicate Ingredient Aggregation & Curve/Modifier Sanitization
// ============================================================================

#[test]
fn w3_g9_duplicate_material_lines_and_nan_curves_are_atomic_and_sanitized() {
    let cat = oracle_catalog();

    // 1. CraftingRegistry::can_craft & craft with duplicate wood_plank lines (2 + 2 = 4 needed, have 3).
    let mut reg = CraftingRegistry::new();
    reg.register(CraftingRecipe {
        id: "dup_recipe".into(),
        output_item_id: "light_dagger".into(),
        output_quantity: 1,
        ingredients: vec![
            RecipeIngredient {
                item_id: "wood_plank".into(),
                quantity: 2,
            },
            RecipeIngredient {
                item_id: "wood_plank".into(),
                quantity: 2,
            },
        ],
        required_tags: GameplayTagContainer::new(),
    });
    let mut inv = Inventory::new(8, 100.0);
    inv.add_item("wood_plank", 3, &cat).unwrap();
    let tags = GameplayTagContainer::new();
    assert_eq!(
        reg.can_craft("dup_recipe", &inv, &tags).unwrap_err(),
        RpgError::InsufficientItems {
            item_id: "wood_plank".into(),
            needed: 4,
            available: 3,
        }
    );
    assert!(reg.craft("dup_recipe", &mut inv, &tags, &cat).is_err());
    assert_eq!(inv.count("wood_plank"), 3);

    inv.add_item("wood_plank", 1, &cat).unwrap();
    reg.can_craft("dup_recipe", &inv, &tags).unwrap();
    reg.craft("dup_recipe", &mut inv, &tags, &cat).unwrap();
    assert_eq!(inv.count("wood_plank"), 0);
    assert_eq!(inv.count("light_dagger"), 1);

    // 2. try_upgrade with duplicate upgrade_stone lines (2 + 2 = 4 needed, have 3):
    // must NOT deduct gold OR consume any stones!
    let dup_table = GearUpgradeTable::new(
        "light_dagger",
        vec![
            UpgradeTierSpec {
                tier: 0,
                stats: UpgradeCurveStats {
                    damage: 10.0,
                    armor: 0.0,
                    poise: 2.0,
                },
                currency_cost: 0,
                materials: vec![],
                success_chance_bps: 15_000, // over 10_000 -> must clamp to 10_000
                pity_bonus_bps_per_fail: 0,
                guaranteed_at_pity: None,
            },
            UpgradeTierSpec {
                tier: 1,
                stats: UpgradeCurveStats {
                    damage: 20.0,
                    armor: 0.0,
                    poise: 4.0,
                },
                currency_cost: 250,
                materials: vec![
                    UpgradeMaterialCost {
                        item_id: "upgrade_stone".into(),
                        quantity: 2,
                    },
                    UpgradeMaterialCost {
                        item_id: "upgrade_stone".into(),
                        quantity: 2,
                    },
                ],
                success_chance_bps: 25_000, // must clamp cleanly to 10_000
                pity_bonus_bps_per_fail: 0,
                guaranteed_at_pity: None,
            },
        ],
    )
    .unwrap();
    assert_eq!(dup_table.tiers[0].success_chance_bps, 10_000);
    assert_eq!(dup_table.tiers[1].success_chance_bps, 10_000);

    inv.add_item("upgrade_stone", 3, &cat).unwrap();
    let mut gold = 500u64;
    let mut dagger = UpgradeableItem::new(
        7,
        "light_dagger",
        Some(EquipSlot::MainHand),
        vec![PerkSocket::new(PerkSlotColor::Red)],
    );
    let err_up = dagger
        .try_upgrade(&dup_table, &mut inv, &mut gold, 42)
        .unwrap_err();
    assert_eq!(
        err_up,
        PerkUpgradeError::InsufficientMaterial {
            item_id: "upgrade_stone".into(),
            needed: 4,
            available: 3,
        }
    );
    assert_eq!(gold, 500, "currency must NOT be deducted on duplicate-material failure");
    assert_eq!(inv.count("upgrade_stone"), 3, "stones must NOT be deducted on failure");
    assert_eq!(dagger.tier, 0);

    // 3. engrave_perk with duplicate sun_gem lines (2 + 2 = 4 needed, have 3).
    let mut perks = PerkRegistry::new();
    perks.register(PerkDefinition {
        id: "dup_rune".into(),
        name: "Dup Rune".into(),
        color: PerkSlotColor::Red,
        required_item_tier: 0,
        max_active_stacks: 1,
        modifiers: vec![
            AttributeModifier {
                attribute: "AttackPower".into(),
                op: ModifierOp::Multiply,
                magnitude: f64::NAN, // must be ignored in synthesis
            },
            AttributeModifier {
                attribute: "AttackPower".into(),
                op: ModifierOp::Add,
                magnitude: f64::INFINITY, // must be ignored in synthesis
            },
            AttributeModifier {
                attribute: "AttackPower".into(),
                op: ModifierOp::Add,
                magnitude: 15.0,
            },
        ],
        granted_tags: GameplayTagContainer::from_strs(&["Perk.DupRune"]),
        engrave_cost: vec![
            UpgradeMaterialCost {
                item_id: "sun_gem".into(),
                quantity: 2,
            },
            UpgradeMaterialCost {
                item_id: "sun_gem".into(),
                quantity: 2,
            },
        ],
    });
    inv.add_item("sun_gem", 3, &cat).unwrap();
    let err_eng = dagger
        .engrave_perk(0, "dup_rune", &perks, &[], Some(&mut inv))
        .unwrap_err();
    assert_eq!(
        err_eng,
        PerkUpgradeError::InsufficientMaterial {
            item_id: "sun_gem".into(),
            needed: 4,
            available: 3,
        }
    );
    assert_eq!(inv.count("sun_gem"), 3);
    assert!(dagger.sockets[0].engraved_perk_id.is_none());

    inv.add_item("sun_gem", 1, &cat).unwrap();
    dagger
        .engrave_perk(0, "dup_rune", &perks, &[], Some(&mut inv))
        .unwrap();
    assert_eq!(inv.count("sun_gem"), 0);

    // 4. NaN/Inf curve rejection & SynthesizedPerkLoadout finiteness.
    assert!(matches!(
        GearUpgradeTable::from_nonlinear_curve(
            "bad",
            NonlinearCurveParams {
                base_stats: UpgradeCurveStats {
                    damage: f64::NAN,
                    armor: 0.0,
                    poise: 0.0,
                },
                ..NonlinearCurveParams::default()
            }
        ),
        Err(PerkUpgradeError::InvalidUpgradeCurve(_))
    ));
    assert!(matches!(
        GearUpgradeTable::from_nonlinear_curve(
            "huge",
            NonlinearCurveParams {
                max_tier: 50_000,
                ..NonlinearCurveParams::default()
            }
        ),
        Err(PerkUpgradeError::InvalidUpgradeCurve(_))
    ));

    let synth = SynthesizedPerkLoadout::synthesize_loadout(
        &[(&dagger, &dup_table)],
        &perks,
        &GearAttributeMapping::default(),
    );
    for m in &synth.modifiers {
        assert!(m.magnitude.is_finite(), "synthesized modifier must be finite");
    }
    assert!((synth.net_attribute_bonus("AttackPower", 10.0) - 25.0).abs() < 1e-9);
    assert_eq!(synth.net_attribute_bonus("AttackPower", f64::NAN), 0.0);
}

// ============================================================================
// W3-G10: Hyper LevelManager (29 skills, 98 intervals, L99 cap) & F_Loot
// ============================================================================

#[test]
fn w3_g10_hyper_level_manager_and_f_loot_seeded_draw() {
    assert_eq!(HYPER_SKILL_TRACKS.len(), 29);
    assert_eq!(HyperSkillTrack::ALL.len(), HYPER_SKILL_TRACK_COUNT);
    assert_eq!(compute_hyper_xp_thresholds(), HYPER_XP_CURVE_THRESHOLDS);
    assert_eq!(HYPER_XP_CURVE_THRESHOLDS.len(), HYPER_INTERVAL_COUNT);
    assert_eq!(HYPER_XP_CURVE_THRESHOLDS[..4], [50, 68, 107, 130]);

    let mut lm = LevelManager::new();
    assert_eq!(lm.track_count(), 29);
    assert!(lm.track("Skill.Melee").is_some());
    assert!(lm.track(HYPER_CHARACTER_SKILL_TAG).is_some());
    assert_eq!(
        HyperSkillTrack::ALL
            .iter()
            .filter(|t| t.has_attribute_manager_entry())
            .count(),
        28
    );

    // Reject NaN/negative XP and unknown skills.
    assert!(matches!(
        lm.add_xp(HYPER_CHARACTER_SKILL_TAG, f64::NAN),
        Err(LevelError::InvalidXpAmount(_))
    ));
    assert!(matches!(
        lm.add_xp(HYPER_CHARACTER_SKILL_TAG, -10.0),
        Err(LevelError::InvalidXpAmount(_))
    ));
    assert!(matches!(
        lm.add_xp("Skill.DoesNotExist", 10.0),
        Err(LevelError::UnknownSkill(_))
    ));

    // LI_Levels 250 XP pickup -> L4 with 25 / 130 XP and [3, 3, 3] points.
    let li = lm.add_xp(HYPER_CHARACTER_SKILL_TAG, 250.0).unwrap();
    assert_eq!((li.new_level, li.next_threshold, li.points_granted), (4, Some(130), [3, 3, 3]));
    assert!((li.xp_in_level - 25.0).abs() < 1e-9);

    // Skill.Melee levels independently without altering character point pools.
    let melee = lm.add_skill_xp(HyperSkillTrack::Melee, 120.0).unwrap();
    assert_eq!(melee.new_level, 3); // crosses 50 + 68 = 118, remainder 2 / 107
    assert!((melee.xp_in_level - 2.0).abs() < 1e-9);
    assert_eq!(melee.points_granted, [0, 0, 0]);
    assert_eq!(lm.available_points(), [3, 3, 3]);

    // Spend 1 Attribute point, then award massive overflow past Level 99 twice.
    assert_eq!(lm.spend_points(PointPoolKind::Attribute, 1).unwrap(), 2);
    let cap_xp = lm.total_xp_to_max_level() as f64;
    let to_cap = lm.add_xp(HYPER_CHARACTER_SKILL_TAG, cap_xp).unwrap();
    assert_eq!(to_cap.new_level, HYPER_MAX_LEVEL);
    assert_eq!(to_cap.next_threshold, None);
    assert_eq!(lm.earned_points, [98, 98, 98]);
    assert_eq!(lm.available_points(), [97, 98, 98]);

    // Second overflow award at L99 must grant ZERO additional points!
    let overflow = lm.add_xp(HYPER_CHARACTER_SKILL_TAG, 99_999.0).unwrap();
    assert_eq!(overflow.levels_gained, 0);
    assert_eq!(overflow.points_granted, [0, 0, 0]);
    assert_eq!(lm.earned_points, [98, 98, 98]);
    assert_eq!(lm.available_points(), [97, 98, 98]);

    // Hyper F_Loot spawn_chance sanitization & seeded_drawn determinism.
    assert_eq!(sanitize_spawn_chance(f32::NAN), 0.0);
    assert_eq!(sanitize_spawn_chance(f32::INFINITY), 0.0);
    assert_eq!(sanitize_spawn_chance(-0.2), 0.0);
    assert_eq!(sanitize_spawn_chance(1.8), 1.0);

    let loot_table = LootTable {
        id: "hyper_high_quality_chest".into(),
        entries: vec![
            LootEntry::new("gold_coin", 5, 10, 10).with_spawn_chance(1.0),
            LootEntry::new("sun_gem", 1, 2, 10).with_spawn_chance(0.5),
            LootEntry {
                item_id: "never_spawns_nan".into(),
                min_quantity: 1,
                max_quantity: 5,
                weight: 10,
                spawn_chance: f32::NAN,
            },
            LootEntry::new("never_spawns_zero", 1, 1, 10).with_spawn_chance(0.0),
        ],
    };

    let draw_a = loot_table.seeded_drawn(0x5EED_1059_CAFE);
    let draw_b = loot_table.roll_hyper_loot(0x5EED_1059_CAFE);
    assert_eq!(draw_a, draw_b);
    assert!(draw_a.iter().any(|s| s.item_id == "gold_coin"));
    assert!(!draw_a.iter().any(|s| s.item_id == "never_spawns_nan"));
    assert!(!draw_a.iter().any(|s| s.item_id == "never_spawns_zero"));

    // Legacy JSON without `spawn_chance` field defaults to `1.0`.
    let legacy_json = r#"{"item_id":"gold_coin","min_quantity":1,"max_quantity":3,"weight":5}"#;
    let parsed: LootEntry = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(parsed.spawn_chance, 1.0);
}

// ============================================================================
// SpecSheetHarness + OracleTrace 0-ULP Determinism & JSON Round-Trip
// ============================================================================

struct HyperRpgSpecOracleHarness;

impl SpecSheetHarness for HyperRpgSpecOracleHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_w3_s2_hyper_rpg_oracle"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let cat = oracle_catalog();
        let mut trace = OracleTrace::new(self.sheet_id(), 120, seed);

        // Subsystem state instances.
        let mut inv = Inventory::new(16, 250.0);
        let mut equip = EquipmentSlots::new();
        let mut asc = oracle_asc();
        let mut ledger = SaveLedger::new();
        ledger.gold = 2_000;

        let mut standings = FactionStandingMatrix::new();
        standings.register_faction("Merchants", "Market Guild", 0);
        standings.register_faction("Raiders", "Ash Raiders", 0);
        standings.set_mutual_relation("Merchants", "Raiders", -0.5);

        let mut shop = DynamicVendorShop::new(
            "outfitter",
            "Fernbank Outfitter",
            Some("Merchants".into()),
            5_000,
        );
        shop.add_stock(VendorStockEntry::new("upgrade_stone", 25, 12, 12));
        shop.add_stock(VendorStockEntry::new("wood_plank", 10, 20, 20));

        let loot = LootTable {
            id: "hyper_f_loot_supply".into(),
            entries: vec![
                LootEntry::new("wood_plank", 2, 4, 50).with_spawn_chance(1.0),
                LootEntry::new("upgrade_stone", 1, 3, 30).with_spawn_chance(0.75),
                LootEntry::new("sun_gem", 1, 1, 20).with_spawn_chance(0.45),
            ],
        };

        let table = GearUpgradeTable::from_nonlinear_curve(
            "light_dagger",
            NonlinearCurveParams {
                max_tier: 5,
                base_stats: UpgradeCurveStats {
                    damage: 12.0,
                    armor: 0.0,
                    poise: 3.0,
                },
                max_bonus_stats: UpgradeCurveStats {
                    damage: 48.0,
                    armor: 0.0,
                    poise: 12.0,
                },
                guaranteed_safe_tiers: 2,
                ..NonlinearCurveParams::default()
            },
        )
        .unwrap();
        let mut dagger = UpgradeableItem::new(
            1,
            "light_dagger",
            Some(EquipSlot::MainHand),
            vec![PerkSocket::new(PerkSlotColor::Universal)],
        );
        let mut perks = PerkRegistry::new();
        perks.register(PerkDefinition {
            id: "keen_edge".into(),
            name: "Keen Edge".into(),
            color: PerkSlotColor::Red,
            required_item_tier: 0,
            max_active_stacks: 1,
            modifiers: vec![AttributeModifier {
                attribute: "AttackPower".into(),
                op: ModifierOp::Multiply,
                magnitude: 1.15,
            }],
            granted_tags: GameplayTagContainer::from_strs(&["Perk.KeenEdge"]),
            engrave_cost: vec![UpgradeMaterialCost {
                item_id: "sun_gem".into(),
                quantity: 1,
            }],
        });
        let mut lm = LevelManager::new();

        inv.add_item("light_dagger", 1, &cat).unwrap();
        equip
            .equip(
                EquipSlot::MainHand,
                "light_dagger",
                &mut inv,
                &mut asc,
                &cat,
            )
            .unwrap();

        for tick in 0..8u64 {
            let mut events = Vec::new();

            // 1. Seeded F_Loot chest draw.
            let drawn = loot.seeded_drawn(seed ^ tick.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            for stack in &drawn {
                let _ = inv.add_item(&stack.item_id, stack.quantity, &cat);
                events.push(format!("loot:{}:{}", stack.item_id, stack.quantity));
            }

            // 2. Vendor purchase + reputation adjustment.
            if tick % 2 == 0 {
                if let Ok(rec) = shop.buy_from_vendor(
                    "upgrade_stone",
                    1,
                    &mut inv,
                    &mut ledger,
                    &cat,
                    &standings,
                ) {
                    events.push(format!("buy:upgrade_stone:{}", rec.total_gold));
                }
                let _ = standings.adjust_reputation("Merchants", 50);
            }

            // 3. Upgrade & perk engraving attempt.
            if dagger.tier < table.max_tier {
                if let Ok(outcome) =
                    dagger.try_upgrade(&table, &mut inv, &mut ledger.gold, seed ^ tick)
                {
                    events.push(format!("upgrade:t{}:{}", outcome.new_tier, outcome.succeeded));
                }
            }
            if dagger.sockets[0].engraved_perk_id.is_none() && inv.count("sun_gem") >= 1 {
                if dagger
                    .engrave_perk(0, "keen_edge", &perks, &[], Some(&mut inv))
                    .is_ok()
                {
                    events.push("engrave:keen_edge".into());
                }
            }

            // 4. Progression XP award on Character Level & Skill.Melee.
            let xp_char = lm.add_xp(HYPER_CHARACTER_SKILL_TAG, 62.5).unwrap();
            let xp_melee = lm.add_skill_xp(HyperSkillTrack::Melee, 35.0).unwrap();
            if xp_char.levels_gained > 0 {
                events.push(format!("levelup:char:{}", xp_char.new_level));
            }
            if xp_melee.levels_gained > 0 {
                events.push(format!("levelup:melee:{}", xp_melee.new_level));
            }

            let synth = SynthesizedPerkLoadout::synthesize_loadout(
                &[(&dagger, &table)],
                &perks,
                &GearAttributeMapping::default(),
            );

            // Combined deterministic subsystem digest.
            let combined_digest = inv.state_digest()
                ^ equip.state_digest().rotate_left(7)
                ^ shop.state_digest().rotate_left(13)
                ^ standings.state_digest().rotate_left(19)
                ^ loot.state_digest().rotate_left(29)
                ^ table.state_digest().rotate_left(37)
                ^ dagger.state_digest().rotate_left(43)
                ^ synth.state_digest().rotate_left(51)
                ^ lm.state_digest().rotate_left(59);

            let unit_price = shop
                .quote_buy_unit_price("upgrade_stone", &standings)
                .unwrap_or(0);
            let mut frame = OracleFrame::new(tick, combined_digest)
                .with_scalar("carried_weight", inv.current_weight(&cat))
                .with_scalar("char_xp_in_level", xp_char.xp_in_level)
                .with_scalar("melee_xp_in_level", xp_melee.xp_in_level)
                .with_scalar(
                    "net_attack_bonus",
                    synth.net_attribute_bonus("AttackPower", 10.0),
                )
                .with_counter("player_gold", ledger.gold as i64)
                .with_counter("vendor_unit_price", unit_price as i64)
                .with_counter("char_level", lm.character_level() as i64)
                .with_counter("dagger_tier", dagger.tier as i64)
                .with_tag(format!("Tier.{:?}", standings.tier("Merchants")));

            for ev in events {
                frame = frame.with_event(ev);
            }
            trace.push_frame(frame);
        }

        trace
    }
}

#[test]
fn w3_g10_oracle_trace_determinism_zero_ulp_json_roundtrip() {
    let harness = HyperRpgSpecOracleHarness;
    let trace_1 = verify_sheet_determinism_and_finiteness(&harness, 0x1059_2026_ABCD)
        .expect("oracle trace must be deterministic, finite, and 0-ULP JSON round-trippable");
    let trace_2 = harness.run_trace(0x1059_2026_ABCD);
    let diff = diff_traces(&trace_1, &trace_2, OracleTolerance::EXACT);
    assert!(diff.passed, "exact diff failed: {:?}", diff.first_divergence);
    assert_eq!(trace_1.frames.len(), 8);

    // Distinct seeds must produce distinct trace digests.
    let trace_other = verify_sheet_determinism_and_finiteness(&harness, 0xCAFE_BABE_9999)
        .expect("alternate seed trace must verify");
    assert_ne!(trace_1.trace_digest(), trace_other.trace_digest());

    // Canonical JSON round-trip explicit check.
    let json = trace_1.to_json_canonical().unwrap();
    let decoded = OracleTrace::from_json(&json).unwrap();
    assert_eq!(trace_1.trace_digest(), decoded.trace_digest());
    assert!(
        diff_traces(&trace_1, &decoded, OracleTolerance::EXACT).passed,
        "0-ULP JSON round-trip diverged"
    );
}

#[test]
fn w3_g10_release_throughput_benchmark() {
    const ITERS: u64 = 100_000;

    // 1. LevelManager::add_xp throughput
    let mut lm = LevelManager::new();
    let t0 = Instant::now();
    let mut level_acc = 0u64;
    for i in 0..ITERS {
        let out = lm
            .add_xp(HYPER_CHARACTER_SKILL_TAG, 1.5)
            .expect("valid xp");
        level_acc = level_acc.wrapping_add(u64::from(out.new_level) ^ i);
    }
    let level_secs = t0.elapsed().as_secs_f64().max(1e-9);
    let level_ops_s = (ITERS as f64) / level_secs;

    // 2. LootTable::seeded_drawn throughput
    let loot = LootTable {
        id: "bench_loot".into(),
        entries: vec![
            LootEntry::new("wood_plank", 1, 5, 50).with_spawn_chance(0.9),
            LootEntry::new("upgrade_stone", 1, 3, 30).with_spawn_chance(0.5),
            LootEntry::new("sun_gem", 1, 2, 20).with_spawn_chance(0.25),
        ],
    };
    let t1 = Instant::now();
    let mut loot_acc = 0usize;
    for i in 0..ITERS {
        loot_acc = loot_acc.wrapping_add(loot.seeded_drawn(0xBEEF ^ i).len());
    }
    let loot_secs = t1.elapsed().as_secs_f64().max(1e-9);
    let loot_ops_s = (ITERS as f64) / loot_secs;

    // 3. DynamicVendorShop::quote_buy_unit_price throughput
    let mut standings = FactionStandingMatrix::new();
    standings.register_faction("Merchants", "Merchants", 500);
    let mut shop = DynamicVendorShop::new("bench_v", "Bench", Some("Merchants".into()), 10_000);
    shop.add_stock(VendorStockEntry::new("wood_plank", 100, 4, 10));
    let t2 = Instant::now();
    let mut price_acc = 0u64;
    for _ in 0..ITERS {
        price_acc = price_acc.wrapping_add(
            shop.quote_buy_unit_price("wood_plank", &standings)
                .unwrap_or(0),
        );
    }
    let price_secs = t2.elapsed().as_secs_f64().max(1e-9);
    let price_ops_s = (ITERS as f64) / price_secs;

    eprintln!(
        "[W3-S2 throughput] LevelManager::add_xp={level_ops_s:.0} ops/s (acc={level_acc}), \
         LootTable::seeded_drawn={loot_ops_s:.0} ops/s (acc={loot_acc}), \
         Vendor::quote_buy_unit_price={price_ops_s:.0} ops/s (acc={price_acc})"
    );
    assert!(level_ops_s > 0.0 && loot_ops_s > 0.0 && price_ops_s > 0.0);
    assert_eq!(lm.character_level(), HYPER_MAX_LEVEL);
    assert_eq!(lm.earned_points, [98, 98, 98]);
}
