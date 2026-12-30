#![forbid(unsafe_code)]
//! Sheet 4 (`foreplay-abilities` GAS & Stat Modifiers) headless spec oracle,
//! Kintsugi regression suite (`W3-G1..W3-G5`), 0-ULP JSON round-trip verifier,
//! and `--release` throughput micro-bench.

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use foreplay_abilities::{
    AbilityError, AbilityEvent, AbilityFrameData, AbilitySystemComponent, ActiveEffect,
    AttributeModifier, AttributeSet, AttributeValue, DamageType, EffectContext, EffectDuration,
    ExecutionCalculation, GameplayAbilitySpec, GameplayEffect, GameplayTag, GameplayTagContainer,
    ModifierOp, ResourceCost, RpgDamageExecution, TypedDamageExecution, clamp_finite,
    sanitize_bounds,
};
use foreplay_ir::oracle_trace::{
    OracleFrame, OracleTolerance, OracleTrace, SpecSheetHarness, diff_traces,
    verify_sheet_determinism_and_finiteness,
};

const HYPER_ABILITIES_SIM_HZ: u32 = 120;

fn build_combat_asc() -> AbilitySystemComponent {
    let mut attrs = AttributeSet::new();
    attrs.define("Health", 200.0, 0.0, 2000.0);
    attrs.define("MaxHealth", 200.0, 1.0, 2000.0);
    attrs.bind_max_attribute("Health", "MaxHealth");
    attrs.define("Mana", 100.0, 0.0, 500.0);
    attrs.define("Stamina", 100.0, 0.0, 200.0);
    attrs.define("AttackPower", 20.0, 0.0, 1000.0);
    attrs.define("DefensePower", 10.0, 0.0, 1000.0);
    attrs.define("FireResistance", 0.25, -2.0, 2.0);
    attrs.define("IceResistance", -0.50, -2.0, 2.0);
    attrs.define("PhysicalResistance", 0.10, -2.0, 2.0);
    attrs.define("PoisonResistance", 0.0, -2.0, 2.0);
    attrs.define("LightningResistance", 0.0, -2.0, 2.0);
    attrs.define("ArcaneResistance", 0.0, -2.0, 2.0);
    AbilitySystemComponent::new(attrs)
}

fn empty_ability(id: &str) -> GameplayAbilitySpec {
    GameplayAbilitySpec {
        id: id.into(),
        ability_level: 1,
        ability_tags: GameplayTagContainer::new(),
        activation_required_tags: GameplayTagContainer::new(),
        activation_blocked_tags: GameplayTagContainer::new(),
        cancel_abilities_with_tags: GameplayTagContainer::new(),
        cooldown_ticks: 0,
        cooldown_tags: GameplayTagContainer::new(),
        costs: Vec::new(),
        frame_data: AbilityFrameData::default(),
        on_activate_effects: Vec::new(),
        event_triggers: Vec::new(),
        effect_containers: BTreeMap::new(),
    }
}

#[test]
fn w3_g1_duplicate_and_invalid_costs_are_atomic() {
    let mut asc = build_combat_asc();
    assert_eq!(asc.attributes.current("Mana"), Some(100.0));

    // Duplicate attribute costs summing to 120.0 on 100.0 Mana must fail atomically with ZERO deduction.
    let mut twin_overdraw = empty_ability("twin_overdraw");
    twin_overdraw.cooldown_ticks = 30;
    twin_overdraw.costs = vec![
        ResourceCost {
            attribute: "Mana".into(),
            amount: 60.0,
        },
        ResourceCost {
            attribute: "Mana".into(),
            amount: 60.0,
        },
    ];
    asc.grant_ability(twin_overdraw);

    let before_digest = asc.state_digest();
    let err = asc.try_activate("twin_overdraw").unwrap_err();
    assert_eq!(
        err,
        AbilityError::InsufficientResource("twin_overdraw".into(), "Mana".into())
    );
    assert_eq!(asc.attributes.current("Mana"), Some(100.0));
    assert_eq!(asc.cooldowns.get("twin_overdraw"), None);
    assert_eq!(asc.running_ability, None);
    assert_eq!(asc.state_digest(), before_digest);

    // Duplicate attribute costs within budget (40 + 40 = 80 <= 100) succeed atomically.
    let mut twin_ok = empty_ability("twin_ok");
    twin_ok.costs = vec![
        ResourceCost {
            attribute: "Mana".into(),
            amount: 40.0,
        },
        ResourceCost {
            attribute: "Mana".into(),
            amount: 40.0,
        },
    ];
    asc.grant_ability(twin_ok);
    asc.try_activate("twin_ok").unwrap();
    assert_eq!(asc.attributes.current("Mana"), Some(20.0));

    // Negative, NaN, ±Inf, and sum-overflowing costs must be rejected as InvalidCost with zero mutation.
    let invalid_cases: Vec<(&str, Vec<ResourceCost>)> = vec![
        (
            "neg_cost",
            vec![ResourceCost {
                attribute: "Mana".into(),
                amount: -50.0,
            }],
        ),
        (
            "nan_cost",
            vec![ResourceCost {
                attribute: "Mana".into(),
                amount: f64::NAN,
            }],
        ),
        (
            "pos_inf_cost",
            vec![ResourceCost {
                attribute: "Mana".into(),
                amount: f64::INFINITY,
            }],
        ),
        (
            "neg_inf_cost",
            vec![ResourceCost {
                attribute: "Mana".into(),
                amount: f64::NEG_INFINITY,
            }],
        ),
        (
            "overflow_sum_cost",
            vec![
                ResourceCost {
                    attribute: "Mana".into(),
                    amount: f64::MAX,
                },
                ResourceCost {
                    attribute: "Mana".into(),
                    amount: f64::MAX,
                },
            ],
        ),
    ];

    for (id, costs) in invalid_cases {
        let mut spec = empty_ability(id);
        spec.costs = costs;
        asc.grant_ability(spec);
        let pre = asc.state_digest();
        let err = asc.try_activate(id).unwrap_err();
        assert_eq!(
            err,
            AbilityError::InvalidCost(id.into(), "Mana".into()),
            "case `{id}` must reject invalid cost"
        );
        assert_eq!(asc.attributes.current("Mana"), Some(20.0));
        assert_eq!(asc.state_digest(), pre);
    }
}

#[test]
fn w3_g2_bounds_sanitization_and_non_finite_poisoning_guards() {
    // 1. sanitize_bounds and AttributeValue::new never panic on inverted or non-finite bounds.
    let bound_cases = [
        (50.0, 100.0, 0.0),
        (50.0, f64::NAN, 100.0),
        (50.0, 0.0, f64::NAN),
        (f64::NAN, f64::NAN, f64::NAN),
        (f64::INFINITY, 0.0, 100.0),
        (f64::NEG_INFINITY, 0.0, 100.0),
        (50.0, f64::NEG_INFINITY, f64::INFINITY),
        (50.0, f64::INFINITY, f64::NEG_INFINITY),
    ];
    for (base, min, max) in bound_cases {
        let (lo, hi) = sanitize_bounds(min, max);
        assert!(lo.is_finite() && hi.is_finite() && lo <= hi);
        let c = clamp_finite(base, min, max);
        assert!(c.is_finite() && c >= lo && c <= hi);

        let attr = AttributeValue::new(base, min, max);
        assert!(attr.min.is_finite() && attr.max.is_finite() && attr.min <= attr.max);
        assert!(attr.base.is_finite() && attr.current.is_finite());
        assert!(attr.base >= attr.min && attr.base <= attr.max);
        assert!(attr.current >= attr.min && attr.current <= attr.max);
    }

    // 2. Direct field poisoning heals cleanly in recalculate_attributes.
    let mut asc = build_combat_asc();
    {
        let stamina = asc.attributes.attributes.get_mut("Stamina").unwrap();
        stamina.min = 150.0;
        stamina.max = 20.0;
        stamina.base = f64::NAN;
        stamina.current = f64::INFINITY;
    }
    asc.recalculate_attributes();
    let stamina = &asc.attributes.attributes["Stamina"];
    assert_eq!((stamina.min, stamina.max), (20.0, 150.0));
    assert!(stamina.base.is_finite() && stamina.current.is_finite());
    assert!(stamina.current >= stamina.min && stamina.current <= stamina.max);

    // 3. Instant non-finite modifiers never poison attributes or emit Damaged { amount: INF }.
    asc.drain_events();
    asc.apply_effect(GameplayEffect {
        id: "poison_instant".into(),
        duration: EffectDuration::Instant,
        period_ticks: None,
        modifiers: vec![
            AttributeModifier {
                attribute: "Health".into(),
                op: ModifierOp::Add,
                magnitude: f64::NAN,
            },
            AttributeModifier {
                attribute: "Damage".into(),
                op: ModifierOp::Add,
                magnitude: f64::INFINITY,
            },
            AttributeModifier {
                attribute: "Damage".into(),
                op: ModifierOp::Add,
                magnitude: f64::NAN,
            },
        ],
        granted_tags: GameplayTagContainer::new(),
        max_stacks: 1,
    });
    assert_eq!(asc.attributes.current("Health"), Some(200.0));
    for ev in asc.drain_events() {
        if let AbilityEvent::Damaged { amount, .. } = ev {
            panic!("non-finite damage modifier must never emit Damaged({amount})");
        }
    }

    // 4. RpgDamageExecution guards +Inf defense, Inf/Inf, 0/negative/NaN defense, and overflow.
    let attacker = build_combat_asc();
    let mut target = build_combat_asc();

    let hit_effect = GameplayEffect {
        id: "heavy_hit".into(),
        duration: EffectDuration::Instant,
        period_ticks: None,
        modifiers: vec![AttributeModifier {
            attribute: "Damage".into(),
            op: ModifierOp::Add,
            magnitude: 25.0,
        }],
        granted_tags: GameplayTagContainer::new(),
        max_stacks: 1,
    };

    // Case A: Inf defense with normal damage -> 0 damage (never NaN).
    target
        .attributes
        .attributes
        .get_mut("DefensePower")
        .unwrap()
        .current = f64::INFINITY;
    let spec_normal = attacker.make_effect_spec(
        hit_effect.clone(),
        EffectContext::default(),
        &["AttackPower"],
    );
    assert!(RpgDamageExecution.execute(&spec_normal, &target).is_empty());

    // Case B: Inf damage vs Inf defense -> empty (never Inf/Inf = NaN).
    let mut spec_inf_dmg = spec_normal.clone();
    spec_inf_dmg
        .set_by_caller
        .insert("Damage".into(), f64::INFINITY);
    assert!(
        RpgDamageExecution
            .execute(&spec_inf_dmg, &target)
            .is_empty()
    );

    // Case C: Overflowing (base * attack) with finite defense -> empty (never Damaged { amount: INF }).
    target
        .attributes
        .attributes
        .get_mut("DefensePower")
        .unwrap()
        .current = 1.0;
    let mut spec_overflow = spec_normal.clone();
    spec_overflow.set_by_caller.insert("Damage".into(), 1e300);
    spec_overflow
        .captured_source_attributes
        .insert("AttackPower".into(), 1e300);
    assert!(
        RpgDamageExecution
            .execute(&spec_overflow, &target)
            .is_empty()
    );

    // Case D: Negative / zero / NaN defense falls back safely to defense_power = 1.0.
    for bad_def in [0.0, -50.0, f64::NAN, f64::NEG_INFINITY] {
        target
            .attributes
            .attributes
            .get_mut("DefensePower")
            .unwrap()
            .current = bad_def;
        let mods = RpgDamageExecution.execute(&spec_normal, &target);
        assert_eq!(mods.len(), 1);
        assert!(mods[0].magnitude.is_finite());
        assert!((mods[0].magnitude - 500.0).abs() < 1e-9);
    }
}

#[test]
fn w3_g3_recalculate_attributes_commutative_and_single_final_clamp() {
    let make_asc = |order: [f64; 2]| {
        let mut attrs = AttributeSet::new();
        attrs.define("Power", 80.0, 0.0, 100.0);
        attrs.define("MaxVital", 100.0, 1.0, 100.0);
        attrs.define("Vital", 80.0, 0.0, 100.0);
        attrs.bind_max_attribute("Vital", "MaxVital");
        let mut asc = AbilitySystemComponent::new(attrs);
        asc.apply_effect(GameplayEffect {
            id: "mod_a".into(),
            duration: EffectDuration::Infinite,
            period_ticks: None,
            modifiers: vec![
                AttributeModifier {
                    attribute: "Power".into(),
                    op: ModifierOp::Add,
                    magnitude: order[0],
                },
                AttributeModifier {
                    attribute: "Vital".into(),
                    op: ModifierOp::Add,
                    magnitude: order[0],
                },
            ],
            granted_tags: GameplayTagContainer::new(),
            max_stacks: 1,
        });
        asc.apply_effect(GameplayEffect {
            id: "mod_b".into(),
            duration: EffectDuration::Infinite,
            period_ticks: None,
            modifiers: vec![
                AttributeModifier {
                    attribute: "Power".into(),
                    op: ModifierOp::Add,
                    magnitude: order[1],
                },
                AttributeModifier {
                    attribute: "Vital".into(),
                    op: ModifierOp::Add,
                    magnitude: order[1],
                },
            ],
            granted_tags: GameplayTagContainer::new(),
            max_stacks: 1,
        });
        asc
    };

    // With intermediate clamping, [Add(+60), Add(-40)] on 80 in [0, 100] wrongly yielded 60.0
    // while [Add(-40), Add(+60)] yielded 100.0. Single final clamp yields 100.0 for BOTH orders.
    let asc_pos_first = make_asc([60.0, -40.0]);
    let asc_neg_first = make_asc([-40.0, 60.0]);
    assert_eq!(asc_pos_first.attributes.current("Power"), Some(100.0));
    assert_eq!(asc_neg_first.attributes.current("Power"), Some(100.0));
    assert_eq!(asc_pos_first.attributes.current("Vital"), Some(100.0));
    assert_eq!(asc_neg_first.attributes.current("Vital"), Some(100.0));

    // Also verify (base + add_sum) * mul_prod without intermediate clamp:
    // base=80, +60 -> 140 (unclamped), * 0.5 -> 70.0 (not min(140,100)*0.5 = 50.0).
    let mut attrs = AttributeSet::new();
    attrs.define("Power", 80.0, 0.0, 100.0);
    let mut asc_mul = AbilitySystemComponent::new(attrs);
    asc_mul.apply_effect(GameplayEffect {
        id: "add_and_mul".into(),
        duration: EffectDuration::Infinite,
        period_ticks: None,
        modifiers: vec![
            AttributeModifier {
                attribute: "Power".into(),
                op: ModifierOp::Add,
                magnitude: 60.0,
            },
            AttributeModifier {
                attribute: "Power".into(),
                op: ModifierOp::Multiply,
                magnitude: 0.5,
            },
            // Non-finite modifier must be ignored cleanly.
            AttributeModifier {
                attribute: "Power".into(),
                op: ModifierOp::Add,
                magnitude: f64::NAN,
            },
        ],
        granted_tags: GameplayTagContainer::new(),
        max_stacks: 1,
    });
    assert_eq!(asc_mul.attributes.current("Power"), Some(70.0));
}

#[test]
fn w3_g4_zero_duration_zero_period_stack_saturation_and_zero_frame_ability() {
    let mut asc = build_combat_asc();

    // 1. Duration { ticks: 0 } must NOT insert a phantom 1-tick active effect.
    asc.apply_effect(GameplayEffect {
        id: "zero_dur".into(),
        duration: EffectDuration::Duration { ticks: 0 },
        period_ticks: None,
        modifiers: vec![AttributeModifier {
            attribute: "AttackPower".into(),
            op: ModifierOp::Add,
            magnitude: 999.0,
        }],
        granted_tags: GameplayTagContainer::from_strs(&["State.Phantom"]),
        max_stacks: 1,
    });
    assert!(asc.active_effects.is_empty());
    assert!(
        !asc.effective_tags()
            .has_tag(&GameplayTag::new("State.Phantom"))
    );
    assert_eq!(asc.attributes.current("AttackPower"), Some(20.0));

    // 2. period_ticks: Some(0) must NOT silently become 1 or fire phantom periodic ticks.
    asc.apply_effect(GameplayEffect {
        id: "zero_period_dot".into(),
        duration: EffectDuration::Duration { ticks: 5 },
        period_ticks: Some(0),
        modifiers: vec![AttributeModifier {
            attribute: "Health".into(),
            op: ModifierOp::Add,
            magnitude: -10.0,
        }],
        granted_tags: GameplayTagContainer::new(),
        max_stacks: 1,
    });
    assert_eq!(asc.active_effects.len(), 1);
    assert_eq!(asc.active_effects[0].effect.period_ticks, None);
    assert_eq!(asc.active_effects[0].ticks_until_period, None);

    // Even if manually injected with period_ticks: Some(0), step_tick neutralizes it with zero damage ticks.
    asc.active_effects.push(ActiveEffect {
        effect: GameplayEffect {
            id: "injected_zero_period".into(),
            duration: EffectDuration::Duration { ticks: 3 },
            period_ticks: Some(0),
            modifiers: vec![AttributeModifier {
                attribute: "Damage".into(),
                op: ModifierOp::Add,
                magnitude: 50.0,
            }],
            granted_tags: GameplayTagContainer::new(),
            max_stacks: 1,
        },
        remaining_ticks: Some(3),
        ticks_until_period: Some(0),
        stacks: 1,
        source_id: None,
    });
    for _ in 0..6 {
        asc.step_tick();
    }
    // Health base must remain untouched (200.0) — zero phantom periodic pulses fired!
    assert_eq!(asc.attributes.base("Health"), Some(200.0));
    assert!(asc.active_effects.is_empty());

    // 3. Stack saturation at u32::MAX (never panics or wraps to 0).
    let stackable_dur = GameplayEffect {
        id: "max_stack_dur".into(),
        duration: EffectDuration::Duration { ticks: 10 },
        period_ticks: None,
        modifiers: vec![],
        granted_tags: GameplayTagContainer::new(),
        max_stacks: u32::MAX,
    };
    asc.apply_effect(stackable_dur.clone());
    asc.active_effects[0].stacks = u32::MAX;
    asc.apply_effect(stackable_dur);
    assert_eq!(asc.active_effects[0].stacks, u32::MAX);

    let stackable_inf = GameplayEffect {
        id: "max_stack_inf".into(),
        duration: EffectDuration::Infinite,
        period_ticks: None,
        modifiers: vec![],
        granted_tags: GameplayTagContainer::new(),
        max_stacks: u32::MAX,
    };
    asc.apply_effect(stackable_inf.clone());
    asc.active_effects[1].stacks = u32::MAX;
    asc.apply_effect(stackable_inf);
    assert_eq!(asc.active_effects[1].stacks, u32::MAX);

    // 4. 0-frame instant abilities complete immediately without wedging `running_ability`.
    let mut inst_a = empty_ability("instant_potion");
    inst_a.frame_data = AbilityFrameData::default();
    inst_a.event_triggers = vec![(0, GameplayTag::new("Event.Instant.Drink"))];
    let mut inst_b = empty_ability("instant_shout");
    inst_b.frame_data = AbilityFrameData::default();
    asc.grant_ability(inst_a);
    asc.grant_ability(inst_b);
    asc.drain_events();

    asc.try_activate("instant_potion").unwrap();
    assert_eq!(
        asc.running_ability, None,
        "0-frame ability must not wedge running_ability"
    );
    // Second ability activates on the exact same tick with zero CannotInterrupt error.
    asc.try_activate("instant_shout").unwrap();
    assert_eq!(asc.running_ability, None);
    let events = asc.drain_events();
    assert!(events.iter().any(|e| matches!(
        e,
        AbilityEvent::GameplayEventReceived { tag, .. }
            if tag.as_str() == "Event.Instant.Drink"
    )));
}

#[test]
fn w3_g5_typed_damage_execution_and_state_digest_determinism() {
    let attacker = build_combat_asc();
    let mut target = build_combat_asc();

    // Base: Damage=20, AttackPower=20, DefensePower=10 -> mitigated base = 40.0.
    let base_effect = GameplayEffect {
        id: "typed_strike".into(),
        duration: EffectDuration::Instant,
        period_ticks: None,
        modifiers: vec![AttributeModifier {
            attribute: "Damage".into(),
            op: ModifierOp::Add,
            magnitude: 20.0,
        }],
        granted_tags: GameplayTagContainer::new(),
        max_stacks: 1,
    };
    let spec = attacker.make_effect_spec(base_effect, EffectContext::default(), &["AttackPower"]);

    // Fire (FireResistance = 0.25) -> 40.0 * 0.75 = 30.0.
    let fire_mods = TypedDamageExecution::new(DamageType::Fire).execute(&spec, &target);
    assert!((fire_mods[0].magnitude - 30.0).abs() < 1e-9);

    // Ice (IceResistance = -0.50 vulnerability) -> 40.0 * 1.50 = 60.0.
    let ice_mods = TypedDamageExecution::new(DamageType::Ice).execute(&spec, &target);
    assert!((ice_mods[0].magnitude - 60.0).abs() < 1e-9);

    // Extreme resistance clamping [-1.0, 0.95]:
    target
        .attributes
        .attributes
        .get_mut("LightningResistance")
        .unwrap()
        .current = 5.0; // clamps to 0.95 -> 40 * 0.05 = 2.0
    let lit_mods = TypedDamageExecution::new(DamageType::Lightning).execute(&spec, &target);
    assert!((lit_mods[0].magnitude - 2.0).abs() < 1e-9);

    target
        .attributes
        .attributes
        .get_mut("ArcaneResistance")
        .unwrap()
        .current = -10.0; // clamps to -1.0 -> 40 * 2.0 = 80.0
    let arc_mods = TypedDamageExecution::new(DamageType::Arcane).execute(&spec, &target);
    assert!((arc_mods[0].magnitude - 80.0).abs() < 1e-9);

    // NaN resistance degrades cleanly to 0.0 (1.0x multiplier -> 40.0).
    target
        .attributes
        .attributes
        .get_mut("PoisonResistance")
        .unwrap()
        .current = f64::NAN;
    let poi_mods = TypedDamageExecution::new(DamageType::Poison).execute(&spec, &target);
    assert!((poi_mods[0].magnitude - 40.0).abs() < 1e-9);

    // DamageType::True bypasses DefensePower (even +Inf) and all resistances: 20 * 20 = 400.0.
    target
        .attributes
        .attributes
        .get_mut("DefensePower")
        .unwrap()
        .current = f64::INFINITY;
    let true_mods = TypedDamageExecution::new(DamageType::True).execute(&spec, &target);
    assert!((true_mods[0].magnitude - 400.0).abs() < 1e-9);

    // Every channel reports canonical tag and resistance attribute mapping.
    for dt in [
        DamageType::Physical,
        DamageType::Fire,
        DamageType::Ice,
        DamageType::Lightning,
        DamageType::Poison,
        DamageType::Arcane,
        DamageType::True,
    ] {
        assert!(dt.gameplay_tag_str().starts_with("Damage.Type."));
        assert_eq!(dt.resistance_attribute().is_none(), dt == DamageType::True);
    }

    // state_digest normalizes -0.0 and +0.0 identically and survives snapshot/restore bit-identically.
    let mut asc_pos = build_combat_asc();
    let mut asc_neg = build_combat_asc();
    asc_pos.attributes.attributes.get_mut("PoisonResistance").unwrap().base = 0.0;
    asc_pos.attributes.attributes.get_mut("PoisonResistance").unwrap().current = 0.0;
    asc_neg.attributes.attributes.get_mut("PoisonResistance").unwrap().base = -0.0;
    asc_neg.attributes.attributes.get_mut("PoisonResistance").unwrap().current = -0.0;
    assert_eq!(asc_pos.state_digest(), asc_neg.state_digest());

    let snap = asc_pos.snapshot();
    let digest_before = asc_pos.state_digest();
    asc_pos.loose_tags.insert(GameplayTag::new("State.Enraged"));
    assert_ne!(asc_pos.state_digest(), digest_before);
    asc_pos.restore(snap);
    assert_eq!(asc_pos.state_digest(), digest_before);
}

struct HyperAbilitiesSheet4Harness;

impl SpecSheetHarness for HyperAbilitiesSheet4Harness {
    fn sheet_id(&self) -> &'static str {
        "sheet_4_hyper_abilities"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut hero = build_combat_asc();
        let mut target = build_combat_asc();

        let mut dodge = empty_ability("dodge");
        dodge.ability_tags = GameplayTagContainer::from_strs(&["Ability.Locomotion.Dodge"]);
        dodge.cancel_abilities_with_tags = GameplayTagContainer::from_strs(&["Ability.Melee"]);
        dodge.cooldown_ticks = 30;
        dodge.costs = vec![ResourceCost {
            attribute: "Stamina".into(),
            amount: 20.0,
        }];
        dodge.frame_data = AbilityFrameData {
            startup_ticks: 4,
            active_ticks: 16,
            recovery_ticks: 10,
            iframe_window: Some((4, 20)),
            cancel_after_tick: Some(24),
            hitstop_ticks: 0,
        };
        hero.grant_ability(dodge);

        let mut flame_slash = empty_ability("flame_slash");
        flame_slash.ability_tags = GameplayTagContainer::from_strs(&["Ability.Melee.Fire"]);
        flame_slash.cooldown_ticks = 18;
        flame_slash.costs = vec![
            ResourceCost {
                attribute: "Stamina".into(),
                amount: 10.0,
            },
            ResourceCost {
                attribute: "Mana".into(),
                amount: 15.0,
            },
        ];
        flame_slash.frame_data = AbilityFrameData {
            startup_ticks: 6,
            active_ticks: 6,
            recovery_ticks: 12,
            iframe_window: None,
            cancel_after_tick: Some(18),
            hitstop_ticks: 2,
        };
        hero.grant_ability(flame_slash);

        let mut trace = OracleTrace::new(self.sheet_id(), HYPER_ABILITIES_SIM_HZ, seed);
        let fire_bonus = if seed % 2 == 0 { 10.0 } else { 15.0 };

        for tick in 0..240_u64 {
            let mut events: Vec<&'static str> = Vec::new();

            if tick == 0 {
                hero.apply_effect(GameplayEffect {
                    id: "vitality_aura".into(),
                    duration: EffectDuration::Duration { ticks: 120 },
                    period_ticks: None,
                    modifiers: vec![
                        AttributeModifier {
                            attribute: "MaxHealth".into(),
                            op: ModifierOp::Add,
                            magnitude: 100.0,
                        },
                        AttributeModifier {
                            attribute: "AttackPower".into(),
                            op: ModifierOp::Add,
                            magnitude: fire_bonus,
                        },
                        AttributeModifier {
                            attribute: "AttackPower".into(),
                            op: ModifierOp::Multiply,
                            magnitude: 1.2,
                        },
                    ],
                    granted_tags: GameplayTagContainer::from_strs(&["Buff.Vitality"]),
                    max_stacks: 1,
                });
                events.push("vitality_applied");
            }
            if tick == 10 && hero.try_activate("flame_slash").is_ok() {
                events.push("flame_slash_cast");
            }
            if tick == 16 {
                let hit = GameplayEffect {
                    id: "flame_hit".into(),
                    duration: EffectDuration::Instant,
                    period_ticks: None,
                    modifiers: vec![AttributeModifier {
                        attribute: "Damage".into(),
                        op: ModifierOp::Add,
                        magnitude: 12.0,
                    }],
                    granted_tags: GameplayTagContainer::new(),
                    max_stacks: 1,
                };
                let spec = hero.make_effect_spec(hit, EffectContext::default(), &["AttackPower"]);
                target.apply_effect_spec(&spec, Some(&TypedDamageExecution::new(DamageType::Fire)));
                target.apply_effect(GameplayEffect {
                    id: "burn_dot".into(),
                    duration: EffectDuration::Duration { ticks: 60 },
                    period_ticks: Some(20),
                    modifiers: vec![AttributeModifier {
                        attribute: "Health".into(),
                        op: ModifierOp::Add,
                        magnitude: -5.0,
                    }],
                    granted_tags: GameplayTagContainer::from_strs(&["State.Burning"]),
                    max_stacks: 3,
                });
                events.push("fire_hit_and_burn");
            }
            if tick == 20 && hero.try_activate("dodge").is_ok() {
                events.push("dodge_cancel");
            }
            if tick == 42 {
                hero.buffer_ability("flame_slash", 8);
                events.push("buffered_flame_slash");
            }
            if tick == 100 {
                let true_hit = GameplayEffect {
                    id: "execute_true".into(),
                    duration: EffectDuration::Instant,
                    period_ticks: None,
                    modifiers: vec![AttributeModifier {
                        attribute: "Damage".into(),
                        op: ModifierOp::Add,
                        magnitude: 2.0,
                    }],
                    granted_tags: GameplayTagContainer::new(),
                    max_stacks: 1,
                };
                let spec =
                    hero.make_effect_spec(true_hit, EffectContext::default(), &["AttackPower"]);
                target.apply_effect_spec(&spec, Some(&TypedDamageExecution::new(DamageType::True)));
                events.push("true_damage_hit");
            }

            hero.step_tick();
            target.step_tick();
            let _ = hero.drain_events();
            let _ = target.drain_events();

            let combined_digest = hero.state_digest() ^ target.state_digest().rotate_left(17);
            let mut frame = OracleFrame::new(tick, combined_digest)
                .with_scalar("hero_health", hero.attributes.current("Health").unwrap())
                .with_scalar(
                    "hero_max_health",
                    hero.attributes.current("MaxHealth").unwrap(),
                )
                .with_scalar("hero_stamina", hero.attributes.current("Stamina").unwrap())
                .with_scalar("hero_mana", hero.attributes.current("Mana").unwrap())
                .with_scalar(
                    "hero_attack_power",
                    hero.attributes.current("AttackPower").unwrap(),
                )
                .with_scalar("target_health", target.attributes.current("Health").unwrap())
                .with_counter("hero_active_effects", hero.active_effects.len() as i64)
                .with_counter("target_active_effects", target.active_effects.len() as i64);

            for tag in hero.effective_tags().iter() {
                frame = frame.with_tag(format!("hero:{}", tag.as_str()));
            }
            for tag in target.effective_tags().iter() {
                frame = frame.with_tag(format!("target:{}", tag.as_str()));
            }
            for ev in events {
                frame = frame.with_event(ev);
            }
            trace.push_frame(frame);
        }

        trace
    }
}

#[test]
fn sheet4_hyper_abilities_oracle_trace_determinism_and_json_roundtrip() {
    let trace = verify_sheet_determinism_and_finiteness(&HyperAbilitiesSheet4Harness, 42)
        .expect("Sheet 4 abilities oracle harness must be strictly finite and deterministic");
    assert_eq!(trace.frames.len(), 240);
    assert_eq!(trace.hz, HYPER_ABILITIES_SIM_HZ);

    // Explicit 0-ULP JSON round-trip check.
    let json = trace.to_json_canonical().expect("canonical JSON encode");
    let decoded = OracleTrace::from_json(&json).expect("canonical JSON decode");
    assert_eq!(trace.trace_digest(), decoded.trace_digest());
    assert!(diff_traces(&trace, &decoded, OracleTolerance::EXACT).passed);

    // Verify key gameplay milestones in recorded frames.
    assert_eq!(trace.frames[0].scalars["hero_max_health"], 300.0);
    assert_eq!(trace.frames[0].scalars["hero_health"], 300.0);
    assert!(trace.frames[24].tags.contains("hero:State.Invulnerable"));
    assert!(trace.frames[16].tags.contains("target:State.Burning"));
    assert!(trace.frames[100].scalars["target_health"] < trace.frames[16].scalars["target_health"]);
    // Vitality aura expires at tick 120 -> MaxHealth returns to 200.0.
    assert_eq!(trace.frames[120].scalars["hero_max_health"], 200.0);

    // Cross-seed divergence check.
    let other = HyperAbilitiesSheet4Harness.run_trace(43);
    let diff = diff_traces(&trace, &other, OracleTolerance::EXACT);
    assert!(!diff.passed);
    assert_eq!(diff.first_divergence.as_ref().map(|d| d.tick), Some(0));
}

#[test]
fn sheet4_abilities_release_throughput_bench() {
    let mut asc = build_combat_asc();
    let mut slash = empty_ability("bench_slash");
    slash.cooldown_ticks = 20;
    slash.costs = vec![ResourceCost {
        attribute: "Stamina".into(),
        amount: 5.0,
    }];
    slash.frame_data = AbilityFrameData {
        startup_ticks: 3,
        active_ticks: 4,
        recovery_ticks: 5,
        iframe_window: Some((3, 7)),
        cancel_after_tick: Some(9),
        hitstop_ticks: 0,
    };
    asc.grant_ability(slash);

    asc.apply_effect(GameplayEffect {
        id: "regen_aura".into(),
        duration: EffectDuration::Infinite,
        period_ticks: Some(10),
        modifiers: vec![AttributeModifier {
            attribute: "Stamina".into(),
            op: ModifierOp::Add,
            magnitude: 5.0,
        }],
        granted_tags: GameplayTagContainer::from_strs(&["Buff.Regen"]),
        max_stacks: 1,
    });
    asc.apply_effect(GameplayEffect {
        id: "might_buff".into(),
        duration: EffectDuration::Infinite,
        period_ticks: None,
        modifiers: vec![
            AttributeModifier {
                attribute: "AttackPower".into(),
                op: ModifierOp::Add,
                magnitude: 15.0,
            },
            AttributeModifier {
                attribute: "AttackPower".into(),
                op: ModifierOp::Multiply,
                magnitude: 1.25,
            },
        ],
        granted_tags: GameplayTagContainer::from_strs(&["Buff.Might"]),
        max_stacks: 1,
    });

    const TICKS: usize = 10_000;
    // Warmup
    for _ in 0..256 {
        asc.step_tick();
        let _ = asc.drain_events();
    }

    let start = Instant::now();
    let mut digest_acc = 0_u64;
    for i in 0..TICKS {
        if i % 25 == 0 {
            let _ = asc.try_activate("bench_slash");
        }
        asc.step_tick();
        let _ = asc.drain_events();
        if i % 100 == 0 {
            digest_acc ^= asc.state_digest();
        }
    }
    let elapsed = start.elapsed();
    black_box(digest_acc);

    let secs = elapsed.as_secs_f64().max(1e-9);
    let ticks_per_sec = (TICKS as f64) / secs;
    let ns_per_tick = (secs * 1e9) / (TICKS as f64);

    eprintln!(
        "HYPER_ABILITIES_BENCH ticks={TICKS} elapsed_ms={:.3} ticks_per_sec={ticks_per_sec:.0} ns_per_tick={ns_per_tick:.1}",
        secs * 1e3
    );

    assert!(asc.attributes.current("Health").unwrap().is_finite());
    assert!(asc.attributes.current("AttackPower").unwrap().is_finite());
    #[cfg(not(debug_assertions))]
    assert!(
        ticks_per_sec >= 50_000.0,
        "foreplay-abilities release throughput {ticks_per_sec:.0} ticks/s fell below 50,000 ticks/s floor"
    );
}

#[test]
fn bench_buffed_100_actors_120_ticks() {
    let make_buffed_actor = || {
        let mut asc = build_combat_asc();
        asc.apply_effect(GameplayEffect {
            id: "regen_aura".into(),
            duration: EffectDuration::Infinite,
            period_ticks: Some(10),
            modifiers: vec![AttributeModifier {
                attribute: "Stamina".into(),
                op: ModifierOp::Add,
                magnitude: 5.0,
            }],
            granted_tags: GameplayTagContainer::from_strs(&["Buff.Regen"]),
            max_stacks: 1,
        });
        asc.apply_effect(GameplayEffect {
            id: "might_buff".into(),
            duration: EffectDuration::Duration { ticks: 600 },
            period_ticks: None,
            modifiers: vec![
                AttributeModifier {
                    attribute: "AttackPower".into(),
                    op: ModifierOp::Add,
                    magnitude: 15.0,
                },
                AttributeModifier {
                    attribute: "AttackPower".into(),
                    op: ModifierOp::Multiply,
                    magnitude: 1.25,
                },
                AttributeModifier {
                    attribute: "MaxHealth".into(),
                    op: ModifierOp::Add,
                    magnitude: 50.0,
                },
            ],
            granted_tags: GameplayTagContainer::from_strs(&["Buff.Might"]),
            max_stacks: 1,
        });
        let _ = asc.drain_events();
        asc
    };

    let mut actors: Vec<AbilitySystemComponent> = (0..100).map(|_| make_buffed_actor()).collect();
    // Warmup
    for a in &mut actors {
        a.step_tick();
        let _ = a.drain_events();
    }

    const ROUNDS: usize = 10;
    const TICKS: usize = 120;
    let start = Instant::now();
    for _ in 0..ROUNDS {
        for _ in 0..TICKS {
            for a in &mut actors {
                a.step_tick();
            }
        }
        for a in &mut actors {
            let _ = a.drain_events();
        }
    }
    let elapsed = start.elapsed();
    let total_actor_ticks = (ROUNDS * TICKS * actors.len()) as f64;
    let ns_per_actor_tick = elapsed.as_secs_f64() * 1e9 / total_actor_ticks;
    let ms_per_100x120 = elapsed.as_secs_f64() * 1e3 / (ROUNDS as f64);
    let digest = actors[0].state_digest();
    black_box(digest);
    eprintln!(
        "ABILITIES_100X120_BENCH ms_per_100x120={ms_per_100x120:.3} ns_per_actor_tick={ns_per_actor_tick:.1} digest=0x{digest:016x}"
    );
}

#[test]
fn dirty_cache_and_zero_clone_recalc_matches_fresh_recalc_bit_exact() {
    // Drive a complex actor through buffs, stacking, periodic ticks, dynamic max scaling,
    // ability activations, expiries, direct external mutations, and serde round-trips.
    // At every step, compare against a freshly deserialized clone (whose cache starts dirty
    // and forces a full recomputation) and verify bit-exact `state_digest()` parity.
    let mut asc = build_combat_asc();
    let mut slash = empty_ability("parity_slash");
    slash.cooldown_ticks = 12;
    slash.costs = vec![ResourceCost {
        attribute: "Stamina".into(),
        amount: 15.0,
    }];
    slash.frame_data = AbilityFrameData {
        startup_ticks: 2,
        active_ticks: 3,
        recovery_ticks: 4,
        iframe_window: Some((2, 5)),
        cancel_after_tick: Some(7),
        hitstop_ticks: 0,
    };
    asc.grant_ability(slash);

    let assert_matches_fresh = |actor: &AbilitySystemComponent, step: &str| {
        let mut fresh = AbilitySystemComponent::new(AttributeSet::new());
        fresh.granted_abilities = actor.granted_abilities.clone();
        fresh.restore(actor.snapshot());
        assert_eq!(
            actor.state_digest(),
            fresh.state_digest(),
            "state_digest mismatch at {step}"
        );
        assert_eq!(actor, &fresh, "PartialEq mismatch at {step}");
    };

    asc.apply_effect(GameplayEffect {
        id: "vitality".into(),
        duration: EffectDuration::Duration { ticks: 25 },
        period_ticks: None,
        modifiers: vec![
            AttributeModifier {
                attribute: "MaxHealth".into(),
                op: ModifierOp::Add,
                magnitude: 100.0,
            },
            AttributeModifier {
                attribute: "AttackPower".into(),
                op: ModifierOp::Add,
                magnitude: 10.0,
            },
            AttributeModifier {
                attribute: "AttackPower".into(),
                op: ModifierOp::Multiply,
                magnitude: 1.5,
            },
        ],
        granted_tags: GameplayTagContainer::from_strs(&["Buff.Vitality"]),
        max_stacks: 3,
    });
    assert_matches_fresh(&asc, "after vitality");

    asc.apply_effect(GameplayEffect {
        id: "regen".into(),
        duration: EffectDuration::Duration { ticks: 35 },
        period_ticks: Some(5),
        modifiers: vec![AttributeModifier {
            attribute: "Stamina".into(),
            op: ModifierOp::Add,
            magnitude: 7.5,
        }],
        granted_tags: GameplayTagContainer::from_strs(&["Buff.Regen"]),
        max_stacks: 1,
    });
    assert_matches_fresh(&asc, "after regen");

    for tick in 0..50 {
        if tick == 4 {
            // Stack vitality again.
            asc.apply_effect(GameplayEffect {
                id: "vitality".into(),
                duration: EffectDuration::Duration { ticks: 25 },
                period_ticks: None,
                modifiers: vec![
                    AttributeModifier {
                        attribute: "MaxHealth".into(),
                        op: ModifierOp::Add,
                        magnitude: 100.0,
                    },
                    AttributeModifier {
                        attribute: "AttackPower".into(),
                        op: ModifierOp::Add,
                        magnitude: 10.0,
                    },
                    AttributeModifier {
                        attribute: "AttackPower".into(),
                        op: ModifierOp::Multiply,
                        magnitude: 1.5,
                    },
                ],
                granted_tags: GameplayTagContainer::from_strs(&["Buff.Vitality"]),
                max_stacks: 3,
            });
        }
        if tick == 8 {
            asc.try_activate("parity_slash").unwrap();
        }
        if tick == 14 {
            // Direct external edit to base attribute while buffed!
            asc.attributes.attributes.get_mut("Health").unwrap().base = 150.0;
        }
        if tick == 18 {
            // Direct external edit to active effect stacks while clean!
            if let Some(eff) = asc.active_effects.iter_mut().find(|e| e.effect.id == "vitality") {
                eff.stacks = 3;
            }
        }
        if tick == 22 {
            // Direct external edit to bound max attribute!
            asc.attributes.attributes.get_mut("MaxHealth").unwrap().base = 180.0;
        }
        if tick == 26 {
            // Direct external poisoning of bounds!
            let mana = asc.attributes.attributes.get_mut("Mana").unwrap();
            mana.min = 300.0;
            mana.max = 50.0;
            mana.base = f64::NAN;
        }
        asc.step_tick();
        assert_matches_fresh(&asc, &format!("tick {tick}"));
    }
}

#[test]
fn periodic_damage_immunity_order_independent_for_two_tick_buff() {
    let immune_eff = || GameplayEffect {
        id: "immune".into(),
        duration: EffectDuration::Duration { ticks: 2 },
        period_ticks: None,
        modifiers: vec![],
        granted_tags: GameplayTagContainer::from_strs(&["Status.DamageImmune"]),
        max_stacks: 1,
    };
    let dot_eff = || GameplayEffect {
        id: "burn_dmg".into(),
        duration: EffectDuration::Duration { ticks: 3 },
        period_ticks: Some(1),
        modifiers: vec![AttributeModifier {
            attribute: "Damage".into(),
            op: ModifierOp::Add,
            magnitude: 25.0,
        }],
        granted_tags: GameplayTagContainer::new(),
        max_stacks: 1,
    };

    // Order A: [DamageImmune(ticks=2), DoT(period=1)]
    let mut asc_a = build_combat_asc();
    asc_a.apply_effect(immune_eff());
    asc_a.apply_effect(dot_eff());

    // Order B: [DoT(period=1), DamageImmune(ticks=2)]
    let mut asc_b = build_combat_asc();
    asc_b.apply_effect(dot_eff());
    asc_b.apply_effect(immune_eff());

    // Tick 1: DamageImmune has remaining_ticks 2 -> 1 (still alive!), so BOTH orders MUST block damage.
    asc_a.step_tick();
    asc_b.step_tick();
    assert_eq!(asc_a.attributes.current("Health"), Some(200.0));
    assert_eq!(asc_b.attributes.current("Health"), Some(200.0));

    // Tick 2: DamageImmune expires (remaining_ticks 1 -> 0), so BOTH orders allow 25.0 damage.
    asc_a.step_tick();
    asc_b.step_tick();
    assert_eq!(asc_a.attributes.current("Health"), Some(175.0));
    assert_eq!(asc_b.attributes.current("Health"), Some(175.0));
}

#[test]
fn attr_input_hash_does_not_collide_add_zero_with_override_two() {
    let mut asc = build_combat_asc();
    asc.apply_effect(GameplayEffect {
        id: "mutable_mod".into(),
        duration: EffectDuration::Infinite,
        period_ticks: None,
        modifiers: vec![AttributeModifier {
            attribute: "AttackPower".into(),
            op: ModifierOp::Add,
            magnitude: 0.0,
        }],
        granted_tags: GameplayTagContainer::new(),
        max_stacks: 1,
    });
    assert_eq!(asc.attributes.current("AttackPower"), Some(20.0));

    // Mutate modifier externally in-place from (Add, 0.0) to (Override, 2.0) while cache is clean.
    // Previously `(2u64).rotate_right(3) == 2.0_f64.to_bits()` collided with `(Add, 0.0)`.
    let m = &mut asc.active_effects[0].effect.modifiers[0];
    m.op = ModifierOp::Override;
    m.magnitude = 2.0;

    asc.step_tick();
    assert_eq!(asc.attributes.current("AttackPower"), Some(2.0));
}
