//! Track E Wave 11: Adversarial Verifier Proptest & Fuzz Suites (`src/wave11_suites.rs`).
//!
//! 7 new adversarial `proptest` & invariant suites (bringing `foreplay-verifier` from 75 -> 82 suites):
//! 1. `prop_mass_city_traffic_no_conflicting_greens_and_vat_64b` (`foreplay-core::mass_city`)
//! 2. `prop_heroic_beam_heat_bounds_and_meteor_aoe_monotonic` (`foreplay-fps::heroic_combat`)
//! 3. `prop_gear_upgrade_pity_guarantee_and_perk_stack_caps` (`foreplay-rpg::perks_upgrades`)
//! 4. `prop_mover2_time_refund_conservation_and_sync_rollback` (`foreplay-physics::mover2`)
//! 5. `prop_statetree_smartobject_mutual_exclusion_and_zonegraph` (`foreplay-ai::statetree_smartobjects`)
//! 6. `prop_pcg_biome_weights_normalized_and_nanite_assembly_cycle_safe` (`foreplay-core::pcg_biome_assemblies`)
//! 7. `prop_arena_kinetic_mouse_zero_aim_assist_and_quake_airstrafe` (`foreplay-fps::arena_kinetic`)

use std::collections::BTreeSet;

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_abilities::{AttributeModifier, GameplayTagContainer, ModifierOp};
use foreplay_ai::blackboard::EntityId;
use foreplay_ai::statetree_smartobjects::{
    ClaimPriority, LaneId, SmartObjectClaimQuery, SmartObjectDef, SmartObjectError,
    SmartObjectRegistry, SmartObjectSlotState, SmartObjectSlotTemplate, ZoneGraphTopology,
    ZoneLane,
};
use foreplay_core::mass_city::{
    EmergencyPreemptionRequest, MovementKind, SignalAspect, TrafficIntersectionController,
    TrafficSignalConfig, VatCrowdInstance,
};
use foreplay_core::pcg_biome_assemblies::{
    AssemblyExpansionConfig, AssemblyScatterPlacement, AssemblyTransform, BiomeTaxonomyResolver,
    ClimateSample, NaniteAssemblyCatalog, NaniteAssemblyPart, NaniteAssemblyPrefab,
    VoronoiBiomeSeed, expand_nanite_assemblies,
};
use foreplay_core::pcg_graph::PcgPoint;
use foreplay_fps::arena_kinetic::{
    AimAssistConfig, AimAssistEnvelope, AimAssistTarget, InputDeviceKind, accelerate_wishdir,
};
use foreplay_fps::heroic_combat::{
    BeamFireInput, BeamWeaponConfig, ContinuousBeamWeapon, MeteorImpact,
};
use foreplay_physics::PhysicsWorldState;
use foreplay_physics::mover2::{
    LayeredMove, MoverController, MoverEvent, MoverFeelSpec, MoverInput, MoverModeId,
};
use foreplay_rpg::perks_upgrades::{
    GearAttributeMapping, GearUpgradeTable, NonlinearCurveParams, PerkDefinition, PerkRegistry,
    PerkSlotColor, PerkSocket, PerkUpgradeError, SynthesizedPerkLoadout, UpgradeableItem,
};
use foreplay_rpg::{Inventory, ItemCatalog, ItemCategory, ItemDef, ItemRarity};

use crate::VerificationReceipt;

// ============================================================================
// Suite 76 (Wave 11.1): MassCity Traffic Signal Isolation & 64-Byte VAT Crowd
// ============================================================================

/// Validates that [`TrafficIntersectionController`] never grants simultaneous green to
/// conflicting perpendicular approaches across arbitrary ticks and emergency preemptions,
/// and that [`VatCrowdInstance`] maintains exact 64-byte GPU layout.
pub fn check_mass_city_traffic_no_conflicting_greens_and_vat_64b(
    n_approaches: u32,
    tick_steps: usize,
    preempt_events: &[(usize, u32, u8, u32, bool)],
) -> Result<(), String> {
    if std::mem::size_of::<VatCrowdInstance>() != 64 {
        return Err(format!(
            "VatCrowdInstance size {} != 64",
            std::mem::size_of::<VatCrowdInstance>()
        ));
    }
    if std::mem::align_of::<VatCrowdInstance>() != 16 {
        return Err(format!(
            "VatCrowdInstance align {} != 16",
            std::mem::align_of::<VatCrowdInstance>()
        ));
    }
    if VatCrowdInstance::default().to_le_bytes().len() != 64 {
        return Err("VatCrowdInstance::to_le_bytes length != 64".into());
    }

    let cfg = TrafficSignalConfig {
        north_south_green_ticks: 6,
        north_south_left_ticks: 4,
        east_west_green_ticks: 6,
        east_west_left_ticks: 4,
        n_approach_green_ticks: 5,
        yellow_ticks: 2,
        mandatory_all_red_ticks: 2,
        pedestrian_scramble_ticks: 4,
        include_left_turn_phases: true,
        include_pedestrian_scramble: true,
        min_green_before_preempt_ticks: 0,
        max_preemption_hold_ticks: 12,
        allow_yellow_dilemma_clearance: true,
        max_dilemma_clear_distance_m: 12.0,
    };

    let mut four_way = TrafficIntersectionController::new_four_way(1, cfg.clone());
    let mut n_way = TrafficIntersectionController::new_n_way(2, n_approaches.clamp(3, 8), cfg);

    let total_ticks = tick_steps.clamp(12, 160);
    let veh_movs = [
        MovementKind::Through,
        MovementKind::RightTurn,
        MovementKind::LeftTurn,
    ];

    for t in 0..total_ticks {
        for &(event_step, approach_raw, prio, ttl, siren_active) in preempt_events {
            if event_step % total_ticks == t {
                let veh_id = 1000 + (approach_raw as u64 % 8);
                let mut req_4 = EmergencyPreemptionRequest::new(veh_id, approach_raw % 4, 2.0);
                req_4.priority = prio.max(1);
                req_4.ttl_ticks = ttl.clamp(1, 20);
                req_4.siren_active = siren_active;
                req_4.movement = veh_movs[approach_raw as usize % veh_movs.len()];
                four_way.request_emergency_preemption(req_4);

                let mut req_n = EmergencyPreemptionRequest::new(
                    veh_id,
                    approach_raw % n_way.num_approaches(),
                    2.0,
                );
                req_n.priority = prio.max(1);
                req_n.ttl_ticks = ttl.clamp(1, 20);
                req_n.siren_active = siren_active;
                n_way.request_emergency_preemption(req_n);
            }
        }

        let _ = four_way.step();
        let _ = n_way.step();

        if four_way.has_conflicting_greens() {
            return Err(format!(
                "4-way controller had conflicting greens at tick {} phase {:?}",
                four_way.tick(),
                four_way.current_phase()
            ));
        }
        if n_way.has_conflicting_greens() {
            return Err(format!(
                "N-way controller had conflicting greens at tick {} phase {:?}",
                n_way.tick(),
                n_way.current_phase()
            ));
        }

        // Explicit perpendicular North/South vs East/West green check on 4-way intersection.
        let ns_green = [0u32, 2].iter().any(|&a| {
            veh_movs
                .iter()
                .any(|&m| four_way.signal_aspect(a, m) == SignalAspect::Green)
        });
        let ew_green = [1u32, 3].iter().any(|&a| {
            veh_movs
                .iter()
                .any(|&m| four_way.signal_aspect(a, m) == SignalAspect::Green)
        });
        if ns_green && ew_green {
            return Err(format!(
                "Simultaneous NS & EW green at tick {} phase {:?}",
                four_way.tick(),
                four_way.current_phase()
            ));
        }
    }

    Ok(())
}

pub fn verify_mass_city_traffic_and_vat_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let events = vec![
            (i, (i % 4) as u32, 1 + (i % 3) as u8, 6, true),
            (i + 7, ((i + 1) % 4) as u32, 2, 5, i % 3 != 0),
            (i + 15, ((i + 2) % 4) as u32, 3, 4, true),
        ];
        if check_mass_city_traffic_no_conflicting_greens_and_vat_64b(
            3 + (i as u32 % 5),
            48 + i * 2,
            &events,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave11_mass_city_traffic_no_conflicting_greens_and_vat_64b".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 77 (Wave 11.2): HeroicCombat Beam Heat Bounds & Meteor AoE Monotonicity
// ============================================================================

/// Validates that [`ContinuousBeamWeapon`] heat remains strictly in `[0.0, 1.0]` across
/// arbitrary fire/vent sequences and [`MeteorImpact::evaluate_aoe`] damage decreases
/// monotonically with radial distance.
#[allow(clippy::too_many_arguments)]
pub fn check_heroic_beam_heat_bounds_and_meteor_aoe_monotonic(
    heat_per_sec: f32,
    passive_cool: f32,
    vent_cool: f32,
    recovery_thresh: f32,
    fire_pattern: &[(bool, bool, f32)],
    blast_radius: f32,
    max_damage: f32,
    falloff_exponent: f32,
    sample_fracs: &[f32],
) -> Result<(), String> {
    let cfg = BeamWeaponConfig {
        heat_per_second: heat_per_sec.clamp(0.0, 4.0),
        passive_cool_per_second: passive_cool.clamp(0.0, 3.0),
        active_vent_cool_per_second: vent_cool.clamp(0.0, 5.0),
        overheat_recovery_threshold: recovery_thresh.clamp(0.0, 0.95),
        ..BeamWeaponConfig::default()
    };
    let mut beam = ContinuousBeamWeapon::new(1, cfg);

    for (tick_idx, &(firing, active_vent, raw_dt)) in fire_pattern.iter().enumerate() {
        let dt = raw_dt.clamp(0.001, 0.25);
        let mut input = BeamFireInput::from_eye_rig(
            Vec3::new(0.0, 1.7, 0.0),
            Vec3::X,
            Vec3::NEG_Z,
            0.065,
            firing,
        );
        input.active_vent = active_vent;

        let was_overheat_locked = beam.overheat_locked;
        let report = beam.step(tick_idx as u64, dt, input, &[], &mut []);
        if !report.heat.is_finite() || report.heat < 0.0 || report.heat > 1.0 {
            return Err(format!(
                "ContinuousBeamWeapon heat {} out of [0.0, 1.0] at tick {tick_idx}",
                report.heat
            ));
        }
        if (beam.heat - report.heat).abs() > 1e-6 {
            return Err(format!(
                "ContinuousBeamWeapon heat mismatch: field={} report={}",
                beam.heat, report.heat
            ));
        }
        if was_overheat_locked && report.is_firing {
            return Err(format!(
                "ContinuousBeamWeapon fired while already overheat_locked at tick {tick_idx}"
            ));
        }
    }

    let radius = blast_radius.clamp(1.0, 100.0);
    let impact = MeteorImpact {
        meteor_id: 1,
        impact_position: Vec3::ZERO,
        blast_radius: radius,
        max_damage: max_damage.clamp(1.0, 500.0),
        max_impulse: 25.0,
        vertical_impulse_bias: 0.4,
        falloff_exponent: falloff_exponent.clamp(0.05, 4.0),
    };

    let mut dists = Vec::with_capacity(sample_fracs.len() + 2);
    dists.push(0.0f32);
    for &f in sample_fracs {
        dists.push(f.clamp(0.0, 1.0) * radius);
    }
    dists.push(radius);
    dists.sort_by(f32::total_cmp);

    let mut prev_damage = f32::INFINITY;
    for (idx, &d) in dists.iter().enumerate() {
        let sample = impact
            .evaluate_aoe(Vec3::new(d, 0.0, 0.0))
            .ok_or_else(|| format!("MeteorImpact returned None inside blast_radius at d={d}"))?;
        if !sample.damage.is_finite()
            || sample.damage < 0.0
            || sample.damage > impact.max_damage + 1e-4
        {
            return Err(format!(
                "MeteorImpact invalid damage {} at d={d}",
                sample.damage
            ));
        }
        if sample.damage > prev_damage + 1e-5 {
            return Err(format!(
                "MeteorImpact damage increased with distance at idx {idx}: prev={prev_damage}, cur={} (d={d})",
                sample.damage
            ));
        }
        prev_damage = sample.damage;
    }

    if impact
        .evaluate_aoe(Vec3::new(radius + 0.5, 0.0, 0.0))
        .is_some()
    {
        return Err("MeteorImpact dealt damage outside blast_radius".into());
    }

    Ok(())
}

pub fn verify_heroic_beam_and_meteor_aoe_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let pattern: Vec<(bool, bool, f32)> = (0..32)
            .map(|k| {
                (
                    (k + i) % 4 != 3,
                    (k + i) % 5 == 4,
                    0.03 + (k % 4) as f32 * 0.04,
                )
            })
            .collect();
        let fracs = vec![0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.99];
        if check_heroic_beam_heat_bounds_and_meteor_aoe_monotonic(
            0.4 + (i % 5) as f32 * 0.2,
            0.15,
            0.7,
            0.25,
            &pattern,
            5.0 + (i % 6) as f32 * 4.0,
            100.0 + i as f32 * 10.0,
            0.5 + (i % 5) as f32 * 0.4,
            &fracs,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave11_heroic_beam_heat_bounds_and_meteor_aoe_monotonic".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 78 (Wave 11.3): RPG Gear Upgrade Pity & Perk Stack Caps
// ============================================================================

/// Validates that reaching `guaranteed_at_pity` never fails an upgrade roll in
/// [`UpgradeableItem::try_upgrade`] and that [`SynthesizedPerkLoadout::synthesize_loadout`]
/// never exceeds [`PerkDefinition::max_active_stacks`].
pub fn check_gear_upgrade_pity_guarantee_and_perk_stack_caps(
    pity_limit: u32,
    base_seed: u64,
    min_success_bps: u16,
    max_active_stacks: u32,
    sockets_per_item: usize,
) -> Result<(), String> {
    let pity = pity_limit.clamp(1, 10);
    let table = GearUpgradeTable::from_nonlinear_curve(
        "mythic_blade",
        NonlinearCurveParams {
            max_tier: 5,
            guaranteed_safe_tiers: 0,
            min_success_chance_bps: min_success_bps.clamp(100, 5_000),
            pity_bonus_bps_per_fail: 0,
            guaranteed_at_pity: Some(pity),
            base_currency_cost: 10,
            currency_exponent: 1.1,
            material_item_id: Some("upgrade_stone".into()),
            base_material_qty: 1,
            material_growth_exponent: 1.0,
            ..NonlinearCurveParams::default()
        },
    )
    .map_err(|e| format!("failed to build upgrade table: {e}"))?;

    let mut catalog = ItemCatalog::new();
    catalog.register(ItemDef {
        id: "upgrade_stone".into(),
        name: "Upgrade Stone".into(),
        category: ItemCategory::Material,
        rarity: ItemRarity::Common,
        max_stack: 999,
        weight: 0.01,
        equip_slot: None,
        equip_effects: vec![],
        granted_ability: None,
    });
    let mut inv = Inventory::new(16, 10_000.0);
    inv.add_item("upgrade_stone", 500, &catalog)
        .map_err(|e| format!("failed to stock inventory: {e}"))?;
    let mut currency = 1_000_000u64;

    let sock_count = sockets_per_item.clamp(1, 4);
    let make_sockets = || vec![PerkSocket::new(PerkSlotColor::Universal); sock_count];
    let mut blade = UpgradeableItem::new(1, "mythic_blade", None, make_sockets());

    while blade.tier < 3 {
        let was_at_pity = blade.consecutive_failures >= pity;
        let outcome = blade
            .try_upgrade(&table, &mut inv, &mut currency, base_seed)
            .map_err(|e| format!("try_upgrade failed unexpectedly: {e}"))?;

        if was_at_pity {
            if !outcome.succeeded || !outcome.guaranteed_by_pity {
                return Err(format!(
                    "Upgrade at pity={pity} failed! outcome={outcome:?}"
                ));
            }
            if outcome.new_tier != outcome.previous_tier + 1 || outcome.consecutive_failures != 0 {
                return Err(format!(
                    "Pity upgrade did not advance tier cleanly: {outcome:?}"
                ));
            }
        }
        if blade.consecutive_failures > pity {
            return Err(format!(
                "consecutive_failures {} exceeded pity limit {pity}",
                blade.consecutive_failures
            ));
        }
    }

    // Perk stack cap validation: both during engrave_perk and during loadout synthesis.
    let stack_cap = max_active_stacks.clamp(1, 5);
    let mut registry = PerkRegistry::new();
    registry.register(PerkDefinition {
        id: "rune_fury".into(),
        name: "Rune of Fury".into(),
        color: PerkSlotColor::Universal,
        required_item_tier: 0,
        max_active_stacks: stack_cap,
        modifiers: vec![AttributeModifier {
            attribute: "AttackPower".into(),
            op: ModifierOp::Add,
            magnitude: 10.0,
        }],
        granted_tags: GameplayTagContainer::from_strs(&["Perk.Fury"]),
        engrave_cost: vec![],
    });

    let mut gear_a = UpgradeableItem::new(10, "mythic_blade", None, make_sockets());
    let mut gear_b = UpgradeableItem::new(11, "mythic_blade", None, make_sockets());
    let mut engraved = 0u32;

    for idx in 0..sock_count {
        match gear_a.engrave_perk(idx, "rune_fury", &registry, &[&gear_b], None) {
            Ok(_) => engraved += 1,
            Err(PerkUpgradeError::UniquePerkStackCapReached { .. }) => {
                if engraved < stack_cap {
                    return Err("UniquePerkStackCapReached before stack_cap".into());
                }
            }
            Err(e) => return Err(format!("unexpected engrave error on gear_a: {e}")),
        }
    }
    for idx in 0..sock_count {
        match gear_b.engrave_perk(idx, "rune_fury", &registry, &[&gear_a], None) {
            Ok(_) => engraved += 1,
            Err(PerkUpgradeError::UniquePerkStackCapReached { .. }) => {
                if engraved < stack_cap {
                    return Err("UniquePerkStackCapReached before stack_cap on gear_b".into());
                }
            }
            Err(e) => return Err(format!("unexpected engrave error on gear_b: {e}")),
        }
    }
    if engraved > stack_cap {
        return Err(format!("engrave_perk allowed {engraved} > cap {stack_cap}"));
    }

    // Also force-populate all sockets (simulating deserialized over-stacked items) and verify
    // SynthesizedPerkLoadout::synthesize_loadout strictly enforces max_active_stacks.
    for sock in &mut gear_a.sockets {
        sock.engraved_perk_id = Some("rune_fury".into());
    }
    for sock in &mut gear_b.sockets {
        sock.engraved_perk_id = Some("rune_fury".into());
    }
    let loadout = SynthesizedPerkLoadout::synthesize_loadout(
        &[(&gear_a, &table), (&gear_b, &table)],
        &registry,
        &GearAttributeMapping::default(),
    );
    let active_count = loadout
        .active_perk_counts
        .get("rune_fury")
        .copied()
        .unwrap_or(0);
    if active_count > stack_cap {
        return Err(format!(
            "SynthesizedPerkLoadout active stacks {active_count} exceeded cap {stack_cap}"
        ));
    }
    let expected_active = stack_cap.min((sock_count * 2) as u32);
    if active_count != expected_active {
        return Err(format!(
            "SynthesizedPerkLoadout active stacks {active_count} != expected {expected_active}"
        ));
    }

    Ok(())
}

pub fn verify_gear_upgrade_pity_and_perk_caps_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        if check_gear_upgrade_pity_guarantee_and_perk_stack_caps(
            1 + (i as u32 % 6),
            0xDEAD_BEEF_0000 + i as u64,
            200 + (i as u16 * 150),
            1 + (i as u32 % 4),
            1 + (i % 4),
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave11_gear_upgrade_pity_guarantee_and_perk_stack_caps".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 80 (Wave 11.4): Mover 2.0 Time Refund Conservation & Sync Rollback
// ============================================================================

/// Validates that [`MoverController::step`] conserves frame time across mid-tick
/// `Falling -> Walking` landings and that [`MoverSyncState`] preserves bit-exact equality
/// across snapshot save/restore rollback cycles.
pub fn check_mover2_time_refund_conservation_and_sync_rollback(
    fall_frac: f32,
    fall_speed: f32,
    dt_s: f32,
    move_intent_xz: [f32; 2],
    rollback_inputs: &[(f32, f32, bool, bool)],
) -> Result<(), String> {
    let mut world = PhysicsWorldState::new();
    world.add_static_aabb(
        Vec3::new(-100.0, -2.0, -100.0),
        Vec3::new(100.0, 0.0, 100.0),
    );

    let feel = MoverFeelSpec::default();
    let dt = dt_s.clamp(0.012, 0.05);
    let dt_ms = dt * 1000.0;
    let v_down = fall_speed.clamp(6.0, 24.0);
    // Position just above floor top (y = 0.0 + capsule_radius) so impact occurs mid-tick.
    let gap = (v_down * dt * fall_frac.clamp(0.2, 0.65)).max(0.01);
    let start_pos = Vec3::new(0.0, feel.capsule_radius + gap, 0.0);

    let mut flyer_lander = MoverController::new(start_pos, MoverModeId::Falling, feel);
    flyer_lander.sync.velocity = Vec3::new(0.0, -v_down, 0.0);

    let input = MoverInput {
        move_intent: Vec3::new(
            move_intent_xz[0].clamp(-1.0, 1.0),
            0.0,
            move_intent_xz[1].clamp(-1.0, 1.0),
        ),
        ..MoverInput::default()
    };
    let out = flyer_lander.step(&input, &world, dt);

    if flyer_lander.sync.active_mode != MoverModeId::Walking || !flyer_lander.sync.is_grounded {
        return Err(format!(
            "Mid-tick landing did not settle into Walking: mode={:?}, grounded={}",
            flyer_lander.sync.active_mode, flyer_lander.sync.is_grounded
        ));
    }
    if out.substeps_executed < 2 {
        return Err(format!(
            "Expected >= 2 substeps on mid-tick landing, got {}",
            out.substeps_executed
        ));
    }

    let landed_refund = out.events.iter().find_map(|ev| match *ev {
        MoverEvent::Landed { refunded_ms, .. } => Some(refunded_ms),
        _ => None,
    });
    let Some(refund_ms) = landed_refund else {
        return Err("Missing MoverEvent::Landed on mid-tick landing".into());
    };
    if !refund_ms.is_finite() || refund_ms <= 0.0 || refund_ms >= dt_ms {
        return Err(format!("Invalid refunded_ms={refund_ms} for dt_ms={dt_ms}"));
    }
    if !out.total_refunded_ms.is_finite() || out.total_refunded_ms > dt_ms + 1e-3 {
        return Err(format!(
            "Total refunded time {} exceeded dt_ms {dt_ms}",
            out.total_refunded_ms
        ));
    }
    if !flyer_lander.sync.position.is_finite() || !flyer_lander.sync.velocity.is_finite() {
        return Err("MoverController emitted non-finite kinematics after refund".into());
    }

    // Bit-exact MoverSyncState save/restore rollback verification.
    let mut ctrl = MoverController::new(
        Vec3::new(0.0, feel.capsule_radius, 0.0),
        MoverModeId::Walking,
        feel,
    );
    let snap_t0 = ctrl.snapshot_sync_state();
    let hash_t0 = snap_t0.state_hash_u64();

    let fixed_dt = 1.0 / 60.0;
    let auth_seq: Vec<MoverInput> = rollback_inputs
        .iter()
        .map(|&(ix, iz, jump, slide)| MoverInput {
            move_intent: Vec3::new(ix.clamp(-1.0, 1.0), 0.0, iz.clamp(-1.0, 1.0)),
            jump_just_pressed: jump,
            jump_held: jump,
            crouch_or_slide_pressed: slide,
            ..MoverInput::default()
        })
        .collect();

    for inp in &auth_seq {
        let _ = ctrl.step(inp, &world, fixed_dt);
    }
    let expected_end = ctrl.snapshot_sync_state();
    let expected_hash = expected_end.state_hash_u64();

    // Restore to t0, inject diverging DashBurst + inputs, then restore again and replay.
    ctrl.restore_sync_state(snap_t0);
    if !ctrl.sync.bit_exact_eq(&snap_t0) || ctrl.sync.state_hash_u64() != hash_t0 {
        return Err("Immediate restore_sync_state failed bit_exact_eq".into());
    }
    ctrl.queue_layered_move(LayeredMove::DashBurst {
        direction: Vec3::X,
        speed: 18.0,
        duration_ticks: 3,
    });
    for _ in 0..4 {
        let _ = ctrl.step(
            &MoverInput {
                move_intent: Vec3::NEG_X,
                ..MoverInput::default()
            },
            &world,
            fixed_dt,
        );
    }

    ctrl.restore_sync_state(snap_t0);
    if !ctrl.sync.bit_exact_eq(&snap_t0) || ctrl.sync.state_hash_u64() != hash_t0 {
        return Err("Post-divergence restore_sync_state failed bit_exact_eq".into());
    }
    for inp in &auth_seq {
        let _ = ctrl.step(inp, &world, fixed_dt);
    }
    if !ctrl.sync.bit_exact_eq(&expected_end) || ctrl.sync.state_hash_u64() != expected_hash {
        return Err("Rollback replay MoverSyncState diverged from bit-exact ground truth".into());
    }

    Ok(())
}

pub fn verify_mover2_time_refund_and_rollback_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let seq: Vec<(f32, f32, bool, bool)> = (0..12)
            .map(|k| {
                let a = ((k + i) as f32) * 0.45;
                (a.sin(), a.cos(), k % 5 == 0, k % 7 == 3)
            })
            .collect();
        if check_mover2_time_refund_conservation_and_sync_rollback(
            0.25 + (i % 5) as f32 * 0.08,
            8.0 + (i % 6) as f32 * 2.5,
            0.016 + (i % 3) as f32 * 0.008,
            [(i as f32 * 0.3).cos(), (i as f32 * 0.3).sin()],
            &seq,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave11_mover2_time_refund_conservation_and_sync_rollback".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 81 (Wave 11.5): StateTree SmartObjects Mutual Exclusion & ZoneGraph
// ============================================================================

/// Validates that [`SmartObjectRegistry`] never permits two distinct agents to simultaneously
/// own the same slot, rejects stale displaced handles, and enforces closed/directional lane
/// gating in [`ZoneGraphTopology`].
pub fn check_statetree_smartobject_mutual_exclusion_and_zonegraph(
    num_slots: usize,
    ops: &[(u8, u8, u8, bool)],
    close_middle_lane: bool,
) -> Result<(), String> {
    let slots_n = num_slots.clamp(1, 4);
    let mut def = SmartObjectDef::new("workbench").with_activity_tag("work");
    for s in 0..slots_n {
        def = def.with_slot(
            SmartObjectSlotTemplate::new(
                format!("slot_{s}"),
                "bench",
                Vec3::new(s as f32, 0.0, 0.0),
            )
            .with_reservation_ttl_ticks(6),
        );
    }

    let mut registry = SmartObjectRegistry::new();
    let obj_a = registry.register_object(&def, Vec3::ZERO, Quat::IDENTITY);
    let obj_b = registry.register_object(&def, Vec3::new(10.0, 0.0, 0.0), Quat::IDENTITY);

    let prios = [
        ClaimPriority::Low,
        ClaimPriority::Normal,
        ClaimPriority::High,
    ];
    let mut issued_handles = Vec::new();

    for &(op_raw, agent_raw, prio_raw, advance) in ops {
        let agent = EntityId(1 + u64::from(agent_raw % 4));
        let prio = prios[prio_raw as usize % prios.len()];

        match op_raw % 5 {
            0 => {
                let query = SmartObjectClaimQuery {
                    agent_id: agent,
                    query_pos: Vec3::ZERO,
                    required_tags: vec!["work".into()],
                    user_tags: BTreeSet::new(),
                    max_distance: None,
                    priority: prio,
                    reservation_ttl_ticks: Some(6),
                };
                if let Some(handle) = registry.find_and_claim_slot_filtered(&query) {
                    issued_handles.push(handle);
                }
            }
            1 => {
                if !issued_handles.is_empty() {
                    let h = issued_handles[agent_raw as usize % issued_handles.len()];
                    let _ = registry.begin_use_slot(h);
                }
            }
            2 => {
                if !issued_handles.is_empty() {
                    let h = issued_handles[agent_raw as usize % issued_handles.len()];
                    let _ = registry.use_slot(h);
                }
            }
            3 => {
                if !issued_handles.is_empty() {
                    let h = issued_handles[agent_raw as usize % issued_handles.len()];
                    let _ = registry.release_slot(h);
                }
            }
            _ => {
                // Attempt direct Normal-priority claim on (obj_a, 0) and assert mutual exclusion if occupied/held by another.
                let slot_zero_owner = registry
                    .objects
                    .get(&obj_a)
                    .and_then(|o| o.slots.first())
                    .map(|s| s.state);
                let res = registry.claim_slot(obj_a, 0, agent, ClaimPriority::Normal, Some(6));
                if let Some(state) = slot_zero_owner {
                    match state {
                        SmartObjectSlotState::Occupied { .. } => {
                            if !matches!(res, Err(SmartObjectError::SlotUnavailable { .. })) {
                                return Err(
                                    "claim_slot succeeded on an already Occupied slot".into()
                                );
                            }
                        }
                        SmartObjectSlotState::Claimed {
                            agent_id: holder,
                            priority: holder_prio,
                            ..
                        } if (holder == agent || ClaimPriority::Normal <= holder_prio)
                            && !matches!(res, Err(SmartObjectError::SlotUnavailable { .. })) =>
                        {
                            return Err("claim_slot bypassed same-or-higher-priority holder".into());
                        }
                        _ => {}
                    }
                }
                if let Ok(h) = res {
                    issued_handles.push(h);
                }
            }
        }

        if advance {
            let _ = registry.step_tick();
        }

        // Invariant: for every slot on obj_a & obj_b, at most one active handle in issued_handles matches its current owner & generation,
        // and any handle belonging to a DIFFERENT agent must fail begin_use_slot/use_slot.
        for obj_id in [obj_a, obj_b] {
            let slot_states: Vec<SmartObjectSlotState> = registry
                .objects
                .get(&obj_id)
                .ok_or("missing spawned SmartObject")?
                .slots
                .iter()
                .map(|s| s.state)
                .collect();
            for (slot_idx, state) in slot_states.into_iter().enumerate() {
                let active_owner = match state {
                    SmartObjectSlotState::Free => None,
                    SmartObjectSlotState::Claimed {
                        agent_id,
                        claim_generation,
                        ..
                    }
                    | SmartObjectSlotState::Occupied {
                        agent_id,
                        claim_generation,
                        ..
                    } => Some((agent_id, claim_generation)),
                };
                if let Some((owner_agent, owner_gen)) = active_owner {
                    for &h in &issued_handles {
                        if h.object_id == obj_id
                            && h.slot_index == slot_idx
                            && (h.agent_id != owner_agent || h.claim_generation != owner_gen)
                        {
                            // Stale handle must NOT be allowed to use_slot or release_slot.
                            if matches!(state, SmartObjectSlotState::Claimed { .. })
                                && registry.begin_use_slot(h).is_ok()
                            {
                                return Err(format!(
                                    "Stale handle {h:?} hijacked slot owned by {owner_agent:?}"
                                ));
                            }
                            if registry.release_slot(h) {
                                return Err(format!(
                                    "Stale handle {h:?} released slot owned by {owner_agent:?}"
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    // ZoneGraphTopology closed-lane & opposite-direction passing-lane exclusion.
    let mut zg = ZoneGraphTopology::new();
    let l1 = zg.add_lane(ZoneLane::new(
        LaneId(1),
        1,
        vec![Vec3::ZERO, Vec3::new(0.0, 0.0, 10.0)],
        3.5,
        15.0,
    ));
    let l2 = zg.add_lane(ZoneLane::new(
        LaneId(2),
        1,
        vec![Vec3::new(0.0, 0.0, 10.0), Vec3::new(0.0, 0.0, 20.0)],
        3.5,
        15.0,
    ));
    let l3 = zg.add_lane(ZoneLane::new(
        LaneId(3),
        1,
        vec![Vec3::new(0.0, 0.0, 20.0), Vec3::new(0.0, 0.0, 30.0)],
        3.5,
        15.0,
    ));
    let l4 = zg.add_lane(ZoneLane::new(
        LaneId(4),
        1,
        vec![Vec3::new(3.5, 0.0, 10.0), Vec3::new(3.5, 0.0, 20.0)],
        3.5,
        20.0,
    ));
    let l_opp = zg.add_lane(ZoneLane::new(
        LaneId(5),
        1,
        vec![Vec3::new(-3.5, 0.0, 20.0), Vec3::new(-3.5, 0.0, 10.0)],
        3.5,
        20.0,
    ));

    zg.connect_sequential(l1, l2);
    zg.connect_sequential(l2, l3);
    zg.connect_sequential(l1, l4);
    zg.connect_sequential(l4, l3);
    zg.connect_adjacent_lanes(l2, l4, false);
    zg.connect_adjacent_lanes(l_opp, l2, true);
    if close_middle_lane {
        zg.set_lane_closed(l2, true);
    }

    if let Some(route) = zg.route_lanes(l1, l3, &[], true) {
        for &lane_id in &route.lanes {
            let lane = zg.lane(lane_id).ok_or("route contains unknown lane")?;
            if lane.closed {
                return Err(format!("ZoneGraph route traversed closed lane {lane_id:?}"));
            }
        }
    }
    if close_middle_lane && zg.find_adjacent_passing_lane(l4, &[], true).is_some() {
        return Err("find_adjacent_passing_lane returned closed or opposite-direction lane".into());
    }

    Ok(())
}

pub fn verify_statetree_smartobject_and_zonegraph_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let ops: Vec<(u8, u8, u8, bool)> = (0..28)
            .map(|k| {
                (
                    ((k + i) % 5) as u8,
                    ((k * 3 + i) % 4) as u8,
                    ((k + i) % 3) as u8,
                    k % 4 == 3,
                )
            })
            .collect();
        if check_statetree_smartobject_mutual_exclusion_and_zonegraph(1 + (i % 4), &ops, i % 2 == 0)
            .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave11_statetree_smartobject_mutual_exclusion_and_zonegraph".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 82 (Wave 11.6): PCG Biome Weights Normalized & Nanite Assembly Cycles
// ============================================================================

/// Validates that [`BiomeTaxonomyResolver`] normalized weights always sum to `1.0 +- 1e-4`
/// across climate, Voronoi, and hybrid queries, and that [`expand_nanite_assemblies`]
/// terminates safely when given cyclic sub-assembly graphs.
#[allow(clippy::too_many_arguments)]
pub fn check_pcg_biome_weights_normalized_and_nanite_assembly_cycle_safe(
    climate: ClimateSample,
    pos_xz: [f32; 2],
    falloff_m: f32,
    softness: f32,
    spatial_blend: f32,
    max_active_biomes: usize,
    max_hierarchy_depth: usize,
    max_total_instances: usize,
) -> Result<(), String> {
    let mut resolver =
        BiomeTaxonomyResolver::with_default_world_presets(falloff_m.clamp(0.0, 80.0));
    resolver.climate_ecotone_softness = softness.clamp(0.02, 4.0);
    resolver.max_active_biomes = max_active_biomes % 6;

    resolver.add_voronoi_seed(VoronoiBiomeSeed::new(
        "tropical_caribbean_coast",
        [0.0, 0.0],
    ));
    resolver.add_voronoi_seed(VoronoiBiomeSeed::new(
        "volcanic_basalt_caldera",
        [50.0, 10.0],
    ));
    resolver.add_voronoi_seed(VoronoiBiomeSeed::new("alpine_forest", [-35.0, 45.0]));

    let results = [
        ("climate", resolver.evaluate_climate(climate)),
        ("voronoi", resolver.evaluate_spatial_voronoi(pos_xz)),
        (
            "hybrid",
            resolver.evaluate_hybrid(pos_xz, climate, spatial_blend.clamp(0.0, 1.0)),
        ),
    ];

    for (label, res) in results {
        if res.weights.is_empty() {
            return Err(format!(
                "BiomeTaxonomyResolver ({label}) returned empty weights"
            ));
        }
        let sum = res.total_weight();
        if !sum.is_finite() || (sum - 1.0).abs() > 1e-4 {
            return Err(format!(
                "BiomeTaxonomyResolver ({label}) weight sum {sum} != 1.0 +- 1e-4"
            ));
        }
        for w in &res.weights {
            if !w.weight.is_finite() || w.weight <= 0.0 || w.weight > 1.0 + 1e-4 {
                return Err(format!(
                    "BiomeTaxonomyResolver ({label}) invalid weight {} for {}",
                    w.weight, w.biome_id
                ));
            }
        }
        if res.dominant_biome_id != res.weights[0].biome_id {
            return Err(format!(
                "BiomeTaxonomyResolver ({label}) dominant_biome_id mismatch"
            ));
        }
    }

    // Cyclic NaniteAssemblyCatalog: CycleA -> CycleB -> CycleA + self-reference CycleA -> CycleA.
    let mut catalog = NaniteAssemblyCatalog::new();
    catalog.register(NaniteAssemblyPrefab {
        assembly_id: "CycleA".into(),
        default_lod_max_distance: 150.0,
        parts: vec![
            NaniteAssemblyPart::leaf("CoreA", 101, 0, AssemblyTransform::IDENTITY, 120.0),
            NaniteAssemblyPart::sub_assembly(
                "MountB",
                "CycleB",
                AssemblyTransform::from_trs(Vec3::X, Quat::IDENTITY, Vec3::ONE),
            ),
            NaniteAssemblyPart::sub_assembly("SelfLoop", "CycleA", AssemblyTransform::IDENTITY),
        ],
    });
    catalog.register(NaniteAssemblyPrefab {
        assembly_id: "CycleB".into(),
        default_lod_max_distance: 150.0,
        parts: vec![
            NaniteAssemblyPart::leaf("CoreB", 102, 1, AssemblyTransform::IDENTITY, 120.0),
            NaniteAssemblyPart::sub_assembly(
                "MountA",
                "CycleA",
                AssemblyTransform::from_trs(Vec3::Z, Quat::IDENTITY, Vec3::ONE),
            ),
        ],
    });

    let cfg = AssemblyExpansionConfig {
        max_hierarchy_depth: max_hierarchy_depth.clamp(1, 16),
        max_total_instances: max_total_instances.clamp(1, 256),
        scale_lod_with_instance: true,
    };
    let placements = vec![
        AssemblyScatterPlacement::from_pcg_point(
            PcgPoint {
                position: Vec3::new(pos_xz[0], 0.0, pos_xz[1]),
                seed: 42,
                ..PcgPoint::default()
            },
            "CycleA",
        ),
        AssemblyScatterPlacement::from_pcg_point(
            PcgPoint {
                position: Vec3::new(-pos_xz[0], 2.0, -pos_xz[1]),
                seed: 99,
                ..PcgPoint::default()
            },
            "CycleB",
        ),
    ];

    let batch = expand_nanite_assemblies(&placements, &catalog, &cfg);
    if batch.total_instances == 0 || batch.total_instances > cfg.max_total_instances {
        return Err(format!(
            "Cyclic Nanite assembly expansion produced invalid count {}",
            batch.total_instances
        ));
    }
    for bucket in batch.buckets.values() {
        for inst in &bucket.instances {
            if !inst.world_transform.translation.is_finite()
                || !inst.world_transform.scale.is_finite()
                || !inst.world_transform.rotation.is_finite()
                || !inst.lod_max_distance.is_finite()
            {
                return Err("Expanded cyclic Nanite instance had non-finite transform/LOD".into());
            }
        }
    }

    Ok(())
}

pub fn verify_pcg_biome_and_nanite_cycle_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let climate = ClimateSample {
            temperature: (i % 11) as f32 * 0.1,
            moisture: ((i * 3) % 11) as f32 * 0.1,
            altitude: (i as f32) * 25.0,
            volcanic_ash: ((i * 7) % 10) as f32 * 0.1,
        };
        if check_pcg_biome_weights_normalized_and_nanite_assembly_cycle_safe(
            climate,
            [(i as f32 - 12.0) * 6.0, ((i % 7) as f32 - 3.0) * 9.0],
            (i % 5) as f32 * 10.0,
            0.05 + (i % 6) as f32 * 0.3,
            (i % 5) as f32 * 0.25,
            i % 6,
            1 + (i % 8),
            4 + (i % 32),
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave11_pcg_biome_weights_normalized_and_nanite_assembly_cycle_safe".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 83 (Wave 11.7): Arena Kinetic Mouse Zero Aim-Assist & Quake Air-Strafe
// ============================================================================

/// Validates that [`InputDeviceKind::MouseKeyboard`] produces exact `0.0` deflection/nudge
/// and exact `1.0` friction across 100% of random inputs, and that 90° perpendicular
/// [`accelerate_wishdir`] never decreases horizontal speed.
#[allow(clippy::too_many_arguments)]
pub fn check_arena_kinetic_mouse_zero_aim_assist_and_quake_airstrafe(
    aim_origin: [f32; 3],
    aim_dir: [f32; 3],
    raw_look_delta: [f32; 2],
    move_stick: [f32; 2],
    ads_alpha: f32,
    dt: f32,
    target_dist: f32,
    vel_xz: [f32; 2],
    vel_y: f32,
    wish_speed: f32,
    accel: f32,
    flip_side: bool,
) -> Result<(), String> {
    let envelope = AimAssistEnvelope::new(AimAssistConfig {
        enabled: true,
        adhesion_friction_strength: 0.9,
        rotational_assist_strength: 0.8,
        max_rotational_rate_deg_per_sec: 45.0,
        friction_cone_deg: 25.0,
        magnetism_cone_deg: 15.0,
        magnetism_strength: 1.0,
        optimal_range_min_m: 1.0,
        optimal_range_max_m: 100.0,
        range_falloff_tail_m: 20.0,
        require_active_input_for_rotation: false,
    });

    let origin = Vec3::new(aim_origin[0], aim_origin[1], aim_origin[2]);
    let dir = Vec3::new(aim_dir[0], aim_dir[1], aim_dir[2]).normalize_or(Vec3::NEG_Z);
    let up_ref = if dir.y.abs() > 0.95 { Vec3::Z } else { Vec3::Y };
    let side = dir.cross(up_ref).normalize_or(Vec3::X);
    let dist = target_dist.clamp(2.0, 80.0);
    // Target placed ~1.5° off aim_dir inside the cone so gamepad assist would engage.
    let target_pos = origin + (dir + side * 0.025).normalize() * dist;
    let targets = [AimAssistTarget {
        target_id: 77,
        center: target_pos,
        radius: 0.6,
    }];

    let raw_delta = Vec2::new(raw_look_delta[0], raw_look_delta[1]);
    let stick = Vec2::new(move_stick[0], move_stick[1]);
    let reticle = envelope.evaluate_reticle_assist(
        InputDeviceKind::MouseKeyboard,
        origin,
        dir,
        raw_delta,
        stick,
        &targets,
        ads_alpha,
        dt.clamp(0.001, 0.1),
    );
    if reticle.friction_scale.to_bits() != 1.0_f32.to_bits() {
        return Err(format!(
            "MouseKeyboard friction_scale {} != 1.0",
            reticle.friction_scale
        ));
    }
    if reticle.rotational_nudge_deg.x != 0.0 || reticle.rotational_nudge_deg.y != 0.0 {
        return Err(format!(
            "MouseKeyboard rotational_nudge_deg {:?} != ZERO",
            reticle.rotational_nudge_deg
        ));
    }
    if reticle.effective_look_delta_deg != raw_delta || reticle.engaged_target_id.is_some() {
        return Err("MouseKeyboard modified look delta or engaged target".into());
    }

    let mag =
        envelope.apply_bullet_magnetism(InputDeviceKind::MouseKeyboard, origin, dir, &targets);
    if mag.deflection_deg != 0.0
        || mag.target_id.is_some()
        || (mag.adjusted_dir - dir).length() > 1e-6
    {
        return Err(format!(
            "MouseKeyboard bullet magnetism deflected shot: {mag:?}"
        ));
    }

    // 90° Quake/Source air-strafe invariant: perpendicular wish_dir never decreases horizontal speed.
    let mut vx = vel_xz[0];
    let mut vz = vel_xz[1];
    if vx * vx + vz * vz < 1e-4 {
        vx = 5.0;
        vz = 0.0;
    }
    let vel = Vec3::new(vx, vel_y, vz);
    let wish_dir = if flip_side {
        Vec3::new(-vel.z, 0.0, vel.x)
    } else {
        Vec3::new(vel.z, 0.0, -vel.x)
    };

    let next = accelerate_wishdir(
        vel,
        wish_dir,
        wish_speed.clamp(0.5, 25.0),
        accel.clamp(1.0, 60.0),
        dt.clamp(0.001, 0.05),
    );
    if !next.is_finite() || next.y.to_bits() != vel.y.to_bits() {
        return Err(format!(
            "accelerate_wishdir altered Y or produced non-finite: {next:?}"
        ));
    }
    let prev_h = Vec2::new(vel.x, vel.z).length();
    let next_h = Vec2::new(next.x, next.z).length();
    if next_h + 1e-5 < prev_h {
        return Err(format!(
            "90-deg accelerate_wishdir decreased horizontal speed: prev={prev_h}, next={next_h}"
        ));
    }

    Ok(())
}

pub fn verify_arena_kinetic_mouse_and_airstrafe_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let a = i as f32 * 0.37;
        if check_arena_kinetic_mouse_zero_aim_assist_and_quake_airstrafe(
            [a.sin() * 5.0, 1.7, a.cos() * 5.0],
            [a.cos(), (a * 0.5).sin() * 0.3, a.sin()],
            [a.sin() * 12.0, a.cos() * 8.0],
            [a.cos(), a.sin()],
            (i % 2) as f32,
            0.016,
            5.0 + (i % 8) as f32 * 8.0,
            [a.cos() * 8.0, a.sin() * 8.0],
            (i as f32 - 12.0) * 0.5,
            3.0 + (i % 5) as f32 * 2.0,
            24.0,
            i % 2 == 0,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave11_arena_kinetic_mouse_zero_aim_assist_and_quake_airstrafe".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Adversarial Proptest Suites (Wave 11)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 64,
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        /// Wave 11.1: MassCity TrafficIntersectionController never grants conflicting greens & VatCrowdInstance == 64B.
        #[test]
        fn prop_mass_city_traffic_no_conflicting_greens_and_vat_64b(
            n_approaches in 3u32..=8,
            tick_steps in 16usize..=120,
            preempt_events in prop::collection::vec(
                (0usize..120, 0u32..8, 1u8..=5, 1u32..=20, any::<bool>()),
                0..=8,
            ),
        ) {
            let res = check_mass_city_traffic_no_conflicting_greens_and_vat_64b(
                n_approaches,
                tick_steps,
                &preempt_events,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 11.2: ContinuousBeamWeapon heat in [0, 1] & MeteorImpact radial damage monotonic.
        #[test]
        fn prop_heroic_beam_heat_bounds_and_meteor_aoe_monotonic(
            heat_per_sec in 0.0f32..3.0,
            passive_cool in 0.0f32..2.0,
            vent_cool in 0.0f32..4.0,
            recovery_thresh in 0.0f32..0.95,
            fire_pattern in prop::collection::vec((any::<bool>(), any::<bool>(), 0.002f32..0.2), 4..=40),
            blast_radius in 1.0f32..80.0,
            max_damage in 1.0f32..500.0,
            falloff_exponent in 0.1f32..3.5,
            sample_fracs in prop::collection::vec(0.0f32..1.0, 2..=16),
        ) {
            let res = check_heroic_beam_heat_bounds_and_meteor_aoe_monotonic(
                heat_per_sec,
                passive_cool,
                vent_cool,
                recovery_thresh,
                &fire_pattern,
                blast_radius,
                max_damage,
                falloff_exponent,
                &sample_fracs,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 11.3: Gear upgrade pity guarantee & synthesized perk stack caps.
        #[test]
        fn prop_gear_upgrade_pity_guarantee_and_perk_stack_caps(
            pity_limit in 1u32..=8,
            base_seed in any::<u64>(),
            min_success_bps in 100u16..=4_500,
            max_active_stacks in 1u32..=5,
            sockets_per_item in 1usize..=4,
        ) {
            let res = check_gear_upgrade_pity_guarantee_and_perk_stack_caps(
                pity_limit,
                base_seed,
                min_success_bps,
                max_active_stacks,
                sockets_per_item,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 11.4: Mover 2.0 mid-tick time refund conservation & bit-exact MoverSyncState rollback.
        #[test]
        fn prop_mover2_time_refund_conservation_and_sync_rollback(
            fall_frac in 0.2f32..0.65,
            fall_speed in 6.0f32..24.0,
            dt_s in 0.012f32..0.05,
            ix in -1.0f32..1.0,
            iz in -1.0f32..1.0,
            rollback_inputs in prop::collection::vec(
                (-1.0f32..1.0, -1.0f32..1.0, any::<bool>(), any::<bool>()),
                2..=16,
            ),
        ) {
            let res = check_mover2_time_refund_conservation_and_sync_rollback(
                fall_frac,
                fall_speed,
                dt_s,
                [ix, iz],
                &rollback_inputs,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 11.5: StateTree SmartObjectRegistry mutual exclusion & ZoneGraph lane gating.
        #[test]
        fn prop_statetree_smartobject_mutual_exclusion_and_zonegraph(
            num_slots in 1usize..=4,
            ops in prop::collection::vec((0u8..10, 0u8..16, 0u8..6, any::<bool>()), 4..=40),
            close_middle_lane in any::<bool>(),
        ) {
            let res = check_statetree_smartobject_mutual_exclusion_and_zonegraph(
                num_slots,
                &ops,
                close_middle_lane,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 11.6: BiomeTaxonomyResolver weights sum to 1.0 +- 1e-4 & cyclic Nanite assembly safety.
        #[test]
        fn prop_pcg_biome_weights_normalized_and_nanite_assembly_cycle_safe(
            temperature in -0.5f32..1.5,
            moisture in -0.5f32..1.5,
            altitude in -100.0f32..1200.0,
            volcanic_ash in 0.0f32..1.5,
            px in -100.0f32..100.0,
            pz in -100.0f32..100.0,
            falloff_m in 0.0f32..80.0,
            softness in 0.02f32..4.0,
            spatial_blend in 0.0f32..1.0,
            max_active_biomes in 0usize..6,
            max_hierarchy_depth in 1usize..=12,
            max_total_instances in 1usize..=200,
        ) {
            let climate = ClimateSample {
                temperature,
                moisture,
                altitude,
                volcanic_ash,
            };
            let res = check_pcg_biome_weights_normalized_and_nanite_assembly_cycle_safe(
                climate,
                [px, pz],
                falloff_m,
                softness,
                spatial_blend,
                max_active_biomes,
                max_hierarchy_depth,
                max_total_instances,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 11.7: MouseKeyboard zero aim assist & 90-degree Quake air-strafe speed conservation.
        #[test]
        fn prop_arena_kinetic_mouse_zero_aim_assist_and_quake_airstrafe(
            ox in -50.0f32..50.0,
            oy in -10.0f32..50.0,
            oz in -50.0f32..50.0,
            dx in -1.0f32..1.0,
            dy in -0.5f32..0.5,
            dz in -1.0f32..1.0,
            lx in -50.0f32..50.0,
            ly in -50.0f32..50.0,
            sx in -1.0f32..1.0,
            sy in -1.0f32..1.0,
            ads_alpha in 0.0f32..1.0,
            dt in 0.002f32..0.05,
            target_dist in 2.0f32..80.0,
            vx in -20.0f32..20.0,
            vz in -20.0f32..20.0,
            vy in -20.0f32..20.0,
            wish_speed in 0.5f32..25.0,
            accel in 1.0f32..60.0,
            flip_side in any::<bool>(),
        ) {
            let res = check_arena_kinetic_mouse_zero_aim_assist_and_quake_airstrafe(
                [ox, oy, oz],
                [dx, dy, dz],
                [lx, ly],
                [sx, sy],
                ads_alpha,
                dt,
                target_dist,
                [vx, vz],
                vy,
                wish_speed,
                accel,
                flip_side,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }
    }
}
