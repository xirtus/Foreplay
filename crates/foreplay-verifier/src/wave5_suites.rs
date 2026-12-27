//! Track E Wave 5D: Adversarial Verifier & Workspace License-Boundary Suites (`src/wave5_suites.rs`).
//!
//! 10 new adversarial `proptest` & invariant suites (bringing `foreplay-verifier` from 52 -> 62 suites):
//! 1. `prop_gas_rollback_and_dynamic_max_clamping` (`foreplay-abilities`)
//! 2. `prop_ai_utility_compensation_and_rvo_finite_velocities` (`foreplay-ai`)
//! 3. `prop_rpg_inventory_conservation_and_save_ledger_idempotency` (`foreplay-rpg`)
//! 4. `prop_fps_ballistics_energy_monotonicity_and_rollback` (`foreplay-fps`)
//! 5. `prop_skate_flickit_fuzz_and_120hz_rollback_hash_equality` (`foreplay-physics::skate`)
//! 6. `prop_water_shallow_grid_mass_conservation_and_non_negative_depth` (`foreplay-render::water`)
//! 7. `prop_ntc_bitflip_rejection_and_workgroup_budget` (`foreplay-render::ntc`)
//! 8. `prop_nanite_dag_monotonic_error_and_visbuffer_bijection` (`foreplay-render::meshlet`)
//! 9. `prop_world_director_hysteresis_and_spring_arm_non_negative` (`foreplay-core::{world_director, camera_rig}`)
//! 10. `verify_workspace_mpl_gpl_license_boundary` (workspace `crates/*/Cargo.toml` license audit)

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use bevy_math::{Vec2, Vec3};
use foreplay_abilities::{
    AbilitySystemComponent, AttributeModifier, AttributeSet, EffectContext, EffectDuration,
    GameplayEffect, GameplayTagContainer, ModifierOp,
};
use foreplay_ai::{
    Blackboard, Consideration, CrowdAgent, CrowdAvoidance, CrowdConfig, EntityId, ResponseCurve,
    UtilityAction,
};
use foreplay_core::camera_rig::{SpringArm, SpringArmConfig};
use foreplay_core::world_director::{
    DirectorObserver, DirectorTier, TierHysteresisBand, WorldDirector, WorldDirectorConfig,
};
use foreplay_fps::{
    BallisticObstacle, BallisticSolver, FpsAgentSnapshot, LeanState, LocomotionInput,
    PerspectiveMode, PerspectiveRig, ProceduralWeaponRig, Projectile, SurfaceMaterial,
    TacticalLocomotion, WeaponRigInput,
};
use foreplay_physics::skate::{SkateInput, SkateWorld, Stick2};
use foreplay_render::meshlet::{
    MAX_MESHLET_TRIANGLES, MAX_MESHLET_VERTICES, VIS_CLUSTER_ID_MASK, VisBuffer, build_meshlet_dag,
    pack_vis_pixel, unpack_vis_pixel,
};
use foreplay_render::ntc::{
    FNTC_MLP_FP16_BYTES, FntcBlob, FntcHeader, FntcMlpWeights, WEBGPU_MIN_WORKGROUP_STORAGE_BYTES,
};
use foreplay_render::water::ShallowWaterGrid;
use foreplay_rpg::{
    EquipmentSlots, Inventory, ItemCatalog, ItemCategory, ItemDef, ItemRarity, QuestLog,
    RpgSavePayload, SaveLedger,
};

use crate::VerificationReceipt;

// ============================================================================
// Suite 53 (Wave 5.1): GAS Rollback & Dynamic Max Clamping
// ============================================================================

/// Runs a single parameterized GAS rollback & dynamic max-attribute clamping check.
pub fn check_gas_rollback_and_dynamic_max_clamping(
    initial_max_hp: f64,
    initial_hp_ratio: f64,
    max_hp_buff: f64,
    instant_delta: f64,
    buff_ticks: u32,
    steps_before_snap: u32,
    steps_after_snap: u32,
) -> Result<(), String> {
    let mut attrs = AttributeSet::new();
    let max_hp = initial_max_hp.clamp(1.0, 10_000.0);
    let start_hp = (max_hp * initial_hp_ratio.clamp(0.0, 1.0)).clamp(0.0, max_hp);
    attrs.define("MaxHealth", max_hp, 1.0, 50_000.0);
    attrs.define("Health", start_hp, 0.0, 50_000.0);
    attrs.bind_max_attribute("Health", "MaxHealth");

    let mut asc = AbilitySystemComponent::new(attrs);

    let max_buff_effect = GameplayEffect {
        id: "buff_max_hp".into(),
        duration: EffectDuration::Duration {
            ticks: buff_ticks.max(1),
        },
        period_ticks: None,
        modifiers: vec![AttributeModifier {
            attribute: "MaxHealth".into(),
            op: ModifierOp::Add,
            magnitude: max_hp_buff,
        }],
        granted_tags: GameplayTagContainer::from_strs(&["Buff.Vitality"]),
        max_stacks: 3,
    };

    let instant_effect = GameplayEffect {
        id: "instant_hp_shift".into(),
        duration: EffectDuration::Instant,
        period_ticks: None,
        modifiers: vec![AttributeModifier {
            attribute: "Health".into(),
            op: ModifierOp::Add,
            magnitude: instant_delta,
        }],
        granted_tags: GameplayTagContainer::new(),
        max_stacks: 1,
    };

    let assert_clamped = |comp: &AbilitySystemComponent, phase: &str| -> Result<(), String> {
        let mh = comp
            .attributes
            .current("MaxHealth")
            .ok_or_else(|| format!("{phase}: missing MaxHealth"))?;
        let h_cur = comp
            .attributes
            .current("Health")
            .ok_or_else(|| format!("{phase}: missing Health current"))?;
        let h_base = comp
            .attributes
            .base("Health")
            .ok_or_else(|| format!("{phase}: missing Health base"))?;
        if !mh.is_finite() || !h_cur.is_finite() || !h_base.is_finite() {
            return Err(format!(
                "{phase}: non-finite attributes mh={mh}, h_cur={h_cur}, h_base={h_base}"
            ));
        }
        if h_cur < -1e-9 || h_cur > mh + 1e-6 {
            return Err(format!(
                "{phase}: Health.current ({h_cur}) out of [0, MaxHealth={mh}]"
            ));
        }
        if h_base < -1e-9 || h_base > mh + 1e-6 {
            return Err(format!(
                "{phase}: Health.base ({h_base}) out of [0, MaxHealth={mh}]"
            ));
        }
        Ok(())
    };

    asc.apply_effect_with_context(
        max_buff_effect.clone(),
        &EffectContext {
            source_id: Some("gear:ring".into()),
            ..EffectContext::default()
        },
    );
    assert_clamped(&asc, "after_buff")?;

    for _ in 0..steps_before_snap {
        asc.step_tick();
        assert_clamped(&asc, "pre_snap_step")?;
    }

    // Capture rollback snapshot.
    let snap = asc.snapshot();

    let run_post_snap = |target: &mut AbilitySystemComponent| -> Result<(), String> {
        target.apply_effect(instant_effect.clone());
        assert_clamped(target, "after_instant")?;
        target.apply_effect(max_buff_effect.clone());
        assert_clamped(target, "after_reapply_buff")?;
        for _ in 0..steps_after_snap {
            target.step_tick();
            assert_clamped(target, "post_snap_step")?;
        }
        let _ = target.remove_effects_by_source("gear:ring");
        assert_clamped(target, "after_remove_source")?;
        Ok(())
    };

    run_post_snap(&mut asc)?;
    let first_final = asc.clone();
    let first_final_snap = asc.snapshot();

    // Restore and replay exact same post-snapshot sequence.
    asc.restore(snap);
    run_post_snap(&mut asc)?;

    if asc != first_final || asc.snapshot() != first_final_snap {
        return Err("GAS rollback replay diverged from initial execution".into());
    }
    Ok(())
}

pub fn verify_gas_rollback_and_dynamic_max_clamping_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..32u32 {
        cases_executed += 1;
        let max_hp = 50.0 + f64::from(i) * 25.0;
        let ratio = f64::from(i % 10) / 10.0;
        let buff = if i % 2 == 0 { 40.0 } else { -30.0 };
        let delta = if i % 3 == 0 { -250.0 } else { 180.0 };
        if check_gas_rollback_and_dynamic_max_clamping(
            max_hp,
            ratio,
            buff,
            delta,
            (i % 6) + 1,
            i % 4,
            (i % 5) + 1,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave5_gas_rollback_and_dynamic_max_clamping".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 54 (Wave 5.2): AI Utility Compensation & RVO Finite Velocities
// ============================================================================

/// Validates Dave Mark's compensation bounds and RVO2 finite, speed-bounded velocities.
pub fn check_ai_utility_compensation_and_rvo_finite_velocities(
    consideration_values: &[f64],
    agent_positions: &[(f32, f32)],
    preferred_vels: &[(f32, f32)],
    max_speed: f32,
) -> Result<(), String> {
    let mut bb = Blackboard::new();
    let mut considerations = Vec::with_capacity(consideration_values.len());
    let mut expected_product = 1.0_f64;
    let mut any_zero = false;

    for (idx, &raw_val) in consideration_values.iter().enumerate() {
        let v = raw_val.clamp(0.0, 1.0);
        let key = format!("k_{idx}");
        bb.set_float(&key, v);
        if v <= 0.0 {
            any_zero = true;
        } else {
            expected_product *= v;
        }
        considerations.push(Consideration {
            blackboard_key: key,
            min_input: 0.0,
            max_input: 1.0,
            curve: ResponseCurve::Linear {
                slope: 1.0,
                intercept: 0.0,
            },
            invert: false,
        });
    }

    let action = UtilityAction {
        id: "test_action".into(),
        base_weight: 1.0,
        inertia_bonus: 0.0,
        priority: 1,
        considerations,
    };

    let score = action.score(&bb, false);
    if !score.is_finite() || !(0.0..=1.0 + 1e-9).contains(&score) {
        return Err(format!("utility score out of [0, 1]: {score}"));
    }
    if !consideration_values.is_empty() {
        if any_zero {
            if score != 0.0 {
                return Err(format!(
                    "vetoed consideration produced non-zero score {score}"
                ));
            }
        } else if score + 1e-9 < expected_product {
            return Err(format!(
                "compensated score ({score}) must be >= raw product ({expected_product})"
            ));
        }
    }

    // RVO2 / ORCA crowd avoidance finite & speed-bound invariant check.
    let speed_cap = max_speed.clamp(0.1, 20.0);
    let count = agent_positions.len().min(preferred_vels.len());
    let mut agents: Vec<CrowdAgent> = (0..count)
        .map(|i| CrowdAgent {
            id: EntityId(i as u64 + 1),
            position: Vec2::new(agent_positions[i].0, agent_positions[i].1),
            velocity: Vec2::ZERO,
            preferred_velocity: Vec2::new(preferred_vels[i].0, preferred_vels[i].1),
            radius: 0.5,
            max_speed: speed_cap,
        })
        .collect();
    let mut scratch = vec![Vec2::ZERO; count];

    let crowd = CrowdAvoidance::new(CrowdConfig {
        neighbor_dist: 8.0,
        time_horizon: 1.5,
        dt: 1.0 / 30.0,
        safety_margin: 0.05,
    });

    for _ in 0..8 {
        crowd.step_positions(&mut agents, &mut scratch);
        for a in &agents {
            if !a.position.is_finite() || !a.velocity.is_finite() {
                return Err(format!(
                    "RVO produced non-finite state: pos={:?}, vel={:?}",
                    a.position, a.velocity
                ));
            }
            if a.velocity.length() > a.max_speed + 1e-2 {
                return Err(format!(
                    "RVO velocity {} exceeded max_speed {}",
                    a.velocity.length(),
                    a.max_speed
                ));
            }
        }
    }

    Ok(())
}

pub fn verify_ai_utility_compensation_and_rvo_finite_velocities_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let vals = vec![
            (i % 10) as f64 / 10.0,
            ((i + 3) % 10) as f64 / 10.0,
            ((i + 7) % 10) as f64 / 10.0,
        ];
        // Include coincident positions to stress degenerate ORCA half-planes.
        let pos = vec![(0.0, 0.0), (0.0, 0.0), (1.0, (i as f32) * 0.1), (-1.0, 0.0)];
        let pref = vec![(3.0, 0.0), (-3.0, 0.0), (0.0, -2.0), (2.0, 2.0)];
        if check_ai_utility_compensation_and_rvo_finite_velocities(&vals, &pos, &pref, 4.0).is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave5_ai_utility_compensation_and_rvo_finite_velocities".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 55 (Wave 5.3): RPG Inventory Conservation & Save Ledger Idempotency
// ============================================================================

fn build_verifier_rpg_catalog() -> ItemCatalog {
    let mut catalog = ItemCatalog::new();
    catalog.register(ItemDef {
        id: "ore".into(),
        name: "Iron Ore".into(),
        category: ItemCategory::Material,
        rarity: ItemRarity::Common,
        max_stack: 10,
        weight: 1.0,
        equip_slot: None,
        equip_effects: vec![],
        granted_ability: None,
    });
    catalog.register(ItemDef {
        id: "potion".into(),
        name: "Health Potion".into(),
        category: ItemCategory::Consumable,
        rarity: ItemRarity::Uncommon,
        max_stack: 5,
        weight: 0.5,
        equip_slot: None,
        equip_effects: vec![],
        granted_ability: None,
    });
    catalog
}

/// Validates strict inventory item conservation across transfers/sorts and SaveLedger idempotency.
pub fn check_rpg_inventory_conservation_and_save_ledger_idempotency(
    initial_ore_a: u32,
    initial_pot_a: u32,
    transfer_ops: &[(bool, bool, u32)],
    ledger_keys: &[String],
) -> Result<(), String> {
    let catalog = build_verifier_rpg_catalog();
    let mut inv_a = Inventory::new(12, 40.0);
    let mut inv_b = Inventory::new(12, 40.0);

    let _ = inv_a.add_item("ore", initial_ore_a.min(25), &catalog);
    let _ = inv_a.add_item("potion", initial_pot_a.min(25), &catalog);

    let total_ore_start = inv_a.count("ore") + inv_b.count("ore");
    let total_pot_start = inv_a.count("potion") + inv_b.count("potion");

    for &(a_to_b, is_ore, qty) in transfer_ops {
        let item_id = if is_ore { "ore" } else { "potion" };
        let amount = qty.min(15);
        if a_to_b {
            let _ = inv_a.transfer(&mut inv_b, item_id, amount, &catalog);
        } else {
            let _ = inv_b.transfer(&mut inv_a, item_id, amount, &catalog);
        }

        if inv_a.count("ore") + inv_b.count("ore") != total_ore_start {
            return Err("ore conservation violated during transfer".into());
        }
        if inv_a.count("potion") + inv_b.count("potion") != total_pot_start {
            return Err("potion conservation violated during transfer".into());
        }
    }

    let a_ore_pre = inv_a.count("ore");
    let a_pot_pre = inv_a.count("potion");
    inv_a.sort_deterministic(&catalog);
    if inv_a.count("ore") != a_ore_pre || inv_a.count("potion") != a_pot_pre {
        return Err("sort_deterministic altered item counts".into());
    }

    // SaveLedger grant_once idempotency + deterministic JSON round-trip.
    let mut ledger = SaveLedger::new();
    let mut seen = std::collections::BTreeSet::new();
    for key in ledger_keys {
        let first = ledger.grant_once(key.clone());
        let expected_first = seen.insert(key.clone());
        if first != expected_first {
            return Err(format!(
                "SaveLedger::grant_once({key}) returned {first}, expected {expected_first}"
            ));
        }
        if ledger.grant_once(key.clone()) {
            return Err(format!(
                "SaveLedger::grant_once({key}) returned true on immediate repeat"
            ));
        }
        if !ledger.has_granted(key) {
            return Err(format!("SaveLedger missing granted key {key}"));
        }
    }

    let payload = RpgSavePayload {
        schema_version: 1,
        ledger,
        inventory: inv_a,
        equipment: EquipmentSlots::new(),
        quests: QuestLog::new(),
        abilities: AbilitySystemComponent::default().snapshot(),
    };
    let json1 = payload
        .to_json_deterministic()
        .map_err(|e| format!("serialize failed: {e}"))?;
    let restored =
        RpgSavePayload::from_json(&json1).map_err(|e| format!("deserialize failed: {e}"))?;
    let json2 = restored
        .to_json_deterministic()
        .map_err(|e| format!("re-serialize failed: {e}"))?;

    if payload != restored || json1 != json2 {
        return Err("RpgSavePayload deterministic JSON round-trip mismatch".into());
    }
    Ok(())
}

pub fn verify_rpg_inventory_conservation_and_save_ledger_idempotency_suite() -> VerificationReceipt
{
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24u32 {
        cases_executed += 1;
        let ops = vec![
            (true, true, (i % 7) + 1),
            (true, false, (i % 5) + 1),
            (false, true, (i % 4) + 1),
            (false, false, (i % 6) + 1),
        ];
        let keys = vec![
            format!("chest:{i}"),
            "chest:shared".into(),
            format!("chest:{i}"),
            "boss:warden".into(),
        ];
        if check_rpg_inventory_conservation_and_save_ledger_idempotency(
            (i * 3) % 20,
            (i * 5) % 18,
            &ops,
            &keys,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave5_rpg_inventory_conservation_and_save_ledger_idempotency".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 56 (Wave 5.4): FPS Ballistics Energy Monotonicity & Rollback
// ============================================================================

/// Validates monotonically non-increasing projectile penetration energy and bit-exact FPS rollback.
pub fn check_fps_ballistics_energy_monotonicity_and_rollback(
    initial_speed: f32,
    initial_energy: f32,
    obstacle_thickness: f32,
    material_idx: u8,
    ticks_forward: u64,
) -> Result<(), String> {
    let solver = BallisticSolver::default();
    let material = match material_idx % 5 {
        0 => SurfaceMaterial::Flesh,
        1 => SurfaceMaterial::Wood,
        2 => SurfaceMaterial::Glass,
        3 => SurfaceMaterial::Concrete,
        _ => SurfaceMaterial::Metal,
    };

    let obstacle = BallisticObstacle {
        center: Vec3::new(0.0, 0.0, 8.0),
        normal: Vec3::NEG_Z,
        face_radius: 10.0,
        thickness: obstacle_thickness.clamp(0.02, 1.5),
        material,
    };

    let speed = initial_speed.clamp(50.0, 1200.0);
    let energy = initial_energy.clamp(10.0, 2500.0);
    let mut proj = Projectile::new(1, 0, Vec3::ZERO, Vec3::Z, speed, 35.0, energy);
    let mut prev_energy = proj.penetration_energy;

    let total_ticks = ticks_forward.clamp(4, 30);
    for tick in 0..total_ticks {
        let _events = solver.step_projectile(
            tick,
            &mut proj,
            1.0 / 60.0,
            std::slice::from_ref(&obstacle),
            &mut [],
        );
        if !proj.penetration_energy.is_finite()
            || !proj.position.is_finite()
            || !proj.velocity.is_finite()
        {
            return Err("FPS ballistic solver produced non-finite projectile state".into());
        }
        if proj.penetration_energy < -1e-4 {
            return Err(format!(
                "negative penetration_energy: {}",
                proj.penetration_energy
            ));
        }
        if proj.penetration_energy > prev_energy + 1e-3 {
            return Err(format!(
                "penetration_energy increased from {prev_energy} to {}",
                proj.penetration_energy
            ));
        }
        prev_energy = proj.penetration_energy;
    }

    // Bit-exact FPS rollback snapshot/restore check.
    let mut persp = PerspectiveRig::new(PerspectiveMode::FppToTpp);
    let mut rig = ProceduralWeaponRig::default();
    let mut loco = TacticalLocomotion::default();
    let mut projectiles = vec![Projectile::new(
        2,
        0,
        Vec3::ZERO,
        Vec3::Z,
        speed,
        35.0,
        energy,
    )];
    let mut feedback = Vec::new();

    for tick in 0..5_u64 {
        persp.tick(1.0 / 60.0, false);
        rig.tick(
            1.0 / 60.0,
            WeaponRigInput {
                look_delta: Vec2::new(0.1, -0.05),
                local_move_vel: Vec2::new(1.0, 3.0),
                ads_held: true,
                hold_breath: false,
            },
        );
        if tick == 2 {
            rig.fire_shot(0.0);
        }
        let mut lin = LocomotionInput::flat();
        lin.move_dir = Vec3::Z;
        lin.sprint_held = true;
        lin.lean_request = LeanState::Left;
        loco.tick(1.0 / 60.0, lin);
        for p in &mut projectiles {
            let _ = solver.step_projectile(
                tick,
                p,
                1.0 / 60.0,
                std::slice::from_ref(&obstacle),
                &mut [],
            );
        }
    }

    let snap5 = FpsAgentSnapshot::capture(5, &persp, &rig, &loco, &projectiles, &feedback);
    let hash5 = snap5.state_hash();

    let step_window = |persp: &mut PerspectiveRig,
                       rig: &mut ProceduralWeaponRig,
                       loco: &mut TacticalLocomotion,
                       projectiles: &mut [Projectile]| {
        for tick in 5..(5 + total_ticks) {
            persp.tick(1.0 / 60.0, false);
            rig.tick(
                1.0 / 60.0,
                WeaponRigInput {
                    look_delta: Vec2::new(-0.08, 0.04),
                    local_move_vel: Vec2::new(0.0, 5.0),
                    ads_held: false,
                    hold_breath: false,
                },
            );
            let mut lin = LocomotionInput::flat();
            lin.move_dir = Vec3::Z;
            loco.tick(1.0 / 60.0, lin);
            for p in projectiles.iter_mut() {
                let _ = solver.step_projectile(
                    tick,
                    p,
                    1.0 / 60.0,
                    std::slice::from_ref(&obstacle),
                    &mut [],
                );
            }
        }
    };

    step_window(&mut persp, &mut rig, &mut loco, &mut projectiles);
    let end_tick = 5 + total_ticks;
    let first_end =
        FpsAgentSnapshot::capture(end_tick, &persp, &rig, &loco, &projectiles, &feedback);

    snap5.restore(
        &mut persp,
        &mut rig,
        &mut loco,
        &mut projectiles,
        &mut feedback,
    );
    if FpsAgentSnapshot::capture(5, &persp, &rig, &loco, &projectiles, &feedback).state_hash()
        != hash5
    {
        return Err("FPS snapshot restore hash mismatch at anchor tick".into());
    }

    step_window(&mut persp, &mut rig, &mut loco, &mut projectiles);
    let replay_end =
        FpsAgentSnapshot::capture(end_tick, &persp, &rig, &loco, &projectiles, &feedback);

    if first_end.state_hash() != replay_end.state_hash() || first_end != replay_end {
        return Err("FPS rollback replay diverged from initial simulation".into());
    }
    Ok(())
}

pub fn verify_fps_ballistics_energy_monotonicity_and_rollback_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..25u8 {
        cases_executed += 1;
        let speed = 200.0 + f32::from(i) * 35.0;
        let energy = 100.0 + f32::from(i) * 60.0;
        let thickness = 0.05 + f32::from(i % 5) * 0.15;
        if check_fps_ballistics_energy_monotonicity_and_rollback(
            speed,
            energy,
            thickness,
            i,
            10 + u64::from(i % 8),
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave5_fps_ballistics_energy_monotonicity_and_rollback".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 57 (Wave 5.5): Skate Flick-It Fuzz & 120Hz Rollback Hash Equality
// ============================================================================

/// Validates Skate Flick-It finite invariants and 120Hz bit-exact rollback hash equality.
pub fn check_skate_flickit_fuzz_and_120hz_rollback_hash_equality(
    inputs: &[SkateInput],
    split_idx: usize,
) -> Result<(), String> {
    let mut world = SkateWorld::default();
    let split = split_idx.min(inputs.len());

    let assert_finite = |w: &SkateWorld| -> Result<(), String> {
        let b = &w.board;
        if !b.position.is_finite()
            || !b.velocity.is_finite()
            || !b.angular_velocity.is_finite()
            || !b.pitch_rad.is_finite()
            || !b.yaw_rad.is_finite()
            || !b.roll_rad.is_finite()
        {
            return Err("SkateWorld produced non-finite board state".into());
        }
        Ok(())
    };

    for &inp in &inputs[..split] {
        let _ = world.step_input_frame(inp);
        assert_finite(&world)?;
    }

    let snap = world.snapshot();
    let anchor_hash = snap.state_hash();

    for &inp in &inputs[split..] {
        let _ = world.step_input_frame(inp);
        assert_finite(&world)?;
    }
    let final_snap_a = world.snapshot();
    let final_hash_a = final_snap_a.state_hash();

    // Restore and replay exact same 120 Hz frames.
    world.restore(snap);
    if world.snapshot().state_hash() != anchor_hash {
        return Err("SkateWorld restore anchor hash mismatch".into());
    }
    for &inp in &inputs[split..] {
        let _ = world.step_input_frame(inp);
        assert_finite(&world)?;
    }
    let final_snap_b = world.snapshot();
    let final_hash_b = final_snap_b.state_hash();

    if final_hash_a != final_hash_b || final_snap_a != final_snap_b {
        return Err(format!(
            "SkateWorld 120Hz rollback hash diverged: 0x{final_hash_a:016x} vs 0x{final_hash_b:016x}"
        ));
    }
    Ok(())
}

pub fn verify_skate_flickit_fuzz_and_120hz_rollback_hash_equality_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for seed in 0..24u32 {
        cases_executed += 1;
        let mut inputs = Vec::with_capacity(24);
        for f in 0..24u32 {
            let phase = (f + seed) as f32 * 0.45;
            inputs.push(SkateInput {
                left_stick: Stick2::new(phase.sin(), phase.cos()),
                right_stick: Stick2::new((phase * 1.7).cos(), (phase * 1.3).sin()),
                push: f % 5 == 0,
                powerslide: f % 7 == 0,
                switch_stance: f == 3,
                grab: f % 6 == 0,
            });
        }
        if check_skate_flickit_fuzz_and_120hz_rollback_hash_equality(&inputs, 10).is_err() {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave5_skate_flickit_fuzz_and_120hz_rollback_hash_equality".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 58 (Wave 5.6): ShallowWaterGrid Mass Conservation & Non-Negative Depth
// ============================================================================

/// Validates exact closed-boundary mass conservation, non-negative depths, and bounded foam.
#[allow(clippy::too_many_arguments)]
pub fn check_water_shallow_grid_mass_conservation_and_non_negative_depth(
    width: usize,
    height: usize,
    cell_size: f32,
    initial_depth: f32,
    splat_peak: f32,
    bed_slope: f32,
    steps: usize,
    dt: f32,
) -> Result<(), String> {
    let w = width.clamp(3, 12);
    let h = height.clamp(3, 12);
    let mut grid = ShallowWaterGrid::new(
        w,
        h,
        cell_size.clamp(0.25, 4.0),
        Vec2::ZERO,
        initial_depth.clamp(0.0, 5.0),
    );

    for z in 0..h {
        for x in 0..w {
            let elev = bed_slope.clamp(-1.0, 1.0) * (x as f32) * 0.15;
            grid.set_bed_height(x, z, elev);
        }
    }
    grid.add_water_splat(w / 2, h / 2, 2.0, splat_peak.clamp(0.0, 3.0));

    let initial_vol = grid.total_volume();
    if !initial_vol.is_finite() || initial_vol < 0.0 {
        return Err(format!("invalid initial volume: {initial_vol}"));
    }

    let step_dt = dt.clamp(1.0 / 120.0, 0.1);
    for _ in 0..steps.clamp(1, 20) {
        let _substeps = grid.step(step_dt);
        for &d in &grid.water_depth {
            if !d.is_finite() || d < 0.0 {
                return Err(format!("invalid water depth cell: {d}"));
            }
        }
        for &f in &grid.foam {
            if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                return Err(format!("foam out of [0, 1]: {f}"));
            }
        }
    }

    let final_vol = grid.total_volume();
    let tol = 1e-3 * initial_vol.max(1.0);
    if !final_vol.is_finite() || (final_vol - initial_vol).abs() > tol {
        return Err(format!(
            "shallow-water mass conservation violated: initial={initial_vol}, final={final_vol}, tol={tol}"
        ));
    }
    Ok(())
}

pub fn verify_water_shallow_grid_mass_conservation_and_non_negative_depth_suite()
-> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let w = 4 + (i % 6);
        let h = 4 + ((i + 2) % 6);
        let init_d = (i % 4) as f32 * 0.3;
        let splat = 0.2 + (i % 5) as f32 * 0.4;
        let slope = ((i % 5) as f32 - 2.0) * 0.25;
        if check_water_shallow_grid_mass_conservation_and_non_negative_depth(
            w,
            h,
            0.5 + (i % 3) as f32 * 0.5,
            init_d,
            splat,
            slope,
            10,
            1.0 / 30.0,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave5_water_shallow_grid_mass_conservation_and_non_negative_depth".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 59 (Wave 5.7): NTC Bitflip Rejection & Workgroup Storage Budget
// ============================================================================

/// Validates `.fntc` round-trip, single-bitflip rejection anywhere in the blob, and <= 16 KiB budget.
pub fn check_ntc_bitflip_rejection_and_workgroup_budget(
    width: u32,
    height: u32,
    mip_count: u16,
    latent_payload: &[u8],
    flip_byte_seed: usize,
    flip_bit: u8,
) -> Result<(), String> {
    // 1. Workgroup budget guarantee (12,576 B <= 16,384 B WebGPU minimum).
    let wg_bytes = FntcMlpWeights::workgroup_fp16_bytes();
    if wg_bytes != FNTC_MLP_FP16_BYTES || wg_bytes > WEBGPU_MIN_WORKGROUP_STORAGE_BYTES {
        return Err(format!(
            "FNTC workgroup storage {wg_bytes} exceeds WebGPU 16 KiB limit ({WEBGPU_MIN_WORKGROUP_STORAGE_BYTES})"
        ));
    }

    // 2. Round-trip encode/decode.
    let header = FntcHeader::new_pbr13(width.max(16), height.max(16), mip_count.max(1));
    let mut weights = FntcMlpWeights::zeros();
    weights.b2[0] = 0.5;
    weights.w0[0] = 0.25;
    let blob = FntcBlob::new(header, weights, latent_payload.to_vec());
    let encoded = blob.encode();

    let decoded =
        FntcBlob::decode(&encoded).map_err(|e| format!("valid blob failed decode: {e}"))?;
    if decoded.latent_payload != latent_payload {
        return Err("decoded latent_payload mismatch".into());
    }

    // 3. Single-bit flip anywhere in the encoded blob must be rejected.
    let mut corrupted = encoded;
    let idx = flip_byte_seed % corrupted.len();
    let mask = 1u8 << (flip_bit % 8);
    corrupted[idx] ^= mask;

    if FntcBlob::decode(&corrupted).is_ok() {
        return Err(format!(
            "FNTC decoder accepted single-bit corruption at byte {idx} bit {}",
            flip_bit % 8
        ));
    }

    Ok(())
}

pub fn verify_ntc_bitflip_rejection_and_workgroup_budget_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..32usize {
        cases_executed += 1;
        let payload: Vec<u8> = (0..(16 + (i % 64)))
            .map(|b| ((b + i) & 0xFF) as u8)
            .collect();
        if check_ntc_bitflip_rejection_and_workgroup_budget(
            256,
            256,
            4,
            &payload,
            i * 397,
            (i % 8) as u8,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave5_ntc_bitflip_rejection_and_workgroup_budget".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 60 (Wave 5.8): Nanite DAG Monotonic Error & VisBuffer Bijection
// ============================================================================

fn make_grid_mesh(side: usize) -> (Vec<[f32; 3]>, Vec<u32>) {
    let s = side.clamp(2, 14);
    let mut positions = Vec::with_capacity(s * s);
    let mut indices = Vec::with_capacity((s - 1) * (s - 1) * 6);
    for z in 0..s {
        for x in 0..s {
            let y = ((x as f32) * 0.3).sin() * ((z as f32) * 0.3).cos() * 0.25;
            positions.push([x as f32, y, z as f32]);
        }
    }
    for z in 0..(s - 1) {
        for x in 0..(s - 1) {
            let tl = (z * s + x) as u32;
            let tr = tl + 1;
            let bl = ((z + 1) * s + x) as u32;
            let br = bl + 1;
            indices.extend_from_slice(&[tl, bl, tr, tr, bl, br]);
        }
    }
    (positions, indices)
}

/// Validates Nanite DAG monotonic error + meshlet bounds and 64-bit VisBuffer packing bijection.
pub fn check_nanite_dag_monotonic_error_and_visbuffer_bijection(
    grid_side: usize,
    depth_a: u32,
    depth_b: u32,
    cluster_id_raw: u32,
    tri_id: u8,
) -> Result<(), String> {
    let (positions, indices) = make_grid_mesh(grid_side);
    let dag = build_meshlet_dag(&positions, &indices);
    if dag.nodes.is_empty() || dag.roots.is_empty() {
        return Err("build_meshlet_dag produced empty DAG for non-empty grid".into());
    }
    if !dag.verify_monotonic_error_invariant() {
        return Err("Nanite DAG violated strict monotonic error invariant".into());
    }
    for node in &dag.nodes {
        if node.meshlet.vertices.len() > MAX_MESHLET_VERTICES
            || node.meshlet.triangles.len() > MAX_MESHLET_TRIANGLES
        {
            return Err("Nanite DAG node exceeded hardware meshlet limits".into());
        }
    }

    // 64-bit VisBuffer packing bijection & depth ordering.
    let cid = cluster_id_raw & VIS_CLUSTER_ID_MASK;
    let packed_a = pack_vis_pixel(depth_a, cid, tri_id);
    let (u_depth, u_cid, u_tri) = unpack_vis_pixel(packed_a);
    if u_depth != depth_a || u_cid != cid || u_tri != tri_id {
        return Err(format!(
            "VisBuffer bijection failed: in=({depth_a}, {cid}, {tri_id}) out=({u_depth}, {u_cid}, {u_tri})"
        ));
    }

    if depth_a < depth_b {
        let packed_b = pack_vis_pixel(depth_b, 0, 0);
        if packed_a >= packed_b {
            return Err("VisBuffer u64 ordering violated depth_u32 monotonicity".into());
        }
    }

    // Verify VisBuffer min-depth retention.
    let mut vb = VisBuffer::new(4, 4);
    let d_far = depth_a.max(depth_b).min(u32::MAX - 1);
    let d_near = depth_a.min(depth_b).min(d_far);
    let _ = vb.write_pixel_raw(1, 1, d_far, cid, tri_id);
    if d_near < d_far {
        let won = vb.write_pixel_raw(1, 1, d_near, cid ^ 1, tri_id.wrapping_add(1));
        if !won {
            return Err("nearer depth failed to overwrite farther pixel in VisBuffer".into());
        }
        let read = vb.read_pixel(1, 1);
        if read
            != Some((
                d_near,
                (cid ^ 1) & VIS_CLUSTER_ID_MASK,
                tri_id.wrapping_add(1),
            ))
        {
            return Err("VisBuffer readback mismatch after nearer depth write".into());
        }
    }
    Ok(())
}

pub fn verify_nanite_dag_monotonic_error_and_visbuffer_bijection_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..20usize {
        cases_executed += 1;
        let side = 3 + (i % 9);
        let d_a = (i as u32) * 100_000;
        let d_b = d_a.saturating_add(50_000);
        if check_nanite_dag_monotonic_error_and_visbuffer_bijection(
            side,
            d_a,
            d_b,
            (i as u32) * 1337,
            (i * 17) as u8,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave5_nanite_dag_monotonic_error_and_visbuffer_bijection".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 61 (Wave 5.9): World Director Hysteresis & SpringArm Non-Negative
// ============================================================================

/// Validates WorldDirector hysteresis anti-thrashing and SpringArm non-negative clearance.
#[allow(clippy::too_many_arguments)]
pub fn check_world_director_hysteresis_and_spring_arm_non_negative(
    t0_promote: f32,
    t0_gap: f32,
    hover_frac: f32,
    desired_len: f32,
    min_len: f32,
    probe_radius: f32,
    hit_dist_opt: Option<f32>,
    dt: f32,
) -> Result<(), String> {
    let p0 = t0_promote.clamp(5.0, 80.0);
    let d0 = p0 + t0_gap.clamp(1.0, 40.0);
    let band0 = TierHysteresisBand::new(p0, d0);
    if band0.promote_radius >= band0.demote_radius {
        return Err("TierHysteresisBand failed promote_radius < demote_radius".into());
    }

    let cfg = WorldDirectorConfig {
        tier0: band0,
        tier1: TierHysteresisBand::new(d0 + 20.0, d0 + 40.0),
        tier2: TierHysteresisBand::new(d0 + 80.0, d0 + 120.0),
        ..WorldDirectorConfig::default()
    };
    let mut director = WorldDirector::new(cfg);

    // Distance strictly inside the hysteresis deadband (p0, d0).
    let frac = hover_frac.clamp(0.05, 0.95);
    let hover_dist = band0.promote_radius + (band0.demote_radius - band0.promote_radius) * frac;

    // An actor already in Tier0 stays Tier0; an actor already in Tier1 stays Tier1 (zero thrashing).
    if director.evaluate_target_tier(DirectorTier::Tier0FullActive, hover_dist)
        != DirectorTier::Tier0FullActive
    {
        return Err("Tier0 actor demoted inside hysteresis deadband".into());
    }
    if director.evaluate_target_tier(DirectorTier::Tier1ThrottledAnim, hover_dist)
        != DirectorTier::Tier1ThrottledAnim
    {
        return Err("Tier1 actor promoted inside hysteresis deadband".into());
    }

    // Multi-tick hover check: spawn inside Tier0, then move to hover_dist and step 5 ticks.
    let actor_id = director.spawn_actor("villager", Vec3::new(0.0, 0.0, -p0 * 0.5), None);
    let obs = [DirectorObserver::new(1, Vec3::ZERO, Vec3::NEG_Z)];
    let _ = director.step(&obs, 1.0 / 60.0);
    if let Some(a) = director.actor_mut(actor_id) {
        a.position = Vec3::new(0.0, 0.0, -hover_dist);
    }
    for _ in 0..5 {
        let rep = director.step(&obs, 1.0 / 60.0);
        if !rep.transitions.is_empty() {
            return Err(
                "WorldDirector thrashed tier while actor hovered in hysteresis band".into(),
            );
        }
    }

    // SpringArm non-negative length & anti-clipping pullback invariants.
    let cfg_min = min_len.clamp(0.0, 5.0);
    let cfg_des = desired_len.clamp(cfg_min, 20.0);
    let cfg_probe = probe_radius.clamp(0.0, 2.0);
    let mut arm = SpringArm::new(SpringArmConfig {
        desired_length: cfg_des,
        min_length: cfg_min,
        probe_radius: cfg_probe,
        recovery_speed: 6.0,
    });

    let cam_pos = arm.resolve(
        Vec3::new(0.0, 1.6, 0.0),
        Vec3::Z,
        None,
        dt.clamp(0.0, 0.25),
        |_o, _d, _max| hit_dist_opt,
    );
    if !arm.current_length.is_finite() || arm.current_length < 0.0 {
        return Err(format!(
            "SpringArm current_length invalid: {}",
            arm.current_length
        ));
    }
    if arm.current_length + 1e-5 < cfg_min || arm.current_length > cfg_des + 1e-5 {
        return Err(format!(
            "SpringArm length {} outside [{cfg_min}, {cfg_des}]",
            arm.current_length
        ));
    }
    if !cam_pos.is_finite() {
        return Err("SpringArm resolved non-finite camera position".into());
    }
    if let Some(hit) = hit_dist_opt {
        let expected_max = (hit - cfg_probe).clamp(cfg_min, cfg_des);
        if arm.current_length > expected_max + 1e-4 {
            return Err(format!(
                "SpringArm clipped through obstruction: len={} > max={expected_max}",
                arm.current_length
            ));
        }
    }
    Ok(())
}

pub fn verify_world_director_hysteresis_and_spring_arm_non_negative_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let hit = if i % 2 == 0 {
            Some((i % 7) as f32 * 0.7)
        } else {
            None
        };
        if check_world_director_hysteresis_and_spring_arm_non_negative(
            20.0 + (i as f32),
            5.0 + (i % 6) as f32 * 2.0,
            0.1 + (i % 8) as f32 * 0.1,
            6.0,
            0.5,
            0.25,
            hit,
            1.0 / 60.0,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave5_world_director_hysteresis_and_spring_arm_non_negative".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 62 (Wave 5.10): Workspace MPL-2.0 / GPL-3.0-only License Boundary Gate
// ============================================================================

#[derive(Debug)]
struct ParsedCrateManifest {
    name: String,
    license: String,
    workspace_deps: Vec<String>,
}

fn parse_crate_manifest(path: &Path) -> Result<ParsedCrateManifest, String> {
    let content =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;

    let mut section = String::new();
    let mut name: Option<String> = None;
    let mut license: Option<String> = None;
    let mut workspace_deps = Vec::new();
    let mut optional_deps = std::collections::BTreeSet::new();
    let mut default_features = Vec::new();
    let mut feature_enables = std::collections::BTreeMap::<String, Vec<String>>::new();

    for raw_line in content.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line.to_string();
            continue;
        }
        if let Some((lhs, rhs)) = line.split_once('=') {
            let key = lhs.trim();
            let val = rhs.trim().trim_matches('"');
            if section == "[package]" {
                if key == "name" {
                    name = Some(val.to_string());
                } else if key == "license" {
                    license = Some(val.to_string());
                }
            } else if section == "[features]" {
                let items: Vec<String> = val
                    .trim_matches(|c| c == '[' || c == ']')
                    .split(',')
                    .map(|s| s.trim().trim_matches('"').to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if key == "default" {
                    default_features = items;
                } else {
                    feature_enables.insert(key.trim_matches('"').to_string(), items);
                }
            } else if (section == "[dependencies]"
                || section == "[build-dependencies]"
                || section == "[dev-dependencies]"
                || section.ends_with(".dependencies]"))
                && key.starts_with("foreplay-")
            {
                let dep = key.to_string();
                let compact = rhs.replace(' ', "");
                if compact.contains("optional=true") {
                    optional_deps.insert(dep.clone());
                }
                workspace_deps.push(dep);
            }
        }
    }

    // Only exclude optional deps that are not reachable from `[features].default`.
    let mut default_enabled_deps = std::collections::BTreeSet::new();
    let mut stack = default_features;
    let mut seen_features = std::collections::BTreeSet::new();
    while let Some(item) = stack.pop() {
        if let Some(dep) = item.strip_prefix("dep:") {
            default_enabled_deps.insert(dep.to_string());
            continue;
        }
        if seen_features.insert(item.clone()) {
            default_enabled_deps.insert(item.clone());
            if let Some(children) = feature_enables.get(&item) {
                stack.extend(children.iter().cloned());
            }
        }
    }
    workspace_deps.retain(|d| !optional_deps.contains(d) || default_enabled_deps.contains(d));

    let name = name.ok_or_else(|| format!("missing [package].name in {}", path.display()))?;
    let license =
        license.ok_or_else(|| format!("missing [package].license in {}", path.display()))?;
    Ok(ParsedCrateManifest {
        name,
        license,
        workspace_deps,
    })
}

/// Returns `true` for `MPL-2.0` runtime crates, including explicit SPDX `AND`
/// conjunctions with permissive/attribution clauses for bundled data or formats
/// (e.g., `foreplay-gnm`, `foreplay-people`). Disallows `OR`, `GPL`, `LGPL`,
/// `AGPL`, and unknown clauses.
pub(crate) fn is_mpl_runtime_license(expr: &str) -> bool {
    let clauses: Vec<&str> = expr.split(" AND ").map(str::trim).collect();
    if !clauses.contains(&"MPL-2.0") {
        return false;
    }
    clauses.iter().all(|c| {
        matches!(
            *c,
            "MPL-2.0" | "Apache-2.0" | "MIT" | "BSD-3-Clause" | "CC-BY-4.0"
        )
    })
}

/// Scans every `crates/*/Cargo.toml` in the Foreplay workspace and asserts that
/// ZERO `MPL-2.0` runtime crate ever depends on any `GPL-3.0-only` crate.
pub fn audit_workspace_mpl_gpl_license_boundary() -> Result<usize, String> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| "unable to resolve workspace root from CARGO_MANIFEST_DIR".to_string())?;
    let crates_dir = workspace_root.join("crates");

    let mut manifests = BTreeMap::<String, ParsedCrateManifest>::new();
    let entries = fs::read_dir(&crates_dir)
        .map_err(|e| format!("failed to read {}: {e}", crates_dir.display()))?;

    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry error: {e}"))?;
        let cargo_toml = entry.path().join("Cargo.toml");
        if cargo_toml.is_file() {
            let parsed = parse_crate_manifest(&cargo_toml)?;
            manifests.insert(parsed.name.clone(), parsed);
        }
    }

    if manifests.len() < 15 {
        return Err(format!(
            "expected at least 15 workspace crates in {}, found {}",
            crates_dir.display(),
            manifests.len()
        ));
    }

    let mut violations = Vec::new();
    for (crate_name, manifest) in &manifests {
        let is_mpl = is_mpl_runtime_license(&manifest.license);
        if !is_mpl && manifest.license != "GPL-3.0-only" {
            violations.push(format!(
                "crate `{crate_name}` has unexpected license `{}` (expected MPL-2.0 [or compatible AND-conjunction] or GPL-3.0-only)",
                manifest.license
            ));
        }
        if is_mpl {
            for dep in &manifest.workspace_deps {
                if let Some(dep_manifest) = manifests.get(dep)
                    && dep_manifest.license == "GPL-3.0-only"
                {
                    violations.push(format!(
                        "LICENSE BOUNDARY VIOLATION: MPL-2.0 crate `{crate_name}` depends on GPL-3.0-only crate `{dep}`"
                    ));
                }
            }
        }
    }

    if !violations.is_empty() {
        return Err(violations.join("\n"));
    }
    Ok(manifests.len())
}

pub fn verify_workspace_mpl_gpl_license_boundary_suite() -> VerificationReceipt {
    match audit_workspace_mpl_gpl_license_boundary() {
        Ok(crates_scanned) => VerificationReceipt {
            suite_name: "wave5_workspace_mpl_gpl_license_boundary".into(),
            cases_executed: crates_scanned,
            invariants_held: true,
        },
        Err(_) => VerificationReceipt {
            suite_name: "wave5_workspace_mpl_gpl_license_boundary".into(),
            cases_executed: 1,
            invariants_held: false,
        },
    }
}

// ============================================================================
// Adversarial Proptest & Invariant Test Suites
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

        /// Wave 5.1: GAS rollback determinism & dynamic max-attribute clamping.
        #[test]
        fn prop_gas_rollback_and_dynamic_max_clamping(
            initial_max_hp in 10.0f64..5000.0,
            initial_hp_ratio in 0.0f64..1.0,
            max_hp_buff in -2000.0f64..2000.0,
            instant_delta in -3000.0f64..3000.0,
            buff_ticks in 1u32..16,
            steps_before in 0u32..8,
            steps_after in 1u32..10,
        ) {
            let res = check_gas_rollback_and_dynamic_max_clamping(
                initial_max_hp,
                initial_hp_ratio,
                max_hp_buff,
                instant_delta,
                buff_ticks,
                steps_before,
                steps_after,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 5.2: AI Utility compensation factor bounds & RVO2 finite velocities.
        #[test]
        fn prop_ai_utility_compensation_and_rvo_finite_velocities(
            vals in prop::collection::vec(0.0f64..1.0, 1..=8),
            positions in prop::collection::vec((-10.0f32..10.0, -10.0f32..10.0), 2..=8),
            prefs in prop::collection::vec((-6.0f32..6.0, -6.0f32..6.0), 2..=8),
            max_speed in 0.5f32..10.0,
        ) {
            let res = check_ai_utility_compensation_and_rvo_finite_velocities(
                &vals,
                &positions,
                &prefs,
                max_speed,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 5.3: RPG inventory conservation across transfers & SaveLedger idempotency.
        #[test]
        fn prop_rpg_inventory_conservation_and_save_ledger_idempotency(
            init_ore in 0u32..25,
            init_pot in 0u32..25,
            ops in prop::collection::vec((any::<bool>(), any::<bool>(), 0u32..15), 1..=16),
            keys in prop::collection::vec("[a-z0-9:_]{1,16}", 1..=12),
        ) {
            let res = check_rpg_inventory_conservation_and_save_ledger_idempotency(
                init_ore,
                init_pot,
                &ops,
                &keys,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 5.4: FPS ballistic energy monotonicity & bit-exact rollback.
        #[test]
        fn prop_fps_ballistics_energy_monotonicity_and_rollback(
            speed in 100.0f32..1000.0,
            energy in 20.0f32..2000.0,
            thickness in 0.05f32..1.0,
            material_idx in 0u8..5,
            ticks in 4u64..20,
        ) {
            let res = check_fps_ballistics_energy_monotonicity_and_rollback(
                speed,
                energy,
                thickness,
                material_idx,
                ticks,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 5.5: Skate Flick-It fuzz & 120 Hz rollback hash equality.
        #[test]
        fn prop_skate_flickit_fuzz_and_120hz_rollback_hash_equality(
            raw_inputs in prop::collection::vec(
                (
                    -1.25f32..1.25,
                    -1.25f32..1.25,
                    -1.25f32..1.25,
                    -1.25f32..1.25,
                    any::<bool>(),
                    any::<bool>(),
                    any::<bool>(),
                    any::<bool>(),
                ),
                4..=32,
            ),
            split_idx in 0usize..32,
        ) {
            let inputs: Vec<SkateInput> = raw_inputs
                .into_iter()
                .map(|(lx, ly, rx, ry, push, powerslide, switch_stance, grab)| SkateInput {
                    left_stick: Stick2::new(lx, ly),
                    right_stick: Stick2::new(rx, ry),
                    push,
                    powerslide,
                    switch_stance,
                    grab,
                })
                .collect();
            let res = check_skate_flickit_fuzz_and_120hz_rollback_hash_equality(&inputs, split_idx);
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 5.6: ShallowWaterGrid mass conservation & non-negative water depth.
        #[test]
        fn prop_water_shallow_grid_mass_conservation_and_non_negative_depth(
            width in 3usize..=10,
            height in 3usize..=10,
            cell_size in 0.5f32..3.0,
            initial_depth in 0.0f32..3.0,
            splat_peak in 0.0f32..2.5,
            bed_slope in -0.8f32..0.8,
            steps in 1usize..=12,
            dt in 0.01f32..0.06,
        ) {
            let res = check_water_shallow_grid_mass_conservation_and_non_negative_depth(
                width,
                height,
                cell_size,
                initial_depth,
                splat_peak,
                bed_slope,
                steps,
                dt,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 5.7: NTC `.fntc` single-bitflip rejection & WebGPU 16 KiB workgroup budget.
        #[test]
        fn prop_ntc_bitflip_rejection_and_workgroup_budget(
            width in 16u32..=2048,
            height in 16u32..=2048,
            mip_count in 1u16..=10,
            payload in prop::collection::vec(any::<u8>(), 0..=128),
            flip_byte_seed in 0usize..100_000,
            flip_bit in 0u8..8,
        ) {
            let res = check_ntc_bitflip_rejection_and_workgroup_budget(
                width,
                height,
                mip_count,
                &payload,
                flip_byte_seed,
                flip_bit,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 5.8: Nanite DAG monotonic error & 64-bit VisBuffer packing bijection.
        #[test]
        fn prop_nanite_dag_monotonic_error_and_visbuffer_bijection(
            grid_side in 2usize..=11,
            depth_a in any::<u32>(),
            depth_b in any::<u32>(),
            cluster_id_raw in any::<u32>(),
            tri_id in any::<u8>(),
        ) {
            let res = check_nanite_dag_monotonic_error_and_visbuffer_bijection(
                grid_side,
                depth_a,
                depth_b,
                cluster_id_raw,
                tri_id,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 5.9: WorldDirector hysteresis anti-thrashing & SpringArm non-negative clearance.
        #[test]
        fn prop_world_director_hysteresis_and_spring_arm_non_negative(
            t0_promote in 5.0f32..80.0,
            t0_gap in 1.0f32..40.0,
            hover_frac in 0.05f32..0.95,
            desired_len in 0.5f32..15.0,
            min_len in 0.0f32..3.0,
            probe_radius in 0.0f32..1.5,
            hit_dist in prop::option::of(0.0f32..20.0),
            dt in 0.0f32..0.2,
        ) {
            let res = check_world_director_hysteresis_and_spring_arm_non_negative(
                t0_promote,
                t0_gap,
                hover_frac,
                desired_len,
                min_len,
                probe_radius,
                hit_dist,
                dt,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }
    }

    /// Wave 5.10: Strict workspace MPL-2.0 / GPL-3.0-only license boundary gate.
    #[test]
    fn verify_workspace_mpl_gpl_license_boundary() {
        let count = audit_workspace_mpl_gpl_license_boundary()
            .expect("Workspace MPL-2.0 / GPL-3.0-only license boundary violated!");
        assert!(
            count >= 15,
            "Expected >= 15 workspace crates, scanned {count}"
        );
    }
}
