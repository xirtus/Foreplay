// SPDX-License-Identifier: GPL-3.0-only
//! Wave 14 (Lane 14A) — Wave 26 Convergence Adversarial Verifier Suites
//! (`src/wave26_convergence_suites.rs`).
//!
//! Independent red-team `proptest` & invariant suites covering Waves 1–13 systems:
//! 1. `verify_sim_determinism_inventory_overdraft_and_craft_refund_suite` (`foreplay-sim`)
//! 2. `verify_living_world_sizes_non_negative_ecology_and_skip_equivalence_suite` (`foreplay-sim::living_world`)
//! 3. `verify_unified_sandbox_multimode_zero_nan_and_determinism_suite` (`foreplay-fps::unified_sandbox`)
//! 4. `verify_fp_parkour_zero_nan_and_finite_velocity_suite` (`foreplay-fps::fp_parkour`)
//! 5. `verify_skate_v2_zero_nan_and_finite_kinematics_suite` (`foreplay-physics::skate_v2`)
//! 6. `verify_crush_collapse_mass_conservation_and_zero_nan_suite` (`foreplay-physics::crush_collapse`)
//! 7. `verify_seed_tree_pcg_zero_softlock_interiors_suite` (`foreplay-core::seed_tree_pcg`)
//! 8. `verify_gpu_traffic_tiers_zero_collision_idm_headway_suite` (`foreplay-core::gpu_traffic_tiers`)
//! 9. `verify_shard_handoff_split_brain_stale_epoch_rejection_suite` (`foreplay-net::shard_handoff`)
//! 10. `verify_shard_handoff_hostile_wire_packet_fuzz_suite` (`foreplay-net::shard_handoff`)
//! 11. `verify_modal_graph_bounded_pcm_under_extreme_impulses_suite` (`foreplay-audio::modal_graph`)
//! 12. `verify_foreplay_canvas_dag_cycle_rejection_and_json_fuzz_suite` (`foreplay-atlas::foreplay_canvas`)

use bevy_math::{Vec2, Vec3};
use foreplay_atlas::foreplay_canvas::{
    CanvasBoard, CanvasBoardId, CanvasCard, CanvasCardId, CanvasCardKind, CanvasError, CanvasLink,
    CanvasLinkId, CanvasWorkspace,
};
use foreplay_audio::modal_graph::{
    AudioMaterialSurface, CollisionAudioEvent, DEFAULT_SAMPLE_RATE_HZ, ModalAudioGraph,
};
use foreplay_core::gpu_traffic_tiers::{
    SignalPhase, ThreeTierTrafficWorld, TrafficLane, TrafficTierConfig, TrafficVehicle,
};
use foreplay_core::seed_tree_pcg::{
    ModularKitCatalog, RuleSetVersion, SeedPath, WorldInfluenceFields, validate_floor_plan,
};
use foreplay_fps::fp_parkour::{
    FpParkourConfig, FpParkourController, ParkourInput, ParkourSurfaceProbe,
};
use foreplay_fps::unified_controller::{CameraMode, GameplayAction};
use foreplay_fps::unified_sandbox::{SandboxInput, UnifiedSandboxSession};
use foreplay_fps::voyager_port::VoyagerWeaponArchetype;
use foreplay_net::shard_handoff::{
    LivingEntitySnapshot, LivingWorldWireSnapshot, ShardAuthorityRouter, ShardError, ShardId,
    SparseDiffEntry, migrate_save_payload,
};
use foreplay_physics::crush_collapse::{BuildingCollapseSim, VehicleCrushBody};
use foreplay_physics::skate_v2::{FootStance, GrindRail, SkateEnvironment, SkateInput, SkateRigV2};
use foreplay_sim::living_world::{
    BiomeEcology, DesEventKind, FP_SCALE, IdentityFidelity, LivingWorldSim, Tier1SeedIdentity,
    Tier2PromotedGenome,
};
use foreplay_sim::{
    CraftCmd, CraftingQueue, InventoryCmd, RecipeCatalog, RecipeIngredient, SimConfig,
    SimInventory, SimItemCatalog, SimItemDef, SimRecipe, SimWorld, StringInterner,
};

use crate::VerificationReceipt;

// ============================================================================
// Suite 1: foreplay-sim Determinism, Inventory Overdraft & Craft Cancel Refund
// ============================================================================

/// Adversarial command opcodes for fuzzing `SimWorld` inventory & crafting invariants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimAdversarialOp {
    AddWood(u8),
    RemoveWood(u8),
    OverdraftWood(u8),
    TransferToStash(u8),
    TransferFromStash(u8),
    EnqueueCraft(u8),
    CancelActiveCraft,
    StepTicks(u8),
}

fn build_sim_world(
    seed: u64,
) -> (
    SimWorld,
    foreplay_sim::StableSimId,
    foreplay_sim::StableSimId,
    foreplay_sim::ItemId,
    foreplay_sim::ItemId,
    foreplay_sim::RecipeId,
) {
    let mut world = SimWorld::new(SimConfig {
        hz: 120,
        rng_seed: seed,
        ..SimConfig::default()
    });

    let (wood, plank, bench_station, plank_recipe) = {
        let mut interner = world.world_mut().resource_mut::<StringInterner>();
        (
            interner.intern_item("wood_log"),
            interner.intern_item("wood_plank"),
            interner.intern_station("sawmill"),
            interner.intern_recipe("saw_planks"),
        )
    };

    {
        let mut items = world.world_mut().resource_mut::<SimItemCatalog>();
        items.register(SimItemDef {
            id: wood,
            max_stack: 50,
            weight: 1.0,
            equip_slot: None,
        });
        items.register(SimItemDef {
            id: plank,
            max_stack: 50,
            weight: 0.5,
            equip_slot: None,
        });
    }

    {
        let mut recipes = world.world_mut().resource_mut::<RecipeCatalog>();
        recipes.register(SimRecipe {
            id: plank_recipe,
            station: Some(bench_station),
            inputs: vec![RecipeIngredient {
                item: wood,
                quantity: 3,
            }],
            outputs: vec![RecipeIngredient {
                item: plank,
                quantity: 2,
            }],
            duration_ticks: 6,
        });
    }

    let actor = world.spawn_sim_entity((
        SimInventory::new(24, 500.0),
        CraftingQueue::bench(bench_station),
    ));
    let stash = world.spawn_sim_entity(SimInventory::new(24, 500.0));

    (world, actor, stash, wood, plank, plank_recipe)
}

/// Executes `ops` on two identically seeded `SimWorld` instances and asserts:
/// 1. Bit-exact determinism (`digest_a == digest_b`).
/// 2. Overdraft removals never succeed and never mutate inventory counts.
/// 3. Slot & weight bounds never overflow.
/// 4. Cancelling an in-flight crafting job refunds exact unfinished batch ingredients.
pub fn check_sim_determinism_inventory_overdraft_and_craft_refund(
    seed: u64,
    ops: &[SimAdversarialOp],
) -> Result<(), String> {
    let (mut world_a, actor_a, stash_a, wood_a, _plank_a, recipe_a) = build_sim_world(seed);
    let (mut world_b, actor_b, stash_b, wood_b, _plank_b, recipe_b) = build_sim_world(seed);

    for &op in ops {
        match op {
            SimAdversarialOp::AddWood(qty) => {
                let q = u32::from(qty % 20) + 1;
                world_a.push_inventory_cmd(InventoryCmd::Add {
                    entity: actor_a,
                    item: wood_a,
                    quantity: q,
                });
                world_b.push_inventory_cmd(InventoryCmd::Add {
                    entity: actor_b,
                    item: wood_b,
                    quantity: q,
                });
                world_a.step_tick();
                world_b.step_tick();
            }
            SimAdversarialOp::RemoveWood(qty) => {
                let q = u32::from(qty % 10) + 1;
                world_a.push_inventory_cmd(InventoryCmd::Remove {
                    entity: actor_a,
                    item: wood_a,
                    quantity: q,
                });
                world_b.push_inventory_cmd(InventoryCmd::Remove {
                    entity: actor_b,
                    item: wood_b,
                    quantity: q,
                });
                world_a.step_tick();
                world_b.step_tick();
            }
            SimAdversarialOp::OverdraftWood(extra) => {
                let entity = world_a
                    .entity_of(actor_a)
                    .ok_or_else(|| "missing actor_a".to_string())?;
                let before = world_a
                    .world()
                    .get::<SimInventory>(entity)
                    .map_or(0, |inv| inv.count(wood_a));
                let overdraft_qty = before.saturating_add(u32::from(extra % 15) + 1);
                world_a.push_inventory_cmd(InventoryCmd::Remove {
                    entity: actor_a,
                    item: wood_a,
                    quantity: overdraft_qty,
                });
                world_b.push_inventory_cmd(InventoryCmd::Remove {
                    entity: actor_b,
                    item: wood_b,
                    quantity: overdraft_qty,
                });
                world_a.step_tick();
                world_b.step_tick();
                let after = world_a
                    .world()
                    .get::<SimInventory>(entity)
                    .map_or(0, |inv| inv.count(wood_a));
                if after != before {
                    return Err(format!(
                        "Overdraft removal mutated wood count: before={before}, after={after}, requested={overdraft_qty}"
                    ));
                }
            }
            SimAdversarialOp::TransferToStash(qty) => {
                let q = u32::from(qty % 12) + 1;
                world_a.push_inventory_cmd(InventoryCmd::Transfer {
                    from: actor_a,
                    to: stash_a,
                    item: wood_a,
                    quantity: q,
                });
                world_b.push_inventory_cmd(InventoryCmd::Transfer {
                    from: actor_b,
                    to: stash_b,
                    item: wood_b,
                    quantity: q,
                });
                world_a.step_tick();
                world_b.step_tick();
            }
            SimAdversarialOp::TransferFromStash(qty) => {
                let q = u32::from(qty % 12) + 1;
                world_a.push_inventory_cmd(InventoryCmd::Transfer {
                    from: stash_a,
                    to: actor_a,
                    item: wood_a,
                    quantity: q,
                });
                world_b.push_inventory_cmd(InventoryCmd::Transfer {
                    from: stash_b,
                    to: actor_b,
                    item: wood_b,
                    quantity: q,
                });
                world_a.step_tick();
                world_b.step_tick();
            }
            SimAdversarialOp::EnqueueCraft(batches) => {
                let b = u32::from(batches % 4) + 1;
                world_a.push_craft_cmd(CraftCmd::Enqueue {
                    station: actor_a,
                    actor: actor_a,
                    recipe: recipe_a,
                    batches: b,
                });
                world_b.push_craft_cmd(CraftCmd::Enqueue {
                    station: actor_b,
                    actor: actor_b,
                    recipe: recipe_b,
                    batches: b,
                });
                world_a.step_tick();
                world_b.step_tick();
            }
            SimAdversarialOp::CancelActiveCraft => {
                let entity = world_a
                    .entity_of(actor_a)
                    .ok_or_else(|| "missing actor_a".to_string())?;
                let active_job = world_a
                    .world()
                    .get::<CraftingQueue>(entity)
                    .and_then(|q| q.active.clone());
                if let Some(job) = active_job {
                    let wood_before = world_a
                        .world()
                        .get::<SimInventory>(entity)
                        .map_or(0, |inv| inv.count(wood_a));
                    let unfinished_batches =
                        job.total_batches.saturating_sub(job.completed_batches);
                    let expected_refund = unfinished_batches.saturating_mul(3);

                    world_a.push_craft_cmd(CraftCmd::Cancel {
                        station: actor_a,
                        actor: actor_a,
                        job_id: job.job_id,
                    });
                    world_b.push_craft_cmd(CraftCmd::Cancel {
                        station: actor_b,
                        actor: actor_b,
                        job_id: job.job_id,
                    });
                    world_a.step_tick();
                    world_b.step_tick();

                    let wood_after = world_a
                        .world()
                        .get::<SimInventory>(entity)
                        .map_or(0, |inv| inv.count(wood_a));
                    // Refund must be exact (unless inventory hit slot/weight cap, which our 24-slot / 500kg cap won't hit for small batches).
                    if wood_after != wood_before.saturating_add(expected_refund) {
                        return Err(format!(
                            "Craft cancel refund mismatch: before={wood_before}, expected_refund={expected_refund}, after={wood_after}"
                        ));
                    }
                }
            }
            SimAdversarialOp::StepTicks(n) => {
                let ticks = u64::from(n % 8) + 1;
                world_a.step_n(ticks);
                world_b.step_n(ticks);
            }
        }

        // Verify slot & weight bounds on actor_a and stash_a every step.
        let catalog = world_a.world().resource::<SimItemCatalog>();
        for stable in [actor_a, stash_a] {
            if let Some(e) = world_a.entity_of(stable)
                && let Some(inv) = world_a.world().get::<SimInventory>(e)
            {
                if inv.slots.len() > inv.max_slots {
                    return Err(format!(
                        "Inventory slot cap exceeded: {} > {}",
                        inv.slots.len(),
                        inv.max_slots
                    ));
                }
                let weight = inv.current_weight(catalog);
                if !weight.is_finite() || weight < 0.0 || weight > inv.max_weight + 1e-6 {
                    return Err(format!(
                        "Inventory weight out of bounds: {weight} (max {})",
                        inv.max_weight
                    ));
                }
            }
        }
    }

    let digest_a = world_a.digest();
    let digest_b = world_b.digest();
    if digest_a != digest_b {
        return Err(format!(
            "SimWorld determinism broken for seed {seed}: digest_a={digest_a:#x} != digest_b={digest_b:#x}"
        ));
    }
    Ok(())
}

/// Runs Suite 1 across deterministic adversarial command sequences.
#[must_use]
pub fn verify_sim_determinism_inventory_overdraft_and_craft_refund_suite() -> VerificationReceipt {
    let sequences: [&[SimAdversarialOp]; 3] = [
        &[
            SimAdversarialOp::AddWood(15),
            SimAdversarialOp::OverdraftWood(5),
            SimAdversarialOp::EnqueueCraft(3),
            SimAdversarialOp::StepTicks(2),
            SimAdversarialOp::CancelActiveCraft,
            SimAdversarialOp::TransferToStash(8),
            SimAdversarialOp::OverdraftWood(1),
            SimAdversarialOp::TransferFromStash(4),
        ],
        &[
            SimAdversarialOp::AddWood(19),
            SimAdversarialOp::AddWood(19),
            SimAdversarialOp::EnqueueCraft(2),
            SimAdversarialOp::StepTicks(7),
            SimAdversarialOp::CancelActiveCraft,
            SimAdversarialOp::RemoveWood(5),
            SimAdversarialOp::StepTicks(5),
        ],
        &[
            SimAdversarialOp::OverdraftWood(10),
            SimAdversarialOp::EnqueueCraft(1),
            SimAdversarialOp::AddWood(9),
            SimAdversarialOp::EnqueueCraft(2),
            SimAdversarialOp::CancelActiveCraft,
        ],
    ];
    let mut ok = true;
    for (idx, seq) in sequences.iter().enumerate() {
        if check_sim_determinism_inventory_overdraft_and_craft_refund(0x51a0_0000 + idx as u64, seq)
            .is_err()
        {
            ok = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave26_sim_determinism_inventory_overdraft_and_craft_refund".into(),
        cases_executed: sequences.len(),
        invariants_held: ok,
    }
}

// ============================================================================
// Suite 2: foreplay-sim::living_world Struct Sizes, Non-Negative Ecology & Skip Equivalence
// ============================================================================

/// Verifies `Tier1SeedIdentity` (8 B), `Tier2PromotedGenome` (64 B), non-negative trophic
/// populations above protected floors, and skip-vs-continuous equivalence under `seed` & `hours`.
pub fn check_living_world_sizes_non_negative_ecology_and_skip_equivalence(
    world_seed: u64,
    skip_hours: u64,
    disturbance_hour: u64,
) -> Result<(), String> {
    let t1_size = std::mem::size_of::<Tier1SeedIdentity>();
    if t1_size != 8 {
        return Err(format!("Tier1SeedIdentity size must be 8 B, got {t1_size}"));
    }
    let t2_size = std::mem::size_of::<Tier2PromotedGenome>();
    if t2_size != 64 {
        return Err(format!(
            "Tier2PromotedGenome size must be 64 B, got {t2_size}"
        ));
    }

    let hours = skip_hours.clamp(24, 720);
    let event_h = (disturbance_hour % hours).max(1);

    let mut continuous = LivingWorldSim::new(
        world_seed,
        IdentityFidelity::PromotedLineages {
            max_dna_records: 32,
        },
        64,
    );
    let mut skipped = LivingWorldSim::new(
        world_seed,
        IdentityFidelity::PromotedLineages {
            max_dna_records: 32,
        },
        64,
    );

    let biome = BiomeEcology::temperate_default(1);
    continuous.register_biome(biome);
    skipped.register_biome(biome);

    let disturbance = DesEventKind::BiomeDisturbance {
        biome_id: 1,
        biomass_delta_fp: -50 * FP_SCALE,
        herbivore_delta_fp: -5 * FP_SCALE,
        predator_delta_fp: 0,
    };
    continuous.schedule_des_event(event_h, disturbance);
    skipped.schedule_des_event(event_h, disturbance);

    continuous.step_continuous_hours(hours);
    skipped.skip_hours(hours);

    if continuous.clock().macro_hour != skipped.clock().macro_hour {
        return Err(format!(
            "Clock mismatch: continuous={} vs skipped={}",
            continuous.clock().macro_hour,
            skipped.clock().macro_hour
        ));
    }
    if continuous.processed_des_events() != skipped.processed_des_events() {
        return Err(format!(
            "Processed DES event count mismatch: {} vs {}",
            continuous.processed_des_events(),
            skipped.processed_des_events()
        ));
    }

    let b_cont = continuous
        .biome(1)
        .ok_or_else(|| "missing continuous biome".to_string())?;
    let b_skip = skipped
        .biome(1)
        .ok_or_else(|| "missing skipped biome".to_string())?;

    for (label, b) in [("continuous", b_cont), ("skipped", b_skip)] {
        if b.biomass_fp < b.biomass_min_fp || b.biomass_fp < 0 {
            return Err(format!(
                "{label} biomass violated floor: {} < {}",
                b.biomass_fp, b.biomass_min_fp
            ));
        }
        if b.herbivores_fp < b.herbivore_min_fp || b.herbivores_fp < 0 {
            return Err(format!(
                "{label} herbivores violated floor: {} < {}",
                b.herbivores_fp, b.herbivore_min_fp
            ));
        }
        if b.predators_fp < b.predator_min_fp || b.predators_fp < 0 {
            return Err(format!(
                "{label} predators violated floor: {} < {}",
                b.predators_fp, b.predator_min_fp
            ));
        }
    }

    // Relative equivalence gate (< 2.5% drift between continuous Euler and macro RK2 skip).
    let rel_diff = |a: i64, b: i64| -> f64 {
        let denom = a.abs().max(b.abs()).max(FP_SCALE) as f64;
        (a - b).abs() as f64 / denom
    };
    let bio_err = rel_diff(b_cont.biomass_fp, b_skip.biomass_fp);
    let herb_err = rel_diff(b_cont.herbivores_fp, b_skip.herbivores_fp);
    let pred_err = rel_diff(b_cont.predators_fp, b_skip.predators_fp);
    if bio_err > 0.025 || herb_err > 0.025 || pred_err > 0.025 {
        return Err(format!(
            "Skip-vs-continuous ecological drift exceeded 2.5% (bio={bio_err:.4}, herb={herb_err:.4}, pred={pred_err:.4})"
        ));
    }

    Ok(())
}

/// Runs Suite 2 across representative seeds and skip horizons.
#[must_use]
pub fn verify_living_world_sizes_non_negative_ecology_and_skip_equivalence_suite()
-> VerificationReceipt {
    let cases = [(1_u64, 48_u64, 12_u64), (42, 240, 100), (9999, 720, 360)];
    let mut ok = true;
    for &(seed, hours, ev) in &cases {
        if check_living_world_sizes_non_negative_ecology_and_skip_equivalence(seed, hours, ev)
            .is_err()
        {
            ok = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave26_living_world_sizes_ecology_and_skip_equivalence".into(),
        cases_executed: cases.len(),
        invariants_held: ok,
    }
}

// ============================================================================
// Suite 3: foreplay-fps::unified_sandbox Multi-Mode Zero-NaN & Determinism
// ============================================================================

/// Drives `UnifiedSandboxSession` across a random sequence of multi-mode `SandboxInput`s and
/// asserts zero NaN/Inf on all camera, lens, stance, and flight outputs plus replay determinism.
pub fn check_unified_sandbox_multimode_zero_nan(inputs: &[SandboxInput]) -> Result<(), String> {
    let mut session_a =
        UnifiedSandboxSession::new(CameraMode::Hyper3P, VoyagerWeaponArchetype::Carbine, 180);
    let mut session_b =
        UnifiedSandboxSession::new(CameraMode::Hyper3P, VoyagerWeaponArchetype::Carbine, 180);

    for (idx, input) in inputs.iter().enumerate() {
        let out_a = session_a.step_120hz(input.clone());
        let out_b = session_b.step_120hz(input.clone());

        if out_a.state_digest != out_b.state_digest {
            return Err(format!(
                "UnifiedSandboxSession nondeterministic at tick {idx}: {:#x} != {:#x}",
                out_a.state_digest, out_b.state_digest
            ));
        }

        let floats = [
            out_a.camera.position.x,
            out_a.camera.position.y,
            out_a.camera.position.z,
            out_a.lens.effective_fov_deg,
            out_a.lens.fisheye_distortion,
            out_a.arm_length_m,
            out_a.shoulder_offset_m,
            out_a.fps_ik_weight,
            out_a.effective_sway_scale,
            out_a.effective_spread_deg,
            out_a.ads_alpha,
            out_a.flight_telemetry.airspeed_mps,
        ];
        if floats.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "Non-finite output in UnifiedSandboxSession at tick {idx}: {floats:?}"
            ));
        }
        if !out_a.flight_telemetry.airspeed_mps.is_finite()
            || out_a.flight_telemetry.airspeed_mps < 0.0
        {
            return Err(format!(
                "Invalid flight speed at tick {idx}: {}",
                out_a.flight_telemetry.airspeed_mps
            ));
        }
    }
    Ok(())
}

/// Runs Suite 3 across deterministic multi-mode sandbox input sequences.
#[must_use]
pub fn verify_unified_sandbox_multimode_zero_nan_and_determinism_suite() -> VerificationReceipt {
    let inputs = vec![
        SandboxInput {
            move_axis: Vec2::new(0.5, 1.0),
            sprint_or_boost_held: true,
            actions: vec![GameplayAction::TogglePerspective],
            ..SandboxInput::default()
        },
        SandboxInput {
            move_axis: Vec2::new(-1.0, 0.8),
            look_delta: Vec2::new(0.08, -0.05),
            primary_fire_held: true,
            secondary_fire_held: true,
            lean_axis: 0.9,
            ..SandboxInput::default()
        },
        SandboxInput {
            move_axis: Vec2::new(0.0, 1.0),
            vertical_axis: 0.75,
            sprint_or_boost_held: true,
            actions: vec![GameplayAction::ToggleFlight],
            ..SandboxInput::default()
        },
        SandboxInput {
            move_axis: Vec2::new(0.3, -0.6),
            vertical_axis: -0.5,
            crouch_held: true,
            actions: vec![GameplayAction::SwapShoulder, GameplayAction::Reload],
            ..SandboxInput::default()
        },
    ];
    let ok = check_unified_sandbox_multimode_zero_nan(&inputs).is_ok();
    VerificationReceipt {
        suite_name: "wave26_unified_sandbox_multimode_zero_nan_and_determinism".into(),
        cases_executed: inputs.len(),
        invariants_held: ok,
    }
}

// ============================================================================
// Suite 4: foreplay-fps::fp_parkour Zero-NaN & Finite Velocity Invariants
// ============================================================================

/// Drives `FpParkourController` with arbitrary inputs & alternating ground/air probes and
/// verifies finite position, finite bounded velocity, non-negative fall damage, and `[0, 1]` flow.
pub fn check_fp_parkour_zero_nan(steps: &[(ParkourInput, bool)]) -> Result<(), String> {
    let mut ctrl = FpParkourController::new(FpParkourConfig::default());
    let mut ctrl_mirror = FpParkourController::new(FpParkourConfig::default());

    for (idx, &(input, grounded)) in steps.iter().enumerate() {
        let probe = if grounded {
            ParkourSurfaceProbe::flat_ground()
        } else {
            ParkourSurfaceProbe::open_air()
        };
        let out = ctrl.tick(1.0 / 120.0, input, probe);
        let out_m = ctrl_mirror.tick(1.0 / 120.0, input, probe);

        if ctrl.state_digest() != ctrl_mirror.state_digest() || out != out_m {
            return Err(format!(
                "FpParkourController nondeterministic at tick {idx}"
            ));
        }
        if !out.position.is_finite() || !out.velocity.is_finite() {
            return Err(format!(
                "Non-finite parkour kinematics at tick {idx}: pos={:?}, vel={:?}",
                out.position, out.velocity
            ));
        }
        if !out.horizontal_speed_mps.is_finite()
            || out.horizontal_speed_mps < 0.0
            || out.velocity.length() > 500.0
        {
            return Err(format!(
                "Unbounded parkour velocity at tick {idx}: vel={:?}, horiz={}",
                out.velocity, out.horizontal_speed_mps
            ));
        }
        if !out.flow_ratio.is_finite() || !(0.0..=1.0).contains(&out.flow_ratio) {
            return Err(format!(
                "Parkour flow_ratio out of [0, 1] at tick {idx}: {}",
                out.flow_ratio
            ));
        }
        if !out.fall_damage.is_finite() || out.fall_damage < 0.0 {
            return Err(format!(
                "Invalid fall damage at tick {idx}: {}",
                out.fall_damage
            ));
        }
    }
    Ok(())
}

/// Runs Suite 4 across hostile parkour inputs (including degenerate zero look_forward).
#[must_use]
pub fn verify_fp_parkour_zero_nan_and_finite_velocity_suite() -> VerificationReceipt {
    let steps = vec![
        (
            ParkourInput {
                look_forward: Vec3::ZERO, // Degenerate zero forward vector
                move_forward: 1.0,
                move_right: 0.5,
                sprint_held: true,
                jump_pressed: true,
                jump_held: true,
                crouch_pressed: false,
                crouch_held: false,
            },
            true,
        ),
        (
            ParkourInput {
                look_forward: Vec3::new(0.0, 1.0, 0.0), // Pure vertical look vector
                move_forward: 1.0,
                move_right: -1.0,
                sprint_held: true,
                jump_pressed: false,
                jump_held: true,
                crouch_pressed: true,
                crouch_held: true,
            },
            false,
        ),
        (
            ParkourInput {
                look_forward: Vec3::new(1.0, 0.0, 1.0),
                move_forward: -1.0,
                move_right: 0.0,
                sprint_held: false,
                jump_pressed: false,
                jump_held: false,
                crouch_pressed: true,
                crouch_held: true,
            },
            true,
        ),
    ];
    let ok = check_fp_parkour_zero_nan(&steps).is_ok();
    VerificationReceipt {
        suite_name: "wave26_fp_parkour_zero_nan_and_finite_velocity".into(),
        cases_executed: steps.len(),
        invariants_held: ok,
    }
}

// ============================================================================
// Suite 5: foreplay-physics::skate_v2 Zero-NaN & Finite Kinematics
// ============================================================================

/// Drives `SkateRigV2` at 120 Hz under arbitrary `SkateInput` sequences and asserts zero-NaN,
/// finite rider/board/IK kinematics, and deterministic `state_digest()`.
pub fn check_skate_v2_zero_nan(inputs: &[SkateInput]) -> Result<(), String> {
    let mut env = SkateEnvironment::default();
    env.rails.push(GrindRail::segment(
        Vec3::new(0.0, 0.55, 4.0),
        Vec3::new(0.0, 0.55, 16.0),
        0.08,
    ));

    let mut rig_a = SkateRigV2::new(Vec3::ZERO, FootStance::Regular);
    let mut rig_b = SkateRigV2::new(Vec3::ZERO, FootStance::Regular);

    for (idx, input) in inputs.iter().enumerate() {
        let _ = rig_a.step_120hz(input, &env);
        let _ = rig_b.step_120hz(input, &env);

        if rig_a.state_digest() != rig_b.state_digest() {
            return Err(format!("SkateRigV2 nondeterministic at tick {idx}"));
        }
        if !rig_a.rider_pos.is_finite()
            || !rig_a.rider_vel.is_finite()
            || !rig_a.rider_yaw.is_finite()
            || !rig_a.board.position.is_finite()
            || !rig_a.board.orientation.is_finite()
            || !rig_a.board.pitch_angle.is_finite()
            || !rig_a.board.flip_angle.is_finite()
            || !rig_a.board.shuv_angle.is_finite()
            || !rig_a.front_foot_target.is_finite()
            || !rig_a.back_foot_target.is_finite()
            || !rig_a.balance_meter.is_finite()
        {
            return Err(format!("Non-finite SkateRigV2 state at tick {idx}"));
        }
    }
    Ok(())
}

/// Runs Suite 5 across a sequence of pushes, flicks, powerslides, reverts, and rail approaches.
#[must_use]
pub fn verify_skate_v2_zero_nan_and_finite_kinematics_suite() -> VerificationReceipt {
    let mut inputs = Vec::new();
    for i in 0..40_u32 {
        inputs.push(SkateInput {
            left_stick: Vec2::new(((i % 5) as f32 - 2.0) * 0.4, 0.8),
            right_stick: Vec2::new(
                if i % 7 == 0 { 0.9 } else { 0.0 },
                if i % 6 < 3 { -1.0 } else { 1.0 },
            ),
            push: i < 15,
            pump: i % 4 == 0,
            powerslide: i % 11 == 0,
            revert: i == 25,
            catch_board: i % 9 == 0,
            spine_transfer: i == 30,
            ..Default::default()
        });
    }
    let ok = check_skate_v2_zero_nan(&inputs).is_ok();
    VerificationReceipt {
        suite_name: "wave26_skate_v2_zero_nan_and_finite_kinematics".into(),
        cases_executed: inputs.len(),
        invariants_held: ok,
    }
}

// ============================================================================
// Suite 6: foreplay-physics::crush_collapse Mass Conservation & Zero-NaN
// ============================================================================

/// Verifies mass conservation `|intact + debris - initial| < 1e-3` and zero-NaN invariants on
/// both `BuildingCollapseSim` and `VehicleCrushBody` under random blasts & vehicle impacts.
pub fn check_crush_collapse_mass_conservation(
    blasts: &[(Vec3, f32, f32)],
    vehicle_impacts: &[(Vec3, Vec3, f32)],
) -> Result<(), String> {
    // 1. Multi-story building collapse simulation
    let mut bldg =
        BuildingCollapseSim::new_multi_story_grid(2, 2, 3, 4.0, 3.0, 250.0, 40_000.0, 25_000.0);
    let initial_bldg_mass = bldg.total_mass_kg();

    for &(center, radius, impulse_ns) in blasts {
        bldg.apply_blast(center, radius, impulse_ns);
        for _ in 0..8 {
            bldg.step(1.0 / 60.0);
        }
        let intact = bldg.intact_mass_kg();
        let debris = bldg.debris_mass_kg();
        if !intact.is_finite() || !debris.is_finite() {
            return Err(format!(
                "Non-finite building mass: intact={intact}, debris={debris}"
            ));
        }
        let drift = (intact + debris - initial_bldg_mass).abs();
        if drift >= 1e-3 {
            return Err(format!(
                "Building mass conservation violated: intact({intact}) + debris({debris}) != initial({initial_bldg_mass}), drift={drift}"
            ));
        }
    }

    // 2. Vehicle perimeter crush & detachable parts simulation
    let mut sedan =
        VehicleCrushBody::new_sedan(Vec3::new(0.0, 0.5, 0.0), Vec3::new(0.0, 0.0, 22.0));
    let initial_veh_mass = sedan.total_mass_kg();
    let mut prev_dents = [0.0_f32; 8];

    for &(hit_pt, impulse, energy_j) in vehicle_impacts {
        sedan.apply_impact(hit_pt, impulse, energy_j);
        for _ in 0..6 {
            sedan.step(1.0 / 60.0);
        }
        let total = sedan.total_mass_kg();
        if !total.is_finite() || (total - initial_veh_mass).abs() >= 1e-3 {
            return Err(format!(
                "Vehicle mass conservation violated: total={total}, initial={initial_veh_mass}"
            ));
        }
        if !sedan.position.is_finite() || !sedan.velocity.is_finite() {
            return Err(format!(
                "Non-finite vehicle kinematics: pos={:?}, vel={:?}",
                sedan.position, sedan.velocity
            ));
        }
        for (i, zone) in sedan.crush_zones.iter().enumerate() {
            if !zone.dent_depth_m.is_finite()
                || zone.dent_depth_m < prev_dents[i] - 1e-6
                || zone.dent_depth_m > zone.max_dent_m + 1e-5
            {
                return Err(format!(
                    "Zone {i} dent monotonicity/bounds violated: prev={}, now={}, max={}",
                    prev_dents[i], zone.dent_depth_m, zone.max_dent_m
                ));
            }
            prev_dents[i] = zone.dent_depth_m;
        }
    }

    Ok(())
}

/// Runs Suite 6 across deterministic high-energy blast and vehicle collision profiles.
#[must_use]
pub fn verify_crush_collapse_mass_conservation_and_zero_nan_suite() -> VerificationReceipt {
    let blasts = [
        (Vec3::new(0.0, 1.5, 0.0), 5.0, 120_000.0),
        (Vec3::new(4.0, 4.5, 4.0), 6.0, 250_000.0),
    ];
    let impacts = [
        (
            Vec3::new(0.0, 0.5, 2.2),
            Vec3::new(0.0, 0.0, -18_000.0),
            85_000.0,
        ),
        (
            Vec3::new(0.9, 0.6, 0.0),
            Vec3::new(-12_000.0, 1_500.0, 0.0),
            65_000.0,
        ),
    ];
    let ok = check_crush_collapse_mass_conservation(&blasts, &impacts).is_ok();
    VerificationReceipt {
        suite_name: "wave26_crush_collapse_mass_conservation_and_zero_nan".into(),
        cases_executed: blasts.len() + impacts.len(),
        invariants_held: ok,
    }
}

// ============================================================================
// Suite 7: foreplay-core::seed_tree_pcg Zero-Softlock Interior Validation
// ============================================================================

/// Generates a procedural interior floor plan for `(world_seed, district, block, lot, building_id)`
/// and asserts zero softlocks, zero overlapping cells, exterior entry door present, and determinism.
pub fn check_seed_tree_pcg_zero_softlock(
    world_seed: u64,
    district: i32,
    block: i32,
    lot: i32,
    building_id: u32,
) -> Result<(), String> {
    let catalog = ModularKitCatalog::default_urban_kit();
    let rule_set = RuleSetVersion::new(1, 0, 0);
    let fields = WorldInfluenceFields::new(world_seed, rule_set);
    let influence = fields.sample((district as f32) * 32.0, (block as f32) * 32.0);
    let lot_path = SeedPath::world().district(district).block(block).lot(lot);

    let plan_a =
        catalog.generate_floor_plan(world_seed, rule_set, lot_path, building_id, 0, influence);
    let plan_b =
        catalog.generate_floor_plan(world_seed, rule_set, lot_path, building_id, 0, influence);

    if plan_a != plan_b {
        return Err(format!(
            "FloorPlan generation nondeterministic for seed {world_seed}"
        ));
    }

    let report = validate_floor_plan(&plan_a);
    if !report.is_valid
        || !report.has_entry_door
        || !report.overlapping_cells.is_empty()
        || !report.unreachable_room_ids.is_empty()
        || report.reachable_rooms != report.total_rooms
    {
        return Err(format!(
            "FloorPlan failed zero-softlock validation for seed {world_seed}: {report:?}"
        ));
    }
    Ok(())
}

/// Runs Suite 7 across multiple seeds and urban lot coordinates.
#[must_use]
pub fn verify_seed_tree_pcg_zero_softlock_interiors_suite() -> VerificationReceipt {
    let cases = [
        (101_u64, 0, 0, 0, 0_u32),
        (202, 3, -2, 5, 1),
        (303, -7, 11, 2, 4),
        (0xdead_beef, 12, 12, 9, 2),
    ];
    let mut ok = true;
    for &(seed, d, b, l, bldg) in &cases {
        if check_seed_tree_pcg_zero_softlock(seed, d, b, l, bldg).is_err() {
            ok = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave26_seed_tree_pcg_zero_softlock_interiors".into(),
        cases_executed: cases.len(),
        invariants_held: ok,
    }
}

// ============================================================================
// Suite 8: foreplay-core::gpu_traffic_tiers Zero-Collision IDM Headway
// ============================================================================

/// Spawns a platoon of vehicles on a single lane with random initial speeds and wet grip,
/// steps the 3-tier traffic world at 120 Hz, and asserts zero rear-end collisions and finite poses.
pub fn check_gpu_traffic_tiers_zero_collision(
    lead_speed_mps: f32,
    follow_speeds_mps: &[f32],
    wet_grip: f32,
    red_light_tick: u32,
) -> Result<(), String> {
    let mut world = ThreeTierTrafficWorld::new(TrafficTierConfig::default());
    world.add_lane(TrafficLane::new(1, Vec3::ZERO, Vec3::X, 400.0, 22.0));
    world.set_global_wet_grip(wet_grip);

    // Place vehicles with safe initial spacing (24 m apart), ordered front-to-back.
    let count = follow_speeds_mps.len().min(6) + 1;
    let lead_s = 200.0_f32;
    world.add_vehicle(TrafficVehicle::new(
        1,
        1,
        lead_s,
        lead_speed_mps.clamp(0.0, 22.0),
    ));
    for (idx, &spd) in follow_speeds_mps.iter().take(6).enumerate() {
        let s = lead_s - ((idx + 1) as f32) * 24.0;
        world.add_vehicle(TrafficVehicle::new(
            (idx + 2) as u32,
            1,
            s,
            spd.clamp(0.0, 22.0),
        ));
    }

    let player_pos = Vec3::new(lead_s - 40.0, 0.0, 0.0);
    for tick in 0..90_u32 {
        if tick == red_light_tick % 90 {
            world.set_signal_phase(1, SignalPhase::Red);
        } else if tick == (red_light_tick % 90).saturating_add(30) {
            world.set_signal_phase(1, SignalPhase::Green);
        }
        let _stats = world.step_120hz(player_pos);

        // Verify strict bumper-to-bumper separation and finite kinematics.
        for id in 1..=(count as u32) {
            let v = world
                .vehicles
                .get(&id)
                .ok_or_else(|| format!("missing vehicle {id}"))?;
            if !v.s_pos.is_finite()
                || !v.speed_mps.is_finite()
                || v.speed_mps < -1e-4
                || !v.world_pos.is_finite()
            {
                return Err(format!(
                    "Invalid vehicle {id} state at tick {tick}: s={}, v={}",
                    v.s_pos, v.speed_mps
                ));
            }
        }
        for id in 2..=(count as u32) {
            let leader = &world.vehicles[&(id - 1)];
            let follower = &world.vehicles[&id];
            if leader.lane_id == follower.lane_id {
                let bumper_gap = leader.s_pos - follower.s_pos - leader.length_m;
                if bumper_gap <= 0.0 {
                    return Err(format!(
                        "IDM rear-end collision at tick {tick} between leader {} (s={}) and follower {} (s={}): gap={bumper_gap}",
                        leader.id, leader.s_pos, follower.id, follower.s_pos
                    ));
                }
            }
        }
    }

    let instances = world.export_gpu_instance_transforms();
    if instances.len() != count {
        return Err(format!(
            "GPU instance count mismatch: {} != {count}",
            instances.len()
        ));
    }
    for inst in &instances {
        for col in &inst.model_cols {
            if col.iter().any(|x| !x.is_finite()) {
                return Err("Non-finite GPU traffic instance matrix".into());
            }
        }
    }
    Ok(())
}

/// Runs Suite 8 across dry and slick traffic platoons.
#[must_use]
pub fn verify_gpu_traffic_tiers_zero_collision_idm_headway_suite() -> VerificationReceipt {
    let cases: [(f32, &[f32], f32, u32); 3] = [
        (4.0, &[18.0, 20.0, 15.0], 1.0, 20),
        (0.0, &[12.0, 14.0, 16.0], 0.35, 5),
        (10.0, &[22.0, 22.0], 0.6, 50),
    ];
    let mut ok = true;
    for &(lead, follows, grip, red_tick) in &cases {
        if check_gpu_traffic_tiers_zero_collision(lead, follows, grip, red_tick).is_err() {
            ok = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave26_gpu_traffic_tiers_zero_collision_idm_headway".into(),
        cases_executed: cases.len(),
        invariants_held: ok,
    }
}

// ============================================================================
// Suite 9: foreplay-net::shard_handoff Split-Brain Stale-Epoch Rejection
// ============================================================================

/// Drives an entity across a shard boundary, commits the authority handoff, and attacks the
/// router with stale epochs, unauthorized shards, and non-finite coordinates.
pub fn check_shard_handoff_split_brain_rejection(
    entity_id: u64,
    start_z: f32,
    stale_delta: u64,
) -> Result<(), String> {
    let mut router = ShardAuthorityRouter::new_grid(2, 2, 100.0, 100.0, 0.0, 0.0, 10.0)
        .map_err(|e| format!("grid init failed: {e}"))?;
    let z = start_z.clamp(5.0, 95.0);

    let initial = router
        .register_entity(entity_id, [85.0, 0.0, z], [10.0, 0.0, 0.0], 1)
        .map_err(|e| format!("register failed: {e}"))?;
    let old_shard = initial.owner_shard;
    let old_epoch = initial.authority_epoch;

    // Cross into shard 1 (x >= 100.0) while old_shard still owns epoch 1.
    let _ = router
        .submit_authoritative_update(
            entity_id,
            old_shard,
            old_epoch,
            2,
            [102.0, 0.0, z],
            [10.0, 0.0, 0.0],
        )
        .map_err(|e| format!("border crossing update failed: {e}"))?;

    let receipts = router.commit_pending_handoffs(3);
    if receipts.is_empty() {
        return Err("Expected pending handoff commit receipt after border crossing".into());
    }

    let current = router
        .entity_state(entity_id)
        .copied()
        .ok_or_else(|| "entity missing after handoff".to_string())?;
    if current.authority_epoch <= old_epoch || current.owner_shard == old_shard {
        return Err(format!(
            "Handoff did not advance epoch/owner: old=({old_shard:?}, {old_epoch}), now=({:?}, {})",
            current.owner_shard, current.authority_epoch
        ));
    }

    // Attack 1: Split-brain stale-epoch write from old shard.
    let err_stale = router.submit_authoritative_update(
        entity_id,
        old_shard,
        old_epoch,
        4,
        [99.0, 0.0, z],
        [0.0, 0.0, 0.0],
    );
    if !matches!(err_stale, Err(ShardError::StaleAuthorityEpoch { .. })) {
        return Err(format!("Expected StaleAuthorityEpoch, got {err_stale:?}"));
    }

    // Attack 2: Future spoofed epoch write.
    let spoof_epoch = current
        .authority_epoch
        .saturating_add((stale_delta % 10) + 1);
    let err_future = router.submit_authoritative_update(
        entity_id,
        current.owner_shard,
        spoof_epoch,
        5,
        [105.0, 0.0, z],
        [0.0, 0.0, 0.0],
    );
    if !matches!(err_future, Err(ShardError::StaleAuthorityEpoch { .. })) {
        return Err(format!(
            "Expected StaleAuthorityEpoch for future epoch, got {err_future:?}"
        ));
    }

    // Attack 3: Unauthorized shard spoofing the current epoch.
    let err_unauth = router.submit_authoritative_update(
        entity_id,
        old_shard,
        current.authority_epoch,
        6,
        [105.0, 0.0, z],
        [0.0, 0.0, 0.0],
    );
    if !matches!(err_unauth, Err(ShardError::UnauthorizedShard { .. })) {
        return Err(format!("Expected UnauthorizedShard, got {err_unauth:?}"));
    }

    // Attack 4: Non-finite position injection.
    let err_nan = router.submit_authoritative_update(
        entity_id,
        current.owner_shard,
        current.authority_epoch,
        7,
        [f32::NAN, 0.0, z],
        [0.0, 0.0, 0.0],
    );
    if !matches!(err_nan, Err(ShardError::NonFiniteState)) {
        return Err(format!("Expected NonFiniteState, got {err_nan:?}"));
    }

    Ok(())
}

/// Runs Suite 9 across multiple entity IDs and border crossings.
#[must_use]
pub fn verify_shard_handoff_split_brain_stale_epoch_rejection_suite() -> VerificationReceipt {
    let cases = [(1_u64, 15.0_f32, 1_u64), (42, 50.0, 3), (999, 88.0, 7)];
    let mut ok = true;
    for &(id, z, delta) in &cases {
        if check_shard_handoff_split_brain_rejection(id, z, delta).is_err() {
            ok = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave26_shard_handoff_split_brain_stale_epoch_rejection".into(),
        cases_executed: cases.len(),
        invariants_held: ok,
    }
}

// ============================================================================
// Suite 10: foreplay-net::shard_handoff Hostile Wire-Packet & Save Fuzzing
// ============================================================================

/// Fuzzes `LivingWorldWireSnapshot::decode_wire_packet` and `migrate_save_payload` on arbitrary
/// bytes (zero panics) and verifies single-bit corruption rejection on a valid wire packet.
pub fn check_shard_handoff_hostile_wire_packet(
    arbitrary_bytes: &[u8],
    bitflip_index: usize,
) -> Result<(), String> {
    // Must never panic on arbitrary hostile bytes.
    let _ = LivingWorldWireSnapshot::decode_wire_packet(arbitrary_bytes);
    let _ = migrate_save_payload(arbitrary_bytes);

    // Valid snapshot roundtrip + single-bit corruption rejection.
    let snap = LivingWorldWireSnapshot::build_late_join_delta(
        10,
        25,
        0xfeed_face,
        vec![LivingEntitySnapshot {
            entity_id: 7,
            owner_shard: ShardId(1),
            authority_epoch: 3,
            position: [12.5, 1.0, -4.25],
            velocity: [0.5, 0.0, -1.0],
            vitals_milli: [1_000, 950, 800, 1_000],
            state_flags: 0x0003,
        }],
        &[SparseDiffEntry {
            tick: 20,
            region_id: 2,
            key_hash: 0x1234_5678,
            delta_value: -42,
        }],
    );
    let encoded = snap
        .encode_wire_packet()
        .map_err(|e| format!("encode_wire_packet failed: {e}"))?;
    let decoded = LivingWorldWireSnapshot::decode_wire_packet(&encoded)
        .map_err(|e| format!("decode_wire_packet failed on valid packet: {e}"))?;
    if decoded.state_digest() != snap.state_digest() {
        return Err("Valid wire packet roundtrip digest mismatch".into());
    }

    if !encoded.is_empty() {
        let mut corrupted = encoded.clone();
        let idx = bitflip_index % corrupted.len();
        corrupted[idx] ^= 0x80;
        if LivingWorldWireSnapshot::decode_wire_packet(&corrupted).is_ok() {
            return Err(format!(
                "Corrupted wire packet at byte {idx} was unexpectedly accepted"
            ));
        }
    }

    Ok(())
}

/// Runs Suite 10 across crafted hostile payloads and bitflip offsets.
#[must_use]
pub fn verify_shard_handoff_hostile_wire_packet_fuzz_suite() -> VerificationReceipt {
    let hostile_inputs: [&[u8]; 5] = [
        b"",
        b"FPLW",
        b"FPLW\xff\xff\xff\xff\xff\xff\xff\xff",
        b"FPSV\x01\x00\x00\x00\xff\xff",
        &[0xde, 0xad, 0xbe, 0xef, 0x00, 0x01, 0x02, 0x03, 0x04],
    ];
    let mut ok = true;
    for (i, payload) in hostile_inputs.iter().enumerate() {
        if check_shard_handoff_hostile_wire_packet(payload, i * 7 + 3).is_err() {
            ok = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave26_shard_handoff_hostile_wire_packet_fuzz".into(),
        cases_executed: hostile_inputs.len(),
        invariants_held: ok,
    }
}

// ============================================================================
// Suite 11: foreplay-audio::modal_graph Bounded Stereo PCM Under Extreme Impulses
// ============================================================================

/// Dispatches extreme / adversarial collision impulses (including huge magnitudes, NaN, Inf,
/// negative values) into `ModalAudioGraph` and asserts every stereo output sample is finite
/// and bounded by `|sample| <= 1.05`.
pub fn check_modal_graph_bounded_pcm(events: &[CollisionAudioEvent]) -> Result<(), String> {
    let mut graph = ModalAudioGraph::default_collision_graph(DEFAULT_SAMPLE_RATE_HZ, 256)
        .map_err(|e| format!("default_collision_graph failed: {e}"))?;

    let mut left = [0.0_f32; 128];
    let mut right = [0.0_f32; 128];

    for (ev_idx, event) in events.iter().enumerate() {
        graph.dispatch_collision(event);
        for block in 0..3 {
            graph.process_block(&mut left, &mut right).map_err(|e| {
                format!("process_block failed at event {ev_idx} block {block}: {e}")
            })?;
            for (s_idx, (&l, &r)) in left.iter().zip(right.iter()).enumerate() {
                if !l.is_finite() || !r.is_finite() {
                    return Err(format!(
                        "Non-finite PCM sample at event {ev_idx} block {block} sample {s_idx}: L={l}, R={r}"
                    ));
                }
                if l.abs() > 1.05 || r.abs() > 1.05 {
                    return Err(format!(
                        "PCM sample exceeded 1.05 ceiling at event {ev_idx} block {block} sample {s_idx}: L={l}, R={r}"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Runs Suite 11 across extreme collision impulses (including NaN/Inf/1e9).
#[must_use]
pub fn verify_modal_graph_bounded_pcm_under_extreme_impulses_suite() -> VerificationReceipt {
    let events = [
        CollisionAudioEvent {
            surface_a: AudioMaterialSurface::Steel,
            surface_b: AudioMaterialSurface::Glass,
            impulse_ns: 1.0e9,
            slide_speed_mps: 250.0,
            world_pos: [0.0, 0.0, 0.0],
            occlusion_factor: 0.0,
        },
        CollisionAudioEvent {
            surface_a: AudioMaterialSurface::Wood,
            surface_b: AudioMaterialSurface::Stone,
            impulse_ns: f32::INFINITY,
            slide_speed_mps: f32::NAN,
            world_pos: [f32::NAN, f32::INFINITY, -1.0e6],
            occlusion_factor: 99.0,
        },
        CollisionAudioEvent {
            surface_a: AudioMaterialSurface::WaterSplash,
            surface_b: AudioMaterialSurface::WetAsphalt,
            impulse_ns: -500.0,
            slide_speed_mps: -20.0,
            world_pos: [3.0, 1.0, -2.0],
            occlusion_factor: -1.5,
        },
    ];
    let ok = check_modal_graph_bounded_pcm(&events).is_ok();
    VerificationReceipt {
        suite_name: "wave26_modal_graph_bounded_pcm_under_extreme_impulses".into(),
        cases_executed: events.len(),
        invariants_held: ok,
    }
}

// ============================================================================
// Suite 12: foreplay-atlas::foreplay_canvas DAG Cycle Rejection & JSON Fuzzing
// ============================================================================

/// Fuzzes `CanvasBoard` DAG cycle detection with arbitrary edge proposals (asserting all cycles
/// return `Err(CanvasError::CycleDetected { .. })` and `topological_order()` always succeeds)
/// and fuzzes `CanvasWorkspace::from_json` on arbitrary hostile strings with zero panics.
pub fn check_foreplay_canvas_dag_and_json_fuzz(
    node_count: usize,
    proposed_edges: &[(usize, usize)],
    hostile_json: &str,
) -> Result<(), String> {
    let n = node_count.clamp(2, 16);
    let mut board = CanvasBoard::new(CanvasBoardId(1), "red-team-dag", None);
    for i in 1..=n {
        let id = CanvasCardId(i as u64);
        board.cards.insert(
            id,
            CanvasCard::new(
                id,
                format!("card-{i}"),
                [(i as f32) * 100.0, 0.0],
                CanvasCardKind::Prompt {
                    text: "prompt".into(),
                    negative_prompt: None,
                    model_hint: None,
                },
            ),
        );
    }

    // Self-loop must always be rejected.
    let self_loop = board.add_link(CanvasLink {
        id: CanvasLinkId(1),
        from_card: CanvasCardId(1),
        from_port: "out".into(),
        to_card: CanvasCardId(1),
        to_port: "in".into(),
        label: "self".into(),
    });
    if !matches!(self_loop, Err(CanvasError::CycleDetected { .. })) {
        return Err(format!(
            "Expected self-loop CycleDetected, got {self_loop:?}"
        ));
    }

    for (next_link_id, &(u, v)) in (2_u64..).zip(proposed_edges.iter()) {
        let from = CanvasCardId(((u % n) + 1) as u64);
        let to = CanvasCardId(((v % n) + 1) as u64);
        let would_cycle = board.would_create_cycle(from, to);
        let res = board.add_link(CanvasLink {
            id: CanvasLinkId(next_link_id),
            from_card: from,
            from_port: "out".into(),
            to_card: to,
            to_port: "in".into(),
            label: "edge".into(),
        });
        if would_cycle {
            if !matches!(res, Err(CanvasError::CycleDetected { .. })) {
                return Err(format!(
                    "Cycle edge {from:?} -> {to:?} was not rejected with CycleDetected: {res:?}"
                ));
            }
        } else if res.is_err() {
            return Err(format!(
                "Acyclic edge {from:?} -> {to:?} was unexpectedly rejected: {res:?}"
            ));
        }
    }

    // Resulting board must always admit a valid topological ordering of all cards.
    let topo = board
        .topological_order()
        .map_err(|e| format!("topological_order failed on cycle-free board: {e}"))?;
    if topo.len() != n {
        return Err(format!(
            "topological_order length mismatch: {} != {n}",
            topo.len()
        ));
    }

    // Hostile JSON must never panic `CanvasWorkspace::from_json`.
    let _ = CanvasWorkspace::from_json(hostile_json);

    // Valid workspace JSON roundtrip must preserve digest.
    let ws = CanvasWorkspace::new("ws-redteam", "Red Team Workspace");
    let json = ws.to_json();
    let parsed = CanvasWorkspace::from_json(&json)
        .map_err(|e| format!("Valid CanvasWorkspace JSON roundtrip failed: {e}"))?;
    if parsed.digest() != ws.digest() {
        return Err("CanvasWorkspace JSON roundtrip digest mismatch".into());
    }

    Ok(())
}

/// Runs Suite 12 across cyclic edge sets and hostile JSON strings.
#[must_use]
pub fn verify_foreplay_canvas_dag_cycle_rejection_and_json_fuzz_suite() -> VerificationReceipt {
    let hostile_jsons = [
        "",
        "{",
        "null",
        "[]",
        r#"{"id":123,"boards":"corrupt"}"#,
        r#"{"boards":[{"cards":[[[[[[[]]]]]]]}]}"#,
    ];
    let edges = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 1), (0, 3)];
    let mut ok = true;
    for &json in &hostile_jsons {
        if check_foreplay_canvas_dag_and_json_fuzz(4, &edges, json).is_err() {
            ok = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave26_foreplay_canvas_dag_cycle_rejection_and_json_fuzz".into(),
        cases_executed: hostile_jsons.len(),
        invariants_held: ok,
    }
}

/// Runs all 12 Wave 26 Convergence adversarial suites and returns their receipts.
#[must_use]
pub fn run_all_wave26_convergence_suites() -> Vec<VerificationReceipt> {
    vec![
        verify_sim_determinism_inventory_overdraft_and_craft_refund_suite(),
        verify_living_world_sizes_non_negative_ecology_and_skip_equivalence_suite(),
        verify_unified_sandbox_multimode_zero_nan_and_determinism_suite(),
        verify_fp_parkour_zero_nan_and_finite_velocity_suite(),
        verify_skate_v2_zero_nan_and_finite_kinematics_suite(),
        verify_crush_collapse_mass_conservation_and_zero_nan_suite(),
        verify_seed_tree_pcg_zero_softlock_interiors_suite(),
        verify_gpu_traffic_tiers_zero_collision_idm_headway_suite(),
        verify_shard_handoff_split_brain_stale_epoch_rejection_suite(),
        verify_shard_handoff_hostile_wire_packet_fuzz_suite(),
        verify_modal_graph_bounded_pcm_under_extreme_impulses_suite(),
        verify_foreplay_canvas_dag_cycle_rejection_and_json_fuzz_suite(),
    ]
}

// ============================================================================
// Proptest & Unit Test Harnesses
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn arb_sim_op() -> impl Strategy<Value = SimAdversarialOp> {
        prop_oneof![
            any::<u8>().prop_map(SimAdversarialOp::AddWood),
            any::<u8>().prop_map(SimAdversarialOp::RemoveWood),
            any::<u8>().prop_map(SimAdversarialOp::OverdraftWood),
            any::<u8>().prop_map(SimAdversarialOp::TransferToStash),
            any::<u8>().prop_map(SimAdversarialOp::TransferFromStash),
            any::<u8>().prop_map(SimAdversarialOp::EnqueueCraft),
            Just(SimAdversarialOp::CancelActiveCraft),
            any::<u8>().prop_map(SimAdversarialOp::StepTicks),
        ]
    }

    fn arb_sandbox_input() -> impl Strategy<Value = SandboxInput> {
        (
            -1.0_f32..=1.0_f32,
            -1.0_f32..=1.0_f32,
            -1.0_f32..=1.0_f32,
            -0.5_f32..=0.5_f32,
            -0.5_f32..=0.5_f32,
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
            0_u8..10_u8,
        )
            .prop_map(|(mx, mz, vy, ly, lp, fire, ads, sprint, crouch, act_idx)| {
                let mut actions = Vec::new();
                match act_idx {
                    0 => actions.push(GameplayAction::TogglePerspective),
                    1 => actions.push(GameplayAction::ToggleFlight),
                    2 => actions.push(GameplayAction::SwapShoulder),
                    3 => actions.push(GameplayAction::Jump),
                    4 => actions.push(GameplayAction::Reload),
                    _ => {}
                }
                SandboxInput {
                    move_axis: Vec2::new(mx, mz),
                    vertical_axis: vy,
                    look_delta: Vec2::new(ly, lp),
                    primary_fire_held: fire,
                    secondary_fire_held: ads,
                    sprint_or_boost_held: sprint,
                    crouch_held: crouch,
                    lean_axis: mx,
                    actions,
                    ..SandboxInput::default()
                }
            })
    }

    fn arb_parkour_step() -> impl Strategy<Value = (ParkourInput, bool)> {
        (
            -1.0_f32..=1.0_f32,
            -1.0_f32..=1.0_f32,
            -1.0_f32..=1.0_f32,
            -1.0_f32..=1.0_f32,
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
        )
            .prop_map(|(lx, lz, mf, mr, sprint, jump, crouch, grounded)| {
                (
                    ParkourInput {
                        look_forward: Vec3::new(lx, 0.0, lz),
                        move_forward: mf,
                        move_right: mr,
                        sprint_held: sprint,
                        jump_pressed: jump,
                        jump_held: jump,
                        crouch_pressed: crouch,
                        crouch_held: crouch,
                    },
                    grounded,
                )
            })
    }

    fn arb_skate_input() -> impl Strategy<Value = SkateInput> {
        (
            -1.0_f32..=1.0_f32,
            -1.0_f32..=1.0_f32,
            -1.0_f32..=1.0_f32,
            -1.0_f32..=1.0_f32,
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
        )
            .prop_map(|(lx, ly, rx, ry, push, pump, slide, revert)| SkateInput {
                left_stick: Vec2::new(lx, ly),
                right_stick: Vec2::new(rx, ry),
                push,
                pump,
                powerslide: slide,
                revert,
                catch_board: pump,
                spine_transfer: false,
                ..Default::default()
            })
    }

    #[test]
    fn all_wave26_convergence_suites_pass_100_percent() {
        let receipts = run_all_wave26_convergence_suites();
        assert_eq!(receipts.len(), 12);
        for receipt in &receipts {
            assert!(
                receipt.invariants_held,
                "Wave 26 suite '{}' failed!",
                receipt.suite_name
            );
            assert!(
                receipt.cases_executed > 0,
                "Wave 26 suite '{}' ran 0 cases!",
                receipt.suite_name
            );
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]

        #[test]
        fn prop_sim_determinism_inventory_overdraft_and_craft_refund(
            seed in any::<u64>(),
            ops in prop::collection::vec(arb_sim_op(), 4..28),
        ) {
            prop_assert_eq!(
                check_sim_determinism_inventory_overdraft_and_craft_refund(seed, &ops),
                Ok(())
            );
        }

        #[test]
        fn prop_living_world_sizes_ecology_and_skip_equivalence(
            world_seed in any::<u64>(),
            skip_hours in 24_u64..=480_u64,
            disturbance_hour in 1_u64..=480_u64,
        ) {
            prop_assert_eq!(
                check_living_world_sizes_non_negative_ecology_and_skip_equivalence(
                    world_seed,
                    skip_hours,
                    disturbance_hour
                ),
                Ok(())
            );
        }

        #[test]
        fn prop_unified_sandbox_multimode_zero_nan(
            inputs in prop::collection::vec(arb_sandbox_input(), 4..24),
        ) {
            prop_assert_eq!(check_unified_sandbox_multimode_zero_nan(&inputs), Ok(()));
        }

        #[test]
        fn prop_fp_parkour_zero_nan_and_finite_velocity(
            steps in prop::collection::vec(arb_parkour_step(), 4..32),
        ) {
            prop_assert_eq!(check_fp_parkour_zero_nan(&steps), Ok(()));
        }

        #[test]
        fn prop_skate_v2_zero_nan_and_finite_kinematics(
            inputs in prop::collection::vec(arb_skate_input(), 4..32),
        ) {
            prop_assert_eq!(check_skate_v2_zero_nan(&inputs), Ok(()));
        }

        #[test]
        fn prop_crush_collapse_mass_conservation_and_zero_nan(
            bx in -4.0_f32..=8.0_f32,
            by in 0.0_f32..=9.0_f32,
            bz in -4.0_f32..=8.0_f32,
            radius in 1.0_f32..=8.0_f32,
            blast_impulse in 0.0_f32..=300_000.0_f32,
            hit_x in -1.5_f32..=1.5_f32,
            hit_z in -2.5_f32..=2.5_f32,
            veh_energy in 0.0_f32..=150_000.0_f32,
        ) {
            let blasts = [(Vec3::new(bx, by, bz), radius, blast_impulse)];
            let impacts = [(
                Vec3::new(hit_x, 0.5, hit_z),
                Vec3::new(-hit_x * 5_000.0, 500.0, -hit_z * 5_000.0),
                veh_energy,
            )];
            prop_assert_eq!(
                check_crush_collapse_mass_conservation(&blasts, &impacts),
                Ok(())
            );
        }

        #[test]
        fn prop_seed_tree_pcg_zero_softlock_interiors(
            world_seed in any::<u64>(),
            district in -16_i32..=16_i32,
            block in -16_i32..=16_i32,
            lot in 0_i32..=16_i32,
            building_id in 0_u32..=8_u32,
        ) {
            prop_assert_eq!(
                check_seed_tree_pcg_zero_softlock(world_seed, district, block, lot, building_id),
                Ok(())
            );
        }

        #[test]
        fn prop_gpu_traffic_tiers_zero_collision_idm_headway(
            lead_speed in 0.0_f32..=22.0_f32,
            follow_speeds in prop::collection::vec(0.0_f32..=22.0_f32, 1..5),
            wet_grip in 0.2_f32..=1.0_f32,
            red_light_tick in 0_u32..90_u32,
        ) {
            prop_assert_eq!(
                check_gpu_traffic_tiers_zero_collision(
                    lead_speed,
                    &follow_speeds,
                    wet_grip,
                    red_light_tick
                ),
                Ok(())
            );
        }

        #[test]
        fn prop_shard_handoff_split_brain_stale_epoch_rejection(
            entity_id in 1_u64..100_000_u64,
            start_z in 5.0_f32..=95.0_f32,
            stale_delta in 1_u64..100_u64,
        ) {
            prop_assert_eq!(
                check_shard_handoff_split_brain_rejection(entity_id, start_z, stale_delta),
                Ok(())
            );
        }

        #[test]
        fn prop_shard_handoff_hostile_wire_packet_fuzz(
            arbitrary_bytes in prop::collection::vec(any::<u8>(), 0..256),
            bitflip_index in any::<usize>(),
        ) {
            prop_assert_eq!(
                check_shard_handoff_hostile_wire_packet(&arbitrary_bytes, bitflip_index),
                Ok(())
            );
        }

        #[test]
        fn prop_modal_graph_bounded_pcm_under_extreme_impulses(
            surf_a in 0_usize..7_usize,
            surf_b in 0_usize..7_usize,
            impulse in -1.0e6_f32..=1.0e7_f32,
            slide in -100.0_f32..=500.0_f32,
            occlusion in -2.0_f32..=5.0_f32,
        ) {
            let events = [CollisionAudioEvent {
                surface_a: AudioMaterialSurface::ALL[surf_a],
                surface_b: AudioMaterialSurface::ALL[surf_b],
                impulse_ns: impulse,
                slide_speed_mps: slide,
                world_pos: [1.0, 0.5, -1.0],
                occlusion_factor: occlusion,
            }];
            prop_assert_eq!(check_modal_graph_bounded_pcm(&events), Ok(()));
        }

        #[test]
        fn prop_foreplay_canvas_dag_cycle_rejection_and_json_fuzz(
            node_count in 2_usize..=10_usize,
            edges in prop::collection::vec((0_usize..10_usize, 0_usize..10_usize), 1..20),
            hostile_json in ".*",
        ) {
            prop_assert_eq!(
                check_foreplay_canvas_dag_and_json_fuzz(node_count, &edges, &hostile_json),
                Ok(())
            );
        }
    }
}
