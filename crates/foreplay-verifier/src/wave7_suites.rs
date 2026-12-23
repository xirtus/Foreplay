//! Track E Wave 7: Adversarial Verifier Proptest & Fuzz Suites (`src/wave7_suites.rs`).
//!
//! 6 new adversarial `proptest` & invariant suites (bringing `foreplay-verifier` from 62 -> 68 suites):
//! 1. `prop_lyra_experience_dag_filo_and_camera_stack_bounds` (`foreplay-core::experience`)
//! 2. `prop_goap_regressive_astar_goal_satisfaction` (`foreplay-ai::goap`)
//! 3. `prop_ai_flock_eyes_flow_zero_nan` (`foreplay-ai::{flock, eyes, flow_lane}`)
//! 4. `prop_jrpg_ctb_timeline_and_elemental_affinities` (`foreplay-rpg::turn_combat`)
//! 5. `prop_vehicle_gearbox_hysteresis_and_idm_safe_stopping` (`foreplay-physics::vehicle`)
//! 6. `prop_bvh_mocap_hostile_fuzz_never_panics` (`foreplay-porthost::bvh_mocap`)

use std::collections::BTreeMap;

use bevy_ecs::prelude::World;
use bevy_math::{Vec2, Vec3};
use foreplay_ai::blackboard::EntityId;
use foreplay_ai::crowd::{CrowdAgent, CrowdAvoidance, CrowdConfig};
use foreplay_ai::eyes::{
    EyeTargetObservation, EyesAcuityConfig, GazeController, GazeMode, LightKind, LightSourceSample,
    SaccadeFixation, compute_point_illumination, evaluate_target_visibility,
};
use foreplay_ai::flock::{
    AquariumBounds, FlockConfig, FlockObstacle, FlockSimulation, FlockThreat,
};
use foreplay_ai::flow_lane::{
    FlowLaneConfig, LaneAgentState, LaneTravelDirection, SidewalkLane, step_lane_crowd,
};
use foreplay_ai::goap::{GoapAction, GoapError, GoapWorldState, plan_goap_astar};
use foreplay_core::ForeplayNodeMeta;
use foreplay_core::experience::{
    AbilityActivationPolicy, AbilityGrantSpec, AbilitySetSpec, ActiveExperienceState,
    AttributeSetGrantSpec, CameraBlendFunction, CameraModeKind, CameraModeSpec, CameraModeStack,
    DynamicInjectedComponents, ExperienceDefinition, ExperienceError, ExperienceManager,
    ExperienceUiRegistry, GameFeatureAction, GameFeaturePlugin, GameFeaturePluginState,
    GameFeatureRegistry, GameplayTag, GlobalCameraModeCatalog, GrantedAbilitySetRegistry,
    InjectedComponentSpec, InputTagConfig, InputTagRouter, PawnData,
};
use foreplay_ir::IrValue;
use foreplay_physics::vehicle::{
    LeadVehicleObservation, TrafficIdmConfig, TrafficVehicleFollower, TransmissionGearbox,
};
use foreplay_porthost::bvh_mocap::{evaluate_frame_world_positions, parse_bvh};
use foreplay_rpg::turn_combat::{
    AttackKind, CombatTeam, CtbTurnTimeline, Element, ElementalAffinity, ElementalAffinityMatrix,
    PartyRow,
};

use crate::VerificationReceipt;

// ============================================================================
// Suite 63 (Wave 7.1): Lyra Experience DAG, FILO Teardown & CameraModeStack
// ============================================================================

/// Camera mode sample parameters used by [`check_lyra_experience_dag_filo_and_camera_stack_bounds`].
#[derive(Clone, Debug)]
pub struct CameraModeSampleInput {
    pub id: String,
    pub fov_deg: f32,
    pub arm_length: f32,
    pub pitch_min_deg: f32,
    pub pitch_max_deg: f32,
    pub blend_time: f32,
    pub blend_fn_idx: u8,
    pub blend_exponent: f32,
}

fn build_plugin_dag(chain_len: usize) -> (GameFeatureRegistry, Vec<String>) {
    let n = chain_len.clamp(2, 6);
    let mut reg = GameFeatureRegistry::new();
    let mut expected_order = Vec::with_capacity(n);

    for i in 0..n {
        let id = format!("Plugin_{i}");
        expected_order.push(id.clone());
        let mut plugin = GameFeaturePlugin::new(id.clone(), "1.0.0");
        if i > 0 {
            plugin.dependencies.push(format!("Plugin_{}", i - 1));
        }
        plugin.actions.push(GameFeatureAction::InjectComponents {
            target_class: "LyraCharacter".into(),
            components: vec![InjectedComponentSpec {
                component_type: format!("Comp_{i}"),
                properties: BTreeMap::from([("tier".into(), IrValue::I64(i as i64))]),
            }],
        });
        plugin.actions.push(GameFeatureAction::GrantAbilitySet {
            target_class: "LyraCharacter".into(),
            ability_set: AbilitySetSpec {
                id: format!("AS_{i}"),
                abilities: vec![AbilityGrantSpec {
                    ability_id: format!("GA_{i}"),
                    level: 1,
                    input_tag: Some(GameplayTag::new(format!("InputTag.Skill.{i}"))),
                    activation_policy: AbilityActivationPolicy::OnInputTriggered,
                }],
                effects: vec![],
                attribute_sets: vec![AttributeSetGrantSpec {
                    attribute_set_id: format!("Attr_{i}"),
                    initial_values: BTreeMap::from([("Power".into(), (i + 1) as f64 * 10.0)]),
                }],
            },
        });
        plugin.actions.push(GameFeatureAction::BindInputTagConfig {
            target_class: "LyraCharacter".into(),
            input_config: InputTagConfig::new(format!("InputCfg_{i}"))
                .with_ability(format!("IA_Skill_{i}"), format!("InputTag.Skill.{i}")),
        });
        plugin
            .actions
            .push(GameFeatureAction::RegisterWidgetLayout {
                layer_tag: GameplayTag::new("UI.Layer.Game"),
                slot_tag: Some(GameplayTag::new(format!("HUD.Slot.{i}"))),
                widget_id: format!("Widget_{i}"),
                z_order: i as i32,
            });
        plugin.actions.push(GameFeatureAction::RegisterCameraMode {
            target_class: Some("LyraCharacter".into()),
            mode: CameraModeSpec {
                id: format!("CM_Plugin_{i}"),
                ..CameraModeSpec::third_person_default()
            },
            push_immediately: true,
        });
        reg.register_plugin(plugin);
    }

    let mut exp = ExperienceDefinition::new("Exp_DagTest", "DAG Test Experience");
    exp.game_features_to_enable = vec![format!("Plugin_{}", n - 1)];
    exp.default_pawn_data = Some(PawnData {
        id: "PawnData_Dag".into(),
        pawn_class: "LyraCharacter".into(),
        input_config: Some(
            InputTagConfig::new("BaseInput").with_native("IA_Move", "InputTag.Move"),
        ),
        default_camera_mode: Some(CameraModeSpec::third_person_default()),
        ..PawnData::default()
    });
    reg.register_experience(exp);

    (reg, expected_order)
}

/// Validates cyclic plugin dependency rejection, strict FILO teardown restoring clean entity state,
/// and [`CameraModeStack`] finite FOV/arm bounds across arbitrary blends.
pub fn check_lyra_experience_dag_filo_and_camera_stack_bounds(
    chain_len: usize,
    cycle_len: usize,
    entity_count: usize,
    camera_samples: &[CameraModeSampleInput],
    eval_dts: &[f32],
) -> Result<(), String> {
    // 1. Cyclic dependency rejection must return CyclicPluginDependency without mutating state.
    let cyc_n = cycle_len.clamp(1, 5);
    let mut cyclic_reg = GameFeatureRegistry::new();
    for i in 0..cyc_n {
        let mut p = GameFeaturePlugin::new(format!("Cyc_{i}"), "1.0.0");
        p.dependencies.push(format!("Cyc_{}", (i + 1) % cyc_n));
        cyclic_reg.register_plugin(p);
    }
    let mut cyc_exp = ExperienceDefinition::new("Exp_Cycle", "Cyclic Experience");
    cyc_exp.game_features_to_enable = vec!["Cyc_0".into()];
    cyclic_reg.register_experience(cyc_exp);

    if !matches!(
        cyclic_reg.resolve_plugin_order(&["Cyc_0".into()]),
        Err(ExperienceError::CyclicPluginDependency(_))
    ) {
        return Err("GameFeatureRegistry failed to reject cyclic plugin dependency".into());
    }
    let mut cyclic_mgr = ExperienceManager::new(cyclic_reg);
    let mut cyc_world = World::new();
    if !matches!(
        cyclic_mgr.activate_experience("Exp_Cycle", &mut cyc_world),
        Err(ExperienceError::CyclicPluginDependency(_))
    ) {
        return Err("ExperienceManager failed to reject cyclic plugin activation".into());
    }

    // 2. Topological DAG activation + late entity hydration + strict FILO teardown.
    let (reg, expected_order) = build_plugin_dag(chain_len);
    let mut manager = ExperienceManager::new(reg);
    let mut world = World::new();

    let count = entity_count.clamp(1, 4);
    let mut entities = Vec::with_capacity(count);
    for idx in 0..count {
        let ent = world
            .spawn(ForeplayNodeMeta {
                ir_id: idx as u64 + 1,
                name: format!("Hero_{idx}"),
                godot_class: "LyraCharacter".into(),
            })
            .id();
        entities.push(ent);
    }

    let receipt = manager
        .activate_experience("Exp_DagTest", &mut world)
        .map_err(|e| format!("DAG activation failed: {e}"))?;
    if receipt.activated_plugins_order != expected_order {
        return Err(format!(
            "topological plugin order mismatch: got {:?}, expected {:?}",
            receipt.activated_plugins_order, expected_order
        ));
    }

    for p_id in &expected_order {
        if manager.registry.plugin_refcount(p_id) != 1 {
            return Err(format!("plugin `{p_id}` refcount != 1 after activation"));
        }
        if manager.registry.plugin_state(p_id) != GameFeaturePluginState::Active {
            return Err(format!("plugin `{p_id}` not Active after activation"));
        }
    }

    // Hydrate an extra late-spawned entity and ensure it also gets tracked & cleaned up on FILO teardown.
    let late_ent = world
        .spawn(ForeplayNodeMeta {
            ir_id: 999,
            name: "LateHero".into(),
            godot_class: "LyraCharacter".into(),
        })
        .id();
    let hydrated = manager
        .apply_active_experiences_to_entity(late_ent, &mut world)
        .map_err(|e| format!("late hydration failed: {e}"))?;
    if hydrated == 0 {
        return Err("late hydration applied 0 actions".into());
    }
    entities.push(late_ent);

    manager
        .deactivate_experience(&receipt, &mut world)
        .map_err(|e| format!("FILO deactivation failed: {e}"))?;

    for p_id in &expected_order {
        if manager.registry.plugin_refcount(p_id) != 0 {
            return Err(format!("plugin `{p_id}` leaked refcount after teardown"));
        }
        if manager.registry.plugin_state(p_id) != GameFeaturePluginState::Registered {
            return Err(format!("plugin `{p_id}` not Registered after teardown"));
        }
    }

    for ent in entities {
        if let Some(dyn_comps) = world.get::<DynamicInjectedComponents>(ent) {
            for i in 0..expected_order.len() {
                if dyn_comps.has_component(&format!("Comp_{i}")) {
                    return Err(format!("leaked injected component Comp_{i} on {ent:?}"));
                }
            }
        }
        if let Some(granted) = world.get::<GrantedAbilitySetRegistry>(ent) {
            for i in 0..expected_order.len() {
                if granted.has_ability(&format!("GA_{i}"))
                    || granted.has_attribute_set(&format!("Attr_{i}"))
                {
                    return Err(format!("leaked ability/attribute grant {i} on {ent:?}"));
                }
            }
        }
        if let Some(router) = world.get::<InputTagRouter>(ent)
            && !router.overlay_configs.is_empty()
        {
            return Err(format!("leaked InputTagRouter overlay on {ent:?}"));
        }
        if let Some(cam_stack) = world.get::<CameraModeStack>(ent)
            && !cam_stack.is_empty()
        {
            return Err(format!("leaked CameraModeStack layers on {ent:?}"));
        }
    }

    let ui_reg = world.resource::<ExperienceUiRegistry>();
    for i in 0..expected_order.len() {
        if ui_reg.contains_widget(&format!("Widget_{i}")) {
            return Err(format!("leaked widget Widget_{i} after FILO teardown"));
        }
    }
    let catalog = world.resource::<GlobalCameraModeCatalog>();
    if !catalog.is_empty() {
        return Err("leaked GlobalCameraModeCatalog entry after FILO teardown".into());
    }
    let active_state = world.resource::<ActiveExperienceState>();
    if !active_state.active_experience_ids.is_empty() || active_state.default_pawn_data.is_some() {
        return Err("ActiveExperienceState was not cleaned on FILO teardown".into());
    }

    if !matches!(
        manager.deactivate_experience(&receipt, &mut world),
        Err(ExperienceError::ReceiptAlreadyDeactivated(_))
    ) {
        return Err("double deactivation must return ReceiptAlreadyDeactivated".into());
    }

    // 3. CameraModeStack finite FOV/arm bounds across arbitrary pushes, pops, and blend evaluations.
    let mut stack = CameraModeStack::new();
    for (idx, sample) in camera_samples.iter().enumerate() {
        let blend_function = match sample.blend_fn_idx % 4 {
            0 => CameraBlendFunction::Linear,
            1 => CameraBlendFunction::EaseIn,
            2 => CameraBlendFunction::EaseOut,
            _ => CameraBlendFunction::EaseInOut,
        };
        let spec = CameraModeSpec {
            id: sample.id.clone(),
            kind: match idx % 4 {
                0 => CameraModeKind::ThirdPersonOffset,
                1 => CameraModeKind::FirstPersonAds,
                2 => CameraModeKind::TopDownArena,
                _ => CameraModeKind::DeathOrbit,
            },
            camera_type_tag: GameplayTag::new("Camera.Mode.Fuzz"),
            fov_deg: sample.fov_deg,
            pivot_offset: Vec3::new(0.0, 1.5, 0.0),
            arm_length: sample.arm_length,
            pitch_min_deg: sample.pitch_min_deg,
            pitch_max_deg: sample.pitch_max_deg,
            blend_time: sample.blend_time.max(0.0),
            blend_function,
            blend_exponent: sample.blend_exponent.clamp(0.1, 8.0),
        };
        stack.push_mode(spec);

        for &dt in eval_dts {
            let view = stack.evaluate(dt.max(0.0));
            if !view.fov_deg.is_finite() || !(5.0 - 1e-3..=170.0 + 1e-3).contains(&view.fov_deg) {
                return Err(format!(
                    "CameraModeStack FOV out of [5, 170]: {}",
                    view.fov_deg
                ));
            }
            if !view.arm_length.is_finite() || view.arm_length < -1e-4 {
                return Err(format!(
                    "CameraModeStack arm_length invalid: {}",
                    view.arm_length
                ));
            }
            if !view.pivot_offset.is_finite()
                || !view.pitch_min_deg.is_finite()
                || !view.pitch_max_deg.is_finite()
            {
                return Err("CameraModeStack produced non-finite view fields".into());
            }
        }
    }

    if let Some(first) = camera_samples.first() {
        let _ = stack.pop_mode(&first.id);
        let view = stack.evaluate(0.05);
        if !view.fov_deg.is_finite() || !view.arm_length.is_finite() || view.arm_length < -1e-4 {
            return Err("CameraModeStack invalid after pop_mode".into());
        }
    }

    Ok(())
}

pub fn verify_lyra_experience_dag_filo_and_camera_stack_bounds_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24usize {
        cases_executed += 1;
        let samples = vec![
            CameraModeSampleInput {
                id: "CM_Base".into(),
                fov_deg: 20.0 + (i as f32) * 5.0,
                arm_length: -2.0 + (i as f32) * 0.5,
                pitch_min_deg: -95.0,
                pitch_max_deg: 95.0,
                blend_time: 0.4,
                blend_fn_idx: (i % 4) as u8,
                blend_exponent: 0.5 + (i % 5) as f32,
            },
            CameraModeSampleInput {
                id: "CM_ADS".into(),
                fov_deg: 220.0,
                arm_length: 0.0,
                pitch_min_deg: -75.0,
                pitch_max_deg: 75.0,
                blend_time: 0.25,
                blend_fn_idx: ((i + 1) % 4) as u8,
                blend_exponent: 3.0,
            },
        ];
        if check_lyra_experience_dag_filo_and_camera_stack_bounds(
            2 + (i % 4),
            1 + (i % 4),
            1 + (i % 3),
            &samples,
            &[0.0, 0.05, 0.15, 0.3],
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave7_lyra_experience_dag_filo_and_camera_stack_bounds".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 64 (Wave 7.2): GOAP Regressive A* Goal Satisfaction & Monotonic Cost
// ============================================================================

/// Validates that any plan returned by [`plan_goap_astar`] has non-negative monotonic cost
/// and satisfies the target `goal` state when forward-simulated from `current`.
pub fn check_goap_regressive_astar_goal_satisfaction(
    init_mask: u8,
    goal_mask: u8,
    goal_target_mask: u8,
    action_specs: &[(u8, u8, u8, u8, f32)],
) -> Result<(), String> {
    const KEYS: [&str; 5] = ["k0", "k1", "k2", "k3", "k4"];

    let mut current = GoapWorldState::new();
    for (bit, key) in KEYS.iter().enumerate() {
        current.set_bool(*key, (init_mask & (1 << bit)) != 0);
    }

    let mut goal = GoapWorldState::new();
    for (bit, key) in KEYS.iter().enumerate() {
        if (goal_mask & (1 << bit)) != 0 {
            goal.set_bool(*key, (goal_target_mask & (1 << bit)) != 0);
        }
    }
    if goal.is_empty() {
        goal.set_bool("k0", (goal_target_mask & 1) != 0);
    }

    let mut actions = Vec::with_capacity(action_specs.len());
    for (idx, &(pre_mask, pre_val_mask, eff_mask, eff_val_mask, raw_cost)) in
        action_specs.iter().enumerate()
    {
        let cost = raw_cost.clamp(0.0, 100.0);
        let mut act = GoapAction::new(format!("act_{idx}"), cost);
        for (bit, key) in KEYS.iter().enumerate() {
            if (pre_mask & (1 << bit)) != 0 {
                act = act.with_bool_precondition(*key, (pre_val_mask & (1 << bit)) != 0);
            }
            if (eff_mask & (1 << bit)) != 0 {
                act = act.with_bool_effect(*key, (eff_val_mask & (1 << bit)) != 0);
            }
        }
        actions.push(act);
    }

    // Negative cost actions must be cleanly rejected.
    let bad_actions = vec![GoapAction::new("bad_neg", -1.0).with_bool_effect("k0", true)];
    if !current.satisfies(&goal)
        && !matches!(
            plan_goap_astar(&current, &goal, &bad_actions, 32),
            Err(GoapError::InvalidActionCost { .. })
        )
    {
        return Err("GOAP accepted negative action cost".into());
    }

    match plan_goap_astar(&current, &goal, &actions, 512) {
        Ok(plan) => {
            if !plan.total_cost.is_finite() || plan.total_cost < 0.0 {
                return Err(format!("invalid GOAP plan total_cost: {}", plan.total_cost));
            }
            let mut sim = current.clone();
            let mut running_cost = 0.0f32;
            for step in &plan.steps {
                if !step.cost.is_finite() || step.cost < 0.0 {
                    return Err(format!(
                        "GOAP step `{}` has invalid cost: {}",
                        step.action_id, step.cost
                    ));
                }
                let next_cost = running_cost + step.cost;
                if next_cost + 1e-6 < running_cost {
                    return Err("GOAP cumulative cost decreased".into());
                }
                running_cost = next_cost;

                let act = actions
                    .iter()
                    .find(|a| a.id == step.action_id)
                    .ok_or_else(|| format!("unknown action `{}` in GOAP plan", step.action_id))?;
                if !sim.satisfies(&act.preconditions) {
                    return Err(format!(
                        "GOAP forward sim violated preconditions for `{}`",
                        step.action_id
                    ));
                }
                sim.merge(&act.effects);
            }
            if (running_cost - plan.total_cost).abs() > 1e-3 {
                return Err(format!(
                    "GOAP step cost sum ({running_cost}) != total_cost ({})",
                    plan.total_cost
                ));
            }
            if !sim.satisfies(&goal) {
                return Err("GOAP forward-simulated plan failed to satisfy goal".into());
            }
        }
        Err(GoapError::NoValidPlan | GoapError::MaxExpansionsExceeded(_)) => {}
        Err(e) => return Err(format!("unexpected GOAP error: {e}")),
    }

    Ok(())
}

pub fn verify_goap_regressive_astar_goal_satisfaction_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..32u8 {
        cases_executed += 1;
        let specs = vec![
            (0b00001, 0b00000, 0b00010, 0b00010, 1.5),
            (0b00010, 0b00010, 0b00101, 0b00100, 2.0),
            (0b00100, 0b00100, 0b01000, 0b01000, 3.0),
            (0b00000, 0b00000, 0b00001, 0b00001, 1.0),
            (0b01000, 0b01000, 0b10000, 0b10000, 0.5 + f32::from(i % 5)),
        ];
        if check_goap_regressive_astar_goal_satisfaction(i, 0b10001, 0b10001, &specs).is_err() {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave7_goap_regressive_astar_goal_satisfaction".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 65 (Wave 7.3): AI Flock, Eyes GazeController & FlowLane Zero-NaN
// ============================================================================

fn measure_gaze_yaw_pitch(dir: Vec3, body_forward: Vec3) -> (f32, f32) {
    let fwd = if body_forward.length_squared() > 1e-6 {
        body_forward.normalize()
    } else {
        Vec3::NEG_Z
    };
    let world_up = if fwd.dot(Vec3::Y).abs() < 0.99 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let right = fwd.cross(world_up).normalize();
    let local_up = right.cross(fwd).normalize();

    let fwd_c = dir.dot(fwd);
    let right_c = dir.dot(right);
    let up_c = dir.dot(local_up);
    let yaw = right_c.atan2(fwd_c);
    let horiz = (fwd_c * fwd_c + right_c * right_c).sqrt();
    let pitch = up_c.atan2(horiz);
    (yaw, pitch)
}

/// Validates:
/// - `FlockSimulation` at coincident `0.0` positions never emits NaN/Inf and respects `AquariumBounds`
/// - `GazeController` emits finite unit directions and respects yaw/pitch limits
/// - `SidewalkLane` + `step_lane_crowd` never emits NaN/Inf even at coincident `0.0` positions
#[allow(clippy::too_many_arguments)]
pub fn check_ai_flock_eyes_flow_zero_nan(
    member_count: usize,
    bounds_half_extent: f32,
    max_yaw_rad: f32,
    max_pitch_rad: f32,
    target_dir_angles: (f32, f32),
    sweep_half_angle: f32,
    flow_agent_count: usize,
    seed: u64,
) -> Result<(), String> {
    // 1. FlockSimulation with coincident Vec3::ZERO members, threat, and obstacle.
    let ext = bounds_half_extent.clamp(6.0, 25.0);
    let bounds = AquariumBounds {
        center: Vec3::ZERO,
        half_extents: Vec3::new(ext, ext * 0.75, ext),
        max_height: Some(ext * 0.65),
    };
    let mut sim = FlockSimulation::new(FlockConfig::default(), Some(bounds), seed);
    let count = member_count.clamp(3, 18);
    sim.spawn_in_sphere(count, Vec3::ZERO, 2.0);
    // Force multiple members to exact coincident 0.0 positions & zero velocities.
    for m in sim.members.iter_mut().take(3) {
        m.position = Vec3::ZERO;
        m.velocity = Vec3::ZERO;
    }

    let coincident_threat = FlockThreat {
        position: Vec3::ZERO,
        awareness_radius: 2.5,
    };
    let coincident_obstacle = FlockObstacle {
        center: Vec3::ZERO,
        radius: 0.75,
    };

    for step in 0..150usize {
        if step < 20 {
            sim.step(&[coincident_threat], &[coincident_obstacle]);
        } else {
            // Allow bounds containment steering to settle inside AquariumBounds cleanly.
            sim.step(&[], &[]);
        }
        for m in &sim.members {
            if !m.position.is_finite() || !m.velocity.is_finite() {
                return Err(format!(
                    "FlockSimulation emitted non-finite state at step {step}: pos={:?}, vel={:?}",
                    m.position, m.velocity
                ));
            }
        }
    }

    let max_h = bounds.max_height.unwrap_or(bounds.half_extents.y);
    for m in &sim.members {
        if m.position.x.abs() > bounds.half_extents.x + 2.5
            || m.position.y.abs() > bounds.half_extents.y + 2.5
            || m.position.z.abs() > bounds.half_extents.z + 2.5
            || m.position.y > max_h + 2.0
        {
            return Err(format!(
                "FlockSimulation member escaped AquariumBounds ({bounds:?}): {:?}",
                m.position
            ));
        }
    }

    // 2. Eyes visibility + illumination + GazeController yaw/pitch limit enforcement.
    let yaw_lim = max_yaw_rad.clamp(0.15, 1.5);
    let pitch_lim = max_pitch_rad.clamp(0.15, 1.2);
    let body_fwd = Vec3::NEG_Z;
    let observer_pos = Vec3::new(1.0, 1.6, 2.0);

    let mut gaze = GazeController::new(body_fwd);
    gaze.max_yaw_radians = yaw_lim;
    gaze.max_pitch_radians = pitch_lim;

    // Coincident target_pos == observer_pos must not produce NaN.
    gaze.set_mode(GazeMode::LookAtTarget {
        target_pos: observer_pos,
    });
    let dir_coincident = gaze.step(observer_pos, body_fwd, 1.0 / 60.0);
    if !dir_coincident.is_finite() || (dir_coincident.length() - 1.0).abs() > 1e-3 {
        return Err("GazeController failed coincident target check".into());
    }

    // Arbitrary target direction (including behind the observer) must converge within yaw/pitch limits.
    let (az, el) = target_dir_angles;
    let look_dir = Vec3::new(az.sin() * el.cos(), el.sin(), -az.cos() * el.cos());
    gaze.set_mode(GazeMode::LookAtTarget {
        target_pos: observer_pos + look_dir * 10.0,
    });
    for _ in 0..80 {
        let dir = gaze.step(observer_pos, body_fwd, 1.0 / 30.0);
        if !dir.is_finite() || (dir.length() - 1.0).abs() > 1e-3 {
            return Err("GazeController emitted non-finite or non-unit direction".into());
        }
    }
    let (yaw, pitch) = measure_gaze_yaw_pitch(gaze.current_direction, body_fwd);
    if yaw.abs() > yaw_lim + 1e-3 || pitch.abs() > pitch_lim + 1e-3 {
        return Err(format!(
            "GazeController exceeded limits: yaw={yaw} (max={yaw_lim}), pitch={pitch} (max={pitch_lim})"
        ));
    }

    // Horizontal ScanSweep with extreme half_angle must stay within max_yaw_radians at every tick.
    let mut sweep_gaze = GazeController::new(body_fwd);
    sweep_gaze.max_yaw_radians = yaw_lim;
    sweep_gaze.max_pitch_radians = pitch_lim;
    sweep_gaze.set_mode(GazeMode::ScanSweep {
        half_angle_radians: sweep_half_angle.clamp(0.1, 3.1),
        frequency_hz: 0.75,
        pitch_radians: 0.0,
    });
    for _ in 0..45 {
        let dir = sweep_gaze.step(observer_pos, body_fwd, 1.0 / 30.0);
        if !dir.is_finite() {
            return Err("GazeController ScanSweep emitted NaN/Inf".into());
        }
        let (syaw, spitch) = measure_gaze_yaw_pitch(dir, body_fwd);
        if syaw.abs() > yaw_lim + 1e-3 || spitch.abs() > pitch_lim + 1e-3 {
            return Err(format!(
                "ScanSweep exceeded limits: yaw={syaw} (max={yaw_lim}), pitch={spitch} (max={pitch_lim})"
            ));
        }
    }

    // SaccadeSequence + visibility/illumination sanity at coincident point.
    sweep_gaze.set_mode(GazeMode::SaccadeSequence {
        fixations: vec![SaccadeFixation {
            position: observer_pos,
            hold_secs: 0.05,
        }],
    });
    let sac_dir = sweep_gaze.step(observer_pos, body_fwd, 0.02);
    if !sac_dir.is_finite() {
        return Err("GazeController SaccadeSequence emitted NaN/Inf".into());
    }
    let illum = compute_point_illumination(
        Vec3::ZERO,
        0.0,
        &[
            LightSourceSample {
                kind: LightKind::Point {
                    position: Vec3::ZERO,
                    radius: 0.0,
                },
                intensity: 1.0,
                casts_shadow: false,
            },
            LightSourceSample {
                kind: LightKind::Spot {
                    position: Vec3::ZERO,
                    direction: Vec3::ZERO,
                    radius: 0.0,
                    inner_half_angle_rad: 0.2,
                    outer_half_angle_rad: 0.5,
                },
                intensity: 1.0,
                casts_shadow: false,
            },
        ],
        &[false, false],
    );
    if !illum.is_finite() {
        return Err("compute_point_illumination emitted NaN/Inf".into());
    }
    let vis = evaluate_target_visibility(
        &EyesAcuityConfig::default(),
        Vec3::ZERO,
        Vec3::ZERO,
        &EyeTargetObservation::new(EntityId(7), Vec3::ZERO),
    );
    if !vis.visibility_score.is_finite() || !vis.distance.is_finite() {
        return Err("evaluate_target_visibility emitted NaN/Inf at coincident zero".into());
    }

    // 3. FlowLane with coincident agents at Vec2::ZERO.
    let lane = SidewalkLane::new(
        1,
        vec![Vec2::new(-12.0, 0.0), Vec2::new(12.0, 0.0)],
        false,
        2.5,
        1.6,
    )
    .with_bidirectional(true, 0.8);
    let flow_cfg = FlowLaneConfig::default();
    let avoid = CrowdAvoidance::new(CrowdConfig {
        neighbor_dist: 5.0,
        time_horizon: 1.5,
        dt: 1.0 / 30.0,
        safety_margin: 0.05,
    });

    let n_flow = flow_agent_count.clamp(2, 10);
    let mut agents: Vec<CrowdAgent> = (0..n_flow)
        .map(|i| CrowdAgent {
            id: EntityId(i as u64 + 1),
            position: Vec2::ZERO,
            velocity: Vec2::ZERO,
            preferred_velocity: Vec2::ZERO,
            radius: 0.4,
            max_speed: 2.2,
        })
        .collect();
    let mut states: Vec<LaneAgentState> = (0..n_flow)
        .map(|i| {
            LaneAgentState::new(
                1,
                if i % 2 == 0 {
                    LaneTravelDirection::Forward
                } else {
                    LaneTravelDirection::Reverse
                },
            )
        })
        .collect();
    let mut scratch = vec![Vec2::ZERO; n_flow];

    for _ in 0..20 {
        step_lane_crowd(
            std::slice::from_ref(&lane),
            &mut states,
            &mut agents,
            &mut scratch,
            &avoid,
            &flow_cfg,
        );
        for a in &agents {
            if !a.position.is_finite()
                || !a.velocity.is_finite()
                || !a.preferred_velocity.is_finite()
            {
                return Err("FlowLane emitted non-finite CrowdAgent state".into());
            }
            if a.velocity.length() > a.max_speed + 1e-2 {
                return Err(format!(
                    "FlowLane velocity {} exceeded max_speed {}",
                    a.velocity.length(),
                    a.max_speed
                ));
            }
        }
    }

    Ok(())
}

pub fn verify_ai_flock_eyes_flow_zero_nan_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..20u64 {
        cases_executed += 1;
        let az = (i as f32) * 0.45 - 3.0;
        let el = ((i % 5) as f32 - 2.0) * 0.5;
        if check_ai_flock_eyes_flow_zero_nan(
            6 + (i % 6) as usize,
            8.0 + (i % 4) as f32 * 2.0,
            0.3 + (i % 5) as f32 * 0.25,
            0.25 + (i % 4) as f32 * 0.2,
            (az, el),
            0.4 + (i % 6) as f32 * 0.4,
            2 + (i % 5) as usize,
            i + 1,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave7_ai_flock_eyes_flow_zero_nan".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 66 (Wave 7.4): JRPG CTB Timeline & Elemental Affinities
// ============================================================================

/// Validates that [`CtbTurnTimeline::predict_turns`] never stalls with positive speeds and that
/// [`ElementalAffinityMatrix`] enforces `Absorb` (heal, 0 dmg) and `Null` (0 dmg, 0 heal) rules.
pub fn check_jrpg_ctb_timeline_and_elemental_affinities(
    agilities: &[f64],
    predict_count: usize,
    haste_mult: f64,
    delay_ticks: f64,
    base_damage: f64,
    element_idx: u8,
) -> Result<(), String> {
    let mut timeline = CtbTurnTimeline::new(100.0);
    for (idx, &raw_agi) in agilities.iter().enumerate() {
        let agi = raw_agi.clamp(0.5, 500.0);
        let team = if idx % 2 == 0 {
            CombatTeam::Party
        } else {
            CombatTeam::Enemy
        };
        let row = if idx % 3 == 0 {
            PartyRow::Back
        } else {
            PartyRow::Front
        };
        timeline.add_combatant(format!("actor_{idx}"), team, agi, row);
    }

    if !agilities.is_empty() {
        let _ = timeline.apply_haste("actor_0", haste_mult.clamp(0.2, 5.0));
        let _ = timeline.apply_delay("actor_0", delay_ticks.clamp(0.0, 50.0));
    }

    let n = predict_count.clamp(1, 32);
    let snap_before = timeline.clone();
    let predicted = timeline.predict_turns(n);
    if timeline != snap_before {
        return Err("predict_turns mutated timeline state".into());
    }
    if !agilities.is_empty() && predicted.len() != n {
        return Err(format!(
            "CTB predict_turns stalled: requested {n}, returned {}",
            predicted.len()
        ));
    }

    let mut prev_tick = 0.0f64;
    for turn in &predicted {
        if !turn.turn_tick.is_finite() || turn.turn_tick + 1e-9 < prev_tick {
            return Err(format!(
                "CTB predicted turn_tick regressed or non-finite: prev={prev_tick}, cur={}",
                turn.turn_tick
            ));
        }
        prev_tick = turn.turn_tick;
    }

    // Preview with action must also return N finite non-decreasing turns.
    if !agilities.is_empty() {
        let preview = timeline.preview_with_action("actor_0", 1.5, n);
        if preview.len() != n {
            return Err("CTB preview_with_action stalled".into());
        }
        for turn in &preview {
            if !turn.turn_tick.is_finite() {
                return Err("CTB preview_with_action emitted non-finite turn_tick".into());
            }
        }
    }

    // Commit turns and confirm positive progress.
    let mut committed_prev_tick = timeline.current_tick;
    for _ in 0..n {
        if let Some(_actor) = timeline.commit_current_turn(1.0) {
            if !timeline.current_tick.is_finite()
                || timeline.current_tick + 1e-9 < committed_prev_tick
            {
                return Err("CTB commit_current_turn regressed current_tick".into());
            }
            committed_prev_tick = timeline.current_tick;
        }
    }

    // ElementalAffinityMatrix rules: Absorb heals & deals 0; Null deals 0 & heals 0; Weak grants bonus turn.
    let elements = [
        Element::Physical,
        Element::Fire,
        Element::Ice,
        Element::Lightning,
        Element::Wind,
        Element::Earth,
        Element::Water,
        Element::Light,
        Element::Dark,
        Element::Almighty,
    ];
    let elem = elements[element_idx as usize % elements.len()];
    let expected_base = if base_damage.is_finite() {
        base_damage.max(0.0)
    } else {
        0.0
    };

    let absorb_mat = ElementalAffinityMatrix::new().with_affinity(elem, ElementalAffinity::Absorb);
    let absorb_res = absorb_mat.resolve_damage(elem, base_damage);
    if absorb_res.damage_dealt != 0.0
        || absorb_res.damage_multiplier != 0.0
        || (absorb_res.heal_amount - expected_base).abs() > 1e-9
        || absorb_res.grants_bonus_turn
    {
        return Err(format!("Absorb invariant failed: {absorb_res:?}"));
    }

    let null_mat = ElementalAffinityMatrix::new().with_affinity(elem, ElementalAffinity::Null);
    let null_res = null_mat.resolve_damage(elem, base_damage);
    if null_res.damage_dealt != 0.0
        || null_res.damage_multiplier != 0.0
        || null_res.heal_amount != 0.0
        || null_res.grants_bonus_turn
    {
        return Err(format!("Null invariant failed: {null_res:?}"));
    }

    let weak_mat = ElementalAffinityMatrix::new().with_affinity(elem, ElementalAffinity::Weak);
    let weak_res = weak_mat.resolve_damage(elem, base_damage);
    if (weak_res.damage_dealt - expected_base * 1.5).abs() > 1e-6
        || weak_res.heal_amount != 0.0
        || !weak_res.grants_bonus_turn
    {
        return Err(format!("Weak invariant failed: {weak_res:?}"));
    }

    let row_dmg = PartyRow::apply_damage_modifiers(
        PartyRow::Back,
        PartyRow::Back,
        AttackKind::Melee,
        base_damage,
    );
    if !row_dmg.is_finite() || row_dmg < 0.0 {
        return Err(format!("PartyRow damage invalid: {row_dmg}"));
    }

    Ok(())
}

pub fn verify_jrpg_ctb_timeline_and_elemental_affinities_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24u8 {
        cases_executed += 1;
        let agis = vec![10.0 + f64::from(i) * 2.0, 22.0, 35.0, 8.0];
        if check_jrpg_ctb_timeline_and_elemental_affinities(
            &agis,
            6 + (i as usize % 16),
            0.5 + f64::from(i % 4) * 0.5,
            f64::from(i % 5) * 3.0,
            if i % 7 == 0 {
                -20.0
            } else {
                100.0 + f64::from(i) * 15.0
            },
            i,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave7_jrpg_ctb_timeline_and_elemental_affinities".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 67 (Wave 7.5): Vehicle Gearbox Hysteresis & IDM Safe Stopping
// ============================================================================

/// Validates [`TransmissionGearbox`] stays in `1..=num_gears` across random forward RPM/speed
/// sweeps and [`TrafficVehicleFollower`] commands braking deceleration when closing on a stopped car.
pub fn check_vehicle_gearbox_hysteresis_and_idm_safe_stopping(
    speeds_mps: &[f32],
    throttles: &[f32],
    closing_speed_mps: f32,
    lead_gap_m: f32,
    sim_initial_gap_m: f32,
) -> Result<(), String> {
    let mut gearbox = TransmissionGearbox::default();
    let num_gears = gearbox.gear_ratios.len() as i8;
    let wheel_radius = 0.34;
    let dt = 1.0 / 60.0;

    for (&raw_speed, &raw_throttle) in speeds_mps.iter().zip(throttles.iter()) {
        let speed = raw_speed.clamp(0.0, 75.0);
        let throttle = raw_throttle.clamp(0.0, 1.0);
        let out = gearbox.step(dt, speed, wheel_radius, throttle);

        if out.gear < 1 || out.gear > num_gears {
            return Err(format!(
                "TransmissionGearbox gear {} outside 1..={num_gears}",
                out.gear
            ));
        }
        if gearbox.current_gear != out.gear {
            return Err("TransmissionGearbox current_gear != output.gear".into());
        }
        if !out.engine_rpm.is_finite()
            || out.engine_rpm < gearbox.idle_rpm - 1e-3
            || out.engine_rpm > gearbox.redline_rpm + 1e-3
        {
            return Err(format!(
                "TransmissionGearbox RPM {} outside [{}, {}]",
                out.engine_rpm, gearbox.idle_rpm, gearbox.redline_rpm
            ));
        }
        if !out.normalized_torque.is_finite()
            || !(0.0..=1.0).contains(&out.normalized_torque)
            || !out.drive_force_n.is_finite()
            || !out.aero_drag_n.is_finite()
            || !out.downforce_n.is_finite()
        {
            return Err("TransmissionGearbox emitted invalid torque or force".into());
        }
    }

    // Cooldown anti-hunting check: trigger upshift at high speed, then verify cooldown blocks immediate flip.
    let mut hunt_box = TransmissionGearbox::default();
    let _ = hunt_box.step(0.5, 25.0, wheel_radius, 1.0);
    let gear_after_up = hunt_box.current_gear;
    if gear_after_up > 1 && hunt_box.shift_timer_s > 0.0 {
        let _ = hunt_box.step(0.01, 0.5, wheel_radius, 0.2);
        if hunt_box.current_gear != gear_after_up {
            return Err("TransmissionGearbox shifted during active cooldown".into());
        }
    }

    // IDM rapid closing on a stopped lead vehicle MUST command negative acceleration (braking).
    let v_close = closing_speed_mps.clamp(6.0, 35.0);
    let gap = lead_gap_m.clamp(0.5, 20.0);
    let follower = TrafficVehicleFollower::new(1, 0.0, v_close, TrafficIdmConfig::default());
    let stopped_lead = Some(LeadVehicleObservation {
        gap_m: gap,
        speed_mps: 0.0,
    });
    let accel = follower.compute_acceleration(v_close, stopped_lead);
    if !accel.is_finite() || accel >= 0.0 {
        return Err(format!(
            "IDM failed to command braking deceleration when closing at {v_close} m/s with gap {gap} m: accel={accel}"
        ));
    }
    let vehicle_input = follower.to_vehicle_input(v_close, stopped_lead, 0.0, 0.0);
    if vehicle_input.brake <= 0.0 || vehicle_input.throttle != 0.0 {
        return Err(format!(
            "IDM VehicleInput did not engage brake: {vehicle_input:?}"
        ));
    }

    // Full 1D kinematic approach simulation from moderate headway must stop safely without collision.
    let start_gap = sim_initial_gap_m.clamp(30.0, 80.0);
    let mut ego = TrafficVehicleFollower::new(1, 0.0, 15.0, TrafficIdmConfig::default());
    let lead_pos = start_gap;
    for _ in 0..300 {
        let cur_gap = lead_pos - ego.distance_along_lane_m;
        if cur_gap <= 0.0 {
            return Err(format!(
                "IDM follower collided with stopped lead car (gap={cur_gap})"
            ));
        }
        let a = ego.step_lane(
            0.05,
            Some(LeadVehicleObservation {
                gap_m: cur_gap,
                speed_mps: 0.0,
            }),
        );
        if !a.is_finite() || !ego.speed_mps.is_finite() || !ego.distance_along_lane_m.is_finite() {
            return Err("IDM step_lane emitted non-finite kinematics".into());
        }
    }

    Ok(())
}

pub fn verify_vehicle_gearbox_hysteresis_and_idm_safe_stopping_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;
    for i in 0..24u32 {
        cases_executed += 1;
        let speeds: Vec<f32> = (0..32).map(|k| (((k + i) % 16) as f32) * 3.5).collect();
        let throttles: Vec<f32> = (0..32)
            .map(|k| 0.1 + (((k * 3 + i) % 9) as f32) * 0.1)
            .collect();
        if check_vehicle_gearbox_hysteresis_and_idm_safe_stopping(
            &speeds,
            &throttles,
            8.0 + (i as f32),
            1.0 + (i % 12) as f32,
            35.0 + (i as f32) * 1.5,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }
    VerificationReceipt {
        suite_name: "wave7_vehicle_gearbox_hysteresis_and_idm_safe_stopping".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Suite 68 (Wave 7.6): BVH Mocap Hostile Fuzz & Finite FK Positions
// ============================================================================

/// Builds a valid synthetic 2-bone BVH clip for randomized FK verification.
fn build_valid_bvh_sample(
    root_offset: [f32; 3],
    child_offset: [f32; 3],
    frame_time: f32,
    frames: &[[f32; 9]],
) -> String {
    let mut out = format!(
        "HIERARCHY\n\
         ROOT Hips\n\
         {{\n\
         \tOFFSET {:.4} {:.4} {:.4}\n\
         \tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n\
         \tJOINT Spine\n\
         \t{{\n\
         \t\tOFFSET {:.4} {:.4} {:.4}\n\
         \t\tCHANNELS 3 Zrotation Xrotation Yrotation\n\
         \t\tEnd Site\n\
         \t\t{{\n\
         \t\t\tOFFSET 0.0 0.25 0.0\n\
         \t\t}}\n\
         \t}}\n\
         }}\n\
         MOTION\n\
         Frames: {}\n\
         Frame Time: {:.6}\n",
        root_offset[0],
        root_offset[1],
        root_offset[2],
        child_offset[0],
        child_offset[1],
        child_offset[2],
        frames.len(),
        frame_time.clamp(0.001, 0.2),
    );
    for row in frames {
        out.push_str(&format!(
            "{:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4}\n",
            row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8]
        ));
    }
    out
}

/// Validates that [`parse_bvh`] never panics on hostile/arbitrary strings and that valid parsed
/// clips evaluate to finite forward-kinematics positions without out-of-bounds panics.
pub fn check_bvh_mocap_hostile_fuzz_never_panics(
    hostile_inputs: &[String],
    root_offset: [f32; 3],
    child_offset: [f32; 3],
    frame_time: f32,
    frames: &[[f32; 9]],
) -> Result<(), String> {
    for raw in hostile_inputs {
        if let Ok(clip) = parse_bvh(raw) {
            if !clip.frame_time.is_finite() || !clip.duration_seconds().is_finite() {
                return Err("parse_bvh accepted non-finite frame_time or duration".into());
            }
            for f_idx in 0..clip.frames.len().min(8) {
                let positions = evaluate_frame_world_positions(&clip, f_idx);
                for pos in positions {
                    if !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() {
                        return Err("hostile BVH clip produced non-finite FK position".into());
                    }
                }
            }
            let oob = evaluate_frame_world_positions(&clip, clip.frames.len().saturating_add(1));
            if !oob.is_empty() {
                return Err("out-of-bounds BVH frame did not return empty Vec".into());
            }
        }
    }

    if !frames.is_empty() {
        let valid_text = build_valid_bvh_sample(root_offset, child_offset, frame_time, frames);
        let clip = parse_bvh(&valid_text)
            .map_err(|e| format!("valid synthetic BVH failed parse_bvh: {e}"))?;
        if clip.joints.len() != 2 || clip.frames.len() != frames.len() {
            return Err("valid synthetic BVH joint/frame count mismatch".into());
        }
        if !clip.duration_seconds().is_finite() {
            return Err("valid BVH duration_seconds non-finite".into());
        }
        for f_idx in 0..clip.frames.len() {
            let positions = evaluate_frame_world_positions(&clip, f_idx);
            if positions.len() != clip.joints.len() {
                return Err("FK position count mismatch".into());
            }
            for pos in positions {
                if !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() {
                    return Err("valid BVH produced non-finite FK position".into());
                }
            }
        }
        if !evaluate_frame_world_positions(&clip, clip.frames.len()).is_empty() {
            return Err("OOB frame evaluation did not return empty Vec".into());
        }
    }

    Ok(())
}

pub fn verify_bvh_mocap_hostile_fuzz_never_panics_suite() -> VerificationReceipt {
    let mut cases_executed = 0;
    let mut invariants_held = true;

    let hostile_corpus: Vec<String> = vec![
        "".into(),
        "   \n\t  ".into(),
        "HIERARCHY\nROOT Hips\n{\n  OFFSET NaN 0 0\n}".into(),
        "HIERARCHY\nROOT Hips\n{\n  OFFSET inf -inf 1.0\n}".into(),
        "HIERARCHY\nROOT Hips\n{\n  CHANNELS 999999 Xposition\n}".into(),
        "HIERARCHY\nROOT Hips\n{\n  OFFSET 0 0 0\n  CHANNELS 3 Xrotation Yrotation Zrotation\n}\nMOTION\nFrames: 10\nFrame Time: -0.01\n0 0 0\n".into(),
        "HIERARCHY\nROOT A\n{\n  OFFSET 0 0 0\n  CHANNELS 1 Xrotation\n  JOINT B\n  {\n    OFFSET 0 1 0\n    CHANNELS 1 Yrotation\n".into(),
        "MOTION\nFrames: 1\nFrame Time: 0.0333\n1 2 3\n".into(),
        "HIERARCHY\nROOT Hips\n{\n  OFFSET 0 0 0\n  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n}\nMOTION\nFrames: 2\nFrame Time: 0.033\n1 2 3 4 5\n".into(),
        "HIERARCHY\nROOT Hips\n{\n  OFFSET 0 0 0\n  CHANNELS 0\n}\nMOTION\nFrames: 1\nFrame Time: 0.0\n".into(),
    ];

    for i in 0..20usize {
        cases_executed += 1;
        let frames = vec![
            [
                (i as f32) * 0.25,
                1.0,
                -0.5,
                15.0 * (i as f32),
                -20.0,
                5.0,
                10.0,
                -15.0,
                30.0,
            ],
            [0.0, 1.1, 0.5, -45.0, 25.0, 90.0, -5.0, 12.0, -40.0],
        ];
        if check_bvh_mocap_hostile_fuzz_never_panics(
            &hostile_corpus,
            [0.0, 0.9, 0.0],
            [0.0, 0.45, 0.0],
            1.0 / 30.0,
            &frames,
        )
        .is_err()
        {
            invariants_held = false;
        }
    }

    VerificationReceipt {
        suite_name: "wave7_bvh_mocap_hostile_fuzz_never_panics".into(),
        cases_executed,
        invariants_held,
    }
}

// ============================================================================
// Adversarial Proptest Suites (Wave 7)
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

        /// Wave 7.1: Lyra Experience cyclic plugin rejection, strict FILO teardown & CameraModeStack bounds.
        #[test]
        fn prop_lyra_experience_dag_filo_and_camera_stack_bounds(
            chain_len in 2usize..=6,
            cycle_len in 1usize..=5,
            entity_count in 1usize..=4,
            raw_cams in prop::collection::vec(
                (
                    -50.0f32..300.0,
                    -10.0f32..50.0,
                    -120.0f32..0.0,
                    0.0f32..120.0,
                    0.0f32..1.5,
                    0u8..4,
                    0.2f32..6.0,
                ),
                1..=4,
            ),
            dts in prop::collection::vec(0.0f32..0.4, 1..=5),
        ) {
            let samples: Vec<CameraModeSampleInput> = raw_cams
                .into_iter()
                .enumerate()
                .map(|(idx, (fov_deg, arm_length, pitch_min_deg, pitch_max_deg, blend_time, blend_fn_idx, blend_exponent))| {
                    CameraModeSampleInput {
                        id: format!("CM_{idx}"),
                        fov_deg,
                        arm_length,
                        pitch_min_deg,
                        pitch_max_deg,
                        blend_time,
                        blend_fn_idx,
                        blend_exponent,
                    }
                })
                .collect();
            let res = check_lyra_experience_dag_filo_and_camera_stack_bounds(
                chain_len,
                cycle_len,
                entity_count,
                &samples,
                &dts,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 7.2: GOAP regressive A* goal satisfaction and non-negative monotonic cost.
        #[test]
        fn prop_goap_regressive_astar_goal_satisfaction(
            init_mask in any::<u8>(),
            goal_mask in any::<u8>(),
            goal_target_mask in any::<u8>(),
            action_specs in prop::collection::vec(
                (any::<u8>(), any::<u8>(), any::<u8>(), any::<u8>(), 0.0f32..25.0),
                1..=10,
            ),
        ) {
            let res = check_goap_regressive_astar_goal_satisfaction(
                init_mask,
                goal_mask,
                goal_target_mask,
                &action_specs,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 7.3: AI flock, eyes GazeController & flow_lane zero-NaN & bounds invariants.
        #[test]
        fn prop_ai_flock_eyes_flow_zero_nan(
            member_count in 3usize..=14,
            bounds_half_extent in 6.0f32..20.0,
            max_yaw_rad in 0.2f32..1.4,
            max_pitch_rad in 0.2f32..1.1,
            az in -std::f32::consts::PI..std::f32::consts::PI,
            el in -1.5f32..1.5,
            sweep_half_angle in 0.1f32..3.0,
            flow_agent_count in 2usize..=8,
            seed in any::<u64>(),
        ) {
            let res = check_ai_flock_eyes_flow_zero_nan(
                member_count,
                bounds_half_extent,
                max_yaw_rad,
                max_pitch_rad,
                (az, el),
                sweep_half_angle,
                flow_agent_count,
                seed,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 7.4: JRPG CTB timeline non-stalling prediction & elemental Absorb/Null invariants.
        #[test]
        fn prop_jrpg_ctb_timeline_and_elemental_affinities(
            agilities in prop::collection::vec(0.5f64..400.0, 1..=8),
            predict_count in 1usize..=24,
            haste_mult in 0.2f64..5.0,
            delay_ticks in 0.0f64..40.0,
            base_damage in -50.0f64..5000.0,
            element_idx in 0u8..10,
        ) {
            let res = check_jrpg_ctb_timeline_and_elemental_affinities(
                &agilities,
                predict_count,
                haste_mult,
                delay_ticks,
                base_damage,
                element_idx,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 7.5: Vehicle TransmissionGearbox valid 1..=num_gears & IDM safe braking.
        #[test]
        fn prop_vehicle_gearbox_hysteresis_and_idm_safe_stopping(
            speeds in prop::collection::vec(0.0f32..75.0, 4..=40),
            throttles in prop::collection::vec(0.0f32..1.0, 4..=40),
            closing_speed_mps in 6.0f32..32.0,
            lead_gap_m in 0.5f32..18.0,
            sim_initial_gap_m in 32.0f32..75.0,
        ) {
            let res = check_vehicle_gearbox_hysteresis_and_idm_safe_stopping(
                &speeds,
                &throttles,
                closing_speed_mps,
                lead_gap_m,
                sim_initial_gap_m,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }

        /// Wave 7.6: BVH mocap hostile fuzzing never panics & valid FK positions are finite.
        #[test]
        fn prop_bvh_mocap_hostile_fuzz_never_panics(
            hostile_blobs in prop::collection::vec("[\\x09-\\x7E]{0,180}", 1..=6),
            root_offset in [-5.0f32..5.0, -5.0f32..5.0, -5.0f32..5.0],
            child_offset in [-2.0f32..2.0, -2.0f32..2.0, -2.0f32..2.0],
            frame_time in 0.004f32..0.1,
            frames in prop::collection::vec(
                [
                    -50.0f32..50.0,
                    -50.0f32..50.0,
                    -50.0f32..50.0,
                    -360.0f32..360.0,
                    -360.0f32..360.0,
                    -360.0f32..360.0,
                    -360.0f32..360.0,
                    -360.0f32..360.0,
                    -360.0f32..360.0,
                ],
                1..=5,
            ),
        ) {
            let res = check_bvh_mocap_hostile_fuzz_never_panics(
                &hostile_blobs,
                root_offset,
                child_offset,
                frame_time,
                &frames,
            );
            prop_assert!(res.is_ok(), "{:?}", res);
        }
    }
}
