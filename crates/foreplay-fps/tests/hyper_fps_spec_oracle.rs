#![forbid(unsafe_code)]
//! Sheet 6 (`HyperFPS`) headless spec oracle, adversarial non-finite poisoning suite,
//! and `--release` throughput micro-bench.

use std::hint::black_box;
use std::time::Instant;

use bevy_math::{Vec2, Vec3};
use foreplay_fps::{
    HYPER_FPS_SIM_HZ, HyperFpsArmSolver, HyperFpsInputState, HyperFpsMotionProfile, ShoulderSide,
    SpringDamper3,
};
use foreplay_ir::oracle_trace::{
    OracleFrame, OracleTolerance, OracleTrace, SpecSheetHarness, diff_traces,
    verify_sheet_determinism_and_finiteness,
};

struct HyperFpsSheet6Harness;

impl SpecSheetHarness for HyperFpsSheet6Harness {
    fn sheet_id(&self) -> &'static str {
        "sheet_6_hyper_fps"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut solver = HyperFpsArmSolver::default();
        let mut trace = OracleTrace::new(self.sheet_id(), HYPER_FPS_SIM_HZ, seed);
        let look_sign = if seed.is_multiple_of(2) {
            1.0_f32
        } else {
            -1.0_f32
        };

        for tick in 0..240_u64 {
            let mut input = HyperFpsInputState::default();
            let mut events: Vec<&'static str> = Vec::new();

            if tick < 30 {
                // Phase 1: ADS convergence (exact 30 ticks = 0.25 s).
                input.aiming = true;
                input.look_delta = Vec2::new(0.05 * look_sign, -0.02);
            } else if tick < 60 {
                // Phase 2: ADS shot + recoil decay.
                input.aiming = tick < 45;
                if tick == 30 || tick == 38 {
                    solver.notify_shot(1.0);
                    events.push("shot_fired");
                }
            } else if tick < 120 {
                // Phase 3: Sprint suppresses ADS even when aiming is held.
                input.aiming = true;
                input.sprinting = true;
                input.grounded = true;
                input.velocity = Vec3::new(0.5 * look_sign, 0.0, 6.5);
            } else if tick < 180 {
                // Phase 4: Shoulder swap + landing impact + crouch + lean.
                if tick == 120 {
                    solver.toggle_shoulder();
                    events.push("shoulder_toggled");
                }
                if tick == 130 {
                    solver.notify_landing(4.5);
                    events.push("landing_impact");
                }
                input.crouching = true;
                input.lean = 0.6 * look_sign;
                input.velocity = Vec3::new(-1.2 * look_sign, 0.0, 2.2);
                input.look_delta = Vec2::new(-0.08 * look_sign, 0.03);
            } else {
                // Phase 5: Idle hipfire settle.
                if tick == 180 {
                    solver.set_shoulder(ShoulderSide::Right);
                    events.push("shoulder_reset_right");
                }
            }

            let pose = solver.step_fixed_120hz(&input);
            assert!(
                pose.is_all_finite(),
                "pose must be finite at tick {tick}: {pose:?}"
            );

            let primary_upper = (pose.primary_arm.elbow - pose.primary_arm.shoulder).length();
            let primary_lower = (pose.primary_arm.wrist - pose.primary_arm.elbow).length();
            let support_upper = (pose.support_arm.elbow - pose.support_arm.shoulder).length();
            let support_lower = (pose.support_arm.wrist - pose.support_arm.elbow).length();

            let mut frame = OracleFrame::new(tick, solver.state_digest())
                .with_scalar("weapon_offset_x", f64::from(pose.weapon_offset.x))
                .with_scalar("weapon_offset_y", f64::from(pose.weapon_offset.y))
                .with_scalar("weapon_offset_z", f64::from(pose.weapon_offset.z))
                .with_scalar("weapon_rot_pitch", f64::from(pose.weapon_rotation_deg.x))
                .with_scalar("weapon_rot_yaw", f64::from(pose.weapon_rotation_deg.y))
                .with_scalar("weapon_rot_roll", f64::from(pose.weapon_rotation_deg.z))
                .with_scalar("aim_amount", f64::from(pose.aim_amount))
                .with_scalar("shoulder_alpha", f64::from(pose.shoulder_alpha))
                .with_scalar("sprint_alpha", f64::from(solver.sprint_alpha))
                .with_scalar("crouch_alpha", f64::from(solver.crouch_alpha))
                .with_scalar("primary_upper_len", f64::from(primary_upper))
                .with_scalar("primary_lower_len", f64::from(primary_lower))
                .with_scalar("support_upper_len", f64::from(support_upper))
                .with_scalar("support_lower_len", f64::from(support_lower))
                .with_counter("tick_count", solver.tick_count as i64)
                .with_tag(match solver.shoulder_side {
                    ShoulderSide::Right => "shoulder_right",
                    ShoulderSide::Left => "shoulder_left",
                });

            if pose.aim_amount > 0.99 {
                frame = frame.with_tag("full_ads");
            }
            if solver.sprint_alpha > 0.5 {
                frame = frame.with_tag("sprinting");
            }
            if solver.crouch_alpha > 0.5 {
                frame = frame.with_tag("crouching");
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
fn sheet6_deterministic_trace_and_json_roundtrip_oracle() {
    let trace = verify_sheet_determinism_and_finiteness(&HyperFpsSheet6Harness, 42)
        .expect("Sheet 6 HyperFPS harness must be strictly finite and deterministic");
    assert_eq!(trace.frames.len(), 240);
    assert_eq!(trace.hz, 120);

    // Tick 29 is the 30th fixed 120 Hz step (0.25 s): ADS must reach 1.0.
    let f29 = &trace.frames[29];
    assert!(
        (f29.scalars["aim_amount"] - 1.0).abs() < 1e-5,
        "ADS must converge to 1.0 by tick 29 (30 ticks), got {}",
        f29.scalars["aim_amount"]
    );
    assert!(f29.tags.contains("full_ads"));

    // Tick 119: Sprint suppressed ADS back to 0.0.
    let f119 = &trace.frames[119];
    assert!(
        f119.scalars["aim_amount"] < 1e-5,
        "sprint must suppress ADS to 0.0, got {}",
        f119.scalars["aim_amount"]
    );
    assert!(f119.tags.contains("sprinting"));

    // Every single frame must satisfy strict eye-Z bounds and exact two-bone arm IK lengths.
    let profile = HyperFpsMotionProfile::default();
    let min_z = f64::from(profile.settings.min_eye_distance_m);
    let max_z = f64::from(profile.settings.max_eye_distance_m);
    let upper = f64::from(profile.upper_arm_len_m);
    let lower = f64::from(profile.forearm_len_m);

    for frame in &trace.frames {
        let z = frame.scalars["weapon_offset_z"];
        assert!(
            z >= min_z - 1e-6 && z <= max_z + 1e-6,
            "tick {}: eye Z {} outside [{}, {}]",
            frame.tick,
            z,
            min_z,
            max_z
        );
        assert!((frame.scalars["primary_upper_len"] - upper).abs() < 1e-4);
        assert!((frame.scalars["primary_lower_len"] - lower).abs() < 1e-4);
        assert!((frame.scalars["support_upper_len"] - upper).abs() < 1e-4);
        assert!((frame.scalars["support_lower_len"] - lower).abs() < 1e-4);
    }

    // Cross-seed sanity check: different seeds diverge cleanly on tick 0.
    let other = HyperFpsSheet6Harness.run_trace(43);
    let diff = diff_traces(&trace, &other, OracleTolerance::EXACT);
    assert!(!diff.passed);
    assert_eq!(diff.first_divergence.as_ref().map(|d| d.tick), Some(0));
}

#[test]
fn sheet6_eye_z_clamp_strictly_respects_max_eye_distance() {
    // Deliberately push hip and sight anchors far beyond max_eye_distance_m (0.30 m).
    let profile = HyperFpsMotionProfile {
        hip_offset: Vec3::new(0.14, -0.14, 0.55),
        sight_anchor_offset: Vec3::new(0.0, -0.04, 0.60),
        ..HyperFpsMotionProfile::default()
    };
    let max_z = profile.settings.max_eye_distance_m;
    let min_z = profile.settings.min_eye_distance_m;
    assert!((max_z - 0.30).abs() < 1e-6);

    let mut solver = HyperFpsArmSolver::new(profile);
    let input = HyperFpsInputState {
        aiming: true,
        velocity: Vec3::new(0.0, 0.0, 4.5),
        ..HyperFpsInputState::default()
    };
    for _ in 0..60 {
        let pose = solver.step_fixed_120hz(&input);
        assert!(
            pose.weapon_offset.z <= max_z + 1e-6,
            "weapon_offset.z ({}) exceeded max_eye_distance_m ({max_z})",
            pose.weapon_offset.z
        );
        assert!(
            pose.weapon_offset.z >= min_z - 1e-6,
            "weapon_offset.z ({}) fell below min_eye_distance_m ({min_z})",
            pose.weapon_offset.z
        );
    }

    // Also test lower bound clamping with extreme negative hip Z and heavy recoil kick.
    let near_profile = HyperFpsMotionProfile {
        hip_offset: Vec3::new(0.10, -0.10, -0.50),
        ..HyperFpsMotionProfile::default()
    };
    let mut near_solver = HyperFpsArmSolver::new(near_profile);
    near_solver.notify_shot(3.0);
    for _ in 0..30 {
        let pose = near_solver.step_fixed_120hz(&HyperFpsInputState::default());
        assert!(pose.weapon_offset.z >= min_z - 1e-6);
        assert!(pose.weapon_offset.z <= max_z + 1e-6);
    }
}

#[test]
fn sheet6_sway_layer_aimed_scale_target_response_and_recoil_amplitude_knobs() {
    // 1. sway_layer.target_response scales hipfire sway response.
    let mut low_resp_profile = HyperFpsMotionProfile::default();
    low_resp_profile.settings.sway_layer.target_response = 0.5;
    let mut high_resp_profile = HyperFpsMotionProfile::default();
    high_resp_profile.settings.sway_layer.target_response = 2.0;

    let mut low_resp = HyperFpsArmSolver::new(low_resp_profile);
    let mut high_resp = HyperFpsArmSolver::new(high_resp_profile);
    let look_in = HyperFpsInputState {
        look_delta: Vec2::new(0.5, -0.3),
        ..HyperFpsInputState::default()
    };
    for _ in 0..20 {
        low_resp.step_fixed_120hz(&look_in);
        high_resp.step_fixed_120hz(&look_in);
    }
    assert!(
        high_resp.sway_translation.value.length() > low_resp.sway_translation.value.length() * 2.5,
        "sway_layer.target_response must scale sway magnitude (high={:?}, low={:?})",
        high_resp.sway_translation.value,
        low_resp.sway_translation.value
    );

    // 2. sway_layer.aimed_scale scales sway when fully ADS.
    let mut tight_ads_profile = HyperFpsMotionProfile::default();
    tight_ads_profile.settings.sway_layer.aimed_scale = 0.1;
    let mut loose_ads_profile = HyperFpsMotionProfile::default();
    loose_ads_profile.settings.sway_layer.aimed_scale = 1.0;

    let mut tight_ads = HyperFpsArmSolver::new(tight_ads_profile);
    let mut loose_ads = HyperFpsArmSolver::new(loose_ads_profile);
    let ads_idle = HyperFpsInputState {
        aiming: true,
        ..HyperFpsInputState::default()
    };
    for _ in 0..35 {
        tight_ads.step_fixed_120hz(&ads_idle);
        loose_ads.step_fixed_120hz(&ads_idle);
    }
    let ads_look = HyperFpsInputState {
        aiming: true,
        look_delta: Vec2::new(0.6, -0.4),
        ..HyperFpsInputState::default()
    };
    for _ in 0..20 {
        tight_ads.step_fixed_120hz(&ads_look);
        loose_ads.step_fixed_120hz(&ads_look);
    }
    assert!(
        loose_ads.sway_translation.value.length() > tight_ads.sway_translation.value.length() * 5.0,
        "sway_layer.aimed_scale must scale ADS sway (loose={:?}, tight={:?})",
        loose_ads.sway_translation.value,
        tight_ads.sway_translation.value
    );

    // 3. recoil_layer.amplitude scales recoil kick.
    let mut zero_amp_profile = HyperFpsMotionProfile::default();
    zero_amp_profile.settings.recoil_layer.amplitude = 0.0;
    let mut double_amp_profile = HyperFpsMotionProfile::default();
    double_amp_profile.settings.recoil_layer.amplitude = 2.0;

    let mut base_recoil = HyperFpsArmSolver::default();
    let mut zero_recoil = HyperFpsArmSolver::new(zero_amp_profile);
    let mut double_recoil = HyperFpsArmSolver::new(double_amp_profile);

    base_recoil.notify_shot(1.0);
    zero_recoil.notify_shot(1.0);
    double_recoil.notify_shot(1.0);

    let idle = HyperFpsInputState::default();
    for _ in 0..8 {
        base_recoil.step_fixed_120hz(&idle);
        zero_recoil.step_fixed_120hz(&idle);
        double_recoil.step_fixed_120hz(&idle);
    }
    assert!(
        zero_recoil.recoil_translation.value.length() < 1e-6,
        "recoil_layer.amplitude=0.0 must suppress recoil kick"
    );
    assert!(
        double_recoil.recoil_translation.value.length()
            > base_recoil.recoil_translation.value.length() * 1.8,
        "recoil_layer.amplitude=2.0 must amplify recoil kick"
    );
}

#[test]
fn sheet6_simulate_exact_tick_rounding_and_counter() {
    let mut solver = HyperFpsArmSolver::default();
    let input = HyperFpsInputState {
        aiming: true,
        ..HyperFpsInputState::default()
    };

    let pose_01 = solver.simulate(0.1, &input);
    assert!(pose_01.is_all_finite());
    assert_eq!(
        solver.tick_count, 12,
        "simulate(0.1) must advance exactly 12 ticks at 120 Hz, got {}",
        solver.tick_count
    );

    let pose_025 = solver.simulate(0.25, &input);
    assert!(pose_025.is_all_finite());
    assert_eq!(
        solver.tick_count, 42,
        "simulate(0.25) must add exactly 30 ticks (total 42), got {}",
        solver.tick_count
    );
    assert!((solver.aim_amount() - 1.0).abs() < 1e-5);

    // Non-positive or non-finite dt must advance 0 ticks and return finite pose.
    for bad_dt in [0.0_f32, -0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let p = solver.simulate(bad_dt, &input);
        assert!(p.is_all_finite());
        assert_eq!(solver.tick_count, 42);
    }
}

#[test]
fn sheet6_shoulder_symmetry_and_two_bone_ik_length_preservation() {
    let mut right = HyperFpsArmSolver::default();
    let mut left = HyperFpsArmSolver::default();
    left.set_shoulder(ShoulderSide::Left);

    let input = HyperFpsInputState::default();
    let mut r_pose = right.sample_pose(&input);
    let mut l_pose = left.sample_pose(&input);
    for _ in 0..60 {
        r_pose = right.step_fixed_120hz(&input);
        l_pose = left.step_fixed_120hz(&input);
    }

    assert!((r_pose.shoulder_alpha - 1.0).abs() < 1e-5);
    assert!((l_pose.shoulder_alpha + 1.0).abs() < 1e-5);
    assert!((r_pose.weapon_offset.x + l_pose.weapon_offset.x).abs() < 1e-4);
    assert!((r_pose.camera_offset.x + l_pose.camera_offset.x).abs() < 1e-5);

    let upper = right.profile.upper_arm_len_m;
    let lower = right.profile.forearm_len_m;
    for arm in [
        r_pose.primary_arm,
        r_pose.support_arm,
        l_pose.primary_arm,
        l_pose.support_arm,
    ] {
        assert!(arm.is_all_finite());
        assert!(((arm.elbow - arm.shoulder).length() - upper).abs() < 1e-4);
        assert!(((arm.wrist - arm.elbow).length() - lower).abs() < 1e-4);
    }
}

#[test]
fn sheet6_adversarial_non_finite_poisoning_and_full_recovery() {
    // 1. Direct notify_landing NaN/Inf/negative guard: MUST inject zero impulse (never 12.0!).
    let mut landing_guard = HyperFpsArmSolver::default();
    for bad_speed in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -7.5] {
        landing_guard.notify_landing(bad_speed);
        assert_eq!(
            landing_guard.bob_translation.velocity,
            Vec3::ZERO,
            "notify_landing({bad_speed}) must inject zero impulse"
        );
    }

    // 2. Direct SpringDamper3 poisoning + self-healing on step.
    let mut spring = SpringDamper3 {
        value: Vec3::new(f32::NAN, f32::INFINITY, f32::NEG_INFINITY),
        velocity: Vec3::new(f32::INFINITY, f32::NAN, f32::MAX),
    };
    spring.step(
        Vec3::new(f32::NAN, 0.05, f32::INFINITY),
        f32::NAN,
        f32::INFINITY,
        f32::NAN,
        1.0 / 120.0,
    );
    assert!(spring.value.is_finite());
    assert!(spring.velocity.is_finite());

    // 3. Direct solve_two_bone_arm poisoning.
    let bad_ik = HyperFpsArmSolver::solve_two_bone_arm(
        Vec3::new(f32::NAN, 0.0, f32::INFINITY),
        Vec3::new(f32::NEG_INFINITY, f32::NAN, f32::MAX),
        Vec3::new(f32::NAN, f32::NAN, f32::NAN),
        f32::NAN,
        f32::INFINITY,
    );
    assert!(bad_ik.is_all_finite());

    // 4. Full solver bombardment with NaN / +INF / -INF / f32::MAX across every input channel.
    let mut solver = HyperFpsArmSolver::default();
    let poisons = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, -f32::MAX];

    for (idx, &p) in poisons.iter().enumerate() {
        let bad_input = HyperFpsInputState {
            velocity: Vec3::new(p, p, p),
            look_delta: Vec2::new(p, -p),
            grounded: true,
            aiming: idx % 2 == 0,
            sprinting: idx % 2 == 1,
            crouching: true,
            lean: p,
            presentation_weight: p,
            external_pose_weight: p,
            primary_hand_weight: p,
            support_hand_weight: p,
        };
        solver.notify_landing(p);
        solver.apply_recoil(p);
        let pose_step = solver.step_fixed_120hz(&bad_input);
        assert!(
            pose_step.is_all_finite(),
            "step_fixed_120hz produced non-finite output under poison {p}: {pose_step:?}"
        );
        let pose_sim = solver.simulate(p, &bad_input);
        assert!(
            pose_sim.is_all_finite(),
            "simulate({p}) produced non-finite output: {pose_sim:?}"
        );
        assert!(solver.stride_phase_rad.is_finite());
        assert!(solver.elapsed_time_s.is_finite());
        assert!(solver.aim_amount.is_finite());
    }

    // 5. Resume normal finite ADS input and verify clean convergence back to healthy pose.
    let healthy_ads = HyperFpsInputState {
        aiming: true,
        grounded: true,
        ..HyperFpsInputState::default()
    };
    let mut final_pose = solver.sample_pose(&healthy_ads);
    for _ in 0..180 {
        final_pose = solver.step_fixed_120hz(&healthy_ads);
        assert!(final_pose.is_all_finite());
    }
    assert!(
        (final_pose.aim_amount - 1.0).abs() < 1e-5,
        "solver must recover cleanly to full ADS, got {}",
        final_pose.aim_amount
    );
    assert!(
        (final_pose.weapon_offset.x - solver.profile.sight_anchor_offset.x).abs() < 0.01,
        "recovered weapon X ({}) must match sight anchor ({})",
        final_pose.weapon_offset.x,
        solver.profile.sight_anchor_offset.x
    );
    assert!(
        solver.recoil_translation.value.length() < 1e-4,
        "recoil spring must remain cleanly settled after poisoning"
    );
}

#[test]
fn sheet6_release_throughput_micro_bench() {
    let mut solver = HyperFpsArmSolver::default();
    let inputs = [
        HyperFpsInputState {
            velocity: Vec3::new(1.5, 0.0, 4.2),
            look_delta: Vec2::new(0.06, -0.03),
            grounded: true,
            aiming: true,
            ..HyperFpsInputState::default()
        },
        HyperFpsInputState {
            velocity: Vec3::new(-0.8, 0.0, 6.2),
            look_delta: Vec2::new(-0.04, 0.02),
            grounded: true,
            sprinting: true,
            ..HyperFpsInputState::default()
        },
    ];

    const TICKS: usize = 10_000;
    // Warmup
    for i in 0..256 {
        black_box(solver.step_fixed_120hz(black_box(&inputs[i & 1])));
    }

    let start = Instant::now();
    for i in 0..TICKS {
        if i % 200 == 0 {
            solver.notify_shot(1.0);
        }
        let pose = solver.step_fixed_120hz(black_box(&inputs[i & 1]));
        black_box(pose);
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64().max(1e-9);
    let ticks_per_sec = (TICKS as f64) / secs;
    let ns_per_tick = (secs * 1e9) / (TICKS as f64);

    println!(
        "HYPER_FPS_BENCH ticks={TICKS} elapsed_ms={:.3} ticks_per_sec={ticks_per_sec:.0} ns_per_tick={ns_per_tick:.1}",
        secs * 1e3
    );

    assert!(solver.sample_pose(&inputs[0]).is_all_finite());
    #[cfg(not(debug_assertions))]
    assert!(
        ticks_per_sec >= 100_000.0,
        "HyperFPS release throughput {ticks_per_sec:.0} ticks/s fell below 100,000 ticks/s floor"
    );
}
