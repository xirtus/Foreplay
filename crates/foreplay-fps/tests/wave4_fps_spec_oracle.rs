#![forbid(unsafe_code)]
//! Wave 4 `foreplay-fps` headless spec-sheet oracle harnesses, adversarial P0/P1
//! hardening regression tests, and `black_box` combined throughput micro-bench.

use std::f32::consts::PI;
use std::hint::black_box;
use std::time::Instant;

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_fps::fp_parkour::{
    FpParkourConfig, FpParkourController, LedgeSurface, ParkourInput, ParkourState,
    ParkourSurfaceProbe, WallSurface,
};
use foreplay_fps::wingsuit_aerial::{
    AerialInput, AerialMode, AerodynamicPolar, WindShearConfig, WingsuitAerialConfig,
    WingsuitAerialController,
};
use foreplay_fps::{
    ActivePerspective, AttachmentInventory, AttachmentPart, AttachmentSlotKind,
    AttachmentStatModifiers, BallisticObstacle, BallisticTarget, BeamFireInput, BeamWeaponConfig,
    CameraFramePose, ContinuousBeamWeapon, FirstPersonAabb, FirstPersonPrimitiveTag,
    FirstPersonRenderConfig, FirstPersonSceneCollector, HeatStatus, HitZone, LeanState,
    LocomotionInput, LocomotionMode, MeteorImpact, MeteorSpawnerConfig, OpticSpec,
    OrbitalMeteorSpawner, PerspectiveMode, PerspectiveRig, ProceduralWeaponRig, RailOccupancy,
    RailZone, SupersonicFxConfig, SupersonicFxInput, SupersonicScreenFx, SurfaceMaterial,
    TacticalLocomotion, TraversalProbe, VaultKind, WeaponBaseSpec, WeaponBuild, WeaponFeelConfig,
    WeaponRigInput, evaluate_first_person_view_projection, transform_viewmodel_vertex_anti_clip,
};
use foreplay_ir::oracle_trace::{
    OracleFrame, OracleTolerance, OracleTrace, SpecSheetHarness, diff_traces,
    verify_sheet_determinism_and_finiteness,
};

// ============================================================================
// 1. Canonical Spec-Sheet Harnesses (7 Sheets)
// ============================================================================

struct FpsLocomotionHarness;

impl SpecSheetHarness for FpsLocomotionHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_fps_locomotion"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut loco = TacticalLocomotion::default();
        let mut persp = PerspectiveRig::new(PerspectiveMode::FppToTpp);
        let mut trace = OracleTrace::new(self.sheet_id(), 60, seed);
        let dt = 1.0 / 60.0;
        let lean_dir = if seed.is_multiple_of(2) {
            LeanState::Left
        } else {
            LeanState::Right
        };
        let slope_rad = 30.0_f32.to_radians();
        let downhill_normal = Vec3::new(0.0, slope_rad.cos(), slope_rad.sin());

        for tick in 0..155_u64 {
            let mut input = LocomotionInput::flat();
            let mut events: Vec<&'static str> = Vec::new();

            if tick < 30 {
                input.move_dir = Vec3::Z;
                input.sprint_held = true;
                input.lean_request = lean_dir;
            } else if tick == 30 {
                input.crouch_pressed = true;
                input.ground_normal = downhill_normal;
                events.push("slide_enter");
            } else if tick < 55 {
                input.ground_normal = downhill_normal;
            } else if tick == 55 {
                let probe = TraversalProbe {
                    obstacle_height: 1.25,
                    obstacle_depth: 0.6,
                    target_ledge_pos: loco.position + Vec3::new(0.0, 1.25, 2.0),
                    has_top_clearance: true,
                };
                if loco.try_start_traversal(probe) == Some(VaultKind::Vault) {
                    events.push("vault_start");
                }
            } else if tick == 90 {
                input.move_dir = Vec3::X;
                input.dash_pressed = true;
                events.push("dash_start");
            } else if tick == 105 {
                loco.attach_ladder(7, 0.0, 2.0);
                let _ = persp.toggle(true);
                events.push("ladder_attach");
                events.push("persp_toggle_tpp");
            } else if tick > 105 {
                input.climb_axis = 1.0;
            }

            loco.tick(dt, input);
            persp.tick(dt, loco.is_low_stance());

            let mode_tag = match loco.mode {
                LocomotionMode::Grounded { .. } => "grounded",
                LocomotionMode::Sliding { .. } => "sliding",
                LocomotionMode::Traversing { .. } => "traversing",
                LocomotionMode::Dashing { .. } => "dashing",
                LocomotionMode::LadderClimbing { .. } => "ladder",
            };
            let persp_tag = match persp.active {
                ActivePerspective::Fpp => "fpp",
                ActivePerspective::Tpp => "tpp",
            };
            let combined_digest = loco.state_digest() ^ persp.state_digest().rotate_left(17);

            let mut frame = OracleFrame::new(tick, combined_digest)
                .with_scalar("pos_x", f64::from(loco.position.x))
                .with_scalar("pos_y", f64::from(loco.position.y))
                .with_scalar("pos_z", f64::from(loco.position.z))
                .with_scalar("speed", f64::from(loco.velocity.length()))
                .with_scalar("lean_alpha", f64::from(loco.lean_alpha))
                .with_scalar("lean_roll_deg", f64::from(loco.lean_roll_deg()))
                .with_scalar("persp_blend", f64::from(persp.blend_alpha))
                .with_scalar("eye_height_z", f64::from(persp.eye_height_z))
                .with_tag(mode_tag)
                .with_tag(persp_tag);

            for ev in events {
                frame = frame.with_event(ev);
            }
            trace.push_frame(frame);
        }
        trace
    }
}

struct FpsFirstPersonSceneHarness;

impl SpecSheetHarness for FpsFirstPersonSceneHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_fps_first_person_scene"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut cfg = FirstPersonRenderConfig::default();
        let mut collector = FirstPersonSceneCollector::new();
        collector.register_primitive(
            1,
            FirstPersonPrimitiveTag::FirstPersonViewmodel {
                interpolation_alpha: 1.0,
            },
            FirstPersonAabb::from_min_max(Vec3::new(-0.2, -0.3, -1.2), Vec3::new(0.2, 0.1, -0.2)),
        );
        collector.register_primitive(
            2,
            FirstPersonPrimitiveTag::FirstPersonWorldSpaceRepresentation,
            FirstPersonAabb::from_min_max(Vec3::new(-0.3, -0.5, -1.3), Vec3::new(0.3, 0.3, 0.1)),
        );

        let mut trace = OracleTrace::new(self.sheet_id(), 60, seed);
        let yaw_offset = ((seed % 7) as f32) * 0.12;

        for tick in 0..60_u64 {
            let t = (tick as f32) / 59.0;
            let world_fov = 75.0 + 45.0 * t;
            cfg.apply_feel_knob("fp_scene.world_fov_y_deg", world_fov)
                .expect("valid world FOV knob");

            let mut events: Vec<&'static str> = Vec::new();
            if tick == 45 && collector.unregister_primitive(2) {
                events.push("unregistered_wsr_proxy");
            }

            let yaw = yaw_offset + t * 0.8;
            let cam = CameraFramePose::new(
                Vec3::new(2.0 * t, 1.7, -3.0 * t),
                Quat::from_rotation_y(yaw),
            );
            let mats = evaluate_first_person_view_projection(&cfg, &cam);
            assert!(mats.is_finite_and_invertible());

            let alpha = if tick < 40 {
                1.0
            } else if tick < 50 {
                0.5
            } else {
                0.0
            };
            let barrel_world = cam.position + cam.rotation * Vec3::new(0.08, -0.05, -1.20);
            let wall_world = cam.position + cam.rotation * Vec3::new(0.0, 0.0, -0.30);
            let wall_ndc = mats.project_world_point_ndc(wall_world);
            let barrel_out =
                transform_viewmodel_vertex_anti_clip(&mats, barrel_world, Vec3::Y, alpha);
            if alpha >= 0.99 {
                assert!(barrel_out.ndc_position.z < wall_ndc.z);
            }

            let bounds = collector.compute_view_bounds(&mats);
            let combined_digest = cfg.state_digest() ^ collector.state_digest().rotate_left(13);

            let mut frame = OracleFrame::new(tick, combined_digest)
                .with_scalar("world_fov_y_deg", f64::from(cfg.world_fov_y_deg))
                .with_scalar("fov_correction", f64::from(mats.fov_correction_factor))
                .with_scalar("barrel_ndc_z", f64::from(barrel_out.ndc_position.z))
                .with_scalar("wall_ndc_z", f64::from(wall_ndc.z))
                .with_scalar(
                    "effective_depth",
                    f64::from(barrel_out.effective_camera_depth),
                )
                .with_scalar("max_fp_ndc_z", f64::from(mats.max_fp_ndc_z))
                .with_counter("registered_entries", collector.entries.len() as i64);

            if bounds.has_first_person_primitives {
                frame = frame.with_tag("has_fp_primitives");
            }
            if bounds.has_world_space_representation_primitives {
                frame = frame.with_tag("has_wsr_primitives");
            }
            for ev in events {
                frame = frame.with_event(ev);
            }
            trace.push_frame(frame);
        }
        trace
    }
}

struct FpsParkourHarness;

impl SpecSheetHarness for FpsParkourHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_fps_parkour"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut ctrl = FpParkourController::default();
        let mut trace = OracleTrace::new(self.sheet_id(), 120, seed);
        let dt = 1.0 / 120.0;
        let use_right_wall = !seed.is_multiple_of(2);

        for tick in 0..240_u64 {
            let mut input = ParkourInput {
                look_forward: Vec3::Z,
                move_forward: 1.0,
                sprint_held: true,
                ..ParkourInput::default()
            };
            let mut probe = ParkourSurfaceProbe::flat_ground();

            match tick {
                0..=99 => {}
                100 => {
                    input.jump_pressed = true;
                    probe.ledge = Some(LedgeSurface {
                        height_m: 1.05,
                        depth_m: 0.6,
                        lip_point: ctrl.position + Vec3::new(0.0, 1.05, 0.5),
                        has_top_clearance: true,
                    });
                }
                101..=144 => {
                    probe.ground_y = 1.05;
                }
                145 => {
                    probe.ground_y = 1.05;
                    input.jump_pressed = true;
                }
                146..=170 => {
                    probe = ParkourSurfaceProbe::open_air();
                    if use_right_wall {
                        probe.right_wall = Some(WallSurface {
                            surface_id: 202,
                            normal: Vec3::NEG_X,
                            distance_m: 0.4,
                            contact_point: ctrl.position + Vec3::new(0.4, 1.2, 0.0),
                        });
                    } else {
                        probe.left_wall = Some(WallSurface {
                            surface_id: 101,
                            normal: Vec3::X,
                            distance_m: 0.4,
                            contact_point: ctrl.position + Vec3::new(-0.4, 1.2, 0.0),
                        });
                    }
                    if tick == 170 {
                        input.jump_pressed = true;
                    }
                }
                171..=190 => {
                    probe = ParkourSurfaceProbe::open_air();
                    input.crouch_held = tick < 185;
                    if tick == 188 {
                        input.crouch_pressed = true;
                    }
                }
                _ => {
                    probe = ParkourSurfaceProbe::flat_ground();
                }
            }

            let out = ctrl.tick(dt, input, probe);
            let state_tag = match out.state {
                ParkourState::Grounded => "grounded",
                ParkourState::SprintBuild => "sprint_build",
                ParkourState::WallRunLeft => "wallrun_left",
                ParkourState::WallRunRight => "wallrun_right",
                ParkourState::WallClimb => "wallclimb",
                ParkourState::LedgeVault => "ledge_vault",
                ParkourState::SlideUnder => "slide_under",
                ParkourState::CoilJump => "coil_jump",
                ParkourState::RollLanding => "roll_landing",
                ParkourState::Airborne => "airborne",
            };

            let mut frame = OracleFrame::new(tick, ctrl.state_digest())
                .with_scalar("pos_x", f64::from(out.position.x))
                .with_scalar("pos_y", f64::from(out.position.y))
                .with_scalar("pos_z", f64::from(out.position.z))
                .with_scalar("horiz_speed", f64::from(out.horizontal_speed_mps))
                .with_scalar("flow_ratio", f64::from(out.flow_ratio))
                .with_scalar("camera_roll_deg", f64::from(out.camera.roll_deg))
                .with_scalar("fov_kick_deg", f64::from(out.camera.fov_kick_deg))
                .with_scalar("landing_bob_m", f64::from(out.camera.landing_bob_m))
                .with_scalar("capsule_height_m", f64::from(out.capsule_height_m))
                .with_counter("flow_chain_count", i64::from(ctrl.flow_chain_count))
                .with_counter("audio_event_count", out.audio.events.len() as i64)
                .with_tag(state_tag);

            if out.foot_clearance_boost_m > 0.0 {
                frame = frame.with_tag("coil_clearance_active");
            }
            trace.push_frame(frame);
        }
        trace
    }
}

struct FpsWingsuitAerialHarness;

impl SpecSheetHarness for FpsWingsuitAerialHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_fps_wingsuit_aerial"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let cfg = WingsuitAerialConfig::default();
        let init_yaw = ((seed % 5) as f32) * 0.15;
        let mut ctrl = WingsuitAerialController::airborne(
            cfg,
            AerialMode::Freefall,
            Vec3::new(10.0, 650.0, -25.0),
            Vec3::new(2.0, -18.0, 14.0),
            init_yaw,
            -15.0_f32.to_radians(),
        );
        let mut trace = OracleTrace::new(self.sheet_id(), 120, seed);
        let dt = 1.0 / 120.0;

        for tick in 0..300_u64 {
            let mut input = AerialInput::default();
            match tick {
                0..=19 => {}
                20 => input.deploy_wingsuit = true,
                21..=120 => input.pitch_input = -0.85,
                121..=179 => {
                    input.pitch_input = 0.5;
                    input.roll_input = 0.7;
                }
                180 => {
                    input.grapple_fire_anchor = Some(ctrl.position + Vec3::new(15.0, -5.0, 55.0));
                }
                181..=229 => input.pitch_input = 0.2,
                230 => input.deploy_parachute = true,
                231..=274 => {
                    input.roll_input = -0.35;
                    input.weapon_aim_held = true;
                    input.weapon_fire_pressed = tick == 270;
                }
                _ => {
                    input.flare_held = true;
                }
            }

            let out = ctrl.tick(dt, input);
            let mode_tag = match out.mode {
                AerialMode::Grounded => "grounded",
                AerialMode::Freefall => "freefall",
                AerialMode::Wingsuit => "wingsuit",
                AerialMode::Parachute => "parachute",
                AerialMode::GrappleBoost => "grapple_boost",
            };

            let mut frame = OracleFrame::new(tick, ctrl.state_digest())
                .with_scalar("pos_x", f64::from(ctrl.position.x))
                .with_scalar("pos_y", f64::from(ctrl.position.y))
                .with_scalar("pos_z", f64::from(ctrl.position.z))
                .with_scalar("airspeed_mps", f64::from(out.airspeed_mps))
                .with_scalar("aoa_rad", f64::from(out.aoa_rad))
                .with_scalar("glide_ratio", f64::from(out.glide_ratio))
                .with_scalar("sink_rate_mps", f64::from(out.sink_rate_mps))
                .with_scalar("fov_deg", f64::from(out.cue.fov_deg))
                .with_scalar("camera_roll_deg", f64::from(out.cue.camera_roll_deg))
                .with_scalar("buffeting", f64::from(out.cue.buffeting_intensity))
                .with_scalar("wind_rush_gain", f64::from(out.cue.wind_rush_gain))
                .with_counter("tick_count", ctrl.tick_count as i64)
                .with_tag(mode_tag);

            if out.can_aim_weapon {
                frame = frame.with_tag("can_aim_weapon");
            }
            if out.weapon_fired {
                frame = frame.with_event("weapon_fired");
            }
            trace.push_frame(frame);
        }
        trace
    }
}

struct FpsWeaponRigHarness;

impl SpecSheetHarness for FpsWeaponRigHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_fps_weapon_rig"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut rig = ProceduralWeaponRig::new(WeaponFeelConfig {
            optic: OpticSpec {
                magnification: 4.0,
                hip_fov_deg: 90.0,
                base_ads_fov_deg: 72.0,
                uses_scope_overlay: true,
                min_sensitivity_scale: 0.15,
            },
            ..WeaponFeelConfig::default()
        });
        let mut trace = OracleTrace::new(self.sheet_id(), 60, seed);
        let dt = 1.0 / 60.0;
        let look_sign = if seed.is_multiple_of(2) {
            1.0_f32
        } else {
            -1.0_f32
        };

        for tick in 0..180_u64 {
            let mut events: Vec<&'static str> = Vec::new();
            let input = if tick < 20 {
                WeaponRigInput {
                    look_delta: Vec2::new(1.2 * look_sign, -0.6),
                    local_move_vel: Vec2::new(3.5 * look_sign, 0.0),
                    ads_held: false,
                    hold_breath: false,
                }
            } else {
                WeaponRigInput {
                    look_delta: Vec2::ZERO,
                    local_move_vel: Vec2::ZERO,
                    ads_held: true,
                    hold_breath: tick >= 40,
                }
            };

            if matches!(tick, 5 | 10 | 15) {
                rig.fire_shot(0.0);
                events.push("shot_fired");
            }
            if tick == 140 {
                rig.apply_feel_knob("weapon.optic_magnification", 6.0)
                    .expect("valid optic knob");
                events.push("optic_magnification_6x");
            }

            rig.tick(dt, input);

            let heat_tag = match rig.heat_status {
                HeatStatus::Cool => "heat_cool",
                HeatStatus::Warm => "heat_warm",
                HeatStatus::Overheated => "heat_overheated",
            };
            let mut frame = OracleFrame::new(tick, rig.state_digest())
                .with_scalar("sway_x", f64::from(rig.sway_offset.x))
                .with_scalar("sway_y", f64::from(rig.sway_offset.y))
                .with_scalar("recoil_yaw", f64::from(rig.recoil_angles_deg.x))
                .with_scalar("recoil_pitch", f64::from(rig.recoil_angles_deg.y))
                .with_scalar("kickback_z", f64::from(rig.kickback_z))
                .with_scalar("ads_alpha", f64::from(rig.ads_alpha))
                .with_scalar("fov_deg", f64::from(rig.current_fov_deg()))
                .with_scalar("magnification", f64::from(rig.current_magnification()))
                .with_scalar("sens_mult", f64::from(rig.current_sensitivity_multiplier()))
                .with_scalar("heat", f64::from(rig.heat))
                .with_counter("shot_sequence", i64::from(rig.shot_sequence))
                .with_tag(heat_tag);

            if rig.is_scope_overlay_active() {
                frame = frame.with_tag("scope_overlay");
            }
            for ev in events {
                frame = frame.with_event(ev);
            }
            trace.push_frame(frame);
        }
        trace
    }
}

struct FpsHeroicCombatHarness;

impl SpecSheetHarness for FpsHeroicCombatHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_fps_heroic_combat"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut beam = ContinuousBeamWeapon::new(
            1,
            BeamWeaponConfig {
                base_dps: 120.0,
                max_range: 100.0,
                heat_per_second: 0.9,
                active_vent_cool_per_second: 1.5,
                ..BeamWeaponConfig::default()
            },
        );
        let mirror = BallisticObstacle {
            center: Vec3::new(0.0, 0.0, 10.0),
            normal: Vec3::new(1.0, 0.0, -1.0).normalize(),
            face_radius: 4.0,
            thickness: 0.1,
            material: SurfaceMaterial::Metal,
        };
        let mut targets = vec![BallisticTarget {
            entity_id: 77,
            center: Vec3::new(10.0, 0.0, 10.0),
            radius: 0.5,
            hit_zone: HitZone::Torso,
            surface: SurfaceMaterial::Flesh,
            health: 500.0,
        }];
        let mut spawner = OrbitalMeteorSpawner::new(
            seed.wrapping_add(0x4D45_5445_4F52),
            MeteorSpawnerConfig {
                spawn_interval_sec: 0.6,
                meteor_speed: 140.0,
                warning_telegraph_lead_time: 0.8,
                ..MeteorSpawnerConfig::default()
            },
        );
        let mut fx = SupersonicScreenFx::default();
        let mut trace = OracleTrace::new(self.sheet_id(), 60, seed);
        let dt = 1.0 / 60.0;

        for tick in 0..120_u64 {
            let firing = tick < 75;
            let active_vent = tick >= 75;
            let beam_in = BeamFireInput::from_eye_rig(Vec3::ZERO, Vec3::X, Vec3::Z, 0.08, firing)
                .with_active_vent(active_vent);
            let beam_rep = beam.step(
                tick,
                dt,
                beam_in,
                std::slice::from_ref(&mirror),
                &mut targets,
            );

            let meteor_events = spawner.step(dt);

            let mach = if tick < 70 {
                0.2 + 1.4 * ((tick as f32) / 69.0)
            } else {
                1.6 - 1.5 * (((tick - 70) as f32) / 49.0)
            };
            let fx_out = fx.step(
                dt,
                SupersonicFxInput {
                    mach_ratio: mach,
                    boost_acceleration: if tick < 70 { 70.0 } else { 0.0 },
                    is_boosting: tick < 70,
                    sonic_boom_triggered: false,
                },
            );

            let combined_digest = beam.state_digest()
                ^ spawner.state_digest().rotate_left(19)
                ^ fx.state_digest().rotate_left(37);

            let mut frame = OracleFrame::new(tick, combined_digest)
                .with_scalar("beam_heat", f64::from(beam_rep.heat))
                .with_scalar("beam_damage", f64::from(beam_rep.total_damage_dealt))
                .with_scalar("target_hp", f64::from(targets[0].health))
                .with_scalar("radial_blur", f64::from(fx_out.radial_blur_intensity))
                .with_scalar("fov_kick_deg", f64::from(fx_out.fov_kick_deg))
                .with_scalar("chromatic_shockwave", f64::from(fx_out.chromatic_shockwave))
                .with_counter("beam_impacts", beam_rep.impacts.len() as i64)
                .with_counter("active_meteors", spawner.active_meteors.len() as i64)
                .with_counter("meteor_events", meteor_events.len() as i64);

            if beam_rep.is_firing {
                frame = frame.with_tag("beam_firing");
            }
            if beam_rep.overheat_locked {
                frame = frame.with_tag("beam_overheat_locked");
            }
            if fx_out.is_supersonic {
                frame = frame.with_tag("supersonic");
            }
            trace.push_frame(frame);
        }
        trace
    }
}

struct FpsAttachmentsHarness;

impl SpecSheetHarness for FpsAttachmentsHarness {
    fn sheet_id(&self) -> &'static str {
        "sheet_fps_attachments"
    }

    fn run_trace(&self, seed: u64) -> OracleTrace {
        let mut build = WeaponBuild::default();
        let mut inv = AttachmentInventory::new();
        let mut trace = OracleTrace::new(self.sheet_id(), 60, seed);

        let handguard =
            AttachmentPart::new("hg_mlok", "M-LOK Handguard", AttachmentSlotKind::Handguard)
                .with_provided_tags(["rail.mlok"])
                .with_stats(AttachmentStatModifiers {
                    ads_speed_mult: 1.05,
                    mass_kg_delta: 0.25,
                    ..AttachmentStatModifiers::default()
                });
        let grip = AttachmentPart::new(
            "grip_vert",
            "Vertical Grip",
            AttachmentSlotKind::Underbarrel,
        )
        .with_required_tags(["rail.mlok"])
        .with_rail_occupancy(RailOccupancy::span(RailZone::BottomHandguardRail, 20, 90))
        .with_stats(AttachmentStatModifiers {
            recoil_pitch_mult: 0.85,
            sway_damping_mult: 1.2,
            ..AttachmentStatModifiers::default()
        });
        let barrel =
            AttachmentPart::new("barrel_match", "Match Barrel", AttachmentSlotKind::Barrel)
                .with_provided_tags(["threaded_muzzle"])
                .with_stats(AttachmentStatModifiers {
                    muzzle_velocity_mult: 1.12,
                    damage_mult: if seed.is_multiple_of(2) { 1.05 } else { 1.10 },
                    ..AttachmentStatModifiers::default()
                });
        let suppressor = AttachmentPart::new(
            "muzzle_ti_can",
            "Titanium Suppressor",
            AttachmentSlotKind::Muzzle,
        )
        .with_required_tags(["threaded_muzzle"])
        .with_stats(AttachmentStatModifiers {
            grants_suppression: true,
            noise_db_delta: -34.0,
            recoil_pitch_mult: 0.82,
            ..AttachmentStatModifiers::default()
        });
        let drum = AttachmentPart::new("mag_drum", "60-Round Drum", AttachmentSlotKind::Magazine)
            .with_stats(AttachmentStatModifiers {
                magazine_capacity_override: Some(60),
                reload_time_mult: 1.35,
                mass_kg_delta: 0.65,
                ..AttachmentStatModifiers::default()
            });

        inv.insert(handguard);
        inv.insert(grip);
        inv.insert(barrel);
        inv.insert(suppressor);
        inv.insert(drum);

        for tick in 0..8_u64 {
            let event = match tick {
                0 => {
                    build.equip_from_inventory("hg_mlok", &mut inv).unwrap();
                    "equip_handguard"
                }
                1 => {
                    build.equip_from_inventory("grip_vert", &mut inv).unwrap();
                    "equip_grip"
                }
                2 => {
                    build
                        .equip_from_inventory("barrel_match", &mut inv)
                        .unwrap();
                    "equip_barrel"
                }
                3 => {
                    build
                        .equip_from_inventory("muzzle_ti_can", &mut inv)
                        .unwrap();
                    "equip_suppressor"
                }
                4 => {
                    build.equip_from_inventory("mag_drum", &mut inv).unwrap();
                    "equip_drum"
                }
                5 => {
                    let detached = build.unequip_to_inventory(AttachmentSlotKind::Barrel, &mut inv);
                    assert_eq!(detached.len(), 2);
                    "unequip_barrel_cascade_suppressor"
                }
                6 => {
                    let detached =
                        build.unequip_to_inventory(AttachmentSlotKind::Handguard, &mut inv);
                    assert_eq!(detached.len(), 2);
                    "unequip_handguard_cascade_grip"
                }
                _ => {
                    build.equip_from_inventory("hg_mlok", &mut inv).unwrap();
                    "reequip_handguard"
                }
            };

            let stats = build.compile_stats();
            let mut frame = OracleFrame::new(tick, build.state_digest())
                .with_scalar("recoil_pitch_kick", f64::from(stats.recoil_pitch_kick_deg))
                .with_scalar("muzzle_velocity", f64::from(stats.muzzle_velocity_mps))
                .with_scalar("base_damage", f64::from(stats.base_damage))
                .with_scalar("fire_rate_rpm", f64::from(stats.fire_rate_rpm))
                .with_scalar("reload_time_s", f64::from(stats.reload_time_s))
                .with_scalar("noise_db", f64::from(stats.noise_db))
                .with_scalar("total_mass_kg", f64::from(stats.total_mass_kg))
                .with_counter("equipped_count", build.equipped_slots().len() as i64)
                .with_counter("inventory_items", i64::from(inv.total_items()))
                .with_counter("magazine_capacity", i64::from(stats.magazine_capacity))
                .with_event(event);

            if stats.is_suppressed {
                frame = frame.with_tag("suppressed");
            }
            trace.push_frame(frame);
        }
        trace
    }
}

// ============================================================================
// 2. Canonical Spec-Sheet Determinism & Round-Trip Tests
// ============================================================================

#[test]
fn wave4_all_seven_fps_spec_sheets_deterministic_finite_and_json_roundtrip() {
    let t_loco = verify_sheet_determinism_and_finiteness(&FpsLocomotionHarness, 42)
        .expect("sheet_fps_locomotion must pass determinism & finiteness");
    assert_eq!(t_loco.frames.len(), 155);
    assert!(t_loco.frames.last().unwrap().tags.contains("grounded"));
    assert!(t_loco.frames.last().unwrap().tags.contains("tpp"));

    let t_scene = verify_sheet_determinism_and_finiteness(&FpsFirstPersonSceneHarness, 42)
        .expect("sheet_fps_first_person_scene must pass determinism & finiteness");
    assert_eq!(t_scene.frames.len(), 60);

    let t_parkour = verify_sheet_determinism_and_finiteness(&FpsParkourHarness, 42)
        .expect("sheet_fps_parkour must pass determinism & finiteness");
    assert_eq!(t_parkour.frames.len(), 240);
    assert!(
        t_parkour
            .frames
            .iter()
            .any(|f| f.tags.contains("ledge_vault"))
    );
    assert!(
        t_parkour
            .frames
            .iter()
            .any(|f| f.tags.contains("wallrun_left"))
    );

    let t_wing = verify_sheet_determinism_and_finiteness(&FpsWingsuitAerialHarness, 42)
        .expect("sheet_fps_wingsuit_aerial must pass determinism & finiteness");
    assert_eq!(t_wing.frames.len(), 300);
    assert!(t_wing.frames.iter().any(|f| f.tags.contains("wingsuit")));
    assert!(
        t_wing
            .frames
            .iter()
            .any(|f| f.tags.contains("grapple_boost"))
    );
    assert!(t_wing.frames.iter().any(|f| f.tags.contains("parachute")));

    let t_weapon = verify_sheet_determinism_and_finiteness(&FpsWeaponRigHarness, 42)
        .expect("sheet_fps_weapon_rig must pass determinism & finiteness");
    assert_eq!(t_weapon.frames.len(), 180);
    assert!(t_weapon.frames[139].tags.contains("scope_overlay"));

    let t_heroic = verify_sheet_determinism_and_finiteness(&FpsHeroicCombatHarness, 42)
        .expect("sheet_fps_heroic_combat must pass determinism & finiteness");
    assert_eq!(t_heroic.frames.len(), 120);
    assert!(
        t_heroic
            .frames
            .iter()
            .any(|f| f.tags.contains("beam_overheat_locked"))
    );
    assert!(
        t_heroic
            .frames
            .iter()
            .any(|f| f.tags.contains("supersonic"))
    );

    let t_attach = verify_sheet_determinism_and_finiteness(&FpsAttachmentsHarness, 42)
        .expect("sheet_fps_attachments must pass determinism & finiteness");
    assert_eq!(t_attach.frames.len(), 8);
    assert!(t_attach.frames[3].tags.contains("suppressed"));
    assert!(!t_attach.frames[5].tags.contains("suppressed"));

    // Cross-seed sensitivity sanity check: distinct seeds diverge cleanly.
    let diff = diff_traces(
        &t_wing,
        &FpsWingsuitAerialHarness.run_trace(43),
        OracleTolerance::EXACT,
    );
    assert!(!diff.passed);
}

// ============================================================================
// 3. Adversarial P0/P1 Crack Regression Tests (W4-FPS-G1..G7)
// ============================================================================

#[test]
fn adversarial_g1_wingsuit_wrap_angle_inf_1e9_clamps_divzero_and_f32_max() {
    // 1. O(1) wrap_angle_rad on huge angles & non-finite inputs (previously hung forever!).
    for &bad_yaw in &[
        1.0e9_f32,
        -1.0e9_f32,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        let ctrl = WingsuitAerialController::airborne(
            WingsuitAerialConfig::default(),
            AerialMode::Wingsuit,
            Vec3::new(0.0, 500.0, 0.0),
            Vec3::new(0.0, -5.0, 30.0),
            bad_yaw,
            0.0,
        );
        assert!(ctrl.yaw_rad.is_finite());
        assert!(
            (-PI - 1e-5..=PI + 1e-5).contains(&ctrl.yaw_rad),
            "yaw_rad {} out of [-PI, PI] for input {bad_yaw}",
            ctrl.yaw_rad
        );
    }

    // 2. Inverted polar & pitch clamps + max_wingsuit_speed_mps == 8.0 div-by-zero guard.
    let evil_cfg = WingsuitAerialConfig {
        polar: AerodynamicPolar {
            zero_lift_aoa_rad: 0.5,
            stall_angle_rad: -0.2,
            ..AerodynamicPolar::default()
        },
        wind: WindShearConfig::default(),
        max_wingsuit_speed_mps: 8.0,
        max_pitch_down_rad: 1.0,
        max_pitch_up_rad: -1.0,
        ..WingsuitAerialConfig::default()
    };
    assert!(evil_cfg.polar.optimal_aoa_rad().is_finite());

    let mut ctrl = WingsuitAerialController::airborne(
        evil_cfg,
        AerialMode::Wingsuit,
        Vec3::new(0.0, 300.0, 0.0),
        Vec3::new(0.0, -4.0, 8.0),
        0.0,
        0.0,
    );
    for &poison in &[
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        let out = ctrl.tick(
            poison,
            AerialInput {
                pitch_input: poison,
                roll_input: poison,
                yaw_input: poison,
                ground_height_m: poison,
                grapple_fire_anchor: Some(Vec3::splat(poison)),
                ..AerialInput::default()
            },
        );
        assert!(out.airspeed_mps.is_finite());
        assert!(out.aoa_rad.is_finite());
        assert!(out.sink_rate_mps.is_finite());
        assert!(out.cue.fov_deg.is_finite());
        assert!(out.cue.wind_rush_gain.is_finite());
        assert!(ctrl.position.is_finite());
        assert!(ctrl.velocity.is_finite());
    }

    // 3. Canonical -0.0 vs +0.0 digest equality.
    let mut a = WingsuitAerialController::default();
    let mut b = WingsuitAerialController::default();
    a.position.x = -0.0;
    b.position.x = 0.0;
    assert_eq!(a.state_digest(), b.state_digest());
}

#[test]
fn adversarial_g2_locomotion_attach_ladder_negative_nan_probe_and_poison_inputs() {
    let mut loco = TacticalLocomotion::default();

    // attach_ladder with negative / NaN max_height must never panic.
    loco.attach_ladder(1, 0.5, -1.0);
    match loco.mode {
        LocomotionMode::LadderClimbing {
            height, max_height, ..
        } => {
            assert!(height.is_finite() && (0.0..=max_height).contains(&height));
            assert!((max_height - 0.5).abs() < 1e-6);
        }
        other => panic!("expected LadderClimbing, got {other:?}"),
    }
    loco.attach_ladder(2, f32::NAN, f32::NAN);

    // TraversalProbe::classify must reject NaN height, depth, or target ledge pos.
    let nan_height = TraversalProbe {
        obstacle_height: f32::NAN,
        obstacle_depth: 0.5,
        target_ledge_pos: Vec3::ZERO,
        has_top_clearance: true,
    };
    assert_eq!(nan_height.classify(), None);
    let nan_depth = TraversalProbe {
        obstacle_height: 1.0,
        obstacle_depth: f32::NAN,
        target_ledge_pos: Vec3::ZERO,
        has_top_clearance: true,
    };
    assert_eq!(nan_depth.classify(), None);

    // Non-finite dt, ground_normal = Inf, climb_axis = NaN, apply_feel_knob(NaN).
    loco.apply_feel_knob("locomotion.lean_max_roll_deg", f64::NAN)
        .unwrap();
    loco.apply_feel_knob("locomotion.dash_speed", f64::INFINITY)
        .unwrap();
    assert!(loco.config.lean_max_roll_deg.is_finite());
    assert!(loco.config.dash_speed.is_finite());

    for &bad in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        loco.tick(
            bad,
            LocomotionInput {
                move_dir: Vec3::splat(bad),
                climb_axis: bad,
                ground_normal: Vec3::splat(bad),
                lean_clearance_left: bad,
                lean_clearance_right: bad,
                lean_request: LeanState::Left,
                ..LocomotionInput::flat()
            },
        );
        loco.tick(
            1.0 / 60.0,
            LocomotionInput {
                move_dir: Vec3::splat(bad),
                climb_axis: bad,
                ground_normal: Vec3::splat(bad),
                lean_clearance_left: bad,
                lean_clearance_right: bad,
                lean_request: LeanState::Right,
                ..LocomotionInput::flat()
            },
        );
        assert!(loco.position.is_finite());
        assert!(loco.velocity.is_finite());
        assert!(loco.lean_alpha.is_finite());
    }
    let _ = loco.state_digest();
}

#[test]
fn adversarial_g3_weapon_spring_stability_stiff_dt01_yaw_bound_and_inverted_optic() {
    // 1. Stiff spring regime: stiffness = 400, damping = 2, dt = 0.1 MUST remain rock-solid!
    let mut rig = ProceduralWeaponRig::new(WeaponFeelConfig {
        sway_stiffness: 400.0,
        sway_damping: 2.0,
        recoil_recovery_stiffness: 400.0,
        recoil_recovery_damping: 2.0,
        ..WeaponFeelConfig::default()
    });
    rig.tick(
        0.1,
        WeaponRigInput {
            look_delta: Vec2::new(2.0, -1.5),
            local_move_vel: Vec2::new(5.0, 0.0),
            ads_held: false,
            hold_breath: false,
        },
    );
    rig.fire_shot(1.0);
    for _ in 0..100 {
        rig.tick(0.1, WeaponRigInput::default());
        assert!(rig.sway_offset.is_finite());
        assert!(rig.sway_velocity.is_finite());
        assert!(rig.recoil_angles_deg.is_finite());
        assert!(rig.recoil_velocity_deg.is_finite());
        assert!(rig.kickback_z.is_finite());
        assert!(rig.sway_offset.length() <= rig.config.sway_max_offset + 1e-4);
        assert!(rig.recoil_angles_deg.y.abs() <= rig.config.recoil_pitch_limit_deg + 1e-4);
        assert!(rig.recoil_angles_deg.x.abs() <= rig.config.recoil_pitch_limit_deg + 1e-4);
    }
    assert!(rig.sway_offset.length() < 1e-2);
    assert!(rig.recoil_angles_deg.length() < 1e-2);

    // 2. Repeated biased fire_shot bounds recoil_angles_deg.x cleanly.
    for _ in 0..60 {
        rig.fire_shot(1.0);
    }
    assert!(rig.recoil_angles_deg.x.abs() <= rig.config.recoil_pitch_limit_deg + 1e-5);

    // 3. Inverted / NaN optic & recoil bounds + NaN dt + NaN feel knob never panic.
    let bad_optic = OpticSpec {
        magnification: f32::NAN,
        hip_fov_deg: 5.0,
        base_ads_fov_deg: f32::INFINITY,
        uses_scope_overlay: true,
        min_sensitivity_scale: 2.0,
    };
    assert!(bad_optic.ads_fov_deg().is_finite());
    assert!(bad_optic.interpolated_fov_deg(f32::NAN).is_finite());
    assert!(bad_optic.sensitivity_multiplier(f32::NAN).is_finite());

    rig.config.recoil_pitch_limit_deg = -5.0;
    rig.tick(f32::NAN, WeaponRigInput::default());
    rig.tick(1.0 / 60.0, WeaponRigInput::default());
    rig.apply_feel_knob("weapon.sway_stiffness", f64::NAN)
        .unwrap();
    assert!(rig.config.sway_stiffness.is_finite());
    assert!(rig.recoil_angles_deg.is_finite());
    let _ = rig.state_digest();
}

#[test]
fn adversarial_g4_parkour_nan_dt_inverted_config_divzero_inf_normal_and_bob_spring() {
    let evil_cfg = FpParkourConfig {
        base_run_speed_mps: 12.0,
        max_flow_speed_mps: 0.0,
        wallrun_min_speed_mps: 15.0,
        ..FpParkourConfig::default()
    };
    let mut ctrl = FpParkourController::new(evil_cfg);

    // NaN / Inf dt and poisoned inputs/probe must never produce NaN or panic.
    for &bad in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let out = ctrl.tick(
            bad,
            ParkourInput {
                look_forward: Vec3::splat(bad),
                move_forward: bad,
                move_right: bad,
                sprint_held: true,
                jump_pressed: true,
                crouch_pressed: true,
                ..ParkourInput::default()
            },
            ParkourSurfaceProbe {
                grounded: true,
                ground_y: bad,
                ground_normal: Vec3::splat(bad),
                left_wall: Some(WallSurface {
                    surface_id: 1,
                    normal: Vec3::splat(bad),
                    distance_m: 0.3,
                    contact_point: Vec3::splat(bad),
                }),
                right_wall: None,
                front_wall: None,
                ledge: Some(LedgeSurface {
                    height_m: 1.0,
                    depth_m: 0.5,
                    lip_point: Vec3::splat(bad),
                    has_top_clearance: true,
                }),
                low_clearance_height_m: Some(bad),
            },
        );
        assert!(out.position.is_finite());
        assert!(out.velocity.is_finite());
        assert!(out.flow_ratio.is_finite());
        assert!(out.camera.landing_bob_m.is_finite());
        assert!(out.audio.wind_rush_gain.is_finite());
        assert!(out.audio.slide_scrape_gain.is_finite());
    }

    // Landing bob spring stability at dt = 0.1 after hard impact.
    let mut bob_ctrl = FpParkourController::default();
    bob_ctrl.position = Vec3::new(0.0, 0.02, 0.0);
    bob_ctrl.velocity = Vec3::new(0.0, -14.0, 8.0);
    bob_ctrl.state = ParkourState::Airborne;
    for _ in 0..40 {
        let out = bob_ctrl.tick(
            0.1,
            ParkourInput::default(),
            ParkourSurfaceProbe::flat_ground(),
        );
        assert!(out.camera.landing_bob_m.is_finite());
        assert!((-0.45..=0.2).contains(&out.camera.landing_bob_m));
    }
    assert!(
        bob_ctrl
            .tick(
                0.1,
                ParkourInput::default(),
                ParkourSurfaceProbe::flat_ground()
            )
            .camera
            .landing_bob_m
            .abs()
            < 1e-2
    );
}

#[test]
fn adversarial_g5_first_person_scene_zero_nan_quat_and_poisoned_config() {
    let bad_cam = CameraFramePose::new(
        Vec3::new(f32::NAN, f32::INFINITY, f32::NEG_INFINITY),
        Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
    );
    let nan_cam = CameraFramePose::from_forward_up(Vec3::NAN, Vec3::ZERO, Vec3::INFINITY);

    let mut bad_cfg = FirstPersonRenderConfig {
        world_fov_y_deg: f32::NAN,
        first_person_fov_y_deg: f32::INFINITY,
        aspect_ratio: 0.0,
        near_plane: 100.0,
        far_plane: 10.0,
        fp_depth_range: -5.0,
        viewmodel_far: f32::NAN,
        first_person_scale: f32::NEG_INFINITY,
        shadow_normal_bias: f32::NAN,
        enable_first_person_fov: true,
        enable_depth_compression: true,
    };
    bad_cfg
        .apply_feel_knob("fp_scene.world_fov_y_deg", f32::NAN)
        .unwrap();
    assert!(bad_cfg.world_fov_y_deg.is_finite());

    for cam in [bad_cam, nan_cam] {
        let mats = evaluate_first_person_view_projection(&bad_cfg, &cam);
        assert!(
            mats.is_finite_and_invertible(),
            "all 8 FP matrices must stay finite and invertible under poisoned inputs"
        );
        let v = transform_viewmodel_vertex_anti_clip(&mats, Vec3::NAN, Vec3::ZERO, f32::NAN);
        assert!(v.clip_position.is_finite());
        assert!(v.ndc_position.is_finite());
        assert!(v.anti_clip_view_position.is_finite());
        assert!(v.anti_clip_world_position.is_finite());
        assert!(v.effective_camera_depth.is_finite());
    }
}

#[test]
fn adversarial_g6_heroic_combat_nan_meteor_inf_dt_and_supersonic_inf() {
    // 1. ContinuousBeamWeapon: distance = NaN, dt = +Inf, apply_feel_knob(NaN).
    let mut beam = ContinuousBeamWeapon::default();
    assert_eq!(beam.range_falloff_scale(f32::NAN), 0.0);
    assert_eq!(beam.effective_dps_at_distance(f32::NAN), 0.0);
    beam.apply_feel_knob("heroic.beam.base_dps", f64::NAN)
        .unwrap();
    assert!(beam.config.base_dps.is_finite());

    let rep = beam.step(
        1,
        f32::INFINITY,
        BeamFireInput::from_eye_rig(Vec3::ZERO, Vec3::X, Vec3::Z, 0.08, true),
        &[],
        &mut [],
    );
    assert!(rep.heat.is_finite());
    assert!(rep.total_damage_dealt.is_finite());

    // 2. MeteorImpact::evaluate_aoe(NaN) MUST NOT hit or kill!
    let impact = MeteorImpact {
        meteor_id: 1,
        impact_position: Vec3::ZERO,
        blast_radius: 20.0,
        max_damage: 120.0,
        max_impulse: 2000.0,
        vertical_impulse_bias: 0.5,
        falloff_exponent: 1.5,
    };
    assert!(impact.evaluate_aoe(Vec3::NAN).is_none());
    assert!(impact.evaluate_aoe(Vec3::INFINITY).is_none());

    let mut targets = vec![BallisticTarget {
        entity_id: 9,
        center: Vec3::new(f32::NAN, 0.0, 0.0),
        radius: 0.5,
        hit_zone: HitZone::Torso,
        surface: SurfaceMaterial::Flesh,
        health: 100.0,
    }];
    let hits = impact.apply_to_targets(1, &mut targets);
    assert!(hits.is_empty());
    assert!((targets[0].health - 100.0).abs() < 1e-6);

    // OrbitalMeteorSpawner: dt = +Inf must not corrupt trajectories.
    let mut spawner = OrbitalMeteorSpawner::default();
    assert!(spawner.spawn_meteor().is_some());
    let evs = spawner.step(f32::INFINITY);
    assert!(evs.is_empty());
    assert!(spawner.active_meteors[0].position.is_finite());
    assert!(spawner.active_meteors[0].time_to_impact.is_finite());

    // 3. SupersonicScreenFx: shockwave_decay_rate = 0.0 with dt = +Inf (previously -0.0 * Inf = NaN!).
    let mut fx = SupersonicScreenFx::new(SupersonicFxConfig {
        shockwave_decay_rate: 0.0,
        ..SupersonicFxConfig::default()
    });
    let out = fx.step(
        f32::INFINITY,
        SupersonicFxInput {
            mach_ratio: f32::INFINITY,
            boost_acceleration: f32::INFINITY,
            is_boosting: true,
            sonic_boom_triggered: true,
        },
    );
    assert!(out.radial_blur_intensity.is_finite());
    assert!(out.fov_kick_norm.is_finite());
    assert!(out.fov_kick_deg.is_finite());
    assert!(out.chromatic_shockwave.is_finite());
    assert!(fx.shockwave_pulse.is_finite());

    fx.apply_feel_knob("heroic.fx.max_fov_kick_deg", f64::NAN)
        .unwrap();
    assert!(fx.config.max_fov_kick_deg.is_finite());
}

#[test]
fn adversarial_g7_attachments_unequip_required_tags_cascade_nan_stats_and_digest() {
    // 1. Multi-hop required_tags cascade on WeaponBuild::unequip.
    let mut build = WeaponBuild::default();
    let mut inv = AttachmentInventory::new();

    let barrel = AttachmentPart::new("b_threaded", "Threaded Barrel", AttachmentSlotKind::Barrel)
        .with_provided_tags(["threaded_muzzle"]);
    let muzzle = AttachmentPart::new("m_qd_brake", "QD Brake", AttachmentSlotKind::Muzzle)
        .with_required_tags(["threaded_muzzle"])
        .with_provided_tags(["qd_mount"]);
    let optic = AttachmentPart::new("opt_shroud", "Shrouded Optic", AttachmentSlotKind::Optic)
        .with_required_tags(["qd_mount"]);

    build.equip(barrel).unwrap();
    build.equip(muzzle).unwrap();
    build.equip(optic).unwrap();
    assert_eq!(build.equipped_slots().len(), 3);

    let detached = build.unequip_to_inventory(AttachmentSlotKind::Barrel, &mut inv);
    assert_eq!(
        detached.len(),
        3,
        "unequipping Barrel must transitively cascade-remove Muzzle and Optic via required_tags"
    );
    assert!(build.equipped_slots().is_empty());
    assert_eq!(inv.total_items(), 3);

    // 2. AttachmentInventory::total_items saturates instead of overflowing.
    let mut big_inv = AttachmentInventory::new();
    big_inv.insert_many(
        AttachmentPart::new("p1", "Part 1", AttachmentSlotKind::Stock),
        u32::MAX,
    );
    big_inv.insert_many(
        AttachmentPart::new("p2", "Part 2", AttachmentSlotKind::AmmoType),
        10,
    );
    assert_eq!(big_inv.total_items(), u32::MAX);

    // 3. compile_stats sanitizes NaN / ±Inf modifiers & base spec.
    let poisoned_base = WeaponBaseSpec {
        base_damage: f32::NAN,
        base_fire_rate_rpm: f32::INFINITY,
        base_muzzle_velocity_mps: f32::NEG_INFINITY,
        base_mass_kg: f32::NAN,
        base_noise_db: f32::INFINITY,
        ..WeaponBaseSpec::default()
    };
    let mut poisoned_build = WeaponBuild::new(poisoned_base);
    poisoned_build
        .equip(
            AttachmentPart::new("p_nan", "Poison Mod", AttachmentSlotKind::Stock).with_stats(
                AttachmentStatModifiers {
                    recoil_pitch_mult: f32::NAN,
                    recoil_yaw_mult: f32::INFINITY,
                    ads_speed_mult: f32::NEG_INFINITY,
                    sway_damping_mult: f32::NAN,
                    sway_damping_bonus: f32::INFINITY,
                    muzzle_velocity_mult: f32::NAN,
                    muzzle_velocity_bonus_mps: f32::NEG_INFINITY,
                    penetration_energy_mult: f32::INFINITY,
                    penetration_energy_bonus: f32::NAN,
                    damage_mult: f32::NAN,
                    fire_rate_mult: f32::INFINITY,
                    reload_time_mult: f32::NAN,
                    hip_spread_mult: f32::INFINITY,
                    mass_kg_delta: f32::NAN,
                    noise_db_delta: f32::NEG_INFINITY,
                    ..AttachmentStatModifiers::default()
                },
            ),
        )
        .unwrap();
    let stats = poisoned_build.compile_stats();
    assert!(stats.recoil_pitch_kick_deg.is_finite());
    assert!(stats.muzzle_velocity_mps.is_finite());
    assert!(stats.penetration_energy.is_finite());
    assert!(stats.base_damage.is_finite());
    assert!(stats.fire_rate_rpm.is_finite());
    assert!(stats.reload_time_s.is_finite());
    assert!(stats.hip_spread_deg.is_finite());
    assert!(stats.noise_db.is_finite());
    assert!(stats.total_mass_kg.is_finite());

    // 4. state_digest includes damage/RPM/reload/spread/mass/noise (and matches state_hash).
    let mut b1 = WeaponBuild::default();
    let mut b2 = WeaponBuild::default();
    b1.equip(
        AttachmentPart::new("mod_a", "Mod A", AttachmentSlotKind::AmmoType).with_stats(
            AttachmentStatModifiers {
                damage_mult: 1.0,
                fire_rate_mult: 1.0,
                reload_time_mult: 1.0,
                hip_spread_mult: 1.0,
                mass_kg_delta: 0.0,
                noise_db_delta: 0.0,
                ..AttachmentStatModifiers::default()
            },
        ),
    )
    .unwrap();
    b2.equip(
        AttachmentPart::new("mod_a", "Mod A", AttachmentSlotKind::AmmoType).with_stats(
            AttachmentStatModifiers {
                damage_mult: 1.25,
                fire_rate_mult: 1.15,
                reload_time_mult: 0.85,
                hip_spread_mult: 0.75,
                mass_kg_delta: 0.3,
                noise_db_delta: -5.0,
                ..AttachmentStatModifiers::default()
            },
        ),
    )
    .unwrap();
    assert_eq!(b1.state_digest(), b1.state_hash());
    assert_ne!(b1.state_digest(), b2.state_digest());
}

// ============================================================================
// 4. Combined `black_box` Throughput Micro-Bench
// ============================================================================

#[test]
fn wave4_fps_combined_throughput_micro_bench() {
    let mut loco = TacticalLocomotion::default();
    let mut persp = PerspectiveRig::new(PerspectiveMode::FppToTpp);
    let mut rig = ProceduralWeaponRig::default();
    let mut parkour = FpParkourController::default();
    let mut wing = WingsuitAerialController::airborne(
        WingsuitAerialConfig::default(),
        AerialMode::Wingsuit,
        Vec3::new(0.0, 2000.0, 0.0),
        Vec3::new(0.0, -5.0, 32.0),
        0.0,
        -6.0_f32.to_radians(),
    );
    let mut beam = ContinuousBeamWeapon::default();
    let mut spawner = OrbitalMeteorSpawner::default();
    let mut fx = SupersonicScreenFx::default();
    let fp_cfg = FirstPersonRenderConfig::default();
    let cam = CameraFramePose::default();

    let loco_in = LocomotionInput {
        move_dir: Vec3::Z,
        sprint_held: true,
        lean_request: LeanState::Left,
        ..LocomotionInput::flat()
    };
    let rig_in = WeaponRigInput {
        look_delta: Vec2::new(0.08, -0.04),
        local_move_vel: Vec2::new(1.5, 4.0),
        ads_held: true,
        hold_breath: false,
    };
    let parkour_in = ParkourInput {
        look_forward: Vec3::Z,
        move_forward: 1.0,
        sprint_held: true,
        ..ParkourInput::default()
    };
    let parkour_probe = ParkourSurfaceProbe::flat_ground();
    let wing_in = AerialInput {
        pitch_input: -0.25,
        roll_input: 0.35,
        ..AerialInput::default()
    };
    let beam_in = BeamFireInput::from_eye_rig(Vec3::ZERO, Vec3::X, Vec3::Z, 0.07, true);
    let fx_in = SupersonicFxInput {
        mach_ratio: 1.15,
        boost_acceleration: 55.0,
        is_boosting: true,
        sonic_boom_triggered: false,
    };

    const DT: f32 = 1.0 / 120.0;
    const TICKS: usize = 5_000;

    // Warmup
    for i in 0..64_u64 {
        loco.tick(DT, black_box(loco_in));
        persp.tick(DT, false);
        rig.tick(DT, black_box(rig_in));
        black_box(parkour.tick(DT, black_box(parkour_in), black_box(parkour_probe)));
        black_box(wing.tick(DT, black_box(wing_in)));
        black_box(beam.step(i, DT, black_box(beam_in), &[], &mut []));
        black_box(spawner.step(DT));
        black_box(fx.step(DT, black_box(fx_in)));
        black_box(evaluate_first_person_view_projection(&fp_cfg, &cam));
    }

    let start = Instant::now();
    for i in 0..TICKS {
        if i % 100 == 0 {
            rig.fire_shot(0.0);
        }
        loco.tick(DT, black_box(loco_in));
        persp.tick(DT, false);
        rig.tick(DT, black_box(rig_in));
        black_box(parkour.tick(DT, black_box(parkour_in), black_box(parkour_probe)));
        black_box(wing.tick(DT, black_box(wing_in)));
        black_box(beam.step(i as u64, DT, black_box(beam_in), &[], &mut []));
        black_box(spawner.step(DT));
        black_box(fx.step(DT, black_box(fx_in)));
        let mats = evaluate_first_person_view_projection(black_box(&fp_cfg), black_box(&cam));
        black_box(mats);
    }
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64().max(1e-9);
    let ticks_per_sec = (TICKS as f64) / secs;

    println!(
        "WAVE4_FPS_BENCH ticks={TICKS} elapsed_ms={:.3} ticks_per_sec={ticks_per_sec:.0}",
        secs * 1e3
    );

    assert!(loco.position.is_finite());
    assert!(rig.recoil_angles_deg.is_finite());
    assert!(parkour.position.is_finite());
    assert!(wing.position.is_finite());
    #[cfg(not(debug_assertions))]
    assert!(
        ticks_per_sec >= 25_000.0,
        "Wave 4 combined FPS release throughput {ticks_per_sec:.0} ticks/s fell below floor"
    );
}
