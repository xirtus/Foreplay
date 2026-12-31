//! `foreplay-fps`: First- and third-person combat, camera and traversal for Foreplay.
//!
//! Provides:
//! - [`PerspectiveMode`] & [`PerspectiveRig`]: Full-body FPP/TPP perspective switching with
//!   shadow-only head hiding and TPP obstruction clearance checks.
//! - [`ProceduralWeaponRig`]: Spring-damped weapon sway, idle breathing, recoil kick +
//!   pitch/yaw recovery, ADS blend, optic magnification/FOV interpolation, and [`FeelSpecKnob`] export.
//! - [`BallisticSolver`] & [`Projectile`]: Parabolic gravity, quadratic air drag, multi-material
//!   penetration (`Flesh`, `Metal`, `Concrete`, `Wood`, `Glass`), grazing-angle ricochet,
//!   hitzone multipliers (`Head` 2.5x, `Torso` 1.0x, `Limb` 0.75x, `Vulnerable` 4.0x), and
//!   lag-compensated rollback ray/history buffer ([`HitboxHistoryRing`]).
//! - [`TacticalLocomotion`]: Free-form Q/E lean outside cover, sprint-to-crouch slide with
//!   downhill slope acceleration, hurdle/vault/mantle traversal state machine, directional dash,
//!   and ladder climb.
//! - [`WeaponBuild`] & [`CompiledWeaponStats`]: Hierarchical 10-slot modular weapon
//!   customization (`Handguard -> Underbarrel/TacticalRail` cascading), tag & millimeter
//!   rail-clearance validation, and deterministic stat synthesis onto [`ProceduralWeaponRig`].
//! - [`HitFeedbackEvent`] & [`FpsAgentSnapshot`]: `Normal`/`Critical`/`Kill`/`Ricochet`
//!   hitmarkers + bit-exact rollback snapshot/restore.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

/// Serde adapter for `bevy_math::Vec2` (workspace `bevy_math` omits `serialize` feature).
pub(crate) mod serde_vec2 {
    use bevy_math::Vec2;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &Vec2, s: S) -> Result<S::Ok, S::Error> {
        [v.x, v.y].serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec2, D::Error> {
        let [x, y] = <[f32; 2]>::deserialize(d)?;
        Ok(Vec2::new(x, y))
    }
}

/// Serde adapter for `bevy_math::Vec3` (workspace `bevy_math` omits `serialize` feature).
pub(crate) mod serde_vec3 {
    use bevy_math::Vec3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &Vec3, s: S) -> Result<S::Ok, S::Error> {
        [v.x, v.y, v.z].serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec3, D::Error> {
        let [x, y, z] = <[f32; 3]>::deserialize(d)?;
        Ok(Vec3::new(x, y, z))
    }
}

pub mod arena_kinetic;
pub mod attachments;
pub mod ballistics;
pub mod feedback;
pub mod first_person_scene;
pub mod fp_parkour;
pub mod heroic_combat;
pub mod hyper_fps_rig;
pub mod locomotion;
pub mod sisko_bridge;
pub mod unified_controller;
pub mod unified_sandbox;
pub mod voyager_port;
pub mod weapon;
pub mod wingsuit_aerial;

pub use arena_kinetic::{
    AimAssistConfig, AimAssistEnvelope, AimAssistTarget, BulletMagnetismOutput, DualRecoilConfig,
    DualRecoilRig, FinisherStyle, GloryFinisherRejected, GloryFinisherReward, GloryStaggerConfig,
    GloryStaggerState, InputDeviceKind, KineticAirConfig, KineticAirController, KineticAirInput,
    KineticAirTickResult, ReticleAssistOutput, SprintTier, StaggerEvent, StaggerPhase,
    TacSprintConfig, TacSprintInput, TacSprintOutput, TacSprintState, WallContactProbe,
    WallRunAction, WallRunConfig, WallRunInput, WallRunState, WallRunTickOutput, WallSide,
    accelerate_wishdir, arena_kinetic_feel_specs,
};
pub use attachments::{
    AttachmentError, AttachmentInventory, AttachmentInventoryEntry, AttachmentPart,
    AttachmentSlotKind, AttachmentStatModifiers, CompiledWeaponStats, RailOccupancy, RailZone,
    WeaponBaseSpec, WeaponBuild,
};
pub use ballistics::{
    BallisticEvent, BallisticObstacle, BallisticSolver, BallisticTarget, HitZone,
    HitboxHistoryFrame, HitboxHistoryRing, Projectile, RewindHit, SurfaceMaterial,
};
pub use feedback::{FpsAgentSnapshot, HitFeedbackEvent, HitFeedbackKind};
pub use first_person_scene::{
    CameraFramePose, FirstPersonAabb, FirstPersonPrimitiveTag, FirstPersonRenderConfig,
    FirstPersonSceneCollector, FirstPersonSceneEntry, FirstPersonVertexOutput,
    FirstPersonViewBounds, FirstPersonViewMatrices, evaluate_first_person_view_projection,
    transform_viewmodel_vertex_anti_clip,
};
pub use heroic_combat::{
    BeamEmitter, BeamFireInput, BeamImpact, BeamRaySegment, BeamTickReport, BeamWeaponConfig,
    ContinuousBeamWeapon, MeteorAoeSample, MeteorEvent, MeteorImpact, MeteorProjectile,
    MeteorSpawnerConfig, OrbitalMeteorSpawner, SplitMix64, SupersonicFxConfig, SupersonicFxInput,
    SupersonicFxOutput, SupersonicScreenFx,
};
pub use locomotion::{
    LeanState, LocomotionInput, LocomotionMode, TacticalLocomotion, TacticalLocomotionConfig,
    TraversalPhase, TraversalProbe, VaultKind,
};
pub use sisko_bridge::{
    SISKO_DEFAULT_HISTORY_FRAMES, SISKO_FIXED_DT, SISKO_FIXED_TICK_HZ, SiskoActiveProjectile,
    SiskoBallisticEvent, SiskoBallisticSolver, SiskoBallisticWorld, SiskoBridgeError,
    SiskoFireRequest, SiskoHitDeliveryGate, SiskoHitFeedbackEvent, SiskoHitFeedbackKind,
    SiskoHitProposal, SiskoHitZone, SiskoHitboxHistoryFrame, SiskoHitboxHistoryRing, SiskoObstacle,
    SiskoProjectile, SiskoRawTarget, SiskoRewindHit, SiskoStepReport, SiskoSurfaceEvent,
    SiskoSurfaceMaterial, SiskoTargetSnapshot, SiskoWeaponBallisticProfile, SiskoWeaponKind,
};
pub use weapon::{
    ActivePerspective, HeatStatus, OpticSpec, PerspectiveMode, PerspectiveRig, ProceduralWeaponRig,
    WeaponFeelConfig, WeaponRigInput,
};

use foreplay_ir::FeelSpecKnob;
use thiserror::Error;

/// Errors returned by `foreplay-fps` operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum FpsError {
    #[error("perspective switch rejected: mode is locked to {0:?}")]
    PerspectiveLocked(PerspectiveMode),
    #[error("cannot switch to TPP: camera clearance obstructed")]
    TppObstructionBlocked,
    #[error("unknown FeelSpecKnob key `{0}`")]
    UnknownFeelKnob(String),
}

/// Returns the combined default `FeelSpecKnob` list for weapon feel, tactical locomotion,
/// heroic flight combat/FX systems, and arena kinetic / gunfeel perfection systems.
pub fn default_fps_feel_specs() -> Vec<FeelSpecKnob> {
    let mut specs = ProceduralWeaponRig::default().feel_specs();
    specs.extend(TacticalLocomotion::default().feel_specs());
    specs.extend(ContinuousBeamWeapon::default().feel_specs());
    specs.extend(OrbitalMeteorSpawner::default().feel_specs());
    specs.extend(SupersonicScreenFx::default().feel_specs());
    specs.extend(arena_kinetic_feel_specs());
    specs
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::{Vec2, Vec3};

    #[test]
    fn perspective_switching_respects_locks_and_tpp_clearance() {
        let mut locked = PerspectiveRig::new(PerspectiveMode::FppLock);
        assert_eq!(locked.active, ActivePerspective::Fpp);
        assert!(locked.hide_owner_head_mesh);
        assert_eq!(
            locked.toggle(true),
            Err(FpsError::PerspectiveLocked(PerspectiveMode::FppLock))
        );

        let mut hybrid = PerspectiveRig::new(PerspectiveMode::FppToTpp);
        assert_eq!(hybrid.toggle(false), Err(FpsError::TppObstructionBlocked));
        assert_eq!(hybrid.toggle(true), Ok(ActivePerspective::Tpp));
        assert!(!hybrid.hide_owner_head_mesh);

        for _ in 0..60 {
            hybrid.tick(1.0 / 60.0, true);
        }
        assert!((hybrid.blend_alpha - 1.0).abs() < 1e-3);
        assert!((hybrid.eye_height_z - hybrid.crouched_eye_height_z).abs() < 1e-2);
    }

    #[test]
    fn procedural_weapon_sway_recoil_and_ads_converge() {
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

        // Apply look impulse and fire a shot.
        rig.tick(
            1.0 / 60.0,
            WeaponRigInput {
                look_delta: Vec2::new(1.5, -0.8),
                local_move_vel: Vec2::new(4.0, 0.0),
                ads_held: true,
                hold_breath: false,
            },
        );
        assert!(rig.sway_offset.length() > 0.0);

        rig.fire_shot(0.0);
        assert!(rig.recoil_angles_deg.y > 0.5);
        assert!(rig.kickback_z > 0.0);

        // Hold ADS with zero look input for 2 seconds: ADS converges to 1.0,
        // sway and recoil spring cleanly back near 0.0, FOV narrows to 18 deg (72 / 4x).
        for _ in 0..120 {
            rig.tick(
                1.0 / 60.0,
                WeaponRigInput {
                    look_delta: Vec2::ZERO,
                    local_move_vel: Vec2::ZERO,
                    ads_held: true,
                    hold_breath: true,
                },
            );
        }

        assert!((rig.ads_alpha - 1.0).abs() < 1e-3);
        assert!(rig.is_scope_overlay_active());
        assert!((rig.current_magnification() - 4.0).abs() < 1e-3);
        assert!((rig.current_fov_deg() - 18.0).abs() < 1e-2);
        assert!((rig.current_sensitivity_multiplier() - 0.25).abs() < 1e-3);
        assert!(rig.sway_offset.length() < 1e-3);
        assert!(rig.recoil_angles_deg.length() < 0.05);
        assert!(rig.kickback_z < 1e-3);
    }

    #[test]
    fn ballistic_drag_and_parabolic_gravity_drop() {
        let solver = BallisticSolver::default();
        let mut proj = Projectile::new(1, 0, Vec3::ZERO, Vec3::Z, 800.0, 35.0, 1000.0);
        let initial_speed = proj.velocity.length();

        for tick in 0..60 {
            let events = solver.step_projectile(tick, &mut proj, 1.0 / 60.0, &[], &mut []);
            assert!(events.is_empty());
        }

        // Quadratic drag must reduce speed; gravity must drop Y below 0.
        assert!(proj.velocity.length() < initial_speed * 0.85);
        assert!(proj.position.y < -4.0);
        assert!(proj.position.z > 500.0);
    }

    #[test]
    fn ballistic_penetration_across_wood_stops_on_thick_metal() {
        let solver = BallisticSolver::default();
        let wood_wall = BallisticObstacle {
            center: Vec3::new(0.0, 0.0, 5.0),
            normal: Vec3::NEG_Z,
            face_radius: 4.0,
            thickness: 0.25, // 0.25m * 420 = 105 energy cost
            material: SurfaceMaterial::Wood,
        };
        let thick_metal = BallisticObstacle {
            center: Vec3::new(0.0, 0.0, 10.0),
            normal: Vec3::NEG_Z,
            face_radius: 4.0,
            thickness: 0.50, // 0.50m * 2200 = 1100 energy cost
            material: SurfaceMaterial::Metal,
        };

        let mut proj = Projectile::new(2, 0, Vec3::ZERO, Vec3::Z, 600.0, 40.0, 500.0);
        let mut penetrated_wood = false;
        let mut stopped_metal = false;

        for tick in 0..5 {
            let events = solver.step_projectile(
                tick,
                &mut proj,
                1.0 / 60.0,
                &[wood_wall.clone(), thick_metal.clone()],
                &mut [],
            );
            for ev in events {
                match ev {
                    BallisticEvent::Penetrated {
                        material: SurfaceMaterial::Wood,
                        remaining_energy,
                        ..
                    } => {
                        penetrated_wood = true;
                        assert!(remaining_energy > 350.0 && remaining_energy < 420.0);
                    }
                    BallisticEvent::Stopped {
                        material: SurfaceMaterial::Metal,
                        ..
                    } => {
                        stopped_metal = true;
                    }
                    _ => {}
                }
            }
        }

        assert!(penetrated_wood);
        assert!(stopped_metal);
        assert!(!proj.alive);
    }

    #[test]
    fn ballistic_ricochet_on_grazing_metal_emits_ricochet_feedback() {
        let solver = BallisticSolver::default();
        // Horizontal metal floor at y = 0, normal = +Y.
        let metal_plate = BallisticObstacle {
            center: Vec3::new(0.0, 0.0, 5.0),
            normal: Vec3::Y,
            face_radius: 10.0,
            thickness: 0.5,
            material: SurfaceMaterial::Metal,
        };
        // Shallow 10-degree downward trajectory (well below Metal's 30-degree grazing limit).
        let dir = Vec3::new(
            0.0,
            -10.0_f32.to_radians().sin(),
            10.0_f32.to_radians().cos(),
        );
        let mut proj = Projectile::new(3, 0, Vec3::new(0.0, 0.85, 0.0), dir, 500.0, 30.0, 600.0);

        let events = solver.step_projectile(7, &mut proj, 1.0 / 60.0, &[metal_plate], &mut []);
        assert!(proj.alive);
        assert!(proj.velocity.y > 0.0, "ricochet must deflect upward");
        assert!(events.iter().any(|ev| matches!(
            ev,
            BallisticEvent::Ricocheted {
                material: SurfaceMaterial::Metal,
                feedback: HitFeedbackEvent {
                    kind: HitFeedbackKind::Ricochet,
                    ..
                },
                ..
            }
        )));
    }

    #[test]
    fn ballistic_hitzone_multipliers_and_feedback_kinds() {
        assert!((HitZone::Head.damage_multiplier() - 2.5).abs() < 1e-6);
        assert!((HitZone::Torso.damage_multiplier() - 1.0).abs() < 1e-6);
        assert!((HitZone::Limb.damage_multiplier() - 0.75).abs() < 1e-6);
        assert!((HitZone::Vulnerable.damage_multiplier() - 4.0).abs() < 1e-6);

        let solver = BallisticSolver::with_gravity(Vec3::ZERO);
        let mut targets = vec![BallisticTarget {
            entity_id: 99,
            center: Vec3::new(0.0, 0.0, 5.0),
            radius: 0.4,
            hit_zone: HitZone::Vulnerable,
            surface: SurfaceMaterial::Flesh,
            health: 200.0,
        }];
        let mut proj = Projectile::new(4, 1, Vec3::ZERO, Vec3::Z, 600.0, 30.0, 400.0);
        proj.drag_k = 0.0;

        let events = solver.step_projectile(10, &mut proj, 1.0 / 60.0, &[], &mut targets);
        assert_eq!(events.len(), 1);
        match &events[0] {
            BallisticEvent::TargetHit {
                damage,
                killed,
                feedback,
                ..
            } => {
                assert!((*damage - 120.0).abs() < 1e-3);
                assert!(!killed);
                assert_eq!(feedback.kind, HitFeedbackKind::Critical);
            }
            other => panic!("expected TargetHit, got {other:?}"),
        }
    }

    #[test]
    fn lag_compensated_hitbox_history_ring_rewinds_and_interpolates() {
        let mut ring = HitboxHistoryRing::new(16);
        // Target moves +2m along X between tick 10 and tick 12.
        ring.record_tick(
            10,
            vec![BallisticTarget {
                entity_id: 42,
                center: Vec3::new(0.0, 1.7, 20.0),
                radius: 0.25,
                hit_zone: HitZone::Head,
                surface: SurfaceMaterial::Flesh,
                health: 80.0,
            }],
        );
        ring.record_tick(
            12,
            vec![BallisticTarget {
                entity_id: 42,
                center: Vec3::new(2.0, 1.7, 20.0),
                radius: 0.25,
                hit_zone: HitZone::Head,
                surface: SurfaceMaterial::Flesh,
                health: 80.0,
            }],
        );

        // At current tick 12, shooting down X=1.0 misses the target at X=2.0.
        let current_miss = ring.rewind_raycast(12, Vec3::new(1.0, 1.7, 0.0), Vec3::Z, 50.0, 40.0);
        assert!(current_miss.is_none());

        // Rewinding to interpolated tick 11 hits the head at X=1.0 for 40 * 2.5 = 100 >= 80 HP (Kill!).
        let rewind_hit = ring
            .rewind_raycast(11, Vec3::new(1.0, 1.7, 0.0), Vec3::Z, 50.0, 40.0)
            .expect("rewound raycast at tick 11 should hit interpolated head");
        assert_eq!(rewind_hit.target_id, 42);
        assert_eq!(rewind_hit.hit_zone, HitZone::Head);
        assert!((rewind_hit.damage - 100.0).abs() < 1e-3);
        assert_eq!(rewind_hit.feedback.kind, HitFeedbackKind::Kill);
    }

    #[test]
    fn tactical_locomotion_freeform_lean_downhill_slide_vault_dash_and_ladder() {
        let mut loco = TacticalLocomotion::default();

        // 1. Free-form lean outside cover + sprinting forward.
        for _ in 0..30 {
            let mut input = LocomotionInput::flat();
            input.move_dir = Vec3::Z;
            input.sprint_held = true;
            input.lean_request = LeanState::Left;
            loco.tick(1.0 / 60.0, input);
        }
        assert!(loco.lean_alpha < -0.9);
        assert!(loco.lean_roll_deg() < -12.0);
        assert!(loco.lean_lateral_offset() < -0.3);

        // 2. Initiate sprint-to-crouch slide on a 30-degree downhill slope toward +Z.
        let slope_rad = 30.0_f32.to_radians();
        let downhill_normal = Vec3::new(0.0, slope_rad.cos(), slope_rad.sin());
        let mut crouch_in = LocomotionInput::flat();
        crouch_in.crouch_pressed = true;
        crouch_in.ground_normal = downhill_normal;
        loco.tick(1.0 / 60.0, crouch_in);
        assert!(matches!(loco.mode, LocomotionMode::Sliding { .. }));
        let entry_slide_speed = loco.velocity.length();

        for _ in 0..20 {
            let mut slide_in = LocomotionInput::flat();
            slide_in.ground_normal = downhill_normal;
            loco.tick(1.0 / 60.0, slide_in);
        }
        assert!(
            loco.velocity.length() > entry_slide_speed,
            "downhill slope must accelerate tactical slide"
        );

        // 3. Vault / Mantle traversal state machine.
        let probe = TraversalProbe {
            obstacle_height: 1.25,
            obstacle_depth: 0.6,
            target_ledge_pos: Vec3::new(0.0, 1.25, 10.0),
            has_top_clearance: true,
        };
        assert_eq!(loco.try_start_traversal(probe), Some(VaultKind::Vault));
        for _ in 0..35 {
            loco.tick(1.0 / 60.0, LocomotionInput::flat());
        }
        assert!(matches!(loco.mode, LocomotionMode::Grounded { .. }));
        assert!((loco.position - Vec3::new(0.0, 1.25, 10.0)).length() < 1e-3);

        // 4. Directional dash + cooldown.
        let mut dash_in = LocomotionInput::flat();
        dash_in.move_dir = Vec3::X;
        dash_in.dash_pressed = true;
        loco.tick(1.0 / 60.0, dash_in);
        assert!(matches!(loco.mode, LocomotionMode::Dashing { .. }));
        assert!(loco.dash_cooldown_remaining > 1.0);

        // 5. Ladder climb to top dismount.
        loco.attach_ladder(7, 0.0, 2.0);
        for _ in 0..45 {
            let mut climb_in = LocomotionInput::flat();
            climb_in.climb_axis = 1.0;
            loco.tick(1.0 / 60.0, climb_in);
        }
        assert!(matches!(loco.mode, LocomotionMode::Grounded { .. }));
    }

    #[test]
    fn feel_spec_knob_export_and_live_tuning() {
        let specs = default_fps_feel_specs();
        assert!(specs.len() >= 10);
        assert!(specs.iter().any(|k| k.key == "weapon.sway_stiffness"));
        assert!(specs.iter().any(|k| k.key == "weapon.optic_magnification"));
        assert!(
            specs
                .iter()
                .any(|k| k.key == "locomotion.slide_slope_accel")
        );

        let mut rig = ProceduralWeaponRig::default();
        rig.apply_feel_knob("weapon.optic_magnification", 8.0)
            .expect("known knob");
        assert!((rig.config.optic.magnification - 8.0).abs() < 1e-6);
        assert!(rig.apply_feel_knob("weapon.nonexistent", 1.0).is_err());

        let mut loco = TacticalLocomotion::default();
        loco.apply_feel_knob("locomotion.lean_max_roll_deg", 18.0)
            .expect("known knob");
        assert!((loco.config.lean_max_roll_deg - 18.0).abs() < 1e-6);
    }

    #[test]
    fn bit_exact_rollback_snapshot_restore_produces_identical_state_hash() {
        let solver = BallisticSolver::default();
        let mut persp = PerspectiveRig::new(PerspectiveMode::FppToTpp);
        let mut rig = ProceduralWeaponRig::default();
        let mut loco = TacticalLocomotion::default();
        let mut projectiles = vec![Projectile::new(
            1,
            0,
            Vec3::ZERO,
            Vec3::Z,
            700.0,
            35.0,
            800.0,
        )];
        let mut feedback = Vec::new();

        // Advance 10 ticks to reach a non-trivial state.
        for tick in 0..10_u64 {
            persp.tick(1.0 / 60.0, false);
            rig.tick(
                1.0 / 60.0,
                WeaponRigInput {
                    look_delta: Vec2::new(0.2, -0.1),
                    local_move_vel: Vec2::new(1.5, 4.0),
                    ads_held: true,
                    hold_breath: false,
                },
            );
            if tick == 4 {
                rig.fire_shot(0.0);
            }
            let mut lin = LocomotionInput::flat();
            lin.move_dir = Vec3::Z;
            lin.sprint_held = true;
            lin.lean_request = LeanState::Right;
            loco.tick(1.0 / 60.0, lin);
            for p in &mut projectiles {
                solver.step_projectile(tick, p, 1.0 / 60.0, &[], &mut []);
            }
        }

        // Capture rollback snapshot at tick 10.
        let snap10 = FpsAgentSnapshot::capture(10, &persp, &rig, &loco, &projectiles, &feedback);
        let hash10 = snap10.state_hash();

        // Simulate 15 more ticks forward.
        let run_forward = |persp: &mut PerspectiveRig,
                           rig: &mut ProceduralWeaponRig,
                           loco: &mut TacticalLocomotion,
                           projectiles: &mut Vec<Projectile>| {
            for tick in 10..25_u64 {
                persp.tick(1.0 / 60.0, false);
                rig.tick(
                    1.0 / 60.0,
                    WeaponRigInput {
                        look_delta: Vec2::new(-0.15, 0.05),
                        local_move_vel: Vec2::new(0.0, 7.5),
                        ads_held: false,
                        hold_breath: false,
                    },
                );
                if tick == 15 {
                    rig.fire_shot(-0.5);
                }
                let mut lin = LocomotionInput::flat();
                lin.move_dir = Vec3::Z;
                lin.sprint_held = true;
                loco.tick(1.0 / 60.0, lin);
                for p in projectiles.iter_mut() {
                    solver.step_projectile(tick, p, 1.0 / 60.0, &[], &mut []);
                }
            }
        };

        run_forward(&mut persp, &mut rig, &mut loco, &mut projectiles);
        let snap25_first =
            FpsAgentSnapshot::capture(25, &persp, &rig, &loco, &projectiles, &feedback);

        // Restore tick 10 snapshot and re-simulate the exact same 15 ticks.
        snap10.restore(
            &mut persp,
            &mut rig,
            &mut loco,
            &mut projectiles,
            &mut feedback,
        );
        assert_eq!(
            FpsAgentSnapshot::capture(10, &persp, &rig, &loco, &projectiles, &feedback)
                .state_hash(),
            hash10
        );

        run_forward(&mut persp, &mut rig, &mut loco, &mut projectiles);
        let snap25_replay =
            FpsAgentSnapshot::capture(25, &persp, &rig, &loco, &projectiles, &feedback);

        assert_eq!(snap25_first, snap25_replay);
        assert_eq!(snap25_first.state_hash(), snap25_replay.state_hash());
    }
}
