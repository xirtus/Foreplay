//! Phase A Priority #3 — Unified 3P / 1P / Heroic Flight Open-World Sandbox (`unified_sandbox`).
//!
//! Combines [`UnifiedPlayerController`] (`Hyper3P` <-> `VoyagerFPS` <-> `HeroicFlight`),
//! [`VoyagerWeaponController`], [`VoyagerBallisticSolver`], [`VoyagerTacticalStance`],
//! and [`HyperFpsArmSolver`] into one cohesive, deterministic `120 Hz` playable session.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use bevy_ecs::prelude::Component;
use bevy_math::{EulerRot, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::ballistics::{
    BallisticEvent, BallisticObstacle, BallisticTarget, HitboxHistoryRing, Projectile,
};
use crate::hyper_fps_rig::HyperFpsPoseOutput;
use crate::locomotion::{LocomotionMode, TraversalProbe};
use crate::unified_controller::{
    BodyVisibilityFlags, CameraMode, CameraTransform, FlightTelemetry, GameplayAction, UNIFIED_DT,
    UNIFIED_SIM_HZ, UnifiedInput, UnifiedPlayerController,
};
use crate::voyager_port::{
    VoyagerBallisticSolver, VoyagerHitConfirmation, VoyagerOpticSpec, VoyagerShotOrigin,
    VoyagerStanceInput, VoyagerStanceModifiers, VoyagerTacticalStance, VoyagerWeaponArchetype,
    VoyagerWeaponController, VoyagerWeaponEvent, VoyagerWeaponInput,
};
use crate::weapon::PerspectiveMode;

/// Canonical fixed simulation rate in Hz for [`UnifiedSandboxSession`].
pub const SANDBOX_SIM_HZ: u32 = UNIFIED_SIM_HZ;

/// Canonical fixed step duration in seconds (`1.0 / 120.0`).
pub const SANDBOX_DT: f32 = UNIFIED_DT;

/// Wide-angle first-person hipfire vertical FOV in degrees.
pub const WIDE_ANGLE_1P_HIP_FOV_DEG: f32 = 104.0;

/// Subtle wide-angle peripheral fisheye distortion strength in `VoyagerFPS` hipfire.
pub const WIDE_ANGLE_1P_FISHEYE_STRENGTH: f32 = 0.085;

/// Subtle speed-scaled wide-angle fisheye distortion strength in `HeroicFlight`.
pub const FLIGHT_WIDE_ANGLE_FISHEYE_STRENGTH: f32 = 0.045;

/// Optical lens and FOV output for the active camera mode and optic zoom state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LensOpticalOutput {
    /// Final vertical field of view in degrees (wide-angle 1P hipfire -> optic zoom -> 3P/Flight).
    pub effective_fov_deg: f32,
    /// Subtle wide-angle fisheye barrel distortion in `[0.0, 0.25]`.
    /// Active in 1P hipfire, scales down smoothly when zooming into magnified optics, and restores on hipfire.
    pub fisheye_distortion: f32,
    /// Secondary optic peripheral distortion hint for PiP scope lenses.
    pub scope_peripheral_distortion: f32,
    /// Active optic magnification factor (`1.0` when hipfire or non-FPS).
    pub magnification: f32,
    /// True when a magnified optic's dual-render PiP scope pass is active.
    pub dual_render_pip_active: bool,
    /// Effective look sensitivity multiplier scaled by active optic zoom.
    pub sensitivity_multiplier: f32,
}

/// Per-tick input packet consumed by [`UnifiedSandboxSession::step_120hz`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SandboxInput {
    /// Local planar movement axis `(strafe_x, forward_z)` in `[-1.0, 1.0]`.
    #[serde(with = "crate::serde_vec2")]
    pub move_axis: Vec2,
    /// Vertical flight assist axis in `[-1.0, 1.0]` (used in `HeroicFlight`).
    pub vertical_axis: f32,
    /// Per-tick look delta `(yaw_delta_rad, pitch_delta_rad)`.
    #[serde(with = "crate::serde_vec2")]
    pub look_delta: Vec2,
    /// Continuous trigger hold for semi/burst/auto firing.
    pub primary_fire_held: bool,
    /// Continuous aim-down-sights hold.
    pub secondary_fire_held: bool,
    /// Held sprint (on foot) or aerodynamic boost (in `HeroicFlight`).
    pub sprint_or_boost_held: bool,
    /// Held crouch state.
    pub crouch_held: bool,
    /// Continuous free-form tactical lean in `[-1.0, 1.0]`.
    pub lean_axis: f32,
    /// Wall clearance scale `[0.0, 1.0]` for left lean.
    pub lean_clearance_left: f32,
    /// Wall clearance scale `[0.0, 1.0]` for right lean.
    pub lean_clearance_right: f32,
    /// Surface normal beneath the player for slope-aware sliding.
    #[serde(with = "crate::serde_vec3")]
    pub ground_normal: Vec3,
    /// Optional obstacle probe to trigger a hurdle/vault/mantle traversal.
    pub vault_probe: Option<TraversalProbe>,
    /// Whether the third-person camera boom has obstruction clearance.
    pub tpp_clearance_ok: bool,
    /// Edge-triggered fire-mode selector cycle request.
    pub cycle_fire_mode: bool,
    /// Edge-triggered mode-agnostic gameplay actions pressed on this tick.
    pub actions: Vec<GameplayAction>,
}

impl Default for SandboxInput {
    fn default() -> Self {
        Self {
            move_axis: Vec2::ZERO,
            vertical_axis: 0.0,
            look_delta: Vec2::ZERO,
            primary_fire_held: false,
            secondary_fire_held: false,
            sprint_or_boost_held: false,
            crouch_held: false,
            lean_axis: 0.0,
            lean_clearance_left: 1.0,
            lean_clearance_right: 1.0,
            ground_normal: Vec3::Y,
            vault_probe: None,
            tpp_clearance_ok: true,
            cycle_fire_mode: false,
            actions: Vec::new(),
        }
    }
}

/// Complete deterministic output of a single `120 Hz` [`UnifiedSandboxSession`] tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SandboxFrameOutput {
    /// Monotonic `120 Hz` simulation tick index.
    pub tick: u64,
    /// Active camera/locomotion mode.
    pub mode: CameraMode,
    /// World-space camera transform with stance eye-height, lean offset, and roll coupled.
    pub camera: CameraTransform,
    /// Wide-angle / optic FOV and fisheye distortion parameters.
    pub lens: LensOpticalOutput,
    /// Blended camera boom length in meters.
    pub arm_length_m: f32,
    /// Blended signed lateral shoulder offset in meters.
    pub shoulder_offset_m: f32,
    /// Blended first-person arm IK weight in `[0.0, 1.0]`.
    pub fps_ik_weight: f32,
    /// Weighted [`HyperFpsArmSolver`](crate::hyper_fps_rig::HyperFpsArmSolver) pose output.
    pub arm_pose: HyperFpsPoseOutput,
    /// True-body-awareness mesh and shadow visibility flags.
    pub body_visibility: BodyVisibilityFlags,
    /// Tactical stance recoil/sway/spread/camera multipliers active on this tick.
    pub stance_modifiers: VoyagerStanceModifiers,
    /// Effective procedural weapon sway scale combining active optic ADS and stance.
    pub effective_sway_scale: f32,
    /// Effective weapon spread half-angle in degrees.
    pub effective_spread_deg: f32,
    /// Current ADS blend factor in `[0.0, 1.0]`.
    pub ads_alpha: f32,
    /// Discrete weapon events emitted on this tick.
    pub weapon_events: Vec<VoyagerWeaponEvent>,
    /// Discrete ballistic surface/target events emitted on this tick.
    pub ballistic_events: Vec<BallisticEvent>,
    /// Confirmed projectile hits against world targets on this tick.
    pub hit_confirmations: Vec<VoyagerHitConfirmation>,
    /// Mode-agnostic gameplay actions routed on this tick.
    pub routed_actions: Vec<GameplayAction>,
    /// Aerodynamic flight telemetry (active in `HeroicFlight`).
    pub flight_telemetry: FlightTelemetry,
    /// Number of live ballistic projectiles currently in flight.
    pub active_projectile_count: usize,
    /// Canonical FNV-1a 64-bit state digest at the end of this tick.
    pub state_digest: u64,
}

/// Cohesive, deterministic `120 Hz` playable sandbox session uniting
/// `Hyper3P` <-> `VoyagerFPS` <-> `HeroicFlight`, Voyager weapon/optics,
/// tactical stance (lean/slide/vault), `HyperFpsArmSolver`, and live ballistics.
#[derive(Component, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnifiedSandboxSession {
    /// Unified 3P/1P/Flight player controller and `HyperFpsArmSolver`.
    pub controller: UnifiedPlayerController,
    /// Voyager firearm state machine (ammo, chamber +1, fire modes, recoil, ADS, optic).
    pub weapon: VoyagerWeaponController,
    /// Deterministic ballistic solver for live projectiles and lag-compensated hits.
    pub ballistics: VoyagerBallisticSolver,
    /// Tactical stance controller (free-form lean, sprint-to-slide, vault/mantle, eye height).
    pub stance: VoyagerTacticalStance,
    /// Monotonic `120 Hz` simulation tick counter.
    pub sim_tick: u64,
    /// Shooter entity identifier stamped onto spawned projectiles and hit confirmations.
    pub shooter_id: u64,
    /// Active world targets for headless combat verification.
    pub targets: Vec<BallisticTarget>,
    /// Active world cover/obstacles for penetration and ricochet verification.
    pub obstacles: Vec<BallisticObstacle>,
    /// Live ballistic projectiles currently in flight.
    pub active_projectiles: Vec<Projectile>,
    /// Rolling hitbox history ring for lag-compensated hit confirmation.
    pub hitbox_history: HitboxHistoryRing,
    /// Deterministic input replay log captured across ticks when `record_replay_log` is `true`.
    pub replay_log: Vec<SandboxInput>,
    /// Controls whether [`Self::step_120hz`] appends inputs to [`Self::replay_log`].
    pub record_replay_log: bool,
    /// Controls whether [`Self::step_120hz`] eagerly computes [`Self::state_digest`] each tick.
    /// Defaults to `true`; disable via [`Self::set_per_tick_state_digest`] when callers only
    /// need on-demand [`Self::state_digest`] queries at checkpoints.
    #[serde(default = "default_true")]
    pub compute_state_digest_per_tick: bool,
    /// Wide-angle first-person hipfire vertical FOV in degrees.
    pub wide_1p_hip_fov_deg: f32,
    /// Subtle wide-angle fisheye distortion strength at 1P hipfire.
    pub wide_1p_fisheye_strength: f32,
    prev_crouch_held: bool,
}

impl Default for UnifiedSandboxSession {
    fn default() -> Self {
        Self::new(CameraMode::Hyper3P, VoyagerWeaponArchetype::Carbine, 120)
    }
}

impl UnifiedSandboxSession {
    /// Creates a new deterministic `120 Hz` sandbox session.
    #[must_use]
    pub fn new(
        initial_mode: CameraMode,
        weapon_archetype: VoyagerWeaponArchetype,
        reserve_ammo: u32,
    ) -> Self {
        Self {
            controller: UnifiedPlayerController::new(initial_mode, PerspectiveMode::TppToFppSwitch),
            weapon: VoyagerWeaponController::new(weapon_archetype, reserve_ammo),
            ballistics: VoyagerBallisticSolver::default(),
            stance: VoyagerTacticalStance::default(),
            sim_tick: 0,
            shooter_id: 1,
            targets: Vec::new(),
            obstacles: Vec::new(),
            active_projectiles: Vec::new(),
            hitbox_history: HitboxHistoryRing::new(32),
            replay_log: Vec::new(),
            record_replay_log: true,
            compute_state_digest_per_tick: true,
            wide_1p_hip_fov_deg: WIDE_ANGLE_1P_HIP_FOV_DEG,
            wide_1p_fisheye_strength: WIDE_ANGLE_1P_FISHEYE_STRENGTH,
            prev_crouch_held: false,
        }
    }

    /// Equips a different [`VoyagerOpticSpec`] on the active weapon.
    pub fn set_optic(&mut self, optic: VoyagerOpticSpec) {
        self.weapon.set_optic(optic);
    }

    /// Adds a world target hitbox for headless combat verification.
    pub fn add_target(&mut self, target: BallisticTarget) {
        self.targets.push(target);
    }

    /// Adds a static ballistic obstacle (cover/wall/plate) for penetration/ricochet verification.
    pub fn add_obstacle(&mut self, obstacle: BallisticObstacle) {
        self.obstacles.push(obstacle);
    }

    /// Enables or disables recording inputs into [`Self::replay_log`].
    pub fn set_replay_recording(&mut self, enabled: bool) {
        self.record_replay_log = enabled;
    }

    /// Enables or disables eager per-tick [`Self::state_digest`] hashing inside [`Self::step_120hz`].
    /// When `false`, [`SandboxFrameOutput::state_digest`] is `0` and callers compute exact digests
    /// lazily via [`Self::state_digest`].
    pub fn set_per_tick_state_digest(&mut self, enabled: bool) {
        self.compute_state_digest_per_tick = enabled;
    }

    /// Replays a slice of recorded [`SandboxInput`] packets deterministically.
    pub fn replay_inputs(&mut self, inputs: &[SandboxInput]) -> Vec<SandboxFrameOutput> {
        let mut outputs = Vec::with_capacity(inputs.len());
        for input in inputs {
            outputs.push(self.step_120hz(input.clone()));
        }
        outputs
    }

    /// Advances the entire unified sandbox by one deterministic `120 Hz` tick.
    pub fn step_120hz(&mut self, input: SandboxInput) -> SandboxFrameOutput {
        self.sim_tick = self.sim_tick.saturating_add(1);
        if self.record_replay_log {
            self.replay_log.push(input.clone());
        }

        // 1. Inspect edge-triggered gameplay actions so we route them cleanly across subsystems.
        let mut action_primary_fire = false;
        let mut action_secondary_fire = false;
        let mut action_reload = false;
        let mut action_crouch = false;
        let mut action_jump = false;
        let mut action_dash = false;

        let mut controller_actions = if input.actions.is_empty() {
            Vec::new()
        } else {
            Vec::with_capacity(input.actions.len())
        };

        for &action in &input.actions {
            match action {
                GameplayAction::PrimaryFire => {
                    action_primary_fire = true;
                    // Do not blindly forward PrimaryFire to UnifiedPlayerController:
                    // actual recoil kick from VoyagerWeaponController drives arm_solver.notify_shot().
                }
                GameplayAction::SecondaryFire => {
                    action_secondary_fire = true;
                    controller_actions.push(action);
                }
                GameplayAction::Reload => {
                    action_reload = true;
                    controller_actions.push(action);
                }
                GameplayAction::Crouch => {
                    action_crouch = true;
                    controller_actions.push(action);
                }
                GameplayAction::Jump => {
                    action_jump = true;
                    controller_actions.push(action);
                }
                GameplayAction::Dash => {
                    action_dash = true;
                    controller_actions.push(action);
                }
                GameplayAction::TogglePerspective
                | GameplayAction::ToggleFlight
                | GameplayAction::SwapShoulder
                | GameplayAction::Interact => {
                    controller_actions.push(action);
                }
            }
        }

        let trigger_held = input.primary_fire_held || action_primary_fire;
        let ads_held = input.secondary_fire_held || action_secondary_fire;
        let crouch_edge = action_crouch || (input.crouch_held && !self.prev_crouch_held);
        self.prev_crouch_held = input.crouch_held;

        // 2. Scale look sensitivity by active optic magnification when aiming in 1P.
        let pre_sens = if self.controller.mode == CameraMode::VoyagerFPS {
            self.weapon
                .optic
                .sensitivity_multiplier(self.weapon.ads_alpha)
        } else {
            1.0
        };
        let scaled_look_delta = input.look_delta * pre_sens;

        // 3. Step UnifiedPlayerController (mode switching, ground/flight integration, arm IK).
        let was_stance_override = matches!(
            self.stance.locomotion.mode,
            LocomotionMode::Sliding { .. }
                | LocomotionMode::Traversing { .. }
                | LocomotionMode::Dashing { .. }
        );
        let controller_out = self.controller.step_120hz(UnifiedInput {
            move_axis: input.move_axis,
            vertical_axis: input.vertical_axis,
            look_delta: scaled_look_delta,
            aiming: ads_held,
            sprinting_or_boosting: input.sprint_or_boost_held,
            crouching: input.crouch_held || self.stance.locomotion.is_low_stance(),
            lean: input.lean_axis,
            tpp_clearance_ok: input.tpp_clearance_ok,
            actions: controller_actions,
        });

        // 4. Step VoyagerTacticalStance (lean / slide / vault) coupled to active mode.
        let stance_modifiers = if self.controller.mode == CameraMode::HeroicFlight {
            self.stance.locomotion.position = self.controller.position;
            self.stance.locomotion.velocity = self.controller.velocity;
            self.stance.locomotion.mode = LocomotionMode::Grounded {
                sprinting: false,
                crouched: false,
            };
            self.stance.tick_120hz(VoyagerStanceInput {
                lean_axis: 0.0,
                ground_normal: Vec3::Y,
                ..VoyagerStanceInput::default()
            });
            self.stance.locomotion.position = self.controller.position;
            self.stance.locomotion.velocity = self.controller.velocity;
            VoyagerStanceModifiers {
                eye_height_m: self.stance.standing_eye_height_m,
                ..VoyagerStanceModifiers::default()
            }
        } else {
            // Sync position/velocity from controller unless a slide/vault/dash is actively driving.
            if !was_stance_override {
                self.stance.locomotion.position = self.controller.position;
                self.stance.locomotion.velocity = self.controller.velocity;
            }
            let yaw_rot = Quat::from_rotation_y(self.controller.yaw_rad);
            let world_move_dir =
                (yaw_rot * Vec3::X) * input.move_axis.x + (yaw_rot * Vec3::Z) * input.move_axis.y;

            let mods = self.stance.tick_120hz(VoyagerStanceInput {
                move_dir: world_move_dir,
                sprint_held: input.sprint_or_boost_held,
                crouch_pressed: crouch_edge,
                jump_pressed: action_jump,
                dash_pressed: action_dash,
                lean_axis: input.lean_axis,
                lean_clearance_left: input.lean_clearance_left,
                lean_clearance_right: input.lean_clearance_right,
                ground_normal: input.ground_normal,
                vault_probe: input.vault_probe,
            });

            // When sliding, vaulting, or dashing, feed stance kinematics back into the controller.
            match self.stance.locomotion.mode {
                LocomotionMode::Traversing { .. } => {
                    self.controller.position = self.stance.locomotion.position;
                    self.controller.velocity = self.stance.locomotion.velocity;
                }
                LocomotionMode::Sliding { .. } | LocomotionMode::Dashing { .. } => {
                    self.controller.velocity.x = self.stance.locomotion.velocity.x;
                    self.controller.velocity.z = self.stance.locomotion.velocity.z;
                }
                LocomotionMode::Grounded { .. } | LocomotionMode::LadderClimbing { .. } => {
                    if was_stance_override {
                        // Just finished a vault/slide/dash: land cleanly at stance position.
                        self.controller.position = self.stance.locomotion.position;
                    } else {
                        self.stance.locomotion.position = self.controller.position;
                        self.stance.locomotion.velocity = self.controller.velocity;
                    }
                }
            }
            mods
        };

        // Couple stance eye height directly into the controller's perspective rig.
        self.controller.perspective_rig.eye_height_z = stance_modifiers.eye_height_m;

        // 5. Assemble pre-recoil camera transform with coupled eye height, lean roll, and lean offset.
        let mut camera = self.compose_camera_transform(
            controller_out.arm_length_m,
            controller_out.shoulder_offset_m,
            controller_out.fps_ik_weight,
            &controller_out.arm_pose,
            &stance_modifiers,
        );

        // 6. Step VoyagerWeaponController with coupled stance modifiers.
        let weapon_events = self.weapon.tick_120hz(VoyagerWeaponInput {
            trigger_held,
            ads_held,
            reload_pressed: action_reload,
            cycle_fire_mode_pressed: input.cycle_fire_mode,
            stance_modifiers,
        });

        // 7. Feed fired shots into HyperFpsArmSolver, camera pitch/yaw recoil, and live ballistics.
        let blended_params = self.controller.transition.sample();
        let min_pitch = blended_params.pitch_min_deg.to_radians();
        let max_pitch = blended_params.pitch_max_deg.to_radians();
        let mut recoil_applied = false;

        for ev in &weapon_events {
            if let VoyagerWeaponEvent::Fired {
                shot_sequence,
                recoil_kick_deg,
                spread_deg,
                ..
            } = *ev
            {
                // Spawn projectile(s) along the exact pre-recoil camera aim ray.
                let origin = VoyagerShotOrigin {
                    shooter_id: self.shooter_id,
                    muzzle_position: camera.position + camera.forward * 0.35,
                    aim_direction: camera.forward,
                    tick: self.sim_tick,
                };
                let spawned = self.ballistics.spawn_shot_projectiles(
                    &self.weapon.spec,
                    origin,
                    shot_sequence,
                    spread_deg,
                );
                self.active_projectiles.extend(spawned);

                // Feed recoil kick directly into HyperFpsArmSolver and camera pitch/yaw.
                let kick_strength = (recoil_kick_deg.length() / 1.5).clamp(0.25, 3.0);
                self.controller.arm_solver.notify_shot(kick_strength);
                self.controller.yaw_rad += recoil_kick_deg.x.to_radians();
                self.controller.pitch_rad = (self.controller.pitch_rad
                    + recoil_kick_deg.y.to_radians())
                .clamp(min_pitch, max_pitch);
                recoil_applied = true;
            }
        }

        if recoil_applied {
            camera = self.compose_camera_transform(
                controller_out.arm_length_m,
                controller_out.shoulder_offset_m,
                controller_out.fps_ik_weight,
                &controller_out.arm_pose,
                &stance_modifiers,
            );
        }

        // 8. Step live ballistic projectiles against obstacles and targets.
        let mut ballistic_events = Vec::new();
        let mut hit_confirmations = Vec::new();
        if !self.active_projectiles.is_empty() {
            for proj in &mut self.active_projectiles {
                let evs = self.ballistics.step_projectile_120hz(
                    self.sim_tick,
                    proj,
                    &self.obstacles,
                    &mut self.targets,
                );
                for ev in evs {
                    if let BallisticEvent::TargetHit {
                        target_id,
                        hit_zone,
                        surface,
                        point,
                        damage,
                        feedback,
                        ..
                    } = &ev
                    {
                        hit_confirmations.push(VoyagerHitConfirmation {
                            shooter_id: proj.owner_id,
                            confirmed_tick: self.sim_tick,
                            target_id: *target_id,
                            hit_zone: *hit_zone,
                            surface: *surface,
                            damage: *damage,
                            distance_m: (*point - camera.position).length(),
                            world_point: *point,
                            feedback: feedback.clone(),
                        });
                    }
                    ballistic_events.push(ev);
                }
            }
            self.active_projectiles.retain(|p| p.alive);
        }

        if !self.targets.is_empty() {
            self.hitbox_history
                .record_tick_slice(self.sim_tick, &self.targets);
        }

        // 9. Compute wide-angle 1P FOV & subtle fisheye lens parameters per active optic & mode.
        let lens = self.compute_lens_output(
            controller_out.fov_deg,
            controller_out.fps_ik_weight,
            controller_out.flight_telemetry.airspeed_mps,
        );

        let effective_sway_scale = self.weapon.current_sway_scale(&stance_modifiers);
        let effective_spread_deg = self.weapon.current_spread_deg(&stance_modifiers);
        let active_projectile_count = self.active_projectiles.len();
        let state_digest = if self.compute_state_digest_per_tick {
            self.state_digest()
        } else {
            0
        };

        SandboxFrameOutput {
            tick: self.sim_tick,
            mode: controller_out.mode,
            camera,
            lens,
            arm_length_m: controller_out.arm_length_m,
            shoulder_offset_m: controller_out.shoulder_offset_m,
            fps_ik_weight: controller_out.fps_ik_weight,
            arm_pose: controller_out.arm_pose,
            body_visibility: controller_out.body_visibility,
            stance_modifiers,
            effective_sway_scale,
            effective_spread_deg,
            ads_alpha: self.weapon.ads_alpha,
            weapon_events,
            ballistic_events,
            hit_confirmations,
            routed_actions: input.actions,
            flight_telemetry: controller_out.flight_telemetry,
            active_projectile_count,
            state_digest,
        }
    }

    /// Computes a canonical FNV-1a 64-bit state digest over the entire sandbox simulation state.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = FnvHasher::new();
        h.write_u64(self.sim_tick);
        h.write_u64(self.shooter_id);

        // UnifiedPlayerController state
        h.write_u8(self.controller.mode as u8);
        h.write_u8(self.controller.previous_ground_mode as u8);
        h.write_u8(u8::from(self.controller.grounded));
        h.write_u8(self.controller.shoulder_side as u8);
        h.write_u64(self.controller.tick_count);
        h.write_vec3(self.controller.position);
        h.write_vec3(self.controller.velocity);
        h.write_f32(self.controller.yaw_rad);
        h.write_f32(self.controller.pitch_rad);
        h.write_f32(self.controller.roll_rad);
        h.write_u8(self.controller.transition.from_mode as u8);
        h.write_u8(self.controller.transition.to_mode as u8);
        h.write_f32(self.controller.transition.elapsed_s);
        h.write_f32(self.controller.flight.energy);
        h.write_u8(u8::from(self.controller.flight.stalling));
        h.write_f32(self.controller.flight.elapsed_time_s);
        h.write_f32(self.controller.arm_solver.aim_amount);
        h.write_f32(self.controller.arm_solver.shoulder_alpha);
        h.write_vec3(self.controller.arm_solver.recoil_translation.value);

        // Weapon, stance, and ballistic state
        h.write_u64(self.weapon.state_hash());
        h.write_u64(self.stance.state_hash());
        h.write_u64(self.ballistics.next_projectile_id);

        h.write_u64(self.active_projectiles.len() as u64);
        for p in &self.active_projectiles {
            h.write_u64(p.id);
            h.write_vec3(p.position);
            h.write_vec3(p.velocity);
            h.write_f32(p.penetration_energy);
            h.write_f32(p.age);
            h.write_u8(u8::from(p.alive));
        }

        h.write_u64(self.targets.len() as u64);
        for t in &self.targets {
            h.write_u64(t.entity_id);
            h.write_vec3(t.center);
            h.write_f32(t.health);
        }

        h.finish()
    }

    fn compose_camera_transform(
        &self,
        arm_length_m: f32,
        signed_shoulder_offset: f32,
        fps_ik_weight: f32,
        arm_pose: &HyperFpsPoseOutput,
        stance: &VoyagerStanceModifiers,
    ) -> CameraTransform {
        let lean_roll_rad = if self.controller.mode == CameraMode::HeroicFlight {
            0.0
        } else {
            stance.camera_roll_deg.to_radians()
        };
        let total_roll = self.controller.roll_rad + lean_roll_rad;
        let rotation = Quat::from_euler(
            EulerRot::YXZ,
            self.controller.yaw_rad,
            -self.controller.pitch_rad,
            total_roll,
        );
        let forward = rotation * Vec3::Z;
        let right = rotation * Vec3::X;
        let up = rotation * Vec3::Y;

        let eye_pivot = self.controller.position + Vec3::new(0.0, stance.eye_height_m, 0.0);
        let lean_lateral = if self.controller.mode == CameraMode::HeroicFlight {
            0.0
        } else {
            stance.lateral_offset_m
        };
        let fps_cam_local = arm_pose.camera_offset * fps_ik_weight;
        let fps_cam_world =
            right * fps_cam_local.x + up * fps_cam_local.y + forward * fps_cam_local.z;

        let position = eye_pivot - forward * arm_length_m
            + right * (signed_shoulder_offset + lean_lateral)
            + fps_cam_world;

        CameraTransform {
            position,
            rotation,
            forward,
            right,
            up,
        }
    }

    fn compute_lens_output(
        &self,
        controller_fov_deg: f32,
        fps_ik_weight: f32,
        airspeed_mps: f32,
    ) -> LensOpticalOutput {
        let ads = self.weapon.ads_alpha.clamp(0.0, 1.0);
        let optic_profile = self.weapon.optic.profile();
        let full_ads_mag = optic_profile.magnification.max(1.0);
        let full_ads_fov = optic_profile.base_ads_fov_deg / full_ads_mag;

        // Wide-angle 1P hipfire FOV zooms smoothly down to the equipped optic's ADS FOV.
        let fps_fov = lerp_f32(self.wide_1p_hip_fov_deg, full_ads_fov, ads);
        // Non-FPS modes use controller's blended FOV with a mild 3P over-the-shoulder ADS zoom.
        let non_fps_fov = if self.controller.mode == CameraMode::Hyper3P {
            lerp_f32(controller_fov_deg, controller_fov_deg * 0.85, ads)
        } else {
            controller_fov_deg
        };
        let effective_fov_deg = lerp_f32(non_fps_fov, fps_fov, fps_ik_weight);

        // Wide-angle 1P fisheye distortion scales down cleanly as optic magnification zooms in,
        // and restores smoothly on hipfire.
        let ads_fisheye_target = self.wide_1p_fisheye_strength / (full_ads_mag * full_ads_mag);
        let fps_fisheye = lerp_f32(self.wide_1p_fisheye_strength, ads_fisheye_target, ads);
        let flight_fisheye = if self.controller.mode == CameraMode::HeroicFlight {
            (airspeed_mps / 60.0).clamp(0.0, 1.0) * FLIGHT_WIDE_ANGLE_FISHEYE_STRENGTH
        } else {
            0.0
        };
        let fisheye_distortion = lerp_f32(flight_fisheye, fps_fisheye, fps_ik_weight);

        let magnification = lerp_f32(1.0, self.weapon.current_magnification(), fps_ik_weight);
        let scope_peripheral_distortion = self.weapon.peripheral_distortion_hint() * fps_ik_weight;
        let dual_render_pip_active =
            fps_ik_weight >= 0.5 && self.weapon.optic.is_dual_render_active(ads);
        let sensitivity_multiplier = lerp_f32(
            1.0,
            self.weapon.optic.sensitivity_multiplier(ads),
            fps_ik_weight,
        );

        LensOpticalOutput {
            effective_fov_deg,
            fisheye_distortion,
            scope_peripheral_distortion,
            magnification,
            dual_render_pip_active,
            sensitivity_multiplier,
        }
    }
}

const fn default_true() -> bool {
    true
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

/// Minimal deterministic FNV-1a 64-bit hasher for canonical state digests.
struct FnvHasher(u64);

impl FnvHasher {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    #[inline]
    const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_f32(&mut self, v: f32) {
        let canonical = if v == 0.0 { 0.0_f32 } else { v };
        self.write_bytes(&canonical.to_bits().to_le_bytes());
    }

    #[inline]
    fn write_vec3(&mut self, v: Vec3) {
        self.write_f32(v.x);
        self.write_f32(v.y);
        self.write_f32(v.z);
    }

    #[inline]
    const fn finish(&self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::ballistics::{HitZone, SurfaceMaterial};
    use crate::locomotion::VaultKind;

    #[test]
    fn seamless_3p_to_voyager_fps_combat_to_flight_to_3p_continuous_momentum() {
        let mut session =
            UnifiedSandboxSession::new(CameraMode::Hyper3P, VoyagerWeaponArchetype::Carbine, 90);
        // Start elevated with forward velocity so transitions across all 3 modes preserve momentum.
        session.controller.position = Vec3::new(0.0, 30.0, 0.0);
        session.controller.velocity = Vec3::new(0.0, 0.0, 10.0);
        session.controller.grounded = false;

        // Place a target 22m ahead along +Z at eye height.
        session.add_target(BallisticTarget {
            entity_id: 77,
            center: Vec3::new(0.0, 30.0 + 1.65, 22.0),
            radius: 1.5,
            hit_zone: HitZone::Torso,
            surface: SurfaceMaterial::Flesh,
            health: 100.0,
        });

        let mut prev_vel = session.controller.velocity;
        let mut hit_confirmed = false;
        let mut fired_shot = false;
        let mut saw_fps = false;
        let mut saw_flight = false;
        let mut saw_return_3p = false;

        for tick in 0..180_u32 {
            let mut input = SandboxInput {
                move_axis: Vec2::new(0.0, 0.8),
                ..SandboxInput::default()
            };

            // Keep Y steady before flight so target stays aligned with aim ray during FPS combat.
            if tick < 70 {
                session.controller.position.y = 30.0;
                session.controller.velocity.y = 0.0;
                prev_vel.y = 0.0;
            }

            match tick {
                5 => input.actions.push(GameplayAction::TogglePerspective), // Hyper3P -> VoyagerFPS
                10..=50 => {
                    input.secondary_fire_held = true;
                    if tick == 42 {
                        input.primary_fire_held = true;
                    }
                }
                75 => input.actions.push(GameplayAction::ToggleFlight), // VoyagerFPS -> HeroicFlight
                76..=125 => {
                    input.sprint_or_boost_held = true;
                    input.vertical_axis = 0.3;
                }
                130 => input.actions.push(GameplayAction::ToggleFlight), // HeroicFlight -> VoyagerFPS
                145 => input.actions.push(GameplayAction::TogglePerspective), // VoyagerFPS -> Hyper3P
                _ => {}
            }

            let out = session.step_120hz(input);

            assert!(
                session.controller.position.is_finite(),
                "position NaN at tick {tick}"
            );
            assert!(
                session.controller.velocity.is_finite(),
                "velocity NaN at tick {tick}"
            );
            assert!(
                out.camera.position.is_finite(),
                "camera pos NaN at tick {tick}"
            );
            assert!(
                out.camera.rotation.is_finite(),
                "camera rot NaN at tick {tick}"
            );
            assert!(
                out.lens.effective_fov_deg.is_finite(),
                "FOV NaN at tick {tick}"
            );
            assert!(
                out.lens.fisheye_distortion.is_finite(),
                "fisheye NaN at tick {tick}"
            );

            let dv = (session.controller.velocity - prev_vel).length();
            assert!(
                dv < 1.2,
                "momentum discontinuity at tick {tick} ({:?}): dv={dv}",
                out.mode
            );
            prev_vel = session.controller.velocity;

            if out.mode == CameraMode::VoyagerFPS && out.fps_ik_weight > 0.99 {
                saw_fps = true;
            }
            if out.mode == CameraMode::HeroicFlight {
                saw_flight = true;
            }
            if tick > 150 && out.mode == CameraMode::Hyper3P {
                saw_return_3p = true;
            }
            if out
                .weapon_events
                .iter()
                .any(|e| matches!(e, VoyagerWeaponEvent::Fired { .. }))
            {
                fired_shot = true;
            }
            if !out.hit_confirmations.is_empty() {
                hit_confirmed = true;
            }
        }

        assert!(saw_fps, "must enter VoyagerFPS with full arm IK weight");
        assert!(fired_shot, "must fire weapon in VoyagerFPS");
        assert!(
            hit_confirmed,
            "ballistic projectile must confirm hit on target"
        );
        assert!(saw_flight, "must enter HeroicFlight");
        assert!(saw_return_3p, "must return cleanly to Hyper3P");
        assert!(
            session.targets[0].health < 100.0,
            "target health must decrease on hit"
        );
    }

    #[test]
    fn lean_slide_and_ads_firing_apply_stance_recoil_and_sway_modifiers() {
        // Baseline: standing still + ADS shot.
        let mut baseline =
            UnifiedSandboxSession::new(CameraMode::VoyagerFPS, VoyagerWeaponArchetype::Carbine, 60);
        for _ in 0..40 {
            baseline.step_120hz(SandboxInput {
                secondary_fire_held: true,
                ..SandboxInput::default()
            });
        }
        let base_fire = baseline.step_120hz(SandboxInput {
            secondary_fire_held: true,
            primary_fire_held: true,
            ..SandboxInput::default()
        });
        let base_kick = base_fire
            .weapon_events
            .iter()
            .find_map(|e| match e {
                VoyagerWeaponEvent::Fired {
                    recoil_kick_deg, ..
                } => Some(recoil_kick_deg.y),
                _ => None,
            })
            .expect("baseline shot must fire");

        // Tactical lean + sprint-to-slide + ADS shot.
        let mut tactical =
            UnifiedSandboxSession::new(CameraMode::VoyagerFPS, VoyagerWeaponArchetype::Carbine, 60);
        // Sprint + lean right + hold ADS for 40 ticks.
        for _ in 0..40 {
            tactical.step_120hz(SandboxInput {
                move_axis: Vec2::new(0.0, 1.0),
                sprint_or_boost_held: true,
                secondary_fire_held: true,
                lean_axis: 0.85,
                ..SandboxInput::default()
            });
        }
        // Trigger sprint-to-crouch slide and fire while leaning & sliding.
        let slide_fire = tactical.step_120hz(SandboxInput {
            move_axis: Vec2::new(0.0, 1.0),
            crouch_held: true,
            secondary_fire_held: true,
            primary_fire_held: true,
            lean_axis: 0.85,
            actions: vec![GameplayAction::Crouch],
            ..SandboxInput::default()
        });
        assert!(
            matches!(
                tactical.stance.locomotion.mode,
                LocomotionMode::Sliding { .. }
            ),
            "sprint + crouch must enter tactical slide"
        );
        let slide_kick = slide_fire
            .weapon_events
            .iter()
            .find_map(|e| match e {
                VoyagerWeaponEvent::Fired {
                    recoil_kick_deg, ..
                } => Some(recoil_kick_deg.y),
                _ => None,
            })
            .expect("sliding shot must fire");

        assert!(
            slide_fire.stance_modifiers.recoil_multiplier
                > base_fire.stance_modifiers.recoil_multiplier,
            "sliding + leaning must increase recoil multiplier"
        );
        assert!(
            slide_kick > base_kick,
            "sliding + leaning ADS shot recoil ({slide_kick}) must exceed standing ADS recoil ({base_kick})"
        );
        assert!(
            slide_fire.effective_sway_scale > base_fire.effective_sway_scale,
            "sliding + leaning sway scale must exceed standing sway scale"
        );
        assert!(
            slide_fire.stance_modifiers.camera_roll_deg > 5.0
                && slide_fire.stance_modifiers.lateral_offset_m > 0.15,
            "right lean must tilt camera roll and apply lateral offset"
        );
    }

    #[test]
    fn wide_angle_1p_fov_and_fisheye_scale_down_on_magnified_optics_and_restore_on_hipfire() {
        let mut session = UnifiedSandboxSession::new(
            CameraMode::VoyagerFPS,
            VoyagerWeaponArchetype::MarksmanRifle,
            40,
        );

        // 1. Hipfire in VoyagerFPS: wide-angle FOV (104 deg) + subtle fisheye distortion.
        let hip_out = session.step_120hz(SandboxInput::default());
        assert!(
            (hip_out.lens.effective_fov_deg - WIDE_ANGLE_1P_HIP_FOV_DEG).abs() < 1e-3,
            "expected wide-angle 1P hip FOV {}, got {}",
            WIDE_ANGLE_1P_HIP_FOV_DEG,
            hip_out.lens.effective_fov_deg
        );
        assert!(
            (hip_out.lens.fisheye_distortion - WIDE_ANGLE_1P_FISHEYE_STRENGTH).abs() < 1e-4,
            "expected hipfire fisheye {}, got {}",
            WIDE_ANGLE_1P_FISHEYE_STRENGTH,
            hip_out.lens.fisheye_distortion
        );

        // 2. Zoom into Acog4x: FOV narrows to 18 deg, fisheye scales down strongly, PiP activates.
        session.set_optic(VoyagerOpticSpec::Acog4x);
        let mut acog_out = hip_out.clone();
        for _ in 0..60 {
            acog_out = session.step_120hz(SandboxInput {
                secondary_fire_held: true,
                ..SandboxInput::default()
            });
        }
        assert!((acog_out.ads_alpha - 1.0).abs() < 1e-4);
        assert!(
            (acog_out.lens.effective_fov_deg - 18.0).abs() < 0.05,
            "Acog4x full ADS FOV must be 18 deg, got {}",
            acog_out.lens.effective_fov_deg
        );
        assert!(
            acog_out.lens.fisheye_distortion < hip_out.lens.fisheye_distortion * 0.15,
            "Acog4x fisheye ({}) must scale down cleanly from hipfire ({})",
            acog_out.lens.fisheye_distortion,
            hip_out.lens.fisheye_distortion
        );
        assert!(acog_out.lens.dual_render_pip_active);

        // 3. Switch to Variable6x while ADS: FOV narrows further to 12 deg, fisheye scales down even further.
        session.set_optic(VoyagerOpticSpec::Variable6x);
        let var6_out = session.step_120hz(SandboxInput {
            secondary_fire_held: true,
            ..SandboxInput::default()
        });
        assert!(
            (var6_out.lens.effective_fov_deg - 12.0).abs() < 0.05,
            "Variable6x full ADS FOV must be 12 deg, got {}",
            var6_out.lens.effective_fov_deg
        );
        assert!(
            var6_out.lens.fisheye_distortion < acog_out.lens.fisheye_distortion,
            "Variable6x fisheye ({}) must be smaller than Acog4x ({})",
            var6_out.lens.fisheye_distortion,
            acog_out.lens.fisheye_distortion
        );

        // 4. Release ADS -> restores wide-angle 1P hipfire FOV and fisheye distortion.
        let mut restored = var6_out;
        for _ in 0..60 {
            restored = session.step_120hz(SandboxInput::default());
        }
        assert!(restored.ads_alpha.abs() < 1e-4);
        assert!((restored.lens.effective_fov_deg - WIDE_ANGLE_1P_HIP_FOV_DEG).abs() < 1e-3);
        assert!((restored.lens.fisheye_distortion - WIDE_ANGLE_1P_FISHEYE_STRENGTH).abs() < 1e-4);
        assert!(!restored.lens.dual_render_pip_active);
    }

    #[test]
    fn bit_exact_120hz_determinism_across_600_tick_multi_mode_combat_and_flight() {
        let make_session = || {
            let mut s = UnifiedSandboxSession::new(
                CameraMode::Hyper3P,
                VoyagerWeaponArchetype::Carbine,
                120,
            );
            s.add_target(BallisticTarget {
                entity_id: 101,
                center: Vec3::new(0.0, 1.65, 28.0),
                radius: 0.75,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 200.0,
            });
            s
        };

        let mut a = make_session();
        let mut b = make_session();

        for tick in 0..600_u32 {
            let mut actions = Vec::new();
            match tick {
                30 => actions.push(GameplayAction::TogglePerspective), // 3P -> 1P
                150 => actions.push(GameplayAction::Reload),
                240 => actions.push(GameplayAction::ToggleFlight), // 1P -> Flight
                420 => actions.push(GameplayAction::ToggleFlight), // Flight -> 1P
                500 => actions.push(GameplayAction::TogglePerspective), // 1P -> 3P
                540 => actions.push(GameplayAction::Jump),
                _ => {}
            }

            let input = SandboxInput {
                move_axis: Vec2::new(
                    if (260..340).contains(&tick) {
                        0.65
                    } else {
                        0.0
                    },
                    if tick < 480 { 0.9 } else { 0.4 },
                ),
                vertical_axis: if (240..300).contains(&tick) { 0.5 } else { 0.0 },
                look_delta: Vec2::new(
                    if tick % 120 < 60 { 0.002 } else { -0.002 },
                    if tick % 90 < 45 { 0.001 } else { -0.001 },
                ),
                primary_fire_held: (60..140).contains(&tick),
                secondary_fire_held: (45..145).contains(&tick),
                sprint_or_boost_held: (250..320).contains(&tick),
                crouch_held: (440..470).contains(&tick),
                lean_axis: if (70..130).contains(&tick) { -0.6 } else { 0.0 },
                actions,
                ..SandboxInput::default()
            };

            let out_a = a.step_120hz(input.clone());
            let out_b = b.step_120hz(input);
            assert_eq!(out_a, out_b, "frame output diverged at tick {tick}");
            assert_eq!(
                out_a.state_digest, out_b.state_digest,
                "state digest diverged at tick {tick}"
            );
        }

        assert_eq!(a, b);
        assert_eq!(a.state_digest(), b.state_digest());
        assert_eq!(a.sim_tick, 600);
        assert_eq!(a.replay_log.len(), 600);

        // Replaying the recorded input log on a third fresh session reproduces the exact digest.
        let mut c = make_session();
        c.set_replay_recording(false);
        let _ = c.replay_inputs(&a.replay_log);
        assert_eq!(c.state_digest(), a.state_digest());
    }

    #[test]
    fn recoil_feeds_arm_solver_and_camera_and_reload_blocks_false_kick() {
        let mut session = UnifiedSandboxSession::new(
            CameraMode::VoyagerFPS,
            VoyagerWeaponArchetype::MarksmanRifle,
            30,
        );
        let initial_pitch = session.controller.pitch_rad;

        // Fire 1 shot via GameplayAction::PrimaryFire.
        let shot_out = session.step_120hz(SandboxInput {
            actions: vec![GameplayAction::PrimaryFire],
            ..SandboxInput::default()
        });
        assert!(
            shot_out
                .weapon_events
                .iter()
                .any(|e| matches!(e, VoyagerWeaponEvent::Fired { .. }))
        );
        assert!(
            session.controller.pitch_rad > initial_pitch,
            "weapon recoil kick must pitch camera upward"
        );
        assert!(
            session
                .controller
                .arm_solver
                .recoil_translation
                .velocity
                .length()
                > 0.0
                || session
                    .controller
                    .arm_solver
                    .recoil_translation
                    .value
                    .length()
                    > 0.0,
            "weapon recoil kick must excite HyperFpsArmSolver"
        );

        // Start tactical reload and attempt to fire during reload: must NOT spawn projectiles or kick camera.
        let reload_start = session.step_120hz(SandboxInput {
            actions: vec![GameplayAction::Reload],
            ..SandboxInput::default()
        });
        assert!(
            reload_start
                .weapon_events
                .iter()
                .any(|e| matches!(e, VoyagerWeaponEvent::ReloadStarted { tactical: true, .. }))
        );

        let pitch_during_reload = session.controller.pitch_rad;
        let projectiles_before = session.active_projectiles.len();
        let blocked_fire = session.step_120hz(SandboxInput {
            primary_fire_held: true,
            actions: vec![GameplayAction::PrimaryFire],
            ..SandboxInput::default()
        });
        assert!(
            !blocked_fire
                .weapon_events
                .iter()
                .any(|e| matches!(e, VoyagerWeaponEvent::Fired { .. })),
            "firing must be blocked during reload"
        );
        assert!((session.controller.pitch_rad - pitch_during_reload).abs() < 1e-6);
        assert!(session.active_projectiles.len() <= projectiles_before);
    }

    #[test]
    fn vault_traversal_and_obstacle_penetration_integrate_cleanly() {
        let mut session = UnifiedSandboxSession::new(
            CameraMode::VoyagerFPS,
            VoyagerWeaponArchetype::MarksmanRifle,
            20,
        );
        // Wood cover wall at z = 6m, target behind it at z = 14m.
        session.add_obstacle(BallisticObstacle {
            center: Vec3::new(0.0, 1.65, 6.0),
            normal: Vec3::NEG_Z,
            face_radius: 4.0,
            thickness: 0.25,
            material: SurfaceMaterial::Wood,
        });
        session.add_target(BallisticTarget {
            entity_id: 202,
            center: Vec3::new(0.0, 1.65, 14.0),
            radius: 0.8,
            hit_zone: HitZone::Torso,
            surface: SurfaceMaterial::Flesh,
            health: 100.0,
        });

        // Fire through wood cover and step until target hit confirms.
        let mut saw_penetration = false;
        let mut saw_hit = false;
        for tick in 0..10_u32 {
            let out = session.step_120hz(SandboxInput {
                primary_fire_held: tick == 0,
                ..SandboxInput::default()
            });
            if out.ballistic_events.iter().any(|e| {
                matches!(
                    e,
                    BallisticEvent::Penetrated {
                        material: SurfaceMaterial::Wood,
                        ..
                    }
                )
            }) {
                saw_penetration = true;
            }
            if !out.hit_confirmations.is_empty() {
                saw_hit = true;
            }
        }
        assert!(
            saw_penetration,
            "rifle round must penetrate thin wood cover"
        );
        assert!(
            saw_hit,
            "penetrating round must hit target behind wood cover"
        );

        // Trigger a low-obstacle hurdle/vault and verify player lands on target ledge.
        let probe = TraversalProbe {
            obstacle_height: 0.90,
            obstacle_depth: 0.50,
            target_ledge_pos: Vec3::new(0.0, 0.90, 5.0),
            has_top_clearance: true,
        };
        session.step_120hz(SandboxInput {
            vault_probe: Some(probe),
            ..SandboxInput::default()
        });
        assert_eq!(session.stance.last_vault_kind, Some(VaultKind::Hurdle));

        for _ in 0..70 {
            session.step_120hz(SandboxInput::default());
        }
        assert!(
            (session.controller.position - Vec3::new(0.0, 0.90, 5.0)).length() < 0.05,
            "player must complete vault onto target ledge, got {:?}",
            session.controller.position
        );
    }

    #[test]
    fn high_throughput_12000_tick_benchmark_exceeds_10000_ticks_per_second() {
        let mut session = UnifiedSandboxSession::new(
            CameraMode::VoyagerFPS,
            VoyagerWeaponArchetype::Carbine,
            600,
        );
        // Disable replay log recording for the steady-state zero-alloc throughput loop.
        session.set_replay_recording(false);

        let ticks: u64 = 12_000;
        let start = Instant::now();
        let mut last_digest = 0_u64;

        for tick in 0..ticks {
            let input = SandboxInput {
                move_axis: Vec2::new(0.25, 0.9),
                look_delta: Vec2::new(0.001, 0.0),
                secondary_fire_held: (tick % 240) < 120,
                sprint_or_boost_held: (tick % 240) >= 120,
                lean_axis: if (tick % 120) < 60 { 0.4 } else { -0.4 },
                ..SandboxInput::default()
            };
            let out = session.step_120hz(input);
            last_digest = out.state_digest;
        }

        let elapsed = start.elapsed();
        let ticks_per_sec = (ticks as f64) / elapsed.as_secs_f64().max(1e-9);
        assert_ne!(last_digest, 0);
        assert_eq!(session.sim_tick, ticks);
        assert!(
            ticks_per_sec >= 10_000.0,
            "expected >= 10,000 ticks/s, measured {ticks_per_sec:.1} ticks/s ({elapsed:?})"
        );
        println!(
            "unified_sandbox throughput: {ticks_per_sec:.0} ticks/s ({ticks} ticks in {elapsed:?}, digest=0x{last_digest:016x})"
        );
    }

    #[test]
    fn lazy_state_digest_and_reused_hitbox_history_match_eager_session_bit_for_bit() {
        let mut eager = UnifiedSandboxSession::new(
            CameraMode::VoyagerFPS,
            VoyagerWeaponArchetype::Carbine,
            120,
        );
        let mut lazy = UnifiedSandboxSession::new(
            CameraMode::VoyagerFPS,
            VoyagerWeaponArchetype::Carbine,
            120,
        );
        eager.set_replay_recording(false);
        lazy.set_replay_recording(false);
        lazy.set_per_tick_state_digest(false);

        for i in 0..8u64 {
            let tgt = BallisticTarget {
                entity_id: 500 + i,
                center: Vec3::new((i as f32) * 1.2, 1.65, 25.0),
                radius: 0.4,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 100.0,
            };
            eager.add_target(tgt);
            lazy.add_target(tgt);
        }

        for tick in 0..120u32 {
            let input = SandboxInput {
                move_axis: Vec2::new(0.1, 0.5),
                primary_fire_held: tick % 15 == 0,
                secondary_fire_held: true,
                ..SandboxInput::default()
            };
            let out_e = eager.step_120hz(input.clone());
            let out_l = lazy.step_120hz(input);
            assert_ne!(out_e.state_digest, 0);
            assert_eq!(out_l.state_digest, 0);
        }

        assert_eq!(lazy.state_digest(), eager.state_digest());
        assert_eq!(lazy.hitbox_history.len(), 32);
    }
}
