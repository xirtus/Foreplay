//! Clean-room, schema-first Rust port of the `HyperFPS` procedural first-person rig & arm solver.
//!
//! Mirrors the public schemas and motion semantics of `Plugins/HyperFPS`:
//! - `FHyperFPSInputState` -> [`HyperFpsInputState`]
//! - `FHyperFPSMotionSettings` -> [`HyperFpsMotionSettings`]
//! - `FHyperFPSMotionProfile` -> [`HyperFpsMotionProfile`]
//! - `FHyperFPSMotionResponse` -> [`SpringDamper3`]
//! - `HyperFPSArmSolver` -> [`HyperFpsArmSolver`]
//!
//! Units are converted explicitly from Unreal centimeters (`cm`) to Foreplay meters (`m`)
//! at schema load, while angles remain in degrees (`deg`). Inventory, ammo, firing,
//! locomotion, and camera authority remain with the host (`foreplay-sim` / `foreplay-physics`).
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::f32::consts::TAU;

use bevy_ecs::prelude::Component;
use bevy_math::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// Canonical Hyper simulation frequency in Hz (exact match to `foreplay-sim` `DEFAULT_SIM_HZ`).
pub const HYPER_FPS_SIM_HZ: u32 = 120;

/// Canonical fixed step duration in seconds (`1.0 / 120.0`).
pub const HYPER_FPS_DT: f32 = 1.0 / (HYPER_FPS_SIM_HZ as f32);

/// Active shoulder side for first-person/over-the-shoulder offset symmetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShoulderSide {
    /// Right-handed / right-shoulder presentation (`+1.0`).
    #[default]
    Right,
    /// Left-handed / left-shoulder presentation (`-1.0`).
    Left,
}

impl ShoulderSide {
    /// Returns `+1.0` for [`Self::Right`] and `-1.0` for [`Self::Left`].
    #[must_use]
    pub const fn sign(self) -> f32 {
        match self {
            Self::Right => 1.0,
            Self::Left => -1.0,
        }
    }

    /// Returns the opposite shoulder side.
    #[must_use]
    pub const fn flipped(self) -> Self {
        match self {
            Self::Right => Self::Left,
            Self::Left => Self::Right,
        }
    }
}

/// Presentation-only input state consumed each tick by [`HyperFpsArmSolver`].
///
/// Mirrors `FHyperFPSInputState` (`Plugins/HyperFPS/HyperFPSTypes.h`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HyperFpsInputState {
    /// Character world/local velocity in meters per second (`m/s`).
    #[serde(with = "crate::serde_vec3")]
    pub velocity: Vec3,
    /// Per-tick look delta `(yaw_delta, pitch_delta)` in radians.
    #[serde(with = "crate::serde_vec2")]
    pub look_delta: Vec2,
    /// Whether the character is grounded.
    pub grounded: bool,
    /// Whether aim-down-sights (ADS) is held.
    pub aiming: bool,
    /// Whether sprint is active.
    pub sprinting: bool,
    /// Whether crouch is active.
    pub crouching: bool,
    /// Lateral lean factor in `[-1.0, 1.0]`.
    pub lean: f32,
    /// Overall first-person presentation blend weight in `[0.0, 1.0]`.
    pub presentation_weight: f32,
    /// External pose override weight in `[0.0, 1.0]`.
    pub external_pose_weight: f32,
    /// Primary hand IK weight in `[0.0, 1.0]`.
    pub primary_hand_weight: f32,
    /// Support hand IK weight in `[0.0, 1.0]`.
    pub support_hand_weight: f32,
}

impl Default for HyperFpsInputState {
    fn default() -> Self {
        Self {
            velocity: Vec3::ZERO,
            look_delta: Vec2::ZERO,
            grounded: true,
            aiming: false,
            sprinting: false,
            crouching: false,
            lean: 0.0,
            presentation_weight: 1.0,
            external_pose_weight: 0.0,
            primary_hand_weight: 1.0,
            support_hand_weight: 1.0,
        }
    }
}

/// Coefficients for a single native procedural motion spring layer.
///
/// Mirrors the native layer coefficient block in `FHyperFPSMotionSettings`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpringLayerCoeff {
    /// Natural angular frequency in Hz.
    pub frequency: f32,
    /// Damping ratio (`1.0` = critically damped, `< 1.0` = underdamped).
    pub damping: f32,
    /// Target response gain.
    pub target_response: f32,
    /// Output amplitude multiplier.
    pub amplitude: f32,
    /// Maximum magnitude clamp (meters for translation, degrees for rotation).
    pub max_offset: f32,
    /// Multiplier applied when fully aimed down sights (`aim_amount == 1.0`).
    pub aimed_scale: f32,
}

impl Default for SpringLayerCoeff {
    fn default() -> Self {
        Self {
            frequency: 10.0,
            damping: 0.85,
            target_response: 1.0,
            amplitude: 1.0,
            max_offset: 0.15,
            aimed_scale: 0.35,
        }
    }
}

/// Global procedural motion tuning for the HyperFPS rig.
///
/// Mirrors `FHyperFPSMotionSettings` (`Plugins/HyperFPS/HyperFPSMotionSettings.h`)
/// with UE centimeters converted to meters (`450 cm/s -> 4.5 m/s`, `650 cm/s -> 6.5 m/s`,
/// `360/440 cm -> 3.6/4.4 m`, `12/30 cm -> 0.12/0.30 m`, `30 cm / 60 deg` clamp).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HyperFpsMotionSettings {
    /// Look-sway translation/rotation gain.
    pub look_sway_gain: f32,
    /// Strafe/movement sway gain.
    pub move_sway_gain: f32,
    /// Sway multiplier while fully ADS.
    pub aimed_sway_scale: f32,
    /// Recoil shot strength multiplier.
    pub shot_strength: f32,
    /// Recoil spring recovery rate multiplier.
    pub shot_recovery: f32,
    /// Native sway spring layer coefficients.
    pub sway_layer: SpringLayerCoeff,
    /// Native stride/bob spring layer coefficients.
    pub bob_layer: SpringLayerCoeff,
    /// Native recoil spring layer coefficients.
    pub recoil_layer: SpringLayerCoeff,
    /// Reference walk speed in `m/s` (`450 cm/s`).
    pub walk_ref_speed_mps: f32,
    /// Reference sprint speed in `m/s` (`650 cm/s`).
    pub sprint_ref_speed_mps: f32,
    /// Reference walk stride length in `m` (`360 cm`).
    pub walk_stride_m: f32,
    /// Reference sprint stride length in `m` (`440 cm`).
    pub sprint_stride_m: f32,
    /// Fast stance/layer blend time in seconds (`0.15 s`).
    pub fast_blend_time_s: f32,
    /// Standard stance/layer blend time in seconds (`0.20 s`).
    pub standard_blend_time_s: f32,
    /// Additive locomotion bob amplitude in meters.
    pub additive_bob_amplitude_m: f32,
    /// Idle breathing frequency in Hz.
    pub breathing_frequency_hz: f32,
    /// Idle breathing amplitude in meters.
    pub breathing_amplitude_m: f32,
    /// ADS blend-in duration in seconds (`0.25 s` = `30 ticks` at 120 Hz).
    pub ads_in_time_s: f32,
    /// ADS blend-out duration in seconds (`0.25 s` = `30 ticks` at 120 Hz).
    pub ads_out_time_s: f32,
    /// Minimum eye distance in meters (`12 cm`).
    pub min_eye_distance_m: f32,
    /// Maximum eye distance in meters (`30 cm`).
    pub max_eye_distance_m: f32,
    /// Maximum procedural translation magnitude in meters (`30 cm`).
    pub max_translation_m: f32,
    /// Maximum procedural rotation magnitude in degrees (`60 deg`).
    pub max_rotation_deg: f32,
}

impl Default for HyperFpsMotionSettings {
    fn default() -> Self {
        Self {
            look_sway_gain: 0.04,
            move_sway_gain: 0.025,
            aimed_sway_scale: 0.25,
            shot_strength: 1.0,
            shot_recovery: 1.0,
            sway_layer: SpringLayerCoeff {
                frequency: 3.0,
                damping: 0.9,
                target_response: 1.0,
                amplitude: 1.0,
                max_offset: 0.08,
                aimed_scale: 0.25,
            },
            bob_layer: SpringLayerCoeff {
                frequency: 4.0,
                damping: 0.85,
                target_response: 1.0,
                amplitude: 1.0,
                max_offset: 0.06,
                aimed_scale: 0.20,
            },
            recoil_layer: SpringLayerCoeff {
                frequency: 4.5,
                damping: 0.82,
                target_response: 1.0,
                amplitude: 1.0,
                max_offset: 0.20,
                aimed_scale: 0.65,
            },
            walk_ref_speed_mps: 4.5,
            sprint_ref_speed_mps: 6.5,
            walk_stride_m: 3.6,
            sprint_stride_m: 4.4,
            fast_blend_time_s: 0.15,
            standard_blend_time_s: 0.20,
            additive_bob_amplitude_m: 0.014,
            breathing_frequency_hz: 0.28,
            breathing_amplitude_m: 0.0035,
            ads_in_time_s: 0.25,
            ads_out_time_s: 0.25,
            min_eye_distance_m: 0.12,
            max_eye_distance_m: 0.30,
            max_translation_m: 0.30,
            max_rotation_deg: 60.0,
        }
    }
}

/// Per-weapon / per-rig procedural motion profile.
///
/// Mirrors `FHyperFPSMotionProfile` (`Plugins/HyperFPS/HyperFPSProfiles.h`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HyperFpsMotionProfile {
    /// Interned profile identifier.
    pub id: u32,
    /// Human-readable profile name.
    pub name: String,
    /// Motion settings active for this profile.
    pub settings: HyperFpsMotionSettings,
    /// Weapon anchor offset in hipfire (camera space, meters; `+X` right, `+Y` up, `+Z` forward).
    #[serde(with = "crate::serde_vec3")]
    pub hip_offset: Vec3,
    /// Weapon sight anchor offset in full ADS (camera space, meters).
    #[serde(with = "crate::serde_vec3")]
    pub sight_anchor_offset: Vec3,
    /// Additive weapon offset while sprinting (meters).
    #[serde(with = "crate::serde_vec3")]
    pub sprint_offset: Vec3,
    /// Additive weapon rotation while sprinting (degrees: pitch, yaw, roll).
    #[serde(with = "crate::serde_vec3")]
    pub sprint_rotation_deg: Vec3,
    /// Additive weapon offset while crouching (meters).
    #[serde(with = "crate::serde_vec3")]
    pub crouch_offset: Vec3,
    /// Per-shot linear recoil kick impulse in camera space (meters/s).
    #[serde(with = "crate::serde_vec3")]
    pub recoil_kick_linear: Vec3,
    /// Per-shot angular recoil kick impulse in degrees/s `(pitch, yaw, roll)`.
    #[serde(with = "crate::serde_vec3")]
    pub recoil_kick_angular_deg: Vec3,
    /// Lateral camera/rig offset magnitude for shoulder swap (meters).
    pub shoulder_lateral_offset_m: f32,
    /// Upper arm bone length for two-bone IK (meters).
    pub upper_arm_len_m: f32,
    /// Forearm bone length for two-bone IK (meters).
    pub forearm_len_m: f32,
    /// Support hand grip offset relative to primary hand (meters).
    #[serde(with = "crate::serde_vec3")]
    pub support_grip_offset: Vec3,
}

impl Default for HyperFpsMotionProfile {
    fn default() -> Self {
        Self {
            id: 1,
            name: "HyperFPS_DefaultRifle".to_string(),
            settings: HyperFpsMotionSettings::default(),
            hip_offset: Vec3::new(0.14, -0.14, 0.28),
            sight_anchor_offset: Vec3::new(0.0, -0.04, 0.20),
            sprint_offset: Vec3::new(-0.04, -0.07, -0.03),
            sprint_rotation_deg: Vec3::new(-12.0, -22.0, 14.0),
            crouch_offset: Vec3::new(-0.02, -0.035, -0.01),
            recoil_kick_linear: Vec3::new(0.0, 0.08, -0.55),
            recoil_kick_angular_deg: Vec3::new(38.0, 6.0, -4.0),
            shoulder_lateral_offset_m: 0.14,
            upper_arm_len_m: 0.30,
            forearm_len_m: 0.28,
            support_grip_offset: Vec3::new(-0.03, -0.02, 0.24),
        }
    }
}

/// Deterministic 3D second-order spring-damper response.
///
/// Mirrors `FHyperFPSMotionResponse` (`Plugins/HyperFPS/HyperFPSMotionResponse.h`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SpringDamper3 {
    #[serde(with = "crate::serde_vec3")]
    pub value: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub velocity: Vec3,
}

impl SpringDamper3 {
    /// Injects an instantaneous velocity impulse (e.g., recoil kick or landing jolt).
    pub fn add_impulse(&mut self, impulse: Vec3) {
        if impulse.is_finite() {
            self.velocity += impulse;
        }
    }

    /// Advances the spring toward `target` by `dt` seconds using unconditionally stable
    /// implicit Euler integration.
    pub fn step(
        &mut self,
        target: Vec3,
        frequency_hz: f32,
        damping_ratio: f32,
        max_mag: f32,
        dt: f32,
    ) {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }
        let omega = frequency_hz.max(0.01) * TAU;
        let stiffness = omega * omega;
        let damping = 2.0 * damping_ratio.clamp(0.05, 4.0) * omega;

        let disp = self.value - target;
        let denom = 1.0 + damping * dt + stiffness * dt * dt;
        self.velocity = (self.velocity - stiffness * dt * disp) / denom;
        self.value += self.velocity * dt;

        let limit = max_mag.max(0.0);
        if limit > 0.0 {
            let len = self.value.length();
            if len > limit {
                self.value *= limit / len;
                self.velocity *= 0.5;
            }
        }
    }
}

/// Two-bone arm IK solution returned by [`HyperFpsArmSolver::solve_two_bone_arm`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArmIkSolution {
    #[serde(with = "crate::serde_vec3")]
    pub shoulder: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub elbow: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub wrist: Vec3,
    /// True if the requested wrist target exceeded max reach and was clamped.
    pub clamped_reach: bool,
}

/// Output pose computed by [`HyperFpsArmSolver`] on each simulation step.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HyperFpsPoseOutput {
    /// Final weapon position in camera space (meters).
    #[serde(with = "crate::serde_vec3")]
    pub weapon_offset: Vec3,
    /// Final weapon Euler rotation in degrees `(pitch, yaw, roll)`.
    #[serde(with = "crate::serde_vec3")]
    pub weapon_rotation_deg: Vec3,
    /// Procedural camera offset (shoulder lateral shift + subtle recoil/breathing, meters).
    #[serde(with = "crate::serde_vec3")]
    pub camera_offset: Vec3,
    /// Current ADS blend factor in `[0.0, 1.0]`.
    pub aim_amount: f32,
    /// Current shoulder blend factor in `[-1.0, 1.0]` (`-1.0` = Left, `+1.0` = Right).
    pub shoulder_alpha: f32,
    /// Solved primary arm two-bone IK chain.
    pub primary_arm: ArmIkSolution,
    /// Solved support arm two-bone IK chain.
    pub support_arm: ArmIkSolution,
}

/// Procedural HyperFPS arm & weapon motion solver (`HyperFPSArmSolver`).
///
/// Runs deterministically at 120 Hz (`step_fixed_120hz`), or subdivides variable `dt`
/// via [`Self::simulate`] into bounded substeps for frame-rate-independent convergence.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HyperFpsArmSolver {
    pub profile: HyperFpsMotionProfile,
    /// Active ADS blend factor `[0.0, 1.0]`.
    pub aim_amount: f32,
    /// Active sprint blend factor `[0.0, 1.0]`.
    pub sprint_alpha: f32,
    /// Active crouch blend factor `[0.0, 1.0]`.
    pub crouch_alpha: f32,
    /// Requested shoulder side.
    pub shoulder_side: ShoulderSide,
    /// Smoothly blended shoulder sign in `[-1.0, 1.0]`.
    pub shoulder_alpha: f32,
    /// Elapsed simulation time in seconds (for breathing oscillation).
    pub elapsed_time_s: f32,
    /// Accumulated locomotion stride phase in radians.
    pub stride_phase_rad: f32,
    /// Monotonic count of fixed 120 Hz ticks executed.
    pub tick_count: u64,
    /// Sway translation spring state.
    pub sway_translation: SpringDamper3,
    /// Sway rotation spring state (degrees).
    pub sway_rotation_deg: SpringDamper3,
    /// Locomotion bob / landing spring state.
    pub bob_translation: SpringDamper3,
    /// Recoil linear kick spring state.
    pub recoil_translation: SpringDamper3,
    /// Recoil angular kick spring state (degrees).
    pub recoil_rotation_deg: SpringDamper3,
}

impl Default for HyperFpsArmSolver {
    fn default() -> Self {
        Self::new(HyperFpsMotionProfile::default())
    }
}

impl HyperFpsArmSolver {
    /// Creates a new solver initialized to hipfire on the right shoulder.
    #[must_use]
    pub fn new(profile: HyperFpsMotionProfile) -> Self {
        Self {
            profile,
            aim_amount: 0.0,
            sprint_alpha: 0.0,
            crouch_alpha: 0.0,
            shoulder_side: ShoulderSide::Right,
            shoulder_alpha: ShoulderSide::Right.sign(),
            elapsed_time_s: 0.0,
            stride_phase_rad: 0.0,
            tick_count: 0,
            sway_translation: SpringDamper3::default(),
            sway_rotation_deg: SpringDamper3::default(),
            bob_translation: SpringDamper3::default(),
            recoil_translation: SpringDamper3::default(),
            recoil_rotation_deg: SpringDamper3::default(),
        }
    }

    /// Returns the current ADS blend factor `[0.0, 1.0]` (mirrors `UHyperFPSComponent::GetAimAmount`).
    #[must_use]
    pub const fn aim_amount(&self) -> f32 {
        self.aim_amount
    }

    /// Sets the target shoulder side (smoothly transitions over `fast_blend_time_s`).
    pub fn set_shoulder(&mut self, side: ShoulderSide) {
        self.shoulder_side = side;
    }

    /// Toggles between right and left shoulder presentation.
    pub fn toggle_shoulder(&mut self) -> ShoulderSide {
        self.shoulder_side = self.shoulder_side.flipped();
        self.shoulder_side
    }

    /// Injects a weapon-fire recoil impulse (mirrors `UHyperFPSComponent::NotifyShot`).
    pub fn notify_shot(&mut self, scale: f32) {
        let s = scale.max(0.0) * self.profile.settings.shot_strength;
        let ads_scale = lerp(
            1.0,
            self.profile.settings.recoil_layer.aimed_scale,
            self.aim_amount,
        );
        let mult = s * ads_scale;
        self.recoil_translation
            .add_impulse(self.profile.recoil_kick_linear * mult);
        self.recoil_rotation_deg
            .add_impulse(self.profile.recoil_kick_angular_deg * mult);
    }

    /// Injects a vertical landing impact impulse (mirrors `UHyperFPSComponent::NotifyLanding`).
    pub fn notify_landing(&mut self, impact_speed_mps: f32) {
        let clamped = impact_speed_mps.abs().min(12.0);
        self.bob_translation
            .add_impulse(Vec3::new(0.0, -0.045 * clamped, 0.0));
    }

    /// Advances the solver by exactly one canonical 120 Hz fixed tick.
    pub fn step_fixed_120hz(&mut self, input: &HyperFpsInputState) -> HyperFpsPoseOutput {
        self.tick_count = self.tick_count.saturating_add(1);
        self.step_substep(HYPER_FPS_DT, input)
    }

    /// Advances the solver by `dt` seconds, partitioning into deterministic substeps
    /// no larger than `HYPER_FPS_DT` (mirrors `UHyperFPSComponent::Simulate`).
    pub fn simulate(&mut self, dt: f32, input: &HyperFpsInputState) -> HyperFpsPoseOutput {
        if dt <= 0.0 || !dt.is_finite() {
            return self.sample_pose(input);
        }
        let substeps = ((dt / HYPER_FPS_DT).ceil() as u32).clamp(1, 32);
        let sub_dt = dt / (substeps as f32);
        let mut out = self.sample_pose(input);
        for _ in 0..substeps {
            out = self.step_substep(sub_dt, input);
        }
        out
    }

    fn step_substep(&mut self, dt: f32, input: &HyperFpsInputState) -> HyperFpsPoseOutput {
        let settings = &self.profile.settings;
        self.elapsed_time_s += dt;

        // 1. ADS blend (sprint suppresses ADS smoothly).
        let wants_ads = input.aiming && !input.sprinting;
        let ads_dur = if wants_ads {
            settings.ads_in_time_s.max(1e-4)
        } else {
            settings.ads_out_time_s.max(1e-4)
        };
        self.aim_amount = move_toward(
            self.aim_amount,
            if wants_ads { 1.0 } else { 0.0 },
            dt / ads_dur,
        );

        // 2. Sprint, crouch, and shoulder blends.
        let stance_rate = dt / settings.standard_blend_time_s.max(1e-4);
        let fast_rate = dt / settings.fast_blend_time_s.max(1e-4);
        let planar_speed = Vec2::new(input.velocity.x, input.velocity.z).length();
        let active_sprint = input.sprinting && input.grounded && planar_speed > 0.25;
        self.sprint_alpha = move_toward(
            self.sprint_alpha,
            if active_sprint { 1.0 } else { 0.0 },
            stance_rate,
        );
        self.crouch_alpha = move_toward(
            self.crouch_alpha,
            if input.crouching { 1.0 } else { 0.0 },
            stance_rate,
        );
        self.shoulder_alpha = move_toward(
            self.shoulder_alpha,
            self.shoulder_side.sign(),
            fast_rate * 2.0,
        );

        // 3. Stride phase integration.
        let stride_len = lerp(
            settings.walk_stride_m,
            settings.sprint_stride_m,
            self.sprint_alpha,
        )
        .max(0.5);
        if input.grounded && planar_speed > 0.05 {
            self.stride_phase_rad =
                (self.stride_phase_rad + (planar_speed / stride_len) * TAU * dt) % TAU;
        }

        // 4. Sway target from look delta + lateral movement.
        let sway_scale =
            lerp(1.0, settings.aimed_sway_scale, self.aim_amount) * settings.sway_layer.amplitude;
        let look_x = input.look_delta.x.clamp(-1.0, 1.0);
        let look_y = input.look_delta.y.clamp(-1.0, 1.0);
        let move_x = (input.velocity.x / settings.walk_ref_speed_mps.max(0.5)).clamp(-1.5, 1.5);
        let sway_target_pos = Vec3::new(
            (-look_x * settings.look_sway_gain - move_x * settings.move_sway_gain) * sway_scale,
            (-look_y * settings.look_sway_gain) * sway_scale,
            0.0,
        );
        let sway_target_rot = Vec3::new(
            (-look_y * 6.0) * sway_scale,
            (-look_x * 8.0) * sway_scale,
            (-move_x * 4.5 + input.lean.clamp(-1.0, 1.0) * 10.0) * sway_scale,
        );
        self.sway_translation.step(
            sway_target_pos,
            settings.sway_layer.frequency,
            settings.sway_layer.damping,
            settings.sway_layer.max_offset,
            dt,
        );
        self.sway_rotation_deg.step(
            sway_target_rot,
            settings.sway_layer.frequency,
            settings.sway_layer.damping,
            settings.max_rotation_deg,
            dt,
        );

        // 5. Breathing + locomotion bob target (mirror lateral X with shoulder_alpha).
        let bob_scale = lerp(1.0, settings.bob_layer.aimed_scale, self.aim_amount)
            * settings.bob_layer.amplitude;
        let breath_phase = self.elapsed_time_s * settings.breathing_frequency_hz * TAU;
        let breath_offset = Vec3::new(
            breath_phase.cos() * settings.breathing_amplitude_m * 0.35 * self.shoulder_alpha,
            breath_phase.sin() * settings.breathing_amplitude_m,
            0.0,
        ) * bob_scale;

        let speed_ratio = (planar_speed / settings.walk_ref_speed_mps.max(0.5)).clamp(0.0, 1.5);
        let stride_offset = if input.grounded {
            Vec3::new(
                self.stride_phase_rad.cos() * settings.additive_bob_amplitude_m * speed_ratio,
                (self.stride_phase_rad * 2.0).sin().abs()
                    * -settings.additive_bob_amplitude_m
                    * speed_ratio,
                0.0,
            ) * bob_scale
        } else {
            Vec3::ZERO
        };

        self.bob_translation.step(
            breath_offset + stride_offset,
            settings.bob_layer.frequency,
            settings.bob_layer.damping,
            settings.bob_layer.max_offset,
            dt,
        );

        // 6. Recoil spring decay back toward zero.
        let recoil_freq = settings.recoil_layer.frequency * settings.shot_recovery.max(0.1);
        self.recoil_translation.step(
            Vec3::ZERO,
            recoil_freq,
            settings.recoil_layer.damping,
            settings.recoil_layer.max_offset,
            dt,
        );
        self.recoil_rotation_deg.step(
            Vec3::ZERO,
            recoil_freq,
            settings.recoil_layer.damping,
            settings.max_rotation_deg,
            dt,
        );

        self.sample_pose(input)
    }

    /// Evaluates the current pose output without advancing time.
    #[must_use]
    pub fn sample_pose(&self, input: &HyperFpsInputState) -> HyperFpsPoseOutput {
        let settings = &self.profile.settings;
        let pres_w = input.presentation_weight.clamp(0.0, 1.0);
        let ext_scale = 1.0 - input.external_pose_weight.clamp(0.0, 1.0);
        let weight = pres_w * ext_scale;

        // Mirror hip/sprint/crouch X offset symmetrically across shoulder_alpha.
        let mut hip = self.profile.hip_offset;
        hip.x *= self.shoulder_alpha;
        let mut sprint = self.profile.sprint_offset;
        sprint.x *= self.shoulder_alpha;
        let mut crouch = self.profile.crouch_offset;
        crouch.x *= self.shoulder_alpha;

        let base_pos = hip.lerp(self.profile.sight_anchor_offset, self.aim_amount);
        let stance_pos = sprint * self.sprint_alpha + crouch * self.crouch_alpha;
        let procedural_pos = (self.sway_translation.value
            + self.bob_translation.value
            + self.recoil_translation.value)
            * weight;

        let mut weapon_offset = base_pos + stance_pos + procedural_pos;
        // Clamp Z eye distance within [min_eye_distance_m, max_eye_distance_m] and total delta.
        let delta_from_base = weapon_offset - base_pos;
        if delta_from_base.length() > settings.max_translation_m {
            weapon_offset = base_pos + delta_from_base.normalize() * settings.max_translation_m;
        }
        weapon_offset.z = weapon_offset.z.clamp(
            settings.min_eye_distance_m,
            settings.max_eye_distance_m + 0.15,
        );

        let mut sprint_rot = self.profile.sprint_rotation_deg;
        sprint_rot.y *= self.shoulder_alpha;
        sprint_rot.z *= self.shoulder_alpha;
        let mut weapon_rotation_deg = sprint_rot * self.sprint_alpha
            + (self.sway_rotation_deg.value + self.recoil_rotation_deg.value) * weight;
        let rot_len = weapon_rotation_deg.length();
        if rot_len > settings.max_rotation_deg {
            weapon_rotation_deg *= settings.max_rotation_deg / rot_len;
        }

        let camera_offset = Vec3::new(
            self.shoulder_alpha
                * self.profile.shoulder_lateral_offset_m
                * (1.0 - self.aim_amount * 0.5),
            self.bob_translation.value.y * 0.25,
            self.recoil_translation.value.z * 0.15,
        ) * weight;

        // Solve two-bone arm IK for primary and support hands in camera space.
        let primary_shoulder = Vec3::new(0.20 * self.shoulder_alpha, -0.22, -0.05);
        let support_shoulder = Vec3::new(-0.20 * self.shoulder_alpha, -0.22, -0.05);
        let primary_pole = Vec3::new(0.4 * self.shoulder_alpha, -1.0, -0.2).normalize();
        let support_pole = Vec3::new(-0.4 * self.shoulder_alpha, -1.0, -0.2).normalize();

        let primary_target =
            primary_shoulder.lerp(weapon_offset, input.primary_hand_weight.clamp(0.0, 1.0));
        let mut grip = self.profile.support_grip_offset;
        grip.x *= self.shoulder_alpha;
        let support_target = support_shoulder.lerp(
            weapon_offset + grip,
            input.support_hand_weight.clamp(0.0, 1.0),
        );

        let primary_arm = Self::solve_two_bone_arm(
            primary_shoulder,
            primary_target,
            primary_pole,
            self.profile.upper_arm_len_m,
            self.profile.forearm_len_m,
        );
        let support_arm = Self::solve_two_bone_arm(
            support_shoulder,
            support_target,
            support_pole,
            self.profile.upper_arm_len_m,
            self.profile.forearm_len_m,
        );

        HyperFpsPoseOutput {
            weapon_offset,
            weapon_rotation_deg,
            camera_offset,
            aim_amount: self.aim_amount,
            shoulder_alpha: self.shoulder_alpha,
            primary_arm,
            support_arm,
        }
    }

    /// Analytic two-bone arm IK solver preserving exact `upper_len` and `lower_len`.
    ///
    /// Mirrors `HyperFPSArmSolver::SolveArm` (`Private/Animation/HyperFPSArmSolver.h`).
    #[must_use]
    pub fn solve_two_bone_arm(
        shoulder: Vec3,
        target: Vec3,
        pole_hint: Vec3,
        upper_len: f32,
        lower_len: f32,
    ) -> ArmIkSolution {
        let a = upper_len.max(1e-3);
        let b = lower_len.max(1e-3);
        let to_target = target - shoulder;
        let raw_dist = to_target.length();
        let dir = if raw_dist > 1e-5 {
            to_target / raw_dist
        } else {
            Vec3::Z
        };

        let min_reach = (a - b).abs() + 1e-4;
        let max_reach = (a + b) - 1e-4;
        let clamped_reach = raw_dist > max_reach || raw_dist < min_reach;
        let dist = raw_dist.clamp(min_reach, max_reach);
        let wrist = shoulder + dir * dist;

        // Law of cosines for shoulder angle.
        let cos_angle = ((a * a + dist * dist - b * b) / (2.0 * a * dist)).clamp(-1.0, 1.0);
        let sin_angle = (1.0 - cos_angle * cos_angle).max(0.0).sqrt();

        // Orthonormalize pole direction perpendicular to `dir`.
        let mut bend_dir = pole_hint - dir * pole_hint.dot(dir);
        if bend_dir.length_squared() < 1e-6 {
            let fallback = if dir.y.abs() < 0.9 {
                Vec3::NEG_Y
            } else {
                Vec3::X
            };
            bend_dir = fallback - dir * fallback.dot(dir);
        }
        bend_dir = bend_dir.normalize();

        let elbow = shoulder + dir * (a * cos_angle) + bend_dir * (a * sin_angle);
        ArmIkSolution {
            shoulder,
            elbow,
            wrist,
            clamped_reach,
        }
    }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

#[inline]
fn move_toward(current: f32, target: f32, max_delta: f32) -> f32 {
    let diff = target - current;
    if diff.abs() <= max_delta {
        target
    } else {
        current + diff.signum() * max_delta
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_120hz_stepping_is_bit_exact() {
        let mut solver_a = HyperFpsArmSolver::default();
        let mut solver_b = HyperFpsArmSolver::default();

        for tick in 0..240_u32 {
            let input = HyperFpsInputState {
                velocity: Vec3::new(1.2, 0.0, 3.8),
                look_delta: Vec2::new(0.08, -0.04),
                grounded: true,
                aiming: (40..160).contains(&tick),
                sprinting: tick >= 180,
                crouching: (120..160).contains(&tick),
                lean: if tick % 60 < 30 { 0.5 } else { -0.5 },
                ..HyperFpsInputState::default()
            };
            if tick == 60 || tick == 100 {
                solver_a.notify_shot(1.0);
                solver_b.notify_shot(1.0);
            }
            if tick == 140 {
                solver_a.toggle_shoulder();
                solver_b.toggle_shoulder();
            }
            if tick == 200 {
                solver_a.notify_landing(4.2);
                solver_b.notify_landing(4.2);
            }
            let out_a = solver_a.step_fixed_120hz(&input);
            let out_b = solver_b.step_fixed_120hz(&input);
            assert_eq!(out_a, out_b);
        }
        assert_eq!(solver_a, solver_b);
        assert_eq!(solver_a.tick_count, 240);
    }

    #[test]
    fn ads_and_hipfire_converge_within_0_25s_window() {
        let mut solver = HyperFpsArmSolver::default();
        let ads_input = HyperFpsInputState {
            aiming: true,
            ..HyperFpsInputState::default()
        };

        // 0.25 s at 120 Hz == exactly 30 ticks.
        for _ in 0..30 {
            solver.step_fixed_120hz(&ads_input);
        }
        assert!(
            (solver.aim_amount() - 1.0).abs() < 1e-5,
            "ADS must converge to 1.0 in 30 ticks (0.25s), got {}",
            solver.aim_amount()
        );
        let ads_pose = solver.sample_pose(&ads_input);
        assert!(
            (ads_pose.weapon_offset.x - solver.profile.sight_anchor_offset.x).abs() < 0.01,
            "weapon X must converge near sight anchor"
        );

        // Release ADS: returns to hipfire in 30 ticks (0.25s).
        let hip_input = HyperFpsInputState::default();
        for _ in 0..30 {
            solver.step_fixed_120hz(&hip_input);
        }
        assert!(
            solver.aim_amount().abs() < 1e-5,
            "Hipfire must converge to 0.0 in 30 ticks (0.25s), got {}",
            solver.aim_amount()
        );
    }

    #[test]
    fn recoil_kick_and_spring_decay_converge_cleanly() {
        let mut solver = HyperFpsArmSolver::default();
        let idle = HyperFpsInputState::default();

        solver.notify_shot(1.0);
        // Step a few ticks to observe peak kickback and upward pitch.
        let mut peak_kick_z = 0.0_f32;
        let mut peak_pitch = 0.0_f32;
        for _ in 0..15 {
            solver.step_fixed_120hz(&idle);
            peak_kick_z = peak_kick_z.min(solver.recoil_translation.value.z);
            peak_pitch = peak_pitch.max(solver.recoil_rotation_deg.value.x);
        }
        assert!(
            peak_kick_z < -0.002,
            "expected backward kickback, got {peak_kick_z}"
        );
        assert!(
            peak_pitch > 0.2,
            "expected upward pitch kick, got {peak_pitch}"
        );

        // Over 1.5 s (180 ticks) at 120 Hz, spring decays back near rest.
        for _ in 0..180 {
            solver.step_fixed_120hz(&idle);
        }
        assert!(
            solver.recoil_translation.value.length() < 1e-4,
            "recoil translation must decay cleanly, got {:?}",
            solver.recoil_translation.value
        );
        assert!(
            solver.recoil_rotation_deg.value.length() < 1e-2,
            "recoil rotation must decay cleanly, got {:?}",
            solver.recoil_rotation_deg.value
        );
    }

    #[test]
    fn shoulder_swap_symmetry_and_convergence() {
        let mut right_solver = HyperFpsArmSolver::default();
        let mut left_solver = HyperFpsArmSolver::default();
        left_solver.set_shoulder(ShoulderSide::Left);

        let idle = HyperFpsInputState::default();
        // Run enough ticks for shoulder blend (fast_blend_time_s = 0.15s) to settle.
        let mut right_pose = right_solver.sample_pose(&idle);
        let mut left_pose = left_solver.sample_pose(&idle);
        for _ in 0..60 {
            right_pose = right_solver.step_fixed_120hz(&idle);
            left_pose = left_solver.step_fixed_120hz(&idle);
        }

        assert!((right_pose.shoulder_alpha - 1.0).abs() < 1e-5);
        assert!((left_pose.shoulder_alpha + 1.0).abs() < 1e-5);
        assert!(
            (right_pose.camera_offset.x + left_pose.camera_offset.x).abs() < 1e-5,
            "camera shoulder X offset must be strictly symmetric"
        );
        assert!(
            (right_pose.weapon_offset.x + left_pose.weapon_offset.x).abs() < 1e-3,
            "weapon hip X offset must be symmetric across shoulders"
        );
        assert!(
            (right_pose.weapon_offset.y - left_pose.weapon_offset.y).abs() < 1e-5,
            "weapon Y offset must match across shoulders"
        );
    }

    #[test]
    fn sprint_and_crouch_offsets_and_breathing_sway() {
        let mut solver = HyperFpsArmSolver::default();
        let sprint_in = HyperFpsInputState {
            velocity: Vec3::new(0.0, 0.0, 6.5),
            grounded: true,
            sprinting: true,
            aiming: true, // Sprint suppresses ADS.
            ..HyperFpsInputState::default()
        };
        let mut pose = solver.sample_pose(&sprint_in);
        for _ in 0..60 {
            pose = solver.step_fixed_120hz(&sprint_in);
        }
        assert!(solver.sprint_alpha > 0.99);
        assert!(solver.aim_amount() < 1e-4, "sprinting must suppress ADS");
        assert!(
            pose.weapon_rotation_deg.x < -5.0,
            "sprint should pitch weapon down"
        );

        let crouch_in = HyperFpsInputState {
            crouching: true,
            ..HyperFpsInputState::default()
        };
        for _ in 0..60 {
            pose = solver.step_fixed_120hz(&crouch_in);
        }
        assert!(solver.crouch_alpha > 0.99);
        assert!(pose.weapon_offset.y < solver.profile.hip_offset.y);
    }

    #[test]
    fn two_bone_arm_ik_preserves_bone_lengths() {
        let upper = 0.30_f32;
        let lower = 0.28_f32;
        let shoulder = Vec3::new(0.20, -0.22, -0.05);
        let pole = Vec3::new(0.4, -1.0, -0.2).normalize();

        // Reachable target.
        let reachable = HyperFpsArmSolver::solve_two_bone_arm(
            shoulder,
            Vec3::new(0.10, -0.15, 0.30),
            pole,
            upper,
            lower,
        );
        assert!(!reachable.clamped_reach);
        assert!(((reachable.elbow - reachable.shoulder).length() - upper).abs() < 1e-4);
        assert!(((reachable.wrist - reachable.elbow).length() - lower).abs() < 1e-4);

        // Over-extended target clamps while preserving bone lengths.
        let stretched = HyperFpsArmSolver::solve_two_bone_arm(
            shoulder,
            Vec3::new(0.10, 0.0, 2.0),
            pole,
            upper,
            lower,
        );
        assert!(stretched.clamped_reach);
        assert!(((stretched.elbow - stretched.shoulder).length() - upper).abs() < 1e-4);
        assert!(((stretched.wrist - stretched.elbow).length() - lower).abs() < 1e-4);
    }
}
