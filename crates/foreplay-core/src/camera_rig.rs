//! Universal AAA Camera Rig (`foreplay-core::camera_rig`).
//!
//! Clean-room synthesis of third-person action, skating, exploration, and Z-Targeting
//! camera techniques (`Skate`, `Voyager`, `Moore's`, `Ocarina of Time` / `Soulsborne`):
//! - **`SpringArm`**: Anti-clipping ray/wall pullback with instant penetration prevention
//!   and exponential smooth recovery when the obstruction clears.
//! - **Velocity Look-Ahead & Soft Deadzone Framing**: Smoothly leads high-speed motion
//!   while absorbing micro-jitter inside a configurable deadzone radius.
//! - **Trauma-Squared Procedural Shake (`TraumaShake`)**: Deterministic SplitMix64 value
//!   noise driving pitch, yaw, roll, and local positional offset scaled by `trauma^2`.
//! - **Z-Targeting / Lock-On (`LockOnController`)**: Frustum + distance + line-of-sight
//!   cone scoring with sticky hysteresis, left/right screen-space target cycling, and
//!   dual-anchor player+target framing.
//! - **Live Tuning & Bit-Exact Snapshots**: `CameraRigConfig::to_feel_spec_knobs()` and
//!   bit-exact `CameraRigSnapshot` capture/restore for rollback and Play-In-Editor.

use bevy_ecs::prelude::Resource;
use bevy_math::{EulerRot, Quat, Vec3};
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

/// Configuration for [`SpringArm`] anti-clipping pullback and recovery.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SpringArmConfig {
    /// Unobstructed arm length in meters.
    pub desired_length: f32,
    /// Minimum allowed arm length when pressed against geometry.
    pub min_length: f32,
    /// Wall standoff margin subtracted from ray hit distance to prevent near-plane clipping.
    pub probe_radius: f32,
    /// Exponential smoothing rate (1/s) when recovering back to `desired_length`.
    pub recovery_speed: f32,
}

impl Default for SpringArmConfig {
    fn default() -> Self {
        Self {
            desired_length: 5.5,
            min_length: 0.6,
            probe_radius: 0.25,
            recovery_speed: 6.0,
        }
    }
}

/// Anti-clipping spring arm with instant wall pullback and smooth unobstructed recovery.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SpringArm {
    /// Spring arm tuning parameters.
    pub config: SpringArmConfig,
    /// Current resolved arm length in meters.
    pub current_length: f32,
}

impl Default for SpringArm {
    fn default() -> Self {
        Self::new(SpringArmConfig::default())
    }
}

impl SpringArm {
    /// Creates a new `SpringArm` initialized at `config.desired_length`.
    #[must_use]
    pub fn new(config: SpringArmConfig) -> Self {
        Self {
            current_length: config.desired_length.max(config.min_length),
            config,
        }
    }

    /// Resolves the camera position along `arm_dir` from `pivot`, querying `raycast(origin, dir, max_dist)`.
    ///
    /// - When `raycast` returns `Some(hit_distance)`, the arm pulls back immediately so the camera
    ///   never clips into geometry (`hit_distance - probe_radius`, clamped to `[min_length, desired_length]`).
    /// - When unobstructed or when the clearance grows, `current_length` smoothly recovers toward
    ///   `target_length` using exponential damping at `recovery_speed`.
    pub fn resolve(
        &mut self,
        pivot: Vec3,
        arm_dir: Vec3,
        desired_length_override: Option<f32>,
        dt: f32,
        raycast: impl Fn(Vec3, Vec3, f32) -> Option<f32>,
    ) -> Vec3 {
        let dir = if arm_dir.length_squared() > 1e-8 {
            arm_dir.normalize()
        } else {
            Vec3::Z
        };
        let desired = desired_length_override
            .unwrap_or(self.config.desired_length)
            .max(self.config.min_length);

        let target_length = match raycast(pivot, dir, desired) {
            Some(hit_dist) => {
                (hit_dist - self.config.probe_radius).clamp(self.config.min_length, desired)
            }
            None => desired,
        };

        if target_length <= self.current_length {
            // Immediate anti-clipping pullback so the camera never penetrates walls.
            self.current_length = target_length;
        } else {
            let alpha = 1.0 - (-self.config.recovery_speed.max(0.0) * dt.max(0.0)).exp();
            self.current_length += (target_length - self.current_length) * alpha;
            if (target_length - self.current_length).abs() < 1e-4 {
                self.current_length = target_length;
            }
        }

        pivot + dir * self.current_length
    }
}

/// Configuration for trauma-squared procedural camera shake.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TraumaShakeConfig {
    /// Maximum pitch angular perturbation in radians at `trauma = 1.0`.
    pub max_pitch_rad: f32,
    /// Maximum yaw angular perturbation in radians at `trauma = 1.0`.
    pub max_yaw_rad: f32,
    /// Maximum roll angular perturbation in radians at `trauma = 1.0`.
    pub max_roll_rad: f32,
    /// Maximum local-space translational offset in meters at `trauma = 1.0`.
    pub max_offset: Vec3,
    /// Linear trauma decay rate per second.
    pub decay_rate: f32,
    /// Noise oscillation frequency in Hz.
    pub frequency: f32,
}

impl Default for TraumaShakeConfig {
    fn default() -> Self {
        Self {
            max_pitch_rad: 0.08,
            max_yaw_rad: 0.08,
            max_roll_rad: 0.12,
            max_offset: Vec3::new(0.25, 0.25, 0.15),
            decay_rate: 1.5,
            frequency: 18.0,
        }
    }
}

/// Evaluated procedural shake offsets for a single frame.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
pub struct CameraShakeSample {
    /// Local-space translational camera offset in meters.
    pub offset: Vec3,
    /// Pitch perturbation in radians.
    pub pitch_rad: f32,
    /// Yaw perturbation in radians.
    pub yaw_rad: f32,
    /// Roll perturbation in radians.
    pub roll_rad: f32,
}

impl CameraShakeSample {
    /// Returns the combined Euler rotation quaternion for this shake sample.
    #[must_use]
    pub fn rotation_quat(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw_rad, self.pitch_rad, self.roll_rad)
    }
}

/// Deterministic trauma-squared camera shake oscillator.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct TraumaShake {
    /// Shake tuning configuration.
    pub config: TraumaShakeConfig,
    /// Normalized trauma level in `[0.0, 1.0]`.
    pub trauma: f32,
    /// Accumulated deterministic clock in seconds.
    pub time: f32,
    /// Deterministic hash seed.
    pub seed: u64,
}

impl Default for TraumaShake {
    fn default() -> Self {
        Self::new(TraumaShakeConfig::default(), 0xF02E_CAFE_1337_0001)
    }
}

impl TraumaShake {
    /// Creates a new deterministic `TraumaShake` with `trauma = 0.0`.
    #[must_use]
    pub const fn new(config: TraumaShakeConfig, seed: u64) -> Self {
        Self {
            config,
            trauma: 0.0,
            time: 0.0,
            seed,
        }
    }

    /// Adds trauma clamped to `[0.0, 1.0]`.
    pub fn add_trauma(&mut self, amount: f32) {
        self.trauma = (self.trauma + amount.max(0.0)).clamp(0.0, 1.0);
    }

    /// Returns the current shake intensity (`trauma^2`).
    #[must_use]
    pub fn shake_intensity(&self) -> f32 {
        self.trauma * self.trauma
    }

    /// Advances the shake oscillator by `dt` seconds, returning the deterministic shake sample
    /// and decaying `trauma` linearly toward `0.0`.
    pub fn step(&mut self, dt: f32) -> CameraShakeSample {
        let dt = dt.max(0.0);
        self.time += dt;
        let intensity = self.shake_intensity();

        let sample = if intensity <= 1e-6 {
            CameraShakeSample::default()
        } else {
            let phase = self.time * self.config.frequency;
            let n_pitch = deterministic_value_noise_1d(phase, self.seed.wrapping_add(11));
            let n_yaw = deterministic_value_noise_1d(phase, self.seed.wrapping_add(23));
            let n_roll = deterministic_value_noise_1d(phase, self.seed.wrapping_add(37));
            let n_ox = deterministic_value_noise_1d(phase, self.seed.wrapping_add(53));
            let n_oy = deterministic_value_noise_1d(phase, self.seed.wrapping_add(71));
            let n_oz = deterministic_value_noise_1d(phase, self.seed.wrapping_add(97));

            CameraShakeSample {
                offset: Vec3::new(
                    self.config.max_offset.x * intensity * n_ox,
                    self.config.max_offset.y * intensity * n_oy,
                    self.config.max_offset.z * intensity * n_oz,
                ),
                pitch_rad: self.config.max_pitch_rad * intensity * n_pitch,
                yaw_rad: self.config.max_yaw_rad * intensity * n_yaw,
                roll_rad: self.config.max_roll_rad * intensity * n_roll,
            }
        };

        self.trauma = (self.trauma - self.config.decay_rate.max(0.0) * dt).max(0.0);
        sample
    }
}

/// SplitMix64 hash returning a deterministic float in `[-1.0, 1.0]`.
fn hash_u64_to_signed_unit(mut x: u64) -> f32 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    // Map upper 24 bits uniformly into [-1.0, 1.0].
    let unit = ((x >> 40) as f32) / ((1u32 << 24) as f32);
    unit * 2.0 - 1.0
}

/// Smooth cubic Hermite 1D value noise in `[-1.0, 1.0]` driven by deterministic hashing.
fn deterministic_value_noise_1d(x: f32, seed: u64) -> f32 {
    let i0 = x.floor() as i64;
    let frac = x - x.floor();
    let smooth = frac * frac * (3.0 - 2.0 * frac);
    let v0 = hash_u64_to_signed_unit((i0 as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ seed);
    let v1 = hash_u64_to_signed_unit(((i0 + 1) as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ seed);
    v0 + (v1 - v0) * smooth
}

/// Target candidate considered by [`LockOnController`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct LockOnTarget {
    /// Stable entity/actor identifier.
    pub id: u64,
    /// World-space focus point of the target (e.g. chest/head).
    pub position: Vec3,
    /// Approximate bounding radius of the target.
    pub radius: f32,
    /// Whether the camera/player currently has unobstructed line-of-sight to this target.
    pub has_line_of_sight: bool,
    /// Optional designer priority bias (e.g. boss targets receive `+0.25`).
    pub priority_bias: f32,
}

impl LockOnTarget {
    /// Creates a standard lock-on candidate with `radius = 0.6`, `has_line_of_sight = true`, and `priority_bias = 0.0`.
    #[must_use]
    pub const fn new(id: u64, position: Vec3) -> Self {
        Self {
            id,
            position,
            radius: 0.6,
            has_line_of_sight: true,
            priority_bias: 0.0,
        }
    }
}

/// Horizontal direction for cycling between lock-on targets.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum CycleDirection {
    /// Switch to the next valid target to the left of the current target in camera space.
    Left,
    /// Switch to the next valid target to the right of the current target in camera space.
    Right,
}

/// Configuration for Z-Targeting / Soulsborne lock-on selection and dual-anchor framing.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct LockOnConfig {
    /// Maximum distance at which a new target can be acquired.
    pub max_acquire_distance: f32,
    /// Maximum distance at which an already-locked target is retained (`>= max_acquire_distance`).
    pub max_retain_distance: f32,
    /// Cosine of the half-cone angle for acquiring a new target (default: `cos(45°)`).
    pub acquire_cone_cos: f32,
    /// Cosine of the half-cone angle for retaining a locked target (default: `cos(75°)`).
    pub retain_cone_cos: f32,
    /// Sticky score bonus granted to the currently locked target to prevent jittery switching.
    pub sticky_score_bonus: f32,
    /// Grace duration (seconds) before breaking lock when line-of-sight is temporarily occluded.
    pub los_grace_seconds: f32,
    /// Blend weight between player pivot (`0.0`) and target position (`1.0`) for dual-anchor framing.
    pub dual_anchor_target_weight: f32,
    /// Extra spring arm pullback per meter of player-to-target separation.
    pub dual_anchor_distance_scale: f32,
    /// Maximum additional arm pullback from dual-anchor framing.
    pub dual_anchor_max_extra_arm: f32,
}

impl Default for LockOnConfig {
    fn default() -> Self {
        Self {
            max_acquire_distance: 28.0,
            max_retain_distance: 35.0,
            acquire_cone_cos: 45.0_f32.to_radians().cos(),
            retain_cone_cos: 75.0_f32.to_radians().cos(),
            sticky_score_bonus: 0.35,
            los_grace_seconds: 0.65,
            dual_anchor_target_weight: 0.42,
            dual_anchor_distance_scale: 0.25,
            dual_anchor_max_extra_arm: 4.0,
        }
    }
}

/// Result of dual-anchor player + target framing during Z-Targeting.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct DualAnchorFraming {
    /// Blended world-space focal point keeping both player and target in frame.
    pub focus_point: Vec3,
    /// Desired horizontal camera forward direction pointing from player toward target.
    pub desired_forward: Vec3,
    /// Desired spring-arm length expanded to frame the separation between player and target.
    pub desired_arm_length: f32,
}

/// Z-Targeting / Lock-On controller with frustum+distance+LOS scoring, sticky hysteresis,
/// left/right target cycling, and dual-anchor framing.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct LockOnController {
    /// Lock-on tuning configuration.
    pub config: LockOnConfig,
    /// Currently locked target ID, if any.
    pub active_target: Option<u64>,
    /// Elapsed seconds without line-of-sight on `active_target`.
    pub los_lost_timer: f32,
}

impl Default for LockOnController {
    fn default() -> Self {
        Self::new(LockOnConfig::default())
    }
}

impl LockOnController {
    /// Creates an unlocked `LockOnController`.
    #[must_use]
    pub const fn new(config: LockOnConfig) -> Self {
        Self {
            config,
            active_target: None,
            los_lost_timer: 0.0,
        }
    }

    /// Returns the currently locked target ID, if any.
    #[must_use]
    pub const fn active_target(&self) -> Option<u64> {
        self.active_target
    }

    /// Returns `true` when locked onto a target.
    #[must_use]
    pub const fn is_locked(&self) -> bool {
        self.active_target.is_some()
    }

    /// Releases the current lock-on target.
    pub fn clear(&mut self) {
        self.active_target = None;
        self.los_lost_timer = 0.0;
    }

    /// Scores a candidate target using frustum cone alignment, distance, LOS, and sticky hysteresis.
    /// Returns `None` if the candidate is ineligible.
    #[must_use]
    pub fn score_candidate(
        &self,
        camera_pos: Vec3,
        camera_forward: Vec3,
        candidate: &LockOnTarget,
        is_current: bool,
    ) -> Option<f32> {
        if !candidate.has_line_of_sight && !is_current {
            return None;
        }

        let max_dist = if is_current {
            self.config
                .max_retain_distance
                .max(self.config.max_acquire_distance)
        } else {
            self.config.max_acquire_distance
        };
        let min_cos = if is_current {
            self.config
                .retain_cone_cos
                .min(self.config.acquire_cone_cos)
        } else {
            self.config.acquire_cone_cos
        };

        let to_target = candidate.position - camera_pos;
        let dist = to_target.length();
        if dist > max_dist || dist <= 1e-4 {
            return None;
        }

        let fwd = if camera_forward.length_squared() > 1e-8 {
            camera_forward.normalize()
        } else {
            -Vec3::Z
        };
        let alignment = (to_target / dist).dot(fwd);
        if alignment < min_cos {
            return None;
        }

        let norm_align = ((alignment - min_cos) / (1.0 - min_cos).max(1e-4)).clamp(0.0, 1.0);
        let norm_dist = (1.0 - (dist / max_dist.max(1e-4))).clamp(0.0, 1.0);
        let sticky = if is_current {
            self.config.sticky_score_bonus
        } else {
            0.0
        };

        Some(norm_align * 0.65 + norm_dist * 0.35 + candidate.priority_bias + sticky)
    }

    /// Acquires the highest-scoring eligible target from `candidates` (deterministic tie-break by ID).
    pub fn acquire(
        &mut self,
        camera_pos: Vec3,
        camera_forward: Vec3,
        candidates: &[LockOnTarget],
    ) -> Option<u64> {
        let mut best: Option<(u64, f32)> = None;
        for cand in candidates {
            let is_current = self.active_target == Some(cand.id);
            if let Some(score) = self.score_candidate(camera_pos, camera_forward, cand, is_current)
            {
                let replace = match best {
                    None => true,
                    Some((best_id, best_score)) => {
                        score > best_score + 1e-6
                            || ((score - best_score).abs() <= 1e-6 && cand.id < best_id)
                    }
                };
                if replace {
                    best = Some((cand.id, score));
                }
            }
        }

        self.active_target = best.map(|(id, _)| id);
        self.los_lost_timer = 0.0;
        self.active_target
    }

    /// Cycles the active lock-on target left or right in camera screen space.
    /// Falls back to [`Self::acquire`] if no target is currently locked.
    pub fn cycle(
        &mut self,
        direction: CycleDirection,
        camera_pos: Vec3,
        camera_forward: Vec3,
        camera_up: Vec3,
        candidates: &[LockOnTarget],
    ) -> Option<u64> {
        let Some(current_id) = self.active_target else {
            return self.acquire(camera_pos, camera_forward, candidates);
        };
        let Some(current_target) = candidates.iter().find(|c| c.id == current_id) else {
            return self.acquire(camera_pos, camera_forward, candidates);
        };

        let fwd = if camera_forward.length_squared() > 1e-8 {
            camera_forward.normalize()
        } else {
            -Vec3::Z
        };
        let up = if camera_up.length_squared() > 1e-8 {
            camera_up.normalize()
        } else {
            Vec3::Y
        };
        let right = fwd.cross(up).normalize_or_zero();
        if right.length_squared() <= 1e-6 {
            return self.active_target;
        }

        let current_dir = (current_target.position - camera_pos).normalize_or_zero();
        let current_x = current_dir.dot(right);

        let mut best: Option<(u64, f32)> = None;
        for cand in candidates {
            if cand.id == current_id {
                continue;
            }
            if self.score_candidate(camera_pos, fwd, cand, false).is_none() {
                continue;
            }

            let cand_dir = (cand.position - camera_pos).normalize_or_zero();
            let delta_x = cand_dir.dot(right) - current_x;
            let matches_dir = match direction {
                CycleDirection::Left => delta_x < -1e-4,
                CycleDirection::Right => delta_x > 1e-4,
            };
            if !matches_dir {
                continue;
            }

            let abs_dx = delta_x.abs();
            let replace = match best {
                None => true,
                Some((best_id, best_dx)) => {
                    abs_dx < best_dx - 1e-6
                        || ((abs_dx - best_dx).abs() <= 1e-6 && cand.id < best_id)
                }
            };
            if replace {
                best = Some((cand.id, abs_dx));
            }
        }

        if let Some((next_id, _)) = best {
            self.active_target = Some(next_id);
            self.los_lost_timer = 0.0;
        }
        self.active_target
    }

    /// Updates lock retention with sticky hysteresis and line-of-sight grace timing.
    pub fn update(
        &mut self,
        camera_pos: Vec3,
        camera_forward: Vec3,
        candidates: &[LockOnTarget],
        dt: f32,
    ) -> Option<LockOnTarget> {
        let current_id = self.active_target?;
        let Some(target) = candidates.iter().copied().find(|c| c.id == current_id) else {
            self.clear();
            return None;
        };

        if self
            .score_candidate(camera_pos, camera_forward, &target, true)
            .is_none()
        {
            self.clear();
            return None;
        }

        if target.has_line_of_sight {
            self.los_lost_timer = 0.0;
        } else {
            self.los_lost_timer += dt.max(0.0);
            if self.los_lost_timer > self.config.los_grace_seconds {
                self.clear();
                return None;
            }
        }

        Some(target)
    }

    /// Computes dual-anchor framing that keeps both the player and the locked target composed cleanly.
    #[must_use]
    pub fn compute_dual_anchor_framing(
        &self,
        player_pivot: Vec3,
        target_pos: Vec3,
        base_arm_length: f32,
    ) -> DualAnchorFraming {
        let weight = self.config.dual_anchor_target_weight.clamp(0.0, 1.0);
        let focus_point = player_pivot.lerp(target_pos, weight);
        let to_target = target_pos - player_pivot;
        let separation = to_target.length();
        let desired_forward = if separation > 1e-4 {
            to_target / separation
        } else {
            -Vec3::Z
        };
        let extra_arm = (separation * self.config.dual_anchor_distance_scale.max(0.0))
            .min(self.config.dual_anchor_max_extra_arm.max(0.0));

        DualAnchorFraming {
            focus_point,
            desired_forward,
            desired_arm_length: base_arm_length + extra_arm,
        }
    }
}

/// Complete tuning configuration for [`CameraRig`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CameraRigConfig {
    /// Spring arm anti-clipping and recovery settings.
    pub spring_arm: SpringArmConfig,
    /// Procedural trauma-squared shake settings.
    pub shake: TraumaShakeConfig,
    /// Z-Targeting / lock-on settings.
    pub lock_on: LockOnConfig,
    /// Offset from player root to camera pivot (e.g. head/shoulder height).
    pub pivot_offset: Vec3,
    /// Velocity look-ahead lead time in seconds.
    pub look_ahead_scale: f32,
    /// Maximum velocity look-ahead offset distance in meters.
    pub look_ahead_max_distance: f32,
    /// Exponential smoothing rate (1/s) for velocity look-ahead.
    pub look_ahead_smoothing: f32,
    /// Soft deadzone radius around the focus point before follow movement engages.
    pub deadzone_radius: f32,
    /// Exponential follow smoothing rate (1/s) outside the deadzone.
    pub follow_smoothing: f32,
    /// Minimum pitch angle in radians (looking up/down clamp).
    pub pitch_min_rad: f32,
    /// Maximum pitch angle in radians.
    pub pitch_max_rad: f32,
    /// Base vertical field of view in degrees.
    pub fov_base_deg: f32,
    /// Additional vertical FOV degrees added at `fov_speed_reference`.
    pub fov_speed_boost_deg: f32,
    /// Reference speed (m/s) for full dynamic FOV boost.
    pub fov_speed_reference: f32,
    /// Smoothing rate (1/s) for steering camera yaw/pitch toward a locked target.
    pub lock_on_orbit_smoothing: f32,
}

impl Default for CameraRigConfig {
    fn default() -> Self {
        Self {
            spring_arm: SpringArmConfig::default(),
            shake: TraumaShakeConfig::default(),
            lock_on: LockOnConfig::default(),
            pivot_offset: Vec3::new(0.0, 1.65, 0.0),
            look_ahead_scale: 0.35,
            look_ahead_max_distance: 3.5,
            look_ahead_smoothing: 6.0,
            deadzone_radius: 0.35,
            follow_smoothing: 10.0,
            pitch_min_rad: -1.15,
            pitch_max_rad: 1.05,
            fov_base_deg: 60.0,
            fov_speed_boost_deg: 15.0,
            fov_speed_reference: 20.0,
            lock_on_orbit_smoothing: 10.0,
        }
    }
}

impl CameraRigConfig {
    /// Exports live-tunable `FeelSpecKnob` metadata for Foreplay's Inspector and AI harness.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "camera.arm_length".into(),
                intent: "Desired third-person spring arm distance behind the focal pivot".into(),
                unit: "m".into(),
                min: 1.0,
                max: 25.0,
                default_value: f64::from(self.spring_arm.desired_length),
            },
            FeelSpecKnob {
                key: "camera.arm_recovery_speed".into(),
                intent: "Smooth recovery rate after spring arm wall pullback clears".into(),
                unit: "1/s".into(),
                min: 0.5,
                max: 30.0,
                default_value: f64::from(self.spring_arm.recovery_speed),
            },
            FeelSpecKnob {
                key: "camera.look_ahead_scale".into(),
                intent: "Velocity look-ahead lead time for Skate/Voyager framing".into(),
                unit: "s".into(),
                min: 0.0,
                max: 2.0,
                default_value: f64::from(self.look_ahead_scale),
            },
            FeelSpecKnob {
                key: "camera.look_ahead_max_distance".into(),
                intent: "Maximum displacement of velocity look-ahead offset".into(),
                unit: "m".into(),
                min: 0.0,
                max: 12.0,
                default_value: f64::from(self.look_ahead_max_distance),
            },
            FeelSpecKnob {
                key: "camera.deadzone_radius".into(),
                intent: "Soft framing deadzone radius absorbing micro-movement jitter".into(),
                unit: "m".into(),
                min: 0.0,
                max: 3.0,
                default_value: f64::from(self.deadzone_radius),
            },
            FeelSpecKnob {
                key: "camera.follow_smoothing".into(),
                intent: "Exponential follow responsiveness outside the deadzone".into(),
                unit: "1/s".into(),
                min: 1.0,
                max: 40.0,
                default_value: f64::from(self.follow_smoothing),
            },
            FeelSpecKnob {
                key: "camera.shake_decay_rate".into(),
                intent: "Linear trauma decay speed for procedural camera shake".into(),
                unit: "trauma/s".into(),
                min: 0.1,
                max: 10.0,
                default_value: f64::from(self.shake.decay_rate),
            },
            FeelSpecKnob {
                key: "camera.lock_on_acquire_distance".into(),
                intent: "Maximum distance to acquire a Z-Targeting lock-on target".into(),
                unit: "m".into(),
                min: 4.0,
                max: 100.0,
                default_value: f64::from(self.lock_on.max_acquire_distance),
            },
            FeelSpecKnob {
                key: "camera.lock_on_retain_distance".into(),
                intent: "Hysteresis outer distance to retain an active lock-on target".into(),
                unit: "m".into(),
                min: 5.0,
                max: 120.0,
                default_value: f64::from(self.lock_on.max_retain_distance),
            },
            FeelSpecKnob {
                key: "camera.fov_base_deg".into(),
                intent: "Baseline vertical field of view".into(),
                unit: "deg".into(),
                min: 35.0,
                max: 110.0,
                default_value: f64::from(self.fov_base_deg),
            },
            FeelSpecKnob {
                key: "camera.fov_speed_boost_deg".into(),
                intent: "Dynamic vertical FOV expansion at high player velocity".into(),
                unit: "deg".into(),
                min: 0.0,
                max: 35.0,
                default_value: f64::from(self.fov_speed_boost_deg),
            },
        ]
    }
}

/// Resolved camera pose and telemetry output for a single frame.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CameraRigOutput {
    /// Final world-space camera position (including spring arm pullback and shake offset).
    pub position: Vec3,
    /// Final world-space camera orientation quaternion (including shake angles).
    pub rotation: Quat,
    /// World-space point the camera is framing.
    pub look_target: Vec3,
    /// Dynamic vertical field of view in degrees.
    pub fov_deg: f32,
    /// Resolved spring arm length in meters.
    pub effective_arm_length: f32,
    /// Currently locked target ID, if Z-Targeting is active.
    pub locked_target: Option<u64>,
    /// Procedural trauma shake sample applied this frame.
    pub shake_sample: CameraShakeSample,
}

impl Default for CameraRigOutput {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 1.65, 5.5),
            rotation: Quat::IDENTITY,
            look_target: Vec3::new(0.0, 1.65, 0.0),
            fov_deg: 60.0,
            effective_arm_length: 5.5,
            locked_target: None,
            shake_sample: CameraShakeSample::default(),
        }
    }
}

/// Bit-exact serializable snapshot of [`CameraRig`] for deterministic rollback and Play-In-Editor.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct CameraRigSnapshot {
    /// Full rig configuration.
    pub config: CameraRigConfig,
    /// Orbit yaw angle in radians.
    pub yaw: f32,
    /// Orbit pitch angle in radians.
    pub pitch: f32,
    /// Smoothed focus anchor in world space.
    pub smoothed_focus: Vec3,
    /// Smoothed velocity look-ahead vector.
    pub smoothed_look_ahead: Vec3,
    /// Whether the rig has initialized `smoothed_focus` from the first player position.
    pub initialized: bool,
    /// Spring arm state.
    pub spring_arm: SpringArm,
    /// Trauma shake state.
    pub shake: TraumaShake,
    /// Lock-on controller state.
    pub lock_on: LockOnController,
    /// Most recent resolved camera output.
    pub last_output: CameraRigOutput,
}

impl CameraRigSnapshot {
    /// Verifies bit-for-bit equality across all floating-point and integer fields.
    #[must_use]
    pub fn bit_exact_eq(&self, other: &Self) -> bool {
        fn vec3_bits_eq(a: Vec3, b: Vec3) -> bool {
            a.x.to_bits() == b.x.to_bits()
                && a.y.to_bits() == b.y.to_bits()
                && a.z.to_bits() == b.z.to_bits()
        }
        fn quat_bits_eq(a: Quat, b: Quat) -> bool {
            a.x.to_bits() == b.x.to_bits()
                && a.y.to_bits() == b.y.to_bits()
                && a.z.to_bits() == b.z.to_bits()
                && a.w.to_bits() == b.w.to_bits()
        }

        self.yaw.to_bits() == other.yaw.to_bits()
            && self.pitch.to_bits() == other.pitch.to_bits()
            && vec3_bits_eq(self.smoothed_focus, other.smoothed_focus)
            && vec3_bits_eq(self.smoothed_look_ahead, other.smoothed_look_ahead)
            && self.initialized == other.initialized
            && self.spring_arm.current_length.to_bits() == other.spring_arm.current_length.to_bits()
            && self.shake.trauma.to_bits() == other.shake.trauma.to_bits()
            && self.shake.time.to_bits() == other.shake.time.to_bits()
            && self.shake.seed == other.shake.seed
            && self.lock_on.active_target == other.lock_on.active_target
            && self.lock_on.los_lost_timer.to_bits() == other.lock_on.los_lost_timer.to_bits()
            && vec3_bits_eq(self.last_output.position, other.last_output.position)
            && quat_bits_eq(self.last_output.rotation, other.last_output.rotation)
            && vec3_bits_eq(self.last_output.look_target, other.last_output.look_target)
            && self.last_output.fov_deg.to_bits() == other.last_output.fov_deg.to_bits()
            && self.last_output.effective_arm_length.to_bits()
                == other.last_output.effective_arm_length.to_bits()
            && self.last_output.locked_target == other.last_output.locked_target
    }
}

/// Universal AAA third-person camera rig combining SpringArm, deadzone/look-ahead framing,
/// trauma-squared procedural shake, and Z-Targeting lock-on.
#[derive(Resource, Clone, Copy, PartialEq, Debug)]
pub struct CameraRig {
    config: CameraRigConfig,
    yaw: f32,
    pitch: f32,
    smoothed_focus: Vec3,
    smoothed_look_ahead: Vec3,
    initialized: bool,
    spring_arm: SpringArm,
    shake: TraumaShake,
    lock_on: LockOnController,
    last_output: CameraRigOutput,
}

impl Default for CameraRig {
    fn default() -> Self {
        Self::new(CameraRigConfig::default())
    }
}

impl CameraRig {
    /// Creates a new `CameraRig` from `config`.
    #[must_use]
    pub fn new(config: CameraRigConfig) -> Self {
        Self {
            spring_arm: SpringArm::new(config.spring_arm),
            shake: TraumaShake::new(config.shake, 0xF02E_CAFE_1337_0001),
            lock_on: LockOnController::new(config.lock_on),
            config,
            yaw: 0.0,
            pitch: -0.2,
            smoothed_focus: Vec3::ZERO,
            smoothed_look_ahead: Vec3::ZERO,
            initialized: false,
            last_output: CameraRigOutput::default(),
        }
    }

    /// Returns the rig configuration.
    #[must_use]
    pub const fn config(&self) -> &CameraRigConfig {
        &self.config
    }

    /// Returns the lock-on controller.
    #[must_use]
    pub const fn lock_on(&self) -> &LockOnController {
        &self.lock_on
    }

    /// Returns a mutable reference to the lock-on controller.
    pub fn lock_on_mut(&mut self) -> &mut LockOnController {
        &mut self.lock_on
    }

    /// Returns the spring arm state.
    #[must_use]
    pub const fn spring_arm(&self) -> &SpringArm {
        &self.spring_arm
    }

    /// Returns the trauma shake oscillator.
    #[must_use]
    pub const fn shake(&self) -> &TraumaShake {
        &self.shake
    }

    /// Adds trauma to the procedural camera shake oscillator.
    pub fn add_trauma(&mut self, amount: f32) {
        self.shake.add_trauma(amount);
    }

    /// Returns the most recent camera output.
    #[must_use]
    pub const fn last_output(&self) -> CameraRigOutput {
        self.last_output
    }

    /// Exports `FeelSpecKnob` metadata for this rig's configuration.
    #[must_use]
    pub fn to_feel_spec_knobs(&self) -> Vec<FeelSpecKnob> {
        self.config.to_feel_spec_knobs()
    }

    /// Captures a bit-exact snapshot of the entire camera rig state.
    #[must_use]
    pub const fn capture_snapshot(&self) -> CameraRigSnapshot {
        CameraRigSnapshot {
            config: self.config,
            yaw: self.yaw,
            pitch: self.pitch,
            smoothed_focus: self.smoothed_focus,
            smoothed_look_ahead: self.smoothed_look_ahead,
            initialized: self.initialized,
            spring_arm: self.spring_arm,
            shake: self.shake,
            lock_on: self.lock_on,
            last_output: self.last_output,
        }
    }

    /// Restores the camera rig from a bit-exact snapshot.
    pub fn restore_snapshot(&mut self, snapshot: CameraRigSnapshot) {
        self.config = snapshot.config;
        self.yaw = snapshot.yaw;
        self.pitch = snapshot.pitch;
        self.smoothed_focus = snapshot.smoothed_focus;
        self.smoothed_look_ahead = snapshot.smoothed_look_ahead;
        self.initialized = snapshot.initialized;
        self.spring_arm = snapshot.spring_arm;
        self.shake = snapshot.shake;
        self.lock_on = snapshot.lock_on;
        self.last_output = snapshot.last_output;
    }

    /// Advances the camera rig by `dt` seconds.
    ///
    /// - `player_pos` / `player_vel`: player world position and linear velocity.
    /// - `yaw_delta` / `pitch_delta`: look input deltas in radians.
    /// - `candidates`: active lock-on targets in the scene.
    /// - `raycast`: occlusion probe `Fn(origin, dir, max_dist) -> Option<hit_distance>`.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        player_pos: Vec3,
        player_vel: Vec3,
        yaw_delta: f32,
        pitch_delta: f32,
        candidates: &[LockOnTarget],
        dt: f32,
        raycast: impl Fn(Vec3, Vec3, f32) -> Option<f32>,
    ) -> CameraRigOutput {
        let dt = dt.max(0.0);
        let raw_pivot = player_pos + self.config.pivot_offset;

        if !self.initialized {
            self.smoothed_focus = raw_pivot;
            self.initialized = true;
        }

        // 1. Soft deadzone framing: ignore micro-displacements inside `deadzone_radius`.
        let offset = raw_pivot - self.smoothed_focus;
        let dist = offset.length();
        if dist > self.config.deadzone_radius {
            let excess = dist - self.config.deadzone_radius;
            let desired_focus = self.smoothed_focus + (offset / dist) * excess;
            let follow_alpha = 1.0 - (-self.config.follow_smoothing.max(0.0) * dt).exp();
            self.smoothed_focus = self.smoothed_focus.lerp(desired_focus, follow_alpha);
        }

        // 2. Velocity look-ahead framing.
        let desired_look_ahead = (player_vel * self.config.look_ahead_scale.max(0.0))
            .clamp_length_max(self.config.look_ahead_max_distance.max(0.0));
        let la_alpha = 1.0 - (-self.config.look_ahead_smoothing.max(0.0) * dt).exp();
        self.smoothed_look_ahead = self.smoothed_look_ahead.lerp(desired_look_ahead, la_alpha);

        // 3. Apply look input deltas.
        self.yaw = wrap_angle_rad(self.yaw + yaw_delta);
        self.pitch =
            (self.pitch + pitch_delta).clamp(self.config.pitch_min_rad, self.config.pitch_max_rad);

        // 4. Update Z-Targeting lock-on and compute dual-anchor framing if locked.
        let prev_forward = self.last_output.rotation * (-Vec3::Z);
        let active_target =
            self.lock_on
                .update(self.last_output.position, prev_forward, candidates, dt);

        let (look_target, desired_arm_override) = if let Some(target) = active_target {
            let framing = self.lock_on.compute_dual_anchor_framing(
                self.smoothed_focus,
                target.position,
                self.config.spring_arm.desired_length,
            );
            // Smoothly steer camera orbit yaw toward the dual-anchor forward direction.
            let target_yaw = (-framing.desired_forward.x).atan2(-framing.desired_forward.z);
            let yaw_diff = wrap_angle_rad(target_yaw - self.yaw);
            let orbit_alpha = 1.0 - (-self.config.lock_on_orbit_smoothing.max(0.0) * dt).exp();
            self.yaw = wrap_angle_rad(self.yaw + yaw_diff * orbit_alpha);
            (framing.focus_point, Some(framing.desired_arm_length))
        } else {
            (self.smoothed_focus + self.smoothed_look_ahead, None)
        };

        // 5. Resolve anti-clipping SpringArm from focal pivot along the camera's back vector.
        let orbit_rot = Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, 0.0);
        let arm_dir = orbit_rot * Vec3::Z;
        let base_pos =
            self.spring_arm
                .resolve(look_target, arm_dir, desired_arm_override, dt, raycast);

        // 6. Step trauma-squared procedural camera shake and compose final pose.
        let shake_sample = self.shake.step(dt);
        let final_rotation = (orbit_rot * shake_sample.rotation_quat()).normalize();
        let world_shake_offset = orbit_rot * shake_sample.offset;
        let final_position = base_pos + world_shake_offset;

        // 7. Dynamic speed-based FOV boost.
        let speed_ratio =
            (player_vel.length() / self.config.fov_speed_reference.max(0.01)).clamp(0.0, 1.0);
        let fov_deg = self.config.fov_base_deg + speed_ratio * self.config.fov_speed_boost_deg;

        let output = CameraRigOutput {
            position: final_position,
            rotation: final_rotation,
            look_target,
            fov_deg,
            effective_arm_length: self.spring_arm.current_length,
            locked_target: active_target.map(|t| t.id),
            shake_sample,
        };
        self.last_output = output;
        output
    }
}

/// Wraps an angle in radians into `(-PI, PI]`.
fn wrap_angle_rad(angle: f32) -> f32 {
    let tau = std::f32::consts::TAU;
    let mut wrapped = (angle + std::f32::consts::PI).rem_euclid(tau) - std::f32::consts::PI;
    if wrapped <= -std::f32::consts::PI {
        wrapped += tau;
    }
    wrapped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spring_arm_wall_pullback_and_smooth_recovery() {
        let mut arm = SpringArm::new(SpringArmConfig {
            desired_length: 6.0,
            min_length: 0.5,
            probe_radius: 0.25,
            recovery_speed: 5.0,
        });

        // Wall at 2.0m -> instant pullback to 2.0 - 0.25 = 1.75m (zero clipping!)
        let pos_hit = arm.resolve(Vec3::ZERO, Vec3::Z, None, 1.0 / 60.0, |_, _, _| Some(2.0));
        assert!((arm.current_length - 1.75).abs() < 1e-4);
        assert!((pos_hit.z - 1.75).abs() < 1e-4);

        // Obstruction clears -> recovers smoothly, NOT instantaneously on the first frame
        arm.resolve(Vec3::ZERO, Vec3::Z, None, 0.05, |_, _, _| None);
        assert!(arm.current_length > 1.75);
        assert!(arm.current_length < 6.0);

        // After enough time, recovers back to full desired_length
        for _ in 0..60 {
            arm.resolve(Vec3::ZERO, Vec3::Z, None, 0.05, |_, _, _| None);
        }
        assert!((arm.current_length - 6.0).abs() < 1e-3);
    }

    #[test]
    fn trauma_shake_squared_intensity_and_deterministic_decay() {
        let mut shake_a = TraumaShake::new(TraumaShakeConfig::default(), 42);
        let mut shake_b = TraumaShake::new(TraumaShakeConfig::default(), 42);

        shake_a.add_trauma(0.5);
        shake_b.add_trauma(0.5);
        assert!((shake_a.shake_intensity() - 0.25).abs() < 1e-6);

        shake_a.add_trauma(0.8); // clamped to 1.0
        shake_b.add_trauma(0.8);
        assert!((shake_a.trauma - 1.0).abs() < 1e-6);
        assert!((shake_a.shake_intensity() - 1.0).abs() < 1e-6);

        let sample_a = shake_a.step(0.05);
        let sample_b = shake_b.step(0.05);
        assert_eq!(sample_a, sample_b);
        assert!(
            sample_a.offset.length() > 0.0
                || sample_a.pitch_rad.abs() > 0.0
                || sample_a.yaw_rad.abs() > 0.0
                || sample_a.roll_rad.abs() > 0.0
        );

        // Decay completely to zero
        for _ in 0..40 {
            shake_a.step(0.05);
        }
        assert_eq!(shake_a.trauma, 0.0);
        let calm = shake_a.step(0.05);
        assert_eq!(calm, CameraShakeSample::default());
    }

    #[test]
    fn velocity_look_ahead_and_soft_deadzone_framing() {
        let mut rig = CameraRig::new(CameraRigConfig {
            deadzone_radius: 0.5,
            look_ahead_scale: 0.5,
            look_ahead_max_distance: 4.0,
            ..Default::default()
        });

        // First frame initializes focus at player pivot (0, 1.65, 0)
        let out0 = rig.update(
            Vec3::ZERO,
            Vec3::ZERO,
            0.0,
            0.0,
            &[],
            1.0 / 60.0,
            |_, _, _| None,
        );

        // Micro-jiggle inside deadzone (0.2m < 0.5m) -> look_target stays rock-steady
        let out1 = rig.update(
            Vec3::new(0.2, 0.0, 0.0),
            Vec3::ZERO,
            0.0,
            0.0,
            &[],
            1.0 / 60.0,
            |_, _, _| None,
        );
        assert!((out1.look_target - out0.look_target).length() < 1e-5);

        // High velocity along +X -> look-ahead leads forward and dynamic FOV expands
        let mut out_fast = out1;
        for _ in 0..30 {
            out_fast = rig.update(
                Vec3::new(0.2, 0.0, 0.0),
                Vec3::new(20.0, 0.0, 0.0),
                0.0,
                0.0,
                &[],
                1.0 / 30.0,
                |_, _, _| None,
            );
        }
        assert!(out_fast.look_target.x > 2.5);
        assert!(out_fast.fov_deg > rig.config().fov_base_deg + 10.0);
    }

    #[test]
    fn z_targeting_lock_on_scoring_cycling_hysteresis_and_dual_anchor() {
        let mut lock = LockOnController::new(LockOnConfig::default());
        let cam_pos = Vec3::ZERO;
        let cam_fwd = -Vec3::Z;
        let cam_up = Vec3::Y;

        let mut candidates = vec![
            LockOnTarget::new(1, Vec3::new(-4.0, 1.0, -12.0)), // left
            LockOnTarget::new(2, Vec3::new(0.2, 1.0, -10.0)),  // center (best score)
            LockOnTarget::new(3, Vec3::new(4.5, 1.0, -12.0)),  // right
            LockOnTarget {
                id: 4,
                position: Vec3::new(0.0, 1.0, -8.0),
                radius: 0.6,
                has_line_of_sight: false, // occluded, must NOT be acquired
                priority_bias: 0.5,
            },
        ];

        // Acquire selects center target (ID 2) and skips occluded target (ID 4)
        assert_eq!(lock.acquire(cam_pos, cam_fwd, &candidates), Some(2));

        // Cycle right -> target 3
        assert_eq!(
            lock.cycle(CycleDirection::Right, cam_pos, cam_fwd, cam_up, &candidates),
            Some(3)
        );
        // Cycle left -> back to target 2
        assert_eq!(
            lock.cycle(CycleDirection::Left, cam_pos, cam_fwd, cam_up, &candidates),
            Some(2)
        );
        // Cycle left again -> target 1
        assert_eq!(
            lock.cycle(CycleDirection::Left, cam_pos, cam_fwd, cam_up, &candidates),
            Some(1)
        );

        // Sticky distance hysteresis: move target 1 to 32m (> 28m acquire, <= 35m retain) -> stays locked!
        candidates[0].position = Vec3::new(-1.0, 1.0, -32.0);
        assert!(lock.update(cam_pos, cam_fwd, &candidates, 0.1).is_some());
        assert_eq!(lock.active_target(), Some(1));

        // Temporary LOS loss within grace period retains lock; exceeding grace drops lock
        candidates[0].has_line_of_sight = false;
        assert!(lock.update(cam_pos, cam_fwd, &candidates, 0.3).is_some());
        assert!(lock.update(cam_pos, cam_fwd, &candidates, 0.5).is_none());
        assert!(!lock.is_locked());

        // Dual-anchor framing places focus between player and target and expands arm length
        let framing = lock.compute_dual_anchor_framing(
            Vec3::new(0.0, 1.65, 0.0),
            Vec3::new(0.0, 1.65, -10.0),
            5.5,
        );
        assert!((framing.focus_point.z - (-4.2)).abs() < 1e-4);
        assert!(framing.desired_arm_length > 5.5);
        assert!((framing.desired_forward - (-Vec3::Z)).length() < 1e-4);
    }

    #[test]
    fn camera_rig_feel_spec_knobs_and_bit_exact_snapshot() {
        let mut rig = CameraRig::default();
        rig.add_trauma(0.6);
        let targets = [LockOnTarget::new(7, Vec3::new(2.0, 1.65, -12.0))];
        rig.lock_on_mut().acquire(Vec3::ZERO, -Vec3::Z, &targets);

        for _ in 0..5 {
            rig.update(
                Vec3::new(1.0, 0.0, -1.0),
                Vec3::new(3.0, 0.0, -4.0),
                0.02,
                -0.01,
                &targets,
                1.0 / 60.0,
                |_, _, _| None,
            );
        }

        let snap_before = rig.capture_snapshot();

        // Advance forward and mutate state
        for _ in 0..10 {
            rig.update(
                Vec3::new(5.0, 0.0, -5.0),
                Vec3::new(10.0, 0.0, 0.0),
                0.15,
                0.05,
                &targets,
                1.0 / 60.0,
                |_, _, _| Some(2.5),
            );
        }
        assert!(!snap_before.bit_exact_eq(&rig.capture_snapshot()));

        // Restore snapshot and verify bit-exact equality
        rig.restore_snapshot(snap_before);
        let snap_after = rig.capture_snapshot();
        assert!(snap_before.bit_exact_eq(&snap_after));

        // Verify FeelSpec knobs export
        let knobs = rig.to_feel_spec_knobs();
        assert!(knobs.len() >= 11);
        assert!(knobs.iter().any(|k| k.key == "camera.arm_length"));
        assert!(
            knobs
                .iter()
                .any(|k| k.key == "camera.lock_on_acquire_distance")
        );
    }
}
