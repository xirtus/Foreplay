//! Biophysical NPC vision: foveal vs. peripheral acuity, environmental illumination
//! & shadow spotting, stance/speed visibility multipliers, and deterministic [`GazeController`].
//!
//! Clean-room upgrade of `NPCEyesSightPRO`: eliminates off-GameThread physics races,
//! `TryLock()` sight flicker, unclamped `acos` NaNs, and duplicate shadow+body reporting,
//! while adding human-like foveal/peripheral zones and head/eye saccade sweeps.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::f32::consts::TAU;

use bevy_math::Vec3;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

use crate::blackboard::EntityId;
use crate::perception::{SenseKind, StimulusEvent};
use crate::serde_math;

/// Visual field zone in which a target was detected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum VisionZone {
    /// Narrow central high-acuity cone for sharp recognition at long range.
    Foveal,
    /// Wide outer cone specialized for motion and sudden silhouette changes.
    Peripheral,
    /// Close-range 360-degree proximity awareness (still respects line-of-sight occlusion).
    CloseProximity,
    /// Target's projected shadow caught inside the observer's vision cone.
    Shadow,
}

/// Parametric configuration for [`evaluate_target_visibility`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EyesAcuityConfig {
    /// Half-angle (radians) of the narrow central high-acuity foveal cone.
    pub foveal_half_fov_radians: f32,
    /// Maximum sight distance (meters) inside the central foveal cone.
    pub foveal_range: f32,
    /// Half-angle (radians) of the wide outer peripheral motion-detection zone.
    pub peripheral_half_fov_radians: f32,
    /// Maximum sight distance (meters) inside the peripheral zone.
    pub peripheral_range: f32,
    /// Base sensitivity `[0.0, 1.0]` for stationary targets in peripheral vision.
    pub peripheral_acuity: f32,
    /// 360-degree close-range awareness radius (meters).
    pub close_proximity_radius: f32,
    /// Extra peripheral sensitivity gained per m/s of target movement speed.
    pub motion_peripheral_boost: f32,
    /// Visibility multiplier applied when target is crouching.
    pub crouch_visibility_multiplier: f32,
    /// Minimum illumination floor so targets in unlit areas remain detectable up close.
    pub min_illumination_floor: f32,
    /// Minimum combined `visibility_score` required to mark `detected = true`.
    pub detection_threshold: f32,
    /// Enables detecting projected target shadows cast by lights.
    pub allow_shadow_detection: bool,
    /// Acuity scale applied to projected shadow visibility relative to direct body sight.
    pub shadow_acuity_multiplier: f32,
    /// Base suspicion buildup rate (per second) at `visibility_score == 1.0`.
    pub base_detection_rate_per_sec: f32,
}

impl Default for EyesAcuityConfig {
    fn default() -> Self {
        Self {
            foveal_half_fov_radians: 15.0_f32.to_radians(),
            foveal_range: 28.0,
            peripheral_half_fov_radians: 70.0_f32.to_radians(),
            peripheral_range: 14.0,
            peripheral_acuity: 0.35,
            close_proximity_radius: 1.5,
            motion_peripheral_boost: 0.14,
            crouch_visibility_multiplier: 0.55,
            min_illumination_floor: 0.1,
            detection_threshold: 0.25,
            allow_shadow_detection: true,
            shadow_acuity_multiplier: 0.65,
            base_detection_rate_per_sec: 1.5,
        }
    }
}

impl EyesAcuityConfig {
    /// Exports vision acuity tuning knobs as `foreplay-ir` [`FeelSpecKnob`]s.
    pub fn to_feel_spec_knobs(&self, prefix: &str) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: format!("{prefix}.eyes.foveal_range"),
                intent: "Maximum foveal high-acuity sight range".to_string(),
                unit: "meters".to_string(),
                min: 1.0,
                max: 200.0,
                default_value: f64::from(self.foveal_range),
            },
            FeelSpecKnob {
                key: format!("{prefix}.eyes.foveal_half_fov_radians"),
                intent: "Half-angle of high-acuity central foveal cone".to_string(),
                unit: "radians".to_string(),
                min: 0.05,
                max: std::f64::consts::FRAC_PI_2,
                default_value: f64::from(self.foveal_half_fov_radians),
            },
            FeelSpecKnob {
                key: format!("{prefix}.eyes.peripheral_half_fov_radians"),
                intent: "Half-angle of outer peripheral motion-detection cone".to_string(),
                unit: "radians".to_string(),
                min: 0.1,
                max: std::f64::consts::PI,
                default_value: f64::from(self.peripheral_half_fov_radians),
            },
            FeelSpecKnob {
                key: format!("{prefix}.eyes.crouch_visibility_multiplier"),
                intent: "Visibility multiplier for crouched stealth targets".to_string(),
                unit: "ratio".to_string(),
                min: 0.05,
                max: 1.0,
                default_value: f64::from(self.crouch_visibility_multiplier),
            },
        ]
    }
}

/// Deterministic light source descriptor for evaluating target socket illumination.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum LightKind {
    Directional {
        #[serde(with = "serde_math::vec3")]
        direction: Vec3,
    },
    Point {
        #[serde(with = "serde_math::vec3")]
        position: Vec3,
        radius: f32,
    },
    Spot {
        #[serde(with = "serde_math::vec3")]
        position: Vec3,
        #[serde(with = "serde_math::vec3")]
        direction: Vec3,
        radius: f32,
        inner_half_angle_rad: f32,
        outer_half_angle_rad: f32,
    },
}

/// Scene light sample paired with pre-evaluated shadow-ray occlusion status.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LightSourceSample {
    pub kind: LightKind,
    /// Normalized intensity (`1.0` = full daylight/bright indoor key light).
    pub intensity: f32,
    pub casts_shadow: bool,
}

/// Computes deterministic illumination `[0.0, 2.0]` at `point` from `ambient_light` and `lights`.
///
/// Fixes upstream `NPCEyesSightPRO` unclamped `acosf` NaNs and hard spot-cone pop-in by
/// clamping dot products to `[-1.0, 1.0]` and smoothly interpolating `inner..outer` spot cones.
pub fn compute_point_illumination(
    point: Vec3,
    ambient_light: f32,
    lights: &[LightSourceSample],
    occluded_from_light: &[bool],
) -> f32 {
    let mut total = ambient_light.max(0.0);
    for (idx, light) in lights.iter().enumerate() {
        if occluded_from_light.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let intensity = light.intensity.max(0.0);
        if intensity <= 0.0 {
            continue;
        }
        let contrib = match light.kind {
            LightKind::Directional { .. } => intensity,
            LightKind::Point { position, radius } => {
                let r = radius.max(1e-4);
                let dist = (point - position).length();
                if dist >= r {
                    0.0
                } else {
                    let atten = 1.0 - (dist / r);
                    intensity * atten * atten
                }
            }
            LightKind::Spot {
                position,
                direction,
                radius,
                inner_half_angle_rad,
                outer_half_angle_rad,
            } => {
                let r = radius.max(1e-4);
                let to_point = point - position;
                let dist = to_point.length();
                if dist >= r || dist <= 1e-5 {
                    0.0
                } else {
                    let dir = direction.normalize_or_zero();
                    let cos_angle = dir.dot(to_point / dist).clamp(-1.0, 1.0);
                    let angle = cos_angle.acos();
                    let outer = outer_half_angle_rad.max(1e-4);
                    let inner = inner_half_angle_rad.clamp(0.0, outer);
                    let cone_atten = if angle <= inner {
                        1.0
                    } else if angle >= outer {
                        0.0
                    } else {
                        1.0 - (angle - inner) / (outer - inner).max(1e-5)
                    };
                    let dist_atten = 1.0 - (dist / r);
                    intensity * cone_atten * dist_atten * dist_atten
                }
            }
        };
        total += contrib;
    }
    total.clamp(0.0, 2.0)
}

/// Sampled skeletal socket / body point (e.g. head, chest, hands) for multi-point visibility.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BodyPointObservation {
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    pub occluded: bool,
    /// Optional per-point illumination override (`0.0..=2.0`). Falls back to target illumination.
    pub illumination: Option<f32>,
    /// Optional world-space hit point where a light casts this point's shadow.
    #[serde(with = "serde_math::option_vec3")]
    pub shadow_hit_position: Option<Vec3>,
    /// Line-of-sight occlusion from observer eyes to `shadow_hit_position`.
    pub shadow_occluded: bool,
}

/// Complete visibility profile of a candidate target entity.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EyeTargetObservation {
    pub entity: EntityId,
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    pub speed_mps: f32,
    pub crouching: bool,
    /// Environmental illumination `[0.0, 2.0]` (`1.0` = standard daylight).
    pub illumination: f32,
    /// Additional stance/concealment factor (`1.0` = exposed, `0.35` = prone/foliage).
    pub stance_visibility_scale: f32,
    pub occluded: bool,
    /// Optional multi-point body sockets; when empty, evaluates `position` and `occluded`.
    pub body_points: Vec<BodyPointObservation>,
}

impl EyeTargetObservation {
    pub fn new(entity: EntityId, position: Vec3) -> Self {
        Self {
            entity,
            position,
            speed_mps: 0.0,
            crouching: false,
            illumination: 1.0,
            stance_visibility_scale: 1.0,
            occluded: false,
            body_points: Vec::new(),
        }
    }
}

/// Deduplicated single-target result produced by [`evaluate_target_visibility`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EyeDetectionResult {
    pub entity: EntityId,
    pub detected: bool,
    pub zone: Option<VisionZone>,
    pub visibility_score: f32,
    pub detection_rate_per_sec: f32,
    pub distance: f32,
    pub matched_point_index: Option<usize>,
    #[serde(with = "serde_math::vec3")]
    pub perceived_position: Vec3,
}

impl EyeDetectionResult {
    /// Converts a positive visual detection into a [`StimulusEvent`] for [`crate::perception::SensoryPerception`].
    pub fn to_stimulus_event(&self, priority: u8) -> Option<StimulusEvent> {
        if !self.detected {
            return None;
        }
        Some(StimulusEvent {
            source: self.entity,
            sense: SenseKind::Sight,
            position: self.perceived_position,
            strength: self.visibility_score.clamp(0.0, 1.0),
            priority,
            occluded: false,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_single_point(
    config: &EyesAcuityConfig,
    observer_pos: Vec3,
    gaze_dir: Vec3,
    point_pos: Vec3,
    point_illum: f32,
    speed_mps: f32,
    crouch_stance_mult: f32,
    is_shadow: bool,
) -> Option<(VisionZone, f32, f32)> {
    let to_point = point_pos - observer_pos;
    let dist = to_point.length();

    let max_range = config.foveal_range.max(config.peripheral_range).max(1e-4);
    if dist > max_range && dist > config.close_proximity_radius {
        return None;
    }

    let illum_mult = point_illum
        .max(config.min_illumination_floor.max(0.0))
        .clamp(0.0, 1.5);
    let speed = speed_mps.max(0.0);

    let (zone, base_acuity, range_factor, motion_mult) =
        if dist <= config.close_proximity_radius && !is_shadow {
            (VisionZone::CloseProximity, 0.9, 1.0, 1.0 + 0.05 * speed)
        } else {
            if dist <= 1e-5 {
                return Some((VisionZone::Foveal, 1.0, dist));
            }
            let dir = to_point / dist;
            let angle = gaze_dir.dot(dir).clamp(-1.0, 1.0).acos();
            let foveal_fov = config.foveal_half_fov_radians.max(0.0);
            let peripheral_fov = config.peripheral_half_fov_radians.max(foveal_fov);

            if angle <= foveal_fov && dist <= config.foveal_range {
                let rf = (1.0 - 0.65 * (dist / config.foveal_range.max(1e-4))).clamp(0.25, 1.0);
                let z = if is_shadow {
                    VisionZone::Shadow
                } else {
                    VisionZone::Foveal
                };
                (z, 1.0, rf, 1.0 + 0.05 * speed)
            } else if angle <= peripheral_fov && dist <= config.peripheral_range {
                let rf = (1.0 - 0.75 * (dist / config.peripheral_range.max(1e-4))).clamp(0.15, 1.0);
                let peripheral_base =
                    (config.peripheral_acuity + speed * config.motion_peripheral_boost).min(1.0);
                let z = if is_shadow {
                    VisionZone::Shadow
                } else {
                    VisionZone::Peripheral
                };
                (z, peripheral_base, rf, 1.0 + 0.12 * speed)
            } else {
                return None;
            }
        };

    let shadow_scale = if is_shadow {
        config.shadow_acuity_multiplier.clamp(0.0, 1.0)
    } else {
        1.0
    };

    let score =
        (base_acuity * range_factor * illum_mult * crouch_stance_mult * motion_mult * shadow_scale)
            .clamp(0.0, 1.0);

    Some((zone, score, dist))
}

/// Evaluates target visibility across foveal, peripheral, close-proximity, and shadow zones.
///
/// Deduplicates across all body sockets and cast shadows, returning the highest-acuity match.
pub fn evaluate_target_visibility(
    config: &EyesAcuityConfig,
    observer_pos: Vec3,
    gaze_forward: Vec3,
    target: &EyeTargetObservation,
) -> EyeDetectionResult {
    let gaze = gaze_forward.normalize_or_zero();
    let crouch_mult = if target.crouching {
        config.crouch_visibility_multiplier.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let crouch_stance_mult = crouch_mult * target.stance_visibility_scale.clamp(0.0, 2.0);

    let mut best: Option<(VisionZone, f32, f32, Option<usize>, Vec3)> = None;
    let mut consider_candidate =
        |zone: VisionZone, score: f32, dist: f32, pt_idx: Option<usize>, pos: Vec3| {
            let replace = match best {
                None => true,
                Some((_, best_score, best_dist, _, _)) => {
                    score > best_score || ((score - best_score).abs() < 1e-6 && dist < best_dist)
                }
            };
            if replace {
                best = Some((zone, score, dist, pt_idx, pos));
            }
        };

    if target.body_points.is_empty() {
        if !target.occluded
            && let Some((zone, score, dist)) = evaluate_single_point(
                config,
                observer_pos,
                gaze,
                target.position,
                target.illumination,
                target.speed_mps,
                crouch_stance_mult,
                false,
            )
        {
            consider_candidate(zone, score, dist, None, target.position);
        }
    } else {
        for (idx, pt) in target.body_points.iter().enumerate() {
            let pt_illum = pt.illumination.unwrap_or(target.illumination);
            if !pt.occluded
                && let Some((zone, score, dist)) = evaluate_single_point(
                    config,
                    observer_pos,
                    gaze,
                    pt.position,
                    pt_illum,
                    target.speed_mps,
                    crouch_stance_mult,
                    false,
                )
            {
                consider_candidate(zone, score, dist, Some(idx), pt.position);
            }

            if config.allow_shadow_detection
                && !pt.shadow_occluded
                && let Some(shadow_pos) = pt.shadow_hit_position
                && let Some((zone, score, dist)) = evaluate_single_point(
                    config,
                    observer_pos,
                    gaze,
                    shadow_pos,
                    pt_illum.max(0.5),
                    target.speed_mps,
                    1.0,
                    true,
                )
            {
                consider_candidate(zone, score, dist, Some(idx), shadow_pos);
            }
        }
    }

    match best {
        Some((zone, score, distance, matched_point_index, perceived_position)) => {
            let detected = score >= config.detection_threshold.clamp(0.0, 1.0);
            EyeDetectionResult {
                entity: target.entity,
                detected,
                zone: Some(zone),
                visibility_score: score,
                detection_rate_per_sec: if detected {
                    score * config.base_detection_rate_per_sec.max(0.0)
                } else {
                    0.0
                },
                distance,
                matched_point_index,
                perceived_position,
            }
        }
        None => EyeDetectionResult {
            entity: target.entity,
            detected: false,
            zone: None,
            visibility_score: 0.0,
            detection_rate_per_sec: 0.0,
            distance: (target.position - observer_pos).length(),
            matched_point_index: None,
            perceived_position: target.position,
        },
    }
}

/// Target point and dwell duration inside a [`GazeMode::SaccadeSequence`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SaccadeFixation {
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    pub hold_secs: f32,
}

/// Active gaze steering mode for [`GazeController`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum GazeMode {
    /// Relaxes gaze back toward body forward vector.
    #[default]
    Forward,
    /// Smoothly tracks a world-space point of interest within neck/eye limits.
    LookAtTarget {
        #[serde(with = "serde_math::vec3")]
        target_pos: Vec3,
    },
    /// Continuous deterministic sinusoidal patrol scan across a horizontal sector.
    ScanSweep {
        half_angle_radians: f32,
        frequency_hz: f32,
        pitch_radians: f32,
    },
    /// Rapid eye-saccade jumps cycling through a list of fixation targets.
    SaccadeSequence { fixations: Vec<SaccadeFixation> },
}

/// Deterministic head/eye gaze tracker and saccade/scan sweep controller.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GazeController {
    #[serde(with = "serde_math::vec3")]
    pub current_direction: Vec3,
    pub mode: GazeMode,
    /// Maximum horizontal yaw offset (radians) from `body_forward`.
    pub max_yaw_radians: f32,
    /// Maximum vertical pitch offset (radians) from `body_forward`.
    pub max_pitch_radians: f32,
    /// Angular speed (rad/s) used for `Forward`, `LookAtTarget`, and `ScanSweep`.
    pub turn_rate_rad_per_sec: f32,
    /// Snappy angular speed (rad/s) used during `SaccadeSequence` jumps.
    pub saccade_turn_rate_rad_per_sec: f32,
    pub elapsed_secs: f32,
    pub current_saccade_index: usize,
    pub saccade_hold_timer: f32,
}

impl Default for GazeController {
    fn default() -> Self {
        Self::new(Vec3::NEG_Z)
    }
}

impl GazeController {
    pub fn new(initial_forward: Vec3) -> Self {
        let dir = if initial_forward.length_squared() > 1e-6 {
            initial_forward.normalize()
        } else {
            Vec3::NEG_Z
        };
        Self {
            current_direction: dir,
            mode: GazeMode::Forward,
            max_yaw_radians: std::f32::consts::FRAC_PI_2,
            max_pitch_radians: 60.0_f32.to_radians(),
            turn_rate_rad_per_sec: 6.0,
            saccade_turn_rate_rad_per_sec: 18.0,
            elapsed_secs: 0.0,
            current_saccade_index: 0,
            saccade_hold_timer: 0.0,
        }
    }

    pub fn set_mode(&mut self, mode: GazeMode) {
        self.mode = mode;
        self.current_saccade_index = 0;
        self.saccade_hold_timer = 0.0;
    }

    /// Advances the gaze controller by `dt` seconds and returns the normalized gaze direction.
    pub fn step(&mut self, observer_pos: Vec3, body_forward: Vec3, dt: f32) -> Vec3 {
        let dt = dt.max(0.0);
        self.elapsed_secs += dt;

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

        let (desired_world, turn_rate) = match &self.mode {
            GazeMode::Forward => (fwd, self.turn_rate_rad_per_sec),
            GazeMode::LookAtTarget { target_pos } => {
                let to_target = *target_pos - observer_pos;
                let dir = if to_target.length_squared() > 1e-6 {
                    to_target.normalize()
                } else {
                    fwd
                };
                (dir, self.turn_rate_rad_per_sec)
            }
            GazeMode::ScanSweep {
                half_angle_radians,
                frequency_hz,
                pitch_radians,
            } => {
                let yaw = half_angle_radians * (self.elapsed_secs * frequency_hz * TAU).sin();
                let pitch = pitch_radians.clamp(-self.max_pitch_radians, self.max_pitch_radians);
                let dir = fwd * (pitch.cos() * yaw.cos())
                    + right * (pitch.cos() * yaw.sin())
                    + local_up * pitch.sin();
                (dir.normalize(), self.turn_rate_rad_per_sec)
            }
            GazeMode::SaccadeSequence { fixations } => {
                if fixations.is_empty() {
                    (fwd, self.saccade_turn_rate_rad_per_sec)
                } else {
                    let idx = self.current_saccade_index % fixations.len();
                    let cur = fixations[idx];
                    self.saccade_hold_timer += dt;
                    if self.saccade_hold_timer >= cur.hold_secs.max(1e-4) {
                        self.saccade_hold_timer = 0.0;
                        self.current_saccade_index = (idx + 1) % fixations.len();
                    }
                    let active = fixations[self.current_saccade_index % fixations.len()];
                    let to_target = active.position - observer_pos;
                    let dir = if to_target.length_squared() > 1e-6 {
                        to_target.normalize()
                    } else {
                        fwd
                    };
                    (dir, self.saccade_turn_rate_rad_per_sec)
                }
            }
        };

        // Clamp desired direction inside anatomical yaw/pitch limits around `body_forward`.
        let fwd_comp = desired_world.dot(fwd);
        let right_comp = desired_world.dot(right);
        let up_comp = desired_world.dot(local_up);
        let clamped_yaw = right_comp
            .atan2(fwd_comp)
            .clamp(-self.max_yaw_radians, self.max_yaw_radians);
        let horiz = (fwd_comp * fwd_comp + right_comp * right_comp).sqrt();
        let clamped_pitch = up_comp
            .atan2(horiz)
            .clamp(-self.max_pitch_radians, self.max_pitch_radians);

        let target_dir = (fwd * (clamped_pitch.cos() * clamped_yaw.cos())
            + right * (clamped_pitch.cos() * clamped_yaw.sin())
            + local_up * clamped_pitch.sin())
        .normalize();

        let cur = if self.current_direction.length_squared() > 1e-6 {
            self.current_direction.normalize()
        } else {
            fwd
        };

        let dot = cur.dot(target_dir).clamp(-1.0, 1.0);
        let angle = dot.acos();
        let max_step = turn_rate.max(0.0) * dt;

        self.current_direction = if angle <= max_step || angle <= 1e-5 {
            target_dir
        } else {
            let raw_axis = cur.cross(target_dir);
            let axis = if raw_axis.length_squared() > 1e-8 {
                raw_axis.normalize()
            } else {
                local_up
            };
            rotate_around_unit_axis(cur, axis, max_step).normalize()
        };

        self.current_direction
    }
}

#[inline]
fn rotate_around_unit_axis(v: Vec3, axis: Vec3, angle: f32) -> Vec3 {
    let (s, c) = angle.sin_cos();
    v * c + axis.cross(v) * s + axis * axis.dot(v) * (1.0 - c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foveal_vs_peripheral_acuity_and_motion_boost() {
        let cfg = EyesAcuityConfig::default();
        let observer = Vec3::ZERO;
        let gaze = Vec3::NEG_Z;

        // Long-range central foveal target (22m straight ahead): strongly detected in Foveal zone.
        let foveal_target = EyeTargetObservation::new(EntityId(1), Vec3::new(0.0, 0.0, -22.0));
        let foveal_res = evaluate_target_visibility(&cfg, observer, gaze, &foveal_target);
        assert!(foveal_res.detected);
        assert_eq!(foveal_res.zone, Some(VisionZone::Foveal));
        assert!(foveal_res.visibility_score > 0.4);

        // At 50 degrees off-axis and 10m away (inside peripheral cone <= 70 deg, <= 14m):
        // Stationary crouched target in dim light falls below threshold, while sprinting stands out!
        let dir_50 = Vec3::new(
            50.0_f32.to_radians().sin(),
            0.0,
            -50.0_f32.to_radians().cos(),
        );
        let mut stealth_peripheral = EyeTargetObservation::new(EntityId(2), dir_50 * 10.0);
        stealth_peripheral.crouching = true;
        stealth_peripheral.illumination = 0.6;
        stealth_peripheral.speed_mps = 0.0;
        let stealth_res = evaluate_target_visibility(&cfg, observer, gaze, &stealth_peripheral);
        assert!(!stealth_res.detected);
        assert!(stealth_res.visibility_score < cfg.detection_threshold);

        let mut sprinting_peripheral = stealth_peripheral.clone();
        sprinting_peripheral.crouching = false;
        sprinting_peripheral.illumination = 1.0;
        sprinting_peripheral.speed_mps = 4.5;
        let sprint_res = evaluate_target_visibility(&cfg, observer, gaze, &sprinting_peripheral);
        assert!(sprint_res.detected);
        assert_eq!(sprint_res.zone, Some(VisionZone::Peripheral));
        assert!(sprint_res.visibility_score > stealth_res.visibility_score * 2.0);
    }

    #[test]
    fn multipoint_illumination_shadow_spotting_and_deduplication() {
        let cfg = EyesAcuityConfig::default();
        let observer = Vec3::ZERO;
        let gaze = Vec3::NEG_Z;

        // Compute light illumination with a spot light and collinear vector (regression-test acos NaN guard).
        let spot = LightSourceSample {
            kind: LightKind::Spot {
                position: Vec3::new(0.0, 5.0, -6.0),
                direction: Vec3::NEG_Y,
                radius: 15.0,
                inner_half_angle_rad: 0.2,
                outer_half_angle_rad: 0.6,
            },
            intensity: 1.0,
            casts_shadow: true,
        };
        let illum = compute_point_illumination(Vec3::new(0.0, 0.0, -6.0), 0.1, &[spot], &[false]);
        assert!(illum.is_finite() && illum > 0.5);

        // Target body socket is occluded behind a crate, but its cast shadow projects out into fovea!
        let mut target = EyeTargetObservation::new(EntityId(7), Vec3::new(0.0, 0.0, -8.0));
        target.body_points = vec![
            BodyPointObservation {
                position: Vec3::new(-0.5, 1.0, -8.0),
                occluded: true,
                illumination: Some(1.0),
                shadow_hit_position: Some(Vec3::new(0.5, 0.0, -8.0)),
                shadow_occluded: false,
            },
            BodyPointObservation {
                position: Vec3::new(0.0, 0.2, -8.0),
                occluded: true,
                illumination: Some(1.0),
                shadow_hit_position: Some(Vec3::new(1.0, 0.0, -8.0)),
                shadow_occluded: false,
            },
        ];

        let res = evaluate_target_visibility(&cfg, observer, gaze, &target);
        assert!(res.detected);
        assert_eq!(res.zone, Some(VisionZone::Shadow));
        assert_eq!(res.matched_point_index, Some(0));
        assert!(res.to_stimulus_event(2).is_some());
    }

    #[test]
    fn gaze_controller_look_at_yaw_limit_scan_sweep_and_saccades() {
        let mut gaze = GazeController::new(Vec3::NEG_Z);
        let body_fwd = Vec3::NEG_Z;

        // Target directly behind (+Z) should clamp smoothly at max_yaw (90 deg -> +X or -X).
        gaze.set_mode(GazeMode::LookAtTarget {
            target_pos: Vec3::new(2.0, 0.0, 10.0),
        });
        for _ in 0..60 {
            gaze.step(Vec3::ZERO, body_fwd, 1.0 / 30.0);
        }
        // Horizontal angle from NEG_Z must stay within max_yaw_radians (+ small eps).
        let dot = gaze.current_direction.dot(body_fwd).clamp(-1.0, 1.0);
        assert!(dot.acos() <= gaze.max_yaw_radians + 1e-4);
        assert!(gaze.current_direction.x > 0.9);

        // ScanSweep oscillates deterministically between positive and negative yaw sides.
        let mut scanner = GazeController::new(Vec3::NEG_Z);
        scanner.set_mode(GazeMode::ScanSweep {
            half_angle_radians: 0.8,
            frequency_hz: 1.0,
            pitch_radians: 0.0,
        });
        let mut saw_left = false;
        let mut saw_right = false;
        for _ in 0..60 {
            let dir = scanner.step(Vec3::ZERO, body_fwd, 1.0 / 60.0);
            if dir.x > 0.2 {
                saw_right = true;
            }
            if dir.x < -0.2 {
                saw_left = true;
            }
        }
        assert!(saw_left && saw_right);

        // SaccadeSequence jumps cleanly between fixation targets after hold duration.
        let mut saccade = GazeController::new(Vec3::NEG_Z);
        saccade.set_mode(GazeMode::SaccadeSequence {
            fixations: vec![
                SaccadeFixation {
                    position: Vec3::new(-5.0, 0.0, -5.0),
                    hold_secs: 0.2,
                },
                SaccadeFixation {
                    position: Vec3::new(5.0, 0.0, -5.0),
                    hold_secs: 0.2,
                },
            ],
        });
        for _ in 0..10 {
            saccade.step(Vec3::ZERO, body_fwd, 0.015);
        }
        assert!(saccade.current_direction.x < -0.3);
        // Advance to t = 0.30s (inside fixation 1 window [0.2s, 0.4s]).
        for _ in 0..10 {
            saccade.step(Vec3::ZERO, body_fwd, 0.015);
        }
        assert!(saccade.current_direction.x > 0.3);
    }
}
