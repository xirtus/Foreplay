// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pure-Rust motion physics auditor, 51-joint humanoid-to-Genny retarget map,
//! and smooth conversational gesture envelopes.

use crate::skeleton::{Clip, Globals, Skeleton};
use bevy_math::{Quat, Vec3};
use std::f32::consts::TAU;

/// Standard Earth gravitational acceleration (m/s²).
pub const STANDARD_GRAVITY_MPS2: f32 = 9.80665;

/// Thresholds and physical constants used by [`audit_clip`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AuditConfig {
    /// Height of the supporting ground plane in metres (+Y up).
    pub floor_y: f32,
    /// Maximum allowed penetration below `floor_y` in metres.
    pub max_penetration_m: f32,
    /// Maximum allowed horizontal foot speed while planted, in m/s.
    pub max_foot_skate_mps: f32,
    /// Maximum allowed airborne vertical acceleration deviation from `-gravity`, in m/s².
    pub max_gravity_residual_mps2: f32,
    /// Maximum allowed frame-to-frame head angular speed, in rad/s.
    pub max_joint_flip_rad_per_s: f32,
    /// Gravitational acceleration magnitude in m/s² (defaults to `9.80665`).
    pub gravity: f32,
}

impl Default for AuditConfig {
    fn default() -> Self {
        Self {
            floor_y: 0.0,
            max_penetration_m: 0.01,
            max_foot_skate_mps: 0.15,
            max_gravity_residual_mps2: 1.5,
            max_joint_flip_rad_per_s: 25.0,
            gravity: STANDARD_GRAVITY_MPS2,
        }
    }
}

/// Single sampled animation frame evaluated by [`audit_clip`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AuditFrame {
    /// Sample timestamp in seconds.
    pub time_s: f32,
    /// Root / pelvis world position in metres.
    pub root_pos: Vec3,
    /// Left ankle or sole world position in metres.
    pub left_foot_pos: Vec3,
    /// Right ankle or sole world position in metres.
    pub right_foot_pos: Vec3,
    /// Whether the left foot is in ground contact on this frame.
    pub left_contact: bool,
    /// Whether the right foot is in ground contact on this frame.
    pub right_contact: bool,
    /// Whether the character is in free flight (no ground or external support).
    pub airborne: bool,
    /// Optional world-space head orientation for discontinuity / flip screening.
    pub head_rot: Option<Quat>,
}

/// Category of physical or numerical invariant violation detected in a clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AuditIssueKind {
    /// A foot or root sank below `floor_y - max_penetration_m`.
    FloorPenetration,
    /// A planted foot slid faster than `max_foot_skate_mps` along XZ.
    FootSkate,
    /// Airborne vertical acceleration deviated from `-gravity` by more than the limit.
    GravityResidual,
    /// Head orientation jumped faster than `max_joint_flip_rad_per_s`.
    JointFlip,
    /// One or more frame inputs (or config fields) contained `NaN` or `Inf`.
    NonFinite,
    /// Adjacent timestamps did not strictly increase (`dt <= 0`).
    NonMonotonicTime,
}

/// Detailed diagnostic record for a single detected anomaly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AuditIssue {
    pub kind: AuditIssueKind,
    pub frame_index: usize,
    pub time_s: f32,
    pub measured: f32,
    pub limit: f32,
}

/// Aggregate physics audit summary returned by [`audit_clip`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClipPhysicsReport {
    pub frame_count: usize,
    pub duration_s: f32,
    pub max_penetration_m: f32,
    pub max_foot_skate_mps: f32,
    pub gravity_rmse_mps2: f32,
    pub joint_flip_count: usize,
    pub issues: Vec<AuditIssue>,
    pub passed: bool,
}

fn frame_is_finite(frame: &AuditFrame) -> bool {
    let head_ok = match frame.head_rot {
        Some(q) => q.is_finite() && q.length_squared() > 1e-12,
        None => true,
    };
    frame.time_s.is_finite()
        && frame.root_pos.is_finite()
        && frame.left_foot_pos.is_finite()
        && frame.right_foot_pos.is_finite()
        && head_ok
}

fn config_is_finite(cfg: &AuditConfig) -> bool {
    cfg.floor_y.is_finite()
        && cfg.max_penetration_m.is_finite()
        && cfg.max_foot_skate_mps.is_finite()
        && cfg.max_gravity_residual_mps2.is_finite()
        && cfg.max_joint_flip_rad_per_s.is_finite()
        && cfg.gravity.is_finite()
}

fn safe_time(t: f32) -> f32 {
    if t.is_finite() { t } else { 0.0 }
}

fn clip_duration(frames: &[AuditFrame]) -> f32 {
    let mut min_t = f32::INFINITY;
    let mut max_t = f32::NEG_INFINITY;
    for f in frames {
        if f.time_s.is_finite() {
            min_t = min_t.min(f.time_s);
            max_t = max_t.max(f.time_s);
        }
    }
    if min_t.is_finite() && max_t.is_finite() {
        (max_t - min_t).max(0.0)
    } else {
        0.0
    }
}

/// Audits a motion clip for floor clipping, planted-foot skate, airborne gravity
/// fidelity, orientation flips, non-monotonic timestamps, and non-finite inputs.
pub fn audit_clip(frames: &[AuditFrame], cfg: &AuditConfig) -> ClipPhysicsReport {
    let frame_count = frames.len();
    if frame_count == 0 {
        if !config_is_finite(cfg) {
            return ClipPhysicsReport {
                issues: vec![AuditIssue {
                    kind: AuditIssueKind::NonFinite,
                    frame_index: 0,
                    time_s: 0.0,
                    measured: 1.0,
                    limit: 0.0,
                }],
                passed: false,
                ..Default::default()
            };
        }
        return ClipPhysicsReport { passed: true, ..Default::default() };
    }

    let mut issues = Vec::new();
    if !config_is_finite(cfg) {
        issues.push(AuditIssue {
            kind: AuditIssueKind::NonFinite,
            frame_index: 0,
            time_s: safe_time(frames[0].time_s),
            measured: 1.0,
            limit: 0.0,
        });
        return ClipPhysicsReport {
            frame_count,
            duration_s: clip_duration(frames),
            issues,
            passed: false,
            ..Default::default()
        };
    }

    let mut finite_mask = vec![false; frame_count];
    let mut max_penetration_m = 0.0_f32;
    let mut max_foot_skate_mps = 0.0_f32;
    let mut joint_flip_count = 0_usize;

    for (i, frame) in frames.iter().enumerate() {
        if !frame_is_finite(frame) {
            issues.push(AuditIssue {
                kind: AuditIssueKind::NonFinite,
                frame_index: i,
                time_s: safe_time(frame.time_s),
                measured: 1.0,
                limit: 0.0,
            });
            continue;
        }
        finite_mask[i] = true;

        let min_y = frame
            .left_foot_pos
            .y
            .min(frame.right_foot_pos.y)
            .min(frame.root_pos.y);
        let pen = (cfg.floor_y - min_y).max(0.0);
        max_penetration_m = max_penetration_m.max(pen);
        if pen > cfg.max_penetration_m {
            issues.push(AuditIssue {
                kind: AuditIssueKind::FloorPenetration,
                frame_index: i,
                time_s: frame.time_s,
                measured: pen,
                limit: cfg.max_penetration_m,
            });
        }
    }

    for i in 1..frame_count {
        if !finite_mask[i - 1] || !finite_mask[i] {
            continue;
        }
        let prev = &frames[i - 1];
        let curr = &frames[i];
        let dt = curr.time_s - prev.time_s;
        if dt <= 0.0 || !dt.is_finite() {
            issues.push(AuditIssue {
                kind: AuditIssueKind::NonMonotonicTime,
                frame_index: i,
                time_s: curr.time_s,
                measured: dt,
                limit: 0.0,
            });
            continue;
        }

        let mut frame_skate = 0.0_f32;
        if prev.left_contact && curr.left_contact {
            let d = curr.left_foot_pos - prev.left_foot_pos;
            frame_skate = frame_skate.max(Vec3::new(d.x, 0.0, d.z).length() / dt);
        }
        if prev.right_contact && curr.right_contact {
            let d = curr.right_foot_pos - prev.right_foot_pos;
            frame_skate = frame_skate.max(Vec3::new(d.x, 0.0, d.z).length() / dt);
        }
        if !frame_skate.is_finite() {
            issues.push(AuditIssue {
                kind: AuditIssueKind::NonFinite,
                frame_index: i,
                time_s: curr.time_s,
                measured: 1.0,
                limit: 0.0,
            });
            continue;
        }
        max_foot_skate_mps = max_foot_skate_mps.max(frame_skate);
        if frame_skate > cfg.max_foot_skate_mps {
            issues.push(AuditIssue {
                kind: AuditIssueKind::FootSkate,
                frame_index: i,
                time_s: curr.time_s,
                measured: frame_skate,
                limit: cfg.max_foot_skate_mps,
            });
        }

        if let (Some(q0), Some(q1)) = (prev.head_rot, curr.head_rot) {
            let angle = q0.normalize().angle_between(q1.normalize());
            let omega = angle / dt;
            if omega.is_finite() && omega > cfg.max_joint_flip_rad_per_s {
                joint_flip_count += 1;
                issues.push(AuditIssue {
                    kind: AuditIssueKind::JointFlip,
                    frame_index: i,
                    time_s: curr.time_s,
                    measured: omega,
                    limit: cfg.max_joint_flip_rad_per_s,
                });
            }
        }
    }

    let mut gravity_sq_sum = 0.0_f64;
    let mut gravity_samples = 0_usize;
    for i in 1..frame_count.saturating_sub(1) {
        if !finite_mask[i - 1] || !finite_mask[i] || !finite_mask[i + 1] {
            continue;
        }
        let a = &frames[i - 1];
        let b = &frames[i];
        let c = &frames[i + 1];
        if !(a.airborne && b.airborne && c.airborne) {
            continue;
        }
        let dt0 = b.time_s - a.time_s;
        let dt1 = c.time_s - b.time_s;
        let dt_mid = 0.5 * (dt0 + dt1);
        if dt0 <= 0.0 || dt1 <= 0.0 || dt_mid <= 0.0 {
            continue;
        }
        let v0 = (b.root_pos.y - a.root_pos.y) / dt0;
        let v1 = (c.root_pos.y - b.root_pos.y) / dt1;
        let accel_y = (v1 - v0) / dt_mid;
        if !accel_y.is_finite() {
            continue;
        }
        let residual = (accel_y + cfg.gravity).abs();
        gravity_sq_sum += f64::from(residual) * f64::from(residual);
        gravity_samples += 1;
        if residual > cfg.max_gravity_residual_mps2 {
            issues.push(AuditIssue {
                kind: AuditIssueKind::GravityResidual,
                frame_index: i,
                time_s: b.time_s,
                measured: residual,
                limit: cfg.max_gravity_residual_mps2,
            });
        }
    }

    let gravity_rmse_mps2 = if gravity_samples > 0 {
        (gravity_sq_sum / gravity_samples as f64).sqrt() as f32
    } else {
        0.0
    };

    ClipPhysicsReport {
        frame_count,
        duration_s: clip_duration(frames),
        max_penetration_m,
        max_foot_skate_mps,
        gravity_rmse_mps2,
        joint_flip_count,
        passed: issues.is_empty(),
        issues,
    }
}

/// Exact 51-joint humanoid mapping (`Hips`..`RightHandPinky3`) to canonical
/// Genny anatomy bone names (`foreplay-anatomy`).
pub const AJIAN_51_TO_GENNY_MAP: &[(&str, &str)] = &[
    ("Hips", "sacrum"),
    ("Spine", "lumbar_5"),
    ("Spine1", "thoracic_10"),
    ("Neck", "cervical_5"),
    ("Head", "skull"),
    ("LeftUpLeg", "femur.L"),
    ("LeftLeg", "tibia.L"),
    ("LeftFoot", "talus.L"),
    ("LeftToeBase", "toe_phalanx_proximal_3.L"),
    ("RightUpLeg", "femur.R"),
    ("RightLeg", "tibia.R"),
    ("RightFoot", "talus.R"),
    ("RightToeBase", "toe_phalanx_proximal_3.R"),
    ("LeftShoulder", "clavicle.L"),
    ("LeftArm", "humerus.L"),
    ("LeftForeArm", "radius.L"),
    ("LeftHand", "carpal_proximal.L"),
    ("LeftHandThumb1", "metacarpal_1.L"),
    ("LeftHandThumb2", "finger_proximal_1.L"),
    ("LeftHandThumb3", "finger_distal_1.L"),
    ("LeftHandIndex1", "finger_proximal_2.L"),
    ("LeftHandIndex2", "finger_middle_2.L"),
    ("LeftHandIndex3", "finger_distal_2.L"),
    ("LeftHandMiddle1", "finger_proximal_3.L"),
    ("LeftHandMiddle2", "finger_middle_3.L"),
    ("LeftHandMiddle3", "finger_distal_3.L"),
    ("LeftHandRing1", "finger_proximal_4.L"),
    ("LeftHandRing2", "finger_middle_4.L"),
    ("LeftHandRing3", "finger_distal_4.L"),
    ("LeftHandPinky1", "finger_proximal_5.L"),
    ("LeftHandPinky2", "finger_middle_5.L"),
    ("LeftHandPinky3", "finger_distal_5.L"),
    ("RightShoulder", "clavicle.R"),
    ("RightArm", "humerus.R"),
    ("RightForeArm", "radius.R"),
    ("RightHand", "carpal_proximal.R"),
    ("RightHandThumb1", "metacarpal_1.R"),
    ("RightHandThumb2", "finger_proximal_1.R"),
    ("RightHandThumb3", "finger_distal_1.R"),
    ("RightHandIndex1", "finger_proximal_2.R"),
    ("RightHandIndex2", "finger_middle_2.R"),
    ("RightHandIndex3", "finger_distal_2.R"),
    ("RightHandMiddle1", "finger_proximal_3.R"),
    ("RightHandMiddle2", "finger_middle_3.R"),
    ("RightHandMiddle3", "finger_distal_3.R"),
    ("RightHandRing1", "finger_proximal_4.R"),
    ("RightHandRing2", "finger_middle_4.R"),
    ("RightHandRing3", "finger_distal_4.R"),
    ("RightHandPinky1", "finger_proximal_5.R"),
    ("RightHandPinky2", "finger_middle_5.R"),
    ("RightHandPinky3", "finger_distal_5.R"),
];

const AJIAN_CAMEL_ALIASES: &[(&str, &str)] = &[
    ("chest", "thoracic_10"),
    ("Spine2", "thoracic_10"),
    ("leftUpperLeg", "femur.L"),
    ("leftLowerLeg", "tibia.L"),
    ("leftToes", "toe_phalanx_proximal_3.L"),
    ("rightUpperLeg", "femur.R"),
    ("rightLowerLeg", "tibia.R"),
    ("rightToes", "toe_phalanx_proximal_3.R"),
    ("leftUpperArm", "humerus.L"),
    ("leftLowerArm", "radius.L"),
    ("leftThumbMetacarpal", "metacarpal_1.L"),
    ("leftThumbProximal", "finger_proximal_1.L"),
    ("leftThumbDistal", "finger_distal_1.L"),
    ("leftIndexProximal", "finger_proximal_2.L"),
    ("leftIndexIntermediate", "finger_middle_2.L"),
    ("leftIndexDistal", "finger_distal_2.L"),
    ("leftMiddleProximal", "finger_proximal_3.L"),
    ("leftMiddleIntermediate", "finger_middle_3.L"),
    ("leftMiddleDistal", "finger_distal_3.L"),
    ("leftRingProximal", "finger_proximal_4.L"),
    ("leftRingIntermediate", "finger_middle_4.L"),
    ("leftRingDistal", "finger_distal_4.L"),
    ("leftLittleProximal", "finger_proximal_5.L"),
    ("leftLittleIntermediate", "finger_middle_5.L"),
    ("leftLittleDistal", "finger_distal_5.L"),
    ("rightUpperArm", "humerus.R"),
    ("rightLowerArm", "radius.R"),
    ("rightThumbMetacarpal", "metacarpal_1.R"),
    ("rightThumbProximal", "finger_proximal_1.R"),
    ("rightThumbDistal", "finger_distal_1.R"),
    ("rightIndexProximal", "finger_proximal_2.R"),
    ("rightIndexIntermediate", "finger_middle_2.R"),
    ("rightIndexDistal", "finger_distal_2.R"),
    ("rightMiddleProximal", "finger_proximal_3.R"),
    ("rightMiddleIntermediate", "finger_middle_3.R"),
    ("rightMiddleDistal", "finger_distal_3.R"),
    ("rightRingProximal", "finger_proximal_4.R"),
    ("rightRingIntermediate", "finger_middle_4.R"),
    ("rightRingDistal", "finger_distal_4.R"),
    ("rightLittleProximal", "finger_proximal_5.R"),
    ("rightLittleIntermediate", "finger_middle_5.R"),
    ("rightLittleDistal", "finger_distal_5.R"),
];

/// Resolves an Ajian 51-joint (or VRM/Mixamo alias) bone name to its canonical
/// Genny anatomy bone name. Returns `None` for unmapped joints.
pub fn retarget_ajian_joint_name(name: &str) -> Option<&'static str> {
    let trimmed = name.trim();
    let key = trimmed.strip_prefix("mixamorig:").unwrap_or(trimmed);
    for &(src, dst) in AJIAN_51_TO_GENNY_MAP {
        if key.eq_ignore_ascii_case(src) {
            return Some(dst);
        }
    }
    for &(src, dst) in AJIAN_CAMEL_ALIASES {
        if key.eq_ignore_ascii_case(src) {
            return Some(dst);
        }
    }
    None
}

/// Resolved BVH joint indices required by [`audit_bvh_clip`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BvhAuditMapping {
    pub root: usize,
    pub left_foot: usize,
    pub right_foot: usize,
    pub head: Option<usize>,
}

/// Maps every recognized joint in a BVH [`Skeleton`] to its canonical Genny
/// anatomy bone name using [`retarget_ajian_joint_name`].
pub fn retarget_bvh_skeleton_map(skel: &Skeleton) -> Vec<(usize, &'static str)> {
    skel.names
        .iter()
        .enumerate()
        .filter_map(|(idx, name)| retarget_ajian_joint_name(name).map(|genny| (idx, genny)))
        .collect()
}

fn strip_rig_prefix_ci(name: &str) -> &str {
    let trimmed = name.trim();
    const PREFIX: &str = "mixamorig:";
    match trimmed.get(..PREFIX.len()) {
        Some(head) if head.eq_ignore_ascii_case(PREFIX) => &trimmed[PREFIX.len()..],
        _ => trimmed,
    }
}

fn matches_any_ci(name: &str, aliases: &[&str]) -> bool {
    let key = strip_rig_prefix_ci(name);
    aliases.iter().any(|alias| key.eq_ignore_ascii_case(alias))
}

/// Detects the root, left foot, right foot, and optional head joint indices of
/// a BVH [`Skeleton`] using [`retarget_ajian_joint_name`] and common aliases.
pub fn detect_bvh_audit_mapping(skel: &Skeleton) -> Option<BvhAuditMapping> {
    let mut root = None;
    let mut left_foot = None;
    let mut right_foot = None;
    let mut head = None;

    for (idx, name) in skel.names.iter().enumerate() {
        let canonical = retarget_ajian_joint_name(name);
        if root.is_none()
            && (canonical == Some("sacrum")
                || matches_any_ci(name, &["Hips", "Root", "Pelvis", "sacrum"]))
        {
            root = Some(idx);
        }
        if left_foot.is_none()
            && (canonical == Some("talus.L")
                || matches_any_ci(
                    name,
                    &[
                        "LeftFoot",
                        "L_Foot",
                        "Left_Foot",
                        "LeftAnkle",
                        "L_Ankle",
                        "Left_Ankle",
                        "talus.L",
                    ],
                ))
        {
            left_foot = Some(idx);
        }
        if right_foot.is_none()
            && (canonical == Some("talus.R")
                || matches_any_ci(
                    name,
                    &[
                        "RightFoot",
                        "R_Foot",
                        "Right_Foot",
                        "RightAnkle",
                        "R_Ankle",
                        "Right_Ankle",
                        "talus.R",
                    ],
                ))
        {
            right_foot = Some(idx);
        }
        if head.is_none()
            && (canonical == Some("skull") || matches_any_ci(name, &["Head", "skull"]))
        {
            head = Some(idx);
        }
    }

    Some(BvhAuditMapping {
        root: root?,
        left_foot: left_foot?,
        right_foot: right_foot?,
        head,
    })
}

const BVH_CONTACT_HEIGHT_MARGIN_M: f32 = 0.05;
const BVH_CONTACT_MAX_VERT_SPEED_MPS: f32 = 0.25;
/// Maximum calibrated ankle-to-floor offset derived from a BVH clip.
/// Anchored to [`crate::own::ANKLE`] (8 cm) with modest slack for taller rigs
/// while keeping hovering feet airborne.
const BVH_MAX_ANKLE_HEIGHT_OFFSET_M: f32 = crate::own::ANKLE + 0.02;

fn is_descendant_of(skel: &Skeleton, joint: usize, ancestor: usize) -> bool {
    let mut cur = skel.parents.get(joint).copied().flatten();
    let mut steps = 0usize;
    while let Some(p) = cur {
        if p == ancestor {
            return true;
        }
        steps += 1;
        if steps >= skel.parents.len() {
            return false;
        }
        cur = skel.parents.get(p).copied().flatten();
    }
    false
}

fn detect_bvh_toe_joints(skel: &Skeleton, mapping: &BvhAuditMapping) -> (Option<usize>, Option<usize>) {
    let mut left_toe = None;
    let mut right_toe = None;
    for (idx, name) in skel.names.iter().enumerate() {
        let canonical = retarget_ajian_joint_name(name);
        if left_toe.is_none()
            && is_descendant_of(skel, idx, mapping.left_foot)
            && (canonical == Some("toe_phalanx_proximal_3.L")
                || matches_any_ci(
                    name,
                    &[
                        "LeftToeBase",
                        "L_Toe",
                        "LeftToe",
                        "Left_Toe",
                        "leftToes",
                        "LeftToeEnd",
                        "toe_phalanx_proximal_3.L",
                    ],
                ))
        {
            left_toe = Some(idx);
        }
        if right_toe.is_none()
            && is_descendant_of(skel, idx, mapping.right_foot)
            && (canonical == Some("toe_phalanx_proximal_3.R")
                || matches_any_ci(
                    name,
                    &[
                        "RightToeBase",
                        "R_Toe",
                        "RightToe",
                        "Right_Toe",
                        "rightToes",
                        "RightToeEnd",
                        "toe_phalanx_proximal_3.R",
                    ],
                ))
        {
            right_toe = Some(idx);
        }
    }
    (left_toe, right_toe)
}

fn finite_difference_scalar_velocity(values: &[f32], index: usize, dt: f32) -> Option<f32> {
    let curr = *values.get(index)?;
    if !curr.is_finite() {
        return None;
    }
    if values.len() < 2 || !dt.is_finite() || dt <= 0.0 {
        return Some(0.0);
    }
    let (delta, span) = if index == 0 {
        (values[1] - curr, dt)
    } else if index + 1 == values.len() {
        (curr - values[index - 1], dt)
    } else {
        (values[index + 1] - values[index - 1], 2.0 * dt)
    };
    if delta.is_finite() {
        Some(delta / span)
    } else {
        None
    }
}

fn calibrate_ankle_height_offset(
    left_heights: &[f32],
    right_heights: &[f32],
    dt: f32,
    cfg: &AuditConfig,
) -> f32 {
    if !cfg.floor_y.is_finite() {
        return 0.0;
    }
    let mut min_quiet_offset = f32::INFINITY;
    for heights in [left_heights, right_heights] {
        for (i, &h) in heights.iter().enumerate() {
            if !h.is_finite() {
                continue;
            }
            let rel = h - cfg.floor_y;
            if rel > BVH_MAX_ANKLE_HEIGHT_OFFSET_M {
                continue;
            }
            let Some(vy) = finite_difference_scalar_velocity(heights, i, dt) else {
                continue;
            };
            if vy.abs() <= BVH_CONTACT_MAX_VERT_SPEED_MPS {
                min_quiet_offset = min_quiet_offset.min(rel.max(0.0));
            }
        }
    }
    if min_quiet_offset.is_finite() {
        min_quiet_offset.clamp(0.0, BVH_MAX_ANKLE_HEIGHT_OFFSET_M)
    } else {
        0.0
    }
}

fn infer_foot_contact(
    heights: &[f32],
    index: usize,
    dt: f32,
    cfg: &AuditConfig,
    ankle_offset_m: f32,
) -> bool {
    let Some(h) = heights.get(index).copied() else {
        return false;
    };
    if !h.is_finite() || !cfg.floor_y.is_finite() || !ankle_offset_m.is_finite() {
        return false;
    }
    if h > cfg.floor_y + ankle_offset_m + BVH_CONTACT_HEIGHT_MARGIN_M {
        return false;
    }
    let Some(vy) = finite_difference_scalar_velocity(heights, index, dt) else {
        return false;
    };
    // Infer ground contact independently of horizontal speed so fast sliding feet
    // remain eligible for foot-skate detection.
    vy.abs() <= BVH_CONTACT_MAX_VERT_SPEED_MPS
}

/// Evaluates forward kinematics for every frame of a BVH [`Clip`] against its
/// [`Skeleton`], infers planted-foot contacts and airborne spans, and audits
/// the resulting motion via [`audit_clip`].
pub fn audit_bvh_clip(
    skel: &Skeleton,
    clip: &Clip,
    cfg: &AuditConfig,
) -> Result<ClipPhysicsReport, String> {
    let joint_count = skel.len();
    if joint_count == 0 {
        return Err("BVH skeleton contains no joints".to_string());
    }
    if skel.parents.len() != joint_count || skel.offsets.len() != joint_count {
        return Err("BVH skeleton arrays have mismatched lengths".to_string());
    }
    for (j, parent) in skel.parents.iter().enumerate() {
        if let Some(p) = *parent {
            if p >= joint_count || p >= j {
                return Err(format!(
                    "BVH skeleton joint {j} has invalid or out-of-order parent {p}"
                ));
            }
        }
    }
    if !clip.fps.is_finite() || clip.fps <= 0.0 {
        return Err(format!("BVH clip has invalid fps {}", clip.fps));
    }
    if clip.root.len() != clip.rot.len() {
        return Err(format!(
            "BVH clip root length ({}) does not match rot length ({})",
            clip.root.len(),
            clip.rot.len()
        ));
    }

    let mapping = detect_bvh_audit_mapping(skel).ok_or_else(|| {
        "could not detect root, left_foot, and right_foot joints in BVH skeleton".to_string()
    })?;
    let (left_toe, right_toe) = detect_bvh_toe_joints(skel, &mapping);

    let frame_count = clip.len();
    if frame_count == 0 {
        return Ok(audit_clip(&[], cfg));
    }

    let mut globals = Globals::default();
    let mut root_positions = Vec::with_capacity(frame_count);
    let mut left_foot_positions = Vec::with_capacity(frame_count);
    let mut right_foot_positions = Vec::with_capacity(frame_count);
    let mut left_contact_heights = Vec::with_capacity(frame_count);
    let mut right_contact_heights = Vec::with_capacity(frame_count);
    let mut head_rotations = Vec::with_capacity(frame_count);

    for (frame_idx, (root_pos, local_rot)) in clip.root.iter().zip(clip.rot.iter()).enumerate() {
        if local_rot.len() != joint_count {
            return Err(format!(
                "BVH frame {frame_idx} has {} joint rotations, expected {joint_count}",
                local_rot.len()
            ));
        }
        skel.fk(*root_pos, local_rot, &mut globals);
        let lf = globals.pos[mapping.left_foot];
        let rf = globals.pos[mapping.right_foot];
        let lh = left_toe.map_or(lf.y, |idx| lf.y.min(globals.pos[idx].y));
        let rh = right_toe.map_or(rf.y, |idx| rf.y.min(globals.pos[idx].y));
        root_positions.push(globals.pos[mapping.root]);
        left_foot_positions.push(lf);
        right_foot_positions.push(rf);
        left_contact_heights.push(lh);
        right_contact_heights.push(rh);
        head_rotations.push(mapping.head.map(|idx| globals.rot[idx]));
    }

    let dt = 1.0 / clip.fps;
    let ankle_offset_m =
        calibrate_ankle_height_offset(&left_contact_heights, &right_contact_heights, dt, cfg);
    let mut audit_frames = Vec::with_capacity(frame_count);
    for i in 0..frame_count {
        let left_contact =
            infer_foot_contact(&left_contact_heights, i, dt, cfg, ankle_offset_m);
        let right_contact =
            infer_foot_contact(&right_contact_heights, i, dt, cfg, ankle_offset_m);
        audit_frames.push(AuditFrame {
            time_s: i as f32 * dt,
            root_pos: root_positions[i],
            left_foot_pos: left_foot_positions[i],
            right_foot_pos: right_foot_positions[i],
            left_contact,
            right_contact,
            airborne: !left_contact && !right_contact,
            head_rot: head_rotations[i],
        });
    }

    Ok(audit_clip(&audit_frames, cfg))
}

/// Conversational upper-body gesture primitives for timed dialogue layering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DialogueGestureKind {
    Point,
    ShowWidth,
    Emphasize,
    Wave,
    Nod,
    WeightShift,
}

/// Timed conversational gesture pulse in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DialogueGestureEvent {
    pub kind: DialogueGestureKind,
    pub start_s: f32,
    pub duration_s: f32,
    pub amplitude: f32,
}

/// Evaluates a smooth `C^1` raised-cosine (Hann) envelope in `[0.0, 1.0]` at
/// time `t`. Returns `0.0` outside `[start_s, start_s + duration_s]` or on any
/// non-finite / non-positive input.
pub fn evaluate_gesture_envelope(t: f32, ev: &DialogueGestureEvent) -> f32 {
    if !t.is_finite()
        || !ev.start_s.is_finite()
        || !ev.duration_s.is_finite()
        || !ev.amplitude.is_finite()
        || ev.duration_s <= 0.0
        || ev.amplitude <= 0.0
    {
        return 0.0;
    }
    let u = (t - ev.start_s) / ev.duration_s;
    if !(0.0..=1.0).contains(&u) {
        return 0.0;
    }
    let hann = 0.5 * (1.0 - (TAU * u).cos());
    (hann * ev.amplitude.clamp(0.0, 1.0)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::f32::consts::PI;

    fn frame_at(t: f32, root_y: f32, lx: f32, ly: f32, rx: f32, ry: f32) -> AuditFrame {
        AuditFrame {
            time_s: t,
            root_pos: Vec3::new(0.0, root_y, t),
            left_foot_pos: Vec3::new(lx, ly, t),
            right_foot_pos: Vec3::new(rx, ry, t),
            left_contact: ly <= 0.01,
            right_contact: ry <= 0.01,
            airborne: false,
            head_rot: Some(Quat::IDENTITY),
        }
    }

    #[test]
    fn empty_and_single_frame_clips_are_safe() {
        let cfg = AuditConfig::default();
        let empty = audit_clip(&[], &cfg);
        assert!(empty.passed);
        assert_eq!(empty.frame_count, 0);
        assert_eq!(empty.duration_s, 0.0);

        let one = audit_clip(&[frame_at(0.25, 0.9, -0.1, 0.0, 0.1, 0.0)], &cfg);
        assert!(one.passed);
        assert_eq!(one.frame_count, 1);
        assert_eq!(one.duration_s, 0.0);
    }

    #[test]
    fn clean_walk_passes_all_invariants() {
        let cfg = AuditConfig::default();
        let dt = 1.0 / 60.0;
        let mut frames = Vec::with_capacity(60);
        for i in 0..60 {
            let t = i as f32 * dt;
            // Left foot planted at ( -0.1, 0.0, 0.0 ), right foot swings cleanly above floor.
            let swing_z = t * 1.2;
            let swing_y = 0.05 + 0.06 * (PI * (i as f32 / 59.0)).sin();
            frames.push(AuditFrame {
                time_s: t,
                root_pos: Vec3::new(0.0, 0.92, t * 0.6),
                left_foot_pos: Vec3::new(-0.1, 0.0, 0.0),
                right_foot_pos: Vec3::new(0.1, swing_y, swing_z),
                left_contact: true,
                right_contact: false,
                airborne: false,
                head_rot: Some(Quat::from_rotation_y(0.15 * (t * 2.0).sin())),
            });
        }
        let report = audit_clip(&frames, &cfg);
        assert!(report.passed, "expected clean walk to pass: {:?}", report.issues);
        assert!(
            report.max_penetration_m < 1e-6,
            "unexpected floor penetration: {}",
            report.max_penetration_m
        );
        assert!(report.max_foot_skate_mps < 1e-5);
        assert_eq!(report.joint_flip_count, 0);
    }

    #[test]
    fn floor_clipping_and_foot_skate_are_detected() {
        let cfg = AuditConfig::default();
        let frames = vec![
            AuditFrame {
                time_s: 0.0,
                root_pos: Vec3::new(0.0, 0.9, 0.0),
                left_foot_pos: Vec3::new(-0.1, 0.0, 0.0),
                right_foot_pos: Vec3::new(0.1, 0.0, 0.0),
                left_contact: true,
                right_contact: true,
                airborne: false,
                head_rot: None,
            },
            AuditFrame {
                time_s: 0.1,
                root_pos: Vec3::new(0.0, 0.85, 0.2),
                left_foot_pos: Vec3::new(-0.1, -0.05, 0.15),
                right_foot_pos: Vec3::new(0.1, 0.0, 0.0),
                left_contact: true,
                right_contact: true,
                airborne: false,
                head_rot: None,
            },
        ];
        let report = audit_clip(&frames, &cfg);
        assert!(!report.passed);
        assert!((report.max_penetration_m - 0.05).abs() < 1e-4);
        assert!((report.max_foot_skate_mps - 1.5).abs() < 1e-3);
        assert!(report.issues.iter().any(|x| x.kind == AuditIssueKind::FloorPenetration));
        assert!(report.issues.iter().any(|x| x.kind == AuditIssueKind::FootSkate));
    }

    #[test]
    fn ballistic_jump_passes_and_broken_gravity_fails() {
        let cfg = AuditConfig::default();
        let dt = 1.0 / 60.0;
        let g = cfg.gravity;
        let v0 = 4.0_f32;
        let y0 = 1.0_f32;

        let ballistic: Vec<AuditFrame> = (0..30)
            .map(|i| {
                let t = i as f32 * dt;
                let y = y0 + v0 * t - 0.5 * g * t * t;
                AuditFrame {
                    time_s: t,
                    root_pos: Vec3::new(0.0, y, t),
                    left_foot_pos: Vec3::new(-0.1, y - 0.8, t),
                    right_foot_pos: Vec3::new(0.1, y - 0.8, t),
                    left_contact: false,
                    right_contact: false,
                    airborne: true,
                    head_rot: None,
                }
            })
            .collect();
        let ok_report = audit_clip(&ballistic, &cfg);
        assert!(ok_report.passed, "ballistic parabola failed: {:?}", ok_report.issues);
        assert!(ok_report.gravity_rmse_mps2 < 0.05);

        // Zero-gravity linear float in mid-air violates gravity.
        let float_jump: Vec<AuditFrame> = (0..20)
            .map(|i| {
                let t = i as f32 * dt;
                AuditFrame {
                    time_s: t,
                    root_pos: Vec3::new(0.0, 1.5 + 0.5 * t, t),
                    left_foot_pos: Vec3::new(-0.1, 0.7, t),
                    right_foot_pos: Vec3::new(0.1, 0.7, t),
                    left_contact: false,
                    right_contact: false,
                    airborne: true,
                    head_rot: None,
                }
            })
            .collect();
        let bad_report = audit_clip(&float_jump, &cfg);
        assert!(!bad_report.passed);
        assert!((bad_report.gravity_rmse_mps2 - g).abs() < 0.1);
        assert!(bad_report.issues.iter().any(|x| x.kind == AuditIssueKind::GravityResidual));
    }

    #[test]
    fn joint_flip_non_monotonic_and_nan_safety() {
        let cfg = AuditConfig::default();
        let frames = vec![
            AuditFrame {
                time_s: 0.0,
                root_pos: Vec3::new(0.0, 1.0, 0.0),
                left_foot_pos: Vec3::new(-0.1, 0.0, 0.0),
                right_foot_pos: Vec3::new(0.1, 0.0, 0.0),
                left_contact: true,
                right_contact: true,
                airborne: false,
                head_rot: Some(Quat::IDENTITY),
            },
            AuditFrame {
                time_s: 0.016,
                root_pos: Vec3::new(0.0, 1.0, 0.0),
                left_foot_pos: Vec3::new(-0.1, 0.0, 0.0),
                right_foot_pos: Vec3::new(0.1, 0.0, 0.0),
                left_contact: true,
                right_contact: true,
                airborne: false,
                head_rot: Some(Quat::from_rotation_y(PI)),
            },
            AuditFrame {
                time_s: 0.010, // non-monotonic regression
                root_pos: Vec3::new(0.0, 1.0, 0.0),
                left_foot_pos: Vec3::new(-0.1, 0.0, 0.0),
                right_foot_pos: Vec3::new(0.1, 0.0, 0.0),
                left_contact: true,
                right_contact: true,
                airborne: false,
                head_rot: Some(Quat::IDENTITY),
            },
            AuditFrame {
                time_s: 0.032,
                root_pos: Vec3::new(f32::NAN, 1.0, 0.0),
                left_foot_pos: Vec3::new(-0.1, 0.0, 0.0),
                right_foot_pos: Vec3::new(0.1, 0.0, 0.0),
                left_contact: true,
                right_contact: true,
                airborne: false,
                head_rot: None,
            },
        ];
        let report = audit_clip(&frames, &cfg);
        assert!(!report.passed);
        assert_eq!(report.joint_flip_count, 1);
        assert!(report.max_penetration_m.is_finite());
        assert!(report.max_foot_skate_mps.is_finite());
        assert!(report.gravity_rmse_mps2.is_finite());
        assert!(report.duration_s.is_finite());
        assert!(report.issues.iter().any(|x| x.kind == AuditIssueKind::JointFlip));
        assert!(report.issues.iter().any(|x| x.kind == AuditIssueKind::NonMonotonicTime));
        assert!(report.issues.iter().any(|x| x.kind == AuditIssueKind::NonFinite));
    }

    #[test]
    fn ajian_51_to_genny_map_has_51_unique_joints_and_resolves() {
        assert_eq!(AJIAN_51_TO_GENNY_MAP.len(), 51);
        assert_eq!(AJIAN_51_TO_GENNY_MAP[0].0, "Hips");
        assert_eq!(AJIAN_51_TO_GENNY_MAP[50].0, "RightHandPinky3");

        let src_unique: HashSet<&str> = AJIAN_51_TO_GENNY_MAP.iter().map(|(s, _)| *s).collect();
        let dst_unique: HashSet<&str> = AJIAN_51_TO_GENNY_MAP.iter().map(|(_, d)| *d).collect();
        assert_eq!(src_unique.len(), 51);
        assert_eq!(dst_unique.len(), 51);

        assert_eq!(retarget_ajian_joint_name("Hips"), Some("sacrum"));
        assert_eq!(retarget_ajian_joint_name("mixamorig:LeftUpLeg"), Some("femur.L"));
        assert_eq!(retarget_ajian_joint_name("RightHandPinky3"), Some("finger_distal_5.R"));
        assert_eq!(retarget_ajian_joint_name("leftLittleDistal"), Some("finger_distal_5.L"));
        assert_eq!(retarget_ajian_joint_name("UnknownBone"), None);
    }

    #[test]
    fn gesture_envelope_is_smooth_bounded_and_nan_safe() {
        let ev = DialogueGestureEvent {
            kind: DialogueGestureKind::Emphasize,
            start_s: 1.0,
            duration_s: 0.8,
            amplitude: 0.9,
        };
        assert_eq!(evaluate_gesture_envelope(0.5, &ev), 0.0);
        assert!(evaluate_gesture_envelope(1.0, &ev).abs() < 1e-6);
        assert!((evaluate_gesture_envelope(1.4, &ev) - 0.9).abs() < 1e-6);
        assert!(evaluate_gesture_envelope(1.8, &ev).abs() < 1e-6);
        assert_eq!(evaluate_gesture_envelope(2.2, &ev), 0.0);

        // Monotone rise on first half and smooth C1 ramp.
        let mut prev = 0.0;
        for step in 1..=10 {
            let t = 1.0 + 0.4 * (step as f32 / 10.0);
            let v = evaluate_gesture_envelope(t, &ev);
            assert!(v >= prev && v <= 1.0);
            prev = v;
        }

        // NaN / invalid event safety.
        assert_eq!(evaluate_gesture_envelope(f32::NAN, &ev), 0.0);
        let bad = DialogueGestureEvent {
            kind: DialogueGestureKind::Nod,
            start_s: 0.0,
            duration_s: 0.0,
            amplitude: 1.0,
        };
        assert_eq!(evaluate_gesture_envelope(0.0, &bad), 0.0);
    }

    fn build_test_bvh(frame_time: f32, frame_rows: &[(f32, f32, f32, f32)]) -> String {
        let mut s = String::from(
            "HIERARCHY\n\
             ROOT Hips\n\
             {\n\
               OFFSET 0.0 0.90 0.0\n\
               CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n\
               JOINT Spine\n\
               {\n\
                 OFFSET 0.0 0.15 0.0\n\
                 CHANNELS 3 Zrotation Xrotation Yrotation\n\
                 JOINT Head\n\
                 {\n\
                   OFFSET 0.0 0.50 0.0\n\
                   CHANNELS 3 Zrotation Xrotation Yrotation\n\
                   End Site\n\
                   {\n\
                     OFFSET 0.0 0.20 0.0\n\
                   }\n\
                 }\n\
               }\n\
               JOINT LeftUpLeg\n\
               {\n\
                 OFFSET -0.10 -0.05 0.0\n\
                 CHANNELS 3 Zrotation Xrotation Yrotation\n\
                 JOINT LeftLeg\n\
                 {\n\
                   OFFSET 0.0 -0.45 0.0\n\
                   CHANNELS 3 Zrotation Xrotation Yrotation\n\
                   JOINT LeftFoot\n\
                   {\n\
                     OFFSET 0.0 -0.40 0.0\n\
                     CHANNELS 3 Zrotation Xrotation Yrotation\n\
                     End Site\n\
                     {\n\
                       OFFSET 0.0 0.0 0.15\n\
                     }\n\
                   }\n\
                 }\n\
               }\n\
               JOINT RightUpLeg\n\
               {\n\
                 OFFSET 0.10 -0.05 0.0\n\
                 CHANNELS 3 Zrotation Xrotation Yrotation\n\
                 JOINT RightLeg\n\
                 {\n\
                   OFFSET 0.0 -0.45 0.0\n\
                   CHANNELS 3 Zrotation Xrotation Yrotation\n\
                   JOINT RightFoot\n\
                   {\n\
                     OFFSET 0.0 -0.40 0.0\n\
                     CHANNELS 3 Zrotation Xrotation Yrotation\n\
                     End Site\n\
                     {\n\
                       OFFSET 0.0 0.0 0.15\n\
                     }\n\
                   }\n\
                 }\n\
               }\n\
             }\n\
             MOTION\n",
        );
        s.push_str(&format!("Frames: {}\n", frame_rows.len()));
        s.push_str(&format!("Frame Time: {frame_time}\n"));
        for &(hip_y, head_yaw_deg, right_hip_rx_deg, right_knee_rx_deg) in frame_rows {
            // Hips(6) Spine(3) Head(3) LeftUpLeg(3) LeftLeg(3) LeftFoot(3) RightUpLeg(3) RightLeg(3) RightFoot(3)
            s.push_str(&format!(
                "0.0 {hip_y} 0.0 0.0 0.0 0.0  0.0 0.0 0.0  0.0 0.0 {head_yaw_deg}  \
                 0.0 0.0 0.0  0.0 0.0 0.0  0.0 0.0 0.0  \
                 0.0 {right_hip_rx_deg} 0.0  0.0 {right_knee_rx_deg} 0.0  0.0 0.0 0.0\n"
            ));
        }
        s
    }

    #[test]
    fn bvh_clean_walk_passes_audit() {
        let rows = [
            (0.90, 0.0, -30.0, 20.0),
            (0.90, 1.0, -35.0, 25.0),
            (0.90, 2.0, -40.0, 30.0),
            (0.90, 1.0, -35.0, 25.0),
            (0.90, 0.0, -30.0, 20.0),
        ];
        let bvh_text = build_test_bvh(0.05, &rows);
        let (skel, clip) = crate::bvh::parse(&bvh_text, 1.0).expect("valid test BVH");
        let report = audit_bvh_clip(&skel, &clip, &AuditConfig::default()).expect("audit ok");
        assert!(report.passed, "expected BVH walk to pass: {:?}", report.issues);
        assert_eq!(report.frame_count, 5);
        assert!(
            report.max_penetration_m < 1e-6,
            "unexpected floor penetration: {}",
            report.max_penetration_m
        );
        assert!(report.max_foot_skate_mps < 1e-5);
    }

    #[test]
    fn bvh_floor_penetration_fails_with_exact_frame_and_time() {
        let rows = [
            (0.90, 0.0, 0.0, 0.0),
            (0.90, 0.0, 0.0, 0.0),
            (0.80, 0.0, 0.0, 0.0), // frame 2 at t = 0.10 s penetrates 0.10 m below floor
            (0.90, 0.0, 0.0, 0.0),
        ];
        let bvh_text = build_test_bvh(0.05, &rows);
        let (skel, clip) = crate::bvh::parse(&bvh_text, 1.0).expect("valid test BVH");
        let report = audit_bvh_clip(&skel, &clip, &AuditConfig::default()).expect("audit ok");
        assert!(!report.passed);
        assert!((report.max_penetration_m - 0.10).abs() < 1e-4);
        let pen_issues: Vec<&AuditIssue> = report
            .issues
            .iter()
            .filter(|issue| issue.kind == AuditIssueKind::FloorPenetration)
            .collect();
        assert_eq!(pen_issues.len(), 1);
        assert_eq!(pen_issues[0].frame_index, 2);
        assert!((pen_issues[0].time_s - 0.10).abs() < 1e-6);
    }

    #[test]
    fn retarget_bvh_skeleton_map_and_aliases_resolve_ajian_joints() {
        let rows = [(0.90, 0.0, 0.0, 0.0)];
        let bvh_text = build_test_bvh(0.05, &rows);
        let (mut skel, _) = crate::bvh::parse(&bvh_text, 1.0).expect("valid test BVH");
        skel.names.push("CustomAccessory".to_string());
        skel.parents.push(Some(0));
        skel.offsets.push(Vec3::ZERO);

        let mapped = retarget_bvh_skeleton_map(&skel);
        assert_eq!(mapped.len(), 9);
        assert!(mapped.contains(&(0, "sacrum")));
        assert!(mapped.contains(&(1, "lumbar_5")));
        assert!(mapped.contains(&(2, "skull")));
        assert!(mapped.contains(&(3, "femur.L")));
        assert!(mapped.contains(&(4, "tibia.L")));
        assert!(mapped.contains(&(5, "talus.L")));
        assert!(mapped.contains(&(6, "femur.R")));
        assert!(mapped.contains(&(7, "tibia.R")));
        assert!(mapped.contains(&(8, "talus.R")));
        assert!(!mapped.iter().any(|(idx, _)| *idx == 9));

        let alias_skel = Skeleton {
            names: vec![
                "Root".to_string(),
                "L_Foot".to_string(),
                "RightAnkle".to_string(),
                "Head".to_string(),
            ],
            parents: vec![None, Some(0), Some(0), Some(0)],
            offsets: vec![Vec3::ZERO; 4],
        };
        assert_eq!(
            detect_bvh_audit_mapping(&alias_skel),
            Some(BvhAuditMapping {
                root: 0,
                left_foot: 1,
                right_foot: 2,
                head: Some(3),
            })
        );
    }

    #[test]
    fn bvh_fast_skating_foot_is_detected() {
        let skel = Skeleton {
            names: vec![
                "Hips".to_string(),
                "LeftFoot".to_string(),
                "RightUpLeg".to_string(),
                "RightFoot".to_string(),
            ],
            parents: vec![None, Some(0), Some(0), Some(2)],
            offsets: vec![
                Vec3::ZERO,
                Vec3::new(-0.10, -0.90, 0.0),
                Vec3::new(0.10, -0.90, 0.50),
                Vec3::new(0.0, 0.0, -0.50),
            ],
        };
        let fps = 20.0_f32;
        let dt = 1.0 / fps;
        let omega = 2.4_f32; // r = 0.50 m -> ~1.2 m/s horizontal speed (>> 0.45 m/s)
        let frames = 10_usize;
        let root = vec![Vec3::new(0.0, 0.90, 0.0); frames];
        let rot: Vec<Vec<Quat>> = (0..frames)
            .map(|i| {
                let yaw = omega * (i as f32 * dt);
                vec![
                    Quat::IDENTITY,
                    Quat::IDENTITY,
                    Quat::from_rotation_y(yaw),
                    Quat::IDENTITY,
                ]
            })
            .collect();
        let clip = Clip {
            fps,
            root,
            rot,
        };
        let report = audit_bvh_clip(&skel, &clip, &AuditConfig::default()).expect("audit ok");
        assert!(
            !report.passed,
            "fast grounded sliding foot must fail skating audit, got {report:?}"
        );
        assert!(
            report.max_foot_skate_mps > 1.0,
            "expected > 1.0 m/s foot skate, got {}",
            report.max_foot_skate_mps
        );
        assert!(
            report.issues.iter().any(|x| x.kind == AuditIssueKind::FootSkate),
            "expected FootSkate issue, got {:?}",
            report.issues
        );
    }

    fn build_ankle_pivot_clip(
        floor_y: f32,
        ankle_above_floor: f32,
        include_toes: bool,
        slide_speed_mps: f32,
    ) -> (Skeleton, Clip) {
        let mut names = vec!["Hips".to_string(), "LeftFoot".to_string()];
        let mut parents = vec![None, Some(0)];
        let mut offsets = vec![Vec3::ZERO, Vec3::new(-0.10, ankle_above_floor - 0.90, 0.0)];
        if include_toes {
            names.push("LeftToeBase".to_string());
            parents.push(Some(1));
            offsets.push(Vec3::new(0.0, 0.025 - crate::own::ANKLE, 0.13));
        }
        let right_foot_idx = names.len();
        names.push("RightFoot".to_string());
        parents.push(Some(0));
        offsets.push(Vec3::new(0.10, ankle_above_floor - 0.90, 0.0));
        if include_toes {
            names.push("RightToeBase".to_string());
            parents.push(Some(right_foot_idx));
            offsets.push(Vec3::new(0.0, 0.025 - crate::own::ANKLE, 0.13));
        }
        let joint_count = names.len();
        let skel = Skeleton { names, parents, offsets };
        let fps = 20.0_f32;
        let dt = 1.0 / fps;
        let frames = 10_usize;
        let root = (0..frames)
            .map(|i| Vec3::new(slide_speed_mps * (i as f32 * dt), floor_y + 0.90, 0.0))
            .collect();
        let rot = vec![vec![Quat::IDENTITY; joint_count]; frames];
        (skel, Clip { fps, root, rot })
    }

    #[test]
    fn bvh_standing_ankle_pivot_8cm_is_grounded_not_airborne() {
        for include_toes in [false, true] {
            let (skel, clip) = build_ankle_pivot_clip(0.0, crate::own::ANKLE, include_toes, 0.0);
            let report = audit_bvh_clip(&skel, &clip, &AuditConfig::default()).expect("audit ok");
            assert!(
                report.passed,
                "stationary 8cm ankle-pivot rig (toes={include_toes}) must be grounded, got {:?}",
                report.issues
            );
            assert_eq!(report.gravity_rmse_mps2, 0.0);
        }

        // Elevated floor preserves ankle-relative calibration.
        let (skel, clip) = build_ankle_pivot_clip(1.0, crate::own::ANKLE, false, 0.0);
        let cfg = AuditConfig { floor_y: 1.0, ..Default::default() };
        let report = audit_bvh_clip(&skel, &clip, &cfg).expect("audit ok");
        assert!(report.passed, "elevated floor ankle-pivot failed: {:?}", report.issues);

        // Truly floating rig well above ankle height stays airborne and fails gravity audit.
        let (floating_skel, floating_clip) = build_ankle_pivot_clip(0.0, 0.50, false, 0.0);
        let floating =
            audit_bvh_clip(&floating_skel, &floating_clip, &AuditConfig::default()).expect("ok");
        assert!(!floating.passed);
        assert!(
            floating.issues.iter().any(|x| x.kind == AuditIssueKind::GravityResidual),
            "floating rig should remain airborne and fail gravity audit, got {:?}",
            floating.issues
        );
    }

    #[test]
    fn bvh_sliding_ankle_pivot_8cm_flags_foot_skate() {
        for include_toes in [false, true] {
            let (skel, clip) = build_ankle_pivot_clip(0.0, crate::own::ANKLE, include_toes, 1.0);
            let report = audit_bvh_clip(&skel, &clip, &AuditConfig::default()).expect("audit ok");
            assert!(
                !report.passed,
                "sliding 8cm ankle-pivot rig (toes={include_toes}) must fail skating audit"
            );
            assert!(
                report.max_foot_skate_mps > 0.9,
                "expected ~1.0 m/s skate (toes={include_toes}), got {}",
                report.max_foot_skate_mps
            );
            assert!(
                report.issues.iter().any(|x| x.kind == AuditIssueKind::FootSkate),
                "expected FootSkate issue (toes={include_toes}), got {:?}",
                report.issues
            );
        }
    }
}
