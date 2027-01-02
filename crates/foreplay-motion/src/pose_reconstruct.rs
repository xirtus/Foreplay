// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Clean-room sparse-keyframe motion reconstruction, contact anchoring,
//! ballistic airborne enforcement, and conversational gesture layering.

use crate::clip_audit::{
    AuditConfig, AuditFrame, ClipPhysicsReport, DialogueGestureEvent, DialogueGestureKind,
    audit_clip, evaluate_gesture_envelope,
};
use bevy_math::{Quat, Vec3};

const WEIGHT_SHIFT_MAX_M: f32 = 0.06;
const NOD_MAX_RAD: f32 = 0.25;
const MAX_RECONSTRUCT_FRAMES: usize = 10_000_000;

/// Target sparse keyframe budget for motion reconstruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KeyPoseBudget {
    Compact7,
    Standard13,
    Detailed21,
    Custom(usize),
}

impl KeyPoseBudget {
    /// Returns the number of sparse key poses in this budget.
    pub const fn key_count(self) -> usize {
        match self {
            Self::Compact7 => 7,
            Self::Standard13 => 13,
            Self::Detailed21 => 21,
            Self::Custom(n) => n,
        }
    }
}

/// Sparse key pose specifying root, foot, contact, flight, and head state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SparseKeyPose {
    pub time_s: f32,
    pub root_pos: Vec3,
    pub left_foot: Vec3,
    pub right_foot: Vec3,
    pub left_contact: bool,
    pub right_contact: bool,
    pub airborne: bool,
    pub head_rot: Quat,
}

/// Configuration for [`reconstruct_motion`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReconstructConfig {
    pub fps: f32,
    pub floor_y: f32,
    pub gravity: f32,
    pub lock_planted_feet: bool,
    pub enforce_ballistic_airborne: bool,
}

impl Default for ReconstructConfig {
    fn default() -> Self {
        Self {
            fps: 60.0,
            floor_y: 0.0,
            gravity: 9.80665,
            lock_planted_feet: true,
            enforce_ballistic_airborne: true,
        }
    }
}

fn validate_inputs(keys: &[SparseKeyPose], cfg: &ReconstructConfig) -> Result<(), String> {
    if keys.len() < 2 {
        return Err(format!(
            "reconstruct_motion requires at least 2 key poses, got {}",
            keys.len()
        ));
    }
    if !cfg.fps.is_finite() || cfg.fps <= 0.0 {
        return Err(format!("invalid fps: {}", cfg.fps));
    }
    if !cfg.floor_y.is_finite() {
        return Err(format!("non-finite floor_y: {}", cfg.floor_y));
    }
    if !cfg.gravity.is_finite() || cfg.gravity <= 0.0 {
        return Err(format!("invalid gravity: {}", cfg.gravity));
    }

    for (i, k) in keys.iter().enumerate() {
        if !k.time_s.is_finite() {
            return Err(format!("key {i} has non-finite time_s"));
        }
        if !k.root_pos.is_finite() || !k.left_foot.is_finite() || !k.right_foot.is_finite() {
            return Err(format!("key {i} has non-finite position"));
        }
        if !k.head_rot.is_finite() || k.head_rot.length_squared() <= 1e-12 {
            return Err(format!("key {i} has invalid head_rot quaternion"));
        }
        if i > 0 {
            let dt = k.time_s - keys[i - 1].time_s;
            if !dt.is_finite() || dt <= 0.0 {
                return Err(format!(
                    "key timestamps must strictly increase: key {} ({}) <= key {} ({})",
                    i,
                    k.time_s,
                    i - 1,
                    keys[i - 1].time_s
                ));
            }
        }
    }
    Ok(())
}

fn compute_clamped_tangents(
    keys: &[SparseKeyPose],
    get_pos: impl Fn(usize) -> Vec3,
) -> Vec<Vec3> {
    let n = keys.len();
    let mut tangents = vec![Vec3::ZERO; n];
    if n < 2 {
        return tangents;
    }

    for axis in 0..3 {
        let mut slopes = vec![0.0_f32; n - 1];
        for i in 0..(n - 1) {
            let dt = keys[i + 1].time_s - keys[i].time_s;
            slopes[i] = (get_pos(i + 1)[axis] - get_pos(i)[axis]) / dt;
        }

        let mut m = vec![0.0_f32; n];
        m[0] = slopes[0];
        m[n - 1] = slopes[n - 2];

        for i in 1..(n - 1) {
            let d0 = slopes[i - 1];
            let d1 = slopes[i];
            if d0 * d1 <= 0.0 {
                m[i] = 0.0;
            } else {
                let dt0 = keys[i].time_s - keys[i - 1].time_s;
                let dt1 = keys[i + 1].time_s - keys[i].time_s;
                m[i] = (dt1 * d0 + dt0 * d1) / (dt0 + dt1);
            }
        }

        // Fritsch-Carlson monotonicity clamp prevents cubic overshoot on corners and plateaus.
        for i in 0..(n - 1) {
            let delta = slopes[i];
            if delta == 0.0 {
                m[i] = 0.0;
                m[i + 1] = 0.0;
            } else {
                let alpha = (m[i] / delta).max(0.0);
                let beta = (m[i + 1] / delta).max(0.0);
                let norm = (alpha * alpha + beta * beta).sqrt();
                if norm > 3.0 {
                    let scale = 3.0 / norm;
                    m[i] = scale * alpha * delta;
                    m[i + 1] = scale * beta * delta;
                } else {
                    m[i] = alpha * delta;
                    m[i + 1] = beta * delta;
                }
            }
        }

        for i in 0..n {
            tangents[i][axis] = m[i];
        }
    }

    tangents
}

fn eval_hermite(p0: Vec3, m0: Vec3, p1: Vec3, m1: Vec3, dt: f32, u: f32) -> Vec3 {
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    p0 * h00 + m0 * (dt * h10) + p1 * h01 + m1 * (dt * h11)
}

fn slerp_shortest_arc(q0: Quat, q1: Quat, u: f32) -> Quat {
    let a = q0.normalize();
    let mut b = q1.normalize();
    if a.dot(b) < 0.0 {
        b = -b;
    }
    a.slerp(b, u).normalize()
}

fn sample_span_flag(b0: bool, b1: bool, u: f32) -> bool {
    if b0 && b1 {
        true
    } else if !b0 && !b1 {
        false
    } else if u <= 1e-5 {
        b0
    } else if u >= 1.0 - 1e-5 {
        b1
    } else {
        false
    }
}

fn anchor_foot_positions(keys: &[SparseKeyPose], floor_y: f32, is_left: bool) -> Vec<Vec3> {
    let mut positions: Vec<Vec3> = keys
        .iter()
        .map(|k| if is_left { k.left_foot } else { k.right_foot })
        .collect();
    let mut i = 0;
    while i < keys.len() {
        let in_contact = if is_left {
            keys[i].left_contact
        } else {
            keys[i].right_contact
        };
        if !in_contact {
            i += 1;
            continue;
        }
        let start = i;
        while i + 1 < keys.len() {
            let next_contact = if is_left {
                keys[i + 1].left_contact
            } else {
                keys[i + 1].right_contact
            };
            if !next_contact {
                break;
            }
            i += 1;
        }
        let end = i;
        let raw_anchor = positions[start];
        let anchor = Vec3::new(raw_anchor.x, raw_anchor.y.max(floor_y), raw_anchor.z);
        for pos in &mut positions[start..=end] {
            *pos = anchor;
        }
        i = end + 1;
    }
    positions
}

fn lock_foot_spans(frames: &mut [AuditFrame], floor_y: f32, is_left: bool) {
    let len = frames.len();
    let mut i = 0;
    while i < len {
        let in_contact = if is_left {
            frames[i].left_contact
        } else {
            frames[i].right_contact
        };
        if !in_contact {
            i += 1;
            continue;
        }
        let start = i;
        while i + 1 < len {
            let next_contact = if is_left {
                frames[i + 1].left_contact
            } else {
                frames[i + 1].right_contact
            };
            if !next_contact {
                break;
            }
            i += 1;
        }
        let end = i;
        let raw_anchor = if is_left {
            frames[start].left_foot_pos
        } else {
            frames[start].right_foot_pos
        };
        let anchor = Vec3::new(raw_anchor.x, raw_anchor.y.max(floor_y), raw_anchor.z);
        for frame in &mut frames[start..=end] {
            if is_left {
                frame.left_foot_pos = anchor;
            } else {
                frame.right_foot_pos = anchor;
            }
        }
        i = end + 1;
    }
}

fn enforce_ballistic_spans(frames: &mut [AuditFrame], floor_y: f32, gravity: f32) {
    let len = frames.len();
    let g = f64::from(gravity);
    let mut i = 0;
    while i < len {
        if !frames[i].airborne {
            i += 1;
            continue;
        }
        let start = i;
        while i + 1 < len && frames[i + 1].airborne {
            i += 1;
        }
        let end = i;
        if end > start {
            let t0 = f64::from(frames[start].time_s);
            let t1 = f64::from(frames[end].time_s);
            let span_t = t1 - t0;
            if span_t > 0.0 {
                let y0 = f64::from(frames[start].root_pos.y.max(floor_y));
                let y1 = f64::from(frames[end].root_pos.y.max(floor_y));
                let v0 = (y1 - y0 + 0.5 * g * span_t * span_t) / span_t;
                for frame in &mut frames[start..=end] {
                    let tau = f64::from(frame.time_s) - t0;
                    let y_ballistic = (y0 + v0 * tau - 0.5 * g * tau * tau) as f32;
                    let delta_y = y_ballistic - frame.root_pos.y;
                    frame.root_pos.y = y_ballistic;
                    frame.left_foot_pos.y = (frame.left_foot_pos.y + delta_y).max(floor_y);
                    frame.right_foot_pos.y = (frame.right_foot_pos.y + delta_y).max(floor_y);
                }
            }
        } else {
            frames[start].root_pos.y = frames[start].root_pos.y.max(floor_y);
            frames[start].left_foot_pos.y = frames[start].left_foot_pos.y.max(floor_y);
            frames[start].right_foot_pos.y = frames[start].right_foot_pos.y.max(floor_y);
        }
        i = end + 1;
    }
}

/// Reconstructs a dense motion clip from sparse key poses at `cfg.fps`,
/// enforcing clamped Catmull-Rom interpolation, shortest-arc head Slerp,
/// planted-foot locking, ballistic airborne gravity, and dialogue gestures.
pub fn reconstruct_motion(
    keys: &[SparseKeyPose],
    gestures: &[DialogueGestureEvent],
    cfg: &ReconstructConfig,
) -> Result<Vec<AuditFrame>, String> {
    validate_inputs(keys, cfg)?;

    let t_start = keys[0].time_s;
    let t_end = keys[keys.len() - 1].time_s;
    let duration_f64 = f64::from(t_end) - f64::from(t_start);
    let steps_f64 = (duration_f64 * f64::from(cfg.fps)).round().max(1.0);
    if !steps_f64.is_finite() || steps_f64 > MAX_RECONSTRUCT_FRAMES as f64 {
        return Err("reconstructed clip exceeds maximum frame budget".to_string());
    }
    let n_intervals = steps_f64 as usize;

    let (left_positions, right_positions) = if cfg.lock_planted_feet {
        (
            anchor_foot_positions(keys, cfg.floor_y, true),
            anchor_foot_positions(keys, cfg.floor_y, false),
        )
    } else {
        (
            keys.iter().map(|k| k.left_foot).collect(),
            keys.iter().map(|k| k.right_foot).collect(),
        )
    };

    let tangents_root = compute_clamped_tangents(keys, |i| keys[i].root_pos);
    let tangents_left = compute_clamped_tangents(keys, |i| left_positions[i]);
    let tangents_right = compute_clamped_tangents(keys, |i| right_positions[i]);

    let mut frames = Vec::with_capacity(n_intervals + 1);
    for i in 0..=n_intervals {
        let t = if i == 0 {
            t_start
        } else if i == n_intervals {
            t_end
        } else {
            (f64::from(t_start) + (i as f64 / n_intervals as f64) * duration_f64) as f32
        };

        let seg = if t >= t_end {
            keys.len() - 2
        } else {
            let idx = keys.partition_point(|k| k.time_s <= t);
            idx.saturating_sub(1).min(keys.len() - 2)
        };

        let k0 = &keys[seg];
        let k1 = &keys[seg + 1];
        let dt = k1.time_s - k0.time_s;
        let u = ((t - k0.time_s) / dt).clamp(0.0, 1.0);

        let root_pos = eval_hermite(
            k0.root_pos,
            tangents_root[seg],
            k1.root_pos,
            tangents_root[seg + 1],
            dt,
            u,
        );
        let left_foot_pos = eval_hermite(
            left_positions[seg],
            tangents_left[seg],
            left_positions[seg + 1],
            tangents_left[seg + 1],
            dt,
            u,
        );
        let right_foot_pos = eval_hermite(
            right_positions[seg],
            tangents_right[seg],
            right_positions[seg + 1],
            tangents_right[seg + 1],
            dt,
            u,
        );

        let left_contact = sample_span_flag(k0.left_contact, k1.left_contact, u);
        let right_contact = sample_span_flag(k0.right_contact, k1.right_contact, u);
        let airborne = sample_span_flag(k0.airborne, k1.airborne, u);
        let head_rot = slerp_shortest_arc(k0.head_rot, k1.head_rot, u);

        frames.push(AuditFrame {
            time_s: t,
            root_pos,
            left_foot_pos,
            right_foot_pos,
            left_contact,
            right_contact,
            airborne,
            head_rot: Some(head_rot),
        });
    }

    if cfg.lock_planted_feet {
        lock_foot_spans(&mut frames, cfg.floor_y, true);
        lock_foot_spans(&mut frames, cfg.floor_y, false);
        for frame in &mut frames {
            frame.root_pos.y = frame.root_pos.y.max(cfg.floor_y);
            frame.left_foot_pos.y = frame.left_foot_pos.y.max(cfg.floor_y);
            frame.right_foot_pos.y = frame.right_foot_pos.y.max(cfg.floor_y);
        }
    }

    if cfg.enforce_ballistic_airborne {
        enforce_ballistic_spans(&mut frames, cfg.floor_y, cfg.gravity);
    }

    if !gestures.is_empty() {
        for frame in &mut frames {
            let mut shift_x = 0.0_f32;
            let mut nod_rad = 0.0_f32;
            for ev in gestures {
                let env = evaluate_gesture_envelope(frame.time_s, ev);
                if env <= 0.0 {
                    continue;
                }
                match ev.kind {
                    DialogueGestureKind::WeightShift => shift_x += env * WEIGHT_SHIFT_MAX_M,
                    DialogueGestureKind::Nod => nod_rad += env * NOD_MAX_RAD,
                    DialogueGestureKind::Point
                    | DialogueGestureKind::ShowWidth
                    | DialogueGestureKind::Emphasize
                    | DialogueGestureKind::Wave => {}
                }
            }
            frame.root_pos.x += shift_x;
            if nod_rad != 0.0
                && let Some(head) = frame.head_rot.as_mut()
            {
                *head = (*head * Quat::from_rotation_x(nod_rad)).normalize();
            }
        }
    }

    Ok(frames)
}

/// Reconstructs a motion clip from sparse keys and immediately runs [`audit_clip`].
pub fn reconstruct_and_audit(
    keys: &[SparseKeyPose],
    gestures: &[DialogueGestureEvent],
    rcfg: &ReconstructConfig,
    acfg: &AuditConfig,
) -> Result<(Vec<AuditFrame>, ClipPhysicsReport), String> {
    let frames = reconstruct_motion(keys, gestures, rcfg)?;
    let report = audit_clip(&frames, acfg);
    Ok((frames, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_walk_keys(count: usize, duration_s: f32) -> Vec<SparseKeyPose> {
        let mut keys = Vec::with_capacity(count);
        for i in 0..count {
            let u = i as f32 / (count - 1) as f32;
            let t = u * duration_s;
            let half = count / 2;
            let (left_foot, left_contact, right_foot, right_contact) = if i < half {
                // Phase 1: left planted (with slight below-floor dip on key 0 to test clamp),
                // right swings forward cleanly.
                let swing = i as f32 / half.max(1) as f32;
                let ly = if i == 0 { -0.02 } else { 0.0 };
                (
                    Vec3::new(-0.1, ly, 0.0),
                    true,
                    Vec3::new(0.1, 0.08 * (std::f32::consts::PI * swing).sin(), swing * 0.6),
                    false,
                )
            } else {
                // Phase 2: right planted at z = 0.6, left swings forward.
                let swing = (i - half) as f32 / (count - 1 - half).max(1) as f32;
                (
                    Vec3::new(
                        -0.1,
                        0.08 * (std::f32::consts::PI * swing).sin(),
                        swing * 0.6,
                    ),
                    false,
                    Vec3::new(0.1, 0.0, 0.6),
                    true,
                )
            };
            keys.push(SparseKeyPose {
                time_s: t,
                root_pos: Vec3::new(0.0, 0.92, u * 0.6),
                left_foot,
                right_foot,
                left_contact,
                right_contact,
                airborne: false,
                head_rot: Quat::from_rotation_y(0.12 * (u * std::f32::consts::TAU).sin()),
            });
        }
        keys
    }

    #[test]
    fn compact_7_walk_reconstructs_with_zero_skate_and_penetration() {
        assert_eq!(KeyPoseBudget::Compact7.key_count(), 7);
        assert_eq!(KeyPoseBudget::Standard13.key_count(), 13);
        assert_eq!(KeyPoseBudget::Detailed21.key_count(), 21);
        assert_eq!(KeyPoseBudget::Custom(42).key_count(), 42);

        let keys = build_walk_keys(KeyPoseBudget::Compact7.key_count(), 1.2);
        let (frames, report) = reconstruct_and_audit(
            &keys,
            &[],
            &ReconstructConfig::default(),
            &AuditConfig::default(),
        )
        .expect("compact 7 walk reconstruction should succeed");

        assert!(frames.len() > 7);
        assert!(report.passed, "audit failed: {:?}", report.issues);
        assert!(report.max_penetration_m <= 1e-6);
        assert!(report.max_foot_skate_mps <= 1e-6);
        assert_eq!(report.joint_flip_count, 0);
    }

    #[test]
    fn standard_13_jump_enforces_ballistic_airborne_gravity() {
        let count = KeyPoseBudget::Standard13.key_count();
        let mut keys = Vec::with_capacity(count);
        for i in 0..count {
            let t = i as f32 * 0.1;
            let (root_y, foot_y, contact, airborne) = if i <= 2 {
                // Grounded crouch/setup (0.0..=0.2s)
                (0.90 - 0.04 * (i as f32 / 2.0), 0.0, true, false)
            } else if i <= 9 {
                // Airborne phase (0.3..=0.9s): intentionally supply broken linear/flat heights
                // so ballistic enforcement must fit the exact parabola.
                let mid_u = (i - 3) as f32 / 6.0;
                let linear_y = 0.95 + 0.12 * mid_u;
                (linear_y, 0.15, false, true)
            } else {
                // Grounded landing recovery (1.0..=1.2s)
                (0.92, 0.0, true, false)
            };

            keys.push(SparseKeyPose {
                time_s: t,
                root_pos: Vec3::new(0.0, root_y, t * 1.1),
                left_foot: Vec3::new(-0.1, foot_y, t * 1.1),
                right_foot: Vec3::new(0.1, foot_y, t * 1.1),
                left_contact: contact,
                right_contact: contact,
                airborne,
                head_rot: Quat::IDENTITY,
            });
        }

        let rcfg = ReconstructConfig::default();
        let acfg = AuditConfig::default();
        let (frames, report) =
            reconstruct_and_audit(&keys, &[], &rcfg, &acfg).expect("jump should reconstruct");

        assert!(report.passed, "ballistic jump failed audit: {:?}", report.issues);
        assert!(
            report.gravity_rmse_mps2 < 0.02,
            "expected near-zero gravity RMSE, got {}",
            report.gravity_rmse_mps2
        );
        assert!(report.max_penetration_m <= 1e-6);
        assert!(report.max_foot_skate_mps <= 1e-6);

        // Verify disabling ballistic enforcement leaves the broken linear trajectory failing audit.
        let unfixed_cfg = ReconstructConfig {
            enforce_ballistic_airborne: false,
            ..rcfg
        };
        let (_unfixed_frames, bad_report) =
            reconstruct_and_audit(&keys, &[], &unfixed_cfg, &acfg).expect("reconstruct succeeds");
        assert!(!bad_report.passed);
        assert!(frames.iter().any(|f| f.airborne && f.root_pos.y > 1.3));
    }

    #[test]
    fn detailed_21_walk_with_gestures_passes_audit() {
        let keys = build_walk_keys(KeyPoseBudget::Detailed21.key_count(), 2.0);
        let gestures = [
            DialogueGestureEvent {
                kind: DialogueGestureKind::WeightShift,
                start_s: 0.2,
                duration_s: 0.8,
                amplitude: 1.0,
            },
            DialogueGestureEvent {
                kind: DialogueGestureKind::Nod,
                start_s: 1.0,
                duration_s: 0.6,
                amplitude: 0.8,
            },
            DialogueGestureEvent {
                kind: DialogueGestureKind::Emphasize,
                start_s: 0.4,
                duration_s: 0.5,
                amplitude: 0.7,
            },
        ];

        let rcfg = ReconstructConfig::default();
        let acfg = AuditConfig::default();
        let base_frames = reconstruct_motion(&keys, &[], &rcfg).expect("base walk");
        let (frames, report) =
            reconstruct_and_audit(&keys, &gestures, &rcfg, &acfg).expect("gesture walk");

        assert!(report.passed, "gesture walk failed audit: {:?}", report.issues);
        assert!(report.max_foot_skate_mps <= 1e-6);
        assert!(report.max_penetration_m <= 1e-6);
        assert_eq!(report.joint_flip_count, 0);

        // Weight shift peak around t = 0.6s alters root_pos.x without moving planted feet.
        let shift_idx = frames
            .iter()
            .position(|f| (f.time_s - 0.6).abs() < 0.02)
            .expect("frame near 0.6s");
        assert!(
            (frames[shift_idx].root_pos.x - base_frames[shift_idx].root_pos.x - WEIGHT_SHIFT_MAX_M)
                .abs()
                < 1e-3
        );
        assert_eq!(frames[shift_idx].left_foot_pos, base_frames[shift_idx].left_foot_pos);

        // Nod peak around t = 1.3s rotates head_rot compared to base.
        let nod_idx = frames
            .iter()
            .position(|f| (f.time_s - 1.3).abs() < 0.02)
            .expect("frame near 1.3s");
        let q_diff = frames[nod_idx]
            .head_rot
            .expect("head_rot")
            .angle_between(base_frames[nod_idx].head_rot.expect("base head_rot"));
        assert!(q_diff > 0.15, "expected visible nod rotation, got {q_diff}");
    }

    #[test]
    fn rejects_invalid_unsorted_or_nan_inputs() {
        let base = SparseKeyPose {
            time_s: 0.0,
            root_pos: Vec3::new(0.0, 0.9, 0.0),
            left_foot: Vec3::new(-0.1, 0.0, 0.0),
            right_foot: Vec3::new(0.1, 0.0, 0.0),
            left_contact: true,
            right_contact: true,
            airborne: false,
            head_rot: Quat::IDENTITY,
        };
        let next = SparseKeyPose { time_s: 0.5, ..base };
        let cfg = ReconstructConfig::default();

        assert!(reconstruct_motion(&[], &[], &cfg).is_err());
        assert!(reconstruct_motion(&[base], &[], &cfg).is_err());

        // Non-monotonic / duplicate timestamps.
        assert!(reconstruct_motion(&[next, base], &[], &cfg).is_err());
        assert!(reconstruct_motion(&[base, base], &[], &cfg).is_err());

        // NaN position / time / zero quat.
        let mut nan_pos = next;
        nan_pos.root_pos.y = f32::NAN;
        assert!(reconstruct_motion(&[base, nan_pos], &[], &cfg).is_err());

        let mut nan_time = next;
        nan_time.time_s = f32::INFINITY;
        assert!(reconstruct_motion(&[base, nan_time], &[], &cfg).is_err());

        let mut zero_quat = next;
        zero_quat.head_rot = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
        assert!(reconstruct_motion(&[base, zero_quat], &[], &cfg).is_err());

        // Invalid config fields.
        assert!(
            reconstruct_motion(&[base, next], &[], &ReconstructConfig { fps: 0.0, ..cfg }).is_err()
        );
        assert!(
            reconstruct_motion(
                &[base, next],
                &[],
                &ReconstructConfig {
                    gravity: -9.8,
                    ..cfg
                }
            )
            .is_err()
        );
        assert!(
            reconstruct_motion(
                &[base, next],
                &[],
                &ReconstructConfig {
                    floor_y: f32::NAN,
                    ..cfg
                }
            )
            .is_err()
        );
    }

    #[test]
    fn head_rot_slerp_takes_shortest_arc() {
        let k0 = SparseKeyPose {
            time_s: 0.0,
            root_pos: Vec3::new(0.0, 0.9, 0.0),
            left_foot: Vec3::new(-0.1, 0.0, 0.0),
            right_foot: Vec3::new(0.1, 0.0, 0.0),
            left_contact: true,
            right_contact: true,
            airborne: false,
            head_rot: Quat::IDENTITY,
        };
        let k1 = SparseKeyPose {
            time_s: 0.5,
            // Antipodal quaternion representing the exact same +0.2 rad yaw.
            head_rot: -Quat::from_rotation_y(0.2),
            ..k0
        };

        let (frames, report) = reconstruct_and_audit(
            &[k0, k1],
            &[],
            &ReconstructConfig::default(),
            &AuditConfig::default(),
        )
        .expect("antipodal slerp should succeed");

        assert!(report.passed, "unexpected flip: {:?}", report.issues);
        assert_eq!(report.joint_flip_count, 0);

        for pair in frames.windows(2) {
            let step = pair[0]
                .head_rot
                .expect("head_rot")
                .angle_between(pair[1].head_rot.expect("head_rot"));
            assert!(step < 0.02, "slerp took long arc, step angle = {step}");
        }

        let mid = frames[frames.len() / 2].head_rot.expect("mid head_rot");
        let expected_mid = Quat::from_rotation_y(0.1);
        assert!(
            mid.angle_between(expected_mid) < 1e-3,
            "expected midpoint ~0.1 rad yaw, angle err = {}",
            mid.angle_between(expected_mid)
        );
    }

    #[test]
    fn releasing_locked_drifting_foot_preserves_swing_continuity() {
        let keys = [
            SparseKeyPose {
                time_s: 0.0,
                root_pos: Vec3::new(0.0, 0.9, 0.0),
                left_foot: Vec3::new(0.0, 0.0, 0.0),
                right_foot: Vec3::new(0.0, 0.0, 0.2),
                left_contact: true,
                right_contact: false,
                airborne: false,
                head_rot: Quat::IDENTITY,
            },
            SparseKeyPose {
                time_s: 1.0,
                root_pos: Vec3::new(0.0, 0.9, 0.0),
                left_foot: Vec3::new(0.1, 0.0, 0.0),
                right_foot: Vec3::new(0.1, 0.0, 0.2),
                left_contact: true,
                right_contact: true,
                airborne: false,
                head_rot: Quat::IDENTITY,
            },
            SparseKeyPose {
                time_s: 2.0,
                root_pos: Vec3::new(0.0, 0.9, 0.0),
                left_foot: Vec3::new(0.2, 0.0, 0.0),
                right_foot: Vec3::new(0.2, 0.0, 0.2),
                left_contact: false,
                right_contact: true,
                airborne: false,
                head_rot: Quat::IDENTITY,
            },
        ];

        let (frames, report) = reconstruct_and_audit(
            &keys,
            &[],
            &ReconstructConfig::default(),
            &AuditConfig::default(),
        )
        .expect("drifting release reconstruction should succeed");

        assert!(report.passed, "audit failed: {:?}", report.issues);
        assert!(report.max_foot_skate_mps <= 1e-6);

        let toe_off = frames
            .iter()
            .position(|f| (f.time_s - 1.0).abs() < 1e-4)
            .expect("frame at t = 1.0s");
        assert!(frames[toe_off].left_contact);
        assert!(!frames[toe_off + 1].left_contact);
        assert_eq!(frames[toe_off].left_foot_pos.x, 0.0);

        let toe_off_step =
            (frames[toe_off + 1].left_foot_pos.x - frames[toe_off].left_foot_pos.x).abs();
        assert!(
            toe_off_step < 0.005,
            "left foot teleported at toe-off: step = {toe_off_step} m"
        );
        assert!(
            (frames.last().expect("last frame").left_foot_pos.x - 0.2).abs() < 1e-5,
            "left foot should still reach final swing key"
        );

        let max_left_step = frames
            .windows(2)
            .map(|w| (w[1].left_foot_pos - w[0].left_foot_pos).length())
            .fold(0.0_f32, f32::max);
        assert!(
            max_left_step < 0.01,
            "expected smooth left swing without jumps, max step = {max_left_step} m"
        );

        // Right foot enters contact at t = 1.0s and stays anchored at x = 0.1 without jumping.
        assert_eq!(frames[toe_off].right_foot_pos.x, 0.1);
        assert_eq!(frames.last().expect("last frame").right_foot_pos.x, 0.1);
        let max_right_step = frames
            .windows(2)
            .map(|w| (w[1].right_foot_pos - w[0].right_foot_pos).length())
            .fold(0.0_f32, f32::max);
        assert!(
            max_right_step < 0.01,
            "expected smooth right approach without jumps, max step = {max_right_step} m"
        );
    }
}
