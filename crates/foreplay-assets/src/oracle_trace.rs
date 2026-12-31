//! `MPL-2.0` Golden-Trace JSONL Codec & Differential Tolerance Verifier.
//!
//! Enables commercial and private `rustgames` ports to capture deterministic
//! 1,000+ frame simulation traces (`pos`, `rot_quat`, `lin_vel`, `state_tag`,
//! `custom_scalars`), serialize/parse them as newline-delimited JSONL, and assert
//! frame-by-frame parity with exact first-divergent-frame diagnostics.

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

const fn default_identity_quat() -> [f32; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

/// Errors returned during JSONL encoding or decoding of [`OracleTraceSample`] streams.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum OracleTraceError {
    #[error("non-finite float in trace sample frame {frame_idx} field `{field}`")]
    NonFiniteFloat { frame_idx: u64, field: String },
    #[error("invalid JSONL record at line {line}: {reason}")]
    InvalidJsonLine { line: usize, reason: String },
    #[error("JSON serialization failed at frame {frame_idx}: {reason}")]
    Serialization { frame_idx: u64, reason: String },
}

/// One captured simulation frame inside a Golden-Trace JSONL file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OracleTraceSample {
    /// Simulation frame index (`0, 1, 2, ...`).
    pub frame_idx: u64,
    /// World-space position `[x, y, z]`.
    pub pos: [f32; 3],
    /// Orientation quaternion `[x, y, z, w]`.
    #[serde(default = "default_identity_quat")]
    pub rot_quat: [f32; 4],
    /// Linear velocity `[vx, vy, vz]`.
    pub lin_vel: [f32; 3],
    /// Optional state machine / combat / movement phase tag (e.g. `"air_arc"`, `"parry"`).
    #[serde(default)]
    pub state_tag: Option<String>,
    /// Arbitrary deterministic scalar channels (e.g. `"stamina"`, `"poise"`, `"speed"`).
    #[serde(default)]
    pub custom_scalars: BTreeMap<String, f32>,
}

impl OracleTraceSample {
    /// Creates a new trace sample with `state_tag = None` and empty `custom_scalars`.
    #[must_use]
    pub fn new(frame_idx: u64, pos: [f32; 3], rot_quat: [f32; 4], lin_vel: [f32; 3]) -> Self {
        Self {
            frame_idx,
            pos,
            rot_quat,
            lin_vel,
            state_tag: None,
            custom_scalars: BTreeMap::new(),
        }
    }

    /// Attaches a state tag to this sample.
    #[must_use]
    pub fn with_state_tag(mut self, tag: impl Into<String>) -> Self {
        self.state_tag = Some(tag.into());
        self
    }

    /// Inserts a named scalar value into [`Self::custom_scalars`].
    #[must_use]
    pub fn with_scalar(mut self, key: impl Into<String>, value: f32) -> Self {
        self.custom_scalars.insert(key.into(), value);
        self
    }

    fn validate_finite(&self) -> Result<(), OracleTraceError> {
        for (axis, &v) in ["x", "y", "z"].iter().zip(&self.pos) {
            if !v.is_finite() {
                return Err(OracleTraceError::NonFiniteFloat {
                    frame_idx: self.frame_idx,
                    field: format!("pos.{axis}"),
                });
            }
        }
        for (axis, &v) in ["x", "y", "z", "w"].iter().zip(&self.rot_quat) {
            if !v.is_finite() {
                return Err(OracleTraceError::NonFiniteFloat {
                    frame_idx: self.frame_idx,
                    field: format!("rot_quat.{axis}"),
                });
            }
        }
        for (axis, &v) in ["x", "y", "z"].iter().zip(&self.lin_vel) {
            if !v.is_finite() {
                return Err(OracleTraceError::NonFiniteFloat {
                    frame_idx: self.frame_idx,
                    field: format!("lin_vel.{axis}"),
                });
            }
        }
        for (key, &v) in &self.custom_scalars {
            if !v.is_finite() {
                return Err(OracleTraceError::NonFiniteFloat {
                    frame_idx: self.frame_idx,
                    field: format!("custom_scalars.{key}"),
                });
            }
        }
        Ok(())
    }
}

/// Encodes a slice of [`OracleTraceSample`] into newline-delimited JSONL.
pub fn encode_trace_jsonl(samples: &[OracleTraceSample]) -> Result<String, OracleTraceError> {
    let mut buf = Vec::with_capacity(samples.len().saturating_mul(256));
    for sample in samples {
        sample.validate_finite()?;
        serde_json::to_writer(&mut buf, sample).map_err(|e| OracleTraceError::Serialization {
            frame_idx: sample.frame_idx,
            reason: e.to_string(),
        })?;
        buf.push(b'\n');
    }
    String::from_utf8(buf).map_err(|e| OracleTraceError::Serialization {
        frame_idx: 0,
        reason: e.to_string(),
    })
}

/// Decodes a JSONL string into [`OracleTraceSample`] rows, skipping blank lines.
pub fn decode_trace_jsonl(jsonl: &str) -> Result<Vec<OracleTraceSample>, OracleTraceError> {
    let mut samples = Vec::new();
    for (idx, raw_line) in jsonl.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let sample: OracleTraceSample =
            serde_json::from_str(trimmed).map_err(|e| OracleTraceError::InvalidJsonLine {
                line: idx + 1,
                reason: e.to_string(),
            })?;
        sample.validate_finite()?;
        samples.push(sample);
    }
    Ok(samples)
}

/// Numeric and symbolic tolerances used by [`verify_trace_within_tolerance`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OracleTolerance {
    /// Maximum Euclidean position error allowed per frame.
    pub max_pos_error: f32,
    /// Maximum orientation angle error (in radians) allowed per frame (`q` and `-q` are equivalent).
    pub max_rot_error_rad: f32,
    /// Maximum Euclidean linear velocity error allowed per frame.
    pub max_vel_error: f32,
    /// Maximum absolute error allowed for each `custom_scalars` entry.
    pub max_scalar_error: f32,
    /// If `true`, `state_tag` must match exactly between golden and candidate samples.
    pub require_matching_state_tag: bool,
}

impl OracleTolerance {
    /// Creates an [`OracleTolerance`] applying the same numeric threshold `eps` across all channels.
    #[must_use]
    pub const fn uniform(eps: f32) -> Self {
        Self {
            max_pos_error: eps,
            max_rot_error_rad: eps,
            max_vel_error: eps,
            max_scalar_error: eps,
            require_matching_state_tag: true,
        }
    }
}

impl Default for OracleTolerance {
    fn default() -> Self {
        Self::uniform(1e-4)
    }
}

/// Classification of the cause of divergence on a trace frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DivergenceKind {
    FrameCountMismatch,
    FrameIndexMismatch,
    PositionExceeded,
    RotationExceeded,
    VelocityExceeded,
    StateTagMismatch,
    CustomScalarMismatch,
}

/// Detailed diagnostic pinpointing the exact first frame that diverged.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceDivergence {
    pub sample_index: usize,
    pub frame_idx: u64,
    pub kind: DivergenceKind,
    pub pos_error: f32,
    pub rot_error_rad: f32,
    pub vel_error: f32,
    pub max_scalar_error: f32,
    pub divergent_scalar_key: Option<String>,
    pub golden_state_tag: Option<String>,
    pub candidate_state_tag: Option<String>,
    pub detail: String,
}

/// Result returned by [`verify_trace_within_tolerance`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceVerificationReport {
    pub passed: bool,
    pub golden_frames: usize,
    pub candidate_frames: usize,
    pub matched_frames: usize,
    pub first_divergent_frame: Option<u64>,
    pub first_divergence: Option<TraceDivergence>,
    pub max_pos_error: f32,
    pub max_rot_error_rad: f32,
    pub max_vel_error: f32,
    pub max_scalar_error: f32,
}

fn quat_angular_error_rad(a: [f32; 4], b: [f32; 4]) -> f32 {
    if a == b {
        return 0.0;
    }
    let a64 = [
        f64::from(a[0]),
        f64::from(a[1]),
        f64::from(a[2]),
        f64::from(a[3]),
    ];
    let b64 = [
        f64::from(b[0]),
        f64::from(b[1]),
        f64::from(b[2]),
        f64::from(b[3]),
    ];

    let norm_a = (a64[0] * a64[0] + a64[1] * a64[1] + a64[2] * a64[2] + a64[3] * a64[3]).sqrt();
    let norm_b = (b64[0] * b64[0] + b64[1] * b64[1] + b64[2] * b64[2] + b64[3] * b64[3]).sqrt();
    if !norm_a.is_finite() || !norm_b.is_finite() || norm_a <= 1e-12 || norm_b <= 1e-12 {
        return f32::NAN;
    }

    let u = [
        a64[0] / norm_a,
        a64[1] / norm_a,
        a64[2] / norm_a,
        a64[3] / norm_a,
    ];
    let mut v = [
        b64[0] / norm_b,
        b64[1] / norm_b,
        b64[2] / norm_b,
        b64[3] / norm_b,
    ];

    let dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2] + u[3] * v[3];
    if dot < 0.0 {
        for c in &mut v {
            *c = -*c;
        }
    }

    let diff_sq = (u[0] - v[0]).powi(2)
        + (u[1] - v[1]).powi(2)
        + (u[2] - v[2]).powi(2)
        + (u[3] - v[3]).powi(2);
    let sum_sq = (u[0] + v[0]).powi(2)
        + (u[1] + v[1]).powi(2)
        + (u[2] + v[2]).powi(2)
        + (u[3] + v[3]).powi(2);

    (4.0 * diff_sq.sqrt().atan2(sum_sq.sqrt())) as f32
}

/// Verifies that `candidate` matches `golden` within `tolerance` across every frame,
/// pinpointing the exact first-divergent frame on mismatch.
#[must_use]
pub fn verify_trace_within_tolerance(
    golden: &[OracleTraceSample],
    candidate: &[OracleTraceSample],
    tolerance: &OracleTolerance,
) -> TraceVerificationReport {
    let common_len = golden.len().min(candidate.len());
    let mut matched_frames = 0usize;
    let mut first_divergence: Option<TraceDivergence> = None;
    let mut max_pos_error = 0.0f32;
    let mut max_rot_error_rad = 0.0f32;
    let mut max_vel_error = 0.0f32;
    let mut max_scalar_error = 0.0f32;

    for i in 0..common_len {
        let g = &golden[i];
        let c = &candidate[i];

        let pos_err = Vec3::from_array(g.pos).distance(Vec3::from_array(c.pos));
        let rot_err = quat_angular_error_rad(g.rot_quat, c.rot_quat);
        let vel_err = Vec3::from_array(g.lin_vel).distance(Vec3::from_array(c.lin_vel));

        if pos_err.is_finite() && pos_err > max_pos_error {
            max_pos_error = pos_err;
        }
        if rot_err.is_finite() && rot_err > max_rot_error_rad {
            max_rot_error_rad = rot_err;
        }
        if vel_err.is_finite() && vel_err > max_vel_error {
            max_vel_error = vel_err;
        }

        let mut frame_scalar_max = 0.0f32;
        let mut scalar_mismatch: Option<(String, String)> = None;
        let mut gi = g.custom_scalars.iter().peekable();
        let mut ci = c.custom_scalars.iter().peekable();
        loop {
            match (gi.peek(), ci.peek()) {
                (Some(&(gk, &gv)), Some(&(ck, &cv))) => match gk.cmp(ck) {
                    std::cmp::Ordering::Equal => {
                        let err = (gv - cv).abs();
                        if err.is_finite() && err > frame_scalar_max {
                            frame_scalar_max = err;
                        }
                        if (!err.is_finite() || err > tolerance.max_scalar_error)
                            && scalar_mismatch.is_none()
                        {
                            scalar_mismatch = Some((
                                gk.clone(),
                                format!(
                                    "custom scalar `{gk}` diverged (golden={gv}, candidate={cv}, err={err:.6} > {})",
                                    tolerance.max_scalar_error
                                ),
                            ));
                        }
                        gi.next();
                        ci.next();
                    }
                    std::cmp::Ordering::Less => {
                        if scalar_mismatch.is_none() {
                            scalar_mismatch = Some((
                                gk.clone(),
                                format!("custom scalar `{gk}` (golden={gv}) missing from candidate"),
                            ));
                        }
                        gi.next();
                    }
                    std::cmp::Ordering::Greater => {
                        if scalar_mismatch.is_none() {
                            scalar_mismatch = Some((
                                ck.clone(),
                                format!("unexpected custom scalar `{ck}` (candidate={cv})"),
                            ));
                        }
                        ci.next();
                    }
                },
                (Some(&(gk, &gv)), None) => {
                    if scalar_mismatch.is_none() {
                        scalar_mismatch = Some((
                            gk.clone(),
                            format!("custom scalar `{gk}` (golden={gv}) missing from candidate"),
                        ));
                    }
                    gi.next();
                }
                (None, Some(&(ck, &cv))) => {
                    if scalar_mismatch.is_none() {
                        scalar_mismatch = Some((
                            ck.clone(),
                            format!("unexpected custom scalar `{ck}` (candidate={cv})"),
                        ));
                    }
                    ci.next();
                }
                (None, None) => break,
            }
        }
        if frame_scalar_max > max_scalar_error {
            max_scalar_error = frame_scalar_max;
        }

        let frame_idx_mismatch = g.frame_idx != c.frame_idx;
        let pos_bad = !pos_err.is_finite() || pos_err > tolerance.max_pos_error;
        let rot_bad = !rot_err.is_finite() || rot_err > tolerance.max_rot_error_rad;
        let vel_bad = !vel_err.is_finite() || vel_err > tolerance.max_vel_error;
        let tag_bad = tolerance.require_matching_state_tag && g.state_tag != c.state_tag;
        let scalar_bad = scalar_mismatch.is_some();

        if !frame_idx_mismatch && !pos_bad && !rot_bad && !vel_bad && !tag_bad && !scalar_bad {
            matched_frames += 1;
        } else if first_divergence.is_none() {
            let (kind, divergent_scalar_key, detail) = if frame_idx_mismatch {
                (
                    DivergenceKind::FrameIndexMismatch,
                    None,
                    format!(
                        "sample[{i}] frame_idx mismatch: golden={} vs candidate={}",
                        g.frame_idx, c.frame_idx
                    ),
                )
            } else if pos_bad {
                (
                    DivergenceKind::PositionExceeded,
                    None,
                    format!(
                        "frame {} position error {pos_err:.6} exceeded tolerance {}",
                        g.frame_idx, tolerance.max_pos_error
                    ),
                )
            } else if rot_bad {
                (
                    DivergenceKind::RotationExceeded,
                    None,
                    format!(
                        "frame {} rotation error {rot_err:.6} rad exceeded tolerance {}",
                        g.frame_idx, tolerance.max_rot_error_rad
                    ),
                )
            } else if vel_bad {
                (
                    DivergenceKind::VelocityExceeded,
                    None,
                    format!(
                        "frame {} velocity error {vel_err:.6} exceeded tolerance {}",
                        g.frame_idx, tolerance.max_vel_error
                    ),
                )
            } else if tag_bad {
                (
                    DivergenceKind::StateTagMismatch,
                    None,
                    format!(
                        "frame {} state_tag mismatch: golden={:?} vs candidate={:?}",
                        g.frame_idx, g.state_tag, c.state_tag
                    ),
                )
            } else {
                let (key, msg) = scalar_mismatch.unwrap_or_default();
                (DivergenceKind::CustomScalarMismatch, Some(key), msg)
            };

            first_divergence = Some(TraceDivergence {
                sample_index: i,
                frame_idx: g.frame_idx,
                kind,
                pos_error: pos_err,
                rot_error_rad: rot_err,
                vel_error: vel_err,
                max_scalar_error: frame_scalar_max,
                divergent_scalar_key,
                golden_state_tag: g.state_tag.clone(),
                candidate_state_tag: c.state_tag.clone(),
                detail,
            });
        }
    }

    if first_divergence.is_none() && golden.len() != candidate.len() {
        let missing_frame_idx = golden
            .get(common_len)
            .or_else(|| candidate.get(common_len))
            .map_or(common_len as u64, |s| s.frame_idx);
        first_divergence = Some(TraceDivergence {
            sample_index: common_len,
            frame_idx: missing_frame_idx,
            kind: DivergenceKind::FrameCountMismatch,
            pos_error: 0.0,
            rot_error_rad: 0.0,
            vel_error: 0.0,
            max_scalar_error: 0.0,
            divergent_scalar_key: None,
            golden_state_tag: golden.get(common_len).and_then(|s| s.state_tag.clone()),
            candidate_state_tag: candidate.get(common_len).and_then(|s| s.state_tag.clone()),
            detail: format!(
                "trace length mismatch at frame {missing_frame_idx}: golden has {} frames vs candidate {} frames",
                golden.len(),
                candidate.len()
            ),
        });
    }

    let first_divergent_frame = first_divergence.as_ref().map(|d| d.frame_idx);
    let passed = first_divergence.is_none();

    TraceVerificationReport {
        passed,
        golden_frames: golden.len(),
        candidate_frames: candidate.len(),
        matched_frames,
        first_divergent_frame,
        first_divergence,
        max_pos_error,
        max_rot_error_rad,
        max_vel_error,
        max_scalar_error,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Quat;

    fn generate_1000_frame_combat_physics_trace() -> Vec<OracleTraceSample> {
        let mut out = Vec::with_capacity(1000);
        let dt = 1.0f32 / 60.0f32;
        let mut pos = Vec3::ZERO;
        let mut vel = Vec3::new(4.5, 0.0, 0.0);

        for frame in 0..1000u64 {
            let (tag, yaw_rad, stamina) = if frame < 300 {
                (
                    "sprint",
                    (frame as f32) * 0.005,
                    100.0 - (frame as f32) * 0.1,
                )
            } else if frame < 500 {
                vel.y = if frame == 300 { 5.5 } else { vel.y - 9.81 * dt };
                ("leap_attack", 1.5, 70.0)
            } else if frame < 750 {
                pos.y = 0.0;
                vel = Vec3::new(0.0, 0.0, 2.0);
                ("parry_stance", 2.2, 60.0 + ((frame - 500) as f32) * 0.1)
            } else {
                vel = Vec3::new(3.0, 0.0, 0.0);
                ("roll_out", 0.0, 85.0)
            };

            pos += vel * dt;
            if pos.y < 0.0 {
                pos.y = 0.0;
                vel.y = 0.0;
            }
            let rot = Quat::from_rotation_y(yaw_rad);
            let sample =
                OracleTraceSample::new(frame, pos.to_array(), rot.to_array(), vel.to_array())
                    .with_state_tag(tag)
                    .with_scalar("stamina", stamina)
                    .with_scalar("speed", vel.length());
            out.push(sample);
        }
        out
    }

    #[test]
    fn jsonl_roundtrip_1000_frames_matches_within_tolerance() {
        let golden = generate_1000_frame_combat_physics_trace();
        assert_eq!(golden.len(), 1000);

        let jsonl = encode_trace_jsonl(&golden).expect("1000-frame JSONL encode should succeed");
        assert_eq!(jsonl.lines().count(), 1000);

        let mut candidate = decode_trace_jsonl(&jsonl).expect("JSONL decode should succeed");
        assert_eq!(candidate.len(), 1000);

        // Negate a quaternion (-q represents the exact same orientation as q)
        for c in &mut candidate[400..410] {
            c.rot_quat = [
                -c.rot_quat[0],
                -c.rot_quat[1],
                -c.rot_quat[2],
                -c.rot_quat[3],
            ];
        }

        let report =
            verify_trace_within_tolerance(&golden, &candidate, &OracleTolerance::uniform(1e-5));
        assert!(
            report.passed,
            "unexpected failure: {:?}",
            report.first_divergence
        );
        assert_eq!(report.matched_frames, 1000);
        assert_eq!(report.first_divergent_frame, None);
        assert!(report.max_rot_error_rad < 1e-6);
    }

    #[test]
    fn pinpoints_exact_first_divergent_frame_across_all_channels() {
        let golden = generate_1000_frame_combat_physics_trace();
        let tol = OracleTolerance::uniform(1e-3);

        // 1. Position drift starting at frame 612 (and another worse drift later at 800)
        let mut pos_drift = golden.clone();
        pos_drift[612].pos[1] += 0.025;
        pos_drift[800].pos[0] += 5.0;
        let report_pos = verify_trace_within_tolerance(&golden, &pos_drift, &tol);
        assert!(!report_pos.passed);
        assert_eq!(report_pos.first_divergent_frame, Some(612));
        assert_eq!(
            report_pos.first_divergence.as_ref().unwrap().kind,
            DivergenceKind::PositionExceeded
        );
        assert_eq!(report_pos.matched_frames, 998);

        // 2. State tag divergence at frame 420
        let mut tag_drift = golden.clone();
        tag_drift[420].state_tag = Some("stagger".to_owned());
        let report_tag = verify_trace_within_tolerance(&golden, &tag_drift, &tol);
        assert!(!report_tag.passed);
        assert_eq!(report_tag.first_divergent_frame, Some(420));
        assert_eq!(
            report_tag.first_divergence.as_ref().unwrap().kind,
            DivergenceKind::StateTagMismatch
        );

        // 3. Custom scalar divergence at frame 777
        let mut scalar_drift = golden.clone();
        scalar_drift[777]
            .custom_scalars
            .insert("stamina".to_owned(), 0.0);
        let report_scalar = verify_trace_within_tolerance(&golden, &scalar_drift, &tol);
        assert!(!report_scalar.passed);
        assert_eq!(report_scalar.first_divergent_frame, Some(777));
        let div = report_scalar.first_divergence.as_ref().unwrap();
        assert_eq!(div.kind, DivergenceKind::CustomScalarMismatch);
        assert_eq!(div.divergent_scalar_key.as_deref(), Some("stamina"));

        // 4. Truncated candidate trace fails cleanly at frame 999
        let truncated = &golden[..999];
        let report_len = verify_trace_within_tolerance(&golden, truncated, &tol);
        assert!(!report_len.passed);
        assert_eq!(report_len.first_divergent_frame, Some(999));
        assert_eq!(
            report_len.first_divergence.as_ref().unwrap().kind,
            DivergenceKind::FrameCountMismatch
        );

        // 5. Rotation error divergence at frame 123
        let mut rot_drift = golden.clone();
        rot_drift[123].rot_quat = Quat::from_rotation_y(1.0).to_array();
        let report_rot = verify_trace_within_tolerance(&golden, &rot_drift, &tol);
        assert!(!report_rot.passed);
        assert_eq!(report_rot.first_divergent_frame, Some(123));
        assert_eq!(
            report_rot.first_divergence.as_ref().unwrap().kind,
            DivergenceKind::RotationExceeded
        );

        // 6. Velocity error divergence at frame 250
        let mut vel_drift = golden.clone();
        vel_drift[250].lin_vel[2] += 0.5;
        let report_vel = verify_trace_within_tolerance(&golden, &vel_drift, &tol);
        assert!(!report_vel.passed);
        assert_eq!(report_vel.first_divergent_frame, Some(250));
        assert_eq!(
            report_vel.first_divergence.as_ref().unwrap().kind,
            DivergenceKind::VelocityExceeded
        );
    }

    #[test]
    fn rejects_non_finite_floats_and_malformed_jsonl() {
        let mut bad =
            OracleTraceSample::new(3, [0.0, f32::NAN, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0; 3]);
        assert!(matches!(
            encode_trace_jsonl(&[bad.clone()]),
            Err(OracleTraceError::NonFiniteFloat { frame_idx: 3, .. })
        ));
        bad.pos = [0.0; 3];
        bad.custom_scalars.insert("hp".to_owned(), f32::INFINITY);
        assert!(matches!(
            encode_trace_jsonl(&[bad]),
            Err(OracleTraceError::NonFiniteFloat { frame_idx: 3, .. })
        ));

        let err = decode_trace_jsonl("{\"frame_idx\": 0}\nnot-json\n")
            .expect_err("malformed JSONL should error");
        assert!(matches!(
            err,
            OracleTraceError::InvalidJsonLine { line: 1, .. }
                | OracleTraceError::InvalidJsonLine { line: 2, .. }
        ));
    }

    #[test]
    fn sorted_merge_detects_missing_extra_and_diverged_scalar_keys() {
        let g = OracleTraceSample::new(0, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [0.0; 3])
            .with_state_tag("idle")
            .with_scalar("a", 1.0)
            .with_scalar("b", 2.0)
            .with_scalar("d", 4.0);
        let c_missing = OracleTraceSample::new(0, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [0.0; 3])
            .with_state_tag("idle")
            .with_scalar("a", 1.0)
            .with_scalar("d", 4.0);
        let r1 = verify_trace_within_tolerance(&[g.clone()], &[c_missing], &OracleTolerance::default());
        assert!(!r1.passed);
        assert_eq!(
            r1.first_divergence.as_ref().unwrap().divergent_scalar_key.as_deref(),
            Some("b")
        );

        let c_extra = OracleTraceSample::new(0, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [0.0; 3])
            .with_state_tag("idle")
            .with_scalar("a", 1.0)
            .with_scalar("b", 2.0)
            .with_scalar("c", 3.0)
            .with_scalar("d", 4.0);
        let r2 = verify_trace_within_tolerance(&[g.clone()], &[c_extra], &OracleTolerance::default());
        assert!(!r2.passed);
        assert_eq!(
            r2.first_divergence.as_ref().unwrap().divergent_scalar_key.as_deref(),
            Some("c")
        );

        let c_val = OracleTraceSample::new(0, [0.0; 3], [0.0, 0.0, 0.0, 1.0], [0.0; 3])
            .with_state_tag("idle")
            .with_scalar("a", 1.0)
            .with_scalar("b", 2.5)
            .with_scalar("d", 4.0);
        let r3 = verify_trace_within_tolerance(&[g.clone()], &[c_val], &OracleTolerance::default());
        assert!(!r3.passed);
        let d3 = r3.first_divergence.as_ref().unwrap();
        assert_eq!(d3.divergent_scalar_key.as_deref(), Some("b"));
        assert!((r3.max_scalar_error - 0.5).abs() < 1e-6);

        // Verify byte-exact JSONL line encoding against serde_json::to_string.
        let encoded = encode_trace_jsonl(std::slice::from_ref(&g)).expect("encode");
        let expected = format!("{}\n", serde_json::to_string(&g).expect("serde"));
        assert_eq!(encoded, expected);
    }
}
