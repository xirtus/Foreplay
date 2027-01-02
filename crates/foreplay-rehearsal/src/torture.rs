// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Automated 20-maneuver closed-loop locomotion torture suite and CI gate.
//!
//! Exercises the real `foreplay-motion` runtime stack (`Matcher`,
//! `QuantizedSoaIndex`, `MotionWarper`, `CaptureBalanceController`,
//! `PhysiologyStyleBridge`, and `clip_audit::audit_clip`) across twenty
//! scripted scenarios and evaluates strict promotion thresholds.

#![forbid(unsafe_code)]

use bevy_math::{EulerRot, Quat, Vec3};
use foreplay_motion::capture_balance::{
    BalanceCommand, BalanceConfig, CaptureBalanceController, RecoveryPhase,
};
use foreplay_motion::clip_audit::{
    AuditConfig, AuditFrame, AuditIssueKind, STANDARD_GRAVITY_MPS2, audit_clip,
};
use foreplay_motion::control::Wish;
use foreplay_motion::database::Database;
use foreplay_motion::flow_engine::kdtree::QuantizedSoaIndex;
use foreplay_motion::flow_engine::style_cond::PostureBias;
use foreplay_motion::motion_warp::{MotionWarper, WarpLimits, WarpLimb, WarpTarget, WarpWindow};
use foreplay_motion::own::{self, Style};
use foreplay_motion::physiology_style::{
    PhysiologySnapshot, PhysiologyStyleBridge, StrideModulation, blend_posture_bias, modulate_wish,
};
use foreplay_motion::runtime::{Matcher, Output};
use foreplay_motion::skeleton::{Globals, Leg, Skeleton, wrap_pi, yaw_quat};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Ankle joint height above the floor when the foot is flat (matches `own::ANKLE`).
const ANKLE_FLAT_HEIGHT_M: f32 = 0.08;
/// Ankle to ball of the foot along +Z in foot local space (matches `own::BALL`).
const BALL_OFFSET_M: f32 = 0.13;
/// Ankle to heel along -Z in foot local space (matches `own::HEEL`).
const HEEL_OFFSET_M: f32 = 0.055;

/// Nominal stair riser height and tread depth (metres).
const STAIR_RISER_M: f32 = 0.17;
const STAIR_TREAD_M: f32 = 0.30;
const STAIR_START_Z_M: f32 = 0.60;

/// Curb step height and trigger coordinate for `CurbTripRecovery` (metres).
const CURB_HEIGHT_M: f32 = 0.15;
const CURB_START_Z_M: f32 = 1.20;

/// Pelvis vertical drop for crouch locomotion (metres).
const CROUCH_PELVIS_DROP_M: f32 = 0.22;

/// Endurance run horizon (10 minutes at database FPS).
const ENDURANCE_DURATION_S: f32 = 600.0;

/// All twenty closed-loop locomotion torture maneuvers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ManeuverKind {
    StraightWalk,
    BriskRun,
    SharpPivot180,
    LeftCut90,
    RightCut90,
    AbruptStopStart,
    Backpedal,
    SideStrafe,
    CrouchWalk,
    SprintToCrouch,
    UphillSlope15,
    DownhillSlope15,
    SideSlope10,
    StairClimb,
    StairDescent,
    CurbTripRecovery,
    LateralShoveRecovery,
    JumpAndLand,
    FatigueRampWalk,
    EnduranceDrift10Min,
}

impl ManeuverKind {
    /// Complete ordered list of all 20 torture maneuvers.
    pub const ALL: [Self; 20] = [
        Self::StraightWalk,
        Self::BriskRun,
        Self::SharpPivot180,
        Self::LeftCut90,
        Self::RightCut90,
        Self::AbruptStopStart,
        Self::Backpedal,
        Self::SideStrafe,
        Self::CrouchWalk,
        Self::SprintToCrouch,
        Self::UphillSlope15,
        Self::DownhillSlope15,
        Self::SideSlope10,
        Self::StairClimb,
        Self::StairDescent,
        Self::CurbTripRecovery,
        Self::LateralShoveRecovery,
        Self::JumpAndLand,
        Self::FatigueRampWalk,
        Self::EnduranceDrift10Min,
    ];

    /// Stable kebab-case identifier used in reports, logs, and CI gates.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::StraightWalk => "straight-walk",
            Self::BriskRun => "brisk-run",
            Self::SharpPivot180 => "sharp-pivot-180",
            Self::LeftCut90 => "left-cut-90",
            Self::RightCut90 => "right-cut-90",
            Self::AbruptStopStart => "abrupt-stop-start",
            Self::Backpedal => "backpedal",
            Self::SideStrafe => "side-strafe",
            Self::CrouchWalk => "crouch-walk",
            Self::SprintToCrouch => "sprint-to-crouch",
            Self::UphillSlope15 => "uphill-slope-15",
            Self::DownhillSlope15 => "downhill-slope-15",
            Self::SideSlope10 => "side-slope-10",
            Self::StairClimb => "stair-climb",
            Self::StairDescent => "stair-descent",
            Self::CurbTripRecovery => "curb-trip-recovery",
            Self::LateralShoveRecovery => "lateral-shove-recovery",
            Self::JumpAndLand => "jump-and-land",
            Self::FatigueRampWalk => "fatigue-ramp-walk",
            Self::EnduranceDrift10Min => "endurance-drift-10min",
        }
    }
}

/// Hard numeric ceilings enforced by the torture-suite promotion gate.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TortureThresholds {
    /// Maximum allowed horizontal foot slip speed while planted (m/s).
    pub peak_skate_mps: f32,
    /// Maximum allowed sole penetration below the supporting surface (m).
    pub max_penetration_m: f32,
    /// Maximum allowed finite-difference root jerk magnitude (m/s^3).
    pub peak_jerk_mps3: f32,
    /// Maximum allowed non-finite values observed during a maneuver.
    pub max_non_finite: usize,
    /// Maximum allowed lateral/vertical/tracking drift on `EnduranceDrift10Min` (m).
    pub endurance_drift_m: f32,
}

impl Default for TortureThresholds {
    fn default() -> Self {
        Self {
            peak_skate_mps: 0.08,
            max_penetration_m: 0.002,
            peak_jerk_mps3: 180.0,
            max_non_finite: 0,
            endurance_drift_m: 0.05,
        }
    }
}

impl TortureThresholds {
    fn sanitized(self) -> Self {
        let def = Self::default();
        Self {
            peak_skate_mps: if self.peak_skate_mps.is_finite() {
                self.peak_skate_mps.max(0.0)
            } else {
                def.peak_skate_mps
            },
            max_penetration_m: if self.max_penetration_m.is_finite() {
                self.max_penetration_m.max(0.0)
            } else {
                def.max_penetration_m
            },
            peak_jerk_mps3: if self.peak_jerk_mps3.is_finite() {
                self.peak_jerk_mps3.max(0.0)
            } else {
                def.peak_jerk_mps3
            },
            max_non_finite: self.max_non_finite,
            endurance_drift_m: if self.endurance_drift_m.is_finite() {
                self.endurance_drift_m.max(0.0)
            } else {
                def.endurance_drift_m
            },
        }
    }
}

/// Measured result for a single maneuver run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ManeuverResult {
    pub maneuver: ManeuverKind,
    pub frames: usize,
    pub duration_s: f32,
    pub peak_skate_mps: f32,
    pub max_penetration_m: f32,
    pub peak_jerk_mps3: f32,
    pub non_finite_count: usize,
    pub drift_m: f32,
    /// Non-threshold maneuver or validation failures (balance fall, fatigue
    /// progression miss, unknown slug, invalid replay timestamps) kept separate
    /// from numeric threshold failures so revised gates re-evaluate cleanly.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub maneuver_failures: Vec<String>,
    pub passed: bool,
    pub failure_reason: Option<String>,
}

/// Aggregate gate report covering all executed torture maneuvers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TortureReport {
    pub thresholds: TortureThresholds,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub promote_pack: bool,
    pub results: Vec<ManeuverResult>,
}

impl TortureReport {
    /// Serializes this report to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("serialize torture report: {e}"))
    }

    /// Re-evaluates every maneuver result strictly against `thresholds`,
    /// recomputing `passed`, `failed`, and `promote_pack = failed == 0`.
    pub fn evaluate_gate(
        mut results: Vec<ManeuverResult>,
        thresholds: TortureThresholds,
    ) -> Self {
        let thresholds = thresholds.sanitized();
        let mut passed = 0usize;
        let mut failed = 0usize;
        for res in &mut results {
            apply_evaluation(res, thresholds);
            if res.passed {
                passed += 1;
            } else {
                failed += 1;
            }
        }
        let total = results.len();
        Self {
            thresholds,
            total,
            passed,
            failed,
            promote_pack: failed == 0 && total > 0,
            results,
        }
    }
}

/// Closed-loop 20-maneuver torture suite runner.
#[derive(Clone, Debug)]
pub struct TortureSuite {
    thresholds: TortureThresholds,
}

impl Default for TortureSuite {
    fn default() -> Self {
        Self::new(TortureThresholds::default())
    }
}

impl TortureSuite {
    /// Constructs a suite enforcing `thresholds`.
    pub fn new(thresholds: TortureThresholds) -> Self {
        Self {
            thresholds: thresholds.sanitized(),
        }
    }

    /// Returns the sanitized thresholds configured on this suite.
    pub fn thresholds(&self) -> TortureThresholds {
        self.thresholds
    }

    /// Runs all 20 maneuvers over a single shared `own::database(&Style::default())`
    /// and returns the evaluated promotion report.
    pub fn run_all(&self) -> TortureReport {
        let (db, index) = build_shared_runtime();
        let results: Vec<ManeuverResult> = ManeuverKind::ALL
            .iter()
            .map(|&kind| run_maneuver_with(kind, &db, &index, self.thresholds))
            .collect();
        TortureReport::evaluate_gate(results, self.thresholds)
    }

    /// Runs a single maneuver against `own::database(&Style::default())`.
    pub fn run_maneuver(&self, kind: ManeuverKind) -> ManeuverResult {
        let (db, index) = build_shared_runtime();
        run_maneuver_with(kind, &db, &index, self.thresholds)
    }

    /// Audits an externally supplied sequence of [`AuditFrame`] samples (for CI
    /// defect-injection tests and regression replay) using `clip_audit::audit_clip`.
    ///
    /// Unrecognized maneuver slugs fall back to `ManeuverKind::StraightWalk` for
    /// reporting while recording an explicit unknown-slug failure in
    /// `maneuver_failures` and marking `passed = false`. Non-monotonic replay
    /// timestamps (`AuditIssueKind::NonMonotonicTime`) are likewise recorded as
    /// hard validation failures so unmeasurable intervals never pass the gate.
    pub fn evaluate_frame_defect(
        name: &str,
        frames: &[AuditFrame],
        thresholds: TortureThresholds,
    ) -> ManeuverResult {
        let thresholds = thresholds.sanitized();
        let matched = ManeuverKind::ALL.iter().copied().find(|k| k.slug() == name);
        let maneuver = matched.unwrap_or(ManeuverKind::StraightWalk);

        let audit_cfg = AuditConfig {
            floor_y: 0.0,
            max_penetration_m: thresholds.max_penetration_m,
            max_foot_skate_mps: thresholds.peak_skate_mps,
            ..AuditConfig::default()
        };
        let report = audit_clip(frames, &audit_cfg);
        let non_finite_count = report
            .issues
            .iter()
            .filter(|issue| issue.kind == AuditIssueKind::NonFinite)
            .count();
        let non_monotonic_count = report
            .issues
            .iter()
            .filter(|issue| issue.kind == AuditIssueKind::NonMonotonicTime)
            .count();
        let peak_jerk_mps3 = compute_audit_frame_peak_jerk(frames);
        let drift_m = if maneuver == ManeuverKind::EnduranceDrift10Min {
            sanitize_non_neg(compute_audit_frame_drift(frames))
        } else {
            0.0
        };

        let mut maneuver_failures = Vec::new();
        if matched.is_none() {
            maneuver_failures.push(format!("unknown maneuver slug '{name}'"));
        }
        if non_monotonic_count > 0 {
            maneuver_failures.push(format!(
                "non_monotonic_time_count {non_monotonic_count} (invalid replay timestamps)"
            ));
        }

        let mut res = ManeuverResult {
            maneuver,
            frames: report.frame_count,
            duration_s: sanitize_non_neg(report.duration_s),
            peak_skate_mps: sanitize_non_neg(report.max_foot_skate_mps),
            max_penetration_m: sanitize_non_neg(report.max_penetration_m),
            peak_jerk_mps3: sanitize_non_neg(peak_jerk_mps3),
            non_finite_count,
            drift_m,
            maneuver_failures,
            passed: false,
            failure_reason: None,
        };
        apply_evaluation(&mut res, thresholds);
        res
    }
}

fn build_shared_runtime() -> (Arc<Database>, Arc<QuantizedSoaIndex>) {
    let db = Arc::new(own::database(&Style::default()));
    let index = Arc::new(
        db.try_build_index()
            .unwrap_or_else(|_| db.build_index_grouped(|_| 1u64)),
    );
    (db, index)
}

fn threshold_failures(res: &ManeuverResult, t: TortureThresholds) -> Vec<String> {
    let mut reasons = Vec::new();
    if res.non_finite_count > t.max_non_finite {
        reasons.push(format!(
            "non_finite_count {} > {}",
            res.non_finite_count, t.max_non_finite
        ));
    }
    if !res.peak_skate_mps.is_finite() || res.peak_skate_mps > t.peak_skate_mps {
        reasons.push(format!(
            "peak_skate_mps {:.4} > {:.4}",
            res.peak_skate_mps, t.peak_skate_mps
        ));
    }
    if !res.max_penetration_m.is_finite() || res.max_penetration_m > t.max_penetration_m {
        reasons.push(format!(
            "max_penetration_m {:.4} > {:.4}",
            res.max_penetration_m, t.max_penetration_m
        ));
    }
    if !res.peak_jerk_mps3.is_finite() || res.peak_jerk_mps3 > t.peak_jerk_mps3 {
        reasons.push(format!(
            "peak_jerk_mps3 {:.2} > {:.2}",
            res.peak_jerk_mps3, t.peak_jerk_mps3
        ));
    }
    if res.maneuver == ManeuverKind::EnduranceDrift10Min
        && (!res.drift_m.is_finite() || res.drift_m > t.endurance_drift_m)
    {
        reasons.push(format!(
            "drift_m {:.4} > {:.4}",
            res.drift_m, t.endurance_drift_m
        ));
    }
    reasons
}

fn apply_evaluation(res: &mut ManeuverResult, thresholds: TortureThresholds) {
    let mut reasons = res.maneuver_failures.clone();
    reasons.extend(threshold_failures(res, thresholds));
    res.passed = reasons.is_empty();
    res.failure_reason = if reasons.is_empty() {
        None
    } else {
        Some(reasons.join("; "))
    };
}

fn sanitize_non_neg(v: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { 0.0 }
}

/// Foot contact sole points (heel, ball) in world space from `own::skeleton()` dimensions.
#[derive(Clone, Copy, Debug)]
struct SolePoints {
    heel: Vec3,
    ball: Vec3,
}

fn sample_sole_points(globals: &Globals, leg: Leg) -> Option<SolePoints> {
    let ankle_pos = *globals.pos.get(leg.ankle)?;
    let ankle_rot = *globals.rot.get(leg.ankle)?;
    if !ankle_pos.is_finite() || !ankle_rot.is_finite() {
        return None;
    }
    let len_sq = ankle_rot.length_squared();
    let q = if len_sq > 1e-12 && len_sq.is_finite() {
        ankle_rot / len_sq.sqrt()
    } else {
        Quat::IDENTITY
    };
    let heel = ankle_pos + q * Vec3::new(0.0, -ANKLE_FLAT_HEIGHT_M, -HEEL_OFFSET_M);
    let ball = ankle_pos + q * Vec3::new(0.0, -ANKLE_FLAT_HEIGHT_M, BALL_OFFSET_M);
    if heel.is_finite() && ball.is_finite() {
        Some(SolePoints { heel, ball })
    } else {
        None
    }
}

fn horizontal_dist(a: Vec3, b: Vec3) -> f32 {
    let dx = a.x - b.x;
    let dz = a.z - b.z;
    (dx * dx + dz * dz).sqrt()
}

/// Returns `(surface_y, unit_normal)` for the maneuver terrain at world `(x, z)`.
fn surface_at(kind: ManeuverKind, x: f32, z: f32) -> (f32, Vec3) {
    let sx = if x.is_finite() { x } else { 0.0 };
    let sz = if z.is_finite() { z } else { 0.0 };
    match kind {
        ManeuverKind::UphillSlope15 => {
            let angle = 15.0_f32.to_radians();
            let (s, c) = angle.sin_cos();
            (sz * angle.tan(), Vec3::new(0.0, c, -s))
        }
        ManeuverKind::DownhillSlope15 => {
            let angle = 15.0_f32.to_radians();
            let (s, c) = angle.sin_cos();
            (-sz * angle.tan(), Vec3::new(0.0, c, s))
        }
        ManeuverKind::SideSlope10 => {
            let angle = 10.0_f32.to_radians();
            let (s, c) = angle.sin_cos();
            (sx * angle.tan(), Vec3::new(-s, c, 0.0))
        }
        ManeuverKind::StairClimb => {
            let steps = ((sz - STAIR_START_Z_M) / STAIR_TREAD_M).floor().max(0.0);
            (steps * STAIR_RISER_M, Vec3::Y)
        }
        ManeuverKind::StairDescent => {
            let steps = ((sz - STAIR_START_Z_M) / STAIR_TREAD_M).floor().max(0.0);
            (-steps * STAIR_RISER_M, Vec3::Y)
        }
        ManeuverKind::CurbTripRecovery => {
            let y = if sz >= CURB_START_Z_M { CURB_HEIGHT_M } else { 0.0 };
            (y, Vec3::Y)
        }
        _ => (0.0, Vec3::Y),
    }
}

fn count_non_finite_output(out: &Output) -> usize {
    let mut bad = 0usize;
    if !out.root.is_finite() {
        bad += 1;
    }
    if !out.pos.is_finite() {
        bad += 1;
    }
    if !out.yaw.is_finite() {
        bad += 1;
    }
    if !out.sim_pos.is_finite() {
        bad += 1;
    }
    if !out.sim_yaw.is_finite() {
        bad += 1;
    }
    bad += out.rot.iter().filter(|q| !q.is_finite()).count();
    bad += out.globals.pos.iter().filter(|p| !p.is_finite()).count();
    bad += out.globals.rot.iter().filter(|q| !q.is_finite()).count();
    bad
}

#[derive(Default)]
struct MetricsAccumulator {
    frames: usize,
    peak_skate_mps: f32,
    max_penetration_m: f32,
    peak_jerk_mps3: f32,
    non_finite_count: usize,
    prev_soles: [Option<SolePoints>; 2],
    prev_contact: [bool; 2],
    // 4-sample position history for root (0), left ankle (1), and right ankle (2).
    jerk_rings: [[Option<Vec3>; 4]; 3],
    ring_count: usize,
}

impl MetricsAccumulator {
    fn observe(
        &mut self,
        kind: ManeuverKind,
        dt: f32,
        out: &Output,
        legs: [Leg; 2],
        airborne: bool,
    ) {
        self.frames += 1;
        let bad = count_non_finite_output(out);
        self.non_finite_count += bad;

        let samples = [
            out.root.is_finite().then_some(out.root),
            out.globals
                .pos
                .get(legs[0].ankle)
                .copied()
                .filter(|p| p.is_finite()),
            out.globals
                .pos
                .get(legs[1].ankle)
                .copied()
                .filter(|p| p.is_finite()),
        ];
        for (ring, sample) in self.jerk_rings.iter_mut().zip(samples) {
            ring[0] = ring[1];
            ring[1] = ring[2];
            ring[2] = ring[3];
            ring[3] = sample;
        }
        self.ring_count = (self.ring_count + 1).min(4);

        if dt.is_finite() && dt > 1e-6 && self.ring_count == 4 {
            let dt3 = dt * dt * dt;
            for ring in &self.jerk_rings {
                if let (Some(p0), Some(p1), Some(p2), Some(p3)) =
                    (ring[0], ring[1], ring[2], ring[3])
                {
                    let jerk = ((p3 - p2 * 3.0 + p1 * 3.0 - p0) / dt3).length();
                    if jerk.is_finite() {
                        self.peak_jerk_mps3 = self.peak_jerk_mps3.max(jerk);
                    } else {
                        self.non_finite_count += 1;
                    }
                }
            }
        }

        for k in 0..2 {
            let contact = !airborne && out.contact[k];
            let cur_sole = sample_sole_points(&out.globals, legs[k]);
            if let Some(sole) = cur_sole {
                let (hy, _) = surface_at(kind, sole.heel.x, sole.heel.z);
                let (by, _) = surface_at(kind, sole.ball.x, sole.ball.z);
                let pen_heel = (hy - sole.heel.y).max(0.0);
                let pen_ball = (by - sole.ball.y).max(0.0);
                self.max_penetration_m = self.max_penetration_m.max(pen_heel.max(pen_ball));

                if dt.is_finite()
                    && dt > 1e-6
                    && self.prev_contact[k]
                    && contact
                    && let Some(prev) = self.prev_soles[k]
                {
                    // During a genuine heel-to-toe roll one contact point pivots in place
                    // while the opposite end moves; pure slip translates both heel and ball.
                    let d_heel = horizontal_dist(sole.heel, prev.heel);
                    let d_ball = horizontal_dist(sole.ball, prev.ball);
                    let skate = d_heel.min(d_ball) / dt;
                    if skate.is_finite() {
                        self.peak_skate_mps = self.peak_skate_mps.max(skate);
                    } else {
                        self.non_finite_count += 1;
                    }
                }
            } else {
                self.non_finite_count += 1;
            }
            self.prev_soles[k] = cur_sole;
            self.prev_contact[k] = contact;
        }
    }
}

fn compute_audit_frame_peak_jerk(frames: &[AuditFrame]) -> f32 {
    let mut peak = 0.0_f32;
    for w in frames.windows(4) {
        if !(w[0].root_pos.is_finite()
            && w[1].root_pos.is_finite()
            && w[2].root_pos.is_finite()
            && w[3].root_pos.is_finite()
            && w[0].time_s.is_finite()
            && w[1].time_s.is_finite()
            && w[2].time_s.is_finite()
            && w[3].time_s.is_finite())
        {
            continue;
        }
        let dt0 = w[1].time_s - w[0].time_s;
        let dt1 = w[2].time_s - w[1].time_s;
        let dt2 = w[3].time_s - w[2].time_s;
        if dt0 <= 1e-6 || dt1 <= 1e-6 || dt2 <= 1e-6 {
            continue;
        }
        let v0 = (w[1].root_pos - w[0].root_pos) / dt0;
        let v1 = (w[2].root_pos - w[1].root_pos) / dt1;
        let v2 = (w[3].root_pos - w[2].root_pos) / dt2;
        let a0 = (v1 - v0) / (0.5 * (dt0 + dt1));
        let a1 = (v2 - v1) / (0.5 * (dt1 + dt2));
        let dt_j = 0.25 * (dt0 + 2.0 * dt1 + dt2);
        if dt_j <= 1e-6 {
            continue;
        }
        let jerk = ((a1 - a0) / dt_j).length();
        if jerk.is_finite() {
            peak = peak.max(jerk);
        }
    }
    peak
}

fn compute_audit_frame_drift(frames: &[AuditFrame]) -> f32 {
    let Some(origin) = frames
        .iter()
        .find(|f| f.root_pos.is_finite())
        .map(|f| f.root_pos)
    else {
        return 0.0;
    };
    let mut max_drift = 0.0_f32;
    for f in frames {
        if !f.root_pos.is_finite() {
            continue;
        }
        let lateral = (f.root_pos.x - origin.x).abs();
        let vertical = (f.root_pos.y - origin.y).abs();
        let frame_drift = lateral.max(vertical);
        if frame_drift.is_finite() {
            max_drift = max_drift.max(frame_drift);
        }
    }
    max_drift
}

fn normalize_or_identity(q: Quat) -> Quat {
    if !q.is_finite() {
        return Quat::IDENTITY;
    }
    let len_sq = q.length_squared();
    if len_sq > 1e-12 && len_sq.is_finite() {
        q / len_sq.sqrt()
    } else {
        Quat::IDENTITY
    }
}

fn smoothstep01(x: f32) -> f32 {
    let u = x.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[derive(Clone, Copy, Debug)]
struct TerrainGoals {
    left: WarpTarget,
    right: WarpTarget,
    datum_normal: Vec3,
}

fn flat_terrain_goals(legs: [Leg; 2], out: &Output) -> TerrainGoals {
    let active_window = WarpWindow::new(0.0, 0.0, 1.0);
    let left_pos = out.globals.pos[legs[0].ankle];
    let right_pos = out.globals.pos[legs[1].ankle];
    TerrainGoals {
        left: WarpTarget::new(WarpLimb::LeftFoot, left_pos, active_window),
        right: WarpTarget::new(WarpLimb::RightFoot, right_pos, active_window),
        datum_normal: Vec3::Y,
    }
}

/// Applies terrain height + local `MotionWarper` foot/pelvis adaptation to `out`,
/// returning the resolved foot targets so recovery logic can preserve stance adaptation.
fn apply_terrain_warp(
    warper: &mut MotionWarper,
    sk: &Skeleton,
    legs: [Leg; 2],
    kind: ManeuverKind,
    pelvis_drop_m: f32,
    out: &mut Output,
) -> TerrainGoals {
    let base_y = out.pos.y;
    let (datum_y, datum_normal) = surface_at(kind, out.pos.x, out.pos.z);

    // Shift character capsule datum onto the local supporting surface so large
    // cumulative slope/stair elevations never saturate `max_root_vertical_m`.
    if datum_y.is_finite() && datum_y.abs() > 1e-6 {
        out.root.y += datum_y;
        out.pos.y += datum_y;
        sk.fk(out.root, &out.rot, &mut out.globals);
    }

    let left_ankle = out.globals.pos[legs[0].ankle];
    let right_ankle = out.globals.pos[legs[1].ankle];
    let (ly, ln) = surface_at(kind, left_ankle.x, left_ankle.z);
    let (ry, rn) = surface_at(kind, right_ankle.x, right_ankle.z);

    let active_window = WarpWindow::new(0.0, 0.0, 1.0);
    warper.clear();

    if pelvis_drop_m.abs() > 1e-5 {
        let mut pelvis_goal = out.root;
        pelvis_goal.y -= pelvis_drop_m;
        warper.push_target(
            WarpTarget::new(WarpLimb::Pelvis, pelvis_goal, active_window)
                .with_surface_normal(datum_normal),
        );
    }

    let left_goal = Vec3::new(left_ankle.x, ly + (left_ankle.y - (base_y + datum_y)), left_ankle.z);
    let right_goal = Vec3::new(
        right_ankle.x,
        ry + (right_ankle.y - (base_y + datum_y)),
        right_ankle.z,
    );
    let left_target =
        WarpTarget::new(WarpLimb::LeftFoot, left_goal, active_window).with_surface_normal(ln);
    let right_target =
        WarpTarget::new(WarpLimb::RightFoot, right_goal, active_window).with_surface_normal(rn);
    warper.push_target(left_target);
    warper.push_target(right_target);

    let _ = warper.apply_to_skeleton(sk, &mut out.root, &mut out.rot, &mut out.globals, 0.0);
    TerrainGoals {
        left: left_target,
        right: right_target,
        datum_normal,
    }
}

/// Applies closed-loop balance recovery posture cues (`trunk_lean_rad`, `arm_windmill_rad`)
/// and feeds `com_offset` smoothly through `MotionWarper` while preserving stance-foot
/// terrain adaptation alongside any active swing-foot recovery step.
fn apply_balance_recovery(
    warper: &mut MotionWarper,
    sk: &Skeleton,
    kind: ManeuverKind,
    terrain: TerrainGoals,
    balance: &CaptureBalanceController,
    cmd: &BalanceCommand,
    engage_s: f32,
    out: &mut Output,
) {
    let lean = cmd.trunk_lean_rad;
    if lean.is_finite() && lean.length_squared() > 1e-10 {
        for (name, share) in [("Hips", 0.25_f32), ("Spine1", 0.35), ("Chest", 0.40)] {
            if let Some(j) = sk.find(&[name])
                && j < out.rot.len()
            {
                let delta = Quat::from_rotation_y(lean.y * share)
                    * Quat::from_rotation_z(lean.z * share)
                    * Quat::from_rotation_x(lean.x * share);
                out.rot[j] = normalize_or_identity(out.rot[j] * delta);
            }
        }
    }

    for (name, arm_rad) in [
        ("LeftArm", cmd.arm_windmill_rad[0]),
        ("RightArm", cmd.arm_windmill_rad[1]),
    ] {
        if arm_rad.is_finite()
            && arm_rad.length_squared() > 1e-10
            && let Some(j) = sk.find(&[name])
            && j < out.rot.len()
        {
            let delta = Quat::from_rotation_y(arm_rad.y)
                * Quat::from_rotation_z(arm_rad.z)
                * Quat::from_rotation_x(arm_rad.x);
            out.rot[j] = normalize_or_identity(out.rot[j] * delta);
        }
    }

    sk.fk(out.root, &out.rot, &mut out.globals);

    let active_window = WarpWindow::new(0.0, 0.0, 1.0);
    let engage_w = smoothstep01(engage_s / 0.15);
    warper.clear();

    if cmd.com_offset.is_finite() && cmd.com_offset.length_squared() > 1e-8 {
        let pelvis_goal = out.root + cmd.com_offset * engage_w;
        warper.push_target(
            WarpTarget::new(WarpLimb::Pelvis, pelvis_goal, active_window)
                .with_surface_normal(terrain.datum_normal),
        );
    }

    if let Some(step_target) = balance.to_warp_target(cmd) {
        let swing_left = step_target.limb == WarpLimb::LeftFoot;
        let swing_idx = usize::from(!swing_left);
        out.contact[swing_idx] = false;

        // Preserve stance-foot terrain adaptation alongside the swing-foot target.
        let stance_target = if swing_left {
            terrain.right
        } else {
            terrain.left
        };
        warper.push_target(stance_target);

        let (swing_gy, swing_normal) =
            surface_at(kind, step_target.world_pos.x, step_target.world_pos.z);
        let swing_y = step_target.world_pos.y.max(swing_gy) + ANKLE_FLAT_HEIGHT_M;
        let adjusted_swing = WarpTarget::new(
            step_target.limb,
            Vec3::new(step_target.world_pos.x, swing_y, step_target.world_pos.z),
            active_window,
        )
        .with_surface_normal(swing_normal);
        warper.push_target(adjusted_swing);
    } else {
        warper.push_target(terrain.left);
        warper.push_target(terrain.right);
    }

    let _ = warper.apply_to_skeleton(sk, &mut out.root, &mut out.rot, &mut out.globals, 0.0);
}

/// Applies physiological [`StrideModulation`] posture cues (`torso_stoop_rad`,
/// `head_droop_rad`, `arm_swing_scale`, `asymmetric_limp`) via [`blend_posture_bias`].
fn apply_fatigue_posture(sk: &Skeleton, modulation: &StrideModulation, out: &mut Output) {
    let bias = blend_posture_bias(&PostureBias::default(), modulation);
    let arm_scale = if modulation.arm_swing_scale.is_finite() {
        modulation.arm_swing_scale.clamp(0.0, 1.0)
    } else {
        1.0
    };

    for (name, share) in [("Spine1", 0.35_f32), ("Spine2", 0.35), ("Chest", 0.30)] {
        if let Some(j) = sk.find(&[name])
            && j < out.rot.len()
        {
            let delta = Quat::from_rotation_z(bias.lateral_lean_rad * share)
                * Quat::from_rotation_x(bias.spine_lean_rad * share);
            out.rot[j] = normalize_or_identity(out.rot[j] * delta);
        }
    }

    for (name, share) in [("Neck1", 0.35_f32), ("Neck2", 0.25), ("Head", 0.40)] {
        if let Some(j) = sk.find(&[name])
            && j < out.rot.len()
        {
            let delta = Quat::from_rotation_x(bias.head_pitch_rad * share);
            out.rot[j] = normalize_or_identity(out.rot[j] * delta);
        }
    }

    for (name, side_sign) in [("LeftShoulder", 1.0_f32), ("RightShoulder", -1.0)] {
        if let Some(j) = sk.find(&[name])
            && j < out.rot.len()
        {
            let delta = Quat::from_rotation_z(-bias.shoulder_drop * 1.5 * side_sign);
            out.rot[j] = normalize_or_identity(out.rot[j] * delta);
        }
    }

    for name in ["LeftArm", "RightArm"] {
        if let Some(j) = sk.find(&[name])
            && j < out.rot.len()
        {
            let (ax, ay, az) = out.rot[j].to_euler(EulerRot::XYZ);
            if ax.is_finite() && ay.is_finite() && az.is_finite() {
                out.rot[j] =
                    normalize_or_identity(Quat::from_euler(EulerRot::XYZ, ax * arm_scale, ay, az));
            }
        }
    }

    sk.fk(out.root, &out.rot, &mut out.globals);
}

fn measure_torso_pitch_rad(sk: &Skeleton, out: &Output) -> Option<f32> {
    let head = sk.find(&["Head"])?;
    let head_pos = *out.globals.pos.get(head)?;
    if !head_pos.is_finite() || !out.root.is_finite() || !out.yaw.is_finite() {
        return None;
    }
    let local = yaw_quat(out.yaw).inverse() * (head_pos - out.root);
    if !local.is_finite() || local.y <= 1e-4 {
        return None;
    }
    let pitch = local.z.atan2(local.y);
    pitch.is_finite().then_some(pitch)
}

fn shift_pose_y(sk: &Skeleton, out: &mut Output, dy: f32) {
    if !dy.is_finite() || dy.abs() <= 1e-6 {
        return;
    }
    out.root.y += dy;
    out.pos.y += dy;
    sk.fk(out.root, &out.rot, &mut out.globals);
}

fn build_fatigue_snapshot(progress: f32) -> PhysiologySnapshot {
    let p = progress.clamp(0.0, 1.0);
    PhysiologySnapshot {
        heart_rate_bpm: 68.0 + 116.0 * p,
        resting_hr_bpm: 64.0,
        max_hr_bpm: 190.0,
        spo2: 0.985 - 0.055 * p,
        lactate_mmol: 1.1 + 12.4 * p,
        core_temp_c: 37.0 + 2.5 * p,
        fatigue_groups: [
            0.80 * p,
            0.86 * p,
            0.70 * p,
            0.52 * p,
            0.42 * p,
            0.32 * p,
            0.82 * p,
        ],
        ..PhysiologySnapshot::default()
    }
}

fn maneuver_wish(kind: ManeuverKind, t: f32) -> Wish {
    match kind {
        ManeuverKind::StraightWalk => Wish { velocity: Vec3::Z * 1.35, facing: None },
        ManeuverKind::BriskRun => Wish { velocity: Vec3::Z * 4.4, facing: None },
        ManeuverKind::SharpPivot180 => {
            let dir = if t < 2.0 { Vec3::Z } else { Vec3::NEG_Z };
            Wish { velocity: dir * 1.5, facing: None }
        }
        ManeuverKind::LeftCut90 => {
            let dir = if t < 2.0 { Vec3::Z } else { Vec3::X };
            Wish { velocity: dir * 3.1, facing: None }
        }
        ManeuverKind::RightCut90 => {
            let dir = if t < 2.0 { Vec3::Z } else { Vec3::NEG_X };
            Wish { velocity: dir * 3.1, facing: None }
        }
        ManeuverKind::AbruptStopStart => {
            let spd = if t < 1.5 {
                1.6
            } else if t < 2.5 {
                0.0
            } else if t < 4.0 {
                3.7
            } else {
                0.0
            };
            Wish { velocity: Vec3::Z * spd, facing: None }
        }
        ManeuverKind::Backpedal => Wish { velocity: Vec3::NEG_Z * 1.2, facing: Some(0.0) },
        ManeuverKind::SideStrafe => {
            let x = if t < 2.0 { 1.4 } else { -1.4 };
            Wish { velocity: Vec3::X * x, facing: Some(0.0) }
        }
        ManeuverKind::CrouchWalk => Wish { velocity: Vec3::Z * 0.95, facing: None },
        ManeuverKind::SprintToCrouch => {
            let spd = if t < 1.8 { 5.2 } else { 0.8 };
            Wish { velocity: Vec3::Z * spd, facing: None }
        }
        ManeuverKind::UphillSlope15 | ManeuverKind::DownhillSlope15 | ManeuverKind::SideSlope10 => {
            Wish { velocity: Vec3::Z * 1.25, facing: None }
        }
        ManeuverKind::StairClimb | ManeuverKind::StairDescent => {
            Wish { velocity: Vec3::Z * 0.95, facing: None }
        }
        ManeuverKind::CurbTripRecovery => Wish { velocity: Vec3::Z * 1.30, facing: None },
        ManeuverKind::LateralShoveRecovery => Wish { velocity: Vec3::ZERO, facing: Some(0.0) },
        ManeuverKind::JumpAndLand => Wish { velocity: Vec3::Z * 1.40, facing: None },
        ManeuverKind::FatigueRampWalk => Wish { velocity: Vec3::Z * 1.55, facing: None },
        ManeuverKind::EnduranceDrift10Min => Wish { velocity: Vec3::Z * 1.35, facing: None },
    }
}

fn maneuver_duration_s(kind: ManeuverKind) -> f32 {
    match kind {
        ManeuverKind::StraightWalk => 4.0,
        ManeuverKind::BriskRun => 4.0,
        ManeuverKind::SharpPivot180 => 4.5,
        ManeuverKind::LeftCut90 => 4.0,
        ManeuverKind::RightCut90 => 4.0,
        ManeuverKind::AbruptStopStart => 5.0,
        ManeuverKind::Backpedal => 4.0,
        ManeuverKind::SideStrafe => 4.0,
        ManeuverKind::CrouchWalk => 4.0,
        ManeuverKind::SprintToCrouch => 4.0,
        ManeuverKind::UphillSlope15 => 4.0,
        ManeuverKind::DownhillSlope15 => 4.0,
        ManeuverKind::SideSlope10 => 4.0,
        ManeuverKind::StairClimb => 4.5,
        ManeuverKind::StairDescent => 4.5,
        ManeuverKind::CurbTripRecovery => 4.0,
        ManeuverKind::LateralShoveRecovery => 4.0,
        ManeuverKind::JumpAndLand => 2.8,
        ManeuverKind::FatigueRampWalk => 6.0,
        ManeuverKind::EnduranceDrift10Min => ENDURANCE_DURATION_S,
    }
}

fn start_clip_for(kind: ManeuverKind) -> &'static str {
    match kind {
        ManeuverKind::LateralShoveRecovery | ManeuverKind::AbruptStopStart => "stand",
        ManeuverKind::BriskRun | ManeuverKind::SprintToCrouch => "run",
        _ => "walk",
    }
}

fn run_maneuver_with(
    kind: ManeuverKind,
    db: &Arc<Database>,
    index: &Arc<QuantizedSoaIndex>,
    thresholds: TortureThresholds,
) -> ManeuverResult {
    let fps = if db.fps.is_finite() && db.fps > 1.0 { db.fps } else { 30.0 };
    let dt = 1.0 / fps;
    let duration_s = maneuver_duration_s(kind);
    let total_frames = (duration_s * fps).round().max(1.0) as usize;

    let mut matcher = Matcher::new(db.clone(), start_clip_for(kind), Vec3::ZERO, 0.0)
        .with_index(index.clone());

    let mut warper = MotionWarper::new(WarpLimits::default());
    let mut balance = CaptureBalanceController::new(BalanceConfig::default());
    let mut phys_bridge = PhysiologyStyleBridge::new(0.35);

    let mut out = Output::default();
    let mut acc = MetricsAccumulator::default();
    let legs = db.rig.legs;
    let sk = &db.skeleton;

    let mut trip_fired = false;
    let mut shove_fired = false;
    let mut balance_fell = false;
    let mut balance_engage_s = 0.0_f32;

    let mut stoop_early_sum = 0.0_f32;
    let mut stoop_early_n = 0usize;
    let mut stoop_late_sum = 0.0_f32;
    let mut stoop_late_n = 0usize;
    let ramp_window = (total_frames / 6).max(1);

    const JUMP_START_S: f32 = 0.80;
    const JUMP_VY0_MPS: f32 = 2.70;
    let jump_flight_s = 2.0 * JUMP_VY0_MPS / STANDARD_GRAVITY_MPS2;

    let start_pos = Vec3::ZERO;
    let mut max_drift_m = 0.0_f32;

    for i in 0..total_frames {
        let t = i as f32 * dt;
        let base_wish = maneuver_wish(kind, t);

        let (wish, fatigue_mod) = if kind == ManeuverKind::FatigueRampWalk {
            let progress = if total_frames > 1 {
                i as f32 / (total_frames - 1) as f32
            } else {
                1.0
            };
            let snap = build_fatigue_snapshot(progress);
            let (_, modulation) = phys_bridge.update(&snap, dt);
            (modulate_wish(&base_wish, &modulation), Some(modulation))
        } else {
            (base_wish, None)
        };

        matcher.step(&wish, &mut out);

        if let Some(modulation) = fatigue_mod {
            apply_fatigue_posture(sk, &modulation, &mut out);
            if let Some(pitch) = measure_torso_pitch_rad(sk, &out) {
                if i < ramp_window {
                    stoop_early_sum += pitch;
                    stoop_early_n += 1;
                } else if i >= total_frames.saturating_sub(ramp_window) {
                    stoop_late_sum += pitch;
                    stoop_late_n += 1;
                }
            }
        }

        let mut airborne = false;
        match kind {
            ManeuverKind::CrouchWalk => {
                let _ = apply_terrain_warp(
                    &mut warper,
                    sk,
                    legs,
                    kind,
                    CROUCH_PELVIS_DROP_M,
                    &mut out,
                );
            }
            ManeuverKind::SprintToCrouch => {
                let ramp = ((t - 1.8) / 0.45).clamp(0.0, 1.0);
                let drop = CROUCH_PELVIS_DROP_M * ramp * ramp * (3.0 - 2.0 * ramp);
                let _ = apply_terrain_warp(&mut warper, sk, legs, kind, drop, &mut out);
            }
            ManeuverKind::UphillSlope15
            | ManeuverKind::DownhillSlope15
            | ManeuverKind::SideSlope10
            | ManeuverKind::StairClimb
            | ManeuverKind::StairDescent => {
                let _ = apply_terrain_warp(&mut warper, sk, legs, kind, 0.0, &mut out);
            }
            ManeuverKind::CurbTripRecovery => {
                let terrain = apply_terrain_warp(&mut warper, sk, legs, kind, 0.0, &mut out);
                let lf = out.globals.pos[legs[0].ankle];
                let rf = out.globals.pos[legs[1].ankle];
                let (gy, _) = surface_at(kind, out.pos.x, out.pos.z);
                if !trip_fired && out.pos.z >= CURB_START_Z_M {
                    trip_fired = true;
                    balance_engage_s = 0.0;
                    balance.reset(Vec3::new(out.pos.x, gy + balance.config().com_height_m, out.pos.z));
                    balance.apply_impulse(Vec3::new(0.0, 0.0, 95.0), 0.25);
                }
                if trip_fired {
                    balance_engage_s += dt;
                    let cmd = balance.step(dt, lf, rf, gy);
                    if cmd.phase == RecoveryPhase::Fallen {
                        balance_fell = true;
                    }
                    apply_balance_recovery(
                        &mut warper,
                        sk,
                        kind,
                        terrain,
                        &balance,
                        &cmd,
                        balance_engage_s,
                        &mut out,
                    );
                }
            }
            ManeuverKind::LateralShoveRecovery => {
                let terrain = flat_terrain_goals(legs, &out);
                let lf = out.globals.pos[legs[0].ankle];
                let rf = out.globals.pos[legs[1].ankle];
                if !shove_fired && t >= 1.0 {
                    shove_fired = true;
                    balance_engage_s = 0.0;
                    balance.reset(Vec3::new(out.pos.x, balance.config().com_height_m, out.pos.z));
                    balance.apply_impulse(Vec3::new(140.0, 0.0, 0.0), balance.config().com_height_m);
                }
                if shove_fired {
                    balance_engage_s += dt;
                    let cmd = balance.step(dt, lf, rf, 0.0);
                    if cmd.phase == RecoveryPhase::Fallen {
                        balance_fell = true;
                    }
                    apply_balance_recovery(
                        &mut warper,
                        sk,
                        kind,
                        terrain,
                        &balance,
                        &cmd,
                        balance_engage_s,
                        &mut out,
                    );
                }
            }
            ManeuverKind::JumpAndLand => {
                let tau = t - JUMP_START_S;
                if tau >= 0.0 && tau < jump_flight_s {
                    let dy = (JUMP_VY0_MPS * tau - 0.5 * STANDARD_GRAVITY_MPS2 * tau * tau).max(0.0);
                    shift_pose_y(sk, &mut out, dy);
                    airborne = true;
                }
            }
            _ => {}
        }

        acc.observe(kind, dt, &out, legs, airborne);
        if kind == ManeuverKind::EnduranceDrift10Min {
            let lateral = (out.pos.x - start_pos.x).abs();
            let vertical = (out.pos.y - start_pos.y).abs();
            let tracking = (out.pos - out.sim_pos).with_y(0.0).length();
            // Heading yaw drift converted to metres at a 1.0 m lever arm.
            let yaw_drift_m = wrap_pi(out.yaw - out.sim_yaw).abs();
            let frame_drift = lateral.max(vertical).max(tracking).max(yaw_drift_m);
            if frame_drift.is_finite() {
                max_drift_m = max_drift_m.max(frame_drift);
            } else {
                acc.non_finite_count += 1;
            }
        }
    }

    let drift_m = if kind == ManeuverKind::EnduranceDrift10Min {
        sanitize_non_neg(max_drift_m)
    } else {
        0.0
    };

    let mut maneuver_failures = Vec::new();
    if balance_fell {
        maneuver_failures.push("balance controller fell".to_string());
    }
    if kind == ManeuverKind::FatigueRampWalk {
        let stoop_early = if stoop_early_n > 0 {
            stoop_early_sum / stoop_early_n as f32
        } else {
            0.0
        };
        let stoop_late = if stoop_late_n > 0 {
            stoop_late_sum / stoop_late_n as f32
        } else {
            0.0
        };
        if stoop_early_n == 0 || stoop_late_n == 0 || stoop_late <= stoop_early + 0.05 {
            maneuver_failures.push(format!(
                "fatigue stoop did not progress ({stoop_early:.3} -> {stoop_late:.3} rad)"
            ));
        }
    }

    let mut result = ManeuverResult {
        maneuver: kind,
        frames: acc.frames,
        duration_s: sanitize_non_neg(acc.frames as f32 * dt),
        peak_skate_mps: sanitize_non_neg(acc.peak_skate_mps),
        max_penetration_m: sanitize_non_neg(acc.max_penetration_m),
        peak_jerk_mps3: sanitize_non_neg(acc.peak_jerk_mps3),
        non_finite_count: acc.non_finite_count,
        drift_m,
        maneuver_failures,
        passed: false,
        failure_reason: None,
    };

    apply_evaluation(&mut result, thresholds);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn clean_audit_frames(count: usize) -> Vec<AuditFrame> {
        let dt = 1.0 / 60.0;
        (0..count)
            .map(|i| AuditFrame {
                time_s: i as f32 * dt,
                root_pos: Vec3::new(0.0, 0.92, i as f32 * dt * 0.5),
                left_foot_pos: Vec3::new(0.09, 0.0, 0.0),
                right_foot_pos: Vec3::new(-0.09, 0.06, i as f32 * dt * 0.8),
                left_contact: true,
                right_contact: false,
                airborne: false,
                head_rot: Some(Quat::IDENTITY),
            })
            .collect()
    }

    #[test]
    fn maneuver_kind_has_twenty_unique_slugs() {
        assert_eq!(ManeuverKind::ALL.len(), 20);
        let slugs: HashSet<&str> = ManeuverKind::ALL.iter().map(|k| k.slug()).collect();
        assert_eq!(slugs.len(), 20);
        assert!(slugs.iter().all(|s| !s.is_empty()));
    }

    #[test]
    fn run_all_completes_twenty_maneuvers_with_finite_metrics() {
        let suite = TortureSuite::default();
        let report = suite.run_all();
        assert_eq!(report.total, 20);
        assert_eq!(report.results.len(), 20);
        assert_eq!(report.passed + report.failed, 20);
        assert_eq!(report.promote_pack, report.failed == 0);
        for res in &report.results {
            assert!(res.frames > 0, "{} produced zero frames", res.maneuver.slug());
            assert!(res.duration_s.is_finite() && res.duration_s > 0.0);
            assert!(res.peak_skate_mps.is_finite());
            assert!(res.max_penetration_m.is_finite());
            assert!(res.peak_jerk_mps3.is_finite());
            assert!(res.drift_m.is_finite());
            assert_eq!(res.non_finite_count, 0, "{} produced non-finite output", res.maneuver.slug());
            eprintln!(
                "torture {:24} frames={:5} skate={:.4}m/s pen={:.4}m jerk={:.1}m/s3 drift={:.4}m ok={}",
                res.maneuver.slug(),
                res.frames,
                res.peak_skate_mps,
                res.max_penetration_m,
                res.peak_jerk_mps3,
                res.drift_m,
                res.passed,
            );
        }
    }

    #[test]
    fn injected_foot_skate_defect_blocks_promotion() {
        let thresholds = TortureThresholds::default();
        let mut frames = clean_audit_frames(20);
        frames[10].left_foot_pos.z += 0.05; // 3.0 m/s skate while planted.
        let defective = TortureSuite::evaluate_frame_defect("straight-walk", &frames, thresholds);
        assert!(!defective.passed);
        assert!(defective.peak_skate_mps > thresholds.peak_skate_mps);

        let report = TortureReport::evaluate_gate(vec![defective], thresholds);
        assert!(!report.promote_pack);
        assert_eq!(report.failed, 1);
    }

    #[test]
    fn injected_floor_penetration_defect_blocks_promotion() {
        let thresholds = TortureThresholds::default();
        let mut frames = clean_audit_frames(20);
        frames[5].left_foot_pos.y = -0.025; // 25 mm below floor.
        let defective = TortureSuite::evaluate_frame_defect("straight-walk", &frames, thresholds);
        assert!(!defective.passed);
        assert!(defective.max_penetration_m > thresholds.max_penetration_m);

        let report = TortureReport::evaluate_gate(vec![defective], thresholds);
        assert!(!report.promote_pack);
        assert_eq!(report.failed, 1);
    }

    #[test]
    fn injected_nan_frame_blocks_promotion() {
        let thresholds = TortureThresholds::default();
        let mut frames = clean_audit_frames(20);
        frames[7].root_pos.x = f32::NAN;
        let defective = TortureSuite::evaluate_frame_defect("straight-walk", &frames, thresholds);
        assert!(!defective.passed);
        assert!(defective.non_finite_count > 0);

        let report = TortureReport::evaluate_gate(vec![defective], thresholds);
        assert!(!report.promote_pack);
        assert_eq!(report.failed, 1);
    }

    #[test]
    fn run_maneuver_is_deterministic() {
        let suite = TortureSuite::default();
        let a = suite.run_maneuver(ManeuverKind::LeftCut90);
        let b = suite.run_maneuver(ManeuverKind::LeftCut90);
        assert_eq!(a, b);
    }

    #[test]
    fn torture_report_json_round_trip() {
        let thresholds = TortureThresholds::default();
        let clean = TortureSuite::evaluate_frame_defect(
            "straight-walk",
            &clean_audit_frames(12),
            thresholds,
        );
        let report = TortureReport::evaluate_gate(vec![clean], thresholds);
        assert!(report.promote_pack);
        let json = report.to_json().expect("report should serialize to JSON");
        let parsed: TortureReport =
            serde_json::from_str(&json).expect("report JSON should deserialize cleanly");
        assert_eq!(parsed, report);
    }

    #[test]
    fn unknown_slug_and_endurance_drift_in_evaluate_frame_defect() {
        let thresholds = TortureThresholds::default();
        let unknown = TortureSuite::evaluate_frame_defect(
            "not-a-maneuver",
            &clean_audit_frames(12),
            thresholds,
        );
        assert!(!unknown.passed);
        assert!(
            unknown
                .failure_reason
                .as_deref()
                .is_some_and(|r| r.contains("unknown maneuver slug"))
        );

        let mut drift_frames = clean_audit_frames(12);
        drift_frames[6].root_pos.x = 0.12;
        let drifted = TortureSuite::evaluate_frame_defect(
            ManeuverKind::EnduranceDrift10Min.slug(),
            &drift_frames,
            thresholds,
        );
        assert!(!drifted.passed);
        assert!((drifted.drift_m - 0.12).abs() < 1e-5);
    }

    #[test]
    fn invalid_replay_timestamps_block_promotion() {
        let permissive = TortureThresholds {
            peak_skate_mps: 100.0,
            max_penetration_m: 1.0,
            peak_jerk_mps3: 10_000.0,
            max_non_finite: 10,
            endurance_drift_m: 10.0,
        };

        // Duplicate timestamps with a moving planted foot must not pass as clean.
        let mut dup = clean_audit_frames(12);
        dup[5].time_s = dup[4].time_s;
        dup[5].left_foot_pos.z += 0.25;
        let dup_res = TortureSuite::evaluate_frame_defect("straight-walk", &dup, permissive);
        assert!(!dup_res.passed);
        assert!(!dup_res.maneuver_failures.is_empty());
        assert!(
            dup_res
                .failure_reason
                .as_deref()
                .is_some_and(|r| r.contains("non_monotonic_time_count"))
        );
        let dup_report = TortureReport::evaluate_gate(vec![dup_res], permissive);
        assert!(!dup_report.promote_pack);
        assert_eq!(dup_report.failed, 1);

        // Decreasing timestamps must also be rejected even under permissive thresholds.
        let mut dec = clean_audit_frames(12);
        dec[6].time_s = dec[5].time_s - 0.01;
        let dec_res = TortureSuite::evaluate_frame_defect("straight-walk", &dec, permissive);
        assert!(!dec_res.passed);
        assert!(
            dec_res
                .failure_reason
                .as_deref()
                .is_some_and(|r| r.contains("non_monotonic_time_count"))
        );
        let dec_report = TortureReport::evaluate_gate(vec![dec_res], permissive);
        assert!(!dec_report.promote_pack);
        assert_eq!(dec_report.failed, 1);
    }

    #[test]
    fn evaluate_gate_clears_obsolete_threshold_failures_and_preserves_maneuver_failures() {
        let strict = TortureThresholds::default();
        let relaxed = TortureThresholds {
            peak_skate_mps: 0.50,
            ..TortureThresholds::default()
        };

        let mut frames = clean_audit_frames(20);
        // 0.005 m in 1/60 s = 0.30 m/s planted-foot skate (fails strict 0.08, passes relaxed 0.50).
        frames[10].left_foot_pos.z += 0.005;

        // Threshold-only failure clears when re-evaluated with permissive thresholds.
        let threshold_only = TortureSuite::evaluate_frame_defect("straight-walk", &frames, strict);
        assert!(!threshold_only.passed);
        assert!(threshold_only.maneuver_failures.is_empty());
        assert!(threshold_only.peak_skate_mps > strict.peak_skate_mps);

        let relaxed_report = TortureReport::evaluate_gate(vec![threshold_only], relaxed);
        assert!(relaxed_report.promote_pack);
        assert_eq!(relaxed_report.passed, 1);
        assert_eq!(relaxed_report.failed, 0);
        assert!(relaxed_report.results[0].passed);
        assert_eq!(relaxed_report.results[0].failure_reason, None);

        // Re-evaluating stricter rejects again.
        let strict_again = TortureReport::evaluate_gate(relaxed_report.results, strict);
        assert!(!strict_again.promote_pack);
        assert!(!strict_again.results[0].passed);
        assert!(strict_again.results[0].failure_reason.is_some());

        // Combined threshold + maneuver-specific failure preserves the maneuver failure across
        // JSON serialization and relaxed re-evaluation while dropping the obsolete threshold note.
        let mut combined = TortureSuite::evaluate_frame_defect("straight-walk", &frames, strict);
        combined
            .maneuver_failures
            .push("balance controller fell".to_string());
        let saved = TortureReport::evaluate_gate(vec![combined], strict);
        let json = saved.to_json().expect("serialize combined report");
        let reloaded: TortureReport =
            serde_json::from_str(&json).expect("deserialize combined report");
        let re_eval = TortureReport::evaluate_gate(reloaded.results, relaxed);
        assert!(!re_eval.promote_pack);
        assert_eq!(re_eval.failed, 1);
        assert!(!re_eval.results[0].passed);
        assert_eq!(
            re_eval.results[0].failure_reason.as_deref(),
            Some("balance controller fell")
        );
    }

    #[test]
    fn multi_pillar_single_tick_composition_and_telemetry() {
        use foreplay_motion::duo_instinct::{
            DuoAgentState, DuoInstinctChannel, DuoInteractionKind, apply_duo_arm_ik,
        };
        use foreplay_motion::prosody_face::{AudioProsodyExtractor, ProsodyFaceDriver};
        use foreplay_motion::speech::{Phone, Sound};

        let sk = own::skeleton();
        let rest_pose = own::stand(&own::Style::default()).rot[0].clone();
        let mut rot_a = rest_pose.clone();
        let mut rot_b = rest_pose.clone();
        let mut g_a = Globals::default();
        let mut g_b = Globals::default();
        let root_a = Vec3::new(0.0, 0.88, -0.35);
        let root_b = Vec3::new(0.0, 0.88, 0.35);

        let mut phys = PhysiologyStyleBridge::default();
        let mut bal = CaptureBalanceController::default();
        let mut warper = MotionWarper::default();
        let mut audio = AudioProsodyExtractor::default();
        let mut face = ProsodyFaceDriver::default();
        let mut duo = DuoInstinctChannel::for_kind(DuoInteractionKind::Handshake);

        let sounds = [
            Sound { phone: Phone::A, start: 0.0, end: 0.12 },
            Sound { phone: Phone::M, start: 0.12, end: 0.20 },
            Sound { phone: Phone::O, start: 0.20, end: 0.34 },
            Sound { phone: Phone::B, start: 0.34, end: 0.42 },
            Sound { phone: Phone::F, start: 0.42, end: 0.54 },
        ];
        // Synthetic 16 kHz voiced PCM frame at 180 Hz (512 samples = 32 ms).
        let pcm: Vec<f32> = (0..512)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                0.35 * (std::f32::consts::TAU * 180.0 * t).sin()
                    + 0.12 * (std::f32::consts::TAU * 360.0 * t).sin()
            })
            .collect();

        bal.apply_impulse(Vec3::new(0.0, 0.0, 145.0), 0.96);

        let dt = 1.0 / 60.0;
        let ticks = 120usize;
        let mut lipm_com_z = Vec::with_capacity(ticks);
        let mut lipm_xi_z = Vec::with_capacity(ticks);
        let mut kuramoto_err = Vec::with_capacity(ticks);
        let mut phase_a = 0.0f32;
        let mut phase_b = std::f32::consts::PI - 0.1;
        let mut min_mbp_gap = f32::INFINITY;
        let mut last_pitch_hz = 0.0f32;

        let t0 = std::time::Instant::now();
        for tick in 0..ticks {
            let t_sec = tick as f32 * dt;
            let fatigue = (tick as f32 / ticks as f32) * 0.85;
            let snap = PhysiologySnapshot {
                heart_rate_bpm: 72.0 + fatigue * 98.0,
                lactate_mmol: 1.1 + fatigue * 8.0,
                fatigue_groups: [fatigue; 7],
                ..PhysiologySnapshot::default()
            };
            let (_style, modulation) = phys.update(&snap, dt);
            assert!(modulation.stride_length_scale.is_finite());

            let cmd = bal.step(
                dt,
                Vec3::new(0.12, 0.0, 0.0),
                Vec3::new(-0.12, 0.0, 0.0),
                0.0,
            );
            lipm_com_z.push(bal.com_pos().z);
            lipm_xi_z.push(cmd.capture_point_xz[1]);

            warper.clear();
            if let Some(wt) = bal.to_warp_target(&cmd) {
                warper.push_target(wt);
            }
            let mut root_a_eff = root_a + Vec3::new(0.0, -modulation.torso_stoop_rad * 0.04, 0.0);
            let _wr = warper.apply_to_skeleton(&sk, &mut root_a_eff, &mut rot_a, &mut g_a, 0.0);

            let pros = audio.process_frame(&pcm);
            if let Some(hz) = audio.last_pitch_hz() {
                last_pitch_hz = hz;
            }
            let fout = face.step_timed_sounds(&sounds, t_sec % 0.54, dt, Some(&pros));
            assert!(fout.lip_gap_estimate.is_finite());
            if (0.14..0.19).contains(&(t_sec % 0.54)) || (0.36..0.41).contains(&(t_sec % 0.54)) {
                min_mbp_gap = min_mbp_gap.min(fout.lip_gap_estimate);
            }

            let agent_a = DuoAgentState {
                root_pos: Vec3::new(0.0, 0.0, -0.35),
                root_yaw: 0.0,
                velocity: Vec3::ZERO,
                phase_rad: phase_a,
                height_m: 1.78,
                mass_kg: 74.0,
                requesting_release: false,
            };
            let agent_b = DuoAgentState {
                root_pos: Vec3::new(0.0, 0.0, 0.35),
                root_yaw: std::f32::consts::PI,
                velocity: Vec3::ZERO,
                phase_rad: phase_b,
                height_m: 1.64,
                mass_kg: 62.0,
                requesting_release: false,
            };
            let sync = duo.step(&agent_a, &agent_b, dt);
            phase_a = sync.a_phase_rad;
            phase_b = sync.b_phase_rad;
            kuramoto_err.push(sync.phase_error_rad.abs());
            let _errs = apply_duo_arm_ik(
                &sk, &mut rot_a, &mut g_a, root_a_eff,
                &sk, &mut rot_b, &mut g_b, root_b,
                DuoInteractionKind::Handshake, &sync,
            );
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        let us_per_tick = elapsed_us / ticks as f64;
        assert!(last_pitch_hz > 174.0 && last_pitch_hz < 186.0, "unexpected pitch {last_pitch_hz}");
        assert!(min_mbp_gap <= 0.02, "bilabial gap {min_mbp_gap} exceeded 0.02");
        assert!(
            kuramoto_err.last().copied().unwrap_or(1.0) < 0.05,
            "kuramoto failed to converge: {:?}",
            kuramoto_err.last()
        );
        eprintln!(
            "telemetry: us_per_tick={us_per_tick:.1} yin_180hz={last_pitch_hz:.2} min_mbp_gap={min_mbp_gap:.4} final_kuramoto_err={:.4}",
            kuramoto_err.last().copied().unwrap_or(0.0)
        );
        let lipm_samples: Vec<String> = (0..ticks)
            .step_by(6)
            .map(|i| format!("{:.3}:{:.3}", lipm_com_z[i], lipm_xi_z[i]))
            .collect();
        let kura_samples: Vec<String> = (0..ticks)
            .step_by(6)
            .map(|i| format!("{:.3}", kuramoto_err[i]))
            .collect();
        eprintln!("lipm_curve: {}", lipm_samples.join(","));
        eprintln!("kuramoto_curve: {}", kura_samples.join(","));
    }
}
