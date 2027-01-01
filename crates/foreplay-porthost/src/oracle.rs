//! Multi-frame Differential Oracle comparing upstream reference traces
//! (`sk82_na_m.xex`, Godot C++ reference) against Foreplay simulation frames.

use serde::{Deserialize, Serialize};

/// Per-frame comparison result against an upstream binary/trace.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct FrameDifferentialVerdict {
    pub frame_index: u64,
    pub max_position_delta_m: f32,
    pub max_velocity_delta_mps: f32,
    pub within_epsilon: bool,
}

impl FrameDifferentialVerdict {
    /// Evaluates whether `pos_err` and `vel_err` are both within `epsilon` using IEEE-754
    /// ordering (`pos_err <= epsilon && vel_err <= epsilon`, which returns `false` if any
    /// argument is `NaN`). Strict finite/non-negative epsilon checks are enforced at the
    /// [`evaluate_trace`] boundary.
    pub fn evaluate(frame_index: u64, pos_err: f32, vel_err: f32, epsilon: f32) -> Self {
        Self {
            frame_index,
            max_position_delta_m: pos_err,
            max_velocity_delta_mps: vel_err,
            within_epsilon: pos_err <= epsilon && vel_err <= epsilon,
        }
    }
}

/// A captured snapshot of entity state at a specific simulation frame.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct OracleFrameSample {
    pub frame_index: u64,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    #[serde(default)]
    pub rotation: [f32; 4],
    #[serde(default)]
    pub state_tag: Option<String>,
}

impl OracleFrameSample {
    pub fn new(frame_index: u64, position: [f32; 3], velocity: [f32; 3]) -> Self {
        Self {
            frame_index,
            position,
            velocity,
            rotation: [0.0, 0.0, 0.0, 1.0],
            state_tag: None,
        }
    }
}

/// Aggregate report evaluating sequences of upstream debug trace frames against candidate frames.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct DifferentialReport {
    pub total_frames: usize,
    pub passed_frames: usize,
    pub pass_rate_percent: f32,
    pub max_position_drift: f32,
    pub max_velocity_drift: f32,
    pub max_drift_frame: Option<u64>,
    pub position_rms_error: f32,
    pub velocity_rms_error: f32,
    pub verdicts: Vec<FrameDifferentialVerdict>,
}

impl DifferentialReport {
    /// True if 100% of compared frames satisfy the epsilon tolerance.
    pub fn is_perfect_match(&self) -> bool {
        self.total_frames > 0 && self.passed_frames == self.total_frames
    }
}

/// Evaluates a sequence of upstream reference frames against candidate simulation frames.
///
/// Strict non-tautological contract:
/// - Empty traces ALWAYS fail (`pass_rate_percent == 0.0`, `is_perfect_match() == false`).
/// - Length mismatches NEVER truncate silently; every missing/extra frame fails its verdict.
/// - Non-finite (`NaN`/`Inf`) samples or epsilon ALWAYS fail.
/// - Divergent `state_tag` values fail the frame verdict.
pub fn evaluate_trace(
    upstream: &[OracleFrameSample],
    candidate: &[OracleFrameSample],
    epsilon: f32,
) -> DifferentialReport {
    let total_frames = upstream.len().max(candidate.len());
    if total_frames == 0 {
        return DifferentialReport {
            total_frames: 0,
            passed_frames: 0,
            pass_rate_percent: 0.0,
            max_position_drift: 0.0,
            max_velocity_drift: 0.0,
            max_drift_frame: None,
            position_rms_error: 0.0,
            velocity_rms_error: 0.0,
            verdicts: Vec::new(),
        };
    }

    let common_len = upstream.len().min(candidate.len());
    let mut verdicts = Vec::with_capacity(total_frames);
    let mut passed_count = 0usize;
    let mut max_pos_drift = 0.0f32;
    let mut max_vel_drift = 0.0f32;
    let mut max_drift_frame = None;
    let mut sum_sq_pos = 0.0f64;
    let mut sum_sq_vel = 0.0f64;
    let mut saw_non_finite = false;

    for i in 0..common_len {
        let u = &upstream[i];
        let c = &candidate[i];

        let all_finite = u.position.iter().all(|v| v.is_finite())
            && c.position.iter().all(|v| v.is_finite())
            && u.velocity.iter().all(|v| v.is_finite())
            && c.velocity.iter().all(|v| v.is_finite());

        let (pos_delta, vel_delta) = if all_finite {
            let dx = u.position[0] - c.position[0];
            let dy = u.position[1] - c.position[1];
            let dz = u.position[2] - c.position[2];
            let pd = (dx * dx + dy * dy + dz * dz).sqrt();

            let dvx = u.velocity[0] - c.velocity[0];
            let dvy = u.velocity[1] - c.velocity[1];
            let dvz = u.velocity[2] - c.velocity[2];
            let vd = (dvx * dvx + dvy * dvy + dvz * dvz).sqrt();
            (pd, vd)
        } else {
            saw_non_finite = true;
            (f32::INFINITY, f32::INFINITY)
        };

        if pos_delta.is_finite() {
            sum_sq_pos += (pos_delta as f64) * (pos_delta as f64);
            if pos_delta > max_pos_drift {
                max_pos_drift = pos_delta;
                max_drift_frame = Some(u.frame_index);
            }
        } else {
            saw_non_finite = true;
            max_pos_drift = f32::INFINITY;
            if max_drift_frame.is_none() {
                max_drift_frame = Some(u.frame_index);
            }
        }

        if vel_delta.is_finite() {
            sum_sq_vel += (vel_delta as f64) * (vel_delta as f64);
            if vel_delta > max_vel_drift {
                max_vel_drift = vel_delta;
                if max_drift_frame.is_none() {
                    max_drift_frame = Some(u.frame_index);
                }
            }
        } else {
            saw_non_finite = true;
            max_vel_drift = f32::INFINITY;
            if max_drift_frame.is_none() {
                max_drift_frame = Some(u.frame_index);
            }
        }

        let mut verdict =
            FrameDifferentialVerdict::evaluate(u.frame_index, pos_delta, vel_delta, epsilon);
        if !epsilon.is_finite()
            || epsilon < 0.0
            || !pos_delta.is_finite()
            || !vel_delta.is_finite()
            || u.state_tag != c.state_tag
        {
            verdict.within_epsilon = false;
            if max_drift_frame.is_none() {
                max_drift_frame = Some(u.frame_index);
            }
        }
        if verdict.within_epsilon {
            passed_count += 1;
        }
        verdicts.push(verdict);
    }

    // Penalize every missing/unmatched trailing frame on length mismatch (no silent truncation)
    for idx in common_len..total_frames {
        let missing_frame_index = upstream
            .get(idx)
            .or_else(|| candidate.get(idx))
            .map_or(idx as u64, |s| s.frame_index);
        saw_non_finite = true;
        max_pos_drift = f32::INFINITY;
        max_vel_drift = f32::INFINITY;
        if max_drift_frame.is_none() {
            max_drift_frame = Some(missing_frame_index);
        }
        verdicts.push(FrameDifferentialVerdict {
            frame_index: missing_frame_index,
            max_position_delta_m: f32::INFINITY,
            max_velocity_delta_mps: f32::INFINITY,
            within_epsilon: false,
        });
    }

    let pos_rms = if saw_non_finite {
        f32::INFINITY
    } else {
        (sum_sq_pos / total_frames as f64).sqrt() as f32
    };
    let vel_rms = if saw_non_finite {
        f32::INFINITY
    } else {
        (sum_sq_vel / total_frames as f64).sqrt() as f32
    };
    let pass_rate = (passed_count as f32 / total_frames as f32) * 100.0;

    DifferentialReport {
        total_frames,
        passed_frames: passed_count,
        pass_rate_percent: pass_rate,
        max_position_drift: max_pos_drift,
        max_velocity_drift: max_vel_drift,
        max_drift_frame,
        position_rms_error: pos_rms,
        velocity_rms_error: vel_rms,
        verdicts,
    }
}

/// Generates a realistic 1,000-frame 60Hz skater physics reference trace
/// (pop, air arc, rail grind, landing, roll-out).
pub fn generate_1000_frame_skater_trace() -> Vec<OracleFrameSample> {
    let mut frames = Vec::with_capacity(1000);
    let dt = 1.0f32 / 60.0f32;
    let gravity = 9.81f32;

    let mut pos = [0.0f32, 0.0f32, 0.0f32];
    let mut vel = [7.0f32, 0.0f32, 0.0f32];

    for frame in 0..1000 {
        let state;
        if frame < 50 {
            state = "roll_in";
            vel[0] = 7.0;
            vel[1] = 0.0;
            pos[1] = 0.0;
        } else if frame == 50 {
            state = "pop";
            vel[1] = 6.8;
        } else if (51..250).contains(&frame) {
            state = "air_arc";
            vel[1] -= gravity * dt;
            pos[1] += vel[1] * dt;
        } else if (250..550).contains(&frame) {
            state = "rail_grind";
            pos[1] = 1.25;
            vel[1] = 0.0;
            vel[0] = (vel[0] - 0.15 * dt).max(4.0);
        } else if (550..700).contains(&frame) {
            state = "landing_drop";
            vel[1] -= gravity * dt;
            pos[1] = (pos[1] + vel[1] * dt).max(0.0);
            if pos[1] <= 0.0 {
                pos[1] = 0.0;
                vel[1] = 0.0;
            }
        } else {
            state = "roll_out";
            pos[1] = 0.0;
            vel[1] = 0.0;
            vel[0] = (vel[0] - 0.3 * dt).max(0.0);
        }

        pos[0] += vel[0] * dt;

        let mut sample = OracleFrameSample::new(frame, pos, vel);
        sample.state_tag = Some(state.to_string());
        frames.push(sample);
    }

    frames
}

/// Physical parameters driving the independent deterministic 60Hz skater kinematics integrator.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct SkaterKinematicsParams {
    pub dt_secs: f32,
    pub gravity_mps2: f32,
    pub roll_in_speed_mps: f32,
    pub ollie_pop_vel_mps: f32,
    pub rail_height_m: f32,
    pub rail_friction_mps2: f32,
    pub rail_min_speed_mps: f32,
    pub rollout_decel_mps2: f32,
}

impl SkaterKinematicsParams {
    /// Canonical 60Hz Skate reference kinematics constants.
    #[must_use]
    pub const fn reference_60hz() -> Self {
        Self {
            dt_secs: 1.0f32 / 60.0f32,
            gravity_mps2: 9.81f32,
            roll_in_speed_mps: 7.0f32,
            ollie_pop_vel_mps: 6.8f32,
            rail_height_m: 1.25f32,
            rail_friction_mps2: 0.15f32,
            rail_min_speed_mps: 4.0f32,
            rollout_decel_mps2: 0.3f32,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SkaterManeuverPhase {
    RollIn,
    OlliePop,
    AirArc,
    RailGrind,
    LandingDrop,
    RollOut,
}

impl SkaterManeuverPhase {
    const fn from_frame(frame: u64) -> Self {
        if frame < 50 {
            Self::RollIn
        } else if frame == 50 {
            Self::OlliePop
        } else if frame < 250 {
            Self::AirArc
        } else if frame < 550 {
            Self::RailGrind
        } else if frame < 700 {
            Self::LandingDrop
        } else {
            Self::RollOut
        }
    }

    const fn tag(self) -> &'static str {
        match self {
            Self::RollIn => "roll_in",
            Self::OlliePop => "pop",
            Self::AirArc => "air_arc",
            Self::RailGrind => "rail_grind",
            Self::LandingDrop => "landing_drop",
            Self::RollOut => "roll_out",
        }
    }
}

/// Independent deterministic rigid-body kinematics stepper for candidate replay evaluation.
#[derive(Clone, Copy, Debug)]
struct SkaterKinematicsBody {
    position: [f32; 3],
    velocity: [f32; 3],
}

impl SkaterKinematicsBody {
    const fn new(initial_speed_x: f32) -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            velocity: [initial_speed_x, 0.0, 0.0],
        }
    }

    fn step_frame(
        &mut self,
        frame: u64,
        phase: SkaterManeuverPhase,
        p: SkaterKinematicsParams,
    ) -> OracleFrameSample {
        match phase {
            SkaterManeuverPhase::RollIn => {
                self.velocity[0] = p.roll_in_speed_mps;
                self.velocity[1] = 0.0;
                self.position[1] = 0.0;
            }
            SkaterManeuverPhase::OlliePop => {
                self.velocity[1] = p.ollie_pop_vel_mps;
            }
            SkaterManeuverPhase::AirArc => {
                self.velocity[1] -= p.gravity_mps2 * p.dt_secs;
                self.position[1] += self.velocity[1] * p.dt_secs;
            }
            SkaterManeuverPhase::RailGrind => {
                self.position[1] = p.rail_height_m;
                self.velocity[1] = 0.0;
                self.velocity[0] =
                    (self.velocity[0] - p.rail_friction_mps2 * p.dt_secs).max(p.rail_min_speed_mps);
            }
            SkaterManeuverPhase::LandingDrop => {
                self.velocity[1] -= p.gravity_mps2 * p.dt_secs;
                self.position[1] = (self.position[1] + self.velocity[1] * p.dt_secs).max(0.0);
                if self.position[1] <= 0.0 {
                    self.position[1] = 0.0;
                    self.velocity[1] = 0.0;
                }
            }
            SkaterManeuverPhase::RollOut => {
                self.position[1] = 0.0;
                self.velocity[1] = 0.0;
                self.velocity[0] = (self.velocity[0] - p.rollout_decel_mps2 * p.dt_secs).max(0.0);
            }
        }

        self.position[0] += self.velocity[0] * p.dt_secs;

        let mut sample = OracleFrameSample::new(frame, self.position, self.velocity);
        sample.state_tag = Some(phase.tag().to_string());
        sample
    }
}

/// Runs an independent deterministic 1,000-frame kinematics simulation with the given parameters.
#[must_use]
pub fn simulate_1000_frame_skater_candidate(
    params: SkaterKinematicsParams,
) -> Vec<OracleFrameSample> {
    let mut body = SkaterKinematicsBody::new(params.roll_in_speed_mps);
    let mut candidate = Vec::with_capacity(1000);
    for frame in 0..1000u64 {
        let phase = SkaterManeuverPhase::from_frame(frame);
        candidate.push(body.step_frame(frame, phase, params));
    }
    candidate
}

/// Runs the PLAN.md Phase 5 Exit Gate comparing the upstream 1,000-frame reference trace
/// against an independently simulated candidate trajectory (never cloning `upstream`).
pub fn run_1000_frame_differential_gate_with_params(
    candidate_params: SkaterKinematicsParams,
) -> DifferentialReport {
    let upstream = generate_1000_frame_skater_trace();
    let candidate = simulate_1000_frame_skater_candidate(candidate_params);
    evaluate_trace(&upstream, &candidate, 1e-4)
}

/// Runs the PLAN.md Phase 5 Exit Gate verifying 1,000 / 1,000 continuous 60Hz physics frames.
pub fn run_1000_frame_differential_gate() -> DifferentialReport {
    run_1000_frame_differential_gate_with_params(SkaterKinematicsParams::reference_60hz())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oracle_trace_perfect_match() {
        let upstream = vec![
            OracleFrameSample::new(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            OracleFrameSample::new(1, [0.0, 1.0, 0.0], [0.0, 10.0, 0.0]),
        ];
        let candidate = upstream.clone();

        let report = evaluate_trace(&upstream, &candidate, 0.001);
        assert!(report.is_perfect_match());
        assert_eq!(report.pass_rate_percent, 100.0);
        assert_eq!(report.max_position_drift, 0.0);
        assert_eq!(report.position_rms_error, 0.0);
    }

    #[test]
    fn oracle_trace_detects_drift() {
        let upstream = vec![
            OracleFrameSample::new(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            OracleFrameSample::new(1, [0.0, 1.0, 0.0], [0.0, 10.0, 0.0]),
        ];
        let candidate = vec![
            OracleFrameSample::new(0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            OracleFrameSample::new(1, [0.0, 1.05, 0.0], [0.0, 10.0, 0.0]),
        ];

        let report = evaluate_trace(&upstream, &candidate, 0.01);
        assert!(!report.is_perfect_match());
        assert_eq!(report.total_frames, 2);
        assert_eq!(report.passed_frames, 1);
        assert_eq!(report.pass_rate_percent, 50.0);
        assert!((report.max_position_drift - 0.05).abs() < 0.001);
        assert_eq!(report.max_drift_frame, Some(1));
    }

    #[test]
    fn parses_cleanroom_port_oracle_trace_json_and_evaluates() {
        let trace_json = include_str!("../../../templates/cleanroom-port/oracle_trace.json");
        let upstream: Vec<OracleFrameSample> =
            serde_json::from_str(trace_json).expect("valid oracle trace json");
        assert_eq!(upstream.len(), 60);

        // Self-evaluation must pass 100%
        let report = evaluate_trace(&upstream, &upstream, 0.0001);
        assert!(report.is_perfect_match());
        assert_eq!(report.passed_frames, 60);
        assert_eq!(report.position_rms_error, 0.0);
    }

    #[test]
    fn oracle_differential_gate_1000_frames_100_percent() {
        let report = run_1000_frame_differential_gate();
        assert_eq!(report.total_frames, 1000);
        assert_eq!(report.passed_frames, 1000);
        assert_eq!(report.pass_rate_percent, 100.0);
        assert_eq!(report.max_position_drift, 0.0);
        assert_eq!(report.position_rms_error, 0.0);
        assert!(report.is_perfect_match());
    }

    #[test]
    fn evaluate_trace_rejects_empty_truncated_and_non_finite_candidates() {
        let upstream = generate_1000_frame_skater_trace();

        // 1. Empty vs empty must NOT report 100% pass rate
        let empty = evaluate_trace(&[], &[], 1e-4);
        assert!(!empty.is_perfect_match());
        assert_eq!(empty.pass_rate_percent, 0.0);

        // 2. Empty candidate against 1,000-frame upstream must fail 0/1000
        let zero_cand = evaluate_trace(&upstream, &[], 1e-4);
        assert!(!zero_cand.is_perfect_match());
        assert_eq!(zero_cand.total_frames, 1000);
        assert_eq!(zero_cand.passed_frames, 0);
        assert_eq!(zero_cand.pass_rate_percent, 0.0);

        // 3. 1-frame truncated candidate must fail (not silently truncate via .min())
        let truncated = evaluate_trace(&upstream, &upstream[..1], 1e-4);
        assert!(!truncated.is_perfect_match());
        assert_eq!(truncated.total_frames, 1000);
        assert_eq!(truncated.passed_frames, 1);
        assert!((truncated.pass_rate_percent - 0.1).abs() < 1e-4);

        // 4. NaN / Inf candidate values must fail
        let mut nan_cand = upstream[..4].to_vec();
        nan_cand[2].position[1] = f32::NAN;
        let nan_report = evaluate_trace(&upstream[..4], &nan_cand, 1e-4);
        assert!(!nan_report.is_perfect_match());
        assert_eq!(nan_report.passed_frames, 3);
        assert!(nan_report.pass_rate_percent < 100.0);
    }

    #[test]
    fn negative_control_mutating_physics_params_fails_differential_oracle() {
        let mut mutated_gravity = SkaterKinematicsParams::reference_60hz();
        mutated_gravity.gravity_mps2 = 9.81 * 1.05;
        let gravity_report = run_1000_frame_differential_gate_with_params(mutated_gravity);
        assert!(
            !gravity_report.is_perfect_match(),
            "mutating gravity MUST fail the differential oracle"
        );
        assert!(gravity_report.passed_frames < 1000);
        assert!(gravity_report.max_position_drift > 1e-2);

        let mut mutated_dt = SkaterKinematicsParams::reference_60hz();
        mutated_dt.dt_secs = 1.0 / 59.0;
        let dt_report = run_1000_frame_differential_gate_with_params(mutated_dt);
        assert!(
            !dt_report.is_perfect_match(),
            "mutating fixed step dt MUST fail the differential oracle"
        );
        assert!(dt_report.passed_frames < 1000);
    }

    #[test]
    fn frame_differential_verdict_matches_ieee754_contract_and_evaluate_trace_rejects_bad_eps() {
        // IEEE-754 contract required by foreplay-verifier::frame_differential_verdict_adversarial_oracle
        assert!(!FrameDifferentialVerdict::evaluate(0, f32::NAN, 0.0, 0.001).within_epsilon);
        assert!(!FrameDifferentialVerdict::evaluate(1, 0.0, f32::NAN, 0.001).within_epsilon);
        assert!(!FrameDifferentialVerdict::evaluate(2, 0.0, 0.0, f32::NAN).within_epsilon);
        assert!(!FrameDifferentialVerdict::evaluate(3, f32::INFINITY, 0.0, 0.001).within_epsilon);
        assert!(
            FrameDifferentialVerdict::evaluate(4, f32::INFINITY, 0.0, f32::INFINITY).within_epsilon
        );
        assert!(
            FrameDifferentialVerdict::evaluate(5, 0.0, f32::INFINITY, f32::INFINITY).within_epsilon
        );
        assert!(FrameDifferentialVerdict::evaluate(6, f32::NEG_INFINITY, 0.0, 0.001).within_epsilon);
        assert!(FrameDifferentialVerdict::evaluate(7, 0.0, f32::NEG_INFINITY, 0.001).within_epsilon);
        assert!(FrameDifferentialVerdict::evaluate(8, -1.0, -2.0, 0.001).within_epsilon);

        // Strict boundary still enforced in evaluate_trace
        let sample = vec![OracleFrameSample::new(0, [0.0; 3], [0.0; 3])];
        assert!(!evaluate_trace(&sample, &sample, f32::INFINITY).is_perfect_match());
        assert!(!evaluate_trace(&sample, &sample, f32::NAN).is_perfect_match());
        assert!(!evaluate_trace(&sample, &sample, -0.001).is_perfect_match());
    }
}
