//! Sidewalk / lane spline flow, bi-directional pedestrian passing bias, and
//! crowd density speed throttling layered cleanly atop [`crate::crowd::CrowdAvoidance`].
//!
//! Clean-room upgrade of `Procedural NPC Crowds V3` (`Pedestrian_System`):
//! eliminates UE spline input-key vs. arc-length mixing, `2 * pos` sphere-trace bugs,
//! and `FMath::RandBool()` head-on oscillation with continuous arc-length projection,
//! deterministic right-hand passing bias, and fundamental-diagram density throttling.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::f32::consts::PI;

use bevy_math::Vec2;
use serde::{Deserialize, Serialize};

use crate::crowd::{CrowdAgent, CrowdAvoidance};
use crate::serde_math;

/// Travel direction along a [`SidewalkLane`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum LaneTravelDirection {
    #[default]
    Forward,
    Reverse,
}

impl LaneTravelDirection {
    #[inline]
    pub fn sign(self) -> f32 {
        match self {
            Self::Forward => 1.0,
            Self::Reverse => -1.0,
        }
    }

    #[inline]
    pub fn flipped(self) -> Self {
        match self {
            Self::Forward => Self::Reverse,
            Self::Reverse => Self::Forward,
        }
    }
}

/// Closest-point projection of a 2D/XZ agent position onto a [`SidewalkLane`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LaneProjection {
    pub distance_along: f32,
    /// Signed offset along `right_normal` (`+` is right of forward tangent).
    pub signed_lateral: f32,
    #[serde(with = "serde_math::vec2")]
    pub closest_point: Vec2,
    #[serde(with = "serde_math::vec2")]
    pub tangent: Vec2,
    #[serde(with = "serde_math::vec2")]
    pub right_normal: Vec2,
}

/// Arc-length parameterized sidewalk / pedestrian lane spline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SidewalkLane {
    pub id: u32,
    #[serde(with = "serde_math::vec2_vec")]
    points: Vec<Vec2>,
    /// Cumulative arc-lengths at each point (`len = points.len() + (closed_loop ? 1 : 0)`).
    arc_lengths: Vec<f32>,
    pub closed_loop: bool,
    pub half_width: f32,
    pub desired_speed: f32,
    pub bidirectional: bool,
    /// Preferred right-hand offset from centerline when `bidirectional == true`.
    pub lane_bias_offset: f32,
}

impl SidewalkLane {
    /// Builds a new arc-length-parameterized [`SidewalkLane`].
    pub fn new(
        id: u32,
        points: Vec<Vec2>,
        closed_loop: bool,
        half_width: f32,
        desired_speed: f32,
    ) -> Self {
        let mut lane = Self {
            id,
            points,
            arc_lengths: Vec::new(),
            closed_loop,
            half_width: half_width.max(0.2),
            desired_speed: desired_speed.max(0.1),
            bidirectional: true,
            lane_bias_offset: (half_width * 0.45).max(0.0),
        };
        lane.rebuild_arc_lengths();
        lane
    }

    pub fn with_bidirectional(mut self, bidirectional: bool, lane_bias_offset: f32) -> Self {
        self.bidirectional = bidirectional;
        self.lane_bias_offset = lane_bias_offset.max(0.0);
        self
    }

    pub fn points(&self) -> &[Vec2] {
        &self.points
    }

    pub fn set_points(&mut self, points: Vec<Vec2>, closed_loop: bool) {
        self.points = points;
        self.closed_loop = closed_loop;
        self.rebuild_arc_lengths();
    }

    pub fn rebuild_arc_lengths(&mut self) {
        self.arc_lengths.clear();
        if self.points.is_empty() {
            return;
        }
        self.arc_lengths.push(0.0);
        let mut total = 0.0f32;
        for pair in self.points.windows(2) {
            total += (pair[1] - pair[0]).length();
            self.arc_lengths.push(total);
        }
        if self.closed_loop && self.points.len() >= 2 {
            total += (self.points[0] - *self.points.last().expect("non-empty")).length();
            self.arc_lengths.push(total);
        }
    }

    pub fn total_length(&self) -> f32 {
        self.arc_lengths.last().copied().unwrap_or(0.0)
    }

    fn segment_count(&self) -> usize {
        if self.points.len() < 2 {
            0
        } else if self.closed_loop {
            self.points.len()
        } else {
            self.points.len() - 1
        }
    }

    fn segment_endpoints(&self, seg_idx: usize) -> (Vec2, Vec2) {
        let a = self.points[seg_idx];
        let b = self.points[(seg_idx + 1) % self.points.len()];
        (a, b)
    }

    /// Projects `pos` onto the nearest point on the lane spline in world-space arc length.
    pub fn project_point(&self, pos: Vec2) -> LaneProjection {
        let segs = self.segment_count();
        if segs == 0 {
            let p = self.points.first().copied().unwrap_or(Vec2::ZERO);
            let tan = Vec2::X;
            let right = Vec2::new(tan.y, -tan.x);
            return LaneProjection {
                distance_along: 0.0,
                signed_lateral: (pos - p).dot(right),
                closest_point: p,
                tangent: tan,
                right_normal: right,
            };
        }

        let mut best_dist_sq = f32::INFINITY;
        let mut best = LaneProjection {
            distance_along: 0.0,
            signed_lateral: 0.0,
            closest_point: self.points[0],
            tangent: Vec2::X,
            right_normal: Vec2::NEG_Y,
        };

        for i in 0..segs {
            let (a, b) = self.segment_endpoints(i);
            let seg = b - a;
            let len_sq = seg.length_squared();
            let (t, tan) = if len_sq <= 1e-8 {
                (0.0, Vec2::X)
            } else {
                let t = ((pos - a).dot(seg) / len_sq).clamp(0.0, 1.0);
                (t, seg / len_sq.sqrt())
            };
            let closest = a + seg * t;
            let dist_sq = (pos - closest).length_squared();
            if dist_sq < best_dist_sq {
                best_dist_sq = dist_sq;
                let right = Vec2::new(tan.y, -tan.x);
                let seg_len = len_sq.sqrt();
                let start_s = self.arc_lengths.get(i).copied().unwrap_or(0.0);
                best = LaneProjection {
                    distance_along: start_s + t * seg_len,
                    signed_lateral: (pos - closest).dot(right),
                    closest_point: closest,
                    tangent: tan,
                    right_normal: right,
                };
            }
        }

        best
    }

    /// Samples `(world_position, unit_forward_tangent)` at arc-length `distance`.
    pub fn sample_at_distance(&self, distance: f32) -> (Vec2, Vec2) {
        let segs = self.segment_count();
        if segs == 0 {
            return (self.points.first().copied().unwrap_or(Vec2::ZERO), Vec2::X);
        }
        let total = self.total_length();
        if total <= 1e-6 {
            return (self.points[0], Vec2::X);
        }

        let d = if self.closed_loop {
            distance.rem_euclid(total)
        } else {
            distance.clamp(0.0, total)
        };

        // Locate segment `i` such that arc_lengths[i] <= d <= arc_lengths[i + 1].
        let mut seg_idx = self
            .arc_lengths
            .partition_point(|&s| s <= d)
            .saturating_sub(1);
        if seg_idx >= segs {
            seg_idx = segs - 1;
        }
        let (a, b) = self.segment_endpoints(seg_idx);
        let s0 = self.arc_lengths[seg_idx];
        let s1 = self.arc_lengths[seg_idx + 1];
        let seg_len = (s1 - s0).max(1e-6);
        let t = ((d - s0) / seg_len).clamp(0.0, 1.0);
        let tangent = (b - a).normalize_or_zero();
        let tangent = if tangent.length_squared() > 0.0 {
            tangent
        } else {
            Vec2::X
        };
        (a.lerp(b, t), tangent)
    }
}

/// Steering parameters for lane flow attraction, passing bias, and density throttling.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlowLaneConfig {
    /// Forward arc-length lookahead distance (meters) along the lane spline.
    pub lookahead_distance: f32,
    /// Lateral restoring gain pulling pedestrians back inside `half_width`.
    pub lane_containment_gain: f32,
    /// Lookahead distance (meters) for proactive oncoming / overtaking passing bias.
    pub passing_lookahead_distance: f32,
    /// Deterministic right-hand lateral passing bias strength.
    pub passing_bias_strength: f32,
    /// Radius (meters) within which local crowd density is measured.
    pub density_radius: f32,
    /// Local density (agents / m^2) below which agents walk at full speed (`1.0x`).
    pub free_flow_density: f32,
    /// Local density (agents / m^2) at which speed throttles down to `min_speed_factor`.
    pub jam_density: f32,
    /// Floor multiplier in `(0.0, 1.0]` preventing dead-stop jams at high density.
    pub min_speed_factor: f32,
    /// Endpoint arrival distance (meters) for reversing on non-looping sidewalks.
    pub end_turnaround_margin: f32,
}

impl Default for FlowLaneConfig {
    fn default() -> Self {
        Self {
            lookahead_distance: 3.0,
            lane_containment_gain: 1.5,
            passing_lookahead_distance: 4.5,
            passing_bias_strength: 0.9,
            density_radius: 3.5,
            free_flow_density: 0.08,
            jam_density: 0.45,
            min_speed_factor: 0.2,
            end_turnaround_margin: 1.25,
        }
    }
}

/// Per-agent lane assignment and travel direction state.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LaneAgentState {
    pub lane_id: u32,
    pub direction: LaneTravelDirection,
    /// Individual walking speed scale (`1.0` = standard).
    pub base_speed_scale: f32,
    /// Automatically reverse direction when reaching ends of a non-looping lane.
    pub auto_reverse_at_ends: bool,
}

impl LaneAgentState {
    pub fn new(lane_id: u32, direction: LaneTravelDirection) -> Self {
        Self {
            lane_id,
            direction,
            base_speed_scale: 1.0,
            auto_reverse_at_ends: true,
        }
    }
}

/// Computes local areal density (agents/m^2) around `agents[agent_idx]` and returns a
/// smooth speed multiplier in `[min_speed_factor, 1.0]`.
pub fn compute_density_speed_factor(
    agent_idx: usize,
    agents: &[CrowdAgent],
    config: &FlowLaneConfig,
) -> f32 {
    let Some(&agent) = agents.get(agent_idx) else {
        return 1.0;
    };
    let r = config.density_radius.max(0.25);
    let r_sq = r * r;

    let mut weighted_neighbors = 0.0f32;
    let fwd = agent.velocity.normalize_or_zero();
    for (j, other) in agents.iter().enumerate() {
        if j == agent_idx {
            continue;
        }
        let rel = other.position - agent.position;
        let dist_sq = rel.length_squared();
        if dist_sq <= r_sq {
            // Neighbors ahead impact walking flow more strongly than neighbors trailing behind.
            let ahead_weight = if fwd.length_squared() > 0.0 && dist_sq > 1e-6 {
                if rel.dot(fwd) >= 0.0 { 1.2 } else { 0.7 }
            } else {
                1.0
            };
            weighted_neighbors += ahead_weight;
        }
    }

    let area = PI * r_sq;
    let density = weighted_neighbors / area;
    let free_d = config.free_flow_density.max(0.0);
    let jam_d = config.jam_density.max(free_d + 1e-4);
    let min_factor = config.min_speed_factor.clamp(0.05, 1.0);

    if density <= free_d {
        1.0
    } else if density >= jam_d {
        min_factor
    } else {
        let t = (density - free_d) / (jam_d - free_d);
        // Smoothstep easing for natural deceleration.
        let smooth = t * t * (3.0 - 2.0 * t);
        1.0 - smooth * (1.0 - min_factor)
    }
}

/// Computes the directional, passing-biased, density-throttled preferred velocity for `agents[agent_idx]`.
pub fn compute_lane_preferred_velocity(
    agent_idx: usize,
    lane: &SidewalkLane,
    state: &LaneAgentState,
    agents: &[CrowdAgent],
    config: &FlowLaneConfig,
) -> Vec2 {
    let Some(&agent) = agents.get(agent_idx) else {
        return Vec2::ZERO;
    };

    let proj = lane.project_point(agent.position);
    let dir_sign = state.direction.sign();
    let travel_tangent = proj.tangent * dir_sign;
    let travel_right = Vec2::new(travel_tangent.y, -travel_tangent.x);

    let target_s = proj.distance_along + dir_sign * config.lookahead_distance.max(0.5);
    let (ahead_pt, ahead_tan) = lane.sample_at_distance(target_s);
    let ahead_travel_tan = ahead_tan * dir_sign;
    let ahead_right = Vec2::new(ahead_travel_tan.y, -ahead_travel_tan.x);

    let lane_offset = if lane.bidirectional {
        lane.lane_bias_offset.clamp(0.0, lane.half_width * 0.85)
    } else {
        0.0
    };
    let target_pt = ahead_pt + ahead_right * lane_offset;

    let mut steer = (target_pt - agent.position).normalize_or_zero();
    if steer.length_squared() <= 1e-6 {
        steer = travel_tangent;
    }

    // Soft lateral corridor containment when an agent gets pushed outside `lane.half_width`.
    let abs_lat = proj.signed_lateral.abs();
    if abs_lat > lane.half_width {
        let excess = abs_lat - lane.half_width;
        let inward = -proj.right_normal * proj.signed_lateral.signum();
        steer += inward * (excess * config.lane_containment_gain.max(0.0)).min(2.0);
    }

    // Deterministic right-hand passing bias for oncoming or slower pedestrians ahead.
    let pass_range = config.passing_lookahead_distance.max(0.5);
    let mut pass_bias = 0.0f32;
    for (j, other) in agents.iter().enumerate() {
        if j == agent_idx {
            continue;
        }
        let rel = other.position - agent.position;
        let dist = rel.length();
        if dist <= 1e-4 || dist >= pass_range {
            continue;
        }
        let fwd_dot = (rel / dist).dot(travel_tangent);
        if fwd_dot <= 0.25 {
            continue;
        }
        let lat_gap = rel.dot(travel_right).abs();
        let min_clear = agent.radius + other.radius + 0.35;
        if lat_gap >= min_clear {
            continue;
        }
        let oncoming = other.velocity.dot(travel_tangent) < -0.1;
        let slower_ahead = other.velocity.dot(travel_tangent) < lane.desired_speed * 0.75;
        if oncoming || slower_ahead {
            let dist_urgency = 1.0 - dist / pass_range;
            let lat_urgency = (1.0 - lat_gap / min_clear).clamp(0.25, 1.0);
            let mult = if oncoming { 1.0 } else { 0.6 };
            pass_bias = pass_bias.max(dist_urgency * lat_urgency * mult);
        }
    }

    if pass_bias > 0.0 {
        steer += travel_right * (pass_bias * config.passing_bias_strength.max(0.0));
    }

    let speed_factor = compute_density_speed_factor(agent_idx, agents, config);
    let target_speed = (lane.desired_speed * state.base_speed_scale.max(0.1) * speed_factor)
        .min(agent.max_speed.max(0.0));

    steer.normalize_or_zero() * target_speed
}

/// Updates all agents' `preferred_velocity` from their assigned [`SidewalkLane`], optionally flips
/// travel direction at open-lane endpoints, and steps [`CrowdAvoidance`] RVO2/ORCA steering.
pub fn step_lane_crowd(
    lanes: &[SidewalkLane],
    states: &mut [LaneAgentState],
    agents: &mut [CrowdAgent],
    scratch_velocities: &mut [Vec2],
    avoid: &CrowdAvoidance,
    flow_config: &FlowLaneConfig,
) {
    let count = states.len().min(agents.len());
    for i in 0..count {
        let lane_id = states[i].lane_id;
        if let Some(lane) = lanes.iter().find(|l| l.id == lane_id) {
            if !lane.closed_loop && states[i].auto_reverse_at_ends {
                let total = lane.total_length();
                if total > flow_config.end_turnaround_margin * 2.0 {
                    let s = lane.project_point(agents[i].position).distance_along;
                    match states[i].direction {
                        LaneTravelDirection::Forward
                            if s >= total - flow_config.end_turnaround_margin =>
                        {
                            states[i].direction = LaneTravelDirection::Reverse;
                        }
                        LaneTravelDirection::Reverse if s <= flow_config.end_turnaround_margin => {
                            states[i].direction = LaneTravelDirection::Forward;
                        }
                        _ => {}
                    }
                }
            }
            agents[i].preferred_velocity =
                compute_lane_preferred_velocity(i, lane, &states[i], agents, flow_config);
        }
    }

    avoid.step_positions(&mut agents[..count], scratch_velocities);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blackboard::EntityId;
    use crate::crowd::CrowdConfig;

    #[test]
    fn spline_arc_length_projection_and_endpoint_sampling() {
        let lane = SidewalkLane::new(
            1,
            vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(10.0, 0.0),
                Vec2::new(10.0, 10.0),
            ],
            false,
            2.0,
            1.5,
        );
        assert!((lane.total_length() - 20.0).abs() < 1e-5);

        let proj = lane.project_point(Vec2::new(12.0, 4.0));
        assert!((proj.distance_along - 14.0).abs() < 1e-4);
        assert!((proj.closest_point - Vec2::new(10.0, 4.0)).length() < 1e-4);
        // Moving +Y, right_normal is +X, so x=12 is +2.0 lateral.
        assert!((proj.signed_lateral - 2.0).abs() < 1e-4);

        let (pt, tan) = lane.sample_at_distance(15.0);
        assert!((pt - Vec2::new(10.0, 5.0)).length() < 1e-4);
        assert!((tan - Vec2::Y).length() < 1e-4);
    }

    #[test]
    fn bidirectional_sidewalk_passing_bias_separates_opposing_streams_without_collisions() {
        let lane = SidewalkLane::new(
            1,
            vec![Vec2::new(-18.0, 0.0), Vec2::new(18.0, 0.0)],
            false,
            2.5,
            1.6,
        )
        .with_bidirectional(true, 0.85);

        let flow_cfg = FlowLaneConfig::default();
        let avoid = CrowdAvoidance::new(CrowdConfig {
            neighbor_dist: 6.0,
            time_horizon: 2.0,
            dt: 1.0 / 30.0,
            safety_margin: 0.05,
        });

        let mut agents = vec![
            CrowdAgent {
                id: EntityId(1),
                position: Vec2::new(-10.0, 0.0),
                velocity: Vec2::new(1.5, 0.0),
                preferred_velocity: Vec2::ZERO,
                radius: 0.4,
                max_speed: 2.2,
            },
            CrowdAgent {
                id: EntityId(2),
                position: Vec2::new(10.0, 0.0),
                velocity: Vec2::new(-1.5, 0.0),
                preferred_velocity: Vec2::ZERO,
                radius: 0.4,
                max_speed: 2.2,
            },
        ];
        let mut states = vec![
            LaneAgentState::new(1, LaneTravelDirection::Forward),
            LaneAgentState::new(1, LaneTravelDirection::Reverse),
        ];
        let mut scratch = vec![Vec2::ZERO; 2];

        for _ in 0..450 {
            step_lane_crowd(
                std::slice::from_ref(&lane),
                &mut states,
                &mut agents,
                &mut scratch,
                &avoid,
                &flow_cfg,
            );
            let sep = (agents[0].position - agents[1].position).length();
            assert!(
                sep >= agents[0].radius + agents[1].radius - 1e-3,
                "pedestrians collided during bidirectional pass: sep={sep}"
            );
        }

        // Verify both crossed completely past x=0 onto opposite sides of the sidewalk.
        assert!(agents[0].position.x > 6.0);
        assert!(agents[1].position.x < -6.0);
        // Forward agent kept to its right (-Y), Reverse agent kept to its right (+Y).
        assert!(agents[0].position.y < -0.2);
        assert!(agents[1].position.y > 0.2);
    }

    #[test]
    fn crowd_density_speed_scaling_throttles_dense_crowds() {
        let lane = SidewalkLane::new(
            1,
            vec![Vec2::new(-20.0, 0.0), Vec2::new(20.0, 0.0)],
            false,
            3.0,
            2.0,
        );
        let cfg = FlowLaneConfig::default();

        // Sparse: 1 agent alone walks at full speed.
        let sparse = vec![CrowdAgent {
            id: EntityId(1),
            position: Vec2::ZERO,
            velocity: Vec2::new(2.0, 0.0),
            preferred_velocity: Vec2::ZERO,
            radius: 0.4,
            max_speed: 3.0,
        }];
        let sparse_factor = compute_density_speed_factor(0, &sparse, &cfg);
        assert!((sparse_factor - 1.0).abs() < 1e-6);
        let sparse_pref = compute_lane_preferred_velocity(
            0,
            &lane,
            &LaneAgentState::new(1, LaneTravelDirection::Forward),
            &sparse,
            &cfg,
        );

        // Dense: pack 18 neighbors within density_radius (3.5m) -> throttles speed near min_speed_factor.
        let mut dense = sparse;
        for k in 1..=18 {
            let angle = (k as f32) * 0.35;
            let r = 0.7 + (k as f32) * 0.12;
            dense.push(CrowdAgent {
                id: EntityId(k as u64 + 10),
                position: Vec2::new(angle.cos() * r, angle.sin() * r),
                velocity: Vec2::new(0.4, 0.0),
                preferred_velocity: Vec2::ZERO,
                radius: 0.35,
                max_speed: 3.0,
            });
        }
        let dense_factor = compute_density_speed_factor(0, &dense, &cfg);
        assert!(dense_factor < 0.35);
        assert!(dense_factor >= cfg.min_speed_factor - 1e-6);

        let dense_pref = compute_lane_preferred_velocity(
            0,
            &lane,
            &LaneAgentState::new(1, LaneTravelDirection::Forward),
            &dense,
            &cfg,
        );
        assert!(dense_pref.length() < sparse_pref.length() * 0.5);
    }
}
