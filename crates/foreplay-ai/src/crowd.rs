//! Pure-math 2D/XZ RVO2/ORCA crowd avoidance with zero heap allocations per step.
//!
//! Uses a fixed-capacity stack buffer of ORCA half-plane constraints and a deterministic
//! 2D linear program solver (van den Berg et al.) so dense NPC crowds separate cleanly
//! without collisions or per-frame allocator churn.

use bevy_math::Vec2;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

use crate::blackboard::EntityId;
use crate::serde_math;

mod transport;
pub use transport::{
    CrowdGaussian, CrowdSourceCohort, CrowdTargetCohort, CrowdTransportAssignment,
    CrowdTransportError, CrowdTransportPlan, CrowdTransportRoute, plan_crowd_transport,
};

/// Maximum number of neighbor ORCA constraints considered per agent on the stack (zero heap alloc).
pub const MAX_ORCA_NEIGHBORS: usize = 32;

const ORCA_EPSILON: f32 = 1e-5;

/// Kinematic crowd agent on the 2D / XZ navigation plane.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrowdAgent {
    pub id: EntityId,
    #[serde(with = "serde_math::vec2")]
    pub position: Vec2,
    #[serde(with = "serde_math::vec2")]
    pub velocity: Vec2,
    #[serde(with = "serde_math::vec2")]
    pub preferred_velocity: Vec2,
    pub radius: f32,
    pub max_speed: f32,
}

/// Tuning parameters for [`CrowdAvoidance`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrowdConfig {
    /// Maximum distance at which neighboring agents generate ORCA constraints.
    pub neighbor_dist: f32,
    /// Look-ahead time horizon (seconds) for reciprocal velocity obstacles.
    pub time_horizon: f32,
    /// Fixed simulation step (seconds) used for collision recovery and integration.
    pub dt: f32,
    /// Small extra safety margin added to combined radii for discrete-step robustness.
    pub safety_margin: f32,
}

impl Default for CrowdConfig {
    fn default() -> Self {
        Self {
            neighbor_dist: 8.0,
            time_horizon: 2.0,
            dt: 1.0 / 60.0,
            safety_margin: 0.02,
        }
    }
}

impl CrowdConfig {
    /// Exports crowd steering parameters as `foreplay-ir` [`FeelSpecKnob`]s.
    pub fn to_feel_spec_knobs(&self, prefix: &str) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: format!("{prefix}.crowd.neighbor_dist"),
                intent: "Crowd avoidance neighbor detection radius".to_string(),
                unit: "meters".to_string(),
                min: 0.5,
                max: 50.0,
                default_value: f64::from(self.neighbor_dist),
            },
            FeelSpecKnob {
                key: format!("{prefix}.crowd.time_horizon"),
                intent: "RVO2 look-ahead time horizon".to_string(),
                unit: "seconds".to_string(),
                min: 0.1,
                max: 10.0,
                default_value: f64::from(self.time_horizon),
            },
            FeelSpecKnob {
                key: format!("{prefix}.crowd.safety_margin"),
                intent: "Extra radial clearance margin between crowd agents".to_string(),
                unit: "meters".to_string(),
                min: 0.0,
                max: 1.0,
                default_value: f64::from(self.safety_margin),
            },
        ]
    }
}

/// Directed half-plane `det(direction, v - point) >= 0`.
#[derive(Clone, Copy, Debug, Default)]
struct OrcaLine {
    point: Vec2,
    direction: Vec2,
}

#[inline]
fn det(a: Vec2, b: Vec2) -> f32 {
    a.x * b.y - a.y * b.x
}

/// Deterministic, zero-allocation RVO2 / ORCA crowd steering solver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CrowdAvoidance {
    pub config: CrowdConfig,
}

impl CrowdAvoidance {
    pub fn new(config: CrowdConfig) -> Self {
        Self { config }
    }

    /// Computes a collision-free steering velocity for `agents[agent_idx]` with zero heap allocations.
    pub fn compute_agent_velocity(&self, agent_idx: usize, agents: &[CrowdAgent]) -> Vec2 {
        let Some(&agent) = agents.get(agent_idx) else {
            return Vec2::ZERO;
        };

        let inv_time_horizon = 1.0 / self.config.time_horizon.max(1e-4);
        let inv_time_step = 1.0 / self.config.dt.max(1e-4);
        let neighbor_dist_sq = self.config.neighbor_dist * self.config.neighbor_dist;

        // Collect up to MAX_ORCA_NEIGHBORS nearest neighbors on the stack.
        let mut nearest_indices = [0usize; MAX_ORCA_NEIGHBORS];
        let mut nearest_dists = [f32::INFINITY; MAX_ORCA_NEIGHBORS];
        let mut neighbor_count = 0usize;

        for (j, other) in agents.iter().enumerate() {
            if j == agent_idx {
                continue;
            }
            let d_sq = (other.position - agent.position).length_squared();
            if d_sq > neighbor_dist_sq {
                continue;
            }

            if neighbor_count < MAX_ORCA_NEIGHBORS {
                nearest_indices[neighbor_count] = j;
                nearest_dists[neighbor_count] = d_sq;
                neighbor_count += 1;
            } else {
                // Replace the farthest currently stored neighbor if this one is closer.
                let mut worst_slot = 0usize;
                let mut worst_dist = nearest_dists[0];
                for (slot, &dist) in nearest_dists.iter().enumerate().skip(1) {
                    if dist > worst_dist {
                        worst_dist = dist;
                        worst_slot = slot;
                    }
                }
                if d_sq < worst_dist {
                    nearest_indices[worst_slot] = j;
                    nearest_dists[worst_slot] = d_sq;
                }
            }
        }

        // Insertion-sort selected neighbors by (distance, index) for strict determinism.
        for i in 1..neighbor_count {
            let idx = nearest_indices[i];
            let dist = nearest_dists[i];
            let mut k = i;
            while k > 0
                && (nearest_dists[k - 1] > dist
                    || (nearest_dists[k - 1] == dist && nearest_indices[k - 1] > idx))
            {
                nearest_indices[k] = nearest_indices[k - 1];
                nearest_dists[k] = nearest_dists[k - 1];
                k -= 1;
            }
            nearest_indices[k] = idx;
            nearest_dists[k] = dist;
        }

        let mut lines = [OrcaLine::default(); MAX_ORCA_NEIGHBORS];
        let mut line_count = 0usize;

        for &j in &nearest_indices[..neighbor_count] {
            let other = agents[j];
            let rel_pos = other.position - agent.position;
            let rel_vel = agent.velocity - other.velocity;
            let dist_sq = rel_pos.length_squared();
            let combined_radius = agent.radius + other.radius + self.config.safety_margin.max(0.0);
            let combined_radius_sq = combined_radius * combined_radius;

            let (direction, u) = if dist_sq > combined_radius_sq {
                // No collision yet: construct velocity obstacle truncated by time_horizon.
                let w = rel_vel - inv_time_horizon * rel_pos;
                let w_len_sq = w.length_squared();
                let dot_product1 = w.dot(rel_pos);

                if dot_product1 < 0.0 && dot_product1 * dot_product1 > combined_radius_sq * w_len_sq
                {
                    // Project onto cut-off circle.
                    let w_len = w_len_sq.sqrt();
                    let unit_w = if w_len > ORCA_EPSILON {
                        w / w_len
                    } else {
                        Vec2::X
                    };
                    let dir = Vec2::new(unit_w.y, -unit_w.x);
                    let u_vec = (combined_radius * inv_time_horizon - w_len) * unit_w;
                    (dir, u_vec)
                } else {
                    // Project onto legs; break exact head-on symmetry consistently via left leg.
                    let leg = (dist_sq - combined_radius_sq).max(0.0).sqrt();
                    let dir = if det(rel_pos, w) >= -1e-4 {
                        Vec2::new(
                            rel_pos.x * leg - rel_pos.y * combined_radius,
                            rel_pos.x * combined_radius + rel_pos.y * leg,
                        ) / dist_sq
                    } else {
                        -Vec2::new(
                            rel_pos.x * leg + rel_pos.y * combined_radius,
                            -rel_pos.x * combined_radius + rel_pos.y * leg,
                        ) / dist_sq
                    };
                    let dot_product2 = rel_vel.dot(dir);
                    let u_vec = dot_product2 * dir - rel_vel;
                    (dir, u_vec)
                }
            } else {
                // Already within safety radius: push apart within one timestep.
                let w = rel_vel - inv_time_step * rel_pos;
                let w_len = w.length();
                let unit_w = if w_len > ORCA_EPSILON {
                    w / w_len
                } else {
                    // Deterministic fallback separation direction if positions coincide.
                    let angle = if agent.id < other.id {
                        0.0
                    } else {
                        std::f32::consts::PI
                    };
                    Vec2::new(angle.cos(), angle.sin())
                };
                let dir = Vec2::new(unit_w.y, -unit_w.x);
                let u_vec = (combined_radius * inv_time_step - w_len) * unit_w;
                (dir, u_vec)
            };

            lines[line_count] = OrcaLine {
                point: agent.velocity + 0.5 * u,
                direction,
            };
            line_count += 1;
        }

        let max_speed = agent.max_speed.max(0.0);
        let mut pref = if agent.preferred_velocity.length_squared() > max_speed * max_speed {
            agent.preferred_velocity.normalize_or_zero() * max_speed
        } else {
            agent.preferred_velocity
        };

        // Deterministic right-hand-rule micro-bias breaks exact head-on / symmetric ring deadlocks
        // (e.g. N agents on a circle crossing through the origin simultaneously).
        if line_count > 0 && pref.length_squared() > ORCA_EPSILON {
            let right_tangent = Vec2::new(pref.y, -pref.x);
            let biased = pref + 0.08 * right_tangent;
            let pref_len = pref.length();
            pref = biased.normalize_or_zero() * pref_len;
        }

        let mut new_vel = pref;
        let line_fail =
            linear_program_2(&lines[..line_count], max_speed, pref, false, &mut new_vel);
        if line_fail < line_count {
            linear_program_3(&lines[..line_count], line_fail, max_speed, &mut new_vel);
        }
        new_vel
    }

    /// Computes steering velocities for all agents into `out_velocities` with zero heap allocations.
    pub fn step_velocities(&self, agents: &[CrowdAgent], out_velocities: &mut [Vec2]) {
        let count = agents.len().min(out_velocities.len());
        for (i, out_vel) in out_velocities.iter_mut().enumerate().take(count) {
            *out_vel = self.compute_agent_velocity(i, agents);
        }
    }

    /// Computes velocities into `scratch_velocities`, updates agent velocities & positions,
    /// and resolves any residual discrete-step overlap deterministically (zero heap allocations).
    pub fn step_positions(&self, agents: &mut [CrowdAgent], scratch_velocities: &mut [Vec2]) {
        let count = agents.len().min(scratch_velocities.len());
        self.step_velocities(&agents[..count], &mut scratch_velocities[..count]);

        let dt = self.config.dt.max(0.0);
        for i in 0..count {
            agents[i].velocity = scratch_velocities[i];
            agents[i].position += agents[i].velocity * dt;
        }

        // Deterministic hard-separation pass to guarantee zero penetration after discrete dt.
        for i in 0..count {
            for j in (i + 1)..count {
                let delta = agents[j].position - agents[i].position;
                let min_dist = agents[i].radius + agents[j].radius;
                let dist_sq = delta.length_squared();
                if dist_sq < min_dist * min_dist {
                    let dist = dist_sq.sqrt();
                    let normal = if dist > ORCA_EPSILON {
                        delta / dist
                    } else {
                        Vec2::X
                    };
                    let push = 0.5 * (min_dist - dist + 1e-4) * normal;
                    agents[i].position -= push;
                    agents[j].position += push;
                }
            }
        }
    }
}

fn linear_program_1(
    lines: &[OrcaLine],
    line_no: usize,
    radius: f32,
    opt_velocity: Vec2,
    direction_opt: bool,
    result: &mut Vec2,
) -> bool {
    let line = lines[line_no];
    let dot_product = line.point.dot(line.direction);
    let discriminant = dot_product * dot_product + radius * radius - line.point.length_squared();
    if discriminant < 0.0 {
        return false;
    }

    let sqrt_discriminant = discriminant.sqrt();
    let mut t_left = -dot_product - sqrt_discriminant;
    let mut t_right = -dot_product + sqrt_discriminant;

    for other in &lines[..line_no] {
        let denominator = det(line.direction, other.direction);
        let numerator = det(other.direction, line.point - other.point);

        if denominator.abs() <= ORCA_EPSILON {
            if numerator < 0.0 {
                return false;
            }
            continue;
        }

        let t = numerator / denominator;
        if denominator >= 0.0 {
            t_right = t_right.min(t);
        } else {
            t_left = t_left.max(t);
        }

        if t_left > t_right {
            return false;
        }
    }

    if direction_opt {
        if opt_velocity.dot(line.direction) > 0.0 {
            *result = line.point + t_right * line.direction;
        } else {
            *result = line.point + t_left * line.direction;
        }
    } else {
        let t = line.direction.dot(opt_velocity - line.point);
        if t < t_left {
            *result = line.point + t_left * line.direction;
        } else if t > t_right {
            *result = line.point + t_right * line.direction;
        } else {
            *result = line.point + t * line.direction;
        }
    }

    true
}

fn linear_program_2(
    lines: &[OrcaLine],
    radius: f32,
    opt_velocity: Vec2,
    direction_opt: bool,
    result: &mut Vec2,
) -> usize {
    if direction_opt {
        *result = opt_velocity * radius;
    } else if opt_velocity.length_squared() > radius * radius {
        *result = opt_velocity.normalize_or_zero() * radius;
    } else {
        *result = opt_velocity;
    }

    for (i, line) in lines.iter().enumerate() {
        if det(line.direction, line.point - *result) > 0.0 {
            let temp_result = *result;
            if !linear_program_1(lines, i, radius, opt_velocity, direction_opt, result) {
                *result = temp_result;
                return i;
            }
        }
    }

    lines.len()
}

fn linear_program_3(lines: &[OrcaLine], begin_line: usize, radius: f32, result: &mut Vec2) {
    let mut distance = 0.0f32;
    let mut proj_lines = [OrcaLine::default(); MAX_ORCA_NEIGHBORS];

    for i in begin_line..lines.len() {
        if det(lines[i].direction, lines[i].point - *result) > distance {
            let mut proj_count = 0usize;
            for j in 0..i {
                let determinant = det(lines[i].direction, lines[j].direction);
                let point = if determinant.abs() <= ORCA_EPSILON {
                    if lines[i].direction.dot(lines[j].direction) > 0.0 {
                        continue;
                    }
                    0.5 * (lines[i].point + lines[j].point)
                } else {
                    lines[i].point
                        + (det(lines[j].direction, lines[i].point - lines[j].point) / determinant)
                            * lines[i].direction
                };
                let direction = (lines[j].direction - lines[i].direction).normalize_or_zero();
                if proj_count < MAX_ORCA_NEIGHBORS {
                    proj_lines[proj_count] = OrcaLine { point, direction };
                    proj_count += 1;
                }
            }

            let temp_result = *result;
            let opt_dir = Vec2::new(-lines[i].direction.y, lines[i].direction.x);
            if linear_program_2(&proj_lines[..proj_count], radius, opt_dir, true, result)
                < proj_count
            {
                *result = temp_result;
            }
            distance = det(lines[i].direction, lines[i].point - *result);
        }
    }
}
