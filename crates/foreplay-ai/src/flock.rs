//! Deterministic 3D Reynolds boids / fish schooling with uniform spatial hashing,
//! additive predator evasion, spherical obstacle avoidance, and aquarium containment.
//!
//! Clean-room upgrade of `AdvancedFlockSystem` v1.3.8: fixes cross-thread `AActor` data
//! races, `O(N^2)` per-partition neighbor blindness, remainder-drop off-by-one bugs,
//! avoidance/flee overwrite bugs, and zero-distance `1 / 0` NaN blowups.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::collections::BTreeMap;

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

use crate::blackboard::EntityId;
use crate::serde_math;

/// Axis-aligned aquarium / airspace bounding volume with optional vertical ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AquariumBounds {
    #[serde(with = "serde_math::vec3")]
    pub center: Vec3,
    #[serde(with = "serde_math::vec3")]
    pub half_extents: Vec3,
    /// Optional maximum Y altitude (e.g. water surface height).
    pub max_height: Option<f32>,
}

/// Spherical obstacle repelling flock members inside `radius + obstacle_avoid_margin`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlockObstacle {
    #[serde(with = "serde_math::vec3")]
    pub center: Vec3,
    pub radius: f32,
}

/// Predator / danger actor repelling flock members inside `awareness_radius`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlockThreat {
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    pub awareness_radius: f32,
}

/// Single member of a [`FlockSimulation`] school.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlockMember {
    pub id: EntityId,
    #[serde(with = "serde_math::vec3")]
    pub position: Vec3,
    #[serde(with = "serde_math::vec3")]
    pub velocity: Vec3,
    #[serde(with = "serde_math::vec3")]
    pub wander_target: Vec3,
    pub time_since_wander: f32,
    pub is_leader: bool,
}

/// Tuning parameters for 3D boid schooling and reactive evasion.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlockConfig {
    pub neighbor_radius: f32,
    pub separation_radius: f32,
    pub separation_weight: f32,
    pub alignment_weight: f32,
    pub cohesion_weight: f32,
    pub follow_leader_weight: f32,
    pub wander_weight: f32,
    pub flee_weight: f32,
    pub obstacle_avoid_weight: f32,
    pub obstacle_avoid_margin: f32,
    pub bounds_containment_weight: f32,
    pub min_speed: f32,
    pub max_speed: f32,
    pub escape_speed_multiplier: f32,
    pub max_steering_force: f32,
    pub wander_radius: f32,
    pub wander_interval_secs: f32,
    pub wander_arrival_radius: f32,
    pub dt: f32,
}

impl Default for FlockConfig {
    fn default() -> Self {
        Self {
            neighbor_radius: 4.5,
            separation_radius: 1.4,
            separation_weight: 2.8,
            alignment_weight: 0.85,
            cohesion_weight: 0.9,
            follow_leader_weight: 1.1,
            wander_weight: 1.0,
            flee_weight: 6.5,
            obstacle_avoid_weight: 5.5,
            obstacle_avoid_margin: 1.5,
            bounds_containment_weight: 7.0,
            min_speed: 1.5,
            max_speed: 5.5,
            escape_speed_multiplier: 2.0,
            max_steering_force: 22.0,
            wander_radius: 12.0,
            wander_interval_secs: 2.5,
            wander_arrival_radius: 1.5,
            dt: 1.0 / 60.0,
        }
    }
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn rand_unit_f32(state: &mut u64) -> f32 {
    let bits = splitmix64_next(state) >> 40;
    (bits as f32) / ((1u32 << 24) as f32)
}

#[inline]
fn rand_range_f32(state: &mut u64, min: f32, max: f32) -> f32 {
    min + (max - min) * rand_unit_f32(state)
}

#[inline]
fn deterministic_fallback_dir(id: EntityId) -> Vec3 {
    let angle = ((id.0 % 360) as f32).to_radians();
    Vec3::new(angle.cos(), 0.25, angle.sin()).normalize()
}

/// Deterministic, rollback-safe 3D Reynolds flocking simulation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlockSimulation {
    pub config: FlockConfig,
    pub bounds: Option<AquariumBounds>,
    #[serde(with = "serde_math::option_vec3")]
    pub follow_target: Option<Vec3>,
    pub members: Vec<FlockMember>,
    pub rng_state: u64,
}

impl Default for FlockSimulation {
    fn default() -> Self {
        Self::new(FlockConfig::default(), None, 0xF10C_FEED_1234_5678)
    }
}

impl FlockSimulation {
    pub fn new(config: FlockConfig, bounds: Option<AquariumBounds>, seed: u64) -> Self {
        Self {
            config,
            bounds,
            follow_target: None,
            members: Vec::new(),
            rng_state: seed,
        }
    }

    /// Spawns `count` flock members deterministically inside a sphere around `center`.
    pub fn spawn_in_sphere(&mut self, count: usize, center: Vec3, radius: f32) {
        let r = radius.max(0.1);
        for i in 0..count {
            let theta = rand_range_f32(&mut self.rng_state, 0.0, std::f32::consts::TAU);
            let z_dir = rand_range_f32(&mut self.rng_state, -1.0, 1.0);
            let xy = (1.0 - z_dir * z_dir).max(0.0).sqrt();
            let dir = Vec3::new(xy * theta.cos(), z_dir, xy * theta.sin());
            let dist = r * rand_unit_f32(&mut self.rng_state).cbrt();
            let mut pos = center + dir * dist;
            if let Some(bounds) = self.bounds
                && let Some(max_h) = bounds.max_height
                && pos.y > max_h
            {
                pos.y = max_h - 0.5;
            }
            let vel = Vec3::new(theta.cos(), 0.0, theta.sin()) * self.config.min_speed;
            let is_leader = self.members.is_empty() && i == 0;
            let wander_target = self.sample_wander_point(center);
            self.members.push(FlockMember {
                id: EntityId(self.members.len() as u64 + 1),
                position: pos,
                velocity: vel,
                wander_target,
                time_since_wander: 0.0,
                is_leader,
            });
        }
    }

    fn sample_wander_point(&mut self, fallback_center: Vec3) -> Vec3 {
        let mut pt = if let Some(bounds) = self.bounds {
            Vec3::new(
                bounds.center.x
                    + rand_range_f32(
                        &mut self.rng_state,
                        -bounds.half_extents.x.abs(),
                        bounds.half_extents.x.abs(),
                    ),
                bounds.center.y
                    + rand_range_f32(
                        &mut self.rng_state,
                        -bounds.half_extents.y.abs(),
                        bounds.half_extents.y.abs(),
                    ),
                bounds.center.z
                    + rand_range_f32(
                        &mut self.rng_state,
                        -bounds.half_extents.z.abs(),
                        bounds.half_extents.z.abs(),
                    ),
            )
        } else {
            let wr = self.config.wander_radius.max(1.0);
            fallback_center
                + Vec3::new(
                    rand_range_f32(&mut self.rng_state, -wr, wr),
                    rand_range_f32(&mut self.rng_state, -wr * 0.5, wr * 0.5),
                    rand_range_f32(&mut self.rng_state, -wr, wr),
                )
        };

        if let Some(bounds) = self.bounds
            && let Some(max_h) = bounds.max_height
            && pt.y >= max_h
        {
            pt.y = max_h - 0.5;
        }
        pt
    }

    /// Advances all flock members by `config.dt` using a uniform 3D spatial hash.
    pub fn step(&mut self, threats: &[FlockThreat], obstacles: &[FlockObstacle]) {
        if self.members.is_empty() {
            return;
        }
        let dt = self.config.dt.max(1e-4);
        let neighbor_r = self.config.neighbor_radius.max(0.25);
        let neighbor_r_sq = neighbor_r * neighbor_r;
        let sep_r = self.config.separation_radius.max(0.1);
        let inv_cell = 1.0 / neighbor_r;

        // Build deterministic 3D spatial hash over ALL members.
        let mut grid: BTreeMap<(i32, i32, i32), Vec<usize>> = BTreeMap::new();
        for (idx, m) in self.members.iter().enumerate() {
            let cell = (
                (m.position.x * inv_cell).floor() as i32,
                (m.position.y * inv_cell).floor() as i32,
                (m.position.z * inv_cell).floor() as i32,
            );
            grid.entry(cell).or_default().push(idx);
        }

        // Update leader wander targets deterministically before steering pass.
        let origin_center = self.bounds.map_or(Vec3::ZERO, |b| b.center);
        for i in 0..self.members.len() {
            if self.members[i].is_leader {
                self.members[i].time_since_wander += dt;
                let dist_to_wander =
                    (self.members[i].wander_target - self.members[i].position).length();
                if self.members[i].time_since_wander >= self.config.wander_interval_secs
                    || dist_to_wander <= self.config.wander_arrival_radius
                {
                    let target = self.sample_wander_point(origin_center);
                    self.members[i].wander_target = target;
                    self.members[i].time_since_wander = 0.0;
                }
            }
        }

        let leader_pos = self
            .members
            .iter()
            .find(|m| m.is_leader)
            .map(|m| m.position);

        let snapshot = self.members.clone();
        for (i, member) in self.members.iter_mut().enumerate() {
            let cur = snapshot[i];
            let cell = (
                (cur.position.x * inv_cell).floor() as i32,
                (cur.position.y * inv_cell).floor() as i32,
                (cur.position.z * inv_cell).floor() as i32,
            );

            let mut avg_vel = Vec3::ZERO;
            let mut avg_pos = Vec3::ZERO;
            let mut sep_force = Vec3::ZERO;
            let mut mate_count = 0usize;

            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let key = (cell.0 + dx, cell.1 + dy, cell.2 + dz);
                        let Some(bucket) = grid.get(&key) else {
                            continue;
                        };
                        for &j in bucket {
                            if j == i {
                                continue;
                            }
                            let other = snapshot[j];
                            let offset = cur.position - other.position;
                            let dist_sq = offset.length_squared();
                            if dist_sq >= neighbor_r_sq {
                                continue;
                            }
                            mate_count += 1;
                            avg_vel += other.velocity;
                            avg_pos += other.position;

                            if dist_sq < sep_r * sep_r {
                                let dist = dist_sq.sqrt();
                                let dir = if dist > 1e-4 {
                                    offset / dist
                                } else {
                                    deterministic_fallback_dir(cur.id)
                                };
                                let strength = sep_r / dist.max(0.05);
                                sep_force += dir * strength;
                            }
                        }
                    }
                }
            }

            let mut steering = Vec3::ZERO;
            if cur.is_leader {
                let to_wander = (cur.wander_target - cur.position).normalize_or_zero();
                steering += to_wander * (self.config.wander_weight * self.config.max_speed);
            } else {
                if let Some(target) = self.follow_target.or(leader_pos) {
                    let seek = (target - cur.position).normalize_or_zero() * self.config.max_speed
                        - cur.velocity;
                    steering += seek * self.config.follow_leader_weight;
                }
                if mate_count > 0 {
                    let inv = 1.0 / (mate_count as f32);
                    let align = (avg_vel * inv).normalize_or_zero() * self.config.max_speed
                        - cur.velocity;
                    let cohesion = ((avg_pos * inv) - cur.position).normalize_or_zero()
                        * self.config.max_speed
                        - cur.velocity;
                    steering += align * self.config.alignment_weight;
                    steering += cohesion * self.config.cohesion_weight;
                }
                steering += sep_force * self.config.separation_weight;
            }

            // Additive predator flee (fixes UE overwrite bug).
            let mut escaping = false;
            for threat in threats {
                let aw = threat.awareness_radius.max(0.1);
                let away = cur.position - threat.position;
                let dist = away.length();
                if dist < aw {
                    escaping = true;
                    let dir = if dist > 1e-4 {
                        away / dist
                    } else {
                        deterministic_fallback_dir(cur.id)
                    };
                    let scale = (aw / dist.max(0.1)).min(6.0);
                    steering += dir * (scale * self.config.flee_weight);
                }
            }

            // Additive spherical obstacle avoidance.
            for obs in obstacles {
                let clear = obs.radius.max(0.0) + self.config.obstacle_avoid_margin.max(0.1);
                let away = cur.position - obs.center;
                let dist = away.length();
                if dist < clear {
                    let dir = if dist > 1e-4 {
                        away / dist
                    } else {
                        deterministic_fallback_dir(cur.id)
                    };
                    let urgency = (clear - dist) / clear.max(1e-4);
                    steering += dir * ((1.0 + urgency * 3.0) * self.config.obstacle_avoid_weight);
                }
            }

            // Additive aquarium box containment & max-height ceiling.
            if let Some(bounds) = self.bounds {
                let rel = cur.position - bounds.center;
                let mut bounds_push = Vec3::ZERO;
                if rel.x.abs() > bounds.half_extents.x {
                    bounds_push.x = -rel.x.signum() * (rel.x.abs() - bounds.half_extents.x);
                }
                if rel.y.abs() > bounds.half_extents.y {
                    bounds_push.y = -rel.y.signum() * (rel.y.abs() - bounds.half_extents.y);
                }
                if rel.z.abs() > bounds.half_extents.z {
                    bounds_push.z = -rel.z.signum() * (rel.z.abs() - bounds.half_extents.z);
                }
                if let Some(max_h) = bounds.max_height
                    && cur.position.y > max_h
                {
                    bounds_push.y -= (cur.position.y - max_h) + 1.0;
                }
                if bounds_push.length_squared() > 0.0 {
                    steering +=
                        bounds_push.normalize() * (self.config.bounds_containment_weight * 2.0);
                }
            }

            let clamped_force = steering.clamp_length_max(self.config.max_steering_force.max(0.1));
            let mut next_vel = cur.velocity + clamped_force * dt;
            let top_speed = if escaping {
                self.config.max_speed * self.config.escape_speed_multiplier.max(1.0)
            } else {
                self.config.max_speed
            }
            .max(self.config.min_speed);

            let speed = next_vel.length();
            if speed > top_speed {
                next_vel = (next_vel / speed) * top_speed;
            } else if speed < self.config.min_speed {
                let dir = if speed > 1e-4 {
                    next_vel / speed
                } else {
                    deterministic_fallback_dir(cur.id)
                };
                next_vel = dir * self.config.min_speed;
            }

            member.velocity = next_vel;
            member.position = cur.position + next_vel * dt;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flock_schooling_aquarium_bounds_and_zero_distance_nan_safety() {
        let bounds = AquariumBounds {
            center: Vec3::ZERO,
            half_extents: Vec3::new(10.0, 6.0, 10.0),
            max_height: Some(5.0),
        };
        let mut sim = FlockSimulation::new(FlockConfig::default(), Some(bounds), 42);
        sim.spawn_in_sphere(24, Vec3::ZERO, 4.0);

        // Co-locate two members at exact same position to verify zero division-by-zero NaNs.
        sim.members[1].position = sim.members[0].position;
        sim.members[2].position = Vec3::new(0.0, 9.0, 0.0); // Above max_height ceiling!

        for _ in 0..240 {
            sim.step(&[], &[]);
        }

        for m in &sim.members {
            assert!(m.position.is_finite() && m.velocity.is_finite());
            assert!(m.position.x.abs() <= bounds.half_extents.x + 2.0);
            assert!(m.position.z.abs() <= bounds.half_extents.z + 2.0);
            assert!(m.position.y <= bounds.max_height.unwrap() + 1.5);
        }
    }

    #[test]
    fn flock_predator_flee_and_obstacle_avoidance_are_additive() {
        let mut sim = FlockSimulation::new(FlockConfig::default(), None, 99);
        sim.members.push(FlockMember {
            id: EntityId(1),
            position: Vec3::ZERO,
            velocity: Vec3::X * 2.0,
            wander_target: Vec3::new(20.0, 0.0, 0.0),
            time_since_wander: 0.0,
            is_leader: true,
        });

        let threat = FlockThreat {
            position: Vec3::new(1.5, 0.0, 0.0),
            awareness_radius: 6.0,
        };
        let obstacle = FlockObstacle {
            center: Vec3::new(0.0, 1.5, 0.0),
            radius: 1.0,
        };

        for _ in 0..45 {
            sim.step(&[threat], &[obstacle]);
        }

        // Fish flees both away from predator (+X -> pushes toward -X) AND down away from +Y obstacle.
        assert!(sim.members[0].position.x < -0.5);
        assert!(sim.members[0].position.y < -0.2);
    }
}
