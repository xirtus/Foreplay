//! Deterministic 3D Reynolds boids / fish schooling with uniform spatial hashing,
//! additive predator evasion, spherical obstacle avoidance, and aquarium containment.
//!
//! Clean-room upgrade of `AdvancedFlockSystem` v1.3.8: fixes cross-thread `AActor` data
//! races, `O(N^2)` per-partition neighbor blindness, remainder-drop off-by-one bugs,
//! avoidance/flee overwrite bugs, and zero-distance `1 / 0` NaN blowups.
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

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

#[inline]
fn cell_coord(pos: Vec3, inv_cell: f32) -> (i32, i32, i32) {
    (
        (pos.x * inv_cell).floor() as i32,
        (pos.y * inv_cell).floor() as i32,
        (pos.z * inv_cell).floor() as i32,
    )
}

#[inline]
fn hash_cell(cell: (i32, i32, i32)) -> usize {
    let h = (cell.0 as u32).wrapping_mul(73_856_093)
        ^ (cell.1 as u32).wrapping_mul(19_349_663)
        ^ (cell.2 as u32).wrapping_mul(83_492_791);
    let mut k = h;
    k ^= k >> 16;
    k = k.wrapping_mul(0x85EB_CA6B);
    k ^= k >> 13;
    k = k.wrapping_mul(0xC2B2_AE35);
    k ^= k >> 16;
    k as usize
}

/// Open-addressed hash table slot indexing into [`FlockScratch::sorted_indices`].
/// `len == 0` marks an empty slot.
#[derive(Clone, Copy, Debug, Default)]
struct CellSlot {
    cell: (i32, i32, i32),
    start: u32,
    len: u32,
}

/// Reusable scratch buffers for zero-steady-state-allocation spatial hashing and snapshots.
#[derive(Clone, Debug, Default)]
struct FlockScratch {
    prev_members: Vec<FlockMember>,
    table: Vec<CellSlot>,
    table_len: usize,
    member_slots: Vec<u32>,
    sorted_indices: Vec<u32>,
}

impl FlockScratch {
    #[inline]
    fn snapshot_from(&mut self, members: &[FlockMember]) {
        self.prev_members.clear();
        self.prev_members.extend_from_slice(members);
    }

    fn build(&mut self, inv_cell: f32) {
        let n = self.prev_members.len();
        assert!(
            u32::try_from(n).is_ok(),
            "flock member count {n} exceeds u32 index range"
        );

        let table_len = n
            .checked_mul(2)
            .and_then(|v| v.max(16).checked_next_power_of_two())
            .expect("flock spatial hash table size overflow");
        let mask = table_len - 1;
        if self.table.len() < table_len {
            self.table.resize(table_len, CellSlot::default());
        }
        self.table[..table_len].fill(CellSlot::default());
        self.table_len = table_len;

        self.member_slots.clear();
        self.member_slots.reserve(n);
        self.sorted_indices.clear();
        self.sorted_indices.resize(n, 0);

        // Pass 1: insert unique exact (cx, cy, cz) cells and tally counts.
        for (j, m) in self.prev_members.iter().enumerate() {
            let cell = cell_coord(m.position, inv_cell);
            let mut h = hash_cell(cell) & mask;
            loop {
                let slot = &mut self.table[h];
                if slot.len == 0 {
                    slot.cell = cell;
                    slot.len = 1;
                    break;
                } else if slot.cell == cell {
                    slot.len += 1;
                    break;
                }
                h = (h + 1) & mask;
            }
            debug_assert_eq!(self.member_slots.len(), j);
            self.member_slots.push(h as u32);
        }

        // Pass 2: exclusive prefix sum to assign contiguous CSR ranges.
        let mut offset = 0u32;
        for slot in &mut self.table[..table_len] {
            if slot.len != 0 {
                slot.start = offset;
                offset += slot.len;
                slot.len = 0; // Temporarily reused as write cursor.
            }
        }
        debug_assert_eq!(offset as usize, n);

        // Pass 3: scatter member indices in ascending order so each cell bucket is sorted.
        for (j, &slot_idx) in self.member_slots.iter().enumerate() {
            let slot = &mut self.table[slot_idx as usize];
            let dst = (slot.start + slot.len) as usize;
            self.sorted_indices[dst] = j as u32;
            slot.len += 1;
        }
    }

    #[inline]
    fn cell_members(&self, cell: (i32, i32, i32)) -> &[u32] {
        if self.table_len == 0 {
            return &[];
        }
        let mask = self.table_len - 1;
        let mut h = hash_cell(cell) & mask;
        loop {
            let slot = self.table[h];
            if slot.len == 0 {
                return &[];
            }
            if slot.cell == cell {
                let start = slot.start as usize;
                let end = start + slot.len as usize;
                return &self.sorted_indices[start..end];
            }
            h = (h + 1) & mask;
        }
    }
}

/// Deterministic, rollback-safe 3D Reynolds flocking simulation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FlockSimulation {
    pub config: FlockConfig,
    pub bounds: Option<AquariumBounds>,
    #[serde(with = "serde_math::option_vec3")]
    pub follow_target: Option<Vec3>,
    pub members: Vec<FlockMember>,
    pub rng_state: u64,
    #[serde(skip)]
    scratch: FlockScratch,
}

impl PartialEq for FlockSimulation {
    fn eq(&self, other: &Self) -> bool {
        self.config == other.config
            && self.bounds == other.bounds
            && self.follow_target == other.follow_target
            && self.members == other.members
            && self.rng_state == other.rng_state
    }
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
            scratch: FlockScratch::default(),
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

        // Update leader wander targets deterministically before snapshot & steering pass.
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

        // Snapshot into reusable scratch buffer and build deterministic CSR spatial hash grid.
        self.scratch.snapshot_from(&self.members);
        self.scratch.build(inv_cell);

        let snapshot = &self.scratch.prev_members;
        for (i, member) in self.members.iter_mut().enumerate() {
            let cur = snapshot[i];
            let cell = cell_coord(cur.position, inv_cell);

            let mut avg_vel = Vec3::ZERO;
            let mut avg_pos = Vec3::ZERO;
            let mut sep_force = Vec3::ZERO;
            let mut mate_count = 0usize;

            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let key = (cell.0 + dx, cell.1 + dy, cell.2 + dz);
                        let bucket = self.scratch.cell_members(key);
                        if bucket.is_empty() {
                            continue;
                        }
                        for &j_u32 in bucket {
                            let j = j_u32 as usize;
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
                    let align =
                        (avg_vel * inv).normalize_or_zero() * self.config.max_speed - cur.velocity;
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

    fn step_naive_reference(
        sim: &mut FlockSimulation,
        threats: &[FlockThreat],
        obstacles: &[FlockObstacle],
    ) {
        if sim.members.is_empty() {
            return;
        }
        let dt = sim.config.dt.max(1e-4);
        let neighbor_r = sim.config.neighbor_radius.max(0.25);
        let neighbor_r_sq = neighbor_r * neighbor_r;
        let sep_r = sim.config.separation_radius.max(0.1);

        let origin_center = sim.bounds.map_or(Vec3::ZERO, |b| b.center);
        for i in 0..sim.members.len() {
            if sim.members[i].is_leader {
                sim.members[i].time_since_wander += dt;
                let dist_to_wander =
                    (sim.members[i].wander_target - sim.members[i].position).length();
                if sim.members[i].time_since_wander >= sim.config.wander_interval_secs
                    || dist_to_wander <= sim.config.wander_arrival_radius
                {
                    let target = sim.sample_wander_point(origin_center);
                    sim.members[i].wander_target = target;
                    sim.members[i].time_since_wander = 0.0;
                }
            }
        }

        let leader_pos = sim.members.iter().find(|m| m.is_leader).map(|m| m.position);
        let snapshot = sim.members.clone();
        for (i, member) in sim.members.iter_mut().enumerate() {
            let cur = snapshot[i];
            let mut avg_vel = Vec3::ZERO;
            let mut avg_pos = Vec3::ZERO;
            let mut sep_force = Vec3::ZERO;
            let mut mate_count = 0usize;

            for (j, other) in snapshot.iter().enumerate() {
                if j == i {
                    continue;
                }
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
                    sep_force += dir * (sep_r / dist.max(0.05));
                }
            }

            let mut steering = Vec3::ZERO;
            if cur.is_leader {
                let to_wander = (cur.wander_target - cur.position).normalize_or_zero();
                steering += to_wander * (sim.config.wander_weight * sim.config.max_speed);
            } else {
                if let Some(target) = sim.follow_target.or(leader_pos) {
                    let seek = (target - cur.position).normalize_or_zero() * sim.config.max_speed
                        - cur.velocity;
                    steering += seek * sim.config.follow_leader_weight;
                }
                if mate_count > 0 {
                    let inv = 1.0 / (mate_count as f32);
                    let align =
                        (avg_vel * inv).normalize_or_zero() * sim.config.max_speed - cur.velocity;
                    let cohesion = ((avg_pos * inv) - cur.position).normalize_or_zero()
                        * sim.config.max_speed
                        - cur.velocity;
                    steering += align * sim.config.alignment_weight;
                    steering += cohesion * sim.config.cohesion_weight;
                }
                steering += sep_force * sim.config.separation_weight;
            }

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
                    steering += dir * ((aw / dist.max(0.1)).min(6.0) * sim.config.flee_weight);
                }
            }
            for obs in obstacles {
                let clear = obs.radius.max(0.0) + sim.config.obstacle_avoid_margin.max(0.1);
                let away = cur.position - obs.center;
                let dist = away.length();
                if dist < clear {
                    let dir = if dist > 1e-4 {
                        away / dist
                    } else {
                        deterministic_fallback_dir(cur.id)
                    };
                    let urgency = (clear - dist) / clear.max(1e-4);
                    steering += dir * ((1.0 + urgency * 3.0) * sim.config.obstacle_avoid_weight);
                }
            }
            if let Some(bounds) = sim.bounds {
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
                        bounds_push.normalize() * (sim.config.bounds_containment_weight * 2.0);
                }
            }

            let clamped_force = steering.clamp_length_max(sim.config.max_steering_force.max(0.1));
            let mut next_vel = cur.velocity + clamped_force * dt;
            let top_speed = if escaping {
                sim.config.max_speed * sim.config.escape_speed_multiplier.max(1.0)
            } else {
                sim.config.max_speed
            }
            .max(sim.config.min_speed);
            let speed = next_vel.length();
            if speed > top_speed {
                next_vel = (next_vel / speed) * top_speed;
            } else if speed < sim.config.min_speed {
                let dir = if speed > 1e-4 {
                    next_vel / speed
                } else {
                    deterministic_fallback_dir(cur.id)
                };
                next_vel = dir * sim.config.min_speed;
            }
            member.velocity = next_vel;
            member.position = cur.position + next_vel * dt;
        }
    }

    #[test]
    fn flock_spatial_hash_reuses_scratch_and_matches_naive_reference() {
        let bounds = AquariumBounds {
            center: Vec3::ZERO,
            half_extents: Vec3::new(12.0, 7.0, 12.0),
            max_height: Some(6.0),
        };
        let threats = [FlockThreat {
            position: Vec3::new(3.0, 0.5, -2.0),
            awareness_radius: 5.5,
        }];
        let obstacles = [FlockObstacle {
            center: Vec3::new(-2.5, 0.0, 1.5),
            radius: 1.8,
        }];

        let mut sim = FlockSimulation::new(FlockConfig::default(), Some(bounds), 2026);
        sim.spawn_in_sphere(48, Vec3::ZERO, 6.0);
        sim.members[1].position = sim.members[0].position;

        let mut twin_sim = sim.clone();

        // Warm up scratch buffers once and confirm zero subsequent reallocations.
        let mut warmup_ref = sim.clone();
        sim.step(&threats, &obstacles);
        step_naive_reference(&mut warmup_ref, &threats, &obstacles);
        twin_sim.step(&threats, &obstacles);

        let prev_ptr = sim.scratch.prev_members.as_ptr();
        let prev_cap = sim.scratch.prev_members.capacity();
        let table_ptr = sim.scratch.table.as_ptr();
        let table_cap = sim.scratch.table.capacity();
        let slots_ptr = sim.scratch.member_slots.as_ptr();
        let slots_cap = sim.scratch.member_slots.capacity();
        let idx_ptr = sim.scratch.sorted_indices.as_ptr();
        let idx_cap = sim.scratch.sorted_indices.capacity();

        for _ in 0..60 {
            let mut step_ref = sim.clone();
            sim.step(&threats, &obstacles);
            step_naive_reference(&mut step_ref, &threats, &obstacles);
            twin_sim.step(&threats, &obstacles);

            assert_eq!(sim.scratch.prev_members.as_ptr(), prev_ptr);
            assert_eq!(sim.scratch.prev_members.capacity(), prev_cap);
            assert_eq!(sim.scratch.table.as_ptr(), table_ptr);
            assert_eq!(sim.scratch.table.capacity(), table_cap);
            assert_eq!(sim.scratch.member_slots.as_ptr(), slots_ptr);
            assert_eq!(sim.scratch.member_slots.capacity(), slots_cap);
            assert_eq!(sim.scratch.sorted_indices.as_ptr(), idx_ptr);
            assert_eq!(sim.scratch.sorted_indices.capacity(), idx_cap);

            // Per-step mathematical parity against O(N^2) reference (allowing minor FP reassociation).
            assert_eq!(sim.rng_state, step_ref.rng_state);
            for (a, b) in sim.members.iter().zip(step_ref.members.iter()) {
                assert_eq!(a.id, b.id);
                assert_eq!(a.is_leader, b.is_leader);
                assert!(
                    (a.position - b.position).length() < 1e-5,
                    "position mismatch: {} vs {}",
                    a.position,
                    b.position
                );
                assert!(
                    (a.velocity - b.velocity).length() < 1e-5,
                    "velocity mismatch: {} vs {}",
                    a.velocity,
                    b.velocity
                );
            }
        }

        // Exact determinism between two runs with identical seed.
        assert_eq!(sim, twin_sim);

        // PartialEq ignores internal scratch buffers.
        let mut cold_copy = FlockSimulation::new(sim.config, sim.bounds, sim.rng_state);
        cold_copy.follow_target = sim.follow_target;
        cold_copy.members = sim.members.clone();
        assert_eq!(sim, cold_copy);
        assert_eq!(cold_copy.scratch.prev_members.capacity(), 0);

        // Shrink then grow member count to verify dynamic table sizing stays exact.
        sim.members.truncate(4);
        let mut small_ref = sim.clone();
        sim.step(&threats, &obstacles);
        step_naive_reference(&mut small_ref, &threats, &obstacles);
        for (a, b) in sim.members.iter().zip(small_ref.members.iter()) {
            assert!((a.position - b.position).length() < 1e-5);
            assert!((a.velocity - b.velocity).length() < 1e-5);
        }

        sim.spawn_in_sphere(60, Vec3::new(1.0, 0.0, -1.0), 5.0);
        for _ in 0..10 {
            let mut step_ref = sim.clone();
            sim.step(&threats, &obstacles);
            step_naive_reference(&mut step_ref, &threats, &obstacles);
            for (a, b) in sim.members.iter().zip(step_ref.members.iter()) {
                assert!((a.position - b.position).length() < 1e-5);
                assert!((a.velocity - b.velocity).length() < 1e-5);
            }
        }
    }

    #[test]
    fn flock_spatial_hash_handles_hash_collisions_with_exact_cells() {
        let mask = 15usize;
        let cell_a = (0i32, 0i32, 0i32);
        let target_bucket = hash_cell(cell_a) & mask;
        let cell_b = (1..10_000i32)
            .map(|x| (x, 0, 0))
            .find(|&c| (hash_cell(c) & mask) == target_bucket)
            .expect("must find colliding cell under 16-slot mask");
        let cell_missing = (1..10_000i32)
            .map(|x| (x, 1, 0))
            .find(|&c| (hash_cell(c) & mask) == target_bucket)
            .expect("must find uninserted colliding cell under 16-slot mask");

        let make_member = |id: u64, cell: (i32, i32, i32)| FlockMember {
            id: EntityId(id),
            position: Vec3::new(cell.0 as f32 + 0.5, cell.1 as f32 + 0.5, cell.2 as f32 + 0.5),
            velocity: Vec3::X,
            wander_target: Vec3::ZERO,
            time_since_wander: 0.0,
            is_leader: false,
        };

        let mut scratch = FlockScratch::default();
        scratch.prev_members = vec![
            make_member(1, cell_a),
            make_member(2, cell_b),
            make_member(3, cell_a),
            make_member(4, cell_b),
            make_member(5, cell_a),
        ];
        scratch.build(1.0);

        assert_eq!(scratch.cell_members(cell_a), &[0, 2, 4]);
        assert_eq!(scratch.cell_members(cell_b), &[1, 3]);
        assert_eq!(scratch.cell_members(cell_missing), &[] as &[u32]);
    }
}
