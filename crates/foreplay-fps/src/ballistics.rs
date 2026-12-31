//! Deterministic ballistic solver with parabolic gravity, quadratic air drag,
//! multi-material surface penetration, grazing-angle ricochet, hitzone multipliers,
//! and lag-compensated rollback hitbox history (`HitboxHistoryRing`).

use std::collections::VecDeque;

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

use crate::feedback::{HitFeedbackEvent, HitFeedbackKind};
use crate::finite_math::{safe_dt, sanitize_f32, sanitize_vec3};
use crate::voyager_port::VoyagerProjectileMeta;

/// Physical surface material for ballistic penetration & ricochet physics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SurfaceMaterial {
    Flesh,
    Metal,
    #[default]
    Concrete,
    Wood,
    Glass,
}

impl SurfaceMaterial {
    /// Energy loss per meter of thickness penetrated (in Joules/m or normalized penetration units/m).
    pub fn penetration_cost_per_meter(self) -> f32 {
        match self {
            Self::Glass => 120.0,
            Self::Flesh => 260.0,
            Self::Wood => 420.0,
            Self::Concrete => 1250.0,
            Self::Metal => 2200.0,
        }
    }

    /// Maximum grazing angle (in degrees from surface tangent plane) that can cause a ricochet.
    pub fn ricochet_max_grazing_deg(self) -> f32 {
        match self {
            Self::Flesh => 0.0,
            Self::Glass => 6.0,
            Self::Wood => 12.0,
            Self::Concrete => 22.0,
            Self::Metal => 30.0,
        }
    }

    /// Fraction of speed retained after a ricochet bounce.
    pub fn ricochet_speed_retention(self) -> f32 {
        match self {
            Self::Flesh => 0.0,
            Self::Glass => 0.35,
            Self::Wood => 0.45,
            Self::Concrete => 0.60,
            Self::Metal => 0.72,
        }
    }
}

/// Target anatomical / weakspot hit zone with deterministic damage multipliers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum HitZone {
    Head,
    #[default]
    Torso,
    Limb,
    Vulnerable,
}

impl HitZone {
    /// Returns the damage multiplier (`Head` 2.5x, `Torso` 1.0x, `Limb` 0.75x, `Vulnerable` 4.0x).
    pub fn damage_multiplier(self) -> f32 {
        match self {
            Self::Head => 2.5,
            Self::Torso => 1.0,
            Self::Limb => 0.75,
            Self::Vulnerable => 4.0,
        }
    }

    /// True if hitting this zone produces a critical hitmarker.
    pub fn is_critical(self) -> bool {
        matches!(self, Self::Head | Self::Vulnerable)
    }
}

/// Static thin-wall or cover slab evaluated by `BallisticSolver`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BallisticObstacle {
    /// World-space center of the entry face.
    #[serde(with = "crate::serde_vec3")]
    pub center: Vec3,
    /// Unit outward normal of the slab plane.
    #[serde(with = "crate::serde_vec3")]
    pub normal: Vec3,
    /// Half-width / half-height radius of the slab face (circular disc approximation for fast, exact tests).
    pub face_radius: f32,
    /// Material thickness in meters along the slab normal.
    pub thickness: f32,
    pub material: SurfaceMaterial,
}

/// Active target hitbox for ballistic intersection.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BallisticTarget {
    pub entity_id: u64,
    #[serde(with = "crate::serde_vec3")]
    pub center: Vec3,
    pub radius: f32,
    pub hit_zone: HitZone,
    pub surface: SurfaceMaterial,
    pub health: f32,
}

/// Deterministic ballistic projectile state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Projectile {
    pub id: u64,
    pub owner_id: u64,
    #[serde(with = "crate::serde_vec3")]
    pub position: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub velocity: Vec3,
    /// Quadratic air drag factor `k` in `a_drag = -k * |v| * v` (1/m).
    pub drag_k: f32,
    /// Gravity multiplier applied to solver's base gravity.
    pub gravity_scale: f32,
    /// Base damage at nominal muzzle speed.
    pub base_damage: f32,
    /// Initial muzzle speed used for energy-scaled damage after drag/penetration.
    pub muzzle_speed: f32,
    /// Remaining penetration energy budget.
    pub penetration_energy: f32,
    pub ricochets_remaining: u8,
    pub age: f32,
    pub max_lifetime: f32,
    pub alive: bool,
    /// Optional inline Voyager combat metadata owned by this projectile (zero external map/leaks).
    #[serde(default)]
    pub voyager_meta: Option<VoyagerProjectileMeta>,
}

impl Projectile {
    /// Creates a new ballistic projectile with sensible rifle defaults.
    pub fn new(
        id: u64,
        owner_id: u64,
        origin: Vec3,
        direction: Vec3,
        muzzle_speed: f32,
        base_damage: f32,
        penetration_energy: f32,
    ) -> Self {
        let dir = direction.normalize_or_zero();
        Self {
            id,
            owner_id,
            position: origin,
            velocity: dir * muzzle_speed,
            drag_k: 0.00045,
            gravity_scale: 1.0,
            base_damage,
            muzzle_speed: muzzle_speed.max(1.0),
            penetration_energy: penetration_energy.max(0.0),
            ricochets_remaining: 2,
            age: 0.0,
            max_lifetime: 5.0,
            alive: true,
            voyager_meta: None,
        }
    }

    /// Current kinetic damage scaled by `(speed / muzzle_speed)` clamped to `[0.15, 1.0]`.
    pub fn current_base_damage(&self) -> f32 {
        let ratio = (self.velocity.length() / self.muzzle_speed).clamp(0.15, 1.0);
        self.base_damage * ratio
    }
}

/// Discrete event produced while stepping a `Projectile`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BallisticEvent {
    Penetrated {
        material: SurfaceMaterial,
        effective_thickness: f32,
        #[serde(with = "crate::serde_vec3")]
        entry_point: Vec3,
        #[serde(with = "crate::serde_vec3")]
        exit_point: Vec3,
        remaining_energy: f32,
    },
    Ricocheted {
        material: SurfaceMaterial,
        #[serde(with = "crate::serde_vec3")]
        point: Vec3,
        grazing_deg: f32,
        #[serde(with = "crate::serde_vec3")]
        new_direction: Vec3,
        feedback: HitFeedbackEvent,
    },
    TargetHit {
        target_id: u64,
        hit_zone: HitZone,
        surface: SurfaceMaterial,
        #[serde(with = "crate::serde_vec3")]
        point: Vec3,
        damage: f32,
        killed: bool,
        feedback: HitFeedbackEvent,
    },
    Stopped {
        material: SurfaceMaterial,
        #[serde(with = "crate::serde_vec3")]
        point: Vec3,
    },
}

/// Deterministic fixed-tick ballistic solver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BallisticSolver {
    /// World gravity vector (m/s^2). Default: `(0.0, -9.81, 0.0)`.
    #[serde(with = "crate::serde_vec3")]
    pub gravity: Vec3,
}

impl Default for BallisticSolver {
    fn default() -> Self {
        Self {
            gravity: Vec3::new(0.0, -9.81, 0.0),
        }
    }
}

/// Unconditionally stable semi-implicit ballistic kinematics step:
/// applies implicit quadratic drag `v / (1 + k * |v| * dt)` (strictly direction-preserving
/// and finite for arbitrary `dt > 0`, `k >= 0`) followed by gravity impulse and midpoint
/// displacement integration.
#[inline]
pub(crate) fn integrate_projectile_kinematics(
    position: Vec3,
    velocity: Vec3,
    gravity: Vec3,
    gravity_scale: f32,
    drag_k: f32,
    dt: f32,
) -> (Vec3, Vec3) {
    let start = sanitize_vec3(position, Vec3::ZERO);
    let vel = sanitize_vec3(velocity, Vec3::ZERO);
    let grav = sanitize_vec3(gravity, Vec3::ZERO) * sanitize_f32(gravity_scale, 0.0);
    let drag_k = sanitize_f32(drag_k, 0.0).max(0.0);
    let speed = vel.length();
    let drag_denom = 1.0 + drag_k * speed * dt;
    let vel_after_drag = if drag_denom.is_finite() && drag_denom > 0.0 {
        vel / drag_denom
    } else {
        Vec3::ZERO
    };
    let next_vel = sanitize_vec3(vel_after_drag + grav * dt, Vec3::ZERO);
    let end = sanitize_vec3(start + (vel + next_vel) * 0.5 * dt, start);
    (next_vel, end)
}

/// Internal step result exposing the exact mutated target index/health and barrier preemption
/// so callers like `VoyagerBallisticSolver` never need to clone `targets`.
#[derive(Debug)]
pub(crate) struct StepProjectileInternal {
    pub events: Vec<BallisticEvent>,
    pub hit_target: Option<(usize, f32)>,
    pub blocked_by_barrier: bool,
}

impl BallisticSolver {
    /// Creates a solver with custom world gravity.
    pub fn with_gravity(gravity: Vec3) -> Self {
        Self { gravity }
    }

    /// Advances a single projectile by `dt`, evaluating gravity, quadratic air drag,
    /// obstacle penetration/ricochet, and target hitzone collisions.
    pub fn step_projectile(
        &self,
        tick: u64,
        proj: &mut Projectile,
        dt: f32,
        obstacles: &[BallisticObstacle],
        targets: &mut [BallisticTarget],
    ) -> Vec<BallisticEvent> {
        self.step_projectile_internal(tick, proj, dt, obstacles, targets, None)
            .events
    }

    /// Predicts `(next_velocity, next_position)` for `proj` over `dt` seconds using the exact
    /// same semi-implicit kinematics integrator as [`Self::step_projectile`] (sanitizing `dt`
    /// and checking liveness/lifetime identically), without mutating `proj` or testing collisions.
    #[inline]
    pub fn predict_step(&self, proj: &Projectile, dt: f32) -> (Vec3, Vec3) {
        let dt = safe_dt(dt, 10.0);
        if !proj.alive || dt <= 0.0 {
            return (
                sanitize_vec3(proj.velocity, Vec3::ZERO),
                sanitize_vec3(proj.position, Vec3::ZERO),
            );
        }
        let age = sanitize_f32(proj.age, 0.0).max(0.0);
        let max_lifetime = sanitize_f32(proj.max_lifetime, 0.0).max(0.0);
        if age + dt > max_lifetime {
            return (
                sanitize_vec3(proj.velocity, Vec3::ZERO),
                sanitize_vec3(proj.position, Vec3::ZERO),
            );
        }
        integrate_projectile_kinematics(
            proj.position,
            proj.velocity,
            self.gravity,
            proj.gravity_scale,
            proj.drag_k,
            dt,
        )
    }

    /// Internal step supporting optional barrier preemption distance `barrier_limit_t`
    /// and returning exact `(target_index, pre_hit_health)` without cloning `targets`.
    pub(crate) fn step_projectile_internal(
        &self,
        tick: u64,
        proj: &mut Projectile,
        dt: f32,
        obstacles: &[BallisticObstacle],
        targets: &mut [BallisticTarget],
        barrier_limit_t: Option<f32>,
    ) -> StepProjectileInternal {
        let mut out = StepProjectileInternal {
            events: Vec::new(),
            hit_target: None,
            blocked_by_barrier: false,
        };
        let dt = safe_dt(dt, 10.0);
        if !proj.alive || dt <= 0.0 {
            return out;
        }

        proj.age = sanitize_f32(proj.age, 0.0).max(0.0);
        proj.max_lifetime = sanitize_f32(proj.max_lifetime, 0.0).max(0.0);
        proj.age += dt;
        if proj.age > proj.max_lifetime {
            proj.alive = false;
            return out;
        }

        // 1. Parabolic gravity + unconditionally stable implicit quadratic air drag.
        let start = sanitize_vec3(proj.position, Vec3::ZERO);
        let (next_vel, end) = integrate_projectile_kinematics(
            start,
            proj.velocity,
            self.gravity,
            proj.gravity_scale,
            proj.drag_k,
            dt,
        );
        let seg = end - start;
        let seg_len = seg.length();

        proj.velocity = next_vel;
        if seg_len <= 1e-6 {
            proj.position = end;
            return out;
        }
        let seg_dir = seg / seg_len;

        // 2. Find earliest obstacle intersection along [start, end].
        let mut closest_obs: Option<(f32, usize, Vec3)> = None;
        for (idx, obs) in obstacles.iter().enumerate() {
            if let Some((t, hit_pt)) = intersect_segment_disc(start, seg_dir, seg_len, obs)
                && closest_obs.is_none_or(|(best_t, _, _)| t < best_t)
            {
                closest_obs = Some((t, idx, hit_pt));
            }
        }

        // 3. Find earliest target intersection along [start, end].
        let mut closest_tgt: Option<(f32, usize, Vec3)> = None;
        for (idx, tgt) in targets.iter().enumerate() {
            if tgt.entity_id == proj.owner_id || tgt.health <= 0.0 {
                continue;
            }
            if let Some((t, hit_pt)) =
                intersect_segment_sphere(start, seg_dir, seg_len, tgt.center, tgt.radius)
                && closest_tgt.is_none_or(|(best_t, _, _)| t < best_t)
            {
                closest_tgt = Some((t, idx, hit_pt));
            }
        }

        // Preempt before mutating targets/obstacles if a closer barrier intercepts the segment.
        let earliest_hit_t = match (closest_obs, closest_tgt) {
            (Some((t_obs, _, _)), Some((t_tgt, _, _))) => t_obs.min(t_tgt),
            (Some((t_obs, _, _)), None) => t_obs,
            (None, Some((t_tgt, _, _))) => t_tgt,
            (None, None) => f32::INFINITY,
        };
        if let Some(t_bar) = barrier_limit_t
            && t_bar.is_finite()
            && t_bar <= earliest_hit_t
        {
            out.blocked_by_barrier = true;
            return out;
        }

        // 4. Resolve whichever occurs first.
        match (closest_obs, closest_tgt) {
            (Some((t_obs, obs_idx, hit_pt)), Some((t_tgt, _, _))) if t_obs <= t_tgt => {
                self.resolve_obstacle(
                    tick,
                    proj,
                    &obstacles[obs_idx],
                    hit_pt,
                    seg_dir,
                    seg_len - t_obs,
                    &mut out.events,
                );
            }
            (Some((t_obs, obs_idx, hit_pt)), None) => {
                self.resolve_obstacle(
                    tick,
                    proj,
                    &obstacles[obs_idx],
                    hit_pt,
                    seg_dir,
                    seg_len - t_obs,
                    &mut out.events,
                );
            }
            (_, Some((_, tgt_idx, hit_pt))) => {
                let tgt = &mut targets[tgt_idx];
                let pre_health = tgt.health;
                let damage = proj.current_base_damage() * tgt.hit_zone.damage_multiplier();
                tgt.health = (pre_health - damage).max(0.0);
                let killed = tgt.health <= 0.0;
                let kind = if killed {
                    HitFeedbackKind::Kill
                } else if tgt.hit_zone.is_critical() {
                    HitFeedbackKind::Critical
                } else {
                    HitFeedbackKind::Normal
                };
                let feedback = HitFeedbackEvent {
                    tick,
                    kind,
                    target_id: Some(tgt.entity_id),
                    hit_zone: Some(tgt.hit_zone),
                    surface: tgt.surface,
                    damage,
                    world_point: hit_pt,
                };
                out.events.push(BallisticEvent::TargetHit {
                    target_id: tgt.entity_id,
                    hit_zone: tgt.hit_zone,
                    surface: tgt.surface,
                    point: hit_pt,
                    damage,
                    killed,
                    feedback,
                });
                out.hit_target = Some((tgt_idx, pre_health));
                proj.position = hit_pt;
                proj.alive = false;
            }
            (None, None) => {
                proj.position = end;
            }
        }

        out
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_obstacle(
        &self,
        tick: u64,
        proj: &mut Projectile,
        obs: &BallisticObstacle,
        hit_pt: Vec3,
        seg_dir: Vec3,
        remaining_dist: f32,
        events: &mut Vec<BallisticEvent>,
    ) {
        let mut normal = obs.normal.normalize_or_zero();
        // Flip normal so it faces the incoming projectile.
        if normal.dot(seg_dir) > 0.0 {
            normal = -normal;
        }
        let cos_incidence = (-seg_dir.dot(normal)).clamp(0.0, 1.0);
        // Grazing angle is 90 - incidence_angle (angle between ray and surface plane).
        let grazing_deg = cos_incidence.asin().to_degrees();

        // Check ricochet first on shallow grazing impacts.
        if proj.ricochets_remaining > 0
            && grazing_deg <= obs.material.ricochet_max_grazing_deg()
            && obs.material.ricochet_max_grazing_deg() > 0.0
        {
            proj.ricochets_remaining -= 1;
            let reflected = (seg_dir - 2.0 * seg_dir.dot(normal) * normal).normalize_or_zero();
            let retention = obs.material.ricochet_speed_retention();
            let new_speed = proj.velocity.length() * retention;
            proj.velocity = reflected * new_speed;
            proj.penetration_energy *= retention;
            proj.position = hit_pt + reflected * remaining_dist.max(0.02);
            events.push(BallisticEvent::Ricocheted {
                material: obs.material,
                point: hit_pt,
                grazing_deg,
                new_direction: reflected,
                feedback: HitFeedbackEvent {
                    tick,
                    kind: HitFeedbackKind::Ricochet,
                    target_id: None,
                    hit_zone: None,
                    surface: obs.material,
                    damage: 0.0,
                    world_point: hit_pt,
                },
            });
            return;
        }

        // Otherwise evaluate material penetration.
        let effective_thickness = obs.thickness / cos_incidence.max(0.15);
        let energy_cost = effective_thickness * obs.material.penetration_cost_per_meter();
        if proj.penetration_energy > energy_cost {
            let energy_ratio =
                ((proj.penetration_energy - energy_cost) / proj.penetration_energy).clamp(0.1, 1.0);
            proj.penetration_energy -= energy_cost;
            // Speed drops proportional to sqrt(remaining energy ratio).
            proj.velocity *= energy_ratio.sqrt();
            let exit_point = hit_pt + seg_dir * (effective_thickness + 0.01);
            proj.position = exit_point + seg_dir * (remaining_dist - effective_thickness).max(0.0);
            events.push(BallisticEvent::Penetrated {
                material: obs.material,
                effective_thickness,
                entry_point: hit_pt,
                exit_point,
                remaining_energy: proj.penetration_energy,
            });
        } else {
            proj.position = hit_pt;
            proj.velocity = Vec3::ZERO;
            proj.penetration_energy = 0.0;
            proj.alive = false;
            events.push(BallisticEvent::Stopped {
                material: obs.material,
                point: hit_pt,
            });
        }
    }
}

/// Historical snapshot of all target hitboxes at a specific server tick.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HitboxHistoryFrame {
    pub tick: u64,
    pub targets: Vec<BallisticTarget>,
}

/// Result of a lag-compensated rewind raycast.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RewindHit {
    pub rewound_tick: u64,
    pub target_id: u64,
    pub hit_zone: HitZone,
    pub surface: SurfaceMaterial,
    pub distance: f32,
    #[serde(with = "crate::serde_vec3")]
    pub point: Vec3,
    pub damage: f32,
    pub feedback: HitFeedbackEvent,
}

/// Fixed-capacity ring buffer enabling lag-compensated server-side hit rewind.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HitboxHistoryRing {
    max_frames: usize,
    frames: VecDeque<HitboxHistoryFrame>,
}

#[inline]
fn target_sort_key(t: &BallisticTarget) -> (u64, HitZone) {
    (t.entity_id, t.hit_zone)
}

#[inline]
fn sort_targets_if_needed(targets: &mut [BallisticTarget]) {
    if !targets
        .windows(2)
        .all(|w| target_sort_key(&w[0]) <= target_sort_key(&w[1]))
    {
        targets.sort_unstable_by_key(target_sort_key);
    }
}

enum FrameBracket<'a> {
    Exact(&'a [BallisticTarget]),
    Between {
        a: &'a [BallisticTarget],
        b: &'a [BallisticTarget],
        alpha: f32,
    },
}

impl HitboxHistoryRing {
    /// Creates a ring buffer retaining up to `max_frames` ticks (minimum 1).
    pub fn new(max_frames: usize) -> Self {
        Self {
            max_frames: max_frames.max(1),
            frames: VecDeque::with_capacity(max_frames.max(1)),
        }
    }

    /// Records the hitbox state for `tick`, maintaining ascending tick order and
    /// `(entity_id, hit_zone)` target sort order for O(log F + N) lag-comp queries.
    pub fn record_tick(&mut self, tick: u64, mut targets: Vec<BallisticTarget>) {
        sort_targets_if_needed(&mut targets);
        if let Some(back) = self.frames.back_mut() {
            if tick == back.tick {
                back.targets = targets;
                return;
            }
            if tick > back.tick {
                if self.frames.len() >= self.max_frames {
                    self.frames.pop_front();
                }
                self.frames.push_back(HitboxHistoryFrame { tick, targets });
                return;
            }
        } else {
            self.frames.push_back(HitboxHistoryFrame { tick, targets });
            return;
        }
        match self.frames.binary_search_by_key(&tick, |f| f.tick) {
            Ok(idx) => {
                self.frames[idx].targets = targets;
            }
            Err(idx) => {
                if self.frames.len() >= self.max_frames {
                    if idx == 0 {
                        return;
                    }
                    self.frames.pop_front();
                    self.frames
                        .insert(idx - 1, HitboxHistoryFrame { tick, targets });
                } else {
                    self.frames
                        .insert(idx, HitboxHistoryFrame { tick, targets });
                }
            }
        }
    }

    /// Records the hitbox state for `tick` from a borrowed slice, reusing evicted ring-buffer
    /// slot storage with zero per-tick heap allocations once warmed up.
    pub fn record_tick_slice(&mut self, tick: u64, targets: &[BallisticTarget]) {
        if let Some(back) = self.frames.back_mut() {
            if tick == back.tick {
                back.targets.clear();
                back.targets.extend_from_slice(targets);
                sort_targets_if_needed(&mut back.targets);
                return;
            }
            if tick > back.tick {
                let mut slot = if self.frames.len() >= self.max_frames {
                    self.frames
                        .pop_front()
                        .unwrap_or_else(|| HitboxHistoryFrame {
                            tick,
                            targets: Vec::with_capacity(targets.len()),
                        })
                } else {
                    HitboxHistoryFrame {
                        tick,
                        targets: Vec::with_capacity(targets.len()),
                    }
                };
                slot.tick = tick;
                slot.targets.clear();
                slot.targets.extend_from_slice(targets);
                sort_targets_if_needed(&mut slot.targets);
                self.frames.push_back(slot);
                return;
            }
        } else {
            let mut buf = Vec::with_capacity(targets.len());
            buf.extend_from_slice(targets);
            sort_targets_if_needed(&mut buf);
            self.frames
                .push_back(HitboxHistoryFrame { tick, targets: buf });
            return;
        }
        match self.frames.binary_search_by_key(&tick, |f| f.tick) {
            Ok(idx) => {
                let slot = &mut self.frames[idx];
                slot.targets.clear();
                slot.targets.extend_from_slice(targets);
                sort_targets_if_needed(&mut slot.targets);
            }
            Err(idx) => {
                if self.frames.len() >= self.max_frames {
                    if idx == 0 {
                        return;
                    }
                    let mut slot = self
                        .frames
                        .pop_front()
                        .unwrap_or_else(|| HitboxHistoryFrame {
                            tick,
                            targets: Vec::with_capacity(targets.len()),
                        });
                    slot.tick = tick;
                    slot.targets.clear();
                    slot.targets.extend_from_slice(targets);
                    sort_targets_if_needed(&mut slot.targets);
                    self.frames.insert(idx - 1, slot);
                } else {
                    let mut buf = Vec::with_capacity(targets.len());
                    buf.extend_from_slice(targets);
                    sort_targets_if_needed(&mut buf);
                    self.frames
                        .insert(idx, HitboxHistoryFrame { tick, targets: buf });
                }
            }
        }
    }

    /// Number of stored frames.
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// True if no frames are stored.
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    fn find_bracket(&self, target_tick: u64) -> Option<FrameBracket<'_>> {
        let first = self.frames.front()?;
        if target_tick <= first.tick {
            return Some(FrameBracket::Exact(&first.targets));
        }
        let last = self.frames.back()?;
        if target_tick >= last.tick {
            return Some(FrameBracket::Exact(&last.targets));
        }

        let (s1, s2) = self.frames.as_slices();
        if s2.is_empty() {
            match s1.binary_search_by_key(&target_tick, |f| f.tick) {
                Ok(i) => Some(FrameBracket::Exact(&s1[i].targets)),
                Err(i) => {
                    let a = &s1[i - 1];
                    let b = &s1[i];
                    let alpha = (target_tick - a.tick) as f32 / (b.tick - a.tick) as f32;
                    Some(FrameBracket::Between {
                        a: &a.targets,
                        b: &b.targets,
                        alpha,
                    })
                }
            }
        } else {
            let s1_last = &s1[s1.len() - 1];
            if target_tick <= s1_last.tick {
                match s1.binary_search_by_key(&target_tick, |f| f.tick) {
                    Ok(i) => Some(FrameBracket::Exact(&s1[i].targets)),
                    Err(i) => {
                        let a = &s1[i - 1];
                        let b = &s1[i];
                        let alpha = (target_tick - a.tick) as f32 / (b.tick - a.tick) as f32;
                        Some(FrameBracket::Between {
                            a: &a.targets,
                            b: &b.targets,
                            alpha,
                        })
                    }
                }
            } else if target_tick < s2[0].tick {
                let a = s1_last;
                let b = &s2[0];
                let alpha = (target_tick - a.tick) as f32 / (b.tick - a.tick) as f32;
                Some(FrameBracket::Between {
                    a: &a.targets,
                    b: &b.targets,
                    alpha,
                })
            } else {
                match s2.binary_search_by_key(&target_tick, |f| f.tick) {
                    Ok(i) => Some(FrameBracket::Exact(&s2[i].targets)),
                    Err(i) => {
                        let a = &s2[i - 1];
                        let b = &s2[i];
                        let alpha = (target_tick - a.tick) as f32 / (b.tick - a.tick) as f32;
                        Some(FrameBracket::Between {
                            a: &a.targets,
                            b: &b.targets,
                            alpha,
                        })
                    }
                }
            }
        }
    }

    /// Samples target hitboxes at `target_tick`, linearly interpolating positions
    /// in O(log F + N) using binary search + two-pointer merge on sorted `(entity_id, hit_zone)`.
    pub fn sample_at_tick(&self, target_tick: u64) -> Option<Vec<BallisticTarget>> {
        match self.find_bracket(target_tick)? {
            FrameBracket::Exact(targets) => Some(targets.to_vec()),
            FrameBracket::Between { a, b, alpha } => {
                let mut out = Vec::with_capacity(a.len());
                let mut j = 0usize;
                let b_len = b.len();
                for ta in a {
                    let ka = target_sort_key(ta);
                    while j < b_len && target_sort_key(&b[j]) < ka {
                        j += 1;
                    }
                    let mut interp = *ta;
                    if j < b_len && target_sort_key(&b[j]) == ka {
                        interp.center = ta.center.lerp(b[j].center, alpha);
                    }
                    out.push(interp);
                }
                Some(out)
            }
        }
    }

    /// Performs a zero-allocation lag-compensated raycast against hitboxes rewound to `rewind_tick`.
    pub fn rewind_raycast(
        &self,
        rewind_tick: u64,
        ray_origin: Vec3,
        ray_dir: Vec3,
        max_dist: f32,
        base_damage: f32,
    ) -> Option<RewindHit> {
        if !ray_origin.is_finite()
            || !ray_dir.is_finite()
            || !max_dist.is_finite()
            || max_dist < 0.0
        {
            return None;
        }
        let dir = ray_dir.normalize_or_zero();
        if dir.length_squared() < 1e-6 {
            return None;
        }
        let bracket = self.find_bracket(rewind_tick)?;
        let mut best: Option<(f32, &BallisticTarget, Vec3)> = None;
        let mut best_dist = max_dist;

        match bracket {
            FrameBracket::Exact(targets) => {
                for tgt in targets {
                    if tgt.health <= 0.0 {
                        continue;
                    }
                    if let Some((t, pt)) =
                        intersect_segment_sphere(ray_origin, dir, best_dist, tgt.center, tgt.radius)
                        && best.is_none_or(|(bt, _, _)| t < bt)
                    {
                        best_dist = t;
                        best = Some((t, tgt, pt));
                    }
                }
            }
            FrameBracket::Between { a, b, alpha } => {
                let mut j = 0usize;
                let b_len = b.len();
                for ta in a {
                    let ka = target_sort_key(ta);
                    while j < b_len && target_sort_key(&b[j]) < ka {
                        j += 1;
                    }
                    if ta.health <= 0.0 {
                        continue;
                    }
                    let center = if j < b_len && target_sort_key(&b[j]) == ka {
                        ta.center.lerp(b[j].center, alpha)
                    } else {
                        ta.center
                    };
                    if let Some((t, pt)) =
                        intersect_segment_sphere(ray_origin, dir, best_dist, center, ta.radius)
                        && best.is_none_or(|(bt, _, _)| t < bt)
                    {
                        best_dist = t;
                        best = Some((t, ta, pt));
                    }
                }
            }
        }

        best.map(|(dist, tgt, pt)| {
            let damage = base_damage * tgt.hit_zone.damage_multiplier();
            let kind = if damage >= tgt.health {
                HitFeedbackKind::Kill
            } else if tgt.hit_zone.is_critical() {
                HitFeedbackKind::Critical
            } else {
                HitFeedbackKind::Normal
            };
            RewindHit {
                rewound_tick: rewind_tick,
                target_id: tgt.entity_id,
                hit_zone: tgt.hit_zone,
                surface: tgt.surface,
                distance: dist,
                point: pt,
                damage,
                feedback: HitFeedbackEvent {
                    tick: rewind_tick,
                    kind,
                    target_id: Some(tgt.entity_id),
                    hit_zone: Some(tgt.hit_zone),
                    surface: tgt.surface,
                    damage,
                    world_point: pt,
                },
            }
        })
    }
}

/// Ray-segment vs finite disc plane intersection.
fn intersect_segment_disc(
    origin: Vec3,
    dir: Vec3,
    max_len: f32,
    obs: &BallisticObstacle,
) -> Option<(f32, Vec3)> {
    let normal = obs.normal.normalize_or_zero();
    let denom = normal.dot(dir);
    if denom.abs() < 1e-6 {
        return None;
    }
    let t = (obs.center - origin).dot(normal) / denom;
    if t < 0.0 || t > max_len {
        return None;
    }
    let hit_pt = origin + dir * t;
    if (hit_pt - obs.center).length_squared() <= obs.face_radius * obs.face_radius {
        Some((t, hit_pt))
    } else {
        None
    }
}

/// Ray-segment vs sphere intersection returning earliest distance `t in [0, max_len]`.
fn intersect_segment_sphere(
    origin: Vec3,
    dir: Vec3,
    max_len: f32,
    center: Vec3,
    radius: f32,
) -> Option<(f32, Vec3)> {
    let oc = origin - center;
    let b = oc.dot(dir);
    let c = oc.length_squared() - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sqrt_d = disc.sqrt();
    let t = if -b - sqrt_d >= 0.0 {
        -b - sqrt_d
    } else if -b + sqrt_d >= 0.0 {
        -b + sqrt_d
    } else {
        return None;
    };
    if t <= max_len {
        Some((t, origin + dir * t))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ballistic_dt_edge_cases_and_implicit_quadratic_drag_never_poison_or_reverse() {
        let solver = BallisticSolver::default();
        let mut proj = Projectile::new(1, 0, Vec3::ZERO, Vec3::Z, 800.0, 35.0, 500.0);

        // Non-finite and negative dt must be clean no-ops: zero NaN poisoning, never immortal.
        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 0.0] {
            let evs = solver.step_projectile(1, &mut proj, bad_dt, &[], &mut []);
            assert!(evs.is_empty());
            assert!(proj.alive, "bad_dt={bad_dt} must not kill projectile");
            assert_eq!(proj.age, 0.0, "bad_dt={bad_dt} poisoned age");
            assert!(proj.position.is_finite() && proj.velocity.is_finite());
        }

        // After bad_dt calls, normal aging still expires the projectile cleanly (not immortal).
        let mut expire_proj = proj.clone();
        expire_proj.max_lifetime = 2.0;
        let _ = solver.step_projectile(2, &mut expire_proj, 10.0, &[], &mut []);
        assert!(!expire_proj.alive, "projectile must expire cleanly at dt=10.0 > max_lifetime");

        // Implicit quadratic drag at extreme dt=10.0 with stiff drag_k (k*|v|*dt = 400 >> 1)
        // must remain strictly forward-pointing, finite, and monotonically damped (no reversal!).
        let zero_g_solver = BallisticSolver::with_gravity(Vec3::ZERO);
        let mut stiff = Projectile::new(2, 0, Vec3::ZERO, Vec3::Z, 800.0, 35.0, 500.0);
        stiff.drag_k = 0.05;
        stiff.max_lifetime = 20.0;
        let _ = zero_g_solver.step_projectile(3, &mut stiff, 10.0, &[], &mut []);
        assert!(stiff.alive);
        assert!(stiff.position.is_finite() && stiff.velocity.is_finite());
        assert!(
            stiff.velocity.z > 0.0 && stiff.velocity.z < 800.0,
            "implicit drag must preserve direction and damp speed: vel={:?}",
            stiff.velocity
        );
        // Expected: 800 / (1 + 0.05 * 800 * 10) = 800 / 401 ≈ 1.9950125
        assert!((stiff.velocity.z - 800.0 / 401.0).abs() < 1e-4);
    }

    #[test]
    fn predict_step_matches_step_projectile_free_flight_and_guards() {
        let solver = BallisticSolver::default();
        let mut proj = Projectile::new(7, 0, Vec3::new(1.0, 10.0, -2.0), Vec3::new(0.2, -0.4, 0.9), 620.0, 35.0, 500.0);
        proj.drag_k = 0.015;
        proj.gravity_scale = 1.25;
        proj.max_lifetime = 2.0;

        let dt = 1.0 / 120.0;
        let (pred_vel, pred_pos) = solver.predict_step(&proj, dt);
        let _ = solver.step_projectile(1, &mut proj, dt, &[], &mut []);
        assert_eq!(proj.velocity, pred_vel);
        assert_eq!(proj.position, pred_pos);

        // Expiring step returns sanitized current state without advancing.
        proj.age = 1.999;
        let (exp_vel, exp_pos) = solver.predict_step(&proj, dt);
        assert_eq!(exp_vel, proj.velocity);
        assert_eq!(exp_pos, proj.position);

        // Invalid dt values do not poison predicted kinematics.
        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 0.0] {
            let (v, p) = solver.predict_step(&proj, bad_dt);
            assert!(v.is_finite() && p.is_finite());
            assert_eq!(v, proj.velocity);
            assert_eq!(p, proj.position);
        }
    }

    #[test]
    fn lag_comp_ring_binary_search_two_pointer_lerp_and_slot_reuse() {
        let mut ring = HitboxHistoryRing::new(8);
        let zones = [
            HitZone::Vulnerable,
            HitZone::Limb,
            HitZone::Torso,
            HitZone::Head,
        ];
        // Record 20 frames (wraps 8-frame ring multiple times) using record_tick_slice.
        for f in 0..20u64 {
            let tick = f * 2;
            let mut frame_targets = Vec::new();
            for e in (1..=10u64).rev() {
                for (zi, &hz) in zones.iter().enumerate() {
                    frame_targets.push(BallisticTarget {
                        entity_id: e,
                        center: Vec3::new(
                            (e as f32) * 3.0 + (tick as f32) * 0.25,
                            1.0 + (zi as f32) * 0.4,
                            15.0,
                        ),
                        radius: 0.2,
                        hit_zone: hz,
                        surface: SurfaceMaterial::Flesh,
                        health: 100.0,
                    });
                }
            }
            ring.record_tick_slice(tick, &frame_targets);
        }
        assert_eq!(ring.len(), 8);
        // Retained ticks are [24, 26, 28, 30, 32, 34, 36, 38] across wrapped VecDeque slices.
        for query_tick in [20u64, 24, 25, 29, 31, 37, 38, 50] {
            let sampled = ring
                .sample_at_tick(query_tick)
                .expect("non-empty ring must sample");
            assert_eq!(sampled.len(), 40);
            // Verify sorted by (entity_id, hit_zone).
            assert!(
                sampled
                    .windows(2)
                    .all(|w| (w[0].entity_id, w[0].hit_zone) <= (w[1].entity_id, w[1].hit_zone))
            );
            // Aim directly at entity 5's Head from sampled frame and verify zero-alloc rewind matches.
            let head5 = sampled
                .iter()
                .find(|t| t.entity_id == 5 && t.hit_zone == HitZone::Head)
                .expect("entity 5 head present");
            let hit = ring
                .rewind_raycast(
                    query_tick,
                    Vec3::new(head5.center.x, head5.center.y, 0.0),
                    Vec3::Z,
                    50.0,
                    40.0,
                )
                .expect("rewind_raycast must match sampled head");
            assert_eq!(hit.target_id, 5);
            assert_eq!(hit.hit_zone, HitZone::Head);
            assert!((hit.damage - 100.0).abs() < 1e-4);
        }
    }
}
