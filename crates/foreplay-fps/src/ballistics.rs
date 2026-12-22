//! Deterministic ballistic solver with parabolic gravity, quadratic air drag,
//! multi-material surface penetration, grazing-angle ricochet, hitzone multipliers,
//! and lag-compensated rollback hitbox history (`HitboxHistoryRing`).

use std::collections::VecDeque;

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

use crate::feedback::{HitFeedbackEvent, HitFeedbackKind};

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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
        let mut events = Vec::new();
        if !proj.alive || dt <= 0.0 {
            return events;
        }

        proj.age += dt;
        if proj.age > proj.max_lifetime {
            proj.alive = false;
            return events;
        }

        // 1. Parabolic gravity + quadratic aerodynamic drag: a = g - k * |v| * v.
        let speed = proj.velocity.length();
        let drag_accel = -proj.drag_k * speed * proj.velocity;
        let total_accel = self.gravity * proj.gravity_scale + drag_accel;
        let next_vel = proj.velocity + total_accel * dt;
        let start = proj.position;
        let end = start + (proj.velocity + next_vel) * 0.5 * dt;
        let seg = end - start;
        let seg_len = seg.length();

        proj.velocity = next_vel;
        if seg_len <= 1e-6 {
            proj.position = end;
            return events;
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
                    &mut events,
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
                    &mut events,
                );
            }
            (_, Some((_, tgt_idx, hit_pt))) => {
                let tgt = &mut targets[tgt_idx];
                let damage = proj.current_base_damage() * tgt.hit_zone.damage_multiplier();
                tgt.health = (tgt.health - damage).max(0.0);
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
                events.push(BallisticEvent::TargetHit {
                    target_id: tgt.entity_id,
                    hit_zone: tgt.hit_zone,
                    surface: tgt.surface,
                    point: hit_pt,
                    damage,
                    killed,
                    feedback,
                });
                proj.position = hit_pt;
                proj.alive = false;
            }
            (None, None) => {
                proj.position = end;
            }
        }

        events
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

impl HitboxHistoryRing {
    /// Creates a ring buffer retaining up to `max_frames` ticks (minimum 1).
    pub fn new(max_frames: usize) -> Self {
        Self {
            max_frames: max_frames.max(1),
            frames: VecDeque::with_capacity(max_frames.max(1)),
        }
    }

    /// Records the hitbox state for `tick`.
    pub fn record_tick(&mut self, tick: u64, targets: Vec<BallisticTarget>) {
        if self.frames.len() >= self.max_frames {
            self.frames.pop_front();
        }
        self.frames.push_back(HitboxHistoryFrame { tick, targets });
    }

    /// Number of stored frames.
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// True if no frames are stored.
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Samples target hitboxes at `target_tick`, linearly interpolating positions
    /// if `target_tick` falls between two recorded frames.
    pub fn sample_at_tick(&self, target_tick: u64) -> Option<Vec<BallisticTarget>> {
        if self.frames.is_empty() {
            return None;
        }
        if let Some(exact) = self.frames.iter().find(|f| f.tick == target_tick) {
            return Some(exact.targets.clone());
        }
        let first = self.frames.front()?;
        if target_tick <= first.tick {
            return Some(first.targets.clone());
        }
        let last = self.frames.back()?;
        if target_tick >= last.tick {
            return Some(last.targets.clone());
        }

        // Find bracketing frames (a.tick < target_tick < b.tick).
        for i in 0..self.frames.len().saturating_sub(1) {
            let a = &self.frames[i];
            let b = &self.frames[i + 1];
            if a.tick < target_tick && target_tick < b.tick {
                let alpha = (target_tick - a.tick) as f32 / (b.tick - a.tick) as f32;
                let mut out = Vec::with_capacity(a.targets.len());
                for ta in &a.targets {
                    let mut interp = ta.clone();
                    if let Some(tb) = b
                        .targets
                        .iter()
                        .find(|t| t.entity_id == ta.entity_id && t.hit_zone == ta.hit_zone)
                    {
                        interp.center = ta.center.lerp(tb.center, alpha);
                    }
                    out.push(interp);
                }
                return Some(out);
            }
        }
        None
    }

    /// Performs a lag-compensated raycast against hitboxes rewound to `rewind_tick`.
    pub fn rewind_raycast(
        &self,
        rewind_tick: u64,
        ray_origin: Vec3,
        ray_dir: Vec3,
        max_dist: f32,
        base_damage: f32,
    ) -> Option<RewindHit> {
        let dir = ray_dir.normalize_or_zero();
        if dir.length_squared() < 1e-6 {
            return None;
        }
        let targets = self.sample_at_tick(rewind_tick)?;
        let mut best: Option<(f32, &BallisticTarget, Vec3)> = None;
        for tgt in &targets {
            if tgt.health <= 0.0 {
                continue;
            }
            if let Some((t, pt)) =
                intersect_segment_sphere(ray_origin, dir, max_dist, tgt.center, tgt.radius)
                && best.is_none_or(|(best_t, _, _)| t < best_t)
            {
                best = Some((t, tgt, pt));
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
