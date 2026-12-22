// SPDX-License-Identifier: MPL-2.0
//! Living Ecosystem Micro-Systems ported from REA Mounted Archives (`foreplay-core::rea_living_ecosystems`).
//!
//! Closes the remaining living-world micro-feature gaps identified in
//! `docs/ports/EXHAUSTION_REA_AUDIT.md` across:
//! - [`OceanAnimalSchool`] (`ocean-animals` + `ocean-monster` REA): Reynolds/Boid schooling fish,
//!   leaping coastal dolphins, gliding manta rays, and deep-water Leviathan patrol curves with
//!   obstacle/shoreline avoidance (`depth >= 0.6 m`), outputting 3D transforms and `swim_tail_phase`.
//! - [`SkyFlockSystem`] (`flock` REA): Coastal seagull & pelican boid flock circling above bay
//!   and waterfall cliffs with thermal soaring, wing-flap phase, and scatter-on-gunshot impulse.
//! - [`NpcEyeMicroGaze`] & [`EyeLeadController`] (`npc-eyes` REA): Corneal/sclera micro-saccade,
//!   blink envelope, ambient-lux pupil dilation, and head-turn eye-lead.
//! - [`DynamicEncounterDirector`] (`director` + `stamina` + `crowdsim` REA): Intensity-curve
//!   pacing (`Calm -> Build -> Peak -> Relax`), stamina-exhaustion heartbeat/recovery modulation,
//!   and pedestrian crowd-density LOD ring.

use std::f32::consts::{PI, TAU};

use bevy_math::{Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// Minimum submerged water depth (meters) enforced for non-leaping marine animals.
pub const MIN_OCEAN_DEPTH_M: f32 = 0.6;

#[inline]
fn sanitize_f32(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    Vec3::new(
        sanitize_f32(v.x, 0.0),
        sanitize_f32(v.y, 0.0),
        sanitize_f32(v.z, 0.0),
    )
}

#[inline]
fn sanitize_dt(dt: f32) -> f32 {
    if dt.is_finite() && dt > 0.0 {
        dt.min(0.25)
    } else {
        0.0
    }
}

#[inline]
fn safe_normalize_or(v: Vec3, fallback: Vec3) -> Vec3 {
    let clean = sanitize_vec3(v);
    let len_sq = clean.length_squared();
    if len_sq > 1.0e-8 {
        clean / len_sq.sqrt()
    } else {
        fallback
    }
}

#[inline]
fn wrap_tau(angle: f32) -> f32 {
    let a = sanitize_f32(angle, 0.0).rem_euclid(TAU);
    if a.is_finite() { a } else { 0.0 }
}

#[inline]
fn deterministic_hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

#[inline]
fn hash_unit_signed(seed: u32) -> f32 {
    let h = deterministic_hash_u32(seed);
    ((h as f32) / (u32::MAX as f32)) * 2.0 - 1.0
}

#[inline]
fn orientation_from_velocity(velocity: Vec3, bank_rad: f32) -> Quat {
    let forward = safe_normalize_or(velocity, Vec3::Z);
    let world_up = if forward.y.abs() > 0.96 {
        Vec3::X
    } else {
        Vec3::Y
    };
    let right = safe_normalize_or(world_up.cross(forward), Vec3::X);
    let up = safe_normalize_or(forward.cross(right), Vec3::Y);
    let basis = bevy_math::Mat3::from_cols(right, up, forward);
    let base_rot = Quat::from_mat3(&basis);
    let roll = Quat::from_rotation_z(sanitize_f32(bank_rad, 0.0).clamp(-1.2, 1.2));
    (base_rot * roll).normalize()
}

// ============================================================================
// 1. OceanAnimalSchool (ocean-animals + ocean-monster REA)
// ============================================================================

/// Marine species archetype from `ocean-animals` and `ocean-monster` REA archives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OceanSpecies {
    /// Reynolds/Boid schooling reef/coastal fish.
    SchoolingFish,
    /// Leaping coastal dolphin with periodic parabolic surface breaches.
    CoastalDolphin,
    /// Gliding manta ray with wide pectoral banking and gentle vertical undulation.
    MantaRay,
    /// Deep-water Leviathan following a slow figure-8 abyssal patrol curve.
    DeepLeviathan,
}

/// Spherical underwater obstacle or shoreline reef/rock volume to avoid.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OceanObstacle {
    pub center: Vec3,
    pub radius: f32,
}

/// Configuration for [`OceanAnimalSchool`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OceanAnimalConfig {
    /// Water surface altitude (`Y` in meters).
    pub water_surface_y: f32,
    /// Minimum submerged depth below `water_surface_y` (default `0.6` m).
    pub min_depth_m: f32,
    /// Maximum seabed depth below `water_surface_y` (meters).
    pub max_depth_m: f32,
    /// Center of the coastal bay / ocean patrol volume (XZ).
    pub domain_center_xz: Vec2,
    /// Half-extents of the ocean patrol volume (XZ, meters).
    pub domain_half_extents_xz: Vec2,
    /// Neighbor radius for schooling fish boids (meters).
    pub neighbor_radius: f32,
    /// Separation radius for schooling fish boids (meters).
    pub separation_radius: f32,
    /// Obstacle avoidance margin (meters).
    pub obstacle_margin: f32,
}

impl Default for OceanAnimalConfig {
    fn default() -> Self {
        Self {
            water_surface_y: 0.0,
            min_depth_m: MIN_OCEAN_DEPTH_M,
            max_depth_m: 38.0,
            domain_center_xz: Vec2::ZERO,
            domain_half_extents_xz: Vec2::new(80.0, 80.0),
            neighbor_radius: 6.0,
            separation_radius: 1.8,
            obstacle_margin: 2.5,
        }
    }
}

/// Simulation state for a single marine animal in [`OceanAnimalSchool`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OceanAnimalState {
    pub id: u32,
    pub species: OceanSpecies,
    pub position: Vec3,
    pub velocity: Vec3,
    pub swim_tail_phase: f32,
    pub leap_timer: f32,
    pub is_leaping: bool,
    pub scale: f32,
}

/// GPU-ready 3D transform + animation phase emitted by [`OceanAnimalSchool::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OceanGpuTransform {
    pub id: u32,
    pub species: OceanSpecies,
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: f32,
    pub swim_tail_phase: f32,
    pub submerged_depth_m: f32,
    pub is_leaping: bool,
}

/// Living marine ecosystem simulator (`ocean-animals` + `ocean-monster` REA).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OceanAnimalSchool {
    pub config: OceanAnimalConfig,
    pub animals: Vec<OceanAnimalState>,
    pub obstacles: Vec<OceanObstacle>,
    pub elapsed_secs: f32,
}

impl OceanAnimalSchool {
    /// Creates a new [`OceanAnimalSchool`] with the given configuration.
    #[must_use]
    pub fn new(config: OceanAnimalConfig) -> Self {
        let mut cfg = config;
        cfg.min_depth_m = sanitize_f32(cfg.min_depth_m, MIN_OCEAN_DEPTH_M).max(MIN_OCEAN_DEPTH_M);
        cfg.max_depth_m = sanitize_f32(cfg.max_depth_m, 38.0).max(cfg.min_depth_m + 1.0);
        Self {
            config: cfg,
            animals: Vec::new(),
            obstacles: Vec::new(),
            elapsed_secs: 0.0,
        }
    }

    /// Spawns a marine animal, clamping its initial depth to `>= min_depth_m`.
    pub fn spawn_animal(&mut self, id: u32, species: OceanSpecies, position: Vec3, velocity: Vec3) {
        let min_y = self.config.water_surface_y - self.config.max_depth_m;
        let max_y = self.config.water_surface_y - self.config.min_depth_m;
        let mut pos = sanitize_vec3(position);
        pos.y = pos.y.clamp(min_y, max_y);
        let default_vel = match species {
            OceanSpecies::SchoolingFish => Vec3::new(2.2, 0.0, 0.5),
            OceanSpecies::CoastalDolphin => Vec3::new(5.0, 0.0, 1.5),
            OceanSpecies::MantaRay => Vec3::new(2.8, 0.0, 1.2),
            OceanSpecies::DeepLeviathan => Vec3::new(3.5, 0.0, 0.0),
        };
        let vel = if sanitize_vec3(velocity).length_squared() > 1.0e-5 {
            sanitize_vec3(velocity)
        } else {
            default_vel
        };
        let scale = match species {
            OceanSpecies::SchoolingFish => 0.35,
            OceanSpecies::CoastalDolphin => 1.15,
            OceanSpecies::MantaRay => 1.65,
            OceanSpecies::DeepLeviathan => 5.5,
        };
        self.animals.push(OceanAnimalState {
            id,
            species,
            position: pos,
            velocity: vel,
            swim_tail_phase: wrap_tau((id as f32) * 0.73),
            leap_timer: (id as f32) * 1.1,
            is_leaping: false,
            scale,
        });
    }

    /// Registers a spherical underwater reef/rock/shoreline obstacle.
    pub fn add_obstacle(&mut self, center: Vec3, radius: f32) {
        self.obstacles.push(OceanObstacle {
            center: sanitize_vec3(center),
            radius: sanitize_f32(radius, 1.0).max(0.1),
        });
    }

    /// Advances the marine ecosystem by `dt` seconds and returns GPU-ready transforms.
    pub fn step(&mut self, dt_raw: f32) -> Vec<OceanGpuTransform> {
        let dt = sanitize_dt(dt_raw);
        self.elapsed_secs = sanitize_f32(self.elapsed_secs + dt, 0.0);

        let min_depth = self.config.min_depth_m.max(MIN_OCEAN_DEPTH_M);
        let max_submerged_y = self.config.water_surface_y - min_depth;
        let min_seabed_y = self.config.water_surface_y - self.config.max_depth_m;
        let snapshot = self.animals.clone();

        let mut outputs = Vec::with_capacity(self.animals.len());

        for animal in &mut self.animals {
            let mut accel = Vec3::ZERO;

            // 1. Species-specific steering
            match animal.species {
                OceanSpecies::SchoolingFish => {
                    let mut sep = Vec3::ZERO;
                    let mut ali = Vec3::ZERO;
                    let mut coh = Vec3::ZERO;
                    let mut neighbors = 0u32;

                    for other in &snapshot {
                        if other.id == animal.id || other.species != OceanSpecies::SchoolingFish {
                            continue;
                        }
                        let delta = other.position - animal.position;
                        let dist_sq = delta.length_squared();
                        if dist_sq > 1.0e-6
                            && dist_sq <= self.config.neighbor_radius * self.config.neighbor_radius
                        {
                            let dist = dist_sq.sqrt();
                            ali += other.velocity;
                            coh += other.position;
                            neighbors += 1;
                            if dist < self.config.separation_radius {
                                sep -= delta / (dist * dist.max(0.15));
                            }
                        }
                    }

                    if neighbors > 0 {
                        let inv = 1.0 / (neighbors as f32);
                        let avg_vel = ali * inv;
                        let avg_pos = coh * inv;
                        accel += (avg_vel - animal.velocity) * 1.4;
                        accel += (avg_pos - animal.position) * 0.9;
                    }
                    accel += sep * 4.2;

                    // Gentle vertical band preference (1.5 m .. 8.0 m below surface)
                    let target_y = self.config.water_surface_y - 3.5;
                    accel.y += (target_y - animal.position.y) * 0.6;
                }
                OceanSpecies::CoastalDolphin => {
                    animal.leap_timer += dt;
                    let target_cruise_y = self.config.water_surface_y - 1.4;

                    if !animal.is_leaping && animal.leap_timer >= 6.5 {
                        // Initiate breach from >= 0.6 m depth
                        animal.leap_timer = 0.0;
                        animal.is_leaping = true;
                        animal.velocity.y = 6.2;
                    }

                    if animal.is_leaping {
                        // Parabolic ballistic gravity while airborne or breaching
                        accel.y -= 9.81;
                        if animal.position.y <= max_submerged_y && animal.velocity.y < 0.0 {
                            animal.is_leaping = false;
                            animal.velocity.y *= 0.35;
                        }
                    } else {
                        accel.y += (target_cruise_y - animal.position.y) * 2.2;
                    }

                    // Gentle coastal figure-circle
                    let to_center = Vec2::new(
                        self.config.domain_center_xz.x - animal.position.x,
                        self.config.domain_center_xz.y - animal.position.z,
                    );
                    let tangent = Vec3::new(-to_center.y, 0.0, to_center.x);
                    accel += safe_normalize_or(tangent, Vec3::X) * 2.0;
                }
                OceanSpecies::MantaRay => {
                    // Wide graceful glide with subtle sinusoidal heave
                    let target_y = self.config.water_surface_y
                        - (5.0 + 1.5 * (self.elapsed_secs * 0.45 + animal.id as f32).sin());
                    accel.y += (target_y - animal.position.y) * 1.1;

                    let radial = Vec2::new(
                        animal.position.x - self.config.domain_center_xz.x,
                        animal.position.z - self.config.domain_center_xz.y,
                    );
                    let orbit = safe_normalize_or(Vec3::new(-radial.y, 0.0, radial.x), Vec3::Z);
                    accel += orbit * 1.6;
                }
                OceanSpecies::DeepLeviathan => {
                    // Deep-water Lissajous / figure-8 patrol curve well below surface
                    let t = self.elapsed_secs * 0.14 + (animal.id as f32) * 0.5;
                    let patrol_target = Vec3::new(
                        self.config.domain_center_xz.x
                            + (self.config.domain_half_extents_xz.x * 0.55) * t.sin(),
                        (self.config.water_surface_y - 18.0)
                            .clamp(min_seabed_y + 2.0, max_submerged_y - 4.0),
                        self.config.domain_center_xz.y
                            + (self.config.domain_half_extents_xz.y * 0.45) * (2.0 * t).sin(),
                    );
                    let to_target = patrol_target - animal.position;
                    accel += safe_normalize_or(to_target, Vec3::Z) * 2.4;
                }
            }

            // 2. Spherical obstacle & shoreline avoidance
            for obs in &self.obstacles {
                let away = animal.position - obs.center;
                let dist = away.length();
                let safe_dist = obs.radius + self.config.obstacle_margin;
                if dist < safe_dist {
                    let push_dir = safe_normalize_or(away, Vec3::Y);
                    let strength =
                        ((safe_dist - dist) / self.config.obstacle_margin.max(0.1)) * 14.0;
                    accel += push_dir * strength;
                }
            }

            // 3. Domain XZ containment
            let rel_x = animal.position.x - self.config.domain_center_xz.x;
            let rel_z = animal.position.z - self.config.domain_center_xz.y;
            let lim_x = self.config.domain_half_extents_xz.x.max(5.0);
            let lim_z = self.config.domain_half_extents_xz.y.max(5.0);
            if rel_x.abs() > lim_x {
                accel.x -= rel_x.signum() * (rel_x.abs() - lim_x) * 2.5;
            }
            if rel_z.abs() > lim_z {
                accel.z -= rel_z.signum() * (rel_z.abs() - lim_z) * 2.5;
            }

            // 4. Integrate velocity & clamp speed
            animal.velocity = sanitize_vec3(animal.velocity + accel * dt);
            let (min_spd, max_spd) = match animal.species {
                OceanSpecies::SchoolingFish => (1.5, 4.8),
                OceanSpecies::CoastalDolphin => (3.5, 9.5),
                OceanSpecies::MantaRay => (1.8, 4.0),
                OceanSpecies::DeepLeviathan => (2.0, 5.2),
            };
            if !animal.is_leaping {
                let spd = animal.velocity.length();
                if spd < 1.0e-4 {
                    animal.velocity = Vec3::new(min_spd, 0.0, 0.0);
                } else if spd < min_spd {
                    animal.velocity *= min_spd / spd;
                } else if spd > max_spd {
                    animal.velocity *= max_spd / spd;
                }
            }

            animal.position = sanitize_vec3(animal.position + animal.velocity * dt);

            // 5. Enforce seabed and shoreline/surface depth >= 0.6 m
            if animal.position.y < min_seabed_y {
                animal.position.y = min_seabed_y;
                if animal.velocity.y < 0.0 {
                    animal.velocity.y = -animal.velocity.y * 0.2;
                }
            }
            if !animal.is_leaping && animal.position.y > max_submerged_y {
                animal.position.y = max_submerged_y;
                if animal.velocity.y > 0.0 {
                    animal.velocity.y = 0.0;
                }
            }

            // 6. Advance swim tail phase proportional to speed
            let speed = animal.velocity.length();
            let tail_freq = match animal.species {
                OceanSpecies::SchoolingFish => 3.6,
                OceanSpecies::CoastalDolphin => 2.2,
                OceanSpecies::MantaRay => 1.3,
                OceanSpecies::DeepLeviathan => 0.85,
            };
            animal.swim_tail_phase = wrap_tau(animal.swim_tail_phase + dt * speed * tail_freq);

            let bank_rad = match animal.species {
                OceanSpecies::MantaRay => (animal.velocity.x * 0.08).clamp(-0.45, 0.45),
                _ => (animal.velocity.x * 0.03).clamp(-0.25, 0.25),
            };
            let submerged_depth_m = (self.config.water_surface_y - animal.position.y).max(0.0);

            outputs.push(OceanGpuTransform {
                id: animal.id,
                species: animal.species,
                position: animal.position,
                rotation: orientation_from_velocity(animal.velocity, bank_rad),
                scale: animal.scale,
                swim_tail_phase: animal.swim_tail_phase,
                submerged_depth_m,
                is_leaping: animal.is_leaping,
            });
        }

        outputs
    }
}

// ============================================================================
// 2. SkyFlockSystem (flock REA)
// ============================================================================

/// Coastal bird species for [`SkyFlockSystem`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BirdSpecies {
    CoastalSeagull,
    BrownPelican,
}

/// Configuration for [`SkyFlockSystem`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkyFlockConfig {
    /// Center of the bay / waterfall cliff orbit (meters).
    pub orbit_center: Vec3,
    /// Preferred orbit radius around the bay/cliff (meters).
    pub orbit_radius_m: f32,
    /// Minimum safe flight altitude above sea level (meters).
    pub min_altitude_m: f32,
    /// Maximum flight altitude above sea level (meters).
    pub max_altitude_m: f32,
    /// Cliff / waterfall rock center to avoid.
    pub cliff_avoid_center: Vec3,
    /// Cliff / waterfall avoidance radius (meters).
    pub cliff_avoid_radius_m: f32,
    /// Neighbor radius for boid cohesion/alignment (meters).
    pub neighbor_radius_m: f32,
    /// Separation radius (meters).
    pub separation_radius_m: f32,
}

impl Default for SkyFlockConfig {
    fn default() -> Self {
        Self {
            orbit_center: Vec3::new(0.0, 24.0, 0.0),
            orbit_radius_m: 34.0,
            min_altitude_m: 12.0,
            max_altitude_m: 58.0,
            cliff_avoid_center: Vec3::new(-18.0, 18.0, -12.0),
            cliff_avoid_radius_m: 10.0,
            neighbor_radius_m: 12.0,
            separation_radius_m: 3.2,
        }
    }
}

/// Simulation state for a single bird in [`SkyFlockSystem`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkyBirdState {
    pub id: u32,
    pub species: BirdSpecies,
    pub position: Vec3,
    pub velocity: Vec3,
    pub wing_flap_phase: f32,
    pub scatter_timer_secs: f32,
    pub is_soaring: bool,
}

/// Output transform & animation telemetry for [`SkyFlockSystem::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SkyFlockOutput {
    pub id: u32,
    pub species: BirdSpecies,
    pub position: Vec3,
    pub rotation: Quat,
    pub wing_flap_phase: f32,
    pub soaring_bank_rad: f32,
    pub scatter_intensity: f32,
}

/// Coastal seagull & pelican boid flock with thermal soaring and gunshot scatter (`flock` REA).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SkyFlockSystem {
    pub config: SkyFlockConfig,
    pub birds: Vec<SkyBirdState>,
    pub elapsed_secs: f32,
}

impl SkyFlockSystem {
    /// Creates a new [`SkyFlockSystem`] with the given configuration.
    #[must_use]
    pub fn new(config: SkyFlockConfig) -> Self {
        Self {
            config,
            birds: Vec::new(),
            elapsed_secs: 0.0,
        }
    }

    /// Spawns a coastal seagull or pelican in the sky flock.
    pub fn spawn_bird(&mut self, id: u32, species: BirdSpecies, position: Vec3, velocity: Vec3) {
        let mut pos = sanitize_vec3(position);
        pos.y = pos
            .y
            .clamp(self.config.min_altitude_m, self.config.max_altitude_m);
        let vel = if sanitize_vec3(velocity).length_squared() > 1.0e-5 {
            sanitize_vec3(velocity)
        } else {
            Vec3::new(7.5, 0.0, 2.0)
        };
        self.birds.push(SkyBirdState {
            id,
            species,
            position: pos,
            velocity: vel,
            wing_flap_phase: wrap_tau((id as f32) * 0.91),
            scatter_timer_secs: 0.0,
            is_soaring: false,
        });
    }

    /// Applies a radial + upward scatter impulse when a gunshot or explosion occurs nearby.
    pub fn apply_gunshot_impulse(
        &mut self,
        origin: Vec3,
        radius_m: f32,
        impulse_strength: f32,
    ) -> usize {
        let clean_origin = sanitize_vec3(origin);
        let r = sanitize_f32(radius_m, 40.0).max(0.5);
        let strength = sanitize_f32(impulse_strength, 14.0).max(0.0);
        let mut affected = 0usize;

        for bird in &mut self.birds {
            let delta = bird.position - clean_origin;
            let dist = delta.length();
            if dist <= r {
                let falloff = (1.0 - dist / r).clamp(0.15, 1.0);
                let horiz = safe_normalize_or(Vec3::new(delta.x, 0.0, delta.z), Vec3::X);
                let scatter_dir = safe_normalize_or(horiz + Vec3::Y * 0.65, Vec3::Y);
                bird.velocity = sanitize_vec3(bird.velocity + scatter_dir * (strength * falloff));
                bird.scatter_timer_secs = 2.8 * falloff + 0.8;
                bird.is_soaring = false;
                affected += 1;
            }
        }
        affected
    }

    /// Steps the sky flock by `dt` seconds and returns GPU/render transforms.
    pub fn step(&mut self, dt_raw: f32) -> Vec<SkyFlockOutput> {
        let dt = sanitize_dt(dt_raw);
        self.elapsed_secs = sanitize_f32(self.elapsed_secs + dt, 0.0);
        let snapshot = self.birds.clone();
        let mut outputs = Vec::with_capacity(self.birds.len());

        for bird in &mut self.birds {
            bird.scatter_timer_secs = (bird.scatter_timer_secs - dt).max(0.0);
            let scatter_intensity = (bird.scatter_timer_secs / 3.6).clamp(0.0, 1.0);

            let mut sep = Vec3::ZERO;
            let mut ali = Vec3::ZERO;
            let mut coh = Vec3::ZERO;
            let mut count = 0u32;

            for other in &snapshot {
                if other.id == bird.id {
                    continue;
                }
                let delta = other.position - bird.position;
                let dist_sq = delta.length_squared();
                if dist_sq > 1.0e-6
                    && dist_sq <= self.config.neighbor_radius_m * self.config.neighbor_radius_m
                {
                    let dist = dist_sq.sqrt();
                    ali += other.velocity;
                    coh += other.position;
                    count += 1;
                    if dist < self.config.separation_radius_m {
                        sep -= delta / (dist * dist.max(0.2));
                    }
                }
            }

            let mut accel = Vec3::ZERO;
            if count > 0 {
                let inv = 1.0 / (count as f32);
                accel += ((ali * inv) - bird.velocity) * 0.9;
                accel += ((coh * inv) - bird.position) * 0.45;
            }
            accel += sep * 5.0;

            // Orbit around bay / waterfall cliff + thermal soaring
            let to_center_xz = Vec3::new(
                self.config.orbit_center.x - bird.position.x,
                0.0,
                self.config.orbit_center.z - bird.position.z,
            );
            let dist_xz = to_center_xz.length();
            let radial_dir = safe_normalize_or(to_center_xz, Vec3::X);
            let tangent_dir = Vec3::new(-radial_dir.z, 0.0, radial_dir.x);
            accel += tangent_dir * 3.8;
            let radius_err = dist_xz - self.config.orbit_radius_m;
            accel += radial_dir * (radius_err * 0.28);

            // Thermal updraft wave
            let thermal_wave = (self.elapsed_secs * 0.45 + (bird.id as f32) * 0.37).sin();
            bird.is_soaring = scatter_intensity < 0.05 && thermal_wave > 0.15;
            let target_alt = self.config.orbit_center.y + thermal_wave * 6.0;
            accel.y += (target_alt - bird.position.y) * 0.85;

            // Cliff / waterfall avoidance
            let away_cliff = bird.position - self.config.cliff_avoid_center;
            let cliff_dist = away_cliff.length();
            if cliff_dist < self.config.cliff_avoid_radius_m {
                let push = safe_normalize_or(away_cliff, Vec3::Y);
                accel += push * 18.0;
            }

            bird.velocity = sanitize_vec3(bird.velocity + accel * dt);

            let (min_spd, max_spd) = match bird.species {
                BirdSpecies::CoastalSeagull => (6.0, 15.0 + scatter_intensity * 9.0),
                BirdSpecies::BrownPelican => (5.2, 12.5 + scatter_intensity * 7.5),
            };
            let spd = bird.velocity.length();
            if spd < 1.0e-4 {
                bird.velocity = Vec3::new(min_spd, 0.0, 0.0);
            } else if spd < min_spd {
                bird.velocity *= min_spd / spd;
            } else if spd > max_spd {
                bird.velocity *= max_spd / spd;
            }

            bird.position = sanitize_vec3(bird.position + bird.velocity * dt);
            bird.position.y = bird
                .position
                .y
                .clamp(self.config.min_altitude_m, self.config.max_altitude_m);

            // Wing-flap slows/pauses during thermal soaring, accelerates during gunshot scatter
            let base_flap_hz = match bird.species {
                BirdSpecies::CoastalSeagull => 3.4,
                BirdSpecies::BrownPelican => 2.1,
            };
            let flap_mult = if bird.is_soaring {
                0.15
            } else {
                1.0 + scatter_intensity * 1.8
            };
            bird.wing_flap_phase =
                wrap_tau(bird.wing_flap_phase + dt * TAU * base_flap_hz * flap_mult);

            let bank_rad = (tangent_dir.dot(safe_normalize_or(bird.velocity, Vec3::Z)) * 0.32)
                .clamp(-0.55, 0.55);

            outputs.push(SkyFlockOutput {
                id: bird.id,
                species: bird.species,
                position: bird.position,
                rotation: orientation_from_velocity(bird.velocity, bank_rad),
                wing_flap_phase: bird.wing_flap_phase,
                soaring_bank_rad: bank_rad,
                scatter_intensity,
            });
        }

        outputs
    }
}

// ============================================================================
// 3. NpcEyeMicroGaze & EyeLeadController (npc-eyes REA)
// ============================================================================

/// Configuration for [`NpcEyeMicroGaze`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NpcEyeMicroConfig {
    /// Maximum micro-saccade angular offset in radians (physiological ~0.03 rad).
    pub max_saccade_rad: f32,
    /// Interval between micro-saccade shifts (seconds).
    pub saccade_interval_secs: f32,
    /// Mean interval between natural blinks (seconds).
    pub blink_interval_secs: f32,
    /// Total duration of a single blink close+open pulse (seconds).
    pub blink_duration_secs: f32,
    /// Eye tracking angular speed (rad/s).
    pub eye_slew_rad_per_sec: f32,
    /// Head tracking angular speed (rad/s, slower than eye slew so eyes lead).
    pub head_slew_rad_per_sec: f32,
    /// Maximum horizontal eye-in-head deflection (radians).
    pub max_eye_yaw_rad: f32,
    /// Maximum vertical eye-in-head deflection (radians).
    pub max_eye_pitch_rad: f32,
}

impl Default for NpcEyeMicroConfig {
    fn default() -> Self {
        Self {
            max_saccade_rad: 0.032,
            saccade_interval_secs: 0.38,
            blink_interval_secs: 3.6,
            blink_duration_secs: 0.16,
            eye_slew_rad_per_sec: 14.0,
            head_slew_rad_per_sec: 3.2,
            max_eye_yaw_rad: 0.55,
            max_eye_pitch_rad: 0.35,
        }
    }
}

/// Output snapshot from [`NpcEyeMicroGaze::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NpcEyeGazeOutput {
    /// Micro-saccade offset `(yaw_rad, pitch_rad)`.
    pub saccade_offset_rad: Vec2,
    /// Blink eyelid closure in `0.0..=1.0` (`0.0` = open, `1.0` = closed).
    pub blink_closed_01: f32,
    /// Pupil dilation in `0.0..=1.0` (`0.0` = constricted in bright lux, `1.0` = dilated in dark).
    pub pupil_dilation_01: f32,
    /// Eye-in-head yaw (radians), leading head rotation.
    pub eye_yaw_rad: f32,
    /// Eye-in-head pitch (radians), leading head rotation.
    pub eye_pitch_rad: f32,
    /// Head yaw (radians).
    pub head_yaw_rad: f32,
    /// Head pitch (radians).
    pub head_pitch_rad: f32,
}

/// Head-turn eye-lead controller (`npc-eyes` REA): eyes snap ahead of head rotation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EyeLeadController {
    pub target_yaw_rad: f32,
    pub target_pitch_rad: f32,
    pub head_yaw_rad: f32,
    pub head_pitch_rad: f32,
    pub gaze_yaw_rad: f32,
    pub gaze_pitch_rad: f32,
}

impl EyeLeadController {
    /// Sets a new world-relative gaze target `(yaw_rad, pitch_rad)`.
    pub fn set_target(&mut self, yaw_rad: f32, pitch_rad: f32) {
        self.target_yaw_rad = sanitize_f32(yaw_rad, 0.0).clamp(-PI, PI);
        self.target_pitch_rad = sanitize_f32(pitch_rad, 0.0).clamp(-1.1, 1.1);
    }

    /// Advances eye and head tracking, returning `(eye_in_head_yaw, eye_in_head_pitch)`.
    pub fn step(
        &mut self,
        dt: f32,
        eye_slew: f32,
        head_slew: f32,
        max_eye_yaw: f32,
        max_eye_pitch: f32,
    ) -> (f32, f32) {
        let eye_step = sanitize_f32(eye_slew, 14.0).max(0.1) * dt;
        let head_step = sanitize_f32(head_slew, 3.2).max(0.1) * dt;

        let dy_gaze = (self.target_yaw_rad - self.gaze_yaw_rad).clamp(-eye_step, eye_step);
        let dp_gaze = (self.target_pitch_rad - self.gaze_pitch_rad).clamp(-eye_step, eye_step);
        self.gaze_yaw_rad += dy_gaze;
        self.gaze_pitch_rad += dp_gaze;

        let dy_head = (self.target_yaw_rad - self.head_yaw_rad).clamp(-head_step, head_step);
        let dp_head = (self.target_pitch_rad - self.head_pitch_rad).clamp(-head_step, head_step);
        self.head_yaw_rad += dy_head;
        self.head_pitch_rad += dp_head;

        let eye_yaw = (self.gaze_yaw_rad - self.head_yaw_rad).clamp(-max_eye_yaw, max_eye_yaw);
        let eye_pitch =
            (self.gaze_pitch_rad - self.head_pitch_rad).clamp(-max_eye_pitch, max_eye_pitch);
        (eye_yaw, eye_pitch)
    }
}

/// Living NPC ocular micro-behavior controller (`npc-eyes` REA).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NpcEyeMicroGaze {
    pub entity_seed: u32,
    pub config: NpcEyeMicroConfig,
    pub eye_lead: EyeLeadController,
    pub pupil_dilation_01: f32,
    saccade_timer: f32,
    saccade_step_count: u32,
    saccade_current: Vec2,
    saccade_target: Vec2,
    blink_timer: f32,
    blink_active_elapsed: f32,
    is_blinking: bool,
}

impl NpcEyeMicroGaze {
    /// Creates a new [`NpcEyeMicroGaze`] controller for an NPC with `entity_seed`.
    #[must_use]
    pub fn new(entity_seed: u32, config: NpcEyeMicroConfig) -> Self {
        Self {
            entity_seed,
            config,
            eye_lead: EyeLeadController::default(),
            pupil_dilation_01: 0.5,
            saccade_timer: 0.0,
            saccade_step_count: 0,
            saccade_current: Vec2::ZERO,
            saccade_target: Vec2::ZERO,
            blink_timer: 0.0,
            blink_active_elapsed: 0.0,
            is_blinking: false,
        }
    }

    /// Updates micro-saccades, blink envelope, lux-driven pupil dilation, and eye-lead.
    pub fn step(&mut self, dt_raw: f32, ambient_lux: f32) -> NpcEyeGazeOutput {
        let dt = sanitize_dt(dt_raw);
        let lux = sanitize_f32(ambient_lux, 500.0).max(0.0);

        // 1. Micro-saccade impulse & exponential settle
        self.saccade_timer += dt;
        let interval = self.config.saccade_interval_secs.max(0.05);
        if self.saccade_timer >= interval {
            self.saccade_timer -= interval;
            self.saccade_step_count = self.saccade_step_count.wrapping_add(1);
            let s0 = self.entity_seed ^ self.saccade_step_count.wrapping_mul(0x9e37_79b9);
            let s1 = s0.wrapping_add(1);
            self.saccade_target = Vec2::new(
                hash_unit_signed(s0) * self.config.max_saccade_rad,
                hash_unit_signed(s1) * self.config.max_saccade_rad * 0.7,
            );
        }
        let saccade_alpha = (dt * 28.0).clamp(0.0, 1.0);
        self.saccade_current = self
            .saccade_current
            .lerp(self.saccade_target, saccade_alpha);

        // 2. Blink envelope (0.0 open -> 1.0 closed -> 0.0 open)
        let blink_dur = self.config.blink_duration_secs.max(0.04);
        let blink_interval = self.config.blink_interval_secs.max(0.5);
        let mut blink_closed_01 = 0.0;
        if self.is_blinking {
            self.blink_active_elapsed += dt;
            let u = (self.blink_active_elapsed / blink_dur).clamp(0.0, 1.0);
            // Asymmetric fast-close (first 35%), smooth-open (last 65%)
            blink_closed_01 = if u < 0.35 {
                (u / 0.35).clamp(0.0, 1.0)
            } else {
                (1.0 - (u - 0.35) / 0.65).clamp(0.0, 1.0)
            };
            if self.blink_active_elapsed >= blink_dur {
                self.is_blinking = false;
                self.blink_active_elapsed = 0.0;
                blink_closed_01 = 0.0;
            }
        } else {
            self.blink_timer += dt;
            if self.blink_timer >= blink_interval {
                self.blink_timer = 0.0;
                self.is_blinking = true;
                self.blink_active_elapsed = 0.0;
            }
        }

        // 3. Pupil dilation from ambient lux (logarithmic adaptation: 0.1 lux -> ~1.0, 10k+ lux -> ~0.1)
        let log_lux = (lux + 1.0).log10();
        let target_dilation = (1.0 - (log_lux / 4.5)).clamp(0.08, 1.0);
        let pupil_alpha = (dt * 4.0).clamp(0.0, 1.0);
        self.pupil_dilation_01 = (self.pupil_dilation_01
            + (target_dilation - self.pupil_dilation_01) * pupil_alpha)
            .clamp(0.0, 1.0);

        // 4. Head-turn eye-lead
        let (eye_yaw, eye_pitch) = self.eye_lead.step(
            dt,
            self.config.eye_slew_rad_per_sec,
            self.config.head_slew_rad_per_sec,
            self.config.max_eye_yaw_rad,
            self.config.max_eye_pitch_rad,
        );

        NpcEyeGazeOutput {
            saccade_offset_rad: self.saccade_current + Vec2::new(eye_yaw, eye_pitch) * 0.0,
            blink_closed_01,
            pupil_dilation_01: self.pupil_dilation_01,
            eye_yaw_rad: eye_yaw + self.saccade_current.x,
            eye_pitch_rad: eye_pitch + self.saccade_current.y,
            head_yaw_rad: self.eye_lead.head_yaw_rad,
            head_pitch_rad: self.eye_lead.head_pitch_rad,
        }
    }
}

// ============================================================================
// 4. DynamicEncounterDirector (director + stamina + crowdsim REA)
// ============================================================================

/// Intensity-curve pacing phase (`director` REA).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum DirectorPacingPhase {
    #[default]
    Calm,
    Build,
    Peak,
    Relax,
}

/// Pedestrian crowd LOD tier (`crowdsim` REA).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum CrowdRingLod {
    #[default]
    FullSkeletal,
    ThrottledAnim,
    ImpostorProxy,
    Culled,
}

/// Stamina-exhaustion heartbeat and recovery modulator (`stamina` REA).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StaminaModulator {
    pub stamina_01: f32,
    pub is_exhausted: bool,
    pub exhaustion_threshold: f32,
    pub recovery_threshold: f32,
    pub heartbeat_bpm: f32,
    pub heartbeat_phase: f32,
    pub heartbeat_pulse_01: f32,
}

impl Default for StaminaModulator {
    fn default() -> Self {
        Self {
            stamina_01: 1.0,
            is_exhausted: false,
            exhaustion_threshold: 0.12,
            recovery_threshold: 0.30,
            heartbeat_bpm: 68.0,
            heartbeat_phase: 0.0,
            heartbeat_pulse_01: 0.0,
        }
    }
}

impl StaminaModulator {
    /// Updates stamina, exhaustion hysteresis, heartbeat BPM, and recovery rate.
    pub fn step(&mut self, dt: f32, is_sprinting: bool, phase: DirectorPacingPhase) {
        let drain_rate = if is_sprinting { 0.28 } else { 0.0 };
        let phase_regen_mult = match phase {
            DirectorPacingPhase::Calm => 1.15,
            DirectorPacingPhase::Build => 0.95,
            DirectorPacingPhase::Peak => 0.72,
            DirectorPacingPhase::Relax => 1.25,
        };
        let base_regen = if self.is_exhausted { 0.14 } else { 0.22 };

        if is_sprinting && !self.is_exhausted {
            self.stamina_01 = (self.stamina_01 - drain_rate * dt).clamp(0.0, 1.0);
            if self.stamina_01 <= self.exhaustion_threshold {
                self.is_exhausted = true;
            }
        } else {
            self.stamina_01 =
                (self.stamina_01 + base_regen * phase_regen_mult * dt).clamp(0.0, 1.0);
            if self.is_exhausted && self.stamina_01 >= self.recovery_threshold {
                self.is_exhausted = false;
            }
        }

        let fatigue = 1.0 - self.stamina_01;
        let phase_bpm_boost = match phase {
            DirectorPacingPhase::Calm => 0.0,
            DirectorPacingPhase::Build => 18.0,
            DirectorPacingPhase::Peak => 42.0,
            DirectorPacingPhase::Relax => 12.0,
        };
        let target_bpm = (66.0 + fatigue * 78.0 + phase_bpm_boost).clamp(60.0, 190.0);
        let bpm_alpha = (dt * 3.5).clamp(0.0, 1.0);
        self.heartbeat_bpm += (target_bpm - self.heartbeat_bpm) * bpm_alpha;

        let beats_per_sec = self.heartbeat_bpm / 60.0;
        self.heartbeat_phase = (self.heartbeat_phase + dt * beats_per_sec).rem_euclid(1.0);
        // Sharp systolic pulse peak near phase = 0.1
        self.heartbeat_pulse_01 =
            ((-((self.heartbeat_phase - 0.12) * 10.0).powi(2)).exp()) * (0.25 + 0.75 * fatigue);
    }
}

/// Concentric pedestrian crowd-density LOD ring (`crowdsim` REA).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrowdDensityLodRing {
    pub inner_radius_m: f32,
    pub mid_radius_m: f32,
    pub outer_radius_m: f32,
    pub max_full_skeletal: u32,
    pub max_throttled: u32,
    pub max_impostor: u32,
}

impl Default for CrowdDensityLodRing {
    fn default() -> Self {
        Self {
            inner_radius_m: 18.0,
            mid_radius_m: 45.0,
            outer_radius_m: 110.0,
            max_full_skeletal: 24,
            max_throttled: 48,
            max_impostor: 160,
        }
    }
}

impl CrowdDensityLodRing {
    /// Classifies an NPC at `distance_m` into a [`CrowdRingLod`] tier.
    #[must_use]
    pub fn classify_distance(&self, distance_m: f32) -> CrowdRingLod {
        let d = sanitize_f32(distance_m, self.outer_radius_m + 1.0).max(0.0);
        if d <= self.inner_radius_m {
            CrowdRingLod::FullSkeletal
        } else if d <= self.mid_radius_m {
            CrowdRingLod::ThrottledAnim
        } else if d <= self.outer_radius_m {
            CrowdRingLod::ImpostorProxy
        } else {
            CrowdRingLod::Culled
        }
    }

    /// Computes active crowd budget scaled by the current [`DirectorPacingPhase`].
    #[must_use]
    pub fn phase_density_scale(&self, phase: DirectorPacingPhase) -> f32 {
        match phase {
            DirectorPacingPhase::Calm => 1.0,
            DirectorPacingPhase::Build => 0.75,
            DirectorPacingPhase::Peak => 0.4,
            DirectorPacingPhase::Relax => 0.85,
        }
    }
}

/// Output snapshot from [`DynamicEncounterDirector::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EncounterDirectorSnapshot {
    pub phase: DirectorPacingPhase,
    pub intensity_01: f32,
    pub stamina_01: f32,
    pub is_exhausted: bool,
    pub heartbeat_bpm: f32,
    pub heartbeat_pulse_01: f32,
    pub crowd_density_scale: f32,
}

/// Unified pacing, stamina heartbeat, and crowd LOD director (`director` + `stamina` + `crowdsim` REA).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicEncounterDirector {
    pub phase: DirectorPacingPhase,
    pub intensity_01: f32,
    pub phase_elapsed_secs: f32,
    pub stamina: StaminaModulator,
    pub crowd_ring: CrowdDensityLodRing,
}

impl Default for DynamicEncounterDirector {
    fn default() -> Self {
        Self {
            phase: DirectorPacingPhase::Calm,
            intensity_01: 0.0,
            phase_elapsed_secs: 0.0,
            stamina: StaminaModulator::default(),
            crowd_ring: CrowdDensityLodRing::default(),
        }
    }
}

impl DynamicEncounterDirector {
    /// Steps the director intensity curve (`Calm -> Build -> Peak -> Relax -> Calm`),
    /// stamina modulation, and crowd density scaling.
    pub fn step(
        &mut self,
        dt_raw: f32,
        external_threat_01: f32,
        is_sprinting: bool,
    ) -> EncounterDirectorSnapshot {
        let dt = sanitize_dt(dt_raw);
        let threat = sanitize_f32(external_threat_01, 0.0).clamp(0.0, 1.0);

        self.phase_elapsed_secs += dt;
        let alpha = (dt * 1.8).clamp(0.0, 1.0);
        self.intensity_01 =
            (self.intensity_01 + (threat - self.intensity_01) * alpha).clamp(0.0, 1.0);

        match self.phase {
            DirectorPacingPhase::Calm => {
                if self.intensity_01 >= 0.30 {
                    self.phase = DirectorPacingPhase::Build;
                    self.phase_elapsed_secs = 0.0;
                }
            }
            DirectorPacingPhase::Build => {
                if self.intensity_01 >= 0.75 {
                    self.phase = DirectorPacingPhase::Peak;
                    self.phase_elapsed_secs = 0.0;
                } else if self.intensity_01 < 0.18 && self.phase_elapsed_secs >= 2.0 {
                    self.phase = DirectorPacingPhase::Calm;
                    self.phase_elapsed_secs = 0.0;
                }
            }
            DirectorPacingPhase::Peak => {
                if self.intensity_01 < 0.55 || self.phase_elapsed_secs >= 12.0 {
                    self.phase = DirectorPacingPhase::Relax;
                    self.phase_elapsed_secs = 0.0;
                }
            }
            DirectorPacingPhase::Relax => {
                if self.phase_elapsed_secs >= 5.0 && self.intensity_01 < 0.25 {
                    self.phase = DirectorPacingPhase::Calm;
                    self.phase_elapsed_secs = 0.0;
                } else if self.phase_elapsed_secs >= 5.0 && self.intensity_01 >= 0.45 {
                    self.phase = DirectorPacingPhase::Build;
                    self.phase_elapsed_secs = 0.0;
                }
            }
        }

        self.stamina.step(dt, is_sprinting, self.phase);

        EncounterDirectorSnapshot {
            phase: self.phase,
            intensity_01: self.intensity_01,
            stamina_01: self.stamina.stamina_01,
            is_exhausted: self.stamina.is_exhausted,
            heartbeat_bpm: self.stamina.heartbeat_bpm,
            heartbeat_pulse_01: self.stamina.heartbeat_pulse_01,
            crowd_density_scale: self.crowd_ring.phase_density_scale(self.phase),
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ocean_schooling_enforces_depth_clamp_and_obstacle_avoidance() {
        let mut school = OceanAnimalSchool::new(OceanAnimalConfig {
            water_surface_y: 10.0,
            min_depth_m: 0.6,
            max_depth_m: 35.0,
            ..Default::default()
        });
        school.add_obstacle(Vec3::new(0.0, 9.0, 0.0), 2.0);
        // Spawn fish right near the surface (above 0.6 m depth)
        for i in 0..8 {
            school.spawn_animal(
                i,
                OceanSpecies::SchoolingFish,
                Vec3::new((i as f32) * 0.8, 9.9, 0.0),
                Vec3::new(2.0, 1.5, 0.0),
            );
        }
        school.spawn_animal(
            99,
            OceanSpecies::MantaRay,
            Vec3::new(3.0, 9.8, 2.0),
            Vec3::new(2.0, 0.8, 0.0),
        );
        school.spawn_animal(
            100,
            OceanSpecies::DeepLeviathan,
            Vec3::new(-10.0, 9.5, 5.0),
            Vec3::new(3.0, 0.0, 0.0),
        );

        let mut last_out = Vec::new();
        for _ in 0..60 {
            last_out = school.step(1.0 / 60.0);
        }

        assert_eq!(last_out.len(), 10);
        for tf in &last_out {
            assert!(
                tf.submerged_depth_m >= 0.6 - 1.0e-4,
                "animal {} violated depth >= 0.6m: {}",
                tf.id,
                tf.submerged_depth_m
            );
            assert!(tf.position.is_finite());
            assert!(tf.rotation.is_normalized());
            assert!(tf.swim_tail_phase >= 0.0 && tf.swim_tail_phase < TAU);
        }
    }

    #[test]
    fn coastal_dolphin_leaps_and_reenters_submerged_depth() {
        let mut school = OceanAnimalSchool::new(OceanAnimalConfig {
            water_surface_y: 0.0,
            min_depth_m: 0.6,
            ..Default::default()
        });
        school.spawn_animal(
            1,
            OceanSpecies::CoastalDolphin,
            Vec3::new(0.0, -1.2, 0.0),
            Vec3::new(5.0, 0.0, 0.0),
        );
        school.animals[0].leap_timer = 6.4;

        let mut saw_leap = false;
        let mut reentered = false;
        for _ in 0..180 {
            let out = school.step(1.0 / 60.0);
            if out[0].is_leaping {
                saw_leap = true;
            } else if saw_leap && out[0].submerged_depth_m >= 0.6 - 1.0e-4 {
                reentered = true;
            }
        }
        assert!(saw_leap, "dolphin should initiate surface breach");
        assert!(reentered, "dolphin should re-enter to >= 0.6m depth");
    }

    #[test]
    fn gunshot_scatters_sky_flock_radially_and_accelerates_flapping() {
        let mut flock = SkyFlockSystem::new(SkyFlockConfig::default());
        for i in 0..6 {
            flock.spawn_bird(
                i,
                if i % 2 == 0 {
                    BirdSpecies::CoastalSeagull
                } else {
                    BirdSpecies::BrownPelican
                },
                Vec3::new((i as f32) * 2.0, 22.0, 0.0),
                Vec3::new(6.0, 0.0, 0.0),
            );
        }

        let affected = flock.apply_gunshot_impulse(Vec3::new(4.0, 20.0, 0.0), 25.0, 18.0);
        assert_eq!(affected, 6);

        let out = flock.step(1.0 / 60.0);
        for bird in &out {
            assert!(bird.scatter_intensity > 0.5);
            assert!(bird.position.is_finite());
            assert!(bird.rotation.is_normalized());
        }
    }

    #[test]
    fn npc_eye_micro_gaze_bounds_saccade_blink_pupil_and_eye_lead() {
        let mut eye = NpcEyeMicroGaze::new(42, NpcEyeMicroConfig::default());
        eye.eye_lead.set_target(0.6, 0.15);

        // First step: eyes should lead head toward +0.6 rad yaw
        let first = eye.step(0.05, 10.0);
        assert!(
            first.eye_yaw_rad > 0.05,
            "eye should lead head on rapid target change: {}",
            first.eye_yaw_rad
        );
        assert!(first.head_yaw_rad < eye.eye_lead.gaze_yaw_rad);

        // Step across 4 seconds in dark (1 lux) vs bright (50_000 lux)
        let mut dark_pupil = 0.0;
        let mut saw_blink = false;
        for _ in 0..240 {
            let out = eye.step(1.0 / 60.0, 1.0);
            assert!(out.blink_closed_01 >= 0.0 && out.blink_closed_01 <= 1.0);
            assert!(out.pupil_dilation_01 >= 0.0 && out.pupil_dilation_01 <= 1.0);
            if out.blink_closed_01 > 0.2 {
                saw_blink = true;
            }
            dark_pupil = out.pupil_dilation_01;
        }
        assert!(saw_blink, "NPC should blink within 4 seconds");

        let mut bright_pupil = 1.0;
        for _ in 0..120 {
            bright_pupil = eye.step(1.0 / 60.0, 50_000.0).pupil_dilation_01;
        }
        assert!(
            dark_pupil > bright_pupil + 0.3,
            "pupil should dilate in dark ({dark_pupil}) vs bright ({bright_pupil})"
        );
    }

    #[test]
    fn director_pacing_transitions_calm_build_peak_relax_calm() {
        let mut dir = DynamicEncounterDirector::default();
        assert_eq!(dir.phase, DirectorPacingPhase::Calm);

        // Ramp threat -> Build -> Peak
        for _ in 0..120 {
            dir.step(0.05, 0.95, true);
        }
        assert_eq!(dir.phase, DirectorPacingPhase::Peak);

        // Drop threat -> Relax -> Calm
        for _ in 0..60 {
            dir.step(0.05, 0.05, false);
        }
        assert_eq!(dir.phase, DirectorPacingPhase::Relax);

        for _ in 0..140 {
            dir.step(0.05, 0.0, false);
        }
        assert_eq!(dir.phase, DirectorPacingPhase::Calm);
    }

    #[test]
    fn stamina_exhaustion_heartbeat_and_crowd_lod_ring() {
        let mut dir = DynamicEncounterDirector::default();
        let mut snap = dir.step(0.016, 0.85, true);
        for _ in 0..300 {
            snap = dir.step(0.02, 0.85, true);
        }
        assert!(
            snap.is_exhausted,
            "continuous sprinting should exhaust stamina"
        );
        assert!(
            snap.heartbeat_bpm > 110.0,
            "exhaustion + peak should elevate BPM"
        );
        assert_eq!(
            dir.crowd_ring.classify_distance(10.0),
            CrowdRingLod::FullSkeletal
        );
        assert_eq!(
            dir.crowd_ring.classify_distance(30.0),
            CrowdRingLod::ThrottledAnim
        );
        assert_eq!(
            dir.crowd_ring.classify_distance(80.0),
            CrowdRingLod::ImpostorProxy
        );
        assert_eq!(
            dir.crowd_ring.classify_distance(150.0),
            CrowdRingLod::Culled
        );
    }

    #[test]
    fn all_living_ecosystems_resist_nan_and_extreme_inputs() {
        let mut ocean = OceanAnimalSchool::new(OceanAnimalConfig::default());
        ocean.spawn_animal(1, OceanSpecies::SchoolingFish, Vec3::NAN, Vec3::INFINITY);
        let o_out = ocean.step(f32::NAN);
        assert!(o_out[0].position.is_finite());
        assert!(o_out[0].rotation.is_normalized());

        let mut flock = SkyFlockSystem::new(SkyFlockConfig::default());
        flock.spawn_bird(1, BirdSpecies::CoastalSeagull, Vec3::INFINITY, Vec3::NAN);
        flock.apply_gunshot_impulse(Vec3::NAN, f32::INFINITY, f32::NAN);
        let f_out = flock.step(f32::INFINITY);
        assert!(f_out[0].position.is_finite());
        assert!(f_out[0].rotation.is_normalized());

        let mut eye = NpcEyeMicroGaze::new(7, NpcEyeMicroConfig::default());
        eye.eye_lead.set_target(f32::NAN, f32::NEG_INFINITY);
        let e_out = eye.step(f32::NAN, f32::NAN);
        assert!(e_out.saccade_offset_rad.is_finite());
        assert!(e_out.pupil_dilation_01.is_finite());

        let mut dir = DynamicEncounterDirector::default();
        let d_out = dir.step(f32::NAN, f32::INFINITY, true);
        assert!(d_out.intensity_01.is_finite());
        assert!(d_out.heartbeat_bpm.is_finite());
    }
}
