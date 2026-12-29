//! Heroic Flight combat & VFX primitives (`foreplay-fps::heroic_combat`).
//!
//! Clean-room `MPL-2.0` synthesis of remaining `Heroic Flight` gameplay extras
//! (`AC_Flight` eye-lasers, `BP_Meteor` / `BP_MeteorSpawnArea`, and `M_CenterScreenRadialBlur`
//! / `CB_Flight` supersonic screen feedback), upgraded for deterministic rollback:
//! - [`ContinuousBeamWeapon`]: Dual-origin eye/emitter beam convergence toward a focal hit
//!   point, continuous tick heat accumulation (`0.0..=1.0`), overheat lockout + active vent
//!   cooldown, range-falloff DPS scaling, reflective [`SurfaceMaterial::Metal`] mirror
//!   bounces within an incidence threshold, and [`FeelSpecKnob`] export.
//! - [`OrbitalMeteorSpawner`]: Deterministic seeded ([`SplitMix64`]) orbital hazard spawner
//!   generating incoming [`MeteorProjectile`] trajectories with `spawn_altitude`,
//!   `target_zone_radius`, `impact_blast_radius`, `warning_telegraph_lead_time`, and
//!   AoE radial impulse/damage falloff.
//! - [`SupersonicScreenFx`]: Smoothly maps Mach ratio & boost acceleration into radial
//!   center-screen blur intensity, FOV kick, and chromatic edge shockwave (`0.0..=1.0`).

use bevy_ecs::prelude::Component;
use bevy_math::Vec3;
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

use crate::FpsError;
use crate::ballistics::{BallisticObstacle, BallisticTarget, HitZone, SurfaceMaterial};
use crate::feedback::{HitFeedbackEvent, HitFeedbackKind};
use crate::finite_math::{
    Fnv1a64, safe_clamp_f32, safe_dt, safe_normalize_vec3, sanitize_f32, sanitize_knob_f64,
    sanitize_vec3,
};
use crate::weapon::HeatStatus;

/// Serde adapter for `Option<Vec3>` (workspace `bevy_math` omits `serialize` feature).
mod serde_opt_vec3 {
    use bevy_math::Vec3;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &Option<Vec3>, s: S) -> Result<S::Ok, S::Error> {
        v.map(|vec| [vec.x, vec.y, vec.z]).serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Vec3>, D::Error> {
        let opt = <Option<[f32; 3]>>::deserialize(d)?;
        Ok(opt.map(|[x, y, z]| Vec3::new(x, y, z)))
    }
}

/// Zero-dependency deterministic SplitMix64 PRNG for rollback-safe hazard spawning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitMix64 {
    pub state: u64,
}

impl SplitMix64 {
    /// Creates a new SplitMix64 generator initialized with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the generator and returns the next pseudo-random `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a deterministic float uniformly distributed in `[0.0, 1.0)`.
    pub fn next_f32_unit(&mut self) -> f32 {
        let top24 = (self.next_u64() >> 40) as u32;
        (top24 as f32) / ((1_u32 << 24) as f32)
    }

    /// Returns a deterministic float in `[min, max]`.
    pub fn next_range_f32(&mut self, min: f32, max: f32) -> f32 {
        let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
        lo + (hi - lo) * self.next_f32_unit()
    }
}

// ============================================================================
// 1. ContinuousBeamWeapon (Dual-Origin Eye-Laser / Reflective Sci-Fi Beam)
// ============================================================================

/// Tunable configuration for [`ContinuousBeamWeapon`], exportable via [`FeelSpecKnob`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeamWeaponConfig {
    /// Base damage per second before range falloff, bounce attenuation, and hitzone multipliers.
    pub base_dps: f32,
    /// Maximum cumulative beam reach in meters.
    pub max_range: f32,
    /// Distance in meters up to which full `base_dps` is dealt before linear range falloff begins.
    pub falloff_start_range: f32,
    /// Minimum damage scale at `max_range` (`0.0..=1.0`).
    pub min_range_damage_scale: f32,
    /// Heat accumulated per second of continuous beam fire (`0.0..=1.0` scale).
    pub heat_per_second: f32,
    /// Passive cooling rate per second while not firing.
    pub passive_cool_per_second: f32,
    /// Accelerated active vent cooling rate per second.
    pub active_vent_cool_per_second: f32,
    /// Heat level (`0.0..=0.95`) at or below which overheat lockout releases.
    pub overheat_recovery_threshold: f32,
    /// Exponential focal point convergence speed (`1/s`). `0.0` snaps instantaneously to aim trace.
    pub focal_converge_speed: f32,
    /// Maximum incidence angle from surface normal (degrees, `0..=89`) at which
    /// [`SurfaceMaterial::Metal`] reflects the beam as a mirror.
    pub mirror_max_incidence_deg: f32,
    /// Maximum number of reflective mirror bounces per tick.
    pub max_mirror_bounces: u8,
    /// Damage retention multiplier applied per mirror bounce (`0.0..=1.0`).
    pub bounce_damage_retention: f32,
}

impl Default for BeamWeaponConfig {
    fn default() -> Self {
        Self {
            base_dps: 120.0,
            max_range: 150.0,
            falloff_start_range: 35.0,
            min_range_damage_scale: 0.35,
            heat_per_second: 0.35,
            passive_cool_per_second: 0.18,
            active_vent_cool_per_second: 0.60,
            overheat_recovery_threshold: 0.25,
            focal_converge_speed: 0.0,
            mirror_max_incidence_deg: 75.0,
            max_mirror_bounces: 3,
            bounce_damage_retention: 0.85,
        }
    }
}

/// Per-tick aiming & control inputs for [`ContinuousBeamWeapon::step`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BeamFireInput {
    /// World-space origin of the left emitter (e.g. left eye or left wingtip pod).
    #[serde(with = "crate::serde_vec3")]
    pub left_origin: Vec3,
    /// World-space origin of the right emitter (e.g. right eye or right wingtip pod).
    #[serde(with = "crate::serde_vec3")]
    pub right_origin: Vec3,
    /// Central aiming ray origin (typically camera or head center).
    #[serde(with = "crate::serde_vec3")]
    pub aim_origin: Vec3,
    /// Normalized aiming direction.
    #[serde(with = "crate::serde_vec3")]
    pub aim_dir: Vec3,
    /// Trigger held state.
    pub firing: bool,
    /// Active vent / cooling purge requested (blocks firing for this tick while cooling faster).
    pub active_vent: bool,
    /// Optional soft-lock target position overriding `aim_dir` toward a locked world point.
    #[serde(with = "serde_opt_vec3")]
    pub locked_target_point: Option<Vec3>,
}

impl BeamFireInput {
    /// Builds dual eye-laser inputs symmetrically offset around `eye_center` along `right_axis`.
    #[must_use]
    pub fn from_eye_rig(
        eye_center: Vec3,
        right_axis: Vec3,
        aim_dir: Vec3,
        interocular_separation: f32,
        firing: bool,
    ) -> Self {
        let center = sanitize_vec3(eye_center, Vec3::ZERO);
        let right = safe_normalize_vec3(right_axis, Vec3::X);
        let half_sep = sanitize_f32(interocular_separation, 0.0).max(0.0) * 0.5;
        Self {
            left_origin: center - right * half_sep,
            right_origin: center + right * half_sep,
            aim_origin: center,
            aim_dir: safe_normalize_vec3(aim_dir, Vec3::ZERO),
            firing,
            active_vent: false,
            locked_target_point: None,
        }
    }

    /// Sets `active_vent` on this input.
    #[must_use]
    pub const fn with_active_vent(mut self, active_vent: bool) -> Self {
        self.active_vent = active_vent;
        self
    }

    /// Sets `locked_target_point` on this input.
    #[must_use]
    pub const fn with_locked_target_point(mut self, target: Option<Vec3>) -> Self {
        self.locked_target_point = target;
        self
    }
}

/// Identifies which emitter or bounce produced a [`BeamRaySegment`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BeamEmitter {
    Left,
    Right,
    Reflected { bounce_index: u8 },
}

/// Line segment traced by a beam emitter or reflected post-mirror beam.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeamRaySegment {
    pub emitter: BeamEmitter,
    #[serde(with = "crate::serde_vec3")]
    pub start: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub end: Vec3,
    pub length: f32,
}

/// Discrete surface/mirror/target interaction emitted during [`ContinuousBeamWeapon::step`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BeamImpact {
    MirrorBounce {
        bounce_index: u8,
        #[serde(with = "crate::serde_vec3")]
        point: Vec3,
        #[serde(with = "crate::serde_vec3")]
        normal: Vec3,
        #[serde(with = "crate::serde_vec3")]
        reflected_dir: Vec3,
        incidence_deg: f32,
    },
    SurfaceStop {
        material: SurfaceMaterial,
        #[serde(with = "crate::serde_vec3")]
        point: Vec3,
        #[serde(with = "crate::serde_vec3")]
        normal: Vec3,
        incidence_deg: f32,
    },
    TargetHit {
        bounce_index: u8,
        target_id: u64,
        hit_zone: HitZone,
        surface: SurfaceMaterial,
        #[serde(with = "crate::serde_vec3")]
        point: Vec3,
        distance: f32,
        damage: f32,
        killed: bool,
        feedback: HitFeedbackEvent,
    },
}

/// Output snapshot returned each tick by [`ContinuousBeamWeapon::step`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeamTickReport {
    pub is_firing: bool,
    pub is_venting: bool,
    pub overheat_locked: bool,
    pub heat: f32,
    pub heat_status: HeatStatus,
    #[serde(with = "serde_opt_vec3")]
    pub focal_point: Option<Vec3>,
    pub left_beam: Option<BeamRaySegment>,
    pub right_beam: Option<BeamRaySegment>,
    pub reflected_segments: Vec<BeamRaySegment>,
    pub convergence_angle_deg: f32,
    pub total_damage_dealt: f32,
    pub impacts: Vec<BeamImpact>,
}

/// Deterministic dual-origin continuous trace beam weapon with thermal lockout,
/// active venting, range-falloff DPS, and reflective mirror bounces.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContinuousBeamWeapon {
    pub owner_id: u64,
    pub config: BeamWeaponConfig,
    /// Accumulated thermal load in `0.0..=1.0`.
    pub heat: f32,
    pub heat_status: HeatStatus,
    /// True after hitting `1.0` heat until cooling down to `overheat_recovery_threshold`.
    pub overheat_locked: bool,
    pub is_firing: bool,
    #[serde(with = "serde_opt_vec3")]
    pub current_aim_dir: Option<Vec3>,
    #[serde(with = "serde_opt_vec3")]
    pub current_focal_point: Option<Vec3>,
}

impl Default for ContinuousBeamWeapon {
    fn default() -> Self {
        Self::new(0, BeamWeaponConfig::default())
    }
}

impl ContinuousBeamWeapon {
    /// Creates a new [`ContinuousBeamWeapon`] owned by `owner_id`.
    #[must_use]
    pub const fn new(owner_id: u64, config: BeamWeaponConfig) -> Self {
        Self {
            owner_id,
            config,
            heat: 0.0,
            heat_status: HeatStatus::Cool,
            overheat_locked: false,
            is_firing: false,
            current_aim_dir: None,
            current_focal_point: None,
        }
    }

    /// Returns `true` if the weapon is not currently locked out by overheat.
    #[must_use]
    pub const fn can_fire(&self) -> bool {
        !self.overheat_locked
    }

    /// Linear range falloff multiplier in `[min_range_damage_scale, 1.0]` for `distance` in `[0, max_range)`.
    #[must_use]
    pub fn range_falloff_scale(&self, distance: f32) -> f32 {
        let max_range = sanitize_f32(self.config.max_range, 0.0).max(0.0);
        if !distance.is_finite() || distance < 0.0 || max_range <= 1e-6 || distance >= max_range {
            return 0.0;
        }
        let start = safe_clamp_f32(self.config.falloff_start_range, 0.0, max_range, 0.0);
        if distance <= start || max_range - start <= 1e-6 {
            return 1.0;
        }
        let t = safe_clamp_f32((distance - start) / (max_range - start), 0.0, 1.0, 1.0);
        let floor = safe_clamp_f32(self.config.min_range_damage_scale, 0.0, 1.0, 0.0);
        1.0 + (floor - 1.0) * t
    }

    /// Continuous damage-per-second at `distance` before bounce attenuation and hitzone multipliers.
    #[must_use]
    pub fn effective_dps_at_distance(&self, distance: f32) -> f32 {
        sanitize_f32(self.config.base_dps, 0.0).max(0.0) * self.range_falloff_scale(distance)
    }

    /// Advances thermal state, traces dual converging beams and mirror bounces, and applies continuous DPS.
    pub fn step(
        &mut self,
        tick: u64,
        dt: f32,
        input: BeamFireInput,
        obstacles: &[BallisticObstacle],
        targets: &mut [BallisticTarget],
    ) -> BeamTickReport {
        self.heat = safe_clamp_f32(self.heat, 0.0, 1.0, 0.0);
        self.current_aim_dir = self.current_aim_dir.filter(|v| v.is_finite());
        self.current_focal_point = self.current_focal_point.filter(|v| v.is_finite());

        let dt = safe_dt(dt, 10.0);
        if dt <= 0.0 {
            return BeamTickReport {
                is_firing: false,
                is_venting: false,
                overheat_locked: self.overheat_locked,
                heat: self.heat,
                heat_status: self.heat_status,
                focal_point: self.current_focal_point,
                left_beam: None,
                right_beam: None,
                reflected_segments: Vec::new(),
                convergence_angle_deg: 0.0,
                total_damage_dealt: 0.0,
                impacts: Vec::new(),
            };
        }

        // Active vent or overheat lockout or trigger release cools the beam instead of firing.
        if self.overheat_locked || input.active_vent || !input.firing {
            let is_venting = input.active_vent && self.heat > 0.0;
            let cool_rate = if input.active_vent {
                sanitize_f32(self.config.active_vent_cool_per_second, 0.60).max(0.0)
            } else {
                sanitize_f32(self.config.passive_cool_per_second, 0.18).max(0.0)
            };
            self.heat = safe_clamp_f32(self.heat - cool_rate * dt, 0.0, 1.0, 0.0);
            let recovery = safe_clamp_f32(self.config.overheat_recovery_threshold, 0.0, 0.95, 0.25);
            if self.overheat_locked && self.heat <= recovery {
                self.overheat_locked = false;
            }
            self.update_heat_status();
            self.is_firing = false;
            self.current_aim_dir = None;
            self.current_focal_point = None;
            return BeamTickReport {
                is_firing: false,
                is_venting,
                overheat_locked: self.overheat_locked,
                heat: self.heat,
                heat_status: self.heat_status,
                focal_point: None,
                left_beam: None,
                right_beam: None,
                reflected_segments: Vec::new(),
                convergence_angle_deg: 0.0,
                total_damage_dealt: 0.0,
                impacts: Vec::new(),
            };
        }

        let aim_origin = sanitize_vec3(input.aim_origin, Vec3::ZERO);
        let left_origin = sanitize_vec3(input.left_origin, aim_origin);
        let right_origin = sanitize_vec3(input.right_origin, aim_origin);
        let max_range = sanitize_f32(self.config.max_range, 0.0).max(0.0);

        let raw_dir = match input.locked_target_point.filter(|p| p.is_finite()) {
            Some(target_pt) => target_pt - aim_origin,
            None => input.aim_dir,
        };
        let aim_dir = safe_normalize_vec3(raw_dir, Vec3::ZERO);
        if aim_dir.length_squared() < 1e-6 || max_range <= 1e-4 {
            self.is_firing = false;
            self.current_aim_dir = None;
            self.current_focal_point = None;
            return BeamTickReport {
                is_firing: false,
                is_venting: false,
                overheat_locked: self.overheat_locked,
                heat: self.heat,
                heat_status: self.heat_status,
                focal_point: None,
                left_beam: None,
                right_beam: None,
                reflected_segments: Vec::new(),
                convergence_angle_deg: 0.0,
                total_damage_dealt: 0.0,
                impacts: Vec::new(),
            };
        }

        // Accumulate heat; hitting 1.0 triggers overheat lockout for subsequent ticks.
        let heat_rate = sanitize_f32(self.config.heat_per_second, 0.35).max(0.0);
        self.heat = safe_clamp_f32(self.heat + heat_rate * dt, 0.0, 1.0, 1.0);
        if self.heat >= 1.0 {
            self.overheat_locked = true;
        }
        self.update_heat_status();

        // Optional smooth aim-direction convergence (instant on rising trigger edge or speed <= 0).
        let converge_speed = sanitize_f32(self.config.focal_converge_speed, 0.0).max(0.0);
        let effective_aim_dir = match (self.is_firing, self.current_aim_dir) {
            (true, Some(prev_dir)) if converge_speed > 0.0 => {
                let alpha = safe_clamp_f32(1.0 - (-converge_speed * dt).exp(), 0.0, 1.0, 1.0);
                safe_normalize_vec3(prev_dir.lerp(aim_dir, alpha), aim_dir)
            }
            _ => aim_dir,
        };
        self.is_firing = true;
        self.current_aim_dir = Some(effective_aim_dir);

        // Trace primary + bounce chain along effective_aim_dir.
        let mut cur_origin = aim_origin;
        let mut cur_dir = effective_aim_dir;
        let mut remaining_range = max_range;
        let mut cumulative_dist = 0.0_f32;
        let mut bounce_damage_mult = 1.0_f32;
        let mut bounce_idx = 0_u8;
        let mut ignore_obs: Option<usize> = None;
        let mut primary_focal_point = aim_origin + effective_aim_dir * max_range;
        let mut primary_obs_hit: Option<usize> = None;
        let mut reflected_segments = Vec::new();
        let mut impacts = Vec::new();
        let mut total_damage_dealt = 0.0_f32;
        let max_inc_deg = safe_clamp_f32(self.config.mirror_max_incidence_deg, 0.0, 89.9, 75.0);
        let bounce_retention = safe_clamp_f32(self.config.bounce_damage_retention, 0.0, 1.0, 0.85);
        let base_dps = sanitize_f32(self.config.base_dps, 0.0).max(0.0);

        loop {
            if remaining_range <= 1e-4 {
                break;
            }
            let hit = trace_closest(
                cur_origin,
                cur_dir,
                remaining_range,
                self.owner_id,
                ignore_obs,
                obstacles,
                targets,
            );
            let Some(hit) = hit else {
                let seg_end = cur_origin + cur_dir * remaining_range;
                if bounce_idx == 0 {
                    primary_focal_point = seg_end;
                } else {
                    reflected_segments.push(BeamRaySegment {
                        emitter: BeamEmitter::Reflected {
                            bounce_index: bounce_idx,
                        },
                        start: cur_origin,
                        end: seg_end,
                        length: remaining_range,
                    });
                }
                break;
            };

            match hit {
                RayHit::Obstacle {
                    index: obs_idx,
                    dist,
                    point,
                } => {
                    if bounce_idx == 0 {
                        primary_focal_point = point;
                        primary_obs_hit = Some(obs_idx);
                    } else {
                        reflected_segments.push(BeamRaySegment {
                            emitter: BeamEmitter::Reflected {
                                bounce_index: bounce_idx,
                            },
                            start: cur_origin,
                            end: point,
                            length: dist,
                        });
                    }

                    let obs = &obstacles[obs_idx];
                    let mut normal = safe_normalize_vec3(obs.normal, Vec3::Y);
                    if normal.dot(cur_dir) > 0.0 {
                        normal = -normal;
                    }
                    let cos_inc = safe_clamp_f32(-cur_dir.dot(normal), 0.0, 1.0, 0.0);
                    let incidence_deg = cos_inc.acos().to_degrees();

                    let can_reflect = obs.material == SurfaceMaterial::Metal
                        && bounce_idx < self.config.max_mirror_bounces
                        && incidence_deg <= max_inc_deg;

                    if can_reflect {
                        let reflected_dir = safe_normalize_vec3(
                            cur_dir - 2.0 * cur_dir.dot(normal) * normal,
                            -cur_dir,
                        );
                        bounce_idx = bounce_idx.saturating_add(1);
                        impacts.push(BeamImpact::MirrorBounce {
                            bounce_index: bounce_idx,
                            point,
                            normal,
                            reflected_dir,
                            incidence_deg,
                        });
                        cur_origin = point + normal * 1e-3;
                        cur_dir = reflected_dir;
                        remaining_range = (remaining_range - dist).max(0.0);
                        cumulative_dist += dist;
                        bounce_damage_mult *= bounce_retention;
                        ignore_obs = Some(obs_idx);
                    } else {
                        impacts.push(BeamImpact::SurfaceStop {
                            material: obs.material,
                            point,
                            normal,
                            incidence_deg,
                        });
                        break;
                    }
                }
                RayHit::Target {
                    index: tgt_idx,
                    dist,
                    point,
                } => {
                    if bounce_idx == 0 {
                        primary_focal_point = point;
                    } else {
                        reflected_segments.push(BeamRaySegment {
                            emitter: BeamEmitter::Reflected {
                                bounce_index: bounce_idx,
                            },
                            start: cur_origin,
                            end: point,
                            length: dist,
                        });
                    }

                    let total_dist = cumulative_dist + dist;
                    let tgt = &mut targets[tgt_idx];
                    let falloff = self.range_falloff_scale(total_dist);
                    let dps =
                        base_dps * falloff * bounce_damage_mult * tgt.hit_zone.damage_multiplier();
                    let damage = sanitize_f32(dps * dt, 0.0).max(0.0);
                    let was_alive = tgt.health.is_finite() && tgt.health > 0.0;
                    if tgt.health.is_finite() {
                        tgt.health = (tgt.health - damage).max(0.0);
                    }
                    let killed = was_alive && tgt.health <= 0.0;
                    total_damage_dealt += damage;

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
                        world_point: point,
                    };
                    impacts.push(BeamImpact::TargetHit {
                        bounce_index: bounce_idx,
                        target_id: tgt.entity_id,
                        hit_zone: tgt.hit_zone,
                        surface: tgt.surface,
                        point,
                        distance: total_dist,
                        damage,
                        killed,
                        feedback,
                    });
                    break;
                }
            }
        }

        // Build dual converging segments from left_origin and right_origin toward primary_focal_point.
        self.current_focal_point = Some(primary_focal_point);
        let left_seg = trace_emitter_to_focal(
            BeamEmitter::Left,
            left_origin,
            primary_focal_point,
            primary_obs_hit,
            obstacles,
        );
        let right_seg = trace_emitter_to_focal(
            BeamEmitter::Right,
            right_origin,
            primary_focal_point,
            primary_obs_hit,
            obstacles,
        );

        let left_dir = safe_normalize_vec3(primary_focal_point - left_origin, Vec3::ZERO);
        let right_dir = safe_normalize_vec3(primary_focal_point - right_origin, Vec3::ZERO);
        let convergence_angle_deg =
            if left_dir.length_squared() > 0.5 && right_dir.length_squared() > 0.5 {
                safe_clamp_f32(left_dir.dot(right_dir), -1.0, 1.0, 1.0)
                    .acos()
                    .to_degrees()
            } else {
                0.0
            };

        BeamTickReport {
            is_firing: true,
            is_venting: false,
            overheat_locked: self.overheat_locked,
            heat: self.heat,
            heat_status: self.heat_status,
            focal_point: Some(primary_focal_point),
            left_beam: Some(left_seg),
            right_beam: Some(right_seg),
            reflected_segments,
            convergence_angle_deg,
            total_damage_dealt,
            impacts,
        }
    }

    /// Canonical 64-bit FNV-1a state digest for deterministic rollback & oracle tracing.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_u64(self.owner_id);
        h.write_f32(self.heat);
        h.write_u8(match self.heat_status {
            HeatStatus::Cool => 0,
            HeatStatus::Warm => 1,
            HeatStatus::Overheated => 2,
        });
        h.write_bool(self.overheat_locked);
        h.write_bool(self.is_firing);
        match self.current_aim_dir {
            Some(v) => {
                h.write_u8(1);
                h.write_vec3(v);
            }
            None => h.write_u8(0),
        }
        match self.current_focal_point {
            Some(v) => {
                h.write_u8(1);
                h.write_vec3(v);
            }
            None => h.write_u8(0),
        }
        h.write_f32(self.config.base_dps);
        h.write_f32(self.config.max_range);
        h.write_f32(self.config.falloff_start_range);
        h.write_f32(self.config.heat_per_second);
        h.write_f32(self.config.active_vent_cool_per_second);
        h.write_f32(self.config.mirror_max_incidence_deg);
        h.finish()
    }

    fn update_heat_status(&mut self) {
        self.heat_status = if self.overheat_locked || self.heat >= 0.99 {
            HeatStatus::Overheated
        } else if self.heat >= 0.5 {
            HeatStatus::Warm
        } else {
            HeatStatus::Cool
        };
    }

    /// Exports live-tunable [`FeelSpecKnob`] descriptors for Foreplay's editor & agent API.
    #[must_use]
    pub fn feel_specs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "heroic.beam.base_dps".into(),
                intent: "Continuous beam base damage per second before range falloff".into(),
                unit: "dmg/s".into(),
                min: 5.0,
                max: 2000.0,
                default_value: f64::from(self.config.base_dps),
            },
            FeelSpecKnob {
                key: "heroic.beam.max_range".into(),
                intent: "Maximum continuous beam reach".into(),
                unit: "m".into(),
                min: 5.0,
                max: 1000.0,
                default_value: f64::from(self.config.max_range),
            },
            FeelSpecKnob {
                key: "heroic.beam.falloff_start_range".into(),
                intent: "Distance where beam DPS range falloff begins".into(),
                unit: "m".into(),
                min: 0.0,
                max: 500.0,
                default_value: f64::from(self.config.falloff_start_range),
            },
            FeelSpecKnob {
                key: "heroic.beam.heat_per_second".into(),
                intent: "Normalized thermal heat added per second of continuous fire".into(),
                unit: "1/s".into(),
                min: 0.01,
                max: 2.0,
                default_value: f64::from(self.config.heat_per_second),
            },
            FeelSpecKnob {
                key: "heroic.beam.active_vent_cool_per_second".into(),
                intent: "Normalized thermal heat removed per second during active venting".into(),
                unit: "1/s".into(),
                min: 0.05,
                max: 3.0,
                default_value: f64::from(self.config.active_vent_cool_per_second),
            },
            FeelSpecKnob {
                key: "heroic.beam.mirror_max_incidence_deg".into(),
                intent: "Max off-normal angle for reflective Metal mirror beam bounce".into(),
                unit: "deg".into(),
                min: 5.0,
                max: 89.0,
                default_value: f64::from(self.config.mirror_max_incidence_deg),
            },
        ]
    }

    /// Applies a [`FeelSpecKnob`] override by key, clamping to valid bounds.
    pub fn apply_feel_knob(&mut self, key: &str, value: f64) -> Result<(), FpsError> {
        match key {
            "heroic.beam.base_dps" => {
                self.config.base_dps = sanitize_knob_f64(value, 5.0, 2000.0, self.config.base_dps);
            }
            "heroic.beam.max_range" => {
                self.config.max_range =
                    sanitize_knob_f64(value, 5.0, 1000.0, self.config.max_range);
            }
            "heroic.beam.falloff_start_range" => {
                self.config.falloff_start_range =
                    sanitize_knob_f64(value, 0.0, 500.0, self.config.falloff_start_range);
            }
            "heroic.beam.heat_per_second" => {
                self.config.heat_per_second =
                    sanitize_knob_f64(value, 0.01, 2.0, self.config.heat_per_second);
            }
            "heroic.beam.active_vent_cool_per_second" => {
                self.config.active_vent_cool_per_second =
                    sanitize_knob_f64(value, 0.05, 3.0, self.config.active_vent_cool_per_second);
            }
            "heroic.beam.mirror_max_incidence_deg" => {
                self.config.mirror_max_incidence_deg =
                    sanitize_knob_f64(value, 5.0, 89.0, self.config.mirror_max_incidence_deg);
            }
            other => return Err(FpsError::UnknownFeelKnob(other.to_string())),
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum RayHit {
    Obstacle {
        index: usize,
        dist: f32,
        point: Vec3,
    },
    Target {
        index: usize,
        dist: f32,
        point: Vec3,
    },
}

impl RayHit {
    const fn dist(self) -> f32 {
        match self {
            Self::Obstacle { dist, .. } | Self::Target { dist, .. } => dist,
        }
    }
}

fn trace_closest(
    origin: Vec3,
    dir: Vec3,
    max_len: f32,
    owner_id: u64,
    ignore_obs_idx: Option<usize>,
    obstacles: &[BallisticObstacle],
    targets: &[BallisticTarget],
) -> Option<RayHit> {
    let mut best: Option<RayHit> = None;

    for (idx, obs) in obstacles.iter().enumerate() {
        if ignore_obs_idx == Some(idx) {
            continue;
        }
        if let Some((dist, point)) = intersect_ray_disc(origin, dir, max_len, obs)
            && best.is_none_or(|b| dist < b.dist())
        {
            best = Some(RayHit::Obstacle {
                index: idx,
                dist,
                point,
            });
        }
    }

    for (idx, tgt) in targets.iter().enumerate() {
        if tgt.entity_id == owner_id || tgt.health <= 0.0 {
            continue;
        }
        if let Some((dist, point)) =
            intersect_ray_sphere(origin, dir, max_len, tgt.center, tgt.radius)
            && best.is_none_or(|b| dist < b.dist())
        {
            best = Some(RayHit::Target {
                index: idx,
                dist,
                point,
            });
        }
    }

    best
}

fn trace_emitter_to_focal(
    emitter: BeamEmitter,
    emitter_origin: Vec3,
    focal_point: Vec3,
    ignore_obs_idx: Option<usize>,
    obstacles: &[BallisticObstacle],
) -> BeamRaySegment {
    let delta = focal_point - emitter_origin;
    let total_len = delta.length();
    if total_len <= 1e-6 {
        return BeamRaySegment {
            emitter,
            start: emitter_origin,
            end: focal_point,
            length: 0.0,
        };
    }
    let dir = delta / total_len;
    let mut end = focal_point;
    let mut best_len = total_len;

    for (idx, obs) in obstacles.iter().enumerate() {
        if ignore_obs_idx == Some(idx) {
            continue;
        }
        if let Some((dist, pt)) = intersect_ray_disc(emitter_origin, dir, total_len - 1e-3, obs)
            && dist < best_len
        {
            best_len = dist;
            end = pt;
        }
    }

    BeamRaySegment {
        emitter,
        start: emitter_origin,
        end,
        length: best_len,
    }
}

fn intersect_ray_disc(
    origin: Vec3,
    dir: Vec3,
    max_len: f32,
    obs: &BallisticObstacle,
) -> Option<(f32, Vec3)> {
    if !origin.is_finite()
        || !dir.is_finite()
        || !max_len.is_finite()
        || !obs.center.is_finite()
        || !obs.normal.is_finite()
        || !obs.face_radius.is_finite()
        || obs.face_radius < 0.0
    {
        return None;
    }
    let normal = safe_normalize_vec3(obs.normal, Vec3::ZERO);
    let denom = normal.dot(dir);
    if !denom.is_finite() || denom.abs() < 1e-6 {
        return None;
    }
    let t = (obs.center - origin).dot(normal) / denom;
    if !t.is_finite() || t < 0.0 || t > max_len {
        return None;
    }
    let hit_pt = origin + dir * t;
    if hit_pt.is_finite()
        && (hit_pt - obs.center).length_squared() <= obs.face_radius * obs.face_radius
    {
        Some((t, hit_pt))
    } else {
        None
    }
}

fn intersect_ray_sphere(
    origin: Vec3,
    dir: Vec3,
    max_len: f32,
    center: Vec3,
    radius: f32,
) -> Option<(f32, Vec3)> {
    if !origin.is_finite()
        || !dir.is_finite()
        || !max_len.is_finite()
        || !center.is_finite()
        || !radius.is_finite()
        || radius <= 0.0
    {
        return None;
    }
    let oc = origin - center;
    let b = oc.dot(dir);
    let c = oc.length_squared() - radius * radius;
    let disc = b * b - c;
    if !disc.is_finite() || disc < 0.0 {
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
    if t.is_finite() && t <= max_len {
        let pt = origin + dir * t;
        if pt.is_finite() { Some((t, pt)) } else { None }
    } else {
        None
    }
}

// ============================================================================
// 2. OrbitalMeteorSpawner (Deterministic Seeded Orbital Hazard Bombardment)
// ============================================================================

/// Configuration for [`OrbitalMeteorSpawner`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeteorSpawnerConfig {
    /// Center of the ground target zone.
    #[serde(with = "crate::serde_vec3")]
    pub zone_center: Vec3,
    /// Horizontal radius around `zone_center` where impact targets are uniformly sampled.
    pub target_zone_radius: f32,
    /// Altitude above `zone_center.y` where meteors enter.
    pub spawn_altitude: f32,
    /// Maximum horizontal entry slant offset from `target_position` at `spawn_altitude`.
    pub max_lateral_offset: f32,
    /// Radius of the impact blast shockwave in meters.
    pub impact_blast_radius: f32,
    /// Minimum warning telegraph lead time before impact in seconds.
    pub warning_telegraph_lead_time: f32,
    /// Nominal meteor descent speed in m/s (`0.0` derives flight time directly from lead time).
    pub meteor_speed: f32,
    /// Interval in seconds between automatic spawns when enabled.
    pub spawn_interval_sec: f32,
    /// Maximum concurrent incoming meteors.
    pub max_active_meteors: usize,
    /// Peak AoE damage at epicenter.
    pub max_impact_damage: f32,
    /// Peak radial impulse magnitude at epicenter.
    pub max_radial_impulse: f32,
    /// Upward shockwave impulse component weight (`0.0..=1.5`).
    pub vertical_impulse_bias: f32,
    /// Radial falloff curve exponent (`1.0` = linear, `2.0` = quadratic).
    pub falloff_exponent: f32,
}

impl Default for MeteorSpawnerConfig {
    fn default() -> Self {
        Self {
            zone_center: Vec3::ZERO,
            target_zone_radius: 50.0,
            spawn_altitude: 160.0,
            max_lateral_offset: 45.0,
            impact_blast_radius: 15.0,
            warning_telegraph_lead_time: 2.0,
            meteor_speed: 90.0,
            spawn_interval_sec: 1.5,
            max_active_meteors: 16,
            max_impact_damage: 120.0,
            max_radial_impulse: 2400.0,
            vertical_impulse_bias: 0.45,
            falloff_exponent: 1.5,
        }
    }
}

/// Active incoming orbital meteor trajectory tracked by [`OrbitalMeteorSpawner`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeteorProjectile {
    pub id: u64,
    #[serde(with = "crate::serde_vec3")]
    pub spawn_position: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub position: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub velocity: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub target_position: Vec3,
    pub blast_radius: f32,
    pub total_flight_time: f32,
    pub time_to_impact: f32,
    pub telegraph_lead_time: f32,
    pub telegraph_emitted: bool,
    pub max_damage: f32,
    pub max_impulse: f32,
    pub vertical_impulse_bias: f32,
    pub falloff_exponent: f32,
}

impl MeteorProjectile {
    /// Normalized warning telegraph progress in `0.0..=1.0` (`1.0` at impact).
    #[must_use]
    pub fn telegraph_progress(&self) -> f32 {
        let lead = sanitize_f32(self.telegraph_lead_time, 0.0);
        let tti = sanitize_f32(self.time_to_impact, lead + 1.0);
        if lead <= 1e-6 {
            return if tti <= 0.0 { 1.0 } else { 0.0 };
        }
        if tti > lead {
            return 0.0;
        }
        safe_clamp_f32(1.0 - (tti / lead), 0.0, 1.0, 0.0)
    }
}

/// Evaluated AoE damage and impulse vector at a world position inside a [`MeteorImpact`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeteorAoeSample {
    pub distance: f32,
    pub falloff: f32,
    pub damage: f32,
    #[serde(with = "crate::serde_vec3")]
    pub impulse: Vec3,
}

/// Ground impact payload emitted when a [`MeteorProjectile`] hits its target point.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeteorImpact {
    pub meteor_id: u64,
    #[serde(with = "crate::serde_vec3")]
    pub impact_position: Vec3,
    pub blast_radius: f32,
    pub max_damage: f32,
    pub max_impulse: f32,
    pub vertical_impulse_bias: f32,
    pub falloff_exponent: f32,
}

impl MeteorImpact {
    /// Evaluates radial AoE damage and outward shockwave impulse at `world_point`.
    ///
    /// Returns `None` if `world_point` is non-finite or lies outside `blast_radius`.
    #[must_use]
    pub fn evaluate_aoe(&self, world_point: Vec3) -> Option<MeteorAoeSample> {
        if !world_point.is_finite() || !self.impact_position.is_finite() {
            return None;
        }
        let radius = sanitize_f32(self.blast_radius, 0.0).max(0.0);
        if radius <= 1e-6 {
            return None;
        }
        let offset = world_point - self.impact_position;
        let distance = offset.length();
        if !distance.is_finite() || distance > radius {
            return None;
        }
        let linear = safe_clamp_f32(1.0 - (distance / radius), 0.0, 1.0, 0.0);
        let exp = sanitize_f32(self.falloff_exponent, 1.0).max(0.01);
        let falloff = safe_clamp_f32(linear.powf(exp), 0.0, 1.0, 0.0);
        let radial_dir = if distance > 1e-5 {
            safe_normalize_vec3(offset, Vec3::Y)
        } else {
            Vec3::Y
        };
        let vert_bias = sanitize_f32(self.vertical_impulse_bias, 0.0).max(0.0);
        let impulse_dir = safe_normalize_vec3(radial_dir + Vec3::Y * vert_bias, Vec3::Y);
        let max_damage = sanitize_f32(self.max_damage, 0.0).max(0.0);
        let max_impulse = sanitize_f32(self.max_impulse, 0.0).max(0.0);
        Some(MeteorAoeSample {
            distance,
            falloff,
            damage: sanitize_f32(max_damage * falloff, 0.0).max(0.0),
            impulse: sanitize_vec3(
                impulse_dir * sanitize_f32(max_impulse * falloff, 0.0),
                Vec3::ZERO,
            ),
        })
    }

    /// Applies radial blast damage to `targets`, returning applied samples and [`HitFeedbackEvent`]s.
    pub fn apply_to_targets(
        &self,
        tick: u64,
        targets: &mut [BallisticTarget],
    ) -> Vec<(u64, MeteorAoeSample, HitFeedbackEvent)> {
        let mut results = Vec::new();
        for tgt in targets.iter_mut() {
            if !tgt.health.is_finite() || tgt.health <= 0.0 || !tgt.center.is_finite() {
                continue;
            }
            if let Some(sample) = self.evaluate_aoe(tgt.center) {
                tgt.health = (tgt.health - sample.damage).max(0.0);
                let killed = tgt.health <= 0.0;
                let feedback = HitFeedbackEvent {
                    tick,
                    kind: if killed {
                        HitFeedbackKind::Kill
                    } else {
                        HitFeedbackKind::Normal
                    },
                    target_id: Some(tgt.entity_id),
                    hit_zone: Some(tgt.hit_zone),
                    surface: tgt.surface,
                    damage: sample.damage,
                    world_point: tgt.center,
                };
                results.push((tgt.entity_id, sample, feedback));
            }
        }
        results
    }
}

/// Discrete lifecycle events emitted by [`OrbitalMeteorSpawner::step`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MeteorEvent {
    Spawned {
        meteor_id: u64,
        #[serde(with = "crate::serde_vec3")]
        spawn_position: Vec3,
        #[serde(with = "crate::serde_vec3")]
        target_position: Vec3,
        time_to_impact: f32,
    },
    TelegraphWarning {
        meteor_id: u64,
        #[serde(with = "crate::serde_vec3")]
        target_position: Vec3,
        blast_radius: f32,
        time_to_impact: f32,
    },
    Impacted(MeteorImpact),
}

/// Deterministic seeded (`SplitMix64`) orbital meteor bombardment spawner.
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrbitalMeteorSpawner {
    pub config: MeteorSpawnerConfig,
    pub rng: SplitMix64,
    pub next_meteor_id: u64,
    pub spawn_cooldown_remaining: f32,
    pub active_meteors: Vec<MeteorProjectile>,
    pub enabled: bool,
}

impl Default for OrbitalMeteorSpawner {
    fn default() -> Self {
        Self::new(0x4D45_5445_4F52_3031, MeteorSpawnerConfig::default())
    }
}

impl OrbitalMeteorSpawner {
    /// Creates a new deterministic [`OrbitalMeteorSpawner`] seeded with `seed`.
    #[must_use]
    pub const fn new(seed: u64, config: MeteorSpawnerConfig) -> Self {
        Self {
            config,
            rng: SplitMix64::new(seed),
            next_meteor_id: 1,
            spawn_cooldown_remaining: 0.0,
            active_meteors: Vec::new(),
            enabled: true,
        }
    }

    /// Deterministically spawns one incoming [`MeteorProjectile`] if below `max_active_meteors`.
    pub fn spawn_meteor(&mut self) -> Option<MeteorProjectile> {
        if self.active_meteors.len() >= self.config.max_active_meteors {
            return None;
        }
        let id = self.next_meteor_id;
        self.next_meteor_id = self.next_meteor_id.wrapping_add(1);

        let zone_center = sanitize_vec3(self.config.zone_center, Vec3::ZERO);
        let zone_radius = sanitize_f32(self.config.target_zone_radius, 50.0).max(0.0);
        let spawn_alt = sanitize_f32(self.config.spawn_altitude, 160.0).max(1.0);
        let max_lat = sanitize_f32(self.config.max_lateral_offset, 45.0).max(0.0);
        let meteor_speed = sanitize_f32(self.config.meteor_speed, 90.0);

        // Uniform area sampling over the circular target zone.
        let r = zone_radius * self.rng.next_f32_unit().sqrt();
        let theta = core::f32::consts::TAU * self.rng.next_f32_unit();
        let target_position = Vec3::new(
            zone_center.x + r * theta.cos(),
            zone_center.y,
            zone_center.z + r * theta.sin(),
        );

        let slant_r = max_lat * self.rng.next_f32_unit().sqrt();
        let slant_theta = core::f32::consts::TAU * self.rng.next_f32_unit();
        let spawn_position = Vec3::new(
            target_position.x + slant_r * slant_theta.cos(),
            zone_center.y + spawn_alt,
            target_position.z + slant_r * slant_theta.sin(),
        );

        let delta = target_position - spawn_position;
        let dist = sanitize_f32(delta.length(), spawn_alt).max(1e-3);
        let lead = sanitize_f32(self.config.warning_telegraph_lead_time, 2.0).max(0.05);
        let total_flight_time = if meteor_speed > 1e-3 {
            (dist / meteor_speed).max(lead)
        } else {
            lead
        };
        let velocity = sanitize_vec3(delta / total_flight_time, Vec3::NEG_Y);

        let meteor = MeteorProjectile {
            id,
            spawn_position,
            position: spawn_position,
            velocity,
            target_position,
            blast_radius: sanitize_f32(self.config.impact_blast_radius, 15.0).max(0.1),
            total_flight_time,
            time_to_impact: total_flight_time,
            telegraph_lead_time: lead,
            telegraph_emitted: false,
            max_damage: sanitize_f32(self.config.max_impact_damage, 120.0).max(0.0),
            max_impulse: sanitize_f32(self.config.max_radial_impulse, 2400.0).max(0.0),
            vertical_impulse_bias: sanitize_f32(self.config.vertical_impulse_bias, 0.45).max(0.0),
            falloff_exponent: sanitize_f32(self.config.falloff_exponent, 1.5).max(0.01),
        };
        self.active_meteors.push(meteor.clone());
        Some(meteor)
    }

    /// Advances spawn timer and all active meteors by `dt`, returning lifecycle events.
    pub fn step(&mut self, dt: f32) -> Vec<MeteorEvent> {
        self.spawn_cooldown_remaining = sanitize_f32(self.spawn_cooldown_remaining, 0.0).max(0.0);
        let dt = safe_dt(dt, 10.0);
        let mut events = Vec::new();
        if dt <= 0.0 {
            return events;
        }

        if self.enabled {
            self.spawn_cooldown_remaining -= dt;
            if self.spawn_cooldown_remaining <= 0.0 {
                if let Some(meteor) = self.spawn_meteor() {
                    events.push(MeteorEvent::Spawned {
                        meteor_id: meteor.id,
                        spawn_position: meteor.spawn_position,
                        target_position: meteor.target_position,
                        time_to_impact: meteor.time_to_impact,
                    });
                }
                self.spawn_cooldown_remaining =
                    sanitize_f32(self.config.spawn_interval_sec, 1.5).max(0.05);
            }
        }

        let mut remaining = Vec::with_capacity(self.active_meteors.len());
        for mut meteor in self.active_meteors.drain(..) {
            meteor.position = sanitize_vec3(meteor.position, meteor.target_position);
            meteor.velocity = sanitize_vec3(meteor.velocity, Vec3::ZERO);
            meteor.time_to_impact = sanitize_f32(meteor.time_to_impact, 0.0) - dt;
            let next_pos = meteor.position + meteor.velocity * dt;
            if next_pos.is_finite() {
                meteor.position = next_pos;
            }

            if !meteor.telegraph_emitted && meteor.time_to_impact <= meteor.telegraph_lead_time {
                meteor.telegraph_emitted = true;
                events.push(MeteorEvent::TelegraphWarning {
                    meteor_id: meteor.id,
                    target_position: meteor.target_position,
                    blast_radius: meteor.blast_radius,
                    time_to_impact: meteor.time_to_impact.max(0.0),
                });
            }

            if meteor.time_to_impact <= 0.0 {
                events.push(MeteorEvent::Impacted(MeteorImpact {
                    meteor_id: meteor.id,
                    impact_position: meteor.target_position,
                    blast_radius: meteor.blast_radius,
                    max_damage: meteor.max_damage,
                    max_impulse: meteor.max_impulse,
                    vertical_impulse_bias: meteor.vertical_impulse_bias,
                    falloff_exponent: meteor.falloff_exponent,
                }));
            } else {
                remaining.push(meteor);
            }
        }
        self.active_meteors = remaining;
        events
    }

    /// Canonical 64-bit FNV-1a state digest for deterministic rollback & oracle tracing.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_u64(self.rng.state);
        h.write_u64(self.next_meteor_id);
        h.write_f32(self.spawn_cooldown_remaining);
        h.write_bool(self.enabled);
        h.write_u64(self.active_meteors.len() as u64);
        for m in &self.active_meteors {
            h.write_u64(m.id);
            h.write_vec3(m.spawn_position);
            h.write_vec3(m.position);
            h.write_vec3(m.velocity);
            h.write_vec3(m.target_position);
            h.write_f32(m.blast_radius);
            h.write_f32(m.total_flight_time);
            h.write_f32(m.time_to_impact);
            h.write_f32(m.telegraph_lead_time);
            h.write_bool(m.telegraph_emitted);
        }
        h.write_f32(self.config.spawn_altitude);
        h.write_f32(self.config.target_zone_radius);
        h.write_f32(self.config.impact_blast_radius);
        h.write_f32(self.config.warning_telegraph_lead_time);
        h.finish()
    }

    /// Exports live-tunable [`FeelSpecKnob`] descriptors for Foreplay's editor & agent API.
    #[must_use]
    pub fn feel_specs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "heroic.meteor.spawn_altitude".into(),
                intent: "Altitude above zone center where orbital meteors spawn".into(),
                unit: "m".into(),
                min: 20.0,
                max: 1000.0,
                default_value: f64::from(self.config.spawn_altitude),
            },
            FeelSpecKnob {
                key: "heroic.meteor.target_zone_radius".into(),
                intent: "Ground bombardment zone radius".into(),
                unit: "m".into(),
                min: 2.0,
                max: 500.0,
                default_value: f64::from(self.config.target_zone_radius),
            },
            FeelSpecKnob {
                key: "heroic.meteor.impact_blast_radius".into(),
                intent: "Meteor impact radial AoE shockwave radius".into(),
                unit: "m".into(),
                min: 1.0,
                max: 100.0,
                default_value: f64::from(self.config.impact_blast_radius),
            },
            FeelSpecKnob {
                key: "heroic.meteor.warning_telegraph_lead_time".into(),
                intent: "Minimum telegraph warning lead time before meteor impact".into(),
                unit: "s".into(),
                min: 0.2,
                max: 10.0,
                default_value: f64::from(self.config.warning_telegraph_lead_time),
            },
        ]
    }

    /// Applies a [`FeelSpecKnob`] override by key, clamping to valid bounds.
    pub fn apply_feel_knob(&mut self, key: &str, value: f64) -> Result<(), FpsError> {
        match key {
            "heroic.meteor.spawn_altitude" => {
                self.config.spawn_altitude =
                    sanitize_knob_f64(value, 20.0, 1000.0, self.config.spawn_altitude);
            }
            "heroic.meteor.target_zone_radius" => {
                self.config.target_zone_radius =
                    sanitize_knob_f64(value, 2.0, 500.0, self.config.target_zone_radius);
            }
            "heroic.meteor.impact_blast_radius" => {
                self.config.impact_blast_radius =
                    sanitize_knob_f64(value, 1.0, 100.0, self.config.impact_blast_radius);
            }
            "heroic.meteor.warning_telegraph_lead_time" => {
                self.config.warning_telegraph_lead_time =
                    sanitize_knob_f64(value, 0.2, 10.0, self.config.warning_telegraph_lead_time);
            }
            other => return Err(FpsError::UnknownFeelKnob(other.to_string())),
        }
        Ok(())
    }
}

// ============================================================================
// 3. SupersonicScreenFx (Radial Blur, FOV Kick & Chromatic Shockwave)
// ============================================================================

/// Configuration for [`SupersonicScreenFx`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SupersonicFxConfig {
    /// Mach ratio at which screen speed FX begin ramping up.
    pub mach_fx_start: f32,
    /// Mach ratio at which sustained Mach contributions saturate (`1.0`).
    pub mach_fx_full: f32,
    /// Boost acceleration in `m/s^2` mapping to full `1.0` acceleration factor.
    pub reference_boost_accel: f32,
    /// Maximum FOV expansion in degrees when `fov_kick_norm == 1.0`.
    pub max_fov_kick_deg: f32,
    /// Weight of Mach factor in radial center-screen blur intensity.
    pub blur_mach_weight: f32,
    /// Weight of boost acceleration in radial center-screen blur intensity.
    pub blur_accel_weight: f32,
    /// Weight of Mach factor in normalized FOV kick.
    pub fov_mach_weight: f32,
    /// Weight of boost acceleration in normalized FOV kick.
    pub fov_accel_weight: f32,
    /// Weight of Mach factor in sustained edge chromatic intensity.
    pub chromatic_mach_weight: f32,
    /// Weight of boost acceleration in edge chromatic intensity.
    pub chromatic_accel_weight: f32,
    /// Extra transonic chromatic spike peaking near `Mach 1.0`.
    pub transonic_peak_intensity: f32,
    /// Exponential filter rate (`1/s`) smoothing blur and FOV kick (`0.0` = instant).
    pub response_rate: f32,
    /// Decay rate (`1/s`) for transient sonic-boom shockwave spikes.
    pub shockwave_decay_rate: f32,
}

impl Default for SupersonicFxConfig {
    fn default() -> Self {
        Self {
            mach_fx_start: 0.35,
            mach_fx_full: 1.35,
            reference_boost_accel: 80.0,
            max_fov_kick_deg: 22.0,
            blur_mach_weight: 0.72,
            blur_accel_weight: 0.38,
            fov_mach_weight: 0.75,
            fov_accel_weight: 0.35,
            chromatic_mach_weight: 0.55,
            chromatic_accel_weight: 0.30,
            transonic_peak_intensity: 0.35,
            response_rate: 14.0,
            shockwave_decay_rate: 4.5,
        }
    }
}

/// Per-tick kinematic inputs fed to [`SupersonicScreenFx`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SupersonicFxInput {
    /// Ratio of airspeed to local speed of sound (`1.0` = Mach 1).
    pub mach_ratio: f32,
    /// Longitudinal boost acceleration (`m/s^2`, non-negative contribution).
    pub boost_acceleration: f32,
    /// True while afterburner / supersonic boost is actively engaged.
    pub is_boosting: bool,
    /// Explicit one-shot sonic-boom edge trigger (also auto-detected on upward `Mach >= 1.0`).
    pub sonic_boom_triggered: bool,
}

/// Normalized (`0.0..=1.0`) screen post-process outputs from [`SupersonicScreenFx`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SupersonicFxOutput {
    /// Center-screen radial blur intensity (`0.0..=1.0`).
    pub radial_blur_intensity: f32,
    /// Normalized FOV kick factor (`0.0..=1.0`).
    pub fov_kick_norm: f32,
    /// Additional camera FOV in degrees (`fov_kick_norm * max_fov_kick_deg`).
    pub fov_kick_deg: f32,
    /// Chromatic edge shockwave intensity (`0.0..=1.0`).
    pub chromatic_shockwave: f32,
    /// True when `mach_ratio >= 1.0`.
    pub is_supersonic: bool,
}

/// Maps Mach ratio & boost acceleration into radial center-screen blur, FOV kick,
/// and chromatic edge shockwave (`0.0..=1.0`).
#[derive(Component, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SupersonicScreenFx {
    pub config: SupersonicFxConfig,
    /// Current filtered radial blur intensity in `0.0..=1.0`.
    pub radial_blur_intensity: f32,
    /// Current filtered normalized FOV kick in `0.0..=1.0`.
    pub fov_kick_norm: f32,
    /// Current chromatic edge shockwave intensity in `0.0..=1.0`.
    pub chromatic_shockwave: f32,
    /// Decaying transient pulse triggered when crossing Mach 1.0.
    pub shockwave_pulse: f32,
    /// Previous tick's Mach ratio for automatic sonic-boom crossing detection.
    pub prev_mach_ratio: f32,
}

impl SupersonicScreenFx {
    /// Creates a new [`SupersonicScreenFx`] processor with the given config.
    #[must_use]
    pub const fn new(config: SupersonicFxConfig) -> Self {
        Self {
            config,
            radial_blur_intensity: 0.0,
            fov_kick_norm: 0.0,
            chromatic_shockwave: 0.0,
            shockwave_pulse: 0.0,
            prev_mach_ratio: 0.0,
        }
    }

    /// Evaluates steady-state normalized targets directly from `input` without mutating state.
    #[must_use]
    pub fn sample_instant(&self, input: SupersonicFxInput) -> SupersonicFxOutput {
        let mach_ratio = sanitize_f32(input.mach_ratio, 0.0).max(0.0);
        let (target_blur, target_fov, target_chroma) = self.compute_targets(input);
        let fov_kick_norm = safe_clamp_f32(target_fov, 0.0, 1.0, 0.0);
        let max_fov = sanitize_f32(self.config.max_fov_kick_deg, 22.0).max(0.0);
        SupersonicFxOutput {
            radial_blur_intensity: safe_clamp_f32(target_blur, 0.0, 1.0, 0.0),
            fov_kick_norm,
            fov_kick_deg: fov_kick_norm * max_fov,
            chromatic_shockwave: safe_clamp_f32(target_chroma, 0.0, 1.0, 0.0),
            is_supersonic: mach_ratio >= 1.0,
        }
    }

    /// Advances smooth screen FX filters and sonic-boom shockwave decay by `dt`.
    pub fn step(&mut self, dt: f32, input: SupersonicFxInput) -> SupersonicFxOutput {
        self.radial_blur_intensity = safe_clamp_f32(self.radial_blur_intensity, 0.0, 1.0, 0.0);
        self.fov_kick_norm = safe_clamp_f32(self.fov_kick_norm, 0.0, 1.0, 0.0);
        self.chromatic_shockwave = safe_clamp_f32(self.chromatic_shockwave, 0.0, 1.0, 0.0);
        self.shockwave_pulse = safe_clamp_f32(self.shockwave_pulse, 0.0, 1.0, 0.0);
        self.prev_mach_ratio = sanitize_f32(self.prev_mach_ratio, 0.0).max(0.0);

        let mach_ratio = sanitize_f32(input.mach_ratio, 0.0).max(0.0);
        let sanitized_input = SupersonicFxInput {
            mach_ratio,
            boost_acceleration: sanitize_f32(input.boost_acceleration, 0.0).max(0.0),
            ..input
        };

        let dt = safe_dt(dt, 10.0);
        let crossed_mach_one = self.prev_mach_ratio < 1.0 && mach_ratio >= 1.0;
        if sanitized_input.sonic_boom_triggered || crossed_mach_one {
            self.shockwave_pulse = 1.0;
        }
        self.prev_mach_ratio = mach_ratio;

        let (target_blur, target_fov, target_chroma) = self.compute_targets(sanitized_input);

        if dt > 0.0 {
            let response_rate = sanitize_f32(self.config.response_rate, 14.0).max(0.0);
            let alpha = if response_rate <= 0.0 {
                1.0
            } else {
                safe_clamp_f32(1.0 - (-(response_rate * dt)).exp(), 0.0, 1.0, 1.0)
            };
            self.radial_blur_intensity = safe_clamp_f32(
                self.radial_blur_intensity + (target_blur - self.radial_blur_intensity) * alpha,
                0.0,
                1.0,
                0.0,
            );
            self.fov_kick_norm = safe_clamp_f32(
                self.fov_kick_norm + (target_fov - self.fov_kick_norm) * alpha,
                0.0,
                1.0,
                0.0,
            );

            let decay_rate = sanitize_f32(self.config.shockwave_decay_rate, 4.5).max(0.0);
            let decay_factor = if decay_rate > 0.0 {
                (-(decay_rate * dt)).exp()
            } else {
                1.0
            };
            self.shockwave_pulse =
                safe_clamp_f32(self.shockwave_pulse * decay_factor, 0.0, 1.0, 0.0);

            let desired_chroma =
                safe_clamp_f32(target_chroma.max(self.shockwave_pulse), 0.0, 1.0, 0.0);
            self.chromatic_shockwave = safe_clamp_f32(
                (self.chromatic_shockwave + (desired_chroma - self.chromatic_shockwave) * alpha)
                    .max(self.shockwave_pulse),
                0.0,
                1.0,
                0.0,
            );
        }

        let max_fov = sanitize_f32(self.config.max_fov_kick_deg, 22.0).max(0.0);
        SupersonicFxOutput {
            radial_blur_intensity: self.radial_blur_intensity,
            fov_kick_norm: self.fov_kick_norm,
            fov_kick_deg: self.fov_kick_norm * max_fov,
            chromatic_shockwave: self.chromatic_shockwave,
            is_supersonic: mach_ratio >= 1.0,
        }
    }

    /// Returns `base_fov_deg` plus the current FOV kick in degrees.
    #[must_use]
    pub fn effective_fov_deg(&self, base_fov_deg: f32) -> f32 {
        let base = sanitize_f32(base_fov_deg, 90.0);
        let max_fov = sanitize_f32(self.config.max_fov_kick_deg, 22.0).max(0.0);
        let norm = safe_clamp_f32(self.fov_kick_norm, 0.0, 1.0, 0.0);
        base + norm * max_fov
    }

    /// Canonical 64-bit FNV-1a state digest for deterministic rollback & oracle tracing.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_f32(self.radial_blur_intensity);
        h.write_f32(self.fov_kick_norm);
        h.write_f32(self.chromatic_shockwave);
        h.write_f32(self.shockwave_pulse);
        h.write_f32(self.prev_mach_ratio);
        h.write_f32(self.config.mach_fx_start);
        h.write_f32(self.config.mach_fx_full);
        h.write_f32(self.config.max_fov_kick_deg);
        h.write_f32(self.config.shockwave_decay_rate);
        h.finish()
    }

    fn compute_targets(&self, input: SupersonicFxInput) -> (f32, f32, f32) {
        let mach = sanitize_f32(input.mach_ratio, 0.0).max(0.0);
        let start = sanitize_f32(self.config.mach_fx_start, 0.35).max(0.0);
        let full = sanitize_f32(self.config.mach_fx_full, 1.35).max(start + 1e-3);
        let mach_factor = safe_clamp_f32((mach - start) / (full - start), 0.0, 1.0, 0.0);

        let boost_gate = if input.is_boosting { 1.0 } else { 0.35 };
        let ref_accel = sanitize_f32(self.config.reference_boost_accel, 80.0).max(1e-3);
        let boost_accel = sanitize_f32(input.boost_acceleration, 0.0).max(0.0);
        let accel_factor = safe_clamp_f32(boost_accel / ref_accel, 0.0, 1.0, 0.0) * boost_gate;

        let blur_mw = sanitize_f32(self.config.blur_mach_weight, 0.72).max(0.0);
        let blur_aw = sanitize_f32(self.config.blur_accel_weight, 0.38).max(0.0);
        let fov_mw = sanitize_f32(self.config.fov_mach_weight, 0.75).max(0.0);
        let fov_aw = sanitize_f32(self.config.fov_accel_weight, 0.35).max(0.0);
        let chr_mw = sanitize_f32(self.config.chromatic_mach_weight, 0.55).max(0.0);
        let chr_aw = sanitize_f32(self.config.chromatic_accel_weight, 0.30).max(0.0);
        let transonic_peak = sanitize_f32(self.config.transonic_peak_intensity, 0.35).max(0.0);

        let target_blur = safe_clamp_f32(
            mach_factor * blur_mw + accel_factor * blur_aw,
            0.0,
            1.0,
            0.0,
        );
        let target_fov =
            safe_clamp_f32(mach_factor * fov_mw + accel_factor * fov_aw, 0.0, 1.0, 0.0);

        // Gaussian transonic wave bump peaking at Mach 1.0.
        let transonic_dist = (mach - 1.0) / 0.14;
        let transonic_bump = (-transonic_dist * transonic_dist).exp() * transonic_peak;
        let target_chroma = safe_clamp_f32(
            mach_factor * chr_mw + accel_factor * chr_aw + transonic_bump,
            0.0,
            1.0,
            0.0,
        );

        (target_blur, target_fov, target_chroma)
    }

    /// Exports live-tunable [`FeelSpecKnob`] descriptors for Foreplay's editor & agent API.
    #[must_use]
    pub fn feel_specs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "heroic.fx.mach_fx_start".into(),
                intent: "Mach ratio where radial blur and FOV kick begin ramping".into(),
                unit: "Mach".into(),
                min: 0.0,
                max: 1.0,
                default_value: f64::from(self.config.mach_fx_start),
            },
            FeelSpecKnob {
                key: "heroic.fx.mach_fx_full".into(),
                intent: "Mach ratio where sustained speed FX saturate".into(),
                unit: "Mach".into(),
                min: 0.5,
                max: 3.0,
                default_value: f64::from(self.config.mach_fx_full),
            },
            FeelSpecKnob {
                key: "heroic.fx.max_fov_kick_deg".into(),
                intent: "Maximum camera FOV kick during supersonic boost".into(),
                unit: "deg".into(),
                min: 0.0,
                max: 45.0,
                default_value: f64::from(self.config.max_fov_kick_deg),
            },
            FeelSpecKnob {
                key: "heroic.fx.shockwave_decay_rate".into(),
                intent: "Exponential decay rate of sonic-boom chromatic edge shockwave".into(),
                unit: "1/s".into(),
                min: 0.5,
                max: 20.0,
                default_value: f64::from(self.config.shockwave_decay_rate),
            },
        ]
    }

    /// Applies a [`FeelSpecKnob`] override by key, clamping to valid bounds.
    pub fn apply_feel_knob(&mut self, key: &str, value: f64) -> Result<(), FpsError> {
        match key {
            "heroic.fx.mach_fx_start" => {
                self.config.mach_fx_start =
                    sanitize_knob_f64(value, 0.0, 1.0, self.config.mach_fx_start);
            }
            "heroic.fx.mach_fx_full" => {
                self.config.mach_fx_full =
                    sanitize_knob_f64(value, 0.5, 3.0, self.config.mach_fx_full);
            }
            "heroic.fx.max_fov_kick_deg" => {
                self.config.max_fov_kick_deg =
                    sanitize_knob_f64(value, 0.0, 45.0, self.config.max_fov_kick_deg);
            }
            "heroic.fx.shockwave_decay_rate" => {
                self.config.shockwave_decay_rate =
                    sanitize_knob_f64(value, 0.5, 20.0, self.config.shockwave_decay_rate);
            }
            other => return Err(FpsError::UnknownFeelKnob(other.to_string())),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continuous_beam_dual_convergence_and_range_falloff() {
        let mut beam = ContinuousBeamWeapon::new(
            1,
            BeamWeaponConfig {
                base_dps: 100.0,
                max_range: 100.0,
                falloff_start_range: 20.0,
                min_range_damage_scale: 0.4,
                heat_per_second: 0.25,
                ..BeamWeaponConfig::default()
            },
        );

        let mut close_target = vec![BallisticTarget {
            entity_id: 10,
            center: Vec3::new(0.0, 1.7, 10.0),
            radius: 0.5,
            hit_zone: HitZone::Torso,
            surface: SurfaceMaterial::Flesh,
            health: 200.0,
        }];
        let input_close =
            BeamFireInput::from_eye_rig(Vec3::new(0.0, 1.7, 0.0), Vec3::X, Vec3::Z, 0.08, true);
        let rep_close = beam.step(1, 0.5, input_close, &[], &mut close_target);
        assert!(rep_close.is_firing);
        let focal_close = rep_close.focal_point.expect("focal point");
        let left_close = rep_close.left_beam.expect("left beam");
        let right_close = rep_close.right_beam.expect("right beam");
        assert!((left_close.end - focal_close).length() < 1e-4);
        assert!((right_close.end - focal_close).length() < 1e-4);
        assert!(rep_close.convergence_angle_deg > 0.1);
        assert!((rep_close.total_damage_dealt - 50.0).abs() < 1e-2);

        // At 60m (halfway between 20m start and 100m max), falloff scale = 0.7 -> 70 DPS * 0.5s = 35 dmg.
        let mut far_target = vec![BallisticTarget {
            entity_id: 11,
            center: Vec3::new(0.0, 1.7, 60.0),
            radius: 0.5,
            hit_zone: HitZone::Torso,
            surface: SurfaceMaterial::Flesh,
            health: 200.0,
        }];
        let rep_far = beam.step(2, 0.5, input_close, &[], &mut far_target);
        assert!((rep_far.total_damage_dealt - 35.0).abs() < 1.0);
        assert!(rep_far.convergence_angle_deg < rep_close.convergence_angle_deg);
    }

    #[test]
    fn continuous_beam_heat_overheat_lockout_and_active_vent_cooldown() {
        let mut beam = ContinuousBeamWeapon::new(
            1,
            BeamWeaponConfig {
                heat_per_second: 0.5,
                passive_cool_per_second: 0.2,
                active_vent_cool_per_second: 0.8,
                overheat_recovery_threshold: 0.25,
                ..BeamWeaponConfig::default()
            },
        );
        let fire_input = BeamFireInput::from_eye_rig(Vec3::ZERO, Vec3::X, Vec3::Z, 0.06, true);

        // Fire for 1.0s -> heat 0.5 (Warm), fire another 1.0s -> heat 1.0 (Overheated + locked).
        let r1 = beam.step(1, 1.0, fire_input, &[], &mut []);
        assert_eq!(r1.heat_status, HeatStatus::Warm);
        assert!(!r1.overheat_locked);

        let r2 = beam.step(2, 1.0, fire_input, &[], &mut []);
        assert!((r2.heat - 1.0).abs() < 1e-6);
        assert_eq!(r2.heat_status, HeatStatus::Overheated);
        assert!(r2.overheat_locked);
        assert!(!beam.can_fire());

        // Attempting to fire while locked out produces no beam and passively cools by 0.2/s.
        let r3 = beam.step(3, 0.5, fire_input, &[], &mut []);
        assert!(!r3.is_firing);
        assert!(r3.overheat_locked);
        assert!((r3.heat - 0.9).abs() < 1e-5);

        // Active vent cools 4x faster (0.8/s * 0.9s = 0.72 -> heat 0.18 <= 0.25) and unlocks!
        let vent_input = fire_input.with_active_vent(true);
        let r4 = beam.step(4, 0.9, vent_input, &[], &mut []);
        assert!(r4.is_venting);
        assert!(!r4.overheat_locked);
        assert!(r4.heat <= 0.25);
        assert_eq!(r4.heat_status, HeatStatus::Cool);
        assert!(beam.can_fire());
    }

    #[test]
    fn continuous_beam_reflective_metal_mirror_bounce_and_angle_threshold() {
        let mut beam = ContinuousBeamWeapon::new(
            1,
            BeamWeaponConfig {
                base_dps: 100.0,
                max_range: 100.0,
                falloff_start_range: 100.0,
                bounce_damage_retention: 0.8,
                mirror_max_incidence_deg: 60.0,
                ..BeamWeaponConfig::default()
            },
        );

        // Mirror at z = 10 angled 45 degrees toward +X (normal = normalize(-1, 0, -1) -> wait:
        // incoming ray +Z=(0,0,1), normal = normalize(1, 0, -1) => reflected = +X=(1,0,0)!).
        let mirror = BallisticObstacle {
            center: Vec3::new(0.0, 0.0, 10.0),
            normal: Vec3::new(1.0, 0.0, -1.0).normalize(),
            face_radius: 4.0,
            thickness: 0.1,
            material: SurfaceMaterial::Metal,
        };
        let mut hidden_target = vec![BallisticTarget {
            entity_id: 77,
            center: Vec3::new(10.0, 0.0, 10.0),
            radius: 0.5,
            hit_zone: HitZone::Head,
            surface: SurfaceMaterial::Flesh,
            health: 500.0,
        }];

        let fire_input = BeamFireInput::from_eye_rig(Vec3::ZERO, Vec3::X, Vec3::Z, 0.08, true);
        let report = beam.step(10, 0.5, fire_input, &[mirror], &mut hidden_target);
        assert!(report.impacts.iter().any(|imp| matches!(
            imp,
            BeamImpact::MirrorBounce {
                bounce_index: 1,
                incidence_deg,
                ..
            } if (*incidence_deg - 45.0).abs() < 1e-2
        )));
        assert!(report.impacts.iter().any(|imp| matches!(
            imp,
            BeamImpact::TargetHit {
                bounce_index: 1,
                target_id: 77,
                hit_zone: HitZone::Head,
                ..
            }
        )));
        // 100 DPS * 0.8 bounce retention * 2.5 Head * 0.5s = 100.0 dmg.
        assert!((report.total_damage_dealt - 100.0).abs() < 1e-1);
        assert!(!report.reflected_segments.is_empty());

        // Non-metal (Concrete) at 45 degrees must stop instead of bouncing.
        let concrete_wall = BallisticObstacle {
            center: Vec3::new(0.0, 0.0, 10.0),
            normal: Vec3::new(1.0, 0.0, -1.0).normalize(),
            face_radius: 4.0,
            thickness: 0.1,
            material: SurfaceMaterial::Concrete,
        };
        let stop_report = beam.step(11, 0.5, fire_input, &[concrete_wall], &mut hidden_target);
        assert!((stop_report.total_damage_dealt - 0.0).abs() < 1e-6);
        assert!(stop_report.reflected_segments.is_empty());
        assert!(stop_report.impacts.iter().any(|imp| matches!(
            imp,
            BeamImpact::SurfaceStop {
                material: SurfaceMaterial::Concrete,
                ..
            }
        )));

        // Metal mirror tilted beyond mirror_max_incidence_deg (75 deg > 60 deg) stops without bounce.
        let steep_rad = 75.0_f32.to_radians();
        let steep_mirror = BallisticObstacle {
            center: Vec3::new(0.0, 0.0, 10.0),
            normal: Vec3::new(steep_rad.sin(), 0.0, -steep_rad.cos()),
            face_radius: 4.0,
            thickness: 0.1,
            material: SurfaceMaterial::Metal,
        };
        let threshold_report = beam.step(12, 0.5, fire_input, &[steep_mirror], &mut hidden_target);
        assert!(threshold_report.reflected_segments.is_empty());
        assert!(matches!(
            threshold_report.impacts.first(),
            Some(BeamImpact::SurfaceStop {
                material: SurfaceMaterial::Metal,
                ..
            })
        ));
    }

    #[test]
    fn orbital_meteor_spawner_deterministic_telegraph_and_aoe_falloff() {
        let cfg = MeteorSpawnerConfig {
            zone_center: Vec3::new(10.0, 0.0, -5.0),
            target_zone_radius: 40.0,
            spawn_altitude: 180.0,
            max_lateral_offset: 30.0,
            impact_blast_radius: 20.0,
            warning_telegraph_lead_time: 1.5,
            meteor_speed: 100.0,
            spawn_interval_sec: 1.0,
            max_active_meteors: 8,
            max_impact_damage: 100.0,
            max_radial_impulse: 2000.0,
            vertical_impulse_bias: 0.5,
            falloff_exponent: 2.0,
        };

        let mut spawner_a = OrbitalMeteorSpawner::new(0xCAFE_BABE_1234_5678, cfg.clone());
        let mut spawner_b = OrbitalMeteorSpawner::new(0xCAFE_BABE_1234_5678, cfg);

        let mut events_a = Vec::new();
        let mut events_b = Vec::new();
        for _ in 0..80 {
            events_a.extend(spawner_a.step(0.05));
            events_b.extend(spawner_b.step(0.05));
        }
        assert_eq!(events_a, events_b);
        assert_eq!(spawner_a.active_meteors, spawner_b.active_meteors);

        assert!(
            events_a
                .iter()
                .any(|e| matches!(e, MeteorEvent::Spawned { .. }))
        );
        assert!(
            events_a
                .iter()
                .any(|e| matches!(e, MeteorEvent::TelegraphWarning { .. }))
        );

        let impact = events_a
            .iter()
            .find_map(|e| match e {
                MeteorEvent::Impacted(imp) => Some(imp.clone()),
                _ => None,
            })
            .expect("at least one meteor impact");

        // Verify epicenter > mid-radius > outside blast radius falloff.
        let center_sample = impact
            .evaluate_aoe(impact.impact_position)
            .expect("center inside blast");
        let mid_sample = impact
            .evaluate_aoe(impact.impact_position + Vec3::new(10.0, 0.0, 0.0))
            .expect("10m inside 20m blast");
        let outside_sample =
            impact.evaluate_aoe(impact.impact_position + Vec3::new(21.0, 0.0, 0.0));
        assert!((center_sample.damage - 100.0).abs() < 1e-3);
        assert!((mid_sample.damage - 25.0).abs() < 1e-3); // (1 - 10/20)^2 = 0.25
        assert!(mid_sample.impulse.x > 0.0 && mid_sample.impulse.y > 0.0);
        assert!(outside_sample.is_none());
    }

    #[test]
    fn supersonic_screen_fx_maps_mach_and_boost_into_normalized_channels() {
        let mut fx = SupersonicScreenFx::default();

        // Subsonic idle produces zero FX.
        let idle = fx.step(
            1.0 / 60.0,
            SupersonicFxInput {
                mach_ratio: 0.1,
                boost_acceleration: 0.0,
                is_boosting: false,
                sonic_boom_triggered: false,
            },
        );
        assert!((idle.radial_blur_intensity - 0.0).abs() < 1e-6);
        assert!((idle.fov_kick_norm - 0.0).abs() < 1e-6);
        assert!(!idle.is_supersonic);

        // Crossing Mach 1.0 under boost fires shockwave pulse and ramps blur + FOV kick in 0..=1.
        let mut peak = SupersonicFxOutput::default();
        for _ in 0..30 {
            peak = fx.step(
                1.0 / 60.0,
                SupersonicFxInput {
                    mach_ratio: 1.25,
                    boost_acceleration: 75.0,
                    is_boosting: true,
                    sonic_boom_triggered: false,
                },
            );
        }
        assert!(peak.is_supersonic);
        assert!(peak.radial_blur_intensity > 0.5 && peak.radial_blur_intensity <= 1.0);
        assert!(peak.fov_kick_norm > 0.5 && peak.fov_kick_norm <= 1.0);
        assert!(peak.fov_kick_deg > 10.0 && peak.fov_kick_deg <= fx.config.max_fov_kick_deg);
        assert!(peak.chromatic_shockwave > 0.5 && peak.chromatic_shockwave <= 1.0);
        assert!(fx.effective_fov_deg(90.0) > 100.0);
    }

    #[test]
    fn continuous_beam_multi_mirror_bounce_and_smooth_focal_tracking() {
        let mut beam = ContinuousBeamWeapon::new(
            1,
            BeamWeaponConfig {
                base_dps: 100.0,
                max_range: 100.0,
                falloff_start_range: 100.0,
                bounce_damage_retention: 0.5,
                mirror_max_incidence_deg: 60.0,
                max_mirror_bounces: 2,
                focal_converge_speed: 20.0,
                ..BeamWeaponConfig::default()
            },
        );

        // Two 45-degree mirrors: +Z -> +X -> -Z onto target at (10, 0, 0).
        let mirror_1 = BallisticObstacle {
            center: Vec3::new(0.0, 0.0, 10.0),
            normal: Vec3::new(1.0, 0.0, -1.0).normalize(),
            face_radius: 4.0,
            thickness: 0.1,
            material: SurfaceMaterial::Metal,
        };
        let mirror_2 = BallisticObstacle {
            center: Vec3::new(10.0, 0.0, 10.0),
            normal: Vec3::new(-1.0, 0.0, -1.0).normalize(),
            face_radius: 4.0,
            thickness: 0.1,
            material: SurfaceMaterial::Metal,
        };
        let mut targets = vec![BallisticTarget {
            entity_id: 88,
            center: Vec3::new(10.0, 0.0, 0.0),
            radius: 0.5,
            hit_zone: HitZone::Torso,
            surface: SurfaceMaterial::Flesh,
            health: 200.0,
        }];

        let fire_input = BeamFireInput::from_eye_rig(Vec3::ZERO, Vec3::X, Vec3::Z, 0.08, true);
        let rep = beam.step(1, 0.5, fire_input, &[mirror_1, mirror_2], &mut targets);
        assert_eq!(rep.reflected_segments.len(), 2);
        // 100 DPS * 0.5 * 0.5 (two bounces) * 0.5s = 12.5 dmg.
        assert!((rep.total_damage_dealt - 12.5).abs() < 1e-2);

        // Smooth focal slew: swinging aim toward locked_target_point slews gradually rather than snapping.
        let shifted = BeamFireInput::from_eye_rig(Vec3::ZERO, Vec3::X, Vec3::Z, 0.08, true)
            .with_locked_target_point(Some(Vec3::new(20.0, 0.0, 20.0)));
        let slewed = beam.step(2, 1.0 / 60.0, shifted, &[], &mut []);
        let fp = slewed.focal_point.expect("slewed focal");
        let full_45_x = 100.0 * core::f32::consts::FRAC_1_SQRT_2;
        assert!(fp.x > 0.0 && fp.x < full_45_x);
        // After 30 more ticks (0.5s), beam converges closely onto the 45-degree aim line.
        let mut final_fp = fp;
        for t in 3..33 {
            final_fp = beam
                .step(t, 1.0 / 60.0, shifted, &[], &mut [])
                .focal_point
                .expect("converged focal");
        }
        assert!((final_fp.x - full_45_x).abs() < 0.25);
    }

    #[test]
    fn orbital_meteor_spawner_applies_target_damage_and_respects_cap() {
        let mut spawner = OrbitalMeteorSpawner::new(
            777,
            MeteorSpawnerConfig {
                zone_center: Vec3::ZERO,
                target_zone_radius: 0.0,
                spawn_altitude: 100.0,
                max_lateral_offset: 0.0,
                impact_blast_radius: 15.0,
                warning_telegraph_lead_time: 1.0,
                meteor_speed: 100.0,
                spawn_interval_sec: 0.5,
                max_active_meteors: 2,
                max_impact_damage: 120.0,
                max_radial_impulse: 2000.0,
                vertical_impulse_bias: 0.5,
                falloff_exponent: 1.0,
            },
        );
        assert!(spawner.spawn_meteor().is_some());
        assert!(spawner.spawn_meteor().is_some());
        assert!(spawner.spawn_meteor().is_none());

        let impact = MeteorImpact {
            meteor_id: 1,
            impact_position: Vec3::ZERO,
            blast_radius: 15.0,
            max_damage: 120.0,
            max_impulse: 2000.0,
            vertical_impulse_bias: 0.5,
            falloff_exponent: 1.0,
        };
        let mut targets = vec![
            BallisticTarget {
                entity_id: 1,
                center: Vec3::new(0.0, 0.0, 0.0),
                radius: 0.5,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 80.0,
            },
            BallisticTarget {
                entity_id: 2,
                center: Vec3::new(30.0, 0.0, 0.0),
                radius: 0.5,
                hit_zone: HitZone::Torso,
                surface: SurfaceMaterial::Flesh,
                health: 80.0,
            },
        ];
        let hits = impact.apply_to_targets(5, &mut targets);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, 1);
        assert_eq!(hits[0].2.kind, HitFeedbackKind::Kill);
        assert!((targets[0].health - 0.0).abs() < 1e-6);
        assert!((targets[1].health - 80.0).abs() < 1e-6);
    }

    #[test]
    fn supersonic_screen_fx_clamps_extreme_inputs_and_decays_shockwave() {
        let mut fx = SupersonicScreenFx::default();
        let boom = fx.step(
            1.0 / 60.0,
            SupersonicFxInput {
                mach_ratio: 5.0,
                boost_acceleration: 500.0,
                is_boosting: true,
                sonic_boom_triggered: true,
            },
        );
        assert!(boom.radial_blur_intensity >= 0.0 && boom.radial_blur_intensity <= 1.0);
        assert!(boom.fov_kick_norm >= 0.0 && boom.fov_kick_norm <= 1.0);
        assert!(boom.chromatic_shockwave >= 0.9 && boom.chromatic_shockwave <= 1.0);

        // Slow down to subsonic: shockwave pulse decays cleanly.
        let mut decayed = boom;
        for _ in 0..120 {
            decayed = fx.step(
                1.0 / 60.0,
                SupersonicFxInput {
                    mach_ratio: 0.1,
                    boost_acceleration: 0.0,
                    is_boosting: false,
                    sonic_boom_triggered: false,
                },
            );
        }
        assert!(decayed.radial_blur_intensity < 0.01);
        assert!(decayed.fov_kick_norm < 0.01);
        assert!(decayed.chromatic_shockwave < 0.02);
    }

    #[test]
    fn heroic_combat_feel_specs_and_live_tuning() {
        let mut beam = ContinuousBeamWeapon::default();
        let mut spawner = OrbitalMeteorSpawner::default();
        let mut fx = SupersonicScreenFx::default();

        beam.apply_feel_knob("heroic.beam.base_dps", 240.0).unwrap();
        beam.apply_feel_knob("heroic.beam.max_range", 300.0)
            .unwrap();
        beam.apply_feel_knob("heroic.beam.falloff_start_range", 80.0)
            .unwrap();
        beam.apply_feel_knob("heroic.beam.heat_per_second", 0.5)
            .unwrap();
        beam.apply_feel_knob("heroic.beam.active_vent_cool_per_second", 1.2)
            .unwrap();
        beam.apply_feel_knob("heroic.beam.mirror_max_incidence_deg", 85.0)
            .unwrap();
        assert!((beam.config.base_dps - 240.0).abs() < 1e-6);
        assert!((beam.config.max_range - 300.0).abs() < 1e-6);
        assert!(beam.apply_feel_knob("heroic.beam.unknown", 1.0).is_err());

        spawner
            .apply_feel_knob("heroic.meteor.spawn_altitude", 250.0)
            .unwrap();
        spawner
            .apply_feel_knob("heroic.meteor.target_zone_radius", 75.0)
            .unwrap();
        spawner
            .apply_feel_knob("heroic.meteor.impact_blast_radius", 25.0)
            .unwrap();
        spawner
            .apply_feel_knob("heroic.meteor.warning_telegraph_lead_time", 3.0)
            .unwrap();
        assert!((spawner.config.spawn_altitude - 250.0).abs() < 1e-6);
        assert!(
            spawner
                .apply_feel_knob("heroic.meteor.unknown", 1.0)
                .is_err()
        );

        fx.apply_feel_knob("heroic.fx.mach_fx_start", 0.4).unwrap();
        fx.apply_feel_knob("heroic.fx.mach_fx_full", 1.8).unwrap();
        fx.apply_feel_knob("heroic.fx.max_fov_kick_deg", 30.0)
            .unwrap();
        fx.apply_feel_knob("heroic.fx.shockwave_decay_rate", 6.0)
            .unwrap();
        assert!((fx.config.max_fov_kick_deg - 30.0).abs() < 1e-6);
        assert!(fx.apply_feel_knob("heroic.fx.unknown", 1.0).is_err());

        let all_specs = crate::default_fps_feel_specs();
        assert!(all_specs.iter().any(|k| k.key == "heroic.beam.base_dps"));
        assert!(
            all_specs
                .iter()
                .any(|k| k.key == "heroic.meteor.spawn_altitude")
        );
        assert!(
            all_specs
                .iter()
                .any(|k| k.key == "heroic.fx.max_fov_kick_deg")
        );
    }
}
