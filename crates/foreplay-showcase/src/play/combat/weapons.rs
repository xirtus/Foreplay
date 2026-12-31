//! Firearms: trigger / magazine / reload / recoil / spread logic from
//! `foreplay_fps::voyager_port::VoyagerWeaponController`, viewmodel motion
//! (sway, bob, ADS, recoil spring, arm IK) from
//! `foreplay_fps::hyper_fps_rig::HyperFpsArmSolver`, and projectile flight
//! (gravity, quadratic drag, penetration, ricochet, hit zones) from
//! `foreplay_fps::ballistics::BallisticSolver`, with terrain and props fed in
//! as solver obstacles through [`super::raycast`].

use super::meshes::{self, GunGeometry};
use super::raycast::{segment_world, WorldHit, WorldHitKind};
use crate::mesh::Mesh;
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_fps::ballistics::{BallisticEvent, BallisticSolver, BallisticTarget, HitZone, HitboxHistoryRing, Projectile, SurfaceMaterial};
use foreplay_fps::heroic_combat::SplitMix64;
use foreplay_fps::hyper_fps_rig::{HyperFpsArmSolver, HyperFpsInputState, HyperFpsMotionProfile, HyperFpsPoseOutput};
use foreplay_fps::voyager_port::{VoyagerBallisticSolver, VoyagerShotOrigin, VoyagerStanceModifiers, VoyagerWeaponArchetype, VoyagerWeaponController, VoyagerWeaponEvent, VoyagerWeaponInput};
use foreplay_gameplay::WorldQuery;
use foreplay_motion::combat::Arms;
use std::sync::Arc;

pub const DT: f32 = 1.0 / 120.0;
pub const GRAVITY: f32 = 9.81;

/// The player's weapon slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WeaponKind {
    #[default]
    Rifle,
    Pistol,
    Shotgun,
    Blade,
    /// Bolt-action marksman rifle (Andreas's `sniper_*_v2`).
    Sniper,
    /// Electromagnetic coil gun (Andreas's `coil_*_v2`).
    Coil,
    Fists,
    /// A sword for both hands.
    Great,
    /// Two paired blades.
    Dual,
    /// Quarterstaff held with spaced hands.
    Staff,
    /// Spear or halberd held with wide spaced hands.
    Spear,
    /// Short close-quarters dagger.
    Dagger,
    /// One-handed hatchet or axe.
    Hatchet,
}

impl WeaponKind {
    /// Slot order (1..13).
    pub const ALL: [WeaponKind; 13] = [
        WeaponKind::Rifle,
        WeaponKind::Pistol,
        WeaponKind::Shotgun,
        WeaponKind::Blade,
        WeaponKind::Sniper,
        WeaponKind::Coil,
        WeaponKind::Fists,
        WeaponKind::Great,
        WeaponKind::Dual,
        WeaponKind::Staff,
        WeaponKind::Spear,
        WeaponKind::Dagger,
        WeaponKind::Hatchet,
    ];
    pub fn from_slot(slot: u8) -> Option<Self> {
        Self::ALL.get((slot as usize).checked_sub(1)?).copied()
    }
    pub fn label(self) -> &'static str {
        match self {
            WeaponKind::Rifle => "Carbine",
            WeaponKind::Pistol => "Sidearm",
            WeaponKind::Shotgun => "Pump shotgun",
            WeaponKind::Blade => "Blade",
            WeaponKind::Sniper => "Marksman rifle",
            WeaponKind::Coil => "Coil gun",
            WeaponKind::Fists => "Fists",
            WeaponKind::Great => "Great sword",
            WeaponKind::Dual => "Dual blades",
            WeaponKind::Staff => "Quarterstaff",
            WeaponKind::Spear => "Spear",
            WeaponKind::Dagger => "Dagger",
            WeaponKind::Hatchet => "Hatchet",
        }
    }
    pub fn is_gun(self) -> bool {
        self.arms().is_none()
    }
    /// Hand to hand with this? `None` for guns.
    pub fn arms(self) -> Option<Arms> {
        match self {
            WeaponKind::Fists => Some(Arms::Fists),
            WeaponKind::Blade => Some(Arms::Blade),
            WeaponKind::Great => Some(Arms::Great),
            WeaponKind::Dual => Some(Arms::Dual),
            WeaponKind::Staff => Some(Arms::Staff),
            WeaponKind::Spear => Some(Arms::Spear),
            WeaponKind::Dagger => Some(Arms::Dagger),
            WeaponKind::Hatchet => Some(Arms::Hatchet),
            _ => None,
        }
    }
}

/// Who fired a projectile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shooter {
    Player,
    Enemy(usize),
}

impl Shooter {
    pub fn id(self) -> u64 {
        match self {
            Shooter::Player => PLAYER_ID,
            Shooter::Enemy(i) => ENEMY_ID_BASE + i as u64 * 8,
        }
    }
}

pub const PLAYER_ID: u64 = 1;
pub const ENEMY_ID_BASE: u64 = 1000;
pub const PLATE_ID_BASE: u64 = 9000;

/// A damageable sphere this tick (enemy body part, range plate, player).
#[derive(Clone, Copy, Debug)]
pub struct HitSphere {
    pub id: u64,
    pub center: Vec3,
    pub radius: f32,
    pub zone: HitZone,
    pub surface: SurfaceMaterial,
}

impl HitSphere {
    fn target(&self) -> BallisticTarget {
        BallisticTarget { entity_id: self.id, center: self.center, radius: self.radius, hit_zone: self.zone, surface: self.surface, health: 1.0e6 }
    }
}

/// Outcome of a projectile step that the combat layer turns into damage + FX.
#[derive(Clone, Copy, Debug)]
pub enum ShotEvent {
    Hit { shooter: Shooter, target: u64, zone: HitZone, point: Vec3, dir: Vec3, damage: f32, surface: SurfaceMaterial },
    Impact { shooter: Shooter, hit: WorldHit, dir: Vec3, ricochet: bool, speed: f32 },
}

/// One bullet / pellet in flight.
#[derive(Clone, Debug)]
pub struct Bullet {
    pub proj: Projectile,
    pub shooter: Shooter,
    /// Tracer round (every 3rd rifle round, every enemy round).
    pub tracer: bool,
    /// Position one step ago (tracer tail).
    pub tail: Vec3,
    /// Where the tracer visually starts (the muzzle, not the eye).
    pub visual_origin: Vec3,
    /// Blend from the visual muzzle origin onto the true eye-line path.
    pub visual_blend: f32,
    /// Where the round really started (the eye for player shots).
    pub spawn: Vec3,
}

impl Bullet {
    /// Visual head position (converges from muzzle to the ballistic path over ~12 m).
    pub fn visual_head(&self) -> Vec3 {
        let k = (1.0 - self.visual_blend).max(0.0);
        self.proj.position + (self.visual_origin - self.spawn) * k
    }

    fn new(proj: Projectile, shooter: Shooter, tracer: bool, muzzle: Vec3) -> Self {
        let p = proj.position;
        Self { tail: p, proj, shooter, tracer, visual_origin: muzzle, visual_blend: 0.0, spawn: p }
    }
}

/// All projectiles in flight plus the hitbox history ring.
#[derive(Debug)]
pub struct Ballistics {
    pub solver: VoyagerBallisticSolver,
    pub bullets: Vec<Bullet>,
    pub history: HitboxHistoryRing,
    pub tick: u64,
}

impl Default for Ballistics {
    fn default() -> Self {
        Self { solver: VoyagerBallisticSolver::with_gravity(Vec3::new(0.0, -GRAVITY, 0.0)), bullets: Vec::new(), history: HitboxHistoryRing::new(32), tick: 0 }
    }
}

impl Ballistics {
    /// Spawn the projectiles of one fired shot. `aim` is the unit direction the
    /// round leaves along (spread already applied for single projectiles).
    #[allow(clippy::too_many_arguments)]
    pub fn fire(&mut self, spec_owner: &VoyagerWeaponController, shooter: Shooter, eye: Vec3, aim: Vec3, muzzle: Vec3, shot_sequence: u32, spread_deg: f32, tracer: bool) {
        let origin = VoyagerShotOrigin { shooter_id: shooter.id(), muzzle_position: eye, aim_direction: aim, tick: self.tick };
        let pellet_spread = if spec_owner.spec.pellets_per_shot > 1 { spread_deg } else { 0.0 };
        for proj in self.solver.spawn_shot_projectiles(&spec_owner.spec, origin, shot_sequence, pellet_spread) {
            self.bullets.push(Bullet::new(proj, shooter, tracer, muzzle));
        }
    }

    /// Spawn a raw projectile (enemy weapons, tests).
    pub fn spawn(&mut self, mut proj: Projectile, shooter: Shooter, tracer: bool, muzzle: Vec3) {
        proj.owner_id = shooter.id();
        self.bullets.push(Bullet::new(proj, shooter, tracer, muzzle));
    }

    /// Advance every projectile one 120 Hz tick. `player_targets` are hit by
    /// enemy rounds, `world_targets` (enemies, plates) by the player's.
    pub fn step(&mut self, world: &dyn WorldQuery, world_targets: &[HitSphere], player_targets: &[HitSphere], time: f32) -> Vec<ShotEvent> {
        self.tick += 1;
        self.history.record_tick(self.tick, world_targets.iter().map(HitSphere::target).collect());
        let solver: &BallisticSolver = &self.solver.inner;
        let mut out = Vec::new();
        let mut pt: Vec<BallisticTarget> = player_targets.iter().map(HitSphere::target).collect();
        let mut wt: Vec<BallisticTarget> = world_targets.iter().map(HitSphere::target).collect();
        for b in &mut self.bullets {
            if !b.proj.alive {
                continue;
            }
            b.tail = b.visual_head();
            // Predict this tick's segment exactly as the solver integrates it,
            // and hand the first terrain / prop crossing over as an obstacle.
            let v = b.proj.velocity;
            let (_, end) = solver.predict_step(&b.proj, DT);
            let whit = segment_world(world, b.proj.position, end, time);
            let obstacles: Vec<_> = whit.iter().map(WorldHit::obstacle).collect();
            let targets: &mut [BallisticTarget] = match b.shooter {
                Shooter::Player => &mut wt,
                Shooter::Enemy(_) => &mut pt,
            };
            let dir = v.normalize_or_zero();
            let speed = v.length();
            let events = solver.step_projectile(self.tick, &mut b.proj, DT, &obstacles, targets);
            b.visual_blend = (b.visual_blend + speed * DT / 12.0).min(1.0);
            for e in events {
                match e {
                    BallisticEvent::TargetHit { target_id, hit_zone, surface, point, damage, .. } => {
                        out.push(ShotEvent::Hit { shooter: b.shooter, target: target_id, zone: hit_zone, point, dir, damage, surface });
                    }
                    BallisticEvent::Ricocheted { point, .. } => {
                        if let Some(h) = whit {
                            out.push(ShotEvent::Impact { shooter: b.shooter, hit: WorldHit { point, ..h }, dir, ricochet: true, speed });
                        }
                    }
                    BallisticEvent::Stopped { point, .. } => {
                        if let Some(h) = whit {
                            out.push(ShotEvent::Impact { shooter: b.shooter, hit: WorldHit { point, ..h }, dir, ricochet: false, speed });
                        }
                    }
                    BallisticEvent::Penetrated { entry_point, .. } => {
                        if let Some(h) = whit {
                            out.push(ShotEvent::Impact { shooter: b.shooter, hit: WorldHit { point: entry_point, ..h }, dir, ricochet: false, speed });
                        }
                    }
                }
            }
            if b.proj.position.y < -60.0 {
                b.proj.alive = false;
            }
        }
        self.bullets.retain(|b| b.proj.alive);
        out
    }

    /// Instant hitscan against the hitbox history (melee-range shotgun
    /// pellets and the "rewind" check of the hit history): returns the first
    /// recorded hitbox along the ray at `tick`, if it is closer than the world.
    pub fn hitscan(&self, world: &dyn WorldQuery, o: Vec3, d: Vec3, max_t: f32, damage: f32, time: f32) -> Option<(u64, HitZone, Vec3, f32)> {
        let wall = super::raycast::raycast_world(world, o, d, max_t, time).map_or(max_t, |h| h.t);
        let hit = self.history.rewind_raycast(self.tick, o, d, wall, damage)?;
        Some((hit.target_id, hit.hit_zone, hit.point, hit.damage))
    }
}

/// One firearm in the player's hands.
#[derive(Debug)]
pub struct Gun {
    pub kind: WeaponKind,
    pub ctl: VoyagerWeaponController,
    pub geo: GunGeometry,
    /// Mirrored, for the first-person view.
    pub mesh: Arc<Mesh>,
    /// For a hand in the world.
    pub in_hand: Arc<Mesh>,
    /// Andreas's model for this gun, when the SupraSurfer models are present
    /// (`geo` then comes from it: the real muzzle, grip and sights).
    pub model: Option<Arc<super::models::WeaponModel>>,
    pub arms: HyperFpsArmSolver,
    pub pose: HyperFpsPoseOutput,
    prev_recoil_deg: Vec2,
    pub rounds_fired: u32,
}

/// What a gun did this tick.
#[derive(Clone, Copy, Debug, Default)]
pub struct GunTick {
    pub fired: Option<(u32, f32)>,
    pub reload_started: Option<f32>,
    pub reloaded: bool,
    pub dry: bool,
    /// Camera recoil delta this tick (radians: x yaw right, y pitch up).
    pub look_kick: Vec2,
}

impl Gun {
    pub fn new(kind: WeaponKind) -> Self {
        Self::with_model(kind, super::models::load(kind))
    }

    pub(super) fn with_model(kind: WeaponKind, model: Option<Arc<super::models::WeaponModel>>) -> Self {
        let made = super::guns::made(kind);
        let (arch, reserve) = match kind {
            WeaponKind::Rifle => (VoyagerWeaponArchetype::Carbine, 150),
            WeaponKind::Pistol => (VoyagerWeaponArchetype::Sidearm, 75),
            WeaponKind::Sniper => (VoyagerWeaponArchetype::SniperRifle, 30),
            WeaponKind::Coil => (VoyagerWeaponArchetype::ElectricGun, 200),
            _ => (VoyagerWeaponArchetype::Shotgun, 32),
        };
        let geo = model.as_ref().map_or(made.geo, |m| m.geo);
        let mut ctl = VoyagerWeaponController::new(arch, reserve);
        // A handgun works semi-auto; rifle stays on full-auto by default.
        if kind == WeaponKind::Shotgun {
            ctl.spec.recoil_pattern_deg = vec![[0.4, 5.5], [-0.5, 5.8]];
        }
        let mut profile = HyperFpsMotionProfile::default();
        let ads_eye = match kind {
            WeaponKind::Rifle => 0.2,
            WeaponKind::Pistol => 0.36,
            WeaponKind::Sniper => 0.17,
            _ => 0.24,
        };
        profile.sight_anchor_offset = Vec3::new(0.0, -geo.sight.y, ads_eye - geo.sight.z);
        profile.hip_offset = match kind {
            WeaponKind::Rifle => Vec3::new(0.12, -0.17, 0.22),
            WeaponKind::Pistol => Vec3::new(0.11, -0.15, 0.27),
            WeaponKind::Sniper => Vec3::new(0.13, -0.18, 0.18),
            _ => Vec3::new(0.12, -0.18, 0.22),
        };
        profile.support_grip_offset = geo.support_grip;
        profile.settings.min_eye_distance_m = 0.1;
        profile.settings.max_eye_distance_m = 0.4;
        if kind == WeaponKind::Pistol {
            profile.recoil_kick_angular_deg = Vec3::new(60.0, 4.0, -8.0);
            profile.recoil_kick_linear = Vec3::new(0.0, 0.12, -0.35);
        } else if kind == WeaponKind::Shotgun || kind == WeaponKind::Sniper {
            profile.recoil_kick_angular_deg = Vec3::new(95.0, 10.0, -10.0);
            profile.recoil_kick_linear = Vec3::new(0.0, 0.1, -1.4);
        }
        let arms = HyperFpsArmSolver::new(profile);
        let pose = arms.sample_pose(&HyperFpsInputState::default());
        Self { kind, ctl, geo, mesh: made.view.clone(), in_hand: made.world.clone(), model, arms, pose, prev_recoil_deg: Vec2::ZERO, rounds_fired: 0 }
    }

    /// Stance modifiers from the body state: moving / airborne / crouched.
    pub fn stance(speed: f32, grounded: bool, crouched: bool, sprinting: bool) -> VoyagerStanceModifiers {
        let mut s = VoyagerStanceModifiers::default();
        let move_k = 1.0 + (speed / 5.0).min(1.6) * 0.9;
        s.spread_multiplier = move_k * if grounded { 1.0 } else { 2.4 } * if crouched { 0.72 } else { 1.0 };
        s.recoil_multiplier = if crouched { 0.8 } else { 1.0 };
        s.sway_multiplier = move_k;
        s.ads_speed_multiplier = if sprinting { 0.6 } else { 1.0 };
        s
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tick(&mut self, trigger: bool, ads: bool, reload: bool, stance: VoyagerStanceModifiers, velocity: Vec3, look: Vec2, grounded: bool, sprinting: bool, crouching: bool, can_fire: bool) -> GunTick {
        let mut out = GunTick::default();
        let input = VoyagerWeaponInput { trigger_held: trigger && can_fire && !sprinting, ads_held: ads && !sprinting, reload_pressed: reload, cycle_fire_mode_pressed: false, stance_modifiers: stance };
        for e in self.ctl.tick(DT, input) {
            match e {
                VoyagerWeaponEvent::Fired { shot_sequence, spread_deg, .. } => {
                    out.fired = Some((shot_sequence, spread_deg));
                    self.rounds_fired += 1;
                    let scale = match self.kind {
                        WeaponKind::Shotgun | WeaponKind::Sniper => 1.6,
                        WeaponKind::Pistol => 0.8,
                        _ => 0.55,
                    };
                    self.arms.notify_shot(scale * (1.0 - 0.45 * self.ctl.ads_alpha));
                }
                VoyagerWeaponEvent::ReloadStarted { duration_s, .. } => out.reload_started = Some(duration_s),
                VoyagerWeaponEvent::ReloadCompleted { .. } => out.reloaded = true,
                VoyagerWeaponEvent::DryFire => out.dry = true,
                _ => {}
            }
        }
        // camera recoil = change of the spring-recovered recoil angles
        let r = self.ctl.recoil_angles_deg;
        let d = r - self.prev_recoil_deg;
        self.prev_recoil_deg = r;
        out.look_kick = Vec2::new(d.x.to_radians(), d.y.to_radians());
        let arm_in = HyperFpsInputState {
            velocity,
            look_delta: look,
            grounded,
            aiming: self.ctl.ads_alpha > 0.5 || (ads && !sprinting),
            sprinting,
            crouching,
            ..Default::default()
        };
        self.pose = self.arms.step_fixed_120hz(&arm_in);
        out
    }

    /// Reload progress 0..1, if reloading.
    pub fn reload_progress(&self) -> Option<f32> {
        match self.ctl.reload_state {
            foreplay_fps::voyager_port::VoyagerReloadState::Reloading { elapsed_s, duration_s, .. } => Some((elapsed_s / duration_s.max(1e-3)).clamp(0.0, 1.0)),
            _ => None,
        }
    }

    /// Camera-space grip transform of the viewmodel (x right, y up, z forward),
    /// with the reload dip and a wall-obstruction pull-back `obstruct` 0..1.
    pub fn viewmodel_local(&self, obstruct: f32) -> Mat4 {
        let p = self.pose;
        let mut off = p.weapon_offset;
        let rot = p.weapon_rotation_deg;
        let mut q = Quat::from_euler(bevy_math::EulerRot::YXZ, rot.y.to_radians(), -rot.x.to_radians(), rot.z.to_radians());
        if let Some(k) = self.reload_progress() {
            // tilt the weapon over and dip it, then bring it back
            let w = (k * std::f32::consts::PI).sin();
            q = q * Quat::from_rotation_z(-0.9 * w) * Quat::from_rotation_x(0.35 * w);
            off += Vec3::new(-0.03, -0.09, -0.02) * w;
        }
        if obstruct > 0.0 {
            q = q * Quat::from_rotation_x(-0.9 * obstruct) * Quat::from_rotation_y(0.5 * obstruct);
            off += Vec3::new(-0.02, -0.05, -0.12) * obstruct;
        }
        Mat4::from_rotation_translation(q, off)
    }
}

/// Camera basis (right, up, forward) from a view direction; world = eye + R*local.
pub fn camera_frame(eye: Vec3, dir: Vec3) -> Mat4 {
    let f = dir.normalize_or(Vec3::Z);
    let r = f.cross(Vec3::Y).normalize_or(Vec3::X);
    let u = r.cross(f);
    Mat4::from_cols(r.extend(0.0), u.extend(0.0), f.extend(0.0), eye.extend(1.0))
}

/// Random direction inside a cone of half-angle `deg` around `dir`
/// (uniform over the cap, as the solver's pellet disc does).
pub fn cone_sample(dir: Vec3, deg: f32, rng: &mut SplitMix64) -> Vec3 {
    let f = dir.normalize_or(Vec3::Z);
    let r = f.cross(Vec3::Y).normalize_or(Vec3::X);
    let u = r.cross(f);
    let ang = deg.max(0.0).to_radians() * rng.next_f32_unit().sqrt();
    let phi = rng.next_f32_unit() * std::f32::consts::TAU;
    (f * ang.cos() + (r * phi.cos() + u * phi.sin()) * ang.sin()).normalize()
}

/// The `WorldHitKind` a hit is made of, as a small label for FX choice.
pub fn is_soft(kind: WorldHitKind) -> bool {
    use foreplay_gameplay::Surface::*;
    matches!(kind, WorldHitKind::Terrain(Dirt | Grass | Sand | Shallows))
}

#[cfg(test)]
mod tests {
    use super::super::raycast::test_world::FlatWorld;
    use super::*;

    #[test]
    fn ballistic_drop_matches_analytic_in_vacuum() {
        let world = FlatWorld::new(-1000.0);
        let mut b = Ballistics::default();
        let v0 = 400.0;
        let mut p = Projectile::new(1, 1, Vec3::new(0.0, 100.0, 0.0), Vec3::Z, v0, 30.0, 500.0);
        p.drag_k = 0.0;
        p.max_lifetime = 10.0;
        b.spawn(p, Shooter::Player, false, Vec3::ZERO);
        let n = 120; // one second
        for _ in 0..n {
            b.step(&world, &[], &[], 0.0);
        }
        let t = n as f32 * DT;
        let q = b.bullets[0].proj.position;
        let analytic_drop = 0.5 * GRAVITY * t * t;
        assert!((100.0 - q.y - analytic_drop).abs() < 1e-3, "drop {} vs {}", 100.0 - q.y, analytic_drop);
        assert!((q.z - v0 * t).abs() < 1e-2);
    }

    #[test]
    fn drag_slows_and_steepens_the_carbine_round() {
        let world = FlatWorld::new(-1000.0);
        let mut b = Ballistics::default();
        let gun = Gun::new(WeaponKind::Rifle);
        b.fire(&gun.ctl, Shooter::Player, Vec3::new(0.0, 100.0, 0.0), Vec3::Z, Vec3::ZERO, 1, 0.0, true);
        for _ in 0..60 {
            b.step(&world, &[], &[], 0.0);
        }
        let pr = &b.bullets[0].proj;
        assert!(pr.velocity.length() < gun.ctl.spec.muzzle_speed_mps * 0.95);
        // quadratic drag also bleeds vertical speed, so the drop over 0.5 s stays just under the vacuum value...
        let t = 0.5;
        let drop = 100.0 - pr.position.y;
        let v0 = gun.ctl.spec.muzzle_speed_mps;
        assert!(drop < 0.5 * GRAVITY * t * t && drop > 0.5 * GRAVITY * t * t * 0.9, "drop {drop}");
        assert!(pr.position.z < v0 * t);
        // ...but at the same distance downrange the slowed round has fallen further than a vacuum round would
        let t_vac = pr.position.z / v0;
        assert!(drop > 0.5 * GRAVITY * t_vac * t_vac * 1.1, "drop {drop} vs vacuum {}", 0.5 * GRAVITY * t_vac * t_vac);
    }

    #[test]
    fn bullet_hits_sphere_and_reports_damage_zone() {
        let world = FlatWorld::new(0.0);
        let mut b = Ballistics::default();
        let gun = Gun::new(WeaponKind::Rifle);
        b.fire(&gun.ctl, Shooter::Player, Vec3::new(0.0, 1.5, 0.0), Vec3::Z, Vec3::ZERO, 1, 0.0, false);
        let target = [HitSphere { id: 4242, center: Vec3::new(0.0, 1.5, 40.0), radius: 0.3, zone: HitZone::Head, surface: SurfaceMaterial::Metal }];
        let mut hits = Vec::new();
        for _ in 0..30 {
            hits.extend(b.step(&world, &target, &[], 0.0));
        }
        let hit = hits.iter().find_map(|e| if let ShotEvent::Hit { target, damage, zone, .. } = e { Some((*target, *damage, *zone)) } else { None }).expect("hit");
        assert_eq!(hit.0, 4242);
        assert_eq!(hit.2, HitZone::Head);
        assert!(hit.1 > gun.ctl.spec.base_damage * 2.0, "head multiplier");
    }

    #[test]
    fn ground_stops_a_round() {
        let world = FlatWorld::new(0.0);
        let mut b = Ballistics::default();
        let gun = Gun::new(WeaponKind::Pistol);
        b.fire(&gun.ctl, Shooter::Player, Vec3::new(0.0, 1.5, 0.0), Vec3::new(0.0, -0.5, 1.0).normalize(), Vec3::ZERO, 1, 0.0, false);
        let mut ev = Vec::new();
        for _ in 0..20 {
            ev.extend(b.step(&world, &[], &[], 0.0));
        }
        assert!(ev.iter().any(|e| matches!(e, ShotEvent::Impact { .. })));
        assert!(b.bullets.is_empty() || b.bullets[0].proj.position.y > -0.01);
    }

    #[test]
    fn dragged_round_crossing_ground_under_implicit_drag_reports_impact() {
        let world = FlatWorld::new(0.0);
        let mut b = Ballistics::default();
        // With v0 = -600 m/s, drag_k = 0.05, DT = 1/120 s:
        //   explicit drag predicts dy ≈ -4.375 m (stops above y=0 from y=4.44)
        //   implicit drag integrates dy ≈ -4.500 m (crosses y=0 to y≈-0.06)
        let mut p = Projectile::new(1, 1, Vec3::new(0.0, 4.44, 0.0), Vec3::NEG_Y, 600.0, 30.0, 500.0);
        p.drag_k = 0.05;
        p.max_lifetime = 2.0;
        b.spawn(p, Shooter::Player, false, Vec3::ZERO);
        let ev = b.step(&world, &[], &[], 0.0);
        assert!(
            ev.iter().any(|e| matches!(e, ShotEvent::Impact { .. })),
            "surface crossed by implicit-drag step must not be missed: ev={ev:?}, pos={:?}",
            b.bullets[0].proj.position
        );
    }

    #[test]
    fn full_auto_empties_magazine_then_reloads() {
        let mut g = Gun::new(WeaponKind::Rifle);
        let st = VoyagerStanceModifiers::default();
        let mut shots = 0;
        for _ in 0..(120 * 4) {
            if g.tick(true, false, false, st, Vec3::ZERO, Vec2::ZERO, true, false, false, true).fired.is_some() {
                shots += 1;
            }
        }
        assert_eq!(shots, 30, "30 rounds (29 + chambered)");
        let t = g.tick(false, false, true, st, Vec3::ZERO, Vec2::ZERO, true, false, false, true);
        assert!(t.reload_started.is_some());
        let mut done = false;
        for _ in 0..(120 * 3) {
            done |= g.tick(false, false, false, st, Vec3::ZERO, Vec2::ZERO, true, false, false, true).reloaded;
        }
        assert!(done);
        assert_eq!(g.ctl.total_loaded_rounds(), 30);
    }
}
