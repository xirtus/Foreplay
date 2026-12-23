//! Hostiles: hover drones and ground raiders.
//!
//! Decisions come from a `foreplay_ai::utility::UtilityBrain` reading a
//! `Blackboard` (distance, line of sight, alertness, health, attack token);
//! attack tokens come from `foreplay_ai::tactics::CombatSlotAllocator` so
//! raiders take turns instead of dog-piling. Health / posture / poise use
//! `foreplay_abilities::duel` exactly like the player, guns are
//! `VoyagerWeaponController`s and the raider's machete is a
//! `VoyagerMeleeController`.

use super::raycast::line_of_sight;
use super::weapons::{HitSphere, Shooter, DT, ENEMY_ID_BASE};
use bevy_math::{Vec2, Vec3};
use foreplay_abilities::duel::{AtbGauge, DuelState, PoiseAndHyperarmor, PoiseStagger, PostureState};
use foreplay_ai::tactics::{CombatSlotAllocator, CombatSlotKind, SlotRequestOutcome};
use foreplay_ai::utility::{Consideration, ResponseCurve, UtilityAction, UtilityBrain};
use foreplay_ai::{Blackboard, EntityId};
use foreplay_fps::ballistics::{HitZone, Projectile, SurfaceMaterial};
use foreplay_fps::heroic_combat::SplitMix64;
use foreplay_fps::voyager_port::{VoyagerMeleeController, VoyagerMeleeKind, VoyagerStanceModifiers, VoyagerWeaponArchetype, VoyagerWeaponController, VoyagerWeaponEvent, VoyagerWeaponInput};
use foreplay_gameplay::WorldQuery;
use foreplay_motion::combat::Arms;
use super::fight::Fighter;
use super::melee::MoveId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnemyKind {
    Drone,
    Raider,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Life {
    Alive,
    /// Seconds since death (ragdoll-lite fall, then lies there).
    Dying(f32),
}

/// Current high-level behaviour picked by the brain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Behaviour {
    Patrol,
    Chase,
    Shoot,
    Strafe,
    Melee,
    Retreat,
}

impl Behaviour {
    fn from_id(id: &str) -> Self {
        match id {
            "chase" => Behaviour::Chase,
            "shoot" => Behaviour::Shoot,
            "strafe" => Behaviour::Strafe,
            "melee" => Behaviour::Melee,
            "retreat" => Behaviour::Retreat,
            _ => Behaviour::Patrol,
        }
    }
}

/// The pose a raider was last drawn in, to fall from.
pub struct Limp {
    pub sk: std::sync::Arc<crate::play::hero::skin::Character>,
    pub globals: crate::play::hero::rig::Globals,
    pub model: bevy_math::Mat4,
}

impl std::fmt::Debug for Limp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Limp")
    }
}

/// Ticks of a raider's blow: wind-up (the telegraph), landing, recovery.
const BLOW: [f32; 3] = [54.0, 8.0, 52.0];

/// One hostile.
#[derive(Debug)]
pub struct Enemy {
    pub kind: EnemyKind,
    pub home: Vec3,
    /// Feet (raider) or body centre (drone).
    pub pos: Vec3,
    pub vel: Vec3,
    pub yaw: f32,
    /// Drone body tilt (x = pitch forward, y = roll right).
    pub tilt: Vec2,
    pub duel: DuelState,
    pub life: Life,
    pub behaviour: Behaviour,
    brain: UtilityBrain,
    bb: Blackboard,
    pub gun: VoyagerWeaponController,
    pub melee: VoyagerMeleeController,
    /// Melee windup ticks left (telegraph), then the blade lands.
    pub windup: u32,
    pub swing_anim: f32,
    /// Seconds the player has been continuously known.
    pub alert: f32,
    pub last_seen: Option<Vec3>,
    burst: f32,
    accuracy: f32,
    pub gait: f32,
    pub stagger: f32,
    pub hit_flash: f32,
    pub death_dir: Vec3,
    pub dead_time: f32,
    strafe_sign: f32,
    pub rotor_phase: f32,
    patrol_t: f32,
    think: u32,
    rng: SplitMix64,
    /// Raiders go limp through `play::ragdoll` when killed or run over.
    pub ragdoll: Option<crate::play::ragdoll::Ragdoll>,
    /// Hit flinch (torso pitch back, roll) and its rate: a damped spring.
    pub flinch: Vec2,
    flinch_v: Vec2,
    /// Cover spot being used (raiders), and the peek cycle clock.
    pub cover: Option<Vec3>,
    cover_think: f32,
    peek_t: f32,
    /// Crouched behind cover this tick (lower hit spheres, posing).
    pub ducked: bool,
    since_hit: f32,
    /// The body in hand to hand, and the blow under way with its tick.
    pub fight: Fighter,
    pub arms: Arms,
    blow: Option<(MoveId, u32)>,
    blows: u32,
    pub limp: Option<Limp>,
    /// Up or down to what it aims at.
    pub aim_pitch: f32,
}

/// Bind skeleton the raider ragdolls are built on.
pub fn raider_skeleton() -> &'static crate::play::hero::rig::Skeleton {
    static SK: std::sync::OnceLock<crate::play::hero::rig::Skeleton> = std::sync::OnceLock::new();
    SK.get_or_init(|| crate::play::hero::rig::Skeleton::new(crate::play::hero::rig::Proportions::andreas()))
}

/// What an enemy wants the combat layer to do this tick.
#[derive(Clone, Debug)]
pub enum EnemyAct {
    Fire { proj: Projectile, muzzle: Vec3 },
    /// The machete lands now: hits the player if still in reach and in front.
    Strike { from: Vec3, facing: Vec3, reach: f32, damage: f32 },
    /// Wind-up started (telegraph: HUD cue + parry timing).
    Telegraph,
}

/// What the enemies see of the player this tick.
#[derive(Clone, Copy, Debug)]
pub struct PlayerView {
    pub feet: Vec3,
    pub chest: Vec3,
    pub vel: Vec3,
    pub alive: bool,
    /// Player made noise this tick (gunshot) heard within this radius.
    pub noise_radius: f32,
}

fn curve_rising(steep: f64, mid: f64) -> ResponseCurve {
    ResponseCurve::Logistic { steepness: steep, midpoint: mid }
}

fn cons(key: &str, lo: f64, hi: f64, curve: ResponseCurve, invert: bool) -> Consideration {
    Consideration { blackboard_key: key.into(), min_input: lo, max_input: hi, curve, invert }
}

fn act(id: &str, w: f64, prio: i32, c: Vec<Consideration>) -> UtilityAction {
    UtilityAction { id: id.into(), base_weight: w, inertia_bonus: 0.12, priority: prio, considerations: c }
}

fn build_brain(kind: EnemyKind) -> UtilityBrain {
    let mut b = UtilityBrain::new();
    b.switch_threshold = 0.08;
    let step = ResponseCurve::Step { threshold: 0.5, low: 0.0, high: 1.0 };
    let linear = ResponseCurve::Linear { slope: 1.0, intercept: 0.0 };
    b.add_action(act("patrol", 0.25, 0, vec![]));
    // chase when alerted and far or without sight
    b.add_action(act("chase", 0.9, 1, vec![cons("alert", 0.0, 1.0, step, false), cons("dist", 0.0, 60.0, curve_rising(10.0, if kind == EnemyKind::Raider { 0.45 } else { 0.5 }), false)]));
    b.add_action(act("chase_blind", 0.7, 1, vec![cons("alert", 0.0, 1.0, step, false), cons("los", 0.0, 1.0, step, true)]));
    // shoot: alerted, visible, in range, holding a ranged token
    b.add_action(act(
        "shoot",
        1.0,
        3,
        vec![
            cons("alert", 0.0, 1.0, step, false),
            cons("los", 0.0, 1.0, step, false),
            cons("dist", 0.0, 60.0, ResponseCurve::Quadratic { exponent: 2.0, slope: -4.0, x_shift: 0.45, y_shift: 1.0 }, false),
            cons("ranged_token", 0.0, 1.0, step, false),
        ],
    ));
    b.add_action(act("strafe", 0.6, 2, vec![cons("alert", 0.0, 1.0, step, false), cons("los", 0.0, 1.0, step, false), cons("dist", 0.0, 60.0, curve_rising(12.0, 0.6), true)]));
    if kind == EnemyKind::Raider {
        b.add_action(act("melee", 1.3, 5, vec![cons("alert", 0.0, 1.0, step, false), cons("dist", 0.0, 6.0, curve_rising(-14.0, 0.5), false), cons("melee_token", 0.0, 1.0, step, false)]));
    }
    b.add_action(act("retreat", 1.1, 4, vec![cons("alert", 0.0, 1.0, step, false), cons("health", 0.0, 1.0, linear, true), cons("health", 0.0, 1.0, ResponseCurve::Step { threshold: 0.3, low: 1.0, high: 0.0 }, false)]));
    // remap chase_blind onto chase in from_id
    b
}

impl Enemy {
    pub fn new(kind: EnemyKind, home: Vec3, seed: u64) -> Self {
        let (hp, posture, gun) = match kind {
            EnemyKind::Drone => (90.0, 1.0e9, VoyagerWeaponArchetype::Smg),
            EnemyKind::Raider => (140.0, 90.0, VoyagerWeaponArchetype::Carbine),
        };
        let mut duel = DuelState::new(hp, AtbGauge::default(), PostureState::new(posture, 14, 160));
        duel.poise = PoiseAndHyperarmor::new(if kind == EnemyKind::Drone { 30.0 } else { 45.0 }, 180, 0.6);
        let mut gun = VoyagerWeaponController::new(gun, 10_000);
        gun.set_fire_mode(foreplay_fps::voyager_port::VoyagerFireMode::Auto);
        let mut rng = SplitMix64::new(seed);
        Self {
            kind,
            home,
            pos: home,
            vel: Vec3::ZERO,
            yaw: rng.next_range_f32(-3.1, 3.1),
            tilt: Vec2::ZERO,
            duel,
            life: Life::Alive,
            behaviour: Behaviour::Patrol,
            brain: build_brain(kind),
            bb: Blackboard::new(),
            gun,
            melee: VoyagerMeleeController::new(VoyagerMeleeKind::Machette),
            windup: 0,
            swing_anim: 0.0,
            alert: 0.0,
            last_seen: None,
            burst: 0.0,
            accuracy: 0.0,
            gait: rng.next_f32_unit(),
            stagger: 0.0,
            hit_flash: 0.0,
            death_dir: Vec3::Z,
            dead_time: 0.0,
            strafe_sign: if seed.is_multiple_of(2) { 1.0 } else { -1.0 },
            rotor_phase: rng.next_f32_unit() * 6.0,
            patrol_t: rng.next_f32_unit() * 100.0,
            think: (seed % 15) as u32,
            rng,
            ragdoll: None,
            flinch: Vec2::ZERO,
            flinch_v: Vec2::ZERO,
            cover: None,
            cover_think: 0.0,
            peek_t: 0.0,
            ducked: false,
            since_hit: 10.0,
            fight: Fighter::paced(BLOW),
            arms: if (seed / 7919) % 4 == 3 { Arms::Great } else { Arms::Blade },
            blow: None,
            blows: seed as u32 % 5,
            limp: None,
            aim_pitch: 0.0,
        }
    }

    /// Its body as a ragdoll, from the pose it is in.
    fn fall(&mut self) -> crate::play::ragdoll::Ragdoll {
        self.fight.cue = None;
        self.blow = None;
        let vel = self.vel.with_y(0.0);
        match &self.limp {
            Some(l) => crate::play::ragdoll::Ragdoll::from_pose(&l.sk.sk, &l.globals, l.model, vel),
            None => crate::play::ragdoll::Ragdoll::standing(raider_skeleton(), self.pos, self.yaw, vel),
        }
    }

    /// Struck hand to hand by something going `dir`: it reels and steps back,
    /// unless it is in the middle of its own blow and keeps its poise.
    pub fn reel(&mut self, dir: Vec3, height: f32, power: f32) {
        if self.kind != EnemyKind::Raider || !self.alive() || self.ragdoll.is_some() || (self.windup > 0 && self.stagger <= 0.0) {
            return;
        }
        (self.blow, self.windup, self.vel) = (None, 0, Vec3::ZERO);
        self.fight.hurt(self.arms, self.pos, self.yaw, dir, self.pos.y + height, power);
    }

    pub fn alive(&self) -> bool {
        self.life == Life::Alive
    }

    pub fn entity(&self, idx: usize) -> EntityId {
        EntityId(ENEMY_ID_BASE + idx as u64 * 8)
    }

    /// Chest / sensor height used for sight lines and lock-on.
    pub fn center(&self) -> Vec3 {
        match self.kind {
            EnemyKind::Drone => self.pos,
            EnemyKind::Raider => self.pos + Vec3::Y * 1.2,
        }
    }

    pub fn right(&self) -> Vec3 {
        let f = self.forward();
        Vec3::new(-f.z, 0.0, f.x)
    }

    pub fn forward(&self) -> Vec3 {
        Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos())
    }

    /// Hit spheres this tick (id = enemy base id + part).
    pub fn hit_spheres(&self, idx: usize, out: &mut Vec<HitSphere>) {
        if !self.alive() {
            return;
        }
        let base = ENEMY_ID_BASE + idx as u64 * 8;
        let f = self.forward();
        let r = Vec3::new(f.z, 0.0, -f.x);
        match self.kind {
            EnemyKind::Drone => {
                out.push(HitSphere { id: base, center: self.pos, radius: 0.27, zone: HitZone::Torso, surface: SurfaceMaterial::Metal });
                out.push(HitSphere { id: base + 1, center: self.pos + f * 0.2 - Vec3::Y * 0.02, radius: 0.09, zone: HitZone::Vulnerable, surface: SurfaceMaterial::Glass });
                for k in 0..4 {
                    let a = std::f32::consts::FRAC_PI_4 + k as f32 * std::f32::consts::FRAC_PI_2;
                    let d = f * a.cos() + r * a.sin();
                    out.push(HitSphere { id: base + 2 + k, center: self.pos + d * 0.52 + Vec3::Y * 0.08, radius: 0.24, zone: HitZone::Limb, surface: SurfaceMaterial::Metal });
                }
            }
            EnemyKind::Raider => {
                let lean = f * self.stagger * 0.0 - Vec3::Y * if self.ducked { 0.55 } else { 0.0 };
                out.push(HitSphere { id: base, center: self.pos + Vec3::Y * 1.66 + lean, radius: 0.14, zone: HitZone::Head, surface: SurfaceMaterial::Flesh });
                out.push(HitSphere { id: base + 1, center: self.pos + Vec3::Y * 1.32 + lean, radius: 0.24, zone: HitZone::Torso, surface: SurfaceMaterial::Flesh });
                out.push(HitSphere { id: base + 2, center: self.pos + Vec3::Y * 1.0, radius: 0.22, zone: HitZone::Torso, surface: SurfaceMaterial::Flesh });
                for s in [-1.0f32, 1.0] {
                    out.push(HitSphere { id: base + 3 + (s > 0.0) as u64, center: self.pos + Vec3::Y * 0.5 + r * 0.11 * s, radius: 0.13, zone: HitZone::Limb, surface: SurfaceMaterial::Flesh });
                }
            }
        }
    }

    /// Bullet / blast damage. Returns true if this killed it.
    pub fn take_hit(&mut self, damage: f32, poise: f32, dir: Vec3) -> bool {
        if !self.alive() {
            return false;
        }
        self.duel.hp = (self.duel.hp - damage as f64).max(0.0);
        self.hit_flash = 0.12;
        self.since_hit = 0.0;
        // flinch away from the shot in the body frame
        let f = self.forward();
        let r = Vec3::new(f.z, 0.0, -f.x);
        let k = (damage / 25.0).clamp(0.3, 2.0);
        self.flinch_v += Vec2::new(dir.dot(f), dir.dot(r)) * 6.0 * k;
        self.alert = self.alert.max(6.0);
        let out = self.duel.poise.receive_poise_damage(poise as f64, 0);
        if out.stagger != PoiseStagger::None {
            self.stagger = out.stagger_ticks as f32 / 120.0;
            self.windup = 0;
            self.vel += dir * if self.kind == EnemyKind::Drone { 3.0 } else { 1.0 };
        }
        if self.kind == EnemyKind::Drone {
            self.vel += dir * damage * 0.03;
        }
        if self.duel.hp <= 0.0 {
            self.life = Life::Dying(0.0);
            self.death_dir = Vec3::new(dir.x, 0.0, dir.z).normalize_or(-self.forward());
            if self.kind == EnemyKind::Raider {
                let mut rd = self.fall();
                // The blow turns the chest, the knees give: it crumples rather
                // than flies.
                use crate::play::ragdoll::pt;
                rd.legs = 0.6;
                let dir = dir.normalize_or(Vec3::Z);
                rd.impulse(pt::CHEST, dir * (30.0 + damage * 0.6).min(90.0));
                let side = if dir.dot(self.right()) > 0.0 { [pt::L_KN, pt::R_KN] } else { [pt::R_KN, pt::L_KN] };
                rd.impulse(side[0], self.forward() * 26.0);
                rd.impulse(side[1], self.forward() * 14.0);
                self.ragdoll = Some(rd);
            }
            if self.kind == EnemyKind::Drone {
                self.vel += Vec3::new(dir.x, 2.0, dir.z) * 2.0;
            }
            return true;
        }
        false
    }

    /// Push the body physically (bullet zone, car, blast): goes into the
    /// ragdoll if it is down, otherwise knocks it over when `knockdown`.
    pub fn knock(&mut self, point: Vec3, impulse: Vec3, knockdown: bool) {
        if self.kind != EnemyKind::Raider {
            self.vel += impulse / 60.0;
            return;
        }
        if knockdown && self.ragdoll.is_none() {
            self.ragdoll = Some(self.fall());
        }
        if let Some(r) = self.ragdoll.as_mut() {
            let zone = crate::play::ragdoll::Zone::classify(self.pos, self.yaw, point, 1.82);
            r.hit(&crate::play::ragdoll::Hit { point, impulse, zone, knockdown: true });
        } else {
            self.vel += impulse.with_y(0.0) / 78.0;
            self.flinch_v += Vec2::new(impulse.dot(self.forward()), 0.0) * 0.05;
        }
    }

    /// Look for cover from `threat` within `radius`: a free spot where a
    /// crouched body is hidden but a standing one can see (peek and shoot).
    pub fn find_cover(&self, world: &dyn WorldQuery, threat: Vec3, radius: f32, time: f32) -> Option<Vec3> {
        let mut best: Option<(f32, Vec3)> = None;
        for ring in [4.0f32, 7.0, radius] {
            for k in 0..12 {
                let a = k as f32 / 12.0 * std::f32::consts::TAU + ring * 0.3;
                let p = self.pos + Vec3::new(a.cos(), 0.0, a.sin()) * ring;
                let g = world.height(p.x, p.z);
                let p = Vec3::new(p.x, g, p.z);
                if world.blocked(p, 0.35) || (g - self.pos.y).abs() > 1.5 || world.water(p.x, p.z, time).is_some_and(|w| w.height > g + 0.3) {
                    continue;
                }
                // hidden crouched, exposed standing (the cover is a low wall, a car, a rock)
                if line_of_sight(world, p + Vec3::Y * 0.85, threat, time) {
                    continue;
                }
                let peek = line_of_sight(world, p + Vec3::Y * 1.6, threat, time);
                let cost = p.distance(self.pos) + if peek { 0.0 } else { 6.0 };
                if best.is_none_or(|(c, _)| cost < c) {
                    best = Some((cost, p));
                }
            }
            if best.is_some() {
                break;
            }
        }
        best.map(|(_, p)| p)
    }

    /// One 120 Hz tick of perception, decision and motion.
    pub fn step(&mut self, idx: usize, world: &dyn WorldQuery, player: &PlayerView, slots: &mut CombatSlotAllocator, time: f32) -> Vec<EnemyAct> {
        let mut acts = Vec::new();
        self.hit_flash = (self.hit_flash - DT).max(0.0);
        self.since_hit += DT;
        // flinch spring (critically damped, ~0.3 s)
        let w = 16.0;
        let acc = -self.flinch * w * w - self.flinch_v * 2.0 * w;
        self.flinch_v += acc * DT;
        self.flinch += self.flinch_v * DT;
        self.flinch = self.flinch.clamp_length_max(0.9);
        self.rotor_phase += DT * if self.alive() { 70.0 } else { 70.0 * (1.0 - self.dead_time / 1.5).max(0.0) };
        if let Life::Dying(t) = self.life {
            self.step_dead(world, t, time);
            return acts;
        }
        if let Some(r) = self.ragdoll.as_mut() {
            // knocked over alive (car, blast): lie there, then stand back up
            r.step(world, time);
            let p = r.rest_point(world);
            self.pos = p;
            if r.still > 0.6 && r.time > 1.5 {
                self.ragdoll = None;
                self.vel = Vec3::ZERO;
            }
            return acts;
        }
        self.duel.step_tick();
        let ground = world.height(self.pos.x, self.pos.z);
        let eye = self.center();
        let to_p = player.chest - eye;
        let dist = to_p.length();

        // ---- perception: sight cone, close-range feel, gunshot hearing
        let fwd = self.forward();
        let flat = Vec3::new(to_p.x, 0.0, to_p.z).normalize_or_zero();
        let in_cone = flat.dot(fwd) > (if self.alert > 0.0 { -1.0 } else { 0.35 });
        let range = if self.alert > 0.0 { 90.0 } else { 55.0 };
        let mut sees = false;
        if player.alive && dist < range && (in_cone || dist < 6.0) && self.think.is_multiple_of(6) {
            sees = line_of_sight(world, eye, player.chest, time);
            self.bb.set_float("los", if sees { 1.0 } else { 0.0 });
        } else if !player.alive {
            self.bb.set_float("los", 0.0);
        }
        sees |= self.bb.get_float("los").unwrap_or(0.0) > 0.5 && dist < range;
        if sees {
            self.alert = 8.0;
            self.last_seen = Some(player.feet);
        } else if player.alive && dist < player.noise_radius {
            self.alert = self.alert.max(5.0);
            self.last_seen = Some(player.feet);
        } else {
            self.alert = (self.alert - DT).max(0.0);
        }
        if !player.alive {
            self.alert = 0.0;
        }

        // ---- tokens + decision at 8 Hz
        self.think = self.think.wrapping_add(1);
        if self.think.is_multiple_of(15) {
            let me = self.entity(idx);
            let ranged = self.alert > 0.0 && matches!(slots.request_slot(me, CombatSlotKind::Ranged, 1), SlotRequestOutcome::Granted { .. } | SlotRequestOutcome::AlreadyAssigned { .. });
            let melee = self.kind == EnemyKind::Raider && self.alert > 0.0 && dist < 7.0 && matches!(slots.request_slot(me, CombatSlotKind::Melee, 2), SlotRequestOutcome::Granted { .. } | SlotRequestOutcome::AlreadyAssigned { .. });
            self.bb.set_float("dist", dist as f64);
            self.bb.set_float("alert", if self.alert > 0.0 { 1.0 } else { 0.0 });
            self.bb.set_float("health", self.duel.hp / self.duel.max_hp);
            self.bb.set_float("ranged_token", ranged as i32 as f64);
            self.bb.set_float("melee_token", melee as i32 as f64);
            if let Some(d) = self.brain.select(&self.bb) {
                let id = if d.action_id == "chase_blind" { "chase" } else { d.action_id.as_str() };
                let b = Behaviour::from_id(id);
                if b != self.behaviour && b == Behaviour::Strafe {
                    self.strafe_sign = if self.rng.next_f32_unit() < 0.5 { -1.0 } else { 1.0 };
                }
                self.behaviour = b;
            }
        }

        // ---- locomotion targets
        let target = self.last_seen.unwrap_or(self.home);
        let to_t = Vec3::new(target.x - self.pos.x, 0.0, target.z - self.pos.z);
        let side = Vec3::new(flat.z, 0.0, -flat.x) * self.strafe_sign;
        self.patrol_t += DT;
        let patrol_pt = self.home + Vec3::new((self.patrol_t * 0.11).sin(), 0.0, (self.patrol_t * 0.07).cos()) * 7.0;
        let staggered = self.stagger > 0.0;
        self.stagger = (self.stagger - DT).max(0.0);
        let mut want = match self.behaviour {
            Behaviour::Patrol => (patrol_pt - self.pos).with_y(0.0).clamp_length_max(1.3),
            Behaviour::Chase => to_t.normalize_or_zero() * if self.kind == EnemyKind::Drone { 7.0 } else { 4.2 },
            Behaviour::Shoot => side * 0.9 + flat * if dist > 30.0 { 1.0 } else { 0.0 },
            Behaviour::Strafe => side * 2.6 + flat * if dist > 22.0 { 1.5 } else if dist < 9.0 { -1.5 } else { 0.0 },
            Behaviour::Melee => {
                if dist > 1.8 { flat * 4.6 } else { Vec3::ZERO }
            }
            Behaviour::Retreat => -flat * 3.6 + side * 1.2,
        };
        // cover: under fire or hurt, a raider in a gunfight moves to cover,
        // crouches, then peeks out to shoot
        self.ducked = false;
        if self.kind == EnemyKind::Raider && self.alert > 0.0 && matches!(self.behaviour, Behaviour::Shoot | Behaviour::Strafe | Behaviour::Retreat) {
            let pressed = self.since_hit < 3.0 || self.duel.hp < self.duel.max_hp * 0.7;
            self.cover_think -= DT;
            if pressed && self.cover_think <= 0.0 {
                self.cover_think = 1.5;
                let still_good = self.cover.is_some_and(|c| !line_of_sight(world, c + Vec3::Y * 0.85, player.chest, time));
                if !still_good {
                    self.cover = self.find_cover(world, player.chest, 12.0, time);
                }
            }
            if let Some(c) = self.cover {
                let to_c = (c - self.pos).with_y(0.0);
                if to_c.length() > 0.5 {
                    want = to_c.normalize() * 4.4;
                } else {
                    want = Vec3::ZERO;
                    self.peek_t += DT;
                    // 1.8 s down, 1.3 s up
                    self.ducked = self.peek_t.rem_euclid(3.1) < 1.8;
                }
            }
        } else {
            self.cover = None;
        }
        if staggered || self.windup > 0 {
            want *= 0.15;
        }

        // ---- hand to hand: the body steps where its move takes it
        let mut held_yaw = None;
        if self.kind == EnemyKind::Raider {
            let close = self.alert > 0.0 && ((self.behaviour == Behaviour::Melee && dist < 5.0) || dist < 2.6);
            if close {
                self.fight.keep_ready();
            }
            if staggered && self.windup == 0 {
                self.blow = None;
            }
            let arms = (close || self.blow.is_some() || self.fight.acting()).then_some(self.arms);
            let (go, face) = self.fight.step(arms, self.blow, None, false, false, self.pos, self.yaw, self.vel.with_y(0.0).length());
            if let Some((_, tick)) = &mut self.blow {
                *tick += 1;
                if *tick as f32 >= BLOW[0] + BLOW[1] + BLOW[2] {
                    self.blow = None;
                }
            }
            if self.fight.acting() {
                (want, self.vel) = (Vec3::ZERO, Vec3::ZERO);
                held_yaw = face;
                self.go(world, go, ground);
            }
        }

        // ---- facing
        let look = if self.alert > 0.0 && self.last_seen.is_some() { flat } else { want.normalize_or_zero() };
        if look.length_squared() > 0.01 {
            let want_yaw = look.x.atan2(look.z);
            let mut dy = want_yaw - self.yaw;
            dy = (dy + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            let rate = if self.windup > 0 { 2.5 } else { 7.0 };
            self.yaw += dy.clamp(-rate * DT, rate * DT);
        }
        self.yaw = held_yaw.unwrap_or(self.yaw);

        match self.kind {
            EnemyKind::Raider => self.move_raider(world, want, ground),
            EnemyKind::Drone => self.move_drone(world, want, player, time),
        }

        // ---- weapons
        let aiming = (self.behaviour == Behaviour::Shoot || (self.behaviour == Behaviour::Strafe && dist < 30.0) || (self.cover.is_some() && dist < 60.0)) && !self.ducked;
        if aiming && sees && !staggered && self.windup == 0 {
            self.accuracy = (self.accuracy + DT * 0.35).min(1.0);
            self.burst += DT;
        } else {
            self.accuracy = (self.accuracy - DT * 0.5).max(0.0);
            self.burst = 0.0;
        }
        let pitch = if aiming && sees { (to_p.y - 0.18).atan2(to_p.with_y(0.0).length()) } else { 0.0 };
        self.aim_pitch += (pitch - self.aim_pitch) * (8.0 * DT);
        let (on, cycle) = if self.kind == EnemyKind::Drone { (0.45, 1.6) } else { (0.35, 1.4) };
        let trigger = aiming && sees && (self.burst % cycle) < on && self.burst > 0.35;
        let input = VoyagerWeaponInput { trigger_held: trigger, reload_pressed: self.gun.total_loaded_rounds() == 0, stance_modifiers: VoyagerStanceModifiers::default(), ..Default::default() };
        for e in self.gun.tick(DT, input) {
            if let VoyagerWeaponEvent::Fired { .. } = e {
                let muzzle = self.muzzle();
                // lead the target, then miss by an error cone that shrinks with aim time
                let tof = dist / self.gun.spec.muzzle_speed_mps;
                let aim_pt = player.chest + player.vel * tof * 0.8 + Vec3::Y * (0.5 * 9.81 * tof * tof);
                let err_deg = (1.0 + dist * 0.045 + player.vel.length() * 0.22) * (1.6 - self.accuracy);
                let dir = super::weapons::cone_sample((aim_pt - muzzle).normalize_or(fwd), err_deg, &mut self.rng);
                let dmg = self.gun.spec.base_damage * if self.kind == EnemyKind::Drone { 0.32 } else { 0.42 };
                let mut proj = Projectile::new(0, Shooter::Enemy(idx).id(), muzzle, dir, self.gun.spec.muzzle_speed_mps, dmg, 200.0);
                proj.drag_k = self.gun.spec.drag_k;
                proj.max_lifetime = 2.5;
                acts.push(EnemyAct::Fire { proj, muzzle });
            }
        }

        // ---- machete: telegraphed windup, then the strike
        if self.kind == EnemyKind::Raider {
            let _ = self.melee.tick(DT, false);
            self.swing_anim = (self.swing_anim - DT * 3.0).max(0.0);
            if self.windup > 0 {
                self.windup -= 1;
                if self.windup == 0
                    && let Some(sw) = self.melee.tick(DT, true)
                {
                    self.swing_anim = 1.0;
                    acts.push(EnemyAct::Strike { from: self.pos, facing: self.forward(), reach: sw.kind.spec().reach_m, damage: sw.damage * 0.22 });
                    slots.release_slot(self.entity(idx));
                }
            } else if self.behaviour == Behaviour::Melee && dist < 2.4 && !staggered && self.melee.cooldown_s <= 0.0 {
                self.windup = BLOW[0] as u32;
                let id = [MoveId::Light1, MoveId::Heavy1, MoveId::Light2, MoveId::Light3, MoveId::Heavy2][self.blows as usize % 5];
                self.blows += 1;
                self.blow = Some((id, 0));
                self.fight.attack(self.arms, id, self.pos, self.yaw, Some((player.chest, 0.18)));
                acts.push(EnemyAct::Telegraph);
            }
        }
        acts
    }

    pub fn muzzle(&self) -> Vec3 {
        let f = self.forward();
        match self.kind {
            EnemyKind::Drone => self.pos + f * 0.34 - Vec3::Y * 0.16,
            EnemyKind::Raider => {
                let r = Vec3::new(f.z, 0.0, -f.x);
                self.pos + Vec3::Y * 1.38 + f * 0.75 + r * 0.12
            }
        }
    }

    fn move_raider(&mut self, world: &dyn WorldQuery, want: Vec3, ground: f32) {
        let accel = 14.0;
        let dv = (want - self.vel.with_y(0.0)).clamp_length_max(accel * DT);
        self.vel += dv;
        self.go(world, self.vel * DT, ground);
    }

    fn go(&mut self, world: &dyn WorldQuery, by: Vec3, ground: f32) {
        let mut next = self.pos + by;
        let push = world.push_out(next, 0.35);
        next.x += push.x;
        next.z += push.y;
        // do not walk into deep water or off cliffs
        let gh = world.height(next.x, next.z);
        let deep = world.water(next.x, next.z, 0.0).is_some_and(|w| w.height - gh > 0.9);
        if deep || (gh - ground).abs() > 1.2 {
            self.vel = Vec3::ZERO;
            return;
        }
        next.y = gh;
        let moved = (next - self.pos).with_y(0.0).length();
        self.gait = (self.gait + moved / 1.45).fract();
        self.pos = next;
    }

    fn move_drone(&mut self, world: &dyn WorldQuery, want: Vec3, player: &PlayerView, time: f32) {
        // hover over terrain / water with a look-ahead so it climbs before ridges
        let ahead = self.pos + self.vel * 0.8;
        let floor = world.height(self.pos.x, self.pos.z).max(world.height(ahead.x, ahead.z)).max(world.water(self.pos.x, self.pos.z, time).map_or(f32::MIN, |w| w.height));
        let alt = if self.alert > 0.0 { (player.feet.y + 4.5).max(floor + 3.0) } else { floor + 7.0 };
        let target_v = Vec3::new(want.x, (alt + (time * 1.3 + self.rotor_phase * 0.01).sin() * 0.4 - self.pos.y) * 2.2, want.z);
        let acc = ((target_v - self.vel) * 3.5).clamp_length_max(14.0);
        self.vel += acc * DT;
        self.vel *= 1.0 - 0.2 * DT;
        let mut next = self.pos + self.vel * DT;
        let push = world.push_out(next - Vec3::Y * 0.3, 0.7);
        next.x += push.x;
        next.z += push.y;
        next.y = next.y.max(world.height(next.x, next.z) + 0.6);
        self.pos = next;
        // bank into the acceleration (body frame)
        let f = self.forward();
        let r = Vec3::new(f.z, 0.0, -f.x);
        let t = Vec2::new(acc.dot(f), acc.dot(r)) * 0.045;
        self.tilt += (t.clamp_length_max(0.45) - self.tilt) * (6.0 * DT);
    }

    fn step_dead(&mut self, world: &dyn WorldQuery, t: f32, time: f32) {
        let t = t + DT;
        self.life = Life::Dying(t);
        self.dead_time = t;
        match self.kind {
            EnemyKind::Raider => {
                if let Some(r) = self.ragdoll.as_mut() {
                    if r.still < 3.0 {
                        r.step(world, time);
                    }
                    self.pos = r.rest_point(world);
                } else {
                    self.vel *= 0.9;
                    self.pos += self.vel.with_y(0.0) * DT;
                    self.pos.y = world.height(self.pos.x, self.pos.z);
                }
            }
            EnemyKind::Drone => {
                let g = world.height(self.pos.x, self.pos.z).max(world.water(self.pos.x, self.pos.z, time).map_or(f32::MIN, |w| w.height - 0.6));
                if self.pos.y > g + 0.25 {
                    self.vel.y -= 9.81 * DT;
                    self.vel *= 1.0 - 0.15 * DT;
                    self.yaw += DT * 7.0;
                    self.tilt += Vec2::new(0.9, 1.3) * DT;
                    self.pos += self.vel * DT;
                } else {
                    self.pos.y = g + 0.25;
                    self.vel = Vec3::ZERO;
                }
            }
        }
    }

    /// True the tick a falling drone hits the ground (crash FX).
    pub fn crashed(&self, world: &dyn WorldQuery) -> bool {
        self.kind == EnemyKind::Drone && matches!(self.life, Life::Dying(_)) && self.vel == Vec3::ZERO && self.pos.y <= world.height(self.pos.x, self.pos.z) + 0.3 && self.dead_time < 30.0
    }

    pub fn respawn(&mut self) {
        let seed = self.rng.next_u64();
        let mut fresh = Enemy::new(self.kind, self.home, seed);
        fresh.think = self.think;
        *self = fresh;
    }
}

#[cfg(test)]
mod tests {
    use super::super::raycast::test_world::FlatWorld;
    use super::*;

    fn view(p: Vec3) -> PlayerView {
        PlayerView { feet: p, chest: p + Vec3::Y * 1.3, vel: Vec3::ZERO, alive: true, noise_radius: 0.0 }
    }

    #[test]
    fn raider_spots_player_and_closes_in_then_attacks() {
        let w = FlatWorld::new(0.0);
        let mut e = Enemy::new(EnemyKind::Raider, Vec3::ZERO, 7);
        e.yaw = 0.0;
        let mut slots = CombatSlotAllocator::default();
        let p = Vec3::new(0.0, 0.0, 30.0);
        let mut fired = 0;
        let mut struck = 0;
        for i in 0..(120 * 20) {
            for a in e.step(0, &w, &view(p), &mut slots, i as f32 * DT) {
                match a {
                    EnemyAct::Fire { .. } => fired += 1,
                    EnemyAct::Strike { .. } => struck += 1,
                    EnemyAct::Telegraph => {}
                }
            }
            slots.step_tick();
        }
        assert!(e.alert > 0.0);
        assert!(fired > 0 || struck > 0, "raider engaged (fired {fired}, struck {struck})");
        assert!(e.pos.distance(p) < 30.0, "moved toward the player");
    }

    #[test]
    fn enemy_takes_damage_and_dies() {
        let mut e = Enemy::new(EnemyKind::Drone, Vec3::new(0.0, 5.0, 0.0), 3);
        let mut killed = false;
        let mut shots = 0;
        while !killed && shots < 100 {
            killed = e.take_hit(25.0, 10.0, Vec3::Z);
            shots += 1;
        }
        assert!(killed);
        assert_eq!(shots, 4, "90 hp drone dies to the 4th 25-damage hit");
        assert!(!e.alive());
        // it falls to the ground
        let w = FlatWorld::new(0.0);
        let mut slots = CombatSlotAllocator::default();
        for i in 0..600 {
            e.step(0, &w, &view(Vec3::new(50.0, 0.0, 0.0)), &mut slots, i as f32 * DT);
        }
        assert!(e.pos.y < 0.4);
        assert!(e.crashed(&w));
    }

    #[test]
    fn drone_hovers_above_ground() {
        let w = FlatWorld::new(3.0);
        let mut e = Enemy::new(EnemyKind::Drone, Vec3::new(0.0, 3.0, 0.0), 5);
        let mut slots = CombatSlotAllocator::default();
        for i in 0..(120 * 6) {
            e.step(0, &w, &view(Vec3::new(200.0, 3.0, 0.0)), &mut slots, i as f32 * DT);
        }
        assert!((e.pos.y - 10.0).abs() < 1.0, "hover alt {}", e.pos.y);
    }
}
