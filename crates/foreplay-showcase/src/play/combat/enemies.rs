//! Hostiles: hover drones and ground raiders.
//!
//! Eris decides (`foreplay_eris::cast`): what they notice, whose turn it is,
//! when to charge, hide, dodge or run, and what each of that costs in breath.
//! A raider then finds its way with `foreplay_gameplay::pilot` and moves with
//! the player's own Oxide body: it runs, vaults, climbs, leaps, rolls and
//! swims, and gets out of breath. Health / posture / poise use
//! `foreplay_abilities::duel` exactly like the player, guns are
//! `VoyagerWeaponController`s and the raider's machete is a
//! `VoyagerMeleeController`.

use super::raycast::line_of_sight;
use super::weapons::{HitSphere, Shooter, DT, ENEMY_ID_BASE};
use bevy_math::{Vec2, Vec3};
use foreplay_abilities::duel::{AtbGauge, DuelState, PoiseAndHyperarmor, PoiseStagger, PostureState};
use foreplay_ai::EntityId;
use foreplay_eris::cast::{Cast, Character, Deed, Ground, Noise, Order, Role, Who};
use foreplay_eris::inner::Feels;
use foreplay_fps::ballistics::{HitZone, Projectile, SurfaceMaterial};
use foreplay_fps::heroic_combat::SplitMix64;
use foreplay_fps::voyager_port::{VoyagerMeleeController, VoyagerMeleeKind, VoyagerStanceModifiers, VoyagerWeaponArchetype, VoyagerWeaponController, VoyagerWeaponEvent, VoyagerWeaponInput};
use foreplay_gameplay::oxide_body::OxideBody;
use foreplay_gameplay::{AnimState, Avatar, AvatarMode, Pilot, Want, WorldQuery};
use crate::play::traverse::{LimbIk, Traverse};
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

/// What Eris has it do, as far as guns, hands and poses care.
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
    fn of(deed: Deed) -> Self {
        match deed {
            Deed::Chase(_) | Deed::Search | Deed::LookInto => Behaviour::Chase,
            Deed::Shoot(_) => Behaviour::Shoot,
            Deed::Circle(_) | Deed::Dodge(_) => Behaviour::Strafe,
            Deed::Strike(_) => Behaviour::Melee,
            Deed::Hide | Deed::Flee => Behaviour::Retreat,
            _ => Behaviour::Patrol,
        }
    }
}

/// A raider's body: the player's rig with Oxide's vitals, and who steers it.
#[derive(Debug)]
pub struct Body {
    pub avatar: Avatar,
    pub oxide: OxideBody,
    pub pilot: Pilot,
    pub traverse: Traverse,
}

/// Breath a dodge and a blow take, of 100.
const ROLL_COST: f32 = 14.0;
const BLOW_COST: f32 = 7.0;

impl Body {
    fn new(at: Vec3, yaw: f32) -> Option<Self> {
        let mut oxide = OxideBody::new().map_err(|e| eprintln!("[raiders] Oxide registry: {e}")).ok()?;
        // Hits are counted by the duel; the vitals only tell what a fall did.
        oxide.vitals.shield = 0.0;
        Some(Self { avatar: Avatar::new(at, yaw), oxide, pilot: Pilot::default(), traverse: Traverse::default() })
    }

    fn spend(&mut self, breath: f32) {
        let v = &mut self.oxide.vitals;
        let _ = v.spend_stamina(breath.min(v.stamina));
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
    /// What Eris wants done now.
    pub order: Order,
    /// What shows on its face.
    pub feels: Feels,
    /// Nobody has thought for it yet.
    fresh: bool,
    /// The way past others, metres a second.
    around: Vec3,
    sees: bool,
    was: Deed,
    /// Seconds with the guard up: nobody strikes before the feet stand.
    set: f32,
    /// `None` for drones, and without the Oxide catalogs.
    pub body: Option<Box<Body>>,
    pub gun: VoyagerWeaponController,
    pub melee: VoyagerMeleeController,
    /// Melee windup ticks left (telegraph), then the blade lands.
    pub windup: u32,
    pub swing_anim: f32,
    /// Above 0 while it knows where the player is; fades as it grows unsure.
    /// Raise it to point the player out.
    pub alert: f32,
    knew: f32,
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
    rng: SplitMix64,
    /// Raiders go limp through `play::ragdoll` when killed or run over.
    pub ragdoll: Option<crate::play::ragdoll::Ragdoll>,
    /// Hit flinch (torso pitch back, roll) and its rate: a damped spring.
    pub flinch: Vec2,
    flinch_v: Vec2,
    /// Cover spot being used (raiders), and the peek cycle clock.
    pub cover: Option<Vec3>,
    peek_t: f32,
    /// Crouched behind cover this tick (lower hit spheres, posing).
    pub ducked: bool,
    since_hit: f32,
    /// The body in hand to hand, and the blow under way with its tick.
    pub fight: Fighter,
    pub arms: Arms,
    /// Whether a raider carries a gun too.
    pub gunned: bool,
    /// Somebody from the town and no fighter by trade: how bold they are, 0 to 1. They step
    /// aside, but do not roll over the ground.
    pub nerve: Option<f32>,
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
    /// Where the player looks and points the gun.
    pub look: Vec3,
}

/// The minds of all enemies of a fight: one Eris cast with the player in it.
#[derive(Debug, Default)]
pub struct Minds {
    pub cast: Cast,
    who: Vec<Who>,
    tick: u32,
}

const PLAYER: Who = 0;
/// Thoughts run at a quarter of the simulation's rate.
const EVERY: u32 = 4;

/// The world as the cast asks about it.
struct Field<'a> {
    world: &'a dyn WorldQuery,
    time: f32,
}

impl Ground for Field<'_> {
    fn sees(&self, from: Vec3, to: Vec3) -> bool {
        line_of_sight(self.world, from, to, self.time)
    }

    fn cover(&self, at: Vec3, threat: Vec3) -> Option<Vec3> {
        find_cover(self.world, at, threat, 12.0, self.time)
    }
}

impl Minds {
    /// Tells everybody what happened, lets them think, and hands out orders.
    pub fn think(&mut self, enemies: &mut [Enemy], world: &dyn WorldQuery, you: &PlayerView, time: f32) {
        if self.cast.is_empty() || self.who.len() != enemies.len() {
            self.cast = Cast::new();
            self.cast.enemies(1, 2);
            self.cast.add(Character::new(Role::Player, 2, you.feet));
            self.who = enemies.iter().map(|e| self.cast.add(e.character())).collect();
        }
        let p = self.cast.get_mut(PLAYER);
        (p.at, p.velocity, p.face, p.health) = (you.feet, you.vel, you.look, if you.alive { 1.0 } else { 0.0 });
        if you.alive {
            if you.noise_radius > 0.0 {
                self.cast.noise(Noise::Bang, you.feet, you.noise_radius, Some(PLAYER));
            }
            if self.tick.is_multiple_of(60) && you.vel.with_y(0.0).length() > 5.0 {
                self.cast.noise(Noise::Steps, you.feet, 14.0, Some(PLAYER));
            }
        }
        for (e, &who) in enemies.iter_mut().zip(&self.who) {
            if std::mem::take(&mut e.fresh) {
                self.cast.renew(who, e.character());
            }
            if e.alert > e.knew + 0.01 && you.alive {
                self.cast.tell(who, PLAYER, you.feet);
            }
            let c = self.cast.get_mut(who);
            c.at = e.feet();
            c.velocity = e.vel;
            c.face = e.forward();
            c.crouched = e.ducked;
            c.health = if e.alive() { ((e.duel.hp / e.duel.max_hp) as f32).max(0.01) } else { 0.0 };
            if let Some(b) = &e.body {
                c.stamina = b.avatar.stamina;
                c.via = b.pilot.leg().map(|l| l.to);
            }
        }
        if self.tick.is_multiple_of(EVERY) {
            self.cast.step(DT * EVERY as f32, &Field { world, time });
        }
        self.tick = self.tick.wrapping_add(1);
        for (e, &who) in enemies.iter_mut().zip(&self.who) {
            let c = self.cast.get(who);
            e.order = self.cast.order(who);
            e.feels = self.cast.feels(who);
            e.around = c.velocity;
            e.cover = c.cover();
            let foe = c.foe().filter(|f| f.sure >= 0.6);
            e.sees = foe.is_some_and(|f| f.seen_now);
            e.alert = foe.map_or(0.0, |f| f.sure * 8.0);
            e.last_seen = foe.map(|f| if f.seen_now { you.feet } else { f.at });
            e.knew = e.alert;
        }
    }

    /// What shows on the player's own face.
    pub fn yours(&self) -> Feels {
        if self.cast.is_empty() { Feels::CALM } else { self.cast.feels(PLAYER) }
    }

    /// What enemy `i` is doing and why, to show on screen.
    pub fn thought(&self, i: usize) -> Option<String> {
        self.who.get(i).map(|&w| self.cast.thought(w))
    }
}

/// Look for cover from `threat` within `radius` of `at`: a free spot where a
/// crouched body is hidden but a standing one can see (peek and shoot).
pub fn find_cover(world: &dyn WorldQuery, at: Vec3, threat: Vec3, radius: f32, time: f32) -> Option<Vec3> {
    let mut best: Option<(f32, Vec3)> = None;
    for ring in [4.0f32, 7.0, radius] {
        for k in 0..12 {
            let a = k as f32 / 12.0 * std::f32::consts::TAU + ring * 0.3;
            let p = at + Vec3::new(a.cos(), 0.0, a.sin()) * ring;
            let g = world.height(p.x, p.z);
            let p = Vec3::new(p.x, g, p.z);
            if world.blocked(p, 0.35) || (g - at.y).abs() > 1.5 || world.water(p.x, p.z, time).is_some_and(|w| w.height > g + 0.3) {
                continue;
            }
            // hidden crouched, exposed standing (the cover is a low wall, a car, a rock)
            if line_of_sight(world, p + Vec3::Y * 0.85, threat, time) {
                continue;
            }
            let peek = line_of_sight(world, p + Vec3::Y * 1.6, threat, time);
            let cost = p.distance(at) + if peek { 0.0 } else { 6.0 };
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
        let yaw = rng.next_range_f32(-3.1, 3.1);
        Self {
            kind,
            home,
            pos: home,
            vel: Vec3::ZERO,
            yaw,
            tilt: Vec2::ZERO,
            duel,
            life: Life::Alive,
            behaviour: Behaviour::Patrol,
            order: Order { deed: Deed::Stand, go: None, run: false, sprint: false, spare: 0.0, face: None },
            fresh: true,
            around: Vec3::ZERO,
            feels: Feels::CALM,
            sees: false,
            was: Deed::Stand,
            set: 0.0,
            body: (kind == EnemyKind::Raider).then(|| Body::new(home, yaw)).flatten().map(Box::new),
            gun,
            melee: VoyagerMeleeController::new(VoyagerMeleeKind::Machette),
            windup: 0,
            swing_anim: 0.0,
            alert: 0.0,
            knew: 0.0,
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
            rng,
            ragdoll: None,
            flinch: Vec2::ZERO,
            flinch_v: Vec2::ZERO,
            cover: None,
            peek_t: 0.0,
            ducked: false,
            since_hit: 10.0,
            fight: Fighter::paced(BLOW),
            arms: if (seed / 7919) % 4 == 3 { Arms::Great } else { Arms::Blade },
            gunned: true,
            nerve: None,
            blow: None,
            blows: seed as u32 % 5,
            limp: None,
            aim_pitch: 0.0,
        }
    }

    fn feet(&self) -> Vec3 {
        match self.kind {
            // Eris gives everybody eyes at head height.
            EnemyKind::Drone => self.pos - Vec3::Y * 1.6,
            EnemyKind::Raider => self.pos,
        }
    }

    /// Who it is to Eris.
    fn character(&self) -> Character {
        let h = self.home;
        let mut c = Character::new(Role::Fighter, 1, self.feet()).facing(self.forward());
        // On the lookout: the head turns all the time.
        c.eyes.foveal_range = 55.0;
        c.eyes.foveal_half_fov_radians = 0.85;
        c.bold = 0.35 + (self.blows % 5) as f32 * 0.12;
        c.round = [(4.0, 1.0), (-1.0, 5.0), (-5.0, -1.0), (1.0, -4.0)].map(|(x, z)| h + Vec3::new(x, 0.0, z)).to_vec();
        match self.kind {
            EnemyKind::Drone => (c.range, c.reach, c.radius) = (45.0, 0.0, 0.7),
            EnemyKind::Raider => {
                (c.range, c.reach) = (if self.gunned { 38.0 } else { 0.0 }, 2.0);
                c.dodge = (self.body.is_some() && self.nerve.is_none()).then_some(ROLL_COST / 100.0);
                c.bold = self.nerve.unwrap_or(c.bold);
            }
        }
        c
    }

    /// Pose of a raider's body, for the renderer.
    pub fn anim(&self) -> AnimState {
        let speed = self.vel.with_y(0.0).length();
        match &self.body {
            Some(b) => AnimState { pos: self.pos, yaw: self.yaw, velocity: self.vel, speed, aim_pitch: self.aim_pitch, ..b.avatar.anim() },
            None => AnimState { mode: AvatarMode::Walk, pos: self.pos, yaw: self.yaw, velocity: self.vel, speed, grounded: true, mode_time: 1.0, gait_phase: self.gait, aim_pitch: self.aim_pitch, action: -1.0, ..Default::default() },
        }
    }

    /// Hands and feet on edges, for a pose `dt` after the last.
    pub fn limbs(&mut self, dt: f32) -> Option<LimbIk> {
        let b = self.body.as_mut()?;
        b.traverse.limbs(&b.avatar, dt)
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

    /// One 120 Hz tick of doing what [`Minds::think`] decided.
    pub fn step(&mut self, idx: usize, world: &dyn WorldQuery, player: &PlayerView, time: f32) -> Vec<EnemyAct> {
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
                if let Some(b) = &mut self.body {
                    b.avatar.place(p, self.yaw);
                    b.pilot.reset();
                }
            }
            return acts;
        }
        self.duel.step_tick();
        let eye = self.center();
        let to_p = player.chest - eye;
        let dist = to_p.length();

        let fwd = self.forward();
        let flat = Vec3::new(to_p.x, 0.0, to_p.z).normalize_or_zero();
        let sees = self.sees && player.alive;
        let b = Behaviour::of(self.order.deed);
        if b != self.behaviour && b == Behaviour::Strafe {
            self.strafe_sign = if self.rng.next_f32_unit() < 0.5 { -1.0 } else { 1.0 };
        }
        self.behaviour = b;
        let began = self.order.deed != self.was;
        self.was = self.order.deed;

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
            Behaviour::Chase => to_t.normalize_or_zero() * 7.0,
            Behaviour::Shoot => side * 0.9 + flat * if dist > 30.0 { 1.0 } else { 0.0 },
            Behaviour::Strafe => side * 2.6 + flat * if dist > 22.0 { 1.5 } else if dist < 9.0 { -1.5 } else { 0.0 },
            Behaviour::Melee => {
                if dist > 1.8 { flat * 4.6 } else { Vec3::ZERO }
            }
            Behaviour::Retreat => -flat * 3.6 + side * 1.2,
        };
        // Behind cover: 1.8 s down, 1.3 s up to shoot.
        let hides = self.order.deed == Deed::Hide && self.cover.is_some_and(|c| c.distance(self.pos) < 0.8);
        let mut duck = false;
        if hides {
            self.peek_t += DT;
            duck = self.peek_t.rem_euclid(3.1) < 1.8;
        } else {
            self.peek_t = 0.0;
        }
        if staggered {
            want *= 0.15;
        }

        // ---- hand to hand: the body steps where its move takes it
        let mut held_yaw = None;
        if self.kind == EnemyKind::Raider {
            let close = self.alert > 0.0 && ((self.behaviour == Behaviour::Melee && dist < 5.0) || dist < 2.6);
            if close {
                self.fight.keep_ready();
                self.set += DT;
            } else {
                self.set = 0.0;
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
                self.vel = Vec3::ZERO;
                held_yaw = face;
                self.shift(world, go);
            }
        }

        match self.kind {
            EnemyKind::Raider => {
                let rooted = staggered || self.windup > 0 || self.fight.acting();
                self.move_raider(world, rooted, began, duck, held_yaw, flat, dist, time);
            }
            EnemyKind::Drone => {
                let look = if self.alert > 0.0 { flat } else { want.normalize_or_zero() };
                self.turn(look, 7.0);
                self.move_drone(world, want, player, time);
            }
        }
        let steady = self.body.as_ref().is_none_or(|b| b.avatar.grounded && b.avatar.mode == AvatarMode::Walk);

        // ---- weapons
        let aiming = (self.behaviour == Behaviour::Shoot || self.kind == EnemyKind::Drone && self.behaviour == Behaviour::Strafe && dist < 30.0 || hides && dist < 60.0) && steady && !self.ducked;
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
        let trigger = self.gunned && aiming && sees && (self.burst % cycle) < on && self.burst > 0.35;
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
                }
            } else if self.behaviour == Behaviour::Melee && dist < 2.4 && !staggered && steady && self.set > 0.15 && self.melee.cooldown_s <= 0.0 {
                self.windup = BLOW[0] as u32;
                let id = [MoveId::Light1, MoveId::Heavy1, MoveId::Light2, MoveId::Light3, MoveId::Heavy2][self.blows as usize % 5];
                self.blows += 1;
                self.blow = Some((id, 0));
                if let Some(b) = &mut self.body {
                    b.spend(BLOW_COST);
                }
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

    fn turn(&mut self, look: Vec3, rate: f32) {
        if look.length_squared() > 0.01 {
            let d = look.x.atan2(look.z) - self.yaw;
            let d = (d + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            self.yaw += d.clamp(-rate * DT, rate * DT);
        }
    }

    /// Carries out the order with the whole body.
    #[allow(clippy::too_many_arguments)]
    fn move_raider(&mut self, world: &dyn WorldQuery, rooted: bool, began: bool, duck: bool, held_yaw: Option<f32>, to_foe: Vec3, dist: f32, time: f32) {
        let Some(mut b) = self.body.take() else { return };
        let o = self.order;
        // Close enough to strike is close enough.
        let there = matches!(o.deed, Deed::Chase(_)) && self.sees && dist < 1.7;
        let speed = match o.deed {
            _ if o.sprint => b.avatar.tuning.sprint,
            Deed::Circle(_) => 2.6,
            _ if o.run => b.avatar.tuning.walk,
            _ => 1.4,
        };
        let roll = (began && !rooted && matches!(o.deed, Deed::Dodge(_))).then(|| o.go.map(|g| (g - self.pos).with_y(0.0).normalize_or(self.right()))).flatten();
        if roll.is_some() {
            b.spend(ROLL_COST);
        }
        let want = Want {
            go: o.go.filter(|_| !rooted && !there && !matches!(o.deed, Deed::Dodge(_))),
            speed,
            around: Some(Vec2::new(self.around.x, self.around.z)),
            crouch: duck,
            roll: roll.map(|r| Vec2::new(r.x, r.z)),
            spare: o.spare,
            aim_pitch: self.aim_pitch,
        };
        // Blows, blasts and cars push `pos` and `vel` directly.
        (b.avatar.pos, b.avatar.vel, b.avatar.yaw) = (self.pos, self.vel, self.yaw);
        // Whoever has time eats and drinks.
        if self.alert <= 0.0 {
            b.oxide.eat(2.0 * DT);
            b.oxide.drink(2.0 * DT);
        }
        let input = b.pilot.drive(&b.avatar, world, &want, time);
        let before = b.oxide.vitals.health;
        b.oxide.step(&mut b.avatar, &input, world, time);
        b.traverse.post_step(&mut b.avatar, world, &input);
        let hurt = before - b.oxide.vitals.health;
        (b.oxide.vitals.health, b.avatar.health) = (before, before);
        (self.pos, self.vel) = (b.avatar.pos, b.avatar.vel);
        self.gait = b.avatar.anim().gait_phase;
        let mode = b.avatar.mode;
        self.ducked = matches!(mode, AvatarMode::Crouch | AvatarMode::Slide | AvatarMode::Roll);
        // Looks at the enemy as long as the feet need not go elsewhere.
        let v = self.vel.with_y(0.0);
        let sideways = v.length() < 3.2 || v.normalize_or_zero().dot(to_foe) > 0.7;
        if let Some(y) = held_yaw {
            self.yaw = y;
        } else if b.avatar.grounded && matches!(mode, AvatarMode::Walk | AvatarMode::Crouch) && self.alert > 0.0 && self.sees && sideways {
            self.turn(to_foe, if self.windup > 0 { 2.5 } else { 7.0 });
        } else {
            self.yaw = b.avatar.yaw;
        }
        b.avatar.yaw = self.yaw;
        self.body = Some(b);
        if hurt > 0.5 {
            self.take_hit(hurt, 0.0, Vec3::NEG_Y);
        }
    }

    /// Moves by a step of a fighting move, which knows nothing of the ground.
    fn shift(&mut self, world: &dyn WorldQuery, by: Vec3) {
        let mut next = self.pos + by.with_y(0.0);
        let push = world.push_out(next, 0.35);
        next.x += push.x;
        next.z += push.y;
        let g = world.ground_below(next + Vec3::Y * 0.45);
        if (g - self.pos.y).abs() < 0.5 {
            self.pos = next.with_y(g);
        }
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
        *self = Enemy::new(self.kind, self.home, seed);
    }
}

#[cfg(test)]
mod tests {
    use super::super::raycast::test_world::FlatWorld;
    use super::*;

    fn view(p: Vec3) -> PlayerView {
        PlayerView { feet: p, chest: p + Vec3::Y * 1.3, vel: Vec3::ZERO, alive: true, noise_radius: 0.0, look: Vec3::Z }
    }

    fn tick(e: &mut Enemy, minds: &mut Minds, w: &dyn WorldQuery, p: &PlayerView, t: f32) -> Vec<EnemyAct> {
        minds.think(std::slice::from_mut(e), w, p, t);
        e.step(0, w, p, t)
    }

    #[test]
    fn raider_spots_player_and_closes_in_then_attacks() {
        let w = FlatWorld::new(0.0);
        let mut e = Enemy::new(EnemyKind::Raider, Vec3::ZERO, 7);
        e.yaw = 0.0;
        let mut minds = Minds::default();
        let p = Vec3::new(0.0, 0.0, 30.0);
        let mut fired = 0;
        let mut struck = 0;
        for i in 0..(120 * 20) {
            for a in tick(&mut e, &mut minds, &w, &view(p), i as f32 * DT) {
                match a {
                    EnemyAct::Fire { .. } => fired += 1,
                    EnemyAct::Strike { .. } => struck += 1,
                    EnemyAct::Telegraph => {}
                }
            }
        }
        assert!(e.alert > 0.0);
        assert!(fired > 0 || struck > 0, "raider engaged (fired {fired}, struck {struck}) {} at {}", minds.thought(0).unwrap(), e.pos);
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
        let mut minds = Minds::default();
        for i in 0..600 {
            tick(&mut e, &mut minds, &w, &view(Vec3::new(50.0, 0.0, 0.0)), i as f32 * DT);
        }
        assert!(e.pos.y < 0.4);
        assert!(e.crashed(&w));
    }

    #[test]
    fn drone_hovers_above_ground() {
        let w = FlatWorld::new(3.0);
        let mut e = Enemy::new(EnemyKind::Drone, Vec3::new(0.0, 3.0, 0.0), 5);
        let mut minds = Minds::default();
        for i in 0..(120 * 6) {
            tick(&mut e, &mut minds, &w, &view(Vec3::new(200.0, 3.0, 0.0)), i as f32 * DT);
        }
        assert!((e.pos.y - 10.0).abs() < 1.0, "hover alt {}", e.pos.y);
    }

    use foreplay_gameplay::testworld::{SolidBox, TestWorld};
    use std::collections::BTreeSet;

    /// What a raider went through in `secs` against a player who stands still.
    struct Fight {
        e: Enemy,
        minds: Minds,
        modes: BTreeSet<String>,
        deeds: BTreeSet<String>,
        struck: u32,
        fired: u32,
    }

    fn fight(w: &TestWorld, from: Vec3, you: Vec3, secs: f32, mut each: impl FnMut(u32, &mut Enemy, &mut PlayerView)) -> Fight {
        let mut e = Enemy::new(EnemyKind::Raider, from, 7);
        e.alert = 8.0;
        let mut f = Fight { e, minds: Minds::default(), modes: BTreeSet::new(), deeds: BTreeSet::new(), struck: 0, fired: 0 };
        let mut p = view(you);
        for i in 0..(secs * 120.0) as u32 {
            each(i, &mut f.e, &mut p);
            for a in tick(&mut f.e, &mut f.minds, w, &p, i as f32 * DT) {
                f.struck += u32::from(matches!(a, EnemyAct::Strike { .. }));
                f.fired += u32::from(matches!(a, EnemyAct::Fire { .. }));
            }
            p.noise_radius = 0.0;
            f.modes.insert(format!("{:?}", f.e.anim().mode));
            f.deeds.insert(format!("{:?}", f.e.order.deed));
        }
        f
    }

    #[test]
    fn a_raider_climbs_after_somebody_on_a_roof() {
        let mut w = TestWorld::flat();
        w.boxes.push(SolidBox { min: Vec3::new(-5.0, -1.0, 6.0), max: Vec3::new(5.0, 3.2, 16.0) });
        let f = fight(&w, Vec3::ZERO, Vec3::new(0.0, 3.2, 11.0), 25.0, |_, e, _| e.duel.hp = e.duel.max_hp);
        assert!(f.modes.contains("Climb"), "{:?} {:?} at {}", f.modes, f.deeds, f.e.pos);
        assert!(f.e.pos.y > 3.0 && f.struck > 0, "at {} struck {} {:?}", f.e.pos, f.struck, f.deeds);
    }

    #[test]
    fn a_raider_shot_at_rolls_aside_and_pays_for_it_in_breath() {
        let w = TestWorld::flat();
        let mut least = 1.0f32;
        let f = fight(&w, Vec3::ZERO, Vec3::new(0.0, 0.0, 16.0), 8.0, |i, e, p| {
            p.look = (e.pos - p.feet).normalize_or(Vec3::NEG_Z);
            if i % 60 == 30 {
                p.noise_radius = 90.0;
            }
            least = least.min(e.body.as_ref().map_or(1.0, |b| b.avatar.stamina));
        });
        assert!(f.modes.contains("Roll"), "{:?} {:?}", f.modes, f.deeds);
        assert!(least < 0.9, "{least}");
    }

    #[test]
    fn a_raider_says_what_it_thinks() {
        let w = TestWorld::flat();
        let f = fight(&w, Vec3::ZERO, Vec3::new(0.0, 0.0, 30.0), 1.0, |_, _, _| {});
        let t = f.minds.thought(0).unwrap();
        assert!(t.contains(':'), "{t}");
    }
}
