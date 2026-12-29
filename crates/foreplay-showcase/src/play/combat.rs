//! Combat on the island: first-person and over-the-shoulder shooting, the
//! third-person blade, hostile drones and raiders, and the lookout target range.
//!
//! The integrator owns the hero body and the camera; combat reads them each
//! 120 Hz tick and hands back what should happen to them ([`CombatEvents`]:
//! damage, recoil, root motion for dodges and lunges, FOV for aiming, the
//! animation action, and impulses for the Gaussian causal fields).
//!
//! Controls (all from [`PlayInput`]):
//! - `choice` 1..8: carbine, sidearm, pump shotgun, blade, marksman rifle,
//!   coil gun, fists, great sword (carbine, marksman rifle and coil gun are Andreas's models when
//!   the SupraSurfer folder is present, see [`models`]).
//! - Guns: `fire` shoots, `aim` aims down sights (over the shoulder in third
//!   person), `reload`, `melee` = quick weapon bash.
//! - Fists and swords: `fire` light combo, `melee` heavy combo (light then heavy chains
//!   into the finisher), `aim` held = guard (raise it just before a hit to
//!   parry), `crouch` tap = dodge. Lock-on is automatic in front of you;
//!   [`Combat::toggle_lock_on`] cycles / clears it.

pub mod enemies;
pub mod fight;
pub mod fx;
pub mod guns;
pub mod melee;
pub mod people;
pub mod meshes;
pub mod models;
pub mod posing;
pub mod range;
pub mod raycast;

pub use weapons::HitSphere;

/// First hit-sphere id of the cars (4 per car).
pub const CAR_ID_BASE: u64 = 50_000;
/// People of the town, eight ids each. Above every car.
pub const TOWN_ID_BASE: u64 = 1_000_000;
/// Whoever of the town shoots, to the ballistics.
const TOWN_SHOOTER: usize = 900;
pub mod weapons;

use crate::layout::Layout;
use crate::mesh::Mesh;
use crate::play::causal::ImpulseKind;
use crate::play::screen::*;
use crate::play::{DynDraw, HudText, PlayInput, TexturedDraw};
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use enemies::{Enemy, EnemyAct, EnemyKind, Minds, PlayerView};
use foreplay_abilities::duel::{AtbGauge, DefendOutcome, DuelState, IncomingAttack, PoiseStagger, PostureState, ResourcePool};
use foreplay_fps::ballistics::{HitZone, SurfaceMaterial};
use foreplay_fps::heroic_combat::SplitMix64;
use foreplay_gameplay::{AnimState, AvatarMode, WorldQuery};
use foreplay_motion::combat::Arms;
use melee::{MeleeRig, MoveId, Press};
use std::sync::Arc;
use weapons::{camera_frame, Ballistics, Gun, ShotEvent, Shooter, WeaponKind, DT, ENEMY_ID_BASE, PLATE_ID_BASE};

/// A swing that may land on a car: `struck` of the car says if it does.
#[derive(Clone, Copy, Debug)]
pub struct CarBlow {
    pub car: usize,
    pub serial: u32,
    pub from: Vec3,
    pub dir: Vec3,
    pub reach: f32,
    /// Across what strikes (m), the work it can do (J) and its push (N·s).
    pub wide: f32,
    pub joules: f32,
    pub push: f32,
}

/// What combat did this tick, for the game state machine to apply.
#[derive(Clone, Debug, Default)]
pub struct CombatEvents {
    /// HP the player lost this tick.
    pub player_damage: f32,
    /// The player is dead (stays true until [`Combat::revive`]).
    pub player_dead: bool,
    /// Enemies killed this tick.
    pub kills: u32,
    /// Physical impulses (position, strength in N s-ish) for causal fields / props.
    pub impulses: Vec<(Vec3, f32)>,
    /// The same impulses with the effect kind the causal fields should spawn.
    pub causal: Vec<(Vec3, f32, ImpulseKind)>,
    /// Player rounds that hit a car: (car index, point, direction, damage).
    pub car_hits: Vec<(usize, Vec3, Vec3, f32)>,
    /// What the player did to people of the town.
    pub town_hits: Vec<TownHit>,
    /// Fists, boots and blades swung at a car near enough to be hit.
    pub car_blows: Vec<CarBlow>,
    /// `(action_id, progress 0..1)` to put in `AnimState` (1 light, 2 heavy, 3 dodge, 4 fire, 5 reload).
    pub anim_action: Option<(u8, f32)>,
    /// Recoil to add to the camera this tick (radians: x yaw right, y pitch up).
    pub look_kick: Vec2,
    /// Displacement to apply to the hero this tick (dodge, lunge, knock-back).
    pub root_motion: Vec3,
    /// Yaw the hero should face (lock-on / attacking toward the camera).
    pub face_yaw: Option<f32>,
    /// Multiply the camera FOV by this (aim-down-sights zoom), 1 = none.
    pub fov_scale: f32,
    /// Hit-stop: the game may slow the world to ~5 % for this long.
    pub hit_stop_s: f32,
    /// Camera shake amplitude 0..1 to add this tick.
    pub camera_shake: f32,
    /// The player wants the over-the-shoulder aim camera (3P aiming a gun).
    pub shoulder_aim: bool,
    /// Hits on the player's body this tick: (point, direction, damage) for
    /// the physical reaction layer (`play::ragdoll`).
    pub player_hits: Vec<(Vec3, Vec3, f32)>,
}

/// Somebody of the town is hit by the player.
#[derive(Clone, Copy, Debug)]
pub struct TownHit {
    pub who: usize,
    pub point: Vec3,
    pub dir: Vec3,
    pub damage: f32,
    pub zone: HitZone,
    /// By a bullet, and not by hand.
    pub shot: bool,
    /// With a blade.
    pub cut: bool,
    pub heavy: bool,
}

/// Health / stamina shared with the rest of the game.
#[derive(Clone, Copy, Debug)]
pub struct Vitals {
    pub health: f32,
    pub max_health: f32,
    pub stamina: f32,
    pub max_stamina: f32,
    pub posture: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Marker {
    Hit,
    Crit,
    Kill,
    Parry,
}

/// Previous-tick buttons for edge detection.
#[derive(Clone, Copy, Debug, Default)]
struct Buttons {
    fire: bool,
    melee: bool,
    crouch: bool,
}

pub struct Combat {
    /// Impacts look up the material on this map, including felled trees.
    collision: Option<Arc<super::world::Collision>>,
    /// Hit spheres of the cars this tick (set by the game before stepping;
    /// ids from [`CAR_ID_BASE`], 4 per car).
    pub car_targets: Vec<HitSphere>,
    /// The people of the town this tick, ids from [`TOWN_ID_BASE`], 8 per person, the chest second.
    pub townsfolk: Vec<HitSphere>,
    /// What those of them who fight the player did since the last tick.
    pub town_acts: Vec<EnemyAct>,
    guns: Vec<Gun>,
    blade_mesh: Arc<Mesh>,
    pub weapon: WeaponKind,
    /// Weapons put away, hands free.
    pub holstered: bool,
    pub melee: MeleeRig,
    /// The body in hand to hand: what it does and where its feet are.
    pub fight: fight::Fighter,
    pub ballistics: Ballistics,
    pub enemies: Vec<Enemy>,
    /// What the enemies know, want and think (Eris).
    pub minds: Minds,
    /// Write on screen what the nearest enemies are doing and why.
    pub show_thoughts: bool,
    pub range: range::Range,
    pub fx: fx::Fx,
    enemy_meshes: posing::EnemyMeshes,
    /// Raiders as people, once asked for, and who was drawn as one.
    raiders: people::Raiders,
    as_people: Vec<bool>,
    post_mesh: Arc<Mesh>,
    plate_mesh: Arc<Mesh>,
    pub player: DuelState,
    pub stamina: ResourcePool,
    rng: SplitMix64,
    prev: Buttons,
    guarding: bool,
    lock: Option<usize>,
    lock_suppressed: f32,
    swing_hits: Vec<(u32, usize)>,
    marker: Option<(Marker, f32)>,
    damage_dirs: Vec<(Vec3, f32)>,
    feed: Vec<(String, f32)>,
    telegraph: f32,
    dead_time: Option<f32>,
    switch_anim: f32,
    tracer_count: u32,
    // last view for drawing
    eye: Vec3,
    dir: Vec3,
    first_person: bool,
    body: AnimState,
    time: f32,
    hand_xform: Option<Mat4>,
    /// The hero shows the weapon of the hand.
    hand_shows: bool,
    /// The first-person view shows the hero's own arms and gun.
    own_arms: bool,
    obstruct: f32,
    fire_anim: f32,
    since_shot: f32,
    /// Textured weapon draws of the last [`Combat::draws`] (imported models).
    textured: Vec<TexturedDraw>,
    /// Aim sway (breathing + body motion) applied to the camera, radians
    /// (x yaw right, y pitch up); the camera gets its per-tick change.
    pub aim_sway: Vec2,
    breath_phase: f32,
    /// Seconds the breath has been held (marksman: sprint key while aiming).
    breath_held: f32,
    /// Kill confirmation on the HUD: seconds left, kills in the streak.
    kill_confirm: (f32, u32),
}

impl std::fmt::Debug for Combat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Combat").field("weapon", &self.weapon).field("enemies", &self.enemies.len()).field("hp", &self.player.hp).finish()
    }
}

/// Where hostiles stand: (kind, position).
pub fn spawn_points(lay: &Layout) -> Vec<(EnemyKind, Vec3)> {
    let mut out = Vec::new();
    let g = |x: f32, z: f32| Vec3::new(x, lay.h(x, z), z);
    // two raiders guarding the bunker door
    let f = Vec3::new(lay.bunker_yaw.sin(), 0.0, lay.bunker_yaw.cos());
    let s = Vec3::new(f.z, 0.0, -f.x);
    for k in [-1.0f32, 1.0] {
        let p = lay.bunker_door + f * 7.0 + s * 3.0 * k;
        out.push((EnemyKind::Raider, g(p.x, p.z)));
    }
    // drones patrolling the two biggest sea stacks
    let mut stacks = lay.sea_stacks.clone();
    stacks.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (base, top, rad) in stacks.iter().take(2) {
        let p = *base + Vec3::new(rad + 6.0, 0.0, 0.0);
        out.push((EnemyKind::Drone, Vec3::new(p.x, top.max(base.y + *top) + 4.0, p.z)));
    }
    // harbour: raiders on the boardwalk, a drone over the plaza
    let bw = &lay.harbor.boardwalk;
    if bw.len() >= 4 {
        for i in [bw.len() / 3, 2 * bw.len() / 3] {
            out.push((EnemyKind::Raider, g(bw[i].x, bw[i].z)));
        }
    }
    let hp = lay.harbor.plaza;
    out.push((EnemyKind::Drone, Vec3::new(hp.x, lay.h(hp.x, hp.z) + 9.0, hp.z)));
    out
}

const HIP_FOV: f32 = 90.0;

impl Combat {
    /// Combat for the island: hostiles at the bunker, sea stacks and harbour,
    /// and the target range below the lookout.
    pub fn new(lay: &Layout) -> Self {
        let world = crate::play::world::IslandWorld::new(lay);
        let range = range::Range::new(&world, lay.lookout);
        let mut combat = Self::with_spawns(&spawn_points(lay), range);
        combat.collision = Some(Arc::clone(&lay.collision));
        combat
    }

    /// Combat with explicit spawns (tests, other levels).
    pub fn with_spawns(spawns: &[(EnemyKind, Vec3)], range: range::Range) -> Self {
        Self::with_guns(spawns, range, Gun::new)
    }

    pub(crate) fn with_range_models(range: range::Range, models: &[(WeaponKind, Arc<models::WeaponModel>)]) -> Self {
        Self::with_guns(&[], range, |kind| {
            let model = models.iter().find_map(|(candidate, model)| (*candidate == kind).then(|| model.clone()));
            Gun::with_model(kind, model)
        })
    }

    fn with_guns(spawns: &[(EnemyKind, Vec3)], range: range::Range, gun: impl Fn(WeaponKind) -> Gun) -> Self {
        let enemies = spawns.iter().enumerate().map(|(i, &(k, p))| Enemy::new(k, p, 0x9e37_79b9 ^ (i as u64 * 7919))).collect();
        let mut player = DuelState::new(100.0, AtbGauge::default(), PostureState::new(100.0, 18, 90));
        player.poise = foreplay_abilities::duel::PoiseAndHyperarmor::new(40.0, 150, 0.8);
        Self {
            collision: None,
            holstered: false,
            car_targets: Vec::new(),
            townsfolk: Vec::new(),
            town_acts: Vec::new(),
            guns: [WeaponKind::Rifle, WeaponKind::Pistol, WeaponKind::Shotgun, WeaponKind::Sniper, WeaponKind::Coil].into_iter().map(gun).collect(),
            blade_mesh: guns::forged(foreplay_armory::Blade::Machete),
            weapon: WeaponKind::Rifle,
            melee: MeleeRig::default(),
            fight: fight::Fighter::default(),
            ballistics: Ballistics::default(),
            enemies,
            minds: Minds::default(),
            show_thoughts: false,
            range,
            fx: fx::Fx::default(),
            enemy_meshes: posing::EnemyMeshes::default(),
            raiders: people::Raiders::default(),
            as_people: Vec::new(),
            post_mesh: Arc::new(meshes::range_post()),
            plate_mesh: Arc::new(meshes::range_plate()),
            player,
            stamina: ResourcePool::new(100.0, 24.0, 9.0, 0.9),
            rng: SplitMix64::new(0xC0FFEE),
            prev: Buttons::default(),
            guarding: false,
            lock: None,
            lock_suppressed: 0.0,
            swing_hits: Vec::new(),
            marker: None,
            damage_dirs: Vec::new(),
            feed: Vec::new(),
            telegraph: 0.0,
            dead_time: None,
            switch_anim: 0.0,
            tracer_count: 0,
            eye: Vec3::ZERO,
            dir: Vec3::Z,
            first_person: true,
            body: AnimState::default(),
            time: 0.0,
            hand_xform: None,
            hand_shows: false,
            own_arms: false,
            obstruct: 0.0,
            fire_anim: 0.0,
            since_shot: 10.0,
            textured: Vec::new(),
            aim_sway: Vec2::ZERO,
            breath_phase: 0.0,
            breath_held: 0.0,
            kill_confirm: (0.0, 0),
        }
    }

    pub fn vitals(&self) -> Vitals {
        Vitals { health: self.player.hp as f32, max_health: self.player.max_hp as f32, stamina: self.stamina.current as f32, max_stamina: self.stamina.max as f32, posture: (self.player.posture.current / self.player.posture.max) as f32 }
    }

    /// Spend stamina from other activities (climbing, swimming sprints). False if too tired.
    pub fn spend_stamina(&mut self, amount: f32) -> bool {
        self.stamina.consume(amount as f64).is_ok()
    }

    /// Damage from outside combat (falls, car crashes). Returns true if it killed.
    pub fn damage_player(&mut self, amount: f32) -> bool {
        self.player.hp = (self.player.hp - amount as f64).max(0.0);
        self.player.hp <= 0.0
    }

    pub fn revive(&mut self) {
        self.player.hp = self.player.max_hp;
        self.player.posture.current = 0.0;
        self.stamina.current = self.stamina.max;
        self.dead_time = None;
        self.melee = MeleeRig::default();
        self.fight.cue = None;
    }

    pub fn current_gun(&self) -> Option<&Gun> {
        self.guns.iter().find(|g| g.kind == self.weapon)
    }

    /// A shot of the player's left the barrel in the last step.
    pub fn has_just_fired(&self) -> bool {
        self.since_shot <= 0.0
    }

    /// Clear the current lock, or lock the next enemy if none.
    pub fn toggle_lock_on(&mut self) {
        if self.lock.is_some() {
            self.lock = None;
            self.lock_suppressed = 3.0;
        } else {
            self.lock_suppressed = 0.0;
            self.lock = self.best_lock_target(30.0, -0.2);
        }
    }

    pub fn locked_target(&self) -> Option<Vec3> {
        self.lock.and_then(|i| self.enemies.get(i)).map(Enemy::center)
    }

    fn best_lock_target(&self, range: f32, min_dot: f32) -> Option<usize> {
        let p = self.body.pos + Vec3::Y * 1.2;
        let f = Vec3::new(self.dir.x, 0.0, self.dir.z).normalize_or(Vec3::Z);
        self.enemies
            .iter()
            .enumerate()
            .filter(|(_, e)| e.alive())
            .filter_map(|(i, e)| {
                let d = e.center() - p;
                let dist = d.length();
                let dot = Vec3::new(d.x, 0.0, d.z).normalize_or_zero().dot(f);
                (dist < range && dot > min_dot).then_some((i, dist * (2.0 - dot)))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }

    fn player_spheres(&self, invulnerable: bool) -> Vec<HitSphere> {
        if invulnerable || self.player.hp <= 0.0 {
            return Vec::new();
        }
        let p = self.body.pos;
        let crouch = matches!(self.body.mode, AvatarMode::Crouch | AvatarMode::Slide);
        let h = if crouch { 0.7 } else { 1.0 };
        let id = weapons::PLAYER_ID;
        vec![
            HitSphere { id, center: p + Vec3::Y * 1.62 * h, radius: 0.13, zone: HitZone::Head, surface: SurfaceMaterial::Flesh },
            HitSphere { id: id + 1, center: p + Vec3::Y * 1.25 * h, radius: 0.27, zone: HitZone::Torso, surface: SurfaceMaterial::Flesh },
            HitSphere { id: id + 2, center: p + Vec3::Y * 0.75 * h, radius: 0.24, zone: HitZone::Limb, surface: SurfaceMaterial::Flesh },
        ]
    }

    /// The firing hand in world space: the hero's socket if the renderer
    /// told us, else a stand-in at the right shoulder pointing along the aim.
    fn hand(&self) -> Mat4 {
        if let Some(h) = self.hand_xform {
            return h;
        }
        let yaw = self.body.yaw;
        let f = Vec3::new(yaw.sin(), 0.0, yaw.cos());
        let r = Vec3::new(f.z, 0.0, -f.x);
        let p = self.body.pos + Vec3::Y * 1.35 + r * 0.2 + f * 0.35;
        Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::Z, self.dir.normalize_or(f)), p)
    }

    /// World transform of the held gun's grip, for muzzle and casing positions.
    fn gun_world(&self, gun: &Gun) -> Mat4 {
        if self.first_person {
            camera_frame(self.eye, self.dir) * gun.viewmodel_local(self.obstruct)
        } else {
            self.hand()
        }
    }

    /// Run one fixed 120 Hz combat tick.
    #[allow(clippy::too_many_arguments)]
    pub fn step_120hz(&mut self, input: &PlayInput, player: &AnimState, cam_eye: Vec3, cam_dir: Vec3, first_person: bool, world: &dyn WorldQuery, t: f32) -> CombatEvents {
        let mut ev = CombatEvents { fov_scale: 1.0, ..Default::default() };
        self.eye = cam_eye;
        self.dir = cam_dir.normalize_or(Vec3::Z);
        self.first_person = first_person;
        self.body = *player;
        self.time = t;
        let pressed = |now: bool, before: bool| now && !before;
        let fire_edge = pressed(input.fire, self.prev.fire);
        let melee_edge = pressed(input.melee, self.prev.melee);
        let crouch_edge = pressed(input.crouch, self.prev.crouch);
        self.prev = Buttons { fire: input.fire, melee: input.melee, crouch: input.crouch };

        // ---- death and revival
        if self.player.hp <= 0.0 {
            let dt = self.dead_time.get_or_insert(0.0);
            *dt += DT;
            ev.player_dead = true;
        }
        let alive = self.player.hp > 0.0;

        // ---- weapon switching
        if let Some(w) = WeaponKind::from_slot(input.choice)
            && w != self.weapon
            && !self.melee.busy()
        {
            self.weapon = w;
            self.switch_anim = 1.0;
            self.lock = None;
        }
        self.switch_anim = (self.switch_anim - DT * 3.5).max(0.0);

        // ---- stamina + posture
        self.stamina.set_sprint_requested(player.mode == AvatarMode::Sprint);
        self.stamina.step(DT as f64);
        self.player.step_tick();

        let facing = Vec3::new(player.yaw.sin(), 0.0, player.yaw.cos());
        let cam_flat = Vec3::new(self.dir.x, 0.0, self.dir.z).normalize_or(facing);
        let cam_right = Vec3::new(cam_flat.z, 0.0, -cam_flat.x);
        let move_world = (cam_right * input.mv.x + cam_flat * input.mv.y).clamp_length_max(1.0);
        let in_vehicle = player.mode == AvatarMode::Driving;
        let can_fight = alive && !in_vehicle && !matches!(player.mode, AvatarMode::Swim | AvatarMode::Dive | AvatarMode::Paddle | AvatarMode::Surf | AvatarMode::Wingsuit);

        // ---- weapon obstruction (gun pulls back near walls)
        let probe = raycast::raycast_world(world, cam_eye, self.dir, 0.9, t).map_or(0.9, |h| h.t);
        let target_ob = if first_person { (1.0 - (probe - 0.35) / 0.55).clamp(0.0, 1.0) } else { 0.0 };
        self.obstruct += (target_ob - self.obstruct) * (DT * 12.0).min(1.0);

        // ---- melee (blade, or the quick bash with a gun)
        let arms = self.weapon.arms();
        let blade = arms.is_some();
        if !self.melee.busy() {
            self.melee.arms = arms.unwrap_or(Arms::Blade);
        }
        let press = if !can_fight {
            None
        } else if blade {
            if crouch_edge {
                Some(Press::Dodge)
            } else if melee_edge {
                Some(Press::Heavy)
            } else if fire_edge {
                Some(Press::Light)
            } else {
                None
            }
        } else if melee_edge {
            Some(Press::Light)
        } else {
            None
        };
        // guard
        let want_guard = blade && input.aim && can_fight && !self.melee.busy();
        if want_guard && !self.guarding {
            self.player.posture.start_guard();
        } else if !want_guard && self.guarding {
            self.player.posture.release_guard();
        }
        self.guarding = want_guard;
        // riposte: a posture-broken enemy in reach
        let riposte_target = self.enemies.iter().position(|e| e.alive() && e.duel.posture.is_posture_broken() && e.center().distance(player.pos + Vec3::Y) < 3.0);
        let mut melee_face = facing;
        if let Some(i) = self.lock {
            let d = self.enemies[i].center() - player.pos;
            melee_face = Vec3::new(d.x, 0.0, d.z).normalize_or(facing);
        } else if blade && press.is_some() {
            melee_face = cam_flat;
        }
        let stamina = &mut self.stamina;
        let mut spend = |c: f64| c <= 0.0 || stamina.consume(c).is_ok() || stamina.current > 1.0 && stamina.consume(stamina.current).is_ok();
        let mtick = self.melee.tick(press, melee_face, move_world, riposte_target.is_some(), &mut spend);
        // ---- the body: a move made for whoever is there
        let hands = arms.filter(|_| can_fight && player.grounded && !first_person);
        let face = melee_face.x.atan2(melee_face.z);
        if let Some(arms) = hands {
            if let Some(id) = mtick.started {
                let to = self.lock.or(riposte_target).or_else(|| self.best_lock_target(3.2, 0.4)).map(|i| {
                    let e = &self.enemies[i];
                    (e.center(), if e.kind == EnemyKind::Drone { 0.35 } else { 0.18 })
                });
                // Or whoever of the town stands in front of them.
                let near = |c: Vec3| (c - player.pos).with_y(0.0);
                let to = to.or_else(|| {
                    let all = self.townsfolk.iter().filter(|t| t.id % 8 == 1 && near(t.center).length() < 2.6 && near(t.center).normalize_or_zero().dot(melee_face) > 0.6);
                    all.min_by(|a, b| near(a.center).length().total_cmp(&near(b.center).length())).map(|t| (t.center, 0.18))
                });
                self.fight.attack(arms, id, player.pos, face, to);
            }
            if let (true, melee::MeleeState::Dodge { dir, dist, .. }) = (mtick.dodged, &self.melee.state) {
                self.fight.dodge(arms, player.pos, player.yaw, *dir, *dist);
            }
        }
        let dodge = match self.melee.state {
            melee::MeleeState::Dodge { tick, .. } => Some(tick as f32 / melee::DODGE_TICKS as f32),
            _ => None,
        };
        let (go, fight_face) = self.fight.step(hands, self.melee.attacking(), dodge, self.guarding, self.melee.hit_stop > 0, player.pos, player.yaw, player.speed);
        // It goes as far as the feet step; the rules' own lunge is for bodies
        // that cannot.
        ev.root_motion += if self.fight.acting() { go } else { mtick.root_motion };
        if let Some(a) = mtick.anim {
            ev.anim_action = Some(a);
        }
        if mtick.started.is_some() || self.melee.attacking().is_some() {
            ev.face_yaw = Some(face);
        }
        ev.face_yaw = fight_face.or(ev.face_yaw);
        if mtick.dodged {
            ev.causal.push((player.pos, 0.6, ImpulseKind::ImpactDust));
        }
        if let Some(sw) = mtick.swing {
            self.resolve_swing(sw, player.pos, melee_face, &mut ev, world);
        }

        // ---- lock-on (blade only; guns aim freely)
        self.lock_suppressed = (self.lock_suppressed - DT).max(0.0);
        if let Some(i) = self.lock {
            let e = &self.enemies[i];
            if !e.alive() || e.center().distance(player.pos) > 22.0 || !blade {
                self.lock = None;
            }
        }
        if blade && self.lock.is_none() && self.lock_suppressed == 0.0 && (input.aim || press.is_some()) {
            self.lock = self.best_lock_target(12.0, 0.4);
        }
        if let Some(i) = self.lock
            && ev.face_yaw.is_none()
        {
            let d = self.enemies[i].center() - player.pos;
            ev.face_yaw = Some(d.x.atan2(d.z));
        }

        // ---- guns
        self.since_shot += DT;
        self.fire_anim = (self.fire_anim - DT * 8.0).max(0.0);
        let mut noise = 0.0;
        if let Some(gi) = self.guns.iter().position(|g| g.kind == self.weapon) {
            let sprint = player.mode == AvatarMode::Sprint;
            let crouch = matches!(player.mode, AvatarMode::Crouch | AvatarMode::Slide);
            let stance = Gun::stance(player.speed, player.grounded, crouch, sprint);
            let can_fire = can_fight && !self.melee.busy() && self.switch_anim < 0.3;
            let local_vel = Vec3::new(player.velocity.dot(cam_right), player.velocity.y, player.velocity.dot(cam_flat));
            let gt = self.guns[gi].tick(input.fire, input.aim && can_fight, input.reload, stance, local_vel, input.look, player.grounded, sprint, crouch, can_fire);
            ev.look_kick += gt.look_kick;
            // aim sway: breathing and body motion move the sights (and so
            // the shot) while aiming; crouching steadies, exertion shakes
            let ads = self.guns[gi].ctl.ads_alpha;
            let exert = 1.0 - (self.stamina.current / self.stamina.max).clamp(0.0, 1.0) as f32;
            let hold = input.sprint && ads > 0.8 && player.speed < 0.6;
            self.breath_held = if hold { self.breath_held + DT } else { (self.breath_held - DT * 2.0).max(0.0) };
            let held = if !hold {
                1.0
            } else if self.breath_held < 4.0 {
                0.15
            } else {
                1.0 + (self.breath_held - 4.0).min(2.0) // out of breath: shakier
            };
            let rate = 0.25 + 0.3 * exert; // breaths per second
            self.breath_phase += DT * std::f32::consts::TAU * rate * if hold && self.breath_held < 4.0 { 0.3 } else { 1.0 };
            let sway = sway_amp(self.weapon) * ads * (1.0 + 1.5 * exert) * if crouch { 0.6 } else { 1.0 } * held * (1.0 + (player.speed / 3.0).min(1.5));
            let ph = self.breath_phase;
            // a slow figure-eight with the breath on the vertical
            let target = Vec2::new(0.55 * (0.5 * ph).sin() + 0.2 * (1.7 * ph + 1.0).sin(), ph.sin() + 0.25 * (2.3 * ph).sin()) * sway;
            ev.look_kick += target - self.aim_sway;
            self.aim_sway = target;
            let gun = &self.guns[gi];
            ev.fov_scale = gun.ctl.current_fov_deg() / HIP_FOV;
            ev.shoulder_aim = !first_person && input.aim && can_fight;
            if let Some(p) = gun.reload_progress() {
                ev.anim_action = ev.anim_action.or(Some((5, p)));
            }
            if let Some((seq, spread)) = gt.fired {
                self.since_shot = 0.0;
                self.fire_anim = 1.0;
                noise = 90.0;
                self.fire(gi, seq, spread, world, t, &mut ev);
            }
            if self.fire_anim > 0.0 {
                ev.anim_action = ev.anim_action.or(Some((4, 1.0 - self.fire_anim)));
            }
            if !first_person && (input.aim || self.since_shot < 0.6) && can_fight {
                ev.face_yaw = ev.face_yaw.or(Some(cam_flat.x.atan2(cam_flat.z)));
            }
        }

        // ---- enemies
        let pv = PlayerView { feet: player.pos, chest: player.pos + Vec3::Y * 1.3, vel: player.velocity, alive: alive && !in_vehicle, noise_radius: noise, look: self.dir };
        self.minds.think(&mut self.enemies, world, &pv, t);
        for i in 0..self.enemies.len() {
            let acts = self.enemies[i].step(i, world, &pv, t);
            for a in acts {
                match a {
                    EnemyAct::Fire { proj, muzzle } => {
                        let f = proj.velocity.normalize_or(Vec3::Z);
                        self.fx.muzzle_flash(Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::Z, f), muzzle), 1.2);
                        ev.causal.push((muzzle, 0.25, ImpulseKind::GunSmoke));
                        self.ballistics.spawn(proj, Shooter::Enemy(i), true, muzzle);
                    }
                    EnemyAct::Telegraph => self.telegraph = 0.6,
                    EnemyAct::Strike { from, facing, reach, damage } => {
                        let chest = player.pos + Vec3::Y * 1.2;
                        if alive && !mtick.invulnerable && melee::in_arc(from, facing, chest, reach, 70.0, 0.35) && raycast::line_of_sight(world, from + Vec3::Y * 1.2, chest, t) {
                            self.enemy_strike(Some(i), damage, from, &mut ev);
                        }
                    }
                }
            }
            let e = &self.enemies[i];
            if e.crashed(world) && e.dead_time > 0.0 && (e.dead_time - DT) < 0.05 + DT {
                // fresh crash: fireball, debris, dust ring and a little blast damage
                let p = e.pos;
                ev.causal.push((p, 2.5, ImpulseKind::Explosion));
                ev.impulses.push((p, 2500.0));
                self.fx.burst(p, 40, 9.0);
                ev.camera_shake = ev.camera_shake.max((1.0 - p.distance(player.pos) / 40.0).max(0.0));
                let d = p.distance(player.pos + Vec3::Y);
                if d < 5.0 && alive {
                    let dmg = 30.0 * (1.0 - d / 5.0);
                    self.player.hp = (self.player.hp - dmg as f64).max(0.0);
                    ev.player_damage += dmg;
                }
            }
        }
        for a in std::mem::take(&mut self.town_acts) {
            match a {
                EnemyAct::Fire { proj, muzzle } => {
                    let f = proj.velocity.normalize_or(Vec3::Z);
                    self.fx.muzzle_flash(Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::Z, f), muzzle), 0.8);
                    ev.causal.push((muzzle, 0.2, ImpulseKind::GunSmoke));
                    self.ballistics.spawn(proj, Shooter::Enemy(TOWN_SHOOTER), true, muzzle);
                }
                EnemyAct::Telegraph => self.telegraph = 0.6,
                EnemyAct::Strike { from, facing, reach, damage } => {
                    let chest = player.pos + Vec3::Y * 1.2;
                    if alive && !mtick.invulnerable && melee::in_arc(from, facing, chest, reach, 70.0, 0.35) && raycast::line_of_sight(world, from + Vec3::Y * 1.2, chest, t) {
                        self.enemy_strike(None, damage, from, &mut ev);
                    }
                }
            }
        }
        // respawn the long dead when the player is away
        for e in &mut self.enemies {
            if e.dead_time > 45.0 && e.home.distance(player.pos) > 80.0 {
                e.respawn();
            }
        }

        // ---- projectiles
        let mut world_targets = Vec::new();
        for (i, e) in self.enemies.iter().enumerate() {
            e.hit_spheres(i, &mut world_targets);
        }
        self.range.hit_spheres(t, &mut world_targets);
        world_targets.extend(self.car_targets.iter().chain(&self.townsfolk).copied());
        let player_targets = self.player_spheres(mtick.invulnerable || in_vehicle);
        for se in self.ballistics.step(world, &world_targets, &player_targets, t) {
            self.shot_event(se, &mut ev);
        }
        self.fx.tracers.clear();
        for b in &self.ballistics.bullets {
            if b.tracer {
                self.fx.tracers.push((b.tail, b.visual_head()));
            }
        }

        // ---- upkeep
        self.fx.step(world);
        self.range.step();
        self.telegraph = (self.telegraph - DT).max(0.0);
        if let Some((_, tm)) = &mut self.marker {
            *tm -= DT;
            if *tm <= 0.0 {
                self.marker = None;
            }
        }
        for d in &mut self.damage_dirs {
            d.1 -= DT;
        }
        self.damage_dirs.retain(|d| d.1 > 0.0);
        self.kill_confirm.0 = (self.kill_confirm.0 - DT).max(0.0);
        for f in &mut self.feed {
            f.1 -= DT;
        }
        self.feed.retain(|f| f.1 > 0.0);
        if self.player.hp <= 0.0 {
            ev.player_dead = true;
        }
        for (p, s, _) in &ev.causal {
            ev.impulses.push((*p, *s * 1000.0));
        }
        ev
    }

    fn fire(&mut self, gi: usize, seq: u32, spread: f32, world: &dyn WorldQuery, t: f32, ev: &mut CombatEvents) {
        let gw = self.gun_world(&self.guns[gi]);
        let gun = &self.guns[gi];
        let muzzle = gw.transform_point3(gun.geo.muzzle);
        let (origin, aim) = if self.first_person {
            (self.eye, self.dir)
        } else {
            // converge on what the crosshair sees
            let aim_pt = raycast::raycast_world(world, self.eye, self.dir, 600.0, t).map_or(self.eye + self.dir * 600.0, |h| h.point);
            (muzzle, (aim_pt - muzzle).normalize_or(self.dir))
        };
        let single = gun.ctl.spec.pellets_per_shot <= 1;
        let dir = if single { weapons::cone_sample(aim, spread, &mut self.rng) } else { aim };
        self.tracer_count += 1;
        let tracer = gun.kind != WeaponKind::Rifle || self.tracer_count.is_multiple_of(3);
        let ctl = gun.ctl.clone();
        let kind = gun.kind;
        // only the view's frame is mirrored
        let port = gw.transform_point3(gun.geo.eject_port * if self.first_person { Vec3::ONE } else { Vec3::new(-1.0, 1.0, 1.0) });
        let right = gw.transform_vector3(if self.first_person { Vec3::X } else { Vec3::NEG_X }).normalize_or(Vec3::X);
        let up = gw.transform_vector3(Vec3::Y).normalize_or(Vec3::Y);
        let mxf = gw * Mat4::from_translation(gun.geo.muzzle);
        self.ballistics.fire(&ctl, Shooter::Player, origin, dir, muzzle, seq, spread, tracer);
        let flash = match kind {
            WeaponKind::Shotgun | WeaponKind::Sniper => 1.6,
            WeaponKind::Coil => 0.7,
            WeaponKind::Pistol => 0.8,
            _ => 1.0,
        };
        self.fx.muzzle_flash(mxf, flash);
        self.fx.eject(port, right, up, self.body.velocity, kind == WeaponKind::Shotgun);
        ev.causal.push((muzzle + dir * 0.3, if kind == WeaponKind::Shotgun { 0.6 } else { 0.25 }, ImpulseKind::GunSmoke));
        ev.camera_shake = ev.camera_shake.max(match kind {
            WeaponKind::Shotgun | WeaponKind::Sniper => 0.35,
            WeaponKind::Pistol => 0.08,
            _ => 0.1,
        });
    }

    fn mark(&mut self, m: Marker) {
        let rank = |m: Marker| match m {
            Marker::Hit => 0,
            Marker::Crit => 1,
            Marker::Parry => 2,
            Marker::Kill => 3,
        };
        if self.marker.is_none_or(|(o, _)| rank(m) >= rank(o)) {
            self.marker = Some((m, if m == Marker::Kill { 0.45 } else { 0.22 }));
        }
    }

    fn kill_feed(&mut self, e: usize, ev: &mut CombatEvents) {
        ev.kills += 1;
        self.kill_confirm = (1.4, if self.kill_confirm.0 > 0.0 { self.kill_confirm.1 + 1 } else { 1 });
        let name = match self.enemies[e].kind {
            EnemyKind::Drone => "Drone down",
            EnemyKind::Raider => "Raider down",
        };
        self.feed.push((name.to_string(), 4.0));
        if self.feed.len() > 4 {
            self.feed.remove(0);
        }
        if self.lock == Some(e) {
            self.lock = None;
        }
    }

    fn shot_event(&mut self, se: ShotEvent, ev: &mut CombatEvents) {
        match se {
            ShotEvent::Hit { shooter: Shooter::Player, target, point, dir, damage, zone, .. } if target >= TOWN_ID_BASE => {
                ev.town_hits.push(TownHit { who: ((target - TOWN_ID_BASE) / 8) as usize, point, dir, damage, zone, shot: true, cut: false, heavy: true });
                self.fx.body_hit(point, dir, false);
                self.mark(if zone == HitZone::Head { Marker::Crit } else { Marker::Hit });
            }
            ShotEvent::Hit { shooter: Shooter::Player, target, point, dir, damage, .. } if target >= CAR_ID_BASE => {
                ev.car_hits.push((((target - CAR_ID_BASE) / 4) as usize, point, dir, damage));
                self.fx.body_hit(point, dir, true);
                self.mark(Marker::Hit);
            }
            ShotEvent::Hit { shooter: Shooter::Player, target, zone, point, dir, damage, surface } => {
                if target >= PLATE_ID_BASE {
                    if self.range.hit(target, dir, damage * 0.08, self.time).is_some() {
                        self.fx.body_hit(point, dir, true);
                        self.mark(Marker::Hit);
                    }
                    return;
                }
                let idx = ((target - ENEMY_ID_BASE) / 8) as usize;
                let Some(e) = self.enemies.get_mut(idx) else { return };
                let metal = e.kind == EnemyKind::Drone || surface == SurfaceMaterial::Metal;
                let killed = e.take_hit(damage, damage * 0.7, dir);
                self.fx.body_hit(point, dir, metal);
                ev.impulses.push((point, damage * 4.0));
                if killed {
                    self.mark(Marker::Kill);
                    self.kill_feed(idx, ev);
                    if self.enemies[idx].kind == EnemyKind::Raider {
                        ev.causal.push((point, 0.5, ImpulseKind::ImpactDust));
                    }
                } else if matches!(zone, HitZone::Head | HitZone::Vulnerable) {
                    self.mark(Marker::Crit);
                } else {
                    self.mark(Marker::Hit);
                }
            }
            ShotEvent::Hit { shooter: Shooter::Enemy(_), point, dir, damage, zone, .. } => {
                let blocked = self.guarding && Vec3::new(dir.x, 0.0, dir.z).normalize_or_zero().dot(Vec3::new(self.body.yaw.sin(), 0.0, self.body.yaw.cos())) < -0.3;
                let mult = if blocked { 0.2 } else { 1.0 } * if zone == HitZone::Head { 1.5 } else { 1.0 };
                let dmg = damage * mult;
                self.player.hp = (self.player.hp - dmg as f64).max(0.0);
                if blocked {
                    self.player.posture.apply_posture_damage(dmg as f64 * 1.5);
                    self.fx.body_hit(point, dir, true);
                } else {
                    let st = self.player.poise.receive_poise_damage(dmg as f64 * 0.8, 0);
                    if st.stagger == PoiseStagger::PoiseBreak {
                        self.melee.stagger(st.stagger_ticks);
                    }
                }
                ev.player_damage += dmg;
                ev.camera_shake = ev.camera_shake.max(0.25);
                self.damage_dirs.push((-dir, 1.2));
                if !blocked {
                    ev.player_hits.push((point, dir, dmg));
                }
            }
            ShotEvent::Impact { hit, dir, ricochet, speed, .. } => {
                let style = fx::impact_on(&hit, self.collision.as_deref());
                self.fx.impact_styled(&hit, dir, if ricochet { 0.7 } else { 1.0 }, style);
                let kind = match style {
                    fx::ImpactStyle::Splash => ImpulseKind::Splash,
                    _ => ImpulseKind::ImpactDust,
                };
                // the lingering puff (Gaussian splats): sand and plaster
                // hang in the air, metal barely smokes
                let s = (speed / 900.0).clamp(0.1, 1.0) * 0.22 * style.puff();
                if s > 0.0 {
                    ev.causal.push((hit.point + hit.normal * 0.05, s, kind));
                }
            }
        }
    }

    fn enemy_strike(&mut self, from: Option<usize>, damage: f32, at: Vec3, ev: &mut CombatEvents) {
        let atk = IncomingAttack { hp_damage: damage as f64, posture_damage: 32.0, deflect_counter_posture: 55.0, block_posture_ratio: 0.6, block_chip_ratio: 0.12, block_atb_gain: 10.0 };
        let outcome = self.player.resolve_incoming_attack(&atk, from.map(|i| &mut self.enemies[i].duel.posture));
        let chest = self.body.pos + Vec3::Y * 1.3;
        let dir = (chest - at - Vec3::Y * 1.3).normalize_or(Vec3::Z);
        match outcome {
            DefendOutcome::PerfectDeflect { .. } => {
                self.mark(Marker::Parry);
                self.fx.body_hit(chest + dir * -0.5, dir, true);
                ev.hit_stop_s = ev.hit_stop_s.max(0.12);
                if let Some(i) = from {
                    self.enemies[i].stagger = 0.5;
                }
                ev.causal.push((chest, 0.3, ImpulseKind::ImpactDust));
            }
            DefendOutcome::LateBlock { hp_damage_taken, posture_broken, .. } => {
                ev.player_damage += hp_damage_taken as f32;
                self.fight_shove(dir, 0.25, ev);
                if posture_broken {
                    self.melee.stagger(70);
                    self.guarding = false;
                }
                self.fx.body_hit(chest - dir * 0.4, dir, true);
                ev.camera_shake = ev.camera_shake.max(0.3);
            }
            DefendOutcome::DirectHit { hp_damage_taken, .. } => {
                ev.player_damage += hp_damage_taken as f32;
                ev.player_hits.push((chest - dir * 0.2, dir, hp_damage_taken as f32 * 2.0));
                self.take_blow(dir, chest.y, (damage / 30.0).clamp(0.35, 1.0), ev);
                let st = self.player.poise.receive_poise_damage(45.0, 0);
                if st.stagger != PoiseStagger::None {
                    self.melee.stagger(st.stagger_ticks.max(20));
                }
                self.damage_dirs.push((-dir, 1.2));
                ev.camera_shake = ev.camera_shake.max(0.5);
                ev.hit_stop_s = ev.hit_stop_s.max(0.06);
            }
        }
    }

    /// Struck: the body reels and steps where the blow sends it. Without a
    /// fighting body it is just pushed.
    fn take_blow(&mut self, dir: Vec3, at: f32, power: f32, ev: &mut CombatEvents) {
        match self.weapon.arms().filter(|_| self.body.grounded && !self.first_person && self.body.mode != AvatarMode::Driving) {
            Some(arms) => self.fight.hurt(arms, self.body.pos, self.body.yaw, dir, at, power),
            None => ev.root_motion += dir * 0.45,
        }
    }

    /// Pushed back behind the guard.
    fn fight_shove(&mut self, dir: Vec3, dist: f32, ev: &mut CombatEvents) {
        match self.weapon.arms().filter(|_| self.body.grounded && !self.first_person) {
            Some(arms) => self.fight.dodge_back(arms, self.body.pos, self.body.yaw, dir * dist),
            None => ev.root_motion += dir * dist,
        }
    }

    fn resolve_swing(&mut self, sw: melee::SwingQuery, origin: Vec3, facing: Vec3, ev: &mut CombatEvents, world: &dyn WorldQuery) {
        // a wall stops the blade; over a low one it reaches
        let shoulder = origin + Vec3::Y * 1.2;
        let time = self.time;
        let clear = |to: Vec3| raycast::line_of_sight(world, shoulder, to, time);
        self.swing_hits.retain(|(s, _)| *s == sw.serial);
        let data = melee::weapon_data(self.melee.arms, sw.id);
        for i in 0..self.enemies.len() {
            if self.swing_hits.contains(&(sw.serial, i)) {
                continue;
            }
            let e = &self.enemies[i];
            if !e.alive() {
                continue;
            }
            let radius = if e.kind == EnemyKind::Drone { 0.6 } else { 0.35 };
            if !melee::in_arc(origin, facing, e.center(), sw.reach, sw.arc_deg, radius) || !clear(e.center()) {
                continue;
            }
            self.swing_hits.push((sw.serial, i));
            let hz = if e.kind == EnemyKind::Drone { 0.8 } else { 0.6 };
            let hl = self.player.sharpness.evaluate_hit(data.spec.damage, data.motion_value, hz, true);
            let dmg = (data.spec.damage * hl.damage_multiplier.max(0.6)) as f32;
            let e = &mut self.enemies[i];
            let point = e.center() - facing * radius;
            let killed = if sw.id == MoveId::Riposte && e.duel.posture.is_posture_broken() {
                // the riposte damage lands through the duel state; take_hit then reports the kill
                let _ = e.duel.receive_riposte(data.spec.damage);
                e.take_hit(0.0, data.poise_damage as f32, facing)
            } else {
                e.duel.posture.apply_posture_damage(data.posture_damage);
                e.take_hit(dmg, data.poise_damage as f32, facing)
            };
            // Raiders step back with the blow, drones are knocked.
            if e.kind == EnemyKind::Drone {
                e.vel += facing * data.spec.pushback_distance * 6.0;
            } else {
                e.reel(facing, 1.45, if sw.id.is_heavy() { 1.0 } else { 0.7 });
            }
            self.melee.apply_hit_stop(hl.attacker_hitlag_ticks + data.spec.hitstop_frames as u32);
            ev.hit_stop_s = ev.hit_stop_s.max((hl.defender_hitlag_ticks + data.spec.hitstop_frames as u32) as f32 * DT);
            ev.camera_shake = ev.camera_shake.max(if sw.id.is_heavy() { 0.45 } else { 0.2 });
            let metal = e.kind == EnemyKind::Drone;
            self.fx.body_hit(point, facing, metal);
            ev.causal.push((point, if sw.id.is_heavy() { 0.6 } else { 0.3 }, ImpulseKind::ImpactDust));
            if killed {
                self.mark(Marker::Kill);
                self.kill_feed(i, ev);
            } else {
                self.mark(if sw.id.is_heavy() || sw.id == MoveId::Riposte { Marker::Crit } else { Marker::Hit });
            }
        }
        let folk = std::mem::take(&mut self.townsfolk);
        for t in folk.iter().filter(|t| t.id % 8 == 1) {
            let who = ((t.id - TOWN_ID_BASE) / 8) as usize;
            if self.swing_hits.contains(&(sw.serial, 40_000 + who)) || !melee::in_arc(origin, facing, t.center, sw.reach, sw.arc_deg, 0.35) || !clear(t.center) {
                continue;
            }
            self.swing_hits.push((sw.serial, 40_000 + who));
            let heavy = sw.id.is_heavy() || sw.id == MoveId::Riposte;
            let point = t.center - facing * 0.3 + Vec3::Y * 0.15;
            ev.town_hits.push(TownHit { who, point, dir: facing, damage: data.spec.damage as f32, zone: HitZone::Torso, shot: false, cut: self.melee.arms != Arms::Fists, heavy });
            self.melee.apply_hit_stop(data.spec.hitstop_frames as u32);
            ev.hit_stop_s = ev.hit_stop_s.max(data.spec.hitstop_frames as f32 * DT);
            ev.camera_shake = ev.camera_shake.max(if heavy { 0.35 } else { 0.15 });
            self.mark(if heavy { Marker::Crit } else { Marker::Hit });
        }
        self.townsfolk = folk;
        for t in &self.car_targets {
            let car = ((t.id - CAR_ID_BASE) / 4) as usize;
            if self.swing_hits.contains(&(sw.serial, 20_000 + car)) || ev.car_blows.iter().any(|b| b.car == car) || !melee::in_arc(origin, facing, t.center, sw.reach, sw.arc_deg, t.radius) {
                continue;
            }
            let heavy = sw.id.is_heavy() || sw.id == MoveId::Riposte;
            let (wide, joules, mass) = melee::weight_of(self.melee.arms, heavy);
            let from = origin + Vec3::Y * if heavy { 0.72 } else { 0.95 };
            ev.car_blows.push(CarBlow { car, serial: sw.serial, from, dir: facing, reach: sw.reach, wide, joules, push: (2.0 * mass * joules).sqrt() });
        }
        // the blade rings the range plates too
        for i in 0..self.range.plates.len() {
            let c = self.range.plates[i].center(self.time);
            if !self.swing_hits.contains(&(sw.serial, 10_000 + i)) && melee::in_arc(origin, facing, c, sw.reach, sw.arc_deg, 0.3) && clear(c - facing * 0.1) {
                self.swing_hits.push((sw.serial, 10_000 + i));
                self.range.hit(PLATE_ID_BASE + i as u64, facing, 3.0, self.time);
                self.mark(Marker::Hit);
            }
        }
    }

    /// A [`CarBlow`] has landed here.
    pub fn car_struck(&mut self, b: &CarBlow, at: Vec3) {
        self.swing_hits.push((b.serial, 20_000 + b.car));
        self.fx.body_hit(at, b.dir, true);
        self.melee.apply_hit_stop(6);
        self.mark(Marker::Hit);
    }

    /// Tell combat where the hero holds the weapon this frame, and whether it shows. `hand_xform`
    /// maps the weapon grip frame (origin in the palm, +Z along the barrel / blade, +Y up, +X
    /// left) to world space. The hero draws the weapon, except for an imported model.
    pub fn set_hand(&mut self, hand_xform: Mat4, shows: bool) {
        self.hand_xform = Some(hand_xform);
        self.hand_shows = shows;
    }

    /// In first person, if the hero has arms of their `own` to show: what brings them, who holds a weapon at `place`, to where the
    /// view has it. From then on the hero's own arms and weapon are the view's, until this gives none.
    pub fn into_view(&mut self, own: bool, place: Option<Mat4>, eye: Vec3, dir: Vec3) -> Option<Mat4> {
        if self.first_person {
            // the picture's own eye: the last step's is a frame old, and a gun held to it swims
            (self.eye, self.dir) = (eye, dir);
        }
        let out = self.first_person && !self.holstered && self.player.hp > 0.0 && self.body.mode != AvatarMode::Driving;
        let fists = self.weapon == WeaponKind::Fists;
        let shift = place.or(fists.then_some(Mat4::IDENTITY)).filter(|_| own && out).map(|place| {
            if fists {
                return Mat4::IDENTITY; // they are where they are
            }
            // a blade's edge is away from the eyes
            let local = self.current_gun().map_or_else(|| self.blade_local() * Mat4::from_rotation_z(std::f32::consts::PI), |g| g.viewmodel_local(self.obstruct));
            // the view's frame is mirrored, a body must not be
            camera_frame(self.eye, self.dir) * self.lowered() * local * Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0)) * place.inverse()
        });
        self.own_arms = shift.is_some();
        shift
    }

    /// The view's weapon sinks while it is changed.
    fn lowered(&self) -> Mat4 {
        Mat4::from_translation(Vec3::new(0.0, -0.25 * self.switch_anim, 0.0)) * Mat4::from_rotation_x(0.6 * self.switch_anim)
    }

    /// A blade in first person: held low on the right, it swings across the view.
    fn blade_local(&self) -> Mat4 {
        let (swing, k) = match self.melee.attacking() {
            Some((id, tick)) => {
                let s = melee::weapon_data(self.melee.arms, id).spec;
                let total = (s.startup_frames + s.active_frames + s.recovery_frames) as f32 * 2.0;
                (Some(id), tick as f32 / total)
            }
            None => (None, 0.0),
        };
        let guard = if self.guarding { 1.0 } else { 0.0 };
        let mut pos = Vec3::new(0.22 - 0.12 * guard, -0.17 + 0.07 * guard, 0.42);
        let mut rot = Quat::from_rotation_x(-0.9 + 0.5 * guard) * Quat::from_rotation_z(-0.3 - 1.0 * guard);
        if let Some(id) = swing {
            let dir = if matches!(id, MoveId::Light2) { -1.0 } else { 1.0 };
            let arc = (k * 1.4).min(1.0);
            let a = (arc * std::f32::consts::PI).cos() * dir;
            pos = Vec3::new(0.3 * a, -0.05 - 0.15 * arc, 0.5);
            rot = Quat::from_rotation_y(-1.2 * a) * Quat::from_rotation_x(-0.2 - 0.9 * arc) * Quat::from_rotation_z(-1.4 * dir);
        }
        Mat4::from_rotation_translation(rot, pos)
    }

    /// What the hero draws as a gun in the hand.
    pub fn gun_in_hand(&self) -> super::hero::InHand {
        match self.current_gun() {
            Some(g) if g.model.is_some() => super::hero::InHand::Elsewhere,
            Some(g) => super::hero::InHand::This(g.in_hand.clone()),
            None => super::hero::InHand::Usual,
        }
    }

    /// Textured draws (imported weapon models) produced by the last
    /// [`Combat::draws`] call.
    pub fn take_textured(&mut self) -> Vec<TexturedDraw> {
        std::mem::take(&mut self.textured)
    }

    /// Raiders become Persona people (plugin `persona-people`), built on a
    /// worker thread.
    pub fn use_persona_people(&mut self, seed: u64) {
        let who = (0..self.enemies.len()).filter(|i| self.enemies[*i].kind == EnemyKind::Raider).collect();
        let aside = self.raiders.aside;
        self.raiders = people::Raiders::build(self.enemies.len(), who, seed);
        self.raiders.aside = aside;
    }

    /// Raiders' bodies follow their moves beside the game from now on, a picture late.
    pub fn pose_aside(&mut self, on: bool) {
        self.raiders.aside = on;
    }

    /// The raiders who are near `eye`, as people. Call before [`Self::draws`],
    /// which draws the rest.
    pub fn draw_people(&mut self, eye: Vec3, world: &(dyn WorldQuery + Sync), t: f32) -> Vec<DynDraw> {
        self.raiders.poll(std::env::var_os("FP_WAIT_MODELS").is_some());
        self.raiders.next_frame();
        let all = self.raiders.draw_all(&mut self.enemies, eye, world, t);
        self.as_people = all.iter().map(Option::is_some).collect();
        all.into_iter().flatten().flatten().collect()
    }

    /// Everything combat draws this frame: hostiles, the range, effects and
    /// (in first person) the viewmodel with arms.
    pub fn draws(&mut self, t: f32) -> Vec<DynDraw> {
        self.draws_filtered(t, true, true)
    }

    pub(crate) fn has_weapon_model(&self, kind: WeaponKind) -> bool {
        self.guns.iter().any(|gun| gun.kind == kind && gun.model.is_some())
    }

    /// Use existing range props and effects with the imported weapon and
    /// camera. A level can suppress the generic first-person sleeve mesh.
    pub(crate) fn draw_range(
        &mut self,
        t: f32,
        equipment: bool,
        grip: Option<Mat4>,
        eye: Vec3,
        dir: Vec3,
    ) -> (Vec<DynDraw>, Vec<TexturedDraw>) {
        self.hand_xform = grip;
        self.eye = eye;
        self.dir = dir;
        let draws = self.draws_filtered(t, equipment, false);
        (draws, self.take_textured())
    }

    /// Left and right grip positions of the existing first-person weapon pose.
    pub(crate) fn range_grips(&self, eye: Vec3, dir: Vec3) -> Option<[Vec3; 2]> {
        let gun = self.current_gun()?;
        gun.model.as_ref()?;
        let pose = camera_frame(eye, dir) * self.range_viewmodel_matrix(gun);
        Some([pose.transform_point3(gun.geo.support_grip), pose.transform_point3(Vec3::ZERO)])
    }

    pub(crate) fn range_is_focused(&self) -> bool {
        self.current_gun().is_some_and(|gun| gun.ctl.ads_alpha >= 0.85)
    }

    fn range_viewmodel_matrix(&self, gun: &Gun) -> Mat4 {
        // The cooked range donors preserve their original opaque optic
        // geometry. Keep the target and the reticle visible above the stock
        // during focused aim, with the skinned hands following the same pose.
        let focused = gun.ctl.ads_alpha;
        Mat4::from_translation(Vec3::new(0.145, -0.115, 0.024) * focused)
            * self.viewmodel_matrix(gun)
    }

    fn viewmodel_matrix(&self, gun: &Gun) -> Mat4 {
        self.lowered() * gun.viewmodel_local(self.obstruct)
    }

    fn draws_filtered(&mut self, t: f32, equipment: bool, arms: bool) -> Vec<DynDraw> {
        let mut out = Vec::new();
        self.textured.clear();
        let drawn = std::mem::take(&mut self.as_people);
        for (i, e) in self.enemies.iter().enumerate() {
            if !drawn.get(i).is_some_and(|d| *d) && (e.alive() || e.dead_time < 40.0) {
                self.enemy_meshes.draws(e, &mut out);
            }
        }
        for p in &self.range.plates {
            out.push(DynDraw { skin: None, mesh: self.post_mesh.clone(), model: Mat4::from_rotation_translation(Quat::from_rotation_y(p.yaw), p.base + p.offset(t)) });
            out.push(DynDraw { skin: None, mesh: self.plate_mesh.clone(), model: p.plate_xf(t) });
        }
        if self.holstered {
            // nothing in the hands
        } else if equipment && self.first_person && self.player.hp > 0.0 && self.body.mode != AvatarMode::Driving {
            let mut tex = Vec::new();
            self.viewmodel(&mut out, &mut tex, arms);
            self.textured = tex;
        } else if equipment && let (Some(h), Some(m)) = (self.hand_xform, self.current_gun().and_then(|g| g.model.clone())) {
            // third person: Andreas's model in the hero's hand
            if self.hand_shows && self.player.hp > 0.0 && self.body.mode != AvatarMode::Driving {
                let mut tex = Vec::new();
                for p in &m.tp {
                    p.emit(h, &mut out, &mut tex);
                }
                self.textured = tex;
            }
        } else if equipment && arms && self.hand_xform.is_none() && self.player.hp > 0.0 && self.body.mode != AvatarMode::Driving {
            // no hero socket wired yet: draw the weapon at the stand-in hand
            let h = self.hand();
            let mesh = match self.weapon {
                w if !w.is_gun() => guns::blade_of(w).map_or_else(|| self.blade_mesh.clone(), guns::forged),
                _ => self.current_gun().map(|g| g.in_hand.clone()).unwrap_or_else(|| self.blade_mesh.clone()),
            };
            out.push(DynDraw { skin: None, mesh, model: h });
        }
        let batch = self.fx.batch(self.eye);
        if !batch.indices.is_empty() {
            out.push(DynDraw { skin: None, mesh: Arc::new(batch), model: Mat4::IDENTITY });
        }
        out
    }

    fn viewmodel(&self, out: &mut Vec<DynDraw>, tex: &mut Vec<TexturedDraw>, arms: bool) {
        let cam = camera_frame(self.eye, self.dir);
        if let Some(g) = self.current_gun() {
            let local = if arms { self.viewmodel_matrix(g) } else { self.range_viewmodel_matrix(g) };
            match &g.model {
                Some(m) => {
                    for p in &m.fp {
                        p.emit(cam * local, out, tex);
                    }
                }
                None if self.own_arms => {}
                None => out.push(DynDraw { skin: None, mesh: g.mesh.clone(), model: cam * local }),
            }
            if self.own_arms {
                return;
            }
            if !arms {
                return;
            }
            let pose = g.pose;
            // arms from the two-bone IK (camera space)
            let arms = [pose.primary_arm, pose.support_arm].map(|a| (a.shoulder, a.elbow));
            out.extend(guns::ViewArms::get().on_gun(local, g.kind == WeaponKind::Pistol, arms).into_iter().map(|(mesh, m)| DynDraw { skin: None, mesh, model: cam * m }));
        } else {
            if self.own_arms {
                return;
            }
            let m = self.lowered() * self.blade_local();
            out.extend(guns::ViewArms::get().on_blade(m, guns::blade_of(self.weapon)).into_iter().map(|(mesh, m)| DynDraw { skin: None, mesh, model: cam * m }));
        }
    }

    /// The minds of the nearest enemies that are alive: how far off each one
    /// is, what it does and the facts that count most.
    pub fn thoughts(&self) -> Vec<HudText> {
        if !self.show_thoughts {
            return Vec::new();
        }
        let mut near: Vec<(f32, usize)> = self.enemies.iter().enumerate().filter(|(_, e)| e.alive()).map(|(i, e)| (e.pos.distance(self.body.pos), i)).filter(|n| n.0 < 80.0).collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let lines = near.iter().take(5).filter_map(|&(far, i)| {
            let breath = self.enemies[i].body.as_ref().map_or(String::new(), |b| format!("  breath {:.0}%", b.avatar.stamina * 100.0));
            Some(format!("{:?} {far:.0} m{breath}  {}", self.enemies[i].kind, self.minds.thought(i)?))
        });
        lines.enumerate().map(|(k, text)| HudText { pos: Vec2::new(0.025, 0.30 + 0.03 * k as f32), size_px: 14.0, rgba: [1.0, 0.92, 0.7, 0.9], text }).collect()
    }

    /// The player's display: aim, hits, ammunition, who is locked on, warnings, and life and breath. Not `armed`: only the last two.
    pub fn show(&self, s: &mut Screen, first_person: bool, armed: bool) {
        if self.player.hp <= 0.0 {
            s.fill(MIDDLE, Vec2::new(-4000.0, -70.0), Vec2::new(8000.0, 110.0), 0.0, faded(NIGHT, 1.2));
            s.text(MIDDLE, Vec2::new(0.0, -15.0), 62.0, Align::Centre, EMBER, "You are down");
            return;
        }
        let v = self.vitals();
        s.vitals(v.health / v.max_health, v.stamina / v.max_stamina);
        if armed {
            self.show_gun(s, first_person);
        }
    }

    /// Of the player's display what belongs to the weapon in hand: aim, hits, ammunition, warnings.
    pub(crate) fn show_gun(&self, s: &mut Screen, first_person: bool) {
        if let Some(g) = self.current_gun() {
            let ads = g.ctl.ads_alpha;
            if ads < 0.85 || !first_person {
                // the gap follows the gun's cone at this moment
                let spread = g.ctl.current_spread_deg(&Gun::stance(self.body.speed, self.body.grounded, false, false));
                s.crosshair(7.0 + spread * 7.5, 1.0 - ads);
            }
            let (mag, cap) = (g.ctl.total_loaded_rounds() as usize, g.ctl.spec.magazine_capacity as usize);
            let shots = match format!("{:?}", g.ctl.fire_mode).as_str() {
                "Auto" | "Automatic" | "FullAuto" => 5,
                "Burst" => 3,
                _ => 1,
            };
            s.ammo(self.weapon.label(), mag, cap, g.ctl.reserve_ammo as usize, shots);
            if g.ctl.is_reloading() {
                s.text(MIDDLE, Vec2::new(0.0, 96.0), 22.0, Align::Centre, PAPER, "Reloading");
            } else if mag == 0 {
                s.key(MIDDLE, Vec2::new(0.0, 100.0), "R", "Reload", 1.0);
            }
        } else {
            s.text(RIGHT_LOW, Vec2::new(-MARGIN, -MARGIN), 22.0, Align::Right, QUIET, self.weapon.label());
            if !first_person {
                s.dot(MIDDLE, Vec2::ZERO, 2.0, faded(PAPER, 0.6));
            }
            if self.guarding {
                let p = self.player.posture.current / self.player.posture.max;
                s.bar(MIDDLE, Vec2::new(-80.0, 120.0), Vec2::new(160.0, 6.0), 1.0 - p as f32, if p > 0.75 { EMBER } else { PAPER });
            }
        }
        if let Some((m, tm)) = self.marker {
            if m == Marker::Parry {
                s.ring(MIDDLE, Vec2::ZERO, 34.0 + 90.0 * (0.4 - tm).max(0.0), 4.0, faded(SEA, tm * 4.0));
                s.text(MIDDLE, Vec2::new(0.0, -70.0), 28.0, Align::Centre, faded(SEA, tm * 4.0), "Parry");
            } else {
                // punch out and settle: white hit, gold critical, red kill
                let dur = if m == Marker::Kill { 0.45 } else { 0.22 };
                let k = (tm / dur).clamp(0.0, 1.0);
                let (c, long) = match m {
                    Marker::Crit => (GOLD, 13.0),
                    Marker::Kill => (EMBER, 17.0),
                    _ => ([1.0; 4], 10.0),
                };
                s.hit(13.0 + 9.0 * k * k, long, faded(c, k.sqrt()));
            }
        }
        if self.kill_confirm.0 > 0.0 {
            let k = (self.kill_confirm.0 / 0.4).min(1.0);
            let t = match self.kill_confirm.1 {
                0 | 1 => "Eliminated".to_string(),
                2 => "Double".to_string(),
                3 => "Triple".to_string(),
                n => format!("Eliminated × {n}"),
            };
            s.text(MIDDLE, Vec2::new(0.0, 80.0), 26.0, Align::Centre, faded(EMBER, k), t);
        }
        if self.telegraph > 0.0 {
            // a blow is coming: a ring that closes
            let k = (self.telegraph / 0.6).clamp(0.0, 1.0);
            s.ring(MIDDLE, Vec2::ZERO, 40.0 + 110.0 * k, 5.0, faded(EMBER, 1.2 - k));
        }
        if let Some(i) = self.lock {
            let e = &self.enemies[i];
            let d = e.center().distance(self.body.pos);
            let name = if e.kind == EnemyKind::Drone { "Drone" } else { "Raider" };
            s.text(TOP, Vec2::new(-150.0, MARGIN), 23.0, Align::Left, PAPER, name);
            s.text(TOP, Vec2::new(150.0, MARGIN), 20.0, Align::Right, QUIET, format!("{d:.0} m"));
            s.bar(TOP, Vec2::new(-150.0, MARGIN + 20.0), Vec2::new(300.0, 8.0), (e.duel.hp / e.duel.max_hp) as f32, EMBER);
            if e.kind == EnemyKind::Raider {
                if e.duel.posture.is_posture_broken() {
                    s.text(TOP, Vec2::new(0.0, MARGIN + 50.0), 22.0, Align::Centre, GOLD, "Open, strike!");
                } else {
                    let p = (e.duel.posture.current / e.duel.posture.max) as f32;
                    s.bar(TOP, Vec2::new(-150.0, MARGIN + 35.0), Vec2::new(300.0, 4.0), p, GOLD);
                }
            }
        }
        let f = Vec3::new(self.dir.x, 0.0, self.dir.z).normalize_or(Vec3::Z);
        let r = Vec3::new(-f.z, 0.0, f.x);
        for (d, tm) in &self.damage_dirs {
            s.blow(d.dot(r).atan2(d.dot(f)), (tm / 0.8).min(1.0));
        }
        for (i, (t, tm)) in self.feed.iter().enumerate() {
            s.text(RIGHT_TOP, Vec2::new(-MARGIN, MARGIN + 48.0 + 32.0 * i as f32), 21.0, Align::Right, faded(PAPER, tm.min(1.0)), t.clone());
        }
        // the shooting range keeps score
        if self.body.pos.distance(self.range.stand) < 60.0 {
            let mut t = format!("Hits {}", self.range.total_hits);
            for p in &self.range.plates {
                t.push_str(&format!("   {:.0} m: {}", p.distance, p.hits));
            }
            s.text(TOP, Vec2::new(0.0, MARGIN), 22.0, Align::Centre, PAPER, t);
        }
    }
}

/// Peak aim sway at full aim (radians): long guns on a breath sway less
/// than a handgun held out, the scoped rifle is magnified most.
fn sway_amp(w: WeaponKind) -> f32 {
    match w {
        WeaponKind::Sniper => 0.0032,
        WeaponKind::Pistol => 0.0022,
        WeaponKind::Shotgun => 0.0016,
        _ => 0.0013,
    }
}

#[cfg(test)]
mod tests {
    use super::raycast::test_world::FlatWorld;
    use super::*;

    fn body(pos: Vec3) -> AnimState {
        AnimState { pos, grounded: true, ..Default::default() }
    }

    fn range_at(w: &FlatWorld, p: Vec3) -> range::Range {
        range::Range::new(w, p)
    }

    #[test]
    fn hit_registration_on_range_plate() {
        let w = FlatWorld::new(0.0);
        let mut c = Combat::with_spawns(&[], range_at(&w, Vec3::ZERO));
        let plate = c.range.plates[0].clone();
        let eye = Vec3::new(0.0, 1.6, 0.0);
        let mut hits_before = 0;
        // aim straight at the 10 m plate; ADS for the tight cone, single taps
        for i in 0..240 {
            let target = plate.center(i as f32 * DT);
            let input = PlayInput { fire: i % 40 == 30, aim: true, ..Default::default() };
            c.step_120hz(&input, &body(Vec3::ZERO), eye, (target - eye).normalize(), true, &w, i as f32 * DT);
            hits_before = c.range.total_hits;
        }
        assert!(hits_before >= 4, "plate hits {hits_before}");
        assert!(c.range.plates[0].hits >= 4);
        assert!(c.range.plates[0].angle.abs() > 0.0 || c.range.plates[0].rate.abs() > 0.0);
    }

    #[test]
    fn shooting_an_enemy_kills_it_and_reports() {
        let w = FlatWorld::new(0.0);
        let raider = Vec3::new(0.0, 0.0, 15.0);
        let mut c = Combat::with_spawns(&[(EnemyKind::Raider, raider)], range::Range::default());
        let eye = Vec3::new(0.0, 1.6, 0.0);
        let mut kills = 0;
        for i in 0..(120 * 6) {
            let tgt = c.enemies[0].pos + Vec3::Y * 1.3;
            let input = PlayInput { fire: true, aim: true, ..Default::default() };
            let ev = c.step_120hz(&input, &body(Vec3::ZERO), eye, (tgt - eye).normalize(), true, &w, i as f32 * DT);
            kills += ev.kills;
            if kills > 0 {
                break;
            }
        }
        assert_eq!(kills, 1);
        assert!(!c.enemies[0].alive());
    }

    #[test]
    fn blade_combo_damages_and_kills_with_hit_stop() {
        let w = FlatWorld::new(0.0);
        let mut c = Combat::with_spawns(&[(EnemyKind::Raider, Vec3::new(0.0, 0.0, 1.8))], range::Range::default());
        c.weapon = WeaponKind::Blade;
        let hp0 = c.enemies[0].duel.hp;
        let mut stops = 0.0;
        let mut kills = 0;
        let mut me = Vec3::ZERO;
        for i in 0..(120 * 8) {
            // mash light while pressing in: the player keeps ~1.5 m from the raider and faces it
            let to = c.enemies[0].pos - me;
            let flat = Vec3::new(to.x, 0.0, to.z);
            if flat.length() > 1.6 {
                me += flat.normalize() * (flat.length() - 1.5).min(5.0 * DT);
            }
            let dir = flat.normalize_or(Vec3::Z);
            let mut b = body(me);
            b.yaw = dir.x.atan2(dir.z);
            let input = PlayInput { fire: i % 20 < 2, ..Default::default() };
            let ev = c.step_120hz(&input, &b, me + Vec3::new(0.0, 1.7, 0.0) - dir * 3.0, dir, false, &w, i as f32 * DT);
            stops += ev.hit_stop_s;
            kills += ev.kills;
            c.stamina.current = 100.0;
            c.player.hp = c.player.max_hp;
            if kills > 0 {
                break;
            }
        }
        assert!(c.enemies[0].duel.hp < hp0);
        assert_eq!(kills, 1, "blade kills the raider");
        assert!(stops > 0.0, "hit-stop reported");
    }

    #[test]
    fn a_wall_stops_blades_and_a_low_one_does_not() {
        use foreplay_gameplay::testworld::{SolidBox, TestWorld};
        // you at 0, a raider 1.8 m on, a wall 20 cm thick between, `high` metres
        let hurt = |high: f32, striking: bool| {
            let mut w = TestWorld::flat();
            w.boxes.push(SolidBox { min: Vec3::new(-3.0, 0.0, 0.8), max: Vec3::new(3.0, high, 1.0) });
            let at = Vec3::new(0.0, 0.0, 1.8);
            let mut c = Combat::with_spawns(&[(EnemyKind::Raider, at)], range::Range::default());
            c.weapon = WeaponKind::Blade;
            let hp = c.enemies[0].duel.hp;
            let mut taken = 0.0;
            for i in 0..(120 * 4) {
                c.enemies[0].pos = at;
                c.enemies[0].yaw = std::f32::consts::PI;
                c.enemies[0].alert = 8.0;
                let input = PlayInput { fire: striking && i % 40 < 2, ..Default::default() };
                let ev = c.step_120hz(&input, &body(Vec3::ZERO), Vec3::new(0.0, 1.7, -3.0), Vec3::Z, false, &w, i as f32 * DT);
                taken += ev.player_damage;
                c.stamina.current = 100.0;
                c.player.hp = c.player.max_hp;
            }
            (hp - c.enemies[0].duel.hp, taken)
        };
        assert_eq!(hurt(3.0, true).0, 0.0, "your blade went through the wall");
        assert_eq!(hurt(3.0, false).1, 0.0, "the raider's blade went through the wall");
        assert!(hurt(0.7, true).0 > 0.0, "a low wall stopped your blade");
        assert!(hurt(0.7, false).1 > 0.0, "a low wall stopped the raider");
    }

    #[test]
    fn perfect_guard_parries_a_machete() {
        let w = FlatWorld::new(0.0);
        let mut c = Combat::with_spawns(&[(EnemyKind::Raider, Vec3::new(0.0, 0.0, 1.6))], range::Range::default());
        c.weapon = WeaponKind::Blade;
        c.enemies[0].yaw = std::f32::consts::PI;
        c.enemies[0].alert = 8.0;
        // wait for the telegraph, then raise guard 6 ticks before the blade lands
        let mut parried = false;
        let mut guard_at: Option<u32> = None;
        for i in 0..(120 * 10) {
            let windup = c.enemies[0].windup;
            if windup == 6 && guard_at.is_none() {
                guard_at = Some(i);
            }
            let input = PlayInput { aim: guard_at.is_some_and(|g| i >= g && i < g + 40), ..Default::default() };
            let hp = c.player.hp;
            c.step_120hz(&input, &AnimState { yaw: 0.0, ..body(Vec3::ZERO) }, Vec3::new(0.0, 1.7, -3.0), Vec3::Z, false, &w, i as f32 * DT);
            if guard_at.is_some() && c.marker.is_some_and(|m| m.0 == Marker::Parry) {
                parried = true;
                assert_eq!(c.player.hp, hp, "no damage on a parry");
                break;
            }
            if guard_at.is_some_and(|g| i > g + 60) {
                guard_at = None;
            }
        }
        assert!(parried);
        assert!(c.enemies[0].duel.posture.current > 0.0, "parry hurts the attacker's posture");
    }

    /// Peak-to-peak aim sway over `secs` of aiming with `weapon`.
    fn sway_range(weapon: WeaponKind, crouch: bool, hold: bool, secs: f32) -> f32 {
        let w = FlatWorld::new(0.0);
        let mut c = Combat::with_spawns(&[], range::Range::default());
        c.weapon = weapon;
        let mut b = body(Vec3::ZERO);
        if crouch {
            b.mode = AvatarMode::Crouch;
        }
        let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
        let mut acc = Vec2::ZERO;
        for i in 0..(secs * 120.0) as usize {
            let input = PlayInput { aim: true, sprint: hold, ..Default::default() };
            let ev = c.step_120hz(&input, &b, Vec3::Y * 1.6, Vec3::Z, true, &w, i as f32 * DT);
            acc += ev.look_kick;
            if i > 120 {
                lo = lo.min(acc);
                hi = hi.max(acc);
            }
        }
        (hi - lo).length()
    }

    #[test]
    fn aiming_sways_with_breath_crouch_steadies_and_held_breath_stills_the_scope() {
        let rifle = sway_range(WeaponKind::Sniper, false, false, 6.0);
        let crouched = sway_range(WeaponKind::Sniper, true, false, 6.0);
        let held = sway_range(WeaponKind::Sniper, false, true, 3.5);
        let carbine = sway_range(WeaponKind::Rifle, false, false, 6.0);
        eprintln!("sway marksman {rifle:.4} crouched {crouched:.4} held {held:.4} carbine {carbine:.4}");
        assert!(rifle > 0.003 && rifle < 0.02, "marksman sway {rifle}");
        assert!(crouched < rifle * 0.75);
        assert!(held < rifle * 0.4);
        assert!(carbine < rifle);
    }

    #[test]
    fn impacts_read_the_surface_and_holes_fade() {
        use super::raycast::{WorldHit, WorldHitKind};
        use foreplay_gameplay::Surface;
        let hit = |kind| WorldHit { t: 1.0, point: Vec3::new(0.0, 0.0, 5.0), normal: Vec3::Y, kind };
        assert_eq!(fx::impact_style(&hit(WorldHitKind::Terrain(Surface::Sand))), fx::ImpactStyle::Sand);
        assert_eq!(fx::impact_style(&hit(WorldHitKind::Terrain(Surface::Rock))), fx::ImpactStyle::Stone);
        assert_eq!(fx::impact_style(&hit(WorldHitKind::Water)), fx::ImpactStyle::Splash);
        assert_eq!(fx::impact_style(&hit(WorldHitKind::Terrain(Surface::Grass))), fx::ImpactStyle::Dust);
        assert!(fx::ImpactStyle::Sand.puff() > fx::ImpactStyle::Sparks.puff());
        let w = FlatWorld::new(0.0);
        let mut f = fx::Fx::default();
        f.impact(&hit(WorldHitKind::Terrain(Surface::Rock)), -Vec3::Y, 1.0);
        f.impact(&hit(WorldHitKind::Water), -Vec3::Y, 1.0);
        let (chips, _, decals) = f.live_counts();
        assert!(chips > 10 && decals == 1, "chips {chips} decals {decals}");
        for _ in 0..(fx::DECAL_LIFE * 120.0) as usize + 2 {
            f.step(&w);
        }
        assert_eq!(f.live_counts().2, 0, "bullet holes fade after a while");
    }

    #[test]
    fn muzzle_flash_lights_the_scene_briefly() {
        let w = FlatWorld::new(0.0);
        let mut c = Combat::with_spawns(&[], range::Range::default());
        let input = PlayInput { fire: true, ..Default::default() };
        let mut lit = 0;
        for i in 0..60 {
            c.step_120hz(&input, &body(Vec3::ZERO), Vec3::Y * 1.6, Vec3::Z, true, &w, i as f32 * DT);
            if c.fx.lights().first().is_some_and(|l| l[3] > 1.0) {
                lit += 1;
            }
        }
        assert!(lit > 0 && lit < 50, "flash light ticks {lit}");
        let input = PlayInput::default();
        for i in 0..20 {
            c.step_120hz(&input, &body(Vec3::ZERO), Vec3::Y * 1.6, Vec3::Z, true, &w, i as f32 * DT);
        }
        assert!(c.fx.lights().is_empty());
    }
}
