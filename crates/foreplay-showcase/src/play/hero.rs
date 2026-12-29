//! Andreas Xirtus: the procedural third-person hero.
//!
//! The character is sculpted as signed-distance fields (anatomy, garments,
//! hair, shoes) and polygonised once ([`build`]); every frame the
//! [`anim::Animator`] turns the simulation's [`AnimState`] into a pose on the
//! 30-joint rig ([`rig`]) and the mesh is CPU linear-blend skinned
//! ([`skin`]) into an `Arc<Mesh>` drawn as a [`DynDraw`]. Props (surfboard,
//! wingsuit membranes, parachute, weapons) are separate draws.
//!
//! The same machinery dresses and animates the townsfolk (`play::rpg`).
//!
//! When the SupraSurfer models are present ([`crate::play::asset_root`]),
//! the body is Andreas's own Meshy model instead ([`model::ModelBody`]):
//! `characters/andreas_xirtus_mixamo_all.glb`. It won a side-by-side render
//! against `characters/andreas-xirtus.glb` (see `examples/model_stills.rs`, `compare` mode):
//! the Mixamo export is one coherent 31k-triangle scan with a baked 4K
//! albedo + metal-rough (downscaled to 2K), Mixamo joint names so every
//! clip retargets without guesswork, and its own Walking/Running; the other
//! file pairs a photographic head with a 2.9k-vertex low-poly body, untextured
//! eyes and no clips, and its seams and flat body read as a stand-in at
//! third-person distance. The procedural rig still runs every frame: it
//! places the model (water line, board, seat), supplies the poses no clip
//! covers and answers `joint_world` in its own convention.

pub mod anim;
pub mod body;
pub mod build;
pub mod fight;
pub mod ground;
pub mod idle;
pub mod jump;
pub mod learned;
pub mod look;
pub mod model;
pub mod motion;
pub mod person;
pub mod props;
pub mod rig;
pub mod sdf;
pub mod skin;
pub mod swimming;

use foreplay_gameplay::vehicle::seat::Cockpit;
use crate::mesh::Mesh;
use crate::play::DynDraw;
use anim::{Animator, Gait};
pub use anim::Held;
use bevy_math::{Mat4, Quat, Vec3};
use build::{build_character, Detail, Preset};
use foreplay_gameplay::{AnimState, AvatarMode, WorldQuery};
use foreplay_people::grip::Place;
use rig::{Globals, Pose};
use skin::Character;
use std::sync::Arc;

/// The gun a hero shows in the hand.
#[derive(Clone, Debug)]
pub enum InHand {
    /// The carbine or the pistol.
    Usual,
    This(Arc<Mesh>),
    /// Something else draws it, at [`Hero::weapon_place`].
    Elsewhere,
}

/// A posed, skinned character with props.
pub struct Hero {
    pub ch: Arc<Character>,
    pub anim: Animator,
    body: Arc<Mesh>,
    /// GPU skinning of the procedural body: bind mesh and skin source, made
    /// on first use for the current `ch` (keyed by its vertex buffer).
    gpu_body: Option<(usize, Arc<Mesh>, Arc<dyn crate::gpu_skin::SkinSource>)>,
    boards: [Arc<Mesh>; 3],
    canopy: Arc<Mesh>,
    skateboard: Arc<Mesh>,
    wheel: (Arc<Mesh>, [Vec3; 4]),
    /// The whole-body skater of this frame, consumed by the next pose.
    pub rider: Option<foreplay_skate::rider::Rider>,
    /// The bike ridden this frame: where it holds the body, and where it stands.
    pub bike: Option<(foreplay_motion::riding::Perch, Mat4)>,
    last_t: f32,
    weapons: Vec<(Held, Arc<Mesh>)>,
    gun: InHand,
    external_held: bool,
    board_tier: u8,
    model: Mat4,
    globals: Globals,
    pose: Pose,
    mode: AvatarMode,
    aim_pitch: f32,
    /// The imported body (None: the procedural one).
    pub body_model: Option<model::ModelBody>,
    board_model: Option<Arc<Mesh>>,
    talking: bool,
    /// Hand / foot targets for this frame (traversal edges), consumed by the next pose.
    pub limb_ik: Option<crate::play::traverse::LimbIk>,
    learned_rx: Option<std::sync::mpsc::Receiver<Arc<foreplay_motion::database::Database>>>,
    learned_db: Option<Arc<foreplay_motion::database::Database>>,
    /// A Genny person as the body (None: one of the bodies above).
    pub person: Option<person::PersonBody>,
    /// The air, rain and water around the hero, for their living skin.
    pub around: foreplay_skin::Surroundings,
    person_rx: Option<std::sync::mpsc::Receiver<(person::PersonBody, rig::Skeleton)>>,
    /// Clothes on their way, and what keeps them coming ([`super::wardrobe::keep_dressed`]).
    clothes_rx: Option<(std::sync::mpsc::Receiver<super::people::Clothed>, Arc<()>)>,
}

impl std::fmt::Debug for Hero {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hero").field("triangles", &self.ch.triangle_count()).field("mode", &self.mode).field("board_tier", &self.board_tier).finish()
    }
}

impl Hero {
    /// The player character at full detail.
    pub fn andreas() -> Self {
        if let Some(asset) = crate::play::models::hero_asset() {
            let pre = Preset::andreas();
            return Self::from_model(asset, pre.prop, Gait::BRAWLER, pre.prop.height);
        }
        Self::from_character(Arc::new(Self::build(&Preset::andreas(), Detail::Hero)), Gait::BRAWLER)
    }

    /// An imported model driven through the procedural rig of `prop`
    /// (no SDF body is built), scaled to `height` metres.
    pub fn from_model(asset: Arc<crate::play::models::CharacterAsset>, prop: rig::Proportions, walk: Gait, height: f32) -> Self {
        let sk = rig::Skeleton::new(prop);
        let body = model::ModelBody::new(asset, &sk, height);
        let mut h = Self::from_character(Arc::new(Character { sk, mesh: Default::default() }), walk);
        h.body_model = Some(body);
        h.board_model = board_mesh();
        h
    }

    /// Build a character mesh (expensive: do it once, share the `Arc`).
    pub fn build(pre: &Preset, detail: Detail) -> Character {
        let (sk, mesh) = build_character(pre, detail);
        Character { sk, mesh }
    }

    /// Wrap a built character with its own animator and props.
    pub fn from_character(ch: Arc<Character>, walk: Gait) -> Self {
        let globals = Globals::solve(&ch.sk, &Pose::default());
        Self {
            ch,
            anim: Animator::new(walk),
            body: Arc::new(Mesh::new()),
            gpu_body: None,
            boards: [Arc::new(props::surfboard(0)), Arc::new(props::surfboard(1)), Arc::new(props::surfboard(2))],
            canopy: Arc::new(props::parachute()),
            skateboard: Arc::new(props::skateboard()),
            wheel: props::skate_wheel(),
            rider: None,
            bike: None,
            last_t: 0.0,
            weapons: [Held::Rifle, Held::Pistol, Held::Machete, Held::Great, Held::Dual, Held::Staff, Held::Spear, Held::Dagger, Held::Hatchet].into_iter().filter_map(|k| props::weapon(k).map(|m| (k, m))).collect(),
            gun: InHand::Usual,
            external_held: false,
            board_tier: 0,
            model: Mat4::IDENTITY,
            globals,
            pose: Pose::default(),
            mode: AvatarMode::Walk,
            aim_pitch: 0.0,
            body_model: None,
            board_model: None,
            talking: false,
            limb_ik: None,
            learned_rx: None,
            learned_db: None,
            around: foreplay_skin::Surroundings::mild(),
            person: None,
            person_rx: None,
            clothes_rx: None,
        }
    }

    /// Imported-model draws of the last pose (empty with the procedural body).
    pub fn textured(&self) -> Vec<crate::play::TexturedDraw> {
        self.body_model.as_ref().map(|b| b.draws.clone()).unwrap_or_default()
    }

    /// Idle clip by name for the imported body (townsfolk chatting); `None` = procedural stance.
    pub fn set_idle_clip(&mut self, name: Option<&str>) {
        if let Some(b) = self.body_model.as_mut() {
            b.idle_clip = name.and_then(|n| b.idle_clip_named(n));
        }
    }

    /// In a conversation: the imported body uses the procedural talk gestures.
    pub fn set_talking(&mut self, on: bool) {
        self.talking = on;
    }

    /// Board tier shown when paddling / surfing (0 rental, 1 shortboard, 2 heirloom).
    pub fn set_board_tier(&mut self, tier: u8) {
        self.board_tier = tier.min(2);
    }
    /// What the hands hold (combat sets it).
    pub fn set_held(&mut self, held: Held) {
        self.anim.held = held;
        self.external_held = false;
    }

    /// Keep the shared shoulder and reload pose while the level supplies
    /// the imported equipment at the right-hand socket.
    pub(crate) fn set_external_held(&mut self, held: Held) {
        self.anim.held = held;
        self.external_held = true;
    }

    pub fn set_steer(&mut self, s: f32) {
        self.anim.steer = s.clamp(-1.0, 1.0);
    }
    /// The seat to sit in, and how the car leans under its heading.
    pub fn set_seat(&mut self, seat: Option<(Cockpit, Quat)>) {
        self.anim.seat = seat;
    }
    /// Speech intensity 0..1 (jaw + gestures).
    pub fn set_talk(&mut self, a: f32) {
        self.anim.talk = a.clamp(0.0, 1.0);
        self.talking = a > 0.05;
    }
    /// The standing idle (stance, weight shift, glances, fidgets).
    pub fn set_idle_style(&mut self, s: idle::IdleStyle) {
        self.anim.idle = s;
    }

    /// Walk and run with the learned motion in `style` (`foreplay-motion`),
    /// from the moment it is built (~0.1 s on a worker thread).
    pub fn use_learned_motion(&mut self, style: foreplay_motion::own::Style) {
        self.learned_rx = Some(learned::Learned::spawn(style));
    }

    /// Someone from Persona's cast as the body, from the moment they are built
    /// (well under a second on a worker thread), and then in their clothes.
    pub fn use_person(&mut self, name: &'static str) {
        let (tx, rx) = std::sync::mpsc::channel();
        let (put, clothes) = std::sync::mpsc::channel();
        let waits = Arc::new(());
        let wanted = Arc::downgrade(&waits);
        std::thread::Builder::new()
            .name("hero-person".into())
            .spawn(move || {
                if let Some(mut b) = crate::play::people::GamePerson::named_in(name, crate::play::people::HAIR, |o| super::wardrobe::painted(name, o)).and_then(person::PersonBody::new) {
                    b.0.body.wrinkle(1);
                    b.0.body.skin = Some(crate::play::skin::GameSkin::new(&b.0.body.person));
                    b.0.body.flesh = Some(crate::play::flesh::GameFlesh::new(&b.0.body.person));
                    let of = b.0.body.fitting();
                    // Publish the player and the first fitted outfit together. Skin
                    // shading can hide painted colours while a garment is hanging.
                    let mut dressed = None;
                    if name == super::people::PLAYER && !cfg!(test)
                        && !std::env::var("FP_SEWN").is_ok_and(|v| v == "0")
                    {
                        let set = super::wardrobe::chosen();
                        let Some(first) = super::wardrobe::clothes(name, name, &of, &|| wanted.strong_count() > 0) else {
                            eprintln!("[hero] initial fitting failed, retaining the original character");
                            return;
                        };
                        b.0.body.change_into(first);
                        dressed = Some(set);
                    }
                    // Without a game to see them in, nobody needs clothes.
                    if tx.send(b).is_ok() && !cfg!(test) {
                        if let Some(set) = dressed {
                            if std::env::var_os("FP_WAIT_MODELS").is_some() { return; }
                            while super::wardrobe::chosen() == set {
                                if wanted.strong_count() == 0 { return; }
                                std::thread::sleep(std::time::Duration::from_millis(200));
                            }
                        }
                        super::wardrobe::keep_dressed(&[((), name, name.to_string(), of)], &|| wanted.strong_count() > 0, |(), c| put.send(c).is_ok());
                    }
                }
            })
            .ok();
        self.person_rx = Some(rx);
        self.clothes_rx = Some((clothes, waits));
    }

    /// A person ready made, walking on `moves` (other fighters than the player).
    pub fn of_person(body: crate::play::people::GamePerson, moves: Arc<foreplay_motion::database::Database>) -> Option<Self> {
        let (body, sk) = person::PersonBody::new(body)?;
        let mut h = Self::from_character(Arc::new(Character { sk, mesh: Default::default() }), Gait::BRAWLER);
        h.person = Some(body);
        h.anim.fight = fight::Fight::new(&h.ch.sk);
        h.anim.learned = learned::Learned::new(moves.clone(), &h.ch.sk);
        h.learned_db = Some(moves);
        Some(h)
    }

    /// The person gets real clothes ([`super::wardrobe::clothes`]).
    pub fn change_into(&mut self, c: super::people::Clothed) {
        if let Some(p) = &mut self.person {
            p.body.change_into(c);
        }
    }

    /// A person who only ever sits at the wheel ([`Self::set_seat`]).
    pub fn seated(body: crate::play::people::GamePerson) -> Option<Self> {
        let (body, sk) = person::PersonBody::new(body)?;
        let mut h = Self::from_character(Arc::new(Character { sk, mesh: Default::default() }), Gait::BRAWLER);
        h.person = Some(body);
        h.anim.held = Held::None;
        Some(h)
    }

    pub fn skeleton(&self) -> &rig::Skeleton {
        &self.ch.sk
    }

    /// Which gun is held as [`Held::Rifle`] or [`Held::Pistol`].
    pub fn set_gun(&mut self, gun: InHand) {
        self.gun = gun;
    }

    /// Is this one of the weapons a hand holds?
    pub fn is_weapon(&self, mesh: &Arc<Mesh>) -> bool {
        self.weapons.iter().any(|(_, m)| Arc::ptr_eq(m, mesh)) || matches!(&self.gun, InHand::This(m) if Arc::ptr_eq(m, mesh))
    }

    /// The torso gives to a hit: back and sideways, radians.
    pub fn set_flinch(&mut self, f: bevy_math::Vec2) {
        self.anim.flinch = f;
    }

    /// What shows on the face, when the body is a person. Strong feelings
    /// also take the mind off the feet.
    pub fn set_feels(&mut self, feels: foreplay_eris::inner::Feels) {
        self.anim.elsewhere = [feels.sad, feels.angry, feels.afraid, feels.pain, 0.5 * feels.happy].into_iter().fold(0.0, f32::max);
        self.anim.feels = feels.all();
        if let Some(p) = self.person.as_mut() {
            p.feels = feels;
        }
    }

    /// Whether the learned walking is loaded and in use.
    pub fn moves_learned(&self) -> bool {
        self.anim.learned_on
    }

    /// 0 fresh, 1 worn out: tired feet lift less.
    pub fn set_tired(&mut self, tired: f32) {
        self.anim.tired = tired;
    }

    /// What happened to the feet in the last [`Self::pose`]: a trip, a scuff,
    /// a missed step. Body, face and voice answer the same one.
    pub fn startle(&self) -> Option<foreplay_motion::reflex::Startle> {
        self.anim.learned.as_ref()?.startle()
    }

    /// Fell over their own feet (`foreplay_motion::fall`): where they are and
    /// which way they face, until they stand again.
    pub fn lies(&self) -> Option<(Vec3, f32)> {
        self.anim.learned.as_ref()?.lies()
    }

    /// Lying or falling as `body` does; the next [`Self::pose`] gets up from it.
    pub fn pose_limp(&mut self, body: &crate::play::ragdoll::Ragdoll, t: f32) -> Vec<DynDraw> {
        let p = body.pelvis();
        let frame = Mat4::from_translation(Vec3::new(p.x, p.y - self.ch.sk.bind[rig::HIPS].y, p.z));
        self.pose = body.to_pose(&self.ch.sk, frame);
        self.model = frame;
        self.globals = Globals::solve(&self.ch.sk, &self.pose);
        self.anim.last = self.pose;
        match self.person.as_mut() {
            Some(b) => b.draw(&self.globals, &self.pose, false, None, None, None, None, frame, t, 1.0 / 60.0),
            None => Vec::new(),
        }
    }

    /// Leg length of the person over the motion skeleton's, for the skate session.
    pub fn rider_scale(&self) -> Option<f32> {
        self.person.as_ref()?.rider_scale()
    }

    /// The veins under the hero's living skin.
    pub fn veins(&self) -> Option<crate::play::skin::VeinTable> {
        self.person.as_ref()?.veins()
    }

    /// The hero's wrinkles as their face folds them now.
    pub fn wrinkles(&self) -> Option<crate::play::skin::Wrinkled> {
        self.person.as_ref()?.wrinkles()
    }

    /// Wait for the fitted player and first outfit. Wardrobe changes continue
    /// independently and later character switches remain asynchronous.
    pub(crate) fn finish_startup_body(&mut self) -> bool {
        if let Some(rx) = self.person_rx.take() {
            match rx.recv() {
                Ok((body, sk)) => self.install_person(body, sk),
                Err(_) => eprintln!("[launch] Genny body unavailable, keeping the original hero"),
            }
        }
        self.person.is_some()
    }

    fn install_person(&mut self, body: person::PersonBody, sk: rig::Skeleton) {
        self.ch = Arc::new(Character { sk, mesh: Default::default() });
        self.person = Some(body);
        self.body_model = None;
        self.person_rx = None;
        // The motion has to be fitted to the new legs.
        self.anim.swimming = None;
        self.anim.fight = fight::Fight::new(&self.ch.sk);
        self.anim.learned = self.learned_db.clone().and_then(|db| learned::Learned::new(db, &self.ch.sk));
    }

    /// Bodies and motions that finished building move in.
    fn move_in(&mut self) {
        if let Some((body, sk)) = self.person_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.install_person(body, sk);
        }
        if let Some(p) = &mut self.person
            && !p.body.keeps_on
            && let Some((rx, _)) = &self.clothes_rx
        {
            let wait = std::env::var_os("FP_WAIT_MODELS").is_some();
            if let Some(c) = if wait { rx.recv().ok() } else { rx.try_recv().ok() } {
                p.body.change_into(c);
            }
        }
        if let Some(db) = self.learned_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.anim.learned = learned::Learned::new(db.clone(), &self.ch.sk);
            if self.body_model.is_none() {
                self.anim.fight = fight::Fight::new(&self.ch.sk);
            }
            self.learned_db = Some(db);
            self.learned_rx = None;
        }
    }

    /// What the fight wants the body to do (`play::combat::fight`).
    pub fn set_fight(&mut self, cue: Option<&crate::play::combat::fight::Cue>) {
        self.anim.cue = cue.cloned();
    }

    /// The feet as last posed, and the body's size, for the next move.
    pub fn fight_feet(&self) -> Option<(crate::play::combat::fight::Feet, f32)> {
        self.anim.fight.as_ref().map(|f| (fight::feet(&self.globals, self.model, f.scale), f.scale))
    }

    /// World point the head turns towards.
    pub fn set_look_at(&mut self, p: Option<Vec3>) {
        self.anim.look_at = p;
    }

    /// Which way the player looks: who runs one way and looks another does
    /// not see the kerb.
    pub fn set_gaze(&mut self, way: Option<Vec3>) {
        self.anim.gaze = way;
    }

    /// Pose, skin and return the draws for this frame (body first, then props).
    pub fn pose(&mut self, anim: &AnimState, world: &dyn WorldQuery, t: f32) -> Vec<DynDraw> {
        self.pose_with(anim, world, t, None)
    }

    /// [`Self::pose`] with the physical reaction layer ([`crate::play::ragdoll`]):
    /// flinches add onto the animation, ragdolls and get-ups replace it (the
    /// imported body then takes the procedural pose through its retarget and
    /// inertializes the switch).
    pub fn pose_with(&mut self, anim: &AnimState, world: &dyn WorldQuery, t: f32, phys: Option<&mut crate::play::ragdoll::Physique>) -> Vec<DynDraw> {
        self.move_in();
        // imported bodies look with the engine's anatomical solver on the
        // model itself; the procedural rig keeps its own look layer
        self.anim.flat_feet = self.body_model.is_some();
        let look_at = self.anim.look_at;
        if self.body_model.is_some() {
            self.anim.look_at = None;
        }
        // Hands on an edge carry the body: its feet are off the ground, and a
        // gait must not pull it down to stand on what it is getting over. Up a
        // wall it climbs until the hips are over the top.
        let mut seen = *anim;
        if self.limb_ik.as_ref().is_some_and(|ik| ik.procedural && ik.weight > 0.3) && (anim.mode != AvatarMode::Climb || anim.action > 0.35) {
            (seen.mode, seen.grounded, seen.action) = (AvatarMode::Air, false, -1.0);
        }
        let (mut pose, mut model) = self.anim.evaluate(&self.ch.sk, &seen, world, t);
        self.anim.look_at = look_at;
        let mut body_anim = seen;
        let mut upper = 0.0;
        if let Some(ph) = phys {
            if let Some(l) = ph.layer(&self.ch.sk, &pose, model) {
                pose = l.pose;
                upper = l.upper;
                if let Some(m) = l.model {
                    model = m;
                    // the imported body takes the procedural pose, feet free
                    body_anim.mode = AvatarMode::Air;
                    body_anim.grounded = false;
                    body_anim.action = -1.0;
                    body_anim.speed = 0.0;
                }
            }
            if let (Some(d), Some(b)) = (ph.blend_request.take(), self.body_model.as_mut()) {
                b.inertia.trigger(d);
            }
        }
        // Free hands only swing; holding a weapon, a wheel or a ledge they must fit it.
        let free = matches!(anim.mode, AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch | AvatarMode::Air | AvatarMode::Slide | AvatarMode::Swim | AvatarMode::Dive | AvatarMode::Wipeout);
        let grip = !free || self.anim.held != Held::None && !self.anim.fight.as_ref().is_some_and(|f| f.free_hands()) || self.limb_ik.as_ref().is_some_and(|ik| ik.weight > 0.01);
        if let Some(ik) = self.limb_ik.take().filter(|ik| ik.weight > 0.01) {
            let inv = model.inverse();
            let base = pose;
            let fwd = Vec3::Z;
            for (k, l) in [anim::LEFT, anim::RIGHT].into_iter().enumerate() {
                if let Some(h) = ik.hands[k] {
                    rig::two_bone_ik(&self.ch.sk, &mut pose, l.uarm, l.farm, l.hand, inv.transform_point3(h), Vec3::new(l.side * 0.6, -0.4, -1.0));
                }
                if let Some(f) = ik.feet[k] {
                    rig::two_bone_ik(&self.ch.sk, &mut pose, l.thigh, l.shin, l.foot, inv.transform_point3(f), fwd);
                }
            }
            pose = base.blend(&pose, ik.weight);
        }
        let anim = &body_anim;
        self.pose = pose;
        self.model = model;
        self.mode = anim.mode;
        self.aim_pitch = anim.aim_pitch;
        self.globals = Globals::solve(&self.ch.sk, &pose);
        let mut out = Vec::new();
        if let Some(b) = self.body_model.as_mut() {
            let dip = self.anim.landing_dip();
            b.proc_upper = upper;
            b.learned = self.anim.learned_on;
            b.stands = self.anim.learned.as_ref().map(|l| l.stands()).unwrap_or_default();
            b.update(&self.ch.sk, &pose, anim, self.anim.held, model, t, self.talking, look_at, world, dip);
        } else if self.person.is_some() {
            let thing = match self.anim.seat.as_ref().filter(|_| anim.mode == AvatarMode::Driving) {
                Some((k, _)) => Some((props::at_the_wheel(k), Place::At(Vec3::ZERO, Quat::IDENTITY))),
                None => self.shows(anim.mode).then(|| (props::handles(self.anim.held, self.both_hands(anim)), self.held_place())),
            };
            let off_thing = self
                .shows(anim.mode)
                .then(|| props::off_handle(self.anim.held))
                .flatten()
                .filter(|_| self.bike.is_none() && anim.mode != AvatarMode::Driving)
                .map(|h| (h, self.off_held_turn()));
            let p = self.person.as_mut().expect("just seen");
            p.works = Some((crate::play::skin::drive(anim), self.around, *anim));
            let dt = (t - self.last_t).clamp(0.0, 0.25);
            // A stumble is on the face over whatever was there.
            let calm = p.feels;
            if let Some(l) = self.anim.learned.as_ref().filter(|_| self.anim.learned_on) {
                p.feels = calm.over(l.feels());
                if let Some(s) = l.startle() {
                    p.caught = Some((s.strength, s.toward(anim.pos, anim.yaw, anim.velocity, 1.6)));
                }
            }
            out.extend(p.draw(&self.globals, &pose, grip, thing.filter(|_| self.bike.is_none()), off_thing, self.rider.as_ref(), self.bike.as_ref(), model, t, dt));
            p.feels = calm;
        } else if crate::gpu_skin::enabled() {
            let id = self.ch.mesh.verts.as_ptr() as usize ^ self.ch.mesh.verts.len();
            if self.gpu_body.as_ref().is_none_or(|g| g.0 != id) {
                let bind = Arc::new(Mesh { vertices: self.ch.mesh.verts.clone(), indices: self.ch.mesh.idx.clone(), ..Default::default() });
                let src: Arc<dyn crate::gpu_skin::SkinSource> = Arc::new(ProcSkin { mesh: bind.clone(), infl: self.ch.mesh.infl.clone() });
                self.gpu_body = Some((id, bind, src));
            }
            let (_, bind, src) = self.gpu_body.as_ref().expect("gpu body");
            let mats = Arc::new(self.globals.skin_mats(&self.ch.sk).to_vec());
            out.push(DynDraw { mesh: bind.clone(), model, skin: Some(crate::gpu_skin::SkinRef { source: src.clone(), mats }) });
        } else {
            Arc::make_mut(&mut self.body);
            let body = Arc::get_mut(&mut self.body).expect("unique after make_mut");
            self.ch.skin_into(&self.globals, body);
            out.push(DynDraw { skin: None, mesh: self.body.clone(), model });
        }
        self.last_t = t;
        let mut things = Vec::new();
        self.props(anim, &mut things);
        out.extend(match &mut self.person {
            Some(p) => p.with(things),
            None => things,
        });
        self.rider = None;
        self.bike = None;
        out
    }

    fn props(&self, a: &AnimState, out: &mut Vec<DynDraw>) {
        let (board, board_xf) = match &self.board_model {
            // Andreas's board: longer for the rental, shorter for the shortboard
            Some(m) => (m.clone(), Mat4::from_scale(Vec3::splat([1.12, 0.92, 1.0][self.board_tier as usize]))),
            None => (self.boards[self.board_tier as usize].clone(), Mat4::IDENTITY),
        };
        match a.mode {
            AvatarMode::Surf => out.push(DynDraw { skin: None, mesh: board, model: self.model * Mat4::from_translation(Vec3::new(0.0, 0.02, -0.05)) * board_xf }),
            AvatarMode::Paddle => {
                let hips_y = match self.body_model.as_ref().and_then(|b| b.hips_char()) {
                    Some(h) => h.y - 0.13,
                    None => self.ch.sk.bind[rig::HIPS].y - 0.17,
                };
                out.push(DynDraw { skin: None, mesh: board, model: self.model * Mat4::from_translation(Vec3::new(0.0, hips_y, 0.42)) * board_xf })
            }
            // the skateboard rides on the rig's own board pose (world space)
            AvatarMode::Skate | AvatarMode::Grind => {
                if let Some(b) = a.board {
                    let (pos, rot, spin) = self.rider.as_ref().map_or((b.pos, b.rot, 0.0), |r| r.board());
                    let deck = Mat4::from_rotation_translation(rot, pos);
                    out.push(DynDraw { skin: None, mesh: self.skateboard.clone(), model: deck });
                    for at in self.wheel.1 {
                        out.push(DynDraw { skin: None, mesh: self.wheel.0.clone(), model: deck * Mat4::from_rotation_translation(Quat::from_rotation_x(spin), at) });
                    }
                }
            }
            AvatarMode::Wingsuit => {
                // the membranes span the drawn body: the imported model's
                // joints when it is there, else the procedural rig's
                let g = self.drawn_globals();
                let m = props::wingsuit_membranes(&g, &self.ch.sk, 1.0);
                out.push(DynDraw { skin: None, mesh: Arc::new(m), model: self.model });
            }
            AvatarMode::Parachute => {
                let open = (a.mode_time / 0.8).clamp(0.05, 1.0);
                let s = Mat4::from_scale(Vec3::new(open, open.sqrt(), open));
                out.push(DynDraw { skin: None, mesh: self.canopy.clone(), model: self.model * s });
            }
            _ => {}
        }
        let Some(model) = self.weapon_place(a.mode) else { return };
        let gun = matches!(self.anim.held, Held::Rifle | Held::Pistol);
        let mesh = match &self.gun {
            InHand::This(m) if gun => Some(m),
            InHand::Elsewhere if gun => None,
            _ if self.external_held => None,
            _ => self.weapons.iter().find(|(k, _)| *k == self.anim.held).map(|w| &w.1),
        };
        if let Some(mesh) = mesh {
            out.push(DynDraw { skin: None, mesh: mesh.clone(), model });
            if self.anim.held == Held::Dual {
                let off_model = if let Some((at, turn)) = self.person.as_ref().and_then(|p| p.off_thing()) {
                    self.model * Mat4::from_rotation_translation(turn, at)
                } else {
                    let (hp, hr) = self.joint_world(rig::L_HAND);
                    let hand = hr * person::arm_rest(rig::L_HAND);
                    Mat4::from_rotation_translation(hand * self.off_held_turn(), hp + hand * (foreplay_motion::combat::LEFT_GRIP * self.ch.sk.scale()))
                };
                out.push(DynDraw { skin: None, mesh: mesh.clone(), model: off_model });
            }
        }
    }

    /// Where the held weapon is in the world, if it is out: its grip frame.
    pub fn weapon_place(&self, mode: AvatarMode) -> Option<Mat4> {
        if !self.shows(mode) {
            return None;
        }
        Some(if let Some((at, turn)) = self.person.as_ref().and_then(|p| p.thing()) {
            self.model * Mat4::from_rotation_translation(turn, at)
        } else {
            let (hp, hr) = self.joint_world(rig::R_HAND);
            match self.held_place() {
                Place::InHand(turn) => {
                    let hand = hr * person::arm_rest(rig::R_HAND);
                    Mat4::from_rotation_translation(hand * turn, hp + hand * (foreplay_motion::combat::GRIP * self.ch.sk.scale()))
                }
                Place::At(_, turn) => {
                    let (_, mr, _) = self.model.to_scale_rotation_translation();
                    Mat4::from_rotation_translation(mr * turn, hp + hr * (rig::arm_dir(-1.0) * 0.045 * self.ch.sk.scale()))
                }
            }
        })
    }

    /// Is the held weapon out while moving like this?
    fn shows(&self, mode: AvatarMode) -> bool {
        let up = matches!(mode, AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch | AvatarMode::Air);
        match self.anim.held {
            Held::None => false,
            Held::Machete | Held::Great | Held::Dual | Held::Staff | Held::Spear | Held::Dagger | Held::Hatchet => up,
            _ => up || mode == AvatarMode::Slide,
        }
    }

    /// Is the left hand on the held weapon too? Not on a two-handed weapon carried
    /// at the side, nor in a reload, a throw or a roll with a gun.
    fn both_hands(&self, a: &AnimState) -> bool {
        match self.anim.held {
            Held::Great | Held::Staff | Held::Spear => self.anim.fight.as_ref().is_some_and(|f| f.on() && !f.free_hands()),
            _ => !matches!(a.action_id, 1 | 2 | 3 | 5 | 6),
        }
    }

    /// Blades go where the hand goes; guns are aimed and the hands follow.
    fn held_place(&self) -> Place {
        match self.anim.held {
            Held::Machete | Held::Great | Held::Dual | Held::Staff | Held::Spear | Held::Dagger | Held::Hatchet => {
                Place::InHand(self.anim.fight.as_ref().map_or_else(foreplay_motion::combat::carried, |f| f.blade))
            }
            _ => {
                let palm = self.globals.pos[rig::R_HAND] + self.globals.rot[rig::R_HAND] * (rig::arm_dir(-1.0) * 0.045 * self.ch.sk.scale());
                Place::At(palm, Quat::from_rotation_x(-self.aim_pitch.clamp(-1.2, 1.2)))
            }
        }
    }

    /// Orientation of the off-hand blade in the left hand's axes (dual blades).
    fn off_held_turn(&self) -> Quat {
        self.anim.fight.as_ref().map_or_else(foreplay_motion::combat::carried_left, |f| f.off_blade)
    }

    /// Character-space joints of the body as drawn: the imported model's
    /// bones mapped onto our rig (wingsuit membranes, attachments), else the
    /// procedural globals.
    pub fn drawn_globals(&self) -> Globals {
        let mut g = self.globals;
        if let Some(p) = self.person.as_ref() {
            for j in 0..rig::NJ {
                g.pos[j] = p.joint(j).unwrap_or(g.pos[j]);
            }
        }
        if let Some(b) = self.body_model.as_ref() {
            let inv = self.model.inverse();
            let (_, mr, _) = self.model.to_scale_rotation_translation();
            let mri = mr.inverse();
            for j in 0..rig::NJ {
                if let Some((p, q)) = b.joint_world(self.model, j) {
                    g.pos[j] = inv.transform_point3(p);
                    g.rot[j] = (mri * q).normalize();
                }
            }
        }
        g
    }

    /// World transform of a joint from the last pose.
    pub fn joint_world(&self, j: usize) -> (Vec3, Quat) {
        if let Some(w) = self.body_model.as_ref().and_then(|b| b.joint_world(self.model, j)) {
            return w;
        }
        let (_, r, _) = self.model.to_scale_rotation_translation();
        let pos = self.person.as_ref().and_then(|p| p.joint(j)).unwrap_or(self.globals.pos[j]);
        (self.model.transform_point3(pos), r * self.globals.rot[j])
    }

    /// What [`Self::pose`] gave, without the head: for eyes that look out of it.
    #[must_use]
    pub fn headless(&self, mut body: Vec<DynDraw>) -> Vec<DynDraw> {
        const HEAD: f32 = 0.24;
        let (at, _) = self.joint_world(rig::HEAD);
        let up = (self.head_pos() - at).normalize_or(Vec3::Y);
        for d in &mut body {
            let (to, turn) = (d.model.inverse().transform_point3(at), d.model.inverse().transform_vector3(up));
            let gone: Vec<bool> = d.mesh.vertices.iter().map(|v| Vec3::from(v.pos) - to).map(|p| p.length_squared() < HEAD * HEAD && p.dot(turn) > -0.03).collect();
            if gone.contains(&true) {
                let m = Arc::make_mut(&mut d.mesh);
                m.indices = m.indices.chunks_exact(3).filter(|t| !t.iter().any(|i| gone[*i as usize])).flatten().copied().collect();
            }
        }
        body.retain(|d| !d.mesh.indices.is_empty());
        body
    }

    /// What [`Self::pose`] gave, down to the arms from above the elbow and what they hold.
    #[must_use]
    pub fn arms_only(&self, mut body: Vec<DynDraw>) -> Vec<DynDraw> {
        let Some(person) = &self.person else { return body };
        let arms = [[rig::L_UARM, rig::L_FARM, rig::L_HAND], [rig::R_UARM, rig::R_FARM, rig::R_HAND]].map(|a| a.map(|j| self.joint_world(j).0));
        // held still, the arm is close and its cut end would show; a swing shows more of the arm
        let swings = self.anim.fight.as_ref().is_some_and(|f| f.on());
        let from = if swings { 0.1 } else { 0.55 };
        // a hand that holds nothing would only hang in the picture
        let left = match self.anim.held {
            Held::Machete | Held::Dagger | Held::Hatchet => false,
            Held::Great | Held::Staff | Held::Spear => swings && self.anim.fight.as_ref().is_some_and(|f| !f.free_hands()),
            _ => true,
        };
        body.retain_mut(|d| {
            if self.is_weapon(&d.mesh) {
                return true;
            }
            // face and hair go with the head
            if d.model != self.model {
                return false;
            }
            let model = d.model;
            let m = Arc::make_mut(&mut d.mesh);
            if !person.cut_to_arms(m, [left, true], from) {
                cut_to_sleeves(m, model, &arms[usize::from(!left)..], from);
            }
            !m.indices.is_empty()
        });
        body
    }

    /// Eye point (between the eyes) in world space, for the first-person camera.
    pub fn head_pos(&self) -> Vec3 {
        if let Some(p) = self.body_model.as_ref().and_then(|b| b.head_pos(self.model)) {
            return p;
        }
        if let Some(p) = self.person.as_ref().and_then(|p| p.eyes()) {
            return self.model.transform_point3(p);
        }
        let s = self.ch.sk.scale();
        let g = &self.globals;
        let local = g.pos[rig::HEAD] + g.rot[rig::HEAD] * (Vec3::new(0.0, 0.098, 0.075) * s);
        self.model.transform_point3(local)
    }

    /// Model matrix of the body from the last pose.
    pub fn model(&self) -> Mat4 {
        self.model
    }

    /// Joint transforms (character space) from the last pose.
    pub fn globals(&self) -> &Globals {
        &self.globals
    }
}

/// Cuts clothes down to what is round `arms` from `from` down ([`person::down_arm`]). The front of
/// a shirt can be as near to an arm, but does not hang together with the sleeve.
fn cut_to_sleeves(m: &mut Mesh, model: Mat4, arms: &[[Vec3; 3]], from: f32) {
    let on = |p: Vec3, round: f32| arms.iter().map(|a| person::down_arm(p, *a, round, 0.0)).fold(-1.0, f32::max);
    let at: Vec<Vec3> = m.vertices.iter().map(|v| model.transform_point3(v.pos.into())).collect();
    let near: Vec<bool> = at.iter().map(|p| on(*p, 0.13) >= from).collect();
    m.indices = m.indices.chunks_exact(3).filter(|t| t.iter().all(|i| near[*i as usize])).flatten().copied().collect();
    let mut piece: Vec<u32> = (0..at.len() as u32).collect();
    fn root(piece: &mut [u32], mut i: u32) -> u32 {
        while piece[i as usize] != i {
            piece[i as usize] = piece[piece[i as usize] as usize];
            i = piece[i as usize];
        }
        i
    }
    for t in m.indices.chunks_exact(3) {
        let a = root(&mut piece, t[0]);
        for i in &t[1..] {
            let b = root(&mut piece, *i);
            piece[b as usize] = a;
        }
    }
    let mut sleeve = vec![false; at.len()];
    for i in m.indices.iter().copied() {
        let k = on(at[i as usize], 0.065);
        if (from..0.95).contains(&k) {
            sleeve[root(&mut piece, i) as usize] = true;
        }
    }
    m.indices = m.indices.chunks_exact(3).filter(|t| sleeve[root(&mut piece, t[0]) as usize]).flatten().copied().collect();
    // A short one ends above the elbow: before the eyes that is only a torn hem. Beside the
    // forearm hangs the shirt too, but only a sleeve goes all the way round it.
    let long = arms.iter().any(|[_, elbow, wrist]| {
        let d = *wrist - *elbow;
        let (u, v) = d.normalize_or(Vec3::Y).any_orthonormal_pair();
        let mut round = 0u8;
        for i in &m.indices {
            let p = at[*i as usize] - *elbow;
            let k = p.dot(d) / d.length_squared().max(1e-6);
            let off = p - d * k;
            if (0.35..0.8).contains(&k) && off.length() < 0.09 {
                round |= 1 << ((off.dot(v).atan2(off.dot(u)) / std::f32::consts::TAU + 0.5) * 7.99) as u8;
            }
        }
        round == u8::MAX
    });
    if !long {
        m.indices.clear();
    }
}

/// `props/simple_surf_board.glb` as an island mesh: deck up at y = 0, nose
/// towards +Z, fins (the blue "quilla" material) at the tail, ~2.1 m long.
pub fn board_mesh() -> Option<Arc<Mesh>> {
    static BOARD: std::sync::OnceLock<Option<Arc<Mesh>>> = std::sync::OnceLock::new();
    BOARD
        .get_or_init(|| {
            let m = crate::play::models::import::load(&crate::play::models::asset("props/simple_surf_board.glb")?, crate::play::models::import::Opts { textures: false, ..Default::default() }).ok()?;
            let mut mesh = m.merged_mesh_local(crate::mesh::mat::GLOSS_PAINT);
            let (lo, hi) = mesh.bounds();
            let ext = hi - lo;
            // the long axis becomes +Z, the thinnest one +Y
            let axes = [ext.x, ext.y, ext.z];
            let long = (0..3).max_by(|a, b| axes[*a].total_cmp(&axes[*b])).unwrap_or(2);
            let thin = (0..3).min_by(|a, b| axes[*a].total_cmp(&axes[*b])).unwrap_or(1);
            let pick = |v: Vec3, k: usize| [v.x, v.y, v.z][k];
            let c = (lo + hi) * 0.5;
            let side = 3 - long - thin;
            let fin_mat = m.materials.iter().position(|mt| mt.name.contains("quilla"));
            let mut fin_c = Vec3::ZERO;
            let mut nf = 0.0;
            if let Some(fm) = fin_mat {
                for p in m.parts.iter().filter(|p| p.material == fm) {
                    for v in &p.mesh.vertices {
                        fin_c += Vec3::from(v.pos);
                        nf += 1.0;
                    }
                }
            }
            let fin_c = if nf > 0.0 { fin_c / nf } else { c };
            // fins below the deck and at the tail (-Z)
            let sy = if pick(fin_c, thin) > pick(c, thin) { -1.0 } else { 1.0 };
            let sz = if pick(fin_c, long) > pick(c, long) { -1.0 } else { 1.0 };
            let k = 2.1 / axes[long].max(1e-3);
            let map = |v: Vec3| -> Vec3 {
                let d = v - c;
                Vec3::new(pick(d, side), pick(d, thin) * sy, pick(d, long) * sz) * k
            };
            let flip = (sy * sz) < 0.0;
            for v in &mut mesh.vertices {
                v.pos = map(Vec3::from(v.pos)).to_array();
                let n = Vec3::from(v.normal);
                v.normal = Vec3::new(pick(n, side), pick(n, thin) * sy, pick(n, long) * sz).normalize_or_zero().to_array();
            }
            // an odd number of axis flips/swaps mirrors the mesh: fix the winding
            let perm_odd = !matches!((side, thin, long), (0, 1, 2) | (1, 2, 0) | (2, 0, 1));
            if flip ^ perm_odd {
                for t in mesh.indices.chunks_mut(3) {
                    t.swap(1, 2);
                }
            }
            // deck top at y = 0 (fins hang below)
            let top = mesh.vertices.iter().filter(|v| v.pos[2].abs() < 0.3).map(|v| v.pos[1]).fold(f32::MIN, f32::max);
            for v in &mut mesh.vertices {
                v.pos[1] -= top;
            }
            Some(Arc::new(mesh))
        })
        .clone()
}

/// The procedural body's bind pose as a GPU skin source.
struct ProcSkin {
    mesh: Arc<Mesh>,
    infl: Vec<rig::Influence>,
}

impl crate::gpu_skin::SkinSource for ProcSkin {
    fn vertices(&self) -> &[crate::mesh::Vertex] {
        &self.mesh.vertices
    }
    fn influences(&self) -> Vec<([u32; 4], [f32; 4])> {
        self.infl.iter().map(|i| (i.j.map(u32::from), i.w)).collect()
    }
}
