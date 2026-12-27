//! A Genny person as the hero's body.
//!
//! The 30-joint rig keeps doing every move (walk, jump, climb, swim, boards,
//! weapons). It is built to the person's own measures, and each frame the
//! person takes over its pose: the balls of the feet land where the rig has
//! them, and so do the wrists when the hands hold on to something.

use super::rig::{self, Globals, Pose, Proportions, Skeleton, HIPS, NJ, PARENT};
use crate::play::people::{GamePerson, Laid};
use crate::workers::Away;
use crate::play::court::Baller;
use crate::play::pitch::Games;
use crate::play::stands::{Hands as Hands2, Spot, Stands};
use crate::play::skin::{VeinTable, Wrinkled};
use crate::play::DynDraw;
use foreplay_gameplay::AnimState;
use foreplay_skin::{Drive, Surroundings};
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_anatomy::pose::PoseSpec;
use foreplay_people::{FaceMuscles, Side};
use std::sync::{Arc, Mutex, PoisonError};
use foreplay_motion::body::{BodyDriver, BodyNames, BodyPose, GENNY};
use foreplay_motion::skeleton::{Globals as MotionGlobals, Skeleton as MotionSkeleton};
use foreplay_people::grip::{Grasp, Handles, Hands, Place};
use foreplay_people::motion::curl_hand;
use foreplay_people::mover::{body_bones, pose_spec, supple};
use foreplay_people::Person;
use foreplay_people::astride::{self, AstrideBody};
use foreplay_eris::inner::Feels;
use foreplay_motion::riding::Perch;
use foreplay_skate::rider::{Rider, SkaterBody};

/// Motion names of the rig's joints from the hips on.
const NAMES: [&str; NJ - 1] = [
    "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Head", "Jaw", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "RightShoulder", "RightArm",
    "RightForeArm", "RightHand", "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "RightLeg", "RightShin", "RightFoot", "RightToeBase", "LeftFingers1",
    "LeftFingers2", "LeftThumb", "RightFingers1", "RightFingers2", "RightThumb",
];

/// The rig has one neck joint, the people have seven vertebrae.
const GENNY_ON_RIG: BodyNames<'static> = BodyNames {
    spine: &[
        ("sacrum", "Hips", "Hips", 0.0),
        ("lumbar_5", "Hips", "Spine1", 0.4),
        ("lumbar_4", "Hips", "Spine1", 0.8),
        ("lumbar_3", "Spine1", "Spine2", 0.2),
        ("lumbar_2", "Spine1", "Spine2", 0.5),
        ("lumbar_1", "Spine1", "Spine2", 0.8),
        ("thoracic_12", "Spine2", "Chest", 0.2),
        ("thoracic_11", "Spine2", "Chest", 0.4),
        ("thoracic_10", "Spine2", "Chest", 0.7),
        ("thoracic_9", "Chest", "Chest", 0.0),
        ("cervical_7", "Chest", "Neck1", 0.6),
        ("cervical_5", "Neck1", "Head", 0.3),
        ("cervical_3", "Neck1", "Head", 0.7),
        ("skull", "Head", "Head", 0.0),
    ],
    limbs: GENNY.limbs,
    leg: GENNY.leg,
    arm: GENNY.arm,
    knuckle: GENNY.knuckle,
    sides: GENNY.sides,
};

/// Turns the T-pose's arm onto the rig's arm at rest.
pub(super) fn arm_rest(j: usize) -> Quat {
    use rig::*;
    match j {
        L_UARM | L_FARM | L_HAND | L_FING1 | L_FING2 | L_THUMB => Quat::from_rotation_z(-ARM_DROP),
        R_UARM | R_FARM | R_HAND | R_FING1 | R_FING2 | R_THUMB => Quat::from_rotation_z(ARM_DROP),
        _ => Quat::IDENTITY,
    }
}

/// The rig as a T-posed motion skeleton.
fn motion_skeleton(sk: &Skeleton) -> MotionSkeleton {
    let mut m = MotionSkeleton {
        names: NAMES.map(String::from).to_vec(),
        parents: (HIPS..NJ).map(|j| (j != HIPS).then(|| PARENT[j] - 1)).collect(),
        offsets: (HIPS..NJ).map(|j| arm_rest(PARENT[j]).inverse() * sk.offset(j)).collect(),
    };
    // The driver reads the height of the sole off the toe ends.
    for toe in [rig::L_TOE, rig::R_TOE] {
        m.names.push(format!("{}End", NAMES[toe - 1]));
        m.parents.push(Some(toe - 1));
        m.offsets.push(Vec3::new(0.0, -sk.bind[toe].y, 0.06));
    }
    m
}

/// The rig's proportions with this person's height, legs, arms and shoulders.
pub fn proportions(person: &Person) -> Option<Proportions> {
    let bones = body_bones(person);
    let at = |n: &str| bones.iter().find(|b| b.name == n).map(|b| b.head);
    let (hip, knee, ankle) = (at("femur.L")?, at("tibia.L")?, at("talus.L")?);
    let (shoulder, elbow, wrist) = (at("humerus.L")?, at("ulna.L")?, at("carpal_proximal.L")?);
    let one = Proportions { height: person.height_m, leg: 1.0, arm: 1.0, shoulder_half: shoulder.x, hip_half: hip.x };
    let s = one.height / 1.82;
    let sk = Skeleton::new(one);
    let length = |sk: &Skeleton, a: usize, b: usize| sk.offset(a).length() + sk.offset(b).length();
    let mut p = Proportions {
        shoulder_half: shoulder.x / s,
        hip_half: hip.x / s,
        arm: ((elbow - shoulder).length() + (wrist - elbow).length()) / length(&sk, rig::L_FARM, rig::L_HAND),
        ..one
    };
    let want = (knee - hip).length() + (ankle - knee).length();
    // Hips and knees rise with the legs, ankles do not: a few steps settle it.
    for _ in 0..8 {
        p.leg += (want - length(&Skeleton::new(p), rig::L_SHIN, rig::L_FOOT)) / (0.985 * s);
    }
    Some(p)
}

/// How far `p` is down an arm (shoulder, elbow, wrist): 0 at the shoulder, 1 at the elbow and
/// beyond, and below 0 if it is not `round` (m) the arm or `hand` (m) past the wrist.
pub(super) fn down_arm(p: Vec3, [shoulder, elbow, wrist]: [Vec3; 3], round: f32, hand: f32) -> f32 {
    let near = |a: Vec3, b: Vec3| {
        let d = b - a;
        let k = (p - a).dot(d) / d.length_squared().max(1e-6);
        (k >= 0.0 && p.distance(a + d * k.min(1.0)) < round).then_some(k.min(1.0))
    };
    if near(elbow, wrist).is_some() || (p - wrist).dot(wrist - elbow) > -0.02 && p.distance(wrist) < hand {
        return 1.0;
    }
    near(shoulder, elbow).unwrap_or(-1.0)
}

/// Somebody in a pose made beside the game.
struct Seen {
    draws: Vec<DynDraw>,
    /// Where in the world the hips were.
    hips: Vec3,
    /// Their skin then.
    veins: Option<VeinTable>,
    wrinkles: Option<Wrinkled>,
}

impl Seen {
    fn of(body: &GamePerson, draws: Vec<DynDraw>, hips: Vec3) -> Self {
        Self { draws, hips, veins: body.skin.as_ref().map(|s| s.veins.clone()), wrinkles: body.wrinkles.clone() }
    }
}

/// What [`PersonBody::draw`] returned last while the next pose is made beside the game.
struct Late {
    seen: Option<Seen>,
    fresh: Arc<Mutex<Option<Seen>>>,
    /// How far they have gone since.
    by: Mat4,
    /// What goes with that pose, and with the one being made.
    things: [Vec<DynDraw>; 2],
    /// The last call began a pose; it got a new one; it made one itself.
    sent: bool,
    came: bool,
    at_once: bool,
    /// Seconds since the last pose was begun.
    since: f32,
    nod: Quat,
}

impl Default for Late {
    fn default() -> Self {
        Self { seen: None, fresh: Arc::default(), by: Mat4::IDENTITY, things: Default::default(), sent: false, came: false, at_once: false, since: 0.0, nod: Quat::IDENTITY }
    }
}

impl Late {
    fn moved(&self, d: &DynDraw) -> DynDraw {
        DynDraw { model: self.by * d.model, ..d.clone() }
    }
}

/// What happens to somebody in one frame.
struct Now {
    feels: Feels,
    from: f32,
    caught: Option<(f32, [f32; 2])>,
    works: Option<(Drive, Surroundings, AnimState)>,
}

impl Now {
    /// The face of `body` goes on to `t`.
    fn lives(self, body: &mut GamePerson, t: f32) {
        (body.feels, body.from) = (self.feels, self.from);
        if let Some((strength, toward)) = self.caught {
            body.caught(strength, toward);
        }
        if let Some((drive, around, anim)) = &self.works {
            if let Some(s) = body.skin.as_mut() {
                (s.drive, s.around) = (*drive, *around);
            }
            if let Some(f) = body.flesh.as_mut() {
                f.does(anim);
            }
        }
        body.live(&FaceMuscles::default(), t);
    }
}

/// `body` in the pose `spec`, with its flesh and skin; `busy`: these hands hold something.
fn fleshed(body: &mut GamePerson, spec: &PoseSpec, skull: Vec3, turn: Quat, busy: [bool; 2], model: Mat4, t: f32) -> Option<Laid> {
    let mut laid = body.lay(spec, skull, turn)?;
    if let Some(f) = body.flesh.as_mut() {
        f.carries = busy;
    }
    body.flesh_out(&mut laid, model, t);
    skinned(body, &mut laid, model, t);
    Some(laid)
}

fn skinned(body: &mut GamePerson, laid: &mut Laid, model: Mat4, t: f32) {
    if let Some(s) = body.skin.as_mut() {
        s.lay(&mut laid.skin, t);
    }
    body.swing_cheeks(&mut laid.skin, laid.skull, laid.turn, model, t);
}

/// Everything to draw of `body` as it is `laid`, `dt` after the last time.
fn worn(body: &mut GamePerson, laid: Laid, dt: f32, model: Mat4, t: f32) -> Vec<DynDraw> {
    let loose = body.clothes(&laid.skin, dt, model);
    let mut all = body.wears(laid, t, model);
    all.extend(loose);
    all
}

/// The person on the rig.
pub struct PersonBody {
    pub body: Away<Box<GamePerson>>,
    /// What they feel now, for the next [`Self::draw`], and a stumble or the like since the last ([`GamePerson::caught`]).
    pub feels: Feels,
    pub caught: Option<(f32, [f32; 2])>,
    /// Flesh, skin and clothes are laid on the bones beside the game, a picture late.
    pub aside: bool,
    /// With `aside`: every picture shows a new pose, so it waits for one that is not ready yet (the player).
    pub steady: bool,
    /// How hard they work now, and in what air, for living skin and flesh in the next [`Self::draw`].
    pub works: Option<(Drive, Surroundings, AnimState)>,
    /// From the skull to between the eyes.
    eyes: Vec3,
    /// How far off they are looked at from ([`GamePerson::from`]).
    pub from: f32,
    late: Late,
    driver: BodyDriver,
    /// Rig joint -> bone of the person.
    joints: [Option<usize>; NJ],
    skull: usize,
    /// Hands on the rig's, 0..1, moving over a few frames.
    grip: f32,
    /// The same person's bones on a skateboard, seen from the character.
    skater: Option<SkaterBody>,
    /// And on two wheels.
    astride: Option<AstrideBody>,
    riding: BodyPose,
    /// How much of the pose is the skater's, 0..1, and how closed their hands are.
    on_board: f32,
    curl: f32,
    src: MotionGlobals,
    pose: BodyPose,
    hands: Option<Hands>,
    /// The thing in the hands, in character space.
    holds: Option<Grasp>,
    /// Optional separate left-hand weapon (dual blades), in character space.
    off_holds: Option<Grasp>,
    /// The last pose, in character space.
    laid: Laid,
    /// [`Self::arm_points`].
    arms: std::cell::OnceCell<Vec<[f32; 2]>>,
    /// They are at a thing or at the ball: [`Self::uses`] or [`Self::plays`] draws them, and
    /// [`Self::draw`] only poses them.
    pub busy: bool,
}

impl std::fmt::Debug for PersonBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PersonBody").field("height", &self.body.person.height_m).finish()
    }
}

impl PersonBody {
    /// The body and the rig to move it with.
    pub fn new(body: GamePerson) -> Option<(Self, Skeleton)> {
        let sk = Skeleton::new(proportions(&body.person)?);
        let moves = motion_skeleton(&sk);
        let mut driver = BodyDriver::new(&moves, &GENNY_ON_RIG, body_bones(&body.person))?;
        driver.set_supple(&moves, supple(&body.person.recipe));
        let bone = |n: &str| driver.bones.iter().position(|b| b.name == n);
        let mut joints = [None; NJ];
        {
            use rig::*;
            for (j, n) in [
                (HIPS, "sacrum"), (SPINE, "lumbar_4"), (SPINE1, "lumbar_1"), (CHEST, "thoracic_9"), (NECK, "cervical_7"), (HEAD, "skull"),
                (L_CLAV, "clavicle.L"), (L_UARM, "humerus.L"), (L_FARM, "ulna.L"), (L_HAND, "carpal_proximal.L"),
                (R_CLAV, "clavicle.R"), (R_UARM, "humerus.R"), (R_FARM, "ulna.R"), (R_HAND, "carpal_proximal.R"),
                (L_THIGH, "femur.L"), (L_SHIN, "tibia.L"), (L_FOOT, "talus.L"), (L_TOE, "toe_phalanx_proximal_3.L"),
                (R_THIGH, "femur.R"), (R_SHIN, "tibia.R"), (R_FOOT, "talus.R"), (R_TOE, "toe_phalanx_proximal_3.R"),
            ] {
                joints[j] = bone(n);
            }
        }
        let skull = bone("skull")?;
        let hands = Hands::new(&body.person);
        let skater = SkaterBody::new(&body.person);
        let astride = AstrideBody::new(&body.person);
        let eyes = body.eyes(Vec3::ZERO, Quat::IDENTITY);
        let body = Away::new(Box::new(body));
        Some((Self { feels: body.feels, caught: None, aside: false, steady: false, works: None, eyes, from: 0.0, late: Late::default(), body, driver, joints, skull, grip: 0.0, skater, astride, riding: BodyPose::default(), on_board: 0.0, curl: 0.3, src: MotionGlobals::default(), pose: BodyPose::default(), hands, holds: None, off_holds: None, laid: Laid::default(), arms: std::cell::OnceCell::new(), busy: false }, sk))
    }

    /// Leg length over the motion skeleton's, for [`Rider::new`].
    pub fn rider_scale(&self) -> Option<f32> {
        self.skater.as_ref().map(|s| s.scale)
    }

    /// Takes over the rig's pose and draws it. `grip`: the hands hold on to
    /// something, so they must be where the rig's are. `thing`: what they hold
    /// and where it is in character space. `rider`: they skate, and
    /// the whole body follows the board. `bike`: they ride, on such a perch in the
    /// frame of a bike that stands so in the world. `t`: game time, `dt` since the last call.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&mut self, g: &Globals, pose: &Pose, grip: bool, thing: Option<(Handles, Place)>, off_thing: Option<(foreplay_people::grip::Handle, Quat)>, rider: Option<&Rider>, bike: Option<&(Perch, Mat4)>, model: Mat4, t: f32, dt: f32) -> Vec<DynDraw> {
        self.src.pos.clear();
        self.src.pos.extend_from_slice(&g.pos[HIPS..]);
        self.src.rot.clear();
        self.src.rot.extend((HIPS..NJ).map(|j| g.rot[j] * arm_rest(j)));
        // What they feel is on the face and in how the head is held.
        let aside = self.aside && self.late.seen.is_some();
        (self.late.sent, self.late.came, self.late.at_once) = (false, false, !aside);
        if aside && self.steady {
            let _: &GamePerson = &self.body;
        }
        // asked once: a pose that gets ready further down waits for the next picture, or its weapon would be lost
        let ready = self.body.here().is_some();
        if !aside {
            self.lives(t);
            // one that was under way is of no use any more
            (self.late.seen, *self.late.fresh.lock().unwrap_or_else(PoisonError::into_inner)) = (None, None);
        } else if ready {
            self.late.nod = self.body.nod;
            if let Some(seen) = self.late.fresh.lock().unwrap_or_else(PoisonError::into_inner).take() {
                (self.late.seen, self.late.came) = (Some(seen), true);
            }
        }
        self.src.rot[rig::HEAD - HIPS] *= self.late.nod;
        self.grip += (f32::from(grip) - self.grip).clamp(-0.1, 0.1);
        self.driver.copy(&self.src, self.grip, &mut self.pose);
        // Onto the board and off it in a quarter of a second.
        let step = if dt > 0.0 { dt / 0.25 } else { 1.0 };
        self.on_board = (self.on_board + if rider.is_some() || bike.is_some() { step } else { -step }).clamp(0.0, 1.0);
        if let (Some(r), Some(s)) = (rider, self.skater.as_mut()) {
            let (_, turn, at) = model.to_scale_rotation_translation();
            self.riding.clone_from(s.bones(r));
            self.driver.seen_from(at, turn, &mut self.riding);
            self.curl = r.curl();
        }
        if let (Some((perch, bike)), Some(b)) = (bike, self.astride.as_mut()) {
            // the bike leans under a model that only turns
            let (_, turn, at) = (bike.inverse() * model).to_scale_rotation_translation();
            self.riding.clone_from(b.bones(perch));
            self.driver.seen_from(at, turn, &mut self.riding);
            self.curl = astride::GRIP;
        }
        let share = self.on_board * self.on_board * (3.0 - 2.0 * self.on_board);
        if share > 0.0 && self.riding.world.len() == self.pose.world.len() {
            self.driver.mix(&self.riding, share, &mut self.pose);
        }
        self.holds = thing.zip(self.hands.as_mut()).map(|((handles, place), hands)| hands.take(&self.driver, &mut self.pose, &handles, place));
        self.off_holds = off_thing.zip(self.hands.as_mut()).map(|((handle, turn), hands)| hands.take_in_hand(&self.driver, &mut self.pose, 0, handle, turn));
        let mut spec = pose_spec(&self.driver, &self.pose, 0.0);
        let busy = [
            self.holds.as_ref().is_some_and(|h| h.holds[0].is_some()) || self.off_holds.as_ref().is_some_and(|h| h.holds[0].is_some()),
            self.holds.as_ref().is_some_and(|h| h.holds[1].is_some()),
        ];
        if let Some(h) = &self.holds {
            h.close(&mut spec);
        }
        if let Some(h) = &self.off_holds {
            h.close(&mut spec);
        }
        for (side, finger, busy) in [(Side::Left, rig::L_FING1, busy[0]), (Side::Right, rig::R_FING1, busy[1])] {
            if busy {
                continue;
            }
            // The rig's first finger joint bends 1.35 rad in a fist.
            let fist = (pose.rot[finger].angle_between(Quat::IDENTITY) / 1.35).clamp(0.0, 1.3);
            curl_hand(&mut spec, side, fist + (self.curl - fist) * share);
        }
        let (skull, turn) = (self.pose.pos[self.skull], self.pose.world[self.skull]);
        let hips = model.transform_point3(self.joint(HIPS).unwrap_or_default());
        self.late.since += dt;
        if aside {
            if ready {
                let (now, fresh, dt) = (self.now(), self.late.fresh.clone(), std::mem::take(&mut self.late.since));
                let work = move |b: &mut Box<GamePerson>| {
                    now.lives(b, t);
                    if let Some(laid) = fleshed(b, &spec, skull, turn, busy, model, t) {
                        let all = worn(b, laid, dt, model, t);
                        *fresh.lock().unwrap_or_else(PoisonError::into_inner) = Some(Seen::of(b, all, hips));
                    }
                };
                if self.steady {
                    self.body.send_ahead(work);
                } else {
                    self.body.send(work);
                }
                self.late.sent = true;
            }
            self.late.by = self.late.seen.as_ref().map_or(Mat4::IDENTITY, |s| Mat4::from_translation(hips - s.hips));
            return self.late.seen.iter().flat_map(|s| &s.draws).map(|d| self.late.moved(d)).collect();
        }
        self.late.since = 0.0;
        // What they do at a thing or at the ball is another pose: that has the flesh.
        let laid = if self.busy {
            self.body.lay(&spec, skull, turn).map(|mut laid| {
                skinned(&mut self.body, &mut laid, model, t);
                laid
            })
        } else {
            fleshed(&mut self.body, &spec, skull, turn, busy, model, t)
        };
        let Some(laid) = laid else { return Vec::new() };
        self.laid.clone_from(&laid);
        if self.busy {
            return Vec::new();
        }
        let all = worn(&mut self.body, laid, dt, model, t);
        if self.aside {
            (self.late.seen, self.late.by) = (Some(Seen::of(&self.body, all.clone(), hips)), Mat4::IDENTITY);
        }
        all
    }

    /// The face goes on to `t`, and how it holds the head.
    fn lives(&mut self, t: f32) {
        self.now().lives(&mut self.body, t);
        self.late.nod = self.body.nod;
    }

    fn now(&mut self) -> Now {
        Now { feels: self.feels, from: self.from, caught: self.caught.take(), works: self.works.take() }
    }

    /// The veins under the skin that [`Self::draw`] gave, if it is a living one.
    pub fn veins(&self) -> Option<VeinTable> {
        match &self.late.seen {
            Some(s) => s.veins.clone(),
            None => Some(self.body.skin.as_ref()?.veins.clone()),
        }
    }

    /// Its wrinkles as the face folds them.
    pub fn wrinkles(&self) -> Option<Wrinkled> {
        match &self.late.seen {
            Some(s) => s.wrinkles.clone(),
            None => self.body.wrinkles.clone(),
        }
    }

    /// `now`, what goes with the pose just taken (a weapon in the hand), or what went with the one that [`Self::draw`]
    /// returned if that is an earlier one.
    pub fn with(&mut self, now: Vec<DynDraw>) -> Vec<DynDraw> {
        if !self.aside {
            return now;
        }
        let late = &mut self.late;
        if late.came {
            late.things[0] = std::mem::take(&mut late.things[1]);
        }
        if late.sent {
            late.things[1] = now;
        } else if late.at_once {
            late.things[0] = now;
        }
        late.things[0].iter().map(|d| late.moved(d)).collect()
    }

    /// How far down the left and the right arm each point of the skin is ([`down_arm`]). Told at
    /// rest, where the arms are clear of the body: a hand before the chest must not take the chest
    /// along.
    fn arm_points(&self) -> &[[f32; 2]] {
        self.arms.get_or_init(|| {
            let bone = |n: &str| self.driver.bones.iter().find(|b| b.name == n).map_or(Vec3::MAX, |b| b.head);
            let arms = ["L", "R"].map(|s| [bone(&format!("humerus.{s}")), bone(&format!("ulna.{s}")), bone(&format!("carpal_proximal.{s}"))]);
            let person = &self.body.person;
            person.surface(&person.rest_skin()).0.into_iter().map(|p| arms.map(|a| down_arm(p.into(), a, 0.09, 0.24))).collect()
        })
    }

    /// Cuts the drawn skin down to the arms (left, right) that are `wanted`, from `from` down.
    /// False if `mesh` is not the skin.
    pub fn cut_to_arms(&self, mesh: &mut crate::mesh::Mesh, wanted: [bool; 2], from: f32) -> bool {
        let (skin, tris) = (self.arm_points(), self.body.skin_triangles());
        if mesh.indices.len() != tris.len() || mesh.vertices.len() < skin.len() {
            return false;
        }
        // a folded triangle has points of its own, but stays in its place in the list
        let on = |i: u32| (0..2).any(|s| wanted[s] && skin[i as usize][s] >= from);
        mesh.indices = mesh.indices.chunks_exact(3).zip(tris.chunks_exact(3)).filter(|(_, t)| t.iter().all(|i| on(*i))).flat_map(|(t, _)| t).copied().collect();
        true
    }

    /// After [`Self::draw`]: the same person using something instead.
    pub fn uses(&mut self, hands: &mut Hands2, stands: &Stands, spot: &Spot, since: f32, model: Mat4, t: f32) -> Vec<DynDraw> {
        hands.draws(&mut self.body, stands, spot, since, t, &self.laid.moved(model), true)
    }

    /// The same, playing basketball.
    pub fn plays(&mut self, ball: &mut Baller, model: Mat4, t: f32) -> Vec<DynDraw> {
        ball.draws(&mut self.body, t, &self.laid.moved(model), true)
    }

    /// The same, in a game among friends.
    pub fn joins(&mut self, games: &mut Games, model: Mat4, t: f32) -> Option<Vec<DynDraw>> {
        games.guest_draws(&mut self.body, &self.laid.moved(model), t)
    }

    /// Where the thing in the hands is, in character space.
    pub fn thing(&self) -> Option<(Vec3, Quat)> {
        self.holds.as_ref().map(|h| (h.at, h.turn))
    }

    /// Where the separate left-hand weapon (dual blades) is, in character space.
    pub fn off_thing(&self) -> Option<(Vec3, Quat)> {
        self.off_holds.as_ref().map(|h| (h.at, h.turn))
    }

    /// Where the person has joint `j` of the rig, in character space.
    pub fn joint(&self, j: usize) -> Option<Vec3> {
        self.joints[j].and_then(|b| self.pose.pos.get(b)).copied()
    }

    /// How the person's joint `j` of the rig is turned against joint `from`,
    /// both from rest.
    pub fn turn(&self, from: usize, j: usize) -> Option<Quat> {
        let w = |j: usize| self.joints[j].and_then(|b| self.pose.world.get(b)).copied();
        Some((w(from)?.inverse() * w(j)?).normalize())
    }

    /// Between the eyes, in character space.
    pub fn eyes(&self) -> Option<Vec3> {
        Some(*self.pose.pos.get(self.skull)? + self.pose.world[self.skull] * self.eyes)
    }
}

#[cfg(test)]
mod tests;
