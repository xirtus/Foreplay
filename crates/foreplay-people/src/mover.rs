// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! People who step off, turn, run and stop with their feet on the ground.
//!
//! [`MotionLibrary`] holds the motion (our own by default, see
//! [`foreplay_motion::own`]); one is shared by any number of people.
//! A [`Mover`] is one person's body in motion: tell it every frame where the
//! game has the person, get a pose for [`Person::pose`].

use crate::motion::curl_fingers;
use crate::{Person, PoseSpec};
use bevy_math::{Quat, Vec3};
use foreplay_anatomy::pose::Side;
use crate::grip::{Grasp, Handle, Hands, Place};
use foreplay_motion::body::{BodyBone, BodyDriver, BodyPose, GENNY};
use foreplay_motion::crutches::{Arms, Crutch, Crutches};
use foreplay_motion::joints::Ankle;
use foreplay_motion::supple::Supple;
use foreplay_motion::database::Database;
use foreplay_motion::own::{self, Style};
use foreplay_motion::give::Give;
use foreplay_motion::reflex::{Reflex, Startle, Wits, within_reach};
use foreplay_motion::runtime::{Matcher, Output};
use foreplay_motion::skeleton::{Globals, Skeleton};
use std::sync::Arc;

/// Faster than this (at 1.75 m) people run, m/s.
const RUN_FROM: f32 = 1.95;

/// How much of [`Give`] our own walk needs, to come out where measured people do: the chest nods by
/// 1.0 to 1.7 degrees with each step and the head by 1 to 2.
const GIVES: f32 = 1.1;

/// Less than this ahead a picture counts as due now, s.
const SOON: f32 = 1e-4;

/// Motion shared by many people of one style.
#[derive(Clone)]
pub struct MotionLibrary {
    db: Arc<Database>,
    /// Per clip: is it a running clip.
    runs: Arc<Vec<bool>>,
    /// The motion was made and not recorded: waist, back and neck do not give in it by themselves.
    made: bool,
}

impl MotionLibrary {
    /// Foreplay's own motion in a style. Takes a fraction of a second; build
    /// it on a worker thread.
    pub fn own(style: &Style) -> Self {
        Self { made: true, ..Self::from_database(own::database(style)) }
    }

    /// Your own clips. Running clips must be named `run*`, the standing one
    /// `stand`, and the floor must be at y = 0.
    pub fn from_database(db: Database) -> Self {
        let runs = db.names.iter().map(|n| n.starts_with("run")).collect();
        Self {
            db: Arc::new(db),
            runs: Arc::new(runs),
            made: false,
        }
    }

    /// The clips themselves, for others who move on them.
    pub fn database(&self) -> Arc<Database> {
        self.db.clone()
    }
}

/// One picture of the motion.
#[derive(Clone, Default)]
struct Moment {
    pose: BodyPose,
    /// The same on the library's skeleton.
    source: Globals,
    raised: f32,
    /// What they walk on, in the world.
    crutches: Option<[Crutch; 2]>,
    /// Which feet stand.
    stands: [bool; 2],
}

/// One person's motion.
pub struct Mover {
    library: MotionLibrary,
    matcher: Matcher,
    driver: BodyDriver,
    out: Output,
    scaled: Globals,
    /// Waist, back and neck give a little to what the hips do.
    give: Option<(Give, Skeleton)>,
    /// The body now: the motion has fewer pictures a second than a game, so it lies between the last
    /// one and the next one.
    pose: BodyPose,
    /// The last picture of the motion and the next one, and the floor each is over.
    ends: [Moment; 2],
    /// How far the fingers are bent, see [`curl_fingers`].
    curl: f32,
    /// Time since the next picture, 0 or less (s).
    clock: f32,
    /// Person size / library size.
    scale: f32,
    reflex: Reflex,
    /// On real ground: the height the pose is over.
    level: Option<f32>,
    /// That height now, between two pictures.
    raised: f32,
    lying: foreplay_motion::fall::Lying,
    /// How the head is held on top of the walk.
    nod: Quat,
    /// Hands on crutches, how thick those are, how far the hands have come to them, and how they
    /// lie on them.
    hands: Option<(Hands, f32)>,
    comes: f32,
    grasp: Option<Grasp>,
}

/// A person's bones at rest, for a [`BodyDriver`].
pub fn body_bones(person: &Person) -> Vec<BodyBone> {
    let asset = &person.anatomy;
    let v = |p: [f32; 4]| Vec3::new(p[0], p[1], p[2]);
    let count = asset.bones().len();
    asset
        .bones()
        .iter()
        .enumerate()
        .map(|(i, b)| BodyBone {
            name: asset.bone_name(i).unwrap_or_default().to_string(),
            parent: Some(b.parent as usize).filter(|p| *p < count),
            head: v(b.head),
            tail: v(b.tail),
        })
        .collect()
}

/// How far this person's hips and knees go: as those of people of that sex do, some more and some
/// less, always the same for the same person. Nobody says yet how old somebody is.
#[must_use]
pub fn supple(recipe: &crate::person::PersonRecipe) -> Supple {
    // The sum of twelve even numbers is close to a bell of width 1.
    let mut x = recipe.seed ^ 0x9E37_79B9_7F4A_7C15;
    let more = (0..12).map(|_| {
        x = x.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
        (x >> 40) as f32 / (1u32 << 24) as f32
    });
    Supple { woman: 1.0 - recipe.sex, more: more.sum::<f32>() - 6.0, ..Supple::default() }
}

/// A driven body's pose for [`Person::pose`], raised by `ground`.
pub fn pose_spec(driver: &BodyDriver, pose: &BodyPose, ground: f32) -> PoseSpec {
    let r = pose.root;
    let mut spec = PoseSpec {
        root_translation: [r.x, r.y + ground, r.z],
        joints: vec![],
    };
    for (i, axis, degrees) in pose.turns() {
        spec.rotate(&driver.bones[i].name, axis.to_array(), degrees);
    }
    spec
}

impl Mover {
    /// `pos` is the ground point, `yaw` the heading (0 = +Z).
    /// `None` when the library's skeleton misses a leg joint.
    pub fn new(library: &MotionLibrary, person: &Person, pos: [f32; 3], yaw: f32) -> Option<Self> {
        let bones = body_bones(person);
        let scale = BodyDriver::new(&library.db.skeleton, &GENNY, bones.clone())?.leg_ratio;
        // The motion is scaled to the person, so the driver sees equal legs.
        let sk = library.db.skeleton.scaled(scale);
        let mut driver = BodyDriver::new(&sk, &GENNY, bones)?;
        driver.set_supple(&sk, supple(&person.recipe));
        let flat = Vec3::new(pos[0], 0.0, pos[2]);
        let give = Give::new(&sk).filter(|_| library.made).map(|g| (g, sk));
        let mut mover = Self {
            give,
            matcher: Matcher::new(library.db.clone(), "stand", flat / scale, yaw),
            library: library.clone(),
            driver,
            out: Output::default(),
            scaled: Globals::default(),
            ends: Default::default(),
            raised: 0.0,
            pose: BodyPose::default(),
            curl: 0.35,
            clock: 0.0,
            scale,
            reflex: Reflex::new(person.recipe.seed),
            level: None,
            lying: Default::default(),
            nod: Quat::IDENTITY,
            hands: None,
            comes: 0.0,
            grasp: None,
        };
        mover.gives(1.0);
        mover.advance(flat, yaw, Vec3::ZERO);
        mover.settle();
        Some(mover)
    }

    /// The game moved the person: ground point, heading and velocity now,
    /// `dt` seconds after the last call.
    pub fn follow(&mut self, pos: [f32; 3], yaw: f32, velocity: [f32; 3], dt: f32) {
        let frame = 1.0 / self.library.db.fps;
        // After a long gap only the latest moment matters.
        self.clock = (self.clock + dt).min(0.25);
        let (pos, vel) = (
            Vec3::new(pos[0], 0.0, pos[2]),
            Vec3::new(velocity[0], 0.0, velocity[2]),
        );
        while self.clock > SOON {
            self.clock -= frame;
            // Where the person is at that frame.
            self.advance(pos - vel * self.clock, yaw, vel);
        }
        self.settle();
    }

    /// [`Self::follow`] on real ground, whose height below a point `ground`
    /// gives, looking down from half a metre over `pos` and more further off:
    /// feet go over curbs, up steps and along slopes, and stumble when `wits`
    /// are elsewhere. Pose with [`Self::pose`] at ground height 0: the
    /// pose is in the world already. Returns what happened, if anything did.
    ///
    /// In a stumble the body is up to half a metre from `pos` for a second.
    pub fn follow_on(&mut self, pos: [f32; 3], yaw: f32, velocity: [f32; 3], dt: f32, wits: Wits, ground: &dyn Fn([f32; 3]) -> f32) -> Option<Startle> {
        let frame = 1.0 / self.library.db.fps;
        self.clock = (self.clock + dt).min(0.25);
        let (pos, vel) = (Vec3::from(pos), Vec3::new(velocity[0], 0.0, velocity[2]));
        let k = self.scale;
        self.reflex.wits = wits;
        let mut happened = None;
        if self.level.is_none() {
            self.reflex.reset();
            self.level = Some(pos.y);
        }
        while self.clock > SOON {
            self.clock -= frame;
            self.gait(vel);
            let under = |p: Vec3| within_reach(pos, p * k, ground([p.x * k, pos.y + 0.5 + 0.6 * (p * k - pos).with_y(0.0).length(), p.z * k])) / k;
            self.reflex.follow(&mut self.matcher, (pos - vel * self.clock) / k, yaw, vel / k, &under, &mut self.out);
            happened = self.reflex.startle().map(|s| Startle { at: s.at * k, ..s }).or(happened);
            let (level, feet) = self.reflex.floors();
            self.drive(level * k, feet.map(|f| f * k));
            self.level = Some(level * k);
            self.ends[1].raised = level * k;
        }
        self.settle();
        happened
    }

    /// What they feel (`foreplay_eris` feelings, in their order), as it shows
    /// in how they carry themselves on [`Self::follow_on`]. Their pace is up to
    /// the caller: [`foreplay_motion::mood::Bearing::pace`].
    pub fn carries_mood(&mut self, feels: foreplay_motion::feeling::Feels) {
        self.reflex.mood = feels;
    }

    /// What hurts them: on [`Self::follow_on`] they limp and hold it, each place in its own way.
    /// Their pace is up to the caller: [`Aches::pace`](foreplay_motion::reflex::Aches::pace).
    pub fn aches(&mut self, aches: foreplay_motion::reflex::Aches) {
        self.reflex.aches = aches;
    }

    /// Gives them two forearm crutches, to spare the leg on this side, or takes them away. For
    /// somebody who stands, and from then on they walk by [`Self::follow_on`]: both crutches ahead,
    /// the good foot through between them, the other never on the ground. `radius` is half the
    /// thickness of the grip, metres. Gives the length from the middle of the grip to the end of the
    /// tip that a crutch must have to fit them, metres: draw it where [`Self::crutches`] says. The
    /// hands hold it, fingers and all. They choose [`PACE`](foreplay_motion::crutches::PACE).
    ///
    /// `None` for a body without fingers, or when they are taken away.
    pub fn on_crutches(&mut self, person: &Person, spares: Option<Side>, radius: f32) -> Option<f32> {
        if spares.is_none() {
            self.hands = None;
        } else if let Some((_, was)) = &mut self.hands {
            *was = radius;
        } else {
            self.hands = Some((Hands::new(person)?, radius));
            self.comes = 0.0;
        }
        let leg = spares.map(|s| usize::from(matches!(s, Side::Right)));
        let arms = leg.and_then(|_| self.arms(person));
        self.reflex.on_crutches(&self.library.db.skeleton, leg, arms);
        if leg.is_none() {
            self.grasp = None;
            self.ends.iter_mut().for_each(|e| e.crutches = None);
        }
        self.reflex.crutch().map(|long| long * self.scale)
    }

    /// The arms of this person, in the lengths of the motion, as they stand now.
    fn arms(&self, person: &Person) -> Option<Arms> {
        let mats = person.bone_matrices(&self.pose(0.0)).ok()?;
        let a = &person.anatomy;
        let at = |name: &str| {
            let b = foreplay_anatomy::pose::bone_index(a, name)?;
            let p = a.bones()[b].head;
            Some(Vec3::from(foreplay_anatomy::pose::affine_point(&mats[b], [p[0], p[1], p[2]])))
        };
        let [shoulder, elbow, wrist] = [at("humerus.L")?, at("ulna.L")?, at("carpal_proximal.L")?];
        let sk = &self.library.db.skeleton;
        let theirs = self.scaled.pos[sk.find(&["LeftArm"])?];
        let palm = {
            let own = Crutches::arms(sk);
            own.lower - sk.offsets[sk.find(&["LeftHand"])?].length()
        };
        let k = self.scale;
        let ahead = self.scaled.rot[0] * Vec3::Z;
        let away = Quat::from_rotation_y(-ahead.x.atan2(ahead.z));
        Some(Arms {
            upper: shoulder.distance(elbow) / k,
            lower: elbow.distance(wrist) / k + palm,
            shoulder: away * (shoulder - theirs) / k,
        })
    }

    /// Their crutches now, left and right, in the world: where the palm holds each, how it is
    /// turned (+Y up the shaft from tip to grip, +Z along the handle to the front; the part above
    /// the grip leans back from +Y by [`BEND`](foreplay_motion::crutches::BEND)), where its tip is
    /// and whether that stands on the ground.
    #[must_use]
    pub fn crutches(&self) -> Option<[Crutch; 2]> {
        let [was, next] = &self.ends;
        let (Some(a), Some(b)) = (was.crutches.or(next.crutches), next.crutches) else { return None };
        let share = self.share();
        Some([0, 1].map(|k| Crutch {
            grip: a[k].grip.lerp(b[k].grip, share),
            turn: a[k].turn.slerp(b[k].turn, share),
            tip: a[k].tip.lerp(b[k].tip, share),
            stands: b[k].stands && (a[k].stands || share > 0.999),
        }))
    }

    /// How far it is from the last picture to the next.
    fn share(&self) -> f32 {
        (1.0 + self.clock * self.library.db.fps).clamp(0.0, 1.0)
    }

    /// Was the last step [`Self::follow_on`]? Then poses are in the world,
    /// height included.
    #[must_use]
    pub fn on_ground(&self) -> bool {
        self.level.is_some()
    }

    /// What a stumble does to the face, for `feeling::Heart`.
    #[must_use]
    pub fn feels(&self) -> foreplay_motion::feeling::Feels {
        self.reflex.feels()
    }

    /// May a trip on [`Self::follow_on`] end on the ground? Only for games
    /// that wait for whoever [`Self::lies`] there.
    pub fn may_fall(&mut self, may: bool) {
        self.reflex.may_fall = may;
    }

    /// Where somebody who fell is, and their heading, until they stand again:
    /// keep them there, without speed.
    #[must_use]
    pub fn lies(&self) -> Option<([f32; 3], f32)> {
        self.reflex.lies().map(|(at, yaw)| ((at * self.scale).to_array(), yaw))
    }

    /// Is this person catching their balance?
    #[must_use]
    pub fn catching(&self) -> bool {
        self.reflex.catching()
    }

    fn advance(&mut self, pos: Vec3, yaw: f32, vel: Vec3) {
        let k = self.scale;
        self.gait(vel);
        self.matcher.follow(pos / k, yaw, vel / k, &mut self.out);
        self.level = None;
        self.drive(0.0, [0.0; 2]);
        self.ends[1].raised = 0.0;
    }

    /// The body as it is now, between the last picture and the next one.
    fn settle(&mut self) {
        let share = self.share();
        let [was, next] = &self.ends;
        // Somebody who was put elsewhere doesn't fly there.
        if share > 0.999 || was.source.pos.is_empty() || was.source.pos[0].distance(next.source.pos[0]) > 0.7 {
            self.pose.clone_from(&next.pose);
            self.scaled.clone_from(&next.source);
            self.raised = next.raised;
            return;
        }
        self.raised = was.raised + (next.raised - was.raised) * share;
        self.pose.clone_from(&was.pose);
        self.driver.mix(&next.pose, share, &mut self.pose);
        self.scaled.clone_from(&was.source);
        for (a, b) in self.scaled.pos.iter_mut().zip(&next.source.pos) {
            *a = a.lerp(*b, share);
        }
        for (a, b) in self.scaled.rot.iter_mut().zip(&next.source.rot) {
            *a = a.slerp(*b, share);
        }
    }

    /// How much waist, back and neck give: 1 as people who walk do, 0 quite stiff.
    pub fn gives(&mut self, much: f32) {
        if let Some((give, _)) = &mut self.give {
            give.much = GIVES * much;
        }
    }

    /// Which gaits go with this speed.
    fn gait(&mut self, vel: Vec3) {
        let k = self.scale;
        let run = vel.length() / k > RUN_FROM;
        // Hands close over about a third of a second when a run starts.
        let want = if run { 0.8 } else { 0.35 };
        self.curl += (want - self.curl) * (3.0 / self.library.db.fps).min(1.0);
        self.matcher.allowed.clear();
        self.matcher
            .allowed
            .extend(self.library.runs.iter().map(|r| run || !r));
    }

    fn drive(&mut self, floor: f32, under: [f32; 2]) {
        let k = self.scale;
        self.ends.swap(0, 1);
        let [was, next] = &mut self.ends;
        next.pose.clone_from(&was.pose);
        next.stands = self.out.contact;
        next.crutches = None;
        next.source.rot.clone_from(&self.out.globals.rot);
        next.source.pos.clear();
        next.source.pos.extend(self.out.globals.pos.iter().map(|p| *p * k));
        if let Some((give, sk)) = &mut self.give {
            if self.reflex.catching() || self.reflex.lies().is_some() {
                // Who saves themselves from a fall is all muscle, and that is worked out for itself.
                give.reset();
            } else {
                give.step(sk, 1.0 / self.library.db.fps, [0.0; 2], &mut next.source);
            }
        }
        self.driver.drive_on(
            &next.source,
            self.out.contact,
            floor,
            under,
            1.0 / self.library.db.fps,
            &mut next.pose,
        );
        self.lying.drive(&self.driver, &next.source, self.reflex.lies().is_some(), self.reflex.hands(), floor, 1.0 / self.library.db.fps, &mut next.pose);
        let (Some((hands, radius)), Some(crutches)) = (&mut self.hands, self.reflex.holds()) else { return };
        let crutches = crutches.map(|c| Crutch { grip: c.grip * k, tip: c.tip * k, ..c });
        next.crutches = Some(crutches);
        // The palm presses down on the handle from the side it is on.
        let handles = [0, 1].map(|k| {
            let c = &crutches[k];
            let inward = c.turn * Vec3::X * if k == 0 { -1.0 } else { 1.0 };
            Some(Handle::stick(c.grip - Vec3::Y * floor, c.turn * Vec3::Z, *radius).facing(inward - 0.8 * (c.turn * Vec3::Y)))
        });
        self.comes = (self.comes + 1.0 / self.library.db.fps / 0.6).min(1.0);
        let mut held = next.pose.clone();
        self.grasp = Some(hands.take(&self.driver, &mut held, &handles, Place::At(Vec3::ZERO, Quat::IDENTITY)));
        let share = self.comes * self.comes * (3.0 - 2.0 * self.comes);
        self.driver.mix(&held, share, &mut next.pose);
    }

    /// What [`Self::follow_on`] stands on; 0 after [`Self::follow`].
    fn raised(&self) -> f32 {
        self.raised
    }

    /// The pose in the world: skin from it is already at the person's place
    /// and heading, on a floor at `ground` height.
    pub fn pose(&self, ground: f32) -> PoseSpec {
        let mut spec = if self.nod == Quat::IDENTITY {
            pose_spec(&self.driver, &self.pose, ground + self.raised())
        } else {
            pose_spec(&self.driver, &self.nodding(), ground + self.raised())
        };
        // A hand that catches a fall opens.
        match &self.grasp {
            Some(grasp) if self.comes > 0.9 => grasp.close(&mut spec),
            _ => curl_fingers(&mut spec, self.curl * (1.0 - 0.85 * self.reflex.hands())),
        }
        spec
    }

    /// The body as it walks, on a skeleton with the same joints, over a floor
    /// at `ground`: for what the arms do on top.
    pub fn carries(&self, sk: &Skeleton, ground: f32, out: &mut Globals) {
        let g = &self.scaled;
        let turns: Vec<Quat> = (0..sk.names.len())
            .map(|j| sk.parents[j].map_or(g.rot[j], |up| g.rot[up].inverse() * g.rot[j]))
            .collect();
        sk.fk(g.pos[0] + Vec3::Y * (ground + self.raised()), &turns, out);
    }

    /// Where the skull's joint is over a floor at 0 (in the world after
    /// [`Self::follow_on`]), and its turn from rest:
    /// for eyes, hair and hats that ride on the head.
    pub fn skull(&self) -> (Vec3, Quat) {
        let pose = self.nodding();
        let bone = self.driver.bones.iter().position(|b| b.name == "skull");
        bone.map_or((Vec3::ZERO, Quat::IDENTITY), |i| {
            (pose.pos[i] + Vec3::Y * self.raised(), pose.world[i])
        })
    }

    /// Turns the head by `nod` against the neck until told otherwise, on top of
    /// what the walk does: `GamePerson::nod` of the showcase, for one.
    pub fn hold_head(&mut self, nod: Quat) {
        self.nod = nod;
    }

    /// The pose with the head held so, the neck taking its part.
    fn nodding(&self) -> BodyPose {
        let mut pose = self.pose.clone();
        let bones = &self.driver.bones;
        if self.nod == Quat::IDENTITY {
            return pose;
        }
        let mut chain = vec![];
        let mut at = bones.iter().position(|b| b.name == "skull");
        while let Some(i) = at {
            chain.push(i);
            at = bones[i].parent.filter(|_| bones[i].name != "cervical_3");
        }
        for &i in chain.iter().rev() {
            // Half each, as when the head of the rig turns; from further down
            // it would drag the shoulders along.
            let share = if matches!(&*bones[i].name, "skull" | "cervical_3") { 0.5 } else { 0.0 };
            pose.local[i] *= Quat::IDENTITY.slerp(self.nod, share);
            if let Some(up) = bones[i].parent {
                pose.pos[i] = pose.pos[up] + pose.world[up] * (bones[i].head - bones[up].head);
                pose.world[i] = pose.world[up] * pose.local[i];
            }
        }
        pose
    }

    /// How far the ankles are bent: left, right.
    pub fn ankles(&self) -> [Ankle; 2] {
        self.driver.ankles(&self.pose)
    }

    /// The feet over a floor at 0: left, right.
    pub fn feet(&self) -> [Foot; 2] {
        let legs = self.driver.legs();
        let up = Vec3::Y * self.raised();
        [0, 1].map(|k| Foot {
            ankle: (self.pose.pos[legs[k].ankle] + up).to_array(),
            ball: (self.pose.pos[legs[k].toe] + up).to_array(),
            // Half way between two pictures only what stands in both.
            stands: self.ends[1].stands[k] && (self.ends[0].stands[k] || self.clock > -SOON),
        })
    }
}

/// Where a foot is, and whether it stands (flat or on its ball).
#[derive(Clone, Copy, Debug)]
pub struct Foot {
    pub ankle: [f32; 3],
    pub ball: [f32; 3],
    pub stands: bool,
}
