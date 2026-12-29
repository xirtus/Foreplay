//! Learned motion on the hero's rig (`foreplay-motion`, plugin
//! `learned-motion`): standing, walking, running and sprinting picked frame
//! by frame from our own motion, with planted feet, instead of a looping
//! gait. Swimming is in `swimming`; the other modes (jump,
//! climb, boards) keep their own poses.

use super::rig::{self, Globals, Pose, Skeleton, HIPS, NJ, PARENT, ROOT};
use bevy_math::{Quat, Vec3};
use foreplay_motion::body::{BodyBone, BodyDriver, BodyNames, BodyPose};
use foreplay_motion::database::Database;
use foreplay_motion::comfort::Body;
use foreplay_motion::instinct::Instinct;
#[cfg(test)]
use foreplay_motion::own;
use foreplay_motion::own::Style;
use foreplay_motion::reflex::{Reflex, Startle, Wits, within_reach};
use foreplay_motion::runtime::{Matcher, Output};
use foreplay_motion::skeleton::Globals as MotionGlobals;
use foreplay_gameplay::{AnimState, AvatarMode};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, OnceLock};

/// The last part of a leg's reach that is eased into.
const EASE: f32 = 0.015;
/// Faster than this (for a 1.75 m body) is a run, m/s.
const RUN_FROM: f32 = 1.95;

/// The 30-joint rig, named with side suffixes for [`BodyDriver`]. The A-pose
/// arms are turned onto the motion's T-pose by the driver.
const NAMES: BodyNames<'static> = BodyNames {
    spine: &[
        ("Hips", "Hips", "Hips", 0.0),
        ("Spine", "Hips", "Spine1", 0.7),
        ("Spine1", "Spine1", "Spine2", 0.7),
        ("Spine2", "Chest", "Chest", 0.0),
        ("Neck", "Neck1", "Neck2", 0.5),
        ("Head", "Head", "Head", 0.0),
    ],
    limbs: &[
        ("Shoulder", "Shoulder", ""),
        ("Arm", "Arm", "ForeArm"),
        ("ForeArm", "ForeArm", "Hand"),
        ("Hand", "Hand", "HandEnd"),
        ("UpLeg", "Leg", "Shin"),
        ("Leg", "Shin", "Foot"),
        ("Foot", "Foot", ""),
        ("ToeBase", "ToeBase", ""),
    ],
    leg: ["UpLeg", "Leg", "Foot", "ToeBase", "Heel"],
    arm: ["Arm", "ForeArm", "", "Hand"],
    knuckle: "",
    sides: [".L", ".R"],
};

/// `LeftUpLeg` -> `UpLeg.L`.
fn sided(name: &str) -> String {
    match (name.strip_prefix("Left"), name.strip_prefix("Right")) {
        (Some(n), _) => format!("{n}.L"),
        (_, Some(n)) => format!("{n}.R"),
        _ => name.to_string(),
    }
}

/// The rig as driver bones: joints `0..NJ` in rig order, then two heels.
fn bones(sk: &Skeleton) -> Vec<BodyBone> {
    let mut out: Vec<BodyBone> = (0..NJ)
        .map(|j| {
            // Bones point at their first child; the hand at its fingers.
            let child = match j {
                rig::L_HAND => Some(rig::L_FING1),
                rig::R_HAND => Some(rig::R_FING1),
                _ => (0..NJ).find(|c| PARENT[*c] == j),
            };
            BodyBone { name: sided(rig::JOINT_NAMES[j]), parent: (j != ROOT).then(|| PARENT[j]), head: sk.bind[j], tail: child.map_or(sk.bind[j] + Vec3::Y * 0.05, |c| sk.bind[c]) }
        })
        .collect();
    for (foot, name) in [(rig::L_FOOT, "Heel.L"), (rig::R_FOOT, "Heel.R")] {
        let p = sk.bind[foot];
        out.push(BodyBone { name: name.into(), parent: Some(foot), head: p, tail: Vec3::new(p.x, 0.0, p.z - 0.055 * sk.scale()) });
    }
    out
}

/// Puts poses of the motion skeleton `from` on the rig.
pub fn driver(from: &foreplay_motion::skeleton::Skeleton, sk: &Skeleton) -> Option<BodyDriver> {
    BodyDriver::new(from, &NAMES, bones(sk))
}

/// One character's learned motion.
pub struct Learned {
    db: Arc<Database>,
    runs: Vec<bool>,
    matcher: Matcher,
    /// Feet on real ground, and what happens when it isn't seen.
    reflex: Reflex,
    lying: foreplay_motion::fall::Lying,
    /// How careful they are now.
    pub wits: Wits,
    /// What they feel, as it shows in how they carry themselves.
    pub mood: [f32; 7],
    startle: Option<Startle>,
    driver: BodyDriver,
    out: Output,
    scaled: MotionGlobals,
    /// The last three motion frames; the shown pose lies on a smooth curve
    /// along them.
    frames: [BodyPose; 3],
    /// The ground each of them is over (world height, m).
    levels: [f32; 3],
    stands: [[bool; 2]; 3],
    clock: f32,
    scale: f32,
    /// Weight of the character's own standing idle (upper body).
    idle: f32,
    /// Off its feet (or in another mode) last frame: start afresh.
    away: bool,
    /// Coming down on this foot (0 = left) from a jump.
    pub lead: Option<usize>,
}

impl std::fmt::Debug for Learned {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Learned").field("clip", &self.out.clip).finish()
    }
}

impl Learned {
    /// Build the motion on a worker thread (~0.1 s).
    pub fn spawn(style: Style) -> Receiver<Arc<Database>> {
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("learned-motion".into())
            .spawn(move || {
                tx.send(crate::play::people::shared_motion(&style).database()).ok();
            })
            .ok();
        rx
    }

    /// `None` when the motion's skeleton misses a leg joint.
    pub fn new(db: Arc<Database>, sk: &Skeleton) -> Option<Self> {
        let scale = driver(&db.skeleton, sk)?.leg_ratio;
        let driver = driver(&db.skeleton.scaled(scale), sk)?;
        Some(Self {
            runs: db.names.iter().map(|n| n.starts_with("run")).collect(),
            matcher: Matcher::new(db.clone(), "stand", Vec3::ZERO, 0.0),
            db,
            reflex: Reflex::new(u64::from(scale.to_bits())),
            lying: Default::default(),
            wits: Wits::default(),
            mood: [0.0; 7],
            startle: None,
            driver,
            out: Output::default(),
            scaled: MotionGlobals::default(),
            frames: Default::default(),
            levels: [0.0; 3],
            stands: Default::default(),
            clock: 0.0,
            scale,
            idle: 0.0,
            away: true,
            lead: None,
        })
    }

    /// Does the learned motion cover this state? On foot in any direction.
    fn covers(a: &AnimState) -> bool {
        a.grounded && matches!(a.mode, AvatarMode::Walk | AvatarMode::Sprint)
    }

    /// The pose for this frame in character space, or `None` when another
    /// pose has to do it. `base` gives the joints the motion has nothing to
    /// say about (fingers, jaw), `ground` the world height of what can be
    /// stood on at a world point; without one the floor is flat at the feet.
    pub fn pose(&mut self, sk: &Skeleton, a: &AnimState, dt: f32, base: &Pose, ground: Option<&dyn Fn(Vec3) -> f32>) -> Option<Pose> {
        self.startle = None;
        if !Self::covers(a) {
            self.away = true;
            return None;
        }
        let frame = 1.0 / self.db.fps;
        let feet = a.pos.y;
        let real = |p: Vec3| ground.map_or(feet, |g| within_reach(a.pos, p, g(p.with_y(feet + 0.5 + 0.6 * (p - a.pos).with_y(0.0).length()))));
        let pos = a.pos;
        let vel = Vec3::new(a.velocity.x, 0.0, a.velocity.z);
        if self.away {
            // Pick up at speed: landing on the run goes on running.
            self.away = false;
            let start = match vel.length() / self.scale {
                v if v > 5.5 => "run_sprint",
                v if v > RUN_FROM => "run",
                v if v > 0.5 => "walk",
                _ => "stand",
            };
            self.matcher = Matcher::new(self.db.clone(), start, pos.with_y(0.0) / self.scale, a.yaw);
            self.reflex.reset();
            if let Some(k) = self.lead.take() {
                self.matcher.start_on(k);
            }
            self.clock = 0.0;
            for ahead in [-0.5, 0.5, 1.5] {
                self.advance(pos + vel * frame * ahead, a.yaw, vel, &real);
            }
        }
        self.clock = (self.clock + dt).min(0.25);
        while self.clock >= frame {
            self.clock -= frame;
            // Ahead of now: what is shown lies about the middle one of three.
            self.advance(pos + vel * (1.5 * frame - self.clock), a.yaw, vel, &real);
        }
        let mut pose = self.to_rig(sk, a, self.clock / frame, base);
        // Standing: the character's own idle takes the upper body (glances,
        // fidgets), over the feet where they stopped.
        let want = if vel.length() < 0.1 && self.out.clip.starts_with("stand") { 1.0 } else { 0.0 };
        self.idle += (want - self.idle) * (1.0 - (-dt / 0.3).exp());
        if self.idle > 0.01 {
            for j in (rig::SPINE..rig::L_THIGH).filter(|j| *j != rig::JAW) {
                pose.rot[j] = rig::slerp_short(pose.rot[j], base.rot[j], self.idle);
            }
        }
        Some(pose)
    }

    fn advance(&mut self, pos: Vec3, yaw: f32, vel: Vec3, ground: &dyn Fn(Vec3) -> f32) {
        let k = self.scale;
        let run = vel.length() / k > RUN_FROM;
        self.matcher.allowed.clear();
        self.matcher.allowed.extend(self.runs.iter().map(|r| run || !r));
        self.reflex.wits = self.wits;
        // A player who minds the way gets away with a stumble: lying there is
        // for the careless and the worn out.
        self.reflex.may_fall = self.wits.attention < 0.8 || self.wits.tired > 0.7;
        self.reflex.mood = self.mood;
        self.reflex.follow(&mut self.matcher, pos / k, yaw, vel / k, &|p| ground(p * k) / k, &mut self.out);
        self.startle = self.reflex.startle().map(|s| Startle { at: s.at * k, ..s }).or(self.startle);
        self.scaled.rot.clone_from(&self.out.globals.rot);
        self.scaled.pos.clear();
        self.scaled.pos.extend(self.out.globals.pos.iter().map(|p| *p * k));
        self.frames.rotate_left(1);
        self.stands = [self.stands[1], self.stands[2], self.out.contact];
        let (level, under) = self.reflex.floors();
        self.levels = [self.levels[1], self.levels[2], level * k];
        self.driver.drive_on(&self.scaled, self.out.contact, level * k, under.map(|u| u * k), 1.0 / self.db.fps, &mut self.frames[2]);
        self.lying.drive(&self.driver, &self.scaled, self.reflex.lies().is_some(), self.reflex.hands(), level * k, 1.0 / self.db.fps, &mut self.frames[2]);
    }

    fn to_rig(&self, sk: &Skeleton, a: &AnimState, t: f32, base: &Pose) -> Pose {
        let f = &self.frames;
        // Straight lines from frame to frame would change every joint's speed
        // at once at each of them, which shows as a stutter on a faster
        // screen. This curve (a quadratic B-spline) goes on evenly, and what
        // stands in all three frames stands still on it.
        let share = [0.5 * (1.0 - t) * (1.0 - t), 0.5 + t - t * t, 0.5 * t * t];
        let place = |j: usize| f[0].pos[j] * share[0] + f[1].pos[j] * share[1] + f[2].pos[j] * share[2];
        let back = Quat::from_rotation_y(-a.yaw);
        let world = |j: usize| {
            let mid = f[1].world[j];
            let near = |q: Quat| if q.dot(mid) < 0.0 { -q } else { q };
            (near(f[0].world[j]) * share[0] + mid * share[1] + near(f[2].world[j]) * share[2]).normalize()
        };
        let mut pose = *base;
        // The hips hang on the (unturned) root; the rest on their parents.
        pose.rot[ROOT] = Quat::IDENTITY;
        pose.rot[HIPS] = (back * world(HIPS)).normalize();
        for j in HIPS + 1..=rig::R_TOE {
            if j != rig::JAW {
                pose.rot[j] = (world(PARENT[j]).inverse() * world(j)).normalize();
            }
        }
        let hips = place(HIPS);
        // The frames are over their own ground.
        let here = a.pos - Vec3::Y * self.levels.iter().zip(share).map(|(l, s)| l * s).sum::<f32>();
        pose.hips = back * (hips - here) - sk.bind[HIPS];
        // Half way between two bends of the knee the foot is a few millimetres
        // off the curve between them: a planted one would flutter. Put the ball
        // of the foot on that curve.
        for l in [super::anim::LEFT, super::anim::RIGHT] {
            let ball = back * (place(l.toe) - here);
            let g = Globals::solve(sk, &pose);
            let target = ball - (g.pos[l.toe] - g.pos[l.foot]);
            // Ease into a straight leg; reaching for it snaps the knee.
            let to = target - g.pos[l.thigh];
            let (len, d) = (sk.offset(l.shin).length() + sk.offset(l.foot).length(), to.length().max(1e-3));
            let (soft, rest) = (len * (1.0 - EASE), len * EASE);
            let eased = if d > soft { soft + rest * (1.0 - (-(d - soft) / rest).exp()) } else { d };
            let target = g.pos[l.thigh] + to * (eased / d);
            let mid = (g.pos[l.thigh] + g.pos[l.foot]) * 0.5;
            let pole = (g.pos[l.shin] - mid).normalize_or(Vec3::Z) + Vec3::Z * 0.2;
            rig::two_bone_ik(sk, &mut pose, l.thigh, l.shin, l.foot, target, pole);
            let now = Globals::solve(sk, &pose);
            pose.rot[l.foot] = (now.rot[l.shin].inverse() * g.rot[l.foot]).normalize();
        }
        pose
    }

    /// The clip playing now (telemetry).
    pub fn clip(&self) -> &str {
        &self.out.clip
    }

    /// What happened to their feet in the last [`Self::pose`].
    pub fn startle(&self) -> Option<Startle> {
        self.startle
    }

    /// Fell over their own feet: where they are and which way they face,
    /// until they stand again.
    pub fn lies(&self) -> Option<(Vec3, f32)> {
        self.reflex.lies().filter(|_| !self.away).map(|(at, yaw)| (at * self.scale, yaw))
    }

    /// Catching their balance now?
    pub fn catching(&self) -> bool {
        self.reflex.catching()
    }

    /// What a stumble puts on the face.
    pub fn feels(&self) -> foreplay_motion::feeling::Feels {
        self.reflex.feels()
    }

    /// Feet standing (left, right) through the frame being shown.
    pub fn stands(&self) -> [bool; 2] {
        [0, 1].map(|k| self.stands.iter().all(|s| s[k]))
    }
}

/// Lift or lower the feet of a flat-floor pose onto the real ground
/// (`ground` = height under a character-space point), soles along the slope,
/// hips down to the lower foot.
pub fn onto_ground(sk: &Skeleton, pose: &mut Pose, ground: impl Fn(Vec3) -> f32) {
    let g = Globals::solve(sk, pose);
    let legs = [super::anim::LEFT, super::anim::RIGHT];
    let feet = legs.map(|l| {
        // Heel and ball on the ground under them: how high, how steep.
        let (ankle, ball) = (g.pos[l.foot], g.pos[l.toe]);
        let ahead = Vec3::new(ball.x - ankle.x, 0.0, ball.z - ankle.z);
        let (h0, h1) = (ground(ankle).clamp(-0.45, 0.45), ground(ball).clamp(-0.45, 0.45));
        let len = ahead.length().max(0.02);
        let pitch = ((h1 - h0) / len).atan().clamp(-0.6, 0.6);
        let tilt = Quat::from_axis_angle(Vec3::Y.cross(ahead / len).normalize_or(Vec3::X), -pitch);
        (h0, tilt)
    });
    if feet.iter().all(|(h, q)| h.abs() < 0.004 && q.w > 0.99999) {
        return;
    }
    pose.hips.y += feet[0].0.min(feet[1].0);
    for (l, (h, tilt)) in legs.iter().zip(feet) {
        let target = g.pos[l.foot] + Vec3::Y * h;
        // Keep the knee on the side the motion bends it.
        let mid = (g.pos[l.thigh] + g.pos[l.foot]) * 0.5;
        let pole = (g.pos[l.shin] - mid).normalize_or(Vec3::Z) + Vec3::Z * 0.2;
        rig::two_bone_ik(sk, pose, l.thigh, l.shin, l.foot, target, pole);
        let now = Globals::solve(sk, pose);
        pose.rot[l.foot] = (now.rot[l.shin].inverse() * tilt * g.rot[l.foot]).normalize();
    }
}

/// The network that Rehearsal trained, if this computer has one: the file
/// named by `FOREPLAY_INSTINCT`, else `<repo>/assets-local/instinct.bin`. It may
/// come from packs that nobody else may have, so it is never in the repository
/// and everything works without it.
pub fn instinct() -> Option<Arc<Instinct>> {
    static LOADED: OnceLock<Option<Arc<Instinct>>> = OnceLock::new();
    LOADED
        .get_or_init(|| {
            let path = std::env::var_os("FOREPLAY_INSTINCT").map(std::path::PathBuf::from).unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets-local/instinct.bin")
            });
            let bytes = std::fs::read(&path).ok()?;
            let net = Instinct::from_bytes(&bytes);
            if net.is_none() {
                eprintln!("{} is no trained network; going on without", path.display());
            }
            net.map(Arc::new)
        })
        .clone()
}

/// The trained network with the body it advises.
pub struct Adviser {
    net: Arc<Instinct>,
    body: Body,
}

/// How much it has to say. Halfway our own moves lose most of their strain
/// and keep their character.
const ADVICE: f32 = 0.5;

impl Adviser {
    pub fn new(sk: &foreplay_motion::skeleton::Skeleton) -> Option<Self> {
        Some(Self { net: instinct()?, body: Body::human(sk) })
    }

    pub fn advise(&self, sk: &foreplay_motion::skeleton::Skeleton, g: &mut MotionGlobals) {
        self.net.advise(sk, &self.body, ADVICE, g);
    }
}

#[cfg(test)]
mod tests;
