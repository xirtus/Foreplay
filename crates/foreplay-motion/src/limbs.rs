// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! One body that puts its hands, feet and eyes where it is told, within what
//! its joints allow. [`crate::duo`] and [`crate::using`] move people with it.

use crate::comfort::Body;
use crate::duo::{Build, Fingers};
use crate::skeleton::{Globals, Skeleton, wrap_pi};
use bevy_math::{Mat3, Quat, Vec3};

pub(crate) const ANKLE: f32 = 0.08;
/// Height of the hips, a little less than the legs are long.
pub(crate) const STAND: f32 = 0.955;

/// Where a hand should be.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Aim {
    pub(crate) wrist: Vec3,
    pub(crate) turn: Quat,
    /// The way the elbow points.
    pub(crate) pole: Vec3,
    /// How much the middle of the palm matters rather than the wrist, when
    /// the hand cannot turn all the way.
    pub(crate) palm: f32,
}

impl Aim {
    pub(crate) fn toward(self, to: Self, share: f32) -> Self {
        Self {
            wrist: self.wrist.lerp(to.wrist, share),
            turn: self.turn.slerp(to.turn, share),
            pole: self.pole.lerp(to.pole, share),
            palm: self.palm + (to.palm - self.palm) * share,
        }
    }
}

/// A round stick where a hand closes on it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shaft {
    pub(crate) at: Vec3,
    /// The way the thumb points along it.
    pub(crate) thumb: Vec3,
    pub(crate) radius: f32,
}

/// How far from square a shaft lies across a palm.
pub(crate) const SLANT: f32 = 0.7;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Trunk {
    /// Off the place the move starts at: to the left, up, ahead.
    pub(crate) shift: Vec3,
    /// Bow, lean to the left, turn to the left.
    pub(crate) bend: Vec3,
    /// Where the eyes go and how far the head follows.
    pub(crate) look: Vec3,
    /// The head leans to the left.
    pub(crate) tilt: f32,
}

/// A foot over its spot while standing: ahead, to the left, off the floor.

pub(crate) type Tread = [f32; 3];

#[derive(Clone, Copy, Debug)]
pub(crate) struct Joints {
    pub(crate) trunk: [usize; 4],
    pub(crate) neck: [usize; 3],
    /// Collar bone, upper arm, forearm, hand.
    pub(crate) arms: [[usize; 4]; 2],
    pub(crate) legs: [[usize; 3]; 2],
}

impl Joints {
    pub(crate) fn of(sk: &Skeleton) -> Self {
        let f = |n: &str| sk.find(&[n]).expect("our own skeleton");
        let side = |s: &str, n: &str| f(&format!("{s}{n}"));
        Self {
            trunk: ["Hips", "Spine1", "Spine2", "Chest"].map(f),
            neck: ["Neck1", "Neck2", "Head"].map(f),
            arms: ["Left", "Right"]
                .map(|s| ["Shoulder", "Arm", "ForeArm", "Hand"].map(|n| side(s, n))),
            legs: ["Left", "Right"].map(|s| ["Leg", "Shin", "Foot"].map(|n| side(s, n))),
        }
    }
}

/// What a hand says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sign {
    Rest,
    Hello,
    /// Palm up, in front.
    Offer,
    /// Both sides of a thing.
    Chop,
    /// Out and open.
    Open,
    /// A finger at somebody.
    Jab,
    /// Hands thrown up.
    Thrown,
    /// Out of my sight.
    Away,
    Shrug,
    /// Arms open for a hug: round the waist, over the shoulder.
    Wide,
    High,
}

pub(crate) const SIGNS: usize = 11;

impl Sign {
    pub(crate) const ALL: [Self; SIGNS] = [
        Self::Rest,
        Self::Hello,
        Self::Offer,
        Self::Chop,
        Self::Open,
        Self::Jab,
        Self::Thrown,
        Self::Away,
        Self::Shrug,
        Self::Wide,
        Self::High,
    ];

    /// Wrist from the shoulder, way of the fingers, way of the palm, way of
    /// the elbow: out to the hand's own side, up, ahead.
    pub(crate) fn shape(self) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
        match self {
            Self::Rest => (
                [0.075, -0.515, 0.045],
                [-0.05, -1.0, 0.16],
                [-1.0, 0.0, -0.25],
                [0.35, 0.0, -1.0],
            ),
            Self::Hello => (
                [0.15, 0.13, 0.20],
                [0.10, 1.0, 0.05],
                [0.0, -0.05, 1.0],
                [0.75, -1.0, -0.1],
            ),
            Self::Offer => (
                [-0.01, -0.26, 0.33],
                [0.05, 0.12, 1.0],
                [-0.35, 1.0, 0.0],
                [0.5, -1.0, -0.5],
            ),
            Self::Chop => (
                [-0.02, -0.20, 0.34],
                [-0.10, 0.20, 1.0],
                [-1.0, 0.15, 0.0],
                [0.6, -1.0, -0.4],
            ),
            Self::Open => (
                [0.13, -0.24, 0.29],
                [0.45, 0.15, 1.0],
                [-0.35, 1.0, 0.15],
                [0.6, -1.0, -0.5],
            ),
            Self::Jab => (
                [-0.06, -0.10, 0.40],
                [-0.08, 0.10, 1.0],
                [-0.45, -1.0, 0.0],
                [0.8, -1.0, -0.2],
            ),
            Self::Thrown => (
                [0.20, 0.02, 0.30],
                [0.35, 0.85, 0.55],
                [-0.35, 0.45, -0.6],
                [0.6, -1.0, -0.3],
            ),
            Self::Away => (
                [0.24, -0.08, 0.34],
                [0.75, 0.10, 0.75],
                [0.4, -1.0, 0.2],
                [0.7, -1.0, -0.3],
            ),
            Self::Shrug => (
                [0.17, -0.27, 0.25],
                [0.75, 0.05, 0.75],
                [-0.15, 1.0, 0.2],
                [0.35, -1.0, -0.8],
            ),
            Self::Wide => (
                [0.17, -0.27, 0.34],
                [0.15, 0.05, 1.0],
                [-1.0, 0.25, 0.1],
                [1.0, -0.6, -0.3],
            ),
            Self::High => (
                [0.13, 0.03, 0.42],
                [0.10, 0.30, 1.0],
                [-1.0, -0.35, 0.1],
                [1.0, -0.5, -0.2],
            ),
        }
    }

    pub(crate) fn fingers(self) -> Fingers {
        let (curl, point) = match self {
            Self::Rest => (0.28, 0.0),
            Self::Hello => (0.08, 0.0),
            Self::Jab => (0.85, 1.0),
            Self::Thrown | Self::Open | Self::Shrug => (0.15, 0.0),
            _ => (0.2, 0.0),
        };
        Fingers {
            curl,
            point,
            clasp: 0.0,
        }
    }

    /// How much it moves with the words.
    pub(crate) fn live(self) -> f32 {
        match self {
            Self::Rest => 0.0,
            Self::Shrug | Self::Away => 0.3,
            Self::Jab => 1.2,
            _ => 1.0,
        }
    }
}

/// 0 to 1 without a jolt at either end.
pub(crate) fn ease(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * x * (x * (x * 6.0 - 15.0) + 10.0)
}

/// 0 to 1, for shares that may be anything.
fn ease_in(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// The turn that takes two directions at right angles to two others.
pub(crate) fn basis(a: Vec3, b: Vec3, to_a: Vec3, to_b: Vec3) -> Quat {
    let m = Mat3::from_cols(a, b, a.cross(b));
    Quat::from_mat3(&(Mat3::from_cols(to_a, to_b, to_a.cross(to_b)) * m.transpose())).normalize()
}

/// How far a turn goes about one axis.
pub(crate) fn turn_about(q: Quat, axis: Vec3) -> f32 {
    wrap_pi(2.0 * q.xyz().dot(axis).atan2(q.w))
}

/// Somebody whose limbs can be placed.
#[derive(Clone)]
pub(crate) struct One {
    pub(crate) build: Build,
    pub(crate) rules: Body,
    pub(crate) joints: Joints,
    /// Arms are worked out in one go ([`Self::calm_arm`]).
    pub(crate) calm: bool,
}

impl One {
    pub(crate) fn new(build: Build) -> Self {
        Self {
            rules: Body::human(&build.sk),
            joints: Joints::of(&build.sk),
            build,
            calm: false,
        }
    }

    /// Trunk and legs.
    pub(crate) fn stand(
        &self,
        (at, yaw): (Vec3, Quat),
        m: &Trunk,
        feet: [Tread; 2],
        g: &mut Globals,
    ) {
        let (b, j) = (&self.build, &self.joints);
        let mut rot = vec![Quat::IDENTITY; b.sk.names.len()];
        // Mostly from the hips, the rest up the back.
        for (i, share) in j.trunk.into_iter().zip([0.34, 0.20, 0.22, 0.24]) {
            let v = m.bend * share;
            rot[i] = Quat::from_rotation_y(v.z)
                * Quat::from_rotation_z(-v.y)
                * Quat::from_rotation_x(v.x);
        }
        rot[j.trunk[0]] = yaw * rot[j.trunk[0]];
        // Hips go back as the chest goes forward.
        let back = Vec3::Z * (-0.16 * m.bend.x * b.size);
        // Never higher than the legs reach.
        let apart = 0.5 * (feet[0][0] - feet[1][0]).abs();
        let leg = 0.835 * b.size;
        let drop = leg - (leg * leg - apart * apart).sqrt();
        b.sk.fk(
            at + yaw * (m.shift + back) + Vec3::Y * (STAND * b.size - drop),
            &rot,
            g,
        );
        for (leg, tread) in j.legs.iter().zip(feet) {
            let s = if leg == &j.legs[0] { 1.0 } else { -1.0 };
            let turn =
                yaw * Quat::from_rotation_y(0.14 * s) * Quat::from_rotation_x(5.0 * tread[2]);
            let spot = Vec3::new(
                0.10 * s * b.size + tread[1],
                ANKLE * b.size + tread[2],
                tread[0],
            );
            self.limb(
                *leg,
                at + yaw * spot,
                turn * Vec3::Z,
                Vec3::NEG_Y,
                Vec3::Z,
                g,
            );
            self.set(leg[2], turn, g);
        }
    }

    pub(crate) fn set(&self, j: usize, turn: Quat, g: &mut Globals) {
        let q = turn * g.rot[j].inverse();
        self.rules.spin(g, j, q);
    }

    /// A joint that is asked too much gives as far as it goes without pain.
    pub(crate) fn eased(&self, j: usize, g: &mut Globals) {
        if let (Some(rule), Some(up)) = (self.rules.rules[j], self.build.sk.parents[j]) {
            let q = g.rot[up] * rule.ease(g.rot[up].inverse() * g.rot[j]);
            self.set(j, q, g);
        }
    }

    pub(crate) fn eyes(&self, g: &Globals) -> Vec3 {
        let head = self.joints.neck[2];
        g.pos[head] + g.rot[head] * Vec3::new(0.0, 0.08, 0.09) * self.build.size
    }

    /// The head to what they see at work, however far they bend for it.
    pub(crate) fn gaze(&self, yaw: Quat, sees: Vec3, g: &mut Globals) {
        // Never at what is under their nose: they would turn right round for it.
        let ahead = yaw * Vec3::Z;
        let sees = sees + ahead * (0.45 * self.build.size - (sees - self.eyes(g)).dot(ahead)).max(0.0);
        // A neck only goes so far back: who bends deep looks down with the back.
        let chest = g.rot[self.joints.trunk[3]] * Vec3::Y;
        let nod = (chest.y.clamp(-1.0, 1.0).acos() - 0.75).max(0.0);
        self.look(yaw, &Trunk { look: Vec3::new(1.0, 1.0 - nod, 1.0), ..Trunk::default() }, sees, g);
        for j in self.joints.neck {
            self.eased(j, g);
        }
    }

    pub(crate) fn look(&self, yaw: Quat, m: &Trunk, other: Vec3, g: &mut Globals) {
        let j = &self.joints;
        let to = (yaw.inverse() * (other - self.eyes(g))).normalize_or(Vec3::Z);
        // `look` 1 is straight at them, 0 straight ahead; more is a nod or a
        // shake of the head on top.
        let whole = m.look.z;
        let side = (to.x.atan2(to.z).clamp(-1.0, 1.0) * whole) + (m.look.x - whole);
        let down = (-to.y.asin()).clamp(-0.45, 0.55) * whole - (m.look.y - whole);
        let want = yaw
            * Quat::from_rotation_y(side)
            * Quat::from_rotation_z(-m.tilt)
            * Quat::from_rotation_x(down);
        for (i, share) in j.neck.into_iter().zip([0.35, 0.5, 1.0]) {
            let q = want * g.rot[i].inverse();
            self.rules.spin(g, i, Quat::IDENTITY.slerp(q, share));
        }
    }

    /// Wrist and hand that lay the palm on `point`, facing `faces`.
    pub(crate) fn palm_on(
        &self,
        hand: usize,
        point: Vec3,
        faces: Vec3,
        fingers: Vec3,
        pole: Vec3,
    ) -> Aim {
        let p = self.build.palms[hand];
        let square = |a: Vec3, b: Vec3| {
            b.reject_from_normalized(a)
                .normalize_or(a.any_orthonormal_vector())
        };
        let (f, rf) = (faces.normalize(), p.faces.normalize());
        let turn = basis(rf, square(rf, p.fingers), f, square(f, fingers));
        Aim {
            wrist: point - turn * p.at,
            turn,
            pole,
            palm: 1.0,
        }
    }

    /// A hand round a shaft, its forearm coming from `elbow` and bending towards `pole`. It may turn round
    /// the shaft by `roll` within `round`: it does so towards what is easier, a little at a time.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn grasp(&self, dt: f32, hand: usize, shaft: Shaft, (elbow, pole): (Vec3, Vec3), (roll, round): (&mut f32, (f32, f32)), g: &Globals, room: &mut Globals) -> Aim {
        let (p, thumb, l) = (shaft.at, shaft.thumb, if hand == 0 { 1.0 } else { -1.0 });
        let f = (p - elbow).reject_from_normalized(thumb).normalize_or(thumb.any_orthonormal_vector());
        // The palm that goes with such fingers and thumb.
        let n = if hand == 0 { f.cross(thumb) } else { thumb.cross(f) };
        let aim = |roll: f32| {
            let n = Quat::from_axis_angle(-thumb, roll) * n;
            let f = if hand == 0 { thumb.cross(n) } else { n.cross(thumb) };
            // The shaft lies across the palm at a slant, from the heel of
            // the hand to the first finger, or no wrist could follow it.
            let f = Quat::from_axis_angle(n, SLANT * l) * f;
            self.palm_on(hand, p - n * shaft.radius, n, f, pole)
        };
        let [_, _, fore, wrist] = self.joints.arms[hand];
        let fingers = self.build.palms[hand].fingers;
        let cost = [-0.12, 0.0, 0.12].map(|d| {
            let effort = self.effort(hand, aim(*roll + d), g, room);
            // A straight wrist is the strong one.
            let bend = (room.pos[wrist] - room.pos[fore]).angle_between(room.rot[wrist] * fingers);
            effort + 0.8 * bend * bend
        });
        let slope = (cost[2] - cost[0]) / 0.24;
        let curve = ((cost[2] + cost[0] - 2.0 * cost[1]) / 0.0144).max(4.0);
        *roll = (*roll + (-slope / curve).clamp(-0.12, 0.12) * (1.0 - (-14.0 * dt).exp())).clamp(round.0, round.1);
        aim(*roll)
    }

    /// What it costs person `k` to have a hand at `aim`: strain, and what is
    /// missing to it. `now` is room to work in.
    pub(crate) fn effort(&self, hand: usize, aim: Aim, g: &Globals, now: &mut Globals) -> f32 {
        now.clone_from(g);
        self.arm(hand, aim, now);
        let j = self.joints.arms[hand];
        let strain: f32 = j
            .iter()
            .map(|j| self.rules.pain(now, *j))
            .map(|p| p + p * p)
            .sum();
        strain
            + 2.0 * now.rot[j[3]].angle_between(aim.turn)
            + 20.0 * now.pos[j[3]].distance(aim.wrist)
    }

    /// How far the upper arm is out from the ribs, radians: people who sit at
    /// ease have 0.15 to 0.24, with a glass at the lips 0.5 and more (Tomita
    /// and others 2023, doi 10.7717/peerj.16571; angles of healthy adults).
    /// Less than nothing is squeezed across the chest.
    pub(crate) fn splay(&self, hand: usize, g: &Globals) -> f32 {
        let [_, arm, fore, _] = self.joints.arms[hand];
        let s = if hand == 0 { 1.0 } else { -1.0 };
        let way = g.rot[self.joints.trunk[3]].inverse() * (g.pos[fore] - g.pos[arm]);
        (way.x * s / way.length().max(1e-4)).clamp(-1.0, 1.0).asin()
    }

    /// How far up the shoulder is drawn, radians.
    pub(crate) fn shrug(&self, hand: usize, g: &Globals) -> f32 {
        let [collar, arm, ..] = self.joints.arms[hand];
        let chest = g.rot[self.joints.trunk[3]].inverse();
        let now = chest * (g.pos[arm] - g.pos[collar]);
        let rest = self.build.sk.offsets[arm];
        let up = |v: Vec3| (v.y / v.length().max(1e-4)).asin();
        up(now) - up(rest)
    }

    /// How far to swing the elbow out of `aim`'s way so that the arm is at
    /// ease.
    pub(crate) fn easiest(&self, hand: usize, aim: Aim, g: &Globals) -> f32 {
        let mut now = g.clone();
        let mut cost = |swing: f32| {
            self.effort(hand, self.swung(hand, aim, swing, g), g, &mut now) + 0.12 * swing.abs()
        };
        (-8..=8)
            .map(|i| i as f32 * 0.2)
            .map(|s| (cost(s), s))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or_default()
            .1
    }

    /// The elbow swung by `swing` about the line from shoulder to wrist.
    pub(crate) fn swung(&self, hand: usize, aim: Aim, swing: f32, g: &Globals) -> Aim {
        let line = (aim.wrist - g.pos[self.joints.arms[hand][1]]).normalize_or(Vec3::Z);
        Aim {
            pole: Quat::from_axis_angle(line, swing) * aim.pole,
            ..aim
        }
    }

    pub(crate) fn gesture(&self, hand: usize, sign: Sign, habit: f32, g: &Globals) -> Aim {
        let j = &self.joints;
        let s = if hand == 0 { 1.0 } else { -1.0 };
        let chest = g.rot[j.trunk[3]];
        let v = |a: [f32; 3]| chest * Vec3::new(a[0] * s, a[1], a[2]);
        let (at, fingers, palm, pole) = sign.shape();
        let b = &self.build;
        let r = b.palms[hand];
        let square = |a: Vec3, b: Vec3| {
            b.reject_from_normalized(a)
                .normalize_or(a.any_orthonormal_vector())
        };
        let (f, rf) = (v(fingers).normalize(), r.fingers.normalize());
        let turn = basis(rf, square(rf, r.faces), f, square(f, v(palm)));
        let aim = Aim {
            wrist: g.pos[j.arms[hand][1]] + v(at) * b.size,
            turn,
            pole: v(pole),
            palm: 0.0,
        };
        self.swung(hand, aim, habit, g)
    }

    /// The arm at the first aim, then so much of the way to each of the next.
    /// It goes there in its joints: what is easy at both ends is easy between.
    pub(crate) fn arm_along(&self, hand: usize, way: &[(Aim, f32)], g: &mut Globals) {
        let arm = self.joints.arms[hand];
        let turns = |g: &Globals| self.turns(hand, g);
        let from = g.clone();
        let mut now: Option<[Quat; 4]> = None;
        for (i, (aim, share)) in way.iter().enumerate() {
            // Nothing is worked out that does not show.
            if way[i + 1..].iter().any(|w| w.1 >= 1.0) || (i > 0 && *share <= 0.0) {
                continue;
            }
            g.clone_from(&from);
            self.arm(hand, *aim, g);
            let there = turns(g);
            now = Some(now.map_or(there, |was| {
                std::array::from_fn(|i| match &self.rules.rules[arm[i]] {
                    // Elbow and wrist by fold, lean and twist: those have ends.
                    Some(rule) if i > 1 => {
                        let (a, b) = (rule.read(was[i]), rule.read(there[i]));
                        rule.write(std::array::from_fn(|n| {
                            a[n] + (b[n] - a[n]) * share.min(1.0)
                        }))
                    }
                    _ => was[i].slerp(there[i], share.min(1.0)),
                })
            }));
        }
        if let Some(now) = now {
            self.turn_arm(hand, now, g);
        }
    }

    /// How each joint of an arm is turned on the one above it.
    pub(crate) fn turns(&self, hand: usize, g: &Globals) -> [Quat; 4] {
        self.joints.arms[hand].map(|j| self.build.sk.parents[j].map_or(g.rot[j], |up| g.rot[up].inverse() * g.rot[j]))
    }

    /// Turns an arm like that.
    pub(crate) fn turn_arm(&self, hand: usize, turns: [Quat; 4], g: &mut Globals) {
        for (j, turn) in self.joints.arms[hand].into_iter().zip(turns) {
            let up = self.build.sk.parents[j].map_or(Quat::IDENTITY, |up| g.rot[up]);
            self.set(j, up * turn, g);
        }
    }

    /// [`Self::arm`] without a search: the smallest change of the aim is the
    /// smallest change of the arm, for hands that rest on things for long.
    /// What hurts is for whoever picks the elbow's swing.
    fn calm_arm(&self, hand: usize, aim: Aim, g: &mut Globals) {
        let s = if hand == 0 { 1.0 } else { -1.0 };
        let [collar, arm, fore, wrist] = self.joints.arms[hand];
        let ease = |j: usize, q: Quat| self.rules.rules[j].map_or(q, |r| r.ease(q));
        let palm = self.build.palms[hand].at * aim.palm;
        let spot = aim.wrist + aim.turn * palm;
        let sk = &self.build.sk;
        let long = sk.offsets[fore].length() + sk.offsets[wrist].length();
        // The shoulder goes along once the arm gets long, and up with it.
        let to = aim.wrist - g.pos[arm];
        let way = to.normalize_or(Vec3::NEG_Y);
        let far = ease_in((to.length() / long - 0.80) / 0.30) * (1.0 + way.y.min(0.0));
        let bone = (g.pos[arm] - g.pos[collar]).normalize_or(Vec3::X * s);
        let q = Quat::IDENTITY.slerp(
            Quat::from_rotation_arc(bone, to.normalize_or(bone)),
            0.24 * far,
        );
        let up = sk.parents[collar].map_or(Quat::IDENTITY, |up| g.rot[up]);
        self.set(
            collar,
            up * ease(collar, up.inverse() * q * g.rot[collar]),
            g,
        );
        let mut to = aim.wrist;
        for _ in 0..4 {
            self.limb(
                [arm, fore, wrist],
                to,
                aim.pole,
                Vec3::X * s,
                Vec3::NEG_Z,
                g,
            );
            let twist = turn_about(g.rot[fore].inverse() * aim.turn, Vec3::X);
            let q = g.rot[arm]
                * ease(
                    fore,
                    g.rot[arm].inverse() * g.rot[fore] * Quat::from_rotation_x(twist),
                );
            self.set(fore, q, g);
            let q = g.rot[fore] * ease(wrist, g.rot[fore].inverse() * aim.turn);
            self.set(wrist, q, g);
            to = spot - g.rot[wrist] * palm;
        }
    }

    pub(crate) fn arm(&self, hand: usize, aim: Aim, g: &mut Globals) {
        if self.calm {
            return self.calm_arm(hand, aim, g);
        }
        let s = if hand == 0 { 1.0 } else { -1.0 };
        let [collar, arm, fore, wrist] = self.joints.arms[hand];
        let rules = &self.rules;
        let ease = |j: usize, q: Quat| rules.rules[j].map_or(q, |r| r.ease(q));
        let palm = self.build.palms[hand].at * aim.palm;
        let spot = aim.wrist + aim.turn * palm;
        let mut to = aim.wrist;
        for _ in 0..5 {
            self.limb(
                [arm, fore, wrist],
                to,
                aim.pole,
                Vec3::X * s,
                Vec3::NEG_Z,
                g,
            );
            // The collar bone helps, and what hurts gives way.
            rules.reach(g, &[collar, arm, fore], wrist, to, &[]);
            // The forearm turns with the hand, as far as it goes, and the
            // wrist does the rest, as far as it goes.
            let twist = turn_about(g.rot[fore].inverse() * aim.turn, Vec3::X);
            let q = g.rot[arm]
                * ease(
                    fore,
                    g.rot[arm].inverse() * g.rot[fore] * Quat::from_rotation_x(twist),
                );
            self.set(fore, q, g);
            let q = g.rot[fore] * ease(wrist, g.rot[fore].inverse() * aim.turn);
            self.set(wrist, q, g);
            // The palm stays where it should be.
            to = spot - g.rot[wrist] * palm;
            if to.distance(g.pos[wrist]) < 5e-4 {
                break;
            }
        }
        let keep = to - g.pos[wrist];
        if keep.length() > 5e-4 {
            rules.reach(g, &[collar, arm, fore], wrist, to, &[]);
            let q = g.rot[fore] * ease(wrist, g.rot[fore].inverse() * aim.turn);
            self.set(wrist, q, g);
        }
    }

    /// How a joint is turned against the one it hangs on.
    pub(crate) fn own(&self, j: usize, g: &Globals) -> Quat {
        self.build.sk.parents[j].map_or(g.rot[j], |p| (g.rot[p].inverse() * g.rot[j]).normalize())
    }

    /// Two bones to `target`, the middle joint towards `pole`. `bone` is the
    /// way they point at rest, `out` the side the middle joint is on. The
    /// last bit of reach is eased into, so nothing snaps straight.
    pub(crate) fn limb(
        &self,
        [a, b, c]: [usize; 3],
        target: Vec3,
        pole: Vec3,
        bone: Vec3,
        out: Vec3,
        g: &mut Globals,
    ) {
        let sk = &self.build.sk;
        let (la, lb) = (sk.offsets[b].length(), sk.offsets[c].length());
        let to = target - g.pos[a];
        let d = to.length().max(1e-3);
        let (soft, rest) = ((la + lb) * 0.975, (la + lb) * 0.024);
        let long = if d > soft {
            soft + rest * (1.0 - (-(d - soft) / rest).exp())
        } else {
            d.max((la - lb).abs() + 0.05)
        };
        let dir = to / d;
        let side = pole
            .reject_from_normalized(dir)
            .normalize_or(dir.any_orthonormal_vector());
        let cos = ((la * la + long * long - lb * lb) / (2.0 * la * long)).clamp(-1.0, 1.0);
        let mid = dir * (la * cos) + side * (la * (1.0 - cos * cos).sqrt());
        let (up, low) = (mid.normalize(), (dir * long - mid).normalize());
        let away = |d: Vec3| {
            side.reject_from_normalized(d)
                .normalize_or(d.any_orthonormal_vector())
        };
        self.set(a, basis(bone, out, up, away(up)), g);
        self.set(b, basis(bone, out, low, away(low)), g);
    }
}
