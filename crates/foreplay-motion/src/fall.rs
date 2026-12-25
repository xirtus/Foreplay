// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Falling over one's own feet, and getting up again.
//!
//! A foot is caught, the body goes on, and this time the legs don't catch up:
//! down it goes onto knees and hands. The elbows give, whoever it is stays
//! there a moment, then pushes back over the feet, brings one foot under and
//! stands up. No clips: hands, knees and toes stay where they meet the real
//! ground and the body is solved between them.
//!
//! What is measured:
//! * Who falls: healthy older people tripped on purpose fell 9 times in 61,
//!   walking at 1.44 ± 0.10 m/s against 1.13 ± 0.19 for those who didn't, and
//!   more often when the caught foot went straight down (8 of 43) than when it
//!   was lifted over (1 of 15) (Pavol, Owings, Foley and Grabiner 2002, J Am
//!   Geriatr Soc 50).
//! * How the arms take it: they answer after 0.12 s, meet the ground with the
//!   elbow at 131 ± 12 degrees and give to 68 ± 16 (released falls of young
//!   adults, PMC7054927).
//! * Getting up: hips, back, head, hands, feet and their timing are those of a
//!   person getting up from the ground, CMU motion capture 140_01 (free for
//!   any use; mocap.cs.cmu.edu, funded by NSF EIA-0196217). Their left knee
//!   lay far out; ours is under the hip.
//!
//! What is guessed: how fast somebody young and fresh must go to fall, how
//! hard the legs still hold on the way down, how long people stay down.

use crate::body::{BodyDriver, BodyPose};
use crate::ik::limb;
use crate::skeleton::{Globals, Leg, Rig, Skeleton, yaw_of};
use bevy_math::{Quat, Vec2, Vec3};

const G: f32 = 9.81;
/// Knee and wrist joint over the ground they rest on (`m`, 0.84 m legs).
const KNEE: f32 = 0.055;
const WRIST: f32 = 0.055;
/// The arms answer after this long (`s`).
const ARMS: f32 = 0.12;
/// The other leg still holds the body up this long. GUESS.
const HELD: f32 = 0.12;
/// Elbow as the hands land and at its most bent (`rad`).
const ELBOW: [f32; 2] = [2.27, 1.19];
/// Hands and knees slide to a stop this fast (`m/s²`): cloth and skin on
/// stone, about half a weight. GUESS within what is published for shoes.
const SLIDE: f32 = 5.0;

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// How likely a trip at `speed` ends on the ground: `over` when the caught
/// foot can still be lifted over, `weak` 0 fresh to 1 worn out, `strength`
/// of the catch 0..1. Speeds are those of a 1.75 m body.
///
/// Worn out is as the older people of the study: their two speeds give the
/// slope and the middle. GUESS: somebody fresh has to go 1.9 m/s faster for
/// the same, so walkers hardly fall and runners do.
#[must_use]
pub fn chance(speed: f32, strength: f32, weak: f32, over: bool) -> f32 {
    let odds = if over { -2.6 } else { -1.5 };
    let speed = speed * (0.4 + 0.6 * strength.clamp(0.0, 1.0));
    let x = odds + 9.6 * (speed - 1.285 - 1.9 * (1.0 - weak.clamp(0.0, 1.0)));
    1.0 / (1.0 + (-x).exp())
}

/// One moment of getting up. Places are (ahead, to the left, up) in leg
/// lengths, from between the toes; angles in degrees, forward positive.
#[derive(Clone, Copy)]
struct Key {
    hips: [f32; 3],
    /// Pelvis with the low back, chest, head.
    lean: [f32; 3],
    hands: [[f32; 3]; 2],
    ankles: [[f32; 3]; 2],
    /// Toes down.
    feet: [f32; 2],
    /// How much of the weight a knee on the ground carries.
    knee: f32,
}

const EVERY: f32 = 0.2;
#[rustfmt::skip]
const UP: [Key; 12] = [
    Key { hips: [0.79, 0.00, 0.60], lean: [83.0, 89.0, 48.0], hands: [[1.42, 0.28, 0.07], [1.36, -0.30, 0.07]], ankles: [[ 0.00, 0.13, 0.22], [ 0.00, -0.12, 0.22]], feet: [90.0, 90.0], knee: 1.0 },
    Key { hips: [0.68, 0.00, 0.64], lean: [83.0, 89.0, 48.0], hands: [[1.42, 0.28, 0.07], [1.18, -0.24, 0.17]], ankles: [[ 0.00, 0.14, 0.24], [ 0.00, -0.12, 0.22]], feet: [84.0, 90.0], knee: 1.0 },
    Key { hips: [0.50, 0.01, 0.67], lean: [79.0, 87.0, 45.0], hands: [[1.39, 0.28, 0.10], [0.90, -0.16, 0.07]], ankles: [[ 0.12, 0.17, 0.25], [ 0.00, -0.12, 0.22]], feet: [55.0, 90.0], knee: 1.0 },
    Key { hips: [0.38, 0.02, 0.69], lean: [70.0, 80.0, 42.0], hands: [[1.27, 0.30, 0.26], [0.82, -0.14, 0.07]], ankles: [[ 0.19, 0.19, 0.18], [ 0.00, -0.12, 0.22]], feet: [30.0, 90.0], knee: 1.0 },
    Key { hips: [0.25, 0.03, 0.72], lean: [68.0, 78.0, 39.0], hands: [[1.09, 0.34, 0.39], [0.80, -0.14, 0.08]], ankles: [[ 0.19, 0.20, 0.12], [ 0.00, -0.12, 0.22]], feet: [ 8.0, 85.0], knee: 0.6 },
    Key { hips: [0.09, 0.05, 0.76], lean: [69.0, 78.0, 42.0], hands: [[0.86, 0.40, 0.50], [0.74, -0.14, 0.12]], ankles: [[ 0.19, 0.20, 0.11], [-0.03, -0.12, 0.20]], feet: [ 0.0, 65.0], knee: 0.1 },
    Key { hips: [0.00, 0.06, 0.86], lean: [66.0, 77.0, 48.0], hands: [[0.58, 0.44, 0.61], [0.59, -0.18, 0.32]], ankles: [[ 0.19, 0.20, 0.11], [-0.12, -0.12, 0.16]], feet: [ 0.0, 42.0], knee: 0.0 },
    Key { hips: [-0.04, 0.06, 1.02], lean: [58.0, 69.0, 47.0], hands: [[0.34, 0.44, 0.75], [0.34, -0.26, 0.52]], ankles: [[ 0.19, 0.20, 0.11], [-0.16, -0.12, 0.13]], feet: [ 0.0, 19.0], knee: 0.0 },
    Key { hips: [-0.05, 0.05, 1.10], lean: [42.0, 55.0, 42.0], hands: [[0.12, 0.40, 0.90], [0.12, -0.34, 0.72]], ankles: [[ 0.19, 0.20, 0.11], [-0.16, -0.12, 0.11]], feet: [ 0.0,  4.0], knee: 0.0 },
    Key { hips: [-0.03, 0.04, 1.14], lean: [25.0, 38.0, 32.0], hands: [[0.02, 0.38, 1.00], [0.03, -0.36, 0.86]], ankles: [[ 0.19, 0.20, 0.11], [-0.16, -0.12, 0.11]], feet: [ 0.0,  0.0], knee: 0.0 },
    Key { hips: [ 0.00, 0.04, 1.155], lean: [11.0, 20.0, 18.0], hands: [[0.03, 0.38, 1.03], [0.02, -0.36, 0.96]], ankles: [[ 0.19, 0.20, 0.11], [-0.16, -0.12, 0.11]], feet: [ 0.0,  0.0], knee: 0.0 },
    Key { hips: [ 0.01, 0.04, 1.16], lean: [ 4.0,  8.0,  6.0], hands: [[0.05, 0.37, 1.03], [0.02, -0.36, 1.01]], ankles: [[ 0.19, 0.20, 0.11], [-0.16, -0.12, 0.11]], feet: [ 0.0,  0.0], knee: 0.0 },
];

impl Key {
    /// Everything at once, for blending.
    fn all(&self) -> [f32; 21] {
        let mut a = [0.0; 21];
        let parts = self.hips.iter().chain(&self.lean).chain(self.hands.as_flattened()).chain(self.ankles.as_flattened()).chain(&self.feet).chain(std::iter::once(&self.knee));
        for (a, b) in a.iter_mut().zip(parts) {
            *a = *b;
        }
        a
    }

    fn of(a: [f32; 21]) -> Self {
        let three = |i: usize| [a[i], a[i + 1], a[i + 2]];
        Self { hips: three(0), lean: three(3), hands: [three(6), three(9)], ankles: [three(12), three(15)], feet: [a[18], a[19]], knee: a[20] }
    }

    /// Left and right changed over.
    fn mirrored(self) -> Self {
        let flip = |p: [f32; 3]| [p[0], -p[1], p[2]];
        Self { hips: flip(self.hips), hands: [flip(self.hands[1]), flip(self.hands[0])], ankles: [flip(self.ankles[1]), flip(self.ankles[0])], feet: [self.feet[1], self.feet[0]], ..self }
    }

    /// `t` seconds into getting up, smoothly through the moments.
    fn at(t: f32) -> Self {
        let last = UP.len() - 1;
        let x = (t / EVERY).clamp(0.0, last as f32);
        let i = (x as usize).min(last - 1);
        let u = x - i as f32;
        let [a, b, c, d] = [i.saturating_sub(1), i, i + 1, (i + 2).min(last)].map(|k| UP[k].all());
        let mut out = [0.0; 21];
        for (k, o) in out.iter_mut().enumerate() {
            // At rest at both ends; no swinging past a moment that repeats.
            let slope = |l: f32, m: f32, r: f32| if (m - l) * (r - m) <= 0.0 { 0.0 } else { 0.5 * (r - l) };
            let (p, q) = (slope(a[k], b[k], c[k]), slope(b[k], c[k], d[k]));
            let (u2, u3) = (u * u, u * u * u);
            *o = b[k] * (2.0 * u3 - 3.0 * u2 + 1.0) + p * (u3 - 2.0 * u2 + u) + c[k] * (3.0 * u2 - 2.0 * u3) + q * (u3 - u2);
        }
        Self::of(out)
    }

    fn seconds() -> f32 {
        EVERY * (UP.len() - 1) as f32
    }
}

/// How a fall began.
#[derive(Clone, Copy, Debug)]
pub struct Stumbled {
    /// The caught foot (0 = left): it stays behind, the other comes under first.
    pub foot: usize,
    pub strength: f32,
    pub weak: f32,
    /// Stays down this much longer than a fresh body in a hurry (`s`).
    pub dazed: f32,
}

/// Puts a fallen body where the ground has it, after
/// [`BodyDriver::drive_on`] made the walking pose: down there hands and knees
/// belong exactly where they are. Over to that and back in a seventh of a
/// second.
#[derive(Clone, Copy, Debug, Default)]
pub struct Lying {
    share: f32,
}

impl Lying {
    /// `g` is what `drive_on` got, over a floor at `level`; `hands` from
    /// [`crate::reflex::Reflex::hands`].
    pub fn drive(&mut self, driver: &BodyDriver, g: &Globals, down: bool, hands: f32, level: f32, dt: f32, pose: &mut BodyPose) {
        self.share += (if down { 1.0 } else { 0.0 } - self.share).clamp(-7.0 * dt, 7.0 * dt);
        if self.share > 0.0 {
            let mut lies = pose.clone();
            driver.copy(g, hands, &mut lies);
            lies.root.y -= level;
            driver.mix(&lies, smooth(self.share), pose);
        }
    }
}

/// Somebody going down and getting up again.
#[derive(Clone, Debug)]
pub struct Fall {
    skeleton: Skeleton,
    legs: [Leg; 2],
    arms: [[usize; 3]; 2],
    /// `m`
    leg: f32,
    how: Stumbled,
    clock: f32,
    /// When knees and hands land, and when getting up begins.
    lands: f32,
    rises: f32,
    /// Way they fall, hips at the start, and speed that way.
    yaw: f32,
    from: Vec3,
    speed: f32,
    start: Globals,
    local: Vec<Quat>,
    /// Lean of pelvis, chest and head at the start.
    lean: [f32; 3],
    /// Ground below the hips, eased.
    floor: f32,
    /// Ground under left hand, right hand, left toes, right toes, knees.
    under: [f32; 5],
}

impl Fall {
    /// From the pose the body is in when the foot is caught. `None` for a
    /// skeleton without legs or arms.
    #[must_use]
    pub fn new(skeleton: &Skeleton, from: &Globals, velocity: Vec3, how: Stumbled, ground: &dyn Fn(Vec3) -> f32) -> Option<Self> {
        let legs = Rig::detect(skeleton)?.legs;
        let joint = |n: String| skeleton.find(&[&n]);
        let arm = |s: &str| Some([joint(format!("{s}Arm"))?, joint(format!("{s}ForeArm"))?, joint(format!("{s}Hand"))?]);
        let arms = [arm("Left")?, arm("Right")?];
        let leg = skeleton.offsets[legs[0].knee].length() + skeleton.offsets[legs[0].ankle].length();
        let flat = velocity.with_y(0.0);
        let yaw = if flat.length() > 0.3 { flat.x.atan2(flat.z) } else { yaw_of(from.rot[0]) };
        let ahead = Quat::from_rotation_y(yaw) * Vec3::Z;
        let lean = |a: usize, b: Option<usize>| b.map_or(0.0, |b| { let d = from.pos[b] - from.pos[a]; d.dot(ahead).atan2(d.y) });
        let chest = skeleton.find(&["Chest"]);
        let neck = skeleton.find(&["Neck1"]);
        let lean = [lean(0, chest), chest.map_or(0.0, |c| lean(c, neck)), neck.map_or(0.0, |n| lean(n, skeleton.find(&["HeadEnd"])))];
        let local = (0..skeleton.len()).map(|j| skeleton.parents[j].map_or(from.rot[j], |p| from.rot[p].inverse() * from.rot[j]).normalize()).collect();
        let mut fall = Self {
            skeleton: skeleton.clone(), legs, arms, leg, how, clock: 0.0, lands: 0.5, rises: 1.0, yaw, from: from.pos[0],
            // What the legs take off the speed as the foot is held.
            speed: flat.length() * (1.0 - 0.28 * how.strength.clamp(0.0, 1.0)),
            start: from.clone(), local, lean, floor: 0.0, under: [0.0; 5],
        };
        // Down to the knees. For a moment the other leg holds, then it gives.
        // GUESS: it still carries four tenths of the weight.
        let below = |p: Vec3| ground(p.with_y(from.pos[0].y));
        for _ in 0..2 {
            fall.floor = below(fall.frame(fall.lands) + ahead * 0.6 * leg);
            let drop = (from.pos[0].y - fall.floor - Key::at(0.0).hips[2] * leg).max(0.05);
            fall.lands = HELD + (2.0 * drop / (0.6 * G)).sqrt();
        }
        fall.rises = fall.lands + (0.45 + 0.35 * how.weak).max(fall.speed / SLIDE + 0.25) + how.dazed;
        fall.feel(ground);
        Some(fall)
    }

    /// Seconds since the foot was caught.
    #[must_use]
    pub fn seconds(&self) -> f32 {
        self.clock
    }

    /// Hands and knees on the ground, or about to be?
    #[must_use]
    pub fn down(&self) -> bool {
        self.clock >= self.lands
    }

    /// Did it land in the last `dt`?
    #[must_use]
    pub fn landed(&self, dt: f32) -> bool {
        self.clock >= self.lands && self.clock - dt < self.lands
    }

    /// Stands again.
    #[must_use]
    pub fn over(&self) -> bool {
        self.clock >= self.rises + Key::seconds() * self.slow()
    }

    /// How much the hands belong just where they are: on the ground, 1.
    #[must_use]
    pub fn hands(&self) -> f32 {
        let up = self.key(self.getting_up());
        let high = up.hands[0][2].min(up.hands[1][2]);
        smooth((self.clock - ARMS) / (self.lands - ARMS)) * (1.0 - smooth((high - 0.1) / 0.5))
    }

    /// Ground below the hips.
    #[must_use]
    pub fn floor(&self) -> f32 {
        self.floor
    }

    /// The way they lie (`rad`).
    #[must_use]
    pub fn facing(&self) -> f32 {
        self.yaw
    }

    /// The foot that comes under first, and carries at the end.
    #[must_use]
    pub fn lead(&self) -> usize {
        1 - self.how.foot
    }

    /// Whether each foot stands flat.
    #[must_use]
    pub fn planted(&self) -> [bool; 2] {
        let k = self.key(self.getting_up());
        [0, 1].map(|f| self.clock > self.rises && k.feet[f] < 6.0 && k.ankles[f][2] < 0.125)
    }

    /// Sole height under each foot.
    #[must_use]
    pub fn soles(&self) -> [f32; 2] {
        [self.under[2], self.under[3]]
    }

    fn slow(&self) -> f32 {
        1.0 + 0.5 * self.how.weak
    }

    fn getting_up(&self) -> f32 {
        (self.clock - self.rises).max(0.0) / self.slow()
    }

    fn key(&self, t: f32) -> Key {
        // The recorded one brings the left foot under.
        if self.how.foot == 1 { Key::at(t) } else { Key::at(t).mirrored() }
    }

    /// Between the toes, `t` seconds after the catch: on with the body until
    /// it lands, then sliding to a stop.
    fn frame(&self, t: f32) -> Vec3 {
        let slide = (t - self.lands).clamp(0.0, self.speed / SLIDE);
        let gone = self.speed * t.min(self.lands) + self.speed * slide - 0.5 * SLIDE * slide * slide;
        self.from + Quat::from_rotation_y(self.yaw) * Vec3::Z * (gone - Key::at(0.0).hips[0] * self.leg)
    }

    fn place(&self, p: [f32; 3]) -> Vec3 {
        let q = Quat::from_rotation_y(self.yaw);
        // Before it lands, seen from where that will be.
        self.frame(self.clock.max(self.lands)).with_y(0.0) + q * Vec3::new(p[1], 0.0, p[0]) * self.leg + Vec3::Y * p[2] * self.leg
    }

    fn feel(&mut self, ground: &dyn Fn(Vec3) -> f32) {
        let k = self.key(self.getting_up());
        let high = self.floor + 0.6 * self.leg;
        let toes = |f: usize| [k.ankles[f][0] + 0.16 * (1.0 - k.feet[f] / 90.0), k.ankles[f][1], 0.0];
        let knees = [k.hips[0] - 0.30, 0.0, 0.0];
        let at = [k.hands[0], k.hands[1], toes(0), toes(1), knees].map(|p| ground(self.place(p).with_y(high)));
        let ease = if self.clock == 0.0 { 1.0 } else { 0.25 };
        for (u, h) in self.under.iter_mut().zip(at) {
            *u += (h - *u) * ease;
        }
        let share = k.knee;
        let hips = self.under[4] * share + 0.5 * (self.under[2] + self.under[3]) * (1.0 - share);
        self.floor += (hips - self.floor) * ease;
    }

    pub fn step(&mut self, dt: f32, ground: &dyn Fn(Vec3) -> f32) {
        self.clock += dt;
        self.feel(ground);
    }

    /// The whole body in world space.
    #[must_use]
    pub fn pose(&self) -> Globals {
        let (sk, leg) = (&self.skeleton, self.leg);
        let t = self.clock;
        let k = self.key(self.getting_up());
        let q = Quat::from_rotation_y(self.yaw);
        let going = (t / self.lands).min(1.0);
        let since = (t - self.lands).max(0.0);

        // How far the chest goes down between the hands: from the elbow it
        // lands with to its most bent, and up again.
        let arm = [1, 2].map(|j| sk.offsets[self.arms[0][j]].length());
        let chord = |a: f32| (arm[0] * arm[0] + arm[1] * arm[1] - 2.0 * arm[0] * arm[1] * a.cos()).sqrt();
        let hard = (0.55 + 0.15 * self.speed).min(1.0);
        let deep = (chord(ELBOW[0]) - chord(ELBOW[1])) * hard;
        let dip = deep * if since < 0.14 { (std::f32::consts::FRAC_PI_2 * since / 0.14).sin() } else { 1.0 - smooth((since - 0.14) / 0.6) };
        let breath = 0.012 * (since * 6.5).sin() * smooth(since / 0.4) * k.knee;
        let nod = (dip + breath) / 0.5;

        // Hands higher than the knees hold the chest higher.
        let uphill = ((0.5 * (self.under[0] + self.under[1]) - self.under[4]) / 0.55).atan().clamp(-0.4, 0.5) * k.knee;
        let lean: [f32; 3] = std::array::from_fn(|i| {
            let to = k.lean[i].to_radians() + nod * [0.45, 1.0, 0.75][i] - uphill;
            self.lean[i] + (to - self.lean[i]) * going.powf(1.6)
        });
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        let turned = smooth(t / 0.25);
        rot[0] = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(lean[0]);
        let mut set = |name: &str, a: f32| {
            if let Some(j) = sk.find(&[name]) {
                rot[j] = Quat::from_rotation_x(a);
            }
        };
        let back = lean[1] - lean[0];
        set("Spine1", 0.2 * back);
        set("Spine2", 0.3 * back);
        set("Chest", 0.5 * back);
        let head = lean[2] - lean[1];
        for name in ["Neck1", "Neck2", "Head"] {
            set(name, head / 3.0);
        }
        for (j, (r, was)) in rot.iter_mut().zip(&self.local).enumerate() {
            if j == 0 || !self.arms.as_flattened().contains(&j) {
                *r = was.slerp(*r, if j == 0 { turned.max(going) } else { turned });
            }
        }

        // Where hands and feet go.
        let mut hands = [Vec3::ZERO; 2];
        let mut feet = [(Vec3::ZERO, Quat::IDENTITY, 0.0); 2];
        for s in 0..2 {
            let p = self.place(k.hands[s]);
            let rest = p.with_y(self.under[s] + p.y.max(WRIST));
            let u = smooth((t - ARMS) / (self.lands - ARMS));
            let was = self.start.pos[self.arms[s][2]] + q * Vec3::Z * self.speed * t.min(self.lands);
            // Up in front first, then down to meet it.
            hands[s] = was.lerp(rest, u) + (Vec3::Y * 0.26 + q * Vec3::Z * 0.14) * (std::f32::consts::PI * u).sin();

            let (a, caught) = (self.legs[s].ankle, s == self.how.foot);
            let p = self.place(k.ankles[s]);
            let rest = p.with_y(self.under[2 + s] + p.y);
            // The caught foot hangs a moment, the other pushes until the leg
            // is behind.
            let u = smooth((going - if caught { 0.15 } else { 0.30 }) / if caught { 0.85 } else { 0.70 });
            let at = self.start.pos[a].lerp(rest, u) + Vec3::Y * 0.05 * (std::f32::consts::PI * u).sin();
            let pitch = k.feet[s].to_radians();
            let turn = self.start.rot[a].slerp(q * Quat::from_rotation_x(pitch), u);
            feet[s] = (at, turn, pitch * u);
        }

        // Hips: falling, then as high as the knees on the ground let them.
        let frame = self.frame(t);
        let ahead = self.place([k.hips[0], k.hips[1], 0.0]) - self.frame(t.max(self.lands)).with_y(0.0);
        let mut hips = (frame + ahead).with_y(self.floor + k.hips[2] * leg);
        let kneel = |hips: Vec3| {
            // Knee heights over their ground with the hips there.
            let r = rot[0];
            (0..2).map(|s| {
                let l = self.legs[s];
                let p = self.place(k.ankles[s]);
                let ankle = p.with_y(self.under[2 + s] + p.y);
                self.knee(hips + r * sk.offsets[l.hip], ankle, q * Vec3::Z, l).y - self.under[4]
            }).fold(f32::MAX, f32::min)
        };
        if k.knee > 0.0 {
            let (mut low, mut high) = (hips.with_y(self.floor + 0.25 * leg), hips.with_y(self.floor + 0.85 * leg));
            for _ in 0..14 {
                let mid = (low + high) * 0.5;
                if kneel(mid) < KNEE { low = mid } else { high = mid }
            }
            hips.y += (low.y - hips.y) * k.knee;
        }
        // Up again with a foot on either side of a kerb: no higher than the
        // leg on the lower one reaches.
        let top = (0..2)
            .map(|s| {
                let hip = rot[0] * sk.offsets[self.legs[s].hip];
                let gap = (hips + hip - feet[s].0).with_y(0.0).length_squared();
                feet[s].0.y + ((0.995 * leg).powi(2) - gap).max(0.0).sqrt() - hip.y
            })
            .fold(f32::MAX, f32::min);
        hips.y += (hips.y.min(top) - hips.y) * smooth(self.getting_up() / 0.4) * (1.0 - k.knee);
        if t < self.lands {
            // Held for a moment, then falling.
            let u = ((t - HELD).max(0.0) / (self.lands - HELD)).powi(2);
            hips.y = self.from.y + (hips.y - self.from.y) * u;
        }

        let mut g = Globals::default();
        sk.fk(hips, &rot, &mut g);
        let early = smooth(t / 0.16);
        for s in 0..2 {
            let side = if s == 0 { 1.0 } else { -1.0 };
            let l = self.legs[s];
            limb(sk, &mut g, [l.hip, l.knee, l.ankle], feet[s].0, q * Vec3::new(side * 0.12, 0.25, 1.0) + Vec3::NEG_Y * 0.9 * k.knee * going);
            g.rot[l.ankle] = feet[s].1;
            let [a, b, c] = self.arms[s];
            // Elbows out and back, down once standing.
            let low = 1.0 - k.lean[1] / 89.0;
            limb(sk, &mut g, [a, b, c], hands[s], q * Vec3::new(side * (0.75 - 0.45 * low), 0.25 - 0.6 * low, -0.8));
            let on = smooth((t - ARMS) / (self.lands - ARMS)) * (1.0 - smooth((k.hands[s][2] - 0.09) / 0.25));
            let palm = q * Quat::from_rotation_y(-side * 1.35);
            g.rot[c] = g.rot[b].slerp(palm, on);
        }
        for j in 1..sk.len() {
            let p = sk.parents[j].unwrap_or(0);
            rot[j] = (g.rot[p].inverse() * g.rot[j]).normalize();
        }
        // Fingers, toes and head keep their own turns.
        for s in 0..2 {
            let l = self.legs[s];
            // Toes lie on the ground, bent back as far as they go.
            rot[l.toe] = Quat::from_rotation_x(-feet[s].2.min(1.05));
            for j in 0..sk.len() {
                if sk.parents[j] == Some(self.arms[s][2]) || sk.parents[j] == Some(l.toe) {
                    rot[j] = Quat::IDENTITY;
                }
            }
            for j in self.arms[s].into_iter().chain([l.hip, l.knee, l.ankle, l.toe]) {
                rot[j] = self.local[j].slerp(rot[j], early);
            }
        }
        sk.fk(hips, &rot, &mut g);
        g
    }

    /// Where a leg from `hip` to `ankle` has its knee.
    fn knee(&self, hip: Vec3, ankle: Vec3, ahead: Vec3, l: Leg) -> Vec3 {
        let (a, b) = (self.skeleton.offsets[l.knee].length(), self.skeleton.offsets[l.ankle].length());
        let d = ankle - hip;
        let far = d.length().clamp((a - b).abs() + 0.02, (a + b) * 0.9985);
        let dir = d.normalize_or(Vec3::NEG_Y);
        let out = ahead + Vec3::Y * (0.25 - 0.9);
        let pole = (out - dir * out.dot(dir)).normalize_or(ahead);
        let along = (a * a - b * b + far * far) / (2.0 * far);
        hip + dir * along + pole * (a * a - along * along).max(0.0).sqrt()
    }

    /// Where the body is on the ground, for the game to follow.
    #[must_use]
    pub fn at(&self) -> Vec2 {
        let k = self.key(self.getting_up());
        let f = self.frame(self.clock) + Quat::from_rotation_y(self.yaw) * Vec3::new(k.hips[1], 0.0, k.hips[0]) * self.leg;
        Vec2::new(f.x, f.z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::own;
    use bevy_math::Vec3Swizzles;

    fn falls(speed: f32, foot: usize, ground: &dyn Fn(Vec3) -> f32) -> (Fall, Vec<(f32, Globals)>) {
        let sk = own::skeleton();
        // In the middle of a step.
        let legs = Rig::detect(&sk).unwrap().legs;
        let mut rot = vec![Quat::IDENTITY; sk.len()];
        for (s, x) in [("Left", 1.0), ("Right", -1.0)] {
            rot[sk.find(&[&format!("{s}Arm")]).unwrap()] = Quat::from_rotation_z(-x * 1.4);
        }
        rot[legs[foot].hip] = Quat::from_rotation_x(-0.1);
        rot[legs[foot].knee] = Quat::from_rotation_x(0.8);
        let mut g = Globals::default();
        sk.fk(Vec3::Y * 0.96, &rot, &mut g);
        let how = Stumbled { foot, strength: 0.9, weak: 0.0, dazed: 0.1 };
        let mut f = Fall::new(&sk, &g, Vec3::Z * speed, how, ground).unwrap();
        let mut all = vec![];
        while !f.over() {
            all.push((f.seconds(), f.pose()));
            f.step(1.0 / 120.0, ground);
        }
        all.push((f.seconds(), f.pose()));
        (f, all)
    }

    #[test]
    fn hands_and_knees_meet_the_ground_and_stay_there() {
        let kerb = |p: Vec3| if p.z > 0.25 { 0.15 } else { 0.0 };
        let hill = |p: Vec3| p.z * 0.12;
        let grounds: [&dyn Fn(Vec3) -> f32; 3] = [&|_| 0.0, &kerb, &hill];
        for (i, ground) in grounds.into_iter().enumerate() {
            for (speed, foot) in [(1.3, 0), (1.5, 1), (3.5, 0), (4.5, 1)] {
                let what = format!("ground {i}, {speed} m/s, foot {foot}");
                let (f, all) = falls(speed, foot, ground);
                assert!((0.35..0.85).contains(&f.lands), "{what}: lands after {}", f.lands);
                let mut was: Option<&Globals> = None;
                let mut elbows = vec![];
                for (t, g) in &all {
                    for (j, p) in g.pos.iter().enumerate() {
                        assert!(p.is_finite());
                        let deep = ground(*p) - p.y;
                        // Over the edge of a kerb nothing is exact.
                        assert!(*t < 0.15 || deep < if i == 1 { 0.16 } else { 0.03 }, "{what}: {} is {deep} deep at {t}", f.skeleton.names[j]);
                    }
                    if let Some(w) = was {
                        let fast = w.pos.iter().zip(&g.pos).map(|(a, b)| a.distance(*b) * 120.0).fold(0.0, f32::max);
                        assert!(fast < 9.0 + speed, "{what}: {fast} m/s at {t}");
                    }
                    was = Some(g);
                    if *t > f.lands && *t < f.rises {
                        for a in f.arms {
                            let over = g.pos[a[2]].y - ground(g.pos[a[2]]);
                            assert!(over < 0.12, "{what}: a hand {over} up at {t}");
                            let (u, l) = (g.pos[a[0]] - g.pos[a[1]], g.pos[a[2]] - g.pos[a[1]]);
                            elbows.push(u.angle_between(l).to_degrees());
                        }
                        let knee = f.legs.map(|l| g.pos[l.knee].y - ground(g.pos[l.knee])).into_iter().fold(f32::MAX, f32::min);
                        // One of them may be over the edge.
                        assert!(knee < if i == 1 { 0.22 } else { 0.12 }, "{what}: knees {knee} up at {t}");
                    }
                }
                let least = elbows.iter().copied().fold(f32::MAX, f32::min);
                assert!((52.0..100.0).contains(&least), "{what}: elbows give to {least}");
                let (_, end) = all.last().unwrap();
                for (l, sole) in f.legs.iter().zip(f.soles()) {
                    let over = end.pos[l.ankle].y - sole;
                    assert!(over < 0.12, "{what}: a foot hangs {over} up");
                }
                let high = end.pos[0].y - f.soles()[0].min(f.soles()[1]);
                assert!((0.90..1.0).contains(&high), "{what}: stands {high} high");
                assert!(end.pos[0].xz().distance(f.at()) < 0.02);
            }
        }
    }

    #[test]
    fn as_many_fall_as_in_the_study() {
        // Older people at the speeds they went, 43 lowering and 15 lifting.
        let mut n = 0.0;
        for i in 0..200 {
            // A bell of speeds, 1.18 ± 0.21 m/s.
            let x = (i as f32 + 0.5) / 200.0;
            let z = 1.70 * (x / (1.0 - x)).ln() / 2.9;
            let v = 1.18 + 0.21 * z;
            n += (43.0 * chance(v, 1.0, 1.0, false) + 15.0 * chance(v, 1.0, 1.0, true)) / 58.0 / 200.0;
        }
        assert!((0.10..0.25).contains(&n), "{n}");
        // Fresh walkers catch themselves, runners often don't.
        assert!(chance(1.4, 1.0, 0.0, false) < 0.001);
        assert!(chance(3.8, 1.0, 0.0, false) > 0.5);
    }
}
