// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What the people do, from `foreplay_motion` alone.

use crate::people::{Drawn, Stuff};
use crate::world::Mark;
use bevy_math::{Mat3, Quat, Vec2, Vec3};
use foreplay_motion::body::{BodyDriver, BodyPose, GENNY};
use foreplay_motion::combat::{self, Arms, Frame, Move};
use foreplay_motion::control::{Simulation, Wish};
use foreplay_motion::database::Database;
use foreplay_motion::duo::{Duo, Kind, Together};
use foreplay_motion::runtime::{LoopBaseline, Matcher, Output};
use foreplay_motion::skeleton::{Globals, Rig, Skeleton};
use foreplay_people::grip::{Handle, Handles, Hands, Place};
use foreplay_people::motion::{curl_fingers, curl_hand};
use foreplay_people::mover::{body_bones, pose_spec};
use foreplay_people::{Partner, Person, PoseSpec, Side};
use std::sync::Arc;

/// Shoes lift their people this much.
pub const SOLE: f32 = 0.0045;

/// A person at one moment.
pub struct Shown {
    pub spec: PoseSpec,
    pub skull: (Vec3, Quat),
    /// What they hold and where it is.
    pub thing: Option<(Vec3, Quat)>,
    pub mid: Vec3,
}

/// Somebody or two of them, doing something. Time only goes on.
pub trait Act {
    fn at(&mut self, t: f32) -> Vec<Shown>;
}

fn skull(driver: &BodyDriver, pose: &BodyPose) -> (Vec3, Quat) {
    let i = driver.bones.iter().position(|b| b.name == "skull").unwrap_or(0);
    (pose.pos[i] + Vec3::Y * SOLE, pose.world[i])
}

fn turned(g: &Globals, yaw: f32, at: Vec3, scale: f32) -> Globals {
    let q = Quat::from_rotation_y(yaw);
    Globals { pos: g.pos.iter().map(|p| q * (*p * scale) + at).collect(), rot: g.rot.iter().map(|r| (q * *r).normalize()).collect() }
}

/// Getting about: every frame of it, worked out ahead.
pub struct Going {
    driver: BodyDriver,
    frames: Vec<BodyPose>,
    curl: Vec<f32>,
    fps: f32,
    pub marks: Vec<Mark>,
    /// How fast feet that stand slide, cm/s.
    pub slide: f32,
    /// Ground point at every frame.
    pub path: Vec<Vec3>,
}

/// How the body is moved.
#[derive(Clone, Copy, PartialEq)]
pub enum Way {
    /// Looped clips under a body the game drags about.
    Loops,
    /// Instinct.
    Instinct,
}

impl Going {
    pub fn new(person: &Person, db: &Arc<Database>, way: Way, from: Vec3, yaw: f32, seconds: f32, wish: impl Fn(f32, &Simulation) -> Wish) -> Self {
        let bones = body_bones(person);
        let k = BodyDriver::new(&db.skeleton, &GENNY, bones.clone()).expect("legs").leg_ratio;
        let mut driver = BodyDriver::new(&db.skeleton.scaled(k), &GENNY, bones).expect("legs");
        let mut matcher = Matcher::new(db.clone(), "stand", from / k, yaw);
        let mut loops = LoopBaseline::new(db, "stand", "walk", "run", from / k, yaw);
        let runs: Vec<bool> = db.names.iter().map(|n| n.starts_with("run")).collect();
        let (mut out, mut pose) = (Output::default(), BodyPose::default());
        let mut me = Self { driver: BodyDriver::new(&db.skeleton.scaled(k), &GENNY, body_bones(person)).expect("legs"), frames: vec![], curl: vec![], fps: db.fps, marks: vec![], slide: 0.0, path: vec![] };
        let (mut curl, mut was): (f32, [Option<Vec3>; 2]) = (0.35, [None; 2]);
        let (mut slid, mut stood) = (0.0, 0);
        let legs = driver.legs();
        for i in 0..(seconds * db.fps) as usize + 2 {
            let t = i as f32 / db.fps;
            let sim = if way == Way::Loops { loops.sim } else { matcher.sim };
            let mut w = wish(t, &sim);
            w.velocity /= k;
            let running = w.velocity.length() > 2.2;
            if way == Way::Loops {
                loops.step(&w, &mut out);
            } else {
                matcher.allowed = runs.iter().map(|r| running || !r).collect();
                matcher.step(&w, &mut out);
            }
            let g = Globals { pos: out.globals.pos.iter().map(|p| *p * k).collect(), rot: out.globals.rot.clone() };
            driver.drive(&g, out.contact, 0.0, 1.0 / db.fps, &mut pose);
            curl += ((if running { 0.85 } else { 0.35 }) - curl) * 0.1;
            for f in 0..2 {
                let toe = pose.pos[legs[f].toe];
                let now = out.contact[f].then_some(toe);
                match (was[f], now) {
                    (None, Some(p)) if way == Way::Instinct => me.marks.push(Mark::Print { at: Vec2::new(p.x, p.z), born: t }),
                    (Some(a), Some(b)) => {
                        let d = (b - a).with_y(0.0).length();
                        slid += d;
                        stood += 1;
                        if way == Way::Loops && d > 0.002 {
                            me.marks.push(Mark::Slide { from: Vec2::new(a.x, a.z), to: Vec2::new(b.x, b.z), born: t });
                        }
                    }
                    _ => {}
                }
                was[f] = now;
            }
            me.frames.push(pose.clone());
            me.curl.push(curl);
            me.path.push(out.sim_pos * k);
        }
        me.slide = 100.0 * slid * db.fps / stood.max(1) as f32;
        me
    }

    /// Where the person is, evenly between frames.
    pub fn place(&self, t: f32) -> Vec3 {
        let x = (t * self.fps).clamp(0.0, self.path.len() as f32 - 1.001);
        self.path[x as usize].lerp(self.path[x as usize + 1], x.fract())
    }
}

impl Act for Going {
    fn at(&mut self, t: f32) -> Vec<Shown> {
        let x = (t * self.fps).clamp(0.0, self.frames.len() as f32 - 1.001);
        let (i, k) = (x as usize, x.fract());
        let mut pose = self.frames[i].clone();
        self.driver.mix(&self.frames[i + 1], k, &mut pose);
        let mut spec = pose_spec(&self.driver, &pose, SOLE);
        curl_fingers(&mut spec, self.curl[i]);
        vec![Shown { spec, skull: skull(&self.driver, &pose), thing: None, mid: pose.pos[0] }]
    }
}

/// A fight against the air: one blow after another.
pub struct Fight {
    sk: Skeleton,
    legs: Rig,
    driver: BodyDriver,
    scale: f32,
    hands: Hands,
    arms: Arms,
    /// Start in seconds, the blow, and where the fighter stood then.
    pub blows: Vec<(f32, Move, Vec3)>,
    yaw: f32,
}

impl Fight {
    /// `chain`: blow, height of the target, how long to wait after the last one;
    /// at most until the guard is back.
    pub fn new(person: &Person, arms: Arms, at: Vec3, yaw: f32, chain: &[(combat::Blow, f32, f32)]) -> Self {
        let (sk, legs) = combat::body();
        let bones = body_bones(person);
        let scale = BodyDriver::new(&sk, &GENNY, bones.clone()).expect("legs").leg_ratio;
        let driver = BodyDriver::new(&sk.scaled(scale), &GENNY, bones).expect("legs");
        let mut blows: Vec<(f32, Move, Vec3)> = vec![(0.0, Move::guard(arms, true), at)];
        for (blow, height, wait) in chain {
            let (start, was, place) = blows.last().expect("the guard");
            let more = if arms == Arms::Fists { 0.0 } else { 0.3 };
            let to = combat::Target::at(combat::reach(*blow, arms) + more, *height);
            let until = if was.end > 0.0 { (was.through + wait).min(was.end) } else { *wait };
            let next = if was.end > 0.0 { Move::after(was, until, *blow, to, 0.0, None) } else { Move::new(*blow, arms, to, true, None) };
            let went = Quat::from_rotation_y(yaw) * was.place(until) * scale;
            blows.push((start + until, next, *place + went));
        }
        Self { sk, legs, driver, scale, hands: Hands::new(person).expect("hands"), arms, blows, yaw }
    }

    fn body(&self, i: usize, t: f32) -> (BodyPose, Option<Quat>) {
        let (start, m, at) = &self.blows[i];
        let mut f = Frame::default();
        m.at(t - start, t, &self.sk, &self.legs, &mut f);
        let hand = f.globals.rot[self.sk.find(&["RightHand"]).expect("a hand")];
        let blade = f.blade.map(|(_, q)| (hand.inverse() * q).normalize());
        let g = turned(&f.globals, self.yaw, *at, self.scale);
        let mut pose = BodyPose::default();
        self.driver.copy(&g, if self.arms == Arms::Great { 1.0 } else { 0.0 }, &mut pose);
        (pose, blade)
    }

    /// Where the fighter stands.
    pub fn place(&self, t: f32) -> Vec3 {
        let i = self.blows.partition_point(|b| b.0 <= t).max(1) - 1;
        let (start, m, at) = &self.blows[i];
        *at + Quat::from_rotation_y(self.yaw) * m.place((t - start).min(m.end.max(0.0))) * self.scale
    }

    pub fn end(&self) -> f32 {
        self.blows.last().map_or(0.0, |b| b.0 + b.1.end)
    }
}

impl Fight {
    /// The hardest jumps of feet, hips and head: when, and how fast (`m/s`).
    pub fn jumps(&self) -> String {
        self.worst().iter().map(|(n, t, v)| format!("{n} {v:.1} at {t:.2}")).collect::<Vec<_>>().join(", ")
    }

    pub fn worst(&self) -> Vec<(&'static str, f32, f32)> {
        let legs = self.driver.legs();
        let head = self.driver.bones.iter().position(|b| b.name == "skull").unwrap_or(0);
        let joints = [("left foot", legs[0].ankle), ("right foot", legs[1].ankle), ("hips", 0), ("head", head)];
        let mut worst = [(0.0f32, 0.0f32); 4];
        let mut was: Option<BodyPose> = None;
        for i in 0..(self.end() * 240.0) as usize {
            let t = i as f32 / 240.0;
            let (now, _) = self.mixed(t);
            if let Some(was) = &was {
                for (w, (_, j)) in worst.iter_mut().zip(&joints) {
                    let v = now.pos[*j].distance(was.pos[*j]) * 240.0;
                    if v > w.1 {
                        *w = (t, v);
                    }
                }
            }
            was = Some(now);
        }
        joints.iter().zip(worst).map(|((n, _), (t, v))| (*n, t, v)).collect()
    }

    fn mixed(&self, t: f32) -> (BodyPose, Quat) {
        let i = self.blows.partition_point(|b| b.0 <= t).max(1) - 1;
        let (mut pose, blade) = self.body(i, t);
        let mut blade = blade.unwrap_or_else(combat::carried);
        // Out of the last move into this one within a tenth of a second.
        let fade = if self.arms == Arms::Fists { 0.12 } else { 0.05 };
        let since = t - self.blows[i].0;
        if i > 0 && since < fade {
            let k = since / fade;
            let k = k * k * (3.0 - 2.0 * k);
            let (mut old, was) = self.body(i - 1, t);
            self.driver.mix(&pose, k, &mut old);
            pose = old;
            if let Some(was) = was {
                blade = was.slerp(blade, k);
            }
        }
        (pose, blade)
    }
}

impl Act for Fight {
    fn at(&mut self, t: f32) -> Vec<Shown> {
        let (mut pose, blade) = self.mixed(t);
        let mut thing = None;
        let mut grasp = None;
        if self.arms != Arms::Fists {
            let right = Some(Handle::stick(Vec3::ZERO, Vec3::Z, 0.0175));
            let left = (self.arms == Arms::Great).then(|| Handle::stick(Vec3::new(0.0, 0.0, -0.16), Vec3::Z, 0.0175).sliding(0.055));
            let handles: Handles = [left, right];
            let g = self.hands.take(&self.driver, &mut pose, &handles, Place::InHand(blade));
            thing = Some((g.at + Vec3::Y * SOLE, g.turn));
            grasp = Some(g);
        }
        let mut spec = pose_spec(&self.driver, &pose, SOLE);
        if let Some(g) = grasp {
            g.close(&mut spec);
            if self.arms == Arms::Blade {
                curl_hand(&mut spec, Side::Left, 0.45);
            }
        } else {
            curl_fingers(&mut spec, 1.25);
        }
        vec![Shown { spec, skull: skull(&self.driver, &pose), thing, mid: pose.pos[0] }]
    }
}

/// Two people together.
pub struct Meeting {
    two: [Partner; 2],
    pub duo: Duo,
    at: Vec3,
    yaw: f32,
    start: f32,
}

impl Meeting {
    pub fn new(people: [&Person; 2], kind: Kind, seed: u32, at: Vec3, yaw: f32, start: f32) -> Self {
        let two = people.map(|p| Partner::new(p).expect("hands"));
        let duo = Duo::new(kind, [two[0].build.clone(), two[1].build.clone()], seed);
        Self { two, duo, at, yaw, start }
    }
}

impl Act for Meeting {
    fn at(&mut self, t: f32) -> Vec<Shown> {
        let mut now = Together::default();
        self.duo.at((t - self.start).max(0.0), &mut now);
        for b in &mut now.bodies {
            *b = turned(b, self.yaw, self.at, 1.0);
        }
        [0, 1]
            .map(|k| {
                let mut spec = self.two[k].pose(&now, k);
                spec.root_translation[1] += SOLE;
                let (p, q) = self.two[k].skull();
                Shown { spec, skull: (p + Vec3::Y * SOLE, q), thing: None, mid: p.with_y(1.0) }
            })
            .into()
    }
}

/// A great sword (or a shorter one): the right hand at the origin, the blade
/// along +Z, its edge down.
pub fn sword(great: bool) -> Vec<Drawn> {
    let (len, wide, grip) = if great { (1.12, 1.55, -0.26) } else { (0.72, 1.25, -0.07) };
    let mut out = vec![];
    // Rings of points along Z, joined.
    let tube = |stuff: Stuff, colour: Vec3, rings: &[(f32, Vec<Vec2>)], flat: bool| {
        let n = rings[0].1.len();
        let (mut at, mut normal, mut tris) = (vec![], vec![], vec![]);
        for (a, b) in rings.iter().zip(&rings[1..]) {
            for k in 0..n {
                let j = (k + 1) % n;
                let p = [a.1[k].extend(a.0), a.1[j].extend(a.0), b.1[j].extend(b.0), b.1[k].extend(b.0)];
                let face = (p[1] - p[0]).cross(p[3] - p[0]).normalize_or(Vec3::Z);
                let face = if face.dot((p[0] + p[1]) * Vec3::new(1.0, 1.0, 0.0)) < 0.0 { -face } else { face };
                let first = at.len() as u32;
                for q in p {
                    at.push(q);
                    normal.push(if flat { face } else { Vec3::new(q.x, q.y, 0.0).normalize_or(face) });
                }
                tris.extend([[first, first + 1, first + 2], [first, first + 2, first + 3]]);
            }
        }
        let count = at.len();
        Drawn::new(stuff, at, normal, vec![colour; count], tris)
    };
    let round = |r: f32| (0..16).map(|i| Vec2::from_angle(i as f32 / 16.0 * std::f32::consts::TAU) * r).collect::<Vec<_>>();
    // Grip bound with cord.
    let turns = ((0.08 - grip) / 0.012) as i32;
    let cord: Vec<_> = (0..=turns * 4).map(|i| {
        let f = i as f32 / (turns * 4) as f32;
        (grip + f * (0.08 - grip), round(0.0160 + 0.0017 * (i as f32 * std::f32::consts::FRAC_PI_2).sin().abs()))
    }).collect();
    out.push(tube(Stuff::Rubber, Vec3::new(0.16, 0.012, 0.03), &cord, false));
    let knob: Vec<_> = (0..=10).map(|i| {
        let a = i as f32 / 10.0 * std::f32::consts::PI;
        (grip - 0.022 - 0.024 * a.cos(), round(0.004 + 0.024 * a.sin()))
    }).collect();
    let brass = Vec3::new(0.86, 0.58, 0.22);
    out.push(tube(Stuff::Steel, brass, &knob, false));
    // Guard: a bar that swells at its ends.
    let half = if great { 0.125 } else { 0.075 };
    let bar: Vec<_> = (0..=14).map(|i| {
        let f = i as f32 / 7.0 - 1.0;
        (f * half, round(0.0085 + 0.006 * f.abs().powi(4)))
    }).collect();
    let mut guard = tube(Stuff::Steel, brass, &bar, false);
    let q = Quat::from_mat3(&Mat3::from_cols(Vec3::X, Vec3::NEG_Z, Vec3::Y));
    for p in &mut guard.at {
        *p = q * *p + Vec3::Z * 0.088;
    }
    for n in &mut guard.normal {
        *n = q * *n;
    }
    out.push(guard);
    // Blade: flat bevels to an edge and a back, a clipped tip.
    let blade: Vec<_> = (0..=24).map(|i| {
        let f = i as f32 / 24.0;
        let edge = (wide * if f < 0.85 { 0.022 - f * 0.004 } else { 0.0186 * (1.0 - (f - 0.85) / 0.15) }).max(0.0005);
        let back = (-0.016 + f * 0.004) * wide * if f < 0.93 { 1.0 } else { (1.0 - f) / 0.07 };
        let th = 0.0042 * (1.0 - f * 0.6);
        let mid = (back + edge) * 0.35;
        // Edge down in the hand.
        (0.10 + f * len, [Vec2::new(0.0, back), Vec2::new(th, mid), Vec2::new(0.0, edge), Vec2::new(-th, mid)].map(|p| -p).to_vec())
    }).collect();
    out.push(tube(Stuff::Steel, Vec3::new(0.62, 0.64, 0.68), &blade, true));
    out
}
