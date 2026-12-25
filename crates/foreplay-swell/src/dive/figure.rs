// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The diver one sees: a finished person of Persona's cast in a wetsuit, with
//! a tank, a jacket, a mask, a regulator, long fins that bend in the water,
//! and a harpoon gun. Instinct's strokes move the body.

use super::shape::{Shape, curve, kind};
use super::swim::Diver;
use super::life::Cut;
use super::{garden, life};
use crate::look::{Bone, Corner, EYES, Hung, Place, packed};
use crate::surfer::Finished;
use crate::wave::ease;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_motion::skeleton::Globals;
use foreplay_motion::swim::{self, Moment, Stroke, Swimmer};
use foreplay_people::{Legs, Outfit, Person, Sleeves};
use foreplay_skate::SkaterBody;
use std::sync::Arc;

/// Neoprene over the skin (m).
const SUIT: f32 = 0.0045;
const INK: Vec3 = Vec3::new(0.012, 0.014, 0.022);
const PINK: Vec3 = Vec3::new(1.0, 0.035, 0.26);
const LIME: Vec3 = Vec3::new(0.50, 1.0, 0.03);
const SKY: Vec3 = Vec3::new(0.02, 0.62, 1.0);
const SUN: Vec3 = Vec3::new(1.0, 0.66, 0.02);

/// Pieces of one fin's blade, and its length and width (m).
const BLADE: usize = 12;
const LONG: f32 = 0.56;
const WIDE: f32 = 0.098;

/// A band that lies on the suit: corners of the body it runs over.
struct Strap {
    over: Vec<usize>,
    wide: f32,
    thick: f32,
    colour: Vec3,
}

#[allow(missing_debug_implementations)]
pub struct Figure {
    person: Person,
    body: SkaterBody,
    swimmer: Swimmer,
    colour: Vec<(Vec3, f32, f32)>,
    tris: Vec<u32>,
    /// What their eyes are like.
    pub sight: Arc<foreplay_eyes::Eye>,
    /// Middle, gaze and radius of each eye, seen from the skull at rest.
    globes: [(Vec3, Vec3, f32); 2],
    /// What fills the slits of the lids behind them.
    whites: (Vec<Vec3>, Vec<u32>),
    head: Vec<Corner>,
    head_tris: Vec<u32>,
    mask: Shape,
    pack: Shape,
    pocket: Shape,
    /// The gun with its muzzle at +z and the hand at the origin; the spear lies in it.
    pub gun: Shape,
    pub spear: Shape,
    straps: Vec<Strap>,
    /// Mouth and hose, seen from the skull at rest.
    mouth: Vec3,
    moments: Vec<Moment>,
    rot: Vec<Quat>,
    root: Vec3,
    ask: Moment,
    joints: Globals,
    /// How far each blade is bent, how fast that changes, and where the foot was.
    bend: [(f32, f32, Vec3); 2],
    /// 0 the gun hangs on the back, 1 it is aimed.
    pub armed: f32,
    kick: f32,
    /// A spear in the gun.
    pub loaded: bool,
    index: Vec<u32>,
    pub places: Arc<[Place]>,
}

/// How high the suit goes on the neck, `z` towards the chin; for somebody 1.75 m tall.
fn collar(z: f32) -> f32 {
    1.50 - 0.25 * z
}

impl Figure {
    /// `name` is somebody of Persona's cast; `strands` how many hairs.
    #[must_use]
    pub fn new(name: &str, strands: usize) -> Option<Self> {
        let f = Finished::new(name, strands, |o| Outfit { sleeves: Sleeves::Short, legs: Legs::Long, barefoot: true, ..o })?;
        let person = f.person;
        let mesh = person.mesh(&f.skin);
        let tall = person.height_m / 1.75;
        // how far past the hem a point is: up the neck, or down a hand
        let bone = |n: &str| (0..person.anatomy.bones().len()).find(|i| person.anatomy.bone_name(*i) == Some(n)).map(|i| person.anatomy.bones()[i].head).map(|h| Vec3::new(h[0], h[1], h[2]));
        let wrists = [["radius.L", "carpal_proximal.L"], ["radius.R", "carpal_proximal.R"]].map(|[a, b]| bone(a).zip(bone(b)).map(|(a, b)| (b, (b - a).normalize_or(Vec3::NEG_Y))));
        let bare = |p: Vec3| {
            let q = p / tall;
            let neck = (q.y - collar(q.z)).min(0.125 - q.x.abs());
            wrists.iter().flatten().filter(|(w, _)| w.x * p.x > 0.0).map(|(w, way)| (p - *w).dot(*way)).fold(neck, f32::max)
        };
        let colour = mesh
            .positions
            .iter()
            .zip(&f.skin_colour)
            .map(|(p, c)| {
                let past = bare(Vec3::from(*p));
                (*c, SUIT * ease(0.004, -0.002, past), kind::SUIT + (past * 10.0).clamp(-0.4, 0.4))
            })
            .collect();
        // the feet are in the fins
        let tris = f.tris.iter().filter(|t| !t.iter().all(|i| mesh.positions[*i as usize][1] < 0.075 * tall)).flatten().copied().collect();
        let body = SkaterBody::new(&person)?;
        let mut swimmer = Swimmer::default();
        swimmer.sk = swimmer.sk.scaled(body.scale);

        // the face, for the mask to sit on
        let eyes = &f.head[0].at;
        let (l, r): (Vec<Vec3>, Vec<Vec3>) = eyes.iter().partition(|p| p.x > 0.0);
        let mean = |v: &[Vec3]| v.iter().sum::<Vec3>() / v.len().max(1) as f32;
        let eye = (mean(&l) + mean(&r)) * 0.5;
        let front = |x: f32, y: f32| {
            mesh.positions.iter().map(|p| Vec3::from(*p)).filter(|p| (p.x - x).abs() < 0.010 && (p.y - y).abs() < 0.010 && p.z > 0.0).map(|p| p.z).fold(eye.z - 0.03, f32::max)
        };
        let mouth = Vec3::new(0.0, eye.y - 0.070, 0.0);
        let mouth = mouth.with_z(front(0.0, mouth.y)) - f.skull;
        let mask = mask(eye - f.skull, &|x, y| front(x + f.skull.x, y + f.skull.y) - f.skull.z, &mesh.positions.iter().map(|p| Vec3::from(*p) - f.skull).collect::<Vec<_>>(), mouth);
        let mut head = Vec::new();
        let mut head_tris = Vec::new();
        for (part, k) in f.head[1..].iter().zip([kind::HAIR]) {
            let base = head.len() as u32;
            head.extend(part.at.iter().zip(&part.normal).zip(&part.colour).map(|((p, n), c)| Corner { at: (*p - f.skull).to_array(), normal: n.to_array(), colour: c.to_array(), kind: k }));
            head_tris.extend(part.tris.iter().flatten().map(|i| i + base));
        }

        // straps lie where the body is: over both shoulders, across the chest, round the waist
        let near = |q: Vec3, facing: Vec3| {
            (0..mesh.positions.len()).filter(|i| Vec3::from(mesh.normals[*i]).dot(facing) > -0.2).min_by(|a, b| Vec3::from(mesh.positions[*a]).distance_squared(q).total_cmp(&Vec3::from(mesh.positions[*b]).distance_squared(q))).unwrap_or(0)
        };
        let mut straps = Vec::new();
        for s in [-1.0f32, 1.0] {
            let over = (0..=22)
                .map(|k| {
                    // from the waist up the front, over the shoulder and down behind
                    let t = k as f32 / 22.0;
                    let a = (t * 1.30 - 0.32).clamp(-0.32, 0.98) * std::f32::consts::PI;
                    let (y, z) = if t < 0.42 { (1.06 + 0.88 * t, 0.20) } else { (1.43 + 0.06 * a.sin(), 0.16 * a.cos()) };
                    let y = if t > 0.80 { y - (t - 0.80) * 1.1 } else { y };
                    near(Vec3::new(s * (0.115 - 0.02 * (t - 0.5).abs()), y, z) * tall, Vec3::new(0.0, 0.3, z))
                })
                .collect();
            straps.push(Strap { over, wide: 0.024, thick: 0.007, colour: PINK });
        }
        for (y, wide, colour) in [(1.03, 0.026, INK + Vec3::splat(0.02)), (1.27, 0.010, LIME)] {
            let all = if y > 1.2 { -4..=4 } else { -20..=20 };
            let round = if y > 1.2 { 0.085 } else { std::f32::consts::PI / 20.0 };
            let over = all.map(|k| { let a = k as f32 * round; near(Vec3::new(0.30 * a.sin(), y, 0.30 * a.cos()) * tall, Vec3::new(a.sin(), 0.0, a.cos())) }).collect();
            straps.push(Strap { over, wide, thick: 0.007, colour });
        }
        let n = swimmer.sk.len();
        let mut own = Self {
            person,
            body,
            swimmer,
            colour,
            tris,
            head,
            head_tris,
            // the suit is drawn for somebody 1.75 m tall
            places: f.places.iter().map(|p| Place { at: p.at.map(|x| x / tall), ..*p }).collect(),
            sight: f.sight,
            whites: (f.head[0].at.iter().map(|p| *p - f.skull).collect(), f.head[0].tris.iter().flatten().copied().collect()),
            globes: f.globes.map(|(c, g, r)| (c - f.skull, g, r)),
            mask,
            pack: pack(),
            pocket: pocket(),
            gun: gun(),
            spear: spear(),
            straps,
            mouth,
            moments: vec![Moment::default(); swim::ALL.len()],
            rot: vec![Quat::IDENTITY; n],
            root: Vec3::ZERO,
            ask: Moment::default(),
            joints: Globals::default(),
            bend: [(0.0, 0.0, Vec3::ZERO); 2],
            armed: 0.0,
            kick: 0.0,
            loaded: true,
            index: Vec::new(),
        };
        own.follow(&Diver::new(Vec3::ZERO, 0.0), Vec3::Z, false, 0.0);
        Some(own)
    }

    fn joint(&self, name: &str) -> usize {
        self.swimmer.sk.names.iter().position(|n| n == name).unwrap_or(0)
    }

    /// Follows the diver by `dt`. `aim` is where they look; `draws` is true while they have the gun up.
    pub fn follow(&mut self, d: &Diver, aim: Vec3, draws: bool, dt: f32) {
        self.armed += (f32::from(u8::from(draws)) - self.armed) * (1.0 - (-dt * 7.0).exp());
        self.kick *= (-dt * 9.0).exp();
        // every stroke in its share
        let mut sum = 0.0;
        let mut surface = 0.0;
        let mut root = Vec3::ZERO;
        let mut rot = std::mem::take(&mut self.ask.rot);
        rot.clear();
        rot.resize(self.swimmer.sk.len(), Quat::IDENTITY);
        for (k, s) in swim::ALL.into_iter().enumerate() {
            let w = d.share[k];
            if w < 0.004 {
                continue;
            }
            self.swimmer.at(s, d.phase[k], 0.0, &mut self.moments[k]);
            sum += w;
            let m = &self.moments[k];
            for (to, from) in rot.iter_mut().zip(&m.rot) {
                *to = to.slerp(*from, w / sum);
            }
            root = root.lerp(m.root * self.body.scale, w / sum);
            if matches!(s, Stroke::Crawl | Stroke::Tread) {
                surface += w;
            }
        }
        surface /= sum.max(1e-3);
        // a body in a turn bends into it, and arches when it goes up
        let spin = d.turn.inverse() * d.spin;
        let bend = Quat::from_rotation_z((-spin.y * 0.10).clamp(-0.22, 0.22)) * Quat::from_rotation_x((spin.x * 0.09).clamp(-0.20, 0.16)) * Quat::from_rotation_y((spin.z * 0.05).clamp(-0.2, 0.2));
        for j in ["Spine1", "Spine2", "Chest"].map(|n| self.joint(n)) {
            rot[j] = (rot[j] * bend).normalize();
        }
        // the legs come after the body round the bend
        for j in ["LeftLeg", "RightLeg"].map(|n| self.joint(n)) {
            rot[j] = (Quat::from_rotation_z((spin.y * 0.13).clamp(-0.3, 0.3)) * Quat::from_rotation_x((-spin.x * 0.10).clamp(-0.25, 0.2)) * rot[j]).normalize();
        }
        rot[0] = (d.turn * rot[0]).normalize();
        let near = 1.0 - (-dt * 16.0).exp();
        for (now, ask) in self.rot.iter_mut().zip(&rot) {
            *now = if dt > 0.0 { now.slerp(*ask, near).normalize() } else { *ask };
        }
        // under water the middle of the body is the place; on top the stroke knows how deep it lies
        let deep = d.at + d.turn * (root * Vec3::new(1.0, 1.0, 1.0));
        let top = Vec3::new(d.at.x, d.at.y + d.depth + root.y, d.at.z);
        self.root = deep.lerp(top, ease(0.0, 1.0, surface));
        self.ask.rot.clear();
        self.ask.rot.extend_from_slice(&self.rot);
        self.ask.root = self.root;
        let mut m = std::mem::take(&mut self.ask);
        self.swimmer.sk.fk(m.root, &m.rot, &mut m.globals);
        // the head looks where the eyes want to
        for (name, share, most) in [("Neck1", 0.35, 0.40), ("Neck2", 0.5, 0.40), ("Head", 1.0, 0.45)] {
            let (j, h) = (self.joint(name), self.joint("Head"));
            let to = Quat::from_rotation_arc(m.globals.rot[h] * Vec3::Z, aim.normalize_or(Vec3::Z));
            let (axis, angle) = to.to_axis_angle();
            let by = Quat::from_axis_angle(axis, (angle * share).clamp(-most, most));
            let parent = self.swimmer.sk.parents[j].map_or(Quat::IDENTITY, |p| m.globals.rot[p]);
            m.rot[j] = (parent.inverse() * by * m.globals.rot[j]).normalize();
            self.swimmer.sk.fk(m.root, &m.rot, &mut m.globals);
        }
        // both hands to the gun
        if self.armed > 0.01 {
            let legs: Vec<Quat> = m.rot.clone();
            let (at, turn) = self.gun_up(&m.globals, aim);
            let s = self.body.scale;
            let (x, y, z) = (turn * Vec3::X, turn * Vec3::Y, turn * Vec3::Z);
            self.swimmer.hold(1, at - z * 0.045 * s - x * 0.012 - y * 0.030, -y - x * 0.7 - z * 0.3, x, (z * 0.75 - y * 0.55).normalize(), &mut m);
            self.swimmer.hold(0, at + z * 0.30 * s - y * 0.055 + x * 0.03, -y + x * 0.8, y, (z * 0.8 - x * 0.6).normalize(), &mut m);
            for side in ["Left", "Right"] {
                for part in ["Arm", "ForeArm", "Hand"] {
                    let j = self.joint(&format!("{side}{part}"));
                    m.rot[j] = legs[j].slerp(m.rot[j], ease(0.0, 1.0, self.armed)).normalize();
                }
            }
            self.swimmer.sk.fk(m.root, &m.rot, &mut m.globals);
        }
        self.joints = m.globals.clone();
        self.ask = m;
        // blades: the water holds them back, their own stiffness brings them through
        for (k, foot) in ["LeftFoot", "RightFoot"].map(|n| self.joint(n)).into_iter().enumerate() {
            let (p, q) = (self.joints.pos[foot] + self.joints.rot[foot] * Vec3::Z * 0.35, self.joints.rot[foot]);
            let b = &mut self.bend[k];
            let v = if dt > 0.0 && b.2 != Vec3::ZERO { (p - b.2) / dt - d.vel * 0.25 } else { Vec3::ZERO };
            b.2 = p;
            let push = (v.dot(q * Vec3::Y) * 0.62).clamp(-1.25, 1.25);
            let steps = 4;
            for _ in 0..steps {
                let h = dt / steps as f32;
                b.1 += ((push - b.0) * 260.0 - b.1 * 24.0) * h;
                b.0 += b.1 * h;
            }
        }
    }

    /// Where the gun is when it is aimed: before the right shoulder, along the look.
    fn gun_up(&self, g: &Globals, aim: Vec3) -> (Vec3, Quat) {
        let s = self.body.scale;
        let aim = aim.normalize_or(Vec3::Z);
        let x = Vec3::Y.cross(aim).normalize_or(Vec3::X);
        let y = aim.cross(x);
        let turn = Quat::from_mat3(&bevy_math::Mat3::from_cols(x, y, aim));
        let shoulder = g.pos[self.joint("RightArm")];
        let head = g.pos[self.joint("Head")];
        (shoulder.lerp(head, 0.35) + aim * (0.40 - 0.10 * self.kick) * s - y * 0.02 + y * 0.03 * self.kick, turn)
    }

    /// The gun as it is held now: the hand's place on it, and its turn (muzzle at +z).
    #[must_use]
    pub fn gun_at(&self, aim: Vec3) -> (Vec3, Quat) {
        let g = &self.joints;
        let c = self.joint("Chest");
        let (cp, cq) = (g.pos[c], g.rot[c]);
        // slung across the back beside the tank
        let slung = (cp + cq * Vec3::new(-0.13, -0.18, -0.20) * self.body.scale, cq * Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2) * Quat::from_rotation_z(1.2));
        let (at, turn) = self.gun_up(g, aim);
        let t = ease(0.05, 0.95, self.armed);
        let over = (t * std::f32::consts::PI).sin();
        (slung.0.lerp(at, t) + cq * Vec3::new(-0.26, 0.0, 0.0) * over, slung.1.slerp(turn, t))
    }

    /// The gun goes off.
    pub fn fire(&mut self) {
        self.kick = 1.0;
        self.loaded = false;
    }

    /// Where the head is, and the lamp on the side of the mask.
    #[must_use]
    pub fn eyes(&self) -> (Vec3, Vec3) {
        let h = self.joint("Head");
        let (p, q) = (self.joints.pos[h], self.joints.rot[h]);
        (p + q * Vec3::new(0.0, 0.08, 0.10), p + q * Vec3::new(0.10, 0.10, 0.10))
    }

    /// The mouthpiece, where bubbles come from.
    #[must_use]
    pub fn bubbles(&self) -> Vec3 {
        let h = self.joint("Head");
        self.joints.pos[h] + self.joints.rot[h] * Vec3::new(0.0, 0.02, 0.16)
    }

    /// The hand that lets go of things and picks them up.
    #[must_use]
    pub fn hand(&self) -> Vec3 {
        self.joints.pos[self.joint("RightHand")]
    }

    /// Both ends of the body, for the water it shoves: chest and fins.
    #[must_use]
    pub fn ends(&self) -> [Vec3; 3] {
        ["Chest", "LeftToeEnd", "RightToeEnd"].map(|n| self.joints.pos.get(self.joint(n)).copied().unwrap_or(self.root))
    }

    /// The hair, lashes and brows at rest, for `Look::add_beast`, on one bone: the last of [`Figure::looks_at`].
    /// Hair by hair up close; further away one stands for several, and is as much wider.
    #[must_use]
    pub fn hair(&self) -> Vec<Cut> {
        // each hair is a ribbon: two corners side by side at every step, two triangles between steps
        let mut hairs: Vec<(usize, usize)> = Vec::new();
        for t in self.head_tris.chunks_exact(6) {
            let (a, b) = (t[0] as usize, t[5] as usize + 1);
            match hairs.last_mut() {
                Some(h) if h.1 == a + 2 => h.1 = b,
                _ => hairs.push((a, b)),
            }
        }
        [(1usize, 1usize, 0.75), (3, 1, 2.2), (9, 2, 5.5), (30, 3, 60.0)]
            .map(|(n, stride, far)| {
                let (mut out, mut tris) = (Vec::new(), Vec::new());
                for (id, (from, to)) in hairs.iter().copied().enumerate() {
                    // brows and lashes are short, and lose their shape sooner
                    let long = Vec3::from(self.head[from].at).distance(Vec3::from(self.head[to - 1].at));
                    let n = if long < 0.022 { n.div_ceil(6) } else { n };
                    if id % n != 0 {
                        continue;
                    }
                    let wide = (n as f32).powf(0.75);
                    let last = (to - from) / 2 - 1;
                    let steps = (0..last).step_by(stride).chain([last]);
                    for (i, k) in steps.enumerate() {
                        let pair = [self.head[from + 2 * k], self.head[from + 2 * k + 1]];
                        let mid = (Vec3::from(pair[0].at) + Vec3::from(pair[1].at)) * 0.5;
                        let a = out.len() as u32;
                        out.extend(pair.map(|c| Hung { skin: Corner { at: (mid + (Vec3::from(c.at) - mid) * wide).to_array(), ..c }, bones: [0; 4], weights: [1.0, 0.0, 0.0, 0.0], grain: packed(Vec3::Y) }));
                        if i > 0 {
                            tris.extend([a - 2, a - 1, a, a, a - 1, a + 1]);
                        }
                    }
                }
                (out, tris, far)
            })
            .into()
    }

    /// Both eyeballs at rest, for `Look::add_beast`: a bone each, and one for the white in the corners.
    #[must_use]
    pub fn eyeballs(&self) -> (Vec<Hung>, Vec<u32>) {
        let (mut hung, mut tris) = (Vec::new(), Vec::new());
        for (bone, (at, gaze, radius)) in self.globes.iter().enumerate() {
            let up = (Vec3::Y - *gaze * gaze.y).normalize_or(Vec3::Y);
            life::set_eye(&self.sight.anatomy, EYES.len(), (bone, *at, *gaze, up, *radius), -at.x, &mut hung, &mut tris);
        }
        // the white in the corners, where no ball reaches; it stays as the balls turn
        let first = hung.len() as u32;
        hung.extend(self.whites.0.iter().map(|p| {
            let (at, gaze, radius) = self.globes[usize::from(p.distance(self.globes[1].0) < p.distance(self.globes[0].0))];
            let x = Vec3::Y.cross(gaze).normalize_or(Vec3::X);
            let d = (*p - at) / radius;
            let own = Vec3::new(d.dot(x), d.dot(gaze.cross(x)), d.dot(gaze));
            Hung { skin: Corner { at: p.to_array(), normal: (gaze.cross(x) * radius).to_array(), colour: own.to_array(), kind: kind::EYE + EYES.len() as f32 }, bones: [2, 0, 0, 0], weights: [1.0, 0.0, 0.0, 0.0], grain: packed(gaze) }
        }));
        tris.extend(self.whites.1.iter().map(|i| first + i));
        (hung, tris)
    }

    /// Those bones when they look at `to`, as far as eyes turn, with the small jumps they never stop making.
    #[must_use]
    pub fn looks_at(&mut self, to: Vec3, time: f32) -> [Bone; 3] {
        let (_, at, turn) = self.body.pose_of(&self.joints, 0.18 + 0.75 * self.armed);
        let n = (time * 1.4) as usize;
        let jump = Vec3::new(garden::luck(n, 531) - 0.5, (garden::luck(n, 532) - 0.5) * 0.5, 0.0) * 0.14;
        let [l, r] = self.globes.map(|(c, gaze, _)| {
            let p = at + turn * c;
            let want = (turn.inverse() * (to - p)).normalize_or(gaze) + jump;
            let (axis, angle) = Quat::from_rotation_arc(gaze, want.normalize_or(gaze)).to_axis_angle();
            let q = turn * Quat::from_axis_angle(axis, angle.min(0.42));
            [q.to_array(), (p - q * c).extend(0.0).to_array()]
        });
        [l, r, [turn.to_array(), at.extend(0.0).to_array()]]
    }

    /// Everything as it is now.
    pub fn draw(&mut self, aim: Vec3) -> (Vec<Corner>, &[u32]) {
        let (spec, at, turn) = self.body.pose_of(&self.joints, 0.18 + 0.75 * self.armed);
        let skin = self.person.pose(&spec).expect("a pose of known bones");
        let m = self.person.mesh(&skin);
        let mut out = Shape { corners: Vec::with_capacity(m.positions.len() + 60_000), tris: std::mem::take(&mut self.index) };
        out.tris.clear();
        out.corners.extend(m.positions.iter().zip(&m.normals).zip(&self.colour).map(|((p, n), (c, off, kind))| Corner { at: (Vec3::from(*p) + Vec3::from(*n) * *off).to_array(), normal: *n, colour: c.to_array(), kind: *kind }));
        out.tris.extend_from_slice(&self.tris);
        out.add(&self.mask, at, turn);
        // straps, smoothed, just off the suit
        for s in &self.straps {
            let mut p: Vec<(Vec3, Vec3)> = s.over.iter().map(|i| (Vec3::from(m.positions[*i]), Vec3::from(m.normals[*i]))).collect();
            for _ in 0..4 {
                let was = p.clone();
                for i in 1..p.len() - 1 {
                    p[i] = ((was[i - 1].0 + was[i + 1].0) * 0.25 + was[i].0 * 0.5, (was[i - 1].1 + was[i + 1].1 + was[i].1).normalize_or(was[i].1));
                }
            }
            let line: Vec<Vec3> = p.iter().map(|(p, n)| *p + *n * (SUIT + s.thick + 0.003)).collect();
            let last = p.len() - 1;
            out.sweep(&curve(&line, line.len() * 2), 10, kind::RUBBER, |t| p[(t * last as f32).round() as usize].1, |_| Vec2::new(s.wide, s.thick), |_, a| if a.cos().abs() > 0.86 { s.colour * 0.45 } else { s.colour });
        }
        // the pack sits on the back as the body is now
        let c = self.joint("Chest");
        let (cp, cq, k) = (self.joints.pos[c], self.joints.rot[c], self.body.scale);
        let chest = cp + cq * Vec3::new(0.0, 0.0, -0.135) * k;
        out.add(&self.pack, chest, cq);
        // the hose: from the valve over the right shoulder to the mouth
        let mouth = at + turn * self.mouth;
        let hose = curve(
            &[
                chest + cq * Vec3::new(-0.035, 0.185, -0.13),
                chest + cq * Vec3::new(-0.115, 0.230, -0.09),
                chest + cq * Vec3::new(-0.205, 0.250, 0.06),
                mouth + turn * Vec3::new(-0.165, -0.045, 0.012),
                mouth + turn * Vec3::new(-0.085, -0.008, 0.033),
                mouth + turn * Vec3::new(-0.052, 0.002, 0.034),
            ],
            40,
        );
        out.sweep(&hose, 10, kind::RUBBER, |_| cq * Vec3::NEG_Z, |t| Vec2::splat(if !(0.05..=0.95).contains(&t) { 0.0085 } else { 0.0062 }), |t, _| if (t * 90.0).fract() < 0.5 { LIME } else { LIME * 0.7 });
        // fins
        for (side, foot) in ["LeftFoot", "RightFoot"].map(|n| self.joint(n)).into_iter().enumerate() {
            let (p, q) = (self.joints.pos[foot], self.joints.rot[foot]);
            out.add(&self.pocket, p, q);
            self.blade(&mut out, p, q, self.bend[side].0, if side == 0 { 1.0 } else { -1.0 });
        }
        let (gp, gq) = self.gun_at(aim);
        out.add(&self.gun, gp, gq);
        if self.loaded {
            out.add(&self.spear, gp + gq * Vec3::new(0.0, 0.034, 0.36), gq);
        }
        self.index = out.tris;
        (out.corners, &self.index)
    }

    /// One long blade, bent by the water.
    fn blade(&self, out: &mut Shape, p: Vec3, q: Quat, bend: f32, side: f32) {
        let from = out.corners.len();
        const ACROSS: usize = 12;
        let mut at = Vec3::new(0.0, -0.048, 0.105);
        let mut way = 0.10f32;
        for r in 0..=BLADE {
            let t = r as f32 / BLADE as f32;
            // softer to the tip, so that the end whips
            way += bend / BLADE as f32 * (0.35 + 1.5 * t);
            let turn = Quat::from_rotation_x(way);
            if r > 0 {
                at += turn * Vec3::Z * (LONG / BLADE as f32);
            }
            // narrow at the foot, a fishtail at the end
            let half = 0.050 + (WIDE - 0.050) * ease(0.0, 0.45, t);
            for face in 0..2 {
                let up = if face == 0 { 1.0 } else { -1.0 };
                for k in 0..=ACROSS {
                    let u = k as f32 / ACROSS as f32 * 2.0 - 1.0;
                    let rail = ease(0.80, 0.97, u.abs());
                    let ribs = 0.0016 * (u * 15.0).cos().max(0.0);
                    let thick = (0.0025 + 0.0105 * rail * (1.0 - 0.5 * t) + ribs) * (1.0 - 0.5 * t);
                    let notch = -0.075 * (1.0 - u.abs().powf(1.3)) * ease(0.72, 1.0, t);
                    let cup = 0.012 * u * u * t;
                    let o = at + turn * Vec3::new(u * half, up * thick - cup, notch);
                    let band = ease(0.52, 0.60, t + 0.10 * u * side);
                    let c = if rail > 0.4 { INK } else { PINK.lerp(SUN, band) };
                    out.corners.push(Corner { at: (p + q * o).to_array(), normal: (q * turn * Vec3::new(u * rail * 1.4, up, 0.0)).normalize_or(Vec3::Y).to_array(), colour: c.to_array(), kind: if rail > 0.4 { kind::RUBBER } else { kind::FIN } });
                }
            }
        }
        let w = 2 * (ACROSS + 1);
        for r in 0..BLADE {
            for f in 0..2 {
                for k in 0..ACROSS {
                    let a = (from + r * w + f * (ACROSS + 1) + k) as u32;
                    let w = w as u32;
                    out.tris.extend([a, a + w, a + 1, a + 1, a + w, a + w + 1]);
                }
            }
            for k in [0, ACROSS] {
                let a = (from + r * w + k) as u32;
                let (b, w) = (a + ACROSS as u32 + 1, w as u32);
                out.tris.extend([a, b, a + w, b, b + w, a + w]);
            }
        }
    }
}

/// Mask, strap, regulator and lamp, seen from the skull. `front` is how far the face
/// comes ahead at a place, `all` the whole body.
fn mask(eye: Vec3, front: &dyn Fn(f32, f32) -> f32, all: &[Vec3], mouth: Vec3) -> Shape {
    let mut s = Shape::default();
    const N: usize = 112;
    // the outline: one wide window, notched over the nose
    let outline = |a: f32, grow: f32| {
        let (sn, cs) = a.sin_cos();
        let x = (0.074 + grow) * cs.signum() * cs.abs().powf(0.62);
        let y = (0.040 + grow) * sn.signum() * sn.abs().powf(0.70);
        let nose = (1.0 - (x / 0.031).powi(2)).max(0.0).powi(2);
        Vec2::new(x, if sn < 0.0 { y - (0.022 + grow * 0.4) * nose } else { y - 0.004 * nose })
    };
    let window = front(0.0, eye.y - 0.036).max(eye.z + 0.030) + 0.006;
    let round = |p: Vec2| window - 1.5 * p.x * p.x;
    let from = s.corners.len();
    // rings from the face to the window and round its rim
    let rings: [(f32, f32, Vec3, f32); 6] = [(0.004, 0.0, INK, kind::RUBBER), (0.006, 0.45, INK, kind::RUBBER), (0.0075, 0.92, INK, kind::RUBBER), (0.0085, 1.0, PINK, kind::GLOSS), (0.005, 1.13, PINK, kind::GLOSS), (0.0005, 1.05, PINK * 0.8, kind::GLOSS)];
    for (grow, along, colour, k) in rings {
        // the skirt is soft: it follows the face without its small steps
        let mut rest: Vec<f32> = (0..N).map(|i| { let o = outline(i as f32 / N as f32 * TAU_, grow); front(o.x, eye.y + o.y).min(round(o) - 0.004) - 0.004 }).collect();
        for _ in 0..12 {
            let was = rest.clone();
            for i in 0..N {
                rest[i] = (was[(i + N - 1) % N] + was[(i + 1) % N]) * 0.25 + was[i] * 0.5;
            }
        }
        for i in 0..=N {
            let o = outline(i as f32 / N as f32 * TAU_, grow);
            let face = rest[i % N];
            let z = face + (round(o) - face) * along;
            s.corners.push(Corner { at: [o.x, eye.y + o.y, z], normal: [0.0; 3], colour: colour.to_array(), kind: k });
        }
    }
    s.strips(from, rings.len(), N + 1);
    s.smooth(from);
    fix_way(&mut s, from, Vec3::new(0.0, eye.y, window - 0.03));
    // the glass
    let from = s.corners.len();
    for r in 0..=6 {
        for i in 0..=N {
            let o = outline(i as f32 / N as f32 * TAU_, 0.001) * (r as f32 / 6.0);
            s.corners.push(Corner { at: [o.x, eye.y + o.y, round(o)], normal: Vec3::new(3.0 * o.x, 0.0, 1.0).normalize().to_array(), colour: [0.0; 3], kind: kind::GLASS });
        }
    }
    s.strips(from, 7, N + 1);
    // the strap: round the head where it is widest at that height
    let strap: Vec<Vec3> = (0..=36)
        .map(|k| {
            let a = (k as f32 / 36.0 * 2.0 - 1.0) * 2.62;
            let way = Vec3::new(a.sin(), 0.0, -a.cos());
            let y = eye.y + 0.008 + 0.012 * a.cos();
            let out = all.iter().filter(|p| (p.y - y).abs() < 0.012 && (p.with_y(0.0) - way * p.dot(way)).with_y(0.0).length() < 0.02).map(|p| p.dot(way)).fold(0.05, f32::max);
            let v = way * (out + 0.013);
            Vec3::new(v.x, y, v.z)
        })
        .collect();
    let mut strap = strap;
    let last = strap.len() - 1;
    for _ in 0..3 {
        let w = strap.clone();
        for i in 1..last {
            strap[i] = (w[i - 1] + w[i + 1]) * 0.25 + w[i] * 0.5;
        }
    }
    let o = outline(0.0, 0.006);
    strap[0] = Vec3::new(-o.x, eye.y, round(o) - 0.012);
    strap[last] = Vec3::new(o.x, eye.y, round(o) - 0.012);
    s.sweep(&curve(&strap, 72), 10, kind::RUBBER, |_| Vec3::Y, |t| Vec2::new(0.0028, 0.010 + 0.010 * ease(0.25, 0.5, t) * (1.0 - ease(0.5, 0.75, t))), |_, _| INK * 2.0);
    // the lamp on its left side
    let l = Vec3::new(0.098, eye.y + 0.012, 0.055);
    s.sweep(&[l - Vec3::Z * 0.045, l - Vec3::Z * 0.040, l + Vec3::Z * 0.020, l + Vec3::Z * 0.024, l + Vec3::Z * 0.045], 18, kind::GLOSS, |_| Vec3::Y, |t| Vec2::splat(if t < 0.2 { 0.010 } else if t < 0.7 { 0.013 } else { 0.017 }), |t, _| if t < 0.6 { SUN } else { INK });
    s.ball(l + Vec3::Z * 0.044, Vec3::new(0.0135, 0.0135, 0.004), 1.0, 16, kind::GLOW, |_| Vec3::new(3.0, 2.8, 2.4));
    // the regulator: a round box before the mouth, its purge button, and the tee the bubbles leave by
    let m = mouth + Vec3::Z * 0.034;
    let mut box_ = Shape::default();
    let v = Vec2::new;
    box_.lathe(&[v(0.0, -0.020), v(0.018, -0.020), v(0.028, -0.016), v(0.034, -0.008), v(0.0355, 0.002), v(0.0355, 0.0055)], 48, kind::GLOSS, |_, _| INK * 1.6);
    // a knurled ring holds the cover
    box_.lathe(&[v(0.0355, 0.0050), v(0.0368, 0.0058), v(0.0372, 0.0080), v(0.0368, 0.0102), v(0.0350, 0.0115), v(0.0315, 0.0117), v(0.0305, 0.0105)], 96, kind::METAL, |_, a| Vec3::splat(if (a * 24.0).sin() > 0.0 { 0.20 } else { 0.09 }));
    // the purge cover: soft, dished, with slits round a button
    box_.lathe(&[v(0.0308, 0.0095), v(0.0290, 0.0125), v(0.0265, 0.0140), v(0.0235, 0.0142), v(0.0205, 0.0132), v(0.0170, 0.0128), v(0.0140, 0.0136), v(0.0122, 0.0152), v(0.0095, 0.0166), v(0.0050, 0.0174), v(0.0, 0.0176)], 96, kind::RUBBER, |y, a| if (0.0127..0.0134).contains(&y) && (a * 6.0).sin() > 0.35 { INK } else { PINK });
    s.add(&box_, m, Quat::from_rotation_x(std::f32::consts::FRAC_PI_2));
    // the fitting of the hose
    s.sweep(&[-0.030, -0.040, -0.041, -0.049, -0.050, -0.058].map(|x| m + Vec3::new(x, 0.002, 0.0)), 18, kind::METAL, |_| Vec3::Y, |t| Vec2::splat(if (0.3..0.7).contains(&t) { 0.0100 } else { 0.0078 }), |_, _| Vec3::splat(0.24));
    s.ball(mouth + Vec3::Z * 0.008, Vec3::new(0.022, 0.011, 0.018), 0.8, 18, kind::RUBBER, |_| INK);
    s.sweep(&curve(&[m + Vec3::new(-0.044, -0.033, -0.022), m + Vec3::new(0.0, -0.032, -0.011), m + Vec3::new(0.044, -0.033, -0.022)], 12), 12, kind::RUBBER, |_| Vec3::Y, |_| Vec2::new(0.010, 0.008), |_, _| INK);
    s
}

const TAU_: f32 = std::f32::consts::TAU;

/// Turns the normals of the corners `from..` away from `middle`, all of them or none.
fn fix_way(s: &mut Shape, from: usize, middle: Vec3) {
    let out: f32 = s.corners[from..].iter().map(|c| Vec3::from(c.normal).dot((Vec3::from(c.at) - middle).normalize_or_zero())).sum();
    if out < 0.0 {
        for c in &mut s.corners[from..] {
            c.normal = c.normal.map(|x| -x);
        }
    }
}

/// Tank, valve, jacket and its plate. The origin is on the back between the shoulder blades, +z into it.
fn pack() -> Shape {
    let mut s = Shape::default();
    let mut tank = Shape::default();
    let r = 0.086;
    let mut line = vec![Vec2::new(0.0, -0.335)];
    line.extend((0..=8).map(|k| { let a = k as f32 / 8.0 * 1.571; Vec2::new(r - 0.03 + 0.03 * a.sin(), -0.305 - 0.03 * a.cos()) }));
    line.push(Vec2::new(r, 0.0));
    line.extend((0..=12).map(|k| { let a = k as f32 / 12.0 * 1.45; Vec2::new(r * a.cos().max(0.18), 0.165 + 0.075 * a.sin()) }));
    line.push(Vec2::new(0.017, 0.262));
    line.push(Vec2::new(0.0, 0.263));
    tank.lathe(&line, 40, kind::GLOSS, |y, _| if y < -0.270 { INK } else if (-0.02..0.035).contains(&y) || (-0.20..-0.165).contains(&y) { INK * 1.5 } else if y > 0.10 { Vec3::splat(0.80) } else { SUN });
    // the valve: a post, a knob to each side, the first stage
    tank.lathe(&[Vec2::new(0.0, 0.255), Vec2::new(0.015, 0.256), Vec2::new(0.015, 0.292), Vec2::new(0.0, 0.294)], 16, kind::METAL, |_, _| Vec3::splat(0.75));
    tank.sweep(&[Vec3::new(-0.052, 0.275, 0.0), Vec3::new(-0.034, 0.275, 0.0), Vec3::new(-0.033, 0.275, 0.0), Vec3::new(0.030, 0.275, 0.0)], 14, kind::METAL, |_| Vec3::Y, |t| Vec2::splat(if t < 0.5 { 0.016 } else { 0.009 }), |t, _| if t < 0.5 { INK } else { Vec3::splat(0.7) });
    tank.ball(Vec3::new(0.0, 0.275, 0.032), Vec3::new(0.024, 0.020, 0.024), 0.7, 18, kind::METAL, |_| Vec3::splat(0.8));
    s.add(&tank, Vec3::new(0.0, -0.06, -0.125), Quat::IDENTITY);
    // the plate against the back
    s.ball(Vec3::new(0.0, -0.11, -0.012), Vec3::new(0.125, 0.225, 0.017), 0.45, 32, kind::RUBBER, |u| if u.y.abs() > 0.88 { LIME } else { INK * 1.5 });
    // the wing: a tube of air round the tank, fuller below
    let wing: Vec<Vec3> = (0..=40).map(|k| { let a = (k as f32 / 40.0 * 2.0 - 1.0) * 2.75; Vec3::new(0.128 * a.sin() * (1.0 + 0.1 * a.cos()), -0.115 - 0.235 * -a.cos() * -1.0, -0.055) }).collect();
    s.sweep(&wing, 18, kind::RUBBER, |_| Vec3::Z, |t| { let m = 1.0 - (t * 2.0 - 1.0).abs(); let puff = 0.75 + 0.25 * ease(0.0, 0.2, m); Vec2::new(0.052, 0.034) * puff }, |t, a| if a.sin() < -0.35 && a.sin() > -0.60 { PINK } else if (t * 11.0).fract() < 0.03 { INK * 3.0 } else { INK * 1.3 });
    s
}

/// The shoe of a fin, seen from the ankle.
fn pocket() -> Shape {
    let mut s = Shape::default();
    let line = curve(&[Vec3::new(0.0, -0.030, -0.066), Vec3::new(0.0, -0.030, -0.045), Vec3::new(0.0, -0.034, 0.0), Vec3::new(0.0, -0.043, 0.06), Vec3::new(0.0, -0.050, 0.12), Vec3::new(0.0, -0.053, 0.17)], 24);
    s.sweep(&line, 28, kind::RUBBER, |_| Vec3::Y, |t| Vec2::new(0.018 + 0.026 * ease(0.0, 0.14, t) + 0.013 * ease(0.3, 0.75, t), 0.016 + 0.030 * ease(0.0, 0.14, t) - 0.012 * ease(0.35, 0.7, t) - 0.018 * ease(0.7, 1.0, t)), |t, a| if t > 0.50 && a.sin() > 0.1 && (t * 12.0).fract() < 0.30 { SUN } else { INK * 1.4 });
    // the boot up the ankle
    s.sweep(&[Vec3::new(0.0, -0.02, -0.010), Vec3::new(0.0, 0.03, -0.008), Vec3::new(0.0, 0.085, -0.006), Vec3::new(0.0, 0.10, -0.006)], 24, kind::RUBBER, |_| Vec3::Z, |t| Vec2::new(0.040, 0.048) * (1.0 - 0.06 * t), |t, _| if t > 0.8 { LIME } else { INK * 1.6 });
    s
}

/// The harpoon gun, 1.1 m long: a tube, a grip, two rubbers, a reel of line.
fn gun() -> Shape {
    let mut s = Shape::default();
    let z = |v: &[f32]| v.iter().map(|z| Vec3::new(0.0, 0.0, *z)).collect::<Vec<_>>();
    // the butt, the tube, the muzzle
    s.sweep(&z(&[-0.26, -0.25, -0.20, -0.10, -0.06, 0.70, 0.71, 0.76, 0.78]), 18, kind::METAL, |_| Vec3::Y, |t| if t < 0.3 { Vec2::new(0.017, 0.024) } else if t < 0.7 { Vec2::splat(0.0145) } else { Vec2::new(0.020, 0.022) }, |t, _| if t < 0.45 { INK * 2.0 } else if t > 0.70 { PINK } else { Vec3::new(0.03, 0.05, 0.10) });
    // a rail for the spear
    s.sweep(&z(&[-0.06, 0.0, 0.70, 0.75]).iter().map(|p| *p + Vec3::Y * 0.020).collect::<Vec<_>>(), 8, kind::GLOSS, |_| Vec3::Y, |_| Vec2::new(0.006, 0.008), |_, _| LIME);
    // grip, guard and trigger
    s.sweep(&curve(&[Vec3::new(0.0, -0.005, -0.025), Vec3::new(0.0, -0.05, -0.040), Vec3::new(0.0, -0.105, -0.058)], 12), 16, kind::RUBBER, |_| Vec3::Z, |t| Vec2::new(0.0145, 0.021 - 0.004 * (t * 9.0).sin().abs()), |_, _| PINK * 0.8);
    s.sweep(&curve(&[Vec3::new(0.0, -0.012, 0.045), Vec3::new(0.0, -0.050, 0.040), Vec3::new(0.0, -0.062, 0.0), Vec3::new(0.0, -0.060, -0.030)], 16), 8, kind::METAL, |_| Vec3::X, |_| Vec2::new(0.0035, 0.007), |_, _| INK * 2.0);
    s.sweep(&curve(&[Vec3::new(0.0, -0.012, 0.010), Vec3::new(0.0, -0.028, 0.014), Vec3::new(0.0, -0.045, 0.008)], 8), 8, kind::METAL, |_| Vec3::X, |_| Vec2::new(0.003, 0.004), |_, _| Vec3::splat(0.7));
    // the fore grip and the reel under it
    s.ball(Vec3::new(0.0, -0.018, 0.30), Vec3::new(0.021, 0.020, 0.085), 0.7, 20, kind::RUBBER, |_| INK * 1.5);
    let mut reel = Shape::default();
    reel.lathe(&[Vec2::new(0.0, -0.024), Vec2::new(0.038, -0.024), Vec2::new(0.038, -0.018), Vec2::new(0.028, -0.017), Vec2::new(0.031, 0.0), Vec2::new(0.028, 0.017), Vec2::new(0.038, 0.018), Vec2::new(0.038, 0.024), Vec2::new(0.0, 0.024)], 28, kind::GLOSS, |y, a| if y.abs() < 0.0175 { LIME } else if (a * 3.0).sin() > 0.6 { INK } else { SKY });
    s.add(&reel, Vec3::new(0.0, -0.062, 0.145), Quat::from_rotation_z(std::f32::consts::FRAC_PI_2));
    // the rubbers, drawn back from the muzzle to the notch
    for x in [-1.0f32, 1.0] {
        s.sweep(&curve(&[Vec3::new(x * 0.016, 0.010, 0.745), Vec3::new(x * 0.024, 0.022, 0.55), Vec3::new(x * 0.020, 0.034, 0.25), Vec3::new(x * 0.003, 0.040, 0.06)], 16), 10, kind::RUBBER, |_| Vec3::Y, |_| Vec2::splat(0.0078), |_, _| SUN);
    }
    s
}

/// The spear, its tip at +z, 1.15 m long. The origin is its middle.
fn spear() -> Shape {
    let mut s = Shape::default();
    let steel = Vec3::new(0.80, 0.83, 0.86);
    s.sweep(&[-0.575, -0.57, 0.48, 0.50, 0.56, 0.575].map(|z| Vec3::Z * z), 10, kind::METAL, |_| Vec3::Y, |t| Vec2::splat(if t > 0.95 { 0.0004 } else if t > 0.5 && t < 0.7 { 0.0055 } else { 0.0036 }), |_, _| steel);
    for x in [-1.0f32, 1.0] {
        // barbs that open behind the point
        s.sweep(&[Vec3::new(0.0, x * 0.003, 0.535), Vec3::new(0.0, x * 0.012, 0.47), Vec3::new(0.0, x * 0.020, 0.43)], 6, kind::METAL, |_| Vec3::X, |t| Vec2::new(0.0022 * (1.0 - 0.8 * t), 0.004 * (1.0 - 0.6 * t)), |_, _| steel);
    }
    s
}
