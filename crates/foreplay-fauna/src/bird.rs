//! Birds: one body plan, from a hummingbird to a condor.
//!
//! At rest a bird is drawn gliding: neck out, wings spread, legs straight down.
//! From there it folds its wings into a Z against its sides, bends its neck
//! and stands on legs that bend at the ankle, which is where people think the
//! knee is. Flight feathers sit on the hand and forearm, one bone each, and
//! fan and close with the wing.

use crate::coat::{Spot, noise, smooth};
use crate::creature::{Act, Creature, Look, Sight, cone, plain, raise};
use crate::feather::{Feather, Tract};
use crate::flesh::{Net, field, lie, slope};
use crate::gait::{Effort, Pose};
use crate::plan::{Bone, Flesh, bone, dice, mirror};
use bevy_math::{Mat3, Quat, Vec3, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// Bones of a bird. The trunk and head are numbered as in every animal.
pub(crate) const JAW: usize = 6;
pub(crate) const WINGS: [usize; 2] = [9, 12];
pub(crate) const LEGS: [usize; 2] = [15, 19];
const MORE: usize = 23;
/// Length of a bone that only carries a patch of skin.
const PATCH: f32 = 0.02;

/// Shoulder, hip and tail of the drawn bird.
pub(crate) const SHOULDER: f32 = 0.24;
const STERN: f32 = -0.30;

/// A slice of beak: along it, up, and half its height; and how narrow it is.
type Slice = [f32; 4];

pub(crate) struct Sheet {
    pub name: &'static str,
    pub eye: AnimalEye,
    /// Metres from the shoulder to the root of the tail, and kilograms.
    pub trunk: f32,
    pub mass: f32,
    /// Length of the neck, how many bones move it, radius at both ends.
    pub neck: (f32, usize, [f32; 2]),
    /// Neck and head up from the level, standing and flying, from the
    /// shoulders up; the last is the head.
    pub stand: &'static [f32],
    pub fly: &'static [f32],
    /// Radius of the skull, and the beak from its root: upper, lower.
    pub skull: f32,
    pub upper: &'static [Slice],
    pub lower: &'static [Slice],
    pub eye_radius: f32,
    /// Forward, up, how far it shows, and the skin round it.
    pub eye_at: [f32; 3],
    pub ring: Vec3,
    /// Upper arm, forearm, hand.
    pub arm: [f32; 3],
    /// How many hand and forearm feathers; the longest of each.
    pub quills: ([usize; 2], [f32; 2]),
    /// 0 a round slotted wing, 1 a pointed one.
    pub tip: f32,
    pub slot: f32,
    /// Pairs, longest, share of that for the outermost, half width.
    pub tail: (usize, f32, f32, f32),
    /// Thigh, shin, foot, middle toe.
    pub leg: [f32; 4],
    pub feet: Feet,
    /// Trunk up from the level when it stands.
    pub pitch: f32,
    /// Length of a body feather, in metres, by place; 0 where it is bare.
    pub cover: fn(&Look) -> f32,
    pub paint: fn(&Look) -> Spot,
    pub dye: fn(&Feather, f32, f32) -> (Vec3, f32),
    /// Beats a second, and how far the wing goes up and down, in radians.
    pub beat: [f32; 2],
    /// Legs trail behind in flight, or are drawn up.
    pub trail: bool,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Feet {
    /// Three toes ahead, one behind.
    Three,
    /// Two and two.
    Pairs,
    Web,
}

fn turn_y(a: f32) -> Quat {
    Quat::from_rotation_y(a)
}

/// Out to the side and back by `a` from there, in the plane of the wing.
fn wingward(a: f32) -> Vec3 {
    vec3(a.cos(), 0.0, -a.sin())
}

/// How far back the arm bones point when the wing is spread.
const SPREAD: [f32; 3] = [0.30, -0.22, 0.12];
/// And folded.
const FOLDED: [f32; 3] = [1.72, -1.36, 1.62];

/// A fair curve through all these points, in steps of about `step`.
fn fair(line: &[[f32; 4]], step: f32) -> Vec<[f32; 4]> {
    let mut out = Vec::new();
    let last = line.len() - 1;
    for i in 0..last {
        let [a, b, c, d] = [i.saturating_sub(1), i, i + 1, (i + 2).min(last)].map(|i| line[i]);
        let n = (((c[0] - b[0]).hypot(c[1] - b[1])) / step).ceil().max(1.0);
        for j in 0..n as usize {
            let t = j as f32 / n;
            out.push([0, 1, 2, 3].map(|k| {
                let (p, q) = ((c[k] - a[k]) * 0.5, (d[k] - b[k]) * 0.5);
                let (t2, t3) = (t * t, t * t * t);
                b[k] * (2.0 * t3 - 3.0 * t2 + 1.0)
                    + p * (t3 - 2.0 * t2 + t)
                    + c[k] * (3.0 * t2 - 2.0 * t3)
                    + q * (t3 - t2)
            }));
        }
    }
    out.push(line[last]);
    out
}

/// One smooth skin through an outline: along, up, half height, half width.
fn loft(line: &[[f32; 4]], step: f32, owner: impl Fn(f32) -> usize) -> Vec<Flesh> {
    fair(line, step)
        .windows(2)
        .map(|w| {
            let at = |c: [f32; 4]| vec3(0.0, c[1], c[0]);
            let wide = w[0][3] / w[0][2];
            cone(
                owner(w[0][0]),
                at(w[0]),
                at(w[1]),
                [w[0][2], w[1][2]],
                wide,
                0.002,
            )
        })
        .collect()
}

struct Drawn<'a> {
    s: &'a Sheet,
    /// Drawn over real.
    k: f32,
    girth: f32,
    seed: u64,
    bones: Vec<Bone>,
    /// Neck bones from the shoulders up.
    chain: Vec<usize>,
    /// Bones that carry the small feathers of the wings.
    patches: Vec<usize>,
}

impl Drawn<'_> {
    fn add(&mut self, id: usize, parent: Option<usize>, head: Vec3, tail: Vec3) {
        if self.bones.len() <= id {
            let none = Bone {
                parent: None,
                head: Vec3::ZERO,
                tail: Vec3::Z,
            };
            self.bones.resize(id + 1, none);
        }
        self.bones[id] = Bone { parent, head, tail };
    }

    fn joints(&mut self) {
        use crate::plan::bone::{CHEST, EAR_R, HEAD, LOIN, NAPE, NECK, PELVIS, TAIL};
        let (s, k, g) = (self.s, self.k, self.girth);
        self.add(LOIN, None, Vec3::ZERO, vec3(0.0, 0.0, 0.08));
        self.add(
            CHEST,
            Some(LOIN),
            vec3(0.0, 0.0, 0.08),
            vec3(0.0, 0.0, SHOULDER),
        );
        self.add(PELVIS, Some(LOIN), Vec3::ZERO, vec3(0.0, 0.0, STERN));
        let stern = vec3(0.0, 0.10 * g, STERN);
        self.add(TAIL, Some(PELVIS), stern, stern - Vec3::Z * 0.07);
        // The neck goes straight out; poses bend it.
        let (long, count, _) = s.neck;
        let step = long * k / count as f32;
        let from = vec3(0.0, 0.25 * g, SHOULDER + 0.02);
        self.chain = (0..count)
            .map(|i| match i {
                0 => NECK,
                _ if i == count - 1 => NAPE,
                _ => MORE + i - 1,
            })
            .collect();
        let mut parent = CHEST;
        for (i, &id) in self.chain.clone().iter().enumerate() {
            let a = from + Vec3::Z * step * i as f32;
            self.add(id, Some(parent), a, a + Vec3::Z * step);
            parent = id;
        }
        let poll = from + Vec3::Z * long * k;
        let r = s.skull * k;
        let bill = s.upper[s.upper.len() - 1][0] * k;
        self.add(
            HEAD,
            Some(NAPE),
            poll,
            poll + vec3(0.0, 0.0, 1.7 * r + bill),
        );
        let hinge = poll + vec3(0.0, -0.35 * r, 0.9 * r);
        let end = s.lower[s.lower.len() - 1][0] * k;
        self.add(JAW, Some(HEAD), hinge, hinge + Vec3::Z * (0.8 * r + end));
        self.add(EAR_R, Some(HEAD), poll, poll + Vec3::Y * 0.01);
        for (side, &wing) in WINGS.iter().enumerate() {
            let x = |v: Vec3| if side == 0 { v } else { mirror(v) };
            let mut at = vec3(0.72 * g, 0.42 * g, SHOULDER - 0.04);
            let mut parent = CHEST;
            for j in 0..3 {
                let to = at + wingward(SPREAD[j]) * s.arm[j] * k;
                self.add(wing + j, Some(parent), x(at), x(to));
                (at, parent) = (to, wing + j);
            }
            let mut at = vec3(0.48 * g, -0.15 * g, -0.06);
            let mut parent = PELVIS;
            for j in 0..4 {
                let long = s.leg[j] * k;
                let way = if j == 3 { Vec3::Z } else { Vec3::NEG_Y };
                let to = at + way * long;
                self.add(LEGS[side] + j, Some(parent), x(at), x(to));
                (at, parent) = (to, LEGS[side] + j);
            }
        }
    }

    fn flesh(&self) -> Vec<Flesh> {
        use crate::plan::bone::{CHEST, HEAD, LOIN, NECK, PELVIS, TAIL};
        let (s, k, g) = (self.s, self.k, self.girth);
        let (_, count, [thick, thin]) = s.neck;
        let poll = self.bones[HEAD].head;
        let r = s.skull * k;
        let neck = self.bones[NECK].head;
        // The outline of the living bird, plumage and all, from the tail to
        // the brow: along, up, half its height and half its width.
        let f = 1.16 * g;
        let mut line: Vec<[f32; 4]> = [
            [STERN - 0.07, 0.16, 0.12, 0.16],
            [STERN, 0.12, 0.34, 0.38],
            [-0.20, 0.04, 0.66, 0.66],
            [-0.09, -0.05, 0.92, 0.88],
            [0.03, -0.11, 1.05, 0.98],
            [0.13, -0.09, 1.04, 0.98],
        ]
        .map(|[z, y, h, w]| [z, y * f, h * f, w * f])
        .to_vec();
        for i in 0..=count {
            let t = i as f32 / count as f32;
            let r = (thick + (thin - thick) * t.powf(0.6)) * k;
            line.push([
                neck.z + 0.02 + (poll.z - neck.z - 0.02) * t,
                neck.y,
                r,
                r * 0.96,
            ]);
        }
        line.push([poll.z + 0.35 * r, poll.y + 0.10 * r, r, 0.92 * r]);
        line.push([poll.z + 0.80 * r, poll.y + 0.04 * r, 0.92 * r, 0.86 * r]);
        line.push([poll.z + 1.20 * r, poll.y, 0.70 * r, 0.68 * r]);
        let owner = |z: f32| match z {
            z if z < STERN - 0.01 => TAIL,
            z if z < -0.13 => PELVIS,
            z if z < 0.04 => LOIN,
            z if z < neck.z => CHEST,
            z if z >= poll.z => HEAD,
            _ => self
                .chain
                .iter()
                .copied()
                .rfind(|&id| self.bones[id].head.z <= z)
                .unwrap_or(NECK),
        };
        let mut all = loft(&line, 0.008, owner);
        for (id, slices) in [(HEAD, s.upper), (JAW, s.lower)] {
            let line: Vec<[f32; 4]> = slices
                .iter()
                .map(|c| [1.45 * r + c[0] * k, c[1] * k, c[2] * k, c[3]])
                .collect();
            for w in fair(&line, 0.004).windows(2) {
                let place = |c: [f32; 4]| poll + vec3(0.0, c[1], c[0]);
                all.push(cone(
                    id,
                    place(w[0]),
                    place(w[1]),
                    [w[0][2], w[1][2]],
                    w[0][3],
                    0.0015,
                ));
            }
        }
        for side in 0..2 {
            let flip = |f: Flesh| {
                let x = |v: Vec3| if side == 0 { v } else { mirror(v) };
                Flesh {
                    a: x(f.a),
                    b: x(f.b),
                    ..f
                }
            };
            let part = |base: [usize; 2], j: usize| {
                let b = self.bones[base[0] + j];
                (base[side] + j, b.head, b.tail)
            };
            let arm = s.arm[1] * k;
            for (j, r) in [[0.150, 0.095], [0.100, 0.060], [0.058, 0.030]]
                .iter()
                .enumerate()
            {
                let (id, a, b) = part(WINGS, j);
                all.push(flip(cone(id, a, b, [r[0] * arm, r[1] * arm], 1.0, 0.012)));
            }
            // The fold of skin before the elbow.
            let (id, a, _) = part(WINGS, 0);
            let (_, e, w) = part(WINGS, 1);
            let web = 0.030 * arm;
            let (a, w) = (a.lerp(e, 0.25) + Vec3::Z * 0.05 * arm, e.lerp(w, 0.8));
            all.push(flip(cone(
                id,
                a,
                e.lerp(w, 0.2) + Vec3::Z * 0.12 * arm,
                [web; 2],
                1.0,
                0.02,
            )));
            let [thigh, shin, foot, toe] = s.leg.map(|l| l * k);
            let (id, a, b) = part(LEGS, 0);
            all.push(flip(cone(id, a, b, [0.42 * g, 0.30 * g], 0.8, 0.03)));
            let (id, a, b) = part(LEGS, 1);
            let calf = (0.30 * g).min(0.30 * shin);
            all.push(flip(cone(
                id,
                a,
                a.lerp(b, 0.55),
                [calf, 0.45 * calf],
                0.85,
                0.02,
            )));
            let bony = (0.10 * thigh).max(0.045 * foot).min(0.035)
                * if s.feet == Feet::Web { 0.62 } else { 1.0 };
            all.push(flip(cone(
                id,
                a.lerp(b, 0.5),
                b,
                [0.45 * calf, bony * 1.25],
                0.9,
                0.01,
            )));
            let (id, a, b) = part(LEGS, 2);
            all.push(flip(cone(
                id,
                a,
                a.lerp(b, 0.12),
                [bony * 1.45, bony],
                0.9,
                0.01,
            )));
            all.push(flip(cone(id, a, b, [bony, bony], 0.9, 0.01)));
            // Toes: which way, how long.
            let toes: &[(f32, f32)] = match s.feet {
                Feet::Three => &[(0.0, 1.0), (0.55, 0.78), (-0.55, 0.76), (PI, 0.45)],
                Feet::Web => &[(0.0, 1.0), (0.50, 0.90), (-0.50, 0.86), (PI, 0.22)],
                Feet::Pairs => &[
                    (-0.18, 1.0),
                    (0.32, 0.80),
                    (PI - 0.25, 0.85),
                    (PI + 0.30, 0.62),
                ],
            };
            let (id, a, _) = part(LEGS, 3);
            let fat = bony * 0.72;
            let ends: Vec<Vec3> = toes
                .iter()
                .map(|t| {
                    a + vec3(t.0.sin(), 0.0, t.0.cos()) * toe * t.1 + Vec3::Y * (0.6 * fat - bony)
                })
                .collect();
            let a = a + Vec3::Y * (fat - bony);
            for e in &ends {
                for i in 0..3 {
                    let [p, q] = [i, i + 1].map(|i| a.lerp(*e, i as f32 / 3.0));
                    all.push(flip(cone(id, p, q, [fat, fat * 0.72], 1.0, 0.3 * fat)));
                }
                // The claw.
                let out = (*e - a).normalize();
                let c = *e + out * fat * 1.6 + Vec3::NEG_Y * 0.3 * fat;
                all.push(flip(cone(
                    id,
                    *e + Vec3::Y * 0.1 * fat,
                    c,
                    [fat * 0.5, fat * 0.15],
                    1.0,
                    0.0,
                )));
            }
            if s.feet == Feet::Web {
                for i in 1..9 {
                    let t = i as f32 / 10.0;
                    for other in [1, 2] {
                        let (p, q) = (a.lerp(ends[0], t), a.lerp(ends[other], t));
                        all.push(flip(cone(id, p, q, [fat * 0.35; 2], 1.0, fat * 0.4)));
                    }
                }
            }
        }
        all
    }

    fn sights(&self, flesh: &[Flesh]) -> Vec<Sight> {
        let (s, k) = (self.s, self.k);
        let skull: Vec<Flesh> = flesh
            .iter()
            .filter(|f| f.bone == bone::HEAD)
            .copied()
            .collect();
        let r = s.skull * k;
        let from = self.bones[bone::HEAD].head + vec3(0.0, s.eye_at[1] * r, s.eye_at[0] * r);
        let gaze = vec3(1.0, 0.08, 0.30).normalize();
        let ball = s.eye_radius * k;
        let at = crate::muscle::surface(&skull, from, gaze) - gaze * 0.62 * ball;
        let one = |at: Vec3, gaze: Vec3| Sight {
            who: s.eye,
            bone: bone::HEAD,
            at,
            gaze,
            radius: ball,
            open: s.eye_at[2],
            ring: s.ring,
        };
        vec![one(at, gaze), one(mirror(at), mirror(gaze))]
    }

    /// The flight feathers with the rows over and under them, each on a bone
    /// of its own.
    fn quills(&mut self) -> Vec<Feather> {
        let (s, k) = (self.s, self.k);
        let ([hands, arms], [far, near]) = s.quills;
        let (far, near) = (far * k, near * k);
        let mut all = Vec::new();
        for side in 0..2 {
            let x = |v: Vec3| if side == 0 { v } else { mirror(v) };
            let front = if side == 0 { 1.0 } else { -1.0 };
            let base = WINGS[0];
            for i in 0..hands + arms {
                let hand = i < hands;
                // 0 at the wrist: out along the hand, or in along the arm.
                let t = if hand {
                    (i as f32 + 0.5) / hands as f32
                } else {
                    ((i - hands) as f32 + 0.5) / arms as f32
                };
                let (id, root, a, long) = if hand {
                    let b = self.bones[base + 2];
                    let a = 1.45 - (1.45 - 0.24) * t.powf(1.15);
                    // Longest at the tip in a pointed wing, short of it in a
                    // round one.
                    let round = 0.80 + 0.20 * (t / 0.72 * FRAC_PI_2).sin();
                    let sharp = near / far + (1.0 - near / far) * t.powf(0.8);
                    let long = far * (round + (sharp - round) * s.tip);
                    (base + 2, b.head.lerp(b.tail, t * 0.96), a, long)
                } else {
                    // The innermost ones sit on the upper arm.
                    let (wrist, elbow, top) = (
                        self.bones[base + 1].tail,
                        self.bones[base + 1].head,
                        self.bones[base].head,
                    );
                    let long = near * (1.0 - 0.12 * t);
                    let a = 1.45 + 0.16 * t;
                    if t < 0.78 {
                        (base + 1, wrist.lerp(elbow, t / 0.78), a, long)
                    } else {
                        (base, elbow.lerp(top, (t - 0.78) / 0.22 * 0.75), a, long)
                    }
                };
                let along = wingward(a);
                let own = self.bones.len();
                let carrier = id - base + WINGS[side];
                self.add(own, Some(carrier), x(root), x(root + along * long));
                let gap = if hand {
                    s.arm[2] / hands as f32
                } else {
                    (s.arm[1] + 0.75 * s.arm[0]) / arms as f32
                } * k;
                let half = (gap * 1.15).max(long * if hand { 0.070 } else { 0.10 });
                let outer = if hand { t } else { 0.0 };
                let base = Feather {
                    tract: if hand {
                        Tract::Primary
                    } else {
                        Tract::Secondary
                    },
                    id: if hand { i } else { i - hands },
                    root: x(root - Vec3::Y * 0.004),
                    along: x(along),
                    up: Vec3::Y,
                    long,
                    half,
                    lead: 1.0 - 0.45 * smooth(-0.3, 1.0, outer),
                    front,
                    bend: [0.05, if hand { 0.05 + 0.05 * t } else { 0.10 }],
                    tip: if hand { 0.24 - 0.08 * s.tip } else { 0.16 },
                    slot: s.slot * smooth(0.25, 0.6, outer),
                    both: true,
                    bones: [own as u8, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                    dye: s.dye,
                    seed: self.seed ^ (side as u64) << 9,
                };
                all.push(base);
                // Rows over and under, shorter and shorter towards the front.
                let chord = near;
                let rows = [
                    (0.50, 0.0),
                    (0.34, 0.035),
                    (0.24, 0.085),
                    (0.18, 0.13),
                    (0.14, 0.17),
                ];
                for (row, &(share, ahead)) in rows.iter().enumerate() {
                    for half_step in 0..if row < 1 { 1 } else { 2 } {
                        let shift = wingward(if hand { 0.12 } else { -0.2 }) * gap * 0.5;
                        let lift = 0.004 + 0.0035 * row as f32;
                        let ahead =
                            Vec3::Z * ahead * chord * if hand { 1.0 - 0.55 * t } else { 1.0 };
                        let root = root + shift * half_step as f32 + ahead + Vec3::Y * lift;
                        let long = (share * chord).min(0.62 * long);
                        let one = Feather {
                            tract: Tract::Covert(row as u8),
                            id: i,
                            root: x(root),
                            long,
                            half: half.min(long * 0.24).max(gap * 0.62),
                            lead: 0.9,
                            bend: [0.012, 0.06],
                            tip: 0.30,
                            slot: 0.0,
                            both: false,
                            ..base
                        };
                        all.push(one);
                        if row < 4 {
                            all.push(Feather {
                                tract: Tract::Under(row as u8),
                                root: x(root - Vec3::Y * (lift * 2.0 + 0.010)),
                                bend: [-0.06, 0.06],
                                up: Vec3::NEG_Y,
                                front: -front,
                                ..one
                            });
                        }
                    }
                }
            }
            // The small feathers of the front edge hang on patches of skin,
            // which turn with the flight feathers.
            for j in 0..3 {
                let b = self.bones[base + j];
                for t in [0.15, 0.5, 0.85] {
                    let at = b.head.lerp(b.tail, t);
                    let own = self.bones.len();
                    self.add(
                        own,
                        Some(WINGS[side] + j),
                        x(at),
                        x(at + wingward(1.5) * PATCH),
                    );
                    self.patches.push(own);
                }
            }
        }
        all
    }

    fn tail(&mut self) -> Vec<Feather> {
        let (pairs, long, outer, half) = self.s.tail;
        let (long, half) = (long * self.k, half * self.k);
        let from = self.bones[bone::TAIL];
        let mut all = Vec::new();
        for side in [1.0f32, -1.0] {
            for i in 0..pairs {
                let t = i as f32 / (pairs - 1).max(1) as f32;
                let a = 0.03 + 0.42 * t;
                let along = vec3(side * a.sin(), 0.02, -a.cos());
                let root =
                    from.tail + vec3(side * (0.15 + 0.6 * t) * half, 0.004 - 0.0035 * t, 0.03);
                let own = self.bones.len();
                self.add(own, Some(bone::TAIL), root, root + along * long);
                let long = long * (1.0 + (outer - 1.0) * t.powf(0.8));
                let base = Feather {
                    tract: Tract::Tail,
                    id: i,
                    root,
                    along,
                    up: Vec3::Y,
                    long,
                    half,
                    lead: 1.0 - 0.35 * t,
                    front: side,
                    bend: [0.03, 0.0],
                    tip: 0.16,
                    slot: 0.0,
                    both: true,
                    bones: [own as u8, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                    dye: self.s.dye,
                    seed: self.seed ^ 0x7a,
                };
                all.push(base);
                for (row, share) in [0.5f32, 0.34].into_iter().enumerate() {
                    let cover = (share * long).min(0.26);
                    for up in [1.0f32, -1.0] {
                        all.push(Feather {
                            front: side * up,
                            tract: Tract::TailCovert,
                            root: root
                                + vec3(
                                    0.0,
                                    up * (0.006 + 0.004 * row as f32),
                                    0.03 + 0.03 * row as f32,
                                ),
                            up: Vec3::Y * up,
                            long: cover,
                            half: half.max(0.02) * 1.1,
                            lead: 1.0,
                            bend: [if up > 0.0 { 0.01 } else { -0.03 }, 0.0],
                            tip: 0.35,
                            both: false,
                            ..base
                        });
                    }
                }
            }
        }
        all
    }
}

/// Contour feathers in the skin, each over the one behind it.
fn contour(bird: &Creature, s: &Sheet, k: f32, patches: &[usize]) -> Vec<Feather> {
    let (points, faces) = Net::sample(&bird.flesh, &[], 0.010).skin();
    let mut taken: std::collections::HashMap<[i32; 3], Vec<(Vec3, f32)>> = Default::default();
    let cell = 0.03;
    let key = |p: Vec3| (p / cell).floor().as_ivec3().to_array();
    let mut all = Vec::new();
    let mut roll = 0u64;
    let off = |f: &Flesh, q: Vec3| {
        let line = f.b - f.a;
        let t = ((q - f.a).dot(line) / line.length_squared().max(1e-9)).clamp(0.0, 1.0);
        q.distance(f.a + line * t) - f.ra - (f.rb - f.ra) * t
    };
    let wing = |on: usize| WINGS.iter().any(|&w| (w..w + 3).contains(&on));
    let mut dice = || {
        roll += 1;
        dice(bird.seed + 11, roll)
    };
    for t in faces.chunks(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| points[i as usize]);
        let area = (b - a).cross(c - a).length() * 0.5;
        let middle = (a + b + c) / 3.0;
        let look = |q: Vec3, n: Vec3| {
            let on = bird
                .flesh
                .iter()
                .min_by(|a, b| off(a, q).total_cmp(&off(b, q)))
                .map_or(0, |f| f.bone);
            Look {
                q,
                n,
                on,
                seed: bird.seed,
            }
        };
        let here = look(middle, Vec3::Y);
        // The rows of coverts leave only the front edge of a wing to these.
        let winged = wing(here.on);
        let long = (s.cover)(&here) * k * if winged { 0.40 } else { 1.0 };
        if long <= 0.0 {
            continue;
        }
        let gap = (long * 0.24).max(0.0065);
        let tries = area / (gap * gap) * 2.6;
        for _ in 0..(tries + dice()) as usize {
            let (mut u, mut w) = (dice(), dice());
            if u + w > 1.0 {
                (u, w) = (1.0 - u, 1.0 - w);
            }
            let p = a + (b - a) * u + (c - a) * w;
            let at = key(p);
            let reach = (gap / cell).ceil() as i32;
            let mut free = true;
            'near: for dx in -reach..=reach {
                for dy in -reach..=reach {
                    for dz in -reach..=reach {
                        let k = [at[0] + dx, at[1] + dy, at[2] + dz];
                        for (q, g) in taken.get(&k).into_iter().flatten() {
                            if q.distance(p) < gap.min(*g) {
                                free = false;
                                break 'near;
                            }
                        }
                    }
                }
            }
            if !free {
                continue;
            }
            taken.entry(at).or_default().push((p, gap));
            let n = slope(&bird.flesh, p).normalize_or(Vec3::Y);
            let v = bird.dress(p, n);
            let on = v.bones[0] as usize;
            // Back over the trunk, down the legs, out along the arms.
            let way = if LEGS.iter().any(|&l| (l..l + 4).contains(&on)) {
                vec3(0.0, -1.0, -0.25)
            } else {
                vec3(0.0, -0.12, -1.0)
            };
            let along = lie(way + (vec3(dice(), dice(), dice()) - 0.5) * 0.07, n);
            let long = long * (0.92 + 0.16 * dice());
            // Combed down: the tip follows the skin, a hair above the next.
            let along = (along + n * 0.03).normalize();
            let off = field(&bird.flesh, p + along * long) / long;
            let sag = if winged {
                0.02
            } else {
                (off - 0.045).clamp(-0.25, 0.45)
            };
            let near = |&&id: &&usize| bird.bones[id].head.distance_squared(p);
            let quill = patches.iter().min_by(|a, b| near(a).total_cmp(&near(b)));
            let (bones, weights) = match quill.filter(|_| winged) {
                Some(&id) => ([id as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
                None => (v.bones, v.weights),
            };
            let tract = match winged {
                true if n.y < 0.0 => Tract::Under(4),
                true => Tract::Covert(5),
                false => Tract::Body,
            };
            all.push(Feather {
                tract,
                id: all.len(),
                root: p - n * 0.002,
                along,
                up: n,
                long,
                half: long * 0.27,
                lead: 1.0,
                front: 1.0,
                bend: [sag, 0.0],
                tip: 0.60,
                slot: 0.0,
                both: false,
                bones,
                weights,
                dye: s.dye,
                seed: bird.seed,
            });
        }
    }
    all
}

/// Build the bird.
pub(crate) fn hatch(
    s: &'static Sheet,
    moves: fn(&Creature, Act, f32) -> Pose,
    seed: u64,
) -> Creature {
    let k = 0.54 / s.trunk;
    let size = 1.0 / k;
    // As wide as its weight makes it.
    let girth = (s.mass / 1050.0 * k.powi(3) * 0.80 / (4.19 * 0.34)).sqrt();
    let mut d = Drawn {
        s,
        k,
        girth,
        seed,
        bones: Vec::new(),
        chain: Vec::new(),
        patches: Vec::new(),
    };
    d.joints();
    d.bones.truncate(MORE + s.neck.1.saturating_sub(2));
    let flesh = d.flesh();
    let sights = d.sights(&flesh);
    let mut feathers = d.quills();
    feathers.extend(d.tail());
    let patches = std::mem::take(&mut d.patches);
    // Open nostrils at the root of the beak.
    let mut hollows = Vec::new();
    let beak: Vec<Flesh> = flesh
        .iter()
        .filter(|f| f.bone == bone::HEAD)
        .copied()
        .collect();
    let [_, second, ..] = *s.upper else {
        unreachable!("a beak has at least two slices")
    };
    let poll = d.bones[bone::HEAD].head;
    let root = poll + vec3(0.0, second[1] * k, (1.45 * s.skull + 0.55 * second[0]) * k);
    let wide = 0.24 * second[2] * k;
    let hole = crate::muscle::surface(&beak, root, vec3(1.0, 0.45, 0.0).normalize());
    for x in [1.0f32, -1.0] {
        let at = |z: f32| vec3(hole.x * x, hole.y, hole.z + z * wide);
        hollows.push(cone(
            bone::HEAD,
            at(-1.0),
            at(1.0),
            [wide * 0.7, wide],
            1.0,
            0.002,
        ));
    }
    let mut bird = Creature {
        name: s.name,
        seed,
        size,
        mass: s.mass,
        bones: d.bones,
        flesh,
        hollows,
        sights,
        paint: s.paint,
        feathers,
        extra: plain,
        bony: Vec::new(),
        meat: Vec::new(),
        bulk: Vec::new(),
        guts: Vec::new(),
        moves,
        shut: Vec::new(),
    };
    bird.shut = shut(&bird.bones, s, k, girth);
    let body = contour(&bird, s, k, &patches);
    bird.feathers.extend(body);
    crate::bird_inside::fill(&mut bird, s, girth);
    bird
}

/// Where every wing feather lies when the wing is shut, against the trunk: a
/// smooth shell over the bird's side, that narrows to the wing tip.
fn shut(bones: &[Bone], s: &Sheet, k: f32, girth: f32) -> Vec<Option<(Quat, Vec3)>> {
    let mut all = vec![None; bones.len()];
    let g = 1.16 * girth;
    let ([hands, arms], [far, _]) = s.quills;
    let arm = s.arm[1] * k;
    let front = SHOULDER - 0.01;
    let end = 0.16 * arm + far * k;
    // `a` from the wrist back, `h` from the lower edge -1 to the upper 1.
    let shell = |a: f32, h: f32| {
        let t = (a / end).clamp(0.0, 1.0);
        let wide = g * (1.10 - 0.10 * smooth(0.12, 0.0, t) - 0.90 * smooth(0.28, 1.0, t));
        let high = g * (0.84 * (0.60 + 0.40 * smooth(0.0, 0.20, t)) - 0.68 * smooth(0.25, 1.0, t));
        let mid = g * (0.06 + 0.10 * t);
        let turn = h * 1.22;
        vec3(
            wide * turn.cos().powf(0.8),
            mid + high * turn.sin(),
            front - a,
        )
    };
    for side in 0..2 {
        let base = WINGS[side];
        let mut i = 0;
        for id in MORE..bones.len() {
            let b = bones[id];
            let long = b.tail.distance(b.head);
            if !b.parent.is_some_and(|p| (base..base + 3).contains(&p)) || long < PATCH * 1.5 {
                continue;
            }
            let (h, a) = if i < hands {
                let t = (i as f32 + 0.5) / hands as f32;
                (-0.42 - 0.50 * t, 0.10 + 0.70 * t)
            } else {
                let t = ((i - hands) as f32 + 0.5) / arms as f32;
                (-0.36 + 1.28 * t, 0.12 + 0.75 * t)
            };
            // The lowest feather is the innermost.
            let deep = if i < hands {
                hands - i
            } else {
                hands + i - hands
            };
            let deep = if i < hands {
                -(i as f32)
            } else {
                deep as f32 - hands as f32
            };
            let (root, tip) = (shell(a * arm, h), shell(a * arm + long, h));
            let half = shell(a * arm + 0.5 * long, h);
            let e = 0.02;
            let up = (shell(a * arm + 0.5 * long, h + e) - shell(a * arm + 0.5 * long, h - e))
                .cross(half - root)
                .normalize();
            let up = if up.x < 0.0 { -up } else { up };
            // Straight to the tip, plus what the shaft bends down on the way.
            let way = lie(tip + up * 0.05 * long - root, up);
            let way = (way + up * 0.05).normalize();
            let up = lie(up, way);
            let at = root + up * 0.0007 * deep;
            let x = |v: Vec3| if side == 0 { v } else { mirror(v) };
            let (way, up, at) = (x(way), x(up), x(at));
            let from = (b.tail - b.head).normalize();
            let frame = |w: Vec3, u: Vec3| Quat::from_mat3(&Mat3::from_cols(w.cross(u), u, w));
            let turn = frame(way, up) * frame(from, lie(Vec3::Y, from)).inverse();
            all[id] = Some((turn, at));
            i += 1;
        }
    }
    all
}

/// What a wing is doing: closed 0..1, up, wrist up, and twisted nose up.
#[derive(Clone, Copy)]
struct Wing {
    fold: f32,
    up: f32,
    wrist: f32,
    twist: f32,
    /// Forward and back in its own plane.
    sweep: f32,
}

/// Every joint of a bird in this act.
pub(crate) fn pose(bird: &Creature, s: &Sheet, act: Act, time: f32) -> Pose {
    use crate::plan::bone::{CHEST, EAR_R, HEAD, LOIN, PELVIS, TAIL};
    let k = 1.0 / bird.size;
    let b = &bird.bones;
    let mut out = vec![(Quat::IDENTITY, Vec3::ZERO); b.len()];
    let air = !matches!(act, Act::Rest | Act::Go);
    let phase = time * s.beat[0];
    let beat = (phase * TAU).sin();
    let pitch = match act {
        Act::Rest | Act::Go => s.pitch,
        Act::Hover => 0.85,
        _ => 0.02,
    };
    let wing = match act {
        Act::Rest | Act::Go => Wing {
            fold: 1.0,
            up: 0.0,
            wrist: 0.0,
            twist: 0.0,
            sweep: 0.0,
        },
        Act::Glide => Wing {
            fold: 0.0,
            up: 0.10 + 0.02 * (time * 0.9).sin(),
            wrist: 0.06,
            twist: 0.0,
            sweep: 0.0,
        },
        // Down on a spread wing, up on a half closed one, the hand behind.
        Act::Rush => Wing {
            fold: 0.34 * (phase * TAU).cos().max(0.0).powf(0.8),
            up: 0.12 + s.beat[1] * beat,
            wrist: -0.42 * s.beat[1] * (phase * TAU).cos(),
            twist: -0.22 * (phase * TAU).cos(),
            sweep: 0.10 * beat,
        },
        // Back and forth, and over on its back in between.
        Act::Hover => Wing {
            fold: 0.0,
            up: s.beat[1] * beat,
            wrist: -0.15 * (phase * TAU).cos(),
            twist: 0.75 * (phase * TAU).cos(),
            sweep: 0.0,
        },
    };
    // The body answers the wings.
    let heave = if act == Act::Rush {
        -0.05 * s.beat[1] * beat
    } else {
        0.0
    };
    let step = if act == Act::Go { time * 1.6 } else { 0.0 };
    let trunk = raise(pitch) * Quat::from_rotation_z(0.03 * (step * TAU).sin());

    let [_, shin, foot, _] = s.leg.map(|l| l * k);
    let hip = b[LEGS[0]].head;
    // Standing height from bent legs.
    let bony = b[LEGS[0] + 2].tail.y - b[LEGS[0] + 3].head.y + 0.010;
    let thigh = b[LEGS[0]].head.distance(b[LEGS[0]].tail);
    let knee_way = |lift: f32| (trunk * vec3(0.0, -0.62, 0.78 + lift)).normalize();
    let stand = (shin + foot) * 0.90 - (knee_way(0.0) * thigh).y - (trunk * hip).y + bony;
    let middle = if air {
        vec3(0.0, 1.1 + heave, 0.0)
    } else {
        vec3(
            0.0,
            stand - 0.012 * (2.0 * step * TAU).cos().abs() * f32::from(act == Act::Go),
            0.0,
        )
    };
    out[LOIN] = (trunk, middle);
    let follow = |out: &[(Quat, Vec3)], id: usize| {
        let p = b[id].parent.unwrap_or(LOIN);
        out[p].1 + out[p].0 * (b[id].head - b[p].head)
    };
    for id in [CHEST, PELVIS] {
        out[id] = (trunk, follow(&out, id));
    }
    let steer = if act == Act::Rest {
        0.04 * (time * 0.7).sin()
    } else {
        0.0
    };
    let tail = trunk * raise(steer - if act == Act::Hover { 0.35 } else { 0.0 });
    out[TAIL] = (tail, follow(&out, TAIL));

    // Neck and head, each bone to its own angle.
    let chain: Vec<usize> = {
        let mut c = vec![HEAD];
        while let Some(p) = b[c[c.len() - 1]].parent.filter(|&p| p != CHEST) {
            c.push(p);
        }
        c.reverse();
        c
    };
    let line = if air { s.fly } else { s.stand };
    let look = if air {
        0.0
    } else {
        0.35 * smooth(0.2, 0.8, (time * 0.8).sin())
    };
    let bobbing = if act == Act::Go {
        // Hold-and-thrust head-bob: quick forward thrust followed by a
        // flattened stabilization plateau per footstep (C1, periodic).
        let u = (2.0 * step).rem_euclid(1.0);
        let wave = if u < 0.38 {
            -1.0 + 2.0 * smooth(0.0, 0.38, u)
        } else if u < 0.82 {
            1.0
        } else {
            1.0 - 2.0 * smooth(0.82, 1.0, u)
        };
        0.10 * wave
    } else {
        0.0
    };
    for (i, &id) in chain.iter().enumerate() {
        let f = i as f32 / (chain.len() - 1) as f32 * (line.len() - 1) as f32;
        let j = (f as usize).min(line.len() - 2);
        let a = line[j] + (line[j + 1] - line[j]) * (f - j as f32);
        let a = if id == HEAD {
            line[line.len() - 1]
        } else {
            a + bobbing * (1.0 - 2.0 * f32::from(i % 2 == 0))
        };
        let turn = turn_y(look * i as f32 / chain.len() as f32) * raise(a);
        out[id] = (turn, follow(&out, id));
    }
    out[JAW] = (out[HEAD].0, follow(&out, JAW));
    out[EAR_R] = (out[HEAD].0, follow(&out, EAR_R));

    for (side, x) in [1.0f32, -1.0].into_iter().enumerate() {
        let w = wing;
        let base = WINGS[side];
        let f = w.fold;
        // Folded, the plane of the wing hangs down the side of the body.
        let up = w.up - 1.28 * smooth(0.45, 1.0, f);
        let lift = |a: f32| trunk * Quat::from_rotation_z(x * a) * raise(w.twist);
        let plane = [lift(up), lift(up - 0.25 * w.wrist), lift(up + w.wrist)];
        let part = [f, f, f.powf(1.1)];
        for j in 0..3 {
            let a = (FOLDED[j] - SPREAD[j]) * part[j] - w.sweep;
            out[base + j] = (plane[j] * turn_y(x * a), follow(&out, base + j));
            if j == 0 {
                // Shut, the arm lies in under the plumage.
                let tuck = 0.030 * smooth(0.55, 1.0, f);
                out[base].1 -= trunk * Vec3::X * x * tuck;
            }
        }
        let mut row = 0.0;
        for id in 0..b.len() {
            let Some(p) = b[id]
                .parent
                .filter(|&p| id >= MORE && (base..base + 3).contains(&p))
            else {
                continue;
            };
            let way = b[id].tail - b[id].head;
            let rest = (-way.z).atan2(way.x * x);
            let j = p - base;
            // Closed, they all point back along the body.
            let carried = rest - w.sweep * 0.7
                + (if j == 2 { 0.5 } else { 0.12 }) * (FOLDED[j] - SPREAD[j]) * f.min(0.45);
            let a = carried + (1.62 - 0.02 * f32::from(j == 2) - carried) * smooth(0.35, 1.0, f);
            // Hand feathers slide in under those of the arm.
            let hand = j == 2;
            let patch = way.length() < PATCH * 1.5;
            let order = if patch {
                6.0
            } else if hand {
                -row
            } else {
                row
            };
            let deep =
                plane[j] * Vec3::Y * f * (0.0011 * order + if hand { -0.004 } else { 0.004 });
            row = if hand && row > 30.0 { 0.0 } else { row + 1.0 };
            let open = (plane[j] * turn_y(x * (a - rest)), follow(&out, id) + deep);
            out[id] = match bird.shut.get(id).copied().flatten() {
                Some((turn, at)) => {
                    let t = smooth(0.55, 1.0, f);
                    let (turn, at) = (trunk * turn, middle + trunk * at);
                    (open.0.slerp(turn, t), open.1.lerp(at, t))
                }
                None => open,
            };
        }

        // Legs.
        let base = LEGS[side];
        out[base].1 = follow(&out, base);
        if air {
            let [a, c, d] = if s.trail {
                [
                    vec3(0.0, -0.75, 0.5),
                    vec3(0.0, -0.22, -1.0),
                    vec3(0.0, -0.02, -1.0),
                ]
            } else {
                [
                    vec3(0.0, -0.45, 0.9),
                    vec3(0.0, -0.35, -0.95),
                    vec3(0.0, 0.10, 1.0),
                ]
            };
            for (j, way) in [a, c, d].into_iter().enumerate() {
                out[base + j].1 = follow(&out, base + j);
                let to = Quat::from_rotation_arc(Vec3::NEG_Y, trunk * way.normalize());
                out[base + j].0 = to;
            }
            out[base + 3] = (
                out[base + 2].0 * raise(if s.trail { -1.4 } else { -0.8 }),
                follow(&out, base + 3),
            );
        } else {
            let part = (step + side as f32 * 0.5).rem_euclid(1.0);
            let go = f32::from(act == Act::Go);
            let stride = 0.42 * (shin + foot) * go;
            // Six tenths of the step on the ground.
            let (z, rise) = if part < 0.6 {
                (stride * (0.5 - part / 0.6), 0.0)
            } else {
                let t = (part - 0.6) / 0.4;
                (stride * (t - 0.5), (t * PI).sin() * 0.30 * foot * go)
            };
            let way = knee_way(0.25 * z / (shin + foot));
            out[base].0 = Quat::from_rotation_arc(Vec3::NEG_Y, way);
            out[base + 1].1 = follow(&out, base + 1);
            let knee = out[base + 1].1;
            let under = (trunk * hip).z * 0.0 + 0.05;
            let goal = vec3(knee.x * 0.92, bony + rise, under + z);
            let d = goal - knee;
            let long = d
                .length()
                .clamp((shin - foot).abs() * 1.02, (shin + foot) * 0.998);
            let d = d.normalize();
            // The ankle bends backwards.
            let cos =
                ((shin * shin + long * long - foot * foot) / (2.0 * shin * long)).clamp(-1.0, 1.0);
            let back = lie(Vec3::NEG_Z, d);
            let way = d * cos + back * (1.0 - cos * cos).sqrt();
            out[base + 1].0 = Quat::from_rotation_arc(Vec3::NEG_Y, way);
            let ankle = knee + way * shin;
            out[base + 2] = (
                Quat::from_rotation_arc(Vec3::NEG_Y, (knee + d * long - ankle).normalize()),
                follow(&out, base + 2),
            );
            let curl = if part < 0.6 {
                0.0
            } else {
                -0.9 * ((part - 0.6) / 0.4 * PI).sin() * go
            };
            out[base + 3] = (raise(curl), follow(&out, base + 3));
        }
    }
    let fan = match act {
        Act::Hover => 1.25,
        Act::Glide => 0.95,
        Act::Rush => 0.55,
        _ => 0.12,
    };
    for id in MORE..b.len() {
        if b[id].parent == Some(TAIL) {
            let way = b[id].tail - b[id].head;
            let a = way.x.atan2(-way.z);
            out[id] = (tail * turn_y(a * (1.0 - fan)), follow(&out, id));
        }
    }
    let work = match act {
        Act::Rush | Act::Hover => [0.5 + 0.5 * (phase * TAU).cos().min(0.0).abs(), 0.6],
        Act::Glide => [0.35, 0.1],
        _ => [0.05, 0.05],
    };
    Pose {
        joints: out,
        stream: Vec3::ZERO,
        effort: Effort {
            hold: [work[0], work[0], 0.3, 0.3],
            swing: [work[1], work[1], 0.1, 0.1],
            back: 0.2,
            neck: 0.3,
        },
    }
}

/// Fine grain in a colour, so that no patch is flat.
pub(crate) fn mottled(c: Vec3, l: &Look, rough: f32) -> Spot {
    Spot {
        colour: c * (1.0 + 0.16 * noise(l.q * 60.0, l.seed) + 0.10 * noise(l.q * 190.0, l.seed)),
        hair: 0.0,
        rough,
    }
}

/// How far ahead of the skull's middle, and up, in metres of the drawn bird.
pub(crate) fn from_poll(l: &Look, s: &Sheet) -> [f32; 2] {
    let k = 0.54 / s.trunk;
    let poll = SHOULDER + 0.02 + s.neck.0 * k;
    [(l.q.z - poll) / k, (l.q.y) / k]
}
