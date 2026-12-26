//! Muscles that shorten, thicken and tense as an animal moves.
//!
//! The rules are those of Genny's muscles (`foreplay_people::muscles`): a
//! muscle keeps its volume, so what it loses in length it gains in thickness;
//! a tense one draws up and grows rounder; and bone does not give way, so it
//! grows outward and shows on the skin.
//!
//! Every four-legged animal has the same muscles on the same bones. They are
//! listed once, by where each one starts and ends, and laid under the skin of
//! the animal at hand.

use crate::flesh::{Around, Vertex, field, lie, slope};
use crate::gait::Pose;
use crate::plan::{Bone, Flesh, Plan, bone};
use foreplay_eyes::AnimalEye;
use bevy_math::{Vec3, vec3};
use std::f32::consts::{PI, TAU};

/// Share of a muscle's length that is red; the rest is tendon.
const BELLY: f32 = 0.62;
/// Tendon stretch at full effort, share of the whole length.
const TENDON_GIVE: f32 = 0.035;
/// How much rounder a belly gets at full effort, beyond keeping its volume.
const ROUNDING: f32 = 0.16;
const NODES: usize = 11;
const ROUND: usize = 18;
const LONG: usize = 34;

/// A point of a middle line, and there: along, outward and to the side.
fn frame(line: &[(Vec3, Vec3)], u: f32) -> (Vec3, [Vec3; 3]) {
    let last = (NODES - 1) as f32;
    let node = |f: f32| {
        let k = (f as usize).min(NODES - 2);
        let t = f - k as f32;
        let (a, b) = (line[k], line[k + 1]);
        (a.0.lerp(b.0, t), a.1.lerp(b.1, t))
    };
    let f = u * last;
    let (c, out) = node(f);
    let along = (node((f + 0.5).min(last)).0 - node((f - 0.5).max(0.0)).0).normalize_or(Vec3::Y);
    let out = lie(out, along);
    (c, [along, out, along.cross(out)])
}

/// A bone, seen from one side of the animal.
#[derive(Clone, Copy)]
pub(crate) enum On {
    Trunk(usize),
    Blade,
    Upper,
    Lower,
    Cannon,
    Foot,
}

/// What a muscle works for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Job {
    /// Carries the weight and pushes off.
    Hold,
    /// Swings the leg forward and folds it.
    Swing,
    /// Bends and stiffens the back.
    Back,
    /// Carries the head.
    Neck,
}

/// Where a muscle holds on: how far along which bone, and on which side of it
/// (outward, up, ahead).
pub(crate) type Hold = (On, f32, [f32; 3]);

/// Name, job, front leg or hind, radius in hip heights, how many times wider
/// than round, and the holds.
pub(crate) type Line = (&'static str, Job, bool, f32, f32, &'static [Hold]);

use Job::{Back, Neck, Swing};
use On::{Blade, Cannon, Foot, Lower, Trunk, Upper};
use bone::{CHEST, HEAD, LOIN, NAPE, NECK, PELVIS};

#[rustfmt::skip]
const MUSCLES: &[Line] = &[
    // Deep ones first: they show where nothing lies over them.
    ("serratus ventralis, chest", Job::Hold, true, 0.030, 3.2, &[(Blade, 0.10, [1.0, 0.0, 0.0]), (Trunk(CHEST), 0.35, [1.0, -0.4, 0.0]), (Trunk(CHEST), 0.10, [1.0, -0.9, 0.0])]),
    ("serratus ventralis, neck", Neck, true, 0.030, 2.4, &[(Trunk(NECK), 0.70, [1.0, 0.0, 0.0]), (Trunk(NECK), 0.10, [1.0, 0.1, 0.0]), (Blade, 0.12, [1.0, 0.0, 0.4])]),
    ("scalenus", Neck, true, 0.022, 1.3, &[(Trunk(NECK), 0.50, [1.0, -0.5, 0.0]), (Trunk(CHEST), 0.95, [1.0, -0.6, 0.0])]),
    ("semimembranosus", Job::Hold, false, 0.048, 1.2, &[(Trunk(PELVIS), 0.96, [0.3, -0.1, -1.0]), (Upper, 0.60, [0.1, 0.0, -1.0]), (Upper, 0.95, [-0.4, 0.0, -0.8])]),
    ("gracilis", Job::Hold, false, 0.026, 2.4, &[(Trunk(PELVIS), 0.75, [0.25, -1.0, 0.0]), (Upper, 0.60, [-1.0, 0.0, -0.2]), (Lower, 0.15, [-1.0, 0.0, 0.2])]),
    ("sartorius", Swing, false, 0.018, 1.6, &[(Trunk(LOIN), 0.05, [0.7, -0.6, 0.0]), (Upper, 0.55, [-0.7, 0.0, 1.0]), (Lower, 0.08, [-0.8, 0.0, 0.7])]),
    // Shoulder and arm.
    ("trapezius", Job::Hold, true, 0.020, 3.2, &[(Trunk(CHEST), 0.05, [0.3, 1.0, 0.0]), (Blade, 0.30, [1.0, 0.2, 0.0])]),
    ("trapezius, neck", Neck, true, 0.018, 3.4, &[(Trunk(NECK), 0.75, [0.5, 1.0, 0.0]), (Trunk(NECK), 0.20, [0.9, 0.7, 0.0]), (Blade, 0.38, [1.0, 0.0, 0.3])]),
    ("supraspinatus", Job::Hold, true, 0.036, 1.1, &[(Blade, 0.08, [1.0, 0.0, 0.7]), (Blade, 0.95, [0.9, 0.0, 0.9])]),
    ("infraspinatus", Job::Hold, true, 0.038, 1.2, &[(Blade, 0.08, [1.0, 0.0, -0.6]), (Upper, 0.12, [1.0, 0.0, -0.1])]),
    ("deltoid", Swing, true, 0.030, 1.3, &[(Blade, 0.45, [1.0, 0.0, -0.4]), (Upper, 0.45, [1.0, 0.0, 0.3])]),
    ("triceps, long head", Job::Hold, true, 0.062, 1.5, &[(Blade, 0.35, [0.7, 0.0, -1.0]), (Upper, 0.45, [0.8, 0.0, -1.0]), (Lower, 0.0, [0.2, 0.0, -1.0])]),
    ("triceps, lateral head", Job::Hold, true, 0.042, 1.3, &[(Upper, 0.20, [1.0, 0.0, 0.0]), (Upper, 0.65, [1.0, 0.0, -0.5]), (Lower, 0.02, [0.5, 0.0, -1.0])]),
    ("biceps brachii", Swing, true, 0.036, 1.0, &[(Blade, 0.95, [0.4, 0.0, 1.0]), (Upper, 0.55, [0.4, 0.0, 1.0]), (Lower, 0.14, [0.2, 0.0, 1.0])]),
    ("brachialis", Swing, true, 0.026, 1.0, &[(Upper, 0.15, [1.0, 0.0, -0.3]), (Upper, 0.70, [1.0, 0.0, 0.5]), (Lower, 0.12, [0.3, 0.0, 1.0])]),
    ("brachiocephalicus", Swing, true, 0.034, 1.9, &[(Upper, 0.55, [0.7, 0.0, 1.0]), (Trunk(CHEST), 1.0, [1.0, -0.3, 0.3]), (Trunk(NECK), 0.60, [1.0, -0.2, 0.0]), (Trunk(NAPE), 0.90, [1.0, 0.1, 0.0])]),
    ("pectoralis", Job::Hold, true, 0.050, 1.5, &[(Trunk(CHEST), 0.85, [0.25, -1.0, 0.7]), (Upper, 0.60, [0.1, 0.0, 1.0])]),
    ("pectoralis, deep", Job::Hold, true, 0.040, 1.9, &[(Trunk(CHEST), 0.05, [0.3, -1.0, 0.0]), (Trunk(CHEST), 0.55, [0.35, -1.0, 0.0]), (Upper, 0.25, [-0.2, 0.0, 1.0])]),
    ("latissimus dorsi", Job::Hold, true, 0.028, 4.2, &[(Trunk(LOIN), 0.45, [1.0, 0.8, 0.0]), (Trunk(CHEST), 0.25, [1.0, 0.1, 0.0]), (Upper, 0.35, [0.6, 0.0, -1.0])]),
    ("extensor carpi radialis", Swing, true, 0.028, 1.0, &[(Upper, 0.85, [0.7, 0.0, 1.0]), (Lower, 0.35, [0.5, 0.0, 1.0]), (Cannon, 0.10, [0.0, 0.0, 1.0])]),
    ("digital extensor, front", Swing, true, 0.019, 1.0, &[(Lower, 0.02, [1.0, 0.0, 0.3]), (Lower, 0.45, [1.0, 0.0, 0.4]), (Cannon, 0.20, [0.7, 0.0, 0.8]), (Foot, 0.15, [0.0, 0.3, 1.0])]),
    ("ulnaris lateralis", Job::Hold, true, 0.021, 1.1, &[(Upper, 0.95, [1.0, 0.0, -0.6]), (Lower, 0.40, [1.0, 0.0, -0.5]), (Cannon, 0.02, [0.5, 0.0, -1.0])]),
    ("flexor carpi radialis", Job::Hold, true, 0.020, 1.1, &[(Upper, 0.97, [-1.0, 0.0, -0.4]), (Lower, 0.40, [-1.0, 0.0, -0.4]), (Cannon, 0.05, [-0.5, 0.0, -1.0])]),
    ("digital flexors, front", Job::Hold, true, 0.025, 1.1, &[(Upper, 0.98, [0.2, 0.0, -1.0]), (Lower, 0.35, [0.3, 0.0, -1.0]), (Cannon, 0.30, [0.0, 0.0, -1.0]), (Foot, 0.10, [0.0, -0.3, -1.0])]),
    // Neck, head and trunk.
    ("splenius", Neck, true, 0.040, 2.2, &[(Trunk(CHEST), 0.75, [0.6, 1.0, 0.0]), (Trunk(NECK), 0.60, [1.0, 0.8, 0.0]), (Trunk(NAPE), 0.95, [1.0, 0.9, 0.0])]),
    ("sternocephalicus", Neck, true, 0.025, 1.1, &[(Trunk(CHEST), 1.0, [0.35, -1.0, 0.6]), (Trunk(NECK), 0.60, [0.6, -1.0, 0.4]), (Trunk(NAPE), 0.90, [0.8, -0.8, 0.4])]),
    ("masseter", Neck, true, 0.034, 1.7, &[(Trunk(HEAD), 0.18, [0.75, -1.0, 0.0]), (Trunk(HEAD), 0.40, [1.0, -0.2, 0.0])]),
    ("temporalis", Neck, true, 0.018, 1.5, &[(Trunk(HEAD), 0.0, [0.6, 1.0, 0.0]), (Trunk(HEAD), 0.16, [1.0, 0.35, 0.0])]),
    ("levator of the upper lip", Neck, true, 0.011, 1.3, &[(Trunk(HEAD), 0.48, [1.0, 0.7, 0.0]), (Trunk(HEAD), 0.90, [0.5, 1.0, 0.0])]),
    ("levator of nose and lip", Neck, true, 0.010, 2.2, &[(Trunk(HEAD), 0.36, [0.8, 1.0, 0.0]), (Trunk(HEAD), 0.62, [1.0, 0.55, 0.0]), (Trunk(HEAD), 0.86, [1.0, 0.10, 0.0])]),
    ("zygomaticus", Neck, true, 0.009, 1.8, &[(Trunk(HEAD), 0.40, [1.0, -0.15, 0.0]), (Trunk(HEAD), 0.78, [1.0, -0.40, 0.0])]),
    ("depressor of the lower lip", Neck, true, 0.009, 1.5, &[(Trunk(HEAD), 0.52, [0.7, -1.0, 0.0]), (Trunk(HEAD), 0.90, [0.7, -1.0, 0.0])]),
    ("buccinator", Neck, true, 0.014, 1.8, &[(Trunk(HEAD), 0.50, [1.0, -0.4, 0.0]), (Trunk(HEAD), 0.86, [1.0, -0.2, 0.0])]),
    ("longissimus dorsi", Back, false, 0.046, 1.6, &[(Trunk(PELVIS), 0.30, [0.45, 1.0, 0.0]), (Trunk(LOIN), 0.50, [0.45, 1.0, 0.0]), (Trunk(CHEST), 0.45, [0.4, 1.0, 0.0])]),
    ("external oblique", Back, false, 0.024, 6.0, &[(Trunk(CHEST), 0.30, [1.0, -0.5, 0.0]), (Trunk(LOIN), 0.50, [1.0, -0.4, 0.0]), (Trunk(LOIN), 0.02, [1.0, -0.4, 0.0])]),
    ("rectus abdominis", Back, false, 0.026, 3.0, &[(Trunk(CHEST), 0.55, [0.25, -1.0, 0.0]), (Trunk(LOIN), 0.30, [0.25, -1.0, 0.0]), (Trunk(PELVIS), 0.25, [0.35, -1.0, 0.0])]),
    // Haunch and thigh.
    ("gluteus medius", Job::Hold, false, 0.062, 1.8, &[(Trunk(LOIN), 0.15, [0.6, 1.0, 0.0]), (Trunk(PELVIS), 0.35, [0.8, 1.0, 0.0]), (Upper, 0.08, [1.0, 0.4, -0.2])]),
    ("tensor fasciae latae", Swing, false, 0.038, 1.7, &[(Trunk(PELVIS), 0.0, [1.0, 0.4, 0.0]), (Upper, 0.55, [1.0, 0.0, 0.8]), (Lower, 0.02, [0.6, 0.0, 1.0])]),
    ("biceps femoris", Job::Hold, false, 0.058, 1.8, &[(Trunk(PELVIS), 0.80, [0.9, 0.5, -0.4]), (Upper, 0.55, [1.0, 0.0, -0.8]), (Lower, 0.18, [1.0, 0.0, -0.1])]),
    ("semitendinosus", Job::Hold, false, 0.044, 1.2, &[(Trunk(PELVIS), 0.98, [0.5, 0.2, -1.0]), (Upper, 0.70, [0.6, 0.0, -1.0]), (Lower, 0.28, [0.4, 0.0, -1.0])]),
    ("quadriceps", Job::Hold, false, 0.055, 1.5, &[(Upper, 0.10, [0.7, 0.0, 1.0]), (Upper, 0.60, [0.7, 0.0, 1.0]), (Lower, 0.06, [0.1, 0.0, 1.0])]),
    ("gastrocnemius", Job::Hold, false, 0.036, 1.1, &[(Upper, 0.85, [0.6, 0.0, -1.0]), (Lower, 0.35, [0.4, 0.0, -1.0]), (Cannon, 0.0, [0.0, 0.0, -1.0])]),
    ("long digital extensor", Swing, false, 0.030, 1.0, &[(Lower, 0.06, [0.7, 0.0, 1.0]), (Lower, 0.45, [0.7, 0.0, 1.0]), (Cannon, 0.10, [0.2, 0.0, 1.0]), (Foot, 0.15, [0.0, 0.3, 1.0])]),
    ("deep digital flexor", Job::Hold, false, 0.026, 1.1, &[(Lower, 0.18, [1.0, 0.0, -0.4]), (Lower, 0.60, [0.8, 0.0, -0.8]), (Cannon, 0.35, [0.0, 0.0, -1.0]), (Foot, 0.10, [0.0, -0.3, -1.0])]),
];

/// One muscle on one side of one animal.
#[derive(Clone, Debug)]
pub struct Muscle {
    pub name: &'static str,
    pub job: Job,
    /// The leg it belongs to, as in [`Plan::legs`].
    pub leg: usize,
    /// Its middle line at rest, from origin to insertion.
    line: Vec<Node>,
    /// Metres along the line at rest.
    pub length: f32,
    /// Radius of the belly at rest.
    pub radius: f32,
    /// How many times wider than round it lies.
    wide: f32,
    /// Its skin at rest, ring by ring, each point from the middle line: along
    /// it, outward, and to the side.
    rings: Vec<Vec3>,
}

#[derive(Clone, Copy, Debug)]
struct Node {
    at: Vec3,
    /// Outward through the skin.
    out: Vec3,
    /// The two holds it lies between, and how far along from the first.
    bones: [usize; 2],
    holds: [Vec3; 2],
    share: f32,
}

/// What a muscle is doing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct State {
    /// Length now over length at rest.
    pub stretch: f32,
    /// 0 slack .. 1 all it has.
    pub effort: f32,
    /// Thickness of the belly now over its thickness at rest.
    pub thickness: f32,
}

/// The muscles under one point of the skin: which, and how much belly.
pub(crate) type Column = [(u16, f32); 4];

/// Full in the middle, nothing where it turns to tendon.
fn swell(u: f32) -> f32 {
    (PI * ((u - 0.5) / 0.86 + 0.5).clamp(0.0, 1.0))
        .sin()
        .max(0.0)
        .powf(0.8)
}

/// From inside the flesh outwards, to where the skin is.
pub(crate) fn surface(flesh: &[Flesh], from: Vec3, way: Vec3) -> Vec3 {
    let mut p = from;
    // Steps of two millimetres would carry a mouse's bones out of its skin.
    let step = (-0.1 * field(flesh, from)).clamp(0.00005, 0.002);
    for _ in 0..60 {
        let d = field(flesh, p);
        if d > -0.25 * step {
            break;
        }
        p += way * (-d).max(step);
    }
    p
}

impl Node {
    fn posed(&self, bones: &[Vec3], pose: &Pose) -> (Vec3, Vec3) {
        // It spans from hold to hold, whatever the bones between them do.
        let [a, b] = [0, 1].map(|i| {
            let (turn, start) = pose.joints[self.bones[i]];
            start + turn * (self.holds[i] - bones[self.bones[i]])
        });
        let [p, q] = self.bones.map(|b| pose.joints[b].0);
        let turn = p.slerp(q, self.share);
        let off = self.at - self.holds[0].lerp(self.holds[1], self.share);
        (a.lerp(b, self.share) + turn * off, turn * self.out)
    }
}

impl Plan {
    /// Every muscle, laid under the skin of this animal.
    pub fn muscles(&self) -> Vec<Muscle> {
        let croc = crate::croc_body::who(self).is_some();
        let list = if croc { crate::croc_body::MUSCLES } else { MUSCLES };
        crate::flesh::each(list.len() * 2, |i| {
            let (name, job, front, radius, wide, holds) = list[i / 2];
            // Hunters bite with a temporal muscle that covers the skull.
            let bite = match (self.paws, name) {
                (Some(_), "temporalis") => 2.4,
                (Some(_), "masseter") => 1.4,
                _ => 1.0,
            };
            // A hippopotamus is thick with them, most of all at the jaw.
            let bite = match (self.sight == AnimalEye::Hippo, name) {
                (true, "temporalis" | "masseter") => 2.6,
                (true, _) => 1.4,
                _ => bite,
            };
            let leg = i % 2 + if front { 0 } else { 2 };
            self.lay(name, job, leg, [radius * bite * self.hip, wide], holds)
        })
    }

    fn lay(
        &self,
        name: &'static str,
        job: Job,
        leg: usize,
        [radius, wide]: [f32; 2],
        holds: &[Hold],
    ) -> Muscle {
        let s = if leg.is_multiple_of(2) { 1.0 } else { -1.0 };
        let l = self.legs[leg];
        let skull = self.on(HEAD);
        // On the head the neck behind the jaw is in nobody's way.
        let own = holds.iter().all(|h| matches!(h.0, Trunk(HEAD)));
        let flesh = if own { &skull } else { &self.flesh };
        let ends: Vec<(usize, Vec3)> = holds
            .iter()
            .map(|&(on, t, way)| {
                let id = match on {
                    Trunk(id) => id,
                    Blade => l.blade.unwrap_or(CHEST),
                    Upper => l.upper,
                    Lower => l.lower,
                    Cannon => l.cannon,
                    Foot => l.foot,
                };
                let Bone { head, tail, .. } = self.bones[id];
                // On the head, up is out of the face, however low it hangs.
                let (up, ahead) = if id == HEAD {
                    let along = (tail - head).normalize();
                    (vec3(0.0, along.z, -along.y), along)
                } else {
                    (Vec3::Y, Vec3::Z)
                };
                let way = (Vec3::X * way[0] * s + up * way[1] + ahead * way[2]).normalize();
                let from = head.lerp(tail, t);
                let skin = if matches!(on, Trunk(HEAD)) {
                    surface(&skull, from, way)
                } else {
                    surface(&self.flesh, from, way)
                };
                let deep = (radius * 0.45).min(from.distance(skin) * 0.5);
                // Where a leg lies against the body, a muscle still holds on
                // to its own bone.
                let far = match on {
                    Trunk(_) => f32::MAX,
                    Blade | Upper => 0.11 * self.hip,
                    _ => 0.07 * self.hip,
                };
                (id, from + way * (from.distance(skin) - deep).min(far))
            })
            .collect();
        Muscle::laid((name, job, leg), [radius, wide], &ends, flesh, self.hip, s)
    }

    /// The flesh that belongs to one bone.
    pub(crate) fn on(&self, bone: usize) -> Vec<Flesh> {
        let mine = self.flesh.iter().filter(|f| f.bone == bone);
        mine.copied().collect()
    }
}

impl Muscle {
    /// A muscle along these holds, each a bone and a place, laid just under
    /// the skin of `flesh`. `unit` is a hip height or as much; `s` is its side.
    pub(crate) fn laid(
        (name, job, leg): (&'static str, Job, usize),
        [radius, wide]: [f32; 2],
        ends: &[(usize, Vec3)],
        flesh: &[Flesh],
        unit: f32,
        s: f32,
    ) -> Self {
        let last = ends.len() - 1;
        let line: Vec<Node> = (0..NODES)
            .map(|i| {
                let u = i as f32 / (NODES - 1) as f32;
                let f = u * last as f32;
                let k = (f as usize).min(last - 1);
                let t = f - k as f32;
                let p = |j: usize| ends[j.min(last)].1;
                let (a, b, c, d) = (p(k.max(1) - 1), p(k), p(k + 1), p(k + 2));
                let mut at = b + 0.5
                    * t
                    * (c - a + t * (2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a)));
                // Its belly lies just under the skin, its ends go deeper.
                let mut out = slope(flesh, at).normalize_or(Vec3::X * s);
                let deep = radius * (0.35 + 0.40 * swell(u));
                for _ in 0..2 {
                    let gap = field(flesh, at) + deep;
                    at -= out * gap.clamp(-0.05 * unit, 0.05 * unit);
                    out = slope(flesh, at).normalize_or(out);
                }
                Node {
                    at,
                    out,
                    bones: [ends[k].0, ends[k + 1].0],
                    holds: [ends[k].1, ends[k + 1].1],
                    share: t,
                }
            })
            .collect();
        let length = line.windows(2).map(|w| w[0].at.distance(w[1].at)).sum();
        let mut muscle = Self {
            name,
            job,
            leg,
            line,
            length,
            radius,
            wide,
            rings: Vec::new(),
        };
        let rest: Vec<_> = muscle.line.iter().map(|n| (n.at, n.out)).collect();
        for j in 0..=LONG {
            let u = j as f32 / LONG as f32;
            let (c, axes) = frame(&rest, u);
            let red = swell(u);
            let end = 0.10 + 0.12 * (wide - 1.0).clamp(0.0, 1.0);
            let half = radius * wide * (end + (1.0 - end) * red);
            let thick = radius * (0.16 + 1.5 * red);
            let ring = Around::new(flesh, c, half + thick + 0.06, 0.02);
            for i in 0..=ROUND {
                let (y, x) = (i as f32 / ROUND as f32 * TAU).sin_cos();
                // It lies along the inside of the skin, however that curves.
                let mut p = c + axes[2] * x * half;
                let deep = 0.004 * unit + thick * 0.5 * (1.0 - y);
                let near = ring.closer(p, 0.04);
                for _ in 0..3 {
                    let n = near.slope(p);
                    p -= n * (near.field(p) + deep) / n.length_squared().max(0.25);
                }
                let d = p - c;
                let d = d.clamp_length_max(half + thick);
                muscle
                    .rings
                    .push(vec3(d.dot(axes[0]), d.dot(axes[1]), d.dot(axes[2])));
            }
        }
        muscle
    }

    pub(crate) fn scale(&mut self, k: f32) {
        for n in &mut self.line {
            n.at *= k;
            n.holds = n.holds.map(|h| h * k);
        }
        self.length *= k;
        self.radius *= k;
        for r in &mut self.rings {
            *r *= k;
        }
    }

    /// How long, how tense and how thick it is in this pose. `rest` is where
    /// each bone starts at rest, as in [`crate::Body::rest`].
    pub fn state(&self, rest: &[Vec3], pose: &Pose) -> State {
        let at: Vec<Vec3> = self.line.iter().map(|n| n.posed(rest, pose).0).collect();
        let now: f32 = at.windows(2).map(|w| w[0].distance(w[1])).sum();
        let stretch = now / self.length.max(1e-5);
        let effort = match self.job {
            Job::Hold => pose.effort.hold[self.leg],
            Swing => pose.effort.swing[self.leg],
            Back => pose.effort.back,
            Neck => pose.effort.neck,
        };
        let red = ((stretch - 1.0 + BELLY - TENDON_GIVE * effort) / BELLY).clamp(0.55, 1.6);
        State {
            stretch,
            effort,
            thickness: red.powf(-0.5) * (1.0 + ROUNDING * effort),
        }
    }

    /// From its origin to its insertion.
    pub(crate) fn way(&self) -> Vec3 {
        (self.line[NODES - 1].at - self.line[0].at).normalize_or(Vec3::Y)
    }

    /// Where a point lies on it: how far along, to the side and outwards, in
    /// metres, and how far from its middle, where 1 is its skin.
    pub(crate) fn fibre(&self, p: Vec3) -> ([f32; 3], f32) {
        let mut best = ([0.0; 3], f32::MAX);
        for (i, w) in self.line.windows(2).enumerate() {
            let ab = w[1].at - w[0].at;
            let t = ((p - w[0].at).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
            let d = p - (w[0].at + ab * t);
            let along = ab.normalize_or(Vec3::Y);
            let out = lie(w[0].out.lerp(w[1].out, t), along);
            let (side, deep) = (d.dot(along.cross(out)), d.dot(out));
            let red = 0.25 + 0.75 * swell((i as f32 + t) / (NODES - 1) as f32);
            let off = d.length_squared() - side * side - deep * deep;
            let far = ((side / (self.wide * self.radius * red)).powi(2) + (deep / (1.4 * self.radius * red)).powi(2) + off.max(0.0) / self.radius.powi(2)).sqrt();
            if far < best.1 {
                best = ([(i as f32 + t) / (NODES - 1) as f32 * self.length, side, deep], far);
            }
        }
        best
    }

    /// How red it is beside this place: 1 in the middle of its belly, 0 where
    /// it is sinew.
    pub(crate) fn redness(&self, p: Vec3) -> f32 {
        swell(self.fibre(p).0[0] / self.length.max(1e-5))
    }

    /// Metres to its middle line.
    pub(crate) fn off(&self, p: Vec3) -> f32 {
        let one = |w: &[Node]| {
            let ab = w[1].at - w[0].at;
            let t = ((p - w[0].at).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
            p.distance(w[0].at + ab * t)
        };
        self.line.windows(2).map(one).fold(f32::MAX, f32::min)
    }

    /// How much of its belly is under a point of the skin.
    fn under(&self, p: Vec3, n: Vec3) -> f32 {
        let mut best = 0.0f32;
        for (i, w) in self.line.windows(2).enumerate() {
            let ab = w[1].at - w[0].at;
            let t = ((p - w[0].at).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
            let d = p - (w[0].at + ab * t);
            let deep = d.dot(n);
            if deep < -0.6 * self.radius || deep > 2.6 * self.radius {
                continue;
            }
            let away = (d - n * deep).length() / (1.3 * self.wide * self.radius);
            let round = (1.0 - away * away).max(0.0);
            best = best.max(round * swell((i as f32 + t) / (NODES - 1) as f32));
        }
        // A sheet shows less than a belly.
        best * self.radius / self.wide
    }

    /// The muscle itself in this pose: red, with pale tendons.
    pub fn mesh(&self, rest: &[Vec3], pose: &Pose, body: &mut Vec<Vertex>, faces: &mut Vec<u32>) {
        let state = self.state(rest, pose);
        let line: Vec<_> = self.line.iter().map(|n| n.posed(rest, pose)).collect();
        let base = body.len();
        let row = ROUND + 1;
        for j in 0..=LONG {
            let u = j as f32 / LONG as f32;
            let (c, axes) = frame(&line, u);
            let red = swell(u);
            let more = 1.0 + (state.thickness - 1.0) * red;
            for i in 0..=ROUND {
                let r = self.rings[j * row + i];
                let pos = c + axes[0] * r.x + axes[1] * r.y * more + axes[2] * r.z * more;
                // Fibres run the length of it.
                let a = i as f32 / ROUND as f32 * TAU;
                let fine = (a * 6.0 * self.wide.sqrt() + (u * 9.0).sin()).sin();
                let meat = vec3(0.30, 0.040, 0.030) * (0.86 + 0.14 * fine);
                let cord = vec3(0.62, 0.55, 0.44);
                body.push(Vertex {
                    pos,
                    normal: Vec3::ZERO,
                    colour: cord.lerp(
                        meat * (1.0 + 0.5 * state.effort),
                        (red * 2.6 - 0.25).clamp(0.0, 1.0),
                    ),
                    rough: 0.42,
                    hair: 0.0,
                    grain: axes[0],
                    loose: 0.0,
                    bones: [0; 4],
                    weights: [0.0; 4],
                });
            }
        }
        for j in 0..=LONG {
            for i in 0..=ROUND {
                let at = |j: usize, i: usize| body[base + j * row + i].pos;
                let du = at(j, if i == ROUND { 1 } else { i + 1 })
                    - at(j, if i == 0 { ROUND - 1 } else { i - 1 });
                let dv = at((j + 1).min(LONG), i) - at(j.saturating_sub(1), i);
                body[base + j * row + i].normal = dv.cross(du).normalize_or(Vec3::Y);
            }
        }
        let base = base as u32;
        let row = ROUND as u32 + 1;
        for j in 0..LONG as u32 {
            for i in 0..ROUND as u32 {
                let a = base + j * row + i;
                faces.extend([a, a + 1, a + row, a + 1, a + row + 1, a + row]);
            }
        }
    }
}

/// Which muscles lie under each vertex, evened out over the skin.
pub(crate) fn columns(muscles: &[Muscle], skin: &[Vertex], faces: &[u32]) -> Vec<Column> {
    let keep = |mut all: Vec<(u16, f32)>| -> Column {
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all.resize(4, (0, 0.0));
        [all[0], all[1], all[2], all[3]]
    };
    let mut columns: Vec<Column> = crate::flesh::each(skin.len(), |i| {
        let v = &skin[i];
        keep(
            muscles
                .iter()
                .enumerate()
                .map(|(i, m)| (i as u16, m.under(v.pos, v.normal)))
                .filter(|c| c.1 > 0.0)
                .collect(),
        )
    });
    let mut beside = vec![Vec::new(); skin.len()];
    for t in faces.chunks(3) {
        for k in 0..3 {
            beside[t[k] as usize].push(t[(k + 1) % 3]);
        }
    }
    for _ in 0..2 {
        columns = (0..columns.len())
            .map(|v| {
                let mut sum: Vec<(u16, f32)> = Vec::with_capacity(8);
                let share = 0.6 / beside[v].len().max(1) as f32;
                let near = beside[v].iter().map(|&u| (u as usize, share));
                for (u, w) in std::iter::once((v, 0.4)).chain(near) {
                    for &(m, r) in columns[u].iter().filter(|c| c.1 > 0.0) {
                        match sum.iter_mut().find(|s| s.0 == m) {
                            Some(s) => s.1 += r * w,
                            None => sum.push((m, r * w)),
                        }
                    }
                }
                keep(sum)
            })
            .collect();
    }
    columns
}

/// How far the muscles stand out at rest on a lean animal: each belly by
/// itself, with a groove where two meet.
pub(crate) fn relief(c: &Column) -> f32 {
    0.42 * c[0].1 - 0.16 * c[1].1
}

/// How far the skin moves out when the muscles do this.
pub(crate) fn bulge(c: &Column, states: &[State]) -> f32 {
    c.iter()
        .filter(|c| c.1 > 0.0)
        .map(|&(m, r)| r * (states[m as usize].thickness - 1.0) * 1.3)
        .sum()
}
