// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Muscles that shorten, thicken and tense as a person moves.
//!
//! For a pose, [`MuscleRig::read`] gives every muscle its length and effort,
//! [`MuscleRig::bulge`] the move that makes on the skin, and
//! [`MuscleRig::inner`] the muscles themselves. Nothing here remembers the
//! last frame: the same pose and effort always give the same shape. What lags,
//! swings or shakes comes after, from whoever simulates soft tissue.
//!
//! - A muscle keeps its volume. What it loses in length it gains in thickness,
//!   in the belly, because a tendon hardly gives.
//! - A tense muscle pulls its tendon a few per cent longer and draws up, so it
//!   thickens even when the joint stays still.
//! - Bone does not give way, so a muscle grows outward and lifts all that lies
//!   on it: brachialis pushes biceps, soleus pushes the calf heads.
//! - [`Load`] works out how hard each muscle has to pull to hold a pose: the
//!   weight of the limbs, of what the hands carry and of the body on its feet,
//!   shared among the muscles that can turn each joint that way.
//!
//! In the stance of the fit ([`crate::fit_stance`]) with no effort, nothing
//! moves: the resting shape belongs to the body.

use std::collections::HashMap;

use bevy_math::{Affine3A, Vec3};
use foreplay_anatomy::pose::{Affine, bone_index};

use crate::body_layers::{MUSCLES, Muscle};
use crate::inner_body::{Fibre, Tissue, Tree, parallel};
use crate::inner_rig::{InnerRig, KNEECAP, Ride, affine, mix};
use crate::person::{Person, PersonError};

/// Voluntary isometric muscle flex activations (17 bilateral muscles matching
/// [`Muscle`]) plus vascular blood engorgement (`pump`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoluntaryFlex {
    activations: [[f32; 2]; MUSCLES],
    /// Vascular blood engorgement ("the pump"), `0.0..=1.0`.
    pub pump: f32,
}

const fn clamp01(v: f32) -> f32 {
    if v.is_finite() {
        if v < 0.0 {
            0.0
        } else if v > 1.0 {
            1.0
        } else {
            v
        }
    } else {
        0.0
    }
}

impl VoluntaryFlex {
    const fn preset(items: &[(Muscle, f32)], pump: f32) -> Self {
        let mut out = Self {
            activations: [[0.0; 2]; MUSCLES],
            pump: clamp01(pump),
        };
        let mut i = 0;
        while i < items.len() {
            let v = clamp01(items[i].1);
            out.activations[items[i].0 as usize] = [v; 2];
            i += 1;
        }
        out
    }

    /// Completely relaxed muscles, zero pump.
    pub const RELAXED: Self = Self::preset(&[], 0.0);

    /// Classic double-biceps pose.
    pub const DOUBLE_BICEPS: Self = Self::preset(
        &[
            (Muscle::Biceps, 1.0),
            (Muscle::Forearms, 0.7),
            (Muscle::Delts, 0.55),
            (Muscle::Lats, 0.5),
            (Muscle::Abs, 0.45),
            (Muscle::Traps, 0.35),
            (Muscle::Calves, 0.3),
            (Muscle::Quads, 0.25),
        ],
        0.55,
    );

    /// High-tension most-muscular chest/arm/trap squeeze.
    pub const MOST_MUSCULAR: Self = Self::preset(
        &[
            (Muscle::Pecs, 1.0),
            (Muscle::Delts, 0.95),
            (Muscle::Traps, 0.95),
            (Muscle::Biceps, 0.85),
            (Muscle::Triceps, 0.75),
            (Muscle::Forearms, 0.75),
            (Muscle::Abs, 0.85),
            (Muscle::Obliques, 0.65),
            (Muscle::Serratus, 0.7),
            (Muscle::Quads, 0.65),
            (Muscle::Lats, 0.55),
        ],
        0.75,
    );

    /// Braced trunk and pelvic stability posture.
    pub const CORE_BRACE: Self = Self::preset(
        &[
            (Muscle::Abs, 1.0),
            (Muscle::Obliques, 0.9),
            (Muscle::LowerBack, 0.85),
            (Muscle::Glutes, 0.65),
            (Muscle::Serratus, 0.45),
            (Muscle::Quads, 0.35),
        ],
        0.25,
    );

    /// Sprint drive leg/hip/arm co-contraction.
    pub const SPRINT_DRIVE: Self = Self::preset(
        &[
            (Muscle::Quads, 0.9),
            (Muscle::Hamstrings, 0.85),
            (Muscle::Glutes, 0.95),
            (Muscle::Calves, 0.9),
            (Muscle::Abs, 0.6),
            (Muscle::Obliques, 0.5),
            (Muscle::Delts, 0.55),
            (Muscle::Biceps, 0.5),
            (Muscle::Triceps, 0.5),
            (Muscle::LowerBack, 0.5),
        ],
        0.45,
    );

    /// Left and right activation (`0.0..=1.0`) for `m`.
    #[must_use]
    pub fn flex(&self, m: Muscle) -> [f32; 2] {
        self.activations[m as usize]
    }

    /// Activation on one side (`0` = left, `1` = right) for `m`.
    #[must_use]
    pub fn flex_side(&self, m: Muscle, side: usize) -> f32 {
        self.activations[m as usize][side.min(1)]
    }

    /// Sets `m` on both sides, clamped to `0.0..=1.0`.
    pub fn set_flex(&mut self, m: Muscle, v: f32) {
        self.activations[m as usize] = [clamp01(v); 2];
    }

    /// Sets `m` on one side (`0` = left, `1` = right), clamped to `0.0..=1.0`.
    pub fn set_flex_side(&mut self, m: Muscle, side: usize, v: f32) {
        self.activations[m as usize][side.min(1)] = clamp01(v);
    }

    /// Expands to the 18-group [`Flex`] array (`hip_flexors` left at `0.0`).
    #[must_use]
    pub fn to_flex(&self) -> Flex {
        let mut f = Flex::default();
        for (dst, &src) in f.iter_mut().zip(&self.activations) {
            *dst = src;
        }
        f
    }
}

impl Default for VoluntaryFlex {
    fn default() -> Self {
        Self::RELAXED
    }
}

/// Muscle groups, in the order of the body's single-muscle sliders.
pub const MUSCLE_GROUPS: [&str; 18] = [
    "pecs", "delts", "traps", "rear_shoulder", "lats", "lower_back", "abs", "obliques", "serratus",
    "glutes", "biceps", "triceps", "forearm_muscles", "quads", "adductors", "hamstrings", "calf_muscles", "hip_flexors",
];

/// Effort of each group, 0 slack .. 1 all it has, left then right.
pub type Flex = [[f32; 2]; MUSCLE_GROUPS.len()];

/// Newtons a square metre of muscle can pull.
const TENSION: f32 = 6.0e5;
/// Tendon stretch at full effort, share of the whole muscle's length.
const TENDON_GIVE: f32 = 0.035;
/// How much rounder a belly gets at full effort, beyond keeping its volume.
/// Read off ultrasound of a tensed upper arm, about a fifth; a guess for the rest.
const ROUNDING: f32 = 0.16;
/// Fibre lengths a second a muscle shortens at with nothing to pull, about 10
/// for mixed human muscle, and how bent Hill's curve is. Textbook values.
const FASTEST: f32 = 10.0;
const HILL: f32 = 0.25;
/// How hard the shoulder blade's muscles work for each part of what the arm's
/// do. GUESS.
const BLADE: f32 = 0.6;
/// A knee or elbow bent less than this can lock, degrees. GUESS.
const STRAIGHT: f32 = 14.0;
/// Metres of lever the point of the elbow gives the triceps, from about 2.0 to
/// 2.5 cm in measured arms.
const ELBOW_POINT: f32 = 0.022;
const NODES: usize = 12;
/// Ends (0 origin, 1 insertion) and the bone each is fixed to.
const FIXED: [(&str, usize, &str); 9] = [
    ("acromial part of", 0, "scapula"),
    ("clavicular part of left pectoralis", 0, "clavicle"),
    ("clavicular part of right pectoralis", 0, "clavicle"),
    ("coracobrachialis", 0, "scapula"),
    ("long head of left triceps", 0, "scapula"),
    ("long head of right triceps", 0, "scapula"),
    ("short head of left biceps brachii", 1, "radius"),
    ("short head of right biceps brachii", 1, "radius"),
    ("ulnar head of", 1, "carpal_proximal"),
];

/// What brings a group's pull, worked out from its size and lever, to what men
/// of about 75 kg turn a joint with on a dynamometer, in newton metres:
/// elbow bending 70 and stretching 47, trunk forward 249 and back 373. The
/// trunk was measured about the hips with a pad on the chest, which makes
/// about 0.7 of that at the small of the back, where this rig bends: 175 and
/// 260. The rest are left as they come out. Sources: docs/people/inner-body.md.
fn measured(group: &str) -> f32 {
    match group {
        "biceps" => 0.70,
        "triceps" => 1.80,
        "abs" | "obliques" => 0.45,
        "lower_back" => 1.80,
        _ => 1.0,
    }
}

/// Metres a muscle's fibres are long at most. Those along the spine are chains
/// of short ones, each from rib to rib or bone to bone, not one long rope:
/// about 12, 14 and 5 cm in dissected bodies. The rest have no limit.
fn fibres_of(name: &str) -> f32 {
    [("longissimus", 0.12), ("iliocostalis", 0.14), ("multifidus", 0.055), ("spinalis", 0.055)]
        .iter()
        .find(|f| name.contains(f.0))
        .map_or(f32::MAX, |f| f.1)
}

fn group_of(name: &str) -> Option<usize> {
    let has = |k: &[&str]| k.iter().any(|x| name.contains(x));
    if has(&["capitis", "longus colli", "cervicis", " foot", " hand", "brevis of", "hallucis brevis", "digitorum brevis"]) {
        return None;
    }
    let g = match () {
        () if has(&["pectoralis"]) => "pecs",
        () if has(&["deltoid"]) => "delts",
        () if has(&["trapezius", "rhomboid", "levator scapulae"]) => "traps",
        () if has(&["infraspinatus", "teres m", "supraspinatus", "subscapularis"]) && !has(&["pronator"]) => "rear_shoulder",
        () if has(&["latissimus"]) => "lats",
        () if has(&["iliocostalis", "longissimus", "spinalis thoracis", "multifidus", "quadratus lumborum"]) => "lower_back",
        () if has(&["rectus abdominis"]) => "abs",
        () if has(&["external oblique", "internal oblique", "transversus abdominis"]) => "obliques",
        () if has(&["serratus anterior"]) => "serratus",
        () if has(&["iliacus", "psoas major"]) => "hip_flexors",
        () if has(&["gluteus", "tensor fasciae"]) => "glutes",
        () if has(&["biceps brachii", "brachialis", "coracobrachialis"]) => "biceps",
        () if has(&["triceps", "anconeus"]) => "triceps",
        () if has(&["brachioradialis", "carpi", "digitorum superficialis", "digitorum profundus", "extensor digiti", "extensor indicis", "pollicis longus", "pronator", "supinator", "palmaris"]) => "forearm_muscles",
        () if has(&["rectus femoris", "vastus", "sartorius"]) => "quads",
        () if has(&["adductor brevis", "adductor longus", "adductor magnus", "adductor minimus", "gracilis", "pectineus"]) => "adductors",
        () if has(&["biceps femoris", "semitendinosus", "semimembranosus"]) => "hamstrings",
        () if has(&["gastrocnemius", "soleus", "plantaris", "tibialis", "fibularis", "digitorum longus", "hallucis longus", "popliteus"]) => "calf_muscles",
        // The forearm's own finger extensor has no other name.
        () if has(&["extensor digitorum"]) => "forearm_muscles",
        () => return None,
    };
    MUSCLE_GROUPS.iter().position(|x| *x == g)
}

/// One muscle, or one head of one.
#[derive(Clone, Debug)]
pub struct Strand {
    pub name: String,
    /// Index into [`MUSCLE_GROUPS`].
    pub group: usize,
    /// 0 left, 1 right.
    pub side: usize,
    /// Its middle line in the stance, origin to insertion.
    line: Vec<(Vec3, Ride)>,
    /// Joints between its two ends.
    over: Vec<usize>,
    /// Lies round the bone, never clear of it.
    wraps: bool,
    /// Metres along the line in the stance.
    pub length: f32,
    /// Share of the length that is red muscle.
    pub belly: f32,
    /// Newtons at full effort.
    pub strength: f32,
}

/// What a muscle is doing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MuscleState {
    /// Length now over length in the stance.
    pub stretch: f32,
    /// 0 slack .. 1 all it has.
    pub effort: f32,
    /// Thickness of the belly now over its thickness in the stance.
    pub thickness: f32,
}

/// What moves on the skin, in [`Person::skin`] order.
#[derive(Clone, Debug, Default)]
pub struct Bulge {
    /// Metres to add to each skin position, in the pose.
    pub offset: Vec<Vec3>,
    /// How tense the muscle beneath is, 0..1.
    pub tension: Vec<f32>,
}

/// Weights the muscles have to hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Load {
    /// Kilograms in the left and right hand. Less than nought when the hand
    /// pushes on the floor and carries that much of the body, as in a push-up.
    pub hands: [f32; 2],
    /// Share of the body's weight on the left and right foot. `None` shares it
    /// by how near the body's centre of mass stands to each foot that is down.
    /// `Some([0.0; 2])` is a body that sits or lies.
    pub feet: Option<[f32; 2]>,
    /// How far hands and feet push against each other along the floor, for
    /// each newton straight down: 0 on ice, about 0.5 for bare feet on a mat.
    /// It lets wide legs carry the body as struts.
    pub brace: f32,
}

impl Default for Load {
    fn default() -> Self {
        Self { hands: [0.0; 2], feet: None, brace: 0.5 }
    }
}

/// The muscle under a point: which ones, and how many metres of belly.
pub(crate) type Column = [(u16, f32); 6];

/// The muscles of one person.
#[derive(Clone, Debug)]
pub struct MuscleRig {
    pub rig: InnerRig,
    pub strands: Vec<Strand>,
    skin_columns: Vec<Column>,
    skin_normals: Vec<Vec3>,
    /// Columns and outward directions of the scan's muscles and sheets.
    inner_columns: Vec<Vec<(Column, Vec3)>>,
    joints: Vec<Joint>,
    /// Joint head positions in `fit_stance`, aligned with `joints`.
    joint_heads_stance: Vec<Vec3>,
    bodies: Vec<Mass>,
    feet: [[usize; 2]; 2],
    hands: [[usize; 2]; 2],
    weight: f32,
    layer_muscles: [[f32; 2]; MUSCLES],
    layer_tone: f32,
    layer_brawn: f32,
    body_fat: f32,
}

/// A joint and the bones beyond it.
#[derive(Clone, Debug)]
pub(crate) struct Joint {
    bone: usize,
    /// 1 for a bone that turns with the joint, less for a kneecap.
    beyond: Vec<f32>,
}

#[cfg(feature = "gpu")]
impl Joint {
    pub(crate) fn bone(&self) -> usize {
        self.bone
    }

    pub(crate) fn beyond(&self) -> &[f32] {
        &self.beyond
    }
}

/// A piece of the body: its share of the mass, between the heads of two bones.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mass {
    share: f32,
    from: usize,
    to: usize,
    at: f32,
}

#[cfg(feature = "gpu")]
impl Mass {
    pub(crate) fn share(&self) -> f32 {
        self.share
    }

    pub(crate) fn from(&self) -> usize {
        self.from
    }

    pub(crate) fn to(&self) -> usize {
        self.to
    }

    pub(crate) fn at(&self) -> f32 {
        self.at
    }
}

/// Full in the middle of the belly, nothing where it turns to tendon.
fn swell(f: &Fibre) -> f32 {
    (std::f32::consts::PI * f.along.clamp(0.0, 1.0)).sin().max(0.0).powf(0.8) * (1.0 - f.tendon).clamp(0.0, 1.0)
}

fn grid(p: Vec3) -> [i32; 3] {
    (p / CELL).floor().as_ivec3().to_array()
}

const CELL: f32 = 0.009;

/// Muscle points by place: strand, swell.
struct Flesh {
    points: Vec<(Vec3, u16, f32)>,
    bone: HashMap<[i32; 3], ()>,
    cells: HashMap<[i32; 3], Vec<u32>>,
}

impl Flesh {
    /// The muscle met going inward from `p` against `n`, down to the bone.
    fn column(&self, p: Vec3, n: Vec3) -> Column {
        let mut met: Vec<(u16, f32, f32, f32, f32)> = Vec::new();
        let mut seen: Vec<u32> = Vec::new();
        let steps = (0.085 / CELL) as i32;
        for s in 0..steps {
            let at = p - n * (s as f32 * CELL);
            let c = grid(at);
            for x in -1..=1 {
                for y in -1..=1 {
                    for z in -1..=1 {
                        for &i in self.cells.get(&[c[0] + x, c[1] + y, c[2] + z]).into_iter().flatten() {
                            let (q, m, w) = self.points[i as usize];
                            let deep = (p - q).dot(n);
                            if deep < -0.001 || (p - q - n * deep).length_squared() > CELL * CELL || seen.contains(&i) {
                                continue;
                            }
                            seen.push(i);
                            match met.iter_mut().find(|x| x.0 == m) {
                                Some(x) => *x = (m, x.1.min(deep), x.2.max(deep), x.3 + w, x.4 + 1.0),
                                None => met.push((m, deep, deep, w, 1.0)),
                            }
                        }
                    }
                }
            }
            if s > 1 && self.bone.contains_key(&c) {
                break;
            }
        }
        let mut v: Vec<(u16, f32)> = met.iter().map(|x| (x.0, (x.2 - x.1.max(0.0)) * x.3 / x.4)).filter(|x| x.1 > 1e-4).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v.resize(6, (0, 0.0));
        [0, 1, 2, 3, 4, 5].map(|k| v[k])
    }
}

/// Averages columns with their neighbours, `rounds` times.
fn spread(columns: &mut Vec<Column>, triangles: &[[u32; 3]], rounds: usize) {
    let mut beside = vec![Vec::new(); columns.len()];
    for t in triangles {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            beside[a as usize].push(b);
            beside[b as usize].push(a);
        }
    }
    for _ in 0..rounds {
        let next = (0..columns.len())
            .map(|v| {
                let mut sum: Vec<(u16, f32)> = Vec::with_capacity(16);
                let mut put = |c: &Column, w: f32| {
                    for &(m, t) in c.iter().filter(|x| x.1 > 0.0) {
                        match sum.iter_mut().find(|x| x.0 == m) {
                            Some(x) => x.1 += t * w,
                            None => sum.push((m, t * w)),
                        }
                    }
                };
                let n = beside[v].len();
                put(&columns[v], if n == 0 { 1.0 } else { 0.4 });
                for &u in &beside[v] {
                    put(&columns[u as usize], 0.6 / n as f32);
                }
                sum.sort_by(|a, b| b.1.total_cmp(&a.1));
                sum.resize(6, (0, 0.0));
                [0, 1, 2, 3, 4, 5].map(|k| sum[k])
            })
            .collect();
        *columns = next;
    }
}

fn point_normals(p: &[Vec3], t: &[[u32; 3]]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; p.len()];
    for t in t {
        let [a, b, c] = t.map(|i| p[i as usize]);
        let f = (b - a).cross(c - a);
        t.iter().for_each(|&i| n[i as usize] += f);
    }
    n.into_iter().map(|n| n.normalize_or(Vec3::Y)).collect()
}

impl MuscleRig {
    /// Reads the muscles of `person` off their fitted scan. Takes seconds.
    ///
    /// # Errors
    /// If the skeleton lacks a bone.
    pub fn new(person: &Person, rig: InnerRig) -> Result<Self, PersonError> {
        let stance = person.bone_matrices(&crate::fit_stance())?;
        let mut strands = Vec::new();
        let (mut hard, mut hard_rides) = (Vec::new(), Vec::new());
        for (i, part) in rig.scan.parts.iter().enumerate().filter(|(_, p)| p.tissue == Tissue::Bone) {
            hard.extend(rig.stance[i].iter().copied());
            hard_rides.extend(rig.rides[i].iter().map(|r| (r, part.name.contains("left"), part.name.contains("right"))));
        }
        let hard = Tree::new(hard);
        // The knob below each knee, left then right.
        let shins: Vec<(Vec3, Ride)> = ["left tibia", "right tibia"]
            .iter()
            .filter_map(|n| {
                let i = rig.scan.parts.iter().position(|p| p.name == *n)?;
                let q = &rig.stance[i];
                let (low, high) = q.iter().fold((f32::MAX, f32::MIN), |a, p| (a.0.min(p.y), a.1.max(p.y)));
                let share = |p: Vec3| (p.y - low) / (high - low);
                let k = (0..q.len()).filter(|&k| (0.84..0.92).contains(&share(q[k]))).max_by(|&a, &b| q[a].z.total_cmp(&q[b].z))?;
                Some((q[k], rig.rides[i][k]))
            })
            .collect();
        // The back of each heel bone, left then right.
        let heels: Vec<(Vec3, Ride)> = ["left calcaneus", "right calcaneus"]
            .iter()
            .filter_map(|n| {
                let i = rig.scan.parts.iter().position(|p| p.name == *n)?;
                let k = (0..rig.stance[i].len()).min_by(|&a, &b| rig.stance[i][a].z.total_cmp(&rig.stance[i][b].z))?;
                Some((rig.stance[i][k], rig.rides[i][k]))
            })
            .collect();
        let mut flesh = Flesh { points: Vec::new(), bone: HashMap::new(), cells: HashMap::new() };
        for (i, part) in rig.scan.parts.iter().enumerate() {
            let pos = &rig.stance[i];
            if part.tissue == Tissue::Bone {
                flesh.bone.extend(pos.iter().map(|&p| (grid(p), ())));
            }
            let Some(group) = group_of(&part.name).filter(|_| part.tissue == Tissue::Muscle && !part.fibres.is_empty()) else { continue };
            // The middle line: the mean of each slice across the fibres.
            let mut slices = vec![(Vec3::ZERO, 0.0_f32, HashMap::<u16, f32>::new()); NODES];
            for ((&p, f), r) in pos.iter().zip(&part.fibres).zip(&rig.rides[i]) {
                let s = &mut slices[((f.along * NODES as f32) as usize).min(NODES - 1)];
                s.0 += p;
                s.1 += 1.0;
                for &(b, w) in r {
                    *s.2.entry(b).or_default() += w;
                }
            }
            let mut line: Vec<(Vec3, Ride)> = slices
                .into_iter()
                .filter(|s| s.1 > 0.0)
                .map(|(p, n, r)| {
                    let mut r: Vec<(u16, f32)> = r.into_iter().collect();
                    r.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    r.resize(4, (0, 0.0));
                    let sum = r[..4].iter().map(|x| x.1).sum::<f32>().max(1e-9);
                    (p / n, [0, 1, 2, 3].map(|k| (r[k].0, r[k].1 / sum)))
                })
                .collect();
            // Each end holds on to the bone nearest to most of its edge.
            let ends = [0.0_f32, 1.0].map(|end| {
                let mut votes: Vec<(&Ride, usize)> = Vec::new();
                for (&p, _) in pos.iter().zip(&part.fibres).filter(|(_, f)| (f.along - end).abs() < 0.04) {
                    let Some((_, k)) = hard.nearest(p, 0.05, |_| true) else { continue };
                    let ride = hard_rides[k as usize].0;
                    match votes.iter_mut().find(|v| v.0 == ride) {
                        Some(v) => v.1 += 1,
                        None => votes.push((ride, 1)),
                    }
                }
                votes.iter().max_by_key(|v| v.1).map_or(line[if end > 0.5 { line.len() - 1 } else { 0 }].1, |v| *v.0)
            });
            let last = line.len() - 1;
            let mut wraps = false;
            for (end, k) in [(0, 0), (1, last)] {
                line[k].1 = ends[end];
                // The very tip, past the middle of its slice.
                let tip: Vec<Vec3> = pos.iter().zip(&part.fibres).filter(|(_, f)| (f.along - end as f32).abs() < 0.04).map(|x| *x.0).collect();
                if !tip.is_empty() {
                    line[k].0 = tip.iter().sum::<Vec3>() / tip.len() as f32;
                }
            }
            // Where two bones lie close, the nearest is not always the right one.
            for (name, end, onto) in FIXED {
                if part.name.starts_with(name) || part.name.contains(&format!(" {name}")) {
                    let side = if part.name.contains("left") { "L" } else { "R" };
                    if let Some(b) = bone_index(&person.anatomy, &format!("{onto}.{side}")) {
                        line[if end == 0 { 0 } else { last }].1 = [(b as u16, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)];
                    }
                }
            }
            // The scan ends the elbow's flexors at the crook of the arm; their
            // tendons dive on to the shaft.
            if let Some((_, deep)) = [("biceps brachii", 0.03), ("brachialis", 0.015)].iter().find(|x| part.name.contains(x.0)) {
                let (elbow, wrist) = if part.name.contains("left") { ("ulna.L", "carpal_proximal.L") } else { ("ulna.R", "carpal_proximal.R") };
                if let (Some(a), Some(b)) = (bone_index(&person.anatomy, elbow), bone_index(&person.anatomy, wrist)) {
                    line[last].0 += (head(person, &stance, b) - head(person, &stance, a)).normalize_or_zero() * *deep;
                }
            }
            // The thigh's front pulls on the shin through the kneecap.
            if (part.name.contains("vastus") || part.name.contains("rectus femoris"))
                && let Some(&(knob, ride)) = shins.get(usize::from(part.name.contains("right")))
            {
                line[last].1 = [((stance.len() + usize::from(part.name.contains("right"))) as u16, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)];
                wraps = true;
                line.push((knob, ride));
            }
            // The scan keeps the Achilles tendon apart from its muscles.
            if let Some(&(heel, ride)) = heels.get(usize::from(part.name.contains("right"))).filter(|_| ["gastrocnemius", "soleus", "plantaris"].iter().any(|n| part.name.contains(n))) {
                line.push((heel, ride));
            }
            let length: f32 = line.windows(2).map(|w| w[0].0.distance(w[1].0)).sum();
            if line.len() < 5 || length < 0.02 {
                continue;
            }
            let volume = part.triangles.iter().map(|t| { let [a, b, c] = t.map(|i| pos[i as usize]); a.dot(b.cross(c)) }).sum::<f32>().abs() / 6.0;
            let belly = 1.0 - part.fibres.iter().map(|f| f.tendon).sum::<f32>() / part.fibres.len() as f32;
            let m = strands.len() as u16;
            flesh.points.extend(pos.iter().zip(&part.fibres).map(|(&p, f)| (p, m, swell(f))));
            let side = usize::from(!part.name.contains("left"));
            let layer_m = if group < MUSCLES {
                person.recipe.layers.muscle(Muscle::ALL[group])[side]
            } else {
                0.0
            };
            let strength_scale =
                (1.0 + 0.25 * (layer_m + 0.5 * person.recipe.layers.brawn)).clamp(0.45, 2.4);
            strands.push(Strand {
                name: part.name.clone(),
                group,
                side,
                line,
                over: Vec::new(),
                wraps,
                length,
                belly: belly.clamp(0.35, 1.0),
                // Fibres run at a slant, over about half of the belly.
                strength: TENSION * volume / (0.5 * length * belly.clamp(0.35, 1.0)).min(fibres_of(&part.name))
                    * measured(MUSCLE_GROUPS[group])
                    * strength_scale,
            });
        }
        for (i, p) in flesh.points.iter().enumerate() {
            flesh.cells.entry(grid(p.0)).or_default().push(i as u32);
        }

        let skin_normals = point_normals(&rig.stance_skin, person.triangles());
        let which: Vec<usize> = (0..rig.stance_skin.len()).collect();
        let mut skin_columns = parallel(&which, |&v| flesh.column(rig.stance_skin[v], skin_normals[v]));
        // Fat passes a push on, but blurs it.
        spread(&mut skin_columns, person.triangles(), 4 + (person.recipe.body_fat.max(0.0) * 40.0) as usize);
        let parts: Vec<usize> = (0..rig.scan.parts.len()).collect();
        let inner_columns = parallel(&parts, |&i| {
            let part = &rig.scan.parts[i];
            if !matches!(part.tissue, Tissue::Muscle | Tissue::Fascia) || group_of(&part.name).is_none() && part.tissue == Tissue::Muscle {
                return Vec::new();
            }
            let out: Vec<Vec3> = rig.under[i].iter().map(|u| skin_normals[u.0 as usize]).collect();
            let mut c: Vec<Column> = rig.stance[i].iter().zip(&out).map(|(&p, &n)| flesh.column(p, n)).collect();
            spread(&mut c, &part.triangles, 5);
            c.into_iter().zip(out).collect()
        });

        let bone = |n: &str| bone_index(&person.anatomy, n).ok_or_else(|| PersonError::Pose(format!("no bone {n}")));
        let bones = person.anatomy.bones();
        let beyond = |j: usize| -> Vec<f32> {
            (0..bones.len())
                .map(|mut b| loop {
                    if b == j {
                        return 1.0;
                    }
                    let up = bones[b].parent as usize;
                    if up >= bones.len() || up == b {
                        return 0.0;
                    }
                    b = up;
                })
                .chain([0.0; 2])
                .collect()
        };
        let mut joints = Vec::new();
        let mut bodies = vec![
            Mass { share: 0.081, from: bone("skull")?, to: bone("skull")?, at: 0.0 },
            // The chest and upper belly bear on the lower back, the hips do not.
            Mass { share: 0.286, from: bone("lumbar_2")?, to: bone("thoracic_4")?, at: 0.5 },
            Mass { share: 0.211, from: bone("sacrum")?, to: bone("lumbar_4")?, at: 0.3 },
        ];
        joints.push(Joint { bone: bone("lumbar_2")?, beyond: beyond(bone("lumbar_2")?) });
        let (mut feet, mut hands) = ([[0; 2]; 2], [[0; 2]; 2]);
        for (k, s) in ["L", "R"].into_iter().enumerate() {
            let b = |n: &str| bone(&format!("{n}.{s}"));
            let (shoulder, elbow, wrist, grip) = (b("humerus")?, b("ulna")?, b("carpal_proximal")?, b("finger_proximal_3")?);
            let (hip, knee, ankle, toe) = (b("femur")?, b("tibia")?, b("talus")?, b("toe_phalanx_proximal_3")?);
            for j in [shoulder, elbow, wrist, hip, knee, ankle] {
                let mut far = beyond(j);
                // Both forearm bones turn at the elbow.
                if j == elbow {
                    beyond(b("radius")?).iter().zip(&mut far).for_each(|(a, f)| *f = f.max(*a));
                }
                if j == hip || j == knee {
                    far[bones.len() + k] = if j == hip { 1.0 } else { KNEECAP };
                }
                joints.push(Joint { bone: j, beyond: far });
            }
            bodies.extend([
                Mass { share: 0.028, from: shoulder, to: elbow, at: 0.44 },
                Mass { share: 0.016, from: elbow, to: wrist, at: 0.43 },
                Mass { share: 0.006, from: wrist, to: grip, at: 0.7 },
                Mass { share: 0.100, from: hip, to: knee, at: 0.43 },
                Mass { share: 0.0465, from: knee, to: ankle, at: 0.43 },
                Mass { share: 0.0145, from: ankle, to: toe, at: 0.5 },
            ]);
            feet[k] = [ankle, toe];
            hands[k] = [wrist, grip];
        }
        let heads: Vec<Vec3> = joints.iter().map(|j| head(person, &stance, j.bone)).collect();
        for s in &mut strands {
            let far = |j: &Joint, r: &Ride| r.iter().map(|x| j.beyond[x.0 as usize] * x.1).sum::<f32>() > 0.5;
            let (a, b) = (s.line[0].1, s.line[s.line.len() - 1].1);
            s.over = (0..joints.len()).filter(|&j| far(&joints[j], &a) != far(&joints[j], &b)).collect();
            let line = s.taut(s.line.iter().map(|x| x.0).collect(), &heads);
            s.length = line.windows(2).map(|w| w[0].distance(w[1])).sum();
        }
        let mut layer_muscles = [[0.0_f32; 2]; MUSCLES];
        for m in Muscle::ALL {
            layer_muscles[m as usize] = person.recipe.layers.muscle(m);
        }
        Ok(Self {
            rig,
            strands,
            skin_columns,
            skin_normals,
            inner_columns,
            joints,
            joint_heads_stance: heads,
            bodies,
            feet,
            hands,
            weight: person.mass_kg * 9.81,
            layer_muscles,
            layer_tone: person.recipe.layers.tone,
            layer_brawn: person.recipe.layers.brawn,
            body_fat: person.recipe.body_fat,
        })
    }

    /// Fallible version of [`Self::from_person_layers`] returning
    /// [`PersonError`] instead of panicking if the builtin
    /// [`crate::inner_body::BodyScan`] or skeleton fails to bind.
    ///
    /// # Errors
    /// If the builtin body scan or muscle rig cannot bind to `person`'s skeleton.
    pub fn try_from_person_layers(person: &Person) -> Result<Self, PersonError> {
        let rig = InnerRig::new(person, crate::inner_body::BodyScan::builtin())?;
        Self::new(person, rig)
    }

    /// Builds a [`MuscleRig`] directly from `person`, wiring
    /// `person.recipe.layers.muscles`, `tone`, `brawn`, and `body_fat` into
    /// strand strengths and [`Self::bulge_with_flex`].
    ///
    /// Closes the gap where `Person` previously ignored `BodyLayers::muscles`
    /// outside `foreplay-persona`.
    #[must_use]
    pub fn from_person_layers(person: &Person) -> Self {
        Self::try_from_person_layers(person)
            .expect("MuscleRig builds on Person skeleton with builtin BodyScan")
    }

    /// Length, effort and thickness of every strand in a pose.
    ///
    /// `flex` is effort on purpose, such as a clenched biceps; `load` adds
    /// what the pose needs. `None` takes the pose as weightless.
    #[must_use]
    pub fn read(&self, person: &Person, mats: &[Affine], flex: &Flex, load: Option<&Load>) -> Vec<MuscleState> {
        self.read_at(person, mats, flex, load, None)
    }

    /// Where the weights of the body are in a pose, one point for each piece.
    pub(crate) fn weights_at(&self, person: &Person, mats: &[Affine]) -> Vec<Vec3> {
        let head = |b: usize| head(person, mats, b);
        self.bodies.iter().map(|m| head(m.from).lerp(head(m.to), m.at)).collect()
    }

    /// [`Self::read`] for a body whose weights ([`Self::weights_at`]) speed up
    /// by `quickens`, m/s^2, in the frame of the pose.
    pub(crate) fn read_at(&self, person: &Person, mats: &[Affine], flex: &Flex, load: Option<&Load>, quickens: Option<&[Vec3]>) -> Vec<MuscleState> {
        let moves = self.rig.moves(mats);
        let heads: Vec<Vec3> = self.joints.iter().map(|j| head(person, mats, j.bone)).collect();
        let lines: Vec<Vec<Vec3>> = self.strands.iter().map(|s| s.taut(s.line.iter().map(|(p, r)| mix(&moves, r).transform_point3(*p)).collect(), &heads)).collect();
        let held = load.map_or_else(|| vec![0.0; self.strands.len()], |l| self.hold(person, mats, &lines, l, quickens));
        self.strands
            .iter()
            .zip(&lines)
            .zip(held)
            .map(|((s, line), held)| {
                let stretch = line.windows(2).map(|w| w[0].distance(w[1])).sum::<f32>() / s.length.max(1e-4);
                s.shape(stretch, flex[s.group][s.side].max(held).clamp(0.0, 1.0))
            })
            .collect()
    }

    /// Turns the efforts of a held pose, in `now`, into those of a moving one.
    /// `before` is how the muscles were `dt` seconds ago.
    ///
    /// A muscle gives less the faster it shortens, so lifting a weight takes
    /// more of it than holding the weight does; it gives more while it is
    /// drawn out, so letting the weight down takes less (Hill's curve).
    /// Momentum is not counted.
    pub fn pace(&self, now: &mut [MuscleState], before: &[MuscleState], dt: f32) {
        if dt <= 0.0 {
            return;
        }
        for ((s, now), was) in self.strands.iter().zip(now).zip(before) {
            // Its fibres are about half as long as its belly.
            let speed = (was.stretch - now.stretch) / (0.5 * s.belly * dt * FASTEST);
            let gives = if speed > 0.0 {
                ((1.0 - speed) / (1.0 + speed / HILL)).max(0.25)
            } else {
                1.0 + 0.4 * (-speed / 0.1).min(1.0)
            };
            now.effort = (now.effort / gives).min(1.0);
        }
    }

    /// How hard each strand pulls to keep the pose still, 0..1, or to move
    /// the body's weights as `quickens` says.
    fn hold(&self, person: &Person, mats: &[Affine], lines: &[Vec<Vec3>], load: &Load, quickens: Option<&[Vec3]>) -> Vec<f32> {
        let head = |b: usize| head(person, mats, b);
        // What a kilogram pulls with: its weight, and against what speeds it up.
        let felt = |k: usize| Vec3::NEG_Y * 9.81 - quickens.and_then(|q| q.get(k)).copied().unwrap_or(Vec3::ZERO);
        // Every weight with the bone that carries it.
        let mut pulls: Vec<(Vec3, usize, Vec3)> = self
            .weights_at(person, mats)
            .into_iter()
            .zip(&self.bodies)
            .enumerate()
            .map(|(k, (at, m))| (at, m.from, felt(k) * (m.share * self.weight / 9.81)))
            .collect();
        let mut centre = self.bodies.iter().zip(&pulls).map(|(m, p)| p.0 * m.share).sum::<Vec3>();
        let mut heavy = self.bodies.iter().map(|m| m.share).sum::<f32>();
        // What the hands hold hangs from the grip; the floor meets the palm.
        let mut ground: Vec<(Vec3, usize, f32)> = Vec::new();
        for (h, kg) in self.hands.iter().zip(load.hands) {
            if kg < 0.0 {
                ground.push((head(h[0]).lerp(head(h[1]), 0.4), h[0], -kg * 9.81));
            } else {
                // It moves with the hand.
                let hand = self.bodies.iter().position(|m| m.from == h[0]).unwrap_or(usize::MAX);
                pulls.push((head(h[1]), h[0], felt(hand) * kg));
                centre += head(h[1]) * (kg * 9.81 / self.weight);
                heavy += kg * 9.81 / self.weight;
            }
        }
        centre /= heavy;
        let total: Vec3 = pulls.iter().map(|p| p.2).sum();
        let left = (-total.y - ground.iter().map(|g| g.2).sum::<f32>()).max(0.0);
        let soles = self.feet.map(|f| (head(f[0]), head(f[1])));
        let low = soles.iter().map(|s| s.0.y.min(s.1.y)).fold(f32::MAX, f32::min);
        // Braking and starting tip the body: the ground has to push where that
        // does not turn it over.
        let middle = centre;
        let push = Vec3::new(-total.x, 0.0, -total.z).clamp_length_max((-total.y).max(0.0));
        if total.y < -0.2 * self.weight {
            centre -= push * ((centre.y - low) / -total.y);
        }
        let share = load.feet.unwrap_or_else(|| {
            let near = soles.map(|(a, b)| {
                let down = 1.0 - ((a.y.min(b.y) - low) / 0.04).clamp(0.0, 1.0);
                let m = (a + b) * 0.5 - centre;
                down / (m.x.hypot(m.z) + 0.03)
            });
            near.map(|n| n / (near[0] + near[1]).max(1e-6))
        });
        for ((a, b), (f, s)) in soles.into_iter().zip(self.feet.iter().zip(share)) {
            // The ground pushes under the centre of mass, within the foot.
            let along = b - a;
            let t = ((centre - a).dot(along) / along.length_squared().max(1e-6)).clamp(0.2, 1.0);
            ground.push((a + along * t, f[0], left * s));
        }
        // Hands and feet push along the floor towards the centre of mass, and
        // what they push along the floor comes to nothing in all.
        let mut sideways: Vec<Vec3> = ground
            .iter()
            .map(|g| {
                let to = middle - g.0;
                Vec3::new(to.x, 0.0, to.z) / to.y.max(0.1)
            })
            .map(|t| t.clamp_length_max(load.brace.max(0.0)))
            .zip(&ground)
            .map(|(t, g)| t * g.2)
            .collect();
        let (rest, down) = (sideways.iter().sum::<Vec3>(), ground.iter().map(|g| g.2).sum::<f32>().max(1.0));
        sideways.iter_mut().zip(&ground).for_each(|(s, g)| *s += (push - rest) * (g.2 / down));
        let pulls: Vec<(Vec3, usize, Vec3)> = pulls
            .into_iter()
            .chain(ground.iter().zip(sideways).map(|(g, s)| (g.0, g.1, Vec3::Y * g.2 + s)))
            .collect();
        let mut effort = vec![0.0_f32; lines.len()];
        for (k, j) in self.joints.iter().enumerate() {
            let at = head(j.bone);
            let turn: Vec3 = pulls.iter().filter(|p| j.beyond[p.1] > 0.5).map(|p| (p.0 - at).cross(p.2)).sum();
            let need = turn.length();
            if need < 0.2 || self.locked(k, mats, &head, turn) {
                continue;
            }
            let axis = -turn / need;
            // What each strand that crosses the joint could do about it.
            let extends = self.bends(k, mats).map_or(0.0, |b| -axis.dot(b));
            let could: Vec<f32> = self
                .strands
                .iter()
                .zip(lines)
                .map(|(s, line)| {
                    if !s.over.contains(&k) || k == 0 && MUSCLE_GROUPS[s.group] == "lats" {
                        return 0.0;
                    }
                    let mut lever = self.lever(s, line, j, at, axis);
                    // The point of the elbow holds the triceps' tendon off the
                    // joint however far it bends; a straight line cuts past it.
                    if k % 6 == 2 && s.name.contains("triceps brachii") {
                        lever = lever.max(ELBOW_POINT * extends);
                    }
                    lever * s.strength
                })
                .collect();
            let all: f32 = could.iter().filter(|c| **c > 0.0).sum();
            let most = could.iter().copied().fold(0.0, f32::max);
            if all < 1.0 {
                continue;
            }
            let share = need / all;
            for ((e, c), s) in effort.iter_mut().zip(could).zip(&self.strands) {
                let lever = c / s.strength;
                if c > 0.0 {
                    // Those with a poor lever join in less.
                    let use_ = (lever / 0.012).min(1.0) * (c / most * 6.0).min(1.0);
                    *e = e.max(share * use_);
                }
            }
        }
        let mut effort: Vec<f32> = effort.into_iter().map(|e| e.min(1.0)).collect();
        // The shoulder blade is no joint of its own here, but it has to be
        // held: these work along with what moves the arm.
        for side in 0..2 {
            let most = |g: &str| self.strands.iter().zip(&effort).filter(|(s, _)| s.side == side && MUSCLE_GROUPS[s.group] == g).map(|x| *x.1).fold(0.0, f32::max);
            let (raise, push) = (most("delts"), most("pecs"));
            for (s, e) in self.strands.iter().zip(&mut effort).filter(|x| x.0.side == side) {
                match MUSCLE_GROUPS[s.group] {
                    "traps" => *e = e.max(BLADE * raise),
                    "serratus" => *e = e.max(BLADE * raise.max(push)),
                    _ => {}
                }
            }
        }
        effort
    }

    /// Whether joint `k` is a straight knee or elbow that `turn` presses
    /// further straight: the bones and bands carry that, not muscle.
    fn locked(&self, k: usize, mats: &[Affine], head: &impl Fn(usize) -> Vec3, turn: Vec3) -> bool {
        let Some(bends) = self.bends(k, mats) else { return false };
        let [a, b, c] = [k - 1, k, k + 1].map(|i| head(self.joints[i].bone));
        (b - a).angle_between(c - b).to_degrees() < STRAIGHT && turn.dot(bends) < 0.0
    }

    /// The axis a knee or elbow bends about in this pose, if `k` is one.
    fn bends(&self, k: usize, mats: &[Affine]) -> Option<Vec3> {
        // The lower back comes first, then six joints a side: shoulder,
        // elbow, wrist, hip, knee, ankle.
        let closes = match (k.checked_sub(1)? % 6, (k - 1) / 6) {
            (4, _) => Vec3::X,
            (1, 0) => Vec3::NEG_Y,
            (1, _) => Vec3::Y,
            _ => return None,
        };
        Some(affine(&mats[self.joints[k - 1].bone]).transform_vector3(closes))
    }

    /// Metres of lever a strand has at a joint, to turn what lies beyond it
    /// about `axis`; negative if it turns it back. It is how much the strand
    /// shortens for each radian the joint gives way.
    fn lever(&self, s: &Strand, line: &[Vec3], j: &Joint, at: Vec3, axis: Vec3) -> f32 {
        let goes = |k: usize| {
            let far: f32 = s.line[k].1.iter().map(|x| j.beyond[x.0 as usize] * x.1).sum();
            axis.cross(line[k] - at) * far
        };
        (1..line.len()).map(|k| (line[k - 1] - line[k]).normalize_or_zero().dot(goes(k) - goes(k - 1))).sum()
    }

    /// Combines anatomical joint-driven contraction, voluntary isometric flex,
    /// blood-flow pump engorgement, layer hypertrophy, and subcutaneous fat
    /// attenuation directly onto `rest` skin positions in the pose `mats`.
    ///
    /// Lean, low-fat bodies reveal crisp muscle separation and belly crests;
    /// higher-fat bodies soften smoothly.
    ///
    /// # Panics
    /// If `rest.len()` does not match the skin vertex count.
    #[must_use]
    pub fn bulge_with_flex(
        &self,
        mats: &[Affine],
        rest: &[[f32; 3]],
        flex: &VoluntaryFlex,
    ) -> Vec<[f32; 3]> {
        assert_eq!(
            rest.len(),
            self.skin_columns.len(),
            "one rest position per skin vertex"
        );
        let moves = self.rig.moves(mats);
        let heads: Vec<Vec3> = self
            .joints
            .iter()
            .zip(&self.joint_heads_stance)
            .map(|(j, &h)| moves[j.bone].transform_point3(h))
            .collect();
        let flex_arr = flex.to_flex();
        let pump = clamp01(flex.pump);
        let deltas: Vec<f32> = self
            .strands
            .iter()
            .map(|s| {
                let line = s.taut(
                    s.line
                        .iter()
                        .map(|(p, r)| mix(&moves, r).transform_point3(*p))
                        .collect(),
                    &heads,
                );
                let stretch = line.windows(2).map(|w| w[0].distance(w[1])).sum::<f32>() / s.length.max(1e-4);
                let act = clamp01(flex_arr[s.group][s.side]);
                let st = s.shape(stretch, act);
                let hyp = if s.group < MUSCLES {
                    self.layer_muscles[s.group][s.side] + 0.5 * self.layer_brawn
                } else {
                    0.5 * self.layer_brawn
                };
                let dynamic_gain = (1.0 + 0.22 * hyp).clamp(0.55, 2.2);
                // Voluntary isometric squeeze adds transverse rounding even on
                // broad thin-belly sheet muscles (e.g. pectoralis major) plus
                // vascular blood engorgement ("pump"). Zero when relaxed.
                let iso_rounding = 0.08 * act;
                let pump_delta = 0.09 * pump * (0.35 + 0.65 * act);
                let static_delta = 0.14 * hyp.clamp(-1.2, 4.0);
                (st.thickness - 1.0) * dynamic_gain + iso_rounding + pump_delta + static_delta
            })
            .collect();
        let fat = if self.body_fat.is_finite() {
            self.body_fat.clamp(0.04, 0.50)
        } else {
            0.22
        };
        let fat_atten = (-(fat - 0.08).max(0.0) * 3.4).exp().clamp(0.28, 1.0);
        let tone = if self.layer_tone.is_finite() {
            self.layer_tone.clamp(0.0, 3.0)
        } else {
            1.0
        };
        let tone_gain = (0.72 + 0.28 * tone.min(2.2)).clamp(0.45, 1.35);
        let mut out = Vec::with_capacity(rest.len());
        for (((c, &n), r), &p) in self
            .skin_columns
            .iter()
            .zip(&self.skin_normals)
            .zip(&self.rig.skin_rides)
            .zip(rest)
        {
            let (total, dom, sum) =
                c.iter()
                    .fold((0.0_f32, 0.0_f32, 0.0_f32), |(tot, d, s), &(m, t)| {
                        if t <= 0.0 {
                            (tot, d, s)
                        } else {
                            (tot + t, d.max(t), s + t * deltas[m as usize])
                        }
                    });
            if sum == 0.0 {
                out.push(p);
                continue;
            }
            let base_up = 0.03 * (sum / 0.03).tanh();
            let dom_share = if total > 1e-6 { dom / total } else { 0.5 };
            let separation =
                1.0 + 0.25 * (tone - 1.0).clamp(-0.8, 2.0) * fat_atten * (2.0 * dom_share - 1.0);
            let up = (base_up * fat_atten * tone_gain * separation).clamp(-0.025, 0.032);
            let dir = turn(&moves, r, n);
            out.push([
                p[0] + dir.x * up,
                p[1] + dir.y * up,
                p[2] + dir.z * up,
            ]);
        }
        out
    }

    /// The skin's move and tension for these states, on top of [`Person::skin`].
    #[must_use]
    pub fn bulge(&self, mats: &[Affine], states: &[MuscleState]) -> Bulge {
        let moves = self.rig.moves(mats);
        let nv = self.skin_columns.len();
        let mut b = Bulge { offset: Vec::with_capacity(nv), tension: Vec::with_capacity(nv) };
        for ((c, &n), r) in self.skin_columns.iter().zip(&self.skin_normals).zip(&self.rig.skin_rides) {
            let up = rise(c, states);
            b.offset.push(if up == 0.0 { Vec3::ZERO } else { turn(&moves, r, n) * up });
            let (all, tense) = c.iter().fold((0.004, 0.0), |(a, t), x| (a + x.1, t + x.1 * states.get(x.0 as usize).map_or(0.0, |s| s.effort)));
            b.tension.push(tense / all);
        }
        b
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn skin_columns(&self) -> &[Column] {
        &self.skin_columns
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn joints(&self) -> &[Joint] {
        &self.joints
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn bodies(&self) -> &[Mass] {
        &self.bodies
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn feet(&self) -> [[usize; 2]; 2] {
        self.feet
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn hands(&self) -> [[usize; 2]; 2] {
        self.hands
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn weight(&self) -> f32 {
        self.weight
    }

    /// Skin normals rotated from [`crate::fit_stance`] back into rest space.
    #[cfg(feature = "gpu")]
    pub(crate) fn rest_skin_normals(&self, n_bones: usize) -> Vec<Vec3> {
        const ID: Affine = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let id = vec![ID; n_bones];
        let moves = self.rig.moves(&id);
        self.skin_normals
            .iter()
            .zip(&self.rig.skin_rides)
            .map(|(&n, r)| turn(&moves, r, n))
            .collect()
    }

    /// Every inner part in the pose, muscles shaped by `states`. `skin` is
    /// [`Person::skin`] before any bulge.
    #[must_use]
    pub fn inner(&self, mats: &[Affine], skin: &[[f32; 3]], states: &[MuscleState]) -> Vec<Vec<Vec3>> {
        self.rig.pose_with(mats, skin, |i, v| self.inner_columns[i].get(v).map_or(Vec3::ZERO, |(c, n)| *n * rise(c, states)))
    }

    /// The strongest effort in each group.
    #[must_use]
    pub fn groups(&self, states: &[MuscleState]) -> Flex {
        let mut f = Flex::default();
        for (s, m) in self.strands.iter().zip(states) {
            let e = &mut f[s.group][s.side];
            *e = e.max(m.effort);
        }
        f
    }
}

/// Where a joint is in the pose.
fn head(person: &Person, mats: &[Affine], bone: usize) -> Vec3 {
    let h = person.anatomy.bones()[bone].head;
    affine(&mats[bone]).transform_point3(Vec3::new(h[0], h[1], h[2]))
}

impl Strand {
    #[cfg(feature = "gpu")]
    pub(crate) fn line(&self) -> &[(Vec3, Ride)] {
        &self.line
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn over(&self) -> &[usize] {
        &self.over
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn wraps(&self) -> bool {
        self.wraps
    }

    /// The muscle at this length and effort.
    pub(crate) fn shape(&self, stretch: f32, effort: f32) -> MuscleState {
        // Only the belly changes length, and a tense one more so.
        let red = (1.0 + (stretch - 1.0 - TENDON_GIVE * effort) / self.belly).clamp(0.6, 1.5);
        MuscleState { stretch, effort, thickness: red.powf(-0.7) * (1.0 + ROUNDING * effort) }
    }

    /// Pulls the line straight where nothing holds it in, as a biceps does
    /// across a bent elbow. Where that would cut nearer to a joint, the line
    /// stays: there it wraps the bone.
    fn taut(&self, mut line: Vec<Vec3>, joints: &[Vec3]) -> Vec<Vec3> {
        for _ in 0..if self.wraps || self.over.is_empty() { 0 } else { 30 } {
            for k in 1..line.len() - 1 {
                // Overshoot, to settle in fewer rounds.
                let to = line[k].lerp((line[k - 1] + line[k + 1]) * 0.5, 1.6);
                let at = |p: Vec3| self.over.iter().map(|&j| joints[j].distance_squared(p)).fold(f32::MAX, f32::min);
                if at(to) > at(line[k]) {
                    line[k] = to;
                }
            }
        }
        line
    }
}

fn turn(moves: &[Affine3A], r: &Ride, n: Vec3) -> Vec3 {
    mix(moves, r).transform_vector3(n).normalize_or_zero()
}

/// Metres a point rises on the muscles under it.
fn rise(c: &Column, states: &[MuscleState]) -> f32 {
    let sum: f32 = c.iter().filter(|x| x.1 > 0.0).map(|&(m, t)| t * (states[m as usize].thickness - 1.0)).sum();
    // Skin and sheath hold on: past a centimetre or so it takes ever more.
    0.03 * (sum / 0.03).tanh()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body_layers::{BodyArchetype, SoftTissueRegion};
    use crate::body_shape::BodyArea;
    use crate::inner_rig::fit_stance;
    use crate::person::{PersonRecipe, mesh_volume};
    use foreplay_anatomy::pose::PoseSpec;
    use std::fmt::Write as _;

    fn peak_group_bulge_mm(rig: &MuscleRig, base: &[[f32; 3]], flexed: &[[f32; 3]], group_name: &str) -> f32 {
        let g = MUSCLE_GROUPS
            .iter()
            .position(|&x| x == group_name)
            .expect("group");
        let mut best = 0.0_f32;
        for ((c, a), b) in rig.skin_columns.iter().zip(base).zip(flexed) {
            let belongs = c.iter().any(|&(m, t)| t > 0.004 && rig.strands[m as usize].group == g);
            if belongs {
                let d = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt();
                best = best.max(d);
            }
        }
        best * 1000.0
    }

    #[test]
    fn muscle_enum_matches_muscle_groups_prefix() {
        assert_eq!(MUSCLES, 17);
        for m in Muscle::ALL {
            assert_eq!(m.name(), MUSCLE_GROUPS[m as usize]);
        }
    }

    #[test]
    fn voluntary_flex_presets_and_clamping() {
        let mut f = VoluntaryFlex::RELAXED;
        assert_eq!(f.pump, 0.0);
        f.set_flex(Muscle::Biceps, 2.5);
        f.set_flex_side(Muscle::Pecs, 1, -0.5);
        f.set_flex_side(Muscle::Pecs, 0, f32::NAN);
        assert_eq!(f.flex(Muscle::Biceps), [1.0, 1.0]);
        assert_eq!(f.flex(Muscle::Pecs), [0.0, 0.0]);
        assert!(VoluntaryFlex::DOUBLE_BICEPS.flex(Muscle::Biceps)[0] > 0.9);
        assert!(VoluntaryFlex::MOST_MUSCULAR.flex(Muscle::Pecs)[0] > 0.9);
        assert!(VoluntaryFlex::CORE_BRACE.flex(Muscle::Abs)[0] > 0.9);
        assert!(VoluntaryFlex::SPRINT_DRIVE.flex(Muscle::Glutes)[0] > 0.9);
    }

    #[test]
    fn flex_double_biceps_and_most_muscular_bulge_and_fat_attenuation() {
        let lean_r = PersonRecipe {
            seed: 3,
            sex: 1.0,
            height_m: 1.80,
            mass_kg: Some(78.0),
            body_fat: 0.10,
            variety: 0.0,
            ..PersonRecipe::default()
        };
        let high_r = PersonRecipe {
            body_fat: 0.35,
            mass_kg: Some(96.0),
            ..lean_r
        };
        let lean_p = Person::new(&lean_r).expect("lean person");
        let high_p = Person::new(&high_r).expect("high fat person");
        let lean_rig = lean_p.muscle_rig();
        let high_rig = high_p.muscle_rig();

        let stance = fit_stance();
        let lean_mats = lean_p.bone_matrices(&stance).expect("lean mats");
        let high_mats = high_p.bone_matrices(&stance).expect("high mats");
        let lean_rest = lean_p.skin(&lean_mats);
        let high_rest = high_p.skin(&high_mats);

        // Relaxed stance with zero muscle layers produces exact zero bulge.
        let relaxed_out = lean_rig.bulge_with_flex(&lean_mats, &lean_rest, &VoluntaryFlex::RELAXED);
        let relaxed_max = lean_rest
            .iter()
            .zip(&relaxed_out)
            .map(|(a, b)| ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt())
            .fold(0.0_f32, f32::max);
        assert!(relaxed_max < 1e-5, "relaxed zero-layer delta {relaxed_max}");

        // DOUBLE_BICEPS and MOST_MUSCULAR on lean body vs high-fat body.
        let lean_db = lean_rig.bulge_with_flex(&lean_mats, &lean_rest, &VoluntaryFlex::DOUBLE_BICEPS);
        let high_db = high_rig.bulge_with_flex(&high_mats, &high_rest, &VoluntaryFlex::DOUBLE_BICEPS);
        let lean_mm = lean_rig.bulge_with_flex(&lean_mats, &lean_rest, &VoluntaryFlex::MOST_MUSCULAR);
        let high_mm = high_rig.bulge_with_flex(&high_mats, &high_rest, &VoluntaryFlex::MOST_MUSCULAR);

        assert!(lean_db.iter().flatten().all(|x| x.is_finite()));
        assert!(lean_mm.iter().flatten().all(|x| x.is_finite()));
        assert!(high_db.iter().flatten().all(|x| x.is_finite()));
        assert!(high_mm.iter().flatten().all(|x| x.is_finite()));

        let lean_bicep_mm = peak_group_bulge_mm(&lean_rig, &lean_rest, &lean_db, "biceps");
        let high_bicep_mm = peak_group_bulge_mm(&high_rig, &high_rest, &high_db, "biceps");
        let lean_pec_mm = peak_group_bulge_mm(&lean_rig, &lean_rest, &lean_mm, "pecs");
        let high_pec_mm = peak_group_bulge_mm(&high_rig, &high_rest, &high_mm, "pecs");

        let vol_rest = mesh_volume(&lean_rest, lean_p.triangles());
        let vol_db_ratio = mesh_volume(&lean_db, lean_p.triangles()) / vol_rest;
        let vol_mm_ratio = mesh_volume(&lean_mm, lean_p.triangles()) / vol_rest;

        println!(
            "flex bulge: lean_bicep={lean_bicep_mm:.2}mm high_bicep={high_bicep_mm:.2}mm | lean_pec={lean_pec_mm:.2}mm high_pec={high_pec_mm:.2}mm | vol_db={vol_db_ratio:.4} vol_mm={vol_mm_ratio:.4}"
        );
        assert!(lean_bicep_mm > 4.0, "lean bicep bulge {lean_bicep_mm:.2} mm <= 4 mm");
        assert!(lean_pec_mm > 4.0, "lean pec bulge {lean_pec_mm:.2} mm <= 4 mm");
        assert!(
            high_bicep_mm < lean_bicep_mm * 0.7,
            "fat should attenuate bicep bulge: lean={lean_bicep_mm:.2} high={high_bicep_mm:.2}"
        );
        assert!(
            high_pec_mm < lean_pec_mm * 0.7,
            "fat should attenuate pec bulge: lean={lean_pec_mm:.2} high={high_pec_mm:.2}"
        );
        assert!((0.98..1.08).contains(&vol_db_ratio), "db volume ratio {vol_db_ratio}");
        assert!((0.98..1.10).contains(&vol_mm_ratio), "mm volume ratio {vol_mm_ratio}");
    }

    #[test]
    fn layer_hypertrophy_flows_into_muscle_rig_and_flexed_rest() {
        let mut r = PersonRecipe::man(5, 1.80, 82.0);
        r.body_fat = 0.11;
        let plain_p = Person::new(&r).expect("plain");
        let plain_rig = MuscleRig::from_person_layers(&plain_p);

        r.layers.set_muscle(Muscle::Biceps, 2.0);
        r.layers.set_muscle(Muscle::Pecs, 2.0);
        r.layers.tone = 1.6;
        let built_p = Person::new(&r).expect("built");
        let built_rig = MuscleRig::from_person_layers(&built_p);

        let b_plain = plain_rig
            .strands
            .iter()
            .find(|s| s.name == "long head of left biceps brachii")
            .unwrap()
            .strength;
        let b_built = built_rig
            .strands
            .iter()
            .find(|s| s.name == "long head of left biceps brachii")
            .unwrap()
            .strength;
        assert!(b_built > b_plain * 1.35, "strength {b_built} vs {b_plain}");

        let flexed = built_p.flexed_rest_positions(&VoluntaryFlex::DOUBLE_BICEPS);
        let relaxed = built_p.rest_skin();
        assert_eq!(flexed.len(), relaxed.len());
        assert!(flexed.iter().flatten().all(|x| x.is_finite()));
        let peak_rest_delta_mm = flexed
            .iter()
            .zip(&relaxed)
            .map(|(a, b)| ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt())
            .fold(0.0_f32, f32::max)
            * 1000.0;
        println!("flexed_rest peak delta (hypertrophied DOUBLE_BICEPS): {peak_rest_delta_mm:.2}mm");
        assert!(peak_rest_delta_mm > 4.0, "expected >4mm flexed rest delta");
    }

    #[test]
    fn write_body_biomechanics_metrics_json() {
        let base = PersonRecipe {
            seed: 7,
            sex: 0.5,
            height_m: 1.74,
            variety: 0.0,
            ..PersonRecipe::default()
        };
        let mut json = String::from("{\n  \"archetypes\": [\n");
        for (idx, arch) in BodyArchetype::ALL.iter().enumerate() {
            let r = arch.apply_to_recipe(base);
            let p = Person::new(&r).expect("archetype");
            let v = p.pose(&PoseSpec::rest()).expect("rest");
            let (lo, hi) = v
                .iter()
                .fold((f32::MAX, f32::MIN), |(l, h), pt| (l.min(pt[1]), h.max(pt[1])));
            let st_rel = p.soft_tissue_profile(&VoluntaryFlex::RELAXED);
            let st_mm = p.soft_tissue_profile(&VoluntaryFlex::MOST_MUSCULAR);
            let arm_rel = st_rel.region(SoftTissueRegion::UpperArms);
            let arm_mm = st_mm.region(SoftTissueRegion::UpperArms);
            let belly_rel = st_rel.region(SoftTissueRegion::Belly);
            let comma = if idx + 1 < BodyArchetype::ALL.len() { "," } else { "" };
            writeln!(
                json,
                "    {{\"name\":\"{}\",\"mass_kg\":{:.2},\"height_m\":{:.4},\"body_fat\":{:.2},\"tone\":{:.2},\"shoulder_cm\":{:.2},\"chest_cm\":{:.2},\"waist_cm\":{:.2},\"hips_cm\":{:.2},\"arm_stiffness_relaxed\":{:.3},\"arm_stiffness_flexed\":{:.3},\"belly_hang_relaxed\":{:.3},\"upper_arm_firmness_relaxed\":{:.3},\"upper_arm_firmness_flexed\":{:.3}}}{comma}",
                arch.name(),
                p.mass_kg,
                hi - lo,
                p.recipe.body_fat,
                p.recipe.layers.tone,
                p.tape.cm(BodyArea::ShoulderWidth),
                p.tape.cm(BodyArea::Chest),
                p.tape.cm(BodyArea::Waist),
                p.tape.cm(BodyArea::Hips),
                arm_rel.stiffness,
                arm_mm.stiffness,
                belly_rel.hang,
                arm_rel.firmness,
                arm_mm.firmness,
            )
            .unwrap();
        }
        json.push_str("  ],\n  \"flex_deltas\": [\n");
        let stance = fit_stance();
        for (idx, (label, bf, mass, preset_name, preset)) in [
            ("lean_double_biceps", 0.10, 78.0, "double_biceps", VoluntaryFlex::DOUBLE_BICEPS),
            ("high_fat_double_biceps", 0.35, 96.0, "double_biceps", VoluntaryFlex::DOUBLE_BICEPS),
            ("lean_most_muscular", 0.10, 78.0, "most_muscular", VoluntaryFlex::MOST_MUSCULAR),
            ("high_fat_most_muscular", 0.35, 96.0, "most_muscular", VoluntaryFlex::MOST_MUSCULAR),
        ]
        .iter()
        .enumerate()
        {
            let r = PersonRecipe {
                seed: 3,
                sex: 1.0,
                height_m: 1.80,
                mass_kg: Some(*mass),
                body_fat: *bf,
                variety: 0.0,
                ..PersonRecipe::default()
            };
            let p = Person::new(&r).expect("person");
            let rig = p.muscle_rig();
            let mats = p.bone_matrices(&stance).expect("mats");
            let rest = p.skin(&mats);
            let flexed = rig.bulge_with_flex(&mats, &rest, preset);
            let bicep_mm = peak_group_bulge_mm(&rig, &rest, &flexed, "biceps");
            let pec_mm = peak_group_bulge_mm(&rig, &rest, &flexed, "pecs");
            let abs_mm = peak_group_bulge_mm(&rig, &rest, &flexed, "abs");
            let vol_ratio = mesh_volume(&flexed, p.triangles()) / mesh_volume(&rest, p.triangles());
            let comma = if idx + 1 < 4 { "," } else { "" };
            writeln!(
                json,
                "    {{\"case\":\"{label}\",\"pose\":\"{preset_name}\",\"body_fat\":{bf:.2},\"bicep_peak_mm\":{bicep_mm:.2},\"pec_peak_mm\":{pec_mm:.2},\"abs_peak_mm\":{abs_mm:.2},\"volume_ratio\":{vol_ratio:.4}}}{comma}"
            )
            .unwrap();
        }
        json.push_str("  ]\n}\n");
        let path = std::path::Path::new("/tmp/amok-photoreal-assets/body_biomechanics_metrics.json");
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create assets dir");
        }
        std::fs::write(path, json).expect("write metrics json");
    }
}
