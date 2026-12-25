// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Wrinkles that grow where a face's own muscles fold its skin.
//!
//! Skin creases across the way it is squeezed. [`SqueezeField`] moves the
//! average head by one [`Habit`] at a time (smiling, frowning, ...) and
//! measures, everywhere on the face, how much the skin shortens and in which
//! direction. [`Creases::grow`] then walks lines across that direction, evenly
//! spaced, starting where the squeeze is strongest. Nothing is drawn by hand:
//! crow's feet, brow furrows and lip lines come out where they do in people.
//!
//! [`Creases::set`] says how deep each line is now: what the years left behind
//! ([`FaceAge`]), and what the muscles do at this moment. So the same lines
//! that a smile makes at 25 stay at 60.
//!
//! All places are in centimetres on the mean head, so lines stay with the skin.

use std::collections::HashMap;
use std::sync::OnceLock;

use bevy_math::{IVec3, Mat3, Vec3};
use foreplay_people::FaceMuscles;
use foreplay_people::basis::Basis;

use super::FaceAge;
use crate::face_detail::fbm;
use crate::face_space::vertex_normals;
use crate::face_tissue::FaceTissue;

/// Something a face does again and again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Habit {
    Smile,
    Frown,
    Raise,
    Squint,
    Purse,
    Downturn,
    /// Not a muscle: the neck bends, all day long.
    Nod,
}

impl Habit {
    pub const ALL: [Self; 7] =
        [Self::Smile, Self::Frown, Self::Raise, Self::Squint, Self::Purse, Self::Downturn, Self::Nod];

    fn muscles(self) -> FaceMuscles {
        let both = [1.0; 2];
        let none = FaceMuscles::default();
        match self {
            Self::Smile => FaceMuscles { zygomaticus_major: both, cheek_raiser: [0.6; 2], ..none },
            Self::Frown => FaceMuscles { corrugator: both, ..none },
            Self::Raise => FaceMuscles { frontalis_inner: both, frontalis_outer: both, ..none },
            Self::Squint => FaceMuscles { orbicularis_oculi: both, cheek_raiser: [0.7; 2], ..none },
            Self::Purse => FaceMuscles { orbicularis_oris: both, lip_press: [0.4; 2], ..none },
            Self::Downturn => FaceMuscles { depressor_anguli_oris: both, mentalis: 0.8, ..none },
            Self::Nod => none,
        }
    }

    /// How hard a face does this now, `[left, right]`.
    #[must_use]
    pub fn now(self, m: &FaceMuscles) -> [f32; 2] {
        std::array::from_fn(|k| {
            let v = match self {
                Self::Smile => m.zygomaticus_major[k],
                Self::Frown => m.corrugator[k].max(0.6 * m.levator_labii_alaeque_nasi[k]),
                Self::Raise => 0.5 * (m.frontalis_inner[k] + m.frontalis_outer[k]),
                Self::Squint => m.orbicularis_oculi[k].max(0.7 * m.cheek_raiser[k]),
                Self::Purse => m.orbicularis_oris[k].max(0.6 * m.lip_press[k]).max(0.5 * m.funnel[k]),
                Self::Downturn => m.depressor_anguli_oris[k].max(0.7 * m.mentalis),
                Self::Nod => 0.0,
            };
            v.clamp(0.0, 1.2)
        })
    }
}

/// Symmetric 3x3: xx, yy, zz, xy, xz, yz.
type Tensor = [f32; 6];

fn add(t: &mut Tensor, u: &Tensor, w: f32) {
    for (a, b) in t.iter_mut().zip(u) {
        *a += b * w;
    }
}

fn outer(d: Vec3, s: f32) -> Tensor {
    [d.x * d.x * s, d.y * d.y * s, d.z * d.z * s, d.x * d.y * s, d.x * d.z * s, d.y * d.z * s]
}

/// Strongest squeeze within the plane of `n`: its strength and direction.
fn main_way(t: &Tensor, n: Vec3) -> (f32, Vec3) {
    let m = Mat3::from_cols(
        Vec3::new(t[0], t[3], t[4]),
        Vec3::new(t[3], t[1], t[5]),
        Vec3::new(t[4], t[5], t[2]),
    );
    let x = n.cross(if n.y.abs() > 0.8 { Vec3::X } else { Vec3::Y }).normalize_or(Vec3::X);
    let y = n.cross(x);
    let (a, b, c) = (x.dot(m * x), x.dot(m * y), y.dot(m * y));
    let mid = 0.5 * (a + c);
    let r = (0.25 * (a - c) * (a - c) + b * b).sqrt();
    let turn = 0.5 * (2.0 * b).atan2(a - c);
    // Skin pressed from every side alike has no way to fold.
    let (most, least) = (mid + r, mid - r);
    ((most - 0.35 * least.max(0.0)).max(0.0), x * turn.cos() + y * turn.sin())
}

/// How each habit squeezes the skin of the average face.
#[derive(Debug)]
pub struct SqueezeField {
    at: Vec<Vec3>,
    normal: Vec<Vec3>,
    squeeze: Vec<[Tensor; Habit::ALL.len()]>,
    grid: HashMap<IVec3, Vec<u32>>,
    /// The strongest squeeze of each habit.
    most: [f32; Habit::ALL.len()],
}

const CELL: f32 = 1.0;

pub(super) fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

pub(super) fn cell(p: Vec3, size: f32) -> IVec3 {
    (p / size).floor().as_ivec3()
}

impl SqueezeField {
    /// Measured once, on first use.
    #[must_use]
    pub fn builtin() -> &'static Self {
        static FIELD: OnceLock<SqueezeField> = OnceLock::new();
        FIELD.get_or_init(Self::measure)
    }

    fn measure() -> Self {
        let basis = Basis::builtin();
        let base: Vec<Vec3> = basis.base.iter().map(|&p| Vec3::from(p) * 100.0).collect();
        let tris = &basis.triangles;
        let all_n = vertex_normals(&base, tris);
        // The skin of the face, ears to ears, and the front of the neck.
        let skin = |i: usize| {
            let p = base[i];
            p.y > 141.0 && p.y < 173.0 && p.z > if p.y < 150.0 { 1.5 } else { 3.5 }
        };
        let tissue = FaceTissue::AVERAGE;
        let shapes = tissue.shapes(&basis.base, 1.0);
        let mut sum = vec![[[0.0; 6]; Habit::ALL.len()]; base.len()];
        let mut area = vec![0.0_f32; base.len()];
        for (k, habit) in Habit::ALL.into_iter().enumerate() {
            let mut moved = vec![[0.0; 3]; base.len()];
            shapes.add_into(&mut moved, &tissue.weights(&habit.muscles()), 1.0);
            for t in tris {
                let i = t.map(|i| i as usize);
                if !i.iter().all(|&i| skin(i)) {
                    continue;
                }
                let [a, b, c] = i.map(|i| base[i]);
                let [da, db, dc] = i.map(|i| Vec3::from(moved[i]) * 100.0);
                let (e1, e2) = (b - a, c - a);
                let n = e1.cross(e2);
                let twice = n.length();
                if twice < 1e-6 {
                    continue;
                }
                let n = n / twice;
                let x = e1.normalize();
                let y = n.cross(x);
                // In-plane stretch: F maps the flat triangle to the moved one.
                let (x1, x2, y2) = (e1.length(), e2.dot(x), e2.dot(y));
                let (f1, f2) = (e1 + db - da, e2 + dc - da);
                let fx = f1 / x1;
                let fy = (f2 - fx * x2) / y2;
                let (cxx, cxy, cyy) = (fx.dot(fx), fx.dot(fy), fy.dot(fy));
                let mid = 0.5 * (cxx + cyy);
                let r = (0.25 * (cxx - cyy).powi(2) + cxy * cxy).sqrt();
                let turn = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
                let mut out = [0.0; 6];
                for (l, a) in [(mid + r, turn), (mid - r, turn + std::f32::consts::FRAC_PI_2)] {
                    let short = (1.0 - l.max(0.0).sqrt()).clamp(0.0, 0.6);
                    add(&mut out, &outer(x * a.cos() + y * a.sin(), short), 1.0);
                }
                if habit == Habit::Nod {
                    let p = (a + b + c) / 3.0;
                    let up = (Vec3::Y - n * n.y).normalize_or(Vec3::Y);
                    let near = ((150.5 - p.y) / 1.5).clamp(0.0, 1.0) * ((p.z + 1.0) / 6.0).clamp(0.0, 1.0);
                    out = outer(up, 0.2 * near);
                }
                if habit == Habit::Frown {
                    // The brows are pulled together, so the skin between them folds
                    // upright: at the inner end of each brow, and nowhere else.
                    let p = (a + b + c) / 3.0;
                    let side = (Vec3::X - n * n.x).normalize_or(Vec3::X);
                    let near = (-((p.x.abs() - 0.95) / 0.6).powi(2)).exp() * smooth((p.y - 162.9) / 0.8) * (1.0 - smooth((p.y - 164.9) / 1.1));
                    out = outer(side, (out[0] + out[1] + out[2]).max(0.02) * near);
                }
                if habit == Habit::Raise {
                    // The forehead muscle's fibres run straight up, so the skin
                    // over it folds in long level lines, arched a little over
                    // each brow. It leaves a gap low down in the
                    // middle, where the frown has its place.
                    let p = (a + b + c) / 3.0;
                    let lean = 0.17 * (p.x.abs() * 0.95).cos() * p.x.signum() * smooth(p.x.abs() / 0.8);
                    let up = Vec3::Y - Vec3::X * lean;
                    let up = (up - n * n.dot(up)).normalize_or(Vec3::Y);
                    let gap = (1.0 - smooth((p.x.abs() - 1.3) / 1.0)) * (1.0 - smooth((p.y - 166.0) / 0.8));
                    out = outer(up, (out[0] + out[1] + out[2]) * (1.0 - gap));
                }
                for i in i {
                    add(&mut sum[i][k], &out, twice);
                    if k == 0 {
                        area[i] += twice;
                    }
                }
            }
        }
        let mut field = Self {
            at: Vec::new(),
            normal: Vec::new(),
            squeeze: Vec::new(),
            grid: HashMap::new(),
            most: [0.0; Habit::ALL.len()],
        };
        for i in (0..base.len()).filter(|&i| area[i] > 0.0) {
            field.grid.entry(cell(base[i], CELL)).or_default().push(field.at.len() as u32);
            field.at.push(base[i]);
            field.normal.push(all_n[i]);
            field.squeeze.push(sum[i].map(|t| t.map(|v| v / area[i])));
        }
        for k in 0..Habit::ALL.len() {
            let mut all: Vec<f32> = (0..field.at.len())
                .map(|i| main_way(&field.squeeze[i][k], field.normal[i]).0)
                .collect();
            all.sort_by(f32::total_cmp);
            field.most[k] = all[all.len() * 98 / 100].max(1e-4);
        }
        field
    }

    /// The skin nearest `p`: the place, its normal, and a habit's squeeze
    /// there (strength against its strongest, and direction).
    #[must_use]
    pub fn at(&self, p: Vec3, facing: Vec3, habit: Habit) -> Option<(Vec3, Vec3, f32, Vec3)> {
        const REACH: f32 = 0.9;
        let k = habit as usize;
        let c = cell(p, CELL);
        let (mut t, mut n, mut w, mut off) = ([0.0; 6], Vec3::ZERO, 0.0, Vec3::ZERO);
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    for &i in self.grid.get(&(c + IVec3::new(x, y, z))).into_iter().flatten() {
                        let i = i as usize;
                        let d2 = (self.at[i] - p).length_squared();
                        let same = self.normal[i].dot(facing);
                        if d2 > REACH * REACH || same < 0.2 {
                            continue;
                        }
                        let own = (1.0 - d2 / (REACH * REACH)).powi(2) * same;
                        add(&mut t, &self.squeeze[i][k], own);
                        n += self.normal[i] * own;
                        off += self.at[i] * own;
                        w += own;
                    }
                }
            }
        }
        if w < 1e-3 {
            return None;
        }
        let n = n.normalize_or(facing);
        let (s, d) = main_way(&t.map(|v| v / w), n);
        let p = p - n * (p - off / w).dot(n);
        Some((p, n, s / self.most[k], d))
    }
}

/// What the skin is like at a place on the mean head: how far apart its folds
/// lie (cm), how wide they are (half, cm) and how deep they get in an old
/// face (mm). Thin skin folds small.
#[must_use]
pub fn skin_make(p: Vec3) -> [f32; 3] {
    let x = p.x.abs();
    let spot = |cx: f32, cy: f32, rx: f32, ry: f32| {
        let d = ((x - cx) / rx).powi(2) + ((p.y - cy) / ry).powi(2);
        (-d * d).exp()
    };
    let front = ((p.z - 5.0) / 3.0).clamp(0.0, 1.0);
    let neck = ((151.0 - p.y) / 2.0).clamp(0.0, 1.0);
    let brow = ((p.y - 164.4) / 0.9).clamp(0.0, 1.0);
    let places = [
        // Cheeks and everything else.
        (0.12, [0.62, 0.062, 0.50]),
        // Neck.
        (6.0 * neck, [1.9, 0.110, 0.95]),
        // Forehead.
        (4.0 * brow, [1.15, 0.078, 0.62]),
        // Between the brows.
        (9.0 * spot(0.0, 164.6, 1.5, 1.6) * front, [1.5, 0.080, 0.70]),
        // Lids, and just below them.
        (6.0 * spot(3.3, 161.7, 2.1, 1.25) * front, [0.23, 0.034, 0.26]),
        // Outside the eye.
        (5.0 * spot(5.7, 161.9, 1.4, 1.9), [0.42, 0.055, 0.80]),
        // Nose.
        (6.0 * spot(0.0, 160.8, 1.4, 2.2) * front, [0.36, 0.035, 0.20]),
        // Around the mouth.
        (5.0 * spot(0.0, 155.7, 3.0, 2.5) * front, [0.38, 0.052, 0.66]),
        // Chin.
        (3.0 * spot(0.0, 152.2, 2.2, 1.0) * front, [0.6, 0.07, 0.55]),
    ];
    let all: f32 = places.iter().map(|p| p.0).sum();
    std::array::from_fn(|k| places.iter().map(|p| p.0 * p.1[k]).sum::<f32>() / all)
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Node {
    pub p: Vec3,
    pub n: Vec3,
    /// The squeeze here, 0 .. 1, already uneven along the line.
    pub pull: f32,
    pub width: f32,
    /// Millimetres in an old face.
    pub deep: f32,
    /// What the years left, against `deep`.
    pub rest: f32,
    /// Millimetres now.
    pub now: f32,
}

#[derive(Debug, Clone)]
pub(super) struct Line {
    pub habit: Habit,
    /// 0 the first to appear .. 1 the last.
    pub rank: f32,
    pub nodes: std::ops::Range<usize>,
}

/// One face's wrinkles.
#[derive(Debug, Clone, Default)]
pub struct Creases {
    pub(super) lines: Vec<Line>,
    pub(super) nodes: Vec<Node>,
    /// Pieces (by their first node) that reach into each cell.
    grid: HashMap<IVec3, Vec<u32>>,
}

const GRID: f32 = 0.35;
/// How far a crease bends the skin beside it, in widths.
pub(super) const REACH: f32 = 4.6;

/// How the lines of a habit run.
struct Run {
    /// How far they wander, and how quickly (per cm).
    sway: [f32; 2],
    /// How much of the last step's direction the next one keeps.
    steady: f32,
    /// Shorter lines (cm) do not form.
    least: f32,
    /// Over how much of its length (cm) a line fades out at both ends.
    fade: f32,
    /// How deep the finer lines in between are; 0 for none.
    between: f32,
}

impl Habit {
    const fn run(self) -> Run {
        match self {
            // Thick skin over a broad muscle: few lines, long and nearly level.
            Self::Raise => Run { sway: [0.38, 0.5], steady: 0.8, least: 2.6, fade: 1.9, between: 0.35 },
            Self::Frown => Run { sway: [0.15, 0.6], steady: 0.85, least: 1.0, fade: 0.9, between: 0.0 },
            _ => Run { sway: [0.6, 1.5], steady: 0.65, least: 0.4, fade: 0.8, between: 0.45 },
        }
    }
}

struct Dice(u32);

impl Dice {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9);
        let mut h = self.0;
        h = (h ^ (h >> 16)).wrapping_mul(0x85eb_ca6b);
        h = (h ^ (h >> 13)).wrapping_mul(0xc2b2_ae35);
        ((h ^ (h >> 16)) >> 8) as f32 / (1u32 << 24) as f32
    }
}

/// Lines already there, for keeping a distance.
#[derive(Default)]
struct Taken(HashMap<IVec3, Vec<Vec3>>);

impl Taken {
    fn put(&mut self, p: Vec3) {
        self.0.entry(cell(p, 1.0)).or_default().push(p);
    }
    fn free(&self, p: Vec3, far: f32) -> bool {
        let r = far.ceil() as i32;
        let c = cell(p, 1.0);
        (-r..=r).all(|x| {
            (-r..=r).all(|y| {
                (-r..=r).all(|z| {
                    self.0
                        .get(&(c + IVec3::new(x, y, z)))
                        .is_none_or(|v| v.iter().all(|q| q.distance_squared(p) > far * far))
                })
            })
        })
    }
}

/// How deep a fold that the muscles make gets, against an old one: older skin
/// has less to spring back with.
pub(super) fn slack(age: &FaceAge) -> f32 {
    0.32 + 0.75 * age.lines.clamp(0.0, 1.5)
}

impl Creases {
    /// Grows every line a face with this `seed` can get. None shows until
    /// [`Creases::set`].
    #[must_use]
    pub fn grow(seed: u32) -> Self {
        let field = SqueezeField::builtin();
        let mut out = Self::default();
        let mut dice = Dice(seed ^ 0xa9e5);
        for habit in Habit::ALL {
            let mut taken = Taken::default();
            // Strong first, then finer lines between them.
            for (pass, (gap, thin)) in [(1.0, 1.0), (0.52, habit.run().between)].into_iter().enumerate() {
                if thin <= 0.0 {
                    continue;
                }
                let mut starts: Vec<(f32, Vec3, Vec3)> = Vec::new();
                for i in 0..field.at.len() {
                    for _ in 0..2 {
                        let jump = Vec3::new(dice.f() - 0.5, dice.f() - 0.5, dice.f() - 0.5) * 0.6;
                        let luck = 0.75 + 0.5 * dice.f();
                        let Some((p, n, s, _)) = field.at(field.at[i] + jump, field.normal[i], habit) else { continue };
                        if s > 0.22 {
                            starts.push((s.min(1.0) * luck, p, n));
                        }
                    }
                }
                starts.sort_by(|a, b| b.0.total_cmp(&a.0));
                let first = out.lines.len();
                for (_, p, n) in starts {
                    let far = skin_make(p)[0] * gap;
                    if !taken.free(p, far) {
                        continue;
                    }
                    if let Some(line) = out.walk(field, habit, p, n, gap, thin, &taken, seed) {
                        for i in line.nodes.clone() {
                            taken.put(out.nodes[i].p);
                        }
                        out.lines.push(line);
                    }
                }
                let count = (out.lines.len() - first).max(1) as f32;
                for (i, l) in out.lines[first..].iter_mut().enumerate() {
                    l.rank = if pass == 0 { 0.6 * i as f32 / count } else { 0.35 + 0.65 * i as f32 / count };
                }
            }
        }
        for l in &out.lines {
            for i in l.nodes.start..l.nodes.end - 1 {
                let (a, b) = (out.nodes[i], out.nodes[i + 1]);
                let reach = Vec3::splat(REACH * 1.3 * a.width.max(b.width));
                let (lo, hi) = (cell(a.p.min(b.p) - reach, GRID), cell(a.p.max(b.p) + reach, GRID));
                for x in lo.x..=hi.x {
                    for y in lo.y..=hi.y {
                        for z in lo.z..=hi.z {
                            out.grid.entry(IVec3::new(x, y, z)).or_default().push(i as u32);
                        }
                    }
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn walk(&mut self, field: &SqueezeField, habit: Habit, start: Vec3, facing: Vec3, gap: f32, thin: f32, taken: &Taken, seed: u32) -> Option<Line> {
        const STEP: f32 = 0.09;
        let run = habit.run();
        let salt = seed ^ (habit as u32).wrapping_mul(0x9e37);
        let node = |p: Vec3, n: Vec3, s: f32| {
            let [_, width, deep] = skin_make(p);
            // No line is evenly deep, and some break off and start again.
            let uneven = 0.8 + 0.6 * fbm(p * 0.8, 2, salt ^ 0x11);
            let gone = smooth((fbm(p * 0.6 + Vec3::splat(3.0), 2, salt ^ 0x12) + 0.55) / 0.5);
            Node {
                p,
                n,
                pull: s.min(1.0) * gone,
                width: width * (0.55 + 0.45 * thin),
                deep: deep * thin * uneven.clamp(0.25, 1.5),
                rest: 0.0,
                now: 0.0,
            }
        };
        let mut ways = [Vec::new(), Vec::new()];
        for (k, way) in ways.iter_mut().enumerate() {
            let sign = if k == 0 { 1.0 } else { -1.0 };
            let (mut p, mut n) = (start, facing);
            let mut last = Vec3::ZERO;
            for step in 0..140 {
                let Some((q, m, s, squeeze)) = field.at(p, n, habit) else { break };
                if s < 0.14 {
                    break;
                }
                // Off the edge of the skin, or folding back on itself.
                if way.last().is_some_and(|l: &Node| (q - l.p).dot(last) < 0.4 * STEP) {
                    break;
                }
                (p, n) = (q, m);
                if step > 0 && !taken.free(p, skin_make(p)[0] * gap * 0.55) {
                    break;
                }
                let mut d = n.cross(squeeze).normalize_or(Vec3::X);
                if last == Vec3::ZERO {
                    d *= sign * if d.dot(Vec3::new(1.0, 0.7, 0.3)) < 0.0 { -1.0 } else { 1.0 };
                } else {
                    if d.dot(last) < 0.0 {
                        d = -d;
                    }
                    if d.dot(last) < 0.5 {
                        break;
                    }
                    d = (last * run.steady + d * (1.0 - run.steady)).normalize();
                }
                last = d;
                if step > 0 || k == 0 {
                    way.push(node(p, n, s));
                }
                // Skin has a grain of its own.
                let sway = run.sway[0] * fbm(p * run.sway[1], 2, salt ^ 0x13);
                p += (d + n.cross(d) * sway).normalize() * STEP;
            }
        }
        let [on, back] = ways;
        if ((on.len() + back.len()) as f32) * STEP < run.least {
            return None;
        }
        let from = self.nodes.len();
        self.nodes.extend(back.into_iter().rev());
        self.nodes.extend(on);
        let count = self.nodes.len() - from;
        for i in 0..count {
            let end = i.min(count - 1 - i) as f32 * STEP;
            self.nodes[from + i].pull *= smooth(end / run.fade);
        }
        Some(Line { habit, rank: 0.0, nodes: from..self.nodes.len() })
    }

    /// Sets the depth of every line: what `age` has left, and what the
    /// muscles fold right now.
    pub fn set(&mut self, age: &FaceAge, muscles: &FaceMuscles) {
        let slack = slack(age);
        for l in &self.lines {
            let set_in = age.set_in(l.habit);
            let now = l.habit.now(muscles);
            for node in &mut self.nodes[l.nodes.clone()] {
                // Weak spots join in later, so a line grows longer with age.
                let shows = |much: f32| {
                    let t = ((much - 0.62 * l.rank - 0.34 * (1.0 - node.pull)) / 0.5).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t) * much.min(1.0).powf(0.6) * (0.5 + 0.5 * node.pull)
                };
                let left = (node.p.x / 1.2 + 0.5).clamp(0.0, 1.0);
                let doing = now[1] + (now[0] - now[1]) * left;
                let rest = shows(set_in);
                let fold = shows(1.15 * doing) * slack;
                node.rest = rest;
                node.now = node.deep * (rest * rest + fold * fold).sqrt().min(1.6);
            }
        }
    }

    /// Height (mm, negative in a crease) at a rest place with normal `n`, and
    /// how it changes per centimetre along the skin.
    #[must_use]
    pub fn relief(&self, p: Vec3, n: Vec3) -> (f32, Vec3) {
        let Some(near) = self.grid.get(&cell(p, GRID)) else { return (0.0, Vec3::ZERO) };
        let (mut low, mut low_by) = (0.0_f32, Vec3::ZERO);
        let (mut rim, mut rim_by) = (0.0_f32, Vec3::ZERO);
        for &i in near {
            let (a, b) = (&self.nodes[i as usize], &self.nodes[i as usize + 1]);
            if a.now.max(b.now) < 0.004 || a.n.dot(n) < 0.3 {
                continue;
            }
            let ab = b.p - a.p;
            let t = ((p - a.p).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
            let mut off = p - (a.p + ab * t);
            off -= n * off.dot(n);
            let (deep, width) = (a.now + (b.now - a.now) * t, a.width + (b.width - a.width) * t);
            // Deeper folds are wider.
            let width = width * (0.7 + 0.5 * deep / a.deep.max(b.deep).max(0.05));
            let d = off.length();
            let u = d / width;
            if u > REACH {
                continue;
            }
            // A crease is sharp at the bottom, and the skin on both sides rolls
            // softly down into it.
            let soft = (u * u + 0.05).sqrt();
            let v = 0.6 * (-1.35 * (soft - 0.2236)).exp();
            let roll = 0.4 * (-u * u / 3.4).exp();
            let h = -deep * (v + roll);
            let way = off / d.max(1e-5);
            if h < low {
                low = h;
                low_by = way * (deep * (v * 1.35 * u / soft + roll * 2.0 * u / 3.4) / width);
            }
            // The skin that went missing stands up beside it.
            let m = (u - 2.9) / 0.8;
            let r = 0.06 * deep * (-m * m).exp();
            if r > rim {
                rim = r;
                rim_by = way * (-2.0 * m / 0.8 * r / width);
            }
        }
        (low + rim, low_by + rim_by)
    }

    /// Every line as places on the mean head (cm) with their depth now (mm).
    pub fn paths(&self) -> impl Iterator<Item = (Habit, Vec<(Vec3, f32)>)> + '_ {
        self.lines.iter().map(|l| (l.habit, self.nodes[l.nodes.clone()].iter().map(|n| (n.p, n.now)).collect()))
    }

    /// Whether any line shows.
    #[must_use]
    pub fn is_smooth(&self) -> bool {
        self.nodes.iter().all(|n| n.now < 0.004)
    }

    /// Total length (cm) of the lines at least `mm` deep, per habit.
    #[must_use]
    pub fn length_cm(&self, habit: Habit, mm: f32) -> f32 {
        let lines = self.lines.iter().filter(|l| l.habit == habit);
        lines
            .flat_map(|l| self.nodes[l.nodes.clone()].windows(2))
            .filter(|w| w[0].now >= mm)
            .map(|w| w[0].p.distance(w[1].p))
            .sum()
    }

    /// The deepest place within `r` cm of `p` (mm).
    #[must_use]
    pub fn deepest(&self, p: Vec3, r: f32) -> f32 {
        self.nodes.iter().filter(|n| n.p.distance(p) < r).map(|n| n.now).fold(0.0, f32::max)
    }
}
