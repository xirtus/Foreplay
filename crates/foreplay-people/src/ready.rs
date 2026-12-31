// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Sewn clothes in a game. [`Dressed`] takes minutes to hang a suit with every
//! fold; [`Ready`] takes the result and wears it from then on for a fraction of
//! a millisecond.
//!
//! Every garment gets a net of a thousand or so knots, a few centimetres
//! apart. The knots follow the bones they lie on, lag behind, swing and settle,
//! keep their distance from each other, and stay outside the skin and outside
//! the clothes beneath. The drawn cloth, with its folds, collar and buttons,
//! rides on the knots as skin rides on bones, so a graphics card can do that
//! part ([`ReadyCloth::holds`]).
//!
//! ```no_run
//! # use foreplay_people::{Dressed, Motion, Person, ready::Ready};
//! # fn go(person: &Person, dressed: &Dressed) -> Result<(), foreplay_people::PersonError> {
//! let worn = Motion::Idle.pose(&person.anatomy, 0.0); // how they stood when `dressed` had settled
//! let mut clothes = Ready::new(person, &worn, dressed)?;
//! std::fs::write("suit.wear", clothes.to_bytes()).ok(); // the slow part never again
//! for k in 0..600 {
//!     let mats = person.bone_matrices(&Motion::Walk.pose(&person.anatomy, k as f32 / 60.0))?;
//!     let skin = person.skin(&mats);
//!     clothes.step(&mats, &skin, 1.0 / 60.0);
//!     let (at, normals) = clothes.cloths[0].mesh();
//! }
//! # Ok(()) }
//! ```

use crate::person::{Person, PersonError};
use crate::share::{each, each_mut, list};
use crate::wardrobe::Dressed;
use bevy_math::{Mat3, Quat, Vec3};
use foreplay_anatomy::pose::{Affine, PoseSpec};
use foreplay_drape::trim::{Piece, Stuff, normals};
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};

/// Metres between knots.
const KNOTS: f32 = 0.032;
/// Times a step that the threads pull the knots back together.
const PULLS: usize = 5;
/// Between two pictures a running foot goes 15 cm, further than a leg is thick: cloth that saw
/// only the pictures would find itself beside the leg. So the body goes no further than this at
/// a time, metres, in at most so many steps.
const STRIDE: f32 = 0.03;
/// A jacket as wide as those for skiing hangs this far off the trousers under it, metres.
const OVER: f32 = 0.12;
/// And so far over the waistband of the trousers it comes to lie on them in a deep bend.
const BENDS: f32 = 0.30;
/// Up to here over the crotch the tail of a jacket hangs free, metres.
const TAIL: f32 = 0.20;
/// So far round the armpit cloth shares the way when an arm is raised, and between the legs when they part, metres.
const GUSSET: f32 = 0.12;
/// So much further cloth gives at the armpit than elsewhere, metres.
const GIVES: f32 = 0.05;
/// So much further the hem of a jacket gives over a raised thigh, metres. Not behind, where it would ride up.
const HEM_GIVES: f32 = 0.08;
/// Folds under another cloth lie this far below its knots, metres.
const PRESSED: f32 = 0.006;
/// What would look through is drawn this far below, metres.
const TUCKED: f32 = 0.008;
/// Cloth that would have to go further than this to get under what is worn over it stays where it is, metres: else what is
/// next to it is torn.
const TUCKS: f32 = 0.045;
/// How often whole drawn triangles are looked at after their corners.
const BETWEEN: usize = 3;
/// Cloth that faces further away than this is another side of the body.
const AWAY: f32 = 0.0;
/// How far they are pushed there in one picture, metres. All at once makes the cloth tremble.
const PRESS: f32 = 0.01;
/// The share of its own movement that cloth loses to what it lies on. Without it a fold between
/// belly and thigh, pushed from both sides, never comes to rest.
const RUBS_SKIN: f32 = 0.9;
const RUBS_CLOTH: f32 = 0.7;
/// The furthest that cloth is pushed off other cloth at once, metres: more, and it trembles where
/// it is squeezed between belly and thighs.
const YIELDS: f32 = 0.010;
const STRIDES: usize = 5;
/// Cloth that would go no further than this has not moved, metres.
const STILL: f32 = 0.002;

/// Lists of different length, one after the other.
#[derive(Clone, Debug, Default, PartialEq)]
struct Lists {
    from: Vec<u32>,
    all: Vec<u32>,
}

impl Lists {
    fn new(lists: &[Vec<u32>]) -> Self {
        let mut s = Self { from: vec![0], all: Vec::new() };
        for l in lists {
            s.all.extend(l);
            s.from.push(s.all.len() as u32);
        }
        s
    }

    fn of(&self, i: u32) -> &[u32] {
        &self.all[self.from[i as usize] as usize..self.from[i as usize + 1] as usize]
    }
}

/// How the points of a surface hang together.
#[derive(Clone, Debug, Default, PartialEq)]
struct Surface {
    tris: Vec<[u32; 3]>,
    /// Neighbours, and triangles, of each point.
    near: Lists,
    fan: Lists,
}

impl Surface {
    fn new(points: usize, tris: &[[u32; 3]]) -> Self {
        let (mut near, mut fan) = (vec![Vec::new(); points], vec![Vec::new(); points]);
        for (n, t) in tris.iter().enumerate() {
            for k in 0..3 {
                fan[t[k] as usize].push(n as u32);
                for j in [t[(k + 1) % 3], t[(k + 2) % 3]] {
                    if !near[t[k] as usize].contains(&j) {
                        near[t[k] as usize].push(j);
                    }
                }
            }
        }
        Self { tris: tris.to_vec(), near: Lists::new(&near), fan: Lists::new(&fan) }
    }

    /// From `j` over the surface to where it is nearest to `p`.
    fn walk(&self, at: &[Vec3], mut j: u32, p: Vec3, most: usize) -> u32 {
        let mut d = at[j as usize].distance_squared(p);
        for _ in 0..most {
            let was = j;
            for n in self.near.of(was) {
                let e = at[*n as usize].distance_squared(p);
                if e < d {
                    (d, j) = (e, *n);
                }
            }
            if j == was {
                break;
            }
        }
        j
    }

    fn out(&self, at: &[Vec3], j: u32) -> Vec3 {
        let mut n = Vec3::ZERO;
        for t in self.fan.of(j) {
            let [a, b, c] = self.tris[*t as usize].map(|i| at[i as usize]);
            n += (b - a).cross(c - a);
        }
        n.normalize_or(Vec3::Y)
    }
}

/// Where one cloth hangs over another: its own knots there, and those of the other.
#[derive(Clone, Debug, Default, PartialEq)]
struct Lap {
    own: Vec<u32>,
    theirs: Vec<u32>,
}

/// A knot must stay `gap` metres outside point `on` of the skin (`under` 0) or
/// of the knots of cloth `under` - 1.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Rest {
    knot: u32,
    under: u32,
    on: u32,
    /// Where that was when it was fitted.
    home: u32,
    gap: f32,
}

/// One garment, or what is sewn on it, ready to draw.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Part {
    /// Its points in [`ReadyCloth::rest`].
    pub from: u32,
    pub count: u32,
    /// Numbered from `from`.
    pub tris: Vec<[u32; 3]>,
}

/// Which triangles of a garment itself hang on each of its knots: those with a corner on it, and those with the ones
/// round it after them. Found when the garment is first worn.
#[derive(Clone, Debug, Default, PartialEq)]
struct Fans {
    /// For so many triangles.
    of: usize,
    own: Lists,
    round: Lists,
}

/// How a garment hangs now: its drawn points and their normals, and which way each triangle of the garment itself faces, its
/// middle, how far its corners are from there, and whether it is clear of the hem.
struct Hung {
    at: Vec<Vec3>,
    normals: Vec<Vec3>,
    faces: Vec<(Vec3, Vec3, f32, bool)>,
}

/// One garment that is being worn.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReadyCloth {
    net: Surface,
    /// Pairs of knots and how far they are from each other.
    threads: Vec<([u32; 2], f32)>,
    /// Knots on both sides of a thread, and how near they may come: cloth bends, but not to a point.
    struts: Vec<([u32; 2], f32)>,
    /// Knots where the garment was fitted.
    fitted: Vec<Vec3>,
    outs: Vec<Vec3>,
    /// The bones the knots follow.
    ride: Rider,
    /// 0 lies close, 1 hangs free.
    loose: Vec<f32>,
    /// How far each may get from where the bones would have it, metres.
    reach: Vec<f32>,
    rests: Vec<Rest>,
    /// One for each cloth that is worn under this.
    laps: Vec<Lap>,
    /// Metres to the hem.
    hem: Vec<f32>,
    /// Drawn points where the garment was fitted, and their normals.
    pub rest: Vec<Vec3>,
    pub rest_normals: Vec<Vec3>,
    /// The knots that carry each drawn point, and how much: four, as for bones.
    pub holds: Vec<([u16; 4], [f32; 4])>,
    /// The garment itself, then its trims.
    pub parts: Vec<Part>,
    /// Drawn points of a number sewn flat on the garment: which, the corners of the triangle it
    /// lies on, their shares, and how far over it.
    flat: Vec<([u32; 4], [f32; 4])>,
    at: Vec<Vec3>,
    speed: Vec<Vec3>,
    goal: Vec<Vec3>,
    turn: Vec<Quat>,
    fans: Fans,
    /// As it is drawn now: the points, their normals and which triangles are left out.
    seen: Option<(Vec<Vec3>, Vec<Vec3>, Vec<bool>)>,
}

/// A person's sewn clothes, inner ones first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ready {
    pub cloths: Vec<ReadyCloth>,
    skin: Surface,
    started: bool,
    beat: bool,
    body: Vec<Vec3>,
}

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn nearest(at: &[Vec3], p: Vec3, of: impl Fn(usize) -> bool) -> Option<(f32, u32)> {
    let mut best: Option<(f32, u32)> = None;
    for (i, q) in at.iter().enumerate() {
        let d = q.distance_squared(p);
        if best.is_none_or(|b| d < b.0) && of(i) {
            best = Some((d, i as u32));
        }
    }
    best.map(|(d, i)| (d.sqrt(), i))
}

/// The shortest way over the surface from any of `from` (by whose number) to every point within `far`.
fn reach(at: &[Vec3], s: &Surface, from: &[u32], far: f32, done: &mut [(f32, u32)]) {
    #[derive(PartialEq)]
    struct Next(f32, u32);
    impl Eq for Next {}
    impl Ord for Next {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            o.0.total_cmp(&self.0)
        }
    }
    impl PartialOrd for Next {
        fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(o))
        }
    }
    let mut open = BinaryHeap::new();
    for i in from {
        open.push(Next(0.0, *i));
    }
    while let Some(Next(d, i)) = open.pop() {
        if d > done[i as usize].0 {
            continue;
        }
        let who = done[i as usize].1;
        for j in s.near.of(i) {
            let e = d + at[i as usize].distance(at[*j as usize]);
            if e < far && e < done[*j as usize].0 {
                done[*j as usize] = (e, who);
                open.push(Next(e, *j));
            }
        }
    }
}

fn lap(cloths: &mut [ReadyCloth]) {
    for i in 0..cloths.len() {
        let (under, rest) = cloths.split_at_mut(i);
        rest[0].laps_over(under);
    }
}

fn apply(m: &Affine, p: Vec3) -> Vec3 {
    let row = |r: &[f32; 4]| r[0] * p.x + r[1] * p.y + r[2] * p.z + r[3];
    Vec3::new(row(&m[0]), row(&m[1]), row(&m[2]))
}

fn undo(m: &Affine, p: Vec3) -> Vec3 {
    let col = |k: usize| Vec3::new(m[0][k], m[1][k], m[2][k]);
    Mat3::from_cols(col(0), col(1), col(2)).inverse() * (p - col(3))
}

/// Which bones are an arm or a hand, from the shoulder on.
fn arm_bones(person: &Person) -> Vec<bool> {
    (0..person.anatomy.bones().len()).map(|i| {
        person.anatomy.bone_name(i).is_some_and(|n| ["humerus", "ulna", "radius", "carpal", "metacarpal", "phalanx", "finger", "thumb"].iter().any(|a| n.starts_with(a)))
    }).collect()
}

/// For each bone the one that cloth hangs from which the legs only push: the pelvis for the legs.
fn legs_to_hips(person: &Person) -> Vec<u32> {
    let bones = person.anatomy.bones();
    let thighs = ["femur.L", "femur.R"].map(|n| foreplay_anatomy::pose::bone_index(&person.anatomy, n));
    (0..bones.len()).map(|b| {
        let mut at = b;
        loop {
            let up = bones[at].parent as usize;
            if thighs.contains(&Some(at)) && up < bones.len() {
                return up as u32;
            }
            if up >= bones.len() {
                return b as u32;
            }
            at = up;
        }
    }).collect()
}

impl Ready {
    /// Takes over the clothes as they hang on `person` standing in `pose`.
    ///
    /// # Errors
    /// As [`Person::pose`].
    pub fn new(person: &Person, pose: &PoseSpec, d: &Dressed) -> Result<Self, PersonError> {
        let mats = person.bone_matrices(pose)?;
        let body: Vec<Vec3> = person.skin(&mats).iter().map(|p| Vec3::from(*p)).collect();
        let mut s = Self { skin: Surface::new(body.len(), person.triangles()), ..Self::default() };
        for w in &d.worn {
            let at = &d.cloth.at[w.point..w.point + w.sewn.at.len()];
            let hem: Vec<f32> = w.sewn.edge.iter().map(|e| e[0]).collect();
            let c = ReadyCloth::new(person, &mats, &body, &s, at, &w.sewn.tris, &hem);
            s.cloths.push(c);
        }
        lap(&mut s.cloths);
        s.body = body;
        s.leave_out_covered();
        Ok(s)
    }

    /// Cloth well under other cloth is not drawn, and near the edge of what is drawn it lies
    /// deeper, so that a fold of a shirt never looks through the sleeve of a coat.
    fn leave_out_covered(&mut self) {
        for i in 0..self.cloths.len() {
            let (c, over) = self.cloths.split_at_mut(i + 1);
            let c = &mut c[i];
            let covered: Vec<bool> = c.rest.iter().map(|p| {
                over.iter().any(|o| {
                    let hit = nearest(&o.fitted, *p, |_| true);
                    hit.is_some_and(|(d, k)| d < 0.10 && o.hem[k as usize] > 0.045 && (o.fitted[k as usize] - *p).dot(o.outs[k as usize]) > -0.012)
                })
            }).collect();
            for ((p, n), h) in c.rest.iter_mut().zip(&c.rest_normals).zip(&covered) {
                *p -= *n * if *h { 0.007 } else { 0.0 };
            }
            c.parts[0].tris.retain(|t| !t.iter().all(|k| covered[*k as usize]));
        }
    }

    /// Sews `trims` (collars, buttons, pockets: [`crate::closet::Garment::finish`]) on garment `which`.
    pub fn sew_on(&mut self, which: usize, trims: &[Piece]) {
        self.sew(which, trims.iter().map(|t| (t, None)));
    }

    /// As [`Self::sew_on`], each point of a piece to the point of the garment that is given with it.
    pub fn sew_to(&mut self, which: usize, trims: &[(Piece, Vec<u32>)]) {
        self.sew(which, trims.iter().map(|(t, on)| (t, Some(on.as_slice()))));
    }

    fn sew<'a>(&mut self, which: usize, trims: impl Iterator<Item = (&'a Piece, Option<&'a [u32]>)>) {
        let c = &mut self.cloths[which];
        let own = c.parts[0].count as usize;
        for (t, on) in trims {
            let from = c.rest.len() as u32;
            for (k, (p, n)) in t.at.iter().zip(normals(&t.at, &t.tris)).enumerate() {
                if t.stuff == Stuff::Numeral {
                    let on = c.parts[0].tris.iter().map(|t| (t, within(*p, t.map(|i| c.rest[i as usize])))).min_by(|a, b| a.1.1.total_cmp(&b.1.1));
                    if let Some((t, (w, _))) = on {
                        c.flat.push(([c.rest.len() as u32, t[0], t[1], t[2]], [w.x, w.y, w.z, 0.0035]));
                    }
                }
                let to = on.map_or_else(|| nearest(&c.rest[..own], *p, |_| true).map(|x| x.1), |on| on.get(k).copied());
                let hold = to.map_or(([0; 4], [1.0, 0.0, 0.0, 0.0]), |i| c.holds[i as usize]);
                c.rest.push(*p);
                c.rest_normals.push(n);
                c.holds.push(hold);
            }
            c.parts.push(Part { from, count: t.at.len() as u32, tris: t.tris.clone() });
        }
    }

    /// Follows the body for `dt` seconds: the matrices of [`Person::bone_matrices`] and the skin
    /// that [`Person::skin`] makes of them. The first time, after a jump, or with `dt` 0, the
    /// clothes hang at rest there. With `dt` 0 and nothing moved that carries them, they stay as they are.
    pub fn step(&mut self, mats: &[Affine], skin: &[[f32; 3]], dt: f32) {
        let mut goals: Vec<Vec<Vec3>> = each(&self.cloths, |c| c.ride.on(mats));
        let far = self.cloths.iter().zip(&goals).flat_map(|(c, g)| c.goal.iter().zip(g).step_by(7)).map(|(a, b)| a.distance_squared(*b)).fold(0.0, f32::max).sqrt();
        // One moment may be drawn twice, as by a film that steps the game and then takes its picture, and in
        // between only a finger may have bent.
        if self.started && dt <= 0.0 && far < STILL && self.body.len() == skin.len() {
            return;
        }
        let fresh = !self.started || dt <= 0.0 || far > 0.35 || self.body.len() != skin.len();
        self.started = true;
        self.beat = !self.beat;
        let n = if fresh { 1 } else { ((far / STRIDE).ceil() as usize).clamp(1, STRIDES) };
        if fresh {
            self.body = skin.iter().map(|p| Vec3::from(*p)).collect();
        }
        let dt = dt.min(1.0 / 30.0) / n as f32;
        for left in (1..=n).rev() {
            let share = 1.0 / left as f32;
            if !fresh {
                self.body.iter_mut().zip(skin).for_each(|(b, p)| *b += (Vec3::from(*p) - *b) * share);
            }
            for i in 0..self.cloths.len() {
                let (under, rest) = self.cloths.split_at_mut(i);
                let c = &mut rest[0];
                if left == 1 {
                    c.finds(under, self.beat);
                }
                let goal = if left == 1 { std::mem::take(&mut goals[i]) } else { c.goal.iter().zip(&goals[i]).map(|(a, b)| a.lerp(*b, share)).collect() };
                c.step(goal, &self.skin, &self.body, under, fresh, dt);
            }
        }
        for i in 1..self.cloths.len() {
            let (under, rest) = self.cloths.split_at_mut(i);
            rest[0].presses(under);
        }
        let hung = each_mut(&mut self.cloths, |c| {
            c.turns(fresh);
            c.hung()
        });
        let all: Vec<usize> = (0..self.cloths.len()).collect();
        let tucked = each(&all, |&i| {
            let (mut at, normals) = (hung[i].at.clone(), hung[i].normals.clone());
            let gone = self.tuck(i, &mut at, &normals, &hung);
            (at, normals, gone)
        });
        for (c, seen) in self.cloths.iter_mut().zip(tucked) {
            c.seen = Some(seen);
        }
    }

    /// Garment `which` as it is drawn after [`Self::step`]: its points, their normals, and of each of its triangles, part by
    /// part, whether to leave it out.
    #[must_use]
    pub fn drawn(&self, which: usize) -> (Vec<Vec3>, Vec<Vec3>, Vec<bool>) {
        let c = &self.cloths[which];
        c.seen.clone().unwrap_or_else(|| {
            let (at, normals) = c.mesh();
            (at, normals, vec![false; c.parts.iter().map(|p| p.tris.len()).sum()])
        })
    }

    /// Lays drawn points of garment `which` under the garments over it where they look through: a
    /// pocket is thicker than cloth, and between knots a fold may be higher than at them. Says of each of its triangles, part
    /// by part, whether to leave it out: it is covered, or stuck in a fold.
    /// `hung` are all garments.
    fn tuck(&self, which: usize, at: &mut [Vec3], normals: &[Vec3], hung: &[Hung]) -> Vec<bool> {
        let c = &self.cloths[which];
        let mut gone = vec![false; c.parts.iter().map(|p| p.tris.len()).sum()];
        if which + 1 == self.cloths.len() {
            return gone;
        }
        // What lies well under other cloth is not drawn at all.
        let mut drawn = vec![false; at.len()];
        c.parts.iter().flat_map(|p| p.tris.iter().flatten().map(|i| (p.from + i) as usize)).for_each(|i| drawn[i] = true);
        for (over, Hung { at: shown, faces, .. }) in self.cloths[which + 1..].iter().zip(&hung[which + 1..]) {
            let Some(lap) = over.laps.get(which) else { continue };
            let low = lap.own.iter().fold(Vec3::MAX, |a, k| a.min(over.at[*k as usize])) - 0.08;
            let high = lap.own.iter().fold(Vec3::MIN, |a, k| a.max(over.at[*k as usize])) + 0.08;
            // All of it that is there, also where it hangs clear of the cloth below.
            let middle: Vec<(Vec3, u32)> = over.at.iter().copied().zip(0..).filter(|(p, _)| p.cmpge(low).all() && p.cmple(high).all()).collect();
            let mut near = vec![u32::MAX; c.at.len()];
            for k in &lap.theirs {
                let p = c.at[*k as usize];
                if p.cmplt(low).any() || p.cmpgt(high).any() {
                    continue;
                }
                near[*k as usize] = middle.iter().map(|(q, j)| (q.distance_squared(p), *j)).filter(|d| d.0 < 0.08 * 0.08).min_by(|a, b| a.0.total_cmp(&b.0)).map_or(u32::MAX, |d| d.1);
                let j = near[*k as usize];
                // Far enough below: nothing here can look through.
                if j != u32::MAX && (p - over.at[j as usize]).dot(over.net.out(&over.at, j)) < -0.03 {
                    near[*k as usize] = u32::MAX;
                }
            }
            // The cloth as it is drawn: in a sharp fold that is not quite where its knots are.
            let tris = &over.parts[0].tris;
            let knot = |i: u32| over.holds[i as usize].0[0] as usize;
            let mut outs = vec![Vec3::ZERO; over.at.len()];
            middle.iter().for_each(|(_, j)| outs[*j as usize] = over.net.out(&over.at, *j));
            // The points of the cloth as drawn, each with its knot.
            let mut points: Vec<(Vec3, u32)> = tris.iter().flatten().map(|i| (shown[*i as usize], *i)).filter(|(p, _)| p.cmpge(low).all() && p.cmple(high).all()).collect();
            points.sort_unstable_by_key(|m| m.1);
            points.dedup_by_key(|m| m.1);
            points.iter_mut().for_each(|m| m.1 = knot(m.1) as u32);
            // How far to push `p`, a place on the cloth by point `i`, under the cloth over it; none where it may look out.
            let push = |p: Vec3, i: usize| {
                let j = near[c.holds[i].0[0] as usize];
                if j == u32::MAX {
                    return None;
                }
                let deep = (p - over.at[j as usize]).dot(outs[j as usize]) < -0.02;
                let mut found: ((f32, Option<Vec3>), f32, f32) = ((0.07f32.powi(2), None), 0.07, 0.0);
                let look = |(best, far, steep): &mut ((f32, Option<Vec3>), f32, f32), t: &u32| {
                    let (out, mid, wide, clear) = faces[*t as usize];
                    let high = (p - mid).dot(out);
                    if p.distance_squared(mid) >= (wide + *far) * (wide + *far) || high * high >= best.0 || out.dot(normals[i]) < AWAY {
                        return;
                    }
                    let beside = within(p - out * high, tris[*t as usize].map(|i| shown[i as usize])).1;
                    // Two that meet in a crease are as near as each other there: the one that faces the point
                    // more squarely knows on which side of the cloth it is.
                    let off = high * high + beside;
                    if off < best.0 - 1e-7 || (off < best.0 + 1e-7 && high.abs() > *steep) {
                        *steep = high.abs();
                        // Beyond the hem it may look out.
                        let covered = beside < 0.003 * 0.003 || (clear && beside < 0.03 * 0.03);
                        *best = (off, covered.then(|| out * (high + TUCKED).max(0.0)));
                        *far = best.0.sqrt();
                    }
                };
                over.fans.round.of(j).iter().for_each(|t| look(&mut found, t));
                // In a sharp fold the cloth there may be drawn elsewhere: then what is drawn nearest, if that
                // takes no more than a small push.
                if found.0.1.is_none() && !deep {
                    let (mut least, mut nearest) = (0.04f32.powi(2), None);
                    for (q, k) in &points {
                        let d = q.distance_squared(p);
                        if d < least {
                            (least, nearest) = (d, Some(*k));
                        }
                    }
                    let mut there = found;
                    nearest.iter().flat_map(|k| over.fans.own.of(*k)).for_each(|t| look(&mut there, t));
                    if there.0.1.is_some_and(|m| m.length() < 0.02) {
                        found = there;
                    }
                }
                let best = found.0;
                // Behind its knot already: it may stand out a little, but no more than that.
                if deep { best.1.filter(|m: &Vec3| m.length() < TUCKED + 0.005).or(Some(Vec3::ZERO)) } else { best.1 }
            };
            let (mut under, mut moved) = (vec![false; at.len()], vec![false; at.len()]);
            let pushes: Vec<Option<Vec3>> = list(at.len(), 256, |i| if drawn[i] { push(at[i], i).filter(|m| m.length() < TUCKS) } else { None });
            for (i, p) in at.iter_mut().enumerate() {
                if let Some(by) = pushes[i] {
                    *p -= by;
                    (under[i], moved[i]) = (true, by != Vec3::ZERO);
                }
            }
            let mut all: Vec<(usize, [usize; 3])> = c.parts.iter().flat_map(|p| p.tris.iter().map(|t| t.map(|i| (p.from + i) as usize))).enumerate().collect();
            // Where a pocket or a button is covered it need not be drawn: what it is sewn on is there too.
            let own = c.parts[0].tris.len();
            all.iter().filter(|(n, t)| *n >= own && t.iter().any(|i| under[*i])).for_each(|(n, _)| gone[*n] = true);
            all.retain(|(n, t)| *n < own && t.iter().all(|i| under[*i]));
            // The corners are under it, but where the cloth over it folds inwards the middle may not be.
            for round in 1..=BETWEEN {
                let mut by = vec![Vec3::ZERO; at.len()];
                for (n, t) in all.iter().filter(|(_, t)| t.iter().any(|i| moved[*i])) {
                    let [a, b, d] = t.map(|i| at[i]);
                    for (p, k) in [(a, 0), (b, 1), (d, 2), ((a + b + d) / 3.0, 0), ((a + b) / 2.0, 0), ((b + d) / 2.0, 1), ((d + a) / 2.0, 2)] {
                        let Some(m) = push(p, t[k]).filter(|m| m.length_squared() > TUCKED * TUCKED) else { continue };
                        // Between two walls of a fold, out of one is into the other.
                        if round == BETWEEN {
                            gone[*n] = true;
                            break;
                        }
                        for i in t {
                            if m.length_squared() > by[*i].length_squared() {
                                by[*i] = m;
                            }
                        }
                    }
                }
                at.iter_mut().zip(&by).for_each(|(p, m)| *p -= *m);
                moved = by.iter().map(|m| *m != Vec3::ZERO).collect();
            }
        }
        gone
    }

    /// Which triangles of a shoe come through the trouser leg that hangs over it, well above its hem. None of a shoe that is
    /// worn over the trousers.
    pub(crate) fn pierced(&self, at: &[Vec3], tris: &[[u32; 3]]) -> Vec<bool> {
        let low = at.iter().fold(Vec3::MAX, |a, p| a.min(*p)) - 0.03;
        let high = at.iter().fold(Vec3::MIN, |a, p| a.max(*p)) + 0.03;
        let mut through = vec![false; at.len()];
        for c in self.cloths.iter().filter(|c| c.at.iter().zip(&c.hem).any(|(p, h)| *h > 0.03 && p.cmpge(low).all() && p.cmple(high).all())) {
            let shown = c.mesh().0;
            // The corners of each triangle that is near, which way it faces, its middle, how far they are from
            // there, and whether it is clear of the hem.
            let near: Vec<([Vec3; 3], Vec3, Vec3, f32, bool)> = c.parts[0].tris.iter().filter_map(|t| {
                let q = t.map(|i| shown[i as usize]);
                let mid = (q[0] + q[1] + q[2]) / 3.0;
                (mid.cmpge(low).all() && mid.cmple(high).all()).then(|| {
                    let wide = q.iter().map(|p| p.distance_squared(mid)).fold(0.0, f32::max).sqrt();
                    let clear = t.iter().all(|i| c.hem[c.holds[*i as usize].0[0] as usize] > 0.03);
                    (q, (q[1] - q[0]).cross(q[2] - q[0]).normalize_or_zero(), mid, wide, clear)
                })
            }).collect();
            // How far each point stands out of the cloth, where that is near and clear of its hem.
            let out: Vec<Option<f32>> = at.iter().map(|p| {
                let mut best = (0.03f32.powi(2), 0.0, false);
                for (q, face, mid, wide, clear) in &near {
                    let high = (*p - *mid).dot(*face);
                    if p.distance_squared(*mid) >= (wide + best.0.sqrt()).powi(2) || high * high >= best.0 {
                        continue;
                    }
                    let off = high * high + within(*p - *face * high, *q).1;
                    if off < best.0 {
                        best = (off, high, *clear);
                    }
                }
                best.2.then_some(best.1)
            }).collect();
            let over = out.iter().flatten().filter(|h| **h > 0.0).count();
            if over * 2 < out.iter().flatten().count() {
                through.iter_mut().zip(&out).for_each(|(t, h)| *t |= h.is_some_and(|h| h > -0.003));
            }
        }
        tris.iter().map(|t| t.iter().any(|i| through[*i as usize])).collect()
    }

    /// How far each of these points of the skin has come out of the clothes over it, metres;
    /// below 0 it is inside. For tests: it looks at every knot.
    #[must_use]
    pub fn bare(&self, of: &[u32]) -> Vec<f32> {
        let outs: Vec<Vec<Vec3>> = self.cloths.iter().map(|c| normals(&c.at, &c.net.tris)).collect();
        of.iter().map(|i| {
            let p = self.body[*i as usize];
            let face = self.skin.out(&self.body, *i);
            // Not the cloth of the thigh behind a bent knee, which faces the calf.
            let near: Vec<(f32, f32)> = self.cloths.iter().zip(&outs).filter_map(|(c, out)| {
                let (d, k) = nearest(&c.at, p, |k| out[k].dot(face) > 0.2)?;
                Some((d, (p - c.at[k as usize]).dot(out[k as usize])))
            }).collect();
            let least = near.iter().map(|n| n.0).fold(f32::MAX, f32::min);
            near.iter().filter(|n| n.0 < least + 0.02).map(|n| n.1).fold(f32::MAX, f32::min)
        }).collect()
    }

    /// Lays each garment a little closer where another hangs over it, up to `by` metres and none
    /// at that one's hem, so that trousers stay inside a shirt when somebody sits down. After
    /// [`Self::sew_on`].
    pub fn lay_layers(&mut self, by: f32) {
        for i in 0..self.cloths.len() {
            let (c, over) = self.cloths[i..].split_first_mut().expect("one at least");
            for (p, n) in c.rest.iter_mut().zip(&c.rest_normals) {
                let deep = over
                    .iter()
                    .flat_map(|o| o.fitted.iter().zip(&o.outs).zip(&o.hem))
                    .filter(|((k, out), _)| (**k - *p).length_squared() < 0.05 * 0.05 && (**k - *p).dot(**out) > -0.01 && out.dot(*n) > 0.3)
                    .map(|(_, h)| *h)
                    .fold(0.0, f32::max);
                *p -= *n * (by * ((deep - 0.004) / 0.04).clamp(0.0, 1.0));
            }
        }
    }

    /// Skin that is well under the clothes and need not be drawn, per point.
    #[must_use]
    pub fn covers(&self, person: &Person, fitted_skin: &[[f32; 3]]) -> Vec<bool> {
        // A loose shirt hangs a hand's breadth off the flanks: that far in, nobody sees the skin.
        // But one may look up a skirt.
        let mut all = vec![false; fitted_skin.len()];
        let mut some = all.clone();
        // Under a shirt and inside trousers as well: to see that, one would have to look up under
        // the shirt and then down into the waistband.
        let mut first: Vec<*const ReadyCloth> = vec![std::ptr::null(); all.len()];
        let mut twice = Vec::new();
        self.over(person, fitted_skin, 0.11, 0.002, |c, i, j, far| {
            if c.hem[i] > 0.005 && far < 0.042 {
                if first[j].is_null() {
                    first[j] = c;
                } else if !std::ptr::eq(first[j], c) {
                    twice.push(j as u32);
                }
            }
            some[j] |= c.hem[i] > 0.03;
            all[j] |= c.hem[i] >= 0.055 + 2.0 * (far - 0.042).max(0.0) && (far < 0.042 || c.reach[i] < 1.0);
        });
        // The same for a few centimetres above the waistband, as long as the shirt covers them well.
        for _ in 0..8 {
            twice.iter().for_each(|j| all[*j as usize] = true);
            twice = twice.iter().flat_map(|j| self.skin.near.of(*j)).copied().filter(|j| some[*j as usize] && !all[*j as usize]).collect();
        }
        // A few points left over in the middle of hidden skin would only look through. The
        // skin at a tear in the cloth stays.
        let mut done = all.clone();
        for i in 0..all.len() {
            let mut island = vec![i as u32];
            let mut next = 0;
            while !done[i] && next < island.len() {
                for j in self.skin.near.of(island[next]) {
                    if !all[*j as usize] && !island.contains(j) {
                        island.push(*j);
                    }
                }
                next += 1;
                if island.len() > 60 {
                    break;
                }
            }
            if !done[i] && island.len() <= 60 {
                let covered = island.iter().all(|j| some[*j as usize]);
                for j in island {
                    done[j as usize] = true;
                    all[j as usize] = covered;
                }
            }
        }
        all
    }

    /// How far in from the nearest hem cloth lies over each point of the skin, metres; 0 only
    /// where none does. Cloth counts when it is within `near` and no more than `inside` the skin.
    #[must_use]
    pub fn lies_under(&self, person: &Person, fitted_skin: &[[f32; 3]], near: f32, inside: f32) -> Vec<f32> {
        let mut deep = vec![0.0f32; fitted_skin.len()];
        self.over(person, fitted_skin, near, inside, |c, i, j, _| deep[j] = deep[j].max(c.hem[i].max(1e-4)));
        deep
    }

    /// Calls `f` with every knot that lies over a point of the skin, and how far off it is.
    fn over(&self, person: &Person, fitted_skin: &[[f32; 3]], near: f32, inside: f32, mut f: impl FnMut(&ReadyCloth, usize, usize, f32)) {
        let of_arm = arm_bones(person);
        let share = |b: &[u32; 4], w: &[f32; 4]| (0..4).filter(|k| of_arm[b[*k] as usize]).map(|k| w[k]).sum::<f32>();
        let skin_arm: Vec<f32> = person.body.bones.iter().zip(&person.body.weights).map(|(b, w)| share(b, w)).collect();
        for c in &self.cloths {
            for (i, (k, n)) in c.fitted.iter().zip(&c.outs).enumerate() {
                let cloth_arm = share(&c.ride.bones[i], &c.ride.shares[i]);
                for (j, p) in fitted_skin.iter().enumerate() {
                    let to = *k - Vec3::from(*p);
                    // an arm that hangs beside a shirt is not under it
                    if to.length_squared() < near * near && to.dot(*n) > -inside && (skin_arm[j] - cloth_arm).abs() < 0.6 {
                        f(c, i, j, to.length());
                    }
                }
            }
        }
    }
}

/// The shares of the corners of `t` in the point of it that is nearest to `p`, about, and how far
/// that is, squared.
fn within(p: Vec3, [a, b, c]: [Vec3; 3]) -> (Vec3, f32) {
    let (u, v, d) = (b - a, c - a, p - a);
    let (uu, uv, vv, du, dv) = (u.dot(u), u.dot(v), v.dot(v), d.dot(u), d.dot(v));
    let all = (uu * vv - uv * uv).max(1e-14);
    let (s, t) = ((du * vv - dv * uv) / all, (dv * uu - du * uv) / all);
    let w = Vec3::new(1.0 - s - t, s, t).max(Vec3::ZERO);
    let w = w / w.element_sum();
    (w, (a * w.x + b * w.y + c * w.z).distance_squared(p))
}

/// How many edges a cloth has that go round a waist, a leg or an arm.
fn openings(at: &[Vec3], tris: &[[u32; 3]]) -> usize {
    let mut open = HashSet::new();
    for t in tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if !open.remove(&[b, a]) {
                open.insert([a, b]);
            }
        }
    }
    // In order, so that it counts the same every time.
    let mut open: Vec<[u32; 2]> = open.into_iter().collect();
    open.sort_unstable();
    let next: BTreeMap<u32, u32> = open.iter().map(|e| (e[0], e[1])).collect();
    let mut seen = HashSet::new();
    let mut n = 0;
    for from in next.keys() {
        let (mut i, mut long) = (*from, 0.0);
        while seen.insert(i) {
            let Some(j) = next.get(&i) else { break };
            long += at[i as usize].distance(at[*j as usize]);
            i = *j;
        }
        n += usize::from(long > 0.20);
    }
    n
}

impl ReadyCloth {
    fn new(person: &Person, mats: &[Affine], body: &[Vec3], worn: &Ready, at: &[Vec3], tris: &[[u32; 3]], hem: &[f32]) -> Self {
        let fine = Surface::new(at.len(), tris);
        // Knots: first along the hems, which show most, then everywhere.
        let mut order: Vec<u32> = (0..at.len() as u32).collect();
        order.sort_by_key(|i| (hem[*i as usize] > 0.004, i.wrapping_mul(2_654_435_761)));
        let mut done = vec![(f32::MAX, u32::MAX); at.len()];
        let mut knots: Vec<u32> = Vec::new();
        for i in order {
            if done[i as usize].0 == f32::MAX {
                done[i as usize] = (0.0, knots.len() as u32);
                knots.push(i);
                reach(at, &fine, &[i], KNOTS, &mut done);
            }
        }
        let own: Vec<u32> = done.iter().map(|d| d.1).collect();
        let fitted: Vec<Vec3> = knots.iter().map(|i| at[*i as usize]).collect();
        // Where three knots meet there is a triangle of the net.
        let mut seen = HashSet::new();
        let mut net = Vec::new();
        let mut threads = HashSet::new();
        for t in tris {
            let k = t.map(|i| own[i as usize]);
            for (a, b) in [(k[0], k[1]), (k[1], k[2]), (k[2], k[0])] {
                if a != b {
                    threads.insert([a.min(b), a.max(b)]);
                }
            }
            if k[0] != k[1] && k[1] != k[2] && k[0] != k[2] {
                let mut s = k;
                s.sort_unstable();
                if seen.insert(s) {
                    net.push(k);
                }
            }
        }
        let mut threads: Vec<[u32; 2]> = threads.into_iter().collect();
        threads.sort_unstable();
        let mut near = vec![Vec::new(); knots.len()];
        for [a, b] in &threads {
            near[*a as usize].push(*b);
            near[*b as usize].push(*a);
        }
        let net = Surface { near: Lists::new(&near), ..Surface::new(knots.len(), &net) };
        let mut sides: HashMap<[u32; 2], Vec<u32>> = HashMap::new();
        for t in &net.tris {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                sides.entry([a.min(b), a.max(b)]).or_default().push(t[(k + 2) % 3]);
            }
        }
        let mut struts: Vec<([u32; 2], f32)> = sides.values().filter(|s| s.len() == 2 && s[0] != s[1]).map(|s| ([s[0].min(s[1]), s[0].max(s[1])], 0.80 * fitted[s[0] as usize].distance(fitted[s[1] as usize]))).collect();
        struts.sort_by_key(|s| s.0);
        let fine_out = normals(at, tris);
        let outs: Vec<Vec3> = knots.iter().map(|i| fine_out[*i as usize]).collect();

        // What lies beneath, and how far.
        let hip = foreplay_anatomy::pose::bone_index(&person.anatomy, "femur.L").map_or(Vec3::Y * 0.87, |i| {
            let h = person.anatomy.bones()[i].head;
            apply(&mats[i], Vec3::from([h[0], h[1], h[2]]))
        });
        let crotch = hip.y - 0.07;
        let mut lies = Self::lies_on(person, mats, body, &worn.skin.tris, &fitted, &outs);
        // A skirt spans from leg to leg, hangs from the hips, and the legs only push it.
        // Halfway down to its hem that is one tube, and trousers are two, however the wearer stands.
        let hem_at = fitted.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        let half = (crotch - 0.03).min((crotch + hem_at) * 0.5);
        let mut left: Vec<bool> = fitted.iter().map(|p| p.y < half).collect();
        let all = left.iter().filter(|l| **l).count();
        let mut tubes = Vec::new();
        for i in 0..left.len() {
            let (mut tube, mut open) = (Vec::new(), vec![i as u32]);
            while let Some(k) = open.pop() {
                if std::mem::take(&mut left[k as usize]) {
                    tube.push(k as usize);
                    open.extend(net.near.of(k));
                }
            }
            if tube.len() * 10 > all {
                tubes.push(tube);
            }
        }
        // A wide hem comes near the other leg too, but the whole tube goes with the leg that is in it.
        if tubes.len() > 1 {
            let faces = normals(body, &worn.skin.tris);
            for tube in &tubes {
                let of_left = |i: &usize| lies[*i].is_some_and(|h| body[h.1 as usize].x > 0.0);
                let side = tube.iter().filter(|i| of_left(i)).count() * 2 > tube.len();
                let wrong: Vec<usize> = tube.iter().copied().filter(|i| of_left(i) != side).collect();
                for i in wrong {
                    let fits = |j: usize| (body[j].x > 0.0) == side && body[j].y < crotch;
                    lies[i] = nearest(body, fitted[i], |j| fits(j) && faces[j].dot(outs[i]) > 0.2).or_else(|| nearest(body, fitted[i], fits));
                }
            }
        }
        let mut rests = Vec::new();
        let mut far = Vec::with_capacity(knots.len());
        let mut on = Vec::with_capacity(knots.len());
        let of_arm = arm_bones(person);
        let sleeve = |j: usize| (0..4).filter(|k| of_arm[person.body.bones[j][*k] as usize]).map(|k| person.body.weights[j][k]).sum::<f32>() > 0.5;
        let tops: Vec<f32> = worn.cloths.iter().map(|c| c.fitted.iter().map(|p| p.y).fold(f32::MIN, f32::max)).collect();
        for (i, p) in fitted.iter().enumerate() {
            let mut rest = |under: usize, points: &[Vec3], s: &Surface, hit: Option<(f32, u32)>, most: f32| {
                if let Some((d, j)) = hit.filter(|h| h.0 < most) {
                    let off = (*p - points[j as usize]).dot(s.out(points, j));
                    rests.push(Rest { knot: i as u32, under: under as u32, on: j, home: j, gap: if under > 0 { off.clamp(0.008, 0.012) } else { off.min(0.012) } });
                    let _ = d;
                }
            };
            let first = lies[i];
            rest(0, body, &worn.skin, first, 0.30);
            // Between the legs either can come and push.
            if p.y < crotch && p.x.abs() < 0.30 {
                let side = first.is_some_and(|h| body[h.1 as usize].x > 0.0);
                rest(0, body, &worn.skin, nearest(body, *p, |j| (body[j].x > 0.0) != side && body[j].y < crotch), 0.30);
            }
            for (u, c) in worn.cloths.iter().enumerate() {
                // In a deep bend the front of a jacket comes down on the thighs, though it hangs far
                // above the trousers. Not the sleeves: arms go where they like.
                let top = tops[u];
                let above = p.y > top - 0.05 && p.y < top + BENDS && !first.is_some_and(|h| sleeve(h.1 as usize));
                rest(u + 1, &c.fitted, &c.net, nearest(&c.fitted, *p, |_| true), if above { BENDS } else { OVER });
            }
            let (d, j) = first.unwrap_or((0.0, 0));
            far.push(d);
            on.push(j);
        }

        // Cloth that lies on a limb goes with it; what hangs free goes with the cloth it hangs from.
        let mut shares: Vec<HashMap<u32, f32>> = on.iter().map(|j| {
            let (b, w) = (person.body.bones[*j as usize], person.body.weights[*j as usize]);
            let mut m = HashMap::new();
            (0..4).filter(|k| w[*k] > 0.0).for_each(|k| *m.entry(b[k]).or_insert(0.0) += w[k]);
            m
        }).collect();
        // The seam between the legs of wide shorts hangs lower than that, but they have three hems.
        let trousers = fitted.iter().all(|p| p.y < crotch + 0.45) && openings(at, tris) == 3;
        let skirt = tubes.len() == 1 && !trousers;
        // The tail of a jacket or a shirt hangs too: it does not go up with the thigh of somebody who bends.
        let tails = tubes.is_empty() && !trousers;
        // A short sleeve slides along the arm. A long one is held by its cuff, and what the arm needs comes out of the jacket.
        let elbow = foreplay_anatomy::pose::bone_index(&person.anatomy, "radius.L").map_or(1.1, |i| apply(&mats[i], Vec3::from([0, 1, 2].map(|k| person.anatomy.bones()[i].head[k]))).y);
        let long = tails && on.iter().zip(&fitted).any(|(j, p)| sleeve(*j as usize) && p.y < elbow - 0.08);
        let (from, over) = if long { (0.15, 0.20) } else { (0.10, 0.10) };
        // Behind, it lies on the seat, which goes with the legs.
        let tail: Vec<f32> = on.iter().zip(&fitted).map(|(j, p)| if tails && !sleeve(*j as usize) { smooth((p.z - hip.z + from) / over) } else { 0.0 }).collect();
        let hips = legs_to_hips(person);
        for (m, free) in shares.iter_mut().zip(&tail) {
            for (b, w) in std::mem::take(m) {
                *m.entry(b).or_insert(0.0) += w * (1.0 - free);
                *m.entry(hips[b as usize]).or_insert(0.0) += w * free;
            }
        }
        let mut sure: Vec<f32> = far.iter().zip(&fitted).map(|(d, p)| {
            let hangs = if skirt { smooth((crotch + 0.13 - p.y) / 0.12) } else { 0.0 };
            (1.0 - 0.96 * smooth((d - 0.018) / 0.07)) * (1.0 - 0.97 * hangs)
        }).collect();
        // Under the arm a sleeve meets the side of the body: one knot goes with the arm, the next with the ribs, and when
        // the arm is raised all of that way would come out of the cloth between them. Between the legs one goes with the
        // left, the next with the right. It comes out of all the cloth round there.
        let moves = |b: usize| match (trousers, person.anatomy.bone_name(b)) {
            (true, Some(n)) if hips[b] as usize != b => if n.ends_with(".L") { 1.0 } else { -1.0 },
            (false, _) if long && of_arm[b] => 1.0,
            _ => 0.0,
        };
        let goes: Vec<f32> = shares.iter().map(|m| m.iter().map(|(b, w)| w * moves(*b as usize)).sum()).collect();
        let border: Vec<u32> = threads.iter().filter(|[a, b]| (goes[*a as usize] - goes[*b as usize]).abs() > 0.5).flatten().copied().collect();
        let mut way = vec![(f32::MAX, u32::MAX); knots.len()];
        border.iter().for_each(|i| way[*i as usize].0 = 0.0);
        reach(&fitted, &net, &border, GUSSET, &mut way);
        // Not up the front of trousers: loose there, they come through a jacket in a deep bend.
        let gusset: Vec<f32> = way.iter().zip(&fitted).map(|((d, _), p)| (1.0 - smooth(d / GUSSET)) * if trousers { 1.0 - smooth((p.y - crotch) / 0.06) } else { 1.0 }).collect();
        sure.iter_mut().zip(&gusset).for_each(|(s, g)| *s *= (1.0 - g).powi(3));
        // Elsewhere what hangs asks what lies close; here each neighbor counts the same, so that the way is shared out evenly.
        let asks: Vec<f32> = sure.iter().zip(&gusset).map(|(s, g)| s.max(*g) + 0.02).collect();
        let first = shares.clone();
        for round in 0..90 {
            shares = (0..knots.len()).map(|i| {
                let ns = net.near.of(i as u32);
                // at first also evened out where it lies close
                let keep = if round < 5 { sure[i] * 0.5 } else { sure[i] };
                let mut m: HashMap<u32, f32> = HashMap::new();
                let (mine, from) = if round < 5 { (&shares[i], &shares) } else { (&first[i], &shares) };
                mine.iter().for_each(|(b, w)| *m.entry(*b).or_insert(0.0) += w * keep);
                let mut all = 0.0;
                ns.iter().for_each(|j| all += asks[*j as usize]);
                for j in ns {
                    let k = (1.0 - keep) * asks[*j as usize] / all;
                    from[*j as usize].iter().for_each(|(b, w)| *m.entry(*b).or_insert(0.0) += w * k);
                }
                m
            }).collect();
        }
        let mut ride = Rider::default();
        shares.iter().zip(&fitted).for_each(|(m, p)| ride.hang(m, *p, mats));
        let mut loose: Vec<f32> = far.iter().map(|d| smooth((d - 0.008) / 0.055)).collect();
        for _ in 0..4 {
            loose = (0..loose.len()).map(|i| {
                let ns = net.near.of(i as u32);
                0.5 * loose[i] + 0.5 * ns.iter().map(|j| loose[*j as usize]).sum::<f32>() / ns.len().max(1) as f32
            }).collect();
        }

        // The drawn points hang on the knots round them, as far as those are along the cloth: straight across, a knot of
        // the other leg or of the sleeve can be nearer.
        let mut round: Vec<Vec<(f32, u32)>> = vec![Vec::new(); at.len()];
        for (j, i) in (0..).zip(&knots) {
            let mut far = vec![(f32::MAX, u32::MAX); at.len()];
            far[*i as usize].0 = 0.0;
            reach(at, &fine, &[*i], 2.0 * KNOTS, &mut far);
            round.iter_mut().zip(&far).filter(|(_, d)| d.0 < 2.0 * KNOTS).for_each(|(l, d)| l.push(((1.0 - d.0 / (2.0 * KNOTS)).powi(3), j)));
        }
        let holds = round.into_iter().zip(&own).map(|(mut l, k)| {
            l.sort_by(|a, b| b.0.total_cmp(&a.0));
            if l.is_empty() {
                l.push((1.0, *k));
            }
            // the fifth fades out, so that nothing jumps from one point to the next
            let least = l.get(4).map_or(0.0, |x| x.0);
            l.iter_mut().for_each(|x| x.0 -= least * 0.999);
            l.resize(4, (0.0, 0));
            let all: f32 = l.iter().map(|x| x.0).sum();
            ([0, 1, 2, 3].map(|j| l[j].1 as u16), [0, 1, 2, 3].map(|j| l[j].0 / all))
        }).collect();
        let n = knots.len();
        Self {
            fans: Fans::default(),
            net,
            threads: threads.into_iter().map(|e| (e, fitted[e[0] as usize].distance(fitted[e[1] as usize]))).collect(),
            struts,
            outs,
            ride,
            // A trouser leg swings round the leg but never leaves it; a skirt flies.
            reach: loose.iter().zip(&fitted).zip(&tail).zip(&gusset).map(|(((l, p), tail), gusset)| {
                if skirt && p.y < crotch + 0.13 {
                    return 10.0;
                }
                let hem = if long { smooth((p.z - hip.z + 0.12) / 0.08) * smooth((crotch + 0.32 - p.y) / 0.16) } else { 0.0 };
                0.02 + 0.05 * l + if trousers { 0.0 } else { GIVES * gusset } + HEM_GIVES * hem + 0.2 * tail * smooth((crotch + TAIL + 0.06 - p.y) / 0.12)
            }).collect(),
            loose,
            rests,
            laps: Vec::new(),
            hem: knots.iter().map(|i| hem[*i as usize]).collect(),
            rest: at.to_vec(),
            rest_normals: fine_out,
            holds,
            flat: Vec::new(),
            parts: vec![Part { from: 0, count: at.len() as u32, tris: tris.to_vec() }],
            at: fitted.clone(),
            goal: fitted.clone(),
            fitted,
            speed: vec![Vec3::ZERO; n],
            turn: vec![Quat::IDENTITY; n],
            seen: None,
        }
    }

    /// The point of the skin that each knot lies on. An arm that hangs beside a shirt or a hip is
    /// near too, but only a sleeve goes all the way round it.
    fn lies_on(person: &Person, mats: &[Affine], body: &[Vec3], tris: &[[u32; 3]], fitted: &[Vec3], outs: &[Vec3]) -> Vec<Option<(f32, u32)>> {
        let of_arm = arm_bones(person);
        let arm: Vec<bool> = person.body.bones.iter().zip(&person.body.weights).map(|(b, w)| (0..4).filter(|k| of_arm[b[*k] as usize]).map(|k| w[k]).sum::<f32>() > 0.5).collect();
        let shoulder = foreplay_anatomy::pose::bone_index(&person.anatomy, "humerus.L").map_or(1.4, |i| {
            let h = person.anatomy.bones()[i].head;
            apply(&mats[i], Vec3::from([h[0], h[1], h[2]])).y
        });
        let faces = normals(body, tris);
        let on = |i: usize, arms: bool| {
            let fits = |j: usize| arms || !arm[j];
            nearest(body, fitted[i], |j| fits(j) && faces[j].dot(outs[i]) > 0.2).filter(|h| h.0 < 0.30).or_else(|| nearest(body, fitted[i], fits))
        };
        // What ends below the shoulders has no sleeves: wide pants beside a hand are not on it.
        let sleeves = fitted.iter().any(|p| p.y > shoulder - 0.15);
        let mut lies: Vec<_> = (0..fitted.len()).map(|i| on(i, sleeves)).collect();
        let on_arm: Vec<usize> = (0..fitted.len()).filter(|i| lies[*i].is_some_and(|h| arm[h.1 as usize])).collect();
        for i in &on_arm {
            let (p, out) = (fitted[*i], outs[*i]);
            // The arms hang. Up at the shoulder a sleeve is open to the shirt.
            let round = p.y > shoulder - 0.12 || on_arm.iter().any(|k| {
                let off = fitted[*k] - p;
                off.y.abs() < 0.05 && off.length_squared() < 0.25 * 0.25 && off.dot(out) < -(0.8 * off.length()).max(0.04) && outs[*k].dot(out) < -0.3
            });
            if !round {
                lies[*i] = on(*i, false);
            }
        }
        lies
    }

    fn step(&mut self, goal: Vec<Vec3>, skin: &Surface, body: &[Vec3], under: &[Self], fresh: bool, dt: f32) {
        let was = std::mem::replace(&mut self.goal, goal);
        let before = self.at.clone();
        let mut held = vec![false; self.at.len()];
        for i in 0..self.at.len() {
            let g = self.goal[i];
            if fresh {
                self.at[i] = g;
                continue;
            }
            // Close cloth is dragged along, free cloth swings.
            let w = std::f32::consts::TAU * (13.0 * (1.0 - self.loose[i]).powi(2) + 1.7);
            let k = 2.0 * 0.32 * w;
            // most of the drag is by the cloth round it, a little by the air
            let with = (g - was[i]) / dt * 0.93;
            let v = self.speed[i] + ((g - self.at[i]) * w * w + (with - self.speed[i]) * k) * dt / (1.0 + k * dt + w * w * dt * dt);
            self.at[i] += v * dt;
        }
for round in 0..PULLS {
            for ([a, b], long) in &self.threads {
                let (a, b) = (*a as usize, *b as usize);
                let d = self.at[b] - self.at[a];
                let l = d.length().max(1e-6);
                // cloth does not stretch, but gives way when pushed together
                let k = if l > *long { 0.5 } else { 0.20 };
                let m = d * (k * (l - long) / l);
                self.at[a] += m;
                self.at[b] -= m;
            }
            for ([a, b], least) in &self.struts {
                let (a, b) = (*a as usize, *b as usize);
                let d = self.at[b] - self.at[a];
                let l = d.length().max(1e-6);
                if l < *least {
                    let m = d * (0.35 * (l - least) / l);
                    self.at[a] += m;
                    self.at[b] -= m;
                }
            }
            if round % 2 == 0 {
                for ((p, g), far) in self.at.iter_mut().zip(&self.goal).zip(&self.reach) {
                    *p = *g + (*p - *g).clamp_length_max(*far);
                }
                for r in &mut self.rests {
                    let mut p = self.at[r.knot as usize];
                    if r.under == 0 {
                        // Deep in a knee that shoots forward, the nearest skin is on the wrong side.
                        let n = skin.out(body, r.home);
                        let off = p - body[r.home as usize];
                        let deep = off.dot(n);
                        if deep < 0.0 && (off - n * deep).length_squared() < 0.04 * 0.04 && deep > -0.12 {
                            p += n * (r.gap - deep);
                            self.at[r.knot as usize] = p;
                        }
                    }
                    let (s, points) = if r.under == 0 { (skin, body) } else { let c = &under[r.under as usize - 1]; (&c.net, c.at.as_slice()) };
                    if round == 0 {
                        r.on = s.walk(points, r.on, p, if fresh { 60 } else { 4 });
                    }
                    let q = points[r.on as usize];
                    if q.distance_squared(p) > 0.13 * 0.13 {
                        continue;
                    }
                    let n = s.out(points, r.on);
                    let up = (r.gap - (p - q).dot(n)).clamp(0.0, if r.under == 0 { 0.05 } else { YIELDS });
                    held[r.knot as usize] |= r.under == 0 && up > 0.0;
                    self.at[r.knot as usize] += n * up;
                }
            }
        }
        for i in 0..self.at.len() {
            self.speed[i] = if fresh { Vec3::ZERO } else { ((self.at[i] - before[i]) / dt).clamp_length_max(12.0) };
        }
        if fresh {
            return;
        }
        for i in (0..self.at.len()).filter(|i| held[*i]) {
            self.speed[i] = self.speed[i].lerp((self.goal[i] - was[i]) / dt, RUBS_SKIN);
        }
        for r in self.rests.iter().filter(|r| r.under > 0) {
            let (c, j) = (&under[r.under as usize - 1], r.on as usize);
            if (self.at[r.knot as usize] - c.at[j]).dot(c.net.out(&c.at, r.on)) < r.gap + 0.004 {
                let v = &mut self.speed[r.knot as usize];
                *v = v.lerp(c.speed[j], RUBS_CLOTH);
            }
        }
    }

    /// Which knots lie on which cloth of `under`, and all of that cloth they may come to lie on.
    fn laps_over(&mut self, under: &[Self]) {
        self.laps = under.iter().enumerate().map(|(u, c)| {
            let mut own: Vec<u32> = self.rests.iter().filter(|r| r.under as usize == u + 1).map(|r| r.knot).collect();
            own.dedup();
            // A hem that hangs clear of the cloth below may come down on it far from here.
            let clear = own.iter().any(|k| c.fitted.iter().all(|q| q.distance(self.fitted[*k as usize]) > OVER));
            let reach = if clear { 0.40 } else { OVER + 0.05 };
            let near = |p: Vec3| own.iter().any(|k| self.fitted[*k as usize].distance(p) < reach);
            let theirs = (0..c.fitted.len() as u32).filter(|k| near(c.fitted[*k as usize])).collect();
            Lap { own, theirs }
        }).collect();
    }

    /// In the fold of a hip the way over the cloth from the last place does not lead to the
    /// nearest one. Half of the knots look at a time.
    fn finds(&mut self, under: &[Self], half: bool) {
        for r in self.rests.iter_mut().filter(|r| r.under > 0 && (r.knot % 2 == 0) == half) {
            let u = r.under as usize - 1;
            let p = self.at[r.knot as usize];
            let far = |k: &&u32| under[u].at[**k as usize].distance_squared(p);
            if let Some(k) = self.laps[u].theirs.iter().min_by(|a, b| far(a).total_cmp(&far(b))) {
                if under[u].at[r.on as usize].distance(p) > under[u].at[*k as usize].distance(p) + 0.008 {
                    r.on = *k;
                }
            }
        }
    }

    /// Lays the cloths of `under` flat where a fold of theirs has come through this one.
    fn presses(&self, under: &mut [Self]) {
        for (lap, c) in self.laps.iter().zip(under) {
            let outs: Vec<Vec3> = lap.own.iter().map(|k| self.net.out(&self.at, *k)).collect();
            let faces: Vec<Vec3> = lap.theirs.iter().map(|k| c.net.out(&c.at, *k)).collect();
            for (k, face) in lap.theirs.iter().zip(faces) {
                let p = c.at[*k as usize];
                let mut best = (0.08f32.powi(2), None);
                for (j, out) in lap.own.iter().zip(&outs) {
                    let d = self.at[*j as usize].distance_squared(p);
                    if d < best.0 && out.dot(face) > 0.0 {
                        best = (d, Some((*j as usize, *out)));
                    }
                }
                let Some((j, out)) = best.1 else { continue };
                let off = p - self.at[j];
                let high = off.dot(out);
                // What looks out below the hem is not under it.
                if high > -PRESSED && (off - out * high).length() < 0.02 + 0.5 * self.hem[j].min(0.02) {
                    c.at[*k as usize] -= out * (high + PRESSED).min(PRESS);
                    let v = &mut c.speed[*k as usize];
                    *v -= out * v.dot(out).max(0.0);
                }
            }
        }
    }

    /// How each knot has turned (Müller et al. 2016), from where its neighbours are now.
    fn turns(&mut self, fresh: bool) {
        self.turn = list(self.at.len(), 256, |i| {
            let mut a = [Vec3::ZERO; 3];
            let mut size = 0.0;
            let mut add = |now: Vec3, then: Vec3| {
                a[0] += now * then.x;
                a[1] += now * then.y;
                a[2] += now * then.z;
            };
            for j in self.net.near.of(i as u32) {
                let then = self.fitted[*j as usize] - self.fitted[i];
                size += then.length_squared();
                add(self.at[*j as usize] - self.at[i], then);
            }
            add(self.net.out(&self.at, i as u32) * size * 0.5, self.net.out(&self.fitted, i as u32));
            let mut q = if fresh { Quat::IDENTITY } else { self.turn[i] };
            for _ in 0..if fresh { 24 } else { 2 } {
                let r = Mat3::from_quat(q);
                let w = r.x_axis.cross(a[0]) + r.y_axis.cross(a[1]) + r.z_axis.cross(a[2]);
                let w = w / ((r.x_axis.dot(a[0]) + r.y_axis.dot(a[1]) + r.z_axis.dot(a[2])).abs() + 1e-9);
                q = (Quat::from_scaled_axis(w) * q).normalize();
            }
            q
        });
    }

    /// As it is worn now, for [`Ready::tuck`].
    fn hung(&mut self) -> Hung {
        let (at, normals) = self.mesh();
        let tris = &self.parts[0].tris;
        let knot = |i: u32| self.holds[i as usize].0[0] as usize;
        if self.fans.of != tris.len() || self.fans.own.from.len() != self.at.len() + 1 {
            let mut own = vec![Vec::new(); self.at.len()];
            for (n, t) in (0..).zip(tris) {
                for i in t {
                    let of = &mut own[knot(*i)];
                    if of.last() != Some(&n) {
                        of.push(n);
                    }
                }
            }
            let round: Vec<Vec<u32>> = (0..).zip(&own).map(|(j, mine)| {
                let mut of: Vec<u32> = self.net.near.of(j).iter().flat_map(|n| &own[*n as usize]).copied().collect();
                of.sort_unstable();
                of.dedup();
                // The likeliest first: the others are then soon seen to be too far.
                of.retain(|t| !mine.contains(t));
                of.splice(0..0, mine.iter().copied());
                of
            }).collect();
            self.fans = Fans { of: tris.len(), own: Lists::new(&own), round: Lists::new(&round) };
        }
        let faces = list(tris.len(), 1024, |n| {
            let q = tris[n].map(|i| at[i as usize]);
            let mid = (q[0] + q[1] + q[2]) / 3.0;
            let wide = q.iter().map(|p| p.distance_squared(mid)).fold(0.0, f32::max).sqrt();
            ((q[1] - q[0]).cross(q[2] - q[0]).normalize_or_zero(), mid, wide, tris[n].iter().all(|i| self.hem[knot(*i)] > 0.02))
        });
        Hung { at, normals, faces }
    }

    /// How many knots do the work.
    #[must_use]
    pub fn knots(&self) -> usize {
        self.at.len()
    }

    /// What each knot does to the drawn points it holds: for skinning on a graphics card with
    /// [`Self::rest`] and [`Self::holds`].
    #[must_use]
    pub fn moves(&self) -> Vec<Affine> {
        (0..self.at.len()).map(|i| {
            let r = Mat3::from_quat(self.turn[i]);
            let t = self.at[i] - r * self.fitted[i];
            [0, 1, 2].map(|k| [r.x_axis[k], r.y_axis[k], r.z_axis[k], t[k]])
        }).collect()
    }

    /// Points and normals of all [`Self::parts`] as they are worn now.
    #[must_use]
    pub fn mesh(&self) -> (Vec<Vec3>, Vec<Vec3>) {
        let moves: Vec<(Mat3, Vec3)> = (0..self.at.len()).map(|i| {
            let r = Mat3::from_quat(self.turn[i]);
            (r, self.at[i] - r * self.fitted[i])
        }).collect();
        let (mut at, mut out): (Vec<Vec3>, Vec<Vec3>) = list(self.rest.len(), 1024, |i| {
            let (p, n, (k, w)) = (&self.rest[i], &self.rest_normals[i], &self.holds[i]);
            let (mut r, mut t) = (Mat3::ZERO, Vec3::ZERO);
            for j in 0..4 {
                let m = &moves[k[j] as usize];
                r += m.0 * w[j];
                t += m.1 * w[j];
            }
            (r * *p + t, (r * *n).normalize_or(Vec3::Y))
        }).into_iter().unzip();
        for ([i, t @ ..], [a, b, c, over]) in &self.flat {
            let on = |v: &[Vec3]| v[t[0] as usize] * *a + v[t[1] as usize] * *b + v[t[2] as usize] * *c;
            let n = on(&out).normalize_or(Vec3::Y);
            (at[*i as usize], out[*i as usize]) = (on(&at) + n * *over, n);
        }
        (at, out)
    }
}

/// Numbers, one after the other.
pub(crate) trait Kept: Sized {
    fn put(&self, to: &mut Vec<u8>);
    fn get(from: &mut &[u8]) -> Option<Self>;
}

macro_rules! kept_number {
    ($($t:ty),*) => {$(impl Kept for $t {
        fn put(&self, to: &mut Vec<u8>) { to.extend(self.to_le_bytes()); }
        fn get(from: &mut &[u8]) -> Option<Self> {
            let (a, b) = from.split_first_chunk()?;
            *from = b;
            Some(<$t>::from_le_bytes(*a))
        }
    })*};
}
kept_number!(u8, u16, u32, f32);

macro_rules! kept_struct {
    ($($t:ident { $($f:ident),* }),*) => {$(impl Kept for $t {
        fn put(&self, to: &mut Vec<u8>) { $(self.$f.put(to);)* }
        fn get(from: &mut &[u8]) -> Option<Self> { Some(Self { $($f: Kept::get(from)?,)* ..Default::default() }) }
    })*};
}
kept_struct!(Lists { from, all }, Surface { tris, near, fan }, Rest { knot, under, on, home, gap }, Part { from, count, tris }, Rider { bones, shares, from_bones }, ReadyCloth { net, threads, struts, fitted, outs, ride, loose, reach, rests, hem, rest, rest_normals, holds, parts, flat });

impl Default for Rest {
    fn default() -> Self {
        Self { knot: 0, under: 0, on: 0, home: 0, gap: 0.0 }
    }
}

impl Kept for Vec3 {
    fn put(&self, to: &mut Vec<u8>) {
        self.to_array().put(to);
    }
    fn get(from: &mut &[u8]) -> Option<Self> {
        <[f32; 3]>::get(from).map(Self::from_array)
    }
}

impl<T: Kept, const N: usize> Kept for [T; N] {
    fn put(&self, to: &mut Vec<u8>) {
        self.iter().for_each(|x| x.put(to));
    }
    fn get(from: &mut &[u8]) -> Option<Self> {
        let v: Vec<T> = (0..N).map(|_| T::get(from)).collect::<Option<_>>()?;
        v.try_into().ok()
    }
}

impl<A: Kept, B: Kept> Kept for (A, B) {
    fn put(&self, to: &mut Vec<u8>) {
        self.0.put(to);
        self.1.put(to);
    }
    fn get(from: &mut &[u8]) -> Option<Self> {
        Some((A::get(from)?, B::get(from)?))
    }
}

impl<T: Kept> Kept for Vec<T> {
    fn put(&self, to: &mut Vec<u8>) {
        (self.len() as u32).put(to);
        self.iter().for_each(|x| x.put(to));
    }
    fn get(from: &mut &[u8]) -> Option<Self> {
        (0..u32::get(from)?).map(|_| T::get(from)).collect()
    }
}

/// Shoes, or anything else stiff that was made on the standing person: rides on the bones.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rider {
    bones: Vec<[u32; 4]>,
    shares: Vec<[f32; 4]>,
    from_bones: Vec<[Vec3; 4]>,
}

impl Rider {
    /// `at` where the points are on `person` in `pose`.
    ///
    /// # Errors
    /// As [`Person::pose`].
    pub fn new(person: &Person, pose: &PoseSpec, at: &[Vec3]) -> Result<Self, PersonError> {
        let mats = person.bone_matrices(pose)?;
        let skin: Vec<Vec3> = person.skin(&mats).iter().map(|p| Vec3::from(*p)).collect();
        let (mut s, wide) = (Self::default(), 0.030f32);
        let (low, high) = at.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
        let round: Vec<(usize, Vec3)> = skin.iter().copied().enumerate().filter(|(_, q)| q.cmpge(low - 0.06).all() && q.cmple(high + 0.06).all()).collect();
        for p in at {
            let first = round.iter().map(|q| q.1.distance_squared(*p)).fold(f32::MAX, f32::min).sqrt();
            // a sole does not bend over one toe but over all
            let mut m: HashMap<u32, f32> = HashMap::new();
            for (j, q) in &round {
                let j = *j;
                let d = q.distance(*p) - first;
                if d < wide {
                    let k = (1.0 - d / wide).powi(2);
                    (0..4).for_each(|i| *m.entry(person.body.bones[j][i]).or_insert(0.0) += k * person.body.weights[j][i]);
                }
            }
            s.hang(&m, *p, &mats);
        }
        Ok(s)
    }

    fn hang(&mut self, m: &HashMap<u32, f32>, p: Vec3, mats: &[Affine]) {
        let mut l: Vec<(u32, f32)> = m.iter().map(|(b, w)| (*b, *w)).collect();
        l.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        l.resize(4, (0, 0.0));
        let all: f32 = l.iter().map(|x| x.1).sum::<f32>().max(1e-6);
        let b = [0, 1, 2, 3].map(|k| l[k].0);
        self.bones.push(b);
        self.shares.push([0, 1, 2, 3].map(|k| l[k].1 / all));
        self.from_bones.push(b.map(|b| undo(&mats[b as usize], p)));
    }

    /// Where the points are for the matrices of [`Person::bone_matrices`].
    #[must_use]
    pub fn on(&self, mats: &[Affine]) -> Vec<Vec3> {
        (0..self.bones.len()).map(|i| (0..4).map(|k| apply(&mats[self.bones[i][k] as usize], self.from_bones[i][k]) * self.shares[i][k]).sum()).collect()
    }
}

impl Rider {
    /// These points of `o` after its own.
    pub(crate) fn append(&mut self, o: &Self, which: &[u32]) {
        for i in which.iter().map(|i| *i as usize) {
            self.bones.push(o.bones[i]);
            self.shares.push(o.shares[i]);
            self.from_bones.push(o.from_bones[i]);
        }
    }

    /// The bone that point `i` goes with most.
    #[must_use]
    pub fn mostly_on(&self, i: usize) -> Option<usize> {
        let shares = self.shares.get(i)?;
        (0..4).max_by(|a, b| shares[*a].total_cmp(&shares[*b])).map(|k| self.bones[i][k] as usize)
    }

    #[must_use]
    pub fn points(&self) -> usize {
        self.bones.len()
    }

    /// As long everywhere, and on no bone but the first `bones`.
    pub(crate) fn whole(&self, bones: usize) -> bool {
        self.shares.len() == self.bones.len() && self.from_bones.len() == self.bones.len() && self.bones.iter().flatten().all(|b| (*b as usize) < bones)
    }
}

impl ReadyCloth {
    pub(crate) fn rides_on(&self, bones: usize) -> bool {
        self.ride.whole(bones)
    }
}

const MARK: &[u8; 8] = b"fpwear02";

impl Ready {
    /// Fitted clothes as a file. They fit this person only.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = MARK.to_vec();
        self.skin.put(&mut b);
        self.cloths.put(&mut b);
        b
    }

    /// The other way; `None` when the file is something else or cut short.
    #[must_use]
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        let mut b = b.strip_prefix(MARK)?;
        let skin = Surface::get(&mut b)?;
        let mut cloths = Vec::<ReadyCloth>::get(&mut b)?;
        let points = skin.near.from.len().checked_sub(1)?;
        for (i, c) in cloths.iter_mut().enumerate() {
            let n = c.fitted.len();
            let ok = c.net.near.from.len() == n + 1 && c.net.fan.from.len() == n + 1
                && [c.outs.len(), c.ride.bones.len(), c.ride.shares.len(), c.ride.from_bones.len(), c.loose.len(), c.reach.len(), c.hem.len()].iter().all(|l| *l == n)
                && c.rest.len() == c.holds.len() && c.rest.len() == c.rest_normals.len()
                && c.holds.iter().all(|h| h.0.iter().all(|k| usize::from(*k) < n))
                && c.flat.iter().all(|f| f.0.iter().all(|i| (*i as usize) < c.rest.len()))
                && c.rests.iter().all(|r| (r.knot as usize) < n && r.under as usize <= i && (r.under > 0 || (r.on.max(r.home) as usize) < points));
            if !ok {
                return None;
            }
            c.at.clone_from(&c.fitted);
            c.goal.clone_from(&c.fitted);
            c.speed = vec![Vec3::ZERO; n];
            c.turn = vec![Quat::IDENTITY; n];
        }
        lap(&mut cloths);
        Some(Self { cloths, skin, ..Self::default() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Motion, PersonRecipe};
    use crate::wardrobe::Cut;
    use foreplay_drape::{Fabric, Style};

    #[test]
    fn a_shirt_walks_along_and_comes_back_from_a_file() {
        let p = Person::new(&PersonRecipe::man(1, 1.79, 77.0)).unwrap();
        let mut d = Dressed::new(&p).unwrap();
        d.put_on(Cut::Shirt, &Style { ease: 0.16, length: 0.5, sleeve: 0.4, flare: 0.0, edge: 0.04 }, &Fabric::JERSEY);
        let stood = Motion::Idle.pose(&p.anatomy, 0.0);
        for k in 0..30 {
            d.step(&p.pose(&Dressed::towards(&stood, (k + 1) as f32 / 30.0)).unwrap(), 1.0 / 60.0);
        }
        let mut worn = Ready::new(&p, &stood, &d).unwrap();
        let mut again = Ready::from_bytes(&worn.to_bytes()).expect("kept");
        assert!(Ready::from_bytes(&worn.to_bytes()[..900]).is_none(), "half a file is no shirt");
        for k in 0..90 {
            let mats = p.bone_matrices(&Motion::Walk.pose(&p.anatomy, k as f32 / 60.0)).unwrap();
            let skin = p.skin(&mats);
            worn.step(&mats, &skin, 1.0 / 60.0);
            again.step(&mats, &skin, 1.0 / 60.0);
            let body: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
            let far = worn.cloths[0].at.iter().map(|q| nearest(&body, *q, |_| true).map_or(1.0, |n| n.0)).fold(0.0, f32::max);
            assert!(far < 0.20, "step {k}: {far} m from the skin");
        }
        let (a, n) = worn.cloths[0].mesh();
        assert!(a.iter().chain(&n).all(|p| p.is_finite()));
        assert_eq!(a, again.cloths[0].mesh().0);
    }
}
