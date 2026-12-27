//! Breakdancing: footwork, handstands on hopping hands, windmills, headspins, freezes and flips.
//!
//! Two minutes of real breakdancers stand in `breaking.bin` (subjects 85, 89 and 90 of the Carnegie
//! Mellon motion capture database, mocap.cs.cmu.edu, free for any use; funded by NSF EIA-0196217),
//! with a mark for every part of the body that carries weight: feet, hands, head, shoulders, elbows,
//! back, hips, knees. A recording is a few centimetres to 25 off the floor where somebody is upside
//! down, and every body is built differently, so nothing is played as it was recorded.
//!
//! Nobody floats: where the recording showed nothing on the floor and yet nobody falling, the lowest
//! part of the body carries.
//!
//! [`Breaking::new`] puts each of these parts on the floor for one body, once, and holds hands and
//! feet where they stand.
//!
//! ```
//! use foreplay_motion::{breaking::{Breaking, Round}, own, skeleton::Globals};
//! let sk = own::skeleton();
//! let breaking = Breaking::new(&sk).unwrap();
//! let mut g = Globals::default();
//! // A second into the headspin.
//! breaking.pose(Round::Headspin, 1.0, &mut g);
//! let head = g.pos[sk.find(&["HeadEnd"]).unwrap()];
//! assert!(head.y < 0.06, "{head}");
//! assert!(g.pos[0].y > 0.4);
//! ```

use crate::own::smooth;
use crate::skeleton::{Globals, Skeleton};
use bevy_math::{Quat, Vec3};

/// Pictures a second in `breaking.bin`.
const FPS: f32 = 30.0;
/// Joints a picture has: all of [`crate::own::skeleton`] but the ends of head, hands and toes.
const JOINTS: usize = 23;
/// Length of thigh and shin of that skeleton (m).
const LEG: f32 = 0.84;
/// How high an ankle is at least, in heights of the ball of the foot.
const HEEL: f32 = 2.6;
/// A hand that comes back to the floor within so many seconds does not turn away from it.
const READY: f32 = 0.9;
/// Pictures over which a hand or foot is brought to its place on the floor, and let go again.
const EASES: f32 = 4.0;

/// One recorded round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Round {
    /// Six-step and other footwork on hands and feet.
    Footwork,
    /// Handstand, hopping on both hands, legs kicking.
    HandHops,
    /// Legs swung round under the hands.
    Helicopter,
    /// From a handstand onto the head, round, and into a freeze on the shoulder.
    Headspin,
    /// Half a minute of everything.
    Long,
    /// Handsprings and turns between the footwork.
    Flips,
    /// Spins that stop on one hand.
    OneHand,
    /// Round over back and shoulders, legs wide.
    Windmill,
}

impl Round {
    pub const ALL: [Self; 8] = [Self::Footwork, Self::HandHops, Self::Helicopter, Self::Headspin, Self::Long, Self::Flips, Self::OneHand, Self::Windmill];
}

const ROUNDS: usize = Round::ALL.len();

impl Round {
    /// Whoever gets into it within so many seconds of its beginning has seen the best of it.
    fn begins(self) -> f32 {
        match self {
            Self::Headspin => 0.6,
            Self::Windmill => 1.4,
            Self::HandHops => 3.0,
            Self::Helicopter => 1.5,
            _ => 5.0,
        }
    }
}

/// The marks of the other side.
fn swaps(on: u16) -> u16 {
    // Head and chest have no other side.
    let own = on & (1 << 6 | 1 << 9);
    let pairs = [(0, 1), (2, 3), (4, 5), (7, 8), (10, 11), (12, 13), (14, 15)];
    pairs.iter().fold(own, |all, (a, b)| all | (on >> a & 1) << b | (on >> b & 1) << a)
}

/// What can carry weight, in the order of the marks: which joint, and how high it is over the floor
/// then (m, for [`crate::own::skeleton`]).
const PARTS: [(&str, f32); 16] = [
    ("LeftToeBase", 0.025),
    ("RightToeBase", 0.025),
    ("LeftFoot", 0.08),
    ("RightFoot", 0.08),
    ("LeftHand", 0.045),
    ("RightHand", 0.045),
    ("HeadEnd", 0.02),
    ("LeftArm", 0.065),
    ("RightArm", 0.065),
    ("Chest", 0.12),
    ("LeftLeg", 0.10),
    ("RightLeg", 0.10),
    ("LeftShin", 0.06),
    ("RightShin", 0.06),
    ("LeftForeArm", 0.045),
    ("RightForeArm", 0.045),
];
const TOES: usize = 0;
const HANDS: usize = 4;
const TRUNK: usize = 6;
const KNEES: usize = 12;

/// One picture.
#[derive(Clone, Debug)]
struct Shape {
    hips: Vec3,
    /// Turns in the world.
    rot: Vec<Quat>,
    /// Which of [`PARTS`] carry weight.
    on: u16,
}

/// What this body does in each round.
#[derive(Clone, Debug)]
pub struct Breaking {
    sk: Skeleton,
    rounds: Vec<Vec<Shape>>,
    limbs: [Limb; 4],
    /// The joints of [`PARTS`], and how high they are over the floor when they carry weight.
    parts: [(usize, f32); 16],
    /// For each picture what it is compared by.
    marks: Vec<Vec<Marks>>,
    /// How to get from one into another, worked out when somebody first asks (half a second).
    mixes: std::sync::OnceLock<Mixes>,
}

/// The joints of an arm or leg, and what is fixed to the floor.
#[derive(Clone, Copy, Debug)]
struct Limb {
    joints: [usize; 3],
    part: usize,
}

impl Breaking {
    /// `None` for a skeleton with other names than [`crate::own::skeleton`].
    #[must_use]
    pub fn new(sk: &Skeleton) -> Option<Self> {
        let own = crate::own::skeleton();
        let find = |n: &str| sk.find(&[n]);
        let joints: Vec<usize> = own.names.iter().enumerate().filter(|(j, _)| own.parents.contains(&Some(*j))).map(|(_, n)| find(n)).collect::<Option<_>>()?;
        debug_assert_eq!(joints.len(), JOINTS);
        let mut parts = [(0, 0.0); 16];
        let k = (sk.offsets[find("LeftShin")?].length() + sk.offsets[find("LeftFoot")?].length()) / LEG;
        for (p, (n, high)) in parts.iter_mut().zip(PARTS) {
            *p = (find(n)?, high * k);
        }
        let limb = |a, b, c, part| Some(Limb { joints: [find(a)?, find(b)?, find(c)?], part });
        let limbs = [
            limb("LeftLeg", "LeftShin", "LeftFoot", TOES)?,
            limb("RightLeg", "RightShin", "RightFoot", TOES + 1)?,
            limb("LeftArm", "LeftForeArm", "LeftHand", HANDS)?,
            limb("RightArm", "RightForeArm", "RightHand", HANDS + 1)?,
        ];
        let mut rest = include_bytes!("breaking.bin").strip_prefix(b"FPBREAK1")?;
        let mut two = || {
            let (a, b) = rest.split_at(2);
            rest = b;
            [a[0], a[1]]
        };
        let count = u16::from_le_bytes(two());
        let mut rounds = vec![];
        for _ in 0..count {
            let pictures = u16::from_le_bytes(two());
            let mut round = vec![];
            for _ in 0..pictures {
                let mut three = |by: f32| Vec3::from_array(std::array::from_fn(|_| f32::from(i16::from_le_bytes(two())) * by));
                let mut local = vec![Quat::IDENTITY; sk.len()];
                for j in &joints {
                    local[*j] = Quat::from_scaled_axis(three(std::f32::consts::PI / 32767.0));
                }
                let hips = three(2e-4) * k;
                let mut g = Globals::default();
                sk.fk(hips, &local, &mut g);
                round.push(Shape { hips, rot: g.rot, on: u16::from_le_bytes(two()) });
            }
            lands(sk, &parts, &limbs, &mut round);
            rounds.push(round);
        }
        // The other way round each, for more ways from one into another.
        let twins: Vec<usize> = sk.names.iter().map(|n| {
            let other = if let Some(n) = n.strip_prefix("Left") { format!("Right{n}") } else if let Some(n) = n.strip_prefix("Right") { format!("Left{n}") } else { n.clone() };
            find(&other)
        }).collect::<Option<_>>()?;
        let mirrored: Vec<Vec<Shape>> = rounds.iter().map(|r: &Vec<Shape>| r.iter().map(|s| Shape {
            hips: s.hips * Vec3::new(-1.0, 1.0, 1.0),
            rot: twins.iter().map(|j| { let q = s.rot[*j]; Quat::from_xyzw(q.x, -q.y, -q.z, q.w) }).collect(),
            on: swaps(s.on),
        }).collect()).collect();
        rounds.extend(mirrored);
        let mut all = Self { sk: sk.clone(), rounds, limbs, parts, marks: vec![], mixes: Default::default() };
        let ends = |g: &Globals| -> [Vec3; 13] {
            std::array::from_fn(|k| match k {
                12 => g.pos[parts[6].0],
                _ => g.pos[limbs[k / 3].joints[k % 3]],
            })
        };
        all.marks = (0..2 * ROUNDS)
            .map(|r| {
                let mut g = Globals::default();
                (0..all.rounds[r].len())
                    .map(|i| {
                        let t = i as f32 / FPS;
                        let on = all.shows(r, t, &mut g);
                        let now = ends(&g);
                        all.shows(r, t + 0.1, &mut g);
                        let then = ends(&g);
                        Marks { at: std::array::from_fn(|k| if k < 13 { now[k] } else { then[k - 13] }), on }
                    })
                    .collect()
            })
            .collect();
        Some(all)
    }

    /// How long a round is (s).
    #[must_use]
    pub fn seconds(&self, round: Round) -> f32 {
        (self.rounds[round as usize].len() - 1) as f32 / FPS
    }

    /// The body `t` seconds into a round, over a floor at 0. Returns which parts carry weight:
    /// feet, hands, and anything else.
    pub fn pose(&self, round: Round, t: f32, g: &mut Globals) -> [bool; 5] {
        self.shows(round as usize, t, g)
    }

    /// How far the lowest of what can carry weight is over the floor.
    fn over(&self, g: &Globals) -> f32 {
        self.parts.iter().map(|(j, high)| g.pos[*j].y - high).fold(f32::MAX, f32::min).max(0.0)
    }

    fn shows(&self, round: usize, t: f32, g: &mut Globals) -> [bool; 5] {
        let all = &self.rounds[round];
        let at = (t * FPS).clamp(0.0, (all.len() - 1) as f32);
        let (i, share) = ((at as usize).min(all.len() - 2), at - (at as usize).min(all.len() - 2) as f32);
        let (a, b) = (&all[i], &all[i + 1]);
        g.rot.clear();
        g.rot.extend(a.rot.iter().zip(&b.rot).map(|(a, b)| a.slerp(*b, share)));
        places(&self.sk, a.hips.lerp(b.hips, share), g);
        tips_clear(&self.sk, g);
        let on = if share < 0.5 { a.on } else { b.on };
        [on & 0b101 != 0, on & 0b1010 != 0, on & 0x10 != 0, on & 0x20 != 0, on >> TRUNK != 0]
    }
}

/// Somebody who breakdances on and on: from one move into another where the two are alike, by way
/// of others where they are not, so no round is like the one before.
#[derive(Clone, Debug)]
pub struct Breaker {
    /// What they are to get into next; else whatever comes.
    pub wants: Option<Round>,
    /// What they go for now.
    goes: usize,
    round: usize,
    at: f32,
    /// Where the round lies in the world.
    turn: Quat,
    to: Vec3,
    /// What the last change left over: turns of the joints, and where hips, feet and hands were.
    turns: Vec<Quat>,
    ends: [Vec3; 5],
    /// How high over the floor all of them was at that moment.
    flew: f32,
    /// How much of what they were higher than the new move has them is still there, 1 to 0.
    kept: f32,
    /// Seconds since then, and in how many it is gone.
    since: f32,
    fades: f32,
    seed: u32,
    /// How many times they went from one move into another.
    pub changes: usize,
}

/// A place where one move can become another.
#[derive(Clone, Copy, Debug)]
struct Way {
    round: usize,
    picture: usize,
    turn: Quat,
    to: Vec3,
    /// How unlike the two are: about how far each joint is off (m).
    off: f32,
}

/// Every so many pictures one can change over.
const EVERY: usize = 2;
/// Changing over between moves that are so unlike (m) is as bad as dancing on for a second.
const ALIKE: f32 = 0.08;
/// Nobody changes over again before this many pictures.
const STAYS: usize = 16;

/// Seconds in which somebody comes down who lost hold in the middle of a change.
const DROPS: f32 = 0.18;

impl Breaker {
    /// Starts `round` with the hips over `at`.
    #[must_use]
    pub fn new(breaking: &Breaking, round: Round, at: Vec3, seed: u32) -> Self {
        let first = breaking.rounds[round as usize][0].hips;
        let to = (at - first).with_y(0.0);
        let turns = vec![Quat::IDENTITY; breaking.sk.len()];
        Self { wants: None, goes: round as usize, round: round as usize, at: 0.0, turn: Quat::IDENTITY, to, turns, ends: [Vec3::ZERO; 5], flew: 0.0, kept: 1.0, since: 9.0, fades: 1.0, seed: seed.max(1), changes: 0 }
    }

    /// Which move it is now.
    #[must_use]
    pub fn round(&self) -> Round {
        Round::ALL[self.round % ROUNDS]
    }

    fn chance(&mut self) -> usize {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        self.seed as usize
    }

    /// `dt` seconds later. Returns what carries weight, as [`Breaking::pose`] does.
    pub fn step(&mut self, b: &Breaking, dt: f32, g: &mut Globals) -> [bool; 5] {
        let node = |at: f32| (at * FPS) as usize / EVERY;
        let before = node(self.at);
        self.at += dt;
        self.since += dt;
        let now = node(self.at).min(b.rounds[self.round].len() / EVERY - 1);
        // Once a move was shown, on to the next.
        if let Some(w) = self.wants {
            self.goes = w as usize;
        } else if self.round % ROUNDS == self.goes && self.since > 3.0 {
            self.goes = (self.goes + 1 + self.chance() % (ROUNDS - 1)) % ROUNDS;
        }
        if now != before && self.since * FPS >= STAYS as f32 {
            let mixes = b.mixes();
            if let Some(way) = mixes.next(b, self.goes, self.round, now) {
                self.takes(b, way, g);
            }
        }
        if self.wants.is_some_and(|w| w as usize == self.round % ROUNDS) {
            self.wants = None;
        }
        let on = self.shows(b, g);
        let flies = b.over(g);
        // What is left over of the last change.
        let left = 1.0 - smooth(self.since / self.fades);
        if left > 0.0 {
            for (r, d) in g.rot.iter_mut().zip(&self.turns) {
                *r = (Quat::IDENTITY.slerp(*d, left) * *r).normalize();
            }
            let ends = self.ends.map(|e| e * Vec3::new(1.0, if e.y > 0.0 { smooth(self.kept) } else { 1.0 }, 1.0) * left);
            let goals: [Vec3; 4] = std::array::from_fn(|k| g.pos[b.limbs[k].joints[2]] + ends[k + 1]);
            let hips = g.pos[0] + ends[0];
            places(&b.sk, hips, g);
            for (limb, goal) in b.limbs.iter().zip(goals) {
                let low = b.parts[limb.part].1;
                bends(&b.sk, g, limb.joints, goal.with_y(goal.y.max(low)));
                swings_clear(&b.sk, g, limb.joints, low);
            }
            places(&b.sk, hips, g);
            // Half way between two moves the head may be lower than in either.
            let deep = b.parts[TRUNK..].iter().map(|(j, high)| 0.6 * high - g.pos[*j].y).fold(0.0, f32::max);
            g.pos.iter_mut().for_each(|p| p.y += deep);
            // And nobody hangs in the air there: who lets go with the hands comes down, and stays.
            if b.over(g) > self.flew * left + flies * (1.0 - left) + 0.005 {
                self.kept = (self.kept - dt / DROPS).max(0.0);
            }
            tips_clear(&b.sk, g);
        }
        on
    }

    /// The round where it lies in the world.
    fn shows(&self, b: &Breaking, g: &mut Globals) -> [bool; 5] {
        let on = b.shows(self.round, self.at, g);
        for p in &mut g.pos {
            *p = self.turn * *p + self.to;
        }
        for r in &mut g.rot {
            *r = self.turn * *r;
        }
        on
    }

    fn takes(&mut self, b: &Breaking, way: Way, g: &mut Globals) {
        // Where they are now; `g` may hold somebody else.
        let mut was = Globals::default();
        self.shows(b, &mut was);
        (self.flew, self.kept) = (b.over(&was), 1.0);
        (self.to, self.turn) = (self.turn * way.to + self.to, (self.turn * way.turn).normalize());
        (self.round, self.at, self.since) = (way.round, way.picture as f32 / FPS, 0.0);
        self.fades = (0.3 + way.off).min(STAYS as f32 / FPS);
        self.changes += 1;
        self.shows(b, g);
        for ((d, a), b) in self.turns.iter_mut().zip(&was.rot).zip(&g.rot) {
            *d = (*a * b.inverse()).normalize();
        }
        self.ends[0] = was.pos[0] - g.pos[0];
        for (e, limb) in self.ends[1..].iter_mut().zip(&b.limbs) {
            *e = was.pos[limb.joints[2]] - g.pos[limb.joints[2]];
        }
    }
}

/// How to get from anywhere into any round with changes that nobody sees: for each place the best
/// thing to do.
#[derive(Clone, Debug)]
struct Mixes {
    /// Where the places of each round begin.
    first: Vec<usize>,
    /// For each round that somebody goes for, and each place: the place to change over to, if not to
    /// dance on.
    next: Vec<Vec<Option<u32>>>,
}

impl Mixes {
    fn new(b: &Breaking) -> Self {
        let mut first = vec![0];
        let mut places = vec![];
        for (r, marks) in b.marks.iter().enumerate() {
            places.extend((0..marks.len() / EVERY).map(|i| (r, i * EVERY)));
            first.push(places.len());
        }
        let stays = STAYS / EVERY;
        let ends = |p: usize| p + 1 == first[places[p].0 + 1];
        // From each place the two best changes into each round.
        let mut into: Vec<Vec<(u32, f32, u32)>> = vec![vec![]; places.len()];
        for (from, (r, i)) in places.iter().enumerate() {
            let here = &b.marks[*r][*i];
            for (to, w) in first.windows(2).enumerate() {
                let mut best = [(f32::MAX, 0usize); 2];
                // The last place has to go somewhere, wherever that is.
                let mut most = if ends(from) { f32::MAX } else { 3.5 * ALIKE };
                for p in w[0]..w[1].saturating_sub(stays + 1) {
                    if to == *r && p.abs_diff(from) < stays {
                        continue;
                    }
                    if let Some(way) = here.meets(&b.marks[to][places[p].1], most) {
                        best[1] = (way.off, p);
                        best.sort_by(|a, b| a.0.total_cmp(&b.0));
                        most = most.min(best[1].0);
                    }
                }
                for (off, p) in best.into_iter().filter(|b| b.0 < f32::MAX) {
                    // Where they are when they may change again, and what it cost to get there (s).
                    into[p + stays].push((from as u32, STAYS as f32 / FPS + (off / ALIKE).powi(2), p as u32));
                }
            }
        }
        let step = EVERY as f32 / FPS;
        let next = (0..ROUNDS)
            .map(|goal| {
                // From the goal backwards, the cheapest first.
                let mut cost = vec![f32::MAX; places.len()];
                let mut next = vec![None; places.len()];
                let mut open = std::collections::BinaryHeap::new();
                for (p, (r, i)) in places.iter().enumerate() {
                    if r % ROUNDS == goal && *i as f32 / FPS < Round::ALL[goal].begins() {
                        cost[p] = 0.0;
                        open.push((std::cmp::Reverse(0u32), p));
                    }
                }
                while let Some((std::cmp::Reverse(c), p)) = open.pop() {
                    if (cost[p] * 1e3) as u32 != c {
                        continue;
                    }
                    let mut offer = |from: usize, by: f32, way: Option<u32>| {
                        if cost[p] + by < cost[from] {
                            cost[from] = cost[p] + by;
                            next[from] = way;
                            open.push((std::cmp::Reverse((cost[from] * 1e3) as u32), from));
                        }
                    };
                    if p > first[places[p].0] {
                        offer(p - 1, step, None);
                    }
                    for (from, by, way) in &into[p] {
                        offer(*from as usize, *by, Some(*way));
                    }
                }
                next
            })
            .collect();
        Self { first, next }
    }

    /// What somebody in `round` who goes for `goal` changes over to at this place.
    fn next(&self, b: &Breaking, goal: usize, round: usize, place: usize) -> Option<Way> {
        let to = self.next[goal][self.first[round] + place]? as usize;
        let r = self.first.partition_point(|f| *f <= to) - 1;
        let picture = (to - self.first[r]) * EVERY;
        let way = b.marks[round][place * EVERY].meets(&b.marks[r][picture], f32::MAX)?;
        Some(Way { round: r, picture, ..way })
    }
}

impl Breaking {
    fn mixes(&self) -> &Mixes {
        self.mixes.get_or_init(|| Mixes::new(self))
    }
}

/// What is compared of a picture: where the joints are and will be 0.1 s later.
#[derive(Clone, Debug)]
struct Marks {
    at: [Vec3; 26],
    /// Feet, hands, and head or back on the floor.
    on: [bool; 5],
}

impl Marks {
    /// How `other` has to lie in this one's round so that the two fit best, if they do.
    fn meets(&self, other: &Self, most: f32) -> Option<Way> {
        // Who stands on the head does not go on standing on the feet, unless there is no other way.
        if most < 1.0 && (self.on[4] != other.on[4] || (self.on[2] || self.on[3]) != (other.on[2] || other.on[3])) {
            return None;
        }
        // The height does not depend on how it lies, so it can say no at once.
        let limit = if most > 1.0 { f32::MAX } else { most * most };
        let n = self.at.len() as f32;
        let high: f32 = self.at.iter().zip(&other.at).map(|(a, b)| (a.y - b.y).powi(2)).sum::<f32>() / n;
        if high > limit {
            return None;
        }
        let mid = |m: &[Vec3; 26]| (m.iter().sum::<Vec3>() / n).with_y(0.0);
        let (ma, mb) = (mid(&self.at), mid(&other.at));
        let (mut dot, mut cross) = (0.0, 0.0);
        for (a, b) in self.at.iter().zip(&other.at) {
            let (a, b) = (*a - ma, *b - mb);
            dot += a.x * b.x + a.z * b.z;
            cross += a.x * b.z - a.z * b.x;
        }
        let turn = Quat::from_rotation_y(cross.atan2(dot));
        let to = ma - turn * mb;
        let off = self.at.iter().zip(&other.at).map(|(a, b)| a.distance_squared(turn * *b + to)).sum::<f32>() / n;
        (off <= limit).then(|| Way { round: 0, picture: 0, turn, to, off: off.sqrt() })
    }
}

/// Where the joints are, from their turns in the world.
fn places(sk: &Skeleton, hips: Vec3, g: &mut Globals) {
    g.pos.resize(sk.len(), hips);
    for j in 0..sk.len() {
        g.pos[j] = sk.parents[j].map_or(hips, |up| g.pos[up] + g.rot[up] * sk.offsets[j]);
    }
}

/// A smooth line through what is known: `(value, how sure)` for each picture.
fn line(known: &[(Vec3, f32)], wide: f32) -> Vec<Vec3> {
    let far = (wide * 3.0) as isize;
    (0..known.len() as isize)
        .map(|i| {
            // Where nothing is known nearby, look further.
            let mut w = wide;
            loop {
                let far = (far as f32 * w / wide) as isize;
                let (mut sum, mut all) = (Vec3::ZERO, 0.0);
                for d in -far..=far {
                    if let Some((v, sure)) = usize::try_from(i + d).ok().and_then(|n| known.get(n)) {
                        let by = sure * (-0.5 * (d as f32 / w).powi(2)).exp();
                        sum += *v * by;
                        all += by;
                    }
                }
                if all > 0.05 || w > 200.0 {
                    return sum / all.max(1e-6);
                }
                w *= 1.6;
            }
        })
        .collect()
}

/// Thighs come up so far against the pelvis (`rad`, 100 degrees), the rest is done by the pelvis.
const HIP_FOLDS: f32 = 1.75;
/// The ball of a foot and the tips of the toes are never lower than this (m).
const LOWEST: f32 = 0.012;
/// Toes bend up so far (`rad`, 63 degrees), and who stands on them pitches the foot no further than
/// they let it (the sine of 53).
const TOES_UP: f32 = 1.1;
const PITCH: f32 = 0.80;

/// Feet bend no further than ankles and toes go, and fingers and toes bend up where they would go
/// into the floor.
fn tips_clear(sk: &Skeleton, g: &mut Globals) {
    use crate::joints::{Joint, hold_toes, limit};
    for (toes, name) in sk.names.iter().enumerate().filter(|(_, n)| n.ends_with("ToeBase")) {
        let Some(foot) = sk.parents[toes] else { continue };
        let Some(shin) = sk.parents[foot] else { continue };
        let asked = (g.rot[shin].inverse() * g.rot[foot]).normalize();
        g.rot[foot] = (g.rot[shin] * limit(Joint::Ankle, name.starts_with("Left"), asked)).normalize();
        // The ball of the foot stays over the floor.
        clears(sk, g, foot, toes, LOWEST);
        g.rot[toes] = hold_toes(g.rot[foot], g.rot[toes]).normalize();
        // And the toes bend up as far as it takes, and as they go.
        let Some(end) = sk.names.iter().position(|n| n.starts_with(&name[..4]) && n.ends_with("ToeEnd")) else { continue };
        let (o, turn) = (sk.offsets[end], g.rot[foot]);
        let (long, rest) = (o.length(), o.y.atan2(o.z));
        let now = turn.inverse() * (g.rot[toes] * Vec3::Z);
        let now = now.y.atan2(now.z);
        // How high the tip is over the ball at each bend: a wave with its crest at `crest`.
        let (z, y) = ((turn * Vec3::Z).y, (turn * Vec3::Y).y);
        let (most, crest) = (long * z.hypot(y).max(1e-3), y.atan2(z) - rest);
        let near = ((LOWEST - g.pos[toes].y) / most).clamp(-1.0, 1.0).acos();
        let bend = if now < crest - near { (crest - near).min(TOES_UP).max(now) } else { now };
        g.rot[toes] = (turn * Quat::from_rotation_x(-bend)).normalize();
        g.pos[end] = g.pos[toes] + g.rot[toes] * o;
        // Toes that can't bend up that far take the foot along.
        let was = g.pos[end] - g.pos[foot];
        let y = LOWEST - g.pos[foot].y;
        if was.y < y - 1e-4 {
            let long = was.length();
            let y = y.min(long * 0.97);
            let now = was.with_y(0.0).normalize_or(turn * Vec3::Y) * (long * long - y * y).max(0.0).sqrt() + Vec3::Y * y;
            let up = Quat::from_rotation_arc(was / long, (now / long).normalize());
            for j in [foot, toes] {
                g.rot[j] = (up * g.rot[j]).normalize();
            }
            g.pos[toes] = g.pos[foot] + g.rot[foot] * sk.offsets[toes];
            g.pos[end] = g.pos[toes] + g.rot[toes] * o;
        }
    }
    for (end, _) in sk.names.iter().enumerate().filter(|(_, n)| n.ends_with("HandEnd")) {
        if let Some(hand) = sk.parents[end] {
            clears(sk, g, hand, end, 0.02);
        }
    }
}

/// Turns bone `j` until what hangs on it at `end` is not lower than `least`.
fn clears(sk: &Skeleton, g: &mut Globals, j: usize, end: usize, least: f32) {
    let was = g.rot[j] * sk.offsets[end];
    let long = was.length();
    let y = (least - g.pos[j].y).clamp(-long, long * 0.97);
    if was.y < y {
        let now = was.with_y(0.0).normalize_or(Vec3::Z) * (long * long - y * y).max(0.0).sqrt() + Vec3::Y * y;
        g.rot[j] = (Quat::from_rotation_arc(was / long, now / long) * g.rot[j]).normalize();
    }
    g.pos[end] = g.pos[j] + g.rot[j] * sk.offsets[end];
}

/// Puts everything that carries weight on the floor, and holds hands and feet where they stand.
fn lands(sk: &Skeleton, parts: &[(usize, f32); 16], limbs: &[Limb; 4], round: &mut [Shape]) {
    tucks(sk, limbs, round);
    let n = round.len();
    let mut shown: Vec<Globals> = round
        .iter()
        .map(|s| {
            let mut g = Globals { pos: vec![], rot: s.rot.clone() };
            places(sk, s.hips, &mut g);
            g
        })
        .collect();
    // The whole body up or down, so that what carries it is on the floor: the lowest of head, back
    // and shoulders if there is one, else the middle of what hands and feet ask for, which can bend.
    let known: Vec<(Vec3, f32)> = round
        .iter()
        .zip(&shown)
        .map(|(s, g)| {
            let asks = |k: usize| parts[k].1 - g.pos[parts[k].0].y;
            if let Some(most) = (TRUNK..KNEES).filter(|k| s.on >> k & 1 == 1).map(asks).reduce(f32::max) {
                return (Vec3::Y * most, 1.0);
            }
            let (mut sum, mut all) = (0.0, 0.0);
            for k in (0..TRUNK).filter(|k| s.on >> k & 1 == 1) {
                let sure = if k >= HANDS { 0.4 } else { 0.15 };
                sum += asks(k) * sure;
                all += sure;
            }
            (Vec3::Y * sum / f32::max(all, 1e-6), all)
        })
        .collect();
    let mut ups = line(&known, 2.5);
    let eased = |v: &[f32], f: usize| (f.saturating_sub(6)..(f + 7).min(n)).map(|i| v[i] * smooth(1.0 - i.abs_diff(f) as f32 / 7.0)).fold(0.0, f32::max);
    // Where only head, back or elbows carry, no arm or leg can make up for what is left to the floor.
    let gaps: Vec<f32> = round
        .iter()
        .zip(shown.iter().zip(&ups))
        .map(|(s, (g, up))| {
            let left = (TRUNK..16).filter(|k| s.on >> k & 1 == 1).map(|k| g.pos[parts[k].0].y + up.y - parts[k].1);
            if s.on & 0b111111 == 0 { left.reduce(f32::min).unwrap_or(0.0).max(0.0) } else { 0.0 }
        })
        .collect();
    for (f, up) in ups.iter_mut().enumerate() {
        up.y -= eased(&gaps, f);
    }
    // Never through the floor with any of them.
    let deep: Vec<f32> = shown.iter().zip(&ups).map(|(g, up)| (TRUNK..KNEES).map(|k| parts[k].1 - g.pos[parts[k].0].y - up.y).fold(0.0, f32::max)).collect();
    for (f, (s, g)) in round.iter_mut().zip(&mut shown).enumerate() {
        let near = eased(&deep, f);
        let up = ups[f] + Vec3::Y * near;
        s.hips += up;
        g.pos.iter_mut().for_each(|p| *p += up);
        let off = |k: usize| g.pos[parts[k].0].y - parts[k].1;
        let on = (TRUNK..16).filter(|k| off(*k) > 0.04).fold(s.on, |on, k| on & !(1 << k));
        // The lowest carries if nothing else does.
        s.on = match (0..16).filter(|k| s.on >> k & 1 == 1).min_by(|a, b| off(*a).total_cmp(&off(*b))) {
            Some(k) if on == 0 => 1 << k,
            _ => on,
        };
    }
    for limb in limbs {
        let (j, high) = parts[limb.part];
        let hand = limb.part >= HANDS;
        let mark = if hand { 1 << limb.part } else { 0b101 << limb.part };
        // How far the part is moved, and how much a hand lies flat, in each picture.
        let mut moves = vec![Vec3::ZERO; n];
        let mut flat = vec![0.0f32; n];
        let mut i = 0;
        while i < n {
            if round[i].on & mark == 0 {
                i += 1;
                continue;
            }
            let end = (i..n).find(|f| round[*f].on & mark == 0).unwrap_or(n);
            // Where it stands: the middle of where it was. What really slides or turns on the spot
            // goes along slowly.
            let path: Vec<(Vec3, f32)> = (i..end).map(|f| (shown[f].pos[j], 1.0)).collect();
            let mid = path.iter().map(|p| p.0).sum::<Vec3>() / path.len() as f32;
            let far = path.iter().map(|p| (p.0 - mid).with_y(0.0).length()).fold(0.0, f32::max);
            let slides = smooth((far - 0.06) / 0.08);
            let soft = line(&path, 5.0);
            for f in i..end {
                let to = mid.lerp(soft[f - i], slides).with_y(high);
                moves[f] = to - shown[f].pos[j];
                flat[f] = 1.0;
            }
            // Eased in before and out after.
            for d in 1..=EASES as usize {
                let w = smooth(1.0 - d as f32 / (EASES + 1.0));
                if i >= d && round[i - d].on & mark == 0 && w > flat[i - d] {
                    (moves[i - d], flat[i - d]) = (moves[i] * w, w);
                }
                if end - 1 + d < n && round[end - 1 + d].on & mark == 0 && w > flat[end - 1 + d] {
                    (moves[end - 1 + d], flat[end - 1 + d]) = (moves[end - 1] * w, w);
                }
            }
            i = end;
        }
        // Between two hops a hand stays ready for the floor.
        let mut since = None;
        for f in 0..n {
            if round[f].on & mark == 0 {
                continue;
            }
            if let Some(last) = since.replace(f).filter(|_| hand) {
                let gap = f - last;
                let ready = smooth((READY - gap as f32 / FPS) / 0.4);
                for (i, flat) in flat[last..f].iter_mut().enumerate() {
                    let dip = (std::f32::consts::PI * i as f32 / gap as f32).sin();
                    *flat = flat.max(ready * (1.0 - 0.25 * dip));
                }
            }
        }
        for f in 0..n {
            let g = &mut shown[f];
            let mut to = g.pos[limb.joints[2]] + moves[f];
            // Never through the floor.
            to.y += (high * 0.9 - (g.pos[j].y + moves[f].y)).max(0.0);
            if !hand {
                // Who stands on their toes stands on toes that are bent.
                let ankle = limb.joints[2];
                let way = g.rot[ankle] * Vec3::Z;
                if flat[f] > 0.0 && way.y < -PITCH {
                    let now = way.with_y(0.0).normalize_or(g.rot[ankle] * Vec3::Y) * (1.0 - PITCH * PITCH).sqrt() - Vec3::Y * PITCH;
                    let turn = Quat::IDENTITY.slerp(Quat::from_rotation_arc(way, now.normalize()), flat[f]);
                    let was = g.rot[ankle] * sk.offsets[j];
                    g.rot[ankle] = (turn * g.rot[ankle]).normalize();
                    to += was - g.rot[ankle] * sk.offsets[j];
                }
                // The heel stays over the floor: the foot comes up on its ball.
                let up = high * HEEL - to.y;
                if up > 0.0 {
                    let was = -(g.rot[ankle] * sk.offsets[j]);
                    let long = was.length();
                    let y = (was.y + up).min(long * 0.97);
                    let now = was.with_y(0.0).normalize_or(Vec3::Z) * (long * long - y * y).sqrt() + Vec3::Y * y;
                    g.rot[ankle] = (Quat::from_rotation_arc(was / long, now / long) * g.rot[ankle]).normalize();
                    to += now - was;
                }
            }
            bends(sk, g, limb.joints, to);
            swings_clear(sk, g, limb.joints, parts[if hand { limb.part + 10 } else { limb.part + KNEES }].1);
            if hand && flat[f] > 0.0 {
                // The palm goes to the floor, over the wrist.
                let palm = g.rot[j] * Vec3::NEG_Y;
                let down = Quat::from_rotation_arc(palm, Vec3::NEG_Y);
                g.rot[j] = (Quat::IDENTITY.slerp(down, flat[f]) * g.rot[j]).normalize();
            }
        }
        turns_with(sk, &mut shown, limb.joints, hand.then_some(&flat[..]));
    }
    for (s, g) in round.iter_mut().zip(shown) {
        s.rot = g.rot;
    }
}

/// Who goes down deep tucks the pelvis under, and the small of the back bends: thighs come up no
/// further against the pelvis than hips go. The recording knows the pelvis least well of all.
fn tucks(sk: &Skeleton, limbs: &[Limb; 4], round: &mut [Shape]) {
    let known: Vec<(Vec3, f32)> = round
        .iter()
        .map(|s| {
            let over = limbs.iter().filter(|l| l.part < HANDS).map(|l| {
                let way = s.rot[0].inverse() * (s.rot[l.joints[0]] * Vec3::NEG_Y);
                (way.angle_between(Vec3::NEG_Y) - HIP_FOLDS).max(0.0) * smooth(way.z * 2.0)
            });
            (Vec3::X * over.fold(0.0, f32::max).min(0.7), 1.0)
        })
        .collect();
    let Some(low) = sk.find(&["Spine1"]) else { return };
    for (s, t) in round.iter_mut().zip(line(&known, 2.0)) {
        let turn = s.rot[0] * Quat::from_rotation_x(-t.x) * s.rot[0].inverse();
        s.rot[0] = (turn * s.rot[0]).normalize();
        s.rot[low] = (Quat::IDENTITY.slerp(turn, 0.5) * s.rot[low]).normalize();
    }
}

/// Turns upper arm and thigh about themselves so that elbow and knee bend the way they can, and
/// forearm and hand with each other: where the bones point is recorded well, how they are turned
/// about themselves is not. `flat` says how much the hand lies on the floor in each picture.
fn turns_with(sk: &Skeleton, shown: &mut [Globals], [a, b, c]: [usize; 3], flat: Option<&[f32]>) {
    use crate::joints::{Joint, limit};
    let left = sk.names[a].starts_with("Left");
    let bone = sk.offsets[b].normalize();
    let (bone, folds) = if flat.is_some() { (Vec3::X * bone.x.signum(), Vec3::Z) } else { (Vec3::NEG_Y, Vec3::NEG_Z) };
    let side = bone.cross(folds);
    // How far the bone has to turn. A limb that is nearly straight says little about it: it goes by
    // the moments around.
    let known: Vec<(Vec3, f32)> = shown
        .iter()
        .map(|g| {
            let way = (g.rot[a].inverse() * (g.rot[b] * bone)).reject_from_normalized(bone);
            (Vec3::new(way.dot(folds), way.dot(side), 0.0).normalize_or_zero(), smooth((way.length() - 0.1) / 0.4).max(1e-3))
        })
        .collect();
    for (f, (g, t)) in shown.iter_mut().zip(line(&known, 2.0)).enumerate() {
        g.rot[a] = (g.rot[a] * Quat::from_axis_angle(bone, t.y.atan2(t.x))).normalize();
        // Only the bend, no turn about itself.
        let bend = |g: &Globals| Quat::from_rotation_arc(bone, (g.rot[a].inverse() * (g.rot[b] * bone)).normalize());
        g.rot[b] = (g.rot[a] * bend(g)).normalize();
        let Some(flat) = flat else { continue };
        let straight = g.rot[b];
        for _ in 0..4 {
            // What a wrist can't turn the forearm does, as far as that goes.
            let wrist = (straight.inverse() * g.rot[c]).normalize();
            let round = about(wrist, bone).clamp(-1.5, 1.5);
            g.rot[b] = (straight * Quat::from_axis_angle(bone, round)).normalize();
            let wrist = (g.rot[b].inverse() * g.rot[c]).normalize();
            g.rot[c] = (g.rot[b] * limit(Joint::Wrist, left, wrist)).normalize();
            if flat[f] == 0.0 {
                break;
            }
            let down = Quat::from_rotation_arc(g.rot[c] * Vec3::NEG_Y, Vec3::NEG_Y);
            g.rot[c] = (Quat::IDENTITY.slerp(down, flat[f]) * g.rot[c]).normalize();
        }
    }
    // Held one picture at a time, a hand may turn over from one to the next.
    if flat.is_some() {
        for _ in 0..3 {
            for j in [b, c] {
                let was: Vec<Quat> = shown.iter().map(|g| g.rot[j]).collect();
                for (g, w) in shown[1..].iter_mut().zip(was.windows(3)) {
                    let mid = w[0].slerp(w[2], 0.5);
                    // Where the forearm points stays.
                    let soft = w[1].slerp(mid, 0.5);
                    g.rot[j] = if j == b { (Quat::from_rotation_arc(soft * bone, w[1] * bone) * soft).normalize() } else { soft.normalize() };
                }
            }
        }
    }
}

/// How far `turn` goes round `bone` itself, once it points where it does.
fn about(turn: Quat, bone: Vec3) -> f32 {
    use std::f32::consts::{PI, TAU};
    let spun = Quat::from_rotation_arc(bone, turn * bone).inverse() * turn;
    (2.0 * spun.xyz().dot(bone).atan2(spun.w) + PI).rem_euclid(TAU) - PI
}

/// Brings the end of an arm or leg to `to`: the middle joint bends about the axis it is bent about,
/// and then the whole limb swings there. What hangs on it keeps its turn in the world.
fn bends(sk: &Skeleton, g: &mut Globals, [a, b, c]: [usize; 3], to: Vec3) {
    let (l1, l2) = (sk.offsets[b].length(), sk.offsets[c].length());
    let (root, mid, end) = (g.pos[a], g.pos[b], g.pos[c]);
    let far = (to - root).length().clamp((l1 - l2).abs() + 0.05, (l1 + l2) * 0.998);
    let open = |d: f32| ((l1 * l1 + l2 * l2 - d * d) / (2.0 * l1 * l2)).clamp(-1.0, 1.0).acos();
    let (up, low) = (mid - root, end - mid);
    // A straight knee bends forwards and a straight elbow back.
    let ahead = if sk.offsets[b].y.abs() > sk.offsets[b].x.abs() { Vec3::X } else { Vec3::Y * -sk.offsets[b].x.signum() };
    let own = g.rot[a] * ahead;
    let axis = up.cross(low).normalize_or(own);
    let bend = open((end - root).length()) - open(far);
    let q = Quat::from_axis_angle(axis, bend);
    g.rot[b] = (q * g.rot[b]).normalize();
    let end = mid + q * low;
    let swing = Quat::from_rotation_arc((end - root).normalize_or(Vec3::NEG_Y), (to - root).normalize_or(Vec3::NEG_Y));
    g.rot[a] = (swing * g.rot[a]).normalize();
    g.rot[b] = (swing * g.rot[b]).normalize();
    g.pos[b] = root + g.rot[a] * sk.offsets[b];
    let was = g.pos[c];
    g.pos[c] = g.pos[b] + g.rot[b] * sk.offsets[c];
    // Toes, palm and fingers come along.
    for i in c + 1..sk.len() {
        let mut up = sk.parents[i];
        while up.is_some_and(|u| u > c) {
            up = sk.parents[up.unwrap()];
        }
        if up == Some(c) {
            let by = g.pos[c] - was;
            g.pos[i] += by;
        }
    }
}

/// Turns a limb about the line between its ends until the knee or elbow is `high` over the floor.
fn swings_clear(sk: &Skeleton, g: &mut Globals, [a, b, c]: [usize; 3], high: f32) {
    let axis = (g.pos[c] - g.pos[a]).normalize_or(Vec3::Y);
    let lack = high * 0.8 - g.pos[b].y;
    if lack <= 0.0 {
        return;
    }
    let out = (g.pos[b] - g.pos[a]).reject_from_normalized(axis);
    let up = Vec3::Y.reject_from_normalized(axis);
    let (r, steep) = (out.length(), up.length());
    if r * steep < 1e-3 {
        return;
    }
    // Its height goes with the cosine of the angle to straight up.
    let now = (out.dot(up) / (r * steep)).clamp(-1.0, 1.0);
    let want = (now + lack / (r * steep)).min(1.0).acos();
    let side = if out.cross(up).dot(axis) < 0.0 { -1.0 } else { 1.0 };
    let q = Quat::from_axis_angle(axis, side * (now.acos() - want));
    g.rot[a] = (q * g.rot[a]).normalize();
    g.rot[b] = (q * g.rot[b]).normalize();
    g.pos[b] = g.pos[a] + g.rot[a] * sk.offsets[b];
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two minutes on end, every move asked for in turn: it gets into each of them, nothing jumps,
    /// and nothing goes through the floor.
    #[test]
    fn one_move_becomes_another() {
        let sk = crate::own::skeleton();
        let b = Breaking::new(&sk).unwrap();
        for seed in 1..4 {
            let mut one = Breaker::new(&b, Round::Footwork, Vec3::ZERO, seed);
            let mut g = Globals::default();
            let (mut was, mut fast, mut deep, mut waited) = (Globals::default(), vec![], 0.0f32, 0.0f32);
            let mut waits = vec![];
            let mut lefts = vec![];
            let (mut flies, mut hung) = (0.0f32, 0.0f32);
            let mut order = (0..8).cycle().map(|k| Round::ALL[(k * 3 + seed as usize) % 8]);
            one.wants = order.next();
            for f in 0..60 * 120 {
                let n = one.changes;
                one.step(&b, 1.0 / 60.0, &mut g);
                waited += 1.0 / 60.0;
                flies = if b.over(&g) > 0.05 { flies + 1.0 / 60.0 } else { 0.0 };
                hung = hung.max(if one.since < one.fades { flies } else { 0.0 });
                if one.changes > n {
                    lefts.push(one.ends.iter().map(|e| e.length()).fold(0.0, f32::max));
                }
                if one.wants.is_none() {
                    waits.push(waited);
                    waited = 0.0;
                    one.wants = order.next().filter(|r| *r != one.round()).or_else(|| order.next());
                }
                if !was.pos.is_empty() {
                    fast.push((0..sk.len()).map(|j| g.pos[j].distance(was.pos[j]) * 60.0).fold(0.0, f32::max));
                }
                deep = g.pos.iter().map(|p| -p.y).fold(deep, f32::max);
                was = g.clone();
            }
            lefts.sort_by(f32::total_cmp);
            let (half, most) = (lefts[lefts.len() / 2], lefts[lefts.len() - 1]);
            let (longest, fastest) = (waits.iter().copied().fold(0.0, f32::max), fast.iter().copied().fold(0.0, f32::max));
            println!("{} changes, at most {longest:.1} s to a move, left over {:.0} mm (half of them) and {:.0}, fastest {fastest:.1} m/s, deepest {:.0} mm", one.changes, half * 1e3, most * 1e3, deep * 1e3);
            assert!(hung < 0.15, "hangs in the air for {hung:.2} s while changing over");
            assert!(waits.len() > 30 && longest < 10.0, "gets into every move: {waits:.0?}");
            assert!(half < 0.33 && most < 0.45, "changes only where the two are alike");
            assert!(fastest < 20.0 && deep < 0.003, "nothing jumps, nothing goes through the floor");
        }
    }

    /// Small, tall, and with long arms: whatever carries weight is on the floor, hands and feet that
    /// stand there stay there, nothing jumps.
    #[test]
    fn what_carries_weight_stays_on_the_floor() {
        let own = crate::own::skeleton();
        let mut long = own.clone();
        for n in ["LeftForeArm", "LeftHand", "RightForeArm", "RightHand"] {
            let j = long.find(&[n]).unwrap();
            long.offsets[j] *= 1.08;
        }
        for (name, sk) in [("own", own.clone()), ("small", own.scaled(0.86)), ("tall", own.scaled(1.1)), ("long arms", long)] {
            let b = Breaking::new(&sk).unwrap();
            for round in Round::ALL {
                let mut off = vec![];
                let (mut slid, mut steps) = (vec![], 0.0f32);
                let mut was: Option<(Globals, u16)> = None;
                let mut deep = 0.0f32;
                for (f, s) in b.rounds[round as usize].iter().enumerate() {
                    let mut g = Globals::default();
                    b.pose(round, f as f32 / FPS, &mut g);
                    for (k, (n, high)) in PARTS.iter().enumerate() {
                        let j = sk.find(&[n]).unwrap();
                        if s.on >> k & 1 == 1 && k != 2 && k != 3 {
                            off.push((g.pos[j].y - high).abs());
                        }
                        deep = deep.max(-g.pos[j].y);
                        if let Some((w, on)) = &was {
                            if s.on & on & 1 << k != 0 && (HANDS..TRUNK).contains(&k) {
                                slid.push(g.pos[j].distance(w.pos[j]) * FPS);
                            }
                        }
                    }
                    if let Some((w, _)) = &was {
                        for j in 0..sk.len() {
                            steps = steps.max(g.pos[j].distance(w.pos[j]) * FPS);
                        }
                    }
                    was = Some((g, s.on));
                }
                off.sort_by(f32::total_cmp);
                slid.sort_by(f32::total_cmp);
                let nine = |v: &[f32]| v.get(v.len() * 9 / 10).copied().unwrap_or(0.0);
                println!("{name} {round:?}: off the floor {:.0} mm (nine of ten), {:.0} at most; deepest {:.0}; hands slide {:.2} m/s; fastest {steps:.1} m/s", nine(&off) * 1e3, off.last().unwrap_or(&0.0) * 1e3, deep * 1e3, nine(&slid));
                assert!(nine(&off) < 0.045 && off.last().is_none_or(|o| *o < 0.13), "{name} {round:?}: what carries is on the floor, {:.3}", off.last().unwrap());
                assert!(deep < 0.003 && nine(&slid) < 0.7 && steps < 22.0, "{name} {round:?}");
                // A jump of 0.4 s goes 20 cm up.
                let flies = b.rounds[round as usize].split(|s| s.on != 0).map(<[Shape]>::len).max().unwrap_or(0) as f32 / FPS;
                assert!(flies < 0.4, "{name} {round:?} floats for {flies:.2} s");
            }
        }
    }
}
