// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Soft arms: octopus, squid, and whatever is made up from them. An arm has no
//! joints of its own; here it is a line that can point anywhere at every place
//! along it, and grow longer and thinner.
//!
//! Measured:
//! - An octopus crawls with no rhythm and in any direction: from moment to
//!   moment it picks the arms that can push it on, and they push by growing
//!   longer (Levy 2015, doi 10.1016/j.cub.2015.02.064).
//! - 3 arms, give or take 1, are on the ground at a time, from 2 to 6; the front
//!   pair less than the others. The bend sits at the foot, and the third of the
//!   arm before it stretches most (Katija 2025, doi 10.1038/s41586-025-09379-z).
//! - It reaches by a bend that runs from the root to the tip, faster and faster
//!   until shortly before the end, at 5 to 50 cm/s, 26 to 33 cm far (Gutfreund
//!   1996, doi 10.1523/JNEUROSCI.16-22-07297.1996), while the arm behind the bend
//!   grows by 0.57 of its length, give or take 0.41 (Hanassy 2015, doi
//!   10.1088/1748-3190/10/3/035001).
//! - It crawls at 0.62 body lengths a second (at most 1.94), swims at 1.27 and
//!   jets at 1.73 (at most 3.29) (Huffard 2006, doi 10.1242/jeb.02435).
//! - Swimming, the arms open from along its way to nearly across it and close in
//!   0.44 s; all of it takes 1.32 s (Kazakidi 2015, ICRA).
//! - A squid's two tentacles strike in 20 to 40 ms at some 2 m/s and grow by 0.43
//!   to 0.80 (Kier and Van Leeuwen 1997, J Exp Biol 200:41). See [`strike`].
//! - A giant Pacific octopus at rest breathes 8 to 12 times a minute (health and
//!   welfare assessment tool, Oregon Sea Grant R-20-011), a common one of some
//!   500 g in warm water 20 to 51 times (Wells 1979, J Exp Biol 78:87). Breathing
//!   in takes less than a third of it (Wells and Smith 1985, J Exp Biol 116:375).
//! - Its middle stands some 0.26 of an arm over the ground at rest (photographs
//!   of giant Pacific octopuses, by the thread that grew the body).
//!
//! Guesses: where along an arm its foot is, how much lower the body is carried
//! on its way, how near two arms may come, how much faster it breathes on its way
//! and how far the sack empties in a jet, how the loose end lies and curls, how fast a free arm follows the water, and that a
//! bigger one is slower by the root of its size.

use super::Ask;
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// How the body gets about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Going {
    Crawls,
    Swims,
    /// Mantle first, arms trailing in a bundle.
    Jets,
}

/// One arm of a body, as it was built: straight outward, on the level.
#[derive(Clone, Debug, PartialEq)]
pub struct Built {
    /// Its root, from the middle of the body.
    pub root: Vec3,
    /// Which way it goes, on the level.
    pub out: Vec3,
    /// From each joint to the next (m). One less than there are joints.
    pub gaps: Vec<f32>,
}

/// Minimum supported arm/body length (m) to keep ratios finite.
const MIN_LONG: f32 = 1e-4;
const DEFAULT_LONG: f32 = 0.40;
const MIN_BODY: f32 = 1e-4;
const DEFAULT_BODY: f32 = 0.25;

#[inline]
fn safe_pos(v: f32, min: f32, fallback: f32) -> f32 {
    if v.is_finite() { v.max(min) } else { fallback }
}

#[inline]
fn safe_dt(dt: f32) -> f32 {
    if dt.is_finite() && dt > 0.0 { dt } else { 0.0 }
}

#[inline]
fn safe_floor(floor: &impl Fn(Vec3) -> f32, p: Vec3) -> f32 {
    let y = floor(p);
    if y.is_finite() { y } else { 0.0 }
}

/// A body with eight arms like the spokes of a wheel. `long` is the length of
/// an arm (m), `body` that of the body without them.
#[must_use]
pub fn eight(long: f32, body: f32) -> Vec<Built> {
    let long = safe_pos(long, MIN_LONG, DEFAULT_LONG);
    let body = safe_pos(body, MIN_BODY, DEFAULT_BODY);
    // front to back, left and right in turn
    let gaps: Vec<f32> = (0..23).map(|k| 0.93f32.powi(k)).collect();
    let sum: f32 = gaps.iter().sum();
    (0..8)
        .map(|k| {
            let round = (0.5 + (k / 2) as f32) * PI / 4.0 * if k % 2 == 0 { 1.0 } else { -1.0 };
            let out = Vec3::new(round.sin(), 0.0, round.cos());
            Built { root: out * 0.14 * body, out, gaps: gaps.iter().map(|g| g / sum * long).collect() }
        })
        .collect()
}

/// A place on an arm: its turn (+Z on along the arm, -Y the suckers), where it
/// starts, and how much thicker it is than when it was built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bone {
    pub turn: Quat,
    pub at: Vec3,
    pub thick: f32,
}

#[derive(Clone, Debug)]
struct Limb {
    built: Built,
    /// How far along each joint is, 0 to 1.
    along: Vec<f32>,
    long: f32,
    /// Which way it points from each joint on, eased once and twice.
    first: Vec<Vec3>,
    dirs: Vec<Vec3>,
    /// How much longer it is there than built.
    grown: Vec<f32>,
    at: Vec<Vec3>,
    /// Where it holds the ground, and how firmly, 0 to 1.
    foot: Option<Vec3>,
    held: f32,
    /// How far its foot draws it from where it would lie.
    drawn: Vec3,
    /// Reaching for a place: how long already, how long in all (s).
    reach: Option<(Vec3, f32, f32)>,
    /// It was told to reach there, and holds on to it.
    told: Option<Vec3>,
    /// Seconds since it let go.
    free: f32,
    /// Its own chance, 0 to 1, and how it lies.
    own: f32,
    curl: f32,
    /// How far it bows out of its neighbour's way, round the body.
    bow: f32,
    /// How far round from it the nearer neighbour is.
    near: f32,
}

/// Where along the arm its foot is.
const FOOT: f32 = 0.5;
/// A foot is put down this far out, and let go this far out, against the
/// length of the arm up to it.
const STEP: [f32; 2] = [0.72, 1.45];
/// How far a bend is from straight to folded, along the arm.
const BEND: f32 = 0.22;
/// How high its middle is over the ground at rest and on its way, against an arm.
const HIGH: [f32; 2] = [0.26, 0.20];
/// Two neighbours come no nearer than this, seen from the middle.
const APART: f32 = 0.38;
/// How much of an arm the web ties to its neighbours.
const WEB: f32 = 0.37;
/// How much of a breath goes in.
const IN: f32 = 0.30;
/// From one closing of the arms to the next (s), and how long they close.
const STROKE: [f32; 2] = [1.32, 0.44];

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let span = b - a;
    if !span.is_finite() || span.abs() < 1e-6 {
        return f32::from(u8::from(x >= b));
    }
    let t = ((x - a) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn luck(a: f32, b: f32) -> f32 {
    ((a * 127.1 + b * 311.7).sin() * 43_758.547).rem_euclid(1.0)
}

/// How far a bend has run at `t` of its time, both 0 to 1: faster and faster
/// until 0.7 of the time, then it slows down.
#[must_use]
pub fn runs(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    // the speed goes up like a parabola's side and comes down like its top
    let (peak, up, down) = (0.7f32, 0.7 / 2.0, 0.3 * 2.0 / 3.0);
    let way = if t < peak { t * t / (2.0 * peak) } else { let u = (t - peak) / (1.0 - peak); up + 0.3 * (u - u * u * u / 3.0) };
    way / (up + down)
}

/// A squid's tentacles `t` seconds after they are let go: how much longer
/// they are than at rest. Out in 30 ms, back within the second.
#[must_use]
pub fn strike(t: f32) -> f32 {
    0.69 * smooth(0.0, 0.030, t) * (1.0 - smooth(0.08, 0.8, t))
}

/// Something on many arms.
#[derive(Clone, Debug)]
pub struct Octopus {
    /// The middle of its arms.
    pub at: Vec3,
    pub yaw: f32,
    pub vel: Vec3,
    pub going: Going,
    /// Its body without the arms (m).
    pub body: f32,
    limbs: Vec<Limb>,
    /// How much slower than one with arms of 40 cm.
    slow: f32,
    /// How its body is turned, eased.
    turn: Quat,
    /// Seconds into a stroke, and since it began.
    stroke: f32,
    time: f32,
    /// How much it goes in each way now, eased: crawls, swims, jets.
    ways: [f32; 3],
    /// How far through a breath it is, 0 to 1, and how full its sack.
    breath: f32,
    full: f32,
    /// Where its siphon points, turned from straight back.
    aim: Quat,
    /// Pre-allocated per-limb scratch buffers reused across `sits`/`step` (zero steady-state allocs).
    scratch_dirs: Vec<Vec3>,
    scratch_grown: Vec<f32>,
}

impl Octopus {
    #[must_use]
    pub fn new(built: Vec<Built>, body: f32, at: Vec3, yaw: f32, own: f32) -> Self {
        let body = safe_pos(body, MIN_BODY, DEFAULT_BODY);
        let at = if at.is_finite() { at } else { Vec3::ZERO };
        let yaw = if yaw.is_finite() { yaw } else { 0.0 };
        let own = if own.is_finite() { own } else { 0.0 };
        let turn = Quat::from_rotation_y(yaw);
        let mut max_joints = 0usize;
        let limbs = built
            .into_iter()
            .enumerate()
            .map(|(k, mut b)| {
                let raw_long: f32 = b.gaps.iter().copied().filter(|g| g.is_finite() && *g > 0.0).sum();
                let long = safe_pos(raw_long, MIN_LONG, DEFAULT_LONG);
                let gap_count = b.gaps.len();
                if gap_count > 0 && raw_long <= 0.0 {
                    let fill = long / gap_count as f32;
                    for g in &mut b.gaps {
                        *g = fill;
                    }
                } else {
                    let min_gap = MIN_LONG / gap_count.max(1) as f32;
                    for g in &mut b.gaps {
                        *g = if g.is_finite() && *g > 0.0 { *g } else { min_gap };
                    }
                }
                let norm_sum: f32 = b.gaps.iter().sum::<f32>().max(MIN_LONG);
                let mut along = Vec::with_capacity(gap_count + 1);
                along.push(0.0);
                for g in &b.gaps {
                    along.push(along[along.len() - 1] + g / norm_sum);
                }
                let (n, out) = (along.len(), turn * b.out.normalize_or(Vec3::Z));
                max_joints = max_joints.max(n);
                let root = if b.root.is_finite() { b.root } else { Vec3::ZERO };
                let at_pts = along.iter().map(|a| at + turn * root + out * a * norm_sum).collect();
                let limb_own = luck(own + 3.0, k as f32 + 1.0);
                b.root = root;
                b.out = b.out.normalize_or(Vec3::Z);
                Limb { along, long: norm_sum, first: vec![out; n], dirs: vec![out; n], grown: vec![1.0; n], at: at_pts, foot: None, held: 0.0, drawn: Vec3::ZERO, reach: None, told: None, free: limb_own, own: limb_own, curl: if limb_own > 0.5 { 1.0 } else { -1.0 }, bow: 0.0, near: f32::MAX, built: b }
            })
            .collect::<Vec<Limb>>();
        let slow = (limbs.iter().map(|l| l.long).fold(0.0, f32::max) / 0.40).max(0.1).sqrt();
        let breath = luck(own, 8.0);
        Self {
            slow,
            at,
            yaw,
            vel: Vec3::ZERO,
            going: Going::Crawls,
            body,
            limbs,
            turn,
            stroke: 0.0,
            time: own * 100.0,
            ways: [1.0, 0.0, 0.0],
            breath,
            full: fills(breath),
            aim: Quat::from_rotation_y(sideways(own)),
            scratch_dirs: vec![Vec3::Z; max_joints],
            scratch_grown: vec![1.0; max_joints],
        }
    }

    /// Length of its longest arm.
    fn long(&self) -> f32 {
        self.limbs.iter().map(|l| l.long).fold(0.0, f32::max)
    }

    /// How high its middle is carried over the ground: at rest, or on its way.
    #[must_use]
    pub fn carried(&self, goes: bool) -> f32 {
        (HIGH[usize::from(goes)] * self.long()).min(0.75 * self.body)
    }

    /// How full of water its sack is: 0 to 1 as it breathes, down to -1.5 at the
    /// end of a jet.
    #[must_use]
    pub fn full(&self) -> f32 {
        self.full
    }

    /// Where its siphon points, turned from straight back.
    #[must_use]
    pub fn aim(&self) -> Quat {
        self.aim
    }

    /// How much it crawls, swims and jets now. Together 1, and never at once.
    #[must_use]
    pub fn ways(&self) -> [f32; 3] {
        self.ways
    }

    /// Water in and out.
    fn breathes(&mut self, dt: f32) {
        let now = [Going::Crawls, Going::Swims, Going::Jets].map(|g| f32::from(u8::from(g == self.going)));
        let soft = 1.0 - (-3.0 * dt / self.slow).exp();
        for (w, to) in self.ways.iter_mut().zip(now) {
            *w += (to - *w) * soft;
        }
        // 10 a minute with arms of 80 cm, and as life goes by the quarter power of its mass
        let long = 6.0 * (self.long() / 0.80).max(0.02).powf(0.75);
        let works = (self.vel.length() / self.body * self.slow).min(1.0);
        self.breath = (self.breath + dt / long * (1.0 + 0.6 * works)).fract();
        // a jet empties it while the arms would close
        let begins = STROKE[0] - STROKE[1];
        let jet = -1.5 + 2.5 * smooth(0.0, begins, self.stroke) * (1.0 - smooth(begins, STROKE[0], self.stroke));
        let want = fills(self.breath) + (jet - fills(self.breath)) * self.ways[2];
        self.full += (want - self.full) * (1.0 - (-14.0 * dt / self.slow).exp());
        // to one side as it sits, and towards the arms when it goes mantle first
        let side = sideways(luck(self.limbs[0].own, 2.0));
        let aim = Quat::from_rotation_y(side * self.ways[0]) * Quat::from_rotation_x(-0.9 * (1.0 - self.ways[0]));
        self.aim = self.aim.slerp(aim, soft).normalize();
    }

    /// How far round the body each arm is where the web ends, from where it grew.
    fn round(&self) -> Vec<f32> {
        let back = self.turn.inverse();
        self.limbs
            .iter()
            .map(|l| {
                let p = back * (l.at[l.along.partition_point(|a| *a < WEB) - 1] - self.at);
                let out = l.built.out;
                (p.x.atan2(p.z) - out.x.atan2(out.z) + PI).rem_euclid(TAU) - PI
            })
            .collect()
    }

    /// Neighbours that come close bow away from each other, as the web between
    /// them has no more to give.
    fn spreads(&mut self, dt: f32) {
        let n = self.limbs.len();
        let round = self.round();
        let grew = |l: &Limb| l.built.out.x.atan2(l.built.out.z);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|a, b| grew(&self.limbs[*a]).total_cmp(&grew(&self.limbs[*b])));
        let mut by = vec![0.0; n];
        for l in &mut self.limbs {
            l.near = f32::MAX;
        }
        for i in 0..n {
            let (a, b) = (order[i], order[(i + 1) % n]);
            let was = (grew(&self.limbs[b]) - grew(&self.limbs[a])).rem_euclid(TAU);
            let gap = was + round[b] - round[a];
            let miss = (APART.min(0.6 * was) - gap).max(0.0);
            for k in [a, b] {
                self.limbs[k].near = self.limbs[k].near.min(gap);
            }
            by[a] -= miss;
            by[b] += miss;
        }
        for (l, by) in self.limbs.iter_mut().zip(by) {
            l.bow = (l.bow + (14.0 * by - 1.0 * l.bow) * dt / self.slow).clamp(-0.5, 0.5);
        }
    }

    /// Lays its arms out on the ground at once, as if it had sat there for long.
    pub fn sits(&mut self, ground: impl Fn(Vec2) -> f32) {
        let floor = |p: Vec3| {
            let y = ground(Vec2::new(p.x, p.z));
            if y.is_finite() { y } else { 0.0 }
        };
        let (at, turn, time) = (self.at, self.turn, self.time);
        for l in &mut self.limbs {
            let n = l.at.len();
            if self.scratch_dirs.len() < n {
                self.scratch_dirs.resize(n, Vec3::Z);
                self.scratch_grown.resize(n, 1.0);
            }
            let (root, out) = (at + turn * l.built.root, turn * l.built.out);
            let p = root + out * 0.9 * FOOT * l.long;
            (l.foot, l.held) = (Some(p.with_y(floor(p))), 1.0);
            let dirs = &mut self.scratch_dirs[..n];
            let grown = &mut self.scratch_grown[..n];
            l.lies(root, out, Vec3::ZERO, time, &floor, dirs, grown);
            l.first.copy_from_slice(dirs);
            l.dirs.copy_from_slice(dirs);
            l.grown.copy_from_slice(grown);
            l.moves(0.0, root, dirs, grown, &floor);
        }
    }

    /// Lets arm `k` reach for a place in the world and hold on to it, or go on
    /// as it likes.
    pub fn reach(&mut self, k: usize, place: Option<Vec3>) {
        let l = &mut self.limbs[k];
        if l.told.is_none() && let Some(p) = place {
            l.lets_go();
            l.reach = Some((p, 0.0, takes(p.distance(l.at[0]))));
        }
        if l.told.is_some() && place.is_none() {
            l.lets_go();
        }
        l.told = place;
    }

    /// How many arms hold the ground.
    #[must_use]
    pub fn standing(&self) -> usize {
        self.limbs.iter().filter(|l| l.foot.is_some()).count()
    }

    /// Where each arm holds on.
    pub fn feet(&self) -> impl Iterator<Item = Option<Vec3>> {
        self.limbs.iter().map(|l| l.foot)
    }

    /// How its body is turned, and its middle.
    #[must_use]
    pub fn trunk(&self) -> (Quat, Vec3) {
        (self.turn, self.at)
    }

    /// Whether its arms close now, from 0 (just open) to 1 (closed), while it swims.
    #[must_use]
    pub fn closes(&self) -> f32 {
        smooth(STROKE[0] - STROKE[1], STROKE[0], self.stroke)
    }

    /// The bones of arm `k`, from the root to the tip.
    #[must_use]
    pub fn arm(&self, k: usize) -> Vec<Bone> {
        let l = &self.limbs[k];
        // each goes on from the one before with the least turn, so nothing twists
        let mut z = self.turn * l.built.out;
        let mut turn = self.turn * Quat::from_rotation_arc(Vec3::Z, l.built.out);
        (0..l.at.len())
            .map(|i| {
                let to = l.dirs[i.min(l.dirs.len() - 2)];
                turn = (Quat::from_rotation_arc(z, to) * turn).normalize();
                z = to;
                Bone { turn, at: l.at[i], thick: l.grown[i].max(0.3).sqrt().recip() }
            })
            .collect()
    }

    /// On by `dt`. `ground` is its height at a place.
    pub fn step(&mut self, dt: f32, ask: Ask, ground: impl Fn(Vec2) -> f32) {
        let dt = safe_dt(dt);
        if dt == 0.0 {
            return;
        }
        let floor = |p: Vec3| {
            let y = ground(Vec2::new(p.x, p.z));
            if y.is_finite() { y } else { 0.0 }
        };
        let place = if ask.place.is_finite() { ask.place } else { self.at };
        self.time += dt;
        let off = place - self.at;
        let high = |p: Vec3| p.y - floor(p);
        let body = safe_pos(self.body, MIN_BODY, DEFAULT_BODY);
        let up = 1.6 * body;
        let far = off.length() / body;
        // off the ground only when in a hurry or when the place is up in the water
        self.going = match self.going {
            _ if ask.hurry && far > 1.0 => Going::Jets,
            Going::Crawls if high(place) > up && far > 0.5 => Going::Swims,
            Going::Swims | Going::Jets if high(place) > up || high(self.at) > 0.9 * body => Going::Swims,
            _ => Going::Crawls,
        };
        let crawls = smooth(0.05, 0.4, self.vel.with_y(0.0).length() / body * self.slow);
        let lies = self.carried(false) + (self.carried(true) - self.carried(false)) * crawls;
        let (pace, eager) = match self.going {
            Going::Crawls => (0.62, 2.0),
            Going::Swims => (1.27, 2.0),
            Going::Jets => (1.73, 5.0),
        };
        // a bigger one takes its time, as a longer pendulum does
        let (pace, eager) = (pace / self.slow, eager / self.slow);
        self.stroke = if self.going == Going::Crawls { 0.0 } else { (self.stroke + dt / self.slow) % STROKE[0] };
        let near = smooth(0.0, 1.2, far);
        let mut want = off.normalize_or_zero() * pace * body * near;
        match self.going {
            Going::Crawls => {
                want = want.with_y(0.0).normalize_or_zero() * pace * body * smooth(0.0, 1.2, off.with_y(0.0).length() / body);
                // it only goes as well as its arms push
                let push = self.limbs.iter().map(|l| l.held).sum::<f32>();
                want *= smooth(0.0, 2.0, push);
                want.y = ((floor(self.at) + lies - self.at.y) * 3.0).clamp(-0.6 * body, 0.6 * body);
            }
            // it surges when its arms close
            Going::Swims => want *= 0.55 + 1.35 * self.closes().max(1.0 - smooth(0.0, 0.5, self.stroke)),
            // and when its sack empties
            Going::Jets => want *= 0.60 + 1.2 * self.closes().max(1.0 - smooth(0.0, 0.5, self.stroke)),
        }
        self.vel += (want - self.vel) * (1.0 - (-eager * dt).exp());
        self.at += self.vel * dt;
        self.at.y = self.at.y.max(floor(self.at) + 0.6 * lies);
        // crawling it goes any way round and only slowly looks ahead; off the ground its mantle leads
        let flat = self.vel.with_y(0.0);
        if flat.length() > 0.1 * body / self.slow && self.going == Going::Crawls {
            let miss = (flat.x.atan2(flat.z) - self.yaw + PI).rem_euclid(TAU) - PI;
            self.yaw += miss.clamp(-0.4, 0.4) * dt / self.slow;
        }
        let stands = Quat::from_rotation_y(self.yaw);
        let lead = if self.going == Going::Crawls { Vec3::Y } else { (self.vel + Vec3::Y * 0.15 * body).normalize_or(Vec3::Y) };
        self.turn = self.turn.slerp((Quat::from_rotation_arc(Vec3::Y, lead) * stands).normalize(), 1.0 - (-3.0 * dt / self.slow).exp()).normalize();
        if self.going == Going::Crawls {
            self.chooses(dt, &floor);
        } else {
            for l in self.limbs.iter_mut().filter(|l| l.told.is_none()) {
                l.lets_go();
            }
        }
        self.breathes(dt);
        self.spreads(dt);
        let (at, turn, vel, stroke, time, going, slow) = (self.at, self.turn, self.vel, self.stroke, self.time / self.slow, self.going, self.slow);
        for l in &mut self.limbs {
            let n = l.at.len();
            if self.scratch_dirs.len() < n {
                self.scratch_dirs.resize(n, Vec3::Z);
                self.scratch_grown.resize(n, 1.0);
            }
            let dirs = &mut self.scratch_dirs[..n];
            let grown = &mut self.scratch_grown[..n];
            let root = at + turn * l.built.root;
            let out = turn * l.built.out;
            if going == Going::Crawls {
                l.lies(root, out, vel / body, time, &floor, dirs, grown);
            } else {
                l.trails(out, turn * Vec3::Y, stroke, going == Going::Jets, time, dirs, grown);
            }
            if l.reach.is_some() || l.told.is_some() {
                l.unrolls(dt, root, out, dirs, grown, &floor);
            }
            l.moves(dt / slow, root, dirs, grown, &floor);
        }
    }

    /// Which arms let go, and which take hold.
    fn chooses(&mut self, dt: f32, floor: &impl Fn(Vec3) -> f32) {
        let speed = self.vel.with_y(0.0).length() / self.body;
        let way = self.vel.with_y(0.0).normalize_or_zero();
        let goes = speed > 0.08 / self.slow;
        let round = self.round();
        let mut stand = self.standing();
        let mut hold = stand + self.limbs.iter().filter(|l| l.reach.is_some() && l.told.is_none()).count();
        // most drawn out first
        let mut order: Vec<usize> = (0..self.limbs.len()).collect();
        let drawn = |l: &Limb| l.foot.map_or(0.0, |f| f.distance(l.at[0]) / (FOOT * l.long));
        order.sort_by(|a, b| drawn(&self.limbs[*b]).total_cmp(&drawn(&self.limbs[*a])));
        for k in order {
            let l = &mut self.limbs[k];
            l.free += dt;
            let Some(f) = l.foot else { continue };
            if l.told.is_some() {
                continue;
            }
            let to = (f - l.at[0]).with_y(0.0);
            let turned = to.normalize_or_zero().dot((self.turn * l.built.out).with_y(0.0).normalize_or_zero()) < 0.2;
            let long = drawn(l);
            let done = long > STEP[1] || round[k].abs() > 0.7 || l.free > 0.5 && l.near < 0.5 * APART && round[k].abs() > 0.25 || goes && (turned || long < 0.35);
            // standing still they all lie; on its way it needs only a few
            let spare = goes && hold > 4 && l.free > 0.6;
            if stand > 2 && (done || spare) || stand > 1 && long > 1.25 * STEP[1] {
                l.lets_go();
                hold -= 1;
                stand -= 1;
            }
        }
        let wanted = if goes { 3 + usize::from(luck((self.time * 0.7).floor(), 5.0) > 0.6) } else { self.limbs.len() };
        while hold < wanted {
            let turn = self.turn;
            let score = |k: usize, l: &Limb| {
                // those behind push it on; the front pair feels its way instead
                let pushes = -(turn * l.built.out).dot(way);
                pushes + 0.8 * luck(l.own * 9.0, (self.time * 1.3).floor()) + 0.5 * l.free.min(2.0) - if goes && k < 2 { 0.7 } else { 0.0 }
            };
            let next = self.limbs.iter().enumerate().filter(|(_, l)| l.foot.is_none() && l.reach.is_none() && l.told.is_none() && l.free > 0.25).max_by(|a, b| score(a.0, a.1).total_cmp(&score(b.0, b.1))).map(|a| a.0);
            let Some(k) = next else { break };
            let (time, vel) = (self.time, self.vel);
            let l = &mut self.limbs[k];
            let out = (turn * l.built.out).with_y(0.0).normalize_or(Vec3::Z);
            let side = Quat::from_rotation_y((luck(l.own, time) - 0.5) * 0.4) * out;
            // one ahead takes hold far out and is drawn in, one behind close by and pushes off
            let far = if goes { STEP[0] + 0.25 * way.dot(out) } else { 0.9 };
            let took = takes(far * FOOT * l.long);
            let p = self.at + turn * l.built.root + side * far * FOOT * l.long + vel.with_y(0.0).clamp_length_max(0.62 * self.body / self.slow) * took;
            l.reach = Some((p.with_y(floor(p)), 0.0, took));
            hold += 1;
        }
    }
}

/// How full the sack is, `t` of the way through a breath: in fast, out slowly.
fn fills(t: f32) -> f32 {
    smooth(0.0, IN, t) * (1.0 - smooth(IN, 1.0, t))
}

/// To which side the siphon points on one that sits, and how far.
fn sideways(own: f32) -> f32 {
    (0.7 + 0.5 * luck(own, 6.0)).copysign(own - 0.5)
}

/// How long it takes to reach `far` (m): 30 cm in some 1.1 s, which is 50 cm/s at the fastest.
fn takes(far: f32) -> f32 {
    // the fastest is 1.82 times the mean, see `runs`
    1.82 * far.max(0.02) / (0.5 * (far / 0.30).sqrt()).max(0.05)
}

impl Limb {
    fn lets_go(&mut self) {
        if self.foot.take().is_some() || self.reach.take().is_some() {
            self.free = 0.0;
        }
        self.reach = None;
        self.told = None;
    }

    /// How thick it is there (m), a cone 26 cm long and 17 mm wide (Gutfreund 1998).
    fn round(&self, along: f32) -> f32 {
        0.033 * self.long * (1.05 - along)
    }

    /// On the ground: over to its foot and on beyond, or loose above it.
    #[allow(clippy::too_many_arguments)]
    fn lies(
        &self,
        root: Vec3,
        out: Vec3,
        vel: Vec3,
        time: f32,
        floor: &impl Fn(Vec3) -> f32,
        dirs_out: &mut [Vec3],
        grown_out: &mut [f32],
    ) {
        let n = self.at.len().min(dirs_out.len()).min(grown_out.len());
        if n == 0 {
            return;
        }
        let limb_long = safe_pos(self.long, MIN_LONG, DEFAULT_LONG);
        let foot_len = (FOOT * limb_long).max(MIN_LONG * FOOT);
        let foot = self.foot.or(self.reach.map(|r| r.0)).filter(|_| self.told.is_none());
        let flat = out.with_y(0.0).normalize_or(Vec3::Z);
        // a loose one drifts back a little
        let (to, far) = foot.map_or_else(
            || ((flat - vel.with_y(0.0) * 0.5).normalize_or(flat), 0.95),
            |f| ((f - root).with_y(0.0).normalize_or(flat), (f - root).length() / foot_len),
        );
        let grown = far.max(0.75);
        let end = foot.unwrap_or(root + to * far * foot_len);
        let end = end.with_y(safe_floor(floor, end) + self.round(FOOT) + if foot.is_none() { 0.05 * limb_long } else { 0.0 });
        // over to the foot in one arch, higher when it is close
        let arch = 0.16 + 1.2 * (1.0 - far).max(0.0);
        let side = to.cross(Vec3::Y) * self.curl * (0.05 + 0.10 * self.own) * foot_len - to.cross(Vec3::Y) * self.bow * WEB * limb_long;
        let on = |u: f32| {
            let uc = u.clamp(0.0, 1.0);
            root.lerp(end, uc) + Vec3::Y * arch * foot_len * 4.0 * uc * (1.0 - uc) * (1.0 - 0.5 * uc) * 0.6 + side * (PI * uc.powf(1.6)).sin()
        };
        dirs_out[..n].fill(to);
        grown_out[..n].fill(1.0);
        let mut p = root;
        for i in 0..n - 1 {
            let (a, b) = (self.along[i], self.along[i + 1]);
            if a < FOOT {
                // the third before the foot gives most
                let e = grown - 1.0;
                let far = |a: f32| {
                    let u = (a / FOOT).min(1.0);
                    (u + e * if u < 2.0 / 3.0 { 0.5 * u } else { 1.0 / 3.0 + 2.0 * (u - 2.0 / 3.0) }) / (1.0 + e)
                };
                let (from, next) = (on(far(a)), on(far(b)));
                let seg_len = ((b - a) * limb_long).max(1e-6);
                dirs_out[i] = (next - from).normalize_or(to);
                grown_out[i] = ((next - from).length() / seg_len).clamp(0.6, 1.9);
                p = next;
            } else {
                // the rest lies on the ground in a slow bow that winds up towards the tip
                let u = (a - FOOT) / (1.0 - FOOT);
                let slow = (time * 0.13 + self.own * 9.0).sin();
                let bow = self.curl * (0.9 * u * (0.7 + 0.5 * slow) + 3.4 * u * u * u * (0.6 + 0.4 * self.own));
                let way = Quat::from_rotation_y(bow) * to;
                let next = p + way * (b - a) * limb_long;
                let rise = if foot.is_none() { 0.04 * limb_long * (1.0 - u) } else { 0.0 };
                let next = next.with_y(safe_floor(floor, next) + self.round(b) + rise);
                dirs_out[i] = (next - p).normalize_or(to);
                p = next;
            }
        }
    }

    /// Off the ground: opening and closing round the way it goes.
    #[allow(clippy::too_many_arguments)]
    fn trails(
        &self,
        out: Vec3,
        lead: Vec3,
        stroke: f32,
        jets: bool,
        time: f32,
        dirs_out: &mut [Vec3],
        grown_out: &mut [f32],
    ) {
        let open = |t: f32| {
            let t = t.rem_euclid(STROKE[0]);
            let begins = STROKE[0] - STROKE[1];
            0.20 + (0.95 * FRAC_PI_2 - 0.20) * smooth(0.10, 0.76, t) * (1.0 - smooth(begins, STROKE[0], t))
        };
        let grown = if jets { 1.0 } else { 1.0 + 0.15 * smooth(0.1, 0.94, stroke) * (1.0 - smooth(0.94, STROKE[0], stroke)) };
        for ((a, d), g) in self.along.iter().zip(dirs_out.iter_mut()).zip(grown_out.iter_mut()) {
            let sway = 0.10 * a * (time * 1.7 + self.own * TAU + 3.0 * a).sin();
            // the tip comes after the root
            let wide = if jets { 0.07 } else { open(stroke - 0.16 * a) } + sway;
            *d = out * wide.sin() - lead * wide.cos();
            *g = grown;
        }
    }

    /// Reaching: a bend runs along it. Before the bend it already lies where it
    /// is going; behind it, it still hangs back.
    fn unrolls(&mut self, dt: f32, root: Vec3, out: Vec3, dirs: &mut [Vec3], grown: &mut [f32], floor: &impl Fn(Vec3) -> f32) {
        let (place, t, took) = self.reach.unwrap_or((self.told.unwrap_or(root), 1.0, 1.0));
        let t = t + dt;
        let done = (t / took).min(1.0);
        let mut holds = 1.0;
        if let Some(p) = self.told {
            // straight there, as long as it can grow, and no longer than it needs to be
            let to = p - root;
            let far = to.length() / self.long;
            let more = (far / 0.92).clamp(1.0, 1.98);
            holds = (far / more).min(0.92);
            let way = to.normalize_or(out);
            for i in 0..dirs.len() {
                let past = smooth(holds, holds + 0.08, self.along[i]);
                // what is left over winds round what it holds
                dirs[i] = (Quat::from_axis_angle(way.any_orthonormal_vector(), self.curl * past * 9.0 * (self.along[i] - holds)) * way).normalize_or(way);
                grown[i] = 1.0 + (more - 1.0) * smooth(0.0, 0.8, done) * (1.0 - past);
            }
        }
        if done < 1.0 {
            let bend = runs(done) * (holds.max(FOOT) + BEND) - BEND;
            let back = (-(place - root).normalize_or(out) + Vec3::Y * 0.8).normalize();
            for i in 0..dirs.len() {
                let past = smooth(bend, bend + BEND, self.along[i]);
                let to = dirs[i];
                // folded back over its upper side
                let axis = to.cross(Vec3::Y).normalize_or(Vec3::X);
                // a step only lifts it over, a reach begins folded
                let whole = to.angle_between(back).min(if self.told.is_some() { 2.6 } else { 0.6 });
                dirs[i] = Quat::from_axis_angle(axis, whole * past) * to;
                grown[i] += (1.0 - grown[i]) * past;
            }
            self.reach = Some((place, t, took));
        } else if self.reach.take().is_some() && self.told.is_none() {
            self.foot = Some(place.with_y(floor(place)));
            self.free = 0.0;
        }
    }

    /// Follows, the tip slower than the root, and stands on its foot.
    fn moves(&mut self, dt: f32, root: Vec3, dirs: &[Vec3], grown: &[f32], floor: &impl Fn(Vec3) -> f32) {
        let n = self.at.len();
        for i in 0..n {
            let soft = 1.0 - (-(16.0 - 7.0 * self.along[i]) * dt).exp();
            let ease = |from: Vec3, to: Vec3| {
                // round, not through the middle
                let (axis, angle) = Quat::from_rotation_arc(from, to).to_axis_angle();
                (Quat::from_axis_angle(axis, angle * soft) * from).normalize_or(to)
            };
            self.first[i] = ease(self.first[i], dirs[i]);
            self.dirs[i] = ease(self.dirs[i], self.first[i]);
            self.grown[i] += (grown[i] - self.grown[i]) * soft;
        }
        let holds = if self.foot.is_some() { 1.0 } else { 0.0 };
        self.held += (holds - self.held) * (1.0 - (-9.0 * dt).exp());
        self.at[0] = root;
        for i in 0..n - 1 {
            self.at[i + 1] = self.at[i] + self.dirs[i] * self.built.gaps[i] * self.grown[i];
        }
        {
            let k = self.along.partition_point(|a| *a < FOOT).min(n - 1);
            // held, it is drawn onto its foot; let go, it swings back from there
            let off = self.foot.map_or(self.drawn * (-9.0 * dt).exp(), |f| (f + Vec3::Y * self.round(FOOT) - self.at[k]) * smooth(0.0, 1.0, self.held));
            self.drawn = off;
            for i in 1..n {
                self.at[i] += off * smooth(0.0, 1.0, (i as f32 / k as f32).min(1.0));
            }
        }
        // never through the ground
        for i in 1..n {
            self.at[i].y = self.at[i].y.max(floor(self.at[i]) + 0.6 * self.round(self.along[i]));
        }
        for i in 0..n - 1 {
            // flesh gives only so far
            let gap = self.built.gaps[i].max(1e-6);
            let to = (self.at[i + 1] - self.at[i]).clamp_length(0.45 * gap, 2.0 * gap);
            self.at[i + 1] = self.at[i] + to;
            self.dirs[i] = to.normalize_or(self.dirs[i]);
            self.grown[i] = to.length() / gap;
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod guard_tests {
    use super::*;

    #[test]
    fn guards_degenerate_lengths_gaps_ground_and_dt_with_reused_scratch() {
        for long in [0.0, -1.0, f32::NAN, f32::INFINITY, 1e-8, 1.0] {
            for body in [0.0, -1.0, f32::NAN, 0.25] {
                let mut o = Octopus::new(eight(long, body), body, Vec3::ZERO, 0.2, 0.3);
                o.sits(|_| f32::NAN);
                let cap_d = o.scratch_dirs.capacity();
                let cap_g = o.scratch_grown.capacity();
                for dt in [0.0, -1.0, f32::NAN, 1.0 / 120.0, 0.25] {
                    o.step(
                        dt,
                        Ask { place: Vec3::new(1.5, 0.2, 0.8), hurry: dt > 0.1 },
                        |_| f32::INFINITY,
                    );
                    assert!(o.at.is_finite() && o.vel.is_finite() && o.turn.is_finite(), "long={long} body={body} dt={dt}");
                    assert!(o.full().is_finite() && o.aim().is_finite());
                    for k in 0..8 {
                        assert!(o.arm(k).iter().all(|b| b.at.is_finite() && b.turn.is_finite() && b.thick.is_finite()));
                    }
                }
                assert_eq!(o.scratch_dirs.capacity(), cap_d);
                assert_eq!(o.scratch_grown.capacity(), cap_g);
            }
        }

        // Zero/NaN gaps inside custom Built limbs must not panic or emit NaN.
        let bad_built = vec![Built {
            root: Vec3::splat(f32::NAN),
            out: Vec3::ZERO,
            gaps: vec![0.0, -0.5, f32::NAN, 0.0],
        }];
        let mut custom = Octopus::new(bad_built, 0.0, Vec3::splat(f32::INFINITY), f32::NAN, f32::NAN);
        custom.sits(|_| 0.0);
        custom.step(1.0 / 60.0, Ask { place: Vec3::Z, hurry: false }, |_| 0.0);
        assert!(custom.at.is_finite() && custom.arm(0).iter().all(|b| b.at.is_finite()));
    }
}
