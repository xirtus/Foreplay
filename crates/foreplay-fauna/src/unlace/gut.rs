//! Guts as ropes with weight: they lie on each other, on the walls of the
//! belly and on the ground, and press each other flat where they touch.

use super::shapes::rise;
use super::{Layer, Point, Stuff};
use crate::coat::{noise, smooth};
use crate::flesh::{each, lie};
use bevy_math::{IVec3, Vec3, vec2, vec3};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

/// How a gut is built.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Build {
    pub name: &'static str,
    /// Bands of muscle that run along it and gather it into pouches.
    pub bands: usize,
    /// How long a pouch is, in radii, and how deep the folds between.
    pub pouch: [f32; 2],
    pub colour: Vec3,
    /// Another colour that shines through in patches: what it is full of.
    pub full: Vec3,
}

#[derive(Clone, Debug)]
pub(crate) struct Rope {
    pub build: Build,
    pub at: Vec<Vec3>,
    pub r: Vec<f32>,
    /// Metres from one point to the next.
    pub step: f32,
    /// How far it has fallen in, 0 to 1: rotten and burst, it lies as a wet rag.
    pub slack: f32,
}

impl Rope {
    /// Along this way, as thick as `size` says from 0 to 1, holding `litres`.
    pub fn new(build: Build, way: &[Vec3], size: impl Fn(f32) -> f32, litres: f32) -> Self {
        let long: f32 = way.windows(2).map(|w| w[0].distance(w[1])).sum();
        let mean = (0..100).map(|i| size(i as f32 / 99.0).powi(2)).sum::<f32>() / 100.0;
        let k = (litres * 1e-3 / (PI * long * mean)).sqrt();
        let thick = k * mean.sqrt();
        let n = ((long / (0.45 * thick)) as usize).max(6);
        let step = long / n as f32;
        let mut at = Vec::with_capacity(n + 1);
        let (mut i, mut gone) = (0, 0.0);
        for j in 0..=n {
            let want = (j as f32 * step).min(long * 0.99999);
            while i + 2 < way.len() && gone + way[i].distance(way[i + 1]) < want {
                gone += way[i].distance(way[i + 1]);
                i += 1;
            }
            let d = way[i].distance(way[i + 1]).max(1e-9);
            at.push(way[i].lerp(way[i + 1], ((want - gone) / d).clamp(0.0, 1.0)));
        }
        let r = (0..=n).map(|j| k * size(j as f32 / n as f32)).collect();
        Self { build, at, r, step, slack: 0.0 }
    }

    /// Leaves no corner that the balls made.
    pub fn soften(&mut self) {
        for _ in 0..2 {
            let old = self.at.clone();
            for i in 1..old.len() - 1 {
                self.at[i] = old[i] * 0.5 + (old[i - 1] + old[i + 1]) * 0.25;
            }
        }
    }

    /// Lays a stretch of it, `t` of the way along, in a heap round `to`.
    pub fn drag(&mut self, t: f32, to: Vec3) {
        let n = self.at.len();
        if self.build.bands > 0 {
            // Too thick to heap: the whole loop slides out together.
            let by = to - self.at[(t * (n - 1) as f32) as usize];
            for (i, p) in self.at.iter_mut().enumerate() {
                *p += by * smooth(0.36, 0.0, (i as f32 / (n - 1) as f32 - t).abs());
            }
            return;
        }
        for i in 0..n {
            let s = (i as f32 - t * n as f32) * self.step;
            let w = smooth(1.05, 0.65, s.abs());
            let a = s * 9.0;
            let heap = to + vec3(0.03 * (0.4 * a).sin() + 0.02 * s, 0.085 * a.sin(), 0.10 * a.cos() + 0.06 * s);
            self.at[i] = self.at[i].lerp(heap, w);
        }
    }
}

/// What is round the guts.
pub(crate) struct Around<'a> {
    /// Metres of free room to the nearest wall, below 0 inside it.
    pub wall: &'a (dyn Fn(Vec3) -> f32 + Sync),
    /// Metres above the ground.
    pub above: &'a (dyn Fn(Vec3) -> f32 + Sync),
    pub down: Vec3,
    /// Organs that keep their place, as balls.
    pub balls: &'a [(Vec3, f32)],
}

struct Cells {
    size: f32,
    all: HashMap<IVec3, Vec<u32>>,
}

impl Cells {
    fn new(points: &[(Vec3, f32)], size: f32) -> Self {
        let mut all: HashMap<IVec3, Vec<u32>> = HashMap::new();
        for (i, p) in points.iter().enumerate() {
            all.entry((p.0 / size).floor().as_ivec3()).or_default().push(i as u32);
        }
        Self { size, all }
    }
    fn near(&self, p: Vec3, mut f: impl FnMut(usize)) {
        let c = (p / self.size).floor().as_ivec3();
        for z in -1..=1 {
            for y in -1..=1 {
                for x in -1..=1 {
                    for &i in self.all.get(&(c + IVec3::new(x, y, z))).into_iter().flatten() {
                        f(i as usize);
                    }
                }
            }
        }
    }
}

/// A place of a rope, from 0 to 1 along it, that is fast: to a place of another
/// rope, or where it is.
pub(crate) type Tie = ((usize, f32), Option<(usize, f32)>);

/// Let them fall until they lie.
pub(crate) fn settle(ropes: &mut [Rope], round: &Around, ties: &[Tie], steps: usize) {
    let mut was: Vec<Vec3> = ropes.iter().flat_map(|r| r.at.clone()).collect();
    let ends: Vec<Vec3> = ties.iter().map(|&((k, t), _)| ropes[k].at[((ropes[k].at.len() - 1) as f32 * t) as usize]).collect();
    fall(ropes, &mut was, round, ties, &ends, &[], steps, None);
    ropes.iter_mut().for_each(Rope::soften);
}

/// Metres a second for every second.
const G: f32 = 9.81;
/// What goes less than so many metres in so many steps sticks where it is. By eye.
const CREEPS: f32 = 0.02;
const RESTS: u16 = 24;
/// How many steps a second has: what falls in one of them is their weight.
pub(crate) const STEPS: f32 = 118.0;

/// Which points of the ropes lie still.
#[derive(Clone, Debug)]
pub(crate) struct Rest {
    still: Vec<bool>,
    /// Where they were when they last went anywhere, and how many steps ago that was.
    from: Vec<Vec3>,
    since: Vec<u16>,
    /// How far off the wall was when they came to rest.
    room: Vec<f32>,
    /// Where they are but for all to and fro, their last step, and what share of a step they do.
    mean: Vec<Vec3>,
    last: Vec<Vec3>,
    gives: Vec<f32>,
    /// Steps since something last pulled.
    alone: u32,
}

impl Rest {
    /// All of them lie still.
    pub fn new(at: &[Vec3], wall: impl Fn(Vec3) -> f32) -> Self {
        Self { still: vec![true; at.len()], from: at.to_vec(), since: vec![0; at.len()], room: at.iter().map(|p| wall(*p)).collect(), mean: at.to_vec(), last: vec![Vec3::ZERO; at.len()], gives: vec![1.0; at.len()], alone: 0 }
    }

    fn wake(&mut self, i: usize, at: Vec3) {
        if self.still[i] {
            self.still[i] = false;
            self.from[i] = at;
            self.mean[i] = at;
        }
        self.since[i] = 0;
    }
}

/// `steps` more of their fall. With `rest` they come to rest one by one as sticky things do,
/// and lie still until something moves them; without it they are brought to rest together at
/// the end. `was` is where their points were one step before, `ends` where the ties to nothing
/// are fast, and `held` what something holds: which point of which rope, from where to where.
#[expect(clippy::too_many_arguments, reason = "all of it is what lies round them")]
pub(crate) fn fall(ropes: &mut [Rope], was: &mut [Vec3], round: &Around, ties: &[Tie], ends: &[Vec3], held: &[(usize, usize, [Vec3; 2])], steps: usize, mut rest: Option<&mut Rest>) {
    let first: Vec<usize> = ropes.iter().scan(0, |n, r| Some(std::mem::replace(n, *n + r.at.len()))).collect();
    let owner: Vec<(usize, usize)> = ropes.iter().enumerate().flat_map(|(k, r)| (0..r.at.len()).map(move |i| (k, i))).collect();
    let mut at: Vec<Vec3> = ropes.iter().flat_map(|r| r.at.clone()).collect();
    let r: Vec<f32> = ropes.iter().flat_map(|r| r.r.clone()).collect();
    let place = |(k, t): (usize, f32)| first[k] + ((ropes[k].at.len() - 1) as f32 * t) as usize;
    let fast: Vec<(usize, Option<usize>, Vec3)> = ties.iter().zip(ends).map(|(&(a, b), &to)| (place(a), b.map(place), to)).collect();
    let held: Vec<(usize, [Vec3; 2])> = held.iter().map(|&(k, i, to)| (first[k] + i, to)).collect();
    let n = at.len();
    let most = r.iter().chain(round.balls.iter().map(|b| &b.1)).copied().fold(0.0, f32::max);
    let still = Cells::new(round.balls, 2.0 * most);
    // Who can touch whom before the lists are made again.
    const AGAIN: usize = 4;
    let mut lists: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    for step in 0..steps {
        let last = rest.is_none() && step + 60 > steps;
        // Gravity, and slime that slows everything.
        let keep = if last { 0.5 } else { 0.90 };
        for i in 0..n {
            // Pressing them apart may lift them, but never throws them up.
            let v = (at[i] - was[i]) * keep;
            let v = (v - round.down * v.dot(round.down).min(0.0)).clamp_length_max(0.012);
            was[i] = at[i];
            if rest.as_deref().is_some_and(|r| r.still[i]) {
                at[i] = was[i];
                continue;
            }
            at[i] += v + round.down * (G / STEPS / STEPS);
        }
        if step % AGAIN == 0 {
            let all: Vec<(Vec3, f32)> = at.iter().copied().zip(r.iter().copied()).collect();
            let cells = Cells::new(&all, 2.0 * most);
            lists = each(n, |i| {
                let (p, (k, me)) = (at[i], owner[i]);
                let close = |q: Vec3, w: f32| (p - q).length_squared() < (r[i] + w + 0.03).powi(2);
                let (mut soft, mut hard) = (Vec::new(), Vec::new());
                cells.near(p, |j| {
                    let kin = owner[j].0 == k && me.abs_diff(owner[j].1) as f32 * ropes[k].step < 1.2 * r[i];
                    if !kin && close(at[j], r[j]) {
                        soft.push(j as u32);
                    }
                });
                still.near(p, |j| {
                    if close(round.balls[j].0, round.balls[j].1) {
                        hard.push(j as u32);
                    }
                });
                (soft, hard)
            });
        }
        let start = rest.is_some().then(|| at.clone());
        let mut touch = vec![false; if rest.is_some() { n } else { 0 }];
        for _ in 0..3 {
            // A pull runs far along a gut at once.
            let runs = if rest.is_some() { 6 } else { 1 };
            for (run, (k, rope)) in (0..runs).flat_map(|run| ropes.iter().enumerate().map(move |r| (run, r))) {
                let n = rope.at.len() - 1;
                for i in 0..n {
                    let i = if run % 2 == 0 { i } else { n - 1 - i };
                    let (a, b) = (first[k] + i, first[k] + i + 1);
                    let d = at[b] - at[a];
                    let l = d.length().max(1e-6);
                    // Pushed together it folds up; it does not push back as a stick does.
                    let soft = if rest.is_some() && l < rope.step { 0.1 } else { 0.5 };
                    let fix = d * (soft * (l - rope.step) / l);
                    at[a] += fix;
                    at[b] -= fix;
                }
                held.iter().for_each(|&(i, [a, b])| at[i] = a.lerp(b, (step + 1) as f32 / steps as f32));
            }
            held.iter().for_each(|&(i, [a, b])| at[i] = a.lerp(b, (step + 1) as f32 / steps as f32));
            for &(a, b, to) in &fast {
                let Some(b) = b else {
                    at[a] = to;
                    continue;
                };
                // The thin one comes to the thick one; two stretches of one gut
                // lie side by side.
                let one = owner[a].0 == owner[b].0;
                let share = if one { 0.5 } else { r[b].powi(2) / (r[a].powi(2) + r[b].powi(2)) };
                let d = at[b] - at[a];
                let miss = (d.length() - if one { 1.02 * (r[a] + r[b]) } else { 0.8 * r[b] }).max(0.0);
                let give = if one { 0.12 } else { 1.0 };
                let d = d.normalize_or_zero() * miss * give;
                at[a] += d * share;
                at[b] -= d * (1.0 - share);
            }
            // What sticks gives way to nothing.
            if let Some(rest) = rest.as_deref() {
                (0..n).filter(|&i| rest.still[i]).for_each(|i| at[i] = was[i]);
            }
            // Out of each other, of the organs and of the walls.
            let asleep = rest.as_deref();
            let moves = each(n, |i| {
                let (p, (k, me)) = (at[i], owner[i]);
                if asleep.is_some_and(|r| r.still[i]) {
                    return p;
                }
                let mut push = Vec3::ZERO;
                let mut away = |q: Vec3, gap: f32, share: f32| {
                    let d = p - q;
                    let l = d.length().max(1e-6);
                    if l < gap {
                        push += d * (share * (gap - l) / l);
                    }
                };
                for j in lists[i].0.iter().map(|&j| j as usize) {
                    let mut gap = 0.96 * (r[i] + r[j]);
                    if owner[j].0 == k {
                        let arc = me.abs_diff(owner[j].1) as f32 * ropes[k].step;
                        gap = gap.min(if asleep.is_some() { 0.6 } else { 0.78 } * arc);
                    }
                    away(at[j], gap, 0.35);
                }
                lists[i].1.iter().map(|&j| j as usize).for_each(|j| away(round.balls[j].0, r[i] + round.balls[j].1, 0.6));
                let gives = asleep.map_or(1.0, |r| r.gives[i]);
                let mut push = gives * push.clamp_length_max(0.02);
                if let Some(start) = &start {
                    // What it lies on carries it, but does not lift it above where it was.
                    let lifts = -push.dot(round.down);
                    let most = (p - start[i]).dot(round.down).max(0.0) + G / STEPS / STEPS;
                    push += round.down * (lifts - most).max(0.0);
                }
                let mut q = p + push;
                let gap = (round.wall)(q) - r[i];
                if gap < 0.0 {
                    let n = rise(q, 0.004, round.wall).normalize_or(-round.down);
                    q -= n * gap.max(-0.03);
                }
                let gap = (round.above)(q) - 0.9 * r[i];
                if gap < 0.0 {
                    // Up from the ground, but sideways off a leg.
                    q -= rise(q, 0.004, round.above).normalize_or(-round.down) * gap.max(-0.03);
                }
                q
            });
            for i in 0..n {
                // What touches the ground hardly slides.
                if (round.above)(moves[i]) < 1.1 * r[i] {
                    was[i] = was[i].lerp(moves[i], 0.7);
                }
                if start.is_some() {
                    touch[i] |= moves[i] != at[i];
                }
                at[i] = moves[i];
            }
        }
        if let (Some(start), Some(rest)) = (start, rest.as_deref_mut()) {
            for i in 0..n {
                if rest.still[i] {
                    at[i] = was[i];
                } else if touch[i] {
                    // What goes to and fro is the balls' doing, not theirs: of that they do
                    // less and less, and of what goes one way soon all.
                    let gone = at[i] - was[i];
                    let back = gone.dot(rest.last[i]) < 0.0;
                    rest.last[i] = gone;
                    rest.gives[i] = (rest.gives[i] * if back { 0.7 } else { 1.25 }).clamp(0.2, 1.0);
                    // The push itself gives hardly any speed: they are soft and slimy.
                    let own = (start[i] - was[i]).length();
                    was[i] = at[i] - 0.5 * gone.clamp_length_max(own);
                }
            }
            rest.alone = if held.is_empty() { rest.alone + 1 } else { 0 };
            // The longer they lie on each other, the better they stick.
            let creeps = CREEPS * (1.0 + rest.alone as f32 / STEPS);
            held.iter().for_each(|h| rest.wake(h.0, at[h.0]));
            for i in 0..n {
                let (k, me) = owner[i];
                if !rest.still[i] {
                    // A pull goes on along it.
                    for j in [(me > 0).then(|| i - 1), (me + 1 < ropes[k].at.len()).then_some(i + 1)].into_iter().flatten() {
                        if rest.still[j] && at[j].distance(at[i]) > (1.0 + 3.0 * creeps) * ropes[k].step {
                            rest.wake(j, at[j]);
                        }
                    }
                }
                if rest.still[i] {
                    // A wall that held it is gone.
                    if step % 8 == 0 && (round.wall)(at[i]) > rest.room[i] + 0.004 {
                        rest.wake(i, at[i]);
                    }
                    continue;
                }
                rest.mean[i] = rest.mean[i].lerp(at[i], 0.12);
                if rest.mean[i].distance(rest.from[i]) > creeps {
                    // It went somewhere: what lay against it, and what hangs on it, may follow.
                    let kin = [(me > 0).then(|| i - 1), (me + 1 < ropes[k].at.len()).then_some(i + 1)];
                    let by = lists[i].0.iter().map(|&j| j as usize).filter(|&j| at[j].distance(at[i]) < 1.15 * (r[i] + r[j]));
                    for j in by.chain(kin.into_iter().flatten()) {
                        rest.wake(j, at[j]);
                    }
                    rest.from[i] = rest.mean[i];
                    rest.since[i] = 0;
                } else {
                    rest.since[i] += 1;
                    if rest.since[i] > RESTS {
                        rest.still[i] = true;
                        rest.room[i] = (round.wall)(at[i]);
                        was[i] = at[i];
                    }
                }
            }
        }
    }
    for (k, rope) in ropes.iter_mut().enumerate() {
        let n = rope.at.len();
        rope.at.copy_from_slice(&at[first[k]..first[k] + n]);
    }
}

/// The skins of the ropes, pressed flat where they lie against something.
pub(crate) fn skins(ropes: &[Rope], round: &Around, fine: f32, seed: u64) -> Vec<Layer> {
    // Finer than the balls, so that the gaps between them do not show.
    let all: Vec<(usize, f32, Vec3, f32)> = ropes
        .iter()
        .enumerate()
        .flat_map(|(k, r)| r.at.iter().zip(&r.r).enumerate().map(move |(i, (p, w))| (k, i as f32 * r.step, *p, *w)))
        .collect();
    let most = all.iter().map(|a| a.3).fold(0.0, f32::max);
    let flat: Vec<(Vec3, f32)> = all.iter().map(|a| (a.2, a.3)).collect();
    let cells = Cells::new(&flat, 2.3 * most);
    let still = Cells::new(round.balls, 2.3 * most);
    ropes
        .iter()
        .enumerate()
        .map(|(k, rope)| {
            let mean = rope.r.iter().sum::<f32>() / rope.r.len() as f32;
            let long = rope.step * (rope.at.len() - 1) as f32;
            let rows = ((long / fine) as usize).max(8);
            let turns = ((TAU * mean / fine) as usize).clamp(16, 170);
            let at = |s: f32| {
                let f = (s / rope.step).clamp(0.0, rope.at.len() as f32 - 1.001);
                let i = f as usize;
                let t = f - i as f32;
                let g = |j: isize| rope.at[(i as isize + j).clamp(0, rope.at.len() as isize - 1) as usize];
                let (p, q, r, s) = (g(-1), g(0), g(1), g(2));
                let c = q + 0.5 * t * (r - p + t * (2.0 * p - 5.0 * q + 4.0 * r - s + t * (3.0 * (q - r) + s - p)));
                (c, rope.r[i] + (rope.r[i + 1] - rope.r[i]) * t)
            };
            let mut frames = Vec::with_capacity(rows + 1);
            let mut side = Vec3::X;
            for j in 0..=rows {
                let s = long * j as f32 / rows as f32;
                let way = (at(s + fine).0 - at(s - fine).0).normalize_or(Vec3::Z);
                side = if j == 0 { way.any_orthonormal_vector() } else { lie(side, way) };
                let (c, r) = at(s);
                frames.push((c, r, way, side, s));
            }
            // How far each spoke reaches before something else is nearer.
            let mut reach: Vec<f32> = each((rows + 1) * turns, |i| {
                let (c, r, way, side, s) = frames[i / turns];
                let a = (i % turns) as f32 / turns as f32 * TAU;
                let d = side * a.cos() + way.cross(side) * a.sin();
                let mut far = 1.10 * r;
                let mut met = |q: Vec3, w: f32| {
                    // Where the way to both is the same.
                    let v = q - c;
                    let along = v.dot(d);
                    if along <= 0.0 {
                        return;
                    }
                    let gap = |t: f32| (t - r) - ((v - d * t).length() - w);
                    if gap(far) > 0.0 {
                        let (mut a, mut b) = (0.0, far);
                        for _ in 0..12 {
                            let m = 0.5 * (a + b);
                            if gap(m) > 0.0 { b = m } else { a = m }
                        }
                        far = a;
                    }
                };
                cells.near(c, |j| {
                    let (o, l, q, w) = all[j];
                    if o != k || (l - s).abs() > 1.9 * r {
                        met(q, w);
                    }
                });
                still.near(c, |j| met(round.balls[j].0, round.balls[j].1));
                let room = |t: f32| (round.wall)(c + d * t).min((round.above)(c + d * t)) - 0.0015;
                if room(far) < 0.0 {
                    let (mut a, mut b) = (0.0, far);
                    for _ in 0..8 {
                        let m = 0.5 * (a + b);
                        if room(m) < 0.0 { b = m } else { a = m }
                    }
                    far = a;
                }
                far.max(0.30 * r)
            });
            // A skin has no corners.
            for _ in 0..3 {
                let old = reach.clone();
                for j in 0..=rows {
                    for i in 0..turns {
                        let g = |dj: isize, di: usize| old[(j as isize + dj).clamp(0, rows as isize) as usize * turns + (i + di) % turns];
                        reach[j * turns + i] = 0.4 * g(0, 0) + 0.15 * (g(1, 0) + g(-1, 0) + g(0, 1) + g(0, turns - 1));
                    }
                }
            }
            let b = rope.build;
            let own = k as u64 * 31 + seed;
            let shape = |j: usize, i: usize| {
                let (c, r, way, side, s) = frames[j];
                let a = i as f32 / turns as f32 * TAU;
                let d = side * a.cos() + way.cross(side) * a.sin();
                let round_it = vec3(a.cos(), a.sin(), 0.0);
                let mut k = 1.0 + 0.045 * noise(vec3(s / r * 0.6, a.cos(), a.sin()) * 1.3, own);
                let (mut pale, mut deep) = (0.0f32, 0.0f32);
                // On the inner side of a bend its wall is thrown into creases.
                let bend = (frames[(j + 2).min(rows)].2 - frames[j.saturating_sub(2)].2) / (4.0 * long / rows as f32);
                let inner = smooth(0.10, 0.55, bend.dot(d) * r);
                let u = s / (0.42 * r) + 0.9 * noise(vec3(s / r * 0.9, 5.0, 0.0) + round_it * 0.5, own + 2);
                let crease = 1.0 - (PI * u).sin().abs().powf(0.40);
                k *= 1.0 - 0.17 * inner * crease;
                deep = deep.max(inner * crease);
                if b.bands > 0 {
                    let f = a / TAU * b.bands as f32 + 0.16 * noise(vec3(s / r * 0.35, 7.0, 0.0), own);
                    // From one band, 0, to the next, 1.
                    let t = f - f.floor();
                    let off = t.min(1.0 - t) * TAU / b.bands as f32 * r;
                    let wide = 0.16 * r.min(0.08);
                    let band = smooth(1.5 * wide, 0.7 * wide, off);
                    let sector = f.floor().rem_euclid(b.bands as f32);
                    // No two pouches are alike, and where gas fills it there are hardly any.
                    let gas = smooth(-0.25, 0.35, noise(vec3(s / r * 0.22, 2.0, 0.0), own + 3) + 0.35 * noise(vec3(s / r * 0.5, sector * 3.0, 1.0), own + 4));
                    let long = b.pouch[0] * r;
                    let u = s / long + 0.37 * sector + 0.55 * noise(vec3(s / r * 0.45, sector * 5.0, 3.0), own) + 0.16 * noise(vec3(s / r * 1.3, t * 2.0, sector), own + 6);
                    let fold = 1.0 - (PI * u).sin().abs().powf(0.55);
                    // Deepest beside a band, shallow half way to the next.
                    let across = (0.35 + 0.65 * (1.0 - (PI * t).sin().powi(2))) * smooth(0.0, 2.5 * wide, off);
                    let much = (1.0 - 0.85 * gas) * (0.6 + 0.6 * noise(vec3(u.floor() * 3.7, sector, 9.0), own)).clamp(0.15, 1.2);
                    k *= 1.0 + 0.06 * (PI * t).sin() - 0.10 * band * (1.0 - 0.5 * gas) - 1.5 * b.pouch[1] * fold * across * much;
                    deep = deep.max(fold.powi(2) * across * much);
                    pale = band;
                } else {
                    // Here it is drawn together, there slack or full of gas.
                    let n = noise(vec3(s / r * 0.16, 1.0, 0.0), own + 5) + 0.5 * noise(vec3(s / r * 0.45, 4.0, 0.0), own + 8);
                    k *= 1.0 + 0.16 * smooth(0.1, 0.6, n) - 0.40 * smooth(-0.10, -0.55, n);
                    let drawn = smooth(-0.15, -0.5, n);
                    k *= 1.0 + 0.05 * drawn * (6.0 * a + 1.5 * noise(vec3(s / r, 0.0, 0.0), own)).sin();
                }
                if rope.slack > 0.0 {
                    // The wall has gone soft: it sinks in from above and wrinkles.
                    let top = smooth(-0.35, 0.8, -d.dot(round.down));
                    let q = c + d * r;
                    let wrinkle = (1.0 - (2.6 * noise(q * 21.0, own + 13)).abs()).max(0.0) + 0.6 * (1.0 - (2.6 * noise(q * 48.0, own + 14)).abs()).max(0.0);
                    k *= 1.0 - rope.slack * (0.62 * top * (0.75 + 0.5 * noise(q * 6.0, own + 12)) + 0.16 * wrinkle - 0.10 * (1.0 - top));
                    deep = deep.max(1.0 - 0.8 * wrinkle);
                }
                // Where it is pressed against something, blood stays.
                deep = deep.max(0.9 * smooth(0.99, 0.86, reach[j * turns + i % turns] / r));
                let end = (s / (0.8 * r)).min((long - s) / (0.8 * r)).clamp(0.0, 1.0);
                k *= (end * (2.0 - end)).sqrt();
                (c + d * (reach[j * turns + i % turns] * k), d, [pale, deep], s, a)
            };
            let points = each((rows + 1) * (turns + 1), |n| {
                let (j, i) = (n / (turns + 1), n % (turns + 1));
                let (p, d, [pale, deep], s, a) = shape(j, i);
                let du = shape(j, (i + 1) % turns).0 - shape(j, (i + turns - 1) % turns).0;
                let dv = shape((j + 1).min(rows), i % turns).0 - shape(j.saturating_sub(1), i % turns).0;
                let normal = du.cross(dv).normalize_or(d);
                let normal = if normal.dot(d) < 0.0 { -normal } else { normal };
                let full = smooth(-0.35, 0.45, noise(p * 9.0, own + 9) + 0.5 * noise(p * 26.0, own + 11));
                let colour = b.colour.lerp(b.full, 0.75 * full).lerp(vec3(0.60, 0.40, 0.33), 0.60 * pale).lerp(vec3(0.115, 0.012, 0.010), 0.85 * deep);
                Point { pos: p, normal, colour, on: vec2(s, a), bones: [crate::plan::bone::LOIN as u8, 0, 0, 0], weights: [1.0, 0.0, 0.0, 0.0] }
            });
            let row = turns as u32 + 1;
            let mut faces = Vec::with_capacity(rows * turns * 6);
            for j in 0..rows as u32 {
                for i in 0..turns as u32 {
                    let a = j * row + i;
                    faces.extend([a, a + 1, a + row, a + 1, a + row + 1, a + row]);
                }
            }
            Layer { stuff: if b.bands > 0 { Stuff::Colon } else { Stuff::Gut }, points, faces }
        })
        .collect()
}

/// The thin sheet that carries a gut, with fat along its vessels: from the gut
/// towards the middle of each of its loops.
pub(crate) fn veil(rope: &Rope, round: &Around, seed: u64) -> Layer {
    let n = rope.at.len();
    let span = ((0.24 / rope.step) as usize).max(3);
    let mean = |i: usize| {
        let (a, b) = (i.saturating_sub(span), (i + span).min(n - 1));
        rope.at[a..=b].iter().sum::<Vec3>() / (b - a + 1) as f32
    };
    let hearts: Vec<Vec3> = (0..n).map(mean).collect();
    const WIDE: usize = 14;
    let mut points = Vec::new();
    for i in 0..n {
        let heart = (0..5).map(|k| hearts[(i + k * span / 6).saturating_sub(span / 3).min(n - 1)]).sum::<Vec3>() / 5.0;
        for j in 0..=WIDE {
            let t = j as f32 / WIDE as f32;
            let s = i as f32 * rope.step;
            let to = heart - rope.at[i];
            let mut p = rope.at[i] + to * t * 0.92;
            // It hangs, and lies in small folds.
            let fold = noise(vec3(s * 26.0, t * 2.0, 0.0), seed) + 0.5 * noise(vec3(s * 60.0, t * 4.0, 4.0), seed);
            let across = to.cross(round.down).normalize_or(Vec3::X);
            p += across * fold * 0.007 * smooth(0.0, 0.3, t) + round.down * 0.02 * (PI * t).sin();
            let gap = (round.above)(p) - 0.003;
            if gap < 0.0 {
                p += round.down * gap;
            }
            let gap = (round.wall)(p) - 0.002;
            if gap < 0.0 {
                p -= rise(p, 0.004, round.wall).normalize_or(Vec3::ZERO) * gap.max(-0.02);
            }
            points.push(Point {
                pos: p,
                normal: Vec3::Y,
                colour: vec3(0.60, 0.36, 0.27).lerp(vec3(0.70, 0.54, 0.30), smooth(-0.2, 0.5, noise(p * 22.0, seed + 3)) * smooth(0.05, 0.5, t)),
                on: vec2(s, t),
                bones: [crate::plan::bone::LOIN as u8, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
    }
    let row = WIDE as u32 + 1;
    let mut faces = Vec::new();
    for i in 0..n as u32 - 1 {
        for j in 0..WIDE as u32 {
            let a = i * row + j;
            faces.extend([a, a + 1, a + row, a + 1, a + row + 1, a + row]);
        }
    }
    let at: Vec<Vec3> = points.iter().map(|p| p.pos).collect();
    for (p, n) in points.iter_mut().zip(crate::flesh::facing(&at, &faces)) {
        p.normal = n;
    }
    Layer { stuff: Stuff::Veil, points, faces }
}
