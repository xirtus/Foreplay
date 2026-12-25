//! Guts as ropes with weight: they lie on each other, on the walls of the
//! belly and on the ground, and press each other flat where they touch.

use super::shapes::rise;
use super::{Layer, Point, Stuff};
use crate::coat::{noise, smooth};
use crate::flesh::{each, lie};
use bevy_math::{IVec3, Quat, Vec3, vec2, vec3};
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
        Self { build, at, r, step }
    }

    /// Lays a stretch of it, `t` of the way along, in a heap round `to`.
    pub fn drag(&mut self, t: f32, to: Vec3) {
        let n = self.at.len();
        for i in 0..n {
            let s = (i as f32 - t * n as f32) * self.step;
            let w = smooth(1.05, 0.65, s.abs());
            let a = s * 9.0;
            let heap = to + vec3(0.03 * (0.4 * a).sin() + 0.02 * s, 0.085 * a.sin(), 0.10 * a.cos() + 0.06 * s);
            self.at[i] = self.at[i].lerp(heap, w);
        }
    }

    pub fn litres(&self) -> f32 {
        self.r.iter().map(|r| PI * r * r * self.step).sum::<f32>() * 1e3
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
    let first: Vec<usize> = ropes.iter().scan(0, |n, r| Some(std::mem::replace(n, *n + r.at.len()))).collect();
    let owner: Vec<(usize, usize)> = ropes.iter().enumerate().flat_map(|(k, r)| (0..r.at.len()).map(move |i| (k, i))).collect();
    let mut at: Vec<Vec3> = ropes.iter().flat_map(|r| r.at.clone()).collect();
    let r: Vec<f32> = ropes.iter().flat_map(|r| r.r.clone()).collect();
    let mut was = at.clone();
    let place = |(k, t): (usize, f32)| first[k] + ((ropes[k].at.len() - 1) as f32 * t) as usize;
    let fast: Vec<(usize, Option<usize>, Vec3)> = ties.iter().map(|&(a, b)| (place(a), b.map(place), at[place(a)])).collect();
    let n = at.len();
    let most = r.iter().chain(round.balls.iter().map(|b| &b.1)).copied().fold(0.0, f32::max);
    let still = Cells::new(round.balls, 2.0 * most);
    // Who can touch whom before the lists are made again.
    const AGAIN: usize = 4;
    let mut lists: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    for step in 0..steps {
        let last = step + 60 > steps;
        // Gravity, and slime that slows everything.
        let keep = if last { 0.5 } else { 0.90 };
        for i in 0..n {
            let v = ((at[i] - was[i]) * keep).clamp_length_max(0.012);
            was[i] = at[i];
            at[i] += v + round.down * 0.0007;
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
        for _ in 0..3 {
            for (k, rope) in ropes.iter().enumerate() {
                for i in 0..rope.at.len() - 1 {
                    let (a, b) = (first[k] + i, first[k] + i + 1);
                    let d = at[b] - at[a];
                    let l = d.length().max(1e-6);
                    let fix = d * (0.5 * (l - rope.step) / l);
                    at[a] += fix;
                    at[b] -= fix;
                }
            }
            for &(a, b, to) in &fast {
                let Some(b) = b else {
                    at[a] = to;
                    continue;
                };
                // The thin one comes to the thick one.
                let d = at[b] - at[a];
                let miss = (d.length() - 0.8 * r[b]).max(0.0);
                let share = r[b].powi(2) / (r[a].powi(2) + r[b].powi(2));
                let d = d.normalize_or_zero() * miss;
                at[a] += d * share;
                at[b] -= d * (1.0 - share);
            }
            // Out of each other, of the organs and of the walls.
            let moves = each(n, |i| {
                let (p, (k, me)) = (at[i], owner[i]);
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
                        gap = gap.min(0.78 * arc);
                    }
                    away(at[j], gap, 0.35);
                }
                lists[i].1.iter().map(|&j| j as usize).for_each(|j| away(round.balls[j].0, r[i] + round.balls[j].1, 0.6));
                let mut q = p + push.clamp_length_max(0.02);
                let gap = (round.wall)(q) - r[i];
                if gap < 0.0 {
                    let n = rise(q, 0.004, round.wall).normalize_or(-round.down);
                    q -= n * gap.max(-0.03);
                }
                let gap = (round.above)(q) - 0.9 * r[i];
                if gap < 0.0 {
                    q += round.down * gap;
                }
                q
            });
            for i in 0..n {
                // What touches the ground hardly slides.
                if (round.above)(moves[i]) < 1.1 * r[i] {
                    was[i] = was[i].lerp(moves[i], 0.7);
                }
                at[i] = moves[i];
            }
        }
    }
    for (k, rope) in ropes.iter_mut().enumerate() {
        let n = rope.at.len();
        rope.at.copy_from_slice(&at[first[k]..first[k] + n]);
        // No corner that the balls left.
        for _ in 0..2 {
            let old = rope.at.clone();
            for i in 1..n - 1 {
                rope.at[i] = old[i] * 0.5 + (old[i - 1] + old[i + 1]) * 0.25;
            }
        }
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
            let turns = ((TAU * mean / fine) as usize).clamp(14, 110);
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
                let mut k = 1.0 + 0.035 * noise(vec3(s / r * 0.6, a.cos(), a.sin()) * 1.3, own);
                let mut pale = 0.0;
                if b.bands > 0 {
                    let f = a / TAU * b.bands as f32 + 0.10 * noise(vec3(s / r * 0.4, 7.0, 0.0), own);
                    let off = (f - f.round()).abs() * TAU / b.bands as f32 * r;
                    let band = smooth(0.30 * r.min(0.03) + 0.004, 0.10 * r.min(0.03), off);
                    let sector = f.floor().rem_euclid(b.bands as f32);
                    let long = b.pouch[0] * r;
                    let u = s / long + 0.37 * sector + 0.16 * noise(vec3(s / r * 0.7, sector, 3.0), own);
                    let fold = (PI * u).sin().abs().powf(0.45);
                    k *= 1.0 - 0.09 * band - b.pouch[1] * (1.0 - fold) * (1.0 - band);
                    pale = band;
                } else {
                    // Here and there it draws itself together.
                    k *= 1.0 - 0.16 * smooth(0.25, 0.75, noise(vec3(s / r * 0.34, 1.0, 0.0), own + 5));
                }
                let end = (s / (0.8 * r)).min((long - s) / (0.8 * r)).clamp(0.0, 1.0);
                k *= (end * (2.0 - end)).sqrt();
                (c + d * (reach[j * turns + i % turns] * k), d, pale, s, a)
            };
            let points = each((rows + 1) * (turns + 1), |n| {
                let (j, i) = (n / (turns + 1), n % (turns + 1));
                let (p, d, pale, s, a) = shape(j, i);
                let du = shape(j, (i + 1) % turns).0 - shape(j, (i + turns - 1) % turns).0;
                let dv = shape((j + 1).min(rows), i % turns).0 - shape(j.saturating_sub(1), i % turns).0;
                let normal = du.cross(dv).normalize_or(d);
                let normal = if normal.dot(d) < 0.0 { -normal } else { normal };
                let full = smooth(-0.35, 0.45, noise(p * 9.0, own + 9) + 0.5 * noise(p * 26.0, own + 11));
                let colour = b.colour.lerp(b.full, 0.75 * full).lerp(vec3(0.62, 0.47, 0.38), 0.55 * pale);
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

/// Turn a way round a point: for the first guess of a coil.
pub(crate) fn coil(from: Vec3, to: Vec3, wide: f32, turns: f32, points: usize, seed: u64) -> Vec<Vec3> {
    let along = (to - from).normalize_or(Vec3::Z);
    let side = along.any_orthonormal_vector();
    (0..points)
        .map(|i| {
            let t = i as f32 / (points - 1) as f32;
            let a = TAU * turns * t;
            let r = wide * (0.45 + 0.55 * (a * 0.21).sin().abs() + 0.2 * noise(vec3(t * 30.0, 0.0, 0.0), seed));
            from.lerp(to, t) + Quat::from_axis_angle(along, a) * side * r
        })
        .collect()
}
