// SPDX-License-Identifier: MPL-2.0
//! Kelp is not a leaf: it has no stiff rib, it hangs in the water like wet cloth. [`Drape`] takes
//! a flat blade, tears it into straps, fixes its base and lets it settle in moving water: threads
//! that keep their length, a rim that has grown longer than the middle, a little weight, drag, and
//! eddies. It is solved once per shape (position based dynamics) and then reused.
use crate::rng::{Rng, wander};
use crate::{Dial, Style};
use bevy_math::{Quat, Vec2, Vec3};
use std::borrow::Cow;

/// What hangs, and the water it hangs in. Metres and seconds.
#[derive(Clone, Copy, Debug)]
pub struct Drape {
    pub length: f32,
    /// From the middle to the rim of the whole blade.
    pub half_width: f32,
    /// How wide the whole blade is along its length, 0 to 1 each.
    pub outline: fn(f32) -> f32,
    /// How many straps the swell has torn it into; 1 leaves it whole.
    pub straps: usize,
    /// How much longer the rims have grown than the middle.
    pub excess: f32,
    /// 0 is film, 1 is thick leather.
    pub stiff: f32,
    /// Which way the base points.
    pub base: Vec3,
    /// How far the base curls over by itself before it hangs, in radians.
    pub curl: f32,
    /// How it sinks, in metres a second squared: 0 floats in place, 0.3 hangs.
    pub weight: f32,
    /// The water while it settles, in metres a second.
    pub stream: Vec3,
    /// Eddies, against the stream.
    pub eddies: f32,
    /// It lies on the ground here, below its base.
    pub floor: f32,
    /// Threads across one strap, and along.
    pub grid: [usize; 2],
}

/// A settled blade; its base is the origin.
#[derive(Clone, Debug)]
pub struct Draped {
    pub straps: usize,
    pub grid: [usize; 2],
    pub points: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Metres across the whole blade from its middle, and along it, when it lay flat.
    pub flat: Vec<Vec2>,
    /// Half the width of the strap there.
    pub half: Vec<f32>,
}

impl Draped {
    #[must_use]
    pub const fn index(&self, strap: usize, across: usize, along: usize) -> usize {
        (strap * self.grid[1] + along) * self.grid[0] + across
    }

    /// The same blade stiffer or limper, flatter or more ruffled, without solving it again. The
    /// middle of every strap keeps its length.
    pub(crate) fn styled(&self, style: &Style) -> Cow<'_, Self> {
        if style.plain(Dial::Softness) && style.plain(Dial::Ruffle) {
            Cow::Borrowed(self)
        } else {
            let [soft, ruffle] = [Dial::Softness, Dial::Ruffle].map(|d| style.times(d));
            // leather hardly waves: past the usual it takes more to see it
            Cow::Owned(self.reshaped(soft, ruffle + 1.5 * (ruffle - 1.0).max(0.0)))
        }
    }

    fn reshaped(&self, soft: f32, ruffle: f32) -> Self {
        let [nx, ny] = self.grid;
        let mut out = self.clone();
        for k in 0..self.straps {
            let mid = |j: usize| self.points[self.index(k, nx / 2, j)];
            let across =
                |j: usize| self.points[self.index(k, nx - 1, j)] - self.points[self.index(k, 0, j)];
            let start = (mid(2.min(ny - 1)) - mid(0)).normalize_or(Vec3::Y);
            let mut at = mid(0);
            for j in 0..ny {
                let step = mid(j) - mid(j.saturating_sub(1));
                let was = (mid((j + 1).min(ny - 1)) - mid(j.saturating_sub(1))).normalize_or(start);
                // stiff: it goes on the way it starts; limp: its own weight takes it down
                let t = j as f32 / (ny - 1) as f32;
                let to = |d: Vec3| {
                    if soft < 1.0 {
                        (d * soft + start * (1.0 - soft) * (0.35 + 0.65 * d.dot(start).max(0.0)))
                            .normalize_or(start)
                    } else {
                        (d - Vec3::Y * ((soft - 1.0) * 1.6 * ease(t * 2.5))).normalize_or(d)
                    }
                };
                at += to(step.normalize_or(start)) * step.length();
                let turn = Quat::from_rotation_arc(was, to(was));
                // the way across, without its small waves
                let side = (j.saturating_sub(4)..(j + 5).min(ny))
                    .map(across)
                    .sum::<Vec3>()
                    .normalize_or(Vec3::X);
                for i in 0..nx {
                    let q = self.index(k, i, j);
                    let d = self.points[q] - mid(j);
                    let flat = side * d.dot(side);
                    out.points[q] = at + turn * (flat + (d - flat) * ruffle);
                }
            }
        }
        // straps that were one blade stay one blade
        for k in 1..self.straps {
            for j in 0..ny {
                let (a, b) = (self.index(k - 1, nx - 1, j), self.index(k, 0, j));
                if self.points[a].distance_squared(self.points[b]) < 1e-10 {
                    let mid = (out.points[a] + out.points[b]) * 0.5;
                    (out.points[a], out.points[b]) = (mid, mid);
                }
            }
        }
        out.normals = self
            .normals
            .iter()
            .enumerate()
            .map(|(q, n)| {
                // each normal turns the way the cloth round it has turned
                let (i, j, k) = (q % nx, q / nx % ny, q / (nx * ny));
                let frame = |p: &[Vec3]| {
                    let x = p[self.index(k, (i + 1).min(nx - 1), j)]
                        - p[self.index(k, i.saturating_sub(1), j)];
                    let y = p[self.index(k, i, (j + 1).min(ny - 1))]
                        - p[self.index(k, i, j.saturating_sub(1))];
                    let f = x.cross(y).normalize_or(*n);
                    let x = x.normalize_or(f.any_orthonormal_vector());
                    [x, f, x.cross(f)]
                };
                let (was, is) = (frame(&self.points), frame(&out.points));
                (is[0] * n.dot(was[0]) + is[1] * n.dot(was[1]) + is[2] * n.dot(was[2]))
                    .normalize_or(is[1])
            })
            .collect();
        out
    }
}

struct Thread {
    a: u32,
    b: u32,
    rest: f32,
    pull: f32,
}

fn ease(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

impl Drape {
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn settle(&self, seed: u64) -> Draped {
        let [nx, ny] = self.grid;
        let n = self.straps.max(1);
        let mut rng = Rng::new(seed ^ 0xD4A9);
        // where the tears run, how deep they go, and how much of each strap has worn away
        let mut edges = vec![-1.0_f32];
        for _ in 0..n {
            edges.push(edges[edges.len() - 1] + rng.range(0.55, 1.45));
        }
        let all = edges[n] + 1.0;
        for e in &mut edges {
            *e = (*e + 1.0) / all * 2.0 - 1.0;
        }
        let mut tears: Vec<f32> = (0..=n).map(|_| rng.range(0.13, 0.46)).collect();
        (tears[0], tears[n]) = (2.0, 2.0);
        let left: Vec<f32> = (0..n)
            .map(|_| if n > 1 { rng.range(0.35, 1.25) } else { 1.0 })
            .collect();
        let at = |k: usize, i: usize, j: usize| (k * ny + j) * nx + i;
        let mut flat = vec![Vec2::ZERO; n * nx * ny];
        let mut half = vec![0.0; n * nx * ny];
        for k in 0..n {
            let wide = edges[k + 1] - edges[k];
            for j in 0..ny {
                let t = j as f32 / (ny - 1) as f32;
                let w = self.half_width * (self.outline)(t).max(0.01);
                let gap = |tear: f32| 0.13 * wide * ease((t - tear) / 0.4);
                let (mut a, mut b) = (edges[k] + gap(tears[k]), edges[k + 1] - gap(tears[k + 1]));
                if n > 1 {
                    // straps end narrow and blunt
                    let end = 0.26 * (b - a) * ((t - 0.72) / 0.28).max(0.0).powi(2);
                    (a, b) = (a + end, b - end);
                }
                let y = if t < 0.5 {
                    t
                } else {
                    0.5 + (t - 0.5) * left[k]
                };
                for i in 0..nx {
                    let u = i as f32 / (nx - 1) as f32;
                    let ragged = if j + 1 == ny {
                        rng.range(-0.012, 0.012)
                    } else {
                        0.0
                    };
                    flat[at(k, i, j)] =
                        Vec2::new((a + (b - a) * u) * w, (y + ragged) * self.length);
                    half[at(k, i, j)] = (b - a) * 0.5 * w;
                }
            }
        }

        let base = self.base.normalize_or(Vec3::Y);
        let side = Vec3::Y.cross(base).normalize_or(Vec3::X);
        let face = side.cross(base);
        // the base is thick: it bends in an arc of its own, cupped like a hand
        let held = if self.curl > 0.0 { (ny / 7).max(2) } else { 2 };
        let arc = held as f32 / (ny - 1) as f32 * self.length;
        let cup = self.half_width * 0.85;
        let mut p: Vec<Vec3> = flat
            .iter()
            .map(|f| {
                let (mut at, mut left) = (Vec3::ZERO, f.y.max(0.0));
                let bend = |s: f32| Quat::from_axis_angle(side, self.curl * (s / arc).min(1.0));
                let bit = arc / 8.0;
                let mut s = 0.0;
                while left > 0.0 {
                    let go = left.min(bit);
                    at += bend(s + go * 0.5) * base * go;
                    (left, s) = (left - go, s + go);
                }
                let out = bend(f.y) * face;
                if self.curl > 0.0 {
                    let a = f.x / cup;
                    at += side * (a.sin() * cup) - out * ((1.0 - a.cos()) * cup);
                } else {
                    at += side * f.x;
                }
                at + out * (rng.gauss() * 0.002 * f.y.min(0.2) / 0.2)
            })
            .collect();
        let mut threads = Vec::new();
        let patches: Vec<f32> = (0..n * ny * 2).map(|_| rng.range(0.3, 1.7)).collect();
        for k in 0..n {
            for j in 0..ny {
                for i in 0..nx {
                    let u = i as f32 / (nx - 1) as f32 * 2.0 - 1.0;
                    let grown = 1.0
                        + self.excess
                            * u.abs().powf(2.2)
                            * patches[(k * ny + j / 3) * 2 + usize::from(u > 0.0)]
                            * ease((j as f32 / ny as f32 - 0.05) * 5.0);
                    let mut tie = |i2: usize, j2: usize, more: f32, pull: f32| {
                        let (a, b) = (at(k, i, j), at(k, i2, j2));
                        threads.push(Thread {
                            a: a as u32,
                            b: b as u32,
                            rest: flat[a].distance(flat[b]) * more,
                            pull,
                        });
                    };
                    if j + 1 < ny {
                        tie(i, j + 1, grown, 1.0);
                    }
                    if i + 1 < nx {
                        tie(i + 1, j, 1.0, 1.0);
                        if j + 1 < ny {
                            tie(i + 1, j + 1, 0.5 + 0.5 * grown, 0.35);
                        }
                    }
                    if i > 0 && j + 1 < ny {
                        tie(i - 1, j + 1, 0.5 + 0.5 * grown, 0.35);
                    }
                    // leather resists folding, across more than along
                    if j + 2 < ny {
                        tie(i, j + 2, grown, 0.03 + 0.20 * self.stiff);
                    }
                    // the base is as thick as a finger and bends in a wide arc
                    let thick = 1.0 - ease(j as f32 / ny as f32 * 3.2);
                    if j + 5 < ny && thick > 0.0 {
                        tie(i, j + 5, 1.0, 0.75 * thick * self.stiff);
                    }
                    if i + 2 < nx {
                        tie(i + 2, j, 1.0, 0.10 + 0.45 * self.stiff);
                    }
                }
            }
        }
        // neighbours are one blade until the tear between them
        let mut welds = Vec::new();
        for (k, tear) in tears.iter().enumerate().take(n).skip(1) {
            for j in 0..ny {
                if j as f32 / (ny - 1) as f32 <= *tear {
                    welds.push((at(k - 1, nx - 1, j), at(k, 0, j)));
                }
            }
        }

        let own: Vec<(f32, u32)> = (0..n)
            .map(|_| (rng.range(0.7, 1.35), rng.next_u64() as u32))
            .collect();
        let eddy = rng.next_u64() as u32;
        let fixed = |q: usize| (q / nx) % ny < held;
        let start = p.clone();
        let mut v = vec![Vec3::ZERO; p.len()];
        let (step, steps) = (0.05_f32, 220);
        let speed = self.stream.length().max(0.05) * self.eddies;
        for s in 0..steps {
            let now = s as f32 * step;
            let old = p.clone();
            for q in 0..p.len() {
                if fixed(q) {
                    continue;
                }
                let (heavy, seed) = own[q / (nx * ny)];
                let c = p[q];
                // eddies of a hand's breadth and more, a few of them each strap's own
                let swirl = Vec3::new(
                    wander(c.y * 5.0 + now * 0.12, eddy)
                        + 0.5 * wander(c.z * 9.0 - now * 0.1, seed),
                    1.0 * wander(c.x * 6.5 - now * 0.1, eddy ^ 5)
                        + 0.5 * wander(c.x * 8.0 + c.z * 3.0, seed ^ 5),
                    wander(c.x * 4.0 + c.y * 4.0 + now * 0.14, eddy ^ 9)
                        + 0.8 * wander(c.y * 7.0 + c.x * 3.0, seed ^ 9),
                );
                let water = self.stream + swirl * speed;
                let push = (water - v[q]) * 2.2 - Vec3::Y * (self.weight * heavy);
                v[q] += push * step;
                p[q] += v[q] * step;
            }
            // at the end it only has to get its lengths right
            for _ in 0..if s + 20 < steps { 14 } else { 45 } {
                for t in &threads {
                    let (a, b) = (t.a as usize, t.b as usize);
                    let d = p[b] - p[a];
                    let long = d.length().max(1e-6);
                    let fix = d * ((long - t.rest) / long * 0.5 * t.pull);
                    p[a] += fix;
                    p[b] -= fix;
                }
                for &(a, b) in &welds {
                    let mid = (p[a] + p[b]) * 0.5;
                    (p[a], p[b]) = (mid, mid);
                }
                for (q, p) in p.iter_mut().enumerate() {
                    if fixed(q) {
                        *p = start[q];
                    }
                    p.y = p.y.max(self.floor);
                }
            }
            for q in 0..p.len() {
                v[q] = (p[q] - old[q]) / step * 0.98;
            }
        }

        let mut normals = vec![Vec3::ZERO; p.len()];
        for k in 0..n {
            for j in 0..ny {
                for i in 0..nx {
                    let x = p[at(k, (i + 1).min(nx - 1), j)] - p[at(k, i.saturating_sub(1), j)];
                    let y = p[at(k, i, (j + 1).min(ny - 1))] - p[at(k, i, j.saturating_sub(1))];
                    // soft thick rims: the face rolls over at them
                    let u = i as f32 / (nx - 1) as f32 * 2.0 - 1.0;
                    let n = x.cross(y).normalize_or(face);
                    // only where it is torn: above that the straps are one smooth hand
                    let tear = tears[if u < 0.0 { k } else { k + 1 }];
                    let t = j as f32 / (ny - 1) as f32;
                    let open = if tear > 1.0 {
                        1.0
                    } else {
                        ease((t - tear) / 0.12)
                    };
                    normals[at(k, i, j)] =
                        (n + x.normalize_or(side) * (0.42 * open * u.powi(3))).normalize_or(n);
                }
            }
        }
        for &(a, b) in &welds {
            let mid = (normals[a] + normals[b]).normalize_or(face);
            (normals[a], normals[b]) = (mid, mid);
        }
        Draped {
            straps: n,
            grid: self.grid,
            points: p,
            normals,
            flat,
            half,
        }
    }
}

/// Settles many shapes at once, one thread each.
pub(crate) fn settle_all(shapes: Vec<Drape>, seed: u64) -> Vec<Draped> {
    let many = std::thread::available_parallelism().map_or(4, usize::from);
    let mut out = Vec::with_capacity(shapes.len());
    for (c, some) in shapes.chunks(many).enumerate() {
        std::thread::scope(|scope| {
            let jobs: Vec<_> = some
                .iter()
                .enumerate()
                .map(|(k, s)| scope.spawn(move || s.settle(seed + (c * many + k) as u64)))
                .collect();
            out.extend(jobs.into_iter().map(|j| j.join().expect("a blade settles")));
        });
    }
    out
}

/// Puts a settled blade on a plant.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hung {
    pub at: Vec3,
    pub yaw: f32,
    pub scale: f32,
    /// Coarse levels widen what is left.
    pub wider: f32,
    /// Every how many threads across a strap, along it, and every how many straps.
    pub skip: [usize; 3],
}

impl Hung {
    pub(crate) fn turn(&self) -> Quat {
        Quat::from_rotation_y(self.yaw)
    }
}
