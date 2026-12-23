// SPDX-License-Identifier: MPL-2.0
//! Stained glass as the thirteenth century made it (`foreplay-polyamour::stained_glass`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A light is cut from hundreds of small pieces of coloured glass held by lead. Faces, folds and
//! leaves are painted on them with dark enamel, and the blue behind the figures is covered with a
//! fine web of lines. Those lines are the still lines of a standing wave: every medallion hides one
//! note, as sand on a singing plate would draw it. The scenes are put together from figures that
//! are drawn here from a few curves: robes, wings, hands, faces, trees, thrones and boats.

use crate::classical::v2;
use crate::gothic::Pointed;
use crate::handmade_kit::{Rng, noise2};
use bevy_math::DVec2;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Light that a glass lets through, linear.
pub type Hue = [f64; 3];

pub const BLUE: Hue = [0.006, 0.060, 0.50];
pub const SKY: Hue = [0.035, 0.22, 0.62];
pub const RUBY: Hue = [0.42, 0.006, 0.008];
pub const GREEN: Hue = [0.012, 0.150, 0.062];
pub const LEAF: Hue = [0.085, 0.24, 0.040];
pub const AMBER: Hue = [0.72, 0.33, 0.022];
pub const MURREY: Hue = [0.150, 0.042, 0.050];
pub const BROWN: Hue = [0.19, 0.075, 0.034];
pub const WHITE: Hue = [0.44, 0.45, 0.37];
pub const FLESH: Hue = [0.56, 0.35, 0.23];

/// Pattern painted on a piece.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Damask {
    Plain,
    /// Still lines of `folds` pairs of waves that cross at `c`; `k` waves per metre times two pi.
    Ripple {
        c: DVec2,
        k: f64,
        folds: u32,
    },
    /// Still lines of a square plate `side` wide round `c`.
    Plate {
        c: DVec2,
        side: f64,
        a: f64,
        b: f64,
    },
    /// Crossed lines `d` apart with a dot in each field.
    Diaper {
        d: f64,
    },
}

impl Damask {
    /// Distance to the nearest line in metres.
    fn line(&self, p: DVec2) -> f64 {
        match *self {
            Self::Plain => f64::INFINITY,
            Self::Ripple { c, k, folds } => {
                let q = p - c;
                let (mut f, mut g) = (0.0, DVec2::ZERO);
                for i in 0..folds {
                    let d = DVec2::from_angle(PI * f64::from(i) / f64::from(folds));
                    let t = k * q.dot(d);
                    f += t.cos();
                    g -= d * (k * t.sin());
                }
                f.abs() / g.length().max(k * 0.35)
            }
            Self::Plate { c, side, a, b } => {
                let q = (p - c) / side * PI;
                let f = (a * q.x).cos() * (b * q.y).cos() - (b * q.x).cos() * (a * q.y).cos();
                let gx =
                    -a * (a * q.x).sin() * (b * q.y).cos() + b * (b * q.x).sin() * (a * q.y).cos();
                let gy =
                    -b * (a * q.x).cos() * (b * q.y).sin() + a * (b * q.x).cos() * (a * q.y).sin();
                f.abs() / (v2(gx, gy).length().max(0.8) * PI / side)
            }
            Self::Diaper { d } => {
                let q = v2(p.x + p.y, p.x - p.y) / d;
                let r = q - q.round();
                let line = (0.5 - r.abs().max_element()) * d * 0.7;
                line.min((r.length() * d * 0.7 - d * 0.08).abs())
            }
        }
    }
}

/// A picture of leaded glass that repeats upwards.
#[derive(Clone, Debug)]
pub struct Glass {
    pub size: [usize; 2],
    /// Metres to a dot.
    pub step: f64,
    /// Light let through, and how much of it lead and enamel leave.
    dots: Vec<([f32; 3], f32)>,
    /// Half the width of the lead.
    pub lead: f64,
    pieces: u32,
    seed: u64,
}

fn segment(p: DVec2, a: DVec2, b: DVec2) -> f64 {
    let d = b - a;
    let t = ((p - a).dot(d) / d.length_squared().max(1e-18)).clamp(0.0, 1.0);
    p.distance(a + d * t)
}

fn soft(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smooth closed curve through the points.
pub fn blob(p: &[DVec2]) -> Vec<DVec2> {
    let n = p.len();
    (0..n)
        .flat_map(|i| {
            let q = [p[(i + n - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]];
            (0..5).map(move |k| spline(q, f64::from(k) / 5.0))
        })
        .collect()
}

/// Smooth open curve through the points.
pub fn stroke(p: &[DVec2]) -> Vec<DVec2> {
    let n = p.len();
    let mut o: Vec<DVec2> = (0..n.saturating_sub(1))
        .flat_map(|i| {
            let q = [
                p[i.saturating_sub(1)],
                p[i],
                p[i + 1],
                p[(i + 2).min(n - 1)],
            ];
            (0..6).map(move |k| spline(q, f64::from(k) / 6.0))
        })
        .collect();
    o.extend(p.last());
    o
}

fn spline(p: [DVec2; 4], t: f64) -> DVec2 {
    let (a, b, c) = (
        p[2] - p[0],
        p[0] * 2.0 - p[1] * 5.0 + p[2] * 4.0 - p[3],
        p[1] * 3.0 - p[0] - p[2] * 3.0 + p[3],
    );
    p[1] + (a * t + b * t * t + c * t * t * t) * 0.5
}

/// Round outline.
pub fn disc(c: DVec2, r: f64, n: u32) -> Vec<DVec2> {
    (0..n)
        .map(|i| c + DVec2::from_angle(TAU * f64::from(i) / f64::from(n)) * r)
        .collect()
}

impl Glass {
    /// Black picture `w` by `h` metres.
    pub fn new(w: f64, dots: usize, tall: usize, seed: u64) -> Self {
        Self {
            size: [dots, dots * tall],
            step: w / dots as f64,
            dots: vec![([0.0; 3], 0.0); dots * dots * tall],
            lead: 0.0030,
            pieces: 0,
            seed,
        }
    }

    pub fn width(&self) -> f64 {
        self.size[0] as f64 * self.step
    }

    pub fn height(&self) -> f64 {
        self.size[1] as f64 * self.step
    }

    /// Dots whose middles lie in the box, wrapped upwards: index and place. x counts from the
    /// middle of the picture.
    fn each(&mut self, lo: DVec2, hi: DVec2, mut f: impl FnMut(DVec2, &mut ([f32; 3], f32))) {
        let [w, h] = self.size;
        let half = self.width() * 0.5;
        let i0 = ((lo.x + half) / self.step).floor().max(0.0) as usize;
        let i1 = (((hi.x + half) / self.step).ceil().max(0.0) as usize).min(w);
        let (j0, j1) = (
            (lo.y / self.step).floor() as i64,
            (hi.y / self.step).ceil() as i64,
        );
        for j in j0..j1 {
            let row = j.rem_euclid(h as i64) as usize * w;
            for i in i0..i1 {
                let p = v2(
                    (i as f64 + 0.5) * self.step - half,
                    (j as f64 + 0.5) * self.step,
                );
                f(p, &mut self.dots[row + i]);
            }
        }
    }

    /// One piece of glass with lead round it. Pieces laid later lie over earlier ones.
    pub fn piece(&mut self, p: &[DVec2], hue: Hue, damask: Damask) {
        self.cut(p, hue, damask, 0.0);
    }

    /// Glass of one colour in the outline `p`; if `cell` is above 0 it is cut into pieces of about
    /// that width; below 0 it is a trellis of lozenges that wide.
    pub fn cut(&mut self, p: &[DVec2], hue: Hue, damask: Damask, cell: f64) {
        if p.len() < 3 {
            return;
        }
        self.pieces += 1;
        let (id, seed, lead, step) = (u64::from(self.pieces), self.seed, self.lead, self.step);
        let (lo, hi) = p
            .iter()
            .fold((DVec2::MAX, DVec2::MIN), |(a, b), q| (a.min(*q), b.max(*q)));
        self.each(lo - lead * 2.0, hi + lead * 2.0, |q, o| {
            let (mut d, mut odd) = (f64::INFINITY, false);
            for i in 0..p.len() {
                let (a, b) = (p[i], p[(i + 1) % p.len()]);
                d = d.min(segment(q, a, b));
                if (a.y > q.y) != (b.y > q.y) && q.x < a.x + (b.x - a.x) * (q.y - a.y) / (b.y - a.y)
                {
                    odd = !odd;
                }
            }
            let inside = if odd { d } else { -d };
            let cover = soft(-step * 0.5, step * 0.5, inside);
            if inside < -lead - step {
                return;
            }
            let (mut edge, mut own) = (d, id);
            if cell != 0.0 {
                let (gap, k) = if cell > 0.0 {
                    shard(q, cell, seed)
                } else {
                    lozenge(q, -cell)
                };
                edge = edge.min(gap);
                own ^= k;
            }
            let v = 0.72 + 0.56 * noise2(own as f64 * 7.31, 0.5, seed);
            // thick and thin, streaks of the blowing, dirt that gathers along the lead
            let hand = (0.78 + 0.44 * noise2(q.x * 34.0 + own as f64, q.y * 21.0, seed))
                * (0.90 + 0.20 * noise2(q.x * 190.0, q.y * 23.0 + own as f64, seed));
            let dirt = 0.42 + 0.58 * soft(lead * 0.8, lead + 0.011, edge);
            let line = damask.line(q);
            let paint = if line.is_finite() {
                0.62 + 0.95 * soft(0.0021 + step * 0.5, 0.0009, line)
            } else {
                1.0
            };
            let c = hue.map(|c| (c * v * hand * dirt * paint).min(1.0) as f32);
            if odd {
                *o = (
                    std::array::from_fn(|i| o.0[i] + (c[i] - o.0[i]) * cover as f32),
                    1.0,
                );
            }
            o.1 =
                o.1.min(soft(lead - step * 0.6, lead + step * 0.6, edge) as f32);
        });
    }

    /// Enamel line, `w` wide; `k` is how dark it is.
    pub fn line(&mut self, p: &[DVec2], w: f64, k: f64) {
        let (lo, hi) = p
            .iter()
            .fold((DVec2::MAX, DVec2::MIN), |(a, b), q| (a.min(*q), b.max(*q)));
        let step = self.step;
        // thinner than a dot: paler instead
        let (half, k) = ((w * 0.5).max(step * 0.5), k * (w / step).min(1.0));
        self.each(lo - w - step, hi + w + step, |q, o| {
            let d = p
                .windows(2)
                .map(|s| segment(q, s[0], s[1]))
                .fold(f64::INFINITY, f64::min);
            let on = soft(half + step * 0.5, half - step * 0.5, d) * k;
            for c in &mut o.0 {
                *c *= (1.0 - on) as f32;
            }
        });
    }

    /// Iron bar or thick lead.
    pub fn bar(&mut self, p: &[DVec2], w: f64) {
        let (lo, hi) = p
            .iter()
            .fold((DVec2::MAX, DVec2::MIN), |(a, b), q| (a.min(*q), b.max(*q)));
        let step = self.step;
        self.each(lo - w - step, hi + w + step, |q, o| {
            let d = p
                .windows(2)
                .map(|s| segment(q, s[0], s[1]))
                .fold(f64::INFINITY, f64::min);
            o.1 =
                o.1.min(soft(w * 0.5 - step * 0.5, w * 0.5 + step * 0.5, d) as f32);
        });
    }

    /// Strip along a line cut into pieces about `len` long; `pearls` paints a row of beads on it.
    pub fn strip(&mut self, p: &[DVec2], w: f64, len: f64, hues: &[Hue], pearls: bool) {
        let mut run = vec![0.0];
        for s in p.windows(2) {
            run.push(run[run.len() - 1] + s[0].distance(s[1]));
        }
        let all = run[run.len() - 1];
        let n = (all / len).round().max(1.0);
        let at = |t: f64| {
            let i = run.partition_point(|r| *r < t).clamp(1, p.len() - 1);
            let d = (p[i] - p[i - 1]).normalize_or(DVec2::X);
            (p[i - 1] + d * (t - run[i - 1]), d.perp())
        };
        for i in 0..n as usize {
            let (a, b) = (all * i as f64 / n, all * (i as f64 + 1.0) / n);
            let k = ((b - a) / 0.02).ceil().clamp(1.0, 8.0) as usize;
            let side = |e: f64| (0..=k).map(move |j| (a + (b - a) * j as f64 / k as f64, e));
            let q: Vec<DVec2> = side(-0.5)
                .chain(side(0.5).collect::<Vec<_>>().into_iter().rev())
                .map(|(t, e)| {
                    let (c, o) = at(t);
                    c + o * (e * w)
                })
                .collect();
            self.piece(&q, hues[i % hues.len()], Damask::Plain);
        }
        if pearls {
            let m = (all / (w * 1.15)).round().max(1.0);
            for i in 0..m as usize {
                let (c, o) = at(all * i as f64 / m);
                self.line(&[c - o * w * 0.5, c + o * w * 0.5], w * 0.28, 0.93);
            }
        }
    }

    /// Bytes for an sRGB texture: the light that comes through, black where lead lies, and in alpha
    /// 255 where there is glass. The first row is the foot of the picture.
    pub fn rgba(&self) -> Vec<u8> {
        let srgb = |x: f32| {
            if x <= 0.003_130_8 {
                x * 12.92
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            }
        };
        self.dots
            .iter()
            .flat_map(|(c, a)| {
                [srgb(c[0] * a), srgb(c[1] * a), srgb(c[2] * a), *a]
                    .map(|x| (x * 255.0 + 0.5) as u8)
            })
            .collect()
    }

    pub fn pieces(&self) -> u32 {
        self.pieces
    }
}

/// The same for a trellis: lozenges `s` wide and a little taller.
fn lozenge(p: DVec2, s: f64) -> (f64, u64) {
    let q = v2(p.x / s, p.y / (s * TRELLIS));
    let t = v2(q.x + q.y, q.x - q.y);
    let k = t.floor();
    let e = (0.5 - (t - k - 0.5).abs()).min_element();
    (
        e * s * 0.76,
        ((k.x as i64 as u64).wrapping_mul(31) ^ (k.y as i64 as u64).wrapping_mul(1009)) & 0xffff,
    )
}

/// Height of a lozenge of a trellis for a width of 1.
const TRELLIS: f64 = 1.18;

/// Trellis with a bead on every crossing and a small painted flower in every field.
fn trellis(g: &mut Glass, lo: DVec2, hi: DVec2, s: f64, ground: Hue, beads: [Hue; 2]) {
    g.cut(
        &[lo, v2(hi.x, lo.y), hi, v2(lo.x, hi.y)],
        ground,
        Damask::Plain,
        -s,
    );
    let (nx, y0, y1) = (
        (hi.x.max(-lo.x) / s * 2.0).ceil() as i32,
        (lo.y / s / TRELLIS * 2.0).floor() as i32,
        (hi.y / s / TRELLIS * 2.0).ceil() as i32,
    );
    for j in y0..=y1 {
        for i in -nx..=nx {
            let c = v2(f64::from(i) * 0.5 * s, f64::from(j) * 0.5 * s * TRELLIS);
            if c.x < lo.x || c.x > hi.x || c.y < lo.y - 1e-9 || c.y > hi.y + 1e-9 {
                continue;
            }
            if (i + j) % 2 == 0 {
                g.piece(
                    &disc(c, s * 0.13, 12),
                    beads[(j.rem_euclid(2)) as usize],
                    Damask::Plain,
                );
            } else {
                for a in 0..4 {
                    let d = DVec2::from_angle(FRAC_PI_2 * f64::from(a)) * s * 0.21;
                    let n = d.perp() * 0.42;
                    g.line(
                        &stroke(&[c, c + d * 0.5 + n, c + d, c + d * 0.5 - n, c]),
                        s * 0.022,
                        0.85,
                    );
                }
            }
        }
    }
}

/// Distance to the lead between irregular pieces about `s` wide, and the number of the piece.
fn shard(p: DVec2, s: f64, seed: u64) -> (f64, u64) {
    let q = p / s;
    let base = q.floor();
    let mut near: [(f64, DVec2, u64); 2] = [(f64::INFINITY, DVec2::ZERO, 0); 2];
    for j in -1..=1 {
        for i in -1..=1 {
            let c = base + v2(f64::from(i), f64::from(j));
            let k = ((c.x as i64 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (c.y as i64 as u64).wrapping_mul(0xd6e8_feb8_6659_fd93))
            .wrapping_add(seed);
            let mut r = Rng::new(k);
            let m = c + 0.5 + v2(r.pm(0.36), r.pm(0.36));
            let d = m.distance(q);
            if d < near[0].0 {
                near = [(d, m, k), near[0]];
            } else if d < near[1].0 {
                near[1] = (d, m, k);
            }
        }
    }
    let (a, b) = (near[0].1, near[1].1);
    (
        ((a + b) * 0.5 - q)
            .dot((b - a).normalize_or(DVec2::X))
            .abs()
            * s,
        near[0].2 >> 40,
    )
}

// ---------------------------------------------------------------------------------------------
// Figures

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pose {
    Stand,
    Sit,
    Kneel,
}

/// What the hands do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hands {
    Bless,
    Pray,
    Point,
    Staff,
    Book,
    Scroll,
    Cup,
    Open,
    Horn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    Young,
    Bearded,
    Old,
    Veil,
}

/// A clothed figure in the manner of the glass painters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Figure {
    /// Middle of the feet, height when standing.
    pub at: DVec2,
    pub tall: f64,
    /// Looks to the right at 1, to the left at -1.
    pub way: f64,
    pub pose: Pose,
    pub hands: Hands,
    pub head: Head,
    pub robe: Hue,
    pub mantle: Hue,
    pub halo: Option<Hue>,
    pub crown: bool,
    /// Patterns woven into the clothes, for large figures.
    pub woven: bool,
    pub wings: bool,
}

impl Figure {
    pub fn new(x: f64, y: f64, tall: f64, way: f64, robe: Hue, mantle: Hue) -> Self {
        Self {
            at: v2(x, y),
            tall,
            way,
            pose: Pose::Stand,
            hands: Hands::Open,
            head: Head::Young,
            robe,
            mantle,
            halo: None,
            crown: false,
            woven: false,
            wings: false,
        }
    }
    pub fn pose(mut self, p: Pose) -> Self {
        self.pose = p;
        self
    }
    pub fn hands(mut self, h: Hands) -> Self {
        self.hands = h;
        self
    }
    pub fn head(mut self, h: Head) -> Self {
        self.head = h;
        self
    }
    pub fn halo(mut self, h: Hue) -> Self {
        self.halo = Some(h);
        self
    }
    pub fn crown(mut self) -> Self {
        self.crown = true;
        self
    }
    pub fn wings(mut self) -> Self {
        self.wings = true;
        self
    }

    pub fn draw(&self, g: &mut Glass) {
        let s = self.tall;
        let drop = match self.pose {
            Pose::Stand => 0.0,
            Pose::Sit => -0.23,
            Pose::Kneel => -0.31,
        };
        let low = |x: f64, y: f64| self.at + v2(x * self.way, y) * s;
        let up = |x: f64, y: f64| low(x, y + drop);
        let pts = |f: &dyn Fn(f64, f64) -> DVec2, p: &[[f64; 2]]| {
            p.iter().map(|q| f(q[0], q[1])).collect::<Vec<_>>()
        };
        let was = std::mem::replace(&mut g.lead, (0.0068 * s).clamp(0.0021, 0.0075));
        let ink = (0.0062 * s).clamp(0.0012, 0.012);
        let fold = |g: &mut Glass, p: Vec<DVec2>, k: f64| g.line(&stroke(&p), ink * k, 0.88);

        if self.wings {
            for (hue, dx, k) in [(LEAF, -0.03, 1.0), (RUBY, 0.02, 0.80)] {
                let w = |x: f64, y: f64| up(-0.04 + dx + x * k, 0.74 + y * k);
                g.piece(
                    &blob(&pts(
                        &w,
                        &[
                            [0.0, 0.02],
                            [-0.10, 0.20],
                            [-0.17, 0.27],
                            [-0.23, 0.20],
                            [-0.27, -0.02],
                            [-0.30, -0.36],
                            [-0.22, -0.20],
                            [-0.12, -0.06],
                        ],
                    )),
                    hue,
                    Damask::Plain,
                );
                g.piece(
                    &blob(&pts(
                        &w,
                        &[
                            [-0.03, 0.05],
                            [-0.11, 0.18],
                            [-0.16, 0.22],
                            [-0.19, 0.15],
                            [-0.17, 0.05],
                            [-0.10, 0.0],
                        ],
                    )),
                    if k > 0.9 { AMBER } else { WHITE },
                    Damask::Plain,
                );
                for i in 0..7 {
                    let t = f64::from(i) / 6.0;
                    fold(
                        g,
                        pts(
                            &w,
                            &[
                                [-0.10 - 0.10 * t, -0.01 + 0.08 * t],
                                [-0.14 - 0.11 * t, -0.10 + 0.05 * t],
                                [-0.20 - 0.09 * t, -0.24 + 0.05 * t],
                            ],
                        ),
                        0.8,
                    );
                }
                for i in 0..4 {
                    let t = f64::from(i) / 3.0;
                    fold(
                        g,
                        pts(
                            &w,
                            &[
                                [-0.07 - 0.07 * t, 0.10 + 0.08 * t],
                                [-0.10 - 0.07 * t, 0.07 + 0.06 * t],
                                [-0.13 - 0.05 * t, 0.09 + 0.04 * t],
                            ],
                        ),
                        0.7,
                    );
                }
            }
        }
        let skull = up(0.010, 0.915);
        if let Some(h) = self.halo {
            g.piece(&disc(skull, 0.098 * s, 28), h, Damask::Plain);
            for r in [0.090, 0.078] {
                let mut c = disc(skull, r * s, 28);
                c.push(c[0]);
                g.line(&c, ink * 0.8, 0.85);
            }
        }
        // robe and feet
        for x in [-0.055, 0.055] {
            let x = x + if self.pose == Pose::Sit { 0.13 } else { 0.0 };
            if self.pose != Pose::Kneel {
                g.piece(
                    &blob(&pts(
                        &low,
                        &[
                            [x - 0.03, 0.035],
                            [x + 0.01, 0.045],
                            [x + 0.075, 0.016],
                            [x + 0.07, 0.0],
                            [x - 0.03, 0.002],
                        ],
                    )),
                    if self.crown { RUBY } else { FLESH },
                    Damask::Plain,
                );
            }
        }
        match self.pose {
            Pose::Stand => {
                g.piece(
                    &blob(&pts(
                        &low,
                        &[
                            [-0.080, 0.80],
                            [-0.108, 0.64],
                            [-0.095, 0.47],
                            [-0.125, 0.22],
                            [-0.150, 0.045],
                            [-0.075, 0.030],
                            [0.0, 0.045],
                            [0.070, 0.028],
                            [0.135, 0.045],
                            [0.115, 0.22],
                            [0.088, 0.47],
                            [0.098, 0.64],
                            [0.070, 0.80],
                            [0.0, 0.83],
                        ],
                    )),
                    self.robe,
                    if self.woven {
                        Damask::Ripple {
                            c: up(0.0, 0.3),
                            k: 130.0 / s,
                            folds: 6,
                        }
                    } else {
                        Damask::Plain
                    },
                );
                for (i, x) in [-0.085, -0.045, -0.005, 0.030, 0.070]
                    .into_iter()
                    .enumerate()
                {
                    let e = if i % 2 == 0 { 0.012 } else { -0.010 };
                    fold(
                        g,
                        pts(
                            &low,
                            &[
                                [x * 0.7, 0.47],
                                [x * 1.05 + e, 0.30],
                                [x * 1.25, 0.16],
                                [x * 1.45 - e, 0.055],
                            ],
                        ),
                        1.0,
                    );
                }
                g.strip(
                    &stroke(&pts(
                        &low,
                        &[
                            [-0.148, 0.068],
                            [-0.075, 0.052],
                            [0.0, 0.067],
                            [0.07, 0.050],
                            [0.135, 0.068],
                        ],
                    )),
                    0.026 * s,
                    0.075 * s,
                    &[AMBER, if self.robe == WHITE { RUBY } else { WHITE }],
                    false,
                );
            }
            Pose::Sit => {
                g.piece(
                    &blob(&pts(
                        &low,
                        &[
                            [-0.085, 0.58],
                            [-0.115, 0.42],
                            [-0.120, 0.24],
                            [-0.06, 0.20],
                            [0.06, 0.23],
                            [0.085, 0.12],
                            [0.060, 0.035],
                            [0.13, 0.030],
                            [0.215, 0.045],
                            [0.205, 0.20],
                            [0.190, 0.315],
                            [0.10, 0.345],
                            [0.095, 0.45],
                            [0.070, 0.58],
                        ],
                    )),
                    self.robe,
                    Damask::Plain,
                );
                for (a, b) in [(0.09, 0.085), (0.12, 0.12), (0.15, 0.155), (0.18, 0.190)] {
                    fold(
                        g,
                        pts(
                            &low,
                            &[[a - 0.01, 0.31], [b + 0.008, 0.20], [b - 0.004, 0.055]],
                        ),
                        1.0,
                    );
                }
                for y in [0.40, 0.35, 0.30] {
                    fold(
                        g,
                        pts(
                            &low,
                            &[[-0.10, y - 0.02], [-0.02, y - 0.055], [0.07, y - 0.02]],
                        ),
                        1.0,
                    );
                }
            }
            Pose::Kneel => {
                g.piece(
                    &blob(&pts(
                        &low,
                        &[
                            [-0.085, 0.50],
                            [-0.115, 0.34],
                            [-0.17, 0.20],
                            [-0.31, 0.055],
                            [-0.30, 0.012],
                            [-0.08, 0.008],
                            [0.115, 0.012],
                            [0.135, 0.090],
                            [0.095, 0.24],
                            [0.092, 0.36],
                            [0.070, 0.50],
                        ],
                    )),
                    self.robe,
                    Damask::Plain,
                );
                for (x, y) in [
                    (-0.24, 0.045),
                    (-0.15, 0.030),
                    (-0.06, 0.028),
                    (0.03, 0.030),
                    (0.095, 0.040),
                ] {
                    fold(
                        g,
                        pts(&low, &[[-0.02 + x * 0.20, 0.34], [x * 0.55, 0.19], [x, y]]),
                        1.0,
                    );
                }
            }
        }
        // mantle over the far shoulder and across the body
        let hem = if self.pose == Pose::Stand { 0.0 } else { 0.24 };
        g.piece(
            &blob(&pts(
                &up,
                &[
                    [-0.078, 0.812],
                    [-0.135, 0.70],
                    [-0.158, 0.52],
                    [-0.165, 0.34 + hem * 0.3],
                    [-0.185, 0.13 + hem],
                    [-0.120, 0.11 + hem],
                    [-0.085, 0.28 + hem * 0.4],
                    [0.010, 0.385],
                    [0.105, 0.33],
                    [0.118, 0.44],
                    [0.052, 0.535],
                    [-0.030, 0.62],
                    [0.018, 0.80],
                    [-0.02, 0.835],
                ],
            )),
            self.mantle,
            if self.woven {
                Damask::Diaper { d: 0.052 * s }
            } else {
                Damask::Plain
            },
        );
        for t in [0.0, 0.22, 0.45, 0.68, 0.9] {
            fold(
                g,
                pts(
                    &up,
                    &[
                        [-0.125 + 0.075 * t, 0.70 - 0.02 * t],
                        [-0.125 + 0.085 * t, 0.53 - 0.03 * t],
                        [-0.03 + 0.02 * t, 0.43 + 0.06 * t],
                        [0.095, 0.355 + 0.075 * t],
                    ],
                ),
                1.0,
            );
        }
        for t in [0.2, 0.6] {
            fold(
                g,
                pts(
                    &up,
                    &[
                        [-0.145 + 0.03 * t, 0.45],
                        [-0.150 + 0.03 * t, 0.30 + hem * 0.4],
                        [-0.165 + 0.05 * t, 0.14 + hem],
                    ],
                ),
                1.0,
            );
        }
        // neck and collar
        g.piece(
            &pts(
                &up,
                &[
                    [-0.026, 0.80],
                    [0.034, 0.80],
                    [0.030, 0.872],
                    [-0.022, 0.872],
                ],
            ),
            FLESH,
            Damask::Plain,
        );
        g.piece(
            &blob(&pts(
                &up,
                &[
                    [-0.050, 0.822],
                    [0.0, 0.800],
                    [0.052, 0.820],
                    [0.046, 0.842],
                    [0.0, 0.822],
                    [-0.042, 0.845],
                ],
            )),
            AMBER,
            Damask::Plain,
        );
        self.face(g, &up, ink);
        self.arms(g, &up, ink);
        g.lead = was;
    }

    fn face(&self, g: &mut Glass, up: &dyn Fn(f64, f64) -> DVec2, ink: f64) {
        let s = self.tall;
        let pts = |p: &[[f64; 2]]| p.iter().map(|q| up(q[0], q[1])).collect::<Vec<_>>();
        let hair = match self.head {
            Head::Young => AMBER,
            Head::Bearded => BROWN,
            Head::Old | Head::Veil => WHITE,
        };
        if self.head == Head::Veil {
            g.piece(
                &blob(&pts(&[
                    [-0.070, 0.80],
                    [-0.078, 0.90],
                    [-0.060, 0.975],
                    [-0.008, 1.010],
                    [0.042, 0.992],
                    [0.064, 0.94],
                    [0.062, 0.86],
                    [0.050, 0.81],
                    [0.0, 0.79],
                ])),
                hair,
                Damask::Plain,
            );
        } else {
            g.piece(
                &blob(&pts(&[
                    [-0.058, 0.845],
                    [-0.070, 0.905],
                    [-0.060, 0.968],
                    [-0.015, 1.004],
                    [0.032, 0.998],
                    [0.060, 0.962],
                    [0.056, 0.925],
                    [0.0, 0.905],
                    [-0.024, 0.862],
                    [-0.040, 0.835],
                ])),
                hair,
                Damask::Plain,
            );
        }
        g.piece(
            &blob(&pts(&[
                [-0.036, 0.925],
                [-0.026, 0.958],
                [0.004, 0.972],
                [0.036, 0.962],
                [0.052, 0.930],
                [0.053, 0.895],
                [0.044, 0.864],
                [0.018, 0.842],
                [-0.010, 0.850],
                [-0.032, 0.884],
            ])),
            FLESH,
            Damask::Plain,
        );
        if matches!(self.head, Head::Bearded | Head::Old) {
            g.piece(
                &blob(&pts(&[
                    [-0.034, 0.890],
                    [-0.018, 0.872],
                    [0.012, 0.876],
                    [0.034, 0.879],
                    [0.053, 0.880],
                    [0.050, 0.838],
                    [0.026, 0.792],
                    [0.002, 0.806],
                    [-0.024, 0.846],
                ])),
                hair,
                Damask::Plain,
            );
            for x in [-0.012, 0.006, 0.022, 0.036] {
                g.line(
                    &stroke(&pts(&[
                        [x, 0.864],
                        [x * 0.9 + 0.004, 0.838],
                        [x * 0.6 + 0.012, 0.812],
                    ])),
                    ink * 0.6,
                    0.85,
                );
            }
        }
        // large almond eyes under one arched brow each, long nose, small mouth
        for (x, w) in [(0.004, 0.0125), (0.036, 0.0105)] {
            let y = 0.918;
            g.line(
                &stroke(&pts(&[
                    [x - w * 1.25, y + 0.010],
                    [x, y + 0.018],
                    [x + w * 1.25, y + 0.011],
                ])),
                ink * 0.85,
                0.95,
            );
            g.line(
                &stroke(&pts(&[[x - w, y], [x, y + 0.0070], [x + w, y]])),
                ink * 0.75,
                0.97,
            );
            g.line(
                &stroke(&pts(&[[x - w, y], [x, y - 0.0055], [x + w, y]])),
                ink * 0.5,
                0.85,
            );
            let p = up(x + 0.003, y + 0.0008);
            g.line(&[p, p + v2(1e-4 * s, 0.0)], 0.0088 * s, 0.97);
        }
        g.line(
            &stroke(&pts(&[
                [0.0235, 0.926],
                [0.0300, 0.902],
                [0.0345, 0.893],
                [0.0265, 0.888],
                [0.0185, 0.891],
            ])),
            ink * 0.65,
            0.92,
        );
        g.line(
            &stroke(&pts(&[
                [0.0105, 0.873],
                [0.0190, 0.8745],
                [0.0250, 0.8725],
                [0.0310, 0.8745],
                [0.0380, 0.873],
            ])),
            ink * 0.75,
            0.94,
        );
        g.line(
            &stroke(&pts(&[[0.0190, 0.866], [0.0255, 0.8645], [0.0315, 0.8665]])),
            ink * 0.5,
            0.8,
        );
        if !matches!(self.head, Head::Bearded | Head::Old) {
            g.line(
                &stroke(&pts(&[[0.014, 0.853], [0.024, 0.850], [0.034, 0.855]])),
                ink * 0.4,
                0.6,
            );
        }
        if self.head == Head::Veil {
            for t in [0.0, 1.0] {
                g.line(
                    &stroke(&pts(&[
                        [-0.012, 0.992 - 0.008 * t],
                        [-0.050 + 0.008 * t, 0.945],
                        [-0.052 + 0.010 * t, 0.87],
                        [-0.040 + 0.012 * t, 0.815],
                    ])),
                    ink * 0.7,
                    0.8,
                );
            }
        } else {
            for t in [0.0, 0.5, 1.0] {
                g.line(
                    &stroke(&pts(&[
                        [0.045 - 0.030 * t, 0.978 + 0.006 * t],
                        [-0.002 - 0.018 * t, 0.978],
                        [-0.036 - 0.014 * t, 0.935],
                        [-0.034 - 0.018 * t, 0.862],
                    ])),
                    ink * 0.65,
                    0.85,
                );
            }
        }
        if self.crown {
            g.piece(
                &pts(&[
                    [-0.056, 0.968],
                    [0.056, 0.968],
                    [0.068, 1.040],
                    [0.036, 1.006],
                    [0.020, 1.052],
                    [-0.002, 1.008],
                    [-0.022, 1.052],
                    [-0.038, 1.006],
                    [-0.068, 1.038],
                ]),
                AMBER,
                Damask::Plain,
            );
            g.line(&pts(&[[-0.056, 0.982], [0.056, 0.982]]), ink * 0.7, 0.85);
        }
    }

    fn arms(&self, g: &mut Glass, up: &dyn Fn(f64, f64) -> DVec2, ink: f64) {
        use Hands::{Bless, Book, Cup, Horn, Open, Point, Pray, Scroll, Staff};
        let s = self.tall;
        // elbow, wrist and way of the fingers for the far and the near arm
        let (far, near) = match self.hands {
            Bless => (
                [[0.09, 0.66], [0.13, 0.60], [0.3, 0.9]],
                [[0.105, 0.635], [0.150, 0.765], [0.1, 1.0]],
            ),
            Pray => (
                [[0.09, 0.64], [0.150, 0.735], [0.35, 1.0]],
                [[0.075, 0.610], [0.140, 0.715], [0.35, 1.0]],
            ),
            Point => (
                [[0.08, 0.64], [0.13, 0.66], [1.0, 0.2]],
                [[0.100, 0.650], [0.200, 0.715], [1.0, 0.35]],
            ),
            Staff => (
                [[0.07, 0.63], [0.10, 0.57], [1.0, 0.1]],
                [[0.105, 0.625], [0.165, 0.680], [0.5, 0.8]],
            ),
            Book => (
                [[0.08, 0.62], [0.13, 0.59], [0.9, 0.3]],
                [[0.060, 0.595], [0.115, 0.560], [1.0, 0.25]],
            ),
            Scroll => (
                [[0.09, 0.67], [0.155, 0.76], [0.4, 0.9]],
                [[0.085, 0.600], [0.150, 0.540], [0.8, -0.2]],
            ),
            Cup => (
                [[0.08, 0.63], [0.150, 0.650], [0.9, 0.4]],
                [[0.085, 0.600], [0.165, 0.635], [0.9, 0.5]],
            ),
            Open => (
                [[0.10, 0.67], [0.170, 0.750], [0.5, 0.9]],
                [[0.095, 0.610], [0.175, 0.640], [0.9, 0.5]],
            ),
            Horn => (
                [[0.11, 0.75], [0.150, 0.835], [0.6, 0.6]],
                [[0.105, 0.665], [0.170, 0.770], [0.7, 0.6]],
            ),
        };
        let quad = |g: &mut Glass, p: &[[f64; 2]], hue: Hue| {
            let q: Vec<DVec2> = p.iter().map(|q| up(q[0], q[1])).collect();
            g.piece(&q, hue, Damask::Plain);
        };
        if self.hands == Staff {
            quad(
                g,
                &[[0.170, 0.02], [0.184, 0.02], [0.196, 1.05], [0.182, 1.05]],
                AMBER,
            );
            quad(
                g,
                &[
                    [0.150, 0.975],
                    [0.228, 0.975],
                    [0.228, 0.992],
                    [0.150, 0.992],
                ],
                AMBER,
            );
        }
        for (i, arm) in [far, near].into_iter().enumerate() {
            let [e, w, f] = arm.map(|p| v2(p[0], p[1]));
            let sh = if i == 0 {
                v2(0.045, 0.785)
            } else {
                v2(-0.030, 0.775)
            };
            // props lie under the near hand
            if i == 1 {
                match self.hands {
                    Book => {
                        quad(
                            g,
                            &[
                                [0.075, 0.555],
                                [0.165, 0.590],
                                [0.150, 0.690],
                                [0.060, 0.655],
                            ],
                            RUBY,
                        );
                        quad(
                            g,
                            &[
                                [0.086, 0.572],
                                [0.152, 0.598],
                                [0.142, 0.675],
                                [0.075, 0.648],
                            ],
                            AMBER,
                        );
                    }
                    Scroll => {
                        let q: Vec<DVec2> = [
                            [0.140, 0.800],
                            [0.185, 0.790],
                            [0.205, 0.66],
                            [0.180, 0.53],
                            [0.205, 0.44],
                            [0.160, 0.43],
                            [0.135, 0.53],
                            [0.160, 0.66],
                        ]
                        .iter()
                        .map(|q| up(q[0], q[1]))
                        .collect();
                        g.piece(&blob(&q), WHITE, Damask::Plain);
                        for k in 0..9 {
                            let y = 0.76 - 0.036 * f64::from(k);
                            let x = 0.168 + 0.016 * ((0.66 - y) * 12.0).cos() - 0.010;
                            g.line(
                                &[up(x - 0.013, y), up(x + 0.013, y + 0.003)],
                                ink * 0.7,
                                0.85,
                            );
                        }
                    }
                    Cup => {
                        quad(
                            g,
                            &[
                                [0.165, 0.655],
                                [0.215, 0.655],
                                [0.200, 0.690],
                                [0.222, 0.735],
                                [0.158, 0.735],
                                [0.180, 0.690],
                            ],
                            AMBER,
                        );
                    }
                    Horn => {
                        quad(
                            g,
                            &[
                                [0.055, 0.868],
                                [0.065, 0.856],
                                [0.32, 0.930],
                                [0.36, 0.920],
                                [0.33, 0.985],
                                [0.31, 0.955],
                            ],
                            WHITE,
                        );
                    }
                    _ => {}
                }
            }
            let limb = |a: DVec2, b: DVec2, ra: f64, rb: f64| {
                let n = (b - a).normalize_or(DVec2::X).perp();
                [a + n * ra, a - n * ra, b - n * rb, b + n * rb]
            };
            let [a0, a1, _, _] = limb(sh, e, 0.040, 0.040);
            let [_, _, b1, b0] = limb(e, w, 0.036, 0.024);
            let bend = (e - (sh + w) * 0.5).normalize_or(-DVec2::Y) * 0.038;
            let hue = if i == 0 { self.robe } else { self.mantle };
            let (first, second) = if bend.dot(a1 - a0) > 0.0 {
                (a1, a0)
            } else {
                (a0, a1)
            };
            let (b1, b0) = if bend.dot(b1 - b0) > 0.0 {
                (b1, b0)
            } else {
                (b0, b1)
            };
            let sleeve: Vec<DVec2> = [second, first, e + bend, b1, b0, e - bend * 0.75]
                .iter()
                .map(|q| up(q.x, q.y))
                .collect();
            g.piece(&blob(&sleeve), hue, Damask::Plain);
            for t in [0.30, 0.60] {
                let q = [sh.lerp(e, t) - bend * 0.5, e.lerp(w, t * 0.5) + bend * 0.7];
                g.line(
                    &stroke(&[
                        up(q[0].x, q[0].y),
                        up((q[0].x + q[1].x) * 0.5, (q[0].y + q[1].y) * 0.5 - 0.004),
                        up(q[1].x, q[1].y),
                    ]),
                    ink * 0.8,
                    0.85,
                );
            }
            // cuff
            let c = limb(
                w - (w - e).normalize_or(DVec2::X) * 0.012,
                w + (w - e).normalize_or(DVec2::X) * 0.004,
                0.026,
                0.025,
            );
            g.piece(&c.map(|q| up(q.x, q.y)), AMBER, Damask::Plain);
            // long hand: palm, fingers together, thumb apart
            let f = f.normalize_or(DVec2::X);
            let n = f.perp();
            let h = |x: f64, y: f64| {
                let q = w + f * x * 0.070 + n * y * 0.030;
                up(q.x, q.y)
            };
            g.piece(
                &blob(&[
                    h(0.0, -0.55),
                    h(0.45, -0.75),
                    h(1.0, -0.42),
                    h(1.12, 0.05),
                    h(0.95, 0.40),
                    h(0.62, 0.50),
                    h(0.72, 0.95),
                    h(0.52, 1.0),
                    h(0.25, 0.62),
                    h(0.0, 0.52),
                ]),
                FLESH,
                Damask::Plain,
            );
            for y in [-0.28, 0.02] {
                g.line(&[h(0.55, y), h(1.04, y * 0.8)], ink * 0.5, 0.85);
            }
        }
        let _ = s;
    }
}

// ---------------------------------------------------------------------------------------------
// Things

fn tree(g: &mut Glass, at: DVec2, h: f64, hues: [Hue; 2], seed: u64) {
    let mut r = Rng::new(seed);
    let bend = r.pm(0.10) * h;
    let mid = at + v2(bend, h * 0.45);
    let top = at + v2(bend * 0.3, h * 0.80);
    g.piece(
        &blob(&[
            at + v2(-0.05 * h, 0.0),
            at + v2(0.05 * h, 0.0),
            mid + v2(0.026 * h, 0.0),
            top + v2(0.018 * h, 0.0),
            top - v2(0.018 * h, 0.0),
            mid - v2(0.026 * h, 0.0),
        ]),
        AMBER,
        Damask::Plain,
    );
    for (i, (dx, dy, k)) in [(-0.20, 0.62, 0.15), (0.21, 0.66, 0.15), (0.0, 0.88, 0.17)]
        .into_iter()
        .enumerate()
    {
        let c = at + v2(bend * 0.5 + dx * h, dy * h);
        let root = at + v2(bend * 0.8, h * 0.45);
        g.piece(
            &[
                root + v2(-0.012 * h, 0.0),
                root + v2(0.012 * h, 0.0),
                c + v2(0.012 * h, 0.0),
                c - v2(0.012 * h, 0.0),
            ],
            AMBER,
            Damask::Plain,
        );
        // a leaf like a fan with lobes
        let l: Vec<DVec2> = (0..40)
            .map(|j| {
                let a = TAU * f64::from(j) / 40.0;
                c + DVec2::from_angle(a) * (k * h * (0.88 + 0.14 * (a * 3.5).cos().abs()))
            })
            .collect();
        g.piece(&l, hues[i % 2], Damask::Plain);
        for j in 0..5 {
            let a = FRAC_PI_2 + (f64::from(j) - 2.0) * 0.52;
            g.line(
                &stroke(&[
                    c - v2(0.0, k * h * 0.75),
                    c + DVec2::from_angle(a) * k * h * 0.2,
                    c + DVec2::from_angle(a) * k * h * 0.72,
                ]),
                0.008 * h,
                0.85,
            );
        }
    }
}

fn hill(g: &mut Glass, c: DVec2, r: f64, y: f64, hues: &[Hue], seed: u64) {
    let mut rng = Rng::new(seed);
    let half = (r * r - (y - c.y).powi(2)).max(0.0).sqrt();
    let n = 5;
    for i in 0..n {
        let (a, b) = (
            -half + 2.0 * half * f64::from(i) / f64::from(n),
            -half + 2.0 * half * f64::from(i + 1) / f64::from(n),
        );
        let low = |x: f64| c.y - (r * r - x * x).max(0.0).sqrt();
        let p = [
            v2(c.x + a, low(a)),
            v2(c.x + (a + b) * 0.5, low((a + b) * 0.5)),
            v2(c.x + b, low(b)),
            v2(c.x + b, y + rng.pm(0.006)),
            v2(c.x + (a + b) * 0.5, y + 0.03 * r + rng.pm(0.02) * r),
            v2(c.x + a, y),
        ];
        g.piece(&p, hues[i as usize % hues.len()], Damask::Plain);
        for k in 1..3 {
            let t = f64::from(k) * 0.03 * r;
            g.line(
                &stroke(&[
                    v2(c.x + a + 0.01, y - t),
                    v2(c.x + (a + b) * 0.5, y + 0.02 * r - t),
                    v2(c.x + b - 0.01, y - t),
                ]),
                0.0022,
                0.75,
            );
        }
    }
}

fn waves(g: &mut Glass, c: DVec2, r: f64, y: f64) {
    for (i, hue) in [SKY, WHITE, GREEN, SKY].into_iter().enumerate().rev() {
        let top = y - 0.085 * r * i as f64;
        let half = (r * r - (top - c.y).powi(2)).max(0.0).sqrt();
        let n = 26;
        let mut p: Vec<DVec2> = (0..=n)
            .map(|j| {
                let x = -half + 2.0 * half * f64::from(j) / f64::from(n);
                v2(
                    c.x + x,
                    top + 0.022 * r * (x / r * 17.0 + i as f64 * 1.6).sin(),
                )
            })
            .collect();
        let line = p.clone();
        p.extend((0..=12).map(|j| {
            let a =
                -(FRAC_PI_2 - ((c.y - top) / r).clamp(-1.0, 1.0).acos()) - 0.0 + f64::from(j) * 0.0;
            let x = half - 2.0 * half * f64::from(j) / 12.0;
            let _ = a;
            v2(c.x + x, c.y - (r * r - x * x).max(0.0).sqrt())
        }));
        // the lowest waves fill the foot of the medallion
        g.piece(&p, hue, Damask::Plain);
        g.line(
            &line
                .iter()
                .map(|q| *q - v2(0.0, 0.035 * r))
                .collect::<Vec<_>>(),
            0.0024,
            0.8,
        );
    }
}

fn throne(g: &mut Glass, at: DVec2, w: f64, h: f64, way: f64) {
    let p = |x: f64, y: f64| at + v2(x * w * way, y * h);
    g.piece(
        &[p(-0.62, 0.0), p(-0.44, 0.0), p(-0.44, 1.9), p(-0.62, 1.9)],
        AMBER,
        Damask::Plain,
    );
    g.piece(&disc(p(-0.53, 2.02), w * 0.12, 14), RUBY, Damask::Plain);
    g.piece(
        &[p(-0.5, 0.0), p(0.5, 0.0), p(0.5, 0.86), p(-0.5, 0.86)],
        GREEN,
        Damask::Diaper { d: w * 0.16 },
    );
    g.piece(
        &[p(-0.56, 0.84), p(0.56, 0.84), p(0.56, 1.0), p(-0.56, 1.0)],
        AMBER,
        Damask::Plain,
    );
    for i in 0..3 {
        let x = -0.33 + 0.33 * f64::from(i);
        let a = Pointed::equilateral(w * 0.22);
        let mut q = vec![
            p(x, 0.10) - v2(w * 0.11, 0.0),
            p(x, 0.10) + v2(w * 0.11, 0.0),
        ];
        q.extend(a.line(0.0, 5).into_iter().map(|q| q + p(x, 0.45)));
        g.piece(&q, if i == 1 { RUBY } else { BLUE }, Damask::Plain);
    }
}

fn dove(g: &mut Glass, at: DVec2, s: f64) {
    let p = |x: f64, y: f64| at + v2(x, y) * s;
    for i in 0..5 {
        let a = -FRAC_PI_2 + (f64::from(i) - 2.0) * 0.30;
        let d = DVec2::from_angle(a);
        g.piece(
            &[
                at + d * s * 0.35,
                at + (d * 1.5 + d.perp() * 0.09) * s,
                at + (d * 1.5 - d.perp() * 0.09) * s,
            ],
            AMBER,
            Damask::Plain,
        );
    }
    for e in [-1.0, 1.0] {
        g.piece(
            &blob(&[
                p(0.05 * e, 0.10),
                p(0.35 * e, 0.42),
                p(0.85 * e, 0.40),
                p(0.62 * e, 0.10),
                p(0.25 * e, -0.14),
            ]),
            WHITE,
            Damask::Plain,
        );
        for t in [0.3, 0.5, 0.7] {
            g.line(
                &[p(e * t, 0.05 + 0.1 * t), p(e * (t + 0.08), 0.36)],
                0.04 * s,
                0.8,
            );
        }
    }
    g.piece(
        &blob(&[
            p(0.0, 0.40),
            p(0.16, 0.10),
            p(0.10, -0.22),
            p(0.0, -0.46),
            p(-0.10, -0.22),
            p(-0.16, 0.10),
        ]),
        WHITE,
        Damask::Plain,
    );
}

fn sheep(g: &mut Glass, at: DVec2, s: f64, way: f64) {
    let p = |x: f64, y: f64| at + v2(x * way, y) * s;
    for x in [-0.30, -0.18, 0.18, 0.30] {
        g.piece(
            &[
                p(x - 0.04, 0.0),
                p(x + 0.04, 0.0),
                p(x + 0.05, 0.32),
                p(x - 0.05, 0.32),
            ],
            BROWN,
            Damask::Plain,
        );
    }
    g.piece(
        &blob(&[
            p(-0.44, 0.42),
            p(-0.36, 0.66),
            p(0.0, 0.70),
            p(0.34, 0.66),
            p(0.42, 0.42),
            p(0.20, 0.25),
            p(-0.25, 0.25),
        ]),
        WHITE,
        Damask::Plain,
    );
    g.piece(
        &blob(&[
            p(0.30, 0.60),
            p(0.40, 0.84),
            p(0.58, 0.84),
            p(0.70, 0.66),
            p(0.60, 0.60),
            p(0.46, 0.58),
        ]),
        WHITE,
        Damask::Plain,
    );
    for i in 0..9 {
        let c = p(
            -0.32 + 0.16 * f64::from(i % 5),
            0.36 + 0.17 * f64::from(i / 5),
        );
        let mut q = disc(c, 0.055 * s, 8);
        q.truncate(6);
        g.line(&q, 0.018 * s, 0.75);
    }
    g.line(&[p(0.54, 0.74), p(0.545, 0.74)], 0.05 * s, 0.95);
}

fn tower(g: &mut Glass, at: DVec2, w: f64, h: f64, hue: Hue) {
    let p = |x: f64, y: f64| at + v2(x * w, y * h);
    let rows = 5;
    for j in 0..rows {
        let (a, b) = (
            0.72 * f64::from(j) / f64::from(rows),
            0.72 * f64::from(j + 1) / f64::from(rows),
        );
        let cut = if j % 2 == 0 { 0.05 } else { -0.10 };
        g.piece(
            &[p(-0.5, a), p(cut, a), p(cut, b), p(-0.5, b)],
            hue,
            Damask::Plain,
        );
        g.piece(
            &[p(cut, a), p(0.5, a), p(0.5, b), p(cut, b)],
            hue,
            Damask::Plain,
        );
    }
    g.piece(
        &[p(-0.62, 0.72), p(0.62, 0.72), p(0.62, 0.78), p(-0.62, 0.78)],
        AMBER,
        Damask::Plain,
    );
    g.piece(
        &[p(-0.58, 0.78), p(0.58, 0.78), p(0.0, 1.08)],
        RUBY,
        Damask::Diaper { d: w * 0.14 },
    );
    let a = Pointed::equilateral(w * 0.30);
    let mut q = vec![p(-0.15, 0.36), p(0.15, 0.36)];
    q.extend(a.line(0.0, 5).into_iter().map(|q| q + p(0.0, 0.50)));
    g.piece(&q, BLUE, Damask::Plain);
}

/// One of the scenes, inside the circle round `c`.
pub fn scene(g: &mut Glass, c: DVec2, r: f64, kind: u32, seed: u64) {
    let y = c.y - r * 0.73;
    let t = r * 1.50;
    let f = |x: f64, k: f64, way: f64, robe: Hue, mantle: Hue| {
        Figure::new(c.x + x * r, y, t * k, way, robe, mantle)
    };
    let green = [GREEN, LEAF, AMBER];
    match kind % 14 {
        0 => {
            hill(g, c, r, y, &green, seed);
            f(-0.36, 0.98, 1.0, WHITE, RUBY)
                .wings()
                .halo(AMBER)
                .hands(Hands::Bless)
                .draw(g);
            tree(g, v2(c.x + 0.06 * r, y), t * 0.42, [LEAF, WHITE], seed);
            f(0.44, 0.98, -1.0, MURREY, SKY)
                .head(Head::Veil)
                .halo(RUBY)
                .hands(Hands::Open)
                .draw(g);
        }
        1 => {
            hill(g, c, r, y, &[AMBER, GREEN], seed);
            throne(g, v2(c.x + 0.30 * r, y), r * 0.46, t * 0.27, -1.0);
            f(0.30, 1.06, -1.0, GREEN, MURREY)
                .pose(Pose::Sit)
                .crown()
                .head(Head::Bearded)
                .hands(Hands::Point)
                .draw(g);
            f(-0.52, 0.90, 1.0, AMBER, GREEN)
                .hands(Hands::Scroll)
                .draw(g);
            f(-0.24, 0.94, 1.0, WHITE, RUBY)
                .head(Head::Bearded)
                .hands(Hands::Open)
                .draw(g);
        }
        2 => {
            waves(g, c, r, y + 0.10 * r);
            let b = |x: f64, z: f64| c + v2(x * r, z * r);
            for (x, robe, mantle, h) in [
                (-0.34, WHITE, RUBY, Head::Bearded),
                (0.02, GREEN, AMBER, Head::Young),
                (0.36, MURREY, LEAF, Head::Old),
            ] {
                let way = if x > 0.1 { -1.0 } else { 1.0 };
                Figure::new(c.x + x * r, c.y - 0.52 * r, t * 0.86, way, robe, mantle)
                    .head(h)
                    .hands(if x < 0.0 { Hands::Point } else { Hands::Pray })
                    .draw(g);
            }
            g.piece(
                &blob(&[
                    b(-0.80, -0.16),
                    b(-0.62, -0.30),
                    b(0.0, -0.34),
                    b(0.62, -0.30),
                    b(0.82, -0.12),
                    b(0.60, -0.56),
                    b(0.0, -0.64),
                    b(-0.58, -0.56),
                ]),
                BROWN,
                Damask::Plain,
            );
            for k in [0.0, 0.09, 0.18] {
                g.line(
                    &stroke(&[b(-0.70, -0.30 - k), b(0.0, -0.41 - k), b(0.72, -0.28 - k)]),
                    0.0032,
                    0.85,
                );
            }
        }
        3 => {
            hill(g, c, r, y, &green, seed);
            throne(g, v2(c.x + 0.42 * r, y), r * 0.42, t * 0.25, -1.0);
            f(0.42, 1.0, -1.0, SKY, WHITE)
                .pose(Pose::Sit)
                .head(Head::Veil)
                .halo(RUBY)
                .hands(Hands::Open)
                .draw(g);
            f(-0.62, 0.94, 1.0, GREEN, AMBER)
                .crown()
                .hands(Hands::Point)
                .draw(g);
            f(-0.36, 0.96, 1.0, RUBY, WHITE)
                .crown()
                .head(Head::Bearded)
                .hands(Hands::Cup)
                .draw(g);
            f(-0.04, 0.96, 1.0, MURREY, LEAF)
                .pose(Pose::Kneel)
                .crown()
                .head(Head::Old)
                .hands(Hands::Cup)
                .draw(g);
        }
        4 => {
            hill(g, c, r, y, &[LEAF, GREEN, WHITE], seed);
            f(-0.48, 0.96, 1.0, BROWN, GREEN)
                .head(Head::Bearded)
                .hands(Hands::Staff)
                .draw(g);
            for (x, z, way) in [(0.18, 0.02, -1.0), (0.52, 0.0, -1.0), (0.34, 0.16, 1.0)] {
                sheep(g, v2(c.x + x * r, y + z * r), r * 0.36, way);
            }
            tree(
                g,
                v2(c.x + 0.36 * r, y + 0.22 * r),
                t * 0.62,
                [LEAF, RUBY],
                seed,
            );
        }
        5 => {
            hill(g, c, r, y, &[AMBER, BROWN], seed);
            tower(g, v2(c.x + 0.34 * r, y), r * 0.50, t * 0.92, WHITE);
            f(-0.10, 0.88, 1.0, GREEN, RUBY)
                .head(Head::Bearded)
                .hands(Hands::Point)
                .draw(g);
            f(-0.52, 0.92, 1.0, WHITE, MURREY)
                .hands(Hands::Book)
                .draw(g);
        }
        6 => {
            let b = |x: f64, z: f64| c + v2(x * r, z * r);
            for (x, robe, mantle, h) in [
                (-0.52, GREEN, MURREY, Head::Young),
                (-0.18, AMBER, WHITE, Head::Bearded),
                (0.17, WHITE, RUBY, Head::Bearded),
                (0.52, MURREY, GREEN, Head::Old),
            ] {
                let mut q = Figure::new(
                    c.x + x * r,
                    c.y - 0.86 * r,
                    t,
                    if x > 0.0 { -1.0 } else { 1.0 },
                    robe,
                    mantle,
                )
                .head(h)
                .hands(if x.abs() < 0.3 {
                    Hands::Bless
                } else {
                    Hands::Cup
                });
                if (x - 0.17).abs() < 0.01 {
                    q = q.halo(AMBER);
                }
                q.draw(g);
            }
            g.piece(
                &[
                    b(-0.86, -0.36),
                    b(0.86, -0.36),
                    b(0.92, -0.18),
                    b(-0.92, -0.18),
                ],
                WHITE,
                Damask::Plain,
            );
            for i in 0..7 {
                let x = -0.78 + 0.26 * f64::from(i);
                g.piece(
                    &blob(&[
                        b(x - 0.13, -0.36),
                        b(x + 0.13, -0.36),
                        b(x + 0.09, -0.55),
                        b(x, -0.60),
                        b(x - 0.09, -0.55),
                    ]),
                    WHITE,
                    Damask::Plain,
                );
                g.line(
                    &stroke(&[b(x - 0.05, -0.38), b(x, -0.50), b(x + 0.05, -0.38)]),
                    0.0026,
                    0.85,
                );
            }
            for x in [-0.6, -0.2, 0.25, 0.62] {
                g.piece(
                    &disc(b(x, -0.255), 0.055 * r, 12),
                    if x < 0.0 { AMBER } else { RUBY },
                    Damask::Plain,
                );
            }
            g.cut(
                &[
                    b(-0.82, -0.60),
                    b(0.82, -0.60),
                    b(0.60, -0.80),
                    b(0.0, -1.0),
                    b(-0.60, -0.80),
                ],
                GREEN,
                Damask::Diaper { d: 0.03 },
                0.10,
            );
        }
        7 => {
            waves(g, c, r, y + 0.26 * r);
            dove(g, c + v2(0.0, 0.62 * r), r * 0.22);
            f(0.0, 0.92, 1.0, WHITE, SKY)
                .head(Head::Bearded)
                .halo(RUBY)
                .hands(Hands::Pray)
                .draw(g);
            f(-0.52, 0.98, 1.0, BROWN, GREEN)
                .head(Head::Bearded)
                .halo(AMBER)
                .hands(Hands::Point)
                .draw(g);
            f(0.54, 0.96, -1.0, WHITE, AMBER)
                .wings()
                .halo(LEAF)
                .hands(Hands::Book)
                .draw(g);
        }
        8 => {
            hill(g, c, r, y, &[GREEN, AMBER, WHITE], seed);
            f(-0.24, 1.0, 1.0, MURREY, WHITE)
                .wings()
                .halo(AMBER)
                .hands(Hands::Horn)
                .draw(g);
            f(0.40, 0.92, -1.0, WHITE, GREEN)
                .pose(Pose::Kneel)
                .hands(Hands::Pray)
                .draw(g);
            f(0.66, 0.90, -1.0, AMBER, RUBY)
                .pose(Pose::Kneel)
                .head(Head::Veil)
                .hands(Hands::Pray)
                .draw(g);
        }
        9 => {
            hill(g, c, r, y, &green, seed);
            for (x, way, robe, mantle, h, k) in [
                (-0.54, 1.0, RUBY, GREEN, Head::Old, Hands::Book),
                (-0.18, 1.0, WHITE, MURREY, Head::Bearded, Hands::Bless),
                (0.20, -1.0, GREEN, AMBER, Head::Young, Hands::Scroll),
                (0.56, -1.0, SKY, WHITE, Head::Bearded, Hands::Open),
            ] {
                f(x, 0.97, way, robe, mantle)
                    .head(h)
                    .hands(k)
                    .halo(if x < 0.0 { AMBER } else { RUBY })
                    .draw(g);
            }
        }
        10 => {
            hill(g, c, r, y, &[LEAF, GREEN], seed);
            tree(g, v2(c.x, y), t * 0.98, [LEAF, RUBY], seed);
            f(-0.50, 0.94, 1.0, WHITE, RUBY).hands(Hands::Point).draw(g);
            f(0.50, 0.94, -1.0, AMBER, SKY)
                .head(Head::Veil)
                .hands(Hands::Open)
                .draw(g);
        }
        11 => {
            hill(g, c, r, y, &[AMBER, GREEN], seed);
            throne(g, v2(c.x, y), r * 0.50, t * 0.27, 1.0);
            f(0.0, 1.08, 1.0, WHITE, RUBY)
                .pose(Pose::Sit)
                .head(Head::Bearded)
                .crown()
                .halo(AMBER)
                .hands(Hands::Bless)
                .draw(g);
            f(-0.60, 0.88, 1.0, GREEN, WHITE)
                .wings()
                .halo(RUBY)
                .hands(Hands::Pray)
                .draw(g);
            f(0.60, 0.88, -1.0, MURREY, AMBER)
                .wings()
                .halo(RUBY)
                .hands(Hands::Pray)
                .draw(g);
        }
        12 => {
            hill(g, c, r, y, &[BROWN, AMBER, GREEN], seed);
            tower(g, v2(c.x - 0.62 * r, y), r * 0.34, t * 0.80, MURREY);
            f(-0.12, 0.96, 1.0, GREEN, WHITE)
                .head(Head::Bearded)
                .hands(Hands::Staff)
                .draw(g);
            f(0.34, 0.94, 1.0, AMBER, MURREY)
                .head(Head::Veil)
                .hands(Hands::Open)
                .draw(g);
            f(0.66, 0.90, -1.0, RUBY, GREEN).hands(Hands::Bless).draw(g);
        }
        _ => {
            hill(g, c, r, y, &green, seed);
            f(-0.32, 1.0, 1.0, SKY, RUBY)
                .head(Head::Old)
                .halo(AMBER)
                .hands(Hands::Scroll)
                .draw(g);
            f(0.36, 1.0, -1.0, GREEN, WHITE)
                .head(Head::Bearded)
                .halo(RUBY)
                .hands(Hands::Staff)
                .draw(g);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Whole lights

/// Curling spray of leaves that grows from `at` along `dir`.
fn spray(g: &mut Glass, at: DVec2, dir: DVec2, s: f64, hues: [Hue; 3]) {
    let n = dir.perp();
    let p = |x: f64, y: f64| at + (dir * x + n * y) * s;
    for e in [-1.0, 1.0] {
        g.piece(
            &blob(&[
                p(0.0, 0.03 * e),
                p(0.26, 0.16 * e),
                p(0.34, 0.42 * e),
                p(0.16, 0.56 * e),
                p(0.02, 0.42 * e),
                p(0.14, 0.38 * e),
                p(0.14, 0.22 * e),
            ]),
            hues[0],
            Damask::Plain,
        );
        g.line(
            &stroke(&[p(0.06, 0.05 * e), p(0.24, 0.24 * e), p(0.20, 0.46 * e)]),
            0.0024,
            0.85,
        );
        g.piece(
            &disc(p(0.02, 0.30 * e), 0.062 * s, 10),
            hues[2],
            Damask::Plain,
        );
    }
    g.piece(
        &blob(&[
            p(0.0, 0.0),
            p(0.34, 0.15),
            p(0.62, 0.10),
            p(0.86, 0.0),
            p(0.62, -0.10),
            p(0.34, -0.15),
        ]),
        hues[1],
        Damask::Plain,
    );
    g.line(&stroke(&[p(0.08, 0.0), p(0.70, 0.0)]), 0.0024, 0.85);
    for e in [-1.0, 1.0] {
        g.line(&stroke(&[p(0.25, 0.0), p(0.45, 0.08 * e)]), 0.002, 0.8);
    }
}

fn borders(g: &mut Glass, half: f64, k: f64, hues: [Hue; 2]) {
    let h = g.height();
    for e in [-1.0, 1.0] {
        let line = |x: f64| [v2(e * x, 0.0), v2(e * x, h)];
        g.strip(&line(half - 0.006 * k), 0.012 * k, 0.11 * k, &[WHITE], true);
        g.strip(&line(half - 0.032 * k), 0.038 * k, 0.075 * k, &hues, false);
        g.strip(
            &line(half - 0.057 * k),
            0.012 * k,
            0.09 * k,
            &[if hues[0] == RUBY { SKY } else { RUBY }],
            false,
        );
        // a small leaf on every second piece
        let n = (h / (0.15 * k)).round();
        for i in 0..n as usize {
            let c = v2(e * (half - 0.032 * k), h * (i as f64 + 0.25) / n);
            g.piece(
                &blob(&[
                    c + v2(0.0, -0.026) * k,
                    c + v2(0.013, 0.0) * k,
                    c + v2(0.0, 0.028) * k,
                    c + v2(-0.013, 0.0) * k,
                ]),
                if i % 2 == 0 { AMBER } else { WHITE },
                Damask::Plain,
            );
        }
    }
}

/// Light for a low window: medallions with scenes one over the other, leaves on ruby between them.
/// `wide` is the opening in metres; the picture is six times as high and repeats.
pub fn medallions(wide: f64, dots: usize, seed: u64) -> Glass {
    let mut g = Glass::new(wide, dots, 6, seed);
    let mut rng = Rng::new(seed);
    let half = wide * 0.5;
    let k = wide / 0.75;
    let h = g.height();
    let n = 6;
    let pitch = h / f64::from(n);
    let field = half - 0.063 * k;
    let r = (field - 0.006).min(pitch * 0.46);
    // most lights are blue, some ruby
    let warm = seed.is_multiple_of(3);
    let ground = if warm { RUBY } else { BLUE };
    let s = pitch / TRELLIS / 6.0;
    trellis(
        &mut g,
        v2(-field, 0.0),
        v2(field, h),
        s,
        ground,
        if warm { [SKY, AMBER] } else { [RUBY, WHITE] },
    );
    borders(
        &mut g,
        half,
        k,
        if warm { [BLUE, GREEN] } else { [RUBY, GREEN] },
    );
    let first = rng.below(14) as u32;
    for i in 0..n {
        let c = v2(0.0, pitch * (f64::from(i) + 0.5));
        for e in [-1.0, 1.0] {
            // foliage in the corners between two rings
            let foot = v2(e * field, c.y + pitch * 0.5);
            spray(
                &mut g,
                foot,
                v2(-e, 0.0),
                field * 0.62,
                if warm {
                    [SKY, WHITE, AMBER]
                } else {
                    [LEAF, AMBER, RUBY]
                },
            );
        }
        let shape = |r: f64| -> Vec<DVec2> {
            if i % 2 == 0 {
                disc(c, r, 64)
            } else {
                // four lobes over a square
                (0..64)
                    .map(|j| {
                        let a = TAU * f64::from(j) / 64.0;
                        let q = (a - (a / FRAC_PI_2).round() * FRAC_PI_2).abs();
                        let d = 0.46;
                        c + DVec2::from_angle(a)
                            * r
                            * (d * q.cos()
                                + ((1.0 - d) * (1.0 - d) - (d * q.sin()).powi(2))
                                    .max(0.0)
                                    .sqrt())
                            .max(0.80)
                    })
                    .collect()
            }
        };
        let ring = |r: f64| {
            let mut p = shape(r);
            p.push(p[0]);
            p
        };
        let note = 150.0 + 16.0 * f64::from(i) + 40.0 * rng.next();
        let folds = 4 + rng.below(4) as u32;
        let inner = r - 0.040 * k;
        g.cut(
            &shape(inner + 0.004),
            if warm || i % 2 == 1 {
                BLUE
            } else {
                SKY.map(|x| x * 0.62)
            },
            Damask::Ripple {
                c,
                k: note / k,
                folds,
            },
            0.135 * k,
        );
        scene(&mut g, c, inner, first + i * 5, seed + i as u64);
        // the frame hides what reaches out of it
        g.strip(
            &ring(r - 0.030 * k),
            0.020 * k,
            0.085 * k,
            &[if i % 2 == 0 { RUBY } else { AMBER }],
            false,
        );
        g.strip(&ring(r - 0.0125 * k), 0.014 * k, 0.11 * k, &[WHITE], true);
        g.bar(&ring(r), 0.012 * k);
    }
    for i in 0..n {
        let y = pitch * f64::from(i);
        g.bar(&[v2(-half, y), v2(half, y)], 0.013 * k);
    }
    g
}

/// Light for a high window: two great figures, each under a canopy, to be read from the floor.
pub fn prophets(wide: f64, dots: usize, seed: u64) -> Glass {
    let mut g = Glass::new(wide, dots, 6, seed);
    let mut rng = Rng::new(seed);
    let half = wide * 0.5;
    let k = wide / 0.75;
    let h = g.height();
    g.lead = 0.0050;
    let field = half - 0.063 * k;
    let pitch = h * 0.5;
    borders(
        &mut g,
        half,
        k,
        if seed.is_multiple_of(2) {
            [RUBY, BLUE]
        } else {
            [BLUE, GREEN]
        },
    );
    let sets = [
        (GREEN, RUBY),
        (WHITE, MURREY),
        (AMBER, GREEN),
        (RUBY, WHITE),
        (MURREY, LEAF),
        (SKY, AMBER),
    ];
    for i in 0..2 {
        let y = pitch * f64::from(i);
        let blue = (seed as usize + i as usize).is_multiple_of(2);
        let foot = y + pitch * 0.17;
        let tall = pitch * 0.625;
        let c = v2(0.0, foot + tall * 0.55);
        g.cut(
            &[
                v2(-field, foot - 0.02),
                v2(field, foot - 0.02),
                v2(field, y + pitch),
                v2(-field, y + pitch),
            ],
            if blue { BLUE } else { RUBY },
            Damask::Ripple {
                c: c + v2(0.0, tall * 0.36),
                k: (120.0 + 30.0 * rng.next()) / k,
                folds: 4 + rng.below(4) as u32,
            },
            -0.125 * k,
        );
        // panel below with a wheel of sound
        let m = v2(0.0, y + pitch * 0.085);
        let q = pitch * 0.080;
        g.cut(
            &[
                v2(-field, y),
                v2(field, y),
                v2(field, foot - 0.02),
                v2(-field, foot - 0.02),
            ],
            if blue { RUBY } else { BLUE },
            Damask::Plate {
                c: m,
                side: 0.17 * k,
                a: 1.0,
                b: 4.0,
            },
            -0.10 * k,
        );
        for e in [-1.0, 1.0] {
            spray(
                &mut g,
                m + v2(e * field, 0.0),
                v2(-e, 0.0),
                field * 0.62,
                [WHITE, AMBER, if blue { SKY } else { RUBY }],
            );
        }
        g.piece(
            &disc(m, q, 32),
            if blue { SKY } else { GREEN },
            Damask::Ripple {
                c: m,
                k: 150.0 / k,
                folds: 6,
            },
        );
        for j in 0..8 {
            let d = DVec2::from_angle(TAU * f64::from(j) / 8.0);
            g.piece(
                &blob(&[
                    m + d * q * 0.20,
                    m + (d * 0.55 + d.perp() * 0.16) * q,
                    m + d * q * 0.90,
                    m + (d * 0.55 - d.perp() * 0.16) * q,
                ]),
                if j % 2 == 0 { AMBER } else { WHITE },
                Damask::Plain,
            );
        }
        g.piece(&disc(m, q * 0.2, 14), RUBY, Damask::Plain);
        // canopy: three cusps between two turrets
        let top = foot + tall * 1.07;
        for e in [-1.0, 1.0] {
            let x = e * (field - 0.030 * k);
            g.strip(
                &[v2(x, foot), v2(x, top)],
                0.050 * k,
                0.115 * k,
                &[WHITE, AMBER, WHITE, if blue { RUBY } else { GREEN }],
                false,
            );
            tower(
                &mut g,
                v2(x, top),
                0.075 * k,
                pitch - (top - y) - 0.05 * k,
                WHITE,
            );
        }
        let w = field - 0.055 * k;
        let mut p: Vec<DVec2> = (0..=36)
            .map(|j| {
                let a = PI * (1.0 - f64::from(j) / 36.0);
                let lobe = 0.80 + 0.20 * (a * 3.0).sin().abs();
                v2(a.cos() * w, top - 0.10 * k + a.sin() * w * 0.52 * lobe)
            })
            .collect();
        let arch = p.clone();
        p.extend([
            v2(w, top + 0.05 * k),
            v2(0.0, top + w * 0.95),
            v2(-w, top + 0.05 * k),
        ]);
        g.cut(&p, AMBER, Damask::Diaper { d: 0.05 * k }, -0.13 * k);
        g.strip(&arch, 0.022 * k, 0.12 * k, &[WHITE], true);
        g.piece(
            &disc(v2(0.0, top + w * 0.66), w * 0.13, 16),
            RUBY,
            Damask::Plain,
        );
        // ground under the feet
        for j in 0..5 {
            let (a, b) = (
                -w + 2.0 * w * f64::from(j) / 5.0,
                -w + 2.0 * w * f64::from(j + 1) / 5.0,
            );
            g.piece(
                &[
                    v2(a, foot - 0.02),
                    v2(b, foot - 0.02),
                    v2(b, foot + 0.035 * k),
                    v2(a, foot + 0.035 * k),
                ],
                if j % 2 == 0 { GREEN } else { AMBER },
                Damask::Plain,
            );
        }
        let (robe, mantle) = sets[rng.below(sets.len())];
        let mut f = Figure::new(
            0.0,
            foot + 0.02 * k,
            tall,
            if rng.next() < 0.5 { 1.0 } else { -1.0 },
            robe,
            mantle,
        )
        .halo(if blue { RUBY } else { SKY })
        .head(
            [
                Head::Bearded,
                Head::Old,
                Head::Bearded,
                Head::Young,
                Head::Veil,
            ][rng.below(5)],
        )
        .hands([Hands::Book, Hands::Scroll, Hands::Staff, Hands::Bless][rng.below(4)]);
        if rng.next() < 0.35 {
            f = f.crown();
        }
        f.woven = true;
        f.at.x -= f.way * 0.02 * tall;
        f.draw(&mut g);
        for t in [0.0, 0.17, 0.40, 0.63, 0.86] {
            g.bar(
                &[v2(-half, y + pitch * t), v2(half, y + pitch * t)],
                0.016 * k,
            );
        }
    }
    g
}

fn saint(g: &mut Glass, c: DVec2, r: f64, rng: &mut Rng) {
    let sets = [
        (GREEN, RUBY),
        (WHITE, SKY),
        (AMBER, GREEN),
        (SKY, WHITE),
        (MURREY, AMBER),
        (WHITE, RUBY),
    ];
    let (robe, mantle) = sets[rng.below(6)];
    let mut f = Figure::new(
        0.0,
        c.y - r * 0.86,
        r * 1.72,
        if rng.next() < 0.5 { 1.0 } else { -1.0 },
        robe,
        mantle,
    )
    .halo(AMBER)
    .hands(
        [
            Hands::Book,
            Hands::Bless,
            Hands::Scroll,
            Hands::Pray,
            Hands::Cup,
        ][rng.below(5)],
    )
    .head([Head::Bearded, Head::Old, Head::Young, Head::Veil][rng.below(4)]);
    match rng.below(3) {
        0 => f = f.wings(),
        1 => f = f.crown(),
        _ => {}
    }
    f.at.x = c.x;
    f.draw(g);
}

fn ringed(
    g: &mut Glass,
    c: DVec2,
    r: f64,
    hues: [Hue; 2],
    damask: Damask,
    what: impl FnOnce(&mut Glass, f64),
) {
    let ring = |r: f64| {
        let mut p = disc(c, r, 56);
        p.push(p[0]);
        p
    };
    let inner = r - 0.044;
    g.cut(&disc(c, inner + 0.004, 56), hues[0], damask, 0.12);
    what(g, inner);
    g.strip(&ring(r - 0.032), 0.022, 0.085, &[hues[1]], false);
    g.strip(&ring(r - 0.0135), 0.015, 0.11, &[WHITE], true);
    g.bar(&ring(r), 0.012);
}

/// Six round pictures one over the other, each 1 wide, for the round lights of tracery: a scene
/// with a wreath of leaves and buds.
pub fn roundels(dots: usize, seed: u64) -> Glass {
    let mut g = Glass::new(1.0, dots, 6, seed);
    let mut rng = Rng::new(seed);
    let first = rng.below(14) as u32;
    for i in 0..6 {
        let c = v2(0.0, f64::from(i) + 0.5);
        let warm = (i as u64 + seed).is_multiple_of(2);
        let (lo, hi) = (c - 0.5, c + 0.5);
        g.cut(
            &[lo, v2(hi.x, lo.y), hi, v2(lo.x, hi.y)],
            if warm { RUBY } else { BLUE },
            Damask::Plate {
                c,
                side: 0.10,
                a: 1.0,
                b: 3.0,
            },
            -0.10,
        );
        for j in 0..12 {
            let d = DVec2::from_angle(TAU * f64::from(j) / 12.0);
            if j % 2 == 0 {
                spray(
                    &mut g,
                    c + d * 0.325,
                    d,
                    0.175,
                    if warm {
                        [SKY, WHITE, AMBER]
                    } else {
                        [LEAF, AMBER, RUBY]
                    },
                );
            } else {
                g.piece(
                    &disc(c + d * 0.405, 0.042, 16),
                    if warm { BLUE } else { RUBY },
                    Damask::Plain,
                );
                g.piece(&disc(c + d * 0.405, 0.018, 10), WHITE, Damask::Plain);
            }
        }
        g.strip(
            &{
                let mut p = disc(c, 0.488, 56);
                p.push(p[0]);
                p
            },
            0.020,
            0.09,
            &[WHITE],
            true,
        );
        let note = Damask::Ripple {
            c,
            k: 170.0 + 60.0 * rng.next(),
            folds: 4 + rng.below(4) as u32,
        };
        ringed(
            &mut g,
            c,
            0.335,
            [
                if warm { BLUE } else { SKY.map(|x| x * 0.62) },
                if warm { AMBER } else { RUBY },
            ],
            note,
            |g, r| scene(g, c, r, first + i * 5, seed + i as u64),
        );
    }
    g
}

/// Two lights of a rose one over the other, each 1 wide and 3 long: a figure in the round head,
/// smaller medallions below it.
pub fn petals(dots: usize, seed: u64) -> Glass {
    let mut g = Glass::new(1.0, dots, 6, seed);
    let mut rng = Rng::new(seed);
    for i in 0..2 {
        let y = 3.0 * f64::from(i);
        let warm = (i as u64 + seed).is_multiple_of(2);
        let hues = if warm {
            [BLUE, RUBY]
        } else {
            [SKY.map(|x| x * 0.55), BLUE]
        };
        trellis(
            &mut g,
            v2(-0.5, y),
            v2(0.5, y + 3.0),
            1.0 / TRELLIS / 6.0,
            hues[1],
            if warm { [SKY, WHITE] } else { [RUBY, WHITE] },
        );
        let note = |c: DVec2, rng: &mut Rng| Damask::Ripple {
            c,
            k: 170.0 + 60.0 * rng.next(),
            folds: 4 + rng.below(4) as u32,
        };
        for (h, r) in [(2.5, 0.47), (1.56, 0.345), (0.80, 0.27)] {
            let c = v2(0.0, y + h);
            for e in [-1.0, 1.0] {
                spray(
                    &mut g,
                    c + v2(e * 0.42, -r - 0.04),
                    v2(-e, 0.0),
                    0.36,
                    [LEAF, AMBER, if warm { WHITE } else { SKY }],
                );
            }
            let d = note(c, &mut rng);
            ringed(
                &mut g,
                c,
                r,
                [hues[0], if warm { AMBER } else { RUBY }],
                d,
                |g, r| saint(g, c, r, &mut rng),
            );
        }
        let m = v2(0.0, y + 0.30);
        for j in 0..8 {
            let d = DVec2::from_angle(TAU * f64::from(j) / 8.0);
            g.piece(
                &blob(&[
                    m,
                    m + (d + d.perp() * 0.35) * 0.09,
                    m + d * 0.17,
                    m + (d - d.perp() * 0.35) * 0.09,
                ]),
                if j % 2 == 0 { AMBER } else { WHITE },
                Damask::Plain,
            );
        }
    }
    g
}

/// Lights wider than this show [`prophets`], others [`medallions`].
pub const GREAT: f64 = 1.15;

/// Heights over the sill of the iron bars that carry the panels of a light `w` wide and `tall` high.
pub fn irons(w: f64, tall: f64) -> Vec<f64> {
    let (step, parts): (f64, &[f64]) = if w > GREAT {
        (w * 3.0, &[0.0, 0.17, 0.40, 0.63, 0.86])
    } else {
        (w, &[0.0])
    };
    (0..(tall / step).ceil() as usize)
        .flat_map(|i| parts.iter().map(move |t| (i as f64 + t) * step))
        .filter(|y| *y > 0.1 && *y < tall - 0.02)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glass_is_mostly_blue_and_ruby_with_thin_lead() {
        for (name, g) in [
            ("medallions", medallions(0.75, 384, 2)),
            ("prophets", prophets(1.62, 384, 3)),
            ("petals", petals(384, 4)),
            ("roundels", roundels(384, 5)),
        ] {
            let n = g.dots.len() as f64;
            let lead = g.dots.iter().filter(|d| d.1 < 0.5).count() as f64 / n;
            let mean: Vec<f64> = (0..3)
                .map(|i| g.dots.iter().map(|d| f64::from(d.0[i] * d.1)).sum::<f64>() / n)
                .collect();
            println!(
                "{name}: {} pieces, {:.0} % lead, light {mean:.3?}",
                g.pieces(),
                lead * 100.0
            );
            assert!(g.pieces() > 200 && (0.05..0.45).contains(&lead));
            assert!(
                g.dots
                    .iter()
                    .all(|d| d.0.iter().all(|c| (0.0..=1.0).contains(c))
                        && (0.0..=1.0).contains(&d.1))
            );
            assert_eq!(g.rgba().len(), g.size[0] * g.size[1] * 4);
        }
        assert_eq!(
            medallions(0.75, 96, 5).rgba(),
            medallions(0.75, 96, 5).rgba()
        );
    }

    /// Writes the pictures to look at: `GLASS_OUT=dir cargo test -- --ignored paint_glass`.
    #[test]
    #[ignore = "writes pictures"]
    fn paint_glass() {
        let Ok(dir) = std::env::var("GLASS_OUT") else {
            return;
        };
        for (name, g) in [
            ("medallions", medallions(0.75, 512, 2)),
            ("medallions_b", medallions(0.75, 512, 7)),
            ("prophets", prophets(1.62, 512, 3)),
            ("petals", petals(512, 4)),
            ("roundels", roundels(512, 4)),
        ] {
            let head = format!("P6 {} {} 255\n", g.size[0], g.size[1]);
            let mut out = head.into_bytes();
            for row in g.dots.chunks_exact(g.size[0]).rev() {
                for d in row {
                    out.extend(d.0.map(|c| ((c * d.1).powf(1.0 / 2.2) * 255.0) as u8));
                }
            }
            std::fs::write(format!("{dir}/{name}.ppm"), out).expect("written");
        }
    }
}
