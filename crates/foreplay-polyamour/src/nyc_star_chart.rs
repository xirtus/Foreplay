// SPDX-License-Identifier: MPL-2.0
//! The gold sky on the ceiling of Grand Central's main hall (`foreplay-polyamour::nyc_star_chart`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published: about 2,500 stars, 60 of them lit, and the winter zodiac from Aquarius to Cancer with
//! Orion and Pegasus, painted in gold on blue-green and the wrong way round. Places and sizes of the
//! figures, the slanting ecliptic, the equator and the Milky Way are read off photographs. The
//! figures are our own drawings after the same subjects: bodies are unions of simple solids in the
//! plane whose outline is traced and hatched on the shaded side, like an engraving, with folds,
//! feathers, wool and scales drawn on them. The chart is measured in metres along the hall and
//! along the curve of the vault, both from the middle of the ceiling.

use crate::nyc_figures::{blend, egg, limb};
use crate::nyc_masonry::{v2, v3};
use bevy_math::DVec2;
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

/// A line of gold with half its width.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Line {
    pub path: Vec<DVec2>,
    pub half: f64,
}

/// Lines and stars, `(place, radius)`.
#[derive(Clone, Debug, Default)]
pub struct Chart {
    pub lines: Vec<Line>,
    pub stars: Vec<(DVec2, f64)>,
}

/// Lines where `f` is zero inside the box, traced on a grid of the size `cell`.
pub fn contour(f: &dyn Fn(DVec2) -> f64, lo: DVec2, hi: DVec2, cell: f64) -> Vec<Vec<DVec2>> {
    let n = ((hi - lo) / cell).ceil();
    let (nx, ny) = (n.x as i64, n.y as i64);
    let at = |i: i64, j: i64| lo + v2(i as f64, j as f64) * cell;
    let d: Vec<f64> = (0..=ny)
        .flat_map(|j| (0..=nx).map(move |i| (i, j)))
        .map(|(i, j)| f(at(i, j)))
        .collect();
    let val = |i: i64, j: i64| d[(i + j * (nx + 1)) as usize];
    // crossings are named by the grid edge they lie on
    let mut next: HashMap<[i64; 3], [i64; 3]> = HashMap::new();
    let mut place: HashMap<[i64; 3], DVec2> = HashMap::new();
    for j in 0..ny {
        for i in 0..nx {
            let c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)];
            let e = [[i, j, 0], [i + 1, j, 1], [i, j + 1, 0], [i, j, 1]];
            let inside = c.map(|(a, b)| val(a, b) < 0.0);
            let (mut ins, mut outs) = (Vec::new(), Vec::new());
            for k in 0..4 {
                let l = (k + 1) % 4;
                if inside[k] == inside[l] {
                    continue;
                }
                let (a, b) = (val(c[k].0, c[k].1), val(c[l].0, c[l].1));
                place.insert(
                    e[k],
                    at(c[k].0, c[k].1).lerp(at(c[l].0, c[l].1), a / (a - b)),
                );
                if inside[k] {
                    outs.push(e[k])
                } else {
                    ins.push(e[k])
                }
            }
            for (a, b) in ins.iter().zip(&outs) {
                next.insert(*a, *b);
            }
        }
    }
    let mut starts: Vec<_> = next.keys().copied().collect();
    starts.sort_unstable();
    let mut lines = Vec::new();
    for s in starts {
        let mut line = Vec::new();
        let mut at = s;
        while let Some(b) = next.remove(&at) {
            line.push(place[&at]);
            at = b;
        }
        if line.len() > 6 {
            line.push(place[&at]);
            lines.push(line);
        }
    }
    lines
}

/// Half widths of outlines and of fine strokes, in metres.
const BOLD: f64 = 0.042;
const FINE: f64 = 0.024;

type Pt = [f64; 2];

/// A shape in the plane: distance to its edge, and a box round it.
struct Solid {
    f: Box<dyn Fn(DVec2) -> f64>,
    lo: DVec2,
    hi: DVec2,
}

fn oval(c: Pt, r: Pt, turn: f64) -> Solid {
    let (s, k) = turn.to_radians().sin_cos();
    let (c, m) = (DVec2::from(c), r[0].max(r[1]));
    Solid {
        f: Box::new(move |p| {
            let q = p - c;
            egg(
                v3(q.x * k + q.y * s, q.y * k - q.x * s, 0.0),
                v3(0.0, 0.0, 0.0),
                v3(r[0], r[1], 1.0),
            )
        }),
        lo: c - m,
        hi: c + m,
    }
}

/// A limb through points `[x, y, half width]`, smoothed.
fn chain(p: &[[f64; 3]]) -> Solid {
    let line = curve(&p.iter().map(|p| [p[0], p[1]]).collect::<Vec<_>>());
    let r = curve(
        &p.iter()
            .enumerate()
            .map(|(i, p)| [i as f64, p[2]])
            .collect::<Vec<_>>(),
    );
    let m = r.iter().map(|r| r.y).fold(0.0, f64::max);
    let (lo, hi) = line
        .iter()
        .fold((DVec2::MAX, DVec2::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
    Solid {
        f: Box::new(move |p| {
            line.windows(2)
                .zip(r.windows(2))
                .fold(f64::MAX, |d, (l, r)| {
                    d.min(limb(
                        p.extend(0.0),
                        l[0].extend(0.0),
                        l[1].extend(0.0),
                        r[0].y.max(0.004),
                        r[1].y.max(0.004),
                    ))
                })
        }),
        lo: lo - m,
        hi: hi + m,
    }
}

/// The inside of a smooth closed line, for cloth and hair.
fn patch(p: &[Pt]) -> Solid {
    let mut q = p.to_vec();
    q.insert(0, p[p.len() - 1]);
    q.extend([p[0], p[1]]);
    let l = curve(&q);
    let l = l[STEPS..l.len() - STEPS].to_vec();
    let (lo, hi) = l
        .iter()
        .fold((DVec2::MAX, DVec2::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
    Solid {
        f: Box::new(move |p| {
            let (mut d, mut inside) = (f64::MAX, false);
            for w in l.windows(2) {
                let (a, b) = (w[0], w[1]);
                let e = b - a;
                let t = ((p - a).dot(e) / e.length_squared().max(1e-12)).clamp(0.0, 1.0);
                d = d.min(p.distance_squared(a + e * t));
                if (a.y > p.y) != (b.y > p.y) && p.x < a.x + e.x * (p.y - a.y) / e.y {
                    inside = !inside;
                }
            }
            if inside { -d.sqrt() } else { d.sqrt() }
        }),
        lo,
        hi,
    }
}

fn union(parts: Vec<Solid>, k: f64) -> Solid {
    let lo = parts.iter().fold(DVec2::MAX, |a, s| a.min(s.lo));
    let hi = parts.iter().fold(DVec2::MIN, |a, s| a.max(s.hi));
    Solid {
        f: Box::new(move |p| parts.iter().fold(1e3, |d, s| blend(d, (s.f)(p), k))),
        lo,
        hi,
    }
}

const STEPS: usize = 6;

/// Smooth line through points.
fn curve(p: &[Pt]) -> Vec<DVec2> {
    let q = |i: isize| DVec2::from(p[i.clamp(0, p.len() as isize - 1) as usize]);
    let mut v = Vec::new();
    for i in 0..p.len() as isize - 1 {
        let (a, b, c, d) = (q(i - 1), q(i), q(i + 1), q(i + 2));
        for k in 0..STEPS {
            let t = k as f64 / STEPS as f64;
            v.push(
                0.5 * (2.0 * b
                    + (c - a) * t
                    + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t
                    + (3.0 * b - a - 3.0 * c + d) * t * t * t),
            );
        }
    }
    v.push(q(p.len() as isize - 1));
    v
}

/// How an outline runs.
#[derive(Clone, Copy)]
enum Edge {
    Plain,
    /// Bumps of this width, for wool and clouds.
    Curls(f64),
    /// Slanting tufts of this length, for hair and pelts.
    Fur(f64),
}

/// One figure while it is drawn, front parts first: what lies behind is cut off at their edges.
#[derive(Default)]
struct Figure {
    front: Vec<Solid>,
    lines: Vec<Line>,
    stars: Vec<(DVec2, f64)>,
}

impl Figure {
    /// Pieces of a line that `keep` leaves.
    fn cut(&mut self, l: &[DVec2], half: f64, keep: &dyn Fn(DVec2) -> bool) {
        for part in l.split(|p| !keep(*p)).filter(|p| p.len() > 1) {
            self.lines.push(Line {
                path: part.to_vec(),
                half,
            });
        }
    }

    /// A part of the body. `shade` is the length of the hatching on its lower right side.
    fn part(&mut self, s: Solid, edge: Edge, shade: f64) {
        let front = std::mem::take(&mut self.front);
        let free = |p: DVec2| front.iter().all(|s| (s.f)(p) > 0.004);
        let light = v2(-0.55, 0.83);
        for l in contour(&*s.f, s.lo - 0.05, s.hi + 0.05, 0.014) {
            let l = even(&l, 0.012);
            let n = l.len();
            // outwards at every point
            let side = |i: usize| {
                let d = l[(i + 2) % n] - l[(i + n - 2) % n];
                v2(d.y, -d.x).normalize_or_zero()
            };
            let sign = if (s.f)(l[0] + side(0) * 0.02) > (s.f)(l[0] - side(0) * 0.02) {
                1.0
            } else {
                -1.0
            };
            let mut path: Vec<DVec2> = (0..n)
                .map(|i| {
                    let (t, o) = (0.012 * i as f64, side(i) * sign);
                    match edge {
                        Edge::Plain => l[i],
                        Edge::Curls(w) => l[i] + o * w * (0.42 * (PI * t / w).sin().abs() - 0.12),
                        Edge::Fur(h) => {
                            let u = (t / (h * 0.75)).fract();
                            let along = v2(-o.y, o.x) * sign;
                            l[i] + (o * 0.6 + along * 0.6)
                                * h
                                * u.powf(1.6)
                                * (0.6 + 0.4 * (t * 9.0).sin().abs())
                        }
                    }
                })
                .collect();
            path.push(path[0]);
            self.cut(&path, BOLD, &free);
            if shade > 0.0 {
                for i in (0..n).step_by(3) {
                    let o = side(i) * sign;
                    let dark = (-o.dot(light)).clamp(0.0, 1.0);
                    if dark < 0.25 {
                        continue;
                    }
                    // strokes lean over and stay inside the part
                    let d = (-o * 0.86 + v2(-o.y, o.x) * 0.5).normalize();
                    let h = shade * (dark - 0.15) * (0.75 + 0.25 * (i as f64 * 0.7).sin());
                    let q: Vec<DVec2> = (0..=5)
                        .map(|j| {
                            let t = h * f64::from(j) / 5.0;
                            l[i] + d * t + o * t * t * 0.9 / shade.max(0.05) * 0.3
                        })
                        .collect();
                    self.cut(&q, FINE, &|p| free(p) && (s.f)(p) < 0.003);
                }
            }
        }
        self.front = front;
        self.front.push(s);
    }

    /// Fine strokes on the part drawn last.
    fn on(&mut self, strokes: &[&[Pt]]) {
        let mut front = std::mem::take(&mut self.front);
        let last = front
            .pop()
            .unwrap_or_else(|| oval([0.0, 0.0], [9.0, 9.0], 0.0));
        for s in strokes {
            self.cut(&even(&curve(s), 0.015), FINE, &|p| {
                front.iter().all(|s| (s.f)(p) > 0.004) && (last.f)(p) < 0.0
            });
        }
        front.push(last);
        self.front = front;
    }

    /// Lines beside or behind the parts.
    fn free(&mut self, strokes: &[&[Pt]], half: f64) {
        let front = std::mem::take(&mut self.front);
        for s in strokes {
            self.cut(&even(&curve(s), 0.015), half, &|p| {
                front.iter().all(|s| (s.f)(p) > 0.004)
            });
        }
        self.front = front;
    }

    fn star(&mut self, at: &[Pt], r: f64) {
        self.stars.extend(at.iter().map(|p| (DVec2::from(*p), r)));
    }

    /// Feathers in a fan: roots along `root`, tips along `tip`, front one first.
    fn feathers(&mut self, root: [Pt; 2], tip: &[Pt], n: usize, w: f64) {
        let t = curve(tip);
        for i in 0..n {
            let u = i as f64 / (n - 1) as f64;
            let a = DVec2::from(root[0]).lerp(DVec2::from(root[1]), u);
            let b = t[((t.len() - 1) as f64 * u).round() as usize];
            let bow = (b - a).perp() * 0.06;
            let p = |s: f64| {
                let q = a.lerp(b, s) + bow * (PI * s).sin();
                [q.x, q.y]
            };
            self.part(
                chain(&[
                    [p(0.0)[0], p(0.0)[1], w * 0.55],
                    [p(0.5)[0], p(0.5)[1], w],
                    [p(0.88)[0], p(0.88)[1], w * 0.85],
                    [p(1.0)[0], p(1.0)[1], w * 0.35],
                ]),
                Edge::Plain,
                0.0,
            );
            self.on(&[&[p(0.1), p(0.5), p(0.97)]]);
        }
    }

    /// Locks of wool all over the part drawn last.
    fn wool(&mut self, pitch: f64) {
        let Some(s) = self.front.last() else { return };
        let (lo, hi) = (s.lo, s.hi);
        let mut curls = Vec::new();
        let (nx, ny) = (
            ((hi.x - lo.x) / pitch) as i32,
            ((hi.y - lo.y) / (pitch * 0.8)) as i32,
        );
        for j in 0..=ny {
            for i in 0..=nx {
                let r = |a: f64| {
                    ((f64::from(i) * 12.9 + f64::from(j) * 78.2 + a).sin() * 43758.5)
                        .rem_euclid(1.0)
                };
                let c = lo
                    + v2(
                        (f64::from(i) + 0.5 * f64::from(j % 2) + 0.3 * r(1.0)) * pitch,
                        (f64::from(j) + 0.3 * r(2.0)) * pitch * 0.8,
                    );
                if (s.f)(c) < -pitch * 0.45 {
                    let (q, turn) = (pitch * (0.34 + 0.10 * r(3.0)), r(4.0) * 1.6 + 2.4);
                    curls.push(
                        (0..=9)
                            .map(|k| {
                                let t = f64::from(k) / 9.0;
                                let a = turn + t * 5.2;
                                [
                                    c.x + q * (1.0 - 0.6 * t) * a.cos(),
                                    c.y + q * (1.0 - 0.6 * t) * a.sin(),
                                ]
                            })
                            .collect::<Vec<Pt>>(),
                    );
                }
            }
        }
        self.on(&curls.iter().map(|c| &c[..]).collect::<Vec<_>>());
    }
}

/// The same line with points at even steps.
fn even(l: &[DVec2], step: f64) -> Vec<DVec2> {
    let mut v = vec![l[0]];
    let mut left = step;
    for w in l.windows(2) {
        let d = w[0].distance(w[1]);
        let mut t = left;
        while t <= d {
            v.push(w[0].lerp(w[1], t / d));
            t += step;
        }
        left = t - d;
    }
    if v.len() < 5 { l.to_vec() } else { v }
}

/// Arm from shoulder over elbow to hand; the fingers go on past the hand, bent by `curl` degrees.
fn arm(s: Pt, e: Pt, h: Pt, curl: f64) -> Solid {
    let (sv, ev, hv) = (DVec2::from(s), DVec2::from(e), DVec2::from(h));
    let (u, l) = ((ev - sv).normalize(), (hv - ev).normalize());
    let m = |a: DVec2, b: DVec2, t: f64, r: f64| {
        let p = a.lerp(b, t);
        [p.x, p.y, r]
    };
    let mut v = vec![
        chain(&[
            m(sv, ev, 0.0, 0.080),
            m(sv, ev, 0.45, 0.074),
            m(sv, ev, 1.0, 0.050),
        ]),
        chain(&[
            m(ev, hv, 0.0, 0.050),
            m(ev, hv, 0.28, 0.058),
            m(ev, hv, 1.0, 0.031),
        ]),
    ];
    let _ = u;
    let palm = hv + l * 0.045;
    v.push(oval(
        [palm.x, palm.y],
        [0.055, 0.040],
        l.y.atan2(l.x).to_degrees(),
    ));
    let (sn, cs) = curl.to_radians().sin_cos();
    let bent = v2(l.x * cs - l.y * sn, l.x * sn + l.y * cs);
    for i in 0..4 {
        let a = palm + l * 0.035 + l.perp() * (f64::from(i) - 1.5) * 0.021;
        let b = a + l * 0.030;
        let c = b + bent * (0.055 - 0.006 * (f64::from(i) - 1.5).abs());
        v.push(chain(&[
            [a.x, a.y, 0.013],
            [b.x, b.y, 0.012],
            [c.x, c.y, 0.009],
        ]));
    }
    let a = palm - l * 0.02 + l.perp() * 0.035 * curl.signum();
    let b = a + (l + l.perp() * 0.7 * curl.signum()) * 0.05;
    v.push(chain(&[[a.x, a.y, 0.014], [b.x, b.y, 0.010]]));
    union(v, 0.012)
}

/// Leg from hip over knee to heel, with the toes at `t`.
fn leg(h: Pt, k: Pt, f: Pt, t: Pt) -> Solid {
    let (hv, kv, fv) = (DVec2::from(h), DVec2::from(k), DVec2::from(f));
    // the calf bulges away from the way the knee points
    let back = -((kv - hv).normalize() - (fv - kv).normalize());
    let side = if back.length() > 0.12 {
        back.normalize()
    } else {
        v2(if t[0] > f[0] { -1.0 } else { 1.0 }, 0.0)
    };
    let m = |a: DVec2, b: DVec2, t: f64, r: f64, o: DVec2| {
        let p = a.lerp(b, t) + o;
        [p.x, p.y, r]
    };
    let z = DVec2::ZERO;
    union(
        vec![
            chain(&[
                m(hv, kv, 0.0, 0.125, z),
                m(hv, kv, 0.4, 0.112, z),
                m(hv, kv, 1.0, 0.066, z),
            ]),
            chain(&[
                m(kv, fv, 0.0, 0.064, z),
                m(kv, fv, 0.32, 0.074, side * 0.018),
                m(kv, fv, 0.75, 0.044, z),
                m(kv, fv, 1.0, 0.038, z),
            ]),
            chain(&[
                [f[0], f[1], 0.045],
                [(f[0] + t[0]) * 0.5, (f[1] + t[1]) * 0.5, 0.040],
                [t[0], t[1], 0.024],
            ]),
        ],
        0.02,
    )
}

/// Trunk from the neck over the ribs to the hips.
fn trunk(neck: Pt, ribs: Pt, waist: Pt, hips: Pt, wide: f64) -> Solid {
    let d = (DVec2::from(neck) - DVec2::from(ribs)).normalize().perp() * 0.15 * wide;
    let c = DVec2::from(ribs).lerp(DVec2::from(neck), 0.52);
    union(
        vec![
            chain(&[
                [ribs[0], ribs[1], 0.185 * wide],
                [waist[0], waist[1], 0.140 * wide],
                [hips[0], hips[1], 0.165 * wide],
            ]),
            chain(&[[c.x + d.x, c.y + d.y, 0.075], [c.x - d.x, c.y - d.y, 0.075]]),
            chain(&[[neck[0], neck[1], 0.055], [c.x, c.y, 0.075]]),
        ],
        0.05,
    )
}

/// Head seen from the side or in three quarters, looking along `look` degrees; eye, brow and mouth.
fn head(f: &mut Figure, c: Pt, look: f64, beard: bool) {
    let left = look.to_radians().cos() < 0.0;
    let tilt = if left { look - 180.0 } else { look };
    let (s, k) = tilt.to_radians().sin_cos();
    let m = if left { -1.0 } else { 1.0 };
    let p = |x: f64, y: f64| -> Pt { [c[0] + (m * x) * k - y * s, c[1] + (m * x) * s + y * k] };
    let r = |x: f64, y: f64, r: f64| {
        let q = p(x, y);
        [q[0], q[1], r]
    };
    // hair or cap of curls behind the face
    let mut face = vec![
        oval(p(-0.015, 0.03), [0.105, 0.115], 0.0),
        chain(&[r(0.03, -0.05, 0.070), r(0.055, -0.115, 0.034)]),
        chain(&[
            r(0.085, 0.045, 0.014),
            r(0.122, -0.012, 0.014),
            r(0.098, -0.022, 0.012),
        ]),
        chain(&[r(0.09, -0.052, 0.013), r(0.092, -0.075, 0.013)]),
    ];
    if beard {
        face.push(chain(&[
            r(-0.01, -0.08, 0.05),
            r(0.05, -0.14, 0.05),
            r(0.075, -0.20, 0.015),
        ]));
    }
    f.part(
        patch(&[
            p(0.075, 0.115),
            p(0.03, 0.165),
            p(-0.06, 0.160),
            p(-0.135, 0.09),
            p(-0.140, -0.02),
            p(-0.10, -0.10),
            p(-0.055, -0.06),
            p(-0.03, 0.02),
            p(-0.005, 0.075),
            p(0.045, 0.085),
        ]),
        Edge::Curls(0.055),
        0.0,
    );
    f.wool(0.060);
    f.part(union(face, 0.012), Edge::Plain, 0.030);
    f.on(&[
        &[p(0.050, 0.052), p(0.075, 0.062), p(0.098, 0.050)],
        &[
            p(0.060, 0.026),
            p(0.076, 0.038),
            p(0.096, 0.028),
            p(0.076, 0.018),
            p(0.060, 0.026),
        ],
        &[p(0.055, -0.060), p(0.078, -0.055), p(0.105, -0.062)],
        &[p(0.092, -0.015), p(0.102, -0.022)],
    ]);
    if beard {
        f.on(&[
            &[p(0.0, -0.06), p(0.02, -0.12), p(0.06, -0.18)],
            &[p(0.03, -0.08), p(0.05, -0.13), p(0.07, -0.18)],
            &[p(0.07, -0.08), p(0.07, -0.13), p(0.075, -0.19)],
        ]);
    }
}

/// Chest, ribs and belly on a trunk drawn last, `f` along and `s` across it.
fn muscles(f: &mut Figure, neck: Pt, hips: Pt, turn: f64) {
    let (a, b) = (DVec2::from(neck), DVec2::from(hips));
    let d = b - a;
    let n = d.normalize().perp();
    let p = |x: f64, y: f64| -> Pt {
        let q = a + d * y + n * (x + turn);
        [q.x, q.y]
    };
    f.on(&[
        &[
            p(-0.15, 0.24),
            p(-0.08, 0.36),
            p(0.0, 0.33),
            p(0.08, 0.36),
            p(0.15, 0.24),
        ],
        &[p(0.0, 0.14), p(0.004, 0.33), p(0.0, 0.62)],
        &[
            p(-0.09, 0.50),
            p(-0.05, 0.44),
            p(0.0, 0.42),
            p(0.05, 0.44),
            p(0.09, 0.50),
        ],
        &[p(-0.055, 0.58), p(0.0, 0.60), p(0.055, 0.58)],
        &[p(-0.05, 0.70), p(0.0, 0.72), p(0.05, 0.70)],
        &[p(-0.012, 0.785), p(0.0, 0.80), p(0.012, 0.785)],
        &[p(-0.12, 0.10), p(-0.05, 0.13), p(-0.01, 0.12)],
        &[p(0.12, 0.10), p(0.05, 0.13), p(0.01, 0.12)],
        &[
            p(-0.13, 0.84),
            p(-0.07, 0.94),
            p(0.0, 1.0),
            p(0.07, 0.94),
            p(0.13, 0.84),
        ],
    ]);
}

fn cancer() -> Figure {
    let mut f = Figure::default();
    // claws, open towards the head
    for e in [-1.0, 1.0] {
        let (a, b, c) = ([0.40, 0.30 * e], [0.52, 0.62 * e], [0.80, 0.86 * e]);
        f.part(
            union(
                vec![
                    chain(&[
                        [c[0] - 0.08, c[1] - 0.02 * e, 0.10],
                        [1.02, 0.95 * e, 0.125],
                        [1.28, 0.90 * e, 0.085],
                        [1.50, 0.72 * e, 0.012],
                    ]),
                    chain(&[
                        [1.02, 0.86 * e, 0.07],
                        [1.18, 0.74 * e, 0.055],
                        [1.40, 0.62 * e, 0.010],
                    ]),
                ],
                0.03,
            ),
            Edge::Plain,
            0.09,
        );
        f.on(&[
            &[[0.86, 0.90 * e], [1.04, 1.00 * e], [1.26, 0.95 * e]],
            &[[1.10, 0.84 * e], [1.22, 0.80 * e], [1.36, 0.71 * e]],
        ]);
        f.part(
            chain(&[
                [b[0], b[1], 0.075],
                [0.66, 0.78 * e, 0.095],
                [c[0], c[1], 0.075],
            ]),
            Edge::Plain,
            0.06,
        );
        f.part(
            chain(&[
                [a[0], a[1], 0.07],
                [0.44, 0.48 * e, 0.085],
                [b[0], b[1], 0.065],
            ]),
            Edge::Plain,
            0.06,
        );
    }
    // eyes on short stalks, feelers
    for e in [-1.0, 1.0] {
        f.part(
            oval([0.70, 0.13 * e], [0.060, 0.055], 0.0),
            Edge::Plain,
            0.03,
        );
        f.on(&[&[
            [0.70, 0.13 * e - 0.02],
            [0.725, 0.13 * e],
            [0.70, 0.13 * e + 0.02],
            [0.68, 0.13 * e],
            [0.70, 0.13 * e - 0.02],
        ]]);
        f.free(
            &[
                &[[0.72, 0.06 * e], [0.92, 0.12 * e], [1.10, 0.28 * e]],
                &[[0.72, 0.03 * e], [0.95, 0.05 * e], [1.18, 0.10 * e]],
            ],
            BOLD,
        );
    }
    f.part(
        union(
            vec![
                oval([0.0, 0.0], [0.62, 0.50], 0.0),
                oval([0.42, 0.0], [0.28, 0.32], 0.0),
            ],
            0.10,
        ),
        Edge::Curls(0.16),
        0.11,
    );
    f.on(&[
        &[
            [-0.08, 0.40],
            [-0.38, 0.26],
            [-0.50, 0.0],
            [-0.38, -0.26],
            [-0.08, -0.40],
        ],
        &[
            [0.06, 0.32],
            [-0.22, 0.24],
            [-0.34, 0.0],
            [-0.22, -0.24],
            [0.06, -0.32],
        ],
        &[
            [0.14, 0.20],
            [-0.08, 0.16],
            [-0.17, 0.0],
            [-0.08, -0.16],
            [0.14, -0.20],
        ],
        &[
            [0.40, 0.24],
            [0.30, 0.10],
            [0.36, 0.0],
            [0.30, -0.10],
            [0.40, -0.24],
        ],
        &[[0.52, 0.10], [0.47, 0.04], [0.52, 0.0]],
        &[[0.52, -0.10], [0.47, -0.04], [0.52, 0.0]],
    ]);
    // four pairs of legs, bent back
    for e in [-1.0, 1.0] {
        for i in 0..4 {
            let a = (100.0 + 21.0 * f64::from(i)).to_radians();
            let at = |r: f64, t: f64| {
                let b = a + t;
                [r * 1.12 * b.cos() - 0.02, r * b.sin() * e]
            };
            let (p, q, r, s) = (
                at(0.50, 0.0),
                at(0.80, -0.10),
                at(1.02, 0.02),
                at(1.26, 0.20),
            );
            f.part(
                chain(&[
                    [p[0], p[1], 0.058],
                    [q[0], q[1], 0.060],
                    [r[0], r[1], 0.040],
                    [s[0], s[1], 0.006],
                ]),
                Edge::Plain,
                0.05,
            );
        }
    }
    f.star(&[[0.0, 0.05], [-0.13, -0.08], [1.05, 0.90]], 0.16);
    f.star(&[[0.12, -0.03], [0.62, -0.62], [-0.5, 0.86]], 0.10);
    f
}

fn gemini() -> Figure {
    let mut f = Figure::default();
    // the lyre on the first twin's knee
    f.part(
        union(
            vec![
                chain(&[
                    [-0.20, -0.06, 0.05],
                    [-0.33, 0.16, 0.035],
                    [-0.26, 0.40, 0.030],
                    [-0.36, 0.52, 0.022],
                ]),
                chain(&[
                    [-0.10, -0.06, 0.05],
                    [0.06, 0.12, 0.035],
                    [0.04, 0.36, 0.030],
                    [0.14, 0.47, 0.022],
                ]),
                chain(&[[-0.30, 0.38, 0.022], [0.07, 0.34, 0.022]]),
                oval([-0.15, -0.09], [0.14, 0.09], 0.0),
            ],
            0.02,
        ),
        Edge::Plain,
        0.0,
    );
    let strings: Vec<Vec<Pt>> = (0..5)
        .map(|i| {
            let t = f64::from(i) * 0.045;
            vec![[-0.20 + t * 0.6, -0.02], [-0.22 + t * 1.2, 0.36]]
        })
        .collect();
    f.free(&strings.iter().map(|s| &s[..]).collect::<Vec<_>>(), FINE);
    f.part(
        arm([-0.12, 0.52], [-0.02, 0.20], [-0.12, 0.10], 40.0),
        Edge::Plain,
        0.05,
    );
    f.part(
        arm([-0.46, 0.52], [-0.72, 0.24], [-0.90, 0.50], -40.0),
        Edge::Plain,
        0.05,
    );
    // his arrow
    f.free(
        &[
            &[[-0.90, 0.20], [-0.91, 0.50], [-0.92, 0.95]],
            &[[-0.97, 0.84], [-0.92, 0.95], [-0.86, 0.85]],
            &[[-0.96, 0.18], [-0.90, 0.28], [-0.84, 0.18]],
        ],
        BOLD,
    );
    f.part(
        arm([0.56, 0.56], [0.80, 0.86], [0.62, 1.16], 50.0),
        Edge::Plain,
        0.05,
    );
    f.free(
        &[
            &[
                [0.66, 1.16],
                [0.40, 1.28],
                [0.20, 1.18],
                [0.16, 0.98],
                [0.26, 0.86],
            ],
            &[
                [0.66, 1.22],
                [0.40, 1.35],
                [0.13, 1.24],
                [0.09, 0.98],
                [0.26, 0.86],
            ],
        ],
        BOLD,
    );
    head(&mut f, [-0.24, 0.84], 10.0, false);
    head(&mut f, [0.24, 0.90], 172.0, false);
    // skirts over the knees, then the legs
    f.part(
        patch(&[
            [-0.46, 0.02],
            [-0.16, -0.12],
            [0.02, -0.04],
            [0.04, -0.34],
            [-0.04, -0.56],
            [-0.18, -0.50],
            [-0.32, -0.58],
            [-0.46, -0.50],
            [-0.66, -0.56],
            [-0.72, -0.30],
            [-0.62, -0.08],
        ]),
        Edge::Plain,
        0.10,
    );
    f.on(&[
        &[[-0.42, 0.0], [-0.52, -0.24], [-0.56, -0.54]],
        &[[-0.34, -0.04], [-0.38, -0.28], [-0.36, -0.55]],
        &[[-0.20, -0.10], [-0.24, -0.30], [-0.18, -0.50]],
        &[[-0.06, -0.10], [-0.08, -0.32], [-0.06, -0.52]],
        &[[-0.60, -0.10], [-0.64, -0.30], [-0.70, -0.44]],
    ]);
    f.part(
        patch(&[
            [0.10, 0.02],
            [0.44, 0.04],
            [0.70, -0.06],
            [0.84, -0.30],
            [0.78, -0.54],
            [0.60, -0.48],
            [0.44, -0.58],
            [0.26, -0.50],
            [0.08, -0.56],
            [0.02, -0.30],
        ]),
        Edge::Plain,
        0.10,
    );
    f.on(&[
        &[[0.18, 0.02], [0.14, -0.26], [0.16, -0.52]],
        &[[0.32, 0.03], [0.32, -0.24], [0.36, -0.52]],
        &[[0.46, 0.03], [0.54, -0.22], [0.54, -0.50]],
        &[[0.62, -0.02], [0.72, -0.26], [0.70, -0.50]],
    ]);
    for (h, k, a, t) in [
        (
            [-0.50, -0.24],
            [-0.62, -0.62],
            [-0.72, -1.14],
            [-0.94, -1.20],
        ),
        (
            [-0.18, -0.24],
            [-0.16, -0.62],
            [-0.22, -1.16],
            [-0.34, -1.26],
        ),
        ([0.20, -0.24], [0.16, -0.62], [0.16, -1.16], [0.04, -1.26]),
        ([0.60, -0.24], [0.62, -0.62], [0.48, -1.12], [0.62, -1.24]),
    ] {
        f.part(leg(h, k, a, t), Edge::Plain, 0.06);
        // laces of the sandals
        let laces: Vec<Vec<Pt>> = (0..4)
            .map(|i| {
                let y = a[1] + 0.05 + 0.075 * f64::from(i);
                let x = a[0] + (k[0] - a[0]) * (y - a[1]) / (k[1] - a[1]);
                let s = if i % 2 == 0 { 0.02 } else { -0.02 };
                vec![[x - 0.09, y + s], [x, y - s], [x + 0.09, y + s]]
            })
            .collect();
        f.on(&laces.iter().map(|s| &s[..]).collect::<Vec<_>>());
    }
    f.part(
        trunk(
            [-0.27, 0.72],
            [-0.30, 0.36],
            [-0.32, 0.12],
            [-0.32, -0.06],
            0.95,
        ),
        Edge::Plain,
        0.07,
    );
    muscles(&mut f, [-0.27, 0.72], [-0.32, -0.06], 0.0);
    f.part(
        trunk(
            [0.27, 0.76],
            [0.34, 0.40],
            [0.36, 0.14],
            [0.36, -0.04],
            0.95,
        ),
        Edge::Plain,
        0.07,
    );
    muscles(&mut f, [0.27, 0.76], [0.36, -0.04], 0.0);
    // cloak blown out behind the second
    f.part(
        patch(&[
            [0.50, 0.62],
            [0.74, 0.52],
            [0.94, 0.30],
            [1.22, 0.32],
            [1.42, 0.18],
            [1.30, 0.06],
            [1.34, -0.10],
            [1.10, -0.06],
            [0.90, -0.12],
            [0.70, 0.04],
            [0.52, 0.10],
        ]),
        Edge::Plain,
        0.10,
    );
    f.on(&[
        &[[0.60, 0.50], [0.82, 0.24], [1.10, 0.18], [1.36, 0.16]],
        &[[0.56, 0.36], [0.76, 0.12], [1.02, 0.04], [1.28, 0.0]],
        &[[0.70, 0.46], [0.90, 0.22], [1.12, 0.26]],
    ]);
    f.star(&[[-0.24, 0.88], [0.24, 0.94]], 0.24);
    f.star(
        &[
            [-0.72, -1.12],
            [0.60, -0.60],
            [0.36, 0.0],
            [-0.32, 0.0],
            [0.16, -1.14],
            [0.80, 0.86],
        ],
        0.13,
    );
    f
}

fn orion() -> Figure {
    let mut f = Figure::default();
    f.part(
        arm([-0.26, 0.46], [-0.62, 0.66], [-0.66, 1.06], 60.0),
        Edge::Plain,
        0.06,
    );
    // knotted club
    f.part(
        chain(&[
            [-0.80, 0.94, 0.030],
            [-0.66, 1.11, 0.036],
            [-0.44, 1.36, 0.062],
            [-0.20, 1.62, 0.095],
            [-0.10, 1.73, 0.075],
        ]),
        Edge::Curls(0.13),
        0.06,
    );
    f.on(&[
        &[[-0.52, 1.25], [-0.36, 1.44], [-0.18, 1.62]],
        &[[-0.36, 1.50], [-0.32, 1.46], [-0.30, 1.50]],
    ]);
    f.part(
        arm([0.26, 0.48], [0.52, 0.36], [0.72, 0.62], -70.0),
        Edge::Plain,
        0.06,
    );
    head(&mut f, [0.0, 0.84], 168.0, true);
    // pelt of the lion over the outstretched arm: head on top, paws and tail below
    f.part(
        union(
            vec![
                oval([0.80, 0.80], [0.15, 0.13], 20.0),
                oval([0.93, 0.74], [0.075, 0.055], -10.0),
                oval([0.72, 0.93], [0.045, 0.045], 0.0),
            ],
            0.03,
        ),
        Edge::Fur(0.05),
        0.05,
    );
    f.on(&[
        &[
            [0.80, 0.84],
            [0.84, 0.86],
            [0.88, 0.83],
            [0.84, 0.81],
            [0.80, 0.84],
        ],
        &[[0.90, 0.71], [0.94, 0.69], [0.99, 0.72]],
        &[[0.96, 0.78], [0.99, 0.75]],
    ]);
    f.part(
        patch(&[
            [0.60, 0.66],
            [0.78, 0.68],
            [0.98, 0.58],
            [1.06, 0.20],
            [1.02, -0.20],
            [1.10, -0.50],
            [1.02, -0.62],
            [0.92, -0.40],
            [0.82, -0.22],
            [0.70, -0.44],
            [0.62, -0.36],
            [0.64, 0.0],
            [0.56, 0.30],
        ]),
        Edge::Fur(0.085),
        0.10,
    );
    let mut hair = Vec::new();
    for j in 0..9 {
        for i in 0..4 {
            let (x, y) = (
                0.68 + 0.095 * f64::from(i) + 0.04 * f64::from(j % 2),
                0.52 - 0.105 * f64::from(j),
            );
            hair.push(vec![[x, y], [x + 0.025, y - 0.05], [x + 0.005, y - 0.11]]);
        }
    }
    f.on(&hair.iter().map(|s| &s[..]).collect::<Vec<_>>());
    f.free(
        &[
            &[[1.06, -0.55], [1.14, -0.80], [1.06, -1.02], [1.16, -1.16]],
            &[[1.10, -0.55], [1.19, -0.80], [1.11, -1.02], [1.21, -1.14]],
        ],
        BOLD,
    );
    // belt and sword over the tunic
    f.part(
        chain(&[
            [-0.24, 0.02, 0.040],
            [0.0, -0.03, 0.040],
            [0.23, 0.03, 0.040],
        ]),
        Edge::Plain,
        0.0,
    );
    f.part(
        union(
            vec![
                chain(&[
                    [0.10, -0.08, 0.034],
                    [0.22, -0.40, 0.034],
                    [0.34, -0.74, 0.016],
                ]),
                chain(&[[0.02, -0.06, 0.018], [0.18, -0.01, 0.018]]),
                chain(&[[0.10, -0.05, 0.02], [0.05, 0.10, 0.026]]),
            ],
            0.01,
        ),
        Edge::Plain,
        0.03,
    );
    f.part(
        patch(&[
            [-0.22, -0.02],
            [0.0, -0.06],
            [0.22, 0.0],
            [0.34, -0.30],
            [0.38, -0.58],
            [0.26, -0.54],
            [0.16, -0.64],
            [0.04, -0.56],
            [-0.08, -0.64],
            [-0.20, -0.56],
            [-0.34, -0.60],
            [-0.32, -0.30],
        ]),
        Edge::Plain,
        0.10,
    );
    f.on(&[
        &[[-0.17, -0.06], [-0.22, -0.30], [-0.22, -0.56]],
        &[[-0.08, -0.08], [-0.10, -0.34], [-0.07, -0.62]],
        &[[0.02, -0.08], [0.04, -0.34], [0.05, -0.56]],
        &[[0.13, -0.06], [0.18, -0.34], [0.17, -0.62]],
        &[[0.20, -0.04], [0.28, -0.32], [0.29, -0.54]],
    ]);
    f.part(
        trunk([0.0, 0.70], [0.0, 0.38], [0.0, 0.14], [0.0, 0.0], 1.12),
        Edge::Plain,
        0.09,
    );
    muscles(&mut f, [0.0, 0.70], [0.0, 0.0], 0.0);
    f.on(&[
        &[[0.20, 0.56], [0.02, 0.30], [-0.18, 0.04]],
        &[[0.24, 0.52], [0.06, 0.26], [-0.14, 0.02]],
    ]);
    f.part(
        leg(
            [-0.14, -0.30],
            [-0.20, -0.80],
            [-0.16, -1.36],
            [-0.36, -1.44],
        ),
        Edge::Plain,
        0.07,
    );
    f.on(&[
        &[[-0.28, -0.98], [-0.18, -1.02], [-0.08, -0.98]],
        &[[-0.27, -1.03], [-0.18, -1.07], [-0.08, -1.03]],
        &[[-0.24, -1.28], [-0.16, -1.31], [-0.10, -1.28]],
        &[[-0.18, -1.06], [-0.17, -1.28]],
    ]);
    f.part(
        leg([0.16, -0.30], [0.40, -0.74], [0.62, -1.20], [0.50, -1.36]),
        Edge::Plain,
        0.07,
    );
    f.on(&[
        &[[0.40, -0.90], [0.50, -0.90], [0.60, -0.84]],
        &[[0.42, -0.95], [0.52, -0.95], [0.62, -0.89]],
        &[[0.54, -1.14], [0.60, -1.13], [0.66, -1.10]],
    ]);
    f.star(&[[-0.22, 0.52], [0.56, -1.12]], 0.30);
    f.star(
        &[
            [0.26, 0.52],
            [-0.18, -1.30],
            [-0.16, 0.0],
            [0.0, -0.03],
            [0.16, 0.01],
        ],
        0.20,
    );
    f.star(
        &[
            [0.20, -0.34],
            [0.25, -0.48],
            [0.0, 0.90],
            [0.98, 0.10],
            [1.02, -0.20],
            [0.92, 0.42],
            [-0.66, 1.06],
        ],
        0.11,
    );
    f
}

/// Banks of cloud that hide where a creature ends.
fn clouds(f: &mut Figure, at: &[[f64; 3]]) {
    for c in at {
        f.part(
            oval([c[0], c[1]], [c[2], c[2] * 0.86], 0.0),
            Edge::Curls(c[2] * 0.95),
            0.0,
        );
        let r = c[2];
        f.on(&[
            &[
                [c[0] - 0.45 * r, c[1] - 0.2 * r],
                [c[0] - 0.1 * r, c[1] - 0.5 * r],
                [c[0] + 0.4 * r, c[1] - 0.3 * r],
            ],
            &[
                [c[0] - 0.2 * r, c[1] + 0.25 * r],
                [c[0] + 0.15 * r, c[1] + 0.05 * r],
                [c[0] + 0.5 * r, c[1] + 0.2 * r],
            ],
        ]);
    }
}

fn taurus() -> Figure {
    let mut f = Figure::default();
    // horns, ears, brow locks, face
    f.part(
        chain(&[
            [0.30, 0.34, 0.075],
            [0.22, 0.62, 0.066],
            [0.42, 0.86, 0.045],
            [0.66, 0.92, 0.008],
        ]),
        Edge::Plain,
        0.05,
    );
    f.part(
        chain(&[
            [0.62, 0.22, 0.075],
            [0.90, 0.28, 0.066],
            [1.06, 0.50, 0.045],
            [1.04, 0.74, 0.008],
        ]),
        Edge::Plain,
        0.05,
    );
    f.part(
        oval([0.46, 0.32], [0.20, 0.11], -24.0),
        Edge::Curls(0.085),
        0.0,
    );
    f.wool(0.075);
    f.part(
        chain(&[
            [0.22, 0.24, 0.05],
            [0.06, 0.28, 0.065],
            [-0.08, 0.20, 0.010],
        ]),
        Edge::Plain,
        0.05,
    );
    f.part(
        chain(&[
            [0.68, 0.08, 0.05],
            [0.84, 0.06, 0.060],
            [0.96, -0.06, 0.010],
        ]),
        Edge::Plain,
        0.05,
    );
    f.part(
        union(
            vec![
                oval([0.44, 0.17], [0.235, 0.185], -24.0),
                chain(&[
                    [0.42, 0.14, 0.18],
                    [0.35, -0.12, 0.125],
                    [0.29, -0.30, 0.118],
                ]),
            ],
            0.05,
        ),
        Edge::Plain,
        0.09,
    );
    f.on(&[
        &[
            [0.24, 0.14],
            [0.29, 0.18],
            [0.35, 0.14],
            [0.29, 0.11],
            [0.24, 0.14],
        ],
        &[
            [0.52, 0.04],
            [0.57, 0.08],
            [0.62, 0.03],
            [0.56, 0.0],
            [0.52, 0.04],
        ],
        &[[0.22, 0.20], [0.30, 0.235], [0.38, 0.17]],
        &[[0.49, 0.12], [0.58, 0.135], [0.66, 0.07]],
        &[[0.38, 0.10], [0.32, -0.06], [0.24, -0.20]],
        &[[0.48, 0.05], [0.44, -0.12], [0.40, -0.24]],
        &[[0.21, -0.27], [0.24, -0.24], [0.27, -0.28], [0.24, -0.31]],
        &[[0.35, -0.31], [0.38, -0.28], [0.41, -0.32], [0.37, -0.35]],
        &[[0.20, -0.34], [0.29, -0.385], [0.38, -0.38]],
    ]);
    // dewlap and neck with heavy folds
    f.part(
        patch(&[
            [0.20, 0.42],
            [-0.06, 0.52],
            [-0.34, 0.46],
            [-0.50, 0.14],
            [-0.40, -0.24],
            [-0.14, -0.46],
            [0.10, -0.50],
            [0.28, -0.40],
            [0.30, -0.10],
            [0.34, 0.20],
        ]),
        Edge::Plain,
        0.12,
    );
    f.on(&[
        &[[0.04, 0.40], [-0.14, 0.10], [-0.06, -0.26], [0.12, -0.46]],
        &[[-0.10, 0.42], [-0.28, 0.10], [-0.20, -0.20], [-0.02, -0.44]],
        &[[0.14, 0.26], [0.02, 0.04], [0.08, -0.20], [0.20, -0.38]],
        &[[-0.26, 0.36], [-0.40, 0.10], [-0.32, -0.12]],
    ]);
    // forelegs, one tucked, one reaching
    f.part(
        union(
            vec![
                chain(&[
                    [-0.34, -0.10, 0.27],
                    [-0.36, -0.46, 0.17],
                    [-0.50, -0.80, 0.090],
                ]),
                chain(&[
                    [-0.50, -0.80, 0.085],
                    [-0.30, -0.92, 0.060],
                    [-0.02, -0.98, 0.050],
                ]),
                chain(&[[-0.02, -0.98, 0.055], [0.10, -1.06, 0.062]]),
            ],
            0.03,
        ),
        Edge::Plain,
        0.10,
    );
    f.on(&[
        &[[-0.22, -0.30], [-0.28, -0.52], [-0.42, -0.72]],
        &[[-0.46, -0.20], [-0.48, -0.44], [-0.54, -0.68]],
        &[[-0.56, -0.82], [-0.50, -0.74], [-0.43, -0.78]],
        &[[0.0, -0.93], [0.04, -1.02]],
        &[[0.09, -1.02], [0.13, -1.10]],
    ]);
    f.part(
        union(
            vec![
                chain(&[
                    [0.0, -0.34, 0.22],
                    [0.26, -0.54, 0.14],
                    [0.52, -0.60, 0.085],
                ]),
                chain(&[
                    [0.52, -0.60, 0.082],
                    [0.60, -0.86, 0.055],
                    [0.56, -1.10, 0.048],
                ]),
                chain(&[[0.56, -1.10, 0.052], [0.60, -1.22, 0.062]]),
            ],
            0.03,
        ),
        Edge::Plain,
        0.09,
    );
    f.on(&[
        &[[0.16, -0.40], [0.32, -0.50], [0.48, -0.53]],
        &[[0.46, -0.66], [0.52, -0.58], [0.60, -0.62]],
        &[[0.51, -1.12], [0.62, -1.12]],
        &[[0.60, -1.17], [0.60, -1.27]],
    ]);
    f.part(
        patch(&[
            [-0.20, 0.48],
            [-0.56, 0.54],
            [-0.92, 0.44],
            [-1.10, 0.10],
            [-0.98, -0.30],
            [-0.60, -0.46],
            [-0.20, -0.40],
            [0.0, 0.0],
        ]),
        Edge::Plain,
        0.12,
    );
    f.on(&[
        &[[-0.62, 0.44], [-0.74, 0.12], [-0.66, -0.24]],
        &[[-0.80, 0.36], [-0.88, 0.10], [-0.82, -0.16]],
        &[[-0.94, 0.26], [-0.99, 0.06], [-0.94, -0.10]],
    ]);
    f.star(&[[0.30, 0.15]], 0.32);
    f.star(&[[0.66, 0.92], [1.04, 0.74], [0.57, 0.04]], 0.20);
    f.star(
        &[
            [0.35, -0.08],
            [0.28, -0.24],
            [0.45, -0.10],
            [-0.52, 0.42],
            [-0.60, 0.47],
            [-0.55, 0.36],
            [-0.66, 0.40],
            [-0.60, 0.33],
            [-0.50, -0.80],
            [0.56, -0.62],
        ],
        0.10,
    );
    // the bull ends in cloud
    let mut g = Figure::default();
    clouds(
        &mut g,
        &[
            [-0.98, 0.40, 0.24],
            [-1.20, 0.10, 0.27],
            [-1.04, -0.26, 0.25],
            [-0.76, -0.50, 0.18],
            [-0.68, 0.60, 0.17],
        ],
    );
    behind(g, f)
}

/// `b` drawn behind `a`.
fn behind(mut a: Figure, b: Figure) -> Figure {
    let front = std::mem::take(&mut a.front);
    for l in b.lines {
        a.cut(&l.path, l.half, &|p| front.iter().all(|s| (s.f)(p) > 0.004));
    }
    a.stars.extend(
        b.stars
            .into_iter()
            .filter(|s| front.iter().all(|f| (f.f)(s.0) > 0.0)),
    );
    a.front = front;
    a.front.extend(b.front);
    a
}

fn aries() -> Figure {
    let mut f = Figure::default();
    // great curled horn with rings
    let spiral = |r: f64, t: f64| -> Pt {
        let a = 1.9 - t * 6.6;
        [-0.50 + r * a.cos(), 0.50 + r * a.sin()]
    };
    let horn: Vec<[f64; 3]> = (0..=14)
        .map(|i| {
            let t = f64::from(i) / 14.0;
            let p = spiral(0.27 * (1.0 - 0.74 * t), t);
            [p[0], p[1], 0.074 * (1.0 - 0.80 * t)]
        })
        .collect();
    f.part(chain(&horn), Edge::Plain, 0.04);
    let rings: Vec<Vec<Pt>> = (1..22)
        .map(|i| {
            let t = f64::from(i) / 24.0;
            let (r, w) = (0.27 * (1.0 - 0.74 * t), 0.066 * (1.0 - 0.80 * t));
            vec![spiral(r - w, t), spiral(r, t + 0.010), spiral(r + w, t)]
        })
        .collect();
    f.on(&rings.iter().map(|r| &r[..]).collect::<Vec<_>>());
    // face looks back over the shoulder
    f.part(
        union(
            vec![
                oval([-0.62, 0.56], [0.19, 0.16], 30.0),
                chain(&[
                    [-0.68, 0.54, 0.14],
                    [-0.90, 0.42, 0.095],
                    [-1.02, 0.33, 0.078],
                ]),
            ],
            0.04,
        ),
        Edge::Plain,
        0.07,
    );
    f.on(&[
        &[
            [-0.80, 0.55],
            [-0.76, 0.58],
            [-0.71, 0.55],
            [-0.76, 0.52],
            [-0.80, 0.55],
        ],
        &[[-0.83, 0.60], [-0.75, 0.63], [-0.68, 0.59]],
        &[[-1.07, 0.37], [-1.03, 0.36], [-1.03, 0.32]],
        &[[-1.06, 0.29], [-0.98, 0.31], [-0.92, 0.35]],
        &[[-0.90, 0.50], [-0.98, 0.42]],
    ]);
    // folded forelegs
    f.part(
        union(
            vec![
                chain(&[
                    [-0.56, -0.18, 0.17],
                    [-0.82, -0.34, 0.095],
                    [-1.06, -0.36, 0.070],
                ]),
                chain(&[
                    [-1.06, -0.36, 0.066],
                    [-0.90, -0.52, 0.048],
                    [-0.66, -0.56, 0.044],
                ]),
                chain(&[[-0.66, -0.56, 0.046], [-0.56, -0.59, 0.040]]),
            ],
            0.02,
        ),
        Edge::Plain,
        0.07,
    );
    f.on(&[
        &[[-1.10, -0.38], [-1.05, -0.32], [-0.99, -0.36]],
        &[[-0.65, -0.51], [-0.63, -0.60]],
    ]);
    f.part(
        union(
            vec![
                chain(&[
                    [-0.44, -0.30, 0.14],
                    [-0.66, -0.58, 0.080],
                    [-0.92, -0.70, 0.052],
                ]),
                chain(&[[-0.92, -0.70, 0.050], [-1.12, -0.72, 0.050]]),
            ],
            0.02,
        ),
        Edge::Plain,
        0.06,
    );
    // hind leg stretched out
    f.part(
        union(
            vec![
                chain(&[
                    [0.62, -0.16, 0.28],
                    [0.50, -0.42, 0.18],
                    [0.66, -0.58, 0.085],
                ]),
                chain(&[
                    [0.66, -0.58, 0.080],
                    [0.94, -0.52, 0.054],
                    [1.18, -0.56, 0.048],
                ]),
                chain(&[[1.18, -0.56, 0.050], [1.29, -0.60, 0.044]]),
            ],
            0.03,
        ),
        Edge::Curls(0.10),
        0.08,
    );
    f.on(&[
        &[[0.42, 0.04], [0.32, -0.20], [0.40, -0.44], [0.58, -0.52]],
        &[[1.19, -0.51], [1.21, -0.61]],
    ]);
    f.wool(0.120);
    f.part(
        patch(&[
            [-0.40, 0.46],
            [-0.18, 0.30],
            [0.16, 0.30],
            [0.56, 0.28],
            [0.84, 0.08],
            [0.88, -0.20],
            [0.66, -0.44],
            [0.20, -0.54],
            [-0.30, -0.52],
            [-0.62, -0.38],
            [-0.76, -0.08],
            [-0.74, 0.26],
            [-0.60, 0.46],
        ]),
        Edge::Curls(0.125),
        0.10,
    );
    f.wool(0.130);
    f.part(
        chain(&[
            [0.84, 0.10, 0.075],
            [1.0, 0.06, 0.095],
            [1.10, -0.12, 0.085],
            [1.08, -0.26, 0.03],
        ]),
        Edge::Curls(0.085),
        0.05,
    );
    f.wool(0.085);
    f.star(&[[-0.52, 0.76], [-0.76, 0.72]], 0.26);
    f.star(
        &[
            [-0.84, 0.60],
            [0.40, 0.20],
            [0.74, 0.02],
            [1.02, 0.0],
            [-0.90, -0.34],
        ],
        0.13,
    );
    f
}

/// A fish swimming to the left, a bow of cord about its tail.
fn fish(spiny: bool) -> Figure {
    let mut f = Figure::default();
    f.part(
        chain(&[[0.44, 0.06, 0.03], [0.50, 0.0, 0.055], [0.44, -0.06, 0.03]]),
        Edge::Plain,
        0.02,
    );
    f.part(
        patch(&[
            [0.50, 0.02],
            [0.60, 0.16],
            [0.74, 0.20],
            [0.72, 0.06],
            [0.58, 0.0],
        ]),
        Edge::Plain,
        0.04,
    );
    f.part(
        patch(&[
            [0.50, -0.02],
            [0.60, -0.16],
            [0.74, -0.20],
            [0.72, -0.06],
            [0.58, 0.0],
        ]),
        Edge::Plain,
        0.04,
    );
    // breast fin on the flank
    f.part(
        patch(&[
            [-0.26, -0.03],
            [-0.06, -0.02],
            [0.08, -0.11],
            [-0.02, -0.12],
            [-0.14, -0.13],
        ]),
        Edge::Plain,
        0.0,
    );
    f.on(&[
        &[[-0.24, -0.04], [0.04, -0.10]],
        &[[-0.22, -0.06], [-0.02, -0.11]],
        &[[-0.20, -0.08], [-0.10, -0.12]],
    ]);
    f.part(
        union(
            vec![chain(&[
                [-0.66, 0.0, 0.055],
                [-0.52, 0.0, 0.125],
                [-0.20, 0.01, 0.185],
                [0.16, 0.01, 0.130],
                [0.44, 0.0, 0.050],
            ])],
            0.02,
        ),
        Edge::Plain,
        0.05,
    );
    let mut marks: Vec<Vec<Pt>> = vec![
        vec![[-0.37, 0.20], [-0.31, 0.08], [-0.31, -0.08], [-0.38, -0.20]],
        vec![
            [-0.42, 0.20],
            [-0.365, 0.08],
            [-0.365, -0.06],
            [-0.42, -0.18],
        ],
        vec![[-0.72, -0.02], [-0.64, -0.035], [-0.57, -0.065]],
    ];
    let eye = |r: f64| -> Vec<Pt> {
        (0..=8)
            .map(|i| {
                let a = TAU * f64::from(i) / 8.0;
                [-0.54 + r * a.cos(), 0.045 + r * a.sin()]
            })
            .collect()
    };
    marks.push(eye(0.034));
    marks.push(eye(0.013));
    for j in -4..=4_i32 {
        for i in 0..11 {
            let x = -0.25 + 0.062 * f64::from(i) + 0.031 * f64::from(j.rem_euclid(2));
            let y = 0.040 * f64::from(j);
            marks.push(vec![
                [x - 0.018, y + 0.024],
                [x + 0.014, y + 0.012],
                [x + 0.014, y - 0.012],
                [x - 0.018, y - 0.024],
            ]);
        }
    }
    f.on(&marks.iter().map(|m| &m[..]).collect::<Vec<_>>());
    if spiny {
        f.part(
            patch(&[
                [-0.40, 0.12],
                [-0.34, 0.33],
                [-0.20, 0.27],
                [-0.14, 0.37],
                [-0.02, 0.27],
                [0.06, 0.33],
                [0.12, 0.20],
                [0.24, 0.20],
                [0.22, 0.08],
            ]),
            Edge::Plain,
            0.0,
        );
    } else {
        f.part(
            patch(&[
                [-0.30, 0.12],
                [-0.18, 0.29],
                [0.04, 0.27],
                [0.22, 0.16],
                [0.20, 0.06],
            ]),
            Edge::Plain,
            0.0,
        );
    }
    let rays: Vec<Vec<Pt>> = (0..8)
        .map(|i| {
            let x = -0.33 + 0.06 * f64::from(i);
            vec![[x, 0.12], [x + 0.05, 0.36]]
        })
        .collect();
    f.on(&rays.iter().map(|m| &m[..]).collect::<Vec<_>>());
    f.part(
        patch(&[[-0.18, -0.14], [-0.10, -0.28], [0.04, -0.27], [0.06, -0.12]]),
        Edge::Plain,
        0.0,
    );
    f.on(&[
        &[[-0.12, -0.12], [-0.08, -0.26]],
        &[[-0.05, -0.12], [-0.02, -0.26]],
        &[[0.01, -0.12], [0.03, -0.24]],
    ]);
    f.part(
        patch(&[[0.16, -0.10], [0.24, -0.20], [0.34, -0.17], [0.32, -0.05]]),
        Edge::Plain,
        0.0,
    );
    f.star(
        &[[-0.54, 0.045], [-0.10, 0.04], [0.20, 0.02], [0.50, 0.0]],
        0.13,
    );
    f
}

fn aquarius() -> Figure {
    let mut f = Figure::default();
    f.part(
        arm([0.24, 0.46], [0.56, 0.26], [0.66, 0.02], 50.0),
        Edge::Plain,
        0.06,
    );
    // urn under the arm, mouth down to the right
    f.part(
        union(
            vec![chain(&[[0.98, -0.26, 0.095], [1.02, -0.29, 0.095]])],
            0.01,
        ),
        Edge::Plain,
        0.03,
    );
    f.part(
        union(
            vec![chain(&[
                [0.40, 0.10, 0.075],
                [0.56, 0.0, 0.170],
                [0.74, -0.11, 0.165],
                [0.94, -0.23, 0.070],
            ])],
            0.02,
        ),
        Edge::Plain,
        0.08,
    );
    f.on(&[
        &[[0.60, 0.16], [0.52, 0.02], [0.46, -0.12]],
        &[[0.64, 0.14], [0.56, 0.0], [0.50, -0.14]],
        &[[0.84, -0.02], [0.76, -0.14], [0.70, -0.26]],
        &[[0.88, -0.05], [0.80, -0.17], [0.74, -0.28]],
        &[[0.66, 0.08], [0.72, -0.04], [0.68, -0.16]],
    ]);
    f.part(
        arm([-0.26, 0.50], [-0.62, 0.56], [-0.98, 0.46], -30.0),
        Edge::Plain,
        0.06,
    );
    head(&mut f, [0.02, 0.86], 8.0, false);
    // cloth from the outstretched hand over the back
    f.part(
        patch(&[
            [-1.06, 0.52],
            [-0.80, 0.42],
            [-0.56, 0.44],
            [-0.30, 0.34],
            [-0.22, 0.06],
            [-0.36, 0.08],
            [-0.52, 0.20],
            [-0.70, 0.12],
            [-0.82, 0.24],
            [-1.0, 0.14],
            [-1.20, 0.26],
            [-1.16, 0.42],
        ]),
        Edge::Plain,
        0.09,
    );
    f.on(&[
        &[[-1.0, 0.46], [-1.06, 0.30], [-1.10, 0.24]],
        &[[-0.88, 0.42], [-0.92, 0.28], [-0.96, 0.18]],
        &[[-0.72, 0.42], [-0.74, 0.28], [-0.72, 0.16]],
        &[[-0.52, 0.42], [-0.54, 0.32], [-0.50, 0.22]],
        &[[-0.36, 0.36], [-0.40, 0.22], [-0.34, 0.12]],
    ]);
    f.part(
        patch(&[
            [-0.20, 0.02],
            [0.08, -0.04],
            [0.26, 0.0],
            [0.56, -0.24],
            [0.62, -0.52],
            [0.44, -0.50],
            [0.30, -0.62],
            [0.10, -0.52],
            [-0.10, -0.66],
            [-0.34, -0.56],
            [-0.56, -0.62],
            [-0.50, -0.32],
        ]),
        Edge::Plain,
        0.11,
    );
    f.on(&[
        &[[-0.12, -0.02], [-0.30, -0.30], [-0.42, -0.58]],
        &[[-0.02, -0.04], [-0.14, -0.32], [-0.20, -0.60]],
        &[[0.08, -0.05], [0.04, -0.30], [0.02, -0.56]],
        &[[0.18, -0.03], [0.24, -0.28], [0.22, -0.56]],
        &[[0.28, -0.05], [0.42, -0.26], [0.44, -0.49]],
    ]);
    f.part(
        trunk(
            [0.0, 0.72],
            [-0.02, 0.38],
            [0.02, 0.14],
            [0.04, -0.02],
            1.05,
        ),
        Edge::Plain,
        0.08,
    );
    muscles(&mut f, [0.0, 0.72], [0.04, -0.02], 0.0);
    f.part(
        leg([0.24, -0.26], [0.52, -0.62], [0.40, -1.12], [0.62, -1.20]),
        Edge::Plain,
        0.07,
    );
    f.part(
        leg(
            [-0.22, -0.28],
            [-0.46, -0.76],
            [-0.92, -0.98],
            [-1.04, -1.12],
        ),
        Edge::Plain,
        0.07,
    );
    // the water: strands that swing together and break into curls
    let flow = |s: f64, t: f64| -> Pt {
        let y = -0.30 - 1.75 * t;
        [
            1.04 + (0.05 + 0.34 * t.sqrt()) * s + 0.20 * (t * 7.0 + 0.4 * s).sin() * t.sqrt()
                - 0.50 * t * t,
            y - 0.10 * s * t,
        ]
    };
    let mut water: Vec<Vec<Pt>> = (-3..=3_i32)
        .map(|i| {
            let s = f64::from(i) / 3.0;
            let end = 1.0 - 0.10 * f64::from(i.rem_euclid(3));
            (0..=22)
                .map(|j| flow(s, end * f64::from(j) / 22.0))
                .collect()
        })
        .collect();
    for (i, w) in water.iter_mut().enumerate() {
        let (p, r) = (w[w.len() - 1], 0.10);
        let e = if i % 2 == 0 { 1.0 } else { -1.0 };
        w.extend((1..=9).map(|k| {
            let t = f64::from(k) / 9.0;
            let a = t * 6.0;
            [
                p[0] + e * r * (1.0 - (1.0 - 0.6 * t) * a.cos()),
                p[1] - r * (1.0 - 0.6 * t) * a.sin(),
            ]
        }));
    }
    f.free(
        &water.iter().map(|w| &w[..]).collect::<Vec<_>>(),
        BOLD * 0.8,
    );
    f.star(&[[-0.26, 0.52], [0.24, 0.48], [0.74, -0.10]], 0.18);
    f.star(
        &[
            [0.66, 0.02],
            [0.52, -0.60],
            [1.10, -0.70],
            [0.95, -1.30],
            [1.15, -1.05],
            [-0.98, 0.46],
            [0.40, -1.12],
        ],
        0.11,
    );
    f
}

fn pegasus() -> Figure {
    let mut f = Figure::default();
    // the head hangs down, muzzle to the left; ears and jaw
    f.part(
        chain(&[
            [-0.16, -0.98, 0.050],
            [-0.10, -1.08, 0.045],
            [-0.04, -1.20, 0.006],
        ]),
        Edge::Plain,
        0.03,
    );
    f.part(
        union(
            vec![
                oval([-0.24, -0.80], [0.19, 0.16], 34.0),
                chain(&[
                    [-0.26, -0.82, 0.15],
                    [-0.52, -0.66, 0.098],
                    [-0.72, -0.54, 0.080],
                ]),
                oval([-0.74, -0.50], [0.075, 0.065], 0.0),
            ],
            0.04,
        ),
        Edge::Plain,
        0.07,
    );
    f.on(&[
        &[
            [-0.36, -0.88],
            [-0.32, -0.84],
            [-0.35, -0.80],
            [-0.40, -0.83],
            [-0.36, -0.88],
        ],
        &[[-0.42, -0.90], [-0.35, -0.92], [-0.28, -0.88]],
        &[[-0.77, -0.55], [-0.73, -0.56], [-0.72, -0.53]],
        &[[-0.80, -0.48], [-0.72, -0.48], [-0.64, -0.52]],
        &[[-0.30, -0.66], [-0.18, -0.68], [-0.10, -0.78]],
        &[[-0.62, -0.63], [-0.48, -0.74]],
        &[[-0.60, -0.56], [-0.44, -0.63], [-0.36, -0.70]],
    ]);
    // mane along the outside of the neck
    f.part(
        patch(&[
            [-0.12, -0.98],
            [0.06, -1.04],
            [0.26, -0.96],
            [0.44, -0.76],
            [0.54, -0.48],
            [0.50, -0.24],
            [0.38, -0.22],
            [0.36, -0.44],
            [0.22, -0.68],
            [0.04, -0.82],
            [-0.10, -0.86],
        ]),
        Edge::Curls(0.12),
        0.06,
    );
    f.wool(0.105);
    // wing: long quills over two rows of coverts
    f.part(
        chain(&[
            [0.18, 0.12, 0.09],
            [0.40, 0.34, 0.085],
            [0.72, 0.38, 0.070],
            [1.02, 0.28, 0.050],
            [1.40, 0.04, 0.012],
        ]),
        Edge::Plain,
        0.05,
    );
    f.feathers(
        [[0.24, 0.14], [1.10, 0.20]],
        &[[0.44, -0.08], [0.70, -0.06], [0.98, -0.04], [1.30, -0.02]],
        9,
        0.052,
    );
    f.feathers(
        [[0.28, 0.06], [1.16, 0.14]],
        &[[0.50, -0.30], [0.80, -0.34], [1.14, -0.24], [1.54, -0.06]],
        11,
        0.050,
    );
    f.feathers(
        [[0.32, 0.0], [1.20, 0.10]],
        &[[0.54, -0.52], [0.90, -0.64], [1.34, -0.48], [1.82, -0.10]],
        12,
        0.052,
    );
    // legs in the air
    f.part(
        union(
            vec![
                chain(&[
                    [-0.10, 0.34, 0.20],
                    [-0.44, 0.44, 0.115],
                    [-0.74, 0.40, 0.080],
                ]),
                chain(&[
                    [-0.74, 0.40, 0.078],
                    [-1.00, 0.62, 0.052],
                    [-1.20, 0.72, 0.046],
                ]),
                chain(&[[-1.20, 0.72, 0.050], [-1.31, 0.82, 0.070]]),
            ],
            0.03,
        ),
        Edge::Plain,
        0.08,
    );
    f.on(&[
        &[[-0.80, 0.42], [-0.74, 0.46], [-0.68, 0.42]],
        &[[-1.17, 0.77], [-1.24, 0.69]],
        &[[-0.22, 0.44], [-0.40, 0.48], [-0.60, 0.44]],
    ]);
    f.part(
        union(
            vec![
                chain(&[
                    [-0.10, 0.08, 0.19],
                    [-0.42, 0.06, 0.110],
                    [-0.70, 0.0, 0.078],
                ]),
                chain(&[
                    [-0.70, 0.0, 0.076],
                    [-0.96, 0.14, 0.050],
                    [-1.18, 0.16, 0.046],
                ]),
                chain(&[[-1.18, 0.16, 0.050], [-1.31, 0.22, 0.068]]),
            ],
            0.03,
        ),
        Edge::Plain,
        0.08,
    );
    f.on(&[
        &[[-0.76, 0.02], [-0.70, 0.06], [-0.64, 0.02]],
        &[[-1.17, 0.21], [-1.20, 0.12]],
    ]);
    f.part(
        patch(&[
            [-0.18, 0.34],
            [-0.12, 0.62],
            [0.12, 0.76],
            [0.42, 0.62],
            [0.50, 0.30],
            [0.46, -0.10],
            [0.42, -0.44],
            [0.24, -0.76],
            [-0.06, -0.88],
            [-0.18, -0.70],
            [0.0, -0.52],
            [0.06, -0.24],
            [-0.08, 0.04],
        ]),
        Edge::Plain,
        0.11,
    );
    f.on(&[
        &[[0.02, -0.66], [0.16, -0.36], [0.14, -0.06], [0.02, 0.18]],
        &[[0.16, -0.66], [0.28, -0.34], [0.26, 0.0]],
        &[[-0.08, 0.30], [0.08, 0.36], [0.24, 0.30]],
        &[[-0.04, 0.50], [0.10, 0.52], [0.24, 0.46]],
    ]);
    f.star(&[[-0.10, 0.44]], 0.36);
    f.star(&[[0.30, 0.04], [-0.72, -0.52], [0.14, -0.28]], 0.22);
    f.star(
        &[
            [-0.34, -0.84],
            [0.10, -0.60],
            [-1.0, 0.60],
            [-0.70, 0.02],
            [1.80, -0.10],
        ],
        0.13,
    );
    let mut g = Figure::default();
    clouds(
        &mut g,
        &[
            [0.02, 0.80, 0.24],
            [0.36, 0.82, 0.28],
            [0.70, 0.66, 0.25],
            [0.96, 0.46, 0.20],
            [0.56, 0.46, 0.17],
            [-0.16, 0.70, 0.15],
        ],
    );
    behind(f, g)
}

fn bee() -> Figure {
    let mut f = Figure::default();
    f.part(oval([-0.42, 0.0], [0.12, 0.13], 0.0), Edge::Plain, 0.0);
    f.part(
        union(
            vec![
                oval([-0.18, 0.0], [0.17, 0.16], 0.0),
                oval([0.26, 0.0], [0.34, 0.17], 0.0),
            ],
            0.02,
        ),
        Edge::Plain,
        0.08,
    );
    f.on(&[
        &[[0.06, 0.16], [0.10, 0.0], [0.06, -0.16]],
        &[[0.20, 0.18], [0.24, 0.0], [0.20, -0.18]],
        &[[0.34, 0.17], [0.38, 0.0], [0.34, -0.17]],
    ]);
    for e in [-1.0, 1.0] {
        f.part(
            patch(&[
                [-0.14, 0.10 * e],
                [0.02, 0.44 * e],
                [0.34, 0.66 * e],
                [0.56, 0.54 * e],
                [0.30, 0.24 * e],
            ]),
            Edge::Plain,
            0.0,
        );
        f.on(&[
            &[[-0.10, 0.12 * e], [0.20, 0.38 * e], [0.44, 0.56 * e]],
            &[[0.02, 0.18 * e], [0.24, 0.32 * e], [0.48, 0.46 * e]],
        ]);
        for (a, b) in [(-0.62, -0.28), (-0.40, -0.18), (0.10, 0.0)] {
            f.free(
                &[&[
                    [b, 0.12 * e],
                    [(a + b) * 0.5 - 0.05, 0.36 * e],
                    [a, 0.50 * e],
                ]],
                BOLD,
            );
        }
        f.free(
            &[&[[-0.50, 0.06 * e], [-0.68, 0.12 * e], [-0.76, 0.24 * e]]],
            BOLD,
        );
    }
    f
}

/// The zodiac over a hall `long` by `arc` metres.
pub fn winter_sky(long: f64, arc: f64) -> Chart {
    let mut c = Chart::default();
    let k = long / 75.4;
    let mut set = |f: Figure, at: Pt, size: f64, turn: f64| {
        let (s, t) = turn.to_radians().sin_cos();
        let put =
            |p: DVec2| (DVec2::from(at) + v2(p.x * t - p.y * s, p.x * s + p.y * t) * size) * k;
        c.lines.extend(f.lines.iter().map(|l| Line {
            path: l.path.iter().map(|p| put(*p)).collect(),
            half: l.half * k,
        }));
        c.stars
            .extend(f.stars.iter().map(|(p, r)| (put(*p), r * k)));
    };
    // places read off photographs; size is metres to a unit of the drawing
    set(cancer(), [32.9, 11.2], 3.2, 38.0);
    set(gemini(), [22.9, 7.2], 4.6, 8.0);
    set(orion(), [20.0, -6.8], 4.9, 0.0);
    set(taurus(), [10.5, -3.9], 4.6, 0.0);
    set(aries(), [-2.5, -5.0], 4.4, 6.0);
    set(fish(false), [-18.4, -4.2], 5.2, -26.0);
    set(fish(true), [-9.6, -4.9], 5.0, -112.0);
    set(aquarius(), [-30.6, -8.2], 5.0, 0.0);
    set(pegasus(), [-26.8, 9.3], 5.4, 0.0);
    set(bee(), [1.6, 0.4], 1.5, 24.0);
    // ribbon that ties the fishes, knotted below them
    let mut f = Figure::default();
    f.part(oval([-11.9, -10.0], [0.45, 0.36], 0.0), Edge::Plain, 0.1);
    for p in [
        vec![
            [-15.9, -5.6],
            [-14.9, -6.6],
            [-15.5, -7.6],
            [-14.2, -8.2],
            [-13.9, -9.5],
            [-12.9, -8.8],
            [-13.2, -7.7],
            [-14.0, -8.6],
            [-12.9, -9.8],
            [-12.0, -10.0],
        ],
        vec![
            [-10.7, -7.3],
            [-11.3, -8.2],
            [-10.3, -8.8],
            [-9.9, -9.9],
            [-11.0, -9.6],
            [-11.8, -10.0],
        ],
        vec![
            [-12.0, -10.2],
            [-12.6, -11.2],
            [-11.7, -12.0],
            [-12.2, -12.9],
        ],
        vec![
            [-10.9, -7.0],
            [-12.0, -6.7],
            [-11.9, -5.6],
            [-13.0, -5.6],
            [-13.3, -4.6],
        ],
    ] {
        f.part(
            chain(&p.iter().map(|q| [q[0], q[1], 0.17]).collect::<Vec<_>>()),
            Edge::Plain,
            0.0,
        );
    }
    f.star(&[[-11.9, -10.0]], 0.26);
    set(f, [0.0, 0.0], 1.0, 0.0);
    // the triangles over the ram
    let tri = |c: Pt, r: f64, t: f64| -> Vec<DVec2> {
        (0..=3)
            .flat_map(|i| {
                let p = |i: i32| {
                    let a = t + TAU * f64::from(i) / 3.0;
                    DVec2::from(c) + v2(a.cos() * 0.62, a.sin()) * r
                };
                (0..6).map(move |j| p(i).lerp(p(i + 1), f64::from(j) / 6.0))
            })
            .take(19)
            .collect()
    };
    for (c0, r, t) in [
        ([-2.6, 1.6], 2.3, 1.5),
        ([-2.6, 1.6], 1.8, 1.5),
        ([-0.4, 3.4], 1.0, 0.6),
    ] {
        let l = tri(c0, r, t);
        if r > 2.0 {
            c.stars.extend([0, 6, 12].map(|i| (l[i] * k, 0.18 * k)));
        }
        c.lines.push(Line {
            path: l.into_iter().map(|p| p * k).collect(),
            half: BOLD * k,
        });
    }

    // the ecliptic: a slanting band in lengths of gold and of bare sky
    let band = |p: &[Pt]| even(&curve(p), 0.25);
    let sun = band(&[
        [-38.6, -11.0],
        [-28.0, -10.7],
        [-18.0, -9.9],
        [-4.0, -7.6],
        [11.8, -2.2],
        [24.0, 5.0],
        [33.0, 11.8],
        [39.0, 16.4],
    ]);
    let beside = |l: &[DVec2], d: f64| -> Vec<DVec2> {
        (0..l.len())
            .map(|i| {
                l[i] + (l[(i + 1).min(l.len() - 1)] - l[i.saturating_sub(1)])
                    .normalize()
                    .perp()
                    * d
            })
            .collect()
    };
    for d in [-0.21, 0.21] {
        c.lines.push(Line {
            path: beside(&sun, d).into_iter().map(|p| p * k).collect(),
            half: BOLD * k,
        });
    }
    for (i, l) in sun.chunks(9).enumerate() {
        if i % 2 == 0 && l.len() > 3 {
            for d in [-0.14, -0.07, 0.0, 0.07, 0.14] {
                c.lines.push(Line {
                    path: beside(l, d).into_iter().map(|p| p * k).collect(),
                    half: FINE * k,
                });
            }
        }
    }
    // the equator, two fine lines
    let equator = band(&[
        [-38.6, -4.2],
        [-28.0, -7.6],
        [-19.5, -9.7],
        [-3.6, -11.2],
        [14.0, -10.3],
        [28.7, -7.0],
        [38.6, -3.2],
    ]);
    for d in [-0.13, 0.13] {
        c.lines.push(Line {
            path: beside(&equator, d).into_iter().map(|p| p * k).collect(),
            half: FINE * k,
        });
    }

    // field stars, thicker along the Milky Way
    let mut h: u32 = 1913;
    let mut roll = || {
        h ^= h << 13;
        h ^= h >> 17;
        h ^= h << 5;
        f64::from(h) / f64::from(u32::MAX)
    };
    let half = v2(long, arc) * 0.5;
    c.stars
        .retain(|s| s.0.x.abs() <= half.x && s.0.y.abs() <= half.y);
    while c.stars.len() < 2500 {
        let p = v2(roll() * 2.0 - 1.0, roll() * 2.0 - 1.0) * half;
        if roll() < 0.35 + 0.65 * milky_way(p / k) {
            c.stars.push((p, (0.030 + 0.085 * roll().powi(6)) * k));
        }
    }
    let inside = |p: &DVec2| p.x.abs() <= half.x && p.y.abs() <= half.y;
    c.lines.iter_mut().for_each(|l| l.path.retain(inside));
    c.lines
        .iter_mut()
        .for_each(|l| thin(&mut l.path, 0.004 * k, 0.6 * k));
    c.lines.retain(|l| l.path.len() > 1);
    c
}

/// Drop the points a line can do without: none moves it by more than `slack`,
/// and no stretch grows past `longest`, so it still bends with the vault.
fn thin(path: &mut Vec<DVec2>, slack: f64, longest: f64) {
    let mut kept = Vec::with_capacity(path.len());
    let mut i = 0;
    while i < path.len() {
        kept.push(path[i]);
        let mut j = i + 1;
        while j + 1 < path.len() {
            let (a, b) = (path[i], path[j + 1]);
            let along = (b - a).normalize_or_zero();
            if a.distance(b) > longest
                || path[i + 1..=j]
                    .iter()
                    .any(|p| (*p - a).perp_dot(along).abs() > slack)
            {
                break;
            }
            j += 1;
        }
        i = j;
    }
    *path = kept;
}

/// How thick the Milky Way lies at a place of the full size chart, 0 to 1.
pub fn milky_way(p: DVec2) -> f64 {
    // its middle runs from over the bull's back down past Orion
    let (a, b) = (v2(-7.0, 19.0), v2(36.0, -13.0));
    let d = (b - a).normalize();
    let q = p - a;
    let bend = 2.2 * (q.dot(d) * 0.11).sin();
    (-((q.dot(d.perp()) - bend) / 4.6).powi(2)).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_circle_is_one_line() {
        let l = contour(&|p| p.length() - 1.0, v2(-1.5, -1.5), v2(1.5, 1.5), 0.05);
        assert_eq!(l.len(), 1);
        assert!(l[0].iter().all(|p| (p.length() - 1.0).abs() < 0.01));
        assert!(l[0][0].distance(l[0][l[0].len() - 1]) < 1e-9);
    }

    #[test]
    fn thinning_keeps_corners_and_ends() {
        let mut l: Vec<DVec2> = (0..=20)
            .map(|i| v2(f64::from(i.min(10)), f64::from((i - 10).max(0))) * 0.1)
            .collect();
        thin(&mut l, 0.004, 5.0);
        assert_eq!(l, vec![v2(0.0, 0.0), v2(1.0, 0.0), v2(1.0, 1.0)]);
    }

    #[test]
    fn the_sky_has_its_stars_and_figures() {
        // about 2,500 (Metropolitan Transportation Authority)
        let c = winter_sky(75.4, 48.0);
        assert!(
            (c.stars.len() as f64 / 2500.0 - 1.0).abs() < 0.02,
            "{}",
            c.stars.len()
        );
        assert!(c.lines.len() > 2000);
        assert_eq!(c.lines, winter_sky(75.4, 48.0).lines);
        // every figure has fine engraving inside bold outlines
        assert!(c.lines.iter().any(|l| l.half < 0.03) && c.lines.iter().any(|l| l.half > 0.04));
        assert!(c.lines.iter().all(|l| {
            l.path
                .iter()
                .all(|p| p.x.abs() <= 37.7 && p.y.abs() <= 24.0)
        }));
    }

    #[test]
    fn figures_scale_with_the_hall() {
        let (a, b) = (winter_sky(75.4, 48.0), winter_sky(37.7, 24.0));
        assert_eq!(a.lines.len(), b.lines.len());
        assert!((a.lines[0].path[0] * 0.5).distance(b.lines[0].path[0]) < 1e-9);
    }
}
