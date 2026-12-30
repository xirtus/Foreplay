// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! One solved wave, kept as a table: how its cross-section looks at every age.
//!
//! The tank gives a surface that moves and cuts itself afresh every step. Here
//! each moment is laid over the same rungs (sea, crest, lip, trough, beach), so
//! any age between two moments can be read, and a curl that peels along the
//! coast is this one table read at a different age in every place.
//!
//! Lengths are in depths before the reef, times in sqrt(depth / gravity), and
//! `x` is counted from the crest line, which walks to the beach at [`Sheet::pace`].

use crate::tank::{Drop, Reef, Tank, curve, slopes};

/// Rungs across the wave.
pub const RUNGS: usize = 224;
/// Moments kept.
pub const AGES: usize = 96;
/// The rungs where the crest, the tip of the lip and the trough always lie.
pub const CREST: usize = 40;
pub const LIP: usize = 96;
pub const TROUGH: usize = 176;
/// How far the table reaches out to sea and to the beach.
pub const SEAWARD: f64 = 6.0;
pub const SHOREWARD: f64 = 5.0;

/// One place on the wave.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rung {
    pub x: f32,
    pub y: f32,
    /// Speed of the water itself over the ground.
    pub u: f32,
    pub v: f32,
    /// Where this water lay on the calm sea, counted from the same moving crest line at age 0.
    pub label: f32,
    /// How broken the water is here, 0 to 1.
    pub white: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Sheet {
    /// Age of the first and the last moment. At age 0 the face stands upright.
    pub from: f32,
    pub to: f32,
    /// Age at which the lip lands.
    pub lands: f32,
    /// Speed of the crest line towards the beach.
    pub pace: f32,
    pub rungs: Vec<Rung>,
}

/// How long the tube lives on after the lip has landed, before it is all foam.
const CLOSES: f64 = 3.6;

fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Places of the crest, the lip and the trough as indices into the surface.
fn marks(s: &[Drop]) -> [usize; 3] {
    let n = s.len();
    if n < 3 {
        return [0, n.saturating_sub(1), n.saturating_sub(1)];
    }
    let crest = (0..n).max_by(|&a, &b| s[a].y.total_cmp(&s[b].y)).unwrap_or(0);
    // the lip is where the surface points straight down: first place past the crest where x turns back,
    // or while nothing has turned over yet, the steepest place
    let mut lip = None;
    for i in crest + 1..n - 1 {
        if s[i + 1].x < s[i].x {
            lip = Some(i);
            break;
        }
    }
    let steep = |i: usize| (s[i + 1].y - s[i - 1].y) / (s[i + 1].x - s[i - 1].x).max(1e-9);
    let lip = lip.unwrap_or_else(|| (crest + 1..n - 1).min_by(|&a, &b| steep(a).total_cmp(&steep(b))).unwrap_or((crest + 1).min(n - 1)));
    // the lowest water in front of the wave, but no more than a few depths away
    let trough = (lip..n).filter(|&i| s[i].x < s[lip].x + 2.4).min_by(|&a, &b| s[a].y.total_cmp(&s[b].y)).unwrap_or(n - 1);
    [crest, lip, trough]
}

/// `n` rungs' places between arc lengths `a` and `b`, closer together towards the ends asked for.
fn spread(a: f64, b: f64, n: usize, near_a: f64, near_b: f64) -> impl Iterator<Item = f64> {
    (0..n).map(move |i| {
        let t = i as f64 / n as f64;
        // a cubic with slope 1 - near at each end
        let (p, q) = (1.0 - near_a, 1.0 - near_b);
        let s = p * t + (3.0 - 2.0 * p - q) * t * t + (p + q - 2.0) * t * t * t;
        a + (b - a) * s
    })
}

fn lay(s: &[Drop], shift: f64) -> Vec<Rung> {
    let t: Vec<f64> = {
        let mut t = vec![0.0; s.len()];
        for i in 1..s.len() {
            t[i] = t[i - 1] + (s[i].x - s[i - 1].x).hypot(s[i].y - s[i - 1].y);
        }
        t
    };
    let col = |f: fn(&Drop) -> f64| {
        let v: Vec<f64> = s.iter().map(f).collect();
        let d = slopes(&t, &v);
        (v, d)
    };
    let cols = [col(|d| d.x), col(|d| d.y), col(|d| d.u), col(|d| d.v), col(|d| d.label)];
    let [c, l, r] = marks(s);
    // the top and the bottom of a smooth curve lie between points
    let peak = |i: usize| {
        if i == 0 || i + 1 >= s.len() {
            return t[i];
        }
        let (a, b, c) = (s[i - 1].y, s[i].y, s[i + 1].y);
        let q = a - 2.0 * b + c;
        let o = if q.abs() > 1e-12 { (0.5 * (a - c) / q).clamp(-0.5, 0.5) } else { 0.0 };
        t[i] + o * (t[i + 1] - t[i - 1]) * 0.5
    };
    let edge = |x: f64| {
        let i = s.windows(2).position(|w| w[0].x <= x && w[1].x > x);
        i.map_or(if x < 0.0 { 0.0 } else { t[s.len() - 1] }, |i| t[i] + (t[i + 1] - t[i]) * (x - s[i].x) / (s[i + 1].x - s[i].x))
    };
    let (a, b) = (edge(shift - SEAWARD), edge(shift + SHOREWARD));
    let (tc, tl, tr) = (peak(c), t[l], peak(r));
    let at: Vec<f64> = spread(a, tc, CREST, 0.0, 0.75)
        .chain(spread(tc, tl, LIP - CREST, 0.0, 0.72))
        .chain(spread(tl, tr, TROUGH - LIP, 0.8, 0.1))
        .chain(spread(tr, b, RUNGS - 1 - TROUGH, 0.6, 0.0))
        .chain(std::iter::once(b))
        .collect();
    at.iter()
        .map(|&p| {
            let g = |k: usize| curve(&t, &cols[k].0, &cols[k].1, p);
            Rung { x: (g(0) - shift) as f32, y: g(1) as f32, u: g(2) as f32, v: g(3) as f32, label: (g(4) - shift) as f32, white: 0.0 }
        })
        .collect()
}

impl Sheet {
    /// Runs the tank and keeps what it does. `None` if this swell never throws its lip.
    #[must_use]
    pub fn solve(reef: Reef, fine: f64) -> Option<Self> {
        let mut tank = Tank::new(reef, fine);
        let mut film: Vec<(f64, Vec<Drop>)> = vec![(0.0, tank.skin.clone())];
        let mut upright = None;
        loop {
            tank.step();
            let (_, e) = tank.books();
            if !(e / tank.start.1 - 1.0).abs().lt(&0.05) || tank.time > 40.0 {
                return None;
            }
            if upright.is_none() && tank.lip().is_some() {
                upright = Some(tank.time);
            }
            film.push((tank.time, tank.skin.clone()));
            if tank.landed() {
                break;
            }
        }
        let upright = upright?;
        let lands = tank.time;
        // the crest line: a straight walk through where the crest was over the last while
        let from = (upright - 6.0).max(film[2].0);
        let crest = |s: &[Drop]| s[marks(s)[0]].x;
        let walk: Vec<(f64, f64)> = film.iter().filter(|f| f.0 > upright - 1.5).map(|f| (f.0, crest(&f.1))).collect();
        let n = walk.len() as f64;
        let (mt, mx) = (walk.iter().map(|w| w.0).sum::<f64>() / n, walk.iter().map(|w| w.1).sum::<f64>() / n);
        let pace = walk.iter().map(|w| (w.0 - mt) * (w.1 - mx)).sum::<f64>() / walk.iter().map(|w| (w.0 - mt).powi(2)).sum::<f64>();
        let line = |t: f64| mx + pace * (t - mt);
        let to = lands + CLOSES;
        let laid: Vec<(f64, Vec<Rung>)> = film
            .iter()
            .filter(|f| f.0 >= from - 0.2)
            .map(|f| (f.0, lay(&f.1, line(f.0))))
            .collect();
        let mut rungs = Vec::with_capacity(AGES * RUNGS);
        for a in 0..AGES {
            let t = from + (to - from) * a as f64 / (AGES - 1) as f64;
            // label: undo the walk since age 0, so that it stays put on the water
            let drift = (pace * (t - upright)) as f32;
            let row: Vec<Rung> = if t <= lands {
                let i = laid.partition_point(|l| l.0 <= t).clamp(1, laid.len() - 1);
                let (a, b) = (&laid[i - 1], &laid[i]);
                let f = ((t - a.0) / (b.0 - a.0)).clamp(0.0, 1.0) as f32;
                a.1.iter().zip(&b.1).map(|(p, q)| mix(p, q, f)).collect()
            } else {
                broken(&laid[laid.len() - 1].1, ((t - lands) / CLOSES) as f32)
            };
            rungs.extend(row.into_iter().map(|r| Rung { label: r.label + drift, ..r }));
        }
        let mut sheet = Self { from: (from - upright) as f32, to: (to - upright) as f32, lands: (lands - upright) as f32, pace: pace as f32, rungs };
        sheet.settle();
        Some(sheet)
    }

    /// Marks found on a curve jump by a point now and then; a light pass over the ages takes that out.
    fn settle(&mut self) {
        for _ in 0..2 {
            let old = self.rungs.clone();
            for a in 1..AGES - 1 {
                for r in 0..RUNGS {
                    let g = |a: usize| &old[a * RUNGS + r];
                    self.rungs[a * RUNGS + r] = mix(&mix(g(a - 1), g(a + 1), 0.5), g(a), 0.5);
                }
            }
        }
    }

    /// The wave at an age and a rung, both between whole numbers too.
    #[must_use]
    pub fn at(&self, age: f32, rung: f32) -> Rung {
        if self.rungs.len() < AGES * RUNGS {
            return Rung::default();
        }
        let (row0, row1, fa) = self.age_rows(age);
        Self::at_rows(row0, row1, fa, rung)
    }

    /// Pre-resolves the two age rows and interpolation weight for repeated rung queries at fixed `(x, t)`.
    #[inline]
    pub(crate) fn age_rows(&self, age: f32) -> (&[Rung], &[Rung], f32) {
        let span = self.to - self.from;
        let a = if age.is_finite() && span.is_finite() && span.abs() > 1e-12 {
            ((age - self.from) / span).clamp(0.0, 1.0) * (AGES - 1) as f32
        } else {
            0.0
        };
        let a0 = (a as usize).min(AGES - 2);
        let fa = a - a0 as f32;
        let r0 = &self.rungs[a0 * RUNGS..(a0 + 1) * RUNGS];
        let r1 = &self.rungs[(a0 + 1) * RUNGS..(a0 + 2) * RUNGS];
        (r0, r1, fa)
    }

    /// Interpolates all [`Rung`] fields from pre-resolved age rows.
    #[inline]
    pub(crate) fn at_rows(row0: &[Rung], row1: &[Rung], fa: f32, rung: f32) -> Rung {
        let r = if rung.is_finite() { rung.clamp(0.0, (RUNGS - 1) as f32) } else { 0.0 };
        let r0 = (r as usize).min(RUNGS - 2);
        let fr = r - r0 as f32;
        mix(&mix(&row0[r0], &row0[r0 + 1], fr), &mix(&row1[r0], &row1[r0 + 1], fr), fa)
    }

    /// Interpolates `(x, y)` only from pre-resolved age rows.
    #[inline]
    pub(crate) fn xy_at_rows(row0: &[Rung], row1: &[Rung], fa: f32, rung: f32) -> (f32, f32) {
        let r = if rung.is_finite() { rung.clamp(0.0, (RUNGS - 1) as f32) } else { 0.0 };
        let r0 = (r as usize).min(RUNGS - 2);
        let fr = r - r0 as f32;
        let p0 = row0[r0];
        let p1 = row0[r0 + 1];
        let q0 = row1[r0];
        let q1 = row1[r0 + 1];
        let x0 = p0.x + (p1.x - p0.x) * fr;
        let y0 = p0.y + (p1.y - p0.y) * fr;
        let x1 = q0.x + (q1.x - q0.x) * fr;
        let y1 = q0.y + (q1.y - q0.y) * fr;
        (x0 + (x1 - x0) * fa, y0 + (y1 - y0) * fa)
    }

    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = b"SWELL01\0".to_vec();
        for f in [self.from, self.to, self.lands, self.pace] {
            out.extend(f.to_le_bytes());
        }
        for r in &self.rungs {
            for f in [r.x, r.y, r.u, r.v, r.label, r.white] {
                out.extend(f.to_le_bytes());
            }
        }
        out
    }

    #[must_use]
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        let body = b.strip_prefix(b"SWELL01\0")?;
        let count = 4 + AGES * RUNGS * 6;
        if body.len() != count * 4 {
            return None;
        }
        let f: Vec<f32> = body.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if f.iter().any(|v| !v.is_finite()) || !(f[1] > f[0]) {
            return None;
        }
        let rungs = f[4..].chunks_exact(6).map(|c| Rung { x: c[0], y: c[1], u: c[2], v: c[3], label: c[4], white: c[5] }).collect();
        Some(Self { from: f[0], to: f[1], lands: f[2], pace: f[3], rungs })
    }

    /// The solved wave this crate ships: a hollow reef wave.
    ///
    /// # Panics
    /// Never: the table is part of the crate and a test reads it.
    #[must_use]
    pub fn hollow() -> Self {
        Self::from_bytes(include_bytes!("../assets/hollow.swell")).expect("the wave that ships with the crate")
    }
}

fn mix(a: &Rung, b: &Rung, t: f32) -> Rung {
    let m = |a: f32, b: f32| a + (b - a) * t;
    Rung { x: m(a.x, b.x), y: m(a.y, b.y), u: m(a.u, b.u), v: m(a.v, b.v), label: m(a.label, b.label), white: m(a.white, b.white) }
}

/// After the lip has landed the water is no potential flow any more. What a
/// broken wave does then is known well enough: the falling sheet keeps feeding
/// the trough, the tube shrinks towards its floor and is squeezed out, and the
/// crest sinks to a bore of about half the height that runs on.
fn broken(last: &[Rung], k: f32) -> Vec<Rung> {
    let k = f64::from(k);
    // the tube holds for a while, then pinches shut
    let shut = smooth(0.10, 0.85, k);
    let sink = smooth(0.05, 0.95, k);
    let xy = |i: usize| (f64::from(last[i].x), f64::from(last[i].y));
    let (floor, top) = (xy(TROUGH).1, xy(CREST).1);
    let high = (top - floor) * (1.0 - 0.42 * sink);
    let (crest, tip) = (CREST as f64, LIP as f64);
    // the bore's round front: a quarter of an ellipse from the crest down to the flat water
    let bore = |i: usize| {
        let a = ((i as f64 - crest) / (tip - crest)).clamp(0.0, 1.0) * std::f64::consts::FRAC_PI_2;
        (xy(CREST).0 + 0.25 * sink + (xy(LIP).0 - xy(CREST).0 + 0.22) * a.sin(), floor + high * a.cos().powf(0.8))
    };
    // the lip is through the surface as soon as it lands, and stays there
    let into = smooth(0.0, 0.12, k);
    let outside = |i: usize| {
        let (x, y) = xy(i);
        let (bx, by) = bore(i);
        let y = y - into * (xy(LIP).1 - floor) * smooth(tip - 14.0, tip, i as f64);
        (x + (bx - x) * sink, y + (by - y) * sink)
    };
    let foot = outside(LIP);
    let step = (foot.0 - xy(LIP).0, foot.1 - xy(LIP).1);
    let spot = (foot.0 - 0.10, floor + 0.03);
    last.iter()
        .enumerate()
        .map(|(i, r)| {
            let j = i as f64;
            let (x, y);
            let mut white;
            if i <= LIP {
                (x, y) = if i >= CREST { outside(i) } else {
                    let w = smooth(0.0, crest, j);
                    let c = bore(CREST);
                    (xy(i).0 + (c.0 - xy(CREST).0) * w * sink, xy(i).1 + (c.1 - top) * w * sink)
                };
                white = smooth(0.0, 0.10, k) * smooth(tip - 16.0, tip, j);
                white = white.max(smooth(0.15, 0.8, k) * smooth(crest * 0.8, crest * 1.3, j));
            } else {
                // the inside: roof, wall and floor close in on one spot just behind the foot of the lip
                let far = TROUGH as f64;
                let inside = 1.0 - smooth(far - 26.0, far + 6.0, j);
                let hang = 1.0 - smooth(tip, tip + 26.0, j);
                let (x0, y0) = (xy(i).0 + step.0 * hang, xy(i).1 + step.1 * hang);
                let s = shut * inside;
                x = x0 + (spot.0 - x0) * s + (foot.0 - xy(TROUGH).0).max(0.0) * sink * smooth(far - 26.0, far, j) * (1.0 - smooth(far, RUNGS as f64 - 1.0, j));
                y = y0 + (spot.1 - y0) * s;
                white = smooth(0.0, 0.08, k) * smooth(far - 34.0, far - 12.0, j) * (1.0 - smooth(far + 4.0, far + 20.0, j) * (1.0 - 0.6 * sink));
                white = white.max(smooth(0.25, 0.7, k) * inside);
            }
            Rung { x: x as f32, y: y as f32, white: white as f32, ..*r }
        })
        .collect()
}
