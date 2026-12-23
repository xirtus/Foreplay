// SPDX-License-Identifier: MPL-2.0
//! The line a railway follows: smooth in plan, gentle in height, leaning in its curves.

use crate::model::{facing, v};
use bevy_math::{Affine3A, Vec3};

/// Distance between stations in metres; a round line stretches it a little to close.
const PACE: f32 = 1.0;

/// Centre line at the top of the rails, one station per metre.
#[derive(Clone, Debug)]
pub struct Alignment {
    points: Vec<Vec3>,
    ahead: Vec<Vec3>,
    /// Lean to the left, radians.
    cant: Vec<f32>,
    pace: f32,
    /// The end is the beginning.
    round: bool,
}

/// How a line may be laid over land.
#[derive(Clone, Copy, Debug)]
pub struct Survey {
    /// Steepest rise, metres per metre. Main lines of the time kept to about 0.01.
    pub grade: f32,
    /// Stretch over which cuttings and banks even out the land.
    pub smooth_m: f32,
    /// Rail top above the formation it is laid on.
    pub above: f32,
    /// Speed the curves lean for, metres per second.
    pub speed: f32,
}

impl Default for Survey {
    fn default() -> Self {
        Self { grade: 0.010, smooth_m: 90.0, above: 0.74, speed: 25.0 }
    }
}

/// Work of bringing the line `up` metres above the land, or below it: a bank grows quickly until
/// a viaduct is cheaper, a cutting always costs more the deeper it gets.
#[must_use]
pub fn toil(up: f32) -> f32 {
    if up < 0.0 { up * up * 0.07 - up * 1.1 } else { (up + 0.05 * up * up).min(11.0 + 0.22 * (up - 8.0).max(0.0)) }
}

/// The cheapest heights for a line that would have to be at `want` to lie on the land.
fn cheapest(want: &[f32], s: &Survey) -> Vec<f32> {
    let n = want.len();
    // cheapest level at every twentieth metre, found from one end to the other: a step up or
    // down is a quarter of what the grade allows over that stretch
    const REACH: usize = 20;
    let m = (n - 1).div_ceil(REACH) + 1;
    let step = s.grade * REACH as f32 * PACE * 0.25;
    let (lo, hi) = want.iter().fold((f32::MAX, f32::MIN), |(l, h), &y| (l.min(y), h.max(y)));
    let rows = (((hi - lo) / step).ceil() as usize + 1).min(20_000);
    let near = |i: usize| want[(i * REACH).min(n - 1)];
    let mut sum: Vec<f32> = (0..rows).map(|r| toil(lo + r as f32 * step - near(0))).collect();
    let mut from = vec![0i8; rows * m];
    for i in 1..m {
        sum = (0..rows).map(|r| {
            let (best, k) = (-4i32..=4).filter_map(|k| { let q = r as i32 + k; (q >= 0 && q < rows as i32).then(|| (sum[q as usize] + 0.002 * k.abs() as f32, k)) }).fold((f32::MAX, 0), |a, b| if b.0 < a.0 { b } else { a });
            from[i * rows + r] = k as i8;
            best + toil(lo + r as f32 * step - near(i))
        }).collect();
    }
    let mut r = (0..rows).min_by(|&a, &b| sum[a].total_cmp(&sum[b])).unwrap_or(0);
    let mut mark = vec![0.0f32; m];
    for i in (0..m).rev() {
        mark[i] = lo + r as f32 * step;
        r = (r as i32 + i32::from(from[i * rows + r])) as usize;
    }
    let mut h: Vec<f32> = (0..n).map(|i| { let (a, f) = (i / REACH, (i % REACH) as f32 / REACH as f32); mark[a] + (mark[(a + 1).min(m - 1)] - mark[a]) * f }).collect();
    // two passes of a running mean round off its corners and steepen nothing
    let r = (s.smooth_m * 0.5 / PACE) as usize;
    for _ in 0..2 {
        let mut sum = vec![0.0f64; n + 1];
        for i in 0..n {
            sum[i + 1] = sum[i] + f64::from(h[i]);
        }
        h = (0..n).map(|i| {
            let k = r.min(i).min(n - 1 - i);
            ((sum[i + k + 1] - sum[i - k]) / (2 * k + 1) as f64) as f32
        }).collect();
    }
    h
}

impl Alignment {
    /// Through points already at rail height, for trains running at `speed`.
    ///
    /// # Panics
    /// With fewer than two points.
    #[must_use]
    pub fn through(keys: &[Vec3], speed: f32) -> Self {
        assert!(keys.len() >= 2, "a line needs two ends");
        let curve = foreplay_crumple::shape::Curve::new(&keys.iter().map(|p| p.to_array()).collect::<Vec<_>>());
        // the curve runs by its chords; walk it finely and put a mark every metre
        let fine = (curve.len() / 0.05).ceil() as usize;
        let mut points = vec![keys[0]];
        let (mut last, mut run) = (keys[0], 0.0f32);
        for i in 1..=fine {
            let p = Vec3::from(curve.at(curve.len() * i as f32 / fine as f32));
            let d = p.distance(last);
            let need = PACE * points.len() as f32 - run;
            if d >= need && d > 0.0 {
                points.push(last.lerp(p, need / d));
            }
            run += d;
            last = p;
        }
        if points.len() < 2 {
            points.push(last);
        }
        Self::of(points, speed, PACE, false)
    }

    /// A line that closes on itself, through points already at rail height; the first is not
    /// repeated at the end. Distances go on for ever: one lap is [`Alignment::len`].
    ///
    /// # Panics
    /// With fewer than three points.
    #[must_use]
    pub fn around(keys: &[Vec3], speed: f32) -> Self {
        assert!(keys.len() >= 3, "a round line needs three points");
        // walk past the seam at both ends, so that the curve knows how it goes on
        let (n, lead) = (keys.len(), 4.min(keys.len() - 1));
        let all: Vec<Vec3> = (0..n + 2 * lead + 1).map(|i| keys[(i + n - lead) % n]).collect();
        let curve = foreplay_crumple::shape::Curve::new(&all.iter().map(|p| p.to_array()).collect::<Vec<_>>());
        let fine = (curve.len() / 0.05).ceil() as usize;
        let at = |i: usize| Vec3::from(curve.at(curve.len() * i as f32 / fine as f32));
        let nearest = |k: Vec3, a: usize, b: usize| (a..b).min_by(|&i, &j| at(i).distance_squared(k).total_cmp(&at(j).distance_squared(k))).unwrap_or(a);
        let (a, b) = (nearest(keys[0], 0, fine / 2), nearest(keys[0], fine / 2, fine + 1));
        let mut walk: Vec<Vec3> = (a..=b).map(at).collect();
        *walk.last_mut().expect("a walk") = walk[0];
        let mut run = vec![0.0f32];
        for w in walk.windows(2) {
            run.push(run[run.len() - 1] + w[0].distance(w[1]));
        }
        let long = run[run.len() - 1];
        let count = (long / PACE).round().max(3.0) as usize;
        let pace = long / count as f32;
        let mut j = 0;
        let mut points: Vec<Vec3> = (0..count).map(|i| {
            let s = pace * i as f32;
            while run[j + 1] < s { j += 1; }
            walk[j].lerp(walk[j + 1], (s - run[j]) / (run[j + 1] - run[j]).max(1e-6))
        }).collect();
        points.push(points[0]);
        Self::of(points, speed, pace, true)
    }

    #[must_use]
    pub fn is_round(&self) -> bool {
        self.round
    }

    /// Straight ahead along `+z`, from `-back` to `front`.
    #[must_use]
    pub fn straight(back: f32, front: f32) -> Self {
        Self::through(&[v(0.0, 0.0, -back), v(0.0, 0.0, front)], 0.0)
    }

    /// Over land: the plan is given, `(x, z)`, and the height is the one that needs
    /// the least digging, filling and bridging within the survey's grade.
    #[must_use]
    pub fn over(plan: &[[f32; 2]], ground: impl Fn(f32, f32) -> f32, s: &Survey) -> Self {
        let flat = Self::through(&plan.iter().map(|p| v(p[0], 0.0, p[1])).collect::<Vec<_>>(), s.speed);
        let want: Vec<f32> = flat.points.iter().map(|p| ground(p.x, p.z) + s.above).collect();
        let h = cheapest(&want, s);
        Self::of(flat.points.iter().zip(&h).map(|(p, y)| v(p.x, *y, p.z)).collect(), s.speed, PACE, false)
    }

    /// The same for a line that closes on itself; the first point is not repeated.
    #[must_use]
    pub fn round_over(plan: &[[f32; 2]], ground: impl Fn(f32, f32) -> f32, s: &Survey) -> Self {
        let flat = Self::around(&plan.iter().map(|p| v(p[0], 0.0, p[1])).collect::<Vec<_>>(), s.speed);
        let n = flat.points.len() - 1;
        let want: Vec<f32> = flat.points[..n].iter().map(|p| ground(p.x, p.z) + s.above).collect();
        // three laps; the middle one has forgotten where the line was cut, and what little step is
        // left at its seam is spread over the lap
        let h = cheapest(&want.repeat(3), s);
        let left = h[2 * n] - h[n];
        let mut points: Vec<Vec3> = (0..n).map(|i| v(flat.points[i].x, h[n + i] - left * i as f32 / n as f32, flat.points[i].z)).collect();
        points.push(points[0]);
        Self::of(points, s.speed, flat.pace, true)
    }

    fn of(points: Vec<Vec3>, speed: f32, pace: f32, round: bool) -> Self {
        let n = points.len();
        // station `k` further on, round the seam or held at the end
        let step = |i: usize, k: i64| if round { (i as i64 + k).rem_euclid(n as i64 - 1) as usize } else { (i as i64 + k).clamp(0, n as i64 - 1) as usize };
        let ahead: Vec<Vec3> = (0..n).map(|i| (points[step(i, 1)] - points[step(i, -1)]).normalize_or(Vec3::Z)).collect();
        // lean, measured over a coach length so that it comes and goes gently; at most 150 mm
        let raw: Vec<f32> = (0..n).map(|i| {
            let k = if round { 8 } else { 8.min(i).min(n - 1 - i) };
            if k == 0 { return 0.0; }
            let (a, b) = (ahead[step(i, -(k as i64))], ahead[step(i, k as i64)]);
            let turn = (a.z * b.x - a.x * b.z).atan2(a.x * b.x + a.z * b.z);
            (speed * speed * turn / (2.0 * k as f32 * pace) / 9.81 * 0.7).clamp(-0.1, 0.1)
        }).collect();
        let cant = (0..n as i64).map(|i| {
            let near = (i - 12..=i + 12).filter(|j| round || (0..n as i64).contains(j));
            let (sum, count) = near.fold((0.0, 0.0f32), |(s, c), j| (s + raw[step(0, j)], c + 1.0));
            sum / count
        }).collect();
        Self { points, ahead, cant, pace, round }
    }

    #[must_use]
    pub fn len(&self) -> f32 {
        (self.points.len() - 1) as f32 * self.pace
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.len() < 2
    }

    /// Point on the line `s` metres along; past the ends it runs straight on.
    #[must_use]
    pub fn point(&self, s: f32) -> Vec3 {
        let n = self.points.len();
        let s = if self.round { s.rem_euclid(self.len()) } else { s };
        let t = s / self.pace;
        if t < 0.0 {
            return self.points[0] + self.ahead[0] * s;
        }
        if t >= (n - 1) as f32 {
            return self.points[n - 1] + self.ahead[n - 1] * (s - self.len());
        }
        let i = t as usize;
        let f = t - i as f32;
        // Hermite between stations keeps rails from showing corners
        let (a, b, da, db) = (self.points[i], self.points[i + 1], self.ahead[i] * self.pace, self.ahead[i + 1] * self.pace);
        let (f2, f3) = (f * f, f * f * f);
        a * (2.0 * f3 - 3.0 * f2 + 1.0) + da * (f3 - 2.0 * f2 + f) + b * (3.0 * f2 - 2.0 * f3) + db * (f3 - f2)
    }

    fn lean(&self, s: f32) -> f32 {
        let s = if self.round { s.rem_euclid(self.len()) } else { s };
        let t = (s / self.pace).clamp(0.0, (self.cant.len() - 1) as f32);
        let i = (t as usize).min(self.cant.len() - 2);
        self.cant[i] + (self.cant[i + 1] - self.cant[i]) * (t - i as f32)
    }

    /// Up from the track, leaning into the curve.
    #[must_use]
    pub fn up(&self, s: f32) -> Vec3 {
        let z = (self.point(s + 0.5) - self.point(s - 0.5)).normalize_or(Vec3::Z);
        let x = Vec3::Y.cross(z).normalize_or(Vec3::X);
        let (sn, c) = self.lean(s).sin_cos();
        z.cross(x) * c + x * sn
    }

    /// Frame on the line: `z` ahead, `y` up from the track, `x` left.
    #[must_use]
    pub fn at(&self, s: f32) -> Affine3A {
        self.chord(s, 0.5)
    }

    /// Frame of something carried at `s - half` and `s + half`, such as a bogie by its axles or a
    /// coach by its bogies.
    #[must_use]
    pub fn chord(&self, s: f32, half: f32) -> Affine3A {
        let (a, b) = (self.point(s - half), self.point(s + half));
        let up = (self.up(s - half) + self.up(s + half)).normalize_or(Vec3::Y);
        facing((a + b) * 0.5, b - a, up)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stations_are_a_metre_apart_and_curves_lean_inwards() {
        let r = 400.0f32;
        let keys: Vec<Vec3> = (0..20).map(|i| { let a = i as f32 * 0.05; v(r * (1.0 - a.cos()), 0.0, r * a.sin()) }).collect();
        let l = Alignment::through(&keys, 25.0);
        assert!((l.len() - r * 0.95).abs() < 1.5, "{}", l.len());
        for s in [50.0f32, 123.4, 300.0] {
            let p = l.point(s);
            assert!((p.distance(v(r, 0.0, 0.0)) - r).abs() < 0.01, "off the circle by {}", p.distance(v(r, 0.0, 0.0)) - r);
            // the middle of the curve lies to the left, +x
            assert!(l.up(s).x > 0.05, "{}", l.up(s));
        }
    }

    #[test]
    fn a_round_line_has_no_seam() {
        let keys: Vec<[f32; 2]> = (0..16).map(|i| { let a = i as f32 / 16.0 * std::f32::consts::TAU; [300.0 * a.sin(), 220.0 * a.cos()] }).collect();
        let hills = |x: f32, z: f32| 9.0 * (z * 0.02).sin() + 5.0 * (x * 0.03).cos();
        let l = Alignment::round_over(&keys, hills, &Survey { grade: 0.02, ..Survey::default() });
        let lap = l.len();
        assert!(l.is_round() && (1500.0..1750.0).contains(&lap), "{lap}");
        for s in [-12.5f32, -0.3, 0.0, 0.4, 7.0] {
            assert!(l.point(s).distance(l.point(s + lap)) < 1e-2);
        }
        for i in -30..30 {
            let s = i as f32 * 0.5;
            let (a, b, c) = (l.point(s - 0.5), l.point(s), l.point(s + 0.5));
            assert!((b - a).distance(c - b) < 0.012, "a corner at {s}: {}", (b - a).distance(c - b));
            assert!((b.y - a.y).abs() < 0.02 * 0.5 + 2e-3, "too steep at {s}");
            assert!(l.up(s).distance(l.up(s + 0.5)) < 0.004);
        }
    }

    #[test]
    fn a_line_over_hills_keeps_its_grade() {
        let s = Survey::default();
        let hills = |x: f32, z: f32| 12.0 * (z * 0.012).sin() + 3.0 * (x * 0.05).cos();
        let l = Alignment::over(&[[0.0, 0.0], [60.0, 400.0], [0.0, 900.0]], hills, &s);
        for i in 1..l.points.len() {
            assert!((l.points[i].y - l.points[i - 1].y).abs() <= s.grade * PACE + 1e-3);
        }
    }
}
