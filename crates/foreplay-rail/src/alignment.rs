// SPDX-License-Identifier: MPL-2.0
//! The line a railway follows: smooth in plan, gentle in height, leaning in its curves.

use crate::model::{facing, v};
use bevy_math::{Affine3A, Vec3};

/// Distance between stations in metres.
const PACE: f32 = 1.0;

/// Centre line at the top of the rails, one station per metre.
#[derive(Clone, Debug)]
pub struct Alignment {
    points: Vec<Vec3>,
    ahead: Vec<Vec3>,
    /// Lean to the left, radians.
    cant: Vec<f32>,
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
        Self::of(points, speed)
    }

    /// Straight ahead along `+z`, from `-back` to `front`.
    #[must_use]
    pub fn straight(back: f32, front: f32) -> Self {
        Self::through(&[v(0.0, 0.0, -back), v(0.0, 0.0, front)], 0.0)
    }

    /// Over land: the plan is given, `(x, z)`, and the height follows `ground` as far as the
    /// survey lets it.
    #[must_use]
    pub fn over(plan: &[[f32; 2]], ground: impl Fn(f32, f32) -> f32, s: &Survey) -> Self {
        let flat = Self::through(&plan.iter().map(|p| v(p[0], 0.0, p[1])).collect::<Vec<_>>(), s.speed);
        let n = flat.points.len();
        let mut h: Vec<f32> = flat.points.iter().map(|p| ground(p.x, p.z) + s.above).collect();
        // three passes of a running mean are near enough a bell curve
        let r = (s.smooth_m * 0.5 / PACE) as usize;
        for _ in 0..3 {
            let mut sum = vec![0.0f64; n + 1];
            for i in 0..n {
                sum[i + 1] = sum[i] + f64::from(h[i]);
            }
            h = (0..n).map(|i| {
                let k = r.min(i).min(n - 1 - i);
                ((sum[i + k + 1] - sum[i - k]) / (2 * k + 1) as f64) as f32
            }).collect();
        }
        // nothing steeper than allowed: the mean of the highest and the lowest line that keep to it
        let d = s.grade * PACE;
        let (mut up, mut down) = (h.clone(), h);
        for i in 1..n {
            up[i] = up[i].max(up[i - 1] - d);
            down[i] = down[i].min(down[i - 1] + d);
        }
        for i in (0..n - 1).rev() {
            up[i] = up[i].max(up[i + 1] - d);
            down[i] = down[i].min(down[i + 1] + d);
        }
        Self::of(flat.points.iter().zip(up.iter().zip(&down)).map(|(p, (a, b))| v(p.x, (a + b) * 0.5, p.z)).collect(), s.speed)
    }

    fn of(points: Vec<Vec3>, speed: f32) -> Self {
        let n = points.len();
        let near = |i: usize, k: usize| (points[i.saturating_sub(k)], points[(i + k).min(n - 1)]);
        let ahead: Vec<Vec3> = (0..n).map(|i| { let (a, b) = near(i, 1); (b - a).normalize_or(Vec3::Z) }).collect();
        // lean, measured over a coach length so that it comes and goes gently; at most 150 mm
        let raw: Vec<f32> = (0..n).map(|i| {
            let k = 8.min(i).min(n - 1 - i);
            if k == 0 { return 0.0; }
            let (a, b) = (ahead[i - k], ahead[i + k]);
            let turn = (a.z * b.x - a.x * b.z).atan2(a.x * b.x + a.z * b.z);
            (speed * speed * turn / (2.0 * k as f32 * PACE) / 9.81 * 0.7).clamp(-0.1, 0.1)
        }).collect();
        let cant = (0..n).map(|i| {
            let (a, b) = (i.saturating_sub(12), (i + 13).min(n));
            raw[a..b].iter().sum::<f32>() / (b - a) as f32
        }).collect();
        Self { points, ahead, cant }
    }

    #[must_use]
    pub fn len(&self) -> f32 {
        (self.points.len() - 1) as f32 * PACE
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.len() < 2
    }

    /// Point on the line `s` metres along; past the ends it runs straight on.
    #[must_use]
    pub fn point(&self, s: f32) -> Vec3 {
        let n = self.points.len();
        let t = s / PACE;
        if t <= 0.0 {
            return self.points[0] + self.ahead[0] * s;
        }
        if t >= (n - 1) as f32 {
            return self.points[n - 1] + self.ahead[n - 1] * (s - self.len());
        }
        let i = t as usize;
        let f = t - i as f32;
        // Hermite between stations keeps rails from showing corners
        let (a, b, da, db) = (self.points[i], self.points[i + 1], self.ahead[i] * PACE, self.ahead[i + 1] * PACE);
        let (f2, f3) = (f * f, f * f * f);
        a * (2.0 * f3 - 3.0 * f2 + 1.0) + da * (f3 - 2.0 * f2 + f) + b * (3.0 * f2 - 2.0 * f3) + db * (f3 - f2)
    }

    fn lean(&self, s: f32) -> f32 {
        let t = (s / PACE).clamp(0.0, (self.cant.len() - 1) as f32);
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
    fn a_line_over_hills_keeps_its_grade() {
        let s = Survey::default();
        let hills = |x: f32, z: f32| 12.0 * (z * 0.012).sin() + 3.0 * (x * 0.05).cos();
        let l = Alignment::over(&[[0.0, 0.0], [60.0, 400.0], [0.0, 900.0]], hills, &s);
        for i in 1..l.points.len() {
            assert!((l.points[i].y - l.points[i - 1].y).abs() <= s.grade * PACE + 1e-3);
        }
    }
}
