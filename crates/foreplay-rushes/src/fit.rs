// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Finds the numbers that fit what was measured best, and how well each of
//! them is known (Levenberg-Marquardt with a robust loss).

use rayon::prelude::*;

type Say = Box<dyn Fn(&[f64], &mut Vec<f64>) + Send + Sync>;

/// One thing that was measured, or that is held to be so: it should come out
/// as zeros, each in units of its own error.
pub struct Claim {
    /// The unknowns it speaks of.
    pub of: Vec<usize>,
    pub say: Say,
    /// How often it was seen wrong by far: beyond so many errors it counts
    /// less and less. Zero: never.
    pub tough: f64,
}

/// The unknowns are to be numbered so that claims join close ones; those that
/// are joined to all come last.
#[derive(Debug)]
pub struct Fit {
    pub x: Vec<f64>,
    pub claims: Vec<Claim>,
}

impl std::fmt::Debug for Claim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Claim")
            .field("of", &self.of)
            .field("tough", &self.tough)
            .finish_non_exhaustive()
    }
}

/// A symmetric matrix that keeps each row only from its first entry on.
struct Sky {
    first: Vec<usize>,
    rows: Vec<Vec<f64>>,
}

impl Sky {
    /// Splits it into a triangle times itself. `None` when it is no sum of
    /// squares.
    fn split(mut self) -> Option<Self> {
        for i in 0..self.rows.len() {
            let (above, rest) = self.rows.split_at_mut(i);
            let row = &mut rest[0];
            let fi = self.first[i];
            for j in fi..i {
                let fj = self.first[j];
                let from = fi.max(fj);
                let s: f64 = row[from - fi..j - fi]
                    .iter()
                    .zip(&above[j][from - fj..])
                    .map(|(a, b)| a * b)
                    .sum();
                row[j - fi] = (row[j - fi] - s) / above[j][j - fj];
            }
            let s: f64 = row[..i - fi].iter().map(|v| v * v).sum();
            let d = row[i - fi] - s;
            if d.is_nan() || d <= 0.0 {
                return None;
            }
            row[i - fi] = d.sqrt();
        }
        Some(self)
    }

    /// Solves with the triangle, from `start` on: before it `b` is zero.
    fn forth(&self, b: &mut [f64], start: usize) {
        for i in start..b.len() {
            let f = self.first[i].max(start).min(i);
            let row = &self.rows[i][f - self.first[i]..];
            let s: f64 = row[..i - f].iter().zip(&b[f..i]).map(|(a, b)| a * b).sum();
            b[i] = (b[i] - s) / row[i - f];
        }
    }

    fn back(&self, b: &mut [f64]) {
        for i in (0..b.len()).rev() {
            let f = self.first[i];
            b[i] /= self.rows[i][i - f];
            for j in f..i {
                b[j] -= self.rows[i][j - f] * b[i];
            }
        }
    }
}

/// How much a claim that is `off` by so many errors, squared, still counts,
/// and what it costs.
fn tough(square: f64, t: f64) -> (f64, f64) {
    if t <= 0.0 {
        return (1.0, square);
    }
    let r = 1.0 + square / (t * t);
    (1.0 / r, t * t * r.ln())
}

impl Fit {
    #[must_use]
    pub fn cost(&self, x: &[f64]) -> f64 {
        let one = |c: &Claim| {
            let near: Vec<f64> = c.of.iter().map(|&i| x[i]).collect();
            let mut r = Vec::new();
            (c.say)(&near, &mut r);
            tough(r.iter().map(|v| v * v).sum(), c.tough).1
        };
        self.claims.iter().map(one).sum()
    }

    fn matrix(&self) -> (Sky, Vec<f64>) {
        let n = self.x.len();
        let mut first: Vec<usize> = (0..n).collect();
        for c in &self.claims {
            let low = c.of.iter().copied().min().unwrap_or(0);
            for &i in &c.of {
                first[i] = first[i].min(low);
            }
        }
        let mut sky = Sky {
            rows: first
                .iter()
                .enumerate()
                .map(|(i, f)| vec![0.0; i + 1 - f])
                .collect(),
            first,
        };
        let mut pull = vec![0.0; n];
        let slopes: Vec<(Vec<f64>, Vec<Vec<f64>>, f64)> = self
            .claims
            .par_iter()
            .map(|c| {
                let mut near: Vec<f64> = c.of.iter().map(|&i| self.x[i]).collect();
                let mut r = Vec::new();
                (c.say)(&near, &mut r);
                let w = tough(r.iter().map(|v| v * v).sum(), c.tough).0;
                let d = (0..near.len())
                    .map(|k| {
                        let (was, h) = (near[k], 1e-5 * near[k].abs().max(1.0));
                        let (mut a, mut b) = (Vec::new(), Vec::new());
                        near[k] = was + h;
                        (c.say)(&near, &mut a);
                        near[k] = was - h;
                        (c.say)(&near, &mut b);
                        near[k] = was;
                        a.iter().zip(&b).map(|(a, b)| (a - b) / (2.0 * h)).collect()
                    })
                    .collect();
                (r, d, w)
            })
            .collect();
        for (c, (r, d, w)) in self.claims.iter().zip(&slopes) {
            for (a, &i) in c.of.iter().enumerate() {
                pull[i] -= w * d[a].iter().zip(r).map(|(d, r)| d * r).sum::<f64>();
                for (b, &j) in c.of.iter().enumerate() {
                    if j <= i {
                        sky.rows[i][j - sky.first[i]] +=
                            w * d[a].iter().zip(&d[b]).map(|(a, b)| a * b).sum::<f64>();
                    }
                }
            }
        }
        (sky, pull)
    }

    /// Goes downhill for at most `rounds`; returns the cost where it ends.
    pub fn run(&mut self, rounds: usize) -> f64 {
        let mut cost = self.cost(&self.x);
        let mut stiff = 1e-3;
        for _ in 0..rounds {
            let (mut sky, mut step) = self.matrix();
            for row in &mut sky.rows {
                if let Some(d) = row.last_mut() {
                    *d += stiff * *d + 1e-9;
                }
            }
            let before = cost;
            if let Some(l) = sky.split() {
                l.forth(&mut step, 0);
                l.back(&mut step);
                let next: Vec<f64> = self.x.iter().zip(&step).map(|(x, s)| x + s).collect();
                let c = self.cost(&next);
                if c < cost {
                    (self.x, cost) = (next, c);
                    stiff = (stiff * 0.2f64).max(1e-9);
                    if before - c < 1e-6 * before {
                        break;
                    }
                    continue;
                }
            }
            stiff *= 6.0;
            if stiff > 1e8 {
                break;
            }
        }
        cost
    }

    /// The error of each unknown, one standard deviation, as the errors of all
    /// claims make it.
    #[must_use]
    pub fn errors(&self) -> Option<Vec<f64>> {
        let l = self.matrix().0.split()?;
        let n = self.x.len();
        Some(
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let mut e = vec![0.0; n];
                    e[i] = 1.0;
                    l.forth(&mut e, i);
                    e.iter().map(|v| v * v).sum::<f64>().sqrt()
                })
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A line through points, one of them wrong by far: the line and its error
    /// come out as by the book.
    #[test]
    fn a_line_and_its_error() {
        let claims = (0..20)
            .map(|i| {
                let x = f64::from(i);
                let y = if i == 7 { 90.0 } else { 3.0 + 0.5 * x };
                Claim {
                    of: vec![0, 1],
                    say: Box::new(move |v, r| r.push((v[0] + v[1] * x - y) / 0.1)),
                    tough: 3.0,
                }
            })
            .collect();
        let mut fit = Fit {
            x: vec![0.0, 0.0],
            claims,
        };
        fit.run(100);
        assert!(
            (fit.x[0] - 3.0).abs() < 0.01 && (fit.x[1] - 0.5).abs() < 0.001,
            "{:?}",
            fit.x
        );
        // For 20 even points: 0.1 / sqrt(sum of (x - mean)^2) = 0.1 / sqrt(665).
        let e = fit.errors().unwrap()[1];
        assert!((e - 0.1 / 665f64.sqrt()).abs() < 2e-4, "{e}");
    }
}
