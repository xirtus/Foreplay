// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Finds the beat in a motion, and what one beat is made of.

use crate::bird::Known;
use serde::Serialize;
use std::f64::consts::TAU;

/// Overtones kept: with more, one beat of a film no longer tells them from
/// its errors.
pub const TONES: usize = 3;

/// A value over one beat: mean, then sine and cosine of the beat, of twice the
/// beat, and so on. Phase 0 is the top.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Line {
    pub terms: Vec<f64>,
    /// The error of the line itself, one standard deviation, at its worst phase.
    pub off: f64,
    /// How far single pictures are from it: their own error, and what one beat
    /// does differently from the next.
    pub rest: f64,
}

/// Solves a small full system.
fn solve(mut a: Vec<Vec<f64>>) -> Option<Vec<f64>> {
    let n = a.len();
    for i in 0..n {
        let p = (i..n).max_by(|x, y| a[*x][i].abs().total_cmp(&a[*y][i].abs()))?;
        a.swap(i, p);
        if a[i][i].abs() < 1e-12 {
            return None;
        }
        for r in 0..n {
            if r != i {
                let k = a[r][i] / a[i][i];
                for c in i..=n {
                    a[r][c] -= k * a[i][c];
                }
            }
        }
    }
    Some((0..n).map(|i| a[i][n] / a[i][i]).collect())
}

/// Least squares: `rows` of what is known of the unknowns, the value, and its
/// weight. Returns the unknowns and the inverse of the matrix.
pub(crate) fn least(rows: &[(Vec<f64>, f64, f64)]) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
    let n = rows.first()?.0.len();
    let mut a = vec![vec![0.0; n + 1]; n];
    for (row, y, w) in rows {
        for i in 0..n {
            for j in 0..n {
                a[i][j] += w * row[i] * row[j];
            }
            a[i][n] += w * row[i] * y;
        }
    }
    let x = solve(a.clone())?;
    let inverse = (0..n)
        .map(|k| {
            let mut b = a.clone();
            b.iter_mut()
                .enumerate()
                .for_each(|(i, r)| r[n] = f64::from(u8::from(i == k)));
            solve(b)
        })
        .collect::<Option<_>>()?;
    Some((x, inverse))
}

pub(crate) fn tones(phase: f64, count: usize) -> Vec<f64> {
    let mut row = vec![1.0];
    for k in 1..=count {
        let (s, c) = (TAU * k as f64 * phase).sin_cos();
        row.extend([s, c]);
    }
    row
}

impl Line {
    #[must_use]
    pub fn at(&self, phase: f64) -> f64 {
        tones(phase, self.terms.len() / 2)
            .iter()
            .zip(&self.terms)
            .map(|(a, b)| a * b)
            .sum()
    }

    /// Fits values at their phases, each with its error.
    #[must_use]
    pub fn of(at: &[(f64, Known)]) -> Option<Self> {
        let rows: Vec<_> = at
            .iter()
            .map(|(p, v)| {
                (
                    tones(*p, TONES),
                    f64::from(v.is),
                    1.0 / f64::from(v.off).max(1e-6).powi(2),
                )
            })
            .collect();
        let (terms, inverse) = least(&rows)?;
        let mut line = Self {
            terms,
            off: 0.0,
            rest: 0.0,
        };
        let all: f64 = rows.iter().map(|r| r.2).sum();
        line.rest = (at
            .iter()
            .zip(&rows)
            .map(|((p, v), r)| r.2 * (f64::from(v.is) - line.at(*p)).powi(2))
            .sum::<f64>()
            / all)
            .sqrt();
        // Neighbouring pictures share their error, so a beat of many pictures
        // is not worth more than a dozen of them.
        let worth = (at.len() as f64 / 12.0).max(1.0);
        line.off = (0..32)
            .map(|k| {
                let r = tones(f64::from(k) / 32.0, TONES);
                let v: f64 = r
                    .iter()
                    .zip(&inverse)
                    .map(|(a, i)| a * i.iter().zip(&r).map(|(i, b)| i * b).sum::<f64>())
                    .sum();
                (v * worth).sqrt()
            })
            .fold(0.0, f64::max);
        Some(line)
    }

    /// The same, with its phase 0 moved to `to`.
    #[must_use]
    pub fn moved(mut self, to: f64) -> Self {
        for (k, t) in self.terms[1..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            let (s, c) = (TAU * (k + 1) as f64 * to).sin_cos();
            (t[0], t[1]) = (t[0] * c - t[1] * s, t[0] * s + t[1] * c);
        }
        self
    }

    /// The phase where it is highest, or lowest.
    #[must_use]
    pub fn peak(&self, high: bool) -> f64 {
        let v = |k: &i32| {
            if high {
                self.at(f64::from(*k) / 1000.0)
            } else {
                -self.at(f64::from(*k) / 1000.0)
            }
        };
        f64::from((0..1000).max_by(|a, b| v(a).total_cmp(&v(b))).unwrap_or(0)) / 1000.0
    }
}

/// About how many pictures a beat takes: the time after which the values are
/// most like themselves. `None` when nothing repeats.
#[must_use]
pub fn length(values: &[Vec<Option<f64>>]) -> Option<f64> {
    let n = values.iter().map(Vec::len).max()?;
    // For every length, a beat with two overtones on a slow drift. The length
    // that leaves least over is it.
    let rest = |long: f64| {
        let mut sum = (0.0, 0.0);
        let mut tone = [0.0; 2];
        for v in values {
            let rows: Vec<_> = v
                .iter()
                .enumerate()
                .filter_map(|(t, y)| {
                    let mut row = tones(t as f64 / long, 2);
                    row.push(t as f64 / n as f64);
                    Some((row, (*y)?, 1.0))
                })
                .collect();
            if rows.len() < 9 {
                continue;
            }
            let Some((x, _)) = least(&rows) else { continue };
            let mean = rows.iter().map(|r| r.1).sum::<f64>() / rows.len() as f64;
            let all: f64 = rows.iter().map(|r| (r.1 - mean).powi(2)).sum();
            sum.0 += rows
                .iter()
                .map(|r| (r.1 - r.0.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>()).powi(2))
                .sum::<f64>();
            sum.1 += all;
            for (k, t) in tone.iter_mut().enumerate() {
                *t += (x[1 + 2 * k].powi(2) + x[2 + 2 * k].powi(2)) * rows.len() as f64;
            }
        }
        (
            if sum.1 > 0.0 { sum.0 / sum.1 } else { 1.0 },
            tone[1] > tone[0],
        )
    };
    let most = n as f64 * 1.25;
    let mut all = Vec::new();
    let mut long = 5.0;
    while long <= most {
        all.push((long, rest(long).0));
        long *= 1.01;
    }
    let least = all.iter().map(|a| a.1).fold(f64::MAX, f64::min);
    // Twice a beat repeats as well as one does: the shortest good one counts.
    let good = all
        .iter()
        .position(|a| a.1 < (1.6 * least).max(least + 0.02))?;
    let end = all[good..]
        .iter()
        .position(|a| a.1 > (1.6 * least).max(least + 0.02))
        .map_or(all.len(), |e| good + e);
    let best = all[good..end].iter().min_by(|a, b| a.1.total_cmp(&b.1))?;
    if best.1 >= 0.5 {
        return None;
    }
    // Where its overtone is louder than itself, it is two beats that differ.
    Some(if rest(best.0).1 { 0.5 * best.0 } else { best.0 })
}

/// Counts through the beats: the phase of every picture, going up by one a
/// beat, and the length of every whole beat in pictures. A beat is counted from
/// where the line falls through its middle, which it does fastest there.
#[must_use]
pub fn count(line: &[f64], long: f64) -> (Vec<f64>, Vec<f64>) {
    let n = line.len();
    // The middle around each picture, over one beat, as the bird may sink.
    let half = long / 2.0;
    let middle = |t: usize| {
        let (a, b) = (
            (t as f64 - half).max(0.0) as usize,
            ((t as f64 + half) as usize).min(n - 1),
        );
        let (low, high) = line[a..=b]
            .iter()
            .fold((f64::MAX, f64::MIN), |m, v| (m.0.min(*v), m.1.max(*v)));
        (0.5 * (low + high), high - low)
    };
    let widest = (0..n).map(|t| middle(t).1).fold(0.0, f64::max);
    let mut falls: Vec<f64> = Vec::new();
    for t in 1..n {
        let (m, wide) = middle(t);
        let (a, b) = (line[t - 1] - m, line[t] - m);
        if a > 0.0 && b <= 0.0 && wide > 0.35 * widest {
            let at = t as f64 - b / (b - a);
            if falls.last().is_none_or(|l| at - l > 0.55 * long) {
                falls.push(at);
            }
        }
    }
    // Longer than usual is a glide, not a beat.
    let beats: Vec<f64> = falls
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|b| *b < 1.5 * long)
        .collect();
    let phases = (0..n)
        .map(|t| {
            let t = t as f64;
            let after = falls.partition_point(|f| *f <= t);
            match (after.checked_sub(1).map(|k| falls[k]), falls.get(after)) {
                (Some(a), Some(b)) if b - a < 1.5 * long => (after - 1) as f64 + (t - a) / (b - a),
                (Some(a), _) => (after - 1) as f64 + (t - a) / long,
                (None, Some(b)) => (t - b) / long,
                (None, None) => t / long,
            }
        })
        .collect();
    (phases, beats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wing(phase: f64) -> f64 {
        20.0 * (TAU * phase).cos() + 6.0 * (2.0 * TAU * phase + 0.7).sin()
    }

    /// Beats of 13 to 16 pictures, on a slow drift: found, counted, and the
    /// line that made them comes back.
    #[test]
    fn beats_are_found_and_counted() {
        let (mut phase, mut phases) = (0.3, Vec::new());
        for t in 0..90 {
            phases.push(phase);
            phase += 1.0 / (14.5 + 1.5 * (f64::from(t) * 0.05).sin());
        }
        let line: Vec<f64> = phases
            .iter()
            .enumerate()
            .map(|(t, p)| wing(*p) + 0.03 * t as f64)
            .collect();
        let long = length(&[line.iter().copied().map(Some).collect()]).unwrap();
        assert!((long - 14.8).abs() < 1.2, "{long}");
        let (found, beats) = count(&line, long);
        assert_eq!(beats.len(), 5);
        assert!(beats.iter().all(|b| (12.8..16.3).contains(b)), "{beats:?}");
        let at: Vec<_> = found
            .iter()
            .zip(&line)
            .map(|(p, v)| {
                (
                    *p,
                    Known {
                        is: *v as f32,
                        off: 1.0,
                    },
                )
            })
            .collect();
        let fit = Line::of(&at).unwrap();
        let top = fit.peak(true);
        let fit = fit.moved(top);
        let real = f64::from(
            (0..1000)
                .max_by(|a, b| {
                    wing(f64::from(*a) / 1000.0).total_cmp(&wing(f64::from(*b) / 1000.0))
                })
                .unwrap(),
        ) / 1000.0;
        for k in 0..20 {
            let p = f64::from(k) / 20.0;
            assert!(
                (fit.at(p) - fit.terms[0] - wing(p + real)).abs() < 2.0,
                "{p}: {} {}",
                fit.at(p),
                wing(p + real)
            );
        }
    }

    #[test]
    fn a_glide_has_no_beat() {
        let still: Vec<_> = (0..60)
            .map(|t| Some((f64::from(t * t * 7919 % 101) / 101.0).sin()))
            .collect();
        assert!(length(&[still]).is_none());
    }
}
