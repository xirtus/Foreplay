// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! From points along the middle of a swimmer to the wave that runs through it.
//!
//! The camera has to look straight at the side the wave shows on: from the side
//! for dolphins and whales, from above for fish and sharks. That is held to be
//! so; seen at a slant, the animal looks shorter and its swing too wide.

use crate::beat::{least, tones};
use crate::track::Tracks;
use serde::Serialize;
use std::f64::consts::TAU;

/// What one point along the body does. Lengths in body lengths.
#[derive(Clone, Debug, Serialize)]
pub struct Station {
    pub name: &'static str,
    /// Where it is, from 0 at the snout to 1 at the tail.
    pub at: f64,
    /// From its highest to its lowest.
    pub swing: f64,
    pub swing_off: f64,
    /// How much of a beat after the tail's top it is at its own.
    pub late: f64,
    pub late_off: f64,
}

/// A swimmer through a film.
#[derive(Clone, Debug, Serialize)]
pub struct Wave {
    pub stations: Vec<Station>,
    /// Pictures in one beat.
    pub beat: f64,
    /// Whole beats in the film.
    pub beats: f64,
    /// How far the tail is turned against the chest, in degrees: to the one
    /// side and to the other. Left out when chest or tail is not marked.
    pub bend: Option<[f64; 2]>,
    /// Body lengths swum in one beat, as the picture shows it. Only right when
    /// the camera stood still.
    pub stride: f64,
}

/// What was fitted along one side of the picture, and the inverse of its matrix.
type Fitted = (Vec<f64>, Vec<Vec<f64>>);

/// Works out the wave. `beat` is how many pictures one takes.
pub fn solve(tracks: &Tracks, beat: f64, names: &[&'static str]) -> Result<Wave, String> {
    let n = tracks[0].len();
    let beats = n as f64 / beat;
    let long = |t: usize| {
        let p: Vec<_> = tracks
            .iter()
            .filter_map(|s| s[t])
            .map(|p| p.at.map(f64::from))
            .collect();
        (p.len() == used(tracks).len()).then(|| {
            p.windows(2)
                .map(|w| (w[0][0] - w[1][0]).hypot(w[0][1] - w[1][1]))
                .sum::<f64>()
        })
    };
    let mut all: Vec<f64> = (0..n).filter_map(long).collect();
    all.sort_by(f64::total_cmp);
    let body = *all
        .get(all.len() / 2)
        .ok_or("no picture shows all marked points at once")?;
    // Every point goes its smooth way, with the beat on it.
    let bends = (1.0 + beats).min(5.0) as i32;
    let mut fits = Vec::new();
    for &s in &used(tracks) {
        let mut side = [Vec::new(), Vec::new()];
        for (t, p) in tracks[s].iter().enumerate() {
            let Some(p) = p else { continue };
            let u = 2.0 * t as f64 / n as f64 - 1.0;
            let mut row = tones(t as f64 / beat, 2);
            row.extend((1..=bends).map(|k| u.powi(k)));
            for k in 0..2 {
                side[k].push((
                    row.clone(),
                    f64::from(p.at[k]) / body,
                    (body / f64::from(p.off)).powi(2),
                ));
            }
        }
        let [x, y] = side.map(|r| least(&r));
        let (Some(x), Some(y)) = (x, y) else {
            return Err(format!("{} is seen in too few pictures", names[s]));
        };
        fits.push((s, x, y));
    }
    let (first, last) = (&fits[0], &fits[fits.len() - 1]);
    let ahead = [first.1.0[0] - last.1.0[0], first.2.0[0] - last.2.0[0]];
    let l = ahead[0].hypot(ahead[1]);
    let (ahead, up) = ([ahead[0] / l, ahead[1] / l], [ahead[1] / l, -ahead[0] / l]);
    // Up in the picture, whichever way it swims.
    let up = if up[1] > 0.0 { up.map(|v| -v) } else { up };
    let across = |f: &(usize, Fitted, Fitted), k: usize| f.1.0[k] * up[0] + f.2.0[k] * up[1];
    let tail = across(last, 1).atan2(across(last, 2)) / TAU;
    let mut stations = Vec::new();
    let snout = first.1.0[0] * ahead[0] + first.2.0[0] * ahead[1];
    for f in &fits {
        let (s, c) = (across(f, 1), across(f, 2));
        let size = s.hypot(c);
        // Pictures next to each other share their error.
        let worth = (n as f64 / (12.0 * beats.max(1.0))).max(1.0);
        let off = (f.1.1[1][1] * up[0].powi(2) + f.2.1[1][1] * up[1].powi(2))
            .max(f.1.1[2][2] * up[0].powi(2) + f.2.1[2][2] * up[1].powi(2))
            .max(0.0);
        let off = (off * worth).sqrt();
        let wave = |p: f64| {
            tones(p, 2)[1..]
                .iter()
                .enumerate()
                .map(|(k, t)| t * across(f, k + 1))
                .sum::<f64>()
        };
        let (low, high) = (0..200)
            .map(|k| wave(f64::from(k) / 200.0))
            .fold((f64::MAX, f64::MIN), |m, v| (m.0.min(v), m.1.max(v)));
        stations.push(Station {
            name: names[f.0],
            at: snout - (f.1.0[0] * ahead[0] + f.2.0[0] * ahead[1]),
            swing: high - low,
            swing_off: 2.0 * off,
            late: s.atan2(c) / TAU - tail,
            late_off: (off / size.max(1e-6) / TAU).min(0.5),
        });
    }
    let end = stations.last().map_or(1.0, |s| s.at);
    stations.iter_mut().for_each(|s| s.at /= end);
    // From point to point the wave takes less than half a beat, so counted from
    // the tail it does not matter that a beat looks like the one before.
    for k in (0..stations.len() - 1).rev() {
        let next = stations[k + 1].late;
        stations[k].late -= (stations[k].late - next).round();
    }
    let point = |name: &str, t: usize| {
        Some(
            tracks[names.iter().position(|n| *n == name)?][t]?
                .at
                .map(f64::from),
        )
    };
    let bends: Vec<f64> = (0..n)
        .filter_map(|t| {
            let (a, b, c, d) = (
                point("snout", t).or(point("eye", t))?,
                point("chest", t)?,
                point("stock", t)?,
                point("tail", t)?,
            );
            let turn = |a: [f64; 2], b: [f64; 2]| (a[1] - b[1]).atan2(a[0] - b[0]);
            let bent = (turn(a, b) - turn(c, d) + 1.5 * TAU).rem_euclid(TAU) - 0.5 * TAU;
            // Belly side positive whichever way it faces.
            Some(bent.to_degrees() * if a[0] < d[0] { 1.0 } else { -1.0 })
        })
        .collect();
    let bend = (!bends.is_empty()).then(|| {
        [
            bends.iter().copied().fold(f64::MIN, f64::max),
            bends.iter().copied().fold(f64::MAX, f64::min),
        ]
    });
    let drift = |f: &(Vec<f64>, Vec<Vec<f64>>)| 2.0 * f.0[5] / beats;
    let stride = drift(&first.1) * ahead[0] + drift(&first.2) * ahead[1];
    Ok(Wave {
        stations,
        beat,
        beats,
        bend,
        stride,
    })
}

/// The points that were marked at all.
fn used(tracks: &Tracks) -> Vec<usize> {
    (0..tracks.len())
        .filter(|s| tracks[*s].iter().any(Option::is_some))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::Place;

    /// A made-up fish that swims to the left, its wave growing to the tail.
    #[test]
    fn a_wave_comes_back() {
        let at = [0.0, 0.15, 0.3, 0.6, 0.85, 1.0];
        let swing = |s: f64| 0.02 + 0.08 * s * s;
        let tracks: Tracks = at
            .iter()
            .map(|s| {
                (0..60)
                    .map(|t| {
                        let t = f64::from(t);
                        let y = swing(*s) * (TAU * (t / 20.0 - 0.9 * s)).cos();
                        Some(Place {
                            at: [
                                (900.0 - 3.0 * t + 300.0 * s) as f32,
                                (400.0 - 300.0 * y) as f32,
                            ],
                            off: 1.0,
                            marked: false,
                        })
                    })
                    .collect()
            })
            .collect();
        let wave = solve(
            &tracks,
            20.0,
            &["snout", "eye", "chest", "back", "stock", "tail"],
        )
        .unwrap();
        for (s, w) in at.iter().zip(&wave.stations) {
            assert!(
                (w.at - s).abs() < 0.01 && (w.swing - 2.0 * swing(*s)).abs() < 0.01,
                "{w:?}"
            );
            let late = 0.9 * (s - 1.0);
            assert!((w.late - late).abs() < 0.01, "{w:?} {late}");
        }
        assert!((wave.stride - 0.2).abs() < 0.01, "{}", wave.stride);
    }
}
