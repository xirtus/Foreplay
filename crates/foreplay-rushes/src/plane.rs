// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Turns a swimmer that comes closer and is seen at a slant back into one that
//! is seen straight from its side.
//!
//! The middle line lies in one plane. Seen at a slant that plane looks shorter
//! along the way the animal goes, and not across it. But the pieces between the
//! points keep their lengths while the body bends, so pieces that point along
//! and pieces that point across tell how much shorter, and how near it is.

use crate::fit::{Claim, Fit};
use crate::track::Tracks;
use std::f64::consts::TAU;

/// Where a point is, and its error.
pub type Spot = ([f64; 2], f64);

/// The swimmer as it is in its own plane, in body lengths, up is positive.
#[derive(Clone, Debug)]
pub struct Plane {
    /// By point and picture: where it is, and its error.
    pub at: Vec<Vec<Option<Spot>>>,
    /// How far it is turned out of the picture, in degrees, by picture.
    pub slant: Vec<f64>,
    /// The error of that, as one number for the film.
    pub slant_off: f64,
    /// How far the lengths of the pieces are off, as a share of the body.
    pub miss: f64,
}

/// `middle` are the points from snout to tail, `stiff` further pairs that keep
/// their distance. `off` turns the whole result by so many degrees more or
/// less, to see what that changes.
pub fn solve(
    tracks: &Tracks,
    beat: f64,
    middle: &[usize],
    stiff: &[[usize; 2]],
    off: f64,
) -> Result<Plane, String> {
    let n = tracks[0].len();
    let pairs: Vec<[usize; 2]> = middle
        .windows(2)
        .map(|w| [w[0], w[1]])
        .chain(stiff.iter().copied())
        .collect();
    let seen = |s: usize, t: usize| {
        tracks[s][t].map(|p| ([f64::from(p.at[0]), -f64::from(p.at[1])], f64::from(p.off)))
    };
    let apart = |[a, b]: [usize; 2], t: usize| {
        let (a, b) = (seen(a, t)?, seen(b, t)?);
        Some(([a.0[0] - b.0[0], a.0[1] - b.0[1]], a.1.hypot(b.1)))
    };
    // How long the body looks, picture by picture, gaps filled from beside.
    let long: Vec<Option<f64>> = (0..n)
        .map(|t| {
            middle
                .windows(2)
                .map(|w| apart([w[0], w[1]], t).map(|d| d.0[0].hypot(d.0[1])))
                .sum()
        })
        .collect();
    let near = |t: usize| {
        (0..n)
            .filter_map(|k| Some((k.abs_diff(t), long[k]?)))
            .min_by_key(|p| p.0)
            .map(|p| p.1)
    };
    if near(0).is_none() {
        return Err("no picture shows all marked points at once".into());
    }
    // Two unknowns a picture, how large and how slanted, then the lengths.
    let mut x = Vec::new();
    for t in 0..n {
        x.extend([near(t).unwrap_or(1.0).ln(), 0.4]);
    }
    for pair in &pairs {
        let mut l: Vec<f64> = (0..n)
            .filter_map(|t| Some(apart(*pair, t)?.0).zip(near(t)))
            .map(|(d, near)| d[0].hypot(d[1]) / near)
            .collect();
        l.sort_by(f64::total_cmp);
        x.push(l.get(l.len() / 2).copied().unwrap_or(0.1));
    }
    let mut claims = Vec::new();
    // Pictures next to each other share their error: a beat is worth a dozen.
    let shared = (beat / 12.0).sqrt().max(1.0);
    for (k, pair) in pairs.iter().enumerate() {
        for (t, near) in long.iter().enumerate() {
            let Some((d, off)) = apart(*pair, t) else {
                continue;
            };
            // A mark on the middle of a round body is no better than this.
            let round = 0.012 * near.unwrap_or(500.0);
            let off = off.hypot(round) * shared;
            claims.push(Claim {
                of: vec![2 * t, 2 * t + 1, 2 * n + k],
                say: Box::new(move |x, r| {
                    let size = x[0].exp();
                    let is = (d[0] / x[1].cos().max(0.1)).hypot(d[1]) / size;
                    r.push((is - x[2]) * size / off);
                }),
                tough: 3.0,
            });
        }
    }
    let count = middle.len() - 1;
    claims.push(Claim {
        of: (2 * n..2 * n + count).collect(),
        say: Box::new(|x, r| r.push((x.iter().sum::<f64>() - 1.0) / 1e-4)),
        tough: 0.0,
    });
    // Who films an animal from the side means to: said once for the film.
    let once = (n as f64).sqrt();
    for t in 0..n {
        claims.push(Claim {
            of: vec![2 * t + 1],
            say: Box::new(move |x, r| r.push(x[0] / (0.7 * once))),
            tough: 0.0,
        });
    }
    // It turns and nears slowly against its beat.
    let slow = (0.25 * TAU / beat).powi(2);
    for t in 1..n - 1 {
        for (k, swing) in [(0, 0.3), (1, 0.5)] {
            claims.push(Claim {
                of: vec![2 * t - 2 + k, 2 * t + k, 2 * t + 2 + k],
                say: Box::new(move |x, r| r.push((x[0] - 2.0 * x[1] + x[2]) / (swing * slow))),
                tough: 0.0,
            });
        }
    }
    // Seen straight from the side, until the film says otherwise clearly.
    let mut flat = Fit { x, claims };
    let free = flat.x.clone();
    for t in 0..n {
        flat.x[2 * t + 1] = 0.0;
    }
    // At no slant at all nothing pulls it to either side, so it stays there.
    let straight = flat.run(200);
    let mut fit = Fit {
        x: free,
        claims: flat.claims,
    };
    let slanted = fit.run(200);
    // Three standard errors.
    let clear = straight - slanted > 9.0;
    if !clear {
        fit.x = flat.x;
    }
    // Straight on, nothing in the film tells a small slant; a large one would
    // have shown.
    let (least, most) = if clear { (0.0, 1.0) } else { (0.1, 0.35) };
    let slant_off = fit
        .errors()
        .map_or(0.5, |e| {
            (0..n).map(|t| e[2 * t + 1]).sum::<f64>() / n as f64
        })
        .clamp(least, most);
    if off != 0.0 {
        let to = fit.x[n | 1] + off.to_radians();
        fit.claims.push(Claim {
            of: vec![n | 1],
            say: Box::new(move |x, r| r.push((x[0] - to) / 1e-3)),
            tough: 0.0,
        });
        fit.run(200);
    }
    let x = &fit.x;
    let mut miss = (0.0, 0.0);
    for (k, w) in pairs[..count].iter().enumerate() {
        for t in 0..n {
            if let Some((d, _)) = apart(*w, t) {
                let is = (d[0] / x[2 * t + 1].cos()).hypot(d[1]) / x[2 * t].exp();
                miss = (miss.0 + (is - x[2 * n + k]).powi(2), miss.1 + 1.0);
            }
        }
    }
    // The body's own place: its middle, moved on by what it moved on in every
    // picture, each at its own size.
    let mean = |t: usize| {
        let all: Vec<_> = middle.iter().filter_map(|s| Some(seen(*s, t)?.0)).collect();
        (all.len() == middle.len())
            .then(|| [0, 1].map(|k| all.iter().map(|p| p[k]).sum::<f64>() / all.len() as f64))
    };
    let mut place = [0.0; 2];
    let mut last: Option<[f64; 2]> = None;
    let mut at = vec![vec![None; n]; tracks.len()];
    for t in 0..n {
        let Some(m) = mean(t) else { continue };
        let scale = [x[2 * t].exp() * x[2 * t + 1].cos(), x[2 * t].exp()];
        if let Some(l) = last {
            place = [0, 1].map(|k| place[k] + (m[k] - l[k]) / scale[k]);
        }
        last = Some(m);
        for (s, row) in at.iter_mut().enumerate() {
            row[t] = seen(s, t).map(|(p, off)| {
                (
                    [0, 1].map(|k| place[k] + (p[k] - m[k]) / scale[k]),
                    off / scale[1],
                )
            });
        }
    }
    Ok(Plane {
        at,
        slant: (0..n).map(|t| x[2 * t + 1].abs().to_degrees()).collect(),
        slant_off: slant_off.to_degrees(),
        miss: (miss.0 / f64::max(miss.1, 1.0)).sqrt(),
    })
}
