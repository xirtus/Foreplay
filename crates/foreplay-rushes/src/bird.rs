// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! From points in flat pictures to the joints of a bird in space.
//!
//! One camera sees no depth. But a bird has two wings that do nearly the same,
//! and they show from two sides at once: a second view for free. Together with
//! bones that do not change their length this leaves one answer. What is held to be
//! so, and not measured:
//!
//! * both wings do the same at the same time;
//! * the line from wrist to tip keeps its length;
//! * the camera is far away, so that near and far look equally large. A camera
//!   on the bird itself breaks this.
//!
//! How well the points can be met that way shows whether it is true here
//! ([`Flight::misses`]).

use crate::fit::{Claim, Fit};
use crate::track::Tracks;
use serde::Serialize;
use std::f64::consts::TAU;

/// What is unknown in each picture.
const EACH: usize = 12;
const LEFT: usize = 0;
const TOP: usize = 1;
/// How large the upper part of the wing looks, as a logarithm of pixels.
const LARGE: usize = 2;
const HEADING: usize = 3;
const PITCH: usize = 4;
const ROLL: usize = 5;
const ARM_UP: usize = 6;
const ARM_BACK: usize = 7;
/// How far the arm reaches against its mean, as a logarithm: the elbow.
const ARM_LONG: usize = 8;
const HAND_UP: usize = 9;
const HAND_BACK: usize = 10;
const HEAD: usize = 11;

/// What is the same in all pictures, in lengths of the arm.
const ALWAYS: usize = 8;
const WIDE: usize = 0;
const HAND: usize = 1;
/// Up and ahead of the middle between the shoulders.
const BILL: usize = 2;
const EYE: usize = 4;
const TAIL: usize = 6;

/// One number and its error, one standard deviation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Known {
    pub is: f32,
    pub off: f32,
}

/// The bird in one picture. Angles in degrees.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Pose {
    /// Shoulder to wrist, against the trunk: up, and swept back.
    pub arm: [Known; 2],
    /// Wrist to tip, against the trunk too.
    pub hand: [Known; 2],
    /// Shoulder to wrist, 1 being its mean over the film.
    pub reach: Known,
    /// Nose up and left side up, against the camera's own level.
    pub pitch: Known,
    pub roll: Known,
    /// 0: it comes at the camera; 90: it flies to the right.
    pub heading: Known,
    /// The head above where it is on average, in lengths of the arm.
    pub head: Known,
    /// The points as they come out of the fit, in pixels, by [`crate::marks::BIRD`].
    pub points: [[f32; 2]; 9],
}

/// A bird through a film.
#[derive(Clone, Debug)]
pub struct Flight {
    pub poses: Vec<Pose>,
    /// Wrist to tip and shoulder to shoulder, in lengths of the arm.
    pub hand: Known,
    pub wide: Known,
    /// How far the points are off the fit, by point: in per cent of the span.
    pub misses: [Option<f32>; 9],
    /// The same against their own errors: 1 is as expected, far more says that
    /// something held to be so is not.
    pub strain: f32,
    /// The bird turned by so many degrees, where that meets the points as well.
    pub others: Vec<(f32, Vec<Pose>)>,
}

type V = [f64; 3];

/// Out along the left wing, up, ahead.
fn along(up: f64, back: f64, long: f64) -> V {
    [
        long * up.cos() * back.cos(),
        long * up.sin() * back.cos(),
        -long * back.sin(),
    ]
}

/// The picture of a place on the bird. `p` is one picture's unknowns.
fn shown(p: &[f64], v: V) -> [f64; 2] {
    let [x, y, z] = v;
    let (s, c) = p[ROLL].sin_cos();
    let (x, y) = (x * c - y * s, x * s + y * c);
    let (s, c) = p[PITCH].sin_cos();
    let (y, z) = (y * c + z * s, z * c - y * s);
    let (s, c) = p[HEADING].sin_cos();
    let k = p[LARGE].exp();
    [p[LEFT] + k * (x * c + z * s), p[TOP] - k * y]
}

fn place(spot: usize, p: &[f64], g: &[f64]) -> V {
    match spot {
        0 => [0.0, g[BILL] + p[HEAD], g[BILL + 1]],
        1 => [0.0, g[EYE] + p[HEAD], g[EYE + 1]],
        8 => [0.0, g[TAIL], g[TAIL + 1]],
        _ => {
            let mut v = [g[WIDE], 0.0, 0.0];
            let part = (spot - 2) % 3;
            if part > 0 {
                let a = along(p[ARM_UP], p[ARM_BACK], p[ARM_LONG].exp());
                (0..3).for_each(|i| v[i] += a[i]);
            }
            if part > 1 {
                let h = along(p[HAND_UP], p[HAND_BACK], g[HAND]);
                (0..3).for_each(|i| v[i] += h[i]);
            }
            if spot >= 5 {
                v[0] = -v[0];
            }
            v
        }
    }
}

/// Works out the bird. `beat` is about how many pictures one beat takes.
pub fn solve(tracks: &Tracks, beat: f32) -> Result<Flight, String> {
    let n = tracks[0].len();
    let wings = |t: usize| (2..8).filter(|s| tracks[*s][t].is_some()).count();
    if (0..n).filter(|t| wings(*t) >= 4).count() * 2 < n {
        return Err(
            "too few pictures show most of the shoulders, wrists and tips; mark some more".into(),
        );
    }
    let at = |s: usize, t: usize| tracks[s][t].map(|p| p.at.map(f64::from));
    // The size to begin with: the wing's longest look, but for a few pictures
    // where a point may be wrong.
    let long = |a: usize, b: usize| {
        let mut all: Vec<f64> = (0..n)
            .filter_map(|t| Some((at(a, t)?[0] - at(b, t)?[0]).hypot(at(a, t)?[1] - at(b, t)?[1])))
            .collect();
        all.sort_by(f64::total_cmp);
        all.get(all.len() * 9 / 10).copied().unwrap_or(1.0)
    };
    let size = long(2, 3).max(long(5, 6)).max(1.0);
    let hand = long(3, 4).max(long(6, 7)) / size;
    let begin = |heading: f64| {
        let mut x = Vec::with_capacity(n * EACH + ALWAYS);
        let mut last = [0.0; 2];
        for t in 0..n {
            let both: Vec<_> = [2, 5].iter().filter_map(|s| at(*s, t)).collect();
            if !both.is_empty() {
                last = [0, 1].map(|k| both.iter().map(|p| p[k]).sum::<f64>() / both.len() as f64);
            }
            let mut p = [0.0; EACH];
            (p[LEFT], p[TOP], p[LARGE], p[HEADING]) = (last[0], last[1], size.ln(), heading);
            x.extend(p);
        }
        x.extend([0.2, hand, 0.2, 1.2, 0.3, 0.6, 0.0, -1.0]);
        x
    };
    let claims = claims(tracks, f64::from(beat), size, hand);
    let mut fit = Fit {
        x: Vec::new(),
        claims,
    };
    // Which way it flies is not clear beforehand, so it starts from all sides.
    let mut best = (f64::MAX, Vec::new());
    for k in 0..12 {
        fit.x = begin(TAU * f64::from(k) / 12.0);
        let cost = fit.run(12);
        if cost < best.0 {
            best = (cost, fit.x.clone());
        }
    }
    fit.x = best.1;
    fit.run(200);
    let errors = fit
        .errors()
        .ok_or("the points do not settle where the bird is")?;
    let mut flight = result(tracks, &fit.x, &errors);
    // One camera tells little about how far a bird is turned from it. So it is
    // turned on purpose: what fits the points as well could be true too.
    let best = fit.x.clone();
    let told = fit.claims.len();
    for turn in [-10.0f64, 10.0, -20.0, 20.0, -30.0, 30.0] {
        fit.x.clone_from(&best);
        fit.claims.truncate(told);
        for t in 0..n {
            let k = t * EACH + HEADING;
            let is = best[k] + turn.to_radians();
            fit.x[k] = is;
            fit.claims.push(Claim {
                of: vec![k],
                say: Box::new(move |x, r| r.push((x[0] - is) / 0.01)),
                tough: 0.0,
            });
        }
        fit.run(60);
        let other = result(tracks, &fit.x, &vec![0.0; fit.x.len()]);
        if other.strain < 1.03 * flight.strain {
            flight.others.push((turn as f32, other.poses));
        }
    }
    Ok(flight)
}

fn claims(tracks: &Tracks, beat: f64, size: f64, hand: f64) -> Vec<Claim> {
    let n = tracks[0].len();
    let always = n * EACH;
    let mut all = Vec::new();
    for (s, track) in tracks.iter().enumerate() {
        for (t, p) in track.iter().enumerate() {
            let Some(p) = p else { continue };
            let (at, off) = (p.at.map(f64::from), f64::from(p.off));
            let of = (t * EACH..(t + 1) * EACH)
                .chain(always..always + ALWAYS)
                .collect();
            let say = move |x: &[f64], r: &mut Vec<f64>| {
                let (p, g) = x.split_at(EACH);
                let q = shown(p, place(s, p, g));
                r.extend([(q[0] - at[0]) / off, (q[1] - at[1]) / off]);
            };
            all.push(Claim {
                of,
                say: Box::new(say),
                tough: 3.0,
            });
        }
    }
    let mut hold = |of: usize, is: f64, off: f64| {
        all.push(Claim {
            of: vec![of],
            say: Box::new(move |x, r| r.push((x[0] - is) / off)),
            tough: 0.0,
        });
    };
    // A wing is at least as long as it ever looks, and in a whole beat it looks
    // nearly that long at some time. Said once for the whole film, and loosely.
    let loose = 0.25 * (n as f64).sqrt();
    // What is usual for a bird counts as much as three pictures would, however
    // long the film is: else it would pull the wings flat.
    let few = (n as f64 / 3.0).sqrt();
    for t in 0..n {
        hold(t * EACH + LARGE, size.ln() + 0.15, loose);
        for (k, is, off) in [
            (PITCH, 0.0, 0.5),
            (ROLL, 0.0, 0.5),
            (ARM_UP, 0.0, 1.0),
            (ARM_BACK, 0.1, 0.7),
            (HAND_UP, 0.0, 1.2),
            (HAND_BACK, 0.2, 0.8),
            (ARM_LONG, 0.0, 0.12),
            (HEAD, 0.0, 0.1),
        ] {
            hold(
                t * EACH + k,
                is,
                match k {
                    PITCH | ROLL => off * few * 0.2,
                    ARM_LONG | HEAD => off,
                    _ => off * few,
                },
            );
        }
    }
    for (k, is, off) in [
        (WIDE, 0.2, 0.1),
        (HAND, hand, 0.3),
        (BILL, 0.2, 1.0),
        (BILL + 1, 1.2, 0.5),
        (EYE, 0.3, 1.0),
        (EYE + 1, 0.6, 0.4),
        (TAIL, 0.0, 1.0),
        (TAIL + 1, -1.0, 0.5),
    ] {
        hold(always + k, is, off);
    }
    // Nothing on a bird jumps: how much each may change its pace from picture
    // to picture, for a swing this large with overtones.
    let round = (TAU / beat).powi(2);
    for t in 1..n.saturating_sub(1) {
        for (k, swing) in [
            (LARGE, 0.02),
            (HEADING, 0.06),
            (PITCH, 0.12),
            (ROLL, 0.12),
            (ARM_UP, 1.0),
            (ARM_BACK, 0.8),
            (ARM_LONG, 0.3),
            (HAND_UP, 1.6),
            (HAND_BACK, 1.2),
            (HEAD, 0.1),
        ] {
            let off = swing * round;
            let of = [t - 1, t, t + 1]
                .map(|t| t * EACH + k)
                .into_iter()
                .chain([t * EACH + LARGE])
                .collect();
            // Counted as the picture shows it. Else a huge bird that hardly
            // moves, seen from its end, would pass for the smoothest.
            let say = move |x: &[f64], r: &mut Vec<f64>| {
                r.push((x[0] - 2.0 * x[1] + x[2]) / off * (x[3] - size.ln()).exp())
            };
            all.push(Claim {
                of,
                say: Box::new(say),
                tough: 0.0,
            });
        }
    }
    all
}

fn result(tracks: &Tracks, x: &[f64], errors: &[f64]) -> Flight {
    let (each, g) = x.split_at(x.len() - ALWAYS);
    let always = each.len();
    let poses: Vec<Pose> = each
        .as_chunks::<EACH>()
        .0
        .iter()
        .enumerate()
        .map(|(t, p)| {
            let turn = |k: usize| Known {
                is: p[k].to_degrees() as f32,
                off: errors[t * EACH + k].to_degrees() as f32,
            };
            Pose {
                arm: [turn(ARM_UP), turn(ARM_BACK)],
                hand: [turn(HAND_UP), turn(HAND_BACK)],
                reach: Known {
                    is: p[ARM_LONG].exp() as f32,
                    off: errors[t * EACH + ARM_LONG] as f32,
                },
                pitch: turn(PITCH),
                roll: turn(ROLL),
                heading: turn(HEADING),
                head: Known {
                    is: p[HEAD] as f32,
                    off: errors[t * EACH + HEAD] as f32,
                },
                points: std::array::from_fn(|s| shown(p, place(s, p, g)).map(|v| v as f32)),
            }
        })
        .collect();
    let span = 2.0 * (g[WIDE] + 1.0 + g[HAND]);
    let mut strain = (0.0, 0);
    let misses = std::array::from_fn(|s| {
        let (mut sum, mut count) = (0.0, 0);
        for (t, p) in tracks[s].iter().enumerate() {
            let Some(p) = p else { continue };
            let q = poses[t].points[s];
            let d = (q[0] - p.at[0]).powi(2) + (q[1] - p.at[1]).powi(2);
            sum += d / (each[t * EACH + LARGE].exp() * span).powi(2) as f32;
            count += 1;
            strain.0 += 0.5 * d / (p.off * p.off);
            strain.1 += 1;
        }
        (count > 0).then(|| 100.0 * (sum / count as f32).sqrt())
    });
    let known = |k: usize| Known {
        is: g[k] as f32,
        off: errors[always + k] as f32,
    };
    Flight {
        poses,
        hand: known(HAND),
        wide: known(WIDE),
        misses,
        strain: (strain.0 / strain.1.max(1) as f32).sqrt(),
        others: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::Place;

    /// A made-up bird flies past, seen at a slant, its points off by a few
    /// pixels. The joints that moved it have to come back.
    #[test]
    fn joints_come_back() {
        let (n, beat, large) = (100, 30.0, 250.0);
        let g = [0.15, 1.3, 0.25, 1.6, 0.4, 0.8, 0.05, -1.1];
        let real = |t: usize| {
            let (s, c) = (TAU * t as f64 / beat).sin_cos();
            let (s2, c2) = (2.0 * TAU * t as f64 / beat).sin_cos();
            let mut p = [0.0; EACH];
            p[LEFT] = 900.0 - 4.0 * t as f64;
            p[TOP] = 500.0 + 9.0 * s;
            p[LARGE] = f64::ln(large) + 0.002 * t as f64;
            (p[HEADING], p[PITCH], p[ROLL]) = (-0.7, 0.08 + 0.03 * s, 0.1);
            (p[ARM_UP], p[ARM_BACK]) = (0.13 + 0.38 * c - 0.1 * c2, 0.2 * c);
            (p[HAND_UP], p[HAND_BACK]) = (
                -0.15 + 0.5 * c + 0.5 * s - 0.15 * s2,
                0.15 + 0.4 * c - 0.2 * s2,
            );
            p[ARM_LONG] = 0.08 * c;
            p
        };
        let mut dice = 1u32;
        let mut noise = || {
            dice = dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(dice >> 16) / 65536.0 * 10.0 - 5.0
        };
        let tracks: Tracks = (0..9)
            .map(|s| {
                (0..n)
                    .map(|t| {
                        let p = real(t);
                        let q = shown(&p, place(s, &p, &g));
                        // One shoulder never shows, one wingtip is lost for a while.
                        (s != 5 && (s != 7 || !(20..26).contains(&t))).then(|| Place {
                            at: q.map(|v| (v + noise()) as f32),
                            off: 3.0,
                            marked: false,
                        })
                    })
                    .collect()
            })
            .collect();
        let f = solve(&tracks, 30.0).unwrap();
        let mut worst = [0.0f32; 4];
        let mut usual = [0.0f32; 4];
        let mut told = 0;
        for (t, p) in f.poses.iter().enumerate() {
            let r = real(t);
            for (k, (got, is)) in [
                (p.arm[0], ARM_UP),
                (p.arm[1], ARM_BACK),
                (p.hand[0], HAND_UP),
                (p.hand[1], HAND_BACK),
            ]
            .into_iter()
            .enumerate()
            {
                let miss = (got.is - r[is].to_degrees() as f32).abs();
                worst[k] = worst[k].max(miss);
                usual[k] += miss * miss / n as f32;
                told += usize::from(miss < 2.0 * got.off);
            }
        }
        assert!(
            usual.iter().all(|u| u.sqrt() < 2.0) && worst.iter().all(|w| *w < 5.0),
            "{usual:?} {worst:?}"
        );
        // Its own errors are honest: most values lie within two of them.
        assert!(told * 10 > n * 4 * 9, "{told} of {}", n * 4);
        assert!(
            (f.poses[35].heading.is.rem_euclid(360.0) - 319.9).abs() < 3.0,
            "{:?}",
            f.poses[35].heading
        );
    }
}
