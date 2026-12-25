// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! From points along the middle of a swimmer to the wave that runs through it.
//!
//! The camera should look at the side the wave shows on: from the side for
//! dolphins and whales, from above for fish and sharks. A slant is worked out
//! and taken away ([`crate::plane`]).

use crate::beat::{Line, least, tones};
use crate::marks::MIDDLE;
use crate::plane::{self, Plane};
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
    /// How high it is over the beat, from where the tail is highest.
    pub line: Line,
}

/// Which way one piece of the body points, against its own middle: this is
/// free of how the camera moves up and down.
#[derive(Clone, Debug, Serialize)]
pub struct Piece {
    pub name: String,
    /// Its middle, from 0 at the snout to 1 at the tail.
    pub at: f64,
    /// How far its front end points up, and how far down, in degrees.
    pub up: f64,
    pub down: f64,
    pub off: f64,
    /// How much of a beat after the tail's top it points up most.
    pub late: f64,
    pub late_off: f64,
    /// Where it points over the beat, from where the tail is highest.
    pub line: Line,
    /// The same in every picture: which part of the beat, and degrees.
    pub seen: Vec<(f64, f64)>,
}

/// A swimmer through a film.
#[derive(Clone, Debug, Serialize)]
pub struct Wave {
    pub stations: Vec<Station>,
    pub pieces: Vec<Piece>,
    /// Pictures in one beat.
    pub beat: f64,
    /// Whole beats in the film.
    pub beats: f64,
    /// How far the last piece before the tail is turned against the one behind
    /// the head, in degrees: the most to the one side (down, belly side) and to
    /// the other, and the error. Left out when chest or stock is not marked.
    pub bend: Option<[f64; 3]>,
    /// Body lengths swum in one beat, as the picture shows it. Only right when
    /// the camera stood still.
    pub stride: f64,
    /// How far it was turned out of the picture, first, in the middle, last,
    /// in degrees, and the error.
    pub slant: [f64; 3],
    pub slant_off: f64,
    /// How far the pieces are off their lengths, as a share of the body.
    pub miss: f64,
}

/// A number over the beat, and its slow way freed from it.
struct Swing {
    terms: Vec<f64>,
    /// The errors of the first tone's two numbers, together.
    off: f64,
    /// The sum of squares left over.
    rest: f64,
}

impl Swing {
    /// `rows` are picture, value, error.
    fn of(rows: &[(f64, f64, f64)], n: usize, beat: f64) -> Option<Self> {
        let beats = n as f64 / beat;
        let bends = (1.0 + beats).min(5.0) as i32;
        let rows: Vec<_> = rows
            .iter()
            .map(|(t, v, off)| {
                let u = 2.0 * t / n as f64 - 1.0;
                let mut row = tones(t / beat, 2);
                row.extend((1..=bends).map(|k| u.powi(k)));
                (row, *v, off.powi(-2))
            })
            .collect();
        let (terms, inverse) = least(&rows)?;
        let rest = rows
            .iter()
            .map(|(r, v, w)| {
                w * (r.iter().zip(&terms).map(|(a, b)| a * b).sum::<f64>() - v).powi(2)
            })
            .sum::<f64>();
        // Pictures next to each other share their error, and where the beats
        // differ or the errors were set too small, what is left over says so.
        let worth = (n as f64 / (12.0 * beats.max(1.0))).max(1.0);
        let more = (rest / rows.len() as f64).max(1.0);
        let off = (inverse[1][1].max(inverse[2][2]).max(0.0) * worth * more).sqrt();
        Some(Self { terms, off, rest })
    }

    fn at(&self, phase: f64) -> f64 {
        tones(phase, 2)[1..]
            .iter()
            .zip(&self.terms[1..])
            .map(|(a, b)| a * b)
            .sum()
    }

    /// The beat alone, counted from `top`.
    fn line(&self, top: f64) -> Line {
        let mut terms = self.terms[..5].to_vec();
        terms[0] = 0.0;
        Line {
            terms,
            off: self.off,
            rest: 0.0,
        }
        .moved(top)
    }

    /// What is seen in every picture without its slow way.
    fn seen(&self, rows: &[(f64, f64, f64)], n: usize, beat: f64, top: f64) -> Vec<(f64, f64)> {
        rows.iter()
            .map(|(t, v, _)| {
                let u = 2.0 * t / n as f64 - 1.0;
                let slow: f64 = self.terms[5..]
                    .iter()
                    .zip(1..)
                    .map(|(a, k)| a * u.powi(k))
                    .sum();
                (t / beat - top, v - slow - self.terms[0])
            })
            .collect()
    }

    /// Its lowest and highest over the beat.
    fn ends(&self) -> [f64; 2] {
        (0..200)
            .map(|k| self.at(f64::from(k) / 200.0))
            .fold([f64::MAX, f64::MIN], |m, v| [m[0].min(v), m[1].max(v)])
    }

    /// The part of a beat at which its first tone is highest, and the error.
    fn top(&self) -> (f64, f64) {
        let (s, c) = (self.terms[1], self.terms[2]);
        let off = (self.off / s.hypot(c).max(1e-6) / TAU).min(0.5);
        (s.atan2(c) / TAU, off)
    }
}

/// Works out the wave. `beat` is about how many pictures one takes.
pub fn solve(tracks: &Tracks, beat: f64, names: &[&'static str]) -> Result<Wave, String> {
    let is = |s: usize| tracks.get(s).is_some_and(|t| t.iter().any(Option::is_some));
    let middle: Vec<usize> = MIDDLE.into_iter().filter(|s| is(*s)).collect();
    if middle.len() < 3 {
        return Err("mark at least three points along the middle of the body".into());
    }
    // The back fin, and how deep the body is under it.
    let stiff: Vec<[usize; 2]> = [[7, 8], [8, 3], [8, 9]]
        .into_iter()
        .filter(|p| is(p[0]) && is(p[1]))
        .collect();
    let plane = |off| plane::solve(tracks, beat, &middle, &stiff, off);
    let first = plane(0.0)?;
    let beat = refine(&first, beat, &middle);
    let mut wave = one(&first, beat, &middle, names)?;
    // What it would be, turned a little more or less, counts as error.
    let off = first.slant_off.clamp(1.0, 20.0);
    let others: Vec<Wave> = [-off, off]
        .into_iter()
        .filter_map(|o| one(&plane(o).ok()?, beat, &middle, names).ok())
        .collect();
    let count = others.len().max(1) as f64;
    for o in &others {
        for (s, q) in wave.stations.iter_mut().zip(&o.stations) {
            s.swing_off = s.swing_off.hypot((s.swing - q.swing) / count.sqrt());
            s.late_off = s.late_off.hypot((s.late - q.late) / count.sqrt());
        }
        for (s, q) in wave.pieces.iter_mut().zip(&o.pieces) {
            let d = (s.up - q.up).abs().max((s.down - q.down).abs());
            s.off = s.off.hypot(d / count.sqrt());
            s.late_off = s.late_off.hypot((s.late - q.late) / count.sqrt());
        }
        if let (Some(b), Some(q)) = (&mut wave.bend, o.bend) {
            let d = (b[0] - q[0]).abs().max((b[1] - q[1]).abs());
            b[2] = b[2].hypot(d / count.sqrt());
        }
    }
    Ok(wave)
}

/// The points of one coordinate, as [`Swing::of`] takes them.
fn rows(plane: &Plane, s: usize, k: usize) -> Vec<(f64, f64, f64)> {
    plane.at[s]
        .iter()
        .enumerate()
        .filter_map(|(t, p)| p.map(|(at, off)| (t as f64, at[k], off)))
        .collect()
}

/// Which way the line from point `b` to point `a` points, in degrees above the
/// way it swims, picture by picture.
fn points(plane: &Plane, a: usize, b: usize) -> Vec<(f64, f64, f64)> {
    plane.at[a]
        .iter()
        .zip(&plane.at[b])
        .enumerate()
        .filter_map(|(t, (a, b))| {
            let ((a, i), (b, j)) = ((*a)?, (*b)?);
            let d = [(a[0] - b[0]).abs(), a[1] - b[1]];
            Some((
                t as f64,
                d[1].atan2(d[0]).to_degrees(),
                (i.hypot(j) / d[0].hypot(d[1])).to_degrees(),
            ))
        })
        .collect()
}

/// The length of a beat that leaves the least over.
fn refine(plane: &Plane, beat: f64, middle: &[usize]) -> f64 {
    let n = plane.slant.len();
    let ways: Vec<_> = middle
        .windows(2)
        .map(|w| points(plane, w[0], w[1]))
        .collect();
    (-25..=25)
        .map(|k| beat * (1.0 + 0.01 * f64::from(k)))
        .filter_map(|b| {
            let left: Option<f64> = ways.iter().map(|w| Some(Swing::of(w, n, b)?.rest)).sum();
            Some((b, left?))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(beat, |b| b.0)
}

fn one(plane: &Plane, beat: f64, middle: &[usize], names: &[&'static str]) -> Result<Wave, String> {
    let n = plane.slant.len();
    let beats = n as f64 / beat;
    let few = |s: usize| format!("{} is seen in too few pictures", names[s]);
    let ways = middle
        .iter()
        .map(|&s| {
            let k = |k| Swing::of(&rows(plane, s, k), n, beat);
            k(0).zip(k(1)).map(|(x, y)| [x, y]).ok_or_else(|| few(s))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (snout, end) = (ways[0][0].terms[0], ways[ways.len() - 1][0].terms[0]);
    let along = |x: f64| (x - snout) / (end - snout);
    let tail = ways[ways.len() - 1][1].top().0;
    let mut stations: Vec<Station> = ways
        .iter()
        .zip(middle)
        .map(|([x, y], &s)| {
            let ([low, high], (top, late_off)) = (y.ends(), y.top());
            Station {
                name: names[s],
                at: along(x.terms[0]),
                swing: high - low,
                swing_off: 2.0 * y.off,
                late: top - tail,
                late_off,
                line: y.line(tail),
            }
        })
        .collect();
    // From point to point the wave takes less than half a beat, so counted from
    // the tail it does not matter that a beat looks like the one before.
    for k in (0..stations.len() - 1).rev() {
        let next = stations[k + 1].late;
        stations[k].late -= (stations[k].late - next).round();
    }
    let mut pieces = Vec::new();
    for (k, w) in middle.windows(2).enumerate() {
        let all = points(plane, w[0], w[1]);
        let way = Swing::of(&all, n, beat).ok_or_else(|| few(w[0]))?;
        let ([down, up], (top, late_off)) = (way.ends(), way.top());
        pieces.push(Piece {
            name: format!("{} to {}", names[w[1]], names[w[0]]),
            at: 0.5 * (stations[k].at + stations[k + 1].at),
            up,
            down,
            off: way.off,
            late: (top - tail + 0.5).rem_euclid(1.0) - 0.5,
            late_off,
            line: way.line(tail),
            seen: way.seen(&all, n, beat, tail),
        });
    }
    for k in (0..pieces.len() - 1).rev() {
        let next = pieces[k + 1].late;
        pieces[k].late -= (pieces[k].late - next).round();
    }
    let place = |name: &str| middle.iter().position(|s| names[*s] == name);
    let bend = place("chest")
        .zip(place("stock"))
        .filter(|(c, s)| c < s)
        .map(|(c, s)| {
            let front = points(plane, middle[c], middle[c + 1]);
            let rear = points(plane, middle[s - 1], middle[s]);
            // Up to belly side: the rear points up when the tail hangs down.
            let all: Vec<_> = rear
                .iter()
                .filter_map(|r| {
                    let f = front.iter().find(|f| f.0 == r.0)?;
                    Some((r.1 - f.1, r.2.hypot(f.2)))
                })
                .collect();
            let most = |f: fn(f64, f64) -> f64, from| all.iter().map(|b| b.0).fold(from, f);
            let off = all.iter().map(|b| b.1).sum::<f64>() / all.len().max(1) as f64;
            [most(f64::max, f64::MIN), most(f64::min, f64::MAX), off]
        });
    Ok(Wave {
        stations,
        pieces,
        beat,
        beats,
        bend,
        stride: 2.0 * ways[0][0].terms[5].abs() / beats,
        slant: [0, n / 2, n - 1].map(|t| plane.slant[t]),
        slant_off: plane.slant_off,
        miss: plane.miss,
    })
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
        // Its pieces keep their lengths, so they reach less far back when they
        // point to the side.
        let y = |s: f64, t: f64| swing(s) * (TAU * (t / 20.0 - 0.9 * s)).cos();
        let back = |s: f64, t: f64| {
            at.windows(2)
                .filter(|w| w[1] <= s)
                .map(|w| ((w[1] - w[0]).powi(2) - (y(w[1], t) - y(w[0], t)).powi(2)).sqrt())
                .sum::<f64>()
        };
        let tracks: Tracks = at
            .iter()
            .map(|&s| {
                (0..60)
                    .map(|t| {
                        let t = f64::from(t);
                        Some(Place {
                            at: [
                                (900.0 - 3.0 * t + 300.0 * back(s, t)) as f32,
                                (400.0 - 300.0 * y(s, t)) as f32,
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

    /// A made-up dolphin that comes closer and turns its side to the camera
    /// while it kicks: what each piece does comes back all the same.
    #[test]
    fn a_slant_is_taken_away() {
        let long = [0.0, 0.0, 0.3, 0.2, 0.25, 0.12, 0.2];
        let swing: [f64; 7] = [0.0, 0.0, 12.0, 14.0, 20.0, 45.0, 36.0];
        let late = [0.0, 0.0, 0.1, 0.1, 0.05, -0.1, -0.2];
        let n = 90;
        let all: Vec<Vec<[f64; 2]>> = (0..n)
            .map(|t| {
                let t = f64::from(t);
                let mut at = [0.0; 2];
                let mut body = vec![at];
                for k in 2..7 {
                    let a = (swing[k] * (TAU * (t / 41.0 - late[k])).cos()).to_radians();
                    at = [
                        at[0] - long[k] / 1.07 * a.cos(),
                        at[1] - long[k] / 1.07 * a.sin(),
                    ];
                    body.push(at);
                }
                body
            })
            .collect();
        let mut tracks: Tracks = vec![vec![None; n as usize]; 10];
        for (k, s) in [0, 2, 3, 6, 4, 5].into_iter().enumerate() {
            for (t, body) in all.iter().enumerate() {
                let u = t as f64 / f64::from(n);
                let (size, slant) = (300.0 + 300.0 * u, (0.9 - 0.8 * u).cos());
                let shake = 1.5 * ((t * 7 + k * 13) as f64).sin();
                tracks[s][t] = Some(Place {
                    at: [
                        (900.0 + size * slant * body[k][0] + shake) as f32,
                        (400.0 - size * body[k][1] - shake) as f32,
                    ],
                    off: 1.5,
                    marked: false,
                });
            }
        }
        let names = crate::marks::SWIMMER.map(|s| s.name);
        let wave = solve(&tracks, 44.0, &names).unwrap();
        assert!((wave.beat - 41.0).abs() < 0.6, "{}", wave.beat);
        assert!((wave.slant[0] - 51.6).abs() < 6.0, "{:?}", wave.slant);
        for (k, p) in wave.pieces.iter().enumerate() {
            assert!(
                (p.up - swing[k + 2]).abs() < 2.5 && (p.down + swing[k + 2]).abs() < 2.5,
                "{p:?} {}",
                swing[k + 2]
            );
        }
    }
}
