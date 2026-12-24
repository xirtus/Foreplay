// SPDX-License-Identifier: MPL-2.0
//! The line itself: two stations a third of a mile apart, the curving, rising tunnel between them
//! and a tail beyond each end.
//!
//! The two tails are alike: level, bending left at the same rate. A train that has left the last
//! station can therefore be carried from the middle of the far tail to the middle of the near one
//! without anybody on board noticing, and the line runs round and round.

use crate::rails::{ahead, third_rail_unit, track_along};
use crate::station::{BENT, StationSpec, TRACK};
use crate::tunnel::{UNIT, UNITS, unit};
use crate::works::Works;
use bevy_math::{Affine3A, DMat3, DVec2, DVec3, Mat3, Vec3};
use foreplay_rail::alignment::Alignment;
use std::f64::consts::{FRAC_PI_2, PI};

#[derive(Clone, Debug, PartialEq)]
pub struct LineSpec {
    pub first: StationSpec,
    pub second: StationSpec,
    /// Middle of the second station from the first, on the plan: ahead, and to the left. The line
    /// leaves the first station along +X and enters the second along -Z.
    pub apart: DVec2,
    /// How much higher the second station lies.
    pub climb: f64,
    /// Radius of the bend between them, and of the tails.
    pub bend: f64,
    pub tail_bend: f64,
}

impl Default for LineSpec {
    fn default() -> Self {
        Self {
            first: StationSpec::default(),
            second: StationSpec {
                name: "LANTERN STREET".into(),
                street: 5.84,
                field: Vec3::new(0.17, 0.022, 0.020),
                band: Vec3::new(0.055, 0.115, 0.20),
                steel: Vec3::new(0.17, 0.045, 0.030),
                ..StationSpec::default()
            },
            apart: DVec2::new(300.0, 260.0),
            climb: 4.6,
            bend: 190.0,
            tail_bend: 150.0,
        }
    }
}

/// Curvature comes and goes over this length.
const EASE: f64 = 34.0;
/// Straight track beyond a platform before anything bends.
const LEAD: f64 = 30.0;
/// Length of a tail's bend.
const TAIL: f64 = 210.0;
/// Distance between the points the line is drawn through.
const STEP: f64 = 2.0;

/// The line drawn out. Distances run along its middle, between the two tracks.
#[derive(Clone, Debug)]
pub struct Line {
    pub way: Alignment,
    /// The tracks: the one on the +Z side, run towards the second station, and the other, run
    /// back. Both are drawn in the direction of the line.
    pub tracks: [Alignment; 2],
    /// Middles of the stations, along the line.
    pub stops: Vec<f64>,
    /// Middles of the tails: a train passing the second goes on from the first.
    pub round: [f64; 2],
    /// Where the second station stands.
    pub second: (DVec3, DMat3),
    pub halves: Vec<f64>,
    /// The line is a ring: this much at either end lies over the other end.
    pub over: f64,
}

/// A frame of the railway kit (z ahead, x left) as one of ours (x ahead, z right).
#[must_use]
pub fn ours(f: Affine3A) -> (DVec3, DMat3) {
    let t = ahead();
    (t * Vec3::from(f.translation).as_dvec3(), t * Mat3::from(f.matrix3).as_dmat3() * t.transpose())
}

impl Line {
    /// # Panics
    /// When the stations are too close together for the bend.
    #[must_use]
    pub fn new(s: &LineSpec) -> Self {
        let halves = [s.first.half_length(), s.second.half_length()];
        // a bend of a quarter turn on its own, to know how far it reaches
        let whole = s.bend * FRAC_PI_2 + EASE;
        let quarter = |t: f64| (t / EASE).min((whole - t) / EASE).clamp(0.0, 1.0) / s.bend;
        let walk = |long: f64, curve: &dyn Fn(f64) -> f64| {
            let (mut p, mut a) = (DVec2::ZERO, 0.0f64);
            let n = (long / 0.05).round() as usize;
            let d = long / n as f64;
            for i in 0..n {
                a += curve((i as f64 + 0.5) * d) * d * 0.5;
                p += DVec2::from_angle(a) * d;
                a += curve((i as f64 + 0.5) * d) * d * 0.5;
            }
            p
        };
        let reach = walk(whole, &quarter);
        let (before, after) = (s.apart.x - reach.x, s.apart.y - reach.y);
        assert!(before > halves[0] + LEAD * 0.3 && after > halves[1] + LEAD * 0.3, "no room for the bend");
        // curvature all along, from the far end of the first tail
        let first = TAIL + LEAD + halves[0];
        let second = first + before + whole + after;
        let long = second + halves[1] + LEAD + TAIL;
        let tail = |t: f64| (t / EASE).min((TAIL - t) / EASE).clamp(0.0, 1.0) / s.tail_bend;
        let curve = |t: f64| tail(t) + quarter(t - first - before) + tail(t - (long - TAIL));
        let (from, to) = (first + halves[0] + 8.0, second - halves[1] - 8.0);
        let high = |t: f64| {
            let q = ((t - from) / (to - from)).clamp(0.0, 1.0);
            // level at both ends, an even slope between
            let e = 0.16;
            let k = if q < e { q * q / (2.0 * e) } else if q > 1.0 - e { 1.0 - e - (1.0 - q).powi(2) / (2.0 * e) } else { q - e * 0.5 };
            s.climb * k / (1.0 - e)
        };
        let (mut p, mut a) = (DVec2::ZERO, 0.0f64);
        let fine = 40;
        let d = STEP / f64::from(fine);
        let n = (long / STEP).ceil() as usize;
        let mut plan = vec![(p, a)];
        for i in 0..n * fine as usize {
            let c = curve((i as f64 + 0.5) * d) * d * 0.5;
            a += c;
            p += DVec2::from_angle(a) * d;
            a += c;
            if (i + 1) % fine as usize == 0 {
                plan.push((p, a));
            }
        }
        // the first station's middle becomes the origin, its track straight along +X
        let at = |t: f64| {
            let i = ((t / STEP) as usize).min(n - 1);
            let f = t / STEP - i as f64;
            (plan[i].0.lerp(plan[i + 1].0, f), plan[i].1 + (plan[i + 1].1 - plan[i].1) * f)
        };
        let (zero, turn) = at(first);
        let back = DVec2::from_angle(-turn);
        let place = |i: usize, side: f64| {
            let (q, a) = plan[i];
            let q = back.rotate(q - zero + DVec2::from_angle(a).perp() * side);
            // ahead and left on the plan are z and x in the railway kit
            Vec3::new(q.y as f32, high(i as f64 * STEP) as f32, q.x as f32)
        };
        let draw = |side: f64| Alignment::through(&(0..=n).map(|i| place(i, side)).collect::<Vec<_>>(), 9.0);
        let way = draw(0.0);
        let find = |goal: DVec3| {
            let far = |t: f64| ours(way.at(t as f32)).0.distance(goal);
            let mut t = (0..way.len() as usize).map(|i| i as f64).min_by(|a, b| far(*a).total_cmp(&far(*b))).unwrap_or(0.0);
            for d in [0.1, 0.01, 0.001] {
                t = (-12..=12).map(|k| t + f64::from(k) * d).min_by(|a, b| far(*a).total_cmp(&far(*b))).unwrap_or(t);
            }
            t
        };
        let there = DVec3::new(s.apart.x, s.climb, -s.apart.y);
        let stops = [find(DVec3::ZERO), find(there)];
        let round = [TAIL * 0.5, f64::from(way.len()) - (long / STEP).ceil() * STEP + long - TAIL * 0.5];
        let mut l = Self { tracks: [draw(-TRACK), draw(TRACK)], stops: stops.to_vec(), round, second: (there, DMat3::from_rotation_y(FRAC_PI_2)), halves: halves.to_vec(), over: 0.0, way };
        // both at the start of the same kind of tunnel unit, so that the lamps stay where they are
        let all = l.bores();
        let (a, b) = (all[0], all[2]);
        let count = |b: (f64, f64)| ((b.1 - b.0) / UNIT).round().max(1.0);
        let place = |b: (f64, f64), i: f64| b.0 + (b.1 - b.0) * i / count(b);
        let i = ((round[0] - a.0) / (a.1 - a.0) * count(a)).round();
        let j = ((round[1] - b.0) / (b.1 - b.0) * count(b)).round();
        let j = j + (i - j).rem_euclid(UNITS as f64);
        l.round = [place(a, i), place(b, j)];
        l
    }

    /// A ring of radius `r` bending left, with one station `half` long to either side of its middle
    /// at the origin, where the track runs along +X.
    #[must_use]
    pub fn ring(r: f64, half: f64) -> Self {
        let over = 90.0;
        let reach = PI * r + over;
        let n = (reach / STEP).ceil() as i32;
        let draw = |side: f64| Alignment::through(&(-n..=n).map(|i| {
            let a = f64::from(i) * reach / f64::from(n) / r;
            Vec3::new((r - (r - side) * a.cos()) as f32, 0.0, ((r - side) * a.sin()) as f32)
        }).collect::<Vec<_>>(), 9.0);
        let way = draw(0.0);
        let long = f64::from(way.len());
        // the drawn line cuts the corners by a hair
        let scale = long / (2.0 * reach);
        let turn = PI * r * scale;
        // where the drawn line crosses the plane through the station's middle and the ring's
        let cross = |s: f64| {
            let near = |s: f64| ours(way.at(s as f32)).0.x;
            let (mut a, mut c) = (s - 2.0, s + 2.0);
            let up = near(c) > near(a);
            for _ in 0..40 {
                let m = (a + c) * 0.5;
                if (near(m) < 0.0) == up { a = m } else { c = m }
            }
            (a + c) * 0.5
        };
        let mid = cross(long * 0.5);
        let round = [cross(mid - turn), cross(mid + turn)];
        Self { tracks: [draw(-TRACK), draw(TRACK)], stops: vec![mid], round, second: (DVec3::ZERO, DMat3::IDENTITY), halves: vec![half], over: over * scale, way }
    }

    #[must_use]
    pub fn len(&self) -> f64 {
        f64::from(self.way.len())
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.way.is_empty()
    }

    /// Frame on the line in our axes: x ahead, y up, z to the right.
    #[must_use]
    pub fn at(&self, s: f64) -> (DVec3, DMat3) {
        ours(self.way.at(s as f32))
    }

    /// Stretches of tunnel: before, between and after the stations.
    #[must_use]
    pub fn bores(&self) -> Vec<(f64, f64)> {
        let mut from = self.over;
        let mut out = Vec::new();
        for (s, h) in self.stops.iter().zip(&self.halves) {
            out.push((from, s - h));
            from = s + h;
        }
        out.push((from, self.len() - self.over));
        out
    }

    /// Units in a stretch of tunnel; in a ring whole sets of them, so that the ends match.
    #[must_use]
    pub fn units_in(&self, long: f64) -> usize {
        let n = (long / UNIT).round().max(1.0) as usize;
        if self.over > 0.0 { n.next_multiple_of(UNITS) } else { n }
    }

    /// Every ten feet of tunnel: which of the [`UNITS`] kinds, and where.
    #[must_use]
    pub fn units(&self) -> Vec<(usize, DVec3, DMat3)> {
        let mut out = Vec::new();
        for (a, b) in self.bores() {
            let n = self.units_in(b - a);
            let step = (b - a) / n as f64;
            for i in 0..n {
                let s = a + i as f64 * step;
                // carried by its ends, and standing upright whatever the track does
                let (p, q) = (self.at(s).0, self.at(s + step).0);
                let x = (q - p).normalize();
                let z = x.cross(DVec3::Y).normalize();
                out.push((i % UNITS, p, DMat3::from_cols(x, z.cross(x), z)));
            }
        }
        out
    }
}

/// Tunnels, tracks and third rails of the whole line. Stations and trains are not in it.
#[must_use]
pub fn works(l: &Line) -> Works {
    let mut w = Works::default();
    let units = l.units();
    for k in 0..UNITS {
        w.set(&unit(k), units.iter().filter(|u| u.0 == k).map(|u| (u.1, u.2)));
    }
    for (i, t) in l.tracks.iter().enumerate() {
        w.append(&track_along(t, 0.0, t.len()), DVec3::ZERO, 0.0);
        let long = BENT * 2.0;
        let n = (f64::from(t.len()) / long) as usize;
        let side = if i == 0 { -1.0 } else { 1.0 };
        w.set(&third_rail_unit(long, side), (0..n).map(|k| ours(t.chord(((k as f64 + 0.5) * long) as f32, (long * 0.5) as f32))));
    }
    w
}
