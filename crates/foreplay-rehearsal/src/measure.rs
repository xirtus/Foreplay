// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What a move is like, in numbers: size, timing, effort, what touches the
//! ground, and how much of it our own moves already cover.

use bevy_math::{Quat, Vec3};
use foreplay_motion::comfort::Body;
use foreplay_motion::skeleton::{Clip, Globals, Skeleton};

/// Hands, feet, head: what a viewer follows.
pub const TIPS: [&str; 5] = ["LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head"];

#[derive(Clone, Debug, Default)]
pub struct Card {
    pub seconds: f32,
    /// Seconds per repeat and how alike the repeats are (1 = the same).
    pub beat: Option<(f32, f32)>,
    /// Metres per second over the ground, and up at the fastest.
    pub speed: f32,
    pub rise: f32,
    /// Hips over the lowest point of the body: least, middle, most.
    pub hips: [f32; 3],
    /// Degrees the trunk leans from upright, on average.
    pub lean: f32,
    /// Top speed of each of `TIPS` (m/s, against the hips) and when, 0 to 1.
    pub tips: [(f32, f32); 5],
    /// Share of the time each foot stands still on something.
    pub planted: [f32; 2],
    /// Worst strain and the joint that has it; 1 is the end of its range.
    pub strain: (f32, String),
    /// Share of the frames our own moves come near.
    pub covered: f32,
    /// Three moments that tell the move: start, fastest, end.
    pub keys: [usize; 3],
}

pub fn globals(sk: &Skeleton, clip: &Clip) -> Vec<Globals> {
    (0..clip.len()).map(|i| { let mut g = Globals::default(); sk.fk(clip.root[i], &clip.rot[i], &mut g); g }).collect()
}

/// Joint places seen from the hips, turned to face ahead, for comparing poses.
pub fn shape(g: &Globals, ids: &[usize]) -> Vec<Vec3> {
    let f = g.rot[0] * Vec3::Z;
    // Lying down, the way from hips to head says where the body points.
    let ahead = if f.y.abs() < 0.8 { f } else { g.rot[0] * Vec3::Y * -f.y.signum() };
    let back = Quat::from_rotation_y(-ahead.x.atan2(ahead.z));
    ids.iter().map(|j| back * (g.pos[*j] - g.pos[0])).collect()
}

/// Number of canonical body joints compared by [`Ours`].
pub const POSE_JOINTS: usize = 10;

/// Poses of our own moves, stored flat in a single contiguous buffer (`0` per-pose heap allocs).
pub struct Ours {
    pub ids: [usize; POSE_JOINTS],
    poses: Vec<[Vec3; POSE_JOINTS]>,
}

#[inline]
fn shape_arr(g: &Globals, ids: &[usize; POSE_JOINTS]) -> [Vec3; POSE_JOINTS] {
    let f = g.rot[0] * Vec3::Z;
    // Lying down, the way from hips to head says where the body points.
    let ahead = if f.y.abs() < 0.8 { f } else { g.rot[0] * Vec3::Y * -f.y.signum() };
    let back = Quat::from_rotation_y(-ahead.x.atan2(ahead.z));
    std::array::from_fn(|i| back * (g.pos[ids[i]] - g.pos[0]))
}

impl Ours {
    pub fn new(sk: &Skeleton) -> Ours {
        use foreplay_motion::{combat, own};
        const NAMES: [&str; POSE_JOINTS] = [
            "Head", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand",
            "LeftShin", "RightShin", "LeftFoot", "RightFoot", "Chest",
        ];
        let ids: [usize; POSE_JOINTS] = NAMES.map(|n| sk.find(&[n]).unwrap());
        let mut o = Ours { ids, poses: vec![] };
        let db = own::database(&own::Style::default());
        let mut g = Globals::default();
        for f in db.frames.iter().step_by(4) {
            sk.fk(f.hips, &f.rot, &mut g);
            o.add(&g);
        }
        let (body, rig) = combat::body();
        let mut frame = combat::Frame::default();
        for arms in combat::Arms::ALL {
            for (blow, high) in combat::repertoire(arms) {
                for left in [true, false] {
                    let m = combat::Move::new(blow, arms, combat::Target::at(0.9, (high[0] + high[1]) * 0.5), left, None);
                    let end = m.end;
                    for i in 0..(end * 15.0) as usize {
                        m.at(i as f32 / 15.0, 0.0, &body, &rig, &mut frame);
                        o.add(&frame.globals);
                    }
                }
            }
        }
        o
    }

    pub fn add(&mut self, g: &Globals) {
        let s = shape_arr(g, &self.ids);
        if self.poses.is_empty() || self.near_sum(&s) > 0.05 * POSE_JOINTS as f32 {
            self.poses.push(s);
        }
    }

    #[inline]
    fn near_sum(&self, s: &[Vec3; POSE_JOINTS]) -> f32 {
        let mut best = f32::MAX;
        for p in &self.poses {
            let mut d = 0.0f32;
            for i in 0..POSE_JOINTS {
                d += p[i].distance(s[i]);
                if d >= best {
                    break;
                }
            }
            if d < best {
                best = d;
            }
        }
        best
    }

    /// Mean distance per joint to the nearest pose we have, metres.
    pub fn near(&self, s: &[Vec3]) -> f32 {
        if let Ok(arr) = <&[Vec3; POSE_JOINTS]>::try_from(s) {
            return self.near_sum(arr) / POSE_JOINTS as f32;
        }
        let mut best = f32::MAX;
        for p in &self.poses {
            let mut d = 0.0;
            for (a, b) in p.iter().zip(s) {
                d += a.distance(*b);
                if d >= best { break }
            }
            best = best.min(d);
        }
        best / self.ids.len() as f32
    }
}

/// How close one of our poses must be to count as covered, metres per joint.
pub const NEAR: f32 = 0.12;

pub fn card(sk: &Skeleton, clip: &Clip, body: &Body, ours: &Ours) -> Card {
    let gl = globals(sk, clip);
    let n = gl.len();
    if n == 0 {
        return Card::default();
    }
    let fps = if clip.fps.is_finite() && clip.fps > 0.0 { clip.fps } else { 30.0 };
    let tip = TIPS.map(|t| sk.find(&[t]).unwrap());
    let feet = [("LeftFoot", "LeftToeBase"), ("RightFoot", "RightToeBase")].map(|(a, b)| [sk.find(&[a]).unwrap(), sk.find(&[b]).unwrap()]);
    let mut c = Card { seconds: n as f32 / fps, ..Default::default() };
    let go = clip.root[n - 1] - clip.root[0];
    c.speed = Vec3::new(go.x, 0.0, go.z).length() / c.seconds;
    let mut hips: Vec<f32> = gl.iter().map(|g| g.pos[0].y - g.pos.iter().map(|p| p.y).fold(f32::MAX, f32::min)).collect();
    hips.sort_by(f32::total_cmp);
    c.hips = [hips[n / 20], hips[n / 2], hips[n - 1 - n / 20]];
    let chest = sk.find(&["Chest"]).unwrap();
    c.lean = gl.iter().map(|g| (g.pos[chest] - g.pos[0]).normalize().y.clamp(-1.0, 1.0).acos().to_degrees()).sum::<f32>() / n as f32;
    let mut busy = vec![0.0f32; n];
    for i in 1..n.saturating_sub(1) {
        // Two frames apart, so one noisy key does not make a record.
        for (k, t) in tip.iter().enumerate() {
            let v = ((gl[i + 1].pos[*t] - gl[i + 1].pos[0]) - (gl[i - 1].pos[*t] - gl[i - 1].pos[0])).length() * fps * 0.5;
            if v > c.tips[k].0 { c.tips[k] = (v, i as f32 / n as f32) }
            busy[i] += v;
        }
        c.rise = c.rise.max((gl[i + 1].pos[0].y - gl[i - 1].pos[0].y) * fps * 0.5);
        for k in 0..2 {
            if feet[k].iter().any(|j| gl[i + 1].pos[*j].distance(gl[i - 1].pos[*j]) * fps * 0.5 < 0.25) { c.planted[k] += 1.0 / n as f32 }
        }
    }
    for g in &gl {
        for j in 1..sk.len() {
            let p = body.pain(g, j);
            if p > c.strain.0 { c.strain = (p, sk.names[j].clone()) }
        }
    }
    let shapes: Vec<[Vec3; POSE_JOINTS]> = gl.iter().map(|g| shape_arr(g, &ours.ids)).collect();
    let near = shapes.iter().step_by(2).filter(|s| ours.near_sum(s) < NEAR * POSE_JOINTS as f32).count();
    c.covered = near as f32 / n.div_ceil(2) as f32;
    c.beat = beat(&shapes, fps);
    let top = (0..n).max_by(|a, b| busy[*a].total_cmp(&busy[*b])).unwrap_or(0);
    c.keys = [0, top, n - 1];
    c
}

/// The shortest time after which the whole pose comes back.
fn beat(s: &[[Vec3; POSE_JOINTS]], fps: f32) -> Option<(f32, f32)> {
    let n = s.len();
    if n == 0 { return None }
    let apart = |a: &[Vec3; POSE_JOINTS], b: &[Vec3; POSE_JOINTS]| a.iter().zip(b).map(|(x, y)| x.distance_squared(*y)).sum::<f32>();
    let mut mean = [Vec3::ZERO; POSE_JOINTS];
    for p in s { for (m, x) in mean.iter_mut().zip(p) { *m += *x / n as f32 } }
    let spread = s.iter().map(|p| apart(p, &mean)).sum::<f32>() / n as f32;
    if spread < 1e-3 { return None }
    let like = |k: usize| 1.0 - (0..n - k).map(|i| apart(&s[i], &s[i + k])).sum::<f32>() / (n - k) as f32 / (2.0 * spread);
    let from = (0.3 * fps) as usize;
    let to = (n * 2 / 3).min((4.0 * fps) as usize);
    let v: Vec<f32> = (from..to).map(like).collect();
    let best = v.iter().copied().fold(f32::MIN, f32::max);
    if best < 0.6 { return None }
    let k = (1..v.len().saturating_sub(1)).find(|i| v[*i] >= v[i - 1] && v[*i] >= v[i + 1] && v[*i] > best - 0.05)?;
    Some(((k + from) as f32 / fps, v[k]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_motion::own;

    #[test]
    fn empty_clip_card_returns_finite_default() {
        let sk = own::skeleton();
        let body = Body::human(&sk);
        let ours = Ours::new(&sk);
        let empty = Clip {
            fps: 30.0,
            root: vec![],
            rot: vec![],
        };
        let c = card(&sk, &empty, &body, &ours);
        assert_eq!(c.seconds, 0.0);
        assert!(c.speed.is_finite() && c.lean.is_finite() && c.covered.is_finite());
        assert_eq!(c.keys, [0, 0, 0]);
    }
}
