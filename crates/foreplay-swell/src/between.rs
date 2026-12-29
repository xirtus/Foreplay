// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Animals take 60 steps a second; a screen shows them at its own pace, and
//! never quite evenly. Drawn as the last step left them they stand still for a
//! picture and hop in the next. So each keeps its last two steps, and is drawn
//! where it is between them.

use crate::look::Bone;
use bevy_math::{Quat, Vec3};

/// Further than this in one step (m) nobody swims or flies: it was put there.
const PUT: f32 = 0.9;

/// The bones of one animal in its last two steps.
#[derive(Clone, Debug, Default)]
pub struct Between {
    was: Vec<Bone>,
    now: Vec<Bone>,
    at: [Vec3; 2],
    body: usize,
}

impl Between {
    /// Another step has left it at `at`, in the body of that number.
    pub fn step(&mut self, at: Vec3, body: usize, bones: impl FnOnce(&mut Vec<Bone>)) {
        std::mem::swap(&mut self.was, &mut self.now);
        self.now.clear();
        bones(&mut self.now);
        self.at = [self.at[1], at];
        if self.was.len() != self.now.len() || body != self.body || self.at[0].distance(at) > PUT {
            self.was.clone_from(&self.now);
            self.at[0] = at;
        }
        self.body = body;
    }

    /// Where it is, `t` of the way from one step to the other.
    #[must_use]
    pub fn at(&self, t: f32) -> Vec3 {
        self.at[0].lerp(self.at[1], t.clamp(0.0, 1.0))
    }

    /// The body it is in.
    #[must_use]
    pub fn body(&self) -> usize {
        self.body
    }

    /// Adds its bones as they are then.
    pub fn show(&self, t: f32, out: &mut Vec<Bone>) {
        let t = t.clamp(0.0, 1.0);
        out.extend(self.was.iter().zip(&self.now).map(|(a, b)| {
            let turn = Quat::from_array(a[0]).lerp(Quat::from_array(b[0]), t);
            let add = Vec3::new(a[1][0], a[1][1], a[1][2]).lerp(Vec3::new(b[1][0], b[1][1], b[1][2]), t);
            [turn.to_array(), add.extend(b[1][3]).to_array()]
        }));
    }
}

/// Something that is stepped more seldom than drawn, or together with others:
/// how fast it goes, read off its own way.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pace {
    last: Option<Vec3>,
    pub vel: Vec3,
}

impl Pace {
    pub fn step(&mut self, at: Vec3, dt: f32) {
        let vel = self.last.map_or(Vec3::ZERO, |l| (at - l) / dt);
        self.vel = if vel.length() < 40.0 { vel } else { Vec3::ZERO };
        self.last = Some(at);
    }
}

/// How suddenly the bones of an animal move, for the tests of all of them.
#[cfg(all(test, feature = "surfer"))]
#[derive(Clone, Debug, Default)]
pub(crate) struct Jerks(std::collections::VecDeque<Vec<Vec3>>);

#[cfg(all(test, feature = "surfer"))]
impl Jerks {
    /// By how much the hardest push (m/s²) of three steps ago is more than twice those round it.
    pub fn step(&mut self, pose: &foreplay_fauna::Pose, dt: f32) -> f32 {
        let q = &mut self.0;
        // a place on every bone, and two beside it that show how it turns
        q.push_back(pose.joints.iter().flat_map(|(turn, p)| [*p, *p + *turn * Vec3::Z * 0.1, *p + *turn * Vec3::X * 0.1]).collect());
        // put somewhere else, or in another body: a new start
        if q.len() > 1 && (q[q.len() - 2].len() != q[q.len() - 1].len() || q[q.len() - 2][0].distance(q[q.len() - 1][0]) > PUT) {
            q.drain(..q.len() - 1);
        }
        if q.len() < 9 {
            return 0.0;
        }
        let push = |m: usize, k: usize| (q[m][k] - q[m - 1][k] * 2.0 + q[m - 2][k]).length() / (dt * dt);
        let most = (0..q[0].len()).map(|k| push(5, k) - 2.0 * push(2, k).max(push(3, k)).max(push(7, k)).max(push(8, k))).fold(0.0, f32::max);
        q.pop_front();
        most
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On screens of 50 to 165 pictures a second, each a little late or early,
    /// something that goes evenly is drawn going evenly.
    #[test]
    fn what_goes_evenly_is_drawn_so() {
        let step = 1.0 / 60.0;
        for rate in [50.0f32, 60.0, 90.0, 120.0, 165.0] {
            let mut b = Between::default();
            let (mut n, mut clock, mut last) = (0, 0.0f32, None);
            for k in 0..600 {
                let dt = (1.0 + 0.2 * (k as f32 * 2.4).sin()) / rate;
                clock += dt;
                while (n as f32 + 1.0) * step <= clock {
                    n += 1;
                    let at = Vec3::X * (8.0 * n as f32 * step);
                    let turn = Quat::from_rotation_y(2.0 * n as f32 * step);
                    // the same turn, told the other way round every second time
                    let turn = if n % 2 == 0 { turn } else { -turn };
                    b.step(at, 0, |o| o.push([turn.to_array(), at.extend(0.0).to_array()]));
                }
                let mut out = Vec::new();
                b.show(clock / step - n as f32, &mut out);
                let Some(one) = out.first() else { continue };
                let (x, turn) = (one[1][0], Quat::from_array(one[0]));
                if let Some((was, turned)) = last.replace((x, turn)).filter(|_| n > 3) {
                    let (gone, round): (f32, f32) = (x - was, turn.angle_between(turned));
                    assert!((gone / dt - 8.0).abs() < 0.2, "at {rate} a second it went {} m/s", gone / dt);
                    assert!((round / dt - 2.0).abs() < 0.2, "at {rate} a second it turned {}", round / dt);
                }
            }
        }
    }

    #[test]
    fn who_is_put_somewhere_else_is_there_at_once() {
        let mut b = Between::default();
        for at in [Vec3::ZERO, Vec3::X * 0.1, Vec3::X * 30.0] {
            b.step(at, 0, |o| o.push([Quat::IDENTITY.to_array(), at.extend(0.0).to_array()]));
        }
        assert_eq!(b.at(0.0), Vec3::X * 30.0);
        b.step(Vec3::X * 30.1, 0, |o| o.push([Quat::IDENTITY.to_array(), [30.1, 0.0, 0.0, 0.0]]));
        assert!((b.at(0.5).x - 30.05).abs() < 1e-3);
    }
}
