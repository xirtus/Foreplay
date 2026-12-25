// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Dolphins. Most swim inside the wall of the wave, beside whoever rides it;
//! two race along in front of it and leap. The animals are Fauna's bottlenose
//! dolphins, body, colours and tail beat; only their way is chosen here.

use crate::between::Between;
use crate::look::{AIR_EYES, Bone, Corner, EACH, Hung, packed};
use crate::sheet::{LIP, TROUGH};
use crate::wave::{Wave, ease};
use bevy_math::Vec3;
use foreplay_fauna::dolphin::BOTTLENOSE;
use foreplay_fauna::{Body, Pose};
use foreplay_fauna::swim::Swimmer;

/// Wet skin, for the picture.
const WET: f32 = 3.0;
/// How far inside the skin of the wave the middle of an animal stays (m).
const DEEP: f32 = 0.80;
/// One leap and the swim to the next (s), and the part of it in the air.
const LEAP: f32 = 3.1;
const FLIGHT: f32 = 0.98;

/// A splash where one broke the surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Splash {
    pub at: Vec3,
    pub vel: Vec3,
}

#[derive(Clone, Debug)]
struct Dolphin {
    swimmer: Swimmer,
    /// Its own beat, so that no two do the same.
    own: f32,
    leaps: bool,
    aloft: bool,
    last: Option<Vec3>,
    /// Which way it points, and will point.
    way: Vec3,
    goes: Vec3,
    /// How far it is from beside the rider and from the still sea, as asked
    /// and as it swims: tonnes of animal do not follow every ripple.
    lies: Option<[Vec3; 2]>,
    seen: Between,
}

#[derive(Clone)]
#[allow(missing_debug_implementations)]
pub struct Pod {
    body: Body,
    all: Vec<Dolphin>,
}

impl Pod {
    /// `inside` in the wall and `out` leaping in front.
    #[must_use]
    pub fn new(inside: usize, out: usize) -> Self {
        let body = BOTTLENOSE.grow();
        let all = (0..inside + out)
            .map(|k| {
                let own = k as f32 * 2.399;
                Dolphin { swimmer: BOTTLENOSE.swimmer(Vec3::ZERO, std::f32::consts::FRAC_PI_2, own), own, leaps: k >= inside, aloft: false, last: None, way: Vec3::X, goes: Vec3::X, lies: None, seen: Between::default() }
            })
            .collect::<Vec<_>>();
        Self { body, all }
    }

    /// Where dolphin `k` is to be at `t`, `beside` that place along the crest, but for its leap.
    fn place(d: &Dolphin, k: usize, w: &Wave, beside: f32, t: f32) -> Vec3 {
        let o = d.own;
        if d.leaps {
            let x = beside + 6.5 + 2.6 * (o * 1.7).sin() + 1.5 * (t * 0.23 + o).sin();
            let z = w.spot(x, 176.0, t).at.z + 5.0 + 1.4 * (o * 0.9).cos() + 0.8 * (t * 0.31 + o).sin();
            let sea = {
                let r = w.nearest(Vec3::new(x, 0.0, z), t, None);
                w.spot(x, r, t).at.y
            };
            return Vec3::new(x, sea - 0.10, z);
        }
        // in the wall: they pass each other slowly, up and down the face
        // every second one further in, so that those that pass do not touch
        let further = 1.0 * (k % 2) as f32;
        let x = beside + 1.6 + 2.5 * k as f32 + 1.3 * (t * 0.27 + o).sin();
        let share = 0.46 + 0.20 * (t * 0.61 + o * 1.9).sin() + 0.08 * (t * 1.13 + o).sin();
        let r = {
            // rungs are a hand apart: it goes smoothly from one to the next
            let r = crate::ride::Ride::rung_at(w, x, t, share);
            let high = |r: f32| w.point(x, r, t).y;
            let (low, top) = (high(TROUGH as f32), high(LIP as f32));
            let (a, b) = (high(r), high(r + 1.0));
            r + ((a - low - (top - low) * share) / (a - b).max(1e-3)).clamp(0.0, 1.0)
        };
        let s = w.spot(x, r, t);
        inside(w, s.at - s.normal * (DEEP + 0.25 * (0.5 + 0.5 * (o * 3.1).sin())), t, DEEP) - Vec3::Z * further
    }

    /// How high over the sea a leaper is: up, over and in again, then along under the surface.
    fn leap(beat: f32) -> f32 {
        if beat < FLIGHT {
            return 0.5 * 9.81 * beat * (FLIGHT - beat);
        }
        // it goes on down as fast as it fell in, and comes out as fast as it leaps
        let (left, long) = (LEAP - beat, LEAP - FLIGHT);
        let dive = (beat - FLIGHT) * left / long;
        -0.5 * 9.81 * FLIGHT * dive / (1.0 + 8.0 * dive / long)
    }

    /// On by `dt`. `beside` is where along the crest the rider is.
    pub fn step(&mut self, w: &Wave, beside: f32, t: f32, dt: f32, mut splash: impl FnMut(Splash)) {
        for (k, d) in self.all.iter_mut().enumerate() {
            let to = Self::place(d, k, w, beside, t);
            let from = Vec3::X * beside;
            let [_, lies] = d.lies.insert(match d.lies {
                Some([soon, lies]) => {
                    let soft = 1.0 - (-dt * 7.0).exp();
                    let soon = soon + (to - from - soon) * soft;
                    [soon, lies + (soon - lies) * soft]
                }
                None => [to - from; 2],
            });
            let mut p = from + *lies;
            if d.leaps {
                p.y += Self::leap((t + d.own).rem_euclid(LEAP));
            }
            let flow = {
                let r = w.nearest(p, t, None);
                w.spot(p.x, r, t).flow
            };
            let last = d.last.replace(p).unwrap_or(p);
            let vel = (p - last) / dt.max(1e-4);
            // the first step, or a new ride somewhere else: no speed can be read off that
            let vel = if vel.length() > 30.0 || vel.length() < 0.5 { Vec3::X * w.peel } else { vel };
            // it points where it goes through the water, which rises in the wall
            let way = if d.leaps { vel } else { vel - flow * 0.22 };
            // the water beside it may be another part of the wave from step to step
            let soft = 1.0 - (-dt * 12.0).exp();
            d.goes = d.goes.lerp(way, soft);
            d.way = d.way.lerp(d.goes, soft);
            let to = d.way.normalize_or(Vec3::X);
            let s = &mut d.swimmer;
            s.aloft = d.aloft;
            // Fauna's own step keeps the tail beating; the way is ours
            s.step(dt, s.at + to * 40.0, true);
            s.at = p;
            s.yaw = to.x.atan2(to.z);
            s.tilt = to.y.clamp(-0.95, 0.95).asin();
            s.speed = s.stroke.fast * 0.9;
            let aloft = d.leaps && (t + d.own).rem_euclid(LEAP) < FLIGHT;
            if aloft != d.aloft {
                splash(Splash { at: p, vel });
                d.aloft = aloft;
            }
            d.seen.step(p, 0, |out| hang(&d.swimmer.pose(), &self.body.rest, out));
        }
    }

    /// One animal at rest: its skin, with the bones it hangs on, and the triangles.
    #[must_use]
    pub fn skin(&self) -> (Vec<Hung>, Vec<u32>) {
        let mut hung: Vec<Hung> = self
            .body
            .vertices
            .iter()
            .map(|v| Hung { skin: Corner { at: v.pos.to_array(), normal: v.normal.to_array(), colour: v.colour.to_array(), kind: WET }, bones: v.bones, weights: v.weights, grain: packed(v.grain) })
            .collect();
        let mut tris = self.body.indices.clone();
        crate::sight::see(&self.body, &AIR_EYES, &mut hung, &mut tris);
        (hung, tris)
    }

    #[cfg(test)]
    pub(crate) fn poses(&self) -> Vec<Pose> {
        self.all.iter().map(|d| d.swimmer.pose()).collect()
    }

    /// Where the bones of all of them are, [`EACH`] for every one, `t` of the
    /// way from the step before the last to the last one.
    #[must_use]
    pub fn bones(&self, t: f32) -> Vec<Bone> {
        let mut out = Vec::with_capacity(self.all.len() * EACH);
        for d in &self.all {
            d.seen.show(t, &mut out);
        }
        out
    }
}

/// Adds the [`EACH`] bones of one animal: a turn, and what to add after it.
pub(crate) fn hang(pose: &Pose, rest: &[Vec3], out: &mut Vec<Bone>) {
    let mut bones = [[[0.0, 0.0, 0.0, 1.0], [0.0; 4]]; EACH];
    for ((to, (turn, start)), rest) in bones.iter_mut().zip(&pose.joints).zip(rest) {
        *to = [turn.to_array(), (*start - *turn * *rest).extend(0.0).to_array()];
    }
    out.extend(bones);
}

/// `p`, or the nearest place at least `deep` under the skin.
fn inside(w: &Wave, mut p: Vec3, t: f32, deep: f32) -> Vec3 {
    for _ in 0..3 {
        let s = w.spot(p.x, w.nearest(p, t, None), t);
        let out = (p - s.at).dot(s.normal) + deep;
        if out <= 0.0 {
            break;
        }
        p -= s.normal * out * (0.6 + 0.4 * ease(0.0, 1.0, out));
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn they_stay_in_the_water_and_leap_in_front() {
        let w = Wave::default();
        let mut pod = Pod::new(4, 2);
        let (mut t, dt, mut splashes) = (10.0f32, 1.0 / 60.0, 0);
        let (mut high, mut closest) = (0.0f32, f32::MAX);
        let mut was: Vec<Vec3> = Vec::new();
        while t < 25.0 {
            pod.step(&w, w.peel * t - 4.0, t, dt, |_| splashes += 1);
            for (k, d) in pod.all.iter().enumerate() {
                let p = d.swimmer.at;
                let s = w.spot(p.x, w.nearest(p, t, None), t);
                let over = (p - s.at).dot(s.normal);
                if d.leaps {
                    high = high.max(over);
                } else {
                    assert!(over < -0.35, "dolphin {k} is {over} m out of the wall at {t}");
                }
                if let Some(q) = was.get(k) {
                    assert!((p - *q).length() < 0.7, "dolphin {k} jumped {} m in a frame", (p - *q).length());
                }
            }
            for i in 0..4 {
                for j in 0..i {
                    let off = pod.all[i].swimmer.at - pod.all[j].swimmer.at;
                    // longer than high or wide
                    let near = Vec3::new(off.x / 2.0, off.y / 0.5, off.z / 0.5).length();
                    closest = closest.min(near);
                }
            }
            was = pod.all.iter().map(|d| d.swimmer.at).collect();
            t += dt;
        }
        assert!(closest > 1.0, "two dolphins touch: {closest}");
        assert!(high > 0.7 && splashes >= 12, "{high} m high, {splashes} splashes");
        // the bones put a point of the skin where Fauna puts it
        assert!(pod.body.rest.len() <= EACH && pod.body.muscles.is_empty());
        let (skin, _) = pod.skin();
        let (bones, theirs) = (pod.bones(1.0), pod.body.posed(&pod.all[1].swimmer.pose()));
        for (v, w) in skin.iter().zip(&theirs).step_by(977) {
            let p: Vec3 = (0..4)
                .map(|k| {
                    let [q, add] = bones[EACH + usize::from(v.bones[k])];
                    (bevy_math::Quat::from_array(q) * Vec3::from(v.skin.at) + Vec3::new(add[0], add[1], add[2])) * v.weights[k]
                })
                .sum();
            assert!(p.distance(w.0) < 1e-3, "{p} is not {}", w.0);
        }
    }
}
