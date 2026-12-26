//! The lids of a bird, which slide over the ball in its socket.
//!
//! A bird does not blink as we do. A third lid sweeps over the clear front of
//! its eye from the side of the bill and back; the lower lid comes up when it
//! dozes; and in many the upper one comes down only a little way. Birds have no
//! muscles of an eyebrow: what looks like one is feathers and bone.
//!
//! Which lid moves when follows Morris and Parsons 2023, "The Various Ways in
//! Which Birds Blink" (doi:10.3390/ani13233656, CC BY 4.0): a chicken's upper
//! lid comes down in part, the third lid blinks mostly as the head moves, and
//! hens shut it with every peck, just before the bill arrives. How long it
//! takes was measured on great-tailed grackles, not on chickens (Yorzinski
//! 2020, doi:10.1098/rsbl.2020.0786): 0.067 s, and a third of their quick
//! looks come without one. How often a bird at rest blinks, how fast it falls
//! asleep and how far its upper lid comes down are estimates.

use crate::coat::smooth;
use crate::seabird::{Kind, gazing};
use crate::shape::{luck, spots};
use bevy_math::{Quat, Vec3, vec2, vec3};
use std::f32::consts::PI;

/// Seconds from open over shut to open again.
const SWEEP: f32 = 0.067;
/// How far round the ball a lid reaches, in radians.
const WIDE: f32 = 1.75;

/// Which of the three, in the order of their bones.
pub const THIRD: usize = 0;
pub const LOWER: usize = 1;
pub const UPPER: usize = 2;

impl Kind {
    /// The middle of the shells its lids are, how far it lies ahead of the
    /// middle of the ball, and their radius: they clear the front of the eye,
    /// which stands out, and go under the ring round it.
    fn shell(&self) -> [f32; 2] {
        let eye = self.sight(7).anatomy;
        let front = 1.012 * eye.outer_point(Vec3::Z).0.z * self.ball / eye.globe_radius;
        let (r, h, _) = self.lid.at(0.5 * PI, 0.22, self.ball, self.open);
        let ahead = (front * front - r * r - h * h) / (2.0 * (front - h).max(0.02 * self.ball));
        let need = 1.03 * self.open * (1.0 + self.lid.corners[0].max(self.lid.corners[1]));
        let ahead = ahead.clamp(0.0, (front - need).max(0.0));
        [ahead, front - ahead]
    }

    /// Where the lids of an eye hinge.
    #[must_use]
    pub fn hinge(&self, (at, n): (Vec3, Vec3)) -> Vec3 {
        at + n * self.shell()[0]
    }

    /// How far from the gaze a lid waits, out of sight in the socket.
    fn tucked(&self) -> f32 {
        let r = self.open * (1.0 + self.lid.corners[0].max(self.lid.corners[1]));
        (r / self.shell()[1]).min(0.98).asin() + 0.12
    }

    /// From where a lid comes: seen from the middle of the ball, in the frame
    /// of an eye that looks along `n`.
    fn from(n: Vec3, lid: usize) -> Vec3 {
        let [x, y] = gazing(n);
        match lid {
            THIRD => x,
            LOWER => -y,
            _ => y,
        }
    }

    /// The turn that shuts a lid so far, 0..1, about its hinge.
    #[must_use]
    pub fn winked(&self, n: Vec3, lid: usize, shut: f32) -> Quat {
        let far = self.tucked() + if lid == THIRD { 0.98 * self.tucked() } else { 0.72 };
        Quat::from_axis_angle(Self::from(n, lid).cross(n).normalize(), shut * far)
    }

    /// A place on a lid that is open: `u` along its edge, `v` from the edge
    /// into the socket, 0..1. With its colour.
    #[must_use]
    pub fn lidded(&self, eye: (Vec3, Vec3), lid: usize, u: f32, v: f32) -> (Vec3, Vec3) {
        let (at, n) = (self.hinge(eye), eye.1);
        let from = Self::from(n, lid);
        let along = from.cross(n);
        let a = (u - 0.5) * 2.7;
        // The free edge bends round the ball a little.
        let b = self.tucked() + WIDE * v + 0.16 * a * a * (1.0 - v);
        let d = along * a.sin() + (n * b.cos() + from * b.sin()) * a.cos();
        let edge = smooth(0.07, 0.02, v);
        // Fine skin lies in creases along the edge, none of them quite even.
        let run = spots(vec2(a * 2.3 + 7.0 * lid as f32, v * 3.0));
        let crease = spots(vec2(a * 1.1 + 3.0 * run, v * 26.0 + 2.0 * run));
        let grain = spots(vec2(a * 19.0, v * 24.0));
        // One lies over the other, the third lid below both.
        let high = self.shell()[1] * ([1.0, 1.018, 1.030][lid] + if lid == THIRD { 0.0 } else { 0.006 * crease + 0.010 * edge });
        let colour = if lid == THIRD {
            // Seen through in life; here the milky look it has over a dark eye.
            vec3(0.215, 0.222, 0.235) * (1.0 + 0.10 * run - 0.25 * edge)
        } else {
            self.lid.ring.lerp(self.lid.bead, 0.6) * (1.0 + 0.10 * run + 0.12 * crease + 0.08 * grain) * (1.0 - 0.45 * edge)
        };
        (at + d * high, colour)
    }
}

/// How far the lids of a bird are shut, and what shuts them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wink {
    /// Third lid, lower and upper one, 0 open to 1 shut.
    pub shut: [f32; 3],
    /// Set to have it doze: 0 awake to 1 asleep.
    pub drowsy: f32,
    /// How frightened it is, 0..1: then it neither dozes nor blinks much.
    pub wide: f32,
    sweep: f32,
    wait: f32,
    beats: u32,
    was: [f32; 2],
}

impl Wink {
    /// How far the left and the right eye are shut, whichever lid does it, as
    /// the eyes of the four-legged animals tell it.
    #[must_use]
    pub fn both(&self) -> [f32; 2] {
        [self.shut.into_iter().fold(0.0, f32::max); 2]
    }

    /// Shuts the third lid once, as when something comes near.
    pub fn blink(&mut self) {
        if self.sweep <= 0.0 {
            self.sweep = SWEEP;
            self.beats += 1;
        }
    }

    /// On by `dt` seconds: `peck` is how far its bill is down, `look` how fast
    /// its head turns, in radians a second, and `seed` its own number.
    pub fn step(&mut self, dt: f32, peck: f32, look: f32, seed: f32) {
        let own = luck(self.beats as f32 * 0.137 + seed, 11.0);
        let [pecked, looked] = self.was;
        if pecked < 0.6 && peck >= 0.6 {
            self.blink();
        } else if looked < 3.0 && look >= 3.0 {
            if own < 0.67 {
                self.blink();
            } else {
                self.beats += 1;
            }
        }
        self.was = [peck, look];
        self.wait -= dt;
        if self.wait <= 0.0 {
            self.wait = (3.0 + 9.0 * own) * (1.0 + 2.0 * self.wide);
            self.blink();
        }
        self.sweep = (self.sweep - dt).max(0.0);
        let third = (PI * self.sweep / SWEEP).sin().max(0.0);
        let doze = self.drowsy.clamp(0.0, 1.0) * (1.0 - self.wide.clamp(0.0, 1.0));
        let low = self.shut[LOWER] + (doze - self.shut[LOWER]) * (1.0 - (-4.0 * dt).exp());
        self.shut = [third, low, (0.22 * third).max(0.52 * low)];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{chick::CHICK, eagle, fowl::COCK, gull, hen::HEN};

    #[test]
    fn lids_hide_when_open_and_cover_when_shut() {
        for kind in [&COCK, &HEN, &CHICK, &gull::WESTERN, &eagle::GOLDEN] {
            let eye = kind.eye(&kind.trunk(false), false);
            let (at, n) = (kind.hinge(eye), eye.1);
            for lid in [THIRD, LOWER, UPPER] {
                let edge = kind.lidded(eye, lid, 0.5, 0.0).0 - at;
                let off = |p: Vec3| (p - n * p.dot(n)).length();
                assert!(off(edge) > kind.open, "{}: lid {lid} shows", kind.name);
                let over = kind.winked(n, lid, 1.0) * edge;
                let past = -over.dot(Kind::from(n, lid));
                let want = if lid == THIRD { 0.9 } else { 0.4 } * kind.open;
                assert!(past > want, "{}: lid {lid} stops at {past}", kind.name);
                assert!(over.dot(n) > 0.0);
            }
        }
    }

    #[test]
    fn it_blinks_as_it_pecks_and_shuts_its_eyes_to_doze() {
        let mut eye = Wink::default();
        eye.step(1.0 / 60.0, 0.0, 0.0, 0.3);
        for _ in 0..30 {
            eye.step(1.0 / 60.0, 0.0, 0.0, 0.3);
        }
        assert!(eye.shut[THIRD] < 0.01);
        let mut most = 0.0f32;
        for k in 0..12 {
            eye.step(1.0 / 60.0, k as f32 / 6.0, 0.0, 0.3);
            most = most.max(eye.shut[THIRD]);
        }
        assert!(most > 0.9 && eye.shut[THIRD] < 0.05, "{most}");
        eye.drowsy = 1.0;
        for _ in 0..180 {
            eye.step(1.0 / 60.0, 0.0, 0.0, 0.3);
        }
        assert!(eye.shut[LOWER] > 0.95);
    }
}
