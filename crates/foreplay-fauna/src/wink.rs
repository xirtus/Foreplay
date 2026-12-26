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
use crate::flesh::Body;
use crate::gait::Pose;
use crate::lids::Eyeball;
use crate::seabird::{Kind, gazing};
use crate::shape::{luck, spots};
use crate::macaw::lone;
use crate::wing::Clay;
use bevy_math::{Quat, Vec3, vec2, vec3};
use foreplay_eyes::EyeRecipe;
use std::f32::consts::PI;

/// Seconds from open over shut to open again.
const SWEEP: f32 = 0.067;
/// How far round the ball a lid reaches, in radians.
const WIDE: f32 = 1.75;

/// Which of the three, in the order of their bones.
pub const THIRD: usize = 0;
pub const LOWER: usize = 1;
pub const UPPER: usize = 2;

/// The shells that the lids of one eye are. A lid turns about the middle of
/// its shell, which lies ahead of the middle of the ball: so it clears the
/// front of the eye, which stands out, and goes under the ring round it.
#[derive(Clone, Copy, Debug)]
pub struct Socket {
    /// The middle of the shells, and where the eye looks.
    pub hinge: Vec3,
    pub gaze: Vec3,
    /// Radius of the shells, and how far the slit opens from the gaze.
    round: f32,
    slit: f32,
    /// The skin of the lids.
    pub skin: Vec3,
}

impl Socket {
    /// Round a ball at `at` whose clear front stands `front` ahead of it. The
    /// shell meets it at `rim` from the gaze, `high` ahead.
    fn round(at: Vec3, gaze: Vec3, front: f32, [rim, high]: [f32; 2], slit: f32, skin: Vec3) -> Self {
        let ahead = (front * front - rim * rim - high * high) / (2.0 * (front - high).max(0.02 * front));
        let ahead = ahead.clamp(0.0, (front - 1.03 * slit).max(0.0));
        Self { hinge: at + gaze * ahead, gaze, round: front - ahead, slit, skin }
    }

    /// That of an eye of any grown body.
    #[must_use]
    pub fn of(eye: &Eyeball, skin: Vec3) -> Self {
        let own = EyeRecipe::animal(eye.who, 3).anatomy;
        let size = eye.radius / own.globe_radius;
        let front = 1.012 * own.outer_point(Vec3::Z).0.z * size;
        let slit = 1.06 * own.limbus_radius * size;
        let high = 1.015 * (eye.radius * eye.radius - slit * slit).max(0.0).sqrt();
        Self::round(eye.at, eye.gaze, front, [slit, high], slit, skin)
    }

    /// How far from the gaze a lid waits, out of sight in the socket.
    fn tucked(&self) -> f32 {
        (self.slit / self.round).min(0.98).asin() + 0.12
    }

    /// From where a lid comes, seen from the hinge.
    fn from(&self, lid: usize) -> Vec3 {
        let [x, y] = gazing(self.gaze);
        match lid {
            THIRD => x,
            LOWER => -y,
            _ => y,
        }
    }

    /// The turn that shuts a lid so far, 0..1, about the hinge.
    #[must_use]
    pub fn winked(&self, lid: usize, shut: f32) -> Quat {
        let far = self.tucked() + if lid == THIRD { 0.98 * self.tucked() } else { 0.72 };
        Quat::from_axis_angle(self.from(lid).cross(self.gaze).normalize(), shut * far)
    }

    /// A place on a lid that is open: `u` along its edge, `v` from the edge
    /// into the socket, 0..1. With its colour.
    #[must_use]
    pub fn lidded(&self, lid: usize, u: f32, v: f32) -> (Vec3, Vec3) {
        let (n, from) = (self.gaze, self.from(lid));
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
        let high = self.round * ([1.0, 1.018, 1.030][lid] + if lid == THIRD { 0.0 } else { 0.006 * crease + 0.010 * edge });
        let colour = if lid == THIRD {
            // Seen through in life; here the milky look it has over a dark eye.
            vec3(0.215, 0.222, 0.235) * (1.0 + 0.10 * run - 0.25 * edge)
        } else {
            self.skin * (1.0 + 0.10 * run + 0.12 * crease + 0.08 * grain) * (1.0 - 0.45 * edge)
        };
        (self.hinge + d * high, colour)
    }

    /// All three, each on a bone of its own from `first` on.
    pub(crate) fn grow(&self, c: &mut Clay, first: usize) {
        for lid in 0..3 {
            let (nu, nv) = (14, 10);
            let grid: Vec<_> = (0..(nu + 1) * (nv + 1))
                .map(|k| {
                    let (u, v) = (k % (nu + 1), k / (nu + 1));
                    self.lidded(lid, u as f32 / nu as f32, v as f32 / nv as f32)
                })
                .collect();
            let bone = (first + lid) as u8;
            c.sheet(nu, nv, &grid, |k| grid[k].0 - self.hinge, [0.35, 0.0], |_| lone(bone));
        }
    }
}

impl Kind {
    /// The socket of an eye of its own.
    #[must_use]
    pub fn socket(&self, (at, n): (Vec3, Vec3)) -> Socket {
        let eye = self.sight(7).anatomy;
        let front = 1.012 * eye.outer_point(Vec3::Z).0.z * self.ball / eye.globe_radius;
        let (r, h, _) = self.lid.at(0.5 * PI, 0.22, self.ball, self.open);
        let slit = self.open * (1.0 + self.lid.corners[0].max(self.lid.corners[1]));
        Socket::round(at, n, front, [r, h], slit, self.lid.ring.lerp(self.lid.bead, 0.6))
    }
}

/// Whether a body of so many bones, moved by so few, has lids to be told.
fn lids(body: &Body, joints: usize) -> bool {
    !body.eyes.is_empty() && body.rest.len() == joints + 3 * body.eyes.len() + usize::from(body.bill.is_some())
}

impl Body {
    /// The same bird with three lids to each eye and, where the halves of its
    /// bill are two, a lower one that opens, all on bones behind the others:
    /// for those that have none yet, in the air or on their feet. Tell them in
    /// every pose with [`Pose::with_face`]. The skin of the lids is as the face
    /// is beside the eye.
    #[must_use]
    pub fn with_face(self) -> Self {
        let mut c = Clay { body: self };
        for k in 0..c.body.eyes.len() {
            let eye = c.body.eyes[k].clone();
            let slit = Socket::of(&eye, Vec3::ZERO).slit;
            let ball: std::collections::HashSet<u32> = c.body.indices[eye.indices.clone()].iter().copied().collect();
            let (mut sum, mut all) = (Vec3::ZERO, 0.0);
            for (i, v) in c.body.vertices.iter().enumerate() {
                let d = v.pos - eye.at;
                let off = (d - eye.gaze * d.dot(eye.gaze)).length() / slit;
                if d.dot(eye.gaze) > 0.0 && d.length() < 3.0 * eye.radius && !ball.contains(&(i as u32)) {
                    let w = smooth(2.2, 1.1, off) + 1e-6;
                    (sum, all) = (sum + v.colour * w, all + w);
                }
            }
            let socket = Socket::of(&eye, sum / f32::max(all, 1e-6));
            let first = c.body.rest.len();
            c.body.rest.extend([socket.hinge; 3]);
            socket.grow(&mut c, first);
        }
        if let Some((all, hinge)) = c.body.bill.clone() {
            let (head, jaw) = (c.body.eyes[0].bone as u8, c.body.rest.len() as u8);
            c.body.rest.push(hinge);
            for (k, far) in all {
                let v = &mut c.body.vertices[k as usize];
                (v.bones, v.weights) = ([jaw, head, 0, 0], [far, 1.0 - far, 0.0, 0.0]);
            }
        }
        c.body
    }
}

impl Pose {
    /// Shuts the lids of a body [with a face](Body::with_face) as far as `eyes`
    /// says, and opens its bill by `gape`, 0..1; any other is left as it is.
    #[must_use]
    pub fn with_face(mut self, body: &Body, eyes: &Wink, gape: f32) -> Self {
        if lids(body, self.joints.len()) {
            for eye in &body.eyes {
                let socket = Socket::of(eye, Vec3::ZERO);
                let (head, on) = self.joints[eye.bone];
                let at = on + head * (socket.hinge - body.rest[eye.bone]);
                let shut = eyes.shut.iter().enumerate();
                self.joints.extend(shut.map(|(lid, &s)| (head * socket.winked(lid, s), at)));
            }
            if let Some((_, hinge)) = body.bill {
                let bone = body.eyes[0].bone;
                let (head, on) = self.joints[bone];
                self.joints.push((head * Quat::from_rotation_x(0.55 * gape), on + head * (hinge - body.rest[bone])));
            }
        }
        self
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
            let socket = kind.socket(kind.eye(&kind.trunk(false), false));
            let (at, n) = (socket.hinge, socket.gaze);
            for lid in [THIRD, LOWER, UPPER] {
                let edge = socket.lidded(lid, 0.5, 0.0).0 - at;
                let off = |p: Vec3| (p - n * p.dot(n)).length();
                assert!(off(edge) > kind.open, "{}: lid {lid} shows", kind.name);
                let over = socket.winked(lid, 1.0) * edge;
                let past = -over.dot(socket.from(lid));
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

    #[test]
    fn every_other_bird_gets_lids_that_hide_and_shut() {
        use crate::{condor, crow, flamingo, hummingbird, macaw, ostrich, toucan};
        for (name, body) in [
            ("crow", crow::stand()),
            ("macaw", macaw::grow()),
            ("toucan", toucan::grow()),
            ("flamingo", flamingo::grow()),
            ("condor", condor::grow()),
            ("hummingbird", hummingbird::grow(hummingbird::Kind::Ruby)),
            ("ostrich", ostrich::grow()),
            ("gull", gull::WESTERN.grow()),
        ] {
            let (bones, skin) = (body.rest.len(), body.vertices.len());
            let still = || Pose {
                joints: body.rest.iter().map(|&p| (Quat::IDENTITY, p)).collect(),
                stream: Vec3::ZERO,
                effort: crate::Effort::default(),
            };
            // One without lids stays as it is.
            assert_eq!(still().with_face(&body, &Wink::default(), 0.0).joints.len(), bones);
            let lidded = body.clone().with_face();
            assert_eq!(lidded.rest.len(), bones + 3 * body.eyes.len() + usize::from(body.bill.is_some()), "{name}");
            let mut asleep = Wink::default();
            asleep.shut = [0.0, 1.0, 0.52];
            for (eyes, covers) in [(Wink::default(), false), (asleep, true)] {
                let pose = still().with_face(&lidded, &eyes, 0.0);
                assert_eq!(pose.joints.len(), lidded.rest.len());
                let posed = lidded.posed(&pose);
                for eye in &lidded.eyes {
                    // Does a lid lie before the middle of the pupil?
                    let near = posed[skin..].iter().any(|v| {
                        let d = v.0 - eye.at;
                        d.dot(eye.gaze) > 0.5 * eye.radius && (d - eye.gaze * d.dot(eye.gaze)).length() < 0.25 * eye.radius
                    });
                    assert_eq!(near, covers, "{name}");
                }
            }
        }
    }

    #[test]
    fn the_lower_half_of_every_bill_opens_and_the_rest_stays() {
        use crate::{condor, crow, flamingo, hummingbird, macaw, ostrich, owl, toucan};
        for (name, body) in [
            ("crow", crow::grow()),
            ("macaw", macaw::grow()),
            ("toucan", toucan::grow()),
            ("flamingo", flamingo::grow()),
            ("condor", condor::grow()),
            ("hummingbird", hummingbird::grow(hummingbird::Kind::Ruby)),
            ("ostrich", ostrich::grow()),
            ("owl", owl::grow()),
        ] {
            let body = body.with_face();
            let (all, hinge) = body.bill.clone().expect(name);
            let bones = body.rest.len() - 7;
            let posed = |gape: f32| {
                let still = Pose {
                    joints: body.rest[..bones].iter().map(|&p| (Quat::IDENTITY, p)).collect(),
                    stream: Vec3::ZERO,
                    effort: crate::Effort::default(),
                };
                body.posed(&still.with_face(&body, &Wink::default(), gape))
            };
            let (shut, open) = (posed(0.0), posed(1.0));
            let own: std::collections::HashSet<u32> = all.iter().map(|a| a.0).collect();
            let tip = all.iter().map(|a| a.0 as usize).max_by(|&a, &b| shut[a].0.z.total_cmp(&shut[b].0.z)).unwrap();
            let long = shut[tip].0.distance(hinge);
            assert!(shut[tip].0.y - open[tip].0.y > 0.2 * long, "{name}: it hardly opens");
            for (k, (a, b)) in shut.iter().zip(&open).enumerate() {
                assert!(a.0.distance(body.vertices[k].pos) < 1e-5, "{name}: shut, it is out of place");
                assert!(own.contains(&(k as u32)) || a.0.distance(b.0) < 1e-6, "{name}: more than the bill moves");
            }
            // An eye is still the ball it was.
            for eye in &body.eyes {
                let far = |k: &u32| body.vertices[*k as usize].pos.distance(eye.at) < 1.6 * eye.radius;
                assert!(body.indices[eye.indices.clone()].iter().all(far), "{name}: its eye is torn");
            }
        }
    }
}
