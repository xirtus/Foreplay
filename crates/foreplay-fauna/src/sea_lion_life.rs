//! How sea lions go. In the water they fly: a pull with both fore flippers,
//! then a long glide. On land they stand: the hips turn, the hind flippers
//! come forward under the body, and they walk, one flipper after another, or
//! bound along when they hurry, both fore flippers and then both hind ones.
//! The body itself is [`Frame`] of [`crate::sea_lion::LION`].

use crate::coat::smooth;
use crate::gait::Pose;
use crate::seal_life::{BLADE, Chain, FORE, Frame, turn, turned};
use crate::swim::{Stroke, Swimmer};
use bevy_math::{Mat3, Quat, Vec2, Vec3, vec2, vec3};
use foreplay_motion::animal::fins::{self, Oar, Ride};
use std::f32::consts::{PI, TAU};

/// The turn that brings a flipper from how it is in the plan to one that
/// points along `way`, its front edge towards `lead`.
fn aim(rest: [Vec3; 2], way: Vec3, lead: Vec3) -> Quat {
    let frame = |[way, lead]: [Vec3; 2]| {
        let way = way.normalize();
        let lead = (lead - way * lead.dot(way)).normalize();
        Mat3::from_cols(way, lead, way.cross(lead))
    };
    Quat::from_mat3(&(frame([way, lead]) * frame(rest).transpose())).normalize()
}

/// Along each flipper and towards its front edge in the plan, in game space.
fn rests(frame: &Frame) -> [[Vec3; 2]; 4] {
    frame.plan.oars.map(|o| [turned(o.way), turned(o.lead)])
}

/// How it pulls.
const OAR: Oar = fins::SEA_LION;

/// One in the water: a pull with both fore flippers, then a glide.
#[derive(Clone, Debug)]
pub struct Glider {
    pub way: Swimmer,
    rests: [[Vec3; 2]; 4],
    /// From its nose to its tail, in metres.
    long: f32,
    /// How far it is with its pull, 1 when that is done, and beyond that
    /// while it glides.
    pull: f32,
    /// How far its flippers go, and does not just steer.
    work: f32,
    /// How much its flippers are spread in a glide.
    spread: f32,
    nose: f32,
    was: f32,
    ride: Ride,
}

impl Glider {
    #[must_use]
    pub fn new(frame: &Frame, at: Vec3, yaw: f32, time: f32) -> Self {
        let stroke = Stroke {
            fast: 4.5,
            slow: 1.3,
            rate: 1.0,
            sweep: 0.0,
            lag: 0.0,
            row: 0.0,
            turn: 2.4,
            rises: false,
        };
        Self {
            way: Swimmer::new(stroke, frame.rest.clone(), at, yaw, time),
            rests: rests(frame),
            long: frame.long,
            pull: 1.0 + time.fract(),
            work: 0.8,
            spread: 0.0,
            nose: 0.0,
            was: 0.0,
            ride: Ride::default(),
        }
    }

    pub fn step(&mut self, dt: f32, place: Vec3, hurry: bool) {
        self.way.step(dt, place, hurry);
        let soft = |rate: f32| 1.0 - (-rate * dt).exp();
        let quick = self.way.speed / self.long;
        let takes = OAR.takes.unwrap_or(1.0);
        // From a standstill, or in a hurry, it pulls at once.
        let starts = hurry && self.way.speed < 0.6 * self.way.stroke.fast;
        let glide = if starts { 0.05 } else { OAR.glide(quick) };
        self.pull += dt / takes;
        if self.pull > 1.0 + OAR_LATE + glide / takes {
            self.pull = 0.0;
        }
        // The faster, the further its flippers go.
        let work = smooth(0.0, 0.35, quick) * (0.84 + 0.16 * smooth(0.5, 2.0, quick));
        self.work += (work - self.work) * soft(2.0);
        // Banked in a turn it glides on spread flippers.
        let spread = smooth(0.35, 1.3, self.way.bend.abs()).max(1.0 - smooth(0.0, 0.3, quick));
        self.spread += (spread - self.spread) * soft(3.0);
        let bend = (self.way.tilt - self.was) / dt.max(1e-4);
        self.was = self.way.tilt;
        self.nose += (bend.clamp(-1.5, 1.5) - self.nose) * soft(4.0);
        let at = self.pull.min(1.0);
        let high = (OAR.at(at).x - OAR.at(0.0).x) * self.work;
        self.ride
            .step(dt, OAR.push(at), OAR.usual(quick), high, 1.0 / takes);
        let on = self.ride.surge() * OAR.ride[0] * self.work * self.way.speed * dt;
        self.way.at += self.way.ahead() * on;
    }

    /// Lift, sweep back and twist of the left fore flipper, or of the right
    /// one with `s` -1, `late` after the arm.
    fn oar(&self, s: f32, late: f32) -> Vec3 {
        let bend = self.way.lies;
        let still = OAR.at(0.0);
        let key = still.lerp(OAR.at((self.pull - late).max(0.0)), self.work);
        let steers = vec3(-0.06 + 0.05 * (self.way.time * 1.3).sin(), 0.16, 0.0);
        // How far it is into a pull: only a glide is steered with them.
        let glide = 1.0 - (key - still).length().min(0.8) / 0.8;
        key.lerp(
            steers + vec3(-0.12 * bend * s, 0.0, 0.14 * bend * s),
            self.spread * glide * glide * (3.0 - 2.0 * glide),
        )
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let Swimmer {
            at,
            yaw,
            tilt,
            lies: bend,
            time,
            ref rest,
            ..
        } = self.way;
        let nod = self.ride.nod();
        let trunk = Quat::from_rotation_y(yaw)
            * turn(tilt + 0.16 * nod, 0.0)
            * Quat::from_rotation_z((-0.42 * bend).clamp(-1.1, 1.1) + 0.05 * (time * 0.7).sin());
        let lift = OAR.ride[1] * self.long * self.ride.up();
        let mut c = Chain {
            rest,
            joints: vec![(trunk, at + Vec3::Y * lift)],
        };
        for k in 1..5 {
            // Rear parts lag behind in a turn, in a dive and in each pull.
            let up = -0.07 * nod - 0.08 * self.nose;
            c.hang(k - 1, turn(up, -0.10 * bend));
        }
        for k in 0..3 {
            let look = 0.06 * (time * 0.9 + 0.8 * k as f32).sin();
            // The head stays level while the chest nods.
            let up = 0.13 * self.nose - 0.045 * nod + 0.02;
            c.hang(if k == 0 { 0 } else { 4 + k }, turn(up, 0.16 * bend + look));
        }
        for (i, s) in [1.0f32, -1.0].into_iter().enumerate() {
            let own = self.oar(s, 0.0);
            let after = self.oar(s, OAR_LATE);
            let way = vec3(0.85 * s, -0.14, -0.50);
            let flat = aim(self.rests[i], way, vec3(0.50 * s, 0.0, 0.85));
            let up = Quat::from_rotation_z(s * own.x)
                * Quat::from_rotation_y(s * own.y)
                * Quat::from_axis_angle(way.normalize() * s, own.z);
            c.hang(0, up * flat);
            // The blade bends after the arm.
            let late = (after.x - own.x) * 0.9;
            let bend = flat.inverse() * Quat::from_rotation_z(s * late) * flat;
            c.hang(c.joints.len() - 1, bend);
        }
        for (i, s) in [1.0f32, -1.0].into_iter().enumerate() {
            let way = vec3(0.16 * s, 0.0, -1.0);
            let flat = aim(self.rests[2 + i], way, vec3(-0.45 * s, 0.89, 0.0));
            let up = -0.14 * nod - 0.16 * self.nose;
            let steer = -0.16 * bend + s * 0.05 * (time * 0.8).sin();
            c.hang(4, turn(up, steer) * flat);
            let up = -0.18 * nod - 0.10 * self.nose;
            let bend = flat.inverse() * turn(up, 0.6 * steer) * flat;
            c.hang(c.joints.len() - 1, bend);
        }
        c.done()
    }
}

/// How much of a pull the blade comes after the arm.
const OAR_LATE: f32 = 0.06;

/// A flipper that stands on the ground or is on its way to its next place.
#[derive(Clone, Copy, Debug)]
struct Foot {
    from: Vec2,
    at: Vec2,
    to: Vec2,
    /// How far on its way it is; 1 when it stands.
    way: f32,
    /// How the body was turned when it was put down.
    yaw: [f32; 2],
}

/// One on the land, on its feet.
#[derive(Clone, Debug)]
pub struct Walker {
    frame: Frame,
    rests: [[Vec3; 2]; 4],
    /// The ground under its chest.
    pub at: Vec2,
    pub yaw: f32,
    pub speed: f32,
    beat: f32,
    /// 0 when it walks, 1 when it bounds.
    bound: f32,
    bend: f32,
    pub time: f32,
    feet: [Foot; 4],
}

/// In metres: out to its side, and ahead of the chest.
const HOME: [Vec2; 2] = [vec2(0.165, 0.055), vec2(0.090, -0.790)];
/// How high its chest is carried.
const TALL: f32 = 0.375;

impl Walker {
    #[must_use]
    pub fn new(frame: &Frame, at: Vec2, yaw: f32, time: f32) -> Self {
        let mut one = Self {
            frame: frame.clone(),
            rests: rests(frame),
            at,
            yaw,
            speed: 0.0,
            beat: 0.0,
            bound: 0.0,
            bend: 0.0,
            time,
            feet: [Foot {
                from: at,
                at,
                to: at,
                way: 1.0,
                yaw: [yaw; 2],
            }; 4],
        };
        for k in 0..4 {
            let home = one.home(k, yaw, 0.0);
            let foot = &mut one.feet[k];
            (foot.from, foot.at, foot.to) = (home, home, home);
        }
        one
    }

    /// Ahead and to its left.
    fn axes(yaw: f32) -> [Vec2; 2] {
        let ahead = Vec2::from(yaw.sin_cos());
        [ahead, vec2(ahead.y, -ahead.x)]
    }

    /// Where a flipper stands under the body, so far ahead of the middle.
    fn home(&self, k: usize, yaw: f32, more: f32) -> Vec2 {
        let [ahead, left] = Self::axes(yaw);
        let s = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
        let h = HOME[k / 2] * self.frame.kind.size;
        self.at + left * h.x * s + ahead * (h.y + more)
    }

    /// Strides a second, and the share of one that a flipper is in the air.
    fn beat(&self) -> (f32, f32) {
        let small = self.frame.kind.size.powf(-0.5);
        (
            (0.85 + 0.55 * self.speed + 0.75 * self.bend.abs()) * small,
            0.32 + 0.20 * self.bound,
        )
    }

    pub fn step(&mut self, dt: f32, place: Vec2, hurry: bool) {
        self.time += dt;
        let soft = |rate: f32| 1.0 - (-rate * dt).exp();
        let off = place - self.at;
        let far = off.length();
        let miss = (off.x.atan2(off.y) - self.yaw + PI).rem_euclid(TAU) - PI;
        let near = smooth(0.10, 0.9, far);
        let top = if hurry { 1.9 } else { 0.55 };
        let want = top * near * smooth(1.9, 0.5, miss.abs());
        self.speed += (want - self.speed) * soft(2.2);
        let bound = smooth(0.85, 1.35, self.speed);
        self.bound += (bound - self.bound) * soft(4.0);
        let quick = (2.0 * miss).clamp(-1.0, 1.0) * smooth(0.02, 0.35, far);
        self.bend += (quick - self.bend) * soft(4.0);
        self.yaw += self.bend * dt;
        let ahead = Self::axes(self.yaw)[0];
        self.at += ahead * self.speed * dt;
        let (rate, air) = self.beat();
        let busy = self.speed > 0.04 || self.bend.abs() > 0.12;
        let was = self.beat;
        if busy {
            self.beat = (self.beat + rate * dt).fract();
        }
        // Left hind, left fore, right hind, right fore; or in pairs.
        let walk = [0.25, 0.75, 0.0, 0.5];
        let pairs = [0.02, 0.08, 0.50, 0.55];
        for k in 0..4 {
            let start = walk[k] + (pairs[k] - walk[k]) * self.bound;
            let due = busy && (start - was).rem_euclid(1.0) < (self.beat - was).rem_euclid(1.0);
            // It lands ahead and stands until the body has gone past it.
            let stand = (1.0 - air) / rate;
            let turned = self.yaw + self.bend * 0.5 * stand;
            let aim = self.home(k, turned, self.speed * 0.5 * stand);
            let foot = &mut self.feet[k];
            if due && foot.way >= 1.0 {
                foot.from = foot.at;
                foot.yaw[0] = foot.yaw[1];
                foot.way = 0.0;
            }
            if foot.way < 1.0 {
                foot.way = (foot.way + dt * rate / air).min(1.0);
                // It follows the body until it is put down.
                foot.to = aim + ahead * self.speed * (1.0 - foot.way) * air / rate;
                foot.yaw[1] = turned;
                let t = 0.5 * foot.way + 0.5 * smooth(0.0, 1.0, foot.way);
                foot.at = foot.from.lerp(foot.to, t);
            }
        }
    }

    /// Standing or going on the ground, whose height is asked at x and z.
    #[must_use]
    pub fn pose(&self, ground: impl Fn(Vec2) -> f32) -> Pose {
        let Frame {
            ref kind, ref rest, ..
        } = self.frame;
        let size = kind.size;
        let t = self.time;
        let go = smooth(0.05, 0.40, self.speed.max(0.4 * self.bend.abs()));
        let (walk, bound) = (go * (1.0 - self.bound), self.bound);
        let wave = |k: f32, late: f32| (k * TAU * (self.beat - late)).sin();
        let [ahead, left] = Self::axes(self.yaw);
        let chest = ground(self.at + ahead * 0.05 * size);
        let hips = ground(self.at - ahead * 0.75 * size);
        let slope = (chest - hips).atan2(0.8 * size);
        let roll = {
            let wide = 0.17 * size;
            (ground(self.at + left * wide) - ground(self.at - left * wide)).atan2(2.0 * wide)
        };
        // In a bound the chest is thrown up as the hind flippers push off, and
        // the back bends to bring them forward again.
        let rock = bound * wave(1.0, 0.72);
        let breath = 0.004 * (t * 1.6).sin();
        let high =
            TALL * size + 0.010 * walk * wave(2.0, 0.40) + 0.045 * bound * wave(1.0, 0.86) + breath;
        // Weight goes over the fore flipper that stands.
        let sway = 0.022 * walk * wave(1.0, 0.62) * size;
        let at = self.at + left * sway;
        let trunk = Quat::from_rotation_y(self.yaw - 0.05 * walk * wave(1.0, 0.45))
            * turn(slope * 0.9 + 0.23 + 0.17 * rock, 0.0)
            * Quat::from_rotation_z(0.6 * roll + 0.05 * walk * wave(1.0, 0.62) - 0.06 * self.bend);
        let mut c = Chain {
            rest,
            joints: vec![(trunk, vec3(at.x, chest + high, at.y))],
        };
        for k in 1..5 {
            let flat = [0.0, 0.06, 0.08, 0.05, -0.04][k];
            let bow = [0.0, 0.05, 0.12, 0.13, 0.08][k] * bound * wave(1.0, 0.30);
            let side = 0.05 * walk * wave(1.0, 0.25 + 0.08 * k as f32) - 0.10 * self.bend;
            c.hang(k - 1, turn(flat + bow - 0.05 * rock, side));
        }
        // The long neck swings against the step; the head stays level.
        let watch = 1.0 - 0.6 * go;
        for k in 0..3 {
            let up = [0.48, 0.44, -1.05][k]
                - go * [0.10, 0.12, -0.20][k]
                - bound * [0.16, 0.14, -0.26][k]
                - 0.30 * rock * [0.2, 0.3, 0.5][k];
            let look = watch * [0.08, 0.14, 0.22][k] * (0.41 * t + 0.6 * (0.93 * t).sin()).sin();
            let swing = [0.10, 0.09, -0.12][k] * walk * wave(1.0, 0.60);
            c.hang(
                if k == 0 { 0 } else { 4 + k },
                turn(
                    up - 0.9 * slope * [0.0, 0.2, 0.7][k],
                    look + swing + 0.10 * self.bend,
                ),
            );
        }
        for (k, foot) in self.feet.iter().enumerate() {
            let s = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
            let blade = if k < 2 { &kind.fore } else { &kind.hind };
            let hand = BLADE * blade.long;
            let air = (foot.way * PI).sin().max(0.0);
            let turned = foot.yaw[0] + (foot.yaw[1] - foot.yaw[0]) * foot.way;
            let [ahead, left] = Self::axes(turned);
            let out = |f: f32, l: f32| ahead * f + left * (l * s);
            // Laid flat on the ground, and trailing in the air.
            let lay = |from: Vec2, way: Vec2, long: f32| {
                let way = way.normalize();
                let fall = (ground(from + way * long) - ground(from)) / long;
                vec3(way.x, fall - 1.1 * air, way.y)
            };
            let up = ground(foot.at) + blade.thick[0] * 1.05;
            let bone = FORE + 2 * k;
            if k < 2 {
                let wrist = vec3(foot.at.x, up + 0.085 * size * air, foot.at.y);
                let (turn, start) = c.joints[0];
                let root = start + turn * (rest[bone] - rest[0]);
                let lead = out(0.88, 0.48);
                let lead = vec3(lead.x, 0.0, lead.y);
                let arm = wrist - root;
                // The shoulder gives when the arm is short or long.
                let root = root + arm * (1.0 - hand / arm.length().max(0.01)) * 0.5;
                c.joints.push((aim(self.rests[k], arm, lead), root));
                let way = lay(foot.at, out(-0.48, 0.88), blade.long - hand);
                c.joints.push((aim(self.rests[k], way, lead), wrist));
            } else {
                let heel = vec3(foot.at.x, up + 0.060 * size * air, foot.at.y);
                let way = lay(foot.at, out(0.66, 0.75), blade.long);
                let lead = out(0.75, -0.66);
                let lead = vec3(lead.x, 0.0, lead.y);
                let turn = aim(self.rests[k], way, lead);
                c.joints.push((turn, heel));
                c.joints
                    .push((turn, heel + turn * (rest[bone + 1] - rest[bone])));
            }
        }
        c.done()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sea_lion::{LION, WET};

    #[test]
    fn its_body_is_whole() {
        let frame = Frame::new(LION);
        let body = frame.grow(&WET);
        let pose = Glider::new(&frame, Vec3::ZERO, 0.0, 0.0).pose();
        crate::swim::look_over(&body, &pose, 1.95);
        assert_eq!(body.eyes.len(), 2);
    }

    #[test]
    fn it_swims_to_its_places() {
        let frame = Frame::new(LION);
        let mut one = Glider::new(&frame, vec3(1.0, 0.0, 1.0), 2.0, 0.3);
        for place in [vec3(9.0, 1.0, 0.0), vec3(-6.0, -2.0, -8.0)] {
            let mut near = f32::MAX;
            for i in 0..60 * 40 {
                let was = one.pose().joints;
                one.step(1.0 / 60.0, place, i < 600);
                for (a, b) in was.iter().zip(one.pose().joints) {
                    assert!(b.1.is_finite() && a.1.distance(b.1) < 0.22, "it jumped");
                }
                near = near.min(one.way.at.distance(place));
            }
            assert!(near < 1.0, "{near} m from its place");
        }
    }

    #[test]
    fn it_walks_on_its_feet() {
        let ground = |p: Vec2| 0.08 * (0.7 * p.x).sin() + 0.06 * (0.9 * p.y).cos();
        let frame = Frame::new(LION);
        for hurry in [false, true] {
            let mut one = Walker::new(&frame, Vec2::ZERO, 1.0, 0.0);
            let place = vec2(-6.0, 9.0);
            for i in 0..60 * 40 {
                let was = one.pose(ground).joints;
                let stood = one.feet;
                one.step(1.0 / 60.0, place, hurry);
                let now = one.pose(ground).joints;
                for (k, (a, b)) in was.iter().zip(&now).enumerate() {
                    let far = a.1.distance(b.1);
                    assert!(
                        b.1.is_finite() && far < 0.13,
                        "bone {k} jumped {far} at {i}, {hurry}"
                    );
                }
                // What stands does not slide, and nothing sinks in.
                for (k, (a, b)) in stood.iter().zip(&one.feet).enumerate() {
                    if a.way >= 1.0 && b.way >= 1.0 {
                        assert!(a.at.distance(b.at) < 1e-5, "flipper {k} slid");
                    }
                    let j = now[FORE + 2 * k + usize::from(k < 2)].1;
                    assert!(j.y >= ground(b.at), "flipper {k} is in the ground");
                    let reach = now[FORE + 2 * k]
                        .1
                        .distance(now[if k < 2 { 0 } else { 4 }].1);
                    assert!(reach < 0.42, "flipper {k} is {reach} from the body");
                }
                let belly = now[..5]
                    .iter()
                    .map(|j| j.1.y - ground(vec2(j.1.x, j.1.z)))
                    .fold(f32::MAX, f32::min);
                assert!(belly > 0.05, "its belly is at {belly}");
            }
            assert!(one.at.distance(place) < 0.5, "it came to {}", one.at);
        }
    }

    #[test]
    fn nothing_jerks() {
        let frame = Frame::new(LION);
        let mut one = Glider::new(&frame, Vec3::ZERO, 0.0, 0.3);
        crate::swim::no_jerks("sea lion", frame.long, 0.25, |dt, place, hurry| {
            one.step(dt, place, hurry);
            (one.way.at, one.pose())
        });
    }
}
