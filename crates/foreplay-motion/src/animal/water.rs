// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How dolphins, whales and sharks swim.
//!
//! The speed is not given, it is earned: a beat of the tail pushes as hard as
//! its rate and its swing allow, water holds the body back, and what is left
//! makes it faster. To sprint an animal therefore has to do what a real one
//! does, beat faster and throw more of its back into every stroke, until the
//! speed has caught up and the swing falls back to the ordinary fifth of its
//! length. Dolphins push mostly on the way down, and glide between kicks.
//!
//! The midline is the one that was filmed, at a few places from the snout to
//! the tail ([`Mark`]); the joints are laid along it. The tail fin itself is
//! turned to meet the water at a working angle.
//!
//! Measured, unless a constant says "a guess":
//! * bottlenose dolphin, orca: beats, swing, pitch of the flukes, Strouhal
//!   number: Fish 1993 (doi 10.1242/jeb.185.1.179), Fish 1998 (doi
//!   10.1242/jeb.201.20.2867), Rohr and Fish 2004 (doi 10.1242/jeb.00948);
//!   what snout, flipper and peduncle do: Fish, Peacock and Rohr 2003 (doi
//!   10.1111/j.1748-7692.2003.tb01318.x).
//! * a dolphin's sprint, 5.0 to 8.7 m/s in 0.7 s, bent 52 degrees down and 30
//!   up: Tanaka and others 2019 (doi 10.1371/journal.pone.0210860).
//! * blue whale: Gough and others 2021 (doi 10.1242/jeb.237586).
//! * white shark: 0.4 beats a second going up slowly, up to 2.5 before a
//!   breach at 6.5 m/s: Semmens and others 2019 (doi
//!   10.1007/s00227-019-3542-0); 0.94 m/s for hours: Watanabe and others 2019
//!   (doi 10.1242/jeb.185603).
//! * leopard shark: Donley and Shadwick 2003 (doi 10.1242/jeb.00206).
//! * blacktip shark: Porter and others 2020 (doi 10.3390/drones4040078).

use bevy_math::{FloatExt as _, Quat, Vec2, Vec3, vec2};
use std::f32::consts::{PI, TAU};

/// A place on the midline: how far back from the snout (in lengths), how far
/// it swings against the tip of the tail, and how far its swing is ahead of
/// that tip's, in degrees.
pub type Mark = (f32, f32, f32);

/// How a kind swims. Lengths are its own length, from snout to tail tip.
#[derive(Clone, Copy, Debug)]
pub struct Way {
    /// The tail beats up and down, not from side to side.
    pub rises: bool,
    /// Beats a second at speeds in lengths a second, rising in both.
    pub beats: &'static [Vec2],
    /// The swing of the tail tip from end to end, at ease and at its hardest.
    pub swing: [f32; 2],
    /// The midline at ease and at its hardest.
    pub line: [&'static [Mark]; 2],
    /// Speed lost to the water: this times speed squared over length.
    pub drag: f32,
    /// How much of the way the water comes the tail fin turns to follow.
    pub feather: f32,
    /// How much more the way down pushes than the way up, 0 to 1, at ease and
    /// at its hardest.
    pub down: [f32; 2],
    /// How far a sprint curls it towards its belly, all joints together.
    pub curl: f32,
    /// The most it gains in a sprint, metres a second each second.
    pub strong: f32,
    /// Beats a few times, then glides.
    pub glides: bool,
    /// How far it leans into its hardest turn, like an aeroplane.
    pub bank: f32,
    /// How far its spine bends in a turn, all joints together.
    pub supple: f32,
    /// How many times faster it can turn when it must.
    pub snap: f32,
}

const DOLPHIN_LINE: [&[Mark]; 2] = [
    // Snout nearly in step with the flukes, the flippers a quarter of a beat
    // behind and hardly moving, the peduncle ahead. The back bends in a long
    // round curve: where it is lowest, it is flat.
    &[
        (0.0, 0.20, 9.0),
        (0.42, 0.23, -142.0),
        (0.53, 0.18, -161.0),
        (0.63, 0.09, 139.0),
        (0.80, 0.37, 36.0),
        (0.955, 0.84, 7.0),
        (1.0, 1.0, 0.0),
    ],
    &[
        (0.0, 0.32, 9.0),
        (0.42, 0.44, -168.0),
        (0.53, 0.43, -172.0),
        (0.63, 0.27, 174.0),
        (0.80, 0.30, 50.0),
        (0.955, 0.81, 8.0),
        (1.0, 1.0, 0.0),
    ],
];

pub const BOTTLENOSE: Way = Way {
    rises: true,
    beats: &[
        vec2(0.0, 0.40),
        vec2(0.4, 0.95),
        vec2(1.0, 1.47),
        vec2(4.6, 4.51),
    ],
    strong: 9.0,
    swing: [0.20, 0.36],
    line: DOLPHIN_LINE,
    drag: 0.078,
    feather: 0.60,
    down: [0.45, 0.90],
    curl: 0.30,
    glides: true,
    bank: 0.90,
    supple: 1.1,
    snap: 3.0,
};

pub const ORCA: Way = Way {
    // Under half a length a second is a guess.
    beats: &[
        vec2(0.0, 0.25),
        vec2(0.25, 0.60),
        vec2(0.7, 1.32),
        vec2(2.0, 2.12),
    ],
    strong: 5.0,
    swing: [0.20, 0.30],
    feather: 0.62,
    bank: 0.80,
    supple: 0.9,
    snap: 2.2,
    ..BOTTLENOSE
};

/// Its rates are a guess between the orca and the blue whale.
pub const SPERM_WHALE: Way = Way {
    beats: &[
        vec2(0.0, 0.10),
        vec2(0.09, 0.20),
        vec2(0.2, 0.32),
        vec2(0.6, 0.70),
    ],
    strong: 0.9,
    swing: [0.20, 0.27],
    bank: 0.40,
    supple: 0.6,
    snap: 1.4,
    ..BOTTLENOSE
};

pub const BLUE_WHALE: Way = Way {
    beats: &[
        vec2(0.0, 0.10),
        vec2(0.098, 0.18),
        vec2(0.137, 0.24),
        vec2(0.35, 0.50),
    ],
    strong: 0.35,
    swing: [0.20, 0.26],
    bank: 0.35,
    supple: 0.5,
    snap: 1.2,
    ..BOTTLENOSE
};

/// Rates by the length rule of the same paper.
pub const BLUE_WHALE_CALF: Way = Way {
    beats: &[
        vec2(0.0, 0.15),
        vec2(0.24, 0.30),
        vec2(0.35, 0.41),
        vec2(0.8, 0.80),
    ],
    strong: 0.8,
    snap: 1.5,
    ..BLUE_WHALE
};

/// Stiff in front, all in the tail. How long the wave is, is a guess.
pub const WHITE_SHARK: Way = Way {
    rises: false,
    beats: &[
        vec2(0.0, 0.28),
        vec2(0.27, 0.42),
        vec2(0.6, 0.85),
        vec2(1.86, 2.50),
        vec2(2.6, 3.0),
    ],
    strong: 1.6,
    swing: [0.19, 0.27],
    line: [
        &[
            (0.0, 0.20, 270.0),
            (0.22, 0.10, 215.0),
            (0.45, 0.12, 155.0),
            (0.65, 0.32, 100.0),
            (0.83, 0.63, 48.0),
            (1.0, 1.0, 0.0),
        ],
        &[
            (0.0, 0.32, 260.0),
            (0.22, 0.14, 210.0),
            (0.45, 0.24, 150.0),
            (0.65, 0.46, 96.0),
            (0.83, 0.72, 46.0),
            (1.0, 1.0, 0.0),
        ],
    ],
    drag: 0.10,
    feather: 0.55,
    down: [0.0; 2],
    curl: 0.0,
    glides: false,
    bank: 0.55,
    supple: 1.0,
    snap: 2.2,
};

/// The grey sharks of reefs and coasts, from the blacktip: the head swings
/// half as far as the tail.
pub const REEF_SHARK: Way = Way {
    beats: &[
        vec2(0.0, 0.35),
        vec2(0.36, 0.53),
        vec2(0.75, 0.82),
        vec2(3.0, 3.3),
    ],
    strong: 5.0,
    swing: [0.22, 0.32],
    line: [
        &[
            (0.0, 0.42, 330.0),
            (0.22, 0.16, 280.0),
            (0.45, 0.24, 190.0),
            (0.65, 0.42, 125.0),
            (0.83, 0.68, 60.0),
            (1.0, 1.0, 0.0),
        ],
        &[
            (0.0, 0.50, 330.0),
            (0.22, 0.22, 280.0),
            (0.45, 0.36, 190.0),
            (0.65, 0.55, 125.0),
            (0.83, 0.76, 60.0),
            (1.0, 1.0, 0.0),
        ],
    ],
    bank: 0.4,
    supple: 1.9,
    snap: 3.0,
    ..WHITE_SHARK
};

/// More than one wave on its body at once.
pub const LEOPARD_SHARK: Way = Way {
    beats: &[
        vec2(0.0, 0.45),
        vec2(0.35, 0.62),
        vec2(1.0, 1.13),
        vec2(2.0, 2.05),
    ],
    strong: 4.0,
    swing: [0.20, 0.32],
    line: [
        &[
            (0.0, 0.26, 450.0),
            (0.30, 0.144, 315.0),
            (0.50, 0.28, 225.0),
            (0.70, 0.50, 135.0),
            (0.85, 0.74, 67.0),
            (1.0, 1.0, 0.0),
        ],
        &[
            (0.0, 0.40, 450.0),
            (0.30, 0.24, 315.0),
            (0.50, 0.42, 225.0),
            (0.70, 0.62, 135.0),
            (0.85, 0.80, 67.0),
            (1.0, 1.0, 0.0),
        ],
    ],
    bank: 0.2,
    supple: 2.4,
    snap: 3.2,
    ..WHITE_SHARK
};

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Way {
    /// Beats a second that hold a speed of `u` lengths a second.
    #[must_use]
    pub fn rate(&self, u: f32) -> f32 {
        let b = self.beats;
        let k = b
            .iter()
            .skip(1)
            .position(|p| u < p.x)
            .unwrap_or(b.len() - 2);
        let t = (u - b[k].x) / (b[k + 1].x - b[k].x);
        // No muscle beats much faster than it was ever seen to.
        (b[k].y + (b[k + 1].y - b[k].y) * t.max(0.0)).min(b[b.len() - 1].y)
    }

    /// The speed, in lengths a second, that this many beats a second hold.
    fn speed(&self, rate: f32) -> f32 {
        let b = self.beats;
        if rate <= b[0].y {
            // Slower than its slowest: it only sways.
            return 0.0;
        }
        let k = b
            .iter()
            .skip(1)
            .position(|p| rate < p.y)
            .unwrap_or(b.len() - 2);
        b[k].x + (b[k + 1].x - b[k].x) * (rate - b[k].y) / (b[k + 1].y - b[k].y)
    }

    /// The swing of the midline at `x` as a turning arrow, against the tail
    /// tip's, when it works as hard as `hard`.
    fn mark(&self, x: f32, hard: f32) -> Vec2 {
        let one = |line: &[Mark]| {
            let arrow = |k: isize| {
                let (_, far, lead) = line[k.clamp(0, line.len() as isize - 1) as usize];
                Vec2::from_angle(lead.to_radians()) * far
            };
            let place = |k: isize| {
                let last = line.len() as isize - 1;
                line[k.clamp(0, last) as usize].0 + (k.min(0) + (k - last).max(0)) as f32 * 0.2
            };
            let k = line
                .iter()
                .skip(1)
                .position(|m| x < m.0)
                .unwrap_or(line.len() - 2) as isize;
            let (a, b) = (place(k), place(k + 1));
            let h = b - a;
            let t = ((x - a) / h).clamp(0.0, 1.0);
            let slope =
                |k: isize| (arrow(k + 1) - arrow(k - 1)) / (place(k + 1) - place(k - 1)) * h;
            let (t2, t3) = (t * t, t * t * t);
            arrow(k) * (2.0 * t3 - 3.0 * t2 + 1.0)
                + slope(k) * (t3 - 2.0 * t2 + t)
                + arrow(k + 1) * (3.0 * t2 - 2.0 * t3)
                + slope(k + 1) * (t3 - t2)
        };
        one(self.line[0]).lerp(one(self.line[1]), hard)
    }
}

/// Where a swimming animal is in its beat, and all that its body does with it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Beat {
    /// Of one beat, 0 to 1: the tail goes up (or left) first.
    pub phase: f32,
    /// Beats a second.
    pub rate: f32,
    /// From end to end, in lengths.
    pub swing: f32,
    /// How hard it works, 0 at ease and 1 at its hardest.
    pub hard: f32,
    /// How far its breast fins are spread to stop it, 0 to 1.
    pub brake: f32,
    /// Its roll, how it curves into its turn, and up or down.
    pub roll: f32,
    turn: f32,
    dive: f32,
    /// Between two spells of kicks.
    rests: bool,
}

impl Beat {
    /// At rest, at some place of its beat, so that no two of a kind do the same.
    #[must_use]
    pub fn new(phase: f32) -> Self {
        Self {
            phase,
            ..Self::default()
        }
    }

    /// On by `dt` seconds, `long` metres long, at `speed` and wanting `want`
    /// metres a second. Gives its speed afterwards.
    pub fn step(
        &mut self,
        way: &Way,
        long: f32,
        dt: f32,
        speed: f32,
        want: f32,
        hurry: bool,
    ) -> f32 {
        let drag = way.drag / long;
        // Kick and glide.
        let mut aim = want;
        if way.glides && !hurry {
            if self.rests && speed < 0.90 * want {
                self.rests = false;
            } else if !self.rests && speed > 1.08 * want {
                self.rests = true;
            }
            aim = 1.14 * want;
        } else {
            self.rests = false;
        }
        let over = speed - 1.15 * want;
        let soft = |rate: f32| 1.0 - (-rate * dt).exp();
        self.brake += (smooth(0.0, 0.5 * want.max(0.12 * long), over) - self.brake) * soft(5.0);

        // How fast would the water have to be left behind to gain what is
        // missing? Half of it is done by beating faster, half by swinging
        // further, as far as each will go.
        let gain = ((aim - speed) * if hurry { 2.6 } else { 0.7 }).min(way.strong);
        let still = self.rests || over > 0.0 || want < 0.02 * long;
        let pull = (speed * speed + gain.max(-0.5 * drag * speed * speed) / drag)
            .max(0.0)
            .sqrt();
        let most = way.swing[1] / way.swing[0];
        let far = if hurry {
            most
        } else {
            1.0 + 0.45 * (most - 1.0)
        };
        let between = (0.5 * (speed + pull)).max(0.05 * long);
        let mut wide = (pull / between).clamp(0.55, far);
        let mut rate = way.rate(pull / wide / long);
        if !hurry {
            // In its own time it does not strain.
            rate = rate.min(1.7 * way.rate(aim / long));
        }
        if still {
            (wide, rate) = (0.0, self.rate);
        }
        let swing = wide * way.swing[0];
        if swing > 0.0 && self.swing < 0.015 {
            // From rest it draws its tail up first, then throws it down.
            self.phase = if way.rises || self.phase < 0.5 {
                0.0
            } else {
                0.5
            };
        }
        self.rate += (rate - self.rate) * soft(3.0 * rate.max(0.3));
        // The swing is taken up, and let go, within a beat.
        self.swing += (swing - self.swing) * soft(2.6 * self.rate.max(0.2));
        self.hard = ((self.swing / way.swing[0] - 1.0) / (most - 1.0)).clamp(0.0, 1.0);
        self.phase = (self.phase + self.rate * dt).fract();

        let c = (self.phase * TAU).cos();
        let down = way.down[0] + (way.down[1] - way.down[0]) * self.hard;
        let held = way.speed(self.rate) * long * self.swing / way.swing[0];
        let push = held * held * 2.0 * c * c * (1.0 - down * c);
        let slow = speed * speed + self.brake * (9.0 * speed * speed + 14.0 * long * speed);
        (speed + drag * (push - slow) * dt).max(0.0)
    }

    /// Bends with a turn of `yaw` and a climb of `tilt` radians a second.
    pub fn bend(&mut self, way: &Way, long: f32, dt: f32, speed: f32, yaw: f32, tilt: f32) {
        let soft = |rate: f32| 1.0 - (-rate * dt).exp();
        // A body follows itself round the bend.
        let round = 0.65 * long / speed.max(0.35 * long);
        let bent = |w: f32, most: f32| most * (w * round / most).tanh();
        self.turn += (bent(yaw, way.supple) - self.turn) * soft(7.0);
        self.dive += (bent(tilt, 0.6 * way.supple) - self.dive) * soft(7.0);
        let lean = -way.bank * (yaw * speed / (0.30 * 9.81)).tanh();
        self.roll += (lean - self.roll) * soft(3.0);
    }

    /// How far the midline at `x` lengths from the snout is up (or left), in
    /// lengths.
    #[must_use]
    pub fn off(&self, way: &Way, x: f32) -> f32 {
        let m = way.mark(x, self.hard);
        0.5 * self.swing * m.length() * (self.phase * TAU + m.to_angle()).sin()
    }

    /// How the tail fin points: with the water that comes at it, but not all
    /// the way, so that it pushes.
    fn fin(&self, way: &Way, long: f32, speed: f32) -> f32 {
        let rise = PI * self.rate * self.swing * long;
        // As it was filmed, it pitches in a plain sine; between beats it lies
        // still in line with the body.
        way.feather
            * rise.atan2(speed.max(0.25 * long)).min(1.15)
            * (self.phase * TAU).cos()
            * smooth(0.0, 0.16, self.swing)
    }

    /// Lays the joints of a spine on the midline.
    ///
    /// `joints` are the places of the spine's joints back from the snout, in
    /// lengths; the trunk is all before the second, the tail fin all behind
    /// the last. `rest` is where they start at rest, `frame` how the animal
    /// as a whole points (+z ahead, +y up) and `at` where its first joint
    /// would be if it did not swing.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn spine(
        &self,
        way: &Way,
        long: f32,
        speed: f32,
        joints: &[f32],
        rest: &[Vec3],
        frame: Quat,
        at: Vec3,
    ) -> Vec<(Quat, Vec3)> {
        let n = joints.len();
        let whole = frame * Quat::from_rotation_z(self.roll);
        // Angle of each piece above (or left of) the way it goes.
        let mut lines: Vec<f32> = (0..n)
            .map(|k| {
                if k + 1 == n {
                    return self.fin(way, long, speed);
                }
                let (a, b) = (if k == 0 { 0.0 } else { joints[k] }, joints[k + 1]);
                (self.off(way, a) - self.off(way, b)).atan2(b - a)
            })
            .collect();
        // Curled towards the belly: head and tail down.
        let curl = way.curl * self.hard;
        for (k, line) in lines.iter_mut().enumerate() {
            *line += curl * ((k as f32 + 0.5) / n as f32 - 0.45);
        }
        let beat = |a: f32| {
            if way.rises {
                Quat::from_rotation_x(-a)
            } else {
                Quat::from_rotation_y(a)
            }
        };
        let up = if way.rises { Vec3::Y } else { Vec3::X };
        // The turn is about the world's upright, wherever its back is now.
        let axis = Quat::from_rotation_z(-self.roll) * Vec3::Y;
        let trunk = (whole * beat(lines[0])).normalize();
        let start = at
            + whole
                * up
                * self
                    .off(way, 0.0)
                    .lerp(self.off(way, joints[1]), joints[0] / joints[1])
                * long;
        let mut out = vec![(trunk, start)];
        // The middle of the back bends most, the peduncle less, the fin least.
        let share = |k: usize| 1.0 + (PI * k as f32 / n as f32).sin();
        let all: f32 = (1..n).map(share).sum();
        for k in 1..n {
            let (turned, from) = out[k - 1];
            let s = share(k) / all;
            let round =
                Quat::from_axis_angle(axis, -self.turn * s) * Quat::from_rotation_x(self.dive * s);
            let turn = beat(lines[k] - lines[k - 1]) * round;
            out.push((
                (turned * turn).normalize(),
                from + turned * (rest[k] - rest[k - 1]),
            ));
        }
        out
    }

    /// How the left (`side` 1) or right (-1) breast fin turns on the trunk.
    #[must_use]
    pub fn fin_of_breast(&self, way: &Way, side: f32) -> Quat {
        // Laid back in a sprint, spread and tipped up to stop. A dolphin's
        // work against its flukes, a quarter of a beat behind, and so keep
        // its head steady.
        let back = 0.45 * self.hard * (1.0 - self.brake) - 0.25 * self.brake;
        let trim = if way.rises {
            1.1 * self.swing * (self.phase * TAU - 0.5 * PI).sin()
        } else {
            0.0
        };
        // The one inside the turn goes down.
        let inner = 0.22 * (self.turn / way.supple) * side;
        Quat::from_rotation_y(side * back)
            * Quat::from_rotation_z(-side * (0.10 * self.brake + inner))
            * Quat::from_rotation_x(trim - 0.75 * self.brake)
    }
}

#[cfg(test)]
mod tests;
