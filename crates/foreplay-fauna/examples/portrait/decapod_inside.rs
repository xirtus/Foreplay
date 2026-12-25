//! What a lobster and a crab hold inside their armour, laid out by the plan of
//! each kind.
//!
//! They are built the other way up from us: the heart lies on the back and the
//! nerve cord along the belly. Blood is nearly clear with a breath of blue,
//! and leaves the arteries into open spaces. Behind the face hangs a stomach
//! with teeth of its own; the great soft gland beside it digests, stores and
//! cleans. The gills stand in a chamber outside the body wall, under the free
//! edge of the shell. The tail is one muscle: ropes that wind round each other
//! to snap it shut, and thin straps over them to open it. In a claw every
//! fibre slants to a flat blade of tendon. Places are from general anatomy of
//! each family, not from one dissection.

use crate::hummingbird_inside::{Clay, IVORY, SOFT};
use crate::macaw::hash;
use bevy_math::{Quat, Vec3, vec3};
use foreplay_fauna::decapod::{Part, Piece, Plan};
use std::f32::consts::{PI, TAU};

const FLESH: Vec3 = vec3(0.56, 0.40, 0.345);
const BLOOD: Vec3 = vec3(0.22, 0.34, 0.46);
const NERVE: Vec3 = vec3(0.78, 0.70, 0.42);
const GLAND: Vec3 = vec3(0.35, 0.235, 0.050);
const CORAL: Vec3 = vec3(0.56, 0.130, 0.035);
const PALE: Vec3 = vec3(0.60, 0.42, 0.33);
const GILL: Vec3 = vec3(0.47, 0.35, 0.25);

type Frames = [(Quat, Vec3)];

/// Where the armour is taken away, by how far a place in the frame of its
/// piece's bone lies in the opening. None: the piece stays whole.
pub fn gone(plan: &Plan, p: &Piece) -> Option<impl Fn(Vec3) -> f32 + use<>> {
    let (shell, tail) = (plan.shell, plan.tail);
    let (part, bone, sideways) = (p.part, p.bone, plan.sideways);
    let hand = if tail.is_some() { 10 } else { 3 };
    let palm = plan.claw.map_or([0.0; 3], |c| {
        [c.palm * c.arm[2].long, c.arm[2].wide, c.arm[2].high]
    });
    let known = match part {
        Part::Shell | Part::Thorn | Part::Hair | Part::Knob => bone == 0,
        Part::Ring | Part::Flap => (1..=6).contains(&bone),
        Part::Hand => bone == hand,
        _ => false,
    };
    let known = known || (part == Part::Thorn && plan.claw.is_some() && bone == hand);
    known.then_some(move |v: Vec3| {
        if bone == 0 {
            let (back, front) = (shell[0][0], shell[shell.len() - 1][0]);
            let long = front - back;
            let [y, wide, _, low] = row(shell, v.z);
            (v.x + if sideways { 0.60 } else { 0.30 } * wide)
                .min(v.y - y + 0.30 * low)
                .min(v.z - back - 0.05 * long)
                .min(front - 0.13 * long - v.z)
        } else if bone == hand {
            // A window in the palm of its left claw.
            (v.x + 0.05 * palm[1])
                .min(v.z - 0.10 * palm[0])
                .min(0.93 * palm[0] - v.z)
                .min(0.78 * palm[2] - v.y.abs())
        } else {
            let r = tail.map_or([0.0; 4], |t| t.rings[bone - 1]);
            (v.x + 0.30 * r[1]).min(v.y + 0.30 * r[3])
        }
    })
}

/// The shell at `z`: its middle, half its width, its height above and below.
fn row(shell: &[[f32; 5]], z: f32) -> [f32; 4] {
    let i = shell
        .windows(2)
        .position(|w| w[1][0] >= z && w[1][0] > w[0][0])
        .unwrap_or(shell.len() - 2);
    let (a, b) = (shell[i], shell[i + 1]);
    let t = ((z - a[0]) / (b[0] - a[0]).max(1e-3)).clamp(0.0, 1.0);
    [1, 2, 3, 4].map(|k| a[k] + (b[k] - a[k]) * t)
}

struct Room<'a> {
    plan: &'a Plan,
    bones: &'a Frames,
    /// Half its width at the widest, for what is thick or thin.
    big: f32,
}

impl Room<'_> {
    /// In the shell: from its hind edge 0 to the front 1, up and left from its
    /// middle to its wall, from -1 to 1.
    fn at(&self, t: f32, up: f32, left: f32) -> Vec3 {
        let s = self.plan.shell;
        let (back, front) = (s[0][0], s[s.len() - 1][0]);
        let z = back + (front - back) * t;
        let [y, wide, high, low] = row(s, z);
        let y = y + up * if up > 0.0 { high } else { low };
        self.bones[0].1 + self.bones[0].0 * vec3(left * wide, y, z)
    }

    /// In the tail, 0 at its root to 6 at the fan.
    fn tail(&self, s: f32, up: f32, left: f32) -> Vec3 {
        let rings = self.plan.tail.expect("it has a tail").rings;
        let s = s.clamp(0.0, 5.999);
        let (i, f) = (s as usize, s.fract());
        let (a, b) = (rings[i], rings[(i + 1).min(5)]);
        let m = |k: usize| a[k] + (b[k] - a[k]) * f;
        let one = |i: usize, z: f32| {
            let (q, at) = self.bones[i + 1];
            at + q * vec3(left * m(1), up * if up > 0.0 { m(2) } else { m(3) }, z)
        };
        // Between two rings it bends softly.
        let here = one(i, -f * a[0]);
        if f > 0.5 && i < 5 {
            here.lerp(one(i + 1, (1.0 - f) * a[0]), f - 0.5)
        } else if f < 0.5 && i > 0 {
            here.lerp(one(i - 1, -(1.0 + f) * rings[i - 1][0]), 0.5 - f)
        } else {
            here
        }
    }

    /// The axes of the shell, stretched.
    fn axes(&self, left: f32, up: f32, ahead: f32) -> [Vec3; 3] {
        let q = self.bones[0].0;
        [q * Vec3::X * left, q * Vec3::Y * up, q * Vec3::Z * ahead]
    }
}

/// `deep` takes gills and tail muscles of its left side away.
pub fn build(c: &mut Clay, plan: &Plan, bones: &Frames, deep: bool) {
    let r = Room {
        plan,
        bones,
        big: plan.shell.iter().map(|r| r[2]).fold(0.0, f32::max),
    };
    let b = if plan.sideways { 0.46 * r.big } else { r.big };
    if plan.sideways {
        crab(c, &r, b);
    } else {
        lobster(c, &r, b);
        tail(c, &r, b, deep);
    }
    if let Some(k) = plan.claw {
        let hand = bones[if plan.tail.is_some() { 10 } else { 3 }];
        claw(
            c,
            hand,
            k.palm * k.arm[2].long,
            k.arm[2].wide,
            k.arm[2].high,
        );
    }
    for (i, leg) in plan.legs.iter().enumerate() {
        for s in [1.0f32, -1.0] {
            if deep && s > 0.0 {
                continue;
            }
            gills(c, &r, b, Vec3::from(leg.root), i, s);
        }
    }
}

/// A gland is a bush of blind fingers.
fn bush(c: &mut Clay, at: Vec3, half: [Vec3; 3], count: usize, thick: f32, colour: Vec3) {
    c.egg(SOFT, colour * 0.55, at, half.map(|h| h * 0.84), 0.10);
    for i in 0..count {
        let f = i as f32;
        let y = 1.0 - 2.0 * (f + 0.5) / count as f32;
        let a = f * 2.399_963;
        let flat = (1.0 - y * y).sqrt();
        let d = half[0] * (flat * a.cos()) + half[1] * y + half[2] * (flat * a.sin());
        let own = hash(f, 5.0);
        let side = (half[2] * (own - 0.5) + half[0] * (hash(f, 9.0) - 0.5)) * 0.50;
        let shade = colour * (0.75 + 0.5 * hash(f, 2.0));
        let way = [
            at + d * 0.66,
            at + d * 0.86 + side * 0.3,
            at + d * (0.96 + 0.08 * own) + side,
        ];
        c.rod(SOFT, shade, &way, |t| {
            thick * (0.8 + 0.4 * own) * (1.0 - t.powi(6)).max(0.0).sqrt()
        });
    }
}

/// A string of beads: eggs in their tube, or a gland in lobes.
fn beads(c: &mut Clay, way: &[Vec3], thick: f32, colour: Vec3) {
    c.rod(SOFT, colour, way, |t| {
        let knot = 0.86 + 0.14 * (t * 46.0).sin();
        thick * knot * (1.0 - (2.0 * t - 1.0).powi(8)).max(0.0).sqrt()
    });
}

fn vessel(c: &mut Clay, way: &[Vec3], thick: f32) {
    c.rod(SOFT, BLOOD, way, |t| thick * (1.0 - 0.55 * t));
}

fn nerve(c: &mut Clay, way: &[Vec3], thick: f32) {
    c.rod(SOFT, NERVE, way, |t| thick * (1.0 - 0.3 * t));
}

/// Its stomach: a wide bag with a mill of three teeth moved by its own small
/// muscles, and a sieve behind it.
fn stomach(c: &mut Clay, r: &Room, b: f32, t: f32, up: f32) {
    let bag = vec3(0.56, 0.36, 0.27);
    let at = r.at(t, up, 0.0);
    let z = r.bones[0].0 * Vec3::Z;
    let y = r.bones[0].0 * Vec3::Y;
    let x = r.bones[0].0 * Vec3::X;
    c.egg(SOFT, bag, at, r.axes(0.42 * b, 0.36 * b, 0.46 * b), 0.07);
    let sieve = at - z * 0.55 * b - y * 0.12 * b;
    c.egg(
        SOFT,
        bag * 0.85,
        sieve,
        r.axes(0.24 * b, 0.21 * b, 0.25 * b),
        0.09,
    );
    // Bars of the mill that show through its roof.
    let roof = at + y * 0.345 * b;
    for s in [1.0f32, -1.0] {
        c.bone(
            roof - z * 0.05 * b,
            roof + x * s * 0.27 * b - z * 0.10 * b - y * 0.07 * b,
            0.030 * b,
        );
        c.bone(
            roof + x * s * 0.27 * b - z * 0.10 * b - y * 0.07 * b,
            roof - z * 0.33 * b - y * 0.08 * b,
            0.022 * b,
        );
        for k in [0.0f32, 1.0] {
            let foot = roof + x * s * (0.10 + 0.10 * k) * b + z * (0.10 - 0.42 * k) * b
                - y * (0.02 + 0.08 * k) * b;
            c.meat(
                FLESH,
                &[
                    foot,
                    foot + y * 0.10 * b + z * (0.10 - 0.2 * k) * b,
                    foot + y * 0.20 * b + z * (0.26 - 0.5 * k) * b,
                ],
                0.045 * b,
            );
        }
    }
    c.bone(
        roof - z * 0.05 * b,
        roof - z * 0.33 * b - y * 0.08 * b,
        0.030 * b,
    );
    // Down to the mouth.
    c.rod(
        SOFT,
        bag * 0.9,
        &[
            at - y * 0.25 * b + z * 0.10 * b,
            at - y * 0.55 * b + z * 0.18 * b,
            at - y * 0.85 * b + z * 0.22 * b,
        ],
        |_| 0.10 * b,
    );
}

/// Its heart, with the slits through which the blood comes back.
fn heart(c: &mut Clay, r: &Room, at: Vec3, size: Vec3) {
    c.egg(SOFT, PALE, at, r.axes(size.x, size.y, size.z), 0.12);
    let q = r.bones[0].0;
    for s in [1.0f32, -1.0] {
        for (d, long) in [
            (vec3(0.45 * s, 0.86, 0.25), 0.20),
            (vec3(0.90 * s, 0.38, -0.15), 0.18),
            (vec3(0.40 * s, 0.84, -0.42), 0.15),
        ] {
            let p = at + q * (d * size);
            let lie = q * vec3(0.5 * s, -0.15, 1.0) * long * size.z;
            c.rod(SOFT, vec3(0.24, 0.10, 0.075), &[p - lie, p, p + lie], |t| {
                0.055 * size.x * (t * PI).sin().max(0.05)
            });
        }
        // Threads that hang it up.
        let p = at + q * (vec3(0.80 * s, 0.1, 0.60) * size);
        c.rod(
            SOFT,
            PALE,
            &[p, p + q * vec3(0.45 * s, 0.3, 0.4) * size.x],
            |_| 0.035 * size.x,
        );
    }
}

fn lobster(c: &mut Clay, r: &Room, b: f32) {
    stomach(c, r, b, 0.76, 0.22);
    let own = r.at(0.27, 0.56, 0.0);
    heart(c, r, own, vec3(0.30, 0.20, 0.36) * b);
    for s in [1.0f32, -1.0] {
        let at = |t: f32, up: f32, left: f32| r.at(t, up, left * s);
        bush(
            c,
            at(0.50, -0.06, 0.40),
            r.axes(0.27 * b, 0.42 * b, 0.62 * b),
            760,
            0.019 * b,
            GLAND,
        );
        bush(
            c,
            at(0.17, -0.12, 0.32),
            r.axes(0.22 * b, 0.30 * b, 0.52 * b),
            460,
            0.018 * b,
            GLAND * 0.92,
        );
        beads(
            c,
            &[
                at(0.62, 0.50, 0.26),
                at(0.50, 0.60, 0.22),
                at(0.38, 0.44, 0.24),
                at(0.20, 0.30, 0.22),
                at(0.05, 0.36, 0.18),
            ],
            0.105 * b,
            CORAL,
        );
        beads(
            c,
            &[
                at(0.44, 0.46, 0.12),
                at(0.42, 0.50, 0.0),
                at(0.44, 0.46, -0.12),
            ],
            0.085 * b,
            CORAL,
        );
        // The closer of the jaw, from the roof of the shell down to it.
        for k in 0..3 {
            let k = k as f32;
            c.meat(
                FLESH,
                &[
                    at(0.55 + 0.035 * k, 0.88, 0.40 + 0.05 * k),
                    at(0.68 + 0.02 * k, 0.26, 0.46),
                    at(0.82, -0.55, 0.36),
                ],
                0.095 * b,
            );
        }
        // Straps from the tail that pull the shell down.
        for k in 0..3 {
            let k = k as f32;
            c.meat(
                FLESH * 0.95,
                &[
                    at(0.34 + 0.05 * k, -0.30 + 0.10 * k, 0.66),
                    at(0.18, -0.10 + 0.16 * k, 0.60),
                    at(0.0, 0.05 + 0.22 * k, 0.55),
                ],
                0.085 * b,
            );
        }
        // Its kidney lies at the root of the feeler, and is green.
        c.egg(
            SOFT,
            vec3(0.16, 0.30, 0.09),
            at(0.89, -0.36, 0.42),
            r.axes(0.14 * b, 0.10 * b, 0.15 * b),
            0.16,
        );
        c.egg(
            SOFT,
            vec3(0.56, 0.58, 0.46),
            at(0.88, -0.10, 0.46),
            r.axes(0.11 * b, 0.09 * b, 0.13 * b),
            0.10,
        );
        vessel(
            c,
            &[
                own + r.at(0.38, 0.5, 0.0) - r.at(0.27, 0.5, 0.0),
                at(0.52, 0.66, 0.30),
                at(0.72, 0.58, 0.50),
                at(0.90, 0.10, 0.48),
            ],
            0.034 * b,
        );
        vessel(
            c,
            &[own, at(0.40, 0.26, 0.20), at(0.50, 0.10, 0.36)],
            0.030 * b,
        );
        // Round the gullet, from brain to belly.
        nerve(
            c,
            &[
                at(0.93, 0.02, 0.05),
                at(0.86, -0.30, 0.17),
                at(0.76, -0.62, 0.12),
                at(0.70, -0.78, 0.03),
            ],
            0.022 * b,
        );
        nerve(
            c,
            &[
                at(0.93, 0.02, 0.05),
                at(0.96, 0.10, 0.22),
                at(0.985, 0.2, 0.40),
            ],
            0.020 * b,
        );
        for i in 0..5 {
            let t = 0.64 - 0.11 * i as f32;
            nerve(
                c,
                &[at(t, -0.80, 0.03), at(t, -0.84, 0.28), at(t, -0.70, 0.62)],
                0.018 * b,
            );
            c.rod(
                SOFT,
                NERVE,
                &[at(t + 0.06, -0.79, 0.045), at(t - 0.06, -0.79, 0.045)],
                |_| 0.022 * b,
            );
        }
    }
    c.egg(
        SOFT,
        NERVE,
        r.at(0.93, 0.02, 0.0),
        r.axes(0.10 * b, 0.05 * b, 0.06 * b),
        0.12,
    );
    for i in 0..6 {
        let t = 0.70 - 0.11 * i as f32;
        c.egg(
            SOFT,
            NERVE,
            r.at(t, -0.79, 0.0),
            r.axes(0.060 * b, 0.034 * b, 0.075 * b),
            0.08,
        );
    }
    vessel(
        c,
        &[
            own,
            r.at(0.45, 0.80, 0.0),
            r.at(0.72, 0.84, 0.0),
            r.at(0.93, 0.30, 0.0),
        ],
        0.034 * b,
    );
    // Down past the gut to the belly.
    vessel(
        c,
        &[own, r.at(0.23, 0.0, 0.08), r.at(0.24, -0.74, 0.0)],
        0.040 * b,
    );
    c.rod(
        SOFT,
        vec3(0.24, 0.13, 0.060),
        &[
            r.at(0.60, 0.10, 0.0),
            r.at(0.42, 0.22, 0.0),
            r.at(0.20, 0.20, 0.0),
            r.at(0.0, 0.40, 0.0),
        ],
        |_| 0.060 * b,
    );
}

fn tail(c: &mut Clay, r: &Room, b: f32, deep: bool) {
    for s in [1.0f32, -1.0] {
        if deep && s > 0.0 {
            continue;
        }
        let at = |k: f32, up: f32, left: f32| r.tail(k, up, left * s);
        let thin = |i: usize| 1.0 - 0.065 * i as f32;
        for i in 0..6usize {
            let k = i as f32;
            let end = |d: f32| (k + d).min(5.95);
            // Ropes that go over and under each other, from the wall high in
            // one ring to the belly two rings on.
            for (n, (up, left)) in [
                (0.40, 0.62),
                (0.10, 0.70),
                (0.42, 0.28),
                (-0.20, 0.66),
                (0.12, 0.13),
            ]
            .into_iter()
            .enumerate()
            {
                let n = n as f32;
                c.meat(
                    FLESH * (0.92 + 0.05 * n),
                    &[
                        at((k - 0.35 + 0.12 * n).max(0.0), up, left),
                        at(end(0.45), up - 0.30, left * 0.80 + 0.08),
                        at(end(1.15), -0.45, 0.40 - 0.06 * n),
                        at(end(1.75), -0.62, 0.22),
                    ],
                    0.27 * b * thin(i),
                );
            }
            // One that crosses them, and the straps along the back.
            c.meat(
                FLESH * 1.04,
                &[
                    at(k, -0.30, 0.20),
                    at(end(0.35), 0.18, 0.44),
                    at(end(0.75), 0.24, 0.62),
                    at(end(1.1), -0.05, 0.74),
                ],
                0.20 * b * thin(i),
            );
            for left in [0.20f32, 0.40, 0.58] {
                let up = 0.80 - 0.42 * left * left;
                c.meat(
                    FLESH * 1.06,
                    &[
                        at((k - 0.1).max(0.0), up, left),
                        at(end(0.45), up + 0.03, left + 0.04),
                        at(end(1.02), up, left - 0.03),
                    ],
                    0.105 * b * thin(i),
                );
            }
        }
    }
    let line = |up: f32, from: f32, to: f32| -> Vec<Vec3> {
        (0..=12)
            .map(|i| r.tail(from + (to - from) * i as f32 / 12.0, up, 0.0))
            .collect()
    };
    let gut = line(0.56, 0.0, 5.95);
    c.rod(SOFT, vec3(0.24, 0.13, 0.060), &gut, |t| {
        b * (0.062 + 0.004 * (t * 90.0).sin())
    });
    vessel(c, &line(0.70, 0.0, 5.9), 0.030 * b);
    c.rod(SOFT, NERVE, &line(-0.80, 0.0, 5.7), |_| 0.026 * b);
    vessel(c, &line(-0.90, 0.0, 5.5), 0.018 * b);
    for i in 0..6 {
        let k = i as f32 + 0.45;
        let (q, _) = r.bones[i + 1];
        let axes = [
            q * Vec3::X * 0.060 * b,
            q * Vec3::Y * 0.036 * b,
            q * Vec3::Z * 0.085 * b,
        ];
        c.egg(SOFT, NERVE, r.tail(k, -0.80, 0.0), axes, 0.08);
        for s in [1.0f32, -1.0] {
            nerve(
                c,
                &[
                    r.tail(k, -0.80, 0.0),
                    r.tail(k + 0.15, -0.78, 0.25 * s),
                    r.tail(k + 0.25, -0.60, 0.62 * s),
                ],
                0.014 * b,
            );
            vessel(
                c,
                &[
                    r.tail(k, 0.70, 0.0),
                    r.tail(k + 0.1, 0.62, 0.32 * s),
                    r.tail(k + 0.2, 0.30, 0.70 * s),
                ],
                0.016 * b,
            );
        }
    }
}

fn crab(c: &mut Clay, r: &Room, b: f32) {
    stomach(c, r, 0.92 * b, 0.76, 0.34);
    let own = r.at(0.36, 0.52, 0.0);
    heart(c, r, own, vec3(0.42, 0.20, 0.30) * b);
    for s in [1.0f32, -1.0] {
        let at = |t: f32, up: f32, left: f32| r.at(t, up, left * s);
        // The gland fills the front of the shell out to its teeth.
        bush(
            c,
            at(0.70, 0.18, 0.34),
            r.axes(0.36 * b, 0.26 * b, 0.30 * b),
            560,
            0.021 * b,
            GLAND,
        );
        bush(
            c,
            at(0.64, 0.16, 0.58),
            r.axes(0.40 * b, 0.20 * b, 0.27 * b),
            520,
            0.020 * b,
            GLAND * 0.94,
        );
        bush(
            c,
            at(0.30, 0.02, 0.17),
            r.axes(0.18 * b, 0.22 * b, 0.34 * b),
            320,
            0.019 * b,
            GLAND * 0.9,
        );
        beads(
            c,
            &[
                at(0.66, 0.52, 0.62),
                at(0.76, 0.56, 0.42),
                at(0.66, 0.60, 0.25),
                at(0.52, 0.56, 0.17),
                at(0.34, 0.38, 0.22),
                at(0.18, 0.26, 0.17),
            ],
            0.105 * b,
            CORAL,
        );
        beads(
            c,
            &[at(0.545, 0.52, 0.17), at(0.54, 0.54, 0.0)],
            0.090 * b,
            CORAL,
        );
        for k in 0..2 {
            let k = k as f32;
            c.meat(
                FLESH,
                &[
                    at(0.60 + 0.04 * k, 0.82, 0.20 + 0.03 * k),
                    at(0.70, 0.30, 0.26),
                    at(0.82, -0.45, 0.16),
                ],
                0.10 * b,
            );
        }
        c.egg(
            SOFT,
            vec3(0.16, 0.30, 0.09),
            at(0.90, 0.02, 0.24),
            r.axes(0.14 * b, 0.08 * b, 0.11 * b),
            0.16,
        );
        // The muscles that move the legs, each in its own chamber.
        for leg in r.plan.legs {
            let root = Vec3::from(leg.root) * vec3(s, 1.0, 1.0);
            let set = |v: Vec3| r.bones[0].1 + r.bones[0].0 * v;
            for up in [0.0f32, 1.0] {
                let inner = root * vec3(0.40, 1.0, 0.80) + Vec3::Y * (0.05 + 0.16 * up) * b;
                c.meat(
                    FLESH,
                    &[
                        set(inner),
                        set(root.lerp(inner, 0.5) + Vec3::Y * 0.06 * b),
                        set(root + Vec3::Y * 0.05 * b * up),
                    ],
                    0.12 * b,
                );
            }
            let hub = r.at(0.44, -0.62, 0.0);
            nerve(
                c,
                &[
                    hub,
                    set(root * vec3(0.5, 1.0, 0.9) - Vec3::Y * 0.10 * b),
                    set(root),
                ],
                0.022 * b,
            );
            vessel(
                c,
                &[
                    hub + Vec3::Y * 0.05 * b,
                    set(root * vec3(0.5, 1.0, 0.85)),
                    set(root),
                ],
                0.020 * b,
            );
        }
        vessel(
            c,
            &[
                own,
                at(0.58, 0.72, 0.20),
                at(0.76, 0.66, 0.36),
                at(0.92, 0.20, 0.30),
            ],
            0.030 * b,
        );
        vessel(
            c,
            &[own, at(0.46, 0.42, 0.26), at(0.60, 0.30, 0.44)],
            0.028 * b,
        );
        nerve(
            c,
            &[
                at(0.93, 0.10, 0.02),
                at(0.80, -0.25, 0.10),
                at(0.60, -0.58, 0.05),
                at(0.46, -0.62, 0.0),
            ],
            0.022 * b,
        );
    }
    c.egg(
        SOFT,
        NERVE,
        r.at(0.93, 0.10, 0.0),
        r.axes(0.11 * b, 0.05 * b, 0.06 * b),
        0.10,
    );
    // All the knots of its cord have grown into one.
    c.egg(
        SOFT,
        NERVE,
        r.at(0.44, -0.62, 0.0),
        r.axes(0.16 * b, 0.05 * b, 0.20 * b),
        0.06,
    );
    vessel(
        c,
        &[
            own,
            r.at(0.60, 0.78, 0.0),
            r.at(0.78, 0.86, 0.0),
            r.at(0.93, 0.40, 0.0),
        ],
        0.030 * b,
    );
    vessel(
        c,
        &[own, r.at(0.38, 0.0, 0.05), r.at(0.43, -0.58, 0.0)],
        0.036 * b,
    );
    c.rod(
        SOFT,
        vec3(0.24, 0.13, 0.060),
        &[
            r.at(0.58, 0.20, 0.0),
            r.at(0.40, 0.18, 0.0),
            r.at(0.20, 0.15, 0.0),
            r.at(0.03, -0.1, 0.0),
        ],
        |_| 0.050 * b,
    );
}

/// The gills over one leg: brushes in a lobster, stacks of leaves in a crab.
fn gills(c: &mut Clay, r: &Room, b: f32, root: Vec3, nth: usize, s: f32) {
    let (q, o) = r.bones[0];
    let set = |v: Vec3| o + q * (v * vec3(s, 1.0, 1.0));
    let s0 = r.plan.shell;
    let (back, front) = (s0[0][0], s0[s0.len() - 1][0]);
    if r.plan.sideways {
        // They lean together towards the heart.
        for k in 0..2 {
            let k = k as f32;
            let z = root.z * 0.92 - 0.09 * b * k;
            let foot = vec3(root.x * 1.02, root.y + 0.16 * b, z);
            let mid = vec3(root.x * 0.86, root.y + 0.62 * b, z * 0.8);
            let tip = vec3(
                root.x * 0.44,
                root.y + 0.86 * b,
                z * 0.45 + 0.10 * (back + front),
            );
            let n = 64;
            for i in 0..n {
                let t = i as f32 / (n - 1) as f32;
                let p = foot.lerp(mid, t).lerp(mid.lerp(tip, t), t);
                let run = (mid - foot).lerp(tip - mid, t).normalize();
                let x = run.cross(Vec3::Z).normalize();
                let y = run.cross(x);
                let size = 0.125 * b * (1.0 - 0.72 * t) * (0.6 + 0.4 * (t * 8.0).min(1.0));
                let flip = |v: Vec3| q * (v * vec3(s, 1.0, 1.0));
                c.egg(
                    SOFT,
                    GILL * (1.10 + 0.12 * hash(i as f32, k)),
                    set(p),
                    [
                        flip(x) * size,
                        flip(run) * 0.0095 * b,
                        flip(y) * size * 0.75,
                    ],
                    0.0,
                );
            }
            c.rod(SOFT, BLOOD * 0.9, &[set(foot), set(mid), set(tip)], |t| {
                0.022 * b * (1.0 - 0.6 * t)
            });
        }
        return;
    }
    for k in 0..4 {
        let kf = k as f32;
        let own = hash(nth as f32 * 7.0 + kf, 3.0);
        let z = root.z + (kf - 1.5) * 0.115 * b;
        let z = z.clamp(back + 0.10 * (front - back), front);
        let [y0, wide, high, low] = row(s0, z);
        let out = 0.80 - 0.07 * (k % 2) as f32;
        let wall = |a: f32| {
            vec3(
                out * wide * a.cos(),
                y0 + out * a.sin() * if a > 0.0 { high } else { low },
                z - 0.10 * b * (a + 0.6),
            )
        };
        let to = 0.62 + 0.24 * own - 0.10 * kf.min(1.0);
        let way: Vec<Vec3> = (0..6)
            .map(|i| wall(-0.72 + (to + 0.72) * i as f32 / 5.0))
            .collect();
        c.rod(
            SOFT,
            GILL * 1.25,
            &way.iter().map(|p| set(*p)).collect::<Vec<_>>(),
            |t| 0.026 * b * (1.0 - 0.7 * t),
        );
        let n = 46;
        for i in 0..n {
            let t = (i as f32 + 0.5) / n as f32;
            let a = -0.72 + (to + 0.72) * t;
            let (p, run) = (wall(a), (wall(a + 0.01) - wall(a - 0.01)).normalize());
            let away = vec3(a.cos(), a.sin(), 0.0);
            let side = run.cross(away).normalize();
            let long = 0.115 * b * (1.0 - 0.75 * t) * (0.5 + 0.5 * (t * 7.0).min(1.0));
            for j in 0..9 {
                let g = (j as f32 + 0.5 * (i % 2) as f32) / 9.0 * TAU;
                let d = away * g.cos() + side * g.sin();
                let shade = GILL * (0.80 + 0.45 * hash(i as f32 + 60.0 * kf, j as f32));
                let way = [
                    p,
                    p + (d + run * 0.35) * long * 0.6,
                    p + (d + run * 0.95) * long,
                ]
                .map(&set);
                let from = c.tris.len();
                let way = way.map(|v| v * c.mm);
                crate::macaw::tube(
                    c.tris,
                    SOFT,
                    &way,
                    |t| 0.0105 * b * c.mm * (1.0 - 0.5 * t),
                    4,
                    5,
                );
                for t in &mut c.tris[from..] {
                    for v in &mut t.c {
                        v.colour = shade;
                    }
                }
            }
        }
    }
}

/// What moves the finger of a claw: `hand` is its frame, `long` its palm.
fn claw(c: &mut Clay, hand: (Quat, Vec3), long: f32, wide: f32, high: f32) {
    let set = |x: f32, y: f32, z: f32| hand.1 + hand.0 * vec3(x * wide, y * high, z * long);
    // Two blades of tendon from the finger back into the palm: a broad one
    // that shuts it and a slim one that opens it.
    for (y, broad, len, many) in [(0.02f32, 0.40f32, 0.80f32, 26), (0.52, 0.16, 0.62, 16)] {
        let blade = |t: f32| {
            set(
                0.0,
                y + (0.40 - y) * t.powi(3) * 0.5,
                0.12 + (0.98 - 0.12) * t,
            )
        };
        c.rod(
            SOFT,
            IVORY * 1.35,
            &[blade(0.10), blade(0.4), blade(0.7), blade(1.0)],
            |t| 0.06 * high * (0.5 + (t * PI).sin()),
        );
        for i in 0..many {
            let t = (i as f32 + 0.5) / many as f32;
            for s in [1.0f32, -1.0] {
                for up in [1.0f32, -1.0] {
                    let from = blade(0.12 + 0.80 * t);
                    let room = (1.0 - (2.0 * t - 1.0).powi(4)).max(0.2);
                    let to = set(
                        0.70 * s * room,
                        y + up * broad * room * 1.2,
                        0.02 + len * t * 0.92,
                    );
                    let mid =
                        from.lerp(to, 0.5) + hand.0 * vec3(0.10 * wide * s, 0.05 * high * up, 0.0);
                    c.meat(
                        FLESH * (0.9 + 0.2 * hash(i as f32, s + 2.0 * up)),
                        &[from, mid, to],
                        0.075 * high * (0.6 + broad),
                    );
                }
            }
        }
    }
}
