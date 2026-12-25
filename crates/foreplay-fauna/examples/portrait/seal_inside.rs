//! A true seal opened: skeleton, muscles, organs, vessels, nerves.
//!
//! Its neck is folded in an S and shoots out like that of a heron. The big
//! muscles lie along the loins, for the hind end drives it; those of the
//! breast are small. The hind foot is as long as the shank, its outer toes the
//! strongest, and it cannot turn ahead. A wide vein lies in the canal of the
//! spine over the yellow cord, another swells behind the liver, and both hold
//! the blood that carries it through a dive; so does a large dark spleen. The
//! gut is some fifteen times as long as the seal. General knowledge, drawn
//! into the measured outline: a place is given as how far along its line it
//! lies, and in shares of half the height and width there, so that one set of
//! numbers serves every kind.

use crate::eye;
use crate::flamingo_inside::{ARTERY, Bow, NERVE, RING, VEIN};
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, MEAT, RED, SINEW, SOFT, look};
use crate::seal::Seal;
use crate::smooth;
use crate::trace::{Corner, Matter, Tri};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::seal::{Coat, Kind, Oar, Paddle, Posture};
use foreplay_fauna::shape::nets;
use std::f32::consts::{PI, TAU};

const SKIN: u16 = 60;
const LIVER: Vec3 = vec3(0.150, 0.026, 0.017);
const GUT: Vec3 = vec3(0.60, 0.29, 0.225);
const TEETH: Vec3 = vec3(0.78, 0.72, 0.58);

pub struct Opened {
    pub tris: Vec<Tri>,
    pub long: f32,
    skin: Seal,
}

/// The seal that is filled, in millimetres.
struct Plan {
    kind: Kind,
    pose: Posture,
    /// From the eyes to the tail, and all against a harbour seal.
    long: f32,
    k: f32,
    deep: bool,
    /// How large its skull is against that of a harbour seal.
    skull: f32,
}

impl Opened {
    /// `deep` opens its right side down to the organs, the skin and blubber of
    /// the left side behind them.
    pub fn new(kind: Kind, coat: &Coat, deep: bool) -> Self {
        let long = kind.trunk[kind.trunk.len() - 1][0] * 1000.0;
        let plan = Plan {
            kind,
            pose: Posture::stretched(kind),
            long,
            k: long / 1500.0,
            deep,
            skull: kind.sight.at.z * kind.mm / 0.0374,
        };
        let mut tris = Vec::new();
        let mut c = Clay {
            tris: &mut tris,
            mm: 0.001,
        };
        plan.head(&mut c);
        plan.frame(&mut c);
        for s in [1.0, -1.0] {
            plan.limbs(&mut c, s);
            plan.muscles(&mut c, s);
        }
        if deep {
            plan.organs(&mut c);
            plan.half(&mut tris, coat);
        }
        Self {
            tris,
            long: long * 0.001,
            skin: Seal::empty(plan.pose),
        }
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let plain = |(colour, rough, gloss, n): (Vec3, f32, f32, Vec3)| Matter {
            colour,
            through: Vec3::ZERO,
            rough,
            gloss,
            n,
            film: Vec2::ZERO,
        };
        match kind {
            BONE..=SOFT => {
                let mm = Corner {
                    p: c.p * 1000.0,
                    uv: vec2(c.uv.x, c.uv.y * 1000.0),
                    ..*c
                };
                Some(plain(look(kind, &mm)))
            }
            SKIN => Some(plain((c.colour, 0.38, 0.045, c.n))),
            _ => self.skin.matter(kind, c, fine),
        }
    }
}

fn axes(x: f32, y: f32, z: f32) -> [Vec3; 3] {
    [Vec3::X * x, Vec3::Y * y, Vec3::Z * z]
}

fn round(t: f32) -> f32 {
    (1.0 - (2.0 * t - 1.0).abs().powi(8)).max(0.02).sqrt()
}

fn tone(k: usize) -> f32 {
    0.90 + 0.05 * ((k * 7) % 5) as f32
}

impl Plan {
    /// `t` of the way along it, `u` up and `w` out in shares of its half size.
    fn at(&self, t: f32, u: f32, w: f32) -> Vec3 {
        let [high, wide, low] = self.kind.at(t * self.long * 0.001).map(|m| m * 1000.0);
        vec3(-t * self.long, u * high - low, w * wide)
    }

    /// On the wall of the trunk, `deep` under the skin: `r` is 0 at the middle
    /// of the belly and half a turn at the spine.
    fn wall(&self, t: f32, r: f32, deep: f32) -> Vec3 {
        let [high, wide, low] = self.kind.at(t * self.long * 0.001).map(|m| m * 1000.0);
        // Blubber thins out towards the head and the tail.
        let deep = (deep * self.k).min(0.55 * high.min(wide));
        let p = vec3(
            -t * self.long,
            -(high - deep) * r.cos() - low,
            (wide - deep) * r.sin(),
        );
        // All that runs to the head takes hold of the back of the skull.
        let skull = vec3(-68.0, -18.0 - 36.0 * r.cos(), 46.0 * r.sin()) * self.skull;
        p.lerp(skull, smooth(0.155, 0.068, t))
    }

    /// Fibres that hug the trunk from one place on it to another.
    fn band(&self, from: (f32, f32), to: (f32, f32), deep: f32, s: f32) -> Vec<Vec3> {
        (0..=8)
            .map(|i| {
                let t = i as f32 / 8.0;
                let mix = |a: f32, b: f32| a + (b - a) * t;
                self.wall(mix(from.0, to.0), mix(from.1, to.1) * s, deep)
            })
            .collect()
    }

    fn spine(&self) -> Bow {
        let skull = vec3(-88.0, -26.0, 0.0) * self.skull;
        let mut way = vec![skull];
        for (t, u) in [
            (0.105, 0.18),
            (0.150, -0.10),
            (0.195, -0.12),
            (0.240, 0.22),
            (0.300, 0.46),
            (0.400, 0.53),
            (0.520, 0.55),
            (0.640, 0.52),
            (0.760, 0.44),
            (0.860, 0.34),
            (0.930, 0.24),
            (1.000, 0.10),
        ] {
            way.push(self.at(t, u, 0.0));
        }
        Bow::new(&way)
    }

    /// How far along the spine it reaches `t` of the line.
    fn when(&self, spine: &Bow, t: f32) -> f32 {
        (0..=600)
            .map(|i| i as f32 / 600.0)
            .find(|&a| spine.at(a).x <= -t * self.long)
            .unwrap_or(1.0)
    }

    /// The left half of its skin with the blubber under it.
    fn half(&self, tris: &mut Vec<Tri>, coat: &Coat) {
        let k = self.k;
        let shell = |p: Vec3| {
            let d = self.pose.far(p);
            let s = -p.x * 1000.0 / self.long;
            let fat = 0.026 * k * smooth(0.03, 0.22, s) * smooth(1.02, 0.80, s) + 0.004 * k;
            d.max(-d - fat).max(p.z + 0.003)
        };
        let m = 0.001 * self.long;
        let skin = nets(
            vec3(-1.22 * m, -0.24 * m, -0.24 * m),
            vec3(0.13 * k.max(self.skull), 0.14 * m, 0.01),
            0.0034 * k,
            &shell,
        );
        for t in &skin.tris {
            tris.push(Tri {
                c: t.map(|i| {
                    let p = skin.p[i];
                    let in_fat = smooth(-0.0022, -0.0045, self.pose.far(p));
                    let lump = 0.94 + 0.06 * (p.x * 210.0 / k).sin() * (p.y * 260.0 / k).cos();
                    let dye = coat.dye(&self.kind, self.pose.rest(p));
                    Corner {
                        p,
                        n: skin.n[i],
                        colour: dye.lerp(vec3(0.72, 0.56, 0.42) * lump, in_fat),
                        uv: Vec2::ZERO,
                    }
                }),
                kind: SKIN,
            });
        }
    }

    #[allow(clippy::too_many_lines)]
    fn head(&self, c: &mut Clay) {
        let g = self.skull;
        let v = |x: f32, y: f32, z: f32| vec3(x, y, z) * g;
        let egg = |c: &mut Clay, kind: u16, colour: Vec3, at: Vec3, half: [Vec3; 3], bumps: f32| {
            c.egg(kind, colour, at * g, half.map(|h| h * g), bumps);
        };
        // A round thin-walled brain case, a mere bar between the great eyes,
        // a short deep snout.
        egg(
            c,
            BONE,
            IVORY,
            vec3(-58.0, -7.0, 0.0),
            axes(50.0, 41.0, 49.0),
            0.02,
        );
        egg(
            c,
            BONE,
            IVORY,
            vec3(-2.0, 3.0, 0.0),
            axes(44.0, 15.0, 9.0),
            0.02,
        );
        egg(
            c,
            BONE,
            IVORY,
            vec3(50.0, -22.0, 0.0),
            [vec3(33.0, -8.0, 0.0), vec3(4.0, 20.0, 0.0), Vec3::Z * 19.0],
            0.02,
        );
        egg(
            c,
            BONE,
            IVORY,
            vec3(28.0, -43.0, 0.0),
            axes(54.0, 7.0, 23.0),
            0.02,
        );
        egg(
            c,
            SOFT,
            vec3(0.045, 0.030, 0.026),
            vec3(76.0, -20.0, 0.0),
            axes(7.0, 12.0, 11.0),
            0.0,
        );
        for s in [1.0f32, -1.0] {
            let at = |x: f32, y: f32, z: f32| v(x, y, z * s);
            let sight = self.kind.sight;
            let ball = sight.ball * self.kind.mm * 1000.0;
            let mid = sight.at * self.kind.mm * 1000.0;
            // The drum of the ear, swollen, under the brain case.
            egg(
                c,
                BONE,
                IVORY,
                vec3(-60.0, -43.0, 27.0 * s),
                axes(19.0, 13.0, 14.0),
                0.01,
            );
            // A cheek bone, bowed wide under the eye.
            c.rod(
                BONE,
                IVORY,
                &[
                    at(48.0, -36.0, 20.0),
                    at(22.0, -35.0, 41.0),
                    at(-12.0, -31.0, 54.0),
                    at(-42.0, -28.0, 50.0),
                    at(-62.0, -26.0, 36.0),
                ],
                |t| g * (5.2 + 1.4 * (t * PI).sin()),
            );
            c.rod(
                BONE,
                IVORY,
                &[
                    at(-12.0, -31.0, 54.0),
                    at(-24.0, -20.0, 53.0),
                    at(-30.0, -10.0, 48.0),
                ],
                |t| g * (4.4 - 2.6 * t),
            );
            let side = vec3(1.0, 1.0, s);
            eye::set(
                c.tris,
                sight.who,
                mid * 0.001 * side,
                [sight.axes()[2] * side, Vec3::X],
                [ball * 0.001, 0.80 * ball * 0.001],
                |p| p,
            );
            // The muscles that turn the ball.
            let [ahead, up, out] = sight.axes();
            for k in 0..6 {
                let a = k as f32 / 6.0 * TAU;
                let rim = mid + (ahead * a.cos() + up * a.sin()) * 0.86 * ball - out * 0.30 * ball;
                let back = mid - out * 1.45 * ball + vec3(-6.0, 0.0, 0.0) * g;
                c.meat(
                    RED,
                    &[
                        back * side,
                        back.lerp(rim, 0.55) * side - out * side * 2.0,
                        rim * side,
                    ],
                    4.4 * g,
                );
            }
            // Lower jaw.
            c.rod(
                BONE,
                IVORY,
                &[
                    at(82.0, -68.0, 5.0),
                    at(56.0, -74.0, 14.0),
                    at(16.0, -74.0, 29.0),
                    at(-24.0, -64.0, 42.0),
                    at(-46.0, -42.0, 46.0),
                ],
                |t| g * (7.0 - 2.0 * t),
            );
            egg(
                c,
                BONE,
                IVORY,
                vec3(81.0, -68.0, 4.5 * s),
                axes(7.5, 7.5, 6.5),
                0.02,
            );
            egg(
                c,
                BONE,
                IVORY,
                vec3(-27.0, -46.0, 43.0 * s),
                [vec3(11.0, 3.0, 0.0), vec3(-4.0, 22.0, 0.0), Vec3::Z * 3.0],
                0.02,
            );
            // Cheek teeth with a row of points each, eye teeth, small ones.
            for (from, base, tip) in [(56.0f32, -49.0f32, -59.0f32), (52.0, -68.0, -58.0)] {
                for k in 0..5 {
                    let x = from - 11.0 * k as f32;
                    let z = 15.0 + 0.22 * (from - x);
                    for (o, high) in [(-3.6f32, 0.62f32), (0.0, 1.0), (3.6, 0.66)] {
                        c.rod(
                            BONE,
                            TEETH,
                            &[
                                at(x + o * 0.5, base, z),
                                at(x + o * 0.9, base + (tip - base) * 0.5 * high, z),
                                at(x + o - 0.8, base + (tip - base) * high, z),
                            ],
                            |t| g * 2.6 * (1.0 - 0.85 * t),
                        );
                    }
                }
            }
            for (x, a, b) in [(69.0f32, -46.0f32, -65.0f32), (71.0, -70.0, -53.0)] {
                c.rod(
                    BONE,
                    TEETH,
                    &[
                        at(x, a, 11.0),
                        at(x + 3.0, (a + b) * 0.5, 12.5),
                        at(x + 1.0, b, 12.0),
                    ],
                    |t| g * 3.7 * (1.0 - 0.86 * t),
                );
            }
            for k in 0..3 {
                let z = 1.8 + 3.0 * k as f32;
                c.rod(
                    BONE,
                    TEETH,
                    &[at(79.0, -46.0, z), at(81.0, -51.0, z), at(80.0, -57.0, z)],
                    |t| g * 1.6 * (1.0 - 0.7 * t),
                );
            }
            // Temple and cheek.
            for k in 0..7 {
                let a = 0.35 + 2.3 * k as f32 / 6.0;
                let from = at(-56.0 + 43.0 * a.cos(), -6.0 + 35.0 * a.sin(), 27.0);
                let to = at(-27.0, -34.0, 47.0);
                c.meat(
                    RED * (0.92 + 0.05 * k as f32),
                    &[from, from.lerp(to, 0.5) + at(0.0, 5.0, 13.0), to],
                    10.5 * g,
                );
            }
            for k in 0..5 {
                let k = k as f32;
                c.meat(
                    DEEP * (1.0 + 0.07 * k),
                    &[
                        at(16.0 - 14.0 * k, -36.0, 48.0),
                        at(6.0 - 13.0 * k, -55.0, 51.0),
                        at(0.0 - 11.0 * k, -76.0, 35.0),
                    ],
                    9.5 * g,
                );
            }
            // Those that move the lips and the whiskers: a thick fan.
            for k in 0..8 {
                let k = k as f32;
                c.meat(
                    RED * (1.0 + 0.05 * (k % 3.0)),
                    &[
                        at(24.0 + 3.0 * k, -14.0 - 3.4 * k, 17.0 + 2.2 * k),
                        at(54.0 + 1.5 * k, -20.0 - 4.4 * k, 26.0 + 0.8 * k),
                        at(86.0 - 3.2 * k, -30.0 - 4.2 * k, 19.0 + 1.6 * k),
                    ],
                    6.2 * g,
                );
            }
            if self.kind.reach[1].x > 200.0 {
                // A bull's trunk: fans of muscle that swell it and lift it.
                for k in 0..11 {
                    let t = k as f32 / 10.0;
                    let r = 0.30 + 2.5 * t;
                    let ring = |x: f32, y: f32, wide: f32| {
                        vec3(x, y + wide * r.cos(), 0.86 * wide * r.sin() * s)
                            * self.kind.mm
                            * 1000.0
                    };
                    c.meat(
                        RED * tone(k),
                        &[
                            ring(58.0, -52.0, 50.0),
                            ring(140.0, -88.0, 72.0),
                            ring(212.0, -146.0, 70.0),
                            ring(240.0, -196.0, 66.0),
                            ring(222.0, -246.0, 40.0),
                        ],
                        20.0,
                    );
                }
            }
            for k in 0..3 {
                let z = 5.0 + 7.0 * k as f32;
                c.meat(
                    DEEP,
                    &[
                        at(68.0 - 8.0 * k as f32, -76.0, z),
                        at(24.0, -82.0, z),
                        at(-40.0, -78.0, z),
                    ],
                    7.0 * g,
                );
            }
        }
        egg(
            c,
            SOFT,
            vec3(0.50, 0.15, 0.14),
            vec3(34.0, -60.0, 0.0),
            axes(42.0, 7.0, 14.0),
            0.03,
        );
    }

    #[allow(clippy::too_many_lines)]
    fn frame(&self, c: &mut Clay) {
        let k = self.k;
        let spine = self.spine();
        let ends: Vec<f32> = [0.262, 0.590, 0.775, 0.845, 1.0]
            .iter()
            .map(|&t| self.when(&spine, t))
            .collect();
        let mut from = 0.0;
        for (part, count) in [7, 15, 5, 3, 11].into_iter().enumerate() {
            let to = ends[part];
            for i in 0..count {
                let g = |x: f32| from + (to - from) * (i as f32 + x) / count as f32;
                let (p, z) = (spine.at(g(0.05)), spine.at(g(0.90)));
                let run = (z - p).normalize_or(Vec3::NEG_X);
                let back = Vec3::Z.cross(run);
                let back = if back.y > 0.0 { back } else { -back };
                let far = i as f32 / count as f32;
                let (thick, crest, wing) = [
                    (12.5, 8.0 + 8.0 * far, 22.0),
                    (13.5, 24.0 - 6.0 * far, 15.0),
                    (16.0, 19.0, 44.0),
                    (14.0, 12.0, 26.0),
                    (
                        11.0 * (1.0 - far).powf(0.8) + 2.0,
                        7.0 * (1.0 - far),
                        10.0 * (1.0 - far),
                    ),
                ][part];
                let (thick, crest, wing) = (thick * k, crest * k, wing * k);
                c.bone(p, z, thick);
                // The pad between two.
                c.egg(
                    SOFT,
                    RING,
                    spine.at(g(0.975)),
                    axes(3.5 * k, thick * 0.9, thick * 0.9),
                    0.0,
                );
                let m = p.lerp(z, 0.5);
                if crest > 1.5 * k {
                    for j in 0..3 {
                        let o = run * (j as f32 - 1.0) * 4.5 * k;
                        c.bone(
                            m + o,
                            m + o + back * (thick + crest) + run * 8.0 * k,
                            4.0 * k,
                        );
                    }
                }
                if wing > 2.0 * k {
                    for s in [1.0f32, -1.0] {
                        c.bone(
                            m,
                            m + Vec3::Z * s * (thick * 0.6 + wing) - Vec3::Y * 4.0 * k
                                + run * 5.0 * k,
                            4.6 * k,
                        );
                    }
                }
            }
            from = to;
        }
        // The cord in the back of the spine, and the wide vein over it.
        for (up, thick, colour) in [(14.0f32, 4.4f32, NERVE), (20.5, 5.4, VEIN)] {
            let line: Vec<Vec3> = (0..=40)
                .map(|i| spine.at(0.02 + 0.80 * i as f32 / 40.0) + Vec3::Y * up * k)
                .collect();
            c.rod(SOFT, colour, &line, |t| (thick - 1.6 * t) * k);
        }

        // Ribs lean back, and gristle brings them forward to the breastbone.
        for i in 0..15 {
            let n = i as f32;
            let x = 0.268 + 0.0215 * n;
            let from = spine.at(self.when(&spine, x));
            for s in [1.0f32, -1.0] {
                let open = self.deep && s > 0.0;
                let floating = n > 9.0;
                let reach = if floating {
                    1.05 + 0.16 * (n - 9.0)
                } else {
                    0.62
                };
                let stop = if open { 2.34 } else { reach };
                let lean = 0.036 + 0.0032 * n;
                let place = |r: f32| self.wall(x + lean * (2.70 - r) / 2.2, r * s, 42.0);
                let line: Vec<Vec3> = (0..=12)
                    .map(|j| match j {
                        0 => from + Vec3::Z * 11.0 * s * k,
                        _ => place(2.55 + (stop - 2.55) * j as f32 / 12.0),
                    })
                    .collect();
                c.rod(BONE, IVORY, &line, |t| (5.4 - 1.2 * t) * k);
                if !floating && !open {
                    let end = self.wall(0.225 + 0.024 * n, 0.06 * s, 40.0);
                    let a = place(reach);
                    c.rod(
                        BONE,
                        RING * 1.15,
                        &[a, a.lerp(end, 0.5) - Vec3::Y * 7.0 * k, end],
                        |_| 4.2 * k,
                    );
                }
            }
        }
        for i in 0..9 {
            let x = 0.215 + 0.0265 * i as f32;
            c.bone(
                self.wall(x, 0.0, 40.0),
                self.wall(x + 0.024, 0.0, 40.0),
                7.0 * k,
            );
        }
        for s in [1.0f32, -1.0] {
            // The hip bone is short ahead of the joint and bent out there.
            let at = |t: f32, u: f32, w: f32| self.at(t, u, w * s);
            c.rod(
                BONE,
                IVORY,
                &[
                    at(0.768, 0.40, 0.58),
                    at(0.792, 0.32, 0.30),
                    at(0.832, 0.12, 0.34),
                    at(0.878, -0.05, 0.32),
                    at(0.920, -0.10, 0.34),
                ],
                |t| (8.0 + 5.0 * (2.0 * t - 1.0).powi(2)) * k,
            );
            c.rod(
                BONE,
                IVORY,
                &[
                    at(0.832, 0.04, 0.34),
                    at(0.862, -0.30, 0.20),
                    at(0.918, -0.44, 0.10),
                    at(0.922, -0.14, 0.32),
                ],
                |_| 5.6 * k,
            );
        }
    }

    fn oar(&self, hind: bool, s: f32) -> (Oar, Paddle) {
        let i = usize::from(s > 0.0) + if hind { 2 } else { 0 };
        let paddle = if hind { self.kind.hind } else { self.kind.fore };
        (self.pose.oars[i], paddle)
    }

    /// Shoulder, elbow and wrist; hip, knee and heel.
    fn joints(&self, s: f32) -> [Vec3; 6] {
        let place = |hind: bool, x: f32| {
            let (o, p) = self.oar(hind, s);
            o.place(Vec3::X * x * p.long) * 1000.0
        };
        [
            self.at(0.236, -0.26, 0.60 * s),
            self.at(0.306, -0.22, 0.80 * s),
            place(false, 0.02),
            self.at(0.832, 0.08, 0.40 * s),
            self.at(0.806, -0.06, 0.72 * s),
            place(true, -0.04),
        ]
    }

    /// A toe, from its root to the end of its last bone.
    fn ray(&self, hind: bool, toe: usize, s: f32) -> [Vec3; 5] {
        let (o, p) = self.oar(hind, s);
        let from = if hind { 0.10 } else { 0.16 };
        [0.0, 0.40, 0.66, 0.85, 1.0]
            .map(|u| o.place(p.along(toe, from + (0.95 - from) * u)) * 1000.0)
    }

    #[allow(clippy::too_many_lines)]
    fn limbs(&self, c: &mut Clay, s: f32) {
        let k = self.k;
        // Without its arm one looks past it at the heart.
        let arm = !(self.deep && s > 0.0);
        let [shoulder, elbow, wrist, hip, knee, heel] = self.joints(s);
        let side = vec3(1.0, 1.0, s);
        if arm {
            // A shoulder blade like a sickle.
            c.egg(
                BONE,
                IVORY,
                self.at(0.268, 0.22, 0.62 * s),
                [
                    vec3(48.0, -20.0, -2.0) * side * k,
                    vec3(-20.0, 52.0, -20.0) * side * k,
                    vec3(0.0, 1.6, 4.6) * side * k,
                ],
                0.02,
            );
            c.bone(self.at(0.282, 0.52, 0.52 * s), shoulder, 5.6 * k);
            c.bone(shoulder, elbow, 17.0 * k);
            c.egg(
                BONE,
                IVORY,
                shoulder,
                axes(20.0 * k, 20.0 * k, 18.0 * k),
                0.03,
            );
            let along = (wrist - elbow).normalize();
            let lead = self.oar(false, s).0.lead;
            let lead = (lead - along * lead.dot(along)).normalize();
            c.bone(elbow + lead * 9.0 * k, wrist + lead * 14.0 * k, 11.0 * k);
            c.bone(
                elbow - lead * 24.0 * k - along * 10.0 * k,
                wrist - lead * 14.0 * k,
                9.5 * k,
            );
            for j in 0..3 {
                let m = wrist + lead * (18.0 - 17.0 * j as f32) * k;
                c.egg(BONE, IVORY, m, axes(10.0 * k, 8.0 * k, 9.0 * k), 0.04);
            }
        }
        c.bone(hip, knee, 13.5 * k);
        c.egg(
            BONE,
            IVORY,
            knee + vec3(10.0, -5.0, 4.0) * side * k,
            axes(8.0 * k, 9.0 * k, 8.0 * k),
            0.0,
        );
        c.bone(knee, heel, 11.0 * k);
        c.bone(
            knee + vec3(-5.0, 9.0, 7.0) * side * k,
            heel + vec3(6.0, 11.0, 4.0) * side * k,
            6.0 * k,
        );
        c.egg(BONE, IVORY, heel, axes(18.0 * k, 14.0 * k, 11.0 * k), 0.05);
        for hind in [false, true] {
            if !(hind || arm) {
                continue;
            }
            let out = self.oar(hind, s).0.up;
            let out = if out.z * s < 0.0 { -out } else { out };
            for toe in 0..5 {
                let p = self.ray(hind, toe, s);
                let root = if hind { heel } else { wrist };
                let big = match (hind, toe) {
                    (false, _) => 6.4 - 0.7 * toe as f32,
                    (true, 0 | 4) => 7.4,
                    _ => 5.0,
                } * k;
                c.bone(root.lerp(p[0], 0.55), p[1], big);
                c.bone(p[1], p[2], big * 0.84);
                c.bone(p[2], p[3], big * 0.70);
                c.rod(
                    BONE,
                    IVORY * 0.55,
                    &[p[3], p[3].lerp(p[4], 0.5), p[4]],
                    |t| big * 0.60 * (1.0 - 0.85 * t),
                );
                let up = out * (big + 0.6 * k);
                c.rod(
                    BONE,
                    SINEW,
                    &[
                        root + up * 1.5,
                        p[0] + up * 1.1,
                        p[1] + up * 0.9,
                        p[3] + up * 0.6,
                    ],
                    |t| (2.4 - t) * k,
                );
                // Between the toes, vessels that shed or save heat.
                if toe < 4 {
                    let q = self.ray(hind, toe + 1, s);
                    for (o, colour) in [(0.42f32, ARTERY), (0.58, VEIN)] {
                        let line = [0, 1, 2, 3].map(|j| p[j].lerp(q[j], o));
                        c.rod(
                            SOFT,
                            colour,
                            &[root, line[0], line[1], line[2], line[3]],
                            |t| (2.6 - 1.8 * t) * k,
                        );
                    }
                }
            }
        }
        for (o, colour, thick) in [
            (0.0f32, ARTERY, 4.0f32),
            (8.0, VEIN, 5.0),
            (-7.0, NERVE, 2.8),
        ] {
            let o = vec3(0.0, o, 0.0) * k;
            if arm {
                c.rod(
                    SOFT,
                    colour,
                    &[
                        self.at(0.225, -0.20, 0.10 * s) + o,
                        self.at(0.222, -0.34, 0.40 * s) + o,
                        shoulder.lerp(elbow, 0.5) - Vec3::Y * 24.0 * k + o,
                        wrist + o * 0.5,
                    ],
                    |t| thick * (1.0 - 0.45 * t) * k,
                );
            }
            c.rod(
                SOFT,
                colour,
                &[
                    self.at(0.775, 0.20, 0.06 * s) + o * 0.7,
                    self.at(0.815, -0.12, 0.30 * s) + o * 0.7,
                    knee.lerp(heel, 0.3) - vec3(0.0, 4.0, 8.0) * side * k + o * 0.7,
                    heel + vec3(0.0, 11.0, 3.0) * side * k + o * 0.4,
                ],
                |t| thick * 0.8 * (1.0 - 0.5 * t) * k,
            );
        }
    }

    #[allow(clippy::too_many_lines)]
    fn muscles(&self, c: &mut Clay, s: f32) {
        let k = self.k;
        let open = self.deep && s > 0.0;
        let [shoulder, elbow, wrist, hip, knee, heel] = self.joints(s);
        let spine = self.spine();
        // The motor: thick cords along the back and the loins, over the wings
        // of the spine and under them, that swing the hind end.
        for (up, z, thick, colour) in [
            (27.0f32, 14.0f32, 21.0f32, RED),
            (20.0, 38.0, 25.0, DEEP),
            (4.0, 58.0, 22.0, RED),
            (-24.0, 26.0, 21.0, DEEP),
        ] {
            for (a, b) in [
                (0.10f32, 0.44f32),
                (0.26, 0.66),
                (0.44, 0.84),
                (0.60, 0.985),
            ] {
                // Those below the spine belong to the loins.
                if up < 0.0 && a < 0.4 {
                    continue;
                }
                let line: Vec<Vec3> = (0..=8)
                    .map(|j| {
                        let t = a + (b - a) * j as f32 / 8.0;
                        let thin = (1.0 - 0.72 * smooth(0.70, 1.0, t))
                            * (0.45 + 0.55 * smooth(0.10, 0.32, t));
                        spine.at(t) + vec3(0.0, up * thin, z * thin * s) * k
                    })
                    .collect();
                c.meat(colour, &line, thick * (1.0 - 0.30 * b) * k);
            }
        }
        // Thigh, short, and the long pull from the hips to the shank.
        let at = |t: f32, u: f32, w: f32| self.at(t, u, w * s);
        for (n, (from, bulge, to, thick)) in [
            (at(0.770, 0.42, 0.56), at(0.785, 0.10, 0.80), knee, 20.0f32),
            (at(0.780, 0.30, 0.50), at(0.792, -0.12, 0.72), knee, 18.0),
            (
                at(0.850, 0.32, 0.30),
                at(0.845, 0.20, 0.66),
                hip.lerp(knee, 0.8),
                20.0,
            ),
            (
                at(0.915, -0.08, 0.34),
                at(0.872, -0.12, 0.84),
                knee.lerp(heel, 0.25),
                21.0,
            ),
            (
                at(0.918, -0.38, 0.14),
                at(0.885, -0.42, 0.62),
                knee.lerp(heel, 0.55),
                19.0,
            ),
            (at(0.900, -0.42, 0.12), at(0.850, -0.50, 0.48), knee, 17.0),
            (
                at(0.840, 0.36, 0.34),
                at(0.880, 0.34, 0.66),
                knee.lerp(heel, 0.70),
                19.0,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            c.meat(
                if n % 2 == 0 { RED } else { DEEP },
                &[from, bulge, to],
                thick * k,
            );
        }
        for n in 0..7 {
            let a = n as f32 / 7.0 * TAU + 0.3;
            let o = vec3(0.0, a.sin(), a.cos()) * k;
            c.meat(
                if n % 2 == 0 { RED } else { DEEP },
                &[
                    knee + o * 10.0,
                    knee.lerp(heel, 0.36) + o * 17.0,
                    knee.lerp(heel, 0.86) + o * 11.0,
                ],
                12.0 * k,
            );
            let toe = self.ray(true, n.min(4), s);
            c.rod(
                BONE,
                SINEW,
                &[
                    knee.lerp(heel, 0.72) + o * 12.0,
                    heel + o * 13.0,
                    toe[0] + o * 5.0,
                    toe[1] + o * 4.0,
                ],
                |t| (2.6 - 1.2 * t) * k,
            );
        }
        if open {
            return;
        }
        for n in 0..7 {
            let a = n as f32 / 7.0 * TAU;
            let along = (wrist - elbow).normalize();
            let lead = along.any_orthonormal_vector();
            let o = Quat::from_axis_angle(along, a) * lead * k;
            c.meat(
                if n % 2 == 0 { RED } else { DEEP },
                &[
                    elbow + o * 12.0,
                    elbow.lerp(wrist, 0.40) + o * 19.0,
                    wrist + o * 11.0,
                ],
                12.0 * k,
            );
            let toe = self.ray(false, n.min(4), s);
            c.rod(
                BONE,
                SINEW,
                &[
                    elbow.lerp(wrist, 0.80) + o * 14.0,
                    wrist + o * 10.0,
                    toe[0] + o * 5.0,
                ],
                |_| 2.3 * k,
            );
        }
        // Long straps of the neck: skull to breastbone, shoulder and withers.
        for n in 0..5 {
            let t = n as f32;
            let meat = |c: &mut Clay, colour: Vec3, a: (f32, f32), b: (f32, f32), thick: f32| {
                c.meat(colour, &self.band(a, b, 24.0, s), thick * k);
            };
            meat(
                c,
                RED * tone(n),
                (0.060, 0.85 + 0.12 * t),
                (0.215, 0.14 + 0.12 * t),
                17.0,
            );
            meat(
                c,
                DEEP * (tone(n) + 0.1),
                (0.066, 1.40 + 0.16 * t),
                (0.262, 0.86 + 0.20 * t),
                18.0,
            );
            meat(
                c,
                RED * tone(n + 2),
                (0.070, 2.05 + 0.20 * t),
                (0.272, 1.74 + 0.24 * t),
                19.0,
            );
        }
        for n in 0..4 {
            let r = 0.10 + 0.20 * n as f32;
            c.meat(
                DEEP * 1.1,
                &self.band((0.052, r), (0.215, r * 0.7), 25.0, s),
                14.0 * k,
            );
        }
        // Over the shoulder blade: hood muscle, the two pits, shoulder cap.
        for n in 0..9 {
            let t = n as f32 / 8.0;
            c.meat(
                RED * tone(n),
                &self.band((0.215 + 0.19 * t, 2.96), (0.262 + 0.026 * t, 1.70), 28.0, s),
                15.0 * k,
            );
        }
        for n in 0..6 {
            let t = n as f32 / 5.0;
            let from = self.wall(0.244 + 0.062 * t, (1.92 - 0.12 * t) * s, 27.0);
            let to = elbow.lerp(shoulder, 0.42) + vec3(0.0, 4.0, 7.0 * s) * k;
            c.meat(
                DEEP * (tone(n) + 0.12),
                &[from, from.lerp(to, 0.5) + vec3(0.0, 3.0, 11.0 * s) * k, to],
                16.0 * k,
            );
        }
        for n in 0..7 {
            let t = n as f32 / 6.0;
            let from = self.wall(0.290 + 0.060 * t, (2.02 - 0.18 * t) * s, 27.0);
            let to = elbow + vec3(-20.0, 0.0, 3.0 * s) * k;
            c.meat(
                RED * tone(n + 1),
                &[from, from.lerp(to, 0.55) + vec3(-6.0, 4.0, 9.0 * s) * k, to],
                15.0 * k,
            );
        }
        // Back and breast sweep to the short arm; neither is large.
        for n in 0..13 {
            let t = n as f32 / 12.0;
            let mut line = self.band(
                (0.385 + 0.250 * t, 2.62 - 0.72 * t),
                (0.350 + 0.012 * t, 1.60 - 0.24 * t),
                25.0,
                s,
            );
            line.push(elbow + vec3(-22.0, 3.0 - 10.0 * t, 2.0 * s) * k);
            c.meat(RED * tone(n), &line, 16.0 * k);
        }
        for n in 0..15 {
            let t = n as f32 / 14.0;
            let mut line = self.band((0.205 + 0.27 * t, 0.03), (0.292 + 0.055 * t, 0.98), 25.0, s);
            line.push(elbow.lerp(wrist, 0.10 + 0.50 * t) - Vec3::Y * 7.0 * k);
            c.meat(RED * (tone(n) + 0.04), &line, 15.0 * k);
        }
        // Saw-edged muscle and the slanting flank over the ribs.
        for n in 0..24 {
            let x = 0.375 + 0.0172 * n as f32;
            let end = (x + 0.120).min(0.845);
            c.meat(
                DEEP * (1.08 + 0.10 * ((n * 5) % 3) as f32),
                &self.band((x, 1.86), (end, 0.36 + 0.014 * n as f32), 28.0, s),
                17.0 * k,
            );
        }
        for n in 0..9 {
            let x = 0.440 + 0.042 * n as f32;
            for r in [0.10f32, 0.28] {
                c.meat(
                    RED * tone(n),
                    &self.band((x, r), (x + 0.12, r), 28.0, s),
                    15.0 * k,
                );
            }
        }
        // Over the loins to the hips and the tail.
        for n in 0..9 {
            let r = 1.80 + 0.15 * n as f32;
            c.meat(
                RED * tone(n),
                &self.band((0.480 + 0.02 * n as f32, r), (0.880, r - 0.1), 27.0, s),
                20.0 * k,
            );
        }
        for n in 0..7 {
            let r = 0.40 + 0.40 * n as f32;
            c.meat(
                DEEP * tone(n),
                &self.band((0.790, r), (0.965, r), 15.0, s),
                14.0 * k,
            );
        }
    }

    #[allow(clippy::too_many_lines)]
    fn organs(&self, c: &mut Clay) {
        let k = self.k;
        let at = |t: f32, u: f32, w: f32| self.at(t, u, w);
        let big = |x: f32, y: f32, z: f32| axes(x * k, y * k, z * k);
        let pink = vec3(0.66, 0.27, 0.235);
        c.egg(
            SOFT,
            RING,
            at(0.066, -0.36, 0.0),
            big(20.0, 15.0, 16.0),
            0.06,
        );
        // The windpipe, flat rings that the sea may press shut.
        let wind = Bow::new(&[
            at(0.072, -0.38, 0.0),
            at(0.130, -0.48, 0.0),
            at(0.190, -0.38, 0.0),
            at(0.262, -0.14, 0.0),
            at(0.330, 0.04, 0.0),
        ]);
        let pipes = |c: &mut Clay, way: &Bow, count: usize, size: f32| {
            for n in 0..count {
                let t = (n as f32 + 0.5) / count as f32;
                let half = 0.36 / count as f32;
                let (a, b) = (way.at(t - half), way.at(t + half));
                c.rod(SOFT, RING * 1.1, &[a, a.lerp(b, 0.5), b], |t| {
                    size * (1.0 - 0.10 * (2.0 * t - 1.0).powi(2))
                });
            }
            let line: Vec<Vec3> = (0..=12).map(|i| way.at(i as f32 / 12.0)).collect();
            c.rod(SOFT, RING * 0.8, &line, |_| size * 0.88);
        };
        pipes(c, &wind, 38, 13.0 * k);
        for s in [1.0f32, -1.0] {
            let own = Bow::new(&[
                at(0.328, 0.04, 0.02 * s),
                at(0.355, 0.08, 0.14 * s),
                at(0.400, 0.12, 0.30 * s),
            ]);
            pipes(c, &own, 9, 9.5 * k);
            c.egg(
                SOFT,
                vec3(0.34, 0.075, 0.055),
                at(0.092, -0.44, 0.22 * s),
                big(20.0, 8.0, 6.5),
                0.05,
            );
            // Neck vessels, and the wandering nerve between them.
            let line = |o: f32| {
                let o = Vec3::Y * o * k;
                [
                    at(0.050, -0.30, 0.38 * s),
                    at(0.110, -0.30, 0.34 * s) + o,
                    at(0.180, -0.26, 0.26 * s) + o,
                    at(0.240, -0.22, 0.14 * s) + o * 0.6,
                    at(0.300, -0.24, 0.06 * s),
                ]
            };
            c.rod(SOFT, ARTERY, &line(0.0), |t| (4.4 + 1.4 * t) * k);
            c.rod(SOFT, VEIN, &line(-13.0), |t| (6.4 + 2.0 * t) * k);
            c.rod(SOFT, NERVE, &line(8.0), |_| 2.0 * k);
        }
        // Lungs, hardly parted into lobes; the near one drawn up a little so
        // that the heart shows.
        for (t, u, w, half) in [
            (
                0.345,
                0.26,
                0.40,
                [vec3(74.0, 10.0, 0.0), vec3(-8.0, 38.0, 0.0), Vec3::Z * 36.0],
            ),
            (
                0.440,
                0.24,
                0.42,
                [vec3(112.0, 4.0, 0.0), vec3(16.0, 50.0, 0.0), Vec3::Z * 44.0],
            ),
            (
                0.350,
                0.08,
                -0.40,
                [vec3(84.0, 10.0, 0.0), vec3(-8.0, 54.0, 0.0), Vec3::Z * 40.0],
            ),
            (
                0.445,
                0.20,
                -0.40,
                [vec3(122.0, 4.0, 0.0), vec3(16.0, 58.0, 0.0), Vec3::Z * 46.0],
            ),
        ] {
            c.egg(SOFT, pink, at(t, u, w), half.map(|h| h * k), 0.05);
        }
        // Heart: broad and flat, on the breastbone, with its bulb of an aorta.
        let heart = at(0.348, -0.34, 0.08);
        c.egg(
            SOFT,
            vec3(0.36, 0.026, 0.024),
            heart,
            [
                vec3(-60.0, -10.0, -4.0),
                vec3(-9.0, 38.0, 0.0),
                Vec3::Z * 52.0,
            ]
            .map(|h| h * k),
            0.04,
        );
        for z in [27.0f32, -30.0] {
            c.egg(
                SOFT,
                vec3(0.44, 0.085, 0.070),
                heart + vec3(48.0, 17.0, z) * k,
                big(23.0, 20.0, 20.0),
                0.09,
            );
        }
        for (o, colour) in [(0.0f32, ARTERY), (7.0, VEIN)] {
            for n in 0..3 {
                let n = n as f32;
                c.rod(
                    SOFT,
                    colour,
                    &[
                        heart + vec3(36.0 - o * 0.5, 14.0 - 6.0 * n, 41.0 - 2.0 * n) * k,
                        heart + vec3(-o, 10.0 - 12.0 * n, 47.5 - 3.0 * n) * k,
                        heart + vec3(-40.0, 4.0 - 11.0 * n - o * 0.4, 33.0 - 5.0 * n) * k,
                    ],
                    |t| (2.6 - 1.7 * t) * k,
                );
            }
        }
        c.rod(
            SOFT,
            ARTERY,
            &[
                heart + vec3(30.0, 14.0, 0.0) * k,
                heart + vec3(66.0, 40.0, 2.0) * k,
                heart + vec3(48.0, 86.0, -2.0) * k,
                at(0.375, 0.38, 0.02),
                at(0.500, 0.40, 0.03),
                at(0.660, 0.36, 0.03),
                at(0.775, 0.22, 0.02),
            ],
            |t| (9.0 + 10.0 * (-((t - 0.05) / 0.07).powi(2)).exp() - 4.0 * t) * k,
        );
        // The hollow vein, a sack of blood behind the midriff.
        c.rod(
            SOFT,
            VEIN,
            &[
                heart + vec3(20.0, 22.0, 14.0) * k,
                at(0.430, -0.10, 0.10),
                at(0.500, 0.02, 0.10),
                at(0.560, 0.14, 0.12),
                at(0.640, 0.24, 0.12),
                at(0.775, 0.16, 0.06),
            ],
            |t| (10.0 + 14.0 * (-((t - 0.45) / 0.12).powi(2)).exp() - 3.0 * t) * k,
        );
        c.rod(
            SOFT,
            vec3(0.50, 0.20, 0.155),
            &[
                at(0.060, -0.22, -0.04),
                at(0.130, -0.28, -0.12),
                at(0.230, 0.02, -0.10),
                at(0.400, 0.24, -0.05),
                at(0.510, 0.18, -0.08),
                at(0.550, 0.02, -0.24),
            ],
            |_| 10.0 * k,
        );
        // Midriff: it slants from low in front to high behind.
        let dome = |u: f32, v: f32| {
            let r = PI * (0.98 + 1.04 * u);
            let rim = self.wall(0.505 - 0.085 * r.cos(), r, 42.0);
            let mid = at(0.468, 0.0, 0.0);
            let bow = 30.0 * k * (1.0 - v * v);
            (mid.lerp(rim, v) + Vec3::X * bow) * 0.001
        };
        crate::sheet(c.tris, MEAT, 90, 40, |u, v| {
            let v = v.max(0.02);
            let mut p = crate::corner(
                dome(u, v),
                crate::bent(dome, u, v),
                DEEP.lerp(SINEW * 0.7, smooth(0.45, 0.25, v)),
            );
            p.uv = vec2(u * 3.0, v * 0.1);
            p
        });
        // Liver: deep-cut lobes with pointed ends.
        for (n, (t, u, w, long, lean)) in [
            (0.490f32, -0.36f32, 0.42f32, 62.0f32, -0.30f32),
            (0.520, -0.10, 0.52, 58.0, -0.42),
            (0.480, -0.52, 0.12, 64.0, -0.10),
            (0.482, -0.48, -0.24, 66.0, -0.12),
            (0.520, -0.24, -0.46, 64.0, -0.34),
            (0.552, 0.12, 0.48, 46.0, -0.50),
            (0.532, -0.50, 0.30, 50.0, 0.05),
        ]
        .into_iter()
        .enumerate()
        {
            let way = vec3(-lean.cos(), lean.sin(), 0.0) * long * k;
            let mid = at(t, u, w);
            c.rod(
                SOFT,
                LIVER * (0.92 + 0.06 * (n % 3) as f32),
                &[mid - way, mid + Vec3::Y * 4.0 * k, mid + way],
                |t| 40.0 * k * (4.0 * t * (1.0 - t)).max(0.004).sqrt() * (1.0 - 0.40 * t),
            );
        }
        c.egg(
            SOFT,
            vec3(0.085, 0.120, 0.035),
            at(0.548, -0.34, 0.48),
            big(20.0, 10.0, 10.0),
            0.02,
        );
        // Stomach: a long sack from the left, folding back in front.
        c.rod(
            SOFT,
            GUT,
            &[
                at(0.548, 0.02, -0.28),
                at(0.590, -0.06, -0.36),
                at(0.636, -0.26, -0.22),
                at(0.638, -0.42, 0.06),
                at(0.600, -0.38, 0.32),
                at(0.576, -0.22, 0.38),
            ],
            |t| 43.0 * k * smooth(-0.10, 0.18, t) * (1.0 - 0.62 * smooth(0.45, 1.0, t)),
        );
        c.rod(
            SOFT,
            vec3(0.62, 0.40, 0.26),
            &[
                at(0.580, -0.10, 0.40),
                at(0.608, -0.02, 0.28),
                at(0.640, 0.0, -0.18),
            ],
            |t| 9.0 * k * round(t) * (1.0 + 0.14 * (t * 46.0).sin()),
        );
        // Spleen: long, dark and full of blood for the dive.
        c.rod(
            SOFT,
            vec3(0.130, 0.012, 0.026),
            &[
                at(0.575, 0.14, -0.56),
                at(0.640, -0.10, -0.58),
                at(0.672, -0.42, -0.30),
                at(0.668, -0.54, 0.08),
                at(0.640, -0.50, 0.34),
            ],
            |t| 18.0 * k * round(t),
        );
        // Gut in many folds.
        let gut = Bow::new(
            &(0..=124)
                .map(|n| {
                    let (row, end) = (n / 2, (n % 2) as f32 * 2.0 - 1.0);
                    let t = row as f32 / 62.0;
                    let end = if row % 2 == 0 { end } else { -end };
                    let deck = (row % 3) as f32;
                    let luck = |o: f32| crate::macaw::hash(n as f32 * 0.37, o) - 0.5;
                    let x = 0.655 + 0.150 * t + 0.026 * luck(1.0);
                    at(
                        x,
                        -0.70 + 0.31 * deck + 0.12 * luck(2.0),
                        end * (0.60 + 0.26 * luck(3.0)),
                    )
                })
                .collect::<Vec<_>>(),
        );
        for part in gut.way.windows(9).step_by(8) {
            c.rod(SOFT, GUT, part, |_| 10.5 * k);
        }
        c.rod(
            SOFT,
            vec3(0.50, 0.21, 0.16),
            &[
                at(0.690, 0.12, 0.08),
                at(0.770, 0.02, 0.05),
                at(0.860, -0.02, 0.0),
                at(0.945, -0.20, 0.0),
            ],
            |_| 11.0 * k,
        );
        for s in [1.0f32, -1.0] {
            // Kidneys of a great many small ones, and their glands.
            let mid = at(0.688 - 0.008 * s, 0.20, 0.44 * s);
            for n in 0..90 {
                let y = 1.0 - 2.0 * (n as f32 + 0.5) / 90.0;
                let a = n as f32 * 2.399_963;
                let r = (1.0 - y * y).sqrt();
                let d = vec3(y, r * a.cos(), r * a.sin());
                c.egg(
                    SOFT,
                    vec3(0.235, 0.038, 0.030) * (0.9 + 0.05 * (n % 5) as f32),
                    mid + d * vec3(50.0, 23.0, 20.0) * k,
                    big(8.6, 7.6, 7.6),
                    0.03,
                );
            }
            c.egg(
                SOFT,
                vec3(0.62, 0.42, 0.22),
                mid + vec3(62.0, 6.0, -10.0 * s) * k,
                big(12.0, 6.0, 5.0),
                0.05,
            );
            for (o, colour) in [(0.0f32, ARTERY), (-8.0, VEIN)] {
                c.rod(
                    SOFT,
                    colour,
                    &[
                        at(0.684, 0.30, 0.04 * s) + Vec3::Y * o * k,
                        at(0.686, 0.26, 0.20 * s) + Vec3::Y * o * k,
                        mid - Vec3::Z * 10.0 * s * k,
                    ],
                    |_| 4.4 * k,
                );
            }
            c.rod(
                SOFT,
                vec3(0.66, 0.50, 0.32),
                &[
                    mid - vec3(20.0, 8.0, 12.0 * s) * k,
                    at(0.770, -0.10, 0.24 * s),
                    at(0.850, -0.24, 0.10 * s),
                ],
                |_| 2.6 * k,
            );
        }
        c.egg(
            SOFT,
            vec3(0.62, 0.40, 0.27),
            at(0.862, -0.26, 0.0),
            big(30.0, 13.0, 15.0),
            0.03,
        );
    }
}

/// One without its skin, in green shallow water.
pub fn picture(out: &str, what: &str, (w, h): (usize, usize), rays: usize) {
    use crate::trace::{Lens, Scene};
    let start = std::time::Instant::now();
    let (kind, coat) = crate::seal::breed(what);
    let mut one = Opened::new(kind, &coat, what.contains("inside"));
    println!("{} triangles", one.tris.len());
    let l = one.long;
    let head = what.contains("head");
    let (to, from, view) = if head {
        (
            vec3(-0.05, -0.03, 0.0) * one.long / 1.5,
            vec3(0.9, 0.35, 2.2) * l,
            0.085,
        )
    } else {
        (
            vec3(-0.505, -0.038, 0.03) * l,
            vec3(0.37, 0.50, 2.9) * l,
            0.305,
        )
    };
    let water = |d: Vec3| {
        vec3(0.010, 0.070, 0.085).lerp(vec3(0.16, 0.36, 0.35), smooth(-0.35, 0.25, d.y + 0.17))
    };
    let sky = |d: Vec3| vec3(0.22, 0.33, 0.36).lerp(vec3(1.08, 1.14, 1.10), smooth(-0.4, 0.9, d.y));
    let sun = (
        vec3(0.30, 0.78, 0.62),
        vec3(3.2, 3.1, 2.8) * PI * 0.62,
        0.05,
    );
    let tris = std::mem::take(&mut one.tris);
    let matter = |k: u16, c: &Corner, _: bool, fine: f32| one.matter(k, c, fine);
    let scene = Scene::new(tris, &matter, &sky, &water, sun);
    let lens = Lens {
        eye: to + from,
        to,
        view,
        open: 0.002,
        focus: from.length() - 0.1 * l,
    };
    let pic = scene.picture(&lens, (w, h), rays);
    println!("{:.1} s", start.elapsed().as_secs_f32());
    crate::save(out, &pic, w, 0.62);
}
