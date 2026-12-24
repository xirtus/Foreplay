//! The swimming sea lion opened: skeleton, muscles, organs, vessels, nerves.
//!
//! Seven bones in a long neck, fifteen pairs of ribs, no collar bones. The arm
//! down to the elbow lies within the body and the breast muscle that drives it
//! is the largest it has; the first finger is the longest. Windpipe that parts
//! before the chest, broad flat heart, lobed liver with a wide vein behind it,
//! kidneys of many small ones (windpipe, heart, liver and kidneys
//! after the review PMC7150363; bone counts and the rest are general knowledge). Places are millimetres in the plan
//! of `sea_lion`: ahead is +x; the side towards us, +z, is its right.

use crate::eye::{self, AnimalEye};
use crate::flamingo_inside::{ARTERY, Bow, NERVE, RING, VEIN};
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, MEAT, RED, SINEW, SOFT, look};
use crate::sealion::{SeaLion, skull};
use crate::smooth;
use crate::trace::{Corner, Matter, Tri};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::sea_lion::{BALL, EYE_AT, blade, dye, far, trunk};
use foreplay_fauna::shape::nets;
use std::f32::consts::{PI, TAU};

const SKIN: u16 = 60;
const LIVER: Vec3 = vec3(0.150, 0.026, 0.017);
const GUT: Vec3 = vec3(0.60, 0.29, 0.225);

/// On the wall of the trunk, `deep` under the skin: `r` is 0 at the middle of
/// the belly and half a turn at the spine.
fn wall(x: f32, r: f32, deep: f32) -> Vec3 {
    let [high, wide] = trunk(x * 0.001).map(|k| k * 1000.0 - deep);
    vec3(x, -high * r.cos(), wide * r.sin())
}

pub struct Opened {
    pub tris: Vec<Tri>,
    lion: SeaLion,
}

impl Opened {
    /// `deep` opens its right side down to the organs, the skin and fat of the
    /// left side behind them.
    pub fn new(deep: bool) -> Self {
        let mut tris = Vec::new();
        let mut c = Clay {
            tris: &mut tris,
            mm: 0.001,
        };
        head(&mut c);
        frame(&mut c, deep);
        for s in [1.0, -1.0] {
            limbs(&mut c, s, !(deep && s > 0.0));
            muscles(&mut c, s, deep && s > 0.0);
        }
        if deep {
            organs(&mut c);
            half(&mut tris);
        }
        Self {
            tris,
            lion: SeaLion { tris: Vec::new() },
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
            SKIN => Some(plain((c.colour, 0.34, 0.045, c.n))),
            _ => self.lion.matter(
                kind,
                &Corner {
                    p: c.p + skull(),
                    ..*c
                },
                fine,
            ),
        }
    }
}

/// The left half of its skin with the fat under it.
fn half(tris: &mut Vec<Tri>) {
    let shell = |p: Vec3| {
        let d = far(p);
        let fat = 0.016 - 0.012 * smooth(-0.10, 0.04, p.x);
        d.max(-d - fat).max(p.z + 0.004)
    };
    let skin = nets(
        vec3(-1.42, -0.24, -0.26),
        vec3(0.22, 0.24, 0.01),
        0.0036,
        &shell,
    );
    for t in &skin.tris {
        tris.push(Tri {
            c: t.map(|i| {
                let p = skin.p[i];
                let in_fat = smooth(-0.0022, -0.0045, far(p));
                let lump = 0.94 + 0.06 * (p.x * 210.0).sin() * (p.y * 260.0).cos();
                Corner {
                    p,
                    n: skin.n[i],
                    colour: dye(p).lerp(vec3(0.66, 0.50, 0.33) * lump, in_fat),
                    uv: Vec2::ZERO,
                }
            }),
            kind: SKIN,
        });
    }
}

fn axes(x: f32, y: f32, z: f32) -> [Vec3; 3] {
    [Vec3::X * x, Vec3::Y * y, Vec3::Z * z]
}

fn round(t: f32) -> f32 {
    (1.0 - (2.0 * t - 1.0).abs().powi(8)).max(0.02).sqrt()
}

fn spine() -> Bow {
    Bow::new(&[
        vec3(-88.0, -2.0, 0.0),
        vec3(-150.0, 14.0, 0.0),
        vec3(-240.0, 26.0, 0.0),
        vec3(-330.0, 48.0, 0.0),
        vec3(-430.0, 76.0, 0.0),
        vec3(-560.0, 92.0, 0.0),
        vec3(-700.0, 86.0, 0.0),
        vec3(-840.0, 68.0, 0.0),
        vec3(-980.0, 48.0, 0.0),
        vec3(-1100.0, 32.0, 0.0),
        vec3(-1210.0, 18.0, 0.0),
        vec3(-1290.0, 8.0, 0.0),
        vec3(-1365.0, 1.0, 0.0),
    ])
}

/// How far along the spine it reaches `x`.
fn when(spine: &Bow, x: f32) -> f32 {
    (0..=600)
        .map(|i| i as f32 / 600.0)
        .find(|&t| spine.at(t).x <= x)
        .unwrap_or(1.0)
}

fn head(c: &mut Clay) {
    // Case of the brain with its low crest, long face, the roof of the mouth.
    c.egg(
        BONE,
        IVORY,
        vec3(-34.0, 4.0, 0.0),
        axes(58.0, 48.0, 54.0),
        0.02,
    );
    c.egg(
        BONE,
        IVORY,
        vec3(30.0, 2.0, 0.0),
        [vec3(50.0, -9.0, 0.0), vec3(5.0, 27.0, 0.0), Vec3::Z * 25.0],
        0.02,
    );
    c.egg(
        BONE,
        IVORY,
        vec3(98.0, -30.0, 0.0),
        [vec3(62.0, -13.0, 0.0), vec3(4.0, 25.0, 0.0), Vec3::Z * 25.0],
        0.02,
    );
    c.egg(
        BONE,
        IVORY,
        vec3(40.0, -46.0, 0.0),
        axes(72.0, 11.0, 27.0),
        0.02,
    );
    c.rod(
        BONE,
        IVORY,
        &[
            vec3(-88.0, 18.0, 0.0),
            vec3(-68.0, 48.0, 0.0),
            vec3(-20.0, 55.0, 0.0),
            vec3(26.0, 32.0, 0.0),
        ],
        |t| 4.0 * round(t),
    );
    c.egg(
        SOFT,
        vec3(0.045, 0.030, 0.026),
        vec3(154.0, -34.0, 0.0),
        axes(9.0, 11.0, 13.0),
        0.0,
    );
    for s in [1.0f32, -1.0] {
        let at = |x: f32, y: f32, z: f32| vec3(x, y, z * s);
        // A wide ring round the great eye, and the cheek bone behind it.
        let eye = EYE_AT * 1000.0;
        let ring: Vec<Vec3> = (0..=24)
            .map(|i| {
                let a = i as f32 / 24.0 * TAU;
                at(
                    eye.x - 3.0 + 32.0 * a.cos(),
                    eye.y + 30.0 * a.sin(),
                    eye.z - 12.0 - 12.0 * a.cos(),
                )
            })
            .collect();
        c.rod(BONE, IVORY, &ring, |_| 4.6);
        c.rod(
            BONE,
            IVORY,
            &[
                at(84.0, -28.0, 38.0),
                at(52.0, -31.0, 62.0),
                at(8.0, -30.0, 74.0),
                at(-36.0, -28.0, 58.0),
            ],
            |_| 6.0,
        );
        eye::set(
            c.tris,
            AnimalEye::SeaLion,
            EYE_AT * vec3(1.0, 1.0, s),
            [
                foreplay_fauna::sea_lion::look() * vec3(1.0, 1.0, s),
                Vec3::X,
            ],
            [BALL, 0.80 * BALL],
            |p| p,
        );
        // Muscles that turn the ball.
        for k in 0..5 {
            let a = k as f32 / 5.0 * TAU;
            let rim = eye + vec3(-6.0 + 17.0 * a.cos(), 19.0 * a.sin(), -9.0 - 8.0 * a.cos());
            c.meat(
                RED,
                &[
                    at(10.0, 2.0, 24.0),
                    at(rim.x - 14.0, rim.y * 1.1, rim.z - 14.0),
                    at(rim.x, rim.y, rim.z),
                ],
                5.5,
            );
        }
        // Lower jaw.
        c.rod(
            BONE,
            IVORY,
            &[
                at(150.0, -86.0, 6.0),
                at(116.0, -96.0, 17.0),
                at(60.0, -96.0, 34.0),
                at(4.0, -82.0, 50.0),
                at(-32.0, -48.0, 55.0),
            ],
            |t| 9.0 - 3.0 * t,
        );
        c.egg(
            BONE,
            IVORY,
            at(-4.0, -56.0, 54.0),
            [vec3(15.0, 4.0, 0.0), vec3(-6.0, 32.0, 0.0), Vec3::Z * 3.5],
            0.02,
        );
        // Plain pointed teeth: three and two in front, the long eye tooth,
        // then six above and five below, all alike.
        for (from, count, up) in [(116.0f32, 6, true), (108.0, 5, false)] {
            for k in 0..count {
                let x = from - 13.0 * k as f32;
                let z = 19.0 + 0.16 * (from - x);
                let (a, b) = if up { (-54.0, -73.0) } else { (-90.0, -74.0) };
                c.rod(
                    BONE,
                    IVORY * 1.35,
                    &[
                        at(x, a, z),
                        at(x - 1.0, (a + b) * 0.5, z),
                        at(x - 3.0, b, z),
                    ],
                    |t| 4.6 * (1.0 - 0.90 * t),
                );
            }
        }
        for (x, a, b) in [(137.0f32, -52.0f32, -84.0f32), (144.0, -86.0, -58.0)] {
            c.rod(
                BONE,
                IVORY * 1.35,
                &[
                    at(x, a, 15.0),
                    at(x + 4.0, (a + b) * 0.5, 17.0),
                    at(x, b, 16.0),
                ],
                |t| 5.4 * (1.0 - 0.88 * t),
            );
        }
        for k in 0..3 {
            let z = 2.5 + 4.6 * k as f32;
            c.rod(
                BONE,
                IVORY * 1.35,
                &[
                    at(154.0, -52.0, z),
                    at(156.0, -60.0, z),
                    at(154.0, -70.0, z),
                ],
                |t| 2.6 * (1.0 - 0.7 * t),
            );
            if k < 2 {
                c.rod(
                    BONE,
                    IVORY * 1.35,
                    &[
                        at(152.0, -86.0, z),
                        at(153.0, -80.0, z),
                        at(152.0, -73.0, z),
                    ],
                    |t| 2.4 * (1.0 - 0.7 * t),
                );
            }
        }
        // Temple and cheek muscles, and those that move lips and whiskers.
        for k in 0..6 {
            let a = 0.45 + 2.0 * k as f32 / 5.0;
            let from = at(-34.0 + 52.0 * a.cos(), 4.0 + 46.0 * a.sin(), 24.0);
            c.meat(
                RED * (0.92 + 0.05 * k as f32),
                &[
                    from,
                    from.lerp(at(-10.0, -20.0, 62.0), 0.5) + at(0.0, 7.0, 16.0),
                    at(-8.0, -32.0, 56.0),
                ],
                15.0,
            );
        }
        for k in 0..5 {
            let k = k as f32;
            c.meat(
                DEEP * (1.0 + 0.07 * k),
                &[
                    at(44.0 - 17.0 * k, -30.0, 68.0),
                    at(32.0 - 16.0 * k, -58.0, 68.0),
                    at(24.0 - 13.0 * k, -92.0, 45.0),
                ],
                13.0,
            );
        }
        for k in 0..6 {
            let k = k as f32;
            c.meat(
                RED * (1.0 + 0.05 * (k % 3.0)),
                &[
                    at(86.0 + 3.0 * k, -3.0 - 6.5 * k, 27.0 + 2.4 * k),
                    at(112.0 + 2.0 * k, -20.0 - 6.0 * k, 32.0 + k),
                    at(146.0 - 3.0 * k, -38.0 - 4.5 * k, 22.0 + k),
                ],
                7.0,
            );
        }
        // Root of the tongue, and the muscles under the chin.
        for k in 0..3 {
            let z = 7.0 + 9.0 * k as f32;
            c.meat(
                DEEP,
                &[
                    at(126.0 - 12.0 * k as f32, -98.0, z),
                    at(56.0, -106.0, z),
                    at(-20.0, -88.0, z),
                ],
                9.0,
            );
        }
    }
    c.egg(
        SOFT,
        vec3(0.50, 0.15, 0.14),
        vec3(70.0, -78.0, 0.0),
        axes(66.0, 9.0, 20.0),
        0.03,
    );
}

fn frame(c: &mut Clay, deep: bool) {
    let spine = spine();
    let marks = [-88.0, -330.0, -885.0, -1090.0, -1185.0, -1365.0];
    let ends = marks.map(|x| when(&spine, x));
    for (part, count) in [7, 15, 5, 3, 10].into_iter().enumerate() {
        let (from, to) = (ends[part], ends[part + 1]);
        for i in 0..count {
            let g = |x: f32| from + (to - from) * (i as f32 + x) / count as f32;
            let (p, z) = (spine.at(g(0.05)), spine.at(g(0.90)));
            let run = (z - p).normalize_or(Vec3::NEG_X);
            let back = Vec3::Z.cross(run);
            let back = if back.y > 0.0 { back } else { -back };
            let far = i as f32 / count as f32;
            let (thick, crest, wing) = [
                (17.0, 16.0 + 9.0 * far, 33.0),
                (15.0, 42.0 - 14.0 * far, 21.0),
                (18.0, 27.0, 44.0),
                (16.0, 18.0, 30.0),
                (
                    13.0 * (1.0 - far).powf(0.8) + 2.0,
                    9.0 * (1.0 - far),
                    13.0 * (1.0 - far),
                ),
            ][part];
            c.bone(p, z, thick);
            // The pad between two.
            c.egg(
                SOFT,
                RING,
                spine.at(g(0.975)),
                axes(3.5, thick * 0.9, thick * 0.9),
                0.0,
            );
            let m = p.lerp(z, 0.5);
            if crest > 1.5 {
                for k in 0..3 {
                    let o = run * (k as f32 - 1.0) * 5.0;
                    c.bone(m + o, m + o + back * (thick + crest) + run * 9.0, 4.5);
                }
            }
            if wing > 2.0 {
                for s in [1.0f32, -1.0] {
                    c.bone(
                        m,
                        m + Vec3::Z * s * (thick * 0.6 + wing) - Vec3::Y * 4.0,
                        5.0,
                    );
                }
            }
        }
    }
    // The yellow cord in the back of the spine.
    let cord: Vec<Vec3> = (0..=24)
        .map(|i| spine.at(0.02 + 0.76 * i as f32 / 24.0) + Vec3::Y * 17.0)
        .collect();
    c.rod(SOFT, NERVE, &cord, |t| 5.0 - 2.0 * t);

    // Ribs lean back, and gristle brings them forward to the breastbone.
    for i in 0..15 {
        let k = i as f32;
        let x = -346.0 - 36.5 * k;
        let from = spine.at(when(&spine, x));
        for s in [1.0f32, -1.0] {
            let floating = k > 9.0;
            let reach = if floating {
                1.05 + 0.16 * (k - 9.0)
            } else {
                0.62
            };
            let stop = if deep && s > 0.0 { 2.30 } else { reach };
            let lean = 62.0 + 5.0 * k;
            let place = |r: f32| {
                let t = (2.70 - r) / 2.2;
                wall(x - lean * t, r * s, 40.0)
            };
            let line: Vec<Vec3> = (0..=12)
                .map(|j| match j {
                    0 => from + vec3(0.0, 0.0, 14.0 * s),
                    _ => place(2.62 + (stop - 2.62) * j as f32 / 12.0),
                })
                .collect();
            c.rod(BONE, IVORY, &line, |t| 6.6 - 1.4 * t);
            if !floating && !(deep && s > 0.0) {
                let end = wall(-318.0 - 40.0 * k, 0.06 * s, 38.0);
                let a = place(reach);
                c.rod(
                    BONE,
                    RING * 1.15,
                    &[a, a.lerp(end, 0.5) - Vec3::Y * 9.0, end],
                    |_| 5.0,
                );
            }
        }
    }
    for i in 0..9 {
        let x = -286.0 - 44.0 * i as f32;
        c.bone(wall(x, 0.0, 38.0), wall(x - 40.0, 0.0, 38.0), 9.0);
    }
    c.rod(
        BONE,
        RING,
        &[
            wall(-286.0, 0.0, 38.0),
            wall(-262.0, 0.0, 37.0),
            wall(-236.0, 0.0, 36.0),
        ],
        |t| 7.0 - 4.0 * t,
    );
    for s in [1.0f32, -1.0] {
        let at = |x: f32, y: f32, z: f32| vec3(x, y, z * s);
        c.rod(
            BONE,
            IVORY,
            &[
                at(-1066.0, 44.0, 52.0),
                at(-1100.0, 28.0, 36.0),
                at(-1136.0, 2.0, 40.0),
                at(-1186.0, -12.0, 28.0),
                at(-1226.0, -10.0, 24.0),
            ],
            |t| 9.0 + 6.0 * (2.0 * t - 1.0).powi(2),
        );
        c.rod(
            BONE,
            IVORY,
            &[
                at(-1132.0, -2.0, 40.0),
                at(-1160.0, -32.0, 20.0),
                at(-1218.0, -36.0, 7.0),
                at(-1228.0, -12.0, 24.0),
            ],
            |_| 7.0,
        );
    }
}

const SHOULDER: Vec3 = vec3(-352.0, -58.0, 88.0);
const ELBOW: Vec3 = vec3(-452.0, -58.0, 134.0);
const HIP: Vec3 = vec3(-1138.0, 0.0, 47.0);
const KNEE: Vec3 = vec3(-1108.0, -26.0, 82.0);
const HEEL: Vec3 = vec3(-1272.0, -2.0, 43.0);

/// A finger or toe, from its root to the end of its rod of gristle.
fn ray(hind: bool, k: usize) -> [Vec3; 5] {
    let (from, to, y) = if hind {
        let long = [0.96, 0.89, 0.87, 0.89, 0.96][k];
        (0.10, long, 0.80 - 0.40 * k as f32)
    } else {
        let long = [0.97, 0.86, 0.74, 0.62, 0.50][k];
        (0.33, long, 0.66 - 0.36 * k as f32)
    };
    [0.0, 0.40, 0.62, 0.80, 1.0].map(|u| blade(hind, from + (to - from) * u, y) * 1000.0)
}

/// Without its `arm` one looks past it at the heart.
fn limbs(c: &mut Clay, s: f32, arm: bool) {
    let side = vec3(1.0, 1.0, s);
    let [shoulder, elbow, hip, knee, heel] = [SHOULDER, ELBOW, HIP, KNEE, HEEL].map(|p| p * side);
    let wrist = blade(false, 0.27, 0.10) * 1000.0 * side;
    if arm {
        // Broad shoulder blade with two ridges.
        c.egg(
            BONE,
            IVORY,
            vec3(-398.0, 18.0, 100.0) * side,
            [
                vec3(66.0, -18.0, -2.0) * side,
                vec3(-22.0, 66.0, -20.0) * side,
                vec3(0.0, 1.6, 5.0) * side,
            ],
            0.02,
        );
        for x in [-392.0f32, -424.0] {
            c.bone(
                vec3(x, 74.0, 90.0) * side,
                shoulder + vec3(-6.0, 12.0, 6.0 * s),
                7.0,
            );
        }
        c.bone(shoulder, elbow, 20.0);
        c.egg(BONE, IVORY, shoulder, axes(25.0, 25.0, 23.0), 0.03);
        // Forearm: flat, the ulna with its tall heel.
        let lead = (blade(false, 0.27, 0.6) - blade(false, 0.27, -0.6)).normalize() * side;
        c.bone(elbow + lead * 13.0, wrist + lead * 17.0, 13.5);
        c.bone(elbow - lead * 34.0, wrist - lead * 18.0, 12.0);
        for k in 0..3 {
            let m = wrist + lead * (24.0 - 22.0 * k as f32);
            c.egg(BONE, IVORY, m, axes(13.0, 10.0, 13.0), 0.04);
        }
    }
    c.bone(hip, knee, 15.0);
    c.egg(
        BONE,
        IVORY,
        knee + vec3(13.0, -7.0, 4.0 * s),
        axes(10.0, 11.0, 9.0),
        0.0,
    );
    c.bone(knee, heel, 12.0);
    c.bone(
        knee + vec3(-6.0, 7.0, 9.0 * s),
        heel + vec3(6.0, 11.0, 5.0 * s),
        6.5,
    );
    c.egg(BONE, IVORY, heel, axes(19.0, 16.0, 14.0), 0.05);
    for hind in [false, true] {
        if !(hind || arm) {
            continue;
        }

        for k in 0..5 {
            let p = ray(hind, k).map(|p| p * side);
            let root = if hind { heel } else { wrist };
            let big = match (hind, k) {
                (false, _) => 8.6 - 1.1 * k as f32,
                (true, 0 | 4) => 6.6,
                _ => 5.2,
            };
            c.bone(root.lerp(p[0], 0.55), p[1], big);
            c.bone(p[1], p[2], big * 0.86);
            c.bone(p[2], p[3], big * 0.70);
            c.rod(BONE, RING * 1.2, &[p[3], p[3].lerp(p[4], 0.5), p[4]], |t| {
                big * 0.42 * (1.0 - 0.75 * t)
            });
            let up = vec3(0.0, big + 1.0, 0.0);
            c.rod(
                BONE,
                SINEW,
                &[
                    root + up * 1.5,
                    p[0] + up * 1.1,
                    p[1] + up * 0.9,
                    p[3] + up * 0.6,
                ],
                |t| 2.6 - t,
            );
            // Between the fingers, vessels that shed or save heat.
            if k < 4 {
                let q = ray(hind, k + 1).map(|p| p * side);
                for (o, colour) in [(0.42f32, ARTERY), (0.58, VEIN)] {
                    let line = [0, 1, 2, 3].map(|j| p[j].lerp(q[j], o));
                    c.rod(
                        SOFT,
                        colour,
                        &[root, line[0], line[1], line[2], line[3]],
                        |t| 3.2 - 2.2 * t,
                    );
                }
            }
        }
    }
    for (o, colour, thick) in [
        (0.0f32, ARTERY, 5.0f32),
        (10.0, VEIN, 6.0),
        (-9.0, NERVE, 3.4),
    ] {
        let o = vec3(0.0, o, 0.0);
        c.rod(
            SOFT,
            colour,
            &[
                vec3(-330.0, -34.0, 14.0 * s) + o,
                vec3(-326.0, -46.0, 56.0 * s) + o,
                shoulder + vec3(-30.0, -26.0, -6.0 * s) + o,
                elbow + vec3(8.0, -22.0, 0.0) + o,
                wrist + o * 0.5 - Vec3::Y * 8.0,
            ][..if arm { 5 } else { 2 }],
            |t| thick * (1.0 - 0.45 * t),
        );
        c.rod(
            SOFT,
            colour,
            &[
                vec3(-1085.0, 8.0, 8.0 * s) + o * 0.7,
                vec3(-1128.0, -20.0, 36.0 * s) + o * 0.7,
                knee + vec3(-30.0, 4.0, -12.0 * s) + o * 0.7,
                heel + vec3(0.0, 14.0, 4.0 * s) + o * 0.4,
            ],
            |t| thick * 0.8 * (1.0 - 0.5 * t),
        );
    }
}

/// Fibres that hug the trunk from one place on it to another.
fn band(from: (f32, f32), to: (f32, f32), deep: f32, s: f32) -> Vec<Vec3> {
    (0..=8)
        .map(|i| {
            let t = i as f32 / 8.0;
            wall(
                from.0 + (to.0 - from.0) * t,
                (from.1 + (to.1 - from.1) * t) * s,
                deep,
            )
        })
        .collect()
}

#[allow(clippy::too_many_lines)]
fn muscles(c: &mut Clay, s: f32, open: bool) {
    let side = vec3(1.0, 1.0, s);
    let [shoulder, elbow, knee, heel] = [SHOULDER, ELBOW, KNEE, HEEL].map(|p| p * side);
    let wrist = blade(false, 0.27, 0.10) * 1000.0 * side;
    let tone = |k: usize| 0.90 + 0.05 * ((k * 7) % 5) as f32;
    let spine = spine();
    // Along the spine from skull to tail: it bends the whole swimmer.
    for (up, z, thick, colour) in [
        (24.0f32, 20.0f32, 22.0f32, RED),
        (4.0, 40.0, 24.0, DEEP),
        (-16.0, 27.0, 17.0, RED),
    ] {
        for (a, b) in [(0.0f32, 0.40f32), (0.22, 0.66), (0.48, 0.99)] {
            let line: Vec<Vec3> = (0..=8)
                .map(|j| {
                    let t = a + (b - a) * j as f32 / 8.0;
                    let thin = 1.0 - 0.75 * smooth(0.60, 1.0, t);
                    spine.at(t) + vec3(0.0, up * thin, z * thin * s)
                })
                .collect();
            c.meat(colour, &line, thick * (1.0 - 0.35 * b));
        }
    }
    if !open {
        // Forearm and what is left of a lower arm.
        for k in 0..7 {
            let a = k as f32 / 7.0 * TAU;
            let along = (wrist - elbow).normalize();
            let lead = along.cross(Vec3::Y).normalize();
            let o = lead * a.cos() * 1.5 + Vec3::Y * a.sin() * 0.8;
            c.meat(
                if k % 2 == 0 { RED } else { DEEP },
                &[
                    elbow + o * 13.0,
                    elbow.lerp(wrist, 0.40) + o * 22.0,
                    elbow.lerp(wrist, 0.98) + o * 13.0,
                ],
                14.0,
            );
            let tip = ray(false, k.min(4))[0] * side;
            c.rod(
                BONE,
                SINEW,
                &[
                    elbow.lerp(wrist, 0.80) + o * 16.0,
                    wrist + o * 12.0,
                    tip + Vec3::Y * 7.0 * a.sin(),
                ],
                |_| 2.6,
            );
        }
    }
    // Thigh and shank.
    for (k, (from, bulge, to, thick)) in [
        (
            vec3(-1064.0, 44.0, 54.0),
            vec3(-1096.0, 14.0, 82.0),
            KNEE,
            22.0f32,
        ),
        (
            vec3(-1078.0, 26.0, 50.0),
            vec3(-1090.0, -14.0, 78.0),
            KNEE,
            20.0,
        ),
        (
            vec3(-1150.0, 22.0, 30.0),
            vec3(-1150.0, 14.0, 66.0),
            HIP.lerp(KNEE, 0.8),
            22.0,
        ),
        (
            vec3(-1222.0, -10.0, 26.0),
            vec3(-1176.0, -22.0, 70.0),
            KNEE,
            21.0,
        ),
        (
            vec3(-1222.0, -28.0, 12.0),
            vec3(-1184.0, -40.0, 50.0),
            KNEE.lerp(HEEL, 0.35),
            18.0,
        ),
        (
            vec3(-1180.0, 18.0, 34.0),
            vec3(-1200.0, 14.0, 62.0),
            KNEE.lerp(HEEL, 0.70),
            17.0,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        c.meat(
            if k % 2 == 0 { RED } else { DEEP },
            &[from * side, bulge * side, to * side],
            thick,
        );
    }
    for k in 0..6 {
        let a = k as f32 / 6.0 * TAU + 0.3;
        let o = vec3(0.0, a.sin(), a.cos());
        c.meat(
            if k % 2 == 0 { RED } else { DEEP },
            &[
                knee + o * 11.0,
                knee.lerp(heel, 0.36) + o * 18.0,
                knee.lerp(heel, 0.88) + o * 12.0,
            ],
            13.0,
        );
        let tip = ray(true, k.min(4))[0] * side;
        c.rod(
            BONE,
            SINEW,
            &[
                knee.lerp(heel, 0.72) + o * 13.0,
                heel + o * 15.0,
                tip + o * 5.0,
            ],
            |_| 2.6,
        );
    }
    if open {
        return;
    }
    // Long straps of the neck: skull to breastbone, to shoulder, to withers.
    for k in 0..4 {
        let t = k as f32;
        c.meat(
            RED * tone(k),
            &band((-34.0, 1.05 + 0.10 * t), (-300.0, 0.16 + 0.13 * t), 26.0, s),
            20.0,
        );
        c.meat(
            DEEP * (tone(k) + 0.1),
            &band((-44.0, 1.52 + 0.17 * t), (-398.0, 0.98 + 0.20 * t), 25.0, s),
            20.0,
        );
        c.meat(
            RED * tone(k + 2),
            &band((-60.0, 2.15 + 0.20 * t), (-372.0, 1.78 + 0.26 * t), 25.0, s),
            22.0,
        );
    }
    for k in 0..3 {
        let z = 0.10 + 0.17 * k as f32;
        c.meat(
            DEEP * 1.1,
            &band((-30.0, z), (-290.0, z * 0.8), 28.0, s),
            15.0,
        );
    }
    // Over the shoulder blade: hood muscle, the two pits, shoulder cap.
    for k in 0..9 {
        let t = k as f32 / 8.0;
        c.meat(
            RED * tone(k),
            &band(
                (-300.0 - 330.0 * t, 2.96),
                (-388.0 - 34.0 * t, 1.72),
                27.0,
                s,
            ),
            17.0,
        );
    }
    for k in 0..5 {
        let t = k as f32 / 4.0;
        let from = wall(-372.0 - 82.0 * t, (1.86 - 0.10 * t) * s, 24.0);
        let to = elbow.lerp(shoulder, 0.55) + vec3(0.0, 6.0, 8.0 * s);
        c.meat(
            DEEP * (tone(k) + 0.12),
            &[from, from.lerp(to, 0.5) + vec3(0.0, 4.0, 16.0 * s), to],
            19.0,
        );
    }
    // Behind the upper arm, down to the heel of the elbow.
    for k in 0..8 {
        let t = k as f32 / 7.0;
        let from = wall(-430.0 - 110.0 * t, (2.05 - 0.15 * t) * s, 26.0);
        let to = elbow + vec3(-24.0, 2.0, 4.0 * s);
        c.meat(
            RED * tone(k + 1),
            &[from, from.lerp(to, 0.55) + vec3(-8.0, 6.0, 13.0 * s), to],
            18.0,
        );
    }
    // The great muscle of the back sweeps forward to the arm.
    for k in 0..13 {
        let t = k as f32 / 12.0;
        let mut line = band(
            (-600.0 - 370.0 * t, 2.66 - 0.72 * t),
            (-520.0, 1.52 - 0.24 * t),
            20.0,
            s,
        );
        line.push(elbow + vec3(-30.0, 4.0 - 10.0 * t, 2.0 * s));
        c.meat(RED * tone(k), &line, 21.0);
    }
    // The breast muscle, its motor: a wide fan from the whole breastbone and
    // on past it, to the arm and the root of the flipper.
    for k in 0..19 {
        let t = k as f32 / 18.0;
        let x = -262.0 - 590.0 * t;
        let mut line = band(
            (x, 0.03 + 0.30 * smooth(0.6, 1.0, t)),
            (-430.0 - 80.0 * t, 0.98),
            19.0,
            s,
        );
        line.push(elbow.lerp(wrist, 0.05 + 0.45 * t) - Vec3::Y * 10.0);
        c.meat(RED * (tone(k) + 0.04), &line, 21.0);
    }
    // Saw-edged muscle and the slanting flank over the ribs.
    for k in 0..19 {
        let x = -590.0 - 27.0 * k as f32;
        let end = (x - 175.0).max(-1190.0);
        c.meat(
            DEEP * (1.08 + 0.10 * ((k * 5) % 3) as f32),
            &band((x, 1.72), (end, 0.42 + 0.02 * k as f32), 27.0, s),
            19.0,
        );
    }
    for k in 0..8 {
        let x = -700.0 - 55.0 * k as f32;
        for r in [0.12f32, 0.34] {
            c.meat(RED * tone(k), &band((x, r), (x - 170.0, r), 29.0, s), 17.0);
        }
    }
    // The hollow of the loins, and on to the pelvis and tail.
    for k in 0..8 {
        let r = 1.80 + 0.15 * k as f32;
        c.meat(
            DEEP * (tone(k) + 0.1),
            &band((-770.0, r), (-1210.0, r - 0.1), 25.0, s),
            24.0,
        );
    }
    for k in 0..6 {
        let r = 0.45 + 0.42 * k as f32;
        c.meat(
            RED * tone(k),
            &band((-1090.0, r), (-1330.0, r), 17.0, s),
            17.0,
        );
    }
}

#[allow(clippy::too_many_lines)]
fn organs(c: &mut Clay) {
    let pink = vec3(0.66, 0.27, 0.235);
    // The brain does not show; the voice box, and rings that part early into
    // two long pipes side by side.
    c.egg(
        SOFT,
        RING,
        vec3(-48.0, -62.0, 0.0),
        axes(25.0, 19.0, 20.0),
        0.06,
    );
    let pipes = |c: &mut Clay, way: &Bow, count: usize, size: f32| {
        for k in 0..count {
            let t = (k as f32 + 0.5) / count as f32;
            let half = 0.36 / count as f32;
            let (a, b) = (way.at(t - half), way.at(t + half));
            c.rod(SOFT, RING * 1.1, &[a, a.lerp(b, 0.5), b], |t| {
                size * (1.0 - 0.10 * (2.0 * t - 1.0).powi(2))
            });
        }
        let line: Vec<Vec3> = (0..=12).map(|i| way.at(i as f32 / 12.0)).collect();
        c.rod(SOFT, RING * 0.8, &line, |_| size * 0.88);
    };
    let wind = Bow::new(&[
        vec3(-66.0, -62.0, 0.0),
        vec3(-130.0, -56.0, 0.0),
        vec3(-210.0, -46.0, 0.0),
        vec3(-296.0, -30.0, 0.0),
    ]);
    pipes(c, &wind, 24, 16.0);
    for s in [1.0f32, -1.0] {
        let own = Bow::new(&[
            vec3(-290.0, -31.0, 5.0 * s),
            vec3(-340.0, -20.0, 13.0 * s),
            vec3(-430.0, 2.0, 16.0 * s),
            vec3(-520.0, 14.0, 32.0 * s),
        ]);
        pipes(c, &own, 22, 11.5);
        c.egg(
            SOFT,
            vec3(0.34, 0.075, 0.055),
            vec3(-92.0, -54.0, 20.0 * s),
            axes(26.0, 10.0, 8.0),
            0.05,
        );
        // Neck vessels, and the wandering nerve between them.
        let line = |o: f32| {
            [
                vec3(-20.0, -50.0, 34.0 * s),
                vec3(-110.0, -34.0 + o, 34.0 * s),
                vec3(-220.0, -20.0 + o, 32.0 * s),
                vec3(-330.0, -28.0 + o * 0.6, 20.0 * s),
                vec3(-392.0, -48.0, 9.0 * s),
            ]
        };
        c.rod(SOFT, ARTERY, &line(0.0), |t| 5.4 + 1.6 * t);
        c.rod(SOFT, VEIN, &line(-15.0), |t| 7.4 + 2.0 * t);
        c.rod(SOFT, NERVE, &line(9.0), |_| 2.4);
    }
    // Lungs, two lobes on the left and three on the right.
    for (at, half) in [
        (
            vec3(-404.0, 34.0, 56.0),
            [
                vec3(64.0, 12.0, 0.0),
                vec3(-10.0, 36.0, 0.0),
                Vec3::Z * 32.0,
            ],
        ),
        (
            vec3(-522.0, 14.0, 76.0),
            [
                vec3(66.0, 22.0, 0.0),
                vec3(-12.0, 36.0, 0.0),
                Vec3::Z * 32.0,
            ],
        ),
        (
            vec3(-640.0, 34.0, 66.0),
            [
                vec3(140.0, -14.0, 0.0),
                vec3(26.0, 58.0, 0.0),
                Vec3::Z * 46.0,
            ],
        ),
        (
            vec3(-430.0, 10.0, -66.0),
            [vec3(96.0, 8.0, 0.0), vec3(-10.0, 58.0, 0.0), Vec3::Z * 38.0],
        ),
        (
            vec3(-630.0, 30.0, -66.0),
            [
                vec3(150.0, -14.0, 0.0),
                vec3(26.0, 62.0, 0.0),
                Vec3::Z * 46.0,
            ],
        ),
    ] {
        c.egg(SOFT, pink, at, half, 0.05);
    }
    // Heart: broad and flat, on the breastbone, with its bulb of an aorta.
    c.egg(
        SOFT,
        vec3(0.36, 0.026, 0.024),
        vec3(-468.0, -84.0, 10.0),
        [
            vec3(-66.0, -8.0, -6.0),
            vec3(-8.0, 34.0, 0.0),
            Vec3::Z * 54.0,
        ],
        0.04,
    );
    for z in [38.0f32, -24.0] {
        c.egg(
            SOFT,
            vec3(0.44, 0.085, 0.070),
            vec3(-412.0, -66.0, z),
            axes(27.0, 23.0, 22.0),
            0.09,
        );
    }
    for (o, colour) in [(0.0f32, ARTERY), (9.0, VEIN)] {
        for k in 0..3 {
            let k = k as f32;
            c.rod(
                SOFT,
                colour,
                &[
                    vec3(-424.0 - o * 0.5, -70.0 - 7.0 * k, 58.0 - 3.0 * k),
                    vec3(-468.0 - o, -72.0 - 13.0 * k, 65.0 - 4.0 * k),
                    vec3(-516.0, -78.0 - 13.0 * k - o * 0.4, 48.0 - 6.0 * k),
                ],
                |t| 3.0 - 1.9 * t,
            );
        }
    }
    c.rod(
        SOFT,
        ARTERY,
        &[
            vec3(-430.0, -64.0, 4.0),
            vec3(-392.0, -40.0, 4.0),
            vec3(-410.0, 14.0, -4.0),
            vec3(-480.0, 58.0, 4.0),
            vec3(-660.0, 62.0, 6.0),
            vec3(-860.0, 40.0, 6.0),
            vec3(-1086.0, 8.0, 4.0),
        ],
        |t| 11.0 + 11.0 * (-((t - 0.05) / 0.07).powi(2)).exp() - 5.0 * t,
    );
    c.rod(
        SOFT,
        VEIN,
        &[
            vec3(-440.0, -54.0, 20.0),
            vec3(-600.0, -34.0, 20.0),
            vec3(-700.0, -4.0, 22.0),
            vec3(-790.0, 14.0, 22.0),
            vec3(-900.0, 22.0, 20.0),
            vec3(-1086.0, 2.0, 14.0),
        ],
        |t| 13.0 + 12.0 * (-((t - 0.47) / 0.10).powi(2)).exp() - 4.0 * t,
    );
    c.rod(
        SOFT,
        vec3(0.50, 0.20, 0.155),
        &[
            vec3(-50.0, -44.0, -4.0),
            vec3(-180.0, -30.0, -12.0),
            vec3(-330.0, 2.0, -14.0),
            vec3(-560.0, 34.0, -6.0),
            vec3(-740.0, 26.0, -10.0),
            vec3(-812.0, 4.0, -34.0),
        ],
        |_| 12.0,
    );
    // Midriff: it slants from low in front to high behind.
    let dome = |u: f32, v: f32| {
        let r = PI * (0.98 + 1.04 * u);
        let x = -716.0 + 146.0 * r.cos();
        let rim = wall(x, r, 40.0);
        let mid = vec3(-668.0, -8.0, 0.0);
        let bow = 34.0 * (1.0 - v * v);
        (mid.lerp(rim, v) + vec3(bow, 0.0, 0.0)) * 0.001
    };
    crate::sheet(c.tris, MEAT, 90, 40, |u, v| {
        let v = v.max(0.02);
        let mut k = crate::corner(
            dome(u, v),
            crate::bent(dome, u, v),
            DEEP.lerp(SINEW * 0.7, smooth(0.45, 0.25, v)),
        );
        k.uv = vec2(u * 3.0, v * 0.1);
        k
    });
    // Liver: many deep-cut lobes with pointed ends.
    for (k, (x, y, z, long, lean)) in [
        (-706.0f32, -66.0f32, 60.0f32, 72.0f32, -0.30f32),
        (-756.0, -26.0, 82.0, 66.0, -0.42),
        (-690.0, -92.0, 18.0, 74.0, -0.10),
        (-690.0, -86.0, -34.0, 76.0, -0.12),
        (-752.0, -44.0, -72.0, 74.0, -0.34),
        (-806.0, 12.0, 74.0, 52.0, -0.50),
        (-770.0, -84.0, 44.0, 56.0, 0.05),
    ]
    .into_iter()
    .enumerate()
    {
        let way = vec3(-lean.cos(), lean.sin(), 0.0);
        c.rod(
            SOFT,
            LIVER * (0.92 + 0.06 * (k % 3) as f32),
            &[
                vec3(x, y, z) - way * long,
                vec3(x, y, z) + Vec3::Y * 5.0,
                vec3(x, y, z) + way * long,
            ],
            |t| {
                38.0 * (1.0 - (2.0 * t - 0.72).abs().min(1.0).powf(2.4))
                    .max(0.01)
                    .sqrt()
                    * (1.0 - 0.45 * t)
            },
        );
    }
    c.egg(
        SOFT,
        vec3(0.085, 0.120, 0.035),
        vec3(-792.0, -62.0, 74.0),
        [
            vec3(-24.0, -8.0, 0.0),
            vec3(-3.0, 12.0, 0.0),
            Vec3::Z * 12.0,
        ],
        0.02,
    );
    // Stomach: a long sack from the left, folding back in front.
    c.rod(
        SOFT,
        GUT,
        &[
            vec3(-800.0, 0.0, -44.0),
            vec3(-860.0, -14.0, -56.0),
            vec3(-926.0, -44.0, -34.0),
            vec3(-924.0, -64.0, 10.0),
            vec3(-862.0, -56.0, 48.0),
            vec3(-830.0, -34.0, 52.0),
        ],
        |t| 43.0 * smooth(-0.10, 0.18, t) * (1.0 - 0.66 * smooth(0.45, 1.0, t)),
    );
    c.rod(
        SOFT,
        vec3(0.62, 0.40, 0.26),
        &[
            vec3(-836.0, -18.0, 56.0),
            vec3(-880.0, -8.0, 40.0),
            vec3(-930.0, -4.0, -30.0),
        ],
        |t| 11.0 * round(t) * (1.0 + 0.14 * (t * 46.0).sin()),
    );
    c.rod(
        SOFT,
        vec3(0.215, 0.022, 0.036),
        &[
            vec3(-850.0, 24.0, -88.0),
            vec3(-930.0, -20.0, -86.0),
            vec3(-960.0, -66.0, -40.0),
            vec3(-944.0, -84.0, 14.0),
        ],
        |t| 17.0 * round(t),
    );
    // Gut in many folds, longer for its size than that of a land hunter.
    let gut = Bow::new(
        &(0..=104)
            .map(|k| {
                let (row, end) = (k / 2, (k % 2) as f32 * 2.0 - 1.0);
                let t = row as f32 / 52.0;
                let end = if row % 2 == 0 { end } else { -end };
                let deck = (row % 3) as f32;
                let luck = |n: f32| crate::macaw::hash(k as f32 * 0.37, n) - 0.5;
                let x = -900.0 - 200.0 * t + 38.0 * luck(1.0);
                let [high, wide] = trunk(x * 0.001).map(|k| k * 1000.0 - 42.0);
                vec3(
                    x,
                    -high * (0.80 - 0.40 * deck) + 16.0 * luck(2.0),
                    end * wide * (0.72 + 0.35 * luck(3.0)),
                )
            })
            .collect::<Vec<_>>(),
    );
    for part in gut.way.windows(9).step_by(8) {
        c.rod(SOFT, GUT, part, |_| 12.0);
    }
    c.rod(
        SOFT,
        vec3(0.50, 0.21, 0.16),
        &[
            vec3(-960.0, 4.0, 10.0),
            vec3(-1060.0, 0.0, 6.0),
            vec3(-1180.0, -8.0, 0.0),
            vec3(-1300.0, -12.0, 0.0),
        ],
        |_| 13.0,
    );
    for s in [1.0f32, -1.0] {
        let at = vec3(-940.0 + 14.0 * s, 24.0, 58.0 * s);
        for k in 0..70 {
            let y = 1.0 - 2.0 * (k as f32 + 0.5) / 70.0;
            let a = k as f32 * 2.399_963;
            let r = (1.0 - y * y).sqrt();
            let d = vec3(y, r * a.cos(), r * a.sin());
            c.egg(
                SOFT,
                vec3(0.235, 0.038, 0.030) * (0.9 + 0.05 * (k % 5) as f32),
                at + d * vec3(56.0, 27.0, 24.0),
                axes(11.5, 10.0, 10.0),
                0.03,
            );
        }
        c.egg(
            SOFT,
            vec3(0.62, 0.42, 0.22),
            at + vec3(74.0, 10.0, -14.0 * s),
            axes(15.0, 7.0, 9.0),
            0.06,
        );
        c.rod(
            SOFT,
            vec3(0.62, 0.46, 0.36),
            &[
                at,
                vec3(-1050.0, 2.0, 44.0 * s),
                vec3(-1146.0, -24.0, 10.0 * s),
            ],
            |_| 3.4,
        );
        for (o, colour) in [(0.0f32, ARTERY), (11.0, VEIN)] {
            c.rod(
                SOFT,
                colour,
                &[
                    vec3(-924.0 - o, 30.0, 4.0 * s),
                    vec3(-930.0 - o, 30.0, 26.0 * s),
                    at + vec3(-o, 6.0, 0.0),
                ],
                |_| 5.0,
            );
        }
    }
    c.egg(
        SOFT,
        vec3(0.62, 0.34, 0.27),
        vec3(-1150.0, -30.0, 0.0),
        axes(34.0, 22.0, 24.0),
        0.03,
    );
}
