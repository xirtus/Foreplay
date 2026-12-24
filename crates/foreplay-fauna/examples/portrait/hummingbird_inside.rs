//! The same hummingbird without its coat: skeleton, muscles, organs.
//!
//! After Shufeldt (Macrochires) and Zusi 2013 for bones and tongue, Hartman
//! 1961 for the shares of the muscles, Norris 1957 for the heart. Places are
//! millimetres of the bird: along the trunk from the shoulders, towards the
//! back, and to its left.

use crate::hummingbird::{MM, TIP, WRIST, Wing};
use crate::macaw::tube;
use crate::trace::{Corner, Tri};
use crate::{corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

pub const BONE: u16 = 20;
pub const MEAT: u16 = 21;
pub const SOFT: u16 = 22;

pub const RED: Vec3 = Vec3::new(0.30, 0.030, 0.022);
pub const DEEP: Vec3 = Vec3::new(0.21, 0.018, 0.016);
pub const IVORY: Vec3 = Vec3::new(0.47, 0.39, 0.27);
pub const SINEW: Vec3 = Vec3::new(0.62, 0.56, 0.47);

/// A place in the trunk.
fn b(s: f32, d: f32, x: f32) -> Vec3 {
    vec3(0.0, -10.5, -20.6)
        + vec3(0.0, -0.857, -0.515) * s
        + vec3(0.0, 0.515, -0.857) * d
        + Vec3::X * x
}

/// Shapes in millimetres of the bird, `mm` large.
pub struct Clay<'a> {
    pub tris: &'a mut Vec<Tri>,
    pub mm: f32,
}

impl Clay<'_> {
    fn pipe(&mut self, kind: u16, way: &[Vec3], size: impl Fn(f32) -> f32, n: usize) {
        let way: Vec<Vec3> = way.iter().map(|p| *p * self.mm).collect();
        tube(self.tris, kind, &way, |t| size(t) * self.mm, 20, n);
    }
    fn dye(&mut self, from: usize, colour: Vec3) {
        for t in &mut self.tris[from..] {
            for c in &mut t.c {
                c.colour = colour;
            }
        }
    }
    pub fn rod(&mut self, kind: u16, colour: Vec3, way: &[Vec3], size: impl Fn(f32) -> f32) {
        let from = self.tris.len();
        self.pipe(kind, way, size, 70);
        self.dye(from, colour);
    }
    /// A bone: thicker at both ends.
    pub fn bone(&mut self, a: Vec3, z: Vec3, thick: f32) {
        self.rod(BONE, IVORY, &[a, a.lerp(z, 0.5), z], |t| {
            thick
                * (0.72 + 0.45 * (2.0 * t - 1.0).powi(4))
                * (1.0 - (2.0 * t - 1.0).abs().powi(24)).max(0.02)
        });
    }
    /// A muscle: a belly between two sinews.
    pub fn meat(&mut self, colour: Vec3, way: &[Vec3], thick: f32) {
        let from = self.tris.len();
        self.pipe(
            MEAT,
            way,
            |t| thick * (0.10 + 0.90 * (t * PI).sin().max(0.0).powf(0.75)),
            80,
        );
        for t in &mut self.tris[from..] {
            for c in &mut t.c {
                c.colour = colour;
            }
        }
    }
    pub fn egg(&mut self, kind: u16, colour: Vec3, at: Vec3, half: [Vec3; 3], bumps: f32) {
        let mm = self.mm;
        let m = |u: f32, v: f32| {
            let d = vec3(
                (u * TAU).cos() * (v * PI).sin(),
                (v * PI).cos(),
                (u * TAU).sin() * (v * PI).sin(),
            );
            let k = 1.0 + bumps * crate::macaw::noise(vec2(d.x * 3.0 + d.y * 2.0, d.z * 3.0 - d.y));
            (at + (half[0] * d.x + half[1] * d.y + half[2] * d.z) * k) * mm
        };
        sheet(self.tris, kind, 72, 48, |u, v| {
            let v = v.clamp(0.004, 0.996);
            let mut n = crate::bent(m, u, v);
            if n.dot(m(u, v) - at * mm) < 0.0 {
                n = -n;
            }
            Corner {
                uv: vec2(u, v * 40.0),
                ..corner(m(u, v), n, colour)
            }
        });
    }
}

/// `deep` takes the muscles of its left side away and shows what lies within.
pub fn build(tris: &mut Vec<Tri>, wings: &[Wing; 2], heels: [Vec3; 2], deep: bool) {
    let mut c = Clay { tris, mm: MM };
    let axes = |a: f32, up: f32, x: f32| {
        [
            Vec3::X * x,
            (b(0.0, 1.0, 0.0) - b(0.0, 0.0, 0.0)) * up,
            (b(1.0, 0.0, 0.0) - b(0.0, 0.0, 0.0)) * a,
        ]
    };
    let level = |x: f32, y: f32, z: f32| [Vec3::X * x, Vec3::Y * y, Vec3::Z * z];

    // Skull: a thin round case that is mostly eye socket.
    c.egg(
        BONE,
        IVORY,
        vec3(0.0, 1.5, -10.0),
        level(3.9, 3.8, 3.9),
        0.0,
    );
    c.egg(BONE, IVORY, vec3(0.0, 1.6, -5.4), level(1.7, 2.3, 4.2), 0.0);
    for side in [1.0f32, -1.0] {
        // The rim of the socket, the bar of the cheek, the jaw and its hinge.
        let rim: Vec<Vec3> = (0..=16)
            .map(|i| {
                let a = i as f32 / 16.0 * TAU;
                vec3(
                    side * (3.0 + 0.35 * a.sin()),
                    1.6 + 2.35 * a.sin(),
                    -6.2 + 2.35 * a.cos(),
                )
            })
            .collect();
        c.rod(BONE, IVORY, &rim, |_| 0.22);
        c.rod(
            BONE,
            IVORY,
            &[
                vec3(0.7 * side, -0.4, 0.0),
                vec3(2.3 * side, -1.3, -5.0),
                vec3(3.3 * side, -1.6, -9.4),
            ],
            |_| 0.17,
        );
        c.rod(
            BONE,
            IVORY,
            &[
                vec3(0.6 * side, -0.9, 0.2),
                vec3(2.0 * side, -2.3, -5.0),
                vec3(3.2 * side, -2.3, -9.8),
            ],
            |t| 0.22 + 0.12 * t,
        );
        // Muscles that shut the bill.
        c.meat(
            RED,
            &[
                vec3(2.0 * side, -2.0, -5.4),
                vec3(3.3 * side, -1.5, -8.2),
                vec3(3.5 * side, 0.6, -10.6),
            ],
            0.75,
        );
        // The tongue bone: its horns run under the jaw, up behind the skull and
        // over the crown to the forehead, in a sheath of muscle.
        let horn = [
            vec3(0.15 * side, -0.6, 0.6),
            vec3(0.8 * side, -2.6, -3.6),
            vec3(1.9 * side, -3.4, -8.4),
            vec3(2.2 * side, -2.0, -12.6),
            vec3(1.7 * side, 1.6, -14.6),
            vec3(1.1 * side, 4.8, -12.6),
            vec3(0.8 * side, 6.0, -9.0),
            vec3(0.55 * side, 5.0, -5.4),
            vec3(0.40 * side, 3.4, -2.8),
        ];
        c.rod(MEAT, RED * 1.15, &horn[1..7], |t| 0.42 * (1.0 - 0.4 * t));
        c.rod(BONE, IVORY * 1.1, &horn, |t| {
            if (0.12..=0.70).contains(&t) {
                0.10
            } else {
                0.20
            }
        });
    }

    // Neck: thirteen without ribs, in an S. Then the stiff back and the tail.
    let bow = [
        vec3(0.0, -0.4, -13.2),
        vec3(0.0, -2.8, -15.4),
        vec3(0.0, -5.4, -16.4),
        vec3(0.0, -7.2, -18.4),
        b(-2.0, 2.6, 0.0),
    ];
    let on = |t: f32| {
        let x = (t * 4.0).clamp(0.0, 3.999);
        let (i, f) = (x as usize, x.fract());
        let g = |k: isize| bow[(i as isize + k).clamp(0, 4) as usize];
        let [p, q, r, s] = [g(-1), g(0), g(1), g(2)];
        (q * 2.0
            + (r - p) * f
            + (p * 2.0 - q * 5.0 + r * 4.0 - s) * f * f
            + (q * 3.0 - p - r * 3.0 + s) * f * f * f)
            * 0.5
    };
    for i in 0..13 {
        let (p, q) = (on((i as f32 + 0.06) / 13.0), on((i as f32 + 0.94) / 13.0));
        c.bone(p, q, 0.72);
        let m = p.lerp(q, 0.5);
        let back = (q - p).cross(Vec3::X).normalize();
        c.bone(
            m - back * 0.2,
            m + back * 1.15 * if back.z < 0.0 { 1.0 } else { -1.0 },
            0.26,
        );
    }
    for i in 0..9 {
        let s = -1.6 + 1.75 * i as f32;
        c.bone(b(s, 2.6, 0.0), b(s + 1.65, 2.6, 0.0), 0.72);
        c.bone(b(s + 0.8, 2.8, 0.0), b(s + 1.2, 4.1, 0.0), 0.28);
    }
    c.egg(BONE, IVORY, b(17.4, 2.3, 0.0), axes(4.6, 0.75, 2.7), 0.02);
    for i in 0..5 {
        let s = 21.6 + 1.15 * i as f32;
        let d = 1.9 - 0.32 * i as f32;
        c.bone(b(s, d, 0.0), b(s + 1.05, d - 0.3, 0.0), 0.55);
        c.bone(b(s + 0.5, d, -1.3), b(s + 0.5, d, 1.3), 0.22);
    }
    c.egg(BONE, IVORY, b(28.0, 0.1, 0.0), axes(1.5, 0.95, 0.35), 0.0);

    // Breastbone: a broad plate and a keel as deep as the chest.
    let plate = |u: f32, v: f32| {
        let (x, s) = (u * 2.0 - 1.0, 2.6 + 15.5 * v);
        let wide = 2.0 + 2.0 * smooth(0.0, 0.5, v) - 0.6 * smooth(0.85, 1.0, v);
        b(s, -3.6 + 0.9 * x * x - 0.5 * v, x * wide) * MM
    };
    sheet(c.tris, BONE, 40, 60, |u, v| {
        corner(plate(u, v), crate::bent(plate, u, v), IVORY)
    });
    for face in [0.10f32, -0.10] {
        let keel = |u: f32, v: f32| {
            let s = 1.6 + 16.0 * v;
            let low = 4.9 * smooth(-0.05, 0.16, v) * (1.0 - 0.95 * smooth(0.30, 1.0, v));
            b(
                s - 0.9 * u * smooth(0.3, 0.0, v),
                -3.6 - low * u,
                face * (1.4 - u),
            ) * MM
        };
        sheet(c.tris, BONE, 30, 60, |u, v| {
            corner(keel(u, v), Vec3::X * face.signum(), IVORY)
        });
    }

    for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
        let near = side > 0.0;
        let w = &wings[i];
        let at = |x: f32, y: f32, h: f32| w.at(x, Wing::front(x) + y, h) / MM;
        let shoulder = at(0.0, 0.5, 0.0);
        c.bone(shoulder, b(3.0, -3.9, 1.1 * side), 0.62);
        c.bone(shoulder, b(11.5, 2.2, 2.9 * side), 0.36);
        c.rod(
            BONE,
            IVORY,
            &[shoulder, b(0.4, -2.6, 2.4 * side), b(1.2, -5.8, 0.0)],
            |_| 0.17,
        );
        for r in 0..6 {
            let s = 1.6 + 2.0 * r as f32;
            c.rod(
                BONE,
                IVORY,
                &[
                    b(s, 2.4, 0.5 * side),
                    b(s + 0.9, 1.9, 3.1 * side),
                    b(s + 2.4, -0.8, 4.3 * side),
                    b(s + 3.0, -2.6, 3.7 * side),
                ],
                |_| 0.19,
            );
        }
        // Wing: upper arm short and stout, forearm short, the rest is hand.
        let (elbow, wrist, tip) = (at(3.5, 1.7, -0.1), at(WRIST, 0.4, 0.0), at(TIP, 0.5, 0.0));
        c.bone(shoulder, elbow, 0.68);
        c.bone(elbow, wrist, 0.42);
        c.bone(at(3.7, 0.7, 0.0), at(WRIST - 0.2, 0.0, 0.0), 0.27);
        c.bone(wrist, at(12.4, 0.35, 0.0), 0.44);
        c.bone(at(WRIST + 0.3, 1.1, 0.0), at(12.2, 1.0, 0.0), 0.24);
        c.bone(at(12.4, 0.35, 0.0), at(15.0, 0.45, 0.0), 0.34);
        c.bone(at(15.0, 0.45, 0.0), tip, 0.24);
        c.bone(at(WRIST + 0.2, -0.3, 0.0), at(WRIST + 1.7, -0.6, 0.0), 0.2);
        // Leg: a tenth of the weight of the wing's muscles.
        let hip = b(16.6, 1.0, 2.3 * side);
        let knee = b(13.6, -2.4, 3.8 * side);
        let heel = heels[i];
        c.bone(hip, knee, 0.34);
        c.bone(knee, heel, 0.28);

        if near && deep {
            continue;
        }
        // The great muscle of the downstroke, fibres fanning from the keel to
        // the upper arm; half as much below it, for the upstroke.
        for k in 0..13 {
            let t = k as f32 / 12.0;
            let s = 1.3 + 16.4 * t;
            let low = -8.3 + 4.2 * smooth(0.22, 1.0, t);
            let bulge = 5.7 - 1.7 * (t - 0.35).abs();
            c.meat(
                RED * (0.92 + 0.16 * ((k * 7) % 5) as f32 / 4.0),
                &[
                    b(s, low, 0.25 * side),
                    b(s * 0.86, low * 0.66 - 0.5, (bulge - 1.2) * side),
                    b(s * 0.52 + 0.6, -1.5 + 0.8 * t, bulge * side),
                    at(1.9, 0.9, -0.75),
                ],
                1.75 - 0.35 * t,
            );
        }
        // Shoulder, back and arm.
        c.meat(
            DEEP,
            &[
                b(9.5, 3.4, 0.5 * side),
                b(4.0, 3.2, 3.2 * side),
                at(1.6, 1.0, 0.7),
            ],
            1.15,
        );
        c.meat(
            RED,
            &[
                b(4.0, 3.7, 0.5 * side),
                b(0.5, 2.6, 3.0 * side),
                at(2.6, 0.4, 0.75),
            ],
            1.05,
        );
        c.meat(RED, &[shoulder, at(2.4, 2.2, 0.4), elbow], 0.85);
        c.meat(RED, &[elbow, at(5.2, 0.6, 0.35), wrist], 0.72);
        c.meat(
            DEEP,
            &[elbow, at(5.4, 1.4, -0.35), at(9.5, 0.6, -0.2)],
            0.62,
        );
        // Flank, thigh and shank, tail.
        c.meat(
            RED,
            &[
                b(14.0, -1.8, 4.1 * side),
                b(18.5, -1.2, 3.0 * side),
                b(23.5, 0.0, 0.8 * side),
            ],
            1.5,
        );
        c.meat(
            DEEP,
            &[hip, hip.lerp(knee, 0.5) + Vec3::X * 0.3 * side, knee],
            0.85,
        );
        c.meat(
            RED,
            &[knee, knee.lerp(heel, 0.35) + Vec3::X * 0.2 * side, heel],
            0.68,
        );
        c.meat(
            DEEP,
            &[
                b(17.0, 3.0, 1.0 * side),
                b(22.0, 2.2, 1.3 * side),
                b(27.0, 0.5, 0.5 * side),
            ],
            0.95,
        );
        // Neck: one long strap on the back, one in front.
        let strap = |d: f32, x: f32| {
            (0..=6)
                .map(|k| on(k as f32 / 6.0) + vec3(x * side, 0.45 * d, -d))
                .collect::<Vec<_>>()
        };
        c.meat(RED, &strap(0.75, 0.55), 1.0);
        c.meat(DEEP, &strap(-0.75, 0.6), 0.85);
    }

    if deep {
        let w = &wings[0];
        let at = |x: f32, y: f32, h: f32| w.at(x, Wing::front(x) + y, h) / MM;
        // The muscle of the upstroke lies along the keel. Its sinew goes up
        // between the shoulder bones and over the top of the arm, like a rope
        // over a pulley.
        for k in 0..5 {
            let t = k as f32 / 4.0;
            c.meat(
                DEEP * 1.25,
                &[
                    b(15.5 - 3.0 * t, -4.6 - 0.6 * t, 0.7),
                    b(9.0 - t, -5.0 - 1.6 * t, 1.5),
                    b(2.6, -4.2, 1.5),
                ],
                0.95,
            );
        }
        c.rod(
            BONE,
            SINEW * 1.15,
            &[
                b(3.4, -4.4, 1.5),
                b(1.2, -1.6, 2.6),
                at(0.1, 0.4, 0.95),
                at(1.5, 0.7, 0.72),
            ],
            |_| 0.26,
        );
        // Heart: up to a fortieth of its weight. The right lobe of the liver is
        // the larger and curls round its tip.
        c.egg(
            SOFT,
            vec3(0.34, 0.022, 0.022),
            b(5.6, -1.4, 0.4),
            axes(2.9, 2.0, 2.1),
            0.03,
        );
        c.egg(
            SOFT,
            vec3(0.42, 0.10, 0.07),
            b(3.5, -0.9, 0.7),
            axes(1.1, 1.3, 1.6),
            0.08,
        );
        c.egg(
            SOFT,
            vec3(0.115, 0.018, 0.012),
            b(9.9, -1.6, 1.5),
            axes(2.7, 1.9, 1.6),
            0.05,
        );
        c.egg(
            SOFT,
            vec3(0.115, 0.018, 0.012),
            b(9.6, -1.7, -1.7),
            axes(3.9, 2.2, 1.9),
            0.05,
        );
        // Lungs, small and stiff, held by the ribs.
        c.egg(
            SOFT,
            vec3(0.62, 0.24, 0.20),
            b(4.4, 1.5, 2.2),
            axes(3.3, 0.9, 1.3),
            0.06,
        );
        // A small gizzard on the left, behind the liver; then the gut.
        c.egg(
            SOFT,
            vec3(0.46, 0.17, 0.10),
            b(13.0, -1.0, 2.0),
            axes(1.35, 1.2, 1.0),
            0.02,
        );
        let coil: Vec<Vec3> = (0..=60)
            .map(|k| {
                let t = k as f32 / 60.0;
                let a = t * TAU * 4.0;
                b(
                    14.4 + 6.4 * t,
                    -1.0 + 0.9 * a.sin() + 0.6 * t,
                    1.0 + 1.5 * a.cos() * (1.0 - 0.6 * t),
                )
            })
            .collect();
        c.rod(SOFT, vec3(0.55, 0.27, 0.19), &coil, |_| 0.52);
        for k in 0..3 {
            c.egg(
                SOFT,
                vec3(0.20, 0.030, 0.022),
                b(14.6 + 1.9 * k as f32, 1.2, 1.2),
                axes(1.15, 0.55, 0.75),
                0.05,
            );
        }
        // Gullet on the right with the crop full of nectar; the windpipe forks
        // high in the neck.
        let gut: Vec<Vec3> = (0..=6)
            .map(|k| on(k as f32 / 6.0) + vec3(-0.9, -0.7, 1.7))
            .collect();
        c.rod(SOFT, vec3(0.50, 0.22, 0.17), &gut, |_| 0.5);
        c.egg(
            SOFT,
            vec3(0.62, 0.36, 0.20),
            b(-2.2, -1.2, -1.6),
            axes(1.9, 1.4, 1.3),
            0.04,
        );
        let pipe_: Vec<Vec3> = (0..=3)
            .map(|k| on(k as f32 / 6.0) + vec3(0.7, -0.6, 1.9))
            .collect();
        c.rod(SOFT, vec3(0.66, 0.60, 0.52), &pipe_, |t| {
            0.42 + 0.03 * (t * 90.0).sin()
        });
        for x in [1.4f32, -0.2] {
            c.rod(
                SOFT,
                vec3(0.66, 0.60, 0.52),
                &[
                    pipe_[3],
                    pipe_[3].lerp(b(2.6, 0.8, x), 0.5) + vec3(0.2, 0.0, 0.8),
                    b(2.6, 0.8, x),
                ],
                |t| 0.32 + 0.025 * (t * 90.0).sin(),
            );
        }
    }
}

/// Colour and lean of the surface: fibres, pores, veins.
pub fn look(kind: u16, c: &Corner) -> (Vec3, f32, f32, Vec3) {
    let n = |p: Vec2| crate::macaw::noise(p);
    match kind {
        BONE => {
            let g = n(vec2(c.uv.x * 14.0, c.uv.y * 0.30)) * 0.5 + 0.5;
            (c.colour * (0.86 + 0.22 * g), 0.48, 0.035, c.n)
        }
        MEAT => {
            // Bundles of fibres run the length of it, pale where they end.
            let f =
                n(vec2(c.uv.x * 34.0, c.uv.y * 0.05)) + 0.5 * n(vec2(c.uv.x * 80.0, c.uv.y * 0.09));
            let lean = Vec3::splat(f * 0.11);
            (
                c.colour * (0.95 + 0.30 * f),
                0.40,
                0.040,
                (c.n + lean).normalize(),
            )
        }
        _ => {
            let g = n(vec2(c.p.y * 0.9, c.p.z * 0.9)) + 0.5 * n(vec2(c.p.y * 2.3, c.p.x * 2.3));
            (
                c.colour * (0.95 + 0.14 * g),
                0.26,
                0.045,
                (c.n + Vec3::splat(0.04 * g)).normalize(),
            )
        }
    }
}
