// SPDX-License-Identifier: MPL-2.0
pub(crate) use crate::geometry::*;
use crate::{
    game::{Game, Kit, RANGE, xyz},
    mesh,
};
use bevy_math::{Quat, Vec3, vec2, vec3};
use foreplay_player::showcase::api::{Item, Shape};
use std::f32::consts::{PI, TAU};

const PAPER: u32 = 0xfff3d8;
const BLUE: u32 = 0x00b8f5;
const CORAL: u32 = 0xff5438;
const INK: u32 = 0x15283e;
const COLORS: [u32; 2] = [BLUE, CORAL];
fn dir(a: f32) -> Vec3 {
    vec3(a.cos(), 0., a.sin())
}
fn box_y(b: &mut Batch, p: Vec3, size: Vec3, a: f32, c: u32) {
    item(
        b,
        Item::new(Shape::Box, p, size, c).rotated(Quat::from_rotation_y(a)),
    );
}
fn arc(b: &mut Batch, p: Vec3, r: f32, w: f32, count: usize, c: u32) {
    for i in 0..count {
        let a = TAU * (i as f32 / 64. - 0.25);
        box_y(b, p + r * dir(a), vec3(w, 0.012, r * 0.096), -a, c)
    }
}
fn palm(b: &mut Batch, p: Vec3, h: f32, seed_angle: f32) {
    let end = p + h * Vec3::Y + dir(seed_angle) * 0.57;
    beam(b, p, end, 0.23, WOOD);
    for i in 0..10 {
        let a = end + dir(seed_angle + i as f32 * 2.4) * (1.08 + seed(i + 1) * 0.64);
        let up = end.lerp(a, 0.58) + Vec3::Y * (0.29 + seed(i * 51) * 0.73);
        let side = (end - a).cross(Vec3::Y).normalize() * 0.28;
        let tip = a - Vec3::Y * seed(i * 31) * 0.69;
        let tone = [0x4ca565, 0x93c945, 0x418453, 0x1d8666][i as usize % 4] | 0x0b000000;
        for s in [-1., 1.] {
            face(b, [end, up + s * side, up + Vec3::Y * 0.12], tone);
            face(b, [tip, up + Vec3::Y * 0.12, up + s * side], tone);
        }
    }
}
fn hotel(b: &mut Batch, p: Vec3, yaw: f32, i: u32) {
    let h = 3 + (i % 5);
    let top = 2.65 * h as f32;
    let wall = [CREAM, 0xf2bd8c, 0x6dbbb9, 0xffd3b5, 0xd98565][i as usize % 5];
    let at = |x, y, z| p + Quat::from_rotation_y(yaw) * vec3(x, y, z);
    let mut cube = |x, y, z, sx, sy, sz, c| box_y(b, at(x, y, z), vec3(sx, sy, sz), yaw, c);
    cube(0., top / 2., 0., 6.44, top, 5.2, wall | 0x07000000);
    cube(0., top, 0., 6.8, 0.42, 5.6, PAPER);
    cube(0., top + 0.35, 0., 6.54, 0.43, 5.28, TILE);
    cube(1.5, top + 0.89, 0., 1.68, 0.94, 1.4, 0xd3d9d4);
    for j in 0..h {
        let y = j as f32 * 2.65 + 1.35;
        for x in [-2.04, 0., 2.04] {
            cube(x, y, 2.64, 1.41, 1.94, 0.22, PAPER);
            cube(
                x,
                y,
                2.79,
                1.19,
                1.75,
                0.08,
                if seed(301 * i + j) > 0.81 {
                    0x09fdc95b
                } else {
                    0x0a225471
                },
            );
            cube(x, y, 2.86, 0.062, 1.72, 0.07, PAPER);
            if j > 0 && (j + i) % 2 == 0 {
                cube(x, y - 0.93, 3., 1.82, 0.17, 0.86, PAPER);
                cube(x, y - 0.32, 3.45, 1.8, 0.07, 0.07, INK);
                for k in -3..=3 {
                    cube(x + 0.268 * k as f32, y - 0.63, 3.45, 0.04, 0.69, 0.04, INK);
                }
            }
        }
        cube(0., y + 1.12, 2.68, 6.5, 0.13, 0.26, PAPER);
    }
    for j in 0..21 {
        cube(
            (j as f32 - 10.) * 0.304,
            2.58,
            3.21,
            0.31,
            0.28,
            1.32,
            if j % 2 == 0 {
                PAPER
            } else if i % 2 == 0 {
                CORAL
            } else {
                TEAL
            },
        );
    }
}
fn tower(b: &mut Batch, p: Vec3) {
    orb(b, p, vec3(10., 4.1, 8.), 0x72665a);
    for i in 0..6 {
        let r = 2.24 - i as f32 * 0.143;
        let color = if i % 2 == 0 { PAPER } else { CORAL };
        for j in 0..12 {
            let a = TAU * j as f32 / 12.;
            box_y(
                b,
                p + dir(a) * r + Vec3::Y * (1.2 + i as f32 * 2.38),
                vec3(0.64, 2.4, r * 0.63),
                -a,
                color,
            );
        }
        block(
            b,
            p + vec3(0., 1.2 + i as f32 * 2.38, r + 0.4),
            vec3(0.55, 1.16, 0.21),
            INK,
        );
    }
    block(b, p + 14.43 * Vec3::Y, vec3(4.9, 0.42, 4.9), TEAL);
    block(b, p + 15.69 * Vec3::Y, vec3(2.8, 2.26, 2.8), 0x04ffca58);
    for s in [-1., 1.] {
        for t in [-1., 1.] {
            block(
                b,
                p + vec3(1.4 * s, 15.63, 1.4 * t),
                vec3(0.18, 2.32, 0.18),
                INK,
            );
        }
    }
    for i in 0..5 {
        let r = 4.53 - i as f32 * 0.8;
        block(
            b,
            p + Vec3::Y * (16.97 + i as f32 * 0.36),
            vec3(r, 0.4, r),
            TILE,
        );
    }
}
pub(crate) fn base(k: &Kit) -> Batch {
    let mut b = Vec::new();
    block(&mut b, Vec3::ZERO, Vec3::splat(222.), 0x0c5295bd);
    block(
        &mut b,
        vec3(0., -1.61, 0.),
        vec3(270., 0.28, 270.),
        0x0222849d,
    );
    block(&mut b, vec3(0., -1., 0.), vec3(47., 1.69, 42.), 0x08304e59);
    block(&mut b, vec3(0., -0.16, 0.), vec3(46., 0.27, 41.), 0x334851);
    block(
        &mut b,
        vec3(0., -0.084, 0.),
        vec3(39.6, 0.15, 34.2),
        0xdbaf79,
    );
    block(
        &mut b,
        vec3(0., -0.046, 0.),
        vec3(34.5, 0.092, 29.6),
        0x01edc996,
    );
    for z in [-1., 1.] {
        block(
            &mut b,
            vec3(0., 0.02, 14.7 * z),
            vec3(34.61, 0.16, 0.35),
            PAPER,
        );
        block(
            &mut b,
            vec3(0., 0.019, 13.72 * z),
            vec3(33., 0.025, 0.178),
            TEAL,
        );
        block(
            &mut b,
            vec3(0., 0.63, 14.72 * z),
            vec3(34.6, 0.12, 0.15),
            TEAL,
        );
        for i in -8..=8 {
            block(
                &mut b,
                vec3(2.13 * i as f32, 0.32, z * 14.72),
                vec3(0.145, 0.95, 0.145),
                INK,
            );
            block(
                &mut b,
                vec3(2.13 * i as f32, -0.016, z * 18.62),
                vec3(1.24, 0.013, 0.085),
                PAPER,
            );
        }
    }
    for x in [-1., 1.] {
        block(
            &mut b,
            vec3(17.13 * x, 0., 0.),
            vec3(0.3, 0.29, 29.32),
            PAPER,
        );
        block(
            &mut b,
            vec3(17.13 * x, 0.69, 0.),
            vec3(0.17, 0.12, 29.36),
            TEAL,
        );
        for i in -6..=6 {
            block(
                &mut b,
                vec3(x * 17.13, 0.4, i as f32 * 2.4),
                vec3(0.17, 0.95, 0.19),
                INK,
            );
            block(
                &mut b,
                vec3(x * 21.1, -0.016, i as f32 * 2.4),
                vec3(0.085, 0.013, 1.33),
                PAPER,
            );
        }
        for j in 0..6 {
            hotel(
                &mut b,
                vec3(x * 26.6, -0.4, -17. + 6.94 * j as f32),
                -x * PI * 0.5,
                j + if x < 0. { 3 } else { 0 },
            );
            palm(
                &mut b,
                vec3(x * 17.55, 0., -13. + j as f32 * 5.32),
                4.5 + seed(j * 7) * 2.,
                j as f32 * 2.,
            );
        }
    }
    for i in 0..7 {
        hotel(&mut b, vec3(-21. + 7. * i as f32, -0.1, 25.), PI, i + 4);
    }
    for i in 0..21 {
        let x = (i as f32 - 10.) * 5.9;
        orb(
            &mut b,
            vec3(x, -2.6, -72. - seed(i * 5) * 17.),
            vec3(22., 11. + seed(i * 31) * 21., 28.),
            0x477778,
        );
    }
    tower(&mut b, vec3(11., -1., -30.));
    for i in 0..9 {
        let p = vec3(-21. + 4.05 * i as f32, -1.48, -32. - seed(i * 3) * 13.);
        let h = 4.5 + seed(i) * 5.;
        orb(&mut b, p, vec3(5.42, 1.37, 1.59), 0x71442a);
        beam(&mut b, p, p + h * Vec3::Y, 0.108, WOOD);
        face(
            &mut b,
            [
                p + 0.91 * Vec3::Y,
                p + h * Vec3::Y,
                p + vec3(2.13, 1.22, 0.),
            ],
            if i % 2 == 0 { PAPER } else { TILE },
        );
    }
    // Curved ropes and pennants delineate the harborside finish.
    for span in 0..4 {
        let origin = -15.28 + 7.64 * span as f32;
        let at = |x: f32| vec3(origin + 7.64 * x, 7.6 - 4.1 * x * (1. - x), -14.85);
        for j in 0..13 {
            let u = j as f32 / 13.;
            beam(&mut b, at(u), at(u + 1. / 13.), 0.035, INK);
            let a = at(u + 0.038);
            face(
                &mut b,
                [a - Vec3::X * 0.22, a + Vec3::X * 0.22, a - Vec3::Y * 0.53],
                [BLUE, PAPER, CORAL, GOLD][j % 4],
            );
        }
    }
    for i in -4i32..=4 {
        let a = vec3(3.82 * i as f32, 0., -14.7);
        let btm = if i % 2 == 0 { 9.1 } else { 7.37 };
        if i == 0 {
            continue;
        }
        beam(&mut b, a, a + Vec3::Y * btm, 0.096, INK);
        for j in 0..5 {
            let side = i.signum() as f32;
            block(
                &mut b,
                a + vec3(side * 0.55, btm - 0.35 - j as f32 * 0.635, 0.),
                vec3(1.07, 0.64, 0.07),
                if j == 2 {
                    PAPER
                } else if i < 0 {
                    BLUE
                } else {
                    CORAL
                },
            );
        }
    }
    for wall in &k.walls {
        let p = wall.p;
        let size = wall.half * 2.;
        block(&mut b, p, size, if size.y > 2. { TEAL } else { OAK });
        for y in [-1., 1.] {
            block(
                &mut b,
                p + y * Vec3::Y * (wall.half.y - 0.107),
                size * vec3(1.027, 0., 1.034) + Vec3::Y * 0.21,
                PAPER,
            );
        }
        if size.y > 2. {
            for i in -3..=3 {
                block(
                    &mut b,
                    p + vec3(i as f32 * 0.31, 1.31, 0.),
                    vec3(0.314, 0.44, size.z + 0.42),
                    if i % 2 == 0 { CORAL } else { PAPER },
                );
            }
            block(
                &mut b,
                p + Vec3::Z * (wall.half.z + 0.014),
                vec3(1.72, 1.31, 0.06),
                0x0a256479,
            );
            for side in [-1., 1.] {
                block(
                    &mut b,
                    p + vec3(side * 0.92, 0., 1.57),
                    vec3(0.11, 2.22, 0.11),
                    CREAM,
                );
                block(
                    &mut b,
                    p + vec3(0., 0.74, side * 1.57),
                    vec3(2.17, 0.11, 0.11),
                    CREAM,
                );
                block(
                    &mut b,
                    p + vec3(0., -0.72, side * 1.61),
                    vec3(2.18, 0.12, 0.42),
                    WOOD,
                );
                for j in 0..9 {
                    let q = p + vec3(j as f32 * 0.211 - 0.85, -0.51, side * 1.65);
                    block(
                        &mut b,
                        q,
                        vec3(0.146, 0.31, 0.15),
                        [CORAL, GOLD, TEAL][j % 3],
                    );
                    block(&mut b, q + Vec3::Y * 0.17, vec3(0.154, 0.03, 0.166), PAPER);
                    block(
                        &mut b,
                        q + vec3(0.015, 0.23, 0.),
                        vec3(0.018, 0.13, 0.019),
                        CORAL,
                    );
                }
                for i in 0..8 {
                    let x = p + vec3(0., 0.82, 0.) + dir(PI * i as f32 * 0.25) * 0.39;
                    beam(&mut b, x, x + dir(PI * i as f32 * 0.25) * 0.14, 0.05, GOLD);
                }
                block(
                    &mut b,
                    p + vec3(side * 1.12, -0.085, 0.),
                    vec3(0.08, 1.12, 2.22),
                    0x0a256479,
                );
                block(
                    &mut b,
                    p + vec3(side * 1.2, -0.72, 0.),
                    vec3(0.37, 0.15, 2.62),
                    WOOD,
                );
            }
            block(&mut b, p + Vec3::Y * 1.78, vec3(2.47, 0.18, 3.23), GOLD);
            for j in 0..7 {
                let s = if p.x < 0. { BLUE } else { CORAL };
                block(
                    &mut b,
                    p + vec3(0., 1.36, j as f32 * 0.46 - 1.38),
                    vec3(2.47, 0.40, 0.46),
                    if j % 2 == 0 { s } else { PAPER },
                );
            }
            for j in 0..4 {
                block(
                    &mut b,
                    p + vec3(0., -1.36 + j as f32 * 0.097, 1.52),
                    vec3(2.04, 0.052, 0.08),
                    OAK,
                );
            }
            let side = p.x.signum();
            beam(&mut b, p + Vec3::Y * 1.65, p + Vec3::Y * 3.15, 0.072, INK);
            face(
                &mut b,
                [
                    p + Vec3::Y * 3.1,
                    p + Vec3::Y * 2.46,
                    p + vec3(side * 1.21, 2.77, 0.),
                ],
                if side < 0. { BLUE } else { CORAL },
            );
        } else {
            for s in [-1., 1.] {
                for i in 0..7 {
                    let x = p + vec3((i as f32 - 3.) * size.x * 0.135, 0., s * wall.half.z);
                    block(&mut b, x, vec3(0.025, size.y - 0.31, 0.044), WOOD);
                }
                if size.y > 1. {
                    for i in 0..16 {
                        let a = p + vec3((i as f32 - 7.5) * 0.135, 0.33, s * (wall.half.z + 0.12));
                        orb(&mut b, a, vec3(0.28, 0.29, 0.26), 0x619723);
                        orb(
                            &mut b,
                            a + Vec3::Y * 0.136,
                            Vec3::splat(0.142),
                            [GOLD, PAPER, CORAL][i % 3],
                        );
                    }
                    block(
                        &mut b,
                        p + vec3(0., 0.19, s * (wall.half.z + 0.11)),
                        vec3(2.22, 0.17, 0.26),
                        TEAL,
                    );
                }
            }
            for i in 0..10 {
                block(
                    &mut b,
                    p + vec3((i as f32 - 4.5) * size.x * 0.099, wall.half.y, 0.),
                    vec3(0.092 * size.x, 0.046, size.z),
                    if i % 2 == 0 { OAK } else { WOOD },
                );
            }
        }
    }
    for &point in &k.points {
        let p = xyz(point, 0.015);
        arc(&mut b, p, RANGE + 0.22, 0.32, 64, INK);
        arc(&mut b, p, RANGE + 0.46, 0.12, 64, PAPER);
        for i in 0..8 {
            let a = i as f32 * TAU / 8.;
            let tangent = dir(a + PI * 0.5);
            face(
                &mut b,
                [p + dir(a) * 1.38, p + tangent * 0.19, p - tangent * 0.19],
                0xfff1c7,
            );
        }
    }
    for i in -1i32..=1 {
        let end = xyz(k.points[(i + 1) as usize], 0.018);
        let start = xyz(k.start, 0.018);
        let f = (end - start).normalize();
        let side = f.cross(Vec3::Y);
        for j in 1..9 {
            let at = start.lerp(end, 0.101 * j as f32);
            for s in [-1., 1.] {
                let foot = at + side * s * 0.41;
                if !k.walls.iter().any(|w| {
                    (w.p.x - at.x).abs() < w.half.x + 0.53 && (w.p.z - at.z).abs() < w.half.z + 0.53
                }) {
                    let c = if i == 0 { PAPER } else { TEAL };
                    let a = foot + Vec3::Y * 0.013;
                    let head = at + Vec3::Y * 0.013 + f * 0.31;
                    let c = c | 0x04000000;
                    face(&mut b, [a, head, head - f * 0.14], c);
                    face(&mut b, [a, head - f * 0.14, a - f * 0.14], c);
                }
            }
        }
    }
    b
}
pub(crate) fn details(_: &Kit) -> Batch {
    let mut b = Vec::new();
    for i in 0..2600 {
        let s = if i % 2 == 0 { 1. } else { -1. };
        let a = vec3(
            s * (16.97 + 0.63 * seed(17 * i)),
            0.,
            -14. + 28. * seed(i + 17),
        );
        face(
            &mut b,
            [
                a + Vec3::X * 0.062,
                a - Vec3::X * 0.062,
                a + vec3(seed(i * 3) * 0.14, 0.14 + seed(i * 7) * 0.41, 0.),
            ],
            0x0b66bb5e,
        );
    }
    for j in 0..24 {
        let x = -16.2 + 1.4 * j as f32;
        for side in [-1., 1.] {
            let a = vec3(x, -0.04, side * 17.4);
            block(&mut b, a, vec3(1.25, 0.16, 0.42), 0x756049);
            for i in 0..13 {
                let p = a + vec3((i as f32 - 6.) * 0.096, 0.23, 0.09 * seed(i * 23 + j));
                orb(
                    &mut b,
                    p,
                    vec3(0.36, 0.33, 0.41),
                    [0x237f55, 0x4f9337, 0x77a23b][i as usize % 3],
                );
                orb(
                    &mut b,
                    p + Vec3::Y * 0.176,
                    Vec3::splat(0.13),
                    [0xffda63, 0xf88d41, 0xf36c66][(j + i) as usize % 3],
                );
            }
        }
    }
    for i in 0..84 {
        let x = vec2(seed(i * 47) * 32. - 16., seed(i * 31) * 27. - 14.);
        for j in 0..5 {
            let a = xyz(x, 0.011) + dir(j as f32 * 2.32) * 0.38;
            face(
                &mut b,
                [
                    a,
                    a + dir(i as f32) * 0.135,
                    a + dir(j as f32 + 0.31) * 0.115,
                ],
                [0xb2782c, 0xc6a74b, 0xcb8d4d][j % 3],
            );
        }
    }
    b
}
pub(crate) fn animate(g: &Game, b: &mut Batch) {
    let t = g.ticks as f32 / 60.;
    for (i, point) in g.round.points().iter().enumerate() {
        let p = xyz(g.k.points[i], 0.043);
        let tone = if point.contested {
            GOLD
        } else {
            point.owner.map_or(PAPER, |id| COLORS[id as usize])
        } | 0x04000000;
        arc(b, p, RANGE, 0.19, 64, tone);
        if let Some(id) = point.contender {
            arc(
                b,
                p,
                RANGE - 0.37,
                0.16,
                64 * point.elapsed as usize / g.k.profile.rules().capture_ticks as usize,
                COLORS[id as usize] | 0x04000000,
            );
        }
        for n in 0..12 {
            let a = n as f32 * TAU / 12. + 0.44 * t;
            block(
                b,
                p + dir(a) * RANGE + Vec3::Y * (0.21 + 0.14 * (t * 2. + a * 3.).sin()),
                Vec3::splat(0.077),
                tone,
            );
        }
        if p.distance_squared(xyz(g.pos, 0.)) > 9.5 {
            item(
                b,
                Item::new(
                    Shape::Crystal,
                    p + Vec3::Y * (2.67 + (t * 2.).sin() * 0.17),
                    vec3(0.54, 0.86, 0.54),
                    tone,
                )
                .rotated(Quat::from_rotation_y(t)),
            );
        }
    }
    for (i, a) in g.bots.iter().enumerate() {
        if i == 0 && g.arm < 0.34 {
            continue;
        }
        let h = if a.crouched { 1.22 } else { 1.8 };
        let p = xyz(a.p, a.y);
        let item = Item::new(
            Shape::Hero,
            p + Vec3::Y * (h * 0.5),
            vec3(0.85, h, 0.65),
            COLORS[a.team],
        )
        .rotated(Quat::from_rotation_y(a.yaw));
        mesh::emit(&item, t + i as f32, (a.pace * 0.32).min(1.), |p, c| {
            face(b, p, c | 0x05000000)
        });
        if i > 0 {
            orb(
                b,
                p + Vec3::Y * (h + 0.31),
                Vec3::splat(0.22),
                COLORS[a.team] | 0x04000000,
            );
        }
        if a.pace > 8. {
            for j in 0..6 {
                let q = p + item.rotation
                    * vec3((j as f32 - 3.) * 0.18, 0.31 + seed(7 * j) * 0.88, 0.12);
                beam(
                    b,
                    q,
                    q + item.rotation * Vec3::Z * (0.4 + seed(j) * 0.8),
                    0.034,
                    0x04fff4bc,
                );
            }
        }
    }
    for a in &g.cars {
        let Some(p) = g.k.traffic.pose(a) else {
            continue;
        };
        let (shape, sz) = if a.lane == 1 {
            (Shape::Car, vec3(1.83, 1.27, 3.94))
        } else {
            (Shape::Hero, vec3(0.82, 1.74, 0.6))
        };
        let item = Item::new(
            shape,
            p.position + sz.y * 0.5 * Vec3::Y,
            sz,
            [CORAL, GOLD, BLUE, TEAL, PAPER, 0x8669bb][a.id as usize % 6],
        )
        .rotated(Quat::from_rotation_y((-p.forward.x).atan2(-p.forward.z)));
        mesh::emit(&item, t + a.id as f32, 1., |v, c| {
            face(
                b,
                v,
                if a.lane == 2 && c == CORAL {
                    0x655889
                } else {
                    c
                },
            )
        });
    }
}
