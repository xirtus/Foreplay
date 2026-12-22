// SPDX-License-Identifier: MPL-2.0
use crate::{Game, Kit, mesh};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_player::showcase::api::{Item, Shape};
use std::f32::consts::{PI, TAU};

pub(crate) use crate::geometry::*;
pub fn ground(p: Vec2) -> Vec3 {
    let (x, z) = (p.x, p.y);
    let edge = ((x.abs() - 1.45) * 1.5).clamp(0., 1.);
    let y = 0.07
        + edge * (0.12 * (x * 0.58 + z * 0.51).sin() + 0.09 * (x * 0.8 - z * 0.46).cos())
        + ((x.abs() - 12.).max(-z - 9.).max(0.) * 0.22).powf(1.43);
    vec3(x, y, z)
}
fn bank(p: Vec2) -> Vec3 {
    let mut q = ground(p);
    q.y -= ((1.75 - p.x.abs()) * 3.).clamp(0., 1.) * 0.9;
    q
}
fn house(b: &mut Batch, p: Vec3, h: f32, tile: u32) {
    let p = p - Vec3::Y * 0.35;
    block(b, p + 0.5 * h * Vec3::Y, vec3(3.8, h, 4.), CREAM);
    block(b, p + 0.37 * Vec3::Y, vec3(4., 0.74, 4.14), 0x867167);
    for s in [-1., 1.] {
        for z in [-2., 0., 2.] {
            block(b, p + vec3(s * 1.9, h * 0.5, z), vec3(0.18, h, 0.18), WOOD);
        }
        for y in [0.8, 2.53, h] {
            block(b, p + vec3(0., y, 0.), vec3(4.04, 0.15, 4.18), WOOD);
        }
        let roof = p + Vec3::Y * h;
        face(
            b,
            [
                roof + vec3(-2., 0., 2. * s),
                roof + vec3(2., 0., 2. * s),
                roof + vec3(0., 1.85, 2. * s),
            ],
            CREAM,
        );
        for i in 0..10 {
            let a = 0.13 + i as f32 * 0.239;
            item(
                b,
                Item::new(
                    Shape::Box,
                    roof + vec3(s * a, 2. - 0.815 * a, 0.),
                    vec3(0.415, 0.15, 4.94),
                    0x0a000000 | if i % 2 == 0 { tile } else { tile + 0x060402 },
                )
                .rotated(Quat::from_rotation_z(-s * 0.60)),
            );
        }
        beam(
            b,
            roof + vec3(0., 2.02, 2.48),
            roof + vec3(2.4 * s, 0.02, 2.48),
            0.16,
            WOOD,
        );
        for y in [1.68, h - 0.83] {
            let w = p + vec3(1.22 * s, y, 2.08);
            block(b, w, vec3(0.79, 1.08, 0.12), WOOD);
            block(b, w + 0.08 * Vec3::Z, vec3(0.57, 0.86, 0.05), 0xffc057);
            block(b, w + 0.114 * Vec3::Z, vec3(0.068, 0.88, 0.05), WOOD);
            block(b, w + 0.12 * Vec3::Z, vec3(0.77, 0.07, 0.05), WOOD);
            for k in [-1., 1.] {
                block(b, w + vec3(0.51 * k, 0., 0.), vec3(0.21, 1., 0.095), TEAL);
            }
            block(b, w + vec3(0., -0.49, 0.18), vec3(0.91, 0.19, 0.34), OAK);
            for k in 0..7 {
                orb(
                    b,
                    w + vec3(-0.32 + k as f32 * 0.11, -0.34, 0.23),
                    Vec3::splat(0.16),
                    [0xe84832, 0xfc9b2e, 0x70972b][k % 3],
                );
            }
        }
    }
    block(b, p + vec3(0., h + 2.04, 0.), vec3(0.23, 0.19, 5.12), WOOD);
    block(
        b,
        p + vec3(-1., h + 1.66, -0.66),
        vec3(0.66, 2.27, 0.73),
        0x934636,
    );
    block(
        b,
        p + vec3(-1., h + 2.77, -0.66),
        vec3(0.86, 0.24, 0.93),
        CREAM,
    );
    block(b, p + vec3(0., 1.39, 2.11), vec3(1.09, 2.17, 0.17), WOOD);
    for i in -2..=2 {
        block(
            b,
            p + vec3(0.185 * i as f32, 1.36, 2.22),
            vec3(0.17, 1.98, 0.1),
            TEAL,
        )
    }
    for i in -4..=4 {
        item(
            b,
            Item::new(
                Shape::Box,
                p + vec3(i as f32 * 0.23, 2.53, 2.53),
                vec3(0.23, 0.12, 1.18),
                if i % 2 == 0 { TILE } else { CREAM },
            )
            .rotated(Quat::from_rotation_x(0.28)),
        )
    }
    orb(b, p + vec3(0.31, 1.35, 2.32), Vec3::splat(0.153), GOLD);
}
fn apple(b: &mut Batch, t: Vec3, i: u32) {
    beam(b, t - 0.22 * Vec3::Y, t + 2.43 * Vec3::Y, 0.39, WOOD);
    for n in 0..7 {
        let theta = n as f32 * 2.4 + i as f32;
        let a = t + vec3(theta.cos(), 2.42 + 0.86 * seed(i * 61 + n), theta.sin())
            * vec3(0.89, 1., 0.89);
        beam(b, t + Vec3::Y * 1.19, a, 0.159, WOOD);
        orb(
            b,
            a,
            vec3(1.83, 1.52, 1.8),
            [0x6ba332, 0x92bc35, 0x44844a, 0x679230, 0xa6c53a][((i + n) % 5) as usize] | 0x03000000,
        );
        for j in 0..8 {
            let u = j as f32 * 1.96;
            orb(
                b,
                a + vec3(u.cos() * 0.84, seed(j + 9 * n) - 0.43, u.sin() * 0.84),
                vec3(0.55, 0.49, 0.54),
                [0x7faa28, 0x98b32d, 0xadc840][j as usize % 3] | 0x03000000,
            )
        }
    }
}
pub(crate) fn base(k: &Kit) -> Batch {
    let mut b = Vec::new();
    for i in -59..59 {
        for j in -88..38 {
            let p = |a: i32, z: i32| bank(vec2(a as f32 * 0.5, z as f32 * 0.5));
            let (a, c, e, f) = (p(i, j), p(i, j + 1), p(i + 1, j + 1), p(i + 1, j));
            let mat = if a.x.abs() < 1.9 {
                0x866f63
            } else {
                0x0178aa50
            };
            face(&mut b, [a, c, e], mat);
            face(&mut b, [a, e, f], mat);
        }
    }
    block(
        &mut b,
        vec3(0., -0.56, -11.),
        vec3(3.94, 0.1, 65.),
        0x021e9ca8,
    );
    for i in 1..5500 {
        let p = vec2(seed(i * 17) * 37. - 19., seed(i * 17 + 1) * 26. - 15.);
        let a = ground(p);
        if p.x.abs() < 1.9 || is_path(p) {
            continue;
        }
        let h = 0.08 + seed(17 * i + 3) * 0.21;
        for j in 0..3 {
            let v = vec3((j as f32 - 1.) * 0.11, h, 0.08 * seed(i * 31 + j));
            face(
                &mut b,
                [a - Vec3::X * 0.038, a + Vec3::X * 0.038, a + v],
                [0x94b549, 0x599847, 0xb1c949][j as usize],
            );
        }
        if i % 7 == 0 {
            orb(
                &mut b,
                a + Vec3::Y * h,
                vec3(0.124, 0.095, 0.122),
                [0xfbb937, 0xfff4d3, 0xd4719b, 0xafa0fe][(i / 7) as usize % 4],
            );
        }
    }
    // A stone weir breaks the upstream horizon. Water falls into the millrace.
    for i in 0..17 {
        let x = i as f32 * 0.36 - 2.88;
        let h = seed(i * 5) * 0.6 + 0.8 + x.abs() * 0.63;
        orb(
            &mut b,
            vec3(x, h * 0.5 - 0.43, -14.6),
            vec3(1.5, h + 0.49, 1.47),
            0x758173,
        );
    }
    for i in 0..6 {
        block(
            &mut b,
            vec3(i as f32 * 0.28 - 0.7, 0.12, -13.77),
            vec3(0.296, 1.28 + 0.41 * seed(i), 0.24),
            0x021f9faf,
        );
    }
    house(&mut b, ground(k.mill), 4.4, TILE);
    for (i, p) in [
        vec2(5., -4.),
        vec2(10., -7.),
        vec2(-13., -12.),
        vec2(-5., -14.),
        vec2(4., -14.),
        vec2(14., -15.),
    ]
    .into_iter()
    .enumerate()
    {
        house(
            &mut b,
            ground(p),
            3.55 + seed(i as u32) * 1.3,
            if i % 2 == 0 { TEAL } else { TILE },
        );
    }
    for (i, p) in k.trees.iter().enumerate() {
        apple(&mut b, ground(*p), i as u32);
    }
    for i in 1..240 {
        let a = vec2(48. * seed(i * 3) - 24., seed(i * 3 + 1) * 36. - 28.);
        if a.x.abs() < 2.5 || a.x.abs() < 13.95 && a.y > -11.5 {
            continue;
        }
        let h = 3.1 + 4.7 * seed(i * 3 + 2);
        item(
            &mut b,
            Item::new(
                Shape::Tree,
                ground(a) + Vec3::Y * (0.46 * h),
                vec3(h * 0.55, h, h * 0.55),
                [0x266455, 0x39796a, 0x418044, 0xdc8231, 0x608c3c][i as usize % 5],
            ),
        );
    }
    for i in 0..180 {
        let p = vec2(
            (1.52 + seed(i * 3 + 1) * 0.34) * if i % 2 == 0 { 1. } else { -1. },
            seed(3 * i + 2) * 31. - 20.,
        );
        if (p.y - k.bridge.y).abs() > 1.4 {
            orb(
                &mut b,
                ground(p) - Vec3::Y * 0.37,
                vec3(0.65, 0.79, 0.63) * (0.5 + seed(i * 23)),
                [0x776454, 0x967963, 0x648472][i as usize % 3],
            );
        }
    }
    let bridge = ground(k.bridge);
    for i in -10..=10 {
        block(
            &mut b,
            bridge + Vec3::X * (i as f32 * 0.207),
            vec3(0.197, 0.145, 2.92),
            if i % 2 == 0 { 0xc8935a } else { OAK },
        );
    }
    for side in [-1., 1.] {
        let z = bridge + Vec3::Z * (1.33 * side);
        for x in -2..=2 {
            block(
                &mut b,
                z + vec3(x as f32, 0.16, 0.),
                vec3(0.17, 1.55, 0.17),
                WOOD,
            );
            block(
                &mut b,
                z + vec3(x as f32, 0.98, 0.),
                vec3(0.22, 0.12, 0.22),
                GOLD,
            );
        }
        for y in [0.42, 0.82] {
            block(&mut b, z + Vec3::Y * y, vec3(4.52, 0.12, 0.14), OAK);
        }
    }
    for i in 0..17 {
        let p = ground(vec2(-13. + i as f32 * 1.32, 8.6));
        block(&mut b, p + Vec3::Y * 0.42, vec3(0.19, 1.18, 0.19), WOOD);
        for y in [0.32, 0.76] {
            beam(
                &mut b,
                p + Vec3::Y * y,
                ground(vec2(p.x + 1.32, p.z)) + Vec3::Y * y,
                0.115,
                OAK,
            );
        }
    }
    for z in [-0.4, 5.95] {
        let a = ground(vec2(-12., z));
        let end = ground(vec2(if z < 0. { -2.4 } else { -1.88 }, z));
        for p in [a, end] {
            beam(&mut b, p, p + Vec3::Y * 4.82, 0.14, WOOD);
        }
        let point = |x: f32| a.lerp(end, x) + Vec3::Y * (4.76 - 2.3 * x * (1. - x));
        for i in 0..20 {
            let t = i as f32 / 20.;
            beam(&mut b, point(t), point(t + 0.05), 0.027, WOOD);
            let at = point(t + 0.025);
            face(
                &mut b,
                [
                    at - Vec3::X * 0.2,
                    at + Vec3::X * 0.2,
                    at - vec3(0., 0.54, 0.09),
                ],
                [0xf35432, GOLD, 0x29b2ae, CREAM][i % 4],
            );
        }
    }
    b
}
fn is_path(p: Vec2) -> bool {
    (p.y - 3.).abs() < 1.32
        || p.x < -2. && (p.x + 8.).abs() < 1.45
        || (p.y - 5.85).abs() < 1.1 && p.x < -3.
}
pub(crate) fn animate(g: &Game, b: &mut Batch) {
    river_lights(g, b, g.ticks as f32 / 60.);
    let t = g.ticks as f32 / 60.;
    let center = ground(g.k.mill) + vec3(2.82, 1.02, 0.15);
    for i in 0..18 {
        let rot = Quat::from_rotation_x(t * 0.42 + i as f32 * (TAU / 18.));
        let p = center + rot * Vec3::Y * 1.62;
        item(
            b,
            Item::new(Shape::Box, p, vec3(1.28, 0.43, 0.135), OAK).rotated(rot),
        );
        for s in [-0.49, 0.49] {
            let edge = p + Vec3::X * s;
            beam(
                b,
                edge,
                center + Vec3::X * s + rot * Quat::from_rotation_x(TAU / 18.) * Vec3::Y * 1.62,
                0.14,
                WOOD,
            );
            if i % 3 == 0 {
                beam(b, edge, center + Vec3::X * s, 0.14, WOOD)
            }
        }
    }
    block(b, center, vec3(2., 0.34, 0.34), GOLD);
    for i in 1..28 {
        let a = (t * 0.65 + seed(3 * i)).fract();
        orb(
            b,
            center
                + vec3(
                    seed(i * 13) - 0.5,
                    -1.47 + 0.29 * (a * PI).sin(),
                    0.72 + a * 1.23,
                ),
            vec3(0.14, 0.11, 0.2) * (1. - a),
            0x04ccfffb,
        );
    }
    for i in 0..14 {
        let a = (t * 0.117 + i as f32 / 14.).fract();
        orb(
            b,
            ground(g.k.mill) + vec3(-1. - 2.55 * a, 6.8 + 4.9 * a, -0.7 + a.sin()),
            Vec3::splat(0.24 + 0.41 * (PI * a).sin() - 0.21 * a),
            0xfff0db,
        );
    }
    for (i, (id, a, tree)) in g.k.fruit.iter().enumerate() {
        if g.story.remaining(*id).is_some() {
            continue;
        }
        let p = ground(*a)
            + Vec3::Y
                * if tree.is_some() {
                    1.35 + seed(i as u32 * 37) * 0.71
                } else {
                    0.17
                };
        if let Some(j) = tree {
            let trunk = ground(g.k.trees[*j]);
            let twig = p.lerp(trunk + 2.62 * Vec3::Y, 0.22) + 0.3 * Vec3::Y;
            beam(b, trunk + 1.93 * Vec3::Y, twig, 0.047, WOOD);
            beam(b, twig, p, 0.023, WOOD);
            orb(b, twig, vec3(0.43, 0.195, 0.31), 0x66982d);
        }
        orb(b, p, vec3(0.266, 0.27, 0.266), 0x04e32819);
        orb(
            b,
            p + vec3(0.047, 0.145, 0.),
            vec3(0.17, 0.057, 0.08),
            0x97cd44,
        );
    }
    for (i, (a, color, yaw, moving)) in [
        (g.pos, 0x1a8fca, g.facing, g.moving),
        (g.k.people[0].1, 0xe2653d, PI, false),
        (g.k.people[1].1, 0x346967, PI, false),
        (g.friend, 0xe2a742, g.friend_facing, g.walking),
    ]
    .into_iter()
    .enumerate()
    {
        let p = ground(a) + Vec3::Y * if a.x.abs() < 2.1 { 0.08 } else { 0. };
        let body = Item::new(Shape::Hero, p + Vec3::Y * 0.9, vec3(0.85, 1.8, 0.65), color)
            .rotated(Quat::from_rotation_y(yaw));
        mesh::emit(&body, t + i as f32, f32::from(moving), |p, c| {
            face(b, p, c | 0x05000000)
        });
        if i > 0 {
            orb(b, p + 1.76 * Vec3::Y, vec3(0.76, 0.094, 0.71), 0xf1bf65);
            orb(b, p + 1.83 * Vec3::Y, vec3(0.53, 0.31, 0.51), color);
        }
    }
    if !g.complete() {
        let p = ground(g.marker());
        for i in 0..24 {
            let a = t * 0.65 + i as f32 * TAU / 24.;
            let p = p + vec3(a.cos() * 0.84, 0.13, a.sin() * 0.84);
            item(
                b,
                Item::new(Shape::Box, p, vec3(0.074, 0.036, 0.17), 0x04ffcb3a)
                    .rotated(Quat::from_rotation_y(-a)),
            );
        }
    }
    for i in 1..126 {
        let f = i as f32;
        let p = vec3(
            21. * seed(i * 3) - 13. + (f + t).sin(),
            0.45 + 3. * seed(i * 3 + 1) + 0.43 * (0.7 * t + f).cos(),
            17. * seed(i * 3 + 2) - 10.,
        );
        let s = 0.026 + (t + f * 2.).sin().abs() * 0.025;
        face(
            b,
            [p + Vec3::X * s, p - Vec3::X * s, p + Vec3::Y * s],
            0x04fff194,
        );
    }
}

// Additional opaque leaf sprays and meadow blades. Keep this upload separate
// from the shared geometry so switching back never rebuilds the village.
pub(crate) fn details(k: &Kit) -> Batch {
    let mut b = Batch::new();
    for i in 1..19000 {
        let p = vec2(25. * seed(7 * i) - 14., 21. * seed(7 * i + 1) - 12.);
        if p.x.abs() < 1.8 || is_path(p) {
            continue;
        }
        let base = ground(p) - Vec3::Y * 0.04;
        let angle = seed(i * 17) * TAU;
        let v = vec3(angle.cos(), 0., angle.sin());
        let width = 0.022 + seed(i * 13) * 0.02;
        let h = 0.11 + 0.19 * seed(i * 31) + 0.065 * (p.x * 4. + p.y * 2.7).cos();
        let tone = 0x0b000000 | [0x9eb83f, 0xa2ac36, 0x668939, 0x80a743, 0x549645][i as usize % 5];
        for n in -1..=1 {
            let blade = Vec3::Y * h + v * n as f32 * h * 0.56;
            face(
                &mut b,
                [base - v * width, base + v * width, base + blade],
                tone,
            );
        }
        if i % 12 == 0 {
            let tip = base + Vec3::Y * h;
            face(
                &mut b,
                [tip - v * 0.031, tip + v * 0.031, tip + Vec3::Y * 0.17],
                0x0bf5ce63,
            );
        }
    }
    for (j, pos) in k.trees.iter().enumerate() {
        let tree = ground(*pos);
        for i in 1..850 {
            let theta = seed(i * 5 + 7 * j as u32) * TAU;
            let radial = vec3(theta.cos(), 0., theta.sin());
            let side = radial.cross(Vec3::Y);
            let v = seed(i * 7) * PI;
            let origin = tree
                + radial * (1.74 * v.sin() + seed(i * 11) * 0.24)
                + Vec3::Y * (2.92 + v.cos() * 0.95);
            for k in -1..=1 {
                let edge = origin
                    + radial * 0.22
                    + side * (0.115 * k as f32)
                    + Vec3::Y * (seed(i * 41) * 0.24 - 0.14);
                let color =
                    0x0b000000 | [0xb0ca2d, 0x65952b, 0x609842, 0x83b338, 0xd8cd38][i as usize % 5];
                let half = origin.lerp(edge, 0.48) + Vec3::Y * 0.032;
                face(&mut b, [origin, half - side * 0.062, edge], color);
                face(&mut b, [origin, edge, half + side * 0.062], color);
            }
        }
    }
    b
}

// Hand-made paper lamps around the ferry, with brass hoops and paper petals.
// Only the epilogue instantiates the three hanging lanterns.
fn river_lights(g: &Game, b: &mut Batch, t: f32) {
    use crate::river::{HANDS, STATIONS};
    let r = &g.river;
    let colors = [0x0c53ffcd, 0x0cacbcff];
    let gold = 0x0cffda60;
    let center = ground(g.pos);
    let mut destination = None;
    if g.complete() {
        for (i, anchor) in STATIONS.into_iter().enumerate() {
            let lit = i < r.stage;
            let here = i == r.stage;
            let base = ground(anchor) + vec3(0., 0., -1.04);
            let lamp = base + vec3(0., 1.47 + 0.07 * (t * 1.7 + i as f32).sin(), 0.);
            if (r.flash > 0 && r.notes == 0 && i + 1 == r.stage)
                || (here && (r.flash == 0 || r.notes > 0))
            {
                destination = Some(lamp)
            }
            let shade = if lit {
                gold
            } else if here {
                0x0473f7dd
            } else {
                0x9e8470
            };
            for side in [-1., 1.] {
                let edge = base + vec3(side * 0.43, 0., 0.);
                beam(b, edge, edge + 2.08 * Vec3::Y, 0.075, WOOD);
                block(b, edge + 0.16 * Vec3::Y, vec3(0.19, 0.32, 0.19), OAK);
                block(b, edge + 1.90 * Vec3::Y, vec3(0.11, 0.085, 0.11), GOLD);
                let a = base + 2.03 * Vec3::Y + side * 0.63 * Vec3::X;
                beam(b, base + 1.95 * Vec3::Y, a, 0.085, WOOD);
                beam(b, edge + 1.6 * Vec3::Y, a, 0.048, OAK);
                block(
                    b,
                    lamp + side * 0.29 * Vec3::Y,
                    vec3(0.28, 0.07, 0.28),
                    GOLD,
                );
            }
            beam(b, base + 1.95 * Vec3::Y, lamp, 0.026, OAK);
            for j in 0..8 {
                let dir = |n: f32| {
                    let a = n * PI / 4.;
                    vec3(a.cos(), 0., a.sin())
                };
                let x = dir(j as f32);
                let y = dir(j as f32 + 1.);
                for side in [-1., 1.] {
                    let cap = lamp + side * Vec3::Y * 0.27;
                    let l = cap + 0.13 * x;
                    let h = cap + 0.13 * y;
                    let a = lamp + 0.25 * x;
                    let d = lamp + 0.25 * y;
                    face(b, [a, d, h], shade);
                    face(b, [l, a, h], shade);
                    beam(b, l, a, 0.014, OAK);
                }
            }
            if here || lit {
                let o = ground(anchor) + 0.08 * Vec3::Y;
                for j in 0..24 {
                    let a = t * 0.4 + TAU * j as f32 / 24.;
                    let c = if !here || j < r.notes * 8 {
                        gold
                    } else {
                        colors[0]
                    };
                    let p = o + vec3(a.cos(), 0., a.sin()) * 1.24;
                    item(
                        b,
                        Item::new(Shape::Box, p, vec3(0.046, 0.038, 0.19), c)
                            .rotated(Quat::from_rotation_y(-a)),
                    );
                    if lit {
                        let h = (seed((1 + j + i * 39) as u32) + t * 0.29).fract();
                        let x = lamp + vec3(0.55 * a.cos(), h * 2.5 - 0.41, 0.49 * a.sin());
                        let s = 0.046 * (PI * h).sin();
                        face(
                            b,
                            [x - Vec3::X * s, x + Vec3::X * s, x + Vec3::Y * s * 2.5],
                            gold,
                        );
                    }
                }
            }
        }
    }
    if g.lit() {
        celebration(b, t, ground(STATIONS[2]));
    }
    // Each active school leaves a small comet circling the caster. The
    // mounted magnitude sets the orbit and remaining time fades its tip.
    for (j, (spell, remaining)) in r.book.active().enumerate() {
        let radius = 0.66 + 0.025 * (spell.magnitude as f32).sqrt();
        let a = j as f32 * 2.39 + t * (1.45 + 0.09 * f32::from(spell.school));
        for k in 0..7 {
            let q = a - k as f32 * 0.09;
            let p = center
                + vec3(
                    radius * q.cos(),
                    0.73 + 0.37 * (2. * q).sin(),
                    radius * q.sin(),
                );
            let size = 0.047 * (1. - k as f32 / 7.) * (remaining as f32 / 30.).min(1.);
            star(b, p, size, colors[spell.school as usize % 2]);
        }
    }
    for (i, hand) in HANDS.into_iter().enumerate() {
        let charge = r.book.charge(hand);
        let glow = r.glow[i];
        if charge == 0 && glow == 0 {
            continue;
        }
        let spell = r.book.equipped(hand).unwrap();
        let side = if i == 0 { -1. } else { 1. };
        let progress = charge as f32 / spell.hold_ticks.max(1) as f32;
        let origin = center + vec3(side * 0.63, 1.22 + 0.3 * progress, 0.);
        let age = if charge > 0 {
            0.
        } else {
            1. - glow as f32 / 50.
        };
        let color = if r.ready(hand) { gold } else { colors[i] };
        let end = destination
            .filter(|v| v.distance_squared(center) < 12. && spell.id == r.home.id)
            .unwrap_or(origin + 2.7 * Vec3::Y);
        let travel = |a: f32| origin.lerp(end, a) + vec3(0.44 * side, 1.08, 0.) * (a * PI).sin();
        let pos = travel(age);
        orb(b, pos, Vec3::splat(0.085 + 0.12 * progress), color);
        star(
            b,
            pos + vec3(0., 0.07, 0.095),
            0.115 + 0.095 * progress,
            0x0cffffdb,
        );
        if charge > 0 {
            let count = 20;
            let rim = |f: f32| {
                let a = f * TAU + t * side;
                pos + vec3(a.cos(), a.sin(), -a.sin() * 0.47) * (0.29 + 0.11 * progress)
            };
            for n in 0..count {
                let f = n as f32 / count as f32;
                let hue = if f < progress { color } else { 0x877455 };
                beam(b, rim(f), rim(f + 0.042), 0.022, hue);
                if n % 5 == 0 {
                    star(b, rim(f), 0.066, colors[i]);
                }
            }
        }
        for j in 0..18 {
            let f = j as f32 / 18.;
            let a = t * 3. * side + f * TAU;
            let radius = 0.08 + 0.24 * progress + age * 0.64;
            let at = pos + vec3(a.cos(), a.sin(), (a * 2.).cos() * 0.37) * radius;
            let s = (1. - age) * (0.019 + progress * 0.016);
            face(
                b,
                [at - Vec3::X * s, at + Vec3::X * s, at + Vec3::Y * 2. * s],
                color,
            );
            if age > 0.01 {
                let x = travel(age * (1. - f));
                let y = travel(age * (1. - f - 1. / 18.));
                beam(b, x, y, 0.048 * (1. - f) * (1. - age), color);
            }
        }
    }
}

fn star(b: &mut Batch, p: Vec3, s: f32, c: u32) {
    let x = Vec3::X * s;
    let y = vec3(0., 1.35, -0.7) * s;
    for d in [-1., 1.] {
        face(b, [p + y * d, p - x * 0.25, p + x * 0.25], c);
        face(b, [p + x * d, p - y * 0.2, p + y * 0.2], c);
    }
}

// Fireflies rise in groups from both banks and flower over the landing.
// Each petal is a short ballistic streak with a falling, shrinking tail.
fn celebration(b: &mut Batch, t: f32, site: Vec3) {
    for group in 0..4 {
        let hue = [0x0cffba56, 0x0c8dffed, 0x0cff9481, 0x0cfff4a9][group];
        let age = (t * 0.33 + group as f32 * 0.25).fract();
        let side = if group % 2 == 0 { -1. } else { 1. };
        let center = site + vec3((2.05 + group as f32 * 0.55) * side, 2.08, -0.65);
        for i in 0..18 {
            let angle = i as f32 * TAU / 18.;
            let v = vec3(angle.cos(), angle.sin() * 0.83, seed(i + 17) - 0.5)
                * (1.2 + 0.3 * seed(i))
                * 2.8;
            let position = |a: f32| center + v * (a / (1. + a)) + Vec3::Y * (3. * a - 3.4 * a * a);
            let p = position(age);
            let s = 0.084 * (1. - age * age);
            if age > 0.02 {
                beam(b, p, position(age - 0.045), s * 0.28, hue);
            }
            star(b, p, s, hue);
        }
    }
}
