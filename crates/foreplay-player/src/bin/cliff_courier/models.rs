// SPDX-License-Identifier: MPL-2.0
use crate::game::{Game, Kit};
pub(crate) use crate::geometry::*;
use bevy_math::{Quat, Vec3, vec3};
use foreplay_player::showcase::api::{Item, Shape};
use std::f32::consts::{PI, TAU};
const NIGHT: u32 = 0x1a3645;
const PAPER: u32 = 0xfff3d4;
const ORANGE: u32 = 0xee5630;

fn dir(a: f32) -> Vec3 {
    vec3(a.cos(), 0., a.sin())
}
fn plinth(b: &mut Batch, p: Vec3, d: Vec3, c: u32) {
    block(b, p, d, c);
    for x in [-1., 1.] {
        block(
            b,
            p + vec3(x * (d.x * 0.5 - 0.135), d.y * 0.5 + 0.011, 0.),
            vec3(0.091, 0.022, d.z),
            GOLD,
        );
    }
}
fn rope(b: &mut Batch, a: Vec3, end: Vec3, c: u32, w: f32, drop: f32) {
    let pt = |v: f32| a.lerp(end, v) - Vec3::Y * drop * (4. * v * (1. - v));
    for j in 0..10 {
        beam(b, pt(j as f32 / 10.), pt((j + 1) as f32 / 10.), w, c)
    }
}
fn slat(b: &mut Batch, p: Vec3, d: Vec3, a: f32, c: u32) {
    item(
        b,
        Item::new(Shape::Box, p, d, c).rotated(Quat::from_rotation_y(a)),
    );
}
fn beacon(b: &mut Batch, p: Vec3) {
    for i in 0..9 {
        let r = 2.14 - i as f32 * 0.112;
        for j in 0..12 {
            let a = TAU * j as f32 / 12.;
            slat(
                b,
                p + dir(a) * r + Vec3::Y * (0.63 + i as f32 * 1.24),
                vec3(0.44, 1.25, r * 0.627),
                -a,
                if i / 2 % 2 == 0 { PAPER } else { TILE },
            );
        }
        if i % 3 == 1 {
            block(
                b,
                p + vec3(0., 0.63 + i as f32 * 1.24, r + 0.27),
                vec3(0.54, 0.9, 0.18),
                NIGHT,
            );
        }
    }
    for j in 0..12 {
        let a = TAU * j as f32 / 12.;
        slat(
            b,
            p + 11.4 * Vec3::Y + dir(a) * 1.,
            vec3(2.24, 0.38, 1.19),
            -a,
            TEAL,
        );
        let q = p + 11.64 * Vec3::Y + dir(a) * 1.95;
        beam(b, q, q + 0.84 * Vec3::Y, 0.066, NIGHT);
        beam(
            b,
            q + 0.84 * Vec3::Y,
            p + 12.48 * Vec3::Y + dir(a + TAU / 12.) * 1.95,
            0.056,
            NIGHT,
        );
        beam(
            b,
            p + 11.4 * Vec3::Y + dir(a) * 1.04,
            p + 13.7 * Vec3::Y + dir(a) * 1.04,
            0.095,
            OAK,
        );
        face(
            b,
            [
                p + 13.7 * Vec3::Y + dir(a) * 1.68,
                p + 13.7 * Vec3::Y + dir(a + TAU / 12.) * 1.68,
                p + 14.9 * Vec3::Y,
            ],
            TILE,
        );
    }
    orb(b, p + Vec3::Y * 12.6, vec3(2., 2.3, 2.), 0x04ffdb74);
    beam(b, p + Vec3::Y * 14.7, p + Vec3::Y * 16.5, 0.084, NIGHT);
    face(
        b,
        [
            p + Vec3::Y * 16.5,
            p + Vec3::Y * 15.59,
            p + vec3(-2., 16.23, 0.42),
        ],
        ORANGE,
    );
}
pub(crate) fn base(k: &Kit) -> Batch {
    let mut b = Vec::new();
    block(&mut b, Vec3::ZERO, Vec3::splat(214.), 0x0c78bcf1);
    block(
        &mut b,
        vec3(0., -2.1, 0.),
        vec3(180., 0.32, 180.),
        0x02196786,
    );
    for i in 0..125 {
        let a = i as f32 * 2.4;
        let p = dir(a) * (19. + seed(i * 19) * 42.);
        let h = 6. + seed(i * 61) * 15.;
        let d = vec3(5. + seed(i * 37) * 8., h, 6. + seed(i * 11) * 9.);
        orb(
            &mut b,
            p - Vec3::Y * 2.,
            d,
            [0x80685a, 0x805142, 0x775763, 0xad7357, 0x624856][i as usize % 5],
        );
        orb(
            &mut b,
            p + Vec3::Y * (h * 0.35 - 2.25),
            d * vec3(0.81, 0.22, 0.76),
            0x619246,
        );
        for j in 0..5 {
            let q = p + Vec3::Y * (h * 0.41 - 0.7) + dir(j as f32 * 2.4) * 1.78;
            item(
                &mut b,
                Item::new(
                    Shape::Tree,
                    q,
                    vec3(1.84, 3.75 + seed(i * 7 + j) * 2.18, 1.84),
                    [0x154d45, 0x496c36, 0x25716a][j as usize % 3],
                ),
            );
        }
    }
    for i in 0..22 {
        let t = i as f32 * 2.4;
        let p = vec3(
            (6.8 + seed(i * 7) * 5.8) * if i % 2 == 0 { -1. } else { 1. },
            -2.13,
            t.sin() * 19.,
        );
        let h = 1.47 + seed(i * 53) * 3.58;
        orb(
            &mut b,
            p,
            vec3(4.32, h, 4.42),
            [0x623c3b, 0x836651, 0x844638][i as usize % 3],
        );
        orb(
            &mut b,
            p + Vec3::Y * 0.41 * h,
            vec3(2.74, 1.06, 2.69),
            0x81a548,
        );
        if i % 2 == 0 {
            item(
                &mut b,
                Item::new(
                    Shape::Tree,
                    p + Vec3::Y * (0.45 * h + 1.6),
                    vec3(2., 3.6, 2.),
                    TEAL,
                ),
            );
        }
    }
    for slab in &k.course {
        let p = slab.p;
        let d = slab.size;
        let top = p + 0.5 * d.y * Vec3::Y;
        match slab.name.as_str() {
            "Mooring" | "Sort" => {
                block(&mut b, p, d, WOOD);
                let n = if d.y > 1. { 4 } else { 2 };
                for i in 0..n {
                    block(
                        &mut b,
                        p + vec3(0., -0.5 * d.y + 0.14 + i as f32 * 0.29, d.z * 0.5),
                        vec3(d.x - 0.24, 0.26, 0.05),
                        OAK,
                    );
                }
                for i in -2..=2 {
                    block(
                        &mut b,
                        p + vec3(i as f32 * 1.11, 0., d.z * 0.5),
                        vec3(0.12, d.y + 0.038, 0.123),
                        NIGHT,
                    );
                }
                block(&mut b, top, vec3(d.x, 0.034, d.z), GOLD);
                for i in -5..=5 {
                    block(
                        &mut b,
                        top + vec3(i as f32 * 0.42, 0.021, 0.),
                        vec3(0.18, 0.014, d.z),
                        NIGHT,
                    );
                }
            }
            "Mailbox" => {
                block(&mut b, p, d, TEAL);
                block(&mut b, p + Vec3::Y * 0.5, vec3(1., 0.19, 0.78), ORANGE);
                block(
                    &mut b,
                    p + vec3(0., 0.27, 0.37),
                    vec3(0.56, 0.087, 0.038),
                    NIGHT,
                );
            }
            "Sluice" => {
                block(&mut b, p, d, TEAL);
                for x in [-1., 1.] {
                    block(
                        &mut b,
                        vec3(2.35 * x, 2.56, p.z - 0.53),
                        vec3(0.16, 1.81, 0.13),
                        WOOD,
                    );
                }
                for i in -9..=9 {
                    block(
                        &mut b,
                        p + vec3(i as f32 * 0.25, -0.17, d.z * 0.5),
                        vec3(0.25, 0.17, 0.065),
                        if i % 2 == 0 { GOLD } else { NIGHT },
                    );
                }
            }
            _ => {
                plinth(&mut b, p, d, if d.y > 3. { 0x08867368 } else { 0x0886765e });
                for i in 0..(d.z * 2.8) as usize {
                    block(
                        &mut b,
                        top + vec3(0., 0.002, -d.z * 0.5 + 0.19 + i as f32 / 2.8),
                        vec3(d.x - 0.4, 0.019, 0.337),
                        if i % 3 == 0 { 0x06ce965f } else { 0x06b16e43 },
                    );
                }
                if d.y > 1. {
                    // Dark joists, coursed stone and weep holes on the seawall.
                    let end = top + Vec3::Z * d.z * 0.5;
                    block(&mut b, end - Vec3::Y * 0.12, vec3(d.x, 0.22, 0.089), OAK);
                    let pitch = 0.407;
                    for row in 0..((d.y - 0.22) / pitch) as i32 {
                        let q = end - Vec3::Y * (0.227 + (row as f32 + 0.5) * pitch);
                        let tiles = if row % 2 == 0 { 6 } else { 5 };
                        let pitch_x = d.x / tiles as f32;
                        for j in 0..tiles {
                            let r = q + Vec3::X * (pitch_x * (j as f32 + 0.5) - d.x * 0.5);
                            block(
                                &mut b,
                                r,
                                vec3(pitch_x - 0.018, pitch - 0.019, 0.046),
                                [0x08a7927a, 0x08907c71, 0x08998069, 0x08bba584]
                                    [(row + 3 * j) as usize % 4],
                            );
                        }
                    }
                }
                let n = (d.z / 2.).ceil() as i32;
                for s in [-1., 1.] {
                    let x = s * (d.x * 0.5 - 0.04);
                    let pos = |i: i32| top + vec3(x, 0.72, d.z * (i as f32 / n as f32 - 0.5));
                    for i in 0..=n {
                        let q = pos(i);
                        if slab.name == "Terrace" && i == 3 {
                            rope(&mut b, pos(i - 1), pos(i + 1), CREAM, 0.035, 0.49);
                            continue;
                        }
                        block(&mut b, q - Vec3::Y * 0.46, vec3(0.18, 1.23, 0.21), WOOD);
                        block(&mut b, q + Vec3::Y * 0.13, vec3(0.218, 0.12, 0.244), GOLD);
                        if i < n && !(slab.name == "Terrace" && i == 2) {
                            rope(&mut b, q, pos(i + 1), CREAM, 0.041, 0.18);
                        }
                        if i % 2 == 0 {
                            block(&mut b, q - Vec3::Y * 2.3, vec3(0.33, 4.35, 0.34), NIGHT);
                        }
                    }
                }
            }
        }
    }
    let rail = k.ladder;
    let a = k.profile;
    for s in [-1., 1.] {
        let q = rail.base + Vec3::X * (s * a.rail_half_width);
        beam(&mut b, q, q + Vec3::Y * (rail.height + 0.38), 0.084, ORANGE);
        for i in 0..5 {
            let at = q + Vec3::Y * (rail.height * i as f32 / 4.);
            beam(&mut b, at, at - 0.25 * Vec3::Z, 0.065, NIGHT);
        }
        let shore = vec3(s * 2.33, -0.5, -11.4);
        orb(&mut b, shore, vec3(3.26, 6.9, 6.41), 0x73564b);
        orb(
            &mut b,
            shore + 2.8 * Vec3::Y,
            vec3(3.03, 1.4, 5.58),
            0x659040,
        );
    }
    for i in 0..=(rail.height / a.rung) as usize {
        let p = rail.base + Vec3::Y * (i as f32 * a.rung);
        beam(
            &mut b,
            p - Vec3::X * a.rail_half_width,
            p + Vec3::X * a.rail_half_width,
            0.08,
            if i % 3 == 0 { GOLD } else { CREAM },
        )
    }
    for i in 0..32 {
        let p = vec3(-1.35, 3.65 + 0.065 * i as f32, -8.95);
        block(
            &mut b,
            p,
            vec3(0.036, 0.028, 0.069),
            if i % 2 == 0 { TEAL } else { PAPER },
        );
    }
    let head = vec3(0., 4.85, -18.65);
    orb(
        &mut b,
        head - Vec3::Y * 4.31,
        vec3(10.3, 10.5, 9.61),
        0x826154,
    );
    beacon(&mut b, head);
    for (j, z) in [12.98, 7.01, 1.27, -7.98].into_iter().enumerate() {
        let p = vec3(-2.33, if j < 3 { 5.5 } else { 6.85 }, z);
        let end = p + Vec3::X * 4.7;
        for q in [p, end] {
            beam(&mut b, q - Vec3::Y * 3.89, q + 0.31 * Vec3::Y, 0.098, WOOD);
        }
        rope(&mut b, p, end, WOOD, 0.027, 0.42);
        for i in 0..11 {
            let u = (i as f32 + 0.5) / 11.;
            let q = p.lerp(end, u) - Vec3::Y * (u * (1. - u) * 1.68);
            face(
                &mut b,
                [q - Vec3::X * 0.15, q + Vec3::X * 0.15, q - Vec3::Y * 0.37],
                [TEAL, ORANGE, GOLD, PAPER][i % 4],
            );
        }
    }
    b
}
pub(crate) fn details(_: &Kit) -> Batch {
    let mut b = Vec::new();
    for i in 1..2200 {
        let s = if i % 2 == 0 { 1. } else { -1. };
        let p = vec3(
            s * (2.47 + seed(i * 3) * 0.62),
            0.,
            -14. + 27. * seed(5 * i),
        );
        let top = if p.z < -9. {
            5.98
        } else if p.z < 0.3 {
            1.72
        } else {
            0.
        };
        let q = vec3(
            s * (if top > 4. { 2.7 } else { 2.42 }),
            top - 0.56 * seed(i),
            p.z,
        );
        face(
            &mut b,
            [
                q - Vec3::Z * 0.093,
                q + Vec3::Z * 0.093,
                q + vec3(0.25 * s, -0.34, 0.09),
            ],
            0x0b75ae3f,
        );
        if i % 12 == 0 {
            orb(
                &mut b,
                q + Vec3::Y * 0.09,
                Vec3::splat(0.147),
                [0xf58b45, 0xffd56d, 0xdf545e][i as usize % 3],
            );
        }
    }
    b
}

// Bend in the pole plane. Clamp unreachable contacts before solving the
// hinge to preserve bone lengths through the hand-over-hand cycle.
fn limb(b: &mut Batch, root: Vec3, end: Vec3, pole: Vec3, length: f32, width: f32, c: u32) -> Vec3 {
    let v = end - root;
    let axis = v.normalize_or(Vec3::NEG_Y);
    let reach = v.length().clamp(0.01, length * 2. - 0.002);
    let out = (pole - axis * pole.dot(axis)).normalize_or(Vec3::X);
    let bend = (length * length - 0.25 * reach * reach).max(0.).sqrt();
    let elbow = root + axis * (reach * 0.5) + out * bend;
    let tip = root + axis * reach;
    beam(b, root, elbow, width, c);
    orb(b, elbow, Vec3::splat(width * 1.36), c);
    beam(b, elbow, tip, width * 0.88, c);
    tip
}
fn parcel(b: &mut Batch, p: Vec3, yaw: f32) {
    slat(b, p, vec3(0.5, 0.44, 0.34), yaw, 0xdf9958);
    slat(b, p, vec3(0.068, 0.45, 0.35), yaw, PAPER);
    slat(b, p, vec3(0.508, 0.071, 0.344), yaw, PAPER);
    orb(
        b,
        p + Quat::from_rotation_y(yaw) * Vec3::Z * 0.184,
        Vec3::splat(0.108),
        ORANGE,
    );
}
fn courier(b: &mut Batch, g: &Game) {
    let t = g.ticks as f32 / 60.;
    let grip = g.climb.map(|c| c.pose());
    let weight = grip.map_or(0., |v| v.weight);
    let fold = g
        .step
        .map_or(0., |s| ((s.age as f32 / s.length as f32) * PI).sin());
    let low = if g.low { 1. } else { fold * 0.56 };
    let stride = (g.strides * 3.8).sin() * (g.velocity.length() / 3.6).min(1.);
    let root = g.feet;
    let rot = Quat::from_rotation_y(g.yaw);
    let front = rot * Vec3::NEG_Z;
    let side = rot * Vec3::X;
    let up = Vec3::Y;
    let pelvis = root + up * (0.84 - 0.38 * low + stride.abs() * 0.043);
    let chest = pelvis
        + up * (0.376 - 0.115 * low + 0.013 * (t * 3.2).sin())
        + front * (0.13 * low + 0.093 * fold + 0.036 * weight);
    let head = chest + up * 0.322;
    slat(b, pelvis, vec3(0.388, 0.227, 0.297), g.yaw, NIGHT);
    slat(
        b,
        pelvis.lerp(chest, 0.61),
        vec3(0.457, 0.45 - 0.107 * low, 0.32),
        g.yaw,
        0x05e35c28,
    );
    slat(
        b,
        pelvis + 0.129 * up,
        vec3(0.461, 0.084, 0.342),
        g.yaw,
        0x05ebc333,
    );
    orb(b, head, vec3(0.383, 0.396, 0.401), 0x05c67745);
    orb(b, head + 0.097 * up, vec3(0.446, 0.32, 0.445), 0x05ffae21);
    slat(
        b,
        head + 0.062 * up + 0.071 * front,
        vec3(0.46, 0.042, 0.48),
        g.yaw,
        0x05ffd259,
    );
    slat(
        b,
        head + 0.169 * front,
        vec3(0.37, 0.138, 0.079),
        g.yaw,
        NIGHT,
    );
    slat(
        b,
        chest + up * 0.139,
        vec3(0.413, 0.121, 0.414),
        g.yaw,
        0x0585cdac,
    );
    slat(
        b,
        chest - up * 0.11 - front * 0.204,
        vec3(0.393, 0.452, 0.173),
        g.yaw,
        TEAL,
    );
    for (i, s) in [-1., 1.].into_iter().enumerate() {
        let hip = pelvis + side * s * 0.114;
        let shoulder = chest + side * s * 0.259;
        orb(b, shoulder, Vec3::splat(0.232), 0x05ee7732);
        slat(
            b,
            head + 0.211 * front + side * s * 0.087,
            vec3(0.119, 0.073, 0.026),
            g.yaw,
            0x056cb5b4,
        );
        let lateral = side * s;
        let mut target = root
            + lateral * 0.146
            + front * (0.29 * stride * s + fold * s * 0.24)
            + up * (0.085 + (stride * s).max(0.) * 0.154 + fold * 0.28);
        let mut hand = shoulder - up * 0.553 + front * (-0.35 * stride * s) + lateral * 0.085;
        if let Some(pose) = grip {
            target = target.lerp(pose.boots[i], weight);
            hand = hand.lerp(pose.hands[i], weight);
        }
        if let Some(step) = g.step {
            let edge = g.k.goals[g.next];
            let anchor = vec3(shoulder.x, edge.y + 0.06, edge.z);
            let reach = if step.plan.rise > 0.8 {
                fold.min(0.83)
            } else {
                0.
            };
            hand = hand.lerp(anchor, reach);
        }
        let ankle = limb(b, hip, target, front + lateral * 0.11, 0.421, 0.174, NIGHT);
        slat(
            b,
            ankle + 0.045 * front,
            vec3(0.204, 0.147, 0.29),
            g.yaw,
            0x053c2e28,
        );
        slat(
            b,
            ankle + 0.045 * front - 0.061 * up,
            vec3(0.211, 0.041, 0.295),
            g.yaw,
            ORANGE,
        );
        let glove = limb(
            b,
            shoulder,
            hand,
            lateral * 0.39 - front,
            0.34,
            0.146,
            0x05ee6a2b,
        );
        orb(b, glove, Vec3::splat(0.171), NIGHT);
    }
    if (6..8).contains(&g.next) {
        parcel(b, chest - up * 0.019 - front * 0.405, g.yaw);
    }
}
pub(crate) fn animate(g: &Game, b: &mut Batch) {
    let t = g.ticks as f32 / 60.;
    courier(b, g);
    if g.next < 6 {
        parcel(b, g.k.goals[5] + Vec3::Y * 0.22, 0.);
    }
    if g.done() {
        parcel(b, g.k.goals[7] + Vec3::Y * 1.4, 0.);
    }
    if !g.done() {
        let p = g.target();
        for j in 0..16 {
            let a = t * 0.94 + TAU * j as f32 / 16.;
            slat(
                b,
                p + Vec3::Y * 0.057 + dir(a) * 0.65,
                vec3(0.063, 0.037, 0.189),
                -a,
                0x04fff270,
            );
        }
        item(
            b,
            Item::new(
                Shape::Crystal,
                p + Vec3::Y * (0.85 + 0.13 * (3. * t).sin()),
                vec3(0.263, 0.45, 0.26),
                0x04fecc35,
            )
            .rotated(Quat::from_rotation_y(t)),
        );
    }
    for i in 0..45 {
        let a = t * 0.29 + i as f32 * 2.43;
        let p = vec3(15. * a.cos(), 7.16 + seed(i * 3) * 8.3, 24. * a.sin());
        for s in [-1., 1.] {
            face(
                b,
                [
                    p,
                    p + Vec3::X * 0.24,
                    p + vec3(0.22, 0.29 * (a * 24.).sin(), 0.61 * s),
                ],
                PAPER,
            );
        }
    }
    for i in 0..18 {
        let p = vec3(
            if i % 2 == 0 { 4.5 } else { -4.5 },
            -1.83 + 0.063 * (2. * t + i as f32).sin(),
            i as f32 * 1.95 - 18.,
        );
        orb(b, p, vec3(0.82, 0.56, 0.86), ORANGE);
        block(b, p + 0.164 * Vec3::Y, vec3(0.42, 0.19, 0.42), PAPER);
    }
}
