//! The birds of the sea without their coats: skeleton, muscles, organs,
//! vessels and nerves.
//!
//! What they share is salt. They drink the sea, and a gland in a groove over
//! either eye takes the salt out again; it drips from the bill. The gullet
//! stretches for a whole fish, there is no crop, and all have a bladder of
//! gall. A cormorant has a loose bone at the back of its head, where a muscle
//! starts that helps it to hold on. A pelican's jaw is two thin bows that bend
//! out when it scoops, and its tongue is next to nothing. Places are from
//! general anatomy, not from a dissection.

use crate::flamingo_inside::NERVE;
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, RED, SOFT};
use crate::macaw_inside::{Frame, below};
use crate::trace::Tri;
use bevy_math::{Vec3, vec3};
use foreplay_fauna::Loft;
use foreplay_fauna::seabird::Kind;
use foreplay_fauna::toucan::trail;
use foreplay_fauna::wing::level;
use std::f32::consts::{PI, TAU};

const GLAND: Vec3 = Vec3::new(0.40, 0.13, 0.085);

/// `deep` opens its left side. `eyes` are where they are on the bird.
pub fn build(tris: &mut Vec<Tri>, kind: &Kind, body: &Loft, eyes: [Vec3; 2], deep: bool) {
    let diver = kind.name.contains("cormorant");
    let scoop = kind.name.contains("pelican");
    // Along the head in steps of the brain case, 47 to the back of it.
    let far = place(body, eyes[0].with_x(0.0));
    let (q, h) = (far / 20.0, kind.ball / 6.4);
    let map = [[0.0, 0.0], [100.0, 100.0 * q]];
    let own = Frame {
        body,
        map: &map,
        k: 1.0,
        front: 1.0,
        wings: None,
        neck: 13,
    };
    let b = |a: f32, back: f32, side: f32| own.at(a, back, side);
    let deep_at = |a: f32| {
        let s = body.slice(a * q);
        [0.5 * (s.up + s.down), s.wide]
    };
    // Half axes by the share of the head's own depth and width there.
    let axes = |a: f32, along: f32, back: f32, side: f32| {
        let [d, w] = deep_at(a);
        own.axes(a, along * q, back * d, side * w)
    };
    let mut c = Clay { tris, mm: 1.0 };
    c.egg(
        BONE,
        IVORY,
        b(31.0, 0.14, 0.0),
        axes(31.0, 14.5, 0.72, 0.72),
        0.015,
    );
    c.egg(
        BONE,
        IVORY,
        b(13.0, 0.46, 0.0),
        axes(13.0, 15.0, 0.40, 0.52),
        0.02,
    );
    c.egg(
        BONE,
        IVORY,
        b(9.0, 0.0, 0.0),
        axes(9.0, 11.0, 0.60, 0.09),
        0.0,
    );
    c.rod(
        BONE,
        IVORY * 0.9,
        &[b(24.0, -0.38, 0.0), b(8.0, -0.30, 0.0), b(-4.0, -0.10, 0.0)],
        |t| (3.0 - 1.2 * t) * h,
    );
    for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
        let out = Vec3::X * side;
        let wide = 1.30 * kind.ball;
        let rim: Vec<Vec3> = (0..=20)
            .map(|k| {
                let a = (-0.10 + 0.72 * k as f32 / 20.0) * TAU;
                eyes[i] - out * 0.10 * kind.ball + vec3(0.0, a.sin() * wide, a.cos() * wide)
            })
            .collect();
        c.rod(BONE, IVORY, &rim, |t| {
            1.6 * h * (0.35 + 0.65 * (t * PI).sin())
        });
        // The gland of salt lies in the brow like a sickle, and its duct runs
        // down into the nostril.
        let over: Vec<Vec3> = (0..=12)
            .map(|k| {
                let a = (0.08 + 0.36 * k as f32 / 12.0) * TAU;
                eyes[i] - out * 0.45 * kind.ball + vec3(0.0, a.sin(), a.cos()) * (wide + 2.4 * h)
            })
            .collect();
        c.rod(SOFT, GLAND, &over, |t| {
            2.9 * h * (0.15 + 0.85 * (t * PI).sin().max(0.0).sqrt())
        });
        c.rod(
            SOFT,
            GLAND * 1.2,
            &[
                over[0],
                b(4.0, 0.44, 0.36 * side),
                b(-4.0, 0.30, 0.30 * side),
            ],
            |_| 0.8 * h,
        );
        c.rod(
            SOFT,
            NERVE,
            &[
                eyes[i] - out * 0.8 * kind.ball,
                b(22.0, 0.08, 0.30 * side),
                b(25.0, 0.08, 0.10 * side),
            ],
            |_| 1.6 * h,
        );
        // Bar of the cheek, the bone at the ear, the jaw.
        c.rod(
            BONE,
            IVORY,
            &[
                b(-1.0, -0.30, 0.70 * side),
                b(13.0, -0.42, 0.72 * side),
                b(29.0, -0.38, 0.62 * side),
            ],
            |_| 1.1 * h,
        );
        c.bone(
            b(30.0, -0.02, 0.56 * side),
            b(29.0, -0.46, 0.60 * side),
            3.2 * h,
        );
        c.rod(
            BONE,
            IVORY,
            &[
                b(-3.0, -0.56, 0.72 * side),
                b(12.0, -0.64, 0.74 * side),
                b(33.0, -0.50, 0.60 * side),
            ],
            |t| (2.9 - 1.0 * t) * h * if scoop { 0.75 } else { 1.0 },
        );
        c.rod(
            BONE,
            IVORY,
            &[
                b(4.0, -0.74, 0.22 * side),
                b(26.0, -0.70, 0.46 * side),
                b(38.0, -0.34, 0.52 * side),
            ],
            |t| (0.9 - 0.4 * t) * h,
        );
        // What shuts the bill, and what opens it.
        for k in 0..3 {
            let k = k as f32;
            c.meat(
                RED * (0.90 + 0.08 * k),
                &[
                    b(33.0 + 2.0 * k, 0.40 - 0.24 * k, 0.60 * side),
                    b(30.0 + 1.5 * k, -0.04 - 0.10 * k, 0.74 * side),
                    b(17.0 + 3.0 * k, -0.54, 0.72 * side),
                ],
                3.6 * h,
            );
            c.meat(
                DEEP * 1.15,
                &[
                    b(8.0 + 3.0 * k, -0.24, 0.16 * side),
                    b(12.0 + 3.5 * k, -0.42, 0.40 * side),
                    b(19.0 + 3.0 * k, -0.58, 0.52 * side),
                ],
                3.4 * h,
            );
        }
        c.meat(
            DEEP,
            &[
                b(41.0, 0.08, 0.42 * side),
                b(39.0, -0.22, 0.58 * side),
                b(32.0, -0.52, 0.58 * side),
            ],
            3.8 * h,
        );
        if diver {
            let end = b(58.0, 0.62, 0.0);
            c.bone(b(44.0, 0.34, 0.0), end, 2.2 * h);
            for k in 0..2 {
                let k = k as f32;
                c.meat(
                    RED,
                    &[
                        end,
                        b(44.0, 0.42 - 0.2 * k, 0.52 * side),
                        b(28.0, -0.30 - 0.1 * k, 0.76 * side),
                    ],
                    3.0 * h,
                );
            }
        }
    }
    // The tongue: long and slim in most, a stub where fish go down whole.
    let turn = bevy_math::Quat::from_rotation_x(kind.stand.bow);
    let line = |t: f32| {
        let (m, u) = (trail(kind.bill.mouth, t), trail(kind.bill.under, t));
        turn * vec3(0.0, m.y + 0.35 * (u.y - m.y), m.x)
    };
    let long = if scoop || diver { 0.10 } else { 0.62 };
    let way: Vec<Vec3> = (0..=8)
        .map(|k| line(0.02 + long * k as f32 / 8.0))
        .collect();
    let tongue = vec3(0.42, 0.13, 0.10);
    let thick = 0.45 * level(kind.bill.wide, 0.0);
    c.rod(SOFT, tongue, &way, |t| thick * (1.0 - 0.8 * t));
    c.rod(
        SOFT,
        tongue,
        &[b(18.0, -0.60, 0.0), b(7.0, -0.52, 0.0), way[0]],
        |_| 2.2 * h,
    );
    // From the neck down as every bird, at its own places.
    let [chest, _, tail] = kind.stand.marks;
    let shoulder = 0.98 * chest;
    let hip = place(body, kind.legs.hip.with_x(0.0));
    let k = (hip - shoulder) / 98.0;
    let map = [
        [0.0, 0.0],
        [47.0, 39.0 * q],
        [102.0, shoulder],
        [200.0, hip],
        [268.0, (tail - 4.0 * k).max(hip + 40.0 * k)],
        [290.0, tail + 14.0 * k],
    ];
    let frame = Frame {
        body,
        map: &map,
        k: 0.96 * k,
        front: 0.86,
        wings: None,
        neck: match kind.name {
            n if n.contains("cormorant") => 20,
            n if n.contains("pelican") => 17,
            n if n.contains("frigate") => 15,
            _ => 13,
        },
    };
    let legs = [1.0f32, -1.0].map(|side| {
        let flip = vec3(side, 1.0, 1.0);
        let sole = kind.legs.foot + Vec3::Y * kind.legs.thick * 1.1;
        [kind.legs.hock * flip, sole * flip]
    });
    below(tris, &frame, legs, deep, [false, true]);
}

/// How far along the body that place in its middle plane is.
fn place(body: &Loft, p: Vec3) -> f32 {
    let far = |a: f32| {
        let m = (body.at(a, 0.0) + body.at(a, PI)) * 0.5;
        (m - p).with_x(0.0).length()
    };
    let n = 400;
    (0..=n)
        .map(|i| body.long() * i as f32 / n as f32)
        .min_by(|a, b| far(*a).total_cmp(&far(*b)))
        .unwrap_or(0.0)
}
