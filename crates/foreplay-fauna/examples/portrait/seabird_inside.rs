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

use crate::flamingo_inside::{ARTERY, NERVE, VEIN};
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, RED, SOFT};
use crate::macaw_inside::{Frame, below_with_neck};
use crate::smooth;
use crate::trace::Tri;
use bevy_math::{Vec3, vec3};
use foreplay_fauna::Loft;
use foreplay_fauna::seabird::Kind;
use foreplay_fauna::toucan::trail;
use foreplay_fauna::webfoot::FLAT;
use foreplay_fauna::wing::level;
use std::f32::consts::{PI, TAU};

/// Tendons shine, bones do not.
const WHITE: Vec3 = Vec3::new(0.74, 0.72, 0.68);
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
        shanks: false,
        body,
        map: &map,
        k: 1.0,
        front: 1.0,
        wings: None,
        paddles: false,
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
        // The gland of salt, large in those that drink the sea, lies in the brow like a sickle, and its duct runs
        // down into the nostril.
        let salt = if kind.fowl.is_some() { 0.35 } else { 1.0 };
        let over: Vec<Vec3> = (0..=12)
            .map(|k| {
                let a = (0.08 + 0.36 * k as f32 / 12.0) * TAU;
                eyes[i] - out * 0.45 * kind.ball + vec3(0.0, a.sin(), a.cos()) * (wide + 2.4 * h)
            })
            .collect();
        c.rod(SOFT, GLAND, &over, |t| {
            2.9 * salt * h * (0.15 + 0.85 * (t * PI).sin().max(0.0).sqrt())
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
    // A penguin's neck is long, but most of it lies folded in the trunk.
    let shoulder = kind.flipper.map_or(0.98 * chest, |f| 0.90 * f.root.x);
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
    let wings = crate::penguin::arm(kind, body).map(|[_, elbow, wrist, tip]| {
        [1.0f32, -1.0].map(|side| [elbow, wrist, tip].map(|p| p * vec3(side, 1.0, 1.0)))
    });
    let turkey = kind.who == foreplay_eyes::AnimalEye::Turkey;
    let mallard = kind.who == foreplay_eyes::AnimalEye::Mallard;
    let frame = Frame {
        shanks: false,
        body,
        map: &map,
        k: 0.96 * k,
        front: if kind.fowl.is_some() { 1.0 } else { 0.86 },
        wings,
        paddles: wings.is_some(),
        neck: match kind.name {
            n if n.contains("cormorant") => 20,
            n if n.contains("pelican") => 17,
            n if n.contains("frigate") => 15,
            // Proxy from Pekin x mallard F2, not an individual wild count
            // (doi:10.3389/fcell.2022.1041088).
            _ if mallard => 15,
            // Meleagris gallopavo, Kambic et al. (2017), Methods,
            // doi:10.1186/s12983-017-0223-z. Only C3–C11 were tracked.
            _ if turkey => 14,
            _ => 13,
        },
    };
    let legs = [1.0f32, -1.0].map(|side| {
        let flip = vec3(side, 1.0, 1.0);
        let sole = kind.legs.foot + Vec3::Y * kind.legs.thick * 1.1;
        [kind.legs.hock * flip, sole * flip]
    });
    let cervical = mallard.then(|| foreplay_fauna::duck::neck(body));
    let gizzard = below_with_neck(tris, &frame, legs, deep, [false, true], cervical);
    if turkey && deep {
        turkey_gizzard(&mut tris[gizzard], &frame);
    }
    if kind.fowl.is_some() {
        // A fowl is bred for its breast: thick slips fill it to the skin, over
        // the thin fan that a sea bird has there.
        let mut c = Clay { tris, mm: frame.k };
        for side in [1.0f32, -1.0] {
            if deep && side > 0.0 {
                continue;
            }
            for k in 0..15 {
                let t = k as f32 / 14.0;
                let a = 104.0 + 92.0 * t;
                let low = -0.93 + 0.26 * smooth(0.45, 1.0, t);
                let shade = 0.94 + 0.12 * ((k * 7) % 5) as f32 / 4.0;
                c.meat(
                    RED * shade,
                    &[
                        frame.at(a, low, 0.05 * side),
                        frame.at(a * 0.93 + 7.0, 0.80 * low, (0.62 - 0.10 * t) * side),
                        frame.at(a * 0.62 + 43.0, -0.36 - 0.04 * t, (0.88 - 0.12 * t) * side),
                        frame.at(112.0 + 7.0 * t, 0.05, 0.78 * side),
                    ],
                    13.5 - 3.0 * t,
                );
            }
        }
    }
    if kind.fowl.is_some() && deep {
        // The crop: a sack of the gullet before the breast, a little to its
        // right, where grain waits and swells.
        let mid = body.at(chest * 0.99, 2.95).lerp(body.at(chest * 0.99, 0.0), 0.30);
        let mut c = Clay { tris, mm: 1.0 };
        c.egg(
            SOFT,
            vec3(0.60, 0.33, 0.23),
            mid + vec3(-5.0, 0.0, 0.0),
            [vec3(17.0, 0.0, 0.0), vec3(0.0, 15.0, 9.0), vec3(0.0, -10.0, 14.0)],
            0.05,
        );
    }
    for side in [1.0f32, -1.0] {
        let joint = frame.at(102.0, 0.20, 0.60 * side) * frame.k;
        crate::penguin::flipper(tris, kind, body, side, joint);
    }
}

/// Wild bronze turkey, Yovchev (2022), doi:10.15547/tjs.2022.02.003.
/// Juvenile histology informs layer order only. Serosa covers the muscle.
/// The keratinized cuticle faces into the lumen and is hidden on this
/// intact stomach. Keep the inherited
/// dimensions. Fibre spacing and colour under the membrane are estimates.
fn turkey_gizzard(surface: &mut [Tri], frame: &Frame) {
    let centre = frame.at(207.0, -0.12, 0.40);
    let [_, up, along] = frame.axes(207.0, 1.0, 1.0, 1.0);
    for v in surface.iter_mut().flat_map(|tri| &mut tri.c) {
        let p = v.p / frame.k - centre;
        let side = bevy_math::vec2(p.dot(along), p.dot(up));
        let distance = side.length();
        let angle = side.y.atan2(side.x);
        let haze = foreplay_fauna::beak::clouds(side * 0.22);
        let fibres = (angle * 19.0 + 0.24 * distance + 1.3 * haze).sin();
        // Pale strands radiate out from the tendinous disc on the left.
        let fan = smooth(15.0, 6.5, distance) * smooth(2.0, 8.0, p.x);
        let white = vec3(0.68, 0.56, 0.47);
        let flesh = v.colour.lerp(white, fan * (0.36 + 0.16 * fibres));
        v.colour = flesh * (0.94 + 0.10 * haze + 0.055 * fibres);
    }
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

/// Bones, tendons, vessels and nerves of a foot that stands.
pub fn foot(tris: &mut Vec<Tri>, kind: &Kind, side: f32) {
    let shoe = kind.foot(FLAT);
    let root = kind.legs.foot + Vec3::Y * shoe.high();
    let turn = kind.toed();
    let place = |p: Vec3| (root + turn * p) * vec3(side, 1.0, 1.0);
    let r = shoe.thick;
    let hock = turn.inverse() * (kind.legs.hock - root);
    let mut c = Clay { tris, mm: 1.0 };
    let half = |s: f32| [Vec3::X * s, Vec3::Y * s, Vec3::Z * s];
    // Three bones of the foot grown into one, with a pulley for every toe.
    let shaft = |t: f32, x: f32, z: f32| place(hock * t + vec3(x, 0.0, z) * r);
    c.rod(
        BONE,
        IVORY,
        &[1.0, 0.93, 0.75, 0.5, 0.25, 0.10, 0.03].map(|t| shaft(t, 0.0, 0.0)),
        |t| r * (0.46 + 0.34 * smooth(0.18, 0.0, t) + 0.26 * smooth(0.78, 1.0, t)),
    );
    for x in [-0.42, 0.42] {
        // Knobs of the heel, and the ridge that guides the tendons over it.
        c.egg(BONE, IVORY, shaft(1.0, x, 0.05), half(0.58 * r), 0.03);
        c.egg(
            BONE,
            IVORY,
            shaft(0.95, 0.5 * x, -0.62),
            half(0.34 * r),
            0.03,
        );
    }
    for (i, toe) in shoe.make.toes.iter().enumerate() {
        let joints: Vec<f32> = std::iter::once(0.0).chain(shoe.joints(i)).collect();
        let beside = |t: f32, x: f32, y: f32| {
            let p = shoe.along(i, t);
            let ahead = (shoe.along(i, t + 0.01) - shoe.along(i, t - 0.01)).normalize();
            let across = Vec3::Y.cross(ahead).normalize();
            place(p + (across * x + ahead.cross(across) * y) * shoe.slim(i, t))
        };
        c.egg(
            BONE,
            IVORY,
            beside(0.0, 0.0, 0.0),
            half(0.50 * r * toe.fat),
            0.02,
        );
        for w in joints.windows(2) {
            let (from, to) = (w[0] + 0.012, w[1] - 0.012);
            let thick = shoe.slim(i, 0.5 * (w[0] + w[1])) * 0.40;
            let way: Vec<Vec3> = (0..=8)
                .map(|k| beside(from + (to - from) * k as f32 / 8.0, 0.0, 0.05))
                .collect();
            // Waisted between its heads.
            c.rod(BONE, IVORY, &way, |t| {
                thick * (1.0 + 0.55 * (2.0 * t - 1.0).powi(4) + 0.18 * (1.0 - t))
            });
            for x in [-0.24, 0.24] {
                c.egg(BONE, IVORY, beside(to, x, 0.02), half(0.80 * thick), 0.02);
            }
        }
        // The core of the claw.
        let end = beside(1.0, 0.0, 0.05);
        let tip = beside(
            1.0 + 0.45 * shoe.make.claw * r / (toe.long * shoe.toe),
            0.0,
            -0.35,
        );
        let thick = shoe.slim(i, 1.0) * 0.44;
        c.rod(
            BONE,
            IVORY,
            &[end, end.lerp(tip, 0.5) + Vec3::Y * 0.3 * thick, tip],
            |t| thick * (1.0 - 0.85 * t),
        );
        // One tendon to stretch it on top, two to bend it below, held down by
        // a band at every joint.
        let x = (i as f32 - 0.5 * (shoe.make.toes.len() - 1) as f32) * 0.22;
        let over: Vec<Vec3> = [0.98, 0.7, 0.4, 0.12]
            .map(|t| shaft(t, x, 0.72))
            .into_iter()
            .chain((1..=12).map(|k| beside(k as f32 / 12.0, 0.0, 0.62)))
            .collect();
        c.rod(BONE, WHITE, &over, |t| r * (0.10 - 0.045 * t));
        for (y, dx, thick) in [(-0.66, 0.12, 0.15), (-0.50, -0.16, 0.10)] {
            let under: Vec<Vec3> = [1.02, 0.7, 0.4, 0.14]
                .map(|t| shaft(t, x + dx, -0.82 - 0.2 * dx))
                .into_iter()
                .chain((1..=12).map(|k| beside(k as f32 / 12.0, dx, y)))
                .collect();
            c.rod(BONE, WHITE, &under, |t| r * thick * (1.0 - 0.45 * t));
        }
        for &j in &joints[1..] {
            let band: Vec<Vec3> = (0..=10)
                .map(|k| {
                    let (s, co) = (k as f32 / 10.0 * TAU).sin_cos();
                    beside(j - 0.05, 0.62 * s, 0.72 * co)
                })
                .collect();
            c.rod(BONE, WHITE * 0.85, &band, |_| 0.07 * r);
        }
        // Pads of fat below the joints.
        for &j in &joints[1..] {
            c.egg(
                SOFT,
                vec3(0.62, 0.46, 0.20),
                beside(j - 0.01, 0.0, -0.78),
                half(0.34 * shoe.slim(i, j)),
                0.06,
            );
        }
        // Blood goes out and comes back on both sides of a toe.
        for (x, colour, thick) in [
            (0.72f32, ARTERY, 0.075f32),
            (-0.72, VEIN, 0.095),
            (0.52, NERVE, 0.055),
        ] {
            let way: Vec<Vec3> = [1.0, 0.7, 0.4, 0.12]
                .map(|t| shaft(t, 0.75 * x.signum() * x.abs() + 0.3 * x, -0.25))
                .into_iter()
                .chain((1..=12).map(|k| {
                    let t = k as f32 / 12.5;
                    beside(t, x + 0.06 * (t * 19.0).sin(), -0.12)
                }))
                .collect();
            c.rod(SOFT, colour, &way, |t| r * thick * (1.0 - 0.6 * t));
        }
    }
    // A net of small vessels in the web, from toe to toe.
    for i in 0..shoe.make.toes.len() - 1 {
        let (a, b) = (&shoe.make.toes[i], &shoe.make.toes[i + 1]);
        for k in 0..11 {
            let t = 0.24 + 0.068 * k as f32;
            let colour = if k % 2 == 0 { VEIN } else { ARTERY };
            let way: Vec<Vec3> = (0..=14)
                .map(|n| {
                    let u = n as f32 / 14.0;
                    let arch = 4.0 * u * (1.0 - u);
                    let t =
                        t * (1.0 - 0.10 * arch) + 0.012 * (u * 17.0 + k as f32 * 2.0).sin() * arch;
                    let p = shoe
                        .along(i, t * a.web)
                        .lerp(shoe.along(i + 1, t * b.web), u);
                    place(p - Vec3::Y * 0.35 * r * arch)
                })
                .collect();
            c.rod(SOFT, colour, &way, |t| {
                r * 0.05 * (0.55 + 0.9 * (2.0 * t - 1.0).abs())
            });
        }
    }
}
