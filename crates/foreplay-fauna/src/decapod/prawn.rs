//! Shrimps and prawns: light shells that let the light in.

use super::lobster::night;
use super::{Eye, Feeler, Leg, Look, Part, Place, Plan, Tail, cloud, dots, link, plate, thorn};
use crate::coat::smooth;
use bevy_math::vec3;

const fn stilt(root: [f32; 3], k: f32, foot: [f32; 2], nip: bool) -> Leg {
    Leg {
        root,
        links: [
            link(28.0 * k, 1.45, 1.6),
            link(15.0 * k, 1.10, 1.2),
            link(18.0 * k, 0.95, 1.0),
            link(7.0 * k, 0.72, 0.75),
        ],
        foot,
        nip,
    }
}

/// The spot prawn of the canyons off Monterey: striped shell, banded legs
/// and four white spots.
pub static SPOT: Plan = Plan {
    name: "spotprawn",
    shell: &[
        [-31.0, 0.0, 0.0, 0.0, 0.0],
        [-31.0, 0.0, 10.0, 12.0, 11.0],
        [-28.0, 0.0, 11.2, 13.2, 12.6],
        [-16.0, 0.0, 12.0, 14.0, 13.6],
        [-2.0, 0.0, 11.6, 13.6, 13.4],
        [10.0, 0.5, 10.4, 12.0, 12.2],
        [20.0, 1.5, 8.6, 9.6, 10.4],
        [28.0, 2.6, 6.4, 6.8, 8.2],
        [33.0, 3.4, 4.0, 4.2, 5.4],
        [34.5, 3.8, 0.0, 0.0, 0.0],
    ],
    full: 0.98,
    high: 36.0,
    nose: 0.10,
    fork: None,
    thorns: &[
        // The saw on its brow.
        thorn(0.780, 0.0, [0.0, 0.15, 1.0], 62.0, 2.1),
        thorn(0.440, 0.0, [0.0, 0.55, 1.0], 3.0, 0.9),
        thorn(0.500, 0.0, [0.0, 0.52, 1.0], 3.2, 0.9),
        thorn(0.555, 0.0, [0.0, 0.50, 1.0], 3.4, 0.9),
        thorn(0.610, 0.0, [0.0, 0.48, 1.0], 3.6, 0.9),
        thorn(0.660, 0.0, [0.0, 0.46, 1.0], 3.8, 0.9),
        thorn(0.710, 0.0, [0.0, 0.45, 1.0], 3.9, 0.9),
        thorn(0.755, 0.0, [0.0, 0.45, 1.0], 3.9, 0.9),
        thorn(0.850, 0.200, [0.30, 0.0, 1.0], 4.0, 0.8),
    ],
    rough: (0, 0.0),
    tail: Some(Tail {
        rings: [
            [13.0, 10.8, 13.0, 9.0],
            [15.0, 10.8, 13.2, 9.0],
            [17.0, 10.0, 13.0, 8.4],
            [14.0, 8.2, 10.6, 7.0],
            [13.0, 6.7, 8.8, 6.1],
            [19.0, 5.3, 7.0, 5.1],
        ],
        curl: [0.02, 0.06, 0.16, 0.24, 0.16, 0.08],
        flap: 11.0,
        fan: [[23.0, 3.4], [25.0, 5.4]],
        spread: 0.22,
        paddle: 15.0,
    }),
    claw: None,
    legs: &[
        stilt([5.0, -10.5, 18.0], 0.86, [20.0, 58.0], true),
        stilt([5.6, -11.0, 12.0], 1.06, [40.0, 46.0], true),
        stilt([6.0, -11.5, 5.0], 1.12, [54.0, 20.0], false),
        stilt([6.0, -11.5, -2.0], 1.10, [54.0, -8.0], false),
        stilt([5.8, -11.0, -9.0], 1.04, [46.0, -34.0], false),
    ],
    feelers: &[
        Feeler {
            root: [5.0, -1.0, 30.0],
            base: [[5.0, 2.3], [4.5, 1.9], [5.0, 1.5]],
            way: [0.14, -0.05, 1.0],
            whip: [215.0, 0.70],
            whips: 1,
            bend: [0.72, 0.10, -0.55],
        },
        Feeler {
            root: [2.6, 1.5, 33.0],
            base: [[6.0, 1.3], [4.0, 1.1], [4.0, 1.0]],
            way: [0.18, 0.10, 1.0],
            whip: [44.0, 0.50],
            whips: 2,
            bend: [0.35, 0.15, 0.0],
        },
    ],
    eye: Eye {
        root: [4.4, 6.0, 27.0],
        way: [0.86, 0.38, 0.50],
        stalk: 4.4,
        ball: 3.7,
        oval: 1.0,
    },
    mouth: ([3.2, -8.0, 22.0], 22.0, 1.3),
    doors: false,
    plates: &[
        plate(4, [1.4, -6.6, 27.0], [1.5, 1.8, 2.0], 0.3),
        plate(3, [0.0, -4.2, 29.5], [2.6, 1.6, 2.4], 0.4),
    ],
    scale: [48.0, 4.6],
    hairy: 0.5,
    moss: 0,
    paint: spot,
    sideways: false,
    house: None,
};

fn spot(s: &Place) -> Look {
    let p = s.p
        + vec3(
            300.0 * s.side,
            60.0 * s.nth as f32 + 23.0 * s.seg as f32,
            0.0,
        );
    let big = cloud(p * 0.13);
    let fine = cloud(p * 1.6);
    let around = (s.u - s.u.round()).abs();
    let flesh = Look {
        clear: 0.62,
        rough: 0.16,
        ..Look::of(vec3(0.50, 0.108, 0.052))
    };
    let white = Look {
        clear: 0.18,
        rough: 0.24,
        ..Look::of(vec3(0.62, 0.54, 0.48))
    };
    let red = Look {
        clear: 0.30,
        rough: 0.20,
        ..Look::of(vec3(0.42, 0.028, 0.016))
    };
    let (d, own) = dots(p * 1.5);
    // Red grains in a clear skin.
    let grain = smooth(0.42, 0.18, d) * smooth(0.2, 0.6, own);
    let mut c = flesh;
    c.colour *= 1.0 + 0.16 * big;
    c = c.over(red, 0.40 * grain);
    match s.part {
        Part::Shell => {
            // White stripes along its flank.
            let y = s.p.y - 0.14 * s.p.z + 0.35 * big;
            let band = |at: f32, half: f32| smooth(half + 0.35, half - 0.35, (y - at).abs());
            let there = smooth(-23.0, -17.0, s.p.z) * smooth(24.0, 16.0, s.p.z);
            let bands = band(5.6, 0.75).max(band(0.6, 1.0)).max(band(-4.8, 1.15));
            c = c.over(
                red,
                0.55 * smooth(3.6, 1.0, (y - 0.4).abs() - 5.0) * there * smooth(0.42, 0.30, around),
            );
            c = c.over(white, 0.92 * bands * there);
            c.lift -= 0.35 * smooth(1.0, 0.1, (s.p.z + 27.0).abs());
        }
        Part::Ring => {
            c = c.over(
                red,
                0.45 * smooth(0.10, 0.40, big + 0.3 * smooth(0.10, 0.0, around)),
            );
            // The four spots: on the first ring and on the fifth.
            if s.nth == 0 || s.nth == 4 {
                let r = if s.nth == 0 { 2.3 } else { 1.8 };
                let at = vec3((around - 0.105) * 62.0, 0.0, (s.t - 0.50) * 34.0);
                let d = at.length() + 0.3 * fine;
                c = c.over(red, 0.8 * smooth(r + 1.6, r + 0.3, d));
                c = c.over(
                    Look {
                        clear: 0.0,
                        ..white
                    },
                    smooth(r + 0.3, r - 0.3, d),
                );
            }
            c = c.over(red, 0.6 * smooth(0.735, 0.765, s.t));
        }
        Part::Mouth if s.nth < 9 => c = white.over(red, 0.6 * smooth(0.0, 0.4, fine)),
        Part::Flap => c = c.over(white, 0.35 * smooth(0.1, 0.4, big)),
        Part::Fan => {
            c = c.over(red, 0.65 * smooth(0.45, 0.95, s.t));
            c.lift = 0.05 * (s.p.x * 6.0).sin();
        }
        Part::Leg | Part::Mouth => {
            // Bands of red and white.
            let turn = [2.3, 1.5, 2.0, 1.0][s.seg.min(3)] * std::f32::consts::TAU;
            let band = (s.t * turn + 0.7 * s.nth as f32).sin();
            let knee = smooth(0.10, 0.05, s.t).max(smooth(0.90, 0.95, s.t));
            c = red.over(white, 0.80 * smooth(0.05, 0.45, band) * (1.0 - knee));
        }
        Part::Whip => {
            let band = (s.t * if s.nth == 0 { 60.0 } else { 26.0 }).sin();
            c = red.over(white, 0.7 * smooth(0.55, 0.85, band));
        }
        Part::Base => c = c.over(red, 0.5),
        Part::Thorn => {
            c = c.over(red, 0.65);
            if s.nth == 0 {
                // Teeth of the saw, above and below.
                let saw = (s.t * 13.0).fract();
                let edge = smooth(0.06, 0.02, around) * smooth(0.95, 0.80, s.t)
                    + 0.7 * smooth(0.44, 0.48, around) * smooth(0.45, 0.6, s.t);
                c.lift = 1.7 * saw * edge * (1.0 - 0.5 * s.t);
            }
        }
        Part::Stalk => c = c.over(red, 0.5),
        Part::Eye => c = night(s),
        Part::Hair => {
            c = Look {
                clear: 0.5,
                ..Look::of(vec3(0.70, 0.35, 0.20))
            }
        }
        _ => {}
    }
    c.lift += if s.part == Part::Eye {
        0.0
    } else {
        0.03 * fine
    };
    c
}
