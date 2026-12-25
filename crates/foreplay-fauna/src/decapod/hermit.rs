//! The blueband hermit crab of the Californian tide pools, in the shell of a
//! purple-ringed top snail.

use super::{
    Claw, Eye, Feeler, House, Leg, Look, Part, Place, Plan, cloud, dots, link, lobster::night,
};
use crate::coat::smooth;
use bevy_math::vec3;

const fn walker(root: [f32; 3], k: f32, foot: [f32; 2]) -> Leg {
    Leg {
        root,
        links: [
            link(8.2 * k, 1.35, 1.80),
            link(4.4 * k, 1.25, 1.55),
            link(6.6 * k, 1.10, 1.40),
            link(7.2 * k, 0.85, 1.05),
        ],
        foot,
        nip: false,
    }
}

pub static BLUEBAND: Plan = Plan {
    name: "hermitcrab",
    shell: &[
        [-13.0, 0.0, 0.0, 0.0, 0.0],
        [-12.8, 0.0, 2.6, 2.2, 2.0],
        [-9.0, 0.0, 3.9, 3.2, 2.8],
        [-4.0, 0.0, 4.1, 3.3, 3.0],
        [0.0, 0.0, 3.9, 3.0, 2.9],
        [3.0, 0.0, 3.4, 2.4, 2.5],
        [4.5, -0.2, 2.5, 1.5, 1.7],
        [5.0, -0.4, 1.4, 0.7, 0.9],
        [5.2, -0.5, 0.0, 0.0, 0.0],
    ],
    full: 0.88,
    high: 8.8,
    nose: 0.10,
    fork: None,
    thorns: &[],
    rough: (0, 0.0),
    tail: None,
    claw: Some(Claw {
        root: [2.7, -1.7, 3.0],
        arm: [
            link(6.6, 1.75, 2.10),
            link(5.4, 2.05, 2.35),
            link(9.6, 2.75, 2.15),
        ],
        palm: 0.56,
        ways: [
            [0.55, -0.02, 0.85],
            [0.30, -0.30, 0.95],
            [-0.16, -0.42, 0.90],
        ],
        open: 0.16,
        other: 1.32,
        knobs: (7, 0.30),
        hook: 0.22,
    }),
    legs: &[
        walker([3.2, -1.7, 1.2], 1.0, [14.5, 13.5]),
        walker([3.3, -1.7, -1.4], 1.06, [18.5, 3.5]),
    ],
    feelers: &[
        Feeler {
            root: [2.5, 0.3, 4.2],
            base: [[1.7, 0.72], [1.6, 0.58], [2.2, 0.44]],
            way: [0.42, 0.10, 1.0],
            whip: [27.0, 0.27],
            whips: 1,
            bend: [0.75, 0.22, 0.10],
        },
        Feeler {
            root: [0.7, 0.4, 4.6],
            base: [[1.8, 0.36], [2.2, 0.27], [2.4, 0.23]],
            way: [0.18, 0.50, 1.0],
            whip: [2.6, 0.20],
            whips: 2,
            bend: [0.12, -0.55, 0.2],
        },
    ],
    eye: Eye {
        root: [1.25, 1.2, 3.8],
        way: [0.42, 0.62, 0.80],
        stalk: 3.3,
        ball: 0.80,
        oval: 1.0,
    },
    mouth: ([1.5, -1.9, 3.4], 5.2, 0.62),
    doors: false,
    plates: &[],
    scale: [0.0, 0.0],
    hairy: 0.85,
    moss: 0,
    paint: blueband,
    sideways: false,
    house: Some(House {
        tall: 27.0,
        turns: 7.0,
        grow: 1.62,
        wide: 0.60,
        point: [-0.58, 0.36, -0.73],
        side: [-1.0, 0.10, 0.0],
        door: [-0.6, 0.6, -5.4],
    }),
};

fn hue(r: f32, g: f32, b: f32) -> Look {
    Look::of(vec3(r, g, b))
}

fn blueband(s: &Place) -> Look {
    let p = s.p + vec3(40.0 * s.side, 9.0 * s.nth as f32, 13.0 * s.seg as f32);
    let big = cloud(p * 0.55);
    let fine = cloud(p * 3.6);
    let olive = hue(0.115, 0.082, 0.034);
    let bark = hue(0.050, 0.034, 0.020);
    let blue = hue(0.040, 0.150, 0.400);
    let flame = hue(0.62, 0.115, 0.022);
    let mut c = olive.over(bark, smooth(-0.25, 0.40, big));
    c.colour *= 1.0 + 0.35 * fine;
    // Dark specks, as if pricked with a pen.
    let (d, own) = dots(p * 1.9);
    let speck = smooth(0.36, 0.24, d) * smooth(0.30, 0.42, own);
    c = c.over(hue(0.016, 0.014, 0.014), 0.80 * speck);
    c.lift = 0.02 * fine;
    match s.part {
        Part::Shell => {
            c = c.over(hue(0.090, 0.105, 0.080), 0.5 * smooth(0.0, 0.4, fine));
            let neck = (s.p.z + 3.6 - 2.0 * (s.u - s.u.round()).abs()).abs();
            c.lift -= 0.16 * smooth(0.5, 0.1, neck);
            // A pale rim with a small peak between the eyes, and hollows
            // where the stalks sit.
            let rim = smooth(0.35, 0.1, (s.p.z - 4.35).abs());
            c = c.over(hue(0.34, 0.200, 0.090), 0.6 * rim);
            c.lift += 0.14 * rim + 0.35 * smooth(0.8, 0.1, s.p.x.abs()) * smooth(3.0, 4.4, s.p.z);
            c.lift += super::hollow(s.p, [1.35, 1.1, 4.0], 1.0, 0.35);
            c = c.over(flame, 0.30 * smooth(4.6, 5.1, s.p.z));
        }
        Part::Arm | Part::Hand | Part::Finger => {
            // Pale grains stand close together on it.
            let (d, own) = dots(p * 2.05 + 31.0);
            let grain = smooth(0.40, 0.18, d) * smooth(0.10, 0.25, own);
            c = c.over(hue(0.36, 0.33, 0.22), (0.55 + 0.3 * big) * grain);
            c.lift += 0.10 * grain;
            let tip = match s.part {
                Part::Finger => smooth(0.72, 0.95, s.t),
                Part::Hand => smooth(0.88, 0.98, s.t),
                _ => 0.0,
            };
            c = c.over(hue(0.30, 0.34, 0.36), 0.8 * tip);
            c.rough = 0.30;
        }
        Part::Knob => c = hue(0.46, 0.42, 0.32),
        Part::Leg => {
            if s.seg == 3 {
                // The bands it is named for, and dark stripes on them.
                let band = smooth(0.02, 0.08, s.t) * smooth(0.40, 0.32, s.t);
                c = c.over(blue, 0.92 * band);
                let line = smooth(0.4, 0.8, (s.u * std::f32::consts::TAU * 3.0).cos());
                c = c.over(
                    hue(0.030, 0.100, 0.300),
                    0.75 * line * smooth(0.36, 0.5, s.t),
                );
                c = c.over(hue(0.040, 0.026, 0.014), smooth(0.88, 0.95, s.t));
            }
            if s.seg == 2 {
                c = c.over(blue, 0.85 * smooth(0.84, 0.93, s.t));
            }
            let knee = smooth(0.08, 0.02, s.t).max(smooth(0.94, 0.99, s.t));
            c = c.over(
                hue(0.21, 0.150, 0.075),
                0.6 * knee * f32::from(u8::from(s.seg < 2)),
            );
            c.rough = 0.28;
        }
        Part::Base => {
            c = flame;
            c.colour *= 1.0 + 0.3 * fine;
            if s.nth == 1 {
                c = hue(0.36, 0.115, 0.050).over(blue, 0.6 * smooth(0.6, 0.9, s.t));
            }
        }
        Part::Whip => {
            c = hue(0.66, 0.150, 0.020);
            let turn = if s.nth == 0 { 70.0 } else { 14.0 };
            let ring = (s.t * turn * std::f32::consts::TAU).sin();
            c.colour *= 1.0 + 0.22 * ring;
            c.lift = 0.02 * ring;
        }
        Part::Stalk => {
            c = hue(0.46, 0.150, 0.045).over(hue(0.10, 0.060, 0.030), smooth(-0.1, 0.3, big));
            c = c.over(hue(0.62, 0.52, 0.34), smooth(0.70, 0.85, s.t));
        }
        Part::Eye => c = night(s),
        Part::Mouth => {
            c = hue(0.34, 0.120, 0.060).over(hue(0.110, 0.060, 0.030), smooth(-0.1, 0.3, big));
        }
        Part::Hair => c = hue(0.24, 0.150, 0.070),
        _ => {}
    }
    c
}
