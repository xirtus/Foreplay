//! The elegant tern: silver grey and white, with a long orange bill, a shaggy
//! black crest and a forked tail. Its outline and wing are measured from
//! photographs in the public domain (iNaturalist, CC0), the sizes are AVONET's.
//! Nothing of the pictures is in here but the measures.

use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    Bill, COVERT, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH, Tail,
};
use crate::shape::spots;
use crate::wing::{Arm, Manner};
use bevy_math::{Vec3, vec2, vec3};

const WHITE: Vec3 = Vec3::new(0.80, 0.80, 0.795);
const PEARL: Vec3 = Vec3::new(0.435, 0.460, 0.490);
const BLACK: Vec3 = Vec3::new(0.012, 0.011, 0.012);

fn paint(s: Spot) -> Vec3 {
    let tone = 0.96 + 0.08 * s.own;
    let pearl = PEARL * tone * (1.0 + 0.10 * smooth(0.8, 0.95, s.u));
    match s.kind {
        MANTLE => {
            let on = smooth(1.0, 1.15, s.q) * smooth(2.7, 2.5, s.q);
            WHITE.lerp(pearl, on)
        }
        COVERT => pearl,
        UPPER_COVERT => pearl.lerp(WHITE, 0.6 * smooth(0.08, 0.04, s.r)),
        TERTIAL => pearl.lerp(WHITE, smooth(0.86, 0.93, s.u)),
        ARM_QUILL => pearl.lerp(
            WHITE,
            if s.below {
                0.85
            } else {
                smooth(0.72, 0.84, s.u)
            },
        ),
        HAND_QUILL | QUILL => {
            // The outer ones are dark, with a silver bloom and pale inner webs.
            let n = s.count as f32;
            let dark = smooth(3.0, 7.5, n) * smooth(0.30, 0.75, s.u + 0.25 * s.v);
            let base = if s.below { WHITE * 0.72 } else { pearl * 0.9 };
            base.lerp(vec3(0.062, 0.060, 0.064), 0.92 * dark)
        }
        LINING | TAIL | THIGH => WHITE * tone,
        _ => {
            // The cap goes from the bill through the eye into the crest.
            let low = 1.22 + 0.22 * smooth(0.10, 0.30, s.q) - 0.45 * smooth(0.5, 0.85, s.q);
            let cap =
                smooth(0.06, -0.06, s.r - low + 0.10 * (s.own - 0.5)) * smooth(0.92, 0.80, s.q);
            (WHITE * tone).lerp(BLACK * (1.0 + 0.4 * s.own), cap)
        }
    }
}

fn horn(p: Vec3, _: f32, _: bool) -> Vec3 {
    let streak = spots(vec2(p.z * 0.16, p.y * 1.5)) + 0.5 * spots(vec2(p.z * 0.6, p.y * 3.0));
    let red = vec3(0.74, 0.150, 0.018) * (1.0 + 0.08 * streak);
    red.lerp(vec3(0.80, 0.42, 0.075), smooth(28.0, 58.0, p.z))
}

static ARM: Arm = Arm {
    shoulder: vec3(20.0, 6.0, -88.0),
    front: &[
        [-30.0, 26.0],
        [25.0, 6.0],
        [90.0, -20.0],
        [145.0, -40.0],
        [185.0, -44.0],
        [218.0, -32.0],
        [245.0, -12.0],
        [270.0, 12.0],
    ],
    thick: &[
        [-29.7, 17.0],
        [54.0, 12.75],
        [121.5, 8.5],
        [189.0, 5.1],
        [270.0, 1.7],
    ],
    chord: 62.0,
    elbow: 90.0,
    wrist: 185.0,
    tips: 270.0,
    size: 0.346,
};

pub static ELEGANT: Kind = Kind {
    name: "elegant tern",
    stand: Shape {
        line: &[
            [1.0, 2.0, 7.0, 7.5, 6.0],
            [0.0, -6.0, 13.0, 10.0, 10.0],
            [-1.0, -18.0, 18.5, 13.0, 14.5],
            [-6.0, -34.0, 23.0, 15.5, 17.5],
            [-17.0, -48.0, 26.0, 18.5, 19.0],
            [-34.0, -56.0, 27.0, 25.0, 21.0],
            [-54.0, -64.0, 27.0, 37.0, 25.0],
            [-76.0, -78.0, 30.0, 50.0, 31.0],
            [-98.0, -98.0, 33.0, 58.0, 36.0],
            [-116.0, -124.0, 35.0, 58.0, 38.0],
            [-130.0, -155.0, 34.0, 50.0, 36.0],
            [-139.0, -188.0, 28.0, 37.0, 31.0],
            [-145.0, -220.0, 20.0, 24.0, 25.0],
            [-149.0, -250.0, 11.0, 13.0, 19.0],
            [-153.0, -280.0, 5.0, 5.0, 16.0],
            [-158.0, -325.0, 3.0, 3.0, 20.0],
        ],
        marks: [115.0, 265.0, 300.0],
        eye: vec2(5.5, -19.0),
        bow: 0.06,
    },
    fly: Shape {
        line: &[
            [0.0, 2.0, 7.0, 7.5, 6.0],
            [0.0, -6.0, 13.0, 10.0, 10.0],
            [0.0, -18.0, 17.5, 13.0, 14.5],
            [-1.0, -34.0, 18.5, 16.0, 17.0],
            [-2.0, -52.0, 18.0, 19.0, 18.0],
            [-4.0, -75.0, 20.0, 25.0, 22.0],
            [-6.0, -100.0, 23.0, 31.0, 28.0],
            [-7.0, -130.0, 25.0, 33.0, 31.0],
            [-8.0, -165.0, 23.0, 29.0, 29.0],
            [-9.0, -200.0, 17.0, 21.0, 24.0],
            [-10.0, -230.0, 11.0, 13.0, 18.0],
            [-11.0, -255.0, 6.0, 7.0, 14.0],
            [-12.0, -285.0, 3.0, 3.0, 16.0],
            [-13.0, -330.0, 2.0, 2.0, 22.0],
        ],
        marks: [78.0, 210.0, 240.0],
        eye: vec2(5.0, -19.0),
        bow: 0.08,
    },
    bill: Bill {
        ridge: &[
            [-6.0, 7.2],
            [4.0, 6.8],
            [14.0, 6.4],
            [26.0, 5.4],
            [36.0, 4.0],
            [46.0, 2.0],
            [54.0, -0.3],
            [59.0, -2.3],
            [62.5, -4.3],
        ],
        mouth: &[
            [-10.0, -3.0],
            [4.0, -1.0],
            [14.0, -0.8],
            [26.0, -1.0],
            [36.0, -1.5],
            [46.0, -2.4],
            [54.0, -3.4],
            [59.0, -4.0],
            [62.0, -4.6],
        ],
        under: &[
            [-12.0, -7.0],
            [4.0, -7.2],
            [14.0, -7.3],
            [26.0, -7.0],
            [36.0, -6.2],
            [46.0, -5.6],
            [54.0, -5.2],
            [58.0, -5.0],
            [61.0, -4.9],
        ],
        wide: &[
            [-12.0, 6.0],
            [4.0, 5.0],
            [12.0, 4.4],
            [30.0, 3.0],
            [50.0, 1.6],
            [62.5, 0.25],
        ],
        horn,
        clear: 0.25,
    },
    ball: 4.7,
    open: 3.1,
    iris: vec3(0.02, 0.012, 0.009),
    pupil: 0.55,
    ring: vec3(0.012, 0.011, 0.011),
    plumes: &[
        [0.0, 3.5],
        [0.2, 6.0],
        [0.7, 11.0],
        [1.0, 16.0],
        [1.5, 24.0],
        [2.0, 28.0],
        [3.0, 30.0],
        [4.0, 26.0],
    ],
    slim: 0.27,
    bare: |_, _| -1.0,
    naked: |_| WHITE,
    crest: [0.62, 0.2, 15.0],
    shut: Shut {
        bend: 112.0,
        long: 320.0,
        top: &[[0.0, 0.46], [0.1, 0.24], [0.55, 0.2], [1.0, 0.26]],
        low: &[
            [0.0, 1.7],
            [0.15, 1.86],
            [0.35, 1.74],
            [0.7, 1.42],
            [1.0, 1.1],
        ],
        hand: 268.0,
        arm: 135.0,
        lance: 0.1,
    },
    arm: &ARM,
    reach: &[
        [-30.0, 80.0],
        [80.0, 76.0],
        [185.0, 66.0],
        [235.0, 50.0],
        [270.0, 36.0],
    ],
    hand: &[
        95.0, 104.0, 116.0, 131.0, 149.0, 170.0, 192.0, 214.0, 234.0, 248.0,
    ],
    arms: (18, [86.0, 78.0]),
    fingers: 0.1,
    tail: Tail {
        pairs: 6,
        long: [84.0, 152.0],
        half: 11.0,
        fan: 0.22,
    },
    legs: Legs {
        hip: vec3(13.0, -172.0, -112.0),
        hock: vec3(14.0, -206.0, -108.0),
        foot: vec3(15.0, -234.0, -100.0),
        thick: 2.5,
        toe: 26.0,
        four: false,
        colour: vec3(0.016, 0.015, 0.015),
        web: vec3(0.018, 0.017, 0.017),
        tucked: 215.0,
    },
    paint,
    manner: Manner {
        speed: 11.0,
        rate: 3.4,
        busy: true,
        waves: 0.0,
        sweep: 0.58,
        fold: 0.5,
        bow: 0.0,
        gaze: 0.8,
    },
    hunt: Hunt::Plunge(6.0),
    draft: 0.28,
};
