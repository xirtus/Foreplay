//! The elegant tern: silver grey and white, with a long orange bill, a shaggy
//! black crest and a forked tail. Its outline and wing are measured from
//! photographs in the public domain (iNaturalist, CC0), the sizes are AVONET's.
//! Nothing of the pictures is in here but the measures.

use crate::beak::{Bill, Lid, clouds, seam, sheets, slit};
use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    COVERT, Face, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH, Tail,
};
use crate::shape::spots;
use crate::webfoot::{Foot, Toe};
use crate::wing::{Arm, Manner, level};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_motion::animal::air;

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
                smooth(0.06, -0.06, s.r - low + 0.10 * (s.own - 0.5)) * smooth(0.63, 0.55, s.q);
            (WHITE * tone).lerp(BLACK * (1.0 + 0.4 * s.own), cap)
        }
    }
}

/// Orange, paler and yellower to the tip.
fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let wear = sheets(q);
    let red = vec3(0.68, 0.075, 0.014) * (1.0 + 0.10 * wear);
    let mut c = red
        .lerp(
            vec3(0.74, 0.140, 0.018),
            smooth(18.0, 46.0, q.z + 3.0 * wear),
        )
        .lerp(vec3(0.78, 0.480, 0.110), smooth(50.0, 62.0, q.z));
    // Thin horn shows the light along the ridge.
    c = c.lerp(vec3(0.80, 0.24, 0.05), 0.4 * smooth(0.6, 1.0, h));
    let scratch = smooth(0.30, 0.62, clouds(vec2(q.z * 0.16, q.y * 1.5)));
    c = c.lerp(vec3(0.80, 0.42, 0.20), 0.18 * scratch);
    if upper {
        c *= 1.0 - 0.95 * slit(q, HOLE[0], HOLE[1], [0.85, 0.45]);
    }
    c * (1.0 - 0.55 * smooth(0.10, 0.0, h))
}

/// So thin between the nostrils that the sky shows through.
const HOLE: [[f32; 2]; 2] = [[14.6, 4.9], [6.6, 5.8]];
const GROOVE: &[[f32; 2]] = &[[0.0, 6.0], [6.6, 5.6], [14.6, 4.7], [27.0, 3.3]];

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let edge = 0.30 * smooth(0.13, 0.0, h) + 0.025 * sheets(q);
    if upper {
        edge + 0.30 * seam(q.y - level(GROOVE, q.z), 0.9) * smooth(27.0, 16.0, q.z)
            + 1.7 * slit(q, HOLE[0], HOLE[1], [0.65, 0.30])
    } else {
        edge + 0.22 * seam(q.y + 2.6, 0.8) * smooth(34.0, 14.0, q.z)
    }
}

fn skin(q: Vec3) -> (Vec3, f32) {
    let fold = spots(vec2(q.z * 1.2, q.y * 3.6));
    (vec3(0.56, 0.150, 0.030) * (1.0 + 0.15 * fold), 0.04 * fold)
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
    who: foreplay_eyes::AnimalEye::Tern,
    stand: Shape {
        line: &[
            [0.9, -17.2, 23.2, 12.5, 14.3],
            [1.1, -25.6, 28.4, 19.2, 16.1],
            [-0.6, -33.7, 34.8, 23.0, 17.4],
            [-4.2, -41.0, 39.4, 26.0, 18.3],
            [-10.2, -47.3, 41.3, 27.5, 18.9],
            [-18.9, -51.8, 41.6, 28.5, 19.7],
            [-34.6, -55.0, 33.2, 31.0, 20.6],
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
        bow: 0.1,
    },
    fly: Shape {
        line: &[
            [0.8, -17.1, 22.0, 13.4, 14.3],
            [1.5, -25.6, 26.8, 24.7, 16.0],
            [0.9, -34.1, 29.1, 31.2, 17.0],
            [1.3, -42.6, 29.8, 29.6, 17.4],
            [1.1, -51.1, 29.6, 27.1, 17.9],
            [-0.6, -59.5, 26.1, 26.4, 19.1],
            [-2.2, -68.0, 23.5, 28.0, 20.6],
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
        bow: 0.08,
    },
    bill: Bill {
        ridge: &[
            [-8.0, 16.1],
            [-2.4, 13.3],
            [3.2, 11.5],
            [8.7, 10.4],
            [14.3, 9.4],
            [19.9, 8.4],
            [25.5, 7.6],
            [31.1, 6.6],
            [36.7, 5.7],
            [42.2, 4.0],
            [47.8, 2.1],
            [50.7, 0.9],
            [53.6, -0.2],
            [56.4, -1.5],
            [59.2, -2.9],
            [62.0, -4.2],
        ],
        mouth: &[
            [-8.0, -0.7],
            [-2.4, -0.2],
            [3.2, 0.3],
            [8.7, 0.5],
            [14.3, 0.6],
            [19.9, 0.8],
            [25.5, 0.8],
            [31.1, 0.5],
            [36.7, -0.0],
            [42.2, -0.9],
            [47.8, -1.9],
            [50.6, -2.5],
            [53.4, -3.1],
            [56.2, -3.5],
            [59.0, -3.9],
            [61.8, -4.4],
        ],
        lip: &[
            [-8.0, -1.0],
            [-2.5, -0.5],
            [3.1, -0.0],
            [8.6, 0.1],
            [14.2, 0.3],
            [19.7, 0.5],
            [25.2, 0.5],
            [30.8, 0.2],
            [36.3, -0.3],
            [41.9, -1.1],
            [47.4, -2.1],
            [50.1, -2.7],
            [52.9, -3.3],
            [55.7, -3.8],
            [58.5, -4.1],
            [61.2, -4.5],
        ],
        under: &[
            [-8.0, -6.9],
            [-2.5, -5.8],
            [3.1, -5.0],
            [8.6, -4.6],
            [14.2, -4.7],
            [19.7, -5.1],
            [25.2, -5.0],
            [30.8, -4.8],
            [36.3, -4.7],
            [41.9, -4.6],
            [47.4, -4.6],
            [50.2, -4.6],
            [52.9, -4.7],
            [55.7, -4.7],
            [58.5, -4.7],
            [61.3, -4.7],
        ],
        gape: &[[-16.2, -1.5], [-7.5, -0.7], [2.1, 0.3]],
        bare: &[
            [-1.1, 13.3],
            [0.9, 9.5],
            [3.0, 6.6],
            [0.7, 4.8],
            [-5.3, 3.4],
            [-11.3, 0.5],
            [-16.2, -1.2],
            [-16.1, -2.0],
            [-8.6, -2.6],
            [-3.5, -3.3],
            [-5.8, -5.9],
            [-9.4, -7.5],
        ],
        root: &[[-99.0, -99.0], [99.0, -99.0]],
        wide: &[
            [-12.0, 6.0],
            [4.0, 5.0],
            [12.0, 4.4],
            [30.0, 3.0],
            [50.0, 1.6],
            [62.5, 0.25],
        ],
        eye: vec2(12.4, -21.7),
        jaw: 99.0,
        horn,
        cut,
        skin,
        clear: 0.25,
        wear: 1.0,
    },
    ball: 5.4,
    open: 4.0,
    iris: vec3(0.020, 0.012, 0.009),
    pupil: 0.6,
    fleck: (vec3(0.034, 0.018, 0.010), 0.4),
    lid: Lid {
        ring: vec3(0.012, 0.011, 0.011),
        bead: vec3(0.030, 0.028, 0.028),
        beads: 34.0,
        bold: 0.5,
        fat: 0.17,
        corners: [0.06, 0.06],
        shade: 0.035,
        almond: [0.0, 1.0],
    },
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
    brow: 1.0,
    throat: 0.0,
    sleek: 1.0,
    crest: [0.44, 0.17, 30.0],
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
        small: 1.0,
        droop: 0.0,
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
        rest: 0.0,
    },
    legs: Legs {
        hip: vec3(13.0, -172.0, -112.0),
        hock: vec3(14.0, -206.0, -108.0),
        foot: vec3(15.0, -234.0, -100.0),
        thick: 2.0,
        toe: 26.0,
        make: &Foot {
            toes: &[
                Toe {
                    turn: -0.52,
                    long: 0.68,
                    fat: 0.92,
                    bones: &[0.55, 0.45],
                    web: 0.94,
                },
                Toe {
                    turn: -0.04,
                    long: 1.0,
                    fat: 1.0,
                    bones: &[0.42, 0.33, 0.25],
                    web: 0.82,
                },
                Toe {
                    turn: 0.44,
                    long: 0.86,
                    fat: 0.94,
                    bones: &[0.34, 0.25, 0.21, 0.20],
                    web: 0.88,
                },
            ],
            middle: 1,
            free: 0.20,
            cut: 0.26,
            plates: true,
            deep: 1.05,
            claw: 2.8,
            comb: false,
            grip: 0.0,
            plate: vec3(0.026, 0.024, 0.024),
            grain: vec3(0.020, 0.018, 0.018),
            line: vec3(0.005, 0.005, 0.005),
            worn: vec3(0.095, 0.085, 0.080),
            web: vec3(0.018, 0.016, 0.016),
            vein: vec3(0.030, 0.024, 0.022),
            sole: vec3(0.300, 0.110, 0.022),
            joint: vec3(0.034, 0.030, 0.028),
            horn: [vec3(0.030, 0.026, 0.024), vec3(0.008, 0.008, 0.008)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 215.0,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 11.0,
        way: &air::TERN,
        span: 1.01,
        tip: [0.17, 0.326],
        busy: true,
        waves: 0.0,
        bow: 0.0,
        gaze: 0.8,
    },
    hunt: Hunt::Plunge(6.0),
    draft: 0.28,
    face: Face {
        deep: 0.80,
        hackle: 1.0,
        sheen: 0.35,
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};
