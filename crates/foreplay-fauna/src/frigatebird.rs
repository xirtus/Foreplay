//! The magnificent frigatebird, a male: black with a violet and green gloss,
//! the red pouch at its throat folded up, and the longest wings for its weight
//! of any bird. Its outline is measured from photographs in the public domain
//! (iNaturalist 472203538 and 463593499, CC0), the sizes are AVONET's. Nothing
//! of the pictures is in here but the measures.

use crate::beak::{Bill, Lid, clouds, pebbles, seam, sheets};
use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    COVERT, Face, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, Tail,
};
use crate::shape::spots;
use crate::webfoot::{Foot, Toe};
use crate::wing::{Arm, Manner, level};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_motion::animal::air;

const BLACK: Vec3 = Vec3::new(0.0120, 0.0115, 0.0125);

fn paint(s: Spot) -> Vec3 {
    let tone = 0.88 + 0.24 * s.own;
    let gloss = vec3(0.0135, 0.0125, 0.0225).lerp(vec3(0.0095, 0.0200, 0.0165), s.own);
    let hem = smooth(0.70, 0.92, s.v.abs().max(s.u));
    match s.kind {
        MANTLE => (gloss * 1.5 * tone).lerp(BLACK * 0.7, hem),
        // A band of worn, brown coverts runs over the wing.
        COVERT => (vec3(0.040, 0.031, 0.025) * tone).lerp(BLACK, 0.35 + 0.4 * hem),
        UPPER_COVERT => {
            let band = smooth(0.25, 0.45, s.r) * smooth(0.95, 0.7, s.r) * smooth(0.75, 0.5, s.q);
            BLACK.lerp(vec3(0.048, 0.037, 0.030) * tone, 0.8 * band)
        }
        HAND_QUILL | QUILL | ARM_QUILL | TERTIAL | TAIL => BLACK * if s.below { 1.9 } else { 1.1 },
        LINING => BLACK * 1.4 * tone,
        _ => BLACK.lerp(gloss, 0.6) * tone,
    }
}

/// Long plates the colour of old ivory and slate, and a dark nail.
fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let wear = sheets(q);
    let cloud = 1.3 * clouds(vec2(q.z * 0.10, q.y * 0.24 + 1.0));
    let ivory = vec3(0.50, 0.460, 0.400) * (1.0 + 0.08 * wear);
    let slate = vec3(0.235, 0.250, 0.290) * (1.0 + 0.10 * wear);
    let mut c = ivory.lerp(
        slate,
        smooth(-0.5, 0.8, cloud + smooth(20.0, 75.0, q.z) - 0.25),
    );
    let nail = vec3(0.090, 0.090, 0.102).lerp(vec3(0.030, 0.029, 0.031), smooth(2.0, -14.0, q.y));
    if upper {
        c = c.lerp(nail * (1.0 + 0.12 * wear), nailed(q));
        // Dark stains lie in the seam.
        let d = q.y - level(PLATE, q.z);
        c *= 1.0 - 0.60 * seam(d, 0.8) * (1.0 - nailed(q));
        c *= 1.0 - 0.30 * smooth(0.25, 0.8, spots(vec2(q.z * 0.3, q.y * 0.6 + 7.0))) * seam(d, 4.0);
    } else {
        c = (c * 0.86).lerp(nail, smooth(86.0, 92.0, q.z + 0.4 * q.y));
    }
    c.lerp(
        vec3(0.42, 0.27, 0.24),
        0.45 * smooth(4.0, -10.0, q.z) * smooth(0.5, 0.1, h),
    ) * (1.0 - 0.6 * smooth(0.08, 0.0, h))
}

/// The seam between the plate of the ridge and those of the sides.
const PLATE: &[[f32; 2]] = &[
    [-6.0, 13.4],
    [2.0, 9.4],
    [12.0, 6.6],
    [35.0, 3.4],
    [55.0, 3.2],
    [72.0, 5.0],
    [84.0, 6.6],
];

fn nailed(q: Vec3) -> f32 {
    smooth(
        -0.7,
        0.7,
        q.z - level(
            &[[-20.0, 84.0], [0.4, 88.0], [6.6, 82.0], [13.7, 86.0]],
            q.y,
        ),
    )
}

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let edge = 0.60 * smooth(0.12, 0.0, h) + 0.06 * sheets(q);
    if upper {
        let on = nailed(q);
        edge + 0.75 * seam(q.y - level(PLATE, q.z), 1.1) * (1.0 - on) + 1.4 * on * (1.0 - on)
            - 0.25 * on
    } else {
        let line = level(
            &[[-10.0, -9.0], [20.0, -8.6], [60.0, -7.2], [88.0, -5.0]],
            q.z,
        );
        edge + 0.45 * seam(q.y - line, 1.0) * smooth(92.0, 80.0, q.z)
    }
}

/// The pouch of a male hangs empty most of the year: red, lumpy leather.
fn skin(q: Vec3) -> (Vec3, f32) {
    let p = vec2(q.z + 0.6 * q.x, q.y);
    let lump = pebbles(p + 1.2 * spots(p * 0.3), 3.1);
    let small = pebbles(p, 1.2);
    let fold = spots(vec2(p.x * 0.16, p.y * 0.05));
    let red = vec3(0.68, 0.130, 0.095) * (0.45 + 0.55 * lump) * (0.85 + 0.15 * small);
    let red = red.lerp(vec3(0.74, 0.30, 0.23), 0.35 * lump * small);
    let pale = vec3(0.20, 0.165, 0.160) * (0.8 + 0.2 * small);
    let on = smooth(-9.0, -12.5, q.y);
    (
        pale.lerp(red, on),
        0.05 * small + on * (0.85 * lump + 1.0 * fold),
    )
}

static ARM: Arm = Arm {
    shoulder: vec3(38.0, 6.0, -150.0),
    front: &[
        [-70.0, 60.0],
        [60.0, 8.0],
        [230.0, -64.0],
        [350.0, -112.0],
        [440.0, -124.0],
        [510.0, -98.0],
        [580.0, -44.0],
        [640.0, 20.0],
    ],
    thick: &[
        [-70.4, 30.0],
        [128.0, 22.5],
        [288.0, 15.0],
        [448.0, 9.0],
        [640.0, 3.0],
    ],
    chord: 125.0,
    elbow: 230.0,
    wrist: 440.0,
    tips: 640.0,
    size: 0.821,
};

pub static MAGNIFICENT: Kind = Kind {
    name: "magnificent frigatebird",
    who: foreplay_eyes::AnimalEye::Frigatebird,
    stand: Shape {
        line: &[
            [7.0, -25.1, 37.0, 28.5, 23.4],
            [4.8, -37.3, 45.2, 30.9, 25.2],
            [-2.1, -48.6, 46.5, 32.9, 26.0],
            [-12.9, -57.8, 42.6, 34.6, 26.4],
            [-25.6, -65.0, 37.7, 35.5, 27.2],
            [-41.3, -69.9, 33.7, 38.2, 28.7],
            [-61.5, -73.9, 32.6, 44.7, 30.9],
            [-88.0, -84.0, 36.0, 56.0, 40.0],
            [-122.0, -106.0, 46.0, 72.0, 51.0],
            [-152.0, -138.0, 51.0, 80.0, 57.0],
            [-178.0, -176.0, 52.0, 76.0, 57.0],
            [-202.0, -220.0, 47.0, 64.0, 52.0],
            [-226.0, -266.0, 37.0, 48.0, 44.0],
            [-250.0, -312.0, 26.0, 32.0, 35.0],
            [-272.0, -356.0, 16.0, 18.0, 27.0],
            [-294.0, -402.0, 9.0, 9.0, 24.0],
            [-330.0, -480.0, 5.0, 5.0, 26.0],
            [-385.0, -610.0, 3.0, 3.0, 30.0],
        ],
        marks: [170.0, 420.0, 480.0],
        bow: 0.34,
    },
    fly: Shape {
        line: &[
            [2.1, -23.2, 33.2, 29.7, 22.9],
            [0.2, -31.7, 40.4, 36.1, 24.6],
            [-3.0, -40.2, 42.9, 39.4, 25.6],
            [-5.4, -48.7, 42.4, 40.8, 26.5],
            [-7.2, -57.1, 39.8, 43.2, 27.9],
            [-7.7, -65.5, 37.2, 47.5, 29.7],
            [-8.2, -73.9, 36.4, 53.6, 31.6],
            [-10.0, -115.0, 38.0, 60.0, 42.0],
            [-13.0, -160.0, 42.0, 64.0, 51.0],
            [-15.0, -215.0, 42.0, 61.0, 54.0],
            [-16.0, -270.0, 37.0, 50.0, 48.0],
            [-17.0, -325.0, 28.0, 36.0, 38.0],
            [-18.0, -375.0, 18.0, 22.0, 28.0],
            [-19.0, -420.0, 9.0, 11.0, 22.0],
            [-21.0, -480.0, 5.0, 5.0, 24.0],
            [-25.0, -620.0, 3.0, 3.0, 30.0],
        ],
        marks: [110.0, 340.0, 395.0],
        bow: 0.12,
    },
    bill: Bill {
        ridge: &[
            [-14.0, 20.6],
            [-4.5, 15.3],
            [5.1, 11.9],
            [14.6, 9.5],
            [24.1, 8.2],
            [33.6, 7.1],
            [43.2, 6.9],
            [52.7, 6.9],
            [62.2, 8.4],
            [71.8, 10.4],
            [81.3, 12.8],
            [91.4, 12.7],
            [100.0, 7.3],
            [105.3, -1.3],
            [106.7, -11.2],
            [105.4, -21.4],
        ],
        mouth: &[
            [-14.0, 0.3],
            [-4.5, -0.5],
            [5.1, -1.7],
            [14.6, -2.6],
            [24.1, -3.3],
            [33.6, -3.2],
            [43.2, -3.1],
            [52.7, -3.1],
            [62.2, -2.7],
            [71.8, -2.2],
            [81.3, -0.4],
            [88.0, -0.7],
            [94.2, -3.9],
            [99.0, -8.9],
            [102.8, -14.8],
            [105.1, -21.5],
        ],
        lip: &[
            [-14.0, -0.5],
            [-4.8, -1.2],
            [4.4, -2.3],
            [13.6, -3.2],
            [22.8, -3.9],
            [32.0, -3.9],
            [41.1, -3.8],
            [50.3, -3.8],
            [59.5, -3.6],
            [68.7, -3.1],
            [77.9, -2.0],
            [83.2, -1.3],
            [88.2, -2.4],
            [93.1, -4.7],
            [97.1, -8.2],
            [100.9, -12.1],
        ],
        under: &[
            [-14.0, -21.1],
            [-4.8, -18.2],
            [4.4, -15.0],
            [13.6, -13.4],
            [22.8, -12.4],
            [32.0, -11.8],
            [41.1, -11.5],
            [50.3, -10.7],
            [59.5, -9.8],
            [68.7, -9.0],
            [77.9, -8.4],
            [82.8, -8.2],
            [87.7, -8.2],
            [92.6, -8.6],
            [97.3, -9.8],
            [101.4, -12.6],
        ],
        gape: &[[-41.0, -2.6], [-23.1, 0.5], [-10.3, 0.2], [6.4, -1.9]],
        bare: &[
            [-6.5, 19.6],
            [-5.5, 13.2],
            [-13.9, 10.7],
            [-22.0, 1.9],
            [-41.2, -2.0],
            [-40.8, -3.5],
            [-22.5, -1.2],
            [-12.8, -4.3],
            [-12.3, -10.4],
            [-5.9, -13.0],
            [-7.7, -21.9],
        ],
        root: &[[-99.0, -99.0], [99.0, -99.0]],
        wide: &[
            [-16.0, 11.0],
            [2.0, 10.0],
            [20.0, 8.6],
            [50.0, 7.2],
            [90.0, 6.8],
            [105.0, 4.5],
            [113.0, 0.5],
        ],
        eye: vec2(13.8, -39.4),
        jaw: 99.0,
        horn,
        cut,
        skin,
        clear: 0.25,
        wear: 1.0,
    },
    ball: 9.6,
    open: 7.0,
    iris: vec3(0.026, 0.015, 0.010),
    pupil: 0.62,
    fleck: (vec3(0.045, 0.024, 0.013), 0.4),
    lid: Lid {
        ring: vec3(0.026, 0.028, 0.040),
        bead: vec3(0.050, 0.055, 0.075),
        beads: 36.0,
        bold: 0.9,
        fat: 0.30,
        corners: [0.05, 0.05],
        shade: 0.035,
        almond: [0.0, 1.0],
    },
    plumes: &[
        [0.0, 6.0],
        [0.2, 9.0],
        [0.7, 16.0],
        [1.0, 30.0],
        [1.5, 46.0],
        [2.0, 46.0],
        [3.0, 44.0],
        [4.0, 40.0],
    ],
    slim: 0.22,
    bare: |s, _| {
        let long = smooth(0.02, 0.10, s.q) * smooth(1.02, 0.55, s.q);
        s.r - (3.2 - 0.62 * long)
    },
    brow: 1.0,
    throat: 0.0,
    sleek: 1.0,
    crest: [0.40, 0.26, 20.0],
    shut: Shut {
        bend: 170.0,
        long: 600.0,
        top: &[[0.0, 0.46], [0.1, 0.24], [0.55, 0.2], [1.0, 0.26]],
        low: &[
            [0.0, 1.7],
            [0.15, 1.86],
            [0.35, 1.74],
            [0.7, 1.42],
            [1.0, 1.1],
        ],
        hand: 470.0,
        arm: 300.0,
        lance: 0.5,
        small: 1.0,
        droop: 0.0,
    },
    arm: &ARM,
    reach: &[
        [-70.0, 165.0],
        [190.0, 155.0],
        [440.0, 130.0],
        [560.0, 96.0],
        [640.0, 66.0],
    ],
    hand: &[
        176.0, 192.0, 214.0, 242.0, 274.0, 310.0, 350.0, 392.0, 430.0, 458.0,
    ],
    arms: (23, [162.0, 150.0]),
    fingers: 0.15,
    tail: Tail {
        pairs: 6,
        long: [175.0, 415.0],
        half: 22.0,
        fan: 0.2,
        rest: 0.0,
    },
    legs: Legs {
        hip: vec3(22.0, -240.0, -172.0),
        hock: vec3(23.0, -276.0, -168.0),
        foot: vec3(24.0, -300.0, -160.0),
        thick: 4.2,
        toe: 52.0,
        make: &Foot {
            toes: &[
                Toe {
                    turn: -1.25,
                    long: 0.50,
                    fat: 0.80,
                    bones: &[1.0],
                    web: 0.80,
                },
                Toe {
                    turn: -0.55,
                    long: 0.72,
                    fat: 0.90,
                    bones: &[0.55, 0.45],
                    web: 0.74,
                },
                Toe {
                    turn: -0.04,
                    long: 1.0,
                    fat: 1.0,
                    bones: &[0.42, 0.33, 0.25],
                    web: 0.60,
                },
                Toe {
                    turn: 0.46,
                    long: 0.80,
                    fat: 0.94,
                    bones: &[0.34, 0.25, 0.21, 0.20],
                    web: 0.72,
                },
            ],
            middle: 2,
            free: 0.0,
            cut: 0.30,
            plates: false,
            deep: 1.0,
            claw: 2.5,
            comb: true,
            grip: 0.0,
            plate: vec3(0.090, 0.056, 0.052),
            grain: vec3(0.070, 0.042, 0.040),
            line: vec3(0.020, 0.012, 0.012),
            worn: vec3(0.190, 0.140, 0.125),
            web: vec3(0.070, 0.036, 0.036),
            vein: vec3(0.110, 0.030, 0.030),
            sole: vec3(0.170, 0.090, 0.075),
            joint: vec3(0.095, 0.055, 0.050),
            horn: [vec3(0.060, 0.048, 0.044), vec3(0.014, 0.013, 0.013)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 350.0,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 9.5,
        way: &air::FRIGATEBIRD,
        span: 2.14,
        tip: [0.167, 0.314],
        busy: false,
        waves: 0.0,
        bow: 0.0,
        gaze: 0.6,
    },
    hunt: Hunt::Snatch,
    draft: 0.00,
    face: Face {
        deep: 0.80,
        hackle: 0.70,
        sheen: 0.90,
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};
