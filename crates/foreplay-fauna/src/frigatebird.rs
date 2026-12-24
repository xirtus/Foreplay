//! The magnificent frigatebird, a male: black with a violet and green gloss,
//! the red pouch at its throat folded up, and the longest wings for its weight
//! of any bird. Its outline is measured from photographs in the public domain
//! (iNaturalist 472203538 and 463593499, CC0), the sizes are AVONET's. Nothing
//! of the pictures is in here but the measures.

use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    Bill, COVERT, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, Tail,
};
use crate::shape::spots;
use crate::wing::{Arm, Manner};
use bevy_math::{Vec3, vec2, vec3};

const BLACK: Vec3 = Vec3::new(0.0120, 0.0115, 0.0125);
const RED: Vec3 = Vec3::new(0.50, 0.030, 0.016);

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

fn horn(p: Vec3, h: f32, upper: bool) -> Vec3 {
    let streak = spots(vec2(p.z * 0.09, p.y * 1.2)) + 0.5 * spots(vec2(p.z * 0.35, p.y * 2.6));
    let pale = vec3(0.40, 0.385, 0.39) * (1.0 + 0.10 * streak);
    let seam = if upper {
        smooth(0.07, 0.0, (h - 0.52).abs()) * smooth(95.0, 60.0, p.z)
    } else {
        0.0
    };
    pale.lerp(vec3(0.42, 0.25, 0.225), 0.5 * smooth(40.0, 0.0, p.z)) * (1.0 - 0.45 * seam)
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
    stand: Shape {
        line: &[
            [1.0, 4.0, 14.0, 13.0, 11.5],
            [-1.0, -8.0, 24.0, 19.0, 18.0],
            [-4.0, -28.0, 33.0, 25.0, 24.0],
            [-12.0, -48.0, 38.0, 28.0, 26.0],
            [-30.0, -64.0, 36.0, 32.0, 27.0],
            [-56.0, -74.0, 33.0, 40.0, 31.0],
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
        eye: vec2(14.0, -23.0),
        bow: 0.34,
    },
    fly: Shape {
        line: &[
            [0.0, 4.0, 14.0, 13.0, 11.5],
            [0.0, -8.0, 24.0, 19.0, 18.0],
            [0.0, -28.0, 31.0, 26.0, 24.0],
            [-2.0, -52.0, 33.0, 36.0, 27.0],
            [-6.0, -80.0, 34.0, 50.0, 33.0],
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
        eye: vec2(9.0, -25.0),
        bow: 0.12,
    },
    bill: Bill {
        ridge: &[
            [-10.0, 12.0],
            [8.0, 11.0],
            [28.0, 8.6],
            [50.0, 7.0],
            [72.0, 6.4],
            [90.0, 7.0],
            [103.0, 6.4],
            [112.0, 0.0],
            [112.0, -14.0],
        ],
        mouth: &[
            [-14.0, -5.0],
            [8.0, -1.5],
            [28.0, -0.5],
            [50.0, -0.5],
            [72.0, -1.0],
            [90.0, -2.0],
            [101.0, -3.4],
            [107.0, -7.0],
            [110.5, -13.0],
        ],
        under: &[
            [-16.0, -13.0],
            [8.0, -12.0],
            [28.0, -10.0],
            [50.0, -8.0],
            [72.0, -7.0],
            [88.0, -7.4],
            [97.0, -8.8],
            [102.0, -11.5],
            [104.0, -16.0],
        ],
        wide: &[
            [-16.0, 11.0],
            [2.0, 10.0],
            [20.0, 8.6],
            [50.0, 7.2],
            [90.0, 6.8],
            [105.0, 4.5],
            [113.0, 0.5],
        ],
        horn,
        clear: 0.25,
    },
    ball: 9.4,
    open: 6.4,
    iris: vec3(0.022, 0.013, 0.01),
    pupil: 0.55,
    ring: vec3(0.03, 0.034, 0.055),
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
        s.r - (3.2 - 0.95 * long)
    },
    naked: |p| RED * (0.80 + 0.2 * smooth(-6.0, -3.0, p.y)),
    crest: [0.0, 0.01, 0.0],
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
    },
    legs: Legs {
        hip: vec3(22.0, -240.0, -172.0),
        hock: vec3(23.0, -276.0, -168.0),
        foot: vec3(24.0, -300.0, -160.0),
        thick: 4.2,
        toe: 52.0,
        four: true,
        colour: vec3(0.055, 0.035, 0.035),
        web: vec3(0.045, 0.03, 0.03),
        tucked: 350.0,
    },
    paint,
    manner: Manner {
        speed: 9.5,
        rate: 1.9,
        busy: false,
        waves: 0.0,
        sweep: 0.42,
        fold: 0.4,
        bow: 0.0,
        gaze: 0.6,
    },
    hunt: Hunt::Snatch,
    draft: 0.00,
};
