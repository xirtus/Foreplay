//! The western gull of the Californian coast. Its outline standing, bill, eye
//! and the pattern of its wing are measured from photographs in the public
//! domain (iNaturalist 763750866, 621906199 and 776706874, CC0), the sizes are
//! AVONET's. Nothing of the pictures is in here but the measures.

use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    Bill, COVERT, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, Tail,
};
use crate::shape::spots;
use crate::wing::{Arm, Manner};
use bevy_math::{Vec3, vec2, vec3};

const WHITE: Vec3 = Vec3::new(0.80, 0.80, 0.79);
const SLATE: Vec3 = Vec3::new(0.088, 0.092, 0.104);
const BLACK: Vec3 = Vec3::new(0.011, 0.010, 0.011);

static ARM: Arm = Arm {
    shoulder: vec3(38.0, 12.0, -150.0),
    front: &[
        [-30.0, 40.0],
        [30.0, 10.0],
        [125.0, -22.0],
        [205.0, -46.0],
        [265.0, -54.0],
        [310.0, -40.0],
        [350.0, -14.0],
        [385.0, 20.0],
    ],
    thick: &[
        [-30.0, 26.0],
        [60.0, 20.0],
        [150.0, 14.0],
        [265.0, 8.0],
        [385.0, 2.5],
    ],
    chord: 110.0,
    elbow: 125.0,
    wrist: 265.0,
    tips: 385.0,
    size: 0.50,
};

fn paint(s: Spot) -> Vec3 {
    let tone = 0.95 + 0.10 * s.own;
    let slate = SLATE * (0.92 + 0.16 * s.own);
    let rim = smooth(0.86, 0.97, s.u);
    match s.kind {
        // Its back is grey from the neck to the rump, and the rump white.
        MANTLE => {
            let on = smooth(1.02, 1.12, s.q + 0.10 * (s.own - 0.5)) * smooth(2.45, 2.25, s.q);
            WHITE.lerp(slate * (1.0 + 0.2 * rim), on) * tone
        }
        COVERT => slate * (1.0 + 0.22 * rim),
        UPPER_COVERT => {
            let front = smooth(0.075, 0.035, s.r);
            (slate * (1.0 + 0.22 * rim)).lerp(WHITE, 0.8 * front)
        }
        // Broad white ends make the crescent of the shut wing, and the pale
        // hem of the open one.
        TERTIAL => slate.lerp(WHITE, smooth(0.80, 0.84, s.u + 0.02 * s.v)) * tone,
        ARM_QUILL => {
            let top = if s.below { WHITE * 0.62 } else { slate };
            top.lerp(WHITE, smooth(0.80, 0.84, s.u)) * tone
        }
        HAND_QUILL | QUILL => {
            // Counted outwards: the inner ones grey, the outer ones black.
            let n = s.count as f32;
            let dark = smooth(0.86 - 0.10 * (n - 3.0), 0.93 - 0.10 * (n - 3.0), s.u);
            let base = if s.below { WHITE * 0.42 } else { slate };
            let base = base.lerp(BLACK, if s.kind == QUILL { 1.0 } else { dark });
            let end = smooth(0.955, 0.970, s.u);
            let mirror = if s.count == 9 {
                smooth(0.80, 0.82, s.u) * smooth(0.90, 0.88, s.u) * smooth(0.85, 0.7, s.v.abs())
            } else {
                0.0
            };
            base.lerp(WHITE, end.max(mirror))
        }
        LINING => WHITE * (0.80 + 0.12 * s.own),
        TAIL => WHITE * (0.90 + 0.10 * s.own),
        _ => WHITE * tone,
    }
}

/// Yellow, with the red spot at which its chicks peck.
fn horn(p: Vec3, h: f32, upper: bool) -> Vec3 {
    let streak = spots(vec2(p.z * 0.16, p.y * 1.3)) + 0.5 * spots(vec2(p.z * 0.6, p.y * 3.0));
    let yellow = vec3(0.76, 0.43, 0.045) * (1.0 + 0.10 * streak);
    let pale = vec3(0.74, 0.60, 0.30);
    let mut c = yellow.lerp(pale, 0.75 * smooth(43.0, 53.0, p.z));
    // Orange along the gape.
    c = c.lerp(
        vec3(0.70, 0.21, 0.035),
        0.75 * smooth(0.16, 0.0, h) * smooth(16.0, 2.0, p.z),
    );
    if !upper {
        let d = vec2((p.z - 35.0) / 7.5, (p.y + 8.0) / 4.6).length() + 0.12 * streak;
        c = c.lerp(vec3(0.62, 0.030, 0.016), smooth(1.15, 0.75, d));
    }
    c
}

pub static WESTERN: Kind = Kind {
    name: "western gull",
    stand: Shape {
        line: &[
            [1.0, 3.0, 11.5, 11.0, 8.4],
            [-3.0, -4.5, 21.5, 16.0, 14.0],
            [-8.0, -16.0, 37.0, 22.5, 20.5],
            [-13.2, -34.1, 55.6, 28.6, 27.0],
            [-19.8, -49.4, 67.0, 32.5, 31.5],
            [-33.9, -59.2, 62.0, 33.0, 32.0],
            [-53.0, -64.1, 57.0, 35.0, 34.0],
            [-77.5, -72.3, 55.4, 44.4, 37.0],
            [-104.8, -88.6, 55.5, 63.3, 43.0],
            [-134.8, -113.2, 65.0, 88.0, 50.0],
            [-164.7, -148.6, 76.0, 99.0, 57.0],
            [-192.0, -189.5, 82.0, 104.0, 60.0],
            [-218.1, -238.5, 81.0, 90.0, 59.0],
            [-238.3, -287.6, 70.0, 61.0, 54.0],
            [-257.4, -336.6, 54.0, 32.8, 44.0],
            [-276.5, -385.7, 34.0, 16.0, 34.0],
            [-305.9, -456.5, 5.0, 2.3, 34.0],
        ],
        marks: [182.0, 385.0, 430.0],
        eye: vec2(18.0, -33.0),
        bow: 0.32,
    },
    fly: Shape {
        line: &[
            [0.0, -4.0, 13.0, 12.0, 9.0],
            [1.0, -16.0, 23.0, 20.0, 18.0],
            [2.0, -36.0, 31.0, 28.0, 26.0],
            [1.0, -60.0, 33.0, 32.0, 30.0],
            [-2.0, -85.0, 32.0, 35.0, 33.0],
            [-5.0, -115.0, 34.0, 42.0, 41.0],
            [-8.0, -150.0, 38.0, 52.0, 51.0],
            [-10.0, -195.0, 42.0, 57.0, 57.0],
            [-11.0, -245.0, 41.0, 53.0, 55.0],
            [-12.0, -295.0, 35.0, 43.0, 47.0],
            [-13.0, -345.0, 26.0, 31.0, 37.0],
            [-14.0, -390.0, 16.0, 19.0, 28.0],
            [-15.0, -430.0, 8.0, 9.0, 26.0],
            [-17.0, -475.0, 4.0, 4.0, 34.0],
            [-20.0, -545.0, 2.5, 2.5, 46.0],
        ],
        marks: [112.0, 330.0, 385.0],
        eye: vec2(9.0, -31.0),
        bow: 0.06,
    },
    bill: Bill {
        ridge: &[
            [-8.0, 11.6],
            [2.0, 11.0],
            [12.0, 10.3],
            [22.0, 9.6],
            [32.0, 8.4],
            [41.0, 5.6],
            [48.0, 1.2],
            [52.5, -4.0],
            [54.5, -10.0],
        ],
        mouth: &[
            [-14.0, -4.6],
            [2.0, -1.2],
            [12.0, -0.2],
            [22.0, 0.0],
            [32.0, -0.6],
            [41.0, -2.4],
            [47.0, -4.4],
            [51.0, -6.8],
            [54.2, -9.8],
        ],
        under: &[
            [-14.0, -9.8],
            [2.0, -9.6],
            [12.0, -9.6],
            [22.0, -10.2],
            [30.0, -11.4],
            [36.0, -12.2],
            [42.0, -10.8],
            [46.5, -8.8],
            [49.5, -7.4],
        ],
        wide: &[
            [-14.0, 11.0],
            [2.0, 8.6],
            [16.0, 6.8],
            [32.0, 5.2],
            [44.0, 3.6],
            [52.0, 1.8],
            [55.0, 0.3],
        ],
        horn,
        clear: 0.25,
    },
    ball: 8.4,
    open: 6.2,
    iris: vec3(0.42, 0.30, 0.105),
    pupil: 0.42,
    ring: vec3(0.66, 0.24, 0.030),
    plumes: &[
        [0.0, 5.0],
        [0.3, 9.0],
        [0.8, 17.0],
        [1.3, 32.0],
        [2.0, 38.0],
        [3.0, 44.0],
        [4.0, 40.0],
    ],
    slim: 0.27,
    bare: |_, _| -1.0,
    naked: |_| WHITE,
    crest: [0.0, 0.01, 0.0],
    shut: Shut {
        bend: 178.0,
        long: 420.0,
        top: &[[0.0, 0.46], [0.10, 0.26], [0.55, 0.22], [1.0, 0.30]],
        low: &[
            [0.0, 1.70],
            [0.15, 1.86],
            [0.35, 1.72],
            [0.7, 1.40],
            [1.0, 1.10],
        ],
        hand: 340.0,
        arm: 215.0,
        lance: 0.0,
    },
    arm: &ARM,
    reach: &[
        [-30.0, 128.0],
        [120.0, 122.0],
        [265.0, 108.0],
        [340.0, 82.0],
        [385.0, 60.0],
    ],
    hand: &[
        158.0, 168.0, 182.0, 200.0, 220.0, 241.0, 262.0, 280.0, 291.0, 288.0,
    ],
    arms: (20, [142.0, 128.0]),
    fingers: 0.25,
    tail: Tail {
        pairs: 6,
        long: [146.0, 140.0],
        half: 23.0,
        fan: 0.30,
    },
    legs: Legs {
        hip: vec3(24.0, -238.0, -205.0),
        hock: vec3(26.0, -320.0, -195.0),
        foot: vec3(26.0, -390.0, -178.0),
        thick: 4.4,
        toe: 62.0,
        four: false,
        colour: vec3(0.60, 0.27, 0.225),
        web: vec3(0.58, 0.24, 0.20),
        tucked: 320.0,
    },
    paint,
    manner: Manner {
        speed: 10.5,
        rate: 2.8,
        busy: false,
        waves: 0.0,
        sweep: 0.52,
        fold: 0.50,
        bow: 0.0,
        gaze: 0.9,
    },
    hunt: Hunt::Snatch,
    draft: 0.30,
};
