//! The brown pelican of the Californian coast in its winter dress: a yellow
//! crown over a white neck. Its outline standing, head and bill, and its way
//! of carrying the neck in flight are measured from photographs in the public
//! domain (iNaturalist 331466521, 410631297, 410631120 and 453219691, CC0),
//! the sizes are AVONET's. Nothing of the pictures is in here but the measures.

use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    Bill, COVERT, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH, Tail,
};
use crate::shape::spots;
use crate::wing::{Arm, Manner};
use bevy_math::{Vec3, Vec3Swizzles, vec2, vec3};

const WHITE: Vec3 = Vec3::new(0.78, 0.765, 0.72);
const YELLOW: Vec3 = Vec3::new(0.78, 0.66, 0.31);
const SILVER: Vec3 = Vec3::new(0.335, 0.310, 0.290);
const BROWN: Vec3 = Vec3::new(0.060, 0.046, 0.038);
const BLACK: Vec3 = Vec3::new(0.017, 0.014, 0.013);

static ARM: Arm = Arm {
    shoulder: vec3(50.0, -8.0, -195.0),
    front: &[
        [-75.0, 72.0],
        [60.0, 14.0],
        [260.0, -34.0],
        [400.0, -70.0],
        [500.0, -80.0],
        [570.0, -60.0],
        [620.0, -30.0],
        [660.0, 6.0],
    ],
    thick: &[
        [-75.0, 40.0],
        [100.0, 30.0],
        [300.0, 21.0],
        [500.0, 12.0],
        [660.0, 4.0],
    ],
    chord: 150.0,
    elbow: 255.0,
    wrist: 500.0,
    tips: 660.0,
    size: 0.80,
};

fn paint(s: Spot) -> Vec3 {
    let tone = 0.90 + 0.20 * s.own;
    // A pale line along the shaft, and darker edges.
    let line = smooth(0.30, 0.05, s.v.abs());
    let edge = smooth(0.45, 0.85, s.v.abs());
    let silver = SILVER * tone * (1.0 + 0.30 * line - 0.50 * edge);
    match s.kind {
        MANTLE => (silver * 0.90).lerp(BROWN, 0.35 * edge),
        COVERT => silver,
        UPPER_COVERT => {
            // Dark small ones in front, silver ones behind.
            let front = smooth(0.42, 0.16, s.r) * smooth(0.75, 0.55, s.q);
            let hand = smooth(0.70, 0.82, s.q);
            silver
                .lerp(BROWN * (1.6 + 1.5 * line), 0.75 * front)
                .lerp(BLACK * 2.2, 0.72 * hand)
        }
        TERTIAL => (silver * 0.85).lerp(BROWN, 0.30 + 0.35 * edge),
        ARM_QUILL if s.below => vec3(0.105, 0.090, 0.080) * tone,
        ARM_QUILL => BLACK.lerp(SILVER * 0.75, 0.25 + 0.45 * smooth(0.45, 0.8, s.v)),
        HAND_QUILL | QUILL => BLACK * if s.below { 2.6 } else { 1.2 },
        LINING => {
            let stripe = smooth(0.30, 0.45, s.r) * smooth(0.80, 0.62, s.r) * smooth(0.95, 0.6, s.q);
            let dark = vec3(0.105, 0.086, 0.074) * tone * (1.0 + 0.6 * line);
            dark.lerp(vec3(0.36, 0.325, 0.29), 0.70 * stripe)
        }
        TAIL => (SILVER * 0.55).lerp(BLACK, 0.4 * edge),
        THIGH => BROWN * tone * (1.0 + 0.8 * line),
        _ => {
            // Crown, neck, and the dark streaked underside.
            let crown = smooth(0.46, 0.22, s.q + 0.10 * (s.own - 0.5)) * smooth(2.7, 1.9, s.r);
            let neck = WHITE.lerp(YELLOW, 0.85 * crown) * (0.97 + 0.06 * s.own);
            let nape = smooth(1.1, 0.6, s.r);
            let low = smooth(0.80 - 0.05 * nape, 0.94, s.q + 0.09 * (s.own - 0.5));
            let streak = smooth(0.34, 0.10, s.v.abs()) * smooth(1.35, 0.95, s.q);
            let belly = BROWN * tone * (1.0 + 0.6 * line) + vec3(0.30, 0.275, 0.25) * 0.8 * streak;
            neck.lerp(belly, low)
        }
    }
}

/// Bone-coloured and pink above, red towards the tip, with a yellow nail; the
/// pouch under it is red at the throat and olive ahead.
fn horn(p: Vec3, h: f32, upper: bool) -> Vec3 {
    let streak = spots(vec2(p.z * 0.05, p.y * 0.9)) + 0.6 * spots(vec2(p.z * 0.16, p.y * 2.4));
    let far = p.z / 315.0;
    let red = smooth(0.50, 0.84, far);
    let nail = smooth(0.915, 0.945, far);
    let yellow = vec3(0.60, 0.48, 0.20);
    if upper {
        let ridge = smooth(0.55, 0.9, h);
        let bone = vec3(0.46, 0.35, 0.275)
            .lerp(vec3(0.40, 0.375, 0.34), ridge)
            .lerp(vec3(0.17, 0.145, 0.14), 0.45 * smooth(0.1, 1.0, streak));
        // A groove runs from the brow to the nail.
        let groove = smooth(0.07, 0.0, (h - 0.55).abs()) * smooth(290.0, 240.0, p.z);
        return (bone * (1.0 - 0.45 * groove))
            .lerp(vec3(0.56, 0.135, 0.055), 0.85 * red * (1.0 - 0.4 * ridge))
            .lerp(yellow, nail);
    }
    // The jaw is a thin rod along the edge; the rest is skin, with veins.
    let jaw = smooth(0.20, 0.12, h);
    let vein = smooth(
        0.16,
        0.0,
        spots(vec2(p.z * 0.028 + 0.02 * p.y, p.y * 0.055)).abs(),
    );
    let skin = vec3(0.36, 0.060, 0.036).lerp(
        vec3(0.165, 0.130, 0.070),
        smooth(-0.02, 0.30, far + 0.05 * streak),
    );
    let skin = skin * (0.92 + 0.12 * streak) * (1.0 - 0.14 * vein);
    let bone = vec3(0.44, 0.33, 0.27).lerp(vec3(0.54, 0.13, 0.055), 0.85 * red);
    skin.lerp(bone, jaw.max(smooth(0.86, 0.92, far)))
        .lerp(yellow, nail)
}

pub static CALIFORNIAN: Kind = Kind {
    name: "brown pelican",
    stand: Shape {
        line: &[
            [1.0, 5.0, 14.0, 13.0, 13.5],
            [3.0, -8.0, 23.0, 18.0, 18.0],
            [4.0, -26.0, 34.0, 22.0, 23.0],
            [1.0, -47.0, 43.0, 26.0, 27.5],
            [-7.0, -66.0, 47.0, 29.0, 29.5],
            [-22.0, -80.0, 45.0, 30.0, 29.0],
            [-46.0, -87.0, 35.0, 30.0, 27.0],
            [-76.0, -87.0, 27.0, 27.0, 25.5],
            [-108.0, -83.0, 24.0, 26.0, 25.0],
            [-140.0, -77.0, 22.5, 27.5, 25.5],
            [-178.0, -70.5, 24.0, 29.0, 27.0],
            [-220.0, -66.0, 30.5, 36.0, 33.0],
            [-266.0, -74.0, 40.0, 62.0, 47.0],
            [-308.0, -96.0, 54.0, 96.0, 63.0],
            [-346.0, -129.0, 66.0, 116.0, 77.0],
            [-388.0, -171.0, 76.0, 122.0, 86.0],
            [-434.0, -217.0, 76.0, 108.0, 83.0],
            [-481.0, -259.0, 58.0, 78.0, 70.0],
            [-527.0, -297.0, 34.0, 40.0, 54.0],
            [-573.0, -336.0, 6.0, 4.0, 50.0],
        ],
        marks: [330.0, 580.0, 630.0],
        eye: vec2(17.0, -36.0),
        bow: 0.42,
    },
    fly: Shape {
        line: &[
            [1.0, 5.0, 14.0, 13.0, 13.5],
            [3.0, -8.0, 23.0, 19.0, 18.0],
            [5.0, -26.0, 33.0, 25.0, 23.0],
            [3.0, -50.0, 40.0, 42.0, 29.0],
            [-4.0, -78.0, 43.0, 68.0, 36.0],
            [-14.0, -110.0, 43.0, 86.0, 45.0],
            [-28.0, -150.0, 47.0, 90.0, 58.0],
            [-42.0, -200.0, 56.0, 89.0, 74.0],
            [-55.0, -255.0, 65.0, 86.0, 85.0],
            [-66.0, -315.0, 65.0, 79.0, 86.0],
            [-76.0, -375.0, 55.0, 66.0, 77.0],
            [-84.0, -430.0, 39.0, 46.0, 62.0],
            [-90.0, -480.0, 22.0, 26.0, 48.0],
            [-94.0, -520.0, 9.0, 10.0, 42.0],
            [-98.0, -560.0, 5.0, 5.0, 50.0],
            [-104.0, -630.0, 3.0, 3.0, 66.0],
        ],
        marks: [135.0, 440.0, 505.0],
        eye: vec2(9.0, -39.0),
        bow: 0.16,
    },
    bill: Bill {
        ridge: &[
            [-10.0, 12.0],
            [20.0, 13.2],
            [70.0, 10.5],
            [130.0, 8.4],
            [190.0, 7.0],
            [245.0, 6.4],
            [285.0, 7.4],
            [306.0, 4.6],
            [316.0, -8.0],
        ],
        mouth: &[
            [-64.0, -12.0],
            [-10.0, -2.0],
            [60.0, -0.5],
            [130.0, -1.0],
            [190.0, -2.0],
            [245.0, -3.0],
            [285.0, -4.0],
            [303.0, -6.0],
            [315.0, -8.5],
        ],
        under: &[
            [-66.0, -34.0],
            [-22.0, -58.0],
            [50.0, -50.0],
            [124.0, -36.0],
            [186.0, -24.0],
            [243.0, -14.5],
            [284.0, -9.6],
            [302.0, -9.4],
            [311.0, -9.6],
        ],
        wide: &[
            [-66.0, 14.0],
            [-24.0, 14.0],
            [-6.0, 13.5],
            [30.0, 15.0],
            [130.0, 12.5],
            [245.0, 13.5],
            [288.0, 11.0],
            [306.0, 6.0],
            [316.0, 0.5],
        ],
        horn,
        clear: 0.45,
    },
    ball: 10.0,
    open: 6.2,
    iris: vec3(0.40, 0.30, 0.20),
    pupil: 0.40,
    ring: vec3(0.40, 0.16, 0.14),
    plumes: &[
        [0.0, 7.0],
        [0.15, 9.0],
        [0.5, 13.0],
        [0.8, 22.0],
        [1.0, 40.0],
        [1.5, 58.0],
        [2.0, 62.0],
        [3.0, 60.0],
        [4.0, 50.0],
    ],
    slim: 0.21,
    // Before the eye and round it, down to the corner of the mouth.
    bare: |s, p| {
        let eye = 2.0 - vec2(p.z * 0.75, p.y + 0.5).length();
        let lore = smooth(0.4, 1.4, p.z) * 2.6 - (p.y + 0.9).abs();
        let cheek = 1.3 - vec2(p.z * 0.45, p.y + 2.2).length();
        if s.q > 0.42 {
            -1.0
        } else {
            eye.max(lore).max(cheek)
        }
    },
    naked: |p| {
        let near = smooth(2.2, 1.2, p.yz().length());
        vec3(0.115, 0.080, 0.090).lerp(vec3(0.34, 0.165, 0.150), 0.6 * near)
    },
    crest: [0.40, 0.16, 26.0],
    shut: Shut {
        bend: 330.0,
        long: 440.0,
        top: &[[0.0, 0.46], [0.10, 0.24], [0.55, 0.20], [1.0, 0.24]],
        low: &[
            [0.0, 1.66],
            [0.15, 1.84],
            [0.35, 1.78],
            [0.7, 1.55],
            [1.0, 1.25],
        ],
        hand: 335.0,
        arm: 270.0,
        lance: 1.0,
    },
    arm: &ARM,
    reach: &[
        [-75.0, 190.0],
        [200.0, 180.0],
        [500.0, 150.0],
        [600.0, 110.0],
        [660.0, 80.0],
    ],
    hand: &[
        215.0, 230.0, 250.0, 275.0, 305.0, 335.0, 362.0, 380.0, 384.0, 360.0,
    ],
    arms: (28, [185.0, 160.0]),
    fingers: 0.9,
    tail: Tail {
        pairs: 10,
        long: [132.0, 118.0],
        half: 17.0,
        fan: 0.45,
    },
    legs: Legs {
        hip: vec3(40.0, -470.0, -205.0),
        hock: vec3(42.0, -555.0, -188.0),
        foot: vec3(44.0, -632.0, -165.0),
        thick: 8.0,
        toe: 104.0,
        four: true,
        colour: vec3(0.105, 0.105, 0.112),
        web: vec3(0.085, 0.085, 0.092),
        tucked: 440.0,
    },
    paint,
    manner: Manner {
        speed: 11.0,
        rate: 2.2,
        busy: false,
        waves: 6.0,
        sweep: 0.46,
        fold: 0.42,
        bow: 0.0,
        gaze: 0.35,
    },
    hunt: Hunt::Plunge(9.0),
    draft: 0.24,
};
