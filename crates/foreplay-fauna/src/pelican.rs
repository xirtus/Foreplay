//! The brown pelican of the Californian coast in its winter dress: a yellow
//! crown over a white neck. Its outline standing, head and bill, and its way
//! of carrying the neck in flight are measured from photographs in the public
//! domain (iNaturalist 331466521, 410631297, 410631120 and 453219691, CC0),
//! the sizes are AVONET's. Nothing of the pictures is in here but the measures.

use crate::beak::{Bill, Lid, clouds, pebbles, seam, sheets};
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

const WHITE: Vec3 = Vec3::new(0.78, 0.765, 0.72);
const YELLOW: Vec3 = Vec3::new(0.80, 0.64, 0.28);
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
            let crown = smooth(0.34, 0.22, s.q + 0.10 * (s.own - 0.5)) * smooth(2.0, 1.5, s.r);
            let neck = WHITE.lerp(YELLOW, 0.88 * crown) * (0.97 + 0.06 * s.own);
            let nape = smooth(1.1, 0.6, s.r);
            let low = smooth(0.80 - 0.05 * nape, 0.94, s.q + 0.09 * (s.own - 0.5));
            let streak = smooth(0.34, 0.10, s.v.abs()) * smooth(1.35, 0.95, s.q);
            let belly = BROWN * tone * (1.0 + 0.6 * line) + vec3(0.30, 0.275, 0.25) * 0.8 * streak;
            neck.lerp(belly, low)
        }
    }
}

/// Plates of ivory and rose, red towards the tip, with a yellow nail; the
/// pouch under them is red at the throat and olive ahead.
fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let wear = sheets(q * vec3(1.0, 1.0, 0.35));
    let cloud = 1.4 * clouds(vec2(q.z * 0.040, q.y * 0.16));
    let far = q.z / 315.0;
    let red = smooth(0.42, 0.86, far + 0.06 * cloud);
    let ivory = vec3(0.52, 0.445, 0.350);
    let slate = vec3(0.205, 0.205, 0.235);
    let rose = vec3(0.50, 0.215, 0.140);
    let fire = vec3(0.62, 0.105, 0.028);
    let yellow = vec3(0.62, 0.520, 0.215) * (1.0 + 0.08 * wear);
    if upper {
        let above = q.y - level(PLATE, q.z);
        let ridge = ivory.lerp(slate, 0.85 * smooth(-0.5, 0.6, cloud));
        let side = ivory
            .lerp(rose, smooth(-0.5, 0.5, cloud + 0.5 * far))
            .lerp(slate, 0.5 * smooth(0.35, 0.8, -cloud))
            .lerp(fire, 0.85 * red);
        let c = side.lerp(ridge, smooth(-0.6, 0.6, above)) * (1.0 + 0.10 * wear);
        let c = c * (1.0 - 0.60 * seam(above, 1.0) - 0.35 * seam(above - 2.6, 0.7));
        let nail = yellow.lerp(
            vec3(0.10, 0.085, 0.060),
            0.7 * smooth(3.0, 0.4, (q.z - 297.0).abs()),
        );
        return c.lerp(nail, nailed(q)) * (1.0 - 0.55 * smooth(0.07, 0.0, h));
    }
    // The jaw is a thin bow along the edge; the rest is skin in long pleats.
    let jaw = smooth(-0.8, 0.8, q.y - level(JAW, q.z));
    let bone = vec3(0.40, 0.335, 0.280)
        .lerp(slate, smooth(-0.3, 0.7, cloud))
        .lerp(rose, smooth(0.10, 0.45, far + 0.10 * cloud))
        .lerp(vec3(0.66, 0.190, 0.050), 0.9 * red)
        .lerp(vec3(0.070, 0.065, 0.085), smooth(-8.0, -30.0, q.z));
    pouch(q)
        .0
        .lerp(bone * (1.0 + 0.10 * wear), jaw.max(smooth(0.90, 0.94, far)))
        .lerp(yellow, smooth(296.0, 301.0, q.z))
        * (1.0 - 0.55 * smooth(0.05, 0.0, h))
}

/// Colour and folds of the pouch: fine pleats run along it, and grains stand
/// on them.
fn pouch(q: Vec3) -> (Vec3, f32) {
    let down = level(JAW, q.z) - q.y;
    let wave = 0.8 * spots(vec2(q.z * 0.03, q.y * 0.08));
    let pleat = (0.5
        + 0.5 * ((down * 1.9 + 2.2 * wave) + 1.3 * spots(vec2(q.z * 0.05, down * 0.5))).sin())
    .powf(0.7);
    let grain = pebbles(vec2(q.z, q.y * 1.3), 1.5);
    let red = vec3(0.330, 0.026, 0.028);
    let olive = vec3(0.150, 0.110, 0.030);
    let t = smooth(12.0, 105.0, q.z + 16.0 * wave - 0.9 * down);
    let gold = vec3(0.36, 0.235, 0.050);
    let c = red.lerp(olive, t).lerp(gold, 0.30 * t * grain * pleat);
    (
        c * (0.42 + 0.50 * pleat + 0.18 * grain),
        0.42 * pleat + 0.12 * grain,
    )
}

/// The seam between the plate of the ridge and those of the sides, and the
/// lower edge of the bone of the jaw.
const PLATE: &[[f32; 2]] = &[
    [-3.0, 16.0],
    [66.0, 10.6],
    [110.0, 8.3],
    [157.0, 6.1],
    [202.0, 5.0],
    [248.0, 3.9],
    [281.0, 6.0],
    [297.0, 7.5],
];
const JAW: &[[f32; 2]] = &[
    [-60.0, -34.0],
    [-41.0, -29.0],
    [3.0, -21.5],
    [70.0, -14.2],
    [159.0, -9.6],
    [250.0, -8.8],
    [284.0, -7.0],
];

fn nailed(q: Vec3) -> f32 {
    smooth(
        -1.2,
        1.2,
        q.z - level(
            &[[-10.0, 299.0], [2.0, 296.0], [8.0, 290.0], [14.0, 294.0]],
            q.y,
        ),
    )
}

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let edge = 0.9 * smooth(0.10, 0.0, h) + 0.08 * sheets(q);
    if upper {
        let above = q.y - level(PLATE, q.z);
        let on = nailed(q);
        return edge
            + (1.25 * seam(above, 1.5) + 0.55 * seam(above - 2.6, 0.9)) * (1.0 - on)
            + 1.8 * on * (1.0 - on)
            - 0.4 * on;
    }
    let jaw = smooth(-1.2, 1.2, q.y - level(JAW, q.z)).max(smooth(284.0, 292.0, q.z));
    // Skin hangs in from under the bone.
    0.6 * smooth(0.05, 0.0, h) + (1.0 - jaw) * (1.6 - pouch(q).1)
}

/// Swollen, rosy lids, slate skin before them, and red leather behind.
fn skin(q: Vec3) -> (Vec3, f32) {
    let p = vec2(q.z, q.y);
    let d = p - vec2(-46.3, 7.7);
    let r = d.length() / 6.6;
    let grain = pebbles(p + 0.8 * spots(p * 0.5), 0.80);
    let ring = 0.5 + 0.5 * (r * 11.0 + 1.6 * spots(d * 0.35)).sin();
    let slate = vec3(0.082, 0.046, 0.064) * (0.55 + 0.7 * grain);
    let slate = slate.lerp(
        vec3(0.24, 0.22, 0.24),
        0.45 * smooth(0.45, 0.9, spots(p * 0.8)),
    );
    let cream = vec3(0.50, 0.265, 0.195) * (0.85 + 0.2 * ring);
    let rose = vec3(0.38, 0.070, 0.080) * (0.62 + 0.45 * ring);
    // Cream below the eye, rose over it.
    let near = cream.lerp(rose, smooth(-0.3, 0.8, d.y / 6.6 + 0.4 * spots(d * 0.2)));
    let throat = smooth(-46.0, -53.0, q.z + 0.15 * q.y) * smooth(-3.0, -9.0, q.y);
    let red = vec3(0.330, 0.026, 0.028) * (0.5 + 0.6 * grain);
    let c = near
        .lerp(slate, smooth(1.95, 2.45, r + 0.3 * spots(d * 0.3)))
        .lerp(red, throat);
    (c, 0.16 * grain + 0.20 * ring * smooth(2.6, 2.0, r))
}

pub static CALIFORNIAN: Kind = Kind {
    name: "brown pelican",
    who: foreplay_eyes::AnimalEye::Pelican,
    stand: Shape {
        line: &[
            [1.7, -48.0, 51.8, 10.3, 27.7],
            [0.7, -70.1, 55.5, 13.0, 29.6],
            [-13.4, -83.6, 52.5, 18.4, 28.3],
            [-37.0, -87.6, 42.9, 22.4, 26.5],
            [-66.6, -86.7, 33.1, 24.3, 25.4],
            [-100.5, -83.6, 26.0, 25.0, 25.0],
            [-137.7, -79.2, 22.7, 26.0, 25.2],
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
        bow: 0.42,
    },
    fly: Shape {
        line: &[
            [-5.4, -33.5, 37.3, 15.1, 24.9],
            [-3.8, -43.6, 38.0, 19.3, 27.4],
            [-0.7, -53.6, 37.1, 27.9, 29.9],
            [0.4, -63.5, 38.7, 41.9, 32.3],
            [-0.4, -73.3, 39.9, 56.0, 34.8],
            [-2.8, -83.0, 40.7, 68.5, 37.3],
            [-6.4, -92.7, 41.4, 78.6, 40.0],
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
        bow: 0.16,
    },
    bill: Bill {
        ridge: &[
            [-22.0, 27.4],
            [4.7, 23.3],
            [31.4, 19.4],
            [58.1, 16.8],
            [84.8, 15.1],
            [111.5, 13.9],
            [138.3, 13.2],
            [165.0, 12.3],
            [191.7, 11.0],
            [218.4, 10.9],
            [245.1, 11.6],
            [261.7, 11.9],
            [278.4, 12.1],
            [295.0, 13.2],
            [309.0, 5.8],
            [312.4, -9.7],
        ],
        mouth: &[
            [-22.0, -8.5],
            [4.7, -1.7],
            [31.4, 0.1],
            [58.1, -0.3],
            [84.8, -0.5],
            [111.5, -0.5],
            [138.3, -0.9],
            [165.0, -1.4],
            [191.7, -2.3],
            [218.4, -2.7],
            [245.1, -2.7],
            [259.4, -2.0],
            [273.8, -1.0],
            [288.1, 0.6],
            [302.0, 0.7],
            [311.9, -9.3],
        ],
        lip: &[
            [-58.0, -29.0],
            [-29.2, -12.8],
            [-0.5, -3.3],
            [28.3, -0.8],
            [57.1, -1.2],
            [85.8, -1.4],
            [114.6, -1.4],
            [143.4, -1.8],
            [172.1, -2.5],
            [200.9, -3.5],
            [229.7, -3.6],
            [244.1, -3.6],
            [258.5, -3.0],
            [272.9, -2.0],
            [287.3, -0.8],
            [301.6, -0.9],
        ],
        under: &[
            [-58.0, -42.3],
            [-29.2, -57.8],
            [-0.5, -59.1],
            [28.3, -55.7],
            [57.1, -51.7],
            [85.8, -46.1],
            [114.6, -40.4],
            [143.4, -34.7],
            [172.1, -28.9],
            [200.9, -23.4],
            [229.7, -18.1],
            [244.4, -15.4],
            [259.1, -12.7],
            [273.8, -9.9],
            [288.5, -7.0],
            [303.0, -3.1],
        ],
        gape: &[[-61.0, -29.9], [-42.5, -18.1], [-21.4, -8.2], [0.3, -2.2]],
        bare: &[
            [-3.9, 26.1],
            [-25.6, 19.9],
            [-34.6, 19.7],
            [-48.3, 21.0],
            [-60.1, 9.1],
            [-69.0, 1.0],
            [-54.4, -6.3],
            [-55.7, -20.1],
            [-61.8, -32.3],
            [-61.2, -43.5],
            [-61.9, -57.1],
            [-46.5, -66.6],
            [-30.0, -78.0],
        ],
        root: &[
            [-99.0, -99.0],
            [-13.0, -34.0],
            [-6.0, -20.0],
            [0.0, -3.0],
            [20.0, 2.0],
            [26.0, -2.0],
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
        eye: vec2(7.7, -46.3),
        jaw: 24.0,
        horn,
        cut,
        skin,
        clear: 0.45,
        wear: 1.0,
    },
    ball: 10.4,
    open: 5.6,
    iris: vec3(0.215, 0.250, 0.330),
    pupil: 0.42,
    fleck: (vec3(0.42, 0.45, 0.52), 0.5),
    lid: Lid {
        ring: vec3(0.44, 0.150, 0.130),
        bead: vec3(0.55, 0.260, 0.210),
        beads: 30.0,
        bold: 0.25,
        fat: 0.34,
        corners: [0.05, 0.10],
        shade: 0.035,
        almond: [0.0, 1.0],
    },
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
    bare: |_, _| -1.0,
    brow: 1.0,
    throat: 0.0,
    sleek: 0.0,
    crest: [0.42, 0.24, 34.0],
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
        small: 1.0,
        droop: 0.0,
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
        rest: 0.0,
    },
    legs: Legs {
        hip: vec3(40.0, -470.0, -205.0),
        hock: vec3(42.0, -555.0, -188.0),
        foot: vec3(44.0, -632.0, -165.0),
        thick: 8.0,
        toe: 104.0,
        make: &Foot {
            toes: &[
                Toe {
                    turn: -1.42,
                    long: 0.44,
                    fat: 0.76,
                    bones: &[1.0],
                    web: 1.0,
                },
                Toe {
                    turn: -0.58,
                    long: 0.76,
                    fat: 0.90,
                    bones: &[0.55, 0.45],
                    web: 1.0,
                },
                Toe {
                    turn: -0.06,
                    long: 1.0,
                    fat: 1.0,
                    bones: &[0.42, 0.33, 0.25],
                    web: 1.0,
                },
                Toe {
                    turn: 0.42,
                    long: 0.97,
                    fat: 0.98,
                    bones: &[0.34, 0.25, 0.21, 0.20],
                    web: 1.0,
                },
            ],
            middle: 2,
            free: 0.0,
            cut: 0.06,
            plates: false,
            deep: 1.18,
            claw: 2.0,
            comb: true,
            grip: 0.0,
            plate: vec3(0.125, 0.125, 0.130),
            grain: vec3(0.098, 0.096, 0.100),
            line: vec3(0.030, 0.029, 0.031),
            worn: vec3(0.260, 0.250, 0.240),
            web: vec3(0.092, 0.092, 0.100),
            vein: vec3(0.055, 0.045, 0.052),
            sole: vec3(0.170, 0.145, 0.120),
            joint: vec3(0.140, 0.130, 0.125),
            horn: [vec3(0.110, 0.095, 0.080), vec3(0.030, 0.027, 0.025)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 440.0,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 11.0,
        way: &air::PELICAN,
        span: 2.06,
        tip: [0.193, 0.201],
        busy: false,
        waves: 6.0,
        bow: 0.0,
        gaze: 0.35,
    },
    hunt: Hunt::Plunge(9.0),
    draft: 0.24,
    face: Face {
        deep: 0.74,
        hackle: 0.75,
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};
