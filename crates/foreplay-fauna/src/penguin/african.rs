//! The African penguin of the Cape. Its outline, bill, eye and pattern are measured from
//! photographs in the public domain (iNaturalist 531394049, 28357483, 531396539 and 484536300, CC0). Nothing of the pictures is in here but the measures.

use super::at_edge;
use crate::beak::{Lid, clouds, pebbles, sheets, stubs, within};
use crate::coat::smooth;
use crate::owl::{LINING, UPPER_COVERT};
use crate::seabird::{Bill, Face, Flipper, Hunt, Kind, Legs, Line, Shape, Spot, TAIL, THIGH, Tail};
use crate::shape::spots;
use crate::webfoot::Foot;
use crate::wing::{Arm, level};
use bevy_math::{Vec3, vec2, vec3};

const BLACK: Vec3 = Vec3::new(0.017, 0.015, 0.015);
const WHITE: Vec3 = Vec3::new(0.81, 0.80, 0.78);

/// How far back its black mask reaches, by the place round it.
const MASK: Line = &[
    [0.0, 0.10],
    [0.85, 0.12],
    [0.98, 0.22],
    [1.05, 0.30],
    [1.12, 0.36],
    [1.28, 0.50],
    [1.35, 0.61],
    [1.48, 0.69],
    [1.65, 0.72],
    [1.85, 0.70],
    [2.15, 0.645],
    [2.50, 0.625],
    [std::f32::consts::PI, 0.66],
];

/// How far round crown, nape and back are black, along the body.
const BACK: Line = &[
    [0.00, 0.95],
    [0.20, 0.92],
    [0.30, 0.78],
    [0.475, 0.80],
    [0.590, 0.80],
    [0.720, 0.88],
    [0.915, 0.98],
    [0.990, 1.27],
    [1.020, 1.50],
    [1.064, 1.65],
    [1.110, 1.68],
    [1.200, 1.61],
    [1.335, 1.58],
    [1.355, 1.18],
    [1.420, 0.97],
    [1.490, 0.98],
    [1.620, 1.09],
    [1.725, 1.22],
    [1.810, 1.35],
    [1.887, 1.43],
    [1.936, 1.57],
    [1.970, 2.17],
    [1.990, 3.20],
];

/// The black horseshoe over its breast and down its flanks: upper and lower
/// edge.
const OVER: Line = &[
    [0.930, 3.30],
    [0.950, 2.93],
    [1.020, 2.23],
    [1.070, 1.95],
    [1.168, 1.85],
    [1.250, 1.80],
    [1.350, 1.64],
    [1.450, 1.50],
    [1.557, 1.34],
    [1.667, 1.32],
    [1.750, 1.47],
    [1.800, 1.60],
    [1.844, 1.95],
    [1.880, 2.33],
    [1.914, 2.91],
    [1.930, 3.30],
];
const UNDER: Line = &[
    [1.020, 3.60],
    [1.040, std::f32::consts::PI],
    [1.073, 2.33],
    [1.147, 2.17],
    [1.220, 2.03],
    [1.360, 1.98],
    [1.450, 1.90],
    [1.560, 1.75],
    [1.680, 1.66],
    [1.740, 1.60],
    [1.786, 1.71],
    [1.835, 2.06],
    [1.869, 2.46],
    [1.900, 3.30],
];

fn paint(s: Spot) -> Vec3 {
    let tone = 0.92 + 0.16 * s.own;
    // Old feathers are browner, and pale at the very tip.
    let black =
        BLACK.lerp(vec3(0.042, 0.034, 0.030), 0.55 * s.own) * (1.0 + 1.0 * smooth(0.55, 1.0, s.u));
    match s.kind {
        UPPER_COVERT => {
            let rear = smooth(-0.95, -0.99, s.r);
            black.lerp(WHITE, 0.55 * rear * smooth(0.15, 0.3, s.q)) * 1.25
        }
        LINING => {
            let on = clouds(vec2(s.q * 9.0, s.r * 2.6)) + 0.6 * (s.own - 0.5)
                - 1.3 * smooth(0.55, 0.95, s.r.abs())
                - 1.2 * smooth(0.82, 0.98, s.q);
            black.lerp(WHITE * 0.9, smooth(-0.25, 0.0, on)) * tone
        }
        TAIL => black,
        THIGH => WHITE.lerp(black, smooth(0.1, 0.4, spots(vec2(s.q * 40.0, s.r * 1.7)))) * tone,
        _ => {
            let jag = 0.05 * spots(vec2(s.q * 23.0, s.r * 9.0));
            let mask = smooth(0.008, -0.008, s.q - level(MASK, s.r) + 0.25 * jag);
            let back = smooth(0.02, -0.02, at_edge(BACK, s) + jag);
            let band = smooth(-0.02, 0.02, s.r - level(OVER, s.q) + jag)
                * smooth(0.02, -0.02, s.r - level(UNDER, s.q) + jag)
                * smooth(0.925, 0.935, s.q);
            // Every bird has spots of its own on the breast.
            let drop = stubs(vec2(s.q * 6.3, s.r * 2.1), 1.0)
                * smooth(0.25, 0.4, spots(vec2(s.q * 5.0 + 9.0, s.r * 1.5)))
                * smooth(1.05, 1.12, s.q)
                * smooth(1.9, 1.8, s.q)
                * smooth(0.12, 0.2, s.r - level(UNDER, s.q));
            let on = mask.max(back).max(band).max(drop);
            (WHITE * tone).lerp(black, on)
        }
    }
}

/// The pale streak on the side of its upper bill.
const STREAK: &[[f32; 2]] = &[
    [28.0, 8.5],
    [28.5, 11.0],
    [34.0, 11.0],
    [39.0, 7.8],
    [43.5, 2.4],
    [39.0, 3.0],
    [32.5, 5.2],
];

fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let wear = sheets(q);
    let black = vec3(0.020, 0.018, 0.018) * (1.0 + 0.45 * wear);
    let pale = vec3(0.46, 0.43, 0.41) * (1.0 + 0.10 * wear);
    let scuff = smooth(0.35, 0.8, clouds(vec2(q.z * 0.35, q.y * 1.3)));
    let c = black.lerp(vec3(0.10, 0.095, 0.090), 0.35 * scuff);
    let on = if upper {
        smooth(-0.9, 1.3, within(STREAK, vec2(q.z, q.y)) + 0.7 * wear)
    } else {
        let z = q.z + 0.35 * q.y + 0.9 * wear;
        smooth(28.6, 31.0, z) * smooth(37.8, 34.5, z)
    };
    let c = c.lerp(pale, 0.92 * on);
    // Horn is thin and brown along the mouth.
    let lip = smooth(0.13, 0.03, h) * smooth(2.0, 12.0, q.z);
    c.lerp(
        vec3(0.20, 0.155, 0.125),
        0.6 * lip * if upper { 1.0 } else { 0.4 },
    )
}

/// Its horn grows in long plates that split at the root like old wood.
fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let root = smooth(27.0, 9.0, q.z + 3.0 * spots(vec2(q.y * 0.8, 3.0)));
    let y = q.y + 0.045 * q.z + 0.35 * spots(vec2(q.z * 0.14, q.y * 0.5));
    let run = spots(vec2(q.z * 0.045 + 2.0, y * 1.15)) + 0.55 * spots(vec2(q.z * 0.08, y * 2.7));
    let split = smooth(0.05, 0.65, run);
    let edge = 0.28 * smooth(0.12, 0.0, h) * smooth(54.0, 40.0, q.z) + 0.06 * sheets(q);
    let hole = if upper {
        // The nostril is a slit at the end of the streak.
        1.2 * smooth(
            1.0,
            0.4,
            (vec2(q.z - 27.0, (q.y - 7.2) * 3.2) / 4.2).length(),
        )
    } else {
        0.0
    };
    edge + 0.75 * root * split + hole
}

/// Naked skin over its eye, that gives off heat.
const PINK: &[[f32; 2]] = &[
    [-40.6, 3.9],
    [-42.5, 2.0],
    [-42.8, -0.5],
    [-40.6, -3.6],
    [-36.2, -5.5],
    [-31.2, -5.1],
    [-26.2, -3.0],
    [-22.5, 0.1],
    [-21.2, 3.2],
    [-20.6, 5.8],
    [-18.1, 7.4],
    [-15.0, 7.6],
    [-11.9, 6.4],
    [-8.8, 5.8],
    [-6.9, 4.1],
    [-5.0, 5.9],
    [-5.0, 8.9],
    [-6.9, 12.0],
    [-10.0, 14.8],
    [-13.8, 16.1],
    [-18.8, 16.4],
    [-23.8, 15.1],
    [-28.8, 12.6],
    [-33.8, 9.5],
    [-38.1, 6.4],
];

fn skin(q: Vec3) -> (Vec3, f32) {
    let p = vec2(q.z, q.y);
    let eye = smooth(-1.0, 0.0, within(PINK, p));
    let grain = pebbles(p + 0.2 * spots(p), 0.75);
    let pink = vec3(0.70, 0.300, 0.300).lerp(
        vec3(0.74, 0.44, 0.42),
        smooth(9.0, 6.5, vec2(q.z + 32.6, q.y - 2.4).length()),
    ) * (0.90 + 0.12 * grain + 0.10 * clouds(p * 0.3));
    let gape = vec3(0.42, 0.25, 0.23).lerp(BLACK, smooth(-9.0, -5.0, q.z));
    (gape.lerp(pink, eye), eye * 0.13 * grain)
}

fn bare(_: Spot, q: Vec3) -> f32 {
    if q.z < -4.0 && q.z > -44.0 && q.y > -7.0 {
        let p = vec2(q.z, q.y);
        within(PINK, p) + 0.35 * clouds(p * 0.7)
    } else {
        -1.0
    }
}

const LINE: &[[f32; 5]] = &[
    [-4.3, -20.7, 43.5, 40.5, 24.1],
    [-7.0, -27.3, 49.3, 40.5, 27.1],
    [-11.0, -34.1, 52.3, 40.6, 30.0],
    [-16.5, -40.5, 53.0, 40.6, 30.6],
    [-23.7, -46.2, 53.7, 40.5, 31.4],
    [-32.4, -50.7, 54.3, 40.6, 32.4],
    [-41.7, -54.7, 56.3, 57.3, 33.7],
    [-51.9, -58.4, 59.0, 60.9, 35.7],
    [-62.8, -61.9, 57.7, 66.7, 37.8],
    [-74.3, -65.2, 56.9, 70.3, 40.2],
    [-86.1, -68.3, 57.2, 72.0, 45.6],
    [-98.5, -71.7, 65.3, 71.9, 51.2],
    [-111.0, -75.3, 72.9, 69.9, 55.9],
    [-124.1, -79.6, 77.9, 69.5, 59.8],
    [-137.0, -84.6, 80.7, 72.2, 63.6],
    [-150.3, -90.2, 83.1, 76.0, 66.6],
    [-164.0, -96.1, 85.8, 78.5, 68.4],
    [-177.9, -101.8, 88.6, 80.0, 70.1],
    [-192.5, -107.7, 91.1, 80.8, 72.0],
    [-207.0, -113.6, 92.8, 80.4, 73.8],
    [-222.0, -120.2, 93.7, 80.0, 75.5],
    [-237.0, -127.2, 93.9, 79.6, 76.9],
    [-252.1, -134.7, 93.2, 78.2, 78.3],
    [-267.5, -142.6, 91.8, 75.8, 79.7],
    [-282.8, -151.0, 89.7, 75.3, 81.1],
    [-298.0, -160.5, 86.8, 76.4, 81.7],
    [-312.7, -171.3, 82.8, 79.2, 80.8],
    [-326.5, -183.6, 77.0, 79.8, 80.0],
    [-339.3, -197.3, 69.3, 72.4, 79.3],
    [-350.9, -212.4, 58.1, 64.0, 77.0],
    [-361.2, -228.7, 42.7, 56.6, 61.1],
    [-370.5, -246.3, 24.1, 50.4, 48.4],
    [-378.6, -264.4, 14.2, 41.2, 36.6],
    [-385.9, -283.2, 12.4, 32.8, 29.2],
    [-392.7, -302.7, 9.3, 23.7, 24.5],
    [-399.1, -322.0, 5.0, 5.0, 22.0],
];

static ARM: Arm = super::arm(206.0);

static BLADE: &[[f32; 4]] = &[
    [0.0, 16.7, -15.0, 8.0],
    [16.7, 18.3, -20.8, 7.0],
    [37.5, 22.5, -33.3, 5.8],
    [58.3, 27.1, -38.3, 5.2],
    [75.0, 30.4, -36.7, 4.8],
    [95.8, 34.6, -24.2, 4.2],
    [125.0, 33.8, -15.0, 3.5],
    [154.2, 28.8, -11.7, 2.7],
    [183.3, 17.9, -9.2, 1.8],
    [197.9, 9.6, -7.1, 1.1],
    [205.0, 3.3, -5.0, 0.8],
];
pub static AFRICAN: Kind = Kind {
    name: "African penguin",
    who: foreplay_eyes::AnimalEye::Jackass,
    stand: Shape {
        line: LINE,
        marks: [118.0, 445.0, 512.0],
        bow: 0.0,
    },
    fly: Shape {
        line: LINE,
        marks: [118.0, 445.0, 512.0],
        bow: 0.0,
    },
    bill: Bill {
        ridge: &[
            [-11.2, 25.8],
            [-6.2, 21.4],
            [-2.5, 18.0],
            [0.6, 16.8],
            [6.2, 16.6],
            [13.8, 16.5],
            [21.2, 16.1],
            [28.8, 15.5],
            [35.0, 14.9],
            [41.2, 14.0],
            [46.2, 12.5],
            [50.0, 10.1],
            [53.1, 7.0],
            [55.2, 3.6],
            [56.5, 0.4],
            [57.0, -2.4],
            [57.0, -3.6],
        ],
        mouth: &[
            [-11.2, -1.8],
            [-6.2, -0.8],
            [0.0, 0.1],
            [6.2, 0.6],
            [13.8, 0.9],
            [21.2, 1.1],
            [28.8, 1.2],
            [35.0, 1.5],
            [41.2, 1.8],
            [46.2, 1.9],
            [49.4, 1.7],
            [51.9, 1.1],
            [53.8, 0.1],
            [55.2, -1.1],
            [56.2, -2.4],
            [56.9, -3.6],
        ],
        lip: &[
            [-11.2, -1.9],
            [-6.2, -0.9],
            [0.0, -0.0],
            [6.2, 0.5],
            [13.8, 0.7],
            [21.2, 1.0],
            [26.2, 1.1],
            [31.2, 1.2],
            [36.2, 1.4],
            [41.2, 1.6],
            [45.6, 1.7],
            [49.0, 1.6],
            [51.5, 1.1],
            [53.1, 0.3],
            [54.2, -0.4],
            [55.0, -1.1],
        ],
        under: &[
            [-11.2, -38.0],
            [-6.2, -32.0],
            [0.0, -24.0],
            [6.2, -17.4],
            [13.8, -12.5],
            [21.2, -10.6],
            [26.2, -10.1],
            [31.2, -9.8],
            [36.2, -9.4],
            [41.2, -8.6],
            [45.6, -7.4],
            [49.0, -6.0],
            [51.5, -4.8],
            [53.1, -3.9],
            [54.2, -3.1],
            [55.0, -2.6],
        ],
        gape: &[
            [-20.6, -10.8],
            [-16.2, -7.4],
            [-11.9, -4.1],
            [-8.8, -2.2],
            [-4.4, -0.5],
            [0.0, 0.0],
        ],
        bare: &[
            [-0.2, 16.8],
            [-2.5, 14.9],
            [-4.2, 12.0],
            [-4.8, 8.9],
            [-4.0, 6.1],
            [-5.2, 3.6],
            [-6.9, 0.4],
            [-11.9, -3.6],
            [-16.9, -7.4],
            [-21.0, -10.4],
            [-19.8, -11.1],
            [-15.6, -9.1],
            [-11.9, -6.4],
            [-8.8, -5.1],
            [-3.8, -5.9],
            [0.6, -6.9],
            [4.4, -8.4],
            [8.8, -11.1],
            [14.4, -11.9],
            [21.2, -10.9],
            [24.5, -10.4],
        ],
        wide: &[
            [-12.0, 15.0],
            [0.0, 11.8],
            [15.0, 9.8],
            [30.0, 8.2],
            [42.0, 6.6],
            [50.0, 4.2],
            [55.0, 1.8],
            [57.2, 0.4],
        ],
        eye: vec2(2.4, -32.6),
        root: &[[-99.0, -7.0], [99.0, -7.0]],
        jaw: 45.0,
        horn,
        cut,
        skin,
        clear: 0.12,
        wear: 1.0,
    },
    ball: 9.4,
    open: 5.9,
    iris: vec3(0.046, 0.028, 0.019),
    pupil: 0.36,
    fleck: (vec3(0.090, 0.060, 0.042), 0.3),
    lid: Lid {
        ring: vec3(0.60, 0.36, 0.34),
        bead: vec3(0.70, 0.47, 0.44),
        beads: 60.0,
        bold: 0.15,
        fat: 0.4,
        corners: [0.10, 0.12],
        shade: 0.035,
    },
    plumes: &[
        [0.0, 3.6],
        [0.3, 6.0],
        [0.8, 10.0],
        [1.2, 15.0],
        [2.0, 17.0],
        [2.8, 17.0],
        [3.0, 16.0],
        [4.0, 15.0],
    ],
    slim: 0.245,
    bare,
    brow: 1.0,
    throat: 0.0,
    sleek: 0.0,
    crest: [0.0, 0.01, 0.0],
    shut: super::shut(206.0),
    arm: &ARM,
    reach: &[[0.0, 1.0], [1.0, 1.0]],
    hand: &[0.0],
    arms: (0, [0.0, 0.0]),
    fingers: 0.0,
    tail: Tail {
        pairs: 8,
        long: [60.0, 44.0],
        half: 4.0,
        fan: 0.2,
        rest: 0.0,
    },
    legs: Legs {
        hip: vec3(40.0, -385.0, -140.0),
        hock: vec3(37.0, -442.0, -156.0),
        foot: vec3(36.0, -470.8, -136.0),
        thick: 8.6,
        toe: 64.0,
        make: &Foot {
            toes: super::TOES,
            middle: 1,
            free: 0.17,
            cut: 0.20,
            plates: false,
            deep: 1.25,
            claw: 1.9,
            comb: false,
            grip: 0.0,
            plate: vec3(0.040, 0.036, 0.037),
            grain: vec3(0.028, 0.025, 0.026),
            line: vec3(0.010, 0.009, 0.010),
            worn: vec3(0.110, 0.095, 0.092),
            web: vec3(0.028, 0.025, 0.026),
            vein: vec3(0.010, 0.009, 0.010),
            sole: vec3(0.045, 0.036, 0.034),
            joint: vec3(0.040, 0.036, 0.037),
            horn: [vec3(0.030, 0.027, 0.026), vec3(0.012, 0.011, 0.011)],
            blot: (vec3(0.52, 0.30, 0.28), 0.42),
        },
        tucked: 300.0,
        boots: false,
    },
    paint,
    manner: super::MANNER,
    hunt: Hunt::Chase,
    draft: 0.80,
    face: Face::PLAIN,
    flipper: Some(&Flipper {
        root: vec2(196.0, 1.25),
        line: BLADE,
        lean: 0.0,
        joints: [62.0, 125.0],
        plume: 8.0,
    }),
};
