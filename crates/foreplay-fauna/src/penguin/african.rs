//! The African penguin of the Cape. Its outline, bill, eye and pattern are measured from
//! photographs in the public domain (iNaturalist 531394049, 28357483, 531396539 and 484536300, CC0). Nothing of the pictures is in here but the measures.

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
    [0.000, 0.100],
    [0.800, 0.110],
    [0.870, 0.150],
    [0.905, 0.330],
    [0.960, 0.395],
    [1.050, 0.430],
    [1.130, 0.500],
    [1.170, 0.620],
    [1.240, 0.680],
    [1.310, 0.712],
    [1.430, 0.712],
    [1.560, 0.695],
    [1.800, 0.660],
    [2.170, 0.636],
    [2.780, 0.620],
    [3.200, 0.620],
];

/// How far round crown, nape and back are black, along the body.
const BACK: Line = &[
    [0.000, 0.300],
    [0.060, 0.360],
    [0.127, 0.620],
    [0.220, 0.640],
    [0.280, 0.790],
    [0.330, 0.820],
    [0.370, 0.780],
    [0.450, 0.690],
    [0.590, 0.656],
    [0.720, 0.660],
    [0.820, 0.750],
    [0.907, 0.880],
    [1.007, 1.060],
    [1.050, 1.200],
    [1.090, 1.280],
    [1.130, 1.330],
    [1.180, 1.270],
    [1.250, 1.340],
    [1.300, 1.320],
    [1.355, 1.150],
    [1.420, 0.970],
    [1.490, 0.980],
    [1.620, 1.090],
    [1.725, 1.220],
    [1.810, 1.350],
    [1.887, 1.430],
    [1.936, 1.570],
    [1.970, 2.170],
    [1.990, 3.200],
];

/// The black horseshoe over its breast and down its flanks: upper and lower
/// edge.
const OVER: Line = &[
    [0.700, 3.300],
    [0.720, 3.010],
    [0.763, 2.530],
    [0.814, 2.180],
    [0.915, 1.880],
    [0.975, 1.637],
    [1.020, 1.520],
    [1.050, 1.430],
    [1.120, 1.490],
    [1.160, 1.400],
    [1.240, 1.420],
    [1.360, 1.360],
    [1.450, 1.330],
    [1.557, 1.340],
    [1.667, 1.320],
    [1.750, 1.400],
    [1.800, 1.420],
    [1.855, 1.570],
    [1.897, 2.020],
    [1.922, 2.550],
    [1.930, 3.300],
];
const UNDER: Line = &[
    [0.780, 3.300],
    [0.790, 3.100],
    [0.880, 2.580],
    [0.960, 2.240],
    [1.020, 1.940],
    [1.050, 1.780],
    [1.120, 1.800],
    [1.190, 1.770],
    [1.250, 1.650],
    [1.360, 1.645],
    [1.480, 1.687],
    [1.560, 1.680],
    [1.620, 1.630],
    [1.680, 1.566],
    [1.740, 1.560],
    [1.800, 1.650],
    [1.855, 1.950],
    [1.876, 2.460],
    [1.900, 3.300],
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
        // White in front, dark behind.
        THIGH => {
            let jag = 0.18 * spots(vec2(s.q * 23.0, s.r * 3.0));
            WHITE.lerp(black, smooth(1.55, 1.85, s.r + jag)) * tone
        }
        _ => {
            let jag = 0.035 * spots(vec2(s.q * 23.0, s.r * 9.0));
            let mask = smooth(0.008, -0.008, s.q - level(MASK, s.r) + 0.25 * jag);
            let back = smooth(
                0.02,
                -0.02,
                s.r - level(BACK, s.q) + 0.02 * (s.own - 0.5) + jag,
            );
            let band = smooth(-0.02, 0.02, s.r - level(OVER, s.q) + jag)
                * smooth(0.02, -0.02, s.r - level(UNDER, s.q) + jag)
                * smooth(0.695, 0.705, s.q);
            // Every bird has spots of its own on the breast.
            let drop = stubs(vec2(s.q * 8.0, s.r * 1.75), 1.0)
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
        smooth(-1.4, 1.9, within(STREAK, vec2(q.z, q.y)) + 0.7 * wear)
    } else {
        let z = q.z + 0.35 * q.y + 0.9 * wear;
        smooth(27.8, 31.4, z) * smooth(39.0, 34.0, z)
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
    [-41.6, 5.2],
    [-40.7, -0.2],
    [-36.6, -3.2],
    [-31.2, -3.2],
    [-27.1, -0.8],
    [-25.2, 3.1],
    [-25.0, 6.6],
    [-22.0, 8.6],
    [-17.0, 9.2],
    [-12.0, 8.2],
    [-7.5, 5.2],
    [-4.5, 3.6],
    [-3.8, 7.5],
    [-6.0, 11.5],
    [-10.0, 14.2],
    [-16.0, 16.0],
    [-21.6, 17.4],
    [-27.0, 17.0],
    [-32.5, 15.2],
    [-37.5, 12.0],
    [-40.8, 8.6],
];

fn skin(q: Vec3) -> (Vec3, f32) {
    let p = vec2(q.z, q.y);
    let eye = smooth(-1.0, 0.0, within(PINK, p));
    let grain = pebbles(p + 0.2 * spots(p), 0.75);
    let pink = vec3(0.72, 0.300, 0.250).lerp(
        vec3(0.75, 0.42, 0.36),
        smooth(9.0, 6.5, vec2(q.z + 32.6, q.y - 2.4).length()),
    ) * (0.90 + 0.12 * grain + 0.10 * clouds(p * 0.3));
    let gape = vec3(0.15, 0.09, 0.085).lerp(BLACK, smooth(-9.0, -5.0, q.z));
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
    [-3.9, -19.4, 33.5, 29.0, 24.1],
    [-5.2, -25.8, 40.7, 31.3, 25.1],
    [-7.5, -32.4, 48.1, 33.8, 27.4],
    [-10.7, -38.6, 55.0, 35.8, 29.8],
    [-14.9, -44.2, 58.5, 39.8, 30.4],
    [-19.9, -49.1, 59.5, 41.3, 31.0],
    [-25.6, -53.2, 60.8, 41.9, 31.6],
    [-31.8, -56.3, 62.1, 42.4, 32.3],
    [-38.5, -58.5, 63.1, 43.1, 33.3],
    [-45.4, -59.8, 63.9, 44.8, 34.4],
    [-54.6, -61.1, 65.3, 48.1, 36.2],
    [-63.9, -62.2, 68.7, 50.2, 38.0],
    [-75.5, -63.7, 73.3, 51.7, 40.8],
    [-87.1, -65.2, 76.4, 52.9, 46.0],
    [-100.8, -67.9, 77.0, 56.5, 52.1],
    [-114.4, -71.5, 76.7, 60.4, 56.9],
    [-132.4, -76.6, 77.8, 65.3, 62.2],
    [-150.3, -81.7, 80.3, 67.4, 66.6],
    [-172.8, -88.2, 83.6, 70.7, 69.5],
    [-195.2, -94.6, 86.7, 72.3, 72.3],
    [-217.6, -101.4, 87.5, 71.3, 75.0],
    [-239.7, -109.0, 86.6, 65.7, 77.2],
    [-261.3, -117.8, 84.2, 61.8, 79.1],
    [-282.2, -128.3, 81.8, 57.8, 81.0],
    [-302.0, -140.7, 76.7, 54.4, 81.5],
    [-320.5, -154.9, 70.2, 50.3, 80.3],
    [-337.6, -170.9, 62.2, 42.4, 79.4],
    [-353.3, -188.1, 53.7, 31.4, 73.3],
    [-365.0, -202.7, 47.3, 19.6, 55.8],
    [-376.2, -217.7, 38.9, 13.8, 40.1],
    [-389.5, -236.9, 26.6, 13.8, 26.7],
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
        marks: [118.0, 415.0, 475.0],
        bow: 0.0,
    },
    fly: Shape {
        line: LINE,
        marks: [118.0, 415.0, 475.0],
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
            [-11.2, -22.5],
            [-6.2, -18.8],
            [0.0, -15.6],
            [6.2, -13.7],
            [13.8, -11.6],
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
        almond: [0.0, 1.0],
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
    slim: 0.15,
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
        long: [84.0, 56.0],
        half: 4.0,
        fan: 0.2,
        rest: 0.0,
    },
    legs: Legs {
        hip: vec3(40.0, -341.0, -136.0),
        hock: vec3(37.0, -398.0, -148.0),
        foot: vec3(36.0, -427.0, -128.0),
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
        boots: 0.0,
    },
    paint,
    manner: super::MANNER,
    hunt: Hunt::Chase,
    draft: 0.80,
    face: Face::PLAIN,
    fowl: None,
    flipper: Some(&Flipper {
        root: vec2(192.0, 1.15),
        line: BLADE,
        lean: 0.14,
        joints: [62.0, 125.0],
        plume: 8.0,
    }),
};
