//! The emperor penguin of the Antarctic ice. Its outline, bill, eye and pattern are measured from
//! photographs in the public domain (iNaturalist 769846210, 775406732, 351615740 and 768714601, CC0). Nothing of the pictures is in here but the measures.

use super::fringe;
use crate::beak::{Lid, clouds, seam, sheets};
use crate::coat::smooth;
use crate::owl::{LINING, UPPER_COVERT};
use crate::seabird::{Bill, Face, Flipper, Hunt, Kind, Legs, Line, Shape, Spot, TAIL, THIGH, Tail};
use crate::shape::spots;
use crate::webfoot::Foot;
use crate::wing::{Arm, level};
use bevy_math::{Vec3, vec2, vec3};

const BLACK: Vec3 = Vec3::new(0.0125, 0.0105, 0.0095);
const SLATE: Vec3 = Vec3::new(0.029, 0.030, 0.034);
const WHITE: Vec3 = Vec3::new(0.83, 0.81, 0.74);
const CREAM: Vec3 = Vec3::new(0.85, 0.74, 0.42);
const BUTTER: Vec3 = Vec3::new(0.80, 0.63, 0.31);
const YELLOW: Vec3 = Vec3::new(0.88, 0.50, 0.035);
const ORANGE: Vec3 = Vec3::new(0.86, 0.33, 0.006);

/// How far back the black of its head reaches, by the place round it.
const HOOD: Line = &[
    [0.000, 0.665],
    [0.180, 0.650],
    [0.480, 0.630],
    [0.700, 0.612],
    [0.930, 0.608],
    [1.050, 0.622],
    [1.220, 0.655],
    [1.320, 0.700],
    [1.370, 0.735],
    [1.420, 0.758],
    [1.500, 0.768],
    [1.650, 0.772],
    [2.000, 0.782],
    [2.400, 0.800],
    [3.200, 0.820],
];

/// How far round the dark of its back reaches, along the body.
const BACK: Line = &[
    [0.750, 1.500],
    [0.780, 1.650],
    [0.880, 1.664],
    [1.012, 1.630],
    [1.110, 1.570],
    [1.214, 1.560],
    [1.327, 1.490],
    [1.470, 1.400],
    [1.650, 1.270],
    [1.811, 1.180],
    [1.843, 1.249],
    [1.881, 1.390],
    [1.922, 1.553],
    [1.956, 1.738],
    [1.967, 1.911],
    [1.976, 2.210],
    [2.000, 3.200],
];

fn paint(s: Spot) -> Vec3 {
    let tone = 0.94 + 0.12 * s.own;
    match s.kind {
        UPPER_COVERT => {
            let rear = smooth(-0.93, -0.985, s.r);
            let scale = 0.85 + 0.35 * smooth(0.5, 0.95, s.u);
            // Its front edge is black, as the stripe above it.
            (vec3(0.052, 0.055, 0.064).lerp(BLACK, 0.9 * smooth(0.80, 0.95, s.r)) * scale * tone)
                .lerp(WHITE, 0.9 * rear * smooth(0.12, 0.3, s.q))
        }
        LINING => {
            let dark = smooth(0.70, 0.90, s.r + 0.25 * smooth(0.80, 1.0, s.q))
                .max(smooth(0.90, 0.99, s.q))
                .max(0.7 * smooth(-0.90, -0.97, s.r));
            (WHITE * 0.80).lerp(SLATE, dark * (0.85 + 0.15 * s.own)) * tone
        }
        TAIL => BLACK * (1.3 + 0.8 * s.u) * tone,
        THIGH => WHITE * tone,
        _ => {
            let far = s.q - level(HOOD, s.r);
            let hood = smooth(0.004, -0.004, far + 0.004 * (s.own - 0.5));
            // Behind it, on the side of the neck, a clear yellow that runs out
            // into cream after two centimetres. Under the chin the breast is
            // the colour of butter, and white from the shoulders down.
            let side = smooth(0.30, 0.50, s.r) * smooth(1.52, 1.36, s.r);
            let breast = smooth(1.20, 1.55, s.r);
            let reach = 0.02 + 0.055 * smooth(0.45, 1.0, s.r);
            let run = 0.6 * spots(vec2(s.q * 9.0, s.r * 7.0)) + 0.4 * s.own;
            let warm = smooth(0.30, 0.0, far + 0.06 * run);
            let mut pale = CREAM.lerp(BUTTER, breast * warm);
            let gold = YELLOW.lerp(ORANGE, smooth(reach + 0.01, 0.4 * reach, far));
            pale = pale.lerp(
                gold,
                side * smooth(0.075, 0.0, far - reach + 0.02 * (s.own - 0.5)),
            );
            pale = pale.lerp(WHITE, smooth(1.0, 1.35, s.q + 0.06 * run));
            // The nape is dark, and what is pale greys into the back.
            let nape = smooth(0.30, 0.13, s.r + 0.08 * (s.own - 0.5));
            let from = 0.72 + 0.11 * smooth(0.2, 1.1, s.r);
            let grey = smooth(from, from + 0.16, s.q + 0.05 * (s.own - 0.5));
            pale = pale.lerp(fringe(SLATE, 0.20, s), nape);
            // Back, with a black stripe along its edge.
            let edge = s.r - level(BACK, s.q) + 0.014 * (s.own - 0.5);
            let on = smooth(0.012, -0.012, edge);
            let stripe = smooth(-0.30, -0.22, edge)
                * smooth(1.55, 1.25, s.q)
                * smooth(0.0, 0.012, s.q - level(TOP, s.r));
            let c = pale.lerp(fringe(SLATE, 0.15, s), on * grey);
            let c = c.lerp(BLACK, on * stripe);
            c.lerp(BLACK * (0.55 + 0.3 * s.u), hood) * tone
        }
    }
}

/// Where the black stripe begins on the neck, by the place round it.
const TOP: Line = &[[1.28, 0.82], [1.40, 0.79], [1.50, 0.782], [1.65, 0.778]];

/// Above this line the plate of its lower bill is pink, below violet.
const VIOLET: &[[f32; 2]] = &[
    [-16.0, -13.0],
    [0.0, -11.2],
    [8.0, -11.2],
    [23.0, -10.4],
    [31.0, -8.0],
];

fn plate(q: Vec3) -> Vec3 {
    let pink = vec3(0.90, 0.33, 0.155);
    let violet = vec3(0.120, 0.080, 0.215);
    let grey = vec3(0.060, 0.070, 0.088);
    let wear = sheets(q);
    let line = level(VIOLET, q.z) + 0.5 * wear;
    let c = pink * (1.0 + 0.05 * wear);
    let c = c.lerp(
        violet,
        smooth(line + 1.3, line - 1.3, q.y).max(smooth(26.0, 36.0, q.z + wear)),
    );
    let c = c.lerp(grey, smooth(36.0, 46.0, q.z + 2.0 * wear));
    let c = c.lerp(BLACK * 1.6, smooth(52.0, 62.0, q.z));
    // Its end under the eye is amber.
    c.lerp(vec3(0.62, 0.36, 0.13), smooth(-57.0, -64.0, q.z))
}

fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let wear = sheets(q);
    if upper {
        let black = vec3(0.016, 0.015, 0.018) * (1.0 + 0.35 * wear);
        let blue = vec3(0.030, 0.040, 0.120);
        let strip = smooth(0.42, 0.24, h) * smooth(24.0, 4.0, q.z);
        let scuff = smooth(0.45, 0.75, clouds(vec2(q.z * 0.30, q.y * 0.9)));
        black
            .lerp(blue, 0.22 * strip)
            .lerp(vec3(0.075, 0.074, 0.080), 0.15 * scuff)
    } else {
        plate(q) * (1.0 - 0.55 * smooth(0.10, 0.0, h))
    }
}

/// The nostril lies hidden in a groove along the side.
const GROOVE: &[[f32; 2]] = &[
    [-6.0, 9.0],
    [5.0, 8.0],
    [20.0, 4.6],
    [36.0, -1.5],
    [52.0, -9.5],
];

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let edge = 0.30 * smooth(0.10, 0.0, h) * smooth(66.0, 50.0, q.z) + 0.05 * sheets(q);
    if upper {
        edge + 0.75 * seam(q.y - level(GROOVE, q.z), 1.1) * smooth(54.0, 40.0, q.z)
    } else {
        edge
    }
}

/// The plate goes on over the skin as far as under the eye.
fn skin(q: Vec3) -> (Vec3, f32) {
    let line = level(GAPE, q.z);
    let on = smooth(0.35, -0.35, q.y - line);
    let low = level(CHIN, q.z);
    // Its lower rim is round.
    let round = smooth(-0.1, 2.2, q.y - low) * smooth(-0.2, 1.4, line - q.y);
    // Flush with the horn where the two meet.
    let round = round * smooth(-6.0, -24.0, q.z);
    let fold = spots(vec2(q.z * 0.8, q.y * 2.6));
    (
        (BLACK * (1.0 + 0.2 * fold)).lerp(plate(q), on),
        0.9 * on * round - 0.25 * seam(q.y - line, 0.5),
    )
}

const GAPE: &[[f32; 2]] = &[
    [-60.0, -10.2],
    [-46.0, -4.8],
    [-34.0, -1.9],
    [-22.0, -0.5],
    [-10.0, -0.5],
    [0.0, 0.3],
];
const CHIN: &[[f32; 2]] = &[
    [-60.0, -10.4],
    [-47.0, -9.4],
    [-35.5, -9.4],
    [-24.0, -10.2],
    [-12.7, -11.3],
    [0.0, -13.6],
];

fn bare(_: Spot, _: Vec3) -> f32 {
    -1.0
}

const LINE: &[[f32; 5]] = &[
    [-2.2, -23.9, 17.0, 28.2, 26.4],
    [-1.3, -39.4, 20.4, 45.0, 31.8],
    [-0.6, -58.8, 27.2, 51.0, 38.9],
    [-1.9, -73.3, 35.0, 50.0, 43.3],
    [-6.2, -87.2, 44.8, 49.0, 46.8],
    [-13.4, -99.8, 51.0, 49.0, 49.7],
    [-23.2, -110.5, 56.2, 49.0, 51.7],
    [-35.1, -118.9, 64.6, 51.0, 52.5],
    [-48.5, -124.6, 74.5, 56.0, 56.2],
    [-62.7, -127.6, 87.5, 70.0, 56.9],
    [-82.0, -129.9, 96.9, 103.4, 61.2],
    [-106.1, -132.7, 105.2, 120.1, 77.2],
    [-130.2, -135.7, 113.3, 128.0, 97.8],
    [-154.3, -138.8, 122.2, 135.5, 114.2],
    [-183.2, -142.6, 133.8, 144.0, 129.0],
    [-221.7, -147.4, 145.4, 153.7, 141.1],
    [-260.3, -151.8, 153.4, 161.2, 149.9],
    [-308.7, -156.2, 158.6, 167.8, 158.8],
    [-357.1, -159.4, 160.5, 171.5, 165.6],
    [-405.6, -161.6, 159.8, 169.6, 169.6],
    [-454.1, -163.1, 157.2, 165.6, 170.9],
    [-502.7, -164.6, 150.8, 160.3, 168.2],
    [-551.2, -167.1, 142.6, 154.2, 162.5],
    [-599.5, -171.9, 132.0, 148.1, 157.2],
    [-647.2, -180.7, 118.1, 144.9, 156.3],
    [-684.4, -192.0, 106.5, 140.3, 151.9],
    [-719.4, -208.7, 91.2, 110.0, 139.6],
    [-750.3, -232.1, 65.5, 76.8, 119.7],
    [-769.6, -253.9, 37.6, 61.7, 101.5],
    [-785.4, -278.3, 29.1, 48.4, 81.1],
    [-800.1, -308.9, 21.1, 39.5, 63.3],
    [-812.2, -340.7, 12.0, 29.0, 53.9],
];

static ARM: Arm = super::arm(373.0);

static BLADE: &[[f32; 4]] = &[
    [0.0, 24.0, -16.0, 14.0],
    [22.0, 38.0, -28.0, 13.5],
    [45.0, 43.0, -38.0, 12.5],
    [80.0, 42.0, -48.0, 11.0],
    [130.0, 42.0, -52.0, 9.5],
    [183.0, 45.0, -42.0, 8.0],
    [235.0, 44.0, -33.0, 6.6],
    [288.0, 38.0, -27.0, 5.4],
    [320.0, 28.0, -28.0, 4.4],
    [345.0, 13.0, -31.0, 3.2],
    [362.0, 0.0, -31.0, 2.0],
    [373.0, -12.0, -29.0, 1.4],
];
pub static EMPEROR: Kind = Kind {
    name: "emperor penguin",
    who: foreplay_eyes::AnimalEye::Emperor,
    stand: Shape {
        line: LINE,
        marks: [205.0, 868.0, 925.0],
        bow: -0.175,
    },
    fly: Shape {
        line: LINE,
        marks: [205.0, 868.0, 925.0],
        bow: -0.175,
    },
    bill: Bill {
        ridge: &[
            [-12.4, 16.6],
            [-6.2, 14.6],
            [0.0, 13.0],
            [6.2, 11.9],
            [12.4, 10.8],
            [20.1, 9.0],
            [27.9, 7.0],
            [35.6, 4.4],
            [41.8, 1.8],
            [48.0, -1.4],
            [52.6, -4.4],
            [57.3, -7.4],
            [61.0, -11.1],
            [64.7, -15.2],
            [67.8, -18.9],
            [69.0, -21.7],
        ],
        mouth: &[
            [-12.4, 1.2],
            [-6.2, 0.9],
            [0.0, 0.5],
            [7.7, -0.3],
            [15.5, -1.4],
            [23.2, -2.8],
            [29.4, -4.3],
            [35.6, -6.2],
            [41.8, -8.8],
            [48.0, -11.8],
            [52.6, -14.1],
            [57.3, -16.4],
            [61.0, -18.4],
            [64.4, -20.3],
            [67.2, -21.7],
            [69.0, -22.6],
        ],
        lip: &[
            [-12.4, 1.1],
            [-6.2, 0.8],
            [0.0, 0.3],
            [7.7, -0.5],
            [15.5, -1.5],
            [23.2, -2.9],
            [29.4, -4.5],
            [35.6, -6.3],
            [41.8, -9.0],
            [48.0, -11.9],
            [52.6, -14.2],
            [57.3, -16.6],
            [60.4, -18.2],
            [62.8, -19.6],
            [64.7, -20.6],
            [66.3, -21.4],
        ],
        under: &[
            [-12.4, -16.4],
            [-6.2, -15.8],
            [0.0, -15.2],
            [7.7, -14.6],
            [15.5, -14.2],
            [23.2, -14.2],
            [29.4, -14.7],
            [35.6, -15.5],
            [41.8, -16.4],
            [48.0, -17.6],
            [52.6, -18.6],
            [57.3, -19.8],
            [60.4, -20.7],
            [62.8, -21.4],
            [64.7, -21.8],
            [66.3, -22.3],
        ],
        gape: &[
            [-60.0, -10.2],
            [-46.0, -4.8],
            [-34.0, -1.9],
            [-22.0, -0.5],
            [-10.0, -0.3],
            [0.0, 0.6],
        ],
        bare: &[
            [7.7, 14.2],
            [6.5, 9.0],
            [-4.6, 7.1],
            [-12.4, 4.0],
            [-17.0, 1.4],
            [-34.0, -1.6],
            [-46.0, -4.6],
            [-60.0, -10.3],
            [-47.0, -9.6],
            [-35.5, -9.6],
            [-24.0, -10.4],
            [-10.8, -12.0],
            [0.0, -13.8],
            [7.7, -14.7],
        ],
        wide: &[
            [-14.0, 19.5],
            [0.0, 14.5],
            [10.0, 11.8],
            [25.0, 8.6],
            [45.0, 5.6],
            [60.0, 3.0],
            [67.0, 1.2],
            [70.0, 0.3],
        ],
        eye: vec2(4.6, -86.4),
        root: &[[-99.0, -7.0], [99.0, -7.0]],
        jaw: 40.0,
        horn,
        cut,
        skin,
        clear: 0.18,
        wear: 1.0,
    },
    ball: 16.0,
    open: 5.8,
    iris: vec3(0.012, 0.008, 0.007),
    pupil: 0.34,
    fleck: (vec3(0.020, 0.011, 0.008), 0.4),
    lid: Lid {
        ring: vec3(0.042, 0.042, 0.049),
        bead: vec3(0.085, 0.087, 0.098),
        beads: 84.0,
        bold: 0.45,
        fat: 0.29,
        corners: [0.92, 0.92],
        shade: 0.035,
        almond: [0.0, 1.0],
    },
    plumes: &[
        [0.0, 4.5],
        [0.3, 6.2],
        [0.8, 10.0],
        [1.2, 20.0],
        [2.0, 24.0],
        [2.8, 24.0],
        [3.0, 22.0],
        [4.0, 20.0],
    ],
    slim: 0.145,
    bare,
    brow: 1.0,
    throat: 0.0,
    sleek: 0.0,
    crest: [0.0, 0.01, 0.0],
    shut: super::shut(373.0),
    arm: &ARM,
    reach: &[[0.0, 1.0], [1.0, 1.0]],
    hand: &[0.0],
    arms: (0, [0.0, 0.0]),
    fingers: 0.0,
    tail: Tail {
        pairs: 10,
        long: [118.0, 80.0],
        half: 5.5,
        fan: 0.2,
        rest: 0.0,
    },
    legs: Legs {
        hip: vec3(74.0, -690.0, -168.0),
        hock: vec3(64.0, -800.0, -178.0),
        foot: vec3(62.0, -840.0, -150.0),
        thick: 15.5,
        toe: 104.0,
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
            plate: vec3(0.034, 0.032, 0.035),
            grain: vec3(0.024, 0.022, 0.024),
            line: vec3(0.007, 0.006, 0.007),
            worn: vec3(0.090, 0.085, 0.085),
            web: vec3(0.024, 0.022, 0.024),
            vein: vec3(0.007, 0.006, 0.007),
            sole: vec3(0.045, 0.036, 0.034),
            joint: vec3(0.034, 0.032, 0.035),
            horn: [vec3(0.030, 0.027, 0.026), vec3(0.012, 0.011, 0.011)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 300.0,
        boots: 1.0,
    },
    paint,
    manner: super::MANNER,
    hunt: Hunt::Chase,
    draft: 0.80,
    face: Face {
        // Behind lids as long as an almond the ball lies deeper: their
        // corners would stand out from the head else.
        deep: 0.81,
        ..Face::PLAIN
    },
    fowl: None,
    flipper: Some(&Flipper {
        root: vec2(360.0, 1.24),
        line: BLADE,
        lean: -0.02,
        joints: [125.0, 244.0],
        plume: 11.0,
    }),
};
