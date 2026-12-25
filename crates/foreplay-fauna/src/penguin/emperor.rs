//! The emperor penguin of the Antarctic ice. Its outline, bill, eye and pattern are measured from
//! photographs in the public domain (iNaturalist 769846210, 775406732, 351615740 and 768714601, CC0). Nothing of the pictures is in here but the measures.

use super::{at_edge, fringe};
use crate::beak::{Lid, clouds, seam, sheets};
use crate::coat::smooth;
use crate::owl::{LINING, UPPER_COVERT};
use crate::seabird::{Bill, Face, Flipper, Hunt, Kind, Legs, Line, Shape, Spot, TAIL, THIGH, Tail};
use crate::shape::spots;
use crate::webfoot::Foot;
use crate::wing::{Arm, level};
use bevy_math::{Vec3, vec2, vec3};

const BLACK: Vec3 = Vec3::new(0.012, 0.011, 0.012);
const SLATE: Vec3 = Vec3::new(0.030, 0.032, 0.040);
const WHITE: Vec3 = Vec3::new(0.80, 0.79, 0.755);
const CREAM: Vec3 = Vec3::new(0.80, 0.71, 0.44);
const YELLOW: Vec3 = Vec3::new(0.84, 0.56, 0.09);
const ORANGE: Vec3 = Vec3::new(0.80, 0.29, 0.010);

/// How far back the black of its head reaches, by the place round it.
const HOOD: Line = &[
    [0.0, 0.680],
    [0.6, 0.668],
    [1.07, 0.663],
    [1.20, 0.700],
    [1.27, 0.790],
    [1.36, 0.860],
    [1.66, 0.868],
    [2.10, 0.878],
    [std::f32::consts::PI, 0.975],
];

/// How far round the dark of its back reaches, along the body.
const BACK: Line = &[
    [0.905, 0.62],
    [0.925, 1.12],
    [0.955, 1.28],
    [1.010, 1.46],
    [1.057, 1.45],
    [1.112, 1.37],
    [1.165, 1.34],
    [1.215, 1.18],
    [1.375, 1.14],
    [1.480, 1.18],
    [1.600, 1.23],
    [1.725, 1.28],
    [1.958, 1.32],
    [1.985, 1.26],
    [2.010, 0.86],
    [2.060, 0.62],
    [2.420, 0.44],
    [2.800, 0.72],
    [2.910, 1.31],
    [2.960, 3.20],
];

fn paint(s: Spot) -> Vec3 {
    let tone = 0.94 + 0.12 * s.own;
    match s.kind {
        UPPER_COVERT => {
            let rear = smooth(-0.93, -0.985, s.r);
            let scale = 0.85 + 0.35 * smooth(0.5, 0.95, s.u);
            (vec3(0.031, 0.035, 0.046) * scale * tone)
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
            let hood = smooth(0.006, -0.006, far + 0.010 * (s.own - 0.5));
            // Behind it orange runs out into yellow, cream and the white of
            // the breast.
            let side = smooth(0.55, 0.95, s.r) * smooth(1.75, 1.32, s.r);
            let breast = smooth(1.25, 1.75, s.r);
            let mut pale = YELLOW.lerp(CREAM, smooth(0.03, 0.12, far));
            pale = pale.lerp(
                ORANGE,
                side * smooth(0.105, 0.045, far + 0.02 * (s.own - 0.5)),
            );
            pale = pale.lerp(CREAM, breast * 0.75);
            let run = 0.6 * spots(vec2(s.q * 9.0, s.r * 7.0)) + 0.4 * s.own;
            pale = pale.lerp(WHITE, smooth(0.10, 0.42, far + 0.10 * run - 0.10 * breast));
            // The nape is dark, and greys into the back.
            let nape = smooth(0.42, 0.24, s.r + 0.10 * (s.own - 0.5));
            let grey = smooth(0.74, 0.98, s.q) * smooth(1.05, 0.35, s.r);
            pale = pale.lerp(fringe(SLATE, 0.30, s), (0.85 * grey).max(nape));
            // Back, with a black stripe along its edge.
            let edge = at_edge(BACK, s);
            let on = smooth(0.012, -0.012, edge) * smooth(0.895, 0.925, s.q);
            let stripe = smooth(-0.46, -0.32, edge) * smooth(1.55, 1.25, s.q);
            let back = fringe(SLATE, 0.24, s).lerp(BLACK, stripe);
            let c = pale.lerp(back, on);
            c.lerp(BLACK * (1.0 + 0.6 * s.u), hood) * tone
        }
    }
}

/// Above this line the plate of its lower bill is pink, below violet.
const VIOLET: &[[f32; 2]] = &[
    [-16.0, -13.0],
    [0.0, -11.2],
    [8.0, -9.6],
    [23.0, -6.4],
    [29.0, -4.0],
];

fn plate(q: Vec3) -> Vec3 {
    let pink = vec3(0.74, 0.265, 0.215);
    let violet = vec3(0.085, 0.075, 0.260);
    let grey = vec3(0.060, 0.070, 0.088);
    let wear = sheets(q);
    let line = level(VIOLET, q.z) + 0.5 * wear;
    let c = pink * (1.0 + 0.05 * wear);
    let c = c.lerp(
        violet,
        smooth(line + 1.3, line - 1.3, q.y).max(smooth(23.0, 30.0, q.z + wear)),
    );
    let c = c.lerp(grey, smooth(30.0, 40.0, q.z + 2.0 * wear));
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
            .lerp(blue, 0.85 * strip)
            .lerp(vec3(0.075, 0.074, 0.080), 0.35 * scuff)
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
    [-64.4, -12.9],
    [-57.3, -7.7],
    [-44.9, -2.8],
    [-32.5, 0.3],
    [-17.0, 1.4],
    [0.0, 0.5],
];
const CHIN: &[[f32; 2]] = &[
    [-64.4, -13.2],
    [-41.8, -12.6],
    [-26.0, -12.4],
    [-10.8, -13.3],
    [0.0, -14.4],
];

fn bare(_: Spot, _: Vec3) -> f32 {
    -1.0
}

const LINE: &[[f32; 5]] = &[
    [2.4, -22.3, 19.3, 26.6, 26.0],
    [3.0, -35.6, 24.6, 35.0, 33.5],
    [2.7, -51.5, 34.1, 42.9, 41.2],
    [0.1, -69.6, 47.8, 49.0, 47.5],
    [-6.3, -88.5, 71.0, 52.2, 51.0],
    [-18.0, -106.7, 93.3, 53.3, 52.1],
    [-35.1, -122.3, 108.9, 52.1, 53.8],
    [-57.0, -133.7, 74.7, 51.2, 55.8],
    [-82.7, -139.6, 68.1, 80.0, 69.6],
    [-110.1, -140.1, 66.1, 97.5, 85.1],
    [-139.0, -137.7, 70.1, 117.3, 100.6],
    [-168.6, -134.1, 78.2, 135.4, 116.3],
    [-199.5, -129.5, 90.0, 151.5, 124.8],
    [-231.8, -124.0, 104.0, 166.3, 133.7],
    [-264.5, -118.2, 117.5, 178.5, 139.9],
    [-298.8, -112.7, 128.8, 189.6, 145.4],
    [-334.2, -107.7, 137.1, 201.0, 151.1],
    [-370.6, -103.6, 142.9, 207.2, 156.9],
    [-408.1, -100.5, 146.0, 207.0, 162.9],
    [-446.7, -98.1, 146.2, 206.0, 168.4],
    [-485.8, -96.8, 145.2, 205.4, 170.5],
    [-526.3, -97.2, 142.1, 204.9, 170.7],
    [-567.3, -100.1, 136.0, 205.9, 166.8],
    [-609.5, -105.7, 126.3, 207.5, 162.0],
    [-651.1, -114.4, 112.1, 208.1, 157.1],
    [-693.1, -127.8, 89.3, 191.9, 152.2],
    [-732.9, -147.9, 61.8, 102.6, 118.8],
    [-767.5, -177.4, 16.5, 38.6, 82.1],
    [-794.3, -215.0, 4.8, 24.0, 54.7],
    [-811.9, -257.5, 5.0, 5.0, 48.0],
];

static ARM: Arm = super::arm(360.0);

static BLADE: &[[f32; 4]] = &[
    [0.0, 9.6, -44.7, 15.0],
    [31.9, 8.3, -37.7, 12.0],
    [54.3, 12.8, -44.7, 10.8],
    [79.9, 19.2, -47.9, 9.5],
    [121.4, 30.4, -47.9, 8.5],
    [153.4, 36.1, -32.6, 7.5],
    [191.7, 40.9, -22.4, 6.3],
    [233.2, 43.1, -8.0, 5.5],
    [271.6, 40.6, -1.9, 4.8],
    [319.5, 31.9, 0.0, 3.4],
    [341.9, 24.6, 1.9, 2.7],
    [354.6, 17.3, 3.8, 1.8],
    [360.4, 11.5, 7.0, 1.3],
];
pub static EMPEROR: Kind = Kind {
    name: "emperor penguin",
    who: foreplay_eyes::AnimalEye::Emperor,
    stand: Shape {
        line: LINE,
        marks: [205.0, 805.0, 950.0],
        bow: 0.0,
    },
    fly: Shape {
        line: LINE,
        marks: [205.0, 805.0, 950.0],
        bow: 0.0,
    },
    bill: Bill {
        ridge: &[
            [-12.4, 18.9],
            [-6.2, 16.7],
            [0.0, 14.9],
            [6.2, 13.6],
            [12.4, 12.4],
            [20.1, 10.5],
            [27.9, 8.4],
            [35.6, 5.6],
            [41.8, 2.8],
            [48.0, -0.6],
            [52.6, -3.7],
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
            [-64.4, -12.8],
            [-57.3, -7.7],
            [-44.9, -2.8],
            [-32.5, 0.0],
            [-15.5, 1.2],
            [0.0, 0.6],
        ],
        bare: &[
            [7.7, 14.2],
            [6.5, 9.0],
            [-4.6, 7.1],
            [-12.4, 4.6],
            [-17.0, 2.2],
            [-32.5, 0.3],
            [-44.9, -2.8],
            [-57.3, -7.7],
            [-64.4, -13.0],
            [-57.3, -13.6],
            [-41.8, -12.5],
            [-26.3, -12.4],
            [-10.8, -13.3],
            [0.0, -14.4],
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
    ball: 13.0,
    open: 7.6,
    iris: vec3(0.022, 0.013, 0.010),
    pupil: 0.34,
    fleck: (vec3(0.020, 0.011, 0.008), 0.4),
    lid: Lid {
        ring: vec3(0.016, 0.015, 0.017),
        bead: vec3(0.030, 0.028, 0.030),
        beads: 60.0,
        bold: 0.15,
        fat: 0.2,
        corners: [0.34, 0.36],
        shade: 0.035,
    },
    plumes: &[
        [0.0, 4.5],
        [0.3, 6.2],
        [0.8, 10.0],
        [1.2, 25.0],
        [2.0, 30.0],
        [2.8, 28.0],
        [3.0, 24.0],
        [4.0, 20.0],
    ],
    slim: 0.235,
    bare,
    brow: 1.0,
    throat: 0.0,
    sleek: 0.0,
    crest: [0.0, 0.01, 0.0],
    shut: super::shut(360.0),
    arm: &ARM,
    reach: &[[0.0, 1.0], [1.0, 1.0]],
    hand: &[0.0],
    arms: (0, [0.0, 0.0]),
    fingers: 0.0,
    tail: Tail {
        pairs: 10,
        long: [78.0, 58.0],
        half: 5.5,
        fan: 0.2,
        rest: 0.0,
    },
    legs: Legs {
        hip: vec3(74.0, -690.0, -70.0),
        hock: vec3(64.0, -806.0, -80.0),
        foot: vec3(62.0, -847.9, -48.0),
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
        boots: false,
    },
    paint,
    manner: super::MANNER,
    hunt: Hunt::Chase,
    draft: 0.80,
    face: Face::PLAIN,
    flipper: Some(&Flipper {
        root: vec2(395.0, 0.98),
        line: BLADE,
        lean: -0.02,
        joints: [121.0, 235.0],
        plume: 11.0,
    }),
};
