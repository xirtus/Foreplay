//! The king penguin of the islands round the Antarctic. Its outline, bill, eye and pattern are measured from
//! photographs in the public domain (iNaturalist 457954184, 347212992, 260188964 and 452832450, CC0). Nothing of the pictures is in here but the measures.

use super::fringe;
use crate::beak::{Lid, clouds, seam, sheets, within};
use crate::coat::smooth;
use crate::owl::{LINING, UPPER_COVERT};
use crate::seabird::{Bill, Face, Flipper, Hunt, Kind, Legs, Line, Shape, Spot, TAIL, THIGH, Tail};
use crate::shape::spots;
use crate::webfoot::Foot;
use crate::wing::{Arm, level};
use bevy_math::{Vec3, vec2, vec3};

const BLACK: Vec3 = Vec3::new(0.013, 0.012, 0.012);
const SLATE: Vec3 = Vec3::new(0.066, 0.074, 0.092);
const SILVER: Vec3 = Vec3::new(0.300, 0.315, 0.350);
const WHITE: Vec3 = Vec3::new(0.81, 0.81, 0.79);
const YELLOW: Vec3 = Vec3::new(0.86, 0.60, 0.035);
const ORANGE: Vec3 = Vec3::new(0.83, 0.285, 0.006);

/// How far back the black of its head reaches, by the place round it.
const HOOD: Line = &[
    [0.0, 0.480],
    [0.29, 0.451],
    [0.55, 0.433],
    [0.78, 0.437],
    [1.00, 0.460],
    [1.12, 0.530],
    [1.25, 0.600],
    [1.42, 0.660],
    [1.61, 0.700],
    [2.16, 0.744],
    [2.60, 0.757],
    [std::f32::consts::PI, 0.765],
];

/// The patch behind its ear.
const EAR: Line = &[
    [0.480, 0.14],
    [0.451, 0.29],
    [0.433, 0.55],
    [0.437, 0.78],
    [0.460, 1.00],
    [0.530, 1.12],
    [0.600, 1.25],
    [0.665, 1.45],
    [0.690, 1.62],
    [0.668, 1.30],
    [0.640, 1.02],
    [0.618, 0.70],
    [0.598, 0.32],
    [0.560, 0.13],
    [0.520, 0.09],
];

/// Where the back ends and the breast begins, along the body.
const BACK: Line = &[
    [0.757, 2.78],
    [0.880, 2.37],
    [0.970, 2.06],
    [1.035, 1.74],
    [1.075, 1.60],
    [1.127, 1.49],
    [1.240, 1.44],
    [1.330, 1.30],
    [1.500, 1.20],
    [1.800, 1.15],
    [1.986, 1.22],
    [2.090, 1.37],
    [2.240, 1.54],
    [2.400, 1.87],
    [2.500, 2.54],
    [2.540, 3.20],
];

/// How broad the black stripe along that edge is.
const STRIPE: Line = &[
    [0.757, 0.05],
    [0.900, 0.08],
    [0.980, 0.14],
    [1.030, 0.18],
    [1.080, 0.21],
    [1.200, 0.17],
    [1.350, 0.14],
    [1.700, 0.10],
];

fn paint(s: Spot) -> Vec3 {
    let tone = 0.94 + 0.12 * s.own;
    match s.kind {
        UPPER_COVERT => {
            let rear = smooth(-0.93, -0.985, s.r);
            let scale = 0.80 + 0.45 * smooth(0.5, 0.95, s.u);
            (vec3(0.058, 0.064, 0.080) * scale * tone)
                .lerp(WHITE, 0.9 * rear * smooth(0.12, 0.3, s.q))
        }
        LINING => {
            let dark = smooth(0.74, 0.92, s.r + 0.30 * smooth(0.78, 1.0, s.q))
                .max(smooth(0.90, 0.99, s.q))
                .max(0.7 * smooth(-0.90, -0.97, s.r));
            WHITE.lerp(SLATE * 0.6, dark * (0.85 + 0.15 * s.own)) * tone
        }
        TAIL => BLACK.lerp(SLATE, 0.45 * s.u) * tone,
        THIGH => WHITE.lerp(SLATE, smooth(1.9, 2.5, s.r)) * tone,
        _ => {
            let jag = 0.004 * (s.own - 0.5);
            let far = s.q - level(HOOD, s.r) + jag;
            let hood = smooth(0.006, -0.006, far);
            // Silver at the neck, slate further down.
            let grey = SILVER.lerp(SLATE, smooth(0.80, 1.30, s.q) * 0.9);
            let mut back = fringe(grey, 0.16, s);
            let ear = within(EAR, vec2(s.q, s.r));
            let ear = ear.clamp(-0.05, 0.05);
            let gold = ORANGE.lerp(YELLOW, smooth(1.05, 0.35, s.r) * 0.75);
            // A black line runs round it.
            let line = smooth(0.034, 0.016, far) * smooth(1.0, 1.4, s.r);
            back = back.lerp(BLACK, line.max(smooth(-0.014, -0.004, ear)));
            back = back.lerp(gold, smooth(-0.002, 0.006, ear + jag));
            let edge = s.r - level(BACK, s.q) + 0.014 * (s.own - 0.5);
            let wide = level(STRIPE, s.q);
            back = back.lerp(BLACK, smooth(-wide - 0.06, -wide + 0.04, edge));
            // Orange at the throat runs out into yellow and white.
            let run = 0.6 * spots(vec2(s.q * 11.0, s.r * 6.0)) + 0.5 * s.own;
            let q = s.q + 0.05 * run;
            let bib = ORANGE
                .lerp(YELLOW, smooth(0.84, 0.98, q))
                .lerp(vec3(0.84, 0.78, 0.42), smooth(0.97, 1.08, q))
                .lerp(WHITE, smooth(1.06, 1.25, q));
            let c = bib.lerp(back, smooth(0.014, -0.014, edge));
            c.lerp(BLACK * (1.0 + 0.6 * s.u), hood) * tone
        }
    }
}

/// The plate of its lower bill, orange as a fruit.
fn plate(q: Vec3) -> Vec3 {
    let wear = sheets(q);
    let gold = vec3(0.80, 0.400, 0.060).lerp(vec3(0.82, 0.235, 0.035), smooth(-46.0, -22.0, q.z));
    let c = gold * (1.0 + 0.05 * wear);
    let c = c.lerp(vec3(0.78, 0.30, 0.12), smooth(15.0, 36.0, q.z));
    let c = c.lerp(
        vec3(0.20, 0.12, 0.17),
        smooth(36.0, 44.0, q.z + 0.8 * q.y + wear),
    );
    c.lerp(BLACK * 1.8, smooth(43.0, 54.0, q.z + 0.8 * q.y + wear))
}

fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let wear = sheets(q);
    if upper {
        let black = vec3(0.030, 0.029, 0.031) * (1.0 + 0.40 * wear);
        let scuff = smooth(0.35, 0.75, clouds(vec2(q.z * 0.22, q.y * 1.0)));
        black.lerp(
            vec3(0.150, 0.150, 0.160),
            0.35 * scuff * smooth(0.3, 0.8, h),
        )
    } else {
        // Dark along the chin, which the feathers leave last.
        let chin = smooth(0.80, 0.97, h) * smooth(-14.0, 10.0, q.z);
        plate(q).lerp(BLACK, 0.9 * chin) * (1.0 - 0.55 * smooth(0.10, 0.0, h))
    }
}

/// The nostril lies hidden in a groove along the side.
const GROOVE: &[[f32; 2]] = &[
    [0.0, 9.0],
    [17.0, 7.9],
    [40.0, 7.2],
    [61.0, 7.0],
    [80.0, 4.2],
];

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let edge = 0.30 * smooth(0.10, 0.0, h) * smooth(92.0, 70.0, q.z) + 0.05 * sheets(q);
    if upper {
        edge + 0.75 * seam(q.y - level(GROOVE, q.z), 1.2) * smooth(84.0, 68.0, q.z)
    } else {
        edge
    }
}

fn skin(q: Vec3) -> (Vec3, f32) {
    let line = level(GAPE, q.z);
    let on = smooth(0.35, -0.35, q.y - line);
    let low = level(CHIN, q.z);
    let round = smooth(-0.1, 3.0, q.y - low) * smooth(-0.2, 1.8, line - q.y);
    let fold = spots(vec2(q.z * 0.8, q.y * 2.6));
    (
        (BLACK * (1.0 + 0.2 * fold)).lerp(plate(q), on),
        1.4 * on * round * smooth(-48.6, -46.0, q.z) * smooth(-6.0, -20.0, q.z)
            - 0.25 * seam(q.y - line, 0.5),
    )
}

const GAPE: &[[f32; 2]] = &[
    [-48.3, -19.5],
    [-45.7, -15.6],
    [-39.1, -10.0],
    [-30.4, -5.7],
    [-21.7, -2.8],
    [-8.7, -0.7],
    [0.0, 0.2],
];
const CHIN: &[[f32; 2]] = &[
    [-48.3, -20.0],
    [-46.7, -22.6],
    [-41.3, -24.3],
    [-32.6, -23.9],
    [-23.9, -22.2],
    [-15.2, -20.0],
    [0.0, -15.4],
];

fn bare(_: Spot, _: Vec3) -> f32 {
    -1.0
}

const LINE: &[[f32; 5]] = &[
    [-4.9, -32.7, 29.9, 23.8, 29.4],
    [-9.3, -47.5, 41.3, 32.8, 38.0],
    [-17.4, -64.9, 58.4, 40.7, 43.1],
    [-29.1, -80.2, 71.3, 45.3, 44.7],
    [-43.9, -92.5, 73.2, 51.7, 45.4],
    [-60.8, -101.6, 67.6, 63.3, 45.5],
    [-83.8, -108.8, 61.5, 88.3, 45.8],
    [-112.5, -112.1, 70.2, 97.9, 47.2],
    [-146.2, -111.2, 90.9, 110.8, 51.7],
    [-184.6, -108.8, 113.0, 123.2, 64.9],
    [-223.1, -110.4, 126.1, 134.6, 80.6],
    [-261.1, -116.4, 137.1, 143.2, 95.2],
    [-299.1, -123.1, 145.6, 149.0, 105.0],
    [-346.9, -129.3, 153.1, 154.1, 114.1],
    [-394.8, -134.1, 159.5, 157.4, 120.3],
    [-442.7, -138.9, 162.7, 159.3, 125.5],
    [-490.6, -144.0, 162.2, 159.7, 128.3],
    [-538.5, -149.3, 158.7, 159.6, 129.6],
    [-586.4, -154.5, 152.8, 158.7, 127.1],
    [-634.0, -161.6, 144.7, 158.4, 122.6],
    [-671.6, -170.0, 137.3, 161.6, 117.6],
    [-707.9, -183.0, 124.2, 154.7, 116.0],
    [-742.1, -200.7, 111.6, 113.9, 106.9],
    [-773.1, -223.4, 92.3, 78.4, 91.0],
    [-796.4, -247.9, 56.3, 57.3, 74.6],
    [-816.9, -274.6, 23.6, 40.7, 58.4],
    [-835.5, -302.7, 8.0, 30.7, 45.2],
    [-853.6, -331.2, 2.0, 21.7, 36.0],
];

static ARM: Arm = super::arm(378.0);

static BLADE: &[[f32; 4]] = &[
    [0.0, 34.7, -25.3, 13.0],
    [21.1, 31.6, -30.5, 11.7],
    [52.6, 30.5, -39.5, 9.9],
    [78.9, 31.6, -41.1, 8.6],
    [115.8, 33.7, -34.2, 7.8],
    [168.4, 33.7, -28.9, 6.5],
    [221.1, 31.1, -25.3, 5.3],
    [273.7, 24.7, -26.3, 4.4],
    [326.3, 12.6, -29.5, 3.3],
    [357.9, 1.1, -28.4, 2.4],
    [371.1, -5.3, -25.3, 2.0],
    [377.9, -11.6, -20.0, 1.0],
];
pub static KING: Kind = Kind {
    name: "king penguin",
    who: foreplay_eyes::AnimalEye::King,
    stand: Shape {
        line: LINE,
        marks: [215.0, 790.0, 925.0],
        bow: 0.0,
    },
    fly: Shape {
        line: LINE,
        marks: [215.0, 790.0, 925.0],
        bow: 0.0,
    },
    bill: Bill {
        ridge: &[
            [-12.0, 14.1],
            [-8.7, 13.7],
            [0.0, 13.5],
            [8.7, 13.3],
            [17.4, 13.0],
            [28.3, 13.0],
            [39.1, 13.3],
            [50.0, 13.7],
            [60.9, 13.9],
            [69.6, 13.3],
            [76.1, 11.5],
            [82.6, 8.7],
            [88.0, 5.4],
            [92.4, 2.2],
            [95.7, -0.4],
            [96.5, -1.7],
        ],
        mouth: &[
            [-12.0, -1.5],
            [-8.7, -1.0],
            [0.0, 0.0],
            [8.7, 0.9],
            [17.4, 1.4],
            [28.3, 2.2],
            [39.1, 3.0],
            [50.0, 3.7],
            [60.9, 4.0],
            [69.6, 3.9],
            [76.1, 3.3],
            [82.6, 2.3],
            [87.0, 1.3],
            [91.3, 0.1],
            [94.3, -1.0],
            [96.3, -1.7],
        ],
        lip: &[
            [-12.0, -1.7],
            [-8.7, -1.1],
            [0.0, -0.1],
            [8.7, 0.7],
            [17.4, 1.3],
            [28.3, 2.0],
            [39.1, 2.9],
            [50.0, 3.5],
            [60.9, 3.9],
            [69.6, 3.8],
            [76.1, 3.1],
            [81.5, 2.3],
            [85.9, 1.4],
            [89.1, 0.6],
            [91.7, -0.2],
            [93.9, -1.0],
        ],
        under: &[
            [-12.0, -19.1],
            [-8.7, -18.0],
            [0.0, -15.4],
            [8.7, -12.6],
            [17.4, -10.4],
            [28.3, -8.3],
            [39.1, -6.3],
            [50.0, -4.8],
            [60.9, -3.6],
            [69.6, -2.9],
            [76.1, -2.6],
            [81.5, -2.4],
            [85.9, -2.3],
            [89.1, -2.2],
            [91.7, -2.1],
            [93.9, -2.0],
        ],
        gape: &[
            [-48.3, -19.8],
            [-45.7, -15.7],
            [-39.1, -10.0],
            [-30.4, -5.7],
            [-21.7, -2.8],
            [-8.7, -0.7],
            [0.0, 0.2],
        ],
        bare: &[
            [12.0, 13.3],
            [14.1, 10.4],
            [13.0, 7.4],
            [8.7, 5.0],
            [4.3, 1.7],
            [-8.7, -0.7],
            [-21.7, -2.8],
            [-30.4, -5.7],
            [-39.1, -10.0],
            [-45.7, -15.7],
            [-48.3, -19.8],
            [-46.7, -22.6],
            [-41.3, -24.3],
            [-32.6, -23.9],
            [-23.9, -22.2],
            [-15.2, -20.0],
            [-8.7, -18.0],
            [0.0, -15.4],
            [12.0, -11.7],
        ],
        wide: &[
            [-14.0, 18.5],
            [0.0, 13.0],
            [14.0, 10.5],
            [30.0, 8.0],
            [60.0, 5.2],
            [82.0, 3.4],
            [92.0, 1.5],
            [97.0, 0.3],
        ],
        eye: vec2(-8.5, -76.7),
        root: &[[-99.0, -7.0], [99.0, -7.0]],
        jaw: 40.0,
        horn,
        cut,
        skin,
        clear: 0.22,
        wear: 1.0,
    },
    ball: 14.0,
    open: 6.5,
    iris: vec3(0.058, 0.031, 0.018),
    pupil: 0.13,
    fleck: (vec3(0.045, 0.024, 0.013), 0.5),
    lid: Lid {
        ring: vec3(0.022, 0.021, 0.022),
        bead: vec3(0.060, 0.058, 0.058),
        beads: 60.0,
        bold: 0.15,
        fat: 0.22,
        corners: [0.58, 0.60],
        shade: 0.035,
        almond: [0.0, 1.0],
    },
    plumes: &[
        [0.0, 4.2],
        [0.3, 5.8],
        [0.8, 10.0],
        [1.2, 21.0],
        [2.0, 26.0],
        [2.8, 23.0],
        [3.0, 22.0],
        [4.0, 20.0],
    ],
    slim: 0.145,
    bare,
    brow: 1.0,
    throat: 0.0,
    sleek: 0.0,
    crest: [0.0, 0.01, 0.0],
    shut: super::shut(378.0),
    arm: &ARM,
    reach: &[[0.0, 1.0], [1.0, 1.0]],
    hand: &[0.0],
    arms: (0, [0.0, 0.0]),
    fingers: 0.0,
    tail: Tail {
        pairs: 10,
        long: [82.0, 60.0],
        half: 5.0,
        fan: 0.2,
        rest: 0.0,
    },
    legs: Legs {
        hip: vec3(58.0, -735.0, -172.0),
        hock: vec3(51.0, -833.0, -180.0),
        foot: vec3(50.0, -873.7, -152.0),
        thick: 14.0,
        toe: 112.0,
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
            plate: vec3(0.052, 0.052, 0.056),
            grain: vec3(0.036, 0.036, 0.039),
            line: vec3(0.010, 0.010, 0.011),
            worn: vec3(0.130, 0.128, 0.125),
            web: vec3(0.036, 0.036, 0.039),
            vein: vec3(0.010, 0.010, 0.011),
            sole: vec3(0.045, 0.036, 0.034),
            joint: vec3(0.052, 0.052, 0.056),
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
        deep: 0.745,
        ..Face::PLAIN
    },
    fowl: None,
    flipper: Some(&Flipper {
        root: vec2(368.0, 1.0),
        line: BLADE,
        lean: 0.0,
        joints: [110.0, 235.0],
        plume: 11.0,
    }),
};
