//! The greylag goose, the wild one all farm geese come from. Bill, shank and
//! wing are the means of nine measured ones (AVONET): 61 mm of bill, a shank of
//! 76, a wing of 436, 3.3 kg. The outline is read off a photograph from the side
//! (iNaturalist 151742738). Guessed are how wide it is and its eyeball.

use crate::beak::{Bill, Lid, clouds, seam, sheets, slit, stubs};
use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    COVERT, Face, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH, Tail,
};
use crate::webfoot::{Foot, Toe};
use crate::wing::{Arm, Manner};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_motion::animal::air;

const GREY: Vec3 = Vec3::new(0.205, 0.168, 0.135);
const DARK: Vec3 = Vec3::new(0.088, 0.070, 0.056);
const PALE: Vec3 = Vec3::new(0.520, 0.470, 0.400);
const WHITE: Vec3 = Vec3::new(0.760, 0.750, 0.720);

fn paint(s: Spot) -> Vec3 {
    let tone = 0.90 + 0.20 * s.own;
    let odd = s.own - 0.5;
    let hem = smooth(0.80, 0.93, s.u + 0.10 * s.v * s.v + 0.03 * odd);
    match s.kind {
        COVERT | TERTIAL => {
            let rim = smooth(0.90, 0.95, s.u + 0.08 * s.v * s.v + 0.02 * odd);
            DARK.lerp(GREY, 0.25).lerp(PALE, 0.90 * rim) * tone
        }
        UPPER_COVERT => vec3(0.330, 0.330, 0.330).lerp(PALE, 0.4 * hem) * tone,
        HAND_QUILL | QUILL | ARM_QUILL => {
            let shaft = smooth(0.05, 0.02, s.v.abs());
            DARK.lerp(vec3(0.30, 0.30, 0.30), 0.45 * smooth(0.6, 0.1, s.u)).lerp(WHITE, 0.8 * shaft) * tone
        }
        LINING => vec3(0.36, 0.355, 0.35) * tone,
        TAIL => DARK.lerp(GREY, 0.4).lerp(WHITE, smooth(0.70, 0.84, s.u + 0.30 * s.v.abs())) * tone,
        THIGH => WHITE * tone,
        kind => {
            let head = vec3(0.112, 0.082, 0.062);
            let neck = smooth(0.70, 1.05, s.q + 0.08 * odd);
            let breast = GREY.lerp(PALE, 0.10 + 0.45 * hem);
            let back = DARK.lerp(GREY, 0.4).lerp(PALE, 0.85 * hem);
            // Pale bars over the dark flanks.
            let flank = DARK.lerp(GREY, 0.35).lerp(PALE, 0.90 * smooth(0.80, 0.88, s.u + 0.06 * s.v * s.v));
            let c = head.lerp(breast, neck);
            let c = c.lerp(flank, smooth(1.15, 1.35, s.q + 0.1 * odd) * smooth(1.25, 1.55, s.r) * smooth(2.6, 2.2, s.r + 0.3 * odd));
            let c = if kind == MANTLE { c.lerp(back, smooth(0.95, 1.1, s.q)) } else { c };
            let rear = smooth(1.62, 1.78, s.q + 0.10 * odd + 0.10 * (s.r - 2.0)) * smooth(1.0, 1.4, s.r);
            c.lerp(WHITE, rear.max(smooth(2.1, 2.3, s.q))) * tone
        }
    }
}

const HOLE: [[f32; 2]; 2] = [[34.0, 9.0], [25.0, 10.0]];

fn naked(_: Vec3) -> f32 {
    -1.0
}

/// Orange pink, with a pale nail.
fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let cloud = clouds(vec2(q.z, q.y) * 0.15);
    let c = vec3(0.640, 0.225, 0.080) * (1.0 + 0.10 * cloud + 0.05 * sheets(q));
    let c = c.lerp(vec3(0.640, 0.330, 0.250), 0.6 * smooth(30.0, 46.0, q.z) + 0.2 * h);
    let c = c.lerp(vec3(0.680, 0.600, 0.500), smooth(50.0, 53.0, q.z));
    if upper { c * (1.0 - 0.90 * slit(q, HOLE[0], HOLE[1], [1.8, 2.8])) } else { c * 0.9 }
}

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let edge = 0.25 * smooth(0.10, 0.0, h) + 0.03 * sheets(q);
    if upper { edge + 1.2 * slit(q, HOLE[0], HOLE[1], [1.2, 2.0]) } else { edge + 0.12 * seam(q.y + 0.6, 0.6) }
}

fn skin(q: Vec3) -> (Vec3, f32) {
    let grain = stubs(vec2(q.z, q.y) + 0.3 * q.x, 0.8);
    (vec3(0.520, 0.180, 0.060), 0.10 * grain)
}

static ARM: Arm = Arm {
    shoulder: vec3(74.0, -270.0, -270.0),
    front: &[[-42.5, 53.3], [68.0, 20.5], [170.0, 1.0], [350.0, -6.1], [415.0, -12.3], [480.0, -8.2]],
    thick: &[[-42.5, 34.9], [68.0, 26.7], [170.0, 19.5], [350.0, 11.3], [480.0, 4.1]],
    chord: 205.0,
    elbow: 170.0,
    wrist: 350.0,
    tips: 480.0,
    size: 1.05,
};

pub static GREYLAG: Kind = Kind {
    name: "greylag goose",
    who: foreplay_eyes::AnimalEye::Goose,
    stand: Shape {
        line: &[
            [2.2, -33.5, 66.5, 27.4, 22.0],
            [-0.3, -78.9, 62.1, 31.1, 26.8],
            [-30.5, -114.6, 27.4, 49.3, 23.7],
            [-92.4, -136.9, 13.1, 52.6, 23.7],
            [-150.4, -127.8, 23.1, 43.9, 25.9],
            [-199.1, -100.6, 45.5, 25.8, 32.0],
            [-244.6, -92.7, 56.3, 37.0, 44.2],
            [-293.2, -106.2, 79.6, 81.4, 69.6],
            [-336.0, -135.8, 111.4, 123.7, 92.7],
            [-375.0, -179.6, 141.3, 143.3, 104.8],
            [-406.1, -227.9, 152.2, 150.9, 108.5],
            [-428.0, -266.6, 157.5, 149.4, 107.8],
            [-450.0, -317.1, 146.1, 146.1, 104.0],
            [-474.3, -402.9, 125.1, 125.1, 88.0],
            [-483.6, -474.3, 95.8, 95.8, 64.0],
            [-482.9, -538.6, 60.4, 60.4, 42.0],
            [-485.7, -592.1, 36.2, 36.2, 30.0],
            [-488.9, -604.7, 29.0, 29.0, 30.8],
            [-493.4, -622.9, 14.5, 14.5, 32.0],
            [-499.7, -648.1, 7.2, 7.2, 33.6],
            [-507.4, -678.9, 5.4, 5.4, 35.6],
        ],
        marks: [362.4, 813.2, 931.1],
        bow: 0.1,
    },
    fly: Shape {
        line: &[
            [2.2, -33.5, 66.5, 27.4, 22.0],
            [-0.3, -78.9, 62.1, 31.1, 26.8],
            [-30.5, -114.6, 27.4, 49.3, 23.7],
            [-92.1, -137.7, 13.1, 52.6, 23.7],
            [-149.8, -148.4, 23.1, 43.9, 25.9],
            [-198.6, -175.4, 45.5, 25.8, 32.0],
            [-218.4, -217.2, 56.3, 37.0, 44.2],
            [-224.0, -267.3, 79.6, 81.4, 69.6],
            [-226.6, -319.3, 111.4, 123.7, 92.7],
            [-229.6, -377.9, 141.3, 143.3, 104.8],
            [-232.4, -435.2, 152.2, 150.9, 108.5],
            [-234.7, -479.6, 157.5, 149.4, 107.8],
            [-237.4, -534.7, 146.1, 146.1, 104.0],
            [-241.9, -623.7, 125.1, 125.1, 88.0],
            [-245.5, -695.6, 95.8, 95.8, 64.0],
            [-248.7, -759.9, 60.4, 60.4, 42.0],
            [-251.4, -813.4, 36.2, 36.2, 30.0],
            [-252.0, -826.3, 29.0, 29.0, 43.1],
            [-252.9, -845.1, 14.5, 14.5, 44.8],
            [-254.2, -871.0, 7.2, 7.2, 47.0],
            [-255.8, -902.7, 5.4, 5.4, 49.8],
        ],
        marks: [362.4, 813.2, 931.1],
        bow: 0.1,
    },
    bill: Bill {
        ridge: &[[-7.7, 48.0], [7.5, 39.5], [19.6, 33.6], [33.3, 26.3], [45.5, 18.9], [54.6, 14.1], [59.3, 10.3]],
        mouth: &[[-5.7, -0.6], [0.0, 0.0], [14.1, 2.1], [31.1, 4.6], [46.6, 7.5], [59.3, 9.5]],
        lip: &[[-5.7, -0.9], [0.0, -0.3], [14.1, 1.8], [31.1, 4.3], [46.6, 7.2], [57.8, 9.1]],
        under: &[[-6.8, -17.9], [1.4, -14.2], [15.2, -8.5], [31.8, -1.8], [46.9, 4.7], [58.1, 8.1]],
        gape: &[[-3.0, 0.0], [0.0, 0.0], [5.0, 0.2]],
        bare: &[[1.3, 44.6], [-5.4, 39.7], [-1.1, 25.7], [-1.1, 11.4], [-4.3, -0.4], [-0.9, -5.8], [12.4, -8.8]],
        root: &[[-3.0, 5.0], [4.0, 2.0], [10.0, 1.0], [18.0, 0.0]],
        wide: &[[-6.0, 17.0], [6.0, 14.5], [20.0, 12.5], [40.0, 10.5], [52.0, 9.0], [58.0, 5.0], [61.0, 2.0]],
        eye: vec2(37.2, -29.6),
        jaw: 14.0,
        horn,
        cut,
        skin,
        clear: 0.06,
        wear: 0.30,
    },
    ball: 9.0,
    open: 5.6,
    iris: vec3(0.060, 0.028, 0.012),
    pupil: 0.45,
    fleck: (vec3(0.060, 0.028, 0.012), 0.2),
    lid: Lid {
        ring: vec3(0.520, 0.170, 0.045),
        bead: vec3(0.520, 0.170, 0.045),
        beads: 50.0,
        bold: 0.12,
        fat: 0.12,
        corners: [0.22, 0.12],
        shade: 0.14,
    },
    plumes: &[[0.0, 4.5], [0.1, 8.0], [0.4, 14.0], [0.8, 22.0], [1.2, 38.0], [2.0, 54.0], [3.0, 64.0], [4.0, 70.0]],
    slim: 0.46,
    bare: |_, q| naked(q),
    brow: 0.4,
    throat: 0.0,
    sleek: 0.7,
    crest: [0.72, 0.0, 0.0],
    shut: Shut {
        bend: 395.0,
        long: 420.0,
        top: &[[0.00, 1.00], [0.15, 0.66], [0.50, 0.40], [1.00, 0.40]],
        low: &[[0.00, 1.45], [0.20, 1.75], [0.60, 1.70], [1.00, 1.35]],
        hand: 330.0,
        arm: 265.0,
        lance: 0.0,
        small: 1.0,
        droop: 0.2,
    },
    arm: &ARM,
    reach: &[[-42.5, 188.6], [170.0, 172.2], [350.0, 147.6], [415.0, 110.7], [480.0, 82.0]],
    hand: &[252.0, 266.0, 283.5, 304.5, 325.5, 343.0, 350.0, 350.0, 332.5, 294.0],
    arms: (18, [257.0, 226.8]),
    fingers: 0.1,
    tail: Tail { pairs: 9, long: [140.0, 125.0], half: 21.0, fan: 0.4, rest: 0.25 },
    legs: Legs {
        hip: vec3(52.0, -437.1, -288.6),
        hock: vec3(56.0, -608.6, -295.7),
        foot: vec3(56.0, -682.9, -274.3),
        thick: 6.0,
        toe: 88.0,
        make: &Foot {
            toes: &[Toe { turn: -2.85, long: 0.24, fat: 0.7, bones: &[0.62, 0.38], web: 0.0 }, Toe { turn: -0.5, long: 0.8, fat: 0.92, bones: &[0.55, 0.45], web: 1.0 }, Toe { turn: -0.04, long: 1.0, fat: 1.0, bones: &[0.42, 0.33, 0.25], web: 0.96 }, Toe { turn: 0.42, long: 0.95, fat: 0.96, bones: &[0.34, 0.25, 0.21, 0.20], web: 1.0 }],
            middle: 2,
            free: 0.1,
            cut: 0.1,
            plates: true,
            deep: 1.08,
            claw: 2.6,
            comb: false,
            grip: 0.10,
            plate: vec3(0.620, 0.260, 0.170),
            grain: vec3(0.496, 0.208, 0.136),
            line: vec3(0.837, 0.351, 0.230),
            worn: vec3(0.868, 0.364, 0.238),
            web: vec3(0.527, 0.221, 0.145),
            vein: vec3(0.434, 0.182, 0.119),
            sole: vec3(0.558, 0.234, 0.153),
            joint: vec3(0.465, 0.195, 0.128),
            horn: [vec3(0.050, 0.046, 0.044), vec3(0.016, 0.015, 0.015)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 884.8,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 17.0,
        way: &air::GREYLAG,
        span: 1.65,
        tip: [0.08, 0.16],
        busy: false,
        waves: 0.0,
        bow: 0.0,
        gaze: 0.8,
    },
    hunt: Hunt::Snatch,
    draft: 0.4,
    face: Face {
        deep: 0.8,
        hackle: 0.55,
        sheen: 0.0,
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};
