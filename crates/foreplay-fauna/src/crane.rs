//! The greater sandhill crane. Bill, shank and wing are the means of 297
//! measured ones of both sexes (U.S. Geological Survey, Northern Prairie
//! Wildlife Research Center: Morphological measurements and subspecies of
//! midcontinent sandhill cranes, doi 10.5066/P9A5IXCM): 111 mm from the
//! feathers to the tip of the bill, a shank of 237, a wing of 471 from the
//! wrist. The outlines of head, neck and body, standing and in the air, are
//! read off photographs of wild ones that were given away (iNaturalist
//! 116459138, 421131078, 151358689). Guessed are the size of the ball of the
//! eye, the length of the tail and how wide the body is.

use crate::beak::{Bill, Lid, clouds, seam, sheets, slit, stubs, within};
use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    COVERT, Face, Hair, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH,
    Tail,
};
use crate::shape::spots;
use crate::webfoot::{Foot, Toe};
use crate::wing::{Arm, Manner};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_motion::animal::air;

const GREY: Vec3 = Vec3::new(0.330, 0.325, 0.325);
const PALE: Vec3 = Vec3::new(0.520, 0.510, 0.500);
const SLATE: Vec3 = Vec3::new(0.092, 0.088, 0.090);
/// Iron from the mud it paints itself with.
const RUST: Vec3 = Vec3::new(0.400, 0.190, 0.080);

static ARM: Arm = Arm {
    shoulder: vec3(56.0, 34.0, -430.0),
    front: &[
        [-50.0, 58.0],
        [44.0, 16.0],
        [165.0, 2.0],
        [330.0, -8.0],
        [463.0, -26.0],
        [551.0, -33.0],
        [634.0, -15.0],
    ],
    thick: &[
        [-50.0, 40.0],
        [99.0, 30.0],
        [242.0, 21.0],
        [463.0, 12.0],
        [634.0, 4.0],
    ],
    chord: 200.0,
    elbow: 226.0,
    wrist: 463.0,
    tips: 634.0,
    size: 0.85,
};

fn paint(s: Spot) -> Vec3 {
    let tone = 0.88 + 0.24 * s.own;
    let rim = smooth(0.72, 0.95, s.u);
    let edge = smooth(0.60, 0.95, s.v.abs()).max(rim);
    // Old feathers it has rubbed with mud keep the rust until they fall.
    let mud = smooth(0.86, 0.96, s.own) * smooth(-0.3, 0.3, spots(vec2(3.0 * s.u + 40.0 * s.own, 2.0 * s.v)));
    match s.kind {
        COVERT | UPPER_COVERT => {
            let c = (GREY * 0.90).lerp(PALE, 0.25 * edge);
            c.lerp(RUST, 0.60 * mud) * tone
        }
        TERTIAL => {
            let c = (GREY * 0.78).lerp(PALE, 0.35 * edge);
            c.lerp(SLATE * 1.6, 0.4 * smooth(0.70, 1.0, s.u)).lerp(RUST, 0.45 * mud) * tone
        }
        HAND_QUILL | QUILL | ARM_QUILL => {
            let hand = s.kind == HAND_QUILL;
            let far = if hand { smooth(1.0, 5.0, s.count as f32) } else { 0.0 };
            let end = smooth(0.90 - 0.55 * far, 1.0 - 0.45 * far, s.u);
            let own = if s.below { vec3(0.345, 0.262, 0.196) } else { GREY * 0.62 };
            // White shafts show from below.
            let shaft = if s.below { smooth(0.06, 0.02, s.v.abs()) } else { 0.0 };
            own.lerp(SLATE, (0.35 * far + end).min(1.0)).lerp(PALE, 0.7 * shaft) * tone
        }
        LINING => (GREY * vec3(1.18, 1.06, 0.94)).lerp(PALE, 0.35 * edge) * tone,
        TAIL => GREY.lerp(SLATE, 0.40 + 0.45 * smooth(0.5, 1.0, s.u)) * tone,
        THIGH => GREY.lerp(PALE, 0.25 + 0.3 * edge) * tone,
        kind => {
            // White cheeks and throat run out into the grey of the neck; on
            // breast and flanks every feather is dark with a pale hem.
            let odd = s.own - 0.5;
            let head = smooth(0.38, 0.24, s.q + 0.06 * odd);
            let face = head * smooth(0.95, 1.55, s.r + 0.3 * odd);
            let neck = smooth(1.05, 0.75, s.q + 0.1 * odd);
            let c = GREY.lerp(PALE, 0.10 * neck + 0.10 * s.own);
            // Only the last of it shows from under the next.
            let edge = smooth(0.84, 0.96, s.u + 0.05 * s.v * s.v);
            let scale = smooth(0.80, 1.15, s.q) * smooth(2.1, 1.7, s.q);
            let c = c * (1.0 - 0.34 * scale * (1.0 - edge));
            let c = c.lerp(PALE * 0.85, 0.45 * edge * scale);
            let c = c.lerp(vec3(0.62, 0.58, 0.52), 0.85 * face);
            // The back of its head is darker, right behind the red.
            let nape = head * smooth(0.9, 0.3, s.r);
            let c = c.lerp(SLATE * 1.6, 0.70 * nape);
            let mud = if kind == MANTLE { 0.7 * mud } else { 0.12 * mud * scale };
            c.lerp(RUST, mud) * tone
        }
    }
}

/// The naked crown: from the root of the bill over the eye to behind it.
const CROWN: &[[f32; 2]] = &[
    [6.0, 5.0],
    [2.0, 18.0],
    [-18.0, 32.0],
    [-30.0, 40.0],
    [-42.0, 40.0],
    [-51.0, 34.0],
    [-52.0, 16.5],
    [-45.0, 11.5],
    [-38.0, 9.6],
    [-36.0, 4.6],
    [-32.0, 1.6],
    [-19.0, 0.8],
    [-9.0, 0.0],
];

/// How far a place lies within the red.
fn red(q: Vec3) -> f32 {
    let side = vec2(q.z, q.y);
    within(CROWN, side) + 0.7 * clouds(side * 0.35)
}

/// Short black bristles stand all over the red skin.
fn hair(q: Vec3) -> Hair {
    let on = smooth(0.0, 2.0, red(q));
    Hair {
        many: 0.8 * on,
        long: 3.4 - 1.2 * smooth(-10.0, 0.0, q.z),
        way: vec2(-0.9, 0.45),
        stand: 0.30,
        colour: vec3(0.030, 0.014, 0.012),
    }
}

const HOLE: [[f32; 2]; 2] = [[37.0, 6.0], [25.5, 6.4]];

/// Horn grey, darker along the ridge and pale at the lower half's end.
fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let side = vec2(q.z, q.y);
    let cloud = clouds(side * 0.12);
    let grey = vec3(0.082, 0.064, 0.050) * (1.0 + 0.14 * cloud + 0.10 * sheets(q));
    let straw = vec3(0.330, 0.245, 0.160) * (1.0 + 0.10 * cloud);
    let dark = vec3(0.050, 0.044, 0.040);
    let c = if upper {
        let c = grey.lerp(dark, 0.70 * smooth(0.35, 0.95, h));
        c * (1.0 - 0.93 * slit(q, HOLE[0], HOLE[1], [2.0, 2.8]))
    } else {
        grey.lerp(straw, smooth(36.0, 56.0, q.z) * smooth(0.95, 0.60, h))
    };
    // Mud dries on it.
    let dirt = smooth(0.15, 0.60, clouds(side * 0.3 + 7.0));
    let c = c.lerp(vec3(0.240, 0.190, 0.140), 0.35 * dirt);
    c.lerp(dark, 0.7 * smooth(94.0, 106.0, q.z)) * (1.0 - 0.45 * smooth(0.08, 0.0, h))
}

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let edge = 0.35 * smooth(0.10, 0.0, h) * smooth(104.0, 90.0, q.z) + 0.04 * sheets(q);
    if upper {
        // The nostril lies in a long furrow.
        let furrow = seam(q.y - 6.2, 2.2) * smooth(62.0, 40.0, q.z) * smooth(4.0, 16.0, q.z);
        edge + 0.7 * furrow + 2.4 * slit(q, HOLE[0], HOLE[1], [2.0, 2.8])
    } else {
        edge + 0.3 * seam(q.y + 3.2, 1.0) * smooth(60.0, 34.0, q.z)
    }
}

/// Red skin in small warts.
fn skin(q: Vec3) -> (Vec3, f32) {
    let side = vec2(q.z, q.y);
    let warts = stubs(side + 0.3 * q.x, 1.25);
    let cloud = clouds(side * 0.22);
    let c = vec3(0.190, 0.012, 0.010) * (1.0 + 0.20 * cloud);
    // Dark towards the bill and the corner of the mouth.
    let dim = smooth(-9.0, 1.0, q.z).max(0.8 * smooth(4.0, 0.5, q.y));
    let c = c.lerp(vec3(0.095, 0.045, 0.036), 0.75 * dim);
    (c * (0.80 + 0.35 * warts), 0.35 * warts + 0.05 * cloud)
}

pub static SANDHILL: Kind = Kind {
    name: "sandhill crane",
    who: foreplay_eyes::AnimalEye::Crane,
    stand: Shape {
        line: &[
            [2.6, -9.2, 22.8, 15.2, 14.5],
            [3.7, -16.7, 30.1, 16.2, 17.8],
            [4.1, -25.2, 35.2, 15.5, 19.4],
            [2.7, -34.6, 38.4, 15.5, 20.0],
            [-1.3, -44.0, 37.4, 15.0, 19.8],
            [-9.2, -54.1, 30.2, 15.0, 19.3],
            [-21.6, -62.2, 22.1, 15.6, 19.0],
            [-34.2, -65.1, 16.6, 15.9, 18.6],
            [-47.4, -64.2, 15.1, 15.5, 18.2],
            [-61.8, -61.2, 14.0, 14.3, 18.0],
            [-78.5, -57.6, 14.0, 13.6, 17.8],
            [-98.2, -50.6, 16.4, 11.9, 18.2],
            [-121.5, -49.5, 19.3, 19.3, 19.5],
            [-158.2, -47.0, 23.4, 23.4, 24.0],
            [-211.7, -52.0, 31.5, 31.5, 32.0],
            [-257.7, -67.8, 51.7, 51.7, 46.0],
            [-301.3, -92.0, 78.0, 78.0, 62.0],
            [-344.0, -127.0, 104.0, 104.0, 76.0],
            [-377.0, -172.0, 119.0, 119.0, 84.0],
            [-404.0, -221.0, 124.0, 124.0, 84.0],
            [-426.0, -271.0, 114.0, 114.0, 76.0],
            [-443.0, -317.0, 90.0, 90.0, 62.0],
            [-470.0, -352.0, 72.0, 52.0, 52.0],
            [-503.0, -377.0, 55.0, 27.0, 44.0],
            [-541.0, -392.0, 40.0, 21.0, 38.0],
            [-580.0, -402.0, 27.0, 12.0, 33.0],
            [-614.0, -408.0, 12.0, 6.0, 28.0],
        ],
        marks: [262.0, 655.0, 690.0],
        bow: 0.325,
    },
    fly: Shape {
        line: &[
            [8.6, -16.4, 27.0, 27.0, 17.4],
            [12.3, -34.5, 30.0, 30.0, 19.5],
            [11.5, -60.0, 28.0, 28.0, 19.8],
            [6.0, -90.0, 24.0, 24.0, 19.2],
            [-1.0, -125.0, 20.0, 20.0, 18.6],
            [-7.0, -170.9, 18.4, 18.4, 18.5],
            [-12.0, -234.5, 21.4, 21.4, 20.5],
            [-13.0, -289.1, 34.0, 34.0, 30.0],
            [-11.0, -352.7, 57.0, 57.0, 46.0],
            [-12.0, -416.4, 79.0, 79.0, 64.0],
            [-18.6, -489.1, 95.0, 95.0, 78.0],
            [-28.2, -561.8, 97.0, 97.0, 83.0],
            [-42.0, -625.5, 84.0, 84.0, 78.0],
            [-62.0, -689.1, 58.6, 58.6, 64.0],
            [-76.0, -743.6, 37.7, 37.7, 48.0],
            [-83.0, -798.2, 22.0, 22.0, 40.0],
            [-86.0, -839.1, 12.0, 12.0, 44.0],
            [-92.0, -930.0, 4.0, 4.0, 74.0],
            [-98.0, -1020.0, 3.0, 3.0, 96.0],
        ],
        marks: [262.0, 740.0, 790.0],
        bow: 0.30,
    },
    bill: Bill {
        ridge: &[
            [-4.5, 17.0],
            [-1.0, 15.7],
            [8.6, 14.7],
            [19.9, 13.5],
            [31.4, 12.1],
            [42.7, 10.6],
            [54.3, 9.1],
            [65.7, 7.8],
            [76.8, 6.7],
            [88.1, 5.3],
            [98.0, 3.4],
            [104.0, 1.6],
            [107.5, -0.2],
        ],
        mouth: &[
            [-10.5, -0.4],
            [-4.9, -0.1],
            [2.3, 0.4],
            [13.4, 0.6],
            [24.2, 0.8],
            [45.8, 1.3],
            [67.4, 1.5],
            [89.9, 0.8],
            [100.7, 0.2],
            [107.4, -0.3],
        ],
        lip: &[
            [-10.5, -0.7],
            [-4.9, -0.4],
            [2.3, 0.1],
            [13.4, 0.3],
            [24.2, 0.5],
            [45.8, 1.0],
            [67.4, 1.2],
            [89.9, 0.5],
            [100.0, -0.1],
            [106.4, -0.6],
        ],
        under: &[
            [-10.5, -14.0],
            [-1.7, -11.8],
            [5.9, -9.6],
            [16.0, -8.0],
            [26.9, -7.0],
            [48.0, -5.2],
            [69.5, -4.0],
            [90.9, -2.7],
            [101.5, -1.8],
            [106.0, -1.0],
        ],
        gape: &[[-9.0, -0.6], [-4.9, -0.3], [0.0, 0.1]],
        bare: &[
            [-2.0, 16.4],
            [0.5, 11.0],
            [-1.0, 5.0],
            [-6.0, 1.0],
            [-9.0, 0.0],
            [-9.0, -1.2],
            [-3.0, -1.6],
            [4.0, -4.0],
            [7.0, -9.4],
        ],
        root: &[
            [-9.0, 6.0],
            [-1.0, 0.0],
            [6.0, 0.5],
            [16.0, -1.0],
        ],
        wide: &[
            [-10.7, 11.5],
            [0.0, 8.0],
            [14.0, 6.2],
            [30.0, 5.2],
            [60.0, 4.0],
            [90.0, 2.8],
            [107.5, 1.2],
        ],
        eye: vec2(11.5, -31.4),
        jaw: 14.0,
        horn,
        cut,
        skin,
        clear: 0.06,
        wear: 0.35,
    },
    ball: 10.0,
    open: 5.9,
    iris: vec3(0.620, 0.115, 0.010),
    pupil: 0.42,
    fleck: (vec3(0.300, 0.060, 0.010), 0.30),
    lid: Lid {
        ring: vec3(0.100, 0.040, 0.032),
        bead: vec3(0.150, 0.060, 0.045),
        beads: 56.0,
        bold: 0.15,
        fat: 0.12,
        corners: [0.22, 0.12],
        shade: 0.14,
        almond: [0.0, 1.0],
    },
    plumes: &[
        [0.0, 4.5],
        [0.15, 7.0],
        [0.4, 12.0],
        [0.8, 19.0],
        [1.2, 30.0],
        [2.0, 42.0],
        [3.0, 52.0],
        [4.0, 58.0],
    ],
    slim: 0.42,
    bare: |_, q| red(q),
    brow: 0.55,
    throat: 0.30,
    sleek: 0.70,
    crest: [0.72, 0.0, 0.0],
    shut: Shut {
        bend: 430.0,
        long: 430.0,
        top: &[[0.0, 0.60], [0.10, 0.34], [0.55, 0.20], [1.0, 0.24]],
        low: &[
            [0.0, 1.55],
            [0.15, 1.80],
            [0.35, 1.90],
            [0.7, 1.85],
            [1.0, 1.75],
        ],
        hand: 300.0,
        arm: 330.0,
        lance: 0.0,
        small: 0.75,
        droop: 1.0,
    },
    arm: &ARM,
    reach: &[
        [-50.0, 200.0],
        [226.0, 186.0],
        [463.0, 160.0],
        [562.0, 118.0],
        [634.0, 85.0],
    ],
    hand: &[
        275.0, 287.0, 310.0, 337.0, 368.0, 395.0, 414.0, 414.0, 387.0, 324.0,
    ],
    arms: (18, [262.0, 250.0]),
    fingers: 0.80,
    tail: Tail {
        pairs: 6,
        long: [185.0, 172.0],
        half: 27.0,
        fan: 0.20,
        rest: 0.16,
    },
    legs: Legs {
        hip: vec3(30.0, -470.0, -232.0),
        hock: vec3(40.0, -688.0, -250.0),
        foot: vec3(40.0, -923.0, -222.0),
        thick: 6.6,
        toe: 82.0,
        make: &Foot {
            toes: &[
                Toe {
                    turn: -2.75,
                    long: 0.28,
                    fat: 0.80,
                    bones: &[0.62, 0.38],
                    web: 0.0,
                },
                Toe {
                    turn: -0.55,
                    long: 0.78,
                    fat: 0.96,
                    bones: &[0.40, 0.33, 0.27],
                    web: 0.0,
                },
                Toe {
                    turn: 0.0,
                    long: 1.0,
                    fat: 1.0,
                    bones: &[0.36, 0.27, 0.20, 0.17],
                    web: 0.0,
                },
                Toe {
                    turn: 0.58,
                    long: 0.80,
                    fat: 0.92,
                    bones: &[0.32, 0.22, 0.20, 0.26],
                    web: 0.0,
                },
            ],
            middle: 2,
            free: 0.0,
            cut: 0.0,
            plates: true,
            deep: 1.05,
            claw: 1.9,
            comb: false,
            grip: 0.15,
            plate: vec3(0.060, 0.056, 0.056),
            grain: vec3(0.050, 0.046, 0.046),
            line: vec3(0.150, 0.138, 0.130),
            worn: vec3(0.170, 0.158, 0.148),
            web: vec3(0.060, 0.056, 0.056),
            vein: vec3(0.050, 0.046, 0.046),
            sole: vec3(0.120, 0.105, 0.095),
            joint: vec3(0.045, 0.042, 0.042),
            horn: [vec3(0.050, 0.046, 0.044), vec3(0.016, 0.015, 0.015)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 830.0,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 14.0,
        way: &air::SANDHILL,
        span: 2.02,
        tip: [0.165, 0.216],
        busy: false,
        waves: 0.0,
        bow: 0.0,
        gaze: 0.8,
    },
    hunt: Hunt::Snatch,
    draft: 0.0,
    face: Face {
        deep: 0.84,
        hair: Some(hair),
        through: |q| slit(q, HOLE[0], HOLE[1], [1.7, 2.4]) - 0.5,
        closed: Some(|q, r| if q < 0.72 + 0.10 * (13.0 * r).sin() * (5.0 * r).cos() { crate::fowl::silk(q, r) } else { None }),
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};
