//! The white-backed vulture of the African savanna: a slate face in fine folds,
//! grey white down over crown and nape, tufts of it on a dark neck, a pale ruff
//! and a coat like sand. The head is measured on one photograph from the side
//! (iNaturalist, only looked at), its scale from a head of 150 mm. Span, wing
//! area and weight are those Pennycuick measured (1971); the lengths of its
//! feathers are the turkey vulture's, drawn out to that span, which is a guess.

use crate::beak::{Bill, Lid, clouds, seam, sheets, slit};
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

const DARK: Vec3 = Vec3::new(0.034, 0.024, 0.017);
const BROWN: Vec3 = Vec3::new(0.165, 0.105, 0.064);
const SAND: Vec3 = Vec3::new(0.520, 0.375, 0.250);
const CREAM: Vec3 = Vec3::new(0.690, 0.590, 0.460);
const DOWN: Vec3 = Vec3::new(0.560, 0.535, 0.500);

static ARM: Arm = Arm {
    shoulder: vec3(66.0, 12.0, -168.0),
    front: &[
        [-49.0, 64.5],
        [43.9, 18.1],
        [161.2, 7.7],
        [322.5, 2.6],
        [454.1, -18.1],
        [541.8, -31.0],
        [621.8, -15.5],
    ],
    thick: &[
        [-49.0, 43.9],
        [96.8, 32.2],
        [238.7, 21.9],
        [454.1, 12.9],
        [621.8, 4.5],
    ],
    chord: 225.8,
    elbow: 221.9,
    wrist: 454.1,
    tips: 621.8,
    size: 1.05,
};

fn paint(s: Spot) -> Vec3 {
    let tone = 0.82 + 0.36 * s.own;
    let old = smooth(0.30, 0.85, s.own);
    let edge = smooth(0.45, 0.95, s.v.abs()).max(smooth(0.70, 0.98, s.u));
    // The shaft of each is darker.
    let shaft = smooth(0.10, 0.02, s.v.abs());
    match s.kind {
        COVERT | UPPER_COVERT => {
            let c = BROWN.lerp(SAND, 0.35 + 0.55 * old);
            c.lerp(CREAM, 0.65 * edge).lerp(BROWN, 0.35 * shaft) * tone
        }
        TERTIAL => DARK.lerp(BROWN, 0.75).lerp(SAND, 0.70 * edge) * tone,
        ARM_QUILL | HAND_QUILL | QUILL => {
            if s.below {
                vec3(0.075, 0.064, 0.055) * tone
            } else {
                DARK.lerp(BROWN, 0.30 * edge + 0.25 * old) * tone
            }
        }
        // White under the front of the wing, as on its back.
        LINING => CREAM.lerp(vec3(0.74, 0.70, 0.63), old) * tone,
        TAIL => DARK * (0.9 + 0.5 * s.own),
        THIGH => CREAM.lerp(SAND, 0.4 * old) * tone,
        kind => {
            if s.q < 0.86 {
                return DOWN * (0.78 + 0.40 * s.own);
            }
            let ruff = smooth(1.20, 0.95, s.q);
            // White low on the back, where only a flying one shows it.
            let c = if kind == MANTLE {
                BROWN.lerp(SAND, 0.40 + 0.50 * old).lerp(CREAM, 0.60 * edge)
            } else {
                SAND.lerp(CREAM, 0.35 + 0.65 * edge)
                    .lerp(BROWN, 0.30 * shaft)
            };
            let white =
                ruff.max(smooth(1.55, 1.80, s.q) * smooth(2.6, 2.3, s.q) * smooth(0.9, 0.5, s.r));
            c.lerp(vec3(0.700, 0.650, 0.565), 0.80 * white) * tone
        }
    }
}

/// Dark skin between the tufts of down on its neck: more at the throat, none
/// on the nape.
fn thin(s: Spot, q: Vec3) -> f32 {
    if !(0.05..0.90).contains(&s.q) {
        return -1.0;
    }
    let tufts =
        0.7 * clouds(vec2(q.z + 0.8 * q.x, q.y) * 0.20) + 0.8 * spots(vec2(q.z + q.x, q.y) * 0.60);
    let front = smooth(0.6, 1.6, s.r);
    let ends = smooth(0.90, 0.80, s.q);
    (tufts - 0.42 + 0.60 * front * ends).max(-0.9)
}

const EYE: [f32; 2] = [-37.4, 22.0];
/// Its nostril is a slanting slit.
const HOLE: [[f32; 2]; 2] = [[4.4, 15.4], [-2.8, 9.6]];

/// Black horn with a shine, the cere a little greyer, a pale seam between them.
fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let wear = sheets(q);
    let c = vec3(0.024, 0.023, 0.025) * (1.0 + 0.25 * wear);
    let cere = smooth(1.0, -1.0, seam_way(q));
    let c = if upper {
        c.lerp(vec3(0.036, 0.035, 0.039), cere)
    } else {
        c
    };
    let c = if upper {
        let line = seam(seam_way(q) - 0.8, 1.5).max(0.6 * seam(seam_way(q) - 3.6, 0.6));
        c.lerp(vec3(0.200, 0.185, 0.175), 0.75 * line)
    } else {
        c
    };
    let c = c.lerp(Vec3::splat(0.004), slit(q, HOLE[0], HOLE[1], [1.1, 1.5]));
    c * (1.0 - 0.45 * smooth(0.10, 0.0, h))
}

/// How far ahead of the seam between cere and horn a place is.
fn seam_way(q: Vec3) -> f32 {
    q.z - (-0.5 + 0.62 * (q.y - 5.0).max(0.0))
}

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let way = seam_way(q);
    let hole = slit(q, HOLE[0], HOLE[1], [1.1, 1.5]);
    let step = if upper {
        0.50 * seam(way, 1.0) + 1.6 * hole
    } else {
        0.0
    };
    0.20 * smooth(0.10, 0.0, h) + 0.010 * sheets(q) + step
}

/// Short grey down, thick on the crown, thinner to the eye, none on the lids.
fn hair(q: Vec3) -> Hair {
    let side = vec2(q.z, q.y);
    let far = side.distance(vec2(EYE[0], EYE[1]));
    let patch = clouds(side * 0.22);
    let crown = smooth(26.0, 42.0, q.y + 3.0 * patch - 0.10 * (q.z + 40.0));
    let lores = smooth(-26.0, -14.0, q.z) * smooth(4.0, 9.0, q.y) * smooth(-6.0, -10.0, q.z);
    let back = smooth(-56.0, -80.0, q.z + 3.0 * patch);
    let throat = smooth(-14.0, -22.0, q.y);
    let much = crown.max(back).max(0.35 * throat) * smooth(9.0, 14.0, far);
    Hair {
        many: 3.2 * much + 0.9 * lores + 0.10,
        long: 1.6 + 3.4 * much,
        way: vec2(-1.0, 0.10 - 0.8 * back),
        stand: 0.35 + 0.25 * much,
        colour: vec3(0.120, 0.112, 0.108).lerp(DOWN, much),
    }
}

/// Slate skin in fine wavy folds that ring the eye and run down the cheek.
fn skin(q: Vec3) -> (Vec3, f32) {
    let side = vec2(q.z, q.y);
    let eye = side - vec2(EYE[0], EYE[1]);
    let far = eye.length();
    let cloud = clouds(side * 0.13);
    let small = clouds(side * 0.55 + 4.0);
    let mut c = vec3(0.046, 0.043, 0.044) * (1.0 + 0.30 * cloud + 0.20 * small);
    // The bridge and the brow are smoother and greyer.
    let smooth_ = smooth(24.0, 32.0, q.y - 0.10 * (q.z + 40.0))
        .max(smooth(-24.0, -12.0, q.z) * smooth(0.0, 6.0, q.y));
    // Folds stand upright behind the eye and lean back to the throat below it.
    let lean = 0.16 + 0.75 * smooth(6.0, -14.0, q.y);
    let dir = vec2(1.0, lean).normalize();
    let across = dir.dot(side) + 1.3 * clouds(side * 0.10 + 7.0) + 0.35 * clouds(side * 0.40);
    let broad = 1.75 + 0.95 * smooth(4.0, -10.0, q.y);
    let t = ((across / broad).rem_euclid(1.0) - 0.5).abs() * 2.0;
    let fold = 1.0 - t.powf(2.6);
    let on = (1.0 - smooth_) * smooth(9.5, 14.0, far) * (0.55 + 0.45 * smooth(-0.6, 0.3, cloud));
    c *= 1.0 + on * (1.35 * fold - 0.80);
    let mut high = 0.62 * on * (fold - 0.6) + 0.05 * spots(side * 2.3);
    // Lids in rings, the lower one with a pale edge.
    let up = eye.y / far.max(0.1);
    let bent = far + 0.5 * clouds(side * 0.35);
    let rings = seam(bent - 9.6, 0.7).max(0.7 * seam(bent - 12.0, 0.7)) * smooth(0.55, -0.1, up);
    c *= 1.0 - 0.55 * rings;
    high -= 0.45 * rings;
    let pale = seam(bent - 8.2, 0.7) * smooth(0.25, -0.35, up);
    c = c.lerp(vec3(0.165, 0.155, 0.150), 0.65 * pale);
    // Dark under the brow and before the eye.
    let hood = seam(bent - 9.0, 3.4) * smooth(0.0, 0.5, up);
    c *= 1.0 - 0.60 * hood;
    let pit = smooth(13.0, 5.0, side.distance(vec2(-25.0, 19.0)));
    c *= 1.0 - 0.50 * pit;
    // Flat and sunk where the horn begins.
    let front = smooth(-17.0, -8.0, q.z);
    high = high * (1.0 - front) - 1.1 * front;
    (c, high)
}

pub static WHITE_BACKED: Kind = Kind {
    name: "white-backed vulture",
    who: foreplay_eyes::AnimalEye::Vulture,
    stand: Shape {
        line: &[
            [9.0, -38.0, 33.0, 28.0, 23.0],
            [6.0, -54.0, 40.0, 32.0, 27.0],
            [-3.0, -68.5, 43.0, 33.5, 30.0],
            [-23.0, -83.0, 45.0, 38.0, 32.0],
            [-60.0, -99.0, 48.0, 43.0, 36.0],
            [-100.0, -116.0, 62.0, 60.0, 50.0],
            [-140.0, -150.0, 96.0, 98.0, 80.0],
            [-185.0, -206.0, 128.0, 126.0, 108.0],
            [-236.0, -276.0, 132.0, 126.0, 114.0],
            [-288.0, -352.0, 112.0, 102.0, 102.0],
            [-334.0, -428.0, 74.0, 66.0, 76.0],
            [-370.0, -494.0, 44.0, 36.0, 56.0],
            [-396.0, -548.0, 26.0, 18.0, 46.0],
            [-470.0, -706.0, 6.0, 4.0, 52.0],
        ],
        marks: [163.0, 545.0, 597.0],
        bow: 0.10,
    },
    fly: Shape {
        line: &[
            [9.0, -38.0, 33.0, 28.0, 23.0],
            [8.0, -54.0, 38.0, 32.0, 26.5],
            [6.0, -70.0, 38.0, 34.0, 29.0],
            [0.0, -94.0, 38.0, 40.0, 32.0],
            [-10.0, -124.0, 46.0, 52.0, 44.0],
            [-15.0, -164.0, 62.0, 72.0, 68.0],
            [-19.0, -214.0, 74.0, 88.0, 88.0],
            [-23.0, -274.0, 76.0, 90.0, 92.0],
            [-26.0, -340.0, 68.0, 78.0, 84.0],
            [-28.0, -400.0, 54.0, 60.0, 68.0],
            [-30.0, -460.0, 36.0, 40.0, 52.0],
            [-31.0, -512.0, 22.0, 23.0, 44.0],
            [-32.0, -572.0, 9.0, 9.0, 42.0],
            [-37.0, -780.0, 4.0, 4.0, 70.0],
        ],
        marks: [113.0, 423.0, 475.0],
        bow: 0.10,
    },
    bill: Bill {
        ridge: &[
            [-27.5, 37.4],
            [-20.9, 34.1],
            [-14.3, 30.3],
            [-7.2, 26.4],
            [1.1, 24.2],
            [7.7, 21.5],
            [12.1, 18.7],
            [18.7, 17.6],
            [24.2, 14.9],
            [28.6, 11.0],
            [33.0, 5.5],
            [35.8, -0.6],
            [36.9, -6.6],
            [36.3, -12.7],
            [34.7, -18.2],
            [30.8, -24.2],
        ],
        mouth: &[
            [-27.5, 3.9],
            [-20.9, 3.3],
            [-12.7, 3.0],
            [-4.4, 1.1],
            [3.9, -1.7],
            [12.1, -4.4],
            [20.4, -8.2],
            [26.4, -12.1],
            [29.2, -15.4],
            [30.8, -24.2],
        ],
        lip: &[
            [-27.5, 3.5],
            [-20.9, 3.0],
            [-12.7, 2.6],
            [-4.4, 0.7],
            [3.9, -2.0],
            [12.1, -4.8],
            [20.4, -8.8],
            [28.1, -13.8],
        ],
        under: &[
            [-27.5, -14.9],
            [-20.9, -14.3],
            [-12.7, -14.0],
            [-1.7, -14.3],
            [9.4, -14.9],
            [20.4, -15.4],
            [28.6, -14.9],
        ],
        gape: &[
            [-31.9, 4.7],
            [-25.3, 4.4],
            [-20.9, 3.6],
            [-12.7, 3.0],
            [0.0, 0.0],
        ],
        bare: &[
            [-1.1, 46.2],
            [-14.3, 39.6],
            [-31.9, 39.6],
            [-48.4, 38.5],
            [-63.8, 36.3],
            [-74.2, 28.6],
            [-78.1, 18.7],
            [-78.1, 7.7],
            [-73.2, -3.3],
            [-61.6, -12.1],
            [-45.1, -19.8],
            [-29.7, -22.0],
            [-16.5, -18.7],
            [-1.1, -18.7],
        ],
        root: &[
            [-18.7, -2.2],
            [-11.0, -2.2],
            [-4.4, 0.0],
            [1.1, -2.2],
            [6.6, -5.5],
            [12.1, -8.2],
            [18.7, -9.3],
            [25.9, -8.8],
            [46.0, -6.6],
        ],
        wide: &[
            [-28.0, 17.0],
            [-14.0, 15.0],
            [0.0, 13.2],
            [12.0, 12.2],
            [22.0, 10.4],
            [30.0, 7.8],
            [35.0, 5.0],
            [37.0, 2.6],
        ],
        eye: vec2(22.0, -37.4),
        jaw: 20.0,
        horn,
        cut,
        skin,
        clear: 0.0,
        wear: 0.10,
    },
    ball: 10.5,
    open: 5.7,
    iris: vec3(0.016, 0.009, 0.006),
    pupil: 0.46,
    fleck: (vec3(0.010, 0.006, 0.004), 0.20),
    lid: Lid {
        ring: vec3(0.058, 0.054, 0.055),
        bead: vec3(0.170, 0.160, 0.158),
        beads: 70.0,
        bold: 0.06,
        fat: 0.16,
        corners: [0.26, 0.12],
        shade: 0.42,
        almond: [0.0, 1.0],
    },
    plumes: &[
        [0.0, 3.4],
        [0.4, 3.9],
        [0.7, 5.0],
        [0.86, 16.0],
        [0.95, 48.0],
        [1.05, 74.0],
        [1.3, 82.0],
        [2.0, 88.0],
        [3.0, 86.0],
        [4.0, 76.0],
    ],
    slim: 0.30,
    bare: thin,
    brow: 1.0,
    throat: 0.0,
    sleek: 0.25,
    crest: [0.98, 0.16, 18.0],
    shut: Shut {
        bend: 176.0,
        long: 700.0,
        top: &[[0.0, 0.50], [0.10, 0.28], [0.55, 0.22], [1.0, 0.30]],
        low: &[
            [0.0, 1.70],
            [0.15, 1.98],
            [0.35, 1.94],
            [0.7, 1.55],
            [1.0, 1.15],
        ],
        hand: 635.0,
        arm: 415.0,
        lance: 0.10,
        small: 0.50,
        droop: 0.0,
    },
    arm: &ARM,
    reach: &[
        [-49.0, 238.7],
        [221.9, 221.9],
        [454.1, 188.3],
        [552.1, 139.3],
        [621.8, 98.0],
    ],
    hand: &[
        354.8, 374.1, 402.5, 438.6, 479.9, 516.0, 539.2, 535.4, 496.7, 412.8,
    ],
    arms: (24, [299.3, 273.5]),
    fingers: 1.0,
    tail: Tail {
        pairs: 6,
        long: [262.0, 236.0],
        half: 36.0,
        fan: 0.20,
        rest: 0.13,
    },
    legs: Legs {
        hip: vec3(56.0, -330.0, -262.0),
        hock: vec3(58.0, -452.0, -292.0),
        foot: vec3(58.0, -556.0, -258.0),
        thick: 9.5,
        toe: 96.0,
        make: &Foot {
            toes: &[
                Toe {
                    turn: -2.75,
                    long: 0.34,
                    fat: 0.86,
                    bones: &[0.62, 0.38],
                    web: 0.0,
                },
                Toe {
                    turn: -0.62,
                    long: 0.78,
                    fat: 0.98,
                    bones: &[0.36, 0.32, 0.32],
                    web: 0.0,
                },
                Toe {
                    turn: 0.0,
                    long: 1.0,
                    fat: 1.00,
                    bones: &[0.32, 0.26, 0.20, 0.22],
                    web: 0.0,
                },
                Toe {
                    turn: 0.62,
                    long: 0.80,
                    fat: 0.92,
                    bones: &[0.30, 0.22, 0.20, 0.28],
                    web: 0.0,
                },
            ],
            middle: 2,
            free: 0.0,
            cut: 0.0,
            plates: false,
            deep: 1.05,
            claw: 2.7,
            comb: false,
            grip: 0.55,
            plate: vec3(0.120, 0.112, 0.108),
            grain: vec3(0.085, 0.080, 0.078),
            line: vec3(0.030, 0.028, 0.028),
            worn: vec3(0.250, 0.235, 0.215),
            web: vec3(0.080, 0.075, 0.072),
            vein: vec3(0.060, 0.055, 0.055),
            sole: vec3(0.110, 0.100, 0.092),
            joint: vec3(0.075, 0.070, 0.068),
            horn: [vec3(0.030, 0.029, 0.030), vec3(0.008, 0.008, 0.009)],
            blot: (vec3(0.400, 0.370, 0.330), 0.25),
        },
        tucked: 440.0,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 13.0,
        way: &air::GRIFFON,
        span: 2.18,
        tip: [0.13, 0.196],
        busy: false,
        waves: 0.0,
        bow: 0.0,
        gaze: 0.9,
    },
    // It comes down to what lies dead.
    hunt: Hunt::Snatch,
    draft: 0.0,
    face: Face {
        deep: 0.76,
        hackle: 0.30,
        ruff: 0.0,
        sheen: 0.15,
        // The orbit, the brow over it and the cheek under it.
        mould: &[
            [13.0, -1.0, -2.6, 9.0],
            [3.0, 10.0, 3.6, 5.5],
            [-10.0, 9.0, 2.0, 6.0],
        ],
        hair: Some(hair),
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};
