//! The golden eagle. Its outline standing, bill, eye and open wing are measured
//! from photographs of wild ones (iNaturalist); nothing of the pictures is in
//! here but the measures. Sizes are those of a bird between a male and a
//! female, by the length of its bill.

use crate::beak::{Bill, Lid, clouds, seam, sheets, slit};
use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    COVERT, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH, Tail,
};
use crate::shape::spots;
use crate::webfoot::{Foot, Toe};
use crate::wing::{Arm, Manner};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_motion::animal::air;

const DARK: Vec3 = Vec3::new(0.036, 0.022, 0.014);
const BROWN: Vec3 = Vec3::new(0.088, 0.050, 0.028);
const WORN: Vec3 = Vec3::new(0.225, 0.145, 0.088);
const GOLD: Vec3 = Vec3::new(0.420, 0.210, 0.078);

static ARM: Arm = Arm {
    shoulder: vec3(67.0, 15.0, -134.0),
    front: &[
        [-47.7, 65.7],
        [42.4, 17.0],
        [159.0, 2.1],
        [318.0, -8.5],
        [445.2, -27.6],
        [530.0, -33.9],
        [609.5, -14.8],
    ],
    thick: &[
        [-47.7, 44.5],
        [95.4, 33.9],
        [233.2, 23.3],
        [445.2, 13.8],
        [609.5, 4.2],
    ],
    chord: 212.0,
    elbow: 217.3,
    wrist: 445.2,
    tips: 609.5,
    size: 0.85,
};

fn paint(s: Spot) -> Vec3 {
    let tone = 0.66 + 0.68 * s.own;
    // Old feathers are bleached, new ones nearly black: both lie side by side.
    let old = smooth(0.45, 0.85, s.own);
    let rim = smooth(0.70, 1.0, s.u);
    let edge = smooth(0.55, 0.95, s.v.abs()).max(rim);
    let shaft = smooth(0.10, 0.02, s.v.abs());
    match s.kind {
        COVERT => {
            // Pale over the middle of the wing, dark at its bend and its end.
            // The long ones of the shoulder over it are dark.
            let top = smooth(1.05, 0.70, s.r + 0.3 * (s.own - 0.5));
            let c = BROWN.lerp(WORN, old * (0.35 + 0.65 * edge) * (1.0 - 0.8 * top));
            let c = c.lerp(DARK, 0.45 * top);
            c * tone * (1.0 - 0.35 * shaft)
        }
        UPPER_COVERT => {
            let bar = smooth(0.25, 0.45, s.r) * smooth(0.95, 0.70, s.r);
            BROWN.lerp(
                WORN,
                (0.25 + 0.60 * bar) * old.max(0.3) * (0.3 + 0.7 * edge),
            ) * tone
        }
        TERTIAL => {
            DARK.lerp(BROWN, 0.15 + 0.50 * old)
                .lerp(WORN, 0.55 * smooth(0.75, 1.0, edge))
                * tone
        }
        ARM_QUILL | HAND_QUILL | QUILL => {
            // Grey marbled bars towards the root, a dark end.
            let bars = smooth(-0.1, 0.5, (s.u * 34.0 + 1.6 * s.v + 5.0 * s.own).sin());
            let far = smooth(0.80, 0.62, s.u + 0.06 * s.v);
            let grey = vec3(0.150, 0.125, 0.105);
            let under = if s.below { 1.0 } else { 0.35 };
            let c = DARK.lerp(grey, bars * far * under) * tone;
            let c = c
                .lerp(BROWN, 0.25 * old)
                .lerp(WORN, 0.40 * smooth(0.80, 1.0, edge));
            c * if s.below { 1.5 } else { 1.0 }
        }
        LINING => {
            let front = smooth(0.55, 0.20, s.r);
            DARK.lerp(BROWN * 1.5, 0.25 + 0.55 * front * old) * tone
        }
        TAIL => {
            // Clouded grey, and a broad dark band at the end.
            let bars = smooth(-0.2, 0.5, (s.u * 27.0 + 2.2 * (s.v * 3.0).sin()).sin());
            let grey = vec3(0.125, 0.100, 0.082);
            DARK.lerp(grey, bars * smooth(0.76, 0.68, s.u) * 0.8) * (0.9 + 0.2 * s.own)
        }
        // Dark trousers, buff boots.
        THIGH => {
            let boot = smooth(0.55, 0.72, s.q);
            let top = DARK.lerp(BROWN, 0.45 + 0.55 * smooth(0.10, 0.45, s.q));
            top.lerp(vec3(0.40, 0.29, 0.185), boot) * tone
        }
        kind => {
            // The golden hackles: from the crown down the back of the neck.
            let from = smooth(0.24, 0.42, s.q);
            let to = smooth(1.12, 0.86, s.q + 0.12 * (s.own - 0.5));
            let back = smooth(1.75, 1.15, s.r + 0.4 * (s.own - 0.5));
            let gold = from * to * back;
            let face = smooth(0.30, 0.10, s.q);
            let base = DARK.lerp(BROWN, 0.55 * old + 0.2 * rim);
            let base = base.lerp(DARK * 1.3, 0.7 * smooth(1.7, 2.3, s.q));
            let base = if kind == MANTLE {
                base.lerp(WORN, 0.25 * old * edge)
            } else {
                base
            };
            // Bristles of the face are grey, darkest under the brow.
            let c = base.lerp(vec3(0.150, 0.118, 0.088), 0.7 * face);
            // Every hackle is dark at its root and pale at its tip.
            let hackle = GOLD.lerp(vec3(0.74, 0.53, 0.30), 0.8 * edge)
                * (0.10 + 1.02 * smooth(0.30, 0.85, s.u))
                * (0.7 + 0.6 * s.own);
            c.lerp(hackle, gold) * tone
        }
    }
}

const HOLE: [[f32; 2]; 2] = [[8.4, 13.6], [5.0, 9.6]];

/// Slate at its root, black at the hook.
fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let wear = sheets(q);
    let slate = vec3(0.215, 0.245, 0.270) * (1.0 + 0.12 * wear);
    let black = vec3(0.017, 0.018, 0.021);
    // The way down the hook.
    let on = if upper {
        q.z - 0.55 * (q.y - 8.0)
    } else {
        q.z + 16.0
    };
    let mut c = slate.lerp(black, smooth(24.0, 44.0, on + 1.2 * wear));
    let flake = smooth(0.35, 0.65, clouds(vec2(q.z * 0.6, q.y * 0.9 + 3.0)));
    c = c.lerp(
        vec3(0.34, 0.35, 0.34),
        0.25 * flake * smooth(30.0, 16.0, on),
    );
    c * (1.0 - 0.45 * smooth(0.08, 0.0, h))
}

fn cut(q: Vec3, h: f32, _upper: bool) -> f32 {
    0.35 * smooth(0.10, 0.0, h) * smooth(26.0, 14.0, q.z) + 0.06 * sheets(q)
}

/// The cere and the lips are yellow and waxy, with a slit for the breath.
fn skin(q: Vec3) -> (Vec3, f32) {
    let fold = spots(vec2(q.z * 0.9, q.y * 1.8));
    let hole = slit(q, HOLE[0], HOLE[1], [1.5, 1.2]);
    let lip = smooth(4.5, 2.0, q.y) * smooth(-8.0, -14.0, q.z);
    let c = vec3(0.52, 0.43, 0.170).lerp(vec3(0.76, 0.47, 0.030), lip);
    let mouth = seam(q.y - 0.7, 0.9) * smooth(-4.0, -10.0, q.z);
    (
        c * (1.0 + 0.12 * fold) * (1.0 - 0.97 * hole) * (1.0 - 0.6 * mouth),
        0.10 * fold - 1.6 * hole - 0.5 * mouth,
    )
}

pub static GOLDEN: Kind = Kind {
    name: "golden eagle",
    who: foreplay_eyes::AnimalEye::Eagle,
    stand: Shape {
        line: &[
            [-1.2, -26.0, 32.5, 27.0, 20.5],
            [-3.5, -42.0, 41.0, 34.0, 27.0],
            [-12.0, -57.0, 50.0, 40.0, 32.0],
            [-26.5, -69.0, 57.0, 43.0, 36.0],
            [-55.0, -84.0, 66.0, 53.0, 43.0],
            [-91.5, -102.2, 89.6, 72.8, 63.8],
            [-138.2, -134.2, 112.0, 96.3, 88.5],
            [-181.5, -184.3, 127.7, 107.5, 101.9],
            [-226.0, -245.9, 123.2, 103.0, 103.0],
            [-265.9, -314.3, 107.5, 80.6, 91.8],
            [-300.1, -381.5, 73.9, 44.8, 63.8],
            [-332.0, -449.9, 44.8, 26.9, 44.8],
            [-359.4, -506.9, 25.8, 15.7, 39.2],
            [-414.1, -672.2, 5.6, 3.4, 47.0],
        ],
        marks: [170.0, 443.0, 478.0],
        bow: 0.06,
    },
    fly: Shape {
        line: &[
            [-1.0, -25.0, 31.0, 22.0, 20.5],
            [0.0, -38.0, 33.5, 25.0, 25.5],
            [0.5, -51.0, 34.0, 29.0, 30.0],
            [0.0, -66.0, 33.0, 34.0, 32.0],
            [-1.0, -84.0, 35.0, 42.0, 38.0],
            [-6.7, -111.4, 47.0, 58.2, 56.0],
            [-12.4, -147.8, 56.0, 71.7, 73.9],
            [-17.0, -193.4, 65.0, 82.9, 87.4],
            [-20.4, -250.4, 67.2, 85.1, 89.6],
            [-22.7, -313.1, 60.5, 73.9, 80.6],
            [-23.8, -370.1, 47.0, 56.0, 65.0],
            [-24.9, -427.1, 31.4, 35.8, 49.3],
            [-26.1, -478.4, 17.9, 20.2, 40.3],
            [-28.4, -535.4, 7.8, 7.8, 38.1],
            [-31.8, -626.6, 4.5, 4.5, 56.0],
            [-36.3, -817.0, 3.4, 3.4, 71.7],
        ],
        marks: [118.0, 403.0, 443.0],
        bow: 0.10,
    },
    bill: Bill {
        ridge: &[
            [-16.0, 27.7],
            [-7.7, 23.7],
            [0.0, 18.6],
            [6.0, 18.2],
            [14.6, 17.7],
            [21.5, 17.0],
            [28.4, 14.4],
            [34.4, 10.5],
            [38.4, 5.8],
            [40.4, 1.0],
            [40.5, -4.1],
            [39.0, -9.3],
            [36.6, -14.4],
            [34.4, -17.9],
            [32.3, -20.1],
        ],
        mouth: &[
            [-16.3, -2.1],
            [-7.7, -1.0],
            [0.0, -0.3],
            [6.0, 0.0],
            [14.6, 1.0],
            [23.2, 0.7],
            [27.5, -1.0],
            [30.1, -2.8],
            [31.5, -5.8],
            [31.7, -10.1],
            [31.8, -14.4],
            [32.0, -18.8],
            [32.2, -20.1],
        ],
        lip: &[
            [-16.0, -2.4],
            [-7.7, -1.3],
            [0.0, -0.6],
            [6.0, -0.3],
            [14.6, 0.6],
            [23.2, 0.2],
            [27.0, -1.5],
            [29.5, -3.6],
            [30.6, -6.2],
        ],
        under: &[
            [-16.0, -27.0],
            [-8.0, -22.0],
            [0.0, -19.0],
            [8.0, -17.5],
            [14.6, -16.2],
            [23.2, -11.9],
            [30.6, -6.7],
        ],
        gape: &[[-43.0, -4.1], [-28.4, -3.1], [-14.6, -1.7], [0.0, -0.3]],
        bare: &[
            [0.0, 18.6],
            [1.7, 11.4],
            [-0.9, 7.0],
            [-6.0, 2.8],
            [-19.8, -0.3],
            [-43.0, -2.4],
            [-44.5, -4.0],
            [-43.5, -5.5],
            [-23.2, -5.5],
            [-6.0, -5.0],
            [-0.9, -5.0],
            [7.7, -11.0],
            [10.3, -16.2],
        ],
        root: &[
            [-12.0, -2.0],
            [-1.0, -1.0],
            [1.0, -1.0],
            [5.3, 7.7],
            [9.6, 12.0],
            [17.7, 14.6],
            [30.0, 15.0],
        ],
        wide: &[
            [-16.0, 17.5],
            [-12.0, 17.0],
            [0.0, 12.0],
            [14.0, 8.5],
            [28.0, 6.0],
            [40.5, 4.0],
        ],
        eye: vec2(15.7, -42.6),
        jaw: 26.0,
        horn,
        cut,
        skin,
        clear: 0.10,
    },
    ball: 13.5,
    open: 7.5,
    iris: vec3(0.255, 0.115, 0.026),
    pupil: 0.44,
    fleck: (vec3(0.090, 0.040, 0.012), 0.35),
    lid: Lid {
        ring: vec3(0.062, 0.042, 0.024),
        bead: vec3(0.075, 0.062, 0.046),
        beads: 44.0,
        bold: 0.25,
        fat: 0.08,
        corners: [0.26, 0.12],
        shade: 0.40,
    },
    plumes: &[
        [0.0, 7.0],
        [0.2, 14.0],
        [0.45, 31.0],
        [0.8, 46.0],
        [1.3, 56.0],
        [2.0, 62.0],
        [3.0, 70.0],
        [4.0, 66.0],
    ],
    slim: 0.30,
    bare: |_, _| -1.0,
    brow: 3.2,
    throat: 0.78,
    sleek: 0.85,
    crest: [0.72, 0.30, 12.0],
    shut: Shut {
        bend: 162.0,
        long: 667.0,
        top: &[[0.0, 0.50], [0.10, 0.28], [0.55, 0.22], [1.0, 0.30]],
        low: &[
            [0.0, 1.70],
            [0.15, 1.98],
            [0.35, 1.94],
            [0.7, 1.55],
            [1.0, 1.15],
        ],
        hand: 590.0,
        arm: 408.0,
        lance: 0.45,
        small: 0.52,
    },
    arm: &ARM,
    reach: &[
        [-47.7, 227.9],
        [217.3, 212.0],
        [445.2, 182.3],
        [540.6, 135.7],
        [609.5, 97.5],
    ],
    hand: &[
        349.8, 365.7, 394.3, 429.3, 468.5, 503.5, 526.8, 526.8, 492.9, 413.4,
    ],
    arms: (17, [302.0, 278.0]),
    fingers: 1.0,
    tail: Tail {
        pairs: 6,
        long: [348.0, 330.0],
        half: 37.0,
        fan: 0.20,
        rest: 0.20,
    },
    legs: Legs {
        hip: vec3(30.0, -236.0, -212.0),
        hock: vec3(51.0, -365.0, -214.0),
        foot: vec3(51.0, -474.0, -184.0),
        thick: 10.3,
        toe: 74.0,
        make: &Foot {
            toes: &[
                Toe {
                    turn: -2.75,
                    long: 0.70,
                    fat: 1.30,
                    bones: &[0.62, 0.38],
                    web: 0.0,
                },
                Toe {
                    turn: -0.62,
                    long: 0.78,
                    fat: 1.12,
                    bones: &[0.36, 0.32, 0.32],
                    web: 0.0,
                },
                Toe {
                    turn: 0.0,
                    long: 1.0,
                    fat: 0.92,
                    bones: &[0.32, 0.26, 0.20, 0.22],
                    web: 0.0,
                },
                Toe {
                    turn: 0.62,
                    long: 0.80,
                    fat: 0.86,
                    bones: &[0.30, 0.22, 0.20, 0.28],
                    web: 0.0,
                },
            ],
            middle: 2,
            free: 0.0,
            cut: 0.0,
            plates: false,
            deep: 1.05,
            claw: 3.8,
            comb: false,
            grip: 0.85,
            plate: vec3(0.70, 0.47, 0.105),
            grain: vec3(0.62, 0.38, 0.070),
            line: vec3(0.30, 0.170, 0.045),
            worn: vec3(0.76, 0.58, 0.230),
            web: vec3(0.60, 0.38, 0.080),
            vein: vec3(0.50, 0.30, 0.070),
            sole: vec3(0.52, 0.34, 0.110),
            joint: vec3(0.64, 0.38, 0.060),
            horn: [vec3(0.030, 0.029, 0.030), vec3(0.008, 0.008, 0.009)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 425.0,
        boots: true,
    },
    paint,
    manner: Manner {
        speed: 13.0,
        way: &air::EAGLE,
        span: 2.16,
        tip: [0.165, 0.216],
        busy: false,
        waves: 0.0,
        bow: 0.0,
        gaze: 0.9,
    },
    // It takes hares off the ground as a gull takes fish off the water.
    hunt: Hunt::Snatch,
    draft: 0.0,
    flipper: None,
};
