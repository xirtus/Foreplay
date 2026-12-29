//! The western gull of the Californian coast. Its outline standing, bill, eye
//! and the pattern of its wing are measured from photographs in the public
//! domain (iNaturalist 763750866, 621906199 and 776706874, CC0), the sizes are
//! AVONET's. Nothing of the pictures is in here but the measures.

use crate::beak::{Bill, Lid, clouds, seam, sheets, slit};
use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    COVERT, Face, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, Tail,
};
use crate::shape::spots;
use crate::webfoot::{Foot, Toe};
use crate::wing::{Arm, Manner, level};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_motion::animal::air;

const WHITE: Vec3 = Vec3::new(0.80, 0.80, 0.79);
const SLATE: Vec3 = Vec3::new(0.088, 0.092, 0.104);
const BLACK: Vec3 = Vec3::new(0.011, 0.010, 0.011);

static ARM: Arm = Arm {
    shoulder: vec3(38.0, 12.0, -150.0),
    front: &[
        [-30.0, 40.0],
        [30.0, 10.0],
        [125.0, -22.0],
        [205.0, -46.0],
        [265.0, -54.0],
        [310.0, -40.0],
        [350.0, -14.0],
        [385.0, 20.0],
    ],
    thick: &[
        [-30.0, 26.0],
        [60.0, 20.0],
        [150.0, 14.0],
        [265.0, 8.0],
        [385.0, 2.5],
    ],
    chord: 110.0,
    elbow: 125.0,
    wrist: 265.0,
    tips: 385.0,
    size: 0.50,
};

fn paint(s: Spot) -> Vec3 {
    let tone = 0.95 + 0.10 * s.own;
    let slate = SLATE * (0.92 + 0.16 * s.own);
    let rim = smooth(0.86, 0.97, s.u);
    match s.kind {
        // Its back is grey from the neck to the rump, and the rump white.
        MANTLE => {
            let on = smooth(1.06, 1.14, s.q + 0.06 * (s.own - 0.5)) * smooth(2.45, 2.25, s.q);
            WHITE.lerp(slate * (1.0 + 0.2 * rim), on) * tone
        }
        COVERT => slate * (1.0 + 0.22 * rim),
        UPPER_COVERT => {
            let front = smooth(0.075, 0.035, s.r);
            (slate * (1.0 + 0.22 * rim)).lerp(WHITE, 0.8 * front)
        }
        // Broad white ends make the crescent of the shut wing, and the pale
        // hem of the open one.
        TERTIAL => slate.lerp(WHITE, smooth(0.80, 0.84, s.u + 0.02 * s.v)) * tone,
        ARM_QUILL => {
            let top = if s.below { WHITE * 0.62 } else { slate };
            top.lerp(WHITE, smooth(0.80, 0.84, s.u)) * tone
        }
        HAND_QUILL | QUILL => {
            // Counted outwards: the inner ones grey, the outer ones black.
            let n = s.count as f32;
            let dark = smooth(0.86 - 0.10 * (n - 3.0), 0.93 - 0.10 * (n - 3.0), s.u);
            let base = if s.below { WHITE * 0.42 } else { slate };
            let base = base.lerp(BLACK, if s.kind == QUILL { 1.0 } else { dark });
            let end = smooth(0.955, 0.970, s.u);
            let mirror = if s.count == 9 {
                smooth(0.80, 0.82, s.u) * smooth(0.90, 0.88, s.u) * smooth(0.85, 0.7, s.v.abs())
            } else {
                0.0
            };
            base.lerp(WHITE, end.max(mirror))
        }
        LINING => WHITE * (0.80 + 0.12 * s.own),
        TAIL => WHITE * (0.90 + 0.10 * s.own),
        _ => WHITE * tone,
    }
}

/// Orange yellow, with the red spot at which its chicks peck.
fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let wear = sheets(q);
    let yellow = vec3(0.76, 0.285, 0.018) * (1.0 + 0.10 * wear);
    let lemon = vec3(0.72, 0.400, 0.055) * (1.0 + 0.06 * wear);
    let ivory = vec3(0.60, 0.53, 0.36);
    // Fresh horn at the root is deep in colour, old horn at the tip is clear.
    let mut c = yellow
        .lerp(lemon, smooth(28.0, 44.0, q.z + 2.0 * wear))
        .lerp(ivory, 0.85 * smooth(43.0, 53.0, q.z - 0.5 * q.y));
    // Worn flakes are paler.
    let flake = smooth(0.35, 0.60, clouds(vec2(q.z * 0.40, q.y * 1.1 + 3.0)));
    c = c.lerp(
        vec3(0.72, 0.52, 0.24),
        0.28 * flake * smooth(4.0, 14.0, q.z),
    );
    if upper {
        c = c.lerp(lemon, 0.25 * smooth(0.5, 0.9, h));
        let hole = slit(q, HOLE[0], HOLE[1], [1.25, 0.55]);
        // The skin behind the nostril is soft and pink.
        let soft = seam(q.y - level(GROOVE, q.z), 1.6) * smooth(20.0, 12.0, q.z);
        c = c.lerp(vec3(0.55, 0.25, 0.12), 0.55 * soft) * (1.0 - 0.96 * hole);
    } else {
        let d = vec2((q.z - 38.5) / 7.0, (q.y + 6.8) / 4.6).length()
            + 0.22 * clouds(vec2(q.z, q.y) * 0.4);
        c = c.lerp(vec3(0.60, 0.040, 0.014), smooth(1.15, 0.72, d));
    }
    // Dirt along the edge of the mouth.
    let dirt = smooth(0.10, 0.55, clouds(vec2(q.z * 0.35 + 9.0, q.y * 1.1)));
    c *= 1.0 - 0.45 * smooth(0.10, 0.0, h) - 0.22 * dirt * smooth(0.5, 0.0, h);
    c.lerp(vec3(0.50, 0.15, 0.10), 0.7 * smooth(-3.0, -11.0, q.z))
}

/// The nostril is a slit that goes right through, in a groove that runs on to
/// the feathers.
const HOLE: [[f32; 2]; 2] = [[27.4, 4.3], [18.8, 5.2]];
const GROOVE: &[[f32; 2]] = &[
    [0.0, 7.0],
    [12.0, 5.8],
    [20.0, 5.1],
    [28.0, 4.2],
    [38.0, 2.6],
];

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let edge = 0.55 * smooth(0.13, 0.0, h) * smooth(54.0, 40.0, q.z) + 0.05 * sheets(q);
    if upper {
        let groove = seam(q.y - level(GROOVE, q.z), 1.7) * smooth(38.0, 27.0, q.z);
        edge + 0.50 * groove + 2.8 * slit(q, HOLE[0], HOLE[1], [0.95, 0.35])
    } else {
        // The two arms of the jaw meet at the bulge of its chin.
        edge + 0.25 * seam(q.y + 5.6, 1.2) * smooth(30.0, 18.0, q.z)
    }
}

fn skin(q: Vec3) -> (Vec3, f32) {
    let fold = spots(vec2(q.z * 0.8, q.y * 2.6));
    (
        vec3(0.36, 0.10, 0.075) * (1.0 + 0.15 * fold) * (1.0 - 0.5 * smooth(-8.0, -16.0, q.z)),
        0.08 * fold,
    )
}

pub static WESTERN: Kind = Kind {
    name: "western gull",
    who: foreplay_eyes::AnimalEye::Gull,
    stand: Shape {
        line: &[
            [9.2, -18.5, 31.3, 19.0, 21.6],
            [9.8, -31.5, 45.0, 20.3, 26.8],
            [4.8, -43.9, 56.3, 25.0, 30.7],
            [-3.3, -53.6, 57.1, 29.0, 31.9],
            [-16.3, -60.2, 55.1, 32.5, 32.3],
            [-37.1, -64.1, 51.6, 37.5, 33.9],
            [-67.3, -67.8, 50.1, 46.2, 35.4],
            [-104.7, -88.4, 55.6, 63.1, 43.0],
            [-134.8, -113.2, 65.0, 88.0, 50.0],
            [-164.7, -148.6, 76.0, 99.0, 57.0],
            [-192.0, -189.5, 82.0, 104.0, 60.0],
            [-218.1, -238.5, 81.0, 90.0, 59.0],
            [-238.3, -287.6, 70.0, 61.0, 54.0],
            [-257.4, -336.6, 54.0, 32.8, 44.0],
            [-276.5, -385.7, 34.0, 16.0, 34.0],
            [-305.9, -456.5, 5.0, 2.3, 34.0],
        ],
        marks: [182.0, 385.0, 430.0],
        bow: 0.36,
    },
    fly: Shape {
        line: &[
            [4.1, -20.6, 26.6, 20.2, 20.3],
            [3.8, -29.1, 33.4, 23.0, 23.8],
            [3.6, -37.6, 36.7, 25.2, 26.4],
            [3.5, -46.1, 37.8, 27.5, 28.1],
            [3.1, -54.6, 36.0, 28.4, 29.3],
            [1.3, -63.1, 33.9, 28.3, 30.4],
            [0.4, -71.5, 32.3, 29.5, 31.2],
            [-2.0, -85.0, 32.0, 35.0, 33.0],
            [-5.0, -115.0, 34.0, 42.0, 41.0],
            [-8.0, -150.0, 38.0, 52.0, 51.0],
            [-10.0, -195.0, 42.0, 57.0, 57.0],
            [-11.0, -245.0, 41.0, 53.0, 55.0],
            [-12.0, -295.0, 35.0, 43.0, 47.0],
            [-13.0, -345.0, 26.0, 31.0, 37.0],
            [-14.0, -390.0, 16.0, 19.0, 28.0],
            [-15.0, -430.0, 8.0, 9.0, 26.0],
            [-17.0, -475.0, 4.0, 4.0, 34.0],
            [-20.0, -545.0, 2.5, 2.5, 46.0],
        ],
        marks: [112.0, 330.0, 385.0],
        bow: 0.06,
    },
    bill: Bill {
        ridge: &[
            [-12.0, 21.7],
            [-6.7, 18.1],
            [-1.4, 13.0],
            [3.9, 11.4],
            [9.2, 11.1],
            [14.5, 10.8],
            [19.8, 10.5],
            [25.1, 10.0],
            [30.4, 9.5],
            [35.7, 8.4],
            [41.0, 6.4],
            [44.8, 4.5],
            [48.0, 1.7],
            [51.0, -1.4],
            [53.4, -4.9],
            [54.5, -9.0],
        ],
        mouth: &[
            [-12.0, 3.1],
            [-6.7, 1.4],
            [-1.4, 0.4],
            [3.9, 0.3],
            [9.2, 0.4],
            [14.5, 0.6],
            [19.8, 0.6],
            [25.1, 0.5],
            [30.4, 0.4],
            [35.7, -0.1],
            [41.0, -1.3],
            [44.0, -2.2],
            [46.9, -3.3],
            [49.5, -5.0],
            [52.0, -6.9],
            [54.3, -9.0],
        ],
        lip: &[
            [-12.0, 2.8],
            [-6.9, 1.3],
            [-1.9, 0.2],
            [3.2, 0.1],
            [8.2, 0.2],
            [13.3, 0.4],
            [18.4, 0.4],
            [23.4, 0.4],
            [28.5, 0.3],
            [33.6, -0.0],
            [38.6, -1.0],
            [41.3, -1.9],
            [44.0, -3.0],
            [46.6, -4.2],
            [49.0, -5.9],
            [51.3, -7.6],
        ],
        under: &[
            [-12.0, -18.6],
            [-6.9, -14.7],
            [-1.9, -11.2],
            [3.2, -9.6],
            [8.2, -8.0],
            [13.3, -7.9],
            [18.4, -8.3],
            [23.4, -8.8],
            [28.5, -9.8],
            [33.6, -10.8],
            [38.6, -10.7],
            [41.2, -10.4],
            [43.7, -10.0],
            [46.2, -9.6],
            [48.8, -9.1],
            [51.3, -8.6],
        ],
        gape: &[
            [-22.1, 1.6],
            [-15.4, 2.35],
            [-10.1, 2.9],
            [-5.8, 0.9],
            [0.0, 0.2],
        ],
        bare: &[
            [0.0, 12.6],
            [2.9, 9.8],
            [6.6, 7.5],
            [0.0, 6.1],
            [-3.8, 4.9],
            [-10.1, 3.7],
            [-15.4, 3.0],
            [-20.5, 2.2],
            [-20.5, 1.2],
            [-15.4, 1.6],
            [-9.1, 1.2],
            [-3.8, -0.7],
            [-1.4, -2.6],
            [-2.9, -5.3],
            [0.0, -7.4],
            [9.3, -7.8],
        ],
        root: &[[-99.0, -99.0], [99.0, -99.0]],
        wide: &[
            [-14.0, 11.0],
            [2.0, 8.6],
            [16.0, 6.8],
            [32.0, 5.2],
            [44.0, 3.6],
            [52.0, 1.8],
            [55.0, 0.3],
        ],
        eye: vec2(14.7, -33.1),
        jaw: 18.5,
        horn,
        cut,
        skin,
        clear: 0.25,
        wear: 1.0,
    },
    ball: 8.4,
    open: 4.1,
    iris: vec3(0.070, 0.048, 0.034),
    pupil: 0.44,
    fleck: (vec3(0.034, 0.025, 0.020), 0.5),
    lid: Lid {
        ring: vec3(0.58, 0.215, 0.014),
        bead: vec3(0.70, 0.31, 0.025),
        beads: 40.0,
        bold: 0.15,
        fat: 0.27,
        corners: [0.24, 0.26],
        shade: 0.16,
        almond: [0.0, 1.0],
    },
    plumes: &[
        [0.0, 5.0],
        [0.3, 9.0],
        [0.8, 17.0],
        [1.3, 32.0],
        [2.0, 38.0],
        [3.0, 44.0],
        [4.0, 40.0],
    ],
    slim: 0.27,
    bare: |_, _| -1.0,
    brow: 1.0,
    throat: 0.0,
    sleek: 0.0,
    crest: [0.0, 0.01, 0.0],
    shut: Shut {
        bend: 178.0,
        long: 420.0,
        top: &[[0.0, 0.46], [0.10, 0.26], [0.55, 0.22], [1.0, 0.30]],
        low: &[
            [0.0, 1.70],
            [0.15, 1.86],
            [0.35, 1.72],
            [0.7, 1.40],
            [1.0, 1.10],
        ],
        hand: 340.0,
        arm: 215.0,
        lance: 0.0,
        small: 1.0,
        droop: 0.0,
    },
    arm: &ARM,
    reach: &[
        [-30.0, 128.0],
        [120.0, 122.0],
        [265.0, 108.0],
        [340.0, 82.0],
        [385.0, 60.0],
    ],
    hand: &[
        158.0, 168.0, 182.0, 200.0, 220.0, 241.0, 262.0, 280.0, 291.0, 288.0,
    ],
    arms: (20, [142.0, 128.0]),
    fingers: 0.25,
    tail: Tail {
        pairs: 6,
        long: [146.0, 140.0],
        half: 23.0,
        fan: 0.30,
        rest: 0.0,
    },
    legs: Legs {
        hip: vec3(24.0, -238.0, -205.0),
        hock: vec3(26.0, -320.0, -195.0),
        foot: vec3(26.0, -390.0, -178.0),
        thick: 4.4,
        toe: 62.0,
        make: &Foot {
            toes: &[
                Toe {
                    turn: -0.50,
                    long: 0.78,
                    fat: 0.92,
                    bones: &[0.55, 0.45],
                    web: 1.0,
                },
                Toe {
                    turn: -0.04,
                    long: 1.0,
                    fat: 1.0,
                    bones: &[0.42, 0.33, 0.25],
                    web: 0.96,
                },
                Toe {
                    turn: 0.42,
                    long: 0.95,
                    fat: 0.96,
                    bones: &[0.34, 0.25, 0.21, 0.20],
                    web: 1.0,
                },
            ],
            middle: 1,
            free: 0.17,
            cut: 0.10,
            plates: true,
            deep: 1.12,
            claw: 2.3,
            comb: false,
            grip: 0.0,
            plate: vec3(0.63, 0.375, 0.290),
            grain: vec3(0.60, 0.285, 0.255),
            line: vec3(0.45, 0.150, 0.130),
            worn: vec3(0.70, 0.480, 0.370),
            web: vec3(0.62, 0.310, 0.310),
            vein: vec3(0.40, 0.080, 0.105),
            sole: vec3(0.50, 0.200, 0.150),
            joint: vec3(0.56, 0.215, 0.185),
            horn: [vec3(0.050, 0.030, 0.026), vec3(0.010, 0.009, 0.009)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 320.0,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 10.5,
        way: &air::WESTERN_GULL,
        span: 1.34,
        tip: [0.166, 0.287],
        busy: false,
        waves: 0.0,
        bow: 0.0,
        gaze: 0.9,
    },
    hunt: Hunt::Snatch,
    draft: 0.30,
    face: Face {
        deep: 0.80,
        mould: &[
            [10.0, 0.5, -1.3, 5.5],
            [2.0, 7.5, 0.9, 5.0],
            [-8.0, 3.0, -0.5, 4.5],
        ],
        closed: Some(|q, r| if q < 0.72 + 0.10 * (13.0 * r).sin() * (5.0 * r).cos() { crate::fowl::silk(q, r) } else { None }),
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};
