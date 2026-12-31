//! The hen. Her outline is measured from a photograph of a small red hen who
//! stands square to the camera (iNaturalist 72319326), and her sizes are the
//! published means of hens of 1.6 kilograms (chest 255 mm round, 66 mm across
//! the breast, shank 79 mm, third toe 45 mm, bill 18 to 20 mm; doi
//! 10.14202/vetworld.2021.1665-1676).
//!
//! She is not a small cock: comb and wattles stay short, her hackles are
//! narrow and lie close, no sickles hang from her tail, and all her body
//! feathers are soft and brown with a pale shaft, which hides her on a nest.

use crate::beak::{Bill, Trace, clouds};
use crate::coat::smooth;
use crate::fowl::{COCK, Cut, Fan, Flap, Fowl, blood, carve, hair, horn, lobe, skin};
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{COVERT, Face, Hair, Kind, Legs, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH, Tail};
use crate::shape::spots;
use crate::webfoot::Foot;
use crate::wing::{Arm, Manner, level};
use bevy_math::{Vec2, Vec3, vec2, vec3};

/// Her head against that of the cock.
const HEAD: f32 = 0.80;
/// Her wing against his.
const WING: f32 = 0.86;

const fn less<const M: usize, const N: usize>(all: &[[f32; N]], by: f32) -> [[f32; N]; M] {
    assert!(all.len() == M);
    let mut out = [[0.0; N]; M];
    let mut i = 0;
    while i < M {
        let mut k = 0;
        while k < N {
            out[i][k] = all[i][k] * by;
            k += 1;
        }
        i += 1;
    }
    out
}

const COMB: Trace = &[
    [6.0, 5.0], [7.4, 8.6], [5.8, 12.4], [3.6, 11.4], [2.0, 16.2], [-0.4, 14.6], [-2.6, 20.4],
    [-5.0, 17.4], [-7.4, 23.0], [-9.8, 19.0], [-12.6, 22.2], [-14.2, 18.2], [-18.0, 19.0],
    [-17.0, 14.0], [-10.0, 9.0], [0.0, 5.0],
];

const WATTLE: Trace = &[
    [2.0, -2.6], [2.6, -8.0], [1.4, -13.6], [-1.6, -17.4], [-5.8, -18.4], [-9.6, -15.0],
    [-11.0, -9.4], [-9.4, -4.4], [-4.0, -1.8],
];

const LOBE: Trace = &[
    [-27.6, 2.4], [-24.0, 2.2], [-21.6, -1.6], [-21.4, -6.0], [-23.6, -8.6], [-26.8, -6.4],
    [-28.8, -1.8],
];

static HEN_FOWL: Fowl = Fowl {
    bare: &[
        [0.7, -12.3, 16.0, 7.8, 11.6],
        [0.3, -18.0, 22.0, 9.8, 13.4],
        [-0.5, -23.8, 23.0, 13.6, 14.1],
        [-3.5, -31.0, 19.5, 16.5, 13.0],
        [-13.0, -40.5, 14.0, 14.5, 12.0],
        [-30.0, -47.0, 12.0, 13.0, 11.0],
        [-47.0, -51.0, 12.0, 13.0, 11.0],
        [-70.0, -55.0, 13.0, 15.0, 13.0],
        [-92.0, -61.0, 16.0, 22.0, 18.0],
        [-135.0, -78.0, 27.0, 41.0, 32.0],
        [-173.0, -104.0, 34.0, 48.0, 38.0],
        [-203.0, -132.0, 35.0, 49.0, 39.5],
        [-228.0, -162.0, 36.0, 50.0, 40.5],
        [-248.0, -190.0, 36.5, 48.5, 41.0],
        [-262.0, -212.0, 30.0, 36.0, 35.0],
        [-272.0, -230.0, 19.0, 20.0, 23.0],
        [-278.0, -242.0, 4.0, 4.0, 5.0],
    ],
    flaps: &[
        Flap {
            rim: COMB,
            out: &[[0.0, 0.0], [70.0, 0.0]],
            pair: false,
            thick: &[[0.0, 0.9], [2.0, 1.3], [10.0, 2.2]],
            grain: [1.05, 0.22],
            fold: [0.14, 7.0],
            paint: blood,
        },
        Flap {
            rim: WATTLE,
            out: &[[-20.0, 8.4], [-10.0, 8.0], [-2.0, 6.6]],
            pair: true,
            thick: &[[0.0, 0.9], [3.0, 1.3], [8.0, 1.6]],
            grain: [1.05, 0.16],
            fold: [0.24, 3.0],
            paint: blood,
        },
        Flap {
            rim: LOBE,
            out: &[[-10.0, 14.6], [4.0, 13.2]],
            pair: true,
            thick: &[[0.0, 0.8], [2.0, 1.2], [6.0, 1.7]],
            grain: [1.8, 0.05],
            fold: [0.18, 1.8],
            paint: lobe,
        },
    ],
    cut,
    train: &[
        // Two walls of blunt feathers that lean together.
        Fan {
            from: &[
                [-196.0, -178.0, 4.0],
                [-207.0, -138.0, 6.0],
                [-222.0, -98.0, 8.0],
                [-245.0, -62.0, 9.0],
            ],
            to: &[
                [-204.0, -222.0, 9.0],
                [-232.0, -236.0, 20.0],
                [-264.0, -251.0, 27.0],
                [-300.0, -268.0, 31.0],
            ],
            many: 9,
            half: [18.0, 16.0],
            kind: TAIL,
            tip: 0.16,
            lean: [0.10, 0.55],
            open: 0.75,
        },
        // Their coverts, brown again.
        Fan {
            from: &[
                [-186.0, -168.0, 9.0],
                [-196.0, -150.0, 13.0],
                [-211.0, -132.0, 15.0],
                [-228.0, -120.0, 16.0],
            ],
            to: &[
                [-192.0, -226.0, 20.0],
                [-208.0, -240.0, 28.0],
                [-226.0, -252.0, 33.0],
                [-244.0, -264.0, 35.0],
            ],
            many: 8,
            half: [11.0, 11.0],
            kind: COVERT,
            tip: 0.40,
            lean: [0.20, 0.55],
            open: 0.75,
        },
    ],
    sheen: |s| match s.kind {
        TAIL => vec2(520.0, 0.002 * s.own),
        _ => Vec2::ZERO,
    },
    glow: |_| Vec3::ZERO,
    spur: [0.0, 0.0],
};

fn cut(q: f32, r: f32) -> Option<Cut> {
    let r = r.abs();
    if q < 0.18 {
        return None;
    }
    // Long narrow hackles, then rounder feathers that hang loose at the end.
    let cape = 0.95 - 0.35 * smooth(1.5, 2.4, r);
    let body = smooth(cape - 0.12, cape + 0.12, q);
    let long = level(
        &[[0.18, 9.0], [0.35, 20.0], [0.6, 38.0], [0.9, 50.0], [1.3, 46.0], [2.0, 52.0], [2.6, 58.0], [3.2, 46.0]],
        q,
    );
    let down = smooth(2.1, 2.6, q) * smooth(1.6, 2.2, r);
    Some(Cut {
        comb: 1.0,
        lock: 0.0,
        long,
        half: (1.1 + 0.055 * long) * (1.0 - body) + 0.135 * long * body,
        point: 0.85 - 0.45 * body - 0.4 * down,
        loose: 0.52 + 0.18 * body + 0.3 * down,
        fall: 0.45 * smooth(0.5, 1.2, q) * smooth(0.05, 0.7, r) * smooth(2.4, 1.6, r),
        lift: 1.2 + 0.050 * long + 3.0 * down,
        base: 0.3 + 6.0 * smooth(0.75, 1.0, q) * smooth(0.35, 1.0, r) * smooth(1.9, 1.5, r),
    })
}

const DARK: Vec3 = Vec3::new(0.0110, 0.0088, 0.0075);

fn paint(s: Spot) -> Vec3 {
    let tone = 0.78 + 0.44 * s.own;
    let shaft = smooth(0.13, 0.03, s.v.abs());
    let edge = smooth(0.45, 0.95, s.v.abs());
    // Fine brown pepper, in bands that follow the barbs.
    let run = spots(vec2(4.0 * s.u + 61.0 * s.own, 5.0 * s.v.abs() - 5.0 * s.u));
    let red = vec3(0.270, 0.078, 0.024);
    let buff = vec3(0.470, 0.255, 0.130);
    match s.kind {
        TAIL => {
            let c = DARK.lerp(vec3(0.150, 0.048, 0.016), 0.7 * smooth(0.15, 0.7, run) * edge);
            c * tone
        }
        QUILL | HAND_QUILL => {
            DARK.lerp(vec3(0.330, 0.165, 0.078), 0.85 * smooth(0.45, 0.92, -s.v)) * 1.5 * tone
        }
        ARM_QUILL => DARK.lerp(buff, 0.75 * smooth(0.35, 0.9, s.v + 0.2 * run)) * 1.2 * tone,
        TERTIAL => red.lerp(DARK, 0.45 + 0.45 * smooth(-0.2, 0.6, run - 0.5 * edge)).lerp(buff, 0.55 * smooth(0.6, 0.97, s.v.abs())) * tone,
        COVERT | UPPER_COVERT => {
            // Each its own brown, dusky in the middle of the vane.
            let c = red.lerp(buff, 0.02 + 0.36 * s.own * s.own + 0.30 * edge + 0.75 * shaft);
            let c = c * (1.0 - 0.45 * smooth(0.55, 0.15, s.v.abs()) * (1.0 - shaft) * smooth(0.0, 0.6, run));
            c * tone * (1.0 + 0.14 * run)
        }
        LINING => vec3(0.200, 0.120, 0.070) * tone,
        THIGH => vec3(0.330, 0.190, 0.100) * tone,
        _ => {
            let tone = tone * (1.0 + 0.12 * run);
            let neck = vec3(0.330, 0.058, 0.0125);
            // Her breast is pale, her back brown, each feather with a pale
            // shaft.
            let front = smooth(1.55, 2.35, s.r.abs()) * smooth(0.45, 0.95, s.q);
            let back = red.lerp(buff, 0.16 + 0.34 * s.own + 0.45 * shaft);
            let breast = vec3(0.440, 0.225, 0.110).lerp(vec3(0.640, 0.460, 0.290), smooth(0.2, 0.9, s.u));
            let body = back.lerp(breast, front);
            let low = smooth(0.62, 0.98, s.q + 0.22 * (s.own - 0.5));
            let hackle = neck * (1.0 - 0.45 * shaft) + buff * 0.16 * edge;
            hackle.lerp(body, low) * (0.62 + 0.38 * smooth(0.10, 0.55, s.u)) * tone
        }
    }
}

fn hen_horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    // Yellower than his, and dusky on the ridge only.
    let cloud = clouds(vec2(q.z, q.y) * 0.4);
    let c = horn(q / HEAD, h, upper);
    c.lerp(vec3(0.520, 0.290, 0.085), 0.62) * (1.0 + 0.06 * cloud)
}

fn hen_skin(q: Vec3) -> (Vec3, f32) {
    let (c, high) = skin(q / HEAD);
    // Less blood: pale red, towards flesh behind the eye.
    let pale = vec3(0.470, 0.165, 0.110);
    (c.lerp(pale, 0.22 + 0.45 * smooth(-18.0, -30.0, q.z)), high)
}

fn hen_hair(q: Vec3) -> Hair {
    let mut one = hair(q / HEAD);
    one.long *= HEAD;
    one
}

static ARM: Arm = Arm {
    shoulder: vec3(33.0, -6.0, -144.0),
    front: &less::<7, 2>(COCK.arm.front, WING),
    thick: &less::<5, 2>(COCK.arm.thick, WING),
    chord: COCK.arm.chord * WING,
    elbow: COCK.arm.elbow * WING,
    wrist: COCK.arm.wrist * WING,
    tips: COCK.arm.tips * WING,
    size: COCK.arm.size * WING,
};

pub static HEN: Kind = Kind {
    name: "hen",
    stand: Shape {
        line: &[
            [0.7, -12.3, 16.0, 7.8, 11.6],
            [0.3, -18.0, 22.0, 9.8, 13.4],
            [-0.5, -23.8, 23.5, 14.4, 14.1],
            [-3.5, -31.0, 23.0, 21.0, 15.5],
            [-13.0, -40.5, 24.0, 26.0, 20.0],
            [-30.0, -47.0, 31.0, 31.0, 26.0],
            [-47.0, -51.0, 37.0, 36.0, 31.0],
            [-70.0, -55.0, 44.0, 43.0, 37.0],
            [-92.0, -61.0, 51.0, 50.0, 44.0],
            [-135.0, -78.0, 67.0, 72.0, 54.0],
            [-173.0, -104.0, 82.0, 86.0, 60.0],
            [-203.0, -132.0, 80.0, 88.0, 62.0],
            [-228.0, -162.0, 63.0, 80.0, 60.0],
            [-248.0, -190.0, 47.0, 56.0, 50.0],
            [-262.0, -212.0, 32.0, 36.0, 36.0],
            [-272.0, -230.0, 17.0, 18.0, 20.0],
            [-278.0, -242.0, 6.0, 6.0, 7.0],
        ],
        marks: [185.0, 300.0, 350.0],
        bow: 0.0,
    },
    fly: Shape {
        line: &[
            [2.4, -14.0, 14.2, 11.0, 11.6],
            [1.6, -24.0, 17.0, 15.5, 13.6],
            [-1.0, -38.0, 18.5, 20.0, 16.0],
            [-8.6, -61.9, 24.1, 27.5, 21.5],
            [-20.6, -91.2, 36.1, 41.3, 32.7],
            [-32.7, -125.6, 49.9, 56.8, 46.4],
            [-39.6, -163.4, 56.8, 65.4, 54.2],
            [-43.0, -210.7, 56.8, 65.4, 55.0],
            [-43.0, -254.6, 49.9, 55.0, 48.2],
            [-39.6, -290.7, 37.8, 39.6, 37.8],
            [-34.4, -318.2, 24.1, 24.1, 27.5],
            [-29.2, -338.8, 12.0, 12.0, 17.2],
            [-25.8, -354.3, 4.3, 4.3, 8.6],
        ],
        marks: [112.0, 284.0, 331.0],
        bow: 0.05,
    },
    bill: Bill {
        ridge: &less::<9, 2>(COCK.bill.ridge, HEAD),
        mouth: &less::<7, 2>(COCK.bill.mouth, HEAD),
        lip: &less::<6, 2>(COCK.bill.lip, HEAD),
        under: &less::<6, 2>(COCK.bill.under, HEAD),
        gape: &less::<4, 2>(COCK.bill.gape, HEAD),
        bare: &[
            [2.4, 6.4], [-1.6, 7.7], [-5.0, 8.8], [-9.9, 12.2], [-15.8, 13.6], [-20.6, 12.6],
            [-24.0, 9.6], [-26.6, 5.2], [-28.4, 1.0], [-28.8, -4.0], [-26.4, -8.8],
            [-22.0, -11.4], [-14.4, -11.6], [-7.2, -8.6], [0.0, -4.8], [2.4, -3.7],
        ],
        root: &less::<7, 2>(COCK.bill.root, HEAD),
        wide: &less::<7, 2>(COCK.bill.wide, HEAD),
        eye: vec2(9.6, -16.2),
        jaw: 11.2,
        horn: hen_horn,
        cut: |q, h, upper| carve(q / HEAD, h, upper),
        skin: hen_skin,
        ..COCK.bill
    },
    ball: 7.7,
    open: 4.35,
    iris: vec3(0.480, 0.090, 0.004),
    plumes: &[
        [0.0, 4.0],
        [0.2, 9.0],
        [0.5, 20.0],
        [1.0, 32.0],
        [1.5, 38.0],
        [2.2, 44.0],
        [3.0, 42.0],
        [4.0, 34.0],
    ],
    shut: Shut {
        bend: 152.0,
        long: 246.0,
        top: &[[0.0, 1.00], [0.3, 0.92], [0.6, 1.05], [1.0, 1.60]],
        low: &[[0.0, 1.95], [0.25, 2.30], [0.6, 2.55], [1.0, 2.60]],
        hand: 178.0,
        arm: 154.0,
        lance: 0.95,
        small: 0.80,
        droop: 0.0,
    },
    arm: &ARM,
    reach: &less::<5, 2>(COCK.reach, WING),
    hand: &[110.0, 115.0, 122.0, 129.0, 136.0, 139.0, 138.0, 129.0, 114.0, 90.0],
    arms: (15, [107.0, 102.0]),
    tail: Tail {
        long: [120.0, 112.0],
        ..COCK.tail
    },
    legs: Legs {
        hip: vec3(28.0, -190.0, -112.0),
        hock: vec3(25.0, -287.0, -150.0),
        foot: vec3(27.0, -361.0, -124.0),
        thick: 5.1,
        toe: 49.0,
        make: &Foot {
            plate: vec3(0.300, 0.250, 0.120),
            grain: vec3(0.230, 0.190, 0.090),
            line: vec3(0.130, 0.105, 0.050),
            joint: vec3(0.310, 0.255, 0.130),
            claw: 1.7,
            ..*COCK.legs.make
        },
        tucked: 285.0,
        ..COCK.legs
    },
    paint,
    manner: Manner {
        span: 0.597,
        ..COCK.manner
    },
    face: Face {
        hair: Some(hen_hair),
        sheen: 0.3,
        ..COCK.face
    },
    fowl: Some(&HEN_FOWL),
    ..COCK
};
