//! The double-crested cormorant: black with a bronze back, an orange throat and
//! eyes of green glass. Its outline is measured from photographs in the public
//! domain (iNaturalist 767020088 and 421745330, CC0), the sizes are AVONET's.
//! Nothing of the pictures is in here but the measures.

use crate::beak::{Bill, Lid, clouds, pebbles, seam, sheets, stubs, within};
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

const BLACK: Vec3 = Vec3::new(0.0135, 0.0130, 0.0135);
const BRONZE: Vec3 = Vec3::new(0.056, 0.049, 0.039);
const ORANGE: Vec3 = Vec3::new(0.78, 0.270, 0.012);

fn paint(s: Spot) -> Vec3 {
    let tone = 0.88 + 0.24 * s.own;
    // Every feather of back and wing is bronze within a black hem.
    let hem = smooth(0.52, 0.80, s.v.abs().max(1.15 * s.u - 0.15));
    let scale = (BRONZE * tone).lerp(BLACK * 0.7, hem);
    let green = vec3(0.0110, 0.0165, 0.0155);
    match s.kind {
        MANTLE | COVERT => scale,
        UPPER_COVERT => scale.lerp(BLACK, 0.7 * smooth(0.72, 0.9, s.q)),
        TERTIAL | ARM_QUILL if !s.below => (BRONZE * 0.6 * tone).lerp(BLACK, 0.4 + 0.6 * hem),
        HAND_QUILL | QUILL | TAIL | ARM_QUILL | TERTIAL => BLACK * if s.below { 2.2 } else { 1.1 },
        LINING => BLACK * 1.5 * tone,
        _ => {
            let neck = smooth(1.2, 0.7, s.q);
            // Silver flecks where the tips catch the light.
            let fleck = smooth(0.55, 0.95, s.u) * smooth(0.5, 0.1, s.v.abs());
            BLACK.lerp(green, 0.6) * tone * (1.0 + 0.25 * neck)
                + vec3(0.110, 0.108, 0.100) * fleck * (0.4 + 0.9 * s.own)
        }
    }
}

/// A dark plate over the ridge, clouded horn on the sides, a nail as brown as
/// a cow's horn, and a lower half the colour of peaches.
fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let wear = sheets(q);
    let cloud = 1.3 * clouds(vec2(q.z * 0.26, q.y * 0.30 + 2.0));
    // Old horn peels off in white curls.
    let peel = peeled(q);
    let c = if upper {
        let above = q.y - level(PLATE, q.z);
        let side = vec3(0.340, 0.295, 0.245)
            .lerp(vec3(0.105, 0.110, 0.115), smooth(-0.2, 0.7, cloud))
            .lerp(
                vec3(0.42, 0.27, 0.13),
                0.55 * smooth(0.1, 0.9, -cloud) * smooth(16.0, 0.0, q.z),
            );
        let ridge = vec3(0.020, 0.021, 0.026) * (1.0 + 0.4 * wear);
        let nail = vec3(0.150, 0.125, 0.092) * (1.0 + 0.10 * wear);
        let nail = nail.lerp(vec3(0.045, 0.040, 0.036), smooth(-1.0, -9.0, q.y));
        side.lerp(ridge, smooth(-0.25, 0.25, above))
            .lerp(nail, nailed(q))
    } else {
        let peach = vec3(0.60, 0.400, 0.200) * (1.0 + 0.08 * wear);
        let blue = vec3(0.155, 0.150, 0.150);
        // Blotches hang down from the edge of the mouth.
        let blot = smooth(0.05, 0.55, cloud + 1.2 * smooth(0.55, 0.0, h) - 0.65);
        let tip = vec3(0.36, 0.285, 0.225).lerp(blue, 0.5 * smooth(0.3, 0.0, h));
        peach
            .lerp(blue, 0.85 * blot)
            .lerp(tip, smooth(43.5, 45.5, q.z))
            .lerp(ORANGE, smooth(15.0, -2.0, q.z + 4.0 * cloud))
    };
    c.lerp(
        vec3(0.62, 0.60, 0.55),
        0.20 * peel * smooth(44.0, 38.0, q.z) * smooth(12.0, 18.0, q.z),
    ) * (1.0 - 0.6 * smooth(0.09, 0.0, h))
}

/// The seam between the plate of the ridge and those of the sides.
const PLATE: &[[f32; 2]] = &[
    [-8.0, 9.6],
    [0.0, 8.6],
    [5.0, 6.4],
    [21.6, 4.7],
    [30.0, 4.4],
    [36.0, 5.0],
    [42.0, 6.8],
];

/// Old horn cracks across and lifts in thin white edges.
fn peeled(q: Vec3) -> f32 {
    let at = q.z * 0.21 + 0.32 * clouds(vec2(q.z * 0.05, q.y * 0.11)) + 0.03 * q.y;
    let own = spots(vec2(at.round() * 5.1, 2.0));
    seam(at - at.round(), 0.055) * smooth(-0.3, 0.3, own + clouds(vec2(q.z * 0.2, q.y * 0.6 + 6.0)))
}

/// How far on the nail it is.
fn nailed(q: Vec3) -> f32 {
    smooth(
        -0.4,
        0.4,
        q.z - level(&[[-9.0, 41.0], [2.4, 44.5], [4.6, 38.0], [7.6, 41.5]], q.y),
    )
}

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let wear = 0.05 * sheets(q);
    let crack = 0.10 * peeled(q);
    let edge = 0.45 * smooth(0.14, 0.0, h) + wear;
    if upper {
        let on = nailed(q);
        let rim = 4.0 * on * (1.0 - on);
        // The nail stands a little proud of the plates it holds.
        edge + 0.62 * seam(q.y - level(PLATE, q.z), 0.8) * (1.0 - on)
            + 0.22 * seam(q.y - level(PLATE, q.z) + 2.7, 0.6) * smooth(38.0, 30.0, q.z)
            + 0.28 * rim
            - 0.16 * on
            + crack * (1.0 - on)
    } else {
        edge + 0.18 * seam(q.z - 44.5, 0.5) + crack
    }
}

/// An orange stripe to over the eye, a brown lore full of stubs, and the
/// orange, wrinkled skin of the throat.
fn skin(q: Vec3) -> (Vec3, f32) {
    let p = vec2(q.z, q.y);
    let grain = pebbles(p + 0.5 * spots(p * 0.7), 0.68);
    let wrinkle = spots(vec2(q.z * 0.35 + 0.25 * q.y, q.y * 1.5 - 0.1 * q.z));
    let mouth = q.y - level(MOUTH, q.z);
    let orange = ORANGE * (0.66 + 0.34 * grain) * (1.0 + 0.18 * wrinkle);
    let stripe = smooth(-0.5, 0.7, within(STRIPE, p) + 0.5 * spots(p * 0.9));
    let lore = smooth(-29.5, -25.5, q.z + 0.4 * mouth) * smooth(0.6, 1.6, mouth) * (1.0 - stripe);
    let stub = stubs(p, 1.35) * smooth(-0.6, 0.4, within(STRIPE, p).abs() - 0.8);
    let above = smooth(
        0.0,
        1.6,
        q.y - level(
            &[[-41.0, 21.0], [-24.9, 17.2], [-8.0, 11.0], [0.0, 8.0]],
            q.z,
        ),
    );
    let brown = vec3(0.115, 0.080, 0.062) * (0.55 + 0.6 * grain);
    // Black, close stubs all round the eye but ahead of it.
    let eye = p - vec2(-32.4, 11.7);
    let round = smooth(-0.8, 0.6, 8.2 - eye.length() + 1.2 * clouds(p * 0.4))
        .max(smooth(-31.0, -34.5, q.z) * smooth(2.2, 4.4, mouth + 1.2 * clouds(p * 0.35)))
        * (1.0 - stripe);
    let mut c = orange.lerp(brown, 0.92 * lore);
    c = c.lerp(
        vec3(0.035, 0.022, 0.015) * (0.5 + 0.8 * grain),
        0.94 * round,
    );
    c = c.lerp(
        vec3(0.012, 0.011, 0.012),
        0.95 * stub * lore.max(above).max(0.25 * stripe),
    );
    c = c.lerp(vec3(0.020, 0.018, 0.018), 0.85 * above * (1.0 - stripe));
    // Horn of the lower jaw reaches back into the skin, and under its bone the
    // pouch hangs in darker folds.
    let bone = q.y
        - level(
            &[[-49.0, -19.0], [-28.0, -13.0], [-19.0, -10.6], [0.0, -9.6]],
            q.z,
        );
    let horn = smooth(-19.0, -8.0, q.z + 2.0 * wrinkle)
        * smooth(0.3, -0.3, mouth)
        * smooth(-0.4, 0.4, bone);
    c = c.lerp(vec3(0.60, 0.350, 0.100), 0.8 * horn);
    c *= 1.0 - 0.45 * smooth(0.3, -0.8, bone);
    let high = (0.10 * grain + 0.14 * wrinkle) * (1.0 - 0.8 * horn)
        + 0.30 * smooth(-0.6, 0.6, bone)
        + 0.10 * stub * lore.max(above);
    (c, high)
}

const MOUTH: &[[f32; 2]] = &[
    [-52.3, -5.6],
    [-36.5, -2.7],
    [-19.9, 0.3],
    [-7.5, 0.7],
    [5.0, -0.1],
];
const STRIPE: &[[f32; 2]] = &[
    [-4.8, 10.3],
    [-11.6, 12.9],
    [-19.9, 15.9],
    [-26.5, 18.8],
    [-26.5, 11.6],
    [-19.9, 10.5],
    [-11.6, 9.0],
    [-6.5, 8.9],
];

static ARM: Arm = Arm {
    shoulder: vec3(36.0, 8.0, -235.0),
    front: &[
        [-40.0, 38.0],
        [40.0, 8.0],
        [140.0, -20.0],
        [215.0, -42.0],
        [270.0, -46.0],
        [310.0, -34.0],
        [345.0, -12.0],
        [370.0, 8.0],
    ],
    thick: &[
        [-40.7, 26.0],
        [74.0, 19.5],
        [166.5, 13.0],
        [259.0, 7.8],
        [370.0, 2.6],
    ],
    chord: 100.0,
    elbow: 140.0,
    wrist: 270.0,
    tips: 370.0,
    size: 0.474,
};

pub static DOUBLE_CRESTED: Kind = Kind {
    name: "double-crested cormorant",
    who: foreplay_eyes::AnimalEye::Cormorant,
    stand: Shape {
        line: &[
            [2.3, -27.9, 28.9, 16.2, 17.8],
            [-0.4, -43.4, 39.8, 16.1, 19.0],
            [-7.4, -56.6, 53.9, 12.9, 19.0],
            [-16.2, -64.1, 68.0, 9.7, 18.7],
            [-25.1, -66.8, 57.3, 11.3, 18.4],
            [-42.6, -66.5, 40.1, 14.9, 18.4],
            [-66.0, -63.7, 26.2, 19.2, 18.8],
            [-94.0, -58.0, 20.0, 24.0, 20.0],
            [-126.0, -50.0, 24.0, 30.0, 24.0],
            [-156.0, -50.0, 34.0, 44.0, 34.0],
            [-188.0, -66.0, 48.0, 60.0, 47.0],
            [-226.0, -92.0, 55.0, 73.0, 55.0],
            [-270.0, -122.0, 57.0, 78.0, 58.0],
            [-316.0, -152.0, 53.0, 76.0, 57.0],
            [-360.0, -182.0, 43.0, 62.0, 50.0],
            [-398.0, -210.0, 30.0, 40.0, 40.0],
            [-428.0, -234.0, 17.0, 20.0, 30.0],
            [-455.0, -262.0, 8.0, 8.0, 24.0],
            [-492.0, -310.0, 5.0, 4.0, 30.0],
            [-520.0, -350.0, 3.0, 3.0, 34.0],
        ],
        marks: [212.0, 500.0, 552.0],
        bow: 0.05,
    },
    fly: Shape {
        line: &[
            [1.8, -26.7, 27.0, 16.5, 17.6],
            [1.7, -41.3, 32.0, 19.1, 18.4],
            [0.5, -55.8, 33.8, 20.9, 18.3],
            [-6.2, -70.3, 28.5, 21.7, 18.0],
            [-13.3, -84.7, 22.1, 24.3, 18.1],
            [-18.0, -99.2, 17.4, 32.2, 18.5],
            [-21.6, -113.6, 16.7, 33.9, 19.1],
            [-14.0, -140.0, 21.0, 24.0, 21.0],
            [-18.0, -180.0, 28.0, 32.0, 28.0],
            [-20.0, -220.0, 38.0, 46.0, 41.0],
            [-20.0, -265.0, 47.0, 60.0, 55.0],
            [-21.0, -320.0, 51.0, 66.0, 61.0],
            [-22.0, -380.0, 47.0, 60.0, 59.0],
            [-23.0, -435.0, 37.0, 45.0, 50.0],
            [-24.0, -485.0, 24.0, 27.0, 38.0],
            [-25.0, -525.0, 11.0, 12.0, 28.0],
            [-26.0, -560.0, 6.0, 6.0, 28.0],
            [-28.0, -620.0, 4.0, 4.0, 38.0],
            [-30.0, -700.0, 2.5, 2.5, 46.0],
        ],
        marks: [195.0, 470.0, 530.0],
        bow: 0.02,
    },
    bill: Bill {
        ridge: &[
            [-12.0, 18.2],
            [-6.4, 15.0],
            [-0.8, 11.9],
            [4.8, 10.0],
            [10.4, 8.8],
            [16.0, 8.0],
            [21.6, 7.3],
            [27.2, 6.9],
            [32.8, 6.7],
            [38.4, 7.0],
            [43.9, 7.4],
            [49.4, 6.4],
            [54.1, 3.3],
            [57.3, -1.3],
            [59.2, -6.6],
            [58.1, -12.0],
        ],
        mouth: &[
            [-12.0, 0.5],
            [-6.4, 0.6],
            [-0.8, 0.3],
            [4.8, -0.1],
            [10.4, -0.2],
            [16.0, -0.4],
            [21.6, -0.5],
            [27.2, -0.4],
            [32.8, -0.2],
            [38.4, -0.0],
            [43.9, 1.6],
            [48.2, 1.4],
            [52.0, -0.5],
            [54.9, -3.8],
            [56.6, -7.8],
            [57.9, -12.0],
        ],
        lip: &[
            [-12.0, 0.3],
            [-6.5, 0.4],
            [-1.1, 0.0],
            [4.4, -0.3],
            [9.8, -0.5],
            [15.3, -0.6],
            [20.8, -0.7],
            [26.2, -0.7],
            [31.7, -0.5],
            [37.2, -0.4],
            [42.6, -0.4],
            [45.8, -0.3],
            [48.9, -0.5],
            [51.8, -1.5],
            [54.3, -3.4],
            [56.3, -5.8],
        ],
        under: &[
            [-12.0, -12.0],
            [-6.5, -10.9],
            [-1.1, -9.9],
            [4.4, -8.8],
            [9.8, -8.4],
            [15.3, -8.1],
            [20.8, -7.7],
            [26.2, -7.4],
            [31.7, -7.1],
            [37.2, -6.9],
            [42.6, -7.3],
            [45.4, -7.7],
            [48.1, -7.8],
            [50.9, -7.7],
            [53.7, -7.6],
            [56.3, -6.8],
        ],
        gape: &[
            [-52.3, -5.6],
            [-47.3, -4.5],
            [-36.5, -2.7],
            [-28.2, -0.6],
            [-19.9, 0.3],
            [-7.5, 0.7],
            [5.0, -0.1],
        ],
        bare: &[
            [0.0, 12.1],
            [-7.5, 13.8],
            [-15.8, 16.1],
            [-20.8, 18.1],
            [-24.9, 20.4],
            [-29.9, 21.4],
            [-35.7, 20.8],
            [-39.8, 17.9],
            [-41.7, 12.1],
            [-41.1, 7.1],
            [-40.7, 4.2],
            [-45.7, 2.2],
            [-49.0, -1.2],
            [-52.7, -5.3],
            [-50.2, -7.8],
            [-49.0, -13.0],
            [-47.0, -19.0],
            [-43.5, -25.0],
            [-38.0, -28.5],
        ],
        root: &[
            [-99.0, -11.0],
            [0.0, -10.0],
            [3.0, -7.5],
            [8.0, -7.0],
            [12.0, 0.0],
        ],
        wide: &[
            [-30.0, 10.0],
            [-8.0, 8.5],
            [6.0, 7.0],
            [20.0, 5.0],
            [40.0, 3.6],
            [54.0, 2.5],
            [58.5, 0.3],
        ],
        eye: vec2(11.7, -32.4),
        jaw: 99.0,
        horn,
        cut,
        skin,
        clear: 0.25,
        wear: 1.0,
    },
    ball: 7.6,
    open: 4.9,
    iris: vec3(0.020, 0.245, 0.170),
    pupil: 0.21,
    fleck: (vec3(0.055, 0.36, 0.27), 0.55),
    lid: Lid {
        ring: vec3(0.008, 0.010, 0.015),
        bead: vec3(0.17, 0.36, 0.62),
        beads: 25.0,
        bold: 1.0,
        fat: 0.27,
        corners: [0.0, 0.0],
        shade: 0.035,
        almond: [0.0, 1.0],
    },
    plumes: &[
        [0.0, 4.0],
        [0.15, 5.5],
        [0.7, 9.0],
        [1.0, 16.0],
        [1.5, 30.0],
        [2.0, 36.0],
        [3.0, 34.0],
        [4.0, 30.0],
    ],
    slim: 0.27,
    bare: |_, _| -1.0,
    brow: 1.0,
    throat: 0.0,
    sleek: 0.8,
    crest: [0.0, 0.01, 0.0],
    shut: Shut {
        bend: 232.0,
        long: 335.0,
        top: &[[0.0, 0.46], [0.1, 0.24], [0.55, 0.2], [1.0, 0.26]],
        low: &[
            [0.0, 1.7],
            [0.15, 1.86],
            [0.35, 1.74],
            [0.7, 1.42],
            [1.0, 1.1],
        ],
        hand: 262.0,
        arm: 185.0,
        lance: 0.15,
        small: 1.0,
        droop: 0.0,
    },
    arm: &ARM,
    reach: &[
        [-40.0, 118.0],
        [110.0, 114.0],
        [270.0, 98.0],
        [330.0, 74.0],
        [370.0, 54.0],
    ],
    hand: &[
        150.0, 157.0, 166.0, 177.0, 190.0, 203.0, 213.0, 218.0, 212.0, 186.0,
    ],
    arms: (18, [136.0, 124.0]),
    fingers: 0.55,
    tail: Tail {
        pairs: 6,
        long: [162.0, 112.0],
        half: 16.0,
        fan: 0.36,
        rest: 0.0,
    },
    legs: Legs {
        hip: vec3(30.0, -372.0, -150.0),
        hock: vec3(32.0, -432.0, -152.0),
        foot: vec3(34.0, -492.0, -130.0),
        thick: 5.6,
        toe: 88.0,
        make: &Foot {
            toes: &[
                Toe {
                    turn: -1.32,
                    long: 0.46,
                    fat: 0.78,
                    bones: &[1.0],
                    web: 1.0,
                },
                Toe {
                    turn: -0.66,
                    long: 0.64,
                    fat: 0.90,
                    bones: &[0.55, 0.45],
                    web: 1.0,
                },
                Toe {
                    turn: -0.12,
                    long: 0.86,
                    fat: 0.98,
                    bones: &[0.42, 0.33, 0.25],
                    web: 1.0,
                },
                Toe {
                    turn: 0.40,
                    long: 1.0,
                    fat: 1.04,
                    bones: &[0.34, 0.25, 0.21, 0.20],
                    web: 1.0,
                },
            ],
            middle: 2,
            free: 0.0,
            cut: 0.05,
            plates: false,
            deep: 1.55,
            claw: 2.3,
            comb: true,
            grip: 0.0,
            plate: vec3(0.036, 0.036, 0.039),
            grain: vec3(0.026, 0.025, 0.026),
            line: vec3(0.006, 0.006, 0.007),
            worn: vec3(0.135, 0.130, 0.130),
            web: vec3(0.020, 0.020, 0.023),
            vein: vec3(0.034, 0.030, 0.032),
            sole: vec3(0.060, 0.050, 0.044),
            joint: vec3(0.048, 0.044, 0.043),
            horn: [vec3(0.080, 0.070, 0.060), vec3(0.018, 0.017, 0.017)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 480.0,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 14.0,
        way: &air::CORMORANT,
        span: 1.14,
        tip: [0.16, 0.256],
        busy: true,
        waves: 0.0,
        bow: 0.0,
        gaze: 0.35,
    },
    hunt: Hunt::Chase,
    draft: 0.60,
    face: Face {
        deep: 0.80,
        hackle: 0.45,
        sheen: 1.0,
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};
