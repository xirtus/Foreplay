//! The turkey vulture: a naked red head on a black ruff, brown scales on the
//! wing, silver quills from below. Outline, face and wing are measured from
//! photographs of wild ones (iNaturalist); nothing of the pictures is in here
//! but the measures.

use crate::beak::{Bill, Lid, clouds, pebbles, seam, sheets, slit, stubs};
use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    COVERT, Face, Hair, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH,
    Tail,
};
use crate::shape::spots;
use crate::webfoot::{Foot, Toe};
use crate::wing::{Arm, Manner};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_motion::animal::air;

const BLACK: Vec3 = Vec3::new(0.014, 0.013, 0.014);
const SOOT: Vec3 = Vec3::new(0.034, 0.025, 0.019);
const RIM: Vec3 = Vec3::new(0.105, 0.070, 0.045);

static ARM: Arm = Arm {
    shoulder: vec3(50.0, 10.0, -108.0),
    front: &[
        [-38.0, 50.0],
        [34.0, 14.0],
        [125.0, 6.0],
        [250.0, 2.0],
        [352.0, -14.0],
        [420.0, -24.0],
        [482.0, -12.0],
    ],
    thick: &[
        [-38.0, 34.0],
        [75.0, 25.0],
        [185.0, 17.0],
        [352.0, 10.0],
        [482.0, 3.5],
    ],
    chord: 175.0,
    elbow: 172.0,
    wrist: 352.0,
    tips: 482.0,
    size: 0.85,
};

fn paint(s: Spot) -> Vec3 {
    let tone = 0.80 + 0.40 * s.own;
    let old = smooth(0.35, 0.80, s.own);
    // Every feather of the wing has a broad brown border.
    let rim = smooth(0.62, 0.95, s.u);
    let edge = smooth(0.50, 0.92, s.v.abs()).max(rim);
    match s.kind {
        COVERT | UPPER_COVERT => SOOT.lerp(RIM, edge * (0.45 + 0.55 * old)) * tone,
        TERTIAL => SOOT.lerp(RIM, 0.20 * old + 0.60 * edge * (0.4 + 0.6 * old)) * tone,
        ARM_QUILL | HAND_QUILL | QUILL => {
            if s.below {
                // Silver from below, darker at the tips.
                let dark = smooth(0.70, 1.0, s.u);
                let grey = vec3(0.245, 0.225, 0.205) * (0.92 + 0.16 * s.own);
                grey.lerp(vec3(0.075, 0.066, 0.060), 0.8 * dark)
            } else {
                let c = SOOT.lerp(vec3(0.080, 0.062, 0.048), 0.7 * old);
                c.lerp(RIM, 0.65 * smooth(0.72, 1.0, edge)) * tone
            }
        }
        LINING => BLACK.lerp(SOOT, 0.7 * old) * tone,
        TAIL => {
            if s.below {
                vec3(0.150, 0.135, 0.122) * tone
            } else {
                SOOT.lerp(RIM, 0.30 * smooth(0.80, 1.0, edge)) * tone
            }
        }
        THIGH => BLACK.lerp(SOOT, 0.6 + 0.4 * rim) * tone,
        kind => {
            // The ruff is black with a cold gloss of blue and violet.
            let gloss = vec3(0.022, 0.030, 0.042).lerp(vec3(0.028, 0.022, 0.034), s.own);
            let ruff = smooth(1.9, 1.0, s.q);
            let c = BLACK.lerp(gloss, 0.75 * smooth(0.3, 0.8, s.u) * ruff);
            let c = c.lerp(SOOT, (1.0 - ruff) * (0.4 + 0.6 * old));
            if kind == MANTLE {
                c.lerp(RIM, 0.55 * (1.0 - ruff) * edge * old) * tone
            } else {
                c * tone
            }
        }
    }
}

/// One looks right through it.
const HOLE: [[f32; 2]; 2] = [[5.4, 14.0], [0.0, 16.9]];
const EYE: [f32; 2] = [-37.9, 17.2];

/// Ivory, a little yellow at the root, chipped and stained at the edge.
fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let wear = sheets(q);
    let c = vec3(0.800, 0.735, 0.610) * (1.0 + 0.06 * wear);
    let root = smooth(19.0, 11.0, q.z + 0.3 * (8.0 - q.y));
    let c = c.lerp(vec3(0.72, 0.50, 0.36), 0.45 * root);
    let c = c.lerp(
        vec3(0.50, 0.40, 0.28),
        0.35 * smooth(0.25, 0.8, clouds(vec2(q.z, q.y) * 0.35)),
    );
    let c = if upper { c } else { c * vec3(1.0, 0.90, 0.80) };
    // Dark flesh lines it inside the nostrils.
    let inside = slit(worn(q), HOLE[0], HOLE[1], [3.0, 4.2]);
    let c = c.lerp(vec3(0.120, 0.014, 0.018), inside);
    c * (1.0 - 0.45 * smooth(0.10, 0.0, h))
}

fn cut(q: Vec3, h: f32, _upper: bool) -> f32 {
    0.20 * smooth(0.10, 0.0, h) + 0.010 * sheets(q)
}

/// No nostril has an even rim.
fn worn(q: Vec3) -> Vec3 {
    let off = vec2(q.z, q.y) * 0.24;
    q + vec3(0.0, 0.5 * clouds(off), 0.5 * clouds(off + 5.0))
}

/// One sees the sky through its nostrils: more than 0 where.
fn through(q: Vec3) -> f32 {
    slit(worn(q), HOLE[0], HOLE[1], [1.4, 2.9]) - 0.6
}

/// The crown and the warts carry black bristles, sparse and short.
fn hair(q: Vec3) -> Hair {
    let side = vec2(q.z, q.y);
    let patch = clouds(side * 0.22);
    let crown = smooth(22.0, 31.0, q.y + 4.0 * patch) * smooth(0.0, -16.0, q.z);
    let mark = mark(side);
    let lores = smooth(1.45, 1.0, mark);
    let cheek = smooth(12.0, 7.0, q.y) * smooth(-22.0, -34.0, q.z) * 0.10;
    let back = smooth(-52.0, -66.0, q.z);
    Hair {
        many: 1.5 * crown * (1.0 - 0.6 * back) + 1.1 * lores * smooth(0.7, 1.0, mark) + cheek,
        long: 1.5 + 2.4 * crown * smooth(30.0, 38.0, q.y) + 0.4 * lores,
        way: vec2(-1.0, 0.25 + 0.5 * patch),
        stand: 0.45,
        colour: vec3(0.012, 0.010, 0.010),
    }
}

/// How far from the middle of the patch of warts before the eye: 1 at its rim.
fn mark(side: Vec2) -> f32 {
    let at = (side - vec2(-23.0, 16.5)) / vec2(5.8, 8.2);
    at.length() + 0.24 * clouds(side * 0.42)
}

/// A fold of skin by its place across, one apart: round on top with a narrow
/// crease between two.
fn fold(x: f32) -> f32 {
    let t = (x.rem_euclid(1.0) - 0.5).abs() * 2.0;
    1.0 - t.powf(3.2)
}

/// Naked skin: smooth, thin and red over the bill, in uneven folds round the
/// back of the head, with stubble on the crown and white warts before the eye.
fn skin(q: Vec3) -> (Vec3, f32) {
    let side = vec2(q.z, q.y);
    let eye = side - vec2(EYE[0], EYE[1]);
    let far = eye.length();
    let cloud = clouds(side * 0.13);
    let small = clouds(side * 0.55 + 4.0);
    let fine = spots(side * 2.3) + 0.6 * spots(side * 5.1 + 3.0);
    let mut c = vec3(0.385, 0.040, 0.045)
        .lerp(vec3(0.46, 0.105, 0.110), smooth(0.0, 0.8, cloud))
        .lerp(vec3(0.27, 0.022, 0.030), 0.75 * smooth(0.0, 0.8, small));
    // Rose and shining over the nose.
    let nose = smooth(-20.0, -6.0, q.z);
    c = c.lerp(vec3(0.47, 0.075, 0.085) * (1.0 + 0.12 * cloud), 0.75 * nose);
    // Folds lie round the back of the head and over the crown. They run into
    // one another, fade and come again, and no two are as wide.
    let behind = smooth(
        4.0,
        -9.0,
        eye.x + 0.45 * eye.y.min(0.0) - 0.15 * eye.y.max(0.0),
    );
    let behind = behind * smooth(8.5, 15.0, far);
    let angle = eye.y.atan2(-eye.x);
    let wave = far
        + 3.2 * clouds(side * 0.055 + 7.0)
        + 0.9 * clouds(vec2(angle * 1.7, far * 0.10))
        + 0.28 * clouds(side * 0.40);
    let nape = smooth(11.0, 25.0, -eye.x + 0.25 * eye.y + 3.0 * cloud);
    let broad = fold(wave / (2.25 - 0.5 * nape));
    let deep = smooth(-0.5, 0.6, clouds(vec2(angle * 2.1 + 3.0, far * 0.24)));
    let thin = fold((wave + 0.35 * small) / 0.92 + 0.3);
    let beads = spots(vec2(angle * far * 0.9, wave * 0.6));
    // Mauve and grey towards the nape.
    let grey = vec3(0.135, 0.062, 0.098).lerp(vec3(0.055, 0.040, 0.066), smooth(-0.3, 0.6, cloud));
    c = c.lerp(grey, 0.88 * nape);
    c = c.lerp(
        vec3(0.38, 0.25, 0.32),
        0.34 * nape * broad * smooth(-0.2, 0.6, beads),
    );
    let crease = behind * (1.0 - broad).powf(1.3) * (0.35 + 0.65 * deep);
    c *= 1.0 - 0.90 * crease;
    c *= 1.0 - 0.22 * behind * (1.0 - thin);
    let mut high = behind * (1.20 * (broad - 0.6) * (0.35 + 0.65 * deep) + 0.10 * thin)
        + 0.14 * behind * broad * beads;
    // Elsewhere it is crossed by fine wrinkles.
    let turn = 1.4 * clouds(side * 0.10 + 2.0);
    let line = vec2(turn.cos(), turn.sin());
    let along = vec2(line.dot(side), line.perp_dot(side));
    let web = spots(vec2(along.x * 0.55, along.y * 1.9)).abs();
    let web = smooth(0.30, 0.0, web) * (1.0 - behind) * (1.0 - 0.75 * nose);
    c *= 1.0 - 0.20 * web;
    high += 0.025 * fine * (1.0 - 0.6 * nose) - 0.09 * web;
    // Scurf and black stubble on the crown, and dark skin round the warts.
    let crown = smooth(21.0, 31.0, q.y + 5.0 * small + 2.0 * cloud) * smooth(-4.0, -18.0, q.z);
    let mark = mark(side);
    let below = smooth(13.0, 9.5, far) * smooth(-2.0, -8.0, eye.y) * smooth(-0.4, 0.4, small);
    c = c.lerp(vec3(0.095, 0.045, 0.058), 0.70 * crown);
    let stubble = (0.60 * crown)
        .max(0.94 * smooth(1.75, 1.05, mark))
        .max(0.55 * below);
    c = c.lerp(
        vec3(0.040, 0.026, 0.025),
        stubble * (0.75 + 0.25 * stubs(side, 0.7)),
    );
    // The warts: a heap of grains of every size.
    let wart = smooth(1.02, 0.72, mark + 0.20 * spots(side * 0.8));
    let big = pebbles(side + 0.3 * small, 1.75);
    let tiny = pebbles(side, 0.8);
    let bead = big + (tiny - big) * smooth(-0.1, 0.3, cloud + small);
    let bead = bead * (0.65 + 0.35 * smooth(-0.6, 0.2, clouds(side * 0.7)));
    let pale = vec3(0.60, 0.56, 0.42).lerp(vec3(0.50, 0.48, 0.30), smooth(-0.3, 0.5, small));
    c = c.lerp(pale * (0.16 + 0.84 * bead.powf(0.7)), wart);
    high += wart * (0.35 + 0.75 * bead * (0.7 + 0.5 * small));
    // Bright round the eye, where the lids fold in rings.
    let round = smooth(13.0, 7.0, far) * (1.0 - wart) * (1.0 - 0.6 * below);
    c = c.lerp(vec3(0.50, 0.050, 0.038), 0.75 * round);
    let up = eye.y / far.max(0.1);
    let bent = far + 0.5 * clouds(side * 0.35) + 0.5 * up;
    let lids = (seam(bent - 7.3, 0.45).max(0.8 * seam(bent - 8.9, 0.5)) * smooth(-0.5, 0.1, up))
        .max(0.6 * seam(bent - 9.4, 0.5));
    c *= 1.0 - 0.50 * lids * (1.0 - wart);
    high -= 0.36 * lids;
    // The lower lid ends in a thin pale fold.
    let pale = seam(far - 7.0 - 0.3 * small, 0.55) * smooth(0.05, -0.35, up);
    c = c.lerp(vec3(0.50, 0.43, 0.47), 0.62 * pale);
    high += 0.30 * pale;
    // Wrinkles along the cheek, over the corner of the mouth.
    let cheek = smooth(9.0, 4.0, q.y) * smooth(-6.0, -20.0, q.z) * (1.0 - behind);
    let line = fold((q.y + 0.16 * q.z + 1.1 * cloud + 0.3 * small) / 1.7);
    c *= 1.0 - 0.40 * cheek * (1.0 - line);
    high += 0.34 * cheek * (line - 0.6);
    // The rim of the nostril stands up round the hole.
    let lip = slit(worn(worn(q)), HOLE[0], HOLE[1], [4.6, 6.2]);
    let wall = slit(worn(q), HOLE[0], HOLE[1], [1.85, 3.5]);
    high += 0.75 * lip * (1.0 - wall) - 3.2 * wall;
    c = c.lerp(vec3(0.50, 0.080, 0.090), 0.5 * lip);
    c = c.lerp(vec3(0.24, 0.020, 0.024), wall);
    // Veins shine through.
    c = c.lerp(
        vec3(0.25, 0.035, 0.085),
        0.25 * nose * smooth(0.12, 0.0, clouds(side * 0.3).abs()),
    );
    (c, high)
}

pub static TURKEY: Kind = Kind {
    name: "turkey vulture",
    who: foreplay_eyes::AnimalEye::Vulture,
    stand: Shape {
        line: &[
            [5.4, -27.0, 38.0, 13.0, 15.5],
            [5.5, -40.0, 41.0, 22.0, 18.5],
            [1.0, -53.0, 45.0, 28.0, 20.0],
            [-13.0, -67.0, 46.0, 31.0, 22.0],
            [-48.0, -82.0, 48.0, 46.0, 30.0],
            [-84.0, -104.0, 64.0, 64.0, 46.0],
            [-124.0, -140.0, 88.0, 88.0, 68.0],
            [-165.0, -190.0, 104.0, 100.0, 82.0],
            [-208.0, -250.0, 100.0, 94.0, 84.0],
            [-250.0, -315.0, 82.0, 74.0, 74.0],
            [-285.0, -375.0, 52.0, 46.0, 54.0],
            [-312.0, -425.0, 32.0, 26.0, 42.0],
            [-332.0, -465.0, 20.0, 14.0, 36.0],
            [-390.0, -585.0, 5.0, 3.0, 40.0],
        ],
        marks: [140.0, 440.0, 480.0],
        bow: 0.10,
    },
    fly: Shape {
        line: &[
            [5.4, -27.0, 35.0, 13.0, 15.5],
            [6.0, -40.0, 41.0, 20.0, 18.5],
            [4.0, -54.0, 43.0, 25.0, 20.0],
            [-2.0, -70.0, 41.0, 31.0, 22.0],
            [-12.0, -90.0, 42.0, 42.0, 34.0],
            [-16.0, -120.0, 50.0, 56.0, 52.0],
            [-19.0, -160.0, 56.0, 66.0, 66.0],
            [-22.0, -205.0, 56.0, 66.0, 68.0],
            [-24.0, -255.0, 50.0, 58.0, 62.0],
            [-25.0, -300.0, 40.0, 45.0, 50.0],
            [-26.0, -345.0, 27.0, 30.0, 40.0],
            [-27.0, -385.0, 16.0, 17.0, 34.0],
            [-28.0, -430.0, 7.0, 7.0, 32.0],
            [-32.0, -590.0, 3.0, 3.0, 55.0],
        ],
        marks: [100.0, 330.0, 365.0],
        bow: 0.10,
    },
    bill: Bill {
        ridge: &[
            [-17.0, 37.0],
            [-12.4, 34.6],
            [-4.3, 29.6],
            [3.4, 25.2],
            [9.7, 20.1],
            [14.5, 16.1],
            [18.6, 13.6],
            [23.3, 11.4],
            [27.6, 8.1],
            [30.0, 4.7],
            [31.5, -0.1],
            [31.6, -3.2],
            [31.1, -5.8],
            [30.0, -8.3],
            [28.6, -10.7],
            [27.0, -12.8],
        ],
        mouth: &[
            [-17.0, 2.3],
            [-8.0, 2.1],
            [2.2, 0.6],
            [8.0, 0.0],
            [11.5, 0.2],
            [16.8, -1.1],
            [21.6, -3.2],
            [25.8, -5.7],
            [27.2, -8.4],
            [26.9, -12.8],
        ],
        lip: &[
            [-17.0, 1.9],
            [-8.0, 1.7],
            [2.2, 0.2],
            [8.0, -0.4],
            [11.5, -0.3],
            [16.8, -1.6],
            [21.6, -3.7],
            [24.6, -5.2],
        ],
        under: &[
            [-17.0, -6.0],
            [-8.0, -6.2],
            [0.0, -6.3],
            [8.4, -6.4],
            [16.0, -6.5],
            [22.0, -6.4],
            [24.8, -5.8],
        ],
        gape: &[
            [-36.9, 0.4],
            [-27.6, 3.0],
            [-14.7, 2.9],
            [-3.0, 1.9],
            [8.0, 0.0],
        ],
        bare: &[
            [13.0, 60.0],
            [-75.0, 60.0],
            [-74.0, 36.0],
            [-70.0, 24.0],
            [-63.5, 9.0],
            [-54.0, 0.6],
            [-39.3, -2.0],
            [-21.7, -1.5],
            [-7.7, -3.5],
            [4.0, -6.0],
            [13.0, -9.0],
        ],
        root: &[
            [-7.0, 12.1],
            [-0.8, 12.1],
            [2.1, 6.0],
            [5.1, 9.1],
            [10.6, 11.8],
            [13.2, 15.5],
            [17.0, 17.0],
            [30.0, 17.0],
        ],
        wide: &[
            [-17.0, 13.0],
            [-8.0, 11.5],
            [0.0, 10.0],
            [8.0, 8.3],
            [16.0, 6.6],
            [25.0, 4.8],
            [29.0, 3.6],
            [31.6, 2.0],
        ],
        eye: vec2(17.2, -37.9),
        jaw: 10.0,
        horn,
        cut,
        skin,
        clear: 0.10,
        wear: 0.10,
    },
    ball: 8.6,
    open: 5.1,
    iris: vec3(0.105, 0.088, 0.070),
    pupil: 0.46,
    fleck: (vec3(0.045, 0.036, 0.030), 0.35),
    lid: Lid {
        ring: vec3(0.230, 0.050, 0.055),
        bead: vec3(0.33, 0.115, 0.125),
        beads: 70.0,
        bold: 0.06,
        fat: 0.16,
        corners: [0.26, 0.12],
        shade: 0.13,
        almond: [0.0, 1.0],
    },
    plumes: &[
        [0.0, 9.0],
        [0.4, 20.0],
        [0.6, 36.0],
        [0.85, 44.0],
        [1.3, 56.0],
        [2.0, 60.0],
        [3.0, 62.0],
        [4.0, 58.0],
    ],
    slim: 0.30,
    bare: |_, _| -1.0,
    brow: 0.6,
    throat: 0.80,
    sleek: 0.7,
    crest: [0.62, 0.25, 6.0],
    shut: Shut {
        bend: 142.0,
        long: 545.0,
        top: &[[0.0, 0.50], [0.10, 0.28], [0.55, 0.22], [1.0, 0.30]],
        low: &[
            [0.0, 1.70],
            [0.15, 1.98],
            [0.35, 1.94],
            [0.7, 1.55],
            [1.0, 1.15],
        ],
        hand: 492.0,
        arm: 320.0,
        lance: 0.10,
        small: 0.50,
        droop: 0.0,
    },
    arm: &ARM,
    reach: &[
        [-38.0, 185.0],
        [172.0, 172.0],
        [352.0, 146.0],
        [428.0, 108.0],
        [482.0, 76.0],
    ],
    hand: &[
        275.0, 290.0, 312.0, 340.0, 372.0, 400.0, 418.0, 415.0, 385.0, 320.0,
    ],
    arms: (18, [232.0, 212.0]),
    fingers: 1.0,
    tail: Tail {
        pairs: 6,
        long: [282.0, 258.0],
        half: 29.0,
        fan: 0.20,
        rest: 0.13,
    },
    legs: Legs {
        hip: vec3(42.0, -240.0, -200.0),
        hock: vec3(43.0, -338.0, -222.0),
        foot: vec3(43.0, -408.0, -196.0),
        thick: 6.4,
        toe: 66.0,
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
            plate: vec3(0.52, 0.27, 0.22),
            grain: vec3(0.48, 0.17, 0.13),
            line: vec3(0.20, 0.090, 0.070),
            worn: vec3(0.62, 0.52, 0.45),
            web: vec3(0.45, 0.17, 0.13),
            vein: vec3(0.38, 0.12, 0.10),
            sole: vec3(0.36, 0.20, 0.16),
            joint: vec3(0.50, 0.15, 0.11),
            horn: [vec3(0.030, 0.029, 0.030), vec3(0.008, 0.008, 0.009)],
            blot: (vec3(0.66, 0.60, 0.54), 0.30),
        },
        tucked: 330.0,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 10.5,
        way: &air::VULTURE,
        span: 1.69,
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
        hackle: 0.75,
        ruff: 1.0,
        sheen: 0.60,
        // The orbit, the brow over it and the cheek under it.
        mould: &[[10.0, -1.0, -1.6, 7.0], [1.0, 9.5, 1.3, 4.5]],
        hair: Some(hair),
        through,
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};
