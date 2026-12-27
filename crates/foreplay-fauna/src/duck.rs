//! The mallard drake. Bill, shank and wing are the means of twelve measured
//! ones (AVONET): 41 mm from nostril to tip, a shank of 40.6, a wing of 263,
//! 1.1 kg. Its outline is read off a photograph from the side of one that swims
//! (iNaturalist 262157562, a cross with a pintail, of which only the tail is
//! not a mallard's), that of its head off a pure one (`tools/free_photos.py`). Guessed are how wide it is, its eyeball, and its legs.

use crate::beak::{Bill, Lid, clouds, seam, sheets, slit};
use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    COVERT, Face, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH, Tail,
};
use crate::fowl::{CURL, Cut, Fan};
use crate::webfoot::{Foot, Toe};
use crate::wing::{Arm, Manner, level};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_motion::animal::air;

const CHESTNUT: Vec3 = Vec3::new(0.125, 0.042, 0.022);
const GREY: Vec3 = Vec3::new(0.430, 0.420, 0.400);
const BROWN: Vec3 = Vec3::new(0.150, 0.112, 0.082);
const BLACK: Vec3 = Vec3::new(0.012, 0.014, 0.014);
const WHITE: Vec3 = Vec3::new(0.780, 0.770, 0.740);

fn paint(s: Spot) -> Vec3 {
    let tone = 0.90 + 0.20 * s.own;
    let odd = s.own - 0.5;
    // Fine dark waves across every grey feather.
    let waves = smooth(-0.2, 0.5, (s.u * 46.0 + 2.2 * (s.v * 5.0 + 9.0 * s.own).sin()).sin());
    let grey = GREY * (0.62 + 0.55 * waves);
    match s.kind {
        COVERT | UPPER_COVERT => BROWN.lerp(GREY, 0.45) * tone,
        TERTIAL => BROWN.lerp(GREY * 0.85, 0.55 + 0.3 * smooth(0.0, 0.8, s.v.abs())) * tone,
        ARM_QUILL => {
            // The mirror: blue between black and white bars.
            let blue = vec3(0.020, 0.040, 0.260);
            let c = blue.lerp(BLACK, smooth(0.86, 0.89, s.u)).lerp(WHITE, smooth(0.94, 0.95, s.u));
            BROWN.lerp(c, smooth(0.40, 0.46, s.u)) * tone
        }
        HAND_QUILL | QUILL => BROWN * (0.85 + 0.25 * s.u) * tone,
        LINING => WHITE * 0.85 * tone,
        TAIL => {
            let mid = smooth(3.0, 1.0, s.count as f32);
            WHITE.lerp(BROWN, 0.35 * smooth(0.5, 0.0, s.v.abs())).lerp(BLACK, 0.9 * mid) * tone
        }
        CURL => vec3(0.006, 0.012, 0.011) * tone,
        THIGH => grey * tone,
        _ => {
            let green = vec3(0.004, 0.026, 0.012).lerp(vec3(0.010, 0.020, 0.060), 0.30 * smooth(1.6, 0.4, s.r));
            let ring = smooth(0.60, 0.63, s.q + 0.02 * odd);
            let breast = smooth(0.72, 0.76, s.q + 0.03 * odd);
            let c = green.lerp(WHITE, ring).lerp(CHESTNUT * (0.85 + 0.4 * smooth(0.7, 1.0, s.u)), breast);
            // Behind the breast grey flanks and a brown back, then black.
            let flank = smooth(1.10, 1.20, s.q + 0.08 * odd + 0.10 * (1.6 - s.r));
            let body = grey.lerp(BROWN * (0.7 + 0.3 * waves), 0.8 * smooth(1.05, 0.55, s.r + 0.2 * odd));
            let c = c.lerp(body, flank);
            let tail = smooth(1.72, 1.84, s.q + 0.06 * odd);
            c.lerp(BLACK, tail) * tone
        }
    }
}

/// Head and mirror shine green and blue.
fn film(s: Spot) -> Vec2 {
    let on = 0.6 + 0.8 * s.own;
    match s.kind {
        CURL => vec2(520.0, 0.020 * on),
        ARM_QUILL => vec2(470.0, 0.050 * on * smooth(0.40, 0.46, s.u) * smooth(0.89, 0.86, s.u)),
        COVERT | UPPER_COVERT | TERTIAL | HAND_QUILL | QUILL | LINING | TAIL | THIGH => Vec2::ZERO,
        _ => vec2(546.0 - 26.0 * smooth(1.6, 0.4, s.r), 0.085 * on * smooth(0.62, 0.59, s.q)),
    }
}

/// The drake's curls, two on either side, over the root of the tail. Their
/// place and size are guessed.
const CURLS: &[Fan] = &[Fan {
    from: &[[-156.0, -70.0, 2.0], [-170.0, -61.0, 2.5], [-183.0, -53.0, 3.0], [-191.0, -41.0, 3.5], [-188.0, -30.0, 4.0], [-179.0, -27.0, 4.5], [-173.0, -33.0, 5.0]],
    to: &[[-154.0, -70.0, 7.0], [-165.0, -62.0, 8.0], [-175.0, -55.0, 9.0], [-181.0, -45.0, 9.5], [-178.0, -36.0, 10.0], [-171.0, -34.0, 10.0], [-167.0, -39.0, 10.0]],
    many: 2,
    half: [4.6, 4.0],
    kind: CURL,
    tip: 0.5,
    lean: [0.2, 0.4],
    open: 0.0,
}];

const HOLE: [[f32; 2]; 2] = [[23.0, 10.8], [19.4, 12.6]];

fn naked(_: Vec3) -> f32 {
    -1.0
}

/// Short feathers that lie closed, as smooth as silk.
fn closed(q: f32, r: f32) -> Option<Cut> {
    let long = level(&[[0.0, 3.5], [0.2, 5.5], [0.5, 9.0], [0.8, 13.0], [1.2, 20.0], [2.0, 28.0], [3.0, 34.0]], q);
    // Broad and round from the breast on.
    let broad = smooth(0.70, 1.05, q);
    (q < 0.98 || r.abs() > 1.45).then_some(Cut {
        long,
        half: 0.65 + 0.075 * long * (1.0 - broad) + 0.36 * long * broad,
        point: 0.55 * (1.0 - broad),
        loose: 0.40,
        fall: 0.0,
        lift: 0.35 + 0.03 * long,
        base: 0.2,
    })
}

/// Pale yellow with a green tinge, orange along its edge, and a dark saddle
/// from the forehead along the ridge.
fn dye(q: Vec3) -> Vec3 {
    let side = vec2(q.z, q.y);
    let cloud = clouds(side * 0.2);
    let c = vec3(0.560, 0.490, 0.165).lerp(vec3(0.590, 0.560, 0.330), smooth(-0.2, 0.7, clouds(side * 0.13 + 4.0)));
    let c = c.lerp(vec3(0.600, 0.330, 0.035), 0.55 * smooth(5.0, 0.5, q.y + 2.0 * cloud));
    let below = 32.0 - 0.70 * q.z - q.y;
    let saddle = smooth(6.6, 4.8, below + 2.6 * cloud + 0.8 * clouds(side * 0.9)) * smooth(-2.0, 3.0, q.z + 2.0 * cloud);
    c.lerp(vec3(0.045, 0.055, 0.058), 0.92 * saddle) * (1.0 + 0.08 * cloud)
}

fn horn(q: Vec3, _: f32, upper: bool) -> Vec3 {
    let c = dye(q) * (1.0 + 0.07 * sheets(q));
    let c = c.lerp(vec3(0.030, 0.028, 0.022), smooth(42.5, 44.5, q.z) * smooth(4.5, 3.0, q.x.abs()));
    if upper { c * (1.0 - 0.95 * slit(q, HOLE[0], HOLE[1], [1.2, 1.7])) } else { c * 0.85 }
}

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let side = vec2(q.z, q.y);
    let edge = 0.25 * smooth(0.10, 0.0, h) + 0.06 * sheets(q) + 0.10 * clouds(side * 0.6);
    if upper { edge + 1.2 * slit(q, HOLE[0], HOLE[1], [1.0, 1.5]) } else { edge + 0.12 * seam(q.y + 0.6, 0.6) }
}

fn skin(q: Vec3) -> (Vec3, f32) {
    (dye(q), 0.10 * clouds(vec2(q.z, q.y) * 0.6))
}

static ARM: Arm = Arm {
    shoulder: vec3(46.0, -80.0, -64.0),
    front: &[[-20.5, 29.1], [32.8, 11.2], [82.0, 1.0], [172.0, -3.4], [208.0, -6.7], [244.0, -4.5]],
    thick: &[[-20.5, 19.0], [32.8, 14.6], [82.0, 10.6], [172.0, 6.2], [244.0, 2.2]],
    chord: 112.0,
    elbow: 82.0,
    wrist: 172.0,
    tips: 244.0,
    size: 0.47,
};

pub static MALLARD: Kind = Kind {
    name: "mallard drake",
    who: foreplay_eyes::AnimalEye::Mallard,
    stand: Shape {
        line: &[
            [1.0, -4.2, 35.6, 5.4, 13.0],
            [3.6, -9.7, 39.5, 7.8, 16.0],
            [6.0, -15.5, 48.5, 10.6, 18.0],
            [7.2, -21.5, 55.4, 13.4, 19.0],
            [6.0, -27.0, 54.4, 15.4, 19.0],
            [2.6, -31.6, 44.3, 16.6, 18.7],
            [-2.5, -34.8, 36.2, 17.8, 18.5],
            [-8.0, -36.8, 30.3, 19.5, 18.5],
            [-14.5, -37.7, 26.7, 21.5, 19.3],
            [-21.5, -38.0, 24.9, 24.0, 20.5],
            [-29.0, -38.4, 26.5, 26.5, 22.0],
            [-40.0, -41.0, 26.0, 40.0, 27.0],
            [-49.7, -44.5, 31.8, 71.7, 39.1],
            [-61.7, -55.4, 34.1, 90.0, 57.1],
            [-75.0, -72.9, 40.6, 76.1, 63.7],
            [-83.6, -91.5, 44.6, 60.2, 65.8],
            [-88.0, -112.3, 46.4, 47.4, 63.7],
            [-88.3, -134.3, 45.2, 37.2, 58.7],
            [-85.9, -155.5, 37.4, 28.7, 49.6],
            [-86.0, -166.4, 26.6, 26.6, 34.0],
            [-86.0, -174.7, 21.3, 21.3, 34.9],
            [-86.0, -186.7, 10.7, 10.7, 36.2],
            [-86.0, -203.2, 5.3, 5.3, 38.1],
            [-86.0, -223.5, 4.0, 4.0, 40.3],
        ],
        marks: [88.6, 176.7, 227.8],
        bow: 0.28,
    },
    fly: Shape {
        line: &[
            [1.0, -4.2, 35.6, 5.4, 13.0],
            [3.6, -9.7, 39.5, 7.8, 16.0],
            [6.0, -15.5, 48.5, 10.6, 18.0],
            [7.2, -21.5, 55.4, 13.4, 19.0],
            [6.0, -27.0, 54.4, 15.4, 19.0],
            [3.1, -31.9, 44.3, 16.6, 18.7],
            [-1.1, -36.3, 36.2, 17.8, 18.5],
            [-5.2, -40.5, 30.3, 19.5, 18.5],
            [-9.4, -45.5, 26.7, 21.5, 19.3],
            [-13.0, -51.5, 24.9, 24.0, 20.5],
            [-15.3, -58.6, 26.5, 26.5, 22.0],
            [-16.5, -69.9, 26.0, 40.0, 27.0],
            [-17.0, -80.2, 31.8, 71.7, 39.1],
            [-17.9, -96.4, 34.1, 90.0, 57.1],
            [-19.0, -118.3, 40.6, 76.1, 63.7],
            [-20.0, -138.8, 44.6, 60.2, 65.8],
            [-21.0, -160.0, 46.4, 47.4, 63.7],
            [-22.1, -182.0, 45.2, 37.2, 58.7],
            [-23.2, -203.3, 37.4, 28.7, 49.6],
            [-23.8, -214.2, 26.6, 26.6, 34.0],
            [-24.2, -222.5, 21.3, 21.3, 48.9],
            [-24.8, -234.5, 10.7, 10.7, 50.7],
            [-25.6, -250.9, 5.3, 5.3, 53.3],
            [-26.6, -271.2, 4.0, 4.0, 56.4],
        ],
        marks: [88.6, 176.7, 227.8],
        bow: 0.28,
    },
    bill: Bill {
        ridge: &[[4.9, 29.1], [11.7, 23.9], [17.8, 19.3], [23.6, 15.6], [31.1, 11.5], [38.7, 7.0], [44.9, 3.8], [49.2, 1.2], [50.5, -0.3]],
        mouth: &[[-2.8, 1.1], [0.0, 0.0], [8.2, -2.4], [21.5, -4.5], [33.9, -3.8], [44.6, -2.6], [50.6, -0.6]],
        lip: &[[-2.8, 0.8], [0.0, -0.3], [8.2, -2.7], [21.5, -4.8], [33.9, -4.1], [44.6, -2.9], [49.1, -1.0]],
        under: &[[-0.7, -6.2], [4.5, -5.7], [12.7, -6.8], [22.2, -7.2], [33.0, -6.3], [43.5, -4.5], [49.7, -1.8]],
        gape: &[[-3.0, 0.0], [0.0, 0.0], [4.0, 0.2]],
        bare: &[[8.4, 27.9], [0.3, 27.5], [-4.7, 26.1], [-3.9, 15.6], [-3.4, 3.1], [-2.6, 0.2], [3.9, -3.6], [11.9, -6.3]],
        root: &[[-3.0, 5.0], [4.0, 2.0], [10.0, 1.0], [18.0, 3.0], [27.0, 12.0]],
        wide: &[[-3.0, 11.5], [6.0, 10.5], [16.0, 10.0], [28.0, 10.5], [40.0, 11.5], [46.0, 10.0], [50.0, 4.0]],
        eye: vec2(28.3, -28.9),
        jaw: 11.0,
        horn,
        cut,
        skin,
        clear: 0.06,
        wear: 0.55,
    },
    ball: 6.6,
    open: 4.2,
    iris: vec3(0.018, 0.010, 0.006),
    pupil: 0.45,
    fleck: (vec3(0.018, 0.010, 0.006), 0.2),
    lid: Lid {
        ring: vec3(0.012, 0.016, 0.012),
        bead: vec3(0.012, 0.016, 0.012),
        beads: 50.0,
        bold: 0.12,
        fat: 0.12,
        corners: [0.22, 0.12],
        shade: 0.14,
    },
    plumes: &[[0.0, 3.0], [0.1, 4.5], [0.4, 6.0], [0.8, 9.0], [1.2, 18.0], [2.0, 26.0], [3.0, 32.0], [4.0, 36.0]],
    slim: 0.45,
    bare: |_, q| naked(q),
    brow: 0.4,
    throat: 0.0,
    sleek: 1.0,
    crest: [0.72, 0.0, 0.0],
    shut: Shut {
        bend: 118.0,
        long: 190.0,
        top: &[[0.00, 1.00], [0.15, 0.62], [0.50, 0.42], [1.00, 0.40]],
        low: &[[0.00, 1.35], [0.20, 1.55], [0.60, 1.50], [1.00, 1.30]],
        hand: 150.0,
        arm: 120.0,
        lance: 0.0,
        small: 0.9,
        droop: 0.2,
    },
    arm: &ARM,
    reach: &[[-20.5, 103.0], [82.0, 94.1], [172.0, 80.6], [208.0, 60.5], [244.0, 44.8]],
    hand: &[151.2, 159.6, 170.1, 182.7, 195.3, 205.8, 210.0, 210.0, 199.5, 176.4],
    arms: (14, [154.2, 136.1]),
    fingers: 0.1,
    tail: Tail { pairs: 9, long: [92.0, 78.0], half: 14.0, fan: 0.4, rest: 0.25 },
    legs: Legs {
        hip: vec3(30.0, -92.8, -69.5),
        hock: vec3(34.0, -144.3, -75.5),
        foot: vec3(34.0, -185.2, -69.5),
        thick: 3.6,
        toe: 56.0,
        make: &Foot {
            toes: &[Toe { turn: -2.85, long: 0.24, fat: 0.7, bones: &[0.62, 0.38], web: 0.0 }, Toe { turn: -0.5, long: 0.8, fat: 0.92, bones: &[0.55, 0.45], web: 1.0 }, Toe { turn: -0.04, long: 1.0, fat: 1.0, bones: &[0.42, 0.33, 0.25], web: 0.96 }, Toe { turn: 0.42, long: 0.95, fat: 0.96, bones: &[0.34, 0.25, 0.21, 0.20], web: 1.0 }],
            middle: 2,
            free: 0.1,
            cut: 0.1,
            plates: true,
            deep: 1.08,
            claw: 1.8,
            comb: false,
            grip: 0.10,
            plate: vec3(0.580, 0.190, 0.030),
            grain: vec3(0.464, 0.152, 0.024),
            line: vec3(0.783, 0.257, 0.041),
            worn: vec3(0.812, 0.266, 0.042),
            web: vec3(0.493, 0.162, 0.025),
            vein: vec3(0.406, 0.133, 0.021),
            sole: vec3(0.522, 0.171, 0.027),
            joint: vec3(0.435, 0.143, 0.022),
            horn: [vec3(0.050, 0.046, 0.044), vec3(0.016, 0.015, 0.015)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 229.4,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 18.0,
        way: &air::MALLARD,
        span: 0.885,
        tip: [0.08, 0.189],
        busy: false,
        waves: 0.0,
        bow: 0.0,
        gaze: 0.8,
    },
    hunt: Hunt::Snatch,
    draft: 0.42,
    face: Face {
        train: CURLS,
        film: Some(film),
        deep: 0.8,
        hackle: 0.0,
        closed: Some(closed),
        sheen: 0.5,
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};
