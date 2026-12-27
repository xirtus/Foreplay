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
            let green = vec3(0.005, 0.012, 0.008).lerp(vec3(0.008, 0.010, 0.022), 0.30 * smooth(1.6, 0.4, s.r));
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

const HOLE: [[f32; 2]; 2] = [[7.9, 15.3], [4.3, 15.3]];

fn naked(_: Vec3) -> f32 {
    -1.0
}

/// Short feathers that lie closed, as smooth as silk.
fn closed(q: f32, r: f32) -> Option<Cut> {
    let long = level(&[[0.0, 2.4], [0.2, 3.6], [0.5, 6.0], [0.8, 11.0], [1.2, 20.0], [2.0, 28.0], [3.0, 34.0]], q);
    // Broad and round from the breast on.
    let broad = smooth(0.70, 1.05, q);
    (q < 0.98 || r.abs() > 1.45).then_some(Cut {
        comb: 1.0 + 3.0 * (1.0 - broad),
        lock: 0.0,
        long,
        half: 0.45 + 0.075 * long * (1.0 - broad) + 0.36 * long * broad,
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
    let c = c.lerp(vec3(0.600, 0.330, 0.035), 0.55 * smooth(8.5, 4.5, q.y + 1.5 * cloud));
    let below = level(&[[-1.0, 26.1], [2.0, 23.0], [9.0, 19.7], [20.0, 16.2], [33.0, 13.9], [45.0, 11.5]], q.z) - q.y;
    let saddle = smooth(4.6, 3.2, below + 1.8 * cloud + 0.8 * clouds(side * 0.9));
    c.lerp(vec3(0.045, 0.055, 0.058), 0.92 * saddle) * (1.0 + 0.08 * cloud)
}

fn horn(q: Vec3, _: f32, upper: bool) -> Vec3 {
    let c = dye(q) * (1.0 + 0.07 * sheets(q));
    let c = c.lerp(vec3(0.030, 0.028, 0.022), smooth(36.5, 38.5, q.z) * smooth(4.5, 3.0, q.x.abs()));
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
            [6.4, -2.7, 27.1, 4.3, 11.8],
            [8.2, -6.6, 33.1, 6.2, 13.8],
            [9.7, -10.8, 40.2, 8.6, 16.0],
            [10.5, -15.2, 48.7, 12.6, 17.8],
            [10.2, -19.0, 54.3, 14.9, 18.8],
            [9.1, -23.6, 54.6, 17.9, 19.0],
            [6.8, -27.8, 49.8, 17.3, 18.8],
            [3.1, -31.3, 42.7, 17.3, 18.5],
            [-1.8, -33.8, 36.1, 17.7, 18.5],
            [-7.7, -35.2, 31.2, 18.1, 18.6],
            [-14.0, -35.8, 28.8, 20.2, 19.2],
            [-20.0, -36.2, 27.9, 26.6, 20.0],
            [-26.1, -37.7, 26.1, 33.4, 21.2],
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
        marks: [90.6, 178.7, 229.8],
        bow: 0.43,
    },
    fly: Shape {
        line: &[
            [6.4, -2.7, 27.1, 4.3, 11.8],
            [8.2, -6.6, 33.1, 6.2, 13.8],
            [9.7, -10.8, 40.2, 8.6, 16.0],
            [10.5, -15.2, 48.7, 12.6, 17.8],
            [10.2, -19.0, 54.3, 14.9, 18.8],
            [9.1, -23.6, 54.6, 17.9, 19.0],
            [7.0, -27.9, 49.8, 17.3, 18.8],
            [3.8, -31.9, 42.7, 17.3, 18.5],
            [-0.1, -35.7, 36.1, 17.7, 18.5],
            [-4.6, -39.8, 31.2, 18.1, 18.6],
            [-8.7, -44.6, 28.8, 20.2, 19.2],
            [-11.8, -49.7, 27.9, 26.6, 20.0],
            [-13.8, -55.7, 26.1, 34.5, 21.2],
            [-15.5, -69.9, 26.0, 47.5, 27.0],
            [-16.1, -80.2, 31.8, 64.0, 39.1],
            [-16.9, -96.4, 34.1, 83.0, 56.0],
            [-18.0, -118.3, 40.6, 76.1, 63.7],
            [-19.0, -138.8, 44.6, 60.2, 65.8],
            [-20.1, -160.0, 46.4, 47.4, 63.7],
            [-21.2, -182.0, 45.2, 37.2, 58.7],
            [-22.2, -203.3, 37.4, 28.7, 49.6],
            [-22.8, -214.2, 26.6, 26.6, 34.0],
            [-23.2, -222.5, 21.3, 21.3, 48.9],
            [-23.8, -234.5, 10.7, 10.7, 50.7],
            [-24.6, -250.9, 5.3, 5.3, 53.3],
            [-25.6, -271.2, 4.0, 4.0, 56.4],
        ],
        marks: [90.6, 178.7, 229.8],
        bow: 0.43,
    },
    bill: Bill {
        ridge: &[[-0.9, 26.1], [1.9, 22.9], [4.8, 21.8], [9.1, 19.7], [14.5, 17.5], [20.5, 16.1], [26.1, 15.3], [33.1, 13.9], [38.6, 13.3], [42.4, 12.7], [45.2, 11.2]],
        mouth: &[[-11.4, 4.5], [-5.8, 4.8], [-3.2, 4.6], [5.5, 3.8], [18.6, 2.8], [24.7, 2.9], [30.8, 3.2], [38.3, 4.5], [45.8, 7.4]],
        lip: &[[-11.3, 4.0], [-5.7, 4.2], [-3.1, 4.0], [5.7, 3.2], [18.7, 2.2], [24.8, 2.3], [30.9, 2.6], [38.4, 3.9], [45.0, 6.7]],
        under: &[[-6.6, 1.4], [-2.9, 2.2], [2.2, 2.4], [10.6, 2.3], [19.4, 1.2], [25.7, 1.1], [33.4, 2.1], [39.0, 3.2], [43.8, 5.0]],
        gape: &[[-7.9, 4.8], [-5.8, 4.8], [-1.1, 4.6]],
        bare: &[[4.3, 22.8], [-1.7, 22.4], [-7.4, 23.3], [-5.7, 18.7], [-4.4, 14.2], [-4.2, 10.2], [-5.3, 6.5], [-5.8, 4.8], [-3.0, 2.1]],
        root: &[[-20.0, -5.8], [60.0, -5.8]],
        wide: &[[-9.8, 12.0], [-0.7, 10.4], [9.5, 9.4], [19.7, 9.8], [32.4, 11.2], [39.1, 10.6], [42.6, 8.0], [45.2, 3.0]],
        eye: vec2(21.1, -31.0),
        jaw: 11.0,
        horn,
        cut,
        skin,
        clear: 0.06,
        wear: 0.55,
    },
    ball: 6.6,
    open: 3.6,
    iris: vec3(0.0060, 0.0035, 0.0022),
    pupil: 0.45,
    fleck: (vec3(0.0060, 0.0035, 0.0022), 0.0),
    lid: Lid {
        ring: vec3(0.200, 0.160, 0.150),
        bead: vec3(0.200, 0.160, 0.150),
        beads: 50.0,
        bold: 0.12,
        fat: 0.20,
        corners: [0.22, 0.12],
        shade: 0.02,
        almond: [0.42, 0.66],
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
        deep: 0.70,
        hackle: 0.0,
        closed: Some(closed),
        sheen: 0.5,
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};
