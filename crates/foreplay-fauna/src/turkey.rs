//! The wild turkey, a tom. Its outline is read off one photograph from the side
//! of a walking one (iNaturalist 38556986), scaled by a shank of 163 mm; bill,
//! wing and tail are those of five measured ones of both sexes (AVONET), made
//! larger by as much. Guessed are how wide it is and its eyeball. Snood and dewlap are
//! read off a portrait (iNaturalist, in the guide's list), scaled by its bill.

use crate::beak::{Bill, Lid, clouds, seam, sheets, slit, stubs};
use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    COVERT, Face, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH, Tail,
};
use crate::fowl::{BRISTLE, Fan, Flap};
use crate::webfoot::{Foot, Toe};
use crate::wing::{Arm, Manner};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_motion::animal::air;

const BRONZE: Vec3 = Vec3::new(0.072, 0.043, 0.022);
const BLACK: Vec3 = Vec3::new(0.012, 0.011, 0.011);
const COPPER: Vec3 = Vec3::new(0.092, 0.034, 0.014);
const BUFF: Vec3 = Vec3::new(0.480, 0.300, 0.160);
const WHITE: Vec3 = Vec3::new(0.640, 0.610, 0.560);

fn paint(s: Spot) -> Vec3 {
    let tone = 0.88 + 0.24 * s.own;
    let odd = s.own - 0.5;
    let hem = smooth(0.86, 0.90, s.u + 0.10 * s.v * s.v);
    let glow = smooth(0.40, 0.80, s.u);
    match s.kind {
        BRISTLE => vec3(0.010, 0.009, 0.009) * tone,
        COVERT | UPPER_COVERT => BLACK.lerp(BRONZE.lerp(COPPER, 0.35 * s.own), glow).lerp(BLACK, hem) * tone,
        HAND_QUILL | QUILL | ARM_QUILL => {
            // White bars right across black quills.
            let bar = smooth(-0.1, 0.2, (s.u * 62.0 + 1.2 * s.v.abs()).sin());
            BLACK.lerp(vec3(0.05, 0.04, 0.033), 0.5).lerp(WHITE, 0.88 * bar * smooth(0.98, 0.85, s.u)) * tone
        }
        TERTIAL => {
            // Barred, but only faintly on the brown half that shows.
            let bar = smooth(0.0, 0.3, (s.u * 85.0 + 1.6 * s.v.abs()).sin());
            BRONZE.lerp(BLACK, 0.45 + 0.4 * hem).lerp(WHITE * 0.42, 0.55 * bar * smooth(0.25, 0.5, s.u)) * tone
        }
        LINING => vec3(0.090, 0.075, 0.062) * tone,
        TAIL => {
            let fine = smooth(-0.2, 0.4, (s.u * 120.0 + 3.0 * (s.v * 6.0).sin()).sin());
            let c = vec3(0.155, 0.065, 0.028) * (0.55 + 0.6 * fine);
            c.lerp(BLACK, smooth(0.80, 0.83, s.u)).lerp(BUFF, smooth(0.92, 0.94, s.u)) * tone
        }
        THIGH => vec3(0.045, 0.034, 0.026) * tone,
        _ => {
            // Metal: green gold on the neck, copper on the flanks, and a
            // black velvet edge to every feather.
            let green = vec3(0.050, 0.050, 0.022);
            let c = green.lerp(BRONZE, smooth(0.9, 1.3, s.q)).lerp(COPPER, 0.75 * smooth(1.05, 1.35, s.q) * smooth(1.2, 1.7, s.r + 0.4 * odd));
            let c = BLACK.lerp(c, glow).lerp(BLACK, hem);
            // The long ones over the tail are chestnut.
            let rump = smooth(1.95, 2.15, s.q + 0.1 * odd);
            c.lerp(vec3(0.130, 0.055, 0.026), rump * (1.0 - hem)) * tone
        }
    }
}

/// How the feathers shine: green gold on neck and breast, copper on the
/// flanks, green bronze on the wing.
fn film(s: Spot) -> Vec2 {
    let on = (0.4 + 1.1 * s.own) * smooth(0.35, 0.60, s.u) * smooth(0.92, 0.84, s.u + 0.10 * s.v * s.v);
    match s.kind {
        COVERT | UPPER_COVERT => vec2(585.0 - 40.0 * s.own, 0.028 * on),
        BRISTLE | THIGH | HAND_QUILL | QUILL | ARM_QUILL | TERTIAL | LINING | TAIL => Vec2::ZERO,
        _ => {
            let low = smooth(1.05, 1.4, s.q) * smooth(1.2, 1.7, s.r);
            vec2(560.0 + 62.0 * low + 24.0 * (s.own - 0.5), 0.062 * on * smooth(2.1, 1.9, s.q))
        }
    }
}

fn snood(q: Vec3) -> Vec3 {
    let ring = 0.5 + 0.5 * (q.z * 3.1 + 1.5 * clouds(vec2(q.z, q.y) * 0.3)).sin();
    vec3(0.430, 0.105, 0.095).lerp(vec3(0.300, 0.040, 0.040), ring * 0.7 + 0.3 * smooth(16.0, 26.0, q.z))
}

fn dewlap(q: Vec3) -> Vec3 {
    vec3(0.400, 0.035, 0.040) * (1.0 + 0.25 * clouds(vec2(q.z, q.y) * 0.3))
}

const FLAPS: &[Flap] = &[
    Flap {
        rim: &[
            [-7.0, 32.0], [0.0, 33.5], [8.0, 34.0], [15.0, 32.0], [21.0, 27.5], [25.5, 20.0], [28.0, 11.0],
            [29.0, 1.0], [28.0, -6.0], [25.0, -7.0], [23.0, 2.0], [21.0, 10.0], [16.5, 16.5], [9.0, 19.5], [0.0, 18.5], [-7.0, 19.0],
        ],
        out: &[[0.0, 11.0], [12.0, 9.5], [22.0, 5.5], [32.0, 0.5], [60.0, 0.0]],
        pair: false,
        thick: &[[0.0, 1.4], [2.0, 3.4], [6.0, 5.6]],
        grain: [1.3, 0.25],
        fold: [0.55, 2.4],
        paint: snood,
    },
    Flap {
        rim: &[
            [-22.0, 0.0], [-6.0, -2.0], [4.0, -5.0], [5.0, -10.0], [0.0, -20.0], [-8.0, -28.0], [-16.0, -31.0],
            [-26.0, -26.0], [-28.0, -12.0],
        ],
        out: &[[-40.0, 0.0], [10.0, 0.0]],
        pair: false,
        thick: &[[0.0, 1.0], [4.0, 1.8], [10.0, 2.6]],
        grain: [1.4, 0.25],
        fold: [0.40, 3.4],
        paint: dewlap,
    },
];

/// Bristles that hang from the breast. How many there are is guessed.
const BEARD: &[Fan] = &[
    Fan {
        from: &[[-36.0, -240.0, 1.0], [-18.0, -256.0, 1.0], [-13.0, -288.0, 1.0], [-16.0, -326.0, 1.0], [-21.0, -364.0, 1.0], [-26.0, -396.0, 1.0]],
        to: &[[-44.0, -250.0, 7.0], [-26.0, -266.0, 7.5], [-20.0, -294.0, 7.0], [-20.0, -322.0, 6.5], [-24.0, -350.0, 6.0], [-28.0, -374.0, 6.0]],
        many: 16,
        half: [1.7, 1.4],
        kind: BRISTLE,
        tip: 0.3,
        lean: [0.2, 0.6],
        open: 0.0,
    },
];

const HOLE: [[f32; 2]; 2] = [[17.0, 5.0], [10.0, 5.0]];

/// Head and neck are naked down to where the breast begins.
fn naked(q: Vec3) -> f32 {
    let down = vec2(q.z, q.y);
    // Down its front the skin reaches farther than down the nape.
    smooth(-104.0, -92.0, down.y - 0.35 * (down.x + 10.0)) - 0.5
}

fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let cloud = clouds(vec2(q.z, q.y) * 0.2);
    let c = vec3(0.420, 0.330, 0.230) * (1.0 + 0.12 * cloud + 0.06 * sheets(q));
    let c = c.lerp(vec3(0.130, 0.095, 0.080), 0.7 * smooth(18.0, 4.0, q.z) + 0.2 * h);
    if upper { c * (1.0 - 0.90 * slit(q, HOLE[0], HOLE[1], [1.4, 2.0])) } else { c * 0.9 }
}

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let edge = 0.25 * smooth(0.10, 0.0, h) + 0.03 * sheets(q);
    if upper { edge + 1.2 * slit(q, HOLE[0], HOLE[1], [1.2, 2.0]) } else { edge + 0.12 * seam(q.y + 0.6, 0.6) }
}

/// White on the crown, blue round the eye, and red warts down the neck.
fn skin(q: Vec3) -> (Vec3, f32) {
    let side = vec2(q.z, q.y);
    let low = smooth(-6.0, -26.0, q.y);
    let cloud = clouds(side * 0.12);
    let bend = clouds(side * 0.22 + 0.2 * q.x);
    // Fine dots over the face, and folds across the neck, broken into beads
    // that grow coarser further down.
    let dots = stubs(side * 0.95 + 0.4 * q.x, 1.1);
    let coarse = 1.0 + smooth(-40.0, -80.0, q.y);
    let run = (q.y + 0.45 * q.z + 3.4 * bend) * 1.7 / coarse;
    let folds = smooth(-0.55, 0.75, run.sin());
    let cuts = smooth(-0.9, -0.2, (q.z * 0.55 + 0.8 * q.x + 6.0 * cloud + 2.6 * (run / std::f32::consts::TAU).floor()).sin());
    let beads = folds * (0.35 + 0.65 * cuts);
    let red = vec3(0.430, 0.030, 0.032) * (1.0 + 0.25 * cloud);
    let blue = vec3(0.215, 0.245, 0.340) * (1.0 - 0.35 * dots);
    let c = blue.lerp(vec3(0.600, 0.590, 0.580), smooth(27.0, 35.0, q.y + 4.0 * cloud));
    let c = c.lerp(red, smooth(4.0, -12.0, q.y + 6.0 * cloud));
    let c = c.lerp(vec3(0.300, 0.255, 0.300), 0.55 * low * (1.0 - folds));
    (c * (1.0 - 0.30 * low * (1.0 - beads)), (1.0 - low) * 0.22 * dots + 1.5 * coarse * low * beads + 0.10 * cloud)
}

static ARM: Arm = Arm {
    shoulder: vec3(82.0, -190.0, -190.0),
    front: &[[-23.8, 61.1], [38.0, 23.5], [95.0, 1.0], [190.0, -7.0], [245.0, -14.1], [300.0, -9.4]],
    thick: &[[-23.8, 40.0], [38.0, 30.6], [95.0, 22.3], [190.0, 12.9], [300.0, 4.7]],
    chord: 235.0,
    elbow: 95.0,
    wrist: 190.0,
    tips: 300.0,
    size: 1.07,
};

pub static GOBBLER: Kind = Kind {
    name: "wild turkey",
    who: foreplay_eyes::AnimalEye::Turkey,
    stand: Shape {
        line: &[
            [1.4, -23.0, 43.3, 15.9, 16.0],
            [-6.5, -38.7, 37.2, 8.1, 16.7],
            [-24.4, -42.2, 22.6, 18.7, 15.0],
            [-44.8, -33.4, 12.6, 20.4, 15.9],
            [-68.9, -8.1, 22.0, 20.0, 17.3],
            [-90.8, 2.0, 25.0, 26.4, 21.1],
            [-114.9, 0.9, 30.4, 35.9, 30.1],
            [-137.9, -10.8, 33.0, 49.1, 43.7],
            [-161.2, -34.6, 42.2, 65.8, 58.0],
            [-174.1, -48.3, 57.6, 57.6, 72.0],
            [-209.8, -90.2, 79.9, 79.9, 96.0],
            [-255.7, -140.2, 104.3, 104.3, 116.0],
            [-294.8, -199.4, 121.1, 121.1, 122.0],
            [-314.9, -271.3, 111.3, 111.3, 116.0],
            [-319.0, -346.0, 81.2, 81.2, 98.0],
            [-327.0, -406.3, 60.2, 60.2, 76.0],
            [-345.4, -458.0, 49.3, 49.3, 56.0],
            [-366.1, -495.4, 43.8, 43.8, 42.0],
            [-387.9, -530.5, 35.0, 35.0, 43.1],
            [-419.3, -581.2, 17.5, 17.5, 44.8],
            [-462.8, -651.4, 8.8, 8.8, 47.0],
            [-516.0, -737.2, 6.6, 6.6, 49.8],
        ],
        marks: [194.2, 637.4, 735.0],
        bow: 0.05,
    },
    fly: Shape {
        line: &[
            [1.4, -23.0, 43.3, 15.9, 16.0],
            [-6.5, -38.7, 37.2, 8.1, 16.7],
            [-24.4, -42.2, 22.6, 18.7, 15.0],
            [-44.8, -33.4, 12.6, 20.4, 15.9],
            [-71.1, -10.4, 22.0, 20.0, 17.3],
            [-95.2, -11.4, 25.0, 26.4, 21.1],
            [-112.8, -27.9, 30.4, 35.9, 30.1],
            [-121.2, -52.3, 33.0, 49.1, 43.7],
            [-124.2, -85.5, 42.2, 65.8, 58.0],
            [-125.1, -104.3, 57.6, 57.6, 72.0],
            [-127.9, -159.2, 79.9, 79.9, 96.0],
            [-131.2, -227.0, 104.3, 104.3, 116.0],
            [-134.8, -297.9, 121.1, 121.1, 122.0],
            [-138.5, -372.5, 111.3, 111.3, 116.0],
            [-142.3, -447.2, 81.2, 81.2, 98.0],
            [-145.3, -507.9, 60.2, 60.2, 76.0],
            [-148.0, -562.7, 49.3, 49.3, 56.0],
            [-150.2, -605.4, 43.8, 43.8, 42.0],
            [-152.2, -646.7, 35.0, 35.0, 60.3],
            [-155.2, -706.3, 17.5, 17.5, 62.7],
            [-159.4, -788.7, 8.8, 8.8, 65.8],
            [-164.4, -889.6, 6.6, 6.6, 69.7],
        ],
        marks: [194.2, 637.4, 735.0],
        bow: 0.05,
    },
    bill: Bill {
        ridge: &[[0.5, 13.8], [8.5, 13.7], [15.5, 12.9], [23.6, 11.0], [30.7, 7.3], [36.7, 3.0], [40.4, -1.4]],
        mouth: &[[-4.6, -0.2], [0.0, 0.0], [9.2, 1.0], [18.3, 2.1], [27.5, 2.5], [35.6, 1.2], [40.4, -1.7]],
        lip: &[[-4.6, -0.5], [0.0, -0.3], [9.2, 0.7], [18.3, 1.8], [27.5, 2.2], [35.6, 0.9], [38.9, -2.1]],
        under: &[[-6.3, -11.8], [0.5, -9.2], [9.5, -6.4], [18.6, -4.2], [27.7, -2.1], [35.8, -1.7]],
        gape: &[[-4.0, 0.0], [0.0, 0.0], [5.0, 0.2]],
        bare: &[[11.9, 14.4], [14.5, 9.9], [9.0, 5.1], [0.0, 0.0], [-3.4, -0.7], [0.1, -2.3], [7.2, -6.5]],
        root: &[[-4.0, 4.0], [3.0, 1.0], [8.0, 0.5], [14.0, 0.0]],
        wide: &[[-5.0, 13.0], [6.0, 10.0], [16.0, 8.0], [26.0, 5.5], [34.0, 3.0], [40.0, 0.8]],
        eye: vec2(22.9, -25.3),
        jaw: 12.0,
        horn,
        cut,
        skin,
        clear: 0.06,
        wear: 0.30,
    },
    ball: 8.6,
    open: 5.4,
    iris: vec3(0.050, 0.024, 0.012),
    pupil: 0.45,
    fleck: (vec3(0.050, 0.024, 0.012), 0.2),
    lid: Lid {
        ring: vec3(0.180, 0.170, 0.260),
        bead: vec3(0.180, 0.170, 0.260),
        beads: 50.0,
        bold: 0.12,
        fat: 0.12,
        corners: [0.22, 0.12],
        shade: 0.14,
        almond: [0.0, 1.0],
    },
    plumes: &[[0.0, 3.0], [0.3, 4.0], [0.6, 14.0], [0.8, 24.0], [1.2, 46.0], [2.0, 72.0], [3.0, 90.0], [4.0, 95.0]],
    slim: 0.5,
    bare: |_, q| naked(q),
    brow: 0.4,
    throat: 0.0,
    sleek: 0.5,
    crest: [0.72, 0.0, 0.0],
    shut: Shut {
        bend: 250.0,
        long: 430.0,
        top: &[[0.00, 1.00], [0.15, 0.70], [0.50, 0.42], [1.00, 0.45]],
        low: &[[0.00, 1.50], [0.20, 1.80], [0.60, 1.75], [1.00, 1.40]],
        hand: 300.0,
        arm: 290.0,
        lance: 0.0,
        small: 1.15,
        droop: 0.2,
    },
    arm: &ARM,
    reach: &[[-23.8, 216.2], [95.0, 197.4], [190.0, 169.2], [245.0, 126.9], [300.0, 94.0]],
    hand: &[280.8, 296.4, 315.9, 339.3, 362.7, 382.2, 390.0, 390.0, 370.5, 327.6],
    arms: (18, [286.4, 252.7]),
    fingers: 0.5,
    tail: Tail { pairs: 9, long: [390.0, 330.0], half: 36.0, fan: 0.5, rest: 0.3 },
    legs: Legs {
        hip: vec3(50.0, -332.2, -225.3),
        hock: vec3(58.0, -487.4, -271.3),
        foot: vec3(58.0, -649.4, -250.6),
        thick: 8.0,
        toe: 88.0,
        make: &Foot {
            toes: &[Toe { turn: -2.85, long: 0.34, fat: 0.8, bones: &[0.62, 0.38], web: 0.0 }, Toe { turn: -0.5, long: 0.78, fat: 0.96, bones: &[0.40, 0.33, 0.27], web: 0.0 }, Toe { turn: 0.0, long: 1.0, fat: 1.0, bones: &[0.36, 0.27, 0.20, 0.17], web: 0.0 }, Toe { turn: 0.52, long: 0.8, fat: 0.92, bones: &[0.32, 0.22, 0.20, 0.26], web: 0.0 }],
            middle: 2,
            free: 0.0,
            cut: 0.0,
            plates: true,
            deep: 1.08,
            claw: 3.2,
            comb: false,
            grip: 0.10,
            plate: vec3(0.440, 0.200, 0.180),
            grain: vec3(0.352, 0.160, 0.144),
            line: vec3(0.594, 0.270, 0.243),
            worn: vec3(0.616, 0.280, 0.252),
            web: vec3(0.374, 0.170, 0.153),
            vein: vec3(0.308, 0.140, 0.126),
            sole: vec3(0.396, 0.180, 0.162),
            joint: vec3(0.330, 0.150, 0.135),
            horn: [vec3(0.050, 0.046, 0.044), vec3(0.016, 0.015, 0.015)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 718.7,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 16.0,
        way: &air::GOBBLER,
        span: 1.36,
        tip: [0.074, 0.193],
        busy: false,
        waves: 0.0,
        bow: 0.0,
        gaze: 0.8,
    },
    hunt: Hunt::Snatch,
    draft: 0.0,
    face: Face {
        deep: 0.8,
        hackle: 0.0,
        sheen: 0.6,
        flaps: FLAPS,
        train: BEARD,
        film: Some(film),
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};
