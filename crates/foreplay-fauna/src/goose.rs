//! The greylag goose, the wild one all farm geese come from. Bill, shank and
//! wing are the means of nine measured ones (AVONET): 61 mm of bill, a shank of
//! 76, a wing of 436, 3.3 kg. The outline is read off a photograph from the side
//! (iNaturalist 151742738), that of head and bill off a close one of a farm
//! goose from the side (`tools/free_photos.py`). Guessed are how wide it is and its eyeball.

use bevy_math::FloatExt;
use crate::beak::{Bill, Lid, clouds, seam, sheets, slit};
use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT};
use crate::seabird::{
    COVERT, Face, Hunt, Kind, Legs, MANTLE, QUILL, Shape, Shut, Spot, TAIL, TERTIAL, THIGH, Tail,
};
use crate::fowl::Cut;
use crate::webfoot::{Foot, Toe};
use crate::wing::{Arm, Manner, level};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_motion::animal::air;

const GREY: Vec3 = Vec3::new(0.205, 0.168, 0.135);
const DARK: Vec3 = Vec3::new(0.088, 0.070, 0.056);
const PALE: Vec3 = Vec3::new(0.520, 0.470, 0.400);
const WHITE: Vec3 = Vec3::new(0.760, 0.750, 0.720);

fn paint(s: Spot) -> Vec3 {
    let tone = 0.90 + 0.20 * s.own;
    let odd = s.own - 0.5;
    let hem = smooth(0.80, 0.93, s.u + 0.10 * s.v * s.v + 0.03 * odd);
    match s.kind {
        COVERT | TERTIAL => {
            let rim = smooth(0.90, 0.95, s.u + 0.08 * s.v * s.v + 0.02 * odd);
            DARK.lerp(GREY, 0.25).lerp(PALE, 0.90 * rim) * tone
        }
        UPPER_COVERT => vec3(0.330, 0.330, 0.330).lerp(PALE, 0.4 * hem) * tone,
        HAND_QUILL | QUILL | ARM_QUILL => {
            let shaft = smooth(0.05, 0.02, s.v.abs());
            DARK.lerp(vec3(0.30, 0.30, 0.30), 0.45 * smooth(0.6, 0.1, s.u)).lerp(WHITE, 0.8 * shaft) * tone
        }
        LINING => vec3(0.36, 0.355, 0.35) * tone,
        TAIL => DARK.lerp(GREY, 0.4).lerp(WHITE, smooth(0.70, 0.84, s.u + 0.30 * s.v.abs())) * tone,
        THIGH => WHITE * tone,
        kind => {
            let head = vec3(0.088, 0.069, 0.056);
            let neck = smooth(0.70, 1.05, s.q + 0.08 * odd);
            let breast = GREY.lerp(PALE, 0.10 + 0.45 * hem);
            let back = DARK.lerp(GREY, 0.4).lerp(PALE, 0.85 * hem);
            // Pale bars over the dark flanks.
            let flank = DARK.lerp(GREY, 0.35).lerp(PALE, 0.90 * smooth(0.80, 0.88, s.u + 0.06 * s.v * s.v));
            // A thin pale rim behind the bill.
            let head = head * (0.80 + 0.25 * s.u).lerp((0.06 + 1.25 * smooth(0.42, 0.95, s.u)) * (1.0 - 0.60 * s.v * s.v), smooth(0.10, 0.22, s.q)) * (1.0 - 0.25 * (1.0 - furrow(s.q, s.r)) * smooth(0.22, 0.36, s.q));
            let head = head.lerp(PALE, 0.75 * smooth(0.035, 0.012, s.q + 0.012 * odd));
            let c = head.lerp(breast, neck);
            let c = c.lerp(flank, smooth(1.15, 1.35, s.q + 0.1 * odd) * smooth(1.25, 1.55, s.r) * smooth(2.6, 2.2, s.r + 0.3 * odd));
            let c = if kind == MANTLE && s.r < 1.45 { c.lerp(back, smooth(0.95, 1.1, s.q)) } else { c };
            let rear = smooth(1.62, 1.78, s.q + 0.10 * odd + 0.10 * (s.r - 2.0)) * smooth(1.0, 1.4, s.r);
            c.lerp(WHITE, rear.max(smooth(2.1, 2.3, s.q))) * tone
        }
    }
}

const HOLE: [[f32; 2]; 2] = [[29.5, 10.5], [20.5, 13.0]];

fn naked(_: Vec3) -> f32 {
    -1.0
}

/// The neck lies in furrows that run aslant: 1 on a ridge, 0 between two. How
/// many there are is read off a photograph, how deep they are is guessed.
fn furrow(q: f32, r: f32) -> f32 {
    0.5 + 0.5 * (15.0 * r.abs() + 9.0 * q + 1.3 * (11.0 * q + 3.0 * r.abs()).sin()).sin()
}

/// Short and as fine as fur on the head; those of the neck cling into plump
/// pointed locks, 17 mm to be seen of each and 6 mm wide in a photograph, with
/// dark between them.
fn closed(q: f32, r: f32) -> Option<Cut> {
    let long = level(&[[0.0, 4.5], [0.10, 6.5], [0.15, 11.0], [0.22, 20.0], [0.32, 28.0], [0.75, 34.0], [1.0, 34.0], [1.2, 40.0], [2.0, 54.0], [3.0, 64.0]], q);
    let neck = smooth(0.10, 0.24, q) * smooth(1.08, 0.88, q);
    // Broad and round from the breast on.
    let broad = smooth(0.85, 1.10, q);
    let head = 1.0 - smooth(0.08, 0.22, q);
    (q < 0.98 || r.abs() > 1.45).then_some(Cut {
        long,
        half: (0.45 + (0.085 + 0.060 * neck) * long) * (1.0 - broad) + 0.40 * long * broad,
        point: (0.55 - 0.15 * neck) * (1.0 - broad),
        loose: 0.60 - 0.30 * neck,
        // They sweep round to the throat, in waves.
        fall: neck * (0.30 + 0.16 * (7.0 * q + 2.2 * r.abs()).sin()) * smooth(0.1, 0.8, r.abs()) * smooth(3.1, 2.5, r.abs()),
        lift: 0.25 + 0.19 * long * neck + 0.035 * long * broad,
        base: 0.25 + 1.6 * neck * furrow(q, r),
        comb: 1.0 + 4.0 * neck + 3.0 * head,
        lock: neck,
    })
}

/// Yellow at the root, orange, then pink, with a pale nail.
fn dye(q: Vec3) -> Vec3 {
    let side = vec2(q.z, q.y);
    let cloud = clouds(side * 0.15);
    let c = vec3(0.640, 0.300, 0.110).lerp(vec3(0.600, 0.250, 0.170), smooth(4.0, 17.0, q.z + 3.0 * cloud));
    let c = c.lerp(vec3(0.600, 0.225, 0.215), 0.9 * smooth(18.0, 42.0, q.z - 0.9 * q.y + 5.0 * cloud));
    // Worn white threads, and small stains.
    let worn = smooth(0.62, 0.95, clouds(vec2(q.z * 0.5 + q.y * 0.3, q.y * 1.3 - q.z * 0.2)).abs());
    let stain = smooth(0.55, 1.0, clouds(side * 0.7 + 9.0));
    c.lerp(vec3(0.720, 0.620, 0.520), 0.35 * worn).lerp(vec3(0.330, 0.140, 0.075), 0.35 * stain) * (1.0 + 0.10 * cloud)
}

/// The teeth along the edge of the bill, 1 between two of them.
fn teeth(q: Vec3, h: f32) -> f32 {
    let saw = (q.z / 1.5).fract().abs();
    smooth(0.02, -0.02, h - 0.10 * (1.0 - saw)) * smooth(2.0, 8.0, q.z) * smooth(46.0, 40.0, q.z)
}

fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let c = dye(q) * (1.0 + 0.08 * sheets(q));
    let c = c.lerp(vec3(0.600, 0.220, 0.220), 0.6 * smooth(0.30, 0.12, h));
    let c = c.lerp(vec3(0.640, 0.590, 0.530), 0.8 * smooth(45.0, 54.0, q.z));
    if upper {
        c.lerp(vec3(0.130, 0.045, 0.035), 0.85 * teeth(q, h)).lerp(vec3(0.090, 0.012, 0.012), 0.95 * slit(q, HOLE[0], HOLE[1], [1.5, 2.3]))
    } else {
        c * 0.9
    }
}

fn cut(q: Vec3, h: f32, upper: bool) -> f32 {
    let side = vec2(q.z, q.y);
    let rough = 0.05 * sheets(q) + 0.12 * clouds(side * 0.45) + 0.03 * clouds(side * 1.6);
    let edge = 0.25 * smooth(0.10, 0.0, h) + rough;
    if upper {
        edge + 0.5 * teeth(q, h) + 1.4 * slit(q, HOLE[0], HOLE[1], [1.2, 1.9]) - 0.35 * slit(q, HOLE[0], HOLE[1], [2.4, 3.2])
    } else {
        edge + 0.12 * seam(q.y + 0.6, 0.6)
    }
}

fn skin(q: Vec3) -> (Vec3, f32) {
    let side = vec2(q.z, q.y);
    let fold = (q.z * 2.6 + 0.8 * q.y + 2.0 * clouds(side * 0.4)).sin() * smooth(9.0, 2.0, q.y.abs());
    (dye(q), 0.20 * clouds(side * 0.6) + 0.16 * fold)
}

static ARM: Arm = Arm {
    shoulder: vec3(74.0, -276.0, -232.0),
    front: &[[-42.5, 53.3], [68.0, 20.5], [170.0, 1.0], [350.0, -6.1], [415.0, -12.3], [480.0, -8.2]],
    thick: &[[-42.5, 34.9], [68.0, 26.7], [170.0, 19.5], [350.0, 11.3], [480.0, 4.1]],
    chord: 205.0,
    elbow: 170.0,
    wrist: 350.0,
    tips: 480.0,
    size: 1.05,
};

pub static GREYLAG: Kind = Kind {
    name: "greylag goose",
    who: foreplay_eyes::AnimalEye::Goose,
    stand: Shape {
        line: &[
            [0.0, -8.4, 45.0, 18.7, 17.5],
            [0.2, -15.6, 51.4, 21.6, 20.5],
            [0.0, -23.0, 57.2, 23.6, 23.5],
            [-1.4, -30.4, 60.8, 24.9, 25.0],
            [-3.7, -37.5, 63.6, 26.6, 25.5],
            [-8.7, -43.7, 65.3, 26.8, 25.5],
            [-15.5, -48.6, 61.1, 27.5, 25.6],
            [-23.5, -52.1, 56.3, 29.0, 25.8],
            [-32.4, -54.6, 52.7, 31.0, 25.6],
            [-42.5, -56.6, 48.6, 32.5, 25.2],
            [-53.4, -58.3, 44.6, 33.0, 24.6],
            [-65.2, -59.6, 41.2, 32.5, 24.0],
            [-90.0, -60.5, 37.0, 30.0, 23.5],
            [-120.0, -61.5, 33.5, 27.0, 23.5],
            [-150.0, -62.0, 31.0, 27.0, 24.5],
            [-180.0, -62.0, 32.5, 26.0, 28.0],
            [-205.1, -62.6, 38.0, 25.8, 32.0],
            [-250.6, -54.7, 56.3, 37.0, 44.2],
            [-299.2, -68.2, 79.6, 81.4, 69.6],
            [-342.0, -97.8, 111.4, 123.7, 92.7],
            [-381.0, -141.6, 141.3, 143.3, 104.8],
            [-412.1, -189.9, 152.2, 150.9, 108.5],
            [-434.0, -228.6, 157.5, 149.4, 107.8],
            [-456.0, -279.1, 146.1, 146.1, 104.0],
            [-480.3, -364.9, 125.1, 125.1, 88.0],
            [-489.6, -436.3, 95.8, 95.8, 64.0],
            [-488.9, -500.6, 60.4, 60.4, 42.0],
            [-491.7, -554.1, 36.2, 36.2, 30.0],
            [-494.9, -566.7, 29.0, 29.0, 30.8],
            [-499.4, -584.9, 14.5, 14.5, 32.0],
            [-505.7, -610.1, 7.2, 7.2, 33.6],
            [-513.4, -640.9, 5.4, 5.4, 35.6],
        ],
        marks: [327.5, 778.3, 896.2],
        bow: 0.0,
    },
    fly: Shape {
        line: &[
            [0.0, -8.4, 45.0, 18.7, 17.5],
            [0.2, -15.6, 51.4, 21.6, 20.5],
            [0.0, -23.0, 57.2, 23.6, 23.5],
            [-1.4, -30.4, 60.8, 24.9, 25.0],
            [-3.7, -37.5, 63.6, 26.6, 25.5],
            [-8.7, -43.7, 65.3, 26.8, 25.5],
            [-15.5, -48.6, 61.1, 27.5, 25.6],
            [-23.5, -52.1, 56.3, 29.0, 25.8],
            [-32.4, -54.6, 52.7, 31.0, 25.6],
            [-42.5, -56.6, 48.6, 32.5, 25.2],
            [-53.4, -58.3, 44.6, 33.0, 24.6],
            [-65.2, -59.6, 41.2, 32.5, 24.0],
            [-90.0, -60.7, 37.0, 30.0, 23.5],
            [-119.7, -64.7, 33.5, 27.0, 23.5],
            [-148.4, -73.7, 31.0, 27.0, 24.5],
            [-174.1, -89.1, 32.5, 26.0, 28.0],
            [-191.5, -107.2, 38.0, 25.8, 32.0],
            [-213.9, -147.6, 56.3, 37.0, 44.2],
            [-220.0, -197.6, 79.6, 81.4, 69.6],
            [-222.6, -249.6, 111.4, 123.7, 92.7],
            [-225.5, -308.2, 141.3, 143.3, 104.8],
            [-228.4, -365.5, 152.2, 150.9, 108.5],
            [-230.6, -410.0, 157.5, 149.4, 107.8],
            [-233.4, -465.0, 146.1, 146.1, 104.0],
            [-237.8, -554.0, 125.1, 125.1, 88.0],
            [-241.4, -626.0, 95.8, 95.8, 64.0],
            [-244.6, -690.2, 60.4, 60.4, 42.0],
            [-247.3, -743.7, 36.2, 36.2, 30.0],
            [-247.9, -756.7, 29.0, 29.0, 43.1],
            [-248.9, -775.4, 14.5, 14.5, 44.8],
            [-250.2, -801.3, 7.2, 7.2, 47.0],
            [-251.8, -833.0, 5.4, 5.4, 49.8],
        ],
        marks: [327.5, 778.3, 896.2],
        bow: 0.0,
    },
    bill: Bill {
        ridge: &[[0.8, 35.6], [10.1, 27.0], [19.3, 19.3], [27.7, 14.4], [36.1, 11.4], [44.5, 9.1], [51.2, 6.4], [56.3, 2.0], [58.4, -2.6], [59.1, -6.0]],
        mouth: &[[-5.7, 2.0], [0.0, 0.0], [9.2, -0.8], [19.3, 0.0], [34.4, -0.2], [46.2, -2.7], [52.9, -4.5], [59.1, -6.2]],
        lip: &[[-5.7, 1.7], [0.0, -0.3], [9.2, -1.2], [19.3, -0.5], [34.4, -0.7], [46.2, -3.2], [52.9, -5.0], [58.0, -6.2]],
        under: &[[-6.7, -17.3], [0.8, -15.6], [9.2, -11.4], [19.3, -8.6], [27.7, -7.6], [39.5, -6.7], [51.2, -7.6], [58.1, -6.9]],
        gape: &[[-3.0, 0.0], [0.0, 0.0], [5.0, 0.2]],
        bare: &[[13.4, 25.2], [5.9, 28.1], [3.5, 25.5], [3.2, 18.8], [4.5, 12.9], [2.2, 8.4], [-1.5, 4.5], [-1.2, 0.0], [2.2, -6.4], [14.3, -8.1]],
        root: &[[-3.0, 5.0], [4.0, 2.0], [10.0, 1.0], [18.0, 0.0]],
        wide: &[[-6.0, 17.5], [6.0, 14.6], [20.0, 12.2], [40.0, 10.6], [49.0, 9.8], [55.0, 7.2], [58.0, 4.0], [59.2, 0.6]],
        eye: vec2(29.6, -26.0),
        jaw: 17.0,
        horn,
        cut,
        skin,
        clear: 0.06,
        wear: 0.65,
    },
    ball: 9.0,
    open: 6.3,
    iris: vec3(0.0060, 0.0035, 0.0022),
    pupil: 0.45,
    fleck: (vec3(0.0060, 0.0035, 0.0022), 0.0),
    lid: Lid {
        ring: vec3(0.640, 0.250, 0.035),
        bead: vec3(0.640, 0.250, 0.035),
        beads: 50.0,
        bold: 0.12,
        fat: 0.20,
        corners: [0.22, 0.12],
        shade: 0.02,
        almond: [0.40, 0.64],
    },
    plumes: &[[0.0, 3.0], [0.16, 5.0], [0.28, 10.0], [0.45, 17.0], [0.8, 22.0], [1.2, 38.0], [2.0, 54.0], [3.0, 64.0], [4.0, 70.0]],
    slim: 0.46,
    bare: |_, q| naked(q),
    brow: 0.4,
    throat: 0.0,
    sleek: 0.7,
    crest: [0.72, 0.0, 0.0],
    shut: Shut {
        bend: 395.0,
        long: 420.0,
        top: &[[0.00, 1.00], [0.15, 0.66], [0.50, 0.40], [1.00, 0.40]],
        low: &[[0.00, 1.45], [0.20, 1.75], [0.60, 1.70], [1.00, 1.35]],
        hand: 330.0,
        arm: 265.0,
        lance: 0.0,
        small: 1.0,
        droop: 0.2,
    },
    arm: &ARM,
    reach: &[[-42.5, 188.6], [170.0, 172.2], [350.0, 147.6], [415.0, 110.7], [480.0, 82.0]],
    hand: &[252.0, 266.0, 283.5, 304.5, 325.5, 343.0, 350.0, 350.0, 332.5, 294.0],
    arms: (18, [257.0, 226.8]),
    fingers: 0.1,
    tail: Tail { pairs: 9, long: [140.0, 125.0], half: 21.0, fan: 0.4, rest: 0.25 },
    legs: Legs {
        hip: vec3(52.0, -443.1, -250.6),
        hock: vec3(56.0, -614.6, -257.7),
        foot: vec3(56.0, -688.9, -236.3),
        thick: 6.0,
        toe: 88.0,
        make: &Foot {
            toes: &[Toe { turn: -2.85, long: 0.24, fat: 0.7, bones: &[0.62, 0.38], web: 0.0 }, Toe { turn: -0.5, long: 0.8, fat: 0.92, bones: &[0.55, 0.45], web: 1.0 }, Toe { turn: -0.04, long: 1.0, fat: 1.0, bones: &[0.42, 0.33, 0.25], web: 0.96 }, Toe { turn: 0.42, long: 0.95, fat: 0.96, bones: &[0.34, 0.25, 0.21, 0.20], web: 1.0 }],
            middle: 2,
            free: 0.1,
            cut: 0.1,
            plates: true,
            deep: 1.08,
            claw: 2.6,
            comb: false,
            grip: 0.10,
            plate: vec3(0.620, 0.260, 0.170),
            grain: vec3(0.496, 0.208, 0.136),
            line: vec3(0.837, 0.351, 0.230),
            worn: vec3(0.868, 0.364, 0.238),
            web: vec3(0.527, 0.221, 0.145),
            vein: vec3(0.434, 0.182, 0.119),
            sole: vec3(0.558, 0.234, 0.153),
            joint: vec3(0.465, 0.195, 0.128),
            horn: [vec3(0.050, 0.046, 0.044), vec3(0.016, 0.015, 0.015)],
            blot: (Vec3::ZERO, 0.0),
        },
        tucked: 884.8,
        boots: 0.0,
    },
    paint,
    manner: Manner {
        speed: 17.0,
        way: &air::GREYLAG,
        span: 1.65,
        tip: [0.08, 0.16],
        busy: false,
        waves: 0.0,
        bow: 0.0,
        gaze: 0.8,
    },
    hunt: Hunt::Snatch,
    draft: 0.4,
    face: Face {
        deep: 0.70,
        hackle: 0.0,
        closed: Some(closed),
        sheen: 0.0,
        ..Face::PLAIN
    },
    flipper: None,
    fowl: None,
};
