//! The chick of the hen, about a week out of the egg. Its outline comes from a
//! photograph of the very chick that stands beside our hen (iNaturalist
//! 72319326); shank and toe are those of measured hatchlings (29 and 20 mm;
//! <https://dergipark.org.tr/en/pub/turkjans/article/838268>). Its weight is an estimate from its size: some 50 g.
//!
//! It wears down, not feathers: tufts of loose barbs without a shaft that
//! stand off the skin all over, twice as thick as the body under them seems to
//! need. A broad brown stripe with black borders runs down its back between
//! two pale ones, and a dark line behind the eye.

use crate::beak::{Bill, clouds};
use crate::coat::smooth;
use crate::fowl::{COCK, Cut, Fowl};
use crate::seabird::{COVERT, Face, Kind, Legs, QUILL, Shape, Shut, Spot, TERTIAL, Tail};
use crate::shape::spots;
use crate::webfoot::Foot;
use crate::wing::{Arm, Manner, level};
use bevy_math::{Vec2, Vec3, vec2, vec3};

const WING: f32 = 0.22;

static DOWN: Fowl = Fowl {
    bare: &[
        [-1.1, -5.6, 10.6, 3.5, 7.6],
        [-0.7, -9.0, 12.8, 5.5, 10.4],
        [-0.2, -16.0, 15.0, 7.8, 13.0],
        [-0.8, -24.0, 14.7, 10.0, 12.6],
        [-6.0, -30.5, 11.6, 11.0, 11.4],
        [-15.0, -34.0, 11.0, 14.0, 11.6],
        [-26.0, -36.0, 14.0, 21.0, 15.5],
        [-40.0, -36.5, 18.0, 25.0, 19.0],
        [-55.0, -36.0, 20.0, 26.0, 20.0],
        [-70.0, -36.0, 17.0, 21.0, 18.0],
        [-81.0, -37.0, 10.0, 12.0, 12.0],
        [-89.0, -38.0, 3.0, 3.0, 4.0],
    ],
    flaps: &[],
    cut,
    train: &[],
    sheen: |_| Vec2::ZERO,
    glow: |_| Vec3::ZERO,
    spur: [0.0, 0.0],
};

fn cut(q: f32, r: f32) -> Option<Cut> {
    let long = level(
        &[[0.0, 1.8], [0.12, 2.8], [0.4, 5.0], [0.8, 7.2], [1.2, 11.0], [2.0, 12.5], [3.0, 12.0]],
        q,
    );
    let r = r.abs();
    // The little wing stands out as a pad of its own.
    let wing = smooth(1.10, 1.22, q) * smooth(1.92, 1.80, q) * smooth(1.0, 1.2, r) * smooth(2.0, 1.8, r);
    let long = long * (1.0 - 0.35 * wing);
    Some(Cut {
        comb: 1.0,
        lock: 0.0,
        long,
        half: 0.40 + 0.13 * long,
        point: 0.75,
        loose: 1.0,
        fall: 0.25 * smooth(0.0, 0.6, r) * smooth(2.4, 1.6, r),
        lift: 0.5 + 0.8 * smooth(0.3, 0.9, q) + 0.18 * long + 0.8 * wing,
        base: 0.2 + 2.9 * wing,
    })
}

fn paint(s: Spot) -> Vec3 {
    let r = s.r.abs();
    let run = spots(vec2(3.0 * s.q + 41.0 * s.own, 2.0 * r));
    let tone = (0.84 + 0.32 * s.own) * (1.0 + 0.10 * run);
    let gold = vec3(0.500, 0.190, 0.055);
    let pale = vec3(0.600, 0.385, 0.190);
    let brown = vec3(0.200, 0.066, 0.022);
    let black = vec3(0.022, 0.012, 0.0075);
    if s.kind == QUILL {
        // Grey sheaths, open and pale at the tip.
        return vec3(0.215, 0.180, 0.155).lerp(pale, smooth(0.70, 0.92, s.u)) * tone;
    }
    // Borders of the stripes are never quite straight.
    let r = r + 0.07 * run + 0.05 * (s.own - 0.5);
    let head = smooth(1.05, 0.70, s.q);
    // Ginger on head and flank, paler under the throat and below.
    let low = smooth(1.7, 2.8, r);
    let c = gold.lerp(pale, 0.22 + 0.72 * low * (1.0 - 0.5 * head));
    let c = if matches!(s.kind, COVERT | TERTIAL) {
        gold.lerp(brown, 0.55 * smooth(0.3, 0.9, s.own))
    } else {
        // The pale stripe on either side.
        let c = c.lerp(pale * 1.05, (1.0 - head) * smooth(0.40, 0.52, r) * smooth(1.0, 0.8, r));
        // A thin broken line below it, on the hind part.
        let line = smooth(0.94, 1.02, r) * smooth(1.22, 1.12, r) * smooth(1.4, 1.8, s.q);
        c.lerp(black, 0.8 * line)
    };
    // A black patch behind the wing, and a pale throat.
    let patch = smooth(1.72, 1.84, s.q) * smooth(2.16, 2.04, s.q) * smooth(1.20, 1.34, r) * smooth(1.90, 1.70, r);
    let c = c.lerp(black.lerp(brown, 0.3), 0.85 * patch);
    let c = c.lerp(vec3(0.640, 0.500, 0.320), 0.7 * smooth(0.75, 0.40, s.q) * smooth(1.9, 2.5, r));
    let half = 0.50 - 0.24 * head;
    let on = smooth(half + 0.05, half - 0.05, r) * smooth(0.42, 0.62, s.q);
    let rim = smooth(half - 0.16, half - 0.05, r) * (1.0 - 0.6 * head);
    let c = c.lerp(brown.lerp(black, rim), on * (1.0 - 0.35 * head));
    // Down is darker at the root, and lets the light through at the tip.
    c * tone * (0.62 + 0.50 * smooth(0.05, 0.8, s.u))
}

fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let cloud = clouds(vec2(q.z, q.y) * 0.6);
    let c = vec3(0.620, 0.240, 0.115).lerp(vec3(0.660, 0.360, 0.170), if upper { smooth(0.2, 0.8, h) } else { 0.2 });
    // Yellow at the root of the ridge.
    let c = c.lerp(vec3(0.640, 0.380, 0.070), 0.7 * smooth(3.0, 5.0, q.y) * smooth(4.0, 0.5, q.z));
    let c = c.lerp(vec3(0.700, 0.540, 0.380), smooth(7.5, 10.4, q.z));
    let hole = hole(q);
    c * (1.0 + 0.08 * cloud) * (1.0 - 0.75 * hole)
}

/// The slit of its nostril.
fn hole(q: Vec3) -> f32 {
    crate::beak::slit(q, [3.6, 2.4], [0.2, 3.4], [0.45, 0.5])
}

static ARM: Arm = Arm {
    shoulder: vec3(9.0, -6.0, -38.0),
    front: &[[-3.5, 4.8], [3.1, 1.3], [11.9, 0.2], [23.8, -0.6], [33.2, -2.1], [39.6, -2.5], [45.5, -1.1]],
    thick: &[[-3.5, 3.7], [7.0, 2.9], [17.4, 2.0], [33.2, 1.1], [45.5, 0.4]],
    chord: COCK.arm.chord * WING,
    elbow: COCK.arm.elbow * WING,
    wrist: COCK.arm.wrist * WING,
    tips: COCK.arm.tips * WING,
    size: COCK.arm.size * WING,
};

pub static CHICK: Kind = Kind {
    name: "chick",
    stand: Shape {
        line: &[
            [-1.1, -5.6, 11.6, 4.3, 8.6],
            [-0.7, -9.0, 14.4, 6.9, 12.0],
            [-0.2, -16.0, 17.0, 10.8, 15.4],
            [-0.8, -24.0, 17.3, 15.0, 16.0],
            [-6.0, -30.5, 12.2, 16.8, 14.2],
            [-15.0, -34.0, 13.4, 22.0, 16.0],
            [-26.0, -36.0, 20.0, 31.0, 23.4],
            [-40.0, -36.5, 27.4, 38.0, 29.0],
            [-55.0, -36.0, 29.6, 38.6, 30.4],
            [-70.0, -36.0, 26.6, 32.0, 28.0],
            [-81.0, -37.0, 18.0, 20.0, 20.0],
            [-89.0, -38.0, 6.0, 7.0, 8.0],
        ],
        marks: [44.0, 88.0, 104.0],
        bow: 0.0,
    },
    fly: Shape {
        line: &[
            [-1.1, -5.6, 11.6, 4.3, 8.6],
            [-0.7, -9.0, 14.4, 6.9, 12.0],
            [-0.2, -16.0, 17.0, 10.8, 15.4],
            [-0.8, -24.0, 17.3, 15.6, 16.4],
            [-4.0, -34.0, 19.0, 20.0, 20.0],
            [-9.0, -46.0, 24.0, 27.0, 26.0],
            [-12.0, -62.0, 28.0, 33.0, 30.0],
            [-13.0, -78.0, 26.0, 30.0, 28.0],
            [-12.0, -92.0, 18.0, 20.0, 20.0],
            [-11.0, -101.0, 6.0, 7.0, 8.0],
        ],
        marks: [40.0, 84.0, 96.0],
        bow: 0.0,
    },
    bill: Bill {
        ridge: &[[-3.0, 6.6], [0.0, 5.6], [3.5, 4.2], [7.0, 2.7], [9.6, 1.1], [10.8, -0.6]],
        mouth: &[[-3.0, -1.3], [0.0, -1.2], [4.0, -1.0], [8.0, -0.8], [10.6, -0.8]],
        lip: &[[-3.0, -1.5], [0.0, -1.3], [4.0, -1.2], [8.0, -0.9], [9.6, -0.9]],
        under: &[[-3.0, -4.5], [0.0, -3.9], [4.0, -2.9], [8.0, -1.8], [9.6, -1.3]],
        gape: &[[-6.8, -2.2], [-5.0, -1.7], [-3.0, -1.3], [0.0, -1.2]],
        bare: &[
            [3.0, 5.0], [1.0, 6.0], [-1.0, 5.6], [-1.6, 3.4], [-2.4, 1.0], [-5.4, -1.0],
            [-5.8, -2.4], [-3.6, -3.8], [0.0, -4.2], [3.0, -3.4],
        ],
        root: &[[-7.0, -3.0], [-4.4, -2.0], [-1.6, -3.6], [1.5, -2.4], [5.0, -1.2], [8.0, -1.6], [14.0, -3.0]],
        wide: &[[-3.0, 4.8], [0.0, 4.0], [4.0, 2.9], [8.0, 1.7], [10.8, 0.5]],
        eye: vec2(2.6, -13.4),
        jaw: 7.0,
        horn,
        cut: |q, _, _| 0.4 * hole(q),
        skin: |q| {
            let run = spots(vec2(q.z, q.y) * 1.6);
            (vec3(0.600, 0.270, 0.120) * (1.0 + 0.08 * run), 0.05 * run)
        },
        clear: 0.35,
        wear: 0.05,
    },
    ball: 5.0,
    open: 3.2,
    iris: vec3(0.030, 0.020, 0.014),
    pupil: 0.56,
    fleck: (vec3(0.050, 0.034, 0.022), 0.3),
    lid: crate::beak::Lid {
        ring: vec3(0.400, 0.235, 0.110),
        bead: vec3(0.470, 0.300, 0.150),
        beads: 44.0,
        bold: 0.10,
        fat: 0.12,
        corners: [0.16, 0.14],
        shade: 0.06,
        almond: [0.0, 1.0],
    },
    plumes: &[[0.0, 3.0], [0.4, 7.0], [1.0, 10.0], [2.0, 12.0], [4.0, 10.0]],
    brow: 0.25,
    throat: 0.3,
    shut: Shut {
        bend: 54.0,
        long: 48.0,
        top: &[[0.0, 1.15], [0.5, 1.20], [1.0, 1.50]],
        low: &[[0.0, 1.80], [0.5, 2.00], [1.0, 1.95]],
        hand: 30.0,
        arm: 25.0,
        lance: 0.4,
        small: 0.45,
        droop: 0.0,
    },
    arm: &ARM,
    reach: &[[-3.5, 16.0], [16.0, 16.0], [33.0, 14.0], [40.0, 12.0], [45.5, 9.0]],
    hand: &[14.0, 15.0, 16.0, 17.0, 18.0, 18.0, 18.0, 17.0, 15.0, 12.0],
    arms: (10, [13.0, 12.0]),
    tail: Tail {
        long: [10.0, 10.0],
        half: 3.0,
        ..COCK.tail
    },
    legs: Legs {
        hip: vec3(9.5, -62.0, -30.0),
        hock: vec3(9.0, -87.0, -42.0),
        foot: vec3(10.5, -113.0, -32.0),
        thick: 2.5,
        toe: 21.0,
        make: &Foot {
            plate: vec3(0.620, 0.290, 0.060),
            grain: vec3(0.560, 0.250, 0.055),
            line: vec3(0.420, 0.170, 0.035),
            worn: vec3(0.660, 0.360, 0.110),
            joint: vec3(0.640, 0.310, 0.075),
            sole: vec3(0.600, 0.330, 0.120),
            claw: 1.2,
            horn: [vec3(0.560, 0.400, 0.260), vec3(0.400, 0.260, 0.160)],
            ..*COCK.legs.make
        },
        tucked: 80.0,
        ..COCK.legs
    },
    paint,
    manner: Manner {
        speed: 2.0,
        span: 0.127,
        ..COCK.manner
    },
    face: Face {
        deep: 0.80,
        sheen: 0.15,
        ..Face::PLAIN
    },
    fowl: Some(&DOWN),
    ..COCK
};
