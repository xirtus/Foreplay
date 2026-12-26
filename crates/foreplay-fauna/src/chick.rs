//! The chick of the hen, about a week out of the egg. Its outline comes from a
//! photograph of the very chick that stands beside our hen (iNaturalist
//! 72319326); shank and toe are those of measured hatchlings (29 and 20 mm;
//! doi:10.18016/ksutarimdoga and Turkish Journal of Nature and Science, article
//! 838268). Its weight is an estimate from its size: some 50 g.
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
        [4.0, -2.0, 6.6, 6.4, 6.4],
        [3.4, -8.0, 11.4, 8.6, 10.2],
        [2.8, -16.0, 13.2, 10.0, 12.4],
        [0.5, -24.0, 13.4, 10.0, 12.6],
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
        &[[0.0, 2.6], [0.12, 4.0], [0.4, 7.0], [0.8, 9.0], [1.2, 11.0], [2.0, 12.5], [3.0, 12.0]],
        q,
    );
    Some(Cut {
        long,
        half: 0.40 + 0.13 * long,
        point: 0.75,
        loose: 1.0,
        fall: 0.25 * smooth(0.0, 0.6, r.abs()) * smooth(2.4, 1.6, r.abs()),
        lift: 0.8 + 0.22 * long,
        base: 0.2,
    })
}

fn paint(s: Spot) -> Vec3 {
    let r = s.r.abs();
    let run = spots(vec2(3.0 * s.q + 41.0 * s.own, 2.0 * r));
    let tone = (0.84 + 0.32 * s.own) * (1.0 + 0.10 * run);
    let gold = vec3(0.560, 0.215, 0.050);
    let pale = vec3(0.640, 0.390, 0.165);
    let brown = vec3(0.110, 0.036, 0.0125);
    let black = vec3(0.022, 0.012, 0.0075);
    if matches!(s.kind, QUILL | TERTIAL) {
        return vec3(0.150, 0.100, 0.070) * tone;
    }
    // Borders of the stripes are never quite straight.
    let r = r + 0.07 * run + 0.05 * (s.own - 0.5);
    let head = smooth(1.05, 0.70, s.q);
    // Ginger on head and flank, paler under the throat and below.
    let low = smooth(1.7, 2.8, r);
    let c = gold.lerp(pale, 0.25 + 0.60 * low * (1.0 - 0.5 * head));
    let c = if s.kind == COVERT {
        gold.lerp(brown, 0.55 * smooth(0.3, 0.9, s.own))
    } else {
        // The pale stripe on either side.
        let c = c.lerp(pale * 1.05, (1.0 - head) * smooth(0.40, 0.52, r) * smooth(1.0, 0.8, r));
        // A thin broken line below it, on the hind part.
        let line = smooth(0.94, 1.02, r) * smooth(1.22, 1.12, r) * smooth(1.4, 1.8, s.q);
        c.lerp(black, 0.8 * line)
    };
    let half = 0.44 - 0.20 * head;
    let on = smooth(half + 0.05, half - 0.05, r) * smooth(0.18, 0.40, s.q);
    let rim = smooth(half - 0.20, half - 0.06, r) * (1.0 - 0.6 * head);
    let c = c.lerp(brown.lerp(black, rim), on * (1.0 - 0.35 * head));
    // Down is darker at the root, and lets the light through at the tip.
    c * tone * (0.62 + 0.50 * smooth(0.05, 0.8, s.u))
}

fn horn(q: Vec3, h: f32, upper: bool) -> Vec3 {
    let cloud = clouds(vec2(q.z, q.y) * 0.6);
    let c = vec3(0.620, 0.240, 0.115).lerp(vec3(0.660, 0.360, 0.170), if upper { smooth(0.2, 0.8, h) } else { 0.2 });
    let c = c.lerp(vec3(0.700, 0.540, 0.380), smooth(7.5, 10.4, q.z));
    let hole = hole(q);
    c * (1.0 + 0.08 * cloud) * (1.0 - 0.75 * hole)
}

/// The slit of its nostril.
fn hole(q: Vec3) -> f32 {
    crate::beak::slit(q, [3.6, 2.4], [0.2, 3.4], [0.45, 0.5])
}

static ARM: Arm = Arm {
    shoulder: vec3(9.0, -28.0, -38.0),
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
            [4.0, -2.0, 9.0, 8.0, 8.0],
            [3.4, -8.0, 14.6, 11.4, 13.0],
            [2.8, -16.0, 17.4, 14.0, 16.4],
            [0.5, -24.0, 18.6, 15.0, 17.6],
            [-6.0, -30.5, 18.6, 18.0, 17.8],
            [-15.0, -34.0, 20.0, 24.0, 20.0],
            [-26.0, -36.0, 23.6, 33.0, 25.4],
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
            [4.0, -2.0, 9.0, 8.0, 8.0],
            [3.4, -8.0, 14.6, 11.4, 13.0],
            [2.4, -16.0, 17.0, 14.0, 16.4],
            [0.5, -24.0, 17.6, 16.0, 17.6],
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
        ridge: &[[-6.0, 8.6], [-3.0, 7.8], [0.0, 6.7], [3.5, 5.0], [7.0, 3.2], [9.6, 1.3], [10.8, -0.7]],
        mouth: &[[-6.0, -1.9], [-3.0, -1.6], [0.0, -1.4], [4.0, -1.2], [8.0, -0.9], [10.6, -1.0]],
        lip: &[[-6.0, -2.1], [-3.0, -1.8], [0.0, -1.6], [4.0, -1.4], [8.0, -1.1], [9.6, -1.1]],
        under: &[[-6.0, -6.2], [-3.0, -5.4], [0.0, -4.6], [4.0, -3.5], [8.0, -2.2], [9.6, -1.6]],
        gape: &[[-6.8, -2.6], [-5.0, -2.0], [-3.0, -1.6], [0.0, -1.4]],
        bare: &[
            [3.0, 6.0], [-0.6, 7.6], [-3.0, 7.6], [-3.8, 4.6], [-4.4, 1.4], [-6.8, -1.2],
            [-7.4, -3.0], [-5.0, -4.8], [-1.0, -5.2], [3.0, -4.0],
        ],
        root: &[[-7.0, -3.0], [-4.4, -2.0], [-1.6, -3.6], [1.5, -2.4], [5.0, -1.2], [8.0, -1.6], [14.0, -3.0]],
        wide: &[[-6.0, 6.4], [-3.0, 5.7], [0.0, 4.7], [4.0, 3.4], [8.0, 2.0], [10.8, 0.6]],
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
    open: 3.3,
    iris: vec3(0.030, 0.020, 0.014),
    pupil: 0.56,
    fleck: (vec3(0.050, 0.034, 0.022), 0.3),
    lid: crate::beak::Lid {
        ring: vec3(0.420, 0.210, 0.090),
        bead: vec3(0.480, 0.260, 0.120),
        beads: 44.0,
        bold: 0.10,
        fat: 0.20,
        corners: [0.16, 0.14],
        shade: 0.06,
    },
    plumes: &[[0.0, 3.0], [0.4, 7.0], [1.0, 10.0], [2.0, 12.0], [4.0, 10.0]],
    brow: 0.8,
    throat: 0.55,
    shut: Shut {
        bend: 50.0,
        long: 38.0,
        top: &[[0.0, 1.15], [0.5, 1.20], [1.0, 1.50]],
        low: &[[0.0, 1.80], [0.5, 2.00], [1.0, 1.95]],
        hand: 22.0,
        arm: 18.0,
        lance: 0.4,
        small: 0.45,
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
        thick: 2.15,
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
