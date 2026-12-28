//! The American flamingo in the air, in millimetres: neck and legs stretched
//! out, black quills under coral. It looks along +z, its left is +x.
//! Head and bill are the ones of its portrait on the shore, measured from a
//! photograph; the open wing follows photographs of birds in flight and the
//! usual span of 1.4 to 1.5 m. Its beat follows from weight, span and wing
//! area as Pennycuick (1996) has it.

use crate::coat::smooth;
use crate::flesh::Body;
use crate::plumage::{Feather3, Loft, Slice, Vane, coat};
use crate::shape::{luck, spots};
use crate::wing::{
    Arm, Clay, Flight, Held, Laid, Manner, RUDDER, SKULL, TRUNK, Wing, hinges, level,
};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use foreplay_motion::animal::air;
use std::f32::consts::{PI, TAU};

/// What a feather is.
pub const BREAST: u8 = 0;
pub const PLUMES: u8 = 2;
pub const QUILL: u8 = 3;
pub const TAIL: u8 = 4;
/// The quills of the hand and of the arm, black.
pub const HAND_QUILL: u8 = 10;
pub const ARM_QUILL: u8 = 11;
/// The longest coverts, the rest of them, and those below.
pub const GREATER: u8 = 12;
pub const LESSER: u8 = 13;
pub const LINING: u8 = 14;
/// The soft ones between quills and back.
pub const TERTIAL: u8 = 15;

pub const CORAL: Vec3 = Vec3::new(0.72, 0.165, 0.110);
pub const PALE: Vec3 = Vec3::new(0.75, 0.37, 0.325);
pub const FLAME: Vec3 = Vec3::new(0.72, 0.105, 0.058);
const CRIMSON: Vec3 = Vec3::new(0.62, 0.046, 0.034);

const fn slice(y: f32, z: f32, up: f32, down: f32, wide: f32) -> Slice {
    Slice {
        at: Vec3::new(0.0, y, z),
        up,
        down,
        wide,
    }
}

/// From the root of the bill to the root of the tail.
#[must_use]
pub fn trunk() -> Loft {
    Loft::new(
        &[
            slice(20.0, 640.0, 13.6, 14.7, 13.6),
            slice(21.0, 630.5, 21.0, 20.0, 17.3),
            slice(22.0, 618.0, 29.4, 26.0, 21.0),
            slice(21.0, 603.0, 31.5, 29.0, 22.6),
            slice(17.0, 587.0, 28.0, 28.0, 21.5),
            slice(11.0, 570.0, 22.0, 22.5, 18.5),
            slice(4.0, 550.0, 17.5, 18.5, 16.0),
            slice(-6.0, 520.0, 15.0, 15.5, 14.5),
            slice(-19.0, 460.0, 14.0, 14.5, 13.5),
            slice(-30.0, 380.0, 14.5, 15.0, 14.0),
            slice(-35.0, 300.0, 16.0, 16.0, 15.2),
            slice(-33.0, 230.0, 18.5, 19.0, 18.0),
            slice(-25.0, 180.0, 24.0, 26.0, 23.0),
            slice(-14.0, 140.0, 35.0, 39.0, 33.0),
            slice(-6.0, 100.0, 50.0, 55.0, 46.0),
            slice(0.0, 50.0, 61.0, 66.0, 57.0),
            slice(2.0, -20.0, 62.0, 66.0, 60.0),
            slice(3.0, -90.0, 55.0, 57.0, 53.0),
            slice(6.0, -150.0, 41.0, 42.0, 42.0),
            slice(8.0, -200.0, 25.0, 24.0, 29.0),
            slice(9.0, -238.0, 10.0, 9.0, 15.0),
            slice(9.0, -252.0, 2.0, 2.0, 3.0),
        ],
        Vec3::Y,
    )
}

/// The eye, back from the bill and round from the top.
pub const EYE_AT: Vec2 = Vec2::new(24.0, 1.12);
const BALL: f32 = 7.6;

/// Where the skin of the head is bare: less than nothing from the bill to round
/// the eye.
#[must_use]
pub fn bare(a: f32, r: f32) -> f32 {
    let r = r.abs();
    let lore = (a - 13.0 - 7.0 * smooth(0.9, 1.3, r) + 9.0 * smooth(1.9, 2.4, r)) / 5.0;
    let ring = (vec2(a - EYE_AT.x, (r - EYE_AT.y) * 21.0).length() - 6.9) / 1.6;
    lore.min(ring)
}

#[must_use]
pub fn vane(long: f32, half: f32, loose: f32) -> Vane {
    Vane {
        long,
        half: [half; 2],
        tip: 0.75,
        pitch: (0.35 + 0.006 * long).min(0.9),
        slant: 1.1,
        loose,
        shaft: 0.12 + 0.004 * long,
        down: 0.22,
        point: 0.0,
    }
}

#[must_use]
pub fn plume(root: Vec2, kind: u8, vane: Vane, rise: [f32; 2], seed: u64) -> Feather3 {
    Feather3 {
        vane,
        root,
        aim: 0.0,
        rise,
        sunk: true,
        dome: 0.08,
        kind,
        seed,
    }
}

/// The feathers of head, neck and body, and the tail.
#[must_use]
pub fn dress(body: &Loft) -> Vec<Feather3> {
    let mut all = coat(body, 31, [8.0, 868.0], |a, r, _| {
        if a < 60.0 && bare(a, r) < 0.6 {
            return None;
        }
        let low = smooth(1.5, 2.2, r.abs());
        let long = 10.0
            + 5.0 * smooth(60.0, 200.0, a)
            + 20.0 * smooth(440.0, 560.0, a)
            + 26.0 * smooth(560.0, 720.0, a);
        let half = long * (0.36 - 0.07 * smooth(440.0, 560.0, a));
        let lift = (1.0 + 0.030 * long) * (0.7 + 0.6 * luck(a, r));
        let mut one = plume(vec2(a, r), BREAST, vane(long, half, 0.9), [0.4, lift], 1);
        one.aim = 0.25 * (luck(r, a) - 0.5) * (1.0 - 0.5 * low);
        Some(one)
    });
    // Those of the shoulder hang back over the root of the wing.
    for side in [1.0f32, -1.0] {
        for i in 0..64u64 {
            let t = i as f32 / 63.0;
            let me = 5_000 + i + if side > 0.0 { 0 } else { 200 };
            let j = |k: f32| luck(me as f32 * 0.0137, k) - 0.5;
            let mut f = vane(85.0 + 70.0 * t + 36.0 * j(1.0), 10.0 + 4.0 * j(2.0), 0.9);
            f.tip = 0.9;
            f.shaft = 0.55;
            let round = 0.25 + 1.02 * (i as f32 * 0.618_034).fract();
            let mut one = plume(
                vec2(556.0 + 150.0 * t + 24.0 * j(3.0), side * round),
                PLUMES,
                f,
                [3.0 + 3.0 * j(5.0), 7.0 + 6.0 * j(6.0)],
                me,
            );
            one.aim = side * (0.16 + 0.20 * j(4.0));
            all.push(one);
        }
    }
    for i in 0..12 {
        let t = i as f32 / 11.0 * 2.0 - 1.0;
        let mut f = vane(122.0 - 16.0 * t.abs(), 12.0, 0.3);
        f.tip = 0.4;
        f.shaft = 0.8;
        let mut one = plume(vec2(846.0, 1.15 * t), TAIL, f, [1.0, 0.6], 1_900 + i);
        one.aim = 0.16 * t;
        all.push(one);
    }
    all
}

/// Colour at `u` along a feather, from above or from below.
#[must_use]
pub fn tint(f: &Feather3, u: f32, below: bool) -> Vec3 {
    let own = luck(f.seed as f32 * 0.37 % 97.0, 5.0);
    let tone = 0.90 + 0.20 * own;
    match f.kind {
        HAND_QUILL | ARM_QUILL | QUILL => {
            Vec3::splat(0.013).lerp(vec3(0.030, 0.024, 0.024), if below { 0.8 } else { own })
        }
        BREAST => {
            let a = f.root.x;
            let far = smooth(560.0, 700.0, a) * smooth(1.3, 2.2, f.root.y.abs());
            let much = 0.06 + 0.22 * own * smooth(480.0, 580.0, a) + 0.16 * far;
            CORAL.lerp(PALE, much) * tone
        }
        PLUMES | TERTIAL => {
            let c = PALE.lerp(FLAME, 0.50 + 0.50 * own);
            c.lerp(vec3(0.80, 0.40, 0.33), 0.40 * smooth(0.45, 1.0, u)) * tone
        }
        GREATER => CORAL.lerp(PALE, 0.10 + 0.45 * own) * tone,
        LESSER => FLAME.lerp(CRIMSON, 0.25 + 0.75 * own) * tone,
        LINING => CRIMSON.lerp(FLAME, 0.7 * own) * tone,
        _ => CORAL.lerp(PALE, 0.35) * tone,
    }
}

const FRONT: &[[f32; 2]] = &[
    [-30.0, 34.0],
    [45.0, 8.0],
    [130.0, -12.0],
    [215.0, -18.0],
    [290.0, -30.0],
    [340.0, -22.0],
    [385.0, 4.0],
    [414.0, 34.0],
];
const THICK: &[[f32; 2]] = &[
    [-30.0, 18.0],
    [60.0, 16.0],
    [160.0, 11.0],
    [290.0, 7.0],
    [414.0, 2.2],
];
/// How far back the coverts reach.
const REACH: &[[f32; 2]] = &[
    [-30.0, 168.0],
    [100.0, 158.0],
    [290.0, 132.0],
    [360.0, 104.0],
    [414.0, 72.0],
];
const WRIST: f32 = 290.0;
pub static ARMS: Arm = Arm {
    shoulder: vec3(44.0, 30.0, 84.0),
    front: FRONT,
    thick: THICK,
    chord: 104.0,
    elbow: 140.0,
    wrist: WRIST,
    tips: 418.0,
    size: 0.55,
};

fn fan(x: f32) -> f32 {
    1.58 - 0.06 * smooth(0.0, 260.0, x) - 1.12 * smooth(262.0, 414.0, x)
}

/// The feathers of an open wing.
#[must_use]
pub fn wing(side: f32) -> Vec<Laid> {
    let mut all = Vec::new();
    let own = if side > 0.0 { 0 } else { 1 << 20 };
    let chance = |a: u64, k: f32| luck((a + own / 1000) as f32 * 0.0137, k) - 0.5;
    let lone = |kind: u8, vane: Vane, seed: u64| {
        let mut f = plume(Vec2::ZERO, kind, vane, [0.0; 2], seed + own);
        f.dome = 0.05;
        f
    };
    let stiff = |long: f32, half: [f32; 2]| {
        let mut f = vane(long, half[0], 0.08);
        f.half = half;
        f.tip = 0.24;
        f.shaft = 1.4;
        f.slant = 1.45;
        f
    };
    // Eleven of the hand.
    let hand = [
        214.0, 224.0, 238.0, 255.0, 275.0, 295.0, 312.0, 325.0, 331.0, 327.0, 308.0,
    ];
    for (i, long) in hand.into_iter().enumerate() {
        let (me, t) = (i as u64, i as f32 / 10.0);
        let half = 25.0 - 5.0 * t;
        let long = long * (1.0 + 0.03 * chance(me, 1.0));
        let x = WRIST - 4.0 + 122.0 * t;
        all.push(Laid {
            feather: lone(
                HAND_QUILL,
                stiff(long, [half, half * (0.70 - 0.28 * t)]),
                300 + me,
            ),
            root: vec2(x, level(FRONT, x) + 34.0 - 19.0 * t),
            quill: true,
            way: 1.48 - 1.16 * t.powf(0.95) + 0.03 * chance(me, 2.0),
            curve: 0.04 + 0.15 * t,
            high: [-1.0, -1.0 + 4.0 * t],
            tilt: 1.9,
            flex: 9.0 + 34.0 * t.powf(1.5),
            notch: 0.30 * smooth(0.45, 0.8, t),
        });
    }
    // Of the arm: black ones, and coral ones where it meets the back.
    for i in 0..27u64 {
        let k = i as f32;
        let x = WRIST - 16.0 - 11.4 * k;
        let last = smooth(19.0, 22.0, k);
        let long = 206.0 - 0.6 * k + 14.0 * last - 44.0 * smooth(22.0, 27.0, k);
        let long = long * (1.0 + 0.04 * chance(40 + i, 1.0));
        let black = i < 21;
        all.push(Laid {
            feather: lone(
                if black { ARM_QUILL } else { TERTIAL },
                stiff(long, [17.0, 11.0]),
                340 + i,
            ),
            root: vec2(x, level(FRONT, x) + 50.0),
            quill: true,
            way: 1.49 + 0.006 * k + 0.03 * chance(40 + i, 2.0),
            curve: 0.05,
            high: [0.6 * last, 1.2 * last],
            tilt: 1.7,
            flex: 4.0 + 4.0 * chance(40 + i, 3.0),
            notch: 0.0,
        });
    }
    // Rows of coverts: how long, and how far back each reaches.
    let rows: [(f32, f32); 11] = [
        (106.0, 1.0),
        (82.0, 0.82),
        (66.0, 0.68),
        (54.0, 0.565),
        (45.0, 0.465),
        (38.0, 0.38),
        (32.0, 0.305),
        (27.0, 0.24),
        (23.0, 0.18),
        (20.0, 0.13),
        (17.0, 0.085),
    ];
    for face in [1.0f32, -1.0] {
        for (row, (long, to)) in rows.into_iter().enumerate() {
            let k = row as f32;
            let half = long * (0.150 + 0.011 * k);
            let gap = half * 1.02;
            for i in 0..(452.0 / gap) as usize {
                let me = 1000 * (row as u64 + 1) + i as u64 + u64::from(face > 0.0) * 40_000;
                let x = -36.0 + gap * (i as f32 + 0.5 * (row % 2) as f32 + 0.35 * chance(me, 1.0));
                let far = smooth(250.0, 410.0, x);
                let long = long * (1.0 - 0.28 * far) * (1.0 + 0.16 * chance(me, 2.0));
                let end = level(REACH, x) * to * (1.0 + 0.10 * chance(me, 7.0));
                let half = half * (1.0 - 0.2 * far) * (1.0 + 0.2 * chance(me, 8.0));
                let mut f = vane(long, half, 0.5);
                f.down = 0.08;
                f.tip = 0.6;
                let kind = if face < 0.0 {
                    LINING
                } else if row < 2 && x < WRIST - 10.0 {
                    GREATER
                } else {
                    LESSER
                };
                let high = [0.5 + 0.42 * k, 1.0 + 0.45 * k].map(|h| h + 0.7 * chance(me, 3.0));
                let root = (end - long * fan(x).sin()).max(1.5);
                all.push(Laid {
                    feather: lone(kind, f, me),
                    root: vec2(x, root * face),
                    quill: false,
                    way: fan(x) + 0.14 * chance(me, 4.0),
                    curve: 0.06,
                    high,
                    tilt: 0.4,
                    flex: 0.0,
                    notch: 0.0,
                });
            }
        }
    }
    all
}

/// What a place of the trunk hangs on, `a` back from the bill: the upper neck
/// gives way when the head turns.
#[must_use]
pub fn held(a: f32) -> Held {
    let head = smooth(230.0, 60.0, a);
    ([TRUNK, SKULL, 0, 0], [1.0 - head, head, 0.0, 0.0])
}

fn lone(b: u8) -> Held {
    ([b, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// A dot of the close photograph of its head, on the head as it is held here:
/// a little raised, so that the bill looks ahead.
fn near(x: f32, y: f32) -> Vec3 {
    let root = vec3(0.0, 20.0, 640.0);
    let off = vec3(0.0, 57.5 - y / 4.41, 77.6 - x / 4.41) * 1.05;
    root + Quat::from_rotation_x(-0.30) * off
}

type Dots = [(f32, f32, f32, f32, f32)];
const UPPER_BILL: &Dots = &[
    (420.0, 208.0, 66.0, 60.0, 15.0),
    (345.0, 218.0, 58.0, 52.0, 15.6),
    (270.0, 232.0, 46.0, 40.0, 14.6),
    (200.0, 254.0, 32.0, 25.0, 13.6),
    (146.0, 284.0, 25.0, 19.0, 13.0),
    (112.0, 332.0, 21.0, 18.0, 12.2),
    (97.0, 400.0, 20.0, 18.0, 10.8),
    (85.0, 480.0, 19.0, 17.0, 8.6),
    (73.0, 560.0, 12.0, 12.0, 5.4),
    (64.0, 604.0, 2.0, 2.0, 1.4),
];
const LOWER_BILL: &Dots = &[
    (440.0, 292.0, 24.0, 26.0, 13.0),
    (380.0, 294.0, 34.0, 30.0, 15.0),
    (310.0, 306.0, 44.0, 40.0, 15.6),
    (245.0, 336.0, 74.0, 58.0, 15.0),
    (188.0, 378.0, 78.0, 56.0, 14.4),
    (150.0, 428.0, 56.0, 42.0, 12.6),
    (120.0, 486.0, 26.0, 30.0, 10.0),
    (95.0, 545.0, 14.0, 18.0, 6.6),
    (71.0, 596.0, 3.0, 4.0, 2.0),
];

fn beak(c: &mut Clay) {
    // Black from the bend on, along one slanting line.
    let (a, b) = (near(90.0, 300.0), near(180.0, 472.0));
    let e = (b - a).normalize();
    for (line, square, lower) in [(UPPER_BILL, 0.80, false), (LOWER_BILL, 0.84, true)] {
        let slices: Vec<Slice> = line
            .iter()
            .map(|&(x, y, up, down, wide)| Slice {
                at: near(x, y),
                up: up / 4.41 * 1.05,
                down: down / 4.41 * 1.05,
                wide,
            })
            .collect();
        let mut l = Loft::new(&slices, Vec3::Y);
        l.square = square;
        let long = l.long();
        let spot = |k: usize| ((k / 21) as f32 / 32.0 * long, (k % 21) as f32 / 20.0 * TAU);
        let paint = |k: usize| {
            let (s, r) = spot(k);
            let p = l.at(s, r);
            let tip = smooth(-1.5, 1.8, (p - a).dot(vec3(0.0, e.z, -e.y)));
            let out = smooth(0.12, 0.45, s / long);
            let rose = if lower { 0.85 } else { 0.45 };
            let base = vec3(0.68, 0.56, 0.48).lerp(vec3(0.76, 0.215, 0.075), out * rose);
            (p, base.lerp(Vec3::splat(0.012), tip))
        };
        let grid: Vec<_> = (0..21 * 33).map(paint).collect();
        let out = |k: usize| {
            let (s, r) = spot(k);
            l.out(s.min(long - 1.0), r)
        };
        let start = c.count();
        c.sheet(20, 32, &grid, out, [0.36, 0.0], |_| lone(SKULL));
        if lower {
            c.bill(start, slices[0].at);
        }
    }
}

/// An eye, and the leg that trails behind on this side.
fn eye_and_leg(c: &mut Clay, body: &Loft, side: f32) {
    let r = side * EYE_AT.y;
    let n = (body.out(EYE_AT.x, r) + Vec3::Z * 0.08).normalize();
    let at = body.at(EYE_AT.x, r) - n * (BALL - 1.2);
    c.eye(AnimalEye::Flamingo, SKULL, at, [n * BALL, Vec3::Z], 0.74);

    // The extended legs stay with the trunk. Tubes already use TRUNK.
    // The tail's braking and steering rotations belong to its feathers alone.
    let from = c.body.vertices.len();
    let low = if side > 0.0 { 0.0 } else { -9.0 };
    let hip = vec3(26.0 * side, -22.0, -110.0);
    let hock = vec3(17.0 * side, -14.0 + low, -318.0);
    let sole = vec3(11.0 * side, -20.0 + 1.6 * low, -604.0);
    let grey = vec3(0.42, 0.225, 0.21);
    // Put a complete ring at the ankle, between two straight spans.
    let joint = 10.0 / 24.0;
    let way: Vec<Vec3> = (0..=24)
        .map(|i| {
            let t = i as f32 / 24.0;
            let p = if t < joint {
                hip.lerp(hock, t / joint)
            } else {
                hock.lerp(sole, (t - joint) / (1.0 - joint))
            };
            p - Vec3::Y * 5.0 * (t * PI).sin()
        })
        .collect();
    let knob = |t: f32| (-((t - joint).abs() / 0.045).powf(2.6)).exp();
    let fat =
        |t: f32| 6.0 + 12.0 * smooth(0.22, 0.0, t) + 4.4 * knob(t) + 2.2 * smooth(0.93, 1.0, t);
    c.tube(&way, fat, grey);
    for v in &mut c.body.vertices[from..] {
        let ankle = smooth(52.0, 14.0, (v.pos.z - hock.z).abs());
        v.colour = grey.lerp(vec3(0.62, 0.11, 0.105), ankle * 0.8);
        v.rough = 0.45;
    }
    // Toes laid together and drawn out behind, the web folded between them.
    let toes = [(-0.20f32, 78.0f32), (0.02, 96.0), (0.22, 86.0)];
    let tip = |k: usize| {
        let (turn, long) = toes[k];
        sole + vec3(turn.sin(), -0.10, -turn.cos()) * long
    };
    for k in 0..3 {
        let mid = sole.lerp(tip(k), 0.55) - Vec3::Y * 2.5;
        c.tube(
            &[sole, mid, tip(k), tip(k) + vec3(0.0, -1.5, -8.0)],
            |t| 4.6 * (1.0 - 0.72 * t),
            vec3(0.36, 0.23, 0.235),
        );
    }
    for k in 0..2 {
        let web = |i: usize| {
            let (u, v) = ((i % 5) as f32 / 4.0, (i / 5) as f32 / 6.0);
            let edge = 0.94 - 0.16 * (u * PI).sin();
            let p = sole.lerp(tip(k).lerp(tip(k + 1), u), v * edge);
            let sag = 5.0 * (u * PI).sin() * v;
            (p - Vec3::Y * sag, vec3(0.52, 0.15, 0.14))
        };
        let grid: Vec<_> = (0..5 * 7).map(web).collect();
        c.sheet(4, 6, &grid, |_| Vec3::Y, [0.5, -1.0], |_| lone(TRUNK));
    }
}

/// The body of one for a game, in metres. Draw both sides.
#[must_use]
pub fn grow() -> Body {
    let mut c = Clay::default();
    let body = trunk();
    let long = body.long();
    let spot = |k: usize| {
        let v = (k / 33) as f32 / 96.0;
        // Closer rows at the head.
        let a = 0.5 + (long - 1.0) * (0.35 * v + 0.65 * v * v);
        (a, (k % 33) as f32 / 32.0 * TAU - PI)
    };
    let skin = |k: usize| {
        let (a, r) = spot(k);
        let e = vec2(a - EYE_AT.x, (r.abs() - EYE_AT.y) * 21.0).length();
        let face = smooth(0.5, -0.2, bare(a, r)) * smooth(60.0, 50.0, a);
        let sink = 1.2 * (1.0 - face) + 2.8 * smooth(8.5, 5.0, e);
        let fold = 0.94 + 0.08 * spots(vec2(a * 0.6, r * 14.0));
        let pale = vec3(0.66, 0.50, 0.42).lerp(vec3(0.66, 0.30, 0.20), smooth(8.0, 24.0, a) * 0.5);
        (
            body.at(a, r) - body.out(a, r) * sink,
            (CORAL * 0.75).lerp(pale * fold, face),
        )
    };
    let grid: Vec<_> = (0..33 * 97).map(skin).collect();
    let out = |k: usize| {
        let (a, r) = spot(k);
        body.out(a, r)
    };
    c.sheet(32, 96, &grid, out, [0.6, 0.0], |k| held(spot(k).0));
    for f in dress(&body) {
        let out = body.out(f.root.x, f.root.y);
        let rows = match f.vane.long {
            l if l > 70.0 => 5,
            l if l > 24.0 => 3,
            _ => 2,
        };
        let mut grid = Vec::new();
        f.grid(&body, 2, rows, |p, uv| grid.push((p, uv)));
        if f.kind == TAIL {
            for (up, below) in [(1.0, false), (-1.0, true)] {
                let paint = |v: f32| tint(&f, v, below);
                c.feather(&f, [0.6, 0.5], paint, &grid, out * up, |_| lone(RUDDER));
            }
        } else {
            let paint = |v: f32| tint(&f, v, false);
            c.feather(&f, [0.75, 0.0], paint, &grid, out, |_| held(f.root.x));
        }
    }
    for side in [1.0f32, -1.0] {
        spread(&mut c, side);
        eye_and_leg(&mut c, &body, side);
    }
    beak(&mut c);
    c.done(&bones())
}

/// One open wing.
fn spread(c: &mut Clay, side: f32) {
    let w = Wing { arm: &ARMS, side };
    let spot = |k: usize| {
        let v = (k / 17) as f32 / 28.0;
        let u = (k % 17) as f32 / 8.0 - 1.0;
        (-32.0 + 444.0 * v, u * 100.0 * (1.0 - 0.4 * v))
    };
    let skin = |k: usize| {
        let (x, s) = spot(k);
        (w.skin(x, s), CRIMSON * 0.8)
    };
    let grid: Vec<_> = (0..17 * 29).map(skin).collect();
    let out = |k: usize| {
        let (x, s) = spot(k);
        w.out(x, s)
    };
    c.sheet(16, 28, &grid, out, [0.7, 0.0], |k| w.held(spot(k).0));
    for laid in wing(side) {
        let x = laid.root.x;
        let f = &laid.feather;
        if laid.quill {
            let grid = laid.grid(&w, 2, 9);
            let held = |v: f32| {
                if f.kind == HAND_QUILL {
                    w.quill(x, v)
                } else {
                    w.held(x)
                }
            };
            for (up, below) in [(1.0, false), (-1.0, true)] {
                let paint = |v: f32| tint(f, v, below);
                c.feather(f, [0.5, 0.6], paint, &grid, Vec3::Y * up, held);
            }
        } else {
            let grid = laid.grid(&w, 2, if f.vane.long > 50.0 { 4 } else { 2 });
            let out = w.out(x, laid.root.y);
            c.feather(
                f,
                [0.68, 0.0],
                |v| tint(f, v, false),
                &grid,
                out,
                |_| w.held(x),
            );
        }
    }
}

fn bones() -> Vec<Vec3> {
    let body = trunk();
    let mid = |a: f32| (body.at(a, 0.0) + body.at(a, PI)) * 0.5;
    hinges(&ARMS, [mid(610.0), mid(130.0), mid(800.0)])
}

/// How a flamingo goes: straight on, with quick even beats that hardly stop.
#[must_use]
pub fn flight(at: Vec3, yaw: f32, time: f32) -> Flight {
    let manner = Manner {
        speed: 15.0,
        way: &air::FLAMINGO,
        span: 1.47,
        tip: [0.175, 0.218],
        busy: true,
        waves: 0.0,
        bow: 0.0,
        // On so long a neck a small turn goes far.
        gaze: 0.22,
    };
    Flight::new(manner, &bones(), at, yaw, time)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_flies_round_and_holds_together() {
        let centre = vec3(-8.0, 30.0, 12.0);
        let round = 60.0;
        let mut bird = flight(centre + vec3(round, 2.0, 0.0), 0.0, 1.0);
        for i in 0..60 * 300 {
            let was = (bird.at, bird.yaw);
            bird.step(1.0 / 60.0, centre, round);
            assert!(bird.at.distance(was.0) < 0.4, "it jumped");
            assert!((bird.yaw - was.1).abs() < 0.03, "it spun");
            let pose = bird.pose();
            assert!(
                pose.joints
                    .iter()
                    .all(|(q, p)| q.is_finite() && p.is_finite())
            );
            if i > 60 * 30 {
                let far = (bird.at - centre).with_y(0.0).length();
                assert!((0.6..1.5).contains(&(far / round)), "{far} m out");
                let off = bird.at.y - centre.y;
                assert!(off.abs() < 9.0, "{off} m from its height");
            }
        }
    }

    #[test]
    fn trailing_feet_do_not_steer_with_the_tail() {
        let body = grow();
        let mut bird = flight(Vec3::ZERO, 0.0, 1.0);
        // Behind the tips of the tail feathers, only legs and webbed feet.
        let feet: Vec<_> = body.vertices.iter().enumerate()
            .filter(|(_, v)| v.pos.z < -0.4)
            .collect();
        assert!(feet.iter().any(|(_, v)| v.pos.x > 0.0));
        assert!(feet.iter().any(|(_, v)| v.pos.x < 0.0));
        for (bank, settle) in [(0.4, 0.0), (-0.4, 0.5), (0.0, 1.0)] {
            bird.bank = bank;
            bird.settle = settle;
            let pose = bird.pose();
            let points = body.posed(&pose);
            let (turn, base) = pose.joints[TRUNK as usize];
            for &(i, v) in &feet {
                let expected = base + turn * (v.pos - body.rest[TRUNK as usize]);
                assert!(points[i].0.distance(expected) < 1e-5);
            }
        }
    }

    #[test]
    fn its_body_is_whole() {
        let body = grow();
        let bird = flight(Vec3::ZERO, 0.0, 0.0);
        assert_eq!(bird.pose().joints.len(), body.rest.len());
        for v in &body.vertices {
            assert!(v.pos.is_finite() && v.normal.is_finite() && v.colour.is_finite());
            assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3);
            assert!(v.weights.iter().all(|&w| w >= 0.0));
            assert!(v.bones.iter().all(|&b| usize::from(b) < body.rest.len()));
        }
        let n = body.vertices.len() as u32;
        assert!(body.indices.iter().all(|&i| i < n));
        let size = |axis: usize| {
            let on = body.vertices.iter().map(|v| v.pos[axis]);
            on.clone().fold(f32::MIN, f32::max) - on.fold(f32::MAX, f32::min)
        };
        let (span, long) = (size(0), size(2));
        assert!((1.35..1.55).contains(&span), "{span} m across");
        assert!((1.20..1.50).contains(&long), "{long} m long");
    }
}
