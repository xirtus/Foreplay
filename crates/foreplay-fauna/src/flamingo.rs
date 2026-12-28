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
            slice(21.0, 630.5, 22.8, 20.0, 17.3),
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
    lores(a, r, EYE_AT).0
}

/// Bare skin reaches back from the bill, narrowing into a raised crease
/// below the front corner of the eye. Return feather clearance and lift
/// in mm. The standing neck and extended neck have different eye stations.
#[must_use]
pub fn lores(a: f32, r: f32, eye: Vec2) -> (f32, f32) {
    let r = r.abs();
    let d = vec2(a - eye.x, (r - eye.y) * 21.0);
    let bridge = (a - 12.0 - 6.0 * smooth(0.72, 1.18, r) + 9.0 * smooth(1.36, 1.94, r)) / 5.0;
    let normal = d.y + 0.54 * d.x;
    let band = (normal - 5.1).abs();
    let lip = (band - 2.5).max(d.x - 1.4).max(-18.0 - d.x) / 1.9;
    let lift = 0.48 * smooth(2.0, 0.0, band) * smooth(2.0, -3.0, d.x)
        * smooth(-19.0, -12.0, d.x);
    let orbit = (d.length() - 6.9 + 1.1 * smooth(0.0, -4.5, normal)) / 1.6;
    (bridge.min(orbit).min(lip), lift)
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
        if a < 60.0 && bare(a, r) < 0.82 {
            return None;
        }
        let low = smooth(1.5, 2.2, r.abs());
        let long = 10.0
            + 5.0 * smooth(60.0, 200.0, a)
            + 20.0 * smooth(440.0, 560.0, a)
            + 26.0 * smooth(560.0, 720.0, a);
        // Short pin feathers around the bare lores. Longer coverts would
        // cut across the front of the moving eyelids on a bank.
        let long = long * (1.0 - 0.56 * smooth(47.0, 22.0, a) * smooth(3.0, 0.55, bare(a, r)));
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
            let head = vec3(0.75, 0.107, 0.050);
            CORAL.lerp(PALE, much).lerp(head, smooth(132.0, 45.0, a)) * tone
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
    (420.0, 208.0, 62.0, 51.0, 11.5),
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
    (440.0, 260.0, 17.0, 19.0, 6.2),
    (380.0, 289.0, 31.0, 28.0, 13.8),
    (310.0, 306.0, 44.0, 40.0, 15.6),
    (245.0, 336.0, 74.0, 58.0, 15.0),
    (188.0, 378.0, 78.0, 56.0, 14.4),
    (150.0, 428.0, 56.0, 42.0, 12.6),
    (120.0, 486.0, 26.0, 30.0, 10.0),
    (95.0, 545.0, 14.0, 18.0, 6.6),
    (71.0, 596.0, 3.0, 4.0, 2.0),
];

/// Relief and pigment at one point of the bill, shared by the portrait
/// and the flying bird. Coordinates are arc length along each mandible in
/// mm and angle round its section, starting at the dorsal midline.
#[must_use]
pub fn keratin(s: f32, angle: f32, lower: bool, tip: f32) -> (f32, Vec3) {
    let r = PI - (angle - PI).abs();
    let grain = spots(vec2(s * 0.68, r * 14.0));
    let streak = spots(vec2(s * 0.095, r * 30.0));
    let edge = if lower { -1.4 + 2.6 * (r * 2.2).sin() } else { 2.1 * (r * 3.6).cos() };
    let dark = smooth(-1.38, 1.46, tip + edge + 1.15 * streak + 0.53 * grain);
    let pale = vec3(0.70, 0.625, 0.58);
    let blush = if lower { vec3(0.78, 0.183, 0.075) } else { vec3(0.78, 0.395, 0.29) };
    let rose = smooth(8.0, 52.0, s + 3.0 * streak);
    let black = vec3(0.006, 0.007, 0.010);
    let colour = pale.lerp(blush, rose).lerp(black, dark);
    let mut colour = colour * (1.0 + 0.14 * streak + 0.07 * grain);

    // An ivory lip over the dark filtering margin. Keep the lining on
    // its own half of the bill when the lower jaw moves.
    // The cutting edge meanders gently along the turn. The two margins
    // share the same bend, but wear along their edges is independent.
    let bend = if lower { s - 62.0 } else { s - 74.0 };
    let wave = 0.047 * (bend * 0.15).sin() + 0.022 * (bend * 0.35).sin();
    let across = if lower { r - 0.71 + wave } else { 2.40 - r - wave };
    let end = if lower { 124.0 } else { 148.0 };
    let run = smooth(5.0, 15.0, s) * smooth(end, end - 13.0, s);
    let lip = (-((across - 0.14) / 0.085).powi(2)).exp() * run;
    let corner = if lower { smooth(6.0, 26.0, s) } else { smooth(16.0, 33.0, s) };
    let seam = smooth(0.14, -0.08, across + 0.29 * (1.0 - corner)) * run * corner;
    colour = colour.lerp(vec3(0.87, 0.63, 0.49), lip * (1.0 - dark) * 0.78);
    colour = colour.lerp(vec3(0.014, 0.006, 0.009), seam * (1.0 - 0.7 * dark));
    let mut relief = 0.35 * lip - 0.19 * seam + 0.06 * streak;
    // Roll the orange mandible into the softer, pale hinge.
    if lower {
        relief -= 2.65 * smooth(24.0, 0.0, s) * smooth(0.42, 1.12, r);
    }

    // Raised lengthwise keratin ridges continue onto the dark tip.
    let rail = (-((across - 0.36) / 0.072).powi(2)).exp() * run;
    // Several low flutes run round the bend with the horn, fading at
    // the worn point. Rest-space relief in mm, estimated from photographs.
    let phase = if lower { 7.0 } else { 10.0 };
    let rib = (phase * r + 0.43 * spots(vec2(s * 0.036, r * 2.6))).cos();
    let worn = smooth(6.0, 22.0, s) * smooth(end, end - 9.0, s) * smooth(0.1, 0.6, across);
    // Minor wear straddles the larger flutes. A fraction of a millimetre
    // of asymmetry on each side, without translating either mandible.
    let scuff = spots(vec2(s * 0.071, 3.2 * angle.cos() + 1.3 * angle.sin()));
    relief += 0.36 * rail + worn * ((0.21 + 0.10 * dark) * rib + 0.04 * grain + 0.34 * scuff);
    let root = if lower { smooth(21.0, 6.0, s) } else { smooth(33.0, 8.0, s) };
    let fold = 0.5 + 0.5 * (s * 0.84 + r * 5.0 + 0.55 * streak).cos();
    colour = colour.lerp(vec3(0.63, 0.61, 0.60) * (0.89 + 0.13 * fold), root * (1.0 - seam));
    relief += root * (fold * 0.22 - 0.11);
    let fine = (13.0 * r + 0.8 * scuff + 0.46 * rib).sin();
    colour *= 1.0 + worn * (0.095 * fine + 0.105 * rib + 0.055 * scuff);
    // Diffuse wear follows the same curved grooves as the surface,
    // with the finer asymmetric cuts carried by colour and roughness.
    let groove = smooth(-0.27, -0.90, rib + 0.27 * scuff);
    colour *= Vec3::ONE - vec3(0.07, 0.17, 0.20) * (worn * groove * (1.0 - dark));
    colour += vec3(0.018, 0.017, 0.016) * rail;
    if lower {
        // Suggest the tongue seated within its trough. Audubon's preserved
        // male measured 2 2/12 inches along the midline (about 55 mm).
        let tongue = smooth(0.46, 0.25, r) * smooth(6.0, 13.0, s) * smooth(66.0, 53.0, s);
        colour = colour.lerp(vec3(0.18, 0.046, 0.056), tongue);
        relief += 0.18 * tongue - 0.51 * seam;
    } else {
        // Audubon VI p.174, preserved male: 1¼ inch nostril. The whole
        // operculum spans that region; visible slit and depth estimated
        // from iNaturalist photo 505478517. Recess both sides of the bill.
        let along = (s - 42.5) / 15.875;
        let up = (1.39 + 0.12 * along - r) / 0.29;
        let d = along.hypot(up);
        let hood = (-((d - 0.92) / 0.22).powi(2)).exp();
        let inside = (along * 1.28).hypot((up + 0.10) * 1.62);
        let hole = smooth(1.08, 0.54, inside);
        relief += (0.54 + 0.28 * up.clamp(-1.0, 1.0)) * hood - 2.05 * hole;
        colour = colour.lerp(vec3(0.78, 0.49, 0.35), hood * 0.72);
        colour = colour.lerp(vec3(0.058, 0.010, 0.008), smooth(1.16, 0.60, inside));
    }
    (relief, colour)
}

/// A worn surface sampled on the unposed horn. The millimetre scales and
/// reflectance are visual estimates. Only the finish changes, never the
/// profile, filter edge or joint. The portrait resolves an extra fine band.
#[must_use]
pub fn horn_finish(
    s: f32, angle: f32, lower: bool, base: Vec3, n: Vec3, along: Vec3, footprint: f32,
) -> (Vec3, f32, Vec3) {
    let r = PI - (angle - PI).abs();
    let lip = if lower { r - 0.71 } else { 2.40 - r };
    let wet = (-((lip - 0.04) / 0.17).powi(2)).exp();
    let dark = smooth(0.12, 0.025, base.x);
    let ivory = smooth(0.26, 0.56, base.z);
    let mut dry = smooth(0.09, 0.35, lip) * smooth(8.0, 25.0, s);
    if !lower {
        // Keep the inside of the nostril moist.
        let x = (s - 42.5) / 15.875;
        dry *= smooth(0.69, 1.08, x.hypot((r - 1.39 - 0.12 * x) / 0.29));
    }
    let polish = 0.52 - 0.15 * dark - 0.17 * wet;
    if dry == 0.0 {
        return (base, polish, n);
    }

    // Unroll each side with an approximate 12 mm radius. Shear the
    // grain differently on either side but join at both midlines.
    let fine = smooth(0.42, 0.12, footprint);
    let field = |a: f32, b: f32| {
        let x = a + 5.0 * b.sin() + if lower { 23.0 } else { 0.0 };
        let y = 12.0 * (PI - (b.rem_euclid(TAU) - PI).abs()) + 0.74 * (0.092 * x).sin();
        // Long growth striae, interrupted oblique scuffs and fine scoring.
        let strand = spots(vec2(x / 13.5, y / 1.92));
        let score = spots(vec2((x + 0.72 * y) / 3.2, (y - 0.72 * x) / 7.0));
        let mut h = 0.69 * strand + 0.20 * score - 0.38 * smooth(-0.48, -0.88, score);
        if fine > 0.0 {
            let fibre = spots(vec2(x / 3.7, (y + 0.54 * strand) / 0.52));
            let chip = spots(vec2((x + 0.36 * y) / 0.68, (y - 0.36 * x) / 1.18));
            h += fine * (0.24 * fibre + 0.15 * chip - 0.44 * smooth(-0.43, -0.82, fibre + 0.3 * chip));
        }
        h
    };
    let h = field(s, angle);
    let cavity = smooth(-0.27, -0.74, h);
    let worn = smooth(0.30 - 0.06 * dark, 0.72 - 0.10 * dark, h);
    let tint = Vec3::ONE - vec3(0.29, 0.38, 0.43) * cavity;
    let chalk = vec3(0.057, 0.050, 0.042) * (worn + 0.12 * dark * cavity);
    // Keep mesh-sized marks mostly in the gloss and normal. Pigment
    // contrast recovers only when individual fibres are resolved.
    let colour = base.lerp(base * tint * (0.96 + 0.12 * h) + chalk, dry * (0.72 + 0.28 * fine));
    let matte = 0.67 + 0.10 * ivory + 0.14 * dark + 0.13 * cavity - 0.16 * worn;
    let rough = polish + (matte.min(0.94) - polish) * dry;

    // Central differences over the available footprint. Perturb only in
    // the plane of the loft, so the highlight turns with the mandible.
    let d = footprint.clamp(0.14, 1.0);
    let ds = field(s + d, angle) - field(s - d, angle);
    let dr = field(s, angle + d / 12.0) - field(s, angle - d / 12.0);
    let t = (along - n * along.dot(n)).normalize_or_zero();
    let slope = (t * ds + n.cross(t) * dr) * (0.17 * dry / d);
    (colour, rough, (n - slope.clamp_length_max(0.38)).normalize_or(n))
}

/// Marginal plates inside the flying bird's articulated bill. Jenkin 1957,
/// table 6 (P. ruber male B546), in mm. AN, B, D and F stations are
/// estimated along the loft. Lower heights are the author's interpolations
/// from P. antiquorum. These strips represent the outer row only.
fn filter_edge(c: &mut Clay, l: &Loft, lower: bool, grid: &[(Vec3, Vec3)], around: usize) {
    let pitch = if lower {
        [[30.0, 0.26], [62.0, 0.43], [86.0, 0.56], [108.0, 0.56]]
    } else {
        [[36.0, 0.43], [74.0, 0.80], [103.0, 1.33], [131.0, 1.10]]
    };
    let height = if lower {
        [[30.0, 0.20], [62.0, 0.50], [86.0, 0.80], [108.0, 0.50]]
    } else {
        [[36.0, 0.60], [74.0, 2.10], [103.0, 0.40], [131.0, 0.40]]
    };
    for side in [-1.0, 1.0] {
        // Root each plate on the sampled edge of the skinned mesh. Sampling
        // the underlying smooth loft instead can leave a gap on the bend.
        let row = around + 1;
        let j = if lower { 3 } else { around / 2 - 5 };
        let j = if side > 0.0 { j } else { around - j };
        let r = TAU * j as f32 / around as f32;
        let mut s = pitch[0][0];
        while s < pitch[3][0] {
            let spacing = level(&pitch, s);
            let h = level(&height, s);
            let tooth = |d: f32, up: f32| {
                let a = s + spacing * d;
                let u = a / l.long() * (grid.len() / row - 1) as f32;
                let k = u as usize * row + j;
                let p = grid[k].0.lerp(grid[k + row].0, u.fract());
                let n = l.out(a, r);
                let tone = if lower { vec3(0.23, 0.11, 0.10) } else { vec3(0.15, 0.12, 0.10) };
                (p + n * (h * up - 0.075 * (1.0 - up)), tone * (0.24 + 0.76 * up))
            };
            let grid = [tooth(-0.42, 0.0), tooth(0.42, 0.0), tooth(-0.35, 1.0), tooth(-0.05, 1.0)];
            c.sheet(1, 1, &grid, |_| side * Vec3::X, [0.41, 0.0], |_| lone(SKULL));
            s += spacing;
        }
    }
}

/// The existing head skin, including the eye socket. A short, denser
/// front grid follows the mouth, then joins the ordinary neck stations.
fn hide(head: &Loft, a: f32, r: f32, eye: Vec2) -> (Vec3, Vec3) {
    let e = vec2(a - eye.x, (r.abs() - eye.y) * 21.0).length();
    let (bare, lift) = lores(a, r, eye);
    let face = smooth(0.5, -0.2, bare) * smooth(60.0, 50.0, a);
    let below = 0.10 + 1.10 * smooth(101.0, 157.0, a);
    let sink = below * (1.0 - face) + 3.6 * smooth(9.5, 5.0, e);
    let fold = 0.94 + 0.08 * spots(vec2(a * 0.6, r * 14.0));
    let pale = vec3(0.71, 0.60, 0.53).lerp(vec3(0.63, 0.61, 0.60), smooth(6.0, 20.0, a));
    (
        head.at(a, r) + head.out(a, r) * (lift - sink),
        CORAL.lerp(vec3(0.72, 0.12, 0.052), smooth(115.0, 38.0, a)).lerp(pale * fold, face),
    )
}

fn cheek_station(v: f32) -> (f32, f32) {
    (20.0 + 23.0 * smooth(0.60, 1.0, v), 0.78 + 2.10 * v + (PI - 2.88) * smooth(0.895, 1.0, v))
}

/// First fourteen rows from the mouth to the head. Beyond them, six
/// rows return the chart to ordinary circular neck sections. The cheek
/// and the head share the same vertices along both boundaries.
#[must_use]
pub fn face_point(
    head: &Loft, project: fn(f32, f32) -> Vec3, eye: Vec2, arc: f32, row: f32,
) -> (Vec3, Vec3, f32, Vec2) {
    let round = arc.abs().min(1.0);
    let v = ((round * 32.0 - 4.0) / 28.0).clamp(0.0, 1.0);
    let (end, angle) = cheek_station(v);
    let t = ((row - 14.0) / 6.0).clamp(0.0, 1.0);
    let u = (1.0 - row / 14.0).clamp(0.0, 1.0);
    let a = end - (end - 2.0) * u + t * (52.0 - end);
    let base = angle * (8.0 * round).min(1.0);
    let r = arc.signum() * (base + t * (PI * round - base));
    let uv = vec2(a, r);
    if row < 14.0 && v > 0.0 {
        let (p, colour, w) = cheek(head, project, eye, -arc.signum(), u, v);
        (p, colour, w, uv)
    } else {
        let (p, colour) = hide(head, a, r, eye);
        (p, colour, 0.0, uv)
    }
}

/// Where the moving cheek supplies the fine cover instead of the neck.
#[must_use]
pub fn cheek_cover(a: f32, r: f32) -> bool {
    let v = ((r.abs() - 0.78) / 2.10).clamp(0.0, 1.0);
    let end = cheek_station(v).0;
    v > 0.42 && a < end - 0.25 * (end - 2.0)
}

// Centre of the transition between pigmented throat and bare rim.
// Both the skin and the first row of pin feathers follow it.
fn cheek_margin(v: f32) -> f32 {
    0.63 - 0.54 * smooth(0.65, 0.30, v) + 0.32 * smooth(0.57, 0.89, v)
}

/// Signed relief of the thin bare strip beside the mouth.
#[must_use]
pub fn cheek_fold(u: f32, v: f32) -> f32 {
    let d = v - 0.26 - 0.29 * u;
    let crest = (-((d + 0.03) / 0.060).powi(2)).exp() - 0.62 * (-((d - 0.046) / 0.06).powi(2)).exp();
    let along = u - cheek_margin(v) * 0.42 - v * 0.12;
    let fan = (along * 21.0).sin() * smooth(0.41, 0.63, v) * smooth(0.93, 0.79, v);
    (crest + 0.54 * fan) * smooth(0.28, 0.62, u) * smooth(1.0, 0.88, u)
}

/// The oral fold returns to the same head loft as the lores. Its narrow
/// forward rim tucks behind the horn, stretching with the lower jaw.
/// Tissue profile and pigmentation estimated from open-mouth photographs.
#[must_use]
pub fn cheek(
    head: &Loft, project: fn(f32, f32) -> Vec3, eye: Vec2, side: f32, u: f32, v: f32,
) -> (Vec3, Vec3, f32) {
    let u = u.clamp(0.0, 1.0);
    let v = v.clamp(0.0, 1.0);
    let arch = (PI * v).sin();
    let corner = (-((v - 0.53) / 0.132).powi(2)).exp();
    let (end, angle) = cheek_station(v);
    let a = end - (end - 2.0) * u;
    // Close the two sides on the midline below the jaw. Use the same
    // jaw influence there on both sides so they stay together at gape.
    let under = smooth(0.895, 1.0, v);
    let (anchor, ground) = hide(head, a, -side * angle, eye);
    // The lip turns forward below the gape. The underside widens toward
    // the back of the head and closes under the pink throat.
    let front = 392.0 - 90.0 * arch + 23.0 * corner
        + 41.0 * smooth(0.50, 0.67, v) - 86.0 * smooth(0.56, 0.94, v);
    let x = front + (426.0 + 215.0 * v.powi(3) - front) * (1.0 - u);
    let y = 175.0 + 161.0 * v - 6.0 * arch + 33.0 * smooth(0.53, 1.0, v) * (1.0 - u)
        + 13.0 * smooth(0.66, 0.94, v) * u - 6.0 * under * u;
    let depth = 15.47 + 1.13 * smooth(0.35, 0.56, v) + 1.17 * corner
        - 2.4 * smooth(0.57, 0.31, u) - 4.2 * smooth(0.76 + 0.07 * smooth(0.34, 0.49, v) + 0.05 * corner, 1.0, u)
        - 7.2 * (smooth(0.28, 0.03, v) + smooth(0.95, 1.0, v));
    // A broad ridge runs from the lores to the corner of the gape.
    // Below it the folds fan along the margin. Fewer than four cycles
    // across the strip leave room for the real-time grid to resolve them.
    let ridge = cheek_fold(u, v);
    let relief = 0.32 * ridge;
    // Approach the upper horn at its side tangent. The rear of the
    // same fold follows the head with a zero-slope return at the root.
    let upper = smooth(0.49, 0.33, v) * smooth(0.12, 0.34, v) * smooth(0.5, 0.7, u);
    let section = ((y - 218.0) / 53.0).clamp(-1.0, 1.0);
    let wall = (15.5 - 0.012 * (x - 345.0).abs()) * (1.0 - section * section).sqrt();
    let depth = depth + (wall - depth) * upper;
    let lip = project(x, y) + Vec3::X * (side * (depth + relief) * (1.0 - under));
    let follow = smooth(0.04, 0.72, u) * smooth(0.0, 0.23, v);
    let mut p = anchor.lerp(lip, follow);
    if v == 1.0 { p.x = 0.0; }
    let pale = smooth(-0.10, 0.10, u - cheek_margin(v));
    let fold = 0.94 + 0.16 * ridge;
    let tint = vec3(0.63, 0.60, 0.58).lerp(vec3(0.49, 0.53, 0.58), smooth(0.30, 0.74, v));
    let colour = vec3(0.72, 0.12, 0.052).lerp(vec3(0.70, 0.22, 0.14), smooth(0.65, 0.99, v))
        .lerp(tint * fold, pale * (1.0 - under))
        .lerp(vec3(0.31, 0.098, 0.064), smooth(0.85, 1.0, u) * corner);
    (p, ground.lerp(colour, follow), smooth(0.40, 0.78, v) * smooth(0.34, 0.78, u))
}

/// The fine cover crossing from the moving cheek to the fixed throat.
/// The two resolutions share roots in the cheek chart, a clear bare rim
/// and the rearward sweep. Length and lay estimated from open-bill views.
pub fn cheek_down(
    head: &Loft, project: fn(f32, f32) -> Vec3, eye: Vec2, side: f32, density: usize,
    mut put: impl FnMut(Feather3, Vec3, Vec3, Vec3, f32),
) {
    let rows = 27 * density;
    let cols = 17 * density;
    for k in 0..rows * cols {
        let seed = 12_000 + k as u64 + if side > 0.0 { 0 } else { 25_000 };
        let jitter = |i: f32| luck(seed as f32 * 0.173, i);
        let v = 0.40 + 0.60 * ((k / cols) as f32 + jitter(1.0)) / rows as f32;
        let edge = cheek_margin(v);
        let u = edge - ((k % cols) as f32 + jitter(2.0)) / cols as f32 * 0.62;
        if u < 0.19 { continue; }

        let (root, _, weight) = if density == 1 {
            // Stay on the rendered triangle even where the fold turns tightly.
            // Clay::sheet selects the shorter colour diagonal in each cell.
            let sample = |x: f32, y: f32| cheek(head, project, eye, side, x / 14.0, y / 28.0);
            let (x, y) = (u * 14.0, v * 28.0);
            let (i, j) = (x.floor(), y.floor());
            let [a, b, c, d] = [sample(i, j), sample(i + 1.0, j), sample(i, j + 1.0), sample(i + 1.0, j + 1.0)];
            let (x, y) = (x - i, y - j);
            // The negative-X side reverses one axis in the continuous grid.
            let diagonal = a.1.distance_squared(d.1) - b.1.distance_squared(c.1);
            let ad = if side > 0.0 { diagonal < -0.01 } else { diagonal <= 0.01 };
            let (l, r, s, t) = if ad {
                (1.0 - x.max(y), (x - y).max(0.0), (y - x).max(0.0), x.min(y))
            } else {
                let cut = (x + y - 1.0).max(0.0);
                ((1.0 - x - y).max(0.0), x - cut, y - cut, cut)
            };
            (a.0 * l + b.0 * r + c.0 * s + d.0 * t, Vec3::ZERO,
             (a.2 * l + b.2 * r + c.2 * s + d.2 * t).clamp(0.0, 1.0))
        } else {
            cheek(head, project, eye, side, u, v)
        };
        let at = |u, v| cheek(head, project, eye, side, u, v).0;
        let back = at(u - 0.005, v) - at(u + 0.005, v);
        let down = at(u, v + 0.005) - at(u, v - 0.005);
        let hint = vec3(side * (1.0 - v.powi(9)), -v.powi(9), 0.0);
        let n = down.cross(back).normalize_or(Vec3::X) * side;
        let normal = if n.dot(hint) < 0.0 { -n } else { n };
        let cross = normal.cross(back).normalize_or(Vec3::Y);
        let direction = (back.normalize_or(-Vec3::Z) + cross * (0.40 * jitter(3.0) - 0.2))
            .normalize_or(-Vec3::Z);
        let near = smooth(0.0, 0.17, edge - u);
        let length = (3.2 + jitter(4.0) * 2.1) * (0.62 + 0.38 * near);
        let mut blade = vane(length, 0.052 * length, 0.24);
        blade.point = 0.90;
        let lift = (0.071 + 0.055 * jitter(5.0)) * (1.0 - 0.52 * smooth(0.84, 0.96, v));
        let f = plume(vec2(u, v), BREAST, blade, [0.0, lift * length], seed);
        put(f, root, direction, normal, weight);
    }
}

/// Short, tapered locks. The shaft follows the surface while the two
/// edges draw together. Shade from the skin normal instead of the broad
/// planar facets of a long flight feather.
fn lock(c: &mut Clay, root: Vec3, dir: Vec3, n: Vec3, f: &Feather3, on: Held) {
    let first = c.count();
    let across = n.cross(dir);
    let tone = tint(f, 0.5, false);
    let grid = std::array::from_fn::<_, 8, _>(|k| {
        let t = (k / 2) as f32 / 3.0;
        let x = if k % 2 == 0 { -1.0 } else { 1.0 };
        let width = f.vane.half[0] * (1.0 - 0.97 * t.powf(1.7));
        let h = 0.30 * f.rise[1] * t * (1.6 - 0.6 * t);
        let p = root + dir * (f.vane.long * t) + across * (x * width) + n * h;
        (p, tone * (0.86 + 0.23 * t))
    });
    c.sheet(1, 3, &grid, |_| n, [0.89, -1.0], |_| on);
    for (i, v) in c.body.vertices[first..].iter_mut().enumerate() {
        let lean = if i % 2 == 0 { -0.05 } else { 0.05 };
        v.normal = (n + across * lean - dir * 0.02).normalize_or(n);
    }
}

/// A local counterpart of the portrait's velvet, fading into the neck.
fn head_down(c: &mut Clay, head: &Loft) {
    for i in 0..4290 {
        let seed = 42_000 + i;
        let rand = |k: f32| luck(seed as f32 * 0.133, k);
        let a = 1.0 + 121.0 * rand(1.0);
        let r = TAU * (rand(2.0) - 0.5);
        let edge = if a < 56.0 { bare(a, r) } else { 3.0 };
        if edge < 0.42 || cheek_cover(a, r) || rand(3.0) < smooth(69.0, 122.0, a) { continue; }
        let near = smooth(0.25, 2.30, edge);
        let len = (3.6 + 2.2 * rand(4.0)) * (0.45 + 0.55 * near);
        let f = plume(vec2(a, r), BREAST, vane(len, 0.038 * len, 0.1),
            [0.0, len * (0.056 + 0.065 * rand(5.0))], seed);
        let n = head.out(a, r);
        let back = (head.at(a + len, r) - head.at(a, r)).normalize_or(-Vec3::Z);
        // Adjacent barbs share a lay with slight individual separation.
        let clump = luck((a / 4.0).floor(), (r * 6.0).floor());
        let turn = 0.44 * (clump - 0.5) + 0.24 * (rand(6.0) - 0.5);
        let dir = (back + n.cross(back) * turn).normalize_or(back);
        lock(c, head.at(a, r) - n * 0.10, dir, n, &f, held(a));
    }
}

/// Recessed oral commissure. The cheek stays with the skull while the
/// lower edge turns with the mandible. Extent and fold depth estimated
/// from the open bill, in the same profile coordinates as the horn.
fn commissure(c: &mut Clay, body: &Loft) {
    const ACROSS: usize = 10;
    const ROWS: usize = 8;
    for side in [-1.0, 1.0] {
        let first = c.count();
        let point = |i: usize| {
            let u = (i % (ACROSS + 1)) as f32 / ACROSS as f32;
            let v = (i / (ACROSS + 1)) as f32 / ROWS as f32;
            let hollow = 4.0 * v * (1.0 - v);
            let x = 420.0 - u * (123.0 - 47.0 * hollow - 12.0 * v);
            let y = 232.0 + 12.0 * u + v * (62.0 + 19.0 * u * u);
            let depth = (10.0 - 2.3 * hollow) * smooth(1.0, 0.62, u);
            let p = near(x, y) + Vec3::X * (side * depth);
            let lip = smooth(0.65, 1.0, u) * (0.45 + 0.55 * hollow);
            let tint = vec3(0.013, 0.003, 0.006).lerp(vec3(0.047, 0.009, 0.012), lip);
            (p, tint)
        };
        let grid: Vec<_> = (0..(ACROSS + 1) * (ROWS + 1)).map(point).collect();
        c.sheet(ACROSS, ROWS, &grid, |_| side * Vec3::X, [0.37, 0.0], |_| lone(SKULL));
        let (moving, _) = c.body.bill.as_mut().expect("the lower bill already has a hinge");
        moving.extend((0..grid.len()).map(|i| {
            let v = (i / (ACROSS + 1)) as f32 / ROWS as f32;
            ((first + i) as u32, smooth(0.0, 1.0, v))
        }));

        cheek_down(body, near, EYE_AT, side, 1, |f, root, dir, normal, weight| {
            let start = c.count();
            lock(c, root, dir, normal, &f, lone(SKULL));
            let end = c.count();
            // A short vane follows its follicle as one piece.
            let (moving, _) = c.body.bill.as_mut().expect("the jaw hinge is present");
            moving.extend((start..end).map(|i| (i as u32, weight)));
        });
    }
}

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
        // Resolve the narrow opening on the upper half without adding
        // the same density to the lower trough.
        let (around, along) = if lower { (48, 72) } else { (64, 96) };
        let spot = |k: usize| (
            (k / (around + 1)) as f32 / along as f32 * long,
            (k % (around + 1)) as f32 / around as f32 * TAU,
        );
        let paint = |k: usize| {
            let (s, r) = spot(k);
            let p = l.at(s, r);
            let (relief, colour) = keratin(s, r, lower, (p - a).dot(vec3(0.0, e.z, -e.y)));
            (p + l.out(s.min(long - 1.0), r) * relief, colour)
        };
        let grid: Vec<_> = (0..(around + 1) * (along + 1)).map(paint).collect();
        let out = |k: usize| {
            let (s, r) = spot(k);
            l.out(s.min(long - 1.0), r)
        };
        let start = c.count();
        c.sheet(around, along, &grid, out, [0.36, 0.0], |_| lone(SKULL));
        for (k, v) in c.body.vertices[start..].iter_mut().enumerate() {
            let (s, r) = spot(k);
            let n = v.normal.lerp(out(k), 0.22).normalize_or(v.normal);
            let t = l.at(s + 1.0, r) - l.at(s - 1.0, r);
            (v.colour, v.rough, v.normal) = horn_finish(s, r, lower, v.colour, n, t, long / along as f32);
        }
        filter_edge(c, &l, lower, &grid, around);
        if lower {
            // Keep the original pivot under the new, inset root.
            c.bill(start, near(440.0, 292.0));
        }
    }
}

/// The wet edge, raised fold and its return to the cheek. Both the standing
/// portrait and the flying mesh use this surface. Audubon VI p.174 reports a
/// 4½/12 inch eye aperture on a preserved male. The long axis here is close
/// to that size; the short axis, tilt and fold are estimates from a live adult
/// (iNaturalist photo 505478517). The globe and limbus retain their sizes.
#[must_use]
pub fn eyelid(at: Vec3, gaze: Vec3, angle: f32, t: f32) -> (Vec3, Vec3) {
    let fore = (Vec3::Z - gaze * gaze.z).normalize();
    let high = gaze.cross(fore) * gaze.cross(fore).y.signum();
    let (y, x) = angle.sin_cos();
    // The upper fold hoods the iris. Its front end narrows into the lore.
    let hood = smooth(-0.10, 0.67, y);
    let edge = vec2(x * 4.79, y * (3.91 - 0.46 * hood - 0.26 * x.max(0.0)));
    let d = edge + vec2(x, y) * (3.95 * t);
    let (s, c) = (-0.60_f32).sin_cos();
    let offset = fore * (c * d.x - s * d.y) + high * (s * d.x + c * d.y);

    // Follow the projecting clear dome up to its junction with the globe.
    let rim = BALL * 0.74;
    let dome = 1.13 * rim;
    let cap = |r: f32, q: f32| (r * r - q * q).max(0.0).sqrt();
    let z = cap(BALL, rim) + cap(dome, d.length().min(rim)) - cap(dome, rim);
    let fold = (-((t - 0.21) / 0.14).powi(2)).exp();
    let crease = (-((t - 0.44) / 0.085).powi(2)).exp();
    let raised = (0.30 + 0.14 * hood) * fold - 0.08 * crease + 0.24 * smooth(0.43, 0.66, t);
    let height = z + 0.09 + raised - 1.38 * smooth(0.71, 1.0, t);
    let warm = vec3(0.53, 0.29, 0.15).lerp(vec3(0.74, 0.56, 0.39), fold);
    let skin = warm.lerp(vec3(0.63, 0.51, 0.44), smooth(0.48, 0.88, t));
    let cheek = vec3(0.70, 0.60, 0.56);
    let brow = vec3(0.58, 0.135, 0.063);
    let skin = skin.lerp(cheek.lerp(brow, hood), smooth(0.29, 0.76, t));
    let colour = skin * (0.16 + 0.84 * smooth(0.0, 0.13 + 0.085 * hood, t))
        * (1.0 - 0.23 * crease);
    (at + offset + gaze * height, colour)
}

/// An eye, and the leg that trails behind on this side.
fn eye_and_leg(c: &mut Clay, body: &Loft, side: f32) {
    let r = side * EYE_AT.y;
    let n = (body.out(EYE_AT.x, r) + Vec3::Z * 0.08).normalize();
    let at = body.at(EYE_AT.x, r) - n * (BALL - 1.2);
    c.eye(AnimalEye::Flamingo, SKULL, at, [n * BALL, Vec3::Z], 0.74);

    let rim: Vec<_> = (0..49 * 11).map(|i| {
        eyelid(at, n, TAU * (i % 49) as f32 / 48.0, (i / 49) as f32 / 10.0)
    }).collect();
    c.sheet(48, 10, &rim, |_| n, [0.45, 0.0], |_| lone(SKULL));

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
    // A single continuous grid from the oral margin to the tail.
    let ring = |k: usize| (k % 65) as f32 / 32.0 - 1.0;
    let place = |k: usize| {
        let row = k / 65;
        if row <= 20 {
            face_point(&body, near, EYE_AT, ring(k), row as f32)
        } else {
            let t = (row - 20) as f32 / 84.0;
            let a = 52.0 + (long - 52.5) * (0.48 * t + 0.52 * t * t);
            let r = ring(k) * PI;
            let (p, colour) = hide(&body, a, r, EYE_AT);
            (p, colour, 0.0, vec2(a, r))
        }
    };
    let samples: Vec<_> = (0..65 * 105).map(place).collect();
    let grid: Vec<_> = samples.iter().map(|&(p, colour, _, _)| (p, colour)).collect();
    let out = |k: usize| body.out(samples[k].3.x, samples[k].3.y);
    c.sheet(64, 104, &grid, out, [0.6, 0.0], |k| held(samples[k].3.x));
    for k in 0..65 * 14 {
        let u = 1.0 - (k / 65) as f32 / 14.0;
        let v = ((ring(k).abs() * 32.0 - 4.0) / 28.0).max(0.0);
        c.body.vertices[k].rough = 0.56 - 0.10 * cheek_fold(u, v);
    }
    head_down(&mut c, &body);
    for mut f in dress(&body) {
        if f.kind == BREAST && smooth(80.0, 135.0, f.root.x) <= luck(f.root.y, f.root.x) {
            continue;
        }
        if f.kind == BREAST && f.root.x < 175.0 {
            let lay = smooth(175.0, 86.0, f.root.x);
            f.rise[0] *= 1.0 - 0.92 * lay;
            f.rise[1] *= 1.0 - 0.90 * lay;
            f.vane.half = f.vane.half.map(|w| w * (1.0 - 0.72 * lay));
            f.vane.point = 0.80 * lay;
            f.vane.long *= 1.0 - 0.28 * lay;
        }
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
            let lay = smooth(175.0, 86.0, f.root.x);
            c.feather(&f, [0.75 + 0.14 * lay, -0.26 * lay], paint, &grid, out, |_| held(f.root.x));
        }
    }
    for side in [1.0f32, -1.0] {
        spread(&mut c, side);
        eye_and_leg(&mut c, &body, side);
    }
    beak(&mut c);
    let (moving, _) = c.body.bill.as_mut().expect("lower bill is hinged");
    moving.extend(samples.iter().enumerate().filter_map(|(i, s)| (s.2 > 0.0).then_some((i as u32, s.2))));
    commissure(&mut c, &body);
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
    fn horn_wear_joins_across_the_crown_and_spares_the_wet_margin() {
        let ivory = vec3(0.70, 0.625, 0.58);
        let rose = vec3(0.78, 0.183, 0.075);
        let black = vec3(0.006, 0.007, 0.010);
        for footprint in [1.6, 0.1] {
            let at = |s, r, lower, base| horn_finish(s, r, lower, base, Vec3::X, Vec3::Z, footprint);
            let a = at(61.0, 0.0, false, ivory);
            let b = at(61.0, TAU, false, ivory);
            assert!((a.0 - b.0).length() + (a.1 - b.1).abs() + (a.2 - b.2).length() < 0.001);
            assert_eq!(at(42.5, 1.39, false, black).0, black);
            for lower in [true, false] {
                let lip = if lower { 0.71 } else { 2.40 };
                let wet = at(48.0, lip, lower, rose);
                assert!(wet.0 == rose && wet.2 == Vec3::X && wet.1 < 0.40);
                for s in 28..124 {
                    let sample = |base| at(s as f32, 1.84, lower, base);
                    let (colour, rough, normal) = sample(rose);
                    assert_eq!((colour, rough, normal), sample(rose));
                    assert!(colour.is_finite() && colour.min_element() >= 0.0);
                    assert!(normal.is_normalized() && normal.x > 0.92);
                    assert!(rough > wet.1 && rough < sample(ivory).1 && rough < sample(black).1);
                    assert!(sample(black).1 <= 1.0);
                }
            }
        }
    }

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
    fn flamingo_lids_and_bill_follow_their_own_hinges() {
        use crate::wink::Wink;
        let body = grow().with_face();
        let jaw = body.rest.len() - 1;
        let head = trunk();
        for i in 0..=14 {
            let u = i as f32 / 14.0;
            let (left, _, a) = cheek(&head, near, EYE_AT, -1.0, u, 1.0);
            let (right, _, b) = cheek(&head, near, EYE_AT, 1.0, u, 1.0);
            assert!(left.distance(right) < 0.001 && a == b);
        }
        for side in [-1.0, 1.0] {
            let mut roots = 0;
            cheek_down(&head, near, EYE_AT, side, 1, |f, p, _, n, weight| {
                assert!(f.root.x <= cheek_margin(f.root.y));
                assert!(n.is_normalized());
                let ventral = f.root.y.powi(9);
                assert!(n.dot(vec3(side * (1.0 - ventral), -ventral, 0.0)) >= 0.0);
                assert!((0.0..=1.0).contains(&weight));
                if weight > 0.0 && weight < 1.0 {
                    roots += 1;
                    assert!(body.vertices.windows(2).any(|pair| {
                        let (a, b) = (pair[0], pair[1]);
                        a.bones[0] as usize == jaw && b.bones[0] as usize == jaw
                            && a.pos.lerp(b.pos, 0.5).distance(p * 0.001) < 1e-6
                            && (a.weights[0] - weight).abs() < 1e-5
                    }));
                }
            });
            assert!(roots > 0);
        }
        // A continuous strip joins the lips while the jaw opens.
        for side in [-1.0, 1.0] {
            assert!(body.vertices.iter().any(|v| {
                v.bones[0] as usize == jaw && v.bones[1] == SKULL
                    && v.weights[0] == 0.5 && side * v.pos.x > 0.0
            }));
        }
        // The marginal plates are the only surfaces here with this finish.
        let plates: Vec<_> = body.vertices.iter().enumerate()
            .filter(|(_, v)| v.rough == 0.41 && v.pos.z > 0.58)
            .collect();
        for bone in [SKULL as usize, jaw] {
            for sign in [-1.0, 1.0] {
                assert!(plates.iter().any(|(_, v)| {
                    v.bones[0] as usize == bone && sign * v.pos.x > 0.0
                }));
            }
        }
        let mut bird = flight(Vec3::ZERO, 0.0, 1.0);
        let mut wink = Wink::default();
        for gape in [0.0, 0.5, 1.0] {
            bird.bank = gape - 0.5;
            wink.shut = [0.0, gape, gape];
            let pose = bird.pose().with_face(&body, &wink, gape);
            assert_eq!(pose.joints.len(), body.rest.len());
            let skin = body.posed(&pose);
            assert!(skin.iter().all(|p| p.0.is_finite() && p.1.is_finite()));
            for &(i, v) in &plates {
                let bone = v.bones[0] as usize;
                let (turn, base) = pose.joints[bone];
                let expected = base + turn * (v.pos - body.rest[bone]);
                assert!(skin[i].0.distance(expected) < 1e-5);
            }
        }
    }

    #[test]
    fn nostrils_are_paired_recesses_inside_the_raised_margin() {
        for side in [-1.0, 1.0] {
            let depth = |angle: f32| keratin(42.5, (side * angle).rem_euclid(TAU), false, -30.0).0;
            assert!(depth(1.39) < -1.8);
            assert!(depth(1.12) > 0.3);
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
