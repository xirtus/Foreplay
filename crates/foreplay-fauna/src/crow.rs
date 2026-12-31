//! The American crow, in millimetres: the plan of its portrait on a branch and
//! of the one that walks and flies in a game. It looks along +z, its left is
//! +x, and the middle is the root of its bill. Bill, crown and throat are
//! measured from photographs in the public domain (iNaturalist, CC0), the outer
//! sizes from AVONET. Nothing of the pictures is in here but the measures.

use crate::coat::smooth;
use crate::owl::{ARM_QUILL, HAND_QUILL, LINING, UPPER_COVERT, coated, thinned};
use crate::plumage::{Feather3, Loft, Slice, Vane, coat, coat_by};
use crate::shape::{luck, spots};
use crate::wing::{
    Arm, Clay, Flight, Held, Laid, Manner, RUDDER, SKULL, TRUNK, Wing, hinges, level,
};
use crate::{Body, Effort, Pose};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use foreplay_motion::animal::air;
use std::f32::consts::{PI, TAU};

// Numbered as the owl's, which lays its coat the same way.
pub const DOWNY: u8 = 3;
pub const MANTLE: u8 = 4;
pub const COVERT: u8 = 5;
pub const QUILL: u8 = 6;
pub const TAIL: u8 = 7;
pub const THIGH: u8 = 8;
/// The bristles that lie forward over the nostrils.
pub const BRISTLE: u8 = 1;

/// Middle of the left eye and the size of the ball.
pub const BALL: f32 = 6.4;
pub const OPEN: f32 = 5.0;

fn slice(y: f32, z: f32, up: f32, down: f32, wide: f32) -> Slice {
    Slice {
        at: vec3(0.0, y, z),
        up,
        down,
        wide,
    }
}

/// From the root of the bill to the tip of the tail.
#[must_use]
pub fn trunk(flying: bool) -> Loft {
    let mut line = vec![
        slice(3.0, 3.0, 9.0, 10.0, 8.0),
        slice(4.0, -4.0, 14.3, 15.0, 12.5),
        slice(4.5, -15.0, 20.2, 22.0, 17.0),
        slice(3.0, -30.0, 24.0, 29.0, 20.0),
        slice(-4.0, -46.0, 29.0, 36.0, 23.0),
        slice(-18.0, -62.0, 37.0, 42.0, 28.5),
        slice(-38.0, -80.0, 41.0, 47.0, 36.0),
        slice(-62.0, -102.0, 42.0, 50.0, 43.0),
        slice(-88.0, -130.0, 40.0, 50.0, 47.0),
        slice(-112.0, -162.0, 37.0, 47.0, 46.0),
        slice(-132.0, -196.0, 32.0, 39.0, 39.0),
        slice(-147.0, -226.0, 24.0, 28.0, 30.0),
        slice(-159.0, -254.0, 15.0, 16.0, 22.0),
        slice(-172.0, -288.0, 8.0, 8.0, 20.0),
        slice(-196.0, -350.0, 4.0, 4.0, 29.0),
        slice(-228.0, -432.0, 2.5, 2.0, 37.0),
    ];
    if !flying {
        // A settled bird puffs the breast below the folded wing.
        for (s, fullness) in line[5..12].iter_mut().zip([0., 4., 10., 13., 11., 6., 2.]) {
            s.down += fullness;
        }
    }
    if flying {
        // Stretched out from the neck back, each part as long as it was.
        let was: Vec<Vec3> = line.iter().map(|s| s.at).collect();
        let sink = [
            1.0, -2.0, -5.0, -7.0, -8.0, -8.0, -8.0, -8.0, -8.0, -8.0, -9.0, -10.0,
        ];
        for (i, y) in (4..line.len()).zip(sink) {
            let ahead = line[i - 1].at;
            line[i].at = vec3(0.0, y, ahead.z - was[i].distance(was[i - 1]));
        }
    }
    Loft::new(&line, Vec3::Y)
}

/// Large American crow. AVONET supplementary dataset 1 (10.6084/m9.figshare.16586228),
/// AMNH 756373: 53.7 mm skull to tip and 15.4 mm wide at the front of the
/// nostrils. The BirdLife species row gives 35.4 mm from there to the tip
/// and 17.7 mm deep. The hidden attachment behind z=0 is not exposed bill.
/// Intervening profiles estimated from adult iNaturalist 332736593, 72146982.
pub const RIDGE: [[f32; 2]; 9] = [
    [-6.0, 14.0],
    [0.0, 13.7],
    [9.0, 11.6],
    [18.0, 9.3],
    [27.0, 8.7],
    [35.0, 7.3],
    [42.0, 4.1],
    [47.5, -0.7],
    [50.0, -6.0],
];
pub const MOUTH: [[f32; 2]; 9] = [
    [-6.0, -1.4],
    [0.0, -0.6],
    [9.0, 0.1],
    [18.0, 0.2],
    [27.0, -0.1],
    [35.0, -0.55],
    [42.0, -1.75],
    [47.0, -3.5],
    [49.9, -5.9],
];
pub const UNDER: [[f32; 2]; 9] = [
    [-6.0, -7.1],
    [0.0, -7.8],
    [9.0, -8.4],
    [18.0, -8.4],
    [27.0, -7.7],
    [35.0, -6.9],
    [41.0, -6.1],
    [45.0, -5.1],
    [47.7, -4.0],
];

/// The skin of one half of the bill: `v` from root to tip, `u` from the mouth
/// on its left over its edge to the mouth on its right.
#[must_use]
pub fn beak(upper: bool, u: f32, v: f32) -> Vec3 {
    use crate::toucan::trail;
    let edge = if upper { &RIDGE } else { &UNDER };
    let h = 1.0 - (2.0 * u - 1.0).abs();
    let side = if u < 0.5 { 1.0 } else { -1.0 };
    let (s, c) = (h * PI * 0.5).sin_cos();
    let (up, out) = (s.max(0.0).powf(0.9), c.max(0.0).powf(0.80));
    let q = trail(&MOUTH, v).lerp(trail(edge, v), up);
    let far = ((q.x + 6.0) / 56.0).clamp(0.0, 1.0);
    let mut half = 10.0 * (1.0 - far.powf(1.56)).max(0.0).powf(0.95) + 0.20;
    if upper {
        // A sharp ridge, and a cutting edge that overlaps the lower half.
        half *= 1.0 - 0.10 * smooth(0.55, 0.95, up);
    } else {
        half *= 0.93;
    }
    // A little lateral wear over the last third. Both cutting edges
    // follow the same centreline, including the hook at full closure.
    let drift = 0.52 * smooth(30.0, 50.0, q.x) - 0.17 * smooth(10.0, 30.0, q.x);
    vec3(drift + side * half * out, q.y, q.x)
}

/// What the bristles over the nostrils lie on: from the brow forward, close
/// to the ridge.
#[must_use]
pub fn hood() -> Loft {
    Loft::new(
        &[
            slice(3.0, -12.0, 13.5, 6.0, 11.0),
            slice(2.5, -4.0, 12.6, 5.0, 10.8),
            slice(2.0, 4.0, 11.6, 4.0, 10.0),
            slice(1.5, 12.0, 10.6, 3.0, 8.6),
            slice(1.0, 20.0, 9.6, 2.0, 7.3),
            slice(0.0, 28.0, 8.0, 1.0, 5.6),
            slice(-1.5, 36.0, 4.2, 1.0, 3.6),
        ],
        Vec3::Y,
    )
}

#[must_use]
pub fn bristles(l: &Loft) -> Vec<Feather3> {
    coat_by(l, 51, [1.0, 19.0], 0.5, |a, r, _| {
        if r.abs() > 1.42 {
            return None;
        }
        let long = 15.6 - 0.11 * a - 2.4 * r.abs() + 3.4 * luck(a, r);
        let mut f = vane(long, 0.92, 1.0);
        f.down = 0.0;
        let mut one = plume(vec2(a, r), BRISTLE, f, [0.4, 0.7], 1);
        // They close over the nostril from above.
        one.aim = r.signum() * 0.16 * smooth(0.2, 1.0, r.abs());
        one.sunk = true;
        Some(one)
    })
}

#[must_use]
pub fn vane(long: f32, half: f32, loose: f32) -> Vane {
    Vane {
        long,
        half: [half; 2],
        tip: 0.6,
        pitch: (0.24 + 0.005 * long).min(0.55),
        slant: 1.0,
        loose,
        shaft: 0.09 + 0.005 * long,
        down: 0.2,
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
        sunk: false,
        dome: 0.09,
        kind,
        seed,
    }
}

/// The front of the shut wing, along the trunk.
pub const BEND: f32 = 84.0;

/// Upper and lower edge of the shut wing, `x` from its bend back.
#[must_use]
pub fn edges(x: f32) -> [f32; 2] {
    let t = x / 300.0;
    [
        0.24 + 0.22 * smooth(16.0, 0.0, x) + 0.06 * smooth(0.5, 0.95, t),
        1.05 + 0.86 * smooth(-10.0, 38.0, x).powf(0.6) - 0.66 * smooth(0.28, 0.9, t),
    ]
}

#[must_use]
pub fn covered(a: f32, r: f32) -> bool {
    let x = a - BEND;
    let [top, low] = edges(x);
    x > 18.0 && x < 225.0 && r.abs() > top + 0.32 && r.abs() < low - 0.22
}

/// Millimetres ahead and above the centre of the eye in profile.
fn orbit(p: Vec3) -> Vec2 {
    vec2(p.z + 15.6, p.y - 9.6)
}

fn eyed(p: Vec3) -> f32 {
    orbit(p).length()
}

/// Middle of the left ball, by the skin there.
#[must_use]
pub fn eye(body: &Loft) -> (Vec3, Vec3) {
    let (mut best, mut spot) = (f32::MAX, Vec2::ZERO);
    for i in 0..160 {
        for j in 0..160 {
            let q = vec2(4.0 + i as f32 * 0.2, 0.7 + j as f32 * 0.008);
            let d = eyed(body.at(q.x, q.y));
            if d < best {
                (best, spot) = (d, q);
            }
        }
    }
    let n = (body.out(spot.x, spot.y) + vec3(0.0, 0.0, 0.18)).normalize();
    (body.at(spot.x, spot.y) - n * (BALL - 2.2), n)
}

/// The coat of head, trunk and tail, with the wings shut or without them.
#[must_use]
pub fn dress(body: &Loft, flying: bool) -> Vec<Feather3> {
    let mut all = coat_by(body, 21, [0.8, 322.0], 0.4, |a, r, _| {
        let p = body.at(a, r);
        let from = if a < 45.0 { eyed(p) } else { 99.0 };
        if from < 5.7 || (!flying && covered(a, r)) || p.z > 3.0 {
            return None;
        }
        let back = smooth(1.5, 1.1, r.abs());
        let body_ = smooth(62.0, 110.0, a);
        // The throat has long pointed ones.
        let throat = smooth(18.0, 50.0, a) * smooth(110.0, 80.0, a) * smooth(1.8, 2.4, r.abs());
        let long = 5.5
            + 8.0 * smooth(0.0, 50.0, a)
            + 14.0 * body_
            + 7.0 * throat
            + 16.0 * smooth(268.0, 310.0, a);
        let shiny = back * body_ * smooth(290.0, 280.0, a);
        let kind = if shiny > 0.5 { MANTLE } else { DOWNY };
        let long =
            long * (1.0 + 0.45 * shiny + 0.5 * throat) * (0.45 + 0.55 * smooth(5.0, 13.0, from));
        // Those of head and neck are narrow and lie as sleek as silk.
        let silk = 1.0 - body_;
        let slim = 0.27 + 0.05 * body_ - 0.12 * throat - 0.07 * silk * (1.0 - throat);
        let mut f = vane(long * 1.2, long * slim, 0.9 - 0.45 * shiny.max(silk));
        f.point = 0.6 * silk;
        let [top, _] = edges(a - BEND);
        let over = smooth(top + 0.30, top - 0.05, r.abs())
            * smooth(60.0, 88.0, a)
            * smooth(255.0, 225.0, a);
        // The breast folds up over the front of the wing.
        let bend = smooth(62.0, 82.0, a) * smooth(122.0, 100.0, a) * smooth(2.4, 1.9, r.abs());
        let lift = if flying { 0.0 } else { over.max(bend) };
        f.down *= 1.0 - 0.8 * lift;
        let mut one = plume(
            vec2(a, r),
            kind,
            f,
            [0.2 + 4.0 * lift, 0.6 + 0.045 * long + 2.6 * throat],
            1,
        );
        one.sunk = true;
        // Close to the lids they lie flat.
        one.rise[1] *= smooth(4.0, 12.0, from);
        // Away round the eye.
        let up = if r.abs() < 1.3 { -1.0 } else { 1.0 };
        one.aim = r.signum() * up * 0.31 * smooth(15.0, 7.0, from);
        // The superciliary feathers run up and back from the bill.
        // Raise the existing crown rows over the sloping lid, tapering
        // out into both the temple and the nasal bristles.
        let eye = orbit(p);
        let band = eye.y - (6.2 - 0.36 * eye.x);
        let brow =
            smooth(-9.0, -2.5, eye.x) * smooth(13.0, 7.0, eye.x) * smooth(3.7, 0.6, band.abs());
        one.rise[0] += 0.85 * brow;
        one.rise[1] += 0.96 * brow;
        one.aim -= r.signum() * 0.24 * brow;
        Some(one)
    });
    // Trim the lores to the orbital fold after planting the rows. The
    // shortest vane controls row spacing all the way around the head.
    for f in &mut all {
        if f.root.x > 34.0 {
            continue;
        }
        let p = body.at(f.root.x, f.root.y);
        if p.z > -15.6 {
            let under_brow = smooth(1.0, 4.6, orbit(p).y);
            let trim = ((eyed(p) - 5.6 + 1.2 * under_brow).max(0.85) / f.vane.long).min(1.0);
            f.vane.long *= trim;
            f.vane.half = f.vane.half.map(|h| h * trim.sqrt());
        }
    }
    for side in [1.0f32, -1.0] {
        for i in 0..6 {
            let k = i as f32;
            let half = 17.0 - 0.6 * k;
            let mut f = vane(176.0 - 2.0 * k - 1.6 * k * k, half, 0.15);
            f.half = if side > 0.0 {
                [half, half * 0.6]
            } else {
                [half * 0.6, half]
            };
            f.tip = 0.17;
            f.shaft = 1.0;
            f.slant = 1.3;
            let mut one = plume(
                vec2(302.0, side * (0.14 + 0.27 * k)),
                TAIL,
                f,
                [3.4 - 0.5 * k, 0.8],
                700 + i * 2 + u64::from(side > 0.0),
            );
            one.dome = 0.05;
            if flying {
                one.aim = side * 0.07 * k;
            }
            all.push(one);
        }
        if !flying {
            shut(body, side, &mut all);
        }
    }
    all
}

fn shut(body: &Loft, side: f32, all: &mut Vec<Feather3>) {
    let place = |x: f32, q: f32| {
        let [top, low] = edges(x);
        vec2(BEND + x, side * (top + (low - top) * q))
    };
    let mut add = |x: f32, q: f32, to: f32, kind: u8, mut f: Vane, rise: [f32; 2], seed: u64| {
        if kind == QUILL {
            let h = f.half[0];
            f.half = if side > 0.0 {
                [h, h * 0.45]
            } else {
                [h * 0.45, h]
            };
        }
        let (a, b) = (place(x, q), place(x + f.long, to));
        let k = body.stretch(a.x + 0.5 * f.long, a.y);
        let mut one = plume(
            a,
            kind,
            f,
            rise,
            seed ^ if side > 0.0 { 0 } else { 1 << 30 },
        );
        one.aim = ((b.y - a.y) * k.y / f.long).atan();
        one.dome = 0.07;
        all.push(one);
    };
    // The hand reaches far beyond the rest, one tip behind the other.
    for i in 0..10u64 {
        let t = i as f32 / 9.0;
        let mut f = vane(168.0 + 62.0 * smooth(0.0, 0.8, t), 13.0, 0.10);
        f.tip = 0.30;
        f.shaft = 1.2;
        f.slant = 1.5;
        add(
            74.0 - 3.0 * t,
            0.68 + 0.30 * t,
            0.30 + 0.55 * t,
            QUILL,
            f,
            [9.6 - 4.0 * t, 2.2],
            500 + i,
        );
    }
    for i in 0..13u64 {
        let t = i as f32 / 12.0;
        let mut f = vane(142.0 - 42.0 * t, 16.0, 0.12);
        f.tip = 0.30;
        f.shaft = 1.0;
        f.slant = 1.4;
        let q = 0.84 - 0.66 * t.powf(1.25);
        add(
            78.0 - 14.0 * t,
            q,
            q * 0.94,
            QUILL,
            f,
            [10.6 + 1.0 * t - 3.0 * smooth(0.7, 1.0, t), 2.4],
            520 + i,
        );
    }
    let (mut row, mut x) = (0u64, 96.0f32);
    while x > -8.0 {
        let t = smooth(-8.0, 96.0, x);
        let long = 17.0 + 66.0 * t.powf(1.3);
        let half = long * (0.28 - 0.085 * t);
        let [top, low] = edges(x);
        let wide = (low - top) * body.stretch(BEND + x, side * 0.5 * (top + low)).y;
        let count = (wide / (half * 0.95)).ceil() as u64;
        for i in 0..count {
            let seed = 10_000 + row * 100 + i;
            let j = |k: u32| luck(seed as f32 * 0.013, k as f32) - 0.5;
            let q = (i as f32 + 0.25 + 0.5 * (row % 2) as f32 + 0.3 * j(1)) / count as f32;
            let mut f = vane(
                long * (1.0 + 0.2 * j(2)),
                half * (1.0 + 0.2 * j(5)),
                0.20 + 0.35 * (1.0 - t),
            );
            f.tip = 0.55;
            f.down = 0.08 * t;
            let h = (12.0 + 0.8 * (1.0 - t) + 0.35 * j(3) + 0.5 * (i % 2) as f32)
                * smooth(-14.0, 10.0, x).max(0.25)
                * (0.30 + 0.70 * smooth(0.0, 0.26, q))
                * (0.6 + 0.4 * smooth(1.0, 0.85, q));
            let q = q.min(0.985);
            add(
                x - 12.0 * (q - 0.35) + 0.16 * long * j(4),
                q,
                q * 0.985,
                COVERT,
                f,
                [h, 0.9 + 0.050 * long],
                seed,
            );
        }
        x -= (0.27 * long).max(4.0);
        row += 1;
    }
}

/// Colour of a feather `u` to its tip and `v` across it: black that is blue on
/// the back and violet on wing and tail, darkest along the edge, so that every
/// feather of the back shows like a scale.
#[must_use]
pub fn tint(f: &Feather3, u: f32, v: f32) -> Vec3 {
    let mixed = (f.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 44) as f32 * 1e-3;
    let own = luck(mixed, 5.0);
    let black = vec3(0.0085, 0.0082, 0.0092);
    let blue = vec3(0.0060, 0.0105, 0.0195);
    let violet = vec3(0.0088, 0.0084, 0.0136);
    let rim = smooth(0.70, 0.92, v.abs().max(u));
    (0.82 + 0.36 * own)
        * match f.kind {
            MANTLE | COVERT | UPPER_COVERT => {
                1.5 * blue.lerp(violet, 0.35 + 0.4 * own).lerp(black * 0.45, rim)
            }
            QUILL | TAIL | HAND_QUILL | ARM_QUILL => {
                let web = smooth(0.0, 0.25, v.abs());
                let edge = smooth(0.72, 0.90, v.abs()) * smooth(1.0, 0.94, v.abs());
                black.lerp(blue.lerp(violet, 0.6), 0.9 * web) * (1.0 + 1.3 * edge)
            }
            BRISTLE => black * 1.25,
            THIGH => black,
            _ => {
                let head = smooth(70.0, 30.0, f.root.x);
                let hackle = smooth(24.0, 52.0, f.root.x) * smooth(116.0, 88.0, f.root.x);
                let gloss = smooth(0.22, 0.78, u) * (1.0 - rim);
                black.lerp(blue, 0.50 + 0.25 * head) + blue * (1.7 * hackle * gloss * own)
            }
        }
}

/// Horn of the bill at a place of it: grey-black, paler along edge and tip.
#[must_use]
pub fn horn(p: Vec3, h: f32) -> Vec3 {
    let streak = spots(vec2(p.z * 0.12, p.y * 1.6)) + 0.5 * spots(vec2(p.z * 0.5, p.y * 3.0));
    let base = vec3(0.021, 0.024, 0.032) * (1.0 + 0.28 * streak);
    base.lerp(vec3(0.006, 0.005, 0.006), 0.8 * smooth(0.11, 0.0, h))
        .lerp(vec3(0.050, 0.047, 0.046), 0.6 * smooth(40.0, 47.0, p.z))
}

/// Hip, hock and the middle of the sole of one that stands, on its left.
pub const HIP: Vec3 = Vec3::new(24.0, -112.0, -150.0);
pub const HOCK: Vec3 = Vec3::new(24.0, -180.0, -150.0);
pub const FOOT: Vec3 = Vec3::new(24.0, -238.0, -124.0);

/// The feathered leg, from the hip to just above the hock.
#[must_use]
pub fn drumstick(hip: Vec3, hock: Vec3) -> Loft {
    let ball = |at: Vec3, s: f32| Slice {
        at,
        up: s,
        down: s,
        wide: s,
    };
    Loft::new(
        &[
            ball(hip, 25.0),
            ball(hip.lerp(hock, 0.35), 19.0),
            ball(hip.lerp(hock, 0.7), 10.5),
            ball(hip.lerp(hock, 0.93), 5.2),
            ball(hock, 3.6),
        ],
        Vec3::Z,
    )
}

#[must_use]
pub fn stocking(l: &Loft, seed: u64) -> Vec<Feather3> {
    coat(l, seed, [2.0, l.long() - 5.0], |a, r, _| {
        let low = smooth(0.45, 0.95, a / l.long());
        let long = 17.0 - 9.5 * low;
        let mut one = plume(
            vec2(a, r),
            THIGH,
            vane(long, 4.4 - 2.2 * low, 0.95),
            [0.2, 1.6 - 1.3 * low],
            1,
        );
        one.sunk = true;
        Some(one)
    })
}

/// How far down a line is at `x`; for what is drawn along bill and wing.
#[must_use]
pub fn along(line: &[[f32; 2]], x: f32) -> f32 {
    level(line, x)
}

const FRONT: &[[f32; 2]] = &[
    [-30.0, 26.0],
    [30.0, 4.0],
    [88.0, -10.0],
    [140.0, -22.0],
    [172.0, -28.0],
    [208.0, -20.0],
    [240.0, 0.0],
    [262.0, 22.0],
];
const THICK: &[[f32; 2]] = &[
    [-30.0, 18.0],
    [40.0, 14.0],
    [100.0, 10.0],
    [172.0, 6.0],
    [262.0, 2.0],
];
/// How far back the coverts reach.
const REACH: &[[f32; 2]] = &[
    [-30.0, 104.0],
    [80.0, 100.0],
    [172.0, 92.0],
    [230.0, 72.0],
    [262.0, 54.0],
];
const WRIST: f32 = 172.0;
/// A wing for every kind of flying, with open fingers at its end.
pub static ARMS: Arm = Arm {
    shoulder: vec3(28.0, 6.0, -92.0),
    front: FRONT,
    thick: THICK,
    chord: 78.0,
    elbow: 88.0,
    wrist: WRIST,
    tips: 262.0,
    size: 0.32,
};

fn fan(x: f32) -> f32 {
    1.58 - 0.06 * smooth(0.0, 150.0, x) - 1.05 * smooth(160.0, 262.0, x)
}

/// The feathers of an open wing. `few` leaves out most of the small ones, for
/// a game.
#[must_use]
pub fn wing(side: f32, few: bool) -> Vec<Laid> {
    let mut all = Vec::new();
    let own = if side > 0.0 { 0 } else { 1 << 20 };
    let chance = |a: u64, k: f32| luck((a + own / 1000) as f32 * 0.0137, k) - 0.5;
    let lone =
        |kind: u8, vane: Vane, seed: u64| plume(Vec2::ZERO, kind, vane, [0.0; 2], seed + own);
    let stiff = |long: f32, half: [f32; 2]| {
        let mut f = vane(long, half[0], 0.15);
        f.half = half;
        f.tip = 0.28;
        f.shaft = 1.1;
        f.slant = 1.4;
        f.down = 0.02;
        f
    };
    let hand = [
        156.0, 164.0, 175.0, 190.0, 207.0, 220.0, 224.0, 212.0, 184.0, 138.0,
    ];
    for (i, long) in hand.into_iter().enumerate() {
        let (me, t) = (i as u64, i as f32 / 9.0);
        let half = 22.0 - 6.0 * t;
        let x = WRIST - 3.0 + 88.0 * t;
        all.push(Laid {
            feather: lone(
                HAND_QUILL,
                stiff(
                    long * (1.0 + 0.03 * chance(me, 1.0)),
                    [half, half * (0.70 - 0.24 * t)],
                ),
                300 + me,
            ),
            root: vec2(x, level(FRONT, x) + 27.0 - 14.0 * t),
            quill: true,
            way: 1.46 - 1.14 * t.powf(0.95) + 0.03 * chance(me, 2.0),
            curve: 0.05 + 0.12 * t,
            high: [-1.1, -1.1 + 3.4 * t],
            tilt: 1.8,
            flex: 5.0 + 26.0 * t.powf(1.5),
            notch: 0.42 * smooth(0.35, 0.65, t),
        });
    }
    for i in 0..13u64 {
        let k = i as f32;
        let x = WRIST - 13.0 - 14.2 * k;
        let long = 142.0 - 1.0 * k - 26.0 * smooth(8.0, 12.0, k);
        all.push(Laid {
            feather: lone(
                ARM_QUILL,
                stiff(long * (1.0 + 0.04 * chance(40 + i, 1.0)), [21.0, 13.0]),
                340 + i,
            ),
            root: vec2(x, level(FRONT, x) + 40.0 + 0.6 * k),
            quill: true,
            way: 1.48 + 0.012 * k + 0.03 * chance(40 + i, 2.0),
            curve: 0.05,
            high: [0.0, 0.0],
            tilt: 1.7,
            flex: 3.0 + 3.0 * chance(40 + i, 3.0),
            notch: 0.0,
        });
    }
    let rows: [(f32, f32); 7] = [
        (74.0, 1.0),
        (52.0, 0.76),
        (41.0, 0.58),
        (33.0, 0.43),
        (27.0, 0.30),
        (22.0, 0.19),
        (18.0, 0.10),
    ];
    for face in [1.0f32, -1.0] {
        for (row, (long, to)) in rows.into_iter().enumerate() {
            let k = row as f32;
            if few && face < 0.0 && row % 2 == 1 {
                continue;
            }
            let half = long * (0.175 + 0.016 * k) * if few { 1.3 } else { 1.0 };
            let gap = half * 1.02;
            for i in 0..(292.0 / gap) as usize {
                let me = 1000 * (row as u64 + 1) + i as u64 + u64::from(face > 0.0) * 40_000;
                let x = -30.0 + gap * (i as f32 + 0.5 * (row % 2) as f32 + 0.35 * chance(me, 1.0));
                let far = smooth(155.0, 262.0, x);
                let long = long * (1.0 - 0.28 * far) * (1.0 + 0.14 * chance(me, 2.0));
                let end = level(REACH, x) * to * (1.0 + 0.10 * chance(me, 7.0));
                let mut f = vane(long, half * (1.0 - 0.2 * far), 0.4);
                f.down = 0.06;
                let high = [0.6 + 0.48 * k, 1.1 + 0.5 * k].map(|h| h + 0.6 * chance(me, 3.0));
                all.push(Laid {
                    feather: lone(if face < 0.0 { LINING } else { UPPER_COVERT }, f, me),
                    root: vec2(x, (end - long * fan(x).sin()).max(1.8) * face),
                    quill: false,
                    way: fan(x) + 0.12 * chance(me, 4.0),
                    curve: 0.06,
                    high,
                    tilt: 0.5,
                    flex: 0.0,
                    notch: 0.0,
                });
            }
        }
    }
    all
}

/// The root of the neck, a bone of one that walks.
const NAPE: u8 = 3;
/// Drumstick, shank and toes of its left leg; those of its right come after.
const LEGS: u8 = 4;

fn only(b: u8) -> Held {
    ([b, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// What carries the coat so far from the bill: one that flies has no nape.
fn held(flying: bool) -> impl Fn(bool, f32) -> Held {
    move |tail, a| {
        let (head, chest) = (smooth(44.0, 14.0, a), smooth(58.0, 104.0, a));
        if tail {
            only(RUDDER)
        } else if flying {
            let head = smooth(88.0, 24.0, a);
            ([SKULL, TRUNK, 0, 0], [head, 1.0 - head, 0.0, 0.0])
        } else {
            (
                [SKULL, TRUNK, NAPE, 0],
                [head, chest, 1.0 - head - chest, 0.0],
            )
        }
    }
}

fn dyed(f: &Feather3, v: f32, _: Vec3, _: f32) -> Vec3 {
    // The gloss a game's light cannot give goes into the colour.
    tint(f, v, 0.45) * 1.25
}

/// Narrow folds around the globe, from the wet edge into the feather bed.
#[must_use]
pub fn eyelid(at: Vec3, n: Vec3, a: f32, t: f32) -> (Vec3, Vec3) {
    let lid = crate::beak::Lid {
        ring: vec3(0.010, 0.009, 0.011),
        bead: vec3(0.032, 0.030, 0.033),
        beads: 43.0,
        bold: 0.33,
        fat: 0.125,
        corners: [0.025, 0.065],
        shade: 0.244,
        almond: [0.262, 0.925],
    };
    let [x, y] = crate::seabird::gazing(n);
    let (r, h, colour) = lid.at(a, t, BALL, OPEN);
    // Catch a little light along the lower, wet inner fold. The outer
    // margin sinks into the crown where the brow overhangs the eye.
    let edge = smooth(0.05, 0.20, t) * smooth(0.42, 0.21, t);
    let fold = colour * (1.0 + edge * (0.9 - 0.65 * a.sin()));
    let brow = smooth(0.1, 0.8, a.sin()) * smooth(0.45, 0.88, t);
    (
        at + n * h + (x * a.cos() + y * a.sin()) * r,
        fold * (1.0 - 0.4 * brow),
    )
}

/// Bill, bristles and eyes.
fn face(c: &mut Clay, body: &Loft) {
    for upper in [true, false] {
        let at = |k: usize| beak(upper, (k % 17) as f32 / 16.0, (k / 17) as f32 / 18.0);
        let grid: Vec<_> = (0..17 * 19)
            .map(|k| {
                let h = 1.0 - (2.0 * (k % 17) as f32 / 16.0 - 1.0).abs();
                (at(k), horn(at(k), h))
            })
            .collect();
        let out = |k: usize| {
            let (i, j) = (k % 17, k / 17);
            let across = grid[j * 17 + (i + 1).min(16)].0 - grid[j * 17 + i.max(1) - 1].0;
            let along = grid[(j + 1).min(18) * 17 + i].0 - grid[(j.max(1) - 1) * 17 + i].0;
            let n = across.cross(along).normalize_or(Vec3::Z);
            let mid = vec3(0.0, along_mouth(grid[k].0.z), grid[k].0.z);
            if n.dot(grid[k].0 - mid) < 0.0 { -n } else { n }
        };
        let start = c.count();
        c.sheet(16, 18, &grid, out, [0.34, 0.0], |_| only(SKULL));
        let inside = c.count();
        c.palate(16, 18, &grid, upper, 0.16);
        // The mouth lining of an adult is dark even at full gape.
        for v in &mut c.body.vertices[inside..] {
            v.colour *= vec3(0.032, 0.095, 0.16);
        }
        if !upper {
            c.bill(start, grid[0].0.with_x(0.0));
        }
    }
    let l = hood();
    let coat: Vec<Feather3> = bristles(&l)
        .into_iter()
        .filter_map(|mut f| {
            let mixed = (f.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 44) as f32 * 1e-3;
            f.vane.half = f.vane.half.map(|h| h * 1.5);
            (luck(mixed, 9.0) < 0.50).then_some(f)
        })
        .collect();
    let dark = |_: Vec3, _: f32, _: f32| Some(Vec3::splat(0.010));
    let skull = |_: bool, _: f32| only(SKULL);
    coated(c, &l, &coat, [0.0, 1.0], [6, 1], dark, dyed, skull);
    let (at, n) = eye(body);
    for side in [1.0f32, -1.0] {
        let flip = vec3(side, 1.0, 1.0);
        let (at, n) = (at * flip, n * flip);
        c.eye(AnimalEye::Crow, SKULL, at, [n * BALL, Vec3::Z], OPEN / BALL);
        let folds: Vec<_> = (0..37 * 9)
            .map(|k| eyelid(at, n, (k % 37) as f32 * TAU / 36.0, (k / 37) as f32 / 8.0))
            .collect();
        c.sheet(36, 8, &folds, |_| n, [0.42, 0.0], |_| only(SKULL));
    }
}

fn along_mouth(z: f32) -> f32 {
    level(&MOUTH, z)
}

/// The three toes ahead and the one behind, flat on the ground, with claws.
fn toes(c: &mut Clay, sole: Vec3, side: f32, curl: f32) {
    for (turn, long, fat) in [
        (0.04f32, 34.0f32, 1.0f32),
        (-0.42, 27.0, 0.92),
        (0.46, 26.0, 0.92),
        (PI, 23.0, 1.15),
    ] {
        let turn = turn * side;
        let way = vec3(turn.sin(), 0.0, turn.cos());
        let low = |t: f32| sole + way * (long * t) - Vec3::Y * (curl * long * t * t);
        let line = [
            low(0.0),
            low(0.35) + Vec3::Y * 1.2,
            low(0.7) - Vec3::Y * 0.3,
            low(1.0),
        ];
        c.tube(&line, |t| (3.3 - 0.9 * t) * fat, Vec3::splat(0.022));
        let claw = [
            low(0.97) + Vec3::Y * 0.4,
            low(1.22) + Vec3::Y * 1.8,
            low(1.42) - Vec3::Y * 2.4,
        ];
        c.tube(
            &claw,
            |t| (2.2 * (1.0 - t).powf(0.75) + 0.1) * fat,
            Vec3::splat(0.010),
        );
    }
}

/// The body of one that flies, in metres. Draw both sides.
#[must_use]
pub fn grow() -> Body {
    let mut c = Clay::default();
    let body = trunk(true);
    face(&mut c, &body);
    let under = |_: Vec3, _: f32, _: f32| Some(Vec3::splat(0.009));
    let coat = thinned(dress(&body, true));
    let skin = [0.0, 330.0];
    coated(
        &mut c,
        &body,
        &coat,
        skin,
        [40, 60],
        under,
        dyed,
        held(true),
    );
    for side in [1.0f32, -1.0] {
        spread(&mut c, side);
        // Feet drawn up under the tail.
        let hock = body.at(212.0, side * 2.75);
        let sole = hock + vec3(0.0, -4.0, -46.0);
        c.tube(&[hock, sole], |_| 3.3, Vec3::splat(0.022));
        for turn in [-0.25f32, 0.0, 0.25] {
            let way = vec3(turn.sin(), -0.25, -turn.cos()) * 30.0;
            c.tube(
                &[sole, sole + way * 0.6, sole + way + Vec3::NEG_Y * 5.0],
                |t| 3.0 - 2.2 * t,
                Vec3::splat(0.018),
            );
        }
    }
    c.done(&bones())
}

fn spread(c: &mut Clay, side: f32) {
    let w = Wing { arm: &ARMS, side };
    let spot = |k: usize| {
        let v = (k / 17) as f32 / 24.0;
        let u = (k % 17) as f32 / 8.0 - 1.0;
        (-30.0 + 288.0 * v, u * 74.0 * (1.0 - 0.4 * v))
    };
    let grid: Vec<_> = (0..17 * 25)
        .map(|k| {
            let (x, s) = spot(k);
            (w.skin(x, s), Vec3::splat(0.010))
        })
        .collect();
    let out = |k: usize| {
        let (x, s) = spot(k);
        w.out(x, s)
    };
    c.sheet(16, 24, &grid, out, [0.7, 0.0], |k| w.held(spot(k).0));
    for laid in wing(side, true) {
        let x = laid.root.x;
        let f = &laid.feather;
        let long = f.vane.long;
        let paint = |v: f32| dyed(f, v, Vec3::ZERO, 1.0);
        if laid.quill {
            let grid = laid.grid(&w, 2, (long / 7.0) as usize);
            let on = |v: f32| {
                if f.kind == HAND_QUILL {
                    w.quill(x, v)
                } else {
                    w.held(x)
                }
            };
            c.feather(f, [0.42, 0.5], paint, &grid, Vec3::Y, on);
            // Silvery from below against the light.
            let below = |v: f32| paint(v) + Vec3::splat(0.012);
            c.feather(f, [0.40, 0.5], below, &grid, Vec3::NEG_Y, on);
        } else {
            let grid = laid.grid(&w, 2, (long / 8.0).clamp(2.0, 8.0) as usize);
            c.feather(f, [0.5, 0.0], paint, &grid, w.out(x, laid.root.y), |_| {
                w.held(x)
            });
        }
    }
}

fn mid(body: &Loft, a: f32) -> Vec3 {
    (body.at(a, 0.0) + body.at(a, PI)) * 0.5
}

fn bones() -> Vec<Vec3> {
    let body = trunk(true);
    hinges(
        &ARMS,
        [mid(&body, 120.0), mid(&body, 56.0), mid(&body, 300.0)],
    )
}

/// How it goes: steady rowing beats, hardly a glide.
#[must_use]
pub fn flight(at: Vec3, yaw: f32, time: f32) -> Flight {
    let manner = Manner {
        speed: 11.0,
        way: &air::CROW,
        span: 0.88,
        tip: [0.17, 0.339],
        busy: true,
        waves: 0.0,
        bow: 0.06,
        gaze: 0.8,
    };
    Flight::new(manner, &bones(), at, yaw, time)
}

/// How high its soles are over the ground.
const THIN: f32 = 3.4;

/// Rest places of the ten bones of one that walks.
fn joints() -> [Vec3; 10] {
    let body = trunk(false);
    let sole = FOOT + Vec3::Y * THIN;
    let flip = |p: Vec3| p * vec3(-1.0, 1.0, 1.0);
    [
        HIP.with_x(0.0),
        mid(&body, 30.0),
        mid(&body, 300.0),
        mid(&body, 82.0),
        HIP,
        HOCK,
        sole,
        flip(HIP),
        flip(HOCK),
        flip(sole),
    ]
}

/// The body of one that stands and walks, in metres. Draw both sides.
#[must_use]
pub fn stand() -> Body {
    let mut c = Clay::default();
    let body = trunk(false);
    face(&mut c, &body);
    let under = |_: Vec3, _: f32, _: f32| Some(Vec3::splat(0.009));
    let coat = thinned(dress(&body, false));
    let skin = [0.0, 330.0];
    coated(
        &mut c,
        &body,
        &coat,
        skin,
        [40, 60],
        under,
        dyed,
        held(false),
    );
    let joints = joints();
    for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
        let first = LEGS + 3 * i as u8;
        let [hip, hock, sole] = [0, 1, 2].map(|k| joints[usize::from(first) + k]);
        let l = drumstick(hip, hock);
        let hairs = thinned(stocking(&l, 60 + i as u64));
        let on = |_: bool, _: f32| only(first);
        coated(
            &mut c,
            &l,
            &hairs,
            [0.0, l.long()],
            [12, 10],
            under,
            dyed,
            on,
        );
        let start = c.count();
        c.tube(
            &[
                hock + (hock - sole) * 0.12,
                hock,
                hock.lerp(sole, 0.5),
                sole,
            ],
            |t| 3.2 + 0.8 * smooth(0.4, 0.2, t),
            Vec3::splat(0.022),
        );
        c.hold(start, |_| only(first + 1));
        let start = c.count();
        toes(&mut c, sole, side, 0.0);
        c.hold(start, |_| only(first + 2));
    }
    c.done(&joints)
}

/// One that goes about on the ground: it walks with long steps and a nodding
/// head, stands and looks about, and picks things up with its bill.
#[derive(Clone, Debug)]
pub struct Walk {
    /// The ground between its feet, and which way it looks.
    pub at: Vec3,
    pub yaw: f32,
    /// Metres a second, and what it would like.
    pub speed: f32,
    pub pace: f32,
    /// Where it wants to go.
    pub goal: Option<Vec3>,
    /// What it eyes, or nothing.
    pub mark: Option<Vec3>,
    /// How far down its bill is: 1 picks from the ground.
    pub peck: f32,
    /// Where in a double step it is, 0..1.
    pub phase: f32,
    /// Its head: round to its left, and down.
    pub look: Vec2,
    want: Vec2,
    until: f32,
    picks: f32,
    time: f32,
    turns: u32,
}

/// Metres it gets ahead with two steps.
const STRIDE: f32 = 0.21;
/// How much of the time a foot is on the ground.
const DUTY: f32 = 0.62;

impl Walk {
    #[must_use]
    pub fn new(at: Vec3, yaw: f32, time: f32) -> Self {
        Self {
            at,
            yaw,
            speed: 0.0,
            pace: 0.42,
            goal: None,
            mark: None,
            peck: 0.0,
            phase: 0.0,
            look: Vec2::ZERO,
            want: Vec2::ZERO,
            until: time,
            picks: 0.0,
            time,
            turns: 0,
        }
    }

    /// Has it pick `times` things up from the ground where it stands.
    pub fn pick(&mut self, times: u32) {
        self.picks = times as f32;
    }

    /// Whether its bill is busy on the ground.
    #[must_use]
    pub fn picking(&self) -> bool {
        self.picks > 0.0 || self.peck > 0.02
    }

    /// `ground` is how high the ground is at a place.
    pub fn step(&mut self, dt: f32, ground: impl Fn(Vec3) -> f32) {
        self.time += dt;
        let mut pace = 0.0;
        if let Some(goal) = self.goal {
            let to = (goal - self.at).with_y(0.0);
            if to.length() < 0.05 {
                self.goal = None;
            } else {
                let turn = (to.x.atan2(to.z) - self.yaw + PI).rem_euclid(TAU) - PI;
                self.yaw += turn.clamp(-3.0 * dt, 3.0 * dt);
                pace = self.pace * smooth(1.6, 0.4, turn.abs()).max(0.12);
                // It does not walk with its bill on the ground.
                pace *= smooth(0.3, 0.0, self.peck);
            }
        }
        self.speed += (pace - self.speed) * (1.0 - (-7.0 * dt).exp());
        if self.speed > 0.01 {
            self.phase = (self.phase + self.speed * dt / STRIDE).fract();
        }
        self.at += vec3(self.yaw.sin(), 0.0, self.yaw.cos()) * self.speed * dt;
        self.at.y = ground(self.at);
        // A quick stab, a moment on the ground, and up again.
        if self.picks > 0.0 && self.speed < 0.08 {
            self.picks = (self.picks - dt * 1.15).max(0.0);
            let t = 1.0 - self.picks.fract();
            let t = if self.picks == 0.0 { 1.0 } else { t };
            self.peck = smooth(0.05, 0.30, t) * smooth(0.98, 0.62, t);
        } else {
            self.peck *= (-8.0 * dt).exp();
        }
        let own = |k: f32| luck(self.turns as f32 * 0.071 + self.yaw, k);
        if let Some(mark) = self.mark {
            let to = Quat::from_rotation_y(-self.yaw) * (mark - self.at - Vec3::Y * 0.23);
            // Eyes on its sides: it looks with one of them, not with both.
            let round = to.x.atan2(to.z);
            let aside = if round > 0.0 { -0.9 } else { 0.9 };
            self.want = vec2(
                (round + aside).clamp(-1.6, 1.6),
                (-to.y).atan2(to.with_y(0.0).length()).clamp(-0.7, 0.7),
            );
        } else if self.time > self.until {
            self.want = vec2((own(1.0) - 0.5) * 2.4, 0.35 * own(3.0) - 0.12);
            self.until = self.time + 0.5 + 1.8 * own(5.0);
            self.turns += 1;
        }
        let calm = 1.0 - 0.6 * smooth(0.05, 0.3, self.speed);
        self.look += (self.want * calm - self.look) * (1.0 - (-16.0 * dt).exp());
    }

    /// Turns of trunk, nape and skull, and where nape, skull and tail are, with
    /// its bill so far down. In the bird's own frame.
    fn spine(&self, down: f32, rest: &[Vec3; 10]) -> [(Quat, Vec3); 4] {
        let go = smooth(0.03, 0.25, self.speed);
        let beat = self.phase * TAU;
        // Low on its legs when it walks, and rolling from foot to foot.
        let alert = (1.0 - go) * smooth(0.70, 0.0, down);
        let sink = 4.8 * alert - 9.0 * go - 1.2 * go * (2.0 * beat).cos() - 14.0 * down;
        let hip = rest[0] + vec3(-3.0 * go * beat.sin(), sink, 0.0);
        let breath = 0.008 * (self.time * 3.4).sin();
        // Lift the chest over the same planted feet, draw the nape back
        // and counter-rotate the tail. Release before a stride or stab.
        let trunk = Quat::from_rotation_x(-0.045 * alert + 0.95 * down + 0.05 * go + breath)
            * Quat::from_rotation_z(0.07 * go * beat.sin());
        let nod = 0.17 * go * (2.0 * beat + 0.8).sin();
        let nape = trunk
            * Quat::from_rotation_y(0.3 * self.look.x * (1.0 - down))
            * Quat::from_rotation_x(0.45 * down + nod - 0.43 * alert);
        let free = 1.0 - down;
        let level = Quat::from_rotation_y(self.look.x * free)
            * Quat::from_rotation_x(self.look.y * free + 1.05 * down - 0.038 * alert);
        let nape_at = hip + trunk * (rest[3] - rest[0]);
        let skull_at = nape_at + nape * (rest[1] - rest[3]);
        let tail = trunk
            * Quat::from_rotation_x(0.09 * alert + 0.10 * go * (2.0 * beat).sin() - 0.25 * down);
        [
            (trunk, hip),
            (level, skull_at),
            (tail, hip + trunk * (rest[2] - rest[0])),
            (nape, nape_at),
        ]
    }

    /// The tip of its bill, in the world.
    #[must_use]
    pub fn bill(&self) -> Vec3 {
        let rest = joints();
        self.place(tip(&self.spine(self.lowered(&rest), &rest), &rest))
    }

    fn place(&self, p: Vec3) -> Vec3 {
        let base = FOOT.with_x(0.0);
        self.at + Quat::from_rotation_y(self.yaw) * (p - base) * 0.001
    }

    /// How far it leans down, so that at `peck` 1 the bill just meets the
    /// ground.
    fn lowered(&self, rest: &[Vec3; 10]) -> f32 {
        let (mut low, mut high) = (0.0f32, 1.6f32);
        for _ in 0..12 {
            let m = 0.5 * (low + high);
            if tip(&self.spine(m, rest), rest).y > FOOT.y {
                low = m;
            } else {
                high = m;
            }
        }
        low * self.peck
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let rest = joints();
        let spine = self.spine(self.lowered(&rest), &rest);
        let round = Quat::from_rotation_y(self.yaw);
        let mut all: Vec<(Quat, Vec3)> = spine.to_vec();
        let go = smooth(0.0, 0.12, self.speed);
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let [hip, hock, sole] = [4, 5, 6].map(|k| rest[k + 3 * i]);
            let t = (self.phase + 0.5 * i as f32).fract();
            let half = 0.5 * DUTY * STRIDE * 1000.0;
            // On the ground it goes back as fast as the bird goes ahead.
            let (ahead, up, fold) = if t < DUTY {
                (half - 2.0 * half * t / DUTY, 0.0, 0.0)
            } else {
                let s = (t - DUTY) / (1.0 - DUTY);
                let air = (s * PI).sin();
                (-half + 2.0 * half * smooth(0.0, 1.0, s), 30.0 * air, air)
            };
            let sole_at = sole + vec3(-side * 6.0 * go, up * go, ahead * go);
            // The knee under the feathers takes part of every step.
            let mut hip_at = spine[0].1 + spine[0].0 * (hip - rest[0]);
            // Bring the hidden knee over the planted foot at rest.
            hip_at.z += 0.55 * ahead * go + 17.0 * (1.0 - go) * (1.0 - self.peck);
            let (a, b) = (hip.distance(hock), hock.distance(sole));
            let to = sole_at - hip_at;
            let far = to.length();
            if far > 0.995 * (a + b) {
                hip_at += to * (1.0 - 0.995 * (a + b) / far);
            }
            let to = sole_at - hip_at;
            let far = to.length();
            let along = (a * a - b * b + far * far) / (2.0 * far);
            let off = (a * a - along * along).max(0.0).sqrt();
            let way = to / far;
            // The hock of a bird bends backwards.
            let back = (Vec3::NEG_Z + way * way.z).normalize_or(Vec3::NEG_Z);
            let hock_at = hip_at + way * along + back * off;
            let thigh = Quat::from_rotation_arc((hock - hip).normalize(), (hock_at - hip_at) / a);
            let shank = Quat::from_rotation_arc((sole - hock).normalize(), (sole_at - hock_at) / b);
            all.push((thigh, hip_at));
            all.push((shank, hock_at));
            all.push((Quat::from_rotation_x(0.9 * fold * go), sole_at));
        }
        Pose {
            joints: all
                .into_iter()
                .map(|(q, p)| (round * q, self.place(p)))
                .collect(),
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

fn tip(spine: &[(Quat, Vec3); 4], rest: &[Vec3; 10]) -> Vec3 {
    let end = beak(true, 0.5, 1.0);
    spine[1].1 + spine[1].0 * (end - rest[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn whole(body: &Body, joints: usize) {
        assert_eq!(joints, body.rest.len());
        for v in &body.vertices {
            assert!(v.pos.is_finite() && v.normal.is_finite() && v.colour.is_finite());
            assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3);
            assert!(v.bones.iter().all(|&b| usize::from(b) < joints));
        }
        let n = body.vertices.len() as u32;
        assert!(body.indices.iter().all(|&i| i < n));
    }

    fn size(body: &Body, axis: usize) -> f32 {
        let on = body.vertices.iter().map(|v| v.pos[axis]);
        on.clone().fold(f32::MIN, f32::max) - on.fold(f32::MAX, f32::min)
    }

    #[test]
    fn adult_bill_landmarks_and_cutting_edges() {
        let tip = beak(true, 0.5, 1.0);
        let at = |u| beak(true, u, 3.0 / 8.0);
        assert!((tip.distance(beak(true, 0.5, 0.125)) - 53.7).abs() < 0.2);
        assert!((tip.distance(at(0.5)) - 35.4).abs() < 0.2);
        assert!((at(0.5).y - beak(false, 0.5, 0.375).y - 17.7).abs() < 0.1);
        assert!((at(0.0).distance(at(1.0)) - 15.4).abs() < 0.2);
        for i in 0..=80 {
            let t = i as f32 / 80.0;
            let upper = beak(true, 0.0, t);
            let lower = beak(false, 0.0, t);
            assert!(upper.x >= lower.x && (upper.y - lower.y).abs() < 0.01);
        }
    }

    #[test]
    fn brow_shades_the_bill_side_and_leaves_the_pupil_clear() {
        for flying in [false, true] {
            let (at, n) = eye(&trunk(flying));
            let opening = |a| (eyelid(at, n, a, 0.0).0 - at).reject_from(n).length();
            assert!(opening(PI * 0.25) + 0.7 < opening(PI * 0.75));
            for i in 0..64 {
                let a = TAU * i as f32 / 64.0;
                assert!(opening(a) > OPEN * 0.56);
                assert!(eyelid(at, n, a, 1.0).0.is_finite());
            }
        }
    }

    #[test]
    fn alert_to_foraging_keeps_feet_and_leg_lengths() {
        let mut bird = Walk::new(Vec3::ZERO, 0.0, 0.0);
        let start = bird.pose().joints;
        assert!(start[1].1.y > 0.255);
        for i in 0..=40 {
            bird.peck = i as f32 / 40.0;
            let pose = bird.pose().joints;
            for k in [4, 7] {
                assert!(pose[k + 2].1.distance(start[k + 2].1) < 1e-6);
                for j in [k, k + 1] {
                    let old = start[j].1.distance(start[j + 1].1);
                    assert!((pose[j].1.distance(pose[j + 1].1) - old).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn it_flies_in_one_piece() {
        let body = grow();
        let centre = vec3(4.0, 25.0, -9.0);
        let mut bird = flight(centre + vec3(35.0, 0.0, 0.0), 0.0, 0.5);
        whole(&body, bird.pose().joints.len());
        let (span, long) = (size(&body, 0), size(&body, 2));
        assert!((0.80..1.02).contains(&span), "{span} m across");
        assert!((0.42..0.56).contains(&long), "{long} m long");
        for i in 0..60 * 200 {
            let was = bird.at;
            bird.step(1.0 / 60.0, centre, 35.0);
            assert!(bird.at.distance(was) < 0.3, "it jumped");
            if i > 60 * 30 {
                let far = (bird.at - centre).with_y(0.0).length() / 35.0;
                assert!((0.6..1.5).contains(&far), "{far} of its circle");
            }
        }
    }

    #[test]
    fn it_walks_without_sliding_and_gets_there() {
        let body = stand();
        let mut bird = Walk::new(Vec3::ZERO, 1.0, 0.0);
        whole(&body, bird.pose().joints.len());
        bird.goal = Some(vec3(0.0, 0.0, 3.0));
        let mut was: Option<[Vec3; 2]> = None;
        let mut slid = 0.0f32;
        for i in 0..60 * 12 {
            bird.step(1.0 / 60.0, |_| 0.0);
            let feet = [6, 9].map(|k| bird.pose().joints[k].1);
            for (k, foot) in feet.into_iter().enumerate() {
                assert!(foot.y > 0.0, "a foot in the ground");
                let Some(old) = was else { continue };
                // Straight on, a foot that is down stays where it is.
                if i > 90 && foot.y.max(old[k].y) < 0.0045 && bird.speed > 0.2 {
                    slid = slid.max(foot.distance(old[k]));
                }
            }
            was = Some(feet);
        }
        assert!(slid < 0.0025, "it slides {slid} m a frame");
        assert!(bird.goal.is_none() && bird.at.distance(vec3(0.0, 0.0, 3.0)) < 0.1);
    }

    #[test]
    fn it_picks_from_the_ground() {
        let mut bird = Walk::new(vec3(1.0, 2.0, 3.0), 0.4, 0.0);
        bird.pick(2);
        let (mut lowest, mut legs) = (f32::MAX, 0.0f32);
        for _ in 0..60 * 4 {
            bird.step(1.0 / 60.0, |_| 2.0);
            lowest = lowest.min(bird.bill().y - 2.0);
            let j = bird.pose().joints;
            legs = legs.max((j[4].1.distance(j[5].1) - HIP.distance(HOCK) * 0.001).abs());
        }
        assert!((-0.002..0.004).contains(&lowest), "{lowest} m over it");
        assert!(legs < 0.001 && !bird.picking());
    }
}
