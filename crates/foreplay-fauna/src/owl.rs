//! The great horned owl, in millimetres: the plan of its portrait on a branch.
//! It looks along +z, its left is +x, and the point between its eyes is the
//! middle of everything. The face, the ear tufts, the bars on breast, wing and
//! tail are measured from photographs in the public domain (iNaturalist, CC0),
//! the outer sizes from AVONET. Nothing of the pictures is in here but the
//! measures.
//!
//! The head is a body of its own, blunt in front: its feathers leave the eyes
//! and the root of the bill like rays, and it sits on the trunk without a neck
//! to be seen, so that it can turn right round.

use crate::coat::smooth;
use crate::flesh::Body;
use crate::gait::{Effort, Pose};
use crate::plumage::{Feather3, Loft, Slice, Vane, coat, coat_by};
use crate::shape::{luck, spots};
use crate::wing::{
    Arm, Clay, Flight, Held, Laid, Manner, RUDDER, SKULL, TRUNK, Wing, hinges, level,
};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use foreplay_motion::animal::air;
use std::f32::consts::{PI, TAU};

pub const DISC: u8 = 0;
pub const CROWN: u8 = 1;
pub const TUFT: u8 = 2;
pub const BELLY: u8 = 3;
pub const MANTLE: u8 = 4;
pub const COVERT: u8 = 5;
pub const QUILL: u8 = 6;
pub const TAIL: u8 = 7;
pub const LEG: u8 = 8;

pub const DARK: Vec3 = Vec3::new(0.026, 0.0185, 0.0140);
pub const BUFF: Vec3 = Vec3::new(0.40, 0.215, 0.085);
pub const RUST: Vec3 = Vec3::new(0.27, 0.115, 0.036);
pub const WHITE: Vec3 = Vec3::new(0.72, 0.68, 0.61);
pub const GREY: Vec3 = Vec3::new(0.215, 0.185, 0.155);

/// Middle of the left eye's opening, the size of the ball, and how much of it
/// the lids leave open.
pub const EYE: Vec3 = Vec3::new(26.6, 0.0, -16.5);
pub const BALL: f32 = 17.0;
pub const OPEN: f32 = 11.0;
/// Where the head turns.
pub const NECK: Vec3 = Vec3::new(0.0, -55.0, -66.0);

fn slice(y: f32, z: f32, up: f32, down: f32, wide: f32) -> Slice {
    Slice {
        at: vec3(0.0, y, z),
        up,
        down,
        wide,
    }
}

/// From the root of the bill back over the crown and down the nape.
#[must_use]
pub fn head(flying: bool) -> Loft {
    let mut line = vec![
        slice(-18.0, 1.0, 3.0, 3.0, 3.0),
        slice(-18.0, -2.0, 31.0, 7.0, 26.0),
        slice(-18.0, -8.0, 46.0, 16.0, 43.0),
        slice(-18.0, -18.0, 56.0, 24.0, 56.0),
        slice(-18.0, -36.0, 62.0, 31.0, 64.0),
        slice(-19.0, -58.0, 63.0, 37.0, 68.0),
        slice(-26.0, -76.0, 57.0, 46.0, 69.0),
        slice(-45.0, -84.0, 50.0, 46.0, 69.0),
        slice(-72.0, -86.0, 45.0, 44.0, 72.0),
        slice(-100.0, -88.0, 42.0, 42.0, 74.0),
    ];
    if flying {
        // Stretched out, the trunk straight behind it.
        line.truncate(5);
        line.extend([
            slice(-20.0, -58.0, 63.0, 40.0, 68.0),
            slice(-24.0, -80.0, 62.0, 46.0, 69.0),
            slice(-28.0, -105.0, 56.0, 50.0, 69.0),
            slice(-32.0, -135.0, 50.0, 50.0, 70.0),
        ]);
    }
    let mut l = Loft::new(&line, Vec3::Y);
    l.square = 0.90;
    for side in [1.0f32, -1.0] {
        let mut add = |x: f32, y: f32, z: f32, push: Vec3, wide: f32| {
            l.swell
                .push((vec3(side * x, y, z), push * vec3(side, 1.0, 1.0), wide));
        };
        // The eye lies in a dish under a brow that juts out.
        add(26.6, -1.0, -4.0, vec3(0.0, 0.0, -5.5), 13.0);
        add(12.0, 9.0, -2.0, vec3(0.0, 0.5, 5.5), 8.0);
        add(23.0, 17.0, -6.0, vec3(0.0, 1.0, 8.0), 9.0);
        add(35.0, 24.0, -14.0, vec3(0.0, 2.0, 8.0), 10.0);
        add(44.0, 32.0, -24.0, vec3(2.0, 4.0, 6.0), 12.0);
        // Cheek, and the cushion of bristles at the bill.
        add(47.0, -12.0, -14.0, vec3(1.5, 0.0, 4.0), 15.0);
        add(42.0, -42.0, -24.0, vec3(-3.0, 7.0, 0.0), 17.0);
        add(7.0, -44.0, -18.0, vec3(0.0, -5.0, 2.5), 16.0);
        add(10.0, -20.0, -4.0, vec3(0.0, 0.0, 5.0), 9.0);
    }
    l
}

/// From inside the head to the tip of the tail, upright on a branch.
#[must_use]
pub fn trunk(flying: bool) -> Loft {
    if flying {
        return Loft::new(
            &[
                slice(-22.0, -50.0, 38.0, 40.0, 50.0),
                slice(-26.0, -82.0, 52.0, 48.0, 64.0),
                slice(-30.0, -118.0, 58.0, 60.0, 78.0),
                slice(-36.0, -160.0, 60.0, 68.0, 86.0),
                slice(-40.0, -212.0, 56.0, 64.0, 82.0),
                slice(-43.0, -262.0, 46.0, 52.0, 70.0),
                slice(-45.0, -308.0, 34.0, 38.0, 54.0),
                slice(-46.0, -348.0, 22.0, 24.0, 40.0),
                slice(-47.0, -385.0, 14.0, 13.0, 34.0),
                slice(-49.0, -440.0, 8.0, 7.0, 36.0),
                slice(-52.0, -500.0, 5.0, 4.0, 44.0),
                slice(-56.0, -580.0, 3.0, 3.0, 48.0),
            ],
            Vec3::Y,
        );
    }
    Loft::new(
        &[
            slice(-22.0, -58.0, 40.0, 42.0, 50.0),
            slice(-50.0, -63.0, 57.0, 50.0, 64.0),
            slice(-80.0, -70.0, 64.0, 63.0, 79.0),
            slice(-120.0, -83.0, 65.0, 85.0, 101.4),
            slice(-170.0, -101.0, 73.0, 94.5, 109.0),
            slice(-220.0, -119.0, 71.0, 91.4, 105.7),
            slice(-270.0, -138.0, 61.0, 77.7, 93.7),
            slice(-315.0, -159.0, 46.0, 62.0, 80.0),
            slice(-352.0, -181.0, 30.0, 37.0, 57.0),
            slice(-386.0, -205.0, 17.0, 16.0, 35.0),
            slice(-430.0, -234.0, 9.0, 8.0, 34.0),
            slice(-480.0, -267.0, 5.0, 4.0, 40.0),
            slice(-530.0, -300.0, 3.0, 3.0, 42.0),
        ],
        Vec3::NEG_Z,
    )
}

/// The ear tuft, from under the crown to its tip; its back looks inwards.
#[must_use]
pub fn tuft(side: f32) -> Loft {
    let root = vec3(37.0, 21.0, -24.0);
    let ways = [
        (0.0, 12.5, 8.5),
        (12.0, 12.0, 7.5),
        (26.0, 9.5, 5.2),
        (40.0, 6.8, 3.4),
        (52.0, 3.5, 1.5),
    ];
    let line = ways.map(|(s, wide, thick)| {
        let p = root + vec3(0.66, 0.74, -0.14) * s + vec3(-0.0010, 0.0022, 0.0) * s * s;
        Slice {
            at: p * vec3(side, 1.0, 1.0),
            up: wide,
            down: wide,
            wide: thick,
        }
    });
    Loft::new(&line, vec3(-0.74 * side, 0.66, 0.15))
}

#[must_use]
pub fn vane(long: f32, half: f32, loose: f32) -> Vane {
    Vane {
        long,
        half: [half; 2],
        tip: 0.55,
        pitch: (0.30 + 0.005 * long).min(0.75),
        slant: 1.0,
        loose,
        shaft: 0.10 + 0.006 * long,
        down: 0.25,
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
        dome: 0.10,
        kind,
        seed,
    }
}

/// Which way to aim a feather so that it runs along `way` in space.
#[must_use]
pub fn aimed(body: &Loft, a: f32, r: f32, way: Vec3) -> f32 {
    let da = (body.at(a + 1.0, r) - body.at(a - 1.0, r)).normalize_or(Vec3::Z);
    let dr = (body.at(a, r + 0.02) - body.at(a, r - 0.02)).normalize_or(Vec3::X);
    way.dot(dr).atan2(way.dot(da))
}

/// Height of the brow over the eye, at `x` from the middle of the face.
#[must_use]
pub fn brow(x: f32) -> f32 {
    0.5 + 0.43 * (x.abs() - 5.0).max(-2.0)
}

/// How far out a place of the face is: 1 on the rim of the disc.
#[must_use]
pub fn disc(p: Vec3) -> f32 {
    vec2((p.x.abs() - 20.0).max(0.0) / 37.0, (p.y + 7.0) / 31.0).length()
}

/// Whether a place is on the face: under the brow and inside the rim.
#[must_use]
pub fn faces(p: Vec3) -> bool {
    p.z > -46.0 && p.y < brow(p.x) && disc(p) < 1.0
}

fn field(p: Vec3) -> Vec2 {
    let mut d = Vec2::ZERO;
    for (at, k) in [
        (vec2(EYE.x, EYE.y), 1.0),
        (vec2(-EYE.x, EYE.y), 1.0),
        (vec2(0.0, -4.0), 0.9),
    ] {
        let q = vec2(p.x, p.y) - at;
        d += q * k / q.length_squared().max(1.0);
    }
    d
}

/// Feathers leave the eyes and the root of the bill like rays.
fn rays(p: Vec3) -> Vec3 {
    field(p).normalize_or(Vec2::Y).extend(-0.1)
}

/// The coat of the head, the tufts aside.
#[must_use]
pub fn crown(l: &Loft) -> Vec<Feather3> {
    let mut all = coat_by(l, 31, [0.4, 118.0], 0.12, |a, r, own| {
        let p = l.at(a, r);
        let eye = vec2(p.x.abs() - EYE.x, p.y - EYE.y).length();
        // The bill comes out here.
        if (p.z > -40.0 && eye < 11.4)
            || (p.x.abs() < 4.5 && p.y < -9.0 && p.y > -30.0 && p.z > -9.0)
        {
            return None;
        }
        if faces(p) {
            let out = disc(p);
            let long = 7.0 + 8.0 * smooth(12.0, 30.0, eye) + 9.0 * smooth(-22.0, -34.0, p.y);
            let long = long * (1.0 - 0.45 * smooth(0.75, 1.0, out) * smooth(-34.0, -20.0, p.y));
            let mut f = vane(long, long * 0.20, 1.0);
            f.down = 0.0;
            f.pitch = 0.34;
            let mut one = plume(vec2(a, r), DISC, f, [0.6, 1.2 + 1.2 * out], 1);
            one.aim = aimed(l, a, r, rays(p));
            // Where two of the rays' beginnings pull alike they lie every way.
            let calm = smooth(0.045, 0.015, field(p).length());
            one.aim += 4.0 * calm * (luck(own as f32 * 0.017, 3.0) - 0.5);

            one.sunk = true;
            return Some(one);
        }
        let back = smooth(14.0, 90.0, a);
        let rim = p.z > -50.0 && disc(p) < 1.22 && p.y < 26.0;
        let long = if rim { 12.0 } else { 9.0 + 15.0 * back };
        let mut one = plume(
            vec2(a, r),
            CROWN,
            vane(long, long * 0.29, 0.8),
            [1.4 + if rim { 1.6 } else { 0.0 }, 1.0 + 0.05 * long],
            1,
        );
        one.sunk = true;
        if p.y > brow(p.x) - 1.0 && p.z > -40.0 {
            // From the bill up over the forehead.
            one.aim = aimed(l, a, r, vec3(p.x * 0.028, 1.0, -0.4));
        } else if p.y < 20.0 {
            // On the side they turn from straight back to straight down.
            let down = smooth(20.0, -30.0, p.y) * smooth(120.0, 60.0, a);
            one.aim = aimed(
                l,
                a,
                r,
                vec3(p.x.signum() * 0.4, -0.2 - 1.1 * down, -1.0 + 0.5 * down),
            );
        }
        Some(one)
    });
    all.retain(|f| f.vane.long > 1.0);
    all
}

/// The coat of one tuft.
#[must_use]
pub fn ear(l: &Loft, side: f32) -> Vec<Feather3> {
    coat(
        l,
        if side > 0.0 { 41 } else { 43 },
        [0.0, 41.0],
        |a, r, own| {
            // Shaggy: no two are as long, and each lies its own way.
            let odd = |k: f32| luck(own as f32 * 0.013, k);
            let long = (15.0 + 0.12 * a) * (0.75 + 0.8 * odd(4.0));
            let mut one = plume(
                vec2(a, r),
                TUFT,
                vane(long, 3.6, 0.9),
                [0.5, 0.9 + 1.6 * smooth(1.2, 0.4, r.abs())],
                1,
            );
            one.sunk = true;
            one.aim += 0.55 * (odd(6.0) - 0.5);
            Some(one)
        },
    )
}

/// The front of the shut wing, along the trunk.
pub const BEND: f32 = 62.0;

/// Upper and lower edge of the shut wing, `x` from its bend back.
#[must_use]
pub fn edges(x: f32) -> [f32; 2] {
    let t = x / 330.0;
    [
        0.42 + 0.20 * smooth(20.0, 0.0, x) - 0.12 * smooth(0.3, 0.8, t),
        1.25 + 0.72 * smooth(-12.0, 50.0, x).powf(0.6) - 0.78 * smooth(0.35, 1.0, t),
    ]
}

#[must_use]
pub fn covered(a: f32, r: f32) -> bool {
    let x = a - BEND;
    let [top, low] = edges(x);
    x > 24.0 && x < 320.0 && r.abs() > top + 0.34 && r.abs() < low - 0.24
}

/// The coat of the trunk with its shut wings and tail.
#[must_use]
pub fn dress(body: &Loft, flying: bool) -> Vec<Feather3> {
    let mut all = coat(body, 21, [12.0, 352.0], |a, r, _| {
        if !flying && covered(a, r) {
            return None;
        }
        let back = smooth(1.35, 1.0, r.abs());
        let along = smooth(20.0, 110.0, a);
        let long = 26.0 + 30.0 * along - 6.0 * back + 14.0 * smooth(290.0, 345.0, a);
        let kind = if back > 0.5 { MANTLE } else { BELLY };
        let f = vane(long, long * 0.245, 0.9 - 0.4 * back);
        let [top, _] = edges(a - BEND);
        let over = smooth(top + 0.26, top - 0.05, r.abs())
            * smooth(20.0, 60.0, a)
            * smooth(330.0, 290.0, a);
        // The breast folds up over the front of the wing.
        let bend = smooth(24.0, 56.0, a) * smooth(120.0, 90.0, a) * smooth(2.6, 2.0, r.abs());
        let lift = if flying { 0.0 } else { over.max(bend) };
        let mut one = plume(
            vec2(a, r),
            kind,
            f,
            [0.6 + 6.5 * lift, 2.0 + 0.055 * long],
            1,
        );
        one.sunk = true;
        // Parted a little down the middle of the breast.
        one.aim = r.signum() * -0.16 * smooth(2.2, 2.9, r.abs());
        Some(one)
    });
    for side in [1.0f32, -1.0] {
        for i in 0..6 {
            let k = i as f32;
            let half = 25.0 - 1.0 * k;
            let mut f = vane(212.0 - 3.0 * k - 1.6 * k * k, half, 0.25);
            f.half = if side > 0.0 {
                [half, half * 0.62]
            } else {
                [half * 0.62, half]
            };
            f.tip = 0.17;
            f.shaft = 1.3;
            f.slant = 1.25;
            let mut one = plume(
                vec2(352.0, side * (0.15 + 0.27 * k)),
                TAIL,
                f,
                [4.6 - 0.75 * k, 1.0],
                700 + i * 2 + u64::from(side > 0.0),
            );
            one.dome = 0.05;
            if flying {
                one.aim = side * 0.085 * k;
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
                [h, h * 0.55]
            } else {
                [h * 0.55, h]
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
        one.dome = 0.06;
        all.push(one);
    };
    for i in 0..10u64 {
        let t = i as f32 / 9.0;
        let mut f = vane(205.0 + 50.0 * t.powf(0.8), 21.0, 0.2);
        f.tip = 0.24;
        f.shaft = 1.5;
        f.slant = 1.35;
        add(
            92.0 - 4.0 * t,
            0.66 + 0.30 * t,
            0.30 + 0.55 * t,
            QUILL,
            f,
            [13.0 - 5.0 * t, 5.0],
            500 + i,
        );
    }
    for i in 0..13u64 {
        let t = i as f32 / 12.0;
        let mut f = vane(192.0 - 30.0 * t, 25.0, 0.22);
        f.tip = 0.26;
        f.shaft = 1.3;
        f.slant = 1.25;
        let q = 0.82 - 0.62 * t.powf(1.2);
        add(
            96.0 - 14.0 * t,
            q,
            q * 0.94,
            QUILL,
            f,
            [11.0 + 3.2 * t - 4.0 * smooth(0.75, 1.0, t), 4.0],
            520 + i,
        );
    }
    let (mut row, mut x) = (0u64, 146.0f32);
    while x > -10.0 {
        let t = smooth(-10.0, 146.0, x);
        let long = 24.0 + 52.0 * t.powf(1.25);
        let half = long * (0.27 - 0.05 * t);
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
                0.35 + 0.35 * (1.0 - t),
            );
            f.tip = 0.55;
            f.down = 0.08 * t;
            let h = (15.0 + 1.2 * (1.0 - t) + 0.5 * j(3) + 0.7 * (i % 2) as f32)
                * smooth(-20.0, 14.0, x).max(0.25)
                * (0.30 + 0.70 * smooth(0.0, 0.26, q))
                * (0.6 + 0.4 * smooth(1.0, 0.85, q));
            let q = q.min(0.985);
            add(
                x - 16.0 * (q - 0.35) + 0.16 * long * j(4),
                q,
                q * 0.985,
                COVERT,
                f,
                [h, 1.4 + 0.040 * long],
                seed,
            );
        }
        x -= (0.22 * long).max(5.0);
        row += 1;
    }
}

/// Colour of the face at a place in front of it.
#[must_use]
pub fn mask(p: Vec3) -> Vec3 {
    let x = p.x.abs();
    let eye = vec2(x - EYE.x, p.y);
    let far = eye.length();
    let wob = spots(vec2(p.x * 0.22, p.y * 0.22 + 5.0));
    // Warm cheeks, paler towards the lids.
    let mut c = RUST
        .lerp(BUFF * 1.05, 0.68 + 0.30 * wob)
        .lerp(GREY * 1.7, 0.42);
    c = c.lerp(GREY * 1.3, smooth(19.0, 13.0, far) * smooth(-9.0, 2.0, p.y));
    // White whiskers between eye and bill, dark at the root of the bill.
    let inner = smooth(29.0, 19.0, x + 0.45 * (p.y + 14.0)) * smooth(-33.0, -25.0, p.y + 0.15 * x);
    c = c.lerp(WHITE * (0.80 + 0.24 * wob), inner);
    c = c.lerp(DARK, 0.75 * smooth(6.5, 4.0, x) * smooth(-10.0, -4.0, p.y));
    // A black patch from the inner corner of the eye up to the tuft.
    let top = p.y - brow(x);
    c = c.lerp(
        DARK * 0.6,
        smooth(-9.0, -5.0, top) * smooth(9.0, 17.0, x) * smooth(-2.6, -4.0, top),
    );
    c = c.lerp(
        WHITE * 0.85,
        smooth(-3.4, -2.0, top) * smooth(42.0, 26.0, x),
    );
    // Bristles of the chin, and the black rim.
    let chin = smooth(-25.0, -31.0, p.y - 0.10 * x + 2.0 * wob);
    c = c.lerp(DARK.lerp(BUFF * 0.8, 0.60 + 0.45 * wob), chin * 0.45);
    // The rim is boldest at the side and is lost under the cheek.
    let rim = smooth(0.955, 0.99, disc(p) + 0.03 * wob)
        * smooth(24.0, 42.0, x)
        * smooth(-37.0, -22.0, p.y);
    c.lerp(DARK * 0.55, rim)
}

/// Fine wavy marks: how much of the pale is in a dark feather, `x` across and
/// `s` along in millimetres.
fn wavy(x: f32, s: f32, own: f32, fine: f32) -> f32 {
    let q = vec2(x * 0.55 / fine + own * 31.0, s * 1.25 / fine);
    let n = spots(q) + 0.55 * spots(q * 2.3 + 7.0);
    smooth(0.10, 0.45, n)
}

/// Colour of a feather `u` to its tip and `v` across it, `x` and `s` the same
/// in millimetres; `at` is where its root sits in
/// space, `run` how much longer the skin is there than the spine.
#[must_use]
pub fn tint(f: &Feather3, [u, v, x, s]: [f32; 4], at: Vec3, run: f32) -> Vec3 {
    let long = f.vane.long;
    let mixed = (f.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 44) as f32 * 1e-3;
    let (own, other) = (luck(mixed, 5.0), luck(mixed, 2.0));
    let light = 0.86 + 0.28 * own;
    let left = long - s;
    let wob = spots(vec2(x * 0.30 + own * 40.0, s * 0.10));
    let bar = |every: f32, thick: f32, soft: f32| {
        let t = (left + 0.05 * x.abs() + 1.3 * wob + every * 0.25 * other) / every;
        let d = (t - t.round()).abs() * every;
        smooth(thick * 0.5 + soft, thick * 0.5 - soft, d)
    };
    light
        * match f.kind {
            DISC => mask(at + rays(at) * s * 0.8) * (0.72 + 0.45 * u),
            CROWN => {
                if at.y < -40.0 + 3.0 * wob && at.z > -60.0 && at.x.abs() < 38.0 {
                    return WHITE.lerp(BUFF, 0.25 + 0.5 * other) * (0.45 + 0.35 * u);
                }
                let rim = disc(at);
                let front = at.z > -50.0;
                if front
                    && at.y < 24.0
                    && rim < 1.02
                    && at.x.abs() > 18.0
                    && at.y < brow(at.x) + 3.0
                {
                    return DARK * 0.5;
                }
                let side = smooth(40.0, 58.0, at.x.abs()) * smooth(30.0, 5.0, at.y);
                let pale = WHITE.lerp(BUFF, 0.25 + 0.55 * other) * (0.55 + 0.25 * side);
                let base = DARK.lerp(BUFF * 0.7, smooth(0.45, 0.0, u) * 0.8);
                let edge = smooth(11.5, 8.0, at.y + s - brow(at.x) + 1.5 * wob)
                    * smooth(40.0, 30.0, at.x.abs())
                    * f32::from(front);
                let marks = wavy(x, s, own, 1.0) * (0.75 + 0.20 * side);
                base.lerp(pale * 1.15, marks).lerp(WHITE * 0.9, edge * 0.85)
            }
            TUFT => {
                let r = f.root.y.abs();
                let inside = smooth(0.70, 0.30, r + 0.45 * (own - 0.5));
                let c = DARK * 0.55;
                let warm = smooth(0.35, 0.05, f.root.x / 50.0) * smooth(0.4, 0.8, other);
                c.lerp(BUFF * 0.9, 0.8 * warm).lerp(
                    GREY.lerp(BUFF, 0.35 + 0.5 * other) * 1.15,
                    0.85 * inside * smooth(36.0, 14.0, f.root.x),
                )
            }
            BELLY => {
                // As high as it would lie on one that sits upright.
                let at = at.with_y(-22.0 - 0.93 * f.root.x);

                let r = f.root.y.abs();
                let flank = smooth(2.75, 1.7, r + 0.25 * spots(vec2(f.root.x * 0.03, r * 3.0)));
                let ground = WHITE.lerp(BUFF, 0.10 + 0.62 * flank * (0.6 + 0.6 * other));
                let base = ground.lerp(GREY * 0.7, smooth(0.35, 0.10, u));
                // The white bib under the chin.
                let bib = smooth(
                    -60.0,
                    -52.0,
                    at.y - 0.85 * s - 0.10 * at.x.abs() - 9.0 * other,
                ) * smooth(44.0, 28.0, at.x.abs());
                let upper = smooth(-150.0, -90.0, at.y + 26.0 * (own - 0.5));
                let seam = smooth(24.0, 12.0, at.x.abs() + 10.0 * (other - 0.5));
                let blot = smooth(0.30, 0.55, u + 0.12 * wob)
                    * smooth(0.95, 0.6, v.abs())
                    * upper
                    * smooth(0.30, 0.42, own + 0.25 * flank)
                    * (1.0 - 0.8 * seam);
                // Bars run on from one feather to the next, in waves.
                let t = (f.root.x + s / run) / 8.6
                    + 0.55 * spots(vec2(at.x * 0.035, at.y * 0.02))
                    + 0.16 * wob
                    + 0.12 * (own - 0.5)
                    + 0.03 * x.abs();
                let thick = 0.20 + 0.05 * other;
                let bars = smooth(thick + 0.06, thick - 0.06, (t - t.round()).abs())
                    * (1.0 - 0.35 * upper);
                base.lerp(DARK * 1.25, bars * (1.0 - bib))
                    .lerp(DARK, blot * (1.0 - bib))
                    .lerp(WHITE * 1.08, bib)
            }
            LEG => (WHITE.lerp(BUFF, 0.35 + 0.2 * other) * 0.95).lerp(
                DARK * 2.0,
                0.75 * bar(9.0, 2.2, 0.5) * smooth(0.35, 0.55, own),
            ),
            MANTLE | COVERT | UPPER_COVERT => {
                let warm = smooth(0.62, 0.25, u) * (0.3 + 0.7 * other);
                let base = DARK
                    .lerp(BUFF * 0.75, 0.75 * warm)
                    .lerp(GREY * 0.55, 0.35 * own);
                // Dark down the middle, pale zigzags towards the edges.
                let mid = smooth(0.10, 0.45, v.abs() + 0.25 * smooth(0.75, 0.3, u));
                let zig = bar(4.4 + 1.2 * other, 1.5, 0.5).max(0.8 * wavy(x, s, own, 1.5));
                let pale = WHITE.lerp(BUFF, 0.20 + 0.35 * other) * 0.72;
                let c = base.lerp(pale, zig * mid * (0.45 + 0.35 * own));
                let spot = f32::from(f.kind == COVERT)
                    * smooth(0.90, 0.94, other)
                    * smooth(0.25, 0.45, v.abs())
                    * smooth(0.50, 0.62, u)
                    * smooth(0.98, 0.88, u);
                c.lerp(WHITE * 0.95, spot * 0.9)
            }
            LINING => (WHITE.lerp(BUFF, 0.25 + 0.35 * other) * 0.8)
                .lerp(DARK * 1.4, 0.85 * bar(9.5, 3.2, 0.6)),
            QUILL | HAND_QUILL | ARM_QUILL => {
                let pale = BUFF.lerp(GREY * 1.2, 0.62);
                let dust = wavy(x, s, own, 1.4);
                let ground = pale.lerp(DARK * 1.6, 0.55 * dust);
                ground
                    .lerp(DARK * 1.1, bar(27.0, 12.0, 1.2))
                    .lerp(DARK * 1.4, 0.4 * smooth(9.0, 3.0, left))
            }
            _ => {
                let ground = WHITE
                    .lerp(BUFF, 0.45)
                    .lerp(GREY * 0.8, 0.45 * wavy(x, s, own, 1.6));
                ground.lerp(DARK * 1.2, bar(24.0, 8.5, 1.0))
            }
        }
}

/// Feathers of the open wing.
pub const HAND_QUILL: u8 = 10;
pub const ARM_QUILL: u8 = 11;
pub const UPPER_COVERT: u8 = 12;
pub const LINING: u8 = 13;

const FRONT: &[[f32; 2]] = &[
    [-45.0, 40.0],
    [45.0, 8.0],
    [130.0, -12.0],
    [200.0, -26.0],
    [255.0, -36.0],
    [310.0, -26.0],
    [360.0, 2.0],
    [392.0, 34.0],
];
const THICK: &[[f32; 2]] = &[
    [-45.0, 26.0],
    [60.0, 22.0],
    [150.0, 15.0],
    [255.0, 9.0],
    [392.0, 3.0],
];
/// How far back the coverts reach.
const REACH: &[[f32; 2]] = &[
    [-45.0, 178.0],
    [110.0, 172.0],
    [255.0, 150.0],
    [340.0, 116.0],
    [392.0, 84.0],
];
const WRIST: f32 = 255.0;
/// Broad and round, large for its weight: made to be slow and silent.
pub static ARMS: Arm = Arm {
    shoulder: vec3(58.0, 2.0, -118.0),
    front: FRONT,
    thick: THICK,
    chord: 125.0,
    elbow: 128.0,
    wrist: WRIST,
    tips: 392.0,
    size: 0.46,
};

fn fan(x: f32) -> f32 {
    1.58 - 0.06 * smooth(0.0, 230.0, x) - 1.02 * smooth(235.0, 392.0, x)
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
        let mut f = vane(long, half[0], 0.22);
        f.half = half;
        f.tip = 0.26;
        f.shaft = 1.4;
        f.slant = 1.35;
        f.down = 0.02;
        f
    };
    let hand = [
        236.0, 246.0, 258.0, 272.0, 288.0, 304.0, 316.0, 318.0, 296.0, 246.0,
    ];
    for (i, long) in hand.into_iter().enumerate() {
        let (me, t) = (i as u64, i as f32 / 9.0);
        let half = 33.0 - 7.0 * t;
        let long = long * (1.0 + 0.03 * chance(me, 1.0));
        let x = WRIST - 4.0 + 134.0 * t;
        all.push(Laid {
            feather: lone(
                HAND_QUILL,
                stiff(long, [half, half * (0.70 - 0.24 * t)]),
                300 + me,
            ),
            root: vec2(x, level(FRONT, x) + 40.0 - 22.0 * t),
            quill: true,
            way: 1.46 - 1.10 * t.powf(0.95) + 0.03 * chance(me, 2.0),
            curve: 0.05 + 0.16 * t,
            high: [-1.6, -1.6 + 5.0 * t],
            tilt: 2.6,
            flex: 8.0 + 34.0 * t.powf(1.5),
            notch: 0.30 * smooth(0.55, 0.9, t),
        });
    }
    // Twelve of the arm and four of the back.
    for i in 0..16u64 {
        let k = i as f32;
        let x = WRIST - 20.0 - 17.6 * k;
        let long = 226.0 - 1.4 * k - 26.0 * smooth(11.0, 15.0, k);
        let long = long * (1.0 + 0.04 * chance(40 + i, 1.0));
        all.push(Laid {
            feather: lone(ARM_QUILL, stiff(long, [30.0, 19.0]), 340 + i),
            root: vec2(x, level(FRONT, x) + 62.0 + 0.8 * k),
            quill: true,
            way: 1.48 + 0.012 * k + 0.03 * chance(40 + i, 2.0),
            curve: 0.05,
            high: [0.0, 0.0],
            tilt: 2.4,
            flex: 4.0 + 4.0 * chance(40 + i, 3.0),
            notch: 0.0,
        });
    }
    // Rows of coverts: how long, and how far back each reaches.
    let rows: [(f32, f32); 8] = [
        (112.0, 1.0),
        (80.0, 0.78),
        (64.0, 0.61),
        (52.0, 0.47),
        (43.0, 0.35),
        (36.0, 0.25),
        (30.0, 0.165),
        (26.0, 0.095),
    ];
    for face in [1.0f32, -1.0] {
        for (row, (long, to)) in rows.into_iter().enumerate() {
            let k = row as f32;
            if few && face < 0.0 && row % 2 == 1 {
                continue;
            }
            let half = long * (0.175 + 0.014 * k) * if few { 1.35 } else { 1.0 };
            let gap = half * 1.02;
            for i in 0..(437.0 / gap) as usize {
                let me = 1000 * (row as u64 + 1) + i as u64 + u64::from(face > 0.0) * 40_000;
                let x = -45.0 + gap * (i as f32 + 0.5 * (row % 2) as f32 + 0.35 * chance(me, 1.0));
                let far = smooth(230.0, 392.0, x);
                let long = long * (1.0 - 0.28 * far) * (1.0 + 0.16 * chance(me, 2.0));
                let end = level(REACH, x) * to * (1.0 + 0.12 * chance(me, 7.0));
                let half = half * (1.0 - 0.2 * far) * (1.0 + 0.2 * chance(me, 8.0));
                let mut f = vane(long, half, 0.5);
                f.down = 0.08;
                let high = [0.9 + 0.70 * k, 1.7 + 0.75 * k].map(|h| h + 0.9 * chance(me, 3.0));
                let root = (end - long * fan(x).sin()).max(2.5);
                all.push(Laid {
                    feather: lone(if face < 0.0 { LINING } else { UPPER_COVERT }, f, me),
                    root: vec2(x, root * face),
                    quill: false,
                    way: fan(x) + 0.14 * chance(me, 4.0),
                    curve: 0.06,
                    high,
                    tilt: 0.7,
                    flex: 0.0,
                    notch: 0.0,
                });
            }
        }
    }
    all
}

fn only(b: u8) -> Held {
    ([b, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// The upper lids of one that sits: a bone of their own.
const LIDS: u8 = 3;

/// A skin and the feathers on it, painted as a game sees them: `paint` gives
/// the skin its colour, `dye` a feather, `held` the bones that carry what is so
/// far down the loft, and whether that is a feather of the tail.
pub(crate) fn coated(
    c: &mut Clay,
    l: &Loft,
    feathers: &[Feather3],
    [from, to]: [f32; 2],
    [across, rows]: [usize; 2],
    paint: impl Fn(Vec3, f32, f32) -> Option<Vec3>,
    dye: impl Fn(&Feather3, f32, Vec3, f32) -> Vec3,
    held: impl Fn(bool, f32) -> Held,
) {
    let spot = |k: usize| {
        let v = (k / (across + 1)) as f32 / rows as f32;
        (
            from + (to - from) * v * v.sqrt(),
            (k % (across + 1)) as f32 / across as f32 * TAU - PI,
        )
    };
    let grid: Vec<_> = (0..(across + 1) * (rows + 1))
        .map(|k| {
            let (a, r) = spot(k);
            let p = l.at(a, r);
            (p, paint(p, a, r).unwrap_or(Vec3::splat(0.02)))
        })
        .collect();
    let out = |k: usize| {
        let (a, r) = spot(k);
        l.out(a.max(1.6), r)
    };
    c.sheet(across, rows, &grid, out, [0.85, 0.0], |k| {
        held(false, spot(k).0)
    });
    feathered(c, l, feathers, dye, held);
}

/// Only the feathers of a coat.
pub(crate) fn feathered(
    c: &mut Clay,
    l: &Loft,
    feathers: &[Feather3],
    dye: impl Fn(&Feather3, f32, Vec3, f32) -> Vec3,
    held: impl Fn(bool, f32) -> Held,
) {
    for f in feathers {
        let out = l.out(f.root.x, f.root.y);
        let at = l.at(f.root.x, f.root.y);
        let long = f.vane.long;
        let run = l.stretch(f.root.x + 0.5 * long, f.root.y).x;
        let rows = match f.kind {
            QUILL | TAIL => (long / 7.0) as usize,
            _ => (long / 6.0).clamp(2.0, 8.0) as usize,
        };
        let mut grid = Vec::new();
        f.grid(l, 2, rows, |p, uv| grid.push((p, uv)));
        // Where the skin folds in on itself a feather would tear.
        let far = 3.0 * long / rows as f32 + 1.0;
        if (0..rows * 3).any(|k| grid[k].0.distance(grid[k + 3].0) > far) {
            continue;
        }
        let paint = |v: f32| dye(f, v, at, run);
        if f.kind == TAIL {
            for up in [1.0, -1.0] {
                c.feather(f, [0.55, 0.6], paint, &grid, out * up, |_| {
                    held(true, f.root.x)
                });
            }
        } else {
            c.feather(f, [0.75, 0.0], paint, &grid, out, |v| {
                held(false, f.root.x + 0.7 * v * long)
            });
        }
    }
}

/// Every feather that matters from afar: all the large ones, and of the small
/// ones a part, made larger.
pub(crate) fn thinned(all: Vec<Feather3>) -> Vec<Feather3> {
    all.into_iter()
        .filter_map(|mut f| {
            let mixed = (f.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 44) as f32 * 1e-3;
            let (keep, grow) = match f.kind {
                DISC => (0.36, 1.2),
                CROWN => (0.42, 1.3),
                TUFT => (0.8, 1.1),
                BELLY | MANTLE | LEG => (0.55, 1.25),
                _ => (1.0, 1.0),
            };
            f.vane.half = f.vane.half.map(|h| h * grow);
            f.vane.long *= 0.5 + 0.5 * grow;
            (luck(mixed, 9.0) < keep).then_some(f)
        })
        .collect()
}

fn stained(f: &Feather3, v: f32, at: Vec3, run: f32) -> Vec3 {
    tint(f, [v, 0.4, 0.2 * f.vane.half[0], v * f.vane.long], at, run)
}

fn crowned(_: bool, _: f32) -> Held {
    only(SKULL)
}

fn seated(tail: bool, _: f32) -> Held {
    only(if tail { RUDDER } else { TRUNK })
}

/// Head, eyes, bill and tufts.
fn face(c: &mut Clay, flying: bool) {
    let skull = head(flying);
    let paint = |p: Vec3, _: f32, _: f32| {
        Some(if faces(p) || (p.z > -30.0 && p.y < 0.0) {
            mask(p) * 0.8
        } else {
            DARK.lerp(GREY, 0.35 + 0.35 * spots(vec2(p.x + p.z, p.y) * 0.5))
        })
    };
    let coat = thinned(crown(&skull));
    coated(
        c,
        &skull,
        &coat,
        [0.0, 125.0],
        [120, 90],
        paint,
        stained,
        crowned,
    );
    for side in [1.0f32, -1.0] {
        let l = tuft(side);
        let dark = |_: Vec3, _: f32, _: f32| Some(DARK);
        coated(
            c,
            &l,
            &thinned(ear(&l, side)),
            [0.0, 50.0],
            [12, 10],
            dark,
            stained,
            crowned,
        );
        let at = EYE * vec3(side, 1.0, 1.0);
        let n = vec3(side * 0.13, 0.03, 1.0).normalize();
        let x = n.cross(Vec3::Y).normalize();
        let y = x.cross(n);
        c.eye(
            AnimalEye::Owl,
            SKULL,
            at,
            [n * BALL, Vec3::NEG_X * side],
            OPEN / BALL,
        );
        if !flying {
            // The upper lid waits under the brow and turns down over the eye.
            let lid = |k: usize| {
                let (u, v) = ((k % 13) as f32 / 12.0, (k / 13) as f32 / 8.0);
                let (a, b) = ((u - 0.5) * 2.2, 0.46 + 1.5 * v);
                let d = x * a.sin() + (n * b.cos() + y * b.sin()) * a.cos();
                (
                    at + d * (BALL + 0.7),
                    GREY.lerp(DARK, 0.7 * smooth(0.16, 0.0, v)),
                )
            };
            let grid: Vec<_> = (0..13 * 9).map(lid).collect();
            let out = |k: usize| (grid[k].0 - at) / BALL;
            c.sheet(12, 8, &grid, out, [0.6, 0.0], |_| only(LIDS));
        }
    }
    let l = Loft::new(&hook(), vec3(0.0, 1.0, 0.6));
    let spot = |k: usize| {
        (
            (k / 17) as f32 / 16.0 * l.long(),
            (k % 17) as f32 / 16.0 * TAU,
        )
    };
    let grid: Vec<_> = (0..17 * 17)
        .map(|k| {
            let (a, r) = spot(k);
            let v = a / l.long();
            (
                l.at(a, r),
                vec3(0.060, 0.065, 0.073) * (1.0 - 0.7 * smooth(0.7, 0.95, v)),
            )
        })
        .collect();
    let out = |k: usize| {
        let (a, r) = spot(k);
        l.out(a.min(l.long() - 1.0), r)
    };
    c.sheet(16, 16, &grid, out, [0.26, 0.0], |_| only(SKULL));
    // The lower half, shorter and blunt, all but hidden behind the hook.
    let l = Loft::new(&scoop(), vec3(0.0, 1.0, 0.6));
    let spot = |k: usize| ((k / 17) as f32 / 16.0 * l.long(), (k % 17) as f32 / 16.0 * TAU);
    let grid: Vec<_> = (0..17 * 17)
        .map(|k| {
            let (a, r) = spot(k);
            let inside = smooth(-0.2, 0.5, r.cos());
            (l.at(a, r), vec3(0.055, 0.060, 0.066).lerp(vec3(0.42, 0.115, 0.085), inside))
        })
        .collect();
    let out = |k: usize| l.out(spot(k).0.min(l.long() - 0.5), spot(k).1);
    let start = c.count();
    c.sheet(16, 16, &grid, out, [0.30, 0.0], |_| only(SKULL));
    c.bill(start, vec3(0.0, -12.0, -22.0));
}

/// The lower half of its bill.
#[must_use]
pub fn scoop() -> Vec<Slice> {
    vec![
        slice(-13.0, -12.0, 4.0, 5.0, 6.5),
        slice(-17.0, -4.0, 4.0, 5.0, 6.2),
        slice(-21.5, 1.5, 3.2, 4.0, 5.2),
        slice(-25.5, 4.5, 2.0, 2.6, 3.6),
        slice(-28.5, 5.5, 0.4, 0.4, 0.8),
    ]
}

/// The upper half of the hooked bill.
#[must_use]
pub fn hook() -> Vec<Slice> {
    vec![
        slice(-3.0, -8.0, 6.0, 8.0, 7.0),
        slice(-8.0, 0.0, 6.0, 9.0, 7.0),
        slice(-14.0, 5.5, 5.6, 9.0, 6.4),
        slice(-21.0, 9.0, 5.0, 7.5, 5.5),
        slice(-28.0, 10.0, 4.0, 5.0, 4.2),
        slice(-34.0, 8.6, 2.5, 2.6, 2.4),
        slice(-38.5, 6.0, 0.4, 0.4, 0.4),
    ]
}

/// The body of one that flies, in metres. Draw both sides.
#[must_use]
pub fn grow() -> Body {
    let mut c = Clay::default();
    face(&mut c, true);
    let body = trunk(true);
    let under =
        |_: Vec3, _: f32, r: f32| Some(GREY.lerp(WHITE, 0.3 * smooth(1.4, 2.0, r.abs())) * 0.7);
    let coat = thinned(dress(&body, true));
    coated(
        &mut c,
        &body,
        &coat,
        [0.0, 400.0],
        [48, 60],
        under,
        stained,
        seated,
    );
    for side in [1.0f32, -1.0] {
        spread(&mut c, side);
        // Feet drawn up under the tail.
        let hock = body.at(262.0, side * 2.7);
        let white = WHITE.lerp(BUFF, 0.4) * 0.9;
        c.tube(&[hock, hock + vec3(0.0, -7.0, -42.0)], |_| 11.0, white);
        for (turn, long) in [(-0.30, 40.0), (0.0, 48.0), (0.32, 40.0)] {
            let at = hock + vec3(0.0, -7.0, -40.0);
            let way = vec3(f32::sin(turn), 0.0, -f32::cos(turn)) * long;
            c.tube(
                &[at, at + way * 0.6 - Vec3::Y * 6.0, at + way - Vec3::Y * 2.0],
                |t| 8.0 - 2.0 * t,
                white,
            );
            c.tube(
                &[
                    at + way * 0.95 - Vec3::Y * 2.0,
                    at + way * 1.35 - Vec3::Y * 7.0,
                    at + way * 1.45 - Vec3::Y * 19.0,
                ],
                |t| 4.2 * (1.0 - t).powf(0.7) + 0.2,
                Vec3::splat(0.012),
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
        (-45.0 + 430.0 * v, u * 120.0 * (1.0 - 0.4 * v))
    };
    let grid: Vec<_> = (0..17 * 25)
        .map(|k| {
            let (x, s) = spot(k);
            (w.skin(x, s), if s < 0.0 { WHITE * 0.5 } else { GREY * 0.7 })
        })
        .collect();
    let out = |k: usize| {
        let (x, s) = spot(k);
        w.out(x, s)
    };
    c.sheet(16, 24, &grid, out, [0.8, 0.0], |k| w.held(spot(k).0));
    for laid in wing(side, true) {
        let x = laid.root.x;
        let mut f = laid.feather.clone();
        f.root = laid.root;
        let long = f.vane.long;
        let paint = |v: f32| {
            tint(
                &f,
                [v, 0.4, 0.2 * f.vane.half[0], v * long],
                Vec3::ZERO,
                1.0,
            )
        };
        if laid.quill {
            let grid = laid.grid(&w, 2, (long / 7.0) as usize);
            let held = |v: f32| {
                if f.kind == HAND_QUILL {
                    w.quill(x, v)
                } else {
                    w.held(x)
                }
            };
            c.feather(&f, [0.55, 0.6], paint, &grid, Vec3::Y, held);
            // Paler from below.
            let below = |v: f32| paint(v).lerp(WHITE * 0.6, 0.35);
            c.feather(&f, [0.6, 0.6], below, &grid, Vec3::NEG_Y, held);
        } else {
            let grid = laid.grid(&w, 2, (long / 8.0).clamp(3.0, 10.0) as usize);
            c.feather(&f, [0.7, 0.0], paint, &grid, w.out(x, laid.root.y), |_| {
                w.held(x)
            });
        }
    }
}

fn bones() -> Vec<Vec3> {
    let body = trunk(true);
    let mid = |a: f32| (body.at(a, 0.0) + body.at(a, PI)) * 0.5;
    hinges(&ARMS, [mid(130.0), vec3(0.0, -25.0, -72.0), mid(318.0)])
}

/// How it goes: slow, deep, silent beats, and long glides between them.
#[must_use]
pub fn flight(at: Vec3, yaw: f32, time: f32) -> Flight {
    let manner = Manner {
        speed: 9.5,
        way: &air::OWL,
        span: 1.36,
        tip: [0.177, 0.291],
        busy: true,
        waves: 4.4,
        bow: 0.10,
        gaze: 1.6,
    };
    Flight::new(manner, &bones(), at, yaw, time)
}

/// Where the soles of one that sits are, over the ground.
pub const SOLE: Vec3 = Vec3::new(0.0, -0.371, -0.112);

/// The body of one that sits, in metres: the point between its eyes is the
/// middle, its feet stand at [`SOLE`]. Draw both sides.
#[must_use]
pub fn sit() -> Body {
    let mut c = Clay::default();
    face(&mut c, false);
    let body = trunk(false);
    let under = |_: Vec3, _: f32, _: f32| Some(DARK * 1.3);
    let coat = thinned(dress(&body, false));
    coated(
        &mut c,
        &body,
        &coat,
        [0.0, 400.0],
        [48, 60],
        under,
        stained,
        seated,
    );
    let ground = [vec3(0.0, -392.0, -112.0), Vec3::X, Vec3::Z];
    for side in [1.0f32, -1.0] {
        let (lofts, claws) = foot(side, ground, 21.0);
        for (k, l) in lofts.iter().enumerate() {
            let white = |_: Vec3, _: f32, _: f32| Some(WHITE.lerp(BUFF, 0.4) * 0.7);
            let hairs = thinned(shaggy(l, k == 0, 60 + k as u64));
            coated(
                &mut c,
                l,
                &hairs,
                [0.0, l.long()],
                [12, 10],
                white,
                stained,
                seated,
            );
        }
        for way in claws {
            c.tube(
                &way,
                |t| 5.2 * (1.0 - t).powf(0.75) + 0.2,
                Vec3::splat(0.012),
            );
        }
    }
    c.done(&[
        vec3(0.0, -371.0, -112.0),
        NECK,
        vec3(0.0, -386.0, -205.0),
        EYE.with_x(0.0),
    ])
}

/// One foot on a branch at `bar` that runs along `run`, `fore` across it: the
/// shank and the toes, and the way of each claw.
#[must_use]
pub fn foot(side: f32, [bar, run, fore]: [Vec3; 3], thick: f32) -> (Vec<Loft>, Vec<Vec<Vec3>>) {
    let spot = bar + run * side * 31.0;
    let ball = |at: Vec3, s: f32| Slice {
        at,
        up: s,
        down: s,
        wide: s,
    };
    let sole = spot + Vec3::Y * (thick + 9.0);
    let hip = vec3(side * 42.0, -285.0, -118.0);
    let heel = sole + vec3(side * 3.0, 42.0, -16.0);
    let mut all = vec![Loft::new(
        &[
            ball(hip, 34.0),
            ball(hip.lerp(heel, 0.6), 25.0),
            ball(heel, 15.0),
            ball(sole.lerp(heel, 0.4), 11.5),
            ball(sole + fore * 2.0, 11.0),
        ],
        fore,
    )];
    let mut claws = Vec::new();
    for (x, ahead, long) in [
        (9.0, 1.0f32, 1.45),
        (-11.0, 1.0, 1.35),
        (13.0, -1.0, 1.25),
        (-9.0, -1.0, 1.0),
    ] {
        let on = |a: f32, r: f32, wide: f32| {
            let a = a * ahead;
            spot + run * (x * side * wide) + Vec3::Y * (a.cos() * r) + fore * (a.sin() * r)
        };
        let r = thick + 7.0;
        let line: Vec<Slice> = (0..=5)
            .map(|i| {
                let t = i as f32 / 5.0;
                ball(
                    on(t * long, r + 2.5 * (t * TAU).sin().abs(), 0.3 + 1.1 * t),
                    9.0 - 2.4 * t,
                )
            })
            .collect();
        all.push(Loft::new(&line, Vec3::Y));
        claws.push(
            (0..=8)
                .map(|i| {
                    let t = i as f32 / 8.0;
                    on(
                        long - 0.10 + t * 1.02,
                        r + 1.0 + 9.0 * (t * PI).sin() - 7.5 * t * t,
                        1.40 + 0.1 * t,
                    )
                })
                .collect(),
        );
    }
    (all, claws)
}

/// The feathers of a leg down to the claws.
#[must_use]
pub fn shaggy(l: &Loft, shank: bool, seed: u64) -> Vec<Feather3> {
    coat(l, seed, [1.0, l.long() - 3.0], |a, r, _| {
        let long = if shank {
            24.0 - 0.11 * a.min(110.0)
        } else {
            12.0
        };
        let mut one = plume(
            vec2(a, r),
            LEG,
            vane(long, long * 0.27, 1.0),
            [0.3, 1.0 + 0.05 * long],
            1,
        );
        one.sunk = true;
        Some(one)
    })
}

/// One that sits and watches: its head jerks round, much further than ours
/// can, and stays; it blinks, breathes, and dozes when nothing moves.
#[derive(Clone, Debug)]
pub struct Watch {
    /// Where its soles are, and which way its body looks.
    pub at: Vec3,
    pub yaw: f32,
    /// How sleepy it is, 0 wide awake to 1.
    pub drowsy: f32,
    /// What it looks at, or nothing.
    pub mark: Option<Vec3>,
    /// Its head: round to its left, down, and leant to its left.
    pub look: Vec3,
    want: Vec3,
    until: f32,
    lids: f32,
    time: f32,
    turns: u32,
}

/// How far round its head can go to either side: 270 degrees.
pub const ROUND: f32 = 1.5 * PI;

impl Watch {
    #[must_use]
    pub fn new(at: Vec3, yaw: f32, time: f32) -> Self {
        Self {
            at,
            yaw,
            drowsy: 0.0,
            mark: None,
            look: Vec3::ZERO,
            want: Vec3::ZERO,
            until: time,
            lids: 0.0,
            time,
            turns: 0,
        }
    }

    pub fn step(&mut self, dt: f32) {
        self.time += dt;
        let own = |k: f32| luck(self.turns as f32 * 0.071 + self.yaw, k);
        if let Some(mark) = self.mark {
            let eye = self.at - Quat::from_rotation_y(self.yaw) * SOLE;
            let to = Quat::from_rotation_y(-self.yaw) * (mark - eye);
            let round = to.x.atan2(to.z);
            let down = (-to.y).atan2(to.with_y(0.0).length());
            // It weighs how far a thing is by moving its head from side to side.
            let sway = 0.10 * (self.time * 1.7).sin().powi(3);
            self.want = vec3(round, down.clamp(-0.7, 0.9), sway);
        } else if self.time > self.until {
            let side = own(1.0) * 2.0 - 1.0;
            let far = if own(2.0) > 0.8 { 0.47 } else { 0.19 };
            self.want = vec3(side * ROUND * far, 0.30 * own(3.0) - 0.08, 0.0);
            if own(4.0) > 0.85 {
                self.want.z = 0.45 * side.signum();
            }
            self.until = self.time + 0.9 + 5.0 * own(5.0) * (1.0 + 3.0 * self.drowsy);
            self.turns += 1;
        }
        let quick = 9.0 * (1.0 - 0.75 * self.drowsy);
        let go = (self.want - self.look) * (1.0 - (-quick * dt).exp());
        // No faster than a real one.
        self.look += go.clamp(Vec3::splat(-9.0 * dt), Vec3::splat(9.0 * dt));
        // A blink now and then, and one with every long turn.
        let beat = (self.time * 0.23 + self.yaw).fract();
        let blink = smooth(0.0, 0.02, beat) * smooth(0.075, 0.045, beat);
        let doze = self.drowsy * (0.75 + 0.25 * (self.time * 0.4).sin());
        let shut = blink
            .max(doze)
            .max(0.6 * smooth(0.3, 1.0, go.x.abs() / (9.0 * dt.max(1e-4))));
        self.lids += (shut - self.lids) * (1.0 - (-22.0 * dt).exp());
    }

    /// How far its lids are shut, 0..1.
    #[must_use]
    pub fn lids(&self) -> f32 {
        self.lids
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let m = |p: Vec3| p * 0.001;
        let breath = (self.time * 2.6).sin();
        let trunk = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(0.006 * breath);
        let sole = SOLE;
        let hang = |up: Quat, start: Vec3, from: Vec3, to: Vec3| start + up * (to - from);
        let neck = hang(trunk, self.at, sole, m(NECK));
        let Vec3 { x, y, z } = self.look;
        let head =
            trunk * Quat::from_rotation_y(x) * Quat::from_rotation_z(-z) * Quat::from_rotation_x(y);
        let lid = Quat::from_rotation_x(1.15 * self.lids);
        let tail = Quat::from_rotation_x(0.02 * breath);
        Pose {
            joints: vec![
                (trunk, self.at),
                (head, neck),
                (
                    trunk * tail,
                    hang(trunk, self.at, sole, m(vec3(0.0, -386.0, -205.0))),
                ),
                (head * lid, hang(head, neck, m(NECK), m(EYE.with_x(0.0)))),
            ],
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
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
    fn it_flies_in_one_piece() {
        let body = grow();
        let centre = vec3(4.0, 25.0, -9.0);
        let mut bird = flight(centre + vec3(35.0, 0.0, 0.0), 0.0, 0.5);
        whole(&body, bird.pose().joints.len());
        let (span, long) = (size(&body, 0), size(&body, 2));
        assert!((1.05..1.45).contains(&span), "{span} m across");
        assert!((0.50..0.66).contains(&long), "{long} m long");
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
    fn it_sits_and_looks_round() {
        let body = sit();
        let mut bird = Watch::new(vec3(3.0, 8.0, 1.0), 0.7, 0.0);
        whole(&body, bird.pose().joints.len());
        let tall = size(&body, 1);
        assert!((0.50..0.68).contains(&tall), "{tall} m tall");
        let (mut widest, mut shut) = (0.0f32, 0.0f32);
        for _ in 0..60 * 120 {
            let was = bird.look;
            bird.step(1.0 / 60.0);
            assert!(bird.look.distance(was) < 0.3, "its head jumped");
            widest = widest.max(bird.look.x.abs());
            shut = shut.max(bird.lids());
        }
        assert!(widest > 1.6 && widest <= ROUND, "{widest} round");
        assert!(shut > 0.7, "it never blinked: {shut}");
        // It finds a mouse on the ground.
        bird.mark = Some(vec3(6.0, 0.0, 9.0));
        for _ in 0..180 {
            bird.step(1.0 / 60.0);
        }
        let (turn, start) = bird.pose().joints[1];
        let to = (vec3(6.0, 0.0, 9.0) - start).normalize();
        assert!((turn * Vec3::Z).dot(to) > 0.95, "it looks past it");
        bird.mark = None;
        bird.drowsy = 1.0;
        for _ in 0..300 {
            bird.step(1.0 / 60.0);
        }
        assert!(bird.lids() > 0.4, "it does not doze");
    }
}
