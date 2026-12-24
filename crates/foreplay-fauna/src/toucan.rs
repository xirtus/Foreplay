//! The keel-billed toucan, in millimetres: the plan of its portrait on a
//! branch and of the one that flies in a game. It looks along +z, its left is
//! +x. Outline and colours of the bill and the bib are measured from
//! photographs in the public domain (iNaturalist, CC0); the short, round wing
//! and how the bird holds itself in the air from photographs of toucans in
//! flight there, the outer sizes from AVONET. Nothing of the pictures is in
//! here but the measures.

use crate::coat::smooth;
use crate::flesh::Body;
use crate::plumage::{Feather3, Loft, Slice, Vane, coat};
use crate::shape::{luck, spots};
use crate::wing::{
    Arm, Clay, Flight, Held, Laid, Manner, RUDDER, SKULL, TRUNK, Wing, hinges, level,
};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

pub const DOWNY: u8 = 0;
pub const MANTLE: u8 = 1;
pub const COVERT: u8 = 2;
pub const QUILL: u8 = 3;
pub const TAIL: u8 = 4;
pub const THIGH: u8 = 5;

pub const BLACK: Vec3 = Vec3::new(0.0085, 0.0085, 0.0100);
pub const YELLOW: Vec3 = Vec3::new(0.76, 0.655, 0.065);
pub const RED: Vec3 = Vec3::new(0.42, 0.010, 0.008);

/// The photograph the head was measured on: dots to a millimetre, and where
/// the root of the bill lies in it.
pub const DOT: f32 = 4.2;
pub const ROOT: Vec2 = Vec2::new(505.0, 190.0);

pub fn dot(p: Vec3) -> Vec2 {
    vec2(ROOT.x + p.z * DOT, ROOT.y - p.y * DOT)
}

pub fn slice(y: f32, z: f32, up: f32, down: f32, wide: f32) -> Slice {
    Slice {
        at: vec3(0.0, y, z),
        up,
        down,
        wide,
    }
}

/// From the root of the bill to the tip of the tail.
pub fn trunk(flying: bool) -> Loft {
    let mut line = vec![
        slice(0.0, 1.0, 22.5, 24.0, 15.0),
        slice(0.0, -8.0, 25.0, 26.5, 18.0),
        slice(-0.5, -20.0, 26.0, 32.5, 21.0),
        slice(-4.0, -32.0, 26.0, 39.0, 23.5),
        slice(-15.0, -42.0, 25.0, 42.0, 26.5),
        slice(-36.0, -48.0, 25.0, 51.0, 32.0),
        slice(-64.0, -54.0, 28.0, 59.0, 39.0),
        slice(-94.0, -65.0, 33.0, 60.0, 44.5),
        slice(-122.0, -83.0, 35.0, 55.0, 46.0),
        slice(-148.0, -107.0, 33.0, 47.0, 43.0),
        slice(-170.0, -133.0, 28.0, 37.0, 36.0),
        slice(-189.0, -158.0, 20.0, 25.0, 28.0),
        slice(-206.0, -182.0, 12.0, 14.0, 20.0),
        slice(-228.0, -213.0, 7.0, 7.0, 19.0),
        slice(-280.0, -280.0, 4.0, 3.0, 23.0),
        slice(-330.0, -345.0, 2.5, 2.0, 25.0),
    ];
    if flying {
        // Stretched out from the neck back, each part as long as it was.
        let was: Vec<Vec3> = line.iter().map(|s| s.at).collect();
        let sink = [
            -2.0, -4.0, -5.0, -4.0, -2.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        ];
        for (i, y) in (3..line.len()).zip(sink) {
            let ahead = line[i - 1].at;
            line[i].at = vec3(0.0, y, ahead.z - was[i].distance(was[i - 1]));
            // The breast no longer hangs.
            line[i].down = line[i].down.min(47.0);
        }
    }
    Loft::new(&line, Vec3::Y)
}

/// Along a line of points, smoothly.
pub fn trail(line: &[[f32; 2]], t: f32) -> Vec2 {
    let n = line.len() as isize - 1;
    let x = (t * n as f32).clamp(0.0, n as f32 - 0.001);
    let (i, f) = (x as isize, x.fract());
    let get = |k: isize| Vec2::from(line[(i + k).clamp(0, n) as usize]);
    let [p, q, r, s] = [get(-1), get(0), get(1), get(2)];
    (q * 2.0
        + (r - p) * f
        + (p * 2.0 - q * 5.0 + r * 4.0 - s) * f * f
        + (q * 3.0 - p - r * 3.0 + s) * f * f * f)
        * 0.5
}

/// The ridge, the line of the mouth and the underside of the bill, in dots of
/// the photograph.
pub const RIDGE: [[f32; 2]; 10] = [
    [497.0, 97.0],
    [525.0, 86.0],
    [575.0, 75.0],
    [650.0, 68.5],
    [750.0, 75.0],
    [850.0, 100.0],
    [930.0, 137.0],
    [1000.0, 192.0],
    [1042.0, 254.0],
    [1062.0, 353.0],
];
pub const MOUTH: [[f32; 2]; 10] = [
    [497.0, 240.0],
    [525.0, 232.0],
    [580.0, 224.0],
    [650.0, 219.0],
    [735.0, 219.5],
    [815.0, 228.0],
    [885.0, 246.0],
    [950.0, 277.0],
    [1005.0, 309.0],
    [1060.0, 352.0],
];
pub const UNDER: [[f32; 2]; 10] = [
    [497.0, 292.0],
    [525.0, 299.0],
    [580.0, 307.0],
    [650.0, 312.5],
    [735.0, 314.0],
    [815.0, 312.5],
    [885.0, 314.0],
    [950.0, 320.5],
    [1005.0, 333.0],
    [1058.0, 354.0],
];

/// The skin of one half of the bill: `v` from root to tip, `u` from the mouth
/// on its left over its edge to the mouth on its right.
#[must_use]
pub fn beak(upper: bool, u: f32, v: f32) -> Vec3 {
    let edge = if upper { &RIDGE } else { &UNDER };
    let h = 1.0 - (2.0 * u - 1.0).abs();
    let side = if u < 0.5 { 1.0 } else { -1.0 };
    let (s, c) = (h * PI * 0.5).sin_cos();
    // Slab sides, a rounded keel.
    let (up, out) = (s.max(0.0).powf(0.86), c.max(0.0).powf(0.72));
    let (m, e) = (trail(&MOUTH, v), trail(edge, v));
    let mut q = m.lerp(e, up);
    let far = ((q.x - 497.0) / 566.0).clamp(0.0, 1.0);
    let mut half = 16.6 * (1.0 - far.powf(2.3)).max(0.0).powf(0.75) + 0.35;
    half *= 1.0 - 0.05 * (1.0 - up).powi(3);
    if !upper {
        half *= 0.955 - 0.05 * up;
        q.y -= 5.0 * (1.0 - up).powi(6);
    } else {
        // The cutting edge is notched like a saw.
        let saw = (q.x * 0.115 + 0.8 * spots(vec2(q.x * 0.02, 1.0))).fract();
        q.y -=
            2.8 * saw * (1.0 - up).powi(8) * smooth(560.0, 680.0, q.x) * smooth(985.0, 900.0, q.x);
    }
    // The black collar stands up a little.
    let collar = smooth(513.0, 508.0, q.x);
    half += 0.45 * collar;
    vec3(
        side * half * out,
        (ROOT.y - q.y) / DOT,
        (q.x - ROOT.x) / DOT,
    )
}

/// Paint of the bill at a dot of the photograph.
pub fn horn(q: Vec2, upper: bool, h: f32) -> Vec3 {
    let (x, y) = (q.x, q.y);
    let mouth = level(&MOUTH, x);
    let wob = spots(vec2(x * 0.045, y * 0.09)) + 0.5 * spots(vec2(x * 0.13, y * 0.2));
    let streak = spots(vec2(x * 0.012, y * 0.55)) + 0.6 * spots(vec2(x * 0.03 + 5.0, y * 1.6));
    let lime = vec3(0.265, 0.520, 0.030) * (1.0 + 0.10 * streak + 0.09 * wob);
    let wine = vec3(0.130, 0.009, 0.017)
        .lerp(vec3(0.215, 0.060, 0.100), smooth(0.35, 0.9, h) * 0.45)
        * (1.0 + 0.22 * streak);
    let tip = 872.0
        + 0.24 * (y - 140.0)
        + 3.5 * spots(vec2(y * 0.035, 3.0))
        + 2.5 * spots(vec2(x * 0.05, y * 0.35));
    let mut c;
    if upper {
        c = lime.lerp(vec3(0.60, 0.74, 0.090), smooth(0.55, 1.0, h) * 0.85);
        c = c.lerp(
            vec3(0.30, 0.66, 0.40),
            smooth(560.0, 515.0, x) * smooth(195.0, 228.0, y) * 0.8,
        );
        let flash = level(
            &[
                [540.0, 196.0],
                [549.0, 170.0],
                [572.0, 157.0],
                [620.0, 151.0],
                [700.0, 164.0],
                [780.0, 194.0],
                [885.0, 242.0],
            ],
            x,
        );
        let on = smooth(-6.0, 5.0, y - flash + 2.0 * wob)
            * smooth(
                -3.0,
                -10.0,
                y - mouth + 1.5 * wob + 16.0 * smooth(572.0, 540.0, x).powi(2),
            )
            * smooth(539.0, 550.0, x + 2.0 * wob);
        let orange =
            vec3(0.86, 0.150, 0.004).lerp(vec3(0.78, 0.070, 0.004), smooth(560.0, 860.0, x));
        c = c.lerp(orange * (1.0 + 0.07 * streak), on);
        for (i, at) in [735.0, 778.0, 817.0, 853.0].into_iter().enumerate() {
            let up = mouth - y;
            let long = 34.0 + 5.0 * i as f32;
            let w = 5.5 * (1.0 - up / long).max(0.0).sqrt() + 1.0;
            let d = (x - at + 0.16 * up + 2.0 * wob).abs();
            c = c.lerp(
                vec3(0.050, 0.055, 0.012),
                0.62 * smooth(w + 3.0, w - 2.0, d)
                    * smooth(long, 0.7 * long, up)
                    * smooth(0.0, 4.0, up),
            );
        }
        c = c.lerp(
            vec3(0.42, 0.030, 0.008),
            smooth(6.0, 1.5, mouth - y) * smooth(600.0, 660.0, x),
        );
    } else {
        let blue = vec3(0.075, 0.400, 0.610) * (1.0 + 0.10 * streak);
        let g = ((x - 622.0) / 134.0).powi(2) + ((y - 270.0) / 43.0).powi(2) + 0.10 * wob;
        c = blue.lerp(lime * vec3(0.85, 0.92, 1.0), smooth(1.35, 0.35, g));
        for (i, at) in [630.0, 655.0, 683.0, 722.0, 765.0, 795.0, 826.0, 870.0]
            .into_iter()
            .enumerate()
        {
            let down = y - mouth;
            let long = 14.0 + 3.6 * i as f32;
            let w = (2.5 + 1.0 * i as f32) * (1.0 - down / long).max(0.0);
            let d = (x - at - 0.10 * down + 1.5 * wob).abs();
            c = c.lerp(
                vec3(0.012, 0.060, 0.075),
                0.80 * smooth(w + 2.5, w - 1.0, d) * smooth(long, 0.8 * long, down),
            );
        }
        let rim = 5.0 * smooth(640.0, 530.0, x);
        c = c.lerp(
            Vec3::splat(0.012),
            smooth(-1.0, 1.0, y - level(&UNDER, x) + rim) * smooth(640.0, 610.0, x),
        );
    }
    c = c.lerp(wine, smooth(-9.0, 10.0, x - tip));
    // Black collar round the root.
    c.lerp(Vec3::splat(0.011), smooth(512.5, 510.0, x + 0.6 * wob))
}

/// How deep inside the yellow bib, in millimetres or so.
pub fn bib(a: f32, r: f32) -> f32 {
    let r = r.abs();
    // Behind the eye it starts high, then runs down the side of the neck.
    let from = level(
        &[
            [0.0, 0.62],
            [10.0, 0.80],
            [30.0, 1.12],
            [52.0, 1.30],
            [90.0, 1.32],
            [140.0, 1.36],
        ],
        a,
    );
    let (top, end) = (92.0, 138.0);
    let t = ((a - top) / (end - top)).clamp(0.0, 1.0);
    let from = PI - (PI - from) * (1.0 - t * t).sqrt();
    let d = (r - from) * 38.0;
    d.min((end - a) * 1.2)
}

/// Colour of the plumage at a place.
pub fn dye(a: f32, r: f32, kind: u8) -> Vec3 {
    if kind == THIGH || kind == QUILL || kind == TAIL || kind == COVERT {
        return BLACK;
    }
    let r = r.abs();
    let own = 1.6 * spots(vec2(a * 0.35, r * 9.0));
    let d = bib(a, r) + own;
    let nape = smooth(28.0, 50.0, a) * smooth(110.0, 70.0, a);
    let mut c = BLACK.lerp(vec3(0.030, 0.0065, 0.0060), nape);
    c = c.lerp(
        Vec3::splat(0.74),
        smooth(236.0, 242.0, a + own) * smooth(1.35, 1.15, r),
    );
    c = c.lerp(RED, smooth(244.0, 250.0, a + own) * smooth(2.0, 2.2, r));
    // Red only along the lower edge.
    let edge = smooth(-8.5, -6.0, d) * smooth(92.0, 112.0, a) * smooth(0.95, 1.25, r);
    c = c.lerp(RED, edge);
    let green = smooth(38.0, 6.0, a) * 0.55;
    c.lerp(
        YELLOW.lerp(vec3(0.46, 0.64, 0.030), green),
        smooth(-1.0, 1.0, d),
    )
}

pub fn vane(long: f32, half: f32, loose: f32) -> Vane {
    Vane {
        long,
        half: [half; 2],
        tip: 0.6,
        pitch: (0.24 + 0.006 * long).min(0.50),
        slant: 1.0,
        loose,
        shaft: 0.09 + 0.005 * long,
        down: 0.2,
    }
}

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

pub const BEND: f32 = 84.0;

/// Upper and lower edge of the shut wing, `x` from its bend back.
pub fn edges(x: f32) -> [f32; 2] {
    let t = x / 168.0;
    [
        0.26 + 0.20 * smooth(12.0, 0.0, x) + 0.26 * smooth(0.5, 0.95, t),
        1.10 + 0.86 * smooth(-6.0, 24.0, x).powf(0.6) - 0.40 * smooth(0.40, 1.0, t),
    ]
}

pub fn covered(a: f32, r: f32) -> bool {
    let x = a - BEND;
    let [top, low] = edges(x);
    x > 10.0 && x < 128.0 && r.abs() > top + 0.32 && r.abs() < low - 0.22
}

pub fn dress(body: &Loft, eye: Vec3, flying: bool) -> Vec<Feather3> {
    let mut all = coat(body, 21, [-1.0, 268.0], |a, r, _| {
        let from = eyed(body, a, r, eye);
        if (a < 40.0 && from < 10.6 + 0.9 * spots(vec2(a, r * 20.0))) || (!flying && covered(a, r))
        {
            return None;
        }
        let back = smooth(1.5, 1.1, r.abs());
        let body_ = smooth(60.0, 100.0, a);
        let long = 5.0
            + 4.0 * smooth(0.0, 45.0, a)
            + 5.0 * body_
            + 3.0 * body_ * back
            + 14.0 * smooth(225.0, 262.0, a);
        let shiny = back * body_ * smooth(238.0, 230.0, a);
        let kind = if shiny > 0.5 { MANTLE } else { DOWNY };
        let mut f = vane(long * 1.2, long * (0.27 + 0.05 * body_), 0.9 - 0.4 * shiny);
        f.pitch *= 0.8;
        let [top, _] = edges(a - BEND);
        let over = smooth(top + 0.30, top - 0.05, r.abs())
            * smooth(64.0, 84.0, a)
            * smooth(170.0, 145.0, a);
        // The breast folds up over the front of the wing.
        let bend = smooth(66.0, 82.0, a) * smooth(108.0, 94.0, a) * smooth(2.4, 1.9, r.abs());
        let lift = over.max(bend * smooth(2.0, -2.0, bib(a, r)));
        let lift = if flying { 0.0 } else { lift };
        f.down *= 1.0 - 0.8 * lift;
        let mut one = plume(
            vec2(a, r),
            kind,
            f,
            [0.15 + 3.0 * lift, 0.5 + 0.05 * long],
            1,
        );
        one.sunk = true;
        // Away round the eye.
        let up = if r.abs() < 1.2 { -1.0 } else { 1.0 };
        one.aim = r.signum() * up * 0.5 * smooth(18.0, 10.0, from) * smooth(45.0, 30.0, a);
        Some(one)
    });
    for side in [1.0f32, -1.0] {
        for i in 0..5 {
            let k = i as f32;
            let half = 13.0 - 0.5 * k;
            let mut f = vane(152.0 - 5.0 * k - 1.5 * k * k, half, 0.15);
            f.half = if side > 0.0 {
                [half, half * 0.7]
            } else {
                [half * 0.7, half]
            };
            f.tip = 0.24;
            f.shaft = 0.8;
            f.slant = 1.3;
            let mut one = plume(
                vec2(254.0, side * (0.15 + 0.30 * k)),
                TAIL,
                f,
                [2.4 - 0.42 * k, 0.6],
                700 + i * 2 + u64::from(side > 0.0),
            );
            one.dome = 0.05;
            if flying {
                one.aim = side * 0.022 * k;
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
                [h, h * 0.62]
            } else {
                [h * 0.62, h]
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
    for i in 0..10u64 {
        let t = i as f32 / 9.0;
        let mut f = vane(92.0 + 26.0 * t.powf(0.8), 9.5, 0.12);
        f.tip = 0.32;
        f.shaft = 0.75;
        f.slant = 1.4;
        add(
            42.0 - 2.0 * t,
            0.70 + 0.28 * t,
            0.32 + 0.52 * t,
            QUILL,
            f,
            [3.3 - 2.7 * t, 1.0],
            500 + i,
        );
    }
    for i in 0..12u64 {
        let t = i as f32 / 11.0;
        let mut f = vane(88.0 - 20.0 * t, 11.5, 0.14);
        f.tip = 0.36;
        f.shaft = 0.65;
        f.slant = 1.3;
        let q = 0.84 - 0.62 * t.powf(1.3);
        add(
            45.0 - 8.0 * t,
            q,
            q * 0.94,
            QUILL,
            f,
            [3.6 + 1.6 * t - 2.4 * smooth(0.7, 1.0, t), 1.2],
            520 + i,
        );
    }
    let (mut row, mut x) = (0u64, 54.0f32);
    while x > -6.0 {
        let t = smooth(-6.0, 54.0, x);
        let long = 10.0 + 30.0 * t.powf(1.25);
        let half = long * (0.29 - 0.08 * t);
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
                0.25 + 0.35 * (1.0 - t),
            );
            f.tip = 0.62;
            f.down = 0.08 * t;
            let h = (5.4 + 0.6 * (1.0 - t) + 0.25 * j(3) + 0.35 * (i % 2) as f32)
                * smooth(-10.0, 6.0, x).max(0.25)
                * (0.30 + 0.70 * smooth(0.0, 0.26, q))
                * (0.6 + 0.4 * smooth(1.0, 0.85, q));
            let q = q.min(0.985);
            add(
                x - 7.0 * (q - 0.35) + 0.16 * long * j(4),
                q,
                q * 0.985,
                COVERT,
                f,
                [h, 0.7 + 0.035 * long],
                seed,
            );
        }
        x -= (0.22 * long).max(2.4);
        row += 1;
    }
}

/// Distance from the middle of the eye, seen from the side.
pub fn eyed(body: &Loft, a: f32, r: f32, eye: Vec3) -> f32 {
    let p = body.at(a, r);
    vec2(p.y - eye.y, p.z - eye.z).length()
}

pub const BALL: f32 = 7.2;

/// Where the eye is, along the trunk and round it.
#[must_use]
pub fn eye_spot(body: &Loft) -> Vec2 {
    let want = vec2((ROOT.y - 181.0) / DOT, (450.0 - ROOT.x) / DOT);
    let mut spot = vec2(15.0, 1.4);
    let mut best = f32::MAX;
    for i in 0..200 {
        for j in 0..200 {
            let q = vec2(4.0 + i as f32 * 0.15, 0.7 + j as f32 * 0.008);
            let p = body.at(q.x, q.y);
            let d = vec2(p.y, p.z).distance(want);
            if d < best {
                (best, spot) = (d, q);
            }
        }
    }
    spot
}

/// Feathers of the open wing.
pub const HAND_QUILL: u8 = 10;
pub const ARM_QUILL: u8 = 11;
pub const UPPER_COVERT: u8 = 12;
pub const LINING: u8 = 13;

const FRONT: &[[f32; 2]] = &[
    [-16.0, 18.0],
    [18.0, 4.0],
    [52.0, -4.0],
    [78.0, -7.0],
    [100.0, -11.0],
    [122.0, -7.0],
    [140.0, 4.0],
    [152.0, 15.0],
];
const THICK: &[[f32; 2]] = &[
    [-16.0, 10.0],
    [24.0, 9.0],
    [60.0, 6.0],
    [100.0, 3.8],
    [152.0, 1.2],
];
/// How far back the coverts reach.
const REACH: &[[f32; 2]] = &[
    [-16.0, 98.0],
    [40.0, 94.0],
    [100.0, 74.0],
    [135.0, 54.0],
    [152.0, 38.0],
];
const WRIST: f32 = 100.0;
/// Short and round: made to turn between branches, not to go far.
pub static ARMS: Arm = Arm {
    shoulder: vec3(31.0, 12.0, -98.0),
    front: FRONT,
    thick: THICK,
    chord: 50.0,
    elbow: 50.0,
    wrist: WRIST,
    tips: 154.0,
    size: 0.21,
};

fn fan(x: f32) -> f32 {
    1.58 - 0.06 * smooth(0.0, 90.0, x) - 1.00 * smooth(90.0, 154.0, x)
}

/// The feathers of an open wing.
#[must_use]
pub fn wing(side: f32) -> Vec<Laid> {
    let mut all = Vec::new();
    let own = if side > 0.0 { 0 } else { 1 << 20 };
    let chance = |a: u64, k: f32| luck((a + own / 1000) as f32 * 0.0137, k) - 0.5;
    let lone =
        |kind: u8, vane: Vane, seed: u64| plume(Vec2::ZERO, kind, vane, [0.0; 2], seed + own);
    let stiff = |long: f32, half: [f32; 2]| {
        let mut f = vane(long, half[0], 0.12);
        f.half = half;
        f.tip = 0.34;
        f.shaft = 0.75;
        f.slant = 1.4;
        f.down = 0.02;
        f
    };
    // Ten of the hand: the longest are in the middle, the first is short.
    let hand = [
        122.0, 126.0, 131.0, 137.0, 142.0, 144.0, 140.0, 129.0, 110.0, 80.0,
    ];
    for (i, long) in hand.into_iter().enumerate() {
        let (me, t) = (i as u64, i as f32 / 9.0);
        let half = 13.5 - 3.2 * t;
        let long = long * (1.0 + 0.03 * chance(me, 1.0));
        let x = WRIST - 2.0 + 52.0 * t;
        all.push(Laid {
            feather: lone(
                HAND_QUILL,
                stiff(long, [half, half * (0.72 - 0.26 * t)]),
                300 + me,
            ),
            root: vec2(x, level(FRONT, x) + 16.0 - 9.0 * t),
            quill: true,
            way: 1.46 - 1.08 * t.powf(0.95) + 0.03 * chance(me, 2.0),
            curve: 0.05 + 0.14 * t,
            high: [-0.7, -0.7 + 2.2 * t],
            tilt: 1.2,
            flex: 4.0 + 17.0 * t.powf(1.5),
            notch: 0.38 * smooth(0.15, 0.5, t),
        });
    }
    // Eleven of the arm and three of the back.
    for i in 0..14u64 {
        let k = i as f32;
        let x = WRIST - 9.0 - 7.9 * k;
        let long = 122.0 - 0.6 * k - 18.0 * smooth(9.0, 13.0, k);
        let long = long * (1.0 + 0.04 * chance(40 + i, 1.0));
        all.push(Laid {
            feather: lone(ARM_QUILL, stiff(long, [13.0, 8.0]), 340 + i),
            root: vec2(x, level(FRONT, x) + 25.0 + 0.4 * k),
            quill: true,
            way: 1.48 + 0.014 * k + 0.03 * chance(40 + i, 2.0),
            curve: 0.05,
            high: [0.0, 0.0],
            tilt: 1.1,
            flex: 2.0 + 2.0 * chance(40 + i, 3.0),
            notch: 0.0,
        });
    }
    // Rows of coverts: how long, and how far back each reaches.
    let rows: [(f32, f32); 8] = [
        (52.0, 1.0),
        (36.0, 0.78),
        (28.0, 0.61),
        (22.5, 0.47),
        (18.0, 0.35),
        (15.0, 0.25),
        (12.5, 0.165),
        (10.5, 0.095),
    ];
    for face in [1.0f32, -1.0] {
        for (row, (long, to)) in rows.into_iter().enumerate() {
            let k = row as f32;
            let half = long * (0.165 + 0.014 * k);
            let gap = half * 1.02;
            for i in 0..(170.0 / gap) as usize {
                let me = 1000 * (row as u64 + 1) + i as u64 + u64::from(face > 0.0) * 40_000;
                let x = -18.0 + gap * (i as f32 + 0.5 * (row % 2) as f32 + 0.35 * chance(me, 1.0));
                let far = smooth(90.0, 152.0, x);
                let long = long * (1.0 - 0.28 * far) * (1.0 + 0.16 * chance(me, 2.0));
                let end = level(REACH, x) * to * (1.0 + 0.12 * chance(me, 7.0));
                let half = half * (1.0 - 0.2 * far) * (1.0 + 0.2 * chance(me, 8.0));
                let mut f = vane(long, half, 0.45);
                f.down = 0.08;
                let high = [0.4 + 0.30 * k, 0.7 + 0.32 * k].map(|h| h + 0.4 * chance(me, 3.0));
                let root = (end - long * fan(x).sin()).max(1.2);
                all.push(Laid {
                    feather: lone(if face < 0.0 { LINING } else { UPPER_COVERT }, f, me),
                    root: vec2(x, root * face),
                    quill: false,
                    way: fan(x) + 0.14 * chance(me, 4.0),
                    curve: 0.06,
                    high,
                    tilt: 0.3,
                    flex: 0.0,
                    notch: 0.0,
                });
            }
        }
    }
    all
}

/// Colour of a feather of the open wing or of the tail: black above, below a
/// dull grey that pales towards the root of the hind edge. `u` to its tip, `v`
/// across it with the front edge at 1.
#[must_use]
pub fn tint(f: &Feather3, u: f32, v: f32, below: bool) -> Vec3 {
    let own = 0.85 + 0.30 * luck(f.seed as f32 * 0.37 % 97.0, 5.0);
    let grey = vec3(0.026, 0.025, 0.026);
    own * match f.kind {
        HAND_QUILL | ARM_QUILL if below => grey.lerp(
            vec3(0.105, 0.100, 0.098),
            smooth(0.62, 0.15, u) * smooth(0.25, -0.7, v),
        ),
        TAIL if below => grey * 0.75,
        LINING => vec3(0.016, 0.0155, 0.016),
        // A breath of blue and green in the black.
        _ => BLACK + vec3(0.0005, 0.0035, 0.0040),
    }
}

/// What a place of the trunk hangs on, `a` back from the bill.
#[must_use]
pub fn held(a: f32) -> Held {
    let head = smooth(74.0, 34.0, a);
    ([TRUNK, SKULL, 0, 0], [1.0 - head, head, 0.0, 0.0])
}

#[must_use]
pub fn lone(b: u8) -> Held {
    ([b, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// The hock and the foot, drawn in under the tail coverts.
#[must_use]
pub fn tucked(body: &Loft, side: f32) -> [Vec3; 2] {
    let hock = body.at(202.0, side * 2.72);
    [hock, hock + vec3(0.0, -2.5, -24.0)]
}

/// Which way the toes of a drawn-in foot lie, and how long they are.
pub const TOES: [(f32, f32); 3] = [(-0.24, 32.0), (0.05, 38.0), (0.32, 28.0)];

/// The body of one for a game, in metres. Draw both sides.
#[must_use]
pub fn grow() -> Body {
    let mut c = Clay::default();
    let body = trunk(true);
    let look = eye_spot(&body);
    let mark = body.at(look.x, look.y);
    let spot = |k: usize| {
        let v = (k / 49) as f32 / 60.0;
        (v * v.sqrt() * 290.0, (k % 49) as f32 / 48.0 * TAU - PI)
    };
    let skin = |k: usize| {
        let (a, r) = spot(k);
        let d = if a < 40.0 {
            eyed(&body, a, r, mark)
        } else {
            99.0
        };
        let ring = smooth(12.5, 11.0, d);
        let lime = vec3(0.23, 0.50, 0.045).lerp(vec3(0.44, 0.62, 0.050), smooth(8.0, 12.0, d));
        let lime = lime * (1.0 - 0.8 * smooth(6.4, 5.4, d));
        let sink = 0.5 * (1.0 - ring) + 2.4 * smooth(6.4, 4.6, d);
        (
            body.at(a, r) - body.out(a.max(1.6), r) * sink,
            (dye(a, r, DOWNY) * 0.7).lerp(lime, ring),
        )
    };
    let grid: Vec<_> = (0..49 * 61).map(skin).collect();
    let out = |k: usize| {
        let (a, r) = spot(k);
        body.out(a.max(1.6), r)
    };
    c.sheet(48, 60, &grid, out, [0.6, 0.0], |k| held(spot(k).0));
    for f in dress(&body, mark, true) {
        let out = body.out(f.root.x, f.root.y);
        let rows = match f.vane.long {
            l if l > 100.0 => 8,
            l if l > 24.0 => 3,
            _ => 2,
        };
        let mut grid = Vec::new();
        f.grid(&body, 2, rows, |p, uv| grid.push((p, uv)));
        if f.kind == TAIL {
            for (up, below) in [(1.0, false), (-1.0, true)] {
                let paint = |v: f32| tint(&f, v, 0.0, below);
                c.feather(&f, [0.45, 0.6], paint, &grid, out * up, |_| lone(RUDDER));
            }
        } else {
            let own = 0.85 + 0.30 * luck(f.seed as f32 * 0.37 % 97.0, 5.0);
            let at = f.root.x + 0.6 * f.vane.long;
            let rough = if f.kind == MANTLE { 0.45 } else { 0.72 };
            let paint = |v: f32| dye(at, f.root.y, f.kind) * own * (0.62 + 0.45 * v);
            c.feather(&f, [rough, 0.0], paint, &grid, out, |_| held(f.root.x));
        }
    }
    for side in [1.0f32, -1.0] {
        spread(&mut c, side);
        head_and_foot(&mut c, &body, look, side);
    }
    for upper in [true, false] {
        let spot = |k: usize| ((k % 33) as f32 / 32.0, (k / 33) as f32 / 64.0);
        let paint = |k: usize| {
            let (u, v) = spot(k);
            let p = beak(upper, u, v);
            (p, horn(dot(p), upper, 1.0 - (2.0 * u - 1.0).abs()))
        };
        let grid: Vec<_> = (0..33 * 65).map(paint).collect();
        let out = |k: usize| {
            let (_, v) = spot(k);
            let mid = vec3(0.0, (ROOT.y - trail(&MOUTH, v).y) / DOT, grid[k].0.z);
            (grid[k].0 - mid).normalize_or(Vec3::Y)
        };
        c.sheet(32, 64, &grid, out, [0.26, 0.0], |_| lone(SKULL));
    }
    c.done(&bones())
}

/// One open wing.
fn spread(c: &mut Clay, side: f32) {
    let w = Wing { arm: &ARMS, side };
    let spot = |k: usize| {
        let v = (k / 17) as f32 / 24.0;
        let u = (k % 17) as f32 / 8.0 - 1.0;
        (-16.0 + 166.0 * v, u * 48.0 * (1.0 - 0.4 * v))
    };
    let skin = |k: usize| {
        let (x, s) = spot(k);
        (w.skin(x, s), BLACK)
    };
    let grid: Vec<_> = (0..17 * 25).map(skin).collect();
    let out = |k: usize| {
        let (x, s) = spot(k);
        w.out(x, s)
    };
    c.sheet(16, 24, &grid, out, [0.7, 0.0], |k| w.held(spot(k).0));
    for laid in wing(side) {
        let x = laid.root.x;
        let mut f = laid.feather.clone();
        f.root = laid.root;
        if laid.quill {
            let grid = laid.grid(&w, 2, 8);
            let held = |v: f32| {
                if f.kind == HAND_QUILL {
                    w.quill(x, v)
                } else {
                    w.held(x)
                }
            };
            for (up, below) in [(1.0, false), (-1.0, true)] {
                let paint = |v: f32| tint(&f, v, 0.0, below);
                c.feather(&f, [0.42, 0.6], paint, &grid, Vec3::Y * up, held);
            }
        } else {
            let grid = laid.grid(&w, 2, if f.vane.long > 24.0 { 4 } else { 2 });
            let paint = |v: f32| tint(&f, v, 0.0, false) * (0.7 + 0.4 * v);
            let out = w.out(x, laid.root.y);
            c.feather(&f, [0.5, 0.0], paint, &grid, out, |_| w.held(x));
        }
    }
}

fn head_and_foot(c: &mut Clay, body: &Loft, look: Vec2, side: f32) {
    let r = side * look.y;
    let n = (body.out(look.x, r) + Vec3::Z * 0.08).normalize();
    let at = body.at(look.x, r) - n * (BALL - 1.6);
    let x = n.cross(Vec3::Y).normalize();
    let y = x.cross(n);
    let ball = |k: usize| {
        let (sin, cos) = ((k / 13) as f32 / 8.0 * 1.2).sin_cos();
        let a = (k % 13) as f32 / 12.0 * TAU;
        let d = n * cos + (x * a.cos() + y * a.sin()) * sin;
        let colour = match k / 13 {
            0..=3 => Vec3::splat(0.004),
            _ => vec3(0.045, 0.020, 0.010),
        };
        (at + d * BALL, colour)
    };
    let grid: Vec<_> = (0..13 * 9).map(ball).collect();
    let out = |k: usize| (grid[k].0 - at) / BALL;
    c.sheet(12, 8, &grid, out, [0.07, 0.0], |_| lone(SKULL));
    let [hock, foot] = tucked(body, side);
    let blue = vec3(0.075, 0.190, 0.320);
    c.tube(&[hock, foot], |_| 4.2, blue);
    for (turn, long) in TOES {
        let way = vec3(turn.sin(), 0.0, -turn.cos()) * long;
        c.tube(
            &[
                foot,
                foot + way * 0.6 - Vec3::Y * 3.4,
                foot + way + Vec3::Y * 1.6,
            ],
            |t| 3.7 * (1.0 - 0.6 * t * t),
            blue,
        );
    }
}

fn bones() -> Vec<Vec3> {
    let body = trunk(true);
    let mid = |a: f32| (body.at(a, 0.0) + body.at(a, PI)) * 0.5;
    hinges(&ARMS, [mid(140.0), mid(56.0), mid(246.0)])
}

/// How a toucan goes: a burst of quick beats that lifts it, then a glide on
/// open wings that lets it sink, over and over.
#[must_use]
pub fn flight(at: Vec3, yaw: f32, time: f32) -> Flight {
    let manner = Manner {
        speed: 11.0,
        rate: 5.6,
        busy: true,
        waves: 2.3,
        sweep: 0.62,
        fold: 0.55,
        bow: 0.05,
        gaze: 1.0,
    };
    Flight::new(manner, &bones(), at, yaw, time)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_goes_in_waves_and_holds_together() {
        let centre = vec3(4.0, 25.0, -9.0);
        let round = 35.0;
        let mut bird = flight(centre + vec3(round, 0.0, 0.0), 0.0, 0.5);
        let (mut beating, mut gliding) = (0, 0);
        for i in 0..60 * 300 {
            let was = (bird.at, bird.yaw);
            bird.step(1.0 / 60.0, centre, round);
            assert!(bird.at.distance(was.0) < 0.35, "it jumped");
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
            if bird.beat > 0.7 {
                beating += 1;
            } else if bird.beat < 0.3 {
                gliding += 1;
            }
        }
        assert!(
            beating > 3000 && gliding > 2000,
            "{beating} beating, {gliding} gliding"
        );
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
        assert!((0.52..0.70).contains(&span), "{span} m across");
        assert!((0.46..0.58).contains(&long), "{long} m long");
    }
}
