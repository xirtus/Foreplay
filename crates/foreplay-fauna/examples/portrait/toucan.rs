//! A keel-billed toucan on a mossy branch, in millimetres. It looks along +z,
//! its left is +x. Outline and colours of the bill and the bib are measured
//! from photographs in the public domain (iNaturalist, CC0).

use crate::down::{BARB, fluff};
use crate::macaw::{branch, hash, noise, quilt, toes, tube, wood};
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{PLAIN, corner, hair, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::{Feather3, Loft, Slice, Vane, coat};
use std::f32::consts::{PI, TAU};

/// `hair` gives its strands this kind.
const MOSS: u16 = 1;
const SKIN: u16 = 2;
const UPPER: u16 = 3;
const LOWER: u16 = 4;
const EYE: u16 = 5;
const FOOT: u16 = 6;
const CLAW: u16 = 7;
const BARK: u16 = 8;
const LID: u16 = 9;
const PLUME: u16 = 64;

const DOWNY: u8 = 0;
const MANTLE: u8 = 1;
const COVERT: u8 = 2;
const QUILL: u8 = 3;
const TAIL: u8 = 4;
const THIGH: u8 = 5;

const BLACK: Vec3 = Vec3::new(0.0085, 0.0085, 0.0100);
const YELLOW: Vec3 = Vec3::new(0.76, 0.655, 0.065);
const RED: Vec3 = Vec3::new(0.42, 0.010, 0.008);

/// The photograph the head was measured on: dots to a millimetre, and where
/// the root of the bill lies in it.
const DOT: f32 = 4.2;
const ROOT: Vec2 = Vec2::new(505.0, 190.0);

fn dot(p: Vec3) -> Vec2 {
    vec2(ROOT.x + p.z * DOT, ROOT.y - p.y * DOT)
}

fn slice(y: f32, z: f32, up: f32, down: f32, wide: f32) -> Slice {
    Slice {
        at: vec3(0.0, y, z),
        up,
        down,
        wide,
    }
}

/// From the root of the bill to the tip of the tail.
fn trunk() -> Loft {
    Loft::new(
        &[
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
        ],
        Vec3::Y,
    )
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

/// Height of a line at `x`.
fn level(line: &[[f32; 2]], x: f32) -> f32 {
    let k = line
        .windows(2)
        .position(|w| x < w[1][0])
        .unwrap_or(line.len() - 2);
    let [a, b] = [line[k], line[k + 1]];
    let t = ((x - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    a[1] + (b[1] - a[1]) * t * t * (3.0 - 2.0 * t)
}

/// The ridge, the line of the mouth and the underside of the bill, in dots of
/// the photograph.
const RIDGE: [[f32; 2]; 10] = [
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
const MOUTH: [[f32; 2]; 10] = [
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
const UNDER: [[f32; 2]; 10] = [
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

fn bill(tris: &mut Vec<Tri>) {
    for (kind, edge) in [(UPPER, &RIDGE), (LOWER, &UNDER)] {
        let at = |u: f32, v: f32| {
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
            if kind == LOWER {
                half *= 0.955 - 0.05 * up;
                q.y -= 5.0 * (1.0 - up).powi(6);
            } else {
                // The cutting edge is notched like a saw.
                let saw = (q.x * 0.115 + 0.8 * noise(vec2(q.x * 0.02, 1.0))).fract();
                q.y -= 2.8
                    * saw
                    * (1.0 - up).powi(8)
                    * smooth(560.0, 680.0, q.x)
                    * smooth(985.0, 900.0, q.x);
            }
            // The black collar stands up a little.
            let collar = smooth(513.0, 508.0, q.x);
            half += 0.45 * collar;
            vec3(
                side * half * out,
                (ROOT.y - q.y) / DOT,
                (q.x - ROOT.x) / DOT,
            )
        };
        sheet(tris, kind, 260, 640, |u, v| {
            let e = 0.0025;
            let mut n = (at((u + e).min(1.0), v) - at((u - e).max(0.0), v))
                .cross(at(u, (v + e).min(1.0)) - at(u, (v - e).max(0.0)))
                .normalize_or(Vec3::Z);
            let p = at(u, v);
            let mid = vec3(0.0, (ROOT.y - trail(&MOUTH, v).y) / DOT, p.z);
            if n.dot(p - mid) < 0.0 {
                n = -n;
            }
            let mut c = corner(p, n, Vec3::ZERO);
            c.uv = vec2(1.0 - (2.0 * u - 1.0).abs(), v);
            c
        });
    }
}

/// Paint of the bill at a dot of the photograph.
fn horn(q: Vec2, upper: bool, h: f32) -> Vec3 {
    let (x, y) = (q.x, q.y);
    let mouth = level(&MOUTH, x);
    let wob = noise(vec2(x * 0.045, y * 0.09)) + 0.5 * noise(vec2(x * 0.13, y * 0.2));
    let streak = noise(vec2(x * 0.012, y * 0.55)) + 0.6 * noise(vec2(x * 0.03 + 5.0, y * 1.6));
    let lime = vec3(0.265, 0.520, 0.030) * (1.0 + 0.10 * streak + 0.09 * wob);
    let wine = vec3(0.130, 0.009, 0.017)
        .lerp(vec3(0.215, 0.060, 0.100), smooth(0.35, 0.9, h) * 0.45)
        * (1.0 + 0.22 * streak);
    let tip = 872.0
        + 0.24 * (y - 140.0)
        + 3.5 * noise(vec2(y * 0.035, 3.0))
        + 2.5 * noise(vec2(x * 0.05, y * 0.35));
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
fn bib(a: f32, r: f32) -> f32 {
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
    if a > end {
        end - a
    } else {
        d.min((end - a) * 1.2)
    }
}

/// Colour of the plumage at a place.
fn dye(a: f32, r: f32, kind: u8) -> Vec3 {
    if kind == THIGH || kind == QUILL || kind == TAIL || kind == COVERT {
        return BLACK;
    }
    let r = r.abs();
    let own = 1.6 * noise(vec2(a * 0.35, r * 9.0));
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

fn vane(long: f32, half: f32, loose: f32) -> Vane {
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

fn plume(root: Vec2, kind: u8, vane: Vane, rise: [f32; 2], seed: u64) -> Feather3 {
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

const BEND: f32 = 84.0;

/// Upper and lower edge of the shut wing, `x` from its bend back.
fn edges(x: f32) -> [f32; 2] {
    let t = x / 168.0;
    [
        0.26 + 0.20 * smooth(12.0, 0.0, x) + 0.26 * smooth(0.5, 0.95, t),
        1.10 + 0.86 * smooth(-6.0, 24.0, x).powf(0.6) - 0.40 * smooth(0.40, 1.0, t),
    ]
}

fn covered(a: f32, r: f32) -> bool {
    let x = a - BEND;
    let [top, low] = edges(x);
    x > 10.0 && x < 128.0 && r.abs() > top + 0.32 && r.abs() < low - 0.22
}

fn dress(body: &Loft, eye: Vec3) -> Vec<Feather3> {
    let mut all = coat(body, 21, [-1.0, 268.0], |a, r, _| {
        let from = eyed(body, a, r, eye);
        if (a < 40.0 && from < 10.6 + 0.9 * noise(vec2(a, r * 20.0))) || covered(a, r) {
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
            all.push(one);
        }
        wing(body, side, &mut all);
    }
    all
}

fn wing(body: &Loft, side: f32, all: &mut Vec<Feather3>) {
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
            let j = |k: u32| hash(seed as f32 * 0.013, k as f32) - 0.5;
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
fn eyed(body: &Loft, a: f32, r: f32, eye: Vec3) -> f32 {
    let p = body.at(a, r);
    vec2(p.y - eye.y, p.z - eye.z).length()
}

const BALL: f32 = 7.2;

pub struct Toucan {
    pub tris: Vec<Tri>,
    body: Loft,
    feathers: Vec<Feather3>,
    gaze: [Vec3; 2],
    eye: [Vec3; 2],
}

impl Toucan {
    pub fn new(rng: &mut Rng) -> Self {
        let body = trunk();
        let mut tris = Vec::new();
        // The eye, where the photograph has it.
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
        let mark = body.at(spot.x, spot.y);
        bill(&mut tris);
        sheet(&mut tris, SKIN, 400, 700, |u, v| {
            let r = u * TAU - PI;
            let a = v * v.sqrt() * 300.0;
            let n = body.out(a.max(1.6), r);
            let d = if a < 40.0 {
                eyed(&body, a, r, mark)
            } else {
                99.0
            };
            let fold = 0.22
                * smooth(5.5, 7.0, d)
                * smooth(12.0, 9.0, d)
                * (d * 5.0 + noise(vec2(a, r * 20.0))).sin();
            let sink = -2.4 * smooth(6.4, 4.6, d) + fold - 0.5 * smooth(10.0, 13.0, d);
            let mut c = corner(body.at(a, r) + n * sink, n, Vec3::ZERO);
            c.uv = vec2(a, r);
            c
        });
        let (mut eye, mut gaze) = ([Vec3::ZERO; 2], [Vec3::ZERO; 2]);
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let r = side * spot.y;
            let n = (body.out(spot.x, r) + Vec3::Z * 0.08).normalize();
            let at = body.at(spot.x, r) - n * (BALL - 1.6);
            (eye[i], gaze[i]) = (at, n);
            sheet(&mut tris, EYE + i as u16 * 32, 80, 60, |u, v| {
                let d = vec3(
                    (u * TAU).cos() * (v * PI).sin(),
                    (v * PI).cos(),
                    (u * TAU).sin() * (v * PI).sin(),
                );
                corner(at + d * BALL, d, Vec3::ZERO)
            });
            let x = n.cross(Vec3::Y).normalize();
            let y = x.cross(n);
            for (big, fat) in [(5.45, 0.62), (6.45, 0.60)] {
                let way: Vec<Vec3> = (0..=40)
                    .map(|j| {
                        let a = j as f32 / 40.0 * TAU;
                        at + (x * a.cos() + y * a.sin() * 0.95) * big
                            + n * ((BALL * BALL - big * big).max(0.0).sqrt() + 0.1)
                    })
                    .collect();
                tube(
                    &mut tris,
                    LID,
                    &way,
                    |t| fat * (1.0 + 0.10 * (t * TAU * 34.0).sin()),
                    12,
                    400,
                );
            }
        }
        // The branch climbs across the picture, the bird sits askew on it.
        let thick = 14.0;
        let bar = vec3(0.0, -212.0, -52.0);
        let run = vec3(0.50, -0.20, -0.84).normalize();
        let fore = run.cross(Vec3::Y).normalize();
        let fore = if fore.z < 0.0 { -fore } else { fore };
        branch(&mut tris, BARK, [bar, run, fore], thick);
        let mut feathers = dress(&body, mark);
        let mut thighs = Vec::new();
        for side in [1.0f32, -1.0] {
            let hip = body.at(178.0, side * 2.35) - body.out(178.0, side * 2.35) * 15.0;
            let spot = bar + run * side * 22.0;
            let heel = spot + Vec3::Y * (thick + 22.0) - fore * 6.0;
            let ball = |at: Vec3, s: f32| Slice {
                at,
                up: s,
                down: s,
                wide: s,
            };
            let l = Loft::new(
                &[
                    ball(hip, 16.0),
                    ball(hip.lerp(heel, 0.5), 12.0),
                    ball(heel.lerp(hip, 0.12), 6.5),
                    ball(heel - Vec3::Y * 5.0, 3.6),
                ],
                Vec3::Z,
            );
            let sole = spot + Vec3::Y * (thick + 4.0);
            tube(
                &mut tris,
                FOOT,
                &[heel + Vec3::Y * 5.0, heel.lerp(sole, 0.5) - fore, sole],
                |t| 4.3 - 0.5 * (t * PI).sin(),
                28,
                60,
            );
            toes(
                &mut tris,
                [FOOT, CLAW],
                [bar, run, fore],
                thick,
                side,
                22.0,
                0.88,
            );
            thighs.push(l);
        }
        println!("{} feathers", feathers.len());
        let mut kept = Vec::new();
        let mut put = |tris: &mut Vec<Tri>, mut f: Feather3, l: &Loft, rng: &mut Rng| {
            let (a, r, kind) = (f.root.x, f.root.y, f.kind);
            if matches!(kind, DOWNY | THIGH) {
                let many = (24.0 + 2.6 * f.vane.long) as usize;
                let c = dye(a + 0.6 * f.vane.long, r, kind)
                    * (0.84 + 0.30 * hash(f.seed as f32 * 0.37 % 97.0, 5.0));
                fluff(tris, &f, l, 5.0, many, |v, _| c * (0.50 + 0.52 * v), rng);
                f.rise[0] -= 0.1;
                f.rise[1] *= 0.6;
            }
            let rows = (f.vane.long / 3.0).clamp(6.0, 60.0) as usize;
            let mut grid = Vec::with_capacity((rows + 1) * 9);
            f.grid(l, 8, rows, |p, uv| {
                grid.push(Corner {
                    p,
                    n: Vec3::ZERO,
                    colour: Vec3::ZERO,
                    uv,
                });
            });
            quilt(tris, grid, 8, rows, PLUME + kept.len() as u16);
            kept.push(f);
        };
        for f in feathers.drain(..) {
            put(&mut tris, f, &body, rng);
        }
        for (i, l) in thighs.iter().enumerate() {
            for f in coat(l, 60 + i as u64, [2.0, l.long() - 5.0], |a, r, _| {
                Some(plume(
                    vec2(a, r),
                    THIGH,
                    vane(11.0, 3.2, 0.9),
                    [0.2, 1.2],
                    1,
                ))
            }) {
                put(&mut tris, f, l, rng);
            }
        }
        moss(&mut tris, [bar, run, fore], thick, rng);
        Self {
            tris,
            body,
            feathers: kept,
            gaze,
            eye,
        }
    }

    pub fn place(&self, a: f32, r: f32) -> Vec3 {
        self.body.at(a, r)
    }

    pub fn matter(&self, kind: u16, c: &Corner, fine: f32) -> Option<Matter> {
        let make = |colour: Vec3, through: Vec3, rough: f32, gloss: f32, n: Vec3| {
            Some(Matter {
                colour,
                through,
                rough,
                gloss,
                n,
                film: Vec2::ZERO,
            })
        };
        let plain = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| {
            make(colour, Vec3::ZERO, rough, gloss, n)
        };
        if kind >= PLUME {
            let f = &self.feathers[usize::from(kind - PLUME)];
            let b = f.look(c.uv.x, c.uv.y, fine)?;
            let own = 0.85 + 0.3 * hash(f.seed as f32 * 0.37 % 97.0, 5.0);
            let mut colour = dye(f.root.x + 0.6 * f.vane.long, f.root.y, f.kind) * b.shade * own;
            let along = c.n.cross(c.colour).normalize_or(Vec3::Y);
            let n = (c.n + c.colour * b.lean.x + along * b.lean.y).normalize();
            let shiny = matches!(f.kind, QUILL | TAIL | COVERT | MANTLE);
            if shiny {
                // A breath of blue and green in the black.
                colour += vec3(0.0005, 0.0035, 0.0040) * own;
            }
            let rough = match (shiny, b.shaft > 0.0) {
                (true, true) => 0.32,
                (true, false) => 0.42,
                _ => 0.7,
            };
            return make(
                colour,
                colour * 0.4,
                rough,
                if shiny { 0.040 } else { 0.012 },
                n,
            );
        }
        match kind {
            BARB => make(c.colour, c.colour * 0.5, 0.6, 0.012, c.n),
            MOSS => make(c.colour, c.colour * 0.6, 0.6, 0.02, c.n),
            SKIN => {
                let (a, r) = (c.uv.x, c.uv.y);
                let d = if a < 40.0 {
                    (c.p - self.eye[usize::from(c.p.x < 0.0)])
                        .with_x(0.0)
                        .length()
                } else {
                    99.0
                };
                if d > 12.5 {
                    return plain(dye(a, r, DOWNY) * 0.7, 0.8, 0.01, c.n);
                }
                let g = noise(vec2(a * 5.0, r * 90.0));
                let lime =
                    vec3(0.23, 0.50, 0.045).lerp(vec3(0.44, 0.62, 0.050), smooth(8.0, 12.0, d));
                let n = c.n + vec3(g, noise(vec2(a * 6.0, r * 110.0 + 9.0)), g) * 0.12;
                make(
                    lime * (0.94 + 0.10 * g),
                    lime * 0.15,
                    0.45,
                    0.035,
                    n.normalize(),
                )
            }
            LID => {
                let bead = (c.uv.y * 3.4).sin();
                plain(
                    vec3(0.34, 0.60, 0.13) * (0.85 + 0.15 * bead),
                    0.42,
                    0.04,
                    c.n,
                )
            }
            UPPER | LOWER => {
                let q = dot(c.p);
                let colour = horn(q, kind == UPPER, c.uv.x);
                let p = vec2(c.p.y, c.p.z);
                // Fine growth lines along it, scratches and dents.
                let run =
                    noise(vec2(p.x * 3.6, p.y * 0.16)) + 0.5 * noise(vec2(p.x * 9.0, p.y * 0.3));
                let dent = noise(p * 0.45) + 0.5 * noise(p * 1.1 + 3.0);
                let worn = smooth(860.0, 960.0, q.x);
                let pit = smooth(0.70, 0.95, noise(p * 1.3 + 8.0)) * (0.10 + 0.50 * worn);
                let n = c.n
                    + vec3(0.0, run * 0.020 + dent * 0.030, dent * 0.022)
                    + Vec3::splat(pit * 0.05);
                let colour = colour.lerp(vec3(0.45, 0.40, 0.36), 0.35 * pit);
                make(
                    colour,
                    colour * 0.12,
                    0.23 + 0.05 * dent + 0.12 * worn,
                    0.046,
                    n.normalize(),
                )
            }
            FOOT => {
                let (u, s) = (c.uv.x * TAU, c.uv.y);
                let plate = (s / 2.6).fract();
                let front = smooth(-0.1, 0.4, c.n.y);
                let seam = smooth(0.0, 0.14, plate) * smooth(1.0, 0.86, plate);
                let bead = noise(vec2(u * 3.2, s * 1.4));
                let h = seam * front + smooth(0.0, 0.5, bead.abs()) * (1.0 - front);
                let blue = vec3(0.075, 0.190, 0.320) * (0.92 + 0.16 * bead);
                let tilt = (0.5 - plate) * 0.7 * front;
                plain(
                    vec3(0.020, 0.045, 0.080).lerp(blue, h),
                    0.45,
                    0.04,
                    (c.n + vec3(0.0, tilt, tilt * 0.4) + Vec3::splat(bead * 0.05)).normalize(),
                )
            }
            CLAW => plain(Vec3::splat(0.020), 0.28, 0.05, c.n),
            BARK => {
                let (mut colour, n) = wood(c, 0.30);
                // Pale lichen in crusts.
                let p = c.uv * vec2(0.10, 0.055);
                let crust = noise(p + 40.0) + 0.5 * noise(p * 2.3) + 0.3 * noise(p * 7.0);
                let on = smooth(0.50, 0.60, crust);
                colour = colour.lerp(
                    vec3(0.36, 0.42, 0.38) * (0.8 + 0.3 * noise(c.uv * 1.7)),
                    on * 0.85,
                );
                plain(colour, 0.85, 0.02, n)
            }
            _ if kind % 32 == EYE => {
                let i = usize::from(kind / 32);
                let d = (c.p - self.eye[i]) / BALL;
                let rho = d.cross(self.gaze[i]).length() / 0.74;
                let turn = d.dot(self.gaze[i].cross(Vec3::Y).normalize()).atan2(d.y);
                // Dark brown, a thread paler at the rim.
                let line = 0.7 + 0.5 * noise(vec2(turn * 22.0, rho * 3.0));
                let colour = Vec3::splat(0.0025)
                    .lerp(vec3(0.050, 0.020, 0.009) * line, smooth(0.50, 0.56, rho))
                    .lerp(Vec3::splat(0.006), smooth(0.92, 1.0, rho));
                plain(colour, 0.05, 0.036, d)
            }
            _ => {
                debug_assert_eq!(kind, PLAIN);
                plain(c.colour, 0.6, 0.04, c.n)
            }
        }
    }
}

/// Tufts of moss along the top of the branch.
fn moss(tris: &mut Vec<Tri>, [bar, run, fore]: [Vec3; 3], thick: f32, rng: &mut Rng) {
    let up = fore.cross(run).normalize();
    let up = if up.y < 0.0 { -up } else { up };
    for _ in 0..90_000 {
        let (x, a) = ((rng.next() - 0.5) * 700.0, (rng.next() - 0.5) * 3.6);
        let q = vec2(x * 0.022, a * 0.9);
        let thickly = noise(q + 30.0) + 0.5 * noise(q * 2.7) + 0.25 * a.cos();
        if thickly < 0.25 + 0.3 * rng.next() || (x.abs() < 38.0 && a.abs() < 1.9) {
            continue;
        }
        let n = up * a.cos() + fore * a.sin();
        let sag = 0.00016 * x * x;
        let root = bar + run * x - up * sag
            + fore * 0.0003 * x * x
            + n * (thick * (1.0 - 0.0007 * x) - 1.6);
        let stray = vec3(rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5);
        let long = (2.0 + 4.0 * rng.next()) * (0.6 + 0.8 * thickly);
        let g = 0.7 + 0.6 * rng.next();
        hair(
            tris,
            root,
            (n + stray * 1.3).normalize() * long,
            stray * 1.5 + Vec3::Y * -0.8,
            0.16,
            [vec3(0.030, 0.050, 0.010) * g, vec3(0.150, 0.230, 0.030) * g],
            rng,
        );
    }
}
