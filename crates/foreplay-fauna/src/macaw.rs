//! The scarlet macaw, in millimetres: the plan of its portrait on a branch
//! and of the one that flies in a game. It looks along +z, its left is +x.
//! Outline, colours and the course of the feathers are measured from
//! photographs (iNaturalist, CC0 and CC BY; nothing of them is in here but
//! the measures), the bones behind them from Hargrave 1970 and the outer
//! sizes from AVONET.

use crate::coat::smooth;
use crate::flesh::Body;
use crate::plumage::{Feather3, Loft, Slice, Vane, coat};
use crate::shape::{luck, spots};
use crate::wing::{
    Arm, Clay, Flight, Held, Laid, Manner, RUDDER, SKULL, TRUNK, Wing, hinges, level,
};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use foreplay_motion::animal::air;
use std::f32::consts::{PI, TAU};

/// What a feather is.
pub const BODY: u8 = 0;
pub const LESSER: u8 = 1;
pub const MEDIAN: u8 = 2;
pub const GREATER: u8 = 3;
pub const SECOND: u8 = 4;
pub const PRIMARY: u8 = 5;
pub const TAIL: u8 = 6;
pub const RUMP: u8 = 7;
pub const THIGH: u8 = 8;
pub const ALULA: u8 = 9;

pub const SCARLET: Vec3 = Vec3::new(0.56, 0.018, 0.008);
pub const BLUE: Vec3 = Vec3::new(0.022, 0.105, 0.330);

#[must_use]
pub fn rough(p: Vec2) -> f32 {
    spots(p) + 0.5 * spots(p * 2.1 + 7.0) + 0.25 * spots(p * 4.3 + 3.0)
}

const fn slice(y: f32, z: f32, up: f32, down: f32, wide: f32) -> Slice {
    Slice {
        at: Vec3::new(0.0, y, z),
        up,
        down,
        wide,
    }
}

/// The whole bird from the root of the bill to the tip of the tail, upright
/// on a branch or stretched out in the air.
#[must_use]
pub fn trunk(flying: bool) -> Loft {
    let mut line = vec![
        slice(3.0, 5.0, 24.0, 15.0, 17.2),
        slice(3.0, -7.0, 28.0, 16.0, 20.5),
        slice(3.0, -24.0, 28.0, 29.0, 24.5),
        slice(0.0, -42.0, 28.5, 36.0, 26.5),
        slice(-10.0, -60.0, 28.0, 36.0, 28.5),
        slice(-30.0, -77.0, 29.0, 38.0, 33.0),
        slice(-60.0, -92.0, 32.0, 46.0, 42.0),
        slice(-100.0, -108.0, 35.0, 54.0, 50.0),
        slice(-145.0, -126.0, 35.0, 55.0, 51.0),
        slice(-190.0, -144.0, 31.0, 47.0, 45.0),
        slice(-230.0, -160.0, 25.0, 33.0, 35.0),
        slice(-265.0, -174.0, 17.0, 20.0, 25.0),
        slice(-310.0, -192.0, 9.0, 10.0, 24.0),
        slice(-420.0, -236.0, 6.0, 6.0, 24.0),
        slice(-560.0, -292.0, 4.5, 4.0, 20.0),
        slice(-790.0, -384.0, 3.0, 2.0, 13.0),
    ];
    if flying {
        // Stretched out from the neck back, each part as long as it was.
        let was: Vec<Vec3> = line.iter().map(|s| s.at).collect();
        let sink = [
            0.0, -4.0, -6.0, -5.0, -3.0, -1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0,
        ];
        for (i, y) in (4..line.len()).zip(sink) {
            let ahead = line[i - 1].at;
            line[i].at = vec3(0.0, y, ahead.z - was[i].distance(was[i - 1]));
        }
    }
    // Ahead of 0 the forehead leans out over the root of the bill.
    let mut all = vec![
        // and ends in a steep front that closes on the horn.
        slice(3.0, 27.2, 1.5, 1.0, 3.0),
        slice(3.0, 26.5, 8.5, 1.0, 8.5),
        slice(3.0, 25.0, 13.5, 1.0, 10.0),
        slice(3.0, 20.5, 18.5, 1.0, 12.5),
        slice(3.0, 13.0, 22.0, 4.0, 15.6),
    ];
    all.append(&mut line);
    let mut l = Loft::new(&all, Vec3::Y);
    l.start = FOREHEAD;
    l
}

/// How far the forehead reaches ahead of 0 along the spine.
pub const FOREHEAD: f32 = 22.2;

pub const EYE_AT: Vec2 = Vec2::new(27.0, 1.06);

/// Bare skin: from the bill round the eye and down to the jaw, -1 well inside.
#[must_use]
pub fn bare(a: f32, r: f32) -> f32 {
    let r = r.abs();
    let back = 50.0 + 9.0 * smooth(1.2, 1.9, r)
        - 14.0 * smooth(1.15, 0.7, r)
        - 16.0 * smooth(2.05, 2.5, r);
    let top = 0.70 + 0.12 * smooth(26.0, 42.0, a) + 0.95 * smooth(16.0, 9.0, a);
    let low = 2.52;
    ((a - back) / 14.0)
        .max((top - r) / 0.28)
        .max((r - low) / 0.28)
        + 0.10 * rough(vec2(a * 0.3, r * 8.0))
}

/// The shut wing as its own skin: `x` from its bend back to the tip, `q` from
/// the edge on the back, 0, to the lower edge, 1.
struct Shut<'a> {
    body: &'a Loft,
    side: f32,
}

pub const BEND: f32 = 92.0;
pub const HAND: f32 = 392.0;

impl Shut<'_> {
    fn edges(x: f32) -> [f32; 2] {
        let t = x / HAND;
        let top = 0.24 + 0.16 * smooth(20.0, 0.0, x) + 0.30 * smooth(0.45, 0.80, t);
        let low = 1.05 + 1.02 * smooth(-12.0, 45.0, x).powf(0.6) - 0.42 * smooth(0.36, 1.0, t);
        [top, low]
    }
}

#[must_use]
pub fn vane(long: f32, half: f32, loose: f32) -> Vane {
    Vane {
        long,
        half: [half; 2],
        tip: 0.55,
        pitch: (0.26 + 0.006 * long).min(0.60),
        slant: 0.95,
        loose,
        shaft: 0.10 + 0.004 * long,
        down: 0.25,
        point: 0.0,
    }
}

#[must_use]
pub fn plume(root: Vec2, kind: u8, vane: Vane, rise: [f32; 2]) -> Feather3 {
    Feather3 {
        vane,
        root,
        aim: 0.0,
        rise,
        sunk: false,
        dome: 0.10,
        kind,
        seed: 1,
    }
}

/// Is a place under the shut wing?
#[must_use]
pub fn covered(a: f32, r: f32) -> bool {
    let x = a - BEND;
    let [top, low] = Shut::edges(x);
    x > 16.0 && x < 300.0 && r.abs() > top + 0.32 && r.abs() < low - 0.22
}

#[must_use]
pub fn dress(body: &Loft, flying: bool) -> Vec<Feather3> {
    // The small feathers of head, neck, breast and back.
    let mut all = coat(body, 11, [-FOREHEAD, 262.0], |a, r, own| {
        if (a < 70.0 && bare(a, r) < 0.0)
            || (!flying && covered(a, r))
            || (a < 13.0 && r.abs() > 1.35 + 0.4 * smooth(-12.0, 6.0, a))
            || (a < 36.0 && r.abs() > 2.2)
        {
            return None;
        }
        let belly = smooth(1.2, 2.2, r.abs());
        let long = 6.0
            + 5.0 * smooth(0.0, 40.0, a)
            + 11.0 * smooth(45.0, 100.0, a)
            + 9.0 * smooth(100.0, 170.0, a)
            + 16.0 * smooth(195.0, 255.0, a) * (1.0 - 0.4 * belly);
        let kind = if a > 205.0 - 12.0 * spots(vec2(r * 3.0, 1.0)) {
            RUMP
        } else {
            BODY
        };
        // Fine and hairy on the head and neck, broader on the body.
        let fine = smooth(110.0, 60.0, a);
        let long = long * (1.0 - 0.22 * fine);
        let mut f = vane(
            long * (1.25 + 0.30 * fine),
            long * (0.30 - 0.05 * fine),
            1.0,
        );
        f.tip = 0.70;
        f.pitch *= 1.15;
        // Those of the back lie over the edge of the wing, those of the neck
        // over its bend.
        let [top, _] = Shut::edges(a - BEND);
        let over = smooth(top + 0.30, top - 0.05, r.abs())
            * smooth(70.0, 92.0, a)
            * smooth(230.0, 200.0, a);
        let bend = smooth(76.0, 90.0, a) * smooth(108.0, 98.0, a) * smooth(2.3, 1.9, r.abs());
        let over = if flying { 0.0 } else { over.max(bend) };
        f.down *= 1.0 - 0.8 * over;
        let mut one = plume(
            vec2(a, r),
            kind,
            f,
            [0.2 + 4.2 * over, (0.9 + 0.040 * long) * (1.0 - 0.45 * fine)],
        );
        one.sunk = true;
        one.dome = 0.10 - 0.05 * fine;
        // Away from the bare face and round the bill.
        let up = if r.abs() < 1.2 { -1.0 } else { 1.0 };
        one.aim = r.signum() * up * 0.35 * smooth(0.9, 0.0, bare(a, r)) * smooth(75.0, 40.0, a);
        // On the forehead they part: those ahead stand out over the nostrils.
        let ahead = smooth(-11.0, -17.0, a);
        if a < 0.0 {
            let odd = luck(own as f32 * 0.017, 5.0) - 0.5;
            // Straight down over the horn in the middle, outwards at the sides.
            one.aim = r.signum() * (3.1 - 1.0 * smooth(0.1, 0.9, r.abs())) * ahead + 0.8 * odd;
            one.vane.half = one.vane.half.map(|h| 0.85 * h);
            one.vane.long *= 0.78 + 0.3 * odd;
            one.vane.point = 0.6;
            one.rise[1] += 0.5 + 0.6 * odd;
        }
        Some(one)
    });
    // Tail coverts, over and under, light blue.
    for i in 0..46 {
        let t = i as f32 / 46.0;
        let r = (luck(i as f32, 3.0) - 0.5) * 2.4 + if i % 3 == 0 { PI } else { 0.0 };
        let long = 60.0 + 45.0 * t;
        let mut one = plume(
            vec2(236.0 + 36.0 * t, r),
            RUMP,
            vane(long, 9.0, 0.45),
            [3.2 - 1.4 * t, 1.6],
        );
        one.aim = r.sin() * -0.05;
        one.seed = 900 + i as u64;
        all.push(one);
    }
    // Twelve tail feathers: the middle pair on top and longest.
    for side in [1.0f32, -1.0] {
        for i in 0..6 {
            let k = i as f32;
            let long = 505.0 - 62.0 * k - 6.0 * k * k;
            let half = 13.0 - 0.8 * k;
            let mut f = vane(long, half, 0.12);
            f.half = if side > 0.0 {
                [half, half * 0.62]
            } else {
                [half * 0.62, half]
            };
            f.tip = 0.30;
            f.shaft = 1.1;
            f.slant = 1.35;
            let mut one = plume(
                vec2(268.0, side * (0.16 + 0.26 * k)),
                TAIL,
                f,
                [2.6 - 0.45 * k, 0.8],
            );
            one.aim = side * 0.004 * k;
            one.dome = 0.05;
            one.seed = 700 + i as u64 * 2 + u64::from(side > 0.0);
            all.push(one);
        }
    }
    for side in [1.0f32, -1.0].into_iter().filter(|_| !flying) {
        shut(&Shut { body, side }, &mut all);
    }
    all
}

fn shut(w: &Shut, all: &mut Vec<Feather3>) {
    let place = |x: f32, q: f32| {
        let [top, low] = Shut::edges(x);
        vec2(BEND + x, w.side * (top + (low - top) * q))
    };
    // How to point so that `q` runs on towards `to`.
    let aim = |x: f32, q: f32, long: f32, to: f32| {
        let (a, b) = (place(x, q), place(x + long, to));
        let k = w.body.stretch(BEND + x + 0.5 * long, a.y);
        ((b.y - a.y) * k.y / long).atan()
    };
    let mut add = |x: f32, q: f32, to: f32, kind: u8, f: Vane, rise: [f32; 2], seed: u64| {
        let mut one = plume(place(x, q), kind, f, rise);
        one.aim = aim(x, q, f.long, to);
        one.dome = 0.07;
        one.seed = seed ^ if w.side > 0.0 { 0 } else { 1 << 30 };
        all.push(one);
    };
    let lead = |f: &mut Vane, out: f32| {
        // The narrow vane lies to the lower edge.
        let h = f.half[0];
        f.half = if w.side > 0.0 {
            [h, h * out]
        } else {
            [h * out, h]
        };
    };
    // Ten of the hand: the outermost lies lowest, and each shows its edge.
    for i in 0..10 {
        let t = i as f32 / 9.0;
        let mut f = vane(195.0 + 95.0 * t.powf(0.8), 15.0, 0.10);
        f.tip = 0.30;
        f.shaft = 1.2;
        f.slant = 1.5;
        f.pitch = 0.55;
        lead(&mut f, 0.55);
        let tip = 0.30 + 0.55 * t;
        add(
            98.0 - 4.0 * t,
            0.72 + 0.26 * t,
            tip,
            PRIMARY,
            f,
            [4.4 - 3.6 * t, 1.6],
            500 + i,
        );
    }
    // Ten of the arm and three on the back, the innermost on top.
    for i in 0..13 {
        let t = i as f32 / 12.0;
        let mut f = vane(172.0 - 34.0 * t, 17.0, 0.12);
        f.tip = 0.34;
        f.shaft = 1.0;
        f.slant = 1.35;
        f.pitch = 0.55;
        lead(&mut f, 0.72);
        let q = 0.86 - 0.62 * t.powf(1.3);
        add(
            104.0 - 16.0 * t,
            q,
            q * 0.94,
            SECOND,
            f,
            [4.8 + 2.4 * t - 3.6 * smooth(0.7, 1.0, t), 1.8],
            520 + i,
        );
    }
    // Rows of coverts, from the longest to the front edge.
    let mut row = 0u64;
    let mut x = 122.0f32;
    while x > -9.0 {
        let t = smooth(-10.0, 122.0, x);
        let long = 17.0 + 60.0 * t.powf(1.25);
        let half = long * (0.27 - 0.09 * t);
        let kind = match x {
            x if x > 88.0 => GREATER,
            x if x > 46.0 => MEDIAN,
            _ => LESSER,
        };
        let wide = {
            let [top, low] = Shut::edges(x);
            (low - top) * w.body.stretch(BEND + x, w.side * 0.5 * (top + low)).y
        };
        let count = (wide / (half * 0.92)).ceil() as u64;
        for i in 0..count {
            let seed = 10_000 + row * 100 + i;
            let j = |k: u32| luck(seed as f32 * 0.013, k as f32) - 0.5;
            let q = (i as f32 + 0.25 + 0.5 * (row % 2) as f32 + 0.3 * j(1)) / count as f32;
            let slope = 14.0 * (q - 0.35);
            let mut f = vane(
                long * (1.0 + 0.30 * j(2)),
                half * (1.0 + 0.25 * j(5)),
                0.35 + 0.35 * (1.0 - t),
            );
            f.tip = 0.62 + 0.2 * j(6);
            f.down = 0.10 * t;
            let kind = if q > 0.86 && x < 90.0 && x > 12.0 {
                ALULA
            } else {
                kind
            };
            let h = 7.4 + 0.9 * (1.0 - t) + 0.35 * j(3) + 0.5 * (i % 2) as f32;
            let h = h
                * smooth(-16.0, 8.0, x).max(0.25)
                * (0.30 + 0.70 * smooth(0.0, 0.26, q))
                * (0.6 + 0.4 * smooth(1.0, 0.85, q));
            add(
                x - slope + 0.16 * long * j(4),
                q.min(0.985),
                q.min(0.985) * 0.985,
                kind,
                f,
                [h, 1.0 + 0.035 * long],
                seed,
            );
        }
        x -= (0.21 * long).max(3.4);
        row += 1;
    }
}

/// Colour of a feather and of the light through it.
#[must_use]
pub fn dye(f: &Feather3, u: f32, v: f32) -> (Vec3, f32) {
    let own = luck(f.seed as f32 * 0.37 % 97.0, 5.0);
    let r = f.root.y.abs();
    let a = f.root.x;
    // Outwards on a wing: the narrow edge of a quill.
    let outer = v * f.root.y.signum();
    let gold = vec3(0.80, 0.390, 0.006);
    let green = vec3(0.040, 0.150, 0.022);
    let c = match f.kind {
        BODY => {
            // Orange behind the crown and the face, scarlet everywhere else.
            let nape = smooth(-6.0, 26.0, a) * smooth(112.0, 70.0, a) * smooth(1.9, 0.9, r);
            let c = SCARLET.lerp(vec3(0.70, 0.072, 0.009), nape * (0.35 + 0.65 * u));
            // Dark as velvet where the forehead hangs over the bill.
            let c = c.lerp(vec3(0.33, 0.009, 0.006), smooth(12.0, -6.0, a) * 0.8);
            c.lerp(
                vec3(0.120, 0.004, 0.006),
                smooth(18.0, 8.0, a) * smooth(0.75, 1.45, r) * 0.9,
            )
        }
        THIGH => SCARLET * 0.85,
        LESSER => {
            let edge = smooth(30.0, 44.0, a - BEND + 14.0 * (own - 0.5));
            SCARLET.lerp(gold, edge * smooth(0.35, 0.65, u))
        }
        MEDIAN => {
            // Yellow with a green tip and often a blue drop in it.
            let tip = smooth(0.80, 0.90, u + 0.06 * v * v);
            let drop = smooth(0.92, 0.97, u) * f32::from(u8::from(own > 0.4));
            let warm = gold.lerp(vec3(0.76, 0.17, 0.010), smooth(0.65, 1.0, own) * 0.8);
            let c = warm.lerp(green, tip).lerp(BLUE * 0.6, drop);
            c.lerp(green, smooth(1.35, 1.75, r) * 0.9)
        }
        GREATER => {
            let mix = smooth(0.95, 0.35, r) * smooth(0.95, 0.55, u);
            let teal = vec3(0.030, 0.150, 0.240).lerp(BLUE, smooth(0.3, 0.9, u) * 0.8);
            teal.lerp(vec3(0.050, 0.170, 0.060), mix * 0.85)
        }
        ALULA => BLUE.lerp(green, 0.35 * own),
        SECOND | PRIMARY => {
            let c = BLUE.lerp(vec3(0.016, 0.022, 0.060), smooth(0.05, -0.8, outer) * 0.9);
            c.lerp(vec3(0.050, 0.20, 0.42), smooth(0.55, 1.0, outer) * 0.55)
                * (1.0 - 0.35 * smooth(0.5, 1.0, u))
                * (1.0 - 0.65 * smooth(0.84, 0.97, outer))
                * (0.75 + 0.5 * own)
        }
        TAIL => {
            let red = (6.0 - (a - 268.0) - 0.0) * 0.0 + smooth(0.95, 0.75, r);
            let c = BLUE.lerp(SCARLET * 1.05, red);
            let tip = smooth(0.95, 0.99, u);
            c.lerp(
                BLUE * 1.3,
                (smooth(0.72, 0.92, outer) * 0.75).max(tip * 0.8),
            )
        }
        _ => vec3(0.105, 0.300, 0.520).lerp(BLUE, 0.3 * own),
    };
    let through = c * if f.kind == TAIL { 0.5 } else { 0.35 };
    (c * (0.88 + 0.24 * own), through.max_element())
}

/// The upper half of the bill, hooked, from its root.
pub const UPPER_BILL: &[Slice] = &[
    slice(4.0, -8.0, 12.5, 11.5, 14.6),
    slice(1.5, 0.0, 14.7, 14.7, 15.6),
    slice(-4.4, 9.5, 16.4, 16.4, 15.6),
    slice(-13.3, 14.6, 15.7, 15.7, 13.6),
    slice(-20.5, 17.8, 11.8, 11.8, 11.0),
    slice(-29.6, 18.6, 8.5, 8.5, 8.0),
    slice(-37.6, 16.6, 5.1, 5.1, 5.0),
    slice(-45.3, 12.8, 2.8, 2.6, 2.7),
    slice(-50.7, 8.7, 1.2, 1.1, 1.2),
    slice(-53.0, 6.3, 0.4, 0.4, 0.4),
];

/// Colour of the upper bill at `v` of its length and `r` round it: horn, with
/// the black patch down its side and a dark tip.
#[must_use]
pub fn horn(v: f32, r: f32) -> Vec3 {
    let edge = level(
        &[
            [0.0, 0.6],
            [0.11, 0.35],
            [0.27, -0.38],
            [0.40, -0.86],
            [0.50, -1.3],
        ],
        v,
    );
    let black = smooth(edge + 0.10, edge - 0.10, r.cos()).max(smooth(0.60, 0.88, v) * 0.85);
    vec3(0.56, 0.445, 0.355)
        .lerp(vec3(0.40, 0.31, 0.235), smooth(0.45, 0.85, v) * 0.7)
        .lerp(vec3(0.020, 0.019, 0.020), black)
}

/// The scoop under it.
pub const LOWER_BILL: &[Slice] = &[
    slice(-35.0, -29.5, 2.0, 4.0, 8.0),
    slice(-32.5, -22.0, 9.5, 9.5, 14.5),
    slice(-28.5, -12.0, 14.0, 14.0, 16.4),
    slice(-26.5, -3.0, 14.0, 13.5, 15.8),
    slice(-28.0, 4.0, 9.0, 9.0, 13.0),
    slice(-30.5, 9.0, 3.6, 3.6, 9.4),
    slice(-31.0, 11.0, 0.8, 0.8, 6.0),
];

/// Feathers of the open wing.
pub const HAND_QUILL: u8 = 10;
pub const ARM_QUILL: u8 = 11;
pub const SHOULDER: u8 = 12;
pub const GOLDEN: u8 = 13;
pub const TEAL: u8 = 14;
pub const LINING: u8 = 15;

pub const BALL: f32 = 6.4;

const FRONT: &[[f32; 2]] = &[
    [-20.0, 26.0],
    [30.0, 6.0],
    [90.0, -8.0],
    [130.0, -11.0],
    [165.0, -20.0],
    [205.0, -14.0],
    [240.0, 5.0],
    [264.0, 26.0],
];
const THICK: &[[f32; 2]] = &[
    [-20.0, 13.0],
    [40.0, 12.0],
    [100.0, 8.0],
    [165.0, 5.0],
    [264.0, 1.6],
];
/// How far back the coverts reach.
const REACH: &[[f32; 2]] = &[
    [-20.0, 128.0],
    [60.0, 122.0],
    [165.0, 98.0],
    [230.0, 80.0],
    [264.0, 56.0],
];
const WRIST: f32 = 165.0;
pub static ARMS: Arm = Arm {
    shoulder: vec3(37.0, 14.0, -104.0),
    front: FRONT,
    thick: THICK,
    chord: 72.0,
    elbow: 80.0,
    wrist: WRIST,
    tips: 268.0,
    size: 0.36,
};

fn fan(x: f32) -> f32 {
    1.58 - 0.08 * smooth(0.0, 150.0, x) - 1.08 * smooth(150.0, 268.0, x)
}

/// The feathers of an open wing.
#[must_use]
pub fn wing(side: f32) -> Vec<Laid> {
    let mut all = Vec::new();
    let own = if side > 0.0 { 0 } else { 1 << 20 };
    let chance = |a: u64, k: f32| luck((a + own / 1000) as f32 * 0.0137, k) - 0.5;
    let lone = |kind: u8, vane: Vane, seed: u64| {
        let mut f = plume(Vec2::ZERO, kind, vane, [0.0; 2]);
        f.seed = seed + own;
        f
    };
    let stiff = |long: f32, half: [f32; 2]| {
        let mut f = vane(long, half[0], 0.10);
        f.half = half;
        f.tip = 0.25;
        f.shaft = 1.1;
        f.slant = 1.45;
        f.pitch = 0.55;
        f.down = 0.02;
        f
    };
    // Ten of the hand.
    let hand = [
        198.0, 206.0, 219.0, 236.0, 256.0, 275.0, 290.0, 297.0, 290.0, 266.0,
    ];
    for (i, long) in hand.into_iter().enumerate() {
        let (me, t) = (i as u64, i as f32 / 9.0);
        let half = 19.0 - 3.0 * t;
        let long = long * (1.0 + 0.03 * chance(me, 1.0));
        let x = WRIST - 3.0 + 100.0 * t;
        all.push(Laid {
            feather: lone(
                HAND_QUILL,
                stiff(long, [half, half * (0.70 - 0.26 * t)]),
                300 + me,
            ),
            root: vec2(x, level(FRONT, x) + 24.0 - 13.0 * t),
            quill: true,
            way: 1.46 - 1.12 * t.powf(0.95) + 0.03 * chance(me, 2.0),
            curve: 0.04 + 0.16 * t,
            high: [-1.0, -1.0 + 3.0 * t],
            tilt: 1.7,
            flex: 7.0 + 30.0 * t.powf(1.5),
            notch: 0.34 * smooth(0.25, 0.6, t),
        });
    }
    // Ten of the arm and four of the back.
    for i in 0..14u64 {
        let k = i as f32;
        let x = WRIST - 14.0 - 12.6 * k;
        let long = 186.0 - 1.5 * k - 26.0 * smooth(9.0, 13.0, k);
        let long = long * (1.0 + 0.04 * chance(40 + i, 1.0));
        all.push(Laid {
            feather: lone(ARM_QUILL, stiff(long, [17.5, 11.5]), 340 + i),
            root: vec2(x, level(FRONT, x) + 36.0 + 0.6 * k),
            quill: true,
            way: 1.48 + 0.014 * k + 0.03 * chance(40 + i, 2.0),
            curve: 0.05,
            high: [0.0, 0.0],
            tilt: 1.6,
            flex: 3.0 + 3.0 * chance(40 + i, 3.0),
            notch: 0.0,
        });
    }
    // Rows of coverts: how long, and how far back each reaches.
    let rows: [(f32, f32); 10] = [
        (76.0, 1.0),
        (58.0, 0.80),
        (46.0, 0.655),
        (38.0, 0.54),
        (31.0, 0.44),
        (26.0, 0.35),
        (21.0, 0.27),
        (17.5, 0.20),
        (15.0, 0.14),
        (13.0, 0.085),
    ];
    for face in [1.0f32, -1.0] {
        for (row, (long, to)) in rows.into_iter().enumerate() {
            let k = row as f32;
            let half = long * (0.150 + 0.013 * k);
            let gap = half * 1.02;
            for i in 0..(292.0 / gap) as usize {
                let me = 1000 * (row as u64 + 1) + i as u64 + u64::from(face > 0.0) * 40_000;
                let x = -24.0 + gap * (i as f32 + 0.5 * (row % 2) as f32 + 0.35 * chance(me, 1.0));
                let far = smooth(150.0, 262.0, x);
                let long = long * (1.0 - 0.28 * far) * (1.0 + 0.16 * chance(me, 2.0));
                let end = level(REACH, x) * to * (1.0 + 0.12 * chance(me, 7.0));
                let half = half * (1.0 - 0.2 * far) * (1.0 + 0.2 * chance(me, 8.0));
                let mut f = vane(long, half, 0.45);
                f.down = 0.08;
                // Scarlet in front, a wedge of yellow behind it that ends at
                // the wrist, and blue along the quills.
                let front = 0.33 + 0.24 * smooth(20.0, WRIST, x) + 0.05 * chance(me, 5.0);
                let kind = if face < 0.0 {
                    LINING
                } else if row >= 8 && x < WRIST + 30.0 {
                    SHOULDER
                } else if row == 0 || x > WRIST + 16.0 - 9.0 * k {
                    TEAL
                } else if to > front {
                    GOLDEN
                } else {
                    SHOULDER
                };
                let high = [0.5 + 0.40 * k, 0.9 + 0.42 * k].map(|h| h + 0.6 * chance(me, 3.0));
                let root = (end - long * fan(x).sin()).max(1.5);
                all.push(Laid {
                    feather: lone(kind, f, me),
                    root: vec2(x, root * face),
                    quill: false,
                    way: fan(x) + 0.14 * chance(me, 4.0),
                    curve: 0.06,
                    high,
                    tilt: 0.35,
                    flex: 0.0,
                    notch: 0.0,
                });
            }
        }
    }
    all
}

/// Colour of a feather of the open wing or of the tail: `u` to its tip, `v`
/// across it with the front edge at 1, seen from below or above.
#[must_use]
pub fn tint(f: &Feather3, u: f32, v: f32, below: bool) -> Vec3 {
    let own = luck(f.seed as f32 * 0.37 % 97.0, 5.0);
    let gold = vec3(0.80, 0.390, 0.006);
    let green = vec3(0.040, 0.170, 0.028);
    let teal = vec3(0.030, 0.190, 0.270);
    let c = match f.kind {
        HAND_QUILL | ARM_QUILL | TAIL if below => {
            // Old gold and red, darker along the front edge and at the tip.
            let base = vec3(0.330, 0.058, 0.018);
            let base = base.lerp(vec3(0.40, 0.125, 0.030), smooth(0.2, -0.9, v) * 0.7);
            base.lerp(vec3(0.060, 0.022, 0.022), smooth(0.72, 1.0, u) * 0.75)
                * (1.0 - 0.45 * smooth(0.3, 0.9, v))
        }
        HAND_QUILL | ARM_QUILL => {
            let blue = BLUE.lerp(vec3(0.026, 0.150, 0.330), smooth(0.45, 0.0, u) * 0.6);
            let blue = blue * vec3(0.62, 0.62, 0.82);
            blue.lerp(vec3(0.016, 0.022, 0.060), smooth(0.05, -0.8, v) * 0.75)
                * (1.0 - 0.30 * smooth(0.6, 1.0, u))
        }
        TEAL => {
            let near = smooth(WRIST, 20.0, f.root.x);
            let c = teal.lerp(BLUE * 1.1, smooth(0.25, 0.9, u) * (0.9 - 0.4 * near));
            c.lerp(green, near * smooth(0.75, 0.35, u) * 0.7)
        }
        GOLDEN => {
            let tip = smooth(0.80, 0.92, u + 0.06 * v * v) * smooth(0.15, 0.5, own);
            let warm = gold.lerp(vec3(0.76, 0.17, 0.010), smooth(0.70, 1.0, own) * 0.8);
            warm.lerp(green, tip * if f.vane.long > 40.0 { 1.0 } else { 0.35 })
        }
        LINING if f.vane.long > 48.0 => vec3(0.42, 0.055, 0.014),
        _ => SCARLET,
    };
    c * (0.86 + 0.28 * own)
}

/// What a place of the trunk hangs on, `a` back from the bill: the neck gives
/// way between head and shoulders.
#[must_use]
pub fn held(a: f32) -> Held {
    let head = smooth(78.0, 40.0, a);
    ([TRUNK, SKULL, 0, 0], [1.0 - head, head, 0.0, 0.0])
}

#[must_use]
pub fn lone(b: u8) -> Held {
    ([b, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// The body of one for a game, in metres. Draw both sides.
#[must_use]
pub fn grow() -> Body {
    let mut c = Clay::default();
    let body = trunk(true);
    let spot = |k: usize| {
        let v = (k / 41) as f32 / 56.0;
        (
            1.0 + v * v.sqrt() * 330.0,
            (k % 41) as f32 / 40.0 * TAU - PI,
        )
    };
    let skin = |k: usize| {
        let (a, r) = spot(k);
        let e = vec2(a - EYE_AT.x, (r.abs() - EYE_AT.y) * 27.0).length();
        let face = smooth(0.25, -0.05, bare(a, r)) * smooth(74.0, 70.0, a);
        let sink = 0.6 * (1.0 - face) + 2.6 * smooth(9.0, 4.0, e);
        let fold = 0.92 + 0.10 * spots(vec2(a * 0.45, r * 14.0));
        let pale = vec3(0.60, 0.505, 0.460) * fold;
        let pale = pale.lerp(vec3(0.05, 0.04, 0.04), smooth(7.4, 5.6, e) * 0.8);
        let colour = (SCARLET * 0.7).lerp(pale, face);
        (body.at(a, r) - body.out(a, r) * sink, colour)
    };
    let grid: Vec<_> = (0..41 * 57).map(skin).collect();
    let out = |k: usize| {
        let (a, r) = spot(k);
        body.out(a, r)
    };
    c.sheet(40, 56, &grid, out, [0.6, 0.0], |k| held(spot(k).0));
    for f in dress(&body, true) {
        let out = body.out(f.root.x, f.root.y);
        let rows = match f.vane.long {
            l if l > 150.0 => 10,
            l if l > 40.0 => 4,
            _ => 2,
        };
        let mut grid = Vec::new();
        f.grid(&body, 2, rows, |p, uv| grid.push((p, uv)));
        if f.kind == TAIL {
            for (up, below) in [(1.0, false), (-1.0, true)] {
                let paint = |v: f32| {
                    if below {
                        tint(&f, v, 0.0, true)
                    } else {
                        dye(&f, v.min(0.88), 0.0).0
                    }
                };
                c.feather(&f, [0.45, 0.6], paint, &grid, out * up, |_| lone(RUDDER));
            }
        } else {
            let paint = |v: f32| dye(&f, v, 0.0).0;
            c.feather(&f, [0.72, 0.0], paint, &grid, out, |_| held(f.root.x));
        }
    }
    for side in [1.0f32, -1.0] {
        spread(&mut c, side);
        head_and_foot(&mut c, &body, side);
    }
    for (line, square) in [(UPPER_BILL, 0.86), (LOWER_BILL, 0.80)] {
        let mut l = Loft::new(line, Vec3::Y);
        l.square = square;
        let long = l.long();
        let spot = |k: usize| ((k / 21) as f32 / 20.0 * long, (k % 21) as f32 / 20.0 * TAU);
        let paint = |k: usize| {
            let (a, r) = spot(k);
            let v = a / long;
            let colour = if square > 0.83 {
                horn(v, r)
            } else {
                Vec3::splat(0.022)
            };
            (l.at(a, r), colour)
        };
        let grid: Vec<_> = (0..21 * 21).map(paint).collect();
        let out = |k: usize| {
            let (a, r) = spot(k);
            l.out(a.min(long - 1.0), r)
        };
        let start = c.count();
        c.sheet(20, 20, &grid, out, [0.34, 0.0], |_| lone(SKULL));
        if square < 0.83 {
            // Under the eye, where the cheek hides it.
            c.bill(start, vec3(0.0, -24.0, -31.0));
        }
    }
    // The tongue, thick and black, which fills the corner of the open mouth.
    let start = c.count();
    let tongue: Vec<_> = [(-22.0, -30.0), (-20.0, -18.0), (-19.0, -8.0), (-20.0, 0.0), (-23.0, 5.0)].map(|(y, z)| vec3(0.0, y, z)).to_vec();
    c.tube(&tongue, |t| 8.5 * (1.0 - 0.6 * t.powi(3)), vec3(0.030, 0.022, 0.024));
    c.hold(start, |_| lone(SKULL));
    if let Some((all, _)) = &mut c.body.bill {
        all.extend((start as u32..c.body.vertices.len() as u32).map(|k| (k, 0.55)));
    }
    c.done(&bones())
}

/// One open wing.
fn spread(c: &mut Clay, side: f32) {
    let w = Wing { arm: &ARMS, side };
    let spot = |k: usize| {
        let v = (k / 17) as f32 / 24.0;
        let u = (k % 17) as f32 / 8.0 - 1.0;
        (-22.0 + 284.0 * v, u * 70.0 * (1.0 - 0.4 * v))
    };
    let skin = |k: usize| {
        let (x, s) = spot(k);
        (w.skin(x, s), SCARLET * 0.7)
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
            let grid = laid.grid(&w, 2, 9);
            let held = |v: f32| {
                if f.kind == HAND_QUILL {
                    w.quill(x, v)
                } else {
                    w.held(x)
                }
            };
            for (up, below) in [(1.0, false), (-1.0, true)] {
                let paint = |v: f32| tint(&f, v, 0.0, below);
                c.feather(&f, [0.45, 0.6], paint, &grid, Vec3::Y * up, held);
            }
        } else {
            let grid = laid.grid(&w, 2, if f.vane.long > 40.0 { 4 } else { 2 });
            let paint = |v: f32| tint(&f, v, 0.0, false);
            let out = w.out(x, laid.root.y);
            c.feather(&f, [0.6, 0.0], paint, &grid, out, |_| w.held(x));
        }
    }
}

/// An eye, and a foot drawn in under the tail coverts.
fn head_and_foot(c: &mut Clay, body: &Loft, side: f32) {
    let r = side * EYE_AT.y;
    let n = (body.out(EYE_AT.x, r) + Vec3::Z * 0.10).normalize();
    let at = body.at(EYE_AT.x, r) - n * (BALL - 0.6);
    c.eye(AnimalEye::Macaw, SKULL, at, [n * BALL, Vec3::Z], 0.72);
    let hock = body.at(212.0, side * 2.72);
    let foot = hock + vec3(0.0, -3.0, -26.0);
    let grey = Vec3::splat(0.075);
    c.tube(&[hock, foot], |_| 5.0, grey);
    for (turn, long) in [(-0.24f32, 40.0f32), (0.05, 46.0), (0.32, 34.0)] {
        let way = vec3(turn.sin(), 0.0, -turn.cos()) * long;
        c.tube(
            &[
                foot,
                foot + way * 0.6 - Vec3::Y * 4.0,
                foot + way + Vec3::Y * 2.0,
            ],
            |t| 4.4 * (1.0 - 0.6 * t * t),
            grey,
        );
    }
}

fn bones() -> Vec<Vec3> {
    let body = trunk(true);
    let mid = |a: f32| (body.at(a, 0.0) + body.at(a, PI)) * 0.5;
    hinges(&ARMS, [mid(150.0), mid(62.0), mid(255.0)])
}

/// How a macaw goes: quick, on wings that hardly rest.
#[must_use]
pub fn flight(at: Vec3, yaw: f32, time: f32) -> Flight {
    let manner = Manner {
        speed: 14.0,
        way: &air::MACAW,
        span: 1.08,
        tip: [0.198, 0.264],
        busy: true,
        waves: 0.0,
        bow: 0.03,
        gaze: 1.0,
    };
    Flight::new(manner, &bones(), at, yaw, time)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_flies_round_and_holds_together() {
        let centre = vec3(-8.0, 30.0, 12.0);
        let round = 40.0;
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
        assert!((0.95..1.20).contains(&span), "{span} m across");
        assert!((0.75..0.95).contains(&long), "{long} m long");
    }
}
