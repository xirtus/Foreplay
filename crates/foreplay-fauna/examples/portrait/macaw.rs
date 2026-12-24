//! A scarlet macaw on a branch, in millimetres. It looks along +z, its left is
//! +x. Outline, colours and the course of the feathers are measured from
//! photographs in the public domain (iNaturalist, CC0), the bones behind them
//! from Hargrave 1970 and the outer sizes from AVONET.

use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{PLAIN, bent, corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::{AnimalEye, EyeRecipe, IrisMaps};
use foreplay_fauna::{Feather3, Loft, Slice, Vane, coat};
use std::f32::consts::{PI, TAU};

const FACE: u16 = 1;
const UPPER: u16 = 2;
const LOWER: u16 = 3;
const EYE: u16 = 4;
const FOOT: u16 = 5;
const CLAW: u16 = 6;
const BARK: u16 = 7;
const PLUME: u16 = 64;

/// What a feather is.
const BODY: u8 = 0;
const LESSER: u8 = 1;
const MEDIAN: u8 = 2;
const GREATER: u8 = 3;
const SECOND: u8 = 4;
const PRIMARY: u8 = 5;
const TAIL: u8 = 6;
const RUMP: u8 = 7;
const THIGH: u8 = 8;
const ALULA: u8 = 9;

const SCARLET: Vec3 = Vec3::new(0.56, 0.018, 0.008);
const BLUE: Vec3 = Vec3::new(0.022, 0.105, 0.330);

pub fn hash(a: f32, b: f32) -> f32 {
    let x = (a * 127.1 + b * 311.7).sin() * 43_758.547;
    x - x.floor()
}

/// Smooth noise, -1..1.
pub fn noise(p: Vec2) -> f32 {
    let (i, f) = (p.floor(), p - p.floor());
    let w = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let at = |x: f32, y: f32| hash(i.x + x, i.y + y);
    let a = at(0.0, 0.0) + (at(1.0, 0.0) - at(0.0, 0.0)) * w.x;
    let b = at(0.0, 1.0) + (at(1.0, 1.0) - at(0.0, 1.0)) * w.x;
    (a + (b - a) * w.y) * 2.0 - 1.0
}

fn rough(p: Vec2) -> f32 {
    noise(p) + 0.5 * noise(p * 2.1 + 7.0) + 0.25 * noise(p * 4.3 + 3.0)
}

fn slice(y: f32, z: f32, up: f32, down: f32, wide: f32) -> Slice {
    Slice {
        at: vec3(0.0, y, z),
        up,
        down,
        wide,
    }
}

/// The whole bird from the root of the bill to the tip of the tail.
fn trunk() -> Loft {
    Loft::new(
        &[
            slice(3.0, 5.0, 21.5, 26.0, 16.4),
            slice(3.0, -7.0, 27.0, 30.0, 20.5),
            slice(3.0, -24.0, 28.0, 33.0, 24.5),
            slice(0.0, -42.0, 28.5, 33.0, 26.5),
            slice(-10.0, -60.0, 28.0, 33.0, 28.5),
            slice(-30.0, -77.0, 29.0, 35.0, 33.0),
            slice(-60.0, -92.0, 32.0, 45.0, 42.0),
            slice(-100.0, -108.0, 35.0, 54.0, 50.0),
            slice(-145.0, -126.0, 35.0, 55.0, 51.0),
            slice(-190.0, -144.0, 31.0, 47.0, 45.0),
            slice(-230.0, -160.0, 25.0, 33.0, 35.0),
            slice(-265.0, -174.0, 17.0, 20.0, 25.0),
            slice(-310.0, -192.0, 9.0, 10.0, 24.0),
            slice(-420.0, -236.0, 6.0, 6.0, 24.0),
            slice(-560.0, -292.0, 4.5, 4.0, 20.0),
            slice(-790.0, -384.0, 3.0, 2.0, 13.0),
        ],
        Vec3::Y,
    )
}

const EYE_AT: Vec2 = Vec2::new(27.0, 1.06);

/// Bare skin: from the bill round the eye and down to the jaw, -1 well inside.
fn bare(a: f32, r: f32) -> f32 {
    let r = r.abs();
    let back = 50.0 + 9.0 * smooth(1.2, 1.9, r)
        - 14.0 * smooth(1.15, 0.7, r)
        - 16.0 * smooth(2.05, 2.5, r);
    let top = 0.74 + 0.10 * smooth(22.0, 4.0, a);
    let low = 2.52;
    ((a - back) / 14.0)
        .max((top - r) / 0.28)
        .max((r - low) / 0.28)
        + 0.10 * rough(vec2(a * 0.3, r * 8.0))
}

/// The shut wing as its own skin: `x` from its bend back to the tip, `q` from
/// the edge on the back, 0, to the lower edge, 1.
struct Wing<'a> {
    body: &'a Loft,
    side: f32,
}

const BEND: f32 = 92.0;
const HAND: f32 = 392.0;

impl Wing<'_> {
    fn edges(x: f32) -> [f32; 2] {
        let t = x / HAND;
        let top = 0.24 + 0.16 * smooth(20.0, 0.0, x) + 0.30 * smooth(0.45, 0.80, t);
        let low = 1.05 + 1.02 * smooth(-12.0, 45.0, x).powf(0.6) - 0.42 * smooth(0.36, 1.0, t);
        [top, low]
    }
}

/// Feathers over a body, or over a wing: only the way to a place differs.
struct Bird {
    body: Loft,
    thigh: [Loft; 2],
    feathers: Vec<Feather3>,
}

fn vane(long: f32, half: f32, loose: f32) -> Vane {
    Vane {
        long,
        half: [half; 2],
        tip: 0.55,
        pitch: (0.26 + 0.006 * long).min(0.60),
        slant: 0.95,
        loose,
        shaft: 0.10 + 0.004 * long,
        down: 0.25,
    }
}

fn plume(root: Vec2, kind: u8, vane: Vane, rise: [f32; 2]) -> Feather3 {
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
fn covered(a: f32, r: f32) -> bool {
    let x = a - BEND;
    let [top, low] = Wing::edges(x);
    x > 16.0 && x < 300.0 && r.abs() > top + 0.32 && r.abs() < low - 0.22
}

fn dress(body: &Loft) -> Vec<Feather3> {
    // The small feathers of head, neck, breast and back.
    let mut all = coat(body, 11, [-3.0, 262.0], |a, r, _| {
        if (a < 70.0 && bare(a, r) < 0.0) || covered(a, r) || (a < 8.0 && r.abs() > 2.2) {
            return None;
        }
        let belly = smooth(1.2, 2.2, r.abs());
        let long = 6.0
            + 5.0 * smooth(0.0, 40.0, a)
            + 11.0 * smooth(45.0, 100.0, a)
            + 9.0 * smooth(100.0, 170.0, a)
            + 16.0 * smooth(195.0, 255.0, a) * (1.0 - 0.4 * belly);
        let kind = if a > 205.0 - 12.0 * noise(vec2(r * 3.0, 1.0)) {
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
        let [top, _] = Wing::edges(a - BEND);
        let over = smooth(top + 0.30, top - 0.05, r.abs())
            * smooth(70.0, 92.0, a)
            * smooth(230.0, 200.0, a);
        let bend = smooth(76.0, 90.0, a) * smooth(108.0, 98.0, a) * smooth(2.3, 1.9, r.abs());
        f.down *= 1.0 - 0.8 * over.max(bend);
        let mut one = plume(
            vec2(a, r),
            kind,
            f,
            [
                0.2 + 4.2 * over.max(bend),
                (0.9 + 0.040 * long) * (1.0 - 0.45 * fine),
            ],
        );
        one.sunk = true;
        one.dome = 0.10 - 0.05 * fine;
        // Away from the bare face and round the bill.
        let up = if r.abs() < 1.2 { -1.0 } else { 1.0 };
        one.aim = r.signum() * up * 0.35 * smooth(0.9, 0.0, bare(a, r)) * smooth(75.0, 40.0, a);
        Some(one)
    });
    // Tail coverts, over and under, light blue.
    for i in 0..46 {
        let t = i as f32 / 46.0;
        let r = (hash(i as f32, 3.0) - 0.5) * 2.4 + if i % 3 == 0 { PI } else { 0.0 };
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
    for side in [1.0f32, -1.0] {
        wing(&Wing { body, side }, &mut all);
    }
    all
}

fn wing(w: &Wing, all: &mut Vec<Feather3>) {
    let place = |x: f32, q: f32| {
        let [top, low] = Wing::edges(x);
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
            let [top, low] = Wing::edges(x);
            (low - top) * w.body.stretch(BEND + x, w.side * 0.5 * (top + low)).y
        };
        let count = (wide / (half * 0.92)).ceil() as u64;
        for i in 0..count {
            let seed = 10_000 + row * 100 + i;
            let j = |k: u32| hash(seed as f32 * 0.013, k as f32) - 0.5;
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
fn dye(f: &Feather3, u: f32, v: f32) -> (Vec3, f32) {
    let own = hash(f.seed as f32 * 0.37 % 97.0, 5.0);
    let r = f.root.y.abs();
    let a = f.root.x;
    // Outwards on a wing: the narrow edge of a quill.
    let outer = v * f.root.y.signum();
    let gold = vec3(0.80, 0.390, 0.006);
    let green = vec3(0.040, 0.150, 0.022);
    let c = match f.kind {
        BODY => {
            // Orange behind the crown and the face, scarlet everywhere else.
            let nape = smooth(28.0, 48.0, a) * smooth(112.0, 70.0, a) * smooth(1.9, 0.9, r);
            let c = SCARLET.lerp(vec3(0.72, 0.105, 0.010), nape * (0.35 + 0.65 * u));
            c.lerp(vec3(0.36, 0.008, 0.008), smooth(34.0, 4.0, a) * 0.75)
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
            let tip = smooth(0.86, 0.97, u);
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

pub fn tube(
    tris: &mut Vec<Tri>,
    kind: u16,
    way: &[Vec3],
    size: impl Fn(f32) -> f32,
    around: usize,
    rows: usize,
) {
    let n = way.len() - 1;
    let at = |t: f32| {
        let x = (t * n as f32).clamp(0.0, n as f32 - 0.001);
        let (i, f) = (x as usize, x.fract());
        let get = |k: isize| way[(i as isize + k).clamp(0, n as isize) as usize];
        let [p, q, r, s] = [get(-1), get(0), get(1), get(2)];
        ((q * 2.0)
            + (r - p) * f
            + (p * 2.0 - q * 5.0 + r * 4.0 - s) * f * f
            + (q * 3.0 - p - r * 3.0 + s) * f * f * f)
            * 0.5
    };
    let surf = |u: f32, v: f32| {
        let d = (at((v + 0.01).min(1.0)) - at((v - 0.01).max(0.0))).normalize_or(Vec3::Y);
        let x = d.cross(vec3(0.31, 0.2, 0.93)).normalize();
        let y = d.cross(x);
        at(v) + (x * (u * TAU).cos() + y * (u * TAU).sin()) * size(v)
    };
    let long: f32 = way.windows(2).map(|w| w[0].distance(w[1])).sum();
    sheet(tris, kind, around, rows, |u, v| {
        let mut c = corner(surf(u, v), Vec3::Y, Vec3::ZERO);
        c.n = (c.p - at(v)).normalize_or(Vec3::Y);
        c.uv = vec2(u, v * long);
        c
    });
}

/// The faces of a feather from its grid; the corners learn which way it runs
/// across.
pub fn quilt(tris: &mut Vec<Tri>, mut grid: Vec<Corner>, across: usize, rows: usize, kind: u16) {
    let at = |i: usize, j: usize| j * (across + 1) + i;
    for j in 0..=rows {
        for i in 0..=across {
            let dx = grid[at((i + 1).min(across), j)].p - grid[at(i.saturating_sub(1), j)].p;
            let dy = grid[at(i, (j + 1).min(rows))].p - grid[at(i, j.saturating_sub(1))].p;
            grid[at(i, j)].n = dy.cross(dx).normalize_or(Vec3::Y);
            grid[at(i, j)].colour = dx.normalize_or(Vec3::X);
        }
    }
    for j in 0..rows {
        for k in 0..across {
            let [a, b, c, d] = [at(k, j), at(k + 1, j), at(k, j + 1), at(k + 1, j + 1)];
            for t in [[a, b, c], [b, d, c]] {
                tris.push(Tri {
                    c: t.map(|k| grid[k]),
                    kind,
                });
            }
        }
    }
}

/// One half of the bill.
pub fn bill(tris: &mut Vec<Tri>, kind: u16, line: &[Slice], back: Vec3, square: f32) {
    let mut l = Loft::new(line, back);
    l.square = square;
    let long = l.long();
    sheet(tris, kind, 72, 90, |u, v| {
        let (a, r) = (v * long, u * TAU);
        let mut c = corner(l.at(a, r), l.out(a.min(long - 1.0), r), Vec3::ZERO);
        c.uv = vec2(r, v);
        c
    });
}

/// Two toes ahead and two behind, closed round a branch.
pub fn toes(
    tris: &mut Vec<Tri>,
    [foot, claw]: [u16; 2],
    [bar, run, fore]: [Vec3; 3],
    thick: f32,
    side: f32,
    apart: f32,
    fat: f32,
) {
    for (x, ahead, long) in [
        (5.0, 1.0, 1.75),
        (-6.5, 1.0, 1.30),
        (7.0, -1.0, 1.55),
        (-4.0, -1.0, 1.15),
    ] {
        let x = x * side * fat;
        let on = |a: f32, r: f32, wide: f32| {
            let a = a * ahead;
            bar + run * (side * apart + x * wide) + Vec3::Y * (a.cos() * r) + fore * (a.sin() * r)
        };
        let r = thick + 4.4 * fat;
        let way: Vec<Vec3> = (0..=8)
            .map(|i| {
                let t = i as f32 / 8.0;
                // It arches over every joint.
                on(
                    t * long,
                    r + 1.0 * (t * 3.0 * PI).sin().abs(),
                    0.35 + 1.2 * t,
                )
            })
            .collect();
        tube(
            tris,
            foot,
            &way,
            |t| (5.0 - 1.2 * t + 0.35 * (t * 3.0 * TAU).cos()) * fat,
            28,
            110,
        );
        let nail: Vec<Vec3> = (0..=6)
            .map(|i| {
                let t = i as f32 / 6.0;
                on(
                    long - 0.06 + t * 0.62,
                    r + 1.6 + 3.0 * (t * PI).sin() - 5.0 * t * t,
                    1.55 + 0.1 * t,
                )
            })
            .collect();
        tube(
            tris,
            claw,
            &nail,
            |t| (3.1 * (1.0 - t).powf(0.7) + 0.12) * fat,
            18,
            40,
        );
    }
}

/// A branch with bark: `run` is its way, `fore` across it.
pub fn branch(tris: &mut Vec<Tri>, kind: u16, [bar, run, fore]: [Vec3; 3], thick: f32) {
    let up = fore.cross(run).normalize();
    let up = if up.y < 0.0 { -up } else { up };
    let bark = |u: f32, v: f32| {
        let (a, x) = (u * TAU, (v - 0.5) * 1500.0);
        let p = vec2(a * 6.0, x * 0.055);
        let crack = (1.0 - rough(p * vec2(1.0, 0.7)).abs() * 1.5)
            .max(0.0)
            .powi(3);
        let r = thick - 1.0 + 1.3 * rough(vec2(a.cos() * 1.4 + 9.0, x * 0.02)) - 1.9 * crack
            + 0.35 * noise(p * 7.0);
        let r = r * (1.0 - 0.0007 * x);
        let sag = 0.00016 * x * x;
        bar + run * x + up * (a.cos() * r - sag) + fore * (a.sin() * r + 0.0003 * x * x)
    };
    sheet(tris, kind, 240, 2600, |u, v| {
        let mut c = corner(bark(u, v), bent(bark, u, v), Vec3::ZERO);
        c.uv = vec2(u * 38.0, v * 1500.0);
        c
    });
}

/// Colour and lean of bark, with moss: `more` of it, 0 for a little.
pub fn wood(c: &Corner, more: f32) -> (Vec3, Vec3) {
    let p = c.uv * vec2(0.22, 0.12);
    let crack = (1.0
        - rough(vec2(c.uv.x / 38.0 * TAU * 6.0, (c.uv.y - 750.0) * 0.055) * vec2(1.0, 0.7)).abs()
            * 1.5)
        .max(0.0)
        .powi(3);
    let base = vec3(0.17, 0.125, 0.090).lerp(vec3(0.30, 0.27, 0.23), smooth(-0.4, 0.9, rough(p)));
    let moss = smooth(0.25, 0.8, rough(p * 0.55 + 20.0) + 0.5 * c.n.y + more);
    let colour = base.lerp(vec3(0.075, 0.105, 0.020), moss * 0.8)
        * (1.0 - 0.75 * crack)
        * (0.85 + 0.25 * noise(c.uv * 3.0));
    let g = vec3(
        noise(c.uv * 2.6),
        noise(c.uv * 2.6 + 4.0),
        noise(c.uv * 2.6 + 9.0),
    );
    (colour, (c.n + g * 0.22).normalize())
}

pub struct Macaw {
    pub tris: Vec<Tri>,
    bird: Bird,
    iris: IrisMaps,
    gaze: [Vec3; 2],
    eye: [Vec3; 2],
}

const BALL: f32 = 6.4;

impl Macaw {
    pub fn new(rng: &mut Rng) -> Self {
        let body = trunk();
        let mut tris = Vec::new();
        let mut feathers = dress(&body);
        // Skin: seen on the face, dark under the feathers.
        sheet(&mut tris, FACE, 300, 360, |u, v| {
            let r = u * TAU - PI;
            // The bill sits deepest at the corner of the mouth.
            let front = 1.0
                + 9.0 * (-((r.abs() - 1.78) / 0.42).powi(2)).exp()
                + 0.7 * noise(vec2(r * 9.0, 2.0));
            let a = front + v * v.sqrt() * (300.0 - front);
            let n = body.out(a, r);
            let near = bare(a, r) < 0.6 && a < 70.0;
            // Fine folds, in rows that follow the eye.
            let e = vec2(a - EYE_AT.x, (r.abs() - EYE_AT.y) * 27.0);
            let ring = e.length();
            let fold = if near {
                crease(e) * smooth(6.0, 14.0, ring) * smooth(0.0, 9.0, a - front)
            } else {
                0.0
            };
            let socket = -2.6 * smooth(9.0, 4.0, ring);
            let mut c = corner(
                body.at(a, r) + n * (fold * 0.70 + socket - if near { 0.0 } else { 0.6 }),
                n,
                Vec3::ZERO,
            );
            c.uv = vec2(a, r);
            c
        });
        // Close the front, behind the bill.
        let (mut eye, mut gaze) = ([Vec3::ZERO; 2], [Vec3::ZERO; 2]);
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let r = side * EYE_AT.y;
            let n = (body.out(EYE_AT.x, r) + Vec3::Z * 0.10).normalize();
            let at = body.at(EYE_AT.x, r) - n * (BALL - 0.6);
            (eye[i], gaze[i]) = (at, n);
            sheet(&mut tris, EYE + (i as u16) * 32, 60, 40, |u, v| {
                let d = vec3(
                    (u * TAU).cos() * (v * PI).sin(),
                    (v * PI).cos(),
                    (u * TAU).sin() * (v * PI).sin(),
                );
                corner(at + d * BALL, d, Vec3::ZERO)
            });
            // The lids: a grey, beaded ring.
            let x = n.cross(Vec3::Y).normalize();
            let y = x.cross(n);
            for (k, (big, fat)) in [(4.7, 0.75), (5.9, 0.62)].into_iter().enumerate() {
                let way: Vec<Vec3> = (0..=40)
                    .map(|j| {
                        let a = j as f32 / 40.0 * TAU;
                        at + (x * a.cos() + y * a.sin() * 0.94) * big
                            + n * (BALL * BALL - big * big).max(0.0).sqrt()
                                * (1.0 - 0.02 * k as f32)
                            + n * 0.15
                    })
                    .collect();
                tube(&mut tris, FACE, &way, |_| fat, 10, 160);
            }
        }
        // The upper half, hooked, and the scoop under it.
        bill(
            &mut tris,
            UPPER,
            &[
                slice(3.0, -6.0, 20.0, 23.0, 15.8),
                slice(2.5, 6.0, 21.5, 23.0, 16.2),
                slice(-1.0, 17.0, 21.5, 20.0, 15.4),
                slice(-9.0, 26.5, 19.0, 15.5, 13.2),
                slice(-20.0, 33.0, 14.5, 11.0, 10.2),
                slice(-32.0, 36.0, 9.6, 7.0, 7.0),
                slice(-43.0, 36.0, 5.4, 3.8, 4.1),
                slice(-53.0, 33.6, 2.2, 1.3, 1.7),
                slice(-57.0, 32.0, 0.5, 0.4, 0.5),
            ],
            Vec3::Y,
            0.86,
        );
        bill(
            &mut tris,
            LOWER,
            &[
                slice(-16.0, -34.0, 8.0, 6.0, 9.0),
                slice(-21.0, -16.0, 12.0, 10.0, 14.0),
                slice(-25.0, -2.0, 14.0, 16.0, 16.4),
                slice(-27.0, 9.0, 13.0, 17.0, 15.6),
                slice(-27.0, 18.0, 10.0, 14.0, 12.8),
                slice(-23.5, 25.0, 5.0, 8.0, 8.6),
                slice(-19.0, 28.0, 0.8, 1.4, 5.0),
            ],
            Vec3::Y,
            0.80,
        );
        // Legs: a feathered thigh, a short shank, two toes ahead, two behind.
        let bar = vec3(0.0, -252.0, -92.0);
        let thick = 17.0;
        // It runs across the picture; the bird sits a little askew on it.
        let run = vec3(0.60, 0.05, -0.80).normalize();
        let fore = run.cross(Vec3::Y).normalize() * -1.0;
        let fore = if fore.z < 0.0 { -fore } else { fore };
        let mut thigh = Vec::new();
        for side in [1.0f32, -1.0] {
            let hip = body.at(200.0, side * 2.45) - body.out(200.0, side * 2.45) * 16.0;
            let heel = bar + run * side * 25.0 + Vec3::Y * (thick + 21.0) - fore * 7.0;
            let l = Loft::new(
                &[
                    Slice {
                        at: hip,
                        up: 17.0,
                        down: 19.0,
                        wide: 17.0,
                    },
                    Slice {
                        at: hip.lerp(heel, 0.45),
                        up: 13.0,
                        down: 14.0,
                        wide: 13.0,
                    },
                    Slice {
                        at: heel.lerp(hip, 0.10),
                        up: 7.5,
                        down: 7.5,
                        wide: 7.5,
                    },
                    Slice {
                        at: heel - Vec3::Y * 6.0,
                        up: 4.5,
                        down: 4.5,
                        wide: 4.5,
                    },
                ],
                Vec3::Z,
            );
            thigh.push(l);
            let sole = bar + run * side * 25.0 + Vec3::Y * (thick + 4.5);
            tube(
                &mut tris,
                FOOT,
                &[heel + Vec3::Y * 6.0, heel.lerp(sole, 0.5) - fore, sole],
                |t| 5.2 - 0.6 * (t * PI).sin(),
                28,
                60,
            );
            toes(
                &mut tris,
                [FOOT, CLAW],
                [bar, run, fore],
                thick,
                side,
                25.0,
                1.0,
            );
        }
        for (i, l) in thigh.iter().enumerate() {
            let own = coat(l, 60 + i as u64, [2.0, l.long() - 7.0], |a, r, _| {
                Some(plume(
                    vec2(a, r),
                    THIGH + 32 * (i as u8 + 1),
                    vane(15.0, 4.6, 0.7),
                    [0.2, 1.8],
                ))
            });
            feathers.extend(own);
        }
        branch(&mut tris, BARK, [bar, run, fore], thick);
        let thigh: [Loft; 2] = [thigh.remove(0), thigh.remove(0)];
        for (i, f) in feathers.iter().enumerate() {
            let l = if f.kind >= 32 {
                &thigh[usize::from(f.kind / 32 - 1)]
            } else {
                &body
            };
            let rows = (f.vane.long / 4.0).clamp(7.0, 90.0) as usize;
            let across = 8;
            let mut grid = Vec::with_capacity((rows + 1) * (across + 1));
            f.grid(l, across, rows, |p, uv| {
                grid.push(Corner {
                    p,
                    n: Vec3::ZERO,
                    colour: Vec3::ZERO,
                    uv,
                })
            });
            quilt(&mut tris, grid, across, rows, PLUME + i as u16);
        }
        for f in &mut feathers {
            f.kind %= 32;
        }
        println!("{} feathers", feathers.len());
        let _ = rng;
        let iris = IrisMaps::grow(&EyeRecipe::animal(AnimalEye::Macaw, 3).iris, 1024, 128);
        Self {
            tris,
            bird: Bird {
                body,
                thigh,
                feathers,
            },
            iris,
            gaze,
            eye,
        }
    }

    pub fn matter(&self, kind: u16, c: &Corner, _front: bool, fine: f32) -> Option<Matter> {
        let plain = |colour: Vec3, rough: f32, gloss: f32, n: Vec3| {
            Some(Matter {
                colour,
                through: Vec3::ZERO,
                rough,
                gloss,
                n,
                film: Vec2::ZERO,
            })
        };
        if kind >= PLUME {
            let f = &self.bird.feathers[usize::from(kind - PLUME)];
            let b = f.look(c.uv.x, c.uv.y, fine)?;
            let (colour, _) = dye(f, b.u, b.v);
            let quill = if matches!(f.kind, SECOND | PRIMARY | TAIL | GREATER) {
                vec3(0.018, 0.014, 0.014)
            } else {
                colour * 0.75 + Vec3::splat(0.012)
            };
            let colour = colour.lerp(quill, b.shaft) * b.shade;
            // Grey down at the root, seen where the coat parts.
            let colour = colour.lerp(
                Vec3::splat(0.16),
                smooth(f.vane.down, 0.4 * f.vane.down, b.u) * 0.8,
            );
            let along = c.n.cross(c.colour).normalize_or(Vec3::Y);
            let n = (c.n + c.colour * b.lean.x + along * b.lean.y).normalize();
            let big = matches!(f.kind, SECOND | PRIMARY | TAIL | GREATER | ALULA);
            return Some(Matter {
                colour,
                through: colour * if b.shaft > 0.0 { 0.0 } else { 0.38 },
                rough: match (big, b.shaft > 0.0) {
                    (true, true) => 0.35,
                    (true, false) => 0.44,
                    (false, _) => 0.72,
                },
                gloss: if big { 0.045 } else { 0.014 },
                n,
                film: Vec2::ZERO,
            });
        }
        match kind {
            FACE => {
                // Warm white, pink in the folds.
                let (a, r) = (c.uv.x, c.uv.y);
                let bump = vec2(c.p.y, c.p.z);
                let e = vec2(a - EYE_AT.x, (r.abs() - EYE_AT.y) * 27.0);
                if a > 75.0 && a < 299.0 {
                    return plain(vec3(0.10, 0.03, 0.02), 0.8, 0.02, c.n);
                }
                let k = crease(e);
                let skin = vec3(0.56, 0.455, 0.40).lerp(
                    vec3(0.27, 0.155, 0.130),
                    smooth(0.15, -0.95, k) * smooth(5.0, 13.0, e.length()),
                );
                // Rows of tiny feathers, like stitches.
                let row = (e.length() + 2.0 * noise(e * 0.13)) / 3.1;
                let along = e.y.atan2(e.x) * 9.0 * row.floor().max(1.0) * 0.62;
                let stitch = smooth(0.10, 0.03, (row.fract() - 0.5).abs())
                    * smooth(0.45, 0.8, (along * PI).sin())
                    * smooth(0.0, 0.25, hash(row.floor(), along.floor()) - 0.2);
                let skin = skin.lerp(
                    vec3(0.20, 0.012, 0.010),
                    0.60 * stitch * smooth(9.0, 13.0, e.length()) * smooth(40.0, 20.0, e.length()),
                );
                let grain = vec3(
                    noise(bump * 6.0),
                    noise(bump * 6.0 + 9.0),
                    noise(bump * 6.0 + 4.0),
                );
                let g = 0.35;
                let d = vec2(crease(e + Vec2::X * g) - k, crease(e + Vec2::Y * g) - k) / g;
                let n = c.n + vec3(0.0, d.y * 0.32, d.x * 0.32) + grain * 0.06;
                plain(
                    skin * (0.94 + 0.08 * noise(bump * 3.0)),
                    0.52,
                    0.035,
                    n.normalize(),
                )
            }
            UPPER => {
                let (r, v) = (c.uv.x, c.uv.y);
                let low = smooth(
                    1.05,
                    1.35,
                    if r > PI { TAU - r } else { r } - 1.3 * (v - 0.10),
                );
                let horn = vec3(0.56, 0.465, 0.32)
                    .lerp(vec3(0.38, 0.28, 0.17), smooth(0.35, 0.85, v) * 0.6);
                // Growth rings, scratches, a stain or two.
                let p = vec2(c.p.y, c.p.z);
                let ring = 0.94
                    + 0.05 * noise(vec2(v * 46.0, r * 1.2))
                    + 0.03 * noise(vec2(v * 170.0, r * 2.0));
                let stain = smooth(0.55, 1.2, rough(p * 0.16 + 3.0)) * 0.45;
                let black = (low * smooth(0.46, 0.34, v + 0.05 * noise(p * 0.3)))
                    .max(smooth(0.80, 0.97, v) * 0.85);
                let colour = (horn * ring)
                    .lerp(vec3(0.20, 0.13, 0.08), stain)
                    .lerp(vec3(0.022, 0.020, 0.020), black);
                let nick = vec3(
                    noise(p * 1.7),
                    noise(p * vec2(0.8, 2.9)),
                    noise(p * 2.3 + 5.0),
                ) * 0.035;
                plain(
                    colour,
                    0.34 + 0.10 * noise(p * 0.5),
                    0.045,
                    (c.n + nick).normalize(),
                )
            }
            LOWER => {
                let p = vec2(c.p.y, c.p.z);
                let dust = 0.012 + 0.012 * rough(p * vec2(0.5, 1.4));
                let nick = vec3(
                    noise(p * 1.5),
                    noise(p * vec2(0.8, 2.4)),
                    noise(p * 2.0 + 5.0),
                ) * 0.05;
                plain(
                    Vec3::splat(0.020 + dust),
                    0.40,
                    0.045,
                    (c.n + nick).normalize(),
                )
            }
            FOOT => {
                // Rings of plates in front, beads behind.
                let (u, s) = (c.uv.x * TAU, c.uv.y);
                let plate = (s / 2.1).fract();
                let bead = vec2(u * 3.2, s * 1.25);
                let front = smooth(-0.1, 0.4, c.n.y);
                let seam = smooth(0.0, 0.16, plate) * smooth(1.0, 0.84, plate);
                let grain = smooth(0.0, 0.5, noise(bead).abs());
                let h = seam * front + grain * (1.0 - front);
                let colour = vec3(0.030, 0.027, 0.027).lerp(vec3(0.115, 0.100, 0.095), h);
                let tilt = (0.5 - plate) * 0.8 * front;
                plain(
                    colour,
                    0.52,
                    0.04,
                    (c.n + vec3(0.0, tilt, tilt * 0.4) + Vec3::splat(noise(bead * 2.0) * 0.12))
                        .normalize(),
                )
            }
            CLAW => plain(
                Vec3::splat(0.018 + 0.012 * noise(vec2(c.uv.y * 0.6, c.uv.x * 20.0)).abs()),
                0.28,
                0.05,
                c.n,
            ),
            BARK => {
                let (colour, n) = wood(c, 0.0);
                plain(colour, 0.85, 0.025, n)
            }
            _ if kind % 32 == EYE => {
                // Our own iris, under a clear cornea.
                let i = usize::from(kind / 32);
                let d = (c.p - self.eye[i]) / BALL;
                let (n, x) = (self.gaze[i], self.gaze[i].cross(Vec3::Y).normalize());
                let q = vec2(d.dot(x), d.dot(x.cross(n)));
                let rho = q.length() / 0.70;
                let pupil = 0.40;
                let colour = if rho < pupil {
                    Vec3::splat(0.003)
                } else if rho < 1.0 && d.dot(n) > 0.0 {
                    let s = self
                        .iris
                        .sample((rho - pupil) / (1.0 - pupil), q.y.atan2(q.x));
                    let pale = vec3(0.52, 0.47, 0.22);
                    let lines = s.albedo / s.albedo.max_element().max(0.02);
                    pale * (0.55 + 0.45 * lines)
                        * (0.65 + 0.6 * s.shade.clamp(0.0, 1.0))
                        * smooth(1.0, 0.82, rho).max(0.10)
                        * smooth(pupil, pupil + 0.08, rho).max(0.2)
                } else {
                    vec3(0.05, 0.04, 0.035)
                };
                plain(colour, 0.06, 0.035, d)
            }
            _ => {
                debug_assert_eq!(kind, PLAIN);
                plain(c.colour, 0.6, 0.04, c.n)
            }
        }
    }
}

/// Height of the folds of the face round the eye: little rows of beads.
fn crease(e: Vec2) -> f32 {
    let warp = vec2(noise(e * 0.13), noise(e * 0.13 + 5.0)) * 2.4;
    let q = e + warp;
    let ring = (q.length() * 1.9).sin();
    let bead = noise(vec2(q.y.atan2(q.x) * 16.0, q.length() * 0.6));
    let far = smooth(8.0, 26.0, q.length());
    0.30 * ring + 0.35 * bead + (0.25 + 0.45 * far) * noise(q * vec2(0.62, 0.85))
}

impl Macaw {
    /// A place on the bird to look at.
    pub fn place(&self, a: f32, r: f32) -> Vec3 {
        let _ = &self.bird.thigh;
        self.bird.body.at(a, r)
    }
}
