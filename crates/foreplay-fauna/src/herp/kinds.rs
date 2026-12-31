//! The table and the skin of each kind. Outlines and joints were read off one
//! photograph from the side each; how wide a body is comes from photographs
//! from ahead and above, by eye.

use super::{Apart, At, Dye, Kind, Toes, along, line, loft};
use crate::coat::smooth;
use crate::croc::cells;
use crate::shape::{cut, flow, join, limb, noise};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

pub static ALL: &[&Kind] = &[&KOMODO, &AXOLOTL, &BULLFROG, &TOAD, &TORTOISE, &super::furred::PLATYPUS, &super::furred::PANGOLIN, &super::furred::BAT];

pub(super) fn mix(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a.lerp(b, t.clamp(0.0, 1.0))
}

/// Blots with torn edges, about -1 to 1, `size` metres wide.
fn blots(p: Vec3, size: f32) -> f32 {
    let q = p / size;
    let q = q + 0.55 * flow(q * 1.3 + 4.0) + 0.22 * flow(q * 3.7);
    let q = vec3(0.80 * q.x + 0.60 * q.y, 0.48 * q.y - 0.64 * q.x + 0.60 * q.z, 0.36 * q.x - 0.48 * q.y + 0.80 * q.z);
    0.70 * noise(q) + 0.34 * noise(q * 2.3 + 7.0) + 0.17 * noise(q * 5.1)
}

/// Beads of skin `size` metres wide, `long` times longer along the body: how
/// high one stands, 0 in the seam to 1, and its own chance.
pub(super) fn beads(p: Vec3, size: f32, long: f32) -> (f32, f32) {
    let (seam, own) = cells(p / (size * vec3(1.0, 1.0, long)));
    (smooth(0.02, 0.42, seam), own)
}

/// Warts of about this size, far apart: how high, and the chance of the one
/// that is near.
fn warts(p: Vec3, size: f32, many: f32) -> (f32, f32) {
    let q = p / size;
    let i = q.floor();
    let mut best = (0.0f32, 0.0);
    for k in 0..27 {
        let o = vec3((k % 3) as f32 - 1.0, (k / 3 % 3) as f32 - 1.0, (k / 9) as f32 - 1.0);
        let c = i + o;
        let own = crate::shape::hash(c + 3.1);
        if own > many {
            continue;
        }
        let at = c + 0.5 + 0.38 * vec3(crate::shape::hash(c + 11.0), crate::shape::hash(c - 23.0), crate::shape::hash(c + 41.0)) - 0.19;
        let r = 0.30 + 0.32 * (own / many);
        let h = smooth(r, 0.35 * r, (q - at).length()) * (0.6 + 0.7 * r);
        if h > best.0 {
            best = (h, own / many);
        }
    }
    best
}

// ---------------------------------------------------------------- Komodo

/// A grown male of 2.6 m (the mean of males is 2.59 m).
pub static KOMODO: Kind = Kind {
    name: "Komodo dragon",
    who: AnimalEye::Komodo,
    scale: 2.574e-3,
    ground: 287.0,
    zero: 700.0,
    way: 1.0,
    rings: &[
        [986.0, 246.0, 250.0, 3.0, 2.0],
        [984.0, 241.0, 254.0, 8.5, 2.2],
        [978.0, 234.5, 258.5, 12.0, 2.4],
        [968.0, 226.0, 262.0, 15.0, 2.5],
        [955.0, 213.5, 261.0, 18.5, 2.5],
        [940.0, 201.0, 259.0, 22.5, 2.4],
        [920.0, 187.0, 257.0, 27.5, 2.2],
        [900.0, 174.0, 255.0, 30.0, 2.1],
        [880.0, 163.5, 249.0, 29.0, 2.0],
        [860.0, 154.5, 240.0, 29.0, 2.0],
        [840.0, 147.5, 229.0, 32.0, 2.0],
        [820.0, 143.0, 222.0, 36.5, 2.0],
        [800.0, 139.0, 219.0, 40.0, 2.0],
        [770.0, 132.0, 217.0, 44.0, 2.1],
        [740.0, 125.0, 216.0, 48.5, 2.1],
        [700.0, 117.5, 215.5, 52.0, 2.1],
        [670.0, 114.5, 215.0, 51.0, 2.1],
        [640.0, 116.0, 212.0, 45.0, 2.1],
        [610.0, 120.5, 206.0, 37.0, 2.1],
        [580.0, 127.0, 201.0, 32.0, 2.0],
        [540.0, 141.0, 207.5, 28.5, 2.0],
        [500.0, 160.0, 221.0, 25.0, 1.9],
        [470.0, 177.0, 236.0, 22.0, 1.8],
        [440.0, 194.0, 250.0, 19.0, 1.8],
        [400.0, 214.0, 263.0, 15.5, 1.8],
        [360.0, 228.0, 268.0, 12.5, 1.8],
        [320.0, 235.5, 270.0, 10.0, 1.8],
        [280.0, 241.0, 272.0, 8.0, 1.8],
        [220.0, 249.0, 274.0, 6.0, 1.8],
        [150.0, 258.0, 277.0, 4.0, 1.9],
        [80.0, 267.0, 281.0, 2.6, 2.0],
        [8.0, 279.0, 284.0, 1.0, 2.0],
    ],
    spine: [905.0, 870.0, 832.0, 745.0, 665.0, 575.0],
    tail: Some([575.0, 470.0, 370.0, 260.0, 135.0, 8.0]),
    joints: [
        [[812.0, 184.0, 33.0], [776.0, 220.0, 66.0], [781.0, 268.0, 60.0], [796.0, 280.0, 61.0], [812.0, 285.0, 64.0]],
        [[592.0, 176.0, 24.0], [626.0, 214.0, 63.0], [600.0, 262.0, 58.0], [628.0, 279.0, 62.0], [656.0, 285.0, 68.0]],
    ],
    thick: [[19.0, 15.0, 10.0, 7.5, 3.0], [25.0, 19.0, 11.5, 8.0, 3.0]],
    toes: [
        Toes { each: &[[15.0, -0.13], [21.0, -0.065], [24.0, 0.0], [23.0, 0.07], [15.0, 0.16]], thick: 3.7, claw: 12.0, web: 0.0 },
        Toes { each: &[[13.0, -0.12], [21.0, -0.06], [28.0, 0.0], [33.0, 0.055], [18.0, 0.19]], thick: 3.7, claw: 12.0, web: 0.0 },
    ],
    eye: [944.0, 217.0, 17.4],
    ball: 4.4,
    gaze: vec3(0.95, 0.12, 0.28),
    open: vec2(0.96, 0.52),
    lid: 1.26,
    nostril: [977.0, 239.5, 12.4, 1.9],
    mouth: &[[990.0, 251.0], [975.0, 250.5], [955.0, 246.0], [935.0, 242.0], [914.0, 242.0]],
    soft: 13.0,
    mass: 80.0,
    shape: komodo_shape,
    dye: komodo_dye,
    grain: komodo_grain,
    apart: None,
};

/// The skin hangs in long folds: one from the arm to the leg, some on the
/// neck, a collar before the shoulder.
fn komodo_folds(q: Vec3) -> f32 {
    let z = q.z.abs();
    let wave = 2.2 * noise(vec3(q.x * 0.045, 3.0, 1.0));
    let side = [vec2(605.0, 160.0), vec2(650.0, 170.0), vec2(700.0, 172.0), vec2(770.0, 178.0), vec2(800.0, 190.0)];
    let on = smooth(12.0, 26.0, z);
    let one = |way: &[Vec2], wide: f32, by: f32| {
        let (d, t) = line(way, vec2(q.x, q.y + wave * by));
        let end = way.len() as f32 - 1.0;
        (-(d / wide).powi(2)).exp() * smooth(0.0, 0.3, t) * smooth(end, end - 0.4, t)
    };
    let mut h = 1.9 * one(&side, 2.6, 1.0) - 1.6 * one(&side.map(|p| p + vec2(0.0, 6.0)), 2.4, 1.0);
    h += 1.0 * one(&side.map(|p| p + vec2(6.0, 14.0)), 2.2, 1.6);
    let collar = [vec2(850.0, 158.0), vec2(845.0, 185.0), vec2(853.0, 212.0), vec2(868.0, 240.0)];
    h -= 2.0 * one(&collar, 2.3, 0.6) - 1.4 * one(&collar.map(|p| p + vec2(6.0, 0.0)), 2.6, 0.6);
    let nape = [vec2(888.0, 178.0), vec2(880.0, 205.0), vec2(884.0, 235.0)];
    h -= 1.1 * one(&nape, 2.0, 0.8);
    h * on
}

fn komodo_shape(k: &Kind, m: Vec3, d: f32) -> f32 {
    if d > 40.0 {
        return d;
    }
    let mut d = d - 0.75 * komodo_folds(m);
    // The ridge over the eye, and the swelling of the jaw muscle behind it.
    d = join(d, limb(m, vec3(958.0, 213.5, 14.0), vec3(930.0, 201.5, 18.5), 3.4, 4.2), 6.0);
    d = join(d, limb(m, vec3(925.0, 226.0, 19.0), vec3(903.0, 222.0, 21.0), 9.0, 10.5), 9.0);
    // The hollow ahead of the eye.
    d += 1.1 * (-((m - vec3(960.0, 226.0, 18.0)).length() / 6.5).powi(2)).exp();
    // The ear: an open hole.
    let e = (m - vec3(903.0, 209.0, 31.0)) / vec3(0.62, 1.35, 1.0);
    d = cut(d, e.length() - 3.4, 2.0);
    let _ = k;
    d
}

/// How wide a scale is at a place, in metres, and how long it is over that.
fn komodo_scale(at: &At) -> (f32, f32) {
    let head = smooth(900.0, 945.0, at.q.x);
    let tail = smooth(560.0, 440.0, at.q.x) * (1.0 - at.leg);
    (0.0092 - 0.0022 * head + 0.0015 * tail - 0.0016 * at.leg, 1.0 + 0.75 * tail)
}

fn komodo_dye(_: &Kind, at: &At) -> Dye {
    let (size, long) = komodo_scale(at);
    let (high, own) = beads(at.p, size, long);
    let clay = vec3(0.190, 0.152, 0.112);
    let slate = vec3(0.098, 0.090, 0.080);
    let head = smooth(885.0, 950.0, at.q.x);
    let patch = 0.5 + 0.5 * noise(at.p * 7.0) + 0.25 * noise(at.p * 23.0);
    let mut c = mix(slate, clay, 0.25 + 0.6 * patch - 0.35 * head);
    // Dust lies on the back, the flanks under the fold are paler and pinker.
    let belly = smooth(-0.15, -0.75, at.v) * (1.0 - at.leg);
    c = mix(c, vec3(0.235, 0.170, 0.120), 0.65 * belly);
    c *= 0.80 + 0.45 * own;
    c *= 0.42 + 0.66 * high;
    // The lips are paler, the end of the snout a little yellow.
    let lip = smooth(238.0, 246.0, at.q.y) * smooth(925.0, 950.0, at.q.x);
    c = mix(c, vec3(0.230, 0.185, 0.115), 0.35 * lip);
    Dye { colour: c * vec3(0.52, 0.54, 0.58), wet: 0.12 + 0.10 * head, thin: 0.0, fur: 0.0 }
}

fn komodo_grain(_: &Kind, at: &At) -> f32 {
    let (size, long) = komodo_scale(at);
    let (high, own) = beads(at.p, size, long);
    0.16 * size * high * (0.8 + 0.4 * own) + 0.0006 * noise(at.p * 160.0)
}

// ---------------------------------------------------------------- Axolotl

/// A grown pale one of 23 cm, as they are bred: white skin, dark eyes, red gills.
pub static AXOLOTL: Kind = Kind {
    name: "axolotl",
    who: AnimalEye::Axolotl,
    scale: 1.39e-4,
    ground: 1004.0,
    zero: 1000.0,
    way: -1.0,
    rings: &[
        [321.0, 912.0, 930.0, 22.0, 2.0],
        [326.0, 897.0, 942.0, 48.0, 2.1],
        [338.0, 877.0, 953.0, 78.0, 2.2],
        [360.0, 848.0, 966.0, 105.0, 2.3],
        [390.0, 816.0, 976.0, 128.0, 2.3],
        [430.0, 778.0, 981.0, 147.0, 2.3],
        [480.0, 740.0, 983.0, 160.0, 2.2],
        [540.0, 706.0, 981.0, 166.0, 2.2],
        [600.0, 684.0, 976.0, 158.0, 2.1],
        [660.0, 667.0, 966.0, 134.0, 2.0],
        [710.0, 655.0, 957.0, 112.0, 2.0],
        [760.0, 645.0, 950.0, 109.0, 2.0],
        [820.0, 634.0, 945.0, 120.0, 2.0],
        [900.0, 624.0, 945.0, 134.0, 2.1],
        [1000.0, 618.0, 940.0, 138.0, 2.1],
        [1100.0, 618.0, 918.0, 126.0, 2.1],
        [1180.0, 622.0, 885.0, 100.0, 2.0],
        [1250.0, 628.0, 855.0, 74.0, 2.0],
        [1330.0, 634.0, 828.0, 57.0, 2.0],
        [1450.0, 648.0, 797.0, 42.0, 1.9],
        [1600.0, 672.0, 770.0, 28.0, 1.8],
        [1750.0, 692.0, 744.0, 17.0, 1.8],
        [1900.0, 702.0, 718.0, 7.0, 2.0],
        [1960.0, 706.0, 712.0, 2.0, 2.0],
    ],
    spine: [560.0, 660.0, 740.0, 930.0, 1090.0, 1250.0],
    tail: Some([1250.0, 1390.0, 1530.0, 1670.0, 1810.0, 1960.0]),
    joints: [
        [[800.0, 885.0, 92.0], [815.0, 935.0, 172.0], [764.0, 972.0, 205.0], [738.0, 990.0, 214.0], [700.0, 998.0, 224.0]],
        [[1232.0, 822.0, 52.0], [1212.0, 890.0, 148.0], [1268.0, 962.0, 176.0], [1240.0, 988.0, 200.0], [1196.0, 998.0, 224.0]],
    ],
    thick: [[30.0, 21.0, 15.0, 14.0, 5.0], [38.0, 26.0, 17.0, 16.0, 5.0]],
    toes: [
        Toes { each: &[[42.0, -0.14], [62.0, -0.04], [60.0, 0.05], [40.0, 0.14]], thick: 6.0, claw: 0.0, web: 0.22 },
        Toes { each: &[[38.0, -0.17], [62.0, -0.08], [76.0, 0.0], [70.0, 0.07], [42.0, 0.16]], thick: 6.0, claw: 0.0, web: 0.22 },
    ],
    eye: [463.0, 852.0, 122.0],
    ball: 14.0,
    gaze: vec3(0.80, 0.42, 0.42),
    open: vec2(0.93, 0.93),
    lid: 1.0,
    nostril: [336.0, 896.0, 52.0, 3.6],
    mouth: &[[318.0, 930.0], [360.0, 938.0], [420.0, 933.0], [480.0, 918.0], [520.0, 921.0]],
    soft: 26.0,
    mass: 0.10,
    shape: axolotl_shape,
    dye: axolotl_dye,
    grain: axolotl_grain,
    apart: None,
};

/// The edges of its fin, above and below: where, its rim, and what it grows on.
const FIN: [&[[f32; 3]]; 2] = [
    &[
        [790.0, 640.0, 660.0],
        [880.0, 606.0, 650.0],
        [1000.0, 562.0, 650.0],
        [1120.0, 546.0, 650.0],
        [1260.0, 540.0, 660.0],
        [1420.0, 540.0, 680.0],
        [1540.0, 550.0, 700.0],
        [1650.0, 576.0, 710.0],
        [1760.0, 606.0, 715.0],
        [1860.0, 640.0, 715.0],
        [1930.0, 670.0, 712.0],
        [1980.0, 706.0, 710.0],
    ],
    &[
        [1290.0, 838.0, 800.0],
        [1380.0, 824.0, 780.0],
        [1500.0, 822.0, 760.0],
        [1640.0, 814.0, 740.0],
        [1760.0, 798.0, 725.0],
        [1870.0, 768.0, 712.0],
        [1940.0, 738.0, 710.0],
        [1980.0, 712.0, 710.0],
    ],
];

/// Three gills on each side: root, middle and end.
const GILLS: [[Vec3; 3]; 3] = [
    [vec3(716.0, 768.0, 104.0), vec3(800.0, 690.0, 196.0), vec3(935.0, 625.0, 236.0)],
    [vec3(708.0, 838.0, 116.0), vec3(805.0, 780.0, 226.0), vec3(925.0, 705.0, 286.0)],
    [vec3(690.0, 900.0, 112.0), vec3(775.0, 900.0, 224.0), vec3(885.0, 868.0, 292.0)],
];

fn fin(m: Vec3) -> f32 {
    let mut d = f32::MAX;
    for (i, rows) in FIN.iter().enumerate() {
        let [x, rim, root] = along(rows, m.x.clamp(rows[0][0], rows[rows.len() - 1][0]));
        let rim = rim + 2.5 * noise(vec3(m.x * 0.03, 2.0 + i as f32, 0.0));
        let out = if i == 0 { rim - m.y } else { m.y - rim };
        let inside = if i == 0 { m.y - root } else { root - m.y };
        let deep = ((-out) / 60.0).clamp(0.0, 1.0);
        // Thin at the rim, thick where it leaves the body.
        let flat = m.z.abs() - (3.0 + 7.0 * deep * deep);
        let over = (m.x - x).abs();
        let one = flat.max(out).max(inside);
        d = d.min(if over > 0.0 { one.max(over) } else { one });
    }
    d
}

/// Root and tip of the three gills of one side together.
pub(crate) fn gill() -> [Vec3; 2] {
    [0, 2].map(|k| GILLS.iter().map(|way| way[k]).sum::<Vec3>() / GILLS.len() as f32)
}

/// 1 on the gills, less at their roots, 0 on the rest of it.
pub(crate) fn on_gill(m: Vec3) -> f32 {
    let root = GILLS.iter().map(|way| m.distance(way[0])).fold(f32::MAX, f32::min);
    if root > 420.0 || gills(m).0 > 6.0 { 0.0 } else { smooth(24.0, 90.0, root) }
}

/// How far a place is from the gills, and 1 in their fringe.
fn gills(m: Vec3) -> (f32, f32) {
    let mut best = (f32::MAX, 0.0);
    for way in &GILLS {
        let middle = way[1];
        if m.distance(middle) > 230.0 {
            best.0 = best.0.min(m.distance(middle) - 190.0);
            continue;
        }
        let (mut d, mut t, mut on) = (f32::MAX, 0.0, Vec3::ZERO);
        let bend = |t: f32| {
            let (a, b) = (way[0].lerp(way[1], t), way[1].lerp(way[2], t));
            a.lerp(b, t)
        };
        const N: usize = 10;
        for i in 0..N {
            let (a, b) = (bend(i as f32 / N as f32), bend((i + 1) as f32 / N as f32));
            let long = b - a;
            let s = ((m - a).dot(long) / long.length_squared()).clamp(0.0, 1.0);
            let p = a + long * s;
            let far = m.distance(p);
            if far < d {
                (d, t, on) = (far, (i as f32 + s) / N as f32, p);
            }
        }
        let stalk = d - (15.0 * (1.0 - t).powf(0.7) + 3.0);
        // Threads stand out of its lower and back side in two rows.
        let long = (bend((t + 0.05).min(1.0)) - bend((t - 0.05).max(0.0))).normalize();
        let off = m - on;
        let down = (vec3(0.45, 1.0, 0.0) - long * vec3(0.45, 1.0, 0.0).dot(long)).normalize();
        let across = long.cross(down);
        let (y, x) = (off.dot(down), off.dot(across));
        let reach = 96.0 * (0.35 + 1.5 * t * (1.12 - t)) * smooth(0.02, 0.16, t);
        let r = vec2(x, y).length();
        let turn = x.atan2(y);
        let mut fringe = f32::MAX;
        if t < 0.995 {
            let length = 260.0;
            for row in 0..5 {
                let a = (row as f32 - 2.0) * 0.52;
                let from = t * length / 11.0 + 0.37 * row as f32;
                let k = from.round();
                let own = crate::shape::hash(vec3(k, row as f32, way[0].y));
                let lean = 0.30 * (own - 0.5);
                let side = (turn - a - lean) * r;
                let on = (from - k) * 11.0 + 0.10 * r * (own - 0.5);
                let thin = 4.2 * (1.0 - 0.6 * r / reach.max(1.0)).max(0.3);
                let end = r - reach * (0.75 + 0.4 * own);
                fringe = fringe.min((vec2(side, on).length() - thin).max(end));
            }
        }
        let one = join(stalk, 0.7 * fringe, 3.0);
        if one < best.0 {
            best = (one, smooth(0.0, 5.0, stalk));
        }
    }
    best
}

fn axolotl_shape(k: &Kind, m: Vec3, d: f32) -> f32 {
    let mut d = d;
    // Eleven or so grooves between the ribs.
    if (820.0..1230.0).contains(&m.x) && d < 30.0 {
        let s = (m.x - 830.0 + 0.10 * (m.y - 780.0)) / 36.0;
        let groove = (-((s - s.round()) / 0.10).powi(2)).exp();
        d += 3.6 * groove * smooth(25.0, 90.0, m.z) * smooth(930.0, 870.0, m.y);
    }
    // A soft brow over the eye, and the head flat between them.
    d = join(d, limb(m, vec3(430.0, 846.0, 98.0), vec3(520.0, 790.0, 104.0), 26.0, 34.0), 40.0);
    d = join(d, fin(m), 10.0);
    // A fold of the throat, behind which the gills stand.
    d = join(d, limb(m, vec3(690.0, 760.0, 98.0), vec3(672.0, 930.0, 92.0), 20.0, 24.0), 24.0);
    let _ = k;
    join(d, gills(m).0, 7.0)
}

fn axolotl_dye(k: &Kind, at: &At) -> Dye {
    let m = vec3(at.q.x, at.q.y, at.q.z.abs());
    let (trunk, _) = loft(k.rings, m);
    let film = smooth(2.0, 26.0, trunk) * f32::from(fin(m) < 4.0) * (1.0 - at.leg);
    let white = vec3(0.640, 0.440, 0.375);
    let rose = vec3(0.660, 0.270, 0.235);
    // Blood shows through: at the snout, the gills' roots, toes and tail.
    let warm = 0.22 * noise(at.p * 90.0) + 0.75 * smooth(1240.0, 1420.0, m.x) * smooth(1900.0, 1600.0, m.x) * (1.0 - film)
        + 0.35 * at.leg * smooth(2.0, 4.0, at.down)
        + 0.25 * smooth(390.0, 330.0, m.x);
    let mut c = mix(white, rose, warm.max(0.0) * 0.8);
    // Golden on the brow.
    c = mix(c, vec3(0.600, 0.420, 0.250), 0.55 * smooth(0.0, 0.9, at.v) * smooth(700.0, 520.0, m.x));
    c = mix(c, vec3(0.480, 0.365, 0.330), 0.8 * film);
    // Few dark specks on the back of the head.
    let (speck, own) = warts(at.p, 0.0042, 0.07);
    c = mix(c, vec3(0.09, 0.07, 0.06), 0.45 * speck * own * smooth(0.4, 0.9, at.v));
    let (g, fringe) = gills(m);
    let on = smooth(6.0, 0.5, g) * smooth(2.0, 14.0, trunk);
    let blood = mix(vec3(0.360, 0.022, 0.030), vec3(0.250, 0.010, 0.020), fringe);
    c = mix(c, blood, on);
    Dye { colour: c, wet: 0.92, thin: (0.75 * film).max(0.35 * on * fringe).max(0.10), fur: 0.0 }
}

fn axolotl_grain(_: &Kind, at: &At) -> f32 {
    0.000_010 * noise(at.p * 2600.0) + 0.000_045 * noise(at.p * 520.0)
}

// ---------------------------------------------------------------- Bullfrog

const FROG_FINGERS: Toes = Toes { each: &[[52.0, -0.17], [48.0, -0.05], [66.0, 0.03], [50.0, 0.14]], thick: 8.0, claw: 0.0, web: 0.0 };

/// An American bullfrog that sits, 14 cm from snout to vent.
pub static BULLFROG: Kind = Kind {
    name: "American bullfrog",
    who: AnimalEye::Bullfrog,
    scale: 2.3e-4,
    ground: 605.0,
    zero: 400.0,
    way: 1.0,
    rings: &[
        [747.0, 380.0, 394.0, 14.0, 2.0],
        [744.0, 371.0, 403.0, 34.0, 2.1],
        [736.0, 364.0, 418.0, 54.0, 2.2],
        [720.0, 358.0, 440.0, 74.0, 2.3],
        [700.0, 355.0, 464.0, 91.0, 2.4],
        [675.0, 353.0, 487.0, 105.0, 2.4],
        [645.0, 352.0, 511.0, 116.0, 2.3],
        [615.0, 352.0, 530.0, 122.0, 2.3],
        [580.0, 353.0, 548.0, 123.0, 2.2],
        [540.0, 357.0, 563.0, 121.0, 2.1],
        [490.0, 364.0, 577.0, 124.0, 2.1],
        [440.0, 370.0, 588.0, 130.0, 2.1],
        [390.0, 374.0, 594.0, 131.0, 2.1],
        [340.0, 374.0, 596.0, 124.0, 2.1],
        [300.0, 371.0, 596.0, 112.0, 2.1],
        [265.0, 374.0, 593.0, 98.0, 2.1],
        [220.0, 398.0, 586.0, 78.0, 2.0],
        [180.0, 431.0, 572.0, 55.0, 2.0],
        [150.0, 458.0, 552.0, 32.0, 2.0],
        [134.0, 480.0, 530.0, 14.0, 2.0],
        [128.0, 496.0, 512.0, 6.0, 2.0],
    ],
    spine: [585.0, 555.0, 530.0, 420.0, 320.0, 190.0],
    tail: None,
    joints: [
        [[545.0, 497.0, 98.0], [512.0, 560.0, 178.0], [596.0, 578.0, 186.0], [616.0, 591.0, 180.0], [640.0, 600.0, 170.0]],
        [[196.0, 492.0, 40.0], [424.0, 522.0, 172.0], [186.0, 556.0, 176.0], [430.0, 588.0, 190.0], [470.0, 598.0, 206.0]],
    ],
    thick: [[38.0, 27.0, 17.0, 14.0, 6.0], [54.0, 36.0, 20.0, 13.0, 6.0]],
    toes: [
        FROG_FINGERS,
        Toes { each: &[[50.0, -0.13], [82.0, -0.07], [116.0, -0.015], [150.0, 0.03], [108.0, 0.085]], thick: 7.0, claw: 0.0, web: 0.80 },
    ],
    eye: [668.0, 361.0, 78.0],
    ball: 31.0,
    gaze: vec3(0.80, 0.30, 0.42),
    open: vec2(0.93, 0.80),
    lid: 1.15,
    nostril: [723.0, 366.0, 34.0, 3.6],
    mouth: &[[752.0, 404.0], [728.0, 414.0], [690.0, 429.0], [650.0, 441.0], [606.0, 456.0], [592.0, 470.0]],
    soft: 20.0,
    mass: 0.42,
    shape: frog_shape,
    dye: frog_dye,
    grain: frog_grain,
    apart: Some(Apart { trunk: frog_trunk, swell }),
};

/// The calf and the thigh swell between the joints.
fn haunch(k: &Kind, m: Vec3) -> f32 {
    join(swell(k, 0, m), swell(k, 1, m), 6.0)
}

/// The thigh (0) or the calf (1).
fn swell(k: &Kind, part: usize, m: Vec3) -> f32 {
    let j = k.joints[1].map(Vec3::from_array);
    let r = k.thick[1];
    if part == 0 {
        limb(m, j[0].lerp(j[1], 0.18), j[0].lerp(j[1], 0.62), r[0] * 1.03, r[1] * 1.20)
    } else {
        limb(m, j[1].lerp(j[2], 0.22), j[1].lerp(j[2], 0.58), r[1] * 0.98, r[1] * 0.76)
    }
}

fn frog_shape(k: &Kind, m: Vec3, d: f32) -> f32 {
    join(frog_trunk(k, m, d), haunch(k, m), 9.0)
}

fn frog_trunk(_: &Kind, m: Vec3, d: f32) -> f32 {
    let mut d = d;
    if d < 90.0 {
        // The snout has an edge from the eye to the nose.
        d = join(d, limb(m, vec3(690.0, 368.0, 70.0), vec3(726.0, 372.0, 34.0), 12.0, 8.0), 18.0);
        // The hump of the hips.
        d = join(d, limb(m, vec3(310.0, 392.0, 34.0), vec3(210.0, 432.0, 26.0), 20.0, 18.0), 26.0);
        // The eardrum, a flat disc in a ring, and the fold that runs over it.
        let ear = m - vec3(598.0, 421.0, 119.0);
        let r = vec2(ear.x, ear.y).length();
        if ear.z > -30.0 {
            d += 2.4 * smooth(27.0, 21.0, r) - 2.8 * (-((r - 28.0) / 4.0).powi(2)).exp();
            d -= 1.6 * smooth(9.0, 3.0, r);
        }
        let fold = [vec2(640.0, 392.0), vec2(612.0, 384.0), vec2(580.0, 390.0), vec2(560.0, 416.0), vec2(556.0, 455.0)];
        let (off, t) = line(&fold, vec2(m.x, m.y));
        d -= 5.0 * (-(off / 6.0).powi(2)).exp() * smooth(0.0, 0.4, t) * smooth(4.0, 3.2, t) * smooth(60.0, 90.0, m.z);
    }
    d
}

fn frog_dye(_: &Kind, at: &At) -> Dye {
    let m = vec3(at.q.x, at.q.y, at.q.z.abs());
    let front = smooth(520.0, 700.0, m.x) * (1.0 - at.leg);
    let olive = vec3(0.098, 0.092, 0.032);
    let green = vec3(0.155, 0.225, 0.034);
    let cream = vec3(0.560, 0.540, 0.330);
    let mut c = mix(olive, green, front + 0.25 * noise(at.p * 60.0));
    // Dark blots, most on the back and in bars on the legs.
    let spot = blots(at.p, 0.0062);
    let bars = at.leg * (0.5 + 0.5 * (at.down * 9.0 + 2.0 * noise(at.p * 40.0)).sin());
    let dark = smooth(0.10, 0.30, spot) * (1.0 - 0.75 * front) + 0.75 * smooth(0.55, 0.9, bars);
    c = mix(c, vec3(0.036, 0.034, 0.014), 0.72 * dark.min(1.0));
    // Pale under the mouth and belly.
    let lip = line(&BULLFROG.mouth.iter().map(|p| vec2(p[0], p[1])).collect::<Vec<_>>(), vec2(m.x, m.y));
    let under = if m.x > 595.0 { smooth(-2.0, 26.0, m.y - lip_y(m.x)) } else { smooth(-0.10, -0.55, at.v) };
    let _ = lip;
    let under = under * (1.0 - at.leg);
    c = mix(c, cream * (1.0 + 0.18 * noise(at.p * 120.0)), under);
    // The drum is brown in the middle.
    let ear = vec2(m.x - 598.0, m.y - 421.0).length();
    if m.z > 95.0 && at.leg < 0.5 {
        c = mix(c, vec3(0.110, 0.082, 0.026), 0.75 * smooth(26.0, 18.0, ear));
        c = mix(c, green * 0.9, 0.5 * smooth(9.0, 3.0, ear));
    }
    c = mix(c, vec3(0.30, 0.25, 0.10), 0.55 * at.leg * smooth(3.0, 3.7, at.down));
    c *= 1.0 + 0.16 * noise(at.p * 1100.0) + 0.10 * noise(at.p * 330.0);
    Dye { colour: c, wet: 0.70, thin: 0.03 + 0.2 * smooth(3.3, 3.9, at.down) * at.leg, fur: 0.0 }
}

fn lip_y(x: f32) -> f32 {
    let rows = [[752.0, 404.0], [728.0, 414.0], [690.0, 429.0], [650.0, 441.0], [606.0, 456.0], [592.0, 470.0]];
    along(&rows, x)[1]
}

fn frog_grain(_: &Kind, at: &At) -> f32 {
    let (bump, own) = warts(at.p, 0.0030, 0.55);
    let back = smooth(-0.4, 0.4, at.v).max(at.leg);
    0.000_30 * bump * own * back + 0.000_050 * noise(at.p * 1500.0) + 0.000_10 * noise(at.p * 520.0)
}

// ---------------------------------------------------------------- Toad

/// An American toad, 8 cm.
pub static TOAD: Kind = Kind {
    name: "American toad",
    who: AnimalEye::Toad,
    scale: 1.30e-4,
    ground: 605.0,
    zero: 400.0,
    way: 1.0,
    rings: &[
        [722.0, 384.0, 410.0, 22.0, 2.0],
        [719.0, 372.0, 424.0, 45.0, 2.1],
        [710.0, 362.0, 446.0, 66.0, 2.2],
        [694.0, 354.0, 472.0, 85.0, 2.3],
        [670.0, 348.0, 497.0, 102.0, 2.4],
        [640.0, 345.0, 520.0, 115.0, 2.4],
        [605.0, 344.0, 541.0, 124.0, 2.3],
        [570.0, 346.0, 558.0, 131.0, 2.2],
        [530.0, 350.0, 574.0, 140.0, 2.1],
        [480.0, 357.0, 589.0, 152.0, 2.1],
        [430.0, 365.0, 597.0, 160.0, 2.1],
        [380.0, 374.0, 600.0, 160.0, 2.1],
        [330.0, 384.0, 600.0, 150.0, 2.1],
        [280.0, 400.0, 599.0, 130.0, 2.1],
        [235.0, 424.0, 594.0, 104.0, 2.1],
        [195.0, 455.0, 584.0, 74.0, 2.0],
        [165.0, 486.0, 568.0, 42.0, 2.0],
        [150.0, 508.0, 550.0, 18.0, 2.0],
        [145.0, 522.0, 536.0, 7.0, 2.0],
    ],
    spine: [580.0, 550.0, 525.0, 420.0, 320.0, 210.0],
    tail: None,
    joints: [
        [[545.0, 500.0, 104.0], [498.0, 556.0, 188.0], [584.0, 574.0, 200.0], [604.0, 590.0, 190.0], [628.0, 599.0, 176.0]],
        [[216.0, 508.0, 56.0], [404.0, 528.0, 186.0], [212.0, 566.0, 180.0], [350.0, 590.0, 204.0], [386.0, 598.0, 220.0]],
    ],
    thick: [[42.0, 33.0, 23.0, 17.0, 7.0], [58.0, 42.0, 24.0, 16.0, 7.0]],
    toes: [
        Toes { each: &[[42.0, -0.17], [40.0, -0.05], [58.0, 0.03], [40.0, 0.14]], thick: 8.0, claw: 0.0, web: 0.0 },
        Toes { each: &[[32.0, -0.13], [52.0, -0.07], [76.0, -0.015], [104.0, 0.03], [66.0, 0.095]], thick: 7.5, claw: 0.0, web: 0.42 },
    ],
    eye: [651.0, 368.0, 82.0],
    ball: 27.0,
    gaze: vec3(0.84, 0.22, 0.38),
    open: vec2(0.95, 0.66),
    lid: 1.22,
    nostril: [706.0, 367.0, 30.0, 3.2],
    mouth: &[[728.0, 420.0], [700.0, 432.0], [660.0, 446.0], [620.0, 456.0], [592.0, 464.0]],
    soft: 22.0,
    mass: 0.055,
    shape: toad_shape,
    dye: toad_dye,
    grain: toad_grain,
    apart: Some(Apart { trunk: toad_trunk, swell: toad_swell }),
};

fn toad_shape(k: &Kind, m: Vec3, d: f32) -> f32 {
    join(toad_trunk(k, m, d), join(toad_swell(k, 0, m), toad_swell(k, 1, m), 6.0), 9.0)
}

/// The thigh (0) or the calf (1) with its warts.
fn toad_swell(k: &Kind, part: usize, m: Vec3) -> f32 {
    let d = swell(k, part, m);
    if d > 14.0 {
        return d;
    }
    let (bump, own) = toad_warts(k.put(m));
    d - 6.0 * bump * own
}

fn toad_trunk(k: &Kind, m: Vec3, d: f32) -> f32 {
    let mut d = d;
    if d < 90.0 {
        // Bony crests behind each eye, and the long glands on the shoulders.
        d = join(d, limb(m, vec3(622.0, 350.0, 58.0), vec3(622.0, 356.0, 104.0), 9.0, 9.0), 12.0);
        d = join(d, limb(m, vec3(680.0, 356.0, 50.0), vec3(622.0, 348.0, 56.0), 8.0, 9.0), 12.0);
        d = join(d, limb(m, vec3(590.0, 366.0, 88.0), vec3(520.0, 380.0, 102.0), 23.0, 21.0), 13.0);
        let ear = m - vec3(612.0, 412.0, 122.0);
        let r = vec2(ear.x, ear.y).length();
        if ear.z > -30.0 {
            d += 1.8 * smooth(17.0, 13.0, r);
        }
    }
    if d > 14.0 {
        return d;
    }
    let (bump, own) = toad_warts(k.put(m));
    d - 11.0 * bump * (0.35 + 0.65 * own) * smooth(690.0, 610.0, m.x)
}

/// One or two in every dark spot, as this kind has them.
fn toad_warts(p: Vec3) -> (f32, f32) {
    let (a, one) = warts(p + 0.0007 * flow(p * 260.0), 0.0066, 0.50);
    let (b, two) = warts(p + 0.9, 0.0030, 0.62);
    if a > 0.55 * b { (a, one) } else { (0.55 * b, 0.6 * two) }
}

fn toad_dye(_: &Kind, at: &At) -> Dye {
    let m = vec3(at.q.x, at.q.y, at.q.z.abs());
    let clay = vec3(0.165, 0.118, 0.078);
    let rust = vec3(0.205, 0.092, 0.048);
    let ink = vec3(0.022, 0.017, 0.014);
    let mut c = mix(clay, rust, 0.35 + 0.5 * noise(at.p * 130.0) + 0.25 * at.leg);
    let (bump, own) = toad_warts(at.p);
    // Black rings round the great warts, blots elsewhere.
    let ring = smooth(0.05, 0.25, bump) * smooth(0.80, 0.45, bump);
    let blot = smooth(0.05, 0.28, blots(at.p, 0.0050));
    let bars = at.leg * smooth(0.2, 0.7, (at.down * 8.0 + 2.2 * noise(at.p * 90.0)).sin());
    c = mix(c, ink, (0.75 * ring + 0.55 * blot + 0.7 * bars).min(0.92));
    c = mix(c, vec3(0.185, 0.095, 0.060), smooth(0.55, 0.9, bump) * (0.5 + 0.5 * own));
    // A pale line down the back.
    let line = smooth(7.0, 3.5, m.z + 4.0 * noise(at.p * 200.0)) * smooth(0.2, 0.7, at.v);
    c = mix(c, vec3(0.42, 0.34, 0.22), 0.8 * line);
    let under = smooth(-0.15, -0.6, at.v) * (1.0 - at.leg);
    c = mix(c, vec3(0.46, 0.38, 0.25) * (1.0 - 0.6 * blot), 0.85 * under);
    Dye { colour: c, wet: 0.30, thin: 0.0, fur: 0.0 }
}

fn toad_grain(_: &Kind, at: &At) -> f32 {
    let (bead, own) = beads(at.p, 0.00085, 1.0);
    0.000_10 * bead * (0.6 + 0.6 * own) + 0.000_03 * noise(at.p * 2400.0)
}

// ---------------------------------------------------------------- Tortoise

/// A grown Mojave desert tortoise with a shell of 28 cm.
pub static TORTOISE: Kind = Kind {
    name: "desert tortoise",
    who: AnimalEye::Tortoise,
    scale: 5.71e-4,
    ground: 556.0,
    zero: 440.0,
    way: 1.0,
    rings: &[
        [713.0, 338.0, 362.0, 10.0, 2.2],
        [710.0, 324.0, 376.0, 19.0, 2.4],
        [700.0, 319.0, 386.0, 27.0, 2.5],
        [684.0, 317.5, 393.0, 34.0, 2.5],
        [664.0, 318.0, 398.0, 39.5, 2.4],
        [642.0, 322.0, 398.0, 41.0, 2.2],
        [620.0, 330.0, 398.0, 37.0, 2.1],
        [596.0, 339.0, 406.0, 34.0, 2.0],
        [566.0, 344.0, 420.0, 40.0, 2.0],
        [530.0, 340.0, 440.0, 70.0, 2.0],
        [480.0, 330.0, 455.0, 100.0, 2.1],
        [400.0, 322.0, 460.0, 116.0, 2.1],
        [320.0, 330.0, 458.0, 108.0, 2.1],
        [260.0, 350.0, 450.0, 84.0, 2.0],
        [222.0, 384.0, 444.0, 40.0, 2.0],
        [204.0, 408.0, 446.0, 17.0, 2.0],
        [186.0, 428.0, 448.0, 10.0, 2.0],
        [172.0, 440.0, 450.0, 4.0, 2.0],
    ],
    spine: [632.0, 592.0, 560.0, 450.0, 350.0, 235.0],
    tail: None,
    joints: [
        [[548.0, 400.0, 88.0], [508.0, 452.0, 148.0], [520.0, 508.0, 142.0], [532.0, 534.0, 142.0], [548.0, 548.0, 142.0]],
        [[262.0, 410.0, 74.0], [294.0, 458.0, 132.0], [252.0, 512.0, 130.0], [258.0, 535.0, 132.0], [276.0, 548.0, 134.0]],
    ],
    thick: [[36.0, 33.0, 30.0, 25.0, 12.0], [46.0, 38.0, 32.0, 29.0, 12.0]],
    toes: [
        Toes { each: &[[12.0, -0.17], [15.0, -0.08], [16.0, 0.0], [15.0, 0.08], [12.0, 0.17]], thick: 7.6, claw: 17.0, web: 0.0 },
        Toes { each: &[[11.0, -0.12], [14.0, -0.04], [14.0, 0.04], [11.0, 0.12]], thick: 8.2, claw: 17.0, web: 0.0 },
    ],
    eye: [664.0, 338.0, 34.5],
    ball: 8.4,
    gaze: vec3(0.95, 0.05, 0.28),
    open: vec2(0.92, 0.55),
    lid: 1.28,
    nostril: [711.0, 338.0, 7.0, 2.0],
    mouth: &[[716.0, 366.0], [700.0, 364.0], [682.0, 366.0], [662.0, 371.0], [648.0, 374.0]],
    soft: 9.0,
    mass: 4.0,
    shape: tortoise_shape,
    dye: tortoise_dye,
    grain: tortoise_grain,
    apart: None,
};

/// The shell: its ridge, its rim, and half its width there.
const DOME: &[[f32; 5]] = &[
    [686.0, 319.0, 325.0, 34.0, 2.2],
    [672.0, 310.0, 328.0, 74.0, 2.2],
    [650.0, 299.0, 336.0, 108.0, 2.25],
    [620.0, 282.0, 352.0, 136.0, 2.3],
    [585.0, 261.0, 376.0, 156.0, 2.35],
    [550.0, 246.0, 400.0, 170.0, 2.4],
    [500.0, 239.0, 424.0, 181.0, 2.4],
    [440.0, 239.0, 438.0, 188.0, 2.4],
    [380.0, 243.0, 440.0, 188.0, 2.4],
    [330.0, 253.0, 434.0, 182.0, 2.35],
    [290.0, 274.0, 424.0, 170.0, 2.3],
    [255.0, 303.0, 410.0, 150.0, 2.25],
    [225.0, 334.0, 397.0, 120.0, 2.2],
    [203.0, 359.0, 388.0, 80.0, 2.2],
    [188.0, 374.0, 384.0, 34.0, 2.2],
];

/// The flat shield below, with the horn that reaches out under the throat.
const FLOOR: &[[f32; 5]] = &[
    [668.0, 440.0, 455.0, 14.0, 2.4],
    [650.0, 436.0, 464.0, 34.0, 2.6],
    [610.0, 432.0, 474.0, 58.0, 2.8],
    [560.0, 432.0, 482.0, 96.0, 3.0],
    [500.0, 425.0, 488.0, 124.0, 3.0],
    [440.0, 415.0, 490.0, 142.0, 3.0],
    [360.0, 415.0, 487.0, 138.0, 3.0],
    [300.0, 425.0, 480.0, 112.0, 3.0],
    [250.0, 436.0, 470.0, 78.0, 2.8],
    [228.0, 446.0, 464.0, 48.0, 2.6],
];

/// The skirt of the shell flares and swells at the seams of the plates.
fn dome(m: Vec3) -> f32 {
    let [_, top, rim, ..] = along(DOME, m.x.clamp(188.0, 686.0));
    // A round body whose lower half is not there.
    let twice: f32 = 2.0 * rim - top;
    let q = vec3(m.x, m.y, m.z);
    let (d, _) = loft_of(q, top, twice);
    let shell = d.max(m.y - rim);
    let seam = plates(m);
    shell + 2.6 * smooth(0.10, 0.0, seam.0) - 3.4 * seam.2
}

/// The dome's rings with their undersides as far below the rim as the ridge
/// is above it.
fn loft_of(q: Vec3, top: f32, low: f32) -> (f32, f32) {
    let x = q.x.clamp(188.0, 686.0);
    let [_, _, _, wide, n] = along(DOME, x);
    let row = [[x + 1.0, top, low, wide, n], [x - 1.0, top, low, wide, n]];
    let (d, v) = loft(&row, vec3(x, q.y, q.z));
    let over = (q.x - x).abs();
    // The dome slants towards its ends.
    let [_, a, _, w0, _] = along(DOME, (x + 4.0).min(686.0));
    let [_, b, _, w1, _] = along(DOME, (x - 4.0).max(188.0));
    let lean = (((a - b) / 8.0).abs()).max(0.5 * (w0 - w1).abs() / 8.0);
    let d = d / (1.0 + lean * lean).sqrt();
    (if over > 0.0 { vec2(d.max(0.0), over).length() } else { d }, v)
}

/// The horny plates: how near the nearest seam is in plates, the chance of
/// this one, how high it swells, and how far a place is from its middle.
fn plates(m: Vec3) -> (f32, f32, f32, f32) {
    let x = m.x.clamp(188.0, 686.0);
    let [_, top, rim, wide, _] = along(DOME, x);
    let s = (688.0 - x) / 500.0;
    let up = ((rim - m.y) / (rim - top).max(1.0)).clamp(0.0, 1.0);
    let round = up.atan2((m.z / wide.max(1.0)).clamp(0.0, 1.2)) / std::f32::consts::FRAC_PI_2;
    let near = |a: f32| (a - a.round()).abs();
    // Eleven on the rim, four on each side, five along the ridge.
    let low = 0.30 + 0.02 * (s * 60.0).sin() * 0.3;
    let five = s * 5.0;
    let four = (s * 5.0 - 0.5).clamp(0.02, 3.98);
    // The plates of the ridge have six corners: their sides go out to the seams.
    let high = 0.735 - 0.055 * (1.0 - 2.0 * near(five + 0.5)) + 0.04 * (s - 0.5).abs();
    let (row, along_it, across, seam) = if round < low {
        let k = s * 11.0;
        (1.0, k, round / low, (near(k) * 1.0).min((low - round) * 3.2))
    } else if round < high {
        let t = (round - low) / (high - low);
        (2.0, four, t, (near(four) * 2.0).min((round - low) * 3.2).min((high - round) * 3.2))
    } else {
        (3.0, five, 0.5 + 0.5 * (round - high) / (1.0 - high), (near(five) * 2.0).min((round - high) * 3.2))
    };
    let own = crate::shape::hash(vec3(row, along_it.floor(), 2.0));
    let middle = vec2((along_it - along_it.floor() - 0.5).abs() * 2.0, if row > 2.5 { 2.0 * (1.0 - across) } else { (across - 0.62).abs() * 1.6 });
    let from = middle.x.max(middle.y).min(1.0);
    let swell = if row < 1.5 { 0.25 } else { 1.0 } * (1.0 - from * from);
    (seam, own, swell, from)
}

fn tortoise_shape(k: &Kind, m: Vec3, d: f32) -> f32 {
    let shell = dome(m);
    // Hollow at both ends, where neck and legs come out.
    let front = vec3((m.x - 660.0) / 118.0, (m.y - 398.0) / 66.0, m.z / 126.0).length();
    let rear = vec3((m.x - 205.0) / 88.0, (m.y - 432.0) / 58.0, m.z / 124.0).length();
    let room = (1.0 - front).max(1.0 - rear) * 60.0;
    let shell = cut(shell, -room, 6.0);
    // The bridge between the two shields.
    let (floor, _) = loft(FLOOR, m);
    let bridge = vec3((m.x - 408.0) / 96.0, (m.y - 440.0) / 40.0, m.z / 172.0);
    let bridge = (bridge.length() - 1.0) * 40.0;
    let floor = join(floor, bridge, 14.0);
    let mut d = d;
    if d < 40.0 {
        // The beak, the cheeks and the ears.
        d = join(d, limb(m, vec3(706.0, 352.0, 0.0), vec3(709.0, 368.0, 0.0), 6.5, 4.5), 8.0);
        d = join(d, limb(m, vec3(650.0, 360.0, 27.0), vec3(632.0, 366.0, 24.0), 14.0, 13.0), 10.0);
        d = join(d, limb(m, vec3(682.0, 327.0, 21.0), vec3(655.0, 325.0, 27.0), 6.0, 7.0), 8.0);
        // Loose skin of the neck.
        let fold = 1.4 * (m.x * 0.42 + 1.2 * noise(vec3(m.x * 0.05, m.y * 0.03, m.z * 0.03))).sin();
        d += fold * smooth(628.0, 610.0, m.x);
    }
    let _ = k;
    join(shell.min(floor), d, 3.0)
}

/// 0 on skin, 1 on the shell, 2 on the shield below.
fn tortoise_part(m: Vec3) -> u8 {
    let s = dome(m);
    let (f, _) = loft(FLOOR, m);
    let (b, _) = loft(TORTOISE.rings, m);
    if s < b.min(f) + 2.0 && s < 6.0 {
        1
    } else if f < b + 1.0 && f < 12.0 {
        2
    } else {
        0
    }
}

fn tortoise_dye(_: &Kind, at: &At) -> Dye {
    let m = vec3(at.q.x, at.q.y, at.q.z.abs());
    if at.leg < 0.5 {
        let part = tortoise_part(m);
        if part == 1 {
            let (seam, own, _, from) = plates(m);
            // Rings of growth, pale in the middle of each plate.
            let ring = 0.5 + 0.5 * ((from + 0.02 * noise(at.p * 90.0)) * 62.0).sin();
            let horn = vec3(0.092, 0.084, 0.070);
            let tan = vec3(0.180, 0.135, 0.085);
            let mut c = mix(horn, tan, 0.30 + 0.35 * noise(at.p * 28.0) + 0.30 * (own - 0.5));
            c = mix(c, vec3(0.170, 0.155, 0.130), 0.6 * smooth(0.5, 0.1, from));
            c *= 0.80 + 0.28 * ring * smooth(0.15, 0.4, from);
            c = mix(c, vec3(0.050, 0.038, 0.026), 0.75 * smooth(0.055, 0.0, seam));
            let dust = smooth(0.0, 0.5, noise(at.p * 60.0) + 0.3 * noise(at.p * 300.0));
            c = mix(c, vec3(0.250, 0.205, 0.150), 0.22 * dust);
            return Dye { colour: c * vec3(0.56, 0.56, 0.60), wet: 0.26, thin: 0.0, fur: 0.0 };
        }
        if part == 2 {
            let c = mix(vec3(0.260, 0.180, 0.085), vec3(0.120, 0.082, 0.045), 0.5 + 0.6 * noise(at.p * 45.0));
            return Dye { colour: c * vec3(0.56, 0.56, 0.60), wet: 0.22, thin: 0.0, fur: 0.0 };
        }
    }
    let (size, _) = tortoise_scale(at);
    let (high, own) = beads(at.p, size, 1.0);
    let head = smooth(612.0, 640.0, m.x) * (1.0 - at.leg);
    let skin = vec3(0.165, 0.125, 0.082);
    let scale = mix(vec3(0.070, 0.064, 0.052), vec3(0.135, 0.108, 0.072), own);
    // Each scale of the leg is dark in its middle and yellow round it.
    let mut c = mix(skin * 1.15, scale, smooth(0.15, 0.6, high) * (0.35 + 0.65 * at.leg.max(head)));
    c *= 0.60 + 0.45 * high;
    c = mix(c, vec3(0.225, 0.120, 0.058), 0.6 * smooth(630.0, 600.0, m.x) * (1.0 - at.leg));
    Dye { colour: c * vec3(0.56, 0.56, 0.60), wet: 0.14, thin: 0.0, fur: 0.0 }
}

fn tortoise_scale(at: &At) -> (f32, f32) {
    // Large on the front of the forearm, small on neck and thigh.
    let arm = if at.hind { 0.30 } else { smooth(0.5, 1.3, at.down) } * at.leg;
    let head = smooth(618.0, 650.0, at.q.x) * (1.0 - at.leg);
    (0.0024 + 0.0072 * arm + 0.0026 * head, arm.max(0.7 * head))
}

fn tortoise_grain(_: &Kind, at: &At) -> f32 {
    let m = vec3(at.q.x, at.q.y, at.q.z.abs());
    if at.leg < 0.5 {
        let part = tortoise_part(m);
        if part == 1 {
            let (seam, _, _, from) = plates(m);
            let ring = ((from + 0.02 * noise(at.p * 90.0)) * 62.0).sin();
            return 0.000_30 * ring * smooth(0.12, 0.4, from) * smooth(0.0, 0.1, seam)
                + 0.000_25 * noise(at.p * 260.0)
                - 0.0010 * smooth(0.05, 0.0, seam);
        }
        if part == 2 {
            return 0.000_25 * noise(at.p * 200.0);
        }
    }
    let (size, big) = tortoise_scale(at);
    let (high, own) = beads(at.p, size, 1.0);
    size * high * (0.09 + 0.12 * big) * (0.8 + 0.4 * own) + 0.0001 * noise(at.p * 700.0)
}
