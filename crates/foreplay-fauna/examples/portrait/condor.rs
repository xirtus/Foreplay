//! A California condor turning on rising air, in millimetres. In its own frame
//! it looks along +z and its left is +x. The plan of the wings, the white
//! under them and the head are measured from photographs (iNaturalist, CC0 and
//! CC BY; nothing of them is in here but the measures).

use crate::down::{BARB, fluff};
use crate::macaw::{hash, noise as spots, quilt, tube};
use crate::otter::{both, cut, egg, flow, join, limb, nets, noise, slope};
use crate::toucan::trail;
use crate::trace::{Corner, Matter, Rng, Tri};
use crate::{FUR, corner, hair, sheet, smooth};
use bevy_math::{Mat3, Quat, Vec2, Vec3, vec2, vec3};
use foreplay_fauna::{Feather3, Loft, Slice, Vane, coat};
use std::f32::consts::{PI, TAU};

const SKIN: u16 = 2;
const HORN: u16 = 3;
const FACE: u16 = 4;
const LEG: u16 = 5;
const CLAW: u16 = 6;
const HIDE: u16 = 7;
const EYE: u16 = 8;
const PLUME: u16 = 64;

const DOWNY: u8 = 0;
const RUFF: u8 = 1;
const TAIL: u8 = 2;
const HAND: u8 = 3;
const ARM: u8 = 4;
const COVERT: u8 = 5;
const LINING: u8 = 6;

const BLACK: Vec3 = vec3(0.0105, 0.0095, 0.0090);
const WHITE: Vec3 = vec3(0.70, 0.67, 0.61);

/// Height of a line at `x`.
fn level(line: &[[f32; 2]], x: f32) -> f32 {
    let k = line
        .windows(2)
        .position(|w| x < w[1][0])
        .unwrap_or(line.len() - 2);
    let [a, b] = [line[k], line[k + 1]];
    let t = ((x - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    a[1] + (b[1] - a[1]) * t
}

/// Front edge of the arm, by the way out from the shoulder.
const FRONT: &[[f32; 2]] = &[
    [-40.0, 60.0],
    [60.0, 26.0],
    [200.0, 2.0],
    [450.0, -20.0],
    [640.0, -38.0],
    [740.0, -42.0],
    [850.0, -26.0],
    [930.0, 4.0],
    [1000.0, 44.0],
];
/// How far back the coverts reach, below and above.
const LOW: &[[f32; 2]] = &[
    [-40.0, 330.0],
    [120.0, 318.0],
    [300.0, 262.0],
    [600.0, 196.0],
    [800.0, 160.0],
    [930.0, 128.0],
    [1000.0, 92.0],
];
const HIGH: &[[f32; 2]] = &[
    [-40.0, 285.0],
    [300.0, 262.0],
    [700.0, 205.0],
    [900.0, 165.0],
    [1000.0, 110.0],
];
/// Flesh of the arm, half its height.
const THICK: &[[f32; 2]] = &[
    [-40.0, 40.0],
    [120.0, 34.0],
    [400.0, 23.0],
    [740.0, 14.0],
    [1000.0, 5.0],
];

const WRIST: f32 = 740.0;

struct Wing {
    side: f32,
}

impl Wing {
    /// The sheet through the middle of the wing, `y` back from the shoulder.
    fn mid(&self, x: f32, y: f32) -> Vec3 {
        let hollow = 26.0 * smooth(-60.0, 130.0, y) - 0.000_16 * y * y;
        let rise = 0.05 * x + 0.000_13 * (x - 420.0).max(0.0).powi(2)
            - 16.0 * smooth(300.0, 720.0, x) * smooth(1100.0, 760.0, x);
        // The rear edge gives way where the load is.
        let give = 0.055 * (y - 150.0).max(0.0) * smooth(80.0, 700.0, x);
        vec3(
            self.side * (72.0 + x),
            36.0 + hollow + rise + give,
            -78.0 - y,
        )
    }

    /// The skin: `s` from the front edge round to the back, above when more
    /// than nothing and below when less.
    fn skin(&self, x: f32, s: f32) -> Vec3 {
        let y = s.abs();
        let t = (y / 240.0).min(1.0);
        let fat = (level(THICK, x) * 2.6 * t.sqrt() * (1.0 - t)).max(1.0 * (y * 0.1).min(1.0));
        self.mid(x, level(FRONT, x) + y) + Vec3::Y * fat * s.signum()
    }

    fn out(&self, x: f32, s: f32) -> Vec3 {
        let s = if s.abs() < 3.0 { 3.0 * s.signum() } else { s };
        let (e, d) = (6.0, 1.5);
        let n = (self.skin(x + e, s) - self.skin(x - e, s))
            .cross(self.skin(x, s + d) - self.skin(x, s - d))
            .normalize_or(Vec3::Y);
        if n.y * s.signum() < 0.0 { -n } else { n }
    }
}

/// Which way feathers point: from straight out to straight back.
fn fan(x: f32) -> f32 {
    1.60 - 0.10 * smooth(0.0, 600.0, x) - 1.05 * smooth(690.0, 1010.0, x)
}

/// A feather of the wing.
struct Laid {
    feather: Feather3,
    /// Out from the shoulder, and round the skin or back from the front edge.
    root: Vec2,
    way: f32,
    curve: f32,
    high: [f32; 2],
    tilt: f32,
    /// How much the air bends its tip up, and how much narrower it is there.
    flex: f32,
    notch: f32,
}

impl Laid {
    fn grid(&self, w: &Wing, across: usize, rows: usize) -> Vec<Corner> {
        let f = &self.feather.vane;
        let quill = matches!(self.feather.kind, HAND | ARM);
        let face = self.root.y.signum();
        let mut grid = Vec::with_capacity((rows + 1) * (across + 1));
        let mut p = self.root;
        let step = f.long / rows as f32;
        for j in 0..=rows {
            let v = j as f32 / rows as f32;
            let a = self.way + self.curve * v;
            let (to, lead) = (vec2(a.cos(), a.sin()), vec2(a.sin(), -a.cos()));
            for i in 0..=across {
                let u = i as f32 / across as f32 * 2.0 - 1.0;
                let half = f.half[usize::from(u > 0.0)] * (0.35 + 0.65 * smooth(-0.1, 0.3, v));
                let slim =
                    1.0 - self.notch * smooth(0.36, 0.52, v) * if u > 0.0 { 0.6 } else { 1.0 };
                let q = p + lead * (u * half * slim);
                let h = self.high[0]
                    + (self.high[1] - self.high[0]) * v
                    + self.tilt * u * smooth(0.0, 0.25, v)
                    + self.feather.dome * (1.0 - u * u) * half * slim
                    + self.flex * v * v;
                let at = if quill {
                    w.mid(q.x, q.y) + Vec3::Y * h
                } else {
                    // Walk the skin; `s` runs back on either face.
                    let s = face * (self.root.y.abs() + (q.y - self.root.y)).max(1.0);
                    w.skin(q.x, s) + w.out(q.x, s) * h
                };
                grid.push(Corner {
                    p: at,
                    n: Vec3::ZERO,
                    colour: Vec3::ZERO,
                    uv: vec2(u * half, v * f.long),
                });
            }
            p += to * step;
        }
        grid
    }
}

fn vane(long: f32, half: f32, loose: f32) -> Vane {
    Vane {
        long,
        half: [half; 2],
        tip: 0.5,
        pitch: 0.75,
        slant: 1.2,
        loose,
        shaft: 0.25 + 0.0055 * long,
        down: 0.12,
    }
}

fn plume(root: Vec2, kind: u8, vane: Vane, rise: [f32; 2], seed: u64) -> Feather3 {
    Feather3 {
        vane,
        root,
        aim: 0.0,
        rise,
        sunk: false,
        dome: 0.08,
        kind,
        seed,
    }
}

fn wing(side: f32) -> Vec<Laid> {
    let mut all = Vec::new();
    let own = if side > 0.0 { 0 } else { 1 << 20 };
    let luck = |a: u64, k: f32| hash((a + own / 1000) as f32 * 0.0137, k) - 0.5;
    // Ten of the hand, spread like fingers.
    let hand = [
        385.0, 402.0, 428.0, 466.0, 512.0, 556.0, 588.0, 596.0, 566.0, 478.0,
    ];
    for (i, long) in hand.into_iter().enumerate() {
        let t = i as f32 / 9.0;
        let half = 45.0 - 8.0 * t;
        let mut f = vane(long * (1.0 + 0.03 * luck(i as u64, 1.0)), half, 0.10);
        // The narrow vane meets the air.
        f.half = [half, half * (0.72 - 0.30 * t)];
        f.tip = 0.30 - 0.06 * t;
        f.slant = 1.6;
        f.down = 0.02;
        let x = WRIST - 10.0 + 215.0 * t;
        let mut feather = plume(Vec2::ZERO, HAND, f, [0.0; 2], 300 + i as u64 + own);
        feather.dome = 0.10;
        all.push(Laid {
            feather,
            root: vec2(x, level(FRONT, x) + 52.0 - 26.0 * t),
            way: 1.47 - 1.30 * t.powf(0.95) + 0.035 * luck(i as u64, 2.0),
            curve: 0.05 + 0.17 * t,
            high: [-2.0, -2.0 + 6.0 * t],
            tilt: 3.5,
            flex: 24.0 + 118.0 * t.powf(1.5),
            notch: 0.42 * smooth(0.10, 0.45, t),
        });
    }
    // Twenty-two of the arm, one worn short.
    for i in 0..22u64 {
        let k = i as f32;
        let x = WRIST - 36.0 - 34.5 * k;
        let worn = if i == 5 { 0.90 } else { 1.0 };
        let long = (372.0 - 1.0 * k + 26.0 * smooth(6.0, 16.0, k)) * worn;
        let mut f = vane(long * (1.0 + 0.05 * luck(40 + i, 1.0)), 39.0, 0.14);
        f.half[1] = 27.0;
        f.tip = 0.17;
        f.slant = 1.4;
        f.down = 0.02;
        let mut feather = plume(Vec2::ZERO, ARM, f, [0.0; 2], 340 + i + own);
        feather.dome = 0.07;
        all.push(Laid {
            feather,
            root: vec2(x, level(FRONT, x) + 92.0 + 1.0 * k),
            way: 1.49 + 0.012 * k + 0.03 * luck(40 + i, 2.0),
            curve: 0.05,
            high: [0.0, 0.0],
            tilt: 3.5,
            flex: 9.0 + 6.0 * luck(40 + i, 3.0),
            notch: 0.0,
        });
    }
    for (kind, face, reach) in [(COVERT, 1.0f32, HIGH), (LINING, -1.0, LOW)] {
        let rows: [(f32, f32); 9] = [
            (150.0, 1.0),
            (118.0, 0.80),
            (90.0, 0.64),
            (70.0, 0.51),
            (54.0, 0.40),
            (42.0, 0.30),
            (34.0, 0.215),
            (28.0, 0.15),
            (24.0, 0.095),
        ];
        for (row, (long, to)) in rows.into_iter().enumerate() {
            let half = long * (0.128 + 0.016 * row as f32);
            let gap = half * 1.05;
            let count = (1030.0 / gap) as usize;
            for i in 0..count {
                let me = 1000 * (row as u64 + 1) + i as u64 + u64::from(face > 0.0) * 40_000;
                let x = -36.0 + gap * (i as f32 + 0.5 * (row % 2) as f32 + 0.35 * luck(me, 1.0));
                let far = smooth(620.0, 1000.0, x);
                let long = long * (1.0 - 0.38 * far) * (1.0 + 0.16 * luck(me, 2.0));
                let end = level(reach, x) * to * (1.0 + 0.13 * luck(me, 7.0));
                let mut f = vane(
                    long,
                    half * (1.0 - 0.25 * far) * (1.0 + 0.2 * luck(me, 8.0)),
                    0.6,
                );
                f.down = 0.10;
                f.tip = 0.55;
                let mut feather = plume(Vec2::ZERO, kind, f, [0.0; 2], me + own);
                feather.dome = 0.06;
                let k = row as f32;
                let high = [1.0 + 1.1 * k, 1.8 + 1.15 * k].map(|h| h + 1.6 * luck(me, 3.0));
                let root = (end - long * fan(x).sin()).max(3.0);
                all.push(Laid {
                    feather,
                    root: vec2(x, root * face),
                    way: fan(x) + 0.14 * luck(me, 4.0),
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

fn trunk() -> Loft {
    let s = |y: f32, z: f32, up: f32, down: f32, wide: f32| Slice {
        at: vec3(0.0, y, z),
        up,
        down,
        wide,
    };
    Loft::new(
        &[
            s(14.0, 34.0, 40.0, 42.0, 40.0),
            s(12.0, 0.0, 53.0, 56.0, 56.0),
            s(10.0, -50.0, 70.0, 82.0, 82.0),
            s(8.0, -120.0, 78.0, 104.0, 108.0),
            s(6.0, -210.0, 76.0, 108.0, 114.0),
            s(4.0, -310.0, 66.0, 92.0, 101.0),
            s(4.0, -410.0, 50.0, 68.0, 80.0),
            s(6.0, -500.0, 32.0, 44.0, 58.0),
            s(10.0, -580.0, 15.0, 22.0, 48.0),
            s(12.0, -680.0, 6.0, 8.0, 84.0),
            s(14.0, -980.0, 4.0, 4.0, 215.0),
        ],
        Vec3::Y,
    )
}

/// The bare skin over the full crop, less than 1 inside.
fn crop(a: f32, r: f32) -> f32 {
    let x = (PI - r.abs()) * 92.0;
    vec2((a - 128.0) / 66.0, x / 39.0).length() + 0.10 * spots(vec2(a * 0.05, r * 4.0))
}

fn dress(body: &Loft) -> Vec<Feather3> {
    let mut all = coat(body, 7, [2.0, 640.0], |a, r, _| {
        if crop(a, r) < 1.0 {
            return None;
        }
        let ruff = smooth(88.0, 58.0, a);
        let long =
            58.0 + 22.0 * smooth(60.0, 240.0, a) + 26.0 * ruff + 30.0 * smooth(480.0, 600.0, a);
        let kind = if ruff > 0.5 { RUFF } else { DOWNY };
        let half = long * (0.21 - 0.10 * ruff);
        let mut f = vane(long, half, 0.75);
        f.tip = 0.7 + 0.25 * ruff;
        let lift = hash(a * 0.37, r * 3.1);
        let mut one = plume(
            vec2(a, r),
            kind,
            f,
            [2.0 + 5.0 * ruff, 3.0 + (8.0 + 26.0 * lift) * ruff],
            1,
        );
        one.sunk = true;
        one.aim = 0.30 * (lift - 0.5) * (0.5 + ruff);
        Some(one)
    });
    for side in [1.0f32, -1.0] {
        for i in 0..6u64 {
            let k = i as f32 + 0.5;
            let mut f = vane(372.0 - 1.3 * k * k, 38.0, 0.14);
            f.half = if side > 0.0 {
                [40.0, 27.0]
            } else {
                [27.0, 40.0]
            };
            f.tip = 0.17;
            f.slant = 1.4;
            f.down = 0.03;
            let mut one = plume(
                vec2(590.0, side * 0.175 * k),
                TAIL,
                f,
                [3.0 - 0.5 * k, 2.0],
                700 + i * 2 + u64::from(side > 0.0),
            );
            one.dome = 0.05;
            all.push(one);
        }
    }
    all
}

/// Head: where it is, and how it is turned. In its own frame it looks along
/// X with its crown at Y; the eyes lie at nothing.
struct Head {
    at: Vec3,
    turn: Quat,
}

const LOOK: Vec3 = vec3(0.0, 0.0, 25.5);
const BALL: f32 = 8.6;

/// Height of the line of the mouth.
fn mouth(x: f32) -> f32 {
    level(
        &[
            [18.0, -25.0],
            [34.0, -21.5],
            [58.0, -20.0],
            [76.0, -20.5],
            [92.0, -25.0],
        ],
        x,
    )
}

fn horn(q: Vec3) -> f32 {
    let m = both(q);
    let slim = vec3(m.x, m.y, m.z * 1.35);
    // One bow from the skin down into the hook.
    let bow = [
        (54.0, -6.0, 16.6),
        (66.0, -7.4, 15.2),
        (76.0, -11.0, 12.8),
        (84.0, -16.8, 9.8),
        (89.5, -24.5, 6.6),
        (92.2, -33.0, 3.8),
        (92.4, -42.0, 1.0),
    ];
    let mut up = f32::MAX;
    for w in bow.windows(2) {
        let [a, b] = [w[0], w[1]];
        let part = limb(slim, vec3(a.0, a.1, 0.0), vec3(b.0, b.1, 0.0), a.2, b.2);
        up = join(up.min(1e3), part, 2.5);
    }
    // The upper one ends at the mouth, but for its hook.
    let under = (q.y - mouth(q.x)).max(q.x - 85.0 - 0.10 * (q.y + 20.0));
    up = -join(-up, under, 1.6);
    let low = limb(
        slim,
        vec3(50.0, -28.5, 0.0),
        vec3(79.0, -28.0, 0.0),
        9.5,
        6.4,
    )
    .max(q.y - mouth(q.x) + 1.1);
    up.min(low) * 0.74
}

fn face(q: Vec3) -> f32 {
    let m = both(q);
    let mut d = egg(m - vec3(-24.0, 1.0, 0.0), vec3(49.0, 39.0, 33.5));
    d = join(
        d,
        egg(m - vec3(8.0, 4.0, 0.0), vec3(40.0, 27.0, 25.0)),
        18.0,
    );
    // The snout, flat at the sides, high at the nostrils.
    let slim = vec3(m.x, m.y, m.z * 1.22);
    d = join(
        d,
        limb(
            slim,
            vec3(18.0, -2.0, 0.0),
            vec3(41.0, -4.0, 0.0),
            24.0,
            19.0,
        ),
        12.0,
    );
    d = join(
        d,
        egg(m - vec3(38.0, 5.5, 0.0), vec3(16.0, 12.5, 13.0)),
        7.0,
    );
    // Jaw and the soft folds behind the mouth.
    d = join(
        d,
        limb(
            slim,
            vec3(-10.0, -22.0, 0.0),
            vec3(44.0, -28.0, 0.0),
            21.0,
            11.0,
        ),
        9.0,
    );
    d = join(
        d,
        egg(m - vec3(20.0, -18.0, 17.0), vec3(15.0, 10.5, 7.5)),
        6.0,
    );
    d = join(
        d,
        limb(
            m,
            vec3(-38.0, -20.0, 0.0),
            vec3(-92.0, -44.0, 0.0),
            33.0,
            42.0,
        ),
        24.0,
    );
    // Brow, and the hollow round the eye.
    d = cut(
        d,
        egg(m - LOOK - vec3(1.0, 0.0, 2.0), vec3(13.0, 10.5, 5.0)),
        6.0,
    );
    d = join(
        d,
        limb(m, vec3(-9.0, 11.0, 24.0), vec3(13.0, 9.5, 22.5), 3.6, 2.6),
        6.0,
    );
    // Folds of loose skin.
    let snout = smooth(8.0, 26.0, m.x);
    let neck = smooth(-38.0, -62.0, m.x + 0.4 * m.y);
    let w = q + flow(q * 0.05) * 7.0;
    let fold = |p: Vec3| (1.0 - noise(p).abs() * 1.6).max(0.0).powi(3);
    let across = fold(vec3(w.x * 0.21, w.y * 0.050, w.z * 0.050));
    let along = fold(vec3(w.x * 0.045 + 9.0, w.y * 0.19, w.z * 0.13));
    let ring = fold(vec3((w.x + 0.5 * w.y) * 0.24, w.y * 0.03, w.z * 0.035) + 20.0);
    d += 1.15 * across * snout + 0.75 * along * (1.0 - snout) * (1.0 - neck) + 1.5 * ring * neck;
    d += 0.16 * noise(q * 0.65);
    let eye = (m - LOOK).length();
    // Rings of lid.
    d -= 1.0 * smooth(4.0, 0.0, (eye - 12.0).abs()) * (0.6 + 0.4 * ((eye - 9.0) * 2.0).cos());
    d = cut(d, eye - BALL * 1.03, 1.2);
    // Nostril, straight through; ear; mouth.
    d = cut(
        d,
        limb(m, vec3(42.0, 6.0, 22.0), vec3(48.0, 4.5, 0.0), 3.3, 2.6),
        2.0,
    );
    d = cut(
        d,
        limb(
            m,
            vec3(-42.0, -3.0, 40.0),
            vec3(-39.0, -4.0, 22.0),
            4.6,
            3.0,
        ),
        3.5,
    );
    let gape = (q.y - mouth(q.x)).abs() - 0.7 + 3.0 * smooth(26.0, 17.0, q.x);
    cut(d, gape.max(16.0 - m.z * 0.25 - q.x), 1.4) * 0.72
}

/// Colour of the bare skin.
fn blush(q: Vec3) -> Vec3 {
    let m = both(q);
    let blot = noise(q * 0.085) + 0.5 * noise(q * 0.23) + 0.3 * noise(q * 0.7);
    let orange = vec3(0.70, 0.225, 0.085);
    let pink = vec3(0.60, 0.170, 0.135);
    let mut c = orange.lerp(pink, smooth(-0.5, 0.7, blot + 0.02 * -m.x));
    // Yellower at the chin and round the eye, violet before it.
    c = c.lerp(
        vec3(0.76, 0.36, 0.075),
        0.75 * smooth(-12.0, -34.0, m.y) * smooth(-20.0, 20.0, m.x),
    );
    let eye = (m - LOOK).length();
    c = c.lerp(vec3(0.78, 0.30, 0.050), 0.7 * smooth(17.0, 10.0, eye));
    let sore = smooth(
        1.2,
        0.3,
        ((m - vec3(17.0, -3.0, 22.0)) / vec3(13.0, 11.0, 9.0)).length(),
    );
    c = c.lerp(vec3(0.20, 0.050, 0.075), 0.75 * sore * (0.8 + 0.3 * blot));
    let neck = smooth(-44.0, -78.0, m.x + 0.4 * m.y + 6.0 * blot);
    c = c.lerp(vec3(0.44, 0.155, 0.185), 0.85 * neck);
    c * (1.0 + 0.16 * blot)
}

/// Where the short black bristles stand.
fn brow(q: Vec3) -> f32 {
    let m = both(q);
    let d = ((m - vec3(19.0, 20.0, 0.0)) / vec3(24.0, 17.0, 24.0)).length();
    smooth(1.08, 0.75, d + 0.12 * noise(q * 0.2))
}

pub struct Condor {
    pub tris: Vec<Tri>,
    feathers: Vec<Feather3>,
    head: Head,
    /// Where it hangs in the air, and how it leans into its turn.
    turn: Quat,
}

impl Condor {
    pub fn new(cell: f32, turn: Quat, rng: &mut Rng) -> Self {
        let body = trunk();
        let mut tris = Vec::new();
        sheet(&mut tris, HIDE, 160, 260, |u, v| {
            let (a, r) = (1.0 + v * 640.0, u * TAU - PI);
            let n = body.out(a, r);
            let bare = smooth(1.12, 0.95, crop(a, r));
            let full = 9.0 * smooth(1.2, 0.2, crop(a, r));
            let mut c = corner(body.at(a, r) + n * full, n, BLACK);
            c.colour = BLACK.lerp(vec3(0.52, 0.135, 0.120), bare);
            c.uv = vec2(a, r * 90.0);
            c
        });
        let mut kept: Vec<Feather3> = Vec::new();
        for mut f in dress(&body) {
            let tint = 0.8 + 0.5 * hash(f.seed as f32 * 0.37 % 97.0, 5.0);
            if matches!(f.kind, DOWNY | RUFF) {
                let many = if f.kind == RUFF { 26 } else { 44 };
                fluff(
                    &mut tris,
                    &f,
                    &body,
                    16.0,
                    many,
                    |v, _| BLACK * tint * (0.7 + 0.7 * v),
                    rng,
                );
                f.rise[0] -= 0.4;
            }
            let rows = (f.vane.long / 9.0).clamp(7.0, 44.0) as usize;
            let mut grid = Vec::with_capacity((rows + 1) * 9);
            f.grid(&body, 8, rows, |p, uv| {
                grid.push(Corner {
                    p,
                    n: Vec3::ZERO,
                    colour: Vec3::ZERO,
                    uv,
                });
            });
            quilt(&mut tris, grid, 8, rows, PLUME + kept.len() as u16);
            kept.push(f);
        }
        for side in [1.0f32, -1.0] {
            let w = Wing { side };
            sheet(&mut tris, HIDE, 120, 260, |u, v| {
                let x = -36.0 + 1010.0 * v;
                let s = (2.0 * u - 1.0) * 236.0 * (1.0 - 0.4 * v);
                let mut c = corner(w.skin(x, s), w.out(x, s), BLACK);
                if s < 0.0 {
                    c.colour = BLACK.lerp(WHITE * 0.8, lining(x, -s));
                }
                c.uv = vec2(x, s);
                c
            });
            for laid in wing(side) {
                let rows = (laid.feather.vane.long / 8.0).clamp(7.0, 60.0) as usize;
                let grid = laid.grid(&w, 8, rows);
                let mut f = laid.feather;
                f.root = laid.root;
                quilt(&mut tris, grid, 8, rows, PLUME + kept.len() as u16);
                kept.push(f);
            }
            leg(&mut tris, side);
        }
        println!("{} feathers", kept.len());
        let head = Head {
            at: vec3(0.0, 34.0, 104.0),
            // The body leans into the turn; the head stays nearly level.
            turn: {
                let ahead = (turn * Vec3::Z).with_y(-0.16);
                let x = (turn.inverse() * ahead)
                    .normalize()
                    .lerp(Vec3::Z, 0.25)
                    .normalize();
                let up = Vec3::Y.lerp(turn.inverse() * Vec3::Y, 0.85);
                let y = (up - x * up.dot(x)).normalize();
                Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y)))
            },
        };
        skull(&mut tris, &head, cell, rng);
        for t in &mut tris {
            for c in &mut t.c {
                c.p = turn * c.p;
                c.n = turn * c.n;
                if t.kind >= PLUME {
                    c.colour = turn * c.colour;
                }
            }
        }
        Self {
            tris,
            feathers: kept,
            head,
            turn,
        }
    }

    /// A place of the head in the world.
    pub fn face(&self, q: Vec3) -> Vec3 {
        self.turn * (self.head.at + self.head.turn * q)
    }

    /// A place of the left wing in the world.
    pub fn wing(&self, x: f32, s: f32) -> Vec3 {
        self.turn * Wing { side: 1.0 }.skin(x, s)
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
        if kind >= PLUME {
            let f = &self.feathers[usize::from(kind - PLUME)];
            let b = f.look(c.uv.x, c.uv.y, fine)?;
            let own = hash(f.seed as f32 * 0.37 % 97.0, 5.0);
            let mut colour = dye(f, b.u, c.uv.x, own);
            if b.shaft > 0.0 && matches!(f.kind, HAND | ARM | TAIL) {
                colour = colour.lerp(vec3(0.15, 0.125, 0.10), 0.55 * (1.0 - 0.8 * b.u));
            }
            colour *= b.shade;
            let along = c.n.cross(c.colour).normalize_or(Vec3::Y);
            let n = (c.n + c.colour * b.lean.x + along * b.lean.y).normalize();
            let (rough, gloss) = match f.kind {
                RUFF => (0.36, 0.045),
                DOWNY => (0.55, 0.025),
                LINING => (0.60, 0.020),
                _ => (0.42, 0.036),
            };
            return make(colour, colour * 0.55, rough, gloss, n);
        }
        let q = self.head.turn.inverse() * (self.turn.inverse() * c.p - self.head.at);
        let near = smooth(0.9, 0.15, fine);
        match kind {
            BARB => make(c.colour, c.colour * 0.5, 0.45, 0.030, c.n),
            FUR => make(c.colour, c.colour * 0.3, 0.45, 0.03, c.n),
            HIDE => make(c.colour, c.colour * 0.1, 0.6, 0.03, c.n),
            FACE | SKIN => {
                // Pores and small creases.
                let bump = flow(q * 1.5) * 0.22 + flow(q * vec3(3.4, 5.2, 5.2)) * 0.16;
                let scurf = smooth(0.42, 0.85, noise(q * 0.9) + 0.4 * noise(q * 2.7));
                let colour = c.colour.lerp(vec3(0.62, 0.50, 0.44), 0.28 * scurf * near);
                make(
                    colour,
                    colour * vec3(0.30, 0.12, 0.08),
                    0.50,
                    0.034,
                    (c.n + self.turn * (self.head.turn * bump) * near).normalize(),
                )
            }
            HORN => {
                let line = noise(vec3(q.x * 0.12, q.y * 0.9, q.z * 0.5));
                let worn = noise(q * 0.35);
                let colour = vec3(0.20, 0.185, 0.175)
                    .lerp(
                        vec3(0.50, 0.44, 0.36),
                        smooth(70.0, 92.0, q.x - 0.4 * q.y - 8.0),
                    )
                    .lerp(vec3(0.070, 0.068, 0.072), smooth(-0.1, 0.8, worn) * 0.6)
                    * (1.0 + 0.14 * line);
                make(
                    colour,
                    colour * 0.08,
                    0.34 + 0.08 * worn,
                    0.045,
                    (c.n + self.turn * (self.head.turn * flow(q * vec3(0.4, 1.6, 1.0))) * 0.07)
                        .normalize(),
                )
            }
            LEG => {
                let plate = (c.uv.y / 6.5).fract();
                let seam = smooth(0.0, 0.16, plate) * smooth(1.0, 0.84, plate);
                let bead = spots(vec2(c.uv.x * 20.0, c.uv.y * 0.5));
                let skin = vec3(0.50, 0.41, 0.335) * (0.9 + 0.2 * bead);
                make(
                    (skin * 0.45).lerp(skin, seam),
                    Vec3::ZERO,
                    0.55,
                    0.03,
                    (c.n + Vec3::splat(0.1 * bead)).normalize(),
                )
            }
            CLAW => make(vec3(0.035, 0.031, 0.029), Vec3::ZERO, 0.35, 0.045, c.n),
            _ => {
                let m = both(q) - LOOK;
                let to = vec3(0.30, 0.03, 0.95).normalize();
                let a = m.normalize_or(to).dot(to).clamp(-1.0, 1.0).acos();
                let ray = noise(m.normalize_or(to) * 16.0);
                let red = vec3(0.25, 0.022, 0.013) * (1.0 + 0.4 * ray);
                let colour = red
                    .lerp(vec3(0.62, 0.13, 0.035), smooth(0.62, 0.50, a) * 0.5)
                    .lerp(Vec3::splat(0.004), smooth(0.47, 0.44, a))
                    .lerp(vec3(0.030, 0.012, 0.010), smooth(0.98, 1.08, a));
                make(colour, Vec3::ZERO, 0.05, 0.042, c.n)
            }
        }
    }
}

/// How white the wing is below, `s` back from its front edge.
fn lining(x: f32, s: f32) -> f32 {
    let ragged = 9.0 * spots(vec2(x * 0.05, s * 0.06)) + 5.0 * spots(vec2(x * 0.17, s * 0.13));
    let from = level(
        &[
            [-40.0, 74.0],
            [150.0, 66.0],
            [500.0, 60.0],
            [760.0, 64.0],
            [900.0, 78.0],
        ],
        x,
    );
    smooth(-6.0, 8.0, s - from + ragged) * smooth(965.0, 905.0, x + 2.0 * ragged)
}

fn dye(f: &Feather3, u: f32, x: f32, own: f32) -> Vec3 {
    let tone = 0.75 + 0.5 * own;
    match f.kind {
        LINING => {
            let at = f.root.y.abs() + 0.6 * f.vane.long;
            let white = lining(f.root.x, at);
            // Some are dusky, some have a dark shaft streak or tip.
            let dusk = smooth(0.85, 0.97, own) * 0.40;
            let streak = smooth(2.2, 0.6, x.abs()) * smooth(0.55, 0.8, own) * 0.6;
            let clean = WHITE * (0.86 + 0.18 * own);
            BLACK.lerp(clean.lerp(vec3(0.12, 0.10, 0.085), dusk.max(streak)), white)
        }
        COVERT => {
            // The longest above wear pale tips: the bar across the wing.
            let bar = if f.vane.long > 100.0 { 0.16 } else { 0.03 };
            let brown = vec3(0.020, 0.0165, 0.0145) * tone;
            brown.lerp(vec3(0.42, 0.39, 0.35), bar * smooth(0.80, 0.95, u) * 2.0)
        }
        // Silver bloom on the feathers of the arm.
        ARM => vec3(0.0235, 0.0215, 0.0210) * tone,
        HAND => vec3(0.0205, 0.0178, 0.0165) * tone * (1.0 - 0.25 * smooth(0.5, 0.9, u)),
        _ => BLACK * tone,
    }
}

fn skull(tris: &mut Vec<Tri>, head: &Head, cell: f32, rng: &mut Rng) {
    let put =
        |q: Vec3, n: Vec3, colour: Vec3| corner(head.at + head.turn * q, head.turn * n, colour);
    let skin = nets(
        vec3(-112.0, -92.0, -52.0),
        vec3(80.0, 46.0, 52.0),
        cell,
        &face,
    );
    let own: Vec<Corner> = skin
        .p
        .iter()
        .map(|&q| {
            let n = slope(&face, q, cell * 0.8);
            put(
                q,
                n,
                blush(q).lerp(vec3(0.030, 0.018, 0.018), 0.8 * brow(q)),
            )
        })
        .collect();
    for t in &skin.tris {
        tris.push(Tri {
            c: t.map(|i| own[i]),
            kind: FACE,
        });
        let q = skin.p[t[0]];
        // Black bristles on the brow, thin fuzz elsewhere.
        let many = 0.40 * brow(q) + 0.004;
        if q.x > -80.0 && rng.next() < many * (cell / 0.7).powi(2) {
            let n = skin.n[t[0]];
            let way = (vec3(-0.8, 0.1, 0.0) + n * 0.7 + flow(q * 0.3) * 0.35).normalize();
            let long = (3.0 + 4.0 * rng.next()) * (0.55 + 0.45 * brow(q));
            hair(
                tris,
                own[t[0]].p,
                head.turn * way * long,
                head.turn * -n * long * 0.25,
                0.10,
                [vec3(0.010, 0.009, 0.009); 2],
                rng,
            );
        }
    }
    let skin = nets(
        vec3(38.0, -50.0, -24.0),
        vec3(104.0, 18.0, 24.0),
        cell,
        &horn,
    );
    for t in &skin.tris {
        let c = t.map(|i| put(skin.p[i], slope(&horn, skin.p[i], cell * 0.8), Vec3::ONE));
        tris.push(Tri { c, kind: HORN });
    }
    for side in [1.0f32, -1.0] {
        let at = LOOK * vec3(1.0, 1.0, side);
        sheet(tris, EYE, 80, 60, |u, v| {
            let d = vec3(
                (u * TAU).cos() * (v * PI).sin(),
                (v * PI).cos(),
                (u * TAU).sin() * (v * PI).sin(),
            );
            put(at + d * BALL, d, Vec3::ONE)
        });
    }
}

/// A leg drawn in under the tail, its toes together.
fn leg(tris: &mut Vec<Tri>, side: f32) {
    let hock = vec3(46.0 * side, -84.0, -410.0);
    let foot = vec3(35.0 * side, -66.0, -520.0);
    tube(
        tris,
        LEG,
        &[
            vec3(52.0 * side, -58.0, -360.0),
            hock,
            hock.lerp(foot, 0.5) - Vec3::Y * 2.0,
            foot,
        ],
        |t| 13.0 - 3.5 * (t * PI).sin(),
        36,
        90,
    );
    for (turn, long) in [(-0.30f32, 82.0f32), (0.0, 108.0), (0.30, 84.0), (2.5, 40.0)] {
        let way = vec3(turn.sin() * 0.7, 0.10, -turn.cos()).normalize();
        let line: Vec<Vec3> = (0..=8)
            .map(|i| {
                let t = i as f32 / 8.0;
                foot + way * long * t - Vec3::Y * (26.0 * t * t - 9.0 * (t * PI).sin())
            })
            .collect();
        tube(
            tris,
            LEG,
            &line,
            |t| (8.2 - 2.6 * t) * (1.0 + 0.10 * (t * 3.0 * TAU).cos()),
            28,
            90,
        );
        let end = line[8];
        let to = (line[8] - line[7]).normalize();
        let claw: Vec<Vec3> = (0..=8)
            .map(|i| {
                let t = i as f32 / 8.0;
                trail(&[[0.0, 0.0], [10.0, -1.0], [18.0, -6.0], [23.0, -14.0]], t)
            })
            .map(|p| end - to * 3.0 + to * p.x + Vec3::Y * p.y)
            .collect();
        tube(
            tris,
            CLAW,
            &claw,
            |t| 4.6 * (1.0 - t).powf(0.8) + 0.4,
            18,
            30,
        );
    }
}
