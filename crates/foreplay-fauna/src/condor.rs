//! The California condor, in millimetres: the plan its portrait and the one
//! that flies in a game are grown from. In its own frame it looks along +z and
//! its left is +x. The plan of the wings, the white under them and the head
//! are measured from photographs (iNaturalist, CC0 and CC BY; nothing of them
//! is in here but the measures).

use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::gait::{Effort, Pose};
use crate::plumage::{Feather3, Loft, Slice, Vane, coat};
use crate::shape::{both, cut, egg, flow, join, limb, luck, nets, noise, spots};
use bevy_math::{Mat3, Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

pub const DOWNY: u8 = 0;
pub const RUFF: u8 = 1;
pub const TAIL: u8 = 2;
pub const HAND: u8 = 3;
pub const ARM: u8 = 4;
pub const COVERT: u8 = 5;
pub const LINING: u8 = 6;

pub const BLACK: Vec3 = vec3(0.0105, 0.0095, 0.0090);
pub const WHITE: Vec3 = vec3(0.70, 0.67, 0.61);

/// Height of a line at `x`.
pub fn level(line: &[[f32; 2]], x: f32) -> f32 {
    let k = line
        .windows(2)
        .position(|w| x < w[1][0])
        .unwrap_or(line.len() - 2);
    let [a, b] = [line[k], line[k + 1]];
    let t = ((x - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    a[1] + (b[1] - a[1]) * t
}

/// Front edge of the arm, by the way out from the shoulder.
pub const FRONT: &[[f32; 2]] = &[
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
pub const LOW: &[[f32; 2]] = &[
    [-40.0, 330.0],
    [120.0, 318.0],
    [300.0, 262.0],
    [600.0, 196.0],
    [800.0, 160.0],
    [930.0, 128.0],
    [1000.0, 92.0],
];
pub const HIGH: &[[f32; 2]] = &[
    [-40.0, 285.0],
    [300.0, 262.0],
    [700.0, 205.0],
    [900.0, 165.0],
    [1000.0, 110.0],
];
/// Flesh of the arm, half its height.
pub const THICK: &[[f32; 2]] = &[
    [-40.0, 40.0],
    [120.0, 34.0],
    [400.0, 23.0],
    [740.0, 14.0],
    [1000.0, 5.0],
];

pub const WRIST: f32 = 740.0;

#[derive(Clone, Copy, Debug)]
pub struct Wing {
    pub side: f32,
}

impl Wing {
    /// The sheet through the middle of the wing, `y` back from the shoulder.
    pub fn mid(&self, x: f32, y: f32) -> Vec3 {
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
    pub fn skin(&self, x: f32, s: f32) -> Vec3 {
        let y = s.abs();
        let t = (y / 240.0).min(1.0);
        let fat = (level(THICK, x) * 2.6 * t.sqrt() * (1.0 - t)).max(1.0 * (y * 0.1).min(1.0));
        self.mid(x, level(FRONT, x) + y) + Vec3::Y * fat * s.signum()
    }

    pub fn out(&self, x: f32, s: f32) -> Vec3 {
        let s = if s.abs() < 3.0 { 3.0 * s.signum() } else { s };
        let (e, d) = (6.0, 1.5);
        let n = (self.skin(x + e, s) - self.skin(x - e, s))
            .cross(self.skin(x, s + d) - self.skin(x, s - d))
            .normalize_or(Vec3::Y);
        if n.y * s.signum() < 0.0 { -n } else { n }
    }
}

/// Which way feathers point: from straight out to straight back.
pub fn fan(x: f32) -> f32 {
    1.60 - 0.10 * smooth(0.0, 600.0, x) - 1.05 * smooth(690.0, 1010.0, x)
}

/// A feather of the wing.
#[derive(Clone, Debug)]
pub struct Laid {
    pub feather: Feather3,
    /// Out from the shoulder, and round the skin or back from the front edge.
    pub root: Vec2,
    way: f32,
    curve: f32,
    high: [f32; 2],
    tilt: f32,
    /// How much the air bends its tip up, and how much narrower it is there.
    flex: f32,
    notch: f32,
}

impl Laid {
    /// Places and, on the feather, how far across and along they are.
    pub fn grid(&self, w: &Wing, across: usize, rows: usize) -> Vec<(Vec3, Vec2)> {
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
                grid.push((at, vec2(u * half, v * f.long)));
            }
            p += to * step;
        }
        grid
    }
}

pub fn vane(long: f32, half: f32, loose: f32) -> Vane {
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

pub fn plume(root: Vec2, kind: u8, vane: Vane, rise: [f32; 2], seed: u64) -> Feather3 {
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

pub fn wing(side: f32) -> Vec<Laid> {
    let mut all = Vec::new();
    let own = if side > 0.0 { 0 } else { 1 << 20 };
    let chance = |a: u64, k: f32| luck((a + own / 1000) as f32 * 0.0137, k) - 0.5;
    // Ten of the hand, spread like fingers.
    let hand = [
        385.0, 402.0, 428.0, 466.0, 512.0, 556.0, 588.0, 596.0, 566.0, 478.0,
    ];
    for (i, long) in hand.into_iter().enumerate() {
        let t = i as f32 / 9.0;
        let half = 45.0 - 8.0 * t;
        let mut f = vane(long * (1.0 + 0.03 * chance(i as u64, 1.0)), half, 0.10);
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
            way: 1.47 - 1.30 * t.powf(0.95) + 0.035 * chance(i as u64, 2.0),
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
        let mut f = vane(long * (1.0 + 0.05 * chance(40 + i, 1.0)), 39.0, 0.14);
        f.half[1] = 27.0;
        f.tip = 0.17;
        f.slant = 1.4;
        f.down = 0.02;
        let mut feather = plume(Vec2::ZERO, ARM, f, [0.0; 2], 340 + i + own);
        feather.dome = 0.07;
        all.push(Laid {
            feather,
            root: vec2(x, level(FRONT, x) + 92.0 + 1.0 * k),
            way: 1.49 + 0.012 * k + 0.03 * chance(40 + i, 2.0),
            curve: 0.05,
            high: [0.0, 0.0],
            tilt: 3.5,
            flex: 9.0 + 6.0 * chance(40 + i, 3.0),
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
                let x = -36.0 + gap * (i as f32 + 0.5 * (row % 2) as f32 + 0.35 * chance(me, 1.0));
                let far = smooth(620.0, 1000.0, x);
                let long = long * (1.0 - 0.38 * far) * (1.0 + 0.16 * chance(me, 2.0));
                let end = level(reach, x) * to * (1.0 + 0.13 * chance(me, 7.0));
                let mut f = vane(
                    long,
                    half * (1.0 - 0.25 * far) * (1.0 + 0.2 * chance(me, 8.0)),
                    0.6,
                );
                f.down = 0.10;
                f.tip = 0.55;
                let mut feather = plume(Vec2::ZERO, kind, f, [0.0; 2], me + own);
                feather.dome = 0.06;
                let k = row as f32;
                let high = [1.0 + 1.1 * k, 1.8 + 1.15 * k].map(|h| h + 1.6 * chance(me, 3.0));
                let root = (end - long * fan(x).sin()).max(3.0);
                all.push(Laid {
                    feather,
                    root: vec2(x, root * face),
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

pub fn trunk() -> Loft {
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
pub fn crop(a: f32, r: f32) -> f32 {
    let x = (PI - r.abs()) * 92.0;
    vec2((a - 128.0) / 66.0, x / 39.0).length() + 0.10 * spots(vec2(a * 0.05, r * 4.0))
}

pub fn dress(body: &Loft) -> Vec<Feather3> {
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
        let lift = luck(a * 0.37, r * 3.1);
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

pub const LOOK: Vec3 = vec3(0.0, 0.0, 25.5);
pub const BALL: f32 = 8.6;

/// Height of the line of the mouth.
pub fn mouth(x: f32) -> f32 {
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

pub fn horn(q: Vec3) -> f32 {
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

pub fn face(q: Vec3) -> f32 {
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
pub fn blush(q: Vec3) -> Vec3 {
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
pub fn brow(q: Vec3) -> f32 {
    let m = both(q);
    let d = ((m - vec3(19.0, 20.0, 0.0)) / vec3(24.0, 17.0, 24.0)).length();
    smooth(1.08, 0.75, d + 0.12 * noise(q * 0.2))
}

/// How white the wing is below, `s` back from its front edge.
pub fn lining(x: f32, s: f32) -> f32 {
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

pub fn dye(f: &Feather3, u: f32, x: f32, own: f32) -> Vec3 {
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

/// Where the head sits on the trunk.
pub const NAPE: Vec3 = vec3(0.0, 34.0, 104.0);

const TRUNK: u8 = 0;
const SKULL: u8 = 1;
const RUDDER: u8 = 2;
/// Upper arm, forearm, hand and fingertips, of the left and then the right.
const ARMS: [u8; 2] = [3, 7];
const ELBOW: f32 = 350.0;

/// Where every bone turns.
fn hinges() -> Vec<Vec3> {
    let mut all = vec![
        vec3(0.0, 0.0, -210.0),
        vec3(0.0, 20.0, 20.0),
        vec3(0.0, 8.0, -540.0),
    ];
    for side in [1.0f32, -1.0] {
        let w = Wing { side };
        for (x, y) in [(-10.0, 60.0), (ELBOW, 70.0), (WRIST, 50.0), (985.0, 110.0)] {
            all.push(w.mid(x, level(FRONT, x) + y));
        }
    }
    all
}

/// The bones a place of the wing hangs on, `x` out from the shoulder.
fn held(side: usize, x: f32) -> ([u8; 4], [f32; 4]) {
    let first = ARMS[side];
    let body = smooth(45.0, -35.0, x);
    let hand = smooth(WRIST - 55.0, WRIST + 45.0, x);
    let arm = smooth(ELBOW + 70.0, ELBOW - 70.0, x) * (1.0 - body);
    let fore = (1.0 - body - hand - arm).max(0.0);
    (
        [TRUNK, first, first + 1, first + 2],
        [body, arm, fore, hand],
    )
}

struct Clay {
    body: Body,
}

impl Clay {
    /// A sheet of `across` by `rows` faces; its normals look towards `out`.
    fn sheet(
        &mut self,
        across: usize,
        rows: usize,
        grid: &[(Vec3, Vec3)],
        out: impl Fn(usize) -> Vec3,
        [rough, hair]: [f32; 2],
        held: impl Fn(usize) -> ([u8; 4], [f32; 4]),
    ) {
        let first = self.body.vertices.len() as u32;
        let at = |i: usize, j: usize| j * (across + 1) + i;
        for j in 0..=rows {
            for i in 0..=across {
                let k = at(i, j);
                let dx = grid[at((i + 1).min(across), j)].0 - grid[at(i.saturating_sub(1), j)].0;
                let dy = grid[at(i, (j + 1).min(rows))].0 - grid[at(i, j.saturating_sub(1))].0;
                let hint = out(k);
                let n = dy.cross(dx).normalize_or(hint);
                let (bones, weights) = held(k);
                self.body.vertices.push(Vertex {
                    pos: grid[k].0,
                    normal: if n.dot(hint) < 0.0 { -n } else { n },
                    colour: grid[k].1,
                    rough,
                    hair,
                    grain: dy.normalize_or(Vec3::NEG_Z),
                    loose: 0.0,
                    bones,
                    weights,
                });
            }
        }
        for j in 0..rows {
            for i in 0..across {
                let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1)];
                self.body
                    .indices
                    .extend([a, b, c, b, d, c].map(|k| first + k as u32));
            }
        }
    }

    /// One feather from its grid of three by `rows`, cut to its outline.
    fn feather(
        &mut self,
        f: &Feather3,
        grid: &[(Vec3, Vec2)],
        out: Vec3,
        held: impl Fn(f32) -> ([u8; 4], [f32; 4]),
    ) {
        let rows = grid.len() / 3 - 1;
        let own = luck(f.seed as f32 * 0.37 % 97.0, 5.0);
        let cut: Vec<(Vec3, Vec3)> = grid
            .chunks_exact(3)
            .enumerate()
            .flat_map(|(j, row)| {
                let v = j as f32 / rows as f32;
                // The last row still has some width, so that tips are round.
                let v = v.min(1.0 - 0.10 * f.vane.tip);
                [0usize, 1, 2].map(|i| {
                    let (p, uv) = row[i];
                    let side = usize::from(uv.x > 0.0);
                    let wide = if i == 1 {
                        0.0
                    } else {
                        (f.vane.width(v, side) / uv.x.abs().max(0.1)).min(1.0)
                    };
                    let shade = if i == 1 { 1.12 } else { 0.90 };
                    let colour = dye(f, v, 9.0, own) * shade * (0.80 + 0.35 * v);
                    (row[1].0.lerp(p, wide), colour)
                })
            })
            .collect();
        let rough = if f.kind == LINING || f.kind == DOWNY {
            0.75
        } else {
            0.50
        };
        self.sheet(
            2,
            rows,
            &cut,
            |_| out,
            [rough, -1.0],
            |k| held((k / 3) as f32 / rows as f32),
        );
    }

    fn tube(&mut self, way: &[Vec3], size: impl Fn(f32) -> f32, colour: Vec3) {
        let rows = way.len() - 1;
        let mut grid = Vec::new();
        for (j, &p) in way.iter().enumerate() {
            let run = way[(j + 1).min(rows)] - way[j.saturating_sub(1)];
            let x = run.cross(Vec3::Y).normalize_or(Vec3::X);
            let y = x.cross(run).normalize_or(Vec3::Y);
            for i in 0..=8 {
                let (s, c) = (i as f32 / 8.0 * TAU).sin_cos();
                grid.push((p + (x * c + y * s) * size(j as f32 / rows as f32), colour));
            }
        }
        let hints: Vec<Vec3> = grid
            .iter()
            .enumerate()
            .map(|(k, g)| (g.0 - way[k / 9]).normalize_or(Vec3::Y))
            .collect();
        self.sheet(
            8,
            rows,
            &grid,
            |k| hints[k],
            [0.6, 0.0],
            |_| ([TRUNK, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
        );
    }
}

/// The body of one for a game, in metres: some two thousand feathers in shape
/// and colour, on eleven bones. Draw both sides.
#[must_use]
pub fn grow() -> Body {
    let mut c = Clay {
        body: Body::default(),
    };
    let trunk_ = trunk();
    let whole = |b: u8| ([b, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    let skin = |a: f32, r: f32| {
        let bare = smooth(1.12, 0.95, crop(a, r));
        let full = 9.0 * smooth(1.2, 0.2, crop(a, r));
        (
            trunk_.at(a, r) + trunk_.out(a, r) * full,
            BLACK.lerp(vec3(0.52, 0.135, 0.120), bare),
        )
    };
    let spot = |k: usize| {
        let (i, j) = (k % 33, k / 33);
        (1.0 + j as f32 / 48.0 * 640.0, i as f32 / 32.0 * TAU - PI)
    };
    let grid: Vec<_> = (0..33 * 49)
        .map(spot)
        .map(|(a, r): (f32, f32)| skin(a, r))
        .collect();
    c.sheet(
        32,
        48,
        &grid,
        |k| {
            let (a, r) = spot(k);
            trunk_.out(a, r)
        },
        [0.6, 0.0],
        |_| whole(TRUNK),
    );
    for f in dress(&trunk_) {
        let rows = if f.kind == TAIL { 8 } else { 3 };
        let mut grid = Vec::new();
        f.grid(&trunk_, 2, rows, |p, uv| grid.push((p, uv)));
        let out = trunk_.out(f.root.x, f.root.y);
        let bone = if f.kind == TAIL { RUDDER } else { TRUNK };
        c.feather(&f, &grid, out, |_| whole(bone));
    }
    for (s, side) in [1.0f32, -1.0].into_iter().enumerate() {
        let w = Wing { side };
        let spot = |k: usize| {
            let (i, j) = (k % 25, k / 25);
            let v = j as f32 / 40.0;
            let u = i as f32 / 12.0 - 1.0;
            (-36.0 + 1010.0 * v, u * 236.0 * (1.0 - 0.4 * v))
        };
        let grid: Vec<_> = (0..25 * 41)
            .map(|k| {
                let (x, s) = spot(k);
                let white = if s < 0.0 { lining(x, -s) } else { 0.0 };
                (w.skin(x, s), BLACK.lerp(WHITE * 0.8, white))
            })
            .collect();
        c.sheet(
            24,
            40,
            &grid,
            |k| {
                let (x, s) = spot(k);
                w.out(x, s)
            },
            [0.7, 0.0],
            |k| held(s, spot(k).0),
        );
        for laid in wing(side) {
            let kind = laid.feather.kind;
            let quill = matches!(kind, HAND | ARM);
            let grid = laid.grid(&w, 2, if quill { 10 } else { 3 });
            let x = laid.root.x;
            let out = if quill {
                Vec3::Y
            } else {
                w.out(x, laid.root.y)
            };
            let mut f = laid.feather;
            f.root = laid.root;
            c.feather(&f, &grid, out, |v| {
                let (mut bones, mut weights) = held(s, x);
                if kind == HAND {
                    // The free half of a finger gives way to the air.
                    let tip = smooth(0.25, 0.80, v) * weights[3];
                    if weights[0] <= 0.0 {
                        (bones[0], weights[0]) = (ARMS[s] + 3, tip);
                        weights[3] -= tip;
                    }
                }
                (bones, weights)
            });
        }
        // A leg drawn in under the tail.
        let hock = vec3(46.0 * side, -84.0, -410.0);
        let foot = vec3(35.0 * side, -66.0, -520.0);
        let pale = vec3(0.50, 0.41, 0.335);
        c.tube(
            &[vec3(52.0 * side, -58.0, -360.0), hock, foot],
            |_| 10.5,
            pale,
        );
        for (turn, long) in [(-0.30f32, 95.0f32), (0.0, 122.0), (0.30, 97.0)] {
            let way = vec3(turn.sin() * 0.7, 0.0, -turn.cos()).normalize() * long;
            let drop = Vec3::Y * 20.0;
            c.tube(
                &[
                    foot,
                    foot + way * 0.45 + drop * 0.2,
                    foot + way * 0.85 - drop * 0.6,
                    foot + way - drop,
                ],
                |t| 7.6 * (1.0 - 0.8 * t * t),
                pale * (0.95 + 0.1 * turn),
            );
        }
    }
    // The head looks ahead and a little down.
    let x = vec3(0.0, -0.22, 1.0).normalize();
    let y = (Vec3::Y - x * x.y).normalize();
    let turn = Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y)));
    let eyes = [1.0f32, -1.0].map(|s| LOOK * vec3(1.0, 1.0, s));
    for (part, low, high, cell) in [
        (0, vec3(-112.0, -92.0, -52.0), vec3(80.0, 46.0, 52.0), 3.4),
        (1, vec3(38.0, -50.0, -24.0), vec3(104.0, 18.0, 24.0), 2.6),
        (2, vec3(-10.0, -10.0, -37.0), vec3(10.0, 10.0, 37.0), 2.0),
    ] {
        let ball = |q: Vec3| (both(q) - LOOK).length() - BALL;
        let far: &(dyn Fn(Vec3) -> f32 + Sync) = match part {
            0 => &face,
            1 => &horn,
            _ => &ball,
        };
        let skin = nets(low, high, cell, far);
        let first = c.body.vertices.len() as u32;
        for (&q, &n) in skin.p.iter().zip(&skin.n) {
            let (colour, rough) = match part {
                0 => (
                    blush(q).lerp(vec3(0.030, 0.018, 0.018), 0.8 * brow(q)),
                    0.55,
                ),
                1 => (
                    vec3(0.16, 0.15, 0.145).lerp(vec3(0.46, 0.40, 0.33), smooth(74.0, 94.0, q.x)),
                    0.38,
                ),
                _ => {
                    let eye = eyes[usize::from(q.z < 0.0)];
                    let gaze = vec3(0.30, 0.03, 0.95 * q.z.signum()).normalize();
                    let ahead = (q - eye).normalize_or(gaze).dot(gaze);
                    (
                        vec3(0.25, 0.022, 0.013) * smooth(0.90, 0.86, ahead).max(0.03),
                        0.08,
                    )
                }
            };
            c.body.vertices.push(Vertex {
                pos: NAPE + turn * q,
                normal: turn * n,
                colour,
                rough,
                hair: 0.0,
                grain: turn * Vec3::NEG_X,
                loose: 0.0,
                bones: [SKULL, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
        c.body
            .indices
            .extend(skin.tris.iter().flatten().map(|&i| first + i as u32));
    }
    let mut body = c.body;
    for v in &mut body.vertices {
        v.pos *= 0.001;
    }
    body.rest = hinges().into_iter().map(|p| p * 0.001).collect();
    body
}

/// One that circles on rising air, and beats its wings a few times when it
/// must.
#[derive(Clone, Debug)]
pub struct Flight {
    pub at: Vec3,
    /// Which way it flies: 0 is along +z, and it grows to its left.
    pub yaw: f32,
    /// Metres a second through the air.
    pub speed: f32,
    /// How far it leans to its left.
    pub bank: f32,
    /// How hard it beats, 0 on still wings.
    pub beat: f32,
    phase: f32,
    time: f32,
    rest: Vec<Vec3>,
}

impl Flight {
    #[must_use]
    pub fn new(at: Vec3, yaw: f32, time: f32) -> Self {
        Self {
            at,
            yaw,
            speed: 12.5,
            bank: 0.0,
            beat: 0.0,
            phase: 0.0,
            time,
            rest: hinges().into_iter().map(|p| p * 0.001).collect(),
        }
    }

    /// On by `dt` seconds, round `centre` at a distance of `round` metres.
    pub fn step(&mut self, dt: f32, centre: Vec3, round: f32) {
        self.time += dt;
        let off = (self.at - centre).with_y(0.0);
        let far = off.length().max(0.1);
        // Along the circle, and back to it when it has drifted off.
        let out = off / far;
        let round_ = vec3(out.z, 0.0, -out.x);
        let want = (round_ - out * ((far - round) / round).clamp(-1.2, 1.2)).normalize();
        let ahead = want.x.atan2(want.z);
        let miss = (ahead - self.yaw + PI).rem_euclid(TAU) - PI;
        // Still air drags it down; it beats until it is up again.
        let low = centre.y - self.at.y;
        let tired = (self.time * 0.31).sin() + (self.time * 0.127).sin() > 1.55;
        let work = if low > 2.5 || tired { 1.0 } else { 0.0 };
        self.beat += (work - self.beat) * (1.0 - (-1.8 * dt).exp());
        let turning = (self.speed / round * smooth(1.5, 0.3, (far - round).abs() / round)
            + 0.6 * miss)
            .clamp(-0.75, 0.75);
        let lean = (self.speed * turning / 9.81).atan();
        self.bank += (lean - self.bank) * (1.0 - (-1.2 * dt).exp());
        // It turns as much as it leans.
        self.yaw += 9.81 * self.bank.tan() / self.speed * dt;
        let climb =
            0.35 * low.clamp(-3.0, 3.0) * (0.4 + self.beat) + 0.25 * (self.time * 0.6).sin();
        self.at += (vec3(self.yaw.sin(), 0.0, self.yaw.cos()) * self.speed + Vec3::Y * climb) * dt;
        self.phase = (self.phase + dt * 2.1 * smooth(0.02, 0.2, self.beat)).fract();
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let t = self.time;
        let calm = 1.0 - self.beat;
        let sway = |speed: f32, k: f32| (t * speed + k).sin();
        let trunk = Quat::from_rotation_y(self.yaw)
            * Quat::from_rotation_x(-0.05 + 0.02 * sway(0.7, 0.0))
            * Quat::from_rotation_z(-self.bank);
        let mut joints = vec![(trunk, self.at); self.rest.len()];
        let mut hang = |bone: usize, on: usize, turn: Quat| {
            let (up, start) = joints[on];
            joints[bone] = (
                (up * turn).normalize(),
                start + up * (self.rest[bone] - self.rest[on]),
            );
        };
        // Its head stays level, and looks over the ground on the inside.
        let look = 0.35 * sway(0.43, 1.0) + 0.25 * self.bank.signum();
        hang(
            usize::from(SKULL),
            0,
            Quat::from_rotation_z(self.bank * 0.85)
                * Quat::from_rotation_y(look)
                * Quat::from_rotation_x(0.18 + 0.15 * sway(0.31, 2.0)),
        );
        // The tail steers.
        hang(
            usize::from(RUDDER),
            0,
            Quat::from_rotation_z(0.25 * sway(0.9, 0.5) - 0.3 * self.bank)
                * Quat::from_rotation_x(0.06 * sway(1.3, 0.0)),
        );
        // Down is quicker than up; the hand comes after the arm.
        let stroke = |late: f32| {
            let p = (self.phase - late).rem_euclid(1.0);
            let p = if p < 0.45 {
                p / 0.45 * 0.5
            } else {
                0.5 + (p - 0.45) / 0.55 * 0.5
            };
            (p * TAU).cos()
        };
        for (s, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let k = usize::from(ARMS[s]);
            let lift = |a: f32| Quat::from_rotation_z(a * side);
            let flutter = 0.012 * sway(3.1, side) + 0.008 * sway(7.3, side * 2.0);
            let arm = 0.02 + flutter + self.beat * (0.08 + 0.42 * stroke(0.0));
            let fore = -0.02 + flutter + self.beat * (0.16 * stroke(0.09) - 0.06);
            let hand = 0.03 * calm + self.beat * (0.34 * stroke(0.17) - 0.05);
            let twist = Quat::from_rotation_x(0.16 * self.beat * stroke(0.25));
            // Fingers bend up while they carry.
            let tip = 0.10 + 0.04 * sway(5.7, side) + self.beat * 0.28 * stroke(0.22);
            hang(k, 0, lift(arm));
            hang(k + 1, k, lift(fore));
            hang(k + 2, k + 1, lift(hand) * twist);
            hang(k + 3, k + 2, lift(tip));
        }
        Pose {
            joints,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_circles_where_it_should_and_holds_together() {
        let centre = vec3(10.0, 60.0, -5.0);
        let mut bird = Flight::new(centre + vec3(26.0, -4.0, 0.0), 0.0, 3.0);
        let (mut beats, mut still) = (0, 0);
        for i in 0..60 * 600 {
            let was = (bird.at, bird.yaw);
            bird.step(1.0 / 60.0, centre, 26.0);
            assert!(bird.at.distance(was.0) < 0.3, "it jumped");
            assert!((bird.yaw - was.1).abs() < 0.03, "it spun");
            if i > 60 * 20 {
                let far = (bird.at - centre).with_y(0.0).length();
                assert!((17.0..36.0).contains(&far), "{far} m out");
                let off = bird.at.y - centre.y;
                assert!(off.abs() < 9.0, "{off} m from its height");
                assert!(bird.bank > 0.2 && bird.bank < 0.9, "bank {}", bird.bank);
            }
            if bird.beat > 0.5 {
                beats += 1;
            } else {
                still += 1;
            }
        }
        assert!(
            beats > 0 && still > 8 * beats,
            "{beats} beating, {still} still"
        );
    }

    #[test]
    fn its_body_is_whole() {
        let body = grow();
        let bird = Flight::new(Vec3::ZERO, 0.0, 0.0);
        assert_eq!(bird.pose().joints.len(), body.rest.len());
        for v in &body.vertices {
            assert!(v.pos.is_finite() && v.normal.is_finite() && v.colour.is_finite());
            assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3);
            assert!(v.weights.iter().all(|&w| w >= 0.0));
            assert!(v.bones.iter().all(|&b| usize::from(b) < body.rest.len()));
        }
        let n = body.vertices.len() as u32;
        assert!(body.indices.iter().all(|&i| i < n));
        let wide = |f: fn(f32, f32) -> f32| body.vertices.iter().map(|v| v.pos.x).fold(0.0, f);
        let span = wide(f32::max) - wide(f32::min);
        assert!((2.6..3.1).contains(&span), "{span} m across");
    }
}
