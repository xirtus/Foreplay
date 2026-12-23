// SPDX-License-Identifier: MPL-2.0
//! What a driver looks at: dials with numbers, vents, wireless, heater levers, switches, and the
//! seats of the seventies and eighties in cloth with vinyl sides.
//!
//! A [`Board`] is a flat place on a dash. Draw on it as the driver sees it, `x` to the right and
//! `y` up from its middle, metres; `fit` lays it on the car, one part for each finish.

use crate::kit::{Bench, Finish, at, boxed, rod, turned};
use crate::shape::{Curve, Mesh, ease, path, rounded};
use crate::stitch;
use bevy_math::{Mat3, Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// A dial: its middle, its size, the angles from upright (to the right) between which its scale
/// runs, how many large marks and how many small steps between them, the numbers at the large
/// marks, where its needle points (0 to 1), and from where on the scale is red.
pub(crate) struct Dial<'a> {
    pub x: f32,
    pub y: f32,
    pub r: f32,
    pub sweep: [f32; 2],
    pub marks: usize,
    pub steps: usize,
    pub says: &'a [&'a str],
    pub needle: f32,
    pub red: f32,
}

#[derive(Default)]
pub(crate) struct Board {
    by: Vec<(Finish, Mesh)>,
}

impl Board {
    pub fn add(&mut self, finish: Finish, m: &Mesh) -> &mut Self {
        if let Some((_, all)) = self.by.iter_mut().find(|(f, _)| *f == finish) {
            all.add(m);
        } else {
            self.by.push((finish, m.clone()));
        }
        self
    }

    /// A slab standing `proud` of the board.
    pub fn slab(&mut self, finish: Finish, [x, y]: [f32; 2], [w, h]: [f32; 2], proud: f32) -> &mut Self {
        let d = 0.5 * proud + 0.002;
        self.add(finish, &boxed(Vec3::new(x, y, proud - d), [w, h, d], (0.25 * w.min(h)).min(0.8 * d).min(0.004)))
    }

    /// A rim round a rectangle, `wide` broad and `proud` high.
    pub fn frame(&mut self, finish: Finish, [x, y]: [f32; 2], half: [f32; 2], corner: f32, wide: f32, proud: f32) -> &mut Self {
        let line = ring(half, corner, 160).map(|p| Vec3::new(x + p.x, y + p.y, 0.5 * proud)).collect::<Vec<_>>();
        self.add(finish, &Mesh::sweep(&line, &crate::kit::ellipse(wide, 0.5 * proud + 0.001, 10), true, true, |_| Vec3::Z, |_| 1.0))
    }

    /// Figures `h` high, their middle at `x`, `y`; each is a few strokes.
    pub fn words(&mut self, finish: Finish, says: &str, [x, y]: [f32; 2], h: f32, z: f32) -> &mut Self {
        let (w, gap) = (0.56 * h, 0.24 * h);
        let n = says.chars().count() as f32;
        let from = x - 0.5 * (n * w + (n - 1.0) * gap);
        for (i, c) in says.chars().enumerate() {
            let left = from + i as f32 * (w + gap);
            for k in strokes(c).windows(2) {
                if let [Some(a), Some(b)] = k {
                    let p = |q: &[f32; 2]| Vec3::new(left + w * q[0], y + h * (q[1] - 0.5), z);
                    self.add(finish, &flat(p(a), p(b), 0.085 * h));
                }
            }
        }
        self
    }

    pub fn dial(&mut self, k: &Dial) -> &mut Self {
        let c = Vec3::new(k.x, k.y, 0.0);
        let r = k.r;
        let on = |a: f32, l: f32, z: f32| c + Vec3::new(a.sin() * l, a.cos() * l, z);
        // a deep black collar down to the face
        self.add(Finish::Black, &turned(c, Vec3::Z, &[[0.0, 1.07 * r], [0.0035, 1.05 * r], [0.0040, 1.01 * r], [0.0030, 0.985 * r], [0.0012, 0.965 * r]], 72));
        self.add(Finish::Dial, &turned(c, Vec3::Z, &[[0.0012, 0.970 * r], [0.0012, 0.0]], 72));
        let [a, z] = k.sweep;
        let turn = |s: f32| a + (z - a) * s;
        let n = k.marks.max(2) - 1;
        for i in 0..=n * k.steps {
            let s = i as f32 / (n * k.steps) as f32;
            let big = i % k.steps == 0;
            let f = if s >= k.red { Finish::Red } else { Finish::White };
            self.add(f, &flat(on(turn(s), 0.90 * r, 0.0018), on(turn(s), if big { 0.74 } else { 0.81 } * r, 0.0018), if big { 0.018 * r } else { 0.010 * r }));
            if big && let Some(t) = k.says.get(i / k.steps) {
                let p = on(turn(s), 0.57 * r, 0.0);
                self.words(Finish::White, t, [p.x, p.y], 0.135 * r, 0.0018);
            }
        }
        // the band the marks stand on
        let band = |from: f32, to: f32| Mesh::grid(((to - from).abs() * 60.0) as usize + 2, 2, |s, t| on(turn(from + (to - from) * s), (0.895 + 0.030 * (1.0 - t)) * r, 0.0017));
        self.add(Finish::White, &band(0.0, k.red.min(1.0)));
        if k.red < 1.0 {
            self.add(Finish::Red, &band(k.red, 1.0));
        }
        let t = turn(k.needle);
        self.add(Finish::Amber, &flat(on(t + PI, 0.16 * r, 0.0050), on(t, 0.80 * r, 0.0050), 0.014 * r));
        self.add(Finish::Black, &turned(c, Vec3::Z, &[[0.0012, 0.12 * r], [0.0062, 0.11 * r], [0.0072, 0.07 * r], [0.0074, 0.0]], 28))
    }

    /// A round vent with rings, a cross and a boss.
    pub fn vent(&mut self, [x, y]: [f32; 2], r: f32) -> &mut Self {
        let c = Vec3::new(x, y, 0.0);
        self.add(Finish::Black, &turned(c, Vec3::Z, &[[0.0, 1.05 * r], [0.006, 1.02 * r], [0.007, 0.95 * r], [0.002, 0.91 * r]], 64));
        self.add(Finish::Dial, &turned(c, Vec3::Z, &[[0.0008, 0.92 * r], [0.0008, 0.0]], 64));
        for k in [0.30f32, 0.46, 0.62, 0.78] {
            self.add(Finish::Black, &turned(c, Vec3::Z, &[[0.001, k * r + 0.0011], [0.005, k * r + 0.0009], [0.0052, k * r - 0.0009], [0.001, k * r - 0.0011]], 56));
        }
        for d in [Vec3::X, Vec3::Y] {
            self.add(Finish::Black, &flat(c - d * 0.92 * r + Vec3::Z * 0.0058, c + d * 0.92 * r + Vec3::Z * 0.0058, 0.0012));
        }
        self.add(Finish::Silver, &turned(c, Vec3::Z, &[[0.002, 0.15 * r], [0.010, 0.13 * r], [0.012, 0.09 * r], [0.0125, 0.0]], 32))
    }

    /// A wireless with a cassette slot: two knobs, a lit scale, a row of keys.
    pub fn wireless(&mut self, [x, y]: [f32; 2], [w, h]: [f32; 2]) -> &mut Self {
        self.slab(Finish::Black, [x, y], [w, h], 0.004).frame(Finish::Black, [x, y], [w, h], 0.006, 0.0030, 0.010);
        for s in [-1.0f32, 1.0] {
            let c = Vec3::new(x + 0.80 * w * s, y, 0.004);
            self.add(Finish::Silver, &turned(c, Vec3::Z, &[[0.0, 0.46 * h], [0.002, 0.46 * h], [0.003, 0.40 * h]], 40));
            self.add(Finish::Black, &turned(c, Vec3::Z, &[[0.0, 0.40 * h], [0.014, 0.36 * h], [0.016, 0.30 * h], [0.0165, 0.0]], 40));
            self.add(Finish::White, &flat(c + Vec3::new(0.0, 0.10 * h, 0.0168), c + Vec3::new(0.0, 0.30 * h, 0.0168), 0.0006));
        }
        self.slab(Finish::Dial, [x, y + 0.42 * h], [0.50 * w, 0.17 * h], 0.0055);
        self.slab(Finish::Silver, [x, y + 0.17 * h], [0.52 * w, 0.010 * h], 0.0052);
        self.slab(Finish::Dial, [x, y - 0.13 * h], [0.55 * w, 0.21 * h], 0.0048);
        for i in 0..12 {
            let q = x + 0.46 * w * (i as f32 / 5.5 - 1.0);
            self.slab(Finish::White, [q, y - 0.05 * h], [0.0004, 0.045 * h], 0.0051).slab(Finish::White, [q, y - 0.22 * h], [0.0004, 0.045 * h], 0.0051);
        }
        self.slab(Finish::Amber, [x + 0.12 * w, y - 0.13 * h], [0.0007, 0.19 * h], 0.0054);
        for i in 0..5 {
            self.slab(Finish::Silver, [x + 0.21 * w * (i as f32 - 2.0), y - 0.62 * h], [0.085 * w, 0.075 * h], 0.009);
        }
        self
    }

    /// A rocker switch in its hole, with a pale mark.
    pub fn rocker(&mut self, [x, y]: [f32; 2], [w, h]: [f32; 2], mark: Finish) -> &mut Self {
        self.slab(Finish::Dial, [x, y], [1.12 * w, 1.08 * h], 0.0015);
        let m = Mesh::grid(20, 6, |s, t| { let q = 2.0 * s - 1.0; Vec3::new(x + w * (1.0 - 2.0 * t), y + h * q, 0.0035 + 0.0035 * q.abs() + 0.001 * q) }).thick(0.004);
        self.add(Finish::Black, &m);
        self.slab(mark, [x, y + 0.45 * h], [0.40 * w, 0.055 * h], 0.0065).slab(Finish::White, [x, y - 0.52 * h], [0.45 * w, 0.05 * h], 0.0070)
    }

    /// Lay it on the car: `o` its middle, `face` toward the driver. Its parts are called
    /// "`name` marks", "`name` needles" and so on.
    pub fn fit(self, b: &mut Bench, name: &str, o: Vec3, face: Vec3, on: &str) {
        let n = face.normalize();
        let up = (Vec3::Y - n * n.y).normalize();
        let q = Quat::from_mat3(&Mat3::from_cols(up.cross(n), up, n));
        for (f, m) in self.by {
            let what = match f {
                Finish::White => "marks",
                Finish::Amber => "needles",
                Finish::Red => "warning marks",
                Finish::Silver => "knobs",
                Finish::Chrome => "bright trim",
                Finish::Dial => "faces",
                Finish::Black => "surrounds",
                Finish::Leather => "lids",
                _ => "panel",
            };
            b.rides(&format!("{name} {what}"), m.turned(q).moved(o), f, 0.2, on);
        }
    }
}

/// A flat bar in the plane of the board, `half` its width.
fn flat(a: Vec3, b: Vec3, half: f32) -> Mesh {
    let d = (b - a).normalize_or(Vec3::Y);
    let e = Vec3::Z.cross(d) * half;
    Mesh::grid(1, 1, |s, t| a - d * half * 0.6 + (b - a + d * half * 1.2) * s + e * (1.0 - 2.0 * t))
}

/// Round a rectangle with round corners, evenly.
fn ring(half: [f32; 2], r: f32, n: usize) -> impl Iterator<Item = Vec2> {
    (0..n).map(move |i| {
        let a = i as f32 / n as f32 * TAU;
        let d = Vec2::from_angle(a);
        // out from the middle to the edge
        let (mut lo, mut hi) = (0.0f32, half[0] + half[1]);
        for _ in 0..24 {
            let m = 0.5 * (lo + hi);
            if rounded(d * m, half.into(), r) < 0.0 { lo = m } else { hi = m }
        }
        d * lo
    })
}

/// A figure or letter as a line of places in a unit box; `None` lifts the pen.
fn strokes(c: char) -> Vec<Option<[f32; 2]>> {
    let k: &[&[[f32; 2]]] = match c {
        '0' | 'O' => &[&[[0.2, 0.0], [0.0, 0.2], [0.0, 0.8], [0.2, 1.0], [0.8, 1.0], [1.0, 0.8], [1.0, 0.2], [0.8, 0.0], [0.2, 0.0]]],
        '1' => &[&[[0.25, 0.8], [0.6, 1.0], [0.6, 0.0]]],
        '2' => &[&[[0.0, 0.8], [0.25, 1.0], [0.8, 1.0], [1.0, 0.75], [0.9, 0.5], [0.0, 0.0], [1.0, 0.0]]],
        '3' => &[&[[0.0, 1.0], [1.0, 1.0], [0.45, 0.6], [0.8, 0.55], [1.0, 0.3], [0.8, 0.0], [0.2, 0.0], [0.0, 0.15]]],
        '4' => &[&[[0.75, 0.0], [0.75, 1.0], [0.0, 0.3], [1.0, 0.3]]],
        '5' => &[&[[0.95, 1.0], [0.1, 1.0], [0.05, 0.55], [0.7, 0.6], [1.0, 0.35], [0.8, 0.0], [0.0, 0.05]]],
        '6' => &[&[[0.85, 1.0], [0.2, 0.7], [0.0, 0.3], [0.2, 0.0], [0.8, 0.0], [1.0, 0.3], [0.8, 0.55], [0.1, 0.5]]],
        '7' => &[&[[0.0, 1.0], [1.0, 1.0], [0.35, 0.0]]],
        '8' => &[&[[0.5, 0.55], [0.1, 0.75], [0.3, 1.0], [0.7, 1.0], [0.9, 0.75], [0.5, 0.55], [0.0, 0.25], [0.2, 0.0], [0.8, 0.0], [1.0, 0.25], [0.5, 0.55]]],
        '9' => &[&[[0.15, 0.0], [0.8, 0.3], [1.0, 0.7], [0.8, 1.0], [0.2, 1.0], [0.0, 0.7], [0.2, 0.45], [0.9, 0.5]]],
        'C' => &[&[[1.0, 0.85], [0.8, 1.0], [0.2, 1.0], [0.0, 0.8], [0.0, 0.2], [0.2, 0.0], [0.8, 0.0], [1.0, 0.15]]],
        'E' => &[&[[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]], &[[0.0, 0.5], [0.8, 0.5]]],
        'F' => &[&[[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]], &[[0.0, 0.5], [0.8, 0.5]]],
        'H' => &[&[[0.0, 0.0], [0.0, 1.0]], &[[1.0, 0.0], [1.0, 1.0]], &[[0.0, 0.5], [1.0, 0.5]]],
        'L' => &[&[[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]]],
        'A' => &[&[[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]], &[[0.2, 0.35], [0.8, 0.35]]],
        'D' => &[&[[0.0, 0.0], [0.0, 1.0], [0.7, 1.0], [1.0, 0.75], [1.0, 0.25], [0.7, 0.0], [0.0, 0.0]]],
        'I' => &[&[[0.5, 0.0], [0.5, 1.0]]],
        'K' => &[&[[0.0, 0.0], [0.0, 1.0]], &[[1.0, 1.0], [0.0, 0.45]], &[[0.3, 0.6], [1.0, 0.0]]],
        'M' => &[&[[0.0, 0.0], [0.0, 1.0], [0.5, 0.4], [1.0, 1.0], [1.0, 0.0]]],
        'P' => &[&[[0.0, 0.0], [0.0, 1.0], [0.8, 1.0], [1.0, 0.8], [0.8, 0.5], [0.0, 0.5]]],
        'S' => &[&[[1.0, 0.85], [0.8, 1.0], [0.2, 1.0], [0.0, 0.8], [0.2, 0.55], [0.8, 0.45], [1.0, 0.2], [0.8, 0.0], [0.2, 0.0], [0.0, 0.15]]],
        'T' => &[&[[0.5, 0.0], [0.5, 1.0]], &[[0.0, 1.0], [1.0, 1.0]]],
        'U' => &[&[[0.0, 1.0], [0.0, 0.2], [0.2, 0.0], [0.8, 0.0], [1.0, 0.2], [1.0, 1.0]]],
        '/' => &[&[[0.1, 0.0], [0.9, 1.0]]],
        ':' => &[&[[0.5, 0.25], [0.5, 0.3]], &[[0.5, 0.7], [0.5, 0.75]]],
        '-' => &[&[[0.1, 0.5], [0.9, 0.5]]],
        _ => &[],
    };
    k.iter().flat_map(|l| l.iter().map(|p| Some(*p)).chain([None])).collect()
}

/// A seat in cloth on a vinyl shell: where the middle of its cushion is, `top` its height, half
/// its width, how tall the back is and how far it leans, metres; `places` people side by side.
pub(crate) struct ClothSeat {
    pub u: f32,
    pub y: f32,
    pub top: f32,
    pub half: f32,
    pub deep: f32,
    pub tall: f32,
    pub lean: f32,
    pub places: usize,
}

/// Cushion, its base, the cloth of the back, the shell behind it, and the piping, in that order.
/// The back has a yoke across, pleats below it, and wings either side.
pub(crate) fn cloth_seat(k: &ClothSeat) -> [Mesh; 5] {
    let near = |s: f32| { let x = 2.0 * s - 1.0; x.signum() * (1.0 - (1.0 - x.abs()).powf(2.2)) };
    let end = |p: f32, n: f32| (1.0 - p.abs().powf(n)).max(0.0).powf(0.40);
    let wing = 1.0 - 0.070 / k.half;
    let groove = |d: f32| ease(0.011, 0.0, d.abs());
    // across one place, -1 to 1
    let lane = |y: f32| { let w = 2.0 * wing * k.half / k.places as f32; (((y + wing * k.half) / w).clamp(0.0, k.places as f32 - 1e-3).fract() * 2.0 - 1.0) * w * 0.5 };
    let pleats = |y: f32| [-0.105f32, -0.063, -0.021, 0.021, 0.063, 0.105].iter().map(|c| groove(lane(y) - c)).fold(0.0, f32::max);
    let cushion = Mesh::grid(90, 60 + 70 * k.places, |s, t| {
        let (p, q) = (near(s), near(t));
        let (x, y) = (0.5 * k.deep * p, k.half * q);
        let e = end(p, 6.0) * end(q, 7.0f32.max(16.0 * k.half));
        let side = (q.abs() - wing) * k.half;
        let inside = ease(0.01, -0.01, side);
        let cross = [-0.01f32, 0.045, 0.10, 0.155].iter().map(|c| groove(x - c)).fold(0.0, f32::max) * ease(0.125, 0.115, lane(y).abs()) * inside;
        let soft = 0.010 * ease(-0.05, 0.03, side) - 0.0060 * cross - 0.007 * groove(side) + 0.012 * (1.0 - (2.0 * lane(y) / 0.30).powi(2)).max(0.0) * inside;
        at(k.u + x, k.y + y * (1.0 - 0.03 * p), k.top - 0.120 + (0.120 + soft - 0.030 * p - 0.018 * ease(-0.6, -1.0, p)) * e)
    });
    let base = boxed(at(k.u + 0.01, k.y, k.top - 0.145), [0.94 * k.half, 0.032, 0.47 * k.deep], 0.022);
    let narrow = |s: f32| 1.0 - (0.13 * ease(0.45, 1.0, s) + 0.02) * if k.places == 1 { 1.0 } else { 0.3 };
    let foot = k.u + 0.5 * k.deep - 0.010;
    let spine = |s: f32| (foot + k.lean * k.tall * s + 0.030 * (s * PI).sin(), k.top - 0.055 + k.tall * s);
    let yoke = 0.66;
    let face = |p: f32, q: f32, lift: f32| {
        let s = 0.5 * (p + 1.0);
        let e = end(p, 9.0) * end(q, 7.0f32.max(16.0 * k.half));
        let side = (q.abs() - wing) * k.half;
        let inside = ease(0.01, -0.01, side);
        let y = k.half * q;
        let pad = 0.022 * ease(-0.05, 0.035, side) + 0.012 * ease(yoke - 0.02, yoke + 0.05, s) * inside
            - 0.0075 * groove(side) - 0.0070 * groove((s - yoke) * k.tall) * inside
            - 0.0060 * pleats(y) * inside * ease(yoke, yoke - 0.01, s) * ease(0.05, 0.10, s)
            - if k.places > 1 { 0.007 * groove(lane(y).abs() - wing * k.half / k.places as f32) * inside } else { 0.0 };
        let (u, h) = spine(s);
        at(u - (0.070 + pad) * e - lift, k.y + y * narrow(s) * (1.0 - 0.10 * p.abs().powi(14)), h)
    };
    let cloth = Mesh::grid(96, 60 + 70 * k.places, |s, t| face(near(s), near(t), 0.0));
    let shell = Mesh::grid(60, 60, |s, t| {
        let (p, q) = (near(s), near(t));
        let s = 0.5 * (p + 1.0);
        let e = end(p, 9.0) * end(q, 8.0);
        let (u, h) = spine(s);
        at(u + 0.055 * e, k.y + k.half * q * narrow(s) * (1.0 - 0.10 * p.abs().powi(14)), h)
    }).flipped();
    // the cord where cloth meets vinyl, and along the wings
    let mut cord = Mesh::default();
    for s in [-1.0f32, 1.0] {
        cord.add(&Mesh::tube(&(0..=70).map(|i| face(-0.93 + 1.86 * i as f32 / 70.0, 0.985 * s, 0.001)).collect::<Vec<_>>(), 0.0036, 8));
    }
    cord.add(&stitch::piping(&cushion, |p| (p.x - k.y).abs() - wing * k.half, |p, n| n.y > 0.2 && p.y > k.top - 0.07, 0.0030));
    [cushion, base, cloth, shell, cord]
}

/// A head rest in the same cloth on two posts; `foot` where they go into the seat's back.
pub(crate) fn head_rest(foot: Vec3, half: f32, lean: f32) -> [Mesh; 2] {
    let up = Vec3::new(0.0, 1.0, -lean).normalize();
    let mid = foot + up * 0.105;
    let pad = Mesh::grid(60, 60, |s, t| {
        let a = TAU * t;
        let q = 2.0 * s - 1.0;
        let e = (1.0 - q.abs().powi(12)).max(0.0).powf(0.45);
        let r = |v: f32| v.signum() * v.abs().powf(0.62);
        Vec3::new(half * q, 0.074 * r(a.sin()) * e, 0.050 * r(a.cos()) * e)
    }).turned(Quat::from_rotation_x(-lean.atan())).moved(mid);
    let posts = [-0.06f32, 0.06].iter().fold(Mesh::default(), |m, x| m.with(&rod(foot + Vec3::X * *x - up * 0.05, mid + Vec3::X * *x, 0.0060)));
    [pad, posts]
}

/// Two spokes swept down and out as broad blades, and a soft pad between them: broad above,
/// narrow below. In the plane of a wheel at `mid` that faces `axis`.
pub(crate) fn pad_and_blades(mid: Vec3, axis: Vec3, r: f32, pad: [f32; 3], drop: f32) -> [Mesh; 2] {
    let n = axis.normalize();
    let up = (Vec3::Y - n * n.y).normalize();
    let right = up.cross(n);
    let on = |x: f32, y: f32, z: f32| mid + right * x + up * y + n * z;
    let [top, low, tall] = pad;
    let half = |y: f32| { let s = (y / tall + 0.5).clamp(0.0, 1.0); low + (top - low) * ease(0.0, 0.55, s) };
    let soft = Mesh::grid(40, 40, |s, t| {
        let (p, q) = (2.0 * s - 1.0, 2.0 * t - 1.0);
        let e = (1.0 - p.abs().powi(8)).max(0.0).powf(0.35) * (1.0 - q.abs().powi(8)).max(0.0).powf(0.35);
        let y = 0.5 * tall * p + 0.012;
        on(half(y - 0.012) * q, y, -0.016 + 0.036 * e)
    });
    let mut blades = Mesh::default();
    for s in [-1.0f32, 1.0] {
        blades.add(&Mesh::grid(30, 10, |k, t| {
            let x = 0.035 + (0.955 * (r * r - drop * drop).sqrt() - 0.035) * k;
            let w = 0.030 + 0.014 * (2.0 * k - 1.0).powi(2);
            on(s * x, -0.40 * drop - 0.60 * drop * k.powf(0.8) + w * (1.0 - 2.0 * t), -0.030 + 0.028 * k.powi(2))
        }).thick(0.006));
    }
    [soft, blades]
}

/// The dash as one skin: `line` its section (behind the front axle, height), `half` its width.
pub(crate) fn board(line: &[[f32; 2]], half: f32) -> Mesh {
    let c = Curve::new(line);
    Mesh::grid((c.len() / 0.007) as usize, (half / 0.006) as usize, |s, t| { let [u, h] = c.at(c.len() * s); at(u, half * (2.0 * t - 1.0), h) })
}

/// Two stalks out of the column behind the wheel, flat toward their ends.
pub(crate) fn stalks(mid: Vec3, axis: Vec3, long: f32) -> Mesh {
    let n = axis.normalize();
    let up = (Vec3::Y - n * n.y).normalize();
    let right = up.cross(n);
    let o = mid - n * 0.085;
    [-1.0f32, 1.0].iter().fold(Mesh::default(), |m, s| {
        let l = path(&[o + right * 0.03 * *s, o + right * 0.5 * long * *s + up * 0.012, o + right * long * *s + up * 0.026], 0.008);
        m.with(&Mesh::sweep(&l, &crate::kit::ellipse(0.010, 0.0055, 14), true, false, |_| up, |t| 0.72 + 0.28 * ease(0.45, 0.6, t)))
    })
}
