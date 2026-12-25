//! From the plan to the pieces of its armour, and to a body for a game.

use super::{Link, Look, Part, Piece, Plan, hash};
use crate::coat::smooth;
use crate::flesh::Body;
use crate::macaw::lone;
use crate::wing::Clay;
use bevy_math::{Quat, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

/// How near the body of a game is seen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Near {
    Close,
    Far,
}

/// Stretches of a limb end in rounded knuckles.
const LIMB: [[f32; 2]; 13] = [
    [0.0, 0.0],
    [0.006, 0.34],
    [0.03, 0.56],
    [0.08, 0.70],
    [0.17, 0.84],
    [0.32, 0.91],
    [0.55, 0.88],
    [0.75, 0.92],
    [0.88, 1.05],
    [0.945, 1.04],
    [0.975, 0.86],
    [0.993, 0.52],
    [1.0, 0.0],
];

/// A flat limb is a leaf: widest a third of the way, narrow at the knee.
const LEAF: [f32; 13] = [
    0.0, 0.30, 0.46, 0.62, 0.84, 1.0, 0.98, 0.88, 0.78, 0.72, 0.60, 0.38, 0.0,
];

/// The limb of a crab widens to the knee.
const CRAB: [[f32; 2]; 13] = [
    [0.0, 0.0],
    [0.005, 0.42],
    [0.02, 0.62],
    [0.07, 0.70],
    [0.17, 0.78],
    [0.32, 0.90],
    [0.52, 0.99],
    [0.70, 1.03],
    [0.86, 1.03],
    [0.955, 0.98],
    [0.985, 0.80],
    [0.997, 0.45],
    [1.0, 0.0],
];

/// The limb of a spider crab starts thin and ends in a cuff, in which the next
/// one turns.
const CUFF: [[f32; 2]; 13] = [
    [0.0, 0.0],
    [0.01, 0.40],
    [0.05, 0.56],
    [0.13, 0.70],
    [0.28, 0.88],
    [0.50, 0.98],
    [0.72, 0.98],
    [0.85, 1.02],
    [0.925, 1.13],
    [0.965, 1.16],
    [0.985, 1.04],
    [0.997, 0.62],
    [1.0, 0.0],
];

/// The wrist of a great claw is a knuckle.
const WRIST: [[f32; 2]; 13] = [
    [0.0, 0.0],
    [0.01, 0.30],
    [0.05, 0.60],
    [0.12, 0.74],
    [0.24, 0.92],
    [0.38, 1.0],
    [0.54, 1.04],
    [0.70, 1.04],
    [0.82, 0.98],
    [0.91, 0.82],
    [0.965, 0.56],
    [0.992, 0.22],
    [1.0, 0.0],
];

fn round(form: &[[f32; 2]; 13], l: &Link) -> Rows {
    form.iter()
        .map(|&[t, r]| {
            (
                vec3(0.0, 0.0, t * l.long),
                vec3(l.wide * r, l.high * r, l.high * r),
            )
        })
        .unzip()
}

fn limb(l: &Link) -> Rows {
    let flat = l.high > 1.55 * l.wide;
    LIMB.iter()
        .zip(LEAF)
        .map(|(&[t, r], leaf)| {
            let high = l.high * if flat { leaf } else { r };
            (vec3(0.0, 0.0, t * l.long), vec3(l.wide * r, high, high))
        })
        .unzip()
}

/// A thorn: stout at its root, bent a little forward.
fn spike(at: Vec3, way: Vec3, long: f32, wide: f32) -> Rows {
    let way = way.normalize_or(Vec3::Y);
    let bend = vec3(0.0, 0.0, 0.18 * long);
    [
        [-0.25, 1.15],
        [0.0, 1.0],
        [0.25, 0.74],
        [0.55, 0.44],
        [0.82, 0.20],
        [1.0, 0.0],
    ]
    .iter()
    .map(|&[t, r]| {
        (
            at + way * long * t + bend * t * t.max(0.0),
            Vec3::splat(wide * r),
        )
    })
    .unzip()
}

/// A blunt spine that grows out of a crusted shell with a wide foot.
fn spine(at: Vec3, way: Vec3, long: f32, wide: f32) -> Rows {
    let way = way.normalize_or(Vec3::Y);
    [
        [-0.25, 1.75],
        [0.0, 1.45],
        [0.16, 1.02],
        [0.38, 0.72],
        [0.66, 0.50],
        [0.87, 0.32],
        [0.97, 0.16],
        [1.0, 0.0],
    ]
    .iter()
    .map(|&[t, r]: &[f32; 2]| (at + way * long * t, Vec3::splat(wide * r)))
    .unzip()
}

/// A blade that is wide in the middle and round at its end.
fn blade(long: f32, wide: f32, thick: f32) -> Rows {
    [
        [0.0, 0.0],
        [0.01, 0.42],
        [0.10, 0.60],
        [0.28, 0.82],
        [0.50, 0.97],
        [0.70, 1.0],
        [0.84, 0.93],
        [0.93, 0.74],
        [0.98, 0.45],
        [1.0, 0.0],
    ]
    .iter()
    .map(|&[t, r]| {
        let h = thick * (1.0 - 0.72 * t) * if r > 0.0 { 1.0 } else { 0.0 };
        (vec3(0.0, 0.0, -t * long), vec3(wide * r, h, h))
    })
    .unzip()
}

type Rows = (Vec<Vec3>, Vec<Vec3>);

/// The pieces so far; new ones ride on `bone`.
struct Heap {
    all: Vec<Piece>,
    bone: usize,
    side: f32,
    hairs: f32,
}

impl Heap {
    fn put(
        &mut self,
        part: Part,
        [nth, seg]: [usize; 2],
        full: f32,
        (way, size): Rows,
    ) -> &mut Piece {
        let (bone, side) = (self.bone, self.side);
        self.all.push(Piece {
            bone,
            part,
            nth,
            seg,
            side,
            way,
            size,
            up: Vec3::Y,
            full,
            fork: None,
        });
        self.all.last_mut().expect("it was put there")
    }

    fn hair(&mut self, at: Vec3, way: Vec3, wide: f32) {
        let end = way + vec3(0.0, -0.14 * way.length(), 0.0);
        let way = (0..4)
            .map(|i| i as f32 / 3.0)
            .map(|t| at + way.lerp(end, t) * t)
            .collect();
        let size = [1.0f32, 0.8, 0.5, 0.1]
            .map(|k| Vec3::splat(k * wide))
            .to_vec();
        self.put(Part::Hair, [0, 0], 1.0, (way, size));
    }

    /// How many bristles to draw of so many.
    fn many(&self, n: f32) -> usize {
        (n * self.hairs) as usize
    }

    /// Rows of thorns on a limb, as far as `end`: where round it, how many, and
    /// how long.
    fn thorny(&mut self, on: &Piece, end: f32, rows: &[(f32, usize, f32)]) {
        for &(u, many, long) in rows {
            for i in 0..many {
                let t = 0.12 + 0.82 * (i as f32 + 0.5) / many as f32;
                let size = long * (0.7 + 0.5 * t);
                let (foot, out) = on.form(u * self.side.signum(), t * end);
                let rows = spike(foot, out + Vec3::Z * 0.75, size, 0.30 * size);
                self.put(Part::Thorn, [i, on.part as usize], 1.0, rows);
            }
        }
    }
}

fn own(a: f32, b: f32) -> f32 {
    hash(vec2(a, b)) - 0.5
}

fn turned((way, size): Rows, turn: Quat, at: Vec3) -> Rows {
    (way.into_iter().map(|p| at + turn * p).collect(), size)
}

/// A knob: half an egg.
fn knob(at: Vec3, out: Vec3, r: f32) -> Rows {
    [
        [-0.6, 0.9],
        [0.0, 1.0],
        [0.40, 0.90],
        [0.72, 0.66],
        [0.92, 0.36],
        [1.0, 0.0],
    ]
    .iter()
    .map(|&[t, k]| (at + out * t * r, Vec3::splat(r * k)))
    .unzip()
}

impl Plan {
    fn shell_rows(&self) -> Rows {
        self.shell
            .iter()
            .map(|r| (vec3(0.0, r[1], r[0]), vec3(r[2], r[3], r[4])))
            .unzip()
    }

    /// How much of its shell lies behind the horns of a forked snout.
    #[must_use]
    pub fn trunk(&self) -> f32 {
        let end = self.fork.map_or(f32::MAX, |f| f[0]);
        let rows = self.shell.len() as f32 - 1.0;
        let on = self.shell.iter().filter(|r| r[0] > end).count() as f32;
        (rows - (on - 2.0).max(0.0)) / rows
    }

    /// All its armour. `hairs` is the share of its bristles that are drawn.
    #[must_use]
    pub fn pieces(&self, hairs: f32) -> Vec<Piece> {
        let mut h = Heap {
            all: Vec::new(),
            bone: 0,
            side: 0.0,
            hairs: hairs * self.hairy,
        };
        self.put_shell(&mut h);
        self.put_tail(&mut h);
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            h.side = side;
            self.put_head(&mut h, i);
            self.put_claw(&mut h, i);
            self.put_legs(&mut h, i);
        }
        h.all
    }

    fn put_shell(&self, h: &mut Heap) {
        let shell = h.put(Part::Shell, [0, 0], self.full, self.shell_rows());
        shell.fork = self.fork;
        let shell = shell.clone();
        let trunk = self.trunk();
        // Thorns: those named, on both sides, and rows of small ones.
        for (i, t) in self.thorns.iter().enumerate() {
            for side in [1.0f32, -1.0] {
                if t.u == 0.0 && side < 0.0 {
                    continue;
                }
                h.side = if t.u == 0.0 { 0.0 } else { side };
                let (at, out) = shell.form(t.u * side, t.t * trunk);
                let way = Vec3::from(t.way) * vec3(side, 1.0, 1.0);
                let rows = if self.moss > 0 {
                    spine(at - out * 0.5 * t.wide, way, t.long, t.wide)
                } else {
                    spike(at, way, t.long, t.wide)
                };
                h.put(Part::Thorn, [i, 0], 1.0, rows);
            }
        }
        let (many, long) = self.rough;
        for i in 0..many {
            let n = i as f32;
            // Spread evenly, with a shake.
            let t = 0.14 + 0.72 * ((n * 0.618_034).fract() + 0.02 * own(n, 1.0));
            let u = 0.30 * (2.0 * (n + 0.5) / many as f32 - 1.0) + 0.01 * own(n, 2.0);
            let (at, out) = shell.form(u, t * trunk);
            // The face has none but those named.
            if at.z
                > 0.62
                    * self
                        .fork
                        .map_or(self.shell[self.shell.len() - 1][0], |f| f[0])
            {
                continue;
            }
            let size = long * (0.45 + 0.75 * t + 0.4 * own(n, 3.0));
            h.side = u.signum();
            h.put(
                Part::Thorn,
                [100 + i as usize, 0],
                1.0,
                if self.sideways {
                    // Those of a crab stand up from it, blunt.
                    spine(
                        at - out * 0.8,
                        out + Vec3::Z * 0.15,
                        size + 0.8,
                        0.62 * size,
                    )
                } else {
                    spike(at, out * 0.42 + Vec3::Z, size, 0.42 * size)
                },
            );
            // Bristles stand before each.
            for k in 0..h.many(7.0) {
                let a = n * 9.0 + k as f32;
                let at = at + vec3(own(a, 5.0), 0.0, 1.0) * size * 0.9 - out * 0.3;
                h.hair(
                    at,
                    (out + vec3(own(a, 6.0), own(a, 7.0), 0.9)) * size * 0.42,
                    0.10,
                );
            }
        }
        // Weed stands in tufts, thickest on its back.
        for i in 0..self.moss {
            let n = 700.0 + i as f32;
            let t = 0.12 + 0.80 * (n * 0.618_034).fract();
            let u = 0.42 * own(n, 1.0) * (0.6 + 0.8 * own(n, 9.0).abs());
            for k in 0..h.many(90.0) {
                let a = n * 61.0 + k as f32;
                let (at, out) =
                    shell.form(u + 0.030 * own(a, 2.0), (t + 0.045 * own(a, 3.0)) * trunk);
                let long = (1.8 + 4.5 * (own(n, 4.0) + 0.5)) * (0.6 + 0.8 * (own(a, 5.0) + 0.5));
                let way = out + 1.5 * vec3(own(a, 6.0), own(a, 7.0), own(a, 8.0));
                h.hair(at - out * 0.4, way.normalize() * long, 0.20);
                if let Some(blade) = h.all.last_mut() {
                    blade.nth = 1 + i as usize;
                }
            }
        }
        h.side = 0.0;
    }

    fn put_tail(&self, h: &mut Heap) {
        let Some(tail) = &self.tail else {
            return;
        };
        for (i, &[long, wide, top, low]) in tail.rings.iter().enumerate() {
            h.bone = 1 + i;
            h.side = 0.0;
            let k = tail.rings.get(i + 1).map_or(0.92, |r| r[1] / wide);
            // Its front slides under the ring before.
            let rows = [
                [4.5, 0.0],
                [4.4, 0.86],
                [2.0, 0.92],
                [-0.10 * long, 0.965],
                [-0.45 * long, 1.0],
                [-0.80 * long, 0.50 + 0.52 * k],
                [-1.03 * long, 0.48 + 0.53 * k],
                [-1.10 * long, 0.47 + 0.51 * k],
                [-1.11 * long, 0.0],
            ];
            let rows = rows
                .iter()
                .map(|&[z, r]| (vec3(0.0, 0.0, z), vec3(wide * r, top * r, low * r)))
                .unzip();
            h.put(Part::Ring, [i, 0], 0.92, rows);
            for side in [1.0f32, -1.0] {
                h.side = side;
                // Side plates end in a tooth that points back.
                let f = tail.flap;
                let root = vec3(side * wide * 0.94, 0.05 * low, -0.45 * long);
                let rows = [
                    [0.0, 0.0],
                    [0.02, 0.46],
                    [0.30, 0.52],
                    [0.60, 0.44],
                    [0.85, 0.24],
                    [1.0, 0.0],
                ]
                .iter()
                .map(|&[t, r]| {
                    let at = vec3(side * 0.06 * f * (1.0 - t), -f * t, -0.40 * f * t * t);
                    (root + at, vec3(r * long * 0.95, 2.4 * r, 2.4 * r))
                })
                .unzip();
                h.put(Part::Flap, [i, 0], 0.9, rows).up = vec3(side, 0.0, 0.0);
                for j in 0..h.many(26.0) {
                    let n = j as f32 + 40.0 * i as f32;
                    let t = 0.15 + 0.8 * own(n, 1.0).abs() * 2.0;
                    let at = root
                        + vec3(
                            0.0,
                            -f * t,
                            -0.40 * f * t * t - 0.42 * long * (1.0 - 0.8 * t),
                        );
                    h.hair(at, vec3(side * 0.6 * own(n, 2.0), -0.9, -1.2) * 2.6, 0.09);
                }
                if i < 5 && tail.paddle > 0.0 {
                    let turn = Quat::from_rotation_y(0.25 * side)
                        * Quat::from_rotation_x(-0.95 - 0.08 * i as f32);
                    let at = vec3(side * wide * 0.55, -0.80 * low, -0.40 * long);
                    let rows = blade(tail.paddle, 0.27 * tail.paddle, 0.8);
                    h.put(Part::Paddle, [i, 0], 1.0, turned(rows, turn, at));
                }
            }
        }
        h.bone = self.bones().fan;
        let [mid, outer] = tail.fan;
        for k in -2i32..=2 {
            let (long, wide) = if k == 0 {
                (mid[0], mid[1])
            } else {
                (outer[0], outer[1])
            };
            h.side = k.signum() as f32;
            let last = tail.rings[5];
            let a = -tail.spread * k as f32;
            let turn = Quat::from_rotation_y(a);
            let at = vec3(
                0.42 * last[1] * k.signum() as f32,
                -0.9 * k.abs() as f32,
                -0.5,
            );
            let rows = turned(blade(long, wide, 1.7), turn, at);
            h.put(Part::Fan, [k.unsigned_abs() as usize, 0], 1.0, rows);
            for j in 0..h.many(230.0) {
                // A fringe round the end of each blade.
                let n = j as f32 + 300.0 * k as f32;
                let f = 1.25 * (2.0 * own(n, 1.0));
                let edge = vec3(f.sin() * wide * 0.99, 0.0, -long * (0.72 + 0.275 * f.cos()));
                let way = vec3(f.sin() * 0.8, 0.15 * own(n, 2.0), -0.9 * f.cos() - 0.35);
                h.hair(
                    at + turn * edge,
                    turn * way * long * 0.085 * (0.8 + own(n, 3.0)),
                    0.085,
                );
            }
        }
        h.bone = 0;
    }

    fn put_head(&self, h: &mut Heap, i: usize) {
        let flip = vec3(h.side, 1.0, 1.0);
        h.bone = 0;
        // The eye on its stalk.
        let e = &self.eye;
        let (root, way) = (
            Vec3::from(e.root) * flip,
            (Vec3::from(e.way) * flip).normalize(),
        );
        let r = e.ball;
        // In a crusted shell the ball sits in a cup.
        let cup = if self.moss > 0 { 1.38 } else { 1.0 };
        let rows = [
            [-0.2, 0.55],
            [0.1, 0.62],
            [0.6, 0.70],
            [0.92, 0.90],
            [1.0, 0.92],
            [1.02, 0.0],
        ]
        .iter()
        .map(|&[t, k]| (root + way * t * e.stalk, Vec3::splat(k * r * cup)))
        .unzip();
        h.put(Part::Stalk, [0, 0], 1.0, rows);
        let mid = root + way * (e.stalk + 0.35 * r);
        let rows = (0..=12)
            .map(|j| {
                let a = j as f32 / 12.0 * PI;
                (
                    mid - way * a.cos() * r * 1.08 * e.oval,
                    Vec3::splat(a.sin().max(0.0) * r),
                )
            })
            .unzip();
        h.put(Part::Eye, [0, 0], 1.0, rows);
        // The feet before its mouth.
        for (k, q) in self.plates.iter().enumerate() {
            if q.at[0] == 0.0 && h.side < 0.0 {
                continue;
            }
            let [x, y, z] = q.size;
            let lean = Quat::from_rotation_z(q.splay * h.side) * Quat::from_rotation_x(q.lean);
            let rows = [
                [-1.0f32, 0.0],
                [-0.97, 0.45],
                [-0.86, 0.74],
                [-0.55, 0.96],
                [0.0, 1.0],
                [0.55, 0.96],
                [0.86, 0.74],
                [0.97, 0.45],
                [1.0, 0.0],
            ]
            .iter()
            .map(|&[t, r]| {
                (
                    Vec3::from(q.at) * flip + lean * Vec3::Y * t * y,
                    vec3(x * r, z * r, z * r),
                )
            })
            .unzip();
            let crusted = self.moss > 0;
            let plate = h.put(
                Part::Mouth,
                [q.tone, k],
                if crusted { 1.05 } else { 0.80 },
                rows,
            );
            plate.up = lean * Vec3::Z;
            let plate = plate.clone();
            // Bristles stand along its edges.
            for j in 0..if crusted { h.many(70.0) } else { 0 } {
                let n = (97 * k + j) as f32;
                let edge = if j % 2 == 0 { 0.25 } else { -0.25 };
                let (at, out) =
                    plate.form(edge + 0.03 * own(n, 1.0), 0.06 + 0.88 * (n * 0.618).fract());
                let way =
                    out + lean * Vec3::Z * 0.8 + 0.5 * vec3(own(n, 2.0), own(n, 3.0), own(n, 4.0));
                h.hair(at - out * 0.3, way * (1.6 + 1.2 * own(n, 5.0)), 0.09);
            }
        }
        let (root, long, thick) = self.mouth;
        let root = Vec3::from(root) * flip;
        if !self.doors {
            // Two pairs of jaw feet: forward under the head, then up before
            // the mouth.
            for (pair, k) in [1.0f32, 0.68].into_iter().enumerate() {
                let at = root + vec3(-h.side * 0.35, 0.22, 0.22) * (1.0 - k) * long;
                let way = [
                    vec3(0.0, 0.0, -0.10),
                    vec3(0.0, -0.06, 0.40),
                    vec3(-0.03 * h.side, 0.06, 0.62),
                    vec3(-0.06 * h.side, 0.26, 0.64),
                ];
                for j in 0..3 {
                    let run = (way[j + 1] - way[j]) * long * k;
                    let wide = thick * k * [1.0, 0.86, 0.70][j];
                    let l = Link {
                        long: run.length() + 0.7 * wide,
                        wide,
                        high: 1.25 * wide,
                    };
                    let turn = super::stand::along(run, Vec3::Y);
                    let from = at + way[j] * long * k;
                    h.put(
                        Part::Mouth,
                        [10 + pair, j],
                        0.9,
                        turned(limb(&l), turn, from),
                    );
                    for i in 0..h.many(if j == 0 { 60.0 } else { 90.0 }) {
                        let n = i as f32 + 100.0 * j as f32 + 300.0 * pair as f32;
                        let t = 0.10 + 0.85 * (n * 0.618).fract();
                        let out = vec3(
                            -h.side * (0.9 + own(n, 1.0)),
                            -0.35 + own(n, 2.0),
                            0.55 + own(n, 3.0),
                        );
                        h.hair(
                            from + run * t + out.normalize() * wide * 0.8,
                            out * wide * 0.95,
                            0.07,
                        );
                    }
                }
            }
        }
        if self.scale[0] > 0.0 {
            let f = &self.feelers[0];
            let way = Vec3::from(f.way) * flip + vec3(0.10 * h.side, 0.10, 0.6);
            let bend = super::stand::along(way, Vec3::Y) * Quat::from_rotation_y(PI);
            let rows = blade(self.scale[0], self.scale[1], 0.12 * self.scale[1]);
            let r = f.base[0][1];
            let at = Vec3::from(f.root) * flip + vec3(h.side * r * 0.5, 0.9 * r, -0.4 * r);
            h.put(Part::Paddle, [9, 0], 1.0, turned(rows, bend, at));
        }
        // Feelers: three stout stretches, then a whip.
        for (k, f) in self.feelers.iter().enumerate() {
            h.bone = self.bones().feeler + 2 * k + i;
            let bend = Vec3::from(f.bend) * vec3(h.side, 1.0, 1.0);
            let mut at = Vec3::ZERO;
            for (s, &[long, r]) in f.base.iter().enumerate() {
                let turn = super::stand::along(Vec3::Z + bend * (0.10 * s as f32), Vec3::Y);
                let l = Link {
                    long: long * 1.06,
                    wide: r,
                    high: r * 0.92,
                };
                h.put(Part::Base, [k, s], 0.95, turned(limb(&l), turn, at));
                if self.rough.0 > 0 && k == 0 {
                    for j in 0..9 {
                        let a = (j as f32 * 2.4 + s as f32).sin_cos();
                        let t = 0.2 + 0.75 * (j as f32 + 0.5) / 9.0;
                        let out = vec3(a.0, a.1, 0.0);
                        let rows = spike(
                            out * r * 0.86 + Vec3::Z * t * long,
                            out + Vec3::Z * 0.9,
                            r * 0.52,
                            r * 0.20,
                        );
                        h.put(
                            Part::Thorn,
                            [j, Part::Base as usize],
                            1.0,
                            turned(rows, turn, at),
                        );
                    }
                }
                at += turn * Vec3::Z * long;
            }
            let [long, r] = f.whip;
            for w in 0..f.whips {
                let fork = if f.whips > 1 {
                    (w as f32 - 0.5) * 0.5
                } else {
                    0.0
                };
                let from = Vec3::Z + bend * 0.25 + Vec3::Y * fork;
                let rows = (0..=16)
                    .map(|j| {
                        let t = j as f32 / 16.0;
                        let p = at
                            + from.normalize() * long * t
                            + bend * long * 0.55 * t * t * (1.0 + 0.4 * fork);
                        (
                            p,
                            Vec3::splat(
                                r * (1.0 - 0.86 * t.powf(0.8)) * if j == 16 { 0.0 } else { 1.0 },
                            ),
                        )
                    })
                    .unzip();
                h.put(Part::Whip, [k, w], 1.0, rows);
            }
        }
        h.bone = 0;
    }

    fn put_claw(&self, h: &mut Heap, i: usize) {
        let Some(c) = &self.claw else {
            return;
        };
        let first = self.bones().arm + 4 * i;
        let stout = if i == 0 { 1.0 } else { c.other };
        for k in 0..2 {
            h.bone = first + k;
            let rows = match (self.sideways, k) {
                (true, 0) if self.moss > 0 => round(&CUFF, &c.arm[k]),
                (true, 0) => round(&CRAB, &c.arm[k]),
                (true, _) => round(&WRIST, &c.arm[k]),
                _ => limb(&c.arm[k]),
            };
            let arm = h.put(Part::Arm, [k, k], 0.9, rows).clone();
            // Pale knobs all over the arms of the crusted.
            for j in 0..if self.moss > 0 { 26 } else { 0 } {
                let n = (31 * k + j) as f32 + 400.0;
                let t = 0.14 + 0.72 * (n * 0.754_878).fract();
                let (at, out) = arm.form((n * 0.569_84).fract(), t);
                let size = 1.3 + 1.1 * own(n, 1.0);
                let rows = spine(at - out * 0.6, out, size + 1.2, size);
                h.put(Part::Thorn, [300 + j, 0], 1.0, rows);
            }
            h.thorny(
                &arm,
                1.0,
                &[
                    (-0.12, 2, 0.13 * c.arm[k].long),
                    (-0.24, 2, 0.10 * c.arm[k].long),
                ],
            );
        }
        h.bone = first + 2;
        let Link { long, wide, high } = c.arm[2];
        let (long, wide, high) = (long * stout, wide * stout, high * stout);
        let (n, r) = (c.knobs.0, c.knobs.1 * stout);
        // Palm and fixed finger. The finger is what is left below the gap.
        let p = c.palm;
        let rows: [[f32; 5]; 14] = [
            // along, middle, width, above, below
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.005, 0.0, 0.40, 0.36, 0.34],
            [0.05, 0.0, 0.56, 0.52, 0.50],
            [0.16, 0.0, 0.84, 0.82, 0.80],
            [0.55 * p, 0.0, 1.0, 1.0, 0.98],
            [0.85 * p, 0.0, 0.98, 0.94, 0.98],
            [p, -0.06, 0.90, 0.66, 0.88],
            [p + 0.05, -0.20, 0.80, 0.34, 0.70],
            [p + 0.14, -0.30, 0.66, 0.24, 0.52],
            [p + 0.45 * (1.0 - p), -0.32, 0.54, 0.22, 0.42],
            [p + 0.70 * (1.0 - p), -0.26, 0.42, 0.20, 0.32],
            [p + 0.88 * (1.0 - p), -0.16, 0.28, 0.16, 0.22],
            [0.985, -0.05, 0.13, 0.10, 0.12],
            [1.0, -0.02, 0.0, 0.0, 0.0],
        ];
        let rows: Rows = rows
            .iter()
            .map(|r| {
                let bend = c.hook * high * smooth(p, 1.0, r[0]).powi(2);
                (
                    vec3(0.0, r[1] * high + bend, r[0] * long),
                    vec3(r[2] * wide, r[3] * high, r[4] * high),
                )
            })
            .unzip();
        let hand = h.put(Part::Hand, [i, 2], 0.95, rows).clone();
        for j in 0..n {
            let t = (j as f32 + 0.5) / n as f32;
            let big = 0.75 + 0.55 * (t * 5.0 + 1.0).sin().abs() - 0.45 * t;
            let (at, _) = hand.form(0.0, (7.4 + 5.0 * t) / 13.0);
            h.put(
                Part::Knob,
                [j as usize, 0],
                1.0,
                knob(at - Vec3::Y * 0.25 * r, Vec3::Y, r * big),
            );
        }
        h.thorny(&hand, 6.0 / 13.0, &[(-0.02, 4, 0.10 * high * 2.0)]);
        // The finger that moves, from its hinge.
        h.bone = first + 3;
        let reach = long * (1.0 - p) * 1.03;
        let rows = [
            [-0.12, 0.0, 0.0],
            [-0.11, 0.42, 0.24],
            [0.0, 0.62, 0.36],
            [0.10, 0.62, 0.38],
            [0.30, 0.52, 0.33],
            [0.55, 0.42, 0.27],
            [0.78, 0.30, 0.19],
            [0.93, 0.17, 0.11],
            [1.0, 0.0, 0.0],
        ]
        .iter()
        .map(|&[t, x, y]| {
            let bend = 0.16 * (t * PI).sin() - (c.hook + 0.16) * t.max(0.0).powi(2);
            (
                vec3(0.0, bend * high, t * reach),
                vec3(x * wide, y * high, y * high),
            )
        })
        .unzip();
        let finger = h.put(Part::Finger, [i, 3], 0.95, rows).clone();
        for j in 0..n {
            let t = (j as f32 + 0.5) / n as f32;
            let big = 0.75 + 0.5 * (t * 6.0 + 2.2).sin().abs() - 0.45 * t;
            let (at, _) = finger.form(0.5, (2.9 + 4.4 * t) / 8.0);
            h.put(
                Part::Knob,
                [j as usize, 1],
                1.0,
                knob(at + Vec3::Y * 0.25 * r, Vec3::NEG_Y, r * big),
            );
        }
    }

    fn put_legs(&self, h: &mut Heap, i: usize) {
        let leg = |l: &Link| {
            // Those of the shore crab are leaves.
            if self.moss > 0 {
                round(&CUFF, l)
            } else if self.sideways && l.high < 1.9 * l.wide {
                round(&CRAB, l)
            } else {
                limb(l)
            }
        };
        for (k, l) in self.legs.iter().enumerate() {
            let b = self.bones().leg + 6 * k + 3 * i;
            let [thigh, wrist, shin, claw] = l.links;
            // The hip sits in the breast.
            h.bone = b;
            let hip = Link {
                long: thigh.long * 0.26,
                wide: thigh.wide * 1.12,
                high: thigh.high * 1.10,
            };
            h.put(
                Part::Leg,
                [k, 0],
                1.0,
                turned(
                    leg(&hip),
                    Quat::IDENTITY,
                    vec3(0.0, 0.0, -0.10 * thigh.long),
                ),
            );
            let long = Link {
                long: thigh.long * 0.86,
                ..thigh
            };
            h.put(
                Part::Leg,
                [k, 0],
                0.95,
                turned(
                    leg(&long),
                    Quat::IDENTITY,
                    vec3(0.0, 0.0, 0.14 * thigh.long),
                ),
            );
            h.bone = b + 1;
            h.put(
                Part::Leg,
                [k, 1],
                0.95,
                turned(
                    leg(&Link {
                        long: wrist.long + 0.75 * wrist.wide,
                        ..wrist
                    }),
                    Quat::IDENTITY,
                    vec3(0.0, 0.0, -0.55 * wrist.wide),
                ),
            );
            h.put(
                Part::Leg,
                [k, 2],
                0.95,
                turned(
                    leg(&Link {
                        long: shin.long + 0.95 * shin.wide,
                        ..shin
                    }),
                    Quat::IDENTITY,
                    vec3(0.0, 0.0, wrist.long - 0.55 * shin.wide),
                ),
            );
            h.bone = b + 2;
            // The claw: a bent nail, or a pair of pincers.
            let nail = |bend: f32, thin: f32| -> Rows {
                [
                    [-0.03, 0.0],
                    [-0.02, 0.45],
                    [0.02, 0.78],
                    [0.08, 0.98],
                    [0.30, 0.86],
                    [0.60, 0.62],
                    [0.85, 0.34],
                    [0.96, 0.16],
                    [1.0, 0.0],
                ]
                .iter()
                .map(|&[t, r]| {
                    let at = vec3(0.0, bend * claw.long * (t * PI).sin(), t * claw.long);
                    (
                        at,
                        vec3(
                            claw.wide * r * thin,
                            claw.high * r * thin,
                            claw.high * r * thin,
                        ),
                    )
                })
                .unzip()
            };
            if l.nip {
                for way in [1.0f32, -1.0] {
                    let turn = Quat::from_rotation_x(-0.10 * way);
                    h.put(
                        Part::Leg,
                        [k, 3],
                        1.0,
                        turned(
                            nail(0.05 * way, 0.62),
                            turn,
                            vec3(0.0, 0.34 * claw.high * way, 0.0),
                        ),
                    );
                }
            } else {
                h.put(Part::Leg, [k, 3], 1.0, nail(0.07, 1.0));
            }
            for j in 0..h.many(60.0) {
                let n = j as f32 + 70.0 * k as f32;
                let t = 0.05 + 0.80 * (n * 0.618).fract();
                let (s, c) = (own(n, 2.0) * TAU).sin_cos();
                let r = (1.0 - 0.7 * t) * 0.85;
                let at = vec3(s * claw.wide * r, c * claw.high * r, t * claw.long);
                h.hair(at, vec3(s, c, 1.1) * claw.wide * 0.75, 0.075);
            }
        }
    }

    /// A body for a game, on the bones that [`Plan::stand`] and a
    /// [`super::Crawler`] move. Draw both sides.
    #[must_use]
    pub fn grow(&'static self, near: Near) -> Body {
        let mut c = Clay::default();
        // A small one has as many corners as a great one.
        let step = if near == Near::Close { 2.0 } else { 9.0 } * (self.high / 30.0).min(1.0);
        for p in self.pieces(0.0) {
            let small = matches!(p.part, Part::Knob | Part::Thorn);
            if near == Near::Far && (small || p.part == Part::Paddle) {
                continue;
            }
            let (long, round) = p.span();
            let least = if small {
                5.0
            } else if near == Near::Close {
                9.0
            } else {
                5.0
            };
            let across = (round / step).clamp(least, 90.0) as usize;
            let rows = (long / step).clamp(least, 110.0) as usize;
            let mut rough = 0.0;
            let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
                .map(|k| {
                    let (u, t) = (
                        (k % (across + 1)) as f32 / across as f32,
                        (k / (across + 1)) as f32 / rows as f32,
                    );
                    let (at, look): (Vec3, Look) = p.skin(self.paint, u, t);
                    rough += look.rough;
                    (at, look.colour)
                })
                .collect();
            let out = |k: usize| {
                p.form(
                    (k % (across + 1)) as f32 / across as f32,
                    (k / (across + 1)) as f32 / rows as f32,
                )
                .1
            };
            let rough = rough / grid.len() as f32;
            c.sheet(across, rows, &grid, out, [rough, 0.0], |_| {
                lone(p.bone as u8)
            });
        }
        if let Some(h) = self.house {
            let bone = self.bones().house as u8;
            let (around, along) = match near {
                Near::Close => (56, 460),
                Near::Far => (18, 110),
            };
            for inside in [false, true] {
                let (across, rows) = (around, if inside { along / 16 } else { along });
                let at = |k: usize| {
                    let (v, u) = (
                        (k % (across + 1)) as f32 / across as f32,
                        (k / (across + 1)) as f32 / rows as f32,
                    );
                    if inside { h.inside(u, v) } else { h.skin(u, v) }
                };
                let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
                    .map(at)
                    .map(|(p, _, look)| (p, look.colour))
                    .collect();
                let out = |k: usize| {
                    let (p, to, _) = at(k);
                    (to - p).normalize_or(Vec3::Y)
                };
                c.sheet(across, rows, &grid, out, [0.24, 0.0], |_| lone(bone));
            }
        }
        c.done(&vec![Vec3::ZERO; self.bones().all])
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ALL, Crawler, stand::Stance};
    use super::*;

    #[test]
    fn they_are_whole_and_walk() {
        for plan in ALL {
            let ground = |x: f32, z: f32| 0.01 * (x * 9.0).sin() * (z * 7.0).cos();
            for near in [Near::Close, Near::Far] {
                let body = plan.grow(near);
                println!("{}: {} vertices", plan.name, body.vertices.len());
                let n = body.vertices.len() as u32;
                assert!(body.indices.iter().all(|&i| i < n));
                assert!(
                    body.vertices
                        .iter()
                        .all(|v| v.pos.is_finite() && v.normal.is_finite() && v.colour.is_finite())
                );
                let mut one = Crawler::new(plan, Vec3::ZERO, 0.4, 1.0);
                // A small one goes less far in the same time.
                let to = vec3(0.6, 0.0, 0.4) * (plan.high / 30.0).min(1.0);
                let mut feet: Vec<Vec3> = Vec::new();
                for i in 0..1800 {
                    one.step(1.0 / 60.0, to, false);
                    let pose = one.pose(&ground);
                    assert_eq!(pose.joints.len(), body.rest.len());
                    assert!(
                        pose.joints
                            .iter()
                            .all(|(q, p)| q.is_finite() && p.is_finite())
                    );
                    // No foot jumps.
                    let first = plan.bones().leg;
                    let now: Vec<Vec3> = (0..2 * plan.legs.len())
                        .map(|k| pose.joints[first + 3 * k + 2].1)
                        .collect();
                    for (a, b) in now.iter().zip(&feet) {
                        assert!(
                            a.distance(*b) < 0.02,
                            "{} jumped {} m at {i}",
                            plan.name,
                            a.distance(*b)
                        );
                    }
                    feet = now;
                }
                assert!(
                    one.at.distance(to) < 0.15,
                    "{} is {} m off",
                    plan.name,
                    one.at.distance(to)
                );
            }
        }
    }

    /// Whatever stands on a shell or limb has its foot in it.
    #[test]
    fn nothing_floats() {
        for plan in ALL {
            let all = plan.pieces(0.0);
            let bones = plan.stand(&Stance::default(), &|_, _| 0.0);
            let put = |p: &Piece, v: Vec3| bones[p.bone].1 + bones[p.bone].0 * v;
            let mut skin = Vec::new();
            for p in all
                .iter()
                .filter(|p| !matches!(p.part, Part::Thorn | Part::Knob))
            {
                // The shell of the largest is as wide as a hand.
                let round = if p.part == Part::Shell { 160 } else { 40 };
                for k in 0..round * 60 {
                    let (at, _) =
                        p.form((k % round) as f32 / round as f32, (k / round) as f32 / 59.0);
                    skin.push(put(p, at));
                }
            }
            for p in all
                .iter()
                .filter(|p| matches!(p.part, Part::Thorn | Part::Knob))
            {
                let foot = put(p, p.way[0]);
                let far = skin
                    .iter()
                    .map(|s| s.distance(foot))
                    .fold(f32::MAX, f32::min);
                assert!(
                    far < 3.0 + p.size[0].x,
                    "{} {:?} {} {}: {far} mm off",
                    plan.name,
                    p.part,
                    p.nth,
                    p.seg
                );
            }
        }
    }
}
