//! Things people use, as models: a drinking fountain, a bar, an ashtray,
//! a basket with its ball, and what is held in the hand. The game draws them as [`Mesh`]es and the picture
//! tools (`examples/using_stills.rs`, `hoops_stills.rs`) photograph the same shapes.
//!
//! Everything lies as its [`foreplay_motion::using::Knack`] expects it: seen
//! from the one who uses it, who stands at the origin and looks along +Z.
use crate::mesh::{mat, Mesh, Vertex};
use bevy_math::{Quat, Vec3};
use foreplay_motion::ball::{Hoop, RADIUS};
use foreplay_motion::using::Lies;
use std::f32::consts::{PI, TAU};

const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

pub const STEEL: Vec3 = v(0.62, 0.61, 0.59);
pub const BRASS: Vec3 = v(0.80, 0.58, 0.28);
pub const OAK: Vec3 = v(0.34, 0.17, 0.075);
pub const WALNUT: Vec3 = v(0.16, 0.075, 0.036);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stuff {
    /// Colour from the corners; how rough, and how much of a clear coat.
    Solid {
        rough: f32,
        coat: f32,
    },
    Skin,
    Metal {
        rough: f32,
    },
    /// Clear with this index; the colour is what a centimetre lets through.
    Clear {
        index: f32,
    },
    /// Boards or stone: the colour changes along the grain, by place.
    Wood,
    Stone,
    /// Matsynth's snow. Its corners hold no colour but its state: density over 1000, lumps lying on it,
    /// depth (m). `groomed` in the way of +z.
    Snow {
        groomed: f32,
    },
}

fn hash(p: bevy_math::IVec3) -> f32 {
    let mut x = (p.x as u32).wrapping_mul(0x9E37_79B9)
        ^ (p.y as u32).wrapping_mul(0x85EB_CA6B)
        ^ (p.z as u32).wrapping_mul(0xC2B2_AE35);
    x = (x ^ (x >> 15)).wrapping_mul(0x2C1B_3C6D);
    ((x ^ (x >> 13)) & 0xFFFF) as f32 / 65535.0
}

/// Smooth noise, 0..1.
pub fn noise(p: Vec3) -> f32 {
    let (i, f) = (p.floor().as_ivec3(), p - p.floor());
    let f = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let at = |x, y, z| hash(i + bevy_math::IVec3::new(x, y, z));
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let row = |y, z| mix(at(0, y, z), at(1, y, z), f.x);
    mix(
        mix(row(0, 0), row(1, 0), f.y),
        mix(row(0, 1), row(1, 1), f.y),
        f.z,
    )
}

/// Something shapes can be built in.
pub trait Build {
    /// Triangles with a normal and a colour for each corner.
    fn add(&mut self, at: &[Vec3], normals: &[Vec3], colours: &[Vec3], tris: &[[u32; 3]], stuff: Stuff);

    /// A skin over rows of points; normals come from the neighbours.
    fn sheet(
        &mut self,
        rows: usize,
        cols: usize,
        round: bool,
        c: Vec3,
        stuff: Stuff,
        at: impl Fn(usize, usize) -> Vec3,
    ) {
        let all: Vec<(Vec3, Vec3)> = (0..rows * cols).map(|i| (at(i / cols, i % cols), c)).collect();
        self.painted(rows, cols, round, &all, stuff);
    }

    /// The same, with a colour for every point.
    fn painted(&mut self, rows: usize, cols: usize, round: bool, all: &[(Vec3, Vec3)], stuff: Stuff) {
        let p: Vec<Vec3> = all.iter().map(|a| a.0).collect();
        let next = |s: usize| {
            if round {
                (s + 1) % cols
            } else {
                (s + 1).min(cols - 1)
            }
        };
        let mut n = vec![Vec3::ZERO; p.len()];
        let mut tris = vec![];
        for r in 0..rows - 1 {
            for s in 0..if round { cols } else { cols - 1 } {
                let [a, b, c, d] = [
                    r * cols + s,
                    r * cols + next(s),
                    (r + 1) * cols + s,
                    (r + 1) * cols + next(s),
                ];
                for t in [[a, c, b], [b, c, d]] {
                    let f = (p[t[1]] - p[t[0]]).cross(p[t[2]] - p[t[0]]);
                    t.iter().for_each(|i| n[*i] += f);
                    tris.push(t.map(|i| i as u32));
                }
            }
        }
        // The outside is where the light has to come in.
        let volume: f32 = tris
            .iter()
            .map(|t: &[u32; 3]| {
                let [a, b, c] = t.map(|i| p[i as usize] - p[0]);
                a.dot(b.cross(c))
            })
            .sum();
        if round && volume < 0.0 {
            tris.iter_mut().for_each(|t| t.swap(1, 2));
            n.iter_mut().for_each(|n| *n = -*n);
        }
        let n: Vec<Vec3> = n.into_iter().map(|n| n.normalize_or(Vec3::Y)).collect();
        let dye: Vec<Vec3> = all.iter().map(|a| a.1).collect();
        self.add(&p, &n, &dye, &tris, stuff);
    }

    /// Turned on a lathe about `at`: radius and height, corners rounded by
    /// `r`; `wide` squeezes it across and deep.
    fn turned(
        &mut self,
        at: Vec3,
        turn: Quat,
        wide: [f32; 2],
        profile: &[(f32, f32)],
        r: f32,
        c: Vec3,
        stuff: Stuff,
    ) {
        let line = rounded(profile, r);
        self.sheet(line.len(), 72, true, c, stuff, |i, s| {
            let a = s as f32 / 72.0 * TAU;
            at + turn
                * v(
                    a.sin() * line[i].0 * wide[0],
                    line[i].1,
                    a.cos() * line[i].0 * wide[1],
                )
        });
    }

    /// A block with rounded edges, a hair out of true.
    fn block(&mut self, lo: Vec3, hi: Vec3, r: f32, c: Vec3, stuff: Stuff) {
        let (m, h) = (lo.midpoint(hi), (hi - lo) * 0.5);
        let r = r.min(h.min_element() * 0.98);
        let wear = |p: Vec3| p + Vec3::splat(0.35 * r) * (noise(p * 23.0) - 0.5);
        let steps = [0.0f32, 0.25, 0.5, 0.75, 1.0];
        let ring: Vec<(f32, f32)> = (0..4)
            .flat_map(|q| {
                steps.map(|s| ((q as f32 + s) * PI * 0.5, q)).map(|(a, q)| {
                    let corner = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)][q as usize];
                    (
                        corner.0 * (h.x - r) + r * a.cos(),
                        corner.1 * (h.z - r) + r * a.sin(),
                    )
                })
            })
            .collect();
        // From the middle of the bottom, round the edge, up, and over.
        let mut up = vec![(0.0, -h.y, 0.0)];
        up.extend(steps.iter().map(|s| {
            let a = s * PI * 0.5;
            (1.0, -h.y + r - r * a.cos(), r * a.sin() - r)
        }));
        up.extend(steps.iter().map(|s| {
            let a = s * PI * 0.5;
            (1.0, h.y - r + r * a.sin(), r * a.cos() - r)
        }));
        up.push((0.0, h.y, 0.0));
        self.sheet(up.len(), ring.len(), true, c, stuff, |i, s| {
            let (k, y, inset) = up[i];
            let (x, z) = ring[ring.len() - 1 - s];
            // Inwards by the rounding.
            let f = |a: f32, h: f32| a * (h + inset).max(0.0) / h;
            wear(m + v(f(x, h.x) * k, y, f(z, h.z) * k))
        });
    }

    /// A pipe along points.
    fn pipe(&mut self, way: &[Vec3], r: f32, c: Vec3, stuff: Stuff) {
        let n = way.len();
        let ahead = |i: usize| (way[(i + 1).min(n - 1)] - way[i.saturating_sub(1)]).normalize();
        let side = ahead(0).any_orthonormal_vector();
        self.sheet(n + 2, 20, true, c, stuff, |i, s| {
            let k = i.clamp(1, n) - 1;
            let d = ahead(k);
            let x = side.reject_from_normalized(d).normalize();
            let a = s as f32 / 20.0 * TAU;
            way[k]
                + (x * a.cos() + d.cross(x) * a.sin()) * if i == 0 || i == n + 1 { 0.0 } else { r }
        });
    }
}

impl Build for Mesh {
    fn add(&mut self, at: &[Vec3], normals: &[Vec3], colours: &[Vec3], tris: &[[u32; 3]], stuff: Stuff) {
        let first = self.vertices.len() as u32;
        let (mat, tint) = match stuff {
            Stuff::Metal { .. } => (mat::METAL, 1.0),
            Stuff::Solid { rough, .. } if rough < 0.4 => (mat::GLOSS_PAINT, 1.0),
            Stuff::Solid { .. } | Stuff::Skin => (mat::FABRIC, 1.0),
            Stuff::Wood => (mat::WOOD_PAINT, 1.0),
            Stuff::Stone => (mat::CONCRETE, 1.0),
            Stuff::Clear { .. } => (mat::GLASS_CLEAR, 1.0),
            Stuff::Snow { .. } => (mat::FABRIC, 1.0),
        };
        self.vertices.extend(at.iter().zip(normals).zip(colours).map(|((p, n), c)| {
            let c = if matches!(stuff, Stuff::Snow { .. }) { v(0.90, 0.93, 0.97) } else { *c * tint };
            Vertex { pos: p.to_array(), normal: n.to_array(), uv: [p.x + p.z, p.y], color: [c.x, c.y, c.z, 1.0], mat, aux: 0.0, wind: 0.0, ao: 1.0 }
        }));
        self.indices.extend(tris.iter().flatten().map(|i| i + first));
    }
}

/// A line of points with its corners rounded.
pub fn rounded(line: &[(f32, f32)], r: f32) -> Vec<(f32, f32)> {
    let p: Vec<Vec3> = line.iter().map(|p| v(p.0, p.1, 0.0)).collect();
    let mut out = vec![line[0]];
    for w in p.windows(3) {
        let (a, b) = ((w[0] - w[1]), (w[2] - w[1]));
        let k = r.min(a.length() * 0.45).min(b.length() * 0.45);
        let (from, to) = (w[1] + a.normalize() * k, w[1] + b.normalize() * k);
        for i in 0..=6 {
            let t = i as f32 / 6.0;
            let q = from.lerp(w[1], t).lerp(w[1].lerp(to, t), t);
            out.push((q.x, q.y));
        }
    }
    out.push(*line.last().unwrap());
    out
}

/// A drinking fountain as `knacks::drinking_fountain(0.97)` wants it, its
/// spout 0.57 m in front of whoever drinks; `runs` with water.
pub fn fountain(s: &mut impl Build, runs: bool) {
    let steel = Stuff::Metal { rough: 0.24 };
    // A cast pillar, a pressed bowl, a chromed spout.
    s.turned(
        v(0.0, 0.0, 0.50),
        Quat::IDENTITY,
        [1.0, 0.86],
        &[
            (0.0, 0.0),
            (0.19, 0.0),
            (0.19, 0.05),
            (0.135, 0.09),
            (0.115, 0.45),
            (0.13, 0.78),
            (0.0, 0.79),
        ],
        0.03,
        v(0.33, 0.34, 0.33),
        Stuff::Stone,
    );
    let bowl = [
        (0.0, 0.775),
        (0.10, 0.775),
        (0.185, 0.85),
        (0.205, 0.945),
        (0.218, 0.955),
        (0.212, 0.965),
        (0.192, 0.952),
        (0.165, 0.90),
        (0.05, 0.872),
        (0.0, 0.870),
    ];
    s.turned(
        v(0.0, 0.0, 0.45),
        Quat::IDENTITY,
        [1.0, 0.97],
        &bowl,
        0.02,
        STEEL,
        steel,
    );
    s.turned(
        v(0.0, 0.866, 0.44),
        Quat::IDENTITY,
        [1.0, 1.0],
        &[(0.0, 0.004), (0.022, 0.006), (0.026, 0.0)],
        0.003,
        STEEL * 0.5,
        steel,
    );
    let spout = [
        v(0.0, 0.93, 0.62),
        v(0.0, 0.985, 0.615),
        v(0.0, 1.0, 0.60),
        v(0.0, 1.005, 0.585),
        v(0.0, 1.003, 0.572),
    ];
    s.pipe(&spout, 0.011, STEEL, Stuff::Metal { rough: 0.08 });
    s.turned(
        v(0.0, 0.93, 0.618),
        Quat::IDENTITY,
        [1.0; 2],
        &[(0.0, 0.035), (0.019, 0.032), (0.026, 0.0)],
        0.008,
        STEEL,
        Stuff::Metal { rough: 0.10 },
    );
    let out = Quat::from_rotation_arc(Vec3::Y, v(-0.35, 0.35, -1.0).normalize());
    s.turned(
        v(-0.125, 0.878, 0.272),
        out,
        [1.0; 2],
        &[
            (0.034, -0.03),
            (0.034, 0.012),
            (0.024, 0.014),
            (0.023, 0.022),
            (0.0, 0.024),
        ],
        0.004,
        STEEL,
        Stuff::Metal { rough: 0.10 },
    );
    if runs {
        water(s);
    }
}

/// The bow of water out of the fountain, through the lips' place.
pub fn water(s: &mut impl Build) {
    // A bow of water through the lips' place.
    let way: Vec<Vec3> = (0..=40)
        .map(|i| {
            let t = i as f32 / 40.0;
            let z = 0.572 - 0.36 * t;
            let peak = (z - 0.40) / 0.172;
            v(0.0015 * (t * 31.0).sin(), 1.066 - 0.063 * peak * peak, z)
        })
        .take_while(|p| p.z > 0.355)
        .collect();
    s.pipe(
        &way,
        0.0055,
        v(0.985, 0.992, 0.995),
        Stuff::Clear { index: 1.33 },
    );
}

/// A beer glass, `full` metres high, on `at`.
pub fn glass(s: &mut impl Build, at: Vec3, turn: Quat, full: f32) {
    let clear = Stuff::Clear { index: 1.5 };
    let wall = [
        (0.0, 0.0),
        (0.029, 0.0),
        (0.0365, 0.136),
        (0.0345, 0.137),
        (0.0275, 0.012),
        (0.0, 0.011),
    ];
    s.turned(
        at,
        turn,
        [1.0; 2],
        &wall,
        0.0015,
        v(0.97, 0.985, 0.98),
        clear,
    );
    let r = |y: f32| 0.0272 + (y - 0.012) / 0.125 * 0.0070;
    // Beer keeps level; a tipped glass shows it as a slope.
    let down = turn.inverse() * Vec3::Y;
    let top =
        |x: f32, z: f32| (full - (x * down.x + z * down.z) / down.y.max(0.35)).clamp(0.014, 0.134);
    let rows = 14;
    for (from, to, c, stuff) in [
        (0.0, 1.0, v(0.90, 0.62, 0.20), Stuff::Clear { index: 1.34 }),
        (
            1.0,
            2.0,
            v(0.86, 0.80, 0.66),
            Stuff::Solid {
                rough: 0.8,
                coat: 0.6,
            },
        ),
    ] {
        s.sheet(rows + 2, 48, true, c, stuff, |i, k| {
            let a = k as f32 / 48.0 * TAU;
            let t = from + (to - from) * (i.clamp(1, rows) - 1) as f32 / (rows - 1) as f32;
            let edge = |y: f32| (a.sin() * r(y), a.cos() * r(y));
            let (x, z) = edge(full);
            let (beer, foam) = (top(x, z), (top(x, z) + 0.012).min(0.135));
            let y = if t <= 1.0 {
                0.0125 + (beer - 0.0125) * t
            } else {
                beer + 0.0003 + (foam - beer) * (t - 1.0)
            };
            let (x, z) = edge(y);
            let hub = if i == 0 || i == rows + 1 { 0.0 } else { 1.0 };
            let y = if hub == 0.0 {
                if i == 0 && from == 0.0 {
                    0.0125
                } else {
                    full + if t > 1.0 { 0.012 } else { 0.0 }
                }
            } else {
                y
            };
            at + turn * v(x * hub, y, z * hub)
        });
    }
}

/// A bar counter with five stools, for `knacks::bar(1.07, _)`; the middle of
/// the row sits at the origin and looks along +Z.
pub fn bar(s: &mut impl Build) {
    let coat = Stuff::Wood;
    let top = 1.07;
    s.block(
        v(-2.2, top - 0.05, 0.25),
        v(2.2, top, 0.86),
        0.018,
        OAK,
        coat,
    );
    s.block(
        v(-2.2, top - 0.085, 0.30),
        v(2.2, top - 0.05, 0.80),
        0.008,
        WALNUT,
        coat,
    );
    // Framed panels in front.
    s.block(
        v(-2.15, 0.0, 0.54),
        v(2.15, top - 0.08, 0.76),
        0.006,
        WALNUT,
        coat,
    );
    for i in -4..=4 {
        let x = i as f32 * 0.48;
        s.block(
            v(x - 0.045, 0.0, 0.505),
            v(x + 0.045, top - 0.09, 0.56),
            0.008,
            WALNUT * 1.25,
            coat,
        );
        s.block(
            v(x + 0.085, 0.24, 0.525),
            v(x + 0.395, 0.86, 0.56),
            0.012,
            WALNUT * 1.4,
            coat,
        );
    }
    for (y, h) in [(0.0, 0.16), (0.92, 0.07)] {
        s.block(
            v(-2.15, y, 0.50),
            v(2.15, y + h, 0.56),
            0.008,
            WALNUT * 1.2,
            coat,
        );
    }
    let brass = Stuff::Metal { rough: 0.16 };
    s.pipe(
        &(0..=20)
            .map(|i| v(-2.2 + 0.22 * i as f32, 0.17, 0.42))
            .collect::<Vec<_>>(),
        0.019,
        BRASS,
        brass,
    );
    // Stools; one is taken.
    for n in -2..=2 {
        let at = v(n as f32 * 0.70, 0.0, -0.07);
        let seat = top - 0.32;
        s.turned(
            at,
            Quat::IDENTITY,
            [1.0; 2],
            &[
                (0.0, seat - 0.075),
                (0.150, seat - 0.075),
                (0.182, seat - 0.055),
                (0.186, seat - 0.018),
                (0.150, seat + 0.004),
                (0.0, seat - 0.008),
            ],
            0.025,
            v(0.22, 0.045, 0.030),
            Stuff::Solid {
                rough: 0.34,
                coat: 1.2,
            },
        );
        s.turned(
            at,
            Quat::IDENTITY,
            [1.0; 2],
            &[
                (0.178, seat - 0.088),
                (0.188, seat - 0.088),
                (0.190, seat - 0.066),
                (0.180, seat - 0.062),
            ],
            0.004,
            BRASS,
            brass,
        );
        s.turned(
            at,
            Quat::IDENTITY,
            [1.0; 2],
            &[
                (0.0, 0.028),
                (0.0, 0.0),
                (0.215, 0.0),
                (0.215, 0.012),
                (0.10, 0.030),
                (0.032, 0.055),
                (0.026, 0.12),
                (0.026, seat - 0.08),
            ],
            0.012,
            v(0.10, 0.10, 0.105),
            Stuff::Metal { rough: 0.32 },
        );
        let ring: Vec<Vec3> = (0..=48)
            .map(|i| {
                let a = i as f32 / 48.0 * TAU;
                at + v(a.sin() * 0.235, top - 0.32 - 0.458, a.cos() * 0.235)
            })
            .collect();
        s.pipe(&ring, 0.011, BRASS, brass);
        for k in 0..4 {
            let a = (k as f32 + 0.5) * PI * 0.5;
            s.pipe(
                &[
                    at + v(0.0, top - 0.32 - 0.458, 0.0),
                    at + v(a.sin() * 0.235, top - 0.32 - 0.458, a.cos() * 0.235),
                ],
                0.007,
                BRASS,
                brass,
            );
        }
    }
}

/// A standing ashtray, for `knacks::smoke_break(0.75)`.
pub fn ash_stand(s: &mut impl Build) {
    let at = v(-0.33, 0.0, 0.42);
    s.turned(
        at,
        Quat::IDENTITY,
        [1.0; 2],
        &[
            (0.0, 0.0),
            (0.150, 0.0),
            (0.150, 0.03),
            (0.115, 0.045),
            (0.115, 0.67),
            (0.128, 0.70),
            (0.128, 0.75),
            (0.118, 0.752),
            (0.108, 0.725),
            (0.0, 0.722),
        ],
        0.010,
        v(0.14, 0.15, 0.155),
        Stuff::Metal { rough: 0.30 },
    );
    // Raked sand.
    s.sheet(22, 60, true, v(0.52, 0.44, 0.33), Stuff::Stone, |i, k| {
        let (r, a) = (i as f32 / 21.0 * 0.113, k as f32 / 60.0 * TAU);
        let p = at + v(a.sin() * r, 0.728, a.cos() * r);
        p + Vec3::Y * (0.004 * noise(p * 60.0) + 0.002 * (p.x * 420.0).sin())
    });
    for (x, z, a) in [
        (0.03f32, -0.05f32, 0.4f32),
        (-0.05, 0.02, 2.0),
        (0.05, 0.05, 3.9),
    ] {
        let p = at + v(x, 0.727, z);
        s.pipe(
            &[p, p + v(0.012 * a.sin(), 0.022, 0.012 * a.cos())],
            0.0038,
            v(0.70, 0.42, 0.20),
            Stuff::Solid {
                rough: 0.8,
                coat: 0.5,
            },
        );
    }
}

/// A park or plaza bench with wooden seat slats, iron frame legs and backrest,
/// matching `knacks::bench(high, ...)` local coordinates (floor at `y = 0`,
/// seat top at `y = high`, front facing `+Z`).
pub fn bench(s: &mut impl Build, high: f32, width: f32) {
    let high = if high.is_finite() { high.clamp(0.32, 0.65) } else { 0.48 };
    let width = if width.is_finite() { width.clamp(0.75, 4.8) } else { 1.55 };
    let hw = 0.5 * width;
    let iron = Stuff::Metal { rough: 0.34 };
    let iron_col = v(0.12, 0.13, 0.14);
    let slat_h = 0.036;
    // Three seat slats spanning the width, top flush at `y = high`.
    for z in [-0.155, -0.015, 0.125] {
        s.block(
            v(-hw, high - slat_h, z - 0.062),
            v(hw, high, z + 0.062),
            0.010,
            OAK,
            Stuff::Wood,
        );
    }
    // Two backrest slats behind `-Z`, leaving full clearance for seated spines.
    for (y0, zc) in [(high + 0.12, -0.235), (high + 0.28, -0.255)] {
        s.block(
            v(-hw, y0, zc - 0.018),
            v(hw, y0 + 0.11, zc + 0.018),
            0.009,
            OAK,
            Stuff::Wood,
        );
    }
    // Under-seat rail tying the supports together.
    let inset = (hw - 0.14).max(0.24);
    s.block(
        v(-inset, high - slat_h - 0.045, -0.04),
        v(inset, high - slat_h - 0.005, 0.04),
        0.006,
        WALNUT,
        Stuff::Wood,
    );
    // Cast-iron side frames (plus a centre leg for wide benches).
    let supports: Vec<f32> = if width > 2.2 {
        vec![-inset, 0.0, inset]
    } else {
        vec![-inset, inset]
    };
    for x in supports {
        // Front and rear legs.
        s.pipe(&[v(x, 0.0, 0.16), v(x, high - slat_h, 0.14)], 0.022, iron_col, iron);
        s.pipe(&[v(x, 0.0, -0.18), v(x, high - slat_h, -0.18)], 0.022, iron_col, iron);
        // Side seat bearer and lower tie bar.
        s.pipe(&[v(x, high - slat_h, -0.21), v(x, high - slat_h, 0.17)], 0.018, iron_col, iron);
        s.pipe(&[v(x, 0.12, -0.18), v(x, 0.12, 0.15)], 0.014, iron_col, iron);
        // Raked backrest upright.
        s.pipe(
            &[v(x, high - slat_h, -0.20), v(x, high + 0.16, -0.235), v(x, high + 0.40, -0.265)],
            0.016,
            iron_col,
            iron,
        );
    }
}

/// A wooden chair with four slightly splayed legs and a slatted backrest,
/// matching `knacks::chair(high, ...)` local coordinates (floor at `y = 0`,
/// seat top at `y = high`, front facing `+Z`).
pub fn chair(s: &mut impl Build, high: f32) {
    let high = if high.is_finite() { high.clamp(0.32, 0.65) } else { 0.46 };
    let seat_h = 0.034;
    // Rounded seat pan, top at `y = high`.
    s.block(
        v(-0.225, high - seat_h, -0.21),
        v(0.225, high, 0.21),
        0.012,
        OAK,
        Stuff::Wood,
    );
    // Under-seat apron frame.
    s.block(
        v(-0.185, high - seat_h - 0.04, -0.175),
        v(0.185, high - seat_h, 0.175),
        0.006,
        WALNUT,
        Stuff::Wood,
    );
    // Four slightly splayed legs and side stretchers.
    for sx in [-1.0f32, 1.0] {
        s.pipe(&[v(sx * 0.195, 0.0, 0.185), v(sx * 0.175, high - seat_h, 0.165)], 0.017, WALNUT, Stuff::Wood);
        s.pipe(&[v(sx * 0.20, 0.0, -0.195), v(sx * 0.175, high - seat_h, -0.175)], 0.017, WALNUT, Stuff::Wood);
        s.pipe(&[v(sx * 0.185, 0.14, -0.185), v(sx * 0.185, 0.14, 0.175)], 0.011, WALNUT, Stuff::Wood);
        // Backrest stiles rising behind `-Z`.
        s.pipe(
            &[v(sx * 0.18, high - seat_h, -0.185), v(sx * 0.18, high + 0.20, -0.215), v(sx * 0.18, high + 0.42, -0.245)],
            0.016,
            WALNUT,
            Stuff::Wood,
        );
    }
    // Cross stretcher and two backrest slats.
    s.pipe(&[v(-0.185, 0.14, -0.185), v(0.185, 0.14, -0.185)], 0.011, WALNUT, Stuff::Wood);
    for (y0, zc) in [(high + 0.15, -0.212), (high + 0.30, -0.232)] {
        s.block(
            v(-0.19, y0, zc - 0.014),
            v(0.19, y0 + 0.095, zc + 0.014),
            0.007,
            OAK,
            Stuff::Wood,
        );
    }
}

/// Builds a procedural prop mesh for a standalone placed object kind (or alias)
/// matching its [`foreplay_motion::knacks::placed`] coordinate frame. Returns
/// `false` if `kind` has no standalone prop builder.
pub fn placed_mesh(kind: &str, size: Option<Vec3>, s: &mut impl Build) -> bool {
    let positive_or = |val: f32, fallback: f32| if val.is_finite() && val > 0.0 { val } else { fallback };
    let seat_high = |fallback: f32| {
        let Some(sz) = size else { return fallback };
        let sy = positive_or(sz.y, fallback);
        if sy > 0.65 { (sy * 0.50).clamp(0.40, 0.54) } else { sy.clamp(0.40, 0.54) }
    };
    match foreplay_motion::knacks::canonical_kind(kind) {
        Some("bench") => {
            let high = seat_high(0.48);
            let width = size.map(|sz| positive_or(sz.x, 1.55).clamp(0.75, 4.5)).unwrap_or(1.55);
            bench(s, high, width);
            true
        }
        Some("chair") => {
            chair(s, seat_high(0.46));
            true
        }
        Some("drinking fountain") => {
            fountain(s, false);
            true
        }
        Some("bar") => {
            bar(s);
            true
        }
        Some("smoke break") => {
            ash_stand(s);
            true
        }
        _ => false,
    }
}

/// What somebody holds or has put down, by its name in the knack.
pub fn item(s: &mut impl Build, name: &str, l: &Lies) {
        match name {
            "cigarette" => {
                let p = |z: f32| l.at + l.turn * v(0.0, 0.0, z);
                let paper = Stuff::Solid {
                    rough: 0.8,
                    coat: 0.6,
                };
                s.pipe(&[p(-0.040), p(-0.016)], 0.0039, v(0.72, 0.42, 0.18), paper);
                s.pipe(&[p(-0.016), p(0.036)], 0.0038, v(0.86, 0.85, 0.82), paper);
                s.pipe(&[p(0.036), p(0.044)], 0.0036, v(0.24, 0.23, 0.22), paper);
            }
            "lighter" => {
                s.turned(
                    l.at,
                    l.turn,
                    [1.0, 0.6],
                    &[(0.0, 0.0), (0.012, 0.0), (0.012, 0.062), (0.0, 0.062)],
                    0.003,
                    v(0.55, 0.03, 0.02),
                    Stuff::Solid {
                        rough: 0.2,
                        coat: 1.0,
                    },
                );
                s.turned(
                    l.at + l.turn * v(0.0, 0.062, 0.0),
                    l.turn,
                    [1.0, 0.6],
                    &[(0.011, 0.0), (0.011, 0.014), (0.0, 0.015)],
                    0.002,
                    STEEL,
                    Stuff::Metal { rough: 0.2 },
                );
            }
            "cup" => cup(s, l.at, l.turn),
            _ => glass(s, l.at, l.turn, 0.100),
        }
}

/// A small white cup of black coffee, its ear to the right hand.
pub fn cup(s: &mut impl Build, at: Vec3, turn: Quat) {
    let glaze = Stuff::Solid { rough: 0.18, coat: 0.9 };
    let china = v(0.86, 0.84, 0.79);
    let wall = [(0.0, 0.0), (0.020, 0.0), (0.022, 0.006), (0.033, 0.030), (0.0385, 0.078), (0.0360, 0.078), (0.0300, 0.030), (0.0, 0.010)];
    s.turned(at, turn, [1.0; 2], &wall, 0.0012, china, glaze);
    s.turned(at + turn * v(0.0, 0.060, 0.0), turn, [1.0; 2], &[(0.0, 0.0), (0.0345, 0.0), (0.0, 0.0008)], 0.0004, v(0.035, 0.016, 0.007), Stuff::Solid { rough: 0.1, coat: 1.0 });
    let ear: Vec<Vec3> = (0..=8)
        .map(|i| {
            let a = -1.25 + 2.5 * i as f32 / 8.0;
            at + turn * v(-0.034 - 0.017 * a.cos(), 0.044 + 0.021 * a.sin(), 0.012)
        })
        .collect();
    s.pipe(&ear, 0.0034, china, glaze);
}

const fn matt(rough: f32) -> Stuff {
    Stuff::Solid { rough, coat: 0.3 }
}

/// Smooth noise in a few sizes, from -1 to 1.
pub fn rough(p: Vec3) -> f32 {
    (0..4).map(|i| (noise(p * (1 << i) as f32) - 0.5) / (1 << i) as f32).sum::<f32>()
}

/// Leather with pebbles, and seams that are deeper and darker.
///
/// Round the origin, `rows` of points from pole to pole.
pub fn basketball(s: &mut impl Build, rows: usize) {
    let cols = 2 * rows;
    let look = |r: usize, c: usize| {
        let (a, b) = (r as f32 / (rows - 1) as f32 * PI, c as f32 / cols as f32 * TAU);
        let d = v(a.sin() * b.sin(), a.cos(), a.sin() * b.cos());
        // Two great circles, and a curve on either side.
        let bow = (d.x.abs() - 0.62 - 0.17 * (1.0 - 2.0 * d.z * d.z)).abs();
        let seam = d.y.abs().min(d.x.abs()).min(bow) * RADIUS;
        let deep = (1.0 - (seam / 0.0034).powi(2)).clamp(0.0, 1.0);
        let pebble = noise(d * 62.0) - 0.5;
        let at = d * (RADIUS - 0.0016 * deep + 0.0005 * pebble * (1.0 - deep));
        let worn = 0.86 + 0.28 * noise(d * 5.0) + 0.12 * pebble;
        let hide = v(0.33, 0.105, 0.032) * worn;
        (at, hide.lerp(v(0.012, 0.010, 0.009), (deep * 1.6).min(1.0)))
    };
    let all: Vec<(Vec3, Vec3)> = (0..rows * cols).map(|i| look(i / cols, i % cols)).collect();
    s.painted(rows, cols, true, &all, matt(0.5));
}

/// Board, ring, net and the post that carries them: `Hoop::new(Vec3::ZERO, 0.0)`.
/// `fine` is how many points of the board's paint go to a metre.
pub fn basket(s: &mut impl Build, fine: f32) {
    let hoop = &Hoop::new(Vec3::ZERO, 0.0);
    let (paint, side) = (v(0.30, 0.055, 0.02), Vec3::Y.cross(hoop.out));
    let iron = matt(0.45);
    let ring: Vec<Vec3> = (0..=72).map(|i| i as f32 / 72.0 * TAU).map(|a| hoop.rim + (side * a.sin() + hoop.out * a.cos()) * Hoop::RING).collect();
    s.pipe(&ring, Hoop::BAR, paint, iron);
    let face = hoop.rim - hoop.out * Hoop::BOARD;
    for x in [-0.09, 0.09] {
        s.pipe(&[face + side * x, hoop.rim + side * x * 1.6 - hoop.out * (Hoop::RING - 0.02)], 0.008, paint, iron);
        s.pipe(&[face + side * x - Vec3::Y * 0.12, hoop.rim + side * x * 2.0 - hoop.out * (Hoop::RING - 0.04) - Vec3::Y * 0.008], 0.007, paint, iron);
    }
    // The board: painted steel, scuffed round the square.
    let [w, h] = Hoop::BOARD_HALF;
    let middle = face + Vec3::Y * Hoop::BOARD_UP;
    let (cols, rows) = ((2.0 * w * fine) as usize | 1, (2.0 * h * fine) as usize | 1);
    let all: Vec<(Vec3, Vec3)> = (0..rows * cols)
        .map(|i| {
            let (x, y) = ((i % cols) as f32 / (cols - 1) as f32 * 2.0 - 1.0, (i / cols) as f32 / (rows - 1) as f32 * 2.0 - 1.0);
            let (x, y) = (x * w, y * h);
            let edge = (w - x.abs()).min(h - y.abs());
            let square = {
                let (a, b) = (x.abs() - 0.305, (y + Hoop::BOARD_UP - 0.2286).abs() - 0.2286);
                a.max(b)
            };
            let p = v(x, y, 0.0);
            let dirt = 0.75 + 0.35 * noise(p * 3.0) + 0.25 * rough(p * 14.0);
            let lines = edge < 0.05 || (-0.05..0.0).contains(&square);
            let c = if lines { v(0.20, 0.045, 0.02) } else { v(0.62, 0.60, 0.55) } * dirt;
            let round = 0.012 * (1.0 - (edge / 0.012).min(1.0)).powi(2);
            (middle + side * x + Vec3::Y * y - hoop.out * (round + 0.0012 * rough(p * 4.0)), c)
        })
        .collect();
    s.painted(rows, cols, false, &all, matt(0.5));
    s.block(middle + v(-w, -h, -0.03), middle + v(w, h, -0.011), 0.008, v(0.25, 0.25, 0.24), iron);
    // The post stands back from the court.
    let foot = (hoop.rim - hoop.out * 1.75).with_y(0.0);
    let steel = v(0.055, 0.075, 0.070);
    s.pipe(&[foot, foot + Vec3::Y * 1.5, foot + v(0.004, 3.0, 0.0), foot + Vec3::Y * 3.35], 0.057, steel, iron);
    for y in [0.12, 0.62] {
        s.pipe(&[foot + Vec3::Y * (3.25 - (0.62 - y) * 0.9), middle - hoop.out * 0.03 + Vec3::Y * (y - 0.35)], 0.03, steel, iron);
    }
    // Twelve loops of cord, knotted crosswise, narrower further down.
    let knot = |row: usize, k: f32| {
        let (y, r) = [(0.012, 0.228), (0.10, 0.212), (0.19, 0.188), (0.28, 0.172), (0.36, 0.168), (0.43, 0.176)][row];
        let a = (k + if row % 2 == 1 { 0.5 } else { 0.0 }) / 12.0 * TAU;
        let own = v(noise(v(k, row as f32, 1.0)) - 0.5, noise(v(k, row as f32, 5.0)) - 0.5, noise(v(k, row as f32, 9.0)) - 0.5) * 0.016;
        hoop.rim - Vec3::Y * y + (side * a.sin() + hoop.out * a.cos()) * r + if row > 0 { own } else { Vec3::ZERO }
    };
    for k in 0..12 {
        for row in 0..5 {
            for step in [0.0, 1.0] {
                let shift = if row % 2 == 0 { -step } else { step };
                let (a, b) = (knot(row, k as f32), knot(row + 1, (k as f32 + shift).rem_euclid(12.0)));
                let sag = a.lerp(b, 0.5) + (hoop.rim.with_y(a.y) - a) * 0.02 - Vec3::Y * 0.004;
                s.pipe(&[a, a.lerp(sag, 0.6), sag, sag.lerp(b, 0.4), b], 0.0028, v(0.60, 0.58, 0.53), matt(0.9));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_mesh(mesh: &Mesh, label: &str) {
        assert!(!mesh.vertices.is_empty(), "{label} has no vertices");
        assert!(!mesh.indices.is_empty(), "{label} has no indices");
        assert!(
            mesh.vertices.iter().all(|v| v.pos.iter().all(|x| x.is_finite()) && v.normal.iter().all(|x| x.is_finite())),
            "{label} contains non-finite vertex data"
        );
    }

    #[test]
    fn bench_and_chair_produce_valid_finite_geometry() {
        let mut bm = Mesh::default();
        bench(&mut bm, 0.48, 1.55);
        assert_valid_mesh(&bm, "bench");
        let min_y = bm.vertices.iter().map(|v| v.pos[1]).fold(f32::INFINITY, f32::min);
        let max_y = bm.vertices.iter().map(|v| v.pos[1]).fold(f32::NEG_INFINITY, f32::max);
        assert!(min_y >= -0.05 && max_y > 0.70, "bench y bounds: {min_y}..{max_y}");

        let mut cm = Mesh::default();
        chair(&mut cm, 0.46);
        assert_valid_mesh(&cm, "chair");
        let cmin_y = cm.vertices.iter().map(|v| v.pos[1]).fold(f32::INFINITY, f32::min);
        let cmax_y = cm.vertices.iter().map(|v| v.pos[1]).fold(f32::NEG_INFINITY, f32::max);
        assert!(cmin_y >= -0.05 && cmax_y > 0.75, "chair y bounds: {cmin_y}..{cmax_y}");
    }

    #[test]
    fn placed_mesh_builds_all_standalone_prop_kinds() {
        for (kind, size) in [
            ("bench", Some(Vec3::new(1.6, 0.48, 0.5))),
            ("plaza bench", None),
            ("chair", Some(Vec3::new(0.5, 0.46, 0.45))),
            ("stool", None),
            ("fountain", None),
            ("bar", None),
            ("ashtray", None),
        ] {
            let mut m = Mesh::default();
            assert!(placed_mesh(kind, size, &mut m), "expected mesh for {kind}");
            assert_valid_mesh(&m, kind);
        }
        let mut m = Mesh::default();
        assert!(!placed_mesh("unknown gizmo", None, &mut m));
        assert!(m.vertices.is_empty());
    }
}
