//! The bat ray without its skin: muscle, or with its back opened and its left
//! wing bared to the rods: skeleton, gills, organs, vessels and nerves.
//!
//! No bone, only gristle. Its breast fins are the wings: long bars run from
//! beside the eye to the hip, and some seventy jointed rods fan out from each
//! to the rim, with muscle above and below them. The first pieces of its spine
//! are grown together into one tube. The gills lie flat behind the eyes and
//! breathe in through the hole beside each. Placed after what rays have in
//! common, not after a dissection of this one; the number of rods, of pieces
//! of its spine and of turns in its gut is a guess.
//! Places are thousandths of the width of its disc.

use crate::flamingo_inside::{ARTERY, Bow, NERVE, VEIN};
use crate::hummingbird_inside::{BONE, Clay, DEEP, MEAT, RED, SOFT};
use crate::trace::Tri;
use crate::{bent, corner, sheet, smooth};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_fauna::batray::{BALL, BAT_RAY, Kind, LOOK, edges, whip};
use std::f32::consts::{PI, TAU};

/// Gristle: cool and milky.
const PEARL: Vec3 = vec3(0.50, 0.53, 0.50);
const RODS: usize = 72;
const NX: usize = 560;
const NZ: usize = 260;

fn axes(x: f32, y: f32, z: f32) -> [Vec3; 3] {
    [Vec3::X * x, Vec3::Y * y, Vec3::Z * z]
}

/// How high its skin lies above and below every place, every two thousandths.
struct Skin {
    high: Vec<[f32; 2]>,
}

impl Skin {
    fn new(kind: &Kind) -> Self {
        let mut high = Vec::with_capacity((NX + 1) * (NZ + 1));
        for j in 0..=NZ {
            for i in 0..=NX {
                let (x, z) = (i as f32 * 0.002, j as f32 * 0.002);
                let mid = (kind.lift)(x, z.min(0.5), 1.0);
                let find = |from: f32, way: f32| {
                    let mut y = from;
                    for _ in 0..160 {
                        let d = (kind.far)(vec3(x, y, z), 1.0, 0.0026);
                        if d < 2e-4 {
                            return y;
                        }
                        y += way * d.max(3e-4);
                        if (y - from).abs() > 0.5 {
                            break;
                        }
                    }
                    mid
                };
                high.push([find(0.30, -1.0) * 1000.0, find(-0.12, 1.0) * 1000.0]);
            }
        }
        Self { high }
    }

    /// Top and bottom.
    fn at(&self, x: f32, z: f32) -> [f32; 2] {
        let (x, z) = (
            (x * 0.5).clamp(0.0, NX as f32 - 0.01),
            (z.abs() * 0.5).clamp(0.0, NZ as f32 - 0.01),
        );
        let (i, j, u, v) = (x as usize, z as usize, x.fract(), z.fract());
        let g = |i: usize, j: usize, k: usize| self.high[j * (NX + 1) + i][k];
        [0, 1].map(|k| {
            let a = g(i, j, k) * (1.0 - u) + g(i + 1, j, k) * u;
            let b = g(i, j + 1, k) * (1.0 - u) + g(i + 1, j + 1, k) * u;
            a * (1.0 - v) + b * v
        })
    }

    /// Between the two: 0 at the bottom, 1 at the top.
    fn place(&self, x: f32, z: f32, k: f32) -> Vec3 {
        let [top, low] = self.at(x, z);
        vec3(x, low + (top - low) * k, z)
    }
}

/// The bar that carries the wing, seen from above.
const BAR: [[f32; 2]; 7] = [
    [112.0, 90.0],
    [160.0, 108.0],
    [215.0, 116.0],
    [300.0, 104.0],
    [380.0, 86.0],
    [460.0, 66.0],
    [522.0, 48.0],
];

/// How far out the bar lies at `x`.
fn bar_at(x: f32) -> f32 {
    let i = BAR.partition_point(|p| p[0] < x).clamp(1, BAR.len() - 1);
    let (a, b) = (BAR[i - 1], BAR[i]);
    a[1] + (b[1] - a[1]) * ((x - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0)
}

struct Sail {
    skin: Skin,
    bar: Bow,
}

impl Sail {
    /// Where the rod ends, `t` from the head round the tip to the hip.
    fn rim(t: f32) -> [f32; 2] {
        let (s, side) = if t < 0.60 {
            (0.135 + 0.362 * (t / 0.60).powf(0.85), 0)
        } else {
            (0.497 - 0.402 * (t - 0.60) / 0.40, 1)
        };
        let inset = [0.002, -0.002];
        // Round the blunt tip the ends go over from one edge to the other.
        let tip = edges(0.497);
        let tip = (tip[0] + tip[1]) * 0.5;
        let x = edges(s)[side] + inset[side];
        let near = smooth(0.14, 0.0, (t - 0.60).abs());
        [(x + (tip - x) * near) * 1000.0, s * 1000.0]
    }

    /// Seen from above, `r` of the way out along rod `t`.
    fn flat(&self, t: f32, r: f32) -> [f32; 2] {
        let a = self.bar.at(t);
        let [x, z] = Self::rim(t);
        let turn = [a.x + (x - a.x) * 0.30, a.z + (z - a.z) * 0.56];
        let q = 1.0 - r;
        [
            a.x * q * q + 2.0 * turn[0] * q * r + x * r * r,
            a.z * q * q + 2.0 * turn[1] * q * r + z * r * r,
        ]
    }

    /// `k` from the lower skin to the upper one, on the side `s`.
    fn at(&self, t: f32, r: f32, k: f32, s: f32) -> Vec3 {
        let [x, z] = self.flat(t, r);
        let p = self.skin.place(x, z, k);
        vec3(p.x, p.y, p.z * s)
    }
}

pub fn build(tris: &mut Vec<Tri>, kind: &'static Kind, deep: bool) {
    let from = tris.len();
    let mut c = Clay { tris, mm: 0.001 };
    let sail = Sail {
        skin: Skin::new(&BAT_RAY),
        bar: Bow::new(&BAR.map(|[x, z]| vec3(x, 0.0, z))),
    };
    skeleton(&mut c, &sail);
    floor(&mut c, &sail.skin);
    for s in [1.0f32, -1.0] {
        let open = deep && s > 0.0;
        wing(&mut c, &sail, s, open);
        head(&mut c, &sail.skin, s, deep);
        if !deep {
            back(&mut c, &sail.skin, s);
        }
        gills(&mut c, &sail.skin, s);
    }
    if deep {
        organs(&mut c, &sail);
    }
    if !std::ptr::eq(kind, &BAT_RAY) {
        let horned = std::ptr::eq(kind, &foreplay_fauna::manta::MANTA);
        let fit = Fit {
            own: sail.skin,
            other: Skin::new(kind),
            kind,
            table: if horned { MANTA } else { STINGRAY },
        };
        fit.all(&mut tris[from..]);
        if horned {
            horns(tris, kind);
        } else {
            brow(tris, kind, &fit.other, deep);
        }
    }
}

/// Carries what lies in a bat ray over into another ray: rods to rods, gills
/// to gills, and everything as deep under the skin as it was.
struct Fit {
    own: Skin,
    other: Skin,
    kind: &'static Kind,
    table: Table,
}

/// Way out from the middle, and back from the head: here, and in the other.
struct Table {
    across: [[f32; 2]; 7],
    along: [[f32; 2]; 11],
}

const MANTA: Table = Table {
    across: [
        [0.0, 0.0],
        [0.030, 0.052],
        [0.0835, 0.127],
        [0.118, 0.142],
        [0.200, 0.215],
        [0.350, 0.355],
        [0.500, 0.500],
    ],
    along: [
        [0.020, 0.010],
        [0.046, 0.026],
        [0.092, 0.046],
        [0.138, 0.082],
        [0.172, 0.112],
        [0.270, 0.246],
        [0.400, 0.330],
        [0.530, 0.396],
        [0.650, 0.468],
        [0.900, 0.590],
        [1.640, 0.890],
    ],
};
const STINGRAY: Table = Table {
    across: [
        [0.0, 0.0],
        [0.030, 0.034],
        [0.0835, 0.090],
        [0.118, 0.130],
        [0.200, 0.215],
        [0.350, 0.355],
        [0.500, 0.500],
    ],
    along: [
        [0.020, 0.150],
        [0.046, 0.176],
        [0.092, 0.247],
        [0.138, 0.300],
        [0.172, 0.345],
        [0.270, 0.480],
        [0.400, 0.650],
        [0.530, 0.830],
        [0.650, 0.950],
        [0.900, 1.300],
        [1.640, 2.270],
    ],
};

fn table(of: &[[f32; 2]], x: f32) -> f32 {
    let i = of.partition_point(|p| p[0] < x).clamp(1, of.len() - 1);
    let (a, b) = (of[i - 1], of[i]);
    a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])
}

impl Fit {
    fn place(&self, p: Vec3) -> Vec3 {
        let s = p.z.abs();
        let out = table(&self.table.across, s.min(0.5));
        // The wings go by their edges, the body by its own parts.
        let ([a, b], [c, d]) = (edges(s.min(0.499)), (self.kind.edges)(out.min(0.499)));
        let wing = c + (d - c) * (p.x - a) / (b - a).max(0.01);
        let on = smooth(0.10, 0.20, s);
        let x = table(&self.table.along, p.x) * (1.0 - on) + wing * on;
        let tall = |of: &Skin, x: f32, z: f32| of.at(x * 1000.0, z * 1000.0).map(|v| v * 0.001);
        let ([top, low], [high, deep]) = (tall(&self.own, p.x, s), tall(&self.other, x, out));
        let far = smooth(0.0, 0.012, (p.y - top).max(low - p.y));
        let k = (p.y - low) / (top - low).max(0.004);
        let y = deep + (high - deep) * k.clamp(-0.05, 1.05);
        // The whip lies free of any skin.
        let free = smooth(0.60, 0.68, p.x).max(far * smooth(0.55, 0.60, p.x));
        let t = ((p.x - 0.655) / 0.98).clamp(0.0, 1.0);
        let line = |f: fn(usize, usize, f32) -> Vec3| f((t * 480.0) as usize, 480, 1.0);
        let (was, is) = (line(whip), line(self.kind.whip));
        let thin = 0.55;
        let y = y + (is.y + (p.y - was.y) * thin - y) * free;
        let z = out * p.z.signum();
        vec3(x, y, z + (is.z + (p.z - was.z) * thin - z) * free)
    }

    fn all(&self, tris: &mut [Tri]) {
        for c in tris.iter_mut().flat_map(|t| &mut t.c) {
            // Two short steps along the surface turn its normal too.
            let a = c.n.any_orthonormal_vector();
            let b = c.n.cross(a);
            let e = 0.0006;
            let p = self.place(c.p);
            let [a, b] = [a, b].map(|d| self.place(c.p + d * e) - p);
            let n = a.cross(b).normalize_or(c.n);
            c.n = if n.is_finite() { n } else { c.n };
            c.p = p;
        }
    }
}

/// The front of a stingray's disc, which goes round its head: more rods, and
/// muscle over them.
fn brow(tris: &mut Vec<Tri>, kind: &Kind, skin: &Skin, deep: bool) {
    let mut c = Clay { tris, mm: 0.001 };
    let count = 30;
    for s in [1.0f32, -1.0] {
        for k in 0..count {
            let t = k as f32 / (count - 1) as f32;
            let end = 0.006 + 0.160 * t;
            let (a, b) = (
                vec2(158.0 + 118.0 * t, 46.0 + 78.0 * t.powf(0.8)),
                vec2((kind.edges)(end)[0] * 1000.0 + 5.0, end * 1000.0),
            );
            let line = |high: f32| -> Vec<Vec3> {
                (0..=8)
                    .map(|i| {
                        let q = i as f32 / 8.0;
                        let bow = 16.0 * (q * PI).sin() * (0.3 + t);
                        let p = a.lerp(b, q) + vec2(-0.2 * bow, bow * 0.5);
                        let p = skin.place(p.x, p.y, high);
                        vec3(p.x, p.y, p.z * s)
                    })
                    .collect()
            };
            c.rod(BONE, PEARL, &line(0.5), |q| 1.5 - 0.9 * q);
            if !deep || s < 0.0 {
                c.rod(MEAT, RED * 1.05, &line(0.72)[..8], |q| 3.0 - 2.0 * q);
            }
        }
    }
}

/// The gristle of a manta's two horns: rods side by side from the bar beside
/// its head, and the muscle that rolls them up.
fn horns(tris: &mut Vec<Tri>, kind: &Kind) {
    let mut c = Clay { tris, mm: 0.001 };
    for s in [1.0f32, -1.0] {
        let root = kind.look * 1000.0 + vec3(14.0, -4.0, -14.0);
        for k in 0..13 {
            let t = k as f32 / 12.0 - 0.5;
            let line = [
                vec3(root.x, root.y - 6.0 + 14.0 * t, root.z),
                vec3(-4.0, -11.0 + 28.0 * t, 101.0),
                vec3(-40.0, -24.0 + 26.0 * t, 96.5),
                vec3(-77.0 + 9.0 * t.abs(), -36.0 + 15.0 * t, 86.5),
            ]
            .map(|p| vec3(p.x, p.y, p.z * s));
            c.rod(BONE, PEARL, &line, |t| 1.15 - 0.7 * t);
            let line = line.map(|p| p + vec3(0.0, 1.1, -2.6 * s));
            c.rod(MEAT, RED * 1.1, &line[..3], |t| 1.9 - 1.3 * t);
        }
    }
}

/// A sheet of muscle whose bundles run along `v`, `count` of them.
fn bundles(
    c: &mut Clay,
    count: f32,
    faces: [usize; 2],
    up: f32,
    red: Vec3,
    at: &dyn Fn(f32, f32, f32) -> Vec3,
    pale: &dyn Fn(f32, f32) -> f32,
) {
    // How far across a bundle, 0 in its middle and 1 in the seam.
    let seam = |u: f32| (2.0 * (u * count).fract() - 1.0).abs();
    let m = |u: f32, v: f32| {
        let (u, v) = (u.clamp(0.0, 1.0), v.clamp(0.0, 1.0));
        let round = seam(u).powi(3);
        at(u, v, 1.4 + 1.5 * round) * 0.001
    };
    sheet(c.tris, MEAT, faces[0], faces[1], |u, v| {
        let (e, g) = (0.12 / count, 0.003);
        let n = (m(u + e, v) - m(u - e, v))
            .cross(m(u, v + g) - m(u, v - g))
            .normalize_or(Vec3::Y);
        let n = if n.y * up < 0.0 { -n } else { n };
        let own = 0.92 + 0.16 * crate::macaw::noise(vec2((u * count).floor() * 1.7, 3.0));
        let colour = (red * own).lerp(
            vec3(0.66, 0.56, 0.49),
            (pale(u, v) + 0.45 * smooth(0.86, 1.0, seam(u))).min(0.92),
        );
        let mut t = corner(m(u, v), n, colour);
        t.uv = vec2(u * count * 0.12, v * 0.16);
        t
    });
}

fn wing(c: &mut Clay, sail: &Sail, s: f32, open: bool) {
    // The great muscle, above and below: red fans that end in sinew.
    for up in [1.0f32, -1.0] {
        if open && up > 0.0 {
            continue;
        }
        bundles(
            c,
            RODS as f32,
            [1080, 160],
            up,
            RED * 1.25,
            &|t, r, deep| {
                let r = 0.012 + 0.90 * r;
                let [x, z] = sail.flat(t, r);
                let [top, low] = sail.skin.at(x, z);
                let deep = deep.min((top - low) * 0.22);
                vec3(
                    x,
                    if up > 0.0 {
                        top - deep
                    } else {
                        low + deep * 0.5
                    },
                    z * s,
                )
            },
            &|_, r| 0.90 * smooth(0.80, 1.0, r) + 0.55 * smooth(0.05, 0.0, r),
        );
    }
    for i in 0..RODS {
        let t = (i as f32 + 0.5) / RODS as f32;
        let gap = sail
            .at(t - 0.4 / RODS as f32, 0.02, 0.5, s)
            .distance(sail.at(t + 0.4 / RODS as f32, 0.02, 0.5, s));
        let thick = (gap * 0.46).clamp(1.1, 2.4);
        let place = |r: f32, k: f32| {
            let shift = k / RODS as f32 * 0.24 * smooth(0.58, 0.72, r);
            sail.at((t + shift).clamp(0.0, 1.0), r, 0.56 + 0.16 * r, s)
        };
        // One rod, forked in its outer part, a joint every so often.
        let joints = 13.0;
        let knot = |r: f32| 1.0 - 0.45 * (1.0 - (2.0 * (r * joints).fract() - 1.0).abs()).powi(7);
        if open {
            let line: Vec<Vec3> = (0..=20)
                .map(|j| place(0.004 + 0.62 * j as f32 / 20.0, 0.0))
                .collect();
            c.rod(BONE, PEARL, &line, |q| {
                thick * (1.0 - 0.42 * q) * knot(0.62 * q)
            });
        }
        for k in [1.0f32, -1.0] {
            let from = if open { 0.60 } else { 0.86 };
            let line: Vec<Vec3> = (0..=14)
                .map(|j| place(from + (0.985 - from) * j as f32 / 14.0, k))
                .collect();
            c.rod(BONE, PEARL, &line, |q| {
                let r = from + (0.985 - from) * q;
                (thick * 0.60 * (1.0 - r).powf(0.55)).max(0.42) * knot(r)
            });
        }
        // Every fourth gap holds a vessel pair, the ones between a nerve.
        if open && i % 2 == 1 {
            let t = i as f32 / RODS as f32;
            let end = 0.86 - 0.10 * ((i * 7) % 5) as f32 / 5.0;
            let kinds: &[(f32, Vec3, f32)] = if i % 4 == 1 {
                &[(-0.14, ARTERY, 1.0), (0.14, VEIN, 1.0)]
            } else {
                &[(0.0, NERVE, 0.95)]
            };
            for (shift, colour, size) in kinds {
                let line: Vec<Vec3> = (0..=20)
                    .map(|j| {
                        let r = end * j as f32 / 20.0;
                        let t = t + shift / RODS as f32;
                        sail.at(t, r, 0.60 + 0.16 * r, s) + Vec3::Y * (3.2 - 2.4 * r)
                    })
                    .collect();
                c.rod(SOFT, *colour, &line, |q| size * (1.0 - 0.72 * q));
            }
        }
    }
    // The bar itself, in three pieces that meet at the shoulder.
    for (a, b) in [(0.0f32, 0.235f32), (0.245, 0.46), (0.47, 1.0)] {
        let line: Vec<Vec3> = (0..=16)
            .map(|j| {
                let p = sail.at(a + (b - a) * j as f32 / 16.0, 0.0, 0.50, s);
                p - Vec3::Z * s * 3.0
            })
            .collect();
        c.rod(BONE, PEARL, &line, |q| {
            let t = a + (b - a) * q;
            (4.4 + 2.2 * (-((t - 0.26) / 0.16).powi(2)).exp())
                * (1.0 - 0.45 * t)
                * (1.0 - 0.25 * (q * PI).sin())
        });
    }
    if open {
        // Along the bar run the trunks that feed the wing.
        for (o, up, colour, size) in [
            (6.0f32, 4.0f32, ARTERY, 2.1f32),
            (10.5, 3.0, VEIN, 2.3),
            (15.0, 4.5, NERVE, 1.9),
        ] {
            let line: Vec<Vec3> = (0..=24)
                .map(|j| {
                    let p = sail.at(0.10 + 0.88 * j as f32 / 24.0, 0.0, 0.62, s);
                    p + vec3(0.0, up, -o * s)
                })
                .collect();
            c.rod(SOFT, colour, &line, |q| {
                size * (0.55 + 0.45 * smooth(0.55, 0.15, (q - 0.18).abs()))
            });
        }
    }
    // Belly fins: a rod at the front edge, thin ones behind it.
    let hip = vec3(534.0, -2.0, 40.0 * s);
    for i in 0..18 {
        let t = i as f32 / 17.0;
        let a = 0.98 - 1.05 * t;
        let root = hip + vec3(6.0 + 58.0 * t, 0.0, (-6.0 - 18.0 * t) * s);
        let long = 44.0 + 8.0 * (t * PI).sin();
        let end = root + vec3(a.cos() * long, 1.0, a.sin().max(0.12) * long * s);
        c.rod(BONE, PEARL, &[root, root.lerp(end, 0.5), end], |q| {
            (if i == 0 { 2.4 } else { 1.5 }) * (1.0 - 0.6 * q)
        });
        if !open {
            c.meat(
                RED * 1.3,
                &[
                    root + Vec3::Y * 2.0,
                    root.lerp(end, 0.4) + Vec3::Y * 2.6,
                    root.lerp(end, 0.82) + Vec3::Y,
                ],
                2.4,
            );
        }
    }
    c.rod(
        BONE,
        PEARL,
        &[
            hip,
            hip + vec3(34.0, 0.0, -14.0 * s),
            hip + vec3(66.0, 0.0, -24.0 * s),
        ],
        |q| 3.2 - 1.6 * q,
    );
}

/// The strips of muscle beside its spine, and what lifts head and gills.
fn back(c: &mut Clay, skin: &Skin, s: f32) {
    let wide = |x: f32| {
        let bar = bar_at(x) + 5.0;
        let head = 34.0 + (bar - 34.0) * smooth(140.0, 178.0, x);
        let tail = 53.0 - 45.0 * smooth(515.0, 655.0, x);
        if x > 515.0 { tail } else { head }
    };
    bundles(
        c,
        7.0,
        [320, 300],
        1.0,
        RED * 1.12,
        &|u, v, deep| {
            let x = 126.0 + 552.0 * v;
            let z = 0.6 + (wide(x) - 0.6) * u;
            let [top, low] = skin.at(x, z);
            vec3(x, top - (deep * 1.2).min((top - low) * 0.3), z * s)
        },
        &|u, v| {
            0.8 * smooth(0.05, 0.0, v) + 0.9 * smooth(0.05, 0.0, u) + 0.8 * smooth(0.90, 1.0, v)
        },
    );
}

fn skeleton(c: &mut Clay, sail: &Sail) {
    let skin = &sail.skin;
    let chord = |x: f32| {
        let [top, low] = skin.at(x, 0.0);
        low + (top - low) * 0.62
    };
    // The first pieces grown into one tube, a crest along it.
    let tube: Vec<Vec3> = (0..=14)
        .map(|i| {
            let x = 134.0 + 98.0 * i as f32 / 14.0;
            vec3(x, chord(x), 0.0)
        })
        .collect();
    c.rod(BONE, PEARL, &tube, |t| 10.5 - 2.6 * t);
    let crest: Vec<Vec3> = tube.iter().map(|p| *p + Vec3::Y * 8.0).collect();
    c.rod(BONE, PEARL, &crest, |t| {
        4.2 * (t * PI).sin().max(0.1).sqrt()
    });
    // Then hourglasses, one after another, into the whip.
    let count = 104;
    for i in 0..count {
        let g = |t: f32| (i as f32 + t) / count as f32;
        let spot = |t: f32| {
            let x = 234.0 + 660.0 * t.powf(1.12);
            if x < 655.0 {
                vec3(x, chord(x), 0.0)
            } else {
                let f = (x - 655.0) / 980.0 * 24.0;
                let k = f as usize;
                let (a, b) = (whip(k, 24, 1.0), whip(k + 1, 24, 1.0));
                a.lerp(b, f.fract()) * 1000.0
            }
        };
        let (a, b) = (spot(g(0.03)), spot(g(0.95)));
        let thick = 6.6 - 3.9 * smooth(300.0, 660.0, a.x) - 1.2 * smooth(660.0, 900.0, a.x);
        c.rod(BONE, PEARL, &[a, a.lerp(b, 0.5), b], |t| {
            thick * (0.66 + 0.34 * (2.0 * t - 1.0).powi(2))
        });
        if a.x < 640.0 {
            for z in [1.0f32, -1.0] {
                c.rod(
                    BONE,
                    PEARL * 0.94,
                    &[
                        a.lerp(b, 0.4) + vec3(0.0, 1.0, thick * 0.6 * z),
                        a.lerp(b, 0.7) + vec3(0.0, 1.0, thick * 1.35 * z),
                        a.lerp(b, 1.0) + vec3(1.0, 0.0, thick * 1.9 * z),
                    ],
                    |t| thick * 0.24 * (1.0 - 0.5 * t),
                );
            }
        }
        c.egg(
            BONE,
            PEARL * 0.96,
            a.lerp(b, 0.6) + Vec3::Y * thick * 0.95,
            axes(thick * 0.42, thick * 0.55, thick * 0.26),
            0.0,
        );
    }
    // Long sinews of the tail, and the end of the whip.
    let tail: Vec<Vec3> = (0..=24).map(|i| whip(i, 24, 1.0) * 1000.0).collect();
    c.rod(SOFT, vec3(0.50, 0.40, 0.32), &tail[5..], |t| {
        2.5 * (1.0 - t) + 0.7
    });
    for k in 0..4 {
        let a = k as f32 / 4.0 * TAU + 0.8;
        let line: Vec<Vec3> = tail[..11]
            .iter()
            .enumerate()
            .map(|(i, p)| *p + (Vec3::Y * a.sin() + Vec3::Z * a.cos()) * (5.4 - 0.36 * i as f32))
            .collect();
        c.rod(MEAT, RED * 1.15, &line, |t| 3.2 * (1.0 - 0.8 * t));
    }
    // The girdle of the shoulder arches over the spine from wing to wing.
    for s in [1.0f32, -1.0] {
        let high = chord(226.0);
        let joint = sail.at(0.24, 0.0, 0.5, s);
        c.rod(
            BONE,
            PEARL,
            &[
                vec3(232.0, high + 11.0, 0.0),
                vec3(234.0, high + 9.0, 24.0 * s),
                vec3(236.0, high - 1.0, 66.0 * s),
                joint + vec3(6.0, 0.0, -6.0 * s),
            ],
            |t| 4.4 + 2.6 * t * t,
        );
        c.rod(
            BONE,
            PEARL,
            &[
                joint + vec3(6.0, -3.0, -8.0 * s),
                vec3(240.0, -23.0, 60.0 * s),
                vec3(236.0, -27.0, 0.0),
            ],
            |t| 6.0 - 1.2 * t,
        );
        // The bar of the hip, a horn before it.
        c.rod(
            BONE,
            PEARL,
            &[
                vec3(530.0, -4.0, 0.0),
                vec3(526.0, -3.0, 22.0 * s),
                vec3(534.0, -2.0, 42.0 * s),
            ],
            |t| 4.2 - t,
        );
    }
    c.rod(
        BONE,
        PEARL,
        &[
            vec3(530.0, -4.0, 0.0),
            vec3(512.0, -4.0, 0.0),
            vec3(496.0, -4.0, 0.0),
        ],
        |t| 3.6 - 2.4 * t,
    );
}

#[allow(clippy::too_many_lines)]
fn head(c: &mut Clay, skin: &Skin, s: f32, deep: bool) {
    let eye = LOOK * vec3(1000.0, 1000.0, 1000.0 * s);
    let at = |x: f32, y: f32, z: f32| vec3(x, y, z * s);
    // A long low box, wide at the nose and behind the eyes.
    let case = |u: f32, v: f32| {
        let x = 36.0 + 102.0 * u;
        let a = PI * v;
        let round = (4.0 * u * (1.0 - u)).max(0.0).powf(0.26);
        let wide = (27.0 + 13.0 * smooth(74.0, 44.0, x) + 6.0 * smooth(100.0, 122.0, x)) * round;
        let [top, _] = skin.at(x, 0.0);
        let half = 15.0 * round;
        at(
            x,
            top - 7.0 - 15.0 + half * a.cos(),
            wide * a.sin().max(0.0).powf(0.62),
        ) * 0.001
    };
    sheet(c.tris, BONE, 120, 80, |u, v| {
        let n = bent(case, u.clamp(0.004, 0.996), v.clamp(0.004, 0.996));
        let n = if n.dot(case(u, v) - at(84.0, 22.0, 0.0) * 0.001) < 0.0 {
            -n
        } else {
            n
        };
        // A window in its roof, closed by a thin skin over the brain.
        let off = vec2((u - 0.42) / 0.24, v / 0.15).length();
        let window = smooth(1.10, 0.92, off);
        corner(
            case(u, v),
            n,
            PEARL.lerp(vec3(0.36, 0.22, 0.20), 0.8 * window),
        )
    });
    c.egg(
        BONE,
        PEARL,
        at(46.0, 2.0, 27.0),
        axes(11.0, 8.0, 14.0),
        0.05,
    );
    // The snout is the front of the wings, joined before the face.
    for i in 0..13 {
        let a = i as f32 / 12.0 * 1.35;
        let (root, end) = (
            vec3(43.0 - 4.0 * a.cos(), 0.0, 48.0 * a.sin()),
            vec3(46.0 - 36.0 * a.cos(), 0.0, 63.0 * a.sin()),
        );
        let low = |p: Vec3, k: f32| {
            let q = skin.place(p.x, p.z, k);
            vec3(q.x, q.y, q.z * s)
        };
        c.rod(
            BONE,
            PEARL,
            &[low(root, 0.4), low(root.lerp(end, 0.5), 0.5), low(end, 0.5)],
            |t| 2.3 * (1.0 - 0.55 * t),
        );
        c.meat(
            RED * 1.2,
            &[
                low(root, 0.80),
                low(root.lerp(end, 0.45), 0.84),
                low(root.lerp(end, 0.86), 0.70),
            ],
            3.0,
        );
    }
    // Jaws: short thick bars that carry flat plates to crush shells.
    for (y, x) in [(-13.0f32, 66.0f32), (-24.0, 70.0)] {
        c.rod(
            BONE,
            PEARL,
            &[
                at(x, y, 0.0),
                at(x + 2.0, y, 24.0),
                at(x + 18.0, y + 2.0, 46.0),
            ],
            |t| 7.0 - 1.8 * t,
        );
        for i in 0..4 {
            for row in 0..7 {
                c.egg(
                    BONE,
                    vec3(0.70, 0.66, 0.54),
                    at(
                        x - 6.0 + 3.2 * row as f32,
                        y.signum() * 18.6 + if y > -20.0 { 1.0 } else { -1.0 },
                        3.0 + 6.4 * i as f32,
                    ),
                    axes(1.5, 1.6, 3.1),
                    0.0,
                );
            }
        }
    }
    c.bone(at(130.0, 14.0, 30.0), at(92.0, -14.0, 50.0), 5.0);
    // The eye on its stalk: gristle, four muscles, a nerve.
    c.rod(
        BONE,
        PEARL,
        &[
            at(98.0, 12.0, 28.0),
            at(97.0, 13.0, 50.0),
            at(94.0, 16.0, 72.0),
        ],
        |t| 2.0 + 1.6 * t * t,
    );
    for k in 0..4 {
        let a = k as f32 / 4.0 * TAU + 0.75;
        let r = BALL * 1000.0 * 0.78;
        c.meat(
            RED * 1.35,
            &[
                at(108.0, 14.0 + 4.0 * a.sin(), 28.0),
                at(103.0 + 5.0 * a.cos(), 15.0 + 6.0 * a.sin(), 54.0),
                eye + vec3(r * a.cos(), r * a.sin(), -4.0 * s),
            ],
            3.4,
        );
    }
    c.rod(
        SOFT,
        NERVE,
        &[
            at(86.0, 20.0, 24.0),
            at(87.0, 19.0, 50.0),
            at(91.0, 19.0, 74.0),
        ],
        |_| 2.0,
    );
    // The big closers of the jaw, from skull to its corner.
    for k in 0..6 {
        let t = k as f32 / 5.0;
        c.meat(
            if k % 3 == 1 { DEEP * 1.6 } else { RED * 1.3 },
            &[
                at(58.0 + 22.0 * t, 20.0, 30.0 + 2.0 * t),
                at(62.0 + 22.0 * t, 13.0, 48.0),
                at(72.0 + 16.0 * t, -12.0, 50.0),
            ],
            6.4,
        );
    }
    // The ring round the breathing hole, and what opens it.
    let ring: Vec<Vec3> = (0..=20)
        .map(|i| {
            let a = i as f32 / 20.0 * TAU;
            let (x, z) = (143.0 + 19.0 * a.cos(), 83.0 + 9.5 * a.sin());
            let p = skin.place(x, z, 0.74);
            at(p.x, p.y, z)
        })
        .collect();
    c.rod(BONE, PEARL, &ring, |_| 1.8);
    if deep {
        return;
    }
    for k in 0..6 {
        let t = k as f32 / 5.0;
        let x = 120.0 + 36.0 * t;
        c.meat(
            RED * (1.15 + 0.12 * (k % 2) as f32),
            &[
                skin_at(skin, x, 24.0, 0.86, s),
                skin_at(skin, x + 2.0, 48.0, 0.86, s),
                skin_at(skin, x + 4.0, 72.0, 0.82, s),
            ],
            5.0,
        );
    }
}

fn skin_at(skin: &Skin, x: f32, z: f32, k: f32, s: f32) -> Vec3 {
    let p = skin.place(x, z, k);
    vec3(p.x, p.y, p.z * s)
}

/// The muscle of the belly, under everything.
fn floor(c: &mut Clay, skin: &Skin) {
    sheet(c.tris, MEAT, 220, 160, |u, v| {
        let x = 24.0 + 626.0 * u;
        let bar = bar_at(x) - 24.0 * smooth(515.0, 650.0, x) - 2.0;
        // The head is an egg before the bars.
        let face = 74.0 * (1.0 - ((x - 118.0) / 100.0).powi(2)).max(0.0).sqrt();
        let wide = face + (bar - face) * smooth(96.0, 126.0, x);
        let m = |u: f32, v: f32| {
            let x = 24.0 + 626.0 * u;
            let z = (2.0 * v - 1.0) * wide;
            let p = skin.place(x, z, 0.12);
            vec3(p.x, p.y, z) * 0.001
        };
        let n = bent(m, u, v);
        let n = if n.y < 0.0 { -n } else { n };
        let mut t = corner(m(u, v), n, vec3(0.42, 0.15, 0.115));
        t.uv = vec2(v * 6.0, u * 0.5);
        t
    });
}

/// Five flat gills a side, two rows of combs on each arch.
fn gills(c: &mut Clay, skin: &Skin, s: f32) {
    for k in 0..5 {
        let k = k as f32;
        let x = 172.0 + 22.0 * k;
        let (from, to) = (24.0 + 1.0 * k, 96.0 - 5.0 * k);
        let line: Vec<Vec3> = (0..=12)
            .map(|i| {
                let t = i as f32 / 12.0;
                let z = from + (to - from) * t;
                skin_at(skin, x + 10.0 * t * t, z, 0.44 + 0.12 * (t * PI).sin(), s)
            })
            .collect();
        let arch = Bow::new(&line);
        c.rod(BONE, PEARL, &line, |t| 2.7 - 1.0 * t);
        for i in 0..70 {
            let t = 0.03 + 0.94 * i as f32 / 69.0;
            let p = arch.at(t);
            let long = 9.6 * (t * PI).sin().max(0.0).powf(0.35);
            for way in [1.0f32, -1.0] {
                c.rod(
                    SOFT,
                    vec3(0.52, 0.030, 0.034),
                    &[
                        p + vec3(way * 1.6, 1.4, 0.0),
                        p + vec3(way * long * 0.55, 3.6, 0.6 * s),
                        p + vec3(way * long, 2.4, 1.6 * s),
                    ],
                    |q| 0.52 * (1.0 - 0.6 * q),
                );
            }
        }
        for (o, colour) in [(-1.2f32, VEIN * 1.2), (1.2, ARTERY)] {
            let line: Vec<Vec3> = line.iter().map(|p| *p + vec3(o, 2.8, 0.0)).collect();
            c.rod(SOFT, colour, &line, |t| 1.1 - 0.5 * t);
        }
    }
}

#[allow(clippy::too_many_lines)]
fn organs(c: &mut Clay, sail: &Sail) {
    let skin = &sail.skin;
    let gut = vec3(0.60, 0.31, 0.22);
    // Heart: sack, chamber and the ringed cone that sends blood to the gills.
    c.egg(
        SOFT,
        vec3(0.23, 0.022, 0.034),
        vec3(262.0, -12.0, 6.0),
        axes(13.0, 8.0, 22.0),
        0.09,
    );
    c.egg(
        SOFT,
        vec3(0.40, 0.024, 0.022),
        vec3(252.0, -17.0, 6.0),
        axes(13.0, 7.0, 15.0),
        0.05,
    );
    c.rod(
        SOFT,
        vec3(0.56, 0.20, 0.16),
        &[
            vec3(244.0, -17.0, 3.0),
            vec3(222.0, -18.0, 0.0),
            vec3(165.0, -16.0, 0.0),
        ],
        |t| 5.0 - 2.6 * t,
    );
    // The liver: a lobe down each side and one between, full of oil.
    for (line, size) in [
        (
            [
                [276.0f32, 24.0f32],
                [318.0, 66.0],
                [390.0, 68.0],
                [470.0, 48.0],
            ],
            19.0f32,
        ),
        (
            [
                [276.0, -24.0],
                [318.0, -64.0],
                [400.0, -64.0],
                [492.0, -42.0],
            ],
            19.0,
        ),
        (
            [[274.0, 0.0], [310.0, -8.0], [352.0, -16.0], [396.0, -18.0]],
            15.0,
        ),
    ] {
        let line = Bow::new(&line.map(|[x, z]| vec3(x, -9.0, z)));
        let way: Vec<Vec3> = (0..=20).map(|i| line.at(i as f32 / 20.0)).collect();
        let from = c.tris.len();
        c.rod(SOFT, vec3(0.42, 0.20, 0.095), &way, |t| {
            size * (1.0 - (2.0 * t - 1.0).abs().powi(4)).max(0.01).sqrt()
                * (1.0 - 0.36 * t)
                * (1.0 + 0.02 * (t * 31.0).sin())
        });
        // Flattened, as it lies.
        for t in &mut c.tris[from..] {
            for v in &mut t.c {
                v.p.y = -0.009 + (v.p.y + 0.009) * 0.62;
                v.n = (v.n * vec3(1.0, 1.6, 1.0)).normalize_or(Vec3::Y);
            }
        }
    }
    c.egg(
        SOFT,
        vec3(0.060, 0.170, 0.050),
        vec3(352.0, 1.0, -36.0),
        [vec3(15.0, 0.0, 3.0), Vec3::Y * 5.0, vec3(-1.0, 0.0, 5.0)],
        0.02,
    );
    // Stomach: a wide J on its left, its folds showing through.
    c.rod(
        SOFT,
        gut,
        &[
            vec3(236.0, 2.0, 0.0),
            vec3(292.0, 5.0, 12.0),
            vec3(350.0, 7.0, 32.0),
            vec3(412.0, 7.0, 40.0),
            vec3(452.0, 5.0, 30.0),
            vec3(446.0, 3.0, 10.0),
            vec3(418.0, 2.0, 2.0),
        ],
        |t| {
            (8.0 + 9.0 * smooth(0.12, 0.42, t))
                * (1.0 - 0.62 * smooth(0.60, 0.88, t))
                * (1.0 + 0.025 * (t * 70.0).sin())
        },
    );
    c.rod(
        SOFT,
        vec3(0.20, 0.014, 0.026),
        &[
            vec3(424.0, 10.0, 60.0),
            vec3(458.0, 10.0, 50.0),
            vec3(474.0, 7.0, 28.0),
        ],
        |t| 6.6 * (t * PI).sin().max(0.05).sqrt(),
    );
    c.rod(
        SOFT,
        vec3(0.66, 0.44, 0.28),
        &[
            vec3(404.0, 9.0, 14.0),
            vec3(420.0, 10.0, 16.0),
            vec3(438.0, 10.0, 18.0),
        ],
        |t| 4.2 * (t * PI).sin().max(0.05).sqrt() * (1.0 + 0.12 * (t * 40.0).sin()),
    );
    // The gut cut open from above: its lining climbs round a stair.
    let core = |t: f32| vec3(414.0 + 104.0 * t, 1.0, -31.0 + 13.0 * t);
    let wide = |t: f32| 15.0 * smooth(-0.08, 0.12, t) * smooth(1.10, 0.80, t);
    let shell = |u: f32, v: f32| {
        let a = PI * (0.92 + 1.16 * v);
        (core(u) + (Vec3::Y * a.sin() + Vec3::Z * a.cos()) * (wide(u) + 0.8)) * 0.001
    };
    sheet(c.tris, SOFT, 120, 60, |u, v| {
        let n = bent(shell, u.clamp(0.003, 0.997), v.clamp(0.003, 0.997));
        let n = if n.dot(shell(u, v) - core(u) * 0.001) > 0.0 {
            -n
        } else {
            n
        };
        corner(shell(u, v), n, gut * 0.9)
    });
    let stair = |u: f32, v: f32| {
        let a = u * TAU * 12.0;
        let lean = 3.4 * (1.0 - v);
        let out = Vec3::Y * a.sin() + Vec3::Z * a.cos();
        (core(u) + out * wide(u) * v.max(0.03) + Vec3::X * lean) * 0.001
    };
    for face in [1.0f32, -1.0] {
        sheet(c.tris, SOFT, 1000, 24, |u, v| {
            let n = bent(stair, u.clamp(0.001, 0.999), v.clamp(0.02, 0.98));
            let n = if n.x * face < 0.0 { -n } else { n };
            corner(
                stair(u, v) + n * 0.0004,
                n,
                vec3(0.68, 0.30, 0.22) * (0.84 + 0.16 * (v * 9.0).sin().abs()),
            )
        });
    }
    c.rod(
        SOFT,
        gut * 0.85,
        &[
            vec3(516.0, 1.0, -18.0),
            vec3(538.0, 2.0, -9.0),
            vec3(562.0, -6.0, 0.0),
        ],
        |t| 6.0 - 2.4 * t,
    );
    // The finger that sheds salt.
    c.rod(
        SOFT,
        vec3(0.45, 0.10, 0.075),
        &[
            vec3(538.0, 5.0, -9.0),
            vec3(522.0, 11.0, -20.0),
            vec3(500.0, 13.0, -24.0),
        ],
        |t| 1.2 + 3.0 * smooth(0.2, 0.5, t) * (1.0 - t.powi(8)).max(0.02).sqrt(),
    );
    for s in [1.0f32, -1.0] {
        // Kidneys: lobed bands against the roof, beside the spine.
        c.rod(
            SOFT,
            vec3(0.22, 0.026, 0.024),
            &[
                vec3(478.0, 13.0, 13.0 * s),
                vec3(520.0, 13.0, 16.0 * s),
                vec3(574.0, 11.0, 10.0 * s),
            ],
            |t| 6.6 * (t * PI).sin().max(0.04).powf(0.4) * (1.0 + 0.10 * (t * 46.0).sin()),
        );
        // Many nerves leave the tube of the neck and join on their way out.
        for i in 0..6 {
            let t = i as f32 / 5.0;
            let x = 140.0 + 88.0 * t;
            let end = sail.at(0.15 + 0.10 * t, 0.0, 0.70, s) - Vec3::Z * s * 14.0;
            c.rod(
                SOFT,
                NERVE,
                &[
                    skin_at(skin, x, 7.0, 0.66, s),
                    skin_at(skin, x + 10.0, 40.0, 0.78, s),
                    end + Vec3::Y * 3.0,
                ],
                |q| 1.15 - 0.3 * q,
            );
        }
        // Behind the shoulder each leaves by itself between two pieces.
        for i in 0..7 {
            let t = i as f32 / 6.0;
            let x = 268.0 + 236.0 * t;
            let end = sail.at(0.40 + 0.55 * t, 0.0, 0.70, s) - Vec3::Z * s * 14.0;
            c.rod(
                SOFT,
                NERVE,
                &[
                    skin_at(skin, x, 6.0, 0.66, s),
                    skin_at(skin, x + 8.0, bar_at(x) * 0.5, 0.80, s),
                    end + Vec3::Y * 2.0,
                ],
                |q| 0.8 - 0.25 * q,
            );
        }
        // From the great vessel under the spine to the wing.
        for (o, colour) in [(0.0f32, ARTERY), (5.0, VEIN)] {
            c.rod(
                SOFT,
                colour,
                &[
                    skin_at(skin, 262.0 + o, 3.0, 0.46, s),
                    skin_at(skin, 254.0 + o, 50.0, 0.70, s),
                    sail.at(0.27, 0.0, 0.66, s) + vec3(o, 3.0, -8.0 * s),
                ],
                |t| 2.4 - 0.5 * t,
            );
        }
    }
    for (z, colour) in [(2.6f32, ARTERY), (-2.6, VEIN)] {
        let line: Vec<Vec3> = (0..=20)
            .map(|i| {
                let x = 200.0 + 440.0 * i as f32 / 20.0;
                skin_at(skin, x, z.abs(), 0.44, z.signum())
            })
            .collect();
        c.rod(SOFT, colour, &line, |t| 3.0 * (1.0 - 0.7 * t));
    }
}
