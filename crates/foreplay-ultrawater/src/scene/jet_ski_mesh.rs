//! Port of `src/scene/jetSkiMesh.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! the procedural jet ski with its rider and helmet, one non-indexed mesh in
//! metres (Y up, +Z forward, origin on the planing waterline under the front
//! of the saddle), plus the baked contact shading (`jetSkiVisibilityData.js`,
//! copied verbatim to `data/jet_ski_contact.b64`) and the buoyancy template.
//!
//! The rider is part of this mesh: vertices `[rider_vertex, helmet_vertex)` are
//! the body, `[helmet_vertex, ..)` the helmet (the terrain shader turns the
//! helmet with `riderPose`, and `markJetSkiFabric` tags the clothing).
//! Bit-identical to node (`tests/jetski.rs`).

// Faithful translation of the JS (constants, loops and NaN-sensitive comparisons).
#![allow(clippy::approx_constant, clippy::type_complexity)]
use crate::scene::floater_meshes::{BuiltFloater, FloaterMesh};
use crate::scene::js_math::{self, hypot, srgb_to_lin};
use std::f64::consts::PI;

const INK: u32 = 0x13181c;
const CARBON: u32 = 0x292f34;
const SLATE: u32 = 0x464d50;
const STEEL: u32 = 0x929ea1;
const IVORY: u32 = 0xe1e1d8;
const PEARL: u32 = 0xebece9;
const FLARE: u32 = 0xf44b19;
const EMBER: u32 = 0xc03013;
const AMBER: u32 = 0xf58e36;
const TEAL: u32 = 0x29d7ca;
const RUBBER: u32 = 0x0e1113;
const GLASS: u32 = 0x153951;

type V3 = [f64; 3];
type Ring = Vec<V3>;

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross([x, y, z]: V3, [u, v, w]: V3) -> V3 {
    [y * w - z * v, z * u - x * w, x * v - y * u]
}
fn unit(p: V3) -> V3 {
    let length = hypot(&p);
    [p[0] / length, p[1] / length, p[2] / length]
}

/// A paint finish: one colour, or a gradient from the ring to the next ring.
#[derive(Clone, Copy)]
enum Fin {
    One(u32),
    Two(u32, u32),
}
use Fin::One;

/// `hard`: a constant (true = 1, false = 0, or a blend) or a per-corner function.
#[derive(Clone, Copy)]
enum Hard<'a> {
    V(f64),
    F(&'a dyn Fn(usize, f64) -> f64),
}
const HARD: Hard<'static> = Hard::V(1.0);
const SOFT: Hard<'static> = Hard::V(0.0);
const INKS: [Option<u32>; 2] = [Some(INK), Some(INK)];
const OPEN: [Option<u32>; 2] = [None, None];

/// One tube profile row `[t, r, colour?, s?]`.
#[derive(Clone, Copy)]
struct Tp(f64, f64, Option<u32>, Option<f64>);
fn pr(t: f64, r: f64) -> Tp {
    Tp(t, r, None, None)
}
fn pc(t: f64, r: f64, c: u32) -> Tp {
    Tp(t, r, Some(c), None)
}
fn ps(t: f64, r: f64, c: u32, s: f64) -> Tp {
    Tp(t, r, Some(c), Some(s))
}

/// `meshBuilder()`: lofts, shells, tubes and suits appended into one soup (f64 until `mesh()`).
#[derive(Default)]
struct Builder {
    positions: Vec<f64>,
    normals: Vec<f64>,
    colors: Vec<f64>,
}

fn color(hex: u32) -> V3 {
    [16, 8, 0].map(|shift| srgb_to_lin(((hex >> shift) & 255) as f64 / 255.0))
}

impl Builder {
    fn vertex_count(&self) -> usize {
        self.positions.len() / 3
    }

    fn emit(&mut self, p: V3, n: V3, c: V3) {
        self.positions.extend(p);
        self.normals.extend(n);
        self.colors.extend(c);
    }

    /// `loft(rings, paint, hard, caps)`.
    fn loft(&mut self, rings: &[Ring], paint: &dyn Fn(usize, usize) -> Fin, hard: Hard<'_>, caps: [Option<u32>; 2]) {
        let last = rings.len() - 1;
        let n = rings[0].len();
        let along: Vec<Vec<V3>> = (0..rings.len())
            .map(|i| (0..rings[i].len()).map(|j| sub(rings[last.min(i + 1)][j], rings[i.saturating_sub(1)][j])).collect())
            .collect();
        for j in 0..n {
            let next = (j + 1) % n;
            let normal = |i: usize, k: usize| -> V3 {
                let ring = &rings[i];
                let crease = match hard {
                    Hard::V(v) => v,
                    Hard::F(f) => f(k.min(n - k), ring[k][2]),
                };
                let normal_at = |edge: V3| unit(cross(edge, along[i][k]));
                if crease == 1.0 {
                    return normal_at(sub(ring[next], ring[j]));
                }
                let smooth = normal_at(sub(ring[(k + 1) % n], ring[(k + n - 1) % n]));
                if crease == 0.0 {
                    return smooth;
                }
                let sharp = normal_at(sub(ring[next], ring[j]));
                unit([0, 1, 2].map(|a| smooth[a] + (sharp[a] - smooth[a]) * crease))
            };
            for i in 0..last {
                let (c, end) = match paint(i, j) {
                    Fin::One(h) => (color(h), color(h)),
                    Fin::Two(a, b) => (color(a), color(b)),
                };
                let (a, b, d, e) = (rings[i][j], rings[i][next], rings[i + 1][j], rings[i + 1][next]);
                let (na, nb, nd, ne) = (normal(i, j), normal(i, next), normal(i + 1, j), normal(i + 1, next));
                self.emit(a, na, c);
                self.emit(b, nb, c);
                self.emit(e, ne, end);
                self.emit(a, na, c);
                self.emit(e, ne, end);
                self.emit(d, nd, end);
            }
        }
        for (i, hex) in [(0, caps[0]), (last, caps[1])] {
            let Some(hex) = hex else { continue };
            let ring = &rings[i];
            let c = color(hex);
            let center = [0, 1, 2].map(|k| ring.iter().fold(0.0, |sum, p| sum + p[k]) / n as f64);
            for j in 0..n {
                let a = ring[j];
                let b = ring[(j + if i != 0 { 1 } else { n - 1 }) % n];
                let normal = unit(cross(sub(a, center), sub(b, center)));
                self.emit(center, normal, c);
                self.emit(a, normal, c);
                self.emit(b, normal, c);
            }
        }
    }

    /// `shell(stations, section, paint, caps, hard, rounded)`: symmetric
    /// cross-sections from keel to crown, stern to bow. Stations are `[z, ...profile]`.
    fn shell(
        &mut self,
        stations: &[&[f64]],
        section: &dyn Fn(&[f64], f64) -> Vec<[f64; 2]>,
        paint: &dyn Fn(usize, usize) -> Fin,
        caps: [Option<u32>; 2],
        hard: Hard<'_>,
        rounded: bool,
    ) -> Vec<Ring> {
        let rings: Vec<Ring> = stations
            .iter()
            .map(|st| {
                let z = st[0];
                let side = section(&st[1..], z);
                let mut all = side.clone();
                all.extend(side[1..side.len() - 1].iter().rev().map(|&[x, y]| [-x, y]));
                all.into_iter().map(|[x, y]| [x, y, z]).collect()
            })
            .collect();
        let end = rings[0].len() - 1;
        let panel = |i: usize, j: usize| paint(i, j.min(end - j));
        if !rounded {
            self.loft(&rings, &panel, hard, caps);
            return rings;
        }
        let slopes: Vec<Vec<[f64; 2]>> = (1..rings.len())
            .map(|r| {
                rings[r]
                    .iter()
                    .enumerate()
                    .map(|(j, &[x, y, z])| {
                        let [px, py, pz] = rings[r - 1][j];
                        [(x - px) / (z - pz), (y - py) / (z - pz)]
                    })
                    .collect()
            })
            .collect();
        let tangent = |i: usize, j: usize, k: usize| {
            let a = slopes[i.saturating_sub(1)][j][k];
            let b = slopes[i.min(slopes.len() - 1)][j][k];
            if a * b > 0.0 { 2.0 * a * b / (a + b) } else { 0.0 }
        };
        let mut curved = vec![rings[0].clone()];
        for i in 0..slopes.len() {
            let dz = stations[i + 1][0] - stations[i][0];
            let mid: Ring = rings[i]
                .iter()
                .enumerate()
                .map(|(j, v)| {
                    [0, 1, 2].map(|k| {
                        0.5 * (v[k] + rings[i + 1][j][k]) + if k == 2 { 0.0 } else { dz * (tangent(i, j, k) - tangent(i + 1, j, k)) / 8.0 }
                    })
                })
                .collect();
            curved.push(mid);
            curved.push(rings[i + 1].clone());
        }
        self.loft(&curved, &|i, j| panel(i >> 1, j), hard, caps);
        curved
    }

    /// `tube(a, b, radius, base, profile, sides, caps)`: tapered or banded tube.
    #[allow(clippy::too_many_arguments)]
    fn tube(&mut self, a: V3, b: V3, radius: f64, base: u32, profile: Option<&[Tp]>, sides: usize, caps: Option<[Option<u32>; 2]>) {
        let default = [pr(0.0, 1.0), pr(1.0, 1.0)];
        let profile = profile.unwrap_or(&default);
        let caps = caps.unwrap_or([Some(base), Some(base)]);
        let length = sub(b, a);
        let axis = unit(length);
        let u = unit(cross(if axis[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] }, axis));
        let v = cross(axis, u);
        let rings: Vec<Ring> = profile
            .iter()
            .map(|&Tp(t, r, _, s)| {
                let s = s.unwrap_or(r);
                (0..sides)
                    .map(|j| {
                        let theta = 2.0 * PI * j as f64 / sides as f64;
                        [0, 1, 2].map(|k| a[k] + t * length[k] + radius * (r * js_math::cos(theta) * u[k] + s * js_math::sin(theta) * v[k]))
                    })
                    .collect()
            })
            .collect();
        self.loft(&rings, &|i, _| One(profile[i].2.unwrap_or(base)), SOFT, caps);
    }

    /// `suit(rows, paint, sides, caps, side)`: vertical loft, rows `[y, z, w, d, slope?, x?]`.
    fn suit(&mut self, rows: &[&[f64]], paint: &dyn Fn(usize, usize) -> Fin, sides: usize, caps: [Option<u32>; 2], side: f64) -> Vec<Ring> {
        let rings: Vec<Ring> = rows
            .iter()
            .map(|r| {
                let (y, z, w, d) = (r[0], r[1], r[2], r[3]);
                let slope = r.get(4).copied().unwrap_or(0.0);
                let x = r.get(5).copied().unwrap_or(0.0);
                (0..sides)
                    .map(|j| {
                        let angle = 2.0 * PI * j as f64 / sides as f64;
                        [x * side + w * js_math::sin(angle), y + slope * js_math::cos(angle), z + d * js_math::cos(angle)]
                    })
                    .collect()
            })
            .collect();
        self.loft(&rings, &|i, j| paint(i, j.min(sides - 1 - j)), SOFT, caps);
        rings
    }

    fn mesh(self) -> FloaterMesh {
        let f = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect();
        FloaterMesh { positions: f(self.positions), normals: f(self.normals), colors: f(self.colors), rider_vertex: 0, helmet_vertex: 0 }
    }
}

fn rev<T>(mut v: Vec<T>) -> Vec<T> {
    v.reverse();
    v
}

/// `bodywork(builder)`: hull, fairings, saddle, nozzle, bars, mirrors, shield and bezel.
fn bodywork(bd: &mut Builder) {
    let hull: [&[f64]; 14] = [
        &[-1.60, 0.415, -0.168, 0.112], &[-1.47, 0.501, -0.235, 0.12], &[-1.18, 0.548, -0.284, 0.129],
        &[-0.86, 0.577, -0.30, 0.135], &[-0.46, 0.6, -0.296, 0.14], &[-0.10, 0.61, -0.277, 0.149],
        &[0.21, 0.61, -0.255, 0.165], &[0.52, 0.592, -0.212, 0.196], &[0.81, 0.561, -0.16, 0.24],
        &[1.06, 0.506, -0.084, 0.281], &[1.29, 0.407, 0.015, 0.317], &[1.47, 0.299, 0.126, 0.358],
        &[1.61, 0.18, 0.222, 0.394], &[1.675, 0.032, 0.271, 0.409],
    ];
    let stripes = [INK, CARBON, RUBBER, CARBON, INK, CARBON, INK, SLATE, INK, RUBBER, EMBER, SLATE, CARBON];
    bd.shell(
        &hull,
        &|p, _z| {
            let (w, k, y) = (p[0], p[1], p[2]);
            let d = y - k;
            vec![
                [0.0, k], [0.38 * w, k + 0.21 * d], [0.45 * w, k + 0.19 * d], [0.48 * w, k + 0.26 * d],
                [0.76 * w, k + 0.49 * d], [0.84 * w, k + 0.46 * d], [0.90 * w, k + 0.59 * d],
                [0.94 * w, k + 0.72 * d], [0.965 * w, y - 0.042f64.min(0.20 * d)], [w, y - 0.026], [w, y],
                [0.968 * w, y + 0.014], [0.89 * w, y + 0.016], [0.0, y + 0.012],
            ]
        },
        &|i, j| One(if j == 7 && i < 5 { EMBER } else { stripes[j] }),
        [Some(CARBON), Some(INK)],
        HARD,
        true,
    );

    let cowl: [&[f64]; 15] = [
        &[-1.29, 0.225, 0.128, 0.182, 0.235], &[-1.19, 0.272, 0.127, 0.222, 0.371],
        &[-0.93, 0.279, 0.13, 0.216, 0.456], &[-0.56, 0.248, 0.13, 0.192, 0.491],
        &[-0.25, 0.224, 0.137, 0.16, 0.516], &[0.02, 0.208, 0.152, 0.155, 0.571],
        &[0.185, 0.298, 0.159, 0.229, 0.631], &[0.346, 0.458, 0.167, 0.365, 0.733],
        &[0.54, 0.549, 0.199, 0.428, 0.808], &[0.72, 0.538, 0.221, 0.423, 0.827],
        &[0.947, 0.482, 0.252, 0.39, 0.757], &[1.173, 0.42, 0.289, 0.33, 0.662],
        &[1.36, 0.345, 0.321, 0.264, 0.58], &[1.53, 0.231, 0.366, 0.186, 0.514], &[1.654, 0.077, 0.393, 0.063, 0.434],
    ];
    let section = |p: &[f64], z: f64| -> Vec<[f64; 2]> {
        let (w, b, shoulder, y) = (p[0], p[1], p[2], p[3]);
        let d = y - b;
        let lower = if z < 0.19 { 0.42 - 0.115 * js_math::cos(z * 4.2) } else { 0.30 + 0.23 * 1f64.min(0f64.max((z - 0.54) / 0.78)) };
        let mid = lower + (0.685 - lower) * 0.51;
        let duct = 0f64.max(1f64.min((z - 0.72) * 5.0).min((1.41 - z) * 4.0));
        let sill = 0f64.max(1f64.min((z - 0.346) * 5.0).min((0.947 - z) * 4.5));
        vec![
            [0.0, b], [0.91 * w, b], [w, b + 0.13 * d], [0.956 * w, b + (lower - 0.041) * d],
            [0.937 * w, b + lower * d], [shoulder * 1.056, b + mid * d], [shoulder, b + 0.685 * d],
            [shoulder * 0.87, b + 0.735 * d], [shoulder * 0.80, b + 0.81 * d],
            [shoulder * 0.53, b + 0.96 * d], [shoulder * 0.435, b + (0.978 - 0.074 * sill) * d],
            [shoulder * (0.261 + 0.131 * duct), y + d * (0.047 * duct - 0.009 - 0.131 * sill)],
            [shoulder * (0.116 + 0.191 * duct), y - d * (0.079 * duct + 0.002 + 0.16 * sill)],
            [0.0, y - (0.093 * duct + 0.155 * sill) * d],
        ]
    };
    let crease = |corner: usize, z: f64| -> f64 {
        if corner < 5 {
            return if corner != 2 { 1.0 } else { 0.0 };
        }
        if corner == 6 || corner == 8 {
            return 0f64.max(0.82f64.min((1.47 - z) / 0.49));
        }
        if corner == 11 || corner == 12 {
            return 0f64.max(1f64.min((1.34 - z) / 0.17));
        }
        0.0
    };
    let fairing = bd.shell(
        &cowl,
        &section,
        &|i, j| {
            One(if j < 2 {
                INK
            } else if j == 2 {
                if i < 5 { CARBON } else { 0xa1220f }
            } else if j == 3 {
                if i < 5 { EMBER } else { INK }
            } else if j < 6 {
                if i < 5 { if j == 4 { INK } else { CARBON } } else if i < 13 { IVORY } else { EMBER }
            } else if j < 8 {
                if i > 5 && i < 11 { INK } else if i < 12 { EMBER } else { FLARE }
            } else if j == 8 {
                FLARE
            } else if j == 9 {
                if i < 9 { INK } else if i < 12 { 0xfc581e } else { FLARE }
            } else if j == 10 {
                if i < 9 { CARBON } else { FLARE }
            } else if j == 11 {
                if i < 12 { INK } else { FLARE }
            } else if i < 12 {
                RUBBER
            } else {
                FLARE
            })
        },
        [Some(INK), Some(FLARE)],
        Hard::F(&crease),
        true,
    );

    let inlet = |z: f64| -> [f64; 2] {
        let i = if z <= cowl[11][0] { 10 } else { 11 };
        let (za, a, zb, b) = (cowl[i][0], &cowl[i][1..], cowl[i + 1][0], &cowl[i + 1][1..]);
        let [ax, ay] = section(a, za)[12];
        let [bx, by] = section(b, zb)[12];
        let t = (z - za) / (zb - za);
        [ax + (bx - ax) * t, ay + (by - ay) * t]
    };
    for k in 0..4 {
        let z = 0.97 + k as f64 * 0.068;
        let vane: Vec<Ring> = [-1.0f64, 0.0, 1.0]
            .iter()
            .map(|&s| {
                let at = z + if s != 0.0 { 0.0 } else { 0.031 };
                let [width, y] = inlet(at);
                [[-0.018, -0.02], [0.023, -0.008], [0.025, 0.006], [-0.018, 0.024]]
                    .iter()
                    .map(|&[dy, dz]| [s * (width + 0.007), y + dy, at + dz])
                    .collect()
            })
            .collect();
        bd.loft(&vane, &|_, j| One(if j == 1 { SLATE } else if j == 2 { CARBON } else { INK }), HARD, INKS);
    }
    let [_, latch_y] = inlet(1.279);
    bd.tube([0.0, latch_y - 0.016, 1.272], [0.0, latch_y + 0.023, 1.285], 0.044, RUBBER,
        Some(&[pr(0.0, 1.04), pc(0.65, 0.95, STEEL), pc(0.8, 0.74, INK), pr(1.0, 0.70)]), 10, Some([None, Some(CARBON)]));
    bd.tube([-0.021, latch_y + 0.023, 1.286], [0.021, latch_y + 0.023, 1.286], 0.007, STEEL, None, 5, None);

    bd.shell(
        &[
            &[-1.178, 0.101, 0.341, 0.432], &[-1.086, 0.206, 0.364, 0.594], &[-0.966, 0.221, 0.402, 0.657],
            &[-0.76, 0.21, 0.411, 0.678], &[-0.618, 0.198, 0.454, 0.70], &[-0.52, 0.184, 0.48, 0.664],
            &[-0.367, 0.164, 0.48, 0.642], &[-0.115, 0.141, 0.50, 0.65], &[0.035, 0.147, 0.51, 0.673], &[0.215, 0.151, 0.54, 0.682],
        ],
        &|p, _| {
            let (w, b, y) = (p[0], p[1], p[2]);
            let d = y - b;
            vec![[0.0, b], [0.82 * w, b], [w, b + d * 0.42], [0.99 * w, b + d * 0.67],
                [0.96 * w, b + d * 0.73], [0.85 * w, b + d * 0.86], [0.55 * w, y - 0.006], [0.0, y]]
        },
        &|i, j| One(if j == 3 { FLARE } else if j < 3 { RUBBER } else if i == 2 { INK } else if i < 4 { CARBON } else { RUBBER }),
        [Some(RUBBER), Some(INK)],
        SOFT,
        true,
    );

    bd.tube([0.0, 0.018, -1.675], [0.0, 0.018, -1.54], 0.095, RUBBER,
        Some(&[pr(0.47, 0.65), pc(0.055, 0.734, STEEL), pc(0.0, 0.784, STEEL), pc(0.01, 0.872, SLATE),
            pc(0.12, 1.0, CARBON), pc(0.71, 1.05, STEEL), pr(1.0, 1.11)]), 24, None);
    bd.tube([0.0, 0.018, -1.60], [0.0, 0.018, -1.664], 0.024, CARBON,
        Some(&[pr(0.0, 1.0), pc(0.84, 0.76, SLATE), pr(1.0, 0.66)]), 10, Some([None, Some(SLATE)]));
    bd.tube([-0.235, 0.415, -1.26], [0.235, 0.415, -1.26], 0.022, CARBON, None, 8, None);
    bd.tube([-0.285, 0.097, -1.638], [0.285, 0.097, -1.638], 0.023, RUBBER, Some(&[
        pc(0.0, 1.0, STEEL), pc(0.08, 1.0, FLARE), pr(0.18, 1.0), pc(0.82, 1.0, FLARE), pc(0.92, 1.0, STEEL), pr(1.0, 1.0),
    ]), 6, None);
    for k in 0..5 {
        let k = k as f64;
        bd.tube([-0.346, 0.127 + k * 0.003, -1.543 + 0.048 * k], [0.346, 0.127 + k * 0.003, -1.543 + 0.048 * k], 0.008, RUBBER, None, 6, None);
    }
    bd.tube([0.0, 0.566, 0.495], [0.0, 0.92, 0.48], 0.073, INK, Some(&[pr(0.0, 1.62), pc(0.86, 0.73, STEEL), pr(1.0, 0.72)]), 8, Some(OPEN));
    bd.tube([-0.164, 0.909, 0.48], [0.164, 0.909, 0.48], 0.052, RUBBER,
        Some(&[pr(0.0, 0.67), pc(0.1, 0.85, CARBON), pc(0.16, 1.0, INK), pc(0.195, 1.0, RUBBER), pc(0.23, 1.03, CARBON),
            pc(0.77, 1.03, RUBBER), pc(0.805, 1.0, INK), pc(0.84, 1.0, CARBON), pr(0.9, 0.85), pr(1.0, 0.67)]), 10, None);
    bd.tube([0.0, 0.946, 0.49], [0.0, 0.968, 0.483], 0.026, INK,
        Some(&[pr(0.0, 1.0), pc(0.54, 0.94, SLATE), pc(0.78, 0.76, EMBER), pr(1.0, 0.68)]), 12, Some([None, Some(EMBER)]));
    for s in [-1.0f64, 1.0] {
        let p = |x: f64, y: f64, z: f64| [x * s, y, z];
        bd.tube(p(0.224, 0.411, -1.26), p(0.174, 0.423, -1.045), 0.023, CARBON, None, 6, Some(OPEN));
        bd.tube(p(0.261, 0.097, -1.637), p(0.261, 0.064, -1.54), 0.025, STEEL, None, 6, Some(OPEN));
        bd.tube(p(0.177, 0.285, -1.25), p(0.216, 0.257, -1.275), 0.035, INK, None, 6, None);
        bd.tube(p(0.216, 0.257, -1.275), p(0.176, 0.243, -1.28), 0.024, 0xff2412, None, 6, Some([None, Some(INK)]));
        bd.tube(p(0.474, 0.145, -1.084), p(0.528, 0.16, -0.36), 0.031, INK, Some(&[pr(0.0, 0.17), pr(0.19, 0.83), pr(1.0, 1.0)]), 10, None);
        bd.tube(p(0.528, 0.16, -0.36), p(0.53, 0.205, 0.45), 0.031, INK, Some(&[pr(0.0, 1.0), pr(0.64, 1.13), pr(1.0, 0.37)]), 10, None);
        bd.tube(p(0.10, 0.914, 0.48), p(0.26, 0.951, 0.42), 0.018, STEEL, None, 6, Some(OPEN));
        bd.tube(p(0.177, 0.932, 0.458), p(0.224, 0.944, 0.438), 0.036, RUBBER,
            Some(&[pc(0.0, 0.8, CARBON), pc(0.18, 1.0, INK), pr(0.81, 1.0), pr(1.0, 0.88)]), 10, None);
        bd.tube(p(0.197, 0.953, 0.439), p(0.197, 0.973, 0.422), 0.013, INK,
            Some(&[pr(0.0, 1.14), pc(0.69, 1.0, CARBON), pr(1.0, 0.85)]), 8, Some([None, Some(if s > 0.0 { EMBER } else { SLATE })]));
        bd.tube(p(0.206, 0.943, 0.441), p(0.378, 0.953, 0.394), 0.024, RUBBER,
            Some(&[pc(0.0, 1.35, CARBON), pc(0.13, 1.33, FLARE), pr(0.18, 1.0), pc(0.94, 1.0, STEEL), pr(1.0, 1.04)]), 8, None);
        bd.tube(p(0.215, 0.93, 0.47), p(0.356, 0.935, 0.445), 0.007, STEEL, None, 5, None);
        bd.tube(p(0.225, 0.712, 0.682), p(0.369, 0.747, 0.634), 0.021, INK, None, 6, Some(OPEN));
        bd.tube(p(0.363, 0.747, 0.605), p(0.385, 0.741, 0.704), 0.086, GLASS,
            Some(&[ps(0.0, 0.89, INK, 0.418), ps(0.25, 1.0, INK, 0.47), ps(0.39, 0.99, FLARE, 0.513), ps(0.73, 0.86, EMBER, 0.372), ps(1.0, 0.38, EMBER, 0.11)]),
            14, Some([Some(GLASS), Some(EMBER)]));
        let louvre = |fraction: f64, j: usize| {
            let (za, a, zb, b) = (cowl[9][0], &cowl[9][1..], cowl[10][0], &cowl[10][1..]);
            let [ax, ay] = section(a, za)[j];
            let [bx, by] = section(b, zb)[j];
            p(ax + (bx - ax) * fraction, ay + (by - ay) * fraction, za + (zb - za) * fraction)
        };
        for k in 0..4 {
            let t = 0.07 + 0.196 * k as f64;
            let rib: Vec<Ring> = [6usize, 7, 8]
                .iter()
                .enumerate()
                .map(|(i, &j)| {
                    let [x, y, z] = louvre(t + 0.1 * i as f64, j);
                    let ring: Ring = [[-0.005, -0.011], [0.015, 0.004], [0.013, 0.012], [-0.009, 0.011]]
                        .iter()
                        .map(|&[d, dz]| [x + s * d * 0.78, y + d * 0.63, z + dz])
                        .collect();
                    if s > 0.0 { rev(ring) } else { ring }
                })
                .collect();
            bd.loft(&rib, &|_, j| One(if j == 1 { SLATE } else { CARBON }), HARD, INKS);
        }
        let scoop: Vec<Ring> = [[0.54, 0.065], [0.54, 0.31], [0.54, 0.43], [0.55, 0.418],
            [0.57, 0.372], [0.59, 0.32], [0.61, 0.252], [0.67, 0.18], [0.76, 0.074]]
            .iter()
            .enumerate()
            .map(|(i, &[t, radius])| {
                let f = &fairing[2 * 7 + i];
                let [x0, y0, z] = f[4];
                let [x1, y1, _] = f[5];
                let points: Ring = [[-1.0, -0.15], [-0.94, 0.17], [-0.72, 0.44], [0.5, 0.45], [0.91, 0.32], [1.0, -0.21]]
                    .iter()
                    .map(|&[w, d]| {
                        let (dx, dy) = (x1 - x0, y1 - y0);
                        p(x0 + (t + w * radius) * dx + d * radius * dy, y0 + (t + w * radius) * dy - d * radius * dx, z)
                    })
                    .collect();
                if s > 0.0 { points } else { rev(points) }
            })
            .collect();
        let scoop_paint = [INK, FLARE, RUBBER, CARBON, INK, INK];
        bd.loft(&scoop, &|_, j| One(scoop_paint[if s > 0.0 || j == 5 { j } else { 4 - j }]), HARD, INKS);
        for k in 0..10 {
            let k = k as f64;
            let (z, y) = (-1.147 + 0.123 * k, 0.144 + k * 0.0021);
            let tread: Vec<Ring> = [0.258, 0.464]
                .iter()
                .map(|&x| {
                    let ring: Ring = [[-0.007, -0.035], [0.011, -0.021], [0.012, 0.022], [-0.004, 0.033]]
                        .iter()
                        .map(|&[h, dz]| p(x, y + h, z + x * 0.14 + dz))
                        .collect();
                    if s > 0.0 { ring } else { rev(ring) }
                })
                .collect();
            bd.loft(&tread, &|_, _| One(RUBBER), HARD, [Some(RUBBER), Some(RUBBER)]);
        }
    }
    let shield_crease = |corner: usize, _z: f64| if corner <= 2 { 1.0 } else { 0.0 };
    bd.shell(
        &[
            &[0.544, 0.183, 0.696, 0.896], &[0.57, 0.204, 0.704, 0.945], &[0.592, 0.211, 0.705, 0.949],
            &[0.696, 0.222, 0.711, 0.908], &[0.823, 0.197, 0.686, 0.849], &[0.898, 0.164, 0.685, 0.796],
            &[0.936, 0.137, 0.688, 0.764],
        ],
        &|p, _| {
            let (w, y, top) = (p[0], p[1], p[2]);
            let d = top - y;
            vec![[0.0, y], [w, y], [0.978 * w, y + d * 0.365], [0.858 * w, y + d * 0.607],
                [0.71 * w, y + d * 0.788], [0.405 * w, y + d * 0.95], [0.0, top]]
        },
        &|i, j| One(if j < 2 || i == 0 || i == 5 { INK } else if j == 2 || i == 1 { CARBON } else { GLASS }),
        [Some(CARBON), Some(RUBBER)],
        Hard::F(&shield_crease),
        true,
    );
    let rim: Vec<Ring> = [[0.532, 0.96], [0.51, 1.0], [0.504, 0.91], [0.512, 0.82]]
        .iter()
        .map(|&[z, r]| {
            rev([[0.0, -0.044], [0.074, -0.044], [0.091, -0.028], [0.101, 0.029], [0.084, 0.047],
                [-0.084, 0.047], [-0.101, 0.029], [-0.091, -0.028], [-0.074, -0.044]]
                .iter()
                .map(|&[x, y]| [x * r, 0.852 + y * r, z + 0.4 * y * r])
                .collect())
        })
        .collect();
    bd.loft(&rim, &|i, _| One(if i == 1 { SLATE } else { INK }), HARD, [None, Some(RUBBER)]);
    for s in [-1.0f64, 1.0] {
        for k in 0..3 {
            let y = 0.83 + 0.022 * k as f64;
            bd.tube([s * 0.127, y, 0.547], [s * 0.127, y + 0.008, 0.532], 0.01, CARBON,
                Some(&[pr(0.0, 1.16), pc(0.63, 1.12, SLATE), pr(1.0, 0.84)]), 8, Some([None, Some(if k == 0 { AMBER } else { INK })]));
        }
        bd.tube([s * 0.17, 0.806, 0.656], [s * 0.193, 0.831, 0.656], 0.014, RUBBER,
            Some(&[pr(0.0, 1.2), pc(0.67, 1.0, STEEL), pr(1.0, 0.67)]), 8, Some([None, Some(CARBON)]));
    }
}

/// `rider(builder)`: boots, legs, sleeves, gloves, vest, harness and collar.
fn rider(bd: &mut Builder) {
    const GRAPHITE: u32 = 0x222a2e;
    const PAD: u32 = 0x394145;
    const VEST_ORANGE: u32 = 0xc64b1c;
    for s in [-1.0f64, 1.0] {
        let p = |x: f64, y: f64, z: f64| [s * x, y, z];
        bd.suit(
            &[
                &[0.164, -0.177, 0.055, 0.13, 0.006, 0.341], &[0.179, -0.17, 0.063, 0.147, 0.008, 0.342],
                &[0.188, -0.168, 0.066, 0.15, 0.009, 0.342], &[0.206, -0.168, 0.066, 0.147, 0.003, 0.342],
                &[0.229, -0.181, 0.062, 0.123, -0.007, 0.34], &[0.255, -0.206, 0.055, 0.08, -0.009, 0.338],
                &[0.272, -0.209, 0.058, 0.072, -0.014, 0.336], &[0.282, -0.204, 0.054, 0.069, -0.016, 0.335],
                &[0.308, -0.196, 0.059, 0.071, -0.017, 0.334],
            ],
            &|i, j| {
                One(if i == 0 {
                    RUBBER
                } else if i == 1 {
                    PAD
                } else if i == 2 && j < 2 {
                    GRAPHITE
                } else if i == 5 {
                    CARBON
                } else if i == 7 && j == 3 {
                    TEAL
                } else {
                    INK
                })
            },
            14,
            [Some(RUBBER), Some(INK)],
            s,
        );
        bd.suit(
            &[
                &[0.248, -0.216, 0.043, 0.055, 0.0, 0.335], &[0.31, -0.192, 0.052, 0.073, -0.016, 0.33],
                &[0.346, -0.163, 0.061, 0.086, -0.018, 0.318], &[0.399, -0.124, 0.071, 0.101, -0.022, 0.30],
                &[0.451, -0.073, 0.067, 0.103, -0.019, 0.284], &[0.497, -0.021, 0.063, 0.091, -0.016, 0.269],
                &[0.531, 0.003, 0.072, 0.09, -0.013, 0.261], &[0.572, 0.012, 0.081, 0.088, -0.004, 0.254],
                &[0.606, -0.015, 0.083, 0.106, 0.003, 0.247], &[0.634, -0.072, 0.088, 0.14, 0.013, 0.237],
                &[0.667, -0.16, 0.101, 0.17, 0.018, 0.204], &[0.716, -0.25, 0.113, 0.172, 0.011, 0.166],
                &[0.762, -0.313, 0.108, 0.148, 0.003, 0.126], &[0.814, -0.341, 0.074, 0.11, 0.0, 0.096],
                &[0.83, -0.345, 0.05, 0.06, 0.0, 0.088],
            ],
            &|i, j| {
                One(if (5..9).contains(&i) && j < 2 {
                    if j == 0 && i > 5 && i < 8 { PAD } else { GRAPHITE }
                } else if i == 9 && j == 2 {
                    EMBER
                } else if i >= 9 {
                    if j == 3 || (j == 2 && i < 12) { GRAPHITE } else { INK }
                } else if j == 4 {
                    CARBON
                } else if j == 2 {
                    GRAPHITE
                } else {
                    INK
                })
            },
            14,
            OPEN,
            s,
        );

        // x, y, z, half width, half depth, angle above horizontal, finish
        let sleeve: [(f64, f64, f64, f64, f64, f64, u32); 19] = [
            (0.143, 1.166, -0.122, 0.041, 0.043, 55.0, INK),
            (0.165, 1.148, -0.102, 0.077, 0.071, 55.0, INK),
            (0.188, 1.129, -0.076, 0.088, 0.085, 55.0, GRAPHITE),
            (0.218, 1.103, -0.05, 0.086, 0.089, 55.0, CARBON),
            (0.247, 1.075, -0.023, 0.078, 0.082, 54.0, GRAPHITE),
            (0.265, 1.052, -0.006, 0.070, 0.079, 53.0, PEARL),
            (0.274, 1.037, 0.004, 0.067, 0.078, 53.0, EMBER),
            (0.284, 1.019, 0.016, 0.067, 0.079, 52.0, GRAPHITE),
            (0.304, 0.987, 0.038, 0.062, 0.074, 50.0, INK),
            (0.322, 0.951, 0.06, 0.057, 0.065, 41.0, CARBON),
            (0.33, 0.935, 0.077, 0.054, 0.062, 26.0, GRAPHITE),
            (0.334, 0.93, 0.102, 0.057, 0.063, 8.0, INK),
            (0.332, 0.93, 0.13, 0.064, 0.068, -3.0, GRAPHITE),
            (0.324, 0.938, 0.174, 0.068, 0.065, -7.0, CARBON),
            (0.312, 0.952, 0.245, 0.055, 0.049, -9.0, GRAPHITE),
            (0.301, 0.966, 0.31, 0.044, 0.039, -8.0, INK),
            (0.299, 0.969, 0.328, 0.043, 0.039, -5.0, TEAL),
            (0.298, 0.97, 0.338, 0.043, 0.039, 0.0, RUBBER),
            (0.298, 0.97, 0.362, 0.04, 0.035, 0.0, 0), // no finish upstream (last ring only)
        ];
        let arm: Vec<Ring> = sleeve
            .iter()
            .map(|&(x, y, z, w, d, angle, _)| {
                let tilt = angle * PI / 180.0;
                (0..14)
                    .map(|j| {
                        let a = j as f64 * PI / 7.0;
                        let r = d * js_math::sin(a);
                        [s * x + w * js_math::cos(a), y + r * js_math::cos(tilt), z + r * js_math::sin(tilt)]
                    })
                    .collect()
            })
            .collect();
        bd.loft(&arm, &|i, j| One(if (8..=12).contains(&i) && (8..=12).contains(&j) { PAD } else { sleeve[i].6 }), SOFT, [Some(INK), None]);
        bd.tube(p(0.298, 0.97, 0.332), p(0.295, 0.964, 0.442), 0.053, RUBBER, Some(&[
            ps(0.0, 0.82, RUBBER, 0.815), ps(0.16, 0.91, CARBON, 0.85), ps(0.39, 1.04, EMBER, 0.82),
            ps(0.72, 1.07, FLARE, 0.75), ps(1.0, 0.93, INK, 0.52),
        ]), 8, Some([None, Some(RUBBER)]));
        for finger in 0..4 {
            let x = 0.259 + finger as f64 * 0.024;
            let z = 0.476 - finger as f64 * 0.005;
            let bend = [[0.978, -0.061, 1.0, 0.0], [0.965, -0.009, 0.98, 0.7], [0.933, 0.0, 0.95, 1.74], [0.918, -0.031, 0.81, 2.78]];
            let grip: Vec<Ring> = bend
                .iter()
                .map(|&[y, offset, radius, tilt]| {
                    (0..5)
                        .map(|j| {
                            let a = j as f64 * PI * 0.4;
                            let d = 0.016 * radius * js_math::sin(a);
                            [s * x + 0.013 * radius * js_math::cos(a), y + d * js_math::cos(tilt), z + offset + d * js_math::sin(tilt)]
                        })
                        .collect()
                })
                .collect();
            bd.loft(&grip, &|i, _| One(if i == 0 { PAD } else if i == 1 { GRAPHITE } else { RUBBER }), SOFT, [None, Some(RUBBER)]);
        }
        bd.tube(p(0.264, 0.963, 0.374), p(0.257, 0.921, 0.427), 0.022, INK,
            Some(&[pr(0.0, 1.1), pc(0.67, 0.96, PAD), pr(1.0, 0.62)]), 6, Some([None, Some(INK)]));
    }
    let vest = bd.suit(
        &[
            &[0.604, -0.372, 0.105, 0.094], &[0.657, -0.362, 0.164, 0.132], &[0.723, -0.365, 0.185, 0.151],
            &[0.784, -0.351, 0.171, 0.15], &[0.816, -0.314, 0.158, 0.13, -0.016],
            &[0.85, -0.283, 0.151, 0.119, -0.034], &[0.866, -0.282, 0.162, 0.134, -0.036],
            &[0.902, -0.261, 0.164, 0.135, -0.04], &[0.915, -0.254, 0.177, 0.148, -0.041],
            &[0.954, -0.227, 0.181, 0.154, -0.044], &[0.961, -0.222, 0.177, 0.149, -0.045],
            &[0.989, -0.198, 0.183, 0.155, -0.047], &[1.0, -0.186, 0.189, 0.163, -0.048],
            &[1.059, -0.139, 0.209, 0.164, -0.048], &[1.103, -0.1, 0.213, 0.161, -0.044],
            &[1.146, -0.064, 0.205, 0.146, -0.035], &[1.189, -0.032, 0.156, 0.12, -0.024],
            &[1.21, -0.01, 0.111, 0.092, -0.017],
        ],
        &|i, j| {
            One(if i < 5 {
                if i == 4 { GRAPHITE } else { INK }
            } else if i < 7 || i == 9 || i == 10 {
                RUBBER
            } else if j == 4 || j == 5 {
                INK
            } else if j == 0 || j == 9 {
                GRAPHITE
            } else if i == 13 && (j == 3 || j == 6) {
                IVORY
            } else if i >= 15 || j == 3 || j == 6 {
                EMBER
            } else {
                VEST_ORANGE
            })
        },
        20,
        INKS,
        1.0,
    );
    let zip: Vec<Ring> = vest[6..17]
        .iter()
        .map(|ring| {
            let [_, y, z] = ring[0];
            [[-0.011, 0.009], [-0.005, 0.011], [0.0, 0.007], [0.005, 0.011], [0.011, 0.009], [0.011, -0.006], [-0.011, -0.006]]
                .iter()
                .map(|&[x, d]| [x, y, z + d])
                .collect()
        })
        .collect();
    bd.loft(&zip, &|i, j| One(if i == 7 { STEEL } else if j == 1 || j == 2 { SLATE } else { RUBBER }), HARD, OPEN);
    bd.tube([0.0, 1.131, -0.051], [0.0, 1.287, 0.079], 0.078, RUBBER,
        Some(&[pr(0.0, 1.21), pc(0.376, 1.165, CARBON), pr(0.45, 1.18), pr(0.626, 1.04), pr(1.0, 0.872)]), 14, Some(OPEN));
    for s in [-1.0f64, 1.0] {
        let webbing: Vec<Ring> = vest[7..17]
            .iter()
            .enumerate()
            .map(|(i, ring)| {
                let [x, y, z] = ring[(10.0 - 2.0 * s) as usize];
                let r = if i == 3 || i == 4 { 0.022 } else { 0.015 };
                let f = if i == 3 || i == 4 { 0.018 } else { 0.009 };
                let points: Ring = [[-r, -0.005], [r, -0.005], [r, f], [-r, f]]
                    .iter()
                    .map(|&[w, d]| [x + s * (0.82 * w + 0.57 * d), y + 0.48 * d, z + 0.57 * w - 0.82 * d])
                    .collect();
                if s > 0.0 { points } else { rev(points) }
            })
            .collect();
        bd.loft(&webbing, &|i, _| One(if i == 3 { PAD } else if i == 2 || i == 4 { RUBBER } else { GRAPHITE }), HARD, INKS);
        let strap: Vec<Ring> = vest[11..17]
            .iter()
            .enumerate()
            .map(|(i, ring)| {
                let [x, y, z] = ring[if s > 0.0 { 2 } else { 18 }];
                let r = if i == 2 { 0.024 } else { 0.018 };
                let points: Ring = [[-r, 0.013], [r, 0.013], [r, -0.006], [-r, -0.006]]
                    .iter()
                    .map(|&[w, d]| [x + s * (0.88 * w + 0.48 * d), y, z - 0.48 * w + 0.88 * d])
                    .collect();
                if s > 0.0 { points } else { rev(points) }
            })
            .collect();
        bd.loft(&strap, &|i, _| One(if i == 2 { SLATE } else if i == 1 { RUBBER } else { INK }), HARD, OPEN);
        let bridge: Vec<Ring> = [[0.094, 1.162, 0.065, 1.18], [0.107, 1.187, 0.048, 0.67],
            [0.117, 1.207, -0.027, 0.15], [0.109, 1.222, -0.089, -0.12], [0.094, 1.208, -0.131, -0.96]]
            .iter()
            .map(|&[x, y, z, pitch]| {
                let ring: Ring = [[-0.018, -0.014], [0.018, -0.014], [0.018, 0.008], [-0.018, 0.008]]
                    .iter()
                    .map(|&[dx, d]| [s * (x + dx), y + d * js_math::cos(pitch), z + d * js_math::sin(pitch)])
                    .collect();
                if s > 0.0 { rev(ring) } else { ring }
            })
            .collect();
        bd.loft(&bridge, &|_, _| One(INK), HARD, INKS);
        let [x, y, z] = vest[13][if s > 0.0 { 2 } else { 18 }];
        for dy in [-0.011, 0.01] {
            bd.tube([x - 0.022 * s, y + dy, z + 0.027 + dy], [x + 0.022 * s, y + dy, z + 0.003 + dy], 0.006, PAD, None, 6, None);
        }
    }
}

/// `helmet(builder)`: dome with visor, chin guard, crown intakes and ear vents.
fn helmet(bd: &mut Builder) {
    const GRAPHITE: u32 = 0x222a2e;
    let visor = [0x0c1c37u32, 0x113252, 0x206582, 0x1891ac];
    let dome = bd.suit(
        &[
            &[1.21, 0.094, 0.095, 0.134, -0.008], &[1.235, 0.113, 0.103, 0.176, -0.024],
            &[1.271, 0.109, 0.112, 0.187, -0.026], &[1.29, 0.103, 0.119, 0.182, -0.021],
            &[1.307, 0.092, 0.125, 0.168, -0.016], &[1.329, 0.097, 0.131, 0.169, -0.013],
            &[1.372, 0.097, 0.132, 0.177, -0.007], &[1.393, 0.097, 0.13, 0.175],
            &[1.405, 0.095, 0.13, 0.189, -0.001], &[1.425, 0.083, 0.132, 0.174, -0.009],
            &[1.456, 0.075, 0.123, 0.139, -0.014], &[1.481, 0.072, 0.091, 0.108, -0.012],
            &[1.497, 0.077, 0.052, 0.068, -0.006], &[1.501, 0.081, 0.024, 0.035],
        ],
        &|i, sector| {
            let j = sector >> 1;
            if i == 0 || (i == 1 && j < 2) {
                return One(RUBBER);
            }
            if i == 2 && j < 2 {
                return One(GRAPHITE);
            }
            if (4..=7).contains(&i) && j <= 5 {
                if j == 5 || i == 7 {
                    return One(RUBBER);
                }
                return Fin::Two(visor[i - 4], visor[i - 3]);
            }
            if (i == 3 && j < 5) || (i == 8 && j == 0) || (j >= 10 && i < 7) {
                return One(INK);
            }
            if i == 3 || i == 8 || (j == 1 && i >= 8) || (j == 10 && i > 8) {
                return One(EMBER);
            }
            if (i == 2 && j >= 4) || j == 11 {
                return One(CARBON);
            }
            One(if i > 8 || (j > 5 && i >= 6) || i == 2 { PEARL } else { FLARE })
        },
        48,
        [Some(RUBBER), Some(IVORY)],
        1.0,
    );
    bd.shell(
        &[&[0.258, 0.052, 1.226, 1.264], &[0.292, 0.041, 1.22, 1.257], &[0.309, 0.028, 1.227, 1.251]],
        &|p, _| {
            let (w, y, top) = (p[0], p[1], p[2]);
            vec![[0.0, y], [w * 0.78, y], [w, top - 0.01], [0.0, top]]
        },
        &|i, j| One(if i == 1 && j == 2 { SLATE } else { INK }),
        [None, Some(RUBBER)],
        HARD,
        false,
    );
    for s in [-1.0f64, 1.0] {
        let scoop: Vec<Ring> = [12usize, 11, 10, 9]
            .iter()
            .enumerate()
            .map(|(k, &i)| {
                let [x, y, z] = dome[i][if s > 0.0 { 3 } else { 45 }];
                let width = [0.006, 0.016, 0.022, 0.018][k];
                let rise = [0.001, 0.008, 0.012, 0.011][k];
                let ring: Ring = [[-1.0, -0.014], [1.0, -0.014], [0.89, 0.63 * rise], [0.34, rise], [-0.86, 0.93 * rise]]
                    .iter()
                    .map(|&[w, d]| [x + s * w * width, y + d - w * width * 0.34, z + d * k as f64 * 0.22])
                    .collect();
                if s > 0.0 { ring } else { rev(ring) }
            })
            .collect();
        bd.loft(&scoop, &|_, j| One(if j == 2 { PEARL } else { GRAPHITE }), HARD, [Some(INK), Some(RUBBER)]);
        bd.tube([s * 0.112, 1.355, 0.095], [s * 0.138, 1.355, 0.095], 0.029, INK,
            Some(&[pr(0.0, 1.0), pc(0.74, 1.0, SLATE), pr(0.88, 0.56), pr(1.0, 0.56)]), 14, Some([None, Some(STEEL)]));
    }
}

/// `jetSkiGeometry()`: hull, rider and helmet before the contact bake.
pub fn jet_ski_geometry() -> FloaterMesh {
    let mut bd = Builder::default();
    bodywork(&mut bd);
    let rider_vertex = bd.vertex_count();
    rider(&mut bd);
    let helmet_vertex = bd.vertex_count();
    helmet(&mut bd);
    let mut mesh = bd.mesh();
    mesh.rider_vertex = rider_vertex;
    mesh.helmet_vertex = helmet_vertex;
    mesh
}

/// `atob` of the baked contact string (forgiving base64: whitespace ignored).
fn decode_base64(text: &str) -> Vec<u8> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a' + 26) as u32,
            b'0'..=b'9' => (c - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        })
    };
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for &c in text.as_bytes() {
        let Some(v) = val(c) else { continue };
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    out
}

/// The `contact` export of `jetSkiVisibilityData.js` (two 4-bit samples per byte).
fn contact_bytes() -> Vec<u8> {
    let text = include_str!("../../data/jet_ski_contact.b64");
    let body = text.lines().filter(|l| !l.starts_with("//")).collect::<String>();
    decode_base64(&body)
}

/// `buildJetSki()`: geometry with the baked contact darkening and the
/// buoyancy template (~390 kg at half immersion, rider included).
pub fn build_jet_ski() -> BuiltFloater {
    let mut mesh = jet_ski_geometry();
    let bytes = contact_bytes();
    let c = &mut mesh.colors;
    assert_eq!(bytes.len(), c.len().div_ceil(6), "Rebake the jet ski after changing geometry");
    let mut v = 0;
    let mut k = 0;
    while k < c.len() {
        let skip = (c[k] as f64) < 0.05 && c[k + 2] as f64 - c[k + 1] as f64 > 0.023;
        if !skip {
            let blocked = ((bytes[v >> 1] >> (4 * (v & 1))) & 15) as f64;
            let gain = 1.0 - blocked * ((if c[k] as f64 > 0.33 { 0.32 } else { 0.52 }) / 15.0);
            for o in 0..3 {
                c[k + o] = (c[k + o] as f64 * gain) as f32;
            }
        }
        v += 1;
        k += 3;
    }
    let mut samples = vec![];
    for (z, width) in [(-1.14, 0.31), (-0.38, 0.35), (0.38, 0.35), (1.14, 0.24)] {
        samples.push([-width, 0.0, z]);
        samples.push([width, 0.0, z]);
    }
    BuiltFloater { mesh, rough: 0.26, metal: 0.07, volume: 0.76, density: 512.5, samples, cell_height: 0.48 }
}
