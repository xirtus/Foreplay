// SPDX-License-Identifier: MPL-2.0
//! Shapes the hand-built buildings share (`foreplay-polyamour::vernacular::kit`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Nothing here is straight or flat: logs sway and taper, stones are lumpy, boards are warped,
//! cloth sags between its poles. Every shape is a closed solid in metres, Y up, so it can be a
//! piece of its own and break away from the rest.

use crate::building_pieces::{PieceMesh, PieceVertex};
use crate::building_trim::join;
use crate::classical::{lid, skin};
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{PI, TAU};

pub(crate) fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
pub(crate) fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// Small repeatable random numbers.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn span(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.next()
    }
    /// Plus or minus `a`.
    pub fn pm(&mut self, a: f64) -> f64 {
        self.span(-a, a)
    }
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() * n as f64) as usize).min(n.saturating_sub(1))
    }
    pub fn seed(&mut self) -> u64 {
        (self.next() * 9.0e15) as u64
    }
}

fn hash(i: i64, j: i64, s: u64) -> f64 {
    let mut h = (i as u64).wrapping_mul(0x8da6_b343)
        ^ (j as u64).wrapping_mul(0xd816_3841)
        ^ s.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 29;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 32;
    (h & 0xff_ffff) as f64 / 16_777_215.0
}

/// Smooth value noise in 0..1.
pub fn noise2(x: f64, y: f64, seed: u64) -> f64 {
    let (i, j) = (x.floor(), y.floor());
    let s = |t: f64| t * t * (3.0 - 2.0 * t);
    let (u, v) = (s(x - i), s(y - j));
    let h = |a: i64, b: i64| hash(i as i64 + a, j as i64 + b, seed);
    let m = |a: f64, b: f64, t: f64| a + (b - a) * t;
    m(m(h(0, 0), h(1, 0), u), m(h(0, 1), h(1, 1), u), v)
}

/// Value noise round a circle (so it wraps) and along a length; about -0.5..0.5.
pub fn ring_noise(angle: f64, along: f64, cells: f64, seed: u64) -> f64 {
    let (c, s) = (angle.cos() * cells, angle.sin() * cells);
    0.6 * (noise2(c + along, s - along * 0.7, seed) - 0.5)
        + 0.4 * (noise2(c * 2.1 + 3.0 + along * 2.0, s * 2.1, seed ^ 7) - 0.5)
}

/// Mesh builder.
#[derive(Debug, Default)]
pub struct Mb {
    pub m: PieceMesh,
}

impl Mb {
    pub fn v(&mut self, p: DVec3, n: DVec3, uv: DVec2, edge: f64) -> u32 {
        self.m.vertices.push(PieceVertex {
            pos: p.as_vec3().to_array(),
            normal: n.normalize_or(DVec3::Y).as_vec3().to_array(),
            uv: uv.as_vec2().to_array(),
            edge: edge as f32,
        });
        (self.m.vertices.len() - 1) as u32
    }
    /// Triangle turned to face along its vertex normals.
    pub fn tri(&mut self, t: [u32; 3]) {
        let v = t.map(|i| self.m.vertices[i as usize]);
        let p = v.map(|v| DVec3::from(v.pos.map(f64::from)));
        let n = v
            .iter()
            .fold(DVec3::ZERO, |s, v| s + DVec3::from(v.normal.map(f64::from)));
        let c = (p[1] - p[0]).cross(p[2] - p[0]);
        if c.length_squared() < 1e-20 {
            return;
        }
        self.m.indices.extend(if c.dot(n) >= 0.0 {
            t
        } else {
            [t[0], t[2], t[1]]
        });
    }
    pub fn quad(&mut self, q: [u32; 4]) {
        self.tri([q[0], q[1], q[2]]);
        self.tri([q[0], q[2], q[3]]);
    }
    pub fn add(&mut self, other: &PieceMesh) {
        join(&mut self.m, other);
    }
}

/// Normals of a grid, smooth, from its neighbours.
fn grid_normals(p: &[Vec<DVec3>], wrap: bool) -> Vec<Vec<DVec3>> {
    let (nr, nc) = (p.len(), p[0].len());
    (0..nr)
        .map(|i| {
            (0..nc)
                .map(|j| {
                    let (i0, i1) = (i.saturating_sub(1), (i + 1).min(nr - 1));
                    let (j0, j1) = if wrap {
                        ((j + nc - 1) % nc, (j + 1) % nc)
                    } else {
                        (j.saturating_sub(1), (j + 1).min(nc - 1))
                    };
                    (p[i1][j] - p[i0][j])
                        .cross(p[i][j1] - p[i][j0])
                        .normalize_or(DVec3::Y)
                })
                .collect()
        })
        .collect()
}

/// A sheet with thickness: `p` is the middle surface, rows by columns, open at its edges. The
/// two faces lie `thick / 2` either side, and the four edges are closed.
pub fn slab(p: &[Vec<DVec3>], thick: f64) -> PieceMesh {
    let mut b = Mb::default();
    let (nr, nc) = (p.len(), p.first().map_or(0, Vec::len));
    if nr < 2 || nc < 2 {
        return b.m;
    }
    let n = grid_normals(p, false);
    let mut run_r = vec![0.0; nr];
    for i in 1..nr {
        run_r[i] = run_r[i - 1] + p[i][0].distance(p[i - 1][0]);
    }
    let mut run_c = vec![0.0; nc];
    for j in 1..nc {
        run_c[j] = run_c[j - 1] + p[0][j].distance(p[0][j - 1]);
    }
    let mut ids = [vec![vec![0u32; nc]; nr], vec![vec![0u32; nc]; nr]];
    for (side, s) in [(0usize, 1.0), (1, -1.0)] {
        for i in 0..nr {
            for j in 0..nc {
                let edge = if i == 0 || j == 0 || i == nr - 1 || j == nc - 1 {
                    0.6
                } else {
                    0.0
                };
                ids[side][i][j] = b.v(
                    p[i][j] + n[i][j] * (s * thick * 0.5),
                    n[i][j] * s,
                    v2(run_c[j], run_r[i]),
                    edge,
                );
            }
        }
        for i in 0..nr - 1 {
            for j in 0..nc - 1 {
                let k = &ids[side];
                b.quad([k[i][j], k[i][j + 1], k[i + 1][j + 1], k[i + 1][j]]);
            }
        }
    }
    // the edges, one border at a time
    let border: Vec<(usize, usize)> = (0..nc)
        .map(|j| (0, j))
        .chain((1..nr).map(|i| (i, nc - 1)))
        .chain((0..nc - 1).rev().map(|j| (nr - 1, j)))
        .chain((1..nr - 1).rev().map(|i| (i, 0)))
        .collect();
    let mid = p.iter().flatten().fold(DVec3::ZERO, |a, q| a + *q) / (nr * nc) as f64;
    for w in 0..border.len() {
        let (a, c) = (border[w], border[(w + 1) % border.len()]);
        let (pa, pc) = (p[a.0][a.1], p[c.0][c.1]);
        let along = (pc - pa).normalize_or(DVec3::X);
        let mut out = along.cross(n[a.0][a.1]).normalize_or(DVec3::X);
        if out.dot(pa - mid) < 0.0 {
            out = -out;
        }
        let q: Vec<u32> = [(a, 0), (c, 0), (c, 1), (a, 1)]
            .iter()
            .map(|&((i, j), side)| {
                let s = if side == 0 { 0.5 } else { -0.5 };
                b.v(p[i][j] + n[i][j] * (s * thick), out, v2(0.0, 0.0), 1.0)
            })
            .collect();
        b.quad([q[0], q[1], q[2], q[3]]);
    }
    b.m
}

/// A log along +X from 0 to `len`: tapers from `r0` to `r1`, bows by `bow` and has lumps,
/// branch stubs and a little twist. Its ends are cut square with an axe-rough face.
pub fn log(len: f64, r0: f64, r1: f64, bow: f64, seed: u64) -> PieceMesh {
    let mut r = Rng::new(seed);
    let sides = 14;
    let rows = ((len / 0.12).ceil() as usize).clamp(6, 80);
    let bow_dir = r.next() * TAU;
    let (by, bz) = (bow_dir.sin() * bow, bow_dir.cos() * bow);
    let wob = r.span(0.004, 0.012);
    let knots: Vec<(f64, f64, f64)> = (0..(len * 0.8) as usize)
        .map(|_| (r.span(0.05, 0.95) * len, r.next() * TAU, r.span(0.08, 0.25)))
        .collect();
    let s0 = r.seed();
    let ring = |t: f64| -> Vec<DVec3> {
        let x = t * len;
        let rad = r0 + (r1 - r0) * t;
        let c = v3(
            x,
            by * (PI * t).sin() + wob * (noise2(x * 0.6, 1.0, s0) - 0.5) * 2.0,
            bz * (PI * t).sin() + wob * (noise2(x * 0.6, 5.0, s0) - 0.5) * 2.0,
        );
        (0..sides)
            .map(|k| {
                let a = TAU * k as f64 / sides as f64;
                let mut rr = rad * (1.0 + 0.07 * ring_noise(a, x * 0.8, 1.2, s0));
                for &(kx, ka, ks) in &knots {
                    let d = (x - kx).abs() / (rad * 0.8);
                    let da = ((a - ka + PI).rem_euclid(TAU) - PI).abs();
                    if d < 1.0 && da < 0.6 {
                        rr += rad * ks * (1.0 - d) * (1.0 - da / 0.6);
                    }
                }
                c + v3(0.0, a.sin() * rr, a.cos() * rr)
            })
            .collect()
    };
    let grid: Vec<Vec<DVec3>> = (0..=rows).map(|i| ring(i as f64 / rows as f64)).collect();
    let mut m = skin(&grid, true);
    let (a, z) = (&grid[0], &grid[rows]);
    join(&mut m, &lid(a, -DVec3::X));
    join(&mut m, &lid(z, DVec3::X));
    outward(&mut m);
    m
}

/// A field stone about `size` across: a lumpy, rounded block.
pub fn stone(size: DVec3, round: f64, seed: u64) -> PieceMesh {
    let mut r = Rng::new(seed);
    let s0 = r.seed();
    let (lat, lon) = (9usize, 16usize);
    let h = size * 0.5;
    let e = 2.0 / (1.0 + 3.0 * (1.0 - round.clamp(0.0, 1.0))); // squarer when less round
    let sp = |c: f64| c.signum() * c.abs().powf(e);
    let rows: Vec<Vec<DVec3>> = (1..lat)
        .map(|i| {
            let t = -PI / 2.0 + PI * i as f64 / lat as f64;
            (0..lon)
                .map(|k| {
                    let a = TAU * k as f64 / lon as f64;
                    let d = v3(
                        sp(t.cos()) * sp(a.cos()),
                        sp(t.sin()),
                        sp(t.cos()) * sp(a.sin()),
                    );
                    let n = 1.0
                        + 0.16 * ring_noise(a, t * 1.3, 1.0, s0)
                        + 0.05 * ring_noise(a * 3.0, t * 4.0, 1.0, s0 ^ 3);
                    d * h * n
                })
                .collect()
        })
        .collect();
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::Y));
    join(&mut m, &lid(&rows[rows.len() - 1], DVec3::Y));
    outward(&mut m);
    m
}

/// A board from `lo` to `hi` (an axis-aligned box) whose faces are a little warped and whose edges
/// are worn, like hand-split or hand-planed wood.
pub fn board(lo: DVec3, hi: DVec3, warp: f64, seed: u64) -> PieceMesh {
    let size = hi - lo;
    // the longest side runs along the grain
    let long = if size.x >= size.y && size.x >= size.z {
        0
    } else if size.z >= size.y {
        2
    } else {
        1
    };
    let n = ((size[long] / 0.25).ceil() as usize).clamp(1, 24);
    let mut r = Rng::new(seed);
    let s0 = r.seed();
    let tw = r.pm(warp);
    let cup = r.pm(warp * 0.5);
    let mut b = Mb::default();
    let bev = (size.min_element() * 0.25).min(0.008);
    // section corners in the two short axes
    let (u, w) = match long {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let sec = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
    let mut rings: Vec<Vec<DVec3>> = Vec::new();
    for i in 0..=n {
        let t = i as f64 / n as f64;
        let ring: Vec<DVec3> = sec
            .iter()
            .flat_map(|&(a, c)| {
                // two points per corner so the worn edge catches the light
                [(a, c, 0), (a, c, 1)].map(|(a, c, k)| {
                    let mut p = lo;
                    p[long] += t * size[long];
                    let du = if k == 0 { 0.0 } else { bev };
                    let dw = if k == 0 { bev } else { 0.0 };
                    let (sa, sc) = (
                        if a > 0.5 { -1.0 } else { 1.0 },
                        if c > 0.5 { -1.0 } else { 1.0 },
                    );
                    p[u] += a * size[u] + sa * du;
                    p[w] += c * size[w] + sc * dw;
                    // twist along the length, cup across, waviness
                    let bend = tw * (t - 0.5) * (a - 0.5) + cup * (a - 0.5) * (a - 0.5) * 4.0;
                    p[w] +=
                        bend + warp * 0.4 * (noise2(t * size[long] * 1.3, a * 3.0 + c, s0) - 0.5);
                    p
                })
            })
            .collect();
        rings.push(ring);
    }
    let mut m = skin(&rings, true);
    let (a, z) = (&rings[0], &rings[n]);
    let mut ax = DVec3::ZERO;
    ax[long] = 1.0;
    join(&mut m, &lid(a, -ax));
    join(&mut m, &lid(z, ax));
    outward(&mut m);
    b.add(&m);
    b.m
}

/// Winds every triangle of `m` to face the way its corners' normals point, so a skin and lids
/// made apart agree and the mesh is a closed solid whose volume counts positive.
pub fn outward(m: &mut PieceMesh) {
    use std::collections::HashMap;
    let key = |m: &PieceMesh, i: u32| {
        m.vertices[i as usize]
            .pos
            .map(|v| (f64::from(v) * 1e5).round() as i64)
    };
    let tris = m.indices.len() / 3;
    // the triangles on each edge, with the way each runs along it
    let mut edges: HashMap<([i64; 3], [i64; 3]), Vec<(usize, bool)>> = HashMap::new();
    for t in 0..tris {
        for k in 0..3 {
            let (a, b) = (
                key(m, m.indices[3 * t + k]),
                key(m, m.indices[3 * t + (k + 1) % 3]),
            );
            if a == b {
                continue;
            }
            let (e, fwd) = if a < b {
                ((a, b), true)
            } else {
                ((b, a), false)
            };
            edges.entry(e).or_default().push((t, fwd));
        }
    }
    let mut next: Vec<Vec<(usize, bool)>> = vec![Vec::new(); tris];
    for list in edges.values() {
        if let [(t, f), (u, g)] = list[..] {
            // neighbours agree when they run the shared edge opposite ways
            next[t].push((u, f == g));
            next[u].push((t, f == g));
        }
    }
    let mut flip: Vec<Option<bool>> = vec![None; tris];
    for start in 0..tris {
        if flip[start].is_some() {
            continue;
        }
        flip[start] = Some(false);
        let mut todo = vec![start];
        while let Some(t) = todo.pop() {
            let ft = flip[t].unwrap_or(false);
            for &(u, clash) in &next[t] {
                if flip[u].is_none() {
                    flip[u] = Some(ft ^ clash);
                    todo.push(u);
                }
            }
        }
    }
    for (t, f) in flip.iter().enumerate() {
        if *f == Some(true) {
            m.indices.swap(3 * t + 1, 3 * t + 2);
        }
    }
    let p = |m: &PieceMesh, i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
    let volume: f64 = m
        .indices
        .chunks_exact(3)
        .map(|t| p(m, t[0]).dot(p(m, t[1]).cross(p(m, t[2]))))
        .sum();
    if volume < 0.0 {
        for t in m.indices.chunks_exact_mut(3) {
            t.swap(1, 2);
        }
    }
    // and the normals the way the faces now point
    let mut face = vec![DVec3::ZERO; m.vertices.len()];
    for t in m.indices.chunks_exact(3) {
        let n = (p(m, t[1]) - p(m, t[0])).cross(p(m, t[2]) - p(m, t[0]));
        for &i in t {
            face[i as usize] += n;
        }
    }
    for (v, f) in m.vertices.iter_mut().zip(face) {
        let n = DVec3::from(v.normal.map(f64::from));
        if n.dot(f) < 0.0 {
            v.normal = v.normal.map(|c| -c);
        }
    }
}

/// A rope or cord along a path.
pub fn cord(path: &[DVec3], radius: f64) -> PieceMesh {
    crate::building_trim::tube(path, radius, 6)
}

/// Points of a rope hanging from `a` to `b` with `sag` metres of dip in the middle.
pub fn hang(a: DVec3, b: DVec3, sag: f64, n: usize) -> Vec<DVec3> {
    (0..=n)
        .map(|i| {
            let t = i as f64 / n as f64;
            a.lerp(b, t) - DVec3::Y * (sag * 4.0 * t * (1.0 - t))
        })
        .collect()
}

/// A lumpy round cushion or bolster: a flattened, rounded box with soft seams.
pub fn cushion(size: DVec3, seed: u64) -> PieceMesh {
    let mut r = Rng::new(seed);
    let s0 = r.seed();
    let (lat, lon) = (8usize, 20usize);
    let h = size * 0.5;
    let rows: Vec<Vec<DVec3>> = (1..lat)
        .map(|i| {
            let t = -PI / 2.0 + PI * i as f64 / lat as f64;
            (0..lon)
                .map(|k| {
                    let a = TAU * k as f64 / lon as f64;
                    let sq = |c: f64, e: f64| c.signum() * c.abs().powf(e);
                    let d = v3(
                        sq(t.cos(), 0.25) * sq(a.cos(), 0.3),
                        sq(t.sin(), 0.7),
                        sq(t.cos(), 0.25) * sq(a.sin(), 0.3),
                    );
                    d * h * (1.0 + 0.04 * ring_noise(a, t, 1.0, s0))
                })
                .collect()
        })
        .collect();
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::Y));
    join(&mut m, &lid(&rows[rows.len() - 1], DVec3::Y));
    outward(&mut m);
    m
}

/// The tint that marks a [`rug`] as a knotted carpet for the renderer to weave: `design` counts
/// Matsynth's carpet designs in order (0 Persian medallion, 1 Persian blossoms, 2 Turkish stars,
/// 3 Turkish prayer niche) and `colourway` picks one of three dyeings. A renderer that knows
/// nothing of carpets sees a tint of 100 or more and may draw plain cloth.
pub fn carpet_tint(design: u8, colourway: u64) -> f32 {
    100.0 + f32::from(design.min(3)) + 4.0 * (colourway % 3) as f32
}

/// A rug lying on uneven ground: a thin sheet that follows `ground` with its corners turned up a
/// little and soft ripples. `w` across X, `d` across Z, centred at `at`.
pub fn rug(
    at: DVec3,
    w: f64,
    d: f64,
    yaw: f64,
    ground: &dyn Fn(f64, f64) -> f64,
    seed: u64,
) -> PieceMesh {
    let mut r = Rng::new(seed);
    let s0 = r.seed();
    let (nx, nz) = (
        ((w / 0.12) as usize).clamp(4, 40),
        ((d / 0.12) as usize).clamp(4, 40),
    );
    let (c, s) = (yaw.cos(), yaw.sin());
    let rows: Vec<Vec<DVec3>> = (0..=nz)
        .map(|i| {
            (0..=nx)
                .map(|j| {
                    let (u, v) = (j as f64 / nx as f64 - 0.5, i as f64 / nz as f64 - 0.5);
                    let (lx, lz) = (u * w, v * d);
                    let (x, z) = (at.x + lx * c + lz * s, at.z - lx * s + lz * c);
                    let ripple = 0.012 * (noise2(lx * 1.5, lz * 1.5, s0) - 0.5);
                    let corner = 0.02 * (u.abs() * 2.0).powi(6) * (v.abs() * 2.0).powi(6);
                    v3(x, ground(x, z) + 0.006 + ripple.max(-0.004) + corner, z)
                })
                .collect()
        })
        .collect();
    slab(&rows, 0.008)
}

/// Turned or wheel-thrown vessel about Y with its foot at the origin: `profile` is
/// (radius, height) going up the outside; the wall is `wall` thick and open at the top.
pub fn vessel(profile: &[DVec2], wall: f64, sides: usize) -> PieceMesh {
    let mut outer: Vec<DVec2> = profile.to_vec();
    let inner: Vec<DVec2> = profile
        .iter()
        .rev()
        .map(|p| v2((p.x - wall).max(0.0), p.y.max(wall)))
        .collect();
    outer.extend(inner);
    let rows: Vec<Vec<DVec3>> = outer
        .iter()
        .map(|p| {
            (0..sides)
                .map(|k| {
                    let a = TAU * k as f64 / sides as f64;
                    v3(a.cos() * p.x, p.y, -a.sin() * p.x)
                })
                .collect()
        })
        .collect();
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::Y));
    join(&mut m, &lid(&rows[rows.len() - 1], DVec3::Y));
    outward(&mut m);
    m
}

/// A pole from `a` to `b`, a little crooked, `r` thick.
pub fn pole(a: DVec3, b: DVec3, r: f64, seed: u64) -> PieceMesh {
    let mut g = Rng::new(seed);
    let n = 8;
    let side = (b - a).any_orthonormal_vector();
    let side2 = (b - a).normalize_or(DVec3::Y).cross(side);
    let (k1, k2) = (g.pm(0.012), g.pm(0.012));
    let path: Vec<DVec3> = (0..=n)
        .map(|i| {
            let t = i as f64 / n as f64;
            let s = (PI * t).sin();
            a.lerp(b, t) + side * (k1 * s) + side2 * (k2 * (2.0 * PI * t).sin())
        })
        .collect();
    crate::building_trim::tube(&path, r, 9)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn closed(m: &PieceMesh) -> bool {
        // every edge used an even number of times by position: closed enough to be solid
        use std::collections::HashMap;
        let key = |i: u32| {
            let p = m.vertices[i as usize].pos;
            [p[0], p[1], p[2]].map(|c| (c * 1e4).round() as i64)
        };
        let mut e: HashMap<([i64; 3], [i64; 3]), i32> = HashMap::new();
        for t in m.indices.chunks(3) {
            for k in 0..3 {
                let (a, b) = (key(t[k]), key(t[(k + 1) % 3]));
                if a == b {
                    continue;
                }
                *e.entry(if a < b { (a, b) } else { (b, a) }).or_default() += 1;
            }
        }
        e.values().all(|c| c % 2 == 0)
    }

    #[test]
    fn kit_shapes_are_closed_and_rough() {
        let l = log(4.0, 0.15, 0.12, 0.05, 3);
        assert!(closed(&l));
        let ys: Vec<f32> = l.vertices.iter().map(|v| v.pos[1]).collect();
        assert!(ys.iter().cloned().fold(f32::MIN, f32::max) > 0.12);
        assert!(closed(&stone(v3(0.4, 0.25, 0.3), 0.4, 9)));
        assert!(closed(&board(DVec3::ZERO, v3(2.0, 0.03, 0.2), 0.01, 4)));
        assert!(closed(&cushion(v3(0.6, 0.18, 0.5), 2)));
        let s = slab(
            &[
                vec![v3(0.0, 0.0, 0.0), v3(1.0, 0.1, 0.0)],
                vec![v3(0.0, 0.0, 1.0), v3(1.0, 0.0, 1.0)],
            ],
            0.01,
        );
        assert!(closed(&s));
        assert!(
            !vessel(&[v2(0.05, 0.0), v2(0.1, 0.1), v2(0.04, 0.2)], 0.006, 16)
                .indices
                .is_empty()
        );
    }
}
