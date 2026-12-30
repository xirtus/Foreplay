// SPDX-License-Identifier: MPL-2.0
//! Stone figures on the buildings of New York (`foreplay-polyamour::nyc_figures`).
//!
//! Licensed under `MPL-2.0`.
//!
//! None of these copies the real sculpture. The robed women are our own people from
//! `foreplay-people`, posed and dressed in the gown of [`crate::nyc_liberty_figure`], with hair
//! grown over the skull. The lion and other animals are modelled as a smooth union of simple solids
//! and turned into a surface by [`surface`].

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh, PieceVertex};
use crate::nyc_liberty_figure::{Figure, FigureSpec, robed_figure};
use crate::nyc_masonry::v3;
use bevy_math::{DMat3, DVec3};
use foreplay_people::{PoseSpec, Side, motion::curl_hand};
use rayon::prelude::*;

/// Smallest of two distances with a fillet of about `k`.
#[inline]
pub fn blend(a: f64, b: f64, k: f64) -> f64 {
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b + (a - b) * h - k * h * (1.0 - h)
}
/// Distance to an ellipsoid with the half axes `r`, near enough for a surface.
#[inline]
pub fn egg(p: DVec3, c: DVec3, r: DVec3) -> f64 {
    let q = p - c;
    let inv = r.recip();
    let q1 = q * inv;
    let q2 = q1 * inv;
    let (a, b) = (q1.length(), q2.length());
    if b < 1e-9 { -r.min_element() } else { a * (a - 1.0) / b }
}
/// Distance to a rod that swells from `r0` to `r1`.
#[inline]
pub fn limb(p: DVec3, a: DVec3, b: DVec3, r0: f64, r1: f64) -> f64 {
    let d = b - a;
    let t = ((p - a).dot(d) / d.length_squared()).clamp(0.0, 1.0);
    p.distance(a + d * t) - (r0 + (r1 - r0) * t)
}

/// Twelve cube edges matching `(a, a | bit)` with `a < b` in corner index order `0..8`.
const CUBE_EDGES: [(usize, usize); 12] = [
    (0, 1), (0, 2), (0, 4),
    (1, 3), (1, 5),
    (2, 3), (2, 6),
    (3, 7),
    (4, 5), (4, 6),
    (5, 7),
    (6, 7),
];

/// Extracts one cell plane `k` (`0..n.z - 1`) of surface-nets vertices from adjacent sample
/// planes `d0` (`k`) and `d1` (`k + 1`). Matches the exact vertex order and math of the original
/// full-grid loop with zero per-cell heap allocations.
fn extract_plane(
    f: &dyn Fn(DVec3) -> f64,
    lo: DVec3,
    cell: f64,
    nx: usize,
    ny: usize,
    k: usize,
    d0: &[f64],
    d1: &[f64],
    pts: &mut [u32],
    verts: &mut Vec<PieceVertex>,
    base_vertex: u32,
) {
    let nx1 = nx - 1;
    let ny1 = ny - 1;
    let z0 = lo.z + k as f64 * cell;
    let z1 = lo.z + (k + 1) as f64 * cell;
    let e = cell * 0.5;
    for j in 0..ny1 {
        let row0 = j * nx;
        let row1 = row0 + nx;
        let prow = j * nx1;
        let mut c0 = d0[row0];
        let mut c2 = d0[row1];
        let mut c4 = d1[row0];
        let mut c6 = d1[row1];
        let mut prev_mask = u8::from(c0 >= 0.0)
            | (u8::from(c2 >= 0.0) << 2)
            | (u8::from(c4 >= 0.0) << 4)
            | (u8::from(c6 >= 0.0) << 6);
        for i in 0..nx1 {
            let c1 = d0[row0 + i + 1];
            let c3 = d0[row1 + i + 1];
            let c5 = d1[row0 + i + 1];
            let c7 = d1[row1 + i + 1];
            let next_mask = u8::from(c1 >= 0.0)
                | (u8::from(c3 >= 0.0) << 2)
                | (u8::from(c5 >= 0.0) << 4)
                | (u8::from(c7 >= 0.0) << 6);
            let mask = prev_mask | (next_mask << 1);
            if mask == 0 || mask == 255 {
                pts[prow + i] = u32::MAX;
            } else {
                let x0 = lo.x + i as f64 * cell;
                let x1 = lo.x + (i + 1) as f64 * cell;
                let y0 = lo.y + j as f64 * cell;
                let y1 = lo.y + (j + 1) as f64 * cell;
                let pos = [
                    v3(x0, y0, z0), v3(x1, y0, z0), v3(x0, y1, z0), v3(x1, y1, z0),
                    v3(x0, y0, z1), v3(x1, y0, z1), v3(x0, y1, z1), v3(x1, y1, z1),
                ];
                let val = [c0, c1, c2, c3, c4, c5, c6, c7];
                let (mut p, mut w) = (DVec3::ZERO, 0.0);
                for (a, b) in CUBE_EDGES {
                    if ((mask >> a) & 1) != ((mask >> b) & 1) {
                        p += pos[a].lerp(pos[b], val[a] / (val[a] - val[b]));
                        w += 1.0;
                    }
                }
                let p = p / w;
                let g = v3(
                    f(p + DVec3::X * e) - f(p - DVec3::X * e),
                    f(p + DVec3::Y * e) - f(p - DVec3::Y * e),
                    f(p + DVec3::Z * e) - f(p - DVec3::Z * e),
                );
                pts[prow + i] = base_vertex + verts.len() as u32;
                verts.push(PieceVertex {
                    pos: p.as_vec3().to_array(),
                    normal: g.normalize_or(DVec3::Y).as_vec3().to_array(),
                    uv: [p.x as f32, p.y as f32],
                    edge: 0.2,
                });
            }
            c0 = c1;
            c2 = c3;
            c4 = c5;
            c6 = c7;
            prev_mask = next_mask;
        }
    }
}

/// Emits all surface-nets quads for vertex plane `k` (`1..n.z - 1`) using adjacent sample planes
/// `d0` (`k`), `d1` (`k + 1`) and cell-vertex ID planes `prev_pts` (`k - 1`), `cur_pts` (`k`).
#[inline]
fn emit_plane(
    nx: usize,
    ny: usize,
    d0: &[f64],
    d1: &[f64],
    prev_pts: &[u32],
    cur_pts: &[u32],
    indices: &mut Vec<u32>,
) {
    let nx1 = nx - 1;
    let ny1 = ny - 1;
    let mut push_quad = |neg: bool, q: [u32; 4]| {
        if q[0] == u32::MAX || q[1] == u32::MAX || q[2] == u32::MAX || q[3] == u32::MAX {
            return;
        }
        let q = if neg { q } else { [q[3], q[2], q[1], q[0]] };
        indices.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
    };
    for j in 1..ny1 {
        let drow = j * nx;
        let drow_y = drow + nx;
        let prow = j * nx1;
        let prow_m = prow - nx1;
        for i in 1..nx1 {
            let a = d0[drow + i];
            let an = a < 0.0;
            if an != (d0[drow + i + 1] < 0.0) {
                push_quad(an, [prev_pts[prow_m + i], prev_pts[prow + i], cur_pts[prow + i], cur_pts[prow_m + i]]);
            }
            if an != (d0[drow_y + i] < 0.0) {
                push_quad(an, [prev_pts[prow + i - 1], cur_pts[prow + i - 1], cur_pts[prow + i], prev_pts[prow + i]]);
            }
            if an != (d1[drow + i] < 0.0) {
                push_quad(an, [cur_pts[prow_m + i - 1], cur_pts[prow_m + i], cur_pts[prow + i], cur_pts[prow + i - 1]]);
            }
        }
    }
}

/// Surface where `f` is zero inside the box, with cells of about `cell` (surface nets).
/// Streams two sample planes and two cell-vertex planes in L2-resident memory with zero
/// `HashMap` or per-cell heap allocations.
pub fn surface(f: &dyn Fn(DVec3) -> f64, lo: DVec3, hi: DVec3, cell: f64) -> PieceMesh {
    let n = ((hi - lo) / cell).ceil().as_uvec3() + 2;
    let (nx, ny, nz) = (n.x as usize, n.y as usize, n.z as usize);
    if nx < 2 || ny < 2 || nz < 2 {
        return PieceMesh::default();
    }
    let plane_d = nx * ny;
    let plane_p = (nx - 1) * (ny - 1);
    let mut d0 = vec![0.0_f64; plane_d];
    let mut d1 = vec![0.0_f64; plane_d];
    let mut prev_pts = vec![u32::MAX; plane_p];
    let mut cur_pts = vec![u32::MAX; plane_p];
    let sample_plane = |k: usize, dst: &mut [f64]| {
        let z = lo.z + k as f64 * cell;
        for j in 0..ny {
            let y = lo.y + j as f64 * cell;
            let row = &mut dst[j * nx..(j + 1) * nx];
            for (i, slot) in row.iter_mut().enumerate() {
                *slot = f(v3(lo.x + i as f64 * cell, y, z));
            }
        }
    };
    let mut m = PieceMesh::default();
    sample_plane(0, &mut d0);
    sample_plane(1, &mut d1);
    extract_plane(f, lo, cell, nx, ny, 0, &d0, &d1, &mut prev_pts, &mut m.vertices, 0);
    for k in 1..nz - 1 {
        std::mem::swap(&mut d0, &mut d1);
        sample_plane(k + 1, &mut d1);
        extract_plane(f, lo, cell, nx, ny, k, &d0, &d1, &mut cur_pts, &mut m.vertices, 0);
        emit_plane(nx, ny, &d0, &d1, &prev_pts, &cur_pts, &mut m.indices);
        std::mem::swap(&mut prev_pts, &mut cur_pts);
    }
    m
}

/// Parallel version of [`surface`] for `Sync` fields. Produces bit-exact identical geometry
/// and vertex/index ordering to [`surface`] across Rayon worker threads.
pub fn surface_par(f: &(dyn Fn(DVec3) -> f64 + Sync), lo: DVec3, hi: DVec3, cell: f64) -> PieceMesh {
    let n = ((hi - lo) / cell).ceil().as_uvec3() + 2;
    let (nx, ny, nz) = (n.x as usize, n.y as usize, n.z as usize);
    if nx < 2 || ny < 2 || nz < 2 {
        return PieceMesh::default();
    }
    let plane_d = nx * ny;
    if plane_d * nz < 32_768 {
        return surface(f, lo, hi, cell);
    }
    let plane_p = (nx - 1) * (ny - 1);
    let mut d = vec![0.0_f64; plane_d * nz];
    d.par_chunks_mut(plane_d).enumerate().for_each(|(k, dst)| {
        let z = lo.z + k as f64 * cell;
        for j in 0..ny {
            let y = lo.y + j as f64 * cell;
            let row = &mut dst[j * nx..(j + 1) * nx];
            for (i, slot) in row.iter_mut().enumerate() {
                *slot = f(v3(lo.x + i as f64 * cell, y, z));
            }
        }
    });
    let mut slices: Vec<(Vec<u32>, Vec<PieceVertex>)> = (0..nz - 1)
        .into_par_iter()
        .map(|k| {
            let d0 = &d[k * plane_d..(k + 1) * plane_d];
            let d1 = &d[(k + 1) * plane_d..(k + 2) * plane_d];
            let mut pts = vec![u32::MAX; plane_p];
            let mut verts = Vec::new();
            extract_plane(f, lo, cell, nx, ny, k, d0, d1, &mut pts, &mut verts, 0);
            (pts, verts)
        })
        .collect();
    let mut offsets = Vec::with_capacity(slices.len());
    let mut total_verts = 0usize;
    for (_, verts) in &slices {
        offsets.push(total_verts as u32);
        total_verts += verts.len();
    }
    let mut vertices = Vec::with_capacity(total_verts);
    for (_, mut verts) in slices.iter_mut().map(|(p, v)| (p, std::mem::take(v))) {
        vertices.append(&mut verts);
    }
    let pts_slices: Vec<&[u32]> = slices.iter().map(|(p, _)| p.as_slice()).collect();
    let idx_slices: Vec<Vec<u32>> = (1..nz - 1)
        .into_par_iter()
        .map(|k| {
            let d0 = &d[k * plane_d..(k + 1) * plane_d];
            let d1 = &d[(k + 1) * plane_d..(k + 2) * plane_d];
            let prev_off = offsets[k - 1];
            let cur_off = offsets[k];
            let prev = pts_slices[k - 1];
            let cur = pts_slices[k];
            let nx1 = nx - 1;
            let ny1 = ny - 1;
            let mut out = Vec::new();
            let mut push_quad = |neg: bool, q: [u32; 4]| {
                if q[0] == u32::MAX || q[1] == u32::MAX || q[2] == u32::MAX || q[3] == u32::MAX {
                    return;
                }
                let q = if neg { q } else { [q[3], q[2], q[1], q[0]] };
                out.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
            };
            let add = |id: u32, off: u32| if id == u32::MAX { u32::MAX } else { id + off };
            for j in 1..ny1 {
                let drow = j * nx;
                let drow_y = drow + nx;
                let prow = j * nx1;
                let prow_m = prow - nx1;
                for i in 1..nx1 {
                    let a = d0[drow + i];
                    let an = a < 0.0;
                    if an != (d0[drow + i + 1] < 0.0) {
                        push_quad(an, [
                            add(prev[prow_m + i], prev_off),
                            add(prev[prow + i], prev_off),
                            add(cur[prow + i], cur_off),
                            add(cur[prow_m + i], cur_off),
                        ]);
                    }
                    if an != (d0[drow_y + i] < 0.0) {
                        push_quad(an, [
                            add(prev[prow + i - 1], prev_off),
                            add(cur[prow + i - 1], cur_off),
                            add(cur[prow + i], cur_off),
                            add(prev[prow + i], prev_off),
                        ]);
                    }
                    if an != (d1[drow + i] < 0.0) {
                        push_quad(an, [
                            add(cur[prow_m + i - 1], cur_off),
                            add(cur[prow_m + i], cur_off),
                            add(cur[prow + i], cur_off),
                            add(cur[prow + i - 1], cur_off),
                        ]);
                    }
                }
            }
            out
        })
        .collect();
    let total_indices: usize = idx_slices.iter().map(Vec::len).sum();
    let mut indices = Vec::with_capacity(total_indices);
    for mut part in idx_slices {
        indices.append(&mut part);
    }
    PieceMesh { vertices, indices }
}

/// How a robed figure stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stance {
    /// A book held at the breast, the other arm down.
    Reading,
    /// One arm raised to the shoulder.
    Thinking,
    /// Hands together in front.
    Quiet,
    /// One arm held out.
    Showing,
}

impl Stance {
    pub const ALL: [Self; 4] = [Self::Reading, Self::Thinking, Self::Quiet, Self::Showing];

    fn pose(self) -> PoseSpec {
        let (x, y, z) = ([1.0f32, 0.0, 0.0], [0.0f32, 1.0, 0.0], [0.0f32, 0.0, 1.0]);
        let mut p = PoseSpec::rest();
        // upper arm down, forward, forearm in; both sides mirror each other
        let (left, right, turn) = match self {
            Self::Reading => ((76.0, -14.0, 100.0), (78.0, -4.0, 20.0), 14.0),
            Self::Thinking => ((78.0, -10.0, 62.0), (72.0, -30.0, 138.0), -16.0),
            Self::Quiet => ((78.0, -18.0, 72.0), (78.0, -18.0, 78.0), 10.0),
            Self::Showing => ((80.0, -4.0, 24.0), (58.0, -26.0, 66.0), -20.0),
        };
        for (s, (down, forward, inward)) in [(Side::Left, left), (Side::Right, right)] {
            p.rotate_side("humerus", s, z, -down);
            p.rotate_side("humerus", s, x, forward);
            for b in ["ulna", "radius"] {
                p.rotate_side(b, s, y, -inward);
            }
            curl_hand(&mut p, s, 0.35);
        }
        p.rotate("cervical_5", y, turn);
        p.rotate("cervical_5", x, 8.0);
        p.rotate("lumbar_1", z, if turn > 0.0 { 3.0 } else { -3.0 });
        p
    }
}

/// Hair drawn back from the brow into a knot, over the head of a figure.
pub fn hair(f: &Figure) -> PieceMesh {
    let (c, r) = f.head;
    let top = c.y + r;
    let k = (top - f.brow) / 0.26;
    let s = k.max(r * 0.5);
    let mid = v3(c.x, f.brow - 0.02 * s, c.z - 0.10 * f.crown);
    let g = f.crown;
    let shape = move |p: DVec3| {
        let q = p - mid;
        // waves from the parting backwards
        let wave = 0.035 * g * ((q.x.abs() * 5.0 + q.y * 3.0) / g * 2.4 + 1.5 * (q.z / g * 3.0).sin()).sin();
        let cap = egg(p, mid + v3(0.0, 0.16 * g, -0.06 * g), v3(0.98, 1.02, 1.12) * g) - wave;
        let knot = egg(p, mid + v3(0.0, 0.10 * g, -1.22 * g), v3(0.42, 0.40, 0.36) * g) - wave * 0.8;
        // leave the face free
        let face = egg(p, mid + v3(0.0, -0.62 * g, 0.72 * g), v3(0.88, 1.12, 0.95) * g);
        let low = mid.y - 0.62 * g - p.y;
        blend(cap.max(-face).max(low), knot, 0.10 * g)
    };
    surface_par(&shape, mid - v3(1.3, 0.9, 1.9) * g, mid + v3(1.3, 1.5, 1.3) * g, g * 0.075)
}

/// Robed woman in stone, `height` high, standing on `at` and looking along +Z turned by `yaw`.
pub fn robed(m: &mut BuildingModel, at: DVec3, yaw: f64, height: f64, seed: u64, stance: Stance, stuff: Stuff) -> Result<(), String> {
    let f = robed_figure(&FigureSpec { height, seed, plate: height, folds: 1.25 }, &stance.pose())?;
    let mut parts = vec![f.robe.clone(), f.body.clone(), hair(&f)];
    if stance == Stance::Reading {
        // the book in her left hand
        let h = height;
        let b = crate::building_trim::soft_box(v3(-0.055, -0.075, -0.014) * h, v3(0.055, 0.075, 0.014) * h, 0.004 * h);
        let turn = DMat3::from_rotation_y(0.35) * DMat3::from_rotation_x(-0.5);
        let at = v3(f.axis.x, height * 0.70, f.axis.y + 0.125 * h);
        let mut b = b;
        for v in &mut b.vertices {
            v.pos = (at + turn * DVec3::from(v.pos.map(f64::from))).as_vec3().to_array();
            v.normal = (turn * DVec3::from(v.normal.map(f64::from))).as_vec3().to_array();
        }
        parts.push(b);
    }
    for p in parts {
        let id = m.shape(p, stuff);
        m.stand(id, at, yaw);
    }
    Ok(())
}

fn lion_shape(p: DVec3) -> f64 {
    let e = |c: [f64; 3], r: [f64; 3]| egg(p, DVec3::from(c), DVec3::from(r));
    // both sides alike
    let s = v3(p.x.abs(), p.y, p.z);
    let es = |c: [f64; 3], r: [f64; 3]| egg(s, DVec3::from(c), DVec3::from(r));
    let ls = |a: [f64; 3], b: [f64; 3], r0: f64, r1: f64| limb(s, DVec3::from(a), DVec3::from(b), r0, r1);
    // trunk
    let mut d = limb(p, v3(0.0, 0.215, 0.10), v3(0.0, 0.185, -0.30), 0.150, 0.135);
    d = blend(d, e([0.0, 0.25, 0.10], [0.145, 0.17, 0.16]), 0.06);
    // haunch, hind foot
    d = blend(d, es([0.125, 0.155, -0.27], [0.075, 0.150, 0.165]), 0.035);
    d = blend(d, ls([0.175, 0.045, -0.26], [0.180, 0.034, -0.04], 0.045, 0.034), 0.03);
    d = blend(d, es([0.182, 0.034, 0.0], [0.042, 0.034, 0.055]), 0.015);
    // shoulder, foreleg, paw with four toes
    d = blend(d, es([0.120, 0.215, 0.12], [0.065, 0.125, 0.095]), 0.03);
    d = blend(d, ls([0.125, 0.120, 0.13], [0.118, 0.050, 0.25], 0.060, 0.048), 0.03);
    d = blend(d, ls([0.118, 0.050, 0.24], [0.112, 0.044, 0.48], 0.050, 0.040), 0.02);
    for (i, x) in [0.077, 0.100, 0.124, 0.147].into_iter().enumerate() {
        let z = 0.525 + if i == 1 || i == 2 { 0.014 } else { 0.0 };
        d = blend(d, es([x, 0.034, z], [0.0155, 0.033, 0.050]), 0.008);
        d = blend(d, es([x + 0.072, 0.028, 0.035], [0.014, 0.027, 0.032]), 0.007);
    }
    // tail laid round the haunch
    d = blend(d, limb(p, v3(0.0, 0.13, -0.42), v3(0.13, 0.03, -0.46), 0.028, 0.024), 0.02);
    d = blend(d, limb(p, v3(0.13, 0.03, -0.46), v3(0.225, 0.026, -0.30), 0.024, 0.022), 0.02);
    d = blend(d, e([0.232, 0.032, -0.235], [0.030, 0.030, 0.060]), 0.015);
    // mane: a great collar in locks that fall from the parting. Skip `atan2`/5×`sin` whenever
    // the base mane surface is guaranteed farther than `d + k + max|locks|` (`0.012 + 0.020`).
    let mane_base = {
        let a = e([0.0, 0.420, 0.165], [0.158, 0.205, 0.135]);
        let b = e([0.0, 0.285, 0.225], [0.128, 0.165, 0.085]);
        let c = e([0.0, 0.565, 0.215], [0.128, 0.110, 0.090]);
        blend(blend(a, b, 0.05), c, 0.05)
    };
    if mane_base < d + 0.0325 {
        let a = (p.x / 0.10).atan2((p.y - 0.60) / -0.12);
        let run = p.y * 26.0 + p.z * 9.0;
        let bend = 0.55 * (run * 0.9).sin() + 0.3 * (p.x * 40.0 + run * 1.7).sin();
        let locks = 0.0105 * (a * 11.0 + bend * 1.6).sin() + 0.0055 * (a * 23.0 - bend * 2.3 + p.z * 30.0).sin() + 0.004 * (run * 2.2 + a * 5.0).sin();
        d = blend(d, mane_base - locks, 0.012);
    }
    // head (guard the 13 facial ellipsoids behind a generous bounding sphere)
    if (s - v3(0.0, 0.520, 0.335)).length_squared() < 0.22 * 0.22 || (s - v3(0.0, 0.520, 0.335)).length() - 0.16 < d + 0.02 {
        let mut h = e([0.0, 0.535, 0.285], [0.082, 0.088, 0.088]);
        h = blend(h, es([0.046, 0.500, 0.325], [0.038, 0.036, 0.040]), 0.025);
        h = blend(h, e([0.0, 0.533, 0.350], [0.030, 0.030, 0.060]), 0.025);
        h = blend(h, e([0.0, 0.490, 0.372], [0.047, 0.034, 0.042]), 0.018);
        h = blend(h, es([0.021, 0.487, 0.392], [0.024, 0.023, 0.024]), 0.010);
        h = blend(h, e([0.0, 0.447, 0.355], [0.035, 0.024, 0.040]), 0.012);
        h = blend(h, es([0.036, 0.573, 0.340], [0.027, 0.013, 0.022]), 0.012);
        // eyes in their sockets, mouth, nostrils
        h = -blend(-h, es([0.037, 0.547, 0.372], [0.018, 0.011, 0.018]), 0.008);
        h = h.min(es([0.036, 0.546, 0.355], [0.0125, 0.0105, 0.0110]));
        h = -blend(-h, e([0.0, 0.4655, 0.395], [0.046, 0.0045, 0.050]), 0.004);
        h = blend(h, e([0.0, 0.519, 0.407], [0.021, 0.012, 0.012]), 0.006);
        h = -blend(-h, es([0.011, 0.512, 0.418], [0.005, 0.004, 0.006]), 0.003);
        d = blend(d, h, 0.010);
    }
    // ears stand out of the mane
    let ear = es([0.088, 0.632, 0.240], [0.028, 0.032, 0.016]);
    let ear = -blend(-ear, es([0.088, 0.632, 0.256], [0.018, 0.021, 0.010]), 0.006);
    d = blend(d, ear, 0.010);
    // cut level where it lies on its block
    d.max(-p.y)
}

/// Lion lying with its head up, `long` from paws to tail, looking along +Z.
pub fn lion(m: &mut BuildingModel, at: DVec3, yaw: f64, long: f64, first: bool) -> u32 {
    let name = Stuff::Marble;
    // the second lion takes the first one's shape
    if !first {
        if let Some(i) = m.shapes.iter().rposition(|s| s.stuff == name && s.lods.len() == 3 && s.lods[1].min_px == 151.0) {
            return m.stand(i as u32, at, yaw);
        }
    }
    let mesh = |cell: f64| {
        let mut p = surface_par(&lion_shape, v3(-0.29, -0.02, -0.52), v3(0.29, 0.72, 0.61), cell);
        for v in &mut p.vertices {
            v.pos = v.pos.map(|c| c * long as f32);
        }
        p
    };
    let lods = vec![PieceLod { mesh: mesh(0.0052), min_px: 420.0 }, PieceLod { mesh: mesh(0.011), min_px: 151.0 }, PieceLod { mesh: mesh(0.024), min_px: 0.0 }];
    let id = m.shape_lods(lods, name);
    m.stand(id, at, yaw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ball_comes_out_round() {
        let m = surface(&|p| p.length() - 1.0, DVec3::splat(-1.2), DVec3::splat(1.2), 0.1);
        for v in &m.vertices {
            let p = DVec3::from(v.pos.map(f64::from));
            assert!((p.length() - 1.0).abs() < 0.02);
            assert!(DVec3::from(v.normal.map(f64::from)).dot(p) > 0.9);
        }
        // closed and turned the right way out
        let vol: f64 = crate::roman_arch::volume6(&m) / 6.0;
        assert!((vol / 4.18879 - 1.0).abs() < 0.03, "{vol}");
    }

    #[test]
    fn surface_par_matches_surface_bit_for_bit() {
        let lo = v3(-0.29, -0.02, -0.52);
        let hi = v3(0.29, 0.72, 0.61);
        let a = surface(&lion_shape, lo, hi, 0.020);
        let b = surface_par(&lion_shape, lo, hi, 0.020);
        assert_eq!(a.indices, b.indices);
        assert_eq!(a.vertices.len(), b.vertices.len());
        for (va, vb) in a.vertices.iter().zip(&b.vertices) {
            assert_eq!(va.pos.map(f32::to_bits), vb.pos.map(f32::to_bits));
            assert_eq!(va.normal.map(f32::to_bits), vb.normal.map(f32::to_bits));
            assert_eq!(va.uv.map(f32::to_bits), vb.uv.map(f32::to_bits));
        }
    }

    #[test]
    fn lion_lies_on_its_block() {
        let mut m = BuildingModel::default();
        lion(&mut m, DVec3::ZERO, 0.0, 3.4, true);
        lion(&mut m, DVec3::X * 20.0, 0.0, 3.4, false);
        assert_eq!(m.shapes.len(), 1);
        let (lo, hi) = m.bounds().unwrap();
        assert!(lo.y > -0.03 && hi.y > 2.0 && hi.y < 2.6, "{lo} {hi}");
    }

    #[test]
    fn every_stance_builds() {
        for s in Stance::ALL {
            let mut m = BuildingModel::default();
            robed(&mut m, DVec3::ZERO, 0.0, 3.35, 5, s, Stuff::Marble).unwrap();
            let (lo, hi) = m.bounds().unwrap();
            assert!(hi.y > 3.2 && hi.y < 3.8 && lo.y > -0.05, "{s:?} {lo} {hi}");
        }
    }

    #[test]
    #[ignore]
    fn bench_polyamour_surface_hot_paths() {
        use std::hint::black_box;
        use std::time::Instant;

        fn measure(name: &str, rounds: usize, mut f: impl FnMut() -> usize) {
            black_box(f());
            let mut ms = Vec::with_capacity(rounds);
            let mut chk = 0;
            for _ in 0..rounds {
                let t0 = Instant::now();
                chk = f();
                ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            ms.sort_by(|a, b| a.total_cmp(b));
            println!(
                "BENCH {name}: min={:.2} p50={:.2} p99={:.2} ms chk={chk}",
                ms[0],
                ms[ms.len() / 2],
                ms[(ms.len() * 99 / 100).min(ms.len() - 1)]
            );
        }

        // Baseline phase split on lion(0.011) (small grid) and lion(0.0052) (full hero grid)
        let lo = v3(-0.29, -0.02, -0.52);
        let hi = v3(0.29, 0.72, 0.61);
        for (tag, cell) in [("lion_011", 0.011), ("lion_0052", 0.0052)] {
            let n = ((hi - lo) / cell).ceil().as_uvec3() + 2;
            let t0 = Instant::now();
            let mut cnt = 0.0f64;
            for k in 0..n.z {
                for j in 0..n.y {
                    for i in 0..n.x {
                        cnt += lion_shape(lo + v3(f64::from(i), f64::from(j), f64::from(k)) * cell);
                    }
                }
            }
            let eval_ms = t0.elapsed().as_secs_f64() * 1000.0;
            black_box(cnt);
            println!("PHASE {tag} ({}x{}x{} = {} pts): eval_only={eval_ms:.2} ms", n.x, n.y, n.z, n.x * n.y * n.z);
        }

        measure("ball_surface_004", 3, || {
            let m = surface(black_box(&|p: DVec3| p.length() - 1.0), DVec3::splat(-1.2), DVec3::splat(1.2), 0.04);
            m.vertices.len() * 10 + m.indices.len()
        });
        measure("lion_011_surface", 3, || {
            let m = surface(black_box(&lion_shape), lo, hi, 0.011);
            m.vertices.len() * 10 + m.indices.len()
        });
        measure("lion_0052_surface", 3, || {
            let m = surface(black_box(&lion_shape), lo, hi, 0.0052);
            m.vertices.len() * 10 + m.indices.len()
        });
        measure("lion_0052_surface_par", 3, || {
            let m = surface_par(black_box(&lion_shape), lo, hi, 0.0052);
            m.vertices.len() * 10 + m.indices.len()
        });
        measure("lion_full_3lods", 2, || {
            let mut m = BuildingModel::default();
            lion(&mut m, DVec3::ZERO, 0.0, 3.4, true);
            m.shapes[0].lods.iter().map(|l| l.mesh.vertices.len() + l.mesh.indices.len()).sum()
        });
        measure("robed_reading", 3, || {
            let mut m = BuildingModel::default();
            robed(&mut m, DVec3::ZERO, 0.0, 3.35, 5, Stance::Reading, Stuff::Marble).unwrap();
            m.shapes.iter().map(|s| s.lods[0].mesh.vertices.len()).sum()
        });
        measure("giza_ball8_005", 3, || {
            let f = |p: DVec3| p.length() - 1.0;
            let mut tot = 0;
            for k in 0..8 {
                let c = |b: usize| if k >> b & 1 == 0 { [-1.3, 0.1] } else { [0.1, 1.3] };
                let (x, y, z) = (c(0), c(1), c(2));
                if let Some(m) = crate::giza_carve::chunk(&f, DVec3::new(x[0], y[0], z[0]), DVec3::new(x[1], y[1], z[1]), 0.05) {
                    tot += m.vertices.len() + m.indices.len();
                }
            }
            tot
        });
        measure("tomb_casket", 2, || {
            let mut m = BuildingModel::default();
            crate::tomb_goods::casket(&mut m, DVec3::ZERO, 0.0, true);
            m.shapes.iter().map(|s| s.lods[0].mesh.vertices.len() + s.lods[0].mesh.indices.len()).sum()
        });
    }
}
