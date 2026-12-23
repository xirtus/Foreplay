// SPDX-License-Identifier: MPL-2.0
//! Shingles, ridge caps, soffits, fascia, gutters and gable siding on the roofs of a building.

use crate::dress::{WHITE, at, plate, scheme};
use crate::look::Look;
use crate::masonry::Cladding;
use crate::mesh::{HouseMesh, P, Pen};
use bevy_math::{Quat, Vec3};
use foreplay_hometown::model::*;
use foreplay_hometown::parts::Owner;

/// Rafter, deck and underlay above the plane the frame hangs its roof on.
const LIFT: f32 = 0.184 + 0.012 + 0.002;
const SEAT: f32 = 0.05;

pub(crate) fn roofs(b: &Building, m: &mut HouseMesh) {
    let sch = scheme(b);
    for r in b
        .roofs
        .iter()
        .filter(|r| !matches!(r.shape, RoofShape::Flat { .. }))
    {
        let own = Owner {
            storey: b.storeys.len() as u16,
            ..Owner::default()
        };
        let (lo, hi) = bounds(&r.outline);
        let along_x = hi[0] - lo[0] >= hi[1] - lo[1];
        let (len, span) = if along_x {
            (hi[0] - lo[0], hi[1] - lo[1])
        } else {
            (hi[1] - lo[1], hi[0] - lo[0])
        };
        let (origin, yaw) = if along_x {
            (lo, 0.0)
        } else {
            ([hi[0], lo[1]], std::f32::consts::FRAC_PI_2)
        };
        let ends = b.roof_ends(r).map(|e| e as f32);
        let mut pen = Pen::new(m, at(origin, r.base), yaw, own, r.id.0 as u32);
        gable(
            &mut pen,
            len as f32,
            span as f32,
            r.pitch as f32,
            r.eaves as f32,
            ends,
            sch.roof,
            Some(sch.siding),
            if along_x {
                [
                    sch.cladding != Cladding::Siding,
                    sch.cladding == Cladding::Brick,
                ]
            } else {
                [sch.cladding == Cladding::Brick; 2]
            },
        );
    }
}

/// Covers one gable roof: X along the ridge, the outline from (0, 0) to (len, span), Z = 0 at
/// the wall plate. `siding` fills the gable ends.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gable(
    pen: &mut Pen,
    len: f32,
    span: f32,
    pitch: f32,
    eaves: f32,
    ends: [f32; 2],
    color: [f32; 3],
    siding: Option<[f32; 3]>,
    brick: [bool; 2],
) {
    let slope = pitch.atan();
    let (sn, cs) = slope.sin_cos();
    let half = span / 2.0 + 0.07;
    let (u0, u1) = (-ends[0], len + ends[1]);
    let low = -eaves / cs - 0.045;
    for side in 0..2 {
        let turn = Quat::from_rotation_z(if side == 0 { 0.0 } else { std::f32::consts::PI });
        let base = Vec3::new(
            if side == 0 { 0.0 } else { len },
            if side == 0 { -0.07 } else { span + 0.07 },
            -SEAT,
        );
        let (a, z) = if side == 0 {
            (u0, u1)
        } else {
            (len - u1, len - u0)
        };
        let flush = if side == 0 {
            [ends[0] < 0.0, ends[1] < 0.0]
        } else {
            [ends[1] < 0.0, ends[0] < 0.0]
        };
        {
            // X along the eave, Y up the slope, Z out of the roof
            let mut p = pen.within(base, turn * Quat::from_rotation_x(slope));
            let top = (half + LIFT * sn) / cs;
            shingles(
                &mut p,
                [
                    a - if flush[0] { 0.0 } else { 0.02 },
                    z + if flush[1] { 0.0 } else { 0.02 },
                ],
                [low, top],
                color,
            );
            // rake boards close the ends of the rafters
            for (k, x) in [(0, a), (1, z)] {
                if !flush[k] {
                    let s = if k == 0 { -1.0 } else { 1.0 };
                    p.block(
                        Look::Paint,
                        WHITE,
                        [x, low + 0.03, -0.035],
                        [x + s * 0.019, top - 0.004, LIFT - 0.002],
                        0.002,
                    );
                    p.block(
                        Look::Paint,
                        WHITE,
                        [x + s * 0.019, low + 0.03, LIFT - 0.055],
                        [x + s * 0.034, top - 0.004, LIFT - 0.002],
                        0.003,
                    );
                    p.block(
                        Look::Steel,
                        [0.70, 0.70, 0.68],
                        [x - s * 0.01, low, LIFT - 0.001],
                        [x + s * 0.040, top, LIFT + 0.0012],
                        0.0,
                    );
                }
            }
        }
        // level work under the eave
        let mut p = pen.within(base, turn);
        let y = |v: f32, w: f32| [v * cs - w * sn, v * sn + w * cs];
        let edge = y(-eaves / cs - 0.022, 0.0);
        let bottom = edge[1] + 0.01;
        p.block(
            Look::Paint,
            WHITE,
            [a, edge[0] - 0.040, bottom - 0.02],
            [z, edge[0] - 0.021, bottom + 0.196 * cs],
            0.002,
        );
        // soffit boards with vents
        let n = ((z - a) / 2.44).ceil().max(1.0);
        for k in 0..n as usize {
            let (p0, p1) = (a + (z - a) * k as f32 / n, a + (z - a) * (k + 1) as f32 / n);
            p.block(
                Look::Paint,
                WHITE,
                [p0, edge[0] - 0.022, bottom - 0.012],
                [p1 - 0.002, -0.012, bottom],
                0.001,
            );
        }
        // frieze where the wall meets the soffit
        p.block(
            Look::Paint,
            WHITE,
            [0.0 - 0.02, -0.052, bottom - 0.16],
            [len + 0.02, -0.018, bottom - 0.012],
            0.002,
        );
        gutter(
            &mut p,
            [a, z],
            edge[0] - 0.040,
            bottom + 0.196 * cs - 0.012,
            flush,
            brick[side],
        );
    }
    // ridge caps, folded over
    let ridge = half * pitch - SEAT + LIFT / cs;
    let mut p = pen.within(Vec3::new(0.0, span / 2.0, ridge), Quat::IDENTITY);
    let n = ((u1 - u0) / 0.14).ceil() as usize;
    for k in 0..n {
        let x = u0 + (u1 - u0) * k as f32 / n as f32;
        let (w, t) = (0.15 * cs, 0.007);
        let d = w * pitch;
        let fold: [P; 6] = [
            [-w, -d + 0.006],
            [0.0, 0.006],
            [w, -d + 0.006],
            [w, -d + 0.006 + t],
            [0.0, 0.006 + t * 1.3],
            [-w, -d + 0.006 + t],
        ];
        let mut q = p.within(Vec3::new(x, 0.0, 0.0), Quat::from_rotation_y(-0.028));
        q.mould(
            Look::Shingle,
            color,
            &fold,
            0.0,
            0.30_f32.min(u1 - x),
            [[0.0; 2]; 2],
        );
    }
    // gable ends
    if let Some(paint) = siding {
        for (k, x, s) in [(0, -0.07, -1.0f32), (1, len + 0.07, 1.0)] {
            if ends[k] > 0.0 {
                gable_end(pen, x, s, half, span, pitch, paint);
            }
        }
    }
}

/// Architectural shingles: a wedge of a base strip with thicker teeth of random width on it.
fn shingles(p: &mut Pen, x: [f32; 2], y: [f32; 2], color: [f32; 3]) {
    let show = 0.143;
    let rows = ((y[1] - y[0]) / show).ceil() as usize;
    let tilt = Quat::from_rotation_x(-0.052);
    for r in 0..rows {
        let v = y[0] + show * r as f32;
        let deep = (show + 0.03).min(y[1] - v);
        if deep < 0.02 {
            continue;
        }
        // each course leans on the one below
        let mut q = p.within(Vec3::new(0.0, v, LIFT + 0.0075), tilt);
        let mut u = x[0] - 1.0 * q.chance(3);
        while u < x[1] {
            let (a, z) = (u.max(x[0]), (u + 1.0).min(x[1]));
            u += 1.0;
            if z - a < 0.01 {
                continue;
            }
            q.block(
                Look::Shingle,
                color,
                [a, 0.0, -0.001],
                [z - 0.0015, deep, 0.0035],
                0.0,
            );
            let mut t = a;
            let mut k = 0;
            while t < z - 0.02 {
                k += 1;
                let w = 0.09 + 0.11 * q.chance((u * 10.0) as u32 + k);
                let gap = 0.05 + 0.10 * q.chance((u * 10.0) as u32 + 50 + k);
                let e = (t + w).min(z - 0.003);
                q.block(
                    Look::Shingle,
                    color,
                    [t, -0.002, 0.0035],
                    [e, deep - 0.01, 0.0078],
                    0.0,
                );
                t = e + gap;
            }
        }
    }
}

/// K-style gutter with end caps and a downspout at one end.
fn gutter(p: &mut Pen, x: [f32; 2], y: f32, z: f32, flush: [bool; 2], brick: bool) {
    let wall = if brick { -0.100 } else { -0.062 };
    let c = [0.74, 0.735, 0.71];
    let t = 0.0022;
    let line: [P; 7] = [
        [0.0, 0.0],
        [0.0, -0.100],
        [-0.070, -0.100],
        [-0.080, -0.060],
        [-0.098, -0.045],
        [-0.110, -0.020],
        [-0.110, 0.0],
    ];
    let mut ring: Vec<P> = line.iter().map(|q| [y + q[0], z + q[1]]).collect();
    ring.extend(line.iter().rev().map(|q| {
        [
            y + (q[0] + 0.055) * (1.0 - t * 2.0 / 0.055) - 0.055,
            z + q[1].max(-0.100 + t),
        ]
    }));
    p.mould(Look::Paint, c, &ring, x[0], x[1], [[0.0; 2]; 2]);
    for e in [x[0], x[1] - 0.003] {
        let full: Vec<P> = line.iter().map(|q| [y + q[0], z + q[1]]).collect();
        p.mould(Look::Paint, c, &full, e, e + 0.003, [[0.0; 2]; 2]);
    }
    // elbow back to the wall, then down
    let at = if flush[1] { x[0] + 0.33 } else { x[1] - 0.33 };
    let (a, b) = (
        Vec3::new(at, y - 0.05, z - 0.10),
        Vec3::new(at, wall, z - 0.10 - (y.abs() * 0.75)),
    );
    let pipe = |p: &mut Pen, a: Vec3, b: Vec3| {
        let l = (b - a).length();
        let turn = Quat::from_rotation_arc(Vec3::NEG_Z, (b - a) / l);
        p.within(a, turn).block(
            Look::Paint,
            c,
            [-0.038, -0.025, -l - 0.012],
            [0.038, 0.025, 0.012],
            0.007,
        );
    };
    pipe(p, a, b);
    // down to just above the ground outside
    let ground = p.origin.z;
    let foot = Vec3::new(at, wall, -ground + 0.16);
    pipe(p, b, foot);
    pipe(p, foot, foot + Vec3::new(0.0, -0.35, -0.09));
}

/// Lap siding cut to the slope, frieze boards under the rake and a louvred vent.
fn gable_end(pen: &mut Pen, x: f32, s: f32, half: f32, span: f32, pitch: f32, paint: [f32; 3]) {
    let mid = span / 2.0;
    let show = 0.127;
    // the frame's sheathing stands 11 mm off the studs
    let face = x + s * 0.018;
    let world = pen.origin.z;
    let first = (world / show).ceil() as i32;
    let turn = Quat::from_rotation_z(if s > 0.0 {
        std::f32::consts::FRAC_PI_2
    } else {
        -std::f32::consts::FRAC_PI_2
    });
    let height = half * pitch;
    let mut p = pen.within(Vec3::new(face, mid, 0.0), turn);
    // X across the gable, Y into the house
    let vent = [0.30, height * 0.46, height * 0.46 + 0.62];
    let mut row = first;
    loop {
        let z0 = row as f32 * show - world;
        row += 1;
        let z1 = z0 + show + 0.028;
        let w = |z: f32| (height - z) / pitch + 0.04;
        if w(z0) < 0.12 {
            break;
        }
        let y = [[0.0, z0], [-0.0150, z0], [-0.0075, z1], [0.0, z1]];
        let cut = 1.0 / pitch;
        let hit = z1 > vent[1] - 0.09 && z0 < vent[2] + 0.09 && w(z0) > vent[0];
        let spans: Vec<(f32, f32, [P; 2])> = if hit {
            let v = vent[0] + 0.09;
            vec![
                (-w(0.0), -v, [[0.0, cut], [0.0; 2]]),
                (v, w(0.0), [[0.0; 2], [0.0, -cut]]),
            ]
        } else {
            vec![(-w(0.0), w(0.0), [[0.0, cut], [0.0, -cut]])]
        };
        // the part of a course that shows above or below the vent
        let shows = [(z0, z1.min(vent[1] - 0.05)), (z0.max(vent[2] + 0.05), z1)];
        for (a, z) in shows.into_iter().filter(|(a, z)| hit && a + 0.004 < *z) {
            let out = |h: f32| -0.0150 + 0.0075 * (h - z0) / (z1 - z0);
            let half = (vent[0] + 0.09).min(w(z));
            let y = [[0.0, a], [out(a), a], [out(z), z], [0.0, z]];
            p.mould(Look::Siding, paint, &y, -half, half, [[0.0; 2]; 2]);
        }
        for (a, z, c) in spans {
            if hit && w(z1) < vent[0] + 0.1 {
                continue;
            }
            p.mould(Look::Siding, paint, &y, a, z, c);
        }
    }
    // rake frieze
    let l = (half * half + height * height).sqrt();
    let slope = pitch.atan();
    for k in [-1.0f32, 1.0] {
        let turn = if k < 0.0 {
            Quat::from_rotation_y(-slope)
        } else {
            Quat::from_rotation_z(std::f32::consts::PI) * Quat::from_rotation_y(-slope)
        };
        let mut q = p.within(Vec3::new(k * half, 0.0, 0.0), turn);
        let (y0, y1) = if k < 0.0 { (-0.026, 0.0) } else { (0.0, 0.026) };
        q.block(
            Look::Paint,
            WHITE,
            [0.0, y0, -0.06],
            [l - 0.02, y1, 0.10],
            0.002,
        );
    }
    // vent
    let (vw, v0, v1) = (vent[0], vent[1], vent[2]);
    if (height - v1) / pitch > vw + 0.15 {
        let w = 0.089;
        p.block(
            Look::Paint,
            WHITE,
            [-vw - w, -0.028, v0 - w],
            [-vw, 0.0, v1 + w],
            0.002,
        );
        p.block(
            Look::Paint,
            WHITE,
            [vw, -0.028, v0 - w],
            [vw + w, 0.0, v1 + w],
            0.002,
        );
        p.block(
            Look::Paint,
            WHITE,
            [-vw, -0.028, v0 - w],
            [vw, 0.0, v0],
            0.002,
        );
        p.block(
            Look::Paint,
            WHITE,
            [-vw, -0.028, v1],
            [vw, 0.0, v1 + w],
            0.002,
        );
        p.block(
            Look::Paint,
            [0.03; 3],
            [-vw, -0.003, v0],
            [vw, 0.0, v1],
            0.0,
        );
        let n = 11;
        for k in 0..n {
            let z = v0 + (v1 - v0) * k as f32 / n as f32;
            let d = (v1 - v0) / n as f32;
            p.mould(
                Look::Paint,
                WHITE,
                &[
                    [-0.026, z],
                    [-0.021, z],
                    [-0.003, z + d * 1.1],
                    [-0.008, z + d * 1.1],
                ],
                -vw,
                vw,
                [[0.0; 2]; 2],
            );
        }
    }
    let _ = plate;
}
