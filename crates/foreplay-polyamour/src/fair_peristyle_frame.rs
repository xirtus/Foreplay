// SPDX-License-Identifier: MPL-2.0
//! What stands behind the plaster of the Peristyle, 1893: posts in the columns, trestles in the
//! Columbian Arch, frame, floors and roofs of the Music Hall and the Casino
//! (`foreplay-polyamour::fair_peristyle_frame`).
//!
//! Licensed under `MPL-2.0`.
//!
//! PUBLISHED: timber frames under staff (the whole Peristyle burnt down on 8 January 1894).
//! ESTIMATES: every post, beam and truss; the plan of the two halls, whose raised roof on the
//! photographs shows a high room in the middle with rooms of two storeys round it. MISSING:
//! stage, organ and seats of the Music Hall, the restaurant of the Casino, partitions, stairs.

use crate::building_model::BuildingModel;
use crate::building_model::Stuff;
use crate::classical::*;
use crate::fair_court_halls::sheet;
use crate::fair_court_peristyle::PeristyleSpec;
use crate::fair_frame::Works;
use crate::iron_glass::railing;
use bevy_math::{DVec2, DVec3};
use std::f64::consts::PI;

/// Posts and beams of one colonnade, `x` from the arch to the hall.
pub(crate) fn walk_frame(s: &PeristyleSpec) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut w = Works::new(&mut m);
    let bay = s.walk / f64::from(s.bays);
    let axis = s.width * 0.5 - s.diameter * 5.0 / 12.0;
    let rows = [axis, axis / 3.0, -axis / 3.0, -axis];
    let (y0, top) = (s.beam_height(), s.height - 0.14);
    let k = s.diameter * 0.26;
    let xs: Vec<f64> = (0..=s.bays).map(|i| bay * f64::from(i)).collect();
    let end = |i: usize| {
        if i == 0 {
            -1.45
        } else if i == s.bays as usize {
            s.walk + 0.3
        } else {
            xs[i]
        }
    };
    let levels = [y0 + k * 0.7, top - k * 0.55];
    for z in rows {
        for &x in &xs[1..s.bays as usize] {
            w.timber_post(v3(x, 0.0, z), top, k);
        }
        for i in 0..s.bays as usize {
            for y in levels {
                w.timber(v3(end(i), y, z), v3(end(i + 1), y, z), k * 0.6, k * 1.1);
            }
            // braces that keep the row from leaning
            if i > 0 && i + 1 < s.bays as usize {
                w.timber(
                    v3(xs[i], levels[0], z),
                    v3(xs[i + 1], levels[1], z),
                    k * 0.4,
                    k * 0.5,
                );
            }
        }
    }
    for (i, &x) in xs.iter().enumerate() {
        if i == 0 || i == s.bays as usize {
            continue;
        }
        for r in rows.windows(2) {
            for y in levels {
                w.timber(v3(x, y, r[0]), v3(x, y, r[1]), k * 0.6, k * 1.1);
            }
        }
    }
    // rafters under the tin, on the beams along the rows
    for i in 0..s.bays as usize {
        for t in [0.33, 0.67] {
            let x = xs[i] + bay * t;
            for r in rows.windows(2) {
                w.timber(
                    v3(x, top - k * 0.25, r[0]),
                    v3(x, top - k * 0.25, r[1]),
                    k * 0.35,
                    k * 0.5,
                );
            }
        }
    }
    m
}

/// Trestles, floors and arched ribs of the Columbian Arch.
pub(crate) fn arch_frame(
    m: &mut BuildingModel,
    s: &PeristyleSpec,
    fwd: f64,
    axes: [f64; 2],
    y3: f64,
) {
    let mut w = Works::new(m);
    let (r, hw) = (s.opening * 0.5, s.arch_width * 0.5);
    let axis = s.width * 0.5 - s.diameter * 5.0 / 12.0;
    let q = axis - 0.12;
    let y2 = s.arch_pedestal + s.arch_column;
    let (a, b) = (r + 0.85, hw - 1.42);
    let x = [a, (a + b) * 0.5, b];
    let z = [-q, -axis / 3.0, axis / 3.0, q];
    let up =
        |a: f64, b: f64, n: i32| (1..=n).map(move |i| a + (b - a) * f64::from(i) / f64::from(n));
    let mut y = vec![0.0, s.arch_pedestal];
    y.extend(up(s.arch_pedestal, y2, 3));
    y.push(y3 - 0.32);
    y.extend(up(y3 - 0.32, s.attic_top - 0.40, 2));
    for e in [-1.0, 1.0] {
        let x = if e > 0.0 {
            x.to_vec()
        } else {
            x.iter().rev().map(|x| -x).collect()
        };
        w.cage(DVec3::ZERO, 0.0, &x, &z, &y, 0.36);
        // a post in every free column, tied back to the trestle
        for c in axes {
            for g in [-1.0, 1.0] {
                let p = v3(e * c, 0.0, g * (s.arch_half() + fwd));
                w.timber_post(p, y2 + 0.5, 0.36);
                w.timber(
                    p + DVec3::Y * (y2 + 0.32),
                    v3(p.x, y2 + 0.32, g * q),
                    0.26,
                    0.34,
                );
                w.timber(
                    v3(e * a, y2 + 0.32, g * q),
                    v3(e * b, y2 + 0.32, g * q),
                    0.26,
                    0.34,
                );
            }
        }
    }
    // over the opening: deep girders at the floor and at the top of the attic
    let top = s.attic_top - 0.40;
    for zz in z {
        for (y, d) in [(y3 - 0.32, 1.1), (top, 0.9)] {
            w.girder(v3(-a, y, zz), v3(a, y, zz), d, 0.3);
        }
        for x in [-0.5, 0.0, 0.5] {
            w.timber_post(v3(x * a, y3 - 0.32, zz), top - 0.9, 0.26);
        }
        // arched rib that carries the coffers
        let (n, spring) = (10, s.springing());
        let rr = r + 0.62;
        let on = |i: i32| {
            let g = PI * f64::from(i) / f64::from(n);
            v3(-rr * g.cos(), spring + rr * g.sin(), zz)
        };
        for i in 0..n {
            w.timber(on(i), on(i + 1), 0.24, 0.30);
        }
        for e in [-1.0, 1.0] {
            w.timber(v3(e * rr, spring, zz), v3(e * a, spring, zz), 0.2, 0.3);
        }
    }
    // joists and boards
    let hx = hw - 1.2;
    w.boards([-hx, hx], [-q - 0.1, q + 0.1], y3, 0.30);
    for y in [top] {
        let n = (2.0 * hx / 2.4).round() as i32;
        for i in 0..=n {
            let x = -hx + 2.0 * hx * f64::from(i) / f64::from(n);
            w.timber(v3(x, y + 0.13, -q), v3(x, y + 0.13, q), 0.14, 0.26);
        }
    }
    // trestle under the stepped base of the quadriga
    let (bx, bz) = (s.arch_width * 0.30 * 0.70, s.arch_half() * 0.70 * 0.70);
    let h = s.steps_top - s.attic_top;
    w.cage(
        DVec3::Y * (top + 0.26),
        0.0,
        &[-bx, 0.0, bx],
        &[-bz, 0.0, bz],
        &[0.0, h * 0.5, h * 0.98 - 0.0],
        0.28,
    );
}

/// Measures the hall hands to its frame.
pub(crate) struct Hall {
    /// Half the length (X) and half the depth (Z).
    pub half: DVec2,
    /// Half the high room in the middle, the foot and head of its upper walls.
    pub room: DVec2,
    pub head: f64,
    /// Height of the roof round it and of the upper floor.
    pub roof: f64,
    pub floor: f64,
    /// Half the width of the loggias at the ends, and how deep they are.
    pub loggia: DVec2,
    pub columns: Vec<f64>,
    pub neck: f64,
}

/// Slope of the roof over the high room.
pub(crate) const PITCH: f64 = 0.42;

/// Skin of the raised roof: distance of a point from the eaves times the pitch.
fn roof_at(h: &Hall, x: f64, z: f64) -> f64 {
    let e = h.room + DVec2::splat(0.8);
    h.head + (e.x - x.abs()).min(e.y - z.abs()).max(0.0) * PITCH
}

/// Tin over the high room, and floors of the hall: plaster and tin only.
pub(crate) fn hall_skin(m: &mut BuildingModel, h: &Hall) {
    let e = h.room + DVec2::splat(0.8);
    let n = 4;
    let c = e.y / f64::from(n);
    let mut xs: Vec<f64> = (0..=n).map(|i| -e.x + c * f64::from(i)).collect();
    let mid = 2.0 * (e.x - e.y);
    let k = (mid / 3.6).round().max(1.0) as i32;
    xs.extend((1..k).map(|i| -e.x + e.y + mid * f64::from(i) / f64::from(k)));
    xs.extend((0..=n).rev().map(|i| e.x - c * f64::from(i)));
    for x in xs.windows(2) {
        for j in 0..2 * n {
            let z = [-e.y + c * f64::from(j), -e.y + c * f64::from(j + 1)];
            let p = |x: f64, z: f64| v3(x, roof_at(h, x, z), z);
            m.once(
                sheet(
                    &[p(x[0], z[0]), p(x[1], z[0])],
                    &[p(x[0], z[1]), p(x[1], z[1])],
                    0.05,
                ),
                Stuff::Slate,
            );
        }
    }
}

/// Frame, floors and trusses of the Music Hall or the Casino.
pub(crate) fn hall_frame(m: &mut BuildingModel, h: &Hall) {
    let (ox, oz) = (h.half.x - 0.95, h.half.y - 0.95);
    let (rx, rz) = (h.room.x - 0.45, h.room.y - 0.45);
    let back = h.half.x - h.loggia.y - 0.85;
    let bays = ((2.0 * rx) / 6.2).round().max(2.0) as i32;
    let step = 2.0 * rx / f64::from(bays);
    let mut xs: Vec<f64> = (0..=bays).map(|i| -rx + step * f64::from(i)).collect();
    let half = (ox + rx) * 0.5;
    xs.splice(0..0, [-ox, -half]);
    xs.extend([half, ox]);
    let zs = [-oz, -rz, -rz * 0.5, 0.0, rz * 0.5, rz, oz];
    let last = xs.len() - 1;
    let inner = |z: usize| (2..=4).contains(&z);
    // the end walls stand back behind the loggias
    let at = |i: usize, j: usize| -> Option<DVec2> {
        let x = xs[i];
        if inner(j) {
            if x.abs() < rx - 0.1 || i == 1 || i == last - 1 {
                return None;
            }
            if i == 0 || i == last {
                return Some(v2(x.signum() * back, zs[j]));
            }
        }
        Some(v2(x, zs[j]))
    };
    let roof = h.roof - 0.14;
    let mut w = Works::new(m);
    let floor = h.floor - 0.36;
    let levels = [floor, roof - 2.2, roof];
    for i in 0..=last {
        for j in 0..zs.len() {
            let Some(p) = at(i, j) else { continue };
            let high = p.x.abs() < rx + 0.1 && p.y.abs() < rz + 0.1;
            w.post(
                v3(p.x, 0.0, p.y),
                if high { h.head - 0.25 } else { roof },
                if high { 0.40 } else { 0.34 },
            );
        }
    }
    for y in levels {
        for j in 0..zs.len() {
            let ends: Vec<DVec2> = (0..=last).filter_map(|i| at(i, j)).collect();
            for p in ends.windows(2) {
                // nothing crosses the high room
                if inner(j) && p[0].x < 0.0 && p[1].x > 0.0 {
                    continue;
                }
                w.girder(v3(p[0].x, y, p[0].y), v3(p[1].x, y, p[1].y), 0.6, 0.22);
            }
        }
        for i in 0..=last {
            for j in 0..zs.len() - 1 {
                if let (Some(a), Some(b)) = (at(i, j), at(i, j + 1)) {
                    w.girder(v3(a.x, y, a.y), v3(b.x, y, b.y), 0.6, 0.22);
                }
            }
        }
    }
    // upper floor round the high room
    for i in 0..last {
        for z in [[-oz, -rz], [rz, oz]] {
            w.boards([xs[i], xs[i + 1]], z, h.floor, 0.30);
        }
    }
    for x in [[-back, -rx], [rx, back]] {
        for j in 1..5 {
            w.boards(x, [zs[j], zs[j + 1]], h.floor, 0.30);
        }
    }
    // posts in the columns of the loggias
    for e in [-1.0, 1.0] {
        let x = e * (h.half.x - h.neck);
        for &z in &h.columns {
            w.timber_post(v3(x, 0.0, z), roof, 0.36);
            w.girder(v3(x, roof, z), v3(e * back, roof, z), 0.5, 0.2);
        }
        for z in h.columns.windows(2) {
            w.girder(v3(x, roof, z[0]), v3(x, roof, z[1]), 0.5, 0.2);
        }
        w.girder(v3(e * back, roof, -rz), v3(e * back, roof, rz), 0.5, 0.2);
        w.girder(v3(e * back, roof, -rz), v3(e * half, roof, -rz), 0.5, 0.2);
        w.girder(v3(e * back, roof, rz), v3(e * half, roof, rz), 0.5, 0.2);
    }
    // the high room: a ring on its posts, trusses across, purlins
    let head = h.head - 0.25;
    let n = 4;
    let under = |x: f64, z: f64| (roof_at(h, x, z) - 0.42).max(head);
    let line = |x: f64| -> Vec<DVec2> {
        (0..=n)
            .map(|k| {
                let t = rz * f64::from(k) / f64::from(n);
                v2(t, under(x, rz - t))
            })
            .collect()
    };
    let room: Vec<f64> = xs[2..=last - 2].to_vec();
    for &x in &room {
        let outer = line(x);
        if x.abs() > rx - 0.1 {
            for z in zs[1..6].windows(2) {
                w.girder(v3(x, head, z[0]), v3(x, head, z[1]), 0.6, 0.24);
            }
            continue;
        }
        let low: Vec<DVec2> = outer
            .iter()
            .map(|q| v2(q.x, head - 1.5 + 0.12 * q.x))
            .collect();
        for e in [-1.0, 1.0] {
            w.rib(
                v3(x, 0.0, e * rz),
                DVec3::Z * -e,
                [&outer, &low],
                0.26,
                1.0e3,
            );
        }
    }
    for x in room.windows(2) {
        let (a, b) = (line(x[0]), line(x[1]));
        for k in 0..=n as usize {
            for e in [-1.0, 1.0] {
                if k == n as usize && e > 0.0 {
                    continue;
                }
                w.girder(
                    v3(x[0], a[k].y, e * (rz - a[k].x)),
                    v3(x[1], b[k].y, e * (rz - b[k].x)),
                    0.35,
                    0.16,
                );
            }
        }
    }
    // rail of the upper floor towards the room
    w.m.bears = false;
    for e in [-1.0, 1.0] {
        railing(
            w.m,
            v3(-rx, h.floor, e * (rz + 0.3)),
            v3(rx, h.floor, e * (rz + 0.3)),
            1.1,
        );
        railing(
            w.m,
            v3(e * (rx + 0.3), h.floor, -rz),
            v3(e * (rx + 0.3), h.floor, rz),
            1.1,
        );
    }
}
