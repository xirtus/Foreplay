// SPDX-License-Identifier: MPL-2.0
//! The inside of the Agricultural Building, 1893: rotunda, crossing naves, aisles of two storeys
//! (`foreplay-polyamour::fair_agriculture_frame`).
//!
//! Licensed under `MPL-2.0`.
//!
//! PUBLISHED: two open naves cross at right angles, with aisles of two storeys on each side; a
//! vestibule leads to a rotunda 100 ft across under a dome 130 ft high (H. H. Bancroft, "The Book
//! of the Fair", ch. 13). ESTIMATES: width of the naves (100 ft), posts in bays of about 25 ft as
//! in the arches of the front, height of the gallery (that of the passage behind the front), all
//! roofs, the giant order of the rotunda and the eye of the dome, which photographs from outside
//! show as a low ring. MISSING: statues of the vestibule, painted decoration, stairs, exhibits.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_trim::{join, soft_box};
use crate::classical::*;
use crate::fair_court_agriculture::{AgricultureSpec, drum};
use crate::fair_court_halls::sheet;
use crate::fair_court_kit::*;
use crate::fair_frame::{BOARDS, Cover, Works, panel};
use crate::iron_glass::railing;
use bevy_math::{DVec2, DVec3};
use std::f64::consts::TAU;

/// Places the front hands to the frame.
pub(crate) struct Plan {
    pub f: f64,
    /// Upper edge of the wings, of the centre block, and of the gallery floor.
    pub low: f64,
    pub high: f64,
    pub gallery: f64,
    /// Middle of the dome and its outer shape: (radius, height) from the foot up to the eye.
    pub dome: DVec3,
    pub shell: Vec<DVec2>,
    /// Half the centre block, and its north and south ends.
    pub block: f64,
    pub porch: f64,
    pub back: f64,
    /// Half the inner width of the porch.
    pub door: f64,
    /// Inside of the walls: half along x, north, south.
    pub half: f64,
    pub north: f64,
    pub south: f64,
}

/// Builds everything behind the fronts.
pub(crate) fn crossing(
    m: &mut BuildingModel,
    s: &AgricultureSpec,
    p: &Plan,
) -> Result<(), ClassicalError> {
    let floor = s.floor;
    let pitch = 25.0 * p.f;
    let nx = 4 * (2.0 * p.half / pitch / 4.0).round().max(2.0) as i32;
    let deep = p.north - p.south;
    let nz = 4 * (deep / pitch / 4.0).round().max(2.0) as i32;
    let (dx, dz) = (2.0 * p.half / f64::from(nx), deep / f64::from(nz));
    let x = |i: i32| -p.half + dx * f64::from(i);
    let z = |j: i32| p.north - dz * f64::from(j);
    let (cx, cz) = (nx / 2, nz / 2);
    let (nave, trans) = (2, 2);
    // roofs: valleys and ridges of the aisles, eaves of the naves
    let valley = p.low - 0.12;
    let line = |j: i32| valley + if j % 2 == 0 { 0.0 } else { 1.5 };
    let eaves = valley + 2.2;
    let rise = 4.6;
    let in_block = |x: f64, z: f64| x.abs() < p.block + 0.4 && z > p.back - 0.4;
    let open_z = |j: i32| (j - cz).abs() < nave;
    let open_x = |i: i32| (i - cx).abs() < trans;
    let node = |i: i32, j: i32| !(in_block(x(i), z(j)) || open_z(j) || open_x(i));
    let edge = |i: i32, j: i32| (j - cz).abs() == nave || (i - cx).abs() == trans;
    let cell = |i: i32, j: i32| {
        let (mx, mz) = (x(i) + dx * 0.5, z(j) - dz * 0.5);
        let nave_cell = j >= cz - nave && j < cz + nave;
        let trans_cell = i >= cx - trans && i < cx + trans;
        !(nave_cell
            || trans_cell
            || in_block(mx, mz)
            || in_block(x(i), z(j))
            || in_block(x(i + 1), z(j)))
    };

    let mut w = Works::new(m);
    // ---- floor on trestles ----
    for i in 0..=nx {
        for j in 0..=nz {
            if !node(i, j) {
                w.timber_post(v3(x(i), 0.0, z(j)), floor - 0.40, 0.26);
            }
            if i < nx {
                w.timber(
                    v3(x(i), floor - 0.25, z(j)),
                    v3(x(i + 1), floor - 0.25, z(j)),
                    0.2,
                    0.3,
                );
            }
            if i < nx && j < nz {
                w.m.tint = BOARDS;
                w.slab(
                    v3(x(i) + dx * 0.5, floor, z(j) - dz * 0.5),
                    0.0,
                    v2(dx, dz),
                    0.10,
                    Stuff::Timber,
                );
                w.m.tint = 0.0;
            }
        }
    }
    // ---- posts, gallery, roof of the aisles ----
    for i in 0..=nx {
        for j in 0..=nz {
            if !node(i, j) {
                continue;
            }
            let top = if edge(i, j) { eaves } else { line(j) };
            w.post(
                v3(x(i), 0.0, z(j)),
                top,
                if edge(i, j) { 0.42 } else { 0.34 },
            );
        }
    }
    for i in 0..nx {
        for j in 0..=nz {
            if node(i, j) && node(i + 1, j) {
                w.girder(
                    v3(x(i), p.gallery - 0.10, z(j)),
                    v3(x(i + 1), p.gallery - 0.10, z(j)),
                    0.7,
                    0.22,
                );
                w.girder(
                    v3(x(i), line(j), z(j)),
                    v3(x(i + 1), line(j), z(j)),
                    0.6,
                    0.2,
                );
            }
        }
    }
    for i in 0..=nx {
        for j in 0..nz {
            if node(i, j) && node(i, j + 1) {
                w.girder(
                    v3(x(i), p.gallery - 0.10, z(j)),
                    v3(x(i), p.gallery - 0.10, z(j + 1)),
                    0.6,
                    0.2,
                );
                w.girder(
                    v3(x(i), line(j), z(j)),
                    v3(x(i), line(j + 1), z(j + 1)),
                    0.6,
                    0.2,
                );
            }
        }
    }
    for i in 0..nx {
        for j in 0..nz {
            if !cell(i, j) {
                continue;
            }
            w.m.tint = BOARDS;
            w.slab(
                v3(x(i) + dx * 0.5, p.gallery, z(j) - dz * 0.5),
                0.0,
                v2(dx, dz),
                0.10,
                Stuff::Timber,
            );
            w.m.tint = 0.0;
            w.m.bears = false;
            let what = if i % 3 == 1 { Cover::Glass } else { Cover::Tin };
            let n = if what == Cover::Glass { 3 } else { 2 };
            for k in 0..n {
                let u = |k: i32| x(i) + dx * f64::from(k) / f64::from(n);
                let at = |j: i32, k: i32| v3(u(k), line(j) + 0.045, z(j));
                panel(
                    w.m,
                    [at(j, k), at(j, k + 1)],
                    [at(j + 1, k), at(j + 1, k + 1)],
                    what,
                );
            }
            w.m.bears = true;
        }
    }

    // ---- the naves: gabled trusses on their edges, glass and tin ----
    let fields = 5;
    let truss = |half: f64| -> [Vec<DVec2>; 2] {
        let t = |k: i32| f64::from(k) / f64::from(fields);
        [
            (0..=fields)
                .map(|k| v2(half * t(k), eaves + rise * t(k)))
                .collect(),
            (0..=fields)
                .map(|k| {
                    v2(
                        half * t(k),
                        eaves - 1.7 + (rise - 0.2) * (1.0 - (1.0 - t(k)).powi(2)),
                    )
                })
                .collect(),
        ]
    };
    // along x over the whole length
    let (z0, z1) = (z(cz - nave), z(cz + nave));
    let half = (z0 - z1) * 0.5;
    let [outer, inner] = truss(half);
    for (e, zz) in [(-1.0, z0), (1.0, z1)] {
        for i in 0..=nx {
            w.rib(v3(x(i), 0.0, zz), DVec3::Z * e, [&outer, &inner], 0.3, half);
        }
        for i in 0..nx {
            if i >= cx - trans && i < cx + trans {
                continue;
            }
            w.girder(v3(x(i), eaves, zz), v3(x(i + 1), eaves, zz), 0.7, 0.22);
        }
        // over the crossing a deep truss from corner to corner
        w.girder(
            v3(x(cx - trans), eaves, zz),
            v3(x(cx + trans), eaves, zz),
            2.4,
            0.36,
        );
    }
    for q in &outer[1..] {
        for (e, zz) in [(-1.0, z0), (1.0, z1)] {
            if q.x > half - 0.01 && e > 0.0 {
                continue;
            }
            for i in 0..nx {
                w.girder(
                    v3(x(i), q.y, zz + e * q.x),
                    v3(x(i + 1), q.y, zz + e * q.x),
                    0.45,
                    0.16,
                );
            }
        }
    }
    // along z from the crossing to the centre block and to the south
    let (x0, x1) = (x(cx - trans), x(cx + trans));
    let wide = (x1 - x0) * 0.5;
    let [outer2, inner2] = truss(wide);
    let arms = [(z0, p.back, 1.0), (z1, z(nz), -1.0)];
    for (e, xx) in [(1.0, x0), (-1.0, x1)] {
        for j in 0..=nz {
            if (j - cz).abs() < nave || z(j) > p.back - 0.4 {
                continue;
            }
            w.rib(
                v3(xx, 0.0, z(j)),
                DVec3::X * e,
                [&outer2, &inner2],
                0.3,
                wide,
            );
        }
        for (a, b, way) in arms {
            for (k, q) in outer2.iter().enumerate() {
                if k == fields as usize && e < 0.0 {
                    continue;
                }
                // purlins reach the slope of the long nave
                let a = a - way * q.x / wide * half;
                let mut at = vec![a];
                at.extend(
                    (0..=nz)
                        .map(z)
                        .filter(|v| (v - a) * way > 0.8 && (b - v) * way > 0.8),
                );
                at.sort_by(|p, q| (p * way).total_cmp(&(q * way)));
                at.push(b);
                for v in at.windows(2) {
                    w.girder(
                        v3(xx + e * q.x, q.y, v[0]),
                        v3(xx + e * q.x, q.y, v[1]),
                        if k == 0 { 0.7 } else { 0.45 },
                        0.18,
                    );
                }
            }
        }
    }

    // ---- frame of the centre block ----
    let (px, top) = (p.block - 0.75, p.high - 0.5);
    let mut ring = Vec::new();
    let south = p.back + 0.75;
    for t in [-1.0, -0.76, -0.38, 0.38, 0.76, 1.0] {
        ring.push(v2(px * t, south));
    }
    let n = 4;
    let front = p.porch - 0.95;
    let side = |k: i32| south + (front - south) * f64::from(k) / f64::from(n);
    ring.extend((1..=n).map(|k| v2(px, side(k))));
    let xs = [
        1.0,
        (p.door + 0.95) / px,
        0.18,
        -0.18,
        -(p.door + 0.95) / px,
        -1.0,
    ];
    ring.extend(xs[1..].iter().map(|t| v2(px * t, front)));
    ring.extend((1..n).rev().map(|k| v2(-px, side(k))));
    // the two posts in the middle of the front stand beside the great door
    for (i, a) in ring.iter().enumerate() {
        let b = ring[(i + 1) % ring.len()];
        let over = a.y > front - 0.1 && a.x.abs() < p.door;
        if over {
            w.post(v3(a.x, s.floor + s.column, a.y), top, 0.36);
        } else {
            w.post(v3(a.x, 0.0, a.y), top, 0.42);
        }
        w.girder(v3(a.x, top, a.y), v3(b.x, top, b.y), 0.8, 0.24);
        w.girder(v3(a.x, valley, a.y), v3(b.x, valley, b.y), 0.8, 0.24);
        if a.y > front - 0.1 && b.y > front - 0.1 {
            let y = s.floor + s.column + 0.9;
            w.girder(v3(a.x, y, a.y), v3(b.x, y, b.y), 0.9, 0.24);
        }
    }

    // ---- rotunda ----
    let count = 16;
    let r = 50.0 * p.f + 0.55;
    let dir = |i: usize| {
        let a = TAU * (i as f64 + 0.5) / count as f64;
        v3(a.sin(), 0.0, a.cos())
    };
    let c = p.dome;
    let foot = valley + 0.02;
    let mut outer: Vec<DVec2> = p.shell.iter().map(|q| v2(r - q.x, q.y)).collect();
    outer.insert(0, v2(0.10, foot));
    // the ceiling: 130 ft at the ring of the eye
    let eye = p.shell[p.shell.len() - 1].x;
    let (a, ys) = (50.0 * p.f, foot + 1.5);
    let b = (130.0 * p.f - ys) / (1.0 - (eye / a).powi(2)).sqrt();
    let last = (eye / a).acos();
    let vault = |t: f64| v2(a * (last * t).cos(), ys + b * (last * t).sin());
    let k = outer.len();
    let inner: Vec<DVec2> = (0..k)
        .map(|i| {
            let q = if i == 0 {
                v2(a, foot)
            } else {
                vault((i as f64 / (k - 1) as f64).powf(0.85))
            };
            v2(r - q.x - 0.24, q.y + 0.24)
        })
        .collect();
    let reach = r - eye + 0.01;
    for i in 0..count {
        let d = dir(i);
        let at = c + d * r;
        let next = c + dir((i + 1) % count) * r;
        if at.z > p.porch - 0.9 {
            // over the door the ring stands on the wall of the porch
            w.post(v3(at.x, s.floor + s.column, at.z), foot, 0.42);
        } else {
            w.post(v3(at.x, 0.0, at.z), foot, 0.42);
        }
        w.rib(v3(at.x, 0.0, at.z), -d, [&outer, &inner], 0.36, reach);
        for (dy, deep) in [(foot, 1.0), (foot + 5.0 * p.f, 0.6)] {
            if dy > foot {
                continue;
            }
            w.girder(v3(at.x, dy, at.z), v3(next.x, dy, next.z), deep, 0.3);
        }
        // rings of purlins between the ribs
        for q in &outer[1..] {
            let (g, h) = (c + d * (r - q.x), c + dir((i + 1) % count) * (r - q.x));
            w.girder(v3(g.x, q.y, g.z), v3(h.x, q.y, h.z), 0.35, 0.16);
        }
    }

    // ---- what hangs on it ----
    let m = &mut *w.m;
    m.bears = false;
    for i in 0..nx {
        for q in 0..fields as usize {
            for (e, zz) in [(-1.0, z0), (1.0, z1)] {
                let [outer, _] = truss(half);
                let at = |i: f64, q: DVec2| v3(-p.half + dx * i, q.y + 0.045, zz + e * q.x);
                let what = if q == 1 || q == 2 || q == 3 {
                    Cover::Glass
                } else {
                    Cover::Tin
                };
                let n = if what == Cover::Glass { 3 } else { 2 };
                for k in 0..n {
                    let u = |k: i32| f64::from(i) + f64::from(k) / f64::from(n);
                    panel(
                        m,
                        [at(u(k), outer[q]), at(u(k + 1), outer[q])],
                        [at(u(k), outer[q + 1]), at(u(k + 1), outer[q + 1])],
                        what,
                    );
                }
            }
        }
    }
    for (e, xx) in [(1.0, x0), (-1.0, x1)] {
        for (a, b, way) in arms {
            for q in 0..fields as usize {
                let start = |k: usize| a - way * outer2[k].x / wide * half;
                let what = if (1..4).contains(&q) {
                    Cover::Glass
                } else {
                    Cover::Tin
                };
                let n = ((b - a).abs() / if what == Cover::Glass { 2.6 } else { 3.8 })
                    .round()
                    .max(1.0) as i32;
                let at = |t: f64, k: usize| {
                    let zz = start(k) + (b - start(k)) * t;
                    v3(xx + e * outer2[k].x, outer2[k].y + 0.05, zz)
                };
                for k in 0..n {
                    let t = |k: i32| f64::from(k) / f64::from(n);
                    panel(
                        m,
                        [at(t(k), q), at(t(k + 1), q)],
                        [at(t(k), q + 1), at(t(k + 1), q + 1)],
                        what,
                    );
                }
            }
        }
    }
    // upright glass between the aisles and the roofs of the naves
    let pane = |m: &mut BuildingModel, a: DVec3, b: DVec3| {
        let (lo, hi) = (a.min(b), a.max(b));
        let t = if (hi.x - lo.x).abs() > 0.1 {
            v3(0.0, 0.0, 0.01)
        } else {
            v3(0.01, 0.0, 0.0)
        };
        m.once(
            soft_box(v3(lo.x, valley, lo.z) - t, v3(hi.x, eaves, hi.z) + t, 0.0),
            Stuff::Glass,
        );
    };
    for i in 0..nx {
        if !(i >= cx - trans && i < cx + trans) {
            pane(m, v3(x(i), 0.0, z0), v3(x(i + 1), 0.0, z0));
            pane(m, v3(x(i), 0.0, z1), v3(x(i + 1), 0.0, z1));
        }
    }
    for j in 0..nz {
        if !(j >= cz - nave && j < cz + nave) && z(j) < p.back - 0.4 {
            pane(m, v3(x0, 0.0, z(j)), v3(x0, 0.0, z(j + 1)));
            pane(m, v3(x1, 0.0, z(j)), v3(x1, 0.0, z(j + 1)));
        }
    }
    // ends of the long nave over the fronts, and of the south arm
    for e in [-1.0, 1.0] {
        for q in 0..fields as usize {
            for (s1, zz) in [(-1.0, z0), (1.0, z1)] {
                let o = truss(half)[0].clone();
                let xx = e * p.half;
                let ring = [
                    v3(xx, valley, zz + s1 * o[q].x),
                    v3(xx, valley, zz + s1 * o[q + 1].x),
                ];
                m.once(sheet_up(ring, [o[q].y, o[q + 1].y]), Stuff::Zinc);
            }
            let xx = if e > 0.0 { x0 } else { x1 };
            let ring = [
                v3(xx + e * outer2[q].x, valley, z(nz)),
                v3(xx + e * outer2[q + 1].x, valley, z(nz)),
            ];
            m.once(sheet_up(ring, [outer2[q].y, outer2[q + 1].y]), Stuff::Zinc);
        }
    }
    // rails of the gallery towards the naves
    for (zz, inwards) in [(z0, 0.3), (z1, -0.3)] {
        railing(
            m,
            v3(x(0), p.gallery, zz + inwards),
            v3(x0 - 0.3, p.gallery, zz + inwards),
            1.1,
        );
        railing(
            m,
            v3(x1 + 0.3, p.gallery, zz + inwards),
            v3(x(nx), p.gallery, zz + inwards),
            1.1,
        );
    }
    for (xx, o) in [(x0, -0.3), (x1, 0.3)] {
        let first = (0..=nz).map(z).find(|v| *v < p.back - 0.4).unwrap_or(z0);
        if first > z0 + 1.0 {
            railing(
                m,
                v3(xx + o, p.gallery, first),
                v3(xx + o, p.gallery, z0 + 0.3),
                1.1,
            );
        }
        railing(
            m,
            v3(xx + o, p.gallery, z1 - 0.3),
            v3(xx + o, p.gallery, z(nz)),
            1.1,
        );
    }
    // giant columns cast round the posts of the rotunda, entablature, ceiling with its panels
    let eh = 7.0 * p.f;
    let col = staff_column(
        m,
        &Shaft {
            order: Order::Corinthian,
            d: 1.75,
            height: foot - eh - floor,
            filled: 0.0,
            flutes: 24,
        },
    );
    for i in 0..count {
        let at = c + dir(i) * r;
        if at.z < p.porch - 0.9 {
            set_column(
                m,
                &col,
                v3(at.x, floor, at.z),
                TAU * (i as f64 + 0.5) / count as f64,
            );
        }
    }
    // round wall behind them, an arch in every bay
    let far = r + 1.15;
    let bay = 2.0 * far * (TAU / 32.0).tan();
    let mut part = BuildingModel::default();
    part.tint = tone::INNER;
    let wide = bay * 0.30;
    arch_wall(
        &mut part,
        [-bay * 0.5, bay * 0.5],
        [floor, foot - eh * 0.4],
        0.0,
        0.3,
        0.0,
        floor + 9.6,
        wide,
        0.42,
        15,
    );
    for i in 0..count {
        let a = TAU * i as f64 / count as f64;
        let at = c + v3(a.sin(), 0.0, a.cos()) * far;
        if at.z < p.porch - 3.0 {
            repeat(m, &part, &[(at, a + std::f64::consts::PI)]);
        }
    }
    // flat ceiling from the wall to the entablature
    for i in 0..count {
        let g = |k: usize| TAU * k as f64 / 16.0 + TAU / 32.0;
        let to = |k: usize, q: f64| c + v3(g(k).sin() * q, foot - eh * 0.42, g(k).cos() * q);
        m.tint = tone::INNER;
        let q = far / (TAU / 32.0).cos();
        m.once(
            sheet(
                &[to(i, r - 0.4), to(i + 1, r - 0.4)],
                &[to(i, q), to(i + 1, q)],
                0.05,
            ),
            STAFF,
        );
    }
    let ring: Vec<DVec3> = (0..64)
        .map(|i| {
            let a = -TAU * f64::from(i) / 64.0;
            c + v3(a.cos() * (a_r(r)), foot - eh, -a.sin() * (a_r(r)))
        })
        .collect();
    entab(
        m,
        &ring,
        true,
        &Entab {
            architrave: eh * 0.3,
            frieze: eh * 0.3,
            cornice: eh * 0.4,
            projection: 0.7,
            d: 1.4,
            back: 1.0,
            dentils: true,
            brackets: 0.0,
            crown: Crown::Plain,
            cast: 3.4,
        },
    );
    let rows = 9;
    for i in 0..rows {
        let (t0, t1) = (
            f64::from(i) / f64::from(rows),
            f64::from(i + 1) / f64::from(rows),
        );
        // every row steps in, as sunk panels do
        let mut q: Vec<DVec2> = (0..=3)
            .map(|k| vault(t0 + (t1 - t0) * f64::from(k) / 3.0) - v2(0.32, 0.0))
            .collect();
        if i == 0 {
            // upright band behind the entablature, in front of the feet of the ribs
            q.insert(0, v2(q[0].x, foot - 0.02));
        }
        let mut o: Vec<DVec2> = q.iter().map(|q| *q + v2(0.05, 0.05)).collect();
        o.reverse();
        q.extend(o);
        m.tint = tone::INNER;
        drum(m, c, &q, 3.0, STAFF);
    }
    m.tint = tone::INNER;
    let sunk = m.shape(field(2.9, 1.0, 0.14), STAFF);
    for i in 0..32 {
        let a = TAU * (f64::from(i) + 0.5) / 32.0;
        let q = vault(0.055) - v2(0.32, 0.0);
        m.stand(
            sunk,
            c + v3(a.sin() * q.x, q.y, a.cos() * q.x) * v3(0.995, 1.0, 0.995),
            a + std::f64::consts::PI,
        );
    }
    m.tint = 0.0;
    let ring = vec![
        v2(-p.half, p.south),
        v2(p.half, p.south),
        v2(p.half, p.north),
        v2(-p.half, p.north),
    ];
    m.storeys = vec![
        Storey {
            outline: ring.clone(),
            holes: vec![],
            elevation: 0.0,
            height: p.gallery,
        },
        Storey {
            outline: ring,
            holes: vec![vec![
                v2(x(0), z1),
                v2(x(0), z0),
                v2(x(nx), z0),
                v2(x(nx), z1),
            ]],
            elevation: p.gallery,
            height: s.dome - p.gallery,
        },
    ];
    Ok(())
}

/// Face of the entablature of the rotunda, for posts at `r`.
fn a_r(r: f64) -> f64 {
    r - 0.62
}

/// Upright sheet between two places, from their height to `top`.
fn sheet_up(at: [DVec3; 2], top: [f64; 2]) -> crate::building_pieces::PieceMesh {
    let d = (at[1] - at[0]).normalize_or(DVec3::X).cross(DVec3::Y) * 0.02;
    let up = |i: usize| v3(at[i].x, top[i], at[i].z);
    let (a, b) = (
        [at[0] - d, at[1] - d, up(1) - d, up(0) - d],
        [at[0] + d, at[1] + d, up(1) + d, up(0) + d],
    );
    let mut m = skin(&[a.to_vec(), b.to_vec()], true);
    join(&mut m, &fan_lid(&a, -d.normalize()));
    join(&mut m, &fan_lid(&b, d.normalize()));
    crate::roman_arch::outward(m)
}
