// SPDX-License-Identifier: MPL-2.0
//! The inside of the Administration Building, 1893: steel frame, offices, vestibules and the
//! rotunda under two domes (`foreplay-polyamour::fair_administration_frame`).
//!
//! Licensed under `MPL-2.0`.
//!
//! PUBLISHED: an eight-sided rotunda 120 ft across; an inner dome 188 ft high ("Official Guide
//! during construction" and Rand, McNally's advance guide; others say 200 ft) with an eye 50 ft
//! wide, through which the light of the outer dome falls, and round it a painting 40 ft high
//! (W. L. Dodge); doors 50 ft high and 37 ft wide; four pavilions with offices; about 700 tons of
//! structural steel. ESTIMATES: arches of the rotunda as wide as the doors, heights of its two
//! storeys, all ornament, floors at the bars of the great windows, every post and girder.
//! MISSING: the painting itself, the inscribed tablets, stairs and lifts, partitions of the
//! offices, furniture.

use crate::building_model::{BuildingModel, Storey};
use crate::classical::*;
use crate::classical_column::stand_column;
use crate::fair_court_administration::{AdministrationSpec, octagon, swell_line};
use crate::fair_court_agriculture::drum;
use crate::fair_court_halls::sheet;
use crate::fair_court_kit::*;
use crate::fair_frame::Works;
use crate::iron_glass::railing;
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

/// Half the angle of one side of the octagon.
const HALF: f64 = FRAC_PI_4 * 0.5;
/// Rows of posts in the pavilions, in feet from the middle of the building.
const ROWS: [f64; 5] = [48.7, 71.0, 85.5, 113.0, 126.2];
/// Middle of the ring of posts round the rotunda.
const RING: f64 = 62.9;
/// Face of the rotunda's wall, foot of its dome, and the arches (radius, springing).
const FACE: f64 = 60.0;
const DOME: f64 = 124.0;
/// Floors of the offices.
const FLOORS: [f64; 4] = [14.8, 27.6, 41.6, 57.0];
const ARCH: [f64; 2] = [18.4, 31.5];

/// Height of the inner dome at the radius `r`, both in feet.
fn vault_line(t: f64) -> DVec2 {
    // an ellipse through the foot and the edge of the eye at 188 ft
    let eye: f64 = 25.0;
    let b = (188.0 - DOME) / (1.0 - (eye / FACE).powi(2)).sqrt();
    let last = (eye / FACE).acos();
    v2(FACE * (last * t).cos(), DOME + b * (last * t).sin())
}

fn eighths() -> Vec<(DVec3, f64)> {
    (0..8)
        .map(|i| (DVec3::ZERO, FRAC_PI_4 * f64::from(i)))
        .collect()
}

/// Plaster of the rotunda and of the four vestibules.
pub(crate) fn rotunda(m: &mut BuildingModel, s: &AdministrationSpec) {
    let f = s.side / 260.0;
    let z = -FACE * f;
    let w = FACE * HALF.tan() * f;
    let [r, spring] = ARCH.map(|v| v * f);
    // one side, looking to the middle; the plain ones lie on the corners of the building
    let side = |open: bool| {
        let mut m = BuildingModel {
            bears: false,
            ..Default::default()
        };
        m.tint = tone::INNER;
        arch_wall(
            &mut m,
            [-w, w],
            [0.0, 57.2 * f],
            z,
            0.35,
            0.0,
            spring,
            r,
            1.6 * f,
            21,
        );
        let q = m.shape(field(3.2 * f, 17.0 * f, 0.14), STAFF);
        for e in [-1.0, 1.0] {
            m.stand(q, v3(e * (w - 2.3 * f), 20.0 * f, z), 0.0);
        }
        // reveal of the arch
        let deep = if open { 2.0 * f } else { 8.0 * f };
        let at = |u: f64, v: f64, d: f64| {
            let a = PI * (1.0 - u);
            v3(
                (r + d) * a.cos(),
                spring + (r + d) * a.sin(),
                z - 0.35 - deep * (1.0 - v),
            )
        };
        crate::roman_arch::vault_web(&mut m, &at, [13, 1], 0.12, None, 3, false, STAFF);
        for e in [-1.0f64, 1.0] {
            tiles(
                &mut m,
                v3((e * r).min(e * (r + 0.12)), 0.0, z - 0.35 - deep),
                v3((e * r).max(e * (r + 0.12)), spring, z - 0.35),
                v3(1.0, 2.0, 2.6),
                STAFF,
            );
        }
        m.tint = tone::CARVED;
        let c = cartouche(&mut m, 4.6 * f, 5.4 * f);
        m.stand(c, v3(0.0, spring + r + 1.2 * f, z + 0.12), 0.0);
        let g = garland(&mut m, 7.0 * f, 1.8 * f);
        for e in [-1.0, 1.0] {
            m.stand(g, v3(e * 15.6 * f, spring + r + 0.8 * f, z), 0.0);
        }
        // upper storey between pilasters
        m.tint = tone::INNER;
        let (y0, y1) = (66.0 * f, 116.4 * f);
        if open {
            arch_wall(
                &mut m,
                [-w, w],
                [y0, y1],
                z,
                0.3,
                0.0,
                93.0 * f,
                9.0 * f,
                1.5 * f,
                15,
            );
            sash(
                &mut m,
                v3(0.0, y0 + 0.3, z - 0.25),
                18.0 * f,
                36.0 * f - 0.3,
                [6, 9],
                0.08,
                true,
            );
        } else {
            sheets(&mut m, [-w, w], [y0, y1], z, 0.3, &[], v2(2.6, 1.5), 0.003);
            let q = m.shape(field(17.0 * f, 24.0 * f, 0.30), STAFF);
            m.stand(q, v3(0.0, 86.0 * f, z), 0.0);
            m.tint = tone::CARVED;
            let c = cartouche(&mut m, 7.0 * f, 8.6 * f);
            m.stand(c, v3(0.0, 106.0 * f, z + 0.08), 0.0);
            let g = garland(&mut m, 14.0 * f, 3.0 * f);
            m.stand(g, v3(0.0, 95.0 * f, z), 0.0);
            m.tint = tone::INNER;
        }
        let p = staff_pilaster(&mut m, Order::Corinthian, 4.0 * f, 0.9 * f, y1 - y0, 7, 0.0);
        for x in [-w + 2.4 * f, -13.2 * f, 13.2 * f, w - 2.4 * f] {
            stand_column(&mut m, &p, v3(x, y0, z), 0.0, DVec3::ONE);
        }
        // rail of the gallery on the lower cornice
        let g = FACE * f - 1.1;
        let x = g * HALF.tan();
        railing(&mut m, v3(-x, 66.0 * f, -g), v3(x, 66.0 * f, -g), 1.1);
        // soffit from the eight sides to the round dome
        for i in 0..4 {
            let a = |k: i32| -HALF + HALF * 0.5 * f64::from(k);
            let to = |k: i32, q: f64| v3(a(k).sin() * q, (DOME + 0.05) * f, -a(k).cos() * q);
            let far = |k: i32| (FACE * f + 0.3) / a(k).cos();
            m.once(
                sheet(
                    &[to(i, (FACE - 1.6) * f), to(i + 1, (FACE - 1.6) * f)],
                    &[to(i, far(i)), to(i + 1, far(i + 1))],
                    0.05,
                ),
                STAFF,
            );
        }
        m
    };
    let e = eighths();
    let pick = |k: usize| -> Vec<(DVec3, f64)> { e.iter().skip(k).step_by(2).copied().collect() };
    repeat(m, &side(true), &pick(0));
    repeat(m, &side(false), &pick(1));
    // cornices look to the middle, so they run the other way round
    m.tint = tone::INNER;
    let ring = |y: f64| -> Vec<DVec3> { octagon(FACE * f, y).into_iter().rev().collect() };
    for (y, h) in [(57.0, 9.0), (116.2, 7.8)] {
        let e = Entab {
            back: 0.35,
            projection: h * 0.34 * f,
            brackets: 0.0,
            cast: 3.4,
            ..Entab::corinthian(h * f, 4.0 * f)
        };
        entab(m, &ring(y * f), true, &e);
    }
    m.bears = false;
    // the inner dome: five rows of sunk panels, then the broad band of the painting
    let rows = 10;
    let quarter = |m: &mut BuildingModel, c: DVec3, q: &[DVec2]| drum(m, c, q, 2.9, STAFF);
    for i in 0..rows {
        let t = |k: f64| (f64::from(i) + k) / f64::from(rows);
        let mut q: Vec<DVec2> = (0..=3)
            .map(|k| vault_line(t(f64::from(k) / 3.0)) * f)
            .collect();
        let mut o: Vec<DVec2> = q.iter().map(|q| *q + v2(0.05, 0.06)).collect();
        o.reverse();
        q.extend(o);
        m.tint = tone::INNER;
        quarter(m, DVec3::ZERO, &q);
    }
    for i in 0..5 {
        let (a, b) = (
            vault_line(f64::from(i) / 10.0) * f,
            vault_line(f64::from(i + 1) / 10.0) * f,
        );
        let mid = (a + b) * 0.5;
        let lean = (a.x - b.x).atan2(b.y - a.y);
        let n = 32;
        let wide = std::f64::consts::TAU * b.x / f64::from(n) - 0.9 * f;
        let q = m.shape(field(wide, a.distance(b) - 0.9 * f, 0.22), STAFF);
        for k in 0..n {
            let g = std::f64::consts::TAU * (f64::from(k) + 0.5) / f64::from(n);
            // stands on the shell, facing in and down
            let turn =
                bevy_math::DMat3::from_rotation_y(g + PI) * bevy_math::DMat3::from_rotation_x(lean);
            let sag = 0.5 * mid.x * (1.0 - (PI / f64::from(n)).cos());
            m.place(
                q,
                v3(g.sin() * (mid.x - sag), mid.y, g.cos() * (mid.x - sag)),
                turn,
                DVec3::ONE,
            );
        }
    }
    // mouldings at the foot of the painting and round the eye
    let bead = |m: &mut BuildingModel, p: DVec2, k: f64| {
        drum(
            m,
            DVec3::ZERO,
            &[
                p + v2(0.05, -0.30 * k),
                p + v2(-0.16 * k, -0.22 * k),
                p + v2(-0.24 * k, 0.0),
                p + v2(-0.16 * k, 0.22 * k),
                p + v2(0.05, 0.30 * k),
            ],
            2.6,
            STAFF,
        );
    };
    bead(m, vault_line(0.5) * f, 1.0);
    let eye = vault_line(1.0) * f;
    drum(
        m,
        DVec3::ZERO,
        &[
            eye + v2(0.35, -0.02),
            eye + v2(0.1, -0.22),
            eye + v2(-0.28, -0.20),
            eye + v2(-0.34, 0.0),
            eye + v2(-0.20, 0.55),
            eye + v2(0.35, 0.55),
        ],
        2.4,
        STAFF,
    );

    // ---- vestibules: coffered barrels from the doors to the rotunda ----
    let mut v = BuildingModel {
        bears: false,
        ..Default::default()
    };
    v.tint = tone::INNER;
    let (z0, z1) = ((FACE + 2.0) * f + 0.35, 122.0 * f - 3.75);
    let at = |u: f64, t: f64, d: f64| {
        let a = PI * (1.0 - u);
        v3(
            (r + d) * a.cos(),
            spring + (r + d) * a.sin(),
            z0 + (z1 - z0) * t,
        )
    };
    let coffer = crate::roman_arch::Coffer {
        steps: 2,
        rib: 0.16,
        deep: 0.16,
        lean: 0.0,
    };
    crate::roman_arch::vault_web(&mut v, &at, [13, 6], 0.24, Some(coffer), 3, false, STAFF);
    let imp = [
        v2(0.0, 0.0),
        v2(0.06, 0.04),
        v2(0.06, 0.35),
        v2(0.17, 0.46),
        v2(0.20, 0.60),
        v2(0.24, 0.62),
        v2(0.24, 0.70),
    ];
    for e in [-1.0f64, 1.0] {
        let x = e * r;
        tiles(
            &mut v,
            v3(x.min(x + e * 0.2), 0.0, z0),
            v3(x.max(x + e * 0.2), spring, z1),
            v3(1.0, 1.9, 2.4),
            STAFF,
        );
        // `rail` faces to the right of its way
        let ends = if e > 0.0 { [z0, z1] } else { [z1, z0] };
        rail(
            &mut v,
            &ends.map(|z| v3(x, spring - 0.7, z)),
            false,
            &solid(&imp, 0.02),
            3.0,
        );
        let n = 4;
        let len = (z1 - z0) / f64::from(n);
        let q = v.shape(field(len - 2.6 * f, 19.0 * f, 0.2), STAFF);
        for i in 0..n {
            v.stand(
                q,
                v3(x, 15.5 * f, z0 + len * (f64::from(i) + 0.5)),
                -e * FRAC_PI_2,
            );
        }
    }
    let quarters: Vec<_> = pick(0);
    repeat(m, &v, &quarters);

    // ---- halls behind the diagonal arches: galleries of the offices look into them ----
    let mut l = BuildingModel {
        bears: false,
        ..Default::default()
    };
    l.tint = tone::INNER;
    // the hall is a square cut off by the arch: its sides start behind the reveal
    let (a, edge, b) = (34.6 * f, 47.6 * f, 69.9 * f);
    tiles(
        &mut l,
        v3(a - 0.12, 0.0, 60.0 * f),
        v3(a, 53.4 * f, b),
        v3(1.0, 1.9, 2.6),
        STAFF,
    );
    tiles(
        &mut l,
        v3(60.0 * f, 0.0, a - 0.12),
        v3(b, 53.4 * f, a),
        v3(2.6, 1.9, 1.0),
        STAFF,
    );
    let half = (b - edge) * 0.5;
    let marks = [0.0, FLOORS[0], FLOORS[1], FLOORS[2], 53.4].map(|y| y * f);
    // a wall with an arch on every floor, facing +Z; the plain part lies on the side `e`
    let wall = |e: f64| {
        let mut wall = BuildingModel {
            bears: false,
            ..Default::default()
        };
        wall.tint = tone::INNER;
        let blank = [
            (e * half).min(e * (half + edge - a)),
            (e * half).max(e * (half + edge - a)),
        ];
        let line = [blank[0].min(-half), blank[1].max(half)];
        for i in 0..4 {
            let (y0, y1) = (marks[i], marks[i + 1]);
            let r = 5.4 * f;
            arch_wall(
                &mut wall,
                [-half, half],
                [y0, y1],
                0.0,
                0.14,
                0.0,
                y0 + (y1 - y0) * 0.88 - 1.0 * f - r,
                r,
                1.0 * f,
                13,
            );
            sheets(
                &mut wall,
                blank,
                [y0, y1],
                0.0,
                0.14,
                &[],
                v2(2.2, 1.5),
                0.003,
            );
            for x in [-half + 2.4 * f, half - 2.4 * f] {
                let q = field(2.8 * f, (y1 - y0) * 0.60, 0.10);
                wall.once(
                    crate::building_trim::shifted(q, v3(x, (y0 + y1) * 0.5, 0.0)),
                    STAFF,
                );
            }
            let q = field(8.6 * f, (y1 - y0) * 0.66, 0.16);
            wall.once(
                crate::building_trim::shifted(
                    q,
                    v3((blank[0] + blank[1]) * 0.5, (y0 + y1) * 0.5, 0.0),
                ),
                STAFF,
            );
            if i > 0 {
                let belt = [
                    v2(0.0, 0.0),
                    v2(0.06, 0.03),
                    v2(0.06, 0.18),
                    v2(0.18, 0.28),
                    v2(0.18, 0.38),
                ];
                rail(
                    &mut wall,
                    &[v3(line[0], y0 - 0.38, 0.0), v3(line[1], y0 - 0.38, 0.0)],
                    false,
                    &solid(&belt, 0.02),
                    3.4,
                );
            }
        }
        wall
    };
    let mid = (edge + b) * 0.5;
    repeat(&mut l, &wall(1.0), &[(v3(mid, 0.0, b), PI)]);
    repeat(&mut l, &wall(-1.0), &[(v3(b, 0.0, mid), -FRAC_PI_2)]);
    let n = 16;
    let d = (b - a) / f64::from(n);
    let plate = l.shape(
        crate::building_trim::soft_box(
            v3(-d * 0.5, 0.0, -d * 0.5),
            v3(d * 0.5, 0.06, d * 0.5),
            0.0,
        ),
        STAFF,
    );
    for i in 0..n {
        for k in 0..n {
            let at = |i: i32| a + d * (f64::from(i) + 0.5);
            if (at(i) + at(k)) / 2f64.sqrt() > 66.4 * f {
                l.stand(plate, v3(at(i), 53.4 * f - 0.06, at(k)), 0.0);
            }
        }
    }
    repeat(m, &l, &quarters);
}

/// The steel frame and the floors on it.
pub(crate) fn frame(m: &mut BuildingModel, s: &AdministrationSpec) {
    let f = s.side / 260.0;
    let g = |x: f64, y: f64, z: f64| v3(x, y, z) * f;
    let t = HALF.tan();
    let roof = s.parapet / f - 0.02 / f - 0.45 / f;
    let walk = s.column_foot / f - 0.40 / f;
    let top = s.second_top / f - 0.12 / f;
    let base = s.drum_top / f;
    let over = 62.0;

    // ---- one of eight sides of the ring: lower posts beside the arch, upper ones on a girder ----
    let mut eighth = BuildingModel::default();
    {
        let mut w = Works::new(&mut eighth);
        let at = |u: f64, y: f64| g(RING * t * u, y, RING);
        let low = 21.0 / (RING * t);
        w.post(at(-1.0, 0.0), over * f, 0.46);
        for u in [-low, low] {
            w.post(at(u, 0.0), over * f, 0.42);
        }
        for q in [[-1.0, -low], [-low, low], [low, 1.0]] {
            w.girder(at(q[0], over), at(q[1], over), 1.3, 0.36);
        }
        let ups = [-1.0, -0.36, 0.36, 1.0];
        for u in &ups[..3] {
            w.post(at(*u, over), base * f, 0.40);
        }
        for q in ups.windows(2) {
            for (y, d) in [
                (roof, 0.7),
                (walk, 0.6),
                (DOME - 1.2, 0.7),
                (top, 0.8),
                (150.0, 0.5),
                (base, 0.8),
            ] {
                w.girder(at(q[0], y), at(q[1], y), d, 0.26);
            }
        }
        // ribs of the outer dome under the lines of its bronze ribs
        let shell = swell_line(s);
        let n = shell.len();
        for u in &ups[..3] {
            let k = (1.0 + (t * u).powi(2)).sqrt();
            let dir = v3(t * u, 0.0, 1.0) / k;
            let foot = RING * f;
            let mut outer = vec![v2(0.02, s.drum_top)];
            let mut inner = vec![v2(0.9, s.drum_top)];
            for q in &shell {
                let o = (q[0].x).min(foot + 0.05);
                outer.push(v2((foot - o) * k, q[0].y));
                inner.push(v2((foot - q[1].x) * k, q[1].y));
            }
            let reach = outer[n].x;
            w.rib(dir * foot * k, -dir, [&outer, &inner], 0.34, reach + 0.01);
        }
        for q in &shell {
            let r = q[0].x.min(RING * f + 0.05);
            for u in ups.windows(2) {
                w.girder(
                    v3(r * t * u[0], q[0].y, r),
                    v3(r * t * u[1], q[0].y, r),
                    0.32,
                    0.16,
                );
            }
        }
        // light ribs of the inner dome on a ring of their own
        let c = |k: i32| f64::from(k) * HALF / 1.5 - HALF;
        let foot = 61.7 * f;
        let round = |a: f64, r: f64, y: f64| v3(a.sin() * r, y, a.cos() * r);
        let line: Vec<DVec2> = (0..=6)
            .map(|i| vault_line(f64::from(i) / 6.0) * f)
            .collect();
        let normal = |i: usize| {
            let (a, b) = (line[i.max(1) - 1], line[(i + 1).min(6)]);
            v2(b.y - a.y, a.x - b.x).normalize()
        };
        let outer: Vec<DVec2> = (0..7)
            .map(|i| {
                let q = line[i] + normal(i) * 0.85;
                v2(foot - q.x, q.y)
            })
            .collect();
        let inner: Vec<DVec2> = (0..7)
            .map(|i| {
                let q = line[i] + normal(i) * 0.22;
                v2(foot - q.x, q.y)
            })
            .collect();
        for k in 0..3 {
            let a = c(k);
            let dir = v3(a.sin(), 0.0, a.cos());
            w.rib(dir * foot, -dir, [&outer, &inner], 0.26, 1.0e3);
            for q in &outer {
                w.girder(
                    round(a, foot - q.x, q.y),
                    round(c(k + 1), foot - q.x, q.y),
                    0.3,
                    0.14,
                );
            }
            // brackets from the great posts
            let u = ups[k as usize];
            for y in [outer[0].y, outer[1].y] {
                let r = if y > outer[0].y {
                    foot - outer[1].x
                } else {
                    foot - outer[0].x
                };
                w.girder(round(a, r, y), v3(RING * t * u * f, y, RING * f), 0.4, 0.2);
            }
        }
    }
    repeat(m, &eighth, &eighths());

    // ---- one quarter: a pavilion with its offices and the arm before it ----
    let mut q = BuildingModel::default();
    let floors = FLOORS;
    {
        let mut w = Works::new(&mut q);
        // window piers: the second row stands aside at the fronts
        let post = |i: usize, j: usize| -> DVec2 {
            let (mut x, mut z) = (ROWS[i], ROWS[j]);
            if j == 4 && i == 1 {
                x = 62.0;
            }
            if i == 4 && j == 1 {
                z = 62.0;
            }
            v2(x, z)
        };
        for i in 0..5 {
            for j in 0..5 {
                if i + j > 0 {
                    let p = post(i, j);
                    w.post(g(p.x, 0.0, p.y), roof * f, 0.38);
                }
            }
        }
        let levels: Vec<f64> = floors.iter().map(|y| y - 0.36 / f).chain([roof]).collect();
        for (n, &y) in levels.iter().enumerate() {
            for j in 0..5 {
                for i in 0..4 {
                    // the hall behind the diagonal arch is open up to the fourth floor
                    let hall = j == 0 && i == 0;
                    if hall {
                        continue;
                    }
                    w.girder(
                        g(ROWS[i], y, ROWS[j]),
                        g(ROWS[i + 1], y, ROWS[j]),
                        0.6,
                        0.22,
                    );
                    w.girder(
                        g(ROWS[j], y, ROWS[i]),
                        g(ROWS[j], y, ROWS[i + 1]),
                        0.6,
                        0.22,
                    );
                }
            }
            if n >= 3 {
                // over the hall, to the ring
                let z = RING * 2f64.sqrt() - ROWS[0];
                w.girder(g(ROWS[0], y, ROWS[1]), g(ROWS[0], y, z), 0.6, 0.22);
                w.girder(g(ROWS[1], y, ROWS[0]), g(z, y, ROWS[0]), 0.6, 0.22);
                if n == 3 {
                    for e in [0, 1] {
                        let (a, b) = (g(ROWS[0], y, z), g(z, y, ROWS[0]));
                        if e == 0 {
                            w.girder(a, b, 0.6, 0.26);
                            // ends of that girder on the posts beside the arch
                            let low = 21.0;
                            let p =
                                |u: f64| g((RING + u) / 2f64.sqrt(), y, (RING - u) / 2f64.sqrt());
                            w.girder(a, p(-low), 0.6, 0.26);
                            w.girder(b, p(low), 0.6, 0.26);
                        }
                    }
                }
            }
        }
        // arm between two pavilions
        let arm = [71.0, 85.5, 113.0, 119.2];
        for e in [-1.0, 1.0] {
            for z in arm {
                w.post(g(e * 21.0, 0.0, z), roof * f, 0.38);
            }
            let zs = [RING, 71.0, 85.5, 113.0, 119.2];
            for z in zs.windows(2) {
                w.girder(g(e * 21.0, roof, z[0]), g(e * 21.0, roof, z[1]), 0.7, 0.24);
            }
            for z in [71.0, 85.5, 113.0] {
                w.girder(g(e * 21.0, roof, z), g(e * ROWS[0], roof, z), 0.7, 0.24);
            }
        }
        for z in arm {
            let deep = if z == 85.5 { 1.25 } else { 0.7 };
            w.girder(g(-21.0, roof, z), g(21.0, roof, z), deep, 0.3);
        }
        // second storey: a post in every column
        let (y0, z) = (roof, 85.5);
        let mut xs: Vec<f64> = (0..8).map(|i| (f64::from(i) - 3.5) * 11.0).collect();
        xs.insert(0, -ROWS[0]);
        xs.push(ROWS[0]);
        for &x in &xs {
            w.post(g(x, y0, z), top * f, 0.34);
            // to the ring round the rotunda
            let end = if x.abs() <= RING * t {
                RING
            } else {
                RING * 2f64.sqrt() - x.abs()
            };
            for (y, d) in [(walk, 0.5), (top, 0.7)] {
                w.girder(g(x, y, z), g(x, y, end), d, 0.2);
            }
        }
        for x in xs.windows(2) {
            for (y, d) in [(walk, 0.5), (top, 0.7)] {
                w.girder(g(x[0], y, z), g(x[1], y, z), d, 0.2);
            }
        }
        // the open corner with its small dome
        for (x, z) in [
            (48.7, 64.0),
            (64.0, 48.7),
            (58.7, 71.0),
            (71.0, 58.7),
            (71.0, 71.0),
        ] {
            w.post(g(x, y0, z), top * f, 0.32);
        }
        for (y, d) in [(walk, 0.5), (top, 0.7)] {
            for (a, b) in [((48.7, 71.0), (58.7, 71.0)), ((58.7, 71.0), (71.0, 71.0))] {
                w.girder(g(a.0, y, a.1), g(b.0, y, b.1), d, 0.2);
                w.girder(g(a.1, y, a.0), g(b.1, y, b.0), d, 0.2);
            }
        }
        let c = 60.55;
        let y2 = s.second_top;
        w.cage(
            v3(c * f, 0.0, c * f),
            0.0,
            &[-11.85 * f, 0.0, 10.45 * f],
            &[-11.85 * f, 0.0, 10.45 * f],
            &[y2 - 0.12, y2 + 12.3 * f],
            0.26,
        );

        // joists and boards of the offices
        for (n, &y) in floors.iter().enumerate() {
            for i in 0..4 {
                for j in 0..4 {
                    if n < 3 && i == 0 && j == 0 {
                        continue;
                    }
                    w.boards(
                        [ROWS[i], ROWS[i + 1]].map(|v| v * f),
                        [ROWS[j], ROWS[j + 1]].map(|v| v * f),
                        y * f,
                        0.30,
                    );
                }
            }
        }
        w.m.bears = false;
        for &y in &floors[..3] {
            let k = 0.3 / f;
            railing(
                w.m,
                g(ROWS[0], y, ROWS[1] + k),
                g(ROWS[1], y, ROWS[1] + k),
                1.1,
            );
            railing(
                w.m,
                g(ROWS[1] + k, y, ROWS[0]),
                g(ROWS[1] + k, y, ROWS[1]),
                1.1,
            );
        }
    }
    let quarters: Vec<(DVec3, f64)> = (0..4)
        .map(|i| (DVec3::ZERO, FRAC_PI_2 * f64::from(i)))
        .collect();
    repeat(m, &q, &quarters);

    let h = s.side * 0.5;
    let (a, b) = (h, s.second * 0.5);
    let plan = |h: f64| vec![v2(-h, -h), v2(h, -h), v2(h, h), v2(-h, h)];
    let hall: Vec<DVec2> = octagon(FACE * f, 0.0)
        .iter()
        .map(|p| v2(p.x, p.z))
        .collect();
    let marks = [
        0.0,
        floors[0] * f,
        floors[1] * f,
        floors[2] * f,
        floors[3] * f,
        s.parapet,
        s.second_top,
        s.drum_top,
        s.top,
    ];
    m.storeys = (0..8)
        .map(|i| Storey {
            outline: plan(if i < 5 { a } else { b }),
            holes: if i == 0 { vec![] } else { vec![hall.clone()] },
            elevation: marks[i],
            height: marks[i + 1] - marks[i],
        })
        .collect();
}
