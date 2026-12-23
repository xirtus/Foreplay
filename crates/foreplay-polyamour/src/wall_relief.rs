// SPDX-License-Identifier: MPL-2.0
//! Depth for walls: sunk panels with coloured inlay, strips, brackets and galleries
//! (`foreplay-polyamour::wall_relief`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A wall reads as flat when nothing on it is deep enough to throw a shadow at the distance it is
//! seen from. These parts dress any straight wall [`Cell`], from marble churches to mosques.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{frame_ring, join, plate, soft_box};
use crate::classical::{v2, v3};
use crate::classical_wall::Hole;
use crate::gothic::{Pointed, cell_turn, cornice, parapet, side_turn, string_course};
use crate::roman_arch::Cell;
use bevy_math::{DVec2, DVec3};
use std::f64::consts::FRAC_PI_2;

/// How the fields of [`coffers`] look.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CofferSpec {
    /// How far the frames stand out of the wall, in metres.
    pub depth: f64,
    pub stuff: Stuff,
    /// Tints of the broad and of the narrow inlaid band.
    pub inlay: [f32; 2],
    /// Pointed heads instead of square ones.
    pub pointed: bool,
    /// Strips between the fields, from the foot of the wall to its top.
    pub strips: bool,
}

impl CofferSpec {
    pub fn new(depth: f64, stuff: Stuff) -> Self {
        Self {
            depth,
            stuff,
            inlay: [1.0, 2.0],
            pointed: false,
            strips: true,
        }
    }
}

/// Outline of a field moved in by `e`, anticlockwise from its lower left corner.
fn field(w: f64, h: f64, e: f64, pointed: bool) -> Vec<DVec2> {
    let x = (w * 0.5 - e).max(0.01);
    let top = (h - e).max(e + 0.02);
    if !pointed || top - e < x * 2.6 {
        return vec![v2(-x, e), v2(x, e), v2(x, top), v2(-x, top)];
    }
    let arch = Pointed::equilateral(x * 2.0);
    let spring = top - arch.rise(0.0);
    let mut p = vec![v2(-x, e), v2(x, e)];
    p.extend(arch.line(0.0, 6).into_iter().map(|q| v2(q.x, q.y + spring)));
    p
}

/// The parts of `u` that no hole covers between the heights `y`.
pub fn free_of(u: [f64; 2], y: [f64; 2], holes: &[Hole], room: f64) -> Vec<[f64; 2]> {
    let mut cut: Vec<[f64; 2]> = holes
        .iter()
        .filter(|h| h.y[0] < y[1] && h.y[1] > y[0])
        .map(|h| [h.u[0] - room, h.u[1] + room])
        .collect();
    cut.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut out = Vec::new();
    let mut at = u[0];
    for c in cut {
        if c[0] - at > 0.05 {
            out.push([at, c[0].min(u[1])]);
        }
        at = at.max(c[1]);
    }
    if u[1] - at > 0.05 {
        out.push([at, u[1]]);
    }
    out
}

/// Fills a wall with `n[0]` by `n[1]` framed fields that keep clear of `holes`. Each has a moulded
/// frame, a band of the first inlay, an inner frame, a line of the second inlay and a lozenge.
pub fn coffers(
    m: &mut BuildingModel,
    c: &Cell,
    u: [f64; 2],
    y: [f64; 2],
    n: [u32; 2],
    holes: &[Hole],
    s: &CofferSpec,
) {
    let n = n.map(|n| n.max(1));
    let (w, h) = (
        (u[1] - u[0]) / f64::from(n[0]),
        (y[1] - y[0]) / f64::from(n[1]),
    );
    let was = (m.bears, m.tint);
    m.bears = false;
    let turn = cell_turn(c);
    let (d, b) = (s.depth, w.min(h) * 0.075);
    let gap = if s.strips {
        w.min(h) * 0.085
    } else {
        w.min(h) * 0.03
    };
    let line = |e: f64| field(w, h, gap + e, s.pointed);
    let mut plain = frame_ring(&line(0.0), b, -0.02, d, d * 0.45);
    join(
        &mut plain,
        &frame_ring(&line(b * 2.0), b * 0.7, -0.02, d * 0.72, d * 0.3),
    );
    let mut broad = frame_ring(&line(b), b, -0.02, d * 0.25, 0.004);
    let (lx, ly) = (w * 0.5 - gap - b * 4.6, h * 0.5 - gap - b * 4.6);
    let small = lx.min(ly).max(0.0);
    let mid = h * 0.5;
    if small > 0.06 {
        let k = v2(small * 0.62, (small * 1.1).min(ly) * 0.8);
        join(
            &mut broad,
            &plate(
                &[
                    v2(-k.x, mid),
                    v2(0.0, mid - k.y),
                    v2(k.x, mid),
                    v2(0.0, mid + k.y),
                ],
                -0.02,
                d * 0.22,
                0.01,
            ),
        );
    }
    let narrow =
        (small > 0.02).then(|| frame_ring(&line(b * 3.4), b * 0.45, -0.02, d * 0.18, 0.004));
    let shapes = [
        (Some(plain), was.1),
        (Some(broad), s.inlay[0]),
        (narrow, s.inlay[1]),
    ]
    .map(|(q, t)| (q.map(|q| m.shape(q, s.stuff)), t));
    for i in 0..n[0] {
        for j in 0..n[1] {
            let (x, y0) = (u[0] + w * (f64::from(i) + 0.5), y[0] + h * f64::from(j));
            if holes.iter().any(|o| {
                x + w * 0.45 > o.u[0]
                    && x - w * 0.45 < o.u[1]
                    && y0 < o.y[1] - 0.05
                    && y0 + h > o.y[0] + 0.05
            }) {
                continue;
            }
            for (q, t) in &shapes {
                if let Some(q) = q {
                    m.tint = *t;
                    m.place(*q, c.at(x, y0, 0.0), turn, DVec3::ONE);
                }
            }
        }
    }
    m.tint = was.1;
    if s.strips {
        let unit = m.shape(
            soft_box(v3(-0.5, 0.0, 0.0), v3(0.5, 1.0, 1.0), 0.02),
            s.stuff,
        );
        for i in 0..=n[0] {
            let x = u[0] + w * f64::from(i);
            for j in 0..n[1] {
                let span = [y[0] + h * f64::from(j), y[0] + h * f64::from(j + 1)];
                if holes.iter().any(|o| {
                    x > o.u[0] - gap && x < o.u[1] + gap && span[0] < o.y[1] && span[1] > o.y[0]
                }) {
                    continue;
                }
                m.place(
                    unit,
                    c.at(x, span[0], -0.02),
                    turn,
                    v3(gap * 1.5, h, d * 1.35 + 0.02),
                );
            }
        }
        for j in 1..n[1] {
            let at = y[0] + h * f64::from(j);
            for q in free_of(u, [at - 0.1, at + 0.1], holes, 0.1) {
                string_course(
                    m,
                    c,
                    q,
                    at - d * 0.6,
                    0.0,
                    &cornice(d * 2.0, d * 1.3),
                    2.6,
                    s.stuff,
                );
            }
        }
    }
    (m.bears, m.tint) = was;
}

/// One bracket as (out, up): a quarter hollow under a straight nose, `out` deep and `h` high.
fn bracket(out: f64, h: f64, w: f64) -> PieceMesh {
    let mut p = vec![v2(-0.05, 0.0), v2(out * 0.10, 0.0)];
    p.extend((0..=6).map(|i| {
        let a = FRAC_PI_2 * f64::from(i) / 6.0;
        v2(
            out * (0.12 + 0.80 * (1.0 - a.cos())),
            h * (0.10 + 0.58 * a.sin()),
        )
    }));
    p.extend([v2(out, h * 0.74), v2(out, h), v2(-0.05, h)]);
    plate(&p, -w * 0.5, w * 0.5, 0.02)
}

/// Gallery on brackets that stand `out` from the wall between the heights `y` and `y + h`: a
/// moulding, the brackets `pitch` apart with small arches between, the floor and a pierced parapet
/// `rail` high (none at 0).
#[allow(clippy::too_many_arguments)]
pub fn bracket_gallery(
    m: &mut BuildingModel,
    c: &Cell,
    u: [f64; 2],
    y: f64,
    h: f64,
    out: f64,
    pitch: f64,
    rail: f64,
    stuff: Stuff,
) {
    let len = u[1] - u[0];
    let n = (len / pitch).round().max(1.0);
    let w = len / n;
    let was = m.bears;
    m.bears = false;
    let b = m.shape(bracket(out, h, w * 0.30), stuff);
    let turn = side_turn(c.out());
    for i in 0..=n as u32 {
        m.place(b, c.at(u[0] + w * f64::from(i), y, 0.0), turn, DVec3::ONE);
    }
    // round arches from bracket to bracket under the front edge
    let r = w * 0.35;
    let foot = h * 0.98 - r;
    if foot > h * 0.3 {
        let mut p = vec![
            v2(w * 0.5, foot),
            v2(w * 0.5, h),
            v2(-w * 0.5, h),
            v2(-w * 0.5, foot),
        ];
        p.extend((0..=8).map(|i| {
            let a = std::f64::consts::PI * (1.0 - f64::from(i) / 8.0);
            v2(r * a.cos(), foot + r * a.sin() * 0.9)
        }));
        let arch = m.shape(plate(&p, out * 0.55, out * 0.90, 0.01), stuff);
        for i in 0..n as u32 {
            m.place(
                arch,
                c.at(u[0] + w * (f64::from(i) + 0.5), y, 0.0),
                cell_turn(c),
                DVec3::ONE,
            );
        }
    }
    m.bears = was;
    string_course(
        m,
        c,
        u,
        y - h * 0.18,
        0.0,
        &cornice(out * 0.22, h * 0.20),
        2.4,
        stuff,
    );
    string_course(
        m,
        c,
        u,
        y + h,
        0.0,
        &cornice(out * 1.14, h * 0.30 + 0.1),
        2.4,
        stuff,
    );
    if rail > 0.0 {
        parapet(m, c, u, y + h * 1.30 + 0.1, out - 0.12, rail, 4, stuff);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::roman_arch::volume6;

    #[test]
    fn wall_relief_keeps_clear_of_openings() {
        let c = Cell::flat(DVec3::ZERO, v3(20.0, 0.0, 0.0));
        let hole = Hole {
            u: [8.0, 12.0],
            y: [2.0, 9.0],
        };
        for pointed in [false, true] {
            let mut m = BuildingModel::default();
            coffers(
                &mut m,
                &c,
                [0.0, 20.0],
                [0.0, 12.0],
                [8, 3],
                &[hole],
                &CofferSpec {
                    pointed,
                    ..CofferSpec::new(0.3, Stuff::Marble)
                },
            );
            bracket_gallery(
                &mut m,
                &c,
                [0.0, 20.0],
                12.0,
                1.6,
                1.2,
                1.4,
                1.2,
                Stuff::Marble,
            );
            assert!(m.pieces.len() > 60);
            for s in &m.shapes {
                assert!(volume6(&s.lods[0].mesh) > 0.0, "inside out");
            }
            for b in m.boxes() {
                assert!(
                    !(b.center.x > 8.2
                        && b.center.x < 11.8
                        && b.center.y > 2.2
                        && b.center.y < 8.8),
                    "piece in the opening at {}",
                    b.center
                );
                assert!(b.center.z.abs() < 2.0);
            }
        }
        assert_eq!(
            free_of([0.0, 20.0], [3.0, 4.0], &[hole], 0.0),
            vec![[0.0, 8.0], [12.0, 20.0]]
        );
    }
}
