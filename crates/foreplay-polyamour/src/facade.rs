// SPDX-License-Identifier: MPL-2.0
//! Modelled wall bays for city buildings (`foreplay-polyamour::facade`).
//!
//! Licensed under `MPL-2.0`.
//!
//! One floor of one bay is designed once: the pier cut to its section, the panel under and over the
//! window with its relief, sill, head, sashes and panes. The same design comes out in two forms:
//!
//! - as pieces of one stuff each, for a building that is to come apart ([`bay_parts`]), and
//! - as a tile, all of it in one shape with three grades of detail, for the hundreds of buildings
//!   round it ([`Tiles::bay`]). A tile is a copy of the real thing without the faces nobody sees.
//!
//! A renderer tells the materials of a tile apart by `edge`, see [`Role`]. [`code`] packs the
//! stuffs and colours of a building into the piece's `tint`.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::{join, soft_box, sweep, tube};
use crate::skyline_kit::Mesher;
use bevy_math::{DMat3, DVec2, DVec3};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

/// What a face of a tile belongs to. A vertex holds `10 + role + wear` in `edge`, `wear` below 0.9.
/// Panes hold `20 + width in metres` instead, and in `uv` the place on the pane, x from -1 to 1 and
/// y from 0 to 1, in tiles and pieces alike, so that a renderer can put a room behind each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    Wall = 0,
    Trim = 1,
    Panel = 2,
    /// Sashes, mullions and doors.
    Frame = 3,
    /// Air conditioners, vents.
    Metal = 4,
    Awning = 5,
    Sign = 6,
    Glass = 7,
}

/// Section of the wall between two windows, from flat to deep.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PierCut {
    /// Square with worn arrises.
    Plain,
    /// Stepped forward twice, as on Art Deco shafts.
    Stepped,
    /// Three hollow flutes between fillets.
    Fluted,
    /// Precast fin, narrow in front, with slanting sides.
    Fin,
    /// Cast-iron half column between slim fillets.
    Column,
    /// Slim metal mullion with a flange in front.
    Mullion,
}

/// Relief of the panel between the windows of two floors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PanelCut {
    Plain,
    /// Upright reeds.
    Reeds,
    /// Folded chevrons, rising to the middle.
    Chevron,
    /// Sunk field with a moulded border.
    Coffer,
    /// Fan of rays rising from the sill, scalloped edge.
    Fan,
    /// Wreath and hanging swags.
    Swag,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HeadCut {
    None,
    /// Straight stone lintel.
    Lintel,
    /// Flat arch of fanned stones with a keystone.
    Jack,
    /// Moulded hood on two brackets.
    Hood,
    /// Round arch over the window with a carved field.
    Arch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WindowCut {
    /// Two sashes that slide past each other, the upper in front.
    Sash,
    /// Fixed lights in slim metal.
    Metal,
    /// A wide fixed pane between two narrow sashes.
    Chicago,
    /// Shop window with a stall board, transom lights and sign.
    Shop,
    /// Floor-high double door with side lights, under a sign.
    Door,
}

/// The design of a bay, its sizes aside.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Cut {
    pub pier: PierCut,
    pub panel: PanelCut,
    pub head: HeadCut,
    pub window: WindowCut,
    pub sill: bool,
}

impl Default for Cut {
    fn default() -> Self {
        Self {
            pier: PierCut::Plain,
            panel: PanelCut::Plain,
            head: HeadCut::Lintel,
            window: WindowCut::Sash,
            sill: true,
        }
    }
}

/// Sizes of a bay, metres. The wall face is z = 0, the middle of the bay x = 0, the floor y = 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bay {
    pub cut: Cut,
    pub width: f64,
    pub height: f64,
    pub window: DVec2,
    pub sill: f64,
    /// Thickness of the wall.
    pub depth: f64,
    /// From the face to the window.
    pub reveal: f64,
    /// Panels stand proud of (positive) or behind (negative) the face.
    pub panel_out: f64,
    pub lights: u32,
    pub rows: u32,
    /// 0 as built, 1 lower sash raised, 2 with an air conditioner, 3 blinds only (a second seed),
    /// for shops 1 and up with an awning.
    pub habit: u8,
}

/// Stuff and colour of each part of a tile in one number for `tint`, exact in an `f32`: ten
/// thousands the wall, thousands its colour, hundreds the trim, tens its colour, ones the glass
/// (0 dark, 1 blue, 2 bronze, 3 silver, 4 green), 5 more when the panels are metal instead of trim.
/// The numbers of the stuffs: 0 brick, 1 limestone, 2 concrete, 3 granite, 4 aluminium, 5 bronze,
/// 6 terracotta, 7 cast iron.
#[must_use]
pub fn code(wall: Stuff, colour: f32, trim: Stuff, trim_colour: f32, glass: f32) -> f32 {
    let n = |s: Stuff| match s {
        Stuff::Brick => 0.0,
        Stuff::Limestone => 1.0,
        Stuff::Concrete => 2.0,
        Stuff::Granite => 3.0,
        Stuff::Bronze => 5.0,
        Stuff::Terracotta => 6.0,
        Stuff::CastIron | Stuff::PaintedSteel => 7.0,
        _ => 4.0,
    };
    n(wall) * 10_000.0 + colour * 1000.0 + n(trim) * 100.0 + trim_colour * 10.0 + glass
}

fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

/// Box from `lo` to `hi`; `shut` with all six faces, else without its back.
fn slab(me: &mut Mesher, lo: DVec3, hi: DVec3, shut: bool) {
    for (axis, side) in [(0, 0), (0, 1), (1, 0), (1, 1), (2, 1), (2, 0)] {
        if !shut && axis == 2 && side == 0 {
            continue;
        }
        let mut n = DVec3::ZERO;
        n[axis] = if side == 1 { 1.0 } else { -1.0 };
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        let at = |a: f64, b: f64| {
            let mut p = if side == 1 { hi } else { lo };
            p[u] = a;
            p[v] = b;
            p
        };
        let q = [
            at(lo[u], lo[v]),
            at(hi[u], lo[v]),
            at(hi[u], hi[v]),
            at(lo[u], hi[v]),
        ]
        .map(|p| me.v(p, n, DVec2::new(p.x + p.z, p.y), 0.4));
        me.quad(q);
    }
}

/// Front of a pier from its left to its right foot, as (x, z).
fn pier_front(cut: PierCut, w: f64, level: u8) -> Vec<DVec2> {
    let h = w * 0.5;
    let half: Vec<(f64, f64)> = match cut {
        _ if level == 2 && !matches!(cut, PierCut::Fin | PierCut::Mullion | PierCut::Stepped) => {
            vec![(-h, 0.0)]
        }
        PierCut::Plain => vec![(-h, -0.012), (-h + 0.012, 0.0)],
        PierCut::Stepped => vec![
            (-h, 0.0),
            (-h * 0.66, 0.0),
            (-h * 0.64, 0.10),
            (-h * 0.32, 0.10),
            (-h * 0.30, 0.24),
        ],
        PierCut::Fluted => {
            let mut p = vec![(-h, 0.0), (-h * 0.84, 0.0), (-h * 0.82, 0.07)];
            let n = if level == 0 { 6 } else { 3 };
            for k in 0..=n {
                let a = PI * f64::from(k) / f64::from(n);
                p.push((
                    -h * 0.72 + h * 0.36 * (1.0 - a.cos()) * 0.5,
                    0.07 - 0.07 * a.sin(),
                ));
            }
            p.push((-h * 0.20, 0.07));
            let mid = h * 0.18;
            for k in 0..=n / 2 {
                let a = PI * f64::from(k) / f64::from(n);
                p.push((-mid * a.cos(), 0.07 - 0.07 * a.sin()));
            }
            p
        }
        PierCut::Fin => vec![(-h, -0.02), (-h * 0.42, 0.40), (-h * 0.34, 0.43)],
        PierCut::Column => {
            let n = if level == 0 { 7 } else { 3 };
            let mut p = vec![(-h, 0.0), (-h * 0.72, 0.0)];
            p.extend(
                (0..=n)
                    .map(|k| PI * 0.5 * f64::from(k) / f64::from(n))
                    .map(|a| (-h * 0.62 * a.cos(), 0.02 + h * 0.75 * a.sin())),
            );
            p
        }
        PierCut::Mullion => vec![
            (-h, 0.0),
            (-h * 0.35, 0.02),
            (-h * 0.35, 0.15),
            (-h, 0.16),
            (-h, 0.18),
        ],
    };
    let mut p: Vec<DVec2> = half.iter().map(|&(x, z)| DVec2::new(x, z)).collect();
    let back: Vec<DVec2> = p
        .iter()
        .rev()
        .filter(|q| q.x < -1e-9)
        .map(|q| DVec2::new(-q.x, q.y))
        .collect();
    p.extend(back);
    p
}

/// Wall between two windows, `x` from `x0`. `side` 0 whole, -1 only its left half, 1 its right.
fn pier(
    cut: PierCut,
    x: f64,
    w: f64,
    h: f64,
    depth: f64,
    side: i8,
    level: u8,
    shut: bool,
) -> PieceMesh {
    let mut me = Mesher::default();
    let mut p = pier_front(cut, w, level);
    if side != 0 {
        // cut at the middle, in the plane where the two halves meet
        let mut half: Vec<DVec2> = p
            .iter()
            .copied()
            .filter(|q| q.x * f64::from(side) > 1e-9)
            .collect();
        let z = p
            .iter()
            .filter(|q| q.x.abs() < w * 0.32)
            .map(|q| q.y)
            .fold(f64::MIN, f64::max);
        let mid = DVec2::new(
            0.0,
            if z == f64::MIN {
                0.0
            } else if cut == PierCut::Fluted {
                0.0
            } else {
                z
            },
        );
        if side < 0 {
            half.push(mid);
        } else {
            half.insert(0, mid);
        }
        p = half;
    }
    // jambs back to the inside
    if side <= 0 {
        p.insert(0, DVec2::new(p[0].x, -depth));
    }
    if side >= 0 {
        let e = p[p.len() - 1];
        p.push(DVec2::new(e.x, -depth));
    }
    let at = |q: DVec2, y: f64| v3(x + q.x, y, q.y);
    let smooth = matches!(cut, PierCut::Column | PierCut::Fluted);
    let nrm = |i: usize| {
        let d = (p[i + 1] - p[i]).normalize_or(DVec2::X);
        v3(-d.y, 0.0, d.x)
    };
    for i in 0..p.len() - 1 {
        let n = nrm(i);
        let soft = |j: Option<usize>| {
            j.filter(|j| smooth && *j + 1 < p.len())
                .map(nrm)
                .filter(|k| k.dot(n) > 0.75)
                .map_or(n, |k| (k + n).normalize())
        };
        let (n0, n1) = (soft(i.checked_sub(1)), soft(Some(i + 1)));
        let e = if n.z.abs() < 0.3 { 0.2 } else { 0.5 };
        let q = [
            me.v(at(p[i], 0.0), n0, DVec2::new(p[i].x, 0.0), e),
            me.v(at(p[i + 1], 0.0), n1, DVec2::new(p[i + 1].x, 0.0), e),
            me.v(at(p[i + 1], h), n1, DVec2::new(p[i + 1].x, h), e),
            me.v(at(p[i], h), n0, DVec2::new(p[i].x, h), e),
        ];
        me.quad(q);
    }
    if shut {
        let last = p.len() - 1;
        me.face(
            &[at(p[last], 0.0), at(p[0], 0.0), at(p[0], h), at(p[last], h)],
            0.5,
        );
        let mut flat = p.clone();
        flat.reverse();
        if crate::skyline_kit::signed_area(&flat) < 0.0 {
            flat.reverse();
        }
        for (y, ny) in [(0.0, -1.0), (h, 1.0)] {
            let ids: Vec<u32> = flat
                .iter()
                .map(|q| me.v(at(*q, y), DVec3::Y * ny, *q, 0.5))
                .collect();
            for t in crate::building_mesh::triangulate_region(std::slice::from_ref(&flat)) {
                me.tri(t.map(|i| ids[i as usize]));
            }
        }
    }
    me.done()
}

/// Height of the relief at a place of a panel `w` by `h`, `x` from its middle.
fn relief(cut: PanelCut, x: f64, y: f64, w: f64, h: f64) -> f64 {
    let (hw, m) = (w * 0.5, 0.09_f64.min(w * 0.1).min(h * 0.14));
    let edge = (hw - x.abs()).min(y).min(h - y);
    let inside = ((edge - m) / 0.03).clamp(0.0, 1.0);
    let step = |a: f64| (a / 0.02).clamp(0.0, 1.0);
    match cut {
        PanelCut::Plain => 0.0,
        PanelCut::Reeds => {
            let n = (w / 0.17).round().max(3.0);
            inside * (0.055 * ((x / w + 0.5) * n * PI).sin().abs() - 0.015)
        }
        PanelCut::Chevron => {
            let t = ((y - (hw - x.abs()) * 0.8) / 0.26).rem_euclid(1.0);
            inside * (0.06 * (1.0 - (t * 2.0 - 1.0).abs()) - 0.01)
        }
        PanelCut::Coffer => {
            // border, a hollow, and a raised field
            let hollow = inside * (1.0 - step(edge - m - 0.10));
            0.02 * step(edge - 0.02) - 0.07 * hollow - 0.03 * step(edge - m - 0.10)
        }
        PanelCut::Fan => {
            let (r, a) = (
                x.hypot(y - m) / (hw - m).min(h - 2.0 * m).max(0.2),
                x.atan2((y - m).max(1e-3)),
            );
            let ray = 0.5 + 0.5 * (a * 14.0).cos();
            let rim = 1.0 - 0.10 * (a * 14.0).cos().abs();
            inside
                * (if r < rim {
                    0.028 + 0.05 * ray * (r / rim).sqrt()
                } else {
                    0.0
                } + if r < 0.24 { 0.03 } else { 0.0 })
        }
        PanelCut::Swag => {
            let c = y - h * 0.56;
            let ring = 1.0 - ((x.hypot(c) - h * 0.2) / 0.05).abs().min(1.0);
            let s = (x.abs() - h * 0.2) / (hw - m - h * 0.2).max(0.1);
            let hang = h * 0.62 - h * 0.34 * (PI * s.clamp(0.0, 1.0)).sin();
            let cloth = if s > 0.0 && s < 1.0 {
                1.0 - ((y - hang) / (0.05 + 0.05 * (PI * s).sin())).abs().min(1.0)
            } else {
                0.0
            };
            inside * (0.07 * ring.max(cloth).sqrt())
        }
    }
}

/// Panel over `x` and `y`, its relief that of a field `field` high which starts at `from`.
#[allow(clippy::too_many_arguments)]
fn panel(
    cut: PanelCut,
    x: [f64; 2],
    y: [f64; 2],
    from: f64,
    field: f64,
    out: f64,
    depth: f64,
    level: u8,
    shut: bool,
) -> PieceMesh {
    let mut me = Mesher::default();
    let w = x[1] - x[0];
    if y[1] - y[0] < 0.01 {
        return me.done();
    }
    let fine = |cell: f64, most: usize, l: f64| ((l / cell).ceil() as usize).clamp(1, most);
    let (nx, ny) = match (cut, level) {
        (PanelCut::Plain, _) | (_, 2) => (1, 1),
        (_, 0) => (fine(0.055, 30, w), fine(0.065, 16, y[1] - y[0])),
        _ => (fine(0.13, 14, w), fine(0.16, 8, y[1] - y[0])),
    };
    let c = (x[0] + x[1]) * 0.5;
    let z = |px: f64, py: f64| {
        if nx == 1 {
            out
        } else {
            out + relief(cut, px - c, py - from, w, field)
        }
    };
    // exact at both ends, so that neighbouring faces share their points
    let gx = |i: usize| {
        if i == nx {
            x[1]
        } else {
            x[0] + w * i as f64 / nx as f64
        }
    };
    let gy = |j: usize| {
        if j == ny {
            y[1]
        } else {
            y[0] + (y[1] - y[0]) * j as f64 / ny as f64
        }
    };
    let mut ids = Vec::with_capacity((nx + 1) * (ny + 1));
    for j in 0..=ny {
        for i in 0..=nx {
            let (px, py) = (gx(i), gy(j));
            let e = 0.012;
            let n = if nx == 1 {
                DVec3::Z
            } else {
                v3(
                    z(px - e, py) - z(px + e, py),
                    z(px, py - e) - z(px, py + e),
                    2.0 * e,
                )
                .normalize()
            };
            let p = z(px, py);
            // hollows keep the dirt
            ids.push(me.v(
                v3(px, py, p),
                n,
                DVec2::new(px, py),
                (0.45 + (p - out) * 5.0).clamp(0.05, 0.88),
            ));
        }
    }
    let k = nx + 1;
    for j in 0..ny {
        for i in 0..nx {
            let a = j * k + i;
            // steep relief: the shaded normal must not turn a triangle over
            me.m.indices.extend([
                ids[a],
                ids[a + 1],
                ids[a + 1 + k],
                ids[a],
                ids[a + 1 + k],
                ids[a + k],
            ]);
        }
    }
    // rim back to the wall's inside; it follows the relief so that the solid is closed
    let mut rim = |pts: Vec<(f64, f64)>, n: DVec3| {
        for s in pts.windows(2) {
            let (a, b) = (s[0], s[1]);
            let q = [
                v3(a.0, a.1, z(a.0, a.1)),
                v3(b.0, b.1, z(b.0, b.1)),
                v3(b.0, b.1, -depth),
                v3(a.0, a.1, -depth),
            ]
            .map(|p| me.v(p, n, DVec2::new(p.x + p.z, p.y), 0.3));
            me.quad(q);
        }
    };
    let xs = |yy: f64| (0..=nx).map(|i| (gx(i), yy)).collect::<Vec<_>>();
    let ys = |xx: f64| (0..=ny).map(|j| (xx, gy(j))).collect::<Vec<_>>();
    rim(xs(y[0]), DVec3::NEG_Y);
    rim(xs(y[1]), DVec3::Y);
    if shut || out > 0.0 {
        rim(ys(x[0]), DVec3::NEG_X);
        rim(ys(x[1]), DVec3::X);
    }
    if shut {
        let mut ring: Vec<DVec3> = xs(y[0])
            .iter()
            .rev()
            .map(|p| v3(p.0, p.1, -depth))
            .collect();
        ring.extend(xs(y[1]).iter().map(|p| v3(p.0, p.1, -depth)));
        // a strip, so that every point of the rim is used
        for i in 0..nx {
            let q = [ring[i], ring[i + 1], ring[2 * nx - i], ring[2 * nx + 1 - i]]
                .map(|p| me.v(p, DVec3::NEG_Z, DVec2::new(p.x, p.y), 0.5));
            me.quad(q);
        }
        if ny > 1 {
            // the sides' points meet the back in one edge each
            me = weld_back(me, x, y, depth, ny);
        }
    }
    me.done()
}

/// Splits the back's two outer edges where the sides have points, with a fan at each end.
fn weld_back(me: Mesher, x: [f64; 2], y: [f64; 2], depth: f64, ny: usize) -> Mesher {
    let mut m = me;
    let c = v3((x[0] + x[1]) * 0.5, (y[0] + y[1]) * 0.5, -depth);
    // drop the strip laid last and fan the whole back from its middle instead
    let back: Vec<bool> =
        m.m.indices
            .chunks_exact(3)
            .map(|t| t.iter().all(|&i| m.m.vertices[i as usize].normal[2] < -0.9))
            .collect();
    let keep: Vec<u32> =
        m.m.indices
            .chunks_exact(3)
            .zip(&back)
            .filter(|(_, b)| !**b)
            .flat_map(|(t, _)| t.to_vec())
            .collect();
    let nx = back.iter().filter(|b| **b).count() / 2;
    m.m.indices = keep;
    let mut ring = Vec::new();
    for i in 0..nx {
        ring.push(v3(
            x[0] + (x[1] - x[0]) * i as f64 / nx as f64,
            y[0],
            -depth,
        ));
    }
    for j in 0..ny {
        ring.push(v3(
            x[1],
            y[0] + (y[1] - y[0]) * j as f64 / ny as f64,
            -depth,
        ));
    }
    for i in 0..nx {
        ring.push(v3(
            x[1] - (x[1] - x[0]) * i as f64 / nx as f64,
            y[1],
            -depth,
        ));
    }
    for j in 0..ny {
        ring.push(v3(
            x[0],
            y[1] - (y[1] - y[0]) * j as f64 / ny as f64,
            -depth,
        ));
    }
    let mid = m.v(c, DVec3::NEG_Z, DVec2::ZERO, 0.5);
    let ids: Vec<u32> = ring
        .iter()
        .map(|p| m.v(*p, DVec3::NEG_Z, DVec2::new(p.x, p.y), 0.5))
        .collect();
    for i in 0..ids.len() {
        m.tri([mid, ids[i], ids[(i + 1) % ids.len()]]);
    }
    m
}

/// A pane, its `uv` as [`Role`] says. Panes are never set quite true: `tip` turns them a little.
fn pane(me: &mut Mesher, x: [f64; 2], y: [f64; 2], z: f64, tip: DVec2, shut: bool) {
    let (w, h) = (x[1] - x[0], y[1] - y[0]);
    if w < 0.02 || h < 0.02 {
        return;
    }
    let n = v3(tip.x, tip.y, 1.0).normalize();
    let e = 20.0 + w;
    let uv = [
        DVec2::new(-1.0, 0.0),
        DVec2::new(1.0, 0.0),
        DVec2::new(1.0, 1.0),
        DVec2::new(-1.0, 1.0),
    ];
    let c = [(x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1])];
    let q = [0, 1, 2, 3].map(|i| me.v(v3(c[i].0, c[i].1, z), n, uv[i], e));
    me.quad(q);
    if shut {
        let t = 0.012;
        let b = [0, 1, 2, 3].map(|i| me.v(v3(c[i].0, c[i].1, z - t), DVec3::NEG_Z, uv[i], e));
        me.quad(b);
        for i in 0..4 {
            let j = (i + 1) % 4;
            let s = [
                v3(c[i].0, c[i].1, z),
                v3(c[j].0, c[j].1, z),
                v3(c[j].0, c[j].1, z - t),
                v3(c[i].0, c[i].1, z - t),
            ];
            let n = (s[1] - s[0]).cross(DVec3::Z).normalize();
            let q = s.map(|p| me.v(p, n, DVec2::new(0.0, 0.5), e));
            me.quad(q);
        }
    }
}

/// The window in its opening: frame and panes, and what the shop has besides.
fn window(b: &Bay, level: u8, shut: bool, out: &mut Vec<(Role, PieceMesh)>) {
    let (w, h, z) = (b.window.x, b.window.y, -b.reveal);
    let (y0, hw) = (b.sill, w * 0.5);
    let mut f = Mesher::default();
    let mut g = Mesher::default();
    let dice = |k: u32| {
        let s = (w * 991.0 + h * 577.0) * f64::from(k + 1) + f64::from(b.habit) * 13.7;
        (s.sin() * 4371.3).fract()
    };
    let tip = |k: u32| DVec2::new(dice(k), dice(k + 9)) * 0.012;
    let t = 0.055_f64.min(w * 0.12);
    let mut bar = |x: [f64; 2], y: [f64; 2], d: [f64; 2]| {
        slab(
            &mut f,
            v3(x[0], y0 + y[0], z + d[0]),
            v3(x[1], y0 + y[1], z + d[1]),
            shut,
        )
    };
    if level == 2 {
        pane(&mut g, [-hw, hw], [y0, y0 + h], z, DVec2::ZERO, false);
        if matches!(b.cut.window, WindowCut::Sash | WindowCut::Chicago) && w > 0.5 {
            bar([-hw, hw], [h * 0.5 - 0.05, h * 0.5 + 0.05], [0.0, 0.03]);
        }
        out.push((Role::Glass, g.done()));
        out.push((Role::Frame, f.done()));
        return;
    }
    let sash = |bar: &mut dyn FnMut([f64; 2], [f64; 2], [f64; 2]),
                g: &mut Mesher,
                x: [f64; 2],
                rows: u32,
                k: u32| {
        // the box frame, then upper and lower sash one behind the other
        let half = h * (0.5 + 0.02 * dice(k));
        let up = if b.habit == 1 {
            h * 0.22
        } else if b.habit == 2 {
            0.36
        } else {
            0.0
        };
        for s in [[x[0], x[0] + t], [x[1] - t, x[1]]] {
            bar(s, [0.0, h], [-0.10, 0.0]);
        }
        bar(x, [h - t, h], [-0.10, 0.0]);
        let (a, c) = (x[0] + t, x[1] - t);
        let s = 0.045;
        for (lo, hi, d) in [
            (half - 0.02, h - t, [-0.055, -0.015]),
            (up, half + 0.02 + up, [-0.10, -0.06]),
        ] {
            let hi = hi.min(h - t);
            if level == 0 {
                bar([a, a + s], [lo, hi], d);
                bar([c - s, c], [lo, hi], d);
            }
            bar([a, c], [lo, lo + s], d);
            bar([a, c], [hi - s, hi], d);
            if rows > 2 && level == 0 {
                bar(
                    [(a + c) * 0.5 - 0.012, (a + c) * 0.5 + 0.012],
                    [lo + s, hi - s],
                    d,
                );
            }
            pane(
                g,
                [a + s * 0.5, c - s * 0.5],
                [y0 + lo + s * 0.5, y0 + hi - s * 0.5],
                z + (d[0] + d[1]) * 0.5,
                tip(k),
                shut,
            );
        }
    };
    match b.cut.window {
        WindowCut::Sash => {
            let n = b.lights.max(1);
            let gap = 0.12;
            let each = (w - gap * f64::from(n - 1)) / f64::from(n);
            for i in 0..n {
                let x = -hw + f64::from(i) * (each + gap);
                sash(&mut bar, &mut g, [x, x + each], b.rows, i * 3);
                if i > 0 {
                    bar([x - gap, x], [0.0, h], [-0.12, 0.03]);
                }
            }
        }
        WindowCut::Chicago => {
            let side = (w * 0.24).min(1.1);
            sash(&mut bar, &mut g, [-hw, -hw + side], b.rows, 1);
            sash(&mut bar, &mut g, [hw - side, hw], b.rows, 5);
            let (a, c) = (-hw + side, hw - side);
            for x in [a, c] {
                bar([x - 0.06, x + 0.06], [0.0, h], [-0.12, 0.06]);
            }
            let top = h * 0.74;
            bar([a, c], [0.0, 0.06], [-0.08, -0.02]);
            bar([a, c], [top - 0.03, top + 0.03], [-0.08, -0.01]);
            bar([a, c], [h - 0.05, h], [-0.08, -0.02]);
            pane(&mut g, [a, c], [y0, y0 + top], z - 0.05, tip(2), shut);
            pane(&mut g, [a, c], [y0 + top, y0 + h], z - 0.05, tip(3), shut);
        }
        WindowCut::Metal => {
            let (n, r) = (b.lights.max(1), b.rows.max(1));
            let s = 0.045;
            for i in 0..=n {
                let x = -hw + w * f64::from(i) / f64::from(n);
                let k = if i == 0 || i == n { s * 0.5 } else { s * 0.5 };
                bar([(x - k).max(-hw), (x + k).min(hw)], [0.0, h], [-0.07, 0.03]);
            }
            for j in 0..=r {
                let y = h * f64::from(j) / f64::from(r);
                bar(
                    [-hw, hw],
                    [(y - s * 0.5).max(0.0), (y + s * 0.5).min(h)],
                    [-0.07, 0.015],
                );
            }
            for i in 0..n {
                for j in 0..r {
                    let (a, c) = (
                        -hw + w * f64::from(i) / f64::from(n),
                        -hw + w * f64::from(i + 1) / f64::from(n),
                    );
                    pane(
                        &mut g,
                        [a, c],
                        [
                            y0 + h * f64::from(j) / f64::from(r),
                            y0 + h * f64::from(j + 1) / f64::from(r),
                        ],
                        z - 0.03,
                        tip(i * 7 + j),
                        shut,
                    );
                }
            }
        }
        WindowCut::Shop | WindowCut::Door => {
            let door = b.cut.window == WindowCut::Door;
            let (top, base) = (h * 0.76, if door { 0.0 } else { 0.0 });
            for x in [-hw, hw - 0.07] {
                bar([x, x + 0.07], [0.0, h], [-0.10, 0.02]);
            }
            for (y, k) in [(top, 0.05), (h - 0.05, 0.05), (base, 0.06)] {
                bar([-hw, hw], [y, y + k], [-0.10, 0.03]);
            }
            let cuts: Vec<f64> = if door {
                vec![-0.95, 0.0, 0.95]
            } else if w > 2.2 {
                vec![0.0]
            } else {
                vec![]
            };
            for &x in &cuts {
                bar([x - 0.04, x + 0.04], [0.0, top], [-0.09, 0.02]);
            }
            let mut xs = vec![-hw + 0.03];
            xs.extend(&cuts);
            xs.push(hw - 0.03);
            for (i, s) in xs.windows(2).enumerate() {
                pane(
                    &mut g,
                    [s[0], s[1]],
                    [y0 + base, y0 + top],
                    z - 0.04,
                    tip(i as u32),
                    shut,
                );
                if door && (i == 1 || i == 2) {
                    // kick plates and pulls
                    bar([s[0] + 0.05, s[1] - 0.05], [0.06, 0.30], [-0.06, 0.0]);
                    let x = if i == 1 { s[1] - 0.12 } else { s[0] + 0.12 };
                    bar([x - 0.015, x + 0.015], [0.85, 1.45], [0.03, 0.06]);
                }
            }
            for i in 0..3 {
                let (a, c) = (
                    -hw + w * f64::from(i) / 3.0,
                    -hw + w * f64::from(i + 1) / 3.0,
                );
                pane(
                    &mut g,
                    [a, c],
                    [y0 + top + 0.04, y0 + h - 0.02],
                    z - 0.05,
                    tip(i as u32 + 20),
                    shut,
                );
            }
            // sign over the window and an awning in front of it
            let ys = y0 + h + 0.06;
            let sh = (b.height - ys - 0.25).min(0.62);
            if sh > 0.2 {
                let mut s = Mesher::default();
                slab(
                    &mut s,
                    v3(-hw - 0.05, ys, 0.0),
                    v3(hw + 0.05, ys + sh, 0.11),
                    shut,
                );
                out.push((Role::Sign, s.done()));
            }
            if b.habit > 0 {
                let mut s = Mesher::default();
                let (ya, yb, d) = (y0 + h * 0.97, y0 + h * 0.70, 1.15);
                let n = if level == 0 { 10 } else { 4 };
                for i in 0..n {
                    // cloth sags between its ribs and ends in a scalloped edge
                    let (a, c) = (
                        -hw + w * f64::from(i) / f64::from(n),
                        -hw + w * f64::from(i + 1) / f64::from(n),
                    );
                    let sag = if i % 2 == 0 { 0.0 } else { 0.025 };
                    let q = [
                        v3(a, ya, 0.03),
                        v3(c, ya, 0.03),
                        v3(c, yb - sag, d),
                        v3(a, yb - 0.025 + sag, d),
                    ];
                    me_cloth(&mut s, q, 0.012);
                    me_cloth(
                        &mut s,
                        [
                            q[3],
                            q[2],
                            q[2] - DVec3::Y * (0.18 + sag),
                            q[3] - DVec3::Y * (0.18 + 0.025 - sag),
                        ],
                        0.012,
                    );
                }
                out.push((Role::Awning, s.done()));
            }
        }
    }
    if b.habit == 2 && b.cut.window == WindowCut::Sash {
        let mut a = Mesher::default();
        let x = -hw + w / f64::from(b.lights.max(1)) * 0.5;
        let r = (w / f64::from(b.lights.max(1)) * 0.5 - t).min(0.33);
        slab(
            &mut a,
            v3(x - r, y0 + 0.02, z - 0.1),
            v3(x + r, y0 + 0.36, 0.16),
            shut,
        );
        for k in 0..if level == 0 { 6 } else { 0 } {
            let y = y0 + 0.06 + 0.045 * f64::from(k);
            slab(
                &mut a,
                v3(x - r + 0.03, y, 0.16),
                v3(x + r - 0.03, y + 0.02, 0.172),
                shut,
            );
        }
        out.push((Role::Metal, a.done()));
    }
    out.push((Role::Glass, g.done()));
    out.push((Role::Frame, f.done()));
}

/// Thin sheet between four corners, both faces.
fn me_cloth(me: &mut Mesher, q: [DVec3; 4], t: f64) {
    let n = (q[1] - q[0]).cross(q[3] - q[0]).normalize_or(DVec3::Z);
    let n = if n.y < 0.0 && n.z < 0.3 { -n } else { n };
    me.flat(&q, n, 0.4);
    me.flat(&q.map(|p| p - n * t), -n, 0.4);
    for i in 0..4 {
        let (a, b) = (q[i], q[(i + 1) % 4]);
        let mid = (q[0] + q[1] + q[2] + q[3]) * 0.25;
        let o = ((a + b) * 0.5 - mid).normalize_or(DVec3::X);
        me.flat(
            &[a, b, b - n * t, a - n * t],
            (o - n * o.dot(n)).normalize_or(o),
            0.4,
        );
    }
}

fn head(b: &Bay, level: u8, shut: bool, out: &mut Vec<(Role, PieceMesh)>) {
    let (w, top) = (b.window.x, b.sill + b.window.y);
    let room = b.height - top;
    let mut me = Mesher::default();
    let face = b.panel_out.max(0.0);
    match b.cut.head {
        HeadCut::None => return,
        HeadCut::Lintel => {
            let h = 0.24_f64.min(room * 0.7);
            slab(
                &mut me,
                v3(-w * 0.5 - 0.14, top, face - 0.05),
                v3(w * 0.5 + 0.14, top + h, face + 0.035),
                shut,
            );
        }
        HeadCut::Jack => {
            let h = 0.34_f64.min(room * 0.8);
            let n = if level == 0 { 7 } else { 3 };
            for k in 0..n {
                let s = |i: f64| (i / f64::from(n) - 0.5) * 2.0;
                let (a, c) = (s(f64::from(k)), s(f64::from(k + 1)));
                let key = k == n / 2;
                let (z, up) = if key { (0.085, h * 1.18) } else { (0.028, h) };
                let j = 0.006;
                let (lo, hi) = (w * 0.5, w * 0.5 + 0.16);
                let q = [
                    v3(a * lo + j, top - if key { 0.03 } else { 0.0 }, 0.0),
                    v3(c * lo - j, top - if key { 0.03 } else { 0.0 }, 0.0),
                    v3(c * hi - j, top + up, 0.0),
                    v3(a * hi + j, top + up, 0.0),
                ];
                me.prism(
                    &q.map(|p| p + DVec3::Z * (face - 0.04)),
                    DVec3::Z * (z + 0.04),
                );
            }
        }
        HeadCut::Hood => {
            let h = 0.30_f64.min(room * 0.8);
            let d = 0.26;
            let p = [
                (0.0, 0.0),
                (0.06, 0.0),
                (0.07, 0.35),
                (0.16, 0.42),
                (0.20, 0.55),
                (0.92, 0.58),
                (0.95, 0.78),
                (1.0, 0.95),
                (0.96, 1.0),
                (0.0, 1.0),
            ]
            .map(|(x, y)| DVec2::new(x * d, y * h));
            let e = w * 0.5 + 0.20;
            join(
                &mut me.m,
                &sweep(
                    &p,
                    &[v3(-e, top + 0.05, face), v3(e, top + 0.05, face)],
                    DVec3::Y,
                    false,
                ),
            );
            if level < 2 {
                for s in [-1.0, 1.0] {
                    let x = s * (w * 0.5 + 0.10);
                    let q = [
                        (0.0, -0.34),
                        (0.06, -0.30),
                        (0.13, -0.14),
                        (0.17, 0.0),
                        (0.17, 0.05),
                        (0.0, 0.05),
                    ]
                    .map(|(z, y)| v3(x - 0.06, top + 0.05 + y, face + z));
                    me.prism(&q, DVec3::X * 0.12);
                }
            }
        }
        HeadCut::Arch => {
            let r = w * 0.5;
            let k = (room * 0.92 / (r + 0.16)).min(1.0);
            let n = [14, 6, 4][usize::from(level.min(2))];
            let ring = |rr: f64, i: i32| {
                let a = PI * f64::from(i) / f64::from(n);
                v3(-a.cos() * rr, top + a.sin() * rr * k, 0.0)
            };
            for i in 0..n {
                let q = [
                    ring(r, i),
                    ring(r, i + 1),
                    ring(r + 0.17, i + 1),
                    ring(r + 0.17, i),
                ];
                me.prism(
                    &q.map(|p| p + DVec3::Z * (face - 0.04)),
                    DVec3::Z * (0.04 + if i == n / 2 && level == 0 { 0.12 } else { 0.07 }),
                );
            }
            // a shell in the field
            if level < 2 {
                for i in 0..n {
                    let z = if i % 2 == 0 { 0.02 } else { 0.045 };
                    let q = [v3(0.0, top, 0.0), ring(r * 0.96, i + 1), ring(r * 0.96, i)];
                    me.prism(
                        &q.map(|p| p + DVec3::Z * (face - 0.04)),
                        DVec3::Z * (0.04 + z),
                    );
                }
            }
        }
    }
    out.push((Role::Trim, me.done()));
}

/// All parts of a bay. With `tile` only what is seen, and half a pier at each side; without, closed
/// solids, and the pier whole at the bay's left end.
#[must_use]
pub fn bay_parts(b: &Bay, level: u8, tile: bool) -> Vec<(Role, PieceMesh)> {
    let shut = !tile;
    let mut out = Vec::new();
    let pw = b.width - b.window.x;
    let hw = b.width * 0.5;
    let role = if b.cut.pier == PierCut::Mullion {
        Role::Frame
    } else {
        Role::Wall
    };
    if tile {
        out.push((
            role,
            pier(b.cut.pier, -hw, pw, b.height, b.depth, 1, level, false),
        ));
        out.push((
            role,
            pier(b.cut.pier, hw, pw, b.height, b.depth, -1, level, false),
        ));
    } else {
        out.push((
            role,
            pier(b.cut.pier, -hw, pw, b.height, b.depth, 0, level, true),
        ));
    }
    let top = b.sill + b.window.y;
    let field = b.sill + b.height - top;
    let x = b.window.x * 0.5;
    let same =
        b.cut.panel == PanelCut::Plain && b.panel_out == 0.0 && b.cut.pier != PierCut::Mullion;
    let role = if same { Role::Wall } else { Role::Panel };
    // one field over two floors: its lower part over this window, its upper part under it
    out.push((
        role,
        panel(
            b.cut.panel,
            [-x, x],
            [0.0, b.sill],
            top - b.height,
            field,
            b.panel_out,
            b.depth,
            level,
            shut,
        ),
    ));
    out.push((
        role,
        panel(
            b.cut.panel,
            [-x, x],
            [top, b.height],
            top,
            field,
            b.panel_out,
            b.depth,
            level,
            shut,
        ),
    ));
    window(b, level, shut, &mut out);
    if b.cut.sill {
        let mut me = Mesher::default();
        let (y, z) = (b.sill, b.panel_out.max(0.0));
        if level == 2 {
            slab(
                &mut me,
                v3(-x - 0.08, y - 0.1, z),
                v3(x + 0.08, y, z + 0.07),
                false,
            );
        } else {
            join(
                &mut me.m,
                &crate::building_trim::shifted(
                    crate::building_trim::window_sill(b.window.x + 0.18, 0.12, 0.075, 0.05),
                    v3(0.0, y - 0.105, z),
                ),
            );
        }
        out.push((Role::Trim, me.done()));
    }
    head(b, level, shut, &mut out);
    out.retain(|p| !p.1.indices.is_empty());
    out
}

/// Marks a part for a tile and adds it.
pub fn stamp(into: &mut PieceMesh, role: Role, mut m: PieceMesh) {
    for v in &mut m.vertices {
        if v.edge < 19.0 {
            v.edge = 10.0 + f32::from(role as u8) + v.edge.clamp(0.0, 0.88);
        }
    }
    join(into, &m);
}

/// Tiles made once and laid many times.
#[derive(Clone, Debug, Default)]
pub struct Tiles {
    /// Leaves out the finest grade, for buildings nobody comes near: a third of the memory.
    pub coarse: bool,
    bays: HashMap<(Cut, [i64; 10]), u32>,
    walls: HashMap<(u8, [i64; 3]), u32>,
    parts: HashMap<(u32, [i64; 2]), Vec<u32>>,
    solids: HashMap<(Cut, [i64; 10]), Vec<(Role, u32)>>,
}

fn mm(x: f64) -> i64 {
    (x * 1000.0).round() as i64
}

fn bay_key(c: &Bay) -> [i64; 10] {
    [
        mm(c.width),
        mm(c.height),
        mm(c.window.x),
        mm(c.window.y),
        mm(c.sill),
        mm(c.depth),
        mm(c.reveal),
        mm(c.panel_out),
        i64::from(c.lights * 16 + c.rows),
        i64::from(c.habit),
    ]
}

impl Tiles {
    /// Shapes of a thing made once: `key` says which, `size` its two leading sizes.
    pub fn part(
        &mut self,
        m: &mut BuildingModel,
        key: u32,
        size: [f64; 2],
        make: impl FnOnce() -> Vec<(Stuff, Vec<PieceLod>)>,
    ) -> Vec<u32> {
        self.parts
            .entry((key, size.map(mm)))
            .or_insert_with(|| {
                make()
                    .into_iter()
                    .map(|(s, l)| m.shape_lods(l, s))
                    .collect()
            })
            .clone()
    }

    /// The closed pieces of a bay as shapes, in the order of [`bay_parts`].
    pub fn solid(
        &mut self,
        m: &mut BuildingModel,
        b: &Bay,
        stuff: &dyn Fn(Role) -> Stuff,
    ) -> Vec<(Role, u32)> {
        self.solids
            .entry((b.cut, bay_key(b)))
            .or_insert_with(|| {
                bay_parts(b, 0, false)
                    .into_iter()
                    .map(|(r, p)| (r, m.shape(p, stuff(r))))
                    .collect()
            })
            .clone()
    }

    /// Places the tile of a bay with its middle at `at`, turned so that its face looks along +z of
    /// `turn`. Bays of nearly one width share a shape.
    pub fn bay(
        &mut self,
        m: &mut BuildingModel,
        b: &Bay,
        at: DVec3,
        turn: DMat3,
        stuff: Stuff,
    ) -> u32 {
        let round = (b.width * 5.0).round().max(1.0) / 5.0;
        let c = Bay {
            width: round,
            window: DVec2::new(b.window.x.min(round - 0.06), b.window.y),
            ..*b
        };
        let key = bay_key(&c);
        let id = *self.bays.entry((c.cut, key)).or_insert_with(|| {
            let lods = [(0u8, 46.0f32), (1, 13.0), (2, 0.0)].map(|(level, min_px)| {
                let mut mesh = PieceMesh::default();
                for (role, p) in bay_parts(&c, level, true) {
                    stamp(&mut mesh, role, p);
                }
                PieceLod { mesh, min_px }
            });
            m.shape_lods(lods[usize::from(self.coarse)..].to_vec(), stuff)
        });
        m.place(id, at, turn, v3(b.width / round, 1.0, 1.0))
    }

    /// A stretch of wall without windows, `size` wide, high and deep, its front at z = 0. With
    /// `quoins` it is a corner of long and short stones that stand out a little.
    pub fn wall(
        &mut self,
        m: &mut BuildingModel,
        role: Role,
        size: DVec3,
        quoins: bool,
        at: DVec3,
        turn: DMat3,
        stuff: Stuff,
    ) -> u32 {
        let key = if quoins {
            [mm(size.x), mm(size.y), mm(size.z)]
        } else {
            [0; 3]
        };
        let id = *self
            .walls
            .entry((role as u8 + if quoins { 16 } else { 0 }, key))
            .or_insert_with(|| {
                let mut mesh = PieceMesh::default();
                if quoins {
                    let n = (size.y / 0.42).round().max(1.0);
                    for k in 0..n as u32 {
                        let (a, b) = (size.y * f64::from(k) / n, size.y * f64::from(k + 1) / n);
                        let less = if k % 2 == 0 { 0.0 } else { size.x * 0.3 };
                        stamp(
                            &mut mesh,
                            Role::Trim,
                            soft_box(
                                v3(-size.x * 0.5, a + 0.008, -0.05),
                                v3(size.x * 0.5 - less, b - 0.008, 0.035),
                                0.012,
                            ),
                        );
                    }
                    stamp(
                        &mut mesh,
                        Role::Wall,
                        soft_box(
                            v3(-size.x * 0.5, 0.0, -size.z),
                            v3(size.x * 0.5, size.y, 0.0),
                            0.01,
                        ),
                    );
                } else {
                    let mut s = Mesher::default();
                    slab(&mut s, v3(-0.5, 0.0, -1.0), v3(0.5, 1.0, 0.0), true);
                    stamp(&mut mesh, role, s.done());
                }
                let mut far = PieceMesh::default();
                if quoins {
                    let mut s = Mesher::default();
                    slab(
                        &mut s,
                        v3(-size.x * 0.5, 0.0, -size.z),
                        v3(size.x * 0.5, size.y, 0.02),
                        true,
                    );
                    stamp(&mut far, Role::Trim, s.done());
                    return m.shape_lods(
                        vec![
                            PieceLod { mesh, min_px: 16.0 },
                            PieceLod {
                                mesh: far,
                                min_px: 0.0,
                            },
                        ],
                        stuff,
                    );
                }
                m.shape(mesh, stuff)
            });
        m.place(id, at, turn, if quoins { DVec3::ONE } else { size })
    }
}

/// Profile of a cornice as (out, up): bed mould, frieze, dentil band, soffit, corona, hollow and
/// round. `h` high and `out` deep.
#[must_use]
pub fn cornice(out: f64, h: f64, level: u8) -> Vec<DVec2> {
    if level > 0 {
        return [
            (0.0, 0.0),
            (0.12, 0.02),
            (0.10, 0.44),
            (0.28, 0.60),
            (0.82, 0.68),
            (0.85, 0.82),
            (1.0, 0.97),
            (0.95, 1.0),
            (0.0, 1.0),
        ]
        .map(|(x, y)| DVec2::new(x * out, y * h))
        .to_vec();
    }
    crate::building_trim::cornice_profile(out, h)
}

/// A straight length of moulding along x from 0 to `len`, its foot at y = 0 and its wall at z = 0,
/// with ends cut on the slant: `ends` is how far each end runs on for every metre out. `blocks` are
/// width, height, depth, foot height and pitch of the brackets or dentils under it.
#[must_use]
pub fn course(
    profile: &[DVec2],
    len: f64,
    ends: [f64; 2],
    blocks: Option<([f64; 5], bool)>,
) -> PieceMesh {
    let mut me = Mesher::default();
    let back = -0.1;
    let mut p: Vec<DVec2> = vec![DVec2::new(back, profile[0].y)];
    p.extend(profile.iter().copied().filter(|q| q.x > back));
    p.push(DVec2::new(back, profile[profile.len() - 1].y));
    p.dedup_by(|a, b| a.distance(*b) < 1e-6);
    let at = |q: DVec2, end: usize| {
        v3(
            if end == 0 {
                -q.x * ends[0]
            } else {
                len + q.x * ends[1]
            },
            q.y,
            q.x,
        )
    };
    let n = p.len();
    for i in 0..n {
        let (a, b) = (p[i], p[(i + 1) % n]);
        let d = b - a;
        // the profile runs up its outside, so the outside is to its right
        let nn = v3(0.0, -d.x, d.y).normalize_or(DVec3::NEG_Z);
        let q = [at(a, 0), at(a, 1), at(b, 1), at(b, 0)].map(|x| {
            me.v(
                x,
                nn,
                DVec2::new(x.x, x.y + x.z),
                if nn.y < -0.5 { 0.15 } else { 0.5 },
            )
        });
        me.quad(q);
    }
    let mut flat = p.clone();
    if crate::skyline_kit::signed_area(&flat) < 0.0 {
        flat.reverse();
    }
    let tris = crate::building_mesh::triangulate_region(std::slice::from_ref(&flat));
    for (end, nx) in [(0, -1.0), (1, 1.0)] {
        let ids: Vec<u32> = flat
            .iter()
            .map(|q| me.v(at(*q, end), DVec3::X * nx, *q, 0.5))
            .collect();
        for t in &tris {
            me.tri(t.map(|i| ids[i as usize]));
        }
    }
    let mut m = me.done();
    if let Some(([w, h, d, y, pitch], scroll)) = blocks {
        let one = bracket(w, h, d, scroll);
        let k = (len / pitch).round().max(1.0) as usize;
        for i in 0..k {
            join(
                &mut m,
                &crate::building_trim::shifted(
                    one.clone(),
                    v3(len * (i as f64 + 0.5) / k as f64, y, 0.0),
                ),
            );
        }
    }
    m
}

/// One storey of a fire escape: a slatted landing `w` wide with its rail, brackets under it, and a
/// stair with treads to the next, which climbs the other way with `back`. The landing is at y = 0 and hangs on a wall at z = 0.
#[must_use]
pub fn fire_escape(w: f64, storey: f64, level: u8, stair: bool, back: bool) -> PieceMesh {
    let mut me = Mesher::default();
    let (h, d) = (w * 0.5, 1.05);
    let bar = |me: &mut Mesher, lo: DVec3, hi: DVec3| slab(me, lo, hi, true);
    if level > 0 {
        bar(&mut me, v3(-h, -0.04, 0.0), v3(h, 0.0, d));
    } else {
        for i in 0..11 {
            let z = 0.04 + f64::from(i) * 0.095;
            bar(&mut me, v3(-h, -0.035, z), v3(h, 0.0, z + 0.035));
        }
        for x in [-h, 0.0, h] {
            bar(&mut me, v3(x - 0.02, -0.09, 0.0), v3(x + 0.02, -0.036, d));
        }
    }
    for y in [0.48, 0.95] {
        bar(&mut me, v3(-h, y, d - 0.03), v3(h, y + 0.035, d));
        for x in [-h, h - 0.03] {
            bar(&mut me, v3(x, y, 0.0), v3(x + 0.03, y + 0.035, d - 0.031));
        }
    }
    let n = if level == 0 { 18 } else { 4 };
    for i in 0..=n {
        let x = -h + (w - 0.02) * f64::from(i) / f64::from(n);
        bar(
            &mut me,
            v3(x, 0.001, d - 0.022),
            v3(x + 0.016, 0.949, d - 0.006),
        );
    }
    let mut m = me.done();
    for x in [-h + 0.1, h - 0.1] {
        join(
            &mut m,
            &tube(&[v3(x, -0.75, 0.0), v3(x, -0.05, d * 0.85)], 0.018, 4),
        );
    }
    if stair {
        let way = if back { -1.0 } else { 1.0 };
        let (a, b) = (
            v3(-h * 0.75 * way, 0.0, 0.30),
            v3(h * 0.55 * way, storey - 0.04, 0.30),
        );
        for z in [0.0, 0.5] {
            let o = DVec3::Z * z;
            join(&mut m, &tube(&[a + o, b + o], 0.035, 4));
            join(
                &mut m,
                &tube(&[a + o + DVec3::Y * 0.8, b + o + DVec3::Y * 0.8], 0.016, 4),
            );
        }
        for i in 1..if level == 0 { 12 } else { 1 } {
            let c = a.lerp(b, f64::from(i) / 12.0);
            join(
                &mut m,
                &soft_box(c + v3(-0.11, -0.012, 0.0), c + v3(0.11, 0.012, 0.5), 0.002),
            );
        }
    }
    m
}

/// Dentil or bracket: a small block on the wall, `w` by `h` by `d`, curved below when `scroll`.
#[must_use]
pub fn bracket(w: f64, h: f64, d: f64, scroll: bool) -> PieceMesh {
    let mut me = Mesher::default();
    if !scroll {
        slab(&mut me, v3(-w * 0.5, 0.0, -0.02), v3(w * 0.5, h, d), true);
        return me.done();
    }
    let mut p: Vec<DVec3> = vec![v3(-w * 0.5, 0.0, -0.02)];
    for k in 0..=9 {
        let t = f64::from(k) / 9.0;
        p.push(v3(
            -w * 0.5,
            h * t * 0.86,
            d * (0.18 + 0.82 * t * t * (3.0 - 2.0 * t) + 0.12 * (t * PI).sin()),
        ));
    }
    p.push(v3(-w * 0.5, h, d));
    p.push(v3(-w * 0.5, h, -0.02));
    // not convex: strips between the back line and the curve
    let n = p.len();
    for (x, nx) in [(-w * 0.5, -1.0), (w * 0.5, 1.0)] {
        let ids: Vec<u32> = p
            .iter()
            .map(|q| me.v(v3(x, q.y, q.z), DVec3::X * nx, DVec2::new(q.z, q.y), 0.4))
            .collect();
        let flat: Vec<DVec2> = p.iter().rev().map(|q| DVec2::new(q.z, q.y)).collect();
        let flat = if crate::skyline_kit::signed_area(&flat) < 0.0 {
            flat.into_iter().rev().collect()
        } else {
            flat
        };
        let find = |q: DVec2| {
            p.iter()
                .position(|r| (r.z - q.x).abs() + (r.y - q.y).abs() < 1e-9)
                .unwrap_or(0)
        };
        for t in crate::building_mesh::triangulate_region(std::slice::from_ref(&flat)) {
            me.tri(t.map(|i| ids[find(flat[i as usize])]));
        }
    }
    for i in 0..n {
        let (a, b) = (p[i], p[(i + 1) % n]);
        let o = DVec3::X * w;
        let mut nn = (b - a).cross(DVec3::X).normalize_or(DVec3::Z);
        let mid = v3(-w * 0.5, h * 0.6, d * 0.2);
        if nn.dot((a + b) * 0.5 - mid) < 0.0 {
            nn = -nn;
        }
        me.flat(&[a, b, b + o, a + o], nn, 0.4);
    }
    me.done()
}

/// Timber water tank on its steel stand, `r` in radius, as (stuff, mesh): staves, hoops, a conical
/// roof with a hatch, braced legs, the pipe down its middle and a ladder. Foot at the origin.
#[must_use]
pub fn water_tank(r: f64, legs: f64) -> Vec<(Stuff, PieceMesh)> {
    let h = r * 2.0;
    let n = 28;
    let mut wood = Mesher::default();
    let ring = |k: usize, rr: f64, y: f64| {
        let a = TAU * k as f64 / n as f64;
        v3(a.cos() * rr, y, a.sin() * rr)
    };
    for k in 0..n {
        // each stave its own plank
        let s = 0.988 + 0.012 * ((k * 7 % 5) as f64 / 4.0);
        let q = [
            ring(k, r * s, legs),
            ring(k + 1, r * s, legs),
            ring(k + 1, r * 0.93 * s, legs + h),
            ring(k, r * 0.93 * s, legs + h),
        ];
        let i = [
            ring(k, r * 0.9, legs),
            ring(k + 1, r * 0.9, legs),
            ring(k + 1, r * 0.84, legs + h),
            ring(k, r * 0.84, legs + h),
        ];
        let o = (q[0] + q[1]) * v3(0.5, 0.0, 0.5);
        wood.flat(&q, o.normalize(), 0.5);
        wood.flat(&i, -o.normalize(), 0.3);
        wood.flat(&[q[0], q[1], i[1], i[0]], DVec3::NEG_Y, 0.4);
        wood.flat(&[q[3], q[2], i[2], i[3]], DVec3::Y, 0.4);
        for (a, b, c, d, s) in [
            (q[0], q[3], i[3], i[0], -1.0),
            (q[1], q[2], i[2], i[1], 1.0),
        ] {
            let t = (q[1] - q[0]).normalize() * s;
            wood.flat(&[a, b, c, d], t, 0.4);
        }
        // roof in as many tapering boards
        let e = [
            ring(k, r * 1.07, legs + h - 0.02),
            ring(k + 1, r * 1.07, legs + h - 0.02),
            v3(0.0, legs + h + r * 0.78, 0.0),
        ];
        let nn = (e[1] - e[0]).cross(e[2] - e[0]).normalize();
        let nn = if nn.y < 0.0 { -nn } else { nn };
        wood.flat(&e, nn, 0.6);
        let foot = v3(0.0, legs + h - 0.02, 0.0);
        wood.flat(&[e[0], e[1], foot], DVec3::NEG_Y, 0.2);
        let along = (e[1] - e[0]).normalize();
        wood.flat(&[e[0], e[2], foot], -along, 0.2);
        wood.flat(&[e[1], e[2], foot], along, 0.2);
    }
    let mut steel = PieceMesh::default();
    for j in 0..7 {
        let t = (f64::from(j) + 0.4) / 7.0;
        let rr = r * (1.0 - 0.07 * t) + 0.012;
        let pts: Vec<DVec3> = (0..=n)
            .map(|k| ring(k, rr, legs + h * t * t.powf(0.25)))
            .collect();
        join(&mut steel, &tube(&pts, 0.018, 4));
    }
    let k = r * 0.74;
    let feet = [
        v3(-k, 0.0, -k),
        v3(k, 0.0, -k),
        v3(k, 0.0, k),
        v3(-k, 0.0, k),
    ];
    let up = DVec3::Y * (legs - 0.2);
    for i in 0..4 {
        let (a, b) = (feet[i], feet[(i + 1) % 4]);
        join(&mut steel, &tube(&[a, a + up], 0.085, 6));
        join(&mut steel, &tube(&[a + up * 0.08, b + up * 0.92], 0.022, 4));
        join(&mut steel, &tube(&[b + up * 0.08, a + up * 0.92], 0.022, 4));
        join(&mut steel, &tube(&[a + up * 0.5, b + up * 0.5], 0.04, 4));
        let lo = a.min(b) + up - v3(0.1, 0.0, 0.1);
        join(
            &mut steel,
            &soft_box(lo, a.max(b) + up + v3(0.1, 0.2, 0.1), 0.01),
        );
    }
    for i in -2..=2 {
        let x = f64::from(i) * r * 0.4;
        join(
            &mut steel,
            &soft_box(v3(x - 0.06, legs - 0.14, -r), v3(x + 0.06, legs, r), 0.01),
        );
    }
    join(
        &mut steel,
        &tube(&[v3(0.0, 0.0, 0.0), v3(0.0, legs, 0.0)], 0.14, 10),
    );
    for s in [-0.2, 0.2] {
        join(
            &mut steel,
            &tube(
                &[
                    v3(s, 0.0, r + 0.16),
                    v3(s, legs + h, r + 0.12),
                    v3(s, legs + h + 0.5, r * 0.7),
                ],
                0.02,
                4,
            ),
        );
    }
    let rungs = ((legs + h) / 0.32) as i32;
    for i in 1..rungs {
        let y = f64::from(i) * 0.32;
        join(
            &mut steel,
            &tube(&[v3(-0.2, y, r + 0.15), v3(0.2, y, r + 0.15)], 0.012, 4),
        );
    }
    vec![(Stuff::Timber, wood.done()), (Stuff::PaintedSteel, steel)]
}

/// Rooftop air handler `s` in size: louvred sides, a curb, round fans with blades and guards.
#[must_use]
pub fn air_handler(s: DVec3, fans: u32) -> PieceMesh {
    let mut me = Mesher::default();
    let h = s * 0.5;
    slab(&mut me, v3(-h.x, 0.0, -h.z), v3(h.x, 0.18, h.z), true);
    slab(
        &mut me,
        v3(-h.x + 0.05, 0.18, -h.z + 0.05),
        v3(h.x - 0.05, s.y, h.z - 0.05),
        true,
    );
    let n = (s.y / 0.16) as i32;
    for i in 2..n {
        let y = f64::from(i) * 0.16;
        slab(
            &mut me,
            v3(-h.x + 0.14, y, -h.z + 0.01),
            v3(h.x - 0.14, y + 0.09, h.z - 0.01),
            true,
        );
    }
    for x in [-h.x + 0.02, h.x - 0.1] {
        for z in [-h.z + 0.02, h.z - 0.1] {
            slab(
                &mut me,
                v3(x, 0.18, z),
                v3(x + 0.08, s.y + 0.02, z + 0.08),
                true,
            );
        }
    }
    let mut m = me.done();
    let r = (h.x / f64::from(fans.max(1))).min(h.z) * 0.8;
    for i in 0..fans {
        let c = v3(
            -h.x + s.x * (f64::from(i) + 0.5) / f64::from(fans),
            s.y,
            0.0,
        );
        let p = [
            DVec2::new(r * 0.9, 0.0),
            DVec2::new(r, 0.0),
            DVec2::new(r * 0.96, 0.32),
            DVec2::new(r * 0.90, 0.32),
            DVec2::new(r * 0.9, 0.0),
        ];
        join(&mut m, &crate::building_trim::lathe(&p, c, 18));
        for b in 0..5 {
            let a = TAU * f64::from(b) / 5.0;
            let (d, t) = (v3(a.cos(), 0.0, a.sin()), v3(-a.sin(), 0.0, a.cos()));
            let mut w = Mesher::default();
            me_cloth(
                &mut w,
                [
                    c + d * r * 0.15 + t * 0.06 + DVec3::Y * 0.1,
                    c + d * r * 0.85 + t * 0.14 + DVec3::Y * 0.08,
                    c + d * r * 0.85 - t * 0.1 + DVec3::Y * 0.18,
                    c + d * r * 0.15 - t * 0.06 + DVec3::Y * 0.2,
                ],
                0.01,
            );
            join(&mut m, &w.done());
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skyline_street::TowerKind;

    fn bay(cut: Cut) -> Bay {
        Bay {
            cut,
            width: 2.4,
            height: 3.6,
            window: DVec2::new(1.2, 1.9),
            sill: 0.85,
            depth: 0.45,
            reveal: 0.24,
            panel_out: -0.1,
            lights: 1,
            rows: 2,
            habit: 0,
        }
    }

    fn all() -> Vec<Cut> {
        let mut v = Vec::new();
        for pier in [
            PierCut::Plain,
            PierCut::Stepped,
            PierCut::Fluted,
            PierCut::Fin,
            PierCut::Column,
            PierCut::Mullion,
        ] {
            v.push(Cut {
                pier,
                ..Cut::default()
            });
        }
        for panel in [
            PanelCut::Reeds,
            PanelCut::Chevron,
            PanelCut::Coffer,
            PanelCut::Fan,
            PanelCut::Swag,
        ] {
            v.push(Cut {
                panel,
                ..Cut::default()
            });
        }
        for head in [HeadCut::None, HeadCut::Jack, HeadCut::Hood, HeadCut::Arch] {
            v.push(Cut {
                head,
                ..Cut::default()
            });
        }
        for window in [
            WindowCut::Metal,
            WindowCut::Chicago,
            WindowCut::Shop,
            WindowCut::Door,
        ] {
            v.push(Cut {
                window,
                ..Cut::default()
            });
        }
        v
    }

    /// Edges used by one triangle only, by place.
    fn open_edges(m: &PieceMesh) -> usize {
        let k = |i: u32| {
            m.vertices[i as usize]
                .pos
                .map(|x| (f64::from(x) * 2e4).round() as i64)
        };
        let mut n: HashMap<([i64; 3], [i64; 3]), i32> = HashMap::new();
        for t in m.indices.chunks_exact(3) {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let (a, b) = (k(a), k(b));
                if a < b {
                    *n.entry((a, b)).or_default() += 1;
                } else {
                    *n.entry((b, a)).or_default() -= 1;
                }
            }
        }
        n.values().filter(|c| **c != 0).count()
    }

    #[test]
    fn every_part_is_a_closed_solid() {
        for cut in all() {
            for (role, p) in bay_parts(&bay(cut), 0, false) {
                assert_eq!(open_edges(&p), 0, "{cut:?} {role:?}");
            }
        }
        for (s, p) in water_tank(1.9, 3.2) {
            assert_eq!(open_edges(&p), 0, "{s:?}");
        }
        assert_eq!(open_edges(&bracket(0.2, 0.5, 0.4, true)), 0);
        for level in 0..2 {
            assert_eq!(
                open_edges(&course(
                    &cornice(0.7, 1.1, level),
                    5.0,
                    [1.0, -0.4],
                    Some(([0.2, 0.5, 0.4, 0.1, 0.9], true))
                )),
                0,
                "{level}"
            );
            assert_eq!(
                open_edges(&fire_escape(4.0, 3.6, level, true, level == 1)),
                0
            );
        }
    }

    #[test]
    fn a_tile_is_lighter_from_afar_and_never_flat() {
        for cut in all() {
            let n: Vec<usize> = (0..3)
                .map(|l| {
                    bay_parts(&bay(cut), l, true)
                        .iter()
                        .map(|p| p.1.indices.len() / 3)
                        .sum()
                })
                .collect();
            assert!(n[0] >= n[1] && n[1] > n[2] && n[2] < 110, "{cut:?} {n:?}");
            let z = bay_parts(&bay(cut), 2, true)
                .iter()
                .flat_map(|p| p.1.vertices.iter().map(|v| v.pos[2]))
                .fold((9.0f32, -9.0f32), |a, z| (a.0.min(z), a.1.max(z)));
            assert!(z.1 - z.0 > 0.3, "{cut:?} is flat");
        }
    }

    #[test]
    fn bays_of_nearly_one_width_share_a_shape() {
        let (mut m, mut t) = (BuildingModel::default(), Tiles::default());
        for w in [2.38, 2.40, 2.43] {
            t.bay(
                &mut m,
                &Bay {
                    width: w,
                    ..bay(Cut::default())
                },
                DVec3::ZERO,
                DMat3::IDENTITY,
                Stuff::Brick,
            );
        }
        assert_eq!((m.shapes.len(), m.pieces.len()), (1, 3));
        let _ = TowerKind::ALL;
    }

    #[test]
    fn the_code_reads_back() {
        let c = code(Stuff::Terracotta, 7.0, Stuff::Limestone, 4.0, 3.0) as u32;
        assert_eq!(
            [c / 10_000, c / 1000 % 10, c / 100 % 10, c / 10 % 10, c % 10],
            [6, 7, 1, 4, 3]
        );
    }
}
