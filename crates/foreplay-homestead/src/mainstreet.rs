// SPDX-License-Identifier: MPL-2.0
//! Shops of an American main street, about 1890: iron and timber shopfronts with plate glass
//! under prism glass, gilded sign boards, brick upper floors with arched windows, pressed-metal
//! cornices, striped awnings, and the fittings inside: goods up to the tin ceiling, counters and
//! a brass till. Outside lies the pavement with its kerb, lamps and hydrant.

use crate::craft::{curve, slab, sweep};
use crate::dress::{self, HALF, Scheme, plate, raised, scheme};
use crate::look::{Look, fbm};
use crate::masonry::{self, LIMESTONE, PROUD};
use crate::mesh::{HouseMesh, P, Pen, Stain};
use crate::victorian::corbel;
use bevy_math::{Quat, Vec3};
use foreplay_hometown::model::*;
use foreplay_hometown::parts::Owner;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

type C = [f32; 3];
const GILT: C = [0.78, 0.56, 0.24];
const IRON: C = [0.020, 0.022, 0.021];
const TIN: C = [0.60, 0.565, 0.46];
/// Top of the show windows' plate glass, where the prism glass starts.
const TRANSOM: f32 = 2.66;
/// Sign board over the shopfront.
const BOARD: [f32; 2] = [3.50, 4.02];
/// Face of the shopfront's piers and beam.
const FACE: f32 = -0.235;

/// What a shop sells. Decides its sign, its goods and what stands on its counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Trade {
    Hardware,
    Drugs,
    Groceries,
    DryGoods,
    Books,
}

impl Trade {
    pub const ALL: [Self; 5] = [
        Self::Hardware,
        Self::Drugs,
        Self::Groceries,
        Self::DryGoods,
        Self::Books,
    ];

    #[must_use]
    pub fn sign(self) -> &'static str {
        match self {
            Self::Hardware => "HARDWARE",
            Self::Drugs => "DRUG STORE",
            Self::Groceries => "GROCERIES",
            Self::DryGoods => "DRY GOODS",
            Self::Books => "BOOKS",
        }
    }
}

/// The trade of a shop, nothing for a house.
#[must_use]
pub fn trade(b: &Building) -> Option<Trade> {
    is_shop(b).then(|| Trade::ALL[(b.seed % 5) as usize])
}

pub(crate) fn is_shop(b: &Building) -> bool {
    b.usage == Usage::Shop && b.era == Era::Victorian
}

/// A wall of the timber and glass front, not of brick.
pub(crate) fn is_shopfront(b: &Building, s: usize, wall: &Wall) -> bool {
    s == 0 && is_shop(b) && wall.is_exterior() && wall.assembly != WallAssembly::OldBrick
}

fn family(b: &Building) -> &'static str {
    [
        "HOLLIS", "BECKER", "WHITLOCK", "MARSH", "ODELL", "PRUITT", "LANDRY",
    ][(b.seed * 3 % 7) as usize]
}

/// Middle strokes of a letter in a box one unit high; the second value is its width.
fn strokes(ch: char) -> (Vec<Vec<P>>, f32) {
    let arc = |cx: f32, cy: f32, rx: f32, ry: f32, a: f32, z: f32| -> Vec<P> {
        (0..=10)
            .map(|k| {
                let t = (a + (z - a) * k as f32 / 10.0) * TAU;
                [cx + rx * t.cos(), cy + ry * t.sin()]
            })
            .collect()
    };
    let l = |v: &[P]| v.to_vec();
    let bowl = |y0: f32, y1: f32, w: f32| {
        let (c, r) = ((y0 + y1) / 2.0, (y1 - y0) / 2.0);
        let mut v = vec![[0.0, y0]];
        v.extend(arc(w - r * 0.9, c, r * 0.9, r, -0.25, 0.25));
        v.push([0.0, y1]);
        v
    };
    match ch {
        'A' => (
            vec![
                l(&[[0.0, 0.0], [0.34, 1.0], [0.68, 0.0]]),
                l(&[[0.12, 0.34], [0.56, 0.34]]),
            ],
            0.68,
        ),
        'B' => (
            vec![
                l(&[[0.0, 0.0], [0.0, 1.0]]),
                bowl(0.0, 0.53, 0.56),
                bowl(0.53, 1.0, 0.50),
            ],
            0.56,
        ),
        'C' => (vec![arc(0.34, 0.5, 0.34, 0.5, 0.13, 0.87)], 0.60),
        'D' => (
            vec![l(&[[0.0, 0.0], [0.0, 1.0]]), {
                let mut v = vec![[0.0, 0.0]];
                v.extend(arc(0.22, 0.5, 0.38, 0.5, -0.25, 0.25));
                v.push([0.0, 1.0]);
                v
            }],
            0.60,
        ),
        'E' => (
            vec![
                l(&[[0.50, 1.0], [0.0, 1.0], [0.0, 0.0], [0.50, 0.0]]),
                l(&[[0.0, 0.52], [0.42, 0.52]]),
            ],
            0.50,
        ),
        'F' => (
            vec![
                l(&[[0.50, 1.0], [0.0, 1.0], [0.0, 0.0]]),
                l(&[[0.0, 0.52], [0.40, 0.52]]),
            ],
            0.48,
        ),
        'G' => (
            vec![
                arc(0.34, 0.5, 0.34, 0.5, 0.13, 0.86),
                l(&[[0.40, 0.44], [0.62, 0.44], [0.62, 0.06]]),
            ],
            0.64,
        ),
        'H' => (
            vec![
                l(&[[0.0, 0.0], [0.0, 1.0]]),
                l(&[[0.58, 0.0], [0.58, 1.0]]),
                l(&[[0.0, 0.52], [0.58, 0.52]]),
            ],
            0.58,
        ),
        'I' | '1' => (vec![l(&[[0.04, 0.0], [0.04, 1.0]])], 0.08),
        'J' => (
            vec![{
                let mut v = arc(0.22, 0.24, 0.22, 0.24, -0.5, 0.0);
                v.push([0.44, 1.0]);
                v
            }],
            0.44,
        ),
        'K' => (
            vec![
                l(&[[0.0, 0.0], [0.0, 1.0]]),
                l(&[[0.55, 1.0], [0.03, 0.42]]),
                l(&[[0.20, 0.60], [0.58, 0.0]]),
            ],
            0.58,
        ),
        'L' => (vec![l(&[[0.0, 1.0], [0.0, 0.0], [0.48, 0.0]])], 0.48),
        'M' => (
            vec![l(&[
                [0.0, 0.0],
                [0.0, 1.0],
                [0.36, 0.28],
                [0.72, 1.0],
                [0.72, 0.0],
            ])],
            0.72,
        ),
        'N' => (
            vec![l(&[[0.0, 0.0], [0.0, 1.0], [0.58, 0.0], [0.58, 1.0]])],
            0.58,
        ),
        'O' | '0' => (
            vec![
                arc(0.36, 0.5, 0.36, 0.5, 0.0, 0.5),
                arc(0.36, 0.5, 0.36, 0.5, 0.5, 1.0),
            ],
            0.72,
        ),
        'P' => (
            vec![l(&[[0.0, 0.0], [0.0, 1.0]]), bowl(0.45, 1.0, 0.54)],
            0.54,
        ),
        'R' => (
            vec![
                l(&[[0.0, 0.0], [0.0, 1.0]]),
                bowl(0.47, 1.0, 0.54),
                l(&[[0.26, 0.47], [0.58, 0.0]]),
            ],
            0.58,
        ),
        'S' | '5' => (
            vec![{
                let mut v = arc(0.27, 0.74, 0.25, 0.26, 0.10, 0.75);
                v.extend(arc(0.27, 0.26, 0.27, 0.26, 0.25, -0.40).into_iter().skip(1));
                v
            }],
            0.54,
        ),
        'T' => (
            vec![
                l(&[[0.0, 1.0], [0.60, 1.0]]),
                l(&[[0.30, 1.0], [0.30, 0.0]]),
            ],
            0.60,
        ),
        'U' => (
            vec![{
                let mut v = vec![[0.0, 1.0]];
                v.extend(arc(0.29, 0.29, 0.29, 0.29, 0.5, 1.0));
                v.push([0.58, 1.0]);
                v
            }],
            0.58,
        ),
        'V' => (vec![l(&[[0.0, 1.0], [0.33, 0.0], [0.66, 1.0]])], 0.66),
        'W' => (
            vec![l(&[
                [0.0, 1.0],
                [0.24, 0.0],
                [0.47, 0.80],
                [0.70, 0.0],
                [0.94, 1.0],
            ])],
            0.94,
        ),
        'Y' => (
            vec![
                l(&[[0.0, 1.0], [0.31, 0.46], [0.62, 1.0]]),
                l(&[[0.31, 0.46], [0.31, 0.0]]),
            ],
            0.62,
        ),
        '8' => (
            vec![
                arc(0.27, 0.74, 0.23, 0.26, 0.0, 0.5),
                arc(0.27, 0.74, 0.23, 0.26, 0.5, 1.0),
                arc(0.27, 0.25, 0.27, 0.25, 0.0, 0.5),
                arc(0.27, 0.25, 0.27, 0.25, 0.5, 1.0),
            ],
            0.54,
        ),
        '9' => (
            vec![
                arc(0.27, 0.70, 0.25, 0.30, 0.0, 0.5),
                arc(0.27, 0.70, 0.25, 0.30, 0.5, 1.0),
                l(&[[0.52, 0.70], [0.46, 0.25], [0.16, 0.0]]),
            ],
            0.54,
        ),
        '&' => (
            vec![
                l(&[
                    [0.64, 0.0],
                    [0.16, 0.66],
                    [0.17, 0.90],
                    [0.30, 1.0],
                    [0.43, 0.88],
                    [0.40, 0.68],
                    [0.08, 0.36],
                ]),
                l(&[
                    [0.08, 0.36],
                    [0.03, 0.18],
                    [0.16, 0.0],
                    [0.38, 0.05],
                    [0.64, 0.44],
                ]),
            ],
            0.66,
        ),
        _ => (Vec::new(), 0.34),
    }
}

/// A line of raised letters `tall` high round `mid`, at most `room` wide, standing from `y0`
/// towards `y1`.
pub(crate) fn letters(
    p: &mut Pen,
    text: &str,
    mid: P,
    tall: f32,
    room: f32,
    y: [f32; 2],
    look: (Look, C),
) {
    let gap = 0.24;
    let wide: f32 = text.chars().map(|c| strokes(c).1 + gap).sum::<f32>() - gap;
    let squeeze = (room / (wide * tall)).min(1.0);
    let (sx, sz) = (tall * squeeze, tall);
    let t = 0.080 * tall * squeeze.sqrt();
    let mut x = mid[0] - wide * sx / 2.0;
    for ch in text.chars() {
        let (lines, w) = strokes(ch);
        for line in lines {
            let path: Vec<P> = line
                .iter()
                .map(|q| [x + q[0] * sx, mid[1] - tall / 2.0 + q[1] * sz])
                .collect();
            plate(p, look.0, look.1, &ribbon(&path, t), y[0], y[1]);
        }
        x += (w + gap) * sx;
    }
}

/// Outline of a stroke `2 t` wide along a line, mitred at its corners.
fn ribbon(path: &[P], t: f32) -> Vec<P> {
    let n = path.len();
    let dir = |i: usize, j: usize| {
        let d = [path[j][0] - path[i][0], path[j][1] - path[i][1]];
        let l = d[0].hypot(d[1]).max(1e-9);
        [d[0] / l, d[1] / l]
    };
    let side = |s: f32| -> Vec<P> {
        (0..n)
            .map(|i| {
                let a = dir(i.saturating_sub(1), i.max(1));
                let b = dir(i.min(n - 2), (i + 1).min(n - 1));
                let m = [-(a[1] + b[1]), a[0] + b[0]];
                let l = m[0].hypot(m[1]).max(1e-6);
                let m = [m[0] / l, m[1] / l];
                let k = (t / (m[0] * -a[1] + m[1] * a[0]).max(0.45)) * s;
                [path[i][0] + m[0] * k, path[i][1] + m[1] * k]
            })
            .collect()
    };
    let mut v = side(-1.0);
    v.extend(side(1.0).into_iter().rev());
    v
}

/// Show window: one sheet of plate glass, and above a bar small prisms that throw daylight to
/// the back of the shop.
pub(crate) fn show_window(p: &mut Pen, x: [f32; 2], z: [f32; 2], sch: &Scheme) {
    let c = sch.accent;
    let (d, r) = (0.030, 0.050);
    let bl = |p: &mut Pen, u: P, v: P| {
        p.block(Look::Paint, c, [u[0], -d, v[0]], [u[1], d, v[1]], 0.005);
    };
    bl(p, [x[0], x[0] + r], z);
    bl(p, [x[1] - r, x[1]], z);
    let (a, e) = (x[0] + r, x[1] - r);
    bl(p, [a, e], [z[0], z[0] + 0.07]);
    bl(p, [a, e], [z[1] - r, z[1]]);
    bl(p, [a, e], [TRANSOM - 0.045, TRANSOM + 0.045]);
    let clear = [0.95, 0.97, 0.96];
    p.block(
        Look::Glass,
        clear,
        [a, -0.004, z[0] + 0.07],
        [e, 0.004, TRANSOM - 0.045],
        0.0,
    );
    // prisms in strips of zinc
    let (z0, z1) = (TRANSOM + 0.045, z[1] - r);
    let nx = ((e - a) / 0.104).round().max(1.0) as usize;
    let nz = ((z1 - z0) / 0.104).round().max(1.0) as usize;
    let (w, h) = ((e - a) / nx as f32, (z1 - z0) / nz as f32);
    let zinc = [0.30, 0.31, 0.32];
    for i in 1..nx {
        let u = a + w * i as f32;
        p.block(
            Look::Steel,
            zinc,
            [u - 0.003, -0.007, z0],
            [u + 0.003, 0.007, z1],
            0.0,
        );
    }
    for k in 1..nz {
        let v = z0 + h * k as f32;
        p.block(
            Look::Steel,
            zinc,
            [a, -0.0065, v - 0.003],
            [e, 0.0065, v + 0.003],
            0.0,
        );
    }
    for i in 0..nx {
        for k in 0..nz {
            let (u, v) = (a + w * i as f32, z0 + h * k as f32);
            let tint = 0.80 + 0.16 * p.chance((i * 31 + k) as u32 + 900);
            // a pale violet, as old manganese glass turns in the sun
            p.block(
                Look::Glass,
                [tint * 0.93, tint * 0.90, tint],
                [u + 0.003, -0.0035, v + 0.003],
                [u + w - 0.003, 0.0035, v + h - 0.003],
                0.0,
            );
        }
    }
}

/// Panelled boards of one wall of the shopfront: stone foot and bulkhead under the glass, posts
/// beside it, a frieze above. X along the wall, Z = 0 at the shop floor.
pub(crate) fn front(b: &Building, s: usize, w: usize, pen: &mut Pen) {
    let st = &b.storeys[s];
    let wall = &st.walls[w];
    let sch = scheme(b);
    let len = wall.length() as f32;
    let y = -HALF - 0.022;
    let foot = -(st.elevation as f32) - 0.06;
    // walls of the recess end under its ceiling
    let top = BOARD[0];
    let main = |p: &mut Pen, u: P, v: P, y: f32| {
        p.block(
            Look::Paint,
            sch.siding,
            [u[0], y, v[0]],
            [u[1], -HALF, v[1]],
            0.003,
        );
    };
    let field = |p: &mut Pen, u: P, v: P, color: C| {
        if u[1] - u[0] > 0.10 && v[1] - v[0] > 0.10 {
            raised(p, Look::Paint, color, u, v, y, -0.012, 0.030);
        }
    };
    let mut from = 0.0;
    let mut posts = Vec::new();
    for o in &wall.openings {
        let (a, z) = (
            (o.along - o.width / 2.0) as f32,
            (o.along + o.width / 2.0) as f32,
        );
        posts.push([from, a]);
        from = z;
        let (sill, head) = (o.sill as f32, (o.sill + o.height) as f32);
        if o.style.is_window() {
            p_foot(pen, [a, z], y, foot);
            main(pen, [a, z], [0.10, sill], y);
            let n = ((z - a) / 0.62).round().max(1.0);
            for k in 0..n as usize {
                let l = (z - a) / n;
                let u = a + l * k as f32;
                field(
                    pen,
                    [u + 0.05, u + l - 0.05],
                    [0.155, sill - 0.075],
                    sch.trim,
                );
            }
            if (wall.a[1] - wall.b[1]).abs() < 1e-6 {
                display(pen, [a, z], sill, trade(b).unwrap_or(Trade::Hardware));
            }
            // sill of the show window, with a drip
            pen.mould(
                Look::Paint,
                sch.accent,
                &[
                    [-HALF + 0.03, sill - 0.03],
                    [y - 0.050, sill - 0.034],
                    [y - 0.055, sill - 0.006],
                    [y - 0.040, sill + 0.004],
                    [-HALF + 0.03, sill + 0.016],
                ],
                a - 0.02,
                z + 0.02,
                [[0.0; 2]; 2],
            );
        } else {
            // light over the door with the number of the house
            let h = [head + 0.075, top - 0.10];
            main(pen, [a, z], [head, h[0]], y);
            main(pen, [a, z], [h[1], top], y);
            pen.block(
                Look::Glass,
                [0.10, 0.12, 0.12],
                [a, -HALF - 0.006, h[0]],
                [z, -HALF, h[1]],
                0.0,
            );
            let number = format!("{}", 100 + b.seed % 40 * 10 + 9 * (o.id.0 % 2));
            let digits: String = number.chars().filter(|c| "01589".contains(*c)).collect();
            letters(
                pen,
                &digits,
                [(a + z) / 2.0, (h[0] + h[1]) / 2.0],
                0.15,
                (z - a) * 0.6,
                [-HALF - 0.011, -HALF - 0.005],
                (Look::Brass, GILT),
            );
            for u in [a, z - 0.03] {
                pen.block(
                    Look::Paint,
                    sch.accent,
                    [u, y, h[0]],
                    [u + 0.03, -HALF - 0.007, h[1]],
                    0.003,
                );
            }
        }
        if head < top && o.style.is_window() {
            main(pen, [a, z], [head, top], y);
        }
    }
    posts.push([from, len]);
    for (k, u) in posts.into_iter().enumerate() {
        if u[1] - u[0] < 0.02 {
            continue;
        }
        p_foot(pen, u, y, foot);
        main(pen, u, [0.10, top], y);
        let i = 0.034;
        let _ = k;
        for v in [[0.16, 0.56 - 0.07], [0.62, 2.56], [2.72, top - 0.09]] {
            field(pen, [u[0] + i, u[1] - i], v, sch.trim);
        }
    }
}

/// Stepped stand of goods behind a show window.
fn display(p: &mut Pen, x: P, sill: f32, what: Trade) {
    let oak = [0.265, 0.125, 0.052];
    let y = HALF + 0.03;
    p.block(
        Look::Varnish,
        oak,
        [x[0], y, 0.002],
        [x[1], y + 0.88, sill - 0.04],
        0.004,
    );
    for k in 0..3 {
        let (z, back) = (sill - 0.04 + 0.24 * k as f32, y + 0.10 + 0.25 * k as f32);
        if k > 0 {
            p.block(
                Look::Fabric,
                [0.23, 0.035, 0.040],
                [x[0] + 0.02, back, sill - 0.04 + 0.0005],
                [x[1] - 0.02, back + 0.25, z],
                0.006,
            );
        }
        let e = 0.05 + 0.08 * k as f32;
        goods(
            p,
            [x[0] + e, x[1] - e],
            [back + 0.01, back + 0.24],
            z + 0.001,
            0.30,
            what,
            900 + 60 * k,
        );
    }
}

fn p_foot(p: &mut Pen, x: P, y: f32, foot: f32) {
    p.block(
        Look::Stone,
        LIMESTONE.map(|v| v * 0.72),
        [x[0], y - 0.012, foot],
        [x[1], -HALF, 0.10],
        0.006,
    );
}

/// Sides and front of a building, from its lowest storey: left, right, front.
fn sides(b: &Building) -> (f32, f32, f32) {
    let (lo, hi, _) = b.extent();
    (lo[0] as f32, hi[0] as f32, lo[1] as f32)
}

/// Everything outside that is not laid brick by brick.
pub(crate) fn outside(b: &Building, m: &mut HouseMesh) {
    let sch = scheme(b);
    let own = Owner {
        storey: 1,
        ..Owner::default()
    };
    let up = b.storeys[0].elevation as f32;
    let mut pen = Pen::new(m, Vec3::Z * up, 0.0, own, b.seed as u32 ^ 0x5b0f);
    ground_front(b, &mut pen, &sch);
    for (x, k) in corners(b) {
        column(&mut pen, x, k, &sch);
    }
    if b.seed % 3 != 0 {
        awning(b, &mut pen);
    }
    arches(b, m, &sch);
    let base = b.roofs[0].base as f32;
    let own = Owner {
        storey: b.storeys.len() as u16,
        ..Owner::default()
    };
    let mut pen = Pen::new(m, Vec3::Z * base, 0.0, own, b.seed as u32 ^ 0x771);
    cornice(b, &mut pen, &sch);
    coping(b, &mut pen);
}

/// Where the iron columns stand: the mouth of the recess.
fn corners(b: &Building) -> Vec<(f32, f32)> {
    let (_, _, y) = sides(b);
    let mut v: Vec<f32> = b.storeys[0]
        .outlines
        .iter()
        .flat_map(|o| {
            let n = o.len();
            (0..n).filter_map(move |i| {
                let (p, q, r) = (o[(i + n - 1) % n], o[i], o[(i + 1) % n]);
                let level = |a: P2, b: P2| (a[1] - b[1]).abs() < 1e-6;
                let slant = |a: P2, b: P2| (a[1] - b[1]).abs() > 1e-6 && (a[0] - b[0]).abs() > 1e-6;
                (level(p, q) && slant(q, r) || slant(p, q) && level(q, r)).then_some(q)
            })
        })
        .filter(|q| (q[1] as f32 - y).abs() < 1e-4)
        .map(|q| q[0] as f32)
        .collect();
    v.sort_by(f32::total_cmp);
    v.into_iter().map(|x| (x, y)).collect()
}

/// Fluted iron column with a leafy cap, in front of the corner of a show window.
fn column(p: &mut Pen, x: f32, y: f32, sch: &Scheme) {
    let (r, top) = (0.078, BOARD[0]);
    let c = [x, y - 0.115];
    let mut q = p.within(Vec3::new(c[0], c[1], 0.0), Quat::IDENTITY);
    let paint = sch.trim;
    slab(
        &mut q,
        Look::Paint,
        sch.accent,
        [0.118, 0.118],
        0.008,
        &[[0.0, -0.20], [0.0, 0.16], [0.012, 0.19]],
    );
    q.lathe(
        Look::Paint,
        paint,
        [0.0, 0.0, 0.19],
        &[
            [0.112, 0.0],
            [0.112, 0.022],
            [0.092, 0.040],
            [0.100, 0.058],
            [0.086, 0.078],
        ],
        28,
    );
    // flutes as a star-shaped section
    let ring: Vec<P> = (0..96)
        .map(|k| {
            let t = k as f32 / 96.0 * TAU;
            let g = (t * 12.0).cos().max(0.0).powf(0.7) * 0.007;
            [(r - g) * t.cos(), (r - g) * t.sin()]
        })
        .collect();
    q.prism(Look::Paint, paint, &ring, 0.268, top - 0.34);
    q.lathe(
        Look::Paint,
        sch.accent,
        [0.0, 0.0, top - 0.34],
        &[
            [0.080, 0.0],
            [0.092, 0.010],
            [0.092, 0.026],
            [0.074, 0.036],
            [0.078, 0.12],
            [0.100, 0.20],
            [0.128, 0.245],
            [0.128, 0.262],
        ],
        28,
    );
    for k in 0..16 {
        let t = k as f32 / 16.0 * TAU;
        let high = k % 2 == 0;
        let mut leaf = q.within(Vec3::new(0.0, 0.0, top - 0.30), Quat::from_rotation_z(t));
        let h = if high { 0.205 } else { 0.125 };
        let path: Vec<Vec3> = curve(
            &[
                Vec3::new(0.076, 0.0, 0.0),
                Vec3::new(0.086, 0.0, h * 0.55),
                Vec3::new(0.118, 0.0, h * 0.95),
                Vec3::new(0.148, 0.0, h),
                Vec3::new(0.152, 0.0, h - 0.030),
            ],
            4,
        );
        sweep(
            &mut leaf,
            Look::Paint,
            sch.trim,
            &path,
            Vec3::Y,
            2.5,
            8,
            |u| [0.006, 0.020 * (1.0 - 0.6 * u)],
        );
    }
    slab(
        &mut q,
        Look::Paint,
        sch.accent,
        [0.142, 0.118],
        0.006,
        &[[0.012, top - 0.078], [0.0, top - 0.060], [0.0, top]],
    );
}

/// Piers over the ends of the side walls and beside the street door, the beam with the sign, the
/// ceiling and floor of the recess.
fn ground_front(b: &Building, p: &mut Pen, sch: &Scheme) {
    let (x0, x1, y0) = sides(b);
    let up = b.storeys[0].elevation as f32;
    let shop = b.storeys[0]
        .rooms
        .iter()
        .find(|r| r.kind == RoomKind::SalesFloor)
        .map_or((x0, x1), |r| {
            let (a, z) = r.bounds();
            (a[0] as f32, z[0] as f32)
        });
    let party = HALF + PROUD;
    let mut q = p.within(Vec3::Y * y0, Quat::IDENTITY);
    let inner = if (shop.0 - x0).abs() > 0.1 {
        shop.0
    } else {
        shop.1
    };
    for (a, z) in [
        (x0 - party, x0 + 0.115),
        (x1 - 0.115, x1 + party),
        (inner - 0.115, inner + 0.115),
    ] {
        pier(&mut q, [a, z], up, sch);
    }
    // boards from pier to pier carry the sign
    let (a, z) = (x0 - party, x1 + party);
    let back = -HALF;
    q.block(
        Look::Paint,
        sch.siding,
        [a, FACE + 0.055, BOARD[0]],
        [z, back, 4.17],
        0.0,
    );
    q.mould(
        Look::Paint,
        sch.accent,
        &[
            [FACE + 0.055, BOARD[0] - 0.012],
            [FACE - 0.004, BOARD[0] - 0.012],
            [FACE - 0.010, BOARD[0] + 0.010],
            [FACE + 0.012, BOARD[0] + 0.040],
            [FACE + 0.055, BOARD[0] + 0.052],
        ],
        a,
        z,
        [[0.0; 2]; 2],
    );
    // the sign: a long board in a gilded frame over the shop, a small one over the street door
    let mid = (BOARD[0] + BOARD[1]) / 2.0 + 0.045;
    let ground = [
        [0.028, 0.060, 0.045],
        [0.115, 0.022, 0.020],
        [0.024, 0.038, 0.075],
    ][(b.seed / 5 % 3) as usize];
    let sale = [shop.0.max(x0 + 0.14) + 0.10, shop.1.min(x1 - 0.14) - 0.10];
    let (s0, s1) = (
        if inner == shop.0 {
            sale[0] + 0.05
        } else {
            sale[0]
        },
        if inner == shop.1 {
            sale[1] - 0.05
        } else {
            sale[1]
        },
    );
    let board = [mid - 0.225, mid + 0.225];
    q.block(
        Look::Paint,
        ground,
        [s0, FACE + 0.030, board[0]],
        [s1, FACE + 0.054, board[1]],
        0.003,
    );
    for (u, v) in [
        ([s0, s1], [board[0], board[0] + 0.030]),
        ([s0, s1], [board[1] - 0.030, board[1]]),
        ([s0, s0 + 0.030], [board[0] + 0.030, board[1] - 0.030]),
        ([s1 - 0.030, s1], [board[0] + 0.030, board[1] - 0.030]),
    ] {
        q.block(
            Look::Brass,
            GILT,
            [u[0], FACE + 0.012, v[0]],
            [u[1], FACE + 0.030, v[1]],
            0.007,
        );
    }
    let what = trade(b).map_or("", Trade::sign);
    let text = match b.seed % 4 {
        0 => format!("{} {what}", family(b)),
        1 => format!("{} & SONS {what}", family(b)),
        2 => format!("{} BROS {what}", family(b)),
        _ => what.to_string(),
    };
    letters(
        &mut q,
        &text,
        [(s0 + s1) / 2.0, mid],
        0.25,
        (s1 - s0) - 0.34,
        [FACE + 0.006, FACE + 0.030],
        (Look::Brass, GILT),
    );
    // cornice of the shopfront, with a row of dentils, flashed with lead
    let c = 4.17;
    let n = ((z - a) / 0.105).round();
    for k in 0..n as usize {
        let u = a + (z - a) * (k as f32 + 0.5) / n;
        q.block(
            Look::Paint,
            sch.trim,
            [u - 0.028, FACE - 0.010, c - 0.060],
            [u + 0.028, FACE + 0.055, c],
            0.003,
        );
    }
    q.mould(
        Look::Paint,
        sch.trim,
        &[
            [back, c],
            [FACE - 0.030, c],
            [FACE - 0.034, c + 0.030],
            [FACE - 0.080, c + 0.060],
            [FACE - 0.150, c + 0.075],
            [FACE - 0.150, c + 0.115],
            [FACE - 0.185, c + 0.150],
            [FACE - 0.185, c + 0.172],
            [back, c + 0.215],
        ],
        a,
        z,
        [[0.0; 2]; 2],
    );
    q.mould(
        Look::Steel,
        [0.33, 0.34, 0.35],
        &[
            [back, c + 0.216],
            [FACE - 0.187, c + 0.173],
            [FACE - 0.187, c + 0.160],
            [FACE - 0.192, c + 0.160],
            [FACE - 0.192, c + 0.177],
            [back, c + 0.221],
        ],
        a,
        z,
        [[0.0; 2]; 2],
    );
    let (l, r) = (
        q.at(Vec3::new(a, FACE, c + 0.02)),
        q.at(Vec3::new(z, FACE, c + 0.02)),
    );
    q.mesh.stains.push(Stain {
        a: l,
        b: r,
        long: 0.4,
    });
    recess(b, &mut q, up, sch);
}

/// Panelled iron pier with a base and a scrolled bracket under the cornice.
fn pier(p: &mut Pen, x: P, up: f32, sch: &Scheme) {
    let (y, back) = (FACE, -HALF + 0.02);
    let w = x[1] - x[0];
    p.block(
        Look::Stone,
        LIMESTONE.map(|v| v * 0.80),
        [x[0] - 0.006, y - 0.034, -up - 0.06],
        [x[1] + 0.006, back, 0.24],
        0.010,
    );
    p.block(
        Look::Paint,
        sch.siding,
        [x[0], y, 0.24],
        [x[1], back, 4.17],
        0.004,
    );
    for (z, h, out) in [
        (0.24, 0.05, 0.020),
        (0.62, 0.035, 0.014),
        (2.63, 0.05, 0.018),
        (3.36, 0.06, 0.026),
    ] {
        p.mould(
            Look::Paint,
            sch.accent,
            &[
                [y + 0.002, z],
                [y - out, z],
                [y - out, z + h * 0.4],
                [y - out * 0.4, z + h],
                [y + 0.002, z + h],
            ],
            x[0],
            x[1],
            [[0.0; 2]; 2],
        );
    }
    let i = 0.040_f32.min(w * 0.2);
    for v in [[0.31, 0.60], [0.70, 2.60], [2.72, 3.33]] {
        raised(
            p,
            Look::Paint,
            sch.trim,
            [x[0] + i, x[1] - i],
            v,
            y,
            -0.014,
            0.026,
        );
    }
    let m = (x[0] + x[1]) / 2.0;
    p.mould(
        Look::Paint,
        sch.trim,
        &corbel(y, 4.165, 0.135, 0.62),
        m - 0.062,
        m + 0.062,
        [[0.0; 2]; 2],
    );
    // turned boss on the bracket
    p.within(
        Vec3::new(m, y - 0.098, 3.98),
        Quat::from_rotation_x(FRAC_PI_2),
    )
    .lathe(
        Look::Brass,
        GILT,
        [0.0; 3],
        &[
            [0.046, 0.0],
            [0.046, 0.026],
            [0.030, 0.034],
            [0.022, 0.050],
            [0.0, 0.056],
        ],
        20,
    );
}

/// Mosaic floor that slopes to the pavement, and a boarded ceiling with a globe lamp.
fn recess(b: &Building, q: &mut Pen, up: f32, sch: &Scheme) {
    let c = corners(b);
    let [(xa, _), (xb, _)] = c[..] else { return };
    let mut deep = 0.0f32;
    let mut inner = (f32::MAX, f32::MIN);
    let y0 = b.extent().0[1];
    for p in b.storeys[0].outlines.iter().flatten() {
        let y = (p[1] - y0) as f32;
        if y > 0.2 && y < 2.0 {
            deep = y;
            inner = (inner.0.min(p[0] as f32), inner.1.max(p[0] as f32));
        }
    }
    // between the faces of the walls
    let f = HALF + 0.024;
    let half = |y: f32| {
        let t = (y / deep).clamp(-0.3, 1.0);
        let slant = ((inner.0 - xa) / deep).hypot(1.0);
        (
            xa + (inner.0 - xa) * t + f * slant,
            xb + (inner.1 - xb) * t - f * slant,
        )
    };
    let fall = 0.055;
    let level = |y: f32| -0.012 - fall * (1.0 - y / deep);
    let ring = |y: [f32; 2], d: f32| -> Vec<P> {
        let (a, z) = (half(y[0]), half(y[1]));
        vec![
            [a.0 + d, y[0]],
            [a.1 - d, y[0]],
            [z.1 - d, y[1]],
            [z.0 + d, y[1]],
        ]
    };
    let (y1, y2) = (-0.17, deep - f);
    q.prism(
        Look::Concrete,
        [0.36, 0.35, 0.33],
        &ring([y1, y2], 0.0),
        -up - 0.05,
        level(y1) - 0.012,
    );
    let t = 0.052;
    let rows = ((y2 - y1) / t) as usize;
    for j in 0..rows {
        let v = y1 + t * j as f32;
        let (a, z) = half(v + t / 2.0);
        let n = ((z - a) / t) as usize;
        let x = (a + z) / 2.0 - n as f32 * t / 2.0;
        for i in 0..n {
            let rim = i < 3 || i + 3 >= n || j < 3 || j + 3 >= rows;
            let line = i == 2 || i + 3 == n || j == 2 || j + 3 == rows;
            let star = (i + 2 * j).is_multiple_of(5);
            let color = if line {
                [0.27, 0.060, 0.045]
            } else if rim || !star {
                [0.62, 0.60, 0.55]
            } else {
                [0.045, 0.060, 0.070]
            };
            let u = x + t * i as f32;
            let k = (i * 97 + j) as u32;
            let z = level(v) + 0.0016 * (q.chance(k + 5000) - 0.5);
            let tone = 0.88 + 0.18 * q.chance(k + 9000);
            q.block(
                Look::Tile,
                color.map(|c: f32| c * tone),
                [u + 0.0012, v + 0.0012, level(y1) - 0.011],
                [u + t - 0.0012, v + t - 0.0012, z],
                0.0010,
            );
        }
    }
    // beaded boards overhead
    let (z0, n) = (BOARD[0] - 0.020, 18);
    for k in 0..n {
        let (a, e) = (
            y1 + 0.10 + (y2 - y1 - 0.10) * k as f32 / n as f32,
            y1 + 0.10 + (y2 - y1 - 0.10) * (k + 1) as f32 / n as f32 - 0.004,
        );
        q.prism(Look::Paint, sch.trim, &ring([a, e], 0.0), z0, z0 + 0.018);
    }
    let m = [(xa + xb) / 2.0, deep * 0.45];
    q.lathe(
        Look::Brass,
        GILT,
        [m[0], m[1], z0 - 0.055],
        &[[0.012, 0.0], [0.030, 0.012], [0.062, 0.040], [0.072, 0.055]],
        24,
    );
    q.lathe(
        Look::Glow,
        [1.0, 0.86, 0.62],
        [m[0], m[1], z0 - 0.225],
        &[
            [0.0, 0.0],
            [0.045, 0.012],
            [0.078, 0.045],
            [0.088, 0.088],
            [0.078, 0.130],
            [0.040, 0.166],
            [0.030, 0.170],
        ],
        24,
    );
}

/// Striped canvas on an iron frame over the show windows, with a scalloped edge.
fn awning(b: &Building, p: &mut Pen) {
    let (x0, x1, y0) = sides(b);
    let Some(r) = b.storeys[0]
        .rooms
        .iter()
        .find(|r| r.kind == RoomKind::SalesFloor)
    else {
        return;
    };
    let (lo, hi) = r.bounds();
    let (a, z) = ((lo[0] as f32).max(x0) + 0.13, (hi[0] as f32).min(x1) - 0.13);
    const STRIPE: [C; 4] = [
        [0.075, 0.170, 0.110],
        [0.360, 0.050, 0.040],
        [0.055, 0.090, 0.190],
        [0.420, 0.235, 0.060],
    ];
    let dark = STRIPE[(b.seed % 4) as usize];
    let pale = [0.72, 0.68, 0.57];
    let (high, low, reach) = (BOARD[0] - 0.05, 2.50, 1.42);
    let at = |t: f32, x: f32| {
        // canvas hangs a little between the bars
        let sag = 0.050 * (t * PI).sin() * (0.7 + 0.3 * (x * 2.3).sin());
        Vec3::new(
            x,
            y0 + FACE + 0.02 - reach * t,
            high + (low - high) * t - sag,
        )
    };
    let n = ((z - a) / 0.245).round() as usize | 1;
    let w = (z - a) / n as f32;
    for k in 0..n {
        let c = if k % 2 == 0 { dark } else { pale };
        let x = a + w * k as f32;
        let rows: Vec<Vec<Vec3>> = (0..=4)
            .map(|i| {
                let u = x + w * i as f32 / 4.0;
                (0..=16).map(|j| at(j as f32 / 16.0, u)).collect()
            })
            .collect();
        p.cloth(Look::Fabric, c, &rows, 0.0022);
        // valance: a round tongue under each stripe, lifted by the breeze
        let edge = at(1.0, x + w / 2.0);
        let rows: Vec<Vec<Vec3>> = (0..=8)
            .map(|i| {
                let u = i as f32 / 8.0 * 2.0 - 1.0;
                let drop = 0.13 + 0.10 * (1.0 - u * u).max(0.0).sqrt();
                (0..=6)
                    .map(|j| {
                        let v = j as f32 / 6.0;
                        let blow = 0.030 * v * ((x + u * w / 2.0) * 5.0).sin();
                        Vec3::new(
                            edge.x + u * w / 2.0,
                            edge.y + blow - 0.002,
                            edge.z - drop * v,
                        )
                    })
                    .collect()
            })
            .collect();
        p.cloth(Look::Fabric, c, &rows, 0.0022);
    }
    let iron = Look::BlackMetal;
    let (d, e) = (at(1.0, a), at(1.0, z));
    p.bar(
        iron,
        IRON,
        [a, d.y + 0.012, d.z - 0.012],
        [z, e.y + 0.012, e.z - 0.012],
        0.012,
        10,
    );
    p.bar(
        iron,
        IRON,
        [a, y0 + FACE - 0.03, high - 0.012],
        [z, y0 + FACE - 0.03, high - 0.012],
        0.016,
        10,
    );
    for x in [a + 0.03, (a + z) / 2.0, z - 0.03] {
        // arm that folds against the pier
        p.bar(
            iron,
            IRON,
            [x, y0 + FACE, low - 0.02],
            [x, d.y + 0.015, low - 0.014],
            0.010,
            8,
        );
        let mid = at(0.5, x);
        p.bar(
            iron,
            IRON,
            [x, y0 + FACE, low - 0.02],
            [x, mid.y, mid.z - 0.02],
            0.008,
            8,
        );
    }
}

/// Stone hoods over the arched windows of the brick fronts, with the boards that fill the arch.
fn arches(b: &Building, m: &mut HouseMesh, sch: &Scheme) {
    for (s, st) in b.storeys.iter().enumerate() {
        for (w, wall) in st.walls.iter().enumerate() {
            if !wall.is_exterior() || wall.assembly != WallAssembly::OldBrick {
                continue;
            }
            let front = wall.b[0] - wall.a[0] > 0.9 * wall.length();
            let mut p = dress::wall_pen(b, s, w, m);
            for o in &wall.openings {
                let g = 0.052;
                let (a, z) = (
                    (o.along - o.width / 2.0) as f32 - g,
                    (o.along + o.width / 2.0) as f32 + g,
                );
                let q = (o.sill + o.height) as f32 + 0.050;
                let arc = masonry::arc([a, z], q);
                let rise = arc.iter().map(|v| v[1]).fold(q, f32::max) - q;
                let mut field = vec![[a + 0.002, q + 0.003], [z - 0.002, q + 0.003]];
                field.extend(
                    arc.iter()
                        .map(|v| [v[0] * 0.996 + (a + z) * 0.002, v[1] - 0.002]),
                );
                plate(&mut p, Look::Paint, sch.trim, &field, -HALF - 0.030, -HALF);
                if !front {
                    continue;
                }
                // a carved rosette in the arch
                let c = Vec3::new((a + z) / 2.0, -HALF - 0.030, q + rise * 0.50);
                p.within(c, Quat::from_rotation_x(FRAC_PI_2)).lathe(
                    Look::Paint,
                    sch.accent,
                    [0.0; 3],
                    &[
                        [0.050, 0.0],
                        [0.046, 0.010],
                        [0.026, 0.006],
                        [0.020, 0.018],
                        [0.0, 0.024],
                    ],
                    20,
                );
                let y = -HALF - PROUD;
                let path: Vec<Vec3> = {
                    let (c, r) = ((a + z) / 2.0, (z - a) / 2.0);
                    let grow = |v: P| {
                        let d = [
                            v[0] - c,
                            v[1] - (q + rise - (r * r + rise * rise) / (2.0 * rise)),
                        ];
                        let l = d[0].hypot(d[1]);
                        Vec3::new(v[0] + d[0] / l * 0.265, y - 0.012, v[1] + d[1] / l * 0.265)
                    };
                    let mut v: Vec<Vec3> = arc.iter().rev().map(|v| grow(*v)).collect();
                    let (f, l) = (v[0], v[v.len() - 1]);
                    v.insert(0, Vec3::new(f.x - 0.004, f.y, f.z - 0.16));
                    v.push(Vec3::new(l.x + 0.004, l.y, l.z - 0.16));
                    v
                };
                sweep(
                    &mut p,
                    Look::Stone,
                    LIMESTONE,
                    &path,
                    Vec3::Y,
                    5.0,
                    12,
                    |_| [0.034, 0.050],
                );
                for e in [path[0], path[path.len() - 1]] {
                    p.block(
                        Look::Stone,
                        LIMESTONE,
                        [e.x - 0.062, y - 0.075, e.z - 0.075],
                        [e.x + 0.062, y + 0.04, e.z + 0.012],
                        0.010,
                    );
                }
                let k = q + rise + 0.20;
                plate(
                    &mut p,
                    Look::Stone,
                    LIMESTONE,
                    &[
                        [c.x - 0.062, k - 0.205],
                        [c.x + 0.062, k - 0.205],
                        [c.x + 0.100, k + 0.150],
                        [c.x - 0.100, k + 0.150],
                    ],
                    y - 0.085,
                    y + 0.04,
                );
            }
        }
    }
}

/// Pressed-metal cornice of the front: panels, brackets, dentils and a pediment with the name
/// and the year. Z = 0 at the last walls' top.
fn cornice(b: &Building, p: &mut Pen, sch: &Scheme) {
    let (x0, x1, y0) = sides(b);
    let party = HALF + PROUD;
    let (a, z) = (x0 - party, x1 + party);
    let mut q = p.within(Vec3::new(0.0, y0 - party, 0.0), Quat::IDENTITY);
    let paint = Look::Paint;
    // lower moulding, frieze, soffit and crown
    let (low, high) = (0.02, 0.74);
    q.mould(
        paint,
        sch.accent,
        &[
            [0.03, low - 0.03],
            [-0.030, low - 0.03],
            [-0.048, low],
            [-0.048, low + 0.030],
            [-0.030, low + 0.055],
            [0.03, low + 0.060],
        ],
        a,
        z,
        [[0.0; 2]; 2],
    );
    q.block(
        paint,
        sch.siding,
        [a, -0.022, low + 0.060],
        [z, 0.03, high],
        0.0,
    );
    let n = ((z - a) / 1.02).round().max(3.0) as usize;
    let step = (z - a - 0.20) / n as f32;
    for k in 0..=n {
        let u = a + 0.10 + step * k as f32;
        let ends = k == 0 || k == n;
        let (w, out) = if ends { (0.085, 0.50) } else { (0.052, 0.40) };
        q.mould(
            paint,
            sch.trim,
            &corbel(-0.018, high, out, 0.66),
            u - w,
            u + w,
            [[0.0; 2]; 2],
        );
        q.within(
            Vec3::new(u, -out * 0.72, high - 0.20),
            Quat::from_rotation_x(FRAC_PI_2),
        )
        .lathe(
            paint,
            sch.accent,
            [0.0, 0.0, 0.0],
            &[[0.042, -0.06], [0.042, 0.020], [0.026, 0.034], [0.0, 0.040]],
            18,
        );
        if k == n {
            break;
        }
        let (u0, u1) = (u + 0.13, u + step - 0.13);
        raised(
            &mut q,
            paint,
            sch.belt,
            [u0, u1],
            [low + 0.13, high - 0.20],
            -0.022,
            -0.020,
            0.040,
        );
        // a swag pressed in the panel
        let c = (u0 + u1) / 2.0;
        let hang: Vec<Vec3> = (0..=14)
            .map(|i| {
                let t = i as f32 / 7.0 - 1.0;
                Vec3::new(
                    c + t * (u1 - u0) * 0.33,
                    -0.046,
                    high - 0.29 - 0.10 * (1.0 - t * t),
                )
            })
            .collect();
        sweep(&mut q, paint, sch.trim, &hang, Vec3::Y, 2.0, 8, |t| {
            [0.012 + 0.012 * (t * PI).sin(), 0.012]
        });
    }
    let teeth = ((z - a) / 0.125).round();
    for k in 0..teeth as usize {
        let u = a + (z - a) * (k as f32 + 0.5) / teeth;
        q.block(
            paint,
            sch.trim,
            [u - 0.034, -0.085, high - 0.105],
            [u + 0.034, -0.018, high],
            0.003,
        );
    }
    let crown: [P; 12] = [
        [0.03, high],
        [-0.460, high],
        [-0.460, high + 0.045],
        [-0.495, high + 0.060],
        [-0.500, high + 0.085],
        [-0.545, high + 0.125],
        [-0.585, high + 0.185],
        [-0.600, high + 0.195],
        [-0.600, high + 0.228],
        [-0.570, high + 0.232],
        [-0.20, high + 0.275],
        [0.03, high + 0.290],
    ];
    // in lengths, as the tinsmith soldered them
    let lengths = ((z - a) / 2.4).ceil().max(1.0) as usize;
    for k in 0..lengths {
        let l = (z - a) / lengths as f32;
        q.mould(
            paint,
            sch.trim,
            &crown,
            a + l * k as f32,
            a + l * (k + 1) as f32 - if k + 1 < lengths { 0.0015 } else { 0.0 },
            [[0.0; 2]; 2],
        );
    }
    let (l, r) = (q.at(Vec3::new(a, 0.0, low)), q.at(Vec3::new(z, 0.0, low)));
    q.mesh.stains.push(Stain {
        a: l,
        b: r,
        long: 0.7,
    });

    // pediment
    let c = (a + z) / 2.0;
    let half = ((z - a) * 0.24).clamp(1.35, 2.0);
    let base = high + 0.255;
    let arch = b.seed % 2 == 0;
    // high enough to be read over the cornice from the pavement
    const SHOULDER: f32 = 0.60;
    let tall = 1.26;
    let outline: Vec<P> = if arch {
        (0..=24)
            .map(|k| {
                let t = PI * k as f32 / 24.0;
                [
                    c + half * 0.86 * t.cos(),
                    base + SHOULDER + (tall - SHOULDER) * t.sin(),
                ]
            })
            .collect()
    } else {
        vec![
            [c + half * 0.92, base + SHOULDER],
            [c, base + tall + 0.05],
            [c - half * 0.92, base + SHOULDER],
        ]
    };
    let mut body = vec![
        [c - half, base],
        [c + half, base],
        [c + half, base + SHOULDER],
    ];
    body.extend(outline.iter().copied());
    body.push([c - half, base + SHOULDER]);
    let (y1, y2) = (-0.16, 0.03);
    plate(&mut q, paint, sch.siding, &body, y1, y2);
    let rim: Vec<Vec3> = {
        let mut v = vec![Vec3::new(
            c + half + 0.02,
            y1 - 0.02,
            base + SHOULDER + 0.015,
        )];
        v.extend(
            outline
                .iter()
                .map(|o| Vec3::new(o[0], y1 - 0.02, o[1] + 0.015)),
        );
        v.push(Vec3::new(
            c - half - 0.02,
            y1 - 0.02,
            base + SHOULDER + 0.015,
        ));
        v
    };
    sweep(&mut q, paint, sch.trim, &rim, Vec3::Y, 5.0, 12, |_| {
        [0.045, 0.075]
    });
    // dark, to be read from across the road
    let dark = (paint, [0.050, 0.030, 0.026]);
    letters(
        &mut q,
        family(b),
        [c, base + 0.50],
        0.20,
        half * 1.70,
        [y1 - 0.022, y1 + 0.002],
        dark,
    );
    let year = ["1889", "1890", "1895", "1898"][(b.seed / 3 % 4) as usize];
    letters(
        &mut q,
        year,
        [c, base + 0.80],
        0.17,
        half * 0.75,
        [y1 - 0.022, y1 + 0.002],
        dark,
    );
    // urns over the end brackets
    for u in [a + 0.10, z - 0.10] {
        slab(
            &mut q.within(Vec3::new(u, -0.12, 0.0), Quat::IDENTITY),
            paint,
            sch.trim,
            [0.105, 0.105],
            0.004,
            &[[0.0, high + 0.24], [0.0, high + 0.44], [0.018, high + 0.47]],
        );
        q.lathe(
            paint,
            sch.accent,
            [u, -0.12, high + 0.47],
            &[
                [0.062, 0.0],
                [0.030, 0.030],
                [0.026, 0.060],
                [0.074, 0.120],
                [0.092, 0.180],
                [0.082, 0.225],
                [0.046, 0.245],
                [0.054, 0.265],
                [0.020, 0.330],
                [0.026, 0.355],
                [0.0, 0.400],
            ],
            24,
        );
    }
}

/// Clay tiles on the side and back parapets, and the chimneys.
fn coping(b: &Building, p: &mut Pen) {
    let (lo, hi, _) = b.extent();
    let party = HALF + PROUD;
    let top = masonry::PARAPET;
    let (x0, x1) = (lo[0] as f32, hi[0] as f32);
    let (y0, y1) = (lo[1] as f32, hi[1] as f32);
    let clay = [0.34, 0.135, 0.070];
    let mut run = |from: Vec3, yaw: f32, len: f32, salt: u32| {
        let mut q = p.within(from, Quat::from_rotation_z(yaw));
        let n = (len / 0.61).round().max(1.0) as usize;
        let l = len / n as f32;
        for k in 0..n {
            let tone = 0.80 + 0.35 * q.chance(salt + k as u32);
            let tip = Quat::from_rotation_y((q.chance(salt + k as u32 + 70) - 0.5) * 0.012);
            let w = 0.175;
            q.within(Vec3::new(l * (k as f32 + 0.5), 0.0, 0.0), tip)
                .mould(
                    Look::Brick,
                    clay.map(|c| c * tone),
                    &[
                        [-w, -0.045],
                        [-w + 0.018, -0.045],
                        [-w + 0.018, 0.0],
                        [w - 0.018, 0.0],
                        [w - 0.018, -0.045],
                        [w, -0.045],
                        [w, 0.030],
                        [w * 0.6, 0.062],
                        [0.0, 0.074],
                        [-w * 0.6, 0.062],
                        [-w, 0.030],
                    ],
                    -l / 2.0 + 0.002,
                    l / 2.0 - 0.002,
                    [[0.0; 2]; 2],
                );
        }
    };
    let mid = (party - 0.101) / 2.0;
    let from = y0 - party + 0.06;
    let len = y1 + party - from - 0.36;
    run(Vec3::new(x0 - mid, from, top), FRAC_PI_2, len, 10);
    run(Vec3::new(x1 + mid, from, top), FRAC_PI_2, len, 110);
    run(
        Vec3::new(x0 - party, y1 + mid, top),
        0.0,
        x1 - x0 + 2.0 * party,
        210,
    );
    let clay = scheme(b).clay;
    for (x, y) in [(x0 + 0.36, y1 - 1.6), (x1 - 0.36, y1 - 5.9)] {
        masonry::chimney(
            &mut p.within(Vec3::new(x, y, 0.0), Quat::IDENTITY),
            &clay,
            0.50,
            0.72,
            [0.40, 2.05],
            u64::from(p_seed(b)) + x.to_bits() as u64,
        );
    }
}

fn p_seed(b: &Building) -> u32 {
    b.seed as u32
}

/// Ceiling of stamped tin plates with a deep cove, over a shop.
pub(crate) fn tin_ceiling(b: &Building, s: usize, room: &Room, m: &mut HouseMesh) {
    let z = b.storeys[s].elevation + crate::plan::ceiling(b, s);
    let (lo, hi) = room.bounds();
    let own = Owner {
        storey: s as u16,
        room: room.id,
        ..Owner::default()
    };
    let (w, d) = ((hi[0] - lo[0] - 0.30) as f32, (hi[1] - lo[1] - 0.30) as f32);
    let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
    let mut p = Pen::new(m, dress::at(c, z), 0.0, own, room.id.0 as u32);
    let (nx, ny) = ((w / 0.61).round().max(1.0), (d / 0.61).round().max(1.0));
    let (a, e) = (w / nx, d / ny);
    // the plate's face looks down: -Y of the panel turned to -Z
    let down = Quat::from_rotation_x(FRAC_PI_2);
    for i in 0..nx as usize {
        for j in 0..ny as usize {
            let u = [
                -w / 2.0 + a * (i as f32 + 0.5),
                -d / 2.0 + e * (j as f32 + 0.5),
            ];
            let at = [c[0] + f64::from(u[0]), c[1] + f64::from(u[1])];
            let inside = [[-0.3, -0.3], [0.3, -0.3], [0.3, 0.3], [-0.3, 0.3]]
                .iter()
                .all(|k| room.contains([at[0] + k[0], at[1] + k[1]]));
            if !inside {
                continue;
            }
            let mut q = p.within(Vec3::new(u[0], u[1], 0.0), Quat::IDENTITY);
            q.block(
                Look::Paint,
                TIN,
                [-a / 2.0 + 0.0008, -e / 2.0 + 0.0008, -0.004],
                [a / 2.0 - 0.0008, e / 2.0 - 0.0008, -0.0005],
                0.0008,
            );
            let mut f = q.within(Vec3::Z * -0.004, down);
            for (r, bevel) in [(0.27, 0.030), (0.195, 0.060)] {
                let h = if r > 0.2 { -0.010 } else { -0.022 };
                raised(&mut f, Look::Paint, TIN, [-r, r], [-r, r], 0.0, h, bevel);
            }
            f.within(Vec3::Y * -0.021, Quat::from_rotation_x(FRAC_PI_2))
                .lathe(
                    Look::Paint,
                    TIN,
                    [0.0; 3],
                    &[
                        [0.070, 0.0],
                        [0.062, 0.010],
                        [0.034, 0.007],
                        [0.026, 0.018],
                        [0.0, 0.024],
                    ],
                    16,
                );
        }
    }
}

/// Tall wall case of a shop: drawers below, a ledge, then shelves full of goods under a cornice.
pub(crate) fn wall_case(p: &mut Pen, size: [f32; 3], wood: C, what: Trade) {
    let [w, d, h] = size;
    let (x, y) = (w / 2.0, d / 2.0);
    let v = Look::Varnish;
    let t = 0.022;
    p.block(v, wood, [-x, -y + 0.03, 0.0], [x, y, 0.10], 0.0);
    let (ledge, deep) = (0.86, 0.12);
    // carcass
    for u in [-x, x - t] {
        p.block(v, wood, [u, -y, 0.10], [u + t, y - 0.012, ledge], 0.002);
        p.block(
            v,
            wood,
            [u, -y + deep, ledge + 0.028],
            [u + t, y - 0.012, h - 0.12],
            0.002,
        );
    }
    p.block(v, wood, [-x, y - 0.012, 0.10], [x, y, h - 0.12], 0.0);
    p.block(
        v,
        wood,
        [-x - 0.004, -y - 0.018, ledge],
        [x + 0.004, y - 0.012, ledge + 0.028],
        0.005,
    );
    // rows of small drawers with brass cup pulls
    let cols = ((w - 2.0 * t) / 0.27).round().max(1.0) as usize;
    let rows = 3;
    let (cw, ch) = ((w - 2.0 * t) / cols as f32, (ledge - 0.10) / rows as f32);
    for i in 0..cols {
        for j in 0..rows {
            let (a, z) = (-x + t + cw * i as f32, 0.10 + ch * j as f32);
            let (u, q) = ([a + 0.003, a + cw - 0.003], [z + 0.003, z + ch - 0.003]);
            p.block(
                v,
                wood,
                [u[0], -y + 0.002, q[0]],
                [u[1], -y + 0.020, q[1]],
                0.003,
            );
            p.block(
                v,
                wood,
                [u[0] + 0.006, -y + 0.020, q[0] + 0.006],
                [u[1] - 0.006, y - 0.03, q[1] - 0.03],
                0.0,
            );
            let c = [(u[0] + u[1]) / 2.0, (q[0] + q[1]) / 2.0];
            p.cushion(
                Look::Brass,
                GILT,
                [c[0] - 0.036, -y - 0.022, c[1] - 0.004],
                [c[0] + 0.036, -y + 0.002, c[1] + 0.026],
                0.8,
            );
            p.block(
                Look::Paper,
                [0.72, 0.68, 0.55],
                [c[0] - 0.034, -y + 0.0005, c[1] + 0.040],
                [c[0] + 0.034, -y + 0.002, c[1] + 0.066],
                0.0,
            );
        }
    }
    // shelves
    let (z0, z1) = (ledge + 0.028, h - 0.14);
    let n = 5;
    let step = (z1 - z0) / n as f32;
    let (front, back) = (-y + deep + 0.004, y - 0.014);
    for k in 0..n {
        let z = z0 + step * k as f32;
        if k > 0 {
            p.block(v, wood, [-x + t, front, z - 0.020], [x - t, back, z], 0.003);
        }
        goods(
            p,
            [-x + t + 0.015, x - t - 0.015],
            [front + 0.012, back - 0.006],
            z,
            step - 0.045,
            what,
            k * 211,
        );
    }
    p.mould(
        v,
        wood,
        &[
            [y, h - 0.12],
            [-y + deep - 0.004, h - 0.12],
            [-y + deep - 0.012, h - 0.09],
            [-y + deep - 0.040, h - 0.060],
            [-y + deep - 0.066, h - 0.020],
            [-y + deep - 0.066, h],
            [y, h],
        ],
        -x,
        x,
        [[0.0; 2]; 2],
    );
}

/// One shelf of goods between `x`, from front to back `y`, no taller than `room`.
fn goods(p: &mut Pen, x: P, y: P, z: f32, room: f32, what: Trade, salt: u32) {
    if what == Trade::Books {
        crate::things::books(p, x[0], x[1], y[0] + 0.02, z, room, salt + 1);
        return;
    }
    const LABEL: [C; 7] = [
        [0.46, 0.050, 0.035],
        [0.050, 0.115, 0.250],
        [0.075, 0.215, 0.105],
        [0.590, 0.390, 0.085],
        [0.640, 0.590, 0.440],
        [0.310, 0.135, 0.050],
        [0.120, 0.090, 0.075],
    ];
    let (mid, deep) = ((y[0] + y[1]) / 2.0, y[1] - y[0]);
    let mut u = x[0];
    let mut k = salt;
    while u < x[1] - 0.05 {
        k += 1;
        let c = LABEL[(p.chance(k * 7 + 1) * 6.99) as usize];
        let pick = p.chance(k * 7 + 2);
        // a run of the same thing, as a shopkeeper sets it out
        let run = 2 + (p.chance(k * 7 + 3) * 4.0) as usize;
        match what {
            Trade::Drugs => {
                const GLASS: [C; 5] = [
                    [0.180, 0.070, 0.014],
                    [0.024, 0.050, 0.200],
                    [0.030, 0.125, 0.070],
                    [0.560, 0.570, 0.540],
                    [0.640, 0.630, 0.590],
                ];
                let c = GLASS[(pick * 4.99) as usize];
                let r = 0.032 + 0.022 * p.chance(k * 7 + 4);
                let h = (0.13 + 0.13 * p.chance(k * 7 + 5)).min(room - 0.01);
                for i in 0..run {
                    if u + 2.0 * r > x[1] {
                        u = x[1];
                        break;
                    }
                    let at = [u + r, y[0] + r + 0.012 * p.chance(k * 31 + i as u32), z];
                    bottle(p, at, r, h, c);
                    u += 2.0 * r + 0.006;
                }
            }
            Trade::DryGoods => {
                // bolts of cloth lying on each other
                let w = 0.44_f32.min(x[1] - u);
                if w < 0.20 {
                    break;
                }
                let mut q = z;
                let mut j = 0;
                while q < z + room - 0.075 && j < 5 {
                    let dye = [
                        [0.36, 0.055, 0.050],
                        [0.070, 0.120, 0.260],
                        [0.560, 0.500, 0.380],
                        [0.120, 0.220, 0.140],
                        [0.420, 0.240, 0.300],
                        [0.500, 0.340, 0.100],
                        [0.240, 0.250, 0.290],
                    ][(p.chance(k * 13 + j) * 6.99) as usize];
                    let t = 0.052 + 0.024 * p.chance(k * 13 + j + 50);
                    let e = 0.012 * p.chance(k * 13 + j + 90);
                    p.cushion(
                        Look::Fabric,
                        dye,
                        [u + e, y[0] + 0.01 + e, q],
                        [u + w - 0.012, y[1], q + t],
                        0.35,
                    );
                    q += t + 0.0008;
                    j += 1;
                }
                u += w;
            }
            Trade::Groceries | Trade::Hardware if pick < 0.55 => {
                // tins with a paper label, two high
                let r = 0.040 + 0.014 * p.chance(k * 7 + 4);
                let h = 0.105 + 0.03 * p.chance(k * 7 + 5);
                for i in 0..run {
                    if u + 2.0 * r > x[1] {
                        u = x[1];
                        break;
                    }
                    let high = if 2.0 * h + 0.01 < room && i + 1 < run {
                        2
                    } else {
                        1
                    };
                    for j in 0..high {
                        tin(
                            p,
                            [u + r, y[0] + r + 0.01, z + (h + 0.001) * j as f32],
                            r,
                            h,
                            c,
                        );
                    }
                    u += 2.0 * r + 0.004;
                }
            }
            _ => {
                // cartons, lids a shade lighter
                let w = 0.10 + 0.14 * p.chance(k * 7 + 4);
                let h = (0.10 + 0.16 * p.chance(k * 7 + 5)).min(room - 0.01);
                if u + w > x[1] {
                    u += 0.05;
                    continue;
                }
                let turn = (p.chance(k * 7 + 6) - 0.5) * 0.06;
                let l = deep * 0.42;
                let mut q = p.within(
                    Vec3::new(u + w / 2.0, mid - deep * 0.06, z),
                    Quat::from_rotation_z(turn),
                );
                q.block(
                    Look::Paper,
                    c,
                    [-w / 2.0 + 0.003, -l, 0.0],
                    [w / 2.0 - 0.003, l, h - 0.026],
                    0.002,
                );
                q.block(
                    Look::Paper,
                    c.map(|v| (v * 1.25 + 0.03).min(0.8)),
                    [-w / 2.0 + 0.001, -l - 0.002, h - 0.026],
                    [w / 2.0 - 0.001, l + 0.002, h],
                    0.002,
                );
                q.block(
                    Look::Paper,
                    [0.70, 0.65, 0.50],
                    [-w * 0.30, -l - 0.0022, h * 0.22],
                    [w * 0.30, -l - 0.0004, h * 0.62],
                    0.0,
                );
                u += w + 0.004;
            }
        }
    }
}

fn bottle(p: &mut Pen, at: [f32; 3], r: f32, h: f32, c: C) {
    let s = h * 0.66;
    p.lathe(
        Look::Porcelain,
        c,
        at,
        &[
            [r * 0.92, 0.0],
            [r, 0.004],
            [r, s],
            [r * 0.86, s + h * 0.06],
            [r * 0.40, s + h * 0.13],
            [r * 0.34, h * 0.90],
            [r * 0.50, h * 0.905],
            [r * 0.50, h * 0.93],
            [0.0, h * 0.93],
        ],
        18,
    );
    // glass stopper, paper label
    p.lathe(
        Look::Porcelain,
        [0.60, 0.61, 0.58],
        [at[0], at[1], at[2] + h * 0.93],
        &[
            [r * 0.24, 0.0],
            [r * 0.46, h * 0.025],
            [r * 0.40, h * 0.055],
            [0.0, h * 0.070],
        ],
        12,
    );
    let half = 0.95f32;
    let ring: Vec<P> = (0..=8)
        .map(|k| {
            let t = -FRAC_PI_2 + half * (k as f32 / 4.0 - 1.0);
            [
                at[0] + (r + 0.0012) * t.cos(),
                at[1] + (r + 0.0012) * t.sin(),
            ]
        })
        .chain((0..=8).rev().map(|k| {
            let t = -FRAC_PI_2 + half * (k as f32 / 4.0 - 1.0);
            [
                at[0] + (r + 0.0002) * t.cos(),
                at[1] + (r + 0.0002) * t.sin(),
            ]
        }))
        .collect();
    p.prism(
        Look::Paper,
        [0.72, 0.67, 0.52],
        &ring,
        at[2] + s * 0.25,
        at[2] + s * 0.78,
    );
}

fn tin(p: &mut Pen, at: [f32; 3], r: f32, h: f32, label: C) {
    let steel = [0.58, 0.58, 0.56];
    for (a, z) in [(0.0, 0.007), (h - 0.007, h)] {
        p.lathe(
            Look::Steel,
            steel,
            [at[0], at[1], at[2] + a],
            &[
                [r, 0.0],
                [r + 0.001, 0.002],
                [r + 0.001, z - a - 0.002],
                [r, z - a],
            ],
            20,
        );
    }
    p.lathe(
        Look::Paper,
        label,
        [at[0], at[1], at[2] + 0.007],
        &[[r - 0.0008, 0.0], [r - 0.0008, h - 0.014]],
        20,
    );
    p.lathe(
        Look::Paper,
        [0.72, 0.66, 0.50],
        [at[0], at[1], at[2] + h * 0.36],
        &[[r, 0.0], [r, h * 0.24]],
        20,
    );
}

/// Long oak counter: panelled front to the customer, a marble or oak top, a brass foot rail, and
/// glass over goods at one end.
pub(crate) fn counter(p: &mut Pen, size: [f32; 3], wood: C, what: Trade) {
    let [w, d, h] = size;
    let (x, y) = (w / 2.0, d / 2.0);
    let v = Look::Varnish;
    p.block(
        v,
        wood,
        [-x + 0.02, -y + 0.09, 0.0],
        [x - 0.02, y - 0.05, 0.11],
        0.0,
    );
    let n = (w / 0.62).round().max(1.0) as usize;
    let l = w / n as f32;
    p.block(
        v,
        wood,
        [-x, -y + 0.045, 0.11],
        [x, -y + 0.065, h - 0.040],
        0.0,
    );
    for u in [-x, x - 0.022] {
        p.block(
            v,
            wood,
            [u, -y + 0.065, 0.11],
            [u + 0.022, y, h - 0.040],
            0.002,
        );
    }
    for z in [0.115, 0.46] {
        p.block(
            v,
            wood,
            [-x + 0.022, -y + 0.07, z],
            [x - 0.022, y - 0.02, z + 0.020],
            0.002,
        );
    }
    for k in 0..=n {
        let u = (-x + l * k as f32).clamp(-x + 0.040, x - 0.040);
        p.block(
            v,
            wood,
            [u - 0.040, -y + 0.022, 0.11],
            [u + 0.040, -y + 0.046, h - 0.040],
            0.004,
        );
        if k < n {
            let c = u.max(-x + l * k as f32) + 0.045;
            let e = -x + l * (k + 1) as f32 - 0.045;
            raised(
                p,
                v,
                wood,
                [c + 0.02, e - 0.02],
                [0.19, h - 0.12],
                -y + 0.045,
                -0.014,
                0.035,
            );
        }
    }
    for (z, t) in [(0.11, 0.05), (h - 0.085, 0.045)] {
        p.mould(
            v,
            wood,
            &[
                [-y + 0.045, z],
                [-y + 0.010, z],
                [-y + 0.008, z + t * 0.5],
                [-y + 0.020, z + t],
                [-y + 0.045, z + t],
            ],
            -x,
            x,
            [[0.0; 2]; 2],
        );
    }
    let stone = matches!(what, Trade::Drugs | Trade::Groceries);
    let (look, c) = if stone {
        (Look::Stone, [0.72, 0.71, 0.68])
    } else {
        (v, wood)
    };
    p.within(Vec3::ZERO, Quat::IDENTITY).mould(
        look,
        c,
        &[
            [-y - 0.020, h - 0.034],
            [-y - 0.032, h - 0.020],
            [-y - 0.030, h - 0.006],
            [-y - 0.020, h],
            [y + 0.010, h],
            [y + 0.018, h - 0.010],
            [y + 0.010, h - 0.040],
            [-y - 0.010, h - 0.040],
        ],
        -x - 0.025,
        x + 0.025,
        [[0.0; 2]; 2],
    );
    let rail = [-y - 0.075, 0.17];
    p.bar(
        Look::Brass,
        GILT,
        [-x + 0.05, rail[0], rail[1]],
        [x - 0.05, rail[0], rail[1]],
        0.019,
        14,
    );
    for k in 0..=(w / 1.2).ceil() as usize {
        let n = (w / 1.2).ceil();
        let u = -x + 0.12 + (w - 0.24) * k as f32 / n;
        p.bar(
            Look::Brass,
            GILT,
            [u, rail[0], rail[1]],
            [u, -y + 0.046, rail[1] + 0.05],
            0.010,
            10,
        );
    }
}

/// Brass till of about 1900: scrolled case, rows of round keys, a glass window for the sum.
pub(crate) fn till(p: &mut Pen, w: f32, d: f32, h: f32) {
    let (x, y) = (w / 2.0, d / 2.0);
    let c = [0.66, 0.44, 0.16];
    let l = Look::Brass;
    p.block(
        Look::Varnish,
        [0.17, 0.075, 0.034],
        [-x, -y, 0.0],
        [x, y, 0.135],
        0.006,
    );
    p.block(
        l,
        c,
        [-x + 0.03, -y - 0.004, 0.030],
        [x - 0.03, -y, 0.110],
        0.002,
    );
    p.cushion(
        l,
        GILT,
        [-0.05, -y - 0.030, 0.055],
        [0.05, -y - 0.003, 0.085],
        0.8,
    );
    // side view: keys on a slope, a belly, the window on top
    p.mould(
        l,
        c,
        &[
            [-y + 0.02, 0.135],
            [-y + 0.02, 0.165],
            [-y + 0.11, 0.255],
            [-y + 0.15, 0.300],
            [-y + 0.16, h - 0.17],
            [-y + 0.19, h - 0.13],
            [y - 0.05, h - 0.13],
            [y - 0.02, h - 0.20],
            [y - 0.02, 0.135],
        ],
        -x + 0.025,
        x - 0.025,
        [[0.0; 2]; 2],
    );
    for r in 0..3 {
        for k in 0..8 {
            let u = -x + 0.065 + (w - 0.13) * k as f32 / 7.0;
            let (yy, z) = (-y + 0.040 + 0.030 * r as f32, 0.188 + 0.030 * r as f32);
            let mut q = p.within(Vec3::new(u, yy, z), Quat::from_rotation_x(0.70));
            q.lathe(
                l,
                GILT,
                [0.0, 0.0, -0.010],
                &[[0.004, 0.0], [0.004, 0.024]],
                8,
            );
            q.lathe(
                Look::Porcelain,
                if r == 2 {
                    [0.10, 0.05, 0.05]
                } else {
                    [0.72, 0.70, 0.62]
                },
                [0.0, 0.0, 0.014],
                &[[0.0105, 0.0], [0.0115, 0.003], [0.0095, 0.006]],
                14,
            );
        }
    }
    let (z0, z1) = (h - 0.13, h - 0.03);
    p.block(
        l,
        c,
        [-x + 0.05, -0.05, z0],
        [x - 0.05, 0.05, z0 + 0.014],
        0.002,
    );
    p.block(
        Look::Glass,
        [0.9, 0.92, 0.9],
        [-x + 0.06, -0.042, z0 + 0.014],
        [x - 0.06, -0.038, z1],
        0.0,
    );
    p.block(
        Look::Paper,
        [0.70, 0.66, 0.55],
        [-x + 0.08, -0.010, z0 + 0.014],
        [x - 0.08, -0.004, z1 - 0.02],
        0.0,
    );
    for u in [-x + 0.05, x - 0.062] {
        p.block(l, c, [u, -0.05, z0 + 0.014], [u + 0.012, 0.05, z1], 0.002);
    }
    p.mould(
        l,
        GILT,
        &[
            [-0.06, z1],
            [-0.066, z1 + 0.012],
            [-0.030, z1 + 0.024],
            [0.030, z1 + 0.030],
            [0.060, z1 + 0.012],
            [0.060, z1],
        ],
        -x + 0.035,
        x - 0.035,
        [[0.0; 2]; 2],
    );
    // crank
    p.bar(
        l,
        GILT,
        [x - 0.025, 0.02, 0.27],
        [x + 0.045, 0.02, 0.27],
        0.007,
        10,
    );
    p.bar(
        l,
        GILT,
        [x + 0.040, 0.02, 0.27],
        [x + 0.040, -0.06, 0.24],
        0.006,
        10,
    );
    p.bar(
        Look::Varnish,
        [0.12, 0.05, 0.025],
        [x + 0.036, -0.06, 0.24],
        [x + 0.095, -0.06, 0.24],
        0.012,
        12,
    );
}

/// Oak barrel with iron hoops, open and full, or a crate on a table, a jar on the counter.
pub(crate) fn package(p: &mut Pen, size: [f32; 3], what: Trade) {
    let [w, _, h] = size;
    let r = w / 2.0;
    if h > 0.6 {
        let bulge = |t: f32| r * (0.84 + 0.16 * (1.0 - (2.0 * t - 1.0).powi(2)));
        let staves = 18;
        for k in 0..staves {
            let (a, z) = (
                TAU * k as f32 / staves as f32 + 0.004,
                TAU * (k + 1) as f32 / staves as f32 - 0.004,
            );
            let mid = (a + z) / 2.0;
            let tone = 0.80 + 0.35 * p.chance(k + 30);
            let mut q = p.within(Vec3::ZERO, Quat::from_rotation_z(mid));
            // a stave as bent boards, thin at the ends
            let path: Vec<Vec3> = (0..=8)
                .map(|i| {
                    let t = i as f32 / 8.0;
                    Vec3::new(bulge(t) - 0.010, 0.0, h * t)
                })
                .collect();
            sweep(
                &mut q,
                Look::Wood,
                [0.40 * tone, 0.25 * tone, 0.125 * tone],
                &path,
                Vec3::Y,
                12.0,
                8,
                |t| [0.010, bulge(t) * ((z - a) / 2.0).sin() * 0.985],
            );
        }
        for t in [0.09, 0.27, 0.73, 0.91] {
            let q = bulge(t) + 0.002;
            p.lathe(
                Look::BlackMetal,
                [0.050, 0.046, 0.044],
                [0.0, 0.0, h * t - 0.016],
                &[
                    [q, 0.0],
                    [q + 0.003, 0.002],
                    [q + 0.003, 0.030],
                    [q, 0.032],
                    [q - 0.004, 0.030],
                    [q - 0.004, 0.002],
                    [q, 0.0],
                ],
                36,
            );
        }
        p.lathe(
            Look::Wood,
            [0.30, 0.19, 0.10],
            [0.0, 0.0, 0.03],
            &[[bulge(0.04) - 0.022, 0.0], [bulge(0.04) - 0.022, 0.022]],
            30,
        );
        let c = match what {
            Trade::Groceries => [0.42, 0.055, 0.030],
            Trade::Hardware => [0.13, 0.125, 0.12],
            _ => [0.46, 0.34, 0.18],
        };
        // heaped with apples, or with nails in kegs drawn as coarse lumps
        let lump = if what == Trade::Groceries {
            0.040
        } else {
            0.030
        };
        for k in 0..60 {
            let a = k as f32 * 2.399;
            let d = (k as f32 / 60.0).sqrt() * (r * 0.80 - lump);
            let z = h * 0.93 - 0.06 + 0.07 * (1.0 - (d / r).powi(2)) + 0.012 * p.chance(k + 200);
            let tone = 0.75 + 0.5 * p.chance(k + 300);
            p.cushion(
                Look::Porcelain,
                c.map(|v| v * tone),
                [d * a.cos() - lump, d * a.sin() - lump, z - lump],
                [d * a.cos() + lump, d * a.sin() + lump, z + lump * 0.9],
                1.0,
            );
        }
    } else if w < 0.3 {
        // sweets in a glass jar
        p.lathe(
            Look::Porcelain,
            [0.54, 0.10, 0.075],
            [0.0, 0.0, 0.006],
            &[
                [r * 0.86, 0.0],
                [r * 0.92, h * 0.30],
                [r * 0.80, h * 0.50],
                [0.0, h * 0.54],
            ],
            24,
        );
        p.lathe(
            Look::Glass,
            [0.95, 0.97, 0.96],
            [0.0; 3],
            &[
                [r * 0.92, 0.0],
                [r, 0.01],
                [r, h * 0.66],
                [r * 0.72, h * 0.80],
                [r * 0.70, h * 0.80],
                [r * 0.965, h * 0.655],
                [r * 0.965, 0.012],
                [0.0, 0.005],
            ],
            28,
        );
        p.lathe(
            Look::Porcelain,
            [0.66, 0.67, 0.64],
            [0.0, 0.0, h * 0.802],
            &[
                [r * 0.78, 0.0],
                [r * 0.78, h * 0.03],
                [r * 0.24, h * 0.09],
                [r * 0.30, h * 0.15],
                [0.0, h * 0.198],
            ],
            24,
        );
    } else {
        // slatted crate
        let (x, y) = (r, size[1] / 2.0);
        let c = [0.52, 0.36, 0.19];
        let t = 0.010;
        for (a, z) in [(-x, -x + t), (x - t, x)] {
            p.block(Look::Wood, c, [a, -y, 0.0], [z, y, h * 0.62], 0.001);
        }
        for k in 0..3 {
            let z = h * 0.62 * k as f32 / 3.0 + 0.004;
            for (a, e) in [(-y, -y + t), (y - t, y)] {
                p.block(
                    Look::Wood,
                    c,
                    [-x + t, a, z],
                    [x - t, e, z + h * 0.62 / 3.0 - 0.010],
                    0.001,
                );
            }
        }
        p.block(Look::Wood, c, [-x + t, -y + t, 0.0], [x - t, y - t, t], 0.0);
        goods(
            p,
            [-x + 0.02, x - 0.02],
            [-y + 0.02, y - 0.02],
            t,
            h * 0.9,
            what,
            77,
        );
    }
}

/// Milk-glass shade on a brass rod, hung over a shop.
pub(crate) fn shop_lamp(p: &mut Pen, r: f32, h: f32) {
    p.lathe(
        Look::Brass,
        GILT,
        [0.0, 0.0, h - 0.050],
        &[[0.020, 0.0], [0.040, 0.014], [0.075, 0.034], [0.080, 0.050]],
        24,
    );
    p.bar(
        Look::Brass,
        GILT,
        [0.0, 0.0, 0.27],
        [0.0, 0.0, h - 0.045],
        0.008,
        10,
    );
    p.lathe(
        Look::Brass,
        GILT,
        [0.0, 0.0, 0.215],
        &[[0.060, 0.0], [0.066, 0.012], [0.050, 0.040], [0.014, 0.060]],
        24,
    );
    p.lathe(
        Look::Glow,
        [1.0, 0.86, 0.62],
        [0.0; 3],
        &[
            [0.0, 0.0],
            [r * 0.34, 0.010],
            [r * 0.80, 0.055],
            [r, 0.115],
            [r * 0.86, 0.165],
            [r * 0.46, 0.195],
            [0.058, 0.215],
        ],
        32,
    );
}

/// Pavement in front of a row of shops: flags that settled each their own way, a granite kerb, a
/// brick gutter, the crowned road, lamps, a hydrant and a tree.
pub(crate) fn pavement(b: &Building, m: &mut HouseMesh) {
    let (x0, x1, y0) = sides(b);
    let mut p = Pen::new(m, Vec3::ZERO, 0.0, Owner::default(), b.seed as u32 ^ 0x9a4d);
    let (from, to) = (x0 - 34.0, x1 + 34.0);
    let wide = 3.70;
    let kerb = y0 - HALF - wide;
    let tone = [0.43, 0.42, 0.39];
    let (fx, rows) = (1.22, 3);
    let fy = (wide - 0.16) / rows as f32;
    let n = ((to - from) / fx) as usize;
    // it falls to the gutter and dips where the ground gave way
    let level = |x: f32, y: f32| {
        let dip = (fbm(Vec3::new(x * 0.35, y * 0.35, 1.0), 17, 3) - 0.5) * 0.045;
        0.115 - 0.055 * (y0 - y) / wide + dip * ((y0 - y) / 0.8).clamp(0.0, 1.0)
    };
    for i in 0..n {
        for j in 0..rows {
            let k = (i * 5 + j) as u32;
            let c = Vec3::new(
                from + fx * (i as f32 + 0.5),
                y0 - HALF - fy * (j as f32 + 0.5),
                0.0,
            );
            let h = level(c.x, c.y);
            let t = Quat::from_rotation_y(
                (level(c.x - 0.5, c.y) - level(c.x + 0.5, c.y)).atan()
                    + (p.chance(k) - 0.5) * 0.010,
            ) * Quat::from_rotation_x(
                (level(c.x, c.y + 0.5) - level(c.x, c.y - 0.5)).atan()
                    + (p.chance(k + 7000) - 0.5) * 0.010,
            );
            let shade = 0.84 + 0.22 * p.chance(k + 9000);
            p.within(c.with_z(h), t).block(
                Look::Concrete,
                tone.map(|v| v * shade),
                [-fx / 2.0 + 0.004, -fy / 2.0 + 0.004, -0.35],
                [fx / 2.0 - 0.004, fy / 2.0 - 0.004, 0.0],
                0.010,
            );
        }
    }
    let stones = ((to - from) / 1.45) as usize;
    for i in 0..stones {
        let k = i as u32 + 12_000;
        let x = from + 1.45 * i as f32;
        let z = 0.052 + 0.014 * (p.chance(k) - 0.5);
        let g = 0.30 + 0.09 * p.chance(k + 500);
        p.within(
            Vec3::new(x, kerb + 0.08, z),
            Quat::from_rotation_y((p.chance(k + 900) - 0.5) * 0.014),
        )
        .block(
            Look::Stone,
            [g * 1.02, g, g * 0.96],
            [0.003, -0.08, -0.40],
            [1.447, 0.078, 0.0],
            0.018,
        );
    }
    // gutter of bricks on edge
    let clay = masonry::PLUM;
    let bricks = ((to - from) / 0.212) as usize;
    for i in 0..bricks {
        for j in 0..4 {
            let k = (i * 4 + j) as u32 + 30_000;
            let c = clay.pick(p.chance(k), p.chance(k + 1));
            let x = from + 0.212 * (i as f32 + if j % 2 == 0 { 0.0 } else { 0.5 });
            let z = -0.085 - 0.012 * (j as f32 - 1.5).abs().mul_add(-1.0, 1.5)
                + 0.006 * p.chance(k + 2);
            p.block(
                Look::Brick,
                c.map(|v| v * 0.85),
                [x + 0.004, kerb - 0.065 * (j + 1) as f32 + 0.004, -0.2],
                [x + 0.208, kerb - 0.065 * j as f32 - 0.003, z],
                0.006,
            );
        }
    }
    let road = kerb - 0.262;
    let rows: Vec<Vec<Vec3>> = (0..=260)
        .map(|i| {
            let x = from + (to - from) * i as f32 / 260.0;
            (0..=70)
                .map(|j| {
                    let d = 14.0 * j as f32 / 70.0;
                    let crown = 0.17 * (1.0 - ((d - 7.0) / 7.0).powi(2));
                    let wear = (fbm(Vec3::new(x * 0.6, d * 0.6, 0.0), 41, 4) - 0.5) * 0.055;
                    let ruts = -0.018 * (-((d - 4.3) / 0.35).powi(2)).exp()
                        - 0.018 * (-((d - 5.9) / 0.35).powi(2)).exp();
                    Vec3::new(
                        x,
                        road - d,
                        -0.095 + crown + wear * (d / 0.6).min(1.0) + ruts,
                    )
                })
                .collect()
        })
        .collect();
    p.cloth(Look::Asphalt, [0.085, 0.085, 0.088], &rows, 0.10);
    let mid = (x0 + x1) / 2.0;
    for k in -2..=2 {
        let x = mid + 13.5 * k as f32 + 5.2;
        street_lamp(&mut p, [x, kerb + 0.55, level(x, kerb + 0.55)]);
        let x = x + 1.7;
        bench(&mut p, [x, kerb + 0.62, level(x, kerb + 0.62)]);
    }
    let x = mid - 5.6;
    hydrant(&mut p, [x, kerb + 0.45, level(x, kerb + 0.45)]);
}

/// Cast-iron lamp post with five globes.
fn street_lamp(p: &mut Pen, at: [f32; 3]) {
    let green = [0.022, 0.045, 0.034];
    let mut q = p.within(Vec3::from(at) - Vec3::Z * 0.02, Quat::IDENTITY);
    let l = Look::BlackMetal;
    q.lathe(
        l,
        green,
        [0.0; 3],
        &[
            [0.200, 0.0],
            [0.200, 0.09],
            [0.165, 0.12],
            [0.160, 0.34],
            [0.120, 0.42],
            [0.128, 0.47],
            [0.095, 0.56],
            [0.082, 0.85],
            [0.094, 0.89],
            [0.070, 0.94],
        ],
        8,
    );
    let ring: Vec<P> = (0..64)
        .map(|k| {
            let t = k as f32 / 64.0 * TAU;
            let r = 0.062 - 0.007 * (t * 8.0).cos().max(0.0);
            [r * t.cos(), r * t.sin()]
        })
        .collect();
    q.prism(l, green, &ring, 0.94, 2.72);
    q.lathe(
        l,
        green,
        [0.0, 0.0, 2.72],
        &[
            [0.074, 0.0],
            [0.090, 0.03],
            [0.060, 0.07],
            [0.066, 0.20],
            [0.110, 0.27],
            [0.110, 0.30],
            [0.045, 0.34],
            [0.038, 0.62],
            [0.060, 0.66],
        ],
        20,
    );
    let globe = |q: &mut Pen, c: Vec3, r: f32| {
        q.lathe(
            l,
            green,
            [c.x, c.y, c.z],
            &[[0.030, 0.0], [r * 0.62, 0.030], [r * 0.62, 0.045]],
            18,
        );
        let ball: Vec<P> = (0..=14)
            .map(|k| {
                let t = PI * (0.13 + 0.87 * k as f32 / 14.0);
                [(r * t.sin()).max(0.0), r - r * t.cos() + 0.035 - r * 0.08]
            })
            .collect();
        q.lathe(
            Look::Porcelain,
            [0.80, 0.79, 0.73],
            [c.x, c.y, c.z],
            &ball,
            24,
        );
        q.lathe(
            l,
            green,
            [c.x, c.y, c.z + 2.0 * r + 0.018],
            &[[0.020, 0.0], [0.014, 0.018], [0.018, 0.030], [0.0, 0.060]],
            12,
        );
    };
    globe(&mut q, Vec3::Z * 3.38, 0.165);
    for k in 0..4 {
        let t = TAU * k as f32 / 4.0;
        let d = Vec3::new(t.cos(), t.sin(), 0.0);
        let path = curve(
            &[
                Vec3::Z * 3.00 + d * 0.05,
                Vec3::Z * 2.88 + d * 0.20,
                Vec3::Z * 2.90 + d * 0.38,
                Vec3::Z * 3.02 + d * 0.44,
            ],
            6,
        );
        sweep(&mut q, l, green, &path, d.cross(Vec3::Z), 2.0, 10, |_| {
            [0.016, 0.016]
        });
        globe(&mut q, Vec3::Z * 3.02 + d * 0.44, 0.130);
    }
}

/// Slatted bench with scrolled iron ends, its back to the road.
fn bench(p: &mut Pen, at: [f32; 3]) {
    let mut q = p.within(Vec3::from(at), Quat::from_rotation_z(PI));
    let l = Look::BlackMetal;
    let w = 0.80;
    for x in [-w + 0.10, 0.0, w - 0.10] {
        let line = |v: &[[f32; 2]]| -> Vec<Vec3> {
            curve(
                &v.iter()
                    .map(|c| Vec3::new(x, c[0], c[1]))
                    .collect::<Vec<_>>(),
                6,
            )
        };
        for path in [
            line(&[
                [-0.24, 0.0],
                [-0.20, 0.10],
                [-0.24, 0.30],
                [-0.27, 0.41],
                [-0.10, 0.415],
                [0.16, 0.38],
            ]),
            line(&[
                [0.26, 0.0],
                [0.17, 0.14],
                [0.15, 0.36],
                [0.22, 0.62],
                [0.30, 0.86],
                [0.36, 0.88],
            ]),
            line(&[
                [-0.23, 0.42],
                [-0.28, 0.55],
                [-0.20, 0.64],
                [0.00, 0.65],
                [0.22, 0.63],
            ]),
        ] {
            sweep(&mut q, l, IRON, &path, Vec3::X, 3.0, 10, |_| [0.018, 0.011]);
        }
    }
    let wood = [0.33, 0.175, 0.080];
    for k in 0..6 {
        let t = k as f32 / 5.0;
        let c = Vec3::new(0.0, -0.225 + 0.37 * t, 0.434 - 0.028 * t * t);
        q.within(c, Quat::from_rotation_x(-0.10 * t)).block(
            Look::Varnish,
            wood,
            [-w, -0.029, -0.011],
            [w, 0.029, 0.013],
            0.005,
        );
    }
    for k in 0..5 {
        let t = k as f32 / 4.0;
        let c = Vec3::new(0.0, 0.142 + 0.150 * t, 0.505 + 0.335 * t);
        q.within(c, Quat::from_rotation_x(FRAC_PI_2 - 0.38)).block(
            Look::Varnish,
            wood,
            [-w, -0.032, -0.011],
            [w, 0.032, 0.011],
            0.005,
        );
    }
}

fn hydrant(p: &mut Pen, at: [f32; 3]) {
    let red = [0.42, 0.040, 0.028];
    let mut q = p.within(Vec3::from(at), Quat::IDENTITY);
    q.lathe(
        Look::Paint,
        red,
        [0.0, 0.0, -0.02],
        &[
            [0.150, 0.0],
            [0.150, 0.050],
            [0.105, 0.065],
            [0.098, 0.46],
            [0.135, 0.475],
            [0.135, 0.510],
            [0.118, 0.525],
            [0.105, 0.60],
            [0.066, 0.67],
            [0.030, 0.695],
            [0.030, 0.745],
            [0.0, 0.750],
        ],
        28,
    );
    for (yaw, r) in [(0.0, 0.052), (PI, 0.052), (-FRAC_PI_2, 0.070)] {
        let turn = Quat::from_rotation_z(yaw) * Quat::from_rotation_y(FRAC_PI_2);
        q.within(Vec3::Z * 0.38, turn).lathe(
            Look::Paint,
            red,
            [0.0; 3],
            &[
                [r, 0.06],
                [r, 0.135],
                [r + 0.016, 0.140],
                [r + 0.016, 0.170],
                [r * 0.6, 0.180],
                [0.016, 0.182],
                [0.016, 0.205],
                [0.0, 0.206],
            ],
            20,
        );
    }
}
