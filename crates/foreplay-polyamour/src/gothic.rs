// SPDX-License-Identifier: MPL-2.0
//! The Gothic kit: pointed arches, rib vaults, tracery, buttresses, portals (`foreplay-polyamour::gothic`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Everything flat is drawn in the frame of a wall [`Cell`]: `u` to the right seen from outside,
//! `y` up, `z` out of the face. Curves come from circles only, as the masons drew them: arches
//! from two centres, foils from lobes round a middle, flying arches from one. Parts that repeat
//! are shapes of unit size in [`Kit`] that are placed at the size they are needed.

use crate::building_mesh::triangulate_region;
use crate::building_model::{BuildingModel, Contact, Stuff};
use crate::building_openings::inset_outline;
use crate::building_pieces::{PieceLod, PieceMesh, PieceVertex};
use crate::building_trim::{join, soft_box, stone_paths, sweep, tube};
use crate::classical::{Frame, lid, plan_solid, run_profile, skin, turned, v2, v3, worn};
use crate::classical_column::ball;
use crate::roman_arch::{Cell, courses, outward, prism, stone, vault_web};
use crate::stained_glass::irons;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

// ---------------------------------------------------------------------------------------------
// Curves

/// Arch from two centres on the springing line. `radius / span` is 1 for the equilateral arch,
/// more for a lancet, less for a dropped arch, 0.5 for a half circle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pointed {
    pub span: f64,
    pub radius: f64,
}

impl Pointed {
    pub fn new(span: f64, ratio: f64) -> Self {
        Self {
            span,
            radius: span * ratio.max(0.5),
        }
    }
    pub fn equilateral(span: f64) -> Self {
        Self::new(span, 1.0)
    }
    /// The arch of this span that rises `rise` metres, at least half the span.
    pub fn rising(span: f64, rise: f64) -> Self {
        let h = span * 0.5;
        let rise = rise.max(h);
        Self {
            span,
            radius: (h * h + rise * rise) / (2.0 * h),
        }
    }
    /// How far each centre lies beyond the middle.
    pub fn centre(&self) -> f64 {
        self.radius - self.span * 0.5
    }
    /// Height of the point over the springing, `d` metres outside the line.
    pub fn rise(&self, d: f64) -> f64 {
        let (r, c) = (self.radius + d, self.centre());
        (r * r - c * c).max(0.0).sqrt()
    }
    /// Half width at the height `y`, `d` metres outside the line.
    pub fn half_at(&self, y: f64, d: f64) -> f64 {
        let r = self.radius + d;
        ((r * r - y * y).max(0.0).sqrt() - self.centre()).max(0.0)
    }
    /// Point on the right half at the share `t` of the way from the foot to the point.
    pub fn at(&self, t: f64, d: f64) -> DVec2 {
        let (r, c) = (self.radius + d, self.centre());
        let a = (c / r).clamp(-1.0, 1.0).acos() * t;
        v2(r * a.cos() - c, r * a.sin())
    }
    /// The line from the right foot over the point to the left foot, `n` steps each side.
    pub fn line(&self, d: f64, n: usize) -> Vec<DVec2> {
        let n = n.max(1);
        let right: Vec<DVec2> = (0..=n).map(|i| self.at(i as f64 / n as f64, d)).collect();
        let left: Vec<DVec2> = right[..n].iter().rev().map(|p| v2(-p.x, p.y)).collect();
        right.into_iter().chain(left).collect()
    }
}

/// One opening in a plate of tracery.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Light {
    Lancet {
        x: f64,
        sill: f64,
        spring: f64,
        arch: Pointed,
    },
    /// `n` lobes in a circle of the radius `r`; the first lobe points along `turn`.
    Foil {
        c: DVec2,
        r: f64,
        n: u32,
        turn: f64,
    },
    Round {
        c: DVec2,
        r: f64,
    },
    /// Petal of a rose that widens outwards: half widths at `y[0]` and `y[1]`, then a round head.
    Petal {
        y: [f64; 2],
        half: [f64; 2],
    },
}

impl Light {
    /// Outline anticlockwise, `d` metres larger all round. The number of points does not change.
    pub fn outline(&self, d: f64) -> Vec<DVec2> {
        match *self {
            Self::Lancet {
                x,
                sill,
                spring,
                arch,
            } => {
                let mut p = vec![
                    v2(x - arch.span * 0.5 - d, sill - d),
                    v2(x + arch.span * 0.5 + d, sill - d),
                ];
                p.extend(arch.line(d, 9).into_iter().map(|q| q + v2(x, spring)));
                p
            }
            Self::Round { c, r } => (0..32)
                .map(|i| c + DVec2::from_angle(TAU * f64::from(i) / 32.0) * (r + d))
                .collect(),
            Self::Foil { c, r, n, turn } => {
                let n = n.max(3);
                let b = PI / f64::from(n);
                let lobe = r * b.sin() / (1.0 + b.sin()) * 1.05;
                let a = r - lobe;
                let q = lobe + d;
                let t = a * b.cos() + (q * q - (a * b.sin()).powi(2)).max(0.0).sqrt();
                let open = (t * b.sin()).atan2(t * b.cos() - a);
                let k = 10;
                (0..n)
                    .flat_map(|i| {
                        let e = turn + TAU * f64::from(i) / f64::from(n);
                        let mid = c + DVec2::from_angle(e) * a;
                        (0..k).map(move |j| {
                            mid + DVec2::from_angle(
                                e - open + 2.0 * open * f64::from(j) / f64::from(k),
                            ) * q
                        })
                    })
                    .collect()
            }
            Self::Petal { y, half } => {
                let head = (0..=12).map(|i| {
                    let a = PI * f64::from(i) / 12.0;
                    v2(a.cos() * half[1], y[1] + a.sin() * half[1])
                });
                let p: Vec<DVec2> = [v2(-half[0], y[0]), v2(half[0], y[0])]
                    .into_iter()
                    .chain(head)
                    .collect();
                inset_outline(&p, -d)
            }
        }
    }
}

/// The lights of a window `arch` wide with `n` lancets: circles touch the arch and the lancets
/// under them, halves are divided again while their number is even. `bar` is the stone between.
pub fn window_lights(
    x: f64,
    sill: f64,
    spring: f64,
    arch: Pointed,
    n: u32,
    bar: f64,
    out: &mut Vec<Light>,
) {
    let s = arch.span;
    if n >= 2 && n % 2 == 0 {
        let half = Pointed {
            span: s * 0.5,
            radius: arch.radius * 0.5,
        };
        let (r, c, rho) = (arch.radius, arch.centre(), half.radius);
        let big = (r * r - c * c) / (2.0 * (r + rho));
        let y = (2.0 * rho * big + big * big).sqrt();
        if big > bar * 1.6 {
            out.push(Light::Foil {
                c: v2(x, spring + y),
                r: big - bar * 0.62,
                n: if big > 0.75 { 6 } else { 4 },
                turn: FRAC_PI_2,
            });
        }
        for e in [-1.0, 1.0] {
            window_lights(x + e * s * 0.25, sill, spring, half, n / 2, bar, out);
        }
    } else if n >= 3 {
        // an odd number: stepped lancets
        let w = s / f64::from(n);
        for i in 0..n {
            let u = (f64::from(i) + 0.5) * w - s * 0.5;
            let small = Pointed {
                span: w - bar,
                radius: (w - bar) * arch.radius / s,
            };
            let top = arch.half_at(0.0, 0.0).min(
                (arch.radius.powi(2) - (u.abs() + w * 0.5 + arch.centre()).powi(2))
                    .max(0.0)
                    .sqrt(),
            );
            out.push(Light::Lancet {
                x: x + u,
                sill,
                spring: spring + (top - small.rise(0.0) * 0.6).max(0.0),
                arch: small,
            });
        }
    } else {
        let b = (bar * 0.5).min(s * 0.3);
        out.push(Light::Lancet {
            x,
            sill: sill + b,
            spring,
            arch: Pointed {
                span: s - 2.0 * b,
                radius: arch.radius - b,
            },
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Meshes

fn flat_cap(m: &mut PieceMesh, loops: &[Vec<DVec2>], z: f64, n: f64) {
    let k = m.vertices.len() as u32;
    for q in loops.iter().flatten() {
        m.vertices.push(PieceVertex {
            pos: q.extend(z).as_vec3().to_array(),
            normal: [0.0, 0.0, n as f32],
            uv: q.as_vec2().to_array(),
            edge: 0.3,
        });
    }
    for t in triangulate_region(loops) {
        let t = if n > 0.0 { t } else { [t[0], t[2], t[1]] };
        m.indices.extend(t.map(|i| i + k));
    }
}

/// Plate of stone with the outline `outer` between `z[0]` and `z[1]`, cut by `lights` whose edges
/// are hollowed `chamfer` wide on both faces.
pub fn pierced(outer: &[DVec2], lights: &[Light], z: [f64; 2], chamfer: f64) -> PieceMesh {
    let deep = (z[1] - z[0]) * 0.40;
    let cut = [(0.0, 1.0), (0.14, 0.80), (0.22, 0.42), (1.0, 0.0)];
    let mut m = skin(
        &[z[0], z[1]].map(|z| outer.iter().map(|p| p.extend(z)).collect::<Vec<_>>()),
        true,
    );
    let mut rim = vec![outer.to_vec()];
    for l in lights {
        let row = |d: f64, z: f64| {
            let mut p: Vec<DVec3> = l.outline(d).iter().map(|q| q.extend(z)).collect();
            p.reverse();
            p
        };
        let mut rows: Vec<Vec<DVec3>> = cut
            .iter()
            .map(|(a, d)| row(d * chamfer, z[0] + a * deep))
            .collect();
        rows.extend(
            cut.iter()
                .rev()
                .map(|(a, d)| row(d * chamfer, z[1] - a * deep)),
        );
        join(&mut m, &skin(&rows, true));
        let mut p = l.outline(chamfer);
        p.reverse();
        rim.push(p);
    }
    flat_cap(&mut m, &rim, z[0], -1.0);
    flat_cap(&mut m, &rim, z[1], 1.0);
    m
}

/// Closed solid over rings of points, with flat ends. The rings may run either way round.
pub fn closed(mut rows: Vec<Vec<DVec3>>) -> PieceMesh {
    let Some((first, last)) = rows.first().zip(rows.last()) else {
        return PieceMesh::default();
    };
    let mid = |r: &[DVec3]| r.iter().sum::<DVec3>() / r.len().max(1) as f64;
    let newell = |r: &[DVec3]| {
        let c = mid(r);
        (0..r.len())
            .map(|i| (r[i] - c).cross(r[(i + 1) % r.len()] - c))
            .sum::<DVec3>()
    };
    let (na, nb) = (
        newell(first).normalize_or(DVec3::Y),
        newell(last).normalize_or(DVec3::Y),
    );
    let away = (mid(&rows[1.min(rows.len() - 1)]) - mid(first)).dot(na) < 0.0;
    let (na, nb) = if away { (-na, -nb) } else { (na, nb) };
    if away {
        rows.iter_mut().for_each(|r| r.reverse());
    }
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -na));
    join(&mut m, &lid(&rows[rows.len() - 1], nb));
    m
}

/// Runs a closed section, listed either way round, through frames.
pub fn run_section(section: &[DVec2], frames: &[Frame]) -> PieceMesh {
    let (Some(a), Some(b)) = (frames.first(), frames.last()) else {
        return PieceMesh::default();
    };
    let along = (b.at - a.at).dot(a.out.cross(a.up)) * turn_area(section);
    let mut p = section.to_vec();
    if along > 0.0 {
        p.reverse();
    }
    run_profile(&p, frames, false)
}

/// Leaded pane that fills a light, seen from both sides. Its uv places the picture: in a lancet it
/// counts openings from the left edge and from the sill, in a round light radii from the middle, in
/// a petal radii from the middle of its head. See [`crate::stained_glass`].
pub fn pane(l: &Light, z: f64) -> PieceMesh {
    let p = l.outline(0.015);
    let mut m = PieceMesh::default();
    flat_cap(&mut m, std::slice::from_ref(&p), z - 0.006, -1.0);
    flat_cap(&mut m, std::slice::from_ref(&p), z + 0.006, 1.0);
    // the thin edge, so that a pane is a solid
    let n = p.len();
    for i in 0..n {
        let (a, b) = (p[i], p[(i + 1) % n]);
        let out = -(b - a).perp().normalize_or_zero();
        let k = m.vertices.len() as u32;
        for (q, z) in [
            (a, z - 0.006),
            (b, z - 0.006),
            (b, z + 0.006),
            (a, z + 0.006),
        ] {
            m.vertices.push(PieceVertex {
                pos: q.extend(z).as_vec3().to_array(),
                normal: out.extend(0.0).as_vec3().to_array(),
                uv: [0.0; 2],
                edge: 0.3,
            });
        }
        m.indices.extend([0, 1, 2, 0, 2, 3].map(|i| i + k));
    }
    for v in &mut m.vertices {
        let p = v2(f64::from(v.pos[0]), f64::from(v.pos[1]));
        let q = match *l {
            Light::Lancet { x, sill, arch, .. } => {
                v2((p.x - x) / arch.span + 0.5, (p.y - sill) / arch.span)
            }
            Light::Foil { c, r, .. } | Light::Round { c, r } => (p - c) / r,
            Light::Petal { y, half } => v2(p.x, p.y - y[1]) / half[1],
        };
        v.uv = q.as_vec2().to_array();
    }
    m
}

/// Turn that takes X to the wall, Y up and Z out of the cell.
pub fn cell_turn(c: &Cell) -> DMat3 {
    let o = c.out();
    DMat3::from_cols(DVec3::Y.cross(o), DVec3::Y, o)
}
/// Turn that takes X to `out` and Y up: for sections seen from the side.
pub fn side_turn(out: DVec3) -> DMat3 {
    DMat3::from_cols(out, DVec3::Y, out.cross(DVec3::Y))
}
/// Wall cell of 1 m from `at` facing `out`, so that `u` counts metres from `at`.
pub fn axis_cell(at: DVec3, out: DVec3) -> Cell {
    Cell::flat(at, at + DVec3::Y.cross(out))
}

/// Section of an arch order as (outside the soffit, out of the wall): a roll on the edge between
/// two hollows.
pub fn order_section(depth: f64, z: [f64; 2]) -> Vec<DVec2> {
    let r = (depth * 0.30).min((z[1] - z[0]) * 0.24);
    let c = v2(r, z[1] - r);
    let mut p = vec![
        v2(r * 0.55, z[0]),
        v2(r * 0.55, z[1] - r * 2.5),
        v2(r * 0.95, z[1] - r * 2.15),
    ];
    p.extend(
        (0..=6).map(|i| c + DVec2::from_angle(-PI * 0.62 - 1.24 * PI * f64::from(i) / 6.0) * r),
    );
    p.extend([
        v2(r * 2.15, z[1] - r * 0.95),
        v2(r * 2.5, z[1] - r * 0.30),
        v2(depth, z[1] - r * 0.30),
        v2(depth, z[0]),
    ]);
    p
}

/// Section of a hood mould that throws the rain off, `d` outside the soffit.
pub fn hood_section(d: f64, z: f64, s: f64) -> Vec<DVec2> {
    vec![
        v2(d, z),
        v2(d + s * 0.25, z + s * 0.35),
        v2(d + s * 0.35, z + s * 0.95),
        v2(d + s * 0.55, z + s),
        v2(d + s, z + s * 0.25),
        v2(d + s, z),
    ]
}

fn turn_area(p: &[DVec2]) -> f64 {
    (0..p.len())
        .map(|i| p[i].perp_dot(p[(i + 1) % p.len()]))
        .sum()
}

/// Lays an arch of wedge stones with a joint in the point: `n` stones each side. Returns them from
/// the right foot to the left.
#[allow(clippy::too_many_arguments)]
pub fn pointed_ring(
    m: &mut BuildingModel,
    cell: &Cell,
    u: f64,
    spring: f64,
    arch: &Pointed,
    section: &[DVec2],
    n: u32,
    stuff: Stuff,
) -> Vec<u32> {
    let n = n.max(1);
    let wear = 0.006;
    let small = inset_outline(
        section,
        if turn_area(section) > 0.0 {
            wear
        } else {
            -wear
        },
    );
    let depth = section
        .iter()
        .fold([f64::MAX, f64::MIN], |a, p| [a[0].min(p.x), a[1].max(p.x)]);
    let deep = section
        .iter()
        .fold([f64::MAX, f64::MIN], |a, p| [a[0].min(p.y), a[1].max(p.y)]);
    let point = |q: &DVec2, t: f64, e: f64| {
        let p = arch.at(t, q.x);
        v3(u + p.x * e, spring + p.y, q.y)
    };
    let mut ids = Vec::new();
    for (side, e) in [(0, 1.0), (1, -1.0)] {
        for k in 0..n {
            let k = if side == 0 { k } else { n - 1 - k };
            let (t0, t1) = (f64::from(k) / f64::from(n), f64::from(k + 1) / f64::from(n));
            let w = wear / (arch.radius * 1.2);
            let parts = (12 / n).clamp(2, 5);
            let make = |inset: bool, parts: u32| {
                let row =
                    |s: &[DVec2], t: f64| s.iter().map(|q| point(q, t, e)).collect::<Vec<_>>();
                let mut rows = Vec::new();
                if inset {
                    rows.push(row(&small, t0));
                }
                for i in 0..=parts {
                    let f = f64::from(i) / f64::from(parts);
                    let (a, b) = if inset { (t0 + w, t1 - w) } else { (t0, t1) };
                    rows.push(row(section, a + (b - a) * f));
                }
                if inset {
                    rows.push(row(&small, t1));
                }
                outward(cell.bend(closed(rows)))
            };
            let Some(id) = m.once(make(true, parts), stuff) else {
                continue;
            };
            let p = m.pieces[id as usize];
            let mut far = make(false, 1.max(parts / 2));
            far.vertices
                .iter_mut()
                .for_each(|v| (0..3).for_each(|k| v.pos[k] -= p.m[k][3]));
            let s = &mut m.shapes[p.shape as usize];
            s.lods[0].min_px = 40.0;
            s.lods.push(PieceLod {
                mesh: far,
                min_px: 0.0,
            });
            if let Some(&prev) = ids.last() {
                let t = if side == 0 { t0 } else { t1 };
                let mid = (depth[0] + depth[1]) * 0.5;
                let q = arch.at(t, mid);
                let d = (arch.at(t + 0.001, 0.0) - arch.at(t - 0.001, 0.0)).normalize_or(DVec2::Y);
                let nor = if side == 1 && k == n - 1 {
                    v3(-1.0, 0.0, 0.0)
                } else {
                    v3(d.x * e, d.y, 0.0) * e
                };
                m.contacts.push(Contact {
                    a: prev,
                    b: id,
                    point: cell.at(u + q.x * e, spring + q.y, (deep[0] + deep[1]) * 0.5),
                    normal: cell.dir(nor).normalize_or(DVec3::Y),
                    area: (depth[1] - depth[0]) * (deep[1] - deep[0]),
                });
            }
            ids.push(id);
        }
    }
    ids
}

// ---------------------------------------------------------------------------------------------
// Walls

/// Opening that a wall is laid round.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gap {
    /// Arch with the outside of its ring `d` metres beyond the soffit.
    Arch {
        u: f64,
        sill: f64,
        spring: f64,
        arch: Pointed,
        d: f64,
    },
    Round {
        u: f64,
        y: f64,
        r: f64,
    },
    Box {
        u: [f64; 2],
        y: [f64; 2],
    },
}

impl Gap {
    /// Lowest and highest point, and heights where a course must end.
    fn levels(&self) -> Vec<f64> {
        match *self {
            Self::Arch {
                sill,
                spring,
                arch,
                d,
                ..
            } => vec![sill, spring, spring + arch.rise(d)],
            Self::Round { y, r, .. } => vec![y - r, y, y + r],
            Self::Box { y, .. } => y.to_vec(),
        }
    }
    /// Left and right edge at the height `y`.
    fn sides(&self, y: f64) -> [f64; 2] {
        match *self {
            Self::Arch {
                u, spring, arch, d, ..
            } => {
                let h = if y <= spring {
                    arch.span * 0.5 + d
                } else {
                    arch.half_at(y - spring, d)
                };
                [u - h, u + h]
            }
            Self::Round { u, y: c, r } => {
                let h = (r * r - (y - c).powi(2)).max(0.0).sqrt();
                [u - h, u + h]
            }
            Self::Box { u, .. } => u,
        }
    }
    fn curved(&self, y: f64) -> bool {
        match *self {
            Self::Arch { spring, .. } => y > spring,
            Self::Round { .. } => true,
            Self::Box { .. } => false,
        }
    }
}

/// Coursed wall from `u[0]` to `u[1]` and `y[0]` to `y[1]` between the depths `z`, laid round
/// `gaps`. Joints change from course to course; stones at a gap follow its curve.
#[allow(clippy::too_many_arguments)]
pub fn wall_round(
    m: &mut BuildingModel,
    cell: &Cell,
    u: [f64; 2],
    y: [f64; 2],
    z: [f64; 2],
    size: DVec2,
    gaps: &[Gap],
    wear: f64,
    stuff: Stuff,
) {
    let mut levels: Vec<f64> = gaps
        .iter()
        .flat_map(Gap::levels)
        .chain(y)
        .filter(|v| *v >= y[0] - 1e-9 && *v <= y[1] + 1e-9)
        .collect();
    levels.sort_by(f64::total_cmp);
    levels.dedup_by(|a, b| (*a - *b).abs() < 0.03);
    let mut row = 0;
    for w in levels.windows(2) {
        for c in courses(w[0], w[1], size.y) {
            row += 1;
            let mid = (c[0] + c[1]) * 0.5;
            let mut open: Vec<&Gap> = gaps
                .iter()
                .filter(|g| {
                    let l = g.levels();
                    l[0] < mid && mid < l[l.len() - 1]
                })
                .collect();
            open.sort_by(|a, b| a.sides(mid)[0].total_cmp(&b.sides(mid)[0]));
            let steps = if open.iter().any(|g| g.curved(mid)) {
                ((c[1] - c[0]) / 0.22).ceil().clamp(2.0, 8.0) as usize
            } else {
                1
            };
            let ys: Vec<f64> = (0..=steps)
                .map(|i| c[0] + (c[1] - c[0]) * i as f64 / steps as f64)
                .collect();
            for k in 0..=open.len() {
                let left: Vec<f64> = ys
                    .iter()
                    .map(|y| {
                        if k == 0 {
                            u[0]
                        } else {
                            open[k - 1].sides(*y)[1].clamp(u[0], u[1])
                        }
                    })
                    .collect();
                let right: Vec<f64> = ys
                    .iter()
                    .map(|y| {
                        if k == open.len() {
                            u[1]
                        } else {
                            open[k].sides(*y)[0].clamp(u[0], u[1])
                        }
                    })
                    .collect();
                if left.iter().zip(&right).all(|(l, r)| r - l < 0.03) {
                    continue;
                }
                let (a, b) = (
                    left.iter().copied().fold(f64::MIN, f64::max),
                    right.iter().copied().fold(f64::MAX, f64::min),
                );
                let mut cuts = Vec::new();
                let n = ((b - a) / size.x).round();
                if n >= 1.0 && b - a > size.x * 0.8 {
                    let shift = if row % 2 == 0 { 0.0 } else { 0.5 };
                    cuts.extend(
                        (0..=n as usize)
                            .map(|i| a + (b - a) * (i as f64 + shift) / n)
                            .filter(|x| *x > a + 0.12 && *x < b - 0.12),
                    );
                    // leave the slanted ends to the outer stones
                }
                for i in 0..=cuts.len() {
                    let lo = |j: usize| if i == 0 { left[j] } else { cuts[i - 1] };
                    let hi = |j: usize| {
                        if i == cuts.len() {
                            right[j].max(left[j] + 0.004)
                        } else {
                            cuts[i]
                        }
                    };
                    let edge = |f: &dyn Fn(usize) -> f64, plain: bool| -> Vec<DVec2> {
                        let q: Vec<usize> = if plain {
                            vec![0, steps]
                        } else {
                            (0..=steps).collect()
                        };
                        q.into_iter().map(|j| v2(f(j), ys[j])).collect()
                    };
                    let mut p = edge(&hi, i < cuts.len() || k == open.len());
                    p.extend(edge(&lo, i > 0 || k == 0).into_iter().rev());
                    p.dedup_by(|a, b| a.distance(*b) < 0.003);
                    if p.len() > 2 && turn_area(&p) > 0.01 {
                        stone(m, cell, &p, z, wear, stuff);
                    }
                }
            }
        }
    }
}

/// Runs a moulding along a cell from `u[0]` to `u[1]`, cut into stones about `length` long.
#[allow(clippy::too_many_arguments)]
pub fn string_course(
    m: &mut BuildingModel,
    cell: &Cell,
    u: [f64; 2],
    y: f64,
    z: f64,
    profile: &[DVec2],
    length: f64,
    stuff: Stuff,
) {
    for p in stone_paths(&[cell.at(u[0], y, z), cell.at(u[1], y, z)], length, 0.002) {
        m.once(outward(sweep(profile, &p, DVec3::Y, false)), stuff);
    }
}

/// Ledge with a steep top and a drip below, `out` by `h`.
pub fn drip(out: f64, h: f64) -> Vec<DVec2> {
    vec![
        v2(-0.05, 0.0),
        v2(out * 0.30, 0.0),
        v2(out * 0.42, h * 0.16),
        v2(out * 0.80, h * 0.20),
        v2(out * 0.86, h * 0.10),
        v2(out, h * 0.14),
        v2(out, h * 0.40),
        v2(0.0, h),
        v2(-0.05, h),
        v2(-0.05, 0.0),
    ]
}
/// Cornice of a hollow full of leaves under a square edge.
pub fn cornice(out: f64, h: f64) -> Vec<DVec2> {
    let mut p = vec![
        v2(-0.05, 0.0),
        v2(out * 0.12, 0.0),
        v2(out * 0.18, h * 0.10),
    ];
    p.extend((0..=5).map(|i| {
        let a = FRAC_PI_2 * f64::from(i) / 5.0;
        v2(
            out * (0.12 + 0.62 * (1.0 - a.cos())),
            h * (0.14 + 0.46 * a.sin()),
        )
    }));
    p.extend([
        v2(out * 0.90, h * 0.62),
        v2(out, h * 0.70),
        v2(out, h * 0.88),
        v2(0.0, h),
        v2(-0.05, h),
        v2(-0.05, 0.0),
    ]);
    p
}

/// Window of real tracery with leaded glass. `arch` is the opening in the wall, `n` its lancets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowSpec {
    pub sill: f64,
    pub spring: f64,
    pub arch: Pointed,
    pub lights: u32,
    pub bar: f64,
    pub z: [f64; 2],
    pub glazed: bool,
    pub stuff: Stuff,
}

/// Lays a window. The `tint` of its panes tells a material what to draw in the glass: above 0 it is
/// the width of a lancet, -1 is a round light, -2 and below a petal of a [`rose`].
pub fn window(m: &mut BuildingModel, cell: &Cell, u: f64, s: &WindowSpec) {
    let mut l = Vec::new();
    window_lights(0.0, s.sill, s.spring, s.arch, s.lights, s.bar, &mut l);
    let outer = Light::Lancet {
        x: 0.0,
        sill: s.sill,
        spring: s.spring,
        arch: s.arch,
    };
    let mut outer = outer.outline(0.0);
    // under the springing no arch stones line the opening: the plate reaches into the wall there
    let (h, j) = (s.arch.span * 0.5, 0.44);
    outer.retain(|p| p.y > s.spring + 1e-6);
    let first = outer
        .iter()
        .position(|p| p.x > 0.0 && outer.iter().all(|q| q.x <= 0.0 || q.y >= p.y))
        .unwrap_or(0);
    outer.rotate_left(first);
    outer.extend([
        v2(-h, s.spring),
        v2(-h - j, s.spring),
        v2(-h - j, s.sill),
        v2(h + j, s.sill),
        v2(h + j, s.spring),
        v2(h, s.spring),
    ]);
    let (at, turn) = (cell.at(u, 0.0, 0.0), cell_turn(cell));
    let plate = m.shape(pierced(&outer, &l, s.z, s.bar * 0.36), s.stuff);
    m.place(plate, at, turn, DVec3::ONE);
    if s.glazed {
        let z = (s.z[0] + s.z[1]) * 0.5;
        let was = (m.bears, m.tint);
        m.bears = false;
        let mut bars = PieceMesh::default();
        for q in &l {
            if let Light::Foil { c, r, n, turn: t } = *q {
                m.tint = -1.0;
                let g = m.shape(
                    pane(
                        &Light::Foil {
                            c: DVec2::ZERO,
                            r,
                            n,
                            turn: t,
                        },
                        z,
                    ),
                    Stuff::StainedGlass,
                );
                m.place(g, at + turn * c.extend(0.0), turn, DVec3::ONE);
            } else {
                m.tint = if let Light::Lancet { arch, .. } = q {
                    arch.span as f32
                } else {
                    -1.0
                };
                let g = m.shape(pane(q, z), Stuff::StainedGlass);
                m.place(g, at, turn, DVec3::ONE);
            }
            if let Light::Lancet {
                x,
                sill,
                spring,
                arch,
            } = *q
            {
                for y in irons(arch.span, spring - sill) {
                    let y = sill + y;
                    join(
                        &mut bars,
                        &soft_box(
                            v3(x - arch.span * 0.5 - 0.02, y - 0.014, z + 0.008),
                            v3(x + arch.span * 0.5 + 0.02, y + 0.014, z + 0.036),
                            0.003,
                        ),
                    );
                }
            }
        }
        if !bars.indices.is_empty() {
            let b = m.shape(bars, Stuff::WroughtIron);
            m.tint = was.1;
            m.place(b, at, turn, DVec3::ONE);
        }
        (m.bears, m.tint) = was;
    }
}

/// Rose window of wedge-shaped stones: a hub and rings of petals, each ring with twice as many as
/// the one inside it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoseSpec {
    pub radius: f64,
    pub petals: u32,
    pub rings: u32,
    pub z: [f64; 2],
    pub bar: f64,
    pub stuff: Stuff,
}

pub fn rose(m: &mut BuildingModel, cell: &Cell, u: f64, y: f64, s: &RoseSpec) {
    let (at, turn) = (cell.at(u, y, 0.0), cell_turn(cell));
    let (zm, rings) = ((s.z[0] + s.z[1]) * 0.5, s.rings.max(1));
    let hub = s.radius * 0.17;
    let put = |m: &mut BuildingModel, outer: &[DVec2], lights: &[Light], n: u32, shift: f64| {
        let plate = m.shape(pierced(outer, lights, s.z, s.bar * 0.40), s.stuff);
        let panes: Vec<u32> = lights
            .iter()
            .map(|l| m.shape(pane(l, zm), Stuff::StainedGlass))
            .collect();
        for i in 0..n {
            let t = turn * DMat3::from_rotation_z(-TAU * (f64::from(i) + shift) / f64::from(n));
            m.place(plate, at, t, DVec3::ONE);
            let bears = std::mem::replace(&mut m.bears, false);
            let (was, petal) = (m.tint, -2.0 - (f64::from(i) / f64::from(n)) as f32);
            for (p, l) in panes.iter().zip(lights) {
                m.tint = if matches!(l, Light::Petal { .. }) {
                    petal
                } else {
                    -1.0
                };
                m.place(*p, at, t, DVec3::ONE);
            }
            (m.tint, m.bears) = (was, bears);
        }
    };
    let circle: Vec<DVec2> = (0..48)
        .map(|i| DVec2::from_angle(TAU * f64::from(i) / 48.0) * hub)
        .collect();
    put(
        m,
        &circle,
        &[Light::Foil {
            c: DVec2::ZERO,
            r: hub - s.bar * 0.7,
            n: s.petals.clamp(6, 12),
            turn: 0.0,
        }],
        1,
        0.0,
    );
    let step = (s.radius - hub) / f64::from(rings);
    for k in 0..rings {
        let n = s.petals.max(4) << k;
        let (r0, r1) = (hub + step * f64::from(k), hub + step * f64::from(k + 1));
        let a = PI / f64::from(n);
        let arc = |r: f64, a0: f64, a1: f64| {
            (0..=6).map(move |i| {
                let a = a0 + (a1 - a0) * f64::from(i) / 6.0;
                v2(a.sin(), a.cos()) * r
            })
        };
        let outer: Vec<DVec2> = arc(r0, -a, a).chain(arc(r1, a, -a)).collect();
        let b = s.bar * 0.5;
        // the head touches both sides and the outer edge; small circles fill the corners
        let head = (r1 - b * 1.5) * a.sin() / (1.0 + a.sin()) - b * 0.6;
        let top = r1 - b * 1.7 - head;
        let y0 = r0 + b * 1.3;
        let mut lights = vec![Light::Petal {
            y: [y0, top],
            half: [((y0 * a.sin() - b) / a.cos()).max(0.03), head],
        }];
        // the largest circle between the head, the side and the outer edge
        let spot = |r: f64| {
            let (d, away) = (b * 0.8 + r, r1 - b * 1.5 - r);
            DVec2::from_angle(FRAC_PI_2 - a + (d / away).min(1.0).asin()) * away
        };
        let (mut lo, mut hi) = (0.0, head);
        for _ in 0..30 {
            let r = (lo + hi) * 0.5;
            if spot(r).distance(v2(0.0, top)) > head + r + b * 0.8 {
                lo = r
            } else {
                hi = r
            }
        }
        if lo > 0.05 {
            lights.extend([-1.0, 1.0].map(|e| Light::Round {
                c: spot(lo) * v2(e, 1.0),
                r: lo,
            }));
        }
        put(m, &outer, &lights, n, 0.0);
    }
}

/// Moulded ring of stones round a rose.
pub fn round_ring(
    m: &mut BuildingModel,
    cell: &Cell,
    u: f64,
    y: f64,
    radius: f64,
    section: &[DVec2],
    n: u32,
    stuff: Stuff,
) {
    let n = n.max(6);
    let half = PI / f64::from(n);
    let frames: Vec<Frame> = (0..=4)
        .map(|i| {
            let a = -half + 2.0 * half * f64::from(i) / 4.0;
            Frame {
                at: v3(a.sin(), a.cos(), 0.0) * radius,
                out: v3(a.sin(), a.cos(), 0.0),
                up: DVec3::Z,
            }
        })
        .collect();
    let s = m.shape(outward(run_section(section, &frames)), stuff);
    let (at, turn) = (cell.at(u, y, 0.0), cell_turn(cell));
    let first = m.pieces.len() as u32;
    for i in 0..n {
        m.place(
            s,
            at,
            turn * DMat3::from_rotation_z(-2.0 * half * f64::from(i)),
            DVec3::ONE,
        );
    }
    let size = section
        .iter()
        .fold([f64::MAX, f64::MIN, f64::MAX, f64::MIN], |a, p| {
            [a[0].min(p.x), a[1].max(p.x), a[2].min(p.y), a[3].max(p.y)]
        });
    for i in 0..n {
        let a = 2.0 * half * (f64::from(i) + 0.5);
        m.contacts.push(Contact {
            a: first + i,
            b: first + (i + 1) % n,
            point: at
                + turn
                    * (v3(a.sin(), a.cos(), 0.0) * (radius + (size[0] + size[1]) * 0.5)
                        + DVec3::Z * (size[2] + size[3]) * 0.5),
            normal: turn * v3(a.cos(), -a.sin(), 0.0),
            area: (size[1] - size[0]) * (size[3] - size[2]),
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Carving, all of unit size

/// Leaf that stands on y = 0, 1 high and curls over towards +Z with a knob at its tip.
pub fn leaf() -> PieceMesh {
    let line = |t: f64| {
        v2(
            0.06 + 0.10 * t + 0.42 * smooth(0.45, 1.0, t),
            1.02 * (t * 1.35).min(1.0).powf(0.9) - 0.30 * smooth(0.72, 1.0, t),
        )
    };
    let rows: Vec<Vec<DVec3>> = (0..=12)
        .map(|i| {
            let t = f64::from(i) / 12.0;
            let p = line(t);
            let d = (line((t + 0.02).min(1.0)) - line((t - 0.02).max(0.0))).normalize_or(DVec2::Y);
            let n = v2(d.y, -d.x);
            let w = (0.13 + 0.17 * (PI * (0.15 + 0.80 * t)).sin())
                * (1.0 + 0.20 * (t * 5.0 * PI).cos());
            let mut r = Vec::new();
            for back in [false, true] {
                for j in 0..7 {
                    let s = f64::from(if back { 6 - j } else { j }) / 3.0 - 1.0;
                    // a rib in the middle, edges bent forward
                    let q = p + n
                        * (if back {
                            -0.05
                        } else {
                            0.05 * (1.0 - s.abs() * 3.0).max(0.0)
                        } + 0.09 * s * s);
                    r.push(v3(s * w, q.y, q.x));
                }
            }
            r
        })
        .collect();
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::Y));
    join(&mut m, &lid(&rows[12], v3(0.0, -0.6, 0.8)));
    let mut m = outward(m);
    join(&mut m, &ball(v3(0.0, 0.70, 0.60), DVec3::splat(0.125), 6));
    m
}

fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Puts a copy of `p` into `m`: scaled, turned and moved.
pub fn add(m: &mut PieceMesh, p: &PieceMesh, at: DVec3, turn: DMat3, k: f64) {
    let mut q = p.clone();
    for v in &mut q.vertices {
        v.pos = (at + turn * DVec3::from(v.pos.map(f64::from)) * k)
            .as_vec3()
            .to_array();
        v.normal = (turn * DVec3::from(v.normal.map(f64::from)))
            .as_vec3()
            .to_array();
    }
    join(m, &q);
}

fn octagon(r: f64) -> Vec<DVec2> {
    (0..8)
        .map(|i| DVec2::from_angle(TAU * (f64::from(i) + 0.5) / 8.0) * r)
        .collect()
}

/// Leaf capital for a shaft of the radius 1: from the ring at y = 0 to the slab at y = `h`.
pub fn leaf_capital(h: f64, leaves: u32) -> PieceMesh {
    let top = 1.0 + 0.36 * h;
    let mut bell = vec![
        v2(0.92, 0.0),
        v2(1.14, 0.03 * h),
        v2(1.17, 0.07 * h),
        v2(1.10, 0.11 * h),
        v2(1.0, 0.13 * h),
    ];
    bell.extend((1..=6).map(|i| {
        let t = f64::from(i) / 6.0;
        v2(1.0 + (top - 1.10) * t.powf(2.6), (0.13 + 0.65 * t) * h)
    }));
    let mut m = turned(&bell, 20);
    let one = leaf();
    for (ring, (n, y, k)) in [(leaves, 0.12, 0.44), (leaves, 0.36, 0.52)]
        .into_iter()
        .enumerate()
    {
        for i in 0..n {
            let a = TAU * (f64::from(i) + 0.5 * ring as f64) / f64::from(n);
            let t = DMat3::from_rotation_y(a);
            add(
                &mut m,
                &one,
                t * v3(0.0, y * h, 0.92 + 0.10 * ring as f64),
                t,
                k * h,
            );
        }
    }
    let slab = [
        v2(-0.10, 0.78 * h),
        v2(-0.02, 0.80 * h),
        v2(0.0, 0.84 * h),
        v2(0.0, 0.90 * h),
        v2(0.05, 0.92 * h),
        v2(0.05, 0.985 * h),
        v2(0.03, h),
    ];
    join(&mut m, &plan_solid(&octagon(top * 1.08), &slab));
    m
}

/// Moulded base for a shaft of the radius 1 on an eight-sided plinth, `h` high.
pub fn shaft_base(h: f64) -> PieceMesh {
    let mut m = plan_solid(
        &octagon(1.55),
        &[
            v2(-0.02, 0.0),
            v2(0.0, 0.03 * h),
            v2(0.0, 0.55 * h),
            v2(-0.04, 0.58 * h),
        ],
    );
    let mut p = vec![v2(1.0, 0.58 * h)];
    p.extend((0..=6).map(|i| {
        let a = -FRAC_PI_2 + PI * f64::from(i) / 6.0;
        v2(1.30 + 0.12 * a.cos(), 0.67 * h + 0.09 * h * a.sin())
    }));
    p.extend([v2(1.16, 0.80 * h), v2(1.12, 0.85 * h)]);
    p.extend((0..=5).map(|i| {
        let a = -FRAC_PI_2 + PI * f64::from(i) / 5.0;
        v2(1.07 + 0.08 * a.cos(), 0.92 * h + 0.05 * h * a.sin())
    }));
    p.push(v2(0.98, h));
    join(&mut m, &turned(&p, 20));
    m
}

/// Bud of leaves on a stalk, 1 high: ends a gable or a pinnacle.
pub fn finial() -> PieceMesh {
    let mut m = turned(
        &[
            v2(0.09, 0.0),
            v2(0.07, 0.20),
            v2(0.13, 0.25),
            v2(0.13, 0.30),
            v2(0.065, 0.35),
            v2(0.05, 0.62),
            v2(0.10, 0.70),
            v2(0.12, 0.80),
            v2(0.05, 0.95),
            v2(0.0, 1.0),
        ],
        10,
    );
    let one = leaf();
    for i in 0..4 {
        let t = DMat3::from_rotation_y(FRAC_PI_2 * f64::from(i));
        add(&mut m, &one, t * v3(0.0, 0.30, 0.03), t, 0.42);
    }
    m
}

/// Slender spire 1 high on a square 0.36 wide, with leaves up its edges and a finial.
pub fn spirelet(leaves: u32) -> PieceMesh {
    let half = 0.18;
    let ring = |r: f64, y: f64| {
        [(-r, r), (r, r), (r, -r), (-r, -r)]
            .map(|(x, z)| v3(x, y, z))
            .to_vec()
    };
    let rows = [
        ring(half + 0.025, 0.0),
        ring(half + 0.025, 0.02),
        ring(half, 0.035),
        ring(0.022, 0.84),
    ];
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::Y));
    join(&mut m, &lid(&rows[3], DVec3::Y));
    let mut m = outward(m);
    let one = leaf();
    for k in 0..4 {
        let t = DMat3::from_rotation_y(PI * 0.25 + FRAC_PI_2 * f64::from(k));
        for i in 0..leaves {
            let f = (f64::from(i) + 0.45) / f64::from(leaves);
            let r = (half * (1.0 - f) + 0.022 * f) * std::f64::consts::SQRT_2;
            add(
                &mut m,
                &one,
                t * v3(0.0, 0.03 + 0.80 * f, r - 0.012),
                t,
                0.10 * (1.0 - 0.35 * f),
            );
        }
    }
    add(&mut m, &finial(), v3(0.0, 0.80, 0.0), DMat3::IDENTITY, 0.20);
    m
}

/// Draped figure 1 high on a small block, facing +Z. `kind` changes folds, arms and what it holds;
/// `crown` makes a king.
pub fn statue(kind: u32, crown: bool) -> PieceMesh {
    let f = f64::from(kind);
    // height, half width, half depth, depth of the folds
    let table = [
        [0.035, 0.148, 0.120, 0.13],
        [0.09, 0.142, 0.115, 0.13],
        [0.22, 0.132, 0.106, 0.12],
        [0.38, 0.126, 0.099, 0.11],
        [0.50, 0.122, 0.092, 0.09],
        [0.585, 0.119, 0.086, 0.07],
        [0.64, 0.121, 0.085, 0.06],
        [0.73, 0.128, 0.080, 0.04],
        [0.785, 0.118, 0.068, 0.02],
        [0.815, 0.088, 0.056, 0.01],
        [0.835, 0.052, 0.046, 0.0],
        [0.865, 0.036, 0.038, 0.0],
        [0.88, 0.030, 0.034, 0.0],
    ];
    let at = |y: f64| -> [f64; 3] {
        let i = table
            .iter()
            .position(|r| r[0] >= y)
            .unwrap_or(table.len() - 1)
            .max(1);
        let (a, b) = (table[i - 1], table[i]);
        let t = smooth(a[0], b[0], y);
        [1, 2, 3].map(|k| a[k] + (b[k] - a[k]) * t)
    };
    let (rows_n, cols) = (34, 84);
    let rows: Vec<Vec<DVec3>> = (0..=rows_n)
        .map(|i| {
            let y = 0.035 + 0.845 * f64::from(i) / f64::from(rows_n);
            let [w, d, fold] = at(y);
            (0..cols)
                .map(|j| {
                    let a = TAU * f64::from(j) / f64::from(cols);
                    let (s, c) = a.sin_cos();
                    let front = s.max(0.0);
                    // long folds down the skirt, curved ones across the front where the cloak is lifted
                    let long =
                        ((14.0 + (kind % 3) as f64) * a + f * 1.7 + 2.2 * y * (f + 1.0).sin())
                            .sin();
                    let swag = (34.0 * (y + 0.10 * (c + 0.25 * (f * 2.0).sin()).powi(2)) + f).sin()
                        * front
                        * smooth(0.24, 0.34, y)
                        * smooth(0.62, 0.50, y);
                    let k = 1.0
                        + fold
                            * (long.abs().powf(0.6)
                                * long.signum()
                                * (1.0 - 0.6 * front * smooth(0.24, 0.34, y))
                                + 0.30 * swag);
                    v3(c * w * k, y, s * d * k)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::Y));
    join(&mut m, &lid(&rows[rows_n as usize], DVec3::Y));
    let mut m = outward(m);
    join(
        &mut m,
        &plan_solid(&octagon(0.135), &worn(0.0, 0.04, 0.006)),
    );
    // arms: shoulder, elbow, hand
    let up = if kind % 2 == 0 { 0.10 } else { 0.0 };
    for (e, hand) in [
        (-1.0, v3(-0.045, 0.60 + up, 0.115)),
        (1.0, v3(0.055, 0.585, 0.110)),
    ] {
        let line = [
            v3(0.112 * e, 0.765, 0.0),
            v3(0.142 * e, 0.665, 0.008),
            v3(0.138 * e, 0.585, 0.045),
            hand,
        ];
        join(&mut m, &tube(&line[..3], 0.041, 9));
        join(&mut m, &tube(&line[2..], 0.035, 9));
        join(&mut m, &ball(line[2], DVec3::splat(0.043), 5));
        join(&mut m, &ball(line[0], DVec3::splat(0.044), 5));
        join(&mut m, &ball(hand, v3(0.020, 0.024, 0.018), 5));
        // hanging sleeve
        join(
            &mut m,
            &soft_box(
                v3(0.108 * e - 0.018, 0.44, 0.030),
                v3(0.108 * e + 0.018, 0.58, 0.075),
                0.012,
            ),
        );
    }
    match kind % 3 {
        0 => join(
            &mut m,
            &tube(
                &[v3(-0.045, 0.40, 0.125), v3(-0.052, 0.86, 0.120)],
                0.009,
                7,
            ),
        ),
        1 => join(
            &mut m,
            &soft_box(v3(-0.045, 0.565, 0.118), v3(0.045, 0.665, 0.145), 0.006),
        ),
        _ => join(
            &mut m,
            &tube(&[v3(-0.01, 0.52, 0.128), v3(0.045, 0.70, 0.122)], 0.013, 8),
        ),
    }
    // head with hair, beard, nose
    let h = v3(0.0, 0.925, 0.010);
    join(&mut m, &ball(h, v3(0.042, 0.058, 0.048), 9));
    join(
        &mut m,
        &ball(h + v3(0.0, 0.016, -0.012), v3(0.051, 0.057, 0.050), 9),
    );
    join(
        &mut m,
        &ball(h + v3(0.0, -0.034, -0.016), v3(0.061, 0.058, 0.040), 8),
    );
    join(
        &mut m,
        &ball(h + v3(0.0, -0.004, 0.045), v3(0.0075, 0.017, 0.009), 5),
    );
    if kind % 4 != 3 || crown {
        join(
            &mut m,
            &ball(h + v3(0.0, -0.045, 0.022), v3(0.032, 0.045, 0.027), 8),
        );
    }
    if crown {
        join(
            &mut m,
            &turned(
                &[
                    v2(0.050, 0.955),
                    v2(0.053, 0.955),
                    v2(0.057, 0.985),
                    v2(0.050, 0.985),
                    v2(0.050, 0.955),
                ],
                16,
            ),
        );
        for i in 0..8 {
            let a = TAU * f64::from(i) / 8.0;
            join(
                &mut m,
                &ball(
                    v3(a.cos() * 0.054, 0.990, a.sin() * 0.054),
                    v3(0.010, 0.014, 0.010),
                    4,
                ),
            );
        }
    }
    m
}

/// Beast that leans out from the wall and spits the rain, 1 long from z = 0.
pub fn gargoyle() -> PieceMesh {
    let t = [
        [-0.05, 0.10, 0.13, 0.0],
        [0.10, 0.11, 0.13, 0.01],
        [0.35, 0.095, 0.11, 0.05],
        [0.58, 0.062, 0.075, 0.12],
        [0.70, 0.058, 0.070, 0.16],
        [0.78, 0.080, 0.085, 0.18],
        [0.88, 0.070, 0.062, 0.17],
        [1.0, 0.040, 0.034, 0.145],
    ];
    let rows: Vec<Vec<DVec3>> = t
        .iter()
        .map(|r| {
            (0..14)
                .map(|j| {
                    let a = TAU * f64::from(j) / 14.0;
                    v3(-a.cos() * r[1], r[3] + a.sin() * r[2], r[0])
                })
                .collect()
        })
        .collect();
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::Z));
    join(&mut m, &lid(&rows[7], DVec3::Z));
    let mut m = outward(m);
    for e in [-1.0, 1.0] {
        join(
            &mut m,
            &ball(v3(0.095 * e, -0.02, 0.18), v3(0.050, 0.110, 0.115), 6),
        );
        join(
            &mut m,
            &ball(v3(0.085 * e, -0.13, 0.30), v3(0.032, 0.040, 0.090), 5),
        );
        join(
            &mut m,
            &ball(v3(0.062 * e, 0.275, 0.745), v3(0.018, 0.055, 0.026), 5),
        );
        join(
            &mut m,
            &soft_box(
                v3(0.10 * e - 0.012, 0.07, 0.08),
                v3(0.10 * e + 0.012, 0.25, 0.36),
                0.010,
            ),
        );
    }
    join(
        &mut m,
        &ball(v3(0.0, 0.085, 0.88), v3(0.040, 0.020, 0.085), 5),
    );
    m
}

/// Little house over the head of a figure, 1 wide: three gables on a half octagon and a spire.
pub fn canopy() -> PieceMesh {
    let mut m = plan_solid(
        &octagon(0.50),
        &[
            v2(-0.10, 0.0),
            v2(0.0, 0.05),
            v2(0.0, 0.16),
            v2(0.05, 0.19),
            v2(0.05, 0.25),
            v2(-0.02, 0.28),
        ],
    );
    for i in 0..8 {
        let t = DMat3::from_rotation_y(TAU * f64::from(i) / 8.0);
        let g = prism(
            &[v2(-0.19, 0.0), v2(0.19, 0.0), v2(0.0, 0.36)],
            0.0,
            0.08,
            0.01,
        );
        add(&mut m, &g, t * v3(0.0, 0.14, 0.44), t, 1.0);
    }
    join(
        &mut m,
        &plan_solid(
            &octagon(0.34),
            &[
                v2(0.0, 0.27),
                v2(0.0, 0.50),
                v2(0.05, 0.53),
                v2(0.05, 0.58),
                v2(-0.30, 1.15),
            ],
        ),
    );
    m
}

/// Bundle of unit shapes that the parts below are put together from.
#[derive(Clone, Debug)]
pub struct Kit {
    pub stuff: Stuff,
    /// Radius 1, height 1.
    pub shaft: u32,
    /// Radius 1 of the shaft; heights [`Kit::BASE`] and [`Kit::CAP`].
    pub base: u32,
    pub cap: u32,
    pub leaf: u32,
    pub finial: u32,
    pub spire: u32,
    pub saints: Vec<u32>,
    pub kings: Vec<u32>,
    pub gargoyle: u32,
    pub canopy: u32,
    pub cube: u32,
}

impl Kit {
    pub const BASE: f64 = 1.5;
    pub const CAP: f64 = 2.2;

    pub fn new(m: &mut BuildingModel, stuff: Stuff) -> Self {
        let round = |n: usize| {
            let p = [v2(1.0, 0.0), v2(1.0, 1.0)];
            let mut s = turned(&p, n);
            let ring = |y: f64| {
                (0..n)
                    .map(|i| {
                        let a = TAU * i as f64 / n as f64;
                        v3(a.cos(), y, -a.sin())
                    })
                    .collect::<Vec<_>>()
            };
            join(&mut s, &lid(&ring(0.0), -DVec3::Y));
            join(&mut s, &lid(&ring(1.0), DVec3::Y));
            s
        };
        let far = |fine: PieceMesh, far: PieceMesh, px: f32| {
            vec![
                PieceLod {
                    mesh: fine,
                    min_px: px,
                },
                PieceLod {
                    mesh: far,
                    min_px: 0.0,
                },
            ]
        };
        let shaft = m.shape_lods(far(round(18), round(8), 26.0), stuff);
        let base = m.shape_lods(
            far(
                shaft_base(Self::BASE),
                plan_solid(&octagon(1.4), &worn(0.0, Self::BASE, 0.1)),
                22.0,
            ),
            stuff,
        );
        let cap_far = turned(
            &[
                v2(1.0, 0.0),
                v2(1.25, 0.5),
                v2(1.9, 1.7),
                v2(1.9, 2.2),
                v2(0.0, 2.2),
            ],
            8,
        );
        let cap = m.shape_lods(far(leaf_capital(Self::CAP, 8), cap_far, 30.0), stuff);
        let leaf_ = m.shape(leaf(), stuff);
        let finial = m.shape(finial(), stuff);
        let spire = m.shape(spirelet(6), stuff);
        let saints = (0..5).map(|k| m.shape(statue(k, false), stuff)).collect();
        let kings = (0..4)
            .map(|k| m.shape(statue(k + 7, true), stuff))
            .collect();
        let gargoyle = m.shape(gargoyle(), stuff);
        let canopy = m.shape(canopy(), stuff);
        let cube = m.shape(
            soft_box(v3(-0.5, 0.0, -0.5), v3(0.5, 1.0, 0.5), 0.012),
            stuff,
        );
        Self {
            stuff,
            shaft,
            base,
            cap,
            leaf: leaf_,
            finial,
            spire,
            saints,
            kings,
            gargoyle,
            canopy,
            cube,
        }
    }

    /// Slender column of the radius `r` from base to the top of its capital, `h` high. Tall
    /// shafts come in lengths of at most 6 m with a ring between.
    pub fn colonnette(&self, m: &mut BuildingModel, at: DVec3, r: f64, h: f64, turn: DMat3) {
        let (b, c) = (Self::BASE * r, Self::CAP * r);
        m.place(self.base, at, turn, DVec3::splat(r));
        let len = (h - b - c).max(0.01);
        let n = (len / 6.0).ceil().max(1.0);
        for i in 0..n as u32 {
            m.place(
                self.shaft,
                at + DVec3::Y * (b + len * f64::from(i) / n),
                turn,
                v3(r, len / n, r),
            );
        }
        m.place(self.cap, at + DVec3::Y * (h - c), turn, DVec3::splat(r));
    }
    /// Plain shaft without base or capital.
    pub fn stave(&self, m: &mut BuildingModel, at: DVec3, r: f64, h: f64) {
        let n = (h / 6.0).ceil().max(1.0);
        for i in 0..n as u32 {
            m.place(
                self.shaft,
                at + DVec3::Y * h * f64::from(i) / n,
                DMat3::IDENTITY,
                v3(r, h / n, r),
            );
        }
    }
    /// Block about the middle of its foot.
    pub fn block(&self, m: &mut BuildingModel, at: DVec3, size: DVec3, turn: DMat3) -> u32 {
        m.place(self.cube, at, turn, size)
    }
    /// Pinnacle `h` high on a square `w` wide: shaft with four gables, spire with leaves.
    pub fn pinnacle(&self, m: &mut BuildingModel, at: DVec3, turn: DMat3, w: f64, h: f64) {
        let low = h * 0.36;
        self.block(m, at, v3(w, low, w), turn);
        self.block(
            m,
            at + DVec3::Y * low,
            v3(w * 1.18, w * 0.14, w * 1.18),
            turn,
        );
        for i in 0..4 {
            let t = turn * DMat3::from_rotation_y(FRAC_PI_2 * f64::from(i));
            m.place(
                self.leaf,
                at + t * v3(0.0, low + w * 0.12, w * 0.46),
                t,
                DVec3::splat(w * 0.7),
            );
        }
        let up = h - low - w * 0.14;
        m.place(
            self.spire,
            at + DVec3::Y * (low + w * 0.14),
            turn,
            v3(w / 0.40, up, w / 0.40),
        );
    }
    pub fn figure(&self, m: &mut BuildingModel, at: DVec3, turn: DMat3, h: f64, k: usize) {
        m.place(
            self.saints[k % self.saints.len()],
            at,
            turn,
            DVec3::splat(h),
        );
    }
}

/// Pierced parapet along a cell between `u[0]` and `u[1]`: a rail over a row of foils, with posts.
#[allow(clippy::too_many_arguments)]
pub fn parapet(
    m: &mut BuildingModel,
    cell: &Cell,
    u: [f64; 2],
    y: f64,
    z: f64,
    h: f64,
    foils: u32,
    stuff: Stuff,
) {
    let len = u[1] - u[0];
    let n = (len / (h * 1.9)).round().max(1.0);
    let w = len / n;
    let k = 3;
    let r = (w / f64::from(k) * 0.5).min((h - 0.34) * 0.5);
    let outer = [
        v2(-w * 0.5, 0.0),
        v2(w * 0.5, 0.0),
        v2(w * 0.5, h - 0.14),
        v2(-w * 0.5, h - 0.14),
    ];
    let l: Vec<Light> = (0..k)
        .map(|i| Light::Foil {
            c: v2(
                (f64::from(i) + 0.5) / f64::from(k) * w - w * 0.5,
                (h - 0.14) * 0.5,
            ),
            r: r - 0.03,
            n: foils,
            turn: FRAC_PI_2,
        })
        .collect();
    let panel = m.shape(pierced(&outer, &l, [-0.09, 0.09], 0.035), stuff);
    let rail = [
        v2(0.0, 0.0),
        v2(0.13, 0.0),
        v2(0.17, 0.04),
        v2(0.17, 0.09),
        v2(0.10, 0.14),
        v2(-0.10, 0.14),
        v2(-0.17, 0.09),
        v2(-0.17, 0.04),
        v2(-0.13, 0.0),
    ];
    let top = m.shape(
        outward(run_section(
            &rail,
            &[-0.5, 0.5].map(|e| Frame {
                at: v3(e * w, h - 0.14, 0.0),
                out: DVec3::Z,
                up: DVec3::Y,
            }),
        )),
        stuff,
    );
    let turn = cell_turn(cell);
    for i in 0..n as u32 {
        let at = cell.at(u[0] + w * (f64::from(i) + 0.5), y, z);
        m.place(panel, at, turn, DVec3::ONE);
        m.place(top, at, turn, DVec3::ONE);
    }
}

// ---------------------------------------------------------------------------------------------
// Vaults

/// Quarter of an arch from a support to the crown, as (inwards, up) at the share `t` of its length:
/// `stilt` metres straight up, then a circle that starts upright, or an ellipse if it is flat.
pub fn limb(d: f64, h: f64, stilt: f64, t: f64) -> DVec2 {
    let h = (h - stilt).max(0.05);
    let (r, end) = if h >= d {
        let r = (d * d + h * h) / (2.0 * d);
        (r, (h / r).clamp(0.0, 1.0).asin())
    } else {
        (d, FRAC_PI_2)
    };
    let len = r * end;
    let s = t.clamp(0.0, 1.0) * (stilt + len) - stilt;
    if s <= 0.0 {
        return v2(0.0, stilt + s);
    }
    let a = s / len * end;
    if h >= d {
        v2(r - r * a.cos(), stilt + r * a.sin())
    } else {
        v2(d - d * a.cos(), stilt + h * a.sin())
    }
}

/// Gives the vertices of the course `v` of a web their place on its flat plan as `uv`. `mid` is
/// where the origin of the mesh lies.
fn lay_flat(
    mesh: &mut PieceMesh,
    at: &dyn Fn(f64, f64, f64) -> DVec3,
    plan: &Flat,
    v: [f64; 2],
    mid: DVec3,
) {
    for q in &mut mesh.vertices {
        let p = mid + DVec3::from(q.pos.map(f64::from));
        // nearest point of the face: a few steps from the middle of the course
        let mut w = v2(0.5, (v[0] + v[1]) * 0.5);
        for _ in 0..6 {
            const E: f64 = 1e-3;
            let o = at(w.x, w.y, 0.0);
            let (du, dv) = (
                (at(w.x + E, w.y, 0.0) - o) / E,
                (o - at(w.x, w.y - E, 0.0)) / E,
            );
            let (a, b, c) = (du.dot(du), du.dot(dv), dv.dot(dv));
            let (e, f) = (du.dot(p - o), dv.dot(p - o));
            let det = a * c - b * b;
            if det.abs() < 1e-12 {
                break;
            }
            w += v2(e * c - f * b, a * f - b * e) / det;
            w = v2(w.x.clamp(0.0, 1.0), w.y.clamp(v[0].max(2e-3), v[1]));
        }
        q.uv = plan.at(w.x, w.y).as_vec2().to_array();
    }
}

/// Rib vault over any bay. `supports` go round the bay anticlockwise seen from above, at the
/// height where the ribs start: four make a quadripartite vault, six a sexpartite one.
#[derive(Clone, Debug, PartialEq)]
pub struct VaultSpec {
    pub supports: Vec<DVec3>,
    pub crown: DVec3,
    /// For each side from support `i` to the next: height of the wall arch over the springing and
    /// its stilt.
    pub sides: Vec<[f64; 2]>,
    /// Width and depth of the ribs.
    pub rib: DVec2,
    pub thick: f64,
    /// Courses in each web.
    pub rows: u32,
    /// How much the webs swell upwards, in metres.
    pub swell: f64,
    /// False leaves out the side from the last support to the first.
    pub closed: bool,
    pub stuff: Stuff,
}

fn rib_section(s: DVec2) -> Vec<DVec2> {
    let (w, d) = (s.x * 0.5, s.y);
    let mut p = vec![v2(-w, 0.0), v2(-w, -d * 0.30), v2(-w * 0.62, -d * 0.48)];
    p.extend((0..=6).map(|i| {
        let a = PI + 0.12 * PI + 0.76 * PI * f64::from(i) / 6.0;
        v2(w * 0.60 * a.cos(), -d * 0.66 + d * 0.34 * a.sin())
    }));
    p.extend([v2(w * 0.62, -d * 0.48), v2(w, -d * 0.30), v2(w, 0.0)]);
    p
}

/// Lays one arch-shaped rib from `a` along the points `line` in `n` stones; `up` is the back.
fn lay_rib(
    m: &mut BuildingModel,
    line: &dyn Fn(f64) -> DVec3,
    side: DVec3,
    section: &[DVec2],
    n: u32,
    stuff: Stuff,
) {
    let mut last: Option<u32> = None;
    let area = turn_area(section).abs() * 0.5;
    let wide = section.iter().map(|p| p.x.abs()).fold(1e-6, f64::max);
    let mut run = 0.0;
    for k in 0..n {
        let frames: Vec<Frame> = (0..=4)
            .map(|i| {
                let t = (f64::from(k) + f64::from(i) / 4.0) / f64::from(n);
                let d = (line((t + 0.004).min(1.0)) - line((t - 0.004).max(0.0)))
                    .normalize_or(DVec3::Y);
                let mut up = side.cross(d).normalize_or(DVec3::Y);
                if up.y < -1e-6 {
                    up = -up;
                }
                Frame {
                    at: line(t),
                    out: side,
                    up,
                }
            })
            .collect();
        let mut mesh = outward(run_section(section, &frames));
        // a painter wants to know where on the rib he is
        let mut starts = [run; 5];
        for i in 1..5 {
            starts[i] = starts[i - 1] + frames[i].at.distance(frames[i - 1].at);
        }
        run = starts[4];
        for v in &mut mesh.vertices {
            let p = DVec3::from(v.pos.map(f64::from));
            let near = (0..5)
                .min_by(|a, b| {
                    let off = |i: usize| {
                        (p - frames[i].at)
                            .dot(frames[i].out.cross(frames[i].up))
                            .abs()
                    };
                    off(*a).total_cmp(&off(*b))
                })
                .unwrap_or(0);
            v.uv = [
                ((p - frames[near].at).dot(side) / wide) as f32,
                starts[near] as f32,
            ];
        }
        let Some(id) = m.once(mesh, stuff) else {
            continue;
        };
        if let Some(prev) = last {
            let f = frames[0];
            let d = (frames[1].at - f.at).normalize_or(DVec3::Y);
            m.contacts.push(Contact {
                a: prev,
                b: id,
                point: f.at - f.up * 0.12,
                normal: d,
                area,
            });
        }
        last = Some(id);
    }
}

/// Tint of the ribs of a vault; the `uv` of their vertices are the place across, -1 to 1, and
/// the metres along from the support. The boss has this plus 1.
pub const RIB_TINT: f32 = 90.0;
/// Tint of the webs of a vault: this plus the number of the web.
pub const WEB_TINT: f32 = 100.0;

/// One web of a vault, the panel between a wall rib and a diagonal rib, laid out flat in metres:
/// x across from the wall rib, y along the web from the springing. The `uv` of its vertices are
/// the same metres, so a painting made for `outline` lands on it as drawn.
#[derive(Clone, Debug, PartialEq)]
pub struct WebPlan {
    /// Two for each side of the bay, in the order of the supports.
    pub number: u32,
    pub seed: u32,
    /// Anticlockwise from the springing.
    pub outline: Vec<DVec2>,
    pub springing: DVec2,
    pub boss: DVec2,
}

/// Height along a web and its width there, at even steps from the springing to the ridge.
struct Flat(Vec<DVec2>);

impl Flat {
    fn new(at: &dyn Fn(f64, f64, f64) -> DVec3) -> Self {
        const N: usize = 48;
        let mut up = 0.0;
        let mid = |i: usize| at(0.5, i as f64 / N as f64, 0.0);
        Self(
            (0..=N)
                .map(|i| {
                    if i > 0 {
                        up += mid(i).distance(mid(i - 1));
                    }
                    let v = i as f64 / N as f64;
                    v2(at(0.0, v, 0.0).distance(at(1.0, v, 0.0)), up)
                })
                .collect(),
        )
    }
    fn at(&self, u: f64, v: f64) -> DVec2 {
        let q = v.clamp(0.0, 1.0) * (self.0.len() - 1) as f64;
        let i = (q as usize).min(self.0.len() - 2);
        let p = self.0[i].lerp(self.0[i + 1], q - i as f64);
        v2(p.x * u, p.y)
    }
}

impl VaultSpec {
    /// The webs laid out flat, for a painter.
    pub fn webs(&self) -> Vec<WebPlan> {
        let n = self.supports.len();
        let sides = if self.closed { n } else { n.saturating_sub(1) };
        (0..2 * sides)
            .map(|k| {
                let flat = Flat::new(&self.web(k));
                let mut outline: Vec<DVec2> = (0..=24)
                    .map(|i| flat.at(1.0, f64::from(i) / 24.0))
                    .collect();
                outline.push(flat.at(0.0, 1.0));
                outline.push(DVec2::ZERO);
                WebPlan {
                    number: k as u32,
                    seed: (k as u32).wrapping_mul(0x9e37_79b1) ^ 0x5eed,
                    outline,
                    springing: flat.at(0.5, 0.0),
                    boss: flat.at(1.0, 1.0),
                }
            })
            .collect()
    }

    /// From support `i` to the crown.
    fn diagonal(&self, i: usize) -> impl Fn(f64) -> DVec3 + use<> {
        let p = self.supports[i];
        let d = v3(self.crown.x - p.x, 0.0, self.crown.z - p.z);
        let (l, dir, h) = (d.length(), d.normalize_or(DVec3::X), self.crown.y - p.y);
        move |t| {
            let q = limb(l, h, 0.0, t);
            p + dir * q.x + DVec3::Y * q.y
        }
    }
    /// Half the wall arch of web `k`, from its support to the middle of the side.
    fn wall_arch(&self, k: usize) -> impl Fn(f64) -> DVec3 + use<> {
        let n = self.supports.len();
        let (i, j) = (k / 2, (k / 2 + 1) % n);
        let [rise, stilt] = self.sides[i % self.sides.len().max(1)];
        let d = self.supports[j] - self.supports[i];
        let half = v3(d.x, 0.0, d.z) * 0.5;
        let (from, e) = if k % 2 == 0 {
            (self.supports[i], 1.0)
        } else {
            (self.supports[j], -1.0)
        };
        let (l, dir) = (half.length(), half.normalize_or(DVec3::X) * e);
        move |t| {
            let q = limb(l, rise, stilt, t);
            from + dir * q.x + DVec3::Y * q.y
        }
    }
    /// Web `k`: `u` from the wall arch to the diagonal rib, `v` from the springing to the ridge,
    /// `d` metres behind the face.
    fn web(&self, k: usize) -> impl Fn(f64, f64, f64) -> DVec3 + use<> {
        let own = if k % 2 == 0 {
            k / 2
        } else {
            (k / 2 + 1) % self.supports.len()
        };
        let (rib, wall, swell) = (self.diagonal(own), self.wall_arch(k), self.swell);
        let face = std::rc::Rc::new(move |u: f64, v: f64| {
            let t = v.powf(0.9);
            let w = 0.012 + 0.988 * t;
            wall(w).lerp(rib(w), u) + DVec3::Y * (4.0 * u * (1.0 - u) * t * swell)
        });
        let flat = face.clone();
        let square = move |u: f64, v: f64| {
            let e = 1e-3;
            let (u0, u1) = ((u - e).max(0.0), (u + e).min(1.0));
            let (v0, v1) = ((v - e).max(0.0), (v + e).min(1.0));
            (flat(u1, v) - flat(u0, v))
                .cross(flat(u, v1) - flat(u, v0))
                .normalize_or(DVec3::Y)
        };
        // the same side all over: upwards at the ridge
        let side = if square(0.5, 0.95).y < 0.0 { -1.0 } else { 1.0 };
        move |u, v, d| {
            if d == 0.0 {
                face(u, v)
            } else {
                face(u, v) + square(u, v) * (d * side)
            }
        }
    }
}

pub fn rib_vault(m: &mut BuildingModel, s: &VaultSpec) {
    let n = s.supports.len();
    let was = std::mem::replace(&mut m.tint, RIB_TINT);
    let section = rib_section(s.rib);
    let flat = |v: DVec3| v3(v.x, 0.0, v.z);
    for i in 0..n {
        let f = s.diagonal(i);
        let d = flat(s.crown - s.supports[i]).normalize_or(DVec3::X);
        let stones = ((s.crown.y - s.supports[i].y) * 1.5 / 0.9).round().max(3.0) as u32;
        lay_rib(m, &f, d.cross(DVec3::Y), &section, stones, s.stuff);
    }
    let sides = if s.closed { n } else { n.saturating_sub(1) };
    let small = rib_section(s.rib * 0.8);
    for i in 0..sides {
        let rise = s.sides[i % s.sides.len().max(1)][0];
        let half = flat(s.supports[(i + 1) % n] - s.supports[i]) * 0.5;
        for k in [2 * i, 2 * i + 1] {
            let (at, first) = (s.web(k), m.pieces.len());
            let before = std::mem::replace(&mut m.tint, WEB_TINT + k as f32);
            let rows = s.rows.max(2);
            vault_web(m, &at, [1, rows], s.thick, None, 4, false, s.stuff);
            m.tint = before;
            if m.pieces.len() == first + rows as usize {
                let plan = Flat::new(&at);
                for j in 0..rows as usize {
                    let p = &m.pieces[first + j];
                    let mid = DVec3::from([0, 1, 2].map(|r| f64::from(p.m[r][3])));
                    let v = [j as f64, j as f64 + 1.0].map(|v| v / f64::from(rows));
                    lay_flat(
                        &mut m.shapes[p.shape as usize].lods[0].mesh,
                        &at,
                        &plan,
                        v,
                        mid,
                    );
                }
            }
            if rise > 0.0 {
                let (l, dir) = (half.length(), half.normalize_or(DVec3::X));
                lay_rib(
                    m,
                    &s.wall_arch(k),
                    dir.cross(DVec3::Y),
                    &small,
                    ((rise + l) / 1.4).round().max(3.0) as u32,
                    s.stuff,
                );
            }
        }
    }
    // boss: a wheel of leaves
    let mut boss = turned(
        &[
            v2(0.0, -0.10),
            v2(0.16, -0.12),
            v2(0.20, -0.05),
            v2(0.42, 0.0),
            v2(0.44, 0.10),
            v2(0.40, 0.30),
            v2(0.0, 0.32),
        ],
        20,
    );
    let one = leaf();
    for i in 0..8 {
        let t =
            DMat3::from_rotation_y(TAU * f64::from(i) / 8.0) * DMat3::from_rotation_x(FRAC_PI_2);
        add(
            &mut boss,
            &one,
            DMat3::from_rotation_y(TAU * f64::from(i) / 8.0) * v3(0.0, 0.06, 0.14),
            t,
            0.28,
        );
    }
    let k = s.rib.x / 0.42;
    let b = m.shape(boss, s.stuff);
    m.tint = RIB_TINT + 1.0;
    m.place(
        b,
        s.crown - DVec3::Y * (s.rib.y + 0.02),
        DMat3::IDENTITY,
        v3(k, 1.0, k),
    );
    m.tint = was;
}

// ---------------------------------------------------------------------------------------------
// Buttresses

/// One flight of a flying buttress in the plane through `out`: distances are measured outwards
/// from the arcade line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flyer {
    /// Faces of the wall and of the buttress that it spans between.
    pub from: f64,
    pub to: f64,
    /// Top of the coping where it meets the wall.
    pub top: f64,
    /// Rise of the arch between the two faces.
    pub rise: f64,
    /// Slope of the coping in radians.
    pub slope: f64,
    pub width: f64,
    pub ring: f64,
}

/// Lays a flight. Returns the height of the coping at the outer end.
pub fn flying_arch(
    m: &mut BuildingModel,
    origin: DVec3,
    out: DVec3,
    s: &Flyer,
    stuff: Stuff,
) -> f64 {
    let turn = side_turn(out);
    let d = (s.to - s.from).max(0.5);
    let r = (d * d + s.rise * s.rise) / (2.0 * s.rise);
    let big = r + s.ring;
    // the coping just touches the back of the ring
    let over = (big + 0.06) / s.slope.cos();
    let yc = s.top - 0.22 / s.slope.cos() - over;
    let line = |z: f64| yc + over - (z - s.from) * s.slope.tan();
    let end = (d / r).clamp(-1.0, 1.0).asin();
    let n = (r * end / 0.85).round().max(3.0) as u32;
    let mut last = None;
    let put = |m: &mut BuildingModel, p: &[DVec2], w: f64| -> Option<u32> {
        let mut mesh = prism(p, -w * 0.5, w * 0.5, 0.008);
        for v in &mut mesh.vertices {
            v.pos = (origin + turn * DVec3::from(v.pos.map(f64::from)))
                .as_vec3()
                .to_array();
            v.normal = (turn * DVec3::from(v.normal.map(f64::from)))
                .as_vec3()
                .to_array();
        }
        m.once(mesh, stuff)
    };
    for k in 0..n {
        // from the wall outwards
        let a = [k, k + 1].map(|k| end * f64::from(k) / f64::from(n));
        let on = |a: f64, r: f64| v2(s.from + r * a.sin(), yc + r * a.cos());
        let p: Vec<DVec2> = (0..=3)
            .map(|i| on(a[1] + (a[0] - a[1]) * f64::from(i) / 3.0, big))
            .chain((0..=3).map(|i| on(a[0] + (a[1] - a[0]) * f64::from(i) / 3.0, r)))
            .collect();
        let id = put(m, &p, s.width);
        if let (Some(a0), Some(b)) = (last, id) {
            let q = on(a[0], r + s.ring * 0.5);
            m.contacts.push(Contact {
                a: a0,
                b,
                point: origin + turn * q.extend(0.0),
                normal: turn * v3(a[0].cos(), -a[0].sin(), 0.0),
                area: s.ring * s.width,
            });
        }
        last = id;
    }
    // filling between the ring and the coping
    let k = (d / 1.1).round().max(2.0) as u32;
    for i in 0..k {
        let z = [i, i + 1].map(|i| s.from + d * f64::from(i) / f64::from(k));
        let under = |z: f64| yc + (big * big - (z - s.from).powi(2)).max(0.0).sqrt();
        let mut p: Vec<DVec2> = (0..=3)
            .map(|i| {
                let z = z[0] + (z[1] - z[0]) * f64::from(i) / 3.0;
                v2(z, under(z))
            })
            .collect();
        p.extend([v2(z[1], line(z[1])), v2(z[0], line(z[0]))]);
        if turn_area(&p) > 0.03 {
            put(m, &p, s.width * 0.80);
        }
    }
    // coping: a ridge that overlaps like slates
    let c = (d / s.slope.cos() / 1.0).round().max(2.0);
    let (w, dir) = (s.width * 0.5 + 0.05, v2(s.slope.cos(), -s.slope.sin()));
    let sec = [
        v2(-w, 0.0),
        v2(w, 0.0),
        v2(w, 0.09),
        v2(0.0, 0.26),
        v2(-w, 0.09),
    ];
    for i in 0..c as u32 {
        let q = [f64::from(i), f64::from(i) + 1.0]
            .map(|i| v2(s.from, line(s.from)) + dir * (d / s.slope.cos()) * i / c);
        let up = v2(-dir.y, dir.x);
        let frames = [0, 1].map(|j| Frame {
            at: origin + turn * q[j].extend(0.0),
            out: turn * DVec3::Z,
            up: turn * up.extend(0.0) * (1.0 + 0.12 * j as f64),
        });
        m.once(outward(run_section(&sec, &frames)), stuff);
    }
    line(s.to) + 0.22
}

/// Buttress of courses that steps back as it rises. Each stage is (foot, top, inner face, outer
/// face, width); a sloped stone sheds the rain at each set-off.
pub fn buttress(
    m: &mut BuildingModel,
    origin: DVec3,
    out: DVec3,
    stages: &[[f64; 5]],
    course: f64,
    stuff: Stuff,
) -> Vec<u32> {
    let turn = side_turn(out);
    let mut ids: Vec<u32> = Vec::new();
    for (i, s) in stages.iter().enumerate() {
        let [y0, y1, z0, z1, w] = *s;
        let next = stages.get(i + 1);
        let slope = next.map_or(0.0, |n| ((z1 - n[3]).max(0.0) * 1.5).min((y1 - y0) * 0.5));
        for (k, c) in courses(y0, y1 - slope, course).into_iter().enumerate() {
            // two stones a course, their joint moves
            let cut = z0 + (z1 - z0) * if k % 2 == 0 { 0.42 } else { 0.58 };
            let spans = if z1 - z0 > 2.6 {
                vec![[z0, cut], [cut, z1]]
            } else {
                vec![[z0, z1]]
            };
            let split = w * if k % 2 == 0 { -0.14 } else { 0.16 };
            let wide = if w > 1.7 {
                vec![[-w * 0.5, split], [split, w * 0.5]]
            } else {
                vec![[-w * 0.5, w * 0.5]]
            };
            for (z, x) in spans
                .iter()
                .flat_map(|z| wide.iter().map(move |x| (*z, *x)))
            {
                let mesh = soft_box(v3(z[0], c[0], x[0]), v3(z[1], c[1], x[1]), 0.012);
                let mid = v3(
                    (z[0] + z[1]) * 0.5,
                    (c[0] + c[1]) * 0.5,
                    (x[0] + x[1]) * 0.5,
                );
                let sh = m.shape(crate::building_trim::shifted(mesh, -mid), stuff);
                ids.push(m.place(sh, origin + turn * mid, turn, DVec3::ONE));
            }
        }
        if let Some(n) = next.filter(|_| slope > 0.02) {
            let y = y1 - slope;
            let e = 0.07;
            let p = [
                v2(z0, y),
                v2(z1 + e, y),
                v2(z1 + e, y + 0.10),
                v2(n[3], y1),
                v2(z0, y1),
            ];
            let mesh = prism(&p, -w * 0.5 - e, w * 0.5 + e, 0.010);
            let sh = m.shape(mesh, stuff);
            ids.push(m.place(sh, origin, turn, DVec3::ONE));
        }
    }
    ids
}

// ---------------------------------------------------------------------------------------------
// Portals and galleries

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortalSpec {
    /// Width of the doorway, height of the lintel, width of the whole portal at its front.
    pub door: f64,
    pub lintel: f64,
    pub wide: f64,
    pub orders: u32,
    /// Radius of the arch as a share of its span.
    pub ratio: f64,
    /// Front and back of the porch.
    pub z: [f64; 2],
    pub trumeau: bool,
}

impl PortalSpec {
    /// The outermost arch.
    pub fn arch(&self) -> Pointed {
        Pointed::new(self.wide, self.ratio)
    }
    fn step(&self) -> f64 {
        (self.wide - self.door) * 0.5 / f64::from(self.orders.max(1))
    }
}

/// Deep doorway: stepped jambs with columns and figures, an arch order over each step with small
/// figures riding up it, a carved field over the doors. The wall round it is laid by the caller.
pub fn portal(m: &mut BuildingModel, kit: &Kit, cell: &Cell, u: f64, s: &PortalSpec) {
    let n = s.orders.max(1);
    let step = s.step();
    let deep = (s.z[1] - s.z[0]) / f64::from(n);
    let outer = s.arch();
    let c = outer.centre();
    let turn = cell_turn(cell);
    let y = s.lintel;
    let plinth = 1.05;
    for k in 0..n {
        let i = f64::from(k);
        let (h, z1) = (s.wide * 0.5 - step * (i + 1.0), s.z[1] - deep * i);
        let arch = Pointed {
            span: 2.0 * h,
            radius: h + c,
        };
        // each order reaches up behind the one before it, so that no light falls between them
        let back = if k == 0 { step } else { step + 0.12 };
        pointed_ring(
            m,
            cell,
            u,
            y,
            &arch,
            &order_section(back, [z1 - deep, z1]),
            7,
            kit.stuff,
        );
        for e in [-1.0, 1.0] {
            // jamb of the step, its plinth, column, figure and canopy
            let mid = |d: f64, y: f64, z: f64| cell.at(u + e * d, y, z);
            for (i, c) in courses(0.0, y, 0.62).into_iter().enumerate() {
                let grow = if i == 0 { 0.06 } else { 0.0 };
                let b = soft_box(
                    v3(-step * 0.5 - grow, 0.0, -deep * 0.5),
                    v3(step * 0.5 + grow, c[1] - c[0], deep * 0.5 + grow),
                    0.01,
                );
                let sh = m.shape(b, kit.stuff);
                m.place(
                    sh,
                    mid(h + step * 0.5, c[0], z1 - deep * 0.5),
                    turn,
                    DVec3::ONE,
                );
            }
            let r = (step.min(deep) * 0.17).min(0.13);
            kit.colonnette(
                m,
                mid(h + step * 0.06, plinth, z1 + r * 0.3),
                r,
                y - plinth,
                turn,
            );
            kit.block(
                m,
                mid(h + step * 0.06, 0.0, z1 + r * 0.3),
                v3(r * 3.4, plinth, r * 3.4),
                turn,
            );
            let fig = (y - plinth) * 0.60;
            let look = turn * DMat3::from_rotation_y(-e * 0.55);
            let stand = mid(h - r * 0.4, plinth + (y - plinth) * 0.13, z1 + r * 2.3);
            let was = m.bears;
            m.bears = false;
            m.place(
                kit.canopy,
                stand - DVec3::Y * 0.02,
                look * DMat3::from_rotation_x(PI),
                DVec3::splat(fig * 0.17),
            );
            kit.figure(m, stand, look, fig, k as usize * 2 + usize::from(e > 0.0));
            m.place(
                kit.canopy,
                stand + DVec3::Y * (fig + 0.03),
                look,
                DVec3::splat(fig * 0.22),
            );
            // figures in the arch
            let len = arch.radius * (c / arch.radius).acos();
            let count = (len / 0.98).floor().max(3.0) as u32;
            for j in 0..count {
                let t = (f64::from(j) + 0.08) / f64::from(count);
                let (p, q) = (
                    arch.at(t, step * 0.52),
                    arch.at(t + 0.5 / f64::from(count), step * 0.52),
                );
                let d = q - p;
                let lean = turn * DMat3::from_rotation_z(-e * d.x.abs().atan2(d.y));
                m.place(
                    kit.saints[(j + k) as usize % 5],
                    cell.at(u + e * p.x, y + p.y, z1 + 0.01),
                    lean,
                    DVec3::splat(len / f64::from(count) * 0.80),
                );
            }
            m.bears = was;
        }
    }
    // field over the doors
    let inner = Pointed {
        span: s.door,
        radius: s.door * 0.5 + c,
    };
    let (z0, z1) = (s.z[0] - 0.45, s.z[0] - 0.05);
    let field: Vec<DVec2> = inner
        .line(0.03, 14)
        .into_iter()
        .map(|p| p + v2(u, y))
        .collect();
    stone(m, cell, &field, [z0, z1], 0.0, kit.stuff);
    stone(
        m,
        cell,
        &[
            v2(u - s.door * 0.5 - 0.03, y - 0.42),
            v2(u + s.door * 0.5 + 0.03, y - 0.42),
            v2(u + s.door * 0.5 + 0.03, y),
            v2(u - s.door * 0.5 - 0.03, y),
        ],
        [z0, z1 + 0.10],
        0.01,
        kit.stuff,
    );
    let was = m.bears;
    m.bears = false;
    let rise = inner.rise(0.0);
    let bands = [(0.03, 0.215), (0.275, 0.20)];
    for (row, (at, high)) in bands.into_iter().enumerate() {
        let (y0, h) = (y + rise * at, rise * high);
        let half = inner.half_at(rise * (at + high), 0.0) - 0.05;
        let k = (half * 2.0 / (h * 0.33)).floor().max(1.0);
        for i in 0..k as usize {
            let x = -half + 2.0 * half * (i as f64 + 0.5) / k;
            m.place(
                kit.saints[(i * 3 + row) % 5],
                cell.at(u + x, y0, z1 + 0.08),
                turn * DMat3::from_rotation_y(-x * 0.10),
                DVec3::splat(h * 0.97),
            );
        }
        let half = inner.half_at(rise * (at + high) + 0.05, 0.0);
        string_course(
            m,
            cell,
            [u - half, u + half],
            y0 + h + 0.02,
            z1,
            &drip(0.22, 0.14),
            1.6,
            kit.stuff,
        );
    }
    // the judge on his seat with two that kneel
    let (y0, h) = (y + rise * 0.53, rise * 0.36);
    kit.block(
        m,
        cell.at(u, y0, z1 + 0.16),
        v3(h * 0.42, h * 0.34, 0.34),
        turn,
    );
    m.place(
        kit.kings[0],
        cell.at(u, y0 + h * 0.08, z1 + 0.24),
        turn,
        DVec3::splat(h * 0.92),
    );
    for e in [-1.0, 1.0] {
        m.place(
            kit.saints[2],
            cell.at(u + e * h * 0.42, y0, z1 + 0.10),
            turn * DMat3::from_rotation_y(-e * 0.9),
            DVec3::splat(h * 0.52),
        );
    }
    // post in the middle and two door leaves with iron scrolls
    let half = s.door * 0.5;
    let mut leaves = vec![(-half, half)];
    if s.trumeau {
        leaves = vec![(-half, -0.32), (0.32, half)];
        kit.block(
            m,
            cell.at(u, 0.0, (z0 + z1) * 0.5),
            v3(0.64, y - 0.42, 0.42),
            turn,
        );
        kit.block(
            m,
            cell.at(u, 0.0, z1 + 0.14),
            v3(0.60, plinth * 1.4, 0.40),
            turn,
        );
        kit.figure(
            m,
            cell.at(u, plinth * 1.4, z1 + 0.22),
            turn,
            y - 0.42 - plinth * 1.4 - 0.7,
            1,
        );
        m.place(
            kit.canopy,
            cell.at(u, y - 1.08, z1 + 0.20),
            turn,
            DVec3::splat(0.58),
        );
    }
    for (a, b) in leaves {
        for (x0, x1, e) in [
            (a, (a + b) * 0.5 - 0.006, 1.0),
            ((a + b) * 0.5 + 0.006, b, -1.0),
        ] {
            let (w, h) = (x1 - x0, y - 0.44);
            let mut leaf_ = PieceMesh::default();
            let boards = (w / 0.24).round().max(2.0) as u32;
            for i in 0..boards {
                let q = [i, i + 1].map(|i| w * f64::from(i) / f64::from(boards));
                join(
                    &mut leaf_,
                    &soft_box(
                        v3(q[0] + 0.002, 0.02, -0.05),
                        v3(q[1] - 0.002, h, 0.05),
                        0.008,
                    ),
                );
            }
            let sh = m.shape(leaf_, Stuff::Timber);
            m.place(sh, cell.at(u + x0, 0.0, z0 + 0.12), turn, DVec3::ONE);
            // strap hinges that branch into scrolls
            let mut iron = PieceMesh::default();
            let from = if e > 0.0 { 0.0 } else { w };
            for y in [0.16, 0.50, 0.84] {
                let y = y * h;
                join(
                    &mut iron,
                    &soft_box(
                        v3((from).min(from + e * w * 0.92), y - 0.035, 0.05),
                        v3(from.max(from + e * w * 0.92), y + 0.035, 0.07),
                        0.006,
                    ),
                );
                for t in [0.22, 0.50, 0.78] {
                    for v in [-1.0, 1.0] {
                        let line: Vec<DVec3> = (0..=22)
                            .map(|i| {
                                let q = f64::from(i) / 22.0;
                                let a = q * 5.4;
                                let r = 0.19 * h.min(4.0) / 4.0 * (1.0 - 0.80 * q);
                                let root = v2(from + e * w * t, y);
                                let c = root + v2(0.0, v * 0.19 * h.min(4.0) / 4.0);
                                (c + v2(e * r * a.sin(), -v * r * a.cos())).extend(0.062)
                            })
                            .collect();
                        join(&mut iron, &tube(&line, 0.013, 5));
                    }
                }
            }
            let sh = m.shape(iron, Stuff::WroughtIron);
            m.place(sh, cell.at(u + x0, 0.0, z0 + 0.12), turn, DVec3::ONE);
        }
    }
    m.bears = was;
}

/// Row of niches with a crowned figure in each: columns carry trefoil arches.
#[allow(clippy::too_many_arguments)]
pub fn niche_gallery(
    m: &mut BuildingModel,
    kit: &Kit,
    cell: &Cell,
    u: [f64; 2],
    y: [f64; 2],
    z: f64,
    n: u32,
) {
    let n = n.max(1);
    let w = (u[1] - u[0]) / f64::from(n);
    let h = y[1] - y[0];
    let turn = cell_turn(cell);
    let r = w * 0.060;
    let spring = h * 0.66;
    let outer = [
        v2(-w * 0.5, spring),
        v2(w * 0.5, spring),
        v2(w * 0.5, h),
        v2(-w * 0.5, h),
    ];
    let lobe = (w * 0.5 - r * 0.9).min((h - spring) * 0.5) * 0.98;
    // plate over the columns with a trefoil cut out of its lower edge
    let mut cut = vec![outer[1], outer[2], outer[3], outer[0]];
    let f = Light::Foil {
        c: v2(0.0, spring + lobe * 0.92),
        r: lobe,
        n: 3,
        turn: FRAC_PI_2,
    }
    .outline(0.0);
    let from = f
        .iter()
        .enumerate()
        .filter(|(_, p)| p.x < 0.0)
        .min_by(|a, b| a.1.y.total_cmp(&b.1.y))
        .map_or(0, |x| x.0);
    let to = f
        .iter()
        .enumerate()
        .filter(|(_, p)| p.x > 0.0)
        .min_by(|a, b| a.1.y.total_cmp(&b.1.y))
        .map_or(0, |x| x.0);
    cut.push(v2(f[from].x, spring));
    let mut i = from;
    while i != to {
        cut.push(f[i]);
        i = (i + f.len() - 1) % f.len();
    }
    cut.extend([f[to], v2(f[to].x, spring)]);
    let arch = m.shape(prism(&cut, -0.16, 0.16, 0.0), kit.stuff);
    for i in 0..=n {
        let x = u[0] + w * f64::from(i);
        kit.colonnette(m, cell.at(x, y[0], z), r, spring, turn);
        if i < n {
            m.place(arch, cell.at(x + w * 0.5, y[0], z), turn, DVec3::ONE);
            let was = m.bears;
            m.bears = false;
            kit.block(
                m,
                cell.at(x + w * 0.5, y[0], z - w * 0.36),
                v3(w * 0.6, 0.18, w * 0.6),
                turn,
            );
            m.place(
                kit.kings[(i * 3 + i / 5) as usize % kit.kings.len()],
                cell.at(x + w * 0.5, y[0] + 0.18, z - w * 0.34),
                turn,
                DVec3::splat(h * 0.80),
            );
            m.bears = was;
        }
    }
}

/// Open gallery of tall slender columns under crossing arches with a trefoil in each head.
#[allow(clippy::too_many_arguments)]
pub fn screen_gallery(
    m: &mut BuildingModel,
    kit: &Kit,
    cell: &Cell,
    u: [f64; 2],
    y: [f64; 2],
    z: f64,
    pitch: f64,
) {
    let n = ((u[1] - u[0]) / pitch).round().max(2.0);
    let w = (u[1] - u[0]) / n;
    let h = y[1] - y[0];
    let turn = cell_turn(cell);
    let r = w * 0.085;
    let arch = Pointed::new(w - 2.4 * r, 0.95);
    let spring = h - arch.rise(0.0) - w * 0.62;
    let mut cut = vec![
        v2(w * 0.5, spring),
        v2(w * 0.5, h),
        v2(-w * 0.5, h),
        v2(-w * 0.5, spring),
    ];
    cut.extend(
        arch.line(0.0, 8)
            .into_iter()
            .rev()
            .map(|p| p + v2(0.0, spring)),
    );
    let plate = m.shape(prism(&cut, -0.15, 0.15, 0.0), kit.stuff);
    let foil = m.shape(
        outward(pierced(
            &(0..24)
                .map(|i| DVec2::from_angle(TAU * f64::from(i) / 24.0) * w * 0.27)
                .collect::<Vec<_>>(),
            &[Light::Foil {
                c: DVec2::ZERO,
                r: w * 0.22,
                n: 4,
                turn: FRAC_PI_2,
            }],
            [-0.06, 0.06],
            0.03,
        )),
        kit.stuff,
    );
    let roll = arch
        .line(0.0, 10)
        .into_iter()
        .map(|p| (p + v2(0.0, spring)).extend(0.15))
        .collect::<Vec<_>>();
    let roll = m.shape(tube(&roll, r * 0.55, 7), kit.stuff);
    for i in 0..=n as u32 {
        let x = u[0] + w * f64::from(i);
        kit.colonnette(m, cell.at(x, y[0], z), r, spring, turn);
        if f64::from(i) < n {
            let at = cell.at(x + w * 0.5, y[0], z);
            m.place(plate, at, turn, DVec3::ONE);
            m.place(roll, at, turn, DVec3::ONE);
            if i > 0 {
                m.place(
                    foil,
                    cell.at(x, y[0] + h - w * 0.36, z + 0.17),
                    turn,
                    DVec3::ONE,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Roofs and spires

/// Steep roof between two lines: `eave` and `ridge` run the same way with their outside to the
/// right. Lead sheets with rolls, `rafters` with collars under them.
pub fn lead_slope(m: &mut BuildingModel, eave: [DVec3; 2], ridge: [DVec3; 2], sheet: f64) {
    let (le, lr) = (eave[0].distance(eave[1]), ridge[0].distance(ridge[1]));
    let n = (le.max(lr) / sheet).round().max(1.0);
    let rows = ((eave[0].distance(ridge[0])) / 3.2).round().max(1.0);
    let nor = {
        let q = (eave[1] - eave[0])
            .cross(ridge[0].lerp(ridge[1], 0.5) - eave[0].lerp(eave[1], 0.5))
            .normalize_or(DVec3::Y);
        if q.y < 0.0 { -q } else { q }
    };
    let at = |a: f64, b: f64| eave[0].lerp(eave[1], a).lerp(ridge[0].lerp(ridge[1], a), b);
    let was = m.bears;
    m.bears = false;
    for i in 0..n as u32 {
        let a = [f64::from(i) / n, f64::from(i + 1) / n];
        for j in 0..rows as u32 {
            let b = [f64::from(j) / rows, f64::from(j + 1) / rows];
            let low = [
                at(a[0], b[0]),
                at(a[1], b[0]),
                at(a[1], b[1]),
                at(a[0], b[1]),
            ];
            let mut p: Vec<DVec3> = low.to_vec();
            p.dedup_by(|a, b| a.distance(*b) < 0.01);
            if p.len() < 3 {
                continue;
            }
            // each sheet laps over the one below
            let lift = |k: usize, q: DVec3| q + nor * if k < 2 { 0.045 } else { 0.025 };
            let rows = [
                p.clone(),
                p.iter()
                    .enumerate()
                    .map(|(k, q)| lift(k, *q))
                    .collect::<Vec<_>>(),
            ];
            let mut s = skin(&rows, true);
            join(&mut s, &lid(&rows[0], -nor));
            join(&mut s, &lid(&rows[1], nor));
            m.once(outward(s), Stuff::Lead);
        }
        if i > 0 {
            m.once(
                tube(
                    &[at(a[0], 0.0) + nor * 0.05, at(a[0], 0.997) + nor * 0.05],
                    0.045,
                    7,
                ),
                Stuff::Lead,
            );
        }
    }
    m.bears = was;
}

/// One oak truss across a roof: `mid` under the ridge at the height of the wall plate.
pub fn truss(m: &mut BuildingModel, mid: DVec3, across: DVec3, half: f64, rise: f64) {
    let turn = side_turn(across);
    let mut put = |a: DVec2, b: DVec2, s: f64| {
        let d = (b - a).normalize_or(DVec2::X);
        let n = d.perp() * s * 0.5;
        let sh = m.shape(
            prism(&[a - n, b - n, b + n, a + n], -s * 0.5, s * 0.5, 0.01),
            Stuff::Timber,
        );
        m.place(sh, mid, turn, DVec3::ONE);
    };
    let e = 0.30;
    put(v2(-half + e, 0.12), v2(half - e, 0.12), 0.26);
    for k in [-1.0, 1.0] {
        put(v2(k * (half - e), 0.2), v2(k * 0.12, rise - 0.45), 0.22);
        put(
            v2(k * half * 0.30, 0.25),
            v2(k * half * 0.30, rise * 0.62),
            0.18,
        );
    }
    for t in [0.36, 0.66] {
        let w = (half - e) * (1.0 - t) - 0.1;
        put(v2(-w, rise * t), v2(w, rise * t), 0.18);
    }
    put(v2(0.0, 0.25), v2(0.0, rise - 0.5), 0.22);
}

/// Pointed roof with `sides` faces of courses and leaves up its edges.
#[allow(clippy::too_many_arguments)]
pub fn spire(
    m: &mut BuildingModel,
    kit: &Kit,
    at: DVec3,
    r: f64,
    h: f64,
    sides: u32,
    turn: f64,
    leaves: u32,
    open: bool,
    stuff: Stuff,
) {
    let n = sides.max(4);
    let rows = (h / 3.2).round().max(2.0) as u32;
    let corner = |i: u32, t: f64| {
        let a = turn + TAU * (f64::from(i) + 0.5) / f64::from(n);
        at + v3(a.sin(), 0.0, a.cos()) * (r * (1.0 - t) + 0.10) + DVec3::Y * h * 0.93 * t
    };
    for j in 0..rows {
        let t = [
            f64::from(j) / f64::from(rows),
            f64::from(j + 1) / f64::from(rows),
        ];
        for i in 0..n {
            let p = [
                corner(i, t[0]),
                corner(i + 1, t[0]),
                corner(i + 1, t[1]),
                corner(i, t[1]),
            ];
            let up = ((p[2] + p[3]) - (p[0] + p[1])).normalize_or(DVec3::Y);
            let along = (p[1] - p[0]).normalize_or(DVec3::X);
            let nor = along.cross(up);
            let mid = (p[0] + p[1] + p[2] + p[3]) * 0.25;
            let flat: Vec<DVec2> = p
                .iter()
                .map(|q| v2((*q - mid).dot(along), (*q - mid).dot(up)))
                .collect();
            let room = p[2].distance(p[3]).min(p[0].distance(p[1])) * 0.5;
            let tall = flat[2].y - flat[1].y;
            let mut mesh = if open && room > 0.45 {
                let q = (room * 0.72).min(tall * 0.20);
                let l: Vec<Light> = (0..((tall / (q * 2.3)).floor().max(1.0) as u32))
                    .map(|k| {
                        let c = (tall / (q * 2.3)).floor().max(1.0);
                        Light::Foil {
                            c: v2(0.0, tall * ((f64::from(k) + 0.5) / c - 0.5)),
                            r: q,
                            n: 4,
                            turn: FRAC_PI_2,
                        }
                    })
                    .collect();
                pierced(&flat, &l, [-0.22, 0.0], 0.05)
            } else {
                prism(&flat, -0.14, 0.0, 0.0)
            };
            let t = DMat3::from_cols(along, up, nor);
            for v in &mut mesh.vertices {
                v.pos = (mid + t * DVec3::from(v.pos.map(f64::from)))
                    .as_vec3()
                    .to_array();
                v.normal = (t * DVec3::from(v.normal.map(f64::from)))
                    .as_vec3()
                    .to_array();
            }
            m.once(mesh, stuff);
        }
    }
    let was = m.bears;
    m.bears = false;
    for i in 0..n {
        for k in 0..leaves {
            let t = (f64::from(k) + 0.4) / f64::from(leaves);
            let p = corner(i, t);
            let o = v3(p.x - at.x, 0.0, p.z - at.z).normalize_or(DVec3::Z);
            m.place(
                kit.leaf,
                p - o * 0.03,
                DMat3::from_rotation_y(o.x.atan2(o.z)),
                DVec3::splat((r * 0.26).clamp(0.30, 1.1) * (1.0 - 0.5 * t)),
            );
        }
    }
    m.place(
        kit.finial,
        at + DVec3::Y * h * 0.90,
        DMat3::IDENTITY,
        DVec3::splat(h * 0.10),
    );
    m.bears = was;
}
