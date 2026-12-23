// SPDX-License-Identifier: MPL-2.0
//! Stone walls, straight or curved, with their windows, hoods, arches, steps and railings
//! (`foreplay-polyamour::classical_wall`).
//!
//! Licensed under `MPL-2.0`.

use crate::building_model::{BuildingModel, Contact, Stuff};
use crate::building_openings::OpeningHead;
use crate::building_pieces::{PieceLod, PieceMesh};
use crate::building_trim::*;
use crate::classical::*;
use bevy_math::{DMat3, DVec2, DVec3};
use std::collections::HashMap;
use std::f64::consts::PI;

/// Outer face of a wall. `u` runs along it to the right seen from outside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Face {
    /// Starts at `origin` and looks along `out`.
    Flat { origin: DVec3, out: DVec3 },
    /// Round `centre`; `start` is the angle at `u = 0`, from +Z towards +X.
    Arc {
        centre: DVec3,
        radius: f64,
        start: f64,
    },
}

impl Face {
    /// Point at `u` along, `y` up and `z` in front of the face, with the outward normal.
    pub fn at(&self, u: f64, y: f64, z: f64) -> (DVec3, DVec3) {
        match *self {
            Self::Flat { origin, out } => (
                origin + DVec3::Y.cross(out) * u + DVec3::Y * y + out * z,
                out,
            ),
            Self::Arc {
                centre,
                radius,
                start,
            } => {
                let a = start + u / radius;
                let o = v3(a.sin(), 0.0, a.cos());
                (centre + o * (radius + z) + DVec3::Y * y, o)
            }
        }
    }
    /// Bends a mesh made for a flat wall, standing at `u = 0`.
    fn bend(&self, mut m: PieceMesh) -> PieceMesh {
        if let Self::Arc { radius, .. } = *self {
            for v in &mut m.vertices {
                let (s, c) = (f64::from(v.pos[0]) / radius).sin_cos();
                let r = radius + f64::from(v.pos[2]);
                v.pos = [(r * s) as f32, v.pos[1], (r * c - radius) as f32];
                let (nx, nz) = (f64::from(v.normal[0]), f64::from(v.normal[2]));
                v.normal = [
                    (nx * c + nz * s) as f32,
                    v.normal[1],
                    (nz * c - nx * s) as f32,
                ];
            }
        }
        m
    }
    fn key(&self) -> i64 {
        match *self {
            Self::Flat { .. } => 0,
            Self::Arc { radius, .. } => (radius * 1e3) as i64,
        }
    }
    /// Places a shape made for `u = 0`.
    pub fn put(&self, m: &mut BuildingModel, shape: u32, u: f64, y: f64, z: f64) -> u32 {
        let (p, o) = self.at(u, y, z);
        m.stand(shape, p, o.x.atan2(o.z))
    }
}

/// Opening in a wall: from, to along; bottom, top.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hole {
    pub u: [f64; 2],
    pub y: [f64; 2],
}

/// How a wall is built up of blocks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AshlarSpec {
    pub thick: f64,
    pub course: f64,
    pub length: f64,
    /// Width of the worn or cut edge; 30 mm and more reads as rustication.
    pub edge: f64,
    pub stuff: Stuff,
}

/// Block shapes shared between walls.
#[derive(Debug, Default)]
pub struct Blocks(HashMap<[i64; 6], u32>);

impl Blocks {
    fn get(
        &mut self,
        m: &mut BuildingModel,
        f: &Face,
        size: DVec3,
        edge: f64,
        stuff: Stuff,
    ) -> u32 {
        let q = |v: f64| (v * 2e3).round() as i64;
        *self
            .0
            .entry([
                q(size.x),
                q(size.y),
                q(size.z),
                q(edge),
                f.key(),
                stuff as i64,
            ])
            .or_insert_with(|| {
                let b = |e: f64| {
                    f.bend(soft_box(
                        v3(-size.x * 0.5, 0.0, -size.z),
                        v3(size.x * 0.5, size.y, 0.0),
                        e,
                    ))
                };
                if edge > 0.02 {
                    m.shape(b(edge), stuff)
                } else {
                    m.shape_lods(
                        vec![
                            PieceLod {
                                mesh: b(edge),
                                min_px: 110.0,
                            },
                            PieceLod {
                                mesh: b(0.0),
                                min_px: 0.0,
                            },
                        ],
                        stuff,
                    )
                }
            })
    }
}

/// Lays blocks from `u[0]` to `u[1]` and `y[0]` to `y[1]` round the holes. One stone spans each
/// opening.
pub fn ashlar(
    m: &mut BuildingModel,
    shapes: &mut Blocks,
    face: &Face,
    u: [f64; 2],
    y: [f64; 2],
    holes: &[Hole],
    s: &AshlarSpec,
) {
    let mut levels = vec![y[0], y[1]];
    levels.extend(
        holes
            .iter()
            .flat_map(|h| h.y)
            .filter(|v| *v > y[0] + 0.02 && *v < y[1] - 0.02),
    );
    levels.sort_by(f64::total_cmp);
    levels.dedup_by(|a, b| (*a - *b).abs() < 0.02);
    let mut row = 0usize;
    for w in levels.windows(2) {
        let n = ((w[1] - w[0]) / s.course).round().max(1.0);
        for i in 0..n as usize {
            let (y0, y1) = (
                w[0] + (w[1] - w[0]) * i as f64 / n,
                w[0] + (w[1] - w[0]) * (i + 1) as f64 / n,
            );
            row += 1;
            // what the holes leave of this course, and the stones over them
            let mut cut: Vec<[f64; 2]> = holes
                .iter()
                .filter(|h| h.y[0] < y0 + 0.01 && h.y[1] > y1 - 0.01)
                .map(|h| h.u)
                .collect();
            // no lintel where the hole goes on above, as in the head of a round window
            let open = |u: [f64; 2]| {
                cut.iter().any(|c| c[0] < u[0] + 0.01 && c[1] > u[1] - 0.01)
            };
            let over: Vec<[f64; 2]> = holes
                .iter()
                .filter(|h| (h.y[1] - y0).abs() < 0.02 && !open(h.u))
                .map(|h| [(h.u[0] - 0.22).max(u[0]), (h.u[1] + 0.22).min(u[1])])
                .collect();
            cut.extend(over.iter());
            cut.sort_by(|a, b| a[0].total_cmp(&b[0]));
            let mut parts = Vec::new();
            let mut at = u[0];
            for c in cut {
                if c[0] - at > 0.03 {
                    parts.push([at, c[0]]);
                }
                at = at.max(c[1]);
            }
            if u[1] - at > 0.03 {
                parts.push([at, u[1]]);
            }
            let mut lay = |a: f64, b: f64| {
                let id = shapes.get(m, face, v3(b - a, y1 - y0, s.thick), s.edge, s.stuff);
                face.put(m, id, (a + b) * 0.5, y0, 0.0);
            };
            for [a, b] in over {
                lay(a, b);
            }
            for [a, b] in parts {
                let l = b - a;
                let k = (l / s.length).round().max(1.0);
                if row % 2 == 0 || k < 2.0 {
                    (0..k as usize)
                        .for_each(|j| lay(a + l * j as f64 / k, a + l * (j + 1) as f64 / k));
                } else {
                    let step = l / k;
                    lay(a, a + step * 0.5);
                    (0..k as usize - 1).for_each(|j| {
                        lay(a + step * (j as f64 + 0.5), a + step * (j as f64 + 1.5))
                    });
                    lay(b - step * 0.5, b);
                }
            }
        }
    }
}

/// Wedge stones of a round arch in a wall cell: springs at `y[0]` with the given radius about
/// the middle of `u`; the stones reach up to the level `y[1]` and out to the cell's edges.
pub fn arch_cell(
    m: &mut BuildingModel,
    face: &Face,
    u: [f64; 2],
    y: [f64; 2],
    radius: f64,
    stones: u32,
    s: &AshlarSpec,
) {
    let (c, half, top) = ((u[0] + u[1]) * 0.5, (u[1] - u[0]) * 0.5, y[1] - y[0]);
    let corner = top.atan2(half);
    let hit = |a: f64| {
        if a < corner {
            v2(half, half * a.tan())
        } else if a > PI - corner {
            v2(-half, -half * a.tan())
        } else {
            v2(top / a.tan(), top)
        }
    };
    let n = stones.max(3) | 1;
    let ang = |i: u32| PI * f64::from(i) / f64::from(n);
    let mut last: Option<u32> = None;
    for i in 0..n {
        let (a, b) = (ang(i), ang(i + 1));
        let mut p = vec![v2(a.cos(), a.sin()) * radius, hit(a)];
        for k in [corner, PI - corner] {
            if a < k - 1e-6 && b > k + 1e-6 {
                p.push(hit(k));
            }
        }
        p.push(hit(b));
        p.extend((0..=4).map(|k| {
            let t = b + (a - b) * f64::from(k) / 4.0;
            v2(t.cos(), t.sin()) * radius
        }));
        p.pop();
        let mid = (hit(a) + hit(b)) * 0.5;
        let p: Vec<DVec2> = p.iter().map(|q| *q - v2(mid.x, 0.0)).collect();
        let mesh = face.bend(plate(&p, -s.thick, 0.0, s.edge));
        let shape = m.shape(mesh, s.stuff);
        let id = face.put(m, shape, c + mid.x, y[0], 0.0);
        if let Some(prev) = last {
            let q = (v2(a.cos(), a.sin()) * radius + hit(a)) * 0.5;
            let (point, o) = face.at(c + q.x, y[0] + q.y, -s.thick * 0.5);
            let along = DVec3::Y.cross(o);
            m.contacts.push(Contact {
                a: prev,
                b: id,
                point,
                normal: (along * -a.sin() + DVec3::Y * a.cos()).normalize(),
                area: (hit(a).length() - radius) * s.thick,
            });
        }
        last = Some(id);
    }
}

/// Top of a window surround.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Hood {
    None,
    /// Straight cornice on brackets.
    Flat,
    Triangular,
    Segmental,
}

/// Sash window with a moulded stone surround.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowSpec {
    pub width: f64,
    pub height: f64,
    pub panes: [u32; 2],
    /// Width of the moulded surround; 0 leaves it out.
    pub surround: f64,
    pub hood: Hood,
    /// Set back of the frame from the wall face.
    pub back: f64,
    pub stuff: Stuff,
}

/// Shapes of one window, standing on the middle of its sill line.
#[derive(Clone, Debug)]
pub struct WindowShapes(Vec<(u32, f64)>);

impl WindowShapes {
    pub fn put(&self, m: &mut BuildingModel, face: &Face, u: f64, y: f64) {
        let bears = m.bears;
        m.bears = false;
        for &(s, up) in &self.0 {
            face.put(m, s, u, y + up, 0.0);
        }
        m.bears = bears;
    }
}

/// Moulding round the top and both sides of an opening `w` by `h`.
pub fn surround(w: f64, h: f64, s: f64) -> PieceMesh {
    let mut p = vec![v2(s, -0.02), v2(s, 0.065), v2(s * 0.86, 0.070)];
    p.extend(s_curve(v2(s * 0.84, 0.068), v2(s * 0.62, 0.040), true));
    p.extend([
        v2(s * 0.60, 0.036),
        v2(s * 0.32, 0.034),
        v2(s * 0.31, 0.022),
        v2(0.012, 0.020),
        v2(0.0, 0.012),
        v2(0.0, -0.10),
        v2(s * 0.5, -0.10),
    ]);
    let hw = w * 0.5;
    let f = |x: f64, y: f64, o: DVec3| Frame {
        at: v3(x, y, 0.0),
        out: o,
        up: DVec3::Z,
    };
    run_profile(
        &p,
        &[
            f(hw, 0.0, DVec3::X),
            f(hw, h, v3(1.0, 1.0, 0.0)),
            f(-hw, h, v3(-1.0, 1.0, 0.0)),
            f(-hw, 0.0, DVec3::NEG_X),
        ],
        false,
    )
}

/// Cornice on brackets, `half` wide to each side, with a triangular or segmental gable. Its foot
/// is Y = 0, the wall is Z = 0.
pub fn hood(half: f64, kind: Hood) -> PieceMesh {
    let k = half / 0.95;
    let y0 = 0.30 * k;
    let mut m = PieceMesh::default();
    for e in [-1.0, 1.0] {
        let b = scroll_bracket(0.15 * k, 0.42 * k, 0.17 * k);
        join(
            &mut m,
            &shifted(b, v3(e * (half - 0.09 * k), y0 - 0.42 * k, 0.0)),
        );
    }
    join(
        &mut m,
        &soft_box(
            v3(-half + 0.17 * k, 0.02 * k, -0.02),
            v3(half - 0.17 * k, y0, 0.055 * k),
            0.006,
        ),
    );
    let mut p = vec![v2(-0.03, 0.0), v2(0.055, 0.0)];
    p.extend(s_curve(v2(0.06, 0.004), v2(0.10, 0.045), true));
    p.extend([
        v2(0.17, 0.05),
        v2(0.17, 0.045),
        v2(0.185, 0.045),
        v2(0.185, 0.095),
    ]);
    let level: Vec<DVec2> = p
        .iter()
        .copied()
        .chain([v2(0.195, 0.10), v2(0.195, 0.112), v2(-0.03, 0.118)])
        .map(|q| q * k)
        .collect();
    let w = |x: f64, out: DVec3| Frame {
        at: v3(
            x,
            y0,
            if x.abs() < 1e9 && out.z == 0.0 {
                -0.02
            } else {
                0.0
            },
        ),
        out,
        up: DVec3::Y,
    };
    join(
        &mut m,
        &run_profile(
            &level,
            &[
                w(-half, DVec3::NEG_X),
                w(-half, v3(-1.0, 0.0, 1.0)),
                w(half, v3(1.0, 0.0, 1.0)),
                w(half, DVec3::X),
            ],
            false,
        ),
    );
    let mut r = p;
    r.extend(s_curve(v2(0.19, 0.098), v2(0.235, 0.145), false));
    r.extend([v2(0.235, 0.158), v2(-0.03, 0.163)]);
    if matches!(kind, Hood::Triangular | Hood::Segmental) {
        let r: Vec<DVec2> = r.iter().map(|q| *q * k).collect();
        let y = y0 + 0.118 * k;
        let mut f = Vec::new();
        let mut field = Vec::new();
        let edge = 0.20 * k;
        if kind == Hood::Triangular {
            let t = 0.42;
            let up = DVec3::Y * f64::hypot(1.0, t);
            let y = y + edge * t * 0.85;
            for (x, out) in [
                (-half, v3(-1.0, -t, 1.0)),
                (0.0, DVec3::Z),
                (half, v3(1.0, -t, 1.0)),
            ] {
                f.push(Frame {
                    at: v3(x, y + (half - x.abs()) * t, 0.0),
                    out,
                    up,
                });
                field.push(v2(x, y + (half - x.abs()) * t + 0.01));
            }
        } else {
            let rise = 0.36 * half;
            let rad = (half * half + rise * rise) / (2.0 * rise);
            let a1 = (half / rad).asin();
            let y = y + edge * a1.tan() * 0.7;
            let n = 14;
            for i in 0..=n {
                let a = a1 * (2.0 * f64::from(i) / f64::from(n) - 1.0);
                let o = v3(a.sin(), a.cos(), 0.0);
                let at = o * rad + DVec3::Y * (y + rise - rad);
                let side = if i == 0 {
                    v3(-1.0, -a1.tan(), 1.0)
                } else if i == n {
                    v3(1.0, -a1.tan(), 1.0)
                } else {
                    DVec3::Z
                };
                let up = if i == 0 || i == n {
                    DVec3::Y / a1.cos()
                } else {
                    o
                };
                f.push(Frame { at, out: side, up });
                field.push(v2(at.x, at.y + 0.01));
            }
        }
        join(&mut m, &run_profile(&r, &f, false));
        let mut poly = vec![v2(-half, y - 0.02), v2(half, y - 0.02)];
        poly.extend(field.into_iter().rev());
        join(&mut m, &plate(&poly, -0.02, 0.035 * k, 0.002));
    }
    m
}

pub fn window_shapes(m: &mut BuildingModel, s: &WindowSpec) -> WindowShapes {
    let mut out = Vec::new();
    for (part, mesh) in sash_window(s.width, s.height, OpeningHead::Flat, s.panes, -s.back) {
        let stuff = if part == TrimPart::Glass {
            Stuff::Glass
        } else {
            Stuff::PaintedWood
        };
        out.push((m.shape(mesh, stuff), 0.0));
    }
    let sill_h = 0.15;
    if s.surround > 0.0 {
        out.push((
            m.shape(surround(s.width, s.height, s.surround), s.stuff),
            0.0,
        ));
        let half = s.width * 0.5 + s.surround;
        out.push((
            m.shape(window_sill(2.0 * half + 0.16, sill_h, 0.15, 0.25), s.stuff),
            -sill_h,
        ));
        if s.hood != Hood::None {
            out.push((
                m.shape(hood(half + 0.13, s.hood), s.stuff),
                s.height + s.surround - 0.02,
            ));
        }
    } else {
        out.push((
            m.shape(window_sill(s.width + 0.3, sill_h, 0.11, 0.25), s.stuff),
            -sill_h,
        ));
    }
    WindowShapes(out)
}

/// Raised blocks up a corner, long and short by turns. `at` is the corner on the ground, `yaw`
/// turns +Z towards the first wall's outside; the second wall is on the +X side.
pub fn quoins(m: &mut BuildingModel, at: DVec3, yaw: f64, height: f64, course: f64, stuff: Stuff) {
    let n = (height / course).round().max(1.0);
    let h = height / n;
    let mk = |a: f64, b: f64| soft_box(v3(-a, 0.0, -b), v3(0.045, h - 0.001, 0.045), 0.02);
    let (l, s) = (course * 1.9, course * 1.15);
    let sh = [m.shape(mk(l, s), stuff), m.shape(mk(s, l), stuff)];
    for i in 0..n as usize {
        m.stand(sh[i % 2], at + DVec3::Y * h * i as f64, yaw);
    }
}

/// Iron railing along points on the floor: rails, bars and thicker posts at the points.
pub fn railing(m: &mut BuildingModel, line: &[DVec3], height: f64, stuff: Stuff) {
    let bears = m.bears;
    m.bears = false;
    let bar = m.shape(
        soft_box(v3(-0.009, 0.0, -0.009), v3(0.009, height, 0.009), 0.002),
        stuff,
    );
    let post = m.shape(
        soft_box(
            v3(-0.022, 0.0, -0.022),
            v3(0.022, height + 0.05, 0.022),
            0.004,
        ),
        stuff,
    );
    for y in [height, height - 0.13, 0.12] {
        let p: Vec<DVec3> = line.iter().map(|q| *q + DVec3::Y * y).collect();
        m.once(tube(&p, if y == height { 0.026 } else { 0.012 }, 8), stuff);
    }
    let mut run = 0.0;
    let mut next = 0.0;
    for w in line.windows(2) {
        let l = w[0].distance(w[1]);
        while next < run + l {
            let p = w[0].lerp(w[1], (next - run) / l.max(1e-9));
            let k = (next / 0.125).round() as i64;
            m.stand(if k % 16 == 0 { post } else { bar }, p, 0.0);
            next += 0.125;
        }
        run += l;
    }
    if let Some(e) = line.last() {
        m.stand(post, *e, 0.0);
    }
    m.bears = bears;
}

/// Straight flight going down along +Z from the landing edge at `at`, `width` along X. Each step
/// is a slab down to `foot`.
pub fn flight(
    m: &mut BuildingModel,
    at: DVec3,
    width: f64,
    rise: f64,
    steps: u32,
    tread: f64,
    stuff: Stuff,
) {
    let r = rise / f64::from(steps.max(1));
    let cuts = (width / 2.4).round().max(1.0);
    for i in 0..steps.max(1) - 1 {
        let top = at.y - r * f64::from(i + 1);
        let z = at.z + tread * f64::from(i);
        for j in 0..cuts as usize {
            let x = |j: usize| at.x - width * 0.5 + width * j as f64 / cuts;
            m.block(
                v3(x(j) + 0.001, at.y - rise, z),
                v3(
                    x(j + 1) - 0.001,
                    top,
                    z + tread + if i + 2 < steps { 0.0 } else { 0.03 },
                ),
                0.012,
                stuff,
            );
        }
    }
}

/// Turns a model about the vertical, moves it and takes its pieces over as part of `storey`.
pub(crate) fn merge(
    m: &mut BuildingModel,
    other: &BuildingModel,
    at: DVec3,
    yaw: f64,
    storey: u16,
) {
    let from = m.pieces.len();
    m.append(other, at, yaw);
    m.pieces[from..].iter_mut().for_each(|p| p.storey = storey);
}

/// Slab with the plan of a ring sector about `centre`, cut into `n` stones.
pub(crate) fn ring_slab(
    m: &mut BuildingModel,
    centre: DVec3,
    r: [f64; 2],
    a: [f64; 2],
    y: [f64; 2],
    n: usize,
    edge: f64,
    stuff: Stuff,
) {
    let w = (a[1] - a[0]) / n as f64;
    let p = plan_solid(
        &sector(r[0], r[1], -w * 0.5, w * 0.5, 5),
        &worn(y[0], y[1], edge),
    );
    let s = m.shape(p, stuff);
    for i in 0..n {
        m.place(
            s,
            centre,
            DMat3::from_rotation_y(a[0] + w * (i as f64 + 0.5)),
            DVec3::ONE,
        );
    }
}
