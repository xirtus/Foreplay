// SPDX-License-Identifier: MPL-2.0
//! Walls, windows and mouldings shared by the classical buildings of New York
//! (`foreplay-polyamour::nyc_facade`).
//!
//! Licensed under `MPL-2.0`.
//!
//! [`Works`] is a building site: the model, the block shapes in use and the windows already cut, so
//! that every equal window shares its shapes. A wall is laid round a list of [`Opening`]s, square or
//! round-headed; mouldings run along any [`Run`] in stones with mitred corners.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_openings::{OpeningHead, inset_outline};
use crate::building_pieces::{PieceMesh, PieceVertex};
use crate::building_trim::{
    TrimPart, frame_ring, join, lathe, panel_door, plate, sash_window, soft_box, sweep, tube,
};
use crate::classical::{lid, run_profile, skin};
use crate::classical_column::{ColumnShapes, ColumnSpec, column_shapes, stand_column};
use crate::classical_run::{EntablatureSpec, Run, entablature, press_stack};
use crate::classical_wall::{AshlarSpec, Blocks, Face, Hole, arch_cell, ashlar};
use crate::nyc_masonry::{v2, v3};
use bevy_math::{DVec2, DVec3};
use std::collections::HashMap;
use std::f64::consts::PI;

/// Head of an opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Head {
    Flat,
    Round,
}

/// What stands in an opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fill {
    /// Nothing: an arch to walk or look through.
    Open,
    /// Painted sashes; panes across and up in each sash.
    Sash(u32, u32),
    /// Panelled double door with a fanlight.
    Door,
    /// Large metal window: lights across and up, with every `n`th bar a heavy one.
    Metal(u32, u32, u32),
    /// Flat stone panel at the back of the recess.
    Blank,
}

/// Opening in a wall, by the middle of its sill.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opening {
    pub u: f64,
    pub sill: f64,
    pub w: f64,
    /// To the very top, the arch included.
    pub h: f64,
    pub head: Head,
    pub fill: Fill,
    /// Set-back of the window from the wall face.
    pub back: f64,
}

impl Opening {
    pub fn flat(u: f64, sill: f64, w: f64, h: f64, fill: Fill) -> Self {
        Self {
            u,
            sill,
            w,
            h,
            head: Head::Flat,
            fill,
            back: 0.25,
        }
    }
    pub fn round(u: f64, sill: f64, w: f64, h: f64, fill: Fill) -> Self {
        Self {
            u,
            sill,
            w,
            h,
            head: Head::Round,
            fill,
            back: 0.35,
        }
    }
    pub fn back(self, back: f64) -> Self {
        Self { back, ..self }
    }
    pub fn spring(&self) -> f64 {
        match self.head {
            Head::Flat => self.sill + self.h,
            Head::Round => self.sill + self.h - self.w * 0.5,
        }
    }
}

fn outline(w: f64, h: f64, head: Head, n: usize) -> Vec<DVec2> {
    let r = w * 0.5;
    let mut o = vec![v2(-r, 0.0), v2(r, 0.0)];
    match head {
        Head::Flat => o.extend([v2(r, h), v2(-r, h)]),
        Head::Round => o.extend((0..=n).map(|i| {
            let a = PI * i as f64 / n as f64;
            v2(r * a.cos(), h - r + r * a.sin())
        })),
    }
    o
}

/// Bars and one sheet of glass filling an opening: `n` lights across, `k` up, every `heavy`th bar
/// deep and wide. In a round head the bars stop at the frame.
pub fn metal_window(w: f64, h: f64, head: Head, n: u32, k: u32, heavy: u32) -> [PieceMesh; 2] {
    let o = outline(w, h, head, 32);
    let f = (w * 0.018).clamp(0.05, 0.22);
    let mut iron = frame_ring(&o, f, -f * 1.2, 0.0, f * 0.15);
    let r = w * 0.5 - f * 0.5;
    let top_at = |x: f64| match head {
        Head::Flat => h - f * 0.5,
        Head::Round => h - w * 0.5 + (r * r - x * x).max(0.0).sqrt(),
    };
    let half_at = |y: f64| {
        let s = h - w * 0.5;
        if head == Head::Flat || y <= s {
            r
        } else {
            (r * r - (y - s).powi(2)).max(0.0).sqrt()
        }
    };
    let bar = |i: u32| {
        if heavy > 0 && i % heavy == 0 {
            (f * 0.55, f * 1.1)
        } else {
            (f * 0.20, f * 0.5)
        }
    };
    for i in 1..n {
        let x = -w * 0.5 + w * f64::from(i) / f64::from(n);
        let (a, d) = bar(i);
        join(
            &mut iron,
            &soft_box(v3(x - a, f * 0.4, -d), v3(x + a, top_at(x), 0.0), a * 0.3),
        );
    }
    for i in 1..k {
        let y = h * f64::from(i) / f64::from(k);
        let (a, d) = bar(i);
        let e = half_at(y + a);
        if e > 0.1 {
            join(
                &mut iron,
                &soft_box(v3(-e, y - a, -d), v3(e, y + a, -0.004), a * 0.3),
            );
        }
    }
    [
        iron,
        plate(&inset_outline(&o, f * 0.5), -f * 0.42, -f * 0.34, 0.0),
    ]
}

/// Building site of one building.
#[derive(Default)]
#[allow(missing_debug_implementations)]
pub struct Works {
    pub m: BuildingModel,
    pub blocks: Blocks,
    windows: HashMap<[i64; 8], Vec<u32>>,
    boxes: HashMap<[i64; 5], u32>,
    /// What the bars of the large windows are made of; cast iron when left out.
    pub bars: Option<Stuff>,
    /// What sashes and doors are made of; painted wood when left out.
    pub joinery: Option<Stuff>,
    /// What the panes of the large windows are made of; clear glass when left out.
    pub pane: Option<Stuff>,
}

impl Works {
    pub fn new() -> Self {
        Self {
            m: BuildingModel {
                bears: true,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// Runs `f` with pieces that carry nothing.
    pub fn light<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let b = self.m.bears;
        self.m.bears = false;
        let r = f(self);
        self.m.bears = b;
        r
    }

    /// Box of the size `s` standing at `at`, turned by `yaw`; equal boxes share a shape.
    pub fn cube(&mut self, at: DVec3, s: DVec3, yaw: f64, edge: f64, stuff: Stuff) -> u32 {
        let q = |v: f64| (v * 2000.0).round() as i64;
        let id = *self
            .boxes
            .entry([q(s.x), q(s.y), q(s.z), q(edge), stuff as i64])
            .or_insert_with(|| {
                self.m.shape(
                    soft_box(
                        v3(-s.x * 0.5, 0.0, -s.z * 0.5),
                        v3(s.x * 0.5, s.y, s.z * 0.5),
                        edge,
                    ),
                    stuff,
                )
            });
        self.m.stand(id, at, yaw)
    }

    /// Fills an opening of the wall `face`.
    pub fn fill(&mut self, face: &Face, o: &Opening) {
        let q = |v: f64| (v * 1000.0).round() as i64;
        let (kind, a, b, c) = match o.fill {
            Fill::Open => return,
            Fill::Sash(a, b) => (1, a, b, 0),
            Fill::Door => (2, 0, 0, 0),
            Fill::Metal(a, b, c) => (3, a, b, c),
            Fill::Blank => (4, 0, 0, 0),
        };
        let key = [
            q(o.w),
            q(o.h),
            q(o.back),
            i64::from(o.head == Head::Round),
            kind,
            i64::from(a),
            i64::from(b),
            i64::from(c),
        ];
        let bars = self.bars.unwrap_or(Stuff::CastIron);
        let pane = self.pane.unwrap_or(Stuff::Glass);
        let wood = self.joinery.unwrap_or(Stuff::PaintedWood);
        let m = &mut self.m;
        let ids = self.windows.entry(key).or_insert_with(|| {
            let head = if o.head == Head::Round {
                OpeningHead::Round
            } else {
                OpeningHead::Flat
            };
            let parts = |m: &mut BuildingModel, t: Vec<(TrimPart, PieceMesh)>| -> Vec<u32> {
                t.into_iter()
                    .filter(|(_, p)| !p.indices.is_empty())
                    .map(|(k, p)| {
                        let s = match k {
                            TrimPart::Glass => Stuff::Glass,
                            TrimPart::Stone => Stuff::Granite,
                            TrimPart::Brass => Stuff::Bronze,
                            TrimPart::Joinery | TrimPart::DoorLeaf => wood,
                        };
                        m.shape(p, s)
                    })
                    .collect()
            };
            match o.fill {
                Fill::Sash(a, b) => parts(m, sash_window(o.w, o.h, head, [a, b], -o.back)),
                Fill::Door => {
                    let leaf = if o.head == Head::Round {
                        o.h - o.w * 0.5
                    } else {
                        o.h * 0.78
                    };
                    parts(m, panel_door(o.w, o.h, head, leaf, -o.back))
                }
                Fill::Metal(a, b, c) => {
                    let [iron, glass] = metal_window(o.w, o.h, o.head, a, b, c);
                    let set = |mut p: PieceMesh| {
                        p.vertices
                            .iter_mut()
                            .for_each(|v| v.pos[2] -= o.back as f32);
                        p
                    };
                    vec![m.shape(set(iron), bars), m.shape(set(glass), pane)]
                }
                _ => vec![m.shape(
                    plate(&outline(o.w, o.h, o.head, 24), -o.back - 0.12, -o.back, 0.0),
                    Stuff::Limestone,
                )],
            }
        });
        let bears = std::mem::replace(&mut m.bears, false);
        for s in ids.iter() {
            face.put(m, *s, o.u, o.sill, 0.0);
        }
        m.bears = bears;
    }

    /// Lays a wall round `openings` and fills them. Round heads get a ring of wedge stones that
    /// reaches `ring` past the opening.
    pub fn wall(
        &mut self,
        face: &Face,
        u: [f64; 2],
        y: [f64; 2],
        openings: &[Opening],
        ring: f64,
        s: &AshlarSpec,
    ) {
        let mut holes = Vec::new();
        for o in openings {
            let r = o.w * 0.5;
            holes.push(Hole {
                u: [o.u - r, o.u + r],
                y: [o.sill, o.spring()],
            });
            if o.head == Head::Round {
                let c = [o.u - r - ring, o.u + r + ring];
                let t = [o.spring(), (o.spring() + r + ring).min(y[1])];
                holes.push(Hole { u: c, y: t });
                let n =
                    ((PI * (r + ring * 0.5) / s.course.max(0.3)).round() as u32).clamp(7, 21) | 1;
                arch_cell(&mut self.m, face, c, t, r, n, s);
            }
        }
        ashlar(&mut self.m, &mut self.blocks, face, u, y, &holes, s);
        for o in openings {
            self.fill(face, o);
        }
    }

    /// Moulding of the profile `(out, up)` along `run`, whose points give the foot, in stones of
    /// about `size`.
    pub fn moulding(&mut self, run: &Run, profile: &[DVec2], size: f64, stuff: Stuff) {
        for (a, c) in run.stones(size, &[]) {
            let f = run.frames(a + 0.001, c - 0.001);
            self.m.once(run_profile(profile, &f, false), stuff);
        }
    }

    /// Same blocks at even places along a run, `out` in front of it.
    pub fn row(
        &mut self,
        run: &Run,
        pitch: f64,
        out: f64,
        up: f64,
        size: DVec3,
        edge: f64,
        stuff: Stuff,
    ) {
        for (p, o, _) in run.spread(pitch, out) {
            self.cube(p + DVec3::Y * up, size, o.x.atan2(o.z), edge, stuff);
        }
    }

    /// Entablature on a run at the top of the columns. Returns its top.
    pub fn entablature(
        &mut self,
        run: &Run,
        column: &ColumnSpec,
        axes: &[f64],
        tall: f64,
        back: f64,
        crown: bool,
    ) -> f64 {
        let st = run.stretches();
        let e = EntablatureSpec {
            order: column.order,
            diameter: column.diameter,
            tall,
            face: column.diameter * 0.5 * column.order.canon().top,
            back,
            stone: column.diameter * 1.7,
            bearings: axes
                .iter()
                .copied()
                .filter(|a| {
                    !st.iter()
                        .any(|s| (s.from - a).abs() < 0.01 || (s.to - a).abs() < 0.01)
                })
                .collect(),
            triglyphs: Vec::new(),
            crown,
            stuff: column.stuff,
        };
        entablature(&mut self.m, run, &e);
        run.at(0.0).0.y + e.height()
    }

    /// Slabs laid over a rectangle, `lo` and `hi` as `(x, z)`.
    pub fn slabs(&mut self, lo: DVec2, hi: DVec2, y: [f64; 2], size: f64, stuff: Stuff) {
        crate::us_stone::slabs(&mut self.m, lo, hi, y, size, 0.006, stuff);
    }

    /// Column standing free or half sunk in a wall.
    pub fn column(&mut self, c: &ColumnShapes, at: DVec3, yaw: f64) {
        let ids = stand_column(&mut self.m, c, at, yaw, DVec3::ONE);
        press_stack(&mut self.m, &ids);
    }
}

/// Column whose back is cut off flat, `sink` behind its axis inside the wall.
pub fn engaged_column(m: &mut BuildingModel, s: &ColumnSpec, sink: f64) -> ColumnShapes {
    let c = column_shapes(m, s);
    for &(id, _) in &c.parts {
        let sh = &mut m.shapes[id as usize];
        for l in &mut sh.lods {
            for v in &mut l.mesh.vertices {
                v.pos[2] = v.pos[2].max(-sink as f32);
            }
        }
        sh.lo.z = sh.lo.z.max(-sink);
    }
    c
}

/// Moulding along an open path on a wall whose outside looks along +Z, `(out, up)` in the wall.
pub fn trim_on_wall(path: &[DVec2], profile: &[DVec2], closed: bool) -> PieceMesh {
    // sweep wants its up along the wall's outside
    let p: Vec<DVec3> = path.iter().map(|q| v3(q.x, q.y, 0.0)).collect();
    let mut q: Vec<DVec2> = profile.to_vec();
    q.reverse();
    sweep(&q, &p, DVec3::Z, closed)
}

/// Keystone with a scroll, its foot on the soffit; `h` high, standing out by `out`.
pub fn keystone(w: f64, h: f64, out: f64) -> PieceMesh {
    let mut rows = Vec::new();
    for i in 0..=12 {
        let t = f64::from(i) / 12.0;
        let z = out * (0.55 + 0.45 * (t * PI * 1.35).sin().abs().powf(0.8)) * (0.72 + 0.28 * t);
        let e = w * 0.5 * (0.72 + 0.28 * t);
        rows.push(vec![
            v3(-e, h * t, -0.05),
            v3(e, h * t, -0.05),
            v3(e, h * t, z),
            v3(e * 0.55, h * t, z * 1.12),
            v3(-e * 0.55, h * t, z * 1.12),
            v3(-e, h * t, z),
        ]);
    }
    rows.iter_mut().for_each(|r| r.reverse());
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::Y));
    join(&mut m, &lid(&rows[rows.len() - 1], DVec3::Y));
    crate::roman_arch::outward(m)
}

/// Garland hanging between two points `w` apart, `drop` deep: leaves and fruit on a rope, with a
/// ribbon falling at each end. The wall is Z = 0.
pub fn festoon(w: f64, drop: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let at = |t: f64| v2((t - 0.5) * w, -drop * (1.0 - (2.0 * t - 1.0).powi(2)));
    let n = (w / (drop * 0.16)).round().clamp(9.0, 28.0) as usize;
    for i in 0..n {
        let t = (i as f64 + 0.5) / n as f64;
        let p = at(t);
        let fat = drop * (0.10 + 0.10 * (PI * t).sin());
        for (dx, dy, k) in [
            (0.0, 0.0, 1.0),
            (0.55, 0.65, 0.62),
            (-0.5, -0.7, 0.66),
            (0.35, -0.2, 0.7),
        ] {
            let turn = (i as f64 * 2.4).sin() * 0.3;
            let c = v3(
                p.x + fat * (dx + turn) * 0.8,
                p.y + fat * dy * 0.8,
                fat * (0.35 + 0.25 * k),
            );
            join(&mut m, &ball(c, fat * k, 6));
        }
    }
    for e in [-1.0, 1.0] {
        let x = e * w * 0.5;
        join(&mut m, &ball(v3(x, 0.0, drop * 0.09), drop * 0.17, 8));
        let mut path = Vec::new();
        for i in 0..=8 {
            let t = f64::from(i) / 8.0;
            path.push(v3(
                x + e * drop * 0.07 * (t * 7.0).sin(),
                -t * drop * 1.05,
                drop * 0.05,
            ));
        }
        join(&mut m, &tube(&path, drop * 0.05, 6));
    }
    m
}

/// Wreath of leaves of the radius `r` on a wall.
pub fn wreath(r: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let n = 26;
    for i in 0..n {
        let a = std::f64::consts::TAU * f64::from(i) / f64::from(n);
        for (k, s) in [(0.90, 0.115), (1.08, 0.10), (0.99, 0.13)] {
            join(
                &mut m,
                &ball(v3(a.cos() * r * k, a.sin() * r * k, r * 0.06), r * s, 6),
            );
        }
    }
    m
}

fn ball(c: DVec3, r: f64, n: usize) -> PieceMesh {
    let p: Vec<DVec2> = (0..=n)
        .map(|i| {
            let a = PI * (i as f64 / n as f64 - 0.5);
            v2((r * a.cos()).max(0.0), r * a.sin())
        })
        .collect();
    lathe(&p, c, n * 2)
}

/// Shield in a scrolled frame, `w` wide and `h` high, on a wall.
pub fn cartouche(w: f64, h: f64) -> PieceMesh {
    let n = 40;
    let shield = |k: f64| -> Vec<DVec2> {
        (0..n)
            .map(|i| {
                let a = std::f64::consts::TAU * f64::from(i) / f64::from(n);
                let s = a.sin();
                // broad above, drawn to a point below
                let x =
                    a.cos() * (0.5 - 0.10 * (-s).max(0.0)) * (1.0 - 0.35 * (-s).max(0.0).powi(3));
                v2(x * w * k, (s * 0.5 + 0.02 * (a * 6.0).cos()) * h * k)
            })
            .collect()
    };
    let deep = w * 0.16;
    let rows: Vec<Vec<DVec3>> = [
        (1.0, 0.0),
        (1.0, 0.45),
        (0.95, 0.80),
        (0.86, 0.90),
        (0.78, 0.72),
        (0.74, 0.42),
        (0.60, 0.62),
        (0.35, 0.80),
        (0.10, 0.86),
    ]
    .iter()
    .map(|&(k, z)| shield(k).iter().map(|q| v3(q.x, q.y, z * deep)).collect())
    .collect();
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[rows.len() - 1], DVec3::Z));
    join(&mut m, &lid(&rows[0], -DVec3::Z));
    let mut m = crate::roman_arch::outward(m);
    // scrolls at the shoulders and the foot
    for (x, y, r) in [
        (-0.44, 0.40, 0.13),
        (0.44, 0.40, 0.13),
        (-0.40, -0.18, 0.10),
        (0.40, -0.18, 0.10),
        (0.0, -0.50, 0.11),
        (0.0, 0.50, 0.15),
    ] {
        let mut path = Vec::new();
        for i in 0..=22 {
            let t = f64::from(i) / 22.0;
            let a = t * 9.0;
            let q = r * w * (1.0 - 0.80 * t);
            let s = if x < 0.0 { -1.0 } else { 1.0 };
            path.push(v3(
                x * w + s * q * a.cos(),
                y * h + q * a.sin(),
                deep * (0.55 + 0.35 * t),
            ));
        }
        join(&mut m, &tube(&path, r * w * 0.22, 6));
    }
    m
}

/// Moulded capping course: `out` stands out, `h` high, `back` deep behind the run.
pub fn cap_profile(out: f64, h: f64, back: f64) -> Vec<DVec2> {
    [
        [-back / out, 0.0],
        [0.0, 0.0],
        [0.12, 0.10],
        [0.20, 0.16],
        [0.36, 0.30],
        [0.62, 0.40],
        [0.80, 0.44],
        [0.80, 0.70],
        [0.90, 0.78],
        [1.0, 0.90],
        [1.0, 1.0],
        [-back / out, 1.0],
    ]
    .map(|p| v2(p[0] * out, p[1] * h))
    .to_vec()
}

/// Base course that spreads towards the ground.
pub fn base_profile(out: f64, h: f64, back: f64) -> Vec<DVec2> {
    [
        [-back / out, 0.0],
        [1.0, 0.0],
        [1.0, 0.52],
        [0.92, 0.56],
        [0.80, 0.60],
        [0.74, 0.70],
        [0.42, 0.80],
        [0.30, 0.88],
        [0.10, 0.93],
        [0.0, 1.0],
        [-back / out, 1.0],
    ]
    .map(|p| v2(p[0] * out, p[1] * h))
    .to_vec()
}

/// Large cornice with room for brackets under the corona.
pub fn cornice_profile(out: f64, h: f64, back: f64) -> Vec<DVec2> {
    [
        [-back / out, 0.0],
        [0.03, 0.0],
        [0.03, 0.08],
        [0.08, 0.12],
        [0.12, 0.20],
        [0.14, 0.22],
        [0.14, 0.50],
        [0.76, 0.50],
        [0.76, 0.47],
        [0.79, 0.47],
        [0.79, 0.68],
        [0.82, 0.70],
        [0.84, 0.74],
        [0.90, 0.80],
        [0.97, 0.90],
        [1.0, 0.94],
        [1.0, 1.0],
        [-back / out, 1.0],
    ]
    .map(|p| v2(p[0] * out, p[1] * h))
    .to_vec()
}

/// One stroke of a capital: a straight bar, or part of an ellipse, with its weight.
enum Stroke {
    Bar([f64; 4], f64),
    Bow([f64; 4], [f64; 2]),
}

/// Strokes and width of a Roman capital one unit high.
fn capital_letter(c: char) -> (Vec<Stroke>, f64) {
    use Stroke::{Bar, Bow};
    const T: f64 = 0.15;
    const S: f64 = 0.075;
    // stems with their serifs
    let stem = |x: f64, w: f64| {
        vec![
            Bar([x, 0.0, x, 1.0], w),
            Bar([x - 0.14, 0.025, x + 0.14, 0.025], 0.05),
            Bar([x - 0.14, 0.975, x + 0.14, 0.975], 0.05),
        ]
    };
    let mut v = Vec::new();
    let w = match c {
        'A' => {
            v.extend([
                Bar([0.10, 0.0, 0.40, 1.0], S),
                Bar([0.40, 1.0, 0.72, 0.0], T),
                Bar([0.20, 0.36, 0.60, 0.36], S),
                Bar([0.0, 0.025, 0.20, 0.025], 0.05),
                Bar([0.58, 0.025, 0.86, 0.025], 0.05),
            ]);
            0.84
        }
        'B' | 'P' | 'R' => {
            v.extend(stem(0.16, T));
            v.push(Bow([0.22, 0.745, 0.32, 0.22], [-90.0, 90.0]));
            v.extend([
                Bar([0.16, 0.965, 0.24, 0.965], S),
                Bar([0.16, 0.525, 0.24, 0.525], S),
            ]);
            if c == 'B' {
                v.extend([
                    Bow([0.24, 0.28, 0.36, 0.245], [-90.0, 90.0]),
                    Bar([0.16, 0.035, 0.26, 0.035], S),
                ]);
            }
            if c == 'R' {
                v.extend([
                    Bar([0.30, 0.52, 0.68, 0.0], T),
                    Bar([0.58, 0.025, 0.80, 0.025], 0.05),
                ]);
            }
            if c == 'P' { 0.62 } else { 0.72 }
        }
        'C' | 'G' => {
            v.push(Bow([0.50, 0.5, 0.42, 0.46], [48.0, 312.0]));
            v.push(Bar([0.80, 0.70, 0.80, 0.90], 0.05));
            if c == 'G' {
                v.extend([
                    Bar([0.80, 0.08, 0.80, 0.42], T),
                    Bar([0.62, 0.42, 0.94, 0.42], 0.05),
                ]);
                0.94
            } else {
                v.push(Bar([0.80, 0.10, 0.80, 0.26], 0.05));
                0.86
            }
        }
        'D' => {
            v.extend(stem(0.16, T));
            v.extend([
                Bow([0.30, 0.5, 0.52, 0.465], [-90.0, 90.0]),
                Bar([0.16, 0.035, 0.32, 0.035], S),
                Bar([0.16, 0.965, 0.32, 0.965], S),
            ]);
            0.88
        }
        'E' | 'F' | 'L' => {
            v.extend(stem(0.16, T));
            if c != 'L' {
                v.extend([
                    Bar([0.16, 0.965, 0.60, 0.965], S),
                    Bar([0.58, 0.82, 0.58, 1.0], 0.05),
                    Bar([0.16, 0.52, 0.50, 0.52], S),
                    Bar([0.49, 0.44, 0.49, 0.60], 0.05),
                ]);
            }
            if c != 'F' {
                v.extend([
                    Bar([0.16, 0.035, 0.62, 0.035], S),
                    Bar([0.61, 0.0, 0.61, 0.20], 0.05),
                ]);
            }
            0.68
        }
        'H' | 'N' | 'M' | 'U' => {
            let r = if c == 'M' { 0.86 } else { 0.66 };
            match c {
                'H' => {
                    v.extend(stem(0.16, T));
                    v.extend(stem(r, T));
                    v.push(Bar([0.16, 0.52, r, 0.52], S));
                }
                'N' => {
                    v.extend(stem(0.14, S));
                    v.extend(stem(r + 0.04, S));
                    v.push(Bar([0.14, 1.0, r + 0.02, 0.0], T));
                }
                'M' => {
                    v.extend(stem(0.14, S));
                    v.extend(stem(r, T));
                    v.extend([
                        Bar([0.14, 1.0, 0.49, 0.05], T),
                        Bar([0.49, 0.05, 0.86, 1.0], S),
                    ]);
                }
                _ => v.extend([
                    Bar([0.16, 0.36, 0.16, 1.0], T),
                    Bar([r, 0.36, r, 1.0], S),
                    Bow([0.41, 0.36, 0.25, 0.32], [180.0, 360.0]),
                    Bar([0.02, 0.975, 0.30, 0.975], 0.05),
                    Bar([r - 0.14, 0.975, r + 0.14, 0.975], 0.05),
                ]),
            }
            r + 0.18
        }
        'I' => {
            v.extend(stem(0.16, T));
            0.32
        }
        'K' => {
            v.extend(stem(0.16, T));
            v.extend([
                Bar([0.20, 0.42, 0.62, 1.0], S),
                Bar([0.32, 0.58, 0.68, 0.0], T),
                Bar([0.56, 0.025, 0.80, 0.025], 0.05),
                Bar([0.50, 0.975, 0.74, 0.975], 0.05),
            ]);
            0.76
        }
        'O' | 'Q' => {
            v.push(Bow([0.50, 0.5, 0.43, 0.46], [0.0, 360.0]));
            1.0
        }
        'S' => {
            v.extend([
                Bow([0.31, 0.74, 0.21, 0.22], [30.0, 270.0]),
                Bow([0.31, 0.27, 0.23, 0.235], [-150.0, 90.0]),
                Bar([0.50, 0.76, 0.50, 0.93], 0.05),
                Bar([0.08, 0.08, 0.08, 0.26], 0.05),
            ]);
            0.62
        }
        'T' => {
            v.extend([
                Bar([0.40, 0.0, 0.40, 1.0], T),
                Bar([0.26, 0.025, 0.54, 0.025], 0.05),
                Bar([0.05, 0.965, 0.75, 0.965], S),
                Bar([0.06, 0.80, 0.06, 1.0], 0.05),
                Bar([0.74, 0.80, 0.74, 1.0], 0.05),
            ]);
            0.80
        }
        'V' | 'W' | 'Y' | 'X' => {
            match c {
                'V' => v.extend([
                    Bar([0.10, 1.0, 0.42, 0.0], T),
                    Bar([0.42, 0.0, 0.74, 1.0], S),
                ]),
                'Y' => v.extend([
                    Bar([0.10, 1.0, 0.42, 0.45], T),
                    Bar([0.42, 0.45, 0.74, 1.0], S),
                    Bar([0.42, 0.0, 0.42, 0.48], T),
                    Bar([0.28, 0.025, 0.56, 0.025], 0.05),
                ]),
                'X' => v.extend([
                    Bar([0.10, 1.0, 0.72, 0.0], T),
                    Bar([0.72, 1.0, 0.10, 0.0], S),
                ]),
                _ => v.extend([
                    Bar([0.10, 1.0, 0.36, 0.0], T),
                    Bar([0.36, 0.0, 0.60, 1.0], S),
                    Bar([0.54, 1.0, 0.82, 0.0], T),
                    Bar([0.82, 0.0, 1.08, 1.0], S),
                ]),
            }
            let r = if c == 'W' { 1.08 } else { 0.74 };
            v.extend([
                Bar([0.0, 0.975, 0.24, 0.975], 0.05),
                Bar([r - 0.10, 0.975, r + 0.10, 0.975], 0.05),
            ]);
            r + 0.10
        }
        _ => 0.42,
    };
    (v, w)
}

/// Line of Roman capitals `h` high standing `deep` out of a wall, the middle of its foot at the
/// origin. Knows the letters A to Y without J and Z.
pub fn lettering(text: &str, h: f64, deep: f64) -> PieceMesh {
    const GAP: f64 = 0.16;
    let letters: Vec<_> = text.chars().map(capital_letter).collect();
    let total = letters.iter().map(|l| l.1 + GAP).sum::<f64>() - GAP;
    let mut m = PieceMesh::default();
    let mut x = -total * 0.5;
    let mut put = |p: &[DVec2], x: f64| {
        let p: Vec<DVec2> = p.iter().map(|q| (*q + v2(x, 0.0)) * h).collect();
        join(&mut m, &plate(&p, -0.004, deep, 0.0));
    };
    for (strokes, w) in &letters {
        for s in strokes {
            match *s {
                Stroke::Bar([x0, y0, x1, y1], t) => {
                    // slanted bars are cut level at head and foot
                    let level = (y1 - y0).abs() > 0.3;
                    let len = (x1 - x0).hypot(y1 - y0);
                    let n = if level {
                        v2(t * 0.5 * len / (y1 - y0).abs(), 0.0)
                    } else {
                        v2(y0 - y1, x1 - x0) / len * t * 0.5
                    };
                    let (a, b) = (v2(x0, y0), v2(x1, y1));
                    let mut p = [a - n, a + n, b + n, b - n];
                    let area: f64 = (0..4).map(|i| p[i].perp_dot(p[(i + 1) % 4])).sum();
                    if area < 0.0 {
                        p.reverse();
                    }
                    put(&p, x);
                }
                Stroke::Bow([cx, cy, rx, ry], [a, b]) => {
                    let n = ((b - a) / 12.0).ceil().max(3.0) as usize;
                    let at = |i: usize| {
                        let t = (a + (b - a) * i as f64 / n as f64).to_radians();
                        // the bow swells at the sides
                        let half = 0.035 + 0.045 * t.cos().abs().powi(2);
                        let o = v2(t.cos(), t.sin());
                        (v2(cx + rx * o.x, cy + ry * o.y), o * half)
                    };
                    for i in 0..n {
                        let ((p, u), (q, v)) = (at(i), at(i + 1));
                        put(&[p - u, p + u, q + v, q - v], x);
                    }
                }
            }
        }
        x += w + GAP;
    }
    m
}

/// Covers a sloping roof plane with sheets that carry rolls. `q` runs along the eaves from
/// `q[0]` to `q[1]`, seen from outside from left to right, then along the ridge from `q[2]` back to
/// `q[3]`; the ridge may be a point.
pub fn slope(m: &mut BuildingModel, q: [DVec3; 4], size: f64, stuff: Stuff) {
    let up = ((q[2] + q[3]) - (q[0] + q[1])) * 0.5;
    let rows = (up.length() / (size * 2.2)).round().max(1.0);
    let n = (q[1] - q[0]).cross(q[3] - q[0]).normalize_or(DVec3::Y);
    let at = |u: f64, v: f64| q[0].lerp(q[1], u).lerp(q[3].lerp(q[2], u), v);
    let bears = std::mem::replace(&mut m.bears, false);
    for j in 0..rows as usize {
        let (v0, v1) = (j as f64 / rows, (j + 1) as f64 / rows);
        let wide = at(0.0, v0).distance(at(1.0, v0));
        let c = (wide / (size * 2.2)).round().max(1.0);
        for i in 0..c as usize {
            let (u0, u1) = (i as f64 / c, (i + 1) as f64 / c);
            // each row laps over the one below
            let (lift0, lift1) = (n * 0.075, n * 0.035);
            let p = [
                at(u0, v0) + lift0,
                at(u1, v0) + lift0,
                at(u1, v1) + lift1,
                at(u0, v1) + lift1,
            ];
            let mut s = between(&p.map(|q| q - n * 0.03), &p);
            for k in 0..4 {
                let t = (f64::from(k) + 0.5) / 4.0;
                let (a, b) = (p[0].lerp(p[1], t), p[3].lerp(p[2], t));
                if p[2].distance(p[3]) < 0.4 * p[0].distance(p[1]) && k != 1 && k != 2 {
                    continue;
                }
                let x = (p[1] - p[0]).normalize_or_zero() * size * 0.10;
                let top = n * size * 0.075;
                join(
                    &mut s,
                    &between(&[b - x, b + x, b + top], &[a - x, a + x, a + top]),
                );
            }
            m.once(s, stuff);
        }
    }
    m.bears = bears;
}

/// Closed solid between two convex outlines with as many points; `to` runs anticlockwise seen from
/// outside, past `to`. Points may coincide.
pub fn between(from: &[DVec3], to: &[DVec3]) -> PieceMesh {
    let mut m = PieceMesh::default();
    let n = to.len();
    let mut face = |q: &[DVec3]| {
        let nor = (1..q.len() - 1)
            .map(|i| (q[i] - q[0]).cross(q[i + 1] - q[0]))
            .sum::<DVec3>();
        if nor.length() < 1e-9 {
            return;
        }
        let k = m.vertices.len() as u32;
        m.vertices.extend(q.iter().map(|q| PieceVertex {
            pos: q.as_vec3().to_array(),
            normal: nor.normalize().as_vec3().to_array(),
            uv: [q.x as f32, q.z as f32],
            edge: 0.2,
        }));
        m.indices
            .extend((1..q.len() as u32 - 1).flat_map(|i| [k, k + i, k + i + 1]));
    };
    face(to);
    face(&from.iter().rev().copied().collect::<Vec<_>>());
    for i in 0..n {
        let j = (i + 1) % n;
        face(&[from[i], from[j], to[j], to[i]]);
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_windows_share_their_shapes() {
        let mut w = Works::new();
        let f = Face::Flat {
            origin: DVec3::ZERO,
            out: DVec3::Z,
        };
        let o: Vec<Opening> = [-3.0, 0.0, 3.0]
            .iter()
            .map(|u| Opening::round(*u, 1.0, 1.4, 3.0, Fill::Metal(4, 6, 2)))
            .collect();
        w.wall(
            &f,
            [-5.0, 5.0],
            [0.0, 5.0],
            &o,
            0.3,
            &AshlarSpec {
                thick: 0.5,
                course: 0.5,
                length: 1.2,
                edge: 0.01,
                stuff: Stuff::Limestone,
            },
        );
        let glass =
            w.m.shapes
                .iter()
                .filter(|s| s.stuff == Stuff::Glass)
                .count();
        assert_eq!(glass, 1);
        // no stone stands in an opening
        for (b, p) in w.m.boxes().iter().zip(&w.m.pieces).filter(|(_, p)| p.bears) {
            assert!(
                !(b.center.x.abs() < 0.5 && b.center.y > 1.2 && b.center.y < 3.6),
                "{b:?} {:?}",
                w.m.shapes[p.shape as usize].stuff
            );
        }
    }

    #[test]
    fn letters_have_ink() {
        for c in "ABCDEFGHIKLMNOPQRSTUVWXY".chars() {
            let m = lettering(&c.to_string(), 1.0, 0.02);
            assert!(m.indices.len() > 30, "{c}");
            assert!(
                m.vertices.iter().all(|v| v.pos[1] > -0.1 && v.pos[1] < 1.1),
                "{c}"
            );
        }
    }
}
