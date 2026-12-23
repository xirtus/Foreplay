// SPDX-License-Identifier: MPL-2.0
//! Tower kit: setbacks, floors, window bays, crowns and spires (`foreplay-polyamour::skyline_kit`).
//!
//! Licensed under `MPL-2.0`.
//!
//! A tall building is made the way the zoning towers of the 1920s were drawn: a stack of
//! [`Tier`]s, each an outline in plan that holds for a run of floors. Every floor of every outer
//! edge is cut into bays; each bay is a pier, a spandrel under the window, a lintel over it, a
//! window frame and a pane, all separate pieces that can come apart. Shapes that repeat (the unit
//! box, one window of a given size) are made once and laid many times, so a 77 storey tower stays
//! a few thousand shapes.
//!
//! Plan points are `(x, z)` in metres with y up. An outline runs so that the outside of each
//! edge `a -> b` is `(d.y, -d.x)` for `d = b - a`; [`rect`] gives that order.
//!
//! [`square_lathe`] turns a profile of (half width, height) about the vertical with square rings,
//! which gives stepped ziggurats, groin-vault crowns and tapering needles in one call.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceMesh, PieceVertex};
use crate::building_trim::{plate, soft_box};
use crate::iron_glass::{Part, part_one, put};
use bevy_math::{DMat3, DVec2, DVec3};
use std::collections::HashMap;

pub const FT: f64 = 0.3048;

// ---------------------------------------------------------------------------------------------
// Small mesh writer
// ---------------------------------------------------------------------------------------------

/// Builds a [`PieceMesh`] from points, flat or smooth.
#[derive(Debug, Default)]
pub struct Mesher {
    pub m: PieceMesh,
}

impl Mesher {
    pub fn v(&mut self, p: DVec3, n: DVec3, uv: DVec2, edge: f64) -> u32 {
        self.m.vertices.push(PieceVertex {
            pos: p.as_vec3().to_array(),
            normal: n.normalize_or(DVec3::Y).as_vec3().to_array(),
            uv: uv.as_vec2().to_array(),
            edge: edge as f32,
        });
        (self.m.vertices.len() - 1) as u32
    }

    /// Triangle turned to face along its vertex normals.
    pub fn tri(&mut self, t: [u32; 3]) {
        let p = t.map(|i| DVec3::from(self.m.vertices[i as usize].pos.map(f64::from)));
        let n = t.iter().fold(DVec3::ZERO, |s, &i| {
            s + DVec3::from(self.m.vertices[i as usize].normal.map(f64::from))
        });
        let c = (p[1] - p[0]).cross(p[2] - p[0]);
        if c.length_squared() < 1e-18 {
            return;
        }
        self.m.indices.extend(if c.dot(n) >= 0.0 {
            t
        } else {
            [t[0], t[2], t[1]]
        });
    }

    pub fn quad(&mut self, q: [u32; 4]) {
        self.tri([q[0], q[1], q[2]]);
        self.tri([q[0], q[2], q[3]]);
    }

    /// Flat polygon facing `n` (fan from the first point; convex only).
    pub fn flat(&mut self, p: &[DVec3], n: DVec3, edge: f64) {
        let t = n.any_orthonormal_vector();
        let b = n.cross(t);
        let ids: Vec<u32> = p
            .iter()
            .map(|&q| self.v(q, n, DVec2::new(q.dot(t), q.dot(b)), edge))
            .collect();
        for i in 1..ids.len().saturating_sub(1) {
            self.tri([ids[0], ids[i], ids[i + 1]]);
        }
    }

    /// Flat polygon with its normal from its winding (counter-clockwise seen from the front).
    pub fn face(&mut self, p: &[DVec3], edge: f64) {
        let mut n = DVec3::ZERO;
        for i in 0..p.len() {
            n += p[i].cross(p[(i + 1) % p.len()]);
        }
        self.flat(p, n.normalize_or(DVec3::Y), edge);
    }

    /// Closed prism from a convex or star-free outline `bottom` moved by `up`.
    pub fn prism(&mut self, bottom: &[DVec3], up: DVec3) {
        let n = bottom.len();
        for i in 0..n {
            let (a, b) = (bottom[i], bottom[(i + 1) % n]);
            self.face(&[a, b, b + up, a + up], 0.5);
        }
        let top: Vec<DVec3> = bottom.iter().map(|&p| p + up).collect();
        self.face(&top, 0.5);
        let rev: Vec<DVec3> = bottom.iter().rev().copied().collect();
        self.face(&rev, 0.5);
    }

    pub fn done(self) -> PieceMesh {
        self.m
    }
}

/// Plate from an outline in plan between two heights.
pub fn floor_plate(outline: &[DVec2], y0: f64, y1: f64, bevel: f64) -> PieceMesh {
    // `plate` wants a counter-clockwise outline in (x, -z) and extrudes along +z.
    let mut p: Vec<DVec2> = outline.iter().map(|q| DVec2::new(q.x, -q.y)).collect();
    if signed_area(&p) < 0.0 {
        p.reverse();
    }
    let mut m = plate(&p, y0, y1, bevel);
    for v in &mut m.vertices {
        let [x, y, z] = v.pos;
        v.pos = [x, z, -y];
        let [nx, ny, nz] = v.normal;
        v.normal = [nx, nz, -ny];
    }
    m
}

pub fn signed_area(p: &[DVec2]) -> f64 {
    (0..p.len())
        .map(|i| p[i].perp_dot(p[(i + 1) % p.len()]))
        .sum::<f64>()
        * 0.5
}

/// Rectangle centred on `c`, in kit order.
pub fn rect(c: DVec2, half: DVec2) -> Vec<DVec2> {
    vec![
        c + DVec2::new(-half.x, -half.y),
        c + DVec2::new(half.x, -half.y),
        c + DVec2::new(half.x, half.y),
        c + DVec2::new(-half.x, half.y),
    ]
}

/// Rectangle with each corner cut in by a square notch of side `notch` (the stepped corners
/// of Art Deco shafts). Kit order.
pub fn notched(c: DVec2, half: DVec2, notch: f64) -> Vec<DVec2> {
    let (x, z, k) = (half.x, half.y, notch);
    [
        (-x + k, -z),
        (x - k, -z),
        (x - k, -z + k),
        (x, -z + k),
        (x, z - k),
        (x - k, z - k),
        (x - k, z),
        (-x + k, z),
        (-x + k, z - k),
        (-x, z - k),
        (-x, -z + k),
        (-x + k, -z + k),
    ]
    .iter()
    .map(|&(a, b)| c + DVec2::new(a, b))
    .collect()
}

/// Outline moved outwards by `d` on every edge (inwards when negative). Works on outlines with
/// right-angle notches too.
pub fn grow(p: &[DVec2], d: f64) -> Vec<DVec2> {
    let n = p.len();
    (0..n)
        .map(|i| {
            let e0 = (p[i] - p[(i + n - 1) % n]).normalize_or_zero();
            let e1 = (p[(i + 1) % n] - p[i]).normalize_or_zero();
            let (n0, n1) = (DVec2::new(e0.y, -e0.x), DVec2::new(e1.y, -e1.x));
            p[i] + (n0 + n1) * (d / (1.0 + n0.dot(n1)).max(0.2))
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Shared shapes
// ---------------------------------------------------------------------------------------------

/// Shapes made once and laid many times.
#[derive(Debug, Default)]
pub struct Kit {
    boxes: HashMap<Stuff, u32>,
    windows: HashMap<[i64; 4], (Part, Part)>,
    /// Count of pieces laid by kind, for the facts.
    pub windows_laid: usize,
}

const UNIT_BEVEL: f64 = 0.006;

impl Kit {
    /// A block between two corners, as a scaled copy of one shared box.
    pub fn slab(&mut self, m: &mut BuildingModel, lo: DVec3, hi: DVec3, stuff: Stuff) -> u32 {
        let s = *self.boxes.entry(stuff).or_insert_with(|| {
            m.shape(
                soft_box(DVec3::splat(-0.5), DVec3::splat(0.5), UNIT_BEVEL),
                stuff,
            )
        });
        let (a, b) = (lo.min(hi), lo.max(hi));
        m.place(
            s,
            (a + b) * 0.5,
            DMat3::IDENTITY,
            (b - a).max(DVec3::splat(1e-3)),
        )
    }

    /// A block in a turned frame: `along`, up and `out` span it from `at`.
    /// Like [`Kit::slab_in`] on a face that leans in by `lean` radians as it rises from y = 0
    /// (a pyramid's sides): `d` is measured from the leaning face, `y` is height.
    #[allow(clippy::too_many_arguments)]
    pub fn leaning(
        &mut self,
        m: &mut BuildingModel,
        f: &EdgeFrame,
        u: [f64; 2],
        y: [f64; 2],
        d: [f64; 2],
        lean: f64,
        stuff: Stuff,
    ) -> u32 {
        let s = *self.boxes.entry(stuff).or_insert_with(|| {
            m.shape(
                soft_box(DVec3::splat(-0.5), DVec3::splat(0.5), UNIT_BEVEL),
                stuff,
            )
        });
        let yc = (y[0] + y[1]) * 0.5;
        let dc = (d[0] + d[1]) * 0.5 - yc * lean.tan();
        let at = f.at((u[0] + u[1]) * 0.5, yc, dc);
        let turn = f.window_turn() * DMat3::from_rotation_x(-lean);
        let scale = DVec3::new(
            (u[1] - u[0]).abs().max(1e-3),
            ((y[1] - y[0]) / lean.cos()).abs().max(1e-3),
            (d[1] - d[0]).abs().max(1e-3),
        );
        m.place(s, at, turn, scale)
    }

    pub fn slab_in(
        &mut self,
        m: &mut BuildingModel,
        f: &EdgeFrame,
        u: [f64; 2],
        y: [f64; 2],
        d: [f64; 2],
        stuff: Stuff,
    ) -> u32 {
        let s = *self.boxes.entry(stuff).or_insert_with(|| {
            m.shape(
                soft_box(DVec3::splat(-0.5), DVec3::splat(0.5), UNIT_BEVEL),
                stuff,
            )
        });
        let mid = f.at(
            (u[0] + u[1]) * 0.5,
            (y[0] + y[1]) * 0.5,
            (d[0] + d[1]) * 0.5,
        );
        let size = DVec3::new(
            (u[1] - u[0]).abs(),
            (y[1] - y[0]).abs(),
            (d[1] - d[0]).abs(),
        )
        .max(DVec3::splat(1e-3));
        m.place(s, mid, f.turn(), size)
    }

    /// A window of `w` by `h` with `lights` panes across and `rows` up: frame and glass, made
    /// once per size.
    pub fn window(
        &mut self,
        m: &mut BuildingModel,
        w: f64,
        h: f64,
        lights: u32,
        rows: u32,
        frame: Stuff,
    ) -> (Part, Part) {
        let key = [
            (w * 1000.0) as i64,
            (h * 1000.0) as i64,
            i64::from(lights * 16 + rows),
            frame as i64,
        ];
        if let Some(p) = self.windows.get(&key) {
            return *p;
        }
        let mut f = PieceMesh::default();
        let (t, d) = (0.06_f64.min(w * 0.1), 0.08);
        let bar = |f: &mut PieceMesh, lo: DVec3, hi: DVec3| {
            crate::building_trim::join(f, &soft_box(lo, hi, 0.006));
        };
        let x0 = -w * 0.5;
        bar(&mut f, DVec3::new(x0, 0.0, -d), DVec3::new(x0 + t, h, 0.0));
        bar(
            &mut f,
            DVec3::new(-x0 - t, 0.0, -d),
            DVec3::new(-x0, h, 0.0),
        );
        bar(
            &mut f,
            DVec3::new(x0, 0.0, -d),
            DVec3::new(-x0, t * 1.4, 0.0),
        );
        bar(&mut f, DVec3::new(x0, h - t, -d), DVec3::new(-x0, h, 0.0));
        for i in 1..lights {
            let x = x0 + w * f64::from(i) / f64::from(lights);
            bar(
                &mut f,
                DVec3::new(x - t * 0.35, 0.0, -d * 0.8),
                DVec3::new(x + t * 0.35, h, -0.01),
            );
        }
        for j in 1..rows {
            let y = h * f64::from(j) / f64::from(rows);
            bar(
                &mut f,
                DVec3::new(x0, y - t * 0.45, -d * 0.9),
                DVec3::new(-x0, y + t * 0.45, 0.0),
            );
        }
        let glass = soft_box(
            DVec3::new(x0 + t * 0.5, t * 0.5, -d * 0.62),
            DVec3::new(-x0 - t * 0.5, h - t * 0.5, -d * 0.55),
            0.001,
        );
        let pair = (part_one(m, f, frame), part_one(m, glass, Stuff::Glass));
        self.windows.insert(key, pair);
        pair
    }
}

/// Frame of one outer edge: `u` along it, `y` up, `d` outwards from the wall face.
#[derive(Clone, Copy, Debug)]
pub struct EdgeFrame {
    pub a: DVec2,
    pub along: DVec2,
    pub out: DVec2,
    pub len: f64,
}

impl EdgeFrame {
    pub fn new(a: DVec2, b: DVec2) -> Self {
        let d = b - a;
        let along = d.normalize_or(DVec2::X);
        Self {
            a,
            along,
            out: DVec2::new(along.y, -along.x),
            len: d.length(),
        }
    }

    pub fn at(&self, u: f64, y: f64, d: f64) -> DVec3 {
        let p = self.a + self.along * u + self.out * d;
        DVec3::new(p.x, y, p.y)
    }

    /// Local x along the edge, y up, z outwards; right-handed.
    pub fn turn(&self) -> DMat3 {
        let x = DVec3::new(self.along.x, 0.0, self.along.y);
        let z = DVec3::new(self.out.x, 0.0, self.out.y);
        // x cross y = z must hold; when it does not, the edge runs the other way round.
        let y = z.cross(x);
        DMat3::from_cols(x, y, z)
    }

    /// Turn for a window part, whose outside is +z and which is symmetric across.
    pub fn window_turn(&self) -> DMat3 {
        let z = DVec3::new(self.out.x, 0.0, self.out.y);
        let x = DVec3::Y.cross(z);
        DMat3::from_cols(x, DVec3::Y, z)
    }
}

// ---------------------------------------------------------------------------------------------
// Facades
// ---------------------------------------------------------------------------------------------

/// How one floor of one edge is cut into bays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bays {
    /// Bay width aimed at.
    pub bay: f64,
    pub window_w: f64,
    pub window_h: f64,
    /// Height of the sill above the floor.
    pub sill: f64,
    /// Solid wall kept at each end of the edge.
    pub end: f64,
    /// Wall thickness behind the face.
    pub depth: f64,
    /// How far the window frame sits in from the face.
    pub reveal: f64,
    pub lights: u32,
    pub rows: u32,
    pub pier: Stuff,
    pub pier_tint: f32,
    /// Under and over the windows.
    pub spandrel: Stuff,
    pub spandrel_tint: f32,
    /// Spandrels stand proud of (positive) or behind (negative) the piers.
    pub spandrel_out: f64,
    pub frame: Stuff,
}

impl Bays {
    pub fn brick(bay: f64, window_w: f64, window_h: f64, sill: f64) -> Self {
        Self {
            bay,
            window_w,
            window_h,
            sill,
            end: 0.6,
            depth: 0.42,
            reveal: 0.14,
            lights: 1,
            rows: 2,
            pier: Stuff::Brick,
            pier_tint: 0.0,
            spandrel: Stuff::Brick,
            spandrel_tint: 0.0,
            spandrel_out: 0.0,
            frame: Stuff::Steel,
        }
    }
}

/// What one floor of an edge gets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Floor {
    Bays(Bays),
    /// Solid wall of one stuff and tint, as thick as given.
    Blank(Stuff, f32, f64),
    /// Nothing; another part fills it.
    Open,
}

/// Lays one floor of one edge. Returns the windows laid.
pub fn lay_edge_floor(
    m: &mut BuildingModel,
    kit: &mut Kit,
    f: &EdgeFrame,
    y0: f64,
    h: f64,
    floor: &Floor,
) -> usize {
    match *floor {
        Floor::Open => 0,
        Floor::Blank(stuff, tint, depth) => {
            let t = m.tint;
            m.tint = tint;
            kit.slab_in(m, f, [0.0, f.len], [y0, y0 + h], [-depth, 0.0], stuff);
            m.tint = t;
            0
        }
        Floor::Bays(b) => {
            let span = f.len - 2.0 * b.end;
            let n = if span > b.window_w + 0.2 {
                ((span / b.bay).round() as usize).max(1)
            } else {
                0
            };
            let t0 = m.tint;
            if n == 0 {
                m.tint = b.pier_tint;
                kit.slab_in(m, f, [0.0, f.len], [y0, y0 + h], [-b.depth, 0.0], b.pier);
                m.tint = t0;
                return 0;
            }
            let bay = span / n as f64;
            let ww = b.window_w.min(bay - 0.12);
            let wh = b.window_h.min(h - b.sill - 0.1);
            let (wp, gp) = kit.window(m, ww, wh, b.lights, b.rows, b.frame);
            let turn = f.window_turn();
            // piers: ends and between windows
            m.tint = b.pier_tint;
            let mut edge_u = 0.0;
            for i in 0..=n {
                let next = if i == n {
                    f.len
                } else {
                    b.end + bay * (i as f64 + 0.5) - ww * 0.5
                };
                kit.slab_in(m, f, [edge_u, next], [y0, y0 + h], [-b.depth, 0.0], b.pier);
                edge_u = next + ww;
            }
            m.tint = b.spandrel_tint;
            let so = b.spandrel_out;
            for i in 0..n {
                let c = b.end + bay * (i as f64 + 0.5);
                let u = [c - ww * 0.5, c + ww * 0.5];
                let (uu, front) = if so > 0.0 {
                    ([u[0] - 0.02, u[1] + 0.02], so)
                } else {
                    (u, so)
                };
                kit.slab_in(m, f, uu, [y0, y0 + b.sill], [-b.depth, front], b.spandrel);
                kit.slab_in(
                    m,
                    f,
                    uu,
                    [y0 + b.sill + wh, y0 + h],
                    [-b.depth, front],
                    b.spandrel,
                );
                let at = f.at(c, y0 + b.sill, -b.reveal);
                put(m, wp, at, turn);
                put(m, gp, at, turn);
            }
            m.tint = t0;
            kit.windows_laid += n;
            n
        }
    }
}

/// One run of floors with the same outline.
#[derive(Clone, Debug, PartialEq)]
pub struct Tier {
    pub outline: Vec<DVec2>,
    /// First floor and one past the last, as indices into the level list.
    pub floors: [usize; 2],
}

/// What [`lay_tiers`] counted.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TowerFacts {
    pub floors: usize,
    pub windows: usize,
    pub top_floor: f64,
    /// Gross floor area in square metres.
    pub floor_area: f64,
}

/// Lays tiers: walls by `style(floor, edge)`, a slab per floor, a dark core so the windows do not
/// show daylight through, and a roof with a coping at each tier top. `levels[i]` is the
/// elevation of floor `i`; there is one more level than there are floors.
pub fn lay_tiers(
    m: &mut BuildingModel,
    kit: &mut Kit,
    tiers: &[Tier],
    levels: &[f64],
    style: &dyn Fn(usize, usize, &Tier) -> Floor,
    coping: Stuff,
) -> TowerFacts {
    let mut facts = TowerFacts::default();
    for (ti, t) in tiers.iter().enumerate() {
        let n = t.outline.len();
        let [f0, f1] = t.floors;
        let area = signed_area(&t.outline).abs();
        for fl in f0..f1 {
            let (y0, y1) = (levels[fl], levels[fl + 1]);
            for e in 0..n {
                let f = EdgeFrame::new(t.outline[e], t.outline[(e + 1) % n]);
                facts.windows += lay_edge_floor(m, kit, &f, y0, y1 - y0, &style(fl, e, t));
            }
            facts.floor_area += area;
        }
        let inner = grow(&t.outline, -0.42);
        let (y0, y1) = (levels[f0], levels[f1]);
        let old = m.tint;
        m.tint = 0.0;
        for fl in f0..f1 {
            let y = levels[fl];
            if let Some(p) = m.once(
                floor_plate(&inner, y - 0.05, y + 0.25, 0.0),
                Stuff::Concrete,
            ) {
                let _ = p;
            }
        }
        let core = grow(&t.outline, -4.5);
        if signed_area(&core).abs() > 4.0 {
            m.once(floor_plate(&core, y0 + 0.25, y1 - 0.05, 0.0), Stuff::Dark);
        }
        // roof of this tier where the next one does not cover it, with a coping
        m.once(
            floor_plate(&inner, y1 - 0.05, y1 + 0.35, 0.0),
            Stuff::Concrete,
        );
        let top_next = tiers
            .get(ti + 1)
            .map(|n| n.floors[0] == f1)
            .unwrap_or(false);
        for e in 0..n {
            let f = EdgeFrame::new(t.outline[e], t.outline[(e + 1) % n]);
            kit.slab_in(
                m,
                &f,
                [-0.08, f.len + 0.08],
                [y1, y1 + 1.1],
                [-0.45, 0.08],
                coping,
            );
            kit.slab_in(
                m,
                &f,
                [-0.12, f.len + 0.12],
                [y1 + 1.1, y1 + 1.25],
                [-0.5, 0.12],
                coping,
            );
        }
        let _ = top_next;
        m.tint = old;
        facts.floors = facts.floors.max(f1);
        facts.top_floor = facts.top_floor.max(levels[f1 - 1]);
    }
    facts
}

/// Floor elevations: a ground floor of `ground`, then `n - 1` floors of `typical`.
pub fn levels(n: usize, ground: f64, typical: f64) -> Vec<f64> {
    (0..=n)
        .map(|i| {
            if i == 0 {
                0.0
            } else {
                ground + typical * (i - 1) as f64
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Square lathe
// ---------------------------------------------------------------------------------------------

/// Turns `profile` (half width, height), listed bottom to top, about the vertical through `at`
/// with square rings whose corners are cut by `chamfer` times the half width. Each side is its own
/// smooth strip, so the hips stay sharp. The top is closed if the last half width is not zero.
pub fn square_lathe(profile: &[DVec2], at: DVec3, chamfer: f64) -> PieceMesh {
    let mut mm = Mesher::default();
    let ring = |r: f64| -> Vec<DVec2> {
        let k = r * chamfer;
        if chamfer > 1e-9 {
            vec![
                DVec2::new(r, -r + k),
                DVec2::new(r, r - k),
                DVec2::new(r - k, r),
                DVec2::new(-r + k, r),
                DVec2::new(-r, r - k),
                DVec2::new(-r, -r + k),
                DVec2::new(-r + k, -r),
                DVec2::new(r - k, -r),
            ]
        } else {
            vec![
                DVec2::new(r, -r),
                DVec2::new(r, r),
                DVec2::new(-r, r),
                DVec2::new(-r, -r),
            ]
        }
    };
    let sides = ring(1.0).len();
    let np = profile.len();
    for s in 0..sides {
        let mut rows: Vec<[u32; 2]> = Vec::new();
        for (i, q) in profile.iter().enumerate() {
            let r0 = ring(q.x.max(0.0));
            let (a, b) = (r0[s], r0[(s + 1) % sides]);
            let pa = at + DVec3::new(a.x, q.y, a.y);
            let pb = at + DVec3::new(b.x, q.y, b.y);
            // normal from neighbours along the profile
            let prev = profile[i.saturating_sub(1)];
            let next = profile[(i + 1).min(np - 1)];
            let d = next - prev;
            let mid = (r0[s] + r0[(s + 1) % sides]) * 0.5;
            let side_out = if mid.length() > 1e-9 {
                mid.normalize()
            } else {
                let u = ring(1.0);
                ((u[s] + u[(s + 1) % sides]) * 0.5).normalize()
            };
            // tangent along the profile in (out, up) is d; normal is (d.y, -d.x)
            let n2 = DVec2::new(d.y, -d.x).normalize_or(DVec2::X);
            let n = DVec3::new(side_out.x * n2.x, n2.y, side_out.y * n2.x);
            let uv_v = q.y;
            rows.push([
                mm.v(pa, n, DVec2::new(-q.x, uv_v), 0.1),
                mm.v(pb, n, DVec2::new(q.x, uv_v), 0.1),
            ]);
        }
        for w in rows.windows(2) {
            mm.quad([w[0][0], w[0][1], w[1][1], w[1][0]]);
        }
    }
    if let Some(top) = profile.last()
        && top.x > 1e-6
    {
        let r = ring(top.x);
        let p: Vec<DVec3> = r.iter().map(|q| at + DVec3::new(q.x, top.y, q.y)).collect();
        mm.flat(&p, DVec3::Y, 0.5);
    }
    if let Some(b) = profile.first()
        && b.x > 1e-6
    {
        let r = ring(b.x);
        let p: Vec<DVec3> = r.iter().map(|q| at + DVec3::new(q.x, b.y, q.y)).collect();
        mm.flat(&p, -DVec3::Y, 0.5);
    }
    mm.done()
}

/// Profile of a groin-vault crown tier: straight sides up to `spring`, then a round arch of
/// radius `half` on every face, closing at `spring + half`.
pub fn arch_profile(half: f64, base: f64, spring: f64, steps: usize) -> Vec<DVec2> {
    let mut p = vec![DVec2::new(half, base), DVec2::new(half, spring)];
    for i in 1..=steps {
        let a = std::f64::consts::FRAC_PI_2 * i as f64 / steps as f64;
        p.push(DVec2::new(half * a.cos(), spring + half * a.sin()));
    }
    p
}

/// Two barrel vaults of radius `half` crossing at right angles over a square of that half width,
/// centred on `at`: four vertical faces with round-arched tops (gables) springing at `spring`,
/// straight walls down to `base`, and valleys along the diagonals. The Art Deco crown tier.
pub fn cross_vault(half: f64, base: f64, spring: f64, at: DVec3, steps: usize) -> PieceMesh {
    let mut mm = Mesher::default();
    let w = half;
    let arch = |z: f64| spring + (w * w - z * z).max(0.0).sqrt();
    let zs: Vec<f64> = (0..=steps)
        .map(|i| -w * (std::f64::consts::PI * i as f64 / steps as f64).cos())
        .collect();
    for face in 0..4 {
        let turn = DMat3::from_rotation_y(std::f64::consts::FRAC_PI_2 * face as f64);
        let p = |x: f64, y: f64, z: f64| at + turn * DVec3::new(x, y, z);
        let n = |v: DVec3| turn * v;
        // barrel roof over the triangle from the diagonals to this face
        for win in zs.windows(2) {
            let (z0, z1) = (win[0], win[1]);
            let n0 = n(DVec3::new(0.0, arch(z0) - spring, z0).normalize_or(DVec3::Y));
            let n1 = n(DVec3::new(0.0, arch(z1) - spring, z1).normalize_or(DVec3::Y));
            let a = mm.v(p(z0.abs(), arch(z0), z0), n0, DVec2::new(z0, 0.0), 0.0);
            let b = mm.v(p(w, arch(z0), z0), n0, DVec2::new(z0, w), 0.4);
            let c = mm.v(p(w, arch(z1), z1), n1, DVec2::new(z1, w), 0.4);
            let d = mm.v(p(z1.abs(), arch(z1), z1), n1, DVec2::new(z1, 0.0), 0.0);
            mm.quad([a, b, c, d]);
        }
        // the gable: wall with an arched top
        let mut g = vec![p(w, base, w), p(w, base, -w)];
        g.extend(zs.iter().map(|&z| p(w, arch(z), z)));
        let nx = n(DVec3::X);
        let ids: Vec<u32> = g.iter().map(|&q| mm.v(q, nx, DVec2::ZERO, 0.3)).collect();
        let c = mm.v(p(w, base, 0.0), nx, DVec2::ZERO, 0.3);
        for i in 0..ids.len() {
            mm.tri([c, ids[i], ids[(i + 1) % ids.len()]]);
        }
    }
    mm.done()
}

// ---------------------------------------------------------------------------------------------
// A plain tower for streets
// ---------------------------------------------------------------------------------------------

/// A plain setback office tower for the blocks round a landmark.
#[derive(Clone, Debug, PartialEq)]
pub struct StreetTower {
    /// Lot centre and half size in plan.
    pub centre: DVec2,
    pub half: DVec2,
    pub floors: usize,
    pub seed: u32,
    /// Seen only from afar: each tier is one slab per side, and the renderer draws the windows
    /// on it (tint raised by 10 says so).
    pub far: bool,
}

/// Far form of [`lay_tiers`]: one slab per side and tier, tinted `tint + 10`, and a roof.
pub fn lay_tiers_far(
    m: &mut BuildingModel,
    kit: &mut Kit,
    tiers: &[Tier],
    levels: &[f64],
    wall: Stuff,
    tint: f32,
    coping: Stuff,
) -> TowerFacts {
    let mut facts = TowerFacts::default();
    let old = m.tint;
    for t in tiers {
        let n = t.outline.len();
        let (y0, y1) = (levels[t.floors[0]], levels[t.floors[1]]);
        m.tint = tint + 10.0;
        for e in 0..n {
            let f = EdgeFrame::new(t.outline[e], t.outline[(e + 1) % n]);
            kit.slab_in(m, &f, [0.0, f.len], [y0, y1], [-0.5, 0.0], wall);
        }
        m.tint = 0.0;
        m.once(
            floor_plate(&grow(&t.outline, -0.45), y1 - 0.3, y1 + 0.3, 0.0),
            Stuff::Concrete,
        );
        for e in 0..n {
            let f = EdgeFrame::new(t.outline[e], t.outline[(e + 1) % n]);
            kit.slab_in(
                m,
                &f,
                [-0.1, f.len + 0.1],
                [y1, y1 + 1.2],
                [-0.4, 0.1],
                coping,
            );
        }
        facts.floors = facts.floors.max(t.floors[1]);
        facts.floor_area += signed_area(&t.outline).abs() * (t.floors[1] - t.floors[0]) as f64;
    }
    m.tint = old;
    facts.top_floor = levels[facts.floors.max(1) - 1];
    facts
}

fn hash(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

fn unit(seed: u32, k: u32) -> f64 {
    f64::from(hash(seed.wrapping_mul(0x9e37_79b9).wrapping_add(k)) >> 8) / f64::from(1u32 << 24)
}

/// Lays a street tower: brick, limestone or glass-and-steel, with up to three setbacks.
pub fn street_tower(m: &mut BuildingModel, kit: &mut Kit, t: &StreetTower) -> TowerFacts {
    let r = |k| unit(t.seed, k);
    let lv = levels(t.floors, 4.6, 3.5 + r(1) * 0.4);
    let style = (r(2) * 3.0) as u32;
    let mut tiers = Vec::new();
    let steps = if t.floors > 14 {
        1 + (r(3) * 3.0) as usize
    } else {
        0
    };
    let mut f0 = 0;
    for s in 0..=steps {
        let f1 = if s == steps {
            t.floors
        } else {
            (t.floors as f64 * (0.45 + 0.17 * s as f64 + r(10 + s as u32) * 0.1)) as usize
        };
        if f1 <= f0 {
            continue;
        }
        let k = s as f64 * (2.0 + r(20 + s as u32) * 2.5);
        let h = (t.half - DVec2::splat(k)).max(DVec2::splat(4.0));
        tiers.push(Tier {
            outline: rect(t.centre, h),
            floors: [f0, f1],
        });
        f0 = f1;
    }
    let tint = r(5) as f32;
    let bays = match style {
        0 => Bays {
            pier_tint: tint,
            spandrel_tint: tint,
            ..Bays::brick(1.8 + r(6) * 0.5, 1.1, 1.7, 0.85)
        },
        1 => Bays {
            pier: Stuff::Limestone,
            spandrel: Stuff::Limestone,
            pier_tint: tint,
            spandrel_tint: tint,
            frame: Stuff::Bronze,
            ..Bays::brick(1.6 + r(6) * 0.4, 1.0, 1.9, 0.8)
        },
        _ => Bays {
            pier: Stuff::PaintedSteel,
            spandrel: Stuff::Glass,
            pier_tint: 0.6,
            spandrel_tint: 1.0,
            window_w: 1.45,
            window_h: 2.4,
            sill: 0.6,
            depth: 0.3,
            reveal: 0.04,
            lights: 1,
            rows: 1,
            bay: 1.55,
            end: 0.25,
            spandrel_out: -0.01,
            frame: Stuff::PaintedSteel,
        },
    };
    let base = Bays {
        window_w: 2.6,
        window_h: 3.2,
        sill: 0.35,
        bay: 3.6,
        pier: if style == 2 {
            Stuff::Granite
        } else {
            bays.pier
        },
        lights: 2,
        rows: 1,
        ..bays
    };
    if t.far {
        let wall = match style {
            0 => Stuff::Brick,
            1 => Stuff::Limestone,
            _ => Stuff::Glass,
        };
        dress_street_tower(m, kit, t, &tiers, &lv, style);
        return lay_tiers_far(
            m,
            kit,
            &tiers,
            &lv,
            wall,
            tint,
            if style == 2 {
                Stuff::Steel
            } else {
                Stuff::Limestone
            },
        );
    }
    dress_street_tower(m, kit, t, &tiers, &lv, style);
    let style_fn =
        move |fl: usize, _e: usize, _t: &Tier| Floor::Bays(if fl == 0 { base } else { bays });
    lay_tiers(
        m,
        kit,
        &tiers,
        &lv,
        &style_fn,
        if style == 2 {
            Stuff::Steel
        } else {
            Stuff::Limestone
        },
    )
}

/// What makes a street tower read as built rather than extruded, near or far: a podium band and
/// a cornice or parapet at every tier top that throw shadows, mullion fins on glass towers,
/// and roof plant: a penthouse, a water tank on legs for the older ones, cooling boxes.
fn dress_street_tower(
    m: &mut BuildingModel,
    kit: &mut Kit,
    t: &StreetTower,
    tiers: &[Tier],
    lv: &[f64],
    style: u32,
) {
    let r = |k| unit(t.seed, k);
    let old = m.tint;
    let (trim, trim_tint) = match style {
        0 => (Stuff::Limestone, 1.0),
        1 => (Stuff::Limestone, 0.0),
        _ => (Stuff::Aluminium, 0.0),
    };
    m.tint = trim_tint;
    for (ti, tier) in tiers.iter().enumerate() {
        let n = tier.outline.len();
        let top = lv[tier.floors[1]];
        for e in 0..n {
            let fr = EdgeFrame::new(tier.outline[e], tier.outline[(e + 1) % n]);
            if style == 2 {
                // a thin parapet and, near, deep mullion fins every bay
                kit.slab_in(m, &fr, [-0.1, fr.len + 0.1], [top - 0.2, top + 1.1], [-0.2, 0.12], trim);
                if !t.far {
                    let fins = (fr.len / 3.0).round().max(1.0) as usize;
                    for k in 1..fins {
                        let u = fr.len * k as f64 / fins as f64;
                        kit.slab_in(m, &fr, [u - 0.08, u + 0.08], [lv[tier.floors[0]].max(4.6), top - 0.2], [0.0, 0.32], trim);
                    }
                }
            } else {
                // cornice: frieze, corona standing out, a cap; deeper on the main tier
                let out = if ti + 1 == tiers.len() { 0.75 } else { 0.45 };
                kit.slab_in(m, &fr, [-0.05, fr.len + 0.05], [top - 1.3, top - 0.6], [-0.1, 0.12], trim);
                kit.slab_in(m, &fr, [-out, fr.len + out], [top - 0.6, top - 0.2], [-0.1, out], trim);
                kit.slab_in(m, &fr, [-out + 0.1, fr.len + out - 0.1], [top - 0.2, top + 0.15], [-0.1, out - 0.1], trim);
                // a belt course over the shop floors
                if ti == 0 {
                    kit.slab_in(m, &fr, [-0.1, fr.len + 0.1], [lv[1] - 0.5, lv[1]], [-0.1, 0.3], trim);
                }
            }
        }
    }
    // roof plant on the top tier
    if let Some(last) = tiers.last() {
        let top = lv[last.floors[1]];
        let (mut lo, mut hi) = (DVec2::splat(f64::MAX), DVec2::splat(f64::MIN));
        for p in &last.outline {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        let c = (lo + hi) * 0.5;
        let h = (hi - lo) * 0.5;
        // a penthouse for the lifts, set back
        let ph = DVec2::new(h.x * (0.3 + r(40) * 0.25), h.y * (0.3 + r(41) * 0.25));
        let off = DVec2::new((r(42) - 0.5) * (h.x - ph.x), (r(43) - 0.5) * (h.y - ph.y));
        let pc = c + off;
        m.tint = trim_tint;
        let pen = if style == 2 { Stuff::Concrete } else { trim };
        m.block(
            DVec3::new(pc.x - ph.x, top, pc.y - ph.y),
            DVec3::new(pc.x + ph.x, top + 4.2 + r(44) * 2.0, pc.y + ph.y),
            0.05,
            pen,
        );
        if style == 0 && h.x > 6.0 && h.y > 6.0 {
            // a timber water tank on a steel stand
            let tc = DVec3::new(c.x - off.x.signum() * h.x * 0.45, top, c.y - off.y.signum() * h.y * 0.45);
            for (dx, dz) in [(-1.1, -1.1), (1.1, -1.1), (1.1, 1.1), (-1.1, 1.1)] {
                m.once(
                    crate::building_trim::tube(&[tc + DVec3::new(dx, 0.0, dz), tc + DVec3::new(dx, 3.2, dz)], 0.09, 6),
                    Stuff::PaintedSteel,
                );
            }
            m.once(
                crate::building_trim::lathe(
                    &[
                        DVec2::new(0.0, 3.2),
                        DVec2::new(1.9, 3.2),
                        DVec2::new(1.75, 6.8),
                        DVec2::new(1.9, 6.9),
                        DVec2::new(0.0, 8.4),
                    ],
                    tc,
                    14,
                ),
                Stuff::Timber,
            );
        } else {
            // cooling boxes
            let k = 1 + (r(45) * 3.0) as usize;
            for i in 0..k {
                let bc = c - off * 0.8 + DVec2::new((i as f64 - 1.0) * 3.2, 0.0);
                if (bc - c).abs().cmpgt(h - DVec2::splat(2.0)).any() {
                    continue;
                }
                m.block(
                    DVec3::new(bc.x - 1.3, top, bc.y - 1.3),
                    DVec3::new(bc.x + 1.3, top + 2.4, bc.y + 1.3),
                    0.03,
                    Stuff::Aluminium,
                );
            }
        }
    }
    m.tint = old;
}

/// The skyline set: skyscrapers, Art Deco and modern museums.
pub const SET: &[crate::landmark_set::Landmark] = &[
    crate::landmark_set::Landmark {
        id: "chrysler_building",
        name: "Chrysler Building",
        place: "New York",
        year: 1930,
        style: "Art Deco",
        build: || crate::landmark_set::built(crate::skyline_chrysler::chrysler_building()),
    },
    crate::landmark_set::Landmark {
        id: "empire_state_building",
        name: "Empire State Building",
        place: "New York",
        year: 1931,
        style: "Art Deco",
        build: || crate::landmark_set::built(crate::skyline_empire::empire_state_building()),
    },
    crate::landmark_set::Landmark {
        id: "guggenheim_new_york",
        name: "Solomon R. Guggenheim Museum",
        place: "New York",
        year: 1959,
        style: "Modern",
        build: || crate::landmark_set::built(crate::skyline_guggenheim::guggenheim_museum()),
    },
    crate::landmark_set::Landmark {
        id: "seagram_building",
        name: "Seagram Building",
        place: "New York",
        year: 1958,
        style: "International Style",
        build: || crate::landmark_set::built(crate::skyline_seagram::seagram_building()),
    },
    crate::landmark_set::Landmark {
        id: "transamerica_pyramid",
        name: "Transamerica Pyramid",
        place: "San Francisco",
        year: 1972,
        style: "Modern",
        build: || crate::landmark_set::built(crate::skyline_transamerica::transamerica_pyramid()),
    },
    crate::landmark_set::Landmark {
        id: "sfmoma",
        name: "San Francisco Museum of Modern Art",
        place: "San Francisco",
        year: 1995,
        style: "Postmodern",
        build: || crate::landmark_set::built(crate::skyline_sfmoma::sfmoma_museum()),
    },
    crate::landmark_set::Landmark {
        id: "30_rockefeller_plaza",
        name: "30 Rockefeller Plaza",
        place: "New York",
        year: 1933,
        style: "Art Deco",
        build: || crate::landmark_set::built(crate::skyline_rockefeller::rockefeller_plaza()),
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_lathe_closes_and_faces_out() {
        let m = square_lathe(&arch_profile(3.0, 0.0, 4.0, 8), DVec3::ZERO, 0.0);
        assert!(!m.indices.is_empty());
        for t in m.indices.chunks(3) {
            let p: Vec<DVec3> = t
                .iter()
                .map(|&i| DVec3::from(m.vertices[i as usize].pos.map(f64::from)))
                .collect();
            let n = (p[1] - p[0]).cross(p[2] - p[0]);
            let c = (p[0] + p[1] + p[2]) / 3.0;
            let out = c - DVec3::new(0.0, 3.5, 0.0);
            assert!(n.dot(out) >= -1e-9, "face turned in at {c}");
        }
    }

    #[test]
    fn notched_and_grow_keep_order() {
        let p = notched(DVec2::ZERO, DVec2::splat(10.0), 2.0);
        assert_eq!(p.len(), 12);
        // kit order: outward of the first edge points to -z
        let f = EdgeFrame::new(p[0], p[1]);
        assert!(f.out.y < -0.99);
        let g = grow(&p, -1.0);
        assert!(signed_area(&g).abs() < signed_area(&p).abs());
        let t = f.turn();
        assert!((t.x_axis.cross(t.y_axis) - t.z_axis).length() < 1e-9);
    }

    #[test]
    fn a_street_tower_counts_its_windows() {
        let mut m = BuildingModel::default();
        let mut kit = Kit::default();
        let f = street_tower(
            &mut m,
            &mut kit,
            &StreetTower {
                centre: DVec2::ZERO,
                half: DVec2::new(15.0, 12.0),
                floors: 20,
                seed: 3,
                far: false,
            },
        );
        assert_eq!(f.floors, 20);
        assert!(f.windows > 20 * 20, "{}", f.windows);
        assert!(m.shapes.len() < 200, "{} shapes", m.shapes.len());
    }
}
